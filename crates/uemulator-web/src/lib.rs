//! The emulator as a WebAssembly module with a plain C ABI (no wasm-bindgen, so building needs
//! only `cargo`). `www/worker.js` loads it in a Web Worker, because `uw_run` blocks until the
//! guest exits and would freeze a page.
//!
//! The library is single-threaded here (see `freestanding` in `uemulator/build.rs`): the vCPU
//! runs inside `uw_run` and reaches the outside world only through `MachineConfig::poll`, which
//! calls the `host_*` imports below. A worker cannot receive messages while a synchronous call is
//! running, so keyboard input arrives through a `SharedArrayBuffer` ring that `host_input` drains,
//! and the screen's keyboard and pointer events through a second ring (`host_input_events`).
//! Screen updates go the other way through `host_frame`, one at a time: the page acknowledges
//! each once drawn (`host_frame_ready`), so a busy page gets fewer, larger updates rather than a
//! backlog of messages. Only the tiles that differ from what the page shows go (a
//! `ScreenMirror`), in the library's own pixel format: the page's WebGL shader reorders the
//! channels, so this thread, which is also the guest's, spends nothing converting them. With a network (`uw_set_network`) the guest's NIC is a port on the
//! segment the page's tabs share: the library's `SegmentAgent` switches its frames, and the
//! `host_net_*` imports carry them (`www/segment.js`). Frames leaving the subnet, and DNS at
//! 10.0.2.2, go instead to this tab's own `Gateway`, whose streams a `WispClient` carries over the
//! page's Wisp WebSocket (`host_wisp_*`, `www/wisp.js`). With a GPU (`uw_set_gpu`) the guest's
//! virgl commands go to the page's render worker through `host_gpu_*` (`gpu.rs`).
#![cfg(target_arch = "wasm32")]

mod gpu;

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, Ordering};

use uemulator::{
    BYTES_PER_PIXEL, BlockBackend, ClockMode, ConsoleKind, Cursor, Disk, DisplayHandle,
    DisplayMode, EmulatedMachine, Endpoint, ExitReason, Gateway, GatewayConfig, GatewayPolicy,
    GpuLink, ImageStorage, InputHandle, JitCacheHandle, JitCacheStore, JitMode, KeyValueError,
    KeyValueLog, LogKeyValueStore, MachineConfig, MemoryKeyValueStore, NetHandle, PointerButton,
    RawImage, RemoteImage, ScreenMirror, SegmentAgent, SegmentDestination, SegmentStatus,
    SnapshotError, SnapshotSink, SnapshotSource, StopHandle, Udisk, UdiskOptions, WispClient,
    WispState, WispStatus, disk_io,
};

const NS_PER_MS: f64 = 1_000_000.0;

/// The vCPU calls the poll hook every few thousand instructions; crossing into JavaScript on each
/// one costs more than it saves, so busy guests are asked for input only every this-many polls.
/// An idle guest is always asked, since it has nothing better to do.
const POLL_INPUT_EVERY: u32 = 16;
/// Largest burst of keyboard bytes handed to the guest per poll.
const INPUT_CHUNK: usize = 256;
const SECTOR_BYTES: u64 = 512;
/// Screen updates go out at most this often: about what a browser paints anyway, and each one
/// is a copy out of the module plus a message to the page.
const FRAME_INTERVAL_MS: f64 = 16.0;
/// A rectangle as `host_frame` passes it: x, y, width, height.
const RECT_WORDS: usize = 4;
/// `host_frame_ready` answers (`FRAME_READY` in `www/protocol.js`): a frame is in flight; the
/// page can take the next; or it can and has lost its picture (a WebGL context loss), so the
/// next is the whole screen.
const FRAME_READY_NOT: i32 = 0;
const FRAME_READY_RESEND: i32 = 2;
/// Input events taken from the page's ring per poll. A record is three `i32`: kind and two
/// arguments (`EVENT_*`, `www/protocol.js` has the same numbers).
const EVENTS_PER_POLL: usize = 64;
const EVENT_WORDS: usize = 3;
/// The longest frame taken from another tab: a guest may raise its MTU to virtio-net's limit of
/// 65535 (no MTU feature is offered), plus the Ethernet header.
const SEGMENT_FRAME_MAX: usize = u16::MAX as usize + 14;
const MAC_BYTES: usize = 6;

// `host_net_send` destinations (`SegmentDestination`); `www/protocol.js` has the same numbers.
const DESTINATION_EVERYONE: i32 = 0;
const DESTINATION_TAB: i32 = 1;
const DESTINATION_SERVER: i32 = 2;

/// The gateway's DNS at 10.0.2.2:53 goes here unless `uw_set_wisp` names another resolver.
const DEFAULT_RESOLVER: Endpoint = Endpoint {
    address: [1, 1, 1, 1],
    port: 53,
};
/// The longest Wisp message the page writes into the wisp ring (`WISP_RECORD_MAX` in
/// `www/protocol.js`; the page closes a socket that sends a longer one), so `host_wisp_recv`
/// always has room for the next record.
const WISP_RECORD_MAX: usize = 1 << 18;
// Wisp ring events (`WISP_EVENT` in `www/protocol.js`).
/// The page created a WebSocket; nothing about it is known yet.
const WISP_EVENT_CONNECTING: u32 = 1;
/// One binary message from the server.
const WISP_EVENT_MESSAGE: u32 = 2;
/// The WebSocket closed or failed.
const WISP_EVENT_LOST: u32 = 3;
// `host_wisp_status` states, the library's `WispState`.
const WISP_STATE_DISCONNECTED: i32 = 0;
const WISP_STATE_CONNECTING: i32 = 1;
const WISP_STATE_READY: i32 = 2;
/// `host_wisp_status`'s close reason when the server never sent a non-voluntary CLOSE.
const WISP_NO_CLOSE_REASON: i32 = -1;

pub const EXIT_SHUTDOWN: i32 = 0;
pub const EXIT_RESET: i32 = 1;
pub const EXIT_TRIPLE_FAULT: i32 = 2;
pub const EXIT_STOPPED: i32 = 3;
pub const EXIT_INTERNAL: i32 = 4;
/// The machine suspended to the host's snapshot sink (`uw_set_snapshots`), which was finished.
pub const EXIT_SUSPENDED: i32 = 5;
/// A suspend or a resume failed; the message is in `uw_error_*`.
pub const EXIT_SUSPEND_FAILED: i32 = 6;
pub const EXIT_RESUME_FAILED: i32 = 7;
/// `uw_run` before a successful `uw_create`.
pub const EXIT_NO_MACHINE: i32 = -1;

// `uw_set_firmware` kinds; `www/protocol.js` has the same numbers.
/// No firmware: the kernel is entered directly in 64-bit mode.
pub const FIRMWARE_NONE: i32 = 0;
/// The image is `crates/uemulator-firmware` (`MachineConfig::uefi_firmware`).
pub const FIRMWARE_UEFI: i32 = 1;
/// The library's BIOS boots the first disk's boot sector (`MachineConfig::boot_disk`); no image.
pub const FIRMWARE_BIOS: i32 = 2;
/// A real-mode image placed to end at 1 MiB (`MachineConfig::firmware`).
pub const FIRMWARE_REAL_MODE: i32 = 3;

// `uw_create` option bits; `www/protocol.js` has the same values.
pub const OPTION_JIT: u32 = 1 << 0;
pub const OPTION_ACPI: u32 = 1 << 1;
pub const OPTION_IOMMU: u32 = 1 << 2;
pub const OPTION_RNG: u32 = 1 << 3;
/// The guest's console is the 16550 (`ttyS0`) instead of virtio-console (`hvc0`).
pub const OPTION_SERIAL_CONSOLE: u32 = 1 << 4;
/// A guest reset restarts the machine instead of ending the run.
pub const OPTION_REBOOT: u32 = 1 << 5;
/// The command line given to `uw_create` replaces the library's default instead of being
/// appended to it.
pub const OPTION_REPLACE_CMDLINE: u32 = 1 << 6;
/// The library's `debug` mode: on exit, a state dump with the JIT's counters and the
/// instructions that went through the interpreter goes to `host_log`.
pub const OPTION_DEBUG: u32 = 1 << 7;
/// A screen (`DisplayMode::Framebuffer`), shown on the page's canvas.
pub const OPTION_DISPLAY: u32 = 1 << 8;
/// A virtio keyboard and tablet fed from the canvas. The page always says, with or without a
/// screen (`MachineConfig::input`).
pub const OPTION_INPUT: u32 = 1 << 9;
/// With `OPTION_DISPLAY`: the screen is the guest's console (`console=tty0` last), not the
/// terminal (`MachineConfig::console_on_screen`).
pub const OPTION_SCREEN_CONSOLE: u32 = 1 << 10;
/// A TPM 2.0 (`MachineConfig::tpm`).
pub const OPTION_TPM: u32 = 1 << 11;
/// Secure Boot enforced by the UEFI firmware (`MachineConfig::secure_boot`); ignored with any
/// other firmware, which would refuse it. The keys are enrolled again on every page load: the
/// page keeps no variables.
pub const OPTION_SECURE_BOOT: u32 = 1 << 12;
/// One thread per core instead of SMT pairs (`MachineConfig::smt`). Inverted so a caller that
/// predates it gets the library's default.
pub const OPTION_NO_SMT: u32 = 1 << 13;
// Bit 14 was the shadow-stack switch; CET shadow stacks are always on now and a page that still
// sets it is ignored. Do not reuse it for something a stale page could turn on by accident.

// Input event kinds in the page's event ring, as `www/protocol.js` numbers them.
/// A key by USB HID usage; then pressed (1) or released (0).
const EVENT_KEY: i32 = 1;
/// The pointer to (x, y) in screen pixels.
const EVENT_POINTER_MOVE: i32 = 2;
/// A pointer button (0 left, 1 right, 2 middle, 3 back, 4 forward); then pressed or released.
const EVENT_POINTER_BUTTON: i32 = 3;
/// The wheel by a number of clicks, positive away from the user.
const EVENT_WHEEL: i32 = 4;
/// Let go of every key and button (the canvas lost the focus).
const EVENT_RELEASE_ALL: i32 = 5;
/// Ask the guest for a screen mode of (width, height).
const EVENT_REQUEST_SIZE: i32 = 6;

// `host_cursor` kinds.
const CURSOR_HOST: i32 = 0;
const CURSOR_HIDDEN: i32 = 1;
const CURSOR_IMAGE: i32 = 2;

#[link(wasm_import_module = "host")]
unsafe extern "C" {
    /// Guest console output; JavaScript batches it and posts it to the page.
    fn host_output(ptr: *const u8, len: usize);
    /// Copies up to `cap` pending keystroke bytes to `ptr` and returns how many; never blocks.
    fn host_input(ptr: *mut u8, cap: usize) -> usize;
    /// Writes the page's requested terminal size (`cols`, `rows` as two little-endian `u16`) to
    /// `ptr` and returns 1 if it changed since the last call.
    fn host_resize(ptr: *mut u16) -> i32;
    /// Non-zero once the page asked to stop the machine: 1 to stop it, `SUSPEND_REQUESTED`
    /// to suspend it to the snapshot sink.
    fn host_should_stop() -> i32;
    /// The suspend's snapshot, in order (`uw_set_snapshots`): appends `ptr..ptr+len`, blocking
    /// until the host has it. Returns 0, or non-zero on failure.
    fn host_snapshot_write(ptr: *const u8, len: usize) -> i32;
    /// The suspend's snapshot is complete: the host makes it durable and visible (a rename), only
    /// now. Returns 0, or non-zero on failure.
    fn host_snapshot_finish() -> i32;
    /// The resume's snapshot, in order: fills up to `capacity` bytes at `ptr` and returns how
    /// many, 0 at its end, negative on failure.
    fn host_snapshot_read(ptr: *mut u8, capacity: usize) -> i32;
    /// The resume read the whole snapshot and the guest is about to run: the host must not resume
    /// from it again (the guest's disks will move on). Returns 0, or non-zero on failure.
    fn host_snapshot_consumed() -> i32;
    /// The guest is halted with nothing scheduled: JavaScript may sleep for a moment.
    fn host_idle();
    /// Milliseconds on a monotonic clock (`performance.now()`), fractional.
    fn host_now_ms() -> f64;
    /// Fills `ptr..ptr+len` with cryptographically random bytes (`crypto.getRandomValues`).
    fn host_random(ptr: *mut u8, len: usize);
    /// Emulator diagnostics (the library's `log` hook).
    fn host_log(ptr: *const u8, len: usize);
    /// Fills `ptr..ptr+len` with bytes `offset..offset+len` of disk source `source` (a URL read
    /// with a synchronous range request, or a `File` read with `FileReaderSync`). Blocks until
    /// they arrive. Returns 0, or non-zero when the read failed.
    fn host_disk_read(source: i32, offset: f64, ptr: *mut u8, len: usize) -> i32;
    /// Writes `ptr..ptr+len` at `offset` of a `DISK_WRITE_THROUGH` source; blocks until the host
    /// has it. Returns 0, or non-zero when the write failed. Only the Apple app's page provides a
    /// real one (`apple/WebEngine`); the web page never asks for write-through.
    fn host_disk_write(source: i32, offset: f64, ptr: *const u8, len: usize) -> i32;
    /// Makes every completed write of `source` durable (the udisk writer orders its map updates
    /// on it). Returns 0, or non-zero on failure.
    fn host_disk_flush(source: i32) -> i32;
    /// Writes `ptr..ptr+len` at `offset` of the NVRAM log `uw_set_nvram` loaded, durably, and
    /// blocks until the host has it. Returns 0, or non-zero on failure. Only the Apple app's
    /// page provides a real one.
    fn host_nvram_write(offset: f64, ptr: *const u8, len: usize) -> i32;
    /// Replaces the whole NVRAM log with `ptr..ptr+len`, atomically and durably. Returns 0, or
    /// non-zero on failure.
    fn host_nvram_replace(ptr: *const u8, len: usize) -> i32;
    /// Replaces the stored JIT cache (`uw_set_jit_cache`) with `ptr..ptr+len`. Returns 0, or
    /// non-zero when the host could not keep it (the cache is then saved again later).
    fn host_jit_cache_save(ptr: *const u8, len: usize) -> i32;
    /// Copies up to `capacity` input event records (`EVENT_WORDS` `i32` each) to `ptr` and
    /// returns how many; never blocks.
    fn host_input_events(ptr: *mut i32, capacity: usize) -> usize;
    /// A `FRAME_READY_*`: whether the page has drawn the last frame and can take the next.
    fn host_frame_ready() -> i32;
    /// A screen update: the screen is `screen_width` x `screen_height`; `rect_count`
    /// rectangles of it, each four `u32` (x, y, width, height) at `rects`, changed. The whole
    /// screen is at `pixels`, rows `stride` bytes apart, blue, green, red, unused per pixel; the
    /// rectangles' rows must be copied out before this returns. The page owes an
    /// acknowledgement before the next.
    fn host_frame(
        screen_width: u32,
        screen_height: u32,
        rects: *const u32,
        rect_count: usize,
        pixels: *const u8,
        stride: usize,
    );
    /// The next frame another tab sent this one: copies it to `ptr` (`capacity` bytes at most; a
    /// longer one is skipped), the sending tab's number to `from`, and returns its length, or 0
    /// when none is waiting. Never blocks.
    fn host_net_recv(ptr: *mut u8, capacity: usize, from: *mut u32) -> usize;
    /// Queues a frame for the other tabs: `destination` is a `DESTINATION_*`, `tab` the tab for
    /// `DESTINATION_TAB`. Sent at the next `host_net_flush`.
    fn host_net_send(ptr: *const u8, len: usize, destination: i32, tab: u32);
    fn host_net_flush();
    /// Non-zero while this tab holds the segment's server lock.
    fn host_net_serving() -> i32;
    /// The segment status changed: the guest's address (big-endian, 0 for none), the number of
    /// other tabs and whether this one serves.
    fn host_net_status(address: u32, peers: u32, serving: i32);
    /// The next record of the wisp ring: copies its payload to `ptr` (never more than `capacity`
    /// bytes, never part of a record), its `WISP_EVENT_*` to `event`, and returns the payload's
    /// length, or -1 when the ring is empty. Never blocks.
    fn host_wisp_recv(ptr: *mut u8, capacity: usize, event: *mut u32) -> i32;
    /// Queues one Wisp packet for the page to send as one binary WebSocket message. Sent at the
    /// next `host_wisp_flush`.
    fn host_wisp_send(ptr: *const u8, len: usize);
    fn host_wisp_flush();
    /// The Wisp connection's state changed: a `WISP_STATE_*` and the last non-voluntary close
    /// reason (`WISP_NO_CLOSE_REASON` for none).
    fn host_wisp_status(state: i32, close_reason: i32);
    /// The pointer image: `CURSOR_*` kind, and for `CURSOR_IMAGE` its size, hotspot and RGBA
    /// pixels (straight alpha).
    fn host_cursor(
        kind: i32,
        width: u32,
        height: u32,
        hot_x: u32,
        hot_y: u32,
        ptr: *const u8,
        len: usize,
    );
}

// `host_jit_compile` and `host_jit_release` are imported by the library (`jit/wasm.rs`), from the
// same `host` module: see `www/jit_host.js`.

thread_local! {
    static MACHINE: RefCell<Option<EmulatedMachine>> = const { RefCell::new(None) };
    /// A copy of the machine's stop handle. `uw_run` takes the machine out of `MACHINE` and the
    /// poll hook runs inside it, so the hook cannot reach the machine itself.
    static STOP: RefCell<Option<StopHandle>> = const { RefCell::new(None) };
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
    /// Disks `uw_add_disk` made, for the next `uw_create` to attach.
    static PENDING_DISKS: RefCell<Vec<Disk>> = const { RefCell::new(Vec::new()) };
    /// What `uw_set_firmware` chose for the next `uw_create`: a `FIRMWARE_*` kind and its image.
    static PENDING_FIRMWARE: RefCell<(i32, Vec<u8>)> = const { RefCell::new((FIRMWARE_NONE, Vec::new())) };
    /// What `uw_set_hypervisor` gave the next `uw_create`: the image and its command line.
    static PENDING_HYPERVISOR: RefCell<Option<(Vec<u8>, String)>> = const { RefCell::new(None) };
    /// What `uw_set_snapshots` asked of the next `uw_create`: (suspend to the host, resume from it).
    static PENDING_SNAPSHOTS: Cell<(bool, bool)> = const { Cell::new((false, false)) };
    /// The NVRAM log `uw_set_nvram` loaded, for the next `uw_create`'s store.
    static PENDING_NVRAM: RefCell<Option<Vec<u8>>> = const { RefCell::new(None) };
    /// What `uw_set_jit_cache` gave the next `uw_create`: the stored image and the size cap.
    static PENDING_JIT_CACHE: RefCell<Option<(Vec<u8>, usize)>> = const { RefCell::new(None) };
    /// The running machine's JIT cache and when the poll hook saves it next (`JIT_CACHE_SAVE_MS`).
    static JIT_CACHE: RefCell<Option<(JitCacheHandle, u64)>> = const { RefCell::new(None) };
    /// The machine's screen and input handles, for the poll hook (like `STOP`).
    static SCREEN: RefCell<Option<ScreenLink>> = const { RefCell::new(None) };
    /// What `uw_set_network` (and `uw_set_wisp`) set up for the next `uw_create`.
    static PENDING_NETWORK: RefCell<Option<PendingNetwork>> = const { RefCell::new(None) };
    /// The running machine's port on the segment, for the poll hook.
    static NETWORK: RefCell<Option<NetLink>> = const { RefCell::new(None) };
    /// What `uw_set_gpu` made for the next `uw_create`.
    static PENDING_GPU: RefCell<Option<GpuLink>> = const { RefCell::new(None) };
    /// The running machine's link to the render worker, for the poll hook.
    static GPU: RefCell<Option<gpu::GpuPump>> = const { RefCell::new(None) };
}

struct PendingNetwork {
    mac: [u8; MAC_BYTES],
    agent: SegmentAgent,
    resolver: Endpoint,
}

/// What the poll hook keeps between calls to move frames between the guest's NIC, its agent and
/// the other tabs, and the gateway's streams between the guest and the Wisp server.
struct NetLink {
    net: NetHandle,
    agent: SegmentAgent,
    /// Exists whether or not the page has a Wisp server: without one the client stays
    /// `Disconnected` and every open fails at once, so the guest is refused instead of timing
    /// out.
    gateway: Gateway,
    wisp: WispClient,
    frame: Vec<u8>,
    /// Where `host_wisp_recv` puts a record, `WISP_RECORD_MAX` bytes.
    wisp_record: Vec<u8>,
    reported: Option<SegmentStatus>,
    reported_wisp: Option<WispStatus>,
}

/// What the poll hook keeps between calls to feed the page the screen and the guest the input.
struct ScreenLink {
    display: Option<DisplayHandle>,
    input: Option<InputHandle>,
    /// What the page shows; empty until the first (whole-screen) frame.
    mirror: ScreenMirror,
    sent_cursor: u64,
    last_frame_ms: f64,
    /// The rectangles of the frame being sent, `RECT_WORDS` `u32` each, for `host_frame`.
    rects: Vec<u32>,
}

fn set_error(message: String) {
    LAST_ERROR.with(|error| *error.borrow_mut() = message);
}

/// Reserves `len` bytes in the module's memory for the page to fill (kernel and initrd images,
/// the command line). Pair with `uw_create`, which takes ownership, or `uw_free`.
#[unsafe(no_mangle)]
pub extern "C" fn uw_alloc(len: usize) -> *mut u8 {
    let mut buffer = Vec::<u8>::with_capacity(len.max(1));
    let ptr = buffer.as_mut_ptr();
    std::mem::forget(buffer);
    ptr
}

/// # Safety
/// `ptr` and `len` must be exactly what a previous `uw_alloc(len)` returned and was given.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uw_free(ptr: *mut u8, len: usize) {
    drop(unsafe { Vec::from_raw_parts(ptr, 0, len.max(1)) });
}

/// Takes ownership of a buffer from `uw_alloc(len)` whose first `len` bytes the page filled.
///
/// # Safety
/// As for `uw_free`, and the buffer must not be used again.
unsafe fn take_buffer(ptr: *mut u8, len: usize) -> Vec<u8> {
    let mut buffer = unsafe { Vec::from_raw_parts(ptr, len, len.max(1)) };
    buffer.truncate(len);
    buffer
}

/// `uw_add_disk` modes. The values are what the page passed as a boolean before write-through
/// existed, so its `read_only ? 1 : 0` still means the same.
const DISK_OVERLAY: i32 = 0;
const DISK_READ_ONLY: i32 = 1;
const DISK_WRITE_THROUGH: i32 = 2;

/// A disk for the next `uw_create`: the page's disk source `source` (`length` bytes; see
/// `host_disk_read`), raw or udisk, read on demand. Disks attach in call order (`vda`, `vdb`, ...).
/// `mode` `DISK_OVERLAY`: an in-memory udisk overlay takes the guest's writes, which are gone when
/// the page stops the machine. `DISK_READ_ONLY`: the guest sees a read-only disk (the virtio-blk
/// RO feature), which is what a CD image should be: an installer that finds its medium writable
/// may offer it as an install target. `DISK_WRITE_THROUGH`: writes go to the host
/// (`host_disk_write`), which keeps them; the Apple app's machines. Returns 0, or 1 with the
/// message in `uw_error_*`.
#[unsafe(no_mangle)]
pub extern "C" fn uw_add_disk(source: i32, length: f64, mode: i32) -> i32 {
    let disk = match mode {
        DISK_WRITE_THROUGH => host_disk(source, length as u64),
        DISK_READ_ONLY => streamed_disk(source, length as u64).map(Disk::from_backend),
        DISK_OVERLAY => streamed_disk(source, length as u64).and_then(|base| {
            let options = overlay_options(&*base);
            Udisk::create(Vec::<u8>::new(), &options, Some(base))
                .map(Disk::from_backend)
                .map_err(|e| e.to_string())
        }),
        _ => Err(format!("unknown disk mode {mode}")),
    };
    match disk {
        Ok(disk) => {
            PENDING_DISKS.with(|disks| disks.borrow_mut().push(disk));
            0
        }
        Err(message) => {
            set_error(message);
            1
        }
    }
}

/// Storage the host reads and writes for the guest, byte for byte: a `DISK_WRITE_THROUGH`
/// source's file is the disk, a persistent overlay's (`uw_add_persistent_disk`) the overlay.
struct HostImage {
    source: i32,
    length: u64,
}

impl ImageStorage for HostImage {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> disk_io::Result<()> {
        match unsafe { host_disk_read(self.source, offset as f64, buf.as_mut_ptr(), buf.len()) } {
            0 => Ok(()),
            _ => Err(disk_io::Error::other("reading the disk image failed")),
        }
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> disk_io::Result<()> {
        match unsafe { host_disk_write(self.source, offset as f64, data.as_ptr(), data.len()) } {
            0 => {
                // A udisk grows its file as clusters are allocated.
                self.length = self.length.max(offset + data.len() as u64);
                Ok(())
            }
            _ => Err(disk_io::Error::other("writing the disk image failed")),
        }
    }

    fn flush(&mut self) -> disk_io::Result<()> {
        match unsafe { host_disk_flush(self.source) } {
            0 => Ok(()),
            _ => Err(disk_io::Error::other("flushing the disk image failed")),
        }
    }
}

fn host_disk(source: i32, length: u64) -> Result<Disk, String> {
    if length == 0 {
        return Err("the disk image is empty".into());
    }
    let mut image = HostImage { source, length };
    match Udisk::probe(&mut image).map_err(|e| e.to_string())? {
        Some(info) if info.backing.is_some() => Err(
            "the disk image is an overlay; flatten it first with `uemulator disk convert`".into(),
        ),
        Some(_) => Ok(Disk::from_backend(
            Udisk::open(image, None).map_err(|e| e.to_string())?,
        )),
        None => Ok(Disk::from_backend(RawImage::new(image))),
    }
}

/// The page's image as the guest's disk would see it without an overlay: read on demand, and
/// read-only (`RemoteImage` is, and so is anything over it).
fn streamed_disk(source: i32, length: u64) -> Result<Box<dyn BlockBackend>, String> {
    if length == 0 {
        return Err("the disk image is empty".into());
    }
    let mut remote = RemoteImage::new(length, move |offset, buf: &mut [u8]| {
        match unsafe { host_disk_read(source, offset as f64, buf.as_mut_ptr(), buf.len()) } {
            0 => Ok(()),
            _ => Err(disk_io::Error::other("reading the disk image failed")),
        }
    });
    match Udisk::probe(&mut remote).map_err(|e| e.to_string())? {
        Some(info) if info.backing.is_some() => Err(
            "the disk image is an overlay; the page cannot follow it to its base. \
                    Flatten it first with `uemulator disk convert`"
                .into(),
        ),
        Some(_) => Ok(Box::new(
            Udisk::open(remote, None).map_err(|e| e.to_string())?,
        )),
        None => Ok(Box::new(RawImage::new(remote))),
    }
}

/// How an overlay over `base` is laid out: a fresh random id, and the base's size rounded up to
/// whole sectors (a udisk's size is; the tail past the base reads as zeros).
fn overlay_options(base: &dyn BlockBackend) -> UdiskOptions {
    let mut id = [0u8; 16];
    unsafe { host_random(id.as_mut_ptr(), id.len()) };
    UdiskOptions::new(base.len().div_ceil(SECTOR_BYTES) * SECTOR_BYTES, id)
}

/// A disk for the next `uw_create`, like `uw_add_disk`'s `DISK_OVERLAY`, whose overlay is kept
/// by the host instead of in memory: disk source `overlay` (`overlay_length` bytes, 0 for a new
/// one), which `host_disk_read`, `host_disk_write` and `host_disk_flush` serve like a
/// `DISK_WRITE_THROUGH` source. The page keeps it in the browser's private file system so the
/// guest's writes survive a reload (`docs/plans/13-web.md`). `locator` (UTF-8) names the base
/// (its URL); an overlay made over another base is refused rather than reused or replaced, and
/// the page offers to discard it. Returns 0, or 1 with the message in `uw_error_*`.
///
/// # Safety
/// `locator` must come from `uw_alloc(locator_len)`; it is freed here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uw_add_persistent_disk(
    source: i32,
    length: f64,
    overlay: i32,
    overlay_length: f64,
    locator: *mut u8,
    locator_len: usize,
) -> i32 {
    let locator = unsafe { take_buffer(locator, locator_len) };
    let disk = String::from_utf8(locator)
        .map_err(|_| "the disk's locator is not UTF-8".to_string())
        .and_then(|locator| {
            let base = streamed_disk(source, length as u64)?;
            let options = overlay_options(&*base).backing_locator(locator);
            let storage = HostImage {
                source: overlay,
                length: overlay_length as u64,
            };
            Udisk::open_or_create_overlay(storage, &options, base).map_err(|e| e.to_string())
        });
    match disk {
        Ok(disk) => {
            PENDING_DISKS.with(|disks| disks.borrow_mut().push(Disk::from_backend(disk)));
            0
        }
        Err(message) => {
            set_error(message);
            1
        }
    }
}

/// Chooses the firmware for the next `uw_create`: a `FIRMWARE_*` kind and, for `FIRMWARE_UEFI`
/// and `FIRMWARE_REAL_MODE`, its image (`len == 0` with the others). Takes ownership of the
/// buffer. Without a call the kernel is booted directly. Returns 0, or 1 with the message in
/// `uw_error_*` for a kind it does not know.
///
/// # Safety
/// `image` must come from `uw_alloc(len)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uw_set_firmware(kind: i32, image: *mut u8, len: usize) -> i32 {
    let image = unsafe { take_buffer(image, len) };
    if !matches!(
        kind,
        FIRMWARE_NONE | FIRMWARE_UEFI | FIRMWARE_BIOS | FIRMWARE_REAL_MODE
    ) {
        set_error(format!("unknown firmware kind {kind}"));
        return 1;
    }
    PENDING_FIRMWARE.with(|firmware| *firmware.borrow_mut() = (kind, image));
    0
}

/// A hypervisor for the next `uw_create`, which boots it through the UEFI firmware with the
/// kernel as its dom0: Xen as `xen.gz`, `xen` or `xen.efi` (`MachineConfig::hypervisor`), and
/// its command line (`cmdline_len == 0`: the library's default, Xen's console on the 16550).
/// Takes ownership of both buffers. Without a call there is no hypervisor.
///
/// # Safety
/// Both pointers must come from `uw_alloc` with the matching length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uw_set_hypervisor(
    image: *mut u8,
    len: usize,
    cmdline: *mut u8,
    cmdline_len: usize,
) {
    let image = unsafe { take_buffer(image, len) };
    let cmdline = unsafe { take_buffer(cmdline, cmdline_len) };
    let cmdline = String::from_utf8_lossy(&cmdline).into_owned();
    PENDING_HYPERVISOR.with(|hypervisor| *hypervisor.borrow_mut() = Some((image, cmdline)));
}

/// Gives the next `uw_create` a persistent key-value store (UEFI variables, Secure Boot keys,
/// TPM state) whose log the host keeps: `log` is the log as the host has it now (empty for a new
/// one), and the machine's writes go back through `host_nvram_write` and `host_nvram_replace`.
/// The Apple app's WebKit engine passes the machine's `nvram.kv`, so its variables last across
/// runs and engines. Without it a UEFI machine's store lasts one run. `uw_create` opens the
/// store, and fails on a log that is not in the store's format rather than replacing it.
///
/// # Safety
/// `log` must come from `uw_alloc` with the matching length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uw_set_nvram(log: *mut u8, len: usize) {
    let log = unsafe { take_buffer(log, len) };
    PENDING_NVRAM.with(|nvram| *nvram.borrow_mut() = Some(log));
}

/// Gives the next `uw_create` a persistent JIT cache (`docs/plans/40-jit-persistence.md`):
/// `image` is what the host stored last time (empty for none), `max_mib` the most it may hold,
/// and the machine hands the new image back through `host_jit_cache_save` when it ends, before
/// a suspend, and every `JIT_CACHE_SAVE_MS` while it runs (a page is mostly closed, not shut
/// down). The WebAssembly backend keeps which code was hot, not code (`jit/wasm_persist.rs`).
///
/// # Safety
/// `image` must come from `uw_alloc` with the matching length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uw_set_jit_cache(image: *mut u8, len: usize, max_mib: u32) {
    let image = unsafe { take_buffer(image, len) };
    let max_bytes = max_mib as usize * MIB;
    PENDING_JIT_CACHE.with(|pending| *pending.borrow_mut() = Some((image, max_bytes)));
}

/// How often a running machine's JIT cache is saved. The image is small (12 bytes a compiled
/// block) and only written when it changed.
const JIT_CACHE_SAVE_MS: u64 = 30_000;
const MIB: usize = 1 << 20;

struct HostJitCacheStore {
    initial: Option<Vec<u8>>,
}

impl JitCacheStore for HostJitCacheStore {
    fn load(&mut self) -> Option<Vec<u8>> {
        self.initial.take()
    }

    fn save(&mut self, image: &[u8]) -> bool {
        unsafe { host_jit_cache_save(image.as_ptr(), image.len()) == 0 }
    }
}

/// What `host_should_stop` returns for a suspend; any other non-zero value stops (`STOP` in
/// `www/protocol.js`).
const SUSPEND_REQUESTED: i32 = 2;

/// Gives the next `uw_create` a snapshot sink (`suspend`: `host_should_stop` returning
/// `SUSPEND_REQUESTED` suspends the machine through `host_snapshot_write` and
/// `host_snapshot_finish`) and a snapshot to resume from (`resume`: read with
/// `host_snapshot_read`) instead of booting (`docs/plans/29-snapshots.md`).
#[unsafe(no_mangle)]
pub extern "C" fn uw_set_snapshots(suspend: i32, resume: i32) {
    PENDING_SNAPSHOTS.with(|pending| pending.set((suspend != 0, resume != 0)));
}

struct HostSnapshotSink;

impl SnapshotSink for HostSnapshotSink {
    fn write(&mut self, bytes: &[u8]) -> Result<(), SnapshotError> {
        match unsafe { host_snapshot_write(bytes.as_ptr(), bytes.len()) } {
            0 => Ok(()),
            _ => Err(SnapshotError("the host could not take the snapshot".into())),
        }
    }

    fn finish(&mut self) -> Result<(), SnapshotError> {
        match unsafe { host_snapshot_finish() } {
            0 => Ok(()),
            _ => Err(SnapshotError("the host could not keep the snapshot".into())),
        }
    }
}

struct HostSnapshotSource;

impl SnapshotSource for HostSnapshotSource {
    fn read(&mut self, buffer: &mut [u8]) -> Result<usize, SnapshotError> {
        let count = unsafe { host_snapshot_read(buffer.as_mut_ptr(), buffer.len()) };
        usize::try_from(count)
            .map_err(|_| SnapshotError("the host could not read the snapshot".into()))
    }

    fn finish(&mut self) -> Result<(), SnapshotError> {
        match unsafe { host_snapshot_consumed() } {
            0 => Ok(()),
            _ => Err(SnapshotError(
                "the host could not retire the snapshot".into(),
            )),
        }
    }
}

/// The NVRAM log on the host (`uw_set_nvram`). Writes go to an offset, not "the end": a request
/// the worker retries after the app's server came back (`sendSync`) must land where it did the
/// first time, not be appended twice.
struct HostNvram {
    initial: Vec<u8>,
    length: u64,
}

impl KeyValueLog for HostNvram {
    fn read(&mut self) -> Result<Vec<u8>, KeyValueError> {
        Ok(core::mem::take(&mut self.initial))
    }

    fn append(&mut self, record: &[u8]) -> Result<(), KeyValueError> {
        match unsafe { host_nvram_write(self.length as f64, record.as_ptr(), record.len()) } {
            0 => {
                self.length += record.len() as u64;
                Ok(())
            }
            _ => Err(KeyValueError("writing the NVRAM failed".into())),
        }
    }

    fn replace(&mut self, contents: &[u8]) -> Result<(), KeyValueError> {
        match unsafe { host_nvram_replace(contents.as_ptr(), contents.len()) } {
            0 => {
                self.length = contents.len() as u64;
                Ok(())
            }
            _ => Err(KeyValueError("replacing the NVRAM failed".into())),
        }
    }
}

/// Gives the next `uw_create` a virtio-net NIC with address `mac` (6 bytes) on the segment the
/// page's tabs share, as tab `tab` (`www/segment.js` picks both at random). Takes ownership of
/// the buffer. Returns 0, or 1 with the message in `uw_error_*` for an address a tab may not use.
///
/// # Safety
/// `mac` must come from `uw_alloc(len)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uw_set_network(mac: *mut u8, len: usize, tab: u32) -> i32 {
    let mac = unsafe { take_buffer(mac, len) };
    let Ok(mac) = <[u8; MAC_BYTES]>::try_from(mac.as_slice()) else {
        set_error(format!("a MAC address is {MAC_BYTES} bytes, not {len}"));
        return 1;
    };
    match SegmentAgent::new(mac, tab, now_ms()) {
        Ok(agent) => {
            PENDING_NETWORK.with(|network| {
                *network.borrow_mut() = Some(PendingNetwork {
                    mac,
                    agent,
                    resolver: DEFAULT_RESOLVER,
                })
            });
            0
        }
        Err(error) => {
            set_error(error.to_string());
            1
        }
    }
}

/// Where the gateway sends the guest's DNS (10.0.2.2:53) for the next `uw_create`: `resolver`
/// is an IPv4 address, big-endian (1.1.1.1 is 0x01010101). `DEFAULT_RESOLVER` without a call.
/// Call after `uw_set_network`. Whether a Wisp WebSocket exists is the page's business: it says
/// so through the wisp ring. Returns 0, or 1 with the message in `uw_error_*` without a network
/// or for a port past 65535.
#[unsafe(no_mangle)]
pub extern "C" fn uw_set_wisp(resolver: u32, port: u32) -> i32 {
    let Ok(port) = u16::try_from(port) else {
        set_error(format!("{port} is not a port"));
        return 1;
    };
    PENDING_NETWORK.with(|network| match network.borrow_mut().as_mut() {
        Some(pending) => {
            pending.resolver = Endpoint {
                address: resolver.to_be_bytes(),
                port,
            };
            0
        }
        None => {
            set_error("a resolver needs a network: call uw_set_network first".into());
            1
        }
    })
}

/// Gives the next `uw_create` a 3D-capable GPU (`VIRTIO_GPU_F_VIRGL`) whose commands go to the
/// page's render worker. `limits` is `gpu::LIMIT_WORDS` little-endian `u32`, what the render
/// worker's WebGL2 context and renderer reported (`www/gpu.js`'s `LIMIT_PARAMETERS`, then the
/// renderer's feature bits); `renderer` names it in the
/// capset (`uemulator_virgl::caps::capset_v2`). Needs `OPTION_DISPLAY`. Takes ownership of both buffers. Returns 0, or 1
/// with the message in `uw_error_*`.
///
/// # Safety
/// Both pointers must come from `uw_alloc` with the matching length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uw_set_gpu(
    limits: *mut u8,
    len: usize,
    renderer: *mut u8,
    renderer_len: usize,
) -> i32 {
    let limits = unsafe { take_buffer(limits, len) };
    let renderer = unsafe { take_buffer(renderer, renderer_len) };
    let Ok(words) = <[[u8; 4]; gpu::LIMIT_WORDS]>::try_from(limits.as_chunks::<4>().0) else {
        set_error(format!(
            "the GPU limits are {} bytes, not {len}",
            gpu::LIMIT_WORDS * 4
        ));
        return 1;
    };
    let words = words.map(u32::from_le_bytes);
    let link = gpu::link(&words, &String::from_utf8_lossy(&renderer));
    PENDING_GPU.with(|pending| *pending.borrow_mut() = Some(link));
    0
}

fn now_ms() -> u64 {
    unsafe { host_now_ms() as u64 }
}

/// Builds the machine and loads the kernel. Returns 0, or 1 with the message in `uw_error_*`.
/// `kernel_len == 0` means no kernel (the firmware boots a disk), `initrd_len == 0` no initramfs.
/// The command line is appended to the library's default (which follows `OPTION_ACPI` and
/// `OPTION_SERIAL_CONSOLE`), or replaces it with `OPTION_REPLACE_CMDLINE`. `options` is a set of
/// `OPTION_*` bits. Attaches the disks `uw_add_disk` made, in order, and boots through the
/// firmware `uw_set_firmware` chose. Takes ownership of all three buffers either way.
///
/// # Safety
/// Every pointer must come from `uw_alloc` with the matching length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uw_create(
    kernel: *mut u8,
    kernel_len: usize,
    initrd: *mut u8,
    initrd_len: usize,
    cmdline: *mut u8,
    cmdline_len: usize,
    memory_mib: u32,
    cpus: u32,
    unix_time: f64,
    cols: u16,
    rows: u16,
    options: u32,
) -> i32 {
    let kernel = unsafe { take_buffer(kernel, kernel_len) };
    let initrd = unsafe { take_buffer(initrd, initrd_len) };
    let cmdline = unsafe { take_buffer(cmdline, cmdline_len) };
    let option = |bit: u32| options & bit != 0;
    // Seeds rdrand and the firmware's EFI_RNG_PROTOCOL: without it every page load would hand
    // KASLR the library's fixed default seed.
    let mut random_seed = [0u8; 8];
    unsafe { host_random(random_seed.as_mut_ptr(), random_seed.len()) };

    let mut config = MachineConfig::new()
        .kernel(kernel)
        .memory_mib(memory_mib as usize)
        // Without a `thread_spawner` the vCPUs take turns on this thread, which the JIT needs
        // anyway (its function table belongs to this instance; `docs/plans/13-web.md`).
        .cpus(cpus as usize)
        .smt(!option(OPTION_NO_SMT))
        // Blocks are compiled to WebAssembly modules the page instantiates; without the page's
        // `host_jit_*` imports working, `Auto` falls back to the interpreter.
        .jit(if option(OPTION_JIT) {
            JitMode::Auto
        } else {
            JitMode::Off
        })
        // The IOMMU is found through the ACPI IVRS table, so it is useless without `acpi`;
        // `EmulatedMachine::new` leaves that combination to the caller.
        .acpi(option(OPTION_ACPI))
        .iommu(option(OPTION_IOMMU))
        .tpm(option(OPTION_TPM))
        .rng(option(OPTION_RNG))
        .reboot(option(OPTION_REBOOT))
        .debug(option(OPTION_DEBUG))
        // Guest time follows the page's clock. A virtual clock jumps over every idle wait and
        // otherwise crawls at one nanosecond per interpreted instruction.
        .clock(ClockMode::Realtime)
        .host_clock(|| (unsafe { host_now_ms() } * NS_PER_MS) as u64)
        .unix_time(unix_time as u64)
        .random_seed(u64::from_le_bytes(random_seed))
        .log(|message| unsafe { host_log(message.as_ptr(), message.len()) })
        // virtio-rng feeds the guest's entropy pool from the browser's.
        .entropy(|bytes| unsafe { host_random(bytes.as_mut_ptr(), bytes.len()) })
        .poll(poll);
    if option(OPTION_SERIAL_CONSOLE) {
        config = config.console(ConsoleKind::Serial);
    }
    if option(OPTION_DISPLAY) {
        config = config
            .display(DisplayMode::Framebuffer)
            .console_on_screen(option(OPTION_SCREEN_CONSOLE));
    }
    config = config.input(option(OPTION_INPUT));
    if initrd_len != 0 {
        config = config.initrd(initrd);
    }
    // No offloads are declared: the frames go to other guests, which need real checksums and
    // MTU-sized frames.
    let gpu = PENDING_GPU.with(|gpu| gpu.take());
    if let Some(link) = &gpu {
        config = config.gpu(link.clone());
    }
    let network = PENDING_NETWORK.with(|network| network.take());
    if let Some(pending) = &network {
        config = config.net(pending.mac);
    }
    for disk in PENDING_DISKS.with(|disks| disks.take()) {
        config = config.disk(disk);
    }
    let cmdline = String::from_utf8_lossy(&cmdline).into_owned();
    if option(OPTION_REPLACE_CMDLINE) {
        config = config.cmdline(cmdline);
    } else if !cmdline.is_empty() {
        config = config.cmdline_append(cmdline);
    }
    if let Some((image, cmdline)) = PENDING_HYPERVISOR.with(|hypervisor| hypervisor.take()) {
        config = config.hypervisor(image);
        if !cmdline.is_empty() {
            config = config.hypervisor_cmdline(cmdline);
        }
    }
    let (suspend, resume) = PENDING_SNAPSHOTS.with(|pending| pending.replace((false, false)));
    if suspend {
        config = config.suspend_to(HostSnapshotSink);
    }
    if resume {
        config = config.resume_from(HostSnapshotSource);
    }
    if let Some((image, max_bytes)) = PENDING_JIT_CACHE.with(|pending| pending.take())
        && max_bytes > 0
    {
        let store = HostJitCacheStore {
            initial: Some(image),
        };
        config = config.jit_cache(store, max_bytes);
    }
    let nvram = PENDING_NVRAM.with(|nvram| nvram.take());
    let (firmware, image) = PENDING_FIRMWARE.with(|firmware| firmware.take());
    if let Some(log) = nvram {
        // Any firmware: the TPM keeps its state in the store too, as on the native engine.
        let length = log.len() as u64;
        match LogKeyValueStore::new(HostNvram {
            initial: log,
            length,
        }) {
            Ok(store) => config = config.key_value_store(store),
            Err(error) => {
                set_error(format!("NVRAM: {error}"));
                return 1;
            }
        }
    } else if firmware == FIRMWARE_UEFI {
        // The variables (`BootOrder`, what `efibootmgr` writes) then survive a guest reset,
        // though not the page: nothing here is kept across loads.
        config = config.key_value_store(MemoryKeyValueStore::new());
    }
    config = match firmware {
        FIRMWARE_UEFI => config
            .uefi_firmware(image)
            .secure_boot(option(OPTION_SECURE_BOOT)),
        FIRMWARE_BIOS => config.boot_disk(true),
        FIRMWARE_REAL_MODE => config.firmware(image),
        _ => config,
    };
    let mut machine = match EmulatedMachine::new(config) {
        Ok(machine) => machine,
        Err(error) => {
            set_error(error.to_string());
            return 1;
        }
    };
    let console = machine.console();
    console.resize(cols, rows);
    console.on_output(|bytes| unsafe { host_output(bytes.as_ptr(), bytes.len()) });
    if let Err(error) = machine.start() {
        set_error(error.to_string());
        return 1;
    }
    STOP.with(|stop| *stop.borrow_mut() = Some(machine.stop_handle()));
    let (display, input) = (machine.display(), machine.input());
    SCREEN.with(|screen| {
        *screen.borrow_mut() = (display.is_some() || input.is_some()).then(|| ScreenLink {
            display,
            input,
            mirror: ScreenMirror::new(),
            sent_cursor: 0,
            last_frame_ms: f64::NEG_INFINITY,
            rects: Vec::new(),
        });
    });
    NETWORK.with(|slot| {
        *slot.borrow_mut() = network.zip(machine.net()).map(|(pending, net)| {
            // The sequence numbers only keep connections apart; any value does.
            let mut isn_seed = [0u8; 4];
            unsafe { host_random(isn_seed.as_mut_ptr(), isn_seed.len()) };
            NetLink {
                net,
                agent: pending.agent,
                gateway: Gateway::new(GatewayConfig {
                    policy: GatewayPolicy::Segment {
                        resolver: pending.resolver,
                    },
                    isn_seed: u32::from_le_bytes(isn_seed),
                }),
                wisp: WispClient::new(),
                frame: vec![0; SEGMENT_FRAME_MAX],
                wisp_record: vec![0; WISP_RECORD_MAX],
                reported: None,
                reported_wisp: None,
            }
        });
    });
    GPU.with(|slot| *slot.borrow_mut() = gpu.map(gpu::GpuPump::new));
    JIT_CACHE.with(|slot| {
        *slot.borrow_mut() = machine
            .jit_cache()
            .map(|cache| (cache, now_ms() + JIT_CACHE_SAVE_MS))
    });
    MACHINE.with(|slot| *slot.borrow_mut() = Some(machine));
    0
}

fn poll(console: &uemulator::ConsoleHandle, idle: bool) {
    static POLLS: AtomicU32 = AtomicU32::new(0);
    if !idle
        && !POLLS
            .fetch_add(1, Ordering::Relaxed)
            .is_multiple_of(POLL_INPUT_EVERY)
    {
        return;
    }
    let mut chunk = [0u8; INPUT_CHUNK];
    loop {
        let count = unsafe { host_input(chunk.as_mut_ptr(), chunk.len()) };
        if count > 0 {
            console.write(&chunk[..count]);
        }
        if count < chunk.len() {
            break;
        }
    }
    let mut size = [0u16; 2];
    if unsafe { host_resize(size.as_mut_ptr()) } != 0 {
        console.resize(size[0], size[1]);
    }
    SCREEN.with(|screen| {
        if let Some(link) = screen.borrow_mut().as_mut() {
            link.deliver_input();
            link.send_screen();
        }
    });
    NETWORK.with(|network| {
        if let Some(link) = network.borrow_mut().as_mut() {
            link.pump();
        }
    });
    GPU.with(|gpu| {
        if let Some(pump) = gpu.borrow_mut().as_mut() {
            pump.pump();
        }
    });
    JIT_CACHE.with(|cache| {
        if let Some((cache, next_save)) = cache.borrow_mut().as_mut() {
            let now = now_ms();
            if now >= *next_save {
                cache.save();
                *next_save = now + JIT_CACHE_SAVE_MS;
            }
        }
    });
    let request = unsafe { host_should_stop() };
    if request != 0 {
        STOP.with(|stop| {
            if let Some(stop) = &*stop.borrow() {
                if request == SUSPEND_REQUESTED {
                    stop.suspend();
                } else {
                    stop.stop();
                }
            }
        });
    }
    if idle {
        unsafe { host_idle() };
    }
}

impl ScreenLink {
    /// Hands the page's keyboard and pointer events to the guest.
    fn deliver_input(&mut self) {
        let mut records = [0i32; EVENTS_PER_POLL * EVENT_WORDS];
        loop {
            let count = unsafe { host_input_events(records.as_mut_ptr(), EVENTS_PER_POLL) };
            for [kind, first, second] in records[..count * EVENT_WORDS].as_chunks::<EVENT_WORDS>().0
            {
                self.apply(*kind, *first, *second);
            }
            if count < EVENTS_PER_POLL {
                break;
            }
        }
    }

    fn apply(&self, kind: i32, first: i32, second: i32) {
        const BUTTONS: [PointerButton; 5] = [
            PointerButton::Left,
            PointerButton::Right,
            PointerButton::Middle,
            PointerButton::Side,
            PointerButton::Extra,
        ];
        let non_negative = |value: i32| value.max(0) as u32;
        if kind == EVENT_REQUEST_SIZE {
            if let Some(display) = &self.display {
                display.request_size(non_negative(first), non_negative(second));
            }
            return;
        }
        let Some(input) = &self.input else {
            return;
        };
        // A full queue (a guest that is not reading) drops the event, as a real keyboard
        // controller would.
        match kind {
            EVENT_KEY => {
                if let Ok(usage) = u16::try_from(first) {
                    input.key_usb(usage, second != 0);
                }
            }
            EVENT_POINTER_MOVE => {
                input.pointer_move(non_negative(first), non_negative(second));
            }
            EVENT_POINTER_BUTTON => {
                if let Some(button) = usize::try_from(first).ok().and_then(|i| BUTTONS.get(i)) {
                    input.pointer_button(*button, second != 0);
                }
            }
            EVENT_WHEEL => {
                input.scroll(first);
            }
            EVENT_RELEASE_ALL => input.release_all(),
            _ => {}
        }
    }

    /// Sends what changed on the screen since the page's last frame, once the page has drawn
    /// that one and `FRAME_INTERVAL_MS` has passed; and the pointer image when it changed.
    fn send_screen(&mut self) {
        let Some(display) = &self.display else {
            return;
        };
        let (cursor_generation, cursor) = display.cursor();
        if cursor_generation != self.sent_cursor {
            self.sent_cursor = cursor_generation;
            send_cursor(&cursor);
        }
        let now = unsafe { host_now_ms() };
        if now - self.last_frame_ms < FRAME_INTERVAL_MS {
            return;
        }
        match unsafe { host_frame_ready() } {
            FRAME_READY_NOT => return,
            FRAME_READY_RESEND => self.mirror = ScreenMirror::new(),
            _ => {}
        }
        // A new mirror syncs as the whole screen: the page starts with no picture at all, even
        // when the guest has not drawn anything yet.
        let Some(rects) = display.sync_mirror(&mut self.mirror) else {
            return;
        };
        if rects.is_empty() {
            // Flushed, but every pixel is what the page already has.
            return;
        }
        self.last_frame_ms = now;
        self.rects.clear();
        for rect in rects {
            self.rects
                .extend_from_slice(&[rect.x, rect.y, rect.width, rect.height]);
        }
        let (width, height) = self.mirror.size();
        unsafe {
            host_frame(
                width,
                height,
                self.rects.as_ptr(),
                self.rects.len() / RECT_WORDS,
                self.mirror.pixels().as_ptr(),
                self.mirror.stride(),
            )
        };
    }
}

impl NetLink {
    /// Moves every frame waiting on either side through the agent or the gateway, the Wisp
    /// server's messages into the gateway and its streams' bytes back out, then sends what all of
    /// it produced. The order is the `WispClient` contract: the server's messages, the guest's
    /// frames, `WispClient::pump`, `Gateway::poll`.
    fn pump(&mut self) {
        let now = now_ms();
        self.agent
            .set_serving(unsafe { host_net_serving() } != 0, now);
        self.take_wisp_records(now);
        loop {
            let mut from = 0u32;
            let len =
                unsafe { host_net_recv(self.frame.as_mut_ptr(), self.frame.len(), &mut from) };
            if len == 0 {
                break;
            }
            self.agent.from_segment(from, &self.frame[..len], now);
        }
        while let Some(frame) = self.net.try_recv_frame() {
            if self.gateway.takes_frame(&frame) {
                self.gateway.from_guest(&frame, now);
            } else {
                self.agent.from_guest(&frame, now);
            }
        }
        self.wisp.pump(&mut self.gateway, now);
        self.gateway.poll(now);
        self.agent.tick(now);
        // A full receive queue (a guest whose driver is not up) drops the agent's frame, as a
        // NIC without receive buffers would.
        for frame in self.agent.take_for_guest() {
            self.net.send_frame(&frame);
        }
        // The gateway's are kept for the next pump instead: they carry stream bytes the Wisp
        // server will not send again. `Gateway::poll` stops taking remote data while they pile up.
        while let Some(frame) = self.gateway.pop_for_guest() {
            let queued = match frame.segment_size {
                Some(size) => self.net.send_tcp_segment(&frame.bytes, size),
                None => self.net.send_frame(&frame.bytes),
            };
            if !queued {
                self.gateway.requeue_for_guest(frame);
                break;
            }
        }
        let outgoing = self.agent.take_for_segment();
        if !outgoing.is_empty() {
            for (destination, frame) in &outgoing {
                let (destination, tab) = match destination {
                    SegmentDestination::Everyone => (DESTINATION_EVERYONE, 0),
                    SegmentDestination::Tab(tab) => (DESTINATION_TAB, *tab),
                    SegmentDestination::Server => (DESTINATION_SERVER, 0),
                };
                unsafe { host_net_send(frame.as_ptr(), frame.len(), destination, tab) };
            }
            unsafe { host_net_flush() };
        }
        let messages = self.wisp.take_messages();
        if !messages.is_empty() {
            for message in &messages {
                unsafe { host_wisp_send(message.as_ptr(), message.len()) };
            }
            unsafe { host_wisp_flush() };
        }
        let status = self.agent.status();
        if self.reported != Some(status) {
            self.reported = Some(status);
            let address = status.address.map_or(0, u32::from_be_bytes);
            unsafe { host_net_status(address, status.peers as u32, i32::from(status.serving)) };
        }
        let wisp = self.wisp.status();
        if self.reported_wisp != Some(wisp) {
            self.reported_wisp = Some(wisp);
            let state = match wisp.state {
                WispState::Disconnected => WISP_STATE_DISCONNECTED,
                WispState::Connecting => WISP_STATE_CONNECTING,
                WispState::Ready => WISP_STATE_READY,
            };
            let reason = wisp
                .last_close_reason
                .map_or(WISP_NO_CLOSE_REASON, i32::from);
            unsafe { host_wisp_status(state, reason) };
        }
    }

    /// Hands the client everything the page wrote into the wisp ring, in order. Nothing in it
    /// may be skipped: a lost message would corrupt a guest's TCP stream.
    fn take_wisp_records(&mut self, now: u64) {
        loop {
            let mut event = 0u32;
            let len = unsafe {
                host_wisp_recv(
                    self.wisp_record.as_mut_ptr(),
                    self.wisp_record.len(),
                    &mut event,
                )
            };
            let Ok(len) = usize::try_from(len) else {
                break;
            };
            match (event, self.wisp_record.get(..len)) {
                (WISP_EVENT_CONNECTING, _) => self.wisp.connecting(now),
                (WISP_EVENT_MESSAGE, Some(message)) => {
                    self.wisp.from_server(message, &mut self.gateway)
                }
                // A record longer than the buffer breaks `host_wisp_recv`'s contract; the
                // stream it belonged to cannot be trusted, so neither can the connection.
                (WISP_EVENT_MESSAGE, None) | (WISP_EVENT_LOST, _) => {
                    self.wisp.connection_lost(&mut self.gateway)
                }
                _ => {}
            }
        }
    }
}

fn send_cursor(cursor: &Cursor) {
    let none = core::ptr::null();
    match cursor {
        Cursor::Host => unsafe { host_cursor(CURSOR_HOST, 0, 0, 0, 0, none, 0) },
        Cursor::Hidden => unsafe { host_cursor(CURSOR_HIDDEN, 0, 0, 0, 0, none, 0) },
        Cursor::Image(image) => {
            // Blue, green, red, alpha to red, green, blue, alpha; the alpha stays.
            let mut pixels = image.pixels.clone();
            for pixel in pixels.as_chunks_mut::<BYTES_PER_PIXEL>().0 {
                pixel.swap(0, 2);
            }
            unsafe {
                host_cursor(
                    CURSOR_IMAGE,
                    image.width,
                    image.height,
                    image.hot_x,
                    image.hot_y,
                    pixels.as_ptr(),
                    pixels.len(),
                )
            };
        }
    }
}

/// Runs the guest on this thread until it exits and returns an `EXIT_*` code. For
/// `EXIT_INTERNAL` the message is in `uw_error_*`. The machine is gone afterwards; build a new one
/// to boot again.
#[unsafe(no_mangle)]
pub extern "C" fn uw_run() -> i32 {
    let Some(mut machine) = MACHINE.with(|slot| slot.borrow_mut().take()) else {
        return EXIT_NO_MACHINE;
    };
    let reason = machine.wait();
    STOP.with(|slot| *slot.borrow_mut() = None);
    SCREEN.with(|slot| *slot.borrow_mut() = None);
    NETWORK.with(|slot| *slot.borrow_mut() = None);
    GPU.with(|slot| *slot.borrow_mut() = None);
    JIT_CACHE.with(|slot| *slot.borrow_mut() = None);
    match reason {
        ExitReason::Shutdown => EXIT_SHUTDOWN,
        ExitReason::Reset => EXIT_RESET,
        ExitReason::TripleFault => EXIT_TRIPLE_FAULT,
        ExitReason::Stopped => EXIT_STOPPED,
        ExitReason::Suspended => EXIT_SUSPENDED,
        ExitReason::SuspendFailed(message) => {
            set_error(message);
            EXIT_SUSPEND_FAILED
        }
        ExitReason::ResumeFailed(message) => {
            set_error(message);
            EXIT_RESUME_FAILED
        }
        ExitReason::Internal(message) => {
            set_error(message);
            EXIT_INTERNAL
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn uw_error_ptr() -> *const u8 {
    LAST_ERROR.with(|error| error.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn uw_error_len() -> usize {
    LAST_ERROR.with(|error| error.borrow().len())
}
