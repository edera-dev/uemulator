//! The host side of the graphical console: `DisplayHandle` shows what the guest's screen holds,
//! `InputHandle` feeds it a keyboard and an absolute pointer. Both are frontends' only contact
//! with the machine (the CLI's web viewer, the web page, a native window later), so nothing here
//! knows how the pixels are shown or where the keys come from. A machine may have either without
//! the other (`MachineConfig::display`, `MachineConfig::input`). Layout and protocol choices are
//! in `docs/plans/24-display-input.md`.
//!
//! Locking: the devices publish into these handles while they hold the device lock; a frontend
//! takes only the handle's own lock, never the device lock, so a slow frontend cannot stall the
//! guest beyond the copy it is making.

#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;
use alloc::collections::VecDeque;
use core::sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;

use crate::sync::{Arc, Condvar, Mutex};

/// Bytes per pixel of every frame a `DisplayHandle` hands out.
pub const BYTES_PER_PIXEL: usize = 4;

/// The screen size a machine starts with unless `MachineConfig::display_size` says otherwise:
/// 16:10, what OVMF picks on QEMU, and the 8x16 font of the firmware's text console at twice its
/// size fills it with exactly 80x25 cells.
pub(crate) const DEFAULT_WIDTH: u32 = 1280;
pub(crate) const DEFAULT_HEIGHT: u32 = 800;
/// Bounds on `display_size` and on a size a frontend requests. The upper one is what the boot
/// framebuffer and the guest's resources are budgeted for (`dev/vgpu.rs`).
pub(crate) const MIN_WIDTH: u32 = 320;
pub(crate) const MIN_HEIGHT: u32 = 200;
pub(crate) const MAX_WIDTH: u32 = 2560;
pub(crate) const MAX_HEIGHT: u32 = 1600;
/// The smallest and biggest (width, height) `MachineConfig::display_size` accepts.
pub const MIN_DISPLAY_SIZE: (u32, u32) = (MIN_WIDTH, MIN_HEIGHT);
pub const MAX_DISPLAY_SIZE: (u32, u32) = (MAX_WIDTH, MAX_HEIGHT);

/// How many recent damage rectangles are kept for `update_since`. A frontend further behind than
/// this gets the whole screen, which is always correct, just bigger.
const DAMAGE_HISTORY: usize = 64;

/// Side of the square tiles `DisplayHandle::sync_mirror` compares. A change as small as a text
/// cursor costs one tile on the wire; smaller tiles would cut that further but give frontends
/// more, smaller rectangles to encode and draw, each with its own overhead.
const MIRROR_TILE: u32 = 64;

/// Range of the tablet's absolute axes as the guest sees them (`ABS_X`, `ABS_Y`), the one QEMU's
/// virtio tablet uses. Fixed, so a mode change needs no new device configuration: pointer
/// positions are scaled from screen pixels into it.
pub(crate) const POINTER_AXIS_MAX: u32 = 0x7fff;

/// Input batches waiting for the guest per device. A guest whose driver is not up yet (or that
/// stopped reading) gets the oldest ones once it reads again; beyond this new input is refused.
const INPUT_QUEUE_BATCHES: usize = 256;

/// Linux input event types and codes (`include/uapi/linux/input-event-codes.h`) that the devices
/// send.
pub(crate) const EV_SYN: u16 = 0x00;
pub(crate) const EV_KEY: u16 = 0x01;
pub(crate) const EV_REL: u16 = 0x02;
pub(crate) const EV_ABS: u16 = 0x03;
pub(crate) const SYN_REPORT: u16 = 0;
pub(crate) const REL_WHEEL: u16 = 0x08;
pub(crate) const ABS_X: u16 = 0x00;
pub(crate) const ABS_Y: u16 = 0x01;
pub(crate) const BTN_LEFT: u16 = 0x110;
pub(crate) const BTN_RIGHT: u16 = 0x111;
pub(crate) const BTN_MIDDLE: u16 = 0x112;
pub(crate) const BTN_SIDE: u16 = 0x113;
pub(crate) const BTN_EXTRA: u16 = 0x114;
/// Key codes the keyboard accepts and advertises: `KEY_ESC` (1) up to 255, which covers every
/// key of a PC keyboard and the multimedia keys; codes above are buttons and exotic keys.
pub(crate) const KEY_CODE_MAX: u16 = 0xff;
const KEY_PRESSED: u32 = 1;
const KEY_RELEASED: u32 = 0;

/// A rectangle of the screen in pixels, origin top left.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Snapshot)]
#[snapshot(new)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// The smallest rectangle holding both; an empty one does not count.
    pub fn union(&self, other: &Rect) -> Rect {
        if self.is_empty() {
            return *other;
        }
        if other.is_empty() {
            return *self;
        }
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        let right = (self.x + self.width).max(other.x + other.width);
        let bottom = (self.y + self.height).max(other.y + other.height);
        Rect {
            x,
            y,
            width: right - x,
            height: bottom - y,
        }
    }

    /// The part inside a `width` x `height` screen.
    pub(crate) fn clipped(&self, width: u32, height: u32) -> Rect {
        let x = self.x.min(width);
        let y = self.y.min(height);
        Rect {
            x,
            y,
            width: self.width.min(width - x),
            height: self.height.min(height - y),
        }
    }
}

/// A copy of the whole screen. `pixels` holds `height` rows of `width` pixels with no padding;
/// each pixel is four bytes, blue, green, red and one unused byte (little-endian XRGB8888, what
/// UEFI's GOP calls `PixelBlueGreenRedReserved8BitPerColor` and DRM `XRGB8888`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// The screen's change counter when the copy was made (`DisplayHandle::generation`).
    pub generation: u64,
    pub pixels: Vec<u8>,
}

/// What changed since a frontend last looked (`DisplayHandle::update_since`). The pixels of
/// `rect` were written to the caller's buffer, packed: `rect.height` rows of `rect.width` pixels
/// in `Frame`'s format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameUpdate {
    pub generation: u64,
    /// The screen size now; when it changed, `rect` is the whole screen.
    pub width: u32,
    pub height: u32,
    pub rect: Rect,
}

/// A frontend's copy of the screen as it last showed it. `DisplayHandle::sync_mirror` brings it
/// up to date and returns only the parts whose pixels really differ, by comparing tiles: the
/// damage history is a union of what the guest flushed (a blinking cursor and a clock in
/// opposite corners are the whole screen), and guests flush more than they change. Everything a
/// frontend then encodes, transfers and uploads is only what is new to it.
#[derive(Clone, Debug, Default)]
pub struct ScreenMirror {
    width: u32,
    height: u32,
    /// The screen generation copied; `None` before the first sync.
    generation: Option<u64>,
    pixels: Vec<u8>,
}

impl ScreenMirror {
    /// An empty mirror: its first sync copies, and returns, the whole screen.
    pub fn new() -> ScreenMirror {
        ScreenMirror::default()
    }

    /// The size of the screen copied, (0, 0) before the first sync.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn generation(&self) -> Option<u64> {
        self.generation
    }

    /// The copy: `height` rows of `width` pixels in `Frame`'s format, with no padding.
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Bytes from one row of `pixels` to the next.
    pub fn stride(&self) -> usize {
        self.width as usize * BYTES_PER_PIXEL
    }

    /// Writes the pixels of `rect` (inside the copy) into `out`, replacing what was there:
    /// `rect.height` rows of `rect.width` pixels, packed, as `update_since` gives them.
    pub fn copy_rect(&self, rect: Rect, out: &mut Vec<u8>) {
        let rect = rect.clipped(self.width, self.height);
        let row_bytes = rect.width as usize * BYTES_PER_PIXEL;
        out.clear();
        out.reserve(row_bytes * rect.height as usize);
        for row in rect.y..rect.y + rect.height {
            let start = row as usize * self.stride() + rect.x as usize * BYTES_PER_PIXEL;
            out.extend_from_slice(&self.pixels[start..start + row_bytes]);
        }
    }
}

/// `left == right`, eight bytes at a time. Slice equality is a `memcmp` call, which on wasm32 is
/// compiler-builtins' byte loop: five times slower for a whole screen (1.4 ms against 0.27 ms
/// for 1280x800 under Node), and on the web the comparison runs on the guest's only thread.
/// Natively the two are within 0.05 ms of each other.
fn same_bytes(left: &[u8], right: &[u8]) -> bool {
    const WORD: usize = core::mem::size_of::<u64>();
    let (left_words, left_tail) = left.as_chunks::<WORD>();
    let (right_words, right_tail) = right.as_chunks::<WORD>();
    left.len() == right.len()
        && left_tail == right_tail
        && left_words
            .iter()
            .zip(right_words)
            .all(|(a, b)| u64::from_ne_bytes(*a) == u64::from_ne_bytes(*b))
}

/// Compares the tiles of `screen` that meet `damage` with `mirror` (both `width` x `height`),
/// copies the ones that differ into `mirror`, and returns them as rectangles: each run of changed
/// tiles in a row of tiles, grown down through the rows below that have a run with the same
/// columns. Rectangles never overlap and are clipped to the screen.
fn sync_tiles(
    screen: &[u8],
    mirror: &mut [u8],
    width: u32,
    height: u32,
    damage: Rect,
) -> Vec<Rect> {
    let stride = width as usize * BYTES_PER_PIXEL;
    let first_column = damage.x / MIRROR_TILE;
    let last_column = (damage.x + damage.width - 1) / MIRROR_TILE;
    let mut done = Vec::new();
    // Rectangles that reach the bottom of the previous row of tiles and may grow into this one.
    let mut growing: Vec<Rect> = Vec::new();
    for tile_row in damage.y / MIRROR_TILE..=(damage.y + damage.height - 1) / MIRROR_TILE {
        let top = tile_row * MIRROR_TILE;
        let bottom = (top + MIRROR_TILE).min(height);
        let mut runs = Vec::new();
        let mut run_start = None;
        // One past the last column ends a run still open at the right edge.
        for column in first_column..=last_column + 1 {
            let changed = column <= last_column && {
                let left = (column * MIRROR_TILE) as usize * BYTES_PER_PIXEL;
                let right = ((column + 1) * MIRROR_TILE).min(width) as usize * BYTES_PER_PIXEL;
                // Rows above the first that differs are equal; from there on they are copied.
                let mut differs = false;
                for row in top as usize..bottom as usize {
                    let span = row * stride + left..row * stride + right;
                    differs = differs || !same_bytes(&screen[span.clone()], &mirror[span.clone()]);
                    if differs {
                        mirror[span.clone()].copy_from_slice(&screen[span]);
                    }
                }
                differs
            };
            match (changed, run_start) {
                (true, None) => run_start = Some(column),
                (false, Some(start)) => {
                    let x = start * MIRROR_TILE;
                    runs.push(Rect {
                        x,
                        y: top,
                        width: (column * MIRROR_TILE).min(width) - x,
                        height: bottom - top,
                    });
                    run_start = None;
                }
                _ => {}
            }
        }
        let mut next = Vec::with_capacity(runs.len());
        for run in runs {
            match growing
                .iter()
                .position(|above| (above.x, above.width) == (run.x, run.width))
            {
                Some(index) => {
                    let mut above = growing.swap_remove(index);
                    above.height += run.height;
                    next.push(above);
                }
                None => next.push(run),
            }
        }
        done.append(&mut growing);
        growing = next;
    }
    done.append(&mut growing);
    done
}

/// Called with the new generation after each change, see `DisplayHandle::on_update`.
type UpdateFn = Arc<dyn Fn(u64) + Send + Sync>;

/// Largest pointer image kept, per side. Linux's virtio_gpu uses 64x64; the bound only stops a
/// guest from making every frontend ship a screen-sized cursor.
pub(crate) const MAX_CURSOR_SIDE: u32 = 256;

/// A pointer image the guest drew (`Cursor::Image`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CursorImage {
    pub width: u32,
    pub height: u32,
    /// The pixel of the image that is the pointer's position.
    pub hot_x: u32,
    pub hot_y: u32,
    /// `height` rows of `width` pixels with no padding, each blue, green, red, alpha (straight
    /// alpha, not premultiplied: DRM's ARGB8888 as Linux hands it over).
    pub pixels: Vec<u8>,
}

/// What the pointer should look like over the screen (`DisplayHandle::cursor`). The guest's
/// pointer is never composited into the frames: the tablet puts it exactly under the host's, so
/// a frontend shows the image as its own pointer and pointer moves cost no screen updates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Cursor {
    /// The guest has no pointer of its own (a text console, the firmware, no GPU driver): show
    /// the host's.
    #[default]
    Host,
    /// The guest hid its pointer (a desktop over a full-screen game, a text field being typed in).
    Hidden,
    Image(CursorImage),
}

/// Where the picture on the screen comes from (`DisplayHandle::scanout_source`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScanoutSource {
    /// The handle's pixels are the picture: the firmware's framebuffer or a 2D resource of the
    /// guest's GPU driver. Everything a machine without `MachineConfig::gpu` ever shows.
    #[default]
    Pixels,
    /// A 3D resource the GPU renderer holds is the picture (`GpuCommand::SetScanout`). The
    /// handle's pixels are black at the scanout's size unless the host reads the resource back
    /// and publishes it (`DisplayHandle::publish_scanout`); a frontend that shows the renderer's
    /// output itself (the web page's render worker) shows that instead.
    Gpu(GpuScanout),
}

/// A GPU scanout as `ScanoutSource::Gpu` reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuScanout {
    /// The resource shown, the id `GpuCommand::SetScanout` and `Flush` carry.
    pub resource: u32,
    /// The part of the resource shown, in its pixels; the screen is this size.
    pub rect: Rect,
    /// Goes up with every flush of the resource and every change of what is shown, and never
    /// repeats for the handle's lifetime, so it tells whether a readback is up to date.
    pub generation: u64,
    /// What the guest flushed, in screen coordinates, since pixels were last published for an
    /// up-to-date `generation`; the whole screen when the scanout starts.
    pub damage: Rect,
}

struct Screen {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    generation: u64,
    /// (generation, rectangle) of the latest changes, oldest first.
    damage: VecDeque<(u64, Rect)>,
    /// Generation that changed the size; anyone who last looked before it needs everything.
    resized_at: u64,
    /// A size the host asked the guest to switch to, until the GPU device takes it.
    requested_size: Option<(u32, u32)>,
    cursor: Cursor,
    /// Goes up with every change of `cursor`, independent of `generation`.
    cursor_generation: u64,
    source: ScanoutSource,
    /// Last `GpuScanout::generation` handed out; independent of `generation`, which counts
    /// changes of the pixels.
    scanout_generation: u64,
}

impl Screen {
    fn new(width: u32, height: u32) -> Screen {
        Screen {
            width,
            height,
            pixels: vec![0; width as usize * height as usize * BYTES_PER_PIXEL],
            generation: 0,
            damage: VecDeque::new(),
            resized_at: 0,
            requested_size: None,
            cursor: Cursor::Host,
            cursor_generation: 0,
            source: ScanoutSource::Pixels,
            scanout_generation: 0,
        }
    }

    fn full(&self) -> Rect {
        Rect {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        }
    }

    /// Changes the pixels as `DisplayHandle::publish` describes and returns the new generation,
    /// or None when nothing changed.
    fn paint(
        &mut self,
        width: u32,
        height: u32,
        paint: impl FnOnce(&mut [u8], usize) -> Option<Rect>,
    ) -> Option<u64> {
        let resized = (self.width, self.height) != (width, height);
        if resized {
            self.width = width;
            self.height = height;
            self.pixels.clear();
            self.pixels
                .resize(width as usize * height as usize * BYTES_PER_PIXEL, 0);
        }
        let stride = self.stride();
        let painted = paint(&mut self.pixels, stride).map(|rect| rect.clipped(width, height));
        let rect = match painted {
            _ if resized => self.full(),
            Some(rect) if !rect.is_empty() => rect,
            _ => return None,
        };
        self.generation += 1;
        let generation = self.generation;
        if resized {
            self.resized_at = generation;
        }
        if self.damage.len() == DAMAGE_HISTORY {
            self.damage.pop_front();
        }
        self.damage.push_back((generation, rect));
        Some(generation)
    }

    fn stride(&self) -> usize {
        self.width as usize * BYTES_PER_PIXEL
    }

    /// What changed after `generation`, or `None` when nothing did.
    fn damage_since(&self, generation: u64) -> Option<Rect> {
        if generation >= self.generation {
            return None;
        }
        let full = Rect {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        };
        // The history must reach back to the generation right after the caller's, or changes
        // in between are unknown.
        let oldest_known = self.damage.front().map_or(u64::MAX, |(oldest, _)| *oldest);
        if generation < self.resized_at || oldest_known > generation + 1 {
            return Some(full);
        }
        Some(
            self.damage
                .iter()
                .filter(|(changed, _)| *changed > generation)
                .fold(Rect::default(), |all, (_, rect)| all.union(rect)),
        )
    }
}

pub(crate) struct DisplayShared {
    screen: Mutex<Screen>,
    changed: Condvar,
    callbacks: Mutex<Vec<UpdateFn>>,
    /// Set while the guest's virtio-gpu driver owns the screen (it has set a scanout and the
    /// device was not reset since); the boot framebuffer is not scanned then. See `dev/bootfb.rs`.
    virtio_owns_screen: AtomicBool,
}

impl Default for DisplayShared {
    fn default() -> Self {
        DisplayShared {
            screen: Mutex::new(Screen::new(DEFAULT_WIDTH, DEFAULT_HEIGHT)),
            changed: Condvar::new(),
            callbacks: Mutex::new(Vec::new()),
            virtio_owns_screen: AtomicBool::new(false),
        }
    }
}

/// The guest's screen as frontends see it, shared by clones. Obtained from
/// `EmulatedMachine::display()`; survives guest reboots.
#[derive(Clone, Default)]
pub struct DisplayHandle {
    pub(crate) shared: Arc<DisplayShared>,
}

impl DisplayHandle {
    pub(crate) fn with_size(width: u32, height: u32) -> DisplayHandle {
        DisplayHandle {
            shared: Arc::new(DisplayShared {
                screen: Mutex::new(Screen::new(width, height)),
                ..DisplayShared::default()
            }),
        }
    }

    /// Current screen size in pixels.
    pub fn size(&self) -> (u32, u32) {
        let screen = self.shared.screen.lock().unwrap();
        (screen.width, screen.height)
    }

    /// A counter that goes up with every change of the screen's contents or size, starting at 0
    /// for the blank screen a machine starts with.
    pub fn generation(&self) -> u64 {
        self.shared.screen.lock().unwrap().generation
    }

    /// A copy of the whole screen.
    pub fn frame(&self) -> Frame {
        let screen = self.shared.screen.lock().unwrap();
        Frame {
            width: screen.width,
            height: screen.height,
            generation: screen.generation,
            pixels: screen.pixels.clone(),
        }
    }

    /// The part of the screen that changed after `generation` (0 to start from the blank screen,
    /// or what a previous `FrameUpdate` returned), its pixels written into `pixels` (replacing
    /// what was there). `None` when nothing changed. Unknown history (a frontend far behind, a
    /// size change) gives the whole screen.
    pub fn update_since(&self, generation: u64, pixels: &mut Vec<u8>) -> Option<FrameUpdate> {
        let screen = self.shared.screen.lock().unwrap();
        let rect = screen.damage_since(generation)?;
        pixels.clear();
        let row_bytes = rect.width as usize * BYTES_PER_PIXEL;
        pixels.reserve(row_bytes * rect.height as usize);
        let stride = screen.stride();
        for row in rect.y..rect.y + rect.height {
            let start = row as usize * stride + rect.x as usize * BYTES_PER_PIXEL;
            pixels.extend_from_slice(&screen.pixels[start..start + row_bytes]);
        }
        Some(FrameUpdate {
            generation: screen.generation,
            width: screen.width,
            height: screen.height,
            rect,
        })
    }

    /// Brings `mirror` up to date with the screen and returns the parts that differ from what it
    /// held (see `ScreenMirror`): `None` when the screen has not changed since the mirror's
    /// generation, no rectangles when it changed back to what the mirror holds. A new mirror,
    /// or one of another size, gets the whole screen as one rectangle. The comparison runs
    /// under the handle's lock, as `update_since`'s copy does; it reads only the damaged tiles.
    pub fn sync_mirror(&self, mirror: &mut ScreenMirror) -> Option<Vec<Rect>> {
        let screen = self.shared.screen.lock().unwrap();
        let full = Rect {
            x: 0,
            y: 0,
            width: screen.width,
            height: screen.height,
        };
        let same_size = (mirror.width, mirror.height) == (screen.width, screen.height);
        let damage = match mirror.generation {
            Some(generation) if same_size => screen.damage_since(generation)?,
            _ => {
                mirror.width = screen.width;
                mirror.height = screen.height;
                mirror.generation = Some(screen.generation);
                mirror.pixels.clear();
                mirror.pixels.extend_from_slice(&screen.pixels);
                return Some(vec![full]);
            }
        };
        mirror.generation = Some(screen.generation);
        if damage.is_empty() {
            return Some(Vec::new());
        }
        Some(sync_tiles(
            &screen.pixels,
            &mut mirror.pixels,
            screen.width,
            screen.height,
            damage,
        ))
    }

    /// Waits until the generation is past `generation` or `timeout` passes, and returns the
    /// generation then. Waits once, so it may return early; a cursor change also ends the wait
    /// (with the generation unchanged), so a frontend that shows the cursor checks
    /// `cursor` after it. A freestanding host has no threads to wait for and gets the current
    /// value at once; it polls or uses `on_update`.
    pub fn wait_for_update(&self, generation: u64, timeout: Duration) -> u64 {
        let mut screen = self.shared.screen.lock().unwrap();
        if screen.generation <= generation {
            screen = self.shared.changed.wait_timeout(screen, timeout).unwrap().0;
        }
        screen.generation
    }

    /// Calls `notify` with the generation after every change of the screen or the cursor. It
    /// runs on the thread that runs the devices, while the device lock is held: it must return
    /// quickly and must not call into the machine or this handle (signal a frontend thread
    /// instead). Callbacks add up; they live as long as the handle's last clone.
    pub fn on_update(&self, notify: impl Fn(u64) + Send + Sync + 'static) {
        self.shared.callbacks.lock().unwrap().push(Arc::new(notify));
    }

    /// Asks the guest to switch to a `width` x `height` mode, as a monitor hotplug would: the
    /// virtio-gpu device reports it as its preferred mode and signals a display change. The
    /// guest decides whether and when to follow (Linux's console does, a desktop asks its
    /// compositor). Clamped to what the device supports. The firmware's framebuffer keeps the
    /// size the machine was built with.
    pub fn request_size(&self, width: u32, height: u32) {
        let width = width.clamp(MIN_WIDTH, MAX_WIDTH);
        let height = height.clamp(MIN_HEIGHT, MAX_HEIGHT);
        self.shared.screen.lock().unwrap().requested_size = Some((width, height));
    }

    /// The pointer image and its change counter (0 until the guest first sets one).
    pub fn cursor(&self) -> (u64, Cursor) {
        let screen = self.shared.screen.lock().unwrap();
        (screen.cursor_generation, screen.cursor.clone())
    }

    /// Replaces the pointer image; nothing happens when it is the same.
    pub(crate) fn set_cursor(&self, cursor: Cursor) {
        let generation = {
            let mut screen = self.shared.screen.lock().unwrap();
            if screen.cursor == cursor {
                return;
            }
            screen.cursor = cursor;
            screen.cursor_generation += 1;
            self.shared.changed.notify_all();
            screen.generation
        };
        let callbacks = self.shared.callbacks.lock().unwrap().clone();
        for notify in callbacks {
            notify(generation);
        }
    }

    pub(crate) fn take_requested_size(&self) -> Option<(u32, u32)> {
        self.shared.screen.lock().unwrap().requested_size.take()
    }

    pub(crate) fn virtio_owns_screen(&self) -> bool {
        self.shared.virtio_owns_screen.load(Ordering::Acquire)
    }

    pub(crate) fn set_virtio_owns_screen(&self, owns: bool) {
        self.shared
            .virtio_owns_screen
            .store(owns, Ordering::Release);
    }

    /// Changes the screen: `paint` gets the pixels (resized and cleared to black first when the
    /// size changes) and their stride, and returns the rectangle it changed, if any. Bumps the
    /// generation and wakes the frontends only when something changed.
    pub(crate) fn publish(
        &self,
        width: u32,
        height: u32,
        paint: impl FnOnce(&mut [u8], usize) -> Option<Rect>,
    ) {
        let generation = self
            .shared
            .screen
            .lock()
            .unwrap()
            .paint(width, height, paint);
        if let Some(generation) = generation {
            self.notify(generation);
        }
    }

    /// Wakes the frontends: `wait_for_update` and the `on_update` callbacks. Never with the
    /// screen locked; the callbacks may read the handle.
    fn notify(&self, generation: u64) {
        self.shared.changed.notify_all();
        let callbacks = self.shared.callbacks.lock().unwrap().clone();
        for notify in callbacks {
            notify(generation);
        }
    }

    /// Where the picture comes from. While it is `Gpu` the pixels are only what a host
    /// published for it (`publish_scanout`), black until then: never the 2D picture from
    /// before, shown as if it were current.
    pub fn scanout_source(&self) -> ScanoutSource {
        self.shared.screen.lock().unwrap().source
    }

    /// For a host whose renderer reads the scanout back (a native window, the CLI's viewer):
    /// `pixels` are `rect` of the screen (screen coordinates; `rect.height` packed rows of
    /// `rect.width` pixels in `Frame`'s format, top row first whatever the resource's Y
    /// orientation), as the resource stood at `scanout.generation`, from an earlier
    /// `scanout_source`. They are published as a 2D flush would be, and settle the damage when
    /// that generation is still the latest. Refused, changing nothing, when the scanout moved
    /// to another resource or rectangle since (the pixels would be of the wrong picture), or
    /// when `pixels` is short.
    pub fn publish_scanout(&self, scanout: &GpuScanout, rect: Rect, pixels: &[u8]) -> bool {
        // Before anything is touched: a refusal must leave the damage as it was.
        let row_bytes = rect.width as usize * BYTES_PER_PIXEL;
        if pixels.len() < row_bytes * rect.height as usize {
            return false;
        }
        let generation = {
            let mut screen = self.shared.screen.lock().unwrap();
            let ScanoutSource::Gpu(current) = &mut screen.source else {
                return false;
            };
            if (current.resource, current.rect) != (scanout.resource, scanout.rect) {
                return false;
            }
            if current.generation == scanout.generation {
                current.damage = Rect::default();
            }
            let (width, height) = (screen.width, screen.height);
            let clipped = rect.clipped(width, height);
            screen.paint(width, height, |screen, stride| {
                let copied = clipped.width as usize * BYTES_PER_PIXEL;
                for row in 0..clipped.height as usize {
                    let source = row * row_bytes;
                    let target =
                        (clipped.y as usize + row) * stride + clipped.x as usize * BYTES_PER_PIXEL;
                    screen[target..target + copied]
                        .copy_from_slice(&pixels[source..source + copied]);
                }
                Some(clipped)
            })
        };
        if let Some(generation) = generation {
            self.notify(generation);
        }
        true
    }

    /// The scanout shows `rect` of GPU resource `resource`. Coming from the pixels, or from a
    /// GPU scanout of another size, the screen turns black at the new size; a flip between two
    /// resources of the same size (every frame of a KMS program) keeps the last published
    /// picture, which the next one replaces.
    pub(crate) fn set_gpu_scanout(&self, resource: u32, rect: Rect) {
        let (generation, blank) = {
            let mut screen = self.shared.screen.lock().unwrap();
            let same_size = matches!(
                screen.source,
                ScanoutSource::Gpu(shown) if (shown.rect.width, shown.rect.height) == (rect.width, rect.height)
            );
            screen.scanout_generation += 1;
            screen.source = ScanoutSource::Gpu(GpuScanout {
                resource,
                rect,
                generation: screen.scanout_generation,
                damage: Rect {
                    x: 0,
                    y: 0,
                    width: rect.width,
                    height: rect.height,
                },
            });
            (screen.generation, !same_size)
        };
        if blank {
            self.publish(rect.width, rect.height, |pixels, _| {
                pixels.fill(0);
                Some(Rect {
                    x: 0,
                    y: 0,
                    width: rect.width,
                    height: rect.height,
                })
            });
        } else {
            self.notify(generation);
        }
    }

    /// `flushed` (in the resource's pixels) of `resource` changed. Nothing when it is not the
    /// one shown, or the part shown is not touched.
    pub(crate) fn gpu_flush(&self, resource: u32, flushed: Rect) {
        let generation = {
            let mut screen = self.shared.screen.lock().unwrap();
            let next = screen.scanout_generation + 1;
            let ScanoutSource::Gpu(shown) = &mut screen.source else {
                return;
            };
            let left = flushed.x.max(shown.rect.x);
            let top = flushed.y.max(shown.rect.y);
            let right = flushed
                .x
                .saturating_add(flushed.width)
                .min(shown.rect.x + shown.rect.width);
            let bottom = flushed
                .y
                .saturating_add(flushed.height)
                .min(shown.rect.y + shown.rect.height);
            if shown.resource != resource || left >= right || top >= bottom {
                return;
            }
            shown.generation = next;
            shown.damage = shown.damage.union(&Rect {
                x: left - shown.rect.x,
                y: top - shown.rect.y,
                width: right - left,
                height: bottom - top,
            });
            screen.scanout_generation = next;
            screen.generation
        };
        self.notify(generation);
    }

    /// The pixels are the picture again (a 2D scanout, the scanout turned off, a reset). They
    /// keep whatever they hold; the caller presents or blanks next.
    pub(crate) fn set_pixel_source(&self) {
        let generation = {
            let mut screen = self.shared.screen.lock().unwrap();
            if screen.source == ScanoutSource::Pixels {
                return;
            }
            screen.source = ScanoutSource::Pixels;
            screen.generation
        };
        self.notify(generation);
    }
}

/// A pointer button of the tablet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerButton {
    Left,
    Right,
    Middle,
    /// The "back" thumb button.
    Side,
    /// The "forward" thumb button.
    Extra,
}

impl PointerButton {
    pub(crate) const ALL: [PointerButton; 5] = [
        PointerButton::Left,
        PointerButton::Right,
        PointerButton::Middle,
        PointerButton::Side,
        PointerButton::Extra,
    ];

    pub(crate) fn code(self) -> u16 {
        match self {
            PointerButton::Left => BTN_LEFT,
            PointerButton::Right => BTN_RIGHT,
            PointerButton::Middle => BTN_MIDDLE,
            PointerButton::Side => BTN_SIDE,
            PointerButton::Extra => BTN_EXTRA,
        }
    }
}

/// One Linux input event as virtio-input carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InputEvent {
    pub kind: u16,
    pub code: u16,
    pub value: u32,
}

/// Events that belong together, ending with `SYN_REPORT`: the guest sees all of them or none.
pub(crate) type InputBatch = Vec<InputEvent>;

/// Which virtio-input device a batch is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Snapshot)]
#[snapshot(new)]
pub(crate) enum InputDevice {
    Keyboard,
    Tablet,
}

type Notify = Arc<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct InputState {
    keyboard: VecDeque<InputBatch>,
    tablet: VecDeque<InputBatch>,
    /// Keys the guest was told are down, one bit per code, for `release_all`.
    keys_down: [u64; 4],
    buttons_down: u8,
    /// Whether the last queued tablet batch is only a move, which the next move may replace.
    tablet_tail_is_move: bool,
    /// Wakes whichever thread runs the devices, as `NetHandle` does for frames: without it a
    /// halted guest sees a keystroke only when its idle sleep ends.
    wake_devices: Option<Notify>,
}

struct InputShared {
    state: Mutex<InputState>,
    /// The screen pointer positions are relative to; none on a machine without a display.
    display: Option<DisplayHandle>,
    /// The area pointer positions are relative to without a display (`display_size`).
    pointer_area: (u32, u32),
}

impl Default for InputShared {
    fn default() -> Self {
        InputShared {
            state: Mutex::new(InputState::default()),
            display: None,
            pointer_area: (DEFAULT_WIDTH, DEFAULT_HEIGHT),
        }
    }
}

/// The guest's keyboard and tablet, shared by clones. Obtained from `EmulatedMachine::input()`;
/// survives guest reboots. A machine may have them without a display: the keyboard works the
/// same, and pointer positions are then relative to `pointer_area`. Every method returns false
/// when the event was not queued (the queue is full because the guest is not reading, or the
/// code is out of range).
#[derive(Clone, Default)]
pub struct InputHandle {
    shared: Arc<InputShared>,
}

fn syn() -> InputEvent {
    InputEvent {
        kind: EV_SYN,
        code: SYN_REPORT,
        value: 0,
    }
}

impl InputHandle {
    /// Pointer positions follow `display`'s current size.
    pub(crate) fn for_display(display: DisplayHandle) -> InputHandle {
        let pointer_area = display.size();
        InputHandle {
            shared: Arc::new(InputShared {
                display: Some(display),
                pointer_area,
                ..InputShared::default()
            }),
        }
    }

    /// No screen: pointer positions are relative to a fixed `width` x `height` area.
    pub(crate) fn without_display(width: u32, height: u32) -> InputHandle {
        InputHandle {
            shared: Arc::new(InputShared {
                pointer_area: (width, height),
                ..InputShared::default()
            }),
        }
    }

    /// The size `pointer_move` positions are relative to: the screen's current size, or on a
    /// machine without a display the configured `display_size`.
    pub fn pointer_area(&self) -> (u32, u32) {
        self.shared
            .display
            .as_ref()
            .map_or(self.shared.pointer_area, DisplayHandle::size)
    }

    /// Presses (`pressed`) or releases a key, by Linux key code (`KEY_A` is 30; codes 1 to 255).
    /// Autorepeat is the guest's business: send one press and one release.
    pub fn key(&self, code: u16, pressed: bool) -> bool {
        if code == 0 || code > KEY_CODE_MAX {
            return false;
        }
        let event = InputEvent {
            kind: EV_KEY,
            code,
            value: if pressed { KEY_PRESSED } else { KEY_RELEASED },
        };
        let wake = {
            let mut state = self.shared.state.lock().unwrap();
            if state.keyboard.len() >= INPUT_QUEUE_BATCHES {
                return false;
            }
            state.keyboard.push_back(vec![event, syn()]);
            let (word, bit) = (code as usize / 64, code % 64);
            if pressed {
                state.keys_down[word] |= 1 << bit;
            } else {
                state.keys_down[word] &= !(1 << bit);
            }
            state.wake_devices.clone()
        };
        if let Some(wake) = wake {
            wake();
        }
        true
    }

    /// `key` by USB HID usage (keyboard page 0x07), the numbering of USB keyboards and of SDL's
    /// scancodes. False for a usage with no Linux key.
    pub fn key_usb(&self, usage: u16, pressed: bool) -> bool {
        match linux_key_for_usb_usage(usage) {
            Some(code) => self.key(code, pressed),
            None => false,
        }
    }

    /// Releases every key and button the guest was told is down, for a frontend that loses the
    /// focus and with it the release events.
    pub fn release_all(&self) {
        let (keys, buttons) = {
            let state = self.shared.state.lock().unwrap();
            (state.keys_down, state.buttons_down)
        };
        for code in 1..=KEY_CODE_MAX {
            if keys[code as usize / 64] & (1 << (code % 64)) != 0 {
                self.key(code, false);
            }
        }
        for (index, button) in PointerButton::ALL.iter().enumerate() {
            if buttons & (1 << index) != 0 {
                self.pointer_button(*button, false);
            }
        }
    }

    /// Moves the pointer to (`x`, `y`) in pixels of `pointer_area` (the screen's current size),
    /// clamped to it. The tablet reports absolute positions, so the guest's pointer lands
    /// exactly where the host's is.
    pub fn pointer_move(&self, x: u32, y: u32) -> bool {
        let (width, height) = self.pointer_area();
        let scale = |position: u32, extent: u32| -> u32 {
            let last = extent.max(2) - 1;
            (position.min(last) as u64 * POINTER_AXIS_MAX as u64 / last as u64) as u32
        };
        let batch = vec![
            InputEvent {
                kind: EV_ABS,
                code: ABS_X,
                value: scale(x, width),
            },
            InputEvent {
                kind: EV_ABS,
                code: ABS_Y,
                value: scale(y, height),
            },
            syn(),
        ];
        self.queue_tablet(batch, true)
    }

    pub fn pointer_button(&self, button: PointerButton, pressed: bool) -> bool {
        let batch = vec![
            InputEvent {
                kind: EV_KEY,
                code: button.code(),
                value: if pressed { KEY_PRESSED } else { KEY_RELEASED },
            },
            syn(),
        ];
        let queued = self.queue_tablet(batch, false);
        if queued {
            let index = PointerButton::ALL
                .iter()
                .position(|b| *b == button)
                .unwrap();
            let mut state = self.shared.state.lock().unwrap();
            if pressed {
                state.buttons_down |= 1 << index;
            } else {
                state.buttons_down &= !(1 << index);
            }
        }
        queued
    }

    /// Turns the wheel by `clicks` notches, positive away from the user (scrolls up).
    pub fn scroll(&self, clicks: i32) -> bool {
        if clicks == 0 {
            return true;
        }
        let batch = vec![
            InputEvent {
                kind: EV_REL,
                code: REL_WHEEL,
                value: clicks as u32,
            },
            syn(),
        ];
        self.queue_tablet(batch, false)
    }

    /// A move replaces a move still waiting at the end of the queue: only the latest position
    /// matters, and a fast mouse would otherwise fill the queue.
    fn queue_tablet(&self, batch: InputBatch, is_move: bool) -> bool {
        let wake = {
            let mut state = self.shared.state.lock().unwrap();
            if is_move && state.tablet_tail_is_move {
                *state.tablet.back_mut().unwrap() = batch;
            } else {
                if state.tablet.len() >= INPUT_QUEUE_BATCHES {
                    return false;
                }
                state.tablet.push_back(batch);
            }
            state.tablet_tail_is_move = is_move;
            state.wake_devices.clone()
        };
        if let Some(wake) = wake {
            wake();
        }
        true
    }

    /// The oldest batch waiting for `device`.
    pub(crate) fn peek(&self, device: InputDevice) -> Option<InputBatch> {
        let state = self.shared.state.lock().unwrap();
        match device {
            InputDevice::Keyboard => state.keyboard.front().cloned(),
            InputDevice::Tablet => state.tablet.front().cloned(),
        }
    }

    /// Drops the batch `peek` returned, once the guest has it.
    pub(crate) fn pop(&self, device: InputDevice) {
        let mut state = self.shared.state.lock().unwrap();
        match device {
            InputDevice::Keyboard => {
                state.keyboard.pop_front();
            }
            InputDevice::Tablet => {
                state.tablet.pop_front();
                if state.tablet.is_empty() {
                    state.tablet_tail_is_move = false;
                }
            }
        }
    }

    /// See `InputState::wake_devices`. A freestanding host has no thread to wake.
    #[cfg(not(freestanding))]
    pub(crate) fn set_device_waker(&self, wake: Option<Notify>) {
        self.shared.state.lock().unwrap().wake_devices = wake;
    }
}

/// The Linux key code (`KEY_*`) of a USB HID keyboard-page usage, as Linux's own `hid-input`
/// maps a USB keyboard (`hid_keyboard[]` in `drivers/hid/hid-input.c`). None for usages a PC
/// keyboard does not have.
pub fn linux_key_for_usb_usage(usage: u16) -> Option<u16> {
    /// Usages 0x04 ('a') to 0x67 (keypad '='), in order.
    const MAIN_BLOCK: [u16; 100] = [
        30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17,
        45, 21, 44, // a..z
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, // 1..9, 0
        28, 1, 14, 15, 57, 12, 13, 26, 27, 43, 43, 39, 40, 41, 51, 52, 53,
        58, // enter..capslock
        59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 87, 88, // F1..F12
        99, 70, 119, 110, 102, 104, 111, 107, 109, 106, 105, 108, 103, // sysrq..up
        69, 98, 55, 74, 78, 96, 79, 80, 81, 75, 76, 77, 71, 72, 73, 82,
        83, // numlock..keypad .
        86, 127, 116, 117, // 102nd, compose, power, keypad =
    ];
    const FIRST_MAIN_USAGE: u16 = 0x04;
    /// F13 to F24 (usages 0x68 to 0x73) are `KEY_F13` (183) onwards.
    const F13_USAGE: u16 = 0x68;
    const F24_USAGE: u16 = 0x73;
    const KEY_F13: u16 = 183;
    /// The modifiers, usages 0xe0 to 0xe7: left ctrl, shift, alt, meta, then the right ones.
    const MODIFIERS: [u16; 8] = [29, 42, 56, 125, 97, 54, 100, 126];
    const FIRST_MODIFIER_USAGE: u16 = 0xe0;
    const LAST_MODIFIER_USAGE: u16 = 0xe7;
    let extra = |usage: u16| -> Option<u16> {
        Some(match usage {
            0x7f => 113, // mute
            0x80 => 115, // volume up
            0x81 => 114, // volume down
            0x85 => 121, // keypad comma
            0x87 => 89,  // ro
            0x88 => 93,  // katakana/hiragana
            0x89 => 124, // yen
            0x8a => 92,  // henkan
            0x8b => 94,  // muhenkan
            0x8c => 95,  // keypad JP comma
            0x90 => 122, // hangeul
            0x91 => 123, // hanja
            _ => return None,
        })
    };
    match usage {
        FIRST_MAIN_USAGE..F13_USAGE => Some(MAIN_BLOCK[(usage - FIRST_MAIN_USAGE) as usize]),
        F13_USAGE..=F24_USAGE => Some(KEY_F13 + (usage - F13_USAGE)),
        FIRST_MODIFIER_USAGE..=LAST_MODIFIER_USAGE => {
            Some(MODIFIERS[(usage - FIRST_MODIFIER_USAGE) as usize])
        }
        _ => extra(usage),
    }
}

#[cfg(test)]
mod tests;
