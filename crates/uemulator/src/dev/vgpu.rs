//! virtio-gpu (virtio 1.2 section 5.7): the guest creates resources (host-side images), backs
//! them with its own pages, copies pages into them (`TRANSFER_TO_HOST_2D`), points the one
//! scanout at a resource and says which part changed (`RESOURCE_FLUSH`), which is when the
//! `DisplayHandle` gets the pixels. No EDID, no blobs: Linux's `virtio_gpu` DRM driver runs its
//! fbdev console and KMS desktops on what is left. Behaviour follows QEMU's
//! `hw/display/virtio-gpu.c`. With a `GpuLink` from the embedder the device also offers
//! `VIRGL`, and the 3D commands go to the renderer behind it (`virgl.rs`).
//!
//! Everything the guest sends is bounded before the host allocates or copies: resource sizes
//! against `MAX_RESOURCE_BYTES` in total, rectangles against their resource, backing entries
//! against RAM. A bad request gets an error response, never a panic.

use crate::snapshot::Snapshot;
use alloc::collections::BTreeMap;

use super::guestmem::GuestMem;
use super::virtio::{Chain, DEVICE_TYPE_GPU, Queue, VirtioDev};
use crate::display::{
    BYTES_PER_PIXEL, Cursor, CursorImage, DisplayHandle, MAX_CURSOR_SIDE, MAX_HEIGHT, MAX_WIDTH,
    Rect,
};
use crate::gpu::GpuLink;
use virgl::Accel;

mod edid;
mod formats;
mod virgl;
#[cfg(freestanding)]
use crate::prelude::*;

const CONTROL_QUEUE: usize = 0;
const CURSOR_QUEUE: usize = 1;
const QUEUE_COUNT: usize = 2;

/// Command and response types (`enum virtio_gpu_ctrl_type`).
const CMD_GET_DISPLAY_INFO: u32 = 0x0100;
const CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
const CMD_RESOURCE_UNREF: u32 = 0x0102;
const CMD_SET_SCANOUT: u32 = 0x0103;
const CMD_RESOURCE_FLUSH: u32 = 0x0104;
const CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
const CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
const CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;
/// `scanout`, padding; answered with `struct virtio_gpu_resp_edid`: size u32, padding u32, then
/// 1024 bytes of EDID.
const CMD_GET_EDID: u32 = 0x010a;
const RESP_OK_EDID: u32 = 0x1104;
const EDID_RESPONSE_BYTES: usize = 1024;
/// Cursor queue commands. Both carry `struct virtio_gpu_update_cursor`; `MOVE_CURSOR` only
/// moves the pointer, which the tablet already put under the host's, so it is ignored.
const CMD_UPDATE_CURSOR: u32 = 0x0300;
/// `struct virtio_gpu_update_cursor` after its header: pos (scanout_id, x, y, padding), then
/// resource_id, hot_x, hot_y, padding.
const CURSOR_RESOURCE_ID: usize = 16;
const CURSOR_HOT_X: usize = 20;
const CURSOR_HOT_Y: usize = 24;
const CURSOR_REQUEST_BYTES: usize = HEADER_BYTES + 32;
const RESP_OK_NODATA: u32 = 0x1100;
const RESP_OK_DISPLAY_INFO: u32 = 0x1101;
const RESP_ERR_UNSPEC: u32 = 0x1200;
const RESP_ERR_OUT_OF_MEMORY: u32 = 0x1201;
const RESP_ERR_INVALID_SCANOUT_ID: u32 = 0x1202;
const RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1203;
const RESP_ERR_INVALID_PARAMETER: u32 = 0x1205;
/// `VIRTIO_GPU_F_VIRGL`: the 3D commands and capsets.
const FEATURE_VIRGL: u64 = 1 << 0;
/// `VIRTIO_GPU_F_EDID`: `GET_EDID`. Offered on every machine (`edid.rs` says why).
const FEATURE_EDID: u64 = 1 << 1;

/// `struct virtio_gpu_ctrl_hdr`: type u32, flags u32, fence_id u64, ctx_id u32, ring_idx u8,
/// padding. Every request starts with one and every response is one plus a payload.
const HEADER_BYTES: usize = 24;
const HEADER_FLAGS: usize = 4;
const HEADER_FENCE_ID: usize = 8;
const HEADER_CONTEXT_ID: usize = 16;
const HEADER_RING_INDEX: usize = 20;
/// The driver waits for the response of a fenced command before it reuses what the command
/// touched; responses echo the fence (and the ring it was meant for). Without a renderer every
/// command completes before its response is written, so that is all fencing needs; with one,
/// fenced responses wait for the renderer (`virgl.rs`).
const FLAG_FENCE: u32 = 1 << 0;
const FLAG_INFO_RING_INDEX: u32 = 1 << 1;

/// `struct virtio_gpu_rect` (x, y, width, height), right after the header in the requests that
/// carry one.
const RECT_BYTES: usize = 16;

/// `struct virtio_gpu_resp_display_info`: one (rect, enabled u32, flags u32) per possible scanout.
const MAX_SCANOUTS: usize = 16;
const DISPLAY_ONE_BYTES: usize = RECT_BYTES + 8;
/// One monitor. Linux sizes its connector list by `num_scanouts`.
const SCANOUT_COUNT: u32 = 1;

/// `struct virtio_gpu_mem_entry`: addr u64, length u32, padding u32.
const MEM_ENTRY_BYTES: usize = 16;
/// Most backing entries one resource may have. Linux sends one per contiguous run of pages, so
/// a resource the size of the largest screen needs at most a thousand or so; the cap only bounds
/// what a hostile guest can make the host read and keep.
const MAX_BACKING_ENTRIES: u32 = 1 << 16;

/// Sizes the guest may create. 16384 is what Linux's driver itself advertises as the mode
/// limit; the byte budget is what actually bounds host memory: enough for the largest screen
/// (`MAX_WIDTH` x `MAX_HEIGHT`) several times over (fbdev, double-buffered KMS, cursors).
const MAX_RESOURCE_DIMENSION: u32 = 16384;
const MAX_RESOURCE_BYTES: usize = 256 << 20;

/// Device configuration (`struct virtio_gpu_config`): events_read, events_clear, num_scanouts,
/// num_capsets, each u32.
const CONFIG_EVENTS_READ: usize = 0;
const CONFIG_EVENTS_CLEAR: usize = 4;
const CONFIG_NUM_SCANOUTS: usize = 8;
const CONFIG_NUM_CAPSETS: usize = 12;
const CONFIG_WORD_BYTES: usize = 4;
/// `VIRTIO_GPU_EVENT_DISPLAY`: the display configuration changed; the driver re-reads it.
const EVENT_DISPLAY: u32 = 1 << 0;

/// Resource formats (`enum virtio_gpu_formats`). The names give the byte order in memory, so
/// `B8G8R8X8` is what DRM calls XRGB8888 on a little-endian guest and needs no conversion.
const FORMAT_B8G8R8A8: u32 = 1;
const FORMAT_B8G8R8X8: u32 = 2;
const FORMAT_A8R8G8B8: u32 = 3;
const FORMAT_X8R8G8B8: u32 = 4;
const FORMAT_R8G8B8A8: u32 = 67;
const FORMAT_X8B8G8R8: u32 = 68;
const FORMAT_A8B8G8R8: u32 = 121;
const FORMAT_R8G8B8X8: u32 = 134;

/// Where a pointer image's alpha sits in a pixel of a resource format: the byte its colours leave,
/// in the X formats too. Linux creates every dumb buffer, the cursor's included, as XRGB8888
/// (`B8G8R8X8`) and fills it with ARGB pixels, and QEMU copies cursor words as ARGB whatever the
/// format says. Taking the X byte as opaque turns the transparent pixels around the arrow into a
/// black square. Screens are different: there the fourth byte means nothing (`present`).
fn cursor_alpha_offset(format: u32) -> Option<usize> {
    let colours = channel_offsets(format)?;
    (0..BYTES_PER_PIXEL).find(|offset| !colours.contains(offset))
}

/// Where blue, green and red sit in a pixel of a resource format, as byte indices. The screen
/// is always blue, green, red, unused.
fn channel_offsets(format: u32) -> Option<[usize; 3]> {
    match format {
        FORMAT_B8G8R8A8 | FORMAT_B8G8R8X8 => Some([0, 1, 2]),
        FORMAT_A8R8G8B8 | FORMAT_X8R8G8B8 => Some([3, 2, 1]),
        FORMAT_R8G8B8A8 | FORMAT_R8G8B8X8 => Some([2, 1, 0]),
        FORMAT_A8B8G8R8 | FORMAT_X8B8G8R8 => Some([1, 2, 3]),
        _ => None,
    }
}

/// A guest page range a resource's pixels are copied from.
#[derive(Snapshot)]
#[snapshot(new)]
struct BackingEntry {
    address: u64,
    length: u64,
}

#[derive(Snapshot)]
#[snapshot(new)]
struct Resource {
    format: u32,
    width: u32,
    height: u32,
    /// `width * height` pixels in `format`, rows packed.
    pixels: Vec<u8>,
    /// The guest memory behind it, in order; their concatenation is the image the guest drew.
    backing: Vec<BackingEntry>,
}

impl Resource {
    fn stride(&self) -> usize {
        self.width as usize * BYTES_PER_PIXEL
    }

    fn contains(&self, rect: &Rect) -> bool {
        rect.x
            .checked_add(rect.width)
            .is_some_and(|right| right <= self.width)
            && rect
                .y
                .checked_add(rect.height)
                .is_some_and(|bottom| bottom <= self.height)
    }
}

/// A position in a resource's backing: an entry and the offset into it. A transfer carries it
/// from row to row, so each row continues where the last stopped; walking the entries from the
/// first for every row costs rows x entries, and a dumb buffer is backed by one entry per page
/// (a thousand for 1280x800).
#[derive(Clone, Copy, Default)]
struct BackingCursor {
    entry: usize,
    offset: u64,
}

impl BackingCursor {
    /// Moves `bytes` further; past the last entry it stays at the end.
    fn advance(&mut self, backing: &[BackingEntry], mut bytes: u64) {
        while let Some(entry) = backing.get(self.entry) {
            let left = entry.length - self.offset;
            if bytes < left {
                self.offset += bytes;
                return;
            }
            bytes -= left;
            self.entry += 1;
            self.offset = 0;
        }
    }

    /// Fills `out` from here, as if the entries were one buffer, and moves past it. Bytes past
    /// the backing's end read as zero; a DMA fault fails instead of inventing image data.
    fn read(&mut self, backing: &[BackingEntry], mem: &GuestMem, out: &mut [u8]) -> bool {
        let mut done = 0;
        while done < out.len() {
            let Some(entry) = backing.get(self.entry) else {
                out[done..].fill(0);
                return true;
            };
            let count = ((entry.length - self.offset) as usize).min(out.len() - done);
            let piece = &mut out[done..done + count];
            if !mem.read(entry.address + self.offset, piece) {
                return false;
            }
            done += count;
            self.advance(backing, count as u64);
        }
        true
    }

    /// Stores `data` from here, as `read` reads; bytes past the backing's end, or for an entry
    /// outside RAM, are dropped.
    fn write(&mut self, backing: &[BackingEntry], mem: &mut GuestMem, data: &[u8]) {
        let mut done = 0;
        while done < data.len() {
            let Some(entry) = backing.get(self.entry) else {
                return;
            };
            let count = ((entry.length - self.offset) as usize).min(data.len() - done);
            mem.write(entry.address + self.offset, &data[done..done + count]);
            done += count;
            self.advance(backing, count as u64);
        }
    }
}

/// Converts one row of `source` pixels (byte offsets of blue, green and red in `channels`) into
/// the screen's blue, green, red, unused, with the unused byte 0. The format Linux gives its
/// dumb buffers is the screen's own, a copy and a mask; it is the case worth keeping fast, as
/// every flush of the guest's console or desktop goes through here under the device lock.
fn convert_row(source: &[u8], target: &mut [u8], channels: [usize; 3]) {
    const COLOUR_MASK: u32 = 0x00ff_ffff;
    let source = source.as_chunks::<BYTES_PER_PIXEL>().0;
    let target = target.as_chunks_mut::<BYTES_PER_PIXEL>().0;
    if channels == [0, 1, 2] {
        for (to, from) in target.iter_mut().zip(source) {
            *to = (u32::from_le_bytes(*from) & COLOUR_MASK).to_le_bytes();
        }
        return;
    }
    let [blue, green, red] = channels;
    for (to, from) in target.iter_mut().zip(source) {
        *to = [from[blue], from[green], from[red], 0];
    }
}

/// What scanout 0 shows: part of a resource, the size of the mode.
#[derive(Clone, Copy, Snapshot)]
#[snapshot(new)]
struct Scanout {
    resource: u32,
    rect: Rect,
}

#[derive(Snapshot)]
pub(crate) struct VirtioGpu {
    #[snapshot(skip)]
    display: DisplayHandle,
    /// The mode `GET_DISPLAY_INFO` offers; a frontend may change it (`request_size`).
    preferred: (u32, u32),
    resources: BTreeMap<u32, Resource>,
    resource_bytes: usize,
    scanout: Option<Scanout>,
    events_read: u32,
    /// A display event is waiting to be signalled as a configuration change.
    event_pending: bool,
    /// The 3D side, when the embedder gave the machine a renderer.
    #[snapshot(skip)]
    accel: Option<Accel>,
}

/// A request header and the parts of it a response echoes.
#[derive(Clone, Copy)]
struct Header {
    command: u32,
    flags: u32,
    fence_id: u64,
    context_id: u32,
    ring_index: u8,
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + 4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    bytes
        .get(at..at + 8)
        .map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
}

fn rect_at(bytes: &[u8], at: usize) -> Rect {
    Rect {
        x: u32_at(bytes, at),
        y: u32_at(bytes, at + 4),
        width: u32_at(bytes, at + 8),
        height: u32_at(bytes, at + 12),
    }
}

impl Header {
    fn parse(request: &[u8]) -> Header {
        Header {
            command: u32_at(request, 0),
            flags: u32_at(request, HEADER_FLAGS),
            fence_id: u64_at(request, HEADER_FENCE_ID),
            context_id: u32_at(request, HEADER_CONTEXT_ID),
            ring_index: request.get(HEADER_RING_INDEX).copied().unwrap_or(0),
        }
    }

    /// A response header of `kind` that echoes the request's fence.
    fn response(&self, kind: u32) -> Vec<u8> {
        let mut response = vec![0u8; HEADER_BYTES];
        response[..4].copy_from_slice(&kind.to_le_bytes());
        let echoed = self.flags & (FLAG_FENCE | FLAG_INFO_RING_INDEX);
        response[HEADER_FLAGS..HEADER_FLAGS + 4].copy_from_slice(&echoed.to_le_bytes());
        if self.flags & FLAG_FENCE != 0 {
            response[HEADER_FENCE_ID..HEADER_FENCE_ID + 8]
                .copy_from_slice(&self.fence_id.to_le_bytes());
            response[HEADER_CONTEXT_ID..HEADER_CONTEXT_ID + 4]
                .copy_from_slice(&self.context_id.to_le_bytes());
            response[HEADER_RING_INDEX] = self.ring_index;
        }
        response
    }
}

/// The header and the largest fixed part any command has (`CTX_CREATE`'s).
const LARGEST_FIXED_REQUEST: usize = HEADER_BYTES + virgl::LARGEST_FIXED_BODY;

/// Bytes of a request a command can need: the fixed part, and for `ATTACH_BACKING` its entries.
fn request_limit(nr_entries: u32) -> usize {
    LARGEST_FIXED_REQUEST + nr_entries.min(MAX_BACKING_ENTRIES) as usize * MEM_ENTRY_BYTES
}

impl VirtioGpu {
    /// Built for every boot around the embedder's handle, which outlives the boot. A guest that
    /// restarts without resetting the device (Linux's emergency restart under `panic=-1` skips
    /// device shutdown) would otherwise leave its pointer image on the firmware's screen and
    /// keep the boot framebuffer from being scanned, freezing the firmware's console. The
    /// renderer behind `gpu` is told to drop what an earlier boot left it.
    pub fn new(display: DisplayHandle, gpu: Option<GpuLink>) -> Self {
        display.set_virtio_owns_screen(false);
        display.set_cursor(Cursor::Host);
        display.set_pixel_source();
        let preferred = display.size();
        let accel = gpu.map(|link| Accel::new(link, display.clone()));
        VirtioGpu {
            preferred,
            display,
            resources: BTreeMap::new(),
            resource_bytes: 0,
            scanout: None,
            events_read: 0,
            event_pending: false,
            accel,
        }
    }

    /// Runs one control command and returns the response bytes.
    fn execute(&mut self, chain: &Chain, mem: &GuestMem) -> Vec<u8> {
        let mut fixed = [0u8; LARGEST_FIXED_REQUEST];
        let length = chain.read_from(mem, 0, &mut fixed);
        let header = Header::parse(&fixed[..length]);
        if length < HEADER_BYTES || length != chain.readable().min(fixed.len()) {
            return header.response(RESP_ERR_UNSPEC);
        }
        let body = &fixed[HEADER_BYTES..length];
        let status = match header.command {
            CMD_GET_DISPLAY_INFO => return self.display_info(&header),
            CMD_GET_EDID => return self.edid(&header, u32_at(body, 0)),
            CMD_RESOURCE_CREATE_2D => self.create_2d(body),
            CMD_RESOURCE_UNREF => self.unref(u32_at(body, 0)),
            CMD_SET_SCANOUT => self.set_scanout(body),
            CMD_RESOURCE_FLUSH => self.flush(rect_at(body, 0), u32_at(body, RECT_BYTES)),
            CMD_TRANSFER_TO_HOST_2D => self.transfer(body, mem),
            CMD_RESOURCE_ATTACH_BACKING => {
                let nr_entries = u32_at(body, 4);
                let request = chain.read_all(mem, request_limit(nr_entries));
                if request.len() != chain.readable().min(request_limit(nr_entries)) {
                    RESP_ERR_UNSPEC
                } else {
                    self.attach_backing(&request[HEADER_BYTES.min(request.len())..], mem)
                }
            }
            CMD_RESOURCE_DETACH_BACKING => self.detach_backing(u32_at(body, 0)),
            virgl::CMD_GET_CAPSET_INFO | virgl::CMD_GET_CAPSET => match &self.accel {
                Some(accel) if header.command == virgl::CMD_GET_CAPSET => {
                    return accel.capset(&header, body);
                }
                Some(accel) => return accel.capset_info(&header, body),
                None => RESP_ERR_UNSPEC,
            },
            command if virgl::CONTEXT_COMMANDS.contains(&command) && self.accel.is_some() => {
                let resources = &self.resources;
                let accel = self.accel.as_mut().unwrap();
                accel.execute(&header, body, chain, mem, resources)
            }
            // 3D without a renderer, EDID and blobs are not offered; a driver that asks anyway
            // is told.
            _ => RESP_ERR_UNSPEC,
        };
        header.response(status)
    }

    fn display_info(&self, header: &Header) -> Vec<u8> {
        let mut response = header.response(RESP_OK_DISPLAY_INFO);
        let mut modes = vec![0u8; MAX_SCANOUTS * DISPLAY_ONE_BYTES];
        let (width, height) = self.preferred;
        // Scanout 0 at the origin, enabled; the rest stay zero (disabled).
        modes[8..12].copy_from_slice(&width.to_le_bytes());
        modes[12..16].copy_from_slice(&height.to_le_bytes());
        modes[RECT_BYTES..RECT_BYTES + 4].copy_from_slice(&1u32.to_le_bytes());
        response.extend_from_slice(&modes);
        response
    }

    /// The monitor's EDID: its largest mode is the preferred one, the size `GET_DISPLAY_INFO`
    /// offers.
    fn edid(&self, header: &Header, scanout: u32) -> Vec<u8> {
        if scanout >= SCANOUT_COUNT {
            return header.response(RESP_ERR_INVALID_SCANOUT_ID);
        }
        let mut response = header.response(RESP_OK_EDID);
        let (width, height) = self.preferred;
        let edid = edid::edid(width, height);
        response.extend_from_slice(&(edid.len() as u32).to_le_bytes());
        response.extend_from_slice(&[0; 4]);
        let start = response.len();
        response.extend_from_slice(&edid);
        response.resize(start + EDID_RESPONSE_BYTES, 0);
        response
    }

    /// `resource_id`, `format`, `width`, `height`.
    fn create_2d(&mut self, body: &[u8]) -> u32 {
        let (id, format, width, height) = (
            u32_at(body, 0),
            u32_at(body, 4),
            u32_at(body, 8),
            u32_at(body, 12),
        );
        if id == 0
            || self.resources.contains_key(&id)
            || self
                .accel
                .as_ref()
                .is_some_and(|accel| accel.has_resource(id))
        {
            return RESP_ERR_INVALID_RESOURCE_ID;
        }
        if channel_offsets(format).is_none()
            || width == 0
            || height == 0
            || width > MAX_RESOURCE_DIMENSION
            || height > MAX_RESOURCE_DIMENSION
        {
            return RESP_ERR_INVALID_PARAMETER;
        }
        let bytes = width as usize * height as usize * BYTES_PER_PIXEL;
        if self.resource_bytes + bytes > MAX_RESOURCE_BYTES {
            return RESP_ERR_OUT_OF_MEMORY;
        }
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(bytes).is_err() {
            return RESP_ERR_OUT_OF_MEMORY;
        }
        pixels.resize(bytes, 0);
        self.resource_bytes += bytes;
        self.resources.insert(
            id,
            Resource {
                format,
                width,
                height,
                pixels,
                backing: Vec::new(),
            },
        );
        RESP_OK_NODATA
    }

    fn unref(&mut self, id: u32) -> u32 {
        if let Some(accel) = &mut self.accel {
            if accel.has_resource(id) {
                let was_shown = accel.is_scanout(id);
                let status = accel.unref(id);
                // Nothing shows the screen now; the renderer's last picture is gone with it.
                if was_shown {
                    self.blank();
                }
                return status;
            }
            accel.forget(id);
        }
        let Some(resource) = self.resources.remove(&id) else {
            return RESP_ERR_INVALID_RESOURCE_ID;
        };
        self.resource_bytes -= resource.pixels.len();
        // The scanout cannot show a resource that is gone; QEMU blanks it too.
        if self.scanout.is_some_and(|scanout| scanout.resource == id) {
            self.scanout = None;
            self.blank();
        }
        RESP_OK_NODATA
    }

    /// `rect`, `scanout_id`, `resource_id`; resource 0 turns the scanout off.
    fn set_scanout(&mut self, body: &[u8]) -> u32 {
        let rect = rect_at(body, 0);
        let (scanout_id, id) = (u32_at(body, RECT_BYTES), u32_at(body, RECT_BYTES + 4));
        if scanout_id >= SCANOUT_COUNT {
            return RESP_ERR_INVALID_SCANOUT_ID;
        }
        // From the first SET_SCANOUT on, the screen is the driver's, even when it turns the
        // scanout off (a blank screen, not the firmware's stale framebuffer); a device reset
        // gives it back.
        self.display.set_virtio_owns_screen(true);
        if let Some(accel) = &mut self.accel {
            if accel.has_resource(id) {
                let status = accel.set_scanout(id, rect);
                if status == RESP_OK_NODATA {
                    self.scanout = None;
                }
                return status;
            }
            accel.leave_scanout();
        }
        if id == 0 {
            self.scanout = None;
            self.blank();
            return RESP_OK_NODATA;
        }
        let Some(resource) = self.resources.get(&id) else {
            return RESP_ERR_INVALID_RESOURCE_ID;
        };
        if rect.is_empty()
            || !resource.contains(&rect)
            || rect.width > MAX_WIDTH
            || rect.height > MAX_HEIGHT
        {
            return RESP_ERR_INVALID_PARAMETER;
        }
        self.scanout = Some(Scanout { resource: id, rect });
        self.present(Rect {
            width: resource.width,
            height: resource.height,
            ..Rect::default()
        });
        RESP_OK_NODATA
    }

    fn flush(&mut self, rect: Rect, id: u32) -> u32 {
        if let Some(accel) = &mut self.accel
            && accel.has_resource(id)
        {
            return accel.flush(id, rect);
        }
        let Some(resource) = self.resources.get(&id) else {
            return RESP_ERR_INVALID_RESOURCE_ID;
        };
        if !resource.contains(&rect) {
            return RESP_ERR_INVALID_PARAMETER;
        }
        if self.scanout.is_some_and(|scanout| scanout.resource == id) {
            self.present(rect);
        }
        RESP_OK_NODATA
    }

    /// Copies the part of `changed` (in resource coordinates) that the scanout shows to the
    /// screen, converting to the screen's pixel format.
    fn present(&self, changed: Rect) {
        let Some(scanout) = self.scanout else {
            return;
        };
        let Some(resource) = self.resources.get(&scanout.resource) else {
            return;
        };
        let Some([blue, green, red]) = channel_offsets(resource.format) else {
            return;
        };
        let shown = scanout.rect;
        let left = changed.x.max(shown.x);
        let top = changed.y.max(shown.y);
        let right = (changed.x + changed.width).min(shown.x + shown.width);
        let bottom = (changed.y + changed.height).min(shown.y + shown.height);
        if left >= right || top >= bottom {
            return;
        }
        let damage = Rect {
            x: left - shown.x,
            y: top - shown.y,
            width: right - left,
            height: bottom - top,
        };
        let source_stride = resource.stride();
        let row_bytes = damage.width as usize * BYTES_PER_PIXEL;
        self.display
            .publish(shown.width, shown.height, |screen, stride| {
                for row in 0..damage.height {
                    let source =
                        (top + row) as usize * source_stride + left as usize * BYTES_PER_PIXEL;
                    let target =
                        (damage.y + row) as usize * stride + damage.x as usize * BYTES_PER_PIXEL;
                    convert_row(
                        &resource.pixels[source..source + row_bytes],
                        &mut screen[target..target + row_bytes],
                        [blue, green, red],
                    );
                }
                Some(damage)
            });
    }

    /// `UPDATE_CURSOR` hands the frontend the image of the resource it names (resource 0 hides
    /// the pointer). The image is copied now, as QEMU does: the guest may reuse the resource
    /// for the next shape right away. A resource too big to be a pointer, or in a format with
    /// no colour channels known, leaves the pointer as it was. Alpha is the byte the colours
    /// leave, in the X formats too (`cursor_alpha_offset`).
    fn cursor_command(&mut self, request: &[u8]) {
        if request.len() < CURSOR_REQUEST_BYTES || u32_at(request, 0) != CMD_UPDATE_CURSOR {
            return;
        }
        let body = &request[HEADER_BYTES..];
        let id = u32_at(body, CURSOR_RESOURCE_ID);
        if id == 0 {
            self.display.set_cursor(Cursor::Hidden);
            return;
        }
        let Some(resource) = self.resources.get(&id) else {
            return;
        };
        let Some([blue, green, red]) = channel_offsets(resource.format) else {
            return;
        };
        if resource.width > MAX_CURSOR_SIDE || resource.height > MAX_CURSOR_SIDE {
            return;
        }
        let Some(alpha) = cursor_alpha_offset(resource.format) else {
            return;
        };
        let mut pixels = Vec::with_capacity(resource.pixels.len());
        for pixel in resource.pixels.as_chunks::<BYTES_PER_PIXEL>().0 {
            pixels.extend_from_slice(&[pixel[blue], pixel[green], pixel[red], pixel[alpha]]);
        }
        self.display.set_cursor(Cursor::Image(CursorImage {
            width: resource.width,
            height: resource.height,
            hot_x: u32_at(body, CURSOR_HOT_X).min(resource.width.saturating_sub(1)),
            hot_y: u32_at(body, CURSOR_HOT_Y).min(resource.height.saturating_sub(1)),
            pixels,
        }));
    }

    /// A black screen of the current size.
    fn blank(&self) {
        let (width, height) = self.display.size();
        self.display.publish(width, height, |screen, _| {
            screen.fill(0);
            Some(Rect {
                width,
                height,
                ..Rect::default()
            })
        });
    }

    /// `rect`, `offset` u64, `resource_id`. Each row of `rect` is read from the backing at
    /// `offset + row * stride`, where the stride is the resource's: Linux passes the offset of
    /// the rectangle's first pixel in its buffer, which has the resource's layout.
    fn transfer(&mut self, body: &[u8], mem: &GuestMem) -> u32 {
        let rect = rect_at(body, 0);
        let offset = u64_at(body, RECT_BYTES);
        let id = u32_at(body, RECT_BYTES + 8);
        let Some(resource) = self.resources.get_mut(&id) else {
            return RESP_ERR_INVALID_RESOURCE_ID;
        };
        if resource.backing.is_empty() {
            return RESP_ERR_UNSPEC;
        }
        if !resource.contains(&rect) {
            return RESP_ERR_INVALID_PARAMETER;
        }
        let stride = resource.stride();
        let row_bytes = rect.width as usize * BYTES_PER_PIXEL;
        if rect.is_empty() {
            return RESP_OK_NODATA;
        }
        let last_row = (rect.height as u64 - 1) * stride as u64;
        if offset.checked_add(last_row + row_bytes as u64).is_none() {
            return RESP_ERR_INVALID_PARAMETER;
        }
        let mut cursor = BackingCursor::default();
        cursor.advance(&resource.backing, offset);
        let Some(staged_bytes) = row_bytes.checked_mul(rect.height as usize) else {
            return RESP_ERR_OUT_OF_MEMORY;
        };
        let mut staged = Vec::new();
        if staged.try_reserve_exact(staged_bytes).is_err() {
            return RESP_ERR_OUT_OF_MEMORY;
        }
        staged.resize(staged_bytes, 0);
        for line in 0..rect.height as usize {
            if line > 0 {
                cursor.advance(&resource.backing, (stride - row_bytes) as u64);
            }
            if !cursor.read(
                &resource.backing,
                mem,
                &mut staged[line * row_bytes..(line + 1) * row_bytes],
            ) {
                return RESP_ERR_UNSPEC;
            }
        }
        for line in 0..rect.height as usize {
            let target = (rect.y as usize + line) * stride + rect.x as usize * BYTES_PER_PIXEL;
            resource.pixels[target..target + row_bytes]
                .copy_from_slice(&staged[line * row_bytes..(line + 1) * row_bytes]);
        }
        let format = resource.format;
        if let Some(accel) = &mut self.accel {
            accel.write_2d(id, format, rect, staged);
        }
        RESP_OK_NODATA
    }

    /// `resource_id`, `nr_entries`, then that many `virtio_gpu_mem_entry`s.
    fn attach_backing(&mut self, body: &[u8], mem: &GuestMem) -> u32 {
        let (id, count) = (u32_at(body, 0), u32_at(body, 4));
        if !self.resources.contains_key(&id)
            && !self
                .accel
                .as_ref()
                .is_some_and(|accel| accel.has_resource(id))
        {
            return RESP_ERR_INVALID_RESOURCE_ID;
        }
        const ENTRIES_START: usize = 8;
        if count == 0
            || count > MAX_BACKING_ENTRIES
            || body.len() < ENTRIES_START + count as usize * MEM_ENTRY_BYTES
        {
            return RESP_ERR_UNSPEC;
        }
        let mut backing = Vec::with_capacity(count as usize);
        for index in 0..count as usize {
            let at = ENTRIES_START + index * MEM_ENTRY_BYTES;
            let entry = BackingEntry {
                address: u64_at(body, at),
                length: u32_at(body, at + 8) as u64,
            };
            // The pages must be the guest's memory (through the IOMMU when there is one), as
            // QEMU checks when it maps them.
            if !mem.contains(entry.address, entry.length) {
                return RESP_ERR_UNSPEC;
            }
            backing.push(entry);
        }
        let Some(target) = self.backing_mut(id) else {
            return RESP_ERR_INVALID_RESOURCE_ID;
        };
        *target = backing;
        RESP_OK_NODATA
    }

    fn detach_backing(&mut self, id: u32) -> u32 {
        match self.backing_mut(id) {
            Some(backing) => {
                backing.clear();
                RESP_OK_NODATA
            }
            None => RESP_ERR_INVALID_RESOURCE_ID,
        }
    }

    /// The backing of a resource of either kind; one id names one resource.
    fn backing_mut(&mut self, id: u32) -> Option<&mut Vec<BackingEntry>> {
        if let Some(resource) = self.resources.get_mut(&id) {
            return Some(&mut resource.backing);
        }
        self.accel.as_mut()?.backing_mut(id)
    }

    /// Runs the control queue until it is empty, or until the renderer is too far behind to
    /// queue more (`poll` comes back to it). True if a response was completed.
    fn run_control(&mut self, queue: &mut Queue, mem: &mut GuestMem) -> bool {
        let mut completed = false;
        loop {
            if self.accel.as_mut().is_some_and(Accel::is_behind) {
                break;
            }
            let Some(chain) = queue.pop(mem) else {
                break;
            };
            let response = self.execute(&chain, mem);
            let (chain, response) = match &mut self.accel {
                Some(accel) => {
                    let fenced = u32_at(&response, HEADER_FLAGS) & FLAG_FENCE != 0;
                    match accel.finish(chain, response, fenced) {
                        Some(answer) => answer,
                        None => continue,
                    }
                }
                None => (chain, response),
            };
            let written = chain.write_at(mem, 0, &response);
            queue.push_used(mem, chain.head, written as u32);
            completed = true;
        }
        completed
    }
}

impl VirtioDev for VirtioGpu {
    fn device_type(&self) -> u16 {
        DEVICE_TYPE_GPU
    }

    fn restored(&mut self) {
        if let Some(scanout) = self.scanout {
            self.display.set_virtio_owns_screen(true);
            self.present(scanout.rect);
        }
    }

    fn snapshot_blocker(&self) -> Option<&'static str> {
        self.accel
            .is_some()
            .then_some("3D acceleration keeps its state in the renderer")
    }

    /// `EDID` always, `VIRGL` with a renderer (without it the driver sticks to the 2D
    /// commands). Never blobs (`RESOURCE_BLOB` alone would turn the driver's dumb buffers into
    /// blobs).
    fn features(&self) -> u64 {
        if self.accel.is_some() {
            FEATURE_EDID | FEATURE_VIRGL
        } else {
            FEATURE_EDID
        }
    }

    fn num_queues(&self) -> usize {
        QUEUE_COUNT
    }

    fn config_read(&self, offset: usize) -> u8 {
        let word = match offset & !(CONFIG_WORD_BYTES - 1) {
            CONFIG_EVENTS_READ => self.events_read,
            CONFIG_EVENTS_CLEAR => 0,
            CONFIG_NUM_SCANOUTS => SCANOUT_COUNT,
            CONFIG_NUM_CAPSETS => self.accel.as_ref().map_or(0, Accel::capset_count),
            _ => 0,
        };
        (word >> (8 * (offset % CONFIG_WORD_BYTES))) as u8
    }

    /// Writing a bit of `events_clear` clears it in `events_read`.
    fn config_write(&mut self, offset: usize, value: u8) {
        if offset & !(CONFIG_WORD_BYTES - 1) == CONFIG_EVENTS_CLEAR {
            let bits = (value as u32) << (8 * (offset % CONFIG_WORD_BYTES));
            self.events_read &= !bits;
        }
    }

    fn kick(&mut self, queue: usize, queues: &mut [Queue], mem: &mut GuestMem) -> bool {
        if queue == CONTROL_QUEUE {
            return self.run_control(&mut queues[CONTROL_QUEUE], mem);
        }
        // Cursor commands carry no response.
        debug_assert_eq!(queue, CURSOR_QUEUE);
        let mut completed = false;
        while let Some(chain) = queues[queue].pop(mem) {
            let mut request = [0u8; CURSOR_REQUEST_BYTES];
            let length = chain.read_from(mem, 0, &mut request);
            if length == CURSOR_REQUEST_BYTES {
                self.cursor_command(&request);
            }
            queues[queue].push_used(mem, chain.head, 0);
            completed = true;
        }
        completed
    }

    /// Picks up a size a frontend asked for and tells the driver; completes what the renderer
    /// has finished, and goes back to a control queue left waiting for it.
    fn poll(&mut self, queues: &mut [Queue], mem: &mut GuestMem) -> bool {
        if let Some(size) = self.display.take_requested_size()
            && size != self.preferred
        {
            self.preferred = size;
            self.events_read |= EVENT_DISPLAY;
            self.event_pending = true;
        }
        let Some(accel) = &mut self.accel else {
            return false;
        };
        let mut completed = accel.complete(&mut queues[CONTROL_QUEUE], mem);
        if accel.may_resume() {
            completed |= self.run_control(&mut queues[CONTROL_QUEUE], mem);
        }
        completed
    }

    fn config_event(&mut self) -> bool {
        core::mem::take(&mut self.event_pending)
    }

    /// The driver let go: resources are gone, and the boot framebuffer is the screen again
    /// (a guest that reboots through the firmware draws there next).
    fn reset(&mut self) {
        self.resources.clear();
        self.resource_bytes = 0;
        self.scanout = None;
        self.events_read = 0;
        self.event_pending = false;
        self.display.set_virtio_owns_screen(false);
        self.display.set_cursor(Cursor::Host);
        self.display.set_pixel_source();
        if let Some(accel) = &mut self.accel {
            accel.reset();
        }
    }
}

#[cfg(test)]
mod tests;
