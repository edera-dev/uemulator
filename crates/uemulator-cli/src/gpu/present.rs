//! The 3D scanout on the CLI's screen: the resource the guest shows (`Renderer::present`) is read
//! back and published to the `DisplayHandle` as a 2D flush would be
//! (`DisplayHandle::publish_scanout`), so the viewer, `ScreenMirror` and `/screenshot.png` need
//! nothing of their own.
//!
//! Readbacks are asynchronous: `glReadPixels` into a pixel pack buffer, a fence, and the buffer
//! mapped only once the fence has passed (polled with a zero timeout), so the render thread keeps
//! executing the guest's commands while the GPU copies. The picture is therefore up to a frame
//! behind the guest. A guest without vblank (virtio-gpu has none) flips as fast as it can draw,
//! hundreds of times a second, so readbacks are started at most every `READBACK_INTERVAL`; the
//! last frame is always read, because a flush marks the screen dirty until a readback starts
//! after it.

use std::time::{Duration, Instant};

use glow::HasContext;
use uemulator::{BYTES_PER_PIXEL, DisplayHandle, GpuScanout, Rect, ScanoutSource};
use uemulator_virgl::renderer::{Present, Renderer};

use super::gl_glow::GlowGl;

/// The viewer sends at most one update per 16 ms (`MIN_UPDATE_INTERVAL` in `frontend/web.rs`);
/// reading back faster would only make pictures nobody sees.
const READBACK_INTERVAL: Duration = Duration::from_millis(16);
/// How often a readback in flight is polled.
const FENCE_POLL_INTERVAL: Duration = Duration::from_millis(1);
/// The only scanout the machine's virtio-gpu has.
const SCANOUT: u32 = 0;

struct Readback {
    scanout: GpuScanout,
    width: u32,
    height: u32,
    flip: bool,
    fence: glow::NativeFence,
}

pub(super) struct Presenter {
    display: DisplayHandle,
    /// A flush or scanout change came after the last readback started.
    dirty: bool,
    last_start: Option<Instant>,
    pending: Option<Readback>,
    buffer: glow::NativeBuffer,
    buffer_bytes: usize,
    /// The converted picture, kept to avoid a 4 MB allocation per frame.
    pixels: Vec<u8>,
}

impl Presenter {
    pub fn new(gl: &glow::Context, display: DisplayHandle) -> Result<Presenter, String> {
        Ok(Presenter {
            display,
            dirty: false,
            last_start: None,
            pending: None,
            // Safety: the context is current on this thread.
            buffer: unsafe { gl.create_buffer()? },
            buffer_bytes: 0,
            pixels: Vec::new(),
        })
    }

    /// The guest flushed its scanout or showed another resource.
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Finishes a readback whose fence has passed and starts the next one when it is due.
    /// Returns how soon to call again, `None` when only a new flush makes that worthwhile.
    pub fn poll(&mut self, renderer: &mut Renderer<GlowGl>) -> Option<Duration> {
        if let Some(readback) = &self.pending {
            let gl = renderer.gl().context();
            // Safety: the fence is ours and the context current.
            let status = unsafe { gl.client_wait_sync(readback.fence, 0, 0) };
            if status == glow::TIMEOUT_EXPIRED {
                return Some(FENCE_POLL_INTERVAL);
            }
            let readback = self.pending.take().unwrap();
            if status != glow::WAIT_FAILED {
                self.publish(gl, &readback);
            }
            unsafe { gl.delete_sync(readback.fence) };
        }
        if !self.dirty {
            return None;
        }
        let now = Instant::now();
        if let Some(last) = self.last_start {
            let due = last + READBACK_INTERVAL;
            if now < due {
                return Some(due - now);
            }
        }
        self.dirty = false;
        let ScanoutSource::Gpu(scanout) = self.display.scanout_source() else {
            return None;
        };
        let present = renderer.present(SCANOUT)?;
        self.start(renderer.gl().context(), scanout, present);
        self.last_start = Some(now);
        self.pending.as_ref().map(|_| FENCE_POLL_INTERVAL)
    }

    /// Queues the copy of the shown part of the scanout's resource into the pack buffer. The
    /// renderer owns the GL state: what this binds or sets (read framebuffer, pack buffer, pack
    /// row length and alignment) is put back as it was.
    fn start(&mut self, gl: &glow::Context, scanout: GpuScanout, present: Present) {
        let rect = present.rect;
        // The display may already show a newer scanout than the commands executed so far; its
        // flush will bring a readback of its own.
        if (rect.width, rect.height) != (scanout.rect.width, scanout.rect.height) {
            return;
        }
        let fits = rect
            .x
            .checked_add(rect.width)
            .is_some_and(|right| right <= present.width)
            && rect
                .y
                .checked_add(rect.height)
                .is_some_and(|bottom| bottom <= present.height);
        if !fits || rect.width == 0 || rect.height == 0 {
            return;
        }
        let bytes = rect.width as usize * rect.height as usize * BYTES_PER_PIXEL;
        let (y, flip) = readback_rows(&present);
        let Some(framebuffer) = std::num::NonZeroU32::new(present.framebuffer) else {
            return;
        };
        // Safety: the context is current; every object named is alive.
        unsafe {
            let read_framebuffer = gl.get_parameter_i32(glow::READ_FRAMEBUFFER_BINDING);
            let pack_buffer = gl.get_parameter_i32(glow::PIXEL_PACK_BUFFER_BINDING);
            let row_length = gl.get_parameter_i32(glow::PACK_ROW_LENGTH);
            let alignment = gl.get_parameter_i32(glow::PACK_ALIGNMENT);
            gl.bind_framebuffer(
                glow::READ_FRAMEBUFFER,
                Some(glow::NativeFramebuffer(framebuffer)),
            );
            gl.read_buffer(glow::COLOR_ATTACHMENT0);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(self.buffer));
            gl.pixel_store_i32(glow::PACK_ROW_LENGTH, 0);
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, BYTES_PER_PIXEL as i32);
            if bytes > self.buffer_bytes {
                gl.buffer_data_size(glow::PIXEL_PACK_BUFFER, bytes as i32, glow::STREAM_READ);
                self.buffer_bytes = bytes;
            }
            gl.read_pixels(
                rect.x as i32,
                y as i32,
                rect.width as i32,
                rect.height as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::BufferOffset(0),
            );
            gl.pixel_store_i32(glow::PACK_ROW_LENGTH, row_length);
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, alignment);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, native_buffer(pack_buffer));
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, native_framebuffer(read_framebuffer));
            let Ok(fence) = gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) else {
                return;
            };
            // Without a flush the fence may never reach the GPU, and polling it with a zero
            // timeout (no SYNC_FLUSH_COMMANDS_BIT) would wait forever.
            gl.flush();
            self.pending = Some(Readback {
                scanout,
                width: rect.width,
                height: rect.height,
                flip,
                fence,
            });
        }
    }

    fn publish(&mut self, gl: &glow::Context, readback: &Readback) {
        let row_bytes = readback.width as usize * BYTES_PER_PIXEL;
        let bytes = row_bytes * readback.height as usize;
        // Safety: the buffer holds `bytes` written by the finished readback; the mapping is
        // released before anything else touches the buffer.
        unsafe {
            let pack_buffer = gl.get_parameter_i32(glow::PIXEL_PACK_BUFFER_BINDING);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(self.buffer));
            let mapped =
                gl.map_buffer_range(glow::PIXEL_PACK_BUFFER, 0, bytes as i32, glow::MAP_READ_BIT);
            if !mapped.is_null() {
                let source = std::slice::from_raw_parts(mapped, bytes);
                self.pixels.resize(bytes, 0);
                convert(source, &mut self.pixels, row_bytes, readback.flip);
                gl.unmap_buffer(glow::PIXEL_PACK_BUFFER);
            }
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, native_buffer(pack_buffer));
            if mapped.is_null() {
                return;
            }
        }
        let rect = Rect {
            x: 0,
            y: 0,
            width: readback.width,
            height: readback.height,
        };
        // Refused when the guest has since shown another resource or rectangle: the next
        // readback, already marked dirty by that change, brings the right picture.
        self.display
            .publish_scanout(&readback.scanout, rect, &self.pixels);
    }

    /// Releases the GL objects; the context must still be current.
    pub fn destroy(self, gl: &glow::Context) {
        unsafe {
            if let Some(readback) = self.pending {
                gl.delete_sync(readback.fence);
            }
            gl.delete_buffer(self.buffer);
        }
    }
}

/// Where `glReadPixels` starts in GL's rows for the scanout's rectangle, and whether the rows it
/// returns (GL's row 0 first) must be turned over to come out top row first. The renderer
/// keeps the guest's row 0, the scanout's top line, in texture row 0 for every resource
/// (`y_0_top`, "Rows" in `uemulator_virgl::renderer`), so the rectangle's y is GL's and
/// nothing is turned over; the other branch is for a picture stored bottom row first.
fn readback_rows(present: &Present) -> (u32, bool) {
    let rect = present.rect;
    if present.y_0_top {
        (rect.y, false)
    } else {
        (present.height - rect.y - rect.height, true)
    }
}

/// RGBA rows as `glReadPixels` packs them into `Frame`'s blue, green, red, unused order, top row
/// first. The unused byte is set opaque, though nothing reads it, so a screenshot that keeps it
/// does not come out transparent.
fn convert(source: &[u8], target: &mut [u8], row_bytes: usize, flip: bool) {
    let rows = source.len() / row_bytes;
    for (index, target_row) in target.chunks_exact_mut(row_bytes).enumerate() {
        let source_row = if flip { rows - 1 - index } else { index };
        let source_row = &source[source_row * row_bytes..][..row_bytes];
        for (to, from) in target_row
            .as_chunks_mut::<BYTES_PER_PIXEL>()
            .0
            .iter_mut()
            .zip(source_row.as_chunks::<BYTES_PER_PIXEL>().0)
        {
            to.copy_from_slice(&[from[2], from[1], from[0], u8::MAX]);
        }
    }
}

fn native_buffer(name: i32) -> Option<glow::NativeBuffer> {
    std::num::NonZeroU32::new(name as u32).map(glow::NativeBuffer)
}

fn native_framebuffer(name: i32) -> Option<glow::NativeFramebuffer> {
    std::num::NonZeroU32::new(name as u32).map(glow::NativeFramebuffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_renderer_s_scanouts_read_back_unflipped_from_the_rectangle_s_own_rows() {
        // What the renderer gives for a GBM scanout (no Y_0_TOP flag) as for a 2D mirror: a
        // flip here turned weston upside down, its panel at the bottom.
        let present = Present {
            texture: 1,
            framebuffer: 2,
            width: 64,
            height: 100,
            rect: uemulator_virgl::renderer::Rect {
                x: 0,
                y: 10,
                width: 64,
                height: 20,
            },
            y_0_top: true,
        };
        assert_eq!(readback_rows(&present), (10, false));
    }

    #[test]
    fn readback_rows_come_out_top_first_in_frame_order() {
        // Two rows of one pixel: GL's bottom row (red) first, then the top one (green).
        let gl_rows = [0xff, 0, 0, 0x80, 0, 0xff, 0, 0x80];
        let mut frame = [0; 8];
        convert(&gl_rows, &mut frame, 4, true);
        assert_eq!(frame, [0, 0xff, 0, 0xff, 0, 0, 0xff, 0xff]);
        convert(&gl_rows, &mut frame, 4, false);
        assert_eq!(frame, [0, 0, 0xff, 0xff, 0, 0xff, 0, 0xff]);
    }
}
