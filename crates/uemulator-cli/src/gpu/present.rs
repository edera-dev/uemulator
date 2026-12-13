//! The 3D scanout on the CLI's screen: the texture the guest shows is read back and published to
//! the `DisplayHandle` as a 2D flush would be (`DisplayHandle::publish_scanout`), so the viewer,
//! `ScreenMirror` and `/screenshot.png` need nothing of their own.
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

/// The viewer sends at most one update per 16 ms (`MIN_UPDATE_INTERVAL` in `frontend/web.rs`);
/// reading back faster would only make pictures nobody sees.
const READBACK_INTERVAL: Duration = Duration::from_millis(16);
/// How often a readback in flight is polled.
const FENCE_POLL_INTERVAL: Duration = Duration::from_millis(1);

/// A texture the renderer can show, as `present` needs it.
#[derive(Clone, Copy, Debug)]
pub(super) struct ScanoutTexture {
    pub texture: glow::NativeTexture,
    pub width: u32,
    pub height: u32,
    /// `VIRTIO_GPU_RESOURCE_FLAG_Y_0_TOP`: row 0 of the texture is the picture's top (data the
    /// guest uploaded). Without it the guest rendered it, GL-style, with row 0 at the bottom,
    /// and the readback is flipped (QEMU's `y_0_top` does the same for its windows).
    pub y_0_top: bool,
    /// The texture holds blue in its red channel (a `B8G8R8*` resource kept in an RGBA texture
    /// whose swizzle the readback does not see), so the bytes come back already in `Frame`'s
    /// blue, green, red order.
    pub red_blue_swapped: bool,
}

struct Readback {
    scanout: GpuScanout,
    width: u32,
    height: u32,
    flip: bool,
    red_blue_swapped: bool,
    fence: glow::NativeFence,
}

pub(super) struct Presenter {
    display: DisplayHandle,
    /// A flush or scanout change came after the last readback started.
    dirty: bool,
    last_start: Option<Instant>,
    pending: Option<Readback>,
    framebuffer: glow::NativeFramebuffer,
    buffer: glow::NativeBuffer,
    buffer_bytes: usize,
    /// The converted picture, kept to avoid a 4 MB allocation per frame.
    pixels: Vec<u8>,
}

impl Presenter {
    pub fn new(gl: &glow::Context, display: DisplayHandle) -> Result<Presenter, String> {
        // Safety: the context is current on this thread.
        unsafe {
            Ok(Presenter {
                display,
                dirty: false,
                last_start: None,
                pending: None,
                framebuffer: gl.create_framebuffer()?,
                buffer: gl.create_buffer()?,
                buffer_bytes: 0,
                pixels: Vec::new(),
            })
        }
    }

    /// The guest flushed its scanout or showed another resource.
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Finishes a readback whose fence has passed and starts the next one when it is due.
    /// Returns how soon to call again, `None` when only a new flush makes that worthwhile.
    pub fn poll(
        &mut self,
        gl: &glow::Context,
        scanout_texture: impl Fn(u32) -> Option<ScanoutTexture>,
    ) -> Option<Duration> {
        if let Some(readback) = &self.pending {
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
        let texture = scanout_texture(scanout.resource)?;
        self.start(gl, scanout, texture);
        self.last_start = Some(now);
        self.pending.as_ref().map(|_| FENCE_POLL_INTERVAL)
    }

    /// Queues the copy of the shown part of `texture` into the pack buffer. GL state the
    /// renderer may rely on (the read framebuffer and pack buffer bindings) is put back.
    fn start(&mut self, gl: &glow::Context, scanout: GpuScanout, texture: ScanoutTexture) {
        let rect = scanout.rect;
        let fits = rect
            .x
            .checked_add(rect.width)
            .is_some_and(|right| right <= texture.width)
            && rect
                .y
                .checked_add(rect.height)
                .is_some_and(|bottom| bottom <= texture.height);
        if !fits || rect.width == 0 || rect.height == 0 {
            return;
        }
        let bytes = rect.width as usize * rect.height as usize * BYTES_PER_PIXEL;
        // GL's rows go up from the bottom; the scanout's rectangle counts from the top.
        let y = if texture.y_0_top {
            rect.y
        } else {
            texture.height - rect.y - rect.height
        };
        // Safety: the context is current; every object named is alive.
        unsafe {
            let read_framebuffer = gl.get_parameter_i32(glow::READ_FRAMEBUFFER_BINDING);
            let pack_buffer = gl.get_parameter_i32(glow::PIXEL_PACK_BUFFER_BINDING);
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.framebuffer));
            gl.framebuffer_texture_2d(
                glow::READ_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(texture.texture),
                0,
            );
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(self.buffer));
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
            gl.framebuffer_texture_2d(
                glow::READ_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                None,
                0,
            );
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
                flip: !texture.y_0_top,
                red_blue_swapped: texture.red_blue_swapped,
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
                convert(
                    source,
                    &mut self.pixels,
                    row_bytes,
                    readback.flip,
                    readback.red_blue_swapped,
                );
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
            gl.delete_framebuffer(self.framebuffer);
            gl.delete_buffer(self.buffer);
        }
    }
}

/// RGBA rows as `glReadPixels` packs them into `Frame`'s blue, green, red, unused order, top row
/// first. The unused byte is set opaque, though nothing reads it, so a screenshot that keeps it
/// does not come out transparent.
fn convert(source: &[u8], target: &mut [u8], row_bytes: usize, flip: bool, swapped: bool) {
    let rows = source.len() / row_bytes;
    for (index, target_row) in target.chunks_exact_mut(row_bytes).enumerate() {
        let source_row = if flip { rows - 1 - index } else { index };
        let source_row = &source[source_row * row_bytes..][..row_bytes];
        for (to, from) in target_row
            .chunks_exact_mut(BYTES_PER_PIXEL)
            .zip(source_row.chunks_exact(BYTES_PER_PIXEL))
        {
            let (red, blue) = if swapped {
                (from[2], from[0])
            } else {
                (from[0], from[2])
            };
            to.copy_from_slice(&[blue, from[1], red, u8::MAX]);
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
    fn readback_rows_come_out_top_first_in_frame_order() {
        // Two rows of one pixel: GL's bottom row (red) first, then the top one (green).
        let gl_rows = [0xff, 0, 0, 0x80, 0, 0xff, 0, 0x80];
        let mut frame = [0; 8];
        convert(&gl_rows, &mut frame, 4, true, false);
        assert_eq!(frame, [0, 0xff, 0, 0xff, 0, 0, 0xff, 0xff]);
        convert(&gl_rows, &mut frame, 4, false, false);
        assert_eq!(frame, [0, 0, 0xff, 0xff, 0, 0xff, 0, 0xff]);
    }

    #[test]
    fn a_texture_holding_bgra_is_not_swapped_again() {
        let mut frame = [0; 4];
        convert(&[1, 2, 3, 4], &mut frame, 4, false, true);
        assert_eq!(frame, [1, 2, 3, 0xff]);
    }
}
