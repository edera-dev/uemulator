//! The guest's screen on the machine's own (`EFI_GRAPHICS_OUTPUT_PROTOCOL`): the parts of the
//! guest's framebuffer that changed are copied to the display from the poll hook.

use alloc::vec::Vec;

use uefi::boot::{self, ScopedProtocol};
use uefi::proto::console::gop::{BltOp, BltPixel, BltRegion, GraphicsOutput};
use uemulator::{BYTES_PER_PIXEL, DisplayHandle};

pub struct FirmwareScreen {
    gop: ScopedProtocol<GraphicsOutput>,
    width: u32,
    height: u32,
    /// `DisplayHandle` generation last drawn.
    generation: u64,
    pixels: Vec<u8>,
}

// Only the boot-services processor calls into it, from the poll hook (see `storage.rs`).
unsafe impl Send for FirmwareScreen {}

// `BltPixel` is blue, green, red, reserved: byte for byte the library's frame format, so a frame
// is handed to `Blt` without conversion.
const _: () = assert!(core::mem::size_of::<BltPixel>() == BYTES_PER_PIXEL);

impl FirmwareScreen {
    /// The firmware's display, taken exclusively: its text console then lets go of the screen,
    /// so firmware and guest text (which still go to the serial port) do not draw over the
    /// guest's screen. `None` when the machine has no display.
    pub fn open() -> Option<FirmwareScreen> {
        let handle = boot::get_handle_for_protocol::<GraphicsOutput>().ok()?;
        let gop = boot::open_protocol_exclusive::<GraphicsOutput>(handle).ok()?;
        let (width, height) = gop.current_mode_info().resolution();
        Some(FirmwareScreen {
            gop,
            width: width as u32,
            height: height as u32,
            generation: 0,
            pixels: Vec::new(),
        })
    }

    /// The display's size, which the guest's screen is made to match.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Draws what changed on the guest's screen since the last call. A guest screen bigger than
    /// the display is cut at its right and bottom edges.
    pub fn draw(&mut self, display: &DisplayHandle) {
        let Some(update) = display.update_since(self.generation, &mut self.pixels) else {
            return;
        };
        self.generation = update.generation;
        let rect = update.rect;
        if rect.x >= self.width || rect.y >= self.height || rect.width == 0 || rect.height == 0 {
            return;
        }
        let width = rect.width.min(self.width - rect.x) as usize;
        let height = rect.height.min(self.height - rect.y) as usize;
        let pixels = unsafe {
            core::slice::from_raw_parts(
                self.pixels.as_ptr().cast::<BltPixel>(),
                self.pixels.len() / BYTES_PER_PIXEL,
            )
        };
        let _ = self.gop.blt(BltOp::BufferToVideo {
            buffer: pixels,
            src: BltRegion::SubRectangle {
                coords: (0, 0),
                px_stride: rect.width as usize,
            },
            dest: (rect.x as usize, rect.y as usize),
            dims: (width, height),
        });
    }
}
