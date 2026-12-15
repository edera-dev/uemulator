//! The VGA's 256 KiB of video memory as four 64 KiB planes, seen through the graphics window at
//! A0000h, and the graphics modes drawn from it.
//!
//! A CPU access does not reach one byte: a read loads all four planes at that offset into the
//! latches and returns one plane (read mode 0) or a colour comparison (read mode 1); a write
//! combines the CPU's byte, the set/reset registers and the latches by the write mode, the
//! logical function and the bit mask, then stores into every plane the map mask enables (IBM
//! VGA technical reference, "Graphics Controller Registers"; QEMU's `vga_mem_writeb`). Windows'
//! boot video driver draws its 640x480x16 screens, the blue screen among them, with write mode 2
//! and the bit mask, so all of it matters.
//!
//! Chain 4 (mode 13h) puts byte `n` in plane `n & 3` at offset `n >> 2`, as QEMU lays it out; odd
//! and even addressing puts it in plane `n & 1`. Only the graphics window is decoded here; the
//! text window at B8000h is RAM (`ram::VGA_WINDOW_START`).

use super::Vga;
use crate::display::{BYTES_PER_PIXEL, Rect};
#[cfg(freestanding)]
use crate::prelude::*;

pub(super) const PLANES: usize = 4;
pub(super) const PLANE_BYTES: usize = 0x1_0000;

const SEQUENCER_MAP_MASK: usize = 0x02;
const SEQUENCER_MEMORY_MODE: usize = 0x04;
/// Memory mode bit 2 clear: odd/even addressing (bit 2 is "odd/even disable").
const MEMORY_MODE_ODD_EVEN_DISABLE: u8 = 0x04;
const MEMORY_MODE_CHAIN4: u8 = 0x08;

const GRAPHICS_SET_RESET: usize = 0x00;
const GRAPHICS_ENABLE_SET_RESET: usize = 0x01;
const GRAPHICS_COLOR_COMPARE: usize = 0x02;
const GRAPHICS_DATA_ROTATE: usize = 0x03;
const GRAPHICS_READ_MAP_SELECT: usize = 0x04;
const GRAPHICS_MODE: usize = 0x05;
const GRAPHICS_COLOR_DONT_CARE: usize = 0x07;
const GRAPHICS_BIT_MASK: usize = 0x08;
const DATA_ROTATE_COUNT_MASK: u8 = 0x07;
const DATA_ROTATE_FUNCTION_SHIFT: u32 = 3;
const DATA_ROTATE_FUNCTION_MASK: u8 = 0x03;
const MODE_WRITE_MODE_MASK: u8 = 0x03;
const MODE_READ_MODE_COMPARE: u8 = 0x08;
/// 256-colour shift mode: each pixel is a whole byte (mode 13h).
const MODE_SHIFT_256: u8 = 0x40;
const READ_MAP_MASK: u8 = 0x03;

const FUNCTION_REPLACE: u8 = 0;
const FUNCTION_AND: u8 = 1;
const FUNCTION_OR: u8 = 2;
const FUNCTION_XOR: u8 = 3;

const ATTRIBUTE_MODE_CONTROL: usize = 0x10;
const ATTRIBUTE_COLOR_PLANE_ENABLE: usize = 0x12;
const ATTRIBUTE_COLOR_SELECT: usize = 0x14;
/// Mode control bit 7: palette bits 4-5 come from colour select bits 0-1.
const MODE_CONTROL_PALETTE_BITS_54_SELECT: u8 = 0x80;
const PALETTE_ENTRY_MASK: u8 = 0x3f;
const PALETTE_LOW_BITS: u8 = 0x0f;
const COLOR_SELECT_BITS_54_MASK: u8 = 0x03;
const COLOR_SELECT_BITS_76_SHIFT: u32 = 2;
const COLOR_SELECT_BITS_76_MASK: u8 = 0x03;

const CRTC_HORIZONTAL_DISPLAY_END: usize = 0x01;
const PIXELS_PER_CHARACTER_CLOCK: usize = 8;
/// The largest screen drawn; a CRTC programmed for more is clamped (VGA tops out at 800x600).
const MAX_WIDTH: usize = 1024;
const MAX_HEIGHT: usize = 768;

/// Video memory and the latches a read fills.
#[derive(crate::snapshot::Snapshot)]
pub(super) struct VideoMemory {
    planes: Vec<u8>,
    latches: [u8; PLANES],
}

impl VideoMemory {
    pub fn new() -> Self {
        VideoMemory {
            planes: vec![0; PLANES * PLANE_BYTES],
            latches: [0; PLANES],
        }
    }

    // Only the BIOS's mode set clears it, and the BIOS is hosted-only.
    #[cfg(not(freestanding))]
    pub fn clear(&mut self) {
        self.planes.fill(0);
    }

    pub fn plane(&self, plane: usize) -> &[u8] {
        &self.planes[plane * PLANE_BYTES..][..PLANE_BYTES]
    }

    fn at(&mut self, plane: usize, offset: usize) -> &mut u8 {
        &mut self.planes[plane * PLANE_BYTES + offset % PLANE_BYTES]
    }
}

/// A byte with every bit set to `bit` of `value`.
fn expand(value: u8, bit: usize) -> u8 {
    if value >> bit & 1 != 0 { 0xff } else { 0 }
}

impl Vga {
    fn chain4(&self) -> bool {
        self.sequencer[SEQUENCER_MEMORY_MODE] & MEMORY_MODE_CHAIN4 != 0
    }

    fn odd_even(&self) -> bool {
        self.sequencer[SEQUENCER_MEMORY_MODE] & MEMORY_MODE_ODD_EVEN_DISABLE == 0
    }

    /// The offset into the graphics window, or `None` when the memory map the graphics
    /// controller selects does not cover `address` (only its A0000h maps reach this window).
    fn window_offset(&self, address: u64) -> Option<usize> {
        let (base, bytes) = self.memory_window();
        (address >= base && address < base + bytes).then(|| (address - base) as usize)
    }

    pub(super) fn memory_read(&mut self, address: u64) -> u8 {
        let Some(offset) = self.window_offset(address) else {
            return 0xff;
        };
        if self.chain4() {
            return *self.memory.at(offset & 3, offset >> 2);
        }
        let (offset, read_plane) = if self.odd_even() {
            let plane = (self.graphics[GRAPHICS_READ_MAP_SELECT] & 2) as usize | (offset & 1);
            (offset & !1, plane)
        } else {
            (
                offset,
                (self.graphics[GRAPHICS_READ_MAP_SELECT] & READ_MAP_MASK) as usize,
            )
        };
        for plane in 0..PLANES {
            self.memory.latches[plane] = *self.memory.at(plane, offset);
        }
        if self.graphics[GRAPHICS_MODE] & MODE_READ_MODE_COMPARE == 0 {
            return self.memory.latches[read_plane];
        }
        let compare = self.graphics[GRAPHICS_COLOR_COMPARE];
        let care = self.graphics[GRAPHICS_COLOR_DONT_CARE];
        let mut differs = 0;
        for (plane, latch) in self.memory.latches.iter().enumerate() {
            if care >> plane & 1 != 0 {
                differs |= latch ^ expand(compare, plane);
            }
        }
        !differs
    }

    pub(super) fn memory_write(&mut self, address: u64, value: u8) {
        let Some(offset) = self.window_offset(address) else {
            return;
        };
        self.graphics_dirty = true;
        let map_mask = self.sequencer[SEQUENCER_MAP_MASK];
        if self.chain4() {
            let plane = offset & 3;
            if map_mask >> plane & 1 != 0 {
                *self.memory.at(plane, offset >> 2) = value;
            }
            return;
        }
        let (offset, map_mask) = if self.odd_even() {
            let parity = if offset & 1 != 0 { 0b1010 } else { 0b0101 };
            (offset & !1, map_mask & parity)
        } else {
            (offset, map_mask)
        };
        let set_reset = self.graphics[GRAPHICS_SET_RESET];
        let rotate = self.graphics[GRAPHICS_DATA_ROTATE];
        let rotated = value.rotate_right((rotate & DATA_ROTATE_COUNT_MASK) as u32);
        let function = rotate >> DATA_ROTATE_FUNCTION_SHIFT & DATA_ROTATE_FUNCTION_MASK;
        let mut bit_mask = self.graphics[GRAPHICS_BIT_MASK];
        let mut planes = [0u8; PLANES];
        match self.graphics[GRAPHICS_MODE] & MODE_WRITE_MODE_MASK {
            0 => {
                let enable = self.graphics[GRAPHICS_ENABLE_SET_RESET];
                for (plane, byte) in planes.iter_mut().enumerate() {
                    *byte = if enable >> plane & 1 != 0 {
                        expand(set_reset, plane)
                    } else {
                        rotated
                    };
                }
            }
            // The latches as they are: neither the function nor the bit mask applies.
            1 => {
                for plane in 0..PLANES {
                    if map_mask >> plane & 1 != 0 {
                        *self.memory.at(plane, offset) = self.memory.latches[plane];
                    }
                }
                return;
            }
            2 => {
                for (plane, byte) in planes.iter_mut().enumerate() {
                    *byte = expand(value, plane);
                }
            }
            _ => {
                bit_mask &= rotated;
                for (plane, byte) in planes.iter_mut().enumerate() {
                    *byte = expand(set_reset, plane);
                }
            }
        }
        for (plane, byte) in planes.into_iter().enumerate() {
            if map_mask >> plane & 1 == 0 {
                continue;
            }
            let latch = self.memory.latches[plane];
            let combined = match function {
                FUNCTION_REPLACE => byte,
                FUNCTION_AND => byte & latch,
                FUNCTION_OR => byte | latch,
                FUNCTION_XOR => byte ^ latch,
                _ => unreachable!("two bits"),
            };
            *self.memory.at(plane, offset) = combined & bit_mask | latch & !bit_mask;
        }
    }

    /// Width and height of the graphics screen the CRTC describes, and how many bytes of each
    /// plane one scan line takes.
    pub(super) fn graphics_geometry(&self) -> (usize, usize, usize) {
        let shift_256 = self.graphics[GRAPHICS_MODE] & MODE_SHIFT_256 != 0 || self.chain4();
        let clocks = self.crtc[CRTC_HORIZONTAL_DISPLAY_END] as usize + 1;
        // In 256-colour mode a pixel lasts two dot clocks: mode 13h's 80 clocks are 320 pixels.
        let width = if shift_256 {
            clocks * PIXELS_PER_CHARACTER_CLOCK / 2
        } else {
            clocks * PIXELS_PER_CHARACTER_CLOCK
        };
        let (scan_lines, line_repeat) = self.scan_lines();
        let stride = match self.row_stride(0) {
            0 => width / PIXELS_PER_CHARACTER_CLOCK,
            stride => stride,
        };
        (
            width.clamp(1, MAX_WIDTH),
            (scan_lines / line_repeat).clamp(1, MAX_HEIGHT),
            stride,
        )
    }

    /// The RGB a palette index shows as: the attribute controller picks the DAC entry for a
    /// 16-colour pixel, the pixel itself is the entry in 256-colour mode.
    fn dac_color(&self, entry: u8) -> [u8; 3] {
        let [red, green, blue] = self.dac[(entry & self.dac_mask) as usize];
        // Six bits to eight: the top bits repeat into the bottom, so 3Fh is FFh.
        let widen = |component: u8| component << 2 | component >> 4;
        [widen(red), widen(green), widen(blue)]
    }

    fn attribute_entry(&self, color: u8) -> u8 {
        let color = color & self.attribute[ATTRIBUTE_COLOR_PLANE_ENABLE] & PALETTE_LOW_BITS;
        let palette = self.attribute[color as usize] & PALETTE_ENTRY_MASK;
        let select = self.attribute[ATTRIBUTE_COLOR_SELECT];
        let low =
            if self.attribute[ATTRIBUTE_MODE_CONTROL] & MODE_CONTROL_PALETTE_BITS_54_SELECT != 0 {
                palette & PALETTE_LOW_BITS | (select & COLOR_SELECT_BITS_54_MASK) << 4
            } else {
                palette
            };
        low | (select >> COLOR_SELECT_BITS_76_SHIFT & COLOR_SELECT_BITS_76_MASK) << 6
    }

    /// The graphics screen as `Frame` pixels (blue, green, red, unused), `width` per row.
    pub(super) fn render_graphics(&self) -> (u32, u32, Vec<u8>) {
        let (width, height, stride) = self.graphics_geometry();
        let start = self.start_address();
        let shift_256 = self.graphics[GRAPHICS_MODE] & MODE_SHIFT_256 != 0 || self.chain4();
        let mut pixels = vec![0u8; width * height * BYTES_PER_PIXEL];
        // Every pixel of the screen looks up one of at most 256 colours.
        let palette: Vec<[u8; 3]> = (0..=255u8)
            .map(|index| {
                if shift_256 {
                    self.dac_color(index)
                } else {
                    self.dac_color(self.attribute_entry(index))
                }
            })
            .collect();
        for y in 0..height {
            let line = start + y * stride;
            for x in 0..width {
                let index = if shift_256 {
                    self.memory.plane(x & 3)[(line + (x >> 2)) % PLANE_BYTES]
                } else {
                    let offset = (line + x / PIXELS_PER_CHARACTER_CLOCK) % PLANE_BYTES;
                    let bit = 7 - x % PIXELS_PER_CHARACTER_CLOCK;
                    (0..PLANES).fold(0u8, |color, plane| {
                        color | (self.memory.plane(plane)[offset] >> bit & 1) << plane
                    })
                };
                let [red, green, blue] = palette[index as usize];
                let at = (y * width + x) * BYTES_PER_PIXEL;
                pixels[at..at + BYTES_PER_PIXEL].copy_from_slice(&[blue, green, red, 0]);
            }
        }
        (width as u32, height as u32, pixels)
    }

    /// Draws the graphics screen on the display, if there is one and something changed.
    pub(super) fn show_graphics(&mut self) {
        let Some(display) = self.display.clone() else {
            return;
        };
        if !self.graphics_dirty || display.virtio_owns_screen() {
            return;
        }
        self.graphics_dirty = false;
        let (width, height, frame) = self.render_graphics();
        let row_bytes = width as usize * BYTES_PER_PIXEL;
        display.publish(width, height, |screen, stride| {
            let mut changed: Option<(u32, u32)> = None;
            for y in 0..height as usize {
                let source = &frame[y * row_bytes..][..row_bytes];
                let target = &mut screen[y * stride..][..row_bytes];
                if target != source {
                    target.copy_from_slice(source);
                    let y = y as u32;
                    changed = Some(changed.map_or((y, y), |(first, _)| (first, y)));
                }
            }
            changed.map(|(first, last)| Rect {
                x: 0,
                y: first,
                width,
                height: last - first + 1,
            })
        });
    }
}
