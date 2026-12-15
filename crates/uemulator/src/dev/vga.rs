//! A VGA: its registers, its text mode shown on the terminal, and its graphics modes (the planar
//! 16-colour ones and mode 13h, `graphics.rs`) drawn on the machine's screen when it has one.
//!
//! Only machines that ask for one have it (`DevConfig::vga`): Windows' VGA and boot video
//! drivers, NTLDR's and DOS's text screens program these registers and write characters into
//! B8000h. Text memory is plain guest RAM (only the graphics window, A0000h-AFFFFh, is decoded
//! as MMIO), so text mode only has to look at the RAM: every `MIRROR_INTERVAL_NS` of
//! virtual time `mirror` reads the screen the CRTC describes (start address, rows from the
//! vertical display end and character height, columns from the horizontal display end) and
//! repaints the rows that changed on the console with ANSI escapes, colours from the attribute
//! bytes and the characters through code page 437, then puts the terminal's cursor where the
//! CRTC's is. A graphics mode is drawn on the screen at the same pace, when video memory or a
//! register changed; the terminal only says that the picture is on the screen now.
//!
//! The registers start as the BIOS leaves them for mode 3 (80x25 colour text), from the IBM
//! VGA technical reference's mode tables, since this BIOS does not program them itself. Input
//! status 1 (3DAh) is what polling loops wait on: its vertical retrace bit follows a 60 Hz frame
//! of virtual time and its display-disabled bit toggles on every read, as QEMU's does, so a loop
//! waiting for either edge ends.

use crate::console::ConsoleHandle;
use crate::display::DisplayHandle;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

use super::guestmem::GuestMem;
pub(crate) use crate::ram::{VGA_WINDOW_END, VGA_WINDOW_START};

mod graphics;

const ATTRIBUTE_PORT: u16 = 0x3c0;
const ATTRIBUTE_READ_PORT: u16 = 0x3c1;
/// Misc output on write, input status 0 on read.
const MISC_WRITE_STATUS0_PORT: u16 = 0x3c2;
const VIDEO_ENABLE_PORT: u16 = 0x3c3;
const SEQUENCER_INDEX_PORT: u16 = 0x3c4;
const SEQUENCER_DATA_PORT: u16 = 0x3c5;
const DAC_MASK_PORT: u16 = 0x3c6;
/// DAC read index on write, DAC state on read.
const DAC_READ_INDEX_PORT: u16 = 0x3c7;
const DAC_WRITE_INDEX_PORT: u16 = 0x3c8;
const DAC_DATA_PORT: u16 = 0x3c9;
const FEATURE_READ_PORT: u16 = 0x3ca;
const MISC_READ_PORT: u16 = 0x3cc;
const GRAPHICS_INDEX_PORT: u16 = 0x3ce;
const GRAPHICS_DATA_PORT: u16 = 0x3cf;
const MONO_CRTC_INDEX_PORT: u16 = 0x3b4;
const MONO_CRTC_DATA_PORT: u16 = 0x3b5;
/// Input status 1 on read, feature control on write; the mono and colour addresses.
const MONO_STATUS1_PORT: u16 = 0x3ba;
const COLOR_CRTC_INDEX_PORT: u16 = 0x3d4;
const COLOR_CRTC_DATA_PORT: u16 = 0x3d5;
const COLOR_STATUS1_PORT: u16 = 0x3da;

const SEQUENCER_REGISTERS: usize = 5;
const GRAPHICS_REGISTERS: usize = 9;
const ATTRIBUTE_REGISTERS: usize = 21;
const CRTC_REGISTERS: usize = 25;
const DAC_ENTRIES: usize = 256;
const DAC_COMPONENTS: usize = 3;
/// The DAC holds 6 bits per component.
const DAC_COMPONENT_MASK: u8 = 0x3f;

const ATTRIBUTE_INDEX_MASK: u8 = 0x1f;
/// Bit 5 of the attribute index: the palette is the display's again (clear while loading it).
const ATTRIBUTE_PALETTE_SOURCE: u8 = 0x20;

const STATUS1_DISPLAY_DISABLED: u8 = 0x01;
const STATUS1_VERTICAL_RETRACE: u8 = 0x08;
/// Input status 0's switch sense bit: set, as a colour monitor reads on a real card.
const STATUS0_SWITCH_SENSE: u8 = 0x10;
/// DAC state: the last index written was the read index.
const DAC_STATE_READING: u8 = 0x03;

/// 60 Hz, and the vertical retrace's share of it (about the 45 of 449 lines in mode 3).
const FRAME_NS: u64 = 16_666_667;
const VERTICAL_RETRACE_NS: u64 = 1_600_000;

const CRTC_HORIZONTAL_DISPLAY_END: usize = 0x01;
const CRTC_OVERFLOW: usize = 0x07;
const CRTC_MAX_SCAN_LINE: usize = 0x09;
const CRTC_CURSOR_START: usize = 0x0a;
const CRTC_START_ADDRESS_HIGH: usize = 0x0c;
const CRTC_START_ADDRESS_LOW: usize = 0x0d;
const CRTC_CURSOR_HIGH: usize = 0x0e;
const CRTC_CURSOR_LOW: usize = 0x0f;
const CRTC_VERTICAL_DISPLAY_END: usize = 0x12;
const CRTC_OFFSET: usize = 0x13;
/// Overflow bits 1 and 6 are bits 8 and 9 of the vertical display end.
const OVERFLOW_VDE_BIT8: u8 = 0x02;
const OVERFLOW_VDE_BIT9: u8 = 0x40;
const MAX_SCAN_LINE_MASK: u8 = 0x1f;
const MAX_SCAN_LINE_DOUBLE_SCAN: u8 = 0x80;
const CURSOR_START_DISABLE: u8 = 0x20;

const GRAPHICS_MISC: usize = 0x06;
const GRAPHICS_MISC_GRAPHICS_MODE: u8 = 0x01;
const GRAPHICS_MISC_MEMORY_MAP_SHIFT: u32 = 2;
const GRAPHICS_MISC_MEMORY_MAP_MASK: u8 = 0x03;
/// Memory maps 2 and 3: B0000h and B8000h, 32 KiB each (0 and 1 are A0000h, 128 and 64 KiB).
const MEMORY_MAP_BASES: [u64; 4] = [0xa_0000, 0xa_0000, 0xb_0000, 0xb_8000];
const MEMORY_MAP_BYTES: [u64; 4] = [0x2_0000, 0x1_0000, 0x8000, 0x8000];

/// Mode 3, from the IBM VGA technical reference: 80x25 colour text, 9x16 cells, B8000h.
const MODE3_MISC: u8 = 0x67;
const MODE3_SEQUENCER: [u8; SEQUENCER_REGISTERS] = [0x03, 0x00, 0x03, 0x00, 0x02];
const MODE3_CRTC: [u8; CRTC_REGISTERS] = [
    0x5f, 0x4f, 0x50, 0x82, 0x55, 0x81, 0xbf, 0x1f, 0x00, 0x4f, 0x0d, 0x0e, 0x00, 0x00, 0x00, 0x00,
    0x9c, 0x8e, 0x8f, 0x28, 0x1f, 0x96, 0xb9, 0xa3, 0xff,
];
const MODE3_GRAPHICS: [u8; GRAPHICS_REGISTERS] =
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x0e, 0x00, 0xff];
const MODE3_ATTRIBUTE: [u8; ATTRIBUTE_REGISTERS] = [
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x14, 0x07, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f,
    0x0c, 0x00, 0x0f, 0x08, 0x00,
];

/// How often the terminal is brought up to date with text memory.
const MIRROR_INTERVAL_NS: u64 = 50_000_000;
/// No text mode has more; a CRTC programmed for more is clamped rather than trusted.
const MAX_COLUMNS: usize = 132;
const MAX_ROWS: usize = 60;
const BYTES_PER_CELL: usize = 2;
/// The VGA's colour order is blue-green-red in bits 0-2; ANSI's is red-green-blue.
const VGA_TO_ANSI: [u8; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
const ATTRIBUTE_FOREGROUND_BRIGHT: u8 = 0x08;
const ATTRIBUTE_BACKGROUND_SHIFT: u32 = 4;
/// Bit 7 is blink (the attribute mode control's default), not a bright background.
const ATTRIBUTE_BACKGROUND_MASK: u8 = 0x07;

#[derive(Snapshot)]
pub(crate) struct Vga {
    misc_output: u8,
    sequencer_index: u8,
    sequencer: [u8; SEQUENCER_REGISTERS],
    graphics_index: u8,
    graphics: [u8; GRAPHICS_REGISTERS],
    attribute_index: u8,
    attribute: [u8; ATTRIBUTE_REGISTERS],
    /// Whether the next write to 3C0h is data (true) or an index; reading input status 1 makes
    /// it an index again.
    attribute_expects_data: bool,
    crtc_index: u8,
    crtc: [u8; CRTC_REGISTERS],
    dac_mask: u8,
    dac_read_index: u8,
    dac_write_index: u8,
    /// Which of red, green, blue the next data access is.
    dac_component: u8,
    dac_reading: bool,
    dac: [[u8; DAC_COMPONENTS]; DAC_ENTRIES],
    feature_control: u8,
    display_disabled_toggle: bool,
    memory: graphics::VideoMemory,
    /// Video memory or a register changed since the screen was last drawn.
    #[snapshot(skip)]
    graphics_dirty: bool,
    #[snapshot(skip)]
    display: Option<DisplayHandle>,
    #[snapshot(skip)]
    mirror: TextMirror,
}

/// What the terminal shows, to repaint only what changed.
#[derive(Default)]
struct TextMirror {
    console: Option<ConsoleHandle>,
    next_due: u64,
    columns: usize,
    rows: usize,
    shown: Vec<u8>,
    cursor: Option<(usize, usize)>,
    /// The terminal was last told that a graphics mode is on.
    in_graphics: bool,
}

impl Vga {
    /// `console` is where text mode is shown and `display` where graphics modes are; without
    /// either that mode is kept but not shown.
    pub fn new(console: Option<ConsoleHandle>, display: Option<DisplayHandle>) -> Self {
        Vga {
            misc_output: MODE3_MISC,
            sequencer_index: 0,
            sequencer: MODE3_SEQUENCER,
            graphics_index: 0,
            graphics: MODE3_GRAPHICS,
            attribute_index: ATTRIBUTE_PALETTE_SOURCE,
            attribute: MODE3_ATTRIBUTE,
            attribute_expects_data: false,
            crtc_index: 0,
            crtc: MODE3_CRTC,
            dac_mask: 0xff,
            dac_read_index: 0,
            dac_write_index: 0,
            dac_component: 0,
            dac_reading: false,
            dac: default_dac(),
            feature_control: 0,
            display_disabled_toggle: false,
            memory: graphics::VideoMemory::new(),
            graphics_dirty: true,
            display,
            mirror: TextMirror {
                console,
                ..TextMirror::default()
            },
        }
    }

    pub fn decodes(port: u16) -> bool {
        matches!(
            port,
            ATTRIBUTE_PORT
                ..=GRAPHICS_DATA_PORT
                    | MONO_CRTC_INDEX_PORT
                    | MONO_CRTC_DATA_PORT
                    | MONO_STATUS1_PORT
                    | COLOR_CRTC_INDEX_PORT
                    | COLOR_CRTC_DATA_PORT
                    | COLOR_STATUS1_PORT
        )
    }

    /// A word or dword access is a byte access to each port in turn, low byte first, as the ISA
    /// bus splits it: `out 3CEh, ax` sets the graphics controller's index from AL and the
    /// register it selects from AH. Windows' boot video driver programs the whole mode that way.
    pub fn read_wide(&mut self, port: u16, size: u8, now: u64) -> u32 {
        (0..size).fold(0, |value, byte| {
            value | (self.read(port.wrapping_add(byte.into()), now) as u32) << (8 * byte)
        })
    }

    pub fn write_wide(&mut self, port: u16, size: u8, value: u32) {
        for byte in 0..size {
            self.write(port.wrapping_add(byte.into()), (value >> (8 * byte)) as u8);
        }
    }

    pub fn read(&mut self, port: u16, now: u64) -> u8 {
        match port {
            ATTRIBUTE_PORT => self.attribute_index,
            ATTRIBUTE_READ_PORT => {
                let index = (self.attribute_index & ATTRIBUTE_INDEX_MASK) as usize;
                self.attribute.get(index).copied().unwrap_or(0)
            }
            MISC_WRITE_STATUS0_PORT => STATUS0_SWITCH_SENSE,
            VIDEO_ENABLE_PORT => 1,
            SEQUENCER_INDEX_PORT => self.sequencer_index,
            SEQUENCER_DATA_PORT => self
                .sequencer
                .get(self.sequencer_index as usize)
                .copied()
                .unwrap_or(0),
            DAC_MASK_PORT => self.dac_mask,
            DAC_READ_INDEX_PORT => {
                if self.dac_reading {
                    DAC_STATE_READING
                } else {
                    0
                }
            }
            DAC_WRITE_INDEX_PORT => self.dac_write_index,
            DAC_DATA_PORT => {
                let value = self.dac[self.dac_read_index as usize][self.dac_component as usize];
                self.advance_dac(true);
                value
            }
            FEATURE_READ_PORT => self.feature_control,
            MISC_READ_PORT => self.misc_output,
            GRAPHICS_INDEX_PORT => self.graphics_index,
            GRAPHICS_DATA_PORT => self
                .graphics
                .get(self.graphics_index as usize)
                .copied()
                .unwrap_or(0),
            MONO_CRTC_INDEX_PORT | COLOR_CRTC_INDEX_PORT => self.crtc_index,
            MONO_CRTC_DATA_PORT | COLOR_CRTC_DATA_PORT => self
                .crtc
                .get(self.crtc_index as usize)
                .copied()
                .unwrap_or(0),
            MONO_STATUS1_PORT | COLOR_STATUS1_PORT => {
                self.attribute_expects_data = false;
                self.display_disabled_toggle = !self.display_disabled_toggle;
                let mut status = 0;
                if now % FRAME_NS < VERTICAL_RETRACE_NS {
                    status |= STATUS1_VERTICAL_RETRACE | STATUS1_DISPLAY_DISABLED;
                } else if self.display_disabled_toggle {
                    status |= STATUS1_DISPLAY_DISABLED;
                }
                status
            }
            _ => 0xff,
        }
    }

    pub fn write(&mut self, port: u16, value: u8) {
        // Any register can change the picture (the palette, the start address, the mode).
        self.graphics_dirty = true;
        match port {
            ATTRIBUTE_PORT => {
                if self.attribute_expects_data {
                    let index = (self.attribute_index & ATTRIBUTE_INDEX_MASK) as usize;
                    if let Some(register) = self.attribute.get_mut(index) {
                        *register = value;
                    }
                } else {
                    self.attribute_index = value;
                }
                self.attribute_expects_data = !self.attribute_expects_data;
            }
            MISC_WRITE_STATUS0_PORT => self.misc_output = value,
            SEQUENCER_INDEX_PORT => self.sequencer_index = value,
            SEQUENCER_DATA_PORT => {
                if let Some(register) = self.sequencer.get_mut(self.sequencer_index as usize) {
                    *register = value;
                }
            }
            DAC_MASK_PORT => self.dac_mask = value,
            DAC_READ_INDEX_PORT => {
                self.dac_read_index = value;
                self.dac_component = 0;
                self.dac_reading = true;
            }
            DAC_WRITE_INDEX_PORT => {
                self.dac_write_index = value;
                self.dac_component = 0;
                self.dac_reading = false;
            }
            DAC_DATA_PORT => {
                self.dac[self.dac_write_index as usize][self.dac_component as usize] =
                    value & DAC_COMPONENT_MASK;
                self.advance_dac(false);
            }
            GRAPHICS_INDEX_PORT => self.graphics_index = value,
            GRAPHICS_DATA_PORT => {
                if let Some(register) = self.graphics.get_mut(self.graphics_index as usize) {
                    *register = value;
                }
            }
            MONO_CRTC_INDEX_PORT | COLOR_CRTC_INDEX_PORT => self.crtc_index = value,
            MONO_CRTC_DATA_PORT | COLOR_CRTC_DATA_PORT => {
                if let Some(register) = self.crtc.get_mut(self.crtc_index as usize) {
                    *register = value;
                }
            }
            MONO_STATUS1_PORT | COLOR_STATUS1_PORT => self.feature_control = value,
            _ => {}
        }
    }

    /// After the third component the index moves on to the next entry.
    fn advance_dac(&mut self, reading: bool) {
        self.dac_component += 1;
        if self.dac_component as usize == DAC_COMPONENTS {
            self.dac_component = 0;
            if reading {
                self.dac_read_index = self.dac_read_index.wrapping_add(1);
            } else {
                self.dac_write_index = self.dac_write_index.wrapping_add(1);
            }
        }
    }

    /// What a BIOS mode set does to video memory: all four planes zeroed. Only the BIOS
    /// calls it, and the BIOS is hosted-only.
    #[cfg(not(freestanding))]
    pub fn clear_video_memory(&mut self) {
        self.memory.clear();
        self.graphics_dirty = true;
    }

    /// The graphics mode's width and height, or `None` in a text mode.
    #[cfg(test)]
    pub fn graphics_size(&self) -> Option<(usize, usize)> {
        let (width, height, _) = self.graphics_geometry();
        (!self.text_mode()).then_some((width, height))
    }

    fn text_mode(&self) -> bool {
        self.graphics[GRAPHICS_MISC] & GRAPHICS_MISC_GRAPHICS_MODE == 0
    }

    /// Where the memory window the graphics controller maps starts, and its size.
    fn memory_window(&self) -> (u64, u64) {
        let map = (self.graphics[GRAPHICS_MISC] >> GRAPHICS_MISC_MEMORY_MAP_SHIFT
            & GRAPHICS_MISC_MEMORY_MAP_MASK) as usize;
        (MEMORY_MAP_BASES[map], MEMORY_MAP_BYTES[map])
    }

    /// Whether `address` is in the graphics window, which is this device's MMIO.
    pub fn mmio_decodes(address: u64) -> bool {
        (VGA_WINDOW_START..VGA_WINDOW_END).contains(&address)
    }

    /// `size` bytes, little-endian, the lowest address first (each byte reloads the latches).
    pub fn mmio_read(&mut self, address: u64, size: u8) -> u64 {
        (0..size as u64).fold(0, |value, byte| {
            value | (self.memory_read(address + byte) as u64) << (8 * byte)
        })
    }

    pub fn mmio_write(&mut self, address: u64, size: u8, value: u64) {
        for byte in 0..size as u64 {
            self.memory_write(address + byte, (value >> (8 * byte)) as u8);
        }
    }

    /// Scan lines the CRTC displays (vertical display end plus one), and how many times each
    /// row of pixels or characters repeats from double scanning.
    fn scan_lines(&self) -> (usize, usize) {
        let overflow = self.crtc[CRTC_OVERFLOW];
        let mut lines = self.crtc[CRTC_VERTICAL_DISPLAY_END] as usize + 1;
        if overflow & OVERFLOW_VDE_BIT8 != 0 {
            lines += 0x100;
        }
        if overflow & OVERFLOW_VDE_BIT9 != 0 {
            lines += 0x200;
        }
        let max_scan_line = self.crtc[CRTC_MAX_SCAN_LINE];
        let mut repeat = 1;
        if max_scan_line & MAX_SCAN_LINE_DOUBLE_SCAN != 0 {
            repeat = 2;
        }
        // In a graphics mode the maximum scan line repeats pixel rows (mode 13h's 200 lines
        // are 400 scan lines); in text mode it is the character cell's height instead.
        if !self.text_mode() {
            repeat *= (max_scan_line & MAX_SCAN_LINE_MASK) as usize + 1;
        }
        (lines, repeat)
    }

    /// Columns and rows of the text screen the CRTC is programmed for.
    pub fn text_geometry(&self) -> (usize, usize) {
        let columns = self.crtc[CRTC_HORIZONTAL_DISPLAY_END] as usize + 1;
        let (scan_lines, repeat) = self.scan_lines();
        let lines = scan_lines / repeat;
        let cell_height = (self.crtc[CRTC_MAX_SCAN_LINE] & MAX_SCAN_LINE_MASK) as usize + 1;
        (
            columns.clamp(1, MAX_COLUMNS),
            (lines / cell_height).clamp(1, MAX_ROWS),
        )
    }

    /// The cell the cursor is in, if it is shown and on the screen.
    fn cursor(&self, columns: usize, rows: usize) -> Option<(usize, usize)> {
        if self.crtc[CRTC_CURSOR_START] & CURSOR_START_DISABLE != 0 {
            return None;
        }
        let location =
            (self.crtc[CRTC_CURSOR_HIGH] as usize) << 8 | self.crtc[CRTC_CURSOR_LOW] as usize;
        let offset = location.checked_sub(self.start_address())?;
        let (row, column) = (
            offset / self.row_stride(columns),
            offset % self.row_stride(columns),
        );
        (row < rows && column < columns).then_some((row, column))
    }

    fn start_address(&self) -> usize {
        (self.crtc[CRTC_START_ADDRESS_HIGH] as usize) << 8
            | self.crtc[CRTC_START_ADDRESS_LOW] as usize
    }

    /// Cells from one row to the next: the offset register counts words, two cells each.
    fn row_stride(&self, columns: usize) -> usize {
        match self.crtc[CRTC_OFFSET] as usize * 2 {
            0 => columns,
            stride => stride,
        }
    }

    /// Brings the terminal up to date with text memory, or the screen with a graphics mode, at
    /// most every `MIRROR_INTERVAL_NS`.
    pub fn mirror(&mut self, now: u64, mem: &GuestMem) {
        if now < self.mirror.next_due {
            return;
        }
        self.mirror.next_due = now + MIRROR_INTERVAL_NS;
        if !self.text_mode() {
            self.show_graphics();
            if !self.mirror.in_graphics {
                self.mirror.in_graphics = true;
                let (width, height, _) = self.graphics_geometry();
                let shown = if self.display.is_some() {
                    "on the screen"
                } else {
                    "not shown: the machine has no screen"
                };
                // Forget the text screen, so it is drawn in full when text mode comes back.
                self.mirror.columns = 0;
                if let Some(console) = &self.mirror.console {
                    console.guest_tx_bytes(
                        format!(
                            "\x1b[0m\x1b[2J\x1b[H[VGA graphics mode {width}x{height}, {shown}]\r\n"
                        )
                        .as_bytes(),
                    );
                }
            }
            return;
        }
        self.mirror.in_graphics = false;
        if self.mirror.console.is_none() {
            return;
        }
        let (columns, rows) = self.text_geometry();
        let stride = self.row_stride(columns);
        let (window_base, window_bytes) = self.memory_window();
        let mut screen = vec![0u8; rows * columns * BYTES_PER_CELL];
        for row in 0..rows {
            let cell = self.start_address() + row * stride;
            // The address wraps within the window, as the CRTC's counter does.
            for column in 0..columns {
                let offset = ((cell + column) * BYTES_PER_CELL) as u64 % window_bytes;
                let at = (row * columns + column) * BYTES_PER_CELL;
                mem.read(window_base + offset, &mut screen[at..at + BYTES_PER_CELL]);
            }
        }
        let cursor = self.cursor(columns, rows);
        let output = self.mirror.update(columns, rows, screen, cursor);
        if !output.is_empty()
            && let Some(console) = &self.mirror.console
        {
            console.guest_tx_bytes(&output);
        }
    }
}

impl TextMirror {
    /// The escapes that turn the screen last shown into `screen`.
    fn update(
        &mut self,
        columns: usize,
        rows: usize,
        screen: Vec<u8>,
        cursor: Option<(usize, usize)>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let resized = (columns, rows) != (self.columns, self.rows);
        if resized {
            out.extend_from_slice(b"\x1b[0m\x1b[2J");
        }
        let row_bytes = columns * BYTES_PER_CELL;
        let mut changed = false;
        for row in 0..rows {
            let line = &screen[row * row_bytes..(row + 1) * row_bytes];
            if !resized && self.shown[row * row_bytes..(row + 1) * row_bytes] == *line {
                continue;
            }
            changed = true;
            out.extend_from_slice(format!("\x1b[{};1H", row + 1).as_bytes());
            let mut attribute = None;
            for cell in line.as_chunks::<BYTES_PER_CELL>().0 {
                let [character, cell_attribute] = *cell;
                if attribute != Some(cell_attribute) {
                    attribute = Some(cell_attribute);
                    out.extend_from_slice(sgr(cell_attribute).as_bytes());
                }
                let mut encoded = [0; 4];
                out.extend_from_slice(cp437(character).encode_utf8(&mut encoded).as_bytes());
            }
            out.extend_from_slice(b"\x1b[0m");
        }
        if changed || cursor != self.cursor {
            match cursor {
                Some((row, column)) => out.extend_from_slice(
                    format!("\x1b[{};{}H\x1b[?25h", row + 1, column + 1).as_bytes(),
                ),
                None => out.extend_from_slice(b"\x1b[?25l"),
            }
        }
        self.columns = columns;
        self.rows = rows;
        self.shown = screen;
        self.cursor = cursor;
        out
    }
}

/// The DAC as the BIOS loads it for the 16-colour modes: entry `i` of the first 64 is the EGA
/// colour whose bits are, high to low, secondary red, green, blue, then primary red, green,
/// blue; a primary bit is two thirds of full scale and a secondary one a third.
fn default_dac() -> [[u8; DAC_COMPONENTS]; DAC_ENTRIES] {
    const EGA_COLORS: usize = 64;
    const PRIMARY: u8 = 0x2a;
    const SECONDARY: u8 = 0x15;
    let mut dac = [[0; DAC_COMPONENTS]; DAC_ENTRIES];
    for (index, entry) in dac.iter_mut().enumerate().take(EGA_COLORS) {
        let component = |primary_bit: usize, secondary_bit: usize| {
            (index >> primary_bit & 1) as u8 * PRIMARY
                + (index >> secondary_bit & 1) as u8 * SECONDARY
        };
        *entry = [component(2, 5), component(1, 4), component(0, 3)];
    }
    dac
}

/// The SGR sequence for a VGA attribute byte with the default attribute controller set-up:
/// foreground in bits 0-3 (bit 3 bright), background in bits 4-6.
fn sgr(attribute: u8) -> String {
    let foreground = VGA_TO_ANSI[(attribute & 0x07) as usize];
    let bright = attribute & ATTRIBUTE_FOREGROUND_BRIGHT != 0;
    let background =
        VGA_TO_ANSI[(attribute >> ATTRIBUTE_BACKGROUND_SHIFT & ATTRIBUTE_BACKGROUND_MASK) as usize];
    let foreground_base = if bright { 90 } else { 30 };
    format!("\x1b[{};{}m", foreground_base + foreground, 40 + background)
}

/// Code page 437, the VGA's character set, as Unicode. The control range shows the glyphs the
/// ROM font draws for it (smileys, card suits, arrows), not controls.
fn cp437(byte: u8) -> char {
    const LOW: [char; 32] = [
        ' ', '☺', '☻', '♥', '♦', '♣', '♠', '•', '◘', '○', '◙', '♂', '♀', '♪', '♫', '☼', '►', '◄',
        '↕', '‼', '¶', '§', '▬', '↨', '↑', '↓', '→', '←', '∟', '↔', '▲', '▼',
    ];
    const HIGH: [char; 128] = [
        'Ç', 'ü', 'é', 'â', 'ä', 'à', 'å', 'ç', 'ê', 'ë', 'è', 'ï', 'î', 'ì', 'Ä', 'Å', 'É', 'æ',
        'Æ', 'ô', 'ö', 'ò', 'û', 'ù', 'ÿ', 'Ö', 'Ü', '¢', '£', '¥', '₧', 'ƒ', 'á', 'í', 'ó', 'ú',
        'ñ', 'Ñ', 'ª', 'º', '¿', '⌐', '¬', '½', '¼', '¡', '«', '»', '░', '▒', '▓', '│', '┤', '╡',
        '╢', '╖', '╕', '╣', '║', '╗', '╝', '╜', '╛', '┐', '└', '┴', '┬', '├', '─', '┼', '╞', '╟',
        '╚', '╔', '╩', '╦', '╠', '═', '╬', '╧', '╨', '╤', '╥', '╙', '╘', '╒', '╓', '╫', '╪', '┘',
        '┌', '█', '▄', '▌', '▐', '▀', 'α', 'ß', 'Γ', 'π', 'Σ', 'σ', 'µ', 'τ', 'Φ', 'Θ', 'Ω', 'δ',
        '∞', 'φ', 'ε', '∩', '≡', '±', '≥', '≤', '⌠', '⌡', '÷', '≈', '°', '∙', '·', '√', 'ⁿ', '²',
        '■', ' ',
    ];
    match byte {
        0x00..0x20 => LOW[byte as usize],
        0x7f => '⌂',
        0x20..0x7f => byte as char,
        _ => HIGH[byte as usize - 0x80],
    }
}

#[cfg(test)]
mod tests;
