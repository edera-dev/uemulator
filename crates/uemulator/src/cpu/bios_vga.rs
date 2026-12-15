//! `int 10h` on a machine with a VGA (`MachineConfig::vga`): text goes into B8000h and the
//! cursor into the CRTC, as a VGA BIOS does, and the VGA's mirror (`dev/vga.rs`) shows both on
//! the terminal. Without a VGA `bios_video` writes to the 16550 instead.
//!
//! Text output in mode 3 only, one page. A mode set programs the VGA's registers for modes 3,
//! 12h and 13h from the standard tables and clears the screen; other modes are recorded but
//! leave the registers alone. Windows' HAL sets mode 12h this way (from virtual-8086 mode) and
//! its boot video driver then draws on the registers as they were left, so a mode set that only
//! recorded the number left Windows drawing its boot screen into a text mode.

use super::*;

const TEXT_BASE: u64 = 0xb_8000;
const BLANK_ATTRIBUTE: u8 = 0x07;
const CRTC_INDEX_PORT: u16 = 0x3d4;
const CRTC_DATA_PORT: u16 = 0x3d5;
const CRTC_CURSOR_START: u8 = 0x0a;
const CRTC_CURSOR_END: u8 = 0x0b;
const CRTC_CURSOR_HIGH: u8 = 0x0e;
const CRTC_CURSOR_LOW: u8 = 0x0f;
/// AL bit 7 of a mode set: keep the screen's contents.
const MODE_KEEP_MEMORY: u8 = 0x80;
const MODE_MASK: u8 = 0x7f;
/// `int 10h` AH=1Ah's answer: VGA with a colour display, and the function number in AL to say
/// the function exists.
const DISPLAY_COMBINATION_VGA_COLOR: u16 = 0x0008;
const FUNCTION_SUPPORTED: u8 = 0x1a;
/// AH=12h BL=10h: colour, 256 KiB, and the feature and switch bits of a VGA.
const EGA_INFO_SUBFUNCTION: u8 = 0x10;
const EGA_INFO_COLOR_256K: u16 = 0x0003;
const EGA_INFO_SWITCHES: u16 = 0x0009;
/// AH=11h AL=30h: font information.
const FONT_INFO_SUBFUNCTION: u8 = 0x30;
/// AH=13h: bit 0 moves the cursor, bit 1 says the string interleaves attributes.
const WRITE_STRING_MOVE_CURSOR: u8 = 0x01;
const WRITE_STRING_WITH_ATTRIBUTES: u8 = 0x02;

const MISC_WRITE_PORT: u16 = 0x3c2;
const SEQUENCER_INDEX_PORT: u16 = 0x3c4;
const SEQUENCER_DATA_PORT: u16 = 0x3c5;
const GRAPHICS_INDEX_PORT: u16 = 0x3ce;
const GRAPHICS_DATA_PORT: u16 = 0x3cf;
const ATTRIBUTE_PORT: u16 = 0x3c0;
/// Reading input status 1 makes the next write to 3C0h an index.
const STATUS1_PORT: u16 = 0x3da;
/// Attribute index bit 5: the palette drives the screen again (clear while it is loaded).
const ATTRIBUTE_PALETTE_ON: u8 = 0x20;
/// Graphics controller register 6 bit 0: a graphics mode rather than text.
const GRAPHICS_MISCELLANEOUS: usize = 0x06;
const MISCELLANEOUS_GRAPHICS: u8 = 0x01;
/// CRTC 11h bit 7 write-protects CRTC 0-7.
const CRTC_VERTICAL_RETRACE_END: u8 = 0x11;
const CRTC_PROTECT: u8 = 0x80;
const VIDEO_MODE_TEXT_80X25_COLOR: u8 = 0x03;
const VIDEO_MODE_640X480X16: u8 = 0x12;
const VIDEO_MODE_320X200X256: u8 = 0x13;
/// Rows minus one the BIOS data area holds for mode 12h (480 lines of 16-line characters).
const GRAPHICS_640X480_ROWS: u8 = 30;
const GRAPHICS_320X200_COLUMNS: u8 = 40;

/// The registers a VGA BIOS loads for a mode (IBM VGA Technical Reference, "BIOS video modes";
/// the same values QEMU's and SeaBIOS's VGA BIOS tables have).
struct ModeRegisters {
    misc: u8,
    sequencer: [u8; 5],
    crtc: [u8; 25],
    attribute: [u8; 20],
    graphics: [u8; 9],
}

const MODE_3_REGISTERS: ModeRegisters = ModeRegisters {
    misc: 0x67,
    sequencer: [0x03, 0x00, 0x03, 0x00, 0x02],
    crtc: [
        0x5f, 0x4f, 0x50, 0x82, 0x55, 0x81, 0xbf, 0x1f, 0x00, 0x4f, 0x0d, 0x0e, 0x00, 0x00, 0x00,
        0x00, 0x9c, 0x8e, 0x8f, 0x28, 0x1f, 0x96, 0xb9, 0xa3, 0xff,
    ],
    attribute: [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x14, 0x07, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e,
        0x3f, 0x0c, 0x00, 0x0f, 0x08,
    ],
    graphics: [0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x0e, 0x00, 0xff],
};

const MODE_12H_REGISTERS: ModeRegisters = ModeRegisters {
    misc: 0xe3,
    sequencer: [0x03, 0x01, 0x0f, 0x00, 0x06],
    crtc: [
        0x5f, 0x4f, 0x50, 0x82, 0x54, 0x80, 0x0b, 0x3e, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0xea, 0x8c, 0xdf, 0x28, 0x00, 0xe7, 0x04, 0xe3, 0xff,
    ],
    attribute: [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x14, 0x07, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e,
        0x3f, 0x01, 0x00, 0x0f, 0x00,
    ],
    graphics: [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x0f, 0xff],
};

const MODE_13H_REGISTERS: ModeRegisters = ModeRegisters {
    misc: 0x63,
    sequencer: [0x03, 0x01, 0x0f, 0x00, 0x0e],
    crtc: [
        0x5f, 0x4f, 0x50, 0x82, 0x54, 0x80, 0xbf, 0x1f, 0x00, 0x41, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x9c, 0x8e, 0x8f, 0x28, 0x40, 0x96, 0xb9, 0xa3, 0xff,
    ],
    attribute: [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f, 0x41, 0x00, 0x0f, 0x00,
    ],
    graphics: [0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x05, 0x0f, 0xff],
};

impl Cpu {
    pub(super) fn bios_vga_install(&mut self) {
        self.bios_vga_clear();
        self.bios_vga_set_cursor(0, 0);
    }

    fn bios_vga_geometry(&self) -> (u8, u8) {
        let columns = self
            .peek(BDA_COLUMNS, 1)
            .map_or(TEXT_COLUMNS, |b| b[0])
            .max(1);
        let rows = self
            .peek(BDA_ROWS, 1)
            .map_or(TEXT_ROWS - 1, |b| b[0])
            .saturating_add(1);
        (columns, rows)
    }

    fn bios_vga_cell_address(&self, row: u8, column: u8) -> u64 {
        let (columns, _) = self.bios_vga_geometry();
        TEXT_BASE + (row as u64 * columns as u64 + column as u64) * 2
    }

    fn bios_vga_cursor(&self) -> (u8, u8) {
        let [column, row] = self.peek_u16(BDA_CURSOR).unwrap_or(0).to_le_bytes();
        (row, column)
    }

    fn bios_vga_crtc(&mut self, index: u8, value: u8) {
        self.port_write(CRTC_INDEX_PORT, index as u32);
        self.port_write(CRTC_DATA_PORT, value as u32);
    }

    fn bios_vga_set_cursor(&mut self, row: u8, column: u8) {
        self.store_u16(BDA_CURSOR, u16::from_le_bytes([column, row]));
        let (columns, _) = self.bios_vga_geometry();
        let location = row as u16 * columns as u16 + column as u16;
        self.bios_vga_crtc(CRTC_CURSOR_HIGH, (location >> 8) as u8);
        self.bios_vga_crtc(CRTC_CURSOR_LOW, location as u8);
    }

    fn bios_vga_clear(&mut self) {
        let (columns, rows) = self.bios_vga_geometry();
        let cells = columns as usize * rows as usize;
        let blank: Vec<u8> = [b' ', BLANK_ATTRIBUTE].repeat(cells);
        self.store(TEXT_BASE, &blank);
    }

    /// AH=00h. The text routines keep using B8000h and the BIOS data area's geometry, so the
    /// graphics modes record 80 columns (40 for mode 13h) and their rows of 8x16 characters as a
    /// VGA BIOS does, and only text modes blank B8000h.
    fn bios_vga_set_mode(&mut self, requested: u8) {
        let mode = requested & MODE_MASK;
        let keep_memory = requested & MODE_KEEP_MEMORY != 0;
        let (registers, columns, rows) = match mode {
            VIDEO_MODE_640X480X16 => (
                Some(&MODE_12H_REGISTERS),
                TEXT_COLUMNS,
                GRAPHICS_640X480_ROWS,
            ),
            VIDEO_MODE_320X200X256 => (
                Some(&MODE_13H_REGISTERS),
                GRAPHICS_320X200_COLUMNS,
                TEXT_ROWS,
            ),
            VIDEO_MODE_TEXT_80X25_COLOR => (Some(&MODE_3_REGISTERS), TEXT_COLUMNS, TEXT_ROWS),
            _ => (None, TEXT_COLUMNS, TEXT_ROWS),
        };
        self.store(BDA_VIDEO_MODE, &[mode]);
        self.store_u16(BDA_COLUMNS, columns as u16);
        self.store(BDA_ROWS, &[rows - 1]);
        if let Some(registers) = registers {
            self.bios_vga_program(registers);
        }
        let graphics = registers.is_some_and(|registers| {
            registers.graphics[GRAPHICS_MISCELLANEOUS] & MISCELLANEOUS_GRAPHICS != 0
        });
        if !keep_memory {
            if graphics {
                self.dev.lock().vga_clear_video_memory();
            } else {
                self.bios_vga_clear();
            }
        }
        self.bios_vga_set_cursor(0, 0);
    }

    /// Loads every register of `registers`, the CRTC unprotected first and the screen turned
    /// back on (attribute index bit 5) last.
    fn bios_vga_program(&mut self, registers: &ModeRegisters) {
        self.port_write(MISC_WRITE_PORT, registers.misc as u32);
        for (index, value) in registers.sequencer.iter().enumerate() {
            self.port_write(SEQUENCER_INDEX_PORT, index as u32);
            self.port_write(SEQUENCER_DATA_PORT, *value as u32);
        }
        let unprotected = registers.crtc[CRTC_VERTICAL_RETRACE_END as usize] & !CRTC_PROTECT;
        self.bios_vga_crtc(CRTC_VERTICAL_RETRACE_END, unprotected);
        for (index, value) in registers.crtc.iter().enumerate() {
            self.bios_vga_crtc(index as u8, *value);
        }
        for (index, value) in registers.graphics.iter().enumerate() {
            self.port_write(GRAPHICS_INDEX_PORT, index as u32);
            self.port_write(GRAPHICS_DATA_PORT, *value as u32);
        }
        self.port_read(STATUS1_PORT);
        for (index, value) in registers.attribute.iter().enumerate() {
            self.port_write(ATTRIBUTE_PORT, index as u32);
            self.port_write(ATTRIBUTE_PORT, *value as u32);
        }
        self.port_write(ATTRIBUTE_PORT, ATTRIBUTE_PALETTE_ON as u32);
    }

    /// AH=06h/07h: moves the window's rows up (or down) by `lines`, blanking with `attribute`;
    /// 0 lines (or more than the window has) blanks all of it.
    fn bios_vga_scroll(
        &mut self,
        up: bool,
        lines: u8,
        attribute: u8,
        top_left: u16,
        bottom_right: u16,
    ) {
        let (columns, rows) = self.bios_vga_geometry();
        let [left, top] = top_left.to_le_bytes();
        let [right, bottom] = bottom_right.to_le_bytes();
        let (right, bottom) = (right.min(columns - 1), bottom.min(rows - 1));
        if left > right || top > bottom {
            return;
        }
        let height = bottom - top + 1;
        let lines = if lines == 0 || lines >= height {
            height
        } else {
            lines
        };
        let width = (right - left + 1) as usize * 2;
        let order: Vec<u8> = if up {
            (top..=bottom).collect()
        } else {
            (top..=bottom).rev().collect()
        };
        for row in order {
            let source = if up {
                row.checked_add(lines).filter(|source| *source <= bottom)
            } else {
                row.checked_sub(lines).filter(|source| *source >= top)
            };
            let line = match source {
                Some(source) => {
                    let at = self.bios_vga_cell_address(source, left);
                    self.peek(at, width).map(<[u8]>::to_vec).unwrap_or_default()
                }
                None => [b' ', attribute].repeat(width / 2),
            };
            let at = self.bios_vga_cell_address(row, left);
            self.store(at, &line);
        }
    }

    /// Writes `character` (and `attribute`, when given) at the cell, keeping the cell's
    /// attribute otherwise.
    fn bios_vga_put_cell(&mut self, row: u8, column: u8, character: u8, attribute: Option<u8>) {
        let at = self.bios_vga_cell_address(row, column);
        self.store(at, &[character]);
        if let Some(attribute) = attribute {
            self.store(at + 1, &[attribute]);
        }
    }

    /// AH=0Eh: the control characters move the cursor, anything else is drawn and advances it,
    /// and running off the last row scrolls the screen.
    pub(super) fn bios_vga_teletype(&mut self, character: u8, attribute: Option<u8>) {
        let (columns, rows) = self.bios_vga_geometry();
        let (mut row, mut column) = self.bios_vga_cursor();
        match character {
            BELL => return,
            BACKSPACE => column = column.saturating_sub(1),
            CARRIAGE_RETURN => column = 0,
            LINE_FEED => row += 1,
            _ => {
                self.bios_vga_put_cell(row, column, character, attribute);
                column += 1;
                if column >= columns {
                    column = 0;
                    row += 1;
                }
            }
        }
        if row >= rows {
            let last = self.bios_vga_cell_address(rows - 1, 0);
            // The new line takes the attribute of the cell the cursor was on, as on a real BIOS.
            let blank = self.peek(last + 1, 1).map_or(BLANK_ATTRIBUTE, |b| b[0]);
            self.bios_vga_scroll(
                true,
                1,
                blank,
                0,
                u16::from_le_bytes([columns - 1, rows - 1]),
            );
            row = rows - 1;
        }
        self.bios_vga_set_cursor(row, column);
    }

    pub(super) fn bios_vga_video(&mut self) {
        let (columns, rows) = self.bios_vga_geometry();
        match self.ah() {
            0x00 => self.bios_vga_set_mode(self.al()),
            0x01 => {
                let shape = self.reg16(RCX);
                self.store_u16(BDA_CURSOR_SHAPE, shape);
                let [end, start] = shape.to_le_bytes();
                self.bios_vga_crtc(CRTC_CURSOR_START, start);
                self.bios_vga_crtc(CRTC_CURSOR_END, end);
            }
            0x02 => {
                let (row, column) = (self.dh().min(rows - 1), self.dl().min(columns - 1));
                self.bios_vga_set_cursor(row, column);
            }
            0x03 => {
                let (row, column) = self.bios_vga_cursor();
                let shape = self.peek_u16(BDA_CURSOR_SHAPE).unwrap_or(CURSOR_SHAPE);
                self.set_reg16(RCX, shape);
                self.set_reg16(RDX, u16::from_le_bytes([column, row]));
            }
            0x06 | 0x07 => {
                let attribute = (self.gpr[RBX] >> 8) as u8;
                let (lines, top_left, bottom_right) = (self.al(), self.reg16(RCX), self.reg16(RDX));
                self.bios_vga_scroll(self.ah() == 0x06, lines, attribute, top_left, bottom_right);
            }
            0x08 => {
                let (row, column) = self.bios_vga_cursor();
                let at = self.bios_vga_cell_address(row, column);
                let cell = self.peek_u16(at).unwrap_or(0x0720);
                self.set_reg16(RAX, cell);
            }
            0x09 | 0x0a => {
                let (row, column) = self.bios_vga_cursor();
                let character = self.al();
                let attribute = (self.ah() == 0x09).then_some(self.gpr[RBX] as u8);
                let start = row as usize * columns as usize + column as usize;
                let cells = columns as usize * rows as usize;
                let count = (self.reg16(RCX) as usize).min(cells.saturating_sub(start));
                for cell in start..start + count {
                    let (row, column) = (
                        (cell / columns as usize) as u8,
                        (cell % columns as usize) as u8,
                    );
                    self.bios_vga_put_cell(row, column, character, attribute);
                }
            }
            0x0e => {
                let character = self.al();
                self.bios_vga_teletype(character, None);
            }
            0x0f => {
                let mode = self
                    .peek(BDA_VIDEO_MODE, 1)
                    .map_or(VIDEO_MODE_TEXT_80X25, |b| b[0]);
                self.set_reg16(RAX, u16::from_le_bytes([mode, columns]));
                self.gpr[RBX] &= !0xff00;
            }
            0x11 if self.al() == FONT_INFO_SUBFUNCTION => {
                self.set_reg16(RCX, CHARACTER_HEIGHT as u16);
                self.gpr[RDX] = (self.gpr[RDX] & !0xff) | (rows - 1) as u64;
            }
            0x12 if self.gpr[RBX] as u8 == EGA_INFO_SUBFUNCTION => {
                self.set_reg16(RBX, EGA_INFO_COLOR_256K);
                self.set_reg16(RCX, EGA_INFO_SWITCHES);
            }
            0x1a if self.al() == 0 => {
                self.gpr[RAX] = (self.gpr[RAX] & !0xff) | FUNCTION_SUPPORTED as u64;
                self.set_reg16(RBX, DISPLAY_COMBINATION_VGA_COLOR);
            }
            0x13 => {
                let mode = self.al();
                let attribute = self.gpr[RBX] as u8;
                let start = self.real_address(SEG_ES, self.reg16(RBP));
                let count = self.reg16(RCX) as usize;
                let step = if mode & WRITE_STRING_WITH_ATTRIBUTES != 0 {
                    2
                } else {
                    1
                };
                let cells: Vec<(u8, u8)> = (0..count)
                    .filter_map(|index| {
                        let bytes = self.peek(start + (index * step) as u64, step)?;
                        Some((bytes[0], if step == 2 { bytes[1] } else { attribute }))
                    })
                    .collect();
                let before = self.bios_vga_cursor();
                self.bios_vga_set_cursor(self.dh().min(rows - 1), self.dl().min(columns - 1));
                for (character, attribute) in cells {
                    self.bios_vga_teletype(character, Some(attribute));
                }
                if mode & WRITE_STRING_MOVE_CURSOR == 0 {
                    self.bios_vga_set_cursor(before.0, before.1);
                }
            }
            // Pages, palettes, fonts, VESA: unanswered, which callers read as absent.
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::DevConfig;
    use crate::testkit::{Harness, RAX, RBX, REAL_CODE, Stop};

    /// mov ax,0x0e48; int 0x10; mov ax,0x0e69; int 0x10; then CR and LF the same way
    const TELETYPE_HI_NEWLINE: [u8; 21] = [
        0xb8, 0x48, 0x0e, 0xcd, 0x10, 0xb8, 0x69, 0x0e, 0xcd, 0x10, 0xb8, 0x0d, 0x0e, 0xcd, 0x10,
        0xb8, 0x0a, 0x0e, 0xcd, 0x10, 0xf4,
    ];
    /// mov ah,2; xor bh,bh; mov dx,0x1800; int 0x10; mov ax,0x0e41; int 0x10; mov ax,0x0e0a;
    /// int 0x10: an "A" on the last row, then a line feed
    const LINE_FEED_ON_THE_LAST_ROW: [u8; 20] = [
        0xb4, 0x02, 0x30, 0xff, 0xba, 0x00, 0x18, 0xcd, 0x10, 0xb8, 0x41, 0x0e, 0xcd, 0x10, 0xb8,
        0x0a, 0x0e, 0xcd, 0x10, 0xf4,
    ];
    /// mov ax,0x1a00; int 0x10
    const DISPLAY_COMBINATION: [u8; 6] = [0xb8, 0x00, 0x1a, 0xcd, 0x10, 0xf4];
    /// mov ax,0x1301; mov bx,0x001e; mov cx,2; mov dx,0x0203; push cs; pop es; mov bp,STRING;
    /// int 0x10: two characters at row 2, column 3, attribute 1Eh, moving the cursor
    const WRITE_STRING: [u8; 20] = [
        0xb8, 0x01, 0x13, 0xbb, 0x1e, 0x00, 0xb9, 0x02, 0x00, 0xba, 0x03, 0x02, 0x0e, 0x07, 0xbd,
        0x30, 0x7c, 0xcd, 0x10, 0xf4,
    ];
    const STRING: u64 = 0x7c30;

    fn run(code: &[u8]) -> Harness {
        let mut harness = Harness::real_with_devices(
            code,
            DevConfig {
                vga: true,
                ..Default::default()
            },
        );
        assert_eq!(REAL_CODE, 0x7c00, "WRITE_STRING's offset assumes it");
        harness.write(STRING, b"ok");
        harness.cpu.bios_install(false);
        assert_eq!(harness.run_delivering(100_000), Stop::Halted);
        harness
    }

    fn cell(harness: &Harness, row: u64, column: u64) -> [u8; 2] {
        let at = TEXT_BASE + (row * 80 + column) * 2;
        harness.cpu.peek(at, 2).unwrap().try_into().unwrap()
    }

    fn crtc_cursor(harness: &mut Harness) -> u16 {
        let mut read = |index: u8| {
            harness.cpu.port_write(CRTC_INDEX_PORT, index as u32);
            harness.cpu.port_read(CRTC_DATA_PORT) as u16
        };
        read(CRTC_CURSOR_HIGH) << 8 | read(CRTC_CURSOR_LOW)
    }

    #[test]
    fn teletype_writes_text_memory_and_moves_the_crtc_cursor() {
        let mut harness = run(&TELETYPE_HI_NEWLINE);
        assert_eq!(cell(&harness, 0, 0), [b'H', BLANK_ATTRIBUTE]);
        assert_eq!(cell(&harness, 0, 1), [b'i', BLANK_ATTRIBUTE]);
        assert_eq!(cell(&harness, 0, 2), [b' ', BLANK_ATTRIBUTE]);
        assert_eq!(harness.cpu.peek_u16(BDA_CURSOR), Some(0x0100));
        assert_eq!(crtc_cursor(&mut harness), 80);
        let mut output = [0u8; 16];
        let length = harness
            .console
            .read(&mut output, Some(std::time::Duration::from_millis(10)));
        assert_eq!(length, 0, "the 16550 gets nothing: the VGA shows the text");
    }

    #[test]
    fn a_line_feed_on_the_last_row_scrolls() {
        let harness = run(&LINE_FEED_ON_THE_LAST_ROW);
        assert_eq!(cell(&harness, 23, 0), [b'A', BLANK_ATTRIBUTE]);
        assert_eq!(cell(&harness, 24, 0), [b' ', BLANK_ATTRIBUTE]);
        assert_eq!(harness.cpu.peek_u16(BDA_CURSOR), Some(0x1801));
    }

    /// mov ax,0x12; int 0x10; hlt
    const MODE_12H: [u8; 6] = [0xb8, 0x12, 0x00, 0xcd, 0x10, 0xf4];
    /// mov ax,0x12; int 0x10; mov ax,3; int 0x10; hlt
    const MODE_12H_THEN_MODE_3: [u8; 11] = [
        0xb8, 0x12, 0x00, 0xcd, 0x10, 0xb8, 0x03, 0x00, 0xcd, 0x10, 0xf4,
    ];
    /// mov ax,0x12; int 0x10; then FFh at A000:0, mode 12h again keeping memory (AL bit 7) and
    /// the byte read into BL, then mode 12h clearing it and the byte read into AL
    const MODE_12H_CLEARS_VIDEO_MEMORY: [u8; 36] = [
        0xb8, 0x12, 0x00, 0xcd, 0x10, 0xb8, 0x00, 0xa0, 0x8e, 0xc0, 0x26, 0xc6, 0x06, 0x00, 0x00,
        0xff, 0xb8, 0x92, 0x00, 0xcd, 0x10, 0x26, 0x8a, 0x1e, 0x00, 0x00, 0xb8, 0x12, 0x00, 0xcd,
        0x10, 0x26, 0xa0, 0x00, 0x00, 0xf4,
    ];
    const MISC_READ_PORT: u16 = 0x3cc;
    const ATTRIBUTE_READ_PORT: u16 = 0x3c1;

    fn indexed(harness: &mut Harness, index_port: u16, index: u8) -> u8 {
        harness.cpu.port_write(index_port, index as u32);
        harness.cpu.port_read(index_port + 1) as u8
    }

    fn attribute(harness: &mut Harness, index: u8) -> u8 {
        harness.cpu.port_read(STATUS1_PORT);
        harness
            .cpu
            .port_write(ATTRIBUTE_PORT, (index | ATTRIBUTE_PALETTE_ON) as u32);
        harness.cpu.port_read(ATTRIBUTE_READ_PORT) as u8
    }

    #[test]
    fn mode_12h_programs_the_vga_for_640_by_480_in_16_colours() {
        // The HAL sets mode 12h through `int 10h` and Windows' boot video driver then draws
        // with the registers as the BIOS left them.
        let mut harness = run(&MODE_12H);
        assert_eq!(harness.cpu.peek(BDA_VIDEO_MODE, 1).unwrap(), [0x12]);
        assert_eq!(harness.cpu.port_read(MISC_READ_PORT), 0xe3);
        assert_eq!(indexed(&mut harness, SEQUENCER_INDEX_PORT, 4), 0x06);
        assert_eq!(
            indexed(&mut harness, GRAPHICS_INDEX_PORT, 6),
            0x05,
            "graphics at A0000h"
        );
        assert_eq!(indexed(&mut harness, GRAPHICS_INDEX_PORT, 5), 0x00);
        assert_eq!(
            indexed(&mut harness, CRTC_INDEX_PORT, 0x12),
            0xdf,
            "480 lines"
        );
        assert_eq!(
            attribute(&mut harness, 0x10),
            0x01,
            "attribute graphics mode"
        );
        let geometry = harness.cpu.dev.lock().vga_graphics_geometry();
        assert_eq!(geometry, Some((640, 480)));
    }

    #[test]
    fn mode_3_after_a_graphics_mode_is_text_again() {
        let mut harness = run(&MODE_12H_THEN_MODE_3);
        assert_eq!(harness.cpu.port_read(MISC_READ_PORT), 0x67);
        assert_eq!(
            indexed(&mut harness, GRAPHICS_INDEX_PORT, 6),
            0x0e,
            "text at B8000h"
        );
        assert_eq!(attribute(&mut harness, 0x10), 0x0c);
        assert_eq!(harness.cpu.dev.lock().vga_graphics_geometry(), None);
        assert_eq!(cell(&harness, 0, 0), [b' ', BLANK_ATTRIBUTE]);
    }

    #[test]
    fn a_graphics_mode_set_clears_video_memory_unless_al_bit_7_is_set() {
        let harness = run(&MODE_12H_CLEARS_VIDEO_MEMORY);
        assert_eq!(harness.cpu.gpr[RBX] as u8, 0xff, "kept");
        assert_eq!(harness.cpu.gpr[RAX] as u8, 0x00, "cleared");
    }

    #[test]
    fn the_display_combination_is_a_colour_vga() {
        let harness = run(&DISPLAY_COMBINATION);
        assert_eq!(harness.cpu.gpr[RAX] as u8, FUNCTION_SUPPORTED);
        assert_eq!(harness.cpu.gpr[RBX] as u16, DISPLAY_COMBINATION_VGA_COLOR);
    }

    #[test]
    fn write_string_uses_the_attribute_and_moves_the_cursor() {
        let harness = run(&WRITE_STRING);
        assert_eq!(cell(&harness, 2, 3), [b'o', 0x1e]);
        assert_eq!(cell(&harness, 2, 4), [b'k', 0x1e]);
        assert_eq!(harness.cpu.peek_u16(BDA_CURSOR), Some(0x0205));
    }
}
