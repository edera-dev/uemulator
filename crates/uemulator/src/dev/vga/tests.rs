use super::*;
use crate::dev::guestmem::test_mem;

const SCREEN: u64 = 0xb_8000;

#[test]
fn power_on_is_mode_3() {
    let vga = Vga::new(None, None);
    assert_eq!(vga.text_geometry(), (80, 25));
    assert!(vga.text_mode());
    assert_eq!(vga.memory_window(), (SCREEN, 0x8000));
}

#[test]
fn eight_line_cells_give_fifty_rows() {
    let mut vga = Vga::new(None, None);
    vga.write(COLOR_CRTC_INDEX_PORT, CRTC_MAX_SCAN_LINE as u8);
    vga.write(COLOR_CRTC_DATA_PORT, 0x47);
    assert_eq!(vga.read(COLOR_CRTC_DATA_PORT, 0), 0x47);
    assert_eq!(vga.text_geometry(), (80, 50));
}

#[test]
fn input_status_1_toggles_and_shows_the_retrace() {
    let mut vga = Vga::new(None, None);
    let outside_retrace = VERTICAL_RETRACE_NS + 1;
    let first = vga.read(COLOR_STATUS1_PORT, outside_retrace);
    let second = vga.read(COLOR_STATUS1_PORT, outside_retrace);
    assert_eq!(first & STATUS1_VERTICAL_RETRACE, 0);
    assert_ne!(
        first & STATUS1_DISPLAY_DISABLED,
        second & STATUS1_DISPLAY_DISABLED
    );
    let in_retrace = FRAME_NS * 3;
    assert_eq!(
        vga.read(MONO_STATUS1_PORT, in_retrace),
        STATUS1_VERTICAL_RETRACE | STATUS1_DISPLAY_DISABLED
    );
}

#[test]
fn reading_input_status_1_makes_3c0_take_an_index_again() {
    let mut vga = Vga::new(None, None);
    vga.write(ATTRIBUTE_PORT, 0x10);
    vga.read(COLOR_STATUS1_PORT, 0);
    vga.write(ATTRIBUTE_PORT, 0x12);
    vga.write(ATTRIBUTE_PORT, 0x0a);
    assert_eq!(vga.read(ATTRIBUTE_READ_PORT, 0), 0x0a);
    assert_eq!(vga.attribute[0x10], MODE3_ATTRIBUTE[0x10]);
    assert_eq!(vga.attribute[0x12], 0x0a);
}

#[test]
fn the_dac_reads_back_what_was_written_three_components_at_a_time() {
    let mut vga = Vga::new(None, None);
    vga.write(DAC_WRITE_INDEX_PORT, 7);
    for value in [0x3f, 0x20, 0x01, 0x02, 0xff, 0x03] {
        vga.write(DAC_DATA_PORT, value);
    }
    assert_eq!(vga.read(DAC_WRITE_INDEX_PORT, 0), 9);
    vga.write(DAC_READ_INDEX_PORT, 7);
    assert_eq!(vga.read(DAC_READ_INDEX_PORT, 0), DAC_STATE_READING);
    let read: Vec<u8> = (0..6).map(|_| vga.read(DAC_DATA_PORT, 0)).collect();
    assert_eq!(read, [0x3f, 0x20, 0x01, 0x02, 0x3f, 0x03]);
}

fn mirrored(vga: &mut Vga, ram: &mut [u8], now: u64) -> String {
    let console = vga.mirror.console.clone().unwrap();
    let mem = test_mem(ram);
    vga.mirror(now, &mem);
    let mut buffer = vec![0; 1 << 16];
    let length = console.read(&mut buffer, None);
    String::from_utf8(buffer[..length].to_vec()).unwrap()
}

#[test]
fn the_mirror_repaints_changed_rows_in_colour_and_cp437() {
    let console = ConsoleHandle::default();
    let mut vga = Vga::new(Some(console), None);
    let mut ram = vec![0u8; 0xc_0000];
    for cell in 0..80 * 25 {
        ram[SCREEN as usize + cell * 2..][..2].copy_from_slice(&[b' ', 0x07]);
    }
    ram[SCREEN as usize..][..6].copy_from_slice(&[b'O', 0x1f, b'K', 0x1f, 0xcd, 0x1f]);
    let first = mirrored(&mut vga, &mut ram, 0);
    assert!(first.starts_with("\x1b[0m\x1b[2J"));
    assert!(
        first.contains("\x1b[1;1H\x1b[97;44mOK═\x1b[37;40m "),
        "{first:?}"
    );
    assert!(first.contains("\x1b[25;1H"));
    // The cursor starts at 0,0 and is shown.
    assert!(first.ends_with("\x1b[1;1H\x1b[?25h"));

    // Too soon: nothing.
    ram[SCREEN as usize + 80 * 2 * 3] = b'X';
    assert_eq!(mirrored(&mut vga, &mut ram, MIRROR_INTERVAL_NS - 1), "");
    let second = mirrored(&mut vga, &mut ram, MIRROR_INTERVAL_NS);
    assert!(second.starts_with("\x1b[4;1H\x1b[37;40mX"), "{second:?}");
    assert!(!second.contains("\x1b[1;1H\x1b[97"));
}

#[test]
fn the_cursor_follows_the_crtc_and_hides_when_disabled() {
    let console = ConsoleHandle::default();
    let mut vga = Vga::new(Some(console), None);
    let mut ram = vec![0u8; 0xc_0000];
    mirrored(&mut vga, &mut ram, 0);
    let location = 2 * 80 + 5;
    for (index, value) in [
        (CRTC_CURSOR_HIGH, (location >> 8) as u8),
        (CRTC_CURSOR_LOW, location as u8),
    ] {
        vga.write(COLOR_CRTC_INDEX_PORT, index as u8);
        vga.write(COLOR_CRTC_DATA_PORT, value);
    }
    assert_eq!(
        mirrored(&mut vga, &mut ram, MIRROR_INTERVAL_NS),
        "\x1b[3;6H\x1b[?25h"
    );
    vga.write(COLOR_CRTC_INDEX_PORT, CRTC_CURSOR_START as u8);
    vga.write(COLOR_CRTC_DATA_PORT, CURSOR_START_DISABLE);
    assert_eq!(
        mirrored(&mut vga, &mut ram, 2 * MIRROR_INTERVAL_NS),
        "\x1b[?25l"
    );
}

#[test]
fn without_a_screen_a_graphics_mode_is_only_announced_once() {
    let console = ConsoleHandle::default();
    let mut vga = Vga::new(Some(console), None);
    vga.write(GRAPHICS_INDEX_PORT, GRAPHICS_MISC as u8);
    vga.write(GRAPHICS_DATA_PORT, 0x05);
    let mut ram = vec![0u8; 0xc_0000];
    let said = mirrored(&mut vga, &mut ram, 0);
    assert!(said.contains("no screen"), "{said:?}");
    assert_eq!(mirrored(&mut vga, &mut ram, MIRROR_INTERVAL_NS), "");
    // Back in text mode the terminal is drawn in full again.
    vga.write(GRAPHICS_DATA_PORT, 0x0e);
    let text = mirrored(&mut vga, &mut ram, 2 * MIRROR_INTERVAL_NS);
    assert!(text.starts_with("\x1b[0m\x1b[2J"), "{text:?}");
}

#[test]
fn cp437_maps_the_drawing_characters() {
    assert_eq!(cp437(0xc9), '╔');
    assert_eq!(cp437(0xdb), '█');
    assert_eq!(cp437(0x01), '☺');
    assert_eq!(cp437(b'a'), 'a');
    assert_eq!(cp437(0xff), ' ');
}

const WINDOW: u64 = VGA_WINDOW_START;

fn set(vga: &mut Vga, index_port: u16, index: usize, value: u8) {
    vga.write(index_port, index as u8);
    vga.write(index_port + 1, value);
}

/// The registers mode 12h programs that matter here (IBM's mode table): 640x480, 16 colours,
/// planar, the 64 KiB window at A0000h.
fn mode_12h() -> Vga {
    let mut vga = Vga::new(None, None);
    set(&mut vga, SEQUENCER_INDEX_PORT, 0x02, 0x0f);
    set(&mut vga, SEQUENCER_INDEX_PORT, 0x04, 0x06);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x05, 0x00);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x06, 0x05);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x01, 0x4f);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x07, 0x3e);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x09, 0x40);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x12, 0xdf);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x13, 0x28);
    vga
}

fn pixel(frame: &(u32, u32, Vec<u8>), x: u32, y: u32) -> [u8; 3] {
    let at = ((y * frame.0 + x) as usize) * crate::display::BYTES_PER_PIXEL;
    let [blue, green, red, _] = frame.2[at..at + 4] else {
        unreachable!()
    };
    [red, green, blue]
}

const BLACK: [u8; 3] = [0, 0, 0];
/// Colour 14 through mode 12h's attribute palette (3Eh) and the BIOS's DAC.
const YELLOW: [u8; 3] = [0xff, 0xff, 0x55];

#[test]
fn mode_12h_is_640_by_480_and_its_window_is_mmio() {
    let vga = mode_12h();
    assert!(!vga.text_mode());
    assert_eq!(vga.graphics_geometry(), (640, 480, 80));
    assert!(Vga::mmio_decodes(WINDOW));
    assert!(Vga::mmio_decodes(VGA_WINDOW_END - 1));
    assert!(!Vga::mmio_decodes(SCREEN), "text memory stays RAM");
}

#[test]
fn write_mode_2_with_the_bit_mask_sets_one_pixel_and_keeps_its_neighbours() {
    let mut vga = mode_12h();
    // Background colour 1 across the first byte, through the map mask and write mode 0.
    vga.mmio_write(WINDOW, 1, 0xff);
    set(&mut vga, SEQUENCER_INDEX_PORT, 0x02, 0x01);
    vga.mmio_write(WINDOW, 1, 0xff);
    set(&mut vga, SEQUENCER_INDEX_PORT, 0x02, 0x0f);
    // Clear it again, then draw: write mode 2, bit mask on pixel 1, latch first as drivers do.
    vga.mmio_write(WINDOW, 1, 0x00);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x05, 0x02);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x08, 0x40);
    vga.mmio_read(WINDOW, 1);
    vga.mmio_write(WINDOW, 1, 14);
    let frame = vga.render_graphics();
    assert_eq!((frame.0, frame.1), (640, 480));
    assert_eq!(pixel(&frame, 0, 0), BLACK);
    assert_eq!(pixel(&frame, 1, 0), YELLOW);
    assert_eq!(pixel(&frame, 2, 0), BLACK);
}

#[test]
fn write_mode_0_takes_set_reset_for_the_enabled_planes_and_the_byte_for_the_rest() {
    let mut vga = mode_12h();
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x00, 0x0c);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x01, 0x0c);
    vga.mmio_write(WINDOW + 1, 1, 0x80);
    // Planes 2 and 3 from set/reset (all ones), 0 and 1 from the byte: pixel 8 is colour 15,
    // pixels 9-15 are 12.
    let frame = vga.render_graphics();
    assert_eq!(pixel(&frame, 8, 0), [0xff, 0xff, 0xff]);
    assert_eq!(pixel(&frame, 9, 0), [0xff, 0x55, 0x55]);
}

#[test]
fn read_mode_1_compares_every_pixel_with_the_colour() {
    let mut vga = mode_12h();
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x05, 0x02);
    vga.mmio_write(WINDOW, 1, 14);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x08, 0x0f);
    vga.mmio_read(WINDOW, 1);
    vga.mmio_write(WINDOW, 1, 3);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x05, 0x08);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x02, 14);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x07, 0x0f);
    assert_eq!(vga.mmio_read(WINDOW, 1), 0xf0);
    // Ignoring plane 3, colours 14 and 6 compare equal, and 3 still differs.
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x02, 6);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x07, 0x07);
    assert_eq!(vga.mmio_read(WINDOW, 1), 0xf0);
}

#[test]
fn write_mode_1_copies_the_latches() {
    let mut vga = mode_12h();
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x05, 0x02);
    vga.mmio_write(WINDOW, 1, 14);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x05, 0x01);
    vga.mmio_read(WINDOW, 1);
    vga.mmio_write(WINDOW + 80, 1, 0);
    let frame = vga.render_graphics();
    assert_eq!(
        pixel(&frame, 7, 1),
        YELLOW,
        "the next line holds the same byte"
    );
}

#[test]
fn mode_13h_is_a_byte_per_pixel_through_the_dac() {
    let mut vga = Vga::new(None, None);
    set(&mut vga, SEQUENCER_INDEX_PORT, 0x04, 0x0e);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x05, 0x40);
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x06, 0x05);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x01, 0x4f);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x07, 0x1f);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x09, 0x41);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x12, 0x8f);
    set(&mut vga, COLOR_CRTC_INDEX_PORT, 0x13, 0x28);
    assert_eq!(vga.graphics_geometry(), (320, 200, 80));
    vga.write(DAC_WRITE_INDEX_PORT, 0x80);
    for component in [0x3f, 0x00, 0x20] {
        vga.write(DAC_DATA_PORT, component);
    }
    vga.mmio_write(WINDOW + 320 + 5, 1, 0x80);
    assert_eq!(vga.mmio_read(WINDOW + 320 + 5, 1), 0x80);
    let frame = vga.render_graphics();
    assert_eq!(pixel(&frame, 5, 1), [0xff, 0x00, 0x82]);
    assert_eq!(pixel(&frame, 4, 1), BLACK);
}

#[test]
fn a_graphics_mode_is_drawn_on_the_display_and_announced_on_the_terminal() {
    let display = DisplayHandle::with_size(1280, 800);
    let mut vga = mode_12h();
    vga.mirror.console = Some(ConsoleHandle::default());
    vga.display = Some(display.clone());
    set(&mut vga, GRAPHICS_INDEX_PORT, 0x05, 0x02);
    vga.mmio_write(WINDOW, 1, 14);
    let mut ram = vec![0u8; 0x10_0000];
    let said = mirrored(&mut vga, &mut ram, 0);
    assert_eq!(display.size(), (640, 480));
    let frame = display.frame();
    assert_eq!(&frame.pixels[..4], &[0x55, 0xff, 0xff, 0]);
    assert!(said.contains("640x480"), "{said:?}");
}

#[test]
fn the_cpu_reaches_video_memory_at_a0000_and_not_the_ram_behind_it() {
    use crate::testkit::{Harness, RAX, Stop};
    // mov dx,3ceh; mov al,6; out dx,al; inc dx; mov al,5; out dx,al (graphics, A0000h 64 KiB);
    // mov ax,0a000h; mov es,ax; mov byte [es:0],5ah; mov al,[es:0]; hlt
    let code = [
        0xba, 0xce, 0x03, 0xb0, 0x06, 0xee, 0x42, 0xb0, 0x05, 0xee, 0xb8, 0x00, 0xa0, 0x8e, 0xc0,
        0x26, 0xc6, 0x06, 0x00, 0x00, 0x5a, 0x26, 0xa0, 0x00, 0x00, 0xf4,
    ];
    let mut harness = Harness::real_with_devices(
        &code,
        crate::dev::DevConfig {
            vga: true,
            ..Default::default()
        },
    );
    assert_eq!(harness.run(100), Stop::Halted);
    assert_eq!(harness.cpu.gpr[RAX] as u8, 0x5a);
    assert_eq!(
        harness.read(WINDOW, 1),
        [0],
        "the RAM behind the window is untouched"
    );
}

#[test]
fn a_word_out_sets_the_index_and_the_data_register_after_it() {
    use crate::testkit::{Harness, RAX, RBX, Stop};
    // Windows' boot video driver programs the graphics controller and the sequencer with
    // `out dx, ax`: AL is the index, AH the register's value at the next port, as on the ISA bus.
    // mov dx,3ceh; mov ax,2a08h; out dx,ax (bit mask 2Ah); mov al,4; out dx,al; inc dx;
    // mov al,3; out dx,al; dec dx; mov al,8; out dx,al; in ax,dx; mov bx,ax;
    // mov dx,3c4h; mov ax,0702h; out dx,ax (map mask 7); inc dx; in al,dx; hlt
    let code = [
        0xba, 0xce, 0x03, 0xb8, 0x08, 0x2a, 0xef, 0xb0, 0x04, 0xee, 0x42, 0xb0, 0x03, 0xee, 0x4a,
        0xb0, 0x08, 0xee, 0xed, 0x89, 0xc3, 0xba, 0xc4, 0x03, 0xb8, 0x02, 0x07, 0xef, 0x42, 0xec,
        0xf4,
    ];
    let mut harness = Harness::real_with_devices(
        &code,
        crate::dev::DevConfig {
            vga: true,
            ..Default::default()
        },
    );
    assert_eq!(harness.run(100), Stop::Halted);
    assert_eq!(
        harness.cpu.gpr[RBX] as u16, 0x2a08,
        "a word in reads the index and the bit mask behind it"
    );
    assert_eq!(harness.cpu.gpr[RAX] as u8, 0x07, "the map mask");
}
