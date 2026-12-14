use super::*;
use crate::dev::guestmem::test_mem;

const SCREEN: u64 = 0xb_8000;

#[test]
fn power_on_is_mode_3() {
    let vga = Vga::new(None);
    assert_eq!(vga.text_geometry(), (80, 25));
    assert!(vga.text_mode());
    assert_eq!(vga.memory_window(), (SCREEN, 0x8000));
}

#[test]
fn eight_line_cells_give_fifty_rows() {
    let mut vga = Vga::new(None);
    vga.write(COLOR_CRTC_INDEX_PORT, CRTC_MAX_SCAN_LINE as u8);
    vga.write(COLOR_CRTC_DATA_PORT, 0x47);
    assert_eq!(vga.read(COLOR_CRTC_DATA_PORT, 0), 0x47);
    assert_eq!(vga.text_geometry(), (80, 50));
}

#[test]
fn input_status_1_toggles_and_shows_the_retrace() {
    let mut vga = Vga::new(None);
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
    let mut vga = Vga::new(None);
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
    let mut vga = Vga::new(None);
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
    let mut vga = Vga::new(Some(console));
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
    let mut vga = Vga::new(Some(console));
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
fn a_graphics_mode_shows_nothing() {
    let console = ConsoleHandle::default();
    let mut vga = Vga::new(Some(console));
    vga.write(GRAPHICS_INDEX_PORT, GRAPHICS_MISC as u8);
    vga.write(GRAPHICS_DATA_PORT, 0x05);
    let mut ram = vec![0u8; 0xc_0000];
    assert_eq!(mirrored(&mut vga, &mut ram, 0), "");
}

#[test]
fn cp437_maps_the_drawing_characters() {
    assert_eq!(cp437(0xc9), '╔');
    assert_eq!(cp437(0xdb), '█');
    assert_eq!(cp437(0x01), '☺');
    assert_eq!(cp437(b'a'), 'a');
    assert_eq!(cp437(0xff), ' ');
}
