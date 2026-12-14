//! The EDID the device hands Linux for its one monitor (`VIRTIO_GPU_F_EDID`, `GET_EDID`).
//!
//! Why the device has one at all: without an EDID, Linux's `virtio_gpu` lists every DMT mode up
//! to 8192x8192 (`drm_add_modes_noedid(connector, XRES_MAX, YRES_MAX)` in `virtgpu_display.c`)
//! beside the preferred one from `GET_DISPLAY_INFO`. A KMS client that takes the largest mode
//! (glmark2-es2-drm took 4096x2160) then asks for a scanout the device refuses (past
//! `MAX_WIDTH` x `MAX_HEIGHT`), and with virgl for colour buffers past the renderer's texture
//! limit, which Mesa refuses to allocate. With an EDID Linux lists only what the EDID describes,
//! plus the preferred mode: here every mode no larger than the screen's current size, so the
//! largest mode is the preferred one. The EDID follows a size the frontend requests: the driver
//! fetches it again on the display event.
//!
//! One 128-byte EDID 1.4 base block, no extensions. The timings are made up but consistent
//! (CVT reduced-blanking-like blanking, 60 Hz): the device has no CRTC and ignores them.

use crate::display::{MAX_HEIGHT, MAX_WIDTH};

pub(super) const EDID_BYTES: usize = 128;

const HEADER: [u8; 8] = [0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00];
/// "UEM" in the EDID's three five-bit letters ('A' is 1), big-endian.
const MANUFACTURER: [u8; 2] = [0x54, 0xad];
const MANUFACTURE_YEAR: u8 = (2024 - 1990) as u8;
const VERSION: [u8; 2] = [1, 4];
/// Digital input, colour depth and interface undefined.
const VIDEO_INPUT_DIGITAL: u8 = 0x80;
/// Display gamma 2.2, stored as (gamma - 1) * 100.
const GAMMA: u8 = 120;
/// sRGB default colour space, preferred timing is the native mode. Not continuous frequency:
/// Linux would then add every mode the range limits allow (`drm_add_edid_modes`).
const FEATURES: u8 = 0x06;
/// The chromaticity of sRGB, packed as EDID 1.4 section 3.7 lays it out.
const SRGB_CHROMATICITY: [u8; 10] = [0xee, 0x91, 0xa3, 0x54, 0x4c, 0x99, 0x26, 0x0f, 0x50, 0x54];
/// Established timings (bytes 35 to 37) and the size each bit stands for.
const ESTABLISHED: [(usize, u8, u32, u32); 3] = [
    (0, 0x20, 640, 480),
    (0, 0x01, 800, 600),
    (1, 0x08, 1024, 768),
];
/// Standard timings worth offering below the preferred mode, with their aspect code (bits 7-6
/// of the second byte: 0 16:10, 1 4:3, 2 5:4, 3 16:9). Widths stop at 2288, the most the
/// encoding holds.
const STANDARD: [(u32, u32, u8); 8] = [
    (1280, 720, 3),
    (1280, 800, 0),
    (1280, 1024, 2),
    (1440, 900, 0),
    (1600, 900, 3),
    (1680, 1050, 0),
    (1920, 1080, 3),
    (1920, 1200, 0),
];
const STANDARD_SLOTS: usize = 8;
const STANDARD_UNUSED: [u8; 2] = [0x01, 0x01];
const REFRESH_HZ: u32 = 60;
/// Blanking of the made-up timings: CVT reduced blanking's horizontal numbers and a vertical
/// blank long enough for any of these sizes.
const H_BLANK: u32 = 160;
const H_FRONT_PORCH: u32 = 48;
const H_SYNC: u32 = 32;
const V_BLANK: u32 = 40;
const V_FRONT_PORCH: u32 = 3;
const V_SYNC: u32 = 6;
/// Physical size from 96 dots per inch, so desktops pick a scale of 1.
const MILLIMETRES_PER_INCH_TENTHS: u32 = 254;
const DOTS_PER_INCH: u32 = 96;
/// Digital separate sync, both polarities positive.
const DTD_SYNC_FLAGS: u8 = 0x1e;
const DESCRIPTOR_BYTES: usize = 18;
const DESCRIPTORS_START: usize = 54;
const TAG_PRODUCT_NAME: u8 = 0xfc;
const TAG_DUMMY: u8 = 0x10;
const PRODUCT_NAME: &[u8] = b"uemulator";

/// The EDID of a monitor whose preferred (and largest) mode is `width` x `height`, clamped to
/// what the device can scan out.
pub(super) fn edid(width: u32, height: u32) -> [u8; EDID_BYTES] {
    let (width, height) = (width.min(MAX_WIDTH), height.min(MAX_HEIGHT));
    let mut out = [0u8; EDID_BYTES];
    out[..8].copy_from_slice(&HEADER);
    out[8..10].copy_from_slice(&MANUFACTURER);
    out[17] = MANUFACTURE_YEAR;
    out[18..20].copy_from_slice(&VERSION);
    out[20] = VIDEO_INPUT_DIGITAL;
    let millimetres = |pixels: u32| pixels * MILLIMETRES_PER_INCH_TENTHS / (DOTS_PER_INCH * 10);
    // Bytes 21 and 22 are centimetres.
    out[21] = (millimetres(width) / 10).min(255) as u8;
    out[22] = (millimetres(height) / 10).min(255) as u8;
    out[23] = GAMMA;
    out[24] = FEATURES;
    out[25..35].copy_from_slice(&SRGB_CHROMATICITY);
    let fits = |w: u32, h: u32| w <= width && h <= height;
    for (byte, bit, w, h) in ESTABLISHED {
        if fits(w, h) {
            out[35 + byte] |= bit;
        }
    }
    let mut standard = STANDARD
        .iter()
        .filter(|(w, h, _)| fits(*w, *h) && (*w, *h) != (width, height));
    for slot in 0..STANDARD_SLOTS {
        let at = 38 + slot * 2;
        out[at..at + 2].copy_from_slice(&match standard.next() {
            Some(&(w, _, aspect)) => [(w / 8 - 31) as u8, aspect << 6 | (REFRESH_HZ - 60) as u8],
            None => STANDARD_UNUSED,
        });
    }
    out[DESCRIPTORS_START..DESCRIPTORS_START + DESCRIPTOR_BYTES].copy_from_slice(&detailed_timing(
        width,
        height,
        millimetres(width),
        millimetres(height),
    ));
    let name_at = DESCRIPTORS_START + DESCRIPTOR_BYTES;
    out[name_at..name_at + DESCRIPTOR_BYTES].copy_from_slice(&text_descriptor(PRODUCT_NAME));
    for index in 2..4 {
        let at = DESCRIPTORS_START + index * DESCRIPTOR_BYTES;
        out[at + 3] = TAG_DUMMY;
    }
    let sum = out[..EDID_BYTES - 1]
        .iter()
        .fold(0u8, |sum, byte| sum.wrapping_add(*byte));
    out[EDID_BYTES - 1] = 0u8.wrapping_sub(sum);
    out
}

/// A detailed timing descriptor (EDID 1.4 section 3.10.2) for `width` x `height` at 60 Hz.
fn detailed_timing(width: u32, height: u32, width_mm: u32, height_mm: u32) -> [u8; 18] {
    const TEN_KILOHERTZ: u64 = 10_000;
    let clock =
        (width + H_BLANK) as u64 * (height + V_BLANK) as u64 * REFRESH_HZ as u64 / TEN_KILOHERTZ;
    let low = |value: u32| (value & 0xff) as u8;
    let high = |value: u32| ((value >> 8) & 0xf) as u8;
    let mut out = [0u8; 18];
    out[0..2].copy_from_slice(&(clock as u16).to_le_bytes());
    out[2] = low(width);
    out[3] = low(H_BLANK);
    out[4] = high(width) << 4 | high(H_BLANK);
    out[5] = low(height);
    out[6] = low(V_BLANK);
    out[7] = high(height) << 4 | high(V_BLANK);
    out[8] = low(H_FRONT_PORCH);
    out[9] = low(H_SYNC);
    out[10] = ((V_FRONT_PORCH & 0xf) << 4 | (V_SYNC & 0xf)) as u8;
    // The porches and syncs all fit their low bits, so byte 11's high bits stay 0.
    out[12] = low(width_mm);
    out[13] = low(height_mm);
    out[14] = high(width_mm) << 4 | high(height_mm);
    out[17] = DTD_SYNC_FLAGS;
    out
}

/// A display descriptor holding up to 13 bytes of text, ended by a line feed and padded with
/// spaces.
fn text_descriptor(text: &[u8]) -> [u8; 18] {
    const TEXT_START: usize = 5;
    let mut out = [b' '; 18];
    out[..TEXT_START].copy_from_slice(&[0, 0, 0, TAG_PRODUCT_NAME, 0]);
    out[TEXT_START..TEXT_START + text.len()].copy_from_slice(text);
    out[TEXT_START + text.len()] = b'\n';
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_sizes(edid: &[u8]) -> Vec<(u32, u32)> {
        edid[38..54]
            .chunks(2)
            .filter(|pair| *pair != STANDARD_UNUSED)
            .map(|pair| {
                let width = (pair[0] as u32 + 31) * 8;
                let height = match pair[1] >> 6 {
                    0 => width * 10 / 16,
                    1 => width * 3 / 4,
                    2 => width * 4 / 5,
                    _ => width * 9 / 16,
                };
                (width, height)
            })
            .collect()
    }

    #[test]
    fn the_block_is_well_formed_and_sums_to_zero() {
        let edid = edid(1280, 800);
        assert_eq!(edid[..8], HEADER);
        assert_eq!(edid[18..20], [1, 4]);
        assert_eq!(
            edid.iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte)),
            0
        );
        assert_eq!(edid[126], 0, "no extensions");
    }

    #[test]
    fn the_preferred_timing_is_the_screen_size() {
        for (width, height) in [(1280, 800), (1024, 768), (2560, 1600), (333, 222)] {
            let dtd = &edid(width, height)[54..72];
            assert_eq!(dtd[2] as u32 | (dtd[4] as u32 >> 4) << 8, width);
            assert_eq!(dtd[5] as u32 | (dtd[7] as u32 >> 4) << 8, height);
            assert_ne!(u16::from_le_bytes([dtd[0], dtd[1]]), 0, "a pixel clock");
        }
    }

    #[test]
    fn no_mode_is_larger_than_the_screen_or_the_device_allows() {
        let edid = edid(1440, 900);
        assert_eq!(standard_sizes(&edid), [(1280, 720), (1280, 800)]);
        assert_eq!(edid[35..38], [0x21, 0x08, 0]);
        let huge = super::edid(8192, 8192);
        let dtd = &huge[54..72];
        assert_eq!(dtd[2] as u32 | (dtd[4] as u32 >> 4) << 8, MAX_WIDTH);
        assert!(
            standard_sizes(&huge)
                .iter()
                .all(|(w, h)| *w <= MAX_WIDTH && *h <= MAX_HEIGHT)
        );
        assert!(standard_sizes(&super::edid(640, 480)).is_empty());
        assert_eq!(super::edid(640, 480)[35..38], [0x20, 0, 0]);
    }
}
