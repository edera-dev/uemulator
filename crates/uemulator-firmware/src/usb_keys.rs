//! A USB boot keyboard's reports (HID 1.11 appendix B.1) as key presses and releases, in the
//! Linux key codes `keymap.rs` types from, so the USB keyboard and the virtio one share the
//! layout, modifiers and repeat. Hardware-independent; the controller driver is `ehci.rs`.

use alloc::vec::Vec;

/// A boot report: the modifier bits, a reserved byte, then up to six pressed usages.
pub const REPORT_BYTES: usize = 8;
const MODIFIER_BYTE: usize = 0;
const FIRST_KEY_BYTE: usize = 2;
/// A key array full of this means more keys are down than the report can say (phantom state):
/// the report says nothing about which, so it is ignored, as HID 1.11 appendix C asks.
const ERROR_ROLL_OVER: u8 = 0x01;
const MODIFIER_COUNT: u8 = 8;

/// The Linux key code (`KEY_*`) of a keyboard-page usage, as Linux's `hid-input` maps it (the
/// library's `linux_key_for_usb_usage` is the same table). None for usages a PC keyboard lacks.
pub fn linux_key(usage: u16) -> Option<u16> {
    /// Usages 0x04 ('a') to 0x67 (keypad '='), in order.
    const MAIN_BLOCK: [u16; 100] = [
        30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17,
        45, 21, 44, // a..z
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, // 1..9, 0
        28, 1, 14, 15, 57, 12, 13, 26, 27, 43, 43, 39, 40, 41, 51, 52, 53,
        58, // enter..capslock
        59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 87, 88, // F1..F12
        99, 70, 119, 110, 102, 104, 111, 107, 109, 106, 105, 108, 103, // sysrq..up
        69, 98, 55, 74, 78, 96, 79, 80, 81, 75, 76, 77, 71, 72, 73, 82,
        83, // numlock..keypad .
        86, 127, 116, 117, // 102nd, compose, power, keypad =
    ];
    const FIRST_MAIN_USAGE: u16 = 0x04;
    const LAST_MAIN_USAGE: u16 = 0x67;
    /// Left ctrl, shift, alt, meta, then the right ones (usages 0xe0 to 0xe7).
    const MODIFIERS: [u16; 8] = [29, 42, 56, 125, 97, 54, 100, 126];
    const FIRST_MODIFIER_USAGE: u16 = 0xe0;
    const LAST_MODIFIER_USAGE: u16 = 0xe7;
    match usage {
        FIRST_MAIN_USAGE..=LAST_MAIN_USAGE => Some(MAIN_BLOCK[(usage - FIRST_MAIN_USAGE) as usize]),
        FIRST_MODIFIER_USAGE..=LAST_MODIFIER_USAGE => {
            Some(MODIFIERS[(usage - FIRST_MODIFIER_USAGE) as usize])
        }
        _ => None,
    }
}

/// The usages a report holds down: the keys in its array and a usage per modifier bit.
fn held(report: &[u8; REPORT_BYTES]) -> Vec<u16> {
    const FIRST_MODIFIER_USAGE: u16 = 0xe0;
    let mut usages: Vec<u16> = (0..MODIFIER_COUNT)
        .filter(|bit| report[MODIFIER_BYTE] & (1 << bit) != 0)
        .map(|bit| FIRST_MODIFIER_USAGE + bit as u16)
        .collect();
    usages.extend(
        report[FIRST_KEY_BYTE..]
            .iter()
            .filter(|usage| **usage > ERROR_ROLL_OVER)
            .map(|usage| *usage as u16),
    );
    usages
}

/// Turns each report into the changes since the one before it.
#[derive(Default)]
pub struct BootReports {
    last: [u8; REPORT_BYTES],
}

impl BootReports {
    /// `(Linux key code, pressed)` for every key the report releases, then every one it presses,
    /// so a modifier let go and a key struck in the same report type the unmodified key.
    pub fn changes(&mut self, report: &[u8; REPORT_BYTES]) -> Vec<(u16, bool)> {
        if report[FIRST_KEY_BYTE..]
            .iter()
            .all(|usage| *usage == ERROR_ROLL_OVER)
        {
            return Vec::new();
        }
        let before = held(&self.last);
        let now = held(report);
        self.last = *report;
        let released = before.iter().filter(|usage| !now.contains(usage));
        let pressed = now.iter().filter(|usage| !before.contains(usage));
        released
            .filter_map(|usage| Some((linux_key(*usage)?, false)))
            .chain(pressed.filter_map(|usage| Some((linux_key(*usage)?, true))))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY_A: u16 = 30;
    const KEY_ENTER: u16 = 28;
    const KEY_LEFTSHIFT: u16 = 42;
    const USAGE_A: u8 = 0x04;
    const USAGE_ENTER: u8 = 0x28;
    const LEFT_SHIFT_BIT: u8 = 1 << 1;

    fn report(modifiers: u8, keys: &[u8]) -> [u8; REPORT_BYTES] {
        let mut report = [0; REPORT_BYTES];
        report[0] = modifiers;
        report[2..2 + keys.len()].copy_from_slice(keys);
        report
    }

    #[test]
    fn a_key_struck_and_let_go_is_a_press_then_a_release() {
        let mut reports = BootReports::default();
        assert_eq!(reports.changes(&report(0, &[USAGE_A])), [(KEY_A, true)]);
        assert_eq!(reports.changes(&report(0, &[USAGE_A])), []);
        assert_eq!(reports.changes(&report(0, &[])), [(KEY_A, false)]);
    }

    #[test]
    fn modifiers_come_from_their_bits_and_releases_come_first() {
        let mut reports = BootReports::default();
        assert_eq!(
            reports.changes(&report(LEFT_SHIFT_BIT, &[USAGE_A])),
            [(KEY_LEFTSHIFT, true), (KEY_A, true)]
        );
        assert_eq!(
            reports.changes(&report(0, &[USAGE_ENTER])),
            [(KEY_LEFTSHIFT, false), (KEY_A, false), (KEY_ENTER, true)]
        );
    }

    #[test]
    fn a_roll_over_report_changes_nothing() {
        let mut reports = BootReports::default();
        reports.changes(&report(0, &[USAGE_A]));
        assert_eq!(reports.changes(&report(0, &[ERROR_ROLL_OVER; 6])), []);
        assert_eq!(reports.changes(&report(0, &[])), [(KEY_A, false)]);
    }

    #[test]
    fn the_table_matches_linux_for_the_ends_of_each_block() {
        assert_eq!(linux_key(0x04), Some(KEY_A));
        assert_eq!(linux_key(0x67), Some(117));
        assert_eq!(linux_key(0xe7), Some(126));
        assert_eq!(linux_key(0x00), None);
    }
}
