//! Keystrokes from the machine's firmware (`EFI_SIMPLE_TEXT_INPUT_PROTOCOL`: a character or a
//! scan code) to the Linux key codes the guest's virtio keyboard reports
//! (`include/uapi/linux/input-event-codes.h`). The firmware hands over characters, not key
//! presses, so each one becomes a press and release of the key that types it on a US keyboard,
//! with Shift or Ctrl held around it when the character needs them. The x86 firmware's
//! `crates/uemulator-firmware/src/keymap.rs` maps the other way.

use alloc::vec::Vec;

const KEY_ESC: u16 = 1;
const KEY_1: u16 = 2;
const KEY_0: u16 = 11;
const KEY_MINUS: u16 = 12;
const KEY_EQUAL: u16 = 13;
const KEY_BACKSPACE: u16 = 14;
const KEY_TAB: u16 = 15;
const KEY_LEFTBRACE: u16 = 26;
const KEY_RIGHTBRACE: u16 = 27;
const KEY_ENTER: u16 = 28;
const KEY_LEFTCTRL: u16 = 29;
const KEY_SEMICOLON: u16 = 39;
const KEY_APOSTROPHE: u16 = 40;
const KEY_GRAVE: u16 = 41;
const KEY_LEFTSHIFT: u16 = 42;
const KEY_BACKSLASH: u16 = 43;
const KEY_COMMA: u16 = 51;
const KEY_DOT: u16 = 52;
const KEY_SLASH: u16 = 53;
const KEY_SPACE: u16 = 57;
const KEY_F1: u16 = 59;
const KEY_F11: u16 = 87;
const KEY_F12: u16 = 88;
const KEY_HOME: u16 = 102;
const KEY_UP: u16 = 103;
const KEY_PAGEUP: u16 = 104;
const KEY_LEFT: u16 = 105;
const KEY_RIGHT: u16 = 106;
const KEY_END: u16 = 107;
const KEY_DOWN: u16 = 108;
const KEY_PAGEDOWN: u16 = 109;
const KEY_INSERT: u16 = 110;
const KEY_DELETE: u16 = 111;

/// UEFI scan codes (UEFI spec, "EFI Scan Codes for EFI_SIMPLE_TEXT_INPUT_PROTOCOL"). F1 to F10
/// are consecutive from 0x0B; F11 and F12 do not follow F10 in the Linux numbering.
const SCAN_UP: u16 = 0x01;
const SCAN_DOWN: u16 = 0x02;
const SCAN_RIGHT: u16 = 0x03;
const SCAN_LEFT: u16 = 0x04;
const SCAN_HOME: u16 = 0x05;
const SCAN_END: u16 = 0x06;
const SCAN_INSERT: u16 = 0x07;
const SCAN_DELETE: u16 = 0x08;
const SCAN_PAGE_UP: u16 = 0x09;
const SCAN_PAGE_DOWN: u16 = 0x0a;
const SCAN_F1: u16 = 0x0b;
const SCAN_F10: u16 = 0x14;
const SCAN_F11: u16 = 0x15;
const SCAN_F12: u16 = 0x16;
const SCAN_ESCAPE: u16 = 0x17;

const SCANS: [(u16, u16); 13] = [
    (SCAN_UP, KEY_UP),
    (SCAN_DOWN, KEY_DOWN),
    (SCAN_RIGHT, KEY_RIGHT),
    (SCAN_LEFT, KEY_LEFT),
    (SCAN_HOME, KEY_HOME),
    (SCAN_END, KEY_END),
    (SCAN_INSERT, KEY_INSERT),
    (SCAN_DELETE, KEY_DELETE),
    (SCAN_PAGE_UP, KEY_PAGEUP),
    (SCAN_PAGE_DOWN, KEY_PAGEDOWN),
    (SCAN_F11, KEY_F11),
    (SCAN_F12, KEY_F12),
    (SCAN_ESCAPE, KEY_ESC),
];

/// (key, unshifted, shifted)
const SYMBOLS: [(u16, char, char); 12] = [
    (KEY_MINUS, '-', '_'),
    (KEY_EQUAL, '=', '+'),
    (KEY_LEFTBRACE, '[', '{'),
    (KEY_RIGHTBRACE, ']', '}'),
    (KEY_SEMICOLON, ';', ':'),
    (KEY_APOSTROPHE, '\'', '"'),
    (KEY_GRAVE, '`', '~'),
    (KEY_BACKSLASH, '\\', '|'),
    (KEY_COMMA, ',', '<'),
    (KEY_DOT, '.', '>'),
    (KEY_SLASH, '/', '?'),
    (KEY_SPACE, ' ', ' '),
];
/// Shifted digits 1 to 0.
const SHIFTED_DIGITS: [char; 10] = ['!', '@', '#', '$', '%', '^', '&', '*', '(', ')'];
/// The three letter rows: the key code of the first letter, then the row.
const LETTER_ROWS: [(u16, &str); 3] = [(16, "qwertyuiop"), (30, "asdfghjkl"), (44, "zxcvbnm")];

const CARRIAGE_RETURN: char = '\r';
const LINE_FEED: char = '\n';
const BACKSPACE: char = '\x08';
const TAB: char = '\t';
const ESCAPE: char = '\x1b';
/// Ctrl with a letter arrives as the control character (Ctrl-A is 1, Ctrl-Z is 26).
const FIRST_CONTROL_LETTER: u32 = 1;
const LAST_CONTROL_LETTER: u32 = 26;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Modifier {
    None,
    Shift,
    Control,
}

/// A key and what must be held with it.
fn key_for_character(character: char) -> Option<(u16, Modifier)> {
    match character {
        CARRIAGE_RETURN | LINE_FEED => return Some((KEY_ENTER, Modifier::None)),
        BACKSPACE => return Some((KEY_BACKSPACE, Modifier::None)),
        TAB => return Some((KEY_TAB, Modifier::None)),
        ESCAPE => return Some((KEY_ESC, Modifier::None)),
        '0' => return Some((KEY_0, Modifier::None)),
        '1'..='9' => return Some((KEY_1 + (character as u16 - '1' as u16), Modifier::None)),
        _ => {}
    }
    if (FIRST_CONTROL_LETTER..=LAST_CONTROL_LETTER).contains(&(character as u32)) {
        let letter = char::from(b'a' + (character as u32 - FIRST_CONTROL_LETTER) as u8);
        return key_for_letter(letter).map(|key| (key, Modifier::Control));
    }
    if let Some(index) = SHIFTED_DIGITS
        .iter()
        .position(|&shifted| shifted == character)
    {
        // `SHIFTED_DIGITS` runs 1..9 then 0, as the keys do.
        return Some((KEY_1 + index as u16, Modifier::Shift));
    }
    if let Some(&(key, unshifted, shifted)) = SYMBOLS
        .iter()
        .find(|(_, unshifted, shifted)| *unshifted == character || *shifted == character)
    {
        let modifier = if character == unshifted || unshifted == shifted {
            Modifier::None
        } else {
            Modifier::Shift
        };
        return Some((key, modifier));
    }
    if character.is_ascii_lowercase() {
        return key_for_letter(character).map(|key| (key, Modifier::None));
    }
    if character.is_ascii_uppercase() {
        return key_for_letter(character.to_ascii_lowercase()).map(|key| (key, Modifier::Shift));
    }
    None
}

fn key_for_letter(letter: char) -> Option<u16> {
    LETTER_ROWS
        .iter()
        .find_map(|(first, row)| row.find(letter).map(|index| first + index as u16))
}

fn key_for_scan(scan: u16) -> Option<u16> {
    if (SCAN_F1..=SCAN_F10).contains(&scan) {
        return Some(KEY_F1 + (scan - SCAN_F1));
    }
    SCANS
        .iter()
        .find(|(code, _)| *code == scan)
        .map(|(_, key)| *key)
}

/// The (key, pressed) events that type one firmware keystroke: `character` when it is not NUL,
/// else `scan`. Nothing for what a US keyboard cannot type.
pub fn events(scan: u16, character: char) -> Vec<(u16, bool)> {
    let (key, modifier) = if character != '\0' {
        match key_for_character(character) {
            Some(found) => found,
            None => return Vec::new(),
        }
    } else {
        match key_for_scan(scan) {
            Some(key) => (key, Modifier::None),
            None => return Vec::new(),
        }
    };
    let held = match modifier {
        Modifier::None => None,
        Modifier::Shift => Some(KEY_LEFTSHIFT),
        Modifier::Control => Some(KEY_LEFTCTRL),
    };
    let mut events = Vec::new();
    if let Some(held) = held {
        events.push((held, true));
    }
    events.push((key, true));
    events.push((key, false));
    if let Some(held) = held {
        events.push((held, false));
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    const NO_SCAN: u16 = 0;

    fn typed(character: char) -> Vec<(u16, bool)> {
        events(NO_SCAN, character)
    }

    fn tap(key: u16) -> Vec<(u16, bool)> {
        vec![(key, true), (key, false)]
    }

    fn held(modifier: u16, key: u16) -> Vec<(u16, bool)> {
        vec![
            (modifier, true),
            (key, true),
            (key, false),
            (modifier, false),
        ]
    }

    #[test]
    fn letters_are_their_keys_and_capitals_hold_shift() {
        assert_eq!(typed('q'), tap(16));
        assert_eq!(typed('a'), tap(30));
        assert_eq!(typed('m'), tap(50));
        assert_eq!(typed('Z'), held(KEY_LEFTSHIFT, 44));
    }

    #[test]
    fn digits_and_their_shifted_symbols_share_keys() {
        assert_eq!(typed('1'), tap(KEY_1));
        assert_eq!(typed('9'), tap(10));
        assert_eq!(typed('0'), tap(KEY_0));
        assert_eq!(typed('!'), held(KEY_LEFTSHIFT, KEY_1));
        assert_eq!(typed(')'), held(KEY_LEFTSHIFT, KEY_0));
    }

    #[test]
    fn punctuation_holds_shift_only_for_the_upper_symbol() {
        assert_eq!(typed('-'), tap(KEY_MINUS));
        assert_eq!(typed('_'), held(KEY_LEFTSHIFT, KEY_MINUS));
        assert_eq!(typed('/'), tap(KEY_SLASH));
        assert_eq!(typed('?'), held(KEY_LEFTSHIFT, KEY_SLASH));
        assert_eq!(typed(' '), tap(KEY_SPACE));
    }

    #[test]
    fn control_characters_are_their_keys() {
        assert_eq!(typed('\r'), tap(KEY_ENTER));
        assert_eq!(typed('\n'), tap(KEY_ENTER));
        assert_eq!(typed('\x08'), tap(KEY_BACKSPACE));
        assert_eq!(typed('\t'), tap(KEY_TAB));
        assert_eq!(typed('\x1b'), tap(KEY_ESC));
    }

    #[test]
    fn control_letters_hold_ctrl() {
        assert_eq!(typed('\x03'), held(KEY_LEFTCTRL, 46));
        assert_eq!(typed('\x01'), held(KEY_LEFTCTRL, 30));
        assert_eq!(typed('\x1a'), held(KEY_LEFTCTRL, 44));
    }

    #[test]
    fn scan_codes_are_the_navigation_and_function_keys() {
        assert_eq!(events(SCAN_UP, '\0'), tap(KEY_UP));
        assert_eq!(events(SCAN_PAGE_DOWN, '\0'), tap(KEY_PAGEDOWN));
        assert_eq!(events(SCAN_F1, '\0'), tap(KEY_F1));
        assert_eq!(events(SCAN_F10, '\0'), tap(68));
        assert_eq!(events(SCAN_F11, '\0'), tap(KEY_F11));
        assert_eq!(events(SCAN_F12, '\0'), tap(KEY_F12));
        assert_eq!(events(SCAN_ESCAPE, '\0'), tap(KEY_ESC));
    }

    #[test]
    fn a_character_wins_over_its_scan_code() {
        assert_eq!(events(SCAN_UP, 'a'), tap(30));
    }

    #[test]
    fn what_a_us_keyboard_cannot_type_is_nothing() {
        assert!(typed('é').is_empty());
        assert!(events(0x7f, '\0').is_empty());
        assert!(events(NO_SCAN, '\0').is_empty());
    }

    #[test]
    fn every_printable_ascii_character_has_a_key() {
        for byte in b' '..=b'~' {
            assert!(!typed(byte as char).is_empty(), "{:?}", byte as char);
        }
    }
}
