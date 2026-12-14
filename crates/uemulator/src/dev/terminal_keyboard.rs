//! Keys typed on the terminal, as presses and releases of a PC keyboard: what the PS/2 keyboard
//! is fed on a machine whose screen is the terminal (a VGA and an i8042, `Devices::new`).
//!
//! The terminal sends characters and escape sequences, not keys: `bios_keys::KeyDecoder` turns
//! the sequences into the keys they stand for, and a US layout turns each character back into
//! the key (and Shift or Ctrl) that types it. Each key comes out as press then release, the
//! modifiers around it.

use crate::console::ConsoleHandle;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::cpu::bios_keys::{KeyDecoder, key_for_character};

/// Linux key codes, which the i8042 turns into scan codes (`i8042::set1_bytes`).
const KEY_LEFT_CTRL: u16 = 29;
const KEY_LEFT_SHIFT: u16 = 42;
const CONTROL_LETTERS: core::ops::RangeInclusive<u8> = 0x01..=0x1a;
const CONTROL_TO_LETTER: u8 = b'a' - 1;
/// Below this, a Linux key code is the key's set 1 scan code too: what `int 16h` key words
/// carry in their high byte for the keys the decoder names.
const LAST_PLAIN_KEY: u16 = 88;

/// BIOS scan codes for the keys the decoder names that are not plain set 1 codes, with the
/// Linux code of the key: the cursor block and F11/F12.
const SPECIAL_SCANS: [(u16, u16); 12] = [
    (0x47, 102), // Home
    (0x48, 103), // Up
    (0x49, 104), // Page Up
    (0x4b, 105), // Left
    (0x4d, 106), // Right
    (0x4f, 107), // End
    (0x50, 108), // Down
    (0x51, 109), // Page Down
    (0x52, 110), // Insert
    (0x53, 111), // Delete
    (0x85, 87),  // F11
    (0x86, 88),  // F12
];

/// The presses and releases (Linux code, pressed) for one `int 16h` key word.
fn events_for_key_word(word: u16) -> Vec<(u16, bool)> {
    let (scan, character) = (word >> 8, word as u8);
    let (code, modifier) = if scan != 0 {
        let code = SPECIAL_SCANS
            .iter()
            .find(|(special, _)| *special == scan)
            .map(|(_, code)| *code)
            .or((scan <= LAST_PLAIN_KEY).then_some(scan));
        match code {
            Some(code) => (code, None),
            None => return Vec::new(),
        }
    } else if CONTROL_LETTERS.contains(&character) {
        match key_for_character(character + CONTROL_TO_LETTER) {
            Some((code, _)) => (code, Some(KEY_LEFT_CTRL)),
            None => return Vec::new(),
        }
    } else {
        match key_for_character(character) {
            Some((code, shifted)) => (code, shifted.then_some(KEY_LEFT_SHIFT)),
            None => return Vec::new(),
        }
    };
    let mut events = Vec::new();
    if let Some(modifier) = modifier {
        events.push((modifier, true));
    }
    events.extend([(code, true), (code, false)]);
    if let Some(modifier) = modifier {
        events.push((modifier, false));
    }
    events
}

pub(crate) struct TerminalKeyboard {
    console: ConsoleHandle,
    decoder: KeyDecoder,
}

impl TerminalKeyboard {
    pub fn new(console: ConsoleHandle) -> Self {
        TerminalKeyboard {
            console,
            decoder: KeyDecoder::default(),
        }
    }

    /// Takes what the terminal sent since the last call, at most `max_keys` keys of it (the
    /// rest waits in the console, so a paste does not overflow the keyboard's queue), as key
    /// events. An escape sequence still unfinished after the decoder's timeout is the Escape key.
    pub fn poll(&mut self, now: u64, max_keys: usize) -> Vec<(u16, bool)> {
        let mut events = Vec::new();
        let mut keys = 0;
        while keys < max_keys {
            let Some(byte) = self.console.guest_rx() else {
                break;
            };
            for word in self.decoder.push(byte, now) {
                events.extend(events_for_key_word(word));
                keys += 1;
            }
        }
        if keys == 0
            && let Some(escape) = self.decoder.expire(now)
        {
            events.extend(events_for_key_word(escape));
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::bios_keys::LONE_ESCAPE_TIMEOUT_NS;

    const KEY_SPACE: u16 = 57;

    fn typed(bytes: &[u8]) -> Vec<(u16, bool)> {
        let console = ConsoleHandle::default();
        console.write(bytes);
        let mut keyboard = TerminalKeyboard::new(console);
        keyboard.poll(0, usize::MAX)
    }

    #[test]
    fn letters_digits_and_shifted_symbols() {
        assert_eq!(typed(b"a"), [(30, true), (30, false)]);
        assert_eq!(typed(b"1"), [(2, true), (2, false)]);
        assert_eq!(
            typed(b"A"),
            [
                (KEY_LEFT_SHIFT, true),
                (30, true),
                (30, false),
                (KEY_LEFT_SHIFT, false)
            ]
        );
        assert_eq!(
            typed(b"?"),
            [
                (KEY_LEFT_SHIFT, true),
                (53, true),
                (53, false),
                (KEY_LEFT_SHIFT, false)
            ]
        );
        assert_eq!(typed(b" "), [(KEY_SPACE, true), (KEY_SPACE, false)]);
    }

    #[test]
    fn enter_and_control_letters() {
        assert_eq!(typed(b"\r"), [(28, true), (28, false)]);
        assert_eq!(
            typed(&[0x03]),
            [
                (KEY_LEFT_CTRL, true),
                (46, true),
                (46, false),
                (KEY_LEFT_CTRL, false)
            ]
        );
    }

    #[test]
    fn function_and_cursor_keys_from_escape_sequences() {
        // F8 (xterm: ESC [ 1 9 ~), what Windows setup's licence screen wants.
        assert_eq!(typed(b"\x1b[19~"), [(66, true), (66, false)]);
        assert_eq!(typed(b"\x1b[B"), [(108, true), (108, false)]);
        assert_eq!(typed(b"\x1b[24~"), [(88, true), (88, false)]);
    }

    #[test]
    fn a_lone_escape_comes_out_after_the_timeout() {
        let console = ConsoleHandle::default();
        console.write(b"\x1b");
        let mut keyboard = TerminalKeyboard::new(console);
        assert_eq!(keyboard.poll(0, usize::MAX), []);
        assert_eq!(
            keyboard.poll(LONE_ESCAPE_TIMEOUT_NS, usize::MAX),
            [(1, true), (1, false)]
        );
    }

    #[test]
    fn at_most_the_asked_number_of_keys_per_poll() {
        let console = ConsoleHandle::default();
        console.write(b"abc");
        let mut keyboard = TerminalKeyboard::new(console);
        assert_eq!(keyboard.poll(0, 2).len(), 4);
        assert_eq!(keyboard.poll(0, 2).len(), 2);
    }
}
