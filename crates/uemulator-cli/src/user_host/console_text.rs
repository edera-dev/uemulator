//! What Windows' console leaves to do. Nothing here calls Windows, so every host tests it.

use std::collections::VecDeque;

const ERASE: char = '\x7f';
const BACKSPACE: char = '\x08';
const END_OF_FILE: char = '\x04';
const KILL_LINE: char = '\x15';
const ERASE_WORD: char = '\x17';
const REMOVE_ONE_COLUMN: &str = "\x08 \x08";

/// The settings of a terminal that matter to its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputSettings {
    /// Edit lines, and let only complete ones be read.
    pub canonical: bool,
    pub echo: bool,
    pub return_is_newline: bool,
}

impl Default for InputSettings {
    fn default() -> Self {
        InputSettings {
            canonical: true,
            echo: true,
            return_is_newline: true,
        }
    }
}

/// The input side of Linux's terminals: in canonical mode a line is edited here and read once it
/// is complete. Windows' own line mode would block the reader.
#[derive(Default)]
pub struct LineEditor {
    settings: InputSettings,
    line: String,
    /// The last of `complete` can still grow: it was typed outside canonical mode.
    is_open: bool,
    /// What can be read. An empty one is an end of file, which one read reports.
    complete: VecDeque<Vec<u8>>,
}

impl LineEditor {
    /// What was typed of an unfinished line can be read once lines no longer count.
    pub fn set_settings(&mut self, settings: InputSettings) {
        if !settings.canonical && !self.line.is_empty() {
            self.finish();
        }
        self.settings = settings;
    }

    /// Drops everything that was typed and not read.
    pub fn clear(&mut self) {
        self.line.clear();
        self.complete.clear();
    }

    /// Bytes that can be read.
    pub fn available(&self) -> usize {
        self.complete.iter().map(Vec::len).sum()
    }

    /// Takes a typed character and returns what to show for it.
    pub fn type_character(&mut self, character: char) -> String {
        let character = match character {
            '\r' if self.settings.return_is_newline => '\n',
            character => character,
        };
        let echo = if self.settings.canonical {
            self.edit(character)
        } else {
            self.add_unedited(character)
        };
        if self.settings.echo {
            echo
        } else {
            String::new()
        }
    }

    fn add_unedited(&mut self, character: char) -> String {
        let mut bytes = [0; 4];
        let bytes = character.encode_utf8(&mut bytes).as_bytes();
        match self.complete.back_mut() {
            Some(last) if self.is_open => last.extend_from_slice(bytes),
            _ => self.complete.push_back(bytes.to_vec()),
        }
        self.is_open = true;
        shown(character)
    }

    fn edit(&mut self, character: char) -> String {
        match character {
            '\n' => {
                self.line.push('\n');
                self.finish();
                "\n".into()
            }
            ERASE | BACKSPACE => self.erase(1),
            KILL_LINE => self.erase(self.line.chars().count()),
            ERASE_WORD => {
                let is_word = |character: char| !character.is_whitespace();
                let rest = self.line.trim_end().trim_end_matches(is_word);
                self.erase(self.line.chars().count() - rest.chars().count())
            }
            END_OF_FILE => {
                self.finish();
                String::new()
            }
            character => {
                self.line.push(character);
                shown(character)
            }
        }
    }

    fn finish(&mut self) {
        let line = std::mem::take(&mut self.line);
        self.complete.push_back(line.into_bytes());
        self.is_open = false;
    }

    fn erase(&mut self, characters: usize) -> String {
        let mut echo = String::new();
        for character in (0..characters).map_while(|_| self.line.pop()) {
            echo.push_str(&REMOVE_ONE_COLUMN.repeat(shown(character).chars().count()));
        }
        echo
    }

    pub fn is_ready(&self) -> bool {
        !self.complete.is_empty()
    }

    /// Reads from one line only, as Linux does. `None`: no line is complete.
    pub fn read(&mut self, buffer: &mut [u8]) -> Option<usize> {
        let line = self.complete.front_mut()?;
        let count = line.len().min(buffer.len());
        buffer[..count].copy_from_slice(&line[..count]);
        line.drain(..count);
        if line.is_empty() {
            self.complete.pop_front();
        }
        Some(count)
    }
}

/// How Linux echoes a character: control characters as `^X`.
fn shown(character: char) -> String {
    const CARET_OFFSET: u32 = 0x40;
    match character {
        '\t' | '\n' => character.into(),
        character if character < ' ' => {
            let letter = char::from_u32(character as u32 + CARET_OFFSET).unwrap_or('?');
            format!("^{letter}")
        }
        character => character.into(),
    }
}

/// Makes text of bytes that are written in pieces: a character may be cut in two.
#[derive(Default)]
pub struct Utf8Decoder {
    cut: Vec<u8>,
}

impl Utf8Decoder {
    pub fn decode(&mut self, bytes: &[u8]) -> String {
        self.cut.extend_from_slice(bytes);
        let end = match self.cut.utf8_chunks().last() {
            // An error of no length: it can still become a character.
            Some(last) if is_cut(last.invalid()) => self.cut.len() - last.invalid().len(),
            _ => self.cut.len(),
        };
        let text = String::from_utf8_lossy(&self.cut[..end]).into_owned();
        self.cut.drain(..end);
        text
    }
}

fn is_cut(bytes: &[u8]) -> bool {
    std::str::from_utf8(bytes).is_err_and(|error| error.error_len().is_none())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(text: &str) -> (LineEditor, String) {
        let mut editor = LineEditor::default();
        let echo = text.chars().map(|c| editor.type_character(c)).collect();
        (editor, echo)
    }

    fn read(editor: &mut LineEditor, size: usize) -> Option<String> {
        let mut buffer = vec![0; size];
        let count = editor.read(&mut buffer)?;
        Some(String::from_utf8(buffer[..count].to_vec()).unwrap())
    }

    #[test]
    fn a_line_is_read_when_it_is_complete_and_in_pieces() {
        let (mut editor, echo) = typed("hello");
        assert_eq!(echo, "hello");
        assert_eq!(read(&mut editor, 10), None);
        assert_eq!(editor.type_character('\r'), "\n");
        editor.type_character('x');
        editor.type_character('\r');
        assert_eq!(read(&mut editor, 4).as_deref(), Some("hell"));
        assert_eq!(read(&mut editor, 100).as_deref(), Some("o\n"));
        assert_eq!(read(&mut editor, 100).as_deref(), Some("x\n"));
        assert!(!editor.is_ready());
    }

    #[test]
    fn editing_keys_change_the_line() {
        let (mut editor, echo) = typed("one twx\x7fo thre\x17\r");
        assert!(echo.contains(REMOVE_ONE_COLUMN));
        assert_eq!(read(&mut editor, 100).as_deref(), Some("one two \n"));
        let (mut editor, _) = typed("gone\x15\x7fé\x7fkept\r");
        assert_eq!(read(&mut editor, 100).as_deref(), Some("kept\n"));
    }

    #[test]
    fn control_d_ends_the_file_or_the_line() {
        let (mut editor, _) = typed("\x04");
        assert_eq!(read(&mut editor, 100).as_deref(), Some(""));
        assert_eq!(read(&mut editor, 100), None);
        let (mut editor, _) = typed("part\x04");
        assert_eq!(read(&mut editor, 100).as_deref(), Some("part"));
        assert_eq!(read(&mut editor, 100), None);
    }

    #[test]
    fn without_canonical_mode_every_key_can_be_read_at_once() {
        let (mut editor, _) = typed("ab");
        editor.set_settings(InputSettings {
            canonical: false,
            echo: false,
            return_is_newline: false,
        });
        assert_eq!(read(&mut editor, 100).as_deref(), Some("ab"));
        let echo: String = "\x1b[A\r\x7f\x04"
            .chars()
            .map(|c| editor.type_character(c))
            .collect();
        assert_eq!(echo, "");
        assert_eq!(editor.available(), 6);
        assert_eq!(read(&mut editor, 2).as_deref(), Some("\x1b["));
        assert_eq!(read(&mut editor, 100).as_deref(), Some("A\r\x7f\x04"));
        assert!(!editor.is_ready());
        editor.type_character('x');
        editor.clear();
        assert_eq!(read(&mut editor, 100), None);
    }

    #[test]
    fn control_characters_are_shown_with_a_caret() {
        let (_, echo) = typed("\x01\x7f");
        assert_eq!(echo, format!("^A{0}{0}", REMOVE_ONE_COLUMN));
    }

    #[test]
    fn characters_cut_in_two_are_put_together() {
        let mut decoder = Utf8Decoder::default();
        assert_eq!(decoder.decode(b"a\xe2\x82"), "a");
        assert_eq!(decoder.decode(b"\xac!\xff?"), "\u{20ac}!\u{fffd}?");
        assert_eq!(decoder.decode(b"\xe2"), "");
        assert_eq!(decoder.decode(b"x"), "\u{fffd}x");
    }
}
