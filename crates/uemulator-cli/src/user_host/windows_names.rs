//! Linux file names on Windows and back. Nothing here calls Windows, so every host tests it.
//!
//! A character that Windows does not allow in a name becomes U+F000 plus its code, as in WSL,
//! Cygwin and MSYS2, so those programs see the same names.

/// The longest name Linux has.
const MAX_NAME_BYTES: usize = 255;
const PRIVATE_BASE: u32 = 0xf000;
const RESERVED_NAMES: [&str; 6] = ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"];
/// With a digit behind them.
const RESERVED_PORTS: [&str; 2] = ["COM", "LPT"];
/// Turns off Windows' own reading of a path: the limit of 260 characters, `.` and `..`, `/`.
const VERBATIM: &str = r"\\?\";
/// The same in what a link holds.
const OBJECT_PREFIX: &str = r"\??\";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameError {
    TooLong,
    /// Has a zero byte or a slash.
    Invalid,
}

fn is_forbidden(character: char) -> bool {
    character < ' ' || matches!(character, '<' | '>' | ':' | '"' | '|' | '?' | '*' | '\\')
}

/// The private character that stands for `byte`.
fn private(byte: u8) -> char {
    char::from_u32(PRIVATE_BASE + byte as u32).expect("in the private use area")
}

fn private_byte(character: char) -> Option<u8> {
    let byte = u8::try_from((character as u32).checked_sub(PRIVATE_BASE)?).ok()?;
    (byte != 0 && byte != b'/').then_some(byte)
}

/// Whether Windows takes `name` for a device, whatever is behind its first dot.
fn is_reserved(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or_default().trim_end();
    if RESERVED_NAMES
        .iter()
        .any(|reserved| stem.eq_ignore_ascii_case(reserved))
    {
        return true;
    }
    RESERVED_PORTS.iter().any(|port| {
        let (Some(start), Some(number)) = (stem.get(..port.len()), stem.get(port.len()..)) else {
            return false;
        };
        let mut digits = number.chars();
        // The superscripts count as digits of Latin-1.
        let is_digit = matches!(digits.next(), Some('1'..='9' | '¹' | '²' | '³'));
        start.eq_ignore_ascii_case(port) && is_digit && digits.next().is_none()
    })
}

fn escape(name: &[u8]) -> String {
    let mut escaped = String::new();
    for chunk in name.utf8_chunks() {
        for character in chunk.valid().chars() {
            if private_byte(character).is_some() {
                // The name has an escape of its own; keep it apart from ours.
                let mut bytes = [0; 4];
                let bytes = character.encode_utf8(&mut bytes).bytes();
                escaped.extend(bytes.map(private));
            } else if is_forbidden(character) {
                escaped.push(private(character as u8));
            } else {
                escaped.push(character);
            }
        }
        escaped.extend(chunk.invalid().iter().map(|&byte| private(byte)));
    }
    if is_reserved(&escaped) {
        let first = escaped.remove(0);
        escaped.insert(0, private(first as u8));
    }
    // Windows drops these at the end of a name.
    if let Some(last @ ('.' | ' ')) = escaped.chars().next_back() {
        escaped.pop();
        escaped.push(private(last as u8));
    }
    escaped
}

fn unescape(name: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(name.len());
    for character in name.chars() {
        match private_byte(character) {
            Some(byte) => bytes.push(byte),
            None => bytes.extend_from_slice(character.encode_utf8(&mut [0; 4]).as_bytes()),
        }
    }
    bytes
}

/// Whether `name` is one that `escape` makes. Any other goes through unchanged both ways, so a
/// file that some program named with private characters can still be opened.
fn is_ours(name: &str) -> bool {
    escape(&unescape(name)) == name
}

/// One component of a path as Windows can store it.
pub fn to_windows(name: &[u8]) -> Result<String, NameError> {
    if name.len() > MAX_NAME_BYTES {
        return Err(NameError::TooLong);
    }
    if name.is_empty() || name.contains(&0) || name.contains(&b'/') {
        return Err(NameError::Invalid);
    }
    match std::str::from_utf8(name) {
        Ok(name) if !is_ours(name) && name.chars().any(|c| private_byte(c).is_some()) => {
            Ok(name.into())
        }
        _ => Ok(escape(name)),
    }
}

/// The opposite.
pub fn from_windows(name: &str) -> Vec<u8> {
    if is_ours(name) {
        unescape(name)
    } else {
        name.as_bytes().to_vec()
    }
}

/// The components of an absolute guest path, `.` and `..` taken out by their text alone.
pub fn components(path: &[u8]) -> Vec<&[u8]> {
    let mut components = Vec::new();
    for component in path.split(|&byte| byte == b'/') {
        match component {
            b"" | b"." => {}
            b".." => drop(components.pop()),
            name => components.push(name),
        }
    }
    components
}

/// The letter if `component` names a drive: `c` in `/c/Users`.
pub fn drive_letter(component: &[u8]) -> Option<char> {
    match component {
        [letter] if letter.is_ascii_alphabetic() => Some(letter.to_ascii_uppercase() as char),
        _ => None,
    }
}

/// `directory`, a verbatim path, with `components` behind it.
pub fn join(directory: &str, components: &[&[u8]]) -> Result<String, NameError> {
    let mut path = directory.trim_end_matches('\\').to_string();
    for component in components {
        path.push('\\');
        path.push_str(&to_windows(component)?);
    }
    if components.is_empty() && path.ends_with(':') {
        // `C:` alone is the volume and not its directory.
        path.push('\\');
    }
    Ok(path)
}

pub fn drive_directory(letter: char) -> String {
    format!(r"{VERBATIM}{letter}:\")
}

/// An absolute Windows path as `(drive, components)` in any of its spellings.
fn split_absolute(path: &str) -> Option<(char, Vec<&str>)> {
    let path = path
        .strip_prefix(VERBATIM)
        .or_else(|| path.strip_prefix(OBJECT_PREFIX))
        .unwrap_or(path);
    let mut characters = path.chars();
    let letter = characters.next().filter(char::is_ascii_alphabetic)?;
    if characters.next() != Some(':') {
        return None;
    }
    let rest = characters.as_str();
    if !rest.is_empty() && !rest.starts_with(['\\', '/']) {
        // Relative to the drive's own current directory.
        return None;
    }
    let components = rest.split(['\\', '/']).filter(|name| !name.is_empty());
    Some((letter.to_ascii_uppercase(), components.collect()))
}

/// The guest's path for the absolute Windows path `path`: `/c/...`, or below `root` if that
/// directory is all the guest sees. `None` if it cannot see the file, or the path is on no drive.
pub fn to_guest(path: &str, root: Option<&str>) -> Option<Vec<u8>> {
    let (letter, mut names) = split_absolute(path)?;
    let mut guest = Vec::new();
    match root {
        Some(root) => {
            let (root_letter, root_names) = split_absolute(root)?;
            let is_below = letter == root_letter
                && names.len() >= root_names.len()
                && root_names
                    .iter()
                    .zip(&names)
                    .all(|(one, other)| one.to_lowercase() == other.to_lowercase());
            if !is_below {
                return None;
            }
            names.drain(..root_names.len());
        }
        None => guest.extend([b'/', letter.to_ascii_lowercase() as u8]),
    }
    for name in names {
        guest.push(b'/');
        guest.extend(from_windows(name));
    }
    if guest.is_empty() {
        guest.push(b'/');
    }
    Some(guest)
}

/// What a symbolic link that Windows made says, in the guest's terms.
pub fn link_to_guest(target: &str, root: Option<&str>) -> Vec<u8> {
    if let Some(path) = to_guest(target, root) {
        return path;
    }
    let names = target.split('\\').map(from_windows).collect::<Vec<_>>();
    names.join(&b'/')
}

/// The guest's target as a link of Windows' own needs it, or `None` for an absolute one, which
/// only we could follow.
pub fn link_to_windows(target: &[u8]) -> Option<String> {
    if target.starts_with(b"/") {
        return None;
    }
    let names = target
        .split(|&byte| byte == b'/')
        .filter(|name| !name.is_empty())
        .map(|name| match name {
            b"." | b".." => Ok(String::from_utf8_lossy(name).into_owned()),
            name => to_windows(name),
        });
    Some(names.collect::<Result<Vec<_>, _>>().ok()?.join("\\"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_names_stay_as_they_are() {
        for name in [
            "Makefile",
            "a.b.c",
            "über straße",
            ".profile",
            "com",
            "console",
            "COM0",
        ] {
            assert_eq!(to_windows(name.as_bytes()).unwrap(), name);
        }
    }

    #[test]
    fn names_that_windows_refuses_are_escaped_and_come_back() {
        let cases: [(&[u8], &str); 11] = [
            (b"a:b", "a\u{f03a}b"),
            (b"what?", "what\u{f03f}"),
            (b"a\\b", "a\u{f05c}b"),
            (b"tab\there", "tab\u{f009}here"),
            (b"end.", "end\u{f02e}"),
            (b"end ", "end\u{f020}"),
            (b"...", "..\u{f02e}"),
            (b"aux", "\u{f061}ux"),
            (b"NUL.txt", "\u{f04e}UL.txt"),
            (b"com7.c", "\u{f063}om7.c"),
            (b"latin\xe9", "latin\u{f0e9}"),
        ];
        for (guest, windows) in cases {
            assert_eq!(to_windows(guest).unwrap(), windows);
            assert_eq!(from_windows(windows), guest);
        }
    }

    #[test]
    fn names_with_private_characters_of_their_own_come_back() {
        // Ours, half ours, and one that would mean `A`, which nobody has to escape.
        for windows in [
            "a\u{f03a}b",
            "a\u{f03a}\u{f041}",
            "\u{f041}",
            "x\u{f02e}y",
            "\u{e000}",
        ] {
            let guest = from_windows(windows);
            assert_eq!(to_windows(&guest).unwrap(), windows, "{guest:x?}");
        }
        for guest in ["\u{f03a}", "\u{f041}", "a:\u{f03a}", "\u{f0ef}\u{f080}"] {
            let windows = to_windows(guest.as_bytes()).unwrap();
            assert_eq!(from_windows(&windows), guest.as_bytes(), "{windows:?}");
        }
    }

    #[test]
    fn different_names_stay_different() {
        assert_ne!(to_windows(b"a:"), to_windows("a\u{f03a}".as_bytes()));
        assert_ne!(to_windows(b"\xff"), to_windows("\u{f0ff}".as_bytes()));
    }

    #[test]
    fn impossible_names_are_errors() {
        assert_eq!(to_windows(&[b'x'; 256]), Err(NameError::TooLong));
        assert_eq!(to_windows(b"a\0b"), Err(NameError::Invalid));
    }

    #[test]
    fn paths_are_resolved_by_their_text() {
        let names: [&[u8]; 2] = [b"c", b"x"];
        assert_eq!(components(b"/c/./Users/..//x/"), names);
        assert_eq!(components(b"/../.."), Vec::<&[u8]>::new());
        assert_eq!(join(&drive_directory('C'), &[]).unwrap(), r"\\?\C:\");
        assert_eq!(join(&drive_directory('C'), &names).unwrap(), r"\\?\C:\c\x");
        assert_eq!(join(r"\\?\D:\root", &[b"a"]).unwrap(), r"\\?\D:\root\a");
    }

    #[test]
    fn only_single_letters_are_drives() {
        assert_eq!(drive_letter(b"c"), Some('C'));
        assert_eq!(drive_letter(b"cd"), None);
        assert_eq!(drive_letter(b"1"), None);
    }

    #[test]
    fn windows_paths_become_the_guests() {
        let host = |path| to_guest(path, None);
        assert_eq!(host(r"C:\Users\me").unwrap(), b"/c/Users/me");
        assert_eq!(host(r"\\?\C:\").unwrap(), b"/c");
        assert_eq!(host(r"\??\d:/x").unwrap(), b"/d/x");
        assert_eq!(host(r"C:relative"), None);
        assert_eq!(host(r"\\server\share\x"), None);
        let root = |path| to_guest(path, Some(r"\\?\C:\Roots\alpine"));
        assert_eq!(root(r"c:\roots\Alpine\etc").unwrap(), b"/etc");
        assert_eq!(root(r"C:\Roots\alpine").unwrap(), b"/");
        assert_eq!(root(r"C:\Roots\alpine2"), None);
    }

    #[test]
    fn links_translate_both_ways() {
        assert_eq!(link_to_guest(r"..\lib\a", None), b"../lib/a");
        assert_eq!(link_to_guest(r"\??\C:\Users", None), b"/c/Users");
        assert_eq!(link_to_windows(b"../a:b/c").unwrap(), "..\\a\u{f03a}b\\c");
        assert_eq!(link_to_windows(b"/usr/lib"), None);
    }
}
