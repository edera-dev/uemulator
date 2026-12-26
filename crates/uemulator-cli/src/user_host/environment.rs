//! What the guest gets of this process's environment on hosts where most of it means nothing to a
//! Linux program.

#[cfg(any(windows, test))]
use super::windows_names::to_guest;

/// What a login gives on most distributions.
const GUEST_PATH: &str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
const GUEST_HOME: &str = "/root";
#[cfg(any(windows, test))]
const GUEST_TERMINAL: &str = "xterm-256color";

fn assignment(name: &str, value: &[u8]) -> Vec<u8> {
    [name.as_bytes(), b"=", value].concat()
}

/// Windows' own variables, in capitals: programs find Windows by them, or they name its parts.
#[cfg(any(windows, test))]
const WINDOWS_VARIABLES: [&str; 18] = [
    "COMPUTERNAME",
    "HOME",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOGONSERVER",
    "NUMBER_OF_PROCESSORS",
    "OS",
    "PATH",
    "PATHEXT",
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_IDENTIFIER",
    "PROCESSOR_LEVEL",
    "PROCESSOR_REVISION",
    "PROMPT",
    "SESSIONNAME",
    "USERDOMAIN",
    "USERDOMAIN_ROAMINGPROFILE",
    "USERNAME",
];

/// Whether `value` is a Windows path or a list that starts with one.
#[cfg(any(windows, test))]
fn holds_windows_path(value: &str) -> bool {
    let bytes = value.as_bytes();
    value.starts_with(r"\\")
        || value.starts_with(r"\??\")
        || matches!(bytes, [letter, b':', b'\\' | b'/', ..] if letter.is_ascii_alphabetic())
        || matches!(bytes, [letter, b':'] if letter.is_ascii_alphabetic())
}

/// Drops Windows' own variables and every one that holds a Windows path, and says where home is
/// if the guest sees the drives.
#[cfg(any(windows, test))]
pub fn from_windows(
    variables: impl IntoIterator<Item = (String, String)>,
    has_drives: bool,
) -> Vec<Vec<u8>> {
    let mut environment = Vec::new();
    let mut home = GUEST_HOME.as_bytes().to_vec();
    let mut has_terminal = false;
    for (name, value) in variables {
        let capitals = name.to_ascii_uppercase();
        match capitals.as_str() {
            "USERPROFILE" if has_drives => home = to_guest(&value, None).unwrap_or(home),
            "USERNAME" => environment.push(assignment("USER", value.as_bytes())),
            "TERM" => has_terminal = true,
            _ => {}
        }
        // `=C:` and the like hold each drive's current directory.
        let is_windows = name.starts_with('=')
            || WINDOWS_VARIABLES.contains(&capitals.as_str())
            || holds_windows_path(&value);
        if !is_windows {
            environment.push(assignment(&name, value.as_bytes()));
        }
    }
    environment.push(assignment("PATH", GUEST_PATH.as_bytes()));
    environment.push(assignment("HOME", &home));
    if !has_terminal {
        environment.push(assignment("TERM", GUEST_TERMINAL.as_bytes()));
    }
    environment
}

/// macOS: its own programs' `PATH` finds nothing the guest can run, and its temporary directory
/// and home are only there if the guest sees the host's files.
#[cfg(any(target_vendor = "apple", test))]
pub fn from_macos(
    variables: impl IntoIterator<Item = (Vec<u8>, Vec<u8>)>,
    sees_host: bool,
) -> Vec<Vec<u8>> {
    let mut environment = Vec::new();
    for (name, value) in variables {
        let is_host = match name.as_slice() {
            b"PATH" | b"MANPATH" | b"INFOPATH" => true,
            b"HOME" | b"TMPDIR" | b"PWD" | b"OLDPWD" => !sees_host,
            name => name.starts_with(b"DYLD_") || name.starts_with(b"__CF"),
        };
        if !is_host {
            environment.push([name.as_slice(), b"=", &value].concat());
        }
    }
    environment.push(assignment("PATH", GUEST_PATH.as_bytes()));
    if !sees_host {
        environment.push(assignment("HOME", GUEST_HOME.as_bytes()));
    }
    environment
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(environment: Vec<Vec<u8>>) -> Vec<String> {
        let text = |entry| String::from_utf8(entry).unwrap();
        environment.into_iter().map(text).collect()
    }

    const PATH: &str = "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";

    #[test]
    fn windows_paths_and_names_stay_behind() {
        let variables = [
            ("=C:", r"C:\work"),
            ("Path", r"C:\Windows;C:\Windows\System32"),
            ("TEMP", r"C:\Users\me\AppData\Local\Temp"),
            ("SystemDrive", "C:"),
            ("OneDrive", r"\\server\me"),
            ("OS", "Windows_NT"),
            ("USERPROFILE", r"C:\Users\me"),
            ("USERNAME", "me"),
            ("CFLAGS", "-O2"),
            ("URL", "https://example.com"),
        ]
        .map(|(name, value)| (name.to_string(), value.to_string()));
        let environment = text(from_windows(variables.clone(), true));
        let home = "HOME=/c/Users/me";
        let expected = [
            "USER=me",
            "CFLAGS=-O2",
            "URL=https://example.com",
            PATH,
            home,
            "TERM=xterm-256color",
        ];
        assert_eq!(environment, expected);
        assert!(text(from_windows(variables, false)).contains(&"HOME=/root".into()));
    }

    #[test]
    fn a_terminal_that_is_known_stays() {
        let variables = [("TERM".to_string(), "tmux".to_string())];
        let environment = text(from_windows(variables, true));
        assert_eq!(environment, ["TERM=tmux", PATH, "HOME=/root"]);
    }

    #[test]
    fn macos_keeps_home_only_where_it_can_be_seen() {
        let variables = [
            ("PATH", "/opt/homebrew/bin"),
            ("DYLD_LIBRARY_PATH", "/x"),
            ("HOME", "/Users/me"),
            ("LANG", "C"),
        ]
        .map(|(name, value)| (name.as_bytes().to_vec(), value.as_bytes().to_vec()));
        let environment = text(from_macos(variables.clone(), true));
        assert_eq!(environment, ["HOME=/Users/me", "LANG=C", PATH]);
        let environment = text(from_macos(variables, false));
        assert_eq!(environment, ["LANG=C", PATH, "HOME=/root"]);
    }
}
