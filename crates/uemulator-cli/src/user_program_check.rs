//! Why a program could not be started, in the user's terms: the library only has Linux's error
//! number, which is the same for a missing program and for a missing loader.

use uemulator::{Errno, HostFile, OpenOptions, UserHost};

const ELF_HEADER_BYTES: usize = 64;
const ELF_MACHINE_OFFSET: usize = 18;
const ELF_TABLE_OFFSET: usize = 32;
const ELF_TABLE_COUNT: usize = 56;
const PROGRAM_HEADER_BYTES: usize = 56;
const CLASS_64: u8 = 2;
const MACHINE_X86: u16 = 3;
const MACHINE_ARM: u16 = 40;
const MACHINE_X86_64: u16 = 62;
const MACHINE_AARCH64: u16 = 183;
const SEGMENT_INTERPRETER: u32 = 3;
const MAX_INTERPRETER_PATH: u64 = 4096;
const MACH_O_64: [u8; 4] = [0xcf, 0xfa, 0xed, 0xfe];
const MACH_O_UNIVERSAL: [u8; 4] = [0xca, 0xfe, 0xba, 0xbe];

const HOW_TO_GET_LIBRARIES: &str = "Name the root directory of an x86-64 Linux system with \
    --sysroot (beside this host's files) or --root (instead of them), or run a statically linked \
    program";

/// `None` if the reason is not one of those known here.
pub fn explain(host: &mut dyn UserHost, path: &[u8]) -> Option<String> {
    let name = String::from_utf8_lossy(path);
    let file = match open(host, path) {
        Ok(file) => file,
        Err(Errno::ENOENT) => return Some(format!("{name}: no such file")),
        Err(Errno::EACCES) => return Some(format!("{name}: permission denied")),
        Err(_) => return None,
    };
    let start = read_up_to(&*file, 0, ELF_HEADER_BYTES);
    let format = match start.as_slice() {
        [b'#', b'!', ..] => {
            let interpreter = script_interpreter(&read_up_to(&*file, 0, 256))?;
            return explain_missing(host, &name, &interpreter);
        }
        [b'M', b'Z', ..] => "a Windows program",
        _ if start.starts_with(&MACH_O_64) || start.starts_with(&MACH_O_UNIVERSAL) => {
            "a macOS program"
        }
        _ if !start.starts_with(b"\x7fELF") || start.len() < ELF_HEADER_BYTES => "no program",
        _ => match (
            u16::from_le_bytes(field(&start, ELF_MACHINE_OFFSET)?),
            start[4],
        ) {
            (MACHINE_X86_64, CLASS_64) => {
                let interpreter = elf_interpreter(&*file, &start)?;
                return explain_missing(host, &name, &interpreter);
            }
            (MACHINE_X86 | MACHINE_X86_64, _) => "a 32-bit program",
            (MACHINE_AARCH64, _) => "a program for aarch64",
            (MACHINE_ARM, _) => "a program for 32-bit Arm",
            _ => "a program for another processor",
        },
    };
    Some(format!(
        "{name} is {format}; only x86-64 Linux programs run"
    ))
}

fn explain_missing(host: &mut dyn UserHost, name: &str, interpreter: &[u8]) -> Option<String> {
    if open(host, interpreter).err()? != Errno::ENOENT {
        return None;
    }
    let interpreter = String::from_utf8_lossy(interpreter);
    Some(format!(
        "{name} needs {interpreter}, which is not here. {HOW_TO_GET_LIBRARIES}"
    ))
}

fn open(host: &mut dyn UserHost, path: &[u8]) -> Result<Box<dyn HostFile>, Errno> {
    let options = OpenOptions {
        read: true,
        ..Default::default()
    };
    host.open(path, &options)
}

fn read_up_to(file: &dyn HostFile, offset: u64, size: usize) -> Vec<u8> {
    let mut bytes = vec![0; size];
    let count = file.read_at(&mut bytes, offset).unwrap_or(0);
    bytes.truncate(count);
    bytes
}

fn field<const N: usize>(bytes: &[u8], at: usize) -> Option<[u8; N]> {
    bytes.get(at..at + N)?.try_into().ok()
}

fn script_interpreter(start: &[u8]) -> Option<Vec<u8>> {
    let line = start
        .strip_prefix(b"#!")?
        .split(|&byte| byte == b'\n')
        .next()?;
    let mut words = line.split(|byte| b" \t\r".contains(byte));
    words.find(|word| !word.is_empty()).map(<[u8]>::to_vec)
}

fn elf_interpreter(file: &dyn HostFile, header: &[u8]) -> Option<Vec<u8>> {
    let table = u64::from_le_bytes(field(header, ELF_TABLE_OFFSET)?);
    let count = u16::from_le_bytes(field(header, ELF_TABLE_COUNT)?) as usize;
    let table = read_up_to(file, table, count * PROGRAM_HEADER_BYTES);
    let entry = table
        .as_chunks::<PROGRAM_HEADER_BYTES>()
        .0
        .iter()
        .find(|entry| entry[..4] == SEGMENT_INTERPRETER.to_le_bytes())?;
    let offset = u64::from_le_bytes(field(entry, 8)?);
    let size = u64::from_le_bytes(field(entry, 32)?);
    let mut path = read_up_to(file, offset, size.min(MAX_INTERPRETER_PATH) as usize);
    // The size counts the terminating zero.
    path.pop();
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user_host::StdHost;

    struct Root(std::path::PathBuf);

    impl Root {
        fn new(name: &str) -> Self {
            let name = format!("uemulator-check-{name}-{}", std::process::id());
            let path = std::env::temp_dir().join(name);
            std::fs::create_dir_all(&path).unwrap();
            Root(path)
        }
        fn explain(&self, contents: &[u8]) -> Option<String> {
            std::fs::write(self.0.join("program"), contents).unwrap();
            let mut host = StdHost::new(Some(self.0.clone()), false).unwrap();
            explain(&mut host, b"/program")
        }
    }

    impl Drop for Root {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn elf(machine: u16, interpreter: &str) -> Vec<u8> {
        let mut file = vec![0; ELF_HEADER_BYTES + PROGRAM_HEADER_BYTES];
        file[..5].copy_from_slice(b"\x7fELF\x02");
        file[ELF_MACHINE_OFFSET..][..2].copy_from_slice(&machine.to_le_bytes());
        file[ELF_TABLE_OFFSET] = ELF_HEADER_BYTES as u8;
        file[ELF_TABLE_COUNT] = 1;
        file[ELF_HEADER_BYTES] = SEGMENT_INTERPRETER as u8;
        file[ELF_HEADER_BYTES + 8] = (ELF_HEADER_BYTES + PROGRAM_HEADER_BYTES) as u8;
        file[ELF_HEADER_BYTES + 32] = interpreter.len() as u8 + 1;
        file.extend(interpreter.as_bytes());
        file.push(0);
        file
    }

    #[test]
    fn a_missing_loader_is_named() {
        let root = Root::new("loader");
        let message = root.explain(&elf(MACHINE_X86_64, "/ld.so")).unwrap();
        assert!(
            message.starts_with("/program needs /ld.so, which is not here."),
            "{message}"
        );
        assert!(message.contains("--sysroot"));
        std::fs::write(root.0.join("ld.so"), "").unwrap();
        assert_eq!(root.explain(&elf(MACHINE_X86_64, "/ld.so")), None);
        let message = root.explain(b"#! /bin/none -x\necho").unwrap();
        assert!(
            message.starts_with("/program needs /bin/none,"),
            "{message}"
        );
    }

    #[test]
    fn programs_for_other_systems_are_told_apart() {
        let root = Root::new("formats");
        let is = |contents: &[u8], what: &str| {
            let expected = format!("/program is {what}; only x86-64 Linux programs run");
            assert_eq!(root.explain(contents).unwrap(), expected);
        };
        is(&elf(MACHINE_AARCH64, ""), "a program for aarch64");
        is(b"MZ\x90", "a Windows program");
        is(&MACH_O_64, "a macOS program");
        is(b"\x7fELF", "no program");
        is(b"", "no program");
        let mut host = StdHost::new(Some(root.0.clone()), false).unwrap();
        assert_eq!(explain(&mut host, b"/none").unwrap(), "/none: no such file");
    }
}
