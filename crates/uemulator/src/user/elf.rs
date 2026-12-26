//! ELF64 headers, as far as loading a program needs them.

use super::errno::Errno;
#[cfg(freestanding)]
use crate::prelude::*;

pub(crate) const HEADER_BYTES: usize = 64;
pub(crate) const PROGRAM_HEADER_BYTES: usize = 56;
const MACHINE_X86_64: u16 = 62;
const CLASS_64: u8 = 2;
const LITTLE_ENDIAN: u8 = 1;
const TYPE_EXECUTABLE: u16 = 2;
const TYPE_SHARED: u16 = 3;
const SEGMENT_LOAD: u32 = 1;
const SEGMENT_INTERPRETER: u32 = 3;
const FLAG_EXECUTE: u32 = 1;
const FLAG_WRITE: u32 = 2;
const FLAG_READ: u32 = 4;
/// Linux refuses more than 64 KiB of program headers.
const MAX_PROGRAM_HEADERS: u16 = (0x1_0000 / PROGRAM_HEADER_BYTES) as u16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Segment {
    pub address: u64,
    pub offset: u64,
    pub file_size: u64,
    pub memory_size: u64,
    pub alignment: u64,
    pub read: bool,
    pub write: bool,
    pub execute: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Elf {
    /// ET_DYN: loads anywhere, addresses relative to the base chosen.
    pub relocatable: bool,
    pub entry: u64,
    pub program_header_offset: u64,
    pub program_headers: u16,
    pub segments: Vec<Segment>,
    /// Offset and size of the interpreter's path in the file.
    pub interpreter: Option<(u64, u64)>,
}

fn field<const N: usize>(bytes: &[u8], at: usize) -> [u8; N] {
    bytes[at..at + N].try_into().unwrap()
}

impl Elf {
    /// Reads the headers through `read_exact(offset, buffer)`.
    pub fn parse(
        mut read_exact: impl FnMut(u64, &mut [u8]) -> Result<(), Errno>,
    ) -> Result<Elf, Errno> {
        let mut header = [0; HEADER_BYTES];
        read_exact(0, &mut header)?;
        let kind = u16::from_le_bytes(field(&header, 16));
        if &header[..4] != b"\x7fELF"
            || header[4] != CLASS_64
            || header[5] != LITTLE_ENDIAN
            || !matches!(kind, TYPE_EXECUTABLE | TYPE_SHARED)
            || u16::from_le_bytes(field(&header, 18)) != MACHINE_X86_64
            || u16::from_le_bytes(field(&header, 54)) as usize != PROGRAM_HEADER_BYTES
        {
            return Err(Errno::ENOEXEC);
        }
        let program_header_offset = u64::from_le_bytes(field(&header, 32));
        let program_headers = u16::from_le_bytes(field(&header, 56));
        if program_headers == 0 || program_headers > MAX_PROGRAM_HEADERS {
            return Err(Errno::ENOEXEC);
        }
        let mut table = vec![0; program_headers as usize * PROGRAM_HEADER_BYTES];
        read_exact(program_header_offset, &mut table)?;
        let mut elf = Elf {
            relocatable: kind == TYPE_SHARED,
            entry: u64::from_le_bytes(field(&header, 24)),
            program_header_offset,
            program_headers,
            segments: Vec::new(),
            interpreter: None,
        };
        for entry in table.as_chunks::<PROGRAM_HEADER_BYTES>().0 {
            let word = |at| u64::from_le_bytes(field(entry, at));
            let flags = u32::from_le_bytes(field(entry, 4));
            let (offset, address, file_size, memory_size) = (word(8), word(16), word(32), word(40));
            match u32::from_le_bytes(field(entry, 0)) {
                SEGMENT_LOAD => {
                    if file_size > memory_size || address.checked_add(memory_size).is_none() {
                        return Err(Errno::ENOEXEC);
                    }
                    elf.segments.push(Segment {
                        address,
                        offset,
                        file_size,
                        memory_size,
                        alignment: word(48),
                        read: flags & FLAG_READ != 0,
                        write: flags & FLAG_WRITE != 0,
                        execute: flags & FLAG_EXECUTE != 0,
                    });
                }
                SEGMENT_INTERPRETER => elf.interpreter = Some((offset, file_size)),
                _ => {}
            }
        }
        if elf.segments.is_empty() {
            return Err(Errno::ENOEXEC);
        }
        Ok(elf)
    }
}
