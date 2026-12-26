//! Loading a program into a new address space, as `execve` does.

use super::address_space::{
    AddressSpace, Backing, LOWEST_ADDRESS, MapRequest, Protection, USER_END, page_up,
};
use super::context::Context;
use super::elf::{Elf, PROGRAM_HEADER_BYTES};
use super::errno::Errno;
use super::file::OpenFile;
use super::kernel::Kernel;
use super::memory::{Memory, PAGE_BYTES, PAGE_MASK};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;

const STACK_BYTES: u64 = 8 << 20;
pub(crate) const STACK_TOP: u64 = USER_END - PAGE_BYTES;
/// Two thirds up the address space, where Linux puts position-independent programs, which leaves
/// their heap room to grow.
const RELOCATABLE_BASE: u64 = 0x5555_5555_4000;
/// Linux allows a quarter of the stack for the strings.
const MAX_ARGUMENT_BYTES: usize = STACK_BYTES as usize / 4;
const MAX_INTERPRETER_PATH: u64 = 4096;

const AT_NULL: u64 = 0;
const AT_PHDR: u64 = 3;
const AT_PHENT: u64 = 4;
const AT_PHNUM: u64 = 5;
const AT_PAGESZ: u64 = 6;
const AT_BASE: u64 = 7;
const AT_FLAGS: u64 = 8;
const AT_ENTRY: u64 = 9;
const AT_UID: u64 = 11;
const AT_EUID: u64 = 12;
const AT_GID: u64 = 13;
const AT_EGID: u64 = 14;
const AT_PLATFORM: u64 = 15;
const AT_CLKTCK: u64 = 17;
const AT_SECURE: u64 = 23;
const AT_RANDOM: u64 = 25;
const AT_EXECFN: u64 = 31;
pub(crate) const CLOCK_TICKS_PER_SECOND: u64 = 100;
const RANDOM_BYTES: usize = 16;

/// What `execve` starts a program with.
pub(crate) struct Image {
    pub address_space: AddressSpace,
    pub context: Context,
}

/// The identity a program sees everywhere. TODO: from the host.
pub(crate) const USER_ID: u32 = 0;
pub(crate) const GROUP_ID: u32 = 0;

struct Loaded {
    /// What was added to the file's addresses.
    bias: u64,
    /// Page-aligned end of the highest segment.
    end: u64,
    entry: u64,
    program_headers: u64,
}

impl Kernel {
    /// `path` as the program would name it; symbolic links are followed. TODO(exec): `#!` scripts.
    pub fn load_program(
        &mut self,
        path: &[u8],
        arguments: &[Vec<u8>],
        environment: &[Vec<u8>],
    ) -> Result<Image, Errno> {
        let mut address_space = AddressSpace::new(&mut self.memory).ok_or(Errno::ENOMEM)?;
        match self.load_into(&mut address_space, path, arguments, environment) {
            Ok(context) => Ok(Image {
                address_space,
                context,
            }),
            Err(errno) => {
                address_space.destroy(&mut self.memory);
                Err(errno)
            }
        }
    }

    fn open_program(&mut self, path: &[u8]) -> Result<(Arc<OpenFile>, Elf), Errno> {
        let file = self.open_executable(path)?;
        let elf = Elf::parse(|offset, buffer| read_exact(&file, buffer, offset))?;
        Ok((file, elf))
    }

    fn load_into(
        &mut self,
        space: &mut AddressSpace,
        path: &[u8],
        arguments: &[Vec<u8>],
        environment: &[Vec<u8>],
    ) -> Result<Context, Errno> {
        let (file, elf) = self.open_program(path)?;
        let program = load_elf(&mut self.memory, space, &file, &elf, RELOCATABLE_BASE)?;
        space.break_start = program.end;
        space.break_end = program.end;
        let mut entry = program.entry;
        let mut interpreter_base = 0;
        if let Some((offset, size)) = elf.interpreter {
            if size == 0 || size > MAX_INTERPRETER_PATH {
                return Err(Errno::ENOEXEC);
            }
            let mut interpreter = vec![0; size as usize];
            read_exact(&file, &mut interpreter, offset)?;
            // The size counts the terminating zero.
            interpreter.pop();
            let (file, elf) = self.open_program(&interpreter)?;
            let end = elf.segments.iter().map(|s| s.address + s.memory_size).max();
            let length = page_up(end.unwrap_or(0)).ok_or(Errno::ENOEXEC)?;
            let base = space.find_free(length).ok_or(Errno::ENOMEM)?;
            let loaded = load_elf(&mut self.memory, space, &file, &elf, base)?;
            entry = loaded.entry;
            interpreter_base = loaded.bias;
        }
        space.map(
            &mut self.memory,
            MapRequest {
                address: STACK_TOP - STACK_BYTES,
                fixed: true,
                length: STACK_BYTES,
                protection: Protection::READ_WRITE,
                shared: false,
                backing: Backing::Anonymous,
            },
        )?;
        let mut random = [0; RANDOM_BYTES];
        self.host.random(&mut random);
        let vector = [
            (AT_PHDR, program.program_headers),
            (AT_PHENT, PROGRAM_HEADER_BYTES as u64),
            (AT_PHNUM, elf.program_headers as u64),
            (AT_PAGESZ, PAGE_BYTES),
            (AT_BASE, interpreter_base),
            (AT_FLAGS, 0),
            (AT_ENTRY, program.entry),
            (AT_UID, USER_ID as u64),
            (AT_EUID, USER_ID as u64),
            (AT_GID, GROUP_ID as u64),
            (AT_EGID, GROUP_ID as u64),
            (AT_CLKTCK, CLOCK_TICKS_PER_SECOND),
            (AT_SECURE, 0),
        ];
        let (stack, strings) = build_stack(path, arguments, environment, &random, &vector)?;
        let pointer = STACK_TOP - stack.len() as u64;
        let bytes =
            |strings: &[Vec<u8>]| -> u64 { strings.iter().map(|text| text.len() as u64 + 1).sum() };
        space.arguments = strings..strings + bytes(arguments);
        space.environment = space.arguments.end..space.arguments.end + bytes(environment);
        space.write(&mut self.memory, pointer, &stack)?;
        let mut context = Context {
            rip: entry,
            ..Default::default()
        };
        context.gpr[crate::cpu::GPR_RSP] = pointer;
        Ok(context)
    }
}

fn read_exact(file: &OpenFile, buffer: &mut [u8], offset: u64) -> Result<(), Errno> {
    let mut done = 0;
    while done < buffer.len() {
        match file
            .object
            .read_at(&mut buffer[done..], offset + done as u64)?
        {
            0 => return Err(Errno::ENOEXEC),
            count => done += count,
        }
    }
    Ok(())
}

/// Maps the segments, a relocatable file's from `base` on.
fn load_elf(
    memory: &mut Memory,
    space: &mut AddressSpace,
    file: &Arc<OpenFile>,
    elf: &Elf,
    base: u64,
) -> Result<Loaded, Errno> {
    let lowest = elf.segments.iter().map(|s| s.address).min().unwrap_or(0) & !PAGE_MASK;
    let bias = if elf.relocatable {
        base.wrapping_sub(lowest)
    } else {
        0
    };
    let mut loaded = Loaded {
        bias,
        end: 0,
        entry: elf.entry.wrapping_add(bias),
        program_headers: 0,
    };
    for segment in &elf.segments {
        let address = segment.address.wrapping_add(bias);
        let skew = address & PAGE_MASK;
        if skew != segment.offset & PAGE_MASK {
            return Err(Errno::ENOEXEC);
        }
        let start = address - skew;
        if start < LOWEST_ADDRESS {
            return Err(Errno::EPERM);
        }
        let protection = Protection {
            read: segment.read,
            write: segment.write,
            execute: segment.execute,
        };
        let file_end = address + segment.file_size;
        let file_page_end = page_up(file_end).ok_or(Errno::ENOEXEC)?;
        let memory_end = page_up(address + segment.memory_size).ok_or(Errno::ENOEXEC)?;
        if segment.file_size > 0 {
            space.map(
                memory,
                MapRequest {
                    address: start,
                    fixed: true,
                    length: file_page_end - start,
                    protection,
                    shared: false,
                    backing: Backing::File {
                        file: file.clone(),
                        offset: segment.offset - skew,
                    },
                },
            )?;
        }
        let zero_start = if segment.file_size > 0 {
            file_page_end
        } else {
            start
        };
        if memory_end > zero_start {
            space.map(
                memory,
                MapRequest {
                    address: zero_start,
                    fixed: true,
                    length: memory_end - zero_start,
                    protection,
                    shared: false,
                    backing: Backing::Anonymous,
                },
            )?;
        }
        // The rest of the last file page belongs to .bss.
        if segment.memory_size > segment.file_size
            && segment.write
            && file_page_end > file_end
            && segment.file_size > 0
        {
            let zeros = vec![0; (file_page_end - file_end) as usize];
            space.write(memory, file_end, &zeros)?;
        }
        if (segment.offset..segment.offset + segment.file_size).contains(&elf.program_header_offset)
        {
            loaded.program_headers = address + (elf.program_header_offset - segment.offset);
        }
        loaded.end = loaded.end.max(memory_end);
    }
    Ok(loaded)
}

/// The bytes that end at `STACK_TOP`: argc, the pointer arrays, the auxiliary vector, and the
/// strings they point at. Its first byte is 16-byte aligned, as the ABI wants `rsp` at the entry.
/// With it comes the address of the strings: the arguments', then the environment's.
fn build_stack(
    path: &[u8],
    arguments: &[Vec<u8>],
    environment: &[Vec<u8>],
    random: &[u8],
    auxiliary: &[(u64, u64)],
) -> Result<(Vec<u8>, u64), Errno> {
    const STACK_ALIGNMENT: usize = 16;
    let mut strings: Vec<u8> = Vec::new();
    let mut place = |bytes: &[u8]| {
        let at = strings.len() as u64;
        strings.extend_from_slice(bytes);
        strings.push(0);
        at
    };
    let argument_offsets: Vec<u64> = arguments.iter().map(|text| place(text)).collect();
    let environment_offsets: Vec<u64> = environment.iter().map(|text| place(text)).collect();
    let path_offset = place(path);
    let platform_offset = place(b"x86_64");
    let random_offset = place(random);
    if strings.len() > MAX_ARGUMENT_BYTES {
        return Err(Errno::E2BIG);
    }
    let auxiliary_words = 2 * (auxiliary.len() + 4);
    let words = 1 + arguments.len() + 1 + environment.len() + 1 + auxiliary_words;
    let total = (words * 8 + strings.len()).next_multiple_of(STACK_ALIGNMENT);
    let strings_at = STACK_TOP - strings.len() as u64;
    let mut stack = Vec::with_capacity(total);
    let mut push = |word: u64| stack.extend_from_slice(&word.to_le_bytes());
    push(arguments.len() as u64);
    argument_offsets.iter().for_each(|at| push(strings_at + at));
    push(0);
    environment_offsets
        .iter()
        .for_each(|at| push(strings_at + at));
    push(0);
    for &(kind, value) in auxiliary {
        push(kind);
        push(value);
    }
    for (kind, value) in [
        (AT_RANDOM, strings_at + random_offset),
        (AT_EXECFN, strings_at + path_offset),
        (AT_PLATFORM, strings_at + platform_offset),
        (AT_NULL, 0),
    ] {
        push(kind);
        push(value);
    }
    stack.resize(total - strings.len(), 0);
    stack.extend_from_slice(&strings);
    Ok((stack, strings_at))
}
