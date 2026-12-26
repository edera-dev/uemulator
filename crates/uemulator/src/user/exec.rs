//! Loading a program into a new address space, as `execve` does.

use super::address_space::{
    AddressSpace, Backing, LOWEST_ADDRESS, MapRequest, Protection, USER_END, page_up,
};
use super::context::Context;
use super::credentials::Credentials;
use super::elf::{Elf, PROGRAM_HEADER_BYTES};
use super::errno::Errno;
use super::file::OpenFile;
use super::host::{FileKind, OpenOptions};
use super::kernel::Kernel;
use super::memory::{Memory, PAGE_BYTES, PAGE_MASK};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;

pub(crate) const STACK_BYTES: u64 = 8 << 20;
const STACK_TOP: u64 = USER_END - PAGE_BYTES;
/// Two thirds up the address space, where Linux puts position-independent programs, which leaves
/// their heap room to grow.
const RELOCATABLE_BASE: u64 = 0x5555_5555_4000;
/// Linux allows a quarter of the stack for the strings and the pointers to them.
pub(crate) const MAX_ARGUMENT_BYTES: usize = STACK_BYTES as usize / 4;
const MAX_INTERPRETER_PATH: u64 = 4096;
/// How much of a script Linux reads for its first line.
const SCRIPT_LINE_BYTES: usize = 256;
/// Scripts whose interpreter is a script, and so on.
const MAX_SCRIPT_DEPTH: usize = 5;
const EXECUTE_PERMISSIONS: u16 = 0o111;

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
const AT_HWCAP: u64 = 16;
const AT_CLKTCK: u64 = 17;
const AT_SECURE: u64 = 23;
const AT_RANDOM: u64 = 25;
const AT_HWCAP2: u64 = 26;
const AT_EXECFN: u64 = 31;
const AT_MINSIGSTKSZ: u64 = 51;
/// RDFSBASE and its relatives work at CPL 3.
const HWCAP2_FSGSBASE: u64 = 1 << 1;
/// What Linux puts on the stack for a signal besides the extended state: `rt_sigframe` with its
/// alignment, and FP_XSTATE_MAGIC2.
const SIGNAL_FRAME_BYTES: u64 = 1024;
const CPUID_FEATURES: u32 = 1;
const CPUID_EXTENDED_STATE: u32 = 0xd;
pub(crate) const CLOCK_TICKS_PER_SECOND: u64 = 100;
const RANDOM_BYTES: usize = 16;

/// What `execve` is asked for.
pub(crate) struct ProgramRequest<'a> {
    /// Absolute.
    pub path: &'a [u8],
    /// The path as the caller gave it, which is what the program and a script's interpreter see.
    pub given_path: &'a [u8],
    pub arguments: &'a [Vec<u8>],
    pub environment: &'a [Vec<u8>],
    /// Where a script's interpreter is looked for if its path is relative.
    pub working_directory: &'a [u8],
    pub credentials: &'a Credentials,
}

/// What `execve` starts a program with.
pub(crate) struct Image {
    pub address_space: AddressSpace,
    pub context: Context,
    /// The file that runs: a script's interpreter, not the script.
    pub executable: Vec<u8>,
    /// Every argument with its terminating zero, as in `/proc/PID/cmdline`.
    pub command_line: Vec<u8>,
}

struct Loaded {
    /// What was added to the file's addresses.
    bias: u64,
    /// Page-aligned end of the highest segment.
    end: u64,
    entry: u64,
    program_headers: u64,
}

impl Kernel {
    /// Loads the program next to whatever is running; nothing changes if it fails. Paths are as
    /// the program names them, and symbolic links are followed.
    pub fn load_program(&mut self, request: &ProgramRequest) -> Result<Image, Errno> {
        let mut path = request.path.to_vec();
        let mut given_path = request.given_path.to_vec();
        // Linux gives a program without arguments an empty one: too many trust `argv[0]`.
        let mut arguments = if request.arguments.is_empty() {
            vec![Vec::new()]
        } else {
            request.arguments.to_vec()
        };
        let mut depth = 0;
        let file = loop {
            let file = self.open_program(&path)?;
            let Some(line) = script_line(&file)? else {
                break file;
            };
            depth += 1;
            if depth > MAX_SCRIPT_DEPTH {
                return Err(Errno::ELOOP);
            }
            let mut replaced = vec![line.interpreter.clone()];
            replaced.extend(line.argument);
            replaced.push(given_path);
            replaced.extend(arguments.into_iter().skip(1));
            arguments = replaced;
            path = absolute(request.working_directory, &line.interpreter);
            given_path = line.interpreter;
        };
        let mut address_space = AddressSpace::new(&mut self.memory).ok_or(Errno::ENOMEM)?;
        match self.load_into(&mut address_space, &file, &arguments, request) {
            Ok(context) => Ok(Image {
                address_space,
                context,
                executable: path,
                command_line: arguments
                    .iter()
                    .flat_map(|text| text.iter().copied().chain([0]))
                    .collect(),
            }),
            Err(errno) => {
                address_space.destroy(&mut self.memory);
                Err(errno)
            }
        }
    }

    fn open_program(&mut self, path: &[u8]) -> Result<Arc<OpenFile>, Errno> {
        let options = OpenOptions {
            read: true,
            ..Default::default()
        };
        // Before opening it: that has effects on some devices, and waits for a writer on a FIFO.
        let metadata = self.host.metadata(path, true)?;
        if metadata.kind != FileKind::Regular || metadata.permissions & EXECUTE_PERMISSIONS == 0 {
            return Err(Errno::EACCES);
        }
        Ok(OpenFile::new(
            Box::new(self.host.open(path, &options)?),
            path,
            0,
        ))
    }

    fn load_into(
        &mut self,
        space: &mut AddressSpace,
        file: &Arc<OpenFile>,
        arguments: &[Vec<u8>],
        request: &ProgramRequest,
    ) -> Result<Context, Errno> {
        let elf = parse_elf(file)?;
        let program = load_elf(&mut self.memory, space, file, &elf, RELOCATABLE_BASE)?;
        space.break_start = program.end;
        space.break_end = program.end;
        let mut entry = program.entry;
        let mut interpreter_base = 0;
        if let Some((offset, size)) = elf.interpreter {
            if size == 0 || size > MAX_INTERPRETER_PATH {
                return Err(Errno::ENOEXEC);
            }
            let mut interpreter = vec![0; size as usize];
            read_exact(file, &mut interpreter, offset)?;
            // The size counts the terminating zero.
            interpreter.pop();
            let file = self.open_program(&interpreter)?;
            let elf = parse_elf(&file)?;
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
        let cpu = &self.memory.cpu;
        let (_, _, _, features) = cpu.cpuid_leaf(CPUID_FEATURES, 0);
        let (_, state_bytes, _, _) = cpu.cpuid_leaf(CPUID_EXTENDED_STATE, 0);
        let Credentials { user, group, .. } = request.credentials;
        let is_secure = user.real != user.effective || group.real != group.effective;
        let vector = [
            (AT_PHDR, program.program_headers),
            (AT_PHENT, PROGRAM_HEADER_BYTES as u64),
            (AT_PHNUM, elf.program_headers as u64),
            (AT_PAGESZ, PAGE_BYTES),
            (AT_BASE, interpreter_base),
            (AT_FLAGS, 0),
            (AT_ENTRY, program.entry),
            (AT_UID, user.real as u64),
            (AT_EUID, user.effective as u64),
            (AT_GID, group.real as u64),
            (AT_EGID, group.effective as u64),
            (AT_HWCAP, features as u64),
            (AT_HWCAP2, HWCAP2_FSGSBASE),
            (AT_MINSIGSTKSZ, SIGNAL_FRAME_BYTES + state_bytes as u64),
            (AT_CLKTCK, CLOCK_TICKS_PER_SECOND),
            (AT_SECURE, is_secure as u64),
        ];
        let stack = build_stack(
            request.given_path,
            arguments,
            request.environment,
            &random,
            &vector,
        )?;
        let pointer = STACK_TOP - stack.len() as u64;
        space.write(&mut self.memory, pointer, &stack)?;
        let mut context = Context {
            rip: entry,
            ..Default::default()
        };
        context.gpr[crate::cpu::GPR_RSP] = pointer;
        Ok(context)
    }
}

pub(crate) fn absolute(directory: &[u8], path: &[u8]) -> Vec<u8> {
    if path.starts_with(b"/") {
        path.to_vec()
    } else {
        [directory, b"/", path].concat()
    }
}

fn parse_elf(file: &OpenFile) -> Result<Elf, Errno> {
    Elf::parse(|offset, buffer| read_exact(file, buffer, offset))
}

/// The first line of a script: `#!INTERPRETER [ARGUMENT]`.
struct ScriptLine {
    interpreter: Vec<u8>,
    /// All of the rest, spaces included.
    argument: Option<Vec<u8>>,
}

/// `None` if the file is not a script.
fn script_line(file: &OpenFile) -> Result<Option<ScriptLine>, Errno> {
    let mut start = [0; SCRIPT_LINE_BYTES];
    let mut length = 0;
    while length < start.len() {
        match file.object.read_at(&mut start[length..], length as u64)? {
            0 => break,
            count => length += count,
        }
    }
    let Some(rest) = start[..length].strip_prefix(b"#!") else {
        return Ok(None);
    };
    let is_blank = |byte: &u8| matches!(byte, b' ' | b'\t');
    let end = rest.iter().position(|&byte| byte == b'\n');
    let line = &rest[..end.unwrap_or(rest.len())];
    let line = &line[line.iter().take_while(|byte| is_blank(byte)).count()..];
    let name_length = line
        .iter()
        .position(|byte| is_blank(byte) || *byte == 0)
        .unwrap_or(line.len());
    // A name cut off by the end of what Linux reads must not run something else.
    let is_cut = end.is_none() && name_length == line.len() && length == start.len();
    if name_length == 0 || is_cut {
        return Err(Errno::ENOEXEC);
    }
    let argument = line[name_length..].split(|&byte| byte == 0).next();
    let argument = argument.unwrap_or_default().trim_ascii();
    Ok(Some(ScriptLine {
        interpreter: line[..name_length].to_vec(),
        argument: (!argument.is_empty()).then(|| argument.to_vec()),
    }))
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
fn build_stack(
    path: &[u8],
    arguments: &[Vec<u8>],
    environment: &[Vec<u8>],
    random: &[u8],
    auxiliary: &[(u64, u64)],
) -> Result<Vec<u8>, Errno> {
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
    let pointers = (arguments.len() + environment.len()).saturating_mul(8);
    if strings.len().saturating_add(pointers) > MAX_ARGUMENT_BYTES {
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
    Ok(stack)
}
