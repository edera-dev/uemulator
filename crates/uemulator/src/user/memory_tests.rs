//! The memory manager against a simple model, and what programs see of it.

use super::address_space::{
    Access, AccessFault, AddressSpace, Backing, Destination, MapRequest, OnFork, Protection,
    USER_END,
};
use super::errno::Errno;
use super::file::{O_RDWR, OpenFile};
use super::host::{OpenOptions, UserHost};
use super::memory::{Memory, PAGE_BYTES, PAGE_MASK};
use super::memory_file::MemoryFile;
use super::testkit::MemoryHost;
use crate::cpu::{Cpu, Exception};
use crate::ram::GuestRam;
use crate::sync::Arc;

const VECTOR_PAGE_FAULT: u8 = 14;
const NONE: Protection = Protection {
    read: false,
    write: false,
    execute: false,
};
const READ: Protection = Protection {
    read: true,
    write: false,
    execute: false,
};
const READ_WRITE: Protection = Protection::READ_WRITE;
const READ_EXECUTE: Protection = Protection {
    read: true,
    write: false,
    execute: true,
};
const ALL: Protection = Protection {
    read: true,
    write: true,
    execute: true,
};

fn memory_of(mib: usize) -> Memory {
    let ram = GuestRam::zeroed(mib << 20).unwrap();
    let mut cpu = Box::new(Cpu::new(
        ram,
        Default::default(),
        Default::default(),
        Default::default(),
        None,
        Default::default(),
    ));
    cpu.enter_hosted_user_mode();
    Memory::new(cpu)
}

/// Opened anew each time, as the same file.
fn open(host: &mut MemoryHost, path: &str) -> Arc<OpenFile> {
    let options = OpenOptions::default();
    let object = host.open(path.as_bytes(), &options).unwrap();
    OpenFile::new(Box::new(object), path.as_bytes(), O_RDWR)
}

fn request(address: u64, pages: u64, protection: Protection) -> MapRequest {
    MapRequest {
        address,
        fixed: true,
        length: pages * PAGE_BYTES,
        protection,
        shared: false,
        backing: Backing::Anonymous,
    }
}

fn file_request(
    address: u64,
    pages: u64,
    protection: Protection,
    shared: bool,
    file: &Arc<OpenFile>,
    first: u64,
) -> MapRequest {
    MapRequest {
        shared,
        backing: Backing::File {
            file: file.clone(),
            offset: first * PAGE_BYTES,
        },
        ..request(address, pages, protection)
    }
}

fn read_byte(space: &mut AddressSpace, memory: &mut Memory, address: u64) -> Result<u8, Errno> {
    let mut byte = [0];
    space.read(memory, address, &mut byte).map(|()| byte[0])
}

struct Random(u64);

impl Random {
    fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % limit
    }
}

mod model {
    use super::*;

    const BASE: u64 = 0x1234_5670_0000;
    const PAGES: usize = 40;
    const FILE_PAGES: usize = 24;
    const FILES: usize = 3;
    /// The one byte of each page that is looked at.
    const BYTE: u64 = 17;

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Source {
        Zero,
        Private { file: usize, page: usize },
        Shared { file: usize, page: usize },
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Page {
        protection: Protection,
        source: Source,
        /// What a private page has instead of what its source has.
        own: Option<u8>,
    }

    struct Process {
        space: AddressSpace,
        pages: Vec<Option<Page>>,
    }

    struct World {
        memory: Memory,
        random: Random,
        files: Vec<Arc<OpenFile>>,
        contents: Vec<Vec<u8>>,
        processes: Vec<Process>,
    }

    fn address(page: usize) -> u64 {
        BASE + page as u64 * PAGE_BYTES
    }

    impl World {
        fn new(seed: u64) -> World {
            let mut memory = memory_of(8);
            let mut host = MemoryHost::default();
            let mut files = Vec::new();
            let mut contents = Vec::new();
            for number in 0..FILES {
                let bytes: Vec<u8> = (0..FILE_PAGES)
                    .map(|page| (page * 5 + number) as u8)
                    .collect();
                let mut data = vec![0; FILE_PAGES * PAGE_BYTES as usize];
                for (page, &byte) in bytes.iter().enumerate() {
                    data[page * PAGE_BYTES as usize + BYTE as usize] = byte;
                }
                if number + 1 < FILES {
                    host.add_file(&format!("/file{number}"), &data);
                    files.push(open(&mut host, &format!("/file{number}")));
                } else {
                    let object = MemoryFile::new(1, 0, FILE_PAGES, true);
                    let file = OpenFile::new(Box::new(object), b"memory", O_RDWR);
                    file.set_identity(memory.cache.new_unique());
                    assert_eq!(file.object.write_at(&data, 0), Ok(data.len()));
                    files.push(file);
                }
                contents.push(bytes);
            }
            let space = AddressSpace::new(&mut memory).unwrap();
            World {
                memory,
                random: Random(seed),
                files,
                contents,
                processes: vec![Process {
                    space,
                    pages: vec![None; PAGES],
                }],
            }
        }

        fn range(&mut self) -> (usize, usize) {
            let start = self.random.below(PAGES as u64) as usize;
            let longest = (PAGES - start).min(12) as u64;
            (start, 1 + self.random.below(longest) as usize)
        }

        fn protection(&mut self) -> Protection {
            [NONE, READ, READ_WRITE, READ_WRITE, READ_EXECUTE, ALL][self.random.below(6) as usize]
        }

        /// An access as the program's: through the CPU and its TLB, touching on a page fault.
        fn access(&mut self, process: usize, page: usize, access: Access, value: u8) -> Option<u8> {
            let linear = address(page) + BYTE;
            let space = &mut self.processes[process].space;
            let memory = &mut self.memory;
            memory.cpu.switch_page_tables(space.root);
            for _ in 0..3 {
                let result = match access {
                    Access::Read => memory.cpu.read(linear, 1),
                    Access::Write => memory.cpu.write(linear, 1, value as u64).map(|()| 0),
                    Access::Execute => {
                        memory.cpu.rip = linear;
                        memory.cpu.fetch_decode().map(|_| 0)
                    }
                };
                match result {
                    Ok(value) => return Some(value as u8),
                    Err(Exception::Fault {
                        vector: VECTOR_PAGE_FAULT,
                        ..
                    }) => match space.touch(memory, memory.cpu.cr2, access) {
                        Ok(_) => {}
                        Err(AccessFault::Unmapped | AccessFault::Forbidden) => return None,
                        Err(other) => panic!("{other:?}"),
                    },
                    // The byte is not an instruction, but it was fetched.
                    Err(_) if access == Access::Execute => return Some(0),
                    Err(other) => panic!("{other:?}"),
                }
            }
            panic!("the access faults for ever");
        }

        fn value(&self, page: Page) -> u8 {
            page.own.unwrap_or(match page.source {
                Source::Zero => 0,
                Source::Private { file, page } | Source::Shared { file, page } => {
                    self.contents[file][page]
                }
            })
        }

        fn step(&mut self) {
            let process = self.random.below(self.processes.len() as u64) as usize;
            let (start, length) = self.range();
            let bytes = length as u64 * PAGE_BYTES;
            let end = start + length;
            let at = address(start);
            let byte = self.random.below(256) as u8;
            let action = self.random.below(100);
            let count = self.processes.len();
            let Process { space, pages } = &mut self.processes[process];
            let memory = &mut self.memory;
            match action {
                0..=7 => {
                    let protection = self.protection();
                    let Process { space, pages } = &mut self.processes[process];
                    let request = request(at, length as u64, protection);
                    assert_eq!(space.map(&mut self.memory, request), Ok(at));
                    pages[start..end].fill(Some(Page {
                        protection,
                        source: Source::Zero,
                        own: None,
                    }));
                }
                8..=17 => {
                    let protection = self.protection();
                    let file = self.random.below(FILES as u64) as usize;
                    let first = self.random.below((FILE_PAGES - length) as u64) as usize;
                    let shared = self.random.below(2) == 0;
                    let Process { space, pages } = &mut self.processes[process];
                    let request = file_request(
                        at,
                        length as u64,
                        protection,
                        shared,
                        &self.files[file],
                        first as u64,
                    );
                    assert_eq!(space.map(&mut self.memory, request), Ok(at));
                    for (index, page) in pages[start..end].iter_mut().enumerate() {
                        let page_number = first + index;
                        *page = Some(Page {
                            protection,
                            source: if shared {
                                Source::Shared {
                                    file,
                                    page: page_number,
                                }
                            } else {
                                Source::Private {
                                    file,
                                    page: page_number,
                                }
                            },
                            own: None,
                        });
                    }
                }
                18..=22 => {
                    assert_eq!(space.unmap(memory, at, bytes), Ok(()));
                    pages[start..end].fill(None);
                }
                23..=32 => {
                    let protection = self.protection();
                    let Process { space, pages } = &mut self.processes[process];
                    let result = space.protect(&mut self.memory, at, bytes, protection, false);
                    let filled = pages[start..end].iter().take_while(|page| page.is_some());
                    let filled = filled.count();
                    assert_eq!(result.is_ok(), filled == length);
                    for page in pages[start..start + filled].iter_mut().flatten() {
                        page.protection = protection;
                    }
                }
                33..=36 => {
                    let result = space.discard(memory, at, at + bytes, false);
                    let range = &mut pages[start..end];
                    assert_eq!(result.is_ok(), range.iter().all(Option::is_some));
                    range.iter_mut().flatten().for_each(|page| page.own = None);
                }
                37..=43 => self.move_pages(process, start, length),
                44..=46 => {
                    let result = space.sync(memory, at, at + bytes, true);
                    assert_eq!(
                        result.is_ok(),
                        pages[start..end].iter().all(Option::is_some)
                    );
                }
                47..=51 => {
                    let file = self.random.below(FILES as u64) as usize;
                    let page = self.random.below(FILE_PAGES as u64) as usize;
                    let offset = page as u64 * PAGE_BYTES + BYTE;
                    let file_object = self.files[file].clone();
                    assert_eq!(file_object.object.write_at(&[byte], offset), Ok(1));
                    self.memory.after_file_write(&file_object, offset, &[byte]);
                    self.contents[file][page] = byte;
                }
                52..=55 => {
                    let file = self.random.below(FILES as u64) as usize;
                    let page = self.random.below(FILE_PAGES as u64) as usize;
                    self.check_file(file, page);
                }
                56 | 57 if count < 3 => {
                    let parent = &mut self.processes[process];
                    let child = Process {
                        space: parent.space.duplicate(&mut self.memory).unwrap(),
                        pages: parent.pages.clone(),
                    };
                    self.processes.push(child);
                }
                58 if count > 1 => {
                    let mut gone = self.processes.swap_remove(process);
                    gone.space.destroy(&mut self.memory);
                }
                59 => {
                    self.memory.reclaim();
                }
                60..=78 => {
                    let allowed = pages[start].is_some_and(|page| page.protection.write);
                    let written = self.access(process, start, Access::Write, byte);
                    assert_eq!(written.is_some(), allowed);
                    if let Some(page) = &mut self.processes[process].pages[start]
                        && allowed
                    {
                        match page.source {
                            Source::Shared { file, page } => self.contents[file][page] = byte,
                            _ => page.own = Some(byte),
                        }
                    }
                }
                79..=82 => {
                    let allowed = pages[start].is_some_and(|page| page.protection.execute);
                    let fetched = self.access(process, start, Access::Execute, 0);
                    assert_eq!(fetched.is_some(), allowed);
                }
                _ => self.check_page(process, start),
            }
        }

        fn move_pages(&mut self, process: usize, start: usize, length: usize) {
            let new_length = 1 + self.random.below(12) as usize;
            let target = self.random.below((PAGES - new_length) as u64) as usize;
            let (end, new_end) = (start + length, target + new_length);
            let Process { space, pages } = &mut self.processes[process];
            let result = space.remap(
                &mut self.memory,
                address(start),
                length as u64 * PAGE_BYTES,
                new_length as u64 * PAGE_BYTES,
                Destination::At(address(target)),
                false,
            );
            if start < new_end && target < end {
                assert_eq!(result, Err(Errno::EINVAL));
                return;
            }
            let is_one_area = pages[start].is_some()
                && pages[start..end].windows(2).all(|pair| {
                    let (Some(one), Some(next)) = (pair[0], pair[1]) else {
                        return false;
                    };
                    one.protection == next.protection && follows(one.source) == next.source
                });
            if !is_one_area {
                assert_eq!(result, Err(Errno::EFAULT));
                return;
            }
            assert_eq!(result, Ok(address(target)));
            let mut moved: Vec<Option<Page>> = pages[start..end].to_vec();
            pages[start..end].fill(None);
            while moved.len() < new_length {
                let last = moved[moved.len() - 1].unwrap();
                moved.push(Some(Page {
                    source: follows(last.source),
                    own: None,
                    ..last
                }));
            }
            for (offset, page) in moved.into_iter().take(new_length).enumerate() {
                pages[target + offset] = page;
                // Growing went past the end of the file, where the model has nothing.
                if let Some(Page {
                    source: Source::Shared { page, .. } | Source::Private { page, .. },
                    ..
                }) = page
                    && page >= FILE_PAGES
                {
                    let at = address(target + offset);
                    space.unmap(&mut self.memory, at, PAGE_BYTES).unwrap();
                    pages[target + offset] = None;
                }
            }
        }

        fn check_page(&mut self, process: usize, page: usize) {
            let model = self.processes[process].pages[page];
            let expected = model
                .filter(|page| page.protection.accessible())
                .map(|page| self.value(page));
            let read = self.access(process, page, Access::Read, 0);
            assert_eq!(read, expected, "process {process}, page {page}: {model:?}");
        }

        fn check_file(&mut self, file: usize, page: usize) {
            let offset = page as u64 * PAGE_BYTES + BYTE;
            let object = self.files[file].clone();
            self.memory.before_file_read(&object, offset, 1);
            let mut byte = [0];
            assert_eq!(object.object.read_at(&mut byte, offset), Ok(1));
            assert_eq!(
                byte[0], self.contents[file][page],
                "file {file}, page {page}"
            );
        }

        fn check(&mut self) {
            for process in 0..self.processes.len() {
                check_structure(&self.processes[process].space);
                for page in 0..PAGES {
                    self.check_page(process, page);
                }
            }
        }
    }

    fn follows(source: Source) -> Source {
        match source {
            Source::Zero => Source::Zero,
            Source::Private { file, page } => Source::Private {
                file,
                page: page + 1,
            },
            Source::Shared { file, page } => Source::Shared {
                file,
                page: page + 1,
            },
        }
    }

    /// Areas are ordered and as few as they can be, and the free ranges are what they leave.
    fn check_structure(space: &AddressSpace) {
        let mut previous: Option<(u64, &super::super::address_space::Area)> = None;
        for (&start, area) in &space.areas {
            assert!(start < area.end && (start | area.end) & PAGE_MASK == 0);
            if let Some((at, before)) = previous {
                assert!(before.end <= start);
                assert!(before.end < start || !before.continues_in(at, area));
            }
            previous = Some((start, area));
        }
        let mut free = Vec::new();
        let mut covered = super::super::address_space::LOWEST_ADDRESS;
        for (&start, area) in &space.areas {
            if covered < start {
                free.push((covered, start));
            }
            covered = area.end;
        }
        free.push((covered, USER_END));
        assert_eq!(space.free_ranges(), free);
        for length in [1, 2, 3, 5, 8, 13].map(|pages| pages * PAGE_BYTES) {
            let top = BASE + PAGES as u64 * PAGE_BYTES;
            let expected = free
                .iter()
                .rev()
                .find(|&&(start, end)| start < top && end.min(top) - start >= length)
                .map(|&(_, end)| end.min(top) - length);
            assert_eq!(space.highest_free_below(length, top), expected);
        }
    }

    #[test]
    fn random_mappings_behave_like_the_model() {
        const SEEDS: u64 = 24;
        const STEPS: usize = 1500;
        const CHECK_EVERY: usize = 50;
        for seed in 1..=SEEDS {
            let mut world = World::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            for step in 0..STEPS {
                world.step();
                if step % CHECK_EVERY == 0 {
                    world.check();
                }
            }
            world.check();
            while let Some(mut process) = world.processes.pop() {
                process.space.destroy(&mut world.memory);
            }
            for file in 0..FILES {
                for page in 0..FILE_PAGES {
                    // Without asking for it: the last mapping wrote back.
                    let offset = page as u64 * PAGE_BYTES + BYTE;
                    let mut byte = [0];
                    let object = &world.files[file].object;
                    assert_eq!(object.read_at(&mut byte, offset), Ok(1));
                    assert_eq!(byte[0], world.contents[file][page]);
                }
            }
            world.memory.reclaim();
            assert_eq!(world.memory.used(), 0, "seed {seed}");
        }
    }
}

const BASE: u64 = 0x5000_0000;

#[test]
fn processes_share_a_files_pages_until_one_writes() {
    let mut memory = memory_of(8);
    let mut host = MemoryHost::default();
    host.add_file("/library", &[7; 2 * PAGE_BYTES as usize]);
    let mut spaces = [0; 2].map(|_| AddressSpace::new(&mut memory).unwrap());
    for space in &mut spaces {
        let file = open(&mut host, "/library");
        let request = file_request(BASE, 2, READ_WRITE, false, &file, 0);
        space.map(&mut memory, request).unwrap();
    }
    let [one, other] = &mut spaces;
    let frame = one.touch(&mut memory, BASE, Access::Read).unwrap();
    assert_eq!(other.touch(&mut memory, BASE, Access::Read), Ok(frame));
    one.write(&mut memory, BASE, &[1]).unwrap();
    assert_eq!(read_byte(one, &mut memory, BASE), Ok(1));
    assert_eq!(read_byte(other, &mut memory, BASE), Ok(7));
    // A third one, after both are gone, still finds it.
    one.destroy(&mut memory);
    other.destroy(&mut memory);
    let mut third = AddressSpace::new(&mut memory).unwrap();
    let file = open(&mut host, "/library");
    let request = file_request(BASE, 2, READ, false, &file, 0);
    third.map(&mut memory, request).unwrap();
    assert_eq!(third.touch(&mut memory, BASE, Access::Read), Ok(frame));
}

#[test]
fn a_file_that_changed_on_the_host_is_read_again_when_it_is_mapped() {
    let mut memory = memory_of(8);
    let mut host = MemoryHost::default();
    host.add_file("/file", &[1; 4096]);
    let mut space = AddressSpace::new(&mut memory).unwrap();
    let file = open(&mut host, "/file");
    space
        .map(&mut memory, file_request(BASE, 1, READ, false, &file, 0))
        .unwrap();
    assert_eq!(read_byte(&mut space, &mut memory, BASE), Ok(1));
    // Longer as well, which is all the test's host says about a change.
    host.files.lock().unwrap()[b"/file".as_slice()]
        .lock()
        .unwrap()
        .splice(.., [2; 5000]);
    let second = BASE + PAGE_BYTES;
    space
        .map(&mut memory, file_request(second, 1, READ, false, &file, 0))
        .unwrap();
    assert_eq!(read_byte(&mut space, &mut memory, second), Ok(2));
    assert_eq!(read_byte(&mut space, &mut memory, BASE), Ok(2));
}

#[test]
fn shared_memory_is_shared_over_fork_even_where_it_was_not_touched() {
    let mut memory = memory_of(8);
    let object = MemoryFile::new(1, 4 * PAGE_BYTES, 4, false);
    let file = OpenFile::new(Box::new(object), b"shared", O_RDWR);
    file.set_identity(memory.cache.new_unique());
    let mut parent = AddressSpace::new(&mut memory).unwrap();
    let request = file_request(BASE, 4, READ_WRITE, true, &file, 0);
    parent.map(&mut memory, request).unwrap();
    drop(file);
    parent.write(&mut memory, BASE, &[1]).unwrap();
    let mut child = parent.duplicate(&mut memory).unwrap();
    child.write(&mut memory, BASE, &[2]).unwrap();
    child.write(&mut memory, BASE + PAGE_BYTES, &[3]).unwrap();
    assert_eq!(read_byte(&mut parent, &mut memory, BASE), Ok(2));
    child.destroy(&mut memory);
    let second = BASE + PAGE_BYTES;
    assert_eq!(read_byte(&mut parent, &mut memory, second), Ok(3));
    parent.destroy(&mut memory);
    // Not even the page cache has it.
    assert_eq!(memory.used(), 0);
}

#[test]
fn a_child_gets_what_madvise_said() {
    let mut memory = memory_of(8);
    let mut parent = AddressSpace::new(&mut memory).unwrap();
    parent
        .map(&mut memory, request(BASE, 3, READ_WRITE))
        .unwrap();
    let [second, third] = [1, 2].map(|page| BASE + page * PAGE_BYTES);
    for page in [BASE, second, third] {
        parent.write(&mut memory, page, &[9]).unwrap();
    }
    parent.set_on_fork(second, third, OnFork::Zeros).unwrap();
    parent
        .set_on_fork(third, third + PAGE_BYTES, OnFork::Nothing)
        .unwrap();
    let mut child = parent.duplicate(&mut memory).unwrap();
    assert_eq!(read_byte(&mut child, &mut memory, BASE), Ok(9));
    assert_eq!(read_byte(&mut child, &mut memory, second), Ok(0));
    assert_eq!(
        read_byte(&mut child, &mut memory, third),
        Err(Errno::EFAULT)
    );
    assert_eq!(read_byte(&mut parent, &mut memory, second), Ok(9));
    parent
        .set_on_fork(BASE, third + PAGE_BYTES, OnFork::Copy)
        .unwrap();
    assert_eq!(parent.areas.len(), 1);
}

#[test]
fn running_out_of_memory_is_an_error_and_leaks_nothing() {
    let mut memory = memory_of(1);
    let mut host = MemoryHost::default();
    host.add_file("/file", &[7; 64 * PAGE_BYTES as usize]);
    let file = open(&mut host, "/file");
    let mut space = AddressSpace::new(&mut memory).unwrap();
    let file_at = BASE - 64 * PAGE_BYTES;
    space
        .map(
            &mut memory,
            file_request(file_at, 64, READ, false, &file, 0),
        )
        .unwrap();
    space
        .map(&mut memory, request(BASE, 1024, READ_WRITE))
        .unwrap();
    assert_eq!(read_byte(&mut space, &mut memory, file_at), Ok(7));
    let cached = memory.used();
    let mut touched = 0;
    let fault = loop {
        let at = BASE + touched * PAGE_BYTES;
        match space.touch(&mut memory, at, Access::Write) {
            Ok(_) => touched += 1,
            Err(fault) => break fault,
        }
    };
    assert_eq!(fault, AccessFault::OutOfMemory);
    // All but the unused first page, another page table, and what the file has mapped.
    assert_eq!(touched as usize, 256 - 2 - cached);
    assert!(space.duplicate(&mut memory).is_none());
    let far = file_at + 40 * PAGE_BYTES;
    let read = space.touch(&mut memory, far, Access::Read);
    assert_eq!(read, Err(AccessFault::OutOfMemory));
    // One page is enough to go on, without its neighbours.
    space.unmap(&mut memory, BASE, PAGE_BYTES).unwrap();
    assert_eq!(read_byte(&mut space, &mut memory, far), Ok(7));
    space.destroy(&mut memory);
    memory.reclaim();
    assert_eq!(memory.used(), 0);
}

#[test]
fn huge_reservations_cost_nothing() {
    const TEBIBYTE: u64 = 1 << 40;
    let mut memory = memory_of(1);
    let mut space = AddressSpace::new(&mut memory).unwrap();
    let start = space
        .map(
            &mut memory,
            MapRequest {
                fixed: false,
                length: 32 * TEBIBYTE,
                ..request(0, 0, READ_WRITE)
            },
        )
        .unwrap();
    space.write(&mut memory, start + TEBIBYTE, &[1]).unwrap();
    space
        .protect(&mut memory, start, 32 * TEBIBYTE, NONE, false)
        .unwrap();
    space
        .protect(&mut memory, start, 32 * TEBIBYTE, READ, false)
        .unwrap();
    assert_eq!(read_byte(&mut space, &mut memory, start + TEBIBYTE), Ok(1));
    space.unmap(&mut memory, start, 32 * TEBIBYTE).unwrap();
    // The root is left, and not one table under it.
    assert_eq!(memory.used(), 1);
}

#[test]
fn a_stack_grows_to_its_limit_and_not_into_what_is_below() {
    let mut memory = memory_of(1);
    let mut space = AddressSpace::new(&mut memory).unwrap();
    let grown = |space: &mut AddressSpace| space.areas.first_key_value().map(|(&start, _)| start);
    space
        .map(&mut memory, request(BASE, 1, READ_WRITE))
        .unwrap();
    space.set_grows_down(BASE);
    let end = BASE + PAGE_BYTES;
    let lowest = end - space.limits.stack;
    let mut touch = |space: &mut AddressSpace, at| space.touch(&mut memory, at, Access::Write);
    assert!(touch(&mut space, BASE - 100_000).is_ok());
    assert_eq!(grown(&mut space), Some((BASE - 100_000) & !PAGE_MASK));
    assert!(touch(&mut space, lowest).is_ok());
    assert_eq!(touch(&mut space, lowest - 1), Err(AccessFault::Unmapped));

    let mut space = AddressSpace::new(&mut memory).unwrap();
    let below = BASE - 300 * PAGE_BYTES;
    space
        .map(&mut memory, request(BASE, 1, READ_WRITE))
        .unwrap();
    space.set_grows_down(BASE);
    space.map(&mut memory, request(below, 1, READ)).unwrap();
    let mut touch = |space: &mut AddressSpace, at| space.touch(&mut memory, at, Access::Write);
    assert!(touch(&mut space, below + 257 * PAGE_BYTES).is_ok());
    let too_far = touch(&mut space, below + 256 * PAGE_BYTES);
    assert_eq!(too_far, Err(AccessFault::Unmapped));
}

#[test]
fn addresses_above_the_programs_half_are_nobodys() {
    let mut memory = memory_of(1);
    let mut space = AddressSpace::new(&mut memory).unwrap();
    space
        .map(&mut memory, request(BASE, 1, READ_WRITE))
        .unwrap();
    space.write(&mut memory, BASE, &[1]).unwrap();
    for alias in [BASE | 1 << 48, BASE | 1 << 63, u64::MAX, USER_END] {
        assert_eq!(
            space.touch(&mut memory, alias, Access::Read),
            Err(AccessFault::Unmapped)
        );
    }
    let end = USER_END - 1;
    assert_eq!(read_byte(&mut space, &mut memory, end), Err(Errno::EFAULT));
}

mod programs {
    use super::super::UserExit;
    use super::super::signal::{SIGBUS, SIGSEGV};
    use super::super::testkit::run_code;

    /// Where the programs map `/data`.
    const DATA: u64 = 0x1000_0000;

    /// The low byte of the sum of 1 to 200.
    const SUM: u8 = (200 * 201 / 2 % 256) as u8;

    /// Writes `mov eax, 1; ret` to a page mapped RWX, and calls it 200 times, adding 1 to the
    /// immediate after each call: exits with the sum of 1 to 200, modulo 256.
    const PATCHES_ITSELF: &[u8] = &[
        0x48, 0xc7, 0xc7, 0x00, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x07, 0x00,
        0x00, 0x00, 0x41, 0xba, 0x22, 0x00, 0x00, 0x00, 0x49, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff,
        0x41, 0xb9, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x09, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x48, 0x89,
        0xc3, 0xc7, 0x03, 0xb8, 0x01, 0x00, 0x00, 0x66, 0xc7, 0x43, 0x04, 0x00, 0xc3, 0x31, 0xed,
        0x41, 0xbc, 0xc8, 0x00, 0x00, 0x00, 0xff, 0xd3, 0x01, 0xc5, 0xff, 0x43, 0x01, 0x41, 0xff,
        0xcc, 0x75, 0xf4, 0x89, 0xef, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05,
    ];

    /// The same, but the page is only ever writable or executable, and mprotect changes it between.
    const FLIPS_PROTECTION: &[u8] = &[
        0x48, 0xc7, 0xc7, 0x00, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x03, 0x00,
        0x00, 0x00, 0x41, 0xba, 0x22, 0x00, 0x00, 0x00, 0x49, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff,
        0x41, 0xb9, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x09, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x48, 0x89,
        0xc3, 0xc7, 0x03, 0xb8, 0x01, 0x00, 0x00, 0x66, 0xc7, 0x43, 0x04, 0x00, 0xc3, 0x31, 0xed,
        0x41, 0xbc, 0xc8, 0x00, 0x00, 0x00, 0x48, 0x89, 0xdf, 0x48, 0xc7, 0xc6, 0x00, 0x10, 0x00,
        0x00, 0x48, 0xc7, 0xc2, 0x05, 0x00, 0x00, 0x00, 0xb8, 0x0a, 0x00, 0x00, 0x00, 0x0f, 0x05,
        0xff, 0xd3, 0x01, 0xc5, 0x48, 0x89, 0xdf, 0x48, 0xc7, 0xc6, 0x00, 0x10, 0x00, 0x00, 0x48,
        0xc7, 0xc2, 0x03, 0x00, 0x00, 0x00, 0xb8, 0x0a, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xff, 0x43,
        0x01, 0x41, 0xff, 0xcc, 0x75, 0xc4, 0x89, 0xef, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05,
    ];

    /// The same with a memfd mapped twice, writable at rbx and executable at r13.
    const WRITES_CODE_THROUGH_ANOTHER_MAPPING: &[u8] = &[
        0x48, 0x8d, 0x3d, 0xa5, 0x00, 0x00, 0x00, 0x31, 0xf6, 0xb8, 0x3f, 0x01, 0x00, 0x00, 0x0f,
        0x05, 0x49, 0x89, 0xc6, 0x4c, 0x89, 0xf7, 0x48, 0x89, 0xe6, 0x48, 0xc7, 0xc2, 0x08, 0x00,
        0x00, 0x00, 0x49, 0xc7, 0xc2, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x12, 0x00, 0x00, 0x00, 0x0f,
        0x05, 0x48, 0xc7, 0xc7, 0x00, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x03,
        0x00, 0x00, 0x00, 0x41, 0xba, 0x01, 0x00, 0x00, 0x00, 0x4d, 0x89, 0xf0, 0x41, 0xb9, 0x00,
        0x00, 0x00, 0x00, 0xb8, 0x09, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x48, 0x89, 0xc3, 0x48, 0xc7,
        0xc7, 0x00, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x05, 0x00, 0x00, 0x00,
        0x41, 0xba, 0x01, 0x00, 0x00, 0x00, 0x4d, 0x89, 0xf0, 0x41, 0xb9, 0x00, 0x00, 0x00, 0x00,
        0xb8, 0x09, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x49, 0x89, 0xc5, 0xc7, 0x03, 0xb8, 0x01, 0x00,
        0x00, 0x66, 0xc7, 0x43, 0x04, 0x00, 0xc3, 0x31, 0xed, 0x41, 0xbc, 0xc8, 0x00, 0x00, 0x00,
        0x41, 0xff, 0xd5, 0x01, 0xc5, 0xff, 0x43, 0x01, 0x41, 0xff, 0xcc, 0x75, 0xf3, 0x89, 0xef,
        0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x00,
    ];

    /// `mov eax, 0x??000001; ret` starts 3 bytes before a page boundary, so its last immediate byte and the
    /// `ret` come from the second page. That page is replaced by one that says 0x05 where the first said 0x03,
    /// with mremap: exits with the sum of the top bytes, 8.
    const CODE_ACROSS_A_CHANGED_MAPPING: &[u8] = &[
        0x48, 0xc7, 0xc7, 0x00, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x30, 0x00, 0x00, 0xba, 0x07, 0x00,
        0x00, 0x00, 0x41, 0xba, 0x22, 0x00, 0x00, 0x00, 0x49, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff,
        0x41, 0xb9, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x09, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x48, 0x89,
        0xc3, 0x4c, 0x8d, 0xab, 0xfc, 0x0f, 0x00, 0x00, 0x41, 0xc7, 0x45, 0x00, 0xb8, 0x01, 0x00,
        0x00, 0x66, 0xc7, 0x83, 0x00, 0x10, 0x00, 0x00, 0x03, 0xc3, 0x66, 0xc7, 0x83, 0x00, 0x20,
        0x00, 0x00, 0x05, 0xc3, 0x31, 0xed, 0x41, 0xbc, 0x32, 0x00, 0x00, 0x00, 0x41, 0xff, 0xd5,
        0x41, 0xff, 0xcc, 0x75, 0xf8, 0xc1, 0xe8, 0x18, 0x01, 0xc5, 0x48, 0x8d, 0xbb, 0x00, 0x20,
        0x00, 0x00, 0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x00, 0x10, 0x00, 0x00, 0x41, 0xba, 0x03,
        0x00, 0x00, 0x00, 0x4c, 0x8d, 0x83, 0x00, 0x10, 0x00, 0x00, 0xb8, 0x19, 0x00, 0x00, 0x00,
        0x0f, 0x05, 0x41, 0xff, 0xd5, 0xc1, 0xe8, 0x18, 0x01, 0xc5, 0x89, 0xef, 0xb8, 0xe7, 0x00,
        0x00, 0x00, 0x0f, 0x05,
    ];

    /// Maps `/code`, `mov eax, 1; ret`, twice and private, calls both, patches the second to return 2 and
    /// calls both again: exits with 1 + 1 + 1 + 2.
    const COPIES_A_SHARED_CODE_PAGE: &[u8] = &[
        0x48, 0xc7, 0xc7, 0x9c, 0xff, 0xff, 0xff, 0x48, 0x8d, 0x35, 0x82, 0x00, 0x00, 0x00, 0x31,
        0xd2, 0xb8, 0x01, 0x01, 0x00, 0x00, 0x0f, 0x05, 0x49, 0x89, 0xc6, 0x48, 0xc7, 0xc7, 0x00,
        0x00, 0x00, 0x00, 0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x05, 0x00, 0x00, 0x00, 0x41, 0xba,
        0x02, 0x00, 0x00, 0x00, 0x4d, 0x89, 0xf0, 0x41, 0xb9, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x09,
        0x00, 0x00, 0x00, 0x0f, 0x05, 0x48, 0x89, 0xc3, 0x48, 0xc7, 0xc7, 0x00, 0x00, 0x00, 0x00,
        0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x07, 0x00, 0x00, 0x00, 0x41, 0xba, 0x02, 0x00, 0x00,
        0x00, 0x4d, 0x89, 0xf0, 0x41, 0xb9, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x09, 0x00, 0x00, 0x00,
        0x0f, 0x05, 0x49, 0x89, 0xc5, 0x31, 0xed, 0xff, 0xd3, 0x01, 0xc5, 0x41, 0xff, 0xd5, 0x01,
        0xc5, 0x41, 0xc6, 0x45, 0x01, 0x02, 0xff, 0xd3, 0x01, 0xc5, 0x41, 0xff, 0xd5, 0x01, 0xc5,
        0x89, 0xef, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x2f, 0x63, 0x6f, 0x64, 0x65, 0x00,
    ];

    /// Maps two pages of `/data`, one page long, shared; adds 1 to its first byte, then reads past its end.
    const STORES_TO_A_SHARED_FILE: &[u8] = &[
        0x48, 0xc7, 0xc7, 0x9c, 0xff, 0xff, 0xff, 0x48, 0x8d, 0x35, 0x47, 0x00, 0x00, 0x00, 0xba,
        0x02, 0x00, 0x00, 0x00, 0xb8, 0x01, 0x01, 0x00, 0x00, 0x0f, 0x05, 0x49, 0x89, 0xc6, 0x48,
        0xc7, 0xc7, 0x00, 0x00, 0x00, 0x10, 0xbe, 0x00, 0x20, 0x00, 0x00, 0xba, 0x03, 0x00, 0x00,
        0x00, 0x41, 0xba, 0x11, 0x00, 0x00, 0x00, 0x4d, 0x89, 0xf0, 0x41, 0xb9, 0x00, 0x00, 0x00,
        0x00, 0xb8, 0x09, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xfe, 0x00, 0x8a, 0x80, 0x00, 0x10, 0x00,
        0x00, 0x89, 0xef, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x2f, 0x64, 0x61, 0x74, 0x61,
        0x00,
    ];

    /// Stores 5 in a page, makes it PROT_NONE and readable again, and exits with what is there.
    const HIDES_A_PAGE: &[u8] = &[
        0x48, 0xc7, 0xc7, 0x00, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x03, 0x00,
        0x00, 0x00, 0x41, 0xba, 0x22, 0x00, 0x00, 0x00, 0x49, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff,
        0x41, 0xb9, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x09, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x48, 0x89,
        0xc3, 0xc6, 0x03, 0x05, 0x48, 0x89, 0xdf, 0x48, 0xc7, 0xc6, 0x00, 0x10, 0x00, 0x00, 0x48,
        0xc7, 0xc2, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x0a, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x48, 0x89,
        0xdf, 0x48, 0xc7, 0xc6, 0x00, 0x10, 0x00, 0x00, 0x48, 0xc7, 0xc2, 0x01, 0x00, 0x00, 0x00,
        0xb8, 0x0a, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x0f, 0xb6, 0x2b, 0x89, 0xef, 0xb8, 0xe7, 0x00,
        0x00, 0x00, 0x0f, 0x05,
    ];

    /// An 8-byte store whose last 4 bytes have no page, over a shared mapping of `/data`'s only page.
    const STORES_ACROSS_INTO_NOTHING: &[u8] = &[
        0x48, 0xc7, 0xc7, 0x9c, 0xff, 0xff, 0xff, 0x48, 0x8d, 0x35, 0x4d, 0x00, 0x00, 0x00, 0xba,
        0x02, 0x00, 0x00, 0x00, 0xb8, 0x01, 0x01, 0x00, 0x00, 0x0f, 0x05, 0x49, 0x89, 0xc6, 0x48,
        0xc7, 0xc7, 0x00, 0x00, 0x00, 0x10, 0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x03, 0x00, 0x00,
        0x00, 0x41, 0xba, 0x11, 0x00, 0x00, 0x00, 0x4d, 0x89, 0xf0, 0x41, 0xb9, 0x00, 0x00, 0x00,
        0x00, 0xb8, 0x09, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x48, 0xc7, 0xc1, 0xff, 0xff, 0xff, 0xff,
        0x48, 0x89, 0x88, 0xfc, 0x0f, 0x00, 0x00, 0x89, 0xef, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f,
        0x05, 0x2f, 0x64, 0x61, 0x74, 0x61, 0x00,
    ];

    fn exit_of(code: &[u8]) -> UserExit {
        let (exit, host) = run_code(code, &[], |host| {
            host.add_file("/code", &[0xb8, 1, 0, 0, 0, 0xc3]);
            host.add_file("/data", &[7; 4096]);
        });
        assert!(host.log.lock().unwrap().is_empty(), "{:?}", host.log);
        exit
    }

    #[test]
    fn code_that_is_written_while_it_runs_is_the_code_that_runs() {
        assert_eq!(exit_of(PATCHES_ITSELF), UserExit::Exited(SUM));
        assert_eq!(exit_of(FLIPS_PROTECTION), UserExit::Exited(SUM));
        let doubly_mapped = exit_of(WRITES_CODE_THROUGH_ANOTHER_MAPPING);
        assert_eq!(doubly_mapped, UserExit::Exited(SUM));
    }

    #[test]
    fn an_instruction_across_pages_follows_the_mapping_of_its_second_page() {
        assert_eq!(exit_of(CODE_ACROSS_A_CHANGED_MAPPING), UserExit::Exited(8));
    }

    #[test]
    fn patching_a_private_mapping_leaves_the_files_code_alone() {
        assert_eq!(exit_of(COPIES_A_SHARED_CODE_PAGE), UserExit::Exited(5));
    }

    #[test]
    fn a_page_keeps_its_contents_while_nothing_may_access_it() {
        assert_eq!(exit_of(HIDES_A_PAGE), UserExit::Exited(5));
    }

    /// Runs `code` until the signal, and returns the address its log line blames and what `/data`
    /// has then.
    fn killed(code: &[u8], signal: u8) -> (String, Vec<u8>) {
        let (exit, host) = run_code(code, &[], |host| host.add_file("/data", &[7; 4096]));
        assert_eq!(exit, UserExit::Signaled(signal));
        let log = host.log.lock().unwrap();
        let (_, address) = log[0].split_once("address ").expect(&log[0]);
        let address = address.split(')').next().unwrap().to_string();
        let files = host.files.lock().unwrap();
        let data = files[b"/data".as_slice()].lock().unwrap().clone();
        (address, data)
    }

    #[test]
    fn a_shared_mapping_reaches_the_file_and_ends_with_it() {
        let (address, data) = killed(STORES_TO_A_SHARED_FILE, SIGBUS);
        assert_eq!(address, format!("{:#x}", DATA + 4096));
        assert_eq!(data.len(), 4096);
        assert_eq!(data[..2], [8, 7]);
    }

    #[test]
    fn a_store_that_runs_into_nothing_stores_nothing() {
        let (address, data) = killed(STORES_ACROSS_INTO_NOTHING, SIGSEGV);
        assert_eq!(address, format!("{:#x}", DATA + 4096));
        assert_eq!(data, [7; 4096]);
    }
}
