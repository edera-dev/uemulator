//! Which host memory may be given to a VM.
//!
//! **A mistake here takes the whole Mac down.** On Apple Silicon the kernel's page-table monitor
//! (SPTM) gives every page a type, and panics when a page of executable memory (`MAP_JIT`, a
//! program's or library's code) is put into a VM's second-stage tables. `hv_vm_map` succeeds; the
//! panic comes when the VM first touches the page. So this is an allow-list: only what is known
//! to be the plain memory of an allocator, a stack or an anonymous `mmap`, as the kernel itself
//! describes it at that moment, passes. XNU's `vm_map.c` (`vm_map_region_recurse_64`,
//! `vm_map_region_walk`) and `mach/vm_region.h` say what the answers mean.

/// `mach/vm_prot.h`.
pub(super) const PROTECTION_READ: i32 = 1;
pub(super) const PROTECTION_WRITE: i32 = 2;
pub(super) const PROTECTION_EXECUTE: i32 = 4;

/// `SM_*` of `mach/vm_region.h`. No object yet: nothing touched it.
const SHARE_EMPTY: u8 = 3;
/// One reference to the object.
const SHARE_PRIVATE: u8 = 2;
/// Several, all from this process: usual for a mapping whose parts have different protections,
/// but also what two mappings of the same pages look like.
const SHARE_PRIVATE_ALIASED: u8 = 6;
/// References from elsewhere: other processes, or the VM's own map.
const SHARE_SHARED: u8 = 4;
const SHARE_TRUE_SHARED: u8 = 5;
const SHARE_SHARED_ALIASED: u8 = 7;

/// `VM_REGION_FLAG_JIT_ENABLED` of `mach/vm_region.h`. No other flag is known to be harmless.
const FLAG_JIT: u16 = 1;

/// `VM_MEMORY_*` of `mach/vm_statistics.h` that memory given to a VM may have: 0 is `mmap`
/// without a tag, 1 to 4, 6 to 9 and 11 to 13 are the system allocator's, 30 is stacks, where a
/// `Cpu` may live.
const TAG_NONE: u32 = 0;
const TAGS_MALLOC: [core::ops::RangeInclusive<u32>; 3] = [1..=4, 6..=9, 11..=13];
const TAG_STACK: u32 = 30;

/// What the kernel says of one stretch of the address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Entry {
    pub start: u64,
    pub end: u64,
    pub protection: i32,
    pub max_protection: i32,
    pub user_tag: u32,
    /// Backed by a file or device, or a copy of one.
    pub external_pager: bool,
    pub share_mode: u8,
    pub flags: u16,
    /// Equal for mappings of the same object; 0 if there is none.
    pub object: u32,
}

/// Why `entry` may not be given to a VM, or nothing if it may.
///
/// `may_become_executable` lets its maximum protection include execution, as anonymous memory's
/// does by default. `mapped_before` are the objects that this passed and a VM still has: those
/// may be shared, as the VM's map refers to them too. `executable_objects` are those of all
/// executable mappings of the process.
pub(super) fn refusal(
    entry: &Entry,
    may_become_executable: bool,
    mapped_before: &[u32],
    executable_objects: &[u32],
) -> Option<&'static str> {
    let read_write = PROTECTION_READ | PROTECTION_WRITE;
    if entry.protection & PROTECTION_EXECUTE != 0 {
        return Some("executable");
    }
    // Nothing the library maps is less, and the framework refuses read-only memory.
    if entry.protection != read_write {
        return Some("not readable and writable");
    }
    if entry.max_protection & PROTECTION_EXECUTE != 0 && !may_become_executable {
        return Some("allowed to become executable");
    }
    if entry.flags & FLAG_JIT != 0 {
        return Some("a JIT's");
    }
    if entry.flags != 0 {
        return Some("of an unknown special kind");
    }
    if entry.external_pager {
        return Some("backed by a file");
    }
    let known_tag = entry.user_tag == TAG_NONE
        || entry.user_tag == TAG_STACK
        || TAGS_MALLOC
            .iter()
            .any(|tags| tags.contains(&entry.user_tag));
    if !known_tag {
        return Some("not from the system allocator, a stack or an anonymous mapping");
    }
    match entry.share_mode {
        SHARE_EMPTY | SHARE_PRIVATE => None,
        // An executable mapping of the same pages gives them the forbidden type.
        _ if entry.object == 0 || executable_objects.contains(&entry.object) => {
            Some("shared with executable memory")
        }
        SHARE_PRIVATE_ALIASED => None,
        SHARE_SHARED | SHARE_TRUE_SHARED | SHARE_SHARED_ALIASED
            if mapped_before.contains(&entry.object) =>
        {
            None
        }
        // Copy-on-write (after a `fork`), large pages, and whatever else there may be.
        _ => Some("not private"),
    }
}

/// Whether `entries`, in order, are all of `start..end`.
pub(super) fn covers(entries: &[Entry], start: u64, end: u64) -> bool {
    let mut covered = start;
    for entry in entries {
        if entry.start > covered || entry.end <= covered {
            return false;
        }
        covered = entry.end;
    }
    covered >= end
}

#[cfg(target_os = "macos")]
pub(super) use kernel::{Admission, objects};

#[cfg(target_os = "macos")]
mod kernel {
    use super::super::ffi;
    use super::*;
    use crate::jit::host_mmu::Unavailable;

    /// Submaps (the shared cache) are nested at most a few deep.
    const DEEPEST: u32 = 16;

    /// The first stretch of memory that ends after `address`, or nothing if there is none.
    fn entry_after(address: u64) -> Result<Option<Entry>, i32> {
        let mut depth = 0;
        loop {
            let mut start = address;
            let mut size = 0;
            let mut found_depth = depth;
            let mut info = ffi::RegionInfo::default();
            let mut count = ffi::REGION_INFO_WORDS;
            // SAFETY: everything points to a local of the type the kernel fills.
            let result = unsafe {
                ffi::mach_vm_region_recurse(
                    ffi::mach_task_self_,
                    &mut start,
                    &mut size,
                    &mut found_depth,
                    &mut info,
                    &mut count,
                )
            };
            match result {
                ffi::KERN_SUCCESS => {}
                ffi::KERN_INVALID_ADDRESS => return Ok(None),
                error => return Err(error),
            }
            // Fewer words than that leave out the flags.
            if count < ffi::REGION_INFO_WORDS {
                return Err(ffi::KERN_INVALID_ARGUMENT);
            }
            if info.is_submap != 0 {
                // The submap's protection is not that of what is in it.
                depth = found_depth + 1;
                if depth > DEEPEST {
                    return Err(ffi::KERN_INVALID_ARGUMENT);
                }
                continue;
            }
            return Ok(Some(Entry {
                start,
                end: start.saturating_add(size),
                protection: info.protection,
                max_protection: info.max_protection,
                user_tag: info.user_tag,
                external_pager: info.external_pager != 0,
                share_mode: info.share_mode,
                flags: info.flags,
                object: info.object_id,
            }));
        }
    }

    fn entries(host: u64, length: u64) -> Result<Vec<Entry>, Unavailable> {
        let end = host
            .checked_add(length)
            .ok_or_else(|| Unavailable("a region past the end of memory".into()))?;
        let mut entries: Vec<Entry> = Vec::new();
        let mut address = host;
        while address < end {
            let entry = entry_after(address).map_err(|error| {
                Unavailable(format!("mach_vm_region_recurse failed with {error}"))
            })?;
            match entry {
                Some(entry) if entry.start < end && entry.end > address => {
                    address = entry.end;
                    entries.push(entry);
                }
                _ => break,
            }
        }
        if !covers(&entries, host, end) {
            return Err(Unavailable(format!(
                "part of the memory at {host:#x} is not mapped"
            )));
        }
        Ok(entries)
    }

    /// The objects behind memory a VM has, in the order of their addresses.
    pub(in super::super) fn objects(host: u64, length: u64) -> Result<Vec<u32>, Unavailable> {
        let entries = entries(host, length)?;
        let mut objects: Vec<u32> = entries.iter().map(|entry| entry.object).collect();
        // An object's mapping falls apart when part of it changes its protection.
        objects.dedup();
        Ok(objects)
    }

    fn executable_objects() -> Result<Vec<u32>, Unavailable> {
        let mut objects = Vec::new();
        let mut address = 0;
        loop {
            let entry = entry_after(address).map_err(|error| {
                Unavailable(format!("mach_vm_region_recurse failed with {error}"))
            })?;
            let Some(entry) = entry.filter(|entry| entry.end > address) else {
                return Ok(objects);
            };
            if entry.protection & PROTECTION_EXECUTE != 0 || entry.flags & FLAG_JIT != 0 {
                objects.push(entry.object);
            }
            address = entry.end;
        }
    }

    /// Memory that may be given to a VM now.
    pub(in super::super) struct Admission {
        host: u64,
        length: u64,
    }

    impl Admission {
        /// Asks the kernel about `length` bytes at `host`, right before `hv_vm_map`.
        ///
        /// Anonymous memory may usually be made executable later, a page of an allocator's too.
        /// This takes that away for good, with `mach_vm_protect`, and then checks that it is
        /// gone. For memory the VM will execute that waits until `seal`, because the framework
        /// may demand it: on Intel `hv_vm_map` compares the maximum protection with what it is
        /// asked for.
        pub fn new(
            host: u64,
            length: u64,
            executable: bool,
            mapped_before: &[u32],
        ) -> Result<Admission, Unavailable> {
            let admission = Admission { host, length };
            admission.check(true, mapped_before)?;
            if !executable {
                admission.seal()?;
                admission.check(false, mapped_before)?;
            }
            Ok(admission)
        }

        fn check(&self, may_become_executable: bool, before: &[u32]) -> Result<(), Unavailable> {
            let entries = entries(self.host, self.length)?;
            let shared = |entry: &Entry| !matches!(entry.share_mode, SHARE_EMPTY | SHARE_PRIVATE);
            // A walk of the whole address space, so only if it matters.
            let executable = if entries.iter().any(shared) {
                executable_objects()?
            } else {
                Vec::new()
            };
            for entry in &entries {
                if let Some(why) = refusal(entry, may_become_executable, before, &executable) {
                    return Err(Unavailable(format!(
                        "memory at {:#x} cannot be given to a VM: it is {why} ({entry:x?})",
                        self.host
                    )));
                }
            }
            Ok(())
        }

        /// Keeps the memory from ever becoming executable in this process.
        pub fn seal(&self) -> Result<(), Unavailable> {
            const SET_MAXIMUM: i32 = 1;
            // SAFETY: changes no right that `check` did not find the memory to have now.
            let result = unsafe {
                ffi::mach_vm_protect(
                    ffi::mach_task_self_,
                    self.host,
                    self.length,
                    SET_MAXIMUM,
                    PROTECTION_READ | PROTECTION_WRITE,
                )
            };
            if result != ffi::KERN_SUCCESS {
                return Err(Unavailable(format!(
                    "mach_vm_protect of the memory at {:#x} failed with {result}",
                    self.host
                )));
            }
            Ok(())
        }
    }

    /// What a Mac says of real memory. None of these goes near a VM.
    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::sys::ExecMem;

        const GRANULE: u64 = 16 << 10;

        fn admits(host: u64, length: u64) -> Result<(), Unavailable> {
            Admission::new(host, length, false, &[]).map(drop)
        }

        #[test]
        fn heap_and_stack_memory_passes_touched_or_not() {
            for bytes in [3 * GRANULE as usize, 1 << 20, 64 << 20] {
                let mut memory = vec![0u8; bytes];
                let host = (memory.as_ptr() as u64).next_multiple_of(GRANULE);
                let length = GRANULE;
                admits(host, length).unwrap();
                memory.fill(1);
                admits(host, length).unwrap();
                assert!(!objects(host, length).unwrap().contains(&0));
            }
            let mut on_the_stack = [0u8; 3 * GRANULE as usize];
            std::hint::black_box(&mut on_the_stack);
            let host = (on_the_stack.as_ptr() as u64).next_multiple_of(GRANULE);
            admits(host, GRANULE).unwrap();
        }

        #[test]
        fn code_and_a_jit_are_refused() {
            let jit = ExecMem::new(4 * GRANULE as usize).unwrap();
            jit.write_bytes(0, &[0; 64]);
            let program = code_and_a_jit_are_refused as fn() as usize as u64 & !(GRANULE - 1);
            let library = libc::malloc as unsafe extern "C" fn(usize) -> *mut _;
            let library = library as usize as u64 & !(GRANULE - 1);
            for host in [jit.base(), program, library] {
                for executable in [false, true] {
                    assert!(Admission::new(host, GRANULE, executable, &[]).is_err());
                }
            }
            assert!(!executable_objects().unwrap().is_empty());
        }

        #[test]
        fn a_buffers_copy_passes() {
            let jit = ExecMem::new(4 * GRANULE as usize).unwrap();
            let length = 4 * GRANULE;
            let copy = crate::sys::code_copy::find(jit.base(), length).unwrap();
            let host = copy.address_of(jit.base()).unwrap();
            let admission = Admission::new(host, length, true, &[]).unwrap();
            admission.seal().unwrap();
            admits(host, length).unwrap();
            jit.write_bytes(0, &[7; 64]);
        }

        #[test]
        fn a_hole_is_refused() {
            assert!(admits(0, GRANULE).is_err());
            assert!(admits(0u64.wrapping_sub(GRANULE), 2 * GRANULE).is_err());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const READ_WRITE: i32 = PROTECTION_READ | PROTECTION_WRITE;
    const ALL: i32 = READ_WRITE | PROTECTION_EXECUTE;
    const OBJECT: u32 = 77;

    /// As fresh heap memory is, once `Admission::seal` took execution away.
    const HEAP: Entry = Entry {
        start: 0x1_0000_0000,
        end: 0x1_0001_0000,
        protection: READ_WRITE,
        max_protection: READ_WRITE,
        user_tag: 2,
        external_pager: false,
        share_mode: SHARE_PRIVATE,
        flags: 0,
        object: OBJECT,
    };

    fn is_refused(entry: Entry) -> bool {
        refusal(&entry, false, &[], &[]).is_some()
    }

    #[test]
    fn plain_memory_passes() {
        assert!(!is_refused(HEAP));
        for user_tag in [0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 30] {
            assert!(!is_refused(Entry { user_tag, ..HEAP }), "{user_tag}");
        }
        let untouched = Entry {
            share_mode: SHARE_EMPTY,
            object: 0,
            ..HEAP
        };
        assert!(!is_refused(untouched));
    }

    #[test]
    fn everything_executable_or_special_is_refused_whoever_asks() {
        let refused = [
            Entry {
                protection: ALL,
                max_protection: ALL,
                ..HEAP
            },
            Entry {
                protection: PROTECTION_READ | PROTECTION_EXECUTE,
                ..HEAP
            },
            Entry {
                protection: PROTECTION_READ,
                ..HEAP
            },
            Entry {
                protection: 0,
                ..HEAP
            },
            Entry {
                flags: FLAG_JIT,
                ..HEAP
            },
            // VM_REGION_FLAG_TPRO_ENABLED, and one nobody has named yet.
            Entry { flags: 2, ..HEAP },
            Entry { flags: 4, ..HEAP },
            Entry {
                external_pager: true,
                ..HEAP
            },
        ];
        for entry in refused {
            for may_become_executable in [false, true] {
                let why = refusal(&entry, may_become_executable, &[OBJECT], &[]);
                assert!(why.is_some(), "{entry:x?}");
            }
        }
    }

    #[test]
    fn unknown_tags_are_refused() {
        // Unused, a dylib's, dyld's, JavaScriptCore's JIT, graphics, Rosetta, an application's.
        for user_tag in [
            5,
            10,
            20,
            21,
            31,
            33,
            35,
            60,
            63,
            64,
            100,
            230,
            240,
            u32::MAX,
        ] {
            assert!(is_refused(Entry { user_tag, ..HEAP }), "{user_tag}");
        }
    }

    #[test]
    fn what_may_become_executable_passes_only_where_that_is_seen_to() {
        let default = Entry {
            max_protection: ALL,
            ..HEAP
        };
        assert!(is_refused(default));
        assert_eq!(refusal(&default, true, &[], &[]), None);
    }

    #[test]
    fn shared_memory_passes_only_if_the_vm_is_who_shares_it() {
        for share_mode in 0..=u8::MAX {
            let entry = Entry { share_mode, ..HEAP };
            let private = [SHARE_EMPTY, SHARE_PRIVATE].contains(&share_mode);
            let aliased = share_mode == SHARE_PRIVATE_ALIASED;
            let shared =
                [SHARE_SHARED, SHARE_TRUE_SHARED, SHARE_SHARED_ALIASED].contains(&share_mode);
            let passes = |before: &[u32], executable: &[u32]| {
                refusal(&entry, false, before, executable).is_none()
            };
            assert_eq!(passes(&[], &[]), private || aliased, "{share_mode}");
            assert_eq!(passes(&[OBJECT], &[]), private || aliased || shared);
            // The same pages are mapped executable somewhere else.
            assert_eq!(passes(&[OBJECT], &[OBJECT]), private);
            let unnamed = Entry { object: 0, ..entry };
            assert_eq!(refusal(&unnamed, false, &[0], &[]).is_none(), private);
        }
    }

    #[test]
    fn a_hole_is_noticed() {
        let at = |start, end| Entry { start, end, ..HEAP };
        assert!(covers(&[at(0, 10)], 2, 10));
        assert!(covers(&[at(0, 4), at(4, 12)], 2, 10));
        assert!(!covers(&[at(0, 4), at(5, 12)], 2, 10));
        assert!(!covers(&[at(3, 12)], 2, 10));
        assert!(!covers(&[at(0, 9)], 2, 10));
        assert!(!covers(&[], 2, 10));
    }
}
