//! Executable memory for the JIT. Only built with the `jit` feature.

#[cfg(freestanding)]
use crate::prelude::*;

// Built for the tests of every unix host, so that something runs it: nobody but macOS uses it.
#[cfg(all(host_mmu, any(target_os = "macos", all(test, unix))))]
pub(crate) mod code_copy;

/// `code_copy::CodeCopy` where no VM needs one: writes go to the buffer alone.
#[cfg(not(all(host_mmu, any(target_os = "macos", all(test, unix)))))]
mod code_copy {
    pub(super) struct CodeCopy {
        original: *mut u8,
    }

    impl CodeCopy {
        pub fn new(original: *mut u8, _length: usize) -> CodeCopy {
            CodeCopy { original }
        }

        #[inline]
        pub fn write(&self, _offset: usize, _length: usize, write: impl Fn(*mut u8)) {
            write(self.original);
        }

        pub fn flush(&self, _offset: usize, _length: usize) {}

        pub fn flush_words(&self, _words: &[*const u32]) {}
    }
}
use code_copy::CodeCopy;

/// One RWX mapping that generated code is written into and executed from. Writes go through
/// `write`/`write_bytes`, which also toggle write protection and flush the instruction cache;
/// callers use `base()` only to compute addresses.
pub(crate) struct ExecMem {
    ptr: *mut u8,
    len: usize,
    /// Memory the embedder supplied (`MachineConfig::code_memory`) instead of a mapping this
    /// module made; dropping it hands the memory back, and the host `Drop` below leaves it alone.
    #[allow(dead_code)]
    supplied: Option<Box<dyn crate::CodeMemory>>,
    /// A `Writable` scope is open: the thread holding the JIT's lock already lifted write
    /// protection, so the writes below leave it alone. Only the lock holder writes, so only it
    /// ever sees this set; a write made without the lock while another thread had a scope open
    /// would skip lifting the protection for its own thread and fault.
    writable: core::sync::atomic::AtomicBool,
    /// Every write goes through this.
    #[cfg(all(host_mmu, any(target_os = "macos", all(test, unix))))]
    copy: std::sync::Arc<CodeCopy>,
    #[cfg(not(all(host_mmu, any(target_os = "macos", all(test, unix)))))]
    copy: CodeCopy,
}

/// Write protection lifted for the calling thread until dropped (`ExecMem::writable`).
pub(crate) struct Writable<'a> {
    memory: &'a ExecMem,
    opened: bool,
}

impl Drop for Writable<'_> {
    fn drop(&mut self) {
        if self.opened {
            self.memory
                .writable
                .store(false, core::sync::atomic::Ordering::Relaxed);
            unsafe { imp::set_write_protect(true) };
        }
    }
}

/// Patches of single words (`ExecMem::write_word`) that share the barriers of their cache
/// maintenance, most of what flushing one word costs. The words are in memory at once, but other
/// cores may run the old ones until this is dropped: a caller that needs them gone (an unlinked
/// block) or something written before them (the block a link goes to) must see to that order.
pub(crate) struct WordPatches<'a> {
    memory: &'a ExecMem,
    _writable: Writable<'a>,
    patched: [*const u32; PATCHES_PER_FLUSH],
    count: usize,
}

/// macOS's `sys_icache_invalidate` puts a barrier after every 20 lines on some chips; so does this.
const PATCHES_PER_FLUSH: usize = 20;

impl WordPatches<'_> {
    /// `ExecMem::write_word`, its flush put off.
    pub fn write(&mut self, offset: usize, word: u32) {
        if self.count == PATCHES_PER_FLUSH {
            self.flush();
        }
        self.patched[self.count] = self.memory.store_word(offset, word);
        self.count += 1;
    }

    fn flush(&mut self) {
        // SAFETY: `store_word` checked that the words are in the mapping.
        unsafe { flush_words(&self.patched[..self.count]) };
        self.memory.copy.flush_words(&self.patched[..self.count]);
        self.count = 0;
    }
}

impl Drop for WordPatches<'_> {
    fn drop(&mut self) {
        if self.count != 0 {
            self.flush();
        }
    }
}

/// Makes code written to `start..start + length` outside an `ExecMem` ready to run
/// (`jit/host_mmu/`).
///
/// # Safety
/// The bytes are mapped.
#[cfg(host_mmu)]
#[allow(dead_code)]
pub(crate) unsafe fn flush_code(start: *mut u8, length: usize) {
    unsafe { imp::flush(start, length) };
}

/// `imp::flush` for single words anywhere, with one set of barriers. An aligned word is in one
/// cache line, so the line's size does not matter. Apple cores need no `dc cvau`, nor does any
/// with CTR_EL0.IDC, but macOS does not let a program read that register.
#[cfg(all(target_arch = "aarch64", not(windows)))]
unsafe fn flush_words(words: &[*const u32]) {
    use core::arch::asm;
    unsafe {
        #[cfg(not(target_vendor = "apple"))]
        for &word in words {
            asm!("dc cvau, {}", in(reg) word, options(nostack, preserves_flags));
        }
        asm!("dsb ish", options(nostack, preserves_flags));
        for &word in words {
            asm!("ic ivau, {}", in(reg) word, options(nostack, preserves_flags));
        }
        asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }
}

#[cfg(not(all(target_arch = "aarch64", not(windows))))]
unsafe fn flush_words(words: &[*const u32]) {
    for &word in words {
        unsafe { imp::flush(word as *mut u8, core::mem::size_of::<u32>()) };
    }
}

// The mapping is owned by this value. It is shared between threads on purpose: they execute
// blocks while another thread writes new ones and patches links. Writers must be serialized by
// the caller (`Jit`'s lock) and write only code no thread can reach yet, except through
// `write_word`.
unsafe impl Send for ExecMem {}
unsafe impl Sync for ExecMem {}

impl ExecMem {
    /// Wraps the embedder's memory, or `None` when it is smaller than `len`.
    pub fn from_code_memory(memory: Box<dyn crate::CodeMemory>, len: usize) -> Option<ExecMem> {
        if memory.size() < len || memory.base().is_null() {
            return None;
        }
        let base = memory.base();
        Some(ExecMem {
            ptr: base,
            len,
            supplied: Some(memory),
            writable: core::sync::atomic::AtomicBool::new(false),
            copy: CodeCopy::new(base, len),
        })
    }

    pub fn base(&self) -> u64 {
        self.ptr as u64
    }

    /// Lifts write protection once for a run of writes (a translation and its link patches, an
    /// invalidation's unlinks) instead of once per write: on macOS each lift and restore is a
    /// `pthread_jit_write_protect_np`, about 25 ns a pair, and a boot makes over a million of
    /// them. Only while holding the JIT's lock. Nested scopes are free.
    pub fn writable(&self) -> Writable<'_> {
        let opened = !self.writable.load(core::sync::atomic::Ordering::Relaxed);
        if opened {
            unsafe { imp::set_write_protect(false) };
            self.writable
                .store(true, core::sync::atomic::Ordering::Relaxed);
        }
        Writable {
            memory: self,
            opened,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Writes aarch64 instruction words; they are little-endian in memory, as on the host.
    #[cfg(target_arch = "aarch64")]
    pub fn write(&self, offset: usize, words: &[u32]) {
        let bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr() as *const u8, core::mem::size_of_val(words))
        };
        self.write_bytes(offset, bytes);
    }

    /// Replaces one aligned 32-bit word of code with a single atomic store, for patching code
    /// other threads may be executing (a block link): they run either the old word or the new,
    /// never a mix. Same write protection and cache handling as `write_bytes`.
    pub fn write_word(&self, offset: usize, word: u32) {
        self.patches().write(offset, word);
    }

    /// Starts a run of `write_word`s; like `writable`, only while holding the JIT's lock.
    pub fn patches(&self) -> WordPatches<'_> {
        WordPatches {
            memory: self,
            _writable: self.writable(),
            patched: [core::ptr::null(); PATCHES_PER_FLUSH],
            count: 0,
        }
    }

    /// The caller holds a `writable` scope and flushes.
    fn store_word(&self, offset: usize, word: u32) -> *const u32 {
        assert!(
            offset.is_multiple_of(core::mem::size_of::<u32>())
                && offset
                    .checked_add(core::mem::size_of::<u32>())
                    .is_some_and(|end| end <= self.len),
            "word write at offset {offset:#x} is misaligned or outside the {}-byte mapping",
            self.len
        );
        self.copy
            .write(offset, core::mem::size_of::<u32>(), |base| unsafe {
                core::sync::atomic::AtomicU32::from_ptr(base.add(offset) as *mut u32)
                    .store(word, core::sync::atomic::Ordering::Release);
            });
        unsafe { self.ptr.add(offset) as *const u32 }
    }

    /// Replaces one aligned 64-bit word inside generated code (a cross-page link's expected host
    /// page) with a single atomic store. On aarch64 generated code loads the word, so the
    /// instruction cache need not hear of it. On x86-64 it is the immediate of a `movabs`, which
    /// is code: native caches are coherent, but Rosetta has to be told that its translation of
    /// it is stale, or the link would never be taken.
    pub fn write_u64(&self, offset: usize, value: u64) {
        assert!(
            offset.is_multiple_of(core::mem::size_of::<u64>())
                && offset
                    .checked_add(core::mem::size_of::<u64>())
                    .is_some_and(|end| end <= self.len),
            "u64 write at offset {offset:#x} is misaligned or outside the {}-byte mapping",
            self.len
        );
        unsafe {
            let _writable = self.writable();
            self.copy
                .write(offset, core::mem::size_of::<u64>(), |base| {
                    core::sync::atomic::AtomicU64::from_ptr(base.add(offset) as *mut u64)
                        .store(value, core::sync::atomic::Ordering::Release);
                });
            #[cfg(not(target_arch = "aarch64"))]
            {
                imp::flush(self.ptr.add(offset), core::mem::size_of::<u64>());
                self.copy.flush(offset, core::mem::size_of::<u64>());
            }
        }
    }

    /// Makes the region writable for this thread only, copies, restores execute permission and
    /// flushes the instruction cache (see `imp`).
    pub fn write_bytes(&self, offset: usize, bytes: &[u8]) {
        // `checked_add`: a wrapped sum would pass the check and write outside the mapping.
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.len),
            "write of {} bytes at offset {offset:#x} is outside the {}-byte mapping",
            bytes.len(),
            self.len
        );
        unsafe {
            let writable = self.writable();
            self.copy.write(offset, bytes.len(), |base| {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(offset), bytes.len());
            });
            drop(writable);
            imp::flush(self.ptr.add(offset), bytes.len());
            self.copy.flush(offset, bytes.len());
        }
    }
}

/// Makes this core drop anything it fetched ahead of the point where it starts running code
/// another core wrote or rewrote. The writer's cache maintenance reaches every core, but a core
/// that already had stale instructions in its pipeline needs this (aarch64 only: x86 fetches are
/// coherent). Called where a vCPU first takes a block it did not write itself.
pub(crate) fn instruction_barrier() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("isb", options(nomem, nostack, preserves_flags));
    }
}

#[cfg(unix)]
mod imp {
    use super::{CodeCopy, ExecMem};
    use std::ffi::c_void;

    // On every Apple OS, not just macOS: the iOS device SDK's libSystem has no `__clear_cache`
    // (the simulator's does), so a device build would fail to link.
    #[cfg(target_vendor = "apple")]
    unsafe extern "C" {
        fn sys_icache_invalidate(start: *mut c_void, len: usize);
    }
    #[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
    unsafe extern "C" {
        fn __clear_cache(start: *mut c_void, end: *mut c_void);
    }

    /// Apple Silicon only allows RWX anonymous memory mapped `MAP_JIT`; hardened-runtime
    /// binaries also need the allow-jit entitlement (`docs/plans/06-jit.md`).
    #[cfg(target_os = "macos")]
    const PLATFORM_MMAP_FLAGS: i32 = libc::MAP_JIT;
    #[cfg(not(target_os = "macos"))]
    const PLATFORM_MMAP_FLAGS: i32 = 0;

    /// iOS, iPadOS, tvOS and visionOS give an App Store app no executable memory, and asking
    /// cannot be relied on to fail: on an iPad Pro (M2, iPadOS 27.2.1) a debug build installed by
    /// Xcode gets the RWX `mmap`, but the pages are not executable, and `jit_probe`'s call into
    /// them is a SIGBUS (KERN_PROTECTION_FAILURE) that kills the app instead of `false`. Refuse
    /// before mapping so `JitMode::On` reports `JitUnavailable` and the app falls back to the
    /// interpreter (`docs/plans/28-apple.md`).
    const PLATFORM_ALLOWS_EXECUTABLE_MEMORY: bool =
        !cfg!(all(target_vendor = "apple", not(target_os = "macos")));

    impl ExecMem {
        pub fn new(len: usize) -> Option<ExecMem> {
            if !PLATFORM_ALLOWS_EXECUTABLE_MEMORY {
                return None;
            }
            #[cfg(all(test, target_os = "macos", target_arch = "x86_64"))]
            if let Some(ptr) = retired::take(len) {
                return Some(ExecMem {
                    ptr,
                    len,
                    supplied: None,
                    writable: core::sync::atomic::AtomicBool::new(false),
                    copy: CodeCopy::new(ptr, len),
                });
            }
            let mapping = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | PLATFORM_MMAP_FLAGS,
                    -1,
                    0,
                )
            };
            if mapping == libc::MAP_FAILED || mapping.is_null() {
                return None;
            }
            Some(ExecMem {
                ptr: mapping as *mut u8,
                len,
                supplied: None,
                writable: core::sync::atomic::AtomicBool::new(false),
                copy: CodeCopy::new(mapping as *mut u8, len),
            })
        }
    }

    impl Drop for ExecMem {
        fn drop(&mut self) {
            if self.supplied.is_some() {
                return;
            }
            #[cfg(all(test, target_os = "macos", target_arch = "x86_64"))]
            {
                retired::keep(self.ptr, self.len);
            }
            #[cfg(not(all(test, target_os = "macos", target_arch = "x86_64")))]
            unsafe {
                libc::munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }

    /// In a test process under Rosetta a code buffer is never unmapped but handed to the next
    /// one of its size. Rosetta keeps translations by address, and when one thread unmaps a
    /// buffer and another maps a new one there, it can run the old translation; rewriting a
    /// buffer that stays mapped is safe (`jit::serialize_jit_tests`, which only covers tests that
    /// ask for a turn: any test that starts a machine or calls `jit_probe` maps one too).
    #[cfg(all(test, target_os = "macos", target_arch = "x86_64"))]
    mod retired {
        use std::sync::Mutex;

        /// Buffers up to this size are zeroed for their next owner, like a new mapping. A JIT's
        /// are far larger and written before they are run.
        const ZEROED_SIZE: usize = 1 << 20;

        /// Address and size.
        static BUFFERS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

        pub fn take(len: usize) -> Option<*mut u8> {
            let mut buffers = BUFFERS.lock().unwrap();
            let index = buffers.iter().position(|&(_, size)| size == len)?;
            let ptr = buffers.swap_remove(index).0 as *mut u8;
            if len <= ZEROED_SIZE {
                // SAFETY: a mapping of `len` bytes whose owner gave it up.
                unsafe { core::ptr::write_bytes(ptr, 0, len) };
            }
            Some(ptr)
        }

        pub fn keep(ptr: *mut u8, len: usize) {
            BUFFERS.lock().unwrap().push((ptr as usize, len));
        }
    }

    /// `protect == false` makes MAP_JIT pages writable (and non-executable) for the calling
    /// thread only; `true` flips back. Only Apple Silicon has this per-thread W^X switch;
    /// elsewhere the mapping is simply RWX.
    pub unsafe fn set_write_protect(protect: bool) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        unsafe {
            libc::pthread_jit_write_protect_np(protect as i32);
        }
        let _ = protect;
    }

    /// aarch64 has split, non-coherent instruction and data caches, so freshly written code must
    /// be flushed before it runs. x86 caches are coherent and need nothing.
    pub unsafe fn flush(start: *mut u8, len: usize) {
        #[cfg(target_vendor = "apple")]
        unsafe {
            sys_icache_invalidate(start as *mut c_void, len);
        }
        #[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
        unsafe {
            __clear_cache(start as *mut c_void, start.add(len) as *mut c_void);
        }
        let _ = (start, len);
    }
}

/// A freestanding host (UEFI) maps nothing itself: the only executable memory is what the
/// embedder supplies through `MachineConfig::code_memory`, which it hands over already readable,
/// writable and executable, so there is no write protection to toggle.
#[cfg(freestanding)]
mod imp {
    use super::ExecMem;

    impl ExecMem {
        pub fn new(_len: usize) -> Option<ExecMem> {
            None
        }
    }

    pub unsafe fn set_write_protect(_protect: bool) {}

    /// `CTR_EL0` fields (Arm ARM D23.2.34): the smallest data and instruction cache lines as log2
    /// of 4-byte words, and IDC/DIC, which say the clean to the point of unification or the
    /// instruction cache invalidation is not needed for instruction-to-data coherence.
    #[cfg(target_arch = "aarch64")]
    const CTR_IMINLINE_MASK: u64 = 0xf;
    #[cfg(target_arch = "aarch64")]
    const CTR_DMINLINE_SHIFT: u32 = 16;
    #[cfg(target_arch = "aarch64")]
    const CTR_DMINLINE_MASK: u64 = 0xf;
    #[cfg(target_arch = "aarch64")]
    const CTR_IDC: u64 = 1 << 28;
    #[cfg(target_arch = "aarch64")]
    const CTR_DIC: u64 = 1 << 29;
    #[cfg(target_arch = "aarch64")]
    const CTR_LINE_UNIT_BYTES: usize = 4;

    /// What `__clear_cache` does on Linux, which a freestanding build has no libc for: clean the
    /// data cache to the point of unification, then invalidate the instruction cache, by line
    /// over `start..start + len` (Arm ARM B2.4.4, "Concurrent modification and execution of
    /// instructions"). The trailing `isb` only covers this core; others take
    /// `instruction_barrier` before running code they did not write.
    #[cfg(target_arch = "aarch64")]
    pub unsafe fn flush(start: *mut u8, len: usize) {
        let ctr: u64;
        unsafe {
            core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
        }
        let start = start as usize;
        let end = start + len;
        if ctr & CTR_IDC == 0 {
            let line = CTR_LINE_UNIT_BYTES << ((ctr >> CTR_DMINLINE_SHIFT) & CTR_DMINLINE_MASK);
            let mut address = start & !(line - 1);
            while address < end {
                unsafe {
                    core::arch::asm!("dc cvau, {}", in(reg) address, options(nostack, preserves_flags));
                }
                address += line;
            }
        }
        unsafe {
            core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        }
        if ctr & CTR_DIC == 0 {
            let line = CTR_LINE_UNIT_BYTES << (ctr & CTR_IMINLINE_MASK);
            let mut address = start & !(line - 1);
            while address < end {
                unsafe {
                    core::arch::asm!("ic ivau, {}", in(reg) address, options(nostack, preserves_flags));
                }
                address += line;
            }
            unsafe {
                core::arch::asm!("dsb ish", options(nostack, preserves_flags));
            }
        }
        unsafe {
            core::arch::asm!("isb", options(nostack, preserves_flags));
        }
    }

    /// x86 instruction fetch is coherent with stores.
    #[cfg(not(target_arch = "aarch64"))]
    pub unsafe fn flush(_start: *mut u8, _len: usize) {}
}

#[cfg(windows)]
mod imp {
    use super::{CodeCopy, ExecMem};
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    impl ExecMem {
        pub fn new(len: usize) -> Option<ExecMem> {
            let mapping = unsafe {
                VirtualAlloc(
                    core::ptr::null(),
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            };
            if mapping.is_null() {
                return None;
            }
            Some(ExecMem {
                ptr: mapping as *mut u8,
                len,
                supplied: None,
                writable: core::sync::atomic::AtomicBool::new(false),
                copy: CodeCopy::new(mapping as *mut u8, len),
            })
        }
    }

    impl Drop for ExecMem {
        fn drop(&mut self) {
            if self.supplied.is_some() {
                return;
            }
            unsafe {
                VirtualFree(self.ptr as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    pub unsafe fn set_write_protect(_protect: bool) {}

    pub unsafe fn flush(start: *mut u8, len: usize) {
        unsafe {
            FlushInstructionCache(GetCurrentProcess(), start as *const _, len);
        }
    }
}

/// One page on Apple Silicon (16 KiB); the probe only needs a small mapping.
const PROBE_MAPPING_SIZE: usize = 16384;
/// aarch64 `ret`.
#[cfg(target_arch = "aarch64")]
const AARCH64_RET: u32 = 0xd65f_03c0;
/// x86-64 `ret`.
#[cfg(target_arch = "x86_64")]
const X86_RET: u8 = 0xc3;

/// Actually maps memory, writes a `ret` and calls it. Checks the whole path (the OS allows RWX
/// or MAP_JIT mappings, the write switch and cache flush work), not just that mmap succeeded.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn jit_probe() -> bool {
    ExecMem::new(PROBE_MAPPING_SIZE).is_some_and(|mem| runs_code(&mem))
}

/// Writes a `ret` at the start of `mem` and calls it. Memory that is not executable faults here,
/// once, rather than in the middle of a guest boot; the JIT overwrites the `ret` later.
#[cfg(target_arch = "aarch64")]
pub(crate) fn runs_code(mem: &ExecMem) -> bool {
    mem.write(0, &[AARCH64_RET]);
    let entry: extern "C" fn() = unsafe { core::mem::transmute(mem.base() as usize) };
    entry();
    true
}

/// See the aarch64 variant.
#[cfg(target_arch = "x86_64")]
pub(crate) fn runs_code(mem: &ExecMem) -> bool {
    mem.write_bytes(0, &[X86_RET]);
    let entry: extern "C" fn() = unsafe { core::mem::transmute(mem.base() as usize) };
    entry();
    true
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) fn jit_probe() -> bool {
    false
}

/// Smallest unit `madvise` takes; the kernel finds the 2 MiB-aligned extents inside by itself.
#[cfg(target_os = "linux")]
const ADVISE_ALIGNMENT: usize = 4096;

/// Asks Linux to back `memory` with transparent huge pages, as QEMU does for guest RAM
/// (`-machine memory-backend` THP, `MADV_HUGEPAGE`): one host TLB entry then covers 2 MiB of
/// guest RAM, which is what makes guest memory-bound loops cheap. Call it before the first touch,
/// or the pages already faulted in stay small until khugepaged merges them. Best effort: a kernel
/// with THP set to `never` refuses and nothing changes. No other host has an equivalent.
#[cfg(target_os = "linux")]
pub(crate) fn advise_huge_pages(memory: &mut [u8]) {
    let start = memory.as_mut_ptr() as usize;
    let first = start.next_multiple_of(ADVISE_ALIGNMENT);
    let end = (start + memory.len()) & !(ADVISE_ALIGNMENT - 1);
    if end <= first {
        return;
    }
    unsafe {
        libc::madvise(first as *mut libc::c_void, end - first, libc::MADV_HUGEPAGE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAPPING_BYTES: usize = PROBE_MAPPING_SIZE;
    const PAGE_ALIGNMENT: u64 = 4096;
    const RETURNED_VALUE: u32 = 42;
    const PATCHED_RETURN_VALUE: u32 = 43;

    fn mapping() -> ExecMem {
        ExecMem::new(MAPPING_BYTES).expect("the host must allow an executable mapping")
    }

    fn contents(mem: &ExecMem, offset: usize, len: usize) -> Vec<u8> {
        unsafe { core::slice::from_raw_parts((mem.ptr as *const u8).add(offset), len).to_vec() }
    }

    /// What a VM would run of `mem`, once it asked for it.
    #[cfg(all(host_mmu, unix))]
    fn copied(mem: &ExecMem) -> Vec<u8> {
        let copy = code_copy::find(mem.base(), mem.len as u64).expect("the buffer is registered");
        let start = copy.address_of(mem.base()).unwrap();
        assert_ne!(start, mem.base());
        unsafe { core::slice::from_raw_parts(start as *const u8, mem.len).to_vec() }
    }

    #[cfg(all(host_mmu, unix))]
    #[test]
    fn the_copy_has_every_write_made_before_and_after_it_started() {
        let mem = ExecMem::new(3 * MAPPING_BYTES).unwrap();
        mem.write_bytes(MAPPING_BYTES - 2, &[1, 2, 3, 4]);
        mem.write_word(2 * MAPPING_BYTES + 8, 0x1234_5678);
        let before = copied(&mem);
        assert_eq!(before, contents(&mem, 0, mem.len));
        assert_eq!(before[MAPPING_BYTES - 2..][..4], [1, 2, 3, 4]);
        mem.write_bytes(5, &[9; 40]);
        mem.write_u64(MAPPING_BYTES, 0x1122_3344_5566_7788);
        let mut patches = mem.patches();
        for index in 0..2 * PATCHES_PER_FLUSH {
            patches.write(2 * MAPPING_BYTES + 4 * index, index as u32 + 1);
        }
        drop(patches);
        mem.write_bytes(mem.len, &[]);
        let after = copied(&mem);
        assert_eq!(after, contents(&mem, 0, mem.len));
        assert_eq!(after[2 * MAPPING_BYTES + 4 * PATCHES_PER_FLUSH], 21);
    }

    #[cfg(all(host_mmu, unix))]
    #[test]
    fn a_copy_is_found_by_any_address_of_its_buffer_while_that_lives() {
        let mem = mapping();
        let other = mapping();
        let copy = code_copy::find(mem.base() + 4096, 4096).unwrap();
        let start = copy.address_of(mem.base()).unwrap();
        assert_eq!(copy.address_of(mem.base() + 4096), Some(start + 4096));
        assert!(code_copy::find(mem.base() + 4096, MAPPING_BYTES as u64).is_none());
        assert!(code_copy::find(u64::MAX, 2).is_none());
        assert!(!std::sync::Arc::ptr_eq(
            &copy,
            &code_copy::find(other.base(), 1).unwrap()
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn advising_huge_pages_keeps_the_memory_intact_for_any_slice() {
        let mut ram = vec![0u8; 8 << 20];
        advise_huge_pages(&mut ram);
        ram[12345] = 7;
        assert_eq!(ram[12345], 7);
        advise_huge_pages(&mut ram[..0]);
        advise_huge_pages(&mut ram[1..3]);
    }

    #[cfg(all(
        any(target_arch = "aarch64", target_arch = "x86_64"),
        not(all(target_vendor = "apple", not(target_os = "macos")))
    ))]
    #[test]
    fn probe_succeeds_on_a_host_with_a_jit_backend() {
        assert!(jit_probe());
    }

    #[cfg(all(target_vendor = "apple", not(target_os = "macos")))]
    #[test]
    fn probe_fails_without_mapping_on_apple_mobile_systems() {
        assert!(ExecMem::new(PROBE_MAPPING_SIZE).is_none());
        assert!(!jit_probe());
    }

    #[test]
    fn a_new_mapping_is_page_aligned_zeroed_and_as_long_as_asked() {
        let mem = mapping();
        assert_eq!(mem.len(), MAPPING_BYTES);
        assert_ne!(mem.base(), 0);
        assert_eq!(mem.base() % PAGE_ALIGNMENT, 0);
        assert!(
            contents(&mem, 0, MAPPING_BYTES)
                .iter()
                .all(|&byte| byte == 0)
        );
    }

    #[test]
    fn write_bytes_lands_at_the_offset_and_nowhere_else() {
        let mem = mapping();
        mem.write_bytes(100, &[1, 2, 3, 4]);
        let all = contents(&mem, 0, MAPPING_BYTES);
        assert_eq!(&all[100..104], [1, 2, 3, 4]);
        assert!(all[..100].iter().all(|&byte| byte == 0));
        assert!(all[104..].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn writes_can_be_repeated_and_overwrite_earlier_ones() {
        let mem = mapping();
        mem.write_bytes(0, &[1, 1, 1, 1]);
        mem.write_bytes(2, &[2, 2]);
        assert_eq!(contents(&mem, 0, 4), [1, 1, 2, 2]);
    }

    #[test]
    fn patches_land_at_once_and_go_on_past_one_flush() {
        const PATCHES: usize = 2 * PATCHES_PER_FLUSH + 1;
        let mem = mapping();
        let mut patches = mem.patches();
        for index in 0..PATCHES {
            patches.write(4 * index, index as u32 + 1);
        }
        assert_eq!(patches.count, 1);
        let written = contents(&mem, 0, 4 * PATCHES);
        drop(patches);
        for (index, word) in written.chunks(4).enumerate() {
            assert_eq!(word, (index as u32 + 1).to_le_bytes());
        }
    }

    #[test]
    fn writing_the_last_byte_and_nothing_at_the_end_are_allowed() {
        let mem = mapping();
        mem.write_bytes(MAPPING_BYTES - 1, &[9]);
        mem.write_bytes(MAPPING_BYTES, &[]);
        assert_eq!(contents(&mem, MAPPING_BYTES - 1, 1), [9]);
    }

    #[test]
    #[should_panic(expected = "outside the")]
    fn writing_one_byte_past_the_end_is_refused() {
        mapping().write_bytes(MAPPING_BYTES - 1, &[1, 2]);
    }

    #[test]
    #[should_panic(expected = "outside the")]
    fn an_offset_past_the_end_is_refused() {
        mapping().write_bytes(MAPPING_BYTES + 1, &[]);
    }

    #[test]
    #[should_panic(expected = "outside the")]
    fn an_offset_that_wraps_the_address_space_is_refused_not_written() {
        // `usize::MAX + 1` wraps to 0, which a plain `+` would accept.
        mapping().write_bytes(usize::MAX, &[1]);
    }

    #[cfg(unix)]
    #[test]
    fn an_empty_or_absurd_mapping_is_refused_not_panicked_on() {
        assert!(ExecMem::new(0).is_none());
        assert!(ExecMem::new(usize::MAX / 2).is_none());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn generated_code_runs_and_can_be_patched_and_rerun() {
        // mov eax, imm32; ret
        let code = |value: u32| {
            let mut bytes = vec![0xb8];
            bytes.extend_from_slice(&value.to_le_bytes());
            bytes.push(X86_RET);
            bytes
        };
        let mem = mapping();
        mem.write_bytes(0, &code(RETURNED_VALUE));
        let entry: extern "C" fn() -> u32 = unsafe { core::mem::transmute(mem.base() as usize) };
        assert_eq!(entry(), RETURNED_VALUE);
        mem.write_bytes(0, &code(PATCHED_RETURN_VALUE));
        assert_eq!(entry(), PATCHED_RETURN_VALUE);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn generated_code_runs_and_can_be_patched_and_rerun() {
        // mov w0, #imm16; ret
        let code = |value: u32| [0x5280_0000 | (value << 5), AARCH64_RET];
        let mem = mapping();
        mem.write(0, &code(RETURNED_VALUE));
        let entry: extern "C" fn() -> u32 = unsafe { core::mem::transmute(mem.base() as usize) };
        assert_eq!(entry(), RETURNED_VALUE);
        mem.write(0, &code(PATCHED_RETURN_VALUE));
        assert_eq!(entry(), PATCHED_RETURN_VALUE);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn instruction_words_are_stored_little_endian_at_a_word_offset() {
        let mem = mapping();
        mem.write(8, &[0x0403_0201, 0x0807_0605]);
        assert_eq!(contents(&mem, 8, 8), [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn each_mapping_is_independent() {
        let (first, second) = (mapping(), mapping());
        assert_ne!(first.base(), second.base());
        first.write_bytes(0, &[0xaa]);
        assert_eq!(contents(&second, 0, 1), [0]);
    }

    #[test]
    fn mappings_can_be_used_from_another_thread() {
        let mem = mapping();
        let handle = std::thread::spawn(move || {
            mem.write_bytes(0, &[7]);
            contents(&mem, 0, 1)
        });
        assert_eq!(handle.join().unwrap(), [7]);
    }

    #[test]
    fn write_word_replaces_exactly_one_aligned_word() {
        let mem = mapping();
        mem.write_bytes(0, &[0xff; 16]);
        mem.write_word(8, 0x1122_3344);
        let all = contents(&mem, 0, 16);
        assert_eq!(&all[8..12], 0x1122_3344u32.to_le_bytes());
        assert!(all[..8].iter().all(|&byte| byte == 0xff));
        assert!(all[12..].iter().all(|&byte| byte == 0xff));
    }

    /// Writes inside a scope, nested or not, land; closing the outer scope puts protection back
    /// so a later write lifts it again on its own.
    #[test]
    fn writes_inside_nested_writable_scopes_land_and_the_scope_closes() {
        let mem = mapping();
        {
            let _outer = mem.writable();
            mem.write_word(0, 0x1111_1111);
            {
                let _inner = mem.writable();
                mem.write_bytes(4, &[0x22; 4]);
            }
            assert!(mem.writable.load(core::sync::atomic::Ordering::Relaxed));
            mem.write_u64(8, 0x3333_3333_3333_3333);
        }
        assert!(!mem.writable.load(core::sync::atomic::Ordering::Relaxed));
        mem.write_word(16, 0x4444_4444);
        let all = contents(&mem, 0, 20);
        assert_eq!(&all[..4], 0x1111_1111u32.to_le_bytes());
        assert_eq!(&all[4..8], [0x22; 4]);
        assert_eq!(&all[8..16], 0x3333_3333_3333_3333u64.to_le_bytes());
        assert_eq!(&all[16..20], 0x4444_4444u32.to_le_bytes());
    }

    #[test]
    fn write_word_can_write_the_first_and_the_last_word_and_repeat() {
        let mem = mapping();
        mem.write_word(0, 1);
        mem.write_word(MAPPING_BYTES - 4, 2);
        mem.write_word(0, 3);
        assert_eq!(contents(&mem, 0, 4), 3u32.to_le_bytes());
        assert_eq!(contents(&mem, MAPPING_BYTES - 4, 4), 2u32.to_le_bytes());
    }

    #[test]
    #[should_panic(expected = "misaligned")]
    fn write_word_refuses_an_offset_that_is_not_word_aligned() {
        mapping().write_word(2, 1);
    }

    #[test]
    #[should_panic(expected = "outside the")]
    fn write_word_refuses_a_word_that_ends_past_the_mapping() {
        mapping().write_word(MAPPING_BYTES, 1);
    }

    #[test]
    #[should_panic(expected = "misaligned or outside")]
    fn write_word_refuses_an_offset_that_wraps_the_address_space() {
        mapping().write_word(usize::MAX - 3, 1);
    }

    #[test]
    fn instruction_barrier_can_be_called_anywhere_any_number_of_times() {
        for _ in 0..1000 {
            instruction_barrier();
        }
    }

    /// The code a patched word changes: aarch64 `mov w0, #value; ret`, x86-64
    /// `mov eax, value; ret` placed so the immediate is the aligned word at offset 4.
    const PATCH_OFFSET: usize = 4;
    #[cfg(target_arch = "x86_64")]
    const X86_NOP: u8 = 0x90;

    fn install_patchable_function(mem: &ExecMem, value: u32) {
        #[cfg(target_arch = "aarch64")]
        {
            mem.write(0, &[0x5280_0000 | (value << 5), AARCH64_RET]);
        }
        #[cfg(target_arch = "x86_64")]
        {
            let mut bytes = vec![X86_NOP, X86_NOP, X86_NOP, 0xb8];
            bytes.extend_from_slice(&value.to_le_bytes());
            bytes.push(X86_RET);
            mem.write_bytes(0, &bytes);
        }
    }

    /// The word that makes the function return `value`.
    fn patched_word(value: u32) -> u32 {
        #[cfg(target_arch = "aarch64")]
        {
            0x5280_0000 | (value << 5)
        }
        #[cfg(target_arch = "x86_64")]
        {
            value
        }
    }

    fn patch_offset() -> usize {
        if cfg!(target_arch = "aarch64") {
            0
        } else {
            PATCH_OFFSET
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn a_patched_word_changes_what_the_function_returns() {
        let mem = mapping();
        install_patchable_function(&mem, RETURNED_VALUE);
        #[cfg(target_arch = "x86_64")]
        let entry: extern "C" fn() -> u32 =
            unsafe { core::mem::transmute(mem.base() as usize + 3) };
        #[cfg(target_arch = "aarch64")]
        let entry: extern "C" fn() -> u32 = unsafe { core::mem::transmute(mem.base() as usize) };
        assert_eq!(entry(), RETURNED_VALUE);
        mem.write_word(patch_offset(), patched_word(PATCHED_RETURN_VALUE));
        assert_eq!(entry(), PATCHED_RETURN_VALUE);
    }

    /// Link patching: a thread runs a function in a loop while another keeps rewriting its
    /// word. Every call returns one of the two values, never a mix of them: the store is atomic
    /// for instruction fetch too.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn a_word_patched_under_a_running_thread_is_never_seen_half_written() {
        use core::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        // Values whose bytes differ everywhere, so a torn immediate would show.
        const FIRST: u32 = 0x1111;
        const SECOND: u32 = 0x2222;
        let mem = Arc::new(mapping());
        install_patchable_function(&mem, FIRST);
        let done = Arc::new(AtomicBool::new(false));
        let runner = {
            let (mem, done) = (mem.clone(), done.clone());
            std::thread::spawn(move || {
                #[cfg(target_arch = "x86_64")]
                let offset = 3;
                #[cfg(target_arch = "aarch64")]
                let offset = 0;
                let entry: extern "C" fn() -> u32 =
                    unsafe { core::mem::transmute(mem.base() as usize + offset) };
                let mut seen = std::collections::BTreeSet::new();
                while !done.load(Ordering::Relaxed) {
                    seen.insert(entry());
                }
                seen
            })
        };
        for round in 0..20_000 {
            let value = if round % 2 == 0 { SECOND } else { FIRST };
            mem.write_word(patch_offset(), patched_word(value));
        }
        done.store(true, Ordering::Relaxed);
        let seen = runner.join().unwrap();
        assert!(seen.is_subset(&[FIRST, SECOND].into()), "{seen:x?}");
    }
}
