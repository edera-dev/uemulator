//! A copy of the code buffer that is plain memory, for a VM on macOS to run
//! (`jit/host_mmu/hvf/`, `docs/plans/53-host-mmu-vm.md`).
//!
//! **Never give Hypervisor.framework the code buffer itself.** On Apple Silicon the kernel panics,
//! taking the whole Mac down, when a VM first touches a page of a `MAP_JIT` or otherwise
//! executable mapping: such pages have a type of their own in the page-table monitor (SPTM), which
//! a VM's second-stage tables may not hold. Another mapping of the same pages has the same type,
//! so an alias is no way out. Memory the host never executes may be executable in the VM.
//!
//! The copy starts when a VM first asks for it and from then on every write to the buffer is made
//! twice. That works because all of them go through `ExecMem`: generated code only reads the
//! buffer, which macOS makes read-only for a thread that runs it.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::vec::Vec;

/// What `State::written` counts in. Any size does; this is the page size of Apple Silicon, so a
/// start touches no page of the copy for nothing.
const TRACKED_BYTES: usize = 16 << 10;

pub(crate) struct CodeCopy {
    /// The code buffer.
    original: usize,
    length: usize,
    state: Mutex<State>,
}

struct State {
    /// Which `TRACKED_BYTES` of the buffer were ever written, a bit each.
    written: Vec<u64>,
    copy: Option<Mapping>,
}

/// Anonymous private memory that was never executable.
struct Mapping {
    base: usize,
    length: usize,
}

impl Mapping {
    fn new(length: usize) -> Option<Mapping> {
        // SAFETY: a new mapping, at an address of the kernel's choice.
        let base = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        (base != libc::MAP_FAILED).then_some(Mapping {
            base: base as usize,
            length,
        })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: mapped by `new`, and nothing refers to it any more.
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.length) };
    }
}

/// The buffers that could be copied, so that a VM can find the one at an address it is to map.
/// Global for want of a way from there to the `Jit` that owns the buffer.
static BUFFERS: Mutex<Vec<Weak<CodeCopy>>> = Mutex::new(Vec::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The buffer that has all of `start..start + length`.
pub(crate) fn find(start: u64, length: u64) -> Option<Arc<CodeCopy>> {
    let end = start.checked_add(length)?;
    lock(&BUFFERS)
        .iter()
        .filter_map(Weak::upgrade)
        .find(|buffer| {
            let first = buffer.original as u64;
            first <= start && end <= first + buffer.length as u64
        })
}

impl CodeCopy {
    /// For the code buffer of `length` bytes at `original`, which outlives every use but `base`.
    pub fn new(original: *mut u8, length: usize) -> Arc<CodeCopy> {
        let words = length.div_ceil(TRACKED_BYTES).div_ceil(u64::BITS as usize);
        let buffer = Arc::new(CodeCopy {
            original: original as usize,
            length,
            state: Mutex::new(State {
                written: vec![0; words],
                copy: None,
            }),
        });
        let mut buffers = lock(&BUFFERS);
        buffers.retain(|buffer| buffer.strong_count() != 0);
        buffers.push(Arc::downgrade(&buffer));
        buffer
    }

    /// Where the copy has what the buffer has at `original`. Starts the copy if there is none:
    /// from here on it is complete, and stays so. The caller keeps the `Arc` for as long as it
    /// uses the address, and calls this only while the buffer's owner is alive.
    pub fn address_of(&self, original: u64) -> Option<u64> {
        let mut state = lock(&self.state);
        if state.copy.is_none() {
            let copy = Mapping::new(self.length)?;
            for tracked in 0..self.length.div_ceil(TRACKED_BYTES) {
                if state.written[tracked / 64] & 1 << (tracked % 64) == 0 {
                    continue;
                }
                let offset = tracked * TRACKED_BYTES;
                let bytes = TRACKED_BYTES.min(self.length - offset);
                // SAFETY: inside both mappings. Nothing writes the buffer: a writer has the lock.
                unsafe {
                    let target = (copy.base + offset) as *mut u8;
                    core::ptr::copy_nonoverlapping(
                        (self.original + offset) as *const u8,
                        target,
                        bytes,
                    );
                    super::imp::flush(target, bytes);
                }
            }
            state.copy = Some(copy);
        }
        let copy = state.copy.as_ref()?;
        Some(copy.base as u64 + (original - self.original as u64))
    }

    /// Does `write` to the buffer, whose base it is given, and then the same to the copy. The
    /// caller flushes the buffer's instruction cache and calls `flush` or `flush_words`.
    ///
    /// The buffer's order of writes is the copy's too, so what makes a patch safe there does
    /// here: the code a link leads to was complete, flushed and in both before the link is
    /// written, by one store in each.
    pub fn write(&self, offset: usize, length: usize, write: impl Fn(*mut u8)) {
        if length == 0 {
            return;
        }
        let mut state = lock(&self.state);
        for tracked in offset / TRACKED_BYTES..=(offset + length - 1) / TRACKED_BYTES {
            state.written[tracked / 64] |= 1 << (tracked % 64);
        }
        write(self.original as *mut u8);
        if let Some(copy) = &state.copy {
            write(copy.base as *mut u8);
        }
    }

    /// Makes the VMs see `length` bytes of code written at `offset`. By the copy's own address:
    /// `ic ivau` finds cache lines by the physical address behind the one it is given, and the
    /// copy's is another than the buffer's.
    pub fn flush(&self, offset: usize, length: usize) {
        if let Some(copy) = &lock(&self.state).copy {
            // SAFETY: the caller wrote there.
            unsafe { super::imp::flush((copy.base + offset) as *mut u8, length) };
        }
    }

    /// `flush` for single words, given by their addresses in the buffer.
    pub fn flush_words(&self, words: &[*const u32]) {
        if let Some(copy) = &lock(&self.state).copy {
            let mut copied = [core::ptr::null(); super::PATCHES_PER_FLUSH];
            let copied = &mut copied[..words.len()];
            for (copied, &word) in copied.iter_mut().zip(words) {
                *copied = (copy.base + (word as usize - self.original)) as *const u32;
            }
            // SAFETY: inside the copy, as the words are inside the buffer.
            unsafe { super::flush_words(copied) };
        }
    }
}
