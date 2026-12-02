//! The global allocator. The `uefi` crate's own calls the firmware's `AllocatePool`, which only
//! the boot processor may do: with vCPU threads on the other processors (`mp.rs`) every `Vec` they
//! grow would call into the firmware from the wrong CPU. So the heap is memory taken from the
//! firmware up front (`extend`, on the boot processor) and handed out by `talc` under a spinlock,
//! from any processor.
//!
//! The boot processor keeps two firmware paths: blocks of `LARGE_BYTES` and more (guest RAM, the
//! JIT's tables) come straight from `AllocatePages`, so the shared heap need not be sized for
//! them, and anything the heap cannot hold falls back to `AllocatePool`. A block is given back
//! by where its address lies, so either path can free what the other allocated. Firmware memory
//! freed on another processor is leaked rather than freed from there; nothing does that on
//! purpose (guest RAM and the JIT's buffer are made and dropped by the machine on the boot
//! processor).

use core::alloc::{GlobalAlloc, Layout};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use talc::TalcLock;
use talc::source::Manual;
use uefi::boot::{self, AllocateType, MemoryType};

const PAGE_SIZE: usize = 4096;
/// Blocks this big go to the firmware's page allocator when the boot processor asks.
const LARGE_BYTES: usize = 16 << 20;
/// How many separate regions the heap can be made of (`extend` calls).
const MAX_REGIONS: usize = 16;
/// No processor id yet: everything runs on the boot processor until `init` records its id.
const UNKNOWN_PROCESSOR: u64 = u64::MAX;

#[global_allocator]
static ALLOCATOR: Allocator = Allocator {
    heap: TalcLock::new(Manual),
    regions: [const { Region::empty() }; MAX_REGIONS],
    region_count: AtomicUsize::new(0),
    boot_processor: AtomicU64::new(UNKNOWN_PROCESSOR),
    leaked_bytes: AtomicUsize::new(0),
};

struct Region {
    start: AtomicUsize,
    end: AtomicUsize,
}

impl Region {
    const fn empty() -> Region {
        Region {
            start: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
        }
    }
}

struct Allocator {
    heap: TalcLock<spinning_top::RawSpinlock, Manual>,
    /// The memory `heap` was given, published before `heap` can hand any of it out.
    regions: [Region; MAX_REGIONS],
    region_count: AtomicUsize,
    boot_processor: AtomicU64,
    leaked_bytes: AtomicUsize,
}

/// The processor this runs on, as the hardware names it: the affinity fields of `MPIDR_EL1`,
/// or the initial APIC id. Cheap, and needs no firmware.
#[cfg(target_arch = "aarch64")]
pub fn processor_id() -> u64 {
    /// Aff3 (bits 39:32) and Aff2..Aff0 (bits 23:0); bit 31 is RES1 and bit 30 (U) and 24 (MT)
    /// describe the system rather than the core.
    const AFFINITY_MASK: u64 = 0xff_00ff_ffff;
    let mpidr: u64;
    unsafe {
        core::arch::asm!("mrs {}, mpidr_el1", out(reg) mpidr, options(nomem, nostack, preserves_flags));
    }
    mpidr & AFFINITY_MASK
}

/// The processor's x2APIC ID (CPUID leaf 0xB, EDX) where the CPU reports one, else its 8-bit
/// initial APIC ID (CPUID.1:EBX bits 31:24). The 8-bit ID alone repeats every 256 processors:
/// on a two-socket server an AP would pass for the boot processor and call the firmware.
#[cfg(target_arch = "x86_64")]
pub fn processor_id() -> u64 {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    const EXTENDED_TOPOLOGY_LEAF: u32 = 0xb;
    const INITIAL_APIC_ID_SHIFT: u32 = 24;
    if __cpuid(0).eax >= EXTENDED_TOPOLOGY_LEAF {
        let topology = __cpuid_count(EXTENDED_TOPOLOGY_LEAF, 0);
        // EBX 0 means the leaf is not implemented (SDM vol. 2A, CPUID leaf 0BH).
        if topology.ebx != 0 {
            return topology.edx as u64;
        }
    }
    (__cpuid(1).ebx >> INITIAL_APIC_ID_SHIFT) as u64
}

/// Records the calling processor as the one that may call the firmware. Call it first thing.
pub fn init() {
    ALLOCATOR
        .boot_processor
        .store(processor_id(), Ordering::Release);
}

/// Whether the firmware may be called from here.
pub fn on_boot_processor() -> bool {
    match ALLOCATOR.boot_processor.load(Ordering::Acquire) {
        UNKNOWN_PROCESSOR => true,
        boot => boot == processor_id(),
    }
}

/// Gives the shared heap `bytes` more of the firmware's memory. Boot processor only.
pub fn extend(bytes: usize) -> Result<(), &'static str> {
    if !on_boot_processor() {
        return Err("the heap can only grow on the boot processor");
    }
    let index = ALLOCATOR.region_count.load(Ordering::Acquire);
    if index == MAX_REGIONS {
        return Err("the heap has no room for another region");
    }
    let pages = bytes.div_ceil(PAGE_SIZE);
    let base = boot::allocate_pages(AllocateType::AnyPages, MemoryType::LOADER_DATA, pages)
        .map_err(|_| "the firmware has no memory for the heap")?;
    let start = base.as_ptr() as usize;
    let region = &ALLOCATOR.regions[index];
    region.start.store(start, Ordering::Relaxed);
    region
        .end
        .store(start + pages * PAGE_SIZE, Ordering::Relaxed);
    // Published before the heap can hand out a block from it, so `dealloc` on any processor
    // finds the region of every block the heap returns.
    ALLOCATOR.region_count.store(index + 1, Ordering::Release);
    unsafe {
        ALLOCATOR
            .heap
            .lock()
            .claim(base.as_ptr(), pages * PAGE_SIZE)
    }
    .map(|_| ())
    .ok_or("the heap refused the region")
}

/// Firmware memory freed off the boot processor and so never given back.
#[allow(dead_code)]
pub fn leaked_bytes() -> usize {
    ALLOCATOR.leaked_bytes.load(Ordering::Relaxed)
}

impl Allocator {
    fn in_heap(&self, pointer: *mut u8) -> bool {
        let address = pointer as usize;
        let count = self.region_count.load(Ordering::Acquire);
        self.regions[..count].iter().any(|region| {
            (region.start.load(Ordering::Relaxed)..region.end.load(Ordering::Relaxed))
                .contains(&address)
        })
    }

    fn firmware_pages(layout: Layout) -> bool {
        layout.size() >= LARGE_BYTES && layout.align() <= PAGE_SIZE
    }

    unsafe fn firmware_alloc(&self, layout: Layout) -> *mut u8 {
        if Self::firmware_pages(layout) {
            let pages = layout.size().div_ceil(PAGE_SIZE);
            return boot::allocate_pages(AllocateType::AnyPages, MemoryType::LOADER_DATA, pages)
                .map_or(ptr::null_mut(), NonNull::as_ptr);
        }
        unsafe { uefi::allocator::Allocator.alloc(layout) }
    }
}

unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let boot = on_boot_processor();
        if boot && Self::firmware_pages(layout) {
            return unsafe { self.firmware_alloc(layout) };
        }
        let pointer = unsafe { self.heap.alloc(layout) };
        if pointer.is_null() && boot {
            return unsafe { self.firmware_alloc(layout) };
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        if self.in_heap(pointer) {
            return unsafe { self.heap.dealloc(pointer, layout) };
        }
        if !on_boot_processor() {
            self.leaked_bytes
                .fetch_add(layout.size(), Ordering::Relaxed);
            return;
        }
        if Self::firmware_pages(layout) {
            let pages = layout.size().div_ceil(PAGE_SIZE);
            if let Some(pointer) = NonNull::new(pointer) {
                let _ = unsafe { boot::free_pages(pointer, pages) };
            }
            return;
        }
        unsafe { uefi::allocator::Allocator.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // In place when the block and its new size both belong in the heap: the JIT's growing
        // buffers do this constantly.
        if self.in_heap(pointer) && new_size < LARGE_BYTES {
            let resized = unsafe { self.heap.realloc(pointer, layout, new_size) };
            if !resized.is_null() {
                return resized;
            }
        }
        let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else {
            return ptr::null_mut();
        };
        let moved = unsafe { self.alloc(new_layout) };
        if !moved.is_null() {
            unsafe {
                ptr::copy_nonoverlapping(pointer, moved, layout.size().min(new_size));
                self.dealloc(pointer, layout);
            }
        }
        moved
    }
}
