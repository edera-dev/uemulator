#[cfg(freestanding)]
use crate::prelude::*;
mod atomic;
mod avx;
mod avx_special;
// The BIOS disk boot is for hosted machines only (`docs/plans/17-bios.md`).
#[cfg(not(freestanding))]
mod bios;
pub(crate) mod bios_keys;
mod bmi;
pub(crate) mod cet;
#[cfg(test)]
mod cet_tests;
pub(crate) mod cppc;
mod cpuid;
pub(crate) mod debug;
#[cfg(test)]
mod debug_tests;
pub(crate) mod decode;
#[cfg(test)]
mod dirty_tests;
#[cfg(test)]
mod displaced_tests;
pub(crate) mod exception;
pub(crate) mod exec;
pub(crate) mod flags;
mod fpu;
#[cfg(feature = "jit")]
pub(crate) use fpu::FSW_ERROR_SUMMARY;
pub(crate) mod gdb;
mod host_mmu;
#[cfg(test)]
pub(crate) mod hwcorpus;
pub(crate) mod invlpgb;
pub(crate) mod legacy;
mod legacy_flow;
#[cfg(test)]
pub(crate) mod legacy_support;
mod legacy_task;
#[cfg(test)]
mod legacy_tests;
pub(crate) mod mca;
pub(crate) mod mem;
mod model_msr;
pub(crate) mod modes;
pub(crate) mod mtrr;
mod pku;
pub(crate) mod pmu;
pub(crate) mod profile;
mod protection;
#[cfg(test)]
mod random_tests;
mod rdt;
pub(crate) mod smp;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod smp_litmus;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod smp_stress;
#[cfg(test)]
mod smp_tests;
mod sse;
mod svm;
pub(crate) mod sys;
#[cfg(test)]
pub(crate) mod test_support;
pub(crate) mod vcpus;
mod vector_forms;
mod vme;
mod wall_clock;
mod x87_float;
pub(crate) mod xsave;

use crate::snapshot::Snapshot;
use core::sync::atomic::{AtomicBool, Ordering, fence};

use crate::sync::Arc;
pub(crate) use wall_clock::WallClock;

use crate::boot::BootState;
use crate::console::ConsoleHandle;
use crate::dev::guestmem::GuestMem;
use crate::dev::handle::DevHandle;
use crate::dev::{DevConfig, Devices};
use crate::machine::{ExitReason, HostClockFn, LogFn, PollFn};
use crate::ram::{CodePages, GuestRam};

use decode::Insn;
use flags::LazyFlagsOp;

pub(crate) use exception::Exception;
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "wasm32")))]
pub(crate) use exec::EFLAGS_ALWAYS_LOADABLE;
/// The interpreter's own semantics for the instructions the JIT computes through
/// `jit::helpers::helper_whole_vector`.
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
pub(crate) use sse::{
    ext::crypto::{
        sha1_four_rounds, sha1_message_1, sha1_message_2, sha1_next_e, sha256_message_1,
        sha256_message_2, sha256_two_rounds,
    },
    ext::{palignr, pblendw, pshufb},
    integer_op, shuffle_dwords, shuffle_high_words, shuffle_low_words,
};
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
pub(crate) use sys::{CR0_EM, CR0_TS, CR4_OSFXSR, CR4_OSXSAVE};

/// `Cpu::rng_state` until the machine overrides it with `MachineConfig::random_seed`.
pub(crate) const DEFAULT_RANDOM_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

pub(crate) type ExecResult<T> = Result<T, Exception>;

/// What the devices have waiting for a vCPU (`Cpu::devices_waiting`).
#[derive(Clone, Copy)]
struct DevicesWaiting {
    nmi: bool,
    interrupt: bool,
}

/// Outcome of `Cpu::before_step`.
enum BeforeStep {
    /// Leave the run loop with this reason.
    Exit(ExitReason),
    /// The CPU was halted and has just idled (advanced time, ticked devices); poll again
    /// instead of executing.
    Idled,
    /// Execute the next instruction or block.
    Execute,
    /// Several vCPUs: this one used up its quantum (or executed `pause`); let the others run.
    Yield,
    /// Several vCPUs: this one is halted with nothing to wake it. The scheduler idles the whole
    /// machine once every vCPU is in this state.
    Halted,
    /// Stop the machine for the debugger (`gdb.rs`).
    Debug(crate::gdb::StopEvent),
}

/// Why `Cpu::run_slice` returned.
pub(crate) enum Slice {
    Exit(ExitReason),
    Yield,
    Halted,
    /// The debugger stops the machine; whoever runs the vCPUs serves it (`DebugLink::serve`)
    /// with all of them stopped, then runs on.
    Debug(crate::gdb::StopEvent),
}

/// `Instant` as a host clock.
#[cfg(not(freestanding))]
pub(crate) fn std_host_clock() -> HostClockFn {
    let origin = std::time::Instant::now();
    Arc::new(move || origin.elapsed().as_nanos() as u64)
}

/// The clock realtime mode uses when the embedder gave none: only `std` hosts have one.
pub(crate) fn default_host_clock() -> Option<HostClockFn> {
    #[cfg(not(freestanding))]
    {
        Some(std_host_clock())
    }
    #[cfg(freestanding)]
    {
        None
    }
}

/// Virtual time per retired instruction. `now_ns`/`tsc` are derived from `icount`, which makes
/// guest time deterministic unless the clock is realtime.
pub(crate) const NS_PER_INSN: u64 = 1;
/// More instructions than one JIT block has (`jit::blocks::MAX_INSNS`).
pub(crate) const BLOCK_INSNS_LIMIT: u64 = 64;
/// Instructions between `service_events` polls (stop flag, device timers). The check happens
/// at step boundaries, so with the JIT it can overshoot by up to one block.
const EVENT_INTERVAL: u64 = 4096;
/// On the realtime clock, the least host time between two device ticks from `service_events`.
/// A tick polls every device (virtio queues, interrupt lines, the UART) and costs a few hundred
/// nanoseconds, while `EVENT_INTERVAL` instructions can take less than a microsecond (a bulk
/// `rep stos` slice counts as 32K), so ticking on instructions alone spent a tenth of the time
/// on it. Timers fire up to this much late; host input does not wait on it when the guest is
/// halted (`idle` ticks on its own).
const MIN_DEVICE_TICK_NS: u64 = 20_000;
/// On the realtime clock, the most instructions between two `service_events`
/// (`Cpu::instructions_until_tick`). It bounds how late a device tick can be when the guest turns
/// from code the JIT runs at several instructions per nanosecond to code the interpreter needs
/// ten or more nanoseconds for: a third of a millisecond at that speed.
const MAX_EVENT_INTERVAL: u64 = 32_768;
/// Vector of the non-maskable interrupt.
const NMI_VECTOR: u8 = 2;

pub(crate) const PAGE_SHIFT: u32 = 12;
pub(crate) const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;
/// Mask of the offset within a page; `!PAGE_OFFSET_MASK` selects the page frame.
pub(crate) const PAGE_OFFSET_MASK: u64 = PAGE_SIZE - 1;

/// Indices into `Cpu::gpr`, which follows the x86 register encoding (rax=0 ... r15=15).
pub(crate) const GPR_RSP: usize = 4;
pub(crate) const GPR_RSI: usize = 6;
pub(crate) const GPR_RDI: usize = 7;

/// Indices into `Cpu::seg`, the same numbering as the segment-override and `mov sreg` encodings.
pub(crate) const SEG_ES: usize = 0;
pub(crate) const SEG_CS: usize = 1;
pub(crate) const SEG_SS: usize = 2;
pub(crate) const SEG_DS: usize = 3;
pub(crate) const SEG_FS: usize = 4;
pub(crate) const SEG_GS: usize = 5;

pub(crate) const USER_CPL: u8 = 3;

pub(crate) const CR0_PE: u64 = 1 << 0;
pub(crate) const CR0_MP: u64 = 1 << 1;
pub(crate) const CR0_ET: u64 = 1 << 4;
pub(crate) const CR0_NE: u64 = 1 << 5;
/// Supervisor writes honor read-only PTEs (consulted by the page walk).
pub(crate) const CR0_WP: u64 = 1 << 16;
/// Lets RFLAGS.AC turn on alignment checks in ring 3.
pub(crate) const CR0_AM: u64 = 1 << 18;
pub(crate) const CR0_PG: u64 = 1 << 31;
pub(crate) const CR4_PAE: u64 = 1 << 5;
pub(crate) const EFER_LME: u64 = 1 << 8;
pub(crate) const EFER_LMA: u64 = 1 << 10;
/// Without NXE the PTE bit 63 is reserved, and instruction fetches never fault on it.
pub(crate) const EFER_NXE: u64 = 1 << 11;

/// Power-on PAT: PA0=WB, PA1=WT, PA2=UC-, PA3=UC, repeated for PA4..7.
const PAT_POWER_ON_DEFAULT: u64 = 0x0007_0406_0007_0406;
/// DR6 and DR7 reset values; the set bits are reserved-as-one.
const DR6_RESET: u64 = 0xffff_0ff0;
const DR7_RESET: u64 = 0x400;
/// All SSE exceptions masked, round to nearest.
const MXCSR_RESET: u32 = 0x1f80;
/// x87 control word after FINIT: all exceptions masked, 64-bit precision, round to nearest.
const FCW_RESET: u16 = 0x37f;

/// A segment register or system-segment cache: the selector plus the hidden descriptor parts.
///
/// `flags` is the upper dword of the descriptor (bytes 4-7) masked with
/// `SEG_DESCRIPTOR_FLAGS_MASK`, so the bit positions below match the in-memory descriptor.
/// `limit` is already scaled by the granularity bit. The JIT reads `base` of FS and GS with
/// `offset_of!(Seg, base)` and `size_of::<Seg>()`.
#[derive(Clone, Copy, Default, Debug, Snapshot)]
pub(crate) struct Seg {
    pub sel: u16,
    pub base: u64,
    pub limit: u32,
    pub flags: u32,
}

pub(crate) const SEG_TYPE_READ_WRITE: u32 = 1 << 9;
pub(crate) const SEG_TYPE_EXECUTABLE: u32 = 1 << 11;
/// The descriptor's S bit: set for code/data segments, clear for system segments and gates.
pub(crate) const SEG_NON_SYSTEM: u32 = 1 << 12;
pub(crate) const SEG_DPL_SHIFT: u32 = 13;
pub(crate) const SEG_DPL_MASK: u32 = 3;
pub(crate) const SEG_PRESENT: u32 = 1 << 15;
/// 64-bit code segment (CS.L).
pub(crate) const SEG_LONG: u32 = 1 << 21;
/// D/B: default operand size for code, big stack for data.
pub(crate) const SEG_DEFAULT_BIG: u32 = 1 << 22;
pub(crate) const SEG_GRANULARITY: u32 = 1 << 23;
/// The descriptor bits that `Seg::flags` keeps: type/S/DPL/P (bits 8-15) and AVL/L/D/G (20-23).
/// Base and limit are stored separately.
pub(crate) const SEG_DESCRIPTOR_FLAGS_MASK: u32 = 0x00f0_ff00;
/// Limit bits 19:16 of a descriptor sit in bits 16-19 of the upper dword; 0xf matches the
/// 4 GiB flat limit. They fall outside `SEG_DESCRIPTOR_FLAGS_MASK`, so only synthesized
/// segments carry them.
const SEG_FLAT_LIMIT_HIGH_BITS: u32 = 0xf << 16;
/// Limit of a flat 4 GiB segment.
pub(crate) const SEG_LIMIT_4GIB: u32 = 0xffff_ffff;
/// Flat 4 GiB read/write data segment, DPL 0.
pub(crate) const SEG_FLAGS_FLAT_DATA: u32 = SEG_GRANULARITY
    | SEG_DEFAULT_BIG
    | SEG_FLAT_LIMIT_HIGH_BITS
    | SEG_PRESENT
    | SEG_NON_SYSTEM
    | SEG_TYPE_READ_WRITE;
/// Execute/read 64-bit code segment, DPL 0.
pub(crate) const SEG_FLAGS_CODE64: u32 =
    SEG_LONG | SEG_PRESENT | SEG_NON_SYSTEM | SEG_TYPE_EXECUTABLE | SEG_TYPE_READ_WRITE;

impl Seg {
    pub fn dpl(&self) -> u8 {
        ((self.flags >> SEG_DPL_SHIFT) & SEG_DPL_MASK) as u8
    }
    pub fn present(&self) -> bool {
        self.flags & SEG_PRESENT != 0
    }
    /// A code segment, as opposed to data or a system descriptor.
    pub fn is_code(&self) -> bool {
        self.flags & SEG_TYPE_EXECUTABLE != 0 && self.flags & SEG_NON_SYSTEM != 0
    }
    pub fn long(&self) -> bool {
        self.flags & SEG_LONG != 0
    }
    /// The descriptor type field (bits 11:8), which for a system descriptor says what it is.
    pub fn descriptor_type(&self) -> u64 {
        ((self.flags >> 8) & 0xf) as u64
    }
}

/// Where the last x87 instruction that was not a control instruction is, and its memory operand:
/// FIP, FCS, FOP, FDP and FDS in the state images, for an exception handler. Updated by every such
/// instruction, as AMD's do; Intel's now leave FOP and FDP alone but for an unmasked exception
/// (CPUID.7:EBX[6]) and have no selectors (EBX[13]).
#[derive(Clone, Copy, Default, PartialEq, Debug, Snapshot)]
pub(crate) struct X87Pointers {
    /// The instruction's first byte, prefixes included, as an offset into its code segment.
    pub instruction: u64,
    pub instruction_selector: u16,
    /// The low 3 bits of the first opcode byte, then ModRM.
    pub opcode: u16,
    /// An offset into its segment. Instructions without a memory operand leave it alone.
    pub data: u64,
    pub data_selector: u16,
}

#[derive(Clone, Copy, Default, Snapshot)]
pub(crate) struct DescriptorTable {
    pub base: u64,
    pub limit: u16,
}

/// One entry of the direct-mapped soft TLB, 16 bytes: a tag and the addend. `Cpu::tlb` keeps a
/// data entry (reads and writes) and an exec entry (fetches) per slot, in separate arrays
/// (`TLB_EXEC_OFFSET`), so the inline load and store probes only ever touch the data half: 64 KiB
/// per privilege, half of what one 32-byte entry with three tags took, which leaves more of the
/// host's L1 to the guest's own data (`docs/plans/47-host-mmu.md`).
///
/// A valid tag is the page-aligned linear address with the rights in its low bits: no bits for a
/// page that can be read and written, `TLB_TAG_READ_ONLY`, or `TLB_TAG_SHADOW_STACK` for a
/// shadow-stack page. So a read hits when `(tag ^ address) >> PAGE_SHIFT == 0`, and a store when
/// `tag == page` exactly; an exec tag is the plain page. Writes are withheld for pages whose PTE
/// is not yet dirty, for pages that hold translated code and while the dirty log wants the page
/// marked, which sends those stores through the slow path. MMIO and out-of-RAM pages are never
/// cached. `addend` is the host address of the page minus its linear address (wrapping), so
/// `host_ptr = la + addend`.
///
/// An empty entry's tag (`TlbEntry::empty`) has all the rights bits set and a page number whose
/// slot bits differ from the slot it sits in and from the next one: the read comparison ignores
/// the low bits and compares the page of an access's last byte, which for an access that
/// straddles is in the next slot, so an empty tag must differ above the low bits from both. A
/// constant would match some address (one past the canonical range included, which would then
/// reach the host at `la + 0`).
///
/// A fill writes both entries of a slot from one walk. The page it pushes out of the data entry
/// moves to the slot's displaced entry (`TLB_DISPLACED_OFFSET`) and may change places with it
/// later, so the entries of a slot can hold different pages. The per-slot bits (`tlb_global`,
/// `tlb_large`, `tlb_needs_ac`) then stand for all of them, erring towards dropping more.
///
/// The JIT's inline probes read the fields by `offset_of!` with a 16-byte stride; the aarch64
/// one (`tlb_probe` in `jit/emit.rs`) loads `[tag, addend]` with one `ldp`, so they stay adjacent
/// in that order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct TlbEntry {
    pub tag: u64,
    pub addend: u64,
}

impl TlbEntry {
    /// The empty entry for slot `slot` (either half, data or exec): see the type. Flipping the
    /// top slot bit names a slot that is neither this one nor the next.
    pub(crate) const fn empty(slot: usize) -> TlbEntry {
        let foreign_slot = (slot ^ (TLB_ENTRIES_PER_MODE >> 1)) & (TLB_ENTRIES_PER_MODE - 1);
        TlbEntry {
            tag: (foreign_slot as u64) << PAGE_SHIFT | PAGE_OFFSET_MASK,
            addend: 0,
        }
    }

    /// The page this entry maps, if it maps one.
    pub(crate) fn page(&self) -> Option<u64> {
        (self.tag & PAGE_OFFSET_MASK != PAGE_OFFSET_MASK).then_some(self.tag & !PAGE_OFFSET_MASK)
    }

    /// A data entry lets a load of `page` (an address indexing this entry's slot) through.
    #[inline]
    pub(crate) fn reads(&self, page: u64) -> bool {
        self.tag & !PAGE_OFFSET_MASK == page
    }

    /// A data entry lets an ordinary store to `page` through; an exec entry, a fetch.
    #[inline]
    pub(crate) fn writes(&self, page: u64) -> bool {
        self.tag == page
    }

    /// A data entry lets an ordinary store or a shadow-stack access through: the page whose
    /// stores `Cpu::revoke_write_tags_for` has to stop.
    pub(crate) fn takes_stores(&self) -> bool {
        self.tag & PAGE_OFFSET_MASK == 0 || self.tag & PAGE_OFFSET_MASK == TLB_TAG_SHADOW_STACK
    }

    /// Takes away the stores `takes_stores` lets through, keeping reads.
    pub(crate) fn revoke_stores(&mut self) {
        if self.takes_stores() {
            self.tag = self.tag & !PAGE_OFFSET_MASK | TLB_TAG_READ_ONLY;
        }
    }
}

/// How many 2 MiB leaves `Cpu::large_pages` remembers, direct-mapped by 2 MiB region
/// (`large_page_slot`): 64 cover 128 MiB. Eight in a round-robin list thrashed on a random walk
/// over 64 MiB of transparent huge pages, so 75% of TLB misses walked
/// (`docs/plans/45-qemu-tcg-bench.md`).
pub(crate) const LARGE_PAGE_DIRECT_ENTRIES: usize = 64;

/// 1 GiB leaves, after the direct-mapped ones, replaced round robin and scanned on a miss there:
/// one of them covers 512 slots' worth, so a few serve a whole direct map.
pub(crate) const GIANT_PAGE_ENTRIES: usize = 4;

pub(crate) const LARGE_PAGE_CACHE_ENTRIES: usize = LARGE_PAGE_DIRECT_ENTRIES + GIANT_PAGE_ENTRIES;

/// log2 of the region a direct-mapped `Cpu::large_pages` slot covers: a 2 MiB leaf.
pub(crate) const LARGE_PAGE_SLOT_SHIFT: u32 = 21;

/// The direct-mapped `Cpu::large_pages` slot for `linear`.
#[inline]
pub(crate) fn large_page_slot(linear: u64) -> usize {
    (linear >> LARGE_PAGE_SLOT_SHIFT) as usize % LARGE_PAGE_DIRECT_ENTRIES
}

/// How many 2 MiB regions `Cpu::page_tables` remembers the page table of, direct-mapped by
/// region number. 64 cover 128 MiB; a core's PDE cache has around 32 entries.
pub(crate) const PAGE_TABLE_CACHE_ENTRIES: usize = 64;

/// A paging-structure cache entry (SDM 4.10.3): the page table (the level-1 table, whose entries
/// map 4 KiB pages) behind a 2 MiB region of linear addresses, with the permissions every level
/// above it allows, as one long-mode walk found them. A TLB miss on a 4 KiB page in the region
/// then reads only its leaf entry instead of four or five. A guest that touches more 4 KiB
/// pages than the soft TLB covers (4096 entries, 16 MiB) misses on almost every access: a random
/// walk over 64 MiB with transparent huge pages off went from 2.76 s to 2.52 s with it
/// (`docs/plans/45-qemu-tcg-bench.md`).
///
/// Hardware may keep these entries after the guest changes a PML4E, PDPTE or PDE, until a CR3
/// write, INVLPG (which drops all of them, whatever its address) or INVPCID: x86 software must
/// flush after changing a non-leaf entry, so a guest cannot tell this cache from a core's. The
/// upper levels' Accessed bits were set by the walk that filled it. Only present, non-leaf PDEs
/// are cached, never under nested paging or PAE. A WRMSR to EFER flushes nothing, so an entry
/// also records EFER.NXE: with NXE clear an upper level's NX bit is reserved and must fault.
#[derive(Clone, Copy, Default)]
pub(crate) struct PageTableCacheEntry {
    /// `linear >> PAGE_TABLE_REGION_SHIFT` of the region.
    pub region: u64,
    /// Physical address of the page table.
    pub table: u64,
    /// `Cpu::page_table_generation` when it was filled; any other value means empty.
    pub generation: u32,
    pub writable: bool,
    pub user_allowed: bool,
    pub no_execute: bool,
    /// EFER.NXE when it was filled; a hit needs the same.
    pub nxe: bool,
}

/// log2 of the linear range one page table maps (512 entries of 4 KiB).
pub(crate) const PAGE_TABLE_REGION_SHIFT: u32 = 21;

/// A 2 MiB or 1 GiB leaf the page walker has already validated, so a TLB miss on any other 4 KiB
/// page inside it needs no walk. This is the large-page half of a hardware TLB: the soft TLB
/// itself caches one 4 KiB page per slot, and a guest on transparent huge pages would otherwise
/// walk once per 4 KiB it touches. Filled by `walk_wide`, emptied wherever `flush_tlb` and
/// `invlpg` empty the TLB. Permissions are checked again at each hit (CPL, CR0.WP, SMEP and SMAP
/// can change without a flush); only the walk is skipped.
#[derive(Clone, Copy)]
pub(crate) struct LargePage {
    /// Linear address of the leaf's first byte (aligned to `1 << shift`).
    pub linear_base: u64,
    /// Physical address of the leaf's first byte.
    pub physical_base: u64,
    /// log2 of the leaf size; 0 marks an unused entry.
    pub shift: u32,
    pub writable: bool,
    pub user_allowed: bool,
    pub no_execute: bool,
    /// The leaf already has Dirty set, so a store needs no walk.
    pub dirty: bool,
    /// The leaf's protection key (bits 62:59), checked against PKRU at each hit.
    pub protection_key: u8,
    /// The leaf is a shadow-stack page (`TLB_FLAG_SHADOW_STACK`).
    pub shadow_stack: bool,
}

pub(crate) const LARGE_PAGE_EMPTY: LargePage = LargePage {
    linear_base: 0,
    physical_base: 0,
    shift: 0,
    writable: false,
    user_allowed: false,
    no_execute: false,
    dirty: false,
    protection_key: 0,
    shadow_stack: false,
};

/// What `Cpu::tlb_view` shows for a kind of access the entry does not allow.
#[cfg(test)]
pub(crate) const TLB_TAG_INVALID: u64 = u64::MAX;
/// Rights bit of a data tag (`TlbEntry`) whose page is a shadow-stack page (`cet.rs`) of the TLB
/// half's privilege, RAM-backed and holding no translated code. Ordinary stores compare the tag
/// with a page-aligned address, which never has the bit, so they miss and walk into the #PF a
/// read-only page gives; shadow-stack pushes and pops (including the JIT's inline `call` and
/// `ret`) compare with the page plus this bit and skip the walk. Ordinary reads ignore it: a
/// shadow-stack page is readable at the privilege that fills it.
///
/// Both rights bits are the top ones of the page offset: the aarch64 JIT finds a misaligned address
/// with the same compare as a tag of another page (`Gen::probe_page`), whose mask covers the page
/// and the low bits an aligned address has clear, and must miss these.
pub(crate) const TLB_TAG_SHADOW_STACK: u64 = PAGE_SIZE >> 1;
/// Rights bit of a data tag whose page reads may use but stores may not.
pub(crate) const TLB_TAG_READ_ONLY: u64 = PAGE_SIZE >> 2;

/// `Cpu::tlb_view`: the old three-tag shape of a slot, for tests.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TlbView {
    pub tag_r: u64,
    pub tag_w: u64,
    pub tag_x: u64,
    pub addend: u64,
}

/// Permissions of a page-walk result, ANDed across all levels (`walk` in `mem.rs`). They are
/// not stored in `TlbEntry`; `translate` folds them into the per-access tags. Sixteen bits: the
/// four permissions, the protection key and the shadow-stack bit do not fit in eight.
pub(crate) type TlbFlags = u16;
pub(crate) const TLB_FLAG_WRITABLE: TlbFlags = 1;
pub(crate) const TLB_FLAG_USER: TlbFlags = 2;
pub(crate) const TLB_FLAG_NO_EXECUTE: TlbFlags = 4;
/// The leaf PTE already has its dirty bit, so a store can skip the walk that would set it.
pub(crate) const TLB_FLAG_DIRTY: TlbFlags = 8;
/// Bits 7:4 carry the leaf's protection key (0 outside IA-32e paging), for `translate` to
/// withhold the tags PKRU restricts. Mask after shifting: the shadow-stack bit sits above it.
pub(crate) const TLB_FLAG_PROTECTION_KEY_SHIFT: u32 = 4;
pub(crate) const TLB_FLAG_PROTECTION_KEY_MASK: TlbFlags = 0xf;
/// The page is a shadow-stack page (`cet.rs`): the leaf is read-only and dirty and every level
/// above it writable. Only shadow-stack accesses look at it, and they always walk.
pub(crate) const TLB_FLAG_SHADOW_STACK: TlbFlags = 1 << 8;
/// The leaf is global (PTE bit 8 with CR4.PGE): a CR3 write keeps it (`flush_tlb_non_global`).
pub(crate) const TLB_FLAG_GLOBAL: TlbFlags = 1 << 9;
/// The page is one 4 KiB piece of a 2 MiB, 4 MiB or 1 GiB leaf: INVLPG of any address in the
/// leaf must drop it (`Cpu::invlpg`, `Cpu::tlb_large`).
pub(crate) const TLB_FLAG_LARGE: TlbFlags = 1 << 10;
/// What `Cpu::invlpg` treats as "the same large leaf" for the slots in `Cpu::tlb_large`: the
/// biggest leaf there is, 1 GiB. The slots keep no leaf size, so an INVLPG also drops the other
/// large-leaf pages of its GiB; dropping more than asked is always allowed.
pub(crate) const TLB_LARGE_REGION_SHIFT: u32 = 30;
/// How many regions `LargeRegions` names before it stops telling them apart. A Linux guest's
/// large leaves sit in a few: one per GiB of the direct map it touches, the kernel image, and
/// whatever transparent huge pages its processes use.
pub(crate) const LARGE_REGIONS_TRACKED: usize = 16;

/// The `TLB_LARGE_REGION_SHIFT` regions that may hold a `Cpu::tlb_large` entry, so an INVLPG
/// elsewhere (most of them: Linux flushes 4 KiB user pages while its direct map fills the TLB
/// with large-leaf entries) skips the scan of `tlb_large`. Always a superset: a region may
/// outlive its entries, but a filled entry's region must be in it, or `Cpu::invlpg` leaves a
/// stale large-leaf entry behind. `overflowed` stands for every region.
#[derive(Clone, Copy)]
pub(crate) struct LargeRegions {
    regions: [u64; LARGE_REGIONS_TRACKED],
    len: usize,
    overflowed: bool,
}

impl LargeRegions {
    pub(crate) const EMPTY: LargeRegions = LargeRegions {
        regions: [0; LARGE_REGIONS_TRACKED],
        len: 0,
        overflowed: false,
    };

    pub(crate) fn may_hold(&self, region: u64) -> bool {
        self.overflowed || self.regions[..self.len].contains(&region)
    }

    pub(crate) fn add(&mut self, region: u64) {
        if self.may_hold(region) {
            return;
        }
        if self.len == LARGE_REGIONS_TRACKED {
            self.overflowed = true;
        } else {
            self.regions[self.len] = region;
            self.len += 1;
        }
    }
}
pub(crate) const TLB_INDEX_BITS: usize = 12;
/// `Cpu::tlb` holds two halves of this many entries: supervisor first, then user. They are
/// separate because the same page can be accessible to one privilege and not the other, and a
/// CPL change then only has to swap `tlb_active_base` instead of flushing.
pub(crate) const TLB_ENTRIES_PER_MODE: usize = 1 << TLB_INDEX_BITS;
/// Bytes from a slot's data entry to its exec entry in `Cpu::tlb`: each half is the data
/// entries, the exec entries and the displaced data entries, so the offsets are the same in both
/// halves (`tlb_active_base` is the first data entry's address).
pub(crate) const TLB_EXEC_OFFSET: usize = TLB_ENTRIES_PER_MODE * core::mem::size_of::<TlbEntry>();
/// Bytes from a slot's data entry to its displaced one: the data entry another page last pushed
/// out of the slot (`Cpu::fill_tlb`). The inline probes never look there, only what they miss to
/// (`Cpu::displaced_hit`, and `arch_a64::thunk` without entering Rust). Without it, two pages in
/// use at once whose numbers agree in the low 12 bits walked at every access: always so for the
/// stack and libc's data of a small static-PIE or musl program with address randomization off
/// (0x7fffffffe000 and 0x7ffff7ffe000), 377 million walks in one shell loop.
pub(crate) const TLB_DISPLACED_OFFSET: usize = 2 * TLB_EXEC_OFFSET;
/// Entries in front of each half's data entries, one cache line. The last is the half's stack
/// entry, the others are unused.
///
/// The stack entry is a translation of its own for what goes through rsp in generated code: that
/// probe needs no slot, and the stack's page competes with no other for one. Only the aarch64
/// backend uses it. It is a copy of a data or displaced entry that lets stores through
/// (`arch_a64::stack_refill`), and its tag is the page's number, not its address, so that one
/// instruction compares it (`EMPTY_STACK_ENTRY` is no page's). Everything that empties entries or
/// takes the write right from them has to empty it (`empty_stack_entries`).
pub(crate) const TLB_HEADER_ENTRIES: usize = 4;
pub(crate) const TLB_HEADER_BYTES: usize = TLB_HEADER_ENTRIES * core::mem::size_of::<TlbEntry>();
pub(crate) const EMPTY_STACK_ENTRY: TlbEntry = TlbEntry {
    tag: u64::MAX,
    addend: 0,
};
/// Bytes of one privilege's half of `Cpu::tlb`.
pub(crate) const TLB_HALF_BYTES: usize = TLB_HEADER_BYTES + 3 * TLB_EXEC_OFFSET;
/// Entries of one privilege's half of `Cpu::tlb`: the header, data, exec and displaced data.
pub(crate) const TLB_HALF_ENTRIES: usize = TLB_HEADER_ENTRIES + 3 * TLB_ENTRIES_PER_MODE;
#[cfg(test)]
pub(crate) const TLB_LEN: usize = 2 * TLB_HALF_ENTRIES;
/// How many accesses displaced entries serve in a row before one changes places with its slot's
/// data entry. Of two pages in use at once one is then nearly always in the fast place, which
/// swapping every time would not give, and a page in use pushed out by one that is not soon comes
/// back.
pub(crate) const TLB_DISPLACED_HITS_PER_SWAP: u64 = 32;

/// A fresh `Cpu::tlb` (or SVM's parked one), every entry empty.
pub(crate) fn empty_tlb() -> Vec<TlbEntry> {
    let half = || {
        let header = core::iter::repeat_n(EMPTY_STACK_ENTRY, TLB_HEADER_ENTRIES);
        header.chain((0..3 * TLB_ENTRIES_PER_MODE).map(TlbEntry::empty))
    };
    half().chain(half()).collect()
}

/// Length of `Cpu::tlb_filled`: a bit for each slot of both halves.
pub(crate) const TLB_FILLED_WORDS: usize = 2 * TLB_ENTRIES_PER_MODE / u64::BITS as usize;
const _: () = assert!(TLB_FILLED_WORDS <= u128::BITS as usize);

/// Decoded instruction cache slot, keyed by guest physical address. Valid only while
/// `generation` equals `Cpu::decode_cache_generation`.
#[derive(Clone, Copy)]
pub(crate) struct DecodeCacheEntry {
    pub gpa: u64,
    pub generation: u64,
    pub insn: Insn,
}

pub(crate) const DECODE_CACHE_ENTRIES: usize = 1 << 16;
/// Entries kept in `Cpu::trace` (debug only).
const TRACE_CAPACITY: usize = 64;
/// How many of the newest `trace` entries `dump` prints.
const TRACE_DUMP_ENTRIES: usize = 16;
/// Rows of the interpreter-instruction histogram in `Cpu::dump`.
const HISTOGRAM_DUMP_ENTRIES: usize = 25;
/// Registers per line in the register dumps.
const GPRS_PER_DUMP_LINE: usize = 4;

/// All architectural and emulator state of one vCPU, plus (in the vCPU that is executing) the
/// machine it runs in.
///
/// With several vCPUs there is one `Cpu` per vCPU. The ones that are not executing keep only
/// their architectural state: the machine-wide fields (the second group at the end, listed in
/// `Cpu::swap_shared`) live in whichever `Cpu` the scheduler ran last and move with the
/// execution, so the JIT, which finds everything relative to a `Cpu` pointer, needs no
/// per-vCPU copies of code or caches.
///
/// `#[repr(C)]` keeps declaration order: the JIT writes `lazy_op` and `lazy_size` with one
/// 16-bit store, so `lazy_size` must directly follow `lazy_op`. Every other field the JIT
/// touches (`gpr`, `rip`, `icount`, `block_exit_requested`, `prepaid_icount`, `lazy_dst`,
/// `lazy_src`, `seg[].base`, `tlb_active_base`, `tlb_holds_ac_translations`) is found with
/// `offset_of!`.
#[repr(C)]
#[derive(Snapshot)]
pub(crate) struct Cpu {
    pub gpr: [u64; 16],
    /// Address of the instruction being executed. The JIT stores it before anything that can
    /// fault, so exceptions and the faulting-instruction restart see an exact value.
    pub rip: u64,
    /// Everything but the `ARITH` flags, which are stale while `lazy_op` is not `Eflags`.
    /// Read it through `eflags_full()`.
    pub eflags: u64,
    /// Deferred arithmetic flags, see `LazyFlagsOp`. `lazy_size` is the operand size in bytes.
    pub lazy_op: LazyFlagsOp,
    pub lazy_size: u8,
    pub lazy_dst: u64,
    pub lazy_src: u64,
    pub lazy_src2: u64,
    /// Address of the half of `tlb` for the current privilege (the second half at CPL 3).
    /// The JIT latches it into a host register on block entry (`jit/arch_a64.rs`,
    /// `jit/arch_x64.rs`), so it must follow every CPL change (use `set_cpl`) and `tlb` must
    /// never be reallocated.
    #[snapshot(skip)]
    pub tlb_active_base: u64,
    /// Current privilege level; change it only through `set_cpl`.
    pub cpl: u8,
    /// Set when a store hit a page holding translated code (`code_written`). Generated code asks
    /// for it after stores (on aarch64 after those that took their slow path, through
    /// `icount_limit`) and `helper_exec` reports it, so the running block stops before it can
    /// execute stale instructions; `step_block` clears it.
    #[snapshot(skip)]
    pub block_exit_requested: bool,
    /// Whether `tlb_needs_ac` may have a bit set. Generated code reads it (inline `clac` and
    /// `popf` leave for the interpreter while it is set), so it sits here, within reach of an
    /// aarch64 `ldrb` offset.
    #[snapshot(skip)]
    pub tlb_holds_ac_translations: bool,
    /// `shadow_stack_active()` as of entering the running chain of JIT blocks, which near calls and
    /// returns generated for WebAssembly test to decide whether to touch the shadow stack (the
    /// native backends have separate blocks, `code_tag`). `step_block` sets it; within a chain it
    /// cannot go stale because everything that changes the answer (a CPL change, mov to CR0/CR4,
    /// wrmsr, VMRUN, #VMEXIT) ends the block through the run loop. A byte the generated code reads
    /// with one load, rather than CR4, CPL and U_CET/S_CET.
    #[snapshot(skip)]
    pub shadow_stack_on: bool,
    /// Generated code has put the guest's floating-point mode in the host's FPCR and lets FPSR
    /// collect the guest's exception flags, or both in an x86 host's MXCSR (`arm_float_stub` in
    /// `jit/arch_a64.rs` and `jit/arch_x64.rs`): `mxcsr` lacks the flags raised since. Never set
    /// while Rust runs, except in the few helpers named there.
    #[snapshot(skip)]
    pub host_float_armed: bool,
    /// The host's own FPCR or MXCSR, to put back when `host_float_armed` goes.
    #[snapshot(skip)]
    pub host_fpcr: u64,
    /// Instructions the JIT already added to `icount` in the middle of a block, before
    /// rdtsc/port I/O, so those read an up-to-date clock. `step_block` subtracts it from the
    /// block's total.
    #[snapshot(skip)]
    pub prepaid_icount: u64,
    /// Instructions a JIT region's internal branches jumped over since the block was entered,
    /// kept only by blocks compiled without chaining (the lockstep verifier's): their exit counts
    /// are list positions, which include the skipped ones (`jit::blocks::RegionPlan`), and
    /// `step_block` subtracts these to report what really retired in `last_block_insns`.
    #[snapshot(skip)]
    pub region_skipped: u64,
    /// One plus the block index of the instruction whose slow-path memory access is in progress
    /// (0: none). The access may reach a device, which reads the clock, and the instructions of
    /// the block before this one are not in `icount` yet (`now_ns` adds them). Written by the
    /// emitted slow path, cleared by the helper (`jit/helpers.rs`).
    #[snapshot(skip)]
    pub slow_access_insn: u64,
    /// `Cpu::code_tag` of the running chain of JIT blocks, set by `step_block` and `may_chain`.
    /// Blocks of different modes at the same physical address are different blocks
    /// (`jit/blocks.rs`, `BlockKey`); within a chain the mode cannot change, because everything
    /// that changes it ends the block through the run loop (`docs/plans/42-legacy-jit.md`) or
    /// asks `may_chain`.
    #[snapshot(skip)]
    pub jit_code_tag: u64,
    /// Test knob: the blocks a host without FEAT_AFP runs, on one that has it.
    #[cfg(test)]
    #[snapshot(skip)]
    pub test_guarded_float: bool,
    /// `ram_base - jit_code_tag`, wrapping: what the chain stubs subtract from a host address to
    /// get the tagged physical address their jump cache entries hold. The tag sits far above any
    /// physical address, so subtracting it is ORing it in, and the stub pays nothing for modes.
    #[snapshot(skip)]
    pub chain_phys_bias: u64,
    /// The return ring generated calls and rets use (`jit::native::ReturnRings`), set by
    /// `set_code_tag`.
    #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[snapshot(skip)]
    pub return_ring: u64,
    /// What the jump targets generated code may use were made under (`jit::wasm::JumpTargets`),
    /// and the generation in it, from 1.
    #[cfg(all(feature = "jit", target_arch = "wasm32"))]
    #[snapshot(skip)]
    pub jump_stamp: u64,
    #[cfg(all(feature = "jit", target_arch = "wasm32"))]
    #[snapshot(skip)]
    pub jump_generation: u32,
    /// Indexed by `SEG_*`.
    pub seg: [Seg; 6],
    pub gdtr: DescriptorTable,
    pub idtr: DescriptorTable,
    pub ldtr: Seg,
    pub tr: Seg,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    /// The four PDPT entries PAE paging walks from, latched when CR3 (or a CR0/CR4 bit that
    /// changes the paging mode) is written, as hardware does: later stores to the PDPT are not
    /// seen until the next reload. Meaningful only while PAE paging is active.
    pub pdpte: [u64; 4],
    /// Set while an NMI handler runs: further NMIs wait for `iret` (SDM 6.7.1).
    pub nmi_blocked: bool,
    pub mtrr: mtrr::Mtrr,
    pub mca: mca::Mca,
    pub rdt: rdt::Rdt,
    pub cppc: cppc::Cppc,
    pub efer: u64,
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub sfmask: u64,
    /// IA32_KERNEL_GS_BASE, exchanged with the GS base by SWAPGS.
    pub kgsbase: u64,
    pub tsc_aux: u64,
    /// What CPUID reports about the package and this processor in it.
    #[snapshot(skip)]
    pub topology: cpuid::CpuTopology,
    /// IA32_SPEC_CTRL (stored, no speculation to control; see `SPEC_CTRL_WRITABLE` in sys.rs).
    pub spec_ctrl: u64,
    /// XCR0, the enabled extended-state components (xgetbv/xsetbv). Bit 0 (x87) is always set.
    pub xcr0: u64,
    /// PKRU, two bits per protection key (`pku.rs`). Change it through `set_pkru`, which empties
    /// the TLB.
    pub pkru: u32,
    /// IA32_XSS, the supervisor state components xsaves/xrstors handle (`xsave::XSS_SUPPORTED`).
    pub xss: u64,
    /// SSP and the CET MSRs (`cet.rs`).
    pub cet: cet::Cet,
    /// AMD SVM: host/guest switching state (see `svm.rs`).
    pub svm: svm::Svm,
    /// Performance counters and the branch record (see `pmu.rs`).
    pub pmu: pmu::Pmu,
    /// MONITOR address and whether a monitor is armed for the next MWAIT.
    pub monitor_address: u64,
    pub monitor_armed: bool,
    /// The line MONITOR armed and its contents then, with several vCPUs (see `Cpu::monitor`).
    pub monitor_snapshot: Option<(u64, [u8; MONITOR_WATCH_BYTES])>,
    /// State of the generator behind rdrand/rdseed (splitmix64). Seeded by the machine.
    pub rng_state: u64,
    pub pat: u64,
    /// IA32_SYSENTER_CS, _ESP, _EIP (MSRs 0x174..=0x176).
    pub sysenter: [u64; 3],
    pub dr: [u64; 8],
    /// DEBUGCTL, the BPEXT masks and the #DB traps of the running instruction (`debug.rs`).
    pub debug: debug::DebugState,
    /// INVLPGBs any time-shared vCPU has run (machine-wide, moved by `swap_shared`) and how many
    /// of them this vCPU has caught up with (`invlpgb.rs`).
    #[snapshot(skip)]
    pub tlb_shootdown_epoch: u64,
    #[snapshot(skip)]
    pub tlb_shootdown_seen: u64,
    /// INVLPGBs that dropped translations of this vCPU, its own and those of others. Whatever
    /// waits for other vCPUs between a translation and its use compares this: once the sender's
    /// TLBSYNC is done the old page may be anything.
    #[snapshot(skip)]
    pub shootdowns_taken: u64,
    /// MSRs that are only stored: a read returns the last write and writes are accepted.
    /// An MSR that is neither handled in `rdmsr`/`wrmsr` nor listed here raises #GP, which
    /// the kernel's `rdmsr_safe` probing depends on. Seeded in `Cpu::new`.
    pub msr_misc: alloc::collections::BTreeMap<u32, u64>,
    /// TSC adjustment, effective-frequency counters, P-state, PPIN and CPUID override MSRs
    /// (`model_msr.rs`). Per vCPU.
    pub model_msrs: model_msr::ModelMsrs,
    pub xmm: [u128; 16],
    /// Bits 255:128 of YMM0-15 (AVX). Legacy SSE instructions leave them alone; VEX.128 forms zero
    /// them.
    pub ymm_hi: [u128; 16],
    /// Bits 511:256 of ZMM0-15 (AVX-512, XSAVE component ZMM_Hi256), as two 128-bit lanes each.
    pub zmm_hi: [[u128; 2]; 16],
    /// ZMM16-31 in full (XSAVE component Hi16_ZMM), lane 0 least significant.
    pub zmm_extra: [[u128; 4]; 16],
    /// Opmask registers k0-k7 (XSAVE component opmask). k0 is a real register, but as an EVEX
    /// write mask the encoding 0 means "no masking".
    pub opmask: [u64; 8],
    /// True while a VEX instruction runs through the legacy SSE kernels (see `avx.rs`): they then
    /// skip the CR4.OSFXSR gate and the 16-byte alignment rule.
    #[snapshot(skip)]
    pub vex_active: bool,
    /// The aarch64 generator's copy of the result a later `sha256rnds2` of the same block will
    /// have (`emit::Gen::sha256_rounds`). Not guest state: only the block that wrote it reads it.
    #[snapshot(skip)]
    pub sha256_next_rounds: u128,
    /// Some while a wide VEX or EVEX instruction runs its 128-bit kernels lane by lane (see
    /// `Cpu::gathering_fp_flags`): `fp_commit` then only collects the flags here, and they are
    /// checked against the masks once, for the whole instruction. Always None between
    /// instructions.
    #[snapshot(skip)]
    pub fp_lane_flags: Option<u32>,
    /// Segment register and offset of the memory operand `linear_address` last formed outside 64-bit
    /// mode, so `load_operand`/`store_operand` can check its whole extent (see `modes.rs`). Reset at
    /// the start of every instruction there.
    #[snapshot(skip)]
    pub pending_operand: core::cell::Cell<Option<(u8, u64)>>,
    /// Whether every guest access is to be checked against the segment of `pending_operand`
    /// (`Cpu::check_within_segment`): set while an instruction runs outside 64-bit mode that knows
    /// nothing of segments, the x87 and vector ones.
    #[snapshot(skip)]
    pub checks_segment: bool,
    pub mxcsr: u32,
    pub fcw: u16,
    /// TOP is in bits 11-13.
    pub fsw: u16,
    /// Abridged tag word: one bit per physical register, set when it holds a value.
    pub ftw: u16,
    /// x87 registers as raw 80-bit values, indexed by physical register; ST(i) is
    /// `st[(TOP + i) & 7]`.
    pub st: [[u8; 10]; 8],
    pub x87_pointers: X87Pointers,
    /// Set by HLT, cleared when an interrupt is delivered.
    pub halted: bool,
    /// One-instruction interrupt inhibit after `mov ss` and after an `sti` that turned IF on.
    /// `run` clears it right after `before_step` has consulted it.
    pub interrupt_shadow: bool,
    /// The `int n`, `int3` or `into` being delivered. Those advance `rip` past
    /// themselves before delivery, since that is the return address the handler gets; a fault
    /// while delivering one is reported at the instruction instead (SDM 3A 6.12.1.1), which
    /// `deliver_chain` puts back from here. Windows' HAL depends on it: its #GP handler emulates
    /// `int n` in virtual-8086 mode by reading the opcode at the saved EIP. Set and consumed
    /// within one instruction, so not saved.
    #[snapshot(skip)]
    pub software_interrupt: Option<exception::SoftwareInterrupt>,
    /// `devices_waiting`'s last answer, with the `DevHandle::unlocked_acquisitions` it holds
    /// for: until some code takes the devices again it is still true.
    #[snapshot(skip)]
    devices_waiting_as_of: Option<(u64, DevicesWaiting)>,
    /// Guest physical RAM starting at address 0. It must never be resized or moved after
    /// `Cpu::new`, because `ram_base` and the TLB addends point into it.
    #[snapshot(skip)]
    pub ram: GuestRam,
    /// Host address of `ram[0]`.
    #[snapshot(skip)]
    pub ram_base: u64,
    /// Two halves, supervisor then user, each a header with the stack entry
    /// (`TLB_HEADER_ENTRIES`), `TLB_ENTRIES_PER_MODE` data entries, as many exec
    /// entries and as many displaced data entries (`TlbEntry`, `TLB_EXEC_OFFSET`,
    /// `TLB_DISPLACED_OFFSET`). Fixed size, so its address is stable for `tlb_active_base`.
    /// Indexed through `tlb_data_index`/`tlb_exec_index`/`tlb_displaced_index` by slot.
    #[snapshot(skip)]
    pub tlb: Vec<TlbEntry>,
    /// Hits on displaced entries left until one is swapped (`TLB_DISPLACED_HITS_PER_SWAP`).
    #[snapshot(skip)]
    pub tlb_displaced_hits_left: u64,
    /// One bit per `tlb` slot that may hold something: `flush_tlb` empties only those, since a
    /// guest flushes thousands of times a second (every CR3 write) and fills only a few hundred
    /// slots in between. Every fill must set its bit, or a flush leaves that entry behind; it
    /// swaps with `tlb` (`svm::ParkedTlb`).
    #[snapshot(skip)]
    pub tlb_filled: Vec<u64>,
    /// The slots of `tlb_filled` whose entry is a global page, which a CR3 write keeps. Never
    /// set without the slot's `tlb_filled` bit.
    #[snapshot(skip)]
    pub tlb_global: Vec<u64>,
    /// The slots of `tlb_filled` whose entry came from a large leaf (`TLB_FLAG_LARGE`). The soft
    /// TLB holds such a leaf as one entry per 4 KiB page touched, in unrelated slots, so an
    /// INVLPG of the leaf's base would otherwise leave the others behind (Linux flushes a
    /// transparent huge page with one INVLPG at its base). Never set without the `tlb_filled` bit.
    #[snapshot(skip)]
    pub tlb_large: Vec<u64>,
    /// Where the `tlb_large` entries may be; it swaps with them (`svm::ParkedTlb`).
    #[snapshot(skip)]
    pub tlb_large_regions: LargeRegions,
    /// The slots of `tlb_filled` holding a supervisor translation of a user page that SMAP allows
    /// only because EFLAGS.AC is set (`Cpu::translate`). AC changes without a TLB flush, so
    /// every path that clears it must empty them (`forget_ac_translations`), or a kernel access
    /// after `clac` skips the #PF. Never set without the `tlb_filled` bit, never global.
    #[snapshot(skip)]
    pub tlb_needs_ac: Vec<u64>,
    /// Bit `w` set while word `w` of `tlb_needs_ac` may be non-zero, so emptying them after a
    /// `clac` (Linux runs one per user copy) visits the few words in use, not all of them.
    #[snapshot(skip)]
    pub tlb_needs_ac_words: u128,

    #[snapshot(skip)]
    pub decode_cache: Vec<DecodeCacheEntry>,
    /// Bumping it invalidates the whole decode cache at once. Starts at 1 so the zeroed
    /// entries (generation 0) never match. 64 bits wide so it cannot wrap back to a value
    /// that stale entries still carry (a u32 would after about 4e9 flushes).
    #[snapshot(skip)]
    pub decode_cache_generation: u64,
    /// One byte per guest physical page: nonzero while a cached decode or a JIT block was
    /// built from that page. Stores to such pages take the slow path and call `code_written`.
    /// Devices see it through `GuestMem` for the same purpose.
    #[snapshot(skip)]
    pub page_has_code: CodePages,
    /// Pages whose `page_has_code` byte is set, so `flush_decode` can clear them without
    /// scanning the whole array. May list pages already cleared by `code_written`.
    #[snapshot(skip)]
    pub pages_with_code: Vec<u32>,
    #[snapshot(skip)]
    pub dev: DevHandle,
    /// This vCPU's local APIC's task priority register, shared with the APIC (which saves it).
    #[snapshot(skip)]
    pub task_priority: crate::dev::apic::TaskPriority,
    /// `task_priority.address()`, for generated code.
    #[snapshot(skip)]
    pub task_priority_address: u64,
    /// Present when the machine boots a disk's boot sector: the BIOS services run as host code
    /// (`bios.rs`).
    #[cfg(not(freestanding))]
    #[snapshot(skip)]
    pub bios: Option<Box<bios::Bios>>,
    /// Instructions retired; guest time is derived from it. `run` adds one before an
    /// instruction executes, so an instruction that faults is counted too.
    pub icount: u64,
    /// Virtual time added while halted: the clock jumps to the next device deadline instead of
    /// executing instructions. Stays 0 with a `wall_clock`, which just waits.
    #[snapshot(skip)]
    pub idle_skipped_ns: u64,
    /// With several vCPUs the clock is not the raw `icount` (see `smp.rs`): guest time is
    /// `time_base_ns` plus the instructions retired since `slice_base_icount` divided by
    /// `time_divisor`, the number of vCPUs that were running when the slice began. With one vCPU
    /// the divisor is 1 and the base 0, which is `icount * NS_PER_INSN`. `time_carry` is the
    /// instructions that did not make a whole nanosecond yet, kept while the divisor stays put.
    #[snapshot(skip)]
    pub time_base_ns: u64,
    #[snapshot(skip)]
    pub slice_base_icount: u64,
    #[snapshot(skip)]
    pub time_divisor: u64,
    #[snapshot(skip)]
    pub time_carry: u64,
    /// `icount` at which `service_events` runs next.
    #[snapshot(skip)]
    pub next_event: u64,
    /// The `icount` at which running generated code stops: `next_event`, or one below any count
    /// once `block_exit_requested`. Its own count is relative to this, and it is worked out again
    /// each time Rust returns to generated code (`arch_a64::reload_pinned`,
    /// `arch_x64::load_icount`), so whoever changes either of those two on the vCPU's own thread
    /// need not know. Nothing changes them from
    /// another thread; that goes through `attention`.
    #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[snapshot(skip)]
    pub icount_limit: u64,
    /// Host time before which `service_events` leaves the devices alone (`MIN_DEVICE_TICK_NS`).
    /// Per CPU even when time-sharing: each CPU ticking on its own turn only ticks more often.
    #[snapshot(skip)]
    next_device_tick_ns: u64,
    /// `icount` and guest time at the last `service_events` on the realtime clock.
    #[snapshot(skip)]
    last_event_check: (u64, u64),
    #[snapshot(skip)]
    pub stop: Arc<AtomicBool>,
    #[snapshot(skip)]
    pub log: Option<LogFn>,
    /// Host callback run on every device tick; its argument is true when the guest is idle with
    /// nothing scheduled (only needed on UEFI, where the host has to be polled for input).
    #[snapshot(skip)]
    pub poll: Option<PollFn>,
    /// Keys already reported by `log_once`.
    #[snapshot(skip)]
    pub logged: alloc::collections::BTreeSet<u64>,
    /// Number of `flush_decode` calls, for `dump`.
    #[snapshot(skip)]
    pub flushes: u64,
    /// Realtime mode: guest time is this host clock and halting really waits. `None` is the
    /// deterministic virtual clock.
    #[snapshot(skip)]
    pub wall_clock: Option<WallClock>,
    /// Instructions the last JIT block retired before it exited; `run_verify` replays that many
    /// on the interpreter.
    #[snapshot(skip)]
    pub last_block_insns: u64,
    /// Exception raised inside a JIT helper. Generated code only gets a status code back;
    /// `step_block` picks the exception up from here.
    #[snapshot(skip)]
    pub pending: Option<Exception>,
    #[snapshot(skip)]
    pub jit: Option<Box<crate::jit::Jit>>,
    /// Most recent instruction addresses, recorded only when debugging.
    #[snapshot(skip)]
    pub trace: Option<alloc::collections::VecDeque<u64>>,
    /// How many times each kind of instruction went through `helper_exec` (see
    /// `jit::helpers::histogram_key`), counted only when debugging: what is left to lower.
    #[snapshot(skip)]
    pub helper_histogram: Option<alloc::collections::BTreeMap<u64, u64>>,
    /// Test knob: the instructions a JIT block may have, below `jit::blocks::MAX_INSNS`. With 1,
    /// `Harness::run(1)` is one instruction on the JIT too (`hwcorpus::trace`).
    #[cfg(test)]
    #[snapshot(skip)]
    pub test_block_insns: usize,
    /// How many #VMEXITs of each exit code (with the port number for I/O exits, see
    /// `svm::exit_histogram_key`) the guest hypervisor took, counted only when debugging.
    #[snapshot(skip)]
    pub svm_exit_histogram: Option<alloc::collections::BTreeMap<u64, u64>>,
    /// This vCPU's number, which is also the APIC id it starts with, and how many there are.
    #[snapshot(skip)]
    pub cpu_index: u32,
    #[snapshot(skip)]
    pub cpu_count: u32,
    /// More than one vCPU: the run loop hands control back to the scheduler (`smp.rs`) at every
    /// event tick, at `pause` and while halted.
    #[snapshot(skip)]
    pub multi: bool,
    /// Halted since power-on or INIT until a start-up IPI arrives (the "wait-for-SIPI" state).
    pub wait_for_sipi: bool,
    /// While a `pause` has pulled `next_event` forward to force a yield, the deadline it
    /// displaced; 0 otherwise. `before_step` puts it back.
    #[snapshot(skip)]
    pub pause_resume_event: u64,
    /// The cache line an MWAIT is waiting on (physical address) and its contents when the wait
    /// began; the scheduler wakes the vCPU when another vCPU or a device changes them.
    pub mwait_watch: Option<(u64, [u8; MONITOR_WATCH_BYTES])>,
    /// Counts pages that gained translated code. A vCPU that has not run since the count last
    /// moved may hold write tags for such a page in its private TLB; `Smp::switch_to` revokes
    /// them (machine-wide, so it moves with `dev`).
    #[snapshot(skip)]
    pub code_mark_epoch: u64,
    /// The `code_mark_epoch` this vCPU's TLB is up to date with.
    #[snapshot(skip)]
    pub code_mark_seen: u64,
    /// Guest memory accesses use x86 ordering and atomic page-table updates (`atomic.rs`): set
    /// when this vCPU runs on its own host thread beside others.
    #[snapshot(skip)]
    pub ordered_memory: bool,
    /// How the instruction being executed treats its memory destination: see `Rmw`.
    #[snapshot(skip)]
    pub rmw: Rmw,
    /// Set when this vCPU runs on its own host thread (`vcpus.rs`).
    #[snapshot(skip)]
    pub threads: Option<vcpus::ThreadRuntime>,
    /// How much of the shared invalidation log this vCPU has applied.
    #[snapshot(skip)]
    pub invalidation_seen: u64,
    /// `pause`s executed, so a spinning threaded vCPU yields its host core now and then.
    #[snapshot(skip)]
    pub pause_count: u32,
    /// This vCPU is inside `with_exclusive`; a nested request runs in place.
    #[snapshot(skip)]
    pub in_exclusive: bool,
    /// Set while the native JIT's code runs, helpers it calls included.
    #[snapshot(skip)]
    pub in_generated_code: bool,
    /// Translations went while `jit` was away, as it is in `step_block` while it translates and
    /// may wait for another vCPU's INVLPGB: the return rings must go once it is back. On
    /// WebAssembly: the generations of `jump_stamp` start over, and the jump targets must go.
    #[snapshot(skip)]
    pub returns_outdated: bool,
    /// Large leaves behind the soft TLB (see `LargePage`): 2 MiB ones at `large_page_slot`,
    /// 1 GiB ones round robin from `giant_page_next` after them. Near the end of the struct:
    /// generated code never reads it, and the fields it does read must stay within their short
    /// load offsets.
    #[snapshot(skip)]
    pub large_pages: [LargePage; LARGE_PAGE_CACHE_ENTRIES],
    #[snapshot(skip)]
    pub giant_page_next: usize,
    /// The paging-structure cache (`PageTableCacheEntry`), direct-mapped by region. Valid
    /// entries carry `page_table_generation`, which every flush bumps, so a flush costs nothing.
    /// Restore flushes the TLB, which empties it.
    #[snapshot(skip)]
    pub page_tables: [PageTableCacheEntry; PAGE_TABLE_CACHE_ENTRIES],
    #[snapshot(skip)]
    pub page_table_generation: u32,
    /// The machine's debugger, when it has one (`MachineConfig::gdb_stub`). Host-side.
    #[snapshot(skip)]
    pub debugger: Option<Arc<crate::gdb::DebugLink>>,
    /// What the debugger watches for on this vCPU (`gdb.rs`). Host-side: a resumed machine
    /// gets it again from `attach_debugger`.
    #[snapshot(skip)]
    pub gdb: gdb::GdbVcpu,
    /// The VM that direct blocks run in (`jit/host_mmu/`), once this vCPU has run one, for the
    /// rest of its thread's run. Whatever empties or narrows the soft TLB does so to its tables
    /// (`cpu/host_mmu.rs`).
    #[cfg(host_mmu)]
    #[snapshot(skip)]
    pub host_mmu: Option<crate::jit::host_mmu::VcpuVm>,
    #[cfg(host_mmu)]
    #[snapshot(skip)]
    pub host_mmu_view: host_mmu::HostMmuView,
    /// Which code runs in it.
    #[cfg(host_mmu)]
    #[snapshot(skip)]
    pub host_mmu_policy: crate::jit::host_mmu::Policy,
    /// Block transitions by kind (`jit::transitions`), which generated code counts with the
    /// `jit-stats` feature. Last, so the fields before it keep their offsets.
    #[cfg(jit_stats)]
    #[snapshot(skip)]
    pub jit_transitions: [u64; crate::jit::transitions::TRANSITION_KINDS],
}

/// The state of a locked read-modify-write while `Cpu::exec_locked` runs it on a vCPU that shares
/// memory with others. The instruction's ordinary code loads its destination with `load_operand`
/// and stores the result with `store_operand`; those two see this state and turn the pair into a
/// compare-and-swap, so every locked instruction (add, inc, bts, xadd, cmpxchg, xchg, ...) is
/// atomic without a second implementation of each.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    /// Plain accesses.
    Off,
    /// A locked instruction being run with the other vCPUs stopped (`Cpu::with_exclusive`):
    /// plain accesses, and `exec` must not treat it as locked again.
    Plain,
    /// Locked, destination not loaded yet.
    Armed,
    /// The destination (`host` is a host address) held `value`; the matching store must still
    /// find it there.
    Loaded {
        host: usize,
        size: u8,
        value: u64,
        page: usize,
    },
    /// The operand is split across a page or not naturally aligned: no host atomic covers it, so
    /// the instruction has to run with the other vCPUs stopped.
    NeedsExclusive,
}

/// What `Cpu::build` needs besides the boot state: the machine-wide handles a vCPU shares with the
/// others, and how many there are.
struct MachineParts {
    ram: GuestRam,
    page_has_code: CodePages,
    dev: DevHandle,
    ram_bytes: usize,
    cpu_count: u32,
    /// What CPUID reports, `x2apic_id` included.
    topology: cpuid::CpuTopology,
    /// The bootstrap processor builds its own decode cache; a secondary gets one from the
    /// scheduler (time-sharing) or `give_private_caches` (threads).
    with_decode_cache: bool,
}

/// Size of the line MONITOR arms and the unit of the wait-on-store check.
pub(crate) const MONITOR_WATCH_BYTES: usize = 64;

impl Cpu {
    /// Starts in 64-bit long mode with paging already on, as the Linux 64-bit boot protocol
    /// leaves it (`docs/plans/02-boot.md`): there is no firmware to set any of this up.
    pub fn new(
        ram: impl Into<GuestRam>,
        boot: BootState,
        console: ConsoleHandle,
        stop: Arc<AtomicBool>,
        log: Option<LogFn>,
        dev_config: DevConfig,
    ) -> Self {
        let ram = ram.into();
        let ram_bytes = ram.len();
        let pages = ram_bytes >> PAGE_SHIFT;
        let cpu_count = dev_config.cpus.max(1) as u32;
        let profile = profile::CpuProfile::new(cpu_count, dev_config.smt);
        #[cfg(not(freestanding))]
        let acpi_tables = dev_config.acpi_tables;
        let devices = DevHandle::new(Devices::new(console, dev_config));
        let parts = MachineParts {
            ram,
            page_has_code: CodePages::new(pages),
            dev: devices,
            ram_bytes,
            cpu_count,
            topology: profile.topology(0),
            with_decode_cache: true,
        };
        let cpu = Self::build(parts, boot, stop, log);
        // `MachineConfig::boot_disk` needs a disk, so a freestanding build never gets here.
        #[cfg(not(freestanding))]
        let cpu = {
            let mut cpu = cpu;
            if boot.mode == crate::boot::BootMode::Bios {
                cpu.bios_install(acpi_tables);
                cpu.bios_boot();
            }
            cpu
        };
        cpu
    }

    /// A vCPU that is not the bootstrap processor: waiting for a start-up IPI. It shares the
    /// machine-wide state (RAM, code-page flags, devices) with `bsp`; the decode cache and JIT
    /// stay empty until the scheduler hands them over (time-sharing) or the vCPU's thread makes
    /// its own.
    pub fn new_secondary(index: u32, bsp: &Cpu) -> Self {
        let boot = BootState {
            mode: crate::boot::BootMode::Real16,
            ..Default::default()
        };
        let parts = MachineParts {
            ram: bsp.ram.clone(),
            page_has_code: bsp.page_has_code.clone(),
            dev: bsp.dev.for_cpu(index as usize),
            ram_bytes: bsp.ram.len(),
            cpu_count: bsp.cpu_count,
            // The local APIC id is the vCPU number, and `profile.rs` numbers the threads so that
            // the x2APIC id CPUID reports is too.
            topology: cpuid::CpuTopology {
                x2apic_id: index,
                ..bsp.topology
            },
            with_decode_cache: false,
        };
        let mut cpu = Self::build(parts, boot, bsp.stop.clone(), bsp.log.clone());
        cpu.ram_base = bsp.ram_base;
        cpu.cpu_index = index;
        cpu.cpu_count = bsp.cpu_count;
        cpu.multi = true;
        cpu.wall_clock = bsp.wall_clock.clone();
        cpu.halted = true;
        cpu.wait_for_sipi = true;
        cpu.attach_debugger(bsp.debugger.clone());
        #[cfg(host_mmu)]
        {
            cpu.host_mmu_policy = bsp.host_mmu_policy.sibling();
        }
        cpu
    }

    fn build(
        parts: MachineParts,
        boot: BootState,
        stop: Arc<AtomicBool>,
        log: Option<LogFn>,
    ) -> Self {
        let MachineParts {
            ram,
            page_has_code,
            dev,
            ram_bytes,
            cpu_count,
            topology,
            with_decode_cache,
        } = parts;
        // Stored-only MSRs; names follow Linux's msr-index.h.
        /// MSR_AMD64_PATCH_LEVEL: the microcode revision. Linux treats 0 as "no microcode
        /// information" and invents the lowest known revision. On family 1Ah it also gates RDSEED:
        /// `init_amd_zen5` clears the CPUID bit (and logs "RDSEED32 is broken") unless the revision
        /// is at least the fixed one in its `zen5_rdseed_microcode` table, which for Turin (model
        /// 02h stepping 1, `cpuid::SIGNATURE`) is exactly this value. Lowering it loses `rdseed`.
        const MSR_UCODE_REV: u32 = 0x8b;
        const UCODE_REV_TURIN: u64 = 0x0b00_215a;
        const MSR_AMD64_NB_CFG: u32 = 0xc001_001f;
        const MSR_AMD64_LS_CFG: u32 = 0xc001_1020;
        const MSR_AMD64_DE_CFG: u32 = 0xc001_1029;
        const HWCR_INITIAL: u64 = 1 << 24;
        /// AMD's memory-typing MSRs (APM vol. 2 sec. 7.9): SYSCFG enables the fixed and variable
        /// MTRRs (bits 18 and 20), and TOP_MEM / TOP_MEM2 bound DRAM below and above 4 GiB.
        /// Stored only, like the MTRRs themselves.
        const MSR_AMD64_SYSCFG: u32 = 0xc001_0010;
        const MSR_AMD64_IORR_FIRST: u32 = 0xc001_0016;
        const MSR_AMD64_IORR_LAST: u32 = 0xc001_0019;
        const MSR_AMD64_TOP_MEM: u32 = 0xc001_001a;
        const MSR_AMD64_TOP_MEM2: u32 = 0xc001_001d;
        const SYSCFG_INITIAL: u64 = (1 << 18) | (1 << 20);
        /// Instruction-cache, data-cache and bus-unit configuration and the Zen 4 branch predictor
        /// control: Linux and Xen set workaround bits in these with rdmsr/wrmsr_safe depending on
        /// family and model. Storage only, so the read-modify-write sequences succeed quietly.
        const MSR_AMD64_IC_CFG: u32 = 0xc001_1021;
        const MSR_AMD64_DC_CFG: u32 = 0xc001_1022;
        const MSR_AMD64_BU_CFG2: u32 = 0xc001_102a;
        const MSR_ZEN4_BP_CFG: u32 = 0xc001_102e;

        // TOP_MEM is where DRAM ends below the PCI hole; TOP_MEM2 is where the DRAM remapped
        // above 4 GiB ends, zero when there is none (APM vol. 2 sec. 7.9.1).
        let top_of_memory = crate::ram::low_ram_end(ram_bytes as u64);
        let top_of_high_memory = crate::ram::high_ram_end(ram_bytes as u64);
        let task_priority = dev.lock().lapic().task_priority();
        // A secondary vCPU gets its decode cache from the scheduler.
        let has_machine_state = with_decode_cache;
        let flat = |sel: u16, flags: u32| Seg {
            sel,
            base: 0,
            limit: SEG_LIMIT_4GIB,
            flags,
        };
        let flat_data = flat(boot.ds, SEG_FLAGS_FLAT_DATA);
        let mut seg = [Seg::default(); 6];
        seg[SEG_ES] = flat_data;
        seg[SEG_CS] = flat(boot.cs, SEG_FLAGS_CODE64);
        seg[SEG_SS] = flat_data;
        seg[SEG_DS] = flat_data;
        let mut gpr = [0u64; 16];
        gpr[GPR_RSI] = boot.rsi;
        gpr[GPR_RDI] = boot.rdi;
        let mut cpu = Cpu {
            gpr,
            rip: boot.rip,
            eflags: flags::RESERVED_ONE,
            lazy_op: LazyFlagsOp::Eflags,
            lazy_size: 8,
            lazy_dst: 0,
            lazy_src: 0,
            lazy_src2: 0,
            seg,
            gdtr: DescriptorTable {
                base: boot.gdt_base,
                limit: boot.gdt_limit,
            },
            idtr: DescriptorTable::default(),
            ldtr: Seg::default(),
            tr: Seg::default(),
            cr0: CR0_PG | CR0_NE | CR0_ET | CR0_MP | CR0_PE,
            cr2: 0,
            cr3: boot.cr3,
            cr4: CR4_PAE,
            pdpte: [0; 4],
            nmi_blocked: false,
            mtrr: mtrr::Mtrr::new(),
            mca: mca::Mca::new(),
            rdt: rdt::Rdt::new(),
            cppc: cppc::Cppc::new(),
            efer: EFER_LMA | EFER_LME,
            star: 0,
            lstar: 0,
            cstar: 0,
            sfmask: 0,
            kgsbase: 0,
            tsc_aux: 0,
            topology,
            spec_ctrl: 0,
            xcr0: xsave::XCR0_X87,
            pkru: 0,
            xss: 0,
            cet: cet::Cet::default(),
            svm: svm::Svm::new(),
            pmu: pmu::Pmu::new(),
            monitor_address: 0,
            monitor_armed: false,
            monitor_snapshot: None,
            rng_state: DEFAULT_RANDOM_SEED,
            pat: PAT_POWER_ON_DEFAULT,
            sysenter: [0; 3],
            dr: [0, 0, 0, 0, 0, 0, DR6_RESET, DR7_RESET],
            debug: Default::default(),
            tlb_shootdown_epoch: 0,
            tlb_shootdown_seen: 0,
            shootdowns_taken: 0,
            msr_misc: [
                (MSR_UCODE_REV, UCODE_REV_TURIN),
                (mca::MSR_HWCR, HWCR_INITIAL),
                (MSR_AMD64_NB_CFG, 0),
                (MSR_AMD64_LS_CFG, 0),
                (MSR_AMD64_DE_CFG, 0),
                (MSR_AMD64_IC_CFG, 0),
                (MSR_AMD64_DC_CFG, 0),
                (MSR_AMD64_BU_CFG2, 0),
                (MSR_ZEN4_BP_CFG, 0),
                (MSR_AMD64_SYSCFG, SYSCFG_INITIAL),
                (MSR_AMD64_TOP_MEM, top_of_memory),
                (MSR_AMD64_TOP_MEM2, top_of_high_memory),
            ]
            .into_iter()
            .chain((MSR_AMD64_IORR_FIRST..=MSR_AMD64_IORR_LAST).map(|msr| (msr, 0)))
            .chain(model_msr::STORED_ONLY)
            .collect(),
            model_msrs: model_msr::ModelMsrs::default(),
            cpl: 0,
            xmm: [0; 16],
            ymm_hi: [0; 16],
            zmm_hi: [[0; 2]; 16],
            zmm_extra: [[0; 4]; 16],
            opmask: [0; 8],
            vex_active: false,
            sha256_next_rounds: 0,
            fp_lane_flags: None,
            pending_operand: core::cell::Cell::new(None),
            checks_segment: false,
            mxcsr: MXCSR_RESET,
            fcw: FCW_RESET,
            fsw: 0,
            ftw: 0,
            st: [[0; 10]; 8],
            x87_pointers: X87Pointers::default(),
            halted: false,
            interrupt_shadow: false,
            software_interrupt: None,
            devices_waiting_as_of: None,
            ram,
            tlb: empty_tlb(),
            tlb_displaced_hits_left: TLB_DISPLACED_HITS_PER_SWAP,
            tlb_filled: vec![0; TLB_FILLED_WORDS],
            tlb_global: vec![0; TLB_FILLED_WORDS],
            tlb_large: vec![0; TLB_FILLED_WORDS],
            tlb_large_regions: LargeRegions::EMPTY,
            tlb_needs_ac: vec![0; TLB_FILLED_WORDS],
            tlb_needs_ac_words: 0,
            tlb_holds_ac_translations: false,
            ram_base: 0,
            decode_cache: if has_machine_state {
                vec![
                    DecodeCacheEntry {
                        gpa: 0,
                        generation: 0,
                        insn: Insn::default()
                    };
                    DECODE_CACHE_ENTRIES
                ]
            } else {
                Vec::new()
            },
            decode_cache_generation: 1,
            page_has_code,
            pages_with_code: Vec::new(),
            dev,
            task_priority_address: task_priority.address(),
            task_priority,
            #[cfg(not(freestanding))]
            bios: None,
            icount: 0,
            idle_skipped_ns: 0,
            time_base_ns: 0,
            slice_base_icount: 0,
            time_divisor: 1,
            time_carry: 0,
            next_event: 0,
            #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
            icount_limit: 0,
            next_device_tick_ns: 0,
            last_event_check: (0, 0),
            stop,
            log,
            poll: None,
            logged: Default::default(),
            flushes: 0,
            wall_clock: None,
            last_block_insns: 0,
            pending: None,
            jit: None,
            tlb_active_base: 0,
            large_pages: [LARGE_PAGE_EMPTY; LARGE_PAGE_CACHE_ENTRIES],
            giant_page_next: 0,
            page_tables: [PageTableCacheEntry::default(); PAGE_TABLE_CACHE_ENTRIES],
            page_table_generation: 1,
            debugger: None,
            gdb: Default::default(),
            ordered_memory: false,
            rmw: Rmw::Off,
            threads: None,
            invalidation_seen: 0,
            pause_count: 0,
            in_exclusive: false,
            in_generated_code: false,
            returns_outdated: false,
            block_exit_requested: false,
            #[cfg(test)]
            test_guarded_float: false,
            jit_code_tag: 0,
            #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
            return_ring: 0,
            chain_phys_bias: 0,
            #[cfg(all(feature = "jit", target_arch = "wasm32"))]
            jump_stamp: 0,
            #[cfg(all(feature = "jit", target_arch = "wasm32"))]
            jump_generation: 1,
            shadow_stack_on: false,
            host_float_armed: false,
            host_fpcr: 0,
            prepaid_icount: 0,
            region_skipped: 0,
            slow_access_insn: 0,
            trace: None,
            helper_histogram: None,
            #[cfg(test)]
            test_block_insns: usize::MAX,
            svm_exit_histogram: None,
            #[cfg(host_mmu)]
            host_mmu: None,
            #[cfg(host_mmu)]
            host_mmu_view: host_mmu::HostMmuView::EMPTY,
            #[cfg(host_mmu)]
            host_mmu_policy: Default::default(),
            #[cfg(jit_stats)]
            jit_transitions: [0; crate::jit::transitions::TRANSITION_KINDS],
            cpu_index: 0,
            cpu_count,
            multi: cpu_count > 1,
            wait_for_sipi: false,
            pause_resume_event: 0,
            mwait_watch: None,
            code_mark_epoch: 0,
            code_mark_seen: 0,
        };
        cpu.ram_base = cpu.ram.as_ptr() as u64;
        cpu.set_cpl(0);
        match boot.mode {
            crate::boot::BootMode::Long64 => {}
            crate::boot::BootMode::Real16 => {
                cpu.reset_to_real_mode();
                // The chipset would alias the top of the 4 GiB space onto the BIOS; there is no
                // ROM here, so execution starts at the same code through the plain real-mode
                // address.
                cpu.seg[SEG_CS].base = (cpu.seg[SEG_CS].sel as u64) << 4;
            }
            crate::boot::BootMode::Protected32 => cpu.enter_boot_protected_mode(boot),
            // `Cpu::new` installs the BIOS itself, because it alone still has the `DevConfig`.
            crate::boot::BootMode::Bios => cpu.reset_to_real_mode(),
        }
        cpu
    }

    /// The address of the first data entry of one half of `tlb`.
    pub(crate) fn tlb_half_base(&self, user: bool) -> u64 {
        self.tlb.as_ptr() as u64 + TLB_HEADER_BYTES as u64 + user as u64 * TLB_HALF_BYTES as u64
    }

    /// Switches the privilege level and the TLB half that goes with it.
    pub fn set_cpl(&mut self, cpl: u8) {
        #[cfg(host_mmu)]
        self.host_mmu_policy
            .cpl_changes(self.cpl, cpl, self.cr3, self.icount);
        self.cpl = cpl;
        self.tlb_active_base = self.tlb_half_base(cpl == USER_CPL);
        #[cfg(all(feature = "jit", target_arch = "wasm32"))]
        self.renew_jump_stamp();
        self.pmu_mode_changed();
    }

    /// Whether the run loop, entered at this instruction boundary, would find nothing to do before
    /// the next instruction (`before_step`, the event deadline aside, which chained blocks check
    /// themselves): no interrupt or NMI that could be taken now, no request from another thread.
    /// For generated code that has just let interrupts in and wants to run on. May say no
    /// needlessly (any SVM or debugger involvement does); must never say yes to an interrupt that
    /// is already waiting, or the guest takes it thousands of instructions late.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn nothing_waits(&mut self) -> bool {
        if self.svm.guest.is_some() || !self.svm.gif || self.debugger.is_some() {
            return false;
        }
        let interrupts_enabled = self.eflags & flags::IF != 0;
        if self.threads.is_some() {
            let ignored = if interrupts_enabled {
                0
            } else {
                vcpus::ATTENTION_IRQ
            };
            return self.attention() & !ignored == 0;
        }
        let waiting = self.devices_waiting();
        !(waiting.interrupt && interrupts_enabled || waiting.nmi && !self.nmi_blocked)
    }

    /// Whether generated code may go on at `rip` without the run loop after an instruction that
    /// can change the privilege level, the flags and the address space (`jit::helpers::
    /// chains_after`): blocks chain (the lockstep verifier's do not), the JIT still runs this
    /// code, in the mode its return ring and `chain_phys_bias` were set up for, and
    /// `nothing_waits`. Sets the shadow-stack switch for the new privilege level, which
    /// `step_block` otherwise latches per entry, and moves to the blocks compiled for it.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn may_chain(&mut self) -> bool {
        if self.block_exit_requested
            || self.interrupt_shadow
            || !self.jit.as_ref().is_some_and(|jit| jit.chains())
        {
            return false;
        }
        // Every iretq from a fault loads RF. With no breakpoint for it to hold off (`uses_jit`
        // checks once it is clear) all it does is go away with the next instruction, so it goes
        // now. The next block has to run for that, so not if the event deadline could stop it: an
        // interrupt taken there pushes RF. One raised later on another thread can still find the
        // block not started; its frame lacks an RF that holds off nothing.
        let resume = self.eflags & flags::RF;
        if resume != 0 && self.icount + BLOCK_INSNS_LIMIT >= self.next_event {
            return false;
        }
        self.eflags &= !flags::RF;
        // Blocks of the other tier run on the other side of the VM's edge, which only
        // `step_block` crosses.
        #[cfg(host_mmu)]
        let stays_in_tier = (self.code_tag() ^ self.jit_code_tag) & modes::HOST_MMU_CODE_TAG == 0;
        #[cfg(not(host_mmu))]
        let stays_in_tier = true;
        let goes_on = self.uses_jit()
            && self.jit_mode() == Some(modes::JitMode::from_code_tag(self.jit_code_tag))
            && stays_in_tier
            && self.nothing_waits();
        if goes_on {
            self.shadow_stack_on = self.shadow_stack_active();
            #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
            self.set_code_tag(self.code_tag());
        } else {
            self.eflags |= resume;
        }
        goes_on
    }

    /// Whether the next step runs a JIT block: code in a mode the JIT compiles (`jit_mode`) with a
    /// JIT, unless a performance
    /// counter or the branch record has to see every instruction (`pmu.rs`) or something may
    /// raise a #DB or #AC (`debug.rs`). Shadow stacks do not matter: generated near calls and returns
    /// use them when `shadow_stack_on` says so. The one predicate for interpreter or JIT:
    /// `dispatch_step` and `--verify` decide by it.
    pub(crate) fn uses_jit(&self) -> bool {
        self.jit.is_some()
            && self.jit_mode().is_some()
            && !self.pmu.precise
            && !self.debug_slow_path()
    }

    pub fn now_ns(&self) -> u64 {
        // Not cached per slice: a guest spinning on rdtsc or the PIT must see time pass between
        // two reads, and the host clock never runs backwards on its own.
        if let Some(wall) = &self.wall_clock {
            return wall.elapsed_ns();
        }
        // A slow-path access from the middle of a JIT block: count the block's earlier
        // instructions that `icount` has not been charged for yet.
        let unpaid = self
            .slow_access_insn
            .saturating_sub(1)
            .saturating_sub(self.prepaid_icount);
        // In that order: in a JIT region that jumped over instructions `icount` is short of them
        // until the block pays (`jit::blocks::RegionPlan`), and only with `unpaid` added is it
        // the true count again, never below `slice_base_icount`.
        let busy = self
            .icount
            .wrapping_add(unpaid)
            .wrapping_sub(self.slice_base_icount)
            + self.time_carry;
        self.time_base_ns + busy / self.time_divisor * NS_PER_INSN + self.idle_skipped_ns
    }

    /// The TSC is guest time in nanoseconds, moved by whatever a write of the TSC MSR set
    /// (`model_msr.rs`), and scaled and offset inside an SVM guest.
    pub fn tsc(&self) -> u64 {
        self.svm_visible_tsc(self.now_ns().wrapping_add(self.model_msrs.tsc_adjust))
    }

    /// Logs `msg` at most once per `key`. Callers keep their key ranges disjoint by adding the
    /// object id (page, MSR number) to a per-site base.
    pub fn log_once(&mut self, key: u64, msg: impl FnOnce() -> String) {
        if self.logged.insert(key)
            && let Some(l) = &self.log
        {
            l(&msg());
        }
    }

    pub fn tick_devices(&mut self, now: u64) {
        if let Some(poll) = &self.poll {
            poll(false);
        }
        let written_code_pages = {
            let barrier = self.threads.as_ref().map(|t| &t.links.dma_in_flight);
            let mut mem = GuestMem::for_pages(&mut self.ram, &self.page_has_code)
                .with_code_write_barrier(barrier);
            self.dev.lock().tick(now, &mut mem);
            mem.code_pages_written
        };
        // DMA by devices bypasses the store path, so tell the code caches about it.
        let wrote_code = !written_code_pages.is_empty();
        for page in written_code_pages {
            self.code_written(page);
        }
        if wrote_code {
            self.lower_code_write_barrier();
        }
    }

    fn service_events(&mut self) -> Option<ExitReason> {
        if self.stop.load(Ordering::Relaxed) {
            return Some(ExitReason::Stopped);
        }
        if self.threads.is_some() {
            // The device thread ticks the devices, all but this vCPU's local APIC timer, and
            // `thread_attention` notices the machine ending at every block boundary.
            self.fire_own_timer();
            #[cfg(host_mmu)]
            if self.takes_long_deadline() {
                self.next_event = self.icount + host_mmu::DIRECT_EVENT_INTERVAL;
                return None;
            }
            self.next_event = self.icount + EVENT_INTERVAL;
            return None;
        }
        let now = self.now_ns();
        let mut interval = EVENT_INTERVAL;
        if self.wall_clock.is_some() {
            let tick_is_due = now >= self.next_device_tick_ns;
            if tick_is_due {
                self.next_device_tick_ns = now + MIN_DEVICE_TICK_NS;
            }
            interval = self.instructions_until_tick(now);
            #[cfg(host_mmu)]
            if self.takes_long_deadline() {
                interval = host_mmu::DIRECT_EVENT_INTERVAL;
            }
            if !tick_is_due {
                self.next_event = self.icount + interval;
                return None;
            }
        }
        self.tick_devices(now);
        if self.dev.lock().reset_requested {
            return Some(ExitReason::Reset);
        }
        if self.dev.lock().shutdown_requested() {
            return Some(ExitReason::Shutdown);
        }
        self.next_event = self.icount + interval;
        None
    }

    /// How many instructions to run before the realtime clock is worth another look: half of
    /// what the guest would get through by the next device tick at the speed it ran since the
    /// last look, because the speed may drop. Leaving generated code and reading the clock every
    /// `EVENT_INTERVAL`, up to twenty times per tick, cost a busy shell over 1%. Not for vCPUs
    /// with a thread each: the interval bounds how long an IPI waits for them.
    fn instructions_until_tick(&mut self, now: u64) -> u64 {
        let (last_icount, last_ns) =
            core::mem::replace(&mut self.last_event_check, (self.icount, now));
        // The interval is also the quantum of vCPUs that share a thread.
        if self.multi {
            return EVENT_INTERVAL;
        }
        let ran = self.icount.saturating_sub(last_icount);
        let elapsed = now.saturating_sub(last_ns);
        let left = self.next_device_tick_ns.saturating_sub(now);
        ran.saturating_mul(left / 2)
            .checked_div(elapsed)
            .unwrap_or(0)
            .clamp(EVENT_INTERVAL, MAX_EVENT_INTERVAL)
    }

    fn pending_interrupt(&mut self) -> Option<u8> {
        if self.eflags & flags::IF == 0 || self.interrupt_shadow {
            return None;
        }
        self.dev.lock().interrupt_ack()
    }

    /// Takes a pending NMI at this instruction boundary. NMIs ignore IF but not the one-instruction
    /// shadow of `mov ss`, and a second one waits until the handler's `iret` (SDM 6.7.1).
    fn take_pending_nmi(&mut self) -> bool {
        if !self.nmi_recognized() {
            return false;
        }
        self.dev.lock().take_nmi();
        self.nmi_blocked = true;
        true
    }

    /// Whether an NMI is pending and would be taken at this boundary (GIF aside), without taking
    /// it: the SVM NMI intercept exits on exactly the NMI `take_pending_nmi` would deliver.
    pub(crate) fn nmi_recognized(&mut self) -> bool {
        !self.nmi_blocked && self.nmi_arrived()
    }

    /// An NMI is pending at a boundary that takes one, whatever the NMI mask says (the SVM NMI
    /// intercept looks at the host's mask, not the guest's).
    pub(crate) fn nmi_arrived(&mut self) -> bool {
        // A threaded vCPU asks the device lock only when the device model says something is
        // waiting for it (`vcpus::ATTENTION_NMI`).
        !(self.interrupt_shadow
            || (self.threads.is_some() && self.attention() & vcpus::ATTENTION_NMI == 0)
            || !self.devices_waiting().nmi)
    }

    /// Whether the devices have an NMI or an interrupt for this vCPU. `before_step` asks before
    /// every instruction; with one host thread the answer is kept until something takes the
    /// devices again, which spares the interpreter two trips into them per instruction. Both
    /// are read together: one lock for one of them would make a kept answer for the other stale.
    fn devices_waiting(&mut self) -> DevicesWaiting {
        if let (Some(now), Some((then, waiting))) =
            (self.dev.unlocked_acquisitions(), self.devices_waiting_as_of)
            && now == then
        {
            return waiting;
        }
        let waiting = {
            let mut devices = self.dev.lock();
            DevicesWaiting {
                nmi: devices.nmi_pending(),
                interrupt: devices.interrupt_pending(),
            }
        };
        self.devices_waiting_as_of = self.dev.unlocked_acquisitions().map(|now| (now, waiting));
        waiting
    }

    /// Runs the per-step housekeeping: device/stop polling, interrupt delivery, halt handling.
    /// Interrupts are only taken here, i.e. at instruction (or JIT block) boundaries.
    fn before_step(&mut self) -> BeforeStep {
        self.assert_no_vmexit_was_lost();
        if self.threads.is_some() {
            if let Some(reason) = self.thread_attention() {
                return BeforeStep::Exit(reason);
            }
            // An INIT held while GIF is clear keeps the bit set: looking at it again before `stgi`
            // would only take the device lock on every step for nothing.
            if self.attention() & vcpus::ATTENTION_START != 0
                && (self.svm.gif || self.wait_for_sipi)
                && let Some(reason) = self.apply_start_signals()
            {
                return BeforeStep::Exit(reason);
            }
        }
        if self.icount >= self.next_event {
            self.pmu_deadline_reached();
            // `pause` pulled the deadline forward only to get here: no device work is due.
            if self.pause_resume_event != 0 {
                self.next_event = core::mem::take(&mut self.pause_resume_event);
                return BeforeStep::Yield;
            }
            let serviced = self.service_events();
            // `service_events` pushed `next_event` a whole interval out; an earlier counter
            // overflow must still stop the JIT's chained blocks in time.
            self.next_event = self.next_event.min(self.pmu.deadline);
            if let Some(reason) = serviced {
                return BeforeStep::Exit(reason);
            }
            if self.multi && self.threads.is_none() {
                return BeforeStep::Yield;
            }
        }
        // Before anything is delivered: a step must not land in an interrupt handler, and a
        // held vCPU must not take one.
        if self.debugger.is_some()
            && let Some(step) = self.debugger_check()
        {
            return step;
        }
        // has_pending() is a cheap pre-check; pending_interrupt() does the acknowledge.
        // A guest may intercept physical interrupts (and takes its virtual ones) before the host does.
        if let Some(reason) = self.svm_before_step() {
            return BeforeStep::Exit(reason);
        }
        if self.svm.gif && !self.gdb_holds_interrupts() && self.take_pending_nmi() {
            self.halted = false;
            if let Some(reason) = self.deliver_event(NMI_VECTOR, None, false) {
                return BeforeStep::Exit(reason);
            }
        }
        if self.physical_interrupts_enabled()
            && self.svm.gif
            && !self.interrupt_shadow
            && !self.gdb_holds_interrupts()
            && (self.threads.is_none() || self.attention() & vcpus::ATTENTION_IRQ != 0)
            && self.devices_waiting().interrupt
            && let Some(vector) = self.pending_interrupt()
        {
            self.halted = false;
            if let Some(reason) = self.deliver_hardware_interrupt(vector) {
                return BeforeStep::Exit(reason);
            }
        }
        if self.halted {
            if self.threads.is_some() {
                return match self.wait_for_wake() {
                    Some(reason) => BeforeStep::Exit(reason),
                    None => BeforeStep::Idled,
                };
            }
            if self.multi {
                return BeforeStep::Halted;
            }
            let may_wake = self.physical_interrupts_enabled() || self.dev.lock().nmi_pending();
            return match self.idle(may_wake) {
                Some(reason) => BeforeStep::Exit(reason),
                None => BeforeStep::Idled,
            };
        }
        BeforeStep::Execute
    }

    /// Delivers the exception an instruction raised; `Some` means the run loop must exit.
    fn after_step(&mut self, result: ExecResult<()>) -> Option<ExitReason> {
        match result {
            Ok(()) => None,
            Err(Exception::Fault {
                vector,
                error_code,
                software,
            }) => {
                // `icount` charged the faulting instruction, but it did not retire; `int n` did.
                if !software {
                    self.pmu.unretired += 1;
                }
                if self.svm_exception_exit(vector, error_code, software) {
                    return None;
                }
                self.deliver_event(vector, error_code, software)
            }
            Err(Exception::Exit(reason)) => Some(reason),
            Err(Exception::Vmexit {
                code,
                info1,
                info2,
                next_rip,
            }) => {
                self.vmexit(code, info1, info2, next_rip);
                None
            }
            Err(Exception::AtomicRetry) => Some(ExitReason::Internal(
                "a locked instruction escaped its retry loop".into(),
            )),
        }
    }

    /// Single vCPU: runs until the machine exits.
    pub fn run(&mut self) -> ExitReason {
        loop {
            match self.run_slice() {
                Slice::Exit(reason) => return reason,
                Slice::Debug(event) => {
                    let link = self.debugger.clone().expect("a debugger stop");
                    if let Some(reason) = link.serve(&mut gdb::OneVcpu(self), event) {
                        return reason;
                    }
                }
                Slice::Yield | Slice::Halted => {
                    return ExitReason::Internal("a lone vCPU asked for a scheduler".into());
                }
            }
        }
    }

    /// Runs until the machine exits or, with several vCPUs, until this one should give way.
    pub fn run_slice(&mut self) -> Slice {
        loop {
            match self.before_step() {
                BeforeStep::Exit(reason) => return Slice::Exit(reason),
                BeforeStep::Idled => continue,
                BeforeStep::Yield => return Slice::Yield,
                BeforeStep::Halted => return Slice::Halted,
                BeforeStep::Debug(event) => return Slice::Debug(event),
                BeforeStep::Execute => {}
            }
            let shadowed = core::mem::take(&mut self.interrupt_shadow);
            self.icount += 1;
            let result = if shadowed {
                self.dispatch_shadowed_step()
            } else {
                self.dispatch_step()
            };
            if let Some(reason) = self.after_step(result) {
                return Slice::Exit(reason);
            }
        }
    }

    /// Lockstep check of the JIT against the interpreter oracle (`--verify`): `self` runs a
    /// JIT block, then `shadow` (interpreter, own copy of RAM) executes the same number of
    /// instructions, and any difference in registers or exception stops the run.
    pub fn run_verify(&mut self, shadow: &mut Cpu) -> ExitReason {
        // Bytes of the diverging code printed from each side, and differing page offsets listed.
        const DIVERGENCE_CODE_BYTES: usize = 24;
        const MAX_DIFFERING_OFFSETS: usize = 8;

        loop {
            let (main_gate, shadow_gate) = (self.before_step(), shadow.before_step());
            match (main_gate, shadow_gate) {
                (BeforeStep::Exit(reason), _) => return reason,
                // `EmulatedMachine::new` refuses a debugger together with verification.
                (BeforeStep::Debug(_), _) | (_, BeforeStep::Debug(_)) => {
                    return ExitReason::Internal("verify: a debugger stop".into());
                }
                (BeforeStep::Idled, BeforeStep::Idled) => continue,
                (BeforeStep::Execute, BeforeStep::Execute) => {}
                _ => return ExitReason::Internal("verify: pre-step divergence".into()),
            }
            let shadowed = core::mem::take(&mut self.interrupt_shadow);
            shadow.interrupt_shadow = false;
            let main_before = (self.gpr, self.eflags_full(), self.rip);
            let shadow_before = (shadow.rip, shadow.icount, self.icount);
            let start = self.rip;
            self.icount += 1;
            shadow.icount += 1;
            let main_result = if self.uses_jit() && !shadowed {
                self.step_block()
            } else {
                self.last_block_insns = 1;
                if shadowed {
                    self.dispatch_shadowed_step()
                } else {
                    self.dispatch_step()
                }
            };
            let retired = self.last_block_insns;
            // A faulting block reports the instructions retired before the fault, so the
            // interpreter needs one more step to reach the same fault.
            let attempts = if main_result.is_err() {
                retired + 1
            } else {
                retired
            };
            let mut shadow_result = Ok(());
            for attempt in 0..attempts {
                if attempt > 0 {
                    shadow.icount += 1;
                    // The run loop's part between two steps: the instruction after `sti` ends its
                    // shadow, also in the middle of a block.
                    shadow.interrupt_shadow = false;
                }
                // the oracle never has a JIT: `dispatch_step` interprets, `step_debug` included
                shadow_result = shadow.dispatch_step();
                if shadow_result.is_err() {
                    break;
                }
            }
            let same_outcome = outcomes_agree(&main_result, &shadow_result);
            let mismatch = self.diff(shadow);
            if !same_outcome || mismatch.is_some() {
                let page_base = self
                    .translate(start, mem::AccessKind::Exec, true)
                    .unwrap_or(0) as usize
                    & !(PAGE_OFFSET_MASK as usize);
                // The faulting code may sit in the last RAM page or outside RAM (MMIO, where
                // `translate` fell back to 0), so every slice here is bounds-checked: a panic in
                // the diagnostics would hide the divergence being reported.
                let (main_ram, shadow_ram) = (&self.ram, &shadow.ram);
                let differing_offsets: Vec<usize> = match (
                    main_ram.slice(page_base as u64, PAGE_SIZE as usize),
                    shadow_ram.slice(page_base as u64, PAGE_SIZE as usize),
                ) {
                    (Some(main_page), Some(shadow_page)) => (0..main_page.len())
                        .filter(|&offset| main_page[offset] != shadow_page[offset])
                        .take(MAX_DIFFERING_OFFSETS)
                        .collect(),
                    _ => Vec::new(),
                };
                let code_offset = page_base + (start & PAGE_OFFSET_MASK) as usize;
                let code_bytes = |ram: &GuestRam| {
                    ram.slice(code_offset as u64, DIVERGENCE_CODE_BYTES)
                        .map(<[u8]>::to_vec)
                        .unwrap_or_default()
                };
                let main_bytes = code_bytes(&self.ram);
                let shadow_bytes = code_bytes(&shadow.ram);
                let page_diffs = format!(
                    "page diffs at {differing_offsets:x?}; main bytes {main_bytes:02x?}; shadow bytes {shadow_bytes:02x?}"
                );
                if let Some(l) = &self.log {
                    l(&page_diffs);
                }
                let msg = format!(
                    "verify: divergence after block at {start:#x} ({retired} insns, attempts {attempts}, shadow start {shadow_before:x?}): exc main={:?} shadow={:?} diff={:?} icount main {:#x} shadow {:#x} now_ns main {} shadow {}\n{page_diffs}\n--- before {main_before:x?}\n--- main\n{}--- shadow\n{}",
                    main_result.as_ref().err(),
                    shadow_result.as_ref().err(),
                    mismatch,
                    self.icount,
                    shadow.icount,
                    self.now_ns(),
                    shadow.now_ns(),
                    self.dump_regs(),
                    shadow.dump_regs()
                );
                return ExitReason::Internal(msg);
            }
            if let Some(reason) = self.after_step(main_result) {
                return reason;
            }
            if let Some(reason) = shadow.after_step(shadow_result) {
                return reason;
            }
        }
    }

    /// Describes how architectural state differs from `other`, or `None` if it matches.
    fn diff(&mut self, other: &mut Cpu) -> Option<String> {
        let mut differences = Vec::new();
        for index in 0..self.gpr.len() {
            if self.gpr[index] != other.gpr[index] {
                differences.push(format!(
                    "r{index}: {:#x} vs {:#x}",
                    self.gpr[index], other.gpr[index]
                ));
            }
        }
        if self.rip != other.rip {
            differences.push(format!("rip: {:#x} vs {:#x}", self.rip, other.rip));
        }
        let (our_eflags, their_eflags) = (self.eflags_full(), other.eflags_full());
        if our_eflags != their_eflags {
            differences.push(format!("eflags: {our_eflags:#x} vs {their_eflags:#x}"));
        }
        if self.cpl != other.cpl {
            differences.push("cpl".into());
        }
        for index in 0..self.seg.len() {
            if self.seg[index].sel != other.seg[index].sel
                || self.seg[index].base != other.seg[index].base
            {
                differences.push(format!("seg{index}"));
            }
        }
        for (name, ours, theirs) in [
            ("cr0", self.cr0, other.cr0),
            ("cr2", self.cr2, other.cr2),
            ("cr3", self.cr3, other.cr3),
            ("cr4", self.cr4, other.cr4),
            ("efer", self.efer, other.efer),
            ("pkru", self.pkru as u64, other.pkru as u64),
            ("icount", self.icount, other.icount),
        ] {
            if ours != theirs {
                differences.push(format!("{name}: {ours:#x} vs {theirs:#x}"));
            }
        }
        if self.zmm_hi != other.zmm_hi
            || self.zmm_extra != other.zmm_extra
            || self.opmask != other.opmask
        {
            differences.push("zmm/opmask".into());
        }
        // A breakpoint taken on one side only shows up here first: DR6 collects its status.
        for index in 0..self.dr.len() {
            if self.dr[index] != other.dr[index] {
                differences.push(format!(
                    "dr{index}: {:#x} vs {:#x}",
                    self.dr[index], other.dr[index]
                ));
            }
        }
        if self.debug.debugctl != other.debug.debugctl {
            differences.push("debugctl".into());
        }
        for index in 0..self.debug.address_masks.len() {
            if self.debug.address_masks[index] != other.debug.address_masks[index] {
                differences.push(format!("dr{index} mask"));
            }
        }
        if self.ymm_hi != other.ymm_hi {
            differences.push("ymm_hi".into());
        }
        if self.xmm != other.xmm {
            differences.push("xmm".into());
        }
        if differences.is_empty() {
            None
        } else {
            Some(differences.join(", "))
        }
    }

    /// Lets the host clock run for up to `wait_ns` (realtime idle), or until host input when no
    /// timer is set. A wait may end early, since `idle` is called again until the deadline has
    /// passed.
    fn wait_on_host(&mut self, wait_ns: Option<u64>) {
        #[cfg(not(freestanding))]
        {
            // Parking, not sleeping: a stop, console input or a frame from the host network
            // unparks this thread (`Vcpu::run_once`), so a halted guest gets it now rather than
            // at the end of the wait.
            let polled = self.poll.is_some() || self.debugger.is_some();
            let until_timer = wait_ns.map(std::time::Duration::from_nanos);
            std::thread::park_timeout(vcpus::device_sleep(until_timer, polled));
        }
        #[cfg(freestanding)]
        {
            let _ = wait_ns;
            // No threads to sleep: the host's idle hook blocks for a moment.
            if let Some(poll) = &self.poll {
                poll(true);
            }
        }
    }

    /// Handles a halted machine: skips (or sleeps) to the next device deadline so timers can
    /// raise the interrupt that wakes a vCPU. Returns `Some` for stop, reset and power-off.
    /// `may_wake` is whether any vCPU could still be woken by an interrupt (interrupts enabled)
    /// or an NMI.
    fn idle(&mut self, may_wake: bool) -> Option<ExitReason> {
        if self.stop.load(Ordering::Relaxed) {
            return Some(ExitReason::Stopped);
        }
        // A reset written just before the `hlt` (`out 0x64, 0xfe; hlt`, with IF=0 as in every
        // kernel's reboot path) must win over the shutdown check below.
        if self.dev.lock().reset_requested {
            return Some(ExitReason::Reset);
        }
        if self.dev.lock().shutdown_requested() {
            return Some(ExitReason::Shutdown);
        }
        // `hlt` with IF=0 can only be woken by NMI, SMI, INIT or RESET (SDM vol. 3 sec. 6.8,
        // HLT), and nothing here raises the first three: the guest is dead, which is how Linux's
        // poweroff and halt end without ACPI (`stop_this_cpu`: `cli; hlt` in a loop). Only IF is
        // tested, not `interrupt_shadow` or a queued event: `sti; hlt` has IF=1 by the time
        // `hlt` runs, and a PIC line pending behind IF=0 never wakes the CPU either.
        if !may_wake {
            return Some(ExitReason::Shutdown);
        }
        let now = self.now_ns();
        let next_deadline = self.dev.lock().next_deadline(now);
        match next_deadline {
            Some(deadline) => {
                if deadline > now {
                    if self.wall_clock.is_some() {
                        self.wait_on_host(Some(deadline - now));
                    } else {
                        self.idle_skipped_ns += deadline - now;
                    }
                }
                self.tick_devices(self.now_ns());
            }
            None => {
                // No timer will ever wake the guest; only host input (console, network) can.
                self.tick_devices(now);
                if self.dev.lock().interrupt_pending() || self.dev.lock().nmi_pending() {
                    return None;
                }
                self.wait_on_host(None);
            }
        }
        if self.dev.lock().reset_requested {
            return Some(ExitReason::Reset);
        }
        None
    }

    pub(crate) fn step(&mut self) -> ExecResult<()> {
        let insn = self.fetch_decode()?;
        self.trace_step();
        self.exec_interpreted(&insn)
    }

    /// Runs one decoded instruction outside a JIT block (`step`, `step_debug`): through
    /// `exec_observed` while a performance counter or the branch record must see every
    /// instruction (`pmu.rs`).
    pub(crate) fn exec_interpreted(&mut self, insn: &decode::Insn) -> ExecResult<()> {
        if self.pmu.precise {
            return self
                .exec_observed(insn)
                .map_err(|exception| self.operand_fault(insn, exception));
        }
        self.exec(insn)
            .map_err(|exception| self.operand_fault(insn, exception))
    }

    /// Records the instruction about to run in `trace`, when tracing.
    pub(crate) fn trace_step(&mut self) {
        if let Some(trace) = &mut self.trace {
            if trace.len() >= TRACE_CAPACITY {
                trace.pop_front();
            }
            trace.push_back(self.rip);
        }
    }

    pub fn dump_regs(&self) -> String {
        let mut s = format!(
            "rip={:016x} cpl={} eflags={:x}\n",
            self.rip,
            self.cpl,
            self.eflags_full()
        );
        for (i, g) in self.gpr.iter().enumerate() {
            s += &format!("r{i:<2}={g:016x} ");
            if i % GPRS_PER_DUMP_LINE == GPRS_PER_DUMP_LINE - 1 {
                s += "\n";
            }
        }
        s
    }

    /// State dump for `--debug` and fatal exits, with the kernel log `kernel_log_matches` finds.
    pub fn dump(&self) -> String {
        let mut s = format!(
            "flushes={} icount={} rip={:016x} cpl={} eflags={:x} cr0={:x} cr3={:x} cr4={:x} efer={:x}\n",
            self.flushes,
            self.icount,
            self.rip,
            self.cpl,
            self.eflags_full(),
            self.cr0,
            self.cr3,
            self.cr4,
            self.efer
        );
        for (i, g) in self.gpr.iter().enumerate() {
            s += &format!("r{i:<2}={g:016x} ");
            if i % GPRS_PER_DUMP_LINE == GPRS_PER_DUMP_LINE - 1 {
                s += "\n";
            }
        }
        s += &format!(
            "halted={} shadow={} dev: {}\n",
            self.halted,
            self.interrupt_shadow,
            self.dev.lock().state(self.now_ns())
        );
        s += &self.stack_dump();
        s += &self.kernel_log_matches();
        #[cfg(all(feature = "jit", target_arch = "wasm32"))]
        if let Some(jit) = &self.jit {
            s += &format!("jit: {:?}\n", jit.stats());
        }
        if let Some(histogram) = &self.helper_histogram {
            let mut counts: Vec<_> = histogram.iter().collect();
            counts.sort_by_key(|&(_, count)| core::cmp::Reverse(*count));
            let total: u64 = counts.iter().map(|&(_, count)| *count).sum();
            // icount includes the instructions run while the block cache was cold (those never
            // reach helper_exec), so this is the share of the JIT's fallbacks in everything run.
            let per_million = total.saturating_mul(1_000_000) / self.icount.max(1);
            s += &format!(
                "instructions through the interpreter: {total} ({per_million} per million retired)\n"
            );
            for (key, count) in counts.into_iter().take(HISTOGRAM_DUMP_ENTRIES) {
                s += &format!("  {count:>12}  {}\n", decode::histogram_label(*key));
            }
        }
        #[cfg(jit_stats)]
        {
            s += &crate::jit::transitions::report(&self.jit_transitions);
        }
        #[cfg(jit_profile)]
        if let Some(jit) = &self.jit {
            s += &jit.profile_report();
        }
        if let Some(histogram) = &self.svm_exit_histogram {
            let mut counts: Vec<_> = histogram.iter().collect();
            counts.sort_by_key(|&(_, count)| core::cmp::Reverse(*count));
            let total: u64 = counts.iter().map(|&(_, count)| *count).sum();
            s += &format!("svm exits: {total}\n");
            for (key, count) in counts.into_iter().take(HISTOGRAM_DUMP_ENTRIES) {
                s += &format!("  {count:>12}  {}\n", svm::exit_histogram_label(*key));
            }
        }
        if let Some(trace) = &self.trace {
            s += "last rips:";
            for rip in trace.iter().rev().take(TRACE_DUMP_ENTRIES) {
                s += &format!(" {rip:x}");
            }
            s += "\n";
        }
        s
    }

    /// The top of the stack as words of the current mode's width, read through the page tables
    /// without side effects: where a guest that stopped (a Windows bugcheck halts with
    /// interrupts off) left its call frames and arguments.
    fn stack_dump(&self) -> String {
        const STACK_DUMP_WORDS: u64 = 32;
        const WORDS_PER_LINE: u64 = 8;
        let width: u64 = if self.is_long64() { 8 } else { 4 };
        let paging = self.debug_paging();
        let top = self.seg[SEG_SS].base.wrapping_add(self.stack_pointer());
        let mut s = format!("stack at {top:x}:");
        for index in 0..STACK_DUMP_WORDS {
            if index % WORDS_PER_LINE == 0 {
                s += "\n ";
            }
            let linear = top.wrapping_add(index * width);
            let word = self.debug_translate(&paging, linear).and_then(|physical| {
                let bytes = self.ram.slice(physical, width as usize)?;
                let mut wide = [0u8; 8];
                wide[..bytes.len()].copy_from_slice(bytes);
                Some(u64::from_le_bytes(wide))
            });
            match word {
                Some(word) if width == 4 => s += &format!(" {word:08x}"),
                Some(word) => s += &format!(" {word:016x}"),
                None => s += " ????????",
            }
        }
        s + "\n"
    }

    /// Scans guest RAM for the kernel's `Linux version` banner: the printk ring buffer starts
    /// with it, so the text that follows is the kernel log even though the guest never got to
    /// flush it to the serial port. The banner is also in the kernel image and in whatever copied
    /// it (syslog, `dmesg` output in the page cache), and with KASLR the kernel can sit above any
    /// number of those copies. So the scan runs until it finds the log, which it recognises by
    /// the record after the banner: on x86 that is always `Command line:` (`setup_arch`), and
    /// reports it first, then the other matches below it in address order.
    fn kernel_log_matches(&self) -> String {
        self.kernel_log_matches_in_views(crate::ram::MAX_VIEW_BYTES)
    }

    /// `kernel_log_matches`, looking at RAM through views of at most `max_view` bytes: guest RAM
    /// can be longer than one slice may be (`isize::MAX`, 2 GiB on wasm32), and a 3 GiB guest's
    /// low RAM alone is. Tests pass a small `max_view` to cross view boundaries.
    fn kernel_log_matches_in_views(&self, max_view: usize) -> String {
        let view = |range: core::ops::Range<usize>| -> &[u8] {
            assert!(
                range.len() <= max_view,
                "guest RAM view {range:?} is longer than {max_view}"
            );
            &self.ram[range]
        };
        // Matches reported, the log included.
        const MAX_BANNER_MATCHES: usize = 6;
        // Log text extracted after each match.
        const LOG_SCAN_BYTES: usize = 6000;
        // Ring-buffer records have binary headers between the text; shorter printable runs
        // are noise from those.
        const MIN_PRINTABLE_RUN: usize = 6;
        const BANNER: &[u8] = b"Linux version";
        const RECORD_AFTER_BANNER: &str = "Command line:";

        let mut log = None;
        let mut others = Vec::new();
        // Each RAM range on its own: the PCI hole inside the buffer is not memory, and walking
        // a terabyte of high RAM would take minutes.
        let ram_bytes = self.ram.len() as u64;
        let ranges = [
            (0, crate::ram::low_ram_end(ram_bytes) as usize),
            (
                crate::ram::PCI_HOLE_END as usize,
                crate::ram::high_ram_end(ram_bytes) as usize,
            ),
        ];
        'scan: for (range_start, range_end) in ranges {
            let mut search_from = range_start;
            while search_from + BANNER.len() < range_end {
                let view_end = range_end.min(search_from.saturating_add(max_view));
                let Some(relative) = view(search_from..view_end)
                    .windows(BANNER.len())
                    .position(|window| window == BANNER)
                else {
                    if view_end == range_end {
                        break;
                    }
                    // The next view starts early enough to catch a banner this one cut.
                    search_from = view_end - (BANNER.len() - 1);
                    continue;
                };
                let start = search_from + relative;
                search_from = start + BANNER.len();
                let end = (start + LOG_SCAN_BYTES).min(range_end);
                let mut text = String::new();
                let mut printable_run = String::new();
                for &byte in view(start..end) {
                    if (b' '..0x7f).contains(&byte) {
                        printable_run.push(byte as char);
                    } else {
                        if printable_run.len() >= MIN_PRINTABLE_RUN {
                            text += &printable_run;
                            text.push('\n');
                        }
                        printable_run.clear();
                    }
                }
                let is_log = text
                    .lines()
                    .nth(1)
                    .is_some_and(|line| line.starts_with(RECORD_AFTER_BANNER));
                if is_log {
                    log = Some((start, text));
                    break 'scan;
                }
                if others.len() < MAX_BANNER_MATCHES {
                    others.push((start, text));
                }
            }
        }
        let mut s = String::new();
        for (start, text) in log.into_iter().chain(others).take(MAX_BANNER_MATCHES) {
            s += &format!("--- ram match at {start:#x}\n{text}\n");
        }
        s
    }
}

#[cfg(test)]
mod cpu_tests {
    use std::sync::atomic::AtomicUsize;

    use super::exception::{VECTOR_GENERAL_PROTECTION, VECTOR_INVALID_OPCODE};
    use super::flags::*;
    use super::test_support::*;
    use super::*;
    use crate::testkit::{CODE_BASE, HLT, Harness, RBX, SCRATCH, STACK_TOP};

    const OLD_RIP: u64 = 0x0000_7000_1234_5678;
    /// A handler that asks the keyboard controller for a reset and halts.
    // mov al, 0xfe; out 0x64, al; hlt
    const RESET_HANDLER: [u8; 5] = [0xb0, 0xfe, 0xe6, 0x64, 0xf4];
    const HANDLER_ADDRESS: u64 = 0x30_0000;
    const KERNEL_STACK: u64 = 0x70_0000;
    // l: jmp l
    const SPIN: [u8; 2] = [0xeb, 0xfe];
    // mov rax, 5; add rax, 7; mov al, 0xfe; out 0x64, al; l: jmp l
    const COMPUTE_THEN_RESET: [u8; 17] = [
        0x48, 0xc7, 0xc0, 0x05, 0x00, 0x00, 0x00, 0x48, 0x83, 0xc0, 0x07, 0xb0, 0xfe, 0xe6, 0x64,
        0xeb, 0xfe,
    ];
    const PIC_MASTER_COMMAND: u16 = 0x20;
    const PIC_MASTER_DATA: u16 = 0x21;
    const PIC_SLAVE_COMMAND: u16 = 0xa0;
    const PIC_SLAVE_DATA: u16 = 0xa1;
    const PIT_CHANNEL0_PORT: u16 = 0x40;
    const PIT_COMMAND_PORT: u16 = 0x43;
    const KEYBOARD_CONTROLLER_COMMAND_PORT: u16 = 0x64;
    const KEYBOARD_CONTROLLER_RESET: u32 = 0xfe;
    /// Channel 0, low then high byte access, mode 2 (rate generator).
    const PIT_CHANNEL0_RATE_GENERATOR: u32 = 0x34;
    const IRQ_VECTOR_BASE: u8 = 0x20;
    const ICW1_INIT_WITH_ICW4: u32 = 0x11;
    const ICW4_8086: u32 = 1;
    const ICW3_SLAVE_ON_IRQ2: u32 = 0x04;
    const ICW3_SLAVE_ID_2: u32 = 0x02;

    fn harness() -> Harness {
        Harness::new(&[HLT])
    }

    fn with_idt() -> Harness {
        let mut h = harness();
        install_idt(&mut h);
        h.cpu.eflags = RESERVED_ONE | IF;
        h.cpu.rip = OLD_RIP;
        h
    }

    /// Standard PC wiring: master at `IRQ_VECTOR_BASE`, slave right after, all lines unmasked.
    fn init_pics(cpu: &mut Cpu) {
        let devices = &mut cpu.dev;
        devices.io_out(PIC_MASTER_COMMAND, 1, ICW1_INIT_WITH_ICW4, 0);
        devices.io_out(PIC_MASTER_DATA, 1, IRQ_VECTOR_BASE as u32, 0);
        devices.io_out(PIC_MASTER_DATA, 1, ICW3_SLAVE_ON_IRQ2, 0);
        devices.io_out(PIC_MASTER_DATA, 1, ICW4_8086, 0);
        devices.io_out(PIC_SLAVE_COMMAND, 1, ICW1_INIT_WITH_ICW4, 0);
        devices.io_out(PIC_SLAVE_DATA, 1, IRQ_VECTOR_BASE as u32 + 8, 0);
        devices.io_out(PIC_SLAVE_DATA, 1, ICW3_SLAVE_ID_2, 0);
        devices.io_out(PIC_SLAVE_DATA, 1, ICW4_8086, 0);
    }

    fn program_pit_channel0(cpu: &mut Cpu, count: u16) {
        cpu.dev
            .io_out(PIT_COMMAND_PORT, 1, PIT_CHANNEL0_RATE_GENERATOR, 0);
        cpu.dev
            .io_out(PIT_CHANNEL0_PORT, 1, (count & 0xff) as u32, 0);
        cpu.dev.io_out(PIT_CHANNEL0_PORT, 1, (count >> 8) as u32, 0);
    }

    fn install_reset_handler(h: &mut Harness, vector: u8) {
        h.write(HANDLER_ADDRESS, &RESET_HANDLER);
        set_gate(h, vector, Gate::interrupt(HANDLER_ADDRESS));
    }

    mod reset_state {
        use super::*;

        #[test]
        fn control_registers_describe_long_mode_with_paging_on() {
            let h = harness();
            assert_eq!(h.cpu.cr0, 0x8000_0033);
            assert_eq!(h.cpu.cr4, 0x20);
            assert_eq!(h.cpu.efer, 0x500);
            assert_eq!(h.cpu.cr2, 0);
            assert_eq!(h.cpu.dev.lapic().tpr(), 0);
            assert_eq!(h.cpu.cr3 & PTE_ADDRESS_BITS, 0x9000);
        }

        #[test]
        fn long_mode_is_enabled_without_no_execute_or_write_protect() {
            let h = harness();
            assert_eq!(h.cpu.efer & EFER_NXE, 0);
            assert_eq!(h.cpu.cr0 & CR0_WP, 0);
            assert_ne!(h.cpu.efer & EFER_LMA, 0);
            assert_ne!(h.cpu.efer & EFER_LME, 0);
            assert_ne!(h.cpu.cr4 & CR4_PAE, 0);
        }

        #[test]
        fn segments_are_flat_with_the_boot_selectors() {
            let h = harness();
            let cs = h.cpu.seg[SEG_CS];
            assert_eq!(cs.sel, KERNEL_CS);
            assert_eq!(cs.flags, 0x0020_9a00);
            assert!(cs.is_code() && cs.long() && cs.present());
            assert_eq!(cs.dpl(), 0);
            for index in [SEG_ES, SEG_SS, SEG_DS] {
                let seg = h.cpu.seg[index];
                assert_eq!(seg.sel, KERNEL_DS, "segment {index}");
                assert_eq!(seg.flags, 0x00cf_9200, "segment {index}");
                assert_eq!(seg.base, 0);
                assert_eq!(seg.limit, 0xffff_ffff);
                assert!(!seg.is_code());
            }
            for index in [SEG_FS, SEG_GS] {
                let seg = h.cpu.seg[index];
                assert_eq!((seg.sel, seg.base, seg.limit, seg.flags), (0, 0, 0, 0));
            }
        }

        #[test]
        fn descriptor_tables_point_at_the_boot_gdt_and_an_empty_idt() {
            let h = harness();
            assert_eq!(h.cpu.gdtr.base, GDT_BASE);
            assert_eq!(h.cpu.gdtr.limit, 31);
            assert_eq!((h.cpu.idtr.base, h.cpu.idtr.limit), (0, 0));
            assert_eq!((h.cpu.ldtr.sel, h.cpu.tr.sel), (0, 0));
        }

        #[test]
        fn registers_start_at_the_boot_protocol_values() {
            let h = harness();
            assert_eq!(h.cpu.rip, CODE_BASE);
            assert_eq!(h.cpu.gpr[GPR_RSI], 0x7000, "rsi points at boot_params");
            for (index, value) in h.cpu.gpr.iter().enumerate() {
                if index != GPR_RSI && index != GPR_RSP {
                    assert_eq!(*value, 0, "register {index}");
                }
            }
            assert_eq!(h.cpu.gpr[GPR_RSP], STACK_TOP);
            assert_eq!(h.cpu.eflags_full(), RESERVED_ONE);
            assert_eq!(h.cpu.lazy_op, LazyFlagsOp::Eflags);
            assert_eq!(h.cpu.cpl, 0);
        }

        #[test]
        fn msrs_debug_and_fpu_state_have_their_documented_power_on_values() {
            let h = harness();
            assert_eq!(h.cpu.pat, 0x0007_0406_0007_0406);
            assert_eq!(h.cpu.dr[6], 0xffff_0ff0);
            assert_eq!(h.cpu.dr[7], 0x400);
            assert_eq!(&h.cpu.dr[..6], &[0; 6]);
            assert_eq!(h.cpu.mxcsr, 0x1f80);
            assert_eq!(h.cpu.fcw, 0x37f);
            assert_eq!((h.cpu.fsw, h.cpu.ftw), (0, 0));
            assert_eq!(h.cpu.xmm, [0; 16]);
            assert_eq!(h.cpu.st, [[0; 10]; 8]);
            assert_eq!(
                (h.cpu.star, h.cpu.lstar, h.cpu.cstar, h.cpu.sfmask),
                (0, 0, 0, 0)
            );
            assert_eq!((h.cpu.kgsbase, h.cpu.tsc_aux), (0, 0));
            assert_eq!(h.cpu.sysenter, [0; 3]);
        }

        #[test]
        fn stored_only_msrs_are_seeded() {
            let h = harness();
            let expected: [(u32, u64); 16] = [
                (0x8b, 0x0b00_215a),
                (0xc001_1021, 0),
                (0xc001_1022, 0),
                (0xc001_102a, 0),
                (0xc001_102e, 0),
                (0xc001_0010, (1 << 18) | (1 << 20)),
                (0xc001_0015, 1 << 24),
                (0xc001_0016, 0),
                (0xc001_0017, 0),
                (0xc001_0018, 0),
                (0xc001_0019, 0),
                (0xc001_001a, h.cpu.ram.len() as u64),
                (0xc001_001d, 0),
                (0xc001_001f, 0),
                (0xc001_1020, 0),
                (0xc001_1029, 0),
            ];
            // the model MSRs that are only stored are tested with their module
            let model_stored = crate::cpu::model_msr::STORED_ONLY.len();
            assert_eq!(h.cpu.msr_misc.len(), expected.len() + model_stored);
            for (msr, value) in expected {
                assert_eq!(h.cpu.msr_misc.get(&msr), Some(&value), "msr {msr:#x}");
            }
        }

        #[test]
        fn caches_and_counters_start_empty() {
            let h = harness();
            assert_eq!(h.cpu.tlb.len(), TLB_LEN);
            assert!(h.cpu.tlb_views().all(|entry| entry.tag_r == TLB_TAG_INVALID
                && entry.tag_w == TLB_TAG_INVALID
                && entry.tag_x == TLB_TAG_INVALID));
            assert_eq!(h.cpu.decode_cache.len(), DECODE_CACHE_ENTRIES);
            assert!(h.cpu.decode_cache.iter().all(|entry| entry.generation == 0));
            assert_eq!(h.cpu.decode_cache_generation, 1);
            assert_eq!(h.cpu.page_has_code.len(), h.cpu.ram.len() >> PAGE_SHIFT);
            assert!(h.cpu.page_has_code.iter().all(|flag| flag == 0));
            assert!(h.cpu.pages_with_code.is_empty());
            assert_eq!(
                (h.cpu.icount, h.cpu.idle_skipped_ns, h.cpu.next_event),
                (0, 0, 0)
            );
            assert_eq!(h.cpu.flushes, 0);
        }

        #[test]
        fn execution_flags_and_hooks_start_clear() {
            let h = harness();
            assert!(!h.cpu.halted);
            assert!(!h.cpu.interrupt_shadow);
            assert!(!h.cpu.block_exit_requested);
            assert!(h.cpu.wall_clock.is_none());
            assert_eq!(h.cpu.prepaid_icount, 0);
            assert_eq!(h.cpu.last_block_insns, 0);
            assert!(h.cpu.pending.is_none());
            assert!(h.cpu.jit.is_none());
            assert!(h.cpu.trace.is_none());
            assert!(h.cpu.poll.is_none());
            assert!(h.cpu.log.is_none());
            assert!(h.cpu.logged.is_empty());
        }

        #[test]
        fn ram_base_and_the_supervisor_tlb_half_point_into_owned_buffers() {
            let h = harness();
            assert_eq!(h.cpu.ram_base, h.cpu.ram.as_ptr() as u64);
            assert_eq!(h.cpu.tlb_active_base, h.cpu.tlb_half_base(false));
            assert_eq!(h.cpu.ram.len(), crate::testkit::HARNESS_RAM_BYTES);
        }

        #[test]
        fn a_fresh_cpu_walks_the_boot_identity_map() {
            let mut h = harness();
            assert_eq!(
                h.cpu
                    .translate(0x12_3456, mem::AccessKind::Read, false)
                    .unwrap(),
                0x12_3456
            );
            assert_eq!(
                h.cpu
                    .translate(0x1fff_ffff, mem::AccessKind::Write, false)
                    .unwrap(),
                0x1fff_ffff
            );
        }
    }

    mod segments_and_sizes {
        use super::*;

        #[test]
        fn segment_accessors_read_the_descriptor_flag_bits() {
            let code = Seg {
                sel: 0x10,
                base: 0,
                limit: 0,
                flags: SEG_LONG
                    | SEG_PRESENT
                    | SEG_NON_SYSTEM
                    | SEG_TYPE_EXECUTABLE
                    | (2 << SEG_DPL_SHIFT),
            };
            assert!(code.is_code() && code.long() && code.present());
            assert_eq!(code.dpl(), 2);
            let data = Seg {
                flags: SEG_NON_SYSTEM | SEG_PRESENT | SEG_TYPE_READ_WRITE | (3 << SEG_DPL_SHIFT),
                ..code
            };
            assert!(!data.is_code() && !data.long());
            assert_eq!(data.dpl(), 3);
        }

        #[test]
        fn system_descriptor_with_the_executable_bit_pattern_is_not_code() {
            let system = Seg {
                flags: SEG_TYPE_EXECUTABLE | SEG_PRESENT,
                ..Seg::default()
            };
            assert!(!system.is_code());
        }

        #[test]
        fn default_segment_is_null_and_absent() {
            let seg = Seg::default();
            assert!(!seg.present() && !seg.is_code() && !seg.long());
            assert_eq!(seg.dpl(), 0);
        }

        #[test]
        fn tlb_entry_layout_is_what_the_jit_hardcodes() {
            assert_eq!(core::mem::size_of::<TlbEntry>(), 16);
            assert_eq!(core::mem::offset_of!(TlbEntry, tag), 0);
            assert_eq!(core::mem::offset_of!(TlbEntry, addend), 8);
            assert_eq!(TLB_EXEC_OFFSET, 0x10000);
            assert_eq!(TLB_DISPLACED_OFFSET, 0x20000);
        }

        #[test]
        fn an_empty_entry_misses_every_address_of_its_slot() {
            for slot in [0, 1, 0x7ff, TLB_ENTRIES_PER_MODE - 1, TLB_ENTRIES_PER_MODE] {
                let empty = TlbEntry::empty(slot);
                assert_eq!(empty.page(), None);
                let index = (slot % TLB_ENTRIES_PER_MODE) as u64;
                let below_the_tag = ((TLB_ENTRIES_PER_MODE as u64) << PAGE_SHIFT) - 1;
                // The ends of both canonical halves, with 4 and 5 paging levels, and the
                // non-canonical address just above the lower half.
                for high in [
                    0,
                    0x7fff_ffff_f000_0000,
                    0x0000_8000_0000_0000,
                    !0 << 47,
                    !0 << 56,
                ] {
                    let page = high & !below_the_tag | index << PAGE_SHIFT;
                    // The page an access that starts in this slot ends in, straddling or not.
                    for last_page in [page, page.wrapping_add(PAGE_SIZE)] {
                        assert!(!empty.reads(last_page), "{slot} {last_page:#x}");
                        assert!(!empty.writes(last_page), "{slot} {last_page:#x}");
                        assert!(!empty.writes(last_page | TLB_TAG_SHADOW_STACK));
                    }
                }
            }
        }

        #[test]
        fn page_constants_agree() {
            assert_eq!(PAGE_SIZE, 4096);
            assert_eq!(PAGE_OFFSET_MASK, 0xfff);
            assert_eq!(TLB_ENTRIES_PER_MODE, 4096);
            assert_eq!(USER_CPL, 3);
            assert_eq!(GPR_RSP, 4);
            assert_eq!(
                [SEG_ES, SEG_CS, SEG_SS, SEG_DS, SEG_FS, SEG_GS],
                [0, 1, 2, 3, 4, 5]
            );
        }
    }

    mod time_and_logging {
        use super::*;

        #[test]
        fn now_ns_counts_retired_instructions_plus_idle_time() {
            let mut h = harness();
            assert_eq!(h.cpu.now_ns(), 0);
            h.cpu.icount = 1000;
            assert_eq!(h.cpu.now_ns(), 1000 * NS_PER_INSN);
            h.cpu.idle_skipped_ns = 5_000;
            assert_eq!(h.cpu.now_ns(), 1000 * NS_PER_INSN + 5_000);
        }

        /// A host clock the test advances by hand.
        fn manual_clock() -> (Arc<core::sync::atomic::AtomicU64>, HostClockFn) {
            let now = Arc::new(core::sync::atomic::AtomicU64::new(0));
            let reader = now.clone();
            (now, Arc::new(move || reader.load(Ordering::Relaxed)))
        }

        #[test]
        fn with_a_host_clock_guest_time_is_wall_time_since_it_started_not_instructions() {
            const HOST_EPOCH_NS: u64 = 7_000_000_000;
            const ELAPSED_NS: u64 = 123_456;
            let mut h = harness();
            let (host_now, clock) = manual_clock();
            host_now.store(HOST_EPOCH_NS, Ordering::Relaxed);
            h.cpu.wall_clock = Some(WallClock::new(clock));
            assert_eq!(h.cpu.now_ns(), 0);
            // Instructions do not move the clock; only the host does, and the TSC follows.
            h.cpu.icount = 1_000_000;
            assert_eq!(h.cpu.now_ns(), 0);
            host_now.store(HOST_EPOCH_NS + ELAPSED_NS, Ordering::Relaxed);
            assert_eq!(h.cpu.now_ns(), ELAPSED_NS);
            assert_eq!(h.cpu.tsc(), ELAPSED_NS);
        }

        #[test]
        fn tsc_is_the_guest_clock_in_nanoseconds() {
            let mut h = harness();
            h.cpu.icount = 77;
            h.cpu.idle_skipped_ns = 23;
            assert_eq!(h.cpu.tsc(), h.cpu.now_ns());
            assert_eq!(h.cpu.tsc(), 77 * NS_PER_INSN + 23);
        }

        #[test]
        fn tsc_is_monotonic_across_instructions() {
            let mut h = Harness::new(&[0x90, 0x90, 0x90, HLT]);
            let mut previous = h.cpu.tsc();
            for _ in 0..3 {
                h.run(1);
                assert!(h.cpu.tsc() > previous);
                previous = h.cpu.tsc();
            }
        }

        #[test]
        fn log_once_runs_the_message_closure_once_per_key() {
            let mut h = harness();
            let log = capture_log(&mut h.cpu);
            let built = AtomicUsize::new(0);
            for _ in 0..3 {
                h.cpu.log_once(7, || {
                    built.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                    "seven".to_string()
                });
            }
            assert_eq!(built.load(core::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(*log.lock().unwrap(), ["seven"]);
        }

        #[test]
        fn log_once_keeps_distinct_keys_distinct() {
            let mut h = harness();
            let log = capture_log(&mut h.cpu);
            h.cpu.log_once(1, || "one".into());
            h.cpu.log_once(2, || "two".into());
            h.cpu.log_once(1, || "one again".into());
            assert_eq!(*log.lock().unwrap(), ["one", "two"]);
        }

        #[test]
        fn log_once_without_a_logger_is_silent_and_still_remembers_the_key() {
            let mut h = harness();
            h.cpu.log_once(9, || {
                panic!("the message must not be built without a logger")
            });
            // Installing a logger afterwards does not resurrect the key.
            let log = capture_log(&mut h.cpu);
            h.cpu.log_once(9, || "late".into());
            assert!(log.lock().unwrap().is_empty());
        }

        #[test]
        fn log_once_accepts_the_largest_key() {
            let mut h = harness();
            let log = capture_log(&mut h.cpu);
            h.cpu.log_once(u64::MAX, || "max".into());
            h.cpu.log_once(0, || "zero".into());
            assert_eq!(log.lock().unwrap().len(), 2);
        }
    }

    mod event_servicing {
        use super::*;
        use std::sync::atomic::AtomicU64;

        #[test]
        fn stop_flag_is_honoured_by_service_events() {
            let mut h = harness();
            h.cpu.stop.store(true, Ordering::Relaxed);
            assert!(matches!(h.cpu.service_events(), Some(ExitReason::Stopped)));
        }

        #[test]
        fn service_events_schedules_the_next_poll_one_interval_ahead() {
            let mut h = harness();
            h.cpu.icount = 12_345;
            assert!(h.cpu.service_events().is_none());
            assert_eq!(h.cpu.next_event, 12_345 + EVENT_INTERVAL);
        }

        /// A realtime CPU on a clock the test moves, with a poll hook counting device ticks.
        fn realtime_harness_counting_ticks() -> (Harness, Arc<AtomicU64>, Arc<AtomicUsize>) {
            const START_NS: u64 = 1_000_000;
            let mut h = harness();
            let now = Arc::new(AtomicU64::new(START_NS));
            let clock = now.clone();
            h.cpu.wall_clock = Some(WallClock::new(Arc::new(move || {
                clock.load(Ordering::SeqCst)
            })));
            let ticks = Arc::new(AtomicUsize::new(0));
            let counter = ticks.clone();
            h.cpu.poll = Some(Arc::new(move |_| {
                counter.fetch_add(1, Ordering::SeqCst);
            }));
            (h, now, ticks)
        }

        #[test]
        fn a_realtime_cpu_ticks_the_devices_at_most_once_per_tick_interval() {
            let (mut h, now, ticks) = realtime_harness_counting_ticks();
            for _ in 0..3 {
                assert!(h.cpu.service_events().is_none());
            }
            assert_eq!(ticks.load(Ordering::SeqCst), 1);
            now.fetch_add(MIN_DEVICE_TICK_NS, Ordering::SeqCst);
            assert!(h.cpu.service_events().is_none());
            assert_eq!(ticks.load(Ordering::SeqCst), 2);
        }

        #[test]
        fn a_skipped_tick_still_schedules_the_next_poll_and_honours_the_stop_flag() {
            let (mut h, _now, _ticks) = realtime_harness_counting_ticks();
            h.cpu.service_events();
            h.cpu.icount = 777;
            assert!(h.cpu.service_events().is_none());
            assert_eq!(h.cpu.next_event, 777 + EVENT_INTERVAL);
            h.cpu.stop.store(true, Ordering::Relaxed);
            assert!(matches!(h.cpu.service_events(), Some(ExitReason::Stopped)));
        }

        #[test]
        fn a_realtime_cpu_looks_at_the_clock_halfway_to_the_next_tick_at_its_recent_speed() {
            let (mut h, now, _ticks) = realtime_harness_counting_ticks();
            let mut interval_after = |instructions: u64, nanoseconds: u64| {
                h.cpu.icount += instructions;
                now.fetch_add(nanoseconds, Ordering::SeqCst);
                assert!(h.cpu.service_events().is_none());
                h.cpu.next_event - h.cpu.icount
            };
            assert_eq!(interval_after(0, 0), EVENT_INTERVAL);
            // Two instructions per nanosecond, with 16,000 ns to the tick.
            assert_eq!(interval_after(8_000, 4_000), 16_000);
            // Slow code, and a guest too fast for the limit.
            assert_eq!(interval_after(1_000, 10_000), EVENT_INTERVAL);
            assert_eq!(interval_after(900_000, 10_000), MAX_EVENT_INTERVAL);
        }

        #[test]
        fn vcpus_that_share_a_thread_keep_their_quantum_on_the_realtime_clock() {
            let (mut h, now, _ticks) = realtime_harness_counting_ticks();
            h.cpu.multi = true;
            assert!(h.cpu.service_events().is_none());
            h.cpu.icount += 8_000;
            now.fetch_add(4_000, Ordering::SeqCst);
            assert!(h.cpu.service_events().is_none());
            assert_eq!(h.cpu.next_event, h.cpu.icount + EVENT_INTERVAL);
        }

        #[test]
        fn a_requested_reset_surfaces_as_a_reset_exit() {
            let mut h = harness();
            h.cpu.dev.io_out(
                KEYBOARD_CONTROLLER_COMMAND_PORT,
                1,
                KEYBOARD_CONTROLLER_RESET,
                0,
            );
            assert!(matches!(h.cpu.service_events(), Some(ExitReason::Reset)));
        }

        #[test]
        fn other_keyboard_controller_commands_do_not_reset() {
            let mut h = harness();
            h.cpu
                .dev
                .io_out(KEYBOARD_CONTROLLER_COMMAND_PORT, 1, 0xaa, 0);
            assert!(h.cpu.service_events().is_none());
        }

        #[test]
        fn tick_devices_calls_the_host_poll_hook_as_not_idle() {
            let mut h = harness();
            let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let sink = calls.clone();
            h.cpu.poll = Some(std::sync::Arc::new(move |idle| {
                sink.lock().unwrap().push(idle)
            }));
            h.cpu.tick_devices(0);
            h.cpu.tick_devices(10);
            assert_eq!(*calls.lock().unwrap(), [false, false]);
        }

        #[test]
        fn tick_devices_raises_the_pit_interrupt_when_its_deadline_passes() {
            let mut h = harness();
            init_pics(&mut h.cpu);
            program_pit_channel0(&mut h.cpu, 1000);
            let deadline = h.cpu.dev.next_deadline(0).expect("armed timer");
            h.cpu.tick_devices(deadline - 1);
            assert!(!h.cpu.dev.pic.has_pending());
            h.cpu.tick_devices(deadline);
            assert!(h.cpu.dev.pic.has_pending());
        }

        #[test]
        fn pending_interrupt_requires_if_and_no_shadow() {
            let mut h = harness();
            init_pics(&mut h.cpu);
            h.cpu.dev.pic.raise(1);
            h.cpu.eflags = RESERVED_ONE;
            assert_eq!(h.cpu.pending_interrupt(), None);
            h.cpu.eflags = RESERVED_ONE | IF;
            h.cpu.interrupt_shadow = true;
            assert_eq!(h.cpu.pending_interrupt(), None);
            assert!(
                h.cpu.dev.pic.has_pending(),
                "refusing must not acknowledge the interrupt"
            );
            h.cpu.interrupt_shadow = false;
            assert_eq!(h.cpu.pending_interrupt(), Some(IRQ_VECTOR_BASE + 1));
            assert_eq!(h.cpu.pending_interrupt(), None, "now in service");
        }
    }

    mod before_step {
        use super::*;

        #[test]
        fn executes_when_nothing_is_pending() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
        }

        #[test]
        fn events_are_polled_only_once_the_instruction_count_reaches_next_event() {
            let mut h = with_idt();
            h.cpu.stop.store(true, Ordering::Relaxed);
            h.cpu.next_event = 100;
            h.cpu.icount = 99;
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            h.cpu.icount = 100;
            assert!(matches!(
                h.cpu.before_step(),
                BeforeStep::Exit(ExitReason::Stopped)
            ));
        }

        #[test]
        fn reset_request_exits_at_the_next_poll() {
            let mut h = with_idt();
            h.cpu.dev.io_out(
                KEYBOARD_CONTROLLER_COMMAND_PORT,
                1,
                KEYBOARD_CONTROLLER_RESET,
                0,
            );
            assert!(matches!(
                h.cpu.before_step(),
                BeforeStep::Exit(ExitReason::Reset)
            ));
        }

        #[test]
        fn unmasked_interrupt_with_if_set_is_delivered_through_the_idt() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            init_pics(&mut h.cpu);
            h.cpu.dev.pic.raise(1);
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            assert_eq!(h.cpu.rip, handler_for(IRQ_VECTOR_BASE + 1));
            assert_eq!(
                h.cpu.eflags_full() & IF,
                0,
                "interrupt gates mask further interrupts"
            );
            let frame = read_frame(&h, h.cpu.gpr[GPR_RSP], false);
            assert_eq!(frame.rip, OLD_RIP);
            assert_eq!(frame.rflags & IF, IF);
            assert!(h.cpu.dev.pic.state().contains("isr 02"));
        }

        #[test]
        fn slave_interrupt_uses_the_slave_vector_base() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            init_pics(&mut h.cpu);
            h.cpu.dev.pic.raise(9);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, handler_for(IRQ_VECTOR_BASE + 9));
        }

        #[test]
        fn interrupt_is_held_while_if_is_clear() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            init_pics(&mut h.cpu);
            h.cpu.eflags = RESERVED_ONE;
            h.cpu.dev.pic.raise(1);
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            assert_eq!(h.cpu.rip, OLD_RIP);
            assert!(h.cpu.dev.pic.has_pending());
        }

        #[test]
        fn interrupt_is_held_for_one_instruction_after_a_shadowing_instruction() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            init_pics(&mut h.cpu);
            h.cpu.interrupt_shadow = true;
            h.cpu.dev.pic.raise(1);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, OLD_RIP);
            h.cpu.interrupt_shadow = false;
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, handler_for(IRQ_VECTOR_BASE + 1));
        }

        #[test]
        fn masked_interrupt_is_not_delivered() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            init_pics(&mut h.cpu);
            h.cpu.dev.io_out(PIC_MASTER_DATA, 1, 1 << 1, 0);
            h.cpu.dev.pic.raise(1);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, OLD_RIP);
        }

        #[test]
        fn delivering_an_interrupt_wakes_a_halted_cpu() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            init_pics(&mut h.cpu);
            h.cpu.halted = true;
            h.cpu.dev.pic.raise(1);
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            assert!(!h.cpu.halted);
            assert_eq!(h.cpu.rip, handler_for(IRQ_VECTOR_BASE + 1));
        }

        #[test]
        fn halted_cpu_with_interrupts_disabled_is_shut_down_even_with_an_irq_pending() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            init_pics(&mut h.cpu);
            h.cpu.eflags = RESERVED_ONE;
            h.cpu.halted = true;
            h.cpu.dev.pic.raise(1);
            // Only NMI, SMI, INIT and RESET wake `cli; hlt`, and none of them exists here.
            assert!(matches!(
                h.cpu.before_step(),
                BeforeStep::Exit(ExitReason::Shutdown)
            ));
            assert!(h.cpu.halted);
            assert_eq!(h.cpu.rip, OLD_RIP);
        }

        #[test]
        fn halted_cpu_with_interrupts_enabled_and_an_irq_pending_idles_without_sleeping() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            init_pics(&mut h.cpu);
            // The interrupt shadow keeps the pending IRQ from being delivered this step, but IF is
            // set, so the halt is not terminal.
            h.cpu.interrupt_shadow = true;
            h.cpu.halted = true;
            h.cpu.dev.pic.raise(1);
            assert!(matches!(h.cpu.before_step(), BeforeStep::Idled));
            assert!(h.cpu.halted);
            assert_eq!(h.cpu.rip, OLD_RIP);
        }

        #[test]
        fn a_reset_request_beats_the_shutdown_of_a_halt_with_interrupts_disabled() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            h.cpu.eflags = RESERVED_ONE;
            h.cpu.halted = true;
            h.cpu.dev.io_out(
                KEYBOARD_CONTROLLER_COMMAND_PORT,
                1,
                KEYBOARD_CONTROLLER_RESET,
                0,
            );
            assert!(matches!(
                h.cpu.before_step(),
                BeforeStep::Exit(ExitReason::Reset)
            ));
        }

        #[test]
        fn a_stop_request_beats_the_shutdown_of_a_halt_with_interrupts_disabled() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            h.cpu.eflags = RESERVED_ONE;
            h.cpu.halted = true;
            h.cpu.stop.store(true, Ordering::Relaxed);
            assert!(matches!(
                h.cpu.before_step(),
                BeforeStep::Exit(ExitReason::Stopped)
            ));
        }

        #[test]
        fn halted_cpu_exits_on_stop_without_waiting() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            h.cpu.halted = true;
            h.cpu.stop.store(true, Ordering::Relaxed);
            assert!(matches!(
                h.cpu.before_step(),
                BeforeStep::Exit(ExitReason::Stopped)
            ));
        }

        #[test]
        fn halted_cpu_notices_a_reset_request_while_idle() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            h.cpu.halted = true;
            h.cpu.dev.io_out(
                KEYBOARD_CONTROLLER_COMMAND_PORT,
                1,
                KEYBOARD_CONTROLLER_RESET,
                0,
            );
            assert!(matches!(
                h.cpu.before_step(),
                BeforeStep::Exit(ExitReason::Reset)
            ));
        }

        #[test]
        fn halted_cpu_skips_virtual_time_to_the_next_timer_deadline() {
            let mut h = with_idt();
            h.cpu.next_event = u64::MAX;
            init_pics(&mut h.cpu);
            program_pit_channel0(&mut h.cpu, 1000);
            let deadline = h.cpu.dev.next_deadline(0).unwrap();
            h.cpu.halted = true;
            assert!(matches!(h.cpu.before_step(), BeforeStep::Idled));
            assert_eq!(h.cpu.idle_skipped_ns, deadline);
            assert_eq!(h.cpu.now_ns(), deadline);
            assert_eq!(h.cpu.icount, 0, "idling retires no instructions");
            assert!(
                h.cpu.dev.pic.has_pending(),
                "the timer fired during the skip"
            );
            // The next step takes the timer interrupt and wakes up.
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            assert!(!h.cpu.halted);
            assert_eq!(h.cpu.rip, handler_for(IRQ_VECTOR_BASE));
        }

        #[test]
        fn realtime_idle_sleeps_for_a_short_deadline_and_time_is_what_the_host_clock_says() {
            let mut h = with_idt();
            h.cpu.next_event = u64::MAX;
            // Before the clock, which the deadline counts from.
            let started = std::time::Instant::now();
            h.cpu.wall_clock = Some(WallClock::new(std_host_clock()));
            program_pit_channel0(&mut h.cpu, 100);
            let deadline = h.cpu.dev.next_deadline(0).unwrap();
            h.cpu.halted = true;
            assert!(matches!(h.cpu.before_step(), BeforeStep::Idled));
            assert!(started.elapsed() >= std::time::Duration::from_nanos(deadline));
            assert!(h.cpu.now_ns() >= deadline);
            assert_eq!(
                h.cpu.idle_skipped_ns, 0,
                "nothing is warped on a host clock"
            );
        }

        #[test]
        fn realtime_idle_sleeps_in_slices_shorter_than_a_far_off_deadline() {
            let mut h = with_idt();
            h.cpu.next_event = u64::MAX;
            h.cpu.wall_clock = Some(WallClock::new(std_host_clock()));
            // 65536 ticks of the 1.19 MHz clock is about 55 ms.
            program_pit_channel0(&mut h.cpu, 0);
            h.cpu.halted = true;
            let started = std::time::Instant::now();
            assert!(matches!(h.cpu.before_step(), BeforeStep::Idled));
            assert!(
                started.elapsed() < std::time::Duration::from_millis(50),
                "{:?}",
                started.elapsed()
            );
        }

        #[test]
        fn delivery_failure_while_taking_an_interrupt_ends_the_run() {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            init_pics(&mut h.cpu);
            h.cpu.idtr.limit = 0;
            h.cpu.dev.pic.raise(1);
            assert!(matches!(
                h.cpu.before_step(),
                BeforeStep::Exit(ExitReason::TripleFault)
            ));
        }
    }

    mod apic_delivery {
        use super::*;

        const APIC_BASE: u64 = 0xfee0_0000;
        const IOAPIC_BASE: u64 = 0xfec0_0000;
        const APIC_SVR: u64 = 0xf0;
        const APIC_EOI: u64 = 0xb0;
        const APIC_ICR_LOW: u64 = 0x300;
        const APIC_LVT_TIMER: u64 = 0x320;
        const APIC_LVT_LINT0: u64 = 0x350;
        const APIC_TIMER_INITIAL: u64 = 0x380;
        const APIC_TIMER_DIVIDE: u64 = 0x3e0;
        const SVR_ENABLE_ALL: u32 = 0x1ff;
        const DIVIDE_BY_ONE: u32 = 0b1011;
        const LVT_MASKED: u32 = 1 << 16;
        const LVT_EXTINT: u32 = 7 << 8;
        const ICR_SHORTHAND_SELF: u32 = 1 << 18;
        const ICR_DELIVERY_NMI: u32 = 4 << 8;
        const IOAPIC_SELECT: u64 = 0x00;
        const IOAPIC_WINDOW: u64 = 0x10;
        const IOAPIC_LEVEL: u32 = 1 << 15;
        const NMI_VECTOR: u8 = 2;
        const BUS_CLOCK_PERIOD_NS: u64 = 10;

        fn apic_write(h: &mut Harness, offset: u64, value: u32) {
            h.cpu.phys_write(APIC_BASE + offset, 4, value as u64);
        }

        fn enabled_apic() -> Harness {
            let mut h = with_idt();
            h.cpu.next_event = 1_000;
            apic_write(&mut h, APIC_SVR, SVR_ENABLE_ALL);
            h
        }

        fn program_ioapic_pin(h: &mut Harness, pin: u32, low: u32) {
            let register = 0x10 + 2 * pin;
            h.cpu
                .phys_write(IOAPIC_BASE + IOAPIC_SELECT, 4, register as u64 + 1);
            h.cpu.phys_write(IOAPIC_BASE + IOAPIC_WINDOW, 4, 0);
            h.cpu
                .phys_write(IOAPIC_BASE + IOAPIC_SELECT, 4, register as u64);
            h.cpu.phys_write(IOAPIC_BASE + IOAPIC_WINDOW, 4, low as u64);
        }

        #[test]
        fn timer_interrupt_is_delivered_with_the_lvt_vector() {
            let mut h = enabled_apic();
            apic_write(&mut h, APIC_LVT_TIMER, 0x40);
            apic_write(&mut h, APIC_TIMER_DIVIDE, DIVIDE_BY_ONE);
            apic_write(&mut h, APIC_TIMER_INITIAL, 1000);
            let deadline = h.cpu.dev.next_deadline(0).expect("armed timer");
            assert_eq!(deadline, 1000 * BUS_CLOCK_PERIOD_NS);
            h.cpu.tick_devices(deadline);
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            assert_eq!(h.cpu.rip, handler_for(0x40));
        }

        /// No device access moves `next_event`: a timer armed from the middle of a block that
        /// links to itself fires at the event tick the block was already running towards.
        #[test]
        fn a_timer_armed_inside_a_self_looping_block_interrupts_it_on_time() {
            // l: mov rdi, rsi; cmp rcx, r8; cmove rdi, rbx; mov [rdi], eax; inc rcx; jmp l
            const ARM_ONCE_AND_SPIN: [u8; 17] = [
                0x48, 0x89, 0xf7, 0x4c, 0x39, 0xc1, 0x48, 0x0f, 0x44, 0xfb, 0x89, 0x07, 0x48, 0xff,
                0xc1, 0xeb, 0xef,
            ];
            const LOOP_INSNS: u64 = 6;
            const ARMING_ROUND: u64 = 1_000;
            const TIMER_VECTOR: u8 = 0x40;
            const TIMER_TICKS: u64 = 100;
            for jit in [false, true] {
                let mut h = Harness::new(&ARM_ONCE_AND_SPIN);
                if jit && !h.enable_jit() {
                    return;
                }
                install_idt(&mut h);
                install_reset_handler(&mut h, TIMER_VECTOR);
                apic_write(&mut h, APIC_SVR, SVR_ENABLE_ALL);
                apic_write(&mut h, APIC_LVT_TIMER, TIMER_VECTOR as u32);
                apic_write(&mut h, APIC_TIMER_DIVIDE, DIVIDE_BY_ONE);
                h.cpu.gpr[crate::testkit::RAX] = TIMER_TICKS;
                h.cpu.gpr[crate::testkit::RCX] = 0;
                h.cpu.gpr[crate::testkit::R8] = ARMING_ROUND;
                h.cpu.gpr[RBX] = APIC_BASE + APIC_TIMER_INITIAL;
                h.cpu.gpr[crate::testkit::RSI] = SCRATCH;
                h.cpu.eflags = RESERVED_ONE | IF;
                assert!(matches!(h.cpu.run(), ExitReason::Reset));
                let due =
                    ARMING_ROUND * LOOP_INSNS + TIMER_TICKS * BUS_CLOCK_PERIOD_NS / NS_PER_INSN;
                let taken = h.cpu.gpr[crate::testkit::RCX] * LOOP_INSNS;
                assert!(
                    (due..=due + EVENT_INTERVAL + 2 * LOOP_INSNS).contains(&taken),
                    "jit {jit}: due at {due}, taken at {taken}"
                );
            }
        }

        #[test]
        fn a_halted_cpu_sleeps_until_the_apic_timer_and_wakes() {
            let mut h = enabled_apic();
            apic_write(&mut h, APIC_LVT_TIMER, 0x40);
            apic_write(&mut h, APIC_TIMER_DIVIDE, DIVIDE_BY_ONE);
            apic_write(&mut h, APIC_TIMER_INITIAL, 1000);
            h.cpu.halted = true;
            h.cpu.wall_clock = None;
            assert!(matches!(h.cpu.before_step(), BeforeStep::Idled));
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            assert!(!h.cpu.halted);
            assert_eq!(h.cpu.rip, handler_for(0x40));
        }

        #[test]
        fn ioapic_routes_a_device_line_to_the_programmed_vector() {
            let mut h = enabled_apic();
            init_pics(&mut h.cpu);
            // The guest has moved to the I/O APIC: the PIC is fully masked.
            h.cpu.dev.io_out(PIC_MASTER_DATA, 1, 0xff, 0);
            program_ioapic_pin(&mut h, 1, 0x50);
            h.cpu.dev.pic.raise(1);
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            assert_eq!(h.cpu.rip, handler_for(0x50));
        }

        #[test]
        fn pit_irq_0_arrives_on_ioapic_pin_2() {
            let mut h = enabled_apic();
            init_pics(&mut h.cpu);
            h.cpu.dev.io_out(PIC_MASTER_DATA, 1, 0xff, 0);
            program_ioapic_pin(&mut h, 2, 0x51);
            h.cpu.dev.pic.raise(0);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, handler_for(0x51));
        }

        #[test]
        fn masked_ioapic_pin_delivers_nothing() {
            let mut h = enabled_apic();
            init_pics(&mut h.cpu);
            h.cpu.dev.io_out(PIC_MASTER_DATA, 1, 0xff, 0);
            h.cpu.dev.pic.raise(1);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, OLD_RIP);
        }

        #[test]
        fn level_interrupt_is_resent_after_eoi_while_the_line_stays_high() {
            let mut h = enabled_apic();
            h.cpu.dev.io_out(PIC_MASTER_DATA, 1, 0xff, 0);
            program_ioapic_pin(&mut h, 9, 0x60 | IOAPIC_LEVEL);
            h.cpu.dev.pic.raise(9);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, handler_for(0x60));
            // The handler returns to the interrupted code with IF set, and EOIs.
            h.cpu.rip = OLD_RIP;
            h.cpu.eflags = RESERVED_ONE | IF;
            apic_write(&mut h, APIC_EOI, 0);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, handler_for(0x60), "line still asserted");
            h.cpu.rip = OLD_RIP;
            h.cpu.eflags = RESERVED_ONE | IF;
            h.cpu.dev.pic.lower(9);
            apic_write(&mut h, APIC_EOI, 0);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, OLD_RIP, "line released");
        }

        #[test]
        fn task_priority_holds_back_lower_priority_vectors() {
            let mut h = enabled_apic();
            apic_write(&mut h, APIC_ICR_LOW, 0x41 | ICR_SHORTHAND_SELF);
            h.cpu.dev.lapic_mut().set_tpr(0x40);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, OLD_RIP);
            h.cpu.dev.lapic_mut().set_tpr(0x30);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, handler_for(0x41));
        }

        #[test]
        fn pic_interrupts_reach_the_cpu_through_the_virtual_wire_until_lint0_is_masked() {
            let mut h = enabled_apic();
            init_pics(&mut h.cpu);
            apic_write(&mut h, APIC_LVT_LINT0, LVT_MASKED | LVT_EXTINT);
            h.cpu.dev.pic.raise(1);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, OLD_RIP);
            apic_write(&mut h, APIC_LVT_LINT0, LVT_EXTINT);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, handler_for(IRQ_VECTOR_BASE + 1));
        }

        #[test]
        fn nmi_ignores_if_and_is_held_until_iret() {
            let mut h = enabled_apic();
            h.cpu.eflags = RESERVED_ONE;
            apic_write(&mut h, APIC_ICR_LOW, ICR_DELIVERY_NMI | ICR_SHORTHAND_SELF);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, handler_for(NMI_VECTOR));
            assert!(h.cpu.nmi_blocked);
            h.cpu.rip = OLD_RIP;
            apic_write(&mut h, APIC_ICR_LOW, ICR_DELIVERY_NMI | ICR_SHORTHAND_SELF);
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, OLD_RIP, "second NMI waits for iret");
            h.cpu.nmi_blocked = false;
            h.cpu.before_step();
            assert_eq!(h.cpu.rip, handler_for(NMI_VECTOR));
        }

        #[test]
        fn nmi_wakes_a_cpu_halted_with_interrupts_disabled() {
            let mut h = enabled_apic();
            h.cpu.eflags = RESERVED_ONE;
            h.cpu.halted = true;
            apic_write(&mut h, APIC_ICR_LOW, ICR_DELIVERY_NMI | ICR_SHORTHAND_SELF);
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            assert!(!h.cpu.halted);
            assert_eq!(h.cpu.rip, handler_for(NMI_VECTOR));
        }

        #[test]
        fn iret_unblocks_nmis() {
            // iretq with a frame that returns to the next instruction
            let mut h = Harness::new(&[0x48, 0xcf]);
            h.cpu.nmi_blocked = true;
            let rsp = h.cpu.gpr[GPR_RSP] - 40;
            h.write_u64(rsp, CODE_BASE + 2);
            h.write_u64(rsp + 8, h.cpu.seg[SEG_CS].sel as u64);
            h.write_u64(rsp + 16, RESERVED_ONE);
            h.write_u64(rsp + 24, h.cpu.gpr[GPR_RSP]);
            h.write_u64(rsp + 32, h.cpu.seg[SEG_SS].sel as u64);
            h.cpu.gpr[GPR_RSP] = rsp;
            h.cpu.step().unwrap();
            assert!(!h.cpu.nmi_blocked);
        }
    }

    mod after_step {
        use super::*;

        #[test]
        fn success_continues_the_run() {
            let mut h = with_idt();
            assert!(h.cpu.after_step(Ok(())).is_none());
            assert_eq!(h.cpu.rip, OLD_RIP);
        }

        #[test]
        fn a_fault_is_delivered_through_the_idt() {
            let mut h = with_idt();
            let result = Err(Exception::fault(VECTOR_GENERAL_PROTECTION, Some(0x18)));
            assert!(h.cpu.after_step(result).is_none());
            assert_eq!(h.cpu.rip, handler_for(VECTOR_GENERAL_PROTECTION));
            let frame = read_frame(&h, h.cpu.gpr[GPR_RSP], true);
            assert_eq!((frame.error_code, frame.rip), (Some(0x18), OLD_RIP));
        }

        #[test]
        fn a_fault_without_an_error_code_pushes_none() {
            let mut h = with_idt();
            assert!(h.cpu.after_step(Err(Exception::invalid_opcode())).is_none());
            assert_eq!(h.cpu.rip, handler_for(VECTOR_INVALID_OPCODE));
            assert_eq!(h.cpu.gpr[GPR_RSP], (STACK_TOP & !0xf) - 40);
        }

        #[test]
        fn software_interrupt_flag_reaches_the_privilege_check() {
            let mut h = with_idt();
            install_tss(&mut h, [KERNEL_STACK, 0, 0], [0; 7]);
            enter_user_mode(&mut h);
            let software = Exception::Fault {
                vector: 0x80,
                error_code: None,
                software: true,
            };
            assert!(h.cpu.after_step(Err(software)).is_none());
            // DPL0 gate from ring 3 raised #GP instead of entering vector 0x80.
            assert_eq!(h.cpu.rip, handler_for(VECTOR_GENERAL_PROTECTION));
        }

        #[test]
        fn exit_reasons_pass_straight_through() {
            let mut h = with_idt();
            let result = Err(Exception::Exit(ExitReason::Shutdown));
            assert!(matches!(
                h.cpu.after_step(result),
                Some(ExitReason::Shutdown)
            ));
            assert_eq!(h.cpu.rip, OLD_RIP);
        }

        #[test]
        fn a_fault_with_no_working_idt_is_a_triple_fault() {
            let mut h = harness();
            assert!(matches!(
                h.cpu.after_step(Err(Exception::invalid_opcode())),
                Some(ExitReason::TripleFault)
            ));
        }
    }

    mod run_loop {
        use super::*;

        #[test]
        fn stop_flag_set_before_the_run_exits_immediately() {
            let mut h = Harness::new(&SPIN);
            h.cpu.stop.store(true, Ordering::Relaxed);
            assert!(matches!(h.cpu.run(), ExitReason::Stopped));
            assert_eq!(h.cpu.icount, 0);
        }

        #[test]
        fn run_executes_up_to_the_next_event_poll_then_sees_the_stop_flag() {
            let mut h = Harness::new(&SPIN);
            h.cpu.next_event = 100;
            h.cpu.stop.store(true, Ordering::Relaxed);
            assert!(matches!(h.cpu.run(), ExitReason::Stopped));
            assert_eq!(h.cpu.icount, 100);
            assert_eq!(h.cpu.rip, CODE_BASE);
        }

        #[test]
        fn run_counts_one_instruction_per_step() {
            let mut h = Harness::new(&[0x90; 40]);
            h.cpu.next_event = 25;
            h.cpu.stop.store(true, Ordering::Relaxed);
            h.cpu.run();
            assert_eq!(h.cpu.icount, 25);
            assert_eq!(h.cpu.rip, CODE_BASE + 25);
        }

        #[test]
        fn run_returns_reset_as_soon_as_the_guest_writes_the_reset_port() {
            let mut h = Harness::new(&COMPUTE_THEN_RESET);
            assert!(matches!(h.cpu.run(), ExitReason::Reset));
            assert_eq!(h.cpu.gpr[crate::testkit::RAX], 0xfe);
            // mov, add, mov, out: the port write itself ends the run, no poll interval needed.
            assert_eq!(h.cpu.icount, 4);
        }

        #[test]
        fn run_clears_the_interrupt_shadow_before_each_instruction() {
            let mut h = Harness::new(&SPIN);
            h.cpu.interrupt_shadow = true;
            h.cpu.next_event = 3;
            h.cpu.stop.store(true, Ordering::Relaxed);
            h.cpu.run();
            assert!(!h.cpu.interrupt_shadow);
        }

        #[test]
        fn a_faulting_instruction_is_delivered_and_the_handler_runs() {
            // ud2
            let mut h = Harness::new(&[0x0f, 0x0b]);
            install_idt(&mut h);
            install_reset_handler(&mut h, VECTOR_INVALID_OPCODE);
            assert!(matches!(h.cpu.run(), ExitReason::Reset));
            let frame = read_frame(&h, h.cpu.gpr[GPR_RSP], false);
            assert_eq!(
                frame.rip, CODE_BASE,
                "the saved rip is the faulting instruction"
            );
            // The run ends at the port write, two instructions into the handler.
            assert_eq!(h.cpu.rip, HANDLER_ADDRESS + 4);
        }

        #[test]
        fn a_fault_without_an_idt_ends_in_a_triple_fault() {
            // ud2
            let mut h = Harness::new(&[0x0f, 0x0b]);
            assert!(matches!(h.cpu.run(), ExitReason::TripleFault));
        }

        #[test]
        fn a_timer_interrupt_wakes_a_halted_guest_and_runs_its_handler() {
            let mut h = Harness::new(&[HLT]);
            install_idt(&mut h);
            init_pics(&mut h.cpu);
            program_pit_channel0(&mut h.cpu, 1000);
            install_reset_handler(&mut h, IRQ_VECTOR_BASE);
            h.cpu.eflags = RESERVED_ONE | IF;
            assert!(matches!(h.cpu.run(), ExitReason::Reset));
            assert!(h.cpu.idle_skipped_ns > 0, "the guest slept until the timer");
            let frame = read_frame(&h, h.cpu.gpr[GPR_RSP], false);
            assert_eq!(frame.rip, CODE_BASE + 1, "interrupted after the hlt");
        }

        #[test]
        fn the_jit_run_loop_reaches_the_same_end_state() {
            let mut h = Harness::new(&COMPUTE_THEN_RESET);
            if !h.enable_jit() {
                return;
            }
            assert!(matches!(h.cpu.run(), ExitReason::Reset));
            assert_eq!(h.cpu.gpr[crate::testkit::RAX], 0xfe);
            assert_eq!(h.cpu.icount, 4);
        }

        #[test]
        fn the_jit_run_loop_delivers_faults() {
            // ud2
            let mut h = Harness::new(&[0x0f, 0x0b]);
            if !h.enable_jit() {
                return;
            }
            install_idt(&mut h);
            install_reset_handler(&mut h, VECTOR_INVALID_OPCODE);
            assert!(matches!(h.cpu.run(), ExitReason::Reset));
            assert_eq!(read_frame(&h, h.cpu.gpr[GPR_RSP], false).rip, CODE_BASE);
        }
    }

    mod single_step {
        use super::*;

        #[test]
        fn step_executes_one_instruction_and_advances_rip() {
            let mut h = Harness::new(&[0x90, 0x90, HLT]);
            h.cpu.step().unwrap();
            assert_eq!(h.cpu.rip, CODE_BASE + 1);
            h.cpu.step().unwrap();
            assert_eq!(h.cpu.rip, CODE_BASE + 2);
        }

        #[test]
        fn step_reports_decode_faults_without_moving_rip() {
            let mut h = Harness::new(&[0x06]);
            assert_eq!(fault_of(h.cpu.step()), (VECTOR_INVALID_OPCODE, None));
            assert_eq!(h.cpu.rip, CODE_BASE);
        }

        #[test]
        fn trace_records_the_address_of_each_executed_instruction() {
            let mut h = Harness::new(&[0x90; 8]);
            h.cpu.trace = Some(Default::default());
            for _ in 0..3 {
                h.cpu.step().unwrap();
            }
            let trace: Vec<u64> = h.cpu.trace.as_ref().unwrap().iter().copied().collect();
            assert_eq!(trace, [CODE_BASE, CODE_BASE + 1, CODE_BASE + 2]);
        }

        #[test]
        fn trace_keeps_only_the_newest_sixty_four_entries() {
            let mut h = Harness::new(&[0x90; 100]);
            h.cpu.trace = Some(Default::default());
            for _ in 0..70 {
                h.cpu.step().unwrap();
            }
            let trace = h.cpu.trace.as_ref().unwrap();
            assert_eq!(trace.len(), TRACE_CAPACITY);
            assert_eq!(*trace.front().unwrap(), CODE_BASE + 6);
            assert_eq!(*trace.back().unwrap(), CODE_BASE + 69);
        }

        #[test]
        fn a_decode_fault_is_not_traced() {
            let mut h = Harness::new(&[0x06]);
            h.cpu.trace = Some(Default::default());
            let _ = h.cpu.step();
            assert!(h.cpu.trace.as_ref().unwrap().is_empty());
        }
    }

    mod dumps {
        use super::*;

        #[test]
        fn dump_regs_prints_rip_cpl_eflags_and_all_sixteen_registers() {
            let mut h = harness();
            h.cpu.rip = 0x1234_5678_9abc_def0;
            h.cpu.eflags = RESERVED_ONE | IF | ZF;
            for (index, reg) in h.cpu.gpr.iter_mut().enumerate() {
                *reg = 0x1111_1111_1111_1111 * (index as u64 % 16);
            }
            let dump = h.cpu.dump_regs();
            let lines: Vec<&str> = dump.lines().collect();
            assert_eq!(lines.len(), 5);
            assert_eq!(lines[0], "rip=123456789abcdef0 cpl=0 eflags=242");
            assert_eq!(
                lines[1],
                "r0 =0000000000000000 r1 =1111111111111111 r2 =2222222222222222 r3 =3333333333333333 "
            );
            assert!(lines[4].starts_with("r12=cccccccccccccccc r13=dddddddddddddddd"));
            assert!(lines[4].contains("r15=ffffffffffffffff"));
        }

        #[test]
        fn dump_regs_resolves_deferred_flags_and_shows_cpl() {
            let mut h = harness();
            h.cpu.set_cpl(3);
            h.cpu.set_lazy_flags(LazyFlagsOp::Add, 1, 0, 1, 0);
            let dump = h.cpu.dump_regs();
            assert!(dump.starts_with(&format!(
                "rip={:016x} cpl=3 eflags={:x}\n",
                CODE_BASE,
                RESERVED_ONE | CF | ZF | PF | AF
            )));
        }

        #[test]
        fn dump_starts_with_the_state_summary_and_ends_with_device_state() {
            let mut h = harness();
            h.cpu.flushes = 3;
            h.cpu.icount = 42;
            let dump = h.cpu.dump();
            assert!(dump.starts_with("flushes=3 icount=42 rip="), "{dump}");
            assert!(
                dump.contains("cr0=80000033 cr3=9000 cr4=20 efer=500\n"),
                "{dump}"
            );
            assert!(
                dump.contains("halted=false shadow=false dev: m(irr 00"),
                "{dump}"
            );
            assert!(!dump.contains("last rips"));
            assert!(!dump.contains("--- ram match"));
        }

        #[test]
        fn dump_shows_the_halted_and_shadow_flags() {
            let mut h = harness();
            h.cpu.halted = true;
            h.cpu.interrupt_shadow = true;
            assert!(h.cpu.dump().contains("halted=true shadow=true"));
        }

        #[test]
        fn dump_extracts_the_kernel_log_after_the_linux_version_banner() {
            let mut h = harness();
            let mut text = b"Linux version 6.1.0-test (builder) #1 SMP".to_vec();
            text.extend_from_slice(b"\0\0short\0");
            text.extend_from_slice(b"second record with enough characters\0\0");
            h.write(SCRATCH, &text);
            let dump = h.cpu.dump();
            assert!(
                dump.contains(&format!("--- ram match at {SCRATCH:#x}\n")),
                "{dump}"
            );
            assert!(dump.contains("Linux version 6.1.0-test (builder) #1 SMP\n"));
            assert!(dump.contains("second record with enough characters\n"));
            assert!(
                !dump.contains("short"),
                "runs under six characters are record headers"
            );
        }

        #[test]
        fn dump_reports_at_most_six_banner_matches() {
            let mut h = harness();
            for copy in 0..9u64 {
                h.write(SCRATCH + copy * 0x100, b"Linux version 1.2.3 banner\0");
            }
            let dump = h.cpu.dump();
            assert_eq!(dump.matches("--- ram match at").count(), 6);
        }

        #[test]
        fn dump_finds_the_log_above_more_banner_copies_than_it_reports() {
            // With KASLR the kernel, and its log buffer with it, can sit above page-cache and
            // user copies of the banner (syslog, dmesg output), so the log is not the first match.
            let mut h = harness();
            for copy in 0..9u64 {
                h.write(SCRATCH + copy * 0x100, b"Linux version 1.2.3 copy\0");
            }
            let log_at = SCRATCH + 0x1000;
            h.write(
                log_at,
                b"Linux version 1.2.3 banner\0\0\0\0\0\0\0\0Command line: console=ttyS0\0",
            );
            let dump = h.cpu.dump();
            assert!(
                dump.contains(&format!("--- ram match at {log_at:#x}\n")),
                "{dump}"
            );
            assert!(dump.contains("Command line: console=ttyS0\n"), "{dump}");
            assert_eq!(dump.matches("--- ram match at").count(), 6);
        }

        #[test]
        fn the_kernel_log_scan_looks_through_views_no_longer_than_a_slice_may_be() {
            // On wasm32 a slice is at most 2 GiB, and a 3072 MiB guest's low RAM is longer than
            // that: the scan must walk it in pieces, and find a banner a piece boundary cuts.
            let mut h = harness();
            // Longer than the text taken after a match, which is one short view of its own.
            const MAX_VIEW: usize = 0x4000;
            // Views start at 0 and each next one 12 bytes (the banner's length less one) before
            // the end of the last: put the banner across the first view end inside SCRATCH.
            let step = MAX_VIEW - (b"Linux version".len() - 1);
            let view_end = MAX_VIEW + (SCRATCH as usize - MAX_VIEW).div_ceil(step) * step;
            let log_at = view_end as u64 - 5;
            h.write(
                log_at,
                b"Linux version 1.2.3 banner\0\0\0\0\0\0\0\0Command line: console=ttyS0\0",
            );
            let matches = h.cpu.kernel_log_matches_in_views(MAX_VIEW);
            assert!(
                matches.contains(&format!("--- ram match at {log_at:#x}\n")),
                "{matches}"
            );
            assert!(
                matches.contains("Command line: console=ttyS0\n"),
                "{matches}"
            );
        }

        #[test]
        fn dump_lists_the_newest_trace_entries_first_and_at_most_sixteen() {
            let mut h = Harness::new(&[0x90; 40]);
            h.cpu.trace = Some(Default::default());
            for _ in 0..30 {
                h.cpu.step().unwrap();
            }
            let dump = h.cpu.dump();
            let line = dump
                .lines()
                .find(|line| line.starts_with("last rips:"))
                .unwrap();
            let rips: Vec<u64> = line
                .trim_start_matches("last rips:")
                .split_whitespace()
                .map(|rip| u64::from_str_radix(rip, 16).unwrap())
                .collect();
            assert_eq!(rips.len(), TRACE_DUMP_ENTRIES);
            assert_eq!(rips[0], CODE_BASE + 29);
            assert_eq!(*rips.last().unwrap(), CODE_BASE + 14);
        }
    }

    mod verification_helpers {
        use super::*;

        fn pair(code: &[u8]) -> (Harness, Harness) {
            (Harness::new(code), Harness::new(code))
        }

        #[test]
        fn diff_of_identical_cpus_is_none() {
            let (mut a, mut b) = pair(&[HLT]);
            assert_eq!(a.cpu.diff(&mut b.cpu), None);
        }

        #[test]
        fn diff_names_each_differing_register() {
            let (mut a, mut b) = pair(&[HLT]);
            a.cpu.gpr[RBX] = 1;
            a.cpu.gpr[15] = 2;
            let report = a.cpu.diff(&mut b.cpu).unwrap();
            assert!(report.contains("r3: 0x1 vs 0x0"), "{report}");
            assert!(report.contains("r15: 0x2 vs 0x0"), "{report}");
        }

        #[test]
        fn diff_reports_rip_cpl_and_segments() {
            let (mut a, mut b) = pair(&[HLT]);
            a.cpu.rip += 1;
            a.cpu.set_cpl(3);
            a.cpu.seg[SEG_FS].base = 0x1000;
            a.cpu.seg[SEG_SS].sel = 0x2b;
            let report = a.cpu.diff(&mut b.cpu).unwrap();
            assert!(
                report.contains(&format!("rip: {:#x} vs {:#x}", CODE_BASE + 1, CODE_BASE)),
                "{report}"
            );
            assert!(report.contains("cpl"));
            assert!(report.contains("seg4"));
            assert!(report.contains("seg2"));
            assert!(!report.contains("seg1"));
        }

        #[test]
        fn diff_reports_control_registers_efer_and_icount() {
            let (mut a, mut b) = pair(&[HLT]);
            a.cpu.cr0 ^= 1 << 16;
            a.cpu.cr2 = 0x1000;
            a.cpu.cr3 ^= 0x1000;
            a.cpu.cr4 ^= 1 << 7;
            a.cpu.efer ^= EFER_NXE;
            a.cpu.icount = 9;
            let report = a.cpu.diff(&mut b.cpu).unwrap();
            for name in ["cr0", "cr2", "cr3", "cr4", "efer", "icount: 0x9 vs 0x0"] {
                assert!(report.contains(name), "{name} missing from {report}");
            }
        }

        #[test]
        fn diff_reports_debug_register_and_debugctl_changes() {
            let (mut a, mut b) = pair(&[HLT]);
            a.cpu.dr[6] ^= 1 << 14;
            a.cpu.dr[1] = 0x1000;
            let report = a.cpu.diff(&mut b.cpu).unwrap();
            assert!(report.contains("dr6"), "{report}");
            assert!(report.contains("dr1"), "{report}");
            let (mut a, mut b) = pair(&[HLT]);
            a.cpu.debug.debugctl = debug::DEBUGCTL_BTF;
            a.cpu.debug.address_masks[2] = 0xff;
            let report = a.cpu.diff(&mut b.cpu).unwrap();
            assert!(report.contains("debugctl"), "{report}");
            assert!(report.contains("dr2 mask"), "{report}");
        }

        #[test]
        fn diff_reports_xmm_changes() {
            let (mut a, mut b) = pair(&[HLT]);
            a.cpu.xmm[7] = 1;
            assert_eq!(a.cpu.diff(&mut b.cpu).as_deref(), Some("xmm"));
        }

        #[test]
        fn diff_compares_resolved_flags_not_the_deferred_representation() {
            let (mut a, mut b) = pair(&[HLT]);
            // Same architectural flags, one deferred and one materialized.
            a.cpu.set_lazy_flags(LazyFlagsOp::Add, 1, 0, 1, 0);
            b.cpu.set_eflags_arith(CF | ZF | PF | AF);
            assert_eq!(a.cpu.diff(&mut b.cpu), None);
            b.cpu.set_eflags_arith(CF);
            let report = a.cpu.diff(&mut b.cpu).unwrap();
            assert!(report.contains("eflags"), "{report}");
        }

        #[test]
        fn run_verify_agrees_on_a_trivial_program() {
            let (mut main, mut shadow) = pair(&COMPUTE_THEN_RESET);
            if !main.enable_jit() {
                return;
            }
            let reason = main.cpu.run_verify(&mut shadow.cpu);
            assert!(matches!(reason, ExitReason::Reset), "{reason:?}");
            assert_eq!(main.cpu.gpr[crate::testkit::RAX] & 0xff, 0xfe);
            assert_eq!(shadow.cpu.gpr[crate::testkit::RAX] & 0xff, 0xfe);
        }

        #[test]
        fn run_verify_reports_a_register_divergence() {
            let (mut main, mut shadow) = pair(&COMPUTE_THEN_RESET);
            if !main.enable_jit() {
                return;
            }
            shadow.cpu.gpr[RBX] = 0xbad;
            let reason = main.cpu.run_verify(&mut shadow.cpu);
            match reason {
                ExitReason::Internal(message) => {
                    assert!(
                        message.starts_with("verify: divergence after block at"),
                        "{message}"
                    );
                    assert!(message.contains("r3: 0x0 vs 0xbad"), "{message}");
                }
                other => panic!("expected a divergence report, got {other:?}"),
            }
        }

        #[test]
        fn run_verify_reports_diverging_code_and_logs_the_page_difference() {
            let (mut main, mut shadow) = pair(&COMPUTE_THEN_RESET);
            if !main.enable_jit() {
                return;
            }
            let log = capture_log(&mut main.cpu);
            // The shadow adds 8 instead of 7: a one-byte difference in the same page.
            shadow.write(CODE_BASE + 10, &[0x08]);
            let reason = main.cpu.run_verify(&mut shadow.cpu);
            assert!(matches!(reason, ExitReason::Internal(_)), "{reason:?}");
            let messages = log.lock().unwrap();
            assert_eq!(messages.len(), 1);
            assert!(messages[0].starts_with("page diffs at "), "{}", messages[0]);
            assert!(messages[0].contains("main bytes"));
        }

        #[test]
        fn run_verify_flags_a_pre_step_divergence() {
            let (mut main, mut shadow) = pair(&COMPUTE_THEN_RESET);
            if !main.enable_jit() {
                return;
            }
            // The main CPU idles (IF set, so the halt is not a shutdown) while the shadow is ready
            // to execute.
            main.cpu.halted = true;
            main.cpu.eflags |= IF;
            main.cpu.next_event = u64::MAX;
            shadow.cpu.next_event = u64::MAX;
            let reason = main.cpu.run_verify(&mut shadow.cpu);
            assert!(
                matches!(&reason, ExitReason::Internal(message) if message.contains("pre-step divergence")),
                "{reason:?}"
            );
        }

        #[test]
        fn run_verify_accepts_matching_faults_and_ends_in_a_triple_fault() {
            // ud2 with no IDT: both engines raise #UD, which cannot be delivered.
            let (mut main, mut shadow) = pair(&[0x0f, 0x0b]);
            if !main.enable_jit() {
                return;
            }
            let reason = main.cpu.run_verify(&mut shadow.cpu);
            assert!(matches!(reason, ExitReason::TripleFault), "{reason:?}");
        }

        /// Single-steps a loop, stores to an armed data breakpoint, then runs a loop over an
        /// instruction breakpoint, taking every #DB through a handler that sets RF in the frame
        /// (so the faulting instruction runs on return) and counts them in r8, then resets.
        #[test]
        fn run_verify_agrees_while_single_stepping_and_with_breakpoints_armed() {
            const DEBUG_HANDLER: u64 = CODE_BASE + 0x100;
            const R8: usize = 8;
            // mov ecx, 50; pushfq; or qword [rsp], 0x100; popfq;
            // 1: add rax, rcx; dec ecx; jnz 1b;
            // pushfq; and qword [rsp], ~0x100; popfq;
            // mov ebx, SCRATCH; mov dr0, rbx; mov eax, 0x10401 (L0, write, one byte); mov dr7, rax;
            // mov [rbx], al; add rax, 3; xor eax, eax; mov dr7, rax;
            // lea rdx, [rip + 3f]; mov dr1, rdx; mov eax, 0x404 (L1, execute); mov dr7, rax;
            // mov ecx, 20; 3: add rax, rcx; dec ecx; jnz 3b; xor eax, eax; mov dr7, rax;
            // mov al, 0xfe; out 0x64, al; 2: jmp 2b
            const PROGRAM: [u8; 100] = [
                0xb9, 0x32, 0x00, 0x00, 0x00, 0x9c, 0x48, 0x81, 0x0c, 0x24, 0x00, 0x01, 0x00, 0x00,
                0x9d, 0x48, 0x01, 0xc8, 0xff, 0xc9, 0x75, 0xf9, 0x9c, 0x48, 0x81, 0x24, 0x24, 0xff,
                0xfe, 0xff, 0xff, 0x9d, 0xbb, 0x00, 0x00, 0x40, 0x00, 0x0f, 0x23, 0xc3, 0xb8, 0x01,
                0x04, 0x01, 0x00, 0x0f, 0x23, 0xf8, 0x88, 0x03, 0x48, 0x83, 0xc0, 0x03, 0x31, 0xc0,
                0x0f, 0x23, 0xf8, 0x48, 0x8d, 0x15, 0x10, 0x00, 0x00, 0x00, 0x0f, 0x23, 0xca, 0xb8,
                0x04, 0x04, 0x00, 0x00, 0x0f, 0x23, 0xf8, 0xb9, 0x14, 0x00, 0x00, 0x00, 0x48, 0x01,
                0xc8, 0xff, 0xc9, 0x75, 0xf9, 0x31, 0xc0, 0x0f, 0x23, 0xf8, 0xb0, 0xfe, 0xe6, 0x64,
                0xeb, 0xfe,
            ];
            // or qword [rsp + 16], RF; inc r8; iretq
            const COUNT_AND_RESUME: [u8; 14] = [
                0x48, 0x81, 0x4c, 0x24, 0x10, 0x00, 0x00, 0x01, 0x00, 0x49, 0xff, 0xc0, 0x48, 0xcf,
            ];
            const DEBUG_VECTOR: u8 = 1;
            let (mut main, mut shadow) = pair(&PROGRAM);
            if !main.enable_jit() {
                return;
            }
            for h in [&mut main, &mut shadow] {
                install_idt(h);
                set_gate(h, DEBUG_VECTOR, Gate::interrupt(DEBUG_HANDLER));
                h.write(DEBUG_HANDLER, &COUNT_AND_RESUME);
                h.cpu.next_event = u64::MAX;
            }
            // As `--verify` runs: the lockstep counts one block at a time.
            main.cpu.jit = crate::jit::Jit::new(false).map(Box::new);
            let reason = main.cpu.run_verify(&mut shadow.cpu);
            assert!(matches!(reason, ExitReason::Reset), "{reason:?}");
            // The popfq that sets TF does not trap; the 150 loop instructions, then the pushfq,
            // the and and the popfq that clears TF do, the watched store does, and so does each of
            // the 20 passes over the instruction breakpoint.
            assert_eq!(main.cpu.gpr[R8], 174);
            assert_eq!(shadow.cpu.gpr[R8], 174);
        }
    }
}

/// Whether the JIT block and its interpreter replay ended the same way: both finished, both
/// raised the same fault, both asked the machine to exit, or both end in the same #VMEXIT (which
/// `after_step` takes, after the state of the two was compared).
fn outcomes_agree(main: &ExecResult<()>, shadow: &ExecResult<()>) -> bool {
    match (main, shadow) {
        (Ok(()), Ok(())) => true,
        (
            Err(Exception::Fault {
                vector: main_vector,
                error_code: main_error,
                ..
            }),
            Err(Exception::Fault {
                vector: shadow_vector,
                error_code: shadow_error,
                ..
            }),
        ) => main_vector == shadow_vector && main_error == shadow_error,
        (Err(Exception::Exit(_)), Err(Exception::Exit(_))) => true,
        (
            Err(Exception::Vmexit {
                code,
                info1,
                info2,
                next_rip,
            }),
            Err(Exception::Vmexit {
                code: shadow_code,
                info1: shadow_info1,
                info2: shadow_info2,
                next_rip: shadow_next_rip,
            }),
        ) => {
            [code, info1, info2, next_rip]
                == [shadow_code, shadow_info1, shadow_info2, shadow_next_rip]
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_accepts_two_equal_vmexits_and_rejects_a_vmexit_against_success() {
        let vmexit = |code| {
            Err(Exception::Vmexit {
                code,
                info1: 1,
                info2: 2,
                next_rip: 3,
            })
        };
        assert!(outcomes_agree(&vmexit(0x72), &vmexit(0x72)));
        assert!(!outcomes_agree(&vmexit(0x72), &vmexit(0x78)));
        assert!(!outcomes_agree(&vmexit(0x72), &Ok(())));
    }

    #[test]
    fn reset_constants_match_documented_values() {
        assert_eq!(SEG_FLAGS_FLAT_DATA, 0x00cf_9200);
        assert_eq!(SEG_FLAGS_CODE64, 0x0020_9a00);
        assert_eq!(CR0_PG | CR0_NE | CR0_ET | CR0_MP | CR0_PE, 0x8000_0033);
        assert_eq!(EFER_LMA | EFER_LME, 0x500);
        assert_eq!(CR4_PAE, 0x20);
        assert_eq!(core::mem::size_of::<TlbEntry>(), 16);
    }
}

/// The slicing-by-4 tables of the reflected CRC-32C (`crc32`), table 0 the byte table, for the
/// WebAssembly JIT, which has no CRC instruction and looks bytes up in them by address.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub(crate) fn crc32c_tables() -> &'static [[u32; 256]; 4] {
    &sse::ext::crypto::CRC32C_SLICED_TABLES
}

/// The AES S-boxes, for the WebAssembly JIT, which has no AES instructions.
#[cfg_attr(not(target_arch = "wasm32"), allow(unused_imports))]
pub(crate) use sse::ext::crypto::{AES_INVERSE_SBOX, AES_SBOX, gf_inverse};
