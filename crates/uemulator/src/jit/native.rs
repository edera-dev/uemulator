use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
// The block maps are looked up only when a block is translated or invalidated, never on the
// jump-cache hit path, so an ordered map costs little where `std`'s hash map does not exist.
#[cfg(freestanding)]
use alloc::collections::BTreeMap as HashMap;
#[cfg(not(freestanding))]
use std::collections::HashMap;

#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, MutexGuard};

use super::arch;
use super::blocks::{
    BlockKey, CODE_TAG_MASK, Decoded, JUMP_CACHE_BITS, NO_SECOND_PAGE, PAGE_MASK, PAGE_SHIFT,
    PAGE_SIZE, SLOT_BLOCK_BITS, SLOT_BLOCK_MASK, STRADDLER_TAG, decode_block, jump_cache_hash,
};
use super::helpers;
#[cfg(host_mmu)]
use super::host_mmu::{self, FaultSite, HostMemory, HostMmu, biased, unbiased};
use super::persist::{self, PersistentCache};
use super::reloc::Reloc;
use crate::cpu::Cpu;
use crate::cpu::USER_CPL;
use crate::cpu::decode::Insn;
use crate::cpu::exception::Exception;
use crate::cpu::mem::AccessKind;
use crate::cpu::modes::{HOST_MMU_CODE_TAG, JitMode, SHADOW_STACK_CODE_TAG};
use crate::ram::CodePages;
use crate::sys::{ExecMem, WordPatches};

/// The code buffer is a few segments, each starting with its own copy of the prologue (entry
/// trampoline, exit/chain stubs, memory thunks). On aarch64 every block reaches those with a
/// direct `b`/`bl` (`Asm::b_abs` asserts on out-of-range), which spans only +-128 MiB, so a
/// segment must stay below that. The segments fill in turn as a ring: when the last is full, the
/// oldest is evicted (`State::evict_segment`) and filled again, so the code translated most
/// recently survives. A Linux boot (~500k blocks, ~140 MiB) fits without evicting; Windows 11's
/// first boot runs ~2.6M distinct blocks of ~1 KiB in five minutes, and when a full buffer
/// threw everything away instead, three quarters of its translations were of blocks a flush had
/// just dropped (`docs/plans/44-windows-11.md`).
const SEGMENT_SIZE: usize = 96 << 20;
const SEGMENT_COUNT: usize = 5;
const CODE_SIZE: usize = SEGMENT_SIZE * SEGMENT_COUNT;
/// Free space required before translating a block; below it the whole cache is flushed. Assumed to
/// bound the code of one block (`MAX_INSNS` instructions); `ExecMem::write_bytes` asserts if not.
const CODE_HEADROOM: usize = 1 << 20;
const BLOCK_ALIGN: usize = 16;
/// The prologue is padded to a multiple of this before the first block (64 is a common cache
/// line size; the exact reason is not documented).
const HEADER_ALIGN: usize = 64;

/// Most blocks one code buffer can hold, which is what sizes the validity table. The smallest
/// block is a few dozen bytes, so a full buffer (`CODE_SIZE`) holds fewer than this.
const MAX_BLOCKS: usize = 1 << 24;

const _: () = assert!(MAX_BLOCKS as u64 <= 1 << SLOT_BLOCK_BITS);

/// One slot of the direct-mapped jump cache. `#[repr(C)]` with a power-of-two size because the
/// chain stub in `arch_*.rs` indexes the table and reads `rip`, `phys_addr` and `code_addr` at
/// these offsets (`JUMP_ENTRY_*`). An empty slot has `code_addr == 0`, and a `phys_addr` no block
/// has, tagged or not, so that comparing that is enough for a stub.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct JumpEntry {
    pub rip: u64,
    pub phys_addr: u64,
    pub code_addr: u64,
    /// Index of the block in `State::blocks`; meaningless while `code_addr` is 0. The chain stub
    /// and `lookup` check it against the validity table, which is how an invalidated block's slots
    /// stop being usable without finding them (the slot is keyed by virtual rip, the block by
    /// physical address).
    block: u64,
}

impl Default for JumpEntry {
    fn default() -> JumpEntry {
        JumpEntry {
            rip: 0,
            phys_addr: u64::MAX,
            code_addr: 0,
            block: 0,
        }
    }
}

// Read by the chain stubs in `arch_a64.rs` and `arch_x64.rs`.
pub(crate) const JUMP_ENTRY_SHIFT: u32 = core::mem::size_of::<JumpEntry>().trailing_zeros();
const _: () = assert!(core::mem::size_of::<JumpEntry>().is_power_of_two());
pub(crate) const JUMP_ENTRY_PHYS_OFFSET: u32 = core::mem::offset_of!(JumpEntry, phys_addr) as u32;
pub(crate) const JUMP_ENTRY_CODE_OFFSET: u32 = core::mem::offset_of!(JumpEntry, code_addr) as u32;
pub(crate) const JUMP_ENTRY_BLOCK_OFFSET: u32 = core::mem::offset_of!(JumpEntry, block) as u32;

/// Entries in one return ring; a power of two. An entry's place is its return address's place on
/// the guest's stack (`Gen::return_entry`), so nothing has to keep a top, and a longjmp or a
/// stack switch loses nothing. Slots this many apart share an entry, whose older return then
/// takes the chain stub.
pub(crate) const RETURN_RING_ENTRIES: usize = 256;
const _: () = assert!(RETURN_RING_ENTRIES.is_power_of_two());

/// One near call's guess at its return: the guest rip the call pushed, and where its block
/// continues for it (`Gen::return_landing`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ReturnEntry {
    rip: u64,
    landing: u64,
}
/// Read by the x86-64 generator, which loads the two fields one by one.
#[cfg(target_arch = "x86_64")]
pub(crate) const RETURN_LANDING_OFFSET: i32 = core::mem::offset_of!(ReturnEntry, landing) as i32;
/// `Gen::return_entry` scales by it.
const _: () = assert!(size_of::<ReturnEntry>() == 16);

/// A handle's return rings, written only by generated code (`Gen::push_return`) and reset here.
/// Near calls store an entry, near rets go to its landing when the popped address is its rip.
///
/// Every entry's `landing` is code that is correct to enter with x1 = the entry's rip (or any
/// rip, for the chain stub that fills empty entries): the guest can return to anything, a
/// value it made up included, and a match must never reach an address that is not code.
///
/// A landing goes on in its own page without looking at the exec TLB, which the call's block was
/// entered through. That holds only while the guest may still use that translation, so there is a
/// ring per TLB half, and whatever makes the guest's translations go away takes the entries with
/// them (`Cpu::forget_returns`). A landing also goes on to blocks of its own block's code tag
/// without a lookup. `SHADOW_STACK_CODE_TAG` and `HOST_MMU_CODE_TAG` have rings of their own (the
/// latter's landings are addresses in the VM, `host_mmu::biased`); every other bit of the tag, and
/// the vCPU, is in `made_for`, and a change of it empties them all (`Cpu::set_code_tag`): the mode
/// and the exception masks seldom change, and time-shared vCPUs hand one `Jit` around
/// (`Cpu::swap_shared`) but not their page tables.
///
/// The code an entry names stays until a flush or its segment's eviction, which `Jit::sync` sees.
/// No guest state is kept here, so a lost entry costs only the chain stub.
struct ReturnRings {
    rings: Box<[[ReturnEntry; RETURN_RING_ENTRIES]; RETURN_RINGS]>,
    /// The one `Cpu::return_ring` points at.
    selected: usize,
    /// Those selected since they were last emptied, a bit each: the others are empty.
    used: u8,
    made_for: ReturnsMadeFor,
}

/// What every entry in the rings was made for, besides what picks the ring.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct ReturnsMadeFor {
    /// `Cpu::code_tag` without `RING_CODE_TAGS`.
    code_tag: u64,
    vcpu: u32,
}

/// The bits of a code tag that pick a ring (`Cpu::set_code_tag`).
const RING_CODE_TAGS: u64 = SHADOW_STACK_CODE_TAG | HOST_MMU_CODE_TAG;
const RETURN_RINGS: usize = 1 << RETURN_RING_BITS;
const RETURN_RING_BITS: usize = if cfg!(host_mmu) { 3 } else { 2 };
const RETURN_RING_USER: usize = 1 << 0;
const RETURN_RING_SHADOW_STACK: usize = 1 << 1;
#[cfg(host_mmu)]
const RETURN_RING_DIRECT: usize = 1 << 2;

/// The chain stub as each tier's rings hold it.
#[derive(Clone, Copy)]
struct ChainStubs {
    soft: u64,
    #[cfg(host_mmu)]
    direct: u64,
}

impl ChainStubs {
    fn for_ring(self, ring: usize) -> u64 {
        #[cfg(host_mmu)]
        if ring & RETURN_RING_DIRECT != 0 {
            return self.direct;
        }
        let _ = ring;
        self.soft
    }
}

impl ReturnRings {
    fn new(chain_stubs: ChainStubs) -> ReturnRings {
        ReturnRings {
            rings: Box::new(core::array::from_fn(|ring| {
                [ReturnEntry {
                    rip: 0,
                    landing: chain_stubs.for_ring(ring),
                }; RETURN_RING_ENTRIES]
            })),
            selected: 0,
            used: 0,
            made_for: ReturnsMadeFor::default(),
        }
    }

    /// Makes `ring` the selected one; its address for `Cpu::return_ring`.
    fn select(&mut self, ring: usize) -> u64 {
        self.selected = ring;
        self.used |= 1 << ring;
        self.rings[ring].as_mut_ptr() as u64
    }

    /// Points the entries `gone` picks by rip at the chain stub, which is right for whatever rip
    /// a ret brings.
    fn forget(&mut self, chain_stubs: ChainStubs, gone: impl Fn(u64) -> bool) {
        for (index, ring) in self.rings.iter_mut().enumerate() {
            if self.used & 1 << index == 0 {
                continue;
            }
            for entry in ring {
                if gone(entry.rip) {
                    *entry = ReturnEntry {
                        rip: 0,
                        landing: chain_stubs.for_ring(index),
                    };
                }
            }
        }
    }

    fn forget_all(&mut self, chain_stubs: ChainStubs) {
        self.forget(chain_stubs, |_| true);
        self.used = 1 << self.selected;
    }
}

/// A patchable slot in a compiled block: the exit to the fixed guest address `target_rip` (an
/// offset from the block's page, see `Gen::rip_to`) is preceded by a nop of `arch::link_bytes`
/// size that becomes a direct jump to the successor's `link_addr` once it exists.
pub(crate) struct LinkSite {
    /// Offset of the slot inside the block's code.
    pub code_offset: u32,
    pub target_rip: u64,
    /// For a target in another page: where the exit keeps the host address of the page it may
    /// be linked to (a 64-bit word inside the block, offset from its start), which it compares
    /// with the exec TLB before it reaches the slot. `None` within the block's page.
    pub word_offset: Option<u32>,
    /// For a target in another page that was in the exec TLB at translation
    /// (`CrossPageTarget`): its physical page, which the word already names. Otherwise the word
    /// is 0, which never matches, until `Jit::link_unresolved` fills it in.
    pub phys_page: Option<u64>,
    /// `Body` for a forward edge within the block's page (the target past the block's first
    /// instruction): linked to the target's body, past the entry checks (`Gen::link_entry`).
    /// Every cycle of blocks has an edge that is not one, since within a page the offset only
    /// grows along them, so the guest still meets the `next_event` and `block_exit_requested`
    /// checks at least once a page's worth of blocks. Code staleness does not need them on these
    /// edges: a store to a code page unlinks every slot into its blocks (`invalidate_page`), and
    /// a helper that asks for an exit ends its block itself (`STATUS_EXIT_REQUESTED`).
    pub entry: LinkEntry,
    /// Offset of an earlier slot of the same exit, before it stores the guest's flags: used in
    /// place of `code_offset` for a target that overwrites them all before anything can look
    /// (`Block::overwrites_flags`). It lands past the target's entry checks whatever `entry` says,
    /// since a miss there would show the flags; the exit has made them itself, or needs none.
    ///
    /// Part of the one site, so that an exit costs one entry in the tables and one patch, each
    /// with a cache flush, however many slots it has.
    pub flags_unstored: Option<u32>,
}

/// Where in its target block a direct link lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinkEntry {
    /// At its checks (`CompiledBlock::body_offset` is what follows them).
    Checked,
    /// Past them; see `LinkSite::entry`.
    Body,
    /// The target is the block the slot is in, at this offset, where it expects the vector
    /// registers of its last round in host registers, and on aarch64 its flag record in the frame
    /// (`Gen::vector_loop`). Another block at the same address expects nothing there, so once taken
    /// out such a link never comes back.
    Loop(u32),
}

/// Where the page of a cross-page exit's target was mapped when the block was translated, from the
/// translating vCPU's exec TLB (`Cpu::exec_tlb_host_page`): the host address of the page, which
/// the generated check compares with what the TLB says when the exit runs, and its physical
/// address, which names the destination block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CrossPageTarget {
    pub host_page: u64,
    pub phys_page: u64,
}

/// Resolves a cross-page exit target (a page offset, as in `LinkSite::target_rip`) for
/// `arch::compile_block`, or `None` when it cannot be linked (not in the exec TLB).
pub(crate) type ResolveTarget<'a> = &'a dyn Fn(u64) -> Option<CrossPageTarget>;

/// What `arch::compile_block` produces.
pub(crate) struct CompiledBlock {
    #[cfg(jit_profile)]
    pub profile: Option<super::profile::BlockProfile>,
    pub code: Vec<u8>,
    /// Guest instructions lowered inline.
    pub inlined: u32,
    /// Offset of the entry the run loop and the chain stub use. On x86-64 0: its links ask the
    /// questions themselves (`emit_x64::Gen::link_slot`). On aarch64 everything before it is the
    /// `link_addr` entry's checks (`icount` against `next_event`, `block_exit_requested`), which
    /// those two callers have already done. A direct link enters at `link_addr` and so makes
    /// them, unless it cannot close a cycle (`LinkSite::entry`), which enters here too.
    pub body_offset: u32,
    pub links: Vec<LinkSite>,
    /// Flag records the block leaves out because a later instruction overwrites them.
    pub flag_records_skipped: u32,
    /// Where the code depends on its own address or the host's (`jit/reloc.rs`).
    pub relocs: Vec<Reloc>,
    /// The accesses of a direct block that may fault in the VM, by `start`; empty in a soft one.
    #[cfg(host_mmu)]
    pub fault_sites: Vec<super::host_mmu::FaultSite>,
    /// `Asm::instruction_words`; zero for a block from the persistent cache.
    #[cfg(all(test, target_arch = "aarch64"))]
    pub instruction_words: usize,
}

/// A slot in the code buffer and the block it should jump to: the physical address of the
/// destination, which is its `BlockKey` (never a straddling block, see `Jit::install`).
#[derive(Clone)]
struct LinkedSite {
    /// Index of the block the slot is in. Its index stays its own while a site names it: an
    /// eviction, which frees it, drops its sites.
    source: u32,
    /// Offset into `ExecMem` of the slot (the instruction or jump `arch::LinkSite` describes).
    exec_offset: usize,
    destination: u64,
    /// Behind a cross-page mapping check (`LinkSite::phys_page`), for the statistics.
    cross_page: bool,
    entry: LinkEntry,
    /// `LinkSite::flags_unstored`, as an offset into `ExecMem`.
    unstored_offset: Option<usize>,
}

impl LinkedSite {
    /// The slot a link to `block` goes in, and where it lands.
    fn slot_and_entry(&self, block: &Block) -> (usize, u64) {
        if let Some(slot) = self.unstored_offset
            && block.overwrites_flags
        {
            return (slot, block.code_addr);
        }
        let entry = match self.entry {
            LinkEntry::Checked => block.link_addr,
            LinkEntry::Body => block.code_addr,
            LinkEntry::Loop(offset) => block.link_addr + offset as u64,
        };
        (self.exec_offset, entry)
    }
}

/// A cross-page exit waiting in `State::unresolved`: offsets into `ExecMem` of its slot and of
/// its expected-host-page word.
struct UnresolvedSite {
    /// `LinkedSite::source`.
    source: u32,
    slot_offset: usize,
    word_offset: usize,
}

/// One translated block. An invalidated block keeps its slot (cleared in `SharedJit::valid`) until
/// its segment is evicted or the buffer flushed, so indices held in `page_blocks` and the jump
/// caches stay stable; an evicted block's slot is reused (`State::free_blocks`), which is safe
/// only because an eviction also empties every jump cache (it bumps `SharedJit::epoch`).
pub(crate) struct Block {
    key: BlockKey,
    /// The body entry (run loop, chain stub, jump cache).
    code_addr: u64,
    /// The first byte of the block: the entry direct links jump to.
    link_addr: u64,
    /// `helpers::flags_dead_before`: a link may come here without the guest's flags.
    overwrites_flags: bool,
    /// Generated code calls `helper_exec` with raw pointers into this slice, so it must outlive the
    /// code. Heap storage keeps the addresses stable when `blocks` reallocates.
    _insns: Box<[Insn]>,
    /// `CompiledBlock::fault_sites`, offsets from `link_addr`. They stay when the block is
    /// invalidated, since it may still be running, and go with its code.
    #[cfg(host_mmu)]
    fault_sites: Box<[FaultSite]>,
}

/// A vCPU's handle on the code cache. The cache itself (`SharedJit`: code buffer, block table,
/// links) belongs to the machine and is shared by every handle (`sibling`), so a page of guest
/// code is translated once however many vCPUs run it. What stays per vCPU is the jump cache,
/// whose three-word entries cannot be read while another thread writes them.
///
/// The buffer is a single read-write-execute mapping (`MAP_JIT` on macOS, never flipped with
/// mprotect; `docs/plans/06-jit.md` describes an RW then RX path for Linux that the code does not
/// follow). All writes must go through `ExecMem`, which toggles per-thread write protection on
/// Apple Silicon and flushes the instruction cache.
pub(crate) struct Jit {
    shared: Arc<SharedJit>,
    /// Direct-mapped cache indexed by `jump_cache_hash(rip)`. Both `lookup` and the chain stub
    /// read it; the stub gets its address from `jump_cache_base` through the trampoline, so it is
    /// allocated once and never resized.
    jump_cache: Box<[JumpEntry]>,
    /// Emptied with the jump cache, wherever that is cleared: the landings live in blocks.
    returns: ReturnRings,
    /// `SharedJit::epoch` when this handle last cleared its jump cache.
    seen_epoch: u64,
    /// `State::code_writes` as of this handle's last instruction barrier or its own last write,
    /// so anything past it was written by another handle (`barrier_if_foreign`).
    synced_writes: u64,
    /// The guest bytes of the block being translated, for the persistent cache's key; kept to
    /// spare an allocation per translation.
    guest_bytes: Vec<u8>,
    /// The memory of the last block's lists, for the next one's. Each handle has its own: a vCPU
    /// decodes outside the lock.
    decoded: Decoded,
    scratch: arch::Scratch,
}

/// `SharedJit::direct`.
#[cfg(host_mmu)]
struct DirectSegment {
    addrs: arch::Addrs,
    /// Host address of the prologue, which starts with the trampoline, and what in it may fault.
    prologue: u64,
    fault_sites: Vec<FaultSite>,
}

/// The slow path for the instruction `offset` bytes into code whose sites are `sites`.
#[cfg(host_mmu)]
fn recovery_at(sites: &[FaultSite], offset: u64) -> Option<u32> {
    let after = sites.partition_point(|site| site.start as u64 <= offset);
    let site = &sites[after.checked_sub(1)?];
    (offset < site.end as u64).then_some(site.recovery)
}

/// What every handle shares. Blocks and links are added and patched under `state`; the chain
/// stubs and direct links read them without it.
struct SharedJit {
    exec_mem: ExecMem,
    /// Host address of the prologue trampoline at offset 0 of the buffer; see `step_block`.
    enter_trampoline: u64,
    /// The addresses each segment's blocks are compiled against (its own prologue copy).
    segment_addrs: Vec<arch::Addrs>,
    /// The direct tier's prologue copy in each segment, for the blocks tagged `HOST_MMU_CODE_TAG`.
    #[cfg(host_mmu)]
    direct: Vec<DirectSegment>,
    /// Per segment, the addresses a block's relocations may name (`arch::relocation_symbols`).
    segment_symbols: Vec<Vec<u64>>,
    /// Offset of the first block, just past the prologue. A flush rewinds to here.
    blocks_start: usize,
    /// Per block index: 1 while the block may run, 0 once its page was written (or after a
    /// flush). Read by the chain stub through the address baked into the prologue, which is how
    /// an invalidated block's jump cache slots in every vCPU stop being usable without finding
    /// them (a slot is keyed by virtual rip, a block by physical address).
    valid: Box<[AtomicU8]>,
    /// Counts flushes and segment evictions. A handle whose `seen_epoch` is behind clears its
    /// jump cache and return rings before it uses them: blocks they name are gone, their code is
    /// about to be overwritten and their indices reused.
    epoch: AtomicU64,
    /// Counts `invalidate_page` calls. A translation decodes outside the lock, so it compares
    /// this before and after: a write to the page it read (which may have landed between its read
    /// and its insert, where `invalidate_page` found nothing to drop) shows up as a change.
    invalidations: AtomicU64,
    /// Generate guest loads and stores with x86 ordering (acquire/release), for vCPUs that run
    /// beside others on their own threads. Only blocks compiled after it is set have it.
    ordered_memory: AtomicBool,
    /// Test knob: lower locked instructions with exclusive load/store loops even where the host
    /// has LSE atomics (`arch::compile_block`), so the loops stay tested on such a host.
    #[cfg(test)]
    test_exclusive_loops: AtomicBool,
    /// Test knob: the number of blocks after which the buffer counts as full, so a test can make
    /// every vCPU hit a flush over and over without translating hundreds of thousands of blocks.
    /// Per cache and not global, so tests running side by side do not flush each other's.
    #[cfg(test)]
    test_block_limit: core::sync::atomic::AtomicUsize,
    /// Test knob: the bytes of blocks after which a segment counts as full, so a test can make
    /// the ring of segments turn over and over (`State::evict_segment`).
    #[cfg(test)]
    test_segment_limit: core::sync::atomic::AtomicUsize,
    /// Test knob: how long `translate` waits between reading the guest's bytes and taking the
    /// lock, so a test can make another vCPU's write land in the window `Jit::install` closes.
    #[cfg(test)]
    test_install_pause_micros: AtomicU64,
    state: Mutex<State>,
}

const PAGE_CODE_WORDS: usize = PAGE_SIZE as usize / u64::BITS as usize;

/// One bit per byte of a page: set where a block's instructions are.
type PageCodeBytes = Box<[u64; PAGE_CODE_WORDS]>;

trait ByteBits {
    fn mark(&mut self, from: usize, to: usize);
    fn any(&self, from: usize, to: usize) -> bool;
}

impl ByteBits for [u64; PAGE_CODE_WORDS] {
    fn mark(&mut self, from: usize, to: usize) {
        for byte in from..to {
            self[byte / 64] |= 1 << (byte % 64);
        }
    }

    fn any(&self, from: usize, to: usize) -> bool {
        (from..to).any(|byte| self[byte / 64] & (1 << (byte % 64)) != 0)
    }
}

/// The block table and the bump pointer, behind `SharedJit::state`.
struct State {
    /// Bump pointer into `exec_mem`.
    used_bytes: usize,
    blocks: Vec<Block>,
    /// Every live block by `BlockKey`. The jump caches are direct-mapped and much smaller than the
    /// working set of a boot (hundreds of thousands of blocks), so without this a colliding rip
    /// would evict a block and the next visit would translate it all over again.
    block_map: HashMap<BlockKey, u32>,
    /// Physical page number -> blocks that decoded bytes from it. A block that crosses a page is
    /// listed under both.
    page_blocks: HashMap<u64, Vec<u32>>,
    /// Physical page number -> which of its bytes the blocks in `page_blocks` decoded, one bit
    /// per byte. Lets `write_misses_code` spare a page whose blocks a store does not touch:
    /// Windows drivers align sections to 512 bytes, so `.data` shares pages with `.text`, and
    /// dropping every block of the page on each store to a variable next to the code kept XP's
    /// setup recompiling and re-linking the same blocks (most of its time in icache flushes).
    code_bytes: HashMap<u64, PageCodeBytes>,
    /// Slots patched to jump into a block (by its index), so invalidating the block can put them
    /// back to falling through to the chain stub.
    incoming: HashMap<u32, Vec<LinkedSite>>,
    /// Unpatched slots by the physical address of the block they want, with its code tag (as in
    /// `BlockKey`): the destination was not translated yet, or was invalidated since.
    pending: HashMap<u64, Vec<LinkedSite>>,
    /// Cross-page exits whose target page was not in the exec TLB when their block was
    /// translated, by the guest virtual address of the target as the translating vCPU saw it.
    /// The first time a block is found or made for that address (`Jit::link_unresolved`), the
    /// exit is linked to it: its word gets the block's host page and its slot the jump. Another
    /// address space may map the address elsewhere; the exit's check then fails and it takes the
    /// chain stub, as it would have anyway. Keyed with the code tag of the waiting block's mode,
    /// which is the mode of the block it may link to.
    unresolved: HashMap<(u64, u64), Vec<UnresolvedSite>>,
    /// `Cpu::ram_base` (the same for every vCPU of the machine), set by `install` before it adds
    /// to `unresolved`: a block's physical address plus this is the host page a cross-page exit
    /// checks for. Kept here and not per handle, because a vCPU's first act may be a block-map
    /// hit in `lookup` that links a site another vCPU's translation left waiting.
    ram_base: u64,
    /// Counts writes to generated code that a core other than the writer's could have fetched
    /// stale: blocks, link patches and unlinks. A handle runs an instruction barrier before code
    /// it found in the block map only when this moved past its own `Jit::synced_writes`, so a
    /// lone vCPU (which writes all its code itself, and whose `ExecMem` writes already end in the
    /// cache maintenance its own core needs) never pays one: an `isb` costs about 8 ns on an M3,
    /// and every jump cache miss that hits the block map paid it.
    code_writes: u64,
    /// Where compiled blocks are kept between runs (`jit/persist.rs`), if the machine has one.
    persistent: Option<Arc<PersistentCache>>,
    /// Per segment of the buffer, the blocks whose code is in it, which go when it is evicted.
    segment_blocks: Vec<Vec<u32>>,
    /// Slots of `blocks` whose blocks were evicted, for the next translations to reuse; without
    /// them a long run would reach `MAX_BLOCKS` and have to flush after all.
    free_blocks: Vec<u32>,
    /// Every block compiled, evicted ones too: its counters stay readable.
    #[cfg(jit_profile)]
    profiles: Vec<super::profile::BlockProfile>,
    stats: JitStats,
}

/// Translation counters, read by tests to check that the cache is used and invalidated as
/// intended (`Jit::stats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct JitStats {
    /// Blocks compiled, including ones compiled again after an invalidation or a flush.
    pub translated: u64,
    /// Guest instructions lowered inline, i.e. not through `helper_exec`.
    pub inlined: u64,
    /// Guest instructions compiled, inline or not.
    pub total: u64,
    /// Times the whole code buffer was flushed (out of block slots, or a test's block limit).
    pub resets: u64,
    /// Times the oldest segment was evicted because the buffer was full.
    pub evictions: u64,
    /// Block-exit slots patched into a direct jump, including relinks after an invalidation.
    pub linked: u64,
    /// Links not patched because the destination was out of the direct jump's reach: the
    /// slot keeps going through the jump cache.
    pub out_of_reach: u64,
    /// The part of `linked` that leads to another page.
    pub cross_page_linked: u64,
    /// Slots put back to the chain stub because their destination was invalidated.
    pub unlinked: u64,
    /// Lazy-flag records left out of compiled blocks as dead.
    pub flag_records_skipped: u64,
    /// Decodes thrown away because the page was written before the block was registered.
    pub stale_decodes: u64,
    /// Instruction barriers run because another handle wrote code (`Jit::barrier_if_foreign`).
    pub barriers: u64,
}

// Test hooks: each runs once, on the calling thread, with the CPU that is translating. The first
// is the window between `translate` reading the guest's bytes and registering the block; the
// second is between `mark_code` (which found the page already flagged and returned) and the
// read of `SharedJit::invalidations`.
#[cfg(test)]
type TranslateHook = std::cell::RefCell<Option<Box<dyn FnOnce(&mut Cpu)>>>;
#[cfg(test)]
thread_local! {
    pub(crate) static BEFORE_INSTALL: TranslateHook = const { std::cell::RefCell::new(None) };
    pub(crate) static AFTER_MARK: TranslateHook = const { std::cell::RefCell::new(None) };
}

pub(crate) const fn jump_cache_mask() -> u64 {
    (1 << JUMP_CACHE_BITS) - 1
}

/// What `Jit::install` needs from the translating vCPU besides the decoded block: the code page
/// flags, where cross-page targets map (`ResolveTarget`) and `Cpu::ram_base`.
struct InstallContext<'a> {
    flags: &'a CodePages,
    resolve: ResolveTarget<'a>,
    ram_base: u64,
    /// The guest bytes the block decoded, read before the generation the install checks; empty
    /// for a block that straddles a page, which is never persisted.
    guest: &'a [u8],
}

/// What `Jit::install` found.
enum Install {
    Ready(u64),
    /// A page the decode read was written since: decode again.
    Stale,
    /// The segments are full: evict this one, the oldest, then decode again.
    Evict(usize),
    /// No room for another block: flush the buffer, then decode again.
    Full,
}

/// What `State::make_room` found.
enum Room {
    Fits,
    Evict(usize),
    Full,
}

impl SharedJit {
    fn exclusive_loops(&self) -> bool {
        #[cfg(test)]
        {
            self.test_exclusive_loops.load(Ordering::Acquire)
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    fn chain_stubs(&self) -> ChainStubs {
        ChainStubs {
            soft: self.segment_addrs[0].chain,
            #[cfg(host_mmu)]
            direct: biased(self.direct[0].addrs.chain),
        }
    }

    /// The prologue addresses to compile a block with code tag `tag` against in `segment`.
    fn addrs(&self, segment: usize, tag: u64) -> &arch::Addrs {
        #[cfg(host_mmu)]
        if tag & HOST_MMU_CODE_TAG != 0 {
            return &self.direct[segment].addrs;
        }
        let _ = tag;
        &self.segment_addrs[segment]
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // A panic while the lock was held left a consistent table (every step either completes or
        // is not visible), and the vCPU that panicked is gone: carry on.
        #[cfg(not(freestanding))]
        return self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // The freestanding spinlock cannot be poisoned.
        #[cfg(freestanding)]
        match self.state.lock() {
            Ok(guard) => guard,
        }
    }
}

impl State {
    /// Whether the next block fits, moving on to the next segment when this one is used up, or
    /// which segment to evict first when the next one still holds blocks.
    fn make_room(&mut self, shared: &SharedJit) -> Room {
        if self.blocks.len() >= MAX_BLOCKS && self.free_blocks.is_empty() {
            return Room::Full;
        }
        #[cfg(test)]
        if self.blocks.len() - self.free_blocks.len()
            >= shared.test_block_limit.load(Ordering::Relaxed)
        {
            return Room::Full;
        }
        let segment = self.used_bytes / SEGMENT_SIZE;
        let segment_start = segment * SEGMENT_SIZE;
        #[cfg(test)]
        let under_test_limit = self.used_bytes - segment_start - shared.blocks_start
            < shared.test_segment_limit.load(Ordering::Relaxed);
        #[cfg(not(test))]
        let under_test_limit = true;
        if self.used_bytes + CODE_HEADROOM <= segment_start + SEGMENT_SIZE && under_test_limit {
            return Room::Fits;
        }
        let next = (segment + 1) % SEGMENT_COUNT;
        if !self.segment_blocks[next].is_empty() {
            return Room::Evict(next);
        }
        self.used_bytes = next * SEGMENT_SIZE + shared.blocks_start;
        Room::Fits
    }

    /// Throws away the blocks of `segment` and starts filling it again. No generated code may be
    /// running (the caller holds every vCPU outside it): any of it may be in this segment, and
    /// returns into it may be on a vCPU's stack.
    ///
    /// What points into the segment from outside is undone the way `invalidate_page` undoes it
    /// (the slots linked to its blocks go back to the chain stub and wait in `pending`), and
    /// what the segment's own blocks left in the shared tables (their outgoing slots in
    /// `incoming`, `pending` and `unresolved`, their entries in `page_blocks`) is dropped: unlike
    /// an invalidated block's, their code is about to be overwritten, and a later unlink or link
    /// patch through them would write into a new block. Bumping the epoch makes every handle drop
    /// its jump cache and return rings, which may name the evicted blocks and their code, before
    /// it next uses them; that is also what lets their slots be reused.
    fn evict_segment(&mut self, shared: &SharedJit, segment: usize) {
        let start = segment * SEGMENT_SIZE;
        let in_segment = |offset: usize| (start..start + SEGMENT_SIZE).contains(&offset);
        let evicted = core::mem::take(&mut self.segment_blocks[segment]);
        let mut gone = vec![false; self.blocks.len()];
        let _writable = shared.exec_mem.writable();
        for &index in &evicted {
            gone[index as usize] = true;
            shared.valid[index as usize].store(0, Ordering::Release);
            let block = &mut self.blocks[index as usize];
            #[cfg(host_mmu)]
            {
                block.fault_sites = Box::new([]);
            }
            let key = block.key;
            // Its code is gone, so nothing can call `helper_exec` with these any more.
            block._insns = Box::new([]);
            if self.block_map.get(&key) == Some(&index) {
                self.block_map.remove(&key);
            }
            for site in self.incoming.remove(&index).unwrap_or_default() {
                if in_segment(site.exec_offset) {
                    continue;
                }
                let (slot, _) = site.slot_and_entry(&self.blocks[index as usize]);
                shared
                    .exec_mem
                    .write_word(slot + arch::LINK_WORD_OFFSET, arch::unlink_word());
                self.code_writes += 1;
                self.stats.unlinked += 1;
                self.pending.entry(site.destination).or_default().push(site);
            }
        }
        self.incoming.retain(|_, sites| {
            sites.retain(|site| !in_segment(site.exec_offset));
            !sites.is_empty()
        });
        self.pending.retain(|_, sites| {
            sites.retain(|site| !in_segment(site.exec_offset));
            !sites.is_empty()
        });
        self.unresolved.retain(|_, sites| {
            sites.retain(|site| !in_segment(site.slot_offset));
            !sites.is_empty()
        });
        self.page_blocks.retain(|_, indices| {
            indices.retain(|&index| !gone[index as usize]);
            !indices.is_empty()
        });
        self.free_blocks.extend(evicted);
        self.used_bytes = start + shared.blocks_start;
        self.stats.evictions += 1;
        shared.epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Points the slot at `destination`'s block, if the jump reaches. Returns whether it did.
    ///
    /// Not for a site whose block was invalidated while it waited: that hardly ever runs again, and
    /// its slot falls through to the chain stub.
    fn patch_link(
        &mut self,
        shared: &SharedJit,
        site: &LinkedSite,
        destination: u32,
        patches: &mut WordPatches,
    ) -> bool {
        if shared.valid[site.source as usize].load(Ordering::Relaxed) == 0 {
            return false;
        }
        let Some((slot, word)) = self.record_link(shared, site, destination) else {
            return false;
        };
        patches.write(slot + arch::LINK_WORD_OFFSET, word);
        self.code_writes += 1;
        true
    }

    /// Enters the link from `site` to `destination`'s block in the tables and returns the slot and
    /// the word that makes it, for the caller to put there; `None`, with nothing entered, when the
    /// jump does not reach.
    fn record_link(
        &mut self,
        shared: &SharedJit,
        site: &LinkedSite,
        destination: u32,
    ) -> Option<(usize, u32)> {
        let (slot, link_addr) = site.slot_and_entry(&self.blocks[destination as usize]);
        let slot_addr = shared.exec_mem.base() + slot as u64;
        let Some(word) = arch::link_word(slot_addr, link_addr) else {
            self.stats.out_of_reach += 1;
            return None;
        };
        self.incoming
            .entry(destination)
            .or_default()
            .push(site.clone());
        self.stats.linked += 1;
        self.stats.cross_page_linked += site.cross_page as u64;
        Some((slot, word))
    }

    /// Drops every block and rewinds the bump pointer, keeping the prologue. No generated code may
    /// be running (the caller holds every vCPU outside it, or is the only one).
    fn flush(&mut self, shared: &SharedJit) {
        self.block_map.clear();
        self.page_blocks.clear();
        self.code_bytes.clear();
        self.incoming.clear();
        self.pending.clear();
        self.unresolved.clear();
        for flag in &shared.valid[..self.blocks.len()] {
            flag.store(0, Ordering::Release);
        }
        self.blocks.clear();
        self.free_blocks.clear();
        for blocks in &mut self.segment_blocks {
            blocks.clear();
        }
        self.used_bytes = shared.blocks_start;
        self.stats.resets += 1;
        shared.epoch.fetch_add(1, Ordering::AcqRel);
    }
}

impl Jit {
    /// `chaining` lets blocks jump straight to their successor through the jump cache instead of
    /// returning to the run loop between blocks; the lockstep verifier needs one block per
    /// `step_block`, so it passes false.
    #[cfg(test)]
    pub fn new(chaining: bool) -> Option<Jit> {
        Jit::with_code_memory(chaining, None)
    }

    /// `new`, with the code buffer from the embedder's `code_memory` when it gave one.
    pub fn with_code_memory(
        chaining: bool,
        code_memory: Option<&crate::machine::CodeMemoryFn>,
    ) -> Option<Jit> {
        let exec_mem = match code_memory {
            Some(supply) => {
                let exec_mem = ExecMem::from_code_memory(supply(CODE_SIZE)?, CODE_SIZE)?;
                if !crate::sys::runs_code(&exec_mem) {
                    return None;
                }
                exec_mem
            }
            None => {
                if !crate::jit::probe() {
                    return None;
                }
                ExecMem::new(CODE_SIZE)?
            }
        };
        let base = exec_mem.base();
        // Zeroed pages the allocator hands over untouched, so the table costs address space until
        // blocks are made. `AtomicU8` has the layout of `u8`.
        let valid: Box<[AtomicU8]> = unsafe {
            let bytes = vec![0u8; MAX_BLOCKS].into_boxed_slice();
            Box::from_raw(Box::into_raw(bytes) as *mut [AtomicU8])
        };
        let mut segment_addrs = Vec::with_capacity(SEGMENT_COUNT);
        let mut segment_symbols = Vec::with_capacity(SEGMENT_COUNT);
        #[cfg(host_mmu)]
        let mut direct = Vec::with_capacity(SEGMENT_COUNT);
        let mut blocks_start = 0;
        for segment in 0..SEGMENT_COUNT {
            let segment_offset = segment * SEGMENT_SIZE;
            let prologue = arch::prologue(base + segment_offset as u64);
            exec_mem.write_bytes(segment_offset, &prologue.code);
            blocks_start = prologue.code.len().next_multiple_of(HEADER_ALIGN);
            #[cfg(host_mmu)]
            {
                let offset = segment_offset + blocks_start;
                let prologue = arch::direct_prologue(base + offset as u64);
                exec_mem.write_bytes(offset, &prologue.code);
                blocks_start = (blocks_start + prologue.code.len()).next_multiple_of(HEADER_ALIGN);
                direct.push(DirectSegment {
                    addrs: arch::direct_addrs(&prologue, chaining),
                    prologue: base + offset as u64,
                    fault_sites: prologue.fault_sites,
                });
            }
            let addrs = arch::addrs(&prologue, chaining);
            segment_symbols.push(arch::relocation_symbols(&addrs));
            segment_addrs.push(addrs);
        }
        let shared = Arc::new(SharedJit {
            exec_mem,
            enter_trampoline: base,
            segment_addrs,
            #[cfg(host_mmu)]
            direct,
            segment_symbols,
            blocks_start,
            valid,
            epoch: AtomicU64::new(0),
            invalidations: AtomicU64::new(0),
            ordered_memory: AtomicBool::new(false),
            #[cfg(test)]
            test_exclusive_loops: AtomicBool::new(false),
            #[cfg(test)]
            test_block_limit: core::sync::atomic::AtomicUsize::new(usize::MAX),
            #[cfg(test)]
            test_segment_limit: core::sync::atomic::AtomicUsize::new(usize::MAX),
            #[cfg(test)]
            test_install_pause_micros: AtomicU64::new(0),
            state: Mutex::new(State {
                used_bytes: blocks_start,
                blocks: Vec::new(),
                block_map: HashMap::new(),
                page_blocks: HashMap::new(),
                code_bytes: HashMap::new(),
                incoming: HashMap::new(),
                pending: HashMap::new(),
                unresolved: HashMap::new(),
                ram_base: 0,
                code_writes: 0,
                persistent: None,
                segment_blocks: vec![Vec::new(); SEGMENT_COUNT],
                free_blocks: Vec::new(),
                #[cfg(jit_profile)]
                profiles: Vec::new(),
                stats: JitStats::default(),
            }),
        });
        Some(Jit::with_shared(shared))
    }

    fn with_shared(shared: Arc<SharedJit>) -> Jit {
        Jit {
            seen_epoch: shared.epoch.load(Ordering::Acquire),
            // Never equal to `code_writes`: a new handle's first block from the map takes a
            // barrier, whatever its thread's core ran before.
            synced_writes: u64::MAX,
            guest_bytes: Vec::new(),
            decoded: Decoded::default(),
            scratch: Default::default(),
            returns: ReturnRings::new(shared.chain_stubs()),
            shared,
            jump_cache: vec![JumpEntry::default(); 1 << JUMP_CACHE_BITS].into_boxed_slice(),
        }
    }

    /// Empties the return rings (`ReturnRings`).
    pub fn forget_returns(&mut self) {
        self.returns.forget_all(self.shared.chain_stubs());
    }

    /// Empties the return rings of the rips that agree with `linear` above the low `shift` bits.
    pub fn forget_returns_near(&mut self, linear: u64, shift: u32) {
        self.returns.forget(self.shared.chain_stubs(), |rip| {
            rip >> shift == linear >> shift
        });
    }

    /// Another vCPU's handle on the same cache: its blocks, its links, its invalidations; a jump
    /// cache of its own.
    pub fn sibling(&self) -> Jit {
        Jit::with_shared(self.shared.clone())
    }

    /// Blocks compiled before the flag flips would lack the ordering, so they are dropped. That
    /// only ever happens before a second vCPU exists, so nothing is running them.
    pub fn set_ordered_memory(&mut self, on: bool) {
        if self.shared.ordered_memory.swap(on, Ordering::AcqRel) != on {
            let mut state = self.shared.lock();
            if !state.blocks.is_empty() {
                state.flush(&self.shared);
            }
            drop(state);
            self.sync();
        }
    }

    /// Gives the cache a store to reuse compiled blocks from and record them in (`jit/persist.rs`).
    /// Set before the first block: blocks compiled earlier are not recorded.
    pub fn set_persistent_cache(&self, cache: Option<Arc<PersistentCache>>) {
        self.shared.lock().persistent = cache;
    }

    /// Records no more blocks in the persistent cache for the rest of the run: the guest's code
    /// was changed by something other than the guest (a debugger), and that is not code a later
    /// boot should start from.
    pub fn stop_recording(&self) {
        if let Some(cache) = &self.shared.lock().persistent {
            cache.stop_recording();
        }
    }

    /// Test knob (`SharedJit::test_exclusive_loops`); set it before the first block.
    #[cfg(test)]
    pub fn set_exclusive_loops(&self, on: bool) {
        self.shared
            .test_exclusive_loops
            .store(on, Ordering::Release);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn stats(&self) -> JitStats {
        self.shared.lock().stats
    }

    /// Whether a call returning to `rip` is in one of this handle's return rings.
    #[cfg(test)]
    pub fn has_noted_return(&self, rip: u64) -> bool {
        self.returns
            .rings
            .iter()
            .flatten()
            .any(|entry| entry.rip == rip)
    }

    #[cfg(jit_profile)]
    pub fn profile_report(&self) -> String {
        super::profile::report(&self.shared.lock().profiles)
    }

    /// Whether blocks go on to one another without the run loop (`Jit::new`'s `chaining`).
    pub fn chains(&self) -> bool {
        self.shared.segment_addrs[0].chain != 0
    }

    pub fn enter_trampoline(&self) -> u64 {
        self.shared.enter_trampoline
    }

    /// The direct tier's trampoline, for `HostMmu::run`.
    #[cfg(host_mmu)]
    fn direct_trampoline(&self) -> u64 {
        self.shared.direct[0].prologue
    }

    /// Where the direct code at host address `pc`, whose guest access faulted in the VM, has its
    /// slow path. `None` for any other code: such a fault is a bug in the emulator.
    #[cfg(host_mmu)]
    pub fn recovery_for(&self, pc: u64) -> Option<u64> {
        let shared = &*self.shared;
        let offset = pc.checked_sub(shared.exec_mem.base())? as usize;
        if offset >= CODE_SIZE {
            return None;
        }
        let segment = offset / SEGMENT_SIZE;
        if offset % SEGMENT_SIZE < shared.blocks_start {
            let direct = &shared.direct[segment];
            let recovery = recovery_at(&direct.fault_sites, pc.checked_sub(direct.prologue)?)?;
            return Some(direct.prologue + recovery as u64);
        }
        let state = shared.lock();
        // A segment fills upwards, so its blocks are in the order of their addresses.
        let blocks = &state.segment_blocks[segment];
        let after = blocks.partition_point(|&index| state.blocks[index as usize].link_addr <= pc);
        let block = &state.blocks[blocks[after.checked_sub(1)?] as usize];
        let recovery = recovery_at(&block.fault_sites, pc - block.link_addr)?;
        Some(block.link_addr + recovery as u64)
    }

    /// The host memory direct code uses, for `HostMmu::set_regions`, but for the `Cpu`'s own.
    #[cfg(host_mmu)]
    pub(crate) fn vm_regions(&self) -> [(HostMemory, u64, u64); 4] {
        fn whole<T>(memory: HostMemory, items: &[T]) -> (HostMemory, u64, u64) {
            (memory, items.as_ptr() as u64, size_of_val(items) as u64)
        }
        let shared = &*self.shared;
        [
            (HostMemory::Code, shared.exec_mem.base(), CODE_SIZE as u64),
            whole(HostMemory::JumpCache, &self.jump_cache),
            whole(HostMemory::Valid, &shared.valid),
            whole(HostMemory::Returns, &self.returns.rings[..]),
        ]
    }

    /// What the trampoline is given so the chain stub can find this handle's jump cache.
    pub fn jump_cache_base(&self) -> u64 {
        self.jump_cache.as_ptr() as u64
    }

    /// Likewise the validity table, which is the same for every handle but not a constant of the
    /// shared code: a slot costs one load, an address baked into it several instructions.
    pub fn valid_base(&self) -> u64 {
        self.shared.valid.as_ptr() as u64
    }

    /// Clears the jump cache if the buffer was flushed or a segment evicted since it was last
    /// used. Called before anything reads it: it names blocks that are gone.
    pub fn sync(&mut self) {
        // Relaxed: the flush or eviction that bumps it ran with this vCPU parked, which already ordered it.
        let epoch = self.shared.epoch.load(Ordering::Relaxed);
        if epoch != self.seen_epoch {
            self.jump_cache.fill(JumpEntry::default());
            self.forget_returns();
            self.seen_epoch = epoch;
            // The flush rewrote addresses this core may still have fetched the old code of.
            crate::sys::instruction_barrier();
        }
    }

    #[cfg(test)]
    pub fn set_block_limit(&self, limit: usize) {
        self.shared.test_block_limit.store(limit, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn set_segment_limit(&self, bytes: usize) {
        self.shared
            .test_segment_limit
            .store(bytes, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn set_install_pause_micros(&self, micros: u64) {
        self.shared
            .test_install_pause_micros
            .store(micros, Ordering::Relaxed);
    }

    #[cfg(test)]
    fn block_is_valid(&self, index: usize) -> bool {
        self.shared.valid[index].load(Ordering::Acquire) != 0
    }

    #[cfg(test)]
    fn state(&self) -> MutexGuard<'_, State> {
        self.shared.lock()
    }

    #[cfg(test)]
    fn link_state_len(&self) -> (usize, usize) {
        let state = self.shared.lock();
        (
            state.incoming.values().map(Vec::len).sum(),
            state.pending.values().map(Vec::len).sum(),
        )
    }

    /// Called from `Cpu::code_written` when a guest write hits a page that has blocks, by the
    /// vCPU that wrote it (or the one a DMA ran on): the blocks go for every vCPU at once. They
    /// are only marked invalid, not freed: the block that performed the write may still be
    /// running, and `Cpu::block_exit_requested` makes it return before reaching stale code. Other
    /// vCPUs may still run it until they next leave their current block.
    ///
    /// Also clears the page's code flag, under the lock: `install` checks the flag under the same
    /// lock, so a translation that saw the flag set and read the bytes before this write cannot
    /// register its block on a page that no longer makes stores call `code_written` (it would
    /// stay stale for good).
    pub fn invalidate_page(&self, ppn: u64, flags: &CodePages) {
        let shared = &*self.shared;
        let mut state = shared.lock();
        // Bumped even when the page has no blocks yet: a translation of it may be between its
        // read of the bytes and its insert (see `install`).
        shared.invalidations.fetch_add(1, Ordering::AcqRel);
        flags.set(ppn as usize, 0);
        state.code_bytes.remove(&ppn);
        let Some(indices) = state.page_blocks.remove(&ppn) else {
            return;
        };
        // Declared after `state` so it drops first: the scope's flag is shared, but write
        // protection is per thread, and a scope still open when the lock passes to another thread
        // would let that thread's writes skip lifting it (SIGBUS on macOS).
        let mut patches = shared.exec_mem.patches();
        for &index in &indices {
            shared.valid[index as usize].store(0, Ordering::Release);
        }
        for index in indices {
            let key = state.blocks[index as usize].key;
            state.block_map.remove(&key);
            // A direct jump into the block would skip every lookup, so it goes back to
            // falling through to the chain stub, and waits for the block to be translated
            // again. That goes for slots in blocks of this page too: another vCPU, or a `ret` to a
            // landing in one, may yet run it. Slots that lead to other pages' blocks stay patched.
            for site in state.incoming.remove(&index).unwrap_or_default() {
                let (slot, _) = site.slot_and_entry(&state.blocks[index as usize]);
                patches.write(slot + arch::LINK_WORD_OFFSET, arch::unlink_word());
                // Counted as another handle's write even for this one: `invalidate_page` takes
                // `&self` and an extra barrier after an invalidation is cheap.
                state.code_writes += 1;
                state.stats.unlinked += 1;
                // Most links stay within a page, so most of these are in blocks that are gone too:
                // not worth linking again.
                if shared.valid[site.source as usize].load(Ordering::Relaxed) == 0 {
                    continue;
                }
                state
                    .pending
                    .entry(site.destination)
                    .or_default()
                    .push(site);
            }
        }
    }

    /// Whether a store of `len` bytes at physical `pa` leaves every block's bytes alone, so the
    /// page's blocks can stay. Conservative: a page with no byte map (a translation of it not yet
    /// installed, or none ever) or a store past the page's end counts as touching code.
    ///
    /// Only for a machine with one vCPU thread: with threads another vCPU may have read bytes for
    /// a block not yet in the map, and only `invalidate_page` bumps the generation that makes its
    /// `install` retry.
    pub fn write_misses_code(&self, pa: u64, len: usize) -> bool {
        let offset = (pa & PAGE_MASK) as usize;
        if offset + len > PAGE_SIZE as usize {
            return false;
        }
        let state = self.shared.lock();
        state
            .code_bytes
            .get(&(pa >> PAGE_SHIFT))
            .is_some_and(|bytes| !bytes.any(offset, offset + len))
    }

    /// Empties this vCPU's jump cache, so a test can tell a direct link (which needs none) from the
    /// chain stub (which then misses and returns to the run loop).
    #[cfg(test)]
    pub fn clear_jump_cache(&mut self) {
        self.jump_cache.fill(JumpEntry::default());
    }

    /// Drops every block of the whole cache, for tests that need a known state. Nothing may be
    /// running generated code.
    #[cfg(test)]
    pub fn reset(&mut self) {
        let shared = self.shared.clone();
        shared.lock().flush(&shared);
        self.sync();
    }

    /// The block translated for the code at this physical address (with the code tag of the
    /// vCPU's JIT mode ORed in, as everywhere a block is keyed), if any; `rip` only picks the
    /// jump cache slot. A jump cache miss falls back to the block map and refills the slot.
    pub fn lookup(&mut self, rip: u64, phys_addr: u64) -> Option<u64> {
        let slot = &self.jump_cache[jump_cache_hash(rip)];
        if slot.code_addr != 0
            && slot.rip == rip
            && slot.phys_addr == phys_addr
            && self.shared.valid[slot.block as usize].load(Ordering::Relaxed) != 0
        {
            return Some(from_jump_cache(slot.code_addr));
        }
        let mut state = self.shared.lock();
        let index = *state.block_map.get(&(phys_addr, NO_SECOND_PAGE))?;
        let code_addr = state.blocks[index as usize].code_addr;
        self.link_unresolved(&mut state, rip, phys_addr, index);
        // Another vCPU may have written this block (or this handle just linked into it).
        Self::barrier_if_foreign(&mut self.synced_writes, &mut state);
        drop(state);
        self.fill_jump_cache(rip, phys_addr, NO_SECOND_PAGE, code_addr, index);
        Some(code_addr)
    }

    /// Links the cross-page exits waiting for a block at virtual address `rip` (`State::unresolved`)
    /// to block `index`, found or made for it at physical `phys_addr`: the word first, then the
    /// slot, so a vCPU running past them sees the slot taken only with the word that goes with it
    /// (the word is written once, and a `0` word never matches). Not for straddling blocks.
    fn link_unresolved(&self, state: &mut State, rip: u64, phys_addr: u64, index: u32) {
        let tag = phys_addr & CODE_TAG_MASK;
        let Some(sites) = state.unresolved.remove(&(rip, tag)) else {
            return;
        };
        let host_page = state.ram_base + (phys_addr & !PAGE_MASK & !CODE_TAG_MASK);
        let mut patches = self.shared.exec_mem.patches();
        for site in sites {
            self.shared.exec_mem.write_u64(site.word_offset, host_page);
            state.code_writes += 1;
            let linked = LinkedSite {
                source: site.source,
                exec_offset: site.slot_offset,
                destination: phys_addr,
                cross_page: true,
                entry: LinkEntry::Checked,
                unstored_offset: None,
            };
            state.patch_link(&self.shared, &linked, index, &mut patches);
        }
    }

    /// Runs an instruction barrier if another handle wrote code since this one last ran one or
    /// wrote code itself. Under the lock, so `code_writes` and the writes it counts are ordered
    /// before this handle runs any of that code.
    fn barrier_if_foreign(synced_writes: &mut u64, state: &mut State) {
        if state.code_writes != *synced_writes {
            crate::sys::instruction_barrier();
            *synced_writes = state.code_writes;
            state.stats.barriers += 1;
        }
    }

    /// The straddling block cached for `rip`, if its slot is still good: the block is valid and the
    /// page after `rip`'s is still the physical page it was decoded from (the first page's
    /// physical address is already known to match). The chain stubs make the same checks; this
    /// serves the entries that start in the run loop.
    pub fn lookup_straddler(&mut self, cpu: &mut Cpu, rip: u64, phys_addr: u64) -> Option<u64> {
        let slot = &self.jump_cache[jump_cache_hash(rip)];
        if slot.phys_addr != phys_addr | STRADDLER_TAG || slot.rip != rip {
            return None;
        }
        let (code_addr, block) = (from_jump_cache(slot.code_addr), slot.block);
        let index = block & SLOT_BLOCK_MASK;
        if self.shared.valid[index as usize].load(Ordering::Relaxed) == 0 {
            return None;
        }
        let Ok(next_page) = cpu.translate(
            (rip & !PAGE_MASK).wrapping_add(PAGE_SIZE),
            AccessKind::Exec,
            false,
        ) else {
            // Decoding the instruction again meets the same fault and reports it.
            cpu.drop_vmexit_request();
            return None;
        };
        ((next_page >> PAGE_SHIFT) == block >> SLOT_BLOCK_BITS).then_some(code_addr)
    }

    /// Decodes up to `MAX_INSNS` instructions at `rip` (physical `phys_addr`), compiles them and
    /// returns the host address of the block. A block never spans a page boundary, except the
    /// single-instruction block for an instruction that itself straddles one. `rip` must be
    /// `cpu.rip`: that case decodes through `Cpu::fetch_decode`, which reads it. Only the offset
    /// of `rip` in its page matters to the code that comes out (see `BlockKey`).
    ///
    /// Everything that can wait for another vCPU (`mark_code` and `fetch_decode` take the
    /// exclusive section, the page walk reads guest tables) happens before the lock is taken, and
    /// the lock is never held into `Cpu::with_exclusive`: the vCPUs that section waits for may be
    /// waiting for the lock.
    ///
    /// `key_addr` is the physical address with the code tag of the JIT mode to compile for ORed in
    /// (`Cpu::code_tag`, 0 for 64-bit code without a shadow stack).
    ///
    /// An INVLPGB by one of the vCPUs it waits for can map `rip` elsewhere. The block returned is
    /// always that of the page `rip` is in now.
    pub fn translate(
        &mut self,
        cpu: &mut Cpu,
        rip: u64,
        mut key_addr: u64,
    ) -> Result<u64, Exception> {
        let tag = key_addr & CODE_TAG_MASK;
        let mode = JitMode::from_code_tag(tag).code_mode();
        let mut shootdowns = cpu.shootdowns_taken;
        loop {
            if cpu.shootdowns_taken != shootdowns {
                shootdowns = cpu.shootdowns_taken;
                key_addr = cpu.translate(rip, AccessKind::Exec, false)? | tag;
            }
            let phys_addr = key_addr & !CODE_TAG_MASK;
            // Code can only execute from RAM; reported as a not-present fetch fault.
            if !cpu.ram.contains(phys_addr, 1) {
                return Err(cpu.page_fault(rip, AccessKind::Exec, cpu.cpl == 3, false, false));
            }
            // Makes guest stores to this page take the slow path so `code_written` sees them.
            // Before the bytes are read: with threads, a store by another vCPU is then either
            // already in them or sees the flag (`Cpu::mark_code`).
            cpu.mark_code(phys_addr);
            #[cfg(test)]
            if let Some(hook) = AFTER_MARK.with(|hook| hook.borrow_mut().take()) {
                hook(cpu);
            }
            let generation = self.shared.invalidations.load(Ordering::Acquire);
            let cr2 = cpu.cr2;
            let mut decoded = core::mem::take(&mut self.decoded);
            let result = decode_block(cpu, rip, phys_addr, mode, &mut decoded);
            // Also an instruction across two pages was then not read from `phys_addr`: it must
            // not be registered there.
            if cpu.shootdowns_taken != shootdowns {
                cpu.cr2 = cr2;
                cpu.drop_vmexit_request();
                continue;
            }
            result?;
            // The persistent cache's key: the bytes just decoded, copied before the generation
            // check in `install`, which throws the decode away if any of them was written since.
            self.guest_bytes.clear();
            if !decoded.crosses_page {
                let length = decoded.end_rip - (rip & PAGE_MASK);
                let start = phys_addr as usize;
                self.guest_bytes
                    .extend_from_slice(&cpu.ram[start..start + length as usize]);
            }
            let guest_bytes = core::mem::take(&mut self.guest_bytes);
            #[cfg(test)]
            if let Some(hook) = BEFORE_INSTALL.with(|hook| hook.borrow_mut().take()) {
                hook(cpu);
            }
            #[cfg(test)]
            match self
                .shared
                .test_install_pause_micros
                .load(Ordering::Relaxed)
            {
                0 => {}
                micros => std::thread::sleep(std::time::Duration::from_micros(micros)),
            }
            // A cross-page exit is linked to the block its target maps to now, and only runs the
            // link while it still does (see `LinkSite::phys_page`).
            let page = rip & !PAGE_MASK;
            let cpu_view: &Cpu = cpu;
            let resolve = |target: u64| {
                let host_page = cpu_view.exec_tlb_host_page(page.wrapping_add(target))?;
                let phys_page = host_page.wrapping_sub(cpu_view.ram_base);
                cpu_view
                    .ram
                    .contains(phys_page, PAGE_SIZE)
                    .then_some(CrossPageTarget {
                        host_page,
                        phys_page,
                    })
            };
            let installed = self.install(
                &decoded,
                rip,
                key_addr,
                generation,
                InstallContext {
                    flags: &cpu.page_has_code,
                    resolve: &resolve,
                    ram_base: cpu.ram_base,
                    guest: &guest_bytes,
                },
            );
            self.guest_bytes = guest_bytes;
            self.decoded = decoded;
            match installed {
                Install::Ready(code_addr) => return Ok(code_addr),
                Install::Stale => {}
                Install::Evict(segment) => self.evict(cpu, segment),
                Install::Full => self.flush(cpu),
            }
        }
    }

    /// The part of `translate` under the lock: the checks that make the decoded bytes still good,
    /// then compile, write and register the block.
    fn install(
        &mut self,
        decoded: &Decoded,
        rip: u64,
        phys_addr: u64,
        generation: u64,
        machine: InstallContext,
    ) -> Install {
        let InstallContext {
            flags,
            resolve,
            ram_base,
            guest,
        } = machine;
        let shared = self.shared.clone();
        let mut state = shared.lock();
        state.ram_base = ram_base;
        // A write to the page since the bytes were read: its `invalidate_page` may have run
        // before this block existed (so dropped nothing), and the block would outlive it.
        if shared.invalidations.load(Ordering::Acquire) != generation {
            state.stats.stale_decodes += 1;
            return Install::Stale;
        }
        // `invalidate_page` clears a page's flag under this lock, after the write: a flag that is
        // gone means a write the generation check above could not see (it came before this
        // decode started marking, and the flag it cleared was the one `mark_code` found set). The
        // retry flags the page again, which also revokes the writers' TLB tags.
        if decoded
            .pages
            .iter()
            .any(|&page| flags.get(page as usize) == 0)
        {
            state.stats.stale_decodes += 1;
            return Install::Stale;
        }
        self.sync();
        let key = (phys_addr, decoded.second_page);
        // Another vCPU may have translated it since this one missed.
        // Another vCPU may have written the block found below, or code this one is about to
        // link to; afterwards `synced_writes` can follow this handle's own writes.
        Self::barrier_if_foreign(&mut self.synced_writes, &mut state);
        if let Some(&index) = state.block_map.get(&key) {
            let code_addr = state.blocks[index as usize].code_addr;
            if decoded.second_page == NO_SECOND_PAGE {
                self.link_unresolved(&mut state, rip, phys_addr, index);
            }
            self.fill_jump_cache(rip, phys_addr, decoded.second_page, code_addr, index);
            return Install::Ready(code_addr);
        }
        match state.make_room(&shared) {
            Room::Fits => {}
            Room::Evict(segment) => return Install::Evict(segment),
            Room::Full => return Install::Full,
        }
        let Decoded {
            insn_rips, pages, ..
        } = decoded;
        let (end_rip, crosses_page, second_page) =
            (decoded.end_rip, decoded.crosses_page, decoded.second_page);
        let insns: Box<[Insn]> = decoded.insns.as_slice().into();
        let segment = state.used_bytes / SEGMENT_SIZE;
        state.used_bytes = (state.used_bytes + BLOCK_ALIGN - 1) & !(BLOCK_ALIGN - 1);
        let ordered = shared.ordered_memory.load(Ordering::Acquire);
        let exclusive_loops = shared.exclusive_loops();
        let tag = phys_addr & CODE_TAG_MASK;
        let shadow_stack = tag & SHADOW_STACK_CODE_TAG != 0;
        let persist_key = persist::BlockKey {
            flags: (ordered as u8 * persist::FLAG_ORDERED)
                | ((shared.segment_addrs[0].chain != 0) as u8 * persist::FLAG_CHAINING)
                | (exclusive_loops as u8 * persist::FLAG_EXCLUSIVE_LOOPS)
                | (shadow_stack as u8 * persist::FLAG_SHADOW_STACK),
            page_offset: (rip & PAGE_MASK) as u16,
            guest,
        };
        // The persistent cache finds blocks by their bytes alone, which mean something else in
        // another mode: only 64-bit blocks go through it (`docs/plans/42-legacy-jit.md`), and of
        // those not the ones for unmasked floating-point exceptions, which are rare.
        let persists = tag & !SHADOW_STACK_CODE_TAG == 0;
        let host_float = arch::host_float_blocks(tag);
        let persistent = state
            .persistent
            .clone()
            .filter(|_| !crosses_page && persists && !cfg!(jit_profile));
        let base = shared.exec_mem.base();
        let reused = persistent.as_ref().and_then(|cache| {
            // The entry's code was compiled at an address with this remainder (`PLACEMENT_ALIGN`).
            let used_bytes = &mut state.used_bytes;
            let mut place = |placement: u8| {
                while (base + *used_bytes as u64) % persist::PLACEMENT_ALIGN != placement as u64 {
                    *used_bytes += BLOCK_ALIGN;
                }
                base + *used_bytes as u64
            };
            cache.lookup(
                &persist_key,
                &mut place,
                &shared.segment_symbols[segment],
                &insns,
                resolve,
            )
        });
        let code_addr = base + state.used_bytes as u64;
        let mut compiled = match reused {
            Some(compiled) => compiled,
            None => {
                let compiled = arch::compile_block(
                    code_addr,
                    shared.addrs(segment, tag),
                    &insns,
                    insn_rips,
                    end_rip,
                    ordered,
                    exclusive_loops,
                    shadow_stack,
                    host_float,
                    resolve,
                    &mut self.scratch,
                );
                let record = || {
                    persist::Record::from_compiled(
                        &persist_key,
                        insns.len(),
                        code_addr,
                        &compiled,
                        &shared.segment_symbols[segment],
                    )
                };
                #[cfg(test)]
                super::code_digest::record(
                    &compiled.code,
                    &compiled
                        .relocs
                        .iter()
                        .map(|reloc| {
                            let start = reloc.offset as usize;
                            start..start + reloc.encoding.bytes()
                        })
                        // A cross-page link's word is the target's host page.
                        .chain(compiled.links.iter().filter_map(|link| {
                            let start = link.word_offset? as usize;
                            Some(start..start + size_of::<u64>())
                        }))
                        .collect::<Vec<_>>(),
                );
                #[cfg(all(test, host_mmu))]
                let direct = tag & HOST_MMU_CODE_TAG != 0;
                #[cfg(all(test, not(host_mmu)))]
                let direct = false;
                #[cfg(test)]
                if !crosses_page && !direct {
                    check_relocations(
                        &shared,
                        segment,
                        code_addr,
                        &insns,
                        insn_rips,
                        end_rip,
                        (ordered, exclusive_loops, shadow_stack, host_float),
                        resolve,
                        &compiled,
                        record(),
                    );
                }
                #[cfg(all(test, host_mmu, target_arch = "x86_64"))]
                check_direct(
                    &shared,
                    segment,
                    code_addr,
                    &insns,
                    insn_rips,
                    end_rip,
                    (ordered, exclusive_loops, shadow_stack, host_float),
                    resolve,
                );
                if let Some(cache) = &persistent {
                    cache.record(record());
                }
                compiled
            }
        };
        #[cfg(jit_profile)]
        if let Some(mut profile) = compiled.profile.take() {
            profile.guest = guest.to_vec();
            state.profiles.push(profile);
        }
        state.stats.inlined += compiled.inlined as u64;
        state.stats.flag_records_skipped += compiled.flag_records_skipped as u64;
        state.stats.total += insns.len() as u64;
        let block_offset = state.used_bytes;
        let link_addr = code_addr;
        let code_addr = link_addr + compiled.body_offset as u64;
        let block = Block {
            key,
            code_addr,
            link_addr,
            overwrites_flags: super::helpers::flags_dead_before(&insns),
            _insns: insns,
            #[cfg(host_mmu)]
            fault_sites: core::mem::take(&mut compiled.fault_sites).into(),
        };
        let index = match state.free_blocks.pop() {
            Some(index) => {
                state.blocks[index as usize] = block;
                index
            }
            None => {
                state.blocks.push(block);
                state.blocks.len() as u32 - 1
            }
        };
        state.block_map.insert(key, index);
        state.segment_blocks[segment].push(index);
        // A direct jump skips the chain stub's TLB probe and key check. That is sound within a
        // page: the destination is in the page the jumping block was entered through. A cross-page
        // exit probes the TLB itself and takes its slot only when the target page maps to the
        // physical page it was linked for (`LinkSite::phys_page`). A block that straddles a page
        // is never linked, in either direction: it is keyed by a second page that only the
        // translating address space is known to map there.
        //
        // The block's own slots are filled in before its code is written: patching them
        // afterwards would cost an instruction cache flush each.
        if !crosses_page {
            let page_base = phys_addr & !PAGE_MASK & !CODE_TAG_MASK;
            for link in compiled.links.drain(..) {
                if let (Some(word_offset), None) = (link.word_offset, link.phys_page) {
                    let target = (rip & !PAGE_MASK).wrapping_add(link.target_rip);
                    state
                        .unresolved
                        .entry((target, tag))
                        .or_default()
                        .push(UnresolvedSite {
                            source: index,
                            slot_offset: block_offset + link.code_offset as usize,
                            word_offset: block_offset + word_offset as usize,
                        });
                    continue;
                }
                let target_page = link.phys_page.unwrap_or(page_base);
                let destination = target_page | (link.target_rip & PAGE_MASK) | tag;
                let site = LinkedSite {
                    source: index,
                    exec_offset: block_offset + link.code_offset as usize,
                    destination,
                    cross_page: link.word_offset.is_some(),
                    entry: link.entry,
                    unstored_offset: (link.flags_unstored)
                        .map(|offset| block_offset + offset as usize),
                };
                let target = match link.entry {
                    LinkEntry::Loop(_) => Some(index),
                    _ => state.block_map.get(&(destination, NO_SECOND_PAGE)).copied(),
                };
                match target {
                    Some(target) => {
                        if let Some((slot, word)) = state.record_link(&shared, &site, target) {
                            let start = slot - block_offset + arch::LINK_WORD_OFFSET;
                            compiled.code[start..start + size_of::<u32>()]
                                .copy_from_slice(&word.to_le_bytes());
                        }
                    }
                    None => state.pending.entry(destination).or_default().push(site),
                }
            }
        }
        // One lift of write protection for the block and every link patch below; it must drop
        // before `state` releases the lock (see `invalidate_page`).
        let _writable = shared.exec_mem.writable();
        shared.exec_mem.write_bytes(block_offset, &compiled.code);
        state.code_writes += 1;
        state.used_bytes += compiled.code.len();
        // After the code only as a precaution: nobody has the block's address before `install`
        // lets go of the lock it was entered in the tables under.
        shared.valid[index as usize].store(1, Ordering::Release);
        // Only now that the code is there: other vCPUs may be running the slots that wait for it.
        if !crosses_page {
            let mut patches = shared.exec_mem.patches();
            for site in state.pending.remove(&phys_addr).unwrap_or_default() {
                state.patch_link(&shared, &site, index, &mut patches);
            }
            drop(patches);
            self.link_unresolved(&mut state, rip, phys_addr, index);
        }
        // The bytes from the entry to `end_rip`, into the second page for a straddling
        // instruction. A region's gaps (bytes a followed jmp skipped, `blocks::decode_block`) are
        // marked too, which only makes a write to them invalidate the block for nothing.
        let start = (rip & PAGE_MASK) as usize;
        let end = end_rip as usize;
        for (nth, &page) in pages.iter().enumerate() {
            state.page_blocks.entry(page).or_default().push(index);
            let (from, to) = if nth == 0 {
                (start, end.min(PAGE_SIZE as usize))
            } else {
                (
                    0,
                    end.saturating_sub(PAGE_SIZE as usize)
                        .min(PAGE_SIZE as usize),
                )
            };
            state
                .code_bytes
                .entry(page)
                .or_insert_with(|| Box::new([0; PAGE_CODE_WORDS]))
                .mark(from, to);
        }
        state.stats.translated += 1;
        // Everything since the barrier above was this handle's own writing.
        self.synced_writes = state.code_writes;
        self.scratch.reclaim(compiled);
        self.fill_jump_cache(rip, phys_addr, second_page, code_addr, index);
        Install::Ready(code_addr)
    }

    /// A straddling block's slot is tagged (`STRADDLER_TAG`), so it never matches as it is: the
    /// chain stub and `lookup_straddler` take it only after checking the second page too.
    fn fill_jump_cache(
        &mut self,
        rip: u64,
        phys_addr: u64,
        second_page: u64,
        code_addr: u64,
        index: u32,
    ) {
        // The chain stub jumps to it as it is, a direct block's inside the VM.
        #[cfg(host_mmu)]
        let code_addr = if phys_addr & HOST_MMU_CODE_TAG != 0 {
            biased(code_addr)
        } else {
            code_addr
        };
        self.jump_cache[jump_cache_hash(rip)] = if second_page == NO_SECOND_PAGE {
            JumpEntry {
                rip,
                phys_addr,
                code_addr,
                block: index as u64,
            }
        } else {
            JumpEntry {
                rip,
                phys_addr: phys_addr | STRADDLER_TAG,
                code_addr,
                block: index as u64 | (second_page >> PAGE_SHIFT) << SLOT_BLOCK_BITS,
            }
        };
    }

    /// Evicts `segment`, the oldest, for every vCPU, held outside generated code as for `flush`.
    /// Another vCPU may have evicted (or flushed) while this one waited, in which case the
    /// translation just tries again: there may be room now.
    fn evict(&mut self, cpu: &mut Cpu, segment: usize) {
        let shared = self.shared.clone();
        let observed = shared.epoch.load(Ordering::Acquire);
        cpu.with_generated_code_unused(|| {
            let mut state = shared.lock();
            if shared.epoch.load(Ordering::Acquire) == observed {
                state.evict_segment(&shared, segment);
            }
        });
        self.sync();
    }

    /// Flushes the whole cache, which is full, for every vCPU. The others are held outside
    /// generated code (`Cpu::with_generated_code_unused`) while the code is thrown away and overwritten; the
    /// lock is not held while waiting for them.
    fn flush(&mut self, cpu: &mut Cpu) {
        let shared = self.shared.clone();
        let observed = shared.epoch.load(Ordering::Acquire);
        cpu.with_generated_code_unused(|| {
            let mut state = shared.lock();
            // Another vCPU may have flushed while this one waited for its turn.
            if shared.epoch.load(Ordering::Acquire) == observed {
                state.flush(&shared);
            }
        });
        self.sync();
    }
}

/// The host address of a block's entry in the jump cache (`Jit::fill_jump_cache`).
fn from_jump_cache(code_addr: u64) -> u64 {
    #[cfg(host_mmu)]
    let code_addr = unbiased(code_addr);
    code_addr
}

/// Test builds check every translation's relocations (`jit/reloc.rs`): the block is compiled
/// again in another segment with another copy of its instructions, and must come out exactly as
/// its persistent record put there. A lowering that bakes in an address without recording it
/// fails here, in whatever test first compiles it, instead of running a stale address in the
/// next process.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn check_relocations(
    shared: &SharedJit,
    segment: usize,
    code_addr: u64,
    insns: &[Insn],
    insn_rips: &[u64],
    end_rip: u64,
    (ordered, exclusive_loops, shadow_stack, host_float): (bool, bool, bool, bool),
    resolve: ResolveTarget,
    compiled: &CompiledBlock,
    record: Option<persist::Record>,
) {
    let record = record.unwrap_or_else(|| {
        panic!(
            "a block has a relocation to an address `arch::relocation_symbols` does not list: {:?}",
            compiled.relocs
        )
    });
    let other_segment = (segment + 1) % SEGMENT_COUNT;
    let other_addr =
        code_addr - (segment * SEGMENT_SIZE) as u64 + (other_segment * SEGMENT_SIZE) as u64;
    let other_insns: Vec<Insn> = insns.to_vec();
    let expected = arch::compile_block(
        other_addr,
        &shared.segment_addrs[other_segment],
        &other_insns,
        insn_rips,
        end_rip,
        ordered,
        exclusive_loops,
        shadow_stack,
        host_float,
        resolve,
        &mut Default::default(),
    );
    let relocated = record
        .instantiate(
            other_addr,
            &shared.segment_symbols[other_segment],
            &other_insns,
            resolve,
        )
        .expect("a record that cannot be placed in another segment");
    if relocated.code != expected.code {
        let first = relocated
            .code
            .iter()
            .zip(&expected.code)
            .position(|(a, b)| a != b)
            .unwrap_or(relocated.code.len().min(expected.code.len()));
        panic!(
            "a block's code depends on an address it does not record as a relocation: first \
             difference at byte {first} of {} (relocations {:?})",
            expected.code.len(),
            compiled.relocs
        );
    }
    assert_eq!(relocated.body_offset, expected.body_offset);
    assert_eq!(relocated.links.len(), expected.links.len());
}

/// Test builds compile every block for the direct tier too, whatever it runs on, and prove that the
/// guest cannot get at the library's memory with it (`emit_x64::direct_check`). But for blocks with a
/// shadow stack, whose accesses have no direct form: `Cpu::runs_direct` keeps them out of the VM.
#[cfg(all(test, host_mmu, target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn check_direct(
    shared: &SharedJit,
    segment: usize,
    code_addr: u64,
    insns: &[Insn],
    insn_rips: &[u64],
    end_rip: u64,
    (ordered, exclusive_loops, shadow_stack, host_float): (bool, bool, bool, bool),
    resolve: ResolveTarget,
) {
    if shadow_stack {
        return;
    }
    let addrs = &shared.direct[segment].addrs;
    let compiled = arch::compile_block(
        code_addr,
        addrs,
        insns,
        insn_rips,
        end_rip,
        ordered,
        exclusive_loops,
        shadow_stack,
        host_float,
        resolve,
        &mut Default::default(),
    );
    // The tests translate the same few blocks over and over.
    static CHECKED: std::sync::Mutex<std::collections::BTreeSet<u64>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut code = compiled.code.clone();
    for reloc in &compiled.relocs {
        code[reloc.offset as usize..][..reloc.encoding.bytes()].fill(0);
    }
    // What the checker goes by and the code does not show.
    let links = compiled.links.iter().filter_map(|link| match link.entry {
        LinkEntry::Loop(target) => Some([link.code_offset, target, 0]),
        LinkEntry::Checked | LinkEntry::Body => None,
    });
    let sites = compiled.fault_sites.iter();
    let sites = sites.map(|site| [site.start, site.end, site.recovery]);
    let beside_the_code: Vec<_> = links.chain(sites).collect();
    let digest = {
        use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
        BuildHasherDefault::<DefaultHasher>::default().hash_one((&code, beside_the_code))
    };
    let checked = || {
        CHECKED
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    };
    if checked().contains(&digest) {
        return;
    }
    let block = super::emit_x64::direct_check::Block {
        addr: code_addr,
        compiled: &compiled,
        insns,
        addrs,
    };
    super::emit_x64::direct_check::check(&block);
    checked().insert(digest);
}

impl Cpu {
    /// Makes `tag` (`Cpu::code_tag`) the one whose blocks the chain stub looks for, and selects
    /// the return ring for them and the privilege level: call it whenever either changed, and
    /// before running blocks on another vCPU than the last (`step_block` always does).
    pub(crate) fn set_code_tag(&mut self, tag: u64) {
        self.chain_phys_bias = self.ram_base.wrapping_sub(tag);
        if let Some(jit) = &mut self.jit {
            let made_for = ReturnsMadeFor {
                code_tag: tag & !RING_CODE_TAGS,
                vcpu: self.cpu_index,
            };
            if jit.returns.made_for != made_for {
                jit.forget_returns();
                jit.returns.made_for = made_for;
            }
            let mut ring = 0;
            if self.cpl == USER_CPL {
                ring |= RETURN_RING_USER;
            }
            if tag & SHADOW_STACK_CODE_TAG != 0 {
                ring |= RETURN_RING_SHADOW_STACK;
            }
            #[cfg(host_mmu)]
            if tag & HOST_MMU_CODE_TAG != 0 {
                ring |= RETURN_RING_DIRECT;
            }
            self.return_ring = jit.returns.select(ring);
        }
        #[cfg(host_mmu)]
        if tag & HOST_MMU_CODE_TAG != 0 {
            self.return_ring = biased(self.return_ring);
            self.host_mmu_follow_cpl();
        }
        self.jit_code_tag = tag;
    }

    /// Runs one block (or, on a miss, translates then runs it) starting at `self.rip`.
    ///
    /// The block is entered through the prologue trampoline as
    /// `extern "C" fn(cpu: *mut Cpu, block: u64) -> u64`. The trampoline pins the `Cpu` and TLB
    /// base registers, saves the callee-saved registers and jumps to `block`. The return value
    /// is built by the exit stubs in `arch::prologue` (`arch_a64.rs`, `arch_x64.rs`), which the
    /// code from `jit/emit.rs` / `jit/emit_x64.rs` jumps to:
    ///
    /// - `r >> helpers::EXIT_COUNT_SHIFT`: instructions fully retired by the block.
    /// - `r & helpers::EXIT_STATUS_MASK`: `STATUS_EXCEPTION` if a helper stored an exception in
    ///   `self.pending`, otherwise 0 or `STATUS_EXIT_REQUESTED` (both mean success).
    ///
    /// `Cpu::run` has already added 1 to `icount` for the first instruction (the interpreter
    /// counts an instruction before executing it, so a faulting one is counted too). The updates
    /// below make the total identical to what the interpreter would produce: `done` on success,
    /// `done + 1` on an exception. `Cpu::run_verify` relies on `last_block_insns` to replay the
    /// same number of instructions in the interpreter.
    pub fn step_block(&mut self) -> Result<(), Exception> {
        let rip = self.rip;
        // Linear and physical addresses are the same thing as `rip` only in flat code, which is
        // all the JIT compiles (`Cpu::jit_mode`; the run loop asked `uses_jit`).
        let tag = self.code_tag();
        #[cfg(host_mmu)]
        let tag = self.prepare_tier(tag);
        let phys_addr = self.translate(rip, AccessKind::Exec, false)? | tag;
        self.set_code_tag(tag);
        // `translate` needs `&mut Cpu`, hence the take. The Jit is put back before the block runs
        // because stores inside it reach `Cpu::code_written`, which needs `self.jit` to invalidate.
        let mut jit = self.jit.take().unwrap();
        // Another vCPU may have flushed the buffer or evicted a segment since this one last ran a
        // block.
        jit.sync();
        let cached = match jit.lookup_straddler(self, rip, phys_addr) {
            Some(code) => Some(code),
            None => jit.lookup(rip, phys_addr),
        };
        let code = match cached {
            Some(code) => Ok(code),
            None => jit.translate(self, rip, phys_addr),
        };
        #[cfg(host_mmu)]
        let direct = (tag & HOST_MMU_CODE_TAG != 0).then(|| jit.direct_trampoline());
        let enter = jit.enter_trampoline();
        let (jump_cache, valid) = (jit.jump_cache_base(), jit.valid_base());
        self.jit = Some(jit);
        if core::mem::take(&mut self.returns_outdated) {
            self.forget_returns();
        }
        let code = code?;
        self.shadow_stack_on = self.shadow_stack_active();
        let run_block: extern "C" fn(*mut Cpu, u64, u64, u64) -> u64 =
            unsafe { core::mem::transmute(enter as usize) };
        super::transitions::count(self, super::transitions::Transition::RunLoopEntry);
        #[cfg(host_mmu)]
        let (cr3, icount) = (self.cr3, self.icount);
        self.in_generated_code = true;
        #[cfg(host_mmu)]
        let exit_code = match direct {
            Some(trampoline) => {
                let entry = host_mmu::Entry {
                    trampoline,
                    code,
                    jump_cache,
                    valid,
                };
                // `prepare_tier` made the VM and set its regions, and `self` is not used until it
                // returns.
                match unsafe { HostMmu::run(self as *mut Cpu, &entry) } {
                    Ok(exit_code) => exit_code,
                    Err(why) => {
                        self.in_generated_code = false;
                        return Err(self.host_mmu_failed(&why));
                    }
                }
            }
            None => run_block(self as *mut Cpu, code, jump_cache, valid),
        };
        #[cfg(not(host_mmu))]
        let exit_code = run_block(self as *mut Cpu, code, jump_cache, valid);
        self.in_generated_code = false;
        helpers::check_host_float_mode(self);
        let done = exit_code >> helpers::EXIT_COUNT_SHIFT;
        // Blocks compiled without chaining count the instructions their internal branches skip.
        self.last_block_insns = done - core::mem::take(&mut self.region_skipped);
        // Set by the emitted code before rdtsc / port I/O at block index k > 0: it already added
        // k to `icount` so the instruction reads the exact time, and it must not be added twice.
        let prepaid_icount = core::mem::take(&mut self.prepaid_icount);
        self.block_exit_requested = false;
        // `icount` may be below zero here, wrapped, on a CPU that has run less than a block: a
        // jump inside a block took what it skipped off it, and this adds the whole block. The sum
        // is right. `prepaid_icount` is the index of an instruction that ran, so never more than
        // what is counted here.
        let result = match exit_code & helpers::EXIT_STATUS_MASK {
            helpers::STATUS_EXCEPTION => {
                self.icount = self.icount.wrapping_add(done - prepaid_icount);
                let exception = self.pending.take().expect("pending exception");
                Err(self.block_fault(exception))
            }
            _ => {
                self.icount = self
                    .icount
                    .wrapping_add(done.saturating_sub(1) - prepaid_icount);
                Ok(())
            }
        };
        #[cfg(host_mmu)]
        if direct.is_some() {
            self.count_direct_run(cr3, icount);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    //! Block cache, jump cache, invalidation, code-buffer management and `Cpu::step_block`
    //! accounting, tested against real translated blocks.

    use super::*;
    use crate::cpu::decode;
    use crate::cpu::exception::Exception;
    use crate::jit::blocks::MAX_INSNS;
    use crate::jit::serialize_jit_tests;
    use crate::testkit::*;

    const PAGE_BYTES_FOR_TESTS: u64 = PAGE_SIZE;
    /// Page offset of the snippet in the harness (`CODE_BASE` is page-aligned plus this).
    const SNIPPET_PAGE_OFFSET: u64 = CODE_BASE & PAGE_MASK;

    // add rax, rcx; hlt
    const ADD_THEN_HLT: [u8; 4] = [0x48, 0x01, 0xc8, 0xf4];
    // add rax, rcx; jmp 1f; 1: hlt
    const ADD_THEN_JMP_NEXT: [u8; 6] = [0x48, 0x01, 0xc8, 0xeb, 0x00, 0xf4];
    // add rax, rcx; add rax, rcx; ud2
    const ADD_THEN_UD2: [u8; 8] = [0x48, 0x01, 0xc8, 0x48, 0x01, 0xc8, 0x0f, 0x0b];
    // mov eax, 0x11223344
    const MOV_EAX_IMM32: [u8; 5] = [0xb8, 0x44, 0x33, 0x22, 0x11];
    // mov rax, [rbx + rcx*8 + 0x12345]
    const MOV_RAX_FROM_INDEXED_MEMORY: [u8; 8] = [0x48, 0x8b, 0x84, 0xcb, 0x45, 0x23, 0x01, 0x00];
    // nop
    const NOP: u8 = 0x90;
    // ud2-free invalid opcode (push es is not valid in 64-bit mode)
    const INVALID_OPCODE: [u8; 1] = [0x06];

    fn cpu_running(code: &[u8]) -> Cpu {
        Harness::new(code).cpu
    }

    fn new_jit() -> Jit {
        Jit::new(true).expect("the host has a JIT")
    }

    /// For tests of one block's accounting: the block returns to the caller instead of chaining on.
    fn new_unchained_jit() -> Jit {
        Jit::new(false).expect("the host has a JIT")
    }

    /// A compiled block's instructions, without the literals after them: those are heap addresses,
    /// which differ between runs and now and then have the bits of the instruction a test counts.
    #[cfg(target_arch = "aarch64")]
    fn instructions(compiled: &CompiledBlock) -> Vec<u32> {
        let (words, _) = compiled.code.as_chunks::<4>();
        words[..compiled.instruction_words]
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }

    /// Translates the block at `CODE_BASE` (identity-mapped, so physical == linear).
    fn translate_at_code_base(jit: &mut Jit, cpu: &mut Cpu) -> u64 {
        jit.translate(cpu, CODE_BASE, CODE_BASE)
            .expect("translation succeeds")
    }

    fn nops(count: usize) -> Vec<u8> {
        vec![NOP; count]
    }

    #[test]
    fn a_new_jit_places_its_first_block_after_an_aligned_prologue() {
        let _guard = serialize_jit_tests();
        let jit = new_jit();
        assert_eq!(jit.enter_trampoline(), jit.shared.exec_mem.base());
        assert_eq!(jit.state().used_bytes, jit.shared.blocks_start);
        assert_eq!(jit.shared.blocks_start % HEADER_ALIGN, 0);
        assert!(jit.shared.blocks_start > 0);
        assert!(jit.state().blocks.is_empty());
        assert!(jit.jump_cache.iter().all(|slot| slot.code_addr == 0));
        assert_eq!(jit.stats(), JitStats::default());
    }

    // aarch64 `b` reaches +-128 MiB from a block back to the stubs at the start of its segment.
    const _: () = assert!(SEGMENT_SIZE <= 128 << 20);
    const _: () = assert!(CODE_HEADROOM < SEGMENT_SIZE);

    #[test]
    fn lookup_misses_before_translation_and_hits_afterwards() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), None);
        let code = translate_at_code_base(&mut jit, &mut cpu);
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), Some(code));
        assert_eq!(jit.stats().translated, 1);
    }

    #[test]
    fn translated_blocks_are_aligned_and_do_not_overlap() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&[&ADD_THEN_JMP_NEXT[..], &nops(8)[..]].concat());
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        jit.translate(&mut cpu, CODE_BASE + 5, CODE_BASE + 5)
            .unwrap();
        let first = jit.state().blocks[0].link_addr;
        let second = jit.state().blocks[1].link_addr;
        assert_eq!(first % BLOCK_ALIGN as u64, 0);
        assert_eq!(second % BLOCK_ALIGN as u64, 0);
        assert!(first >= jit.shared.exec_mem.base() + jit.shared.blocks_start as u64);
        assert!(second > first);
        assert!(second < jit.shared.exec_mem.base() + jit.state().used_bytes as u64);
    }

    #[test]
    fn lookup_requires_the_same_physical_address() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        assert!(jit.lookup(CODE_BASE, CODE_BASE).is_some());
        assert_eq!(
            jit.lookup(CODE_BASE, CODE_BASE + PAGE_BYTES_FOR_TESTS),
            None,
            "the same virtual address mapped to another page is another block"
        );
    }

    #[test]
    fn lookup_finds_the_block_at_any_virtual_alias_of_its_physical_address() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        let code = translate_at_code_base(&mut jit, &mut cpu);
        // ASLR maps the same physical page at another virtual address in every process: one
        // translation serves all of them.
        let alias = CODE_BASE ^ (1 << 40);
        assert_eq!(jit.lookup(alias, CODE_BASE), Some(code));
        assert_eq!(jit.stats().translated, 1);
        // The alias now has its own jump cache slot, so the first mapping still hits its own.
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), Some(code));
    }

    #[test]
    fn jump_cache_hash_stays_in_range_and_folds_in_the_high_bits() {
        let _guard = serialize_jit_tests();
        for rip in [0, 1, CODE_BASE, u64::MAX, 0xffff_ffff_8000_0000, 1 << 63] {
            assert!(jump_cache_hash(rip) < 1 << JUMP_CACHE_BITS, "{rip:#x}");
        }
        // The bits above the cache index take part, so a rip one 64 KiB away does not alias.
        assert_ne!(
            jump_cache_hash(0x1000),
            jump_cache_hash(0x1000 + (1 << JUMP_CACHE_BITS))
        );
        // A deliberate collision: flipping bit 0 and bit 16 cancels out in `rip ^ (rip >> 16)`.
        assert_eq!(
            jump_cache_hash(CODE_BASE),
            jump_cache_hash(CODE_BASE ^ (1 << 16) ^ 1)
        );
    }

    #[test]
    fn a_colliding_rip_evicts_the_older_block_from_the_jump_cache_but_not_from_the_block_map() {
        let _guard = serialize_jit_tests();
        let colliding_rip = CODE_BASE ^ (1 << 16) ^ 1;
        assert_eq!(jump_cache_hash(colliding_rip), jump_cache_hash(CODE_BASE));
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        let first = translate_at_code_base(&mut jit, &mut cpu);
        let second = jit
            .translate(&mut cpu, colliding_rip, colliding_rip)
            .unwrap();
        assert_ne!(first, second);
        assert_eq!(
            jit.jump_cache[jump_cache_hash(CODE_BASE)].code_addr,
            second,
            "the slot belongs to the newer block"
        );
        // The older block is still found, and found again as the slot's owner, without
        // translating a second copy of it.
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), Some(first));
        assert_eq!(jit.jump_cache[jump_cache_hash(CODE_BASE)].code_addr, first);
        assert_eq!(jit.lookup(colliding_rip, colliding_rip), Some(second));
        assert_eq!(jit.state().blocks.len(), 2);
        assert_eq!(jit.stats().translated, 2);
    }

    #[test]
    fn only_a_store_onto_a_blocks_bytes_counts_as_touching_its_code() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let block_end = CODE_BASE + ADD_THEN_HLT.len() as u64;
        assert!(jit.write_misses_code(CODE_BASE + 0x800, 4));
        assert!(jit.write_misses_code(block_end, 8));
        assert!(!jit.write_misses_code(CODE_BASE, 1));
        assert!(!jit.write_misses_code(block_end - 1, 1));
        assert!(
            !jit.write_misses_code(CODE_BASE - 2, 4),
            "overlaps the first byte"
        );
        let page_end = (CODE_BASE | PAGE_MASK) + 1;
        assert!(
            !jit.write_misses_code(page_end - 2, 4),
            "runs into the next page"
        );
        assert!(
            !jit.write_misses_code(page_end + 0x800, 4),
            "a page with no blocks"
        );
        jit.invalidate_page(CODE_BASE >> PAGE_SHIFT, &cpu.page_has_code);
        assert!(
            !jit.write_misses_code(CODE_BASE + 0x800, 4),
            "the byte map goes with the page's blocks"
        );
    }

    #[test]
    fn a_store_next_to_a_block_keeps_it_and_one_onto_it_drops_it() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        cpu.jit = Some(Box::new(jit));
        let page = (CODE_BASE >> PAGE_SHIFT) as usize;
        let generation = cpu.decode_cache_generation;
        cpu.write(CODE_BASE + 0x800, 4, 0x1234_5678).unwrap();
        assert_eq!(cpu.page_has_code[page], 1, "the page keeps its code flag");
        assert!(!cpu.block_exit_requested);
        assert!(
            cpu.jit
                .as_ref()
                .unwrap()
                .state()
                .page_blocks
                .contains_key(&(page as u64))
        );
        assert_eq!(
            cpu.decode_cache_generation,
            generation + 1,
            "the interpreter's decode cache has no byte map, so it still goes"
        );
        cpu.write(CODE_BASE + 1, 1, 0x29).unwrap();
        assert_eq!(cpu.page_has_code[page], 0);
        assert!(cpu.block_exit_requested);
        assert!(
            !cpu.jit
                .as_ref()
                .unwrap()
                .state()
                .page_blocks
                .contains_key(&(page as u64))
        );
    }

    #[test]
    fn invalidating_a_page_drops_its_blocks_but_keeps_their_slots() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let page = CODE_BASE >> PAGE_SHIFT;
        assert!(jit.state().page_blocks.contains_key(&page));
        jit.invalidate_page(page, &cpu.page_has_code);
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), None);
        assert!(!jit.block_is_valid(0));
        assert_eq!(
            jit.state().blocks.len(),
            1,
            "indices held elsewhere stay valid"
        );
        assert!(!jit.state().page_blocks.contains_key(&page));
    }

    #[test]
    fn invalidating_an_unrelated_page_changes_nothing() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        let code = translate_at_code_base(&mut jit, &mut cpu);
        jit.invalidate_page((CODE_BASE >> PAGE_SHIFT) + 1, &cpu.page_has_code);
        jit.invalidate_page(0, &cpu.page_has_code);
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), Some(code));
        assert!(jit.block_is_valid(0));
    }

    #[test]
    fn invalidating_a_page_twice_is_harmless() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let page = CODE_BASE >> PAGE_SHIFT;
        jit.invalidate_page(page, &cpu.page_has_code);
        jit.invalidate_page(page, &cpu.page_has_code);
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), None);
    }

    #[test]
    fn a_block_translated_after_invalidation_is_valid_again() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        jit.invalidate_page(CODE_BASE >> PAGE_SHIFT, &cpu.page_has_code);
        let code = translate_at_code_base(&mut jit, &mut cpu);
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), Some(code));
        assert_eq!(jit.stats().translated, 2);
    }

    #[test]
    fn translating_marks_the_page_so_stores_to_it_reach_code_written() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        let page = (CODE_BASE >> PAGE_SHIFT) as usize;
        assert_eq!(cpu.page_has_code[page], 0);
        translate_at_code_base(&mut jit, &mut cpu);
        assert_ne!(cpu.page_has_code[page], 0);
    }

    #[test]
    fn a_block_includes_its_terminator_and_stops_there() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&[&ADD_THEN_JMP_NEXT[..], &nops(8)[..]].concat());
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        assert_eq!(
            jit.state().blocks[0]._insns.len(),
            2,
            "add and the jmp that ends the block"
        );
        assert_eq!(jit.stats().total, 2);
    }

    #[test]
    fn a_block_holds_at_most_max_insns_instructions() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&nops(MAX_INSNS * 2 + 5));
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        assert_eq!(jit.state().blocks[0]._insns.len(), MAX_INSNS);
        let next_rip = CODE_BASE + MAX_INSNS as u64;
        jit.translate(&mut cpu, next_rip, next_rip).unwrap();
        assert_eq!(jit.state().blocks[1]._insns.len(), MAX_INSNS);
        jit.translate(
            &mut cpu,
            next_rip + MAX_INSNS as u64,
            next_rip + MAX_INSNS as u64,
        )
        .unwrap();
        // The five remaining nops are followed by zero bytes, which decode as `add [rax], al`.
        let third = &jit.state().blocks[2]._insns;
        assert!(third[..5].iter().all(|insn| insn.op == NOP as u16));
        assert_eq!(third[5].op, 0x00);
    }

    #[test]
    fn a_block_stops_at_the_end_of_its_page() {
        let _guard = serialize_jit_tests();
        let bytes_to_page_end = (PAGE_SIZE - SNIPPET_PAGE_OFFSET) as usize;
        let mut cpu = cpu_running(&nops(bytes_to_page_end + 10));
        let mut jit = new_jit();
        let page_end_rip = CODE_BASE + bytes_to_page_end as u64 - 3;
        jit.translate(&mut cpu, page_end_rip, page_end_rip).unwrap();
        assert_eq!(
            jit.state().blocks[0]._insns.len(),
            3,
            "three nops fit before the boundary"
        );
        assert_eq!(
            jit.state().page_blocks.len(),
            1,
            "and only the first page is involved"
        );
    }

    #[test]
    fn an_instruction_straddling_a_page_is_a_block_of_its_own_listed_under_both_pages() {
        let _guard = serialize_jit_tests();
        let straddle_start = PAGE_SIZE - 2;
        let padding = (straddle_start - SNIPPET_PAGE_OFFSET) as usize;
        let code = [&nops(padding)[..], &MOV_EAX_IMM32[..]].concat();
        let mut cpu = cpu_running(&code);
        let mut jit = new_jit();
        let rip = CODE_BASE + padding as u64;
        // The straddling case decodes through `Cpu::fetch_decode`, which reads `cpu.rip`.
        cpu.rip = rip;
        jit.translate(&mut cpu, rip, rip).unwrap();
        assert_eq!(jit.state().blocks[0]._insns.len(), 1);
        assert_eq!(
            jit.state().blocks[0]._insns[0].len,
            MOV_EAX_IMM32.len() as u8
        );
        let first_page = rip >> PAGE_SHIFT;
        assert!(jit.state().page_blocks.contains_key(&first_page));
        assert!(jit.state().page_blocks.contains_key(&(first_page + 1)));
        assert!(
            cpu.page_has_code[first_page as usize + 1] != 0,
            "stores to the second page must invalidate it too"
        );
        jit.invalidate_page(first_page + 1, &cpu.page_has_code);
        assert_eq!(
            jit.lookup(rip, rip),
            None,
            "invalidating either page kills the block"
        );
    }

    const STRADDLER_VIRTUAL_PAGE: u64 = 0x0000_2000_0000_0000;

    /// `mov eax, 0x11223344` split over two virtual pages, with the first two bytes at the end of
    /// physical page `first` and the rest at the start of `second`. Returns the CPU, its page
    /// tables and the rip of the instruction.
    fn cpu_with_a_straddling_instruction(
        first: u64,
        second: u64,
    ) -> (Cpu, crate::cpu::test_support::PageTables, u64) {
        use crate::cpu::test_support::{PTE_PRESENT_WRITABLE_USER, PageTables};
        let mut cpu = cpu_running(&[HLT]);
        let mut tables = PageTables::new(&mut cpu);
        tables.map_4k(
            &mut cpu,
            STRADDLER_VIRTUAL_PAGE,
            first,
            PTE_PRESENT_WRITABLE_USER,
        );
        tables.map_4k(
            &mut cpu,
            STRADDLER_VIRTUAL_PAGE + PAGE_SIZE,
            second,
            PTE_PRESENT_WRITABLE_USER,
        );
        let start = first + PAGE_SIZE - 2;
        cpu.ram[start as usize..][..2].copy_from_slice(&MOV_EAX_IMM32[..2]);
        cpu.ram[second as usize..][..3].copy_from_slice(&MOV_EAX_IMM32[2..]);
        let rip = STRADDLER_VIRTUAL_PAGE + PAGE_SIZE - 2;
        cpu.rip = rip;
        (cpu, tables, rip)
    }

    #[test]
    fn a_straddling_block_is_cached_for_the_vcpu_but_only_lookup_straddler_returns_it() {
        let _guard = serialize_jit_tests();
        let (first, second) = (SCRATCH, SCRATCH + 2 * PAGE_SIZE);
        let (mut cpu, _tables, rip) = cpu_with_a_straddling_instruction(first, second);
        let phys = first + PAGE_SIZE - 2;
        let mut jit = new_jit();
        let code = jit.translate(&mut cpu, rip, phys).unwrap();
        assert_eq!(
            jit.lookup(rip, phys),
            None,
            "its slot is tagged: an exact comparison never matches"
        );
        assert_eq!(jit.lookup_straddler(&mut cpu, rip, phys), Some(code));
        assert_eq!(jit.stats().translated, 1);
    }

    #[test]
    fn a_straddling_block_is_not_reused_when_the_next_page_is_mapped_elsewhere() {
        use crate::cpu::test_support::PTE_PRESENT_WRITABLE_USER;
        let _guard = serialize_jit_tests();
        let (first, second, elsewhere) =
            (SCRATCH, SCRATCH + 2 * PAGE_SIZE, SCRATCH + 3 * PAGE_SIZE);
        let (mut cpu, mut tables, rip) = cpu_with_a_straddling_instruction(first, second);
        let phys = first + PAGE_SIZE - 2;
        let mut jit = new_jit();
        let code = jit.translate(&mut cpu, rip, phys).unwrap();
        // Another address space, or a remap: the same first page, with a different page after it
        // whose bytes make a different instruction.
        let mut remapped = MOV_EAX_IMM32;
        remapped[4] = 0x99;
        cpu.ram[elsewhere as usize..][..3].copy_from_slice(&remapped[2..]);
        tables.map_4k(
            &mut cpu,
            STRADDLER_VIRTUAL_PAGE + PAGE_SIZE,
            elsewhere,
            PTE_PRESENT_WRITABLE_USER,
        );
        cpu.flush_tlb();
        assert_eq!(jit.lookup_straddler(&mut cpu, rip, phys), None);
        let other = jit.translate(&mut cpu, rip, phys).unwrap();
        assert_ne!(other, code);
        assert_eq!(jit.stats().translated, 2);
        assert_eq!(
            jit.state().blocks[1]._insns[0].imm,
            0x9922_3344u32 as i32 as i64,
            "decoded from the page that is mapped now"
        );
    }

    /// Where `l: sub ecx, <imm>` starts: its last byte, the immediate, is the first byte of the
    /// next page, followed by `jnz l; hlt`.
    const STRADDLING_LOOP: u64 = STRADDLER_VIRTUAL_PAGE + PAGE_SIZE - 2;
    /// The `jnz l` after it.
    const STRADDLING_LOOP_JNZ: u64 = STRADDLER_VIRTUAL_PAGE + PAGE_SIZE + 1;

    /// Writes the second-page half of the loop (`<imm>; jnz l; hlt`) at physical `page`.
    fn write_loop_tail(harness: &mut Harness, page: u64, decrement: u8) {
        // jnz rel8 back to the sub: from the end of the jnz (page + 3) to page - 2
        harness.write(page, &[decrement, 0x75, 0xfb, 0xf4]);
    }

    /// A harness whose code is that loop, decrementing by 1, over two virtual pages mapped to
    /// physical `first` and `second`.
    fn harness_with_a_straddling_loop(
        first: u64,
        second: u64,
    ) -> (Harness, crate::cpu::test_support::PageTables) {
        use crate::cpu::test_support::{PTE_PRESENT_WRITABLE_USER, PageTables};
        let mut harness = Harness::new(&[0xf4]);
        assert!(harness.enable_jit());
        let mut tables = PageTables::new(&mut harness.cpu);
        for (page, phys) in [(0, first), (PAGE_SIZE, second)] {
            tables.map_4k(
                &mut harness.cpu,
                STRADDLER_VIRTUAL_PAGE + page,
                phys,
                PTE_PRESENT_WRITABLE_USER,
            );
        }
        // sub ecx, imm8 is 83 e9 ib
        harness.write(first + PAGE_SIZE - 2, &[0x83, 0xe9]);
        write_loop_tail(&mut harness, second, 1);
        harness.cpu.rip = STRADDLING_LOOP;
        (harness, tables)
    }

    /// Calls `step_block` the way `Cpu::run` does until the guest halts or `budget` instructions
    /// ran; returns the number of calls.
    fn step_block_calls_until(harness: &mut Harness, budget: u64) -> u64 {
        let start = harness.cpu.icount;
        harness.cpu.next_event = start + budget;
        let mut calls = 0;
        while !harness.cpu.halted && harness.cpu.icount - start < budget {
            harness.cpu.interrupt_shadow = false;
            harness.cpu.icount += 1;
            harness.cpu.step_block().unwrap();
            calls += 1;
        }
        calls
    }

    #[test]
    fn the_chain_stub_enters_a_straddling_block_whose_second_page_is_unchanged() {
        let (mut harness, _tables) =
            harness_with_a_straddling_loop(SCRATCH, SCRATCH + 2 * PAGE_SIZE);
        harness.cpu.gpr[1] = 100;
        let calls = step_block_calls_until(&mut harness, 10_000);
        assert!(harness.cpu.halted);
        assert_eq!(harness.cpu.gpr[1], 0);
        // sub, jnz per iteration, then hlt
        assert_eq!(harness.cpu.icount, 201);
        // Each block's first visit goes back to the run loop to be translated; after that the
        // jnz's exit to the straddler goes through the stub, not the run loop.
        assert!(calls < 10, "{calls} calls");
    }

    #[test]
    fn the_chain_stub_does_not_enter_a_straddler_whose_second_page_moved() {
        use crate::cpu::test_support::PTE_PRESENT_WRITABLE_USER;
        let (first, second, elsewhere) =
            (SCRATCH, SCRATCH + 2 * PAGE_SIZE, SCRATCH + 3 * PAGE_SIZE);
        let (mut harness, mut tables) = harness_with_a_straddling_loop(first, second);
        harness.cpu.gpr[1] = 1000;
        step_block_calls_until(&mut harness, 50);
        assert!(!harness.cpu.halted);
        // Remap the second page to a copy whose immediate is 2: the straddler cached in the jump
        // cache was decoded with 1, and must not run again.
        write_loop_tail(&mut harness, elsewhere, 2);
        tables.map_4k(
            &mut harness.cpu,
            STRADDLER_VIRTUAL_PAGE + PAGE_SIZE,
            elsewhere,
            PTE_PRESENT_WRITABLE_USER,
        );
        harness.cpu.flush_tlb();
        // Refill the exec TLB for the first page, so the stub gets as far as the straddler check
        // when the jnz (translated afresh from the new page) leaves for the loop head.
        harness
            .cpu
            .translate(STRADDLER_VIRTUAL_PAGE, AccessKind::Exec, false)
            .unwrap();
        harness.cpu.rip = STRADDLING_LOOP_JNZ;
        harness.cpu.gpr[1] = 100;
        let start = harness.cpu.icount;
        step_block_calls_until(&mut harness, 10_000);
        assert!(harness.cpu.halted);
        assert_eq!(harness.cpu.gpr[1], 0);
        // the jnz, 50 iterations of sub 2 and jnz, then hlt; with the stale straddler's sub 1 it
        // would take 100
        assert_eq!(harness.cpu.icount - start, 1 + 2 * 50 + 1);
    }

    #[test]
    fn a_block_before_a_straddling_instruction_ends_ahead_of_it() {
        let _guard = serialize_jit_tests();
        let straddle_start = PAGE_SIZE - 2;
        let padding = (straddle_start - SNIPPET_PAGE_OFFSET) as usize;
        let code = [&nops(padding)[..], &MOV_EAX_IMM32[..]].concat();
        let mut cpu = cpu_running(&code);
        let mut jit = new_jit();
        let rip = CODE_BASE + padding as u64 - 3;
        jit.translate(&mut cpu, rip, rip).unwrap();
        assert_eq!(
            jit.state().blocks[0]._insns.len(),
            3,
            "three nops, then the next block starts at the mov"
        );
        assert_eq!(jit.state().page_blocks.len(), 1);
    }

    #[test]
    fn translating_outside_ram_raises_a_page_fault_and_adds_no_block() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        let outside = cpu.ram.len() as u64;
        let error = jit.translate(&mut cpu, outside, outside).unwrap_err();
        assert!(
            matches!(error, Exception::Fault { vector: 14, .. }),
            "{error:?}"
        );
        assert_eq!(cpu.cr2, outside);
        assert!(jit.state().blocks.is_empty());
        assert_eq!(jit.stats().translated, 0);
    }

    #[test]
    fn undecodable_bytes_become_a_one_byte_marker_block() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&INVALID_OPCODE);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let block = &jit.state().blocks[0];
        assert_eq!(block._insns.len(), 1);
        assert_eq!(block._insns[0].op, helpers::OP_INVALID);
        assert_eq!(block._insns[0].len, 1);
    }

    #[test]
    fn an_undecodable_byte_ends_the_block_after_the_instructions_before_it() {
        let _guard = serialize_jit_tests();
        let code = [&ADD_THEN_HLT[..3], &INVALID_OPCODE[..], &nops(4)[..]].concat();
        let mut cpu = cpu_running(&code);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        assert_eq!(jit.state().blocks[0]._insns.len(), 2);
        assert_eq!(jit.state().blocks[0]._insns[1].op, helpers::OP_INVALID);
    }

    #[test]
    fn the_generated_code_in_the_buffer_is_the_compiler_output_verbatim() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        let body_addr = translate_at_code_base(&mut jit, &mut cpu);
        let block = &jit.state().blocks[0];
        let code_addr = block.link_addr;
        // Blocks are compiled against offsets in their page, not guest addresses.
        let start = CODE_BASE & PAGE_MASK;
        let rips = [start, start + 3];
        let expected = arch::compile_block(
            code_addr,
            &jit.shared.segment_addrs[0],
            &block._insns,
            &rips,
            start + 4,
            false,
            false,
            false,
            false,
            &|_| None,
            &mut Default::default(),
        );
        let written =
            unsafe { core::slice::from_raw_parts(code_addr as *const u8, expected.code.len()) };
        assert_eq!(written, expected.code.as_slice());
        assert_eq!(body_addr, code_addr + expected.body_offset as u64);
        assert_eq!(
            code_addr,
            jit.shared.exec_mem.base() + jit.shared.blocks_start as u64
        );
    }

    /// With threads a guest load is an RCpc `ldapr` where the host has one: `ldar` would also
    /// order it after earlier `stlr` stores, which x86 does not ask for (`Gen::load_acquire`).
    /// A guest prefetch is unobservable, so only the code shows it: a `prfm` behind the probe.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn guest_prefetches_compile_to_a_host_prefetch() {
        // prefetcht0 [rbx]; prefetchw [rbx]; hlt
        const PREFETCHES_THEN_HLT: [u8; 7] = [0x0f, 0x18, 0x0b, 0x0f, 0x0d, 0x0b, 0xf4];
        const PRFM_IMMEDIATE_MASK: u32 = 0xffc0_0000;
        const PRFM_IMMEDIATE: u32 = 0xf980_0000;
        const PRFOP_MASK: u32 = 0x1f;
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&PREFETCHES_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let block = &jit.state().blocks[0];
        let start = CODE_BASE & PAGE_MASK;
        let compiled = arch::compile_block(
            block.link_addr,
            &jit.shared.segment_addrs[0],
            &block._insns,
            &[start, start + 3, start + 6],
            start + 7,
            false,
            false,
            false,
            false,
            &|_| None,
            &mut Default::default(),
        );
        let operations: Vec<u32> = instructions(&compiled)
            .into_iter()
            .filter(|word| word & PRFM_IMMEDIATE_MASK == PRFM_IMMEDIATE)
            .map(|word| word & PRFOP_MASK)
            .collect();
        assert_eq!(
            operations,
            [
                super::super::a64::PRFM_LOAD_L1_KEEP,
                super::super::a64::PRFM_STORE_L1_KEEP
            ]
        );
    }

    /// Two pushes and two pops become one `stp` and one `ldp`, but not with ordered memory, where
    /// a pair would give up x86's store order.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn push_and_pop_pairs_are_one_access_only_without_ordered_memory() {
        // push rbx; push rcx; pop rdx; pop rsi; hlt
        const PAIRS_THEN_HLT: [u8; 5] = [0x53, 0x51, 0x5a, 0x5e, 0xf4];
        const PAIR_OFFSET_MASK: u32 = 0xffc0_0000;
        const STP_OFFSET_64: u32 = 0xa900_0000;
        const LDP_OFFSET_64: u32 = 0xa940_0000;
        const BASE_REGISTER_SHIFT: u32 = 5;
        const REGISTER_MASK: u32 = 0x1f;
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&PAIRS_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let block = &jit.state().blocks[0];
        let start = CODE_BASE & PAGE_MASK;
        let rips: Vec<u64> = (0..5).map(|offset| start + offset).collect();
        let pairs = |ordered: bool| {
            let compiled = arch::compile_block(
                block.link_addr,
                &jit.shared.segment_addrs[0],
                &block._insns,
                &rips,
                start + 5,
                ordered,
                false,
                false,
                false,
                &|_| None,
                &mut Default::default(),
            );
            let words = instructions(&compiled);
            let count = |pattern: u32| {
                words
                    .iter()
                    .copied()
                    .filter(|word| *word & PAIR_OFFSET_MASK == pattern)
                    // The TLB probe's `ldp` of a tag and addend, off the stack entry's address.
                    .filter(|word| {
                        *word >> BASE_REGISTER_SHIFT & REGISTER_MASK != super::super::emit::TLB_BASE
                    })
                    .count()
            };
            (count(STP_OFFSET_64), count(LDP_OFFSET_64))
        };
        // Exactly one of each: the prologue and the other stubs are not in a block's code.
        assert_eq!(pairs(false), (1, 1));
        assert_eq!(pairs(true), (0, 0));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn ordered_guest_loads_are_rcpc_acquires_where_the_host_has_them() {
        const MOV_RAX_FROM_RBX_THEN_HLT: [u8; 4] = [0x48, 0x8b, 0x03, 0xf4];
        // ldaprb/h/w/x and ldarb/h/w/x with any registers: size in bits 30..31, the rest fixed.
        const SIZE_AND_REGISTERS: u32 = 0xc000_03ff;
        const LDAPR: u32 = 0x38bf_c000;
        const LDAR: u32 = 0x08df_fc00;
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&MOV_RAX_FROM_RBX_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let block = &jit.state().blocks[0];
        let start = CODE_BASE & PAGE_MASK;
        let words = |ordered| {
            let compiled = arch::compile_block(
                block.link_addr,
                &jit.shared.segment_addrs[0],
                &block._insns,
                &[start, start + 3],
                start + 4,
                ordered,
                false,
                false,
                false,
                &|_| None,
                &mut Default::default(),
            );
            instructions(&compiled)
                .into_iter()
                .map(|word| word & !SIZE_AND_REGISTERS)
                .collect::<Vec<_>>()
        };
        let plain = words(false);
        assert!(!plain.contains(&LDAPR) && !plain.contains(&LDAR));
        let ordered = words(true);
        let expected = if crate::jit::emit::host_has_rcpc() {
            LDAPR
        } else {
            LDAR
        };
        assert!(ordered.contains(&expected));
        assert!(!ordered.contains(&(LDAPR ^ LDAR ^ expected)));
    }

    /// A locked cmpxchg whose compare fails writes nothing, so its acquire read is not ordered
    /// after an earlier plain (vector) store; with threads the failure path redoes the compare
    /// after a full barrier (`Gen::memory_rmw`), in the exclusive loop and after an LSE `casal`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a_failed_locked_cmpxchg_compares_again_after_a_full_barrier() {
        const LOCK_CMPXCHG_RBX_ECX_THEN_HLT: [u8; 5] = [0xf0, 0x0f, 0xb1, 0x0b, 0xf4];
        const CLREX: u32 = 0xd503_3f5f;
        const DMB_ISH: u32 = 0xd503_3bbf;
        const LDAR_ANY_SIZE_AND_REGISTERS: u32 = 0x08df_fc00;
        const CASAL_ANY_SIZE_AND_REGISTERS: u32 = 0x08e0_fc00;
        const SIZE_AND_REGISTERS: u32 = 0xc000_03ff;
        // casal also has its compare register in bits 20:16, which ldar fixes at ones.
        const SIZE_AND_THREE_REGISTERS: u32 = 0xc01f_03ff;
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&LOCK_CMPXCHG_RBX_ECX_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let block = &jit.state().blocks[0];
        let start = CODE_BASE & PAGE_MASK;
        let words = |exclusive_loops: bool| {
            let compiled = arch::compile_block(
                block.link_addr,
                &jit.shared.segment_addrs[0],
                &block._insns,
                &[start, start + 4],
                start + 5,
                true,
                exclusive_loops,
                false,
                false,
                &|_| None,
                &mut Default::default(),
            );
            instructions(&compiled)
        };
        let is_ldar = |word: u32| word & !SIZE_AND_REGISTERS == LDAR_ANY_SIZE_AND_REGISTERS;
        let looped = words(true);
        let clrex = looped
            .iter()
            .position(|&word| word == CLREX)
            .expect("the failed compare drops the monitor");
        assert_eq!(looped[clrex + 1], DMB_ISH);
        assert!(is_ldar(looped[clrex + 2]));
        let single = words(false);
        let casal = single
            .iter()
            .position(|&word| word & !SIZE_AND_THREE_REGISTERS == CASAL_ANY_SIZE_AND_REGISTERS);
        if !crate::jit::emit::host_has_lse() {
            assert_eq!(casal, None);
            return;
        }
        let casal = casal.expect("an LSE host compares and swaps in one instruction");
        let barrier = casal
            + single[casal..]
                .iter()
                .position(|&word| word == DMB_ISH)
                .expect("a full barrier after a failed compare");
        assert!(is_ldar(single[barrier + 1]));
        assert!(!single.contains(&CLREX));
    }

    /// With threads, locked read-modify-writes are single LSE atomics where the host has them
    /// and exclusive loops otherwise or with the test knob.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn locked_read_modify_writes_are_lse_atomics_where_the_host_has_them() {
        // lock add [rbx], ecx; lock xadd [rbx], rcx; xchg [rbx], rdx; lock bts dword [rbx], 3;
        // lock and [rbx], esi; lock cmpxchg16b [rsi]; hlt
        const LOCKED_THEN_HLT: [u8; 25] = [
            0xf0, 0x01, 0x0b, 0xf0, 0x48, 0x0f, 0xc1, 0x0b, 0x48, 0x87, 0x13, 0xf0, 0x0f, 0xba,
            0x2b, 0x03, 0xf0, 0x21, 0x33, 0xf0, 0x48, 0x0f, 0xc7, 0x0e, 0xf4,
        ];
        const CASPAL_MASK: u32 = 0xffe0_fc00;
        const CASPAL: u32 = 0x4860_fc00;
        const LDAXP_MASK: u32 = 0xffff_8000;
        const LDAXP: u32 = 0xc87f_8000;
        const LSE_ATOMIC_MASK: u32 = 0x3f20_0c00;
        const LSE_ATOMIC: u32 = 0x3820_0000;
        const LDAXR_MASK: u32 = 0x3fff_fc00;
        const LDAXR: u32 = 0x085f_fc00;
        const DMB_ISH: u32 = 0xd503_3bbf;
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&LOCKED_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let block = &jit.state().blocks[0];
        let start = CODE_BASE & PAGE_MASK;
        let count = |exclusive_loops: bool, mask: u32, pattern: u32| {
            let compiled = arch::compile_block(
                block.link_addr,
                &jit.shared.segment_addrs[0],
                &block._insns,
                &[
                    start,
                    start + 3,
                    start + 8,
                    start + 11,
                    start + 16,
                    start + 19,
                    start + 24,
                ],
                start + 25,
                true,
                exclusive_loops,
                false,
                false,
                &|_| None,
                &mut Default::default(),
            );
            instructions(&compiled)
                .into_iter()
                .filter(|word| word & mask == pattern)
                .count()
        };
        assert_eq!(count(true, LSE_ATOMIC_MASK, LSE_ATOMIC), 0);
        assert_eq!(count(true, LDAXR_MASK, LDAXR), 5);
        assert_eq!(count(true, CASPAL_MASK, CASPAL), 0);
        assert_eq!(count(true, LDAXP_MASK, LDAXP), 1);
        // A full barrier after each exclusive loop.
        assert_eq!(count(true, u32::MAX, DMB_ISH), 6);
        // cmpxchg16b is two `caspal`s: the exchange and the write-back of a failed compare. The
        // LSE atomics need no barrier after them; `caspal` keeps its own.
        let expected = if crate::jit::emit::host_has_lse() {
            (5, 0, 2, 0, 1)
        } else {
            (0, 5, 0, 1, 6)
        };
        assert_eq!(
            (
                count(false, LSE_ATOMIC_MASK, LSE_ATOMIC),
                count(false, LDAXR_MASK, LDAXR),
                count(false, CASPAL_MASK, CASPAL),
                count(false, LDAXP_MASK, LDAXP),
                count(false, u32::MAX, DMB_ISH),
            ),
            expected
        );
    }

    /// `ldapr` loads are not ordered after an earlier `stlr`, so with threads `mfence` is a
    /// `dmb ish` (`ldar` gave that order for free); without threads it stays nothing.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn mfence_is_a_full_barrier_with_threads_and_nothing_without() {
        const MFENCE_THEN_HLT: [u8; 4] = [0x0f, 0xae, 0xf0, 0xf4];
        const DMB_ISH: u32 = 0xd503_3bbf;
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&MFENCE_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let block = &jit.state().blocks[0];
        let start = CODE_BASE & PAGE_MASK;
        let barriers = |ordered: bool| {
            let compiled = arch::compile_block(
                block.link_addr,
                &jit.shared.segment_addrs[0],
                &block._insns,
                &[start, start + 3],
                start + 4,
                ordered,
                false,
                false,
                false,
                &|_| None,
                &mut Default::default(),
            );
            instructions(&compiled)
                .into_iter()
                .filter(|word| *word == DMB_ISH)
                .count()
        };
        assert_eq!(barriers(true), 1);
        assert_eq!(barriers(false), 0);
    }

    /// The x86-64 host reorders a store and a later load as the guest's would, so with threads the
    /// guest's `mfence` has to be one there too.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn mfence_is_the_hosts_with_threads_and_nothing_without() {
        const MFENCE: [u8; 3] = [0x0f, 0xae, 0xf0];
        const MFENCE_THEN_HLT: [u8; 4] = [0x0f, 0xae, 0xf0, 0xf4];
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&MFENCE_THEN_HLT);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let block = &jit.state().blocks[0];
        let start = CODE_BASE & PAGE_MASK;
        for ordered in [false, true] {
            let compiled = arch::compile_block(
                block.link_addr,
                &jit.shared.segment_addrs[0],
                &block._insns,
                &[start, start + 3],
                start + 4,
                ordered,
                false,
                false,
                false,
                &|_| None,
                &mut Default::default(),
            );
            let found = compiled.code.windows(3).any(|bytes| bytes == MFENCE);
            assert_eq!(found, ordered);
        }
    }

    #[test]
    fn the_exec_memory_write_path_leaves_the_prologue_untouched_by_blocks() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        let prologue_len = jit.shared.blocks_start;
        let before = unsafe {
            core::slice::from_raw_parts(jit.shared.exec_mem.base() as *const u8, prologue_len)
        }
        .to_vec();
        translate_at_code_base(&mut jit, &mut cpu);
        jit.translate(&mut cpu, CODE_BASE + 3, CODE_BASE + 3)
            .unwrap();
        let after = unsafe {
            core::slice::from_raw_parts(jit.shared.exec_mem.base() as *const u8, prologue_len)
        };
        assert_eq!(after, before.as_slice());
    }

    #[test]
    fn a_worst_case_block_fits_in_the_headroom_with_a_wide_margin() {
        let _guard = serialize_jit_tests();
        // 48 inline loads, each with a slow path emitted out of line: the largest blocks the
        // compiler produces. `CODE_HEADROOM` is the free space required before translating.
        let code = MOV_RAX_FROM_INDEXED_MEMORY.repeat(MAX_INSNS);
        let mut cpu = cpu_running(&code);
        let mut jit = new_jit();
        let before = jit.state().used_bytes;
        translate_at_code_base(&mut jit, &mut cpu);
        let block_bytes = jit.state().used_bytes - before;
        assert_eq!(jit.state().blocks[0]._insns.len(), MAX_INSNS);
        assert!(
            block_bytes * 16 < CODE_HEADROOM,
            "{block_bytes} bytes for the largest block vs {CODE_HEADROOM} bytes of headroom"
        );
    }

    #[test]
    fn reset_discards_every_block_and_rewinds_to_the_first_block_slot() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_JMP_NEXT);
        let mut jit = new_jit();
        let first = translate_at_code_base(&mut jit, &mut cpu);
        jit.translate(&mut cpu, CODE_BASE + 5, CODE_BASE + 5)
            .unwrap();
        jit.reset();
        assert!(jit.state().blocks.is_empty());
        assert!(jit.state().page_blocks.is_empty());
        assert!(jit.jump_cache.iter().all(|slot| slot.code_addr == 0));
        assert_eq!(jit.state().used_bytes, jit.shared.blocks_start);
        assert_eq!(jit.stats().resets, 1);
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), None);
        assert_eq!(
            translate_at_code_base(&mut jit, &mut cpu),
            first,
            "the buffer is reused from the start"
        );
    }

    /// The last segment full and the first holding blocks: the first, the oldest, goes and is
    /// filled again, its block slot reused; the blocks of the segments between stay.
    #[test]
    fn a_full_ring_evicts_the_oldest_segment_and_keeps_the_others() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&[&ADD_THEN_JMP_NEXT[..], &nops(4)[..]].concat());
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let blocks_start = jit.shared.blocks_start;
        jit.state().used_bytes = SEGMENT_SIZE + blocks_start;
        let kept_rip = CODE_BASE + 5;
        let kept = jit.translate(&mut cpu, kept_rip, kept_rip).unwrap();
        jit.state().used_bytes = jit.shared.exec_mem.len() - CODE_HEADROOM + 1;
        let newest_rip = CODE_BASE + 6;
        let newest = jit.translate(&mut cpu, newest_rip, newest_rip).unwrap();
        assert_eq!(jit.stats().evictions, 1);
        assert_eq!(jit.stats().resets, 0);
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), None);
        assert_eq!(jit.lookup(kept_rip, kept_rip), Some(kept));
        assert_eq!(jit.lookup(newest_rip, newest_rip), Some(newest));
        let state = jit.state();
        assert_eq!(state.blocks.len(), 2, "the evicted block's slot was reused");
        assert_eq!(
            state.blocks[0].link_addr,
            jit.shared.exec_mem.base() + blocks_start as u64,
            "the oldest segment is filled again from its start"
        );
        assert_eq!(state.segment_blocks[0], [0]);
        assert_eq!(state.segment_blocks[1], [1]);
    }

    /// A slot in a surviving block that was linked into an evicted one goes back to the chain
    /// stub and waits for the block to come back; the evicted block's own slots are forgotten,
    /// since their code is about to be overwritten.
    #[test]
    fn an_eviction_unlinks_the_slots_into_the_segment_and_forgets_the_ones_in_it() {
        let _guard = serialize_jit_tests();
        // jmp +0 (CODE_BASE+2); CODE_BASE+2: jmp -4 (back to CODE_BASE)
        let mut cpu = cpu_running(&[0xeb, 0x00, 0xeb, 0xfc]);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let blocks_start = jit.shared.blocks_start;
        jit.state().used_bytes = SEGMENT_SIZE + blocks_start;
        let second_rip = CODE_BASE + 2;
        jit.translate(&mut cpu, second_rip, second_rip).unwrap();
        // Each block's exit is linked into the other.
        assert_eq!(jit.link_state_len(), (2, 0));
        jit.state().used_bytes = jit.shared.exec_mem.len() - CODE_HEADROOM + 1;
        let shared = jit.shared.clone();
        shared.lock().evict_segment(&shared, 0);
        jit.sync();
        // The second block's slot into the first now waits; the first's slot into the second
        // is gone with it.
        assert_eq!(jit.link_state_len(), (0, 1));
        assert!(jit.state().page_blocks[&(CODE_BASE >> PAGE_SHIFT)] == [1]);
        // Translated again, the first block takes the slot back.
        translate_at_code_base(&mut jit, &mut cpu);
        assert_eq!(jit.link_state_len(), (2, 0));
    }

    /// A recursion whose blocks each land in a segment of their own, so the ring turns over
    /// every few blocks under links, the jump cache and the return rings' landings.
    #[test]
    fn returns_and_links_survive_evictions_in_the_middle_of_a_recursion() {
        // mov ecx, 300; xor eax, eax; call f; hlt
        // f: eight times `jmp 1f; 1:`; dec ecx; jz 2f; call f; add eax, 1; 2: ret
        // Thirteen blocks, more than the ring's five segments hold.
        const RECURSION: [u8; 42] = [
            0xb9, 0x2c, 0x01, 0x00, 0x00, 0x31, 0xc0, 0xe8, 0x01, 0x00, 0x00, 0x00, 0xf4, 0xeb,
            0x00, 0xeb, 0x00, 0xeb, 0x00, 0xeb, 0x00, 0xeb, 0x00, 0xeb, 0x00, 0xeb, 0x00, 0xeb,
            0x00, 0xff, 0xc9, 0x74, 0x08, 0xe8, 0xe7, 0xff, 0xff, 0xff, 0x83, 0xc0, 0x01, 0xc3,
        ];
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&RECURSION);
        let jit = new_jit();
        // Every block fills its segment.
        jit.set_segment_limit(1);
        cpu.jit = Some(Box::new(jit));
        cpu.next_event = u64::MAX;
        while !cpu.halted {
            step_once(&mut cpu);
        }
        assert_eq!(cpu.gpr[0], 299);
        let stats = cpu.jit.as_ref().unwrap().stats();
        assert!(stats.evictions > 100, "{stats:?}");
        assert_eq!(stats.resets, 0);
    }

    const APIC_SVR: u32 = 0xf0;
    const SVR_ENABLE_ALL: u32 = 0x1ff;

    fn enable_apic(cpu: &mut Cpu) {
        cpu.dev
            .lock()
            .lapic_mut()
            .write_register(APIC_SVR, SVR_ENABLE_ALL, 0)
            .unwrap();
    }

    /// Windows raises and lowers its IRQL (CR8) around every spin lock, a few hundred thousand
    /// times a second while it boots: a read, a raise, or a lowering that lets no waiting
    /// interrupt through, changes nothing the rest of the block depends on.
    #[test]
    fn a_cr8_move_that_unmasks_nothing_does_not_end_the_block() {
        // mov eax, 2; mov cr8, rax; mov rbx, cr8; xor eax, eax; mov cr8, rax; add rbx, 5; hlt
        const CR8_MOVES: [u8; 24] = [
            0xb8, 0x02, 0x00, 0x00, 0x00, 0x44, 0x0f, 0x22, 0xc0, 0x44, 0x0f, 0x20, 0xc3, 0x31,
            0xc0, 0x44, 0x0f, 0x22, 0xc0, 0x48, 0x83, 0xc3, 0x05, 0xf4,
        ];
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&CR8_MOVES);
        enable_apic(&mut cpu);
        cpu.jit = Some(Box::new(new_unchained_jit()));
        cpu.icount += 1;
        cpu.step_block().unwrap();
        assert_eq!(
            cpu.last_block_insns, 7,
            "one block up to and including the hlt"
        );
        assert_eq!(cpu.gpr[3], 7);
        assert_eq!(cpu.dev.lock().lapic().tpr(), 0);
    }

    /// Lowering CR8 below a waiting interrupt's class has to let it in right after the move,
    /// which only the run loop does: the block stops there.
    #[test]
    fn lowering_cr8_under_a_waiting_interrupt_ends_the_block_after_it() {
        // xor eax, eax; mov cr8, rax; add rbx, 5; hlt
        const LOWER_CR8: [u8; 11] = [
            0x31, 0xc0, 0x44, 0x0f, 0x22, 0xc0, 0x48, 0x83, 0xc3, 0x05, 0xf4,
        ];
        const VECTOR: u8 = 0x41;
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&LOWER_CR8);
        enable_apic(&mut cpu);
        {
            let mut devices = cpu.dev.lock();
            let lapic = devices.lapic_mut();
            lapic.set_tpr(0xf0);
            lapic.accept_addressed(&crate::dev::apic::Interrupt {
                vector: VECTOR,
                delivery_mode: 0,
                level_triggered: false,
                destination: 0,
                logical: false,
            });
        }
        assert_eq!(
            cpu.dev.lock().lapic().pending_vector(),
            None,
            "masked by the TPR"
        );
        cpu.jit = Some(Box::new(new_unchained_jit()));
        cpu.icount += 1;
        cpu.step_block().unwrap();
        assert_eq!(cpu.last_block_insns, 2);
        assert_eq!(cpu.rip, CODE_BASE + 6, "stopped right after the mov to CR8");
        assert_eq!(cpu.dev.lock().lapic().pending_vector(), Some(VECTOR));
    }

    #[test]
    fn a_buffer_with_exactly_the_headroom_free_is_not_flushed() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let mut jit = new_jit();
        jit.state().used_bytes = jit.shared.exec_mem.len() - CODE_HEADROOM;
        translate_at_code_base(&mut jit, &mut cpu);
        assert_eq!(jit.stats().resets, 0);
    }

    #[test]
    fn step_block_runs_a_block_and_accounts_for_its_instructions() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&[&ADD_THEN_JMP_NEXT[..], &nops(1)[..]].concat());
        cpu.jit = Some(Box::new(new_unchained_jit()));
        cpu.gpr[0] = 1;
        cpu.gpr[1] = 2;
        // `Cpu::run` counts the first instruction before calling in.
        cpu.icount += 1;
        cpu.step_block().unwrap();
        assert_eq!(cpu.gpr[0], 3);
        assert_eq!(cpu.last_block_insns, 2);
        assert_eq!(cpu.icount, 2, "the block retired two instructions in total");
        assert_eq!(cpu.rip, CODE_BASE + 5);
    }

    /// `translate` can wait for other vCPUs, one of which may do INVLPGB meanwhile.
    #[test]
    fn returns_are_forgotten_by_an_invlpg_that_comes_while_the_jit_is_away() {
        const SOMEWHERE: u64 = 0x1234;
        let _turn = serialize_jit_tests();
        type Flush = fn(&mut Cpu);
        let flushes: [Flush; 2] = [|cpu| cpu.invlpg(CODE_BASE), |cpu| cpu.flush_tlb()];
        for flush in flushes {
            let mut cpu = cpu_running(&ADD_THEN_HLT);
            cpu.jit = Some(Box::new(new_jit()));
            cpu.set_code_tag(cpu.code_tag());
            let mut jit = cpu.jit.take().unwrap();
            let selected = jit.returns.selected;
            jit.returns.rings[selected][0] = ReturnEntry {
                rip: CODE_BASE + 1,
                landing: SOMEWHERE,
            };
            flush(&mut cpu);
            cpu.jit = Some(jit);
            cpu.step_block().unwrap();
            let returns = &cpu.jit.as_ref().unwrap().returns;
            assert_ne!(returns.rings[selected][0].landing, SOMEWHERE);
        }
    }

    #[test]
    fn step_block_reports_an_exception_with_the_faulting_instruction_counted() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_UD2);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.icount += 1;
        let error = cpu.step_block().unwrap_err();
        assert!(
            matches!(error, Exception::Fault { vector: 6, .. }),
            "{error:?}"
        );
        assert_eq!(cpu.last_block_insns, 2, "two adds retired before the ud2");
        assert_eq!(
            cpu.icount, 3,
            "and the faulting ud2 counts too, as in the interpreter"
        );
        assert!(
            cpu.pending.is_none(),
            "the exception was taken out of `pending`"
        );
    }

    /// A forward link within a page enters the successor past its event check, so with the
    /// deadline already passed a chain of them still runs to the end; the loop's backward link
    /// keeps the check and returns to the run loop on every pass but the last, which falls
    /// through forward to the `hlt` (`LinkSite::entry`). A return landing is checked even
    /// when it continues forward.
    #[test]
    fn only_links_that_can_close_a_cycle_check_the_deadline() {
        // jmp 1f; 1: jmp 2f; 2: hlt
        const FORWARD_ONLY: [u8; 5] = [0xeb, 0x00, 0xeb, 0x00, 0xf4];
        // mov ecx, 3; 1: dec ecx; jnz 1b; hlt
        const LOOP: [u8; 10] = [0xb9, 0x03, 0x00, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xfc, 0xf4];
        // call f; hlt; f: ret (the landing's link to the hlt keeps the check, as the ring's
        // lookup and jump have none of their own; and on aarch64 the call, which has to look for
        // an exit request after its push, finds the deadline in the same bit)
        const CALL_AND_RETURN: [u8; 7] = [0xe8, 0x01, 0x00, 0x00, 0x00, 0xf4, 0xc3];
        let call_and_return_steps = if cfg!(target_arch = "aarch64") { 3 } else { 2 };
        let _guard = serialize_jit_tests();
        let cases = [
            (&FORWARD_ONLY[..], 1),
            (&LOOP[..], 2),
            (&CALL_AND_RETURN[..], call_and_return_steps),
        ];
        for (code, steps_past_the_deadline) in cases {
            let mut cpu = cpu_running(code);
            cpu.jit = Some(Box::new(new_jit()));
            cpu.next_event = u64::MAX;
            steps_to_halt(&mut cpu);
            cpu.halted = false;
            cpu.rip = CODE_BASE;
            cpu.next_event = 0;
            assert_eq!(
                steps_to_halt(&mut cpu),
                steps_past_the_deadline,
                "{code:x?}"
            );
        }
    }

    /// The loop reads the flags of its last round, so its link comes behind the store of their
    /// record. On x86-64 the store of a shl's clobbers the host flags the link goes by, and a link
    /// that was not taken for that would send every round to the chain stub.
    #[test]
    fn a_link_behind_the_store_of_a_flag_record_is_taken() {
        // mov edx, 0x04000000; 1: adc eax, 0; shl edx, 2; jnz 1b; hlt
        const LOOP_READING_FLAGS: [u8; 14] = [
            0xba, 0x00, 0x00, 0x00, 0x04, 0x83, 0xd0, 0x00, 0xc1, 0xe2, 0x02, 0x75, 0xf8, 0xf4,
        ];
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&LOOP_READING_FLAGS);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        cpu.halted = false;
        cpu.rip = CODE_BASE;
        // Without it the stub finds nothing and goes back to the run loop.
        cpu.jit.as_mut().unwrap().clear_jump_cache();
        assert_eq!(steps_to_halt(&mut cpu), 1);
    }

    #[test]
    fn step_block_clears_the_exit_request_and_the_prepaid_count() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.block_exit_requested = true;
        cpu.prepaid_icount = 0;
        cpu.icount += 1;
        cpu.step_block().unwrap();
        assert!(!cpu.block_exit_requested);
        assert_eq!(cpu.prepaid_icount, 0);
    }

    #[test]
    fn step_block_keeps_the_jit_when_translation_fails() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.rip = cpu.ram.len() as u64;
        let error = cpu.step_block().unwrap_err();
        assert!(
            matches!(error, Exception::Fault { vector: 14, .. }),
            "{error:?}"
        );
        assert!(cpu.jit.is_some());
    }

    #[test]
    fn step_block_with_an_unmapped_rip_faults_before_touching_the_cache() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.rip = 0x1_0000_0000;
        let error = cpu.step_block().unwrap_err();
        assert!(
            matches!(error, Exception::Fault { vector: 14, .. }),
            "{error:?}"
        );
        assert_eq!(cpu.jit.as_ref().unwrap().stats().translated, 0);
    }

    #[test]
    fn step_block_reuses_the_cached_block_on_the_second_run() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&[&ADD_THEN_JMP_NEXT[..], &nops(1)[..]].concat());
        cpu.jit = Some(Box::new(new_jit()));
        for _ in 0..3 {
            cpu.rip = CODE_BASE;
            cpu.icount += 1;
            cpu.step_block().unwrap();
        }
        assert_eq!(cpu.jit.as_ref().unwrap().stats().translated, 1);
    }

    // mov ecx, 100; 1: sub ecx, 1; jnz 1b; hlt
    const COUNTDOWN_LOOP: [u8; 11] = [
        0xb9, 0x64, 0x00, 0x00, 0x00, 0x83, 0xe9, 0x01, 0x75, 0xfb, 0xf4,
    ];
    const RSP_INDEX: usize = 4;
    /// mov (1) + 100 * (sub, jnz) + hlt (1).
    const COUNTDOWN_LOOP_INSNS: u64 = 202;
    // mov eax, 7; call 1f; add eax, 1; hlt; 1: add eax, eax; ret
    const CALL_AND_RETURN: [u8; 17] = [
        0xb8, 0x07, 0x00, 0x00, 0x00, 0xe8, 0x04, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xf4, 0x01,
        0xc0, 0xc3,
    ];

    /// `Cpu::run`'s per-step bookkeeping around one `step_block` call.
    fn step_once(cpu: &mut Cpu) {
        cpu.interrupt_shadow = false;
        cpu.icount += 1;
        cpu.step_block().unwrap();
    }

    /// Calls `step_block` until the guest halts; returns how many calls it took.
    fn steps_to_halt(cpu: &mut Cpu) -> usize {
        for calls in 1..=1000 {
            step_once(cpu);
            if cpu.halted {
                return calls;
            }
        }
        panic!("never halted: {}", cpu.dump_regs());
    }

    /// A loop that runs for good without meeting an event only sees another vCPU's write to its code
    /// because the write takes out the link that closes it.
    #[test]
    fn a_vector_loop_another_vcpu_rewrites_ends() {
        // mov ecx, 0x7fffffff; 1: paddd xmm0, xmm1; sub ecx, 1; jnz 1b; hlt
        const LOOP: [u8; 15] = [
            0xb9, 0xff, 0xff, 0xff, 0x7f, 0x66, 0x0f, 0xfe, 0xc1, 0x83, 0xe9, 0x01, 0x75, 0xf7,
            0xf4,
        ];
        const BRANCH: usize = CODE_BASE as usize + 12;
        const NOP: u8 = 0x90;
        const CR4_OSFXSR: u64 = 1 << 9;
        const LOOPING_FOR: std::time::Duration = std::time::Duration::from_millis(50);
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&LOOP);
        cpu.cr4 |= CR4_OSFXSR;
        cpu.xmm[0] = 0;
        cpu.xmm[1] = 1;
        let jit = new_jit();
        let writer = jit.sibling();
        cpu.jit = Some(Box::new(jit));
        warm_up_loop(&mut cpu);
        // Else this tests an ordinary link.
        let has_vector_loop = {
            let state = cpu.jit.as_ref().unwrap().state();
            let mut links = state.incoming.values().flatten();
            links.any(|site| matches!(site.entry, LinkEntry::Loop(_)))
        };
        assert!(has_vector_loop);
        let (mut ram, code_pages) = (cpu.ram.clone(), cpu.page_has_code.clone());
        std::thread::scope(|scope| {
            scope.spawn(move || {
                std::thread::sleep(LOOPING_FOR);
                ram[BRANCH] = NOP;
                ram[BRANCH + 1] = NOP;
                writer.invalidate_page(CODE_BASE >> PAGE_SHIFT, &code_pages);
            });
            steps_to_halt(&mut cpu);
        });
        assert_ne!(cpu.gpr[1], 0, "ran to its own end");
        let rounds = 0x7fff_ffff - cpu.gpr[1];
        assert_eq!(cpu.xmm[0], rounds as u128);
    }

    /// The way from a loop's first copy into the second asks for the deadline like a link: going on
    /// without would take an interrupt a round late.
    #[test]
    fn a_vector_loop_stops_in_the_round_that_meets_an_event() {
        // mov ecx, 0x7fffffff; 1: paddd xmm0, xmm1; sub ecx, 1; jnz 1b; hlt
        const LOOP: [u8; 15] = [
            0xb9, 0xff, 0xff, 0xff, 0x7f, 0x66, 0x0f, 0xfe, 0xc1, 0x83, 0xe9, 0x01, 0x75, 0xf7,
            0xf4,
        ];
        const ROUND_INSNS: u64 = 3;
        const CR4_OSFXSR: u64 = 1 << 9;
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&LOOP);
        cpu.cr4 |= CR4_OSFXSR;
        cpu.jit = Some(Box::new(new_jit()));
        warm_up_loop(&mut cpu);
        for until_event in 1..=4 * ROUND_INSNS {
            cpu.next_event = cpu.icount + until_event;
            while cpu.icount < cpu.next_event {
                step_once(&mut cpu);
            }
            assert!(
                cpu.icount < cpu.next_event + ROUND_INSNS,
                "{until_event} instructions before the event, {} after",
                cpu.icount - cpu.next_event
            );
        }
    }

    /// Runs the countdown loop a few iterations, so its blocks exist and chain into each other,
    /// and stops mid-loop.
    fn warm_up_loop(cpu: &mut Cpu) {
        cpu.next_event = 20;
        while cpu.icount < 20 {
            step_once(cpu);
        }
        assert!(!cpu.halted);
        cpu.next_event = u64::MAX;
    }

    #[test]
    fn chained_blocks_run_a_whole_loop_without_returning_to_the_caller() {
        let _guard = serialize_jit_tests();
        let mut chained = cpu_running(&COUNTDOWN_LOOP);
        chained.jit = Some(Box::new(new_jit()));
        chained.next_event = u64::MAX;
        // Only blocks that do not exist yet send the chain back to the caller (to be translated).
        let chained_calls = steps_to_halt(&mut chained);
        assert!(chained_calls <= 3, "{chained_calls}");
        assert_eq!(chained.gpr[1], 0);
        assert_eq!(chained.icount, COUNTDOWN_LOOP_INSNS);

        let mut unchained = cpu_running(&COUNTDOWN_LOOP);
        unchained.jit = Some(Box::new(new_unchained_jit()));
        unchained.next_event = u64::MAX;
        // One call per iteration: the taken jnz leaves for the caller each time (the hlt after it
        // is in the same block, past the branch).
        assert!(steps_to_halt(&mut unchained) >= 100);
        assert_eq!(unchained.icount, COUNTDOWN_LOOP_INSNS);
    }

    /// The longer branches of a block too long for `tbz` stop a chain at the deadline too, and
    /// leave calls and returns as they are.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn far_test_branches_stop_where_near_ones_do() {
        arch::FAR_TEST_BRANCHES.with(|far| far.set(true));
        a_chain_stops_at_the_event_deadline_and_resumes_without_losing_instructions();
        only_links_that_can_close_a_cycle_check_the_deadline();
        returns_across_flushes_in_the_middle_of_a_recursion();
        arch::FAR_TEST_BRANCHES.with(|far| far.set(false));
    }

    #[test]
    fn a_chain_stops_at_the_event_deadline_and_resumes_without_losing_instructions() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&COUNTDOWN_LOOP);
        cpu.jit = Some(Box::new(new_jit()));
        warm_up_loop(&mut cpu);
        cpu.next_event = cpu.icount + 50;
        let deadline = cpu.next_event;
        step_once(&mut cpu);
        assert!(!cpu.halted);
        assert!(
            cpu.icount >= deadline && cpu.icount < deadline + 4,
            "{} vs {deadline}",
            cpu.icount
        );
        // Every retired instruction is counted once and the next one is not pre-charged: ecx says
        // how many iterations ran.
        let iterations = 100 - cpu.gpr[1];
        assert_eq!(cpu.icount, 1 + 2 * iterations);
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        assert_eq!(cpu.icount, COUNTDOWN_LOOP_INSNS);
    }

    #[test]
    fn a_chained_call_and_return_find_their_blocks_through_the_jump_cache() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&CALL_AND_RETURN);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        assert_eq!(cpu.gpr[0], 15);
        // Run it again from the top: now the call, the callee and the return all hit the cache and
        // the whole sequence is a single call.
        cpu.halted = false;
        cpu.rip = CODE_BASE;
        cpu.gpr[RSP_INDEX] = STACK_TOP;
        assert_eq!(steps_to_halt(&mut cpu), 1);
        assert_eq!(cpu.gpr[0], 15);
        assert_eq!(cpu.jit.as_ref().unwrap().stats().translated, 3);
    }

    /// The return goes through the call's landing, which needs no jump cache: without it the
    /// ret would take the chain stub, miss, and come back to the run loop.
    #[test]
    fn a_return_lands_through_the_return_stack_without_the_jump_cache() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&CALL_AND_RETURN);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        cpu.halted = false;
        cpu.rip = CODE_BASE;
        cpu.gpr[RSP_INDEX] = STACK_TOP;
        cpu.gpr[0] = 0;
        cpu.jit.as_mut().unwrap().clear_jump_cache();
        assert_eq!(steps_to_halt(&mut cpu), 1);
        assert_eq!(cpu.gpr[0], 15);
    }

    /// On aarch64 the call notes the address it pushed also when the push went through Rust, which leaves
    /// nothing in the scratch registers: a wrong one would send some other ret to this landing.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a_call_whose_push_missed_the_tlb_still_notes_its_return_address() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&CALL_AND_RETURN);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        cpu.halted = false;
        cpu.rip = CODE_BASE;
        cpu.gpr[RSP_INDEX] = STACK_TOP;
        cpu.gpr[0] = 0;
        cpu.jit.as_mut().unwrap().clear_jump_cache();
        cpu.flush_tlb();
        assert_eq!(steps_to_halt(&mut cpu), 1);
        assert_eq!(cpu.gpr[0], 15);
    }

    /// A CPU with a JIT and `pieces` of code (address, bytes).
    fn cpu_with_code(pieces: &[(u64, &[u8])]) -> Cpu {
        let mut harness = Harness::new(&[HLT]);
        for (address, code) in pieces {
            harness.write(*address, code);
        }
        let mut cpu = harness.cpu;
        cpu.jit = Some(Box::new(new_jit()));
        cpu.next_event = u64::MAX;
        cpu
    }

    /// Runs from `rip` to the next `hlt` with an empty stack at `stack`.
    fn run_from(cpu: &mut Cpu, rip: u64, stack: u64) {
        cpu.halted = false;
        cpu.rip = rip;
        cpu.gpr[RSP_INDEX] = stack;
        steps_to_halt(cpu);
    }

    /// The landing takes the page base back from the callee's page: once its link is patched,
    /// nothing else does before the continuation works out an address from it.
    #[test]
    fn a_return_from_another_page_goes_on_with_its_own_page_base() {
        const CALL: u64 = SCRATCH + 0x10;
        const CALLEE: u64 = SCRATCH + PAGE_SIZE + 0x20;
        // call rbx; lea rax, [rip]; hlt
        const CALL_THEN_ADDRESS: &[u8] =
            &[0xff, 0xd3, 0x48, 0x8d, 0x05, 0x00, 0x00, 0x00, 0x00, 0xf4];
        const RET: &[u8] = &[0xc3];
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_with_code(&[(CALL, CALL_THEN_ADDRESS), (CALLEE, RET)]);
        cpu.gpr[RBX] = CALLEE;
        for run in 0..3 {
            cpu.gpr[RAX] = 0;
            run_from(&mut cpu, CALL, STACK_TOP);
            assert_eq!(cpu.gpr[RAX], CALL + 9, "run {run}");
        }
    }

    /// The continuation of a call that ends its page is in a page the call says nothing about, so
    /// the landing leaves it to the chain stub. A link would go to the same offset of the call's
    /// own page.
    #[test]
    fn a_return_to_a_call_that_ended_its_page_goes_to_the_next_page() {
        const CALLEE: u64 = SCRATCH + 0x800;
        const NEXT_PAGE: u64 = SCRATCH + PAGE_SIZE;
        const CALL: u64 = NEXT_PAGE - 2;
        let _guard = serialize_jit_tests();
        // call rbx
        let mut cpu = cpu_with_code(&[
            (SCRATCH, &[HLT]),
            (CALLEE, &[0xc3]),
            (CALL, &[0xff, 0xd3]),
            (NEXT_PAGE, &[0x90, HLT]),
        ]);
        cpu.gpr[RBX] = CALLEE;
        run_from(&mut cpu, SCRATCH, STACK_TOP);
        for run in 0..3 {
            run_from(&mut cpu, CALL, STACK_TOP);
            assert_eq!(cpu.rip, NEXT_PAGE + 2, "run {run}");
        }
    }

    /// A push onto translated code asks the block to leave, and a link to the callee that is
    /// already patched has to leave too: the callee may be what was overwritten.
    #[test]
    fn a_call_whose_push_hits_code_returns_to_the_run_loop() {
        const CALL: u64 = SCRATCH + 0x10;
        const CALLEE: u64 = SCRATCH + 0x40;
        const OVERWRITTEN: u64 = SCRATCH + PAGE_SIZE;
        let _guard = serialize_jit_tests();
        // call rel32
        let mut cpu = cpu_with_code(&[
            (CALL, &[0xe8, 0x2b, 0x00, 0x00, 0x00]),
            (CALLEE, &[HLT]),
            (OVERWRITTEN, &[HLT]),
        ]);
        for _ in 0..3 {
            run_from(&mut cpu, CALL, STACK_TOP);
            assert_eq!(cpu.rip, CALLEE + 1);
        }
        run_from(&mut cpu, OVERWRITTEN, STACK_TOP);
        cpu.halted = false;
        cpu.rip = CALL;
        cpu.gpr[RSP_INDEX] = OVERWRITTEN + 8;
        step_once(&mut cpu);
        assert!(!cpu.halted, "the callee ran without a look at the request");
        assert_eq!(cpu.rip, CALLEE);
    }

    /// Flushes in the middle of a recursion take the blocks the ring's landings are in with
    /// them, so `Jit::sync` empties the ring too: every return still ends where it should.
    #[test]
    fn returns_across_flushes_in_the_middle_of_a_recursion() {
        // mov ecx, 300; xor eax, eax; call f; hlt
        // f: dec ecx; jz 1f; call f; add eax, 1; 1: ret
        const RECURSION: [u8; 26] = [
            0xb9, 0x2c, 0x01, 0x00, 0x00, 0x31, 0xc0, 0xe8, 0x01, 0x00, 0x00, 0x00, 0xf4, 0xff,
            0xc9, 0x74, 0x08, 0xe8, 0xf7, 0xff, 0xff, 0xff, 0x83, 0xc0, 0x01, 0xc3,
        ];
        // One: `f`'s region takes in its own `ret` (the target of its `jz`), so the recursion
        // runs in few enough blocks that two between flushes would rarely flush.
        const BLOCKS_BETWEEN_FLUSHES: usize = 1;
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&RECURSION);
        let jit = new_jit();
        jit.set_block_limit(BLOCKS_BETWEEN_FLUSHES);
        cpu.jit = Some(Box::new(jit));
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        assert_eq!(cpu.gpr[0], 299);
        assert!(cpu.jit.as_ref().unwrap().stats().resets > 1);
    }

    const STALE_LANDING: u64 = 0xdead_0000;

    /// Entries in every ring of `jit` that still lead to `STALE_LANDING`.
    fn stale_returns(jit: &Jit) -> usize {
        let entries = jit.returns.rings.iter().flatten();
        entries
            .filter(|entry| entry.landing == STALE_LANDING)
            .count()
    }

    /// The rings' landings are in blocks a flush throws away, and the code that replaces them
    /// is not the same: a flush by any handle empties every handle's rings the next time it
    /// syncs, back to entries that all lead to the chain stub.
    #[test]
    fn a_flush_by_another_handle_empties_the_return_rings() {
        let _guard = serialize_jit_tests();
        let mut jit = new_jit();
        let mut sibling = jit.sibling();
        for ring in 0..RETURN_RINGS {
            jit.returns.select(ring);
            jit.returns.rings[ring][1] = ReturnEntry {
                rip: CODE_BASE,
                landing: STALE_LANDING,
            };
        }
        sibling.reset();
        jit.sync();
        assert_eq!(stale_returns(&jit), 0);
        // The direct tier's rings lead to its own stub, by the address it has in the VM.
        let chain_stubs = jit.shared.chain_stubs();
        for (ring, entries) in jit.returns.rings.iter().enumerate() {
            let chain_stub = chain_stubs.for_ring(ring);
            let mut entries = entries.iter();
            assert!(
                entries.all(|entry| entry.landing == chain_stub),
                "ring {ring}"
            );
        }
    }

    /// A landing does not look at the exec TLB, so what drops translations drops the entries,
    /// in the rings that are not selected too.
    #[test]
    fn dropping_translations_drops_the_returns_through_them() {
        const FAR: u64 = CODE_BASE + (1 << 40);
        let _guard = serialize_jit_tests();
        type Drop = fn(&mut Cpu);
        let drops: [(Drop, usize); 6] = [
            (|cpu| cpu.flush_tlb(), 0),
            (|cpu| cpu.flush_tlb_non_global(), 0),
            (|cpu| cpu.write_cr3(cpu.cr3).unwrap(), 0),
            (|cpu| cpu.invlpg(CODE_BASE), RETURN_RINGS),
            // Maybe the same large leaf.
            (|cpu| cpu.invlpg(CODE_BASE + 5 * PAGE_SIZE), RETURN_RINGS),
            (|cpu| cpu.invlpg(CODE_BASE + (1 << 41)), 2 * RETURN_RINGS),
        ];
        for (index, (drop, left)) in drops.into_iter().enumerate() {
            let mut cpu = cpu_running(&CALL_AND_RETURN);
            let mut jit = new_jit();
            for ring in 0..RETURN_RINGS {
                jit.returns.select(ring);
                for (place, rip) in [CODE_BASE, FAR].into_iter().enumerate() {
                    jit.returns.rings[ring][place] = ReturnEntry {
                        rip,
                        landing: STALE_LANDING,
                    };
                }
            }
            cpu.jit = Some(Box::new(jit));
            drop(&mut cpu);
            let stale = stale_returns(cpu.jit.as_ref().unwrap());
            assert_eq!(stale, left, "case {index}");
        }
    }

    /// Each privilege's calls are its own: a page user code calls from may not be executable by
    /// the supervisor, which would find out only at the TLB check a landing leaves out.
    #[test]
    fn the_privilege_level_and_the_shadow_stack_pick_the_return_ring() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&CALL_AND_RETURN);
        cpu.jit = Some(Box::new(new_jit()));
        let mut rings = Vec::new();
        for cpl in [0, USER_CPL] {
            for tag in [0, SHADOW_STACK_CODE_TAG] {
                cpu.set_cpl(cpl);
                cpu.set_code_tag(tag);
                assert!(!rings.contains(&cpu.return_ring), "cpl {cpl} tag {tag:#x}");
                rings.push(cpu.return_ring);
            }
        }
        cpu.set_cpl(1);
        cpu.set_code_tag(0);
        assert_eq!(cpu.return_ring, rings[0], "the supervisor's TLB half");
    }

    /// A landing leads to blocks of its own code tag, so a tag bit either has rings of its own or
    /// empties them, also one that means nothing yet, and so does another vCPU's turn.
    #[test]
    fn no_return_ring_outlives_a_change_of_code_tag_or_of_vcpu() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&CALL_AND_RETURN);
        cpu.jit = Some(Box::new(new_jit()));
        // For direct code `Cpu::return_ring` is the address in the VM.
        #[cfg(host_mmu)]
        let ring = |cpu: &Cpu| unbiased(cpu.return_ring) as *mut ReturnEntry;
        #[cfg(not(host_mmu))]
        let ring = |cpu: &Cpu| cpu.return_ring as *mut ReturnEntry;
        let stale_after = |cpu: &mut Cpu, change: &dyn Fn(&mut Cpu)| {
            cpu.set_code_tag(0);
            let selected = ring(cpu);
            // SAFETY: the ring belongs to `cpu.jit`, which stays.
            unsafe {
                (*selected).landing = STALE_LANDING;
            }
            change(cpu);
            // SAFETY: as above.
            unsafe { (*ring(cpu)).landing == STALE_LANDING }
        };
        assert!(stale_after(&mut cpu, &|cpu| cpu.set_code_tag(0)));
        for bit in (0..u64::BITS).filter(|bit| CODE_TAG_MASK & 1 << bit != 0) {
            assert!(
                !stale_after(&mut cpu, &|cpu| cpu.set_code_tag(1 << bit)),
                "bit {bit}"
            );
        }
        assert!(!stale_after(&mut cpu, &|cpu| {
            cpu.cpu_index ^= 1;
            cpu.set_code_tag(0);
        }));
    }

    #[test]
    fn a_chain_does_not_enter_a_block_whose_page_was_invalidated() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&COUNTDOWN_LOOP);
        cpu.jit = Some(Box::new(new_jit()));
        warm_up_loop(&mut cpu);
        let translated = cpu.jit.as_ref().unwrap().stats().translated;
        let flags = cpu.page_has_code.clone();
        cpu.jit
            .as_mut()
            .unwrap()
            .invalidate_page(CODE_BASE >> PAGE_SHIFT, &flags);
        steps_to_halt(&mut cpu);
        assert!(
            cpu.jit.as_ref().unwrap().stats().translated > translated,
            "the stale blocks were retranslated, not chained into"
        );
    }

    #[test]
    fn same_page_exits_are_linked_directly_once_the_successor_exists() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&COUNTDOWN_LOOP);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        assert_eq!(cpu.gpr[1], 0);
        assert_eq!(cpu.icount, COUNTDOWN_LOOP_INSNS);
        assert!(cpu.jit.as_ref().unwrap().stats().linked >= 1);
    }

    /// `install` puts a new block's own links into its code before it writes it. Without the jump
    /// in the slot the guest still runs right, only through the chain stub.
    #[test]
    fn a_new_block_jumps_straight_to_a_successor_that_exists_already() {
        let _guard = serialize_jit_tests();
        // mov eax, 7; hlt; entry: sub ecx, 1; jnz the mov; hlt
        const CODE: [u8; 12] = [
            0xb8, 0x07, 0x00, 0x00, 0x00, 0xf4, 0x83, 0xe9, 0x01, 0x75, 0xf5, 0xf4,
        ];
        const ENTRY: u64 = CODE_BASE + 6;
        let mut cpu = cpu_running(&CODE);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        assert_eq!(cpu.jit.as_ref().unwrap().stats().linked, 0);
        for new in [true, false] {
            cpu.jit.as_mut().unwrap().clear_jump_cache();
            cpu.halted = false;
            cpu.rip = ENTRY;
            (cpu.gpr[0], cpu.gpr[1]) = (0, 2);
            assert_eq!(steps_to_halt(&mut cpu), 1, "new: {new}");
            assert_eq!((cpu.gpr[0], cpu.gpr[1]), (7, 1));
        }
        assert_eq!(cpu.jit.as_ref().unwrap().stats().linked, 1);
    }

    /// The next block is generated in the lists of the last one (`arch::Scratch`), where anything
    /// left over would end up in its code. `check_relocations` compares every block the tests
    /// translate the same way.
    #[test]
    fn a_block_after_a_large_one_is_the_one_a_fresh_handle_makes() {
        // mov eax, [rsi]; jz +4; push rax; push rcx; pop rcx; pop rax; movaps xmm1, xmm0;
        // addss xmm0, [rsi]; ror eax, 3; nop
        const PIECE: [u8; 19] = [
            0x8b, 0x06, 0x74, 0x04, 0x50, 0x51, 0x59, 0x58, 0x0f, 0x28, 0xc8, 0xf3, 0x0f, 0x58,
            0x06, 0xc1, 0xc8, 0x03, 0x90,
        ];
        // add rax, rcx; jz to the hlt; mov [rdi], rax; hlt
        const SMALL: [u8; 9] = [0x48, 0x01, 0xc8, 0x74, 0x03, 0x48, 0x89, 0x07, 0xf4];
        let _guard = serialize_jit_tests();
        let jit = new_jit();
        let block_addr = jit.shared.exec_mem.base() + jit.shared.blocks_start as u64;
        let compile = |code: &[u8], decoded: &mut Decoded, scratch: &mut arch::Scratch| {
            let mut cpu = cpu_running(code);
            decode_block(
                &mut cpu,
                CODE_BASE,
                CODE_BASE,
                crate::cpu::decode::CodeMode::Long64,
                decoded,
            )
            .unwrap();
            // The code names the instructions by address: the same ones for both handles.
            arch::compile_block(
                block_addr,
                &jit.shared.segment_addrs[0],
                &decoded.insns,
                &decoded.insn_rips,
                decoded.end_rip,
                false,
                false,
                false,
                false,
                &|_| None,
                scratch,
            )
        };
        let (mut decoded, mut scratch) = (Decoded::default(), arch::Scratch::default());
        let large = compile(&PIECE.repeat(8), &mut decoded, &mut scratch);
        let large_bytes = large.code.len();
        scratch.reclaim(large);
        let small = compile(&SMALL, &mut decoded, &mut scratch);
        let fresh = compile(&SMALL, &mut decoded, &mut arch::Scratch::default());
        assert!(large_bytes > 4 * small.code.len());
        assert_eq!(decoded.insns.len(), 4);
        assert_eq!(decoded.pages, [CODE_BASE >> PAGE_SHIFT]);
        assert_eq!(small.code, fresh.code);
        assert_eq!(small.relocs, fresh.relocs);
        assert_eq!(small.body_offset, fresh.body_offset);
        let offsets = |block: &CompiledBlock| -> Vec<(u32, u64)> {
            let links = block.links.iter();
            links
                .map(|link| (link.code_offset, link.target_rip))
                .collect()
        };
        assert_eq!(offsets(&small), offsets(&fresh));
    }

    #[test]
    fn an_unchained_jit_never_links() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&COUNTDOWN_LOOP);
        cpu.jit = Some(Box::new(new_unchained_jit()));
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        assert_eq!(cpu.jit.as_ref().unwrap().stats().linked, 0);
    }

    #[test]
    fn invalidating_the_destination_unlinks_and_a_retranslation_relinks() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&COUNTDOWN_LOOP);
        cpu.jit = Some(Box::new(new_jit()));
        warm_up_loop(&mut cpu);
        let before = cpu.jit.as_ref().unwrap().stats();
        assert!(before.linked >= 1);
        let flags = cpu.page_has_code.clone();
        cpu.jit
            .as_mut()
            .unwrap()
            .invalidate_page(CODE_BASE >> PAGE_SHIFT, &flags);
        let invalidated = cpu.jit.as_ref().unwrap().stats();
        assert_eq!(invalidated.unlinked, before.linked);
        // The slots were in the page as well, so none waits to be linked again.
        assert_eq!(cpu.jit.as_ref().unwrap().link_state_len(), (0, 0));
        steps_to_halt(&mut cpu);
        assert_eq!(cpu.gpr[1], 0);
        assert_eq!(cpu.icount, COUNTDOWN_LOOP_INSNS);
        let after = cpu.jit.as_ref().unwrap().stats();
        assert!(after.linked > before.linked, "{after:?} vs {before:?}");
    }

    #[test]
    fn reset_discards_links_and_pending_entries() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&COUNTDOWN_LOOP);
        cpu.jit = Some(Box::new(new_jit()));
        warm_up_loop(&mut cpu);
        let jit = cpu.jit.as_mut().unwrap();
        assert_ne!(jit.link_state_len(), (0, 0));
        jit.reset();
        assert_eq!(jit.link_state_len(), (0, 0));
    }

    /// Instructions of the block at `CODE_BASE` that were lowered inline, not counting the final
    /// `hlt` (which always goes through the interpreter).
    fn inlined_in(code: &[u8]) -> u64 {
        let mut cpu = cpu_running(code);
        let mut jit = new_unchained_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        jit.stats().inlined
    }

    #[test]
    fn narrow_shifts_by_a_count_below_the_width_are_lowered_inline() {
        let _guard = serialize_jit_tests();
        // shr ax, 5 | shl ax, 1 | sar al, 3 | shr al, cl | shl ax, cl | sar ax, cl
        for shift in [
            &[0x66, 0xc1, 0xe8, 0x05][..],
            &[0x66, 0xd1, 0xe0],
            &[0xc0, 0xf8, 0x03],
            &[0xd2, 0xe8],
            &[0x66, 0xd3, 0xe0],
            &[0x66, 0xd3, 0xf8],
        ] {
            assert_eq!(inlined_in(&[shift, &[0xf4]].concat()), 1, "{shift:x?}");
        }
    }

    #[test]
    fn bmi_shifts_bzhi_andn_and_the_blsr_group_are_lowered_inline() {
        let _guard = serialize_jit_tests();
        for code in [
            // shlx rax, rcx, rbx | shrx eax, ecx, ebx | sarx rax, [rsi], rbx
            &[0xc4, 0xe2, 0xe1, 0xf7, 0xc1][..],
            &[0xc4, 0xe2, 0x63, 0xf7, 0xc1],
            &[0xc4, 0xe2, 0xe2, 0xf7, 0x06],
            // bzhi rax, rcx, rbx | bzhi eax, [rsi], ebx
            &[0xc4, 0xe2, 0xe0, 0xf5, 0xc1],
            &[0xc4, 0xe2, 0x60, 0xf5, 0x06],
            // andn rax, rbx, rcx | blsr rax, rcx | blsmsk eax, ecx | blsi rax, [rsi]
            &[0xc4, 0xe2, 0xe0, 0xf2, 0xc1],
            &[0xc4, 0xe2, 0xf8, 0xf3, 0xc9],
            &[0xc4, 0xe2, 0x78, 0xf3, 0xd1],
            &[0xc4, 0xe2, 0xf8, 0xf3, 0x1e],
        ] {
            assert_eq!(inlined_in(&[code, &[0xf4]].concat()), 1, "{code:x?}");
        }
    }

    #[test]
    fn bit_scans_are_lowered_inline_at_32_and_64_bits_only() {
        let _guard = serialize_jit_tests();
        for (code, inlined) in [
            // bsf rax, rcx | bsr eax, [rsi] | tzcnt rax, rcx | lzcnt eax, [rsi]
            (&[0x48, 0x0f, 0xbc, 0xc1][..], 1),
            (&[0x0f, 0xbd, 0x06], 1),
            (&[0xf3, 0x48, 0x0f, 0xbc, 0xc1], 1),
            (&[0xf3, 0x0f, 0xbd, 0x06], 1),
            // bsf ax, cx | tzcnt ax, cx | repne bsf rax, rcx
            (&[0x66, 0x0f, 0xbc, 0xc1], 0),
            (&[0x66, 0xf3, 0x0f, 0xbc, 0xc1], 0),
            (&[0xf2, 0x48, 0x0f, 0xbc, 0xc1], 0),
        ] {
            assert_eq!(inlined_in(&[code, &[0xf4]].concat()), inlined, "{code:x?}");
        }
    }

    #[test]
    fn one_operand_mul_and_imul_are_lowered_inline_at_every_size() {
        let _guard = serialize_jit_tests();
        for (code, inlined) in [
            // mul rcx | imul dword ptr [rsi] | mul ecx
            (&[0x48, 0xf7, 0xe1][..], 1),
            (&[0xf7, 0x2e], 1),
            (&[0xf7, 0xe1], 1),
            // mul cx | mul cl | div cx | div cl
            (&[0x66, 0xf7, 0xe1], 1),
            (&[0xf6, 0xe1], 1),
            (&[0x66, 0xf7, 0xf1], 1),
            (&[0xf6, 0xf1], 1),
        ] {
            assert_eq!(inlined_in(&[code, &[0xf4]].concat()), inlined, "{code:x?}");
        }
    }

    #[test]
    fn double_shifts_by_cl_or_a_nonzero_immediate_are_lowered_inline_at_32_and_64_bits_only() {
        let _guard = serialize_jit_tests();
        for (code, inlined) in [
            // shld rax, rcx, 5 | shrd dword ptr [rsi], ecx, 31 | shld rax, rcx, 1 |
            // shld rax, rcx, cl
            (&[0x48, 0x0f, 0xa4, 0xc8, 0x05][..], 1),
            (&[0x0f, 0xac, 0x0e, 0x1f], 1),
            (&[0x48, 0x0f, 0xa4, 0xc8, 0x01], 1),
            (&[0x48, 0x0f, 0xa5, 0xc8], 1),
            // an immediate that masks to zero | shld ax, cx, 5 | shld ax, cx, cl
            (&[0x48, 0x0f, 0xa4, 0xc8, 0x40], 0),
            (&[0x66, 0x0f, 0xa4, 0xc8, 0x05], 0),
            (&[0x66, 0x0f, 0xa5, 0xc8], 0),
        ] {
            assert_eq!(inlined_in(&[code, &[0xf4]].concat()), inlined, "{code:x?}");
        }
    }

    #[test]
    fn avx512_string_loop_instructions_are_lowered_inline_only_in_their_plain_forms() {
        let _guard = serialize_jit_tests();
        for (code, inlined) in [
            // vmovdqu64 zmm1, [rbx] | vmovdqu64 [rbx+64], zmm2 | vmovdqa32 ymm17, ymm18
            (&[0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x0b][..], 1),
            (&[0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x53, 0x01], 1),
            (&[0x62, 0xa1, 0x7d, 0x28, 0x6f, 0xca], 1),
            // vpxord zmm1, zmm2, [rbx] | vpcmpeqb k1, ymm16, [rbx] | vptestnmb k2, zmm3, [rbx]
            (&[0x62, 0xf1, 0x6d, 0x48, 0xef, 0x0b], 1),
            (&[0x62, 0xf1, 0x7d, 0x20, 0x74, 0x0b], 1),
            (&[0x62, 0xf2, 0x66, 0x48, 0x26, 0x13], 1),
            // kmovd eax, k1
            (&[0xc5, 0xfb, 0x93, 0xc1], 1),
            // vpxord zmm1{k1}, zmm2, zmm3 | with zeroing | vpcmpub k1, zmm1, zmm2, 4
            (&[0x62, 0xf1, 0x6d, 0x49, 0xef, 0xcb], 1),
            (&[0x62, 0xf1, 0x6d, 0xc9, 0xef, 0xcb], 1),
            (&[0x62, 0xf3, 0x75, 0x48, 0x3e, 0xca, 0x04], 1),
            // vmovdqu8 [rbx]{k1}, zmm2: a masked store to memory
            (&[0x62, 0xf1, 0x7f, 0x49, 0x7f, 0x13], 0),
            // vpxord zmm1, zmm2, [rbx]{1to16} | vpcmpeqw k1, zmm1, zmm2: a memory broadcast and
            // a word compare (`vector::evex_broadcast_form`, `vector::mask_compare_form`)
            (&[0x62, 0xf1, 0x6d, 0x58, 0xef, 0x0b], 1),
            (&[0x62, 0xf1, 0x75, 0x48, 0x75, 0xca], 1),
            // vpaddw zmm1, zmm2, [rbx] with EVEX.b: words have no broadcast (#UD on hardware)
            (&[0x62, 0xf1, 0x6d, 0x58, 0xfd, 0x0b], 0),
            // kmovw eax, k1 | kmov eax, k1 with F3 (#UD)
            (&[0xc5, 0xf8, 0x93, 0xc1], 1),
            (&[0xc5, 0xfa, 0x93, 0xc1], 0),
        ] {
            assert_eq!(inlined_in(&[code, &[0xf4]].concat()), inlined, "{code:x?}");
        }
    }

    /// The AVX forms and the broadcasts and kmovs `diff_vex` checks run inline: a memory form
    /// once the TLB is warm (the first access is the interpreter's), a register form always.
    #[test]
    fn avx_forms_broadcasts_and_kmov_run_inline() {
        use crate::cpu::CR4_OSXSAVE;
        use crate::cpu::xsave::XCR0_SUPPORTED;
        let _guard = serialize_jit_tests();
        for (instruction, interpreted_once) in [
            // vmovdqu ymm1, [rsi] | vmovdqu [rsi+32], ymm1 | vpcmpeqb ymm2, ymm1, [rsi]
            (&[0xc5, 0xfe, 0x6f, 0x0e][..], true),
            (&[0xc5, 0xfe, 0x7f, 0x4e, 0x20], true),
            (&[0xc5, 0xf5, 0x74, 0x16], true),
            // vpxor ymm1, ymm2, ymm3 | vpcmpeqb ymm1, ymm2, ymm3 | vpmovmskb eax, ymm1
            (&[0xc5, 0xed, 0xef, 0xcb], false),
            (&[0xc5, 0xed, 0x74, 0xcb], false),
            (&[0xc5, 0xfd, 0xd7, 0xc1], false),
            // vmovdqa ymm14, ymm15 | vpbroadcastb zmm1 {k1}, eax | vpbroadcastq zmm5, rax
            (&[0xc4, 0x41, 0x7d, 0x6f, 0xf7], false),
            (&[0x62, 0xf2, 0x7d, 0x49, 0x7a, 0xc8], false),
            (&[0x62, 0xf2, 0xfd, 0x48, 0x7c, 0xe8], false),
            // kmovd k1, eax | kmovb eax, k1 | kmovw k4, r10d
            (&[0xc5, 0xfb, 0x92, 0xc8], false),
            (&[0xc5, 0xf9, 0x93, 0xc1], false),
            (&[0xc4, 0xc1, 0x78, 0x92, 0xe2], false),
        ] {
            let code = [instruction, instruction, instruction, &[0xf4]].concat();
            let mut cpu = cpu_running(&code);
            cpu.cr4 |= CR4_OSXSAVE;
            cpu.xcr0 = XCR0_SUPPORTED;
            cpu.gpr[RSI] = SCRATCH;
            cpu.jit = Some(Box::new(new_jit()));
            cpu.helper_histogram = Some(Default::default());
            cpu.next_event = u64::MAX;
            steps_to_halt(&mut cpu);
            let key = decode::decode(instruction).unwrap().histogram_key();
            let interpreted = cpu.helper_histogram.as_ref().unwrap().get(&key).copied();
            assert_eq!(
                interpreted,
                interpreted_once.then_some(1),
                "{instruction:x?}"
            );
        }
    }

    /// The fast path of an inline instruction with a memory operand only runs once the TLB holds
    /// the page, which the first (interpreted) access fills: the diff corpus cannot tell a fast
    /// path that is never taken from one that is, so count the interpreter's calls.
    #[test]
    fn avx512_memory_forms_run_inline_once_the_tlb_is_warm() {
        use crate::cpu::CR4_OSXSAVE;
        use crate::cpu::xsave::XCR0_SUPPORTED;
        let _guard = serialize_jit_tests();
        // vmovdqu64 zmm1, [rsi] | vpxord zmm2, zmm1, [rsi] | vpcmpeqb k1, zmm1, [rsi]
        for instruction in [
            &[0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x0e][..],
            &[0x62, 0xf1, 0x75, 0x48, 0xef, 0x16],
            &[0x62, 0xf1, 0x75, 0x48, 0x74, 0x0e],
        ] {
            let code = [instruction, instruction, instruction, &[0xf4]].concat();
            let mut cpu = cpu_running(&code);
            cpu.cr4 |= CR4_OSXSAVE;
            cpu.xcr0 = XCR0_SUPPORTED;
            cpu.gpr[RSI] = SCRATCH;
            cpu.jit = Some(Box::new(new_jit()));
            cpu.helper_histogram = Some(Default::default());
            cpu.next_event = u64::MAX;
            steps_to_halt(&mut cpu);
            let key = decode::decode(instruction).unwrap().histogram_key();
            let interpreted = cpu.helper_histogram.as_ref().unwrap().get(&key).copied();
            assert_eq!(
                interpreted,
                Some(1),
                "only the first, TLB-cold access runs in the interpreter: {instruction:x?}"
            );
        }
    }

    #[test]
    fn adc_and_sbb_are_lowered_inline_at_every_width_and_into_memory() {
        let _guard = serialize_jit_tests();
        for code in [
            // adc rax, rcx | sbb eax, ebx | adc rax, 5 | sbb dword ptr [rbx], 1 | adc rax, [rbx]
            &[0x48, 0x11, 0xc8][..],
            &[0x19, 0xd8],
            &[0x48, 0x83, 0xd0, 0x05],
            &[0x83, 0x1b, 0x01],
            &[0x48, 0x13, 0x03],
            // adc ax, cx | sbb al, bl | adc byte ptr [rbx], 1 | sbb ah, bh
            &[0x66, 0x11, 0xc8],
            &[0x18, 0xd8],
            &[0x80, 0x13, 0x01],
            &[0x18, 0xfc],
        ] {
            assert_eq!(inlined_in(&[code, &[0xf4]].concat()), 1, "{code:x?}");
        }
    }

    #[test]
    fn rol_and_ror_are_lowered_inline_at_every_width() {
        let _guard = serialize_jit_tests();
        for (code, inlined) in [
            // rol eax, 1 | ror rdx, 25 | rol rcx, cl | ror dword ptr [rbx], 3
            (&[0xd1, 0xc0][..], 1),
            (&[0x48, 0xc1, 0xca, 0x19], 1),
            (&[0x48, 0xd3, 0xc1], 1),
            (&[0xc1, 0x0b, 0x03], 1),
            // rol ax, 1 | ror bl, cl
            (&[0x66, 0xd1, 0xc0], 1),
            (&[0xd2, 0xcb], 1),
            // rcl eax, 1: the interpreter's
            (&[0xd1, 0xd0], 0),
        ] {
            assert_eq!(inlined_in(&[code, &[0xf4]].concat()), inlined, "{code:x?}");
        }
    }

    #[test]
    fn narrow_shifts_by_a_count_at_or_above_the_width_stay_in_the_interpreter() {
        let _guard = serialize_jit_tests();
        // shr ax, 16 | shl al, 8 | shr ax, 0
        for shift in [
            &[0x66, 0xc1, 0xe8, 0x10][..],
            &[0xc0, 0xe0, 0x08],
            &[0x66, 0xc1, 0xe8, 0x00],
        ] {
            assert_eq!(inlined_in(&[shift, &[0xf4]].concat()), 0, "{shift:x?}");
        }
    }

    #[test]
    fn a_flag_write_that_a_later_instruction_overwrites_is_not_recorded() {
        let _guard = serialize_jit_tests();
        let translate = |code: &[u8]| {
            let mut cpu = cpu_running(code);
            let mut jit = new_unchained_jit();
            translate_at_code_base(&mut jit, &mut cpu);
            jit.stats().flag_records_skipped
        };
        // add rax, rcx; add rdx, rsi; hlt
        assert_eq!(translate(&[0x48, 0x01, 0xc8, 0x48, 0x01, 0xf2, 0xf4]), 1);
        // adc in between reads the first add's carry, a load in between can fault.
        assert_eq!(translate(&[0x48, 0x01, 0xc8, 0x48, 0x11, 0xf2, 0xf4]), 0);
        assert_eq!(
            translate(&[0x48, 0x01, 0xc8, 0x48, 0x8b, 0x03, 0x48, 0x01, 0xf2, 0xf4]),
            0
        );
    }

    #[test]
    fn helper_histogram_counts_the_instructions_that_reach_the_interpreter() {
        let _guard = serialize_jit_tests();
        // bsf ax, bx three times (16-bit forms have no inline lowering), then hlt.
        let bsf = [0x66, 0x0f, 0xbc, 0xc3];
        let code = [&bsf[..], &bsf, &bsf, &[0xf4, 0xf4]].concat();
        let mut cpu = cpu_running(&code);
        cpu.jit = Some(Box::new(new_jit()));
        cpu.helper_histogram = Some(Default::default());
        cpu.next_event = u64::MAX;
        steps_to_halt(&mut cpu);
        let histogram = cpu.helper_histogram.as_ref().unwrap();
        let bsf_key = decode::decode(&bsf).unwrap().histogram_key();
        assert_eq!(histogram.get(&bsf_key), Some(&3));
        let add_key = decode::decode(&[0x01, 0xd8]).unwrap().histogram_key();
        assert_eq!(histogram.get(&add_key), None, "add is lowered inline");
    }

    #[test]
    fn the_histogram_key_tells_group_opcodes_apart_but_not_unrelated_registers() {
        // shl eax, 1 and rol eax, 1 are both d1 /n.
        let shl = decode::decode(&[0xd1, 0xe0]).unwrap().histogram_key();
        let rol = decode::decode(&[0xd1, 0xc0]).unwrap().histogram_key();
        assert_ne!(shl, rol);
        // mov eax, ebx and mov ecx, ebx are one instruction as far as the histogram goes.
        let mov_a = decode::decode(&[0x89, 0xd8]).unwrap().histogram_key();
        let mov_c = decode::decode(&[0x89, 0xd9]).unwrap().histogram_key();
        assert_eq!(mov_a, mov_c);
    }

    #[test]
    fn chain_exit_after_an_rdtsc_does_not_charge_the_prepaid_instructions_twice() {
        let _guard = serialize_jit_tests();
        // mov ecx, 3; 1: sub ecx, 1; rdtsc; jnz... rdtsc clobbers eax/edx only, flags survive.
        // mov ecx, 3; 1: rdtsc; sub ecx, 1; jnz 1b; hlt
        let code = [
            0xb9, 0x03, 0x00, 0x00, 0x00, 0x0f, 0x31, 0x83, 0xe9, 0x01, 0x75, 0xf8, 0xf4,
        ];
        assert_jit_matches_interpreter(&code, |_| {});
    }

    #[test]
    fn a_full_segment_moves_on_to_the_next_one_with_its_own_prologue_copy() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&[&ADD_THEN_JMP_NEXT[..], &nops(4)[..]].concat());
        let mut jit = new_jit();
        let first = translate_at_code_base(&mut jit, &mut cpu);
        jit.state().used_bytes = SEGMENT_SIZE - CODE_HEADROOM + 1;
        let second_rip = CODE_BASE + 5;
        let second = jit.translate(&mut cpu, second_rip, second_rip).unwrap();
        assert_eq!(jit.stats().resets, 0, "other segments are still free");
        assert_eq!(
            jit.state().blocks[1].link_addr,
            jit.shared.exec_mem.base() + (SEGMENT_SIZE + jit.shared.blocks_start) as u64
        );
        assert_eq!(jit.lookup(second_rip, second_rip), Some(second));
        assert_eq!(
            jit.lookup(CODE_BASE, CODE_BASE),
            Some(first),
            "nothing was dropped"
        );
        assert_ne!(
            jit.shared.segment_addrs[0].exit_ok,
            jit.shared.segment_addrs[1].exit_ok
        );
        assert_eq!(
            jit.shared.segment_addrs[1].exit_ok - jit.shared.segment_addrs[0].exit_ok,
            SEGMENT_SIZE as u64,
            "identical prologue copies"
        );
    }

    #[test]
    fn blocks_in_later_segments_run() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&ADD_THEN_HLT);
        let jit = new_unchained_jit();
        jit.state().used_bytes = SEGMENT_SIZE * (SEGMENT_COUNT - 1) + jit.shared.blocks_start;
        cpu.jit = Some(Box::new(jit));
        cpu.gpr[0] = 1;
        cpu.gpr[1] = 2;
        steps_to_halt(&mut cpu);
        assert_eq!(cpu.gpr[0], 3);
    }

    /// `mov eax, 1; ret`
    const MOV_EAX_ONE: [u8; 6] = [0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3];
    const REWRITTEN_IMMEDIATE: u8 = 2;

    /// The immediate of the first instruction of the only block in `jit`.
    fn immediate_of_only_block(jit: &Jit) -> i64 {
        let state = jit.state();
        assert_eq!(state.blocks.len(), 1);
        state.blocks[0]._insns[0].imm
    }

    /// Another vCPU (`writer`, a handle on the same cache) rewrites the code after `translate`
    /// read it and before it registers the block, then `remark` says what else happened to the
    /// page's flag in that window. The block that ends up registered must hold the new bytes.
    fn translate_while_another_vcpu_rewrites_the_code(remark: bool) -> (i64, u64) {
        let mut cpu = cpu_running(&MOV_EAX_ONE);
        let mut jit = new_jit();
        let writer = jit.sibling();
        let page = CODE_BASE >> PAGE_SHIFT;
        BEFORE_INSTALL.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move |cpu: &mut Cpu| {
                cpu.ram[CODE_BASE as usize + 1] = REWRITTEN_IMMEDIATE;
                writer.invalidate_page(page, &cpu.page_has_code);
                if remark {
                    // A third vCPU translating the page flags it again.
                    cpu.page_has_code.set(page as usize, 1);
                }
            }));
        });
        translate_at_code_base(&mut jit, &mut cpu);
        (immediate_of_only_block(&jit), jit.stats().stale_decodes)
    }

    #[test]
    fn a_block_decoded_before_another_vcpus_write_is_not_registered_after_it() {
        let _guard = serialize_jit_tests();
        let (immediate, redecodes) = translate_while_another_vcpu_rewrites_the_code(false);
        assert_eq!(
            immediate, REWRITTEN_IMMEDIATE as i64,
            "the stale decode was kept"
        );
        assert_eq!(redecodes, 1);
    }

    #[test]
    fn the_write_is_noticed_even_when_another_translation_flagged_the_page_again() {
        let _guard = serialize_jit_tests();
        let (immediate, redecodes) = translate_while_another_vcpu_rewrites_the_code(true);
        assert_eq!(
            immediate, REWRITTEN_IMMEDIATE as i64,
            "the stale decode was kept"
        );
        assert_eq!(redecodes, 1);
    }

    /// Another vCPU's INVLPGB maps the page elsewhere while `translate` waits: the block is that
    /// of the new page, and an instruction across two pages, which is read through the page
    /// tables, is not registered as the old page's.
    #[test]
    fn a_page_remapped_while_translate_waits_is_not_what_runs() {
        use crate::cpu::test_support::{PTE_PRESENT_WRITABLE_USER, PageTables, write_pte};
        const VIRTUAL: u64 = 0x2000_0003_5000;
        const OLD_PAGE: u64 = SCRATCH + 0x4000;
        const NEW_PAGE: u64 = SCRATCH + 0x8000;
        const NEXT_PAGE: u64 = SCRATCH + 0xc000;
        const HLT: u8 = 0xf4;
        let _guard = serialize_jit_tests();
        for offset in [0, PAGE_SIZE - 2] {
            let mut cpu = cpu_running(&[HLT]);
            let mut tables = PageTables::new(&mut cpu);
            let flags = PTE_PRESENT_WRITABLE_USER;
            tables.map_4k(&mut cpu, VIRTUAL + PAGE_SIZE, NEXT_PAGE, flags);
            let entry = tables.map_4k(&mut cpu, VIRTUAL, OLD_PAGE, flags);
            for (page, value) in [(OLD_PAGE, 1), (NEW_PAGE, REWRITTEN_IMMEDIATE)] {
                let mut code = [0xb8, value, 0, 0, 0, HLT];
                if offset != 0 {
                    code[2..].fill(0);
                }
                let at = (page + offset) as usize;
                cpu.ram[at..at + code.len()].copy_from_slice(&code);
            }
            cpu.ram[NEXT_PAGE as usize..][..4].copy_from_slice(&[0, 0, 0, HLT]);
            cpu.jit = Some(Box::new(new_unchained_jit()));
            cpu.rip = VIRTUAL + offset;
            AFTER_MARK.with(|hook| {
                *hook.borrow_mut() = Some(Box::new(move |cpu: &mut Cpu| {
                    write_pte(cpu, entry, NEW_PAGE | flags);
                    cpu.take_shootdown_of(VIRTUAL);
                }));
            });
            cpu.step_block().unwrap();
            assert_eq!(cpu.gpr[0], REWRITTEN_IMMEDIATE as u64, "at {offset:#x}");
            let state = cpu.jit.as_ref().unwrap().state();
            assert!(
                state
                    .blocks
                    .iter()
                    .all(|block| block.key.0 & !PAGE_MASK == NEW_PAGE)
            );
        }
    }

    /// The case that let stale code run for good before the flag check existed: `mark_code` finds
    /// the page flagged and returns, another vCPU's write then invalidates the page and clears the
    /// flag, and only afterwards does this translation read the generation and the (new) bytes.
    /// Nothing differs for the generation check, but the block would sit on a page whose stores
    /// no longer call `code_written`.
    #[test]
    fn a_page_unflagged_after_mark_code_returned_is_flagged_again_before_a_block_is_registered() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&MOV_EAX_ONE);
        let mut jit = new_jit();
        let writer = jit.sibling();
        let page = CODE_BASE >> PAGE_SHIFT;
        cpu.mark_code(CODE_BASE);
        AFTER_MARK.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move |cpu: &mut Cpu| {
                cpu.ram[CODE_BASE as usize + 1] = REWRITTEN_IMMEDIATE;
                writer.invalidate_page(page, &cpu.page_has_code);
            }));
        });
        translate_at_code_base(&mut jit, &mut cpu);
        assert_eq!(
            cpu.page_has_code.get(page as usize),
            1,
            "a block on an unflagged page"
        );
        assert_eq!(immediate_of_only_block(&jit), REWRITTEN_IMMEDIATE as i64);
        assert_eq!(jit.stats().stale_decodes, 1);
    }

    #[test]
    fn invalidating_a_page_clears_its_code_flag_for_every_handle() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&MOV_EAX_ONE);
        let mut jit = new_jit();
        translate_at_code_base(&mut jit, &mut cpu);
        let page = (CODE_BASE >> PAGE_SHIFT) as usize;
        assert_eq!(cpu.page_has_code.get(page), 1);
        jit.sibling()
            .invalidate_page(page as u64, &cpu.page_has_code);
        assert_eq!(cpu.page_has_code.get(page), 0);
        assert_eq!(
            jit.lookup(CODE_BASE, CODE_BASE),
            None,
            "dropped for the other handle too"
        );
    }

    #[test]
    fn a_sibling_handle_runs_what_another_translated_without_translating_again() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&MOV_EAX_ONE);
        let mut jit = new_jit();
        let mut sibling = jit.sibling();
        let code = translate_at_code_base(&mut jit, &mut cpu);
        assert_eq!(sibling.lookup(CODE_BASE, CODE_BASE), Some(code));
        assert_eq!(sibling.stats().translated, 1);
        assert_eq!(jit.stats().translated, 1);
    }

    #[test]
    fn a_flush_by_one_handle_empties_the_jump_cache_of_the_other() {
        let _guard = serialize_jit_tests();
        let mut cpu = cpu_running(&MOV_EAX_ONE);
        let mut jit = new_jit();
        let mut sibling = jit.sibling();
        translate_at_code_base(&mut jit, &mut cpu);
        assert!(sibling.lookup(CODE_BASE, CODE_BASE).is_some());
        jit.reset();
        sibling.sync();
        assert!(sibling.jump_cache.iter().all(|slot| slot.code_addr == 0));
        assert_eq!(sibling.lookup(CODE_BASE, CODE_BASE), None);
    }
}

#[cfg(test)]
mod shared_tests;
