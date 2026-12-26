//! The WebAssembly backend's code cache and `Cpu::step_block`. Same job as `native.rs`, much less
//! machinery: there is no executable buffer to manage, no code to patch and no second thread to
//! share it with. A block is a function in a module (`emit_wasm`, `wasm_encode`); the host turns
//! the module's bytes into functions in the emulator's function table (`host_jit_compile`,
//! implemented by `www/jit_host.js`) and a block is then called through its table slot like any
//! function pointer: on wasm32 a pointer to a function is its table index.
//!
//! Compiling costs the engine ~38 µs a block on the thread that does it (V8: making the module,
//! instantiating it, and compiling the function on its first call), so a block is only compiled
//! once its first instruction has run `COMPILE_THRESHOLD` times in the interpreter; until then
//! `step_block` interprets one instruction. Tests build with a threshold of zero.
//!
//! Where the host has a compile worker (V8 only, see `www/jit_host.js`), a hot block's function
//! is generated here and queued (`State::pending`), and the queued blocks go to the worker as one
//! module (`host_jit_submit`) while it has none of ours, so they batch up while it is busy. The
//! block runs in the interpreter until the worker is done (`host_jit_ready`, or `PATIENCE`); then
//! `host_jit_compile` makes the same bytes into a module here, which V8 serves from its
//! process-wide cache already compiled, for about a microsecond a block. Batching and the worker
//! together took the Alpine demo's boot to `Run /init` from 5.4 to 3.7 s under Node
//! (docs/plans/13-web.md). Without a worker, `host_jit_submit` refuses and every block is
//! compiled here as it gets hot, in a module of its own.
//!
//! There is no code to patch, so the native backends' direct links become link cells: memory a
//! block's same-page exits read the successor's table slot from (`emit_wasm::LINK_CELL_BLOCK`),
//! filled by the linking chain stub. A linked transition skips the stub's TLB probe and jump
//! cache, and each exit gets an indirect call site of its own instead of the stub's one shared
//! site (likely why two blocks jumping to each other went from 23 to 12 ns per round trip).
//!
//! The table belongs to one instance, so a second thread (a wasm worker) cannot call the blocks of
//! the first: with this backend the vCPUs always take turns on one thread (`runs_on_threads`).
//! That is also why the jump cache is one table shared by every handle, with no locking: generated
//! code (the chain stub) reads it too.

#[cfg(freestanding)]
use crate::prelude::*;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use core::cell::UnsafeCell;
use core::mem::{offset_of, size_of};
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use super::blocks::{
    BlockKey, CODE_TAG_MASK, Decoded, JUMP_CACHE_BITS, MAX_INSNS, NO_SECOND_PAGE, PAGE_MASK,
    PAGE_SHIFT, PAGE_SIZE, SLOT_BLOCK_BITS, SLOT_BLOCK_MASK, STRADDLER_TAG, decode_block,
    flag_dead_exits, jump_cache_hash,
};
use super::emit_wasm::{self, Addrs, ChainTables, FusedHost, LINK_CELL_SIZE, link_cells_for};
use super::helpers;
use super::wasm_encode::{self, Calls, Code, ImportSlots, op};
use crate::cpu::decode::Insn;
use crate::cpu::exception::Exception;
use crate::cpu::mem::AccessKind;
use crate::cpu::modes::JitMode;
use crate::cpu::{Cpu, USER_CPL};
use crate::ram::CodePages;
use crate::sync::{Arc, Mutex};

#[link(wasm_import_module = "host")]
unsafe extern "C" {
    /// Instantiates the module at `ptr..ptr + len` against the emulator's memory and function
    /// table and puts its exports "0" to `count - 1` in table slots, whose numbers it writes to
    /// `slots`. Returns 0, or -1 if the engine refused the module.
    /// `ticket` is the one `host_jit_submit` returned for the module, or -1: the compile worker
    /// warms up only blocks installed here and not released since.
    fn host_jit_compile(
        ptr: *const u8,
        len: usize,
        slots: *mut u32,
        count: usize,
        ticket: i32,
    ) -> i32;
    /// Gives a slot back; the host empties it so the engine can free the instance.
    fn host_jit_release(slot: i32);
    /// Nonzero if blocks may chain through the tail-calling stubs. An engine that cannot compile
    /// tail calls refuses the stubs, which `Jit::new` handles, but one that compiles them and then
    /// dies running them cannot be probed for: the page has to know (JavaScriptCore on an iPad,
    /// docs/plans/28-apple.md, "WebKitEngine on devices").
    fn host_jit_chaining() -> i32;
    /// Nonzero if the engine frees an instance that imports the function table once nothing else
    /// holds it: block modules then import it, for direct linked exits
    /// (`wasm_encode::module_of_functions`).
    fn host_jit_table_imports_freed() -> i32;
    /// Nonzero if the host has a compile worker, which warms the blocks it compiles up
    /// (`Code::enter_unless_warming`).
    fn host_jit_compile_worker() -> i32;
    /// Hands a copy of the module to the host's compile worker and returns a ticket, or -1 when
    /// there is no compile worker or it has no room: the module is then compiled at once.
    fn host_jit_submit(ptr: *const u8, len: usize) -> i32;
    /// Whether the compile worker is done with `ticket` (or the host gave up waiting for it).
    fn host_jit_ready(ticket: i32) -> i32;
}

/// Times the first instruction of a block must run in the interpreter before the block is
/// compiled. The engine needs tens of microseconds per module, so this is what keeps the cold
/// start-up code of a boot (most of it runs once) from being slower than interpreting it.
const COMPILE_THRESHOLD: u32 = 40;
/// `COMPILE_THRESHOLD` once a compile worker takes modules (`State::pump`): compiling then costs
/// this thread a few microseconds a block instead of ~38, and the Alpine boot to `Run /init`
/// took 3.7 s at 10 against 4.0 at 40 (3 and 5 were slower again: more code compiled that runs
/// only a few times).
const COMPILE_THRESHOLD_WITH_WORKER: u32 = 10;
/// A `Heat` count that means the engine refused this block: it is interpreted from now on.
const NEVER_COMPILE: u32 = u32::MAX;
const HEAT_BITS: usize = 16;

/// Most blocks one cache holds. Every block is a live function in the engine (about 10 KB of V8's
/// memory each, mostly Liftoff code), so this bounds that memory; the validity table is this
/// long. A full cache makes room (`State::make_room`) by recycling the blocks invalidated since,
/// then by evicting the pages that were not used lately, and is flushed whole only when neither
/// frees enough.
///
/// A boot's code outgrows 2^16 blocks: the KDE live ISO's early userspace flushed a cache of that
/// size six times in 145 s and spent the time recompiling the same code.
const MAX_BLOCKS: usize = 1 << 17;
/// Most bytes of generated function bodies the valid blocks may hold together; past it the cache
/// makes room as when it has no index left. What a block costs the engine follows its code: V8
/// keeps about 8 bytes of code and metadata per byte of a body while the cache fills, and up to
/// 15 under constant churn. Blocks of ordinary guest code are small (about 1 KB: the KDE live
/// ISO filled `MAX_BLOCKS` with about 10 KB of V8's memory a block), but the UEFI app's JIT, run
/// inside the page's machine, generates code whose translations average 3 KB: with only the
/// block limit the outer cache held 3 GB of the engine's memory before it was full, and with
/// this about 1 GB at 64 MiB. Sized so ordinary code still reaches `MAX_BLOCKS` first: at 1 KB a
/// block the KDE live ISO fills the block limit before this, as it did before there was a budget,
/// where 64 MiB would have cut it back to about 2^16 blocks, the size that made it flush six times
/// in 145 s. Only code averaging over `ORDINARY_BLOCK_BYTES` a block, like the UEFI app's
/// translations, is bounded by bytes. Half of 64 MiB made the UEFI app compile three times as
/// many blocks.
const MAX_CODE_BYTES: usize = MAX_BLOCKS * ORDINARY_BLOCK_BYTES;
/// The size of an ordinary guest block's function body, rounded up (the KDE live ISO's average).
const ORDINARY_BLOCK_BYTES: usize = 1 << 10;
/// Making room must free at least 1/`RECLAIM_MIN_FRACTION` of the cache, of its indices and of its
/// `MAX_CODE_BYTES`: every way of doing it scans every block, so it must free enough of them to
/// pay for the next scan.
const RECLAIM_MIN_FRACTION: usize = 8;
/// Blocks among the last 1/`RECENT_FRACTION` of the live blocks' translations count as recently
/// used when cold pages are evicted (`State::evict_cold_pages`): they were hot enough to compile
/// just now, and most were never looked up through the jump cache (linked exits skip it).
const RECENT_FRACTION: u64 = 4;
const _: () = assert!(MAX_BLOCKS as u64 <= 1 << SLOT_BLOCK_BITS);
const _: () = assert!(LINK_CELL_SIZE as usize == size_of::<AtomicU64>());

/// What the probe module returns.
const PROBE_RESULT: i64 = 0x7e57_ab1e;

/// Most blocks one module holds. A module costs the engine a fixed amount on top of its
/// functions (13 µs a block alone, 1 µs a block at 64 in V8, docs/plans/13-web.md); a batch is
/// rarely full, 128 and 256 measured the same.
const MAX_BATCH_BLOCKS: usize = 64;
/// Modules handed to the compile worker and not installed yet. Blocks that get hot while this
/// many are out wait in `State::queued` and go out together in the next module. One is what
/// batches them best: the Alpine boot to `Run /init` took 4.0 s at one (64 blocks a module),
/// 4.1 s at two, 4.2 s at four (16 a module) and 5.1 s at 64 modules of one block.
const MAX_IN_FLIGHT: usize = 1;
/// Passes through a pending block the interpreter may make before this thread stops waiting for
/// the compile worker and instantiates the block's module itself: `PATIENCE` times the block's
/// instruction count in steps, at its first instruction or inside it, so a loop within the block
/// runs out of patience as soon as passes through all of it would. The worker can be
/// milliseconds behind in a burst of new blocks, and a hot loop runs thousands of times in that.
/// The engine then reuses what the worker already compiled, or compiles just the functions that
/// run. Unbatched, waiting for the worker alone was no faster than compiling here; 4 to 32 measured
/// within noise of each other.
const PATIENCE: u32 = 8;

/// The physical page numbers a block with this key decoded bytes from.
fn block_pages(key: BlockKey) -> impl Iterator<Item = u64> {
    let (phys_addr, second_page) = key;
    core::iter::once((phys_addr & !CODE_TAG_MASK) >> PAGE_SHIFT)
        .chain((second_page != NO_SECOND_PAGE).then_some(second_page >> PAGE_SHIFT))
}

/// The table slots of `module`'s `count` functions, or `None` if the engine refused it. `ticket` is
/// the compile worker's, if it had the module.
fn compile_functions(module: &[u8], count: usize, ticket: Option<u32>) -> Option<Vec<u32>> {
    const NO_TICKET: i32 = -1;
    let mut slots = vec![0u32; count];
    // SAFETY: the host only reads the bytes and writes `count` slots during the call.
    let status = unsafe {
        host_jit_compile(
            module.as_ptr(),
            module.len(),
            slots.as_mut_ptr(),
            count,
            ticket.map_or(NO_TICKET, |ticket| ticket as i32),
        )
    };
    (status == 0).then_some(slots)
}

fn compile_module(module: &[u8]) -> Option<u32> {
    compile_functions(module, 1, None).map(|slots| slots[0])
}

fn release_slot(slot: u32) {
    // SAFETY: `slot` came from `host_jit_compile` and is released once.
    unsafe { host_jit_release(slot as i32) };
}

/// Whether the host compiles and runs generated modules, by doing it with the smallest one: a
/// function that returns a constant. Cached, so the host sees one probe however many machines are
/// built.
pub(crate) fn probe() -> bool {
    static RESULT: AtomicU8 = AtomicU8::new(PROBE_UNKNOWN);
    const PROBE_UNKNOWN: u8 = 0;
    const PROBE_WORKS: u8 = 1;
    const PROBE_FAILS: u8 = 2;
    match RESULT.load(Ordering::Relaxed) {
        PROBE_WORKS => return true,
        PROBE_FAILS => return false,
        _ => {}
    }
    let mut code = Code::default();
    code.i64_const(PROBE_RESULT).op(op::END);
    let works = compile_module(&probe_module(&code.bytes)).is_some_and(|slot| {
        let block: extern "C" fn(*mut Cpu) -> u64 = unsafe { core::mem::transmute(slot as usize) };
        let result = block(core::ptr::null_mut());
        release_slot(slot);
        result == PROBE_RESULT as u64
    });
    RESULT.store(
        if works { PROBE_WORKS } else { PROBE_FAILS },
        Ordering::Relaxed,
    );
    works
}

/// A block module of one `(cpu) -> i64` function with no locals whose body is `code`. Its
/// imports name slot 0, which the host binds to a function that throws: the code must call none.
fn probe_module(code: &[u8]) -> Vec<u8> {
    let function = wasm_encode::Function {
        type_index: wasm_encode::BLOCK_TYPE,
        code,
        hints: &[],
        i32_locals: 0,
        i64_locals: 0,
        v128_locals: 0,
    };
    wasm_encode::module_of_functions(
        &[function],
        &Calls::Imported([0; wasm_encode::import::COUNT]),
    )
}

/// Whether the host compiles fixed-width SIMD (`v128`): a block function that does a 16-byte
/// load, a byte compare and a bitmask. Without it the vector lowerings that need it are not
/// generated (`Addrs::simd`), since one refused module leaves all its blocks interpreted.
fn probe_simd() -> bool {
    use wasm_encode::simd;
    let mut code = Code::default();
    code.i32_const(0)
        .simd_mem(simd::V128_LOAD, 0)
        .i32_const(0)
        .simd_mem(simd::V128_LOAD, 0)
        .simd(simd::I8X16_EQ)
        .simd(simd::I8X16_BITMASK)
        .op(op::I64_EXTEND_I32_U)
        .op(op::END);
    compile_module(&probe_module(&code.bytes)).is_some_and(|slot| {
        release_slot(slot);
        true
    })
}

/// Makes every `Jit` built after it compute FMAs as on an engine whose relaxed_madd rounds twice.
#[cfg(test)]
pub(crate) static EMULATE_FUSED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// How FMAs are computed: whether relaxed_madd and relaxed_nmadd exist here and round once, by
/// running them where that shows. The specification leaves the choice to the engine but fixes it
/// for the whole execution environment, so it holds for all code compiled later. The operands
/// come from memory, where no engine folds them.
fn probe_fused() -> FusedHost {
    use wasm_encode::simd;
    const SINGLE_STEP: f32 = 1.0 / (1 << 12) as f32;
    const DOUBLE_STEP: f64 = 1.0 / (1 << 27) as f64;
    // (1 + s)^2 - (1 + 2s) is s^2, which rounding the square first loses
    let singles = [1.0 + SINGLE_STEP, 1.0 + 2.0 * SINGLE_STEP].map(|x| [x; 4]);
    let doubles = [1.0 + DOUBLE_STEP, 1.0 + 2.0 * DOUBLE_STEP].map(|x| [x; 2]);
    let single_square = (SINGLE_STEP * SINGLE_STEP).to_bits();
    let double_square = (DOUBLE_STEP * DOUBLE_STEP).to_bits();
    #[cfg(test)]
    if EMULATE_FUSED.load(Ordering::Relaxed) {
        return FusedHost::Emulated;
    }
    let mut code = Code::default();
    for (operands, negate, forms, equal, bits) in [
        (
            singles.each_ref().map(|x| x.as_ptr() as usize as u32),
            simd::F32X4_NEG,
            [simd::F32X4_RELAXED_MADD, simd::F32X4_RELAXED_NMADD],
            simd::I32X4_EQ,
            [single_square; 4],
        ),
        (
            doubles.each_ref().map(|x| x.as_ptr() as usize as u32),
            simd::F64X2_NEG,
            [simd::F64X2_RELAXED_MADD, simd::F64X2_RELAXED_NMADD],
            simd::I64X2_EQ,
            [
                double_square as u32,
                (double_square >> u32::BITS) as u32,
                double_square as u32,
                (double_square >> u32::BITS) as u32,
            ],
        ),
    ] {
        let [factor, addend] = operands;
        let expected = bits
            .iter()
            .rev()
            .fold(0, |value, &dword| value << u32::BITS | dword as u128);
        for (form, negated) in forms.into_iter().zip([false, true]) {
            for _ in 0..2 {
                code.i32_const(0).simd_mem(simd::V128_LOAD, factor);
            }
            code.i32_const(0).simd_mem(simd::V128_LOAD, addend);
            // madd: s^2 = x * x + -y; nmadd: -s^2 = -(x * x) + y
            if !negated {
                code.simd(negate);
            }
            code.simd(form);
            if negated {
                code.simd(negate);
            }
            code.v128_const(expected).simd(equal);
        }
    }
    code.simd(simd::V128_AND)
        .simd(simd::V128_AND)
        .simd(simd::V128_AND)
        .simd(simd::I32X4_ALL_TRUE)
        .op(op::I64_EXTEND_I32_U)
        .op(op::END);
    let fused = compile_module(&probe_module(&code.bytes)).is_some_and(|slot| {
        // SAFETY: the slot holds the `(cpu) -> i64` function just compiled, which reads only the
        // arrays above.
        let function: extern "C" fn(*mut Cpu) -> u64 =
            unsafe { core::mem::transmute(slot as usize) };
        let result = function(core::ptr::null_mut());
        release_slot(slot);
        result == 1
    });
    if fused {
        FusedHost::Relaxed
    } else {
        FusedHost::Emulated
    }
}

/// A function pointer on wasm32 is an index into the function table, which is how generated
/// code names the helpers.
fn addrs(shared: &SharedJit) -> Addrs {
    Addrs {
        calls: shared.calls,
        out: shared.out.as_ptr() as usize as u32,
        chain: shared.chain_slot,
        chain_link: shared.chain_link_slot,
        jump_targets: shared.jump_targets_address(),
        simd: shared.simd,
        fused: shared.fused,
        warmable: shared.warmable.load(Ordering::Relaxed),
        crc32c_tables: crate::cpu::crc32c_tables().as_ptr() as usize as u32,
    }
}

/// The table slots of the `wasm_encode::import` functions, in that order: the helpers, and the
/// stubs `Jit::new` made (0 for those it did not).
fn import_slots(chain: u32, chain_link: u32, dispatch: u32) -> ImportSlots {
    use wasm_encode::import;
    let slot = |function: *const ()| function as usize as u32;
    let mut slots = [0; import::COUNT];
    slots[import::EXEC as usize] = slot(helpers::helper_exec as *const ());
    slots[import::LOAD as usize] = slot(helpers::helper_load_via_out as *const ());
    slots[import::STORE as usize] = slot(helpers::helper_store_x64 as *const ());
    slots[import::LOAD_STACK as usize] = slot(helpers::helper_load_stack_via_out as *const ());
    slots[import::STORE_STACK as usize] = slot(helpers::helper_store_stack_x64 as *const ());
    slots[import::COND as usize] = slot(helpers::helper_cond as *const ());
    slots[import::ROTATE_FLAGS as usize] = slot(helpers::helper_set_rotate_flags as *const ());
    slots[import::WHOLE_VECTOR as usize] = slot(helpers::helper_whole_vector as *const ());
    slots[import::MATERIALIZE_FLAGS as usize] =
        slot(helpers::helper_materialize_flags as *const ());
    slots[import::RDTSC as usize] = slot(helpers::helper_rdtsc as *const ());
    slots[import::PAUSE as usize] = slot(helpers::helper_pause as *const ());
    slots[import::STI as usize] = slot(helpers::helper_sti as *const ());
    slots[import::CHAIN as usize] = chain;
    slots[import::CHAIN_LINK as usize] = chain_link;
    slots[import::DISPATCH as usize] = dispatch;
    slots[import::TLB_ENTRY as usize] = slot(helpers::helper_tlb_entry as *const ());
    slots
}

/// One slot of the direct-mapped jump cache. `#[repr(C)]` with a power-of-two size because the
/// chain stub (`emit_wasm::compile_chain_stub`) indexes the table and reads these fields at the
/// offsets `ChainTables` is given. `slot == 0` is empty: table slot 0 is the null function and
/// never holds a block.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct JumpEntry {
    rip: u64,
    phys_addr: u64,
    /// Index of the block in `State::blocks`; for a straddler the physical page number of its
    /// second page sits above `SLOT_BLOCK_BITS`, as in `native.rs`. The stub reads only the low
    /// word, which is the index: a straddler's `phys_addr` is tagged, so it never gets that far.
    block: u64,
    slot: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<JumpEntry>().is_power_of_two());

/// The jump cache. Read and written by `Jit` and read by generated code, none of which can run at
/// the same time as another vCPU thread (see the module docs).
struct JumpCache(Box<[UnsafeCell<JumpEntry>]>);

// SAFETY: one thread at a time uses a wasm-backed `Jit`.
unsafe impl Sync for JumpCache {}

impl JumpCache {
    fn new() -> JumpCache {
        JumpCache(
            (0..1 << JUMP_CACHE_BITS)
                .map(|_| UnsafeCell::new(JumpEntry::default()))
                .collect(),
        )
    }

    fn get(&self, rip: u64) -> JumpEntry {
        unsafe { *self.0[jump_cache_hash(rip)].get() }
    }

    fn set(&self, rip: u64, entry: JumpEntry) {
        unsafe { *self.0[jump_cache_hash(rip)].get() = entry };
    }

    fn clear(&self) {
        for entry in self.0.iter() {
            unsafe { *entry.get() = JumpEntry::default() };
        }
    }

    fn base(&self) -> u32 {
        self.0.as_ptr() as usize as u32
    }
}

/// How many times the first instruction of a block at `phys` has run in the interpreter.
#[derive(Clone, Copy, Default)]
struct Heat {
    phys: u64,
    count: u32,
}

/// One translated block. An invalidated one gives its table slot back at once
/// (`State::invalidate_blocks_of`) but keeps its index (cleared in `SharedJit::valid`) until the
/// cache fills up; then `State::reclaim` frees what its code pointed into and hands the index to a
/// new block. `slot` is 0 from the invalidation on.
struct Block {
    key: BlockKey,
    /// `JitStats::translated` when the block was registered: its age, for eviction.
    born: u64,
    /// The function table slot the block's function occupies, or 0 once it is invalid.
    slot: u32,
    /// The size of its function body, counted in `State::code_bytes` while it is valid.
    code_bytes: u32,
    /// Generated code calls `helper_exec` with the address of one of these, so they must outlive
    /// the code. Heap storage keeps the addresses stable when `blocks` reallocates.
    _insns: Box<[Insn]>,
    /// The block's link cells (`emit_wasm::LINK_CELL_BLOCK`), written by the linking chain stub
    /// and read by the block's exits; same lifetime rule as `_insns`. Empty for a straddling
    /// block, whose exits are never linked.
    _links: Box<[AtomicU64]>,
}

/// A block whose function is generated but not installed: queued, or in a module the compile
/// worker has. Holds what the code points into (`Block::_insns`, `Block::_links`) from the moment
/// the code is generated.
struct PendingBlock {
    /// Matches `Pending::serial` for as long as the block may still be installed.
    serial: u64,
    phys_addr: u64,
    pages: Vec<u64>,
    insns: Box<[Insn]>,
    links: Box<[AtomicU64]>,
    compiled: emit_wasm::CompiledBlock,
}

/// The `State::pending` entry of a block.
struct Pending {
    /// Physical address just past the block's last instruction (same page as its start).
    end: u64,
    serial: u64,
    /// Guest instructions in it.
    insns: u32,
    /// Its instructions the interpreter ran while it was pending (`PATIENCE`).
    steps: u32,
}

/// One module handed to the compile worker: the blocks' functions in order, exported as "0", "1"...
struct Batch {
    ticket: Option<u32>,
    module: Vec<u8>,
    blocks: Vec<PendingBlock>,
}

/// Where a physical address stands against the pending blocks.
enum PendingAt {
    /// A pending block starts there.
    Head,
    /// It is inside the pending block starting at this address, past its first instruction.
    Inside(u64),
    Outside,
}

/// The jump targets (`emit_wasm::JUMP_TARGET_RIP`): pairs of a guest rip and a word. Made and read
/// by generated code only, under the `Cpu::jump_stamp` that names the translations and the mode
/// of the vCPU running it, and emptied here whenever a block's slot is given back.
struct JumpTargets(Box<[UnsafeCell<[u64; 2]>]>);

const _: () = assert!(size_of::<[u64; 2]>() == 1 << emit_wasm::JUMP_TARGET_SHIFT);

// SAFETY: one thread at a time uses a wasm-backed `Jit`.
unsafe impl Sync for JumpTargets {}

impl JumpTargets {
    fn new() -> JumpTargets {
        JumpTargets(
            (0..1 << emit_wasm::JUMP_TARGET_BITS)
                .map(|_| UnsafeCell::new([0; 2]))
                .collect(),
        )
    }

    /// No stamp is zero, so an entry of zeros matches nothing.
    fn clear(&self) {
        for entry in self.0.iter() {
            unsafe { *entry.get() = [0; 2] };
        }
    }

    fn base(&self) -> u32 {
        self.0.as_ptr() as usize as u32
    }
}

/// `Cpu::jump_stamp` above the slot (`emit_wasm::JUMP_TARGET_SLOT_BITS`), from its low bit up:
/// the TLB half, the JIT mode, the vCPU (time-shared ones use one table) and, in the rest, the
/// generation of the translations.
const STAMP_USER: u64 = 1 << emit_wasm::JUMP_TARGET_SLOT_BITS;
const STAMP_FLAT32: u64 = STAMP_USER << 1;
const STAMP_VCPU_SHIFT: u32 = emit_wasm::JUMP_TARGET_SLOT_BITS + 2;
const STAMP_VCPU_BITS: u32 = 10;
const STAMP_GENERATION_SHIFT: u32 = STAMP_VCPU_SHIFT + STAMP_VCPU_BITS;
pub(super) const LAST_GENERATION: u32 = u32::MAX >> (STAMP_GENERATION_SHIFT - u32::BITS);
const _: () = assert!(crate::machine::MAX_CPUS <= 1 << STAMP_VCPU_BITS);
/// Slots are table indices: those of the live blocks, of some dead ones, and of the emulator's own
/// functions.
const _: () = assert!(MAX_BLOCKS * 16 <= 1 << emit_wasm::JUMP_TARGET_SLOT_BITS);

/// Stands in for the host's compile worker in tests: modules are done only when the test says
/// (`Jit::finish_compiles`), or after `finish_after_polls` asks.
#[cfg(test)]
#[derive(Default)]
struct FakeCompiler {
    submitted: u32,
    /// Tickets below this are done.
    finished: u32,
    finish_after_polls: Option<u32>,
    polls: u32,
}

/// A vCPU's handle on the code cache. The cache itself (`SharedJit`) belongs to the machine and
/// every handle (`sibling`) shares it.
pub(crate) struct Jit {
    shared: Arc<SharedJit>,
}

struct SharedJit {
    /// Per block index: 1 while the block may run, 0 once its page was written (or after a flush).
    valid: Box<[AtomicU8]>,
    jump_cache: JumpCache,
    jump_targets: JumpTargets,
    /// Table slot of the chain stub, or 0 without chaining.
    chain_slot: u32,
    /// Table slot of the linking chain stub, or 0 when exits are not linked.
    chain_link_slot: u32,
    /// Table slot of the dispatcher (`emit_wasm::compile_dispatch`), 0 when exits are not linked
    /// or block modules import the table.
    dispatch_slot: u32,
    /// How block code calls the helpers and stubs, through the table or as imports
    /// (`host_jit_table_imports_freed`), which decides what a block module imports.
    calls: Calls,
    /// The host compiles fixed-width SIMD (`probe_simd`).
    simd: bool,
    /// `probe_fused`.
    fused: FusedHost,
    /// Blocks get the way out that the compile worker warms them up by
    /// (`Code::enter_unless_warming`). Without a worker it would only cost every block a branch.
    warmable: AtomicBool,
    /// Counts `invalidate_page` calls: a translation decodes outside the lock, so it compares this
    /// before and after to see a write to a page it read (see `native.rs`).
    invalidations: AtomicU64,
    /// Where the generated code's slow-path loads leave their value. One slot is enough: the
    /// helper returns before anything else reads it.
    out: Box<AtomicU64>,
    compile_threshold: AtomicU32,
    /// `JitStats::block_calls` and `JitStats::block_insns`, counted outside the lock because
    /// `step_block` adds to them on every call.
    block_calls: AtomicU64,
    block_insns: AtomicU64,
    /// `JitStats::cold_steps`, outside the lock for the same reason.
    cold_steps: AtomicU64,
    #[cfg(test)]
    test_block_limit: core::sync::atomic::AtomicUsize,
    /// Overrides the number of dead blocks `State::make_room` needs to recycle, when not 0.
    #[cfg(test)]
    test_reclaim_minimum: core::sync::atomic::AtomicUsize,
    #[cfg(test)]
    test_code_budget: core::sync::atomic::AtomicUsize,
    #[cfg(test)]
    fake_compiler: Mutex<Option<FakeCompiler>>,
    state: Mutex<State>,
}

struct State {
    blocks: Vec<Block>,
    /// Indices of `blocks` that `reclaim` freed, for `register` to reuse.
    free: Vec<u32>,
    /// Indices of invalidated blocks not freed yet: their slots are gone, but generated code that
    /// is still running may point into their `Block::_insns` and `Block::_links`.
    dead: Vec<u32>,
    /// Every live block by `BlockKey`.
    block_map: BTreeMap<BlockKey, u32>,
    /// What the function bodies of the valid blocks add up to (`MAX_CODE_BYTES`).
    code_bytes: usize,
    /// Physical page number -> blocks that decoded bytes from it.
    page_blocks: BTreeMap<u64, Vec<u32>>,
    heat: Box<[Heat]>,
    /// `MachineConfig::jit_cache`: the code earlier runs compiled, which compiles here the first
    /// time it runs instead of after `COMPILE_THRESHOLD` runs (`wasm_persist`).
    persistent: Option<Arc<super::wasm_persist::PersistentCache>>,
    /// Blocks generated but not installed, by physical address. A block is installed only while
    /// its entry is here with its serial: a write to its page (`Jit::invalidate_page`) or a flush
    /// removes the entry, and its function, compiled from the old bytes, is then thrown away when
    /// its module comes back. Straddlers are never pending: they are compiled at once.
    pending: BTreeMap<u64, Pending>,
    /// Pending blocks not handed out yet, waiting for room in `in_flight`.
    queued: Vec<PendingBlock>,
    /// Modules the compile worker has, in the order they were handed out (it finishes them in
    /// that order).
    in_flight: VecDeque<Batch>,
    next_serial: u64,
    /// Every block compiled, dead ones too: its counters stay readable.
    #[cfg(jit_profile)]
    profiles: Vec<super::profile::BlockProfile>,
    /// The bytes of the block being translated (`BlockProfile::guest`).
    #[cfg(jit_profile)]
    profile_guest: Vec<u8>,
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
    /// Times the whole cache was flushed because it was full.
    pub resets: u64,
    /// Invalidated blocks whose index and slot were reused (`State::reclaim`) instead of flushing.
    pub recycled: u64,
    /// Times a full cache evicted its cold pages (`State::evict_cold_pages`).
    pub evicted_pages: u64,
    /// Times `step_block` entered generated code, and the guest instructions those calls
    /// retired (chained successors included): their ratio is how far a chain gets before it
    /// comes back to the run loop.
    pub block_calls: u64,
    pub block_insns: u64,
    /// Lazy-flag records left out of compiled blocks as dead.
    pub flag_records_skipped: u64,
    /// Decodes thrown away because the page was written before the block was registered.
    pub stale_decodes: u64,
    /// Blocks the host refused to instantiate; they run in the interpreter.
    pub compile_failures: u64,
    /// Guest instructions the interpreter ran because their block was not hot yet (or its
    /// module was not ready).
    pub cold_steps: u64,
    /// Modules instantiated for blocks; fewer than `translated` when modules hold several.
    pub modules: u64,
    /// Modules handed to the compile worker.
    pub submitted: u64,
    /// Modules this thread instantiated before the compile worker was done (`PATIENCE`).
    pub impatient: u64,
    /// Generated blocks thrown away before they were installed: their page was written, or the
    /// cache was flushed, while their module was being compiled.
    pub abandoned: u64,
}

/// What `Jit::install` and `Jit::enqueue` found.
enum Install {
    Ready(u32),
    /// The block waits for its module (`State::pending`).
    Queued,
    /// A page the decode read was written since: decode again.
    Stale,
    /// No room for another block: flush the cache, then decode again.
    Full,
    /// The host refused the module.
    Refused,
}

impl SharedJit {
    fn lock(&self) -> impl core::ops::DerefMut<Target = State> + '_ {
        self.state.lock().unwrap()
    }

    fn block_limit(&self) -> usize {
        #[cfg(test)]
        return self
            .test_block_limit
            .load(Ordering::Relaxed)
            .min(MAX_BLOCKS);
        #[cfg(not(test))]
        MAX_BLOCKS
    }

    fn code_budget(&self) -> usize {
        #[cfg(test)]
        return self
            .test_code_budget
            .load(Ordering::Relaxed)
            .min(MAX_CODE_BYTES);
        #[cfg(not(test))]
        MAX_CODE_BYTES
    }

    /// Dead blocks a full cache must have to be recycled instead of flushed.
    fn reclaim_minimum(&self) -> usize {
        #[cfg(test)]
        if let minimum @ 1.. = self.test_reclaim_minimum.load(Ordering::Relaxed) {
            return minimum;
        }
        self.block_limit().div_ceil(RECLAIM_MIN_FRACTION)
    }

    /// The ticket of `module` at the compile worker, or `None` if it should be compiled now.
    fn submit(&self, module: &[u8]) -> Option<u32> {
        #[cfg(test)]
        if let Some(fake) = self.fake_compiler.lock().unwrap().as_mut() {
            fake.submitted += 1;
            return Some(fake.submitted - 1);
        }
        // SAFETY: the host copies the bytes during the call.
        let ticket = unsafe { host_jit_submit(module.as_ptr(), module.len()) };
        u32::try_from(ticket).ok()
    }

    fn ready(&self, ticket: u32) -> bool {
        #[cfg(test)]
        if let Some(fake) = self.fake_compiler.lock().unwrap().as_mut() {
            if ticket >= fake.finished
                && let Some(polls) = fake.finish_after_polls
            {
                fake.polls += 1;
                if fake.polls >= polls {
                    fake.finished = fake.submitted;
                    fake.polls = 0;
                }
            }
            return ticket < fake.finished;
        }
        // SAFETY: plain call; the host only looks the ticket up.
        unsafe { host_jit_ready(ticket as i32) != 0 }
    }

    /// `Addrs::jump_targets`. Without the table, an exit reaches a slot through the dispatcher.
    fn jump_targets_address(&self) -> u32 {
        let can_enter = matches!(self.calls, Calls::Table(_)) || self.dispatch_slot != 0;
        if self.chain_slot != 0 && can_enter {
            self.jump_targets.base()
        } else {
            0
        }
    }
}

impl State {
    /// Drops every block and gives their slots back, and forgets the pending ones. No generated
    /// code may be running.
    fn flush(&mut self, shared: &SharedJit) {
        for block in self.blocks.drain(..) {
            if block.slot != 0 {
                release_slot(block.slot);
            }
        }
        self.free.clear();
        self.dead.clear();
        for flag in shared.valid.iter() {
            flag.store(0, Ordering::Release);
        }
        // The entries name blocks that are gone, and their indices are about to be reused.
        shared.jump_cache.clear();
        shared.jump_targets.clear();
        self.block_map.clear();
        self.page_blocks.clear();
        self.code_bytes = 0;
        // The worker finishes the modules it has, and nothing will ask for them.
        let dropped =
            self.queued.len() + self.in_flight.iter().map(|b| b.blocks.len()).sum::<usize>();
        self.stats.abandoned += dropped as u64;
        self.queued.clear();
        self.in_flight.clear();
        self.pending.clear();
        self.stats.resets += 1;
    }

    /// Whether `count` more blocks with `code_bytes` of code between them fit: in unused indices
    /// below the block limit or freed ones, and in the code budget.
    fn has_room(&self, shared: &SharedJit, count: usize, code_bytes: usize) -> bool {
        self.free_indices(shared) >= count
            && self.code_bytes.saturating_add(code_bytes) <= shared.code_budget()
    }

    fn free_indices(&self, shared: &SharedJit) -> usize {
        shared.block_limit().saturating_sub(self.blocks.len()) + self.free.len()
    }

    /// Whether making room has freed enough (`RECLAIM_MIN_FRACTION`).
    fn roomy(&self, shared: &SharedJit) -> bool {
        let budget = shared.code_budget();
        self.free_indices(shared) >= shared.reclaim_minimum()
            && budget.saturating_sub(self.code_bytes) >= budget.div_ceil(RECLAIM_MIN_FRACTION)
    }

    /// Frees every invalidated block for reuse: drops what its code points into and puts its
    /// index on `free`. Returns how many. No generated code may be running.
    ///
    /// What still names a dead index after this: the jump cache, which is cleared here (an entry
    /// would pass its validity check once the index is reused, and call the old, released slot);
    /// and link cells. A valid block's cells can only name blocks in its own page (exits to other
    /// pages are never linked, and straddlers neither link nor get linked to), and a write to a
    /// page invalidates every block that decoded from it, so a cell naming a dead index belongs
    /// to a dead block itself, which is never entered again and is freed here too.
    fn reclaim(&mut self, shared: &SharedJit) -> usize {
        // An index dies once: its slot is 0 from then on, which `invalidate_blocks_of` skips, and
        // it is only reused after this has moved it to `free`.
        let reclaimed = self.dead.len();
        for index in self.dead.drain(..) {
            let block = &mut self.blocks[index as usize];
            debug_assert!(
                block.slot == 0 && shared.valid[index as usize].load(Ordering::Acquire) == 0
            );
            block._insns = Box::new([]);
            block._links = Box::new([]);
            self.free.push(index);
        }
        if reclaimed > 0 {
            shared.jump_cache.clear();
        }
        self.stats.recycled += reclaimed as u64;
        reclaimed
    }

    /// Makes room in a full cache (out of indices or over the code budget): recycles the dead
    /// blocks; when that leaves too little room to last (dead blocks free indices, not code
    /// bytes, which a block gives back when it dies), evicts the pages not used lately and
    /// recycles their blocks; and when even that frees too little (the cache is all hot),
    /// flushes everything.
    ///
    /// Whether recycling alone is enough is decided before anything is recycled: `reclaim` clears
    /// the jump cache, which is what tells `evict_cold_pages` the pages used lately, and a guest
    /// that keeps rewriting code always has dead blocks, so evicting after it would take hot pages
    /// for cold ones and recompile them.
    fn make_room(&mut self, shared: &SharedJit) {
        if !self.roomy_after_reclaim(shared) {
            self.evict_cold_pages(shared);
        }
        self.reclaim(shared);
        if !self.roomy(shared) {
            self.flush(shared);
        }
    }

    /// `roomy` as it will be once `reclaim` has run: dead blocks give back their indices then, and
    /// gave back their code bytes when they died.
    fn roomy_after_reclaim(&self, shared: &SharedJit) -> bool {
        let budget = shared.code_budget();
        self.free_indices(shared) + self.dead.len() >= shared.reclaim_minimum()
            && budget.saturating_sub(self.code_bytes) >= budget.div_ceil(RECLAIM_MIN_FRACTION)
    }

    /// Invalidates the blocks of every page nothing suggests was used lately, as a guest write to
    /// it would (so the link-cell rule `reclaim` relies on still holds: a page goes as a whole).
    /// Used lately: a block of the page is in the jump cache (the stub and the run loop find
    /// their targets there, so it holds the most recent of them), or was compiled among the last
    /// 1/`RECENT_FRACTION` of the live blocks' worth of translations (the cache's, when it is
    /// full of indices; fewer when the code budget binds first, which would otherwise make every
    /// block recent and every eviction a flush). The code flags stay set; a later store to an
    /// evicted page just finds nothing to invalidate.
    fn evict_cold_pages(&mut self, shared: &SharedJit) {
        let mut used = BTreeSet::new();
        for entry in shared.jump_cache.0.iter() {
            // SAFETY: no generated code runs during `make_room`, and only this thread uses the
            // cache (see the module docs).
            let entry = unsafe { *entry.get() };
            let index = (entry.block & SLOT_BLOCK_MASK) as usize;
            if entry.slot == 0 || shared.valid[index].load(Ordering::Acquire) == 0 {
                continue;
            }
            used.insert((entry.phys_addr & !STRADDLER_TAG & !CODE_TAG_MASK) >> PAGE_SHIFT);
            if entry.phys_addr & STRADDLER_TAG != 0 {
                used.insert(entry.block >> SLOT_BLOCK_BITS);
            }
        }
        let recent = self
            .stats
            .translated
            .saturating_sub(self.block_map.len() as u64 / RECENT_FRACTION);
        for (index, block) in self.blocks.iter().enumerate() {
            if block.slot != 0
                && block.born >= recent
                && shared.valid[index].load(Ordering::Acquire) != 0
            {
                used.extend(block_pages(block.key));
            }
        }
        let cold: Vec<u64> = self
            .page_blocks
            .keys()
            .filter(|page| !used.contains(page))
            .copied()
            .collect();
        for page in cold {
            self.invalidate_blocks_of(shared, page);
        }
        self.stats.evicted_pages += 1;
    }

    /// Marks every block that decoded bytes from physical page `page` invalid, forgets it and
    /// gives its table slot back. `page_blocks` can still list an index whose block died through
    /// its other page (a straddler is listed under both), and maybe was recycled since; such an
    /// entry is skipped.
    ///
    /// The slot goes back now, not when the cache fills up, because it is all that keeps the
    /// engine's instance of the block's module alive: a guest that keeps rewriting code (a JIT of
    /// its own) otherwise piles up dead instances and their compiled code, gigabytes of it before
    /// the cache is full, and a table as long as the most blocks ever held. Nothing calls the
    /// slot again: every path to a block's slot (the block map, the jump cache, link cells, the
    /// chain stubs) goes through the block map or checks `SharedJit::valid` first, and the index,
    /// which those checks name, is not reused before `reclaim`. The block that made the write may
    /// still be running; an emptied table slot does not affect a call already made through it.
    fn invalidate_blocks_of(&mut self, shared: &SharedJit, page: u64) {
        let Some(indices) = self.page_blocks.remove(&page) else {
            return;
        };
        // They hold slots, about to be given back, and no index to check. Seldom: the page has
        // no blocks until the guest runs it hot again.
        shared.jump_targets.clear();
        for index in indices {
            let block = &self.blocks[index as usize];
            if block.slot == 0 || !block_pages(block.key).any(|p| p == page) {
                continue;
            }
            shared.valid[index as usize].store(0, Ordering::Release);
            let key = block.key;
            if self.block_map.get(&key) == Some(&index) {
                self.block_map.remove(&key);
            }
            let block = &mut self.blocks[index as usize];
            release_slot(block.slot);
            block.slot = 0;
            self.code_bytes -= block.code_bytes as usize;
            self.dead.push(index);
        }
    }

    /// Counts one more interpreted step of the pending block at `phys_addr`; its serial once it
    /// has run out of `PATIENCE`.
    fn out_of_patience(&mut self, phys_addr: u64) -> Option<u64> {
        let pending = self.pending.get_mut(&phys_addr)?;
        pending.steps = pending.steps.saturating_add(1);
        (pending.steps >= PATIENCE.saturating_mul(pending.insns)).then_some(pending.serial)
    }

    fn is_pending(&self, block: &PendingBlock) -> bool {
        self.pending
            .get(&block.phys_addr)
            .is_some_and(|pending| pending.serial == block.serial)
    }

    /// Makes block `index` of a translation live: in the block map, valid, and found by its pages.
    #[allow(clippy::too_many_arguments)]
    fn register(
        &mut self,
        shared: &SharedJit,
        key: BlockKey,
        slot: u32,
        insns: Box<[Insn]>,
        links: Box<[AtomicU64]>,
        pages: Vec<u64>,
        compiled: &emit_wasm::CompiledBlock,
    ) -> u32 {
        self.stats.inlined += compiled.inlined as u64;
        self.stats.flag_records_skipped += compiled.flag_records_skipped as u64;
        self.stats.total += insns.len() as u64;
        let code_bytes = compiled.code.len();
        self.code_bytes += code_bytes;
        let block = Block {
            key,
            born: self.stats.translated,
            slot,
            code_bytes: code_bytes as u32,
            _insns: insns,
            _links: links,
        };
        let index = match self.free.pop() {
            Some(index) => {
                self.blocks[index as usize] = block;
                index
            }
            None => {
                self.blocks.push(block);
                self.blocks.len() as u32 - 1
            }
        };
        self.block_map.insert(key, index);
        shared.valid[index as usize].store(1, Ordering::Release);
        for page in pages {
            self.page_blocks.entry(page).or_default().push(index);
        }
        self.stats.translated += 1;
        index
    }

    /// Installs the modules the compile worker has finished, oldest first, then hands it queued
    /// blocks while it has room (or compiles them here when there is no worker). `waiting` is
    /// the pending block one of whose instructions is about to be interpreted: once it has run
    /// out of `PATIENCE` its module is installed now, done or not. Returns true when a
    /// module did not fit: the caller flushes the cache, which also drops it.
    fn pump(&mut self, shared: &SharedJit, waiting: Option<u64>) -> bool {
        while let Some(batch) = self.in_flight.front() {
            if batch.ticket.is_some_and(|ticket| !shared.ready(ticket)) {
                break;
            }
            let batch = self.in_flight.pop_front().unwrap();
            if !self.install_batch(shared, batch) {
                return true;
            }
        }
        if let Some(serial) = waiting.and_then(|phys_addr| self.out_of_patience(phys_addr)) {
            let holds = |batch: &Batch| batch.blocks.iter().any(|block| block.serial == serial);
            let batch = match self.in_flight.iter().position(holds) {
                Some(position) => self.in_flight.remove(position),
                None => self
                    .queued
                    .iter()
                    .position(|block| block.serial == serial)
                    .map(|position| {
                        let block = self.queued.remove(position);
                        let module = wasm_encode::module_of_functions(
                            &[block.compiled.function()],
                            &shared.calls,
                        );
                        Batch {
                            ticket: None,
                            module,
                            blocks: vec![block],
                        }
                    }),
            };
            if let Some(batch) = batch {
                self.stats.impatient += 1;
                if !self.install_batch(shared, batch) {
                    return true;
                }
            }
        }
        while self.in_flight.len() < MAX_IN_FLIGHT && !self.queued.is_empty() {
            let count = self.queued.len().min(MAX_BATCH_BLOCKS);
            let blocks: Vec<PendingBlock> = self.queued.drain(..count).collect();
            let functions: Vec<_> = blocks.iter().map(|b| b.compiled.function()).collect();
            let module = wasm_encode::module_of_functions(&functions, &shared.calls);
            let batch = Batch {
                ticket: None,
                module,
                blocks,
            };
            match shared.submit(&batch.module) {
                Some(ticket) => {
                    self.stats.submitted += 1;
                    shared
                        .compile_threshold
                        .fetch_min(COMPILE_THRESHOLD_WITH_WORKER, Ordering::Relaxed);
                    self.in_flight.push_back(Batch {
                        ticket: Some(ticket),
                        ..batch
                    });
                }
                None => {
                    if !self.install_batch(shared, batch) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Instantiates `batch`'s module and installs the blocks in it that are still pending.
    /// Returns false, installing nothing, if they would not fit in the cache. They are then no
    /// longer pending, so they are translated again once they get hot: the caller makes room,
    /// which need not flush (and so forget them) any more than the module comes back.
    fn install_batch(&mut self, shared: &SharedJit, batch: Batch) -> bool {
        let Batch {
            ticket,
            module,
            blocks,
        } = batch;
        let (live, live_bytes) = blocks
            .iter()
            .filter(|b| self.is_pending(b))
            .fold((0, 0), |(count, bytes), b| {
                (count + 1, bytes + b.compiled.code.len())
            });
        if live == 0 {
            self.stats.abandoned += blocks.len() as u64;
            return true;
        }
        if !self.has_room(shared, live, live_bytes) {
            for block in &blocks {
                if self.is_pending(block) {
                    self.pending.remove(&block.phys_addr);
                }
            }
            self.stats.abandoned += blocks.len() as u64;
            return false;
        }
        let Some(slots) = compile_functions(&module, blocks.len(), ticket) else {
            // A bug in the generator: these blocks stay interpreted.
            for block in &blocks {
                if !self.is_pending(block) {
                    continue;
                }
                self.pending.remove(&block.phys_addr);
                self.stats.compile_failures += 1;
                self.heat[heat_index(block.phys_addr)] = Heat {
                    phys: block.phys_addr,
                    count: NEVER_COMPILE,
                };
            }
            return true;
        };
        self.stats.modules += 1;
        for (block, slot) in blocks.into_iter().zip(slots) {
            if !self.is_pending(&block) {
                // Its page was written while the module was compiled: the code is stale.
                release_slot(slot);
                self.stats.abandoned += 1;
                continue;
            }
            self.pending.remove(&block.phys_addr);
            let PendingBlock {
                phys_addr,
                pages,
                insns,
                links,
                compiled,
                ..
            } = block;
            self.register(
                shared,
                (phys_addr, NO_SECOND_PAGE),
                slot,
                insns,
                links,
                pages,
                &compiled,
            );
        }
        true
    }
}

impl Drop for SharedJit {
    fn drop(&mut self) {
        // A poisoned lock means a vCPU thread panicked; its blocks still hold slots. The
        // freestanding lock cannot fail, which makes the pattern irrefutable there only.
        #[allow(irrefutable_let_patterns)]
        if let Ok(mut state) = self.state.lock() {
            for block in state.blocks.drain(..) {
                if block.slot != 0 {
                    release_slot(block.slot);
                }
            }
        }
        for slot in [self.chain_slot, self.chain_link_slot, self.dispatch_slot] {
            if slot != 0 {
                release_slot(slot);
            }
        }
    }
}

/// The `wasm_persist` key of the code at `phys_addr`: its page offset and first bytes, up to the
/// end of its page (a block that goes on into the next page keys by its first page only, which
/// can only make it compile early).
fn persistent_key(cpu: &Cpu, phys_addr: u64) -> Option<u64> {
    // The same bytes are other instructions in another mode: only 64-bit code is remembered.
    if phys_addr & CODE_TAG_MASK != 0 {
        return None;
    }
    let offset = phys_addr & PAGE_MASK;
    let len = (PAGE_SIZE - offset).min(super::wasm_persist::KEY_BYTES as u64) as usize;
    let bytes = cpu.ram.slice(phys_addr, len)?;
    Some(super::wasm_persist::key(offset as u16, bytes))
}

fn heat_index(phys_addr: u64) -> usize {
    ((phys_addr ^ (phys_addr >> HEAT_BITS)) as usize) & ((1 << HEAT_BITS) - 1)
}

impl Jit {
    /// `chaining` lets blocks tail-call their successor through the chain stub instead of returning
    /// to the run loop between blocks; the lockstep verifier needs one block per `step_block`, so
    /// it passes false.
    /// Generated code is a WebAssembly module, not host memory, so supplied memory is not used.
    pub fn with_code_memory(
        chaining: bool,
        _code_memory: Option<&crate::machine::CodeMemoryFn>,
    ) -> Option<Jit> {
        Jit::new(chaining)
    }

    pub fn new(chaining: bool) -> Option<Jit> {
        // SAFETY: returns a plain integer.
        Jit::with_table_import(chaining, unsafe { host_jit_table_imports_freed() } != 0)
    }

    /// `new`, with block modules importing the function table (`import_table`) or not, whatever
    /// the host says.
    fn with_table_import(chaining: bool, import_table: bool) -> Option<Jit> {
        if !probe() {
            return None;
        }
        let valid: Box<[AtomicU8]> = (0..MAX_BLOCKS).map(|_| AtomicU8::new(0)).collect();
        let jump_cache = JumpCache::new();
        let jump_targets = JumpTargets::new();
        // SAFETY: takes and returns plain integers.
        let (chain_slot, chain_link_slot) = if chaining && unsafe { host_jit_chaining() } != 0 {
            let tables = ChainTables {
                jump_cache: jump_cache.base(),
                valid: valid.as_ptr() as usize as u32,
                jump_targets: jump_targets.base(),
                entry_shift: size_of::<JumpEntry>().trailing_zeros(),
                entry_phys: offset_of!(JumpEntry, phys_addr) as u32,
                entry_block: offset_of!(JumpEntry, block) as u32,
                entry_slot: offset_of!(JumpEntry, slot) as u32,
                index_bits: JUMP_CACHE_BITS as u32,
            };
            // An engine without tail calls refuses the stubs; blocks then return to the run loop.
            match compile_module(&emit_wasm::compile_chain_stub(&tables, false)) {
                Some(chain) => (
                    chain,
                    compile_module(&emit_wasm::compile_chain_stub(&tables, true)).unwrap_or(0),
                ),
                None => (0, 0),
            }
        } else {
            (0, 0)
        };
        // Linked exits need the linking stub, and the dispatcher unless blocks import the table.
        let (chain_link_slot, dispatch_slot) = match chain_link_slot {
            0 => (0, 0),
            link if import_table => (link, 0),
            link => match compile_module(&emit_wasm::compile_dispatch()) {
                Some(dispatch) => (link, dispatch),
                None => {
                    release_slot(link);
                    (0, 0)
                }
            },
        };
        let slots = import_slots(chain_slot, chain_link_slot, dispatch_slot);
        let calls = if import_table {
            Calls::Table(slots)
        } else {
            Calls::Imported(slots)
        };
        let shared = Arc::new(SharedJit {
            valid,
            jump_cache,
            jump_targets,
            chain_slot,
            chain_link_slot,
            dispatch_slot,
            calls,
            simd: probe_simd(),
            fused: probe_fused(),
            // SAFETY: returns a plain integer.
            warmable: AtomicBool::new(unsafe { host_jit_compile_worker() } != 0),
            invalidations: AtomicU64::new(0),
            out: Box::new(AtomicU64::new(0)),
            block_calls: AtomicU64::new(0),
            block_insns: AtomicU64::new(0),
            cold_steps: AtomicU64::new(0),
            compile_threshold: AtomicU32::new(if cfg!(freestanding) {
                COMPILE_THRESHOLD
            } else {
                0
            }),
            #[cfg(test)]
            test_block_limit: core::sync::atomic::AtomicUsize::new(usize::MAX),
            #[cfg(test)]
            test_reclaim_minimum: core::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            test_code_budget: core::sync::atomic::AtomicUsize::new(usize::MAX),
            #[cfg(test)]
            fake_compiler: Mutex::new(None),
            state: Mutex::new(State {
                blocks: Vec::new(),
                free: Vec::new(),
                dead: Vec::new(),
                block_map: BTreeMap::new(),
                code_bytes: 0,
                page_blocks: BTreeMap::new(),
                heat: vec![Heat::default(); 1 << HEAT_BITS].into_boxed_slice(),
                persistent: None,
                pending: BTreeMap::new(),
                queued: Vec::new(),
                in_flight: VecDeque::new(),
                next_serial: 0,
                #[cfg(jit_profile)]
                profiles: Vec::new(),
                #[cfg(jit_profile)]
                profile_guest: Vec::new(),
                stats: JitStats::default(),
            }),
        });
        Some(Jit { shared })
    }

    #[cfg(jit_profile)]
    pub fn profile_report(&self) -> String {
        super::profile::report(&self.shared.lock().profiles)
    }

    /// Another vCPU's handle on the same cache: its blocks, its jump cache and its invalidations.
    pub fn sibling(&self) -> Jit {
        Jit {
            shared: self.shared.clone(),
        }
    }

    /// Nothing to do: the vCPUs share one thread, so guest accesses need no ordering.
    pub fn set_ordered_memory(&mut self, _on: bool) {}

    /// Which code earlier runs compiled (`wasm_persist`, `docs/plans/40-jit-persistence.md`).
    pub fn set_persistent_cache(&self, cache: Option<Arc<crate::jit_cache::PersistentCache>>) {
        self.shared.lock().persistent = cache;
    }

    /// This backend always leaves code to the interpreter first (`COMPILE_THRESHOLD`).
    pub fn interpret_first(&mut self, _times: u8) {}

    /// A debugger wrote guest memory: what compiles from now on may be its breakpoints, not the
    /// guest's code, so it is not recorded.
    pub fn stop_recording(&self) {
        if let Some(cache) = &self.shared.lock().persistent {
            cache.stop_recording();
        }
    }

    /// Whether blocks go on to one another without the run loop (`Jit::new`'s `chaining`).
    pub fn chains(&self) -> bool {
        self.shared.chain_slot != 0
    }

    pub fn stats(&self) -> JitStats {
        JitStats {
            block_calls: self.shared.block_calls.load(Ordering::Relaxed),
            block_insns: self.shared.block_insns.load(Ordering::Relaxed),
            cold_steps: self.shared.cold_steps.load(Ordering::Relaxed),
            ..self.shared.lock().stats
        }
    }

    /// Compile a block the first time it is reached instead of after `COMPILE_THRESHOLD` runs.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_compile_threshold(&self, runs: u32) {
        self.shared.compile_threshold.store(runs, Ordering::Relaxed);
    }

    /// Generates blocks as for a host with a compile worker, or without one.
    #[cfg(test)]
    pub fn set_warmable(&self, warmable: bool) {
        self.shared.warmable.store(warmable, Ordering::Relaxed);
    }

    /// The native knob that keeps aarch64 on exclusive loops instead of LSE atomics; the
    /// WebAssembly backend has neither, so the threaded tests that set it change nothing here.
    #[cfg(test)]
    pub fn set_exclusive_loops(&self, _on: bool) {}

    #[cfg(test)]
    pub fn set_block_limit(&self, limit: usize) {
        self.shared.test_block_limit.store(limit, Ordering::Relaxed);
    }

    #[cfg(test)]
    fn set_code_budget_for_tests(&self, bytes: usize) {
        self.shared.test_code_budget.store(bytes, Ordering::Relaxed);
    }

    #[cfg(test)]
    fn code_bytes(&self) -> usize {
        self.shared.lock().code_bytes
    }

    #[cfg(test)]
    pub fn clear_jump_cache(&self) {
        self.shared.jump_cache.clear();
    }

    #[cfg(test)]
    fn set_reclaim_minimum_for_tests(&self, minimum: usize) {
        self.shared
            .test_reclaim_minimum
            .store(minimum, Ordering::Relaxed);
    }

    /// Only the native backend has a window between decoding and registering to widen.
    #[cfg(test)]
    pub fn set_install_pause_micros(&self, _micros: u64) {}

    /// Compiles modules as a compile worker would: they are done when `finish_compiles` says,
    /// or after `finish_after_polls` asks for them.
    #[cfg(test)]
    fn use_fake_compiler(&self, finish_after_polls: Option<u32>) {
        *self.shared.fake_compiler.lock().unwrap() = Some(FakeCompiler {
            finish_after_polls,
            ..FakeCompiler::default()
        });
    }

    /// Every module submitted so far is done.
    #[cfg(test)]
    fn finish_compiles(&self) {
        let mut fake = self.shared.fake_compiler.lock().unwrap();
        let fake = fake.as_mut().unwrap();
        fake.finished = fake.submitted;
    }

    /// Physical addresses of the pending blocks, in order.
    #[cfg(test)]
    fn pending_starts(&self) -> Vec<u64> {
        self.shared.lock().pending.keys().copied().collect()
    }

    #[cfg(test)]
    pub fn block_count(&self) -> usize {
        self.shared.lock().blocks.len()
    }

    #[cfg(test)]
    fn block_is_valid(&self, index: usize) -> bool {
        self.shared.valid[index].load(Ordering::Acquire) != 0
    }

    /// Index of the live block for the code at `phys_addr`.
    #[cfg(test)]
    fn block_index(&self, phys_addr: u64) -> Option<u32> {
        let state = self.shared.lock();
        state.block_map.get(&(phys_addr, NO_SECOND_PAGE)).copied()
    }

    /// What block `index`'s link cells hold: `(block index, table slot)` each.
    #[cfg(test)]
    fn link_cells(&self, index: u32) -> Vec<(u32, u32)> {
        const SLOT_SHIFT: u32 = 8 * emit_wasm::LINK_CELL_SLOT;
        let state = self.shared.lock();
        state.blocks[index as usize]
            ._links
            .iter()
            .map(|cell| {
                let value = cell.load(Ordering::Relaxed);
                (value as u32, (value >> SLOT_SHIFT) as u32)
            })
            .collect()
    }

    #[cfg(test)]
    fn slot_of(&self, index: u32) -> u32 {
        self.shared.lock().blocks[index as usize].slot
    }

    /// Called from `Cpu::code_written` when a guest write hits a page that has blocks: they stop
    /// being usable for every handle at once. They are only marked invalid, not freed: the block
    /// that performed the write may still be running, and `Cpu::block_exit_requested` makes it
    /// return before reaching stale code.
    ///
    /// Also clears the page's code flag under the lock, which is what `install` checks under the
    /// same lock (see `native.rs`).
    /// The native cache's sub-page check (`native::Jit::write_misses_code`); this one keeps no
    /// byte map, so every store to a page with code drops its blocks.
    pub fn write_misses_code(&self, _pa: u64, _len: usize) -> bool {
        false
    }

    pub fn invalidate_page(&self, ppn: u64, flags: &CodePages) {
        let shared = &*self.shared;
        let mut state = shared.lock();
        shared.invalidations.fetch_add(1, Ordering::AcqRel);
        flags.set(ppn as usize, 0);
        // Pending blocks of the page lose their entry, so their modules are thrown away when they
        // come back (`State::install_batch`). They have no index yet, hence before the return.
        let page_start = ppn << PAGE_SHIFT;
        let stale: Vec<u64> = JitMode::ALL
            .iter()
            .flat_map(|mode| {
                let start = page_start | mode.code_tag();
                state.pending.range(start..start + PAGE_SIZE)
            })
            .map(|(&phys_addr, _)| phys_addr)
            .collect();
        for phys_addr in stale {
            state.pending.remove(&phys_addr);
        }
        state.invalidate_blocks_of(shared, ppn);
    }

    /// The block the jump cache holds for this `rip` and physical address, if it is still valid.
    /// Takes no lock: the run loop asks this first for every block it enters.
    fn lookup_cached(&self, rip: u64, phys_addr: u64) -> Option<u64> {
        let entry = self.shared.jump_cache.get(rip);
        (entry.slot != 0
            && entry.rip == rip
            && entry.phys_addr == phys_addr
            && self.shared.valid[entry.block as usize].load(Ordering::Relaxed) != 0)
            .then_some(entry.slot as u64)
    }

    /// The block translated for the code at this physical address, if any; `rip` only picks the
    /// jump cache slot.
    pub fn lookup(&mut self, rip: u64, phys_addr: u64) -> Option<u64> {
        if let Some(slot) = self.lookup_cached(rip, phys_addr) {
            return Some(slot);
        }
        let state = self.shared.lock();
        let index = *state.block_map.get(&(phys_addr, NO_SECOND_PAGE))?;
        let slot = state.blocks[index as usize].slot;
        drop(state);
        self.shared.jump_cache.set(
            rip,
            JumpEntry {
                rip,
                phys_addr,
                block: index as u64,
                slot,
                _pad: 0,
            },
        );
        Some(slot as u64)
    }

    /// The straddling block cached for `rip`, if its slot is still good: the block is valid and the
    /// page after `rip`'s is still the physical page it was decoded from.
    pub fn lookup_straddler(&mut self, cpu: &mut Cpu, rip: u64, phys_addr: u64) -> Option<u64> {
        let entry = self.shared.jump_cache.get(rip);
        if entry.phys_addr != phys_addr | STRADDLER_TAG || entry.rip != rip {
            return None;
        }
        let (slot, block) = (entry.slot, entry.block);
        if self.shared.valid[(block & SLOT_BLOCK_MASK) as usize].load(Ordering::Relaxed) == 0 {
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
        ((next_page >> PAGE_SHIFT) == block >> SLOT_BLOCK_BITS).then_some(slot as u64)
    }

    /// Whether the code at `phys_addr` is known to have no block and to stay interpreted this
    /// time: its heat entry is its own and still below the threshold after counting this run
    /// (which it does, as a cold step). Lets a cold step skip `lookup`'s block map search, which
    /// was most of the cost of the millions of instructions a boot interprets before their block
    /// is compiled. The heat entry is only made or counted when no block was found (`is_hot`
    /// runs after a failed lookup), so it never hides a live block for longer than the
    /// threshold's worth of runs, and even then the block is only interpreted, never wrong.
    fn known_cold(&self, phys_addr: u64) -> bool {
        let threshold = self.shared.compile_threshold.load(Ordering::Relaxed);
        if threshold == 0 {
            return false;
        }
        let mut state = self.shared.lock();
        let heat = &mut state.heat[heat_index(phys_addr)];
        if heat.phys != phys_addr || heat.count.saturating_add(1) >= threshold {
            return false;
        }
        heat.count += 1;
        self.shared.cold_steps.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Whether the block at `phys_addr` has run often enough in the interpreter to be worth
    /// compiling, or an earlier run compiled the same code (`wasm_persist`). Counts this run.
    fn is_hot(&self, cpu: &Cpu, phys_addr: u64) -> bool {
        let threshold = self.shared.compile_threshold.load(Ordering::Relaxed);
        if threshold == 0 {
            return true;
        }
        let mut state = self.shared.lock();
        let index = heat_index(phys_addr);
        if state.heat[index].phys != phys_addr {
            let known = state
                .persistent
                .as_ref()
                .and_then(|cache| Some(cache.known(persistent_key(cpu, phys_addr)?)))
                .unwrap_or(false);
            state.heat[index] = Heat {
                phys: phys_addr,
                count: if known { threshold } else { 0 },
            };
        }
        let heat = &mut state.heat[index];
        if heat.count == NEVER_COMPILE {
            return false;
        }
        heat.count += 1;
        heat.count >= threshold
    }

    /// Where `phys_addr` stands against the pending blocks.
    fn pending_at(&self, phys_addr: u64) -> PendingAt {
        let state = self.shared.lock();
        match state.pending.range(..=phys_addr).next_back() {
            Some((&start, _)) if start == phys_addr => PendingAt::Head,
            Some((&start, pending)) if phys_addr < pending.end => PendingAt::Inside(start),
            _ => PendingAt::Outside,
        }
    }

    /// `State::pump`, making room in the cache when a finished module does not fit.
    fn pump(&mut self, cpu: &mut Cpu, waiting: Option<u64>) {
        let shared = self.shared.clone();
        if shared.lock().pump(&shared, waiting) {
            self.make_room(cpu);
        }
    }

    /// A miss in the block map: the block's slot if it can run compiled now. Otherwise the
    /// caller interprets, and this counts toward compiling the block: the whole cold block
    /// (`Cpu::step_cold_block`), or one instruction when the block waits for its module
    /// (`Miss::Waiting`), whose `PATIENCE` is counted in steps.
    ///
    /// Any instruction of a pending block checks whether modules are back. Its instructions after
    /// the first run in the interpreter until then without counting heat: if they did, every
    /// instruction of a hot block would reach the threshold while its module is compiled and get
    /// a block of its own. A branch target inside it waits for the outer block's module too, and
    /// a loop there counts toward the outer block's `PATIENCE`.
    fn compile_on_miss(
        &mut self,
        cpu: &mut Cpu,
        rip: u64,
        phys_addr: u64,
    ) -> Result<Miss, Exception> {
        match self.pending_at(phys_addr) {
            PendingAt::Head => {
                self.pump(cpu, Some(phys_addr));
                return Ok(match self.lookup(rip, phys_addr) {
                    Some(slot) => Miss::Compiled(slot),
                    None => Miss::Waiting,
                });
            }
            // Once the outer block is installed this address counts heat again, next time.
            PendingAt::Inside(start) => {
                self.pump(cpu, Some(start));
                return Ok(Miss::Waiting);
            }
            PendingAt::Outside => {}
        }
        if !self.is_hot(cpu, phys_addr) {
            return Ok(Miss::Cold);
        }
        Ok(match self.try_translate(cpu, rip, phys_addr)? {
            Some(slot) => Miss::Compiled(slot),
            // Queued for the compile worker, or refused by the host.
            None => Miss::Waiting,
        })
    }

    /// Decodes up to `MAX_INSNS` instructions at `rip` (physical `phys_addr`) and compiles them.
    /// Returns the table slot of the block, or `None` when it waits for its module (with a
    /// compile worker) or the host refused the module (it then stays interpreted). `rip` must be
    /// `cpu.rip`: a page-straddling instruction decodes through `Cpu::fetch_decode`, which reads
    /// it.
    fn try_translate(
        &mut self,
        cpu: &mut Cpu,
        rip: u64,
        phys_addr: u64,
    ) -> Result<Option<u64>, Exception> {
        // `phys_addr` is the block's key, with its mode's code tag (`JitMode::code_tag`).
        let (code_addr, mode) = (
            phys_addr & !CODE_TAG_MASK,
            JitMode::from_code_tag(phys_addr & CODE_TAG_MASK).code_mode(),
        );
        loop {
            // Code can only execute from RAM; reported as a not-present fetch fault.
            if !cpu.ram.contains(code_addr, 1) {
                return Err(cpu.page_fault(rip, AccessKind::Exec, cpu.cpl == 3, false, false));
            }
            // Makes guest stores to this page take the slow path so `code_written` sees them,
            // before the bytes are read.
            cpu.mark_code(code_addr);
            let generation = self.shared.invalidations.load(Ordering::Acquire);
            let mut decoded = Decoded::default();
            decode_block(cpu, rip, code_addr, mode, &mut decoded)?;
            let flag_dead_exits = flag_dead_exits(cpu, &decoded, code_addr, mode);
            #[cfg(jit_profile)]
            {
                let length = decoded.end_rip - (rip & PAGE_MASK);
                self.shared.lock().profile_guest = if decoded.crosses_page {
                    Vec::new()
                } else {
                    cpu.ram[code_addr as usize..(code_addr + length) as usize].to_vec()
                };
            }
            // Read before `install`, which may run a module whose code writes this page.
            let key = persistent_key(cpu, phys_addr);
            match self.install(
                decoded,
                &flag_dead_exits,
                rip,
                phys_addr,
                generation,
                &cpu.page_has_code,
            ) {
                Install::Ready(slot) => {
                    self.record_persistent(key);
                    return Ok(Some(slot as u64));
                }
                Install::Queued => {
                    self.record_persistent(key);
                    // Without a compile worker this installs it at once.
                    self.pump(cpu, None);
                    return Ok(self.lookup(rip, phys_addr));
                }
                Install::Stale => {}
                Install::Full => self.make_room(cpu),
                Install::Refused => {
                    let mut state = self.shared.lock();
                    state.stats.compile_failures += 1;
                    state.heat[heat_index(phys_addr)] = Heat {
                        phys: phys_addr,
                        count: NEVER_COMPILE,
                    };
                    return Ok(None);
                }
            }
        }
    }

    fn record_persistent(&self, key: Option<u64>) {
        if let (Some(cache), Some(key)) = (&self.shared.lock().persistent, key) {
            cache.record(key);
        }
    }

    /// `try_translate` for tests and callers that want a block: the host refusing is a failure.
    #[cfg(test)]
    pub fn translate(&mut self, cpu: &mut Cpu, rip: u64, phys_addr: u64) -> Result<u64, Exception> {
        Ok(self
            .try_translate(cpu, rip, phys_addr)?
            .expect("the host compiles every generated module"))
    }

    /// The part of `try_translate` under the lock: the checks that make the decoded bytes still
    /// good, then generate the block's code. A straddler is compiled and registered here; any
    /// other block is queued for its module (`State::pump`).
    fn install(
        &mut self,
        decoded: Decoded,
        flag_dead_exits: &[u64],
        rip: u64,
        phys_addr: u64,
        generation: u64,
        flags: &CodePages,
    ) -> Install {
        let shared = self.shared.clone();
        let mut state = shared.lock();
        if shared.invalidations.load(Ordering::Acquire) != generation {
            state.stats.stale_decodes += 1;
            return Install::Stale;
        }
        if decoded
            .pages
            .iter()
            .any(|&page| flags.get(page as usize) == 0)
        {
            state.stats.stale_decodes += 1;
            return Install::Stale;
        }
        let key = (phys_addr, decoded.second_page);
        if let Some(&index) = state.block_map.get(&key) {
            let slot = state.blocks[index as usize].slot;
            self.fill_jump_cache(rip, phys_addr, decoded.second_page, slot, index);
            return Install::Ready(slot);
        }
        // The block's own size is not known yet; a straddler's module then goes over the budget
        // by its one block at most.
        if !state.has_room(&shared, 1, 0) {
            return Install::Full;
        }
        let Decoded {
            insns,
            insn_rips,
            end_rip,
            second_page,
            pages,
            ..
        } = decoded;
        let insns: Box<[Insn]> = insns.into_boxed_slice();
        let links: Box<[AtomicU64]> = if second_page == NO_SECOND_PAGE {
            (0..link_cells_for(&insns))
                .map(|_| AtomicU64::new(0))
                .collect()
        } else {
            Box::new([])
        };
        let compiled = emit_wasm::compile_block(
            &addrs(&shared),
            &insns,
            &insn_rips,
            end_rip,
            if links.is_empty() {
                0
            } else {
                links.as_ptr() as usize as u32
            },
            flag_dead_exits,
        );
        #[cfg(jit_profile)]
        let compiled = {
            let mut compiled = compiled;
            if let Some(mut profile) = compiled.profile.take() {
                profile.guest = core::mem::take(&mut state.profile_guest);
                state.profiles.push(profile);
            }
            compiled
        };
        // The function body names the link cells and decoded instructions by their addresses in
        // linear memory, which a change to the generator does not move.
        #[cfg(test)]
        super::code_digest::record(&compiled.code, &[]);
        if second_page == NO_SECOND_PAGE {
            let serial = state.next_serial;
            state.next_serial += 1;
            state.pending.insert(
                phys_addr,
                Pending {
                    // `end_rip` is an offset in the page, like every rip of a block.
                    end: (phys_addr & !PAGE_MASK) + end_rip,
                    serial,
                    insns: insns.len() as u32,
                    steps: 0,
                },
            );
            state.queued.push(PendingBlock {
                serial,
                phys_addr,
                pages,
                insns,
                links,
                compiled,
            });
            return Install::Queued;
        }
        let module = wasm_encode::module_of_functions(&[compiled.function()], &shared.calls);
        let Some(slot) = compile_module(&module) else {
            return Install::Refused;
        };
        state.stats.modules += 1;
        let index = state.register(&shared, key, slot, insns, links, pages, &compiled);
        self.fill_jump_cache(rip, phys_addr, second_page, slot, index);
        Install::Ready(slot)
    }

    /// A straddling block's slot is tagged (`STRADDLER_TAG`) so `lookup` never takes it and
    /// `lookup_straddler` finds it after checking the second page.
    fn fill_jump_cache(
        &mut self,
        rip: u64,
        phys_addr: u64,
        second_page: u64,
        slot: u32,
        index: u32,
    ) {
        let entry = if second_page == NO_SECOND_PAGE {
            JumpEntry {
                rip,
                phys_addr,
                block: index as u64,
                slot,
                _pad: 0,
            }
        } else {
            JumpEntry {
                rip,
                phys_addr: phys_addr | STRADDLER_TAG,
                block: index as u64 | (second_page >> PAGE_SHIFT) << SLOT_BLOCK_BITS,
                slot,
                _pad: 0,
            }
        };
        self.shared.jump_cache.set(rip, entry);
    }

    /// Makes room in the cache, which is full (`State::make_room`). Nothing runs generated code
    /// at this point (a block is only entered from `step_block`, which is not on the stack).
    fn make_room(&mut self, cpu: &mut Cpu) {
        let shared = self.shared.clone();
        cpu.with_exclusive(|_| shared.lock().make_room(&shared));
    }

    /// Drops every block and every pending one, whatever is dead or alive.
    #[cfg(test)]
    fn flush(&mut self, cpu: &mut Cpu) {
        let shared = self.shared.clone();
        cpu.with_exclusive(|_| shared.lock().flush(&shared));
    }
}

/// What `Jit::compile_on_miss` found for a block that was not in the jump cache.
enum Miss {
    /// Its table slot: run it.
    Compiled(u64),
    /// Not hot yet: interpret the block.
    Cold,
    /// Hot, but its module is out with the compile worker (or the host refused it): interpret one
    /// instruction, so the wait is counted in steps.
    Waiting,
}

impl Cpu {
    /// Runs the block at `self.rip`, which is not compiled (yet), in the interpreter: up to where
    /// its compiled form would end (`blocks::decode_block`: a block end other than a jcc, a jump
    /// away from the straight line, the page end, `MAX_INSNS`), or sooner at the event deadline,
    /// as the chained blocks stop at it. Stepping the whole block in one call instead of one
    /// instruction per trip through the run loop saves that trip's interrupt check, exec
    /// translation, jump cache and heat lookups (a lock) for every instruction after the first;
    /// and only a block's first instruction gets hotter, as compiled code is keyed by it. Each
    /// instruction is counted (`icount`, `interrupt_shadow`) as `Cpu::run` counts a step; the
    /// first was counted by the caller. Interrupts are taken only after the block, as after a
    /// compiled one: every instruction after which one must be taken ends a block, but for `sti`,
    /// which ends one only when an interrupt waits already (`helpers::helper_sti`).
    fn step_cold_block(&mut self) -> Result<(), Exception> {
        let page = self.rip >> PAGE_SHIFT;
        let mut stepped: u64 = 0;
        loop {
            let insn = self.fetch_decode()?;
            self.trace_step();
            let next = self.rip.wrapping_add(insn.len as u64);
            stepped += 1;
            self.last_block_insns = stepped;
            self.exec_interpreted(&insn)?;
            let block_ends = helpers::ends_block(&insn) && !helpers::is_conditional_branch(&insn);
            if block_ends
                || self.halted
                || self.interrupt_shadow && !self.nothing_waits()
                || self.rip != next
                || self.rip >> PAGE_SHIFT != page
                || stepped >= MAX_INSNS as u64
                || self.icount >= self.next_event
            {
                break;
            }
            self.interrupt_shadow = false;
            self.icount += 1;
        }
        if let Some(jit) = &self.jit {
            // The first was counted by `known_cold` or the caller.
            jit.shared
                .cold_steps
                .fetch_add(stepped - 1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Sets `jump_stamp` for the mode, privilege level and translations there are now.
    pub(crate) fn renew_jump_stamp(&mut self) {
        let mut stamp = (self.jump_generation as u64) << STAMP_GENERATION_SHIFT
            | (self.cpu_index as u64) << STAMP_VCPU_SHIFT;
        if self.cpl == USER_CPL {
            stamp |= STAMP_USER;
        }
        if self.jit_code_tag != 0 {
            stamp |= STAMP_FLAT32;
        }
        self.jump_stamp = stamp;
    }

    /// The jump targets made so far were found through translations that are gone. The next exit
    /// already sees the new stamp. When the generations run out, old entries would match again:
    /// they go before another block runs.
    pub(crate) fn forget_jump_targets(&mut self) {
        if self.jump_generation == LAST_GENERATION {
            self.jump_generation = 0;
            self.returns_outdated = true;
            self.block_exit_requested = true;
        }
        self.jump_generation += 1;
        self.renew_jump_stamp();
    }

    /// Runs one block (or, on a miss, translates then runs it) starting at `self.rip`; a block that
    /// is not hot yet is not compiled, and runs in the interpreter instead (`step_cold_block`).
    ///
    /// The block is a function `(cpu: *mut Cpu) -> u64` in the function table, returning
    /// `(retired_insns << helpers::EXIT_COUNT_SHIFT) | status` exactly as the native blocks do
    /// (see `native.rs`, whose accounting of `icount` this repeats).
    pub fn step_block(&mut self) -> Result<(), Exception> {
        let rip = self.rip;
        // Blocks are keyed by their JIT mode too (`JitMode::code_tag`), and the chain stub
        // forms the same keys through `chain_phys_bias`. Linear and physical addresses are the
        // same thing as `rip` only in flat code, which is all the JIT compiles.
        let tag = self.jit_mode().map_or(0, JitMode::code_tag);
        let phys_addr = self.translate(rip, AccessKind::Exec, false)? | tag;
        self.chain_phys_bias = self.ram_base.wrapping_sub(tag);
        // What `helpers::left_jit_mode` compares the mode after a helper with.
        self.jit_code_tag = tag;
        if core::mem::take(&mut self.returns_outdated)
            && let Some(jit) = &self.jit
        {
            jit.shared.jump_targets.clear();
        }
        self.renew_jump_stamp();
        // `translate` needs `&mut Cpu`, hence the take. The Jit is put back before the block runs
        // because stores inside it reach `Cpu::code_written`, which needs `self.jit` to invalidate.
        let mut jit = self.jit.take().unwrap();
        // The jump cache first: entering a compiled block must not take the cache's lock, which
        // `known_cold` does (on wasm32 the lock is an atomic swap, and this runs for every block
        // the run loop enters).
        let cached = match jit.lookup_cached(rip, phys_addr) {
            Some(slot) => Some(slot),
            None => match jit.lookup_straddler(self, rip, phys_addr) {
                Some(slot) => Some(slot),
                // Already counted as a cold step.
                None if jit.known_cold(phys_addr) => {
                    self.jit = Some(jit);
                    return self.step_cold_block();
                }
                None => jit.lookup(rip, phys_addr),
            },
        };
        let miss = match cached {
            Some(slot) => Miss::Compiled(slot),
            None => match jit.compile_on_miss(self, rip, phys_addr) {
                Ok(miss) => miss,
                Err(exception) => {
                    self.jit = Some(jit);
                    return Err(exception);
                }
            },
        };
        if !matches!(miss, Miss::Compiled(_)) {
            jit.shared.cold_steps.fetch_add(1, Ordering::Relaxed);
        }
        self.jit = Some(jit);
        let slot = match miss {
            Miss::Compiled(slot) => slot,
            Miss::Cold => return self.step_cold_block(),
            Miss::Waiting => {
                // `Cpu::run` already counted this instruction, as `step` expects.
                self.last_block_insns = 1;
                return self.step();
            }
        };
        // SAFETY: the host put a function of this type in the slot (`CompiledBlock::function`).
        let run_block: extern "C" fn(*mut Cpu) -> u64 =
            unsafe { core::mem::transmute(slot as usize) };
        self.shadow_stack_on = self.shadow_stack_active();
        let icount_before = self.icount;
        super::transitions::count(self, super::transitions::Transition::RunLoopEntry);
        let exit_code = run_block(self as *mut Cpu);
        let done = exit_code >> helpers::EXIT_COUNT_SHIFT;
        if let Some(jit) = &self.jit {
            // Chained blocks added theirs to `icount` on the way; the last one reports its own.
            let chained = self.icount.wrapping_sub(icount_before);
            jit.shared.block_calls.fetch_add(1, Ordering::Relaxed);
            jit.shared
                .block_insns
                .fetch_add(chained.wrapping_add(done), Ordering::Relaxed);
        }
        // Blocks compiled without chaining count the instructions their internal branches skip.
        self.last_block_insns = done - core::mem::take(&mut self.region_skipped);
        // Set by `helper` before an instruction at block index k > 0 that may read the clock: it
        // already added k to `icount`, which must not be added twice.
        let prepaid_icount = core::mem::take(&mut self.prepaid_icount);
        self.block_exit_requested = false;
        // `icount` may be below zero here, wrapped, on a CPU that has run less than a block: a
        // jump inside a block took what it skipped off it, and this adds the whole block. The sum
        // is right. `prepaid_icount` is the index of an instruction that ran, so never more than
        // what is counted here.
        match exit_code & helpers::EXIT_STATUS_MASK {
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
        }
    }
}

#[cfg(test)]
mod tests {
    //! The cache against real generated modules. They need a host that compiles them, which on the
    //! test target is `hack/wasm/run-wasi.mjs`; the differential tests in `diff_*.rs` skip
    //! silently when `Jit::new` is `None`, so these also pin that it is not.

    use super::*;
    use crate::testkit::*;

    /// What `Jit::link_cells` says of a cell nothing was linked in.
    const EMPTY_CELL: (u32, u32) = (0, 0);
    // add rax, rcx; hlt
    const ADD_THEN_HLT: [u8; 4] = [0x48, 0x01, 0xc8, 0xf4];
    // mov ecx, 100; l: sub ecx, 1; jnz l; hlt
    const COUNTDOWN_LOOP: [u8; 11] = [
        0xb9, 0x64, 0x00, 0x00, 0x00, 0x83, 0xe9, 0x01, 0x75, 0xfb, 0xf4,
    ];

    #[test]
    fn the_host_compiles_and_runs_a_generated_module() {
        assert!(probe());
        assert!(Jit::new(true).is_some());
    }

    #[test]
    fn a_harness_with_the_jit_really_runs_translated_blocks() {
        let mut harness = Harness::new(&ADD_THEN_HLT);
        assert!(harness.enable_jit());
        harness.cpu.gpr[0] = 40;
        harness.cpu.gpr[1] = 2;
        assert_eq!(harness.run(1000), Stop::Halted);
        assert_eq!(harness.cpu.gpr[0], 42);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert_eq!(stats.translated, 1);
        assert_eq!(stats.total, 2);
        assert_eq!(stats.inlined, 1, "the add is lowered, the hlt is not");
        assert_eq!(stats.cold_steps, 0);
    }

    #[test]
    fn a_loop_is_translated_once_and_run_from_the_cache() {
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        assert!(harness.enable_jit());
        assert_eq!(harness.run(10_000), Stop::Halted);
        assert_eq!(harness.cpu.gpr[1], 0);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        // [mov, sub, jnz, hlt] on the way in, then [sub, jnz, hlt] for every back edge: blocks
        // run on past a jcc, so each ends at the hlt, which goes through the helper
        assert_eq!(stats.translated, 2, "{stats:?}");
        assert_eq!(stats.inlined, stats.total - 2);
    }

    /// The way out for the compile worker is a second shape of every block; the test host has no
    /// worker, so the rest of the tests run the shape without it.
    #[test]
    fn a_loop_runs_compiled_with_and_without_a_way_out_for_the_compile_worker() {
        for warmable in [false, true] {
            let mut harness = Harness::new(&COUNTDOWN_LOOP);
            assert!(harness.enable_jit());
            harness.cpu.jit.as_ref().unwrap().set_warmable(warmable);
            assert_eq!(harness.run(10_000), Stop::Halted);
            assert_eq!(harness.cpu.gpr[1], 0);
            let stats = harness.cpu.jit.as_ref().unwrap().stats();
            assert_eq!(stats.compile_failures, 0, "{warmable} {stats:?}");
            assert_eq!(stats.cold_steps, 0, "{warmable} {stats:?}");
        }
    }

    #[test]
    fn cold_blocks_are_interpreted_until_they_run_often_enough() {
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        assert!(harness.enable_jit());
        harness.cpu.jit.as_ref().unwrap().set_compile_threshold(10);
        assert_eq!(harness.run(10_000), Stop::Halted);
        assert_eq!(harness.cpu.gpr[1], 0);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert!(stats.cold_steps >= 18, "{stats:?}");
        assert_eq!(stats.translated, 1, "only the loop head got hot: {stats:?}");
    }

    /// The persistent cache records what got hot, and the next run compiles that code the first
    /// time it runs; a debugger's writes stop the recording.
    #[test]
    fn code_hot_in_an_earlier_run_compiles_at_once() {
        let store = crate::jit_cache::MemoryJitCacheStore::new();
        let run = |stop_recording: bool| {
            let cache = Arc::new(crate::jit_cache::PersistentCache::new(
                Box::new(store.clone()),
                1 << 20,
            ));
            let mut harness = Harness::new(&COUNTDOWN_LOOP);
            assert!(harness.enable_jit());
            let jit = harness.cpu.jit.as_ref().unwrap();
            jit.set_compile_threshold(10);
            jit.set_persistent_cache(Some(cache.clone()));
            if stop_recording {
                jit.stop_recording();
            }
            assert_eq!(harness.run(10_000), Stop::Halted);
            assert_eq!(harness.cpu.gpr[1], 0);
            let stats = harness.cpu.jit.as_ref().unwrap().stats();
            assert!(cache.save());
            (stats, cache.stats())
        };
        let (cold, cold_cache) = run(false);
        assert!(cold.cold_steps >= 18, "{cold:?}");
        assert_eq!(cold_cache.recorded, 1, "{cold_cache:?}");
        let (warm, warm_cache) = run(true);
        assert_eq!(warm_cache.hits, 1, "{warm_cache:?}");
        assert_eq!(warm_cache.recorded, 0, "{warm_cache:?}");
        // Only the entry instructions before the loop head (mov, then the first pass) and none of
        // its ten runs while it got hot.
        assert!(
            warm.cold_steps < cold.cold_steps,
            "{warm:?} against {cold:?}"
        );
        assert_eq!(warm.translated, cold.translated);
    }

    /// A cold block is interpreted to its end in one `step_block` (`Cpu::step_cold_block`), but
    /// stops at the event deadline like a chain of compiled blocks: run in slices of every size,
    /// the count of retired instructions and the result are the interpreter's.
    #[test]
    fn cold_blocks_stop_at_the_deadline_and_count_every_instruction_once() {
        const NEVER_HOT: u32 = u32::MAX;
        for slice in 1..8 {
            let mut harness = Harness::new(&COUNTDOWN_LOOP);
            assert!(harness.enable_jit());
            harness
                .cpu
                .jit
                .as_ref()
                .unwrap()
                .set_compile_threshold(NEVER_HOT);
            let mut calls = 0;
            loop {
                calls += 1;
                match harness.run(slice) {
                    Stop::Limit => assert!(calls < 10_000),
                    Stop::Halted => break,
                    other => panic!("{other:?}"),
                }
            }
            assert_eq!(harness.cpu.gpr[1], 0);
            assert_eq!(harness.cpu.icount, COUNTDOWN_LOOP_INSNS, "slice {slice}");
            assert_eq!(harness.cpu.jit.as_ref().unwrap().stats().translated, 0);
        }
    }

    /// The loop body is entered at its head every time, so a whole cold pass is one step.
    #[test]
    fn a_cold_block_runs_whole_in_one_step() {
        let mut cpu = Harness::new(&COUNTDOWN_LOOP);
        assert!(cpu.enable_jit());
        cpu.cpu
            .jit
            .as_ref()
            .unwrap()
            .set_compile_threshold(u32::MAX);
        cpu.cpu.next_event = u64::MAX;
        // `Cpu::run`'s count of the first instruction, then [mov, sub, jnz] up to the jnz back
        cpu.cpu.icount += 1;
        cpu.cpu.step_block().unwrap();
        assert_eq!(cpu.cpu.icount, 3);
        assert_eq!(cpu.cpu.last_block_insns, 3);
        assert_eq!(cpu.cpu.gpr[1], 99);
    }

    #[test]
    fn invalidating_a_page_makes_its_blocks_untranslated_again() {
        let mut harness = Harness::new(&ADD_THEN_HLT);
        assert!(harness.enable_jit());
        let ppn = CODE_BASE >> PAGE_SHIFT;
        let mut jit = harness.cpu.jit.take().unwrap();
        let slot = jit
            .translate(&mut harness.cpu, CODE_BASE, CODE_BASE)
            .unwrap();
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), Some(slot));
        assert!(jit.block_is_valid(0));
        jit.invalidate_page(ppn, &harness.cpu.page_has_code);
        assert!(!jit.block_is_valid(0));
        assert_eq!(jit.lookup(CODE_BASE, CODE_BASE), None);
        let again = jit
            .translate(&mut harness.cpu, CODE_BASE, CODE_BASE)
            .unwrap();
        assert_eq!(jit.stats().translated, 2);
        assert_ne!(again, 0);
    }

    #[test]
    fn an_invalidated_block_gives_its_table_slot_back_at_once() {
        let mut harness = Harness::new(&ADD_THEN_HLT);
        assert!(harness.enable_jit());
        let mut jit = harness.cpu.jit.take().unwrap();
        let slot = jit
            .translate(&mut harness.cpu, CODE_BASE, CODE_BASE)
            .unwrap();
        jit.invalidate_page(CODE_BASE >> PAGE_SHIFT, &harness.cpu.page_has_code);
        assert_eq!(jit.slot_of(0), 0);
        // The host hands the freed slot out again (jit_host.js keeps a free list), so a guest that
        // keeps rewriting its code does not keep growing the table.
        let again = jit
            .translate(&mut harness.cpu, CODE_BASE, CODE_BASE)
            .unwrap();
        assert_eq!(again, slot);
        // The dead block's index is not reused until the cache is full.
        assert_eq!(jit.block_index(CODE_BASE), Some(1));
        let stats = jit.stats();
        assert_eq!((stats.recycled, stats.resets), (0, 0), "{stats:?}");
    }

    #[test]
    fn a_full_cache_is_flushed_and_translation_carries_on() {
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        assert!(harness.enable_jit());
        harness.cpu.jit.as_ref().unwrap().set_block_limit(1);
        assert_eq!(harness.run(10_000), Stop::Halted);
        assert_eq!(harness.cpu.gpr[1], 0);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert!(stats.resets >= 1, "{stats:?}");
        assert!(harness.cpu.jit.as_ref().unwrap().block_count() <= 1);
    }

    /// Runs the loop the way `Cpu::run` does and counts the calls to `step_block`.
    fn step_block_calls_for(jit: Jit, event_budget: u64) -> (u64, Cpu) {
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        harness.cpu.jit = Some(Box::new(jit));
        harness.cpu.next_event = event_budget;
        let mut calls = 0;
        while !harness.cpu.halted && calls < 1000 {
            harness.cpu.interrupt_shadow = false;
            harness.cpu.icount += 1;
            harness.cpu.step_block().unwrap();
            calls += 1;
            if harness.cpu.icount >= harness.cpu.next_event {
                harness.cpu.next_event = u64::MAX;
            }
        }
        (calls, harness.cpu)
    }

    #[test]
    fn chained_blocks_continue_without_returning_to_the_run_loop() {
        let _ = Harness::new(&[0xf4]);
        let (chained_calls, chained) = step_block_calls_for(Jit::new(true).unwrap(), u64::MAX);
        let (unchained_calls, unchained) = step_block_calls_for(Jit::new(false).unwrap(), u64::MAX);
        assert!(chained.halted && unchained.halted);
        assert_eq!(
            chained.icount, unchained.icount,
            "the accounting is the same"
        );
        assert_eq!(chained.gpr, unchained.gpr);
        // the setup block's pass and 99 more through the loop's block, whose last pass falls
        // through to the hlt inside it
        assert!(
            unchained_calls >= 100,
            "one call per block: {unchained_calls}"
        );
        assert!(
            chained_calls < 5,
            "the loop runs inside one call: {chained_calls}"
        );
    }

    #[test]
    fn a_chain_stops_at_the_event_budget_so_the_run_loop_can_service_events() {
        // 11 instructions of setup, then 2 per iteration: the budget ends the chain mid-loop, the
        // run loop takes over (and here lifts the budget), and the count stays exact.
        let (calls, chained) = step_block_calls_for(Jit::new(true).unwrap(), 50);
        let (_, reference) = step_block_calls_for(Jit::new(false).unwrap(), u64::MAX);
        assert!(calls >= 2, "the budget interrupted the chain: {calls}");
        assert!(chained.halted);
        assert_eq!(chained.icount, reference.icount);
    }

    /// Where the countdown loop's body starts, after the 5-byte `mov ecx, 100`.
    const LOOP_BODY: u64 = CODE_BASE + 5;
    /// mov + 100 * (sub, jnz) + hlt.
    const COUNTDOWN_LOOP_INSNS: u64 = 202;

    /// Runs the countdown loop to its `hlt` and puts the CPU back at its start.
    fn run_countdown_and_rewind(harness: &mut Harness) {
        assert_eq!(harness.run(10_000), Stop::Halted);
        assert_eq!(harness.cpu.gpr[1], 0);
        harness.cpu.halted = false;
        harness.cpu.rip = CODE_BASE;
    }

    #[test]
    fn a_same_page_exit_links_to_the_block_the_stub_entered() {
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        assert!(harness.enable_jit());
        run_countdown_and_rewind(&mut harness);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let setup = jit.block_index(CODE_BASE).unwrap();
        // [mov, sub, jnz, hlt]: the jnz into the loop is a side exit, taken once a run
        assert_eq!(
            jit.link_cells(setup)[0],
            EMPTY_CELL,
            "the body did not exist yet"
        );
        run_countdown_and_rewind(&mut harness);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let body = jit.block_index(LOOP_BODY).unwrap();
        assert_eq!(jit.link_cells(setup)[0], (body, jit.slot_of(body)));
        // The body, [sub, jnz, hlt], jumps back to its own start: it goes round inside its
        // function (`Gen::back_edge`), and leaves through the hlt, so no cell was ever used.
        let cells = jit.link_cells(body);
        assert!(cells.iter().all(|&cell| cell == EMPTY_CELL), "{cells:?}");
    }

    #[test]
    fn a_linked_chain_stops_at_the_event_budget_with_an_exact_count() {
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        assert!(harness.enable_jit());
        run_countdown_and_rewind(&mut harness);
        run_countdown_and_rewind(&mut harness);
        let warm = harness.cpu.jit.take().unwrap();
        let (setup, body) = (
            warm.block_index(CODE_BASE).unwrap(),
            warm.block_index(LOOP_BODY).unwrap(),
        );
        assert_eq!(warm.link_cells(setup)[0].0, body, "the setup is linked");
        // The budget runs out in the loop's back edge, mid-loop.
        let (calls, linked) = step_block_calls_for(warm.sibling(), 50);
        let (_, reference) = step_block_calls_for(Jit::new(false).unwrap(), u64::MAX);
        assert!(calls >= 2, "the budget interrupted the chain: {calls}");
        assert!(linked.halted);
        assert_eq!(linked.icount, reference.icount);
        assert_eq!(linked.icount, COUNTDOWN_LOOP_INSNS);
    }

    #[test]
    fn linked_exits_run_the_same_with_and_without_the_table_imported() {
        let _ = Harness::new(&[0xf4]);
        let (_, reference) = step_block_calls_for(Jit::new(false).unwrap(), u64::MAX);
        let mut runs = Vec::new();
        for import_table in [false, true] {
            let jit = Jit::with_table_import(true, import_table).unwrap();
            assert_eq!(jit.shared.dispatch_slot == 0, import_table);
            // The first run translates, the second fills the setup block's cell, the third goes
            // through it, directly or by the dispatcher.
            step_block_calls_for(jit.sibling(), u64::MAX);
            step_block_calls_for(jit.sibling(), u64::MAX);
            let (setup, body) = (
                jit.block_index(CODE_BASE).unwrap(),
                jit.block_index(LOOP_BODY).unwrap(),
            );
            assert_eq!(jit.link_cells(setup)[0].0, body, "the setup is linked");
            let (calls, linked) = step_block_calls_for(jit.sibling(), u64::MAX);
            assert!(linked.halted);
            assert_eq!(linked.icount, reference.icount);
            runs.push(calls);
        }
        assert_eq!(runs[0], runs[1], "both chain the same way");
    }

    #[test]
    fn an_invalidated_destination_is_relinked_to_its_new_translation() {
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        assert!(harness.enable_jit());
        run_countdown_and_rewind(&mut harness);
        run_countdown_and_rewind(&mut harness);
        let old_body = harness.cpu.jit.as_ref().unwrap().block_index(LOOP_BODY);
        let flags = harness.cpu.page_has_code.clone();
        harness
            .cpu
            .jit
            .as_ref()
            .unwrap()
            .invalidate_page(CODE_BASE >> PAGE_SHIFT, &flags);
        run_countdown_and_rewind(&mut harness);
        run_countdown_and_rewind(&mut harness);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let (setup, body) = (
            jit.block_index(CODE_BASE).unwrap(),
            jit.block_index(LOOP_BODY).unwrap(),
        );
        assert_ne!(Some(body), old_body);
        assert_eq!(jit.link_cells(setup)[0], (body, jit.slot_of(body)));
    }

    /// The bytes of the `Cpu`, but for the padding, which nothing defines.
    fn memory_of<T>(value: &T) -> Vec<u8> {
        let bytes = core::ptr::from_ref(value).cast::<u8>();
        (0..size_of::<T>())
            // SAFETY: in bounds, and wasm memory has no uninitialized bytes to the engine; the
            // volatile read keeps the compiler from reasoning about padding.
            .map(|offset| unsafe { bytes.add(offset).read_volatile() })
            .collect()
    }

    /// What the compile worker does to a block to have V8 optimize it (`www/jit_compiler.js`)
    /// changes nothing. The worker even does it against a memory of its own; here the block could
    /// reach the machine.
    #[test]
    fn warming_a_block_up_touches_nothing() {
        const RUNS: usize = 5000;
        let mut harness = Harness::new(&PATCH_THEN_JUMP);
        assert!(harness.enable_jit());
        harness.cpu.jit.as_ref().unwrap().set_warmable(true);
        harness.run(100);
        let jit = harness.cpu.jit.as_ref().unwrap().sibling();
        let state = |harness: &Harness| {
            let cells: Vec<_> = (0..jit.block_count() as u32)
                .map(|index| jit.link_cells(index))
                .collect();
            let valid: Vec<u8> = (jit.shared.valid.iter())
                .map(|flag| flag.load(Ordering::Relaxed))
                .collect();
            let page = harness
                .cpu
                .ram
                .slice(CODE_BASE & !PAGE_MASK, PAGE_SIZE as usize);
            let out = jit.shared.out.load(Ordering::Relaxed);
            (
                memory_of(&harness.cpu),
                page.unwrap().to_vec(),
                cells,
                valid,
                out,
            )
        };
        let before = state(&harness);
        let slots: Vec<u32> = (jit.shared.lock().blocks.iter())
            .map(|block| block.slot)
            .filter(|&slot| slot != 0)
            .collect();
        assert!(slots.len() >= 2, "blocks to warm up: {}", slots.len());
        for slot in slots {
            // SAFETY: the slot holds a live block, and `warmable` is on.
            let block: extern "C" fn(*mut Cpu) -> u64 =
                unsafe { core::mem::transmute(slot as usize) };
            for _ in 0..RUNS {
                assert_eq!(block(core::ptr::null_mut()), 0);
            }
        }
        assert!(before == state(&harness), "a warm-up run changed something");
    }

    // mov ecx, 3; xor eax, eax; again: mov dl, cl; mov [rip + tgt + 2], dl; jmp tgt;
    // tgt: add eax, 0x7f; dec ecx; jnz again; hlt
    // Each pass patches the immediate of the `add` to ecx before jumping to it: 3 + 2 + 1.
    const PATCH_THEN_JUMP: [u8; 25] = [
        0xb9, 0x03, 0x00, 0x00, 0x00, 0x31, 0xc0, 0x88, 0xca, 0x88, 0x15, 0x04, 0x00, 0x00, 0x00,
        0xeb, 0x00, 0x83, 0xc0, 0x7f, 0xff, 0xc9, 0x75, 0xef, 0xf4,
    ];

    #[test]
    fn a_store_into_the_linked_destination_never_runs_its_stale_code() {
        // The jmp's exit to the patched block is linked after the first pass.
        let mut harness = Harness::new(&PATCH_THEN_JUMP);
        assert!(harness.enable_jit());
        assert_eq!(harness.run(1000), Stop::Halted);
        assert_eq!(harness.cpu.gpr[0], 6);
    }

    #[test]
    fn a_full_cache_reuses_the_indices_of_invalidated_linked_blocks() {
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        assert!(harness.enable_jit());
        run_countdown_and_rewind(&mut harness);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let blocks = jit.block_count();
        // The next translation finds the cache full of dead blocks, whose cells name each other,
        // and recycles them instead of flushing: the new blocks get the same indices.
        jit.set_block_limit(blocks);
        let flags = harness.cpu.page_has_code.clone();
        jit.invalidate_page(CODE_BASE >> PAGE_SHIFT, &flags);
        run_countdown_and_rewind(&mut harness);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let stats = jit.stats();
        assert_eq!(stats.resets, 0, "{stats:?}");
        assert_eq!(stats.recycled, blocks as u64, "{stats:?}");
        assert_eq!(jit.block_count(), blocks);
        assert_eq!(harness.cpu.icount, 2 * COUNTDOWN_LOOP_INSNS);
    }

    /// Runs the code at `address` to its `hlt`.
    fn run_from(harness: &mut Harness, address: u64) {
        harness.cpu.halted = false;
        harness.cpu.rip = address;
        assert_eq!(harness.run(10_000), Stop::Halted);
    }

    #[test]
    fn a_full_cache_of_live_blocks_evicts_the_pages_not_used_lately() {
        // mov eax, 7; hlt and mov eax, 9; hlt, two pages apart from the loop and each other
        const COLD: u64 = CODE_BASE + 2 * PAGE_SIZE;
        const NEW: u64 = CODE_BASE + 4 * PAGE_SIZE;
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        harness.write(COLD, &[0xb8, 0x07, 0x00, 0x00, 0x00, 0xf4]);
        harness.write(NEW, &[0xb8, 0x09, 0x00, 0x00, 0x00, 0xf4]);
        assert!(harness.enable_jit());
        // The cold page is translated first, so the loop's blocks are the recent ones; then only
        // the loop is looked up again, so only its page is in the jump cache.
        run_from(&mut harness, COLD);
        run_from(&mut harness, CODE_BASE);
        let jit = harness.cpu.jit.as_ref().unwrap();
        jit.clear_jump_cache();
        run_from(&mut harness, CODE_BASE);
        let jit = harness.cpu.jit.as_ref().unwrap();
        assert!(jit.block_index(COLD).is_some());
        let loop_block = jit.block_index(CODE_BASE).unwrap();
        jit.set_block_limit(jit.block_count());
        jit.set_reclaim_minimum_for_tests(1);
        run_from(&mut harness, NEW);
        assert_eq!(harness.cpu.gpr[0], 9);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let stats = jit.stats();
        assert_eq!((stats.resets, stats.evicted_pages), (0, 1), "{stats:?}");
        assert!(stats.recycled >= 1, "{stats:?}");
        assert_eq!(jit.block_index(COLD), None);
        assert_eq!(jit.block_index(CODE_BASE), Some(loop_block));
        assert!(jit.block_is_valid(loop_block as usize));
        let translated = stats.translated;
        run_from(&mut harness, CODE_BASE);
        assert_eq!(
            harness.cpu.jit.as_ref().unwrap().stats().translated,
            translated
        );
    }

    #[test]
    fn only_valid_blocks_count_against_the_code_budget() {
        let mut harness = Harness::new(&ADD_THEN_HLT);
        assert!(harness.enable_jit());
        let mut jit = harness.cpu.jit.take().unwrap();
        jit.translate(&mut harness.cpu, CODE_BASE, CODE_BASE)
            .unwrap();
        assert!(jit.code_bytes() > 0);
        jit.invalidate_page(CODE_BASE >> PAGE_SHIFT, &harness.cpu.page_has_code);
        assert_eq!(jit.code_bytes(), 0);
    }

    #[test]
    fn a_cache_over_its_code_budget_evicts_the_pages_not_used_lately() {
        // As `a_full_cache_of_live_blocks_evicts_the_pages_not_used_lately`, with indices to
        // spare and the code budget used up instead.
        const COLD: u64 = CODE_BASE + 2 * PAGE_SIZE;
        const NEW: u64 = CODE_BASE + 4 * PAGE_SIZE;
        // mov eax, 7, many times, then hlt: evicting it frees more than the eighth of the budget
        // making room must free. The new block is a lone hlt, so interpreting it once leaves no
        // other block behind.
        const MOV_EAX_7: [u8; 5] = [0xb8, 0x07, 0x00, 0x00, 0x00];
        let mut cold: Vec<u8> = MOV_EAX_7.iter().copied().cycle().take(30 * 5).collect();
        cold.push(0xf4);
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        harness.write(COLD, &cold);
        harness.write(NEW, &[0xf4]);
        assert!(harness.enable_jit());
        run_from(&mut harness, COLD);
        run_from(&mut harness, CODE_BASE);
        let jit = harness.cpu.jit.as_ref().unwrap();
        jit.clear_jump_cache();
        run_from(&mut harness, CODE_BASE);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let loop_block = jit.block_index(CODE_BASE).unwrap();
        jit.set_code_budget_for_tests(jit.code_bytes());
        // The new block's module does not fit: the cache makes room, and the block runs in the
        // interpreter this time and compiled the next.
        run_from(&mut harness, NEW);
        run_from(&mut harness, NEW);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let stats = jit.stats();
        assert_eq!((stats.resets, stats.evicted_pages), (0, 1), "{stats:?}");
        assert_eq!(jit.block_index(COLD), None);
        assert_eq!(jit.block_index(CODE_BASE), Some(loop_block));
        assert!(jit.block_index(NEW).is_some(), "{stats:?}");
    }

    #[test]
    fn dead_blocks_do_not_blind_eviction_to_the_pages_used_lately() {
        // The loop is hot only through the jump cache: other blocks were translated after it.
        // A dead block makes `reclaim` clear the jump cache, which must not happen before
        // eviction has read it, or the loop would be evicted as cold.
        const DEAD: u64 = CODE_BASE + 2 * PAGE_SIZE;
        const COLD: u64 = CODE_BASE + 4 * PAGE_SIZE;
        const RECENT: u64 = CODE_BASE + 6 * PAGE_SIZE;
        const NEW: u64 = CODE_BASE + 8 * PAGE_SIZE;
        const MOV_EAX_7: [u8; 5] = [0xb8, 0x07, 0x00, 0x00, 0x00];
        let mut cold: Vec<u8> = MOV_EAX_7.iter().copied().cycle().take(30 * 5).collect();
        cold.push(0xf4);
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        harness.write(DEAD, &[0xb8, 0x09, 0x00, 0x00, 0x00, 0xf4]);
        harness.write(COLD, &cold);
        harness.write(RECENT, &[0xb8, 0x0b, 0x00, 0x00, 0x00, 0xf4]);
        harness.write(NEW, &[0xf4]);
        assert!(harness.enable_jit());
        run_from(&mut harness, CODE_BASE);
        run_from(&mut harness, DEAD);
        run_from(&mut harness, COLD);
        run_from(&mut harness, RECENT);
        let jit = harness.cpu.jit.as_ref().unwrap();
        jit.clear_jump_cache();
        run_from(&mut harness, CODE_BASE);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let loop_block = jit.block_index(CODE_BASE).unwrap();
        let flags = harness.cpu.page_has_code.clone();
        jit.invalidate_page(DEAD >> PAGE_SHIFT, &flags);
        jit.set_code_budget_for_tests(jit.code_bytes());
        run_from(&mut harness, NEW);
        run_from(&mut harness, NEW);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let stats = jit.stats();
        assert_eq!((stats.resets, stats.evicted_pages), (0, 1), "{stats:?}");
        assert_eq!(jit.block_index(COLD), None, "{stats:?}");
        assert_eq!(jit.block_index(CODE_BASE), Some(loop_block), "{stats:?}");
    }

    #[test]
    fn a_full_cache_of_live_blocks_is_flushed_with_their_cells() {
        let mut harness = Harness::new(&COUNTDOWN_LOOP);
        assert!(harness.enable_jit());
        run_countdown_and_rewind(&mut harness);
        let jit = harness.cpu.jit.as_ref().unwrap();
        // Only one block dies, too few to recycle: the next translation flushes every block.
        jit.set_block_limit(jit.block_count());
        jit.set_reclaim_minimum_for_tests(usize::MAX);
        let flags = harness.cpu.page_has_code.clone();
        jit.invalidate_page(CODE_BASE >> PAGE_SHIFT, &flags);
        run_countdown_and_rewind(&mut harness);
        let jit = harness.cpu.jit.as_ref().unwrap();
        assert!(jit.stats().resets >= 1);
        assert_eq!(harness.cpu.icount, 2 * COUNTDOWN_LOOP_INSNS);
    }

    const STRADDLER_VIRTUAL_PAGE: u64 = 0x0000_2000_0000_0000;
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

    /// Instructions of the one block `code` makes that were lowered inline.
    fn inlined_in(code: &[u8]) -> u64 {
        let mut harness = Harness::new(code);
        assert!(harness.enable_jit());
        let mut jit = harness.cpu.jit.take().unwrap();
        jit.translate(&mut harness.cpu, CODE_BASE, CODE_BASE)
            .unwrap();
        jit.stats().inlined
    }

    #[test]
    fn imul_64_adc_sbb_and_rotates_are_inline_whatever_their_flags() {
        // sbb eax, eax; adc rcx, 7; hlt: adc and sbb are inline whatever their flags
        assert_eq!(inlined_in(&[0x19, 0xc0, 0x48, 0x83, 0xd1, 0x07, 0xf4]), 2);
        // imul rax, rcx; add rdx, 1; hlt: the product's high half is never computed
        assert_eq!(
            inlined_in(&[0x48, 0x0f, 0xaf, 0xc1, 0x48, 0x83, 0xc2, 0x01, 0xf4]),
            2
        );
        // imul rax, rcx; hlt: the successor may read the flags, which `mul_high` computes
        assert_eq!(inlined_in(&[0x48, 0x0f, 0xaf, 0xc1, 0xf4]), 1);
        // rol rax, 13; ror ecx, cl; sub rdx, rax; hlt
        assert_eq!(
            inlined_in(&[0x48, 0xc1, 0xc0, 0x0d, 0xd3, 0xc9, 0x48, 0x29, 0xc2, 0xf4]),
            3
        );
        // rol rax, 13; adc rdx, rax; hlt: adc reads the CF the rol merged into the flags
        assert_eq!(
            inlined_in(&[0x48, 0xc1, 0xc0, 0x0d, 0x48, 0x11, 0xc2, 0xf4]),
            2
        );
        // rol rbx, 25; jmp next; next: hlt: the successor may read the flags
        assert_eq!(inlined_in(&[0x48, 0xc1, 0xc3, 0x19, 0xeb, 0x00, 0xf4]), 2);
    }

    // add rax, 1; hlt
    const ADD_ONE_THEN_HLT: [u8; 5] = [0x48, 0x83, 0xc0, 0x01, 0xf4];

    fn harness_with_a_compile_worker(code: &[u8], finish_after_polls: Option<u32>) -> Harness {
        let mut harness = Harness::new(code);
        assert!(harness.enable_jit());
        harness
            .cpu
            .jit
            .as_ref()
            .unwrap()
            .use_fake_compiler(finish_after_polls);
        harness
    }

    #[test]
    fn with_a_compile_worker_a_hot_block_is_interpreted_until_its_module_is_ready() {
        let mut harness = harness_with_a_compile_worker(&ADD_ONE_THEN_HLT, None);
        let run_again = |harness: &mut Harness| {
            harness.cpu.halted = false;
            harness.cpu.rip = CODE_BASE;
            assert_eq!(harness.run(100), Stop::Halted);
        };
        assert_eq!(harness.run(100), Stop::Halted);
        run_again(&mut harness);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert_eq!(stats.translated, 0, "{stats:?}");
        assert_eq!(stats.cold_steps, 4, "add and hlt, twice: {stats:?}");
        harness.cpu.jit.as_ref().unwrap().finish_compiles();
        run_again(&mut harness);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert_eq!(stats.translated, 1, "{stats:?}");
        assert_eq!(stats.cold_steps, 4, "the third run is compiled: {stats:?}");
        assert_eq!(harness.cpu.gpr[0], 3);
    }

    #[test]
    fn a_block_whose_page_is_written_while_its_module_is_compiled_is_never_installed() {
        let mut harness = harness_with_a_compile_worker(&ADD_ONE_THEN_HLT, None);
        assert_eq!(harness.run(100), Stop::Halted);
        assert_eq!(harness.cpu.gpr[0], 1);
        // add rax, 5, and what a guest store to the code makes of it
        harness.write(CODE_BASE + 3, &[5]);
        harness.cpu.code_written((CODE_BASE >> PAGE_SHIFT) as usize);
        harness.cpu.jit.as_ref().unwrap().finish_compiles();
        harness.cpu.halted = false;
        harness.cpu.rip = CODE_BASE;
        harness.cpu.gpr[0] = 0;
        assert_eq!(harness.run(100), Stop::Halted);
        assert_eq!(
            harness.cpu.gpr[0], 5,
            "the module of the old bytes did not run"
        );
        assert!(harness.cpu.jit.as_ref().unwrap().stats().abandoned >= 1);
    }

    #[test]
    fn code_the_guest_patches_while_its_module_is_compiled_never_runs_stale() {
        let mut harness = harness_with_a_compile_worker(&PATCH_THEN_JUMP, Some(1));
        assert_eq!(harness.run(1000), Stop::Halted);
        assert_eq!(harness.cpu.gpr[0], 6);
        assert!(harness.cpu.jit.as_ref().unwrap().stats().translated >= 1);
    }

    #[test]
    fn a_flush_forgets_the_modules_being_compiled() {
        // mov ecx, 100; l: sub ecx, 1; jnz l; jmp h; h: hlt. The loop runs inside the setup
        // block, which runs out of patience and is installed; the hlt's block, reached once,
        // is still waiting for its module at the flush.
        const COUNTDOWN_THEN_JUMP: [u8; 13] = [
            0xb9, 0x64, 0x00, 0x00, 0x00, 0x83, 0xe9, 0x01, 0x75, 0xfb, 0xeb, 0x00, 0xf4,
        ];
        const INSNS: u64 = COUNTDOWN_LOOP_INSNS + 1;
        let mut harness = harness_with_a_compile_worker(&COUNTDOWN_THEN_JUMP, None);
        run_countdown_and_rewind(&mut harness);
        let mut jit = harness.cpu.jit.take().unwrap();
        assert!(!jit.pending_starts().is_empty());
        jit.flush(&mut harness.cpu);
        assert!(jit.pending_starts().is_empty());
        // The modules from before the flush are done now, and must not be installed.
        jit.finish_compiles();
        harness.cpu.jit = Some(jit);
        run_countdown_and_rewind(&mut harness);
        // Nothing submitted since is done, so whatever was installed is what this thread
        // stopped waiting for.
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert_eq!(stats.modules, stats.impatient, "{stats:?}");
        assert!(stats.abandoned >= 1, "{stats:?}");
        assert_eq!(harness.cpu.icount, 2 * INSNS);
    }

    #[test]
    fn a_pending_block_that_keeps_running_does_not_wait_for_the_worker() {
        // l: sub ecx, 1; jnz l; hlt
        const SELF_LOOP: [u8; 6] = [0x83, 0xe9, 0x01, 0x75, 0xfb, 0xf4];
        let mut harness = harness_with_a_compile_worker(&SELF_LOOP, None);
        harness.cpu.gpr[1] = 1000;
        assert_eq!(harness.run(10_000), Stop::Halted);
        assert_eq!(harness.cpu.gpr[1], 0);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert_eq!(stats.impatient, 1, "{stats:?}");
        // sub and jnz in the interpreter until the loop's block, [sub, jnz, hlt] (blocks run on
        // past a jcc), has waited its patience out: `PATIENCE` passes' worth of its three
        // instructions
        assert!(stats.cold_steps <= 3 * (PATIENCE as u64 + 1), "{stats:?}");
    }

    #[test]
    fn blocks_that_get_hot_while_a_module_is_out_share_the_next_one() {
        // jmp $+2; jmp $+2; jmp $+2; hlt: four blocks, the first goes out alone
        const JUMPS: [u8; 7] = [0xeb, 0x00, 0xeb, 0x00, 0xeb, 0x00, 0xf4];
        let mut harness = harness_with_a_compile_worker(&JUMPS, None);
        let run_again = |harness: &mut Harness| {
            harness.cpu.jit.as_ref().unwrap().finish_compiles();
            harness.cpu.halted = false;
            harness.cpu.rip = CODE_BASE;
            assert_eq!(harness.run(100), Stop::Halted);
        };
        assert_eq!(harness.run(100), Stop::Halted);
        run_again(&mut harness);
        run_again(&mut harness);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert_eq!(stats.translated, 4, "{stats:?}");
        assert_eq!(stats.modules, 2, "{stats:?}");
    }

    #[test]
    fn a_module_that_comes_back_to_a_full_cache_is_compiled_again_later() {
        // hlt, on pages of their own: one-instruction blocks, so interpreting one while it waits
        // leaves no other block behind to share the one-block cache below
        const DEAD: u64 = CODE_BASE + 2 * PAGE_SIZE;
        const LATER: u64 = CODE_BASE + 4 * PAGE_SIZE;
        let mut harness = harness_with_a_compile_worker(&[0xf4], None);
        harness.write(DEAD, &[0xf4]);
        harness.write(LATER, &[0xf4]);
        let finish_and_run = |harness: &mut Harness, address| {
            harness.cpu.jit.as_ref().unwrap().finish_compiles();
            run_from(harness, address);
        };
        run_from(&mut harness, DEAD);
        finish_and_run(&mut harness, DEAD);
        assert!(
            harness
                .cpu
                .jit
                .as_ref()
                .unwrap()
                .block_index(DEAD)
                .is_some()
        );
        run_from(&mut harness, LATER);
        // While the next block's module is out, the cache shrinks to room for the one block it
        // has, which dies: the module that comes back does not fit, and making room recycles
        // the dead block, no flush.
        let jit = harness.cpu.jit.as_ref().unwrap();
        jit.set_block_limit(1);
        jit.set_reclaim_minimum_for_tests(1);
        let flags = harness.cpu.page_has_code.clone();
        jit.invalidate_page(DEAD >> PAGE_SHIFT, &flags);
        finish_and_run(&mut harness, LATER);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert_eq!((stats.resets, stats.recycled), (0, 1), "{stats:?}");
        // The block whose module was dropped is translated again, not left waiting for it.
        for _ in 0..3 {
            finish_and_run(&mut harness, LATER);
        }
        let jit = harness.cpu.jit.as_ref().unwrap();
        assert!(jit.block_index(LATER).is_some(), "{:?}", jit.stats());
    }

    #[test]
    fn a_compile_worker_lowers_the_compile_threshold() {
        let mut harness = harness_with_a_compile_worker(&COUNTDOWN_LOOP, None);
        let jit = harness.cpu.jit.as_ref().unwrap();
        jit.set_compile_threshold(COMPILE_THRESHOLD);
        // The loop body's 100 runs make it hot, and its module goes to the worker.
        run_countdown_and_rewind(&mut harness);
        let jit = harness.cpu.jit.as_ref().unwrap();
        assert_eq!(jit.stats().submitted, 1);
        assert_eq!(
            jit.shared.compile_threshold.load(Ordering::Relaxed),
            COMPILE_THRESHOLD_WITH_WORKER
        );
    }

    #[test]
    fn a_loop_inside_a_pending_block_installs_it_once_the_worker_is_done() {
        // The loop body lies inside the setup block: running it must still look for the setup
        // block's module, so the loop gets a block of its own and stops being interpreted.
        let mut harness = harness_with_a_compile_worker(&COUNTDOWN_LOOP, Some(1));
        assert_eq!(harness.run(10_000), Stop::Halted);
        assert_eq!(harness.cpu.gpr[1], 0);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert!(stats.translated >= 2, "{stats:?}");
        assert!(stats.cold_steps < COUNTDOWN_LOOP_INSNS / 2, "{stats:?}");
    }

    #[test]
    fn a_loop_inside_a_pending_block_does_not_wait_for_the_worker_forever() {
        let mut harness = harness_with_a_compile_worker(&COUNTDOWN_LOOP, None);
        assert_eq!(harness.run(10_000), Stop::Halted);
        let stats = harness.cpu.jit.as_ref().unwrap().stats();
        assert!(
            stats.impatient >= 2,
            "the setup block, then the loop's: {stats:?}"
        );
        assert!(stats.cold_steps < COUNTDOWN_LOOP_INSNS / 2, "{stats:?}");
    }

    #[test]
    fn code_inside_a_block_being_compiled_does_not_get_hot_on_its_own() {
        // The loop body (and its jnz) lie inside the setup block, which is waiting for its
        // module: running them in the interpreter must not make blocks of their own.
        let mut harness = harness_with_a_compile_worker(&COUNTDOWN_LOOP, None);
        run_countdown_and_rewind(&mut harness);
        let jit = harness.cpu.jit.as_ref().unwrap();
        let jnz = LOOP_BODY + 3;
        assert!(
            !jit.pending_starts().contains(&jnz),
            "{:x?}",
            jit.pending_starts()
        );
        assert_eq!(jit.block_index(jnz), None);
    }

    #[test]
    fn siblings_share_one_cache() {
        let mut harness = Harness::new(&ADD_THEN_HLT);
        assert!(harness.enable_jit());
        let mut first = harness.cpu.jit.take().unwrap();
        let mut second = first.sibling();
        let slot = first
            .translate(&mut harness.cpu, CODE_BASE, CODE_BASE)
            .unwrap();
        assert_eq!(second.lookup(CODE_BASE, CODE_BASE), Some(slot));
        assert_eq!(
            second
                .translate(&mut harness.cpu, CODE_BASE, CODE_BASE)
                .unwrap(),
            slot
        );
        assert_eq!(first.stats().translated, 1);
    }
}
