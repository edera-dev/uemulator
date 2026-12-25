//! `extern "C"` entry points that generated code calls back into, plus the exit-code encoding
//! shared with the emitters (`emit.rs`, `emit_x64.rs`) and the prologues (`arch_a64.rs`,
//! `arch_x64.rs`). The addresses are handed to the emitters through `Addrs` in `arch::addrs`.
//! Argument order and count are hard-coded in the call sequences of `emit.rs` (`helper`,
//! `emit_slows`) and `emit_x64.rs`: changing a signature here means updating those.

#[cfg(freestanding)]
use crate::prelude::*;

use crate::cpu::debug::{OP_SYSCALL, OP_SYSRET};
use crate::cpu::decode::{CodeMode, Insn, NO_SEG};
use crate::cpu::exception::{Exception, VECTOR_PAGE_FAULT};
use crate::cpu::exec::OP_IRET;
use crate::cpu::invlpgb::{MODRM_INVLPGB, MODRM_TLBSYNC};
use crate::cpu::modes::JitMode;
use crate::cpu::{Cpu, SEG_CS, SEG_DS, SEG_ES, SEG_FS, SEG_GS, SEG_SS};
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
use crate::cpu::{SEG_NON_SYSTEM, SEG_TYPE_READ_WRITE};

/// Helper return value / low byte of the block exit code: nothing special happened.
pub(crate) const STATUS_OK: u64 = 0;
/// The helper stored a guest exception in `Cpu::pending`; the faulting instruction did not
/// retire. `Cpu::step_block` takes the exception out of `pending`.
pub(crate) const STATUS_EXCEPTION: u64 = 1;
/// The instruction retired but wrote to a page that held translated code (`Cpu::code_written`
/// set `block_exit_requested`), so the rest of the block may be stale and must not run.
/// Returned by `helper_exec` only; the `exit_fail` stub counts such an instruction as retired.
pub(crate) const STATUS_EXIT_REQUESTED: u64 = 2;

/// Block exit code layout, produced by the exit stubs in the prologue and decoded by
/// `Cpu::step_block`: `(retired_insns << EXIT_COUNT_SHIFT) | status`. `emit.rs`/`emit_x64.rs`
/// build the success form with `mov x0/rax, n << 8` and jump to `exit_ok`; the `exit_fail` stub
/// takes the helper status in x0/rax and the failing instruction's block index k in x1/rcx and
/// retires k instructions, or k + 1 for `STATUS_EXIT_REQUESTED`. The stubs hard-code 2 and 8.
pub(crate) const EXIT_COUNT_SHIFT: u32 = 8;
pub(crate) const EXIT_STATUS_MASK: u64 = (1 << EXIT_COUNT_SHIFT) - 1;

/// `Insn::op` for bytes that failed to decode, produced by `Jit::translate`. Executes as #UD.
pub(crate) const OP_INVALID: u16 = 0xffff;

/// aarch64 load result. Two `u64`s are returned in x0/x1 (AAPCS64), so `emit.rs` reads the value
/// from x0 and the status from x1.
#[cfg(target_arch = "aarch64")]
#[repr(C)]
pub(crate) struct LoadResult {
    pub val: u64,
    pub status: u64,
}

/// In test builds, that Rust code entered from a block runs with the host's own floating-point
/// mode and not the one the backend's `arm_float_stub` sets for the guest. Every helper that is
/// called disarmed asks, and `Cpu::step_block` after each run of blocks, so any test that runs
/// generated code checks it.
#[inline(always)]
pub(crate) fn check_host_float_mode(_cpu: &Cpu) {
    #[cfg(all(test, target_arch = "aarch64"))]
    {
        let control: u64;
        // SAFETY: reads a register.
        unsafe { core::arch::asm!("mrs {}, fpcr", out(reg) control, options(nomem, nostack)) };
        assert!(!_cpu.host_float_armed, "Rust runs while armed");
        assert_eq!(control, 0, "Rust runs with the guest's FPCR");
    }
    #[cfg(all(test, target_arch = "x86_64"))]
    {
        const EXCEPTION_FLAGS: u32 = 0x3f;
        const RESET: u32 = 0x1f80;
        let mut control = 0u32;
        // SAFETY: writes the four bytes.
        unsafe { core::arch::asm!("stmxcsr [{}]", in(reg) &raw mut control, options(nostack)) };
        assert!(!_cpu.host_float_armed, "Rust runs while armed");
        assert_eq!(
            control & !EXCEPTION_FLAGS,
            RESET,
            "Rust runs with the guest's MXCSR"
        );
    }
}

/// Runs one instruction through the interpreter. `insn` points into the owning `Block`.
/// `rip` is set first because `Cpu::exec` computes the next rip from `cpu.rip`; on success exec
/// leaves `cpu.rip` at the next instruction (or the branch target), so the caller stores nothing.
pub(crate) extern "C" fn helper_exec(cpu: &mut Cpu, insn: &Insn, rip: u64) -> u64 {
    #[cfg(test)]
    SLOW_ACCESSES.set(SLOW_ACCESSES.get() + 1);
    check_host_float_mode(cpu);
    cpu.rip = rip;
    if let Some(histogram) = cpu.helper_histogram.as_mut() {
        *histogram.entry(insn.histogram_key()).or_default() += 1;
    }
    if chains_after(insn) {
        // The generators go on to the block at the new `rip` when this returns `STATUS_OK`.
        return match cpu.exec_ring_transfer(insn) {
            Ok(()) if cpu.may_chain() => STATUS_OK,
            Ok(()) => STATUS_EXIT_REQUESTED,
            Err(exception) => {
                cpu.pending = Some(exception);
                STATUS_EXCEPTION
            }
        };
    }
    // x87 comes first and skips `Cpu::exec`'s prologue for the reason the float arithmetic below
    // does (musl's number conversions are long double arithmetic). It changes neither AC nor
    // anything the checks after `exec` look at, but for the code page a store may hit. A lock
    // prefix is `Cpu::exec`'s.
    const X87_ESCAPES: core::ops::RangeInclusive<u16> = 0xd8..=0xdf;
    if X87_ESCAPES.contains(&insn.op)
        && insn.mode == CodeMode::Long64
        && !insn.lock
        && cpu.svm.guest.is_none()
    {
        let next = rip.wrapping_add(insn.len as u64);
        let outcome = match cpu.x87_common(insn, next) {
            Some(outcome) => outcome,
            None => cpu.x87(insn, next),
        };
        return match outcome {
            Ok(()) if cpu.block_exit_requested => STATUS_EXIT_REQUESTED,
            Ok(()) => STATUS_OK,
            Err(exception) => {
                cpu.pending = Some(exception);
                STATUS_EXCEPTION
            }
        };
    }
    if matches!(insn.op, 0xaa | 0xab)
        && inline_rep_string(insn)
        && insn.mode == CodeMode::Long64
        && cpu.svm.guest.is_none()
        && cpu.rep_stos_short(
            insn,
            rip.wrapping_add(insn.len as u64),
            INLINE_REP_MAX_BYTES,
        )
    {
        return STATUS_OK;
    }
    // The register forms of the float arithmetic skip `Cpu::exec`'s prologue, which is most of
    // their cost once the lanes run on the host (`docs/plans/31-host-fpu.md`). What the prologue
    // does that they need is the SVM intercept check and the legacy-mode decode, hence the two
    // conditions; they never lock, store or change a debug register, so none of the checks
    // after `exec` below can fire for them either.
    if insn.mode == CodeMode::Long64
        && cpu.svm.guest.is_none()
        && let Some(outcome) = cpu.exec_sse_float_register(insn)
    {
        return match outcome {
            Ok(()) => STATUS_OK,
            Err(exception) => {
                cpu.pending = Some(exception);
                STATUS_EXCEPTION
            }
        };
    }
    match cpu.exec(insn) {
        Ok(()) => {
            // An instruction that set TF, RF, DR7 or DEBUGCTL hands the rest to `step_debug`:
            // generated code never checks for breakpoints. A rep string instruction that stopped
            // after a slice of its iterations (`Cpu::string_iterations`) left `rip` on itself for the run
            // loop to service events and resume it; the block must not run on past it. An sti the
            // generators left to the interpreter opened a shadow only the run loop closes.
            if cpu.block_exit_requested
                || cpu.interrupt_shadow
                || cpu.debug_slow_path()
                || (is_memory_string(insn) && cpu.rip == rip)
                || left_jit_mode(cpu, insn)
            {
                STATUS_EXIT_REQUESTED
            } else {
                STATUS_OK
            }
        }
        Err(exception) => {
            cpu.pending = Some(exception);
            STATUS_EXCEPTION
        }
    }
}

/// Whether `insn`, just run by the interpreter from a block compiled outside 64-bit mode, left the
/// JIT mode the block was compiled for (a segment load, a far transfer, a mode switch). Every
/// instruction that can do that ends the block (`ends_block`) and returns to the run loop, which
/// looks the next block up under the new mode; this is the safety net for one that was missed,
/// and tests panic on it so the list gets fixed. 64-bit blocks need no net for that: the
/// instructions that leave 64-bit mode have always ended blocks. In either mode ldmxcsr, fxrstor
/// and xrstor end the block here when they change what `Cpu::code_tag` says of MXCSR.
fn left_jit_mode(cpu: &Cpu, insn: &Insn) -> bool {
    if insn.mode == CodeMode::Long64 {
        return cpu.left_float_blocks();
    }
    let left = cpu.jit_mode() != Some(JitMode::from_code_tag(cpu.jit_code_tag));
    #[cfg(test)]
    if left && !ends_block(insn) {
        panic!("{insn:?} left the JIT mode without ending its block");
    }
    left || cpu.left_float_blocks()
}

/// `helper_exec` as the aarch64 blocks call it: `pair` is the `[*const Insn, page offset]`
/// constant pair the block keeps next to its code, so the call site is one `adr` instead of two
/// 64-bit immediates. The block is position independent, so the instruction's `rip` is the page
/// offset on top of `page_base` (`emit::PAGE_BASE`).
#[cfg(target_arch = "aarch64")]
pub(crate) extern "C" fn helper_exec_pair(cpu: &mut Cpu, pair: &[u64; 2], page_base: u64) -> u64 {
    // SAFETY: the block that made the pair keeps its `Insn` slice alive (`Block::_insns`).
    let insn = unsafe { &*(pair[0] as *const Insn) };
    helper_exec(cpu, insn, page_base.wrapping_add(pair[1]))
}

/// Bits of `helper_set_rotate_flags`'s word. The bit of a flag that is kept must be clear.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) const ROTATE_KEEPS_CF: u64 = 1 << 2;
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) const ROTATE_KEEPS_OF: u64 = 1 << 3;

/// Finishes an inlined `rol`/`ror`: they replace CF and OF and leave SF/ZF/PF/AF as the
/// instructions before them made them (`Cpu::shift_rotate`), which only the interpreter can
/// resolve from the lazy flags. `packed` has CF in bit 0 and OF in bit 1; `ROTATE_KEEPS_CF` and
/// `ROTATE_KEEPS_OF` in it leave that flag alone too (a bit test changes only CF).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) extern "C" fn helper_set_rotate_flags(cpu: &mut Cpu, packed: u64) {
    merge_rotate_flags(cpu, packed);
}

/// `helper_set_rotate_flags` for the WebAssembly blocks, in the `(cpu, u64) -> u64` shape of
/// `helper_cond` so it is called through a function type every block module already declares
/// (`wasm_encode::COND_TYPE`). Always returns 0.
#[cfg(target_arch = "wasm32")]
pub(crate) extern "C" fn helper_set_rotate_flags(cpu: &mut Cpu, packed: u64) -> u64 {
    merge_rotate_flags(cpu, packed);
    0
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
fn merge_rotate_flags(cpu: &mut Cpu, packed: u64) {
    use crate::cpu::flags::{AF, CF, OF, PF, SF, ZF};
    let mut kept = PF | AF | ZF | SF;
    if packed & ROTATE_KEEPS_CF != 0 {
        kept |= CF;
    }
    if packed & ROTATE_KEEPS_OF != 0 {
        kept |= OF;
    }
    let mut flags = cpu.eflags_full() & kept;
    if packed & 1 != 0 {
        flags |= CF;
    }
    if packed & 2 != 0 {
        flags |= OF;
    }
    cpu.set_eflags_arith(flags);
}

/// Resolves the lazy flag record into `Cpu::eflags` (`lazy_op` becomes `Eflags`), for inline code
/// that reads or replaces single flags: adcx and adox, pushf, the bit tests. Until the next
/// lazy record, generated code may then read and update bits of `eflags` directly. In the
/// `(cpu, u64) -> u64` shape of `helper_cond` so the WebAssembly blocks call it through a type
/// they already declare (`wasm_encode::COND_TYPE`); the argument and the result mean nothing.
pub(crate) extern "C" fn helper_materialize_flags(cpu: &mut Cpu, _unused: u64) -> u64 {
    cpu.materialize_lazy_flags();
    0
}

/// rdtsc for generated code that already checked CR4.TSD and that no SVM guest runs (whose host
/// may intercept it or scale the TSC its own way: those go through the interpreter), and paid
/// the instructions before it into `Cpu::icount`, which the virtual clock counts. Returns the
/// TSC; `(cpu, u64) -> u64` like `helper_cond`.
pub(crate) extern "C" fn helper_rdtsc(cpu: &mut Cpu, _unused: u64) -> u64 {
    check_host_float_mode(cpu);
    cpu.tsc()
}

/// pause on a machine with more than one vCPU and no SVM guest running: what the interpreter
/// does for it (`Cpu::pause_hint`), which may ask the block to end (`block_exit_requested`).
pub(crate) extern "C" fn helper_pause(cpu: &mut Cpu, _unused: u64) -> u64 {
    check_host_float_mode(cpu);
    cpu.pause_hint();
    0
}

/// `helper_sti` argument: sti is its block's last instruction, so the instruction in its shadow is
/// not in the block.
pub(crate) const STI_ENDS_BLOCK: u64 = 1;

/// The rest of an sti that found IF clear at CPL <= IOPL: sets it. If something is waiting to be
/// delivered, it opens the interrupt shadow and asks for the block to end here
/// (`block_exit_requested`), so the run loop runs the next instruction alone and then takes it.
/// Otherwise the block runs on and the shadow needs no bookkeeping: interrupts are only taken
/// between blocks, so one that arrives from here on is taken after the shadowed instruction.
/// That needs the shadowed instruction to be in the block: in `sti; hlt`, an interrupt taken
/// before the hlt is a wakeup lost.
pub(crate) extern "C" fn helper_sti(cpu: &mut Cpu, ends_block: u64) -> u64 {
    check_host_float_mode(cpu);
    cpu.eflags |= crate::cpu::flags::IF;
    if ends_block == STI_ENDS_BLOCK || cpu.block_exit_requested || !cpu.nothing_waits() {
        cpu.interrupt_shadow = true;
        cpu.block_exit_requested = true;
    }
    0
}

#[cfg(test)]
std::thread_local! {
    /// How often this thread's generated code came to Rust for a memory access, or for an
    /// instruction it left to the interpreter.
    pub(crate) static SLOW_ACCESSES: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    /// Probes that went on to `helper_tlb_entry`.
    #[cfg(target_arch = "wasm32")]
    pub(crate) static TLB_ENTRY_CALLS: core::cell::Cell<u64> =
        const { core::cell::Cell::new(0) };
}

/// Runs a slow-path memory access with `Cpu::slow_access_insn` set by the thunk, and clears it
/// afterwards so no later clock read sees it (`Cpu::now_ns`).
fn slow_access<T>(cpu: &mut Cpu, access: impl FnOnce(&mut Cpu) -> T) -> T {
    #[cfg(test)]
    SLOW_ACCESSES.set(SLOW_ACCESSES.get() + 1);
    check_host_float_mode(cpu);
    let result = access(cpu);
    cpu.slow_access_insn = 0;
    result
}

/// Largest linear address outside 64-bit mode.
const LINEAR_MAX_32: u64 = 0xffff_ffff;

/// The string instructions whose only operand is the destination.
const STOS_AND_SCAS: [u16; 4] = [0xaa, 0xab, 0xae, 0xaf];

/// What a slow-path access is for: an implicit stack access faults as #SS.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AccessKind {
    Operand,
    Stack,
}

/// Outside 64-bit mode a flat segment's 4 GiB limit applies to every byte of an access, so one
/// that starts below 4 GiB and runs past it is #SS(0) through SS and #GP(0) through DS or ES
/// (`Cpu::segment_access`). Generated code never sees it: the access crosses a page, so it misses
/// the TLB and lands here. Which segment an operand is through takes decoding the instruction
/// again, from `cpu.rip` as in `load_fault`. An FS or GS operand has had its limit checked by the
/// generated code (`Gen::legacy_segment`): with a base it can run past the top of the linear
/// addresses inside its segment, and goes on at 0. A string instruction's destination is through
/// ES whatever the prefix; that of movs and cmps, which have a source too, never gets here
/// (`Gen::legacy_string`).
fn within_4gib(
    cpu: &mut Cpu,
    linear_addr: u64,
    size: u64,
    kind: AccessKind,
) -> Result<(), Exception> {
    if cpu.is_long64() || linear_addr.wrapping_add(size.max(1) - 1) <= LINEAR_MAX_32 {
        return Ok(());
    }
    let segment = match (kind, cpu.fetch_decode()) {
        (AccessKind::Stack, _) => SEG_SS,
        (AccessKind::Operand, Ok(insn)) if STOS_AND_SCAS.contains(&insn.op) => SEG_ES,
        (AccessKind::Operand, Ok(insn)) if insn.seg != NO_SEG => insn.seg as usize,
        (AccessKind::Operand, Ok(insn)) if insn.ss_default => SEG_SS,
        (AccessKind::Operand, _) => SEG_DS,
    };
    // Of the decode, if the code page went away meanwhile: the segment fault is what counts.
    cpu.drop_vmexit_request();
    match segment {
        SEG_FS | SEG_GS => Ok(()),
        SEG_SS => Err(Exception::stack_fault(0)),
        _ => Err(Exception::general_protection(0)),
    }
}

/// The exception a failed slow-path load reports. Every generator loads the memory operand of a
/// read-modify-write through the ordinary load helper, so a page fault there is re-asked as the
/// write the instruction is about to make (`Cpu::write_intent_fault`): hardware reports W=1. The
/// instruction is decoded again only on that path, from `cpu.rip`, which every caller has set to
/// the instruction's address; page faults cost far more than the decode-cache lookup.
fn load_fault(cpu: &mut Cpu, linear_addr: u64, size: u8, exception: Exception) -> Exception {
    if !matches!(
        exception,
        Exception::Fault {
            vector: VECTOR_PAGE_FAULT,
            ..
        }
    ) {
        return exception;
    }
    match cpu.fetch_decode() {
        Ok(insn) if Cpu::is_memory_read_modify_write(&insn) => {
            cpu.write_intent_fault(linear_addr, size, exception)
        }
        Ok(_) => exception,
        Err(_) => {
            cpu.drop_vmexit_request();
            exception
        }
    }
}

/// Slow-path load, called when the inline TLB probe misses. Generated code does not keep
/// `cpu.rip` current, so the faulting instruction's `rip` is passed in and stored here.
#[cfg(target_arch = "aarch64")]
pub(crate) extern "C" fn helper_load(
    cpu: &mut Cpu,
    linear_addr: u64,
    size: u64,
    rip: u64,
) -> LoadResult {
    cpu.rip = rip;
    match slow_access(cpu, |cpu| {
        within_4gib(cpu, linear_addr, size, AccessKind::Operand)?;
        cpu.read(linear_addr, size as u8)
    }) {
        Ok(value) => LoadResult {
            val: value,
            status: STATUS_OK,
        },
        Err(exception) => {
            cpu.pending = Some(load_fault(cpu, linear_addr, size as u8, exception));
            LoadResult {
                val: 0,
                status: STATUS_EXCEPTION,
            }
        }
    }
}

/// `helper_load` for the implicit stack accesses of push/pop/call/ret: a non-canonical address, or
/// a 32-bit slot across 4 GiB, is #SS(0), not #GP(0) (`Cpu::read_stack`).
#[cfg(target_arch = "aarch64")]
pub(crate) extern "C" fn helper_load_stack(
    cpu: &mut Cpu,
    linear_addr: u64,
    size: u64,
    rip: u64,
) -> LoadResult {
    cpu.rip = rip;
    match slow_access(cpu, |cpu| {
        within_4gib(cpu, linear_addr, size, AccessKind::Stack)?;
        cpu.read_stack(linear_addr, size as u8)
    }) {
        Ok(value) => LoadResult {
            val: value,
            status: STATUS_OK,
        },
        Err(exception) => {
            cpu.pending = Some(exception);
            LoadResult {
                val: 0,
                status: STATUS_EXCEPTION,
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) extern "C" fn helper_store_stack(
    cpu: &mut Cpu,
    linear_addr: u64,
    size: u64,
    value: u64,
    rip: u64,
) -> u64 {
    cpu.rip = rip;
    match slow_access(cpu, |cpu| {
        within_4gib(cpu, linear_addr, size, AccessKind::Stack)?;
        cpu.write_stack(linear_addr, size as u8, value)
    }) {
        Ok(()) => STATUS_OK,
        Err(exception) => {
            cpu.pending = Some(exception);
            STATUS_EXCEPTION
        }
    }
}

/// Slow-path store; returns `STATUS_OK` or `STATUS_EXCEPTION`, never `STATUS_EXIT_REQUESTED`: the
/// emitters poll `block_exit_requested` themselves (`smc_check`) after an inlined instruction
/// that stores, including when the store went through this helper.
#[cfg(target_arch = "aarch64")]
pub(crate) extern "C" fn helper_store(
    cpu: &mut Cpu,
    linear_addr: u64,
    size: u64,
    value: u64,
    rip: u64,
) -> u64 {
    cpu.rip = rip;
    match slow_access(cpu, |cpu| {
        within_4gib(cpu, linear_addr, size, AccessKind::Operand)?;
        cpu.write(linear_addr, size as u8, value)
    }) {
        Ok(()) => STATUS_OK,
        Err(exception) => {
            cpu.pending = Some(exception);
            STATUS_EXCEPTION
        }
    }
}

// x86-64 variants: at most four arguments (Win64 passes more on the stack) and no 16-byte
// struct return (Win64 returns it through a hidden pointer). The JIT stores `cpu.rip` itself.
// The WebAssembly backend uses them too: a wasm function returns one value, so the load result
// comes back through memory there as well.
/// `out` points at the 8-byte result slot in the block's stack frame (`OUT` in `emit_x64.rs`), or
/// at the slot the wasm JIT keeps for it (`wasm::SharedJit::out`).
#[cfg(any(target_arch = "x86_64", target_arch = "wasm32"))]
pub(crate) extern "C" fn helper_load_via_out(
    cpu: &mut Cpu,
    linear_addr: u64,
    size: u64,
    out: *mut u64,
) -> u64 {
    match slow_access(cpu, |cpu| {
        within_4gib(cpu, linear_addr, size, AccessKind::Operand)?;
        cpu.read(linear_addr, size as u8)
    }) {
        Ok(value) => {
            unsafe { *out = value };
            STATUS_OK
        }
        Err(exception) => {
            cpu.pending = Some(load_fault(cpu, linear_addr, size as u8, exception));
            STATUS_EXCEPTION
        }
    }
}

/// Stack flavor of `helper_load_via_out`; see `helper_load_stack`.
#[cfg(any(target_arch = "x86_64", target_arch = "wasm32"))]
pub(crate) extern "C" fn helper_load_stack_via_out(
    cpu: &mut Cpu,
    linear_addr: u64,
    size: u64,
    out: *mut u64,
) -> u64 {
    match slow_access(cpu, |cpu| {
        within_4gib(cpu, linear_addr, size, AccessKind::Stack)?;
        cpu.read_stack(linear_addr, size as u8)
    }) {
        Ok(value) => {
            unsafe { *out = value };
            STATUS_OK
        }
        Err(exception) => {
            cpu.pending = Some(exception);
            STATUS_EXCEPTION
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "wasm32"))]
pub(crate) extern "C" fn helper_store_stack_x64(
    cpu: &mut Cpu,
    linear_addr: u64,
    size: u64,
    value: u64,
) -> u64 {
    match slow_access(cpu, |cpu| {
        within_4gib(cpu, linear_addr, size, AccessKind::Stack)?;
        cpu.write_stack(linear_addr, size as u8, value)
    }) {
        Ok(()) => STATUS_OK,
        Err(exception) => {
            cpu.pending = Some(exception);
            STATUS_EXCEPTION
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "wasm32"))]
pub(crate) extern "C" fn helper_store_x64(
    cpu: &mut Cpu,
    linear_addr: u64,
    size: u64,
    value: u64,
) -> u64 {
    match slow_access(cpu, |cpu| {
        within_4gib(cpu, linear_addr, size, AccessKind::Operand)?;
        cpu.write(linear_addr, size as u8, value)
    }) {
        Ok(()) => STATUS_OK,
        Err(exception) => {
            cpu.pending = Some(exception);
            STATUS_EXCEPTION
        }
    }
}

/// Set in `helper_tlb_entry`'s `access` for a store.
#[cfg(target_arch = "wasm32")]
pub(crate) const TLB_ENTRY_STORES: u32 = 1 << 16;

/// Where a WebAssembly block looks when its inline probe misses: the address of the TLB entry,
/// data or displaced (`TLB_DISPLACED_OFFSET`), that lets an access to the bytes from `linear` to
/// `linear` plus the low half of `access` through, or 0 when none does or they cross a page. The
/// counterpart of `arch_a64::displaced_probe`, in Rust because a call into this module costs a
/// block the same as one to a generated stub would.
#[cfg(target_arch = "wasm32")]
pub(crate) extern "C" fn helper_tlb_entry(cpu: &mut Cpu, access: u32, linear: u64) -> u64 {
    #[cfg(test)]
    TLB_ENTRY_CALLS.set(TLB_ENTRY_CALLS.get() + 1);
    let last = linear.wrapping_add((access & (TLB_ENTRY_STORES - 1)) as u64);
    cpu.tlb_entry_for(linear, last, access & TLB_ENTRY_STORES != 0)
        .map_or(0, |entry| entry as usize as u64)
}

/// Evaluates condition code `cc` (low four bits of the Jcc/SETcc/CMOVcc opcode) against the
/// guest flags. Used when the emitter cannot test host flags directly.
pub(crate) extern "C" fn helper_cond(cpu: &mut Cpu, cc: u64) -> u64 {
    cpu.condition_holds(cc as u8) as u64
}

/// The instructions an emitter may lower with its own exit sequence (`try_inline` returns true
/// and the block stops): jcc rel8/rel32, jmp rel8/rel32, call rel32, ret, and near indirect
/// call/jmp (`ff /2`, `ff /4`; a form the emitter does not lower goes to the interpreter helper,
/// which also ends the block). All of them are also `ends_block`. Keep in step with the terminal
/// arms of `try_inline`.
/// jcc rel8 and rel32: the one kind of block end the block compilers decode past
/// (`blocks::decode_block`), making the taken branch a side exit.
pub(crate) fn is_conditional_branch(insn: &Insn) -> bool {
    matches!(insn.op, 0x70..=0x7f | 0x180..=0x18f | JRCXZ)
}

/// `crc32 r, r/m8` and `crc32 r, r/m16/32/64` (F2 0f38 f0/f1; without F2 the opcodes are movbe).
/// The native generators lower them to the host's own CRC-32C instruction; WebAssembly has none,
/// so its generator looks the bytes up in the interpreter's tables (`cpu::crc32c_tables`).
pub(crate) const CRC32_BYTE: u16 = 0x2f0;
pub(crate) const CRC32: u16 = 0x2f1;

/// The operand size of a memory read-modify-write the generators lower (`memory_rmw_op`): the
/// byte opcodes (add/or/and/sub/xor r/m8 with a register or imm8, inc/dec r/m8, xchg, cmpxchg
/// and xadd r/m8) work on one byte whatever the operand-size prefixes say.
pub(crate) fn rmw_operand_size(insn: &Insn) -> u8 {
    match insn.op {
        0x00 | 0x08 | 0x20 | 0x28 | 0x30 | 0x80 | 0x86 | 0xfe | 0x1b0 | 0x1c0 => 1,
        _ => insn.opsize,
    }
}

/// A count of `rol/ror r/m16, imm8` that, either way, swaps the two bytes: how compilers write
/// `htons`/`ntohs`, lowered to one byte swap where the host has one.
/// The wasm generator needs no special case: its replicated 32-bit rotate is already one step.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) const BYTE_SWAP_ROTATE_COUNT: u32 = 8;

/// x86 masks the count of a byte or word rotation to 5 bits, as for a doubleword, and then
/// rotates by it modulo the width: `rol ax, 16` changes no bit but still sets CF and OF.
pub(crate) const NARROW_ROTATE_COUNT_MASK: u32 = 0x1f;

/// bextr's control operand: start in bits 7:0, length in the `BEXTR_FIELD_MASK` bits above
/// `BEXTR_LENGTH_SHIFT`.
pub(crate) const BEXTR_LENGTH_SHIFT: u32 = 8;
pub(crate) const BEXTR_FIELD_MASK: u64 = 0xff;

/// `jrcxz rel8` (`jecxz` with a 67 prefix): branches when rcx (ecx) is zero, without reading or
/// writing flags. The generators lower it as a jcc on the count register, so it is a
/// conditional branch to the block decoder too: blocks run on past it.
pub(crate) const JRCXZ: u16 = 0xe3;

pub(crate) fn is_inline_terminator(insn: &Insn) -> bool {
    matches!(
        insn.op,
        0x70..=0x7f | 0x180..=0x18f | JRCXZ | 0xe9 | 0xeb | 0xe8 | 0xc3 | 0xc2
    ) || (insn.op == 0xff && matches!(insn.reg & 7, 2 | 4))
}

/// `rep movs` and `rep stos` (F3 or F2: both repeat them) the generators run inline: 64-bit code
/// with 64-bit addressing, or 32-bit code with 32-bit addressing (`Flat32`'s DS and ES are flat
/// and writable), and a source with no segment base. The generated code runs the whole
/// instruction when it fits in the current source and destination pages, forward only (DF = 0)
/// and through TLB hits, and otherwise hands all of it to `helper_exec` (the interpreter's
/// `string_iterations` or `string_iterations_legacy`). Its condition on the source excludes FS and GS (and CS,
/// which may be execute-only outside 64-bit mode); the other bases are zero.
pub(crate) fn inline_rep_string(insn: &Insn) -> bool {
    let copies = matches!(insn.op, 0xa4 | 0xa5);
    let address_size = match insn.mode {
        CodeMode::Long64 => !insn.addr32,
        CodeMode::Bits32 => insn.addr32,
        CodeMode::Bits16 => false,
    };
    (copies || matches!(insn.op, 0xaa | 0xab))
        && insn.rep != 0
        && address_size
        && !insn.addr16
        && !insn.lock
        && !(copies && matches!(insn.seg as usize, SEG_FS | SEG_GS))
        && !(copies && insn.mode != CodeMode::Long64 && insn.seg as usize == SEG_CS)
}

/// `repe`/`repne` cmps and scas the aarch64 and WebAssembly generators scan inline: 32-bit code
/// with 32-bit addressing and a flat source (no FS, GS or CS override). See `Gen::rep_compare`.
pub(crate) fn inline_rep_compare(insn: &Insn) -> bool {
    matches!(insn.op, 0xa6 | 0xa7 | 0xae | 0xaf)
        && insn.rep != 0
        && insn.mode == CodeMode::Bits32
        && insn.addr32
        && !insn.lock
        && !matches!(insn.seg as usize, SEG_FS | SEG_GS | SEG_CS)
}

/// The most bytes an inline `rep movs`/`rep stos` writes (`inline_rep_string`); a longer one goes
/// to `Cpu::rep_bulk`. Its host memmove or memset costs about 20 ns plus 0.011 ns a byte on an
/// M-series core against the aarch64 loop's 0.04 ns a byte, so they cross near 600 bytes
/// (`jit::bench` `rep-movs-4k`; `docs/plans/20-jit-perf.md` round 10). On x86-64 the host's own
/// `rep movsb` would do at any size on real hardware, but under Rosetta it runs a byte at a time
/// (4 KiB in 1.1 us against `rep_bulk`'s 0.12), so the cap applies there too. A multiple of 8,
/// so the loops' 8-byte steps stay whole elements.
pub(crate) const INLINE_REP_MAX_BYTES: u64 = 512;

/// What a `size`-byte value is multiplied by to repeat it across 8 bytes (`rep stos` in 8-byte
/// steps): the value must be zero-extended first.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
pub(crate) fn replicate_multiplier(size: u8) -> u64 {
    u64::MAX / ((1u128 << (size as u32 * 8)) - 1) as u64
}

/// The element size of a string instruction: a byte for the even opcodes, else the operand size.
pub(crate) fn string_element_size(insn: &Insn) -> u8 {
    if insn.op & 1 == 0 { 1 } else { insn.opsize }
}

/// movs, cmps, stos, lods and scas without a rep prefix in 64-bit code with 64-bit addressing
/// and no FS or GS override (whose base the generators would have to add). musl's `memcpy`
/// copies its unaligned head and its tail below 8 bytes with a bare `movsb` in a loop, so a
/// 4-byte `memcpy` is four of them: qsort of 1M ints sent 115M to the interpreter
/// (`docs/plans/45-qemu-tcg-bench.md`).
pub(crate) fn inline_long_string(insn: &Insn) -> bool {
    matches!(insn.op, 0xa4..=0xa7 | 0xaa..=0xaf)
        && insn.mode == CodeMode::Long64
        && !insn.addr32
        && insn.rep == 0
        && !insn.lock
        && !matches!(insn.seg as usize, SEG_FS | SEG_GS)
}

/// movs, cmps, stos, lods and scas: with a rep prefix they may stop part way (`helper_exec`).
pub(crate) fn is_memory_string(insn: &Insn) -> bool {
    matches!(insn.op, 0xa4..=0xa7 | 0xaa..=0xaf)
}

/// rdsspd/rdsspq (`f3 0f 1e /1`, register form). It sits in the `0f 18..1f` hint-nop group the
/// block compilers emit nothing for, but with a shadow stack in use it writes SSP, so they leave
/// it to the interpreter (rare: a context switch, a stack unwinder).
pub(crate) fn is_rdssp(insn: &Insn) -> bool {
    insn.op == 0x11e && insn.rep == 1 && insn.md == 3 && insn.reg & 7 == 1
}

/// Register forms of `0f 01` (group 7) that the block compilers continue past.
pub(crate) const MODRM_SWAPGS: u8 = 0xf8;
pub(crate) const MODRM_RDTSCP: u8 = 0xf9;
pub(crate) const MODRM_CLAC: u8 = 0xca;
pub(crate) const MODRM_STAC: u8 = 0xcb;
pub(crate) const MODRM_RDPKRU: u8 = 0xee;

/// `0f 20` and `0f 22`: mov from and to a control register (ModRM.reg, with REX.R, is its number).
const MOV_FROM_CR: u16 = 0x120;
const MOV_TO_CR: u16 = 0x122;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const CR0: u8 = 0;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const CR2: u8 = 2;
const CR3: u8 = 3;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const CR4: u8 = 4;
pub(crate) const CR8: u8 = 8;
/// CR0, CR2, CR3 and CR4, whose reads the native generators lower.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) const PLAIN_CONTROL_REGISTERS: [u8; 4] = [CR0, CR2, CR3, CR4];

/// Where `Cpu` keeps one of `PLAIN_CONTROL_REGISTERS`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn control_register_offset(register: u8) -> usize {
    use core::mem::offset_of;
    match register {
        CR0 => offset_of!(Cpu, cr0),
        CR2 => offset_of!(Cpu, cr2),
        CR3 => offset_of!(Cpu, cr3),
        CR4 => offset_of!(Cpu, cr4),
        _ => unreachable!("cr{register} is not a plain control register"),
    }
}

/// Whether a block that ends at `insn` goes on to the next block through the chain stub, like an
/// indirect jump, when `helper_exec` returns `STATUS_OK` for it: the instructions of the
/// kernel's entry, exit and address-space switch paths that end a block but usually leave the run
/// loop nothing to do. `Cpu::may_chain` decides each time. The privilege level may have changed, so
/// the generators reload their TLB base first. Not `wrmsr` or the other control registers: they
/// change what the run loop latches (modes, counters, deadlines).
pub(crate) fn chains_after(insn: &Insn) -> bool {
    const INVLPG: u8 = 7;
    if insn.mode != CodeMode::Long64 || insn.lock || insn.vex || insn.evex {
        return false;
    }
    match insn.op {
        OP_SYSCALL | OP_SYSRET | OP_IRET => true,
        MOV_TO_CR => insn.reg == CR3,
        0x101 if insn.md == MODRM_MOD_REGISTER => {
            matches!(insn.modrm, MODRM_INVLPGB | MODRM_TLBSYNC)
        }
        0x101 => insn.reg & 7 == INVLPG,
        _ => false,
    }
}

/// True if the block must end after `insn`. The set is an allow-list of what the block compilers
/// cannot continue past: control transfers; string and I/O instructions (they loop on `rep` or
/// have device side effects); and instructions that change interrupt delivery, segmentation,
/// privilege, paging or other control state that the run loop must observe before the next
/// instruction. Opcodes at or above 0x100 are `0f xx` (`decode` puts the opcode map in bits 8+).
pub(crate) fn ends_block(insn: &Insn) -> bool {
    match insn.op {
        // jcc rel8, loopnz/loopz/loop/jcxz, call rel32, jmp rel32/rel8, ret near/far (with and
        // without imm16), int3, int imm8, iret, int1, hlt, lss/lfs/lgs
        0x70..=0x7f
        | 0xe0..=0xe3
        | 0xe8
        | 0xe9
        | 0xeb
        | 0xc2
        | 0xc3
        | 0xca
        | 0xcb
        | 0xcc
        | 0xcd
        | 0xcf
        | 0xf1
        | 0xf4
        | LSS
        | LFS
        | LGS => true,
        // ins/outs, in/out imm8, in/out dx, popf, mov sreg. `cli` is not here: interrupts
        // are only taken between blocks, so the rest of the block runs exactly as it would with
        // IF already clear. Nor is `sti`: it leaves the block itself when an interrupt is
        // waiting for it (`helper_sti`). The memory string instructions (movs, cmps, stos,
        // lods, scas) are not here either: `helper_exec` leaves the block when a rep stops part
        // way, and otherwise the block runs on (the kernel's clear_page and memcpy are rep stos
        // and rep movs, and each used to cost a trip through the run loop).
        0x6c..=0x6f | 0xe4..=0xe7 | 0xec..=0xef | 0x9d | 0x8e => true,
        // swapgs, rdtscp, clac, stac and rdpkru change nothing a block caches: generated code reads the
        // GS base from `Cpu` on every access, and the soft TLB caches a supervisor access to a
        // user page under SMAP only while AC is set, with clac emptying those entries in the
        // interpreter (`Cpu::forget_ac_translations`) before the block's next probe. They sit on
        // the syscall entry and exit paths, where ending a block at each one costs a trip
        // through the run loop.
        0x101
            if matches!(
                insn.modrm,
                MODRM_SWAPGS | MODRM_RDTSCP | MODRM_CLAC | MODRM_STAC | MODRM_RDPKRU
            ) =>
        {
            false
        }
        // mov to and from CR8 in 64-bit code: Windows' IRQL, moved around every spin lock. A
        // read or raise changes nothing a block depends on, and a write that lets a waiting
        // interrupt in asks `helper_exec` to leave the block after it (`Cpu::mov_cr_dr`), where
        // the run loop takes the interrupt. Outside 64-bit mode CR8 is only `lock mov cr0`
        // (AltMovCr8), which stays with the other control registers.
        MOV_FROM_CR | MOV_TO_CR if insn.mode == CodeMode::Long64 && insn.reg == CR8 => false,
        // Reading a control register changes nothing.
        MOV_FROM_CR if insn.mode == CodeMode::Long64 => false,
        // group 5: call/jmp indirect, near and far
        0xff => matches!(insn.reg & 7, 2..=5),
        // syscall, clts, sysret, ud2, jcc rel32, pop fs, pop gs, mov to/from cr/dr, wrmsr,
        // groups 6 and 7 (lldt/ltr/lgdt/lidt/lmsw/invlpg/...)
        0x105..=0x107
        | 0x10b
        | 0x180..=0x18f
        | 0x1a1
        | 0x1a9
        | 0x120..=0x123
        | 0x130
        | 0x100
        | 0x101
        | OP_INVALID => true,
        _ => insn.mode != CodeMode::Long64 && ends_legacy_block(insn),
    }
}

/// `pop es`, `pop ss`, `pop ds`: one-byte opcodes that do not exist in 64-bit mode.
const POP_ES: u16 = 0x07;
const POP_SS: u16 = 0x17;
const POP_DS: u16 = 0x1f;
/// Far `call ptr16:32` and far `jmp ptr16:32`, `into`, and `les`/`lds` (VEX prefixes when they
/// would have a register operand, which `Insn::vex` then says).
const CALL_FAR_DIRECT: u16 = 0x9a;
const JMP_FAR_DIRECT: u16 = 0xea;
const INTO: u16 = 0xce;
const LES: u16 = 0xc4;
const LDS: u16 = 0xc5;
/// `lss`, `lfs`, `lgs`.
const LSS: u16 = 0x1b2;
const LFS: u16 = 0x1b4;
const LGS: u16 = 0x1b5;
const SYSENTER: u16 = 0x134;
const SYSEXIT: u16 = 0x135;

/// What else ends a block outside 64-bit mode: everything that can change a segment register,
/// the mode or the privilege level there and is not already in `ends_block`'s 64-bit list
/// (`mov sreg`, `pop fs/gs`, `iret`, `retf`, far `call`/`jmp` through memory, `int`, the control
/// registers). The run loop must look the next block up under the new mode
/// (`docs/plans/42-legacy-jit.md`).
fn ends_legacy_block(insn: &Insn) -> bool {
    match insn.op {
        POP_ES | POP_SS | POP_DS | CALL_FAR_DIRECT | JMP_FAR_DIRECT | INTO | SYSENTER | SYSEXIT => {
            true
        }
        LES | LDS => !insn.vex,
        _ => false,
    }
}

/// Whether a memory operand's address size is the one the generators form addresses in: 64 bits
/// in 64-bit code (a `67` prefix there stays in the interpreter), 32 bits in 32-bit code, where
/// `effective_address` truncates the sum (a `67` prefix there is 16-bit addressing). Only the
/// aarch64 and WebAssembly generators lower 32-bit code (`LOWERS_LEGACY`); the x86-64 one sees
/// 64-bit code only.
pub(crate) fn plain_address_size(insn: &Insn) -> bool {
    match insn.mode {
        CodeMode::Long64 => !insn.addr32,
        CodeMode::Bits32 => insn.addr32,
        CodeMode::Bits16 => false,
    }
}

/// ModRM `mod` of a register operand.
const MODRM_MOD_REGISTER: u8 = 3;

/// `Seg::flags` bits 9..=12: the type's write (data) bit, expand-down bit, executable bit and
/// the S bit. The generators' inline FS/GS check extracts them as one field and wants a
/// writable, expand-up, non-system data segment: write and S set, the other two clear.
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
pub(crate) const SEG_TYPE_FIRST_BIT: u32 = SEG_TYPE_READ_WRITE.trailing_zeros();
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
pub(crate) const SEG_TYPE_BITS: u32 = 4;
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
pub(crate) const SEG_TYPE_FAST_DATA: u32 =
    (SEG_TYPE_READ_WRITE | SEG_NON_SYSTEM) >> SEG_TYPE_FIRST_BIT;
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
const _: () = assert!(SEG_NON_SYSTEM >> SEG_TYPE_FIRST_BIT == 1 << (SEG_TYPE_BITS - 1));
/// The widest operand `legacy_inlinable` lets through with an FS or GS override (no vector
/// forms, no cmpxchg8b): the inline limit check covers this many bytes, so a 1-byte access in
/// the last 3 bytes of a segment takes the interpreter, which is only slower.
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
pub(crate) const LEGACY_MAX_OPERAND: u32 = 4;

/// A memory operand whose address is changed after `effective_address` forms it, or that is
/// not a data access: a segment check on the formed address would not cover it.
fn moves_its_address(insn: &Insn) -> bool {
    matches!(insn.op, 0x1a3 | 0x1ab | 0x1b3 | 0x1bb)
        || (insn.op == 0xff && matches!(insn.reg & 7, 2..=5))
}

/// Whether the generators may lower `insn` at all: always in 64-bit mode, by `legacy_inlinable`
/// outside it.
pub(crate) fn inlinable_in_mode(insn: &Insn) -> bool {
    insn.mode == CodeMode::Long64 || (LOWERS_LEGACY && legacy_inlinable(insn))
}

/// Only the aarch64 and WebAssembly generators have 32-bit lowerings (truncated addresses,
/// 4-byte stack slots, masked EIP, the FS/GS check) so far. The x86-64 generator's 64-bit
/// lowerings would accept many allowed forms with 64-bit semantics, so on that host every
/// legacy instruction runs through `helper_exec` until it gets its own (plan 42, stage 2).
pub(crate) const LOWERS_LEGACY: bool = cfg!(any(target_arch = "aarch64", target_arch = "wasm32"));

/// Whether the generators may lower `insn`, decoded outside 64-bit mode, with their 64-bit
/// lowering adjusted for its mode; everything else runs through `helper_exec`. An allow-list,
/// so a form is compiled only once a differential case in a 32-bit harness covers it
/// (`jit/diff_legacy.rs`).
pub(crate) fn legacy_inlinable(insn: &Insn) -> bool {
    // 32-bit code with 32-bit addressing only.
    if insn.mode != CodeMode::Bits32 || !insn.addr32 || insn.vex || insn.evex {
        return false;
    }
    let memory =
        insn.has_modrm && insn.md != MODRM_MOD_REGISTER || (0xa0..=0xa3).contains(&insn.op);
    // An override means nothing to lea or to a form without a memory operand (gcc pads with
    // `2e`-prefixed lea and nop). A CS operand reads through a segment that may be
    // execute-only: the interpreter's. FS and GS have a base and a limit, which the aarch64
    // generator checks inline for a plain data operand (`Gen::legacy_segment`), not for the
    // forms that move the address after forming it (bt with a register offset) or use it as
    // a branch target.
    if memory && insn.op != 0x8d {
        match insn.seg as usize {
            SEG_CS => return false,
            SEG_FS | SEG_GS if moves_its_address(insn) => return false,
            _ => {}
        }
    }
    let fs_or_gs = matches!(insn.seg as usize, SEG_FS | SEG_GS);
    let group = insn.reg & 7;
    match insn.op {
        // mov al/eax with an absolute offset
        0xa0..=0xa3 => true,
        // movs, cmps, stos, lods, scas without rep, through DS (or FS/GS) and ES; a CS source
        // may be execute-only
        0xa4..=0xa7 | 0xaa..=0xaf if insn.rep == 0 => insn.seg as usize != SEG_CS,
        // rep movs and rep stos within a page, repe/repne cmps and scas that end within one
        0xa4 | 0xa5 | 0xaa | 0xab => inline_rep_string(insn),
        0xa6 | 0xa7 | 0xae | 0xaf => inline_rep_compare(insn),
        // add/or/adc/sbb/and/sub/xor/cmp in their six forms
        0x00..=0x3f => insn.op & 7 < 6,
        // group 1 (82 is an alias the decoder leaves to the interpreter), test, xchg, mov,
        // mov r/m from a segment register, lea
        0x80 | 0x81 | 0x83..=0x8d => true,
        // nop and pause, xchg eax with a register, cwde/cdq, test eax with an immediate,
        // mov r with an immediate
        0x90..=0x99 | 0xa8 | 0xa9 | 0xb0..=0xbf => true,
        // shifts and rotates, mov r/m with an immediate, imul with an immediate
        0xc0 | 0xc1 | 0xd0..=0xd3 | 0xc6 | 0xc7 | 0x69 | 0x6b => true,
        // group 3, inc/dec r/m8, cld/std, cli/sti (the generators check CPL and IOPL and leave
        // a fault or VME/PVI's virtual flag to the interpreter)
        0xf6 | 0xf7 | 0xfe | 0xfc | 0xfd | 0xfa | 0xfb => true,
        // SSE moves (movntps zeroes pages in Windows), through a flat segment: the inline FS/GS
        // check covers operands up to `LEGACY_MAX_OPERAND` bytes, not 16
        0x110 | 0x111 | 0x128 | 0x129 | MOVNTPS | MOVNTDQ | MOVNTDQA | 0x16f | 0x17f => {
            !memory || !fs_or_gs
        }
        // inc/dec r/m (and the one-byte inc/dec r32 `decode_block` turns into them); call,
        // jmp and push r/m with a 4-byte slot (far call and jmp end the block)
        0xff => group <= 1 || matches!(group, 2 | 4 | 6) && !insn.p66,
        // push and pop of a register or an immediate, leave, and the near branches: the stack
        // slot is 4 bytes and EIP wraps at 4 GiB; with a 66 prefix they are 16-bit
        // pushf and popf, and jecxz (with a 67 prefix it is jcx, which `addr32` already turned
        // away)
        0x50..=0x5f
        | 0x68
        | 0x6a
        | 0xc9
        | 0x70..=0x7f
        | 0xe8
        | 0xe9
        | 0xeb
        | 0xc2
        | 0xc3
        | 0x9c
        | 0x9d
        | 0xe3 => !insn.p66,
        // cmpxchg8b through a flat segment: the inline FS/GS check covers `LEGACY_MAX_OPERAND`
        // bytes, not 8
        0x1c7 => memory && group == 1 && insn.rep == 0 && !fs_or_gs,
        0x180..=0x18f => !insn.p66,
        // cmovcc, setcc, bt/bts/btr/btc, shld/shrd, imul r, r/m, cmpxchg, xadd, movzx/movsx,
        // bsf/bsr (tzcnt/lzcnt with f3), bswap, rdtsc
        0x140..=0x14f
        | 0x190..=0x19f
        | 0x1a3
        | 0x1ab
        | 0x1b3
        | 0x1bb
        | 0x1ba
        | 0x1a4
        | 0x1a5
        | 0x1ac
        | 0x1ad
        | 0x1af
        | 0x1b0
        | 0x1b1
        | 0x1c0
        | 0x1c1
        | 0x1b6
        | 0x1b7
        | 0x1be
        | 0x1bf
        | 0x1bc
        | 0x1bd
        | 0x1c8..=0x1cf
        | 0x131 => true,
        _ => false,
    }
}

/// For each instruction of a block, whether the lazy flags it records must really be stored.
/// A record is dead when a later instruction overwrites all the arithmetic flags before anything
/// can look at them, so only runs of register-only ALU instructions are ever skipped. What can
/// look: a flag reader (jcc, setcc, cmov, adc, inc, a helper-executed instruction, ...), anything
/// that can fault (an exception pushes the flags), and the end of the block (the successor may
/// read them). Only the register-only flag writers listed in `writes_all_flags` get `false`;
/// the answer for every other instruction is `true`, as is the answer for a writer whose
/// flags are still wanted.
///
/// The native generators ask this; the WebAssembly one defers every record it can instead
/// (`emit_wasm::Gen::pending_record`).
///
/// `needed` is a spare list, whose contents are dropped.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn flag_record_needed(insns: &[Insn], mut needed: Vec<bool>) -> Vec<bool> {
    needed.clear();
    needed.resize(insns.len(), true);
    let mut live = true;
    for (index, insn) in insns.iter().enumerate().rev() {
        if writes_all_flags(insn) {
            needed[index] = live;
            live = false;
        } else if !leaves_flags_alone(insn) {
            live = true;
        }
    }
    needed
}

/// Whether the flags instruction `index` would leave are overwritten before anything can read
/// them: what follows it in the block, up to a register-only writer of every flag, neither reads
/// flags nor can fault (the rule of `flag_record_needed`, asked about one instruction). The
/// generators then lower instructions whose flags cost a helper call (rotates, and on
/// WebAssembly a 64-bit `imul`) without them. OpenSSL's AES-CBC loop spent 23% of its time
/// merging the flags of rotates whose flags a later `xor` replaced.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn flags_dead_after(insns: &[Insn], index: usize) -> bool {
    flags_dead_before(&insns[index + 1..])
}

/// `flags_dead_after` for the flags that code starting with `insns` is entered with.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn flags_dead_before(insns: &[Insn]) -> bool {
    for insn in insns {
        if writes_all_flags(insn) {
            return true;
        }
        if !leaves_flags_alone(insn) {
            return false;
        }
    }
    false
}

/// `writes_all_flags`, whatever the operands: a memory form too, which can fault before it does.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn replaces_all_flags(insn: &Insn) -> bool {
    writes_all_flags(&Insn { md: 3, ..*insn })
}

const ALU_ADC: u16 = 2;
const ALU_SBB: u16 = 3;

/// Register-only instructions that set every arithmetic flag from their result alone, reading
/// none: add/or/and/sub/xor/cmp and test with a register or immediate source and a register
/// destination. adc and sbb read CF; every memory form can fault.
fn writes_all_flags(insn: &Insn) -> bool {
    if insn.lock {
        return false;
    }
    let register_form = !insn.has_modrm || insn.md == 3;
    match insn.op {
        // add/or/adc/sbb/and/sub/xor/cmp in the forms r/m,r (0, 1), r,r/m (2, 3), al,imm8 (4)
        // and eax,imm32 (5)
        0x00..=0x3f if insn.op & 7 < 6 => {
            register_form && !matches!((insn.op >> 3) & 7, ALU_ADC | ALU_SBB)
        }
        // group 1 with an immediate: /2 and /3 are adc and sbb
        0x80 | 0x81 | 0x83 => register_form && !matches!(insn.reg & 7, 2 | 3),
        // test r/m,r and test al/eax,imm
        0x84 | 0x85 | 0xa8 | 0xa9 => register_form,
        // group 3: /0 and /1 are test r/m,imm
        0xf6 | 0xf7 => register_form && insn.reg & 7 <= 1,
        // shl, shr and sar by an immediate or 1; a count of zero after masking writes no flags
        0xc0 | 0xc1 | 0xd0 | 0xd1 => {
            // c0 is a byte shift with REX.W too, when `opsize` is 8.
            let count_mask = if insn.op == 0xc1 && insn.opsize == 8 {
                63
            } else {
                31
            };
            register_form && insn.reg & 7 >= 4 && (insn.op >= 0xd0 || insn.imm & count_mask != 0)
        }
        // popcnt (without F3 it is #UD); tzcnt, lzcnt, bsf and bsr
        0x1b8 => register_form && insn.rep == 1,
        0x1bc | 0x1bd => register_form && insn.rep < 2,
        // imul r, r/m and imul r, r/m, imm
        0x69 | 0x6b | 0x1af => register_form,
        _ => false,
    }
}

/// The condition codes, as a bit set, that jcc, setcc and cmovcc test on the flags instruction
/// `index` leaves, up to the first instruction that is none of those or a move. A guide to what is
/// worth having in the host flags, not a promise: a branch's target may test another.
#[cfg(target_arch = "aarch64")]
pub(crate) fn conditions_read(insns: &[Insn], index: usize) -> u16 {
    let mut read = 0;
    for insn in &insns[index + 1..] {
        match insn.op {
            0x70..=0x7f | 0x140..=0x14f | 0x180..=0x18f | 0x190..=0x19f => {
                read |= 1 << (insn.op & 0xf);
            }
            0x50..=0x5f | 0x88..=0x8b | 0xc6 | 0xc7 | 0x1b6 | 0x1b7 | 0x1be | 0x1bf => {}
            _ if leaves_flags_alone(insn) => {}
            // Whatever is at the target.
            0xe9 | 0xeb => return u16::MAX,
            _ => break,
        }
    }
    read
}

/// Register-only instructions that neither read nor write flags and cannot fault.
fn leaves_flags_alone(insn: &Insn) -> bool {
    if insn.lock || insn.rep != 0 {
        return false;
    }
    match insn.op {
        // mov r/m,r and r,r/m (register forms), mov r,imm, mov r/m,imm (register form)
        0x88..=0x8b => insn.md == 3,
        0xb0..=0xbf => true,
        0xc6 | 0xc7 => insn.md == 3 && insn.reg & 7 == 0,
        // lea only computes an address (its register form is #UD)
        0x8d => insn.md != 3,
        // movsxd (arpl outside 64-bit mode, which writes ZF), movzx and movsx from a register
        0x63 => insn.md == 3 && insn.mode == CodeMode::Long64,
        0x1b6 | 0x1b7 | 0x1be | 0x1bf => insn.md == 3,
        // cwde/cdqe and cdq/cqo
        0x98 | 0x99 => true,
        // not of a register (group 3 /2); MD5's rounds put it between a rotate and the next
        // flag writer
        0xf6 | 0xf7 => insn.md == 3 && insn.reg & 7 == 2,
        // bswap
        0x1c8..=0x1cf => true,
        _ => false,
    }
}

/// The 128-bit whole-register moves the generators lower inline: movups/movupd, movaps/movapd and
/// movdqu/movdqa, legacy-encoded, register or memory form.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VectorMove {
    /// The destination is the xmm register `reg`; otherwise it is `rm` (register) or memory.
    pub load: bool,
    /// A memory operand must be 16-byte aligned (#GP(0) otherwise): movaps, movapd, movdqa.
    pub aligned: bool,
}

/// `Some` for the forms `VectorMove` describes. The scalar forms (`f3`/`f2` movss/movsd, which
/// merge into the low lane), movlps/movhps, MMX `movq` and every VEX/EVEX form are not included:
/// `Insn::op` carries a flag for the VEX and EVEX ones, so they never match.
/// movntps/movntpd m128, xmm (0f 2b, 66 0f 2b).
pub(crate) const MOVNTPS: u16 = 0x12b;
/// movntdq m128, xmm (66 0f e7): Windows zeroes pages with it, over 100M times before Setup's
/// first page, so in the interpreter it was most of the boot's fallbacks.
pub(crate) const MOVNTDQ: u16 = 0x1e7;
/// movntdqa xmm, m128 (66 0f 38 2a, SSE4.1), the non-temporal load Windows copies pages with.
pub(crate) const MOVNTDQA: u16 = 0x22a;

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn vector_move(insn: &Insn) -> Option<VectorMove> {
    const OPCODE_MAP_0F: u16 = 1 << 8;
    // movntdqa: a movdqa load; its register form is #UD, left to the interpreter
    if insn.op == MOVNTDQA {
        let memory = insn.md != MODRM_MOD_REGISTER;
        return (insn.p66 && insn.rep == 0 && memory).then_some(VectorMove {
            load: true,
            aligned: true,
        });
    }
    let opcode = insn
        .op
        .checked_sub(OPCODE_MAP_0F)
        .filter(|&byte| byte <= 0xff)?;
    // Same precedence as `Cpu::sse`: an f3/f2 prefix wins over 66.
    let packed = insn.rep == 0;
    let (load, aligned) = match opcode {
        // movups/movupd (no prefix or 66)
        0x10 | 0x11 if packed => (opcode == 0x10, false),
        // movaps/movapd
        0x28 | 0x29 if packed => (opcode == 0x28, true),
        // movntps/movntpd: a movaps store whose non-temporal hint means nothing here; the
        // register form is #UD, left to the interpreter
        0x2b if packed && insn.md != MODRM_MOD_REGISTER => (false, true),
        // movntdq: a movdqa store, the same way; without 66 it is MMX movntq
        0xe7 if packed && insn.p66 && insn.md != MODRM_MOD_REGISTER => (false, true),
        // movdqa (66) and movdqu (f3); without a prefix 0f 6f/7f is MMX movq
        0x6f | 0x7f if insn.rep == 1 || (packed && insn.p66) => (opcode == 0x6f, insn.rep == 0),
        _ => return None,
    };
    Some(VectorMove { load, aligned })
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum VectorOp {
    And,
    /// `dst = !dst & src`.
    AndNot,
    Or,
    Xor,
    /// Lanes become all ones where equal, zero elsewhere.
    CompareEqual,
    /// Signed `first > second`, lanes all ones where it holds (pcmpgtb/w/d/q).
    CompareGreater,
    MinUnsigned,
    MaxUnsigned,
    MinSigned,
    MaxSigned,
    Add,
    Subtract,
    AddSaturateSigned,
    AddSaturateUnsigned,
    SubtractSaturateSigned,
    SubtractSaturateUnsigned,
    /// pavgb/pavgw: `(first + second + 1) >> 1`, unsigned, without overflow.
    Average,
    /// pmullw/pmulld: the low half of each product.
    MultiplyLow,
    /// pmulhw/pmulhuw: the high 16 bits of each 32-bit word product.
    MultiplyHighSigned,
    MultiplyHighUnsigned,
    /// pmuludq/pmuldq: the low dword of each quadword of both sources, multiplied into the full
    /// quadword (lane width 3).
    MultiplyEvenUnsigned,
    MultiplyEvenSigned,
    /// pmaddwd: signed word products, adjacent pairs added into dwords (lane width 2; the sum of
    /// two `-0x8000 * -0x8000` wraps to `0x8000_0000`, as on x86).
    MultiplyAddWords,
    /// packsswb (lane width 1: words to bytes) and packssdw (2: dwords to words): each element of
    /// the first source, then each of the second, narrowed with signed saturation.
    PackSigned,
    /// packuswb (1) and packusdw (2): the same with unsigned saturation of the signed elements.
    PackUnsigned,
    /// pmovmskb: the sign bit of each byte of an xmm register into the low 16 bits of a general
    /// register. Register source only; it is the one form whose destination is not an xmm register.
    MoveMask,
    /// vpshufb (lane width 0): byte `i` of each 128-bit lane of the result is the first source's
    /// byte `second[i] & 15` of the same lane, or zero where `second[i]` has bit 7 set. Only the
    /// VEX form is classified as this (`vector::vex_lane_form`); legacy pshufb goes through
    /// `helper_whole_vector`. OpenSSL's AVX2 ChaCha20 rotates by 8 and 16 with it.
    ShuffleBytes,
}

/// A legacy-encoded `66 0f xx` integer vector instruction that works lane by lane on a full xmm
/// register (or `MoveMask`). The `Cpu::sse` semantics are the definition; the same instruction
/// without the 66 prefix is MMX and with f3/f2 is a different instruction, so neither matches.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VectorAlu {
    pub op: VectorOp,
    /// Lane width as log2 of the byte count: 0 = bytes, 1 = words, 2 = dwords, 3 = qwords.
    pub lane_log2: u32,
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn vector_alu(insn: &Insn) -> Option<VectorAlu> {
    const OPCODE_MAP_0F: u16 = 1 << 8;
    if insn.rep != 0 || !insn.p66 {
        return None;
    }
    let opcode = insn
        .op
        .checked_sub(OPCODE_MAP_0F)
        .filter(|&byte| byte <= 0xff)?;
    let (op, lane_log2) = match opcode {
        0xdb => (VectorOp::And, 0),
        0xdf => (VectorOp::AndNot, 0),
        0xeb => (VectorOp::Or, 0),
        0xef => (VectorOp::Xor, 0),
        // pcmpeqb, pcmpeqw, pcmpeqd
        0x74..=0x76 => (VectorOp::CompareEqual, (opcode - 0x74) as u32),
        0xda => (VectorOp::MinUnsigned, 0),
        0xde => (VectorOp::MaxUnsigned, 0),
        // paddb, paddw, paddd; paddq
        0xfc..=0xfe => (VectorOp::Add, (opcode - 0xfc) as u32),
        0xd4 => (VectorOp::Add, 3),
        // psubb, psubw, psubd; psubq
        0xf8..=0xfa => (VectorOp::Subtract, (opcode - 0xf8) as u32),
        0xfb => (VectorOp::Subtract, 3),
        0xd7 => (VectorOp::MoveMask, 0),
        _ => return None,
    };
    Some(VectorAlu { op, lane_log2 })
}

/// An MMX instruction (no prefix, `0f xx`) the JIT compiles: what `Cpu::mmx` does with an mm
/// register in the low 8 bytes of `Cpu::st[n & 7]`. Each one, like the interpreter, writes all
/// ones to the sign and exponent of an mm register it writes and puts the x87 unit in MMX state
/// (TOP = 0, every tag valid) after its memory access, so a fault leaves the machine as it was.
/// Their gate is `VectorGate::Mmx`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum MmxForm {
    /// movq mm, mm/m64 (`0f 6f`)
    Load,
    /// movq mm/m64, mm (`0f 7f`)
    Store,
    /// movd mm, r/m32 and with REX.W movq mm, r/m64 (`0f 6e`), zero-extended
    FromGeneral,
    /// movd r/m32, mm and with REX.W movq r/m64, mm (`0f 7e`)
    ToGeneral,
    /// mm = mm op mm/m64 lane by lane, the xmm instruction on the low quadword (`VectorAlu`)
    Alu(VectorAlu),
    /// punpcklbw/wd/dq (`0f 60`-`62`): the low halves of mm and of mm/m32 interleaved, mm's
    /// lane first; the memory form reads only 4 bytes. The lane width is log2 of its bytes.
    UnpackLow(u32),
    /// pshufw mm, mm/m64, imm8: word `k` of the result is word `imm8 >> 2k & 3` of the source.
    ShuffleWords,
}

impl MmxForm {
    /// Bytes of the memory operand.
    pub(crate) fn memory_bytes(self, insn: &Insn) -> u8 {
        match self {
            MmxForm::UnpackLow(_) => 4,
            MmxForm::FromGeneral | MmxForm::ToGeneral if insn.opsize != 8 => 4,
            _ => 8,
        }
    }

    /// Whether the memory form writes memory (and so ends in the self-modifying-code check).
    pub(crate) fn stores(self) -> bool {
        matches!(self, MmxForm::Store | MmxForm::ToGeneral)
    }
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn mmx_form(insn: &Insn) -> Option<MmxForm> {
    const OPCODE_MAP_0F: u16 = 1 << 8;
    if insn.rep != 0 || insn.p66 || insn.vex || insn.evex {
        return None;
    }
    let opcode = insn
        .op
        .checked_sub(OPCODE_MAP_0F)
        .filter(|&byte| byte <= 0xff)?;
    let alu = |op, lane_log2| Some(MmxForm::Alu(VectorAlu { op, lane_log2 }));
    match opcode {
        0x6f => Some(MmxForm::Load),
        0x7f => Some(MmxForm::Store),
        0x6e => Some(MmxForm::FromGeneral),
        0x7e => Some(MmxForm::ToGeneral),
        0x70 => Some(MmxForm::ShuffleWords),
        0x60..=0x62 => Some(MmxForm::UnpackLow((opcode - 0x60) as u32)),
        0xdb => alu(VectorOp::And, 0),
        0xdf => alu(VectorOp::AndNot, 0),
        0xeb => alu(VectorOp::Or, 0),
        0xef => alu(VectorOp::Xor, 0),
        // pcmpeqb/w/d, pcmpgtb/w/d
        0x74..=0x76 => alu(VectorOp::CompareEqual, (opcode - 0x74) as u32),
        0x64..=0x66 => alu(VectorOp::CompareGreater, (opcode - 0x64) as u32),
        0xda => alu(VectorOp::MinUnsigned, 0),
        0xde => alu(VectorOp::MaxUnsigned, 0),
        0xea => alu(VectorOp::MinSigned, 1),
        0xee => alu(VectorOp::MaxSigned, 1),
        // paddb/w/d, paddq; psubb/w/d, psubq
        0xfc..=0xfe => alu(VectorOp::Add, (opcode - 0xfc) as u32),
        0xd4 => alu(VectorOp::Add, 3),
        0xf8..=0xfa => alu(VectorOp::Subtract, (opcode - 0xf8) as u32),
        0xfb => alu(VectorOp::Subtract, 3),
        // paddsb/w, paddusb/w, psubsb/w, psubusb/w
        0xec | 0xed => alu(VectorOp::AddSaturateSigned, (opcode - 0xec) as u32),
        0xdc | 0xdd => alu(VectorOp::AddSaturateUnsigned, (opcode - 0xdc) as u32),
        0xe8 | 0xe9 => alu(VectorOp::SubtractSaturateSigned, (opcode - 0xe8) as u32),
        0xd8 | 0xd9 => alu(VectorOp::SubtractSaturateUnsigned, (opcode - 0xd8) as u32),
        // pavgb, pavgw
        0xe0 => alu(VectorOp::Average, 0),
        0xe3 => alu(VectorOp::Average, 1),
        0xd5 => alu(VectorOp::MultiplyLow, 1),
        0xe5 => alu(VectorOp::MultiplyHighSigned, 1),
        0xe4 => alu(VectorOp::MultiplyHighUnsigned, 1),
        _ => None,
    }
}

/// A legacy `66 0f 73` shift of a whole xmm register by an immediate count: psrlq (/2) and psllq
/// (/6) shift each quadword by bits, psrldq (/3) and pslldq (/7) the whole register by bytes. A
/// count past the width (63 bits, 15 bytes) clears the register (`cpu::sse::shift_immediate`).
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum VectorShift {
    RightQuadwords,
    LeftQuadwords,
    RightBytes,
    LeftBytes,
}

// The x86-64 host runs the guest's own instruction, which clears the register by itself.
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
impl VectorShift {
    /// Whether `count` (the whole immediate byte) leaves nothing of the register.
    pub fn clears(self, count: u8) -> bool {
        const QUADWORD_BITS: u8 = 64;
        const XMM_BYTES: u8 = 16;
        match self {
            VectorShift::RightQuadwords | VectorShift::LeftQuadwords => count >= QUADWORD_BITS,
            VectorShift::RightBytes | VectorShift::LeftBytes => count >= XMM_BYTES,
        }
    }
}

/// `Insn::op` of `0f 73` (the quadword and byte shifts by an immediate) and of `0f d6` (movq
/// xmm/m64, xmm).
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) const PSHIFT_QUADWORD_IMMEDIATE: u16 = 0x173;
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) const MOVQ_STORE: u16 = 0x1d6;
/// Bits of a byte mask (pmovmskb, a byte compare into an opmask) that one 128-bit lane gives.
#[cfg(target_arch = "x86_64")]
pub(crate) const LANE_BYTE_MASK_BITS: u32 = 16;

/// `Some((shift, count))` for `66 0f 73 /2, /3, /6, /7 ib` on an xmm register: the forms
/// `VectorShift` lists, with exactly the encoding `Cpu::sse` accepts (no other prefix, register
/// operand only). VEX forms carry a flag in `Insn::op`, so they never match.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn vector_shift(insn: &Insn) -> Option<(VectorShift, u8)> {
    if insn.op != PSHIFT_QUADWORD_IMMEDIATE || insn.rep != 0 || !insn.p66 || insn.md != 3 {
        return None;
    }
    let shift = match insn.reg & 7 {
        2 => VectorShift::RightQuadwords,
        3 => VectorShift::RightBytes,
        6 => VectorShift::LeftQuadwords,
        7 => VectorShift::LeftBytes,
        _ => return None,
    };
    Some((shift, insn.imm as u8))
}

/// `66 0f d6`, movq xmm/m64, xmm: the low quadword of xmm `reg` to memory or to xmm `rm`, whose
/// high quadword it clears.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn is_movq_store(insn: &Insn) -> bool {
    insn.op == MOVQ_STORE && insn.rep == 0 && insn.p66
}

/// A legacy-encoded instruction that computes a whole xmm register from the destination, a
/// register or 16-byte aligned memory source and, for `Sha256Rounds2`, the implicit xmm0: the SHA
/// extensions plus pshufd, palignr and pshufb, which the SHA-256 loops of firmware and kernels
/// interleave with them. The generators load the source and call `helper_whole_vector` (or emit
/// a host instruction where one computes exactly the same thing), so these never pay for the
/// interpreter's decode and dispatch. `Cpu::sse_ext` and `Cpu::sse` are the definition.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub(crate) enum WholeVectorOp {
    /// sha1rnds4; the immediate's low two bits pick the round function.
    Sha1Rounds4,
    Sha1NextE,
    Sha1Message1,
    Sha1Message2,
    /// sha256rnds2: also reads xmm0.
    Sha256Rounds2,
    Sha256Message1,
    Sha256Message2,
    /// pshufd (66 prefix): each result dword picked by two bits of the immediate.
    ShuffleDwords,
    /// palignr (66 prefix): `dst:src` shifted right by the immediate in bytes.
    AlignRight,
    /// pshufb (66 prefix): each result byte is the destination byte the source byte selects, or
    /// zero where the source byte has its top bit set.
    ShuffleBytes,
    /// The SSE2 integer instructions on xmm (66 0f 60..6d, 74..76, d1..fe: unpacks, packs,
    /// compares, shifts by a register count, arithmetic and logic), the opcode byte in the
    /// immediate's place: `cpu::integer_op`.
    SseInteger,
    /// pshuflw (F2) and pshufhw (F3): four words of one half picked by the immediate.
    ShuffleLowWords,
    ShuffleHighWords,
    /// pblendw (66 0f3a 0e): each word from the source where the immediate's bit is set.
    BlendWords,
    /// movhlps and movlhps (register forms only: with memory they are movlps and movhps, 8-byte
    /// accesses): one quadword of the source into the other half of the destination.
    MoveHighToLow,
    MoveLowToHigh,
}

impl WholeVectorOp {
    /// Indexed by the discriminant, which is how `helper_whole_vector` gets the operation back.
    const ALL: [WholeVectorOp; 16] = [
        WholeVectorOp::Sha1Rounds4,
        WholeVectorOp::Sha1NextE,
        WholeVectorOp::Sha1Message1,
        WholeVectorOp::Sha1Message2,
        WholeVectorOp::Sha256Rounds2,
        WholeVectorOp::Sha256Message1,
        WholeVectorOp::Sha256Message2,
        WholeVectorOp::ShuffleDwords,
        WholeVectorOp::AlignRight,
        WholeVectorOp::ShuffleBytes,
        WholeVectorOp::SseInteger,
        WholeVectorOp::ShuffleLowWords,
        WholeVectorOp::ShuffleHighWords,
        WholeVectorOp::BlendWords,
        WholeVectorOp::MoveHighToLow,
        WholeVectorOp::MoveLowToHigh,
    ];
}

/// An instruction `whole_vector` accepts: the operation and its immediate (0 where it has none).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WholeVector {
    pub op: WholeVectorOp,
    pub imm: u8,
}

/// Bit positions of `helper_whole_vector`'s `packed` argument: the operation in bits 7:0, the
/// immediate in 15:8, the destination xmm register in 19:16.
const PACKED_OPERATION_MASK: u64 = 0xff;
const PACKED_IMM_SHIFT: u32 = 8;
const PACKED_DESTINATION_SHIFT: u32 = 16;
const XMM_INDEX_MASK: u64 = 0xf;

impl WholeVector {
    /// `helper_whole_vector`'s `packed` argument for this instruction writing xmm `destination`.
    pub fn packed(self, destination: u8) -> u64 {
        self.op as u64
            | (self.imm as u64) << PACKED_IMM_SHIFT
            | (destination as u64 & XMM_INDEX_MASK) << PACKED_DESTINATION_SHIFT
    }

    /// The new destination, as the interpreter computes it.
    pub fn apply(self, destination: u128, source: u128, xmm0: u128) -> u128 {
        use crate::cpu::{
            integer_op, palignr, pblendw, pshufb, sha1_four_rounds, sha1_message_1, sha1_message_2,
            sha1_next_e, sha256_message_1, sha256_message_2, sha256_two_rounds, shuffle_dwords,
            shuffle_high_words, shuffle_low_words,
        };
        const LOW_QUADWORD: u128 = u64::MAX as u128;
        match self.op {
            WholeVectorOp::Sha1Rounds4 => sha1_four_rounds(destination, source, self.imm),
            WholeVectorOp::Sha1NextE => sha1_next_e(destination, source),
            WholeVectorOp::Sha1Message1 => sha1_message_1(destination, source),
            WholeVectorOp::Sha1Message2 => sha1_message_2(destination, source),
            WholeVectorOp::Sha256Rounds2 => sha256_two_rounds(destination, source, xmm0),
            WholeVectorOp::Sha256Message1 => sha256_message_1(destination, source),
            WholeVectorOp::Sha256Message2 => sha256_message_2(destination, source),
            WholeVectorOp::ShuffleDwords => shuffle_dwords(source, self.imm),
            WholeVectorOp::AlignRight => palignr(destination, source, self.imm),
            WholeVectorOp::ShuffleBytes => pshufb(destination, source),
            WholeVectorOp::SseInteger => integer_op(self.imm, destination, source),
            WholeVectorOp::ShuffleLowWords => shuffle_low_words(source, self.imm),
            WholeVectorOp::ShuffleHighWords => shuffle_high_words(source, self.imm),
            WholeVectorOp::BlendWords => pblendw(destination, source, self.imm),
            WholeVectorOp::MoveHighToLow => destination & !LOW_QUADWORD | source >> u64::BITS,
            WholeVectorOp::MoveLowToHigh => destination & LOW_QUADWORD | source << u64::BITS,
        }
    }
}

/// `Some` for the instructions `WholeVectorOp` lists, legacy-encoded with exactly the prefix the
/// interpreter decodes them with: none for the SHA extensions (with 66 they are #UD), 66 for
/// pshufd, palignr and pshufb (unprefixed they are the MMX pshufw, palignr and pshufb, with f3/f2
/// pshufhw, pshuflw or #UD). VEX and EVEX forms carry a flag in `Insn::op`, so they never match.
pub(crate) fn whole_vector(insn: &Insn) -> Option<WholeVector> {
    const OPCODE_MAP_0F: u16 = 1 << 8;
    const OPCODE_MAP_0F38: u16 = 2 << 8;
    const OPCODE_MAP_0F3A: u16 = 3 << 8;
    const OPCODE_MASK: u16 = 0xff;
    const SHA1_ROUND_FUNCTION_MASK: i64 = 3;
    const PREFIX_F3: u8 = 1;
    const PREFIX_F2: u8 = 2;
    let imm = insn.imm as u8;
    // The map is the high byte; a VEX or EVEX flag there makes it match none of these.
    let (map, opcode) = (insn.op & !OPCODE_MASK, (insn.op & OPCODE_MASK) as u8);
    let register = insn.md == 3;
    // pshuflw and pshufhw are spelled with F2 and F3 (and no 66, which the interpreter would let
    // F2/F3 override); everything else here with none.
    match (map, opcode, insn.rep, insn.p66) {
        (OPCODE_MAP_0F, 0x70, PREFIX_F2, false) => {
            return Some(WholeVector {
                op: WholeVectorOp::ShuffleLowWords,
                imm,
            });
        }
        (OPCODE_MAP_0F, 0x70, PREFIX_F3, false) => {
            return Some(WholeVector {
                op: WholeVectorOp::ShuffleHighWords,
                imm,
            });
        }
        (_, _, 0, _) => {}
        _ => return None,
    }
    let (op, imm) = match (map, opcode, insn.p66) {
        (
            OPCODE_MAP_0F,
            0x60..=0x6d
            | 0x74..=0x76
            | 0xd1..=0xd5
            | 0xd8..=0xdf
            | 0xe0..=0xe5
            | 0xe8..=0xef
            | 0xf1..=0xf6
            | 0xf8..=0xfe,
            true,
        ) => (WholeVectorOp::SseInteger, opcode),
        (OPCODE_MAP_0F3A, 0x0e, true) => (WholeVectorOp::BlendWords, imm),
        (OPCODE_MAP_0F, 0x12, false) if register => (WholeVectorOp::MoveHighToLow, 0),
        (OPCODE_MAP_0F, 0x16, false) if register => (WholeVectorOp::MoveLowToHigh, 0),
        (OPCODE_MAP_0F3A, 0xcc, false) => (
            WholeVectorOp::Sha1Rounds4,
            (insn.imm & SHA1_ROUND_FUNCTION_MASK) as u8,
        ),
        (OPCODE_MAP_0F38, 0xc8, false) => (WholeVectorOp::Sha1NextE, 0),
        (OPCODE_MAP_0F38, 0xc9, false) => (WholeVectorOp::Sha1Message1, 0),
        (OPCODE_MAP_0F38, 0xca, false) => (WholeVectorOp::Sha1Message2, 0),
        (OPCODE_MAP_0F38, 0xcb, false) => (WholeVectorOp::Sha256Rounds2, 0),
        (OPCODE_MAP_0F38, 0xcc, false) => (WholeVectorOp::Sha256Message1, 0),
        (OPCODE_MAP_0F38, 0xcd, false) => (WholeVectorOp::Sha256Message2, 0),
        (OPCODE_MAP_0F, 0x70, true) => (WholeVectorOp::ShuffleDwords, imm),
        (OPCODE_MAP_0F3A, 0x0f, true) => (WholeVectorOp::AlignRight, imm),
        (OPCODE_MAP_0F38, 0x00, true) => (WholeVectorOp::ShuffleBytes, 0),
        _ => return None,
    };
    Some(WholeVector { op, imm })
}

/// A legacy SSE move of 4 or 8 bytes between part of an xmm register and memory or another xmm
/// register: movss/movsd (F3/F2 0f 10, 11), movlps/movlpd and movhps/movhpd (0f 12, 13, 16, 17
/// with memory), and movq xmm, xmm/m64 (F3 0f 7e). None of them needs an aligned operand.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PartialMove {
    /// 4 or 8.
    pub bytes: u8,
    /// Where in the xmm register (ModRM.reg) the moved bytes are: 0 or 8.
    pub offset: u8,
    /// The xmm register is the source: memory, or the register ModRM.rm names, is written.
    pub from_register: bool,
    /// Bits `offset + 8 * bytes` to 127 of the destination register become zero (movss and movsd
    /// from memory, movq); otherwise they stay.
    pub zero_rest: bool,
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn partial_move(insn: &Insn) -> Option<PartialMove> {
    const MAP_0F: u16 = 1 << 8;
    const PREFIX_F3: u8 = 1;
    const PREFIX_F2: u8 = 2;
    if insn.op >> 8 != MAP_0F >> 8 || insn.lock {
        return None;
    }
    let memory = insn.md != 3;
    let opcode = insn.op as u8;
    let (bytes, offset, from_register, zero_rest) = match (opcode, insn.rep, insn.p66, memory) {
        (0x10, PREFIX_F3, false, _) => (4, 0, false, memory),
        (0x10, PREFIX_F2, false, _) => (8, 0, false, memory),
        (0x11, PREFIX_F3, false, _) => (4, 0, true, false),
        (0x11, PREFIX_F2, false, _) => (8, 0, true, false),
        (0x12, 0, _, true) => (8, 0, false, false),
        (0x13, 0, _, true) => (8, 0, true, false),
        (0x16, 0, _, true) => (8, 8, false, false),
        (0x17, 0, _, true) => (8, 8, true, false),
        (0x7e, PREFIX_F3, false, _) => (8, 0, false, true),
        _ => return None,
    };
    Some(PartialMove {
        bytes,
        offset,
        from_register,
        zero_rest,
    })
}

/// Runs a `WholeVector` instruction for generated code that has already passed the SSE gate and
/// loaded the source (`source_low`, `source_high`) from its register or from guest memory, so
/// nothing here can fault. `packed` is `WholeVector::packed`. Returns 0, so the WebAssembly blocks
/// can call it through the store helpers' function type (`wasm_encode::STORE_TYPE`).
pub(crate) extern "C" fn helper_whole_vector(
    cpu: &mut Cpu,
    packed: u64,
    source_low: u64,
    source_high: u64,
) -> u64 {
    // The generators only pack valid operations; an unknown one leaves the register alone rather
    // than panicking.
    let Some(&op) = WholeVectorOp::ALL.get((packed & PACKED_OPERATION_MASK) as usize) else {
        return STATUS_OK;
    };
    let instruction = WholeVector {
        op,
        imm: (packed >> PACKED_IMM_SHIFT) as u8,
    };
    let destination = ((packed >> PACKED_DESTINATION_SHIFT) & XMM_INDEX_MASK) as usize;
    let source = (source_high as u128) << 64 | source_low as u128;
    cpu.xmm[destination] = instruction.apply(cpu.xmm[destination], source, cpu.xmm[0]);
    STATUS_OK
}

/// What an inline AVX or AVX-512 instruction does. Whole-vector data movement and integer logic
/// and arithmetic (the shapes of glibc's AVX2 and EVEX string and copy loops, with merge or zero
/// masking except for stores to memory), byte compares into an opmask register or a vector,
/// vpmovmskb, broadcasts from a general register, and `kmov` between an opmask register and a
/// general register are lowered; memory broadcast, rounding and the rest stay in the interpreter,
/// which also raises every #UD, so a form that could be one is not accepted here.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum EvexKind {
    /// vmovdqu8/16/32/64, vmovdqa32/64, vmovups/vmovupd, vmovaps/vmovapd (and the VEX vmovdqu,
    /// vmovdqa, vmovups/pd, vmovaps/pd) between a register and a register or memory. The aligned
    /// forms need an operand aligned to the vector length.
    Move { load: bool, aligned: bool },
    /// `reg = vvvv op rm`, lane by lane (`VectorOp` as for the legacy forms, without `MoveMask`;
    /// `CompareEqual` only from VEX, where vpcmpeq writes a vector instead of an opmask).
    Alu { op: VectorOp, lane_log2: u32 },
    /// `k[reg] = (vvvv == rm)` per byte, ANDed with the write mask when there is one.
    CompareEqualBytes,
    /// `k[reg] = ((vvvv & rm) != 0)` per byte (vptestmb), ANDed with the write mask.
    TestBytes,
    /// `k[reg] = ((vvvv & rm) == 0)` per byte (vptestnmb), ANDed with the write mask.
    TestNotBytes,
    /// vpcmpub/vpcmpb `k[reg] = predicate(vvvv, rm)` per byte, ANDed with the write mask. The
    /// predicate is the low three bits of the immediate (`PREDICATE_*` order of the SDM table).
    CompareBytes { signed: bool, predicate: u8 },
    /// VEX `kmovb/w/d/q r, k`: the low `bits` of opmask register `rm` into general register
    /// `reg`, zero-extended to 32 bits (64 for kmovq).
    MaskToGeneral { bits: u32 },
    /// VEX `kmovb/w/d/q k, r`: the low `bits` of general register `rm` into opmask `reg`.
    GeneralToMask { bits: u32 },
    /// EVEX vpbroadcastb/w/d/q from general register `rm`: the low element (`element_log2`) of
    /// it in every element of `reg`, under the write mask.
    BroadcastGeneral,
    /// VEX vpmovmskb r32, xmm/ymm: the sign bit of every byte of vector register `rm` into
    /// general register `reg`, zero-extended.
    MoveMaskBytes,
    /// Bytes rearranged (`vector::Shuffle`): unpacks, pshufd and the word shuffles, palignr,
    /// shufps/shufpd, the immediate blends, movddup/movsldup/movshdup, byte shifts, broadcasts
    /// from a vector or memory, vpermq, vperm2i128 and vinserti128.
    Shuffle(super::vector::Shuffle),
    /// Every element of the second operand (`rm`) shifted by `count`, 1 to the element width
    /// minus one (`vector::shift_form` turns the other counts into a copy or a zero), into
    /// `EvexForm::destination`.
    Shift {
        shift: super::vector::ElementShift,
        element_log2: u32,
        count: u8,
    },
    /// pabsb/w/d: the absolute value of every element of the second operand (`-0x80` stays).
    Absolute { lane_log2: u32 },
}

/// EVEX.X extends ModRM.rm to five bits for vector registers; an instruction whose r/m names a
/// general register (vpbroadcastb r32, kmov k, r) ignores it, as `Cpu::read_gpr(rm & 0xf)` does.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) const GENERAL_REGISTER_MASK: u8 = 0xf;

/// Which state the OS must have enabled for an inline vector instruction: `Avx` is
/// `Cpu::vex_gate` (CR4.OSXSAVE, XCR0 SSE and AVX, no CR0.TS), `Avx512` is `Cpu::evex_gate`
/// (also the XCR0 AVX-512 state), which the opmask instructions use even though they are VEX
/// encoded. Neither checks CR0.EM or CR4.OSFXSR, unlike legacy SSE.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum VectorGate {
    /// CR0.EM and CR0.TS, not CR4.OSFXSR. Its own gate because the generators check once a block
    /// and trust that a failed check ended it: a check that wanted OSFXSR here would send the
    /// instruction to the interpreter, which runs it, and the SSE instructions after it would go
    /// unchecked. The SSE gate implies it.
    Mmx,
    /// Legacy SSE (`Gen::sse_entry`): CR0.EM, CR0.TS and CR4.OSFXSR. A form with this gate is
    /// legacy encoded: `EvexForm::first` is ModRM.reg, the destination's upper lanes are kept,
    /// and a memory operand must be 16-byte aligned.
    Sse,
    Avx,
    Avx512,
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EvexForm {
    pub kind: EvexKind,
    /// Vector length in bytes: 16, 32 or 64.
    pub bytes: u32,
    /// Bytes a memory operand has: `bytes`, except for the forms whose memory operand is only
    /// the low part of what they read (the broadcasts: 1 to 16; vinserti128: 16). A backend
    /// reads exactly these bytes, zero-extended to a lane, and reads them once.
    pub memory_bytes: u32,
    /// log2 of the element size the write mask applies to (0 = bytes .. 3 = quadwords).
    pub element_log2: u32,
    pub gate: VectorGate,
    /// One of the shift groups 0F 71-73, whose ModRM.reg is the group: the destination is vvvv
    /// (ModRM.rm for legacy SSE) and the source ModRM.rm. Whatever kind the count made it.
    pub shift_group: bool,
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
impl EvexForm {
    /// Legacy SSE encoding (see `VectorGate::Sse`).
    pub fn legacy(&self) -> bool {
        self.gate == VectorGate::Sse
    }

    /// The register of the first source operand of a two-source form: vvvv, or ModRM.reg (the
    /// destination too) for legacy SSE.
    pub fn first(&self, insn: &Insn) -> u8 {
        if self.legacy() { insn.reg } else { insn.vex_v }
    }

    /// The vector register written: ModRM.reg, except for the shift groups (`shift_group`).
    pub fn destination(&self, insn: &Insn) -> u8 {
        match (self.shift_group, self.legacy()) {
            (true, true) => insn.rm,
            (true, false) => insn.vex_v,
            _ => insn.reg,
        }
    }

    /// Whether a memory operand must be aligned to `memory_bytes` (legacy SSE, except movddup's
    /// 8-byte one, which the classifier keeps to registers).
    pub fn aligned_memory(&self) -> bool {
        self.legacy()
    }

    /// Whether the write leaves the destination's lanes past `bytes` alone (legacy SSE) rather
    /// than zeroing them (VEX and EVEX).
    pub fn keeps_upper_lanes(&self) -> bool {
        self.legacy()
    }
}

/// The width in bits of a `kmov` between an opmask and a general register (0f 92/93), which the
/// prefix and W select: none = w, 66 = b, F2 = d (W0) or q (W1); F3 is #UD.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
fn kmov_general_bits(insn: &Insn) -> Option<u32> {
    let wide = insn.opsize == 8;
    match (insn.rep, insn.p66, wide) {
        (0, false, false) => Some(16),
        (0, true, false) => Some(8),
        (2, _, false) => Some(32),
        (2, _, true) => Some(64),
        _ => None,
    }
}

/// `Some` for the VEX-encoded instructions `EvexKind` lists: no write mask, 128 or 256 bits, the
/// same `#UD` rules as `Cpu::exec_vex_vector` (vvvv must be 0 where it names no operand).
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
fn vex_form(insn: &Insn) -> Option<EvexForm> {
    use crate::cpu::decode::VEX_OP_FLAG;
    const MAP_0F: u16 = 1;
    let bytes = if insn.vex_l { 32 } else { 16 };
    let op = insn.op & !VEX_OP_FLAG;
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    if map != MAP_0F {
        return super::vector::vex_lane_form(insn);
    }
    // The implied prefix, as `Cpu::exec_vex_vector` reads it: F3 and F2 win over 66.
    let (no_prefix, p66, f3) = (
        insn.rep == 0 && !insn.p66,
        insn.rep == 0 && insn.p66,
        insn.rep == 1,
    );
    let no_vvvv = insn.vex_v == 0;
    let alu = |op, lane_log2| EvexKind::Alu { op, lane_log2 };
    let kind = match opcode {
        // vmovdqa (66, aligned) and vmovdqu (F3)
        0x6f | 0x7f if no_vvvv && (p66 || f3) => EvexKind::Move {
            load: opcode == 0x6f,
            aligned: p66,
        },
        // vmovups/vmovupd and vmovaps/vmovapd; with F3/F2 0x10/0x11 are vmovss/vmovsd
        0x10 | 0x11 | 0x28 | 0x29 if no_vvvv && (no_prefix || p66) => EvexKind::Move {
            load: matches!(opcode, 0x10 | 0x28),
            aligned: opcode >= 0x28,
        },
        0xd7 if no_vvvv && p66 && insn.md == 3 => EvexKind::MoveMaskBytes,
        _ if !p66 => return super::vector::vex_lane_form(insn),
        0xdb => alu(VectorOp::And, 0),
        0xdf => alu(VectorOp::AndNot, 0),
        0xeb => alu(VectorOp::Or, 0),
        0xef => alu(VectorOp::Xor, 0),
        0xda => alu(VectorOp::MinUnsigned, 0),
        0xde => alu(VectorOp::MaxUnsigned, 0),
        // vpcmpeqb/w/d (vpcmpeqq is 0f38 29)
        0x74..=0x76 => alu(VectorOp::CompareEqual, (opcode - 0x74) as u32),
        0xfc..=0xfe => alu(VectorOp::Add, (opcode - 0xfc) as u32),
        0xd4 => alu(VectorOp::Add, 3),
        0xf8..=0xfa => alu(VectorOp::Subtract, (opcode - 0xf8) as u32),
        0xfb => alu(VectorOp::Subtract, 3),
        _ => return super::vector::vex_lane_form(insn),
    };
    Some(EvexForm {
        kind,
        bytes,
        memory_bytes: bytes,
        element_log2: 0,
        gate: VectorGate::Avx,
        shift_group: false,
    })
}

/// `Some` for the instructions `EvexKind` lists, with the encodings the interpreter accepts as
/// valid (see `Cpu::exec_evex` and `Cpu::exec_vex_vector`): no broadcast or rounding (EVEX.b), no
/// reserved length, and no EVEX.z without a write mask.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn evex_form(insn: &Insn) -> Option<EvexForm> {
    use crate::cpu::decode::{EVEX_OP_FLAG, VEX_OP_FLAG};
    const MAP_0F: u16 = 1;
    const MAP_0F38: u16 = 2;
    const MAP_0F3A: u16 = 3;
    const OPCODE_KMOV_FROM_GENERAL: u16 = 0x92;
    const OPCODE_KMOV_TO_GENERAL: u16 = 0x93;
    const VECTOR_LENGTH_RESERVED: u8 = 3;
    const OPMASK_REGISTERS: u8 = 8;
    const PREDICATE_MASK: i64 = 7;
    let kmov = |to_general: bool| {
        // 0f 92/93: kmov k, r / r, k. Register operand only, L0, no vvvv (`Cpu::exec_kmov`). The
        // opmask instructions are behind the AVX-512 gate.
        if insn.md != 3 || insn.vex_l || insn.vex_v != 0 {
            return None;
        }
        let bits = kmov_general_bits(insn)?;
        Some(EvexForm {
            kind: if to_general {
                EvexKind::MaskToGeneral { bits }
            } else {
                EvexKind::GeneralToMask { bits }
            },
            bytes: 0,
            memory_bytes: 0,
            element_log2: 0,
            gate: VectorGate::Avx512,
            shift_group: false,
        })
    };
    if insn.vex && insn.op == VEX_OP_FLAG | (MAP_0F << 8) | OPCODE_KMOV_TO_GENERAL {
        return kmov(true);
    }
    if insn.vex && insn.op == VEX_OP_FLAG | (MAP_0F << 8) | OPCODE_KMOV_FROM_GENERAL {
        return kmov(false);
    }
    if insn.vex && !insn.evex {
        return vex_form(insn);
    }
    if !insn.evex || insn.evex_b || insn.evex_ll == VECTOR_LENGTH_RESERVED {
        return None;
    }
    let bytes = 16u32 << insn.evex_ll;
    let op = insn.op & !EVEX_OP_FLAG;
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    let masked = insn.evex_mask != 0;
    // EVEX.z with no write mask: the interpreter ignores it; not worth a lowering.
    let zeroing_ok = masked || !insn.evex_zeroing;
    let wide = insn.opsize == 8;
    // The implied prefix, as `Cpu::exec_evex` reads it: F3 and F2 win over 66.
    let (no_prefix, p66, f3, f2) = (
        insn.rep == 0 && !insn.p66,
        insn.rep == 0 && insn.p66,
        insn.rep == 1,
        insn.rep == 2,
    );
    let alu = |op, lane_log2| Some((EvexKind::Alu { op, lane_log2 }, lane_log2));
    let logic_element = if wide { 3 } else { 2 };
    let (kind, element_log2) = match (map, opcode) {
        // A masked store to memory writes only the selected elements, which the inline path
        // could only do as a read-modify-write of the whole vector: left to the interpreter.
        (MAP_0F, 0x6f | 0x7f)
            if zeroing_ok
                && insn.vex_v == 0
                && (p66 || f3 || f2)
                && !(masked && opcode == 0x7f && insn.md != 3) =>
        {
            let element_log2 = match (f2, wide) {
                (true, false) => 0,
                (true, true) => 1,
                (false, false) => 2,
                (false, true) => 3,
            };
            (
                EvexKind::Move {
                    load: opcode == 0x6f,
                    aligned: p66,
                },
                element_log2,
            )
        }
        (MAP_0F, 0x10 | 0x11 | 0x28 | 0x29)
            if zeroing_ok
                && insn.vex_v == 0
                && (no_prefix || p66)
                && !(masked && matches!(opcode, 0x11 | 0x29) && insn.md != 3) =>
        {
            (
                EvexKind::Move {
                    load: matches!(opcode, 0x10 | 0x28),
                    aligned: opcode >= 0x28,
                },
                if p66 { 3 } else { 2 },
            )
        }
        (MAP_0F, 0xdb | 0xdf | 0xeb | 0xef | 0xda | 0xde | 0xfc..=0xfe | 0xd4 | 0xf8..=0xfb)
            if zeroing_ok && p66 =>
        {
            match opcode {
                0xdb => alu(VectorOp::And, 0).map(|(kind, _)| (kind, logic_element)),
                0xdf => alu(VectorOp::AndNot, 0).map(|(kind, _)| (kind, logic_element)),
                0xeb => alu(VectorOp::Or, 0).map(|(kind, _)| (kind, logic_element)),
                0xef => alu(VectorOp::Xor, 0).map(|(kind, _)| (kind, logic_element)),
                0xda => alu(VectorOp::MinUnsigned, 0),
                0xde => alu(VectorOp::MaxUnsigned, 0),
                // vpaddd and vpsubd are W0, vpaddq and vpsubq W1; the other W is #UD
                0xfe | 0xfa if wide => None,
                0xd4 | 0xfb if !wide => None,
                0xfc..=0xfe => alu(VectorOp::Add, (opcode - 0xfc) as u32),
                0xd4 => alu(VectorOp::Add, 3),
                0xf8..=0xfa => alu(VectorOp::Subtract, (opcode - 0xf8) as u32),
                _ => alu(VectorOp::Subtract, 3),
            }?
        }
        // The destination is an opmask register, so the register field must name one, and EVEX.z
        // is reserved.
        (MAP_0F, 0x74) if p66 && !insn.evex_zeroing && insn.reg < OPMASK_REGISTERS => {
            (EvexKind::CompareEqualBytes, 0)
        }
        (MAP_0F38, 0x26)
            if (p66 || f3) && !wide && !insn.evex_zeroing && insn.reg < OPMASK_REGISTERS =>
        {
            (
                if p66 {
                    EvexKind::TestBytes
                } else {
                    EvexKind::TestNotBytes
                },
                0,
            )
        }
        // vpcmpub (3e) and vpcmpb (3f) with byte elements (W0)
        (MAP_0F3A, 0x3e | 0x3f)
            if p66 && !wide && !insn.evex_zeroing && insn.reg < OPMASK_REGISTERS =>
        {
            (
                EvexKind::CompareBytes {
                    signed: opcode == 0x3f,
                    predicate: (insn.imm & PREDICATE_MASK) as u8,
                },
                0,
            )
        }
        // vpbroadcastb (7a), vpbroadcastw (7b) with W0, vpbroadcastd/q (7c) by W, from a general
        // register (`Cpu::broadcast_general`)
        (MAP_0F38, 0x7a..=0x7c) if p66 && zeroing_ok && insn.md == 3 && insn.vex_v == 0 => {
            let element_log2 = match (opcode, wide) {
                (0x7a, false) => 0,
                (0x7b, false) => 1,
                (0x7c, false) => 2,
                (0x7c, true) => 3,
                _ => return None,
            };
            (EvexKind::BroadcastGeneral, element_log2)
        }
        _ => return super::vector::evex_lane_form(insn, bytes),
    };
    Some(EvexForm {
        kind,
        bytes,
        memory_bytes: bytes,
        element_log2,
        gate: VectorGate::Avx512,
        shift_group: false,
    })
}

/// `OPMASK_EXPANSION[log2][bits]`: eight bytes of a vector register whose `8 >> log2` elements of
/// `1 << log2` bytes are all ones where the matching bit of `bits` is set, zero elsewhere.
/// The x86-64 generator turns the write mask of an element size into a vector mask half by half.
#[cfg(target_arch = "x86_64")]
pub(crate) static OPMASK_EXPANSION: [[u64; OPMASK_EXPANSION_ENTRIES]; 4] = {
    let mut table = [[0u64; OPMASK_EXPANSION_ENTRIES]; 4];
    let mut log2 = 0;
    while log2 < 4 {
        let element_bytes = 1usize << log2;
        let elements = 8 / element_bytes;
        let element_ones = if element_bytes == 8 {
            u64::MAX
        } else {
            (1u64 << (8 * element_bytes)) - 1
        };
        let mut bits = 0;
        while bits < 1usize << elements {
            let mut value = 0u64;
            let mut element = 0;
            while element < elements {
                if bits >> element & 1 == 1 {
                    value |= element_ones << (8 * element_bytes * element);
                }
                element += 1;
            }
            table[log2][bits] = value;
            bits += 1;
        }
        log2 += 1;
    }
    table
};
#[cfg(target_arch = "x86_64")]
pub(crate) const OPMASK_EXPANSION_ENTRIES: usize = 256;

/// The statics generated code addresses directly, for the persistent cache's relocations
/// (`arch::relocation_symbols`).
#[cfg(target_arch = "x86_64")]
pub(crate) fn relocation_statics() -> impl Iterator<Item = u64> {
    OPMASK_EXPANSION.iter().map(|row| row.as_ptr() as u64)
}

/// Offset in `Cpu` of 128-bit lane `lane` (0 least significant) of vector register `register`
/// (0..=31). zmm0-15 are split across `xmm`, `ymm_hi` and `zmm_hi`, zmm16-31 sit in `zmm_extra`
/// (`cpu/evex.rs`).
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "wasm32"
))]
pub(crate) fn vector_lane_offset(register: u8, lane: u32) -> usize {
    use core::mem::offset_of;
    const LANE_BYTES: usize = size_of::<u128>();
    const LEGACY_REGISTERS: usize = 16;
    const LANES_PER_REGISTER: usize = 4;
    let (register, lane) = (register as usize, lane as usize);
    if register >= LEGACY_REGISTERS {
        return offset_of!(Cpu, zmm_extra)
            + (register - LEGACY_REGISTERS) * LANES_PER_REGISTER * LANE_BYTES
            + lane * LANE_BYTES;
    }
    match lane {
        0 => offset_of!(Cpu, xmm) + register * LANE_BYTES,
        1 => offset_of!(Cpu, ymm_hi) + register * LANE_BYTES,
        _ => offset_of!(Cpu, zmm_hi) + register * 2 * LANE_BYTES + (lane - 2) * LANE_BYTES,
    }
}

#[cfg(test)]
mod tests {
    //! The block-ending set, the clock-reading set, the exit-code layout and the helper ABI that
    //! generated code relies on.

    use super::*;
    use crate::cpu::decode;
    use crate::cpu::exception::Exception;
    use crate::cpu::flags::{AF, CF, OF, PF, SF, ZF};
    use crate::testkit::*;

    fn insn_with_op(op: u16) -> Insn {
        Insn {
            op,
            ..Default::default()
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn sse_insn(opcode: u8, rep: u8, p66: bool) -> Insn {
        Insn {
            op: 0x100 | opcode as u16,
            rep,
            p66,
            ..Default::default()
        }
    }

    #[test]
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn vector_alu_covers_the_lane_wise_integer_instructions() {
        let alu = |opcode: u8, rep: u8, p66: bool| {
            vector_alu(&sse_insn(opcode, rep, p66)).map(|a| (a.op, a.lane_log2))
        };
        use VectorOp::*;
        for (opcode, expected) in [
            (0xdb, (And, 0)),
            (0xdf, (AndNot, 0)),
            (0xeb, (Or, 0)),
            (0xef, (Xor, 0)),
            (0x74, (CompareEqual, 0)),
            (0x75, (CompareEqual, 1)),
            (0x76, (CompareEqual, 2)),
            (0xda, (MinUnsigned, 0)),
            (0xde, (MaxUnsigned, 0)),
            (0xfc, (Add, 0)),
            (0xfd, (Add, 1)),
            (0xfe, (Add, 2)),
            (0xd4, (Add, 3)),
            (0xf8, (Subtract, 0)),
            (0xf9, (Subtract, 1)),
            (0xfa, (Subtract, 2)),
            (0xfb, (Subtract, 3)),
            (0xd7, (MoveMask, 0)),
        ] {
            assert_eq!(alu(opcode, 0, true), Some(expected), "{opcode:#x}");
            // without the 66 prefix these are MMX, with f3/f2 something else
            assert_eq!(alu(opcode, 0, false), None, "{opcode:#x} mmx");
            assert_eq!(alu(opcode, 1, true), None, "{opcode:#x} f3");
            assert_eq!(alu(opcode, 2, true), None, "{opcode:#x} f2");
        }
        // pcmpgtb, punpcklbw, pshufd: not lowered
        for opcode in [0x64, 0x60, 0x70] {
            assert_eq!(alu(opcode, 0, true), None, "{opcode:#x}");
        }
    }

    #[test]
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn vector_move_covers_exactly_the_whole_register_moves() {
        let form = |opcode, rep, p66| vector_move(&sse_insn(opcode, rep, p66));
        let (load, store) = (true, false);
        for (opcode, rep, p66, expected) in [
            (0x10, 0, false, Some((load, false))),
            (0x10, 0, true, Some((load, false))),
            (0x11, 0, true, Some((store, false))),
            (0x28, 0, false, Some((load, true))),
            (0x29, 0, true, Some((store, true))),
            (0x6f, 0, true, Some((load, true))),
            (0x7f, 0, true, Some((store, true))),
            (0x6f, 1, false, Some((load, false))),
            (0x7f, 1, true, Some((store, false))),
            // movss/movsd merge into the low lane; 0f 6f/7f without a prefix is MMX movq
            (0x10, 1, false, None),
            (0x11, 2, false, None),
            (0x6f, 0, false, None),
            (0x7f, 2, false, None),
            // movlps
            (0x12, 0, false, None),
            // movntdq stores like movdqa; without 66 it is MMX movntq
            (0xe7, 0, true, Some((store, true))),
            (0xe7, 0, false, None),
        ] {
            assert_eq!(
                form(opcode, rep, p66).map(|m| (m.load, m.aligned)),
                expected,
                "{opcode:#x} rep {rep} 66 {p66}"
            );
        }
        // a VEX-encoded op number never lands in the 0f map
        assert_eq!(
            vector_move(&insn_with_op(crate::cpu::decode::VEX_OP_FLAG | 0x110)),
            None
        );
        assert_eq!(vector_move(&insn_with_op(0x6f)), None);
        let movntdqa = |p66, md| Insn {
            op: MOVNTDQA,
            p66,
            md,
            ..Default::default()
        };
        let aligned_load = Some((load, true));
        let form = |insn: Insn| vector_move(&insn).map(|m| (m.load, m.aligned));
        assert_eq!(form(movntdqa(true, 0)), aligned_load);
        assert_eq!(form(movntdqa(false, 0)), None);
        assert_eq!(form(movntdqa(true, MODRM_MOD_REGISTER)), None);
    }

    fn group_five(reg: u8) -> Insn {
        Insn {
            op: 0xff,
            reg,
            ..Default::default()
        }
    }

    fn ends(op: u16) -> bool {
        ends_block(&insn_with_op(op))
    }

    #[test]
    fn control_transfers_end_a_block() {
        for op in (0x70..=0x7f).chain([
            0xe0, 0xe1, 0xe2, 0xe3, 0xe8, 0xe9, 0xeb, 0xc2, 0xc3, 0xca, 0xcb, 0xcc, 0xcd, 0xcf,
            0xf4,
        ]) {
            assert!(ends(op), "opcode {op:#x}");
        }
    }

    #[test]
    fn conditional_near_jumps_end_a_block() {
        for op in 0x180..=0x18f {
            assert!(ends(op), "opcode {op:#x}");
        }
        assert!(!ends(0x17f));
        assert!(!ends(0x190), "setcc is not a jump");
    }

    #[test]
    fn port_instructions_end_a_block_and_memory_string_ones_do_not() {
        for op in (0x6c..=0x6f).chain(0xe4..=0xe7).chain(0xec..=0xef) {
            assert!(ends(op), "opcode {op:#x}");
        }
        for op in (0xa4..=0xa7).chain(0xaa..=0xaf) {
            assert!(!ends(op), "opcode {op:#x}");
            assert!(is_memory_string(&insn_with_op(op)), "opcode {op:#x}");
        }
    }

    #[test]
    fn instructions_that_change_interrupt_or_segment_state_end_a_block() {
        // popf, mov sreg, pop fs, pop gs
        for op in [0x9d, 0x8e, 0x1a1, 0x1a9] {
            assert!(ends(op), "opcode {op:#x}");
        }
    }

    #[test]
    fn cli_and_sti_do_not_end_a_block() {
        assert!(!ends(0xfa));
        assert!(!ends(0xfb));
    }

    fn group_seven(modrm: u8) -> Insn {
        Insn {
            op: 0x101,
            modrm,
            md: modrm >> 6,
            reg: (modrm >> 3) & 7,
            rm: modrm & 7,
            ..Default::default()
        }
    }

    #[test]
    fn swapgs_rdtscp_clac_and_stac_do_not_end_a_block() {
        for modrm in [0xf8, 0xf9, 0xca, 0xcb] {
            assert!(!ends_block(&group_seven(modrm)), "0f 01 {modrm:02x}");
        }
    }

    #[test]
    fn the_rest_of_group_seven_ends_a_block() {
        // sgdt [rax], lgdt [rax], invlpg [rax], vmrun, stgi, clgi, monitor, mwait, xsetbv, smsw
        // eax, lmsw ax
        for modrm in [
            0x00, 0x10, 0x38, 0xd8, 0xdc, 0xdd, 0xc8, 0xc9, 0xd1, 0xe0, 0xf0,
        ] {
            assert!(ends_block(&group_seven(modrm)), "0f 01 {modrm:02x}");
        }
    }

    #[test]
    fn system_instructions_end_a_block() {
        // groups 6 and 7, syscall, clts, sysret, ud2, mov to cr, to and from dr, wrmsr
        for op in [
            0x100, 0x101, 0x105, 0x106, 0x107, 0x10b, 0x121, 0x122, 0x123, 0x130,
        ] {
            assert!(ends(op), "opcode {op:#x}");
        }
    }

    #[test]
    fn the_invalid_marker_ends_a_block() {
        assert!(ends(OP_INVALID));
    }

    #[test]
    fn indirect_calls_and_jumps_end_a_block_but_inc_dec_and_push_do_not() {
        for reg in 2..=5 {
            assert!(ends_block(&group_five(reg)), "ff /{reg}");
        }
        for reg in [0, 1, 6, 7] {
            assert!(!ends_block(&group_five(reg)), "ff /{reg}");
        }
        // The ModRM.reg field is masked to three bits (REX.R is not part of it).
        assert!(ends_block(&group_five(8 + 2)));
    }

    #[test]
    fn ordinary_instructions_do_not_end_a_block() {
        // add/mov/lea/test/imul, nop, leave, enter, cdq, cmpxchg, rdtsc, rdmsr, cpuid, setcc, cmovcc,
        // movzx, bswap, xchg, push/pop register, lahf/sahf, pushf, hlt-adjacent cmc/clc/stc
        for op in [
            0x00, 0x01, 0x05, 0x31, 0x39, 0x3d, 0x50, 0x58, 0x63, 0x69, 0x6b, 0x80, 0x81, 0x83,
            0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8d, 0x90, 0x98, 0x99, 0x9c, 0x9e,
            0x9f, 0xa8, 0xa9, 0xb0, 0xb8, 0xc0, 0xc1, 0xc6, 0xc7, 0xc8, 0xc9, 0xd0, 0xd1, 0xd2,
            0xd3, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfc, 0xfd, 0xfe, 0x10d, 0x118, 0x131, 0x132,
            0x140, 0x1a2, 0x190, 0x1af, 0x1b6, 0x1be, 0x1c8, 0x1ba,
        ] {
            assert!(!ends(op), "opcode {op:#x}");
        }
    }

    #[test]
    fn opcodes_just_outside_the_block_ending_ranges_do_not_end_one() {
        // below and above jcc rel8, below the string and port ranges, between the call/jmp opcodes
        // and the prefixes at 0xf0..=0xf3
        for op in [
            0x6b, 0x80, 0xa3, 0xa8, 0xa9, 0xb0, 0xdf, 0xea, 0xf0, 0xf3, 0xf5,
        ] {
            assert!(!ends(op), "opcode {op:#x}");
        }
    }

    #[test]
    fn every_inline_terminator_also_ends_a_block() {
        for op in 0..=0x1ffu16 {
            let insn = insn_with_op(op);
            if is_inline_terminator(&insn) {
                assert!(ends_block(&insn), "opcode {op:#x}");
            }
        }
    }

    #[test]
    fn the_inline_terminators_are_jcc_jrcxz_jmp_call_and_both_rets() {
        for op in (0x70..=0x7f)
            .chain(0x180..=0x18f)
            .chain([JRCXZ, 0xe9, 0xeb, 0xe8, 0xc3, 0xc2])
        {
            assert!(is_inline_terminator(&insn_with_op(op)), "opcode {op:#x}");
        }
        for op in [0xe0, 0xe2, 0xcb, 0xf4, 0xff, 0xcc, 0xcd, OP_INVALID] {
            assert!(!is_inline_terminator(&insn_with_op(op)), "opcode {op:#x}");
        }
    }

    #[test]
    fn status_values_are_distinct_and_fit_in_the_status_byte() {
        let statuses = [STATUS_OK, STATUS_EXCEPTION, STATUS_EXIT_REQUESTED];
        assert_eq!(
            statuses[0], 0,
            "success must be zero: generated code tests it with cbz/test"
        );
        for (index, status) in statuses.iter().enumerate() {
            assert!(*status <= EXIT_STATUS_MASK);
            for other in &statuses[index + 1..] {
                assert_ne!(status, other);
            }
        }
        assert_eq!(EXIT_STATUS_MASK, 0xff);
        assert_eq!(
            EXIT_COUNT_SHIFT, 8,
            "the prologue stubs hard-code this shift"
        );
    }

    #[test]
    fn exit_codes_pack_and_unpack_the_retired_count_and_status() {
        for retired in [0u64, 1, 2, 47, 48, 255, 1 << 20] {
            for status in [STATUS_OK, STATUS_EXCEPTION, STATUS_EXIT_REQUESTED] {
                let exit_code = (retired << EXIT_COUNT_SHIFT) | status;
                assert_eq!(exit_code >> EXIT_COUNT_SHIFT, retired);
                assert_eq!(exit_code & EXIT_STATUS_MASK, status);
            }
        }
    }

    // MAX_INSNS is 48; a block's count is stored as `retired << EXIT_COUNT_SHIFT` through a `mov`
    // immediate and must not collide with the status.
    const _: () = assert!((48u64 << EXIT_COUNT_SHIFT) & EXIT_STATUS_MASK == 0);

    fn decoded(bytes: &[u8]) -> Insn {
        decode::decode(bytes).expect("snippet decodes")
    }

    // add rax, rcx
    const ADD_RAX_RCX: [u8; 3] = [0x48, 0x01, 0xc8];
    // ud2
    const UD2: [u8; 2] = [0x0f, 0x0b];
    // mov [rbx], rax
    const MOV_TO_RBX_MEMORY: [u8; 3] = [0x48, 0x89, 0x03];

    #[test]
    fn helper_exec_runs_the_instruction_and_leaves_rip_at_the_next_one() {
        let mut cpu = Harness::new(&[0xf4]).cpu;
        cpu.gpr[0] = 40;
        cpu.gpr[1] = 2;
        let insn = decoded(&ADD_RAX_RCX);
        let status = helper_exec(&mut cpu, &insn, 0x1234);
        assert_eq!(status, STATUS_OK);
        assert_eq!(cpu.gpr[0], 42);
        assert_eq!(
            cpu.rip,
            0x1234 + ADD_RAX_RCX.len() as u64,
            "exec derives the next rip from the rip passed in"
        );
    }

    #[test]
    fn helper_exec_stores_an_exception_in_pending_and_reports_the_status() {
        let mut cpu = Harness::new(&[0xf4]).cpu;
        let insn = decoded(&UD2);
        let status = helper_exec(&mut cpu, &insn, 0x4000);
        assert_eq!(status, STATUS_EXCEPTION);
        assert!(matches!(
            cpu.pending,
            Some(Exception::Fault { vector: 6, .. })
        ));
        assert_eq!(cpu.rip, 0x4000, "rip names the faulting instruction");
    }

    #[test]
    fn helper_exec_reports_a_requested_block_exit_after_a_successful_instruction() {
        let mut cpu = Harness::new(&[0xf4]).cpu;
        cpu.block_exit_requested = true;
        let insn = decoded(&ADD_RAX_RCX);
        assert_eq!(helper_exec(&mut cpu, &insn, 0x1000), STATUS_EXIT_REQUESTED);
    }

    #[test]
    fn helper_exec_prefers_the_exception_over_a_pending_exit_request() {
        let mut cpu = Harness::new(&[0xf4]).cpu;
        cpu.block_exit_requested = true;
        let insn = decoded(&UD2);
        assert_eq!(helper_exec(&mut cpu, &insn, 0x1000), STATUS_EXCEPTION);
    }

    #[test]
    fn a_store_through_helper_exec_to_a_code_page_requests_a_block_exit() {
        let _guard = crate::jit::serialize_jit_tests();
        let mut harness = Harness::new(&[0xf4]);
        assert!(harness.enable_jit());
        let cpu = &mut harness.cpu;
        // Mark the page holding the snippet as translated code, as `translate` does.
        cpu.mark_code(CODE_BASE);
        cpu.gpr[3] = CODE_BASE + 0x100;
        let insn = decoded(&MOV_TO_RBX_MEMORY);
        assert_eq!(helper_exec(cpu, &insn, CODE_BASE), STATUS_EXIT_REQUESTED);
    }

    #[test]
    fn helper_cond_evaluates_every_condition_against_the_guest_flags() {
        let mut cpu = Harness::new(&[0xf4]).cpu;
        // (flags, conditions that hold): O NO B AE E NE BE A S NS P NP L GE LE G
        let cases: [(u64, [bool; 16]); 4] = [
            (
                0,
                [
                    false, true, false, true, false, true, false, true, false, true, false, true,
                    false, true, false, true,
                ],
            ),
            (
                ZF | PF,
                [
                    false, true, false, true, true, false, true, false, false, true, true, false,
                    false, true, true, false,
                ],
            ),
            (
                CF | SF | AF,
                [
                    false, true, true, false, false, true, true, false, true, false, false, true,
                    true, false, true, false,
                ],
            ),
            (
                OF | SF,
                [
                    true, false, false, true, false, true, false, true, true, false, false, true,
                    false, true, false, true,
                ],
            ),
        ];
        for (flags, expected) in cases {
            cpu.set_eflags_arith(flags);
            for (condition, holds) in expected.iter().enumerate() {
                assert_eq!(
                    helper_cond(&mut cpu, condition as u64),
                    *holds as u64,
                    "flags {flags:#x} condition {condition}"
                );
            }
        }
    }

    #[test]
    fn helper_cond_masks_the_condition_to_the_low_four_bits() {
        let mut cpu = Harness::new(&[0xf4]).cpu;
        cpu.set_eflags_arith(ZF);
        assert_eq!(helper_cond(&mut cpu, 4), 1);
        assert_eq!(
            helper_cond(&mut cpu, 0x74),
            1,
            "the low nibble of the jcc opcode selects the condition"
        );
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "wasm32"))]
    mod x86_64_memory_helpers {
        use super::*;

        #[test]
        fn helper_load_via_out_writes_the_value_through_the_pointer() {
            let mut harness = Harness::new(&[0xf4]);
            harness.write_u64(SCRATCH, 0x1122_3344_5566_7788);
            let mut slot = 0u64;
            let status = helper_load_via_out(&mut harness.cpu, SCRATCH, 8, &mut slot);
            assert_eq!(status, STATUS_OK);
            assert_eq!(slot, 0x1122_3344_5566_7788);
            let status = helper_load_via_out(&mut harness.cpu, SCRATCH + 2, 2, &mut slot);
            assert_eq!(status, STATUS_OK);
            assert_eq!(slot, 0x5566);
        }

        #[test]
        fn helper_load_via_out_reports_a_fault_and_leaves_the_slot_alone() {
            let mut cpu = Harness::new(&[0xf4]).cpu;
            let mut slot = 0xdead;
            let status = helper_load_via_out(&mut cpu, 0x1_0000_0000, 8, &mut slot);
            assert_eq!(status, STATUS_EXCEPTION);
            assert_eq!(slot, 0xdead);
            assert!(matches!(
                cpu.pending,
                Some(Exception::Fault { vector: 14, .. })
            ));
        }

        #[test]
        fn helper_store_x64_writes_memory_and_reports_faults() {
            let mut harness = Harness::new(&[0xf4]);
            assert_eq!(
                helper_store_x64(&mut harness.cpu, SCRATCH, 4, 0xaabb_ccdd),
                STATUS_OK
            );
            assert_eq!(harness.read(SCRATCH, 4), vec![0xdd, 0xcc, 0xbb, 0xaa]);
            assert_eq!(
                helper_store_x64(&mut harness.cpu, 0x1_0000_0000, 8, 1),
                STATUS_EXCEPTION
            );
            assert!(matches!(
                harness.cpu.pending,
                Some(Exception::Fault { vector: 14, .. })
            ));
        }
    }

    #[cfg(target_arch = "aarch64")]
    mod aarch64_memory_helpers {
        use super::*;

        #[test]
        fn helper_load_returns_the_value_and_ok_status() {
            let mut harness = Harness::new(&[0xf4]);
            harness.write_u64(SCRATCH, 0x1122_3344_5566_7788);
            let result = helper_load(&mut harness.cpu, SCRATCH, 8, 0x5000);
            assert_eq!(result.status, STATUS_OK);
            assert_eq!(result.val, 0x1122_3344_5566_7788);
            let result = helper_load(&mut harness.cpu, SCRATCH + 1, 1, 0x5000);
            assert_eq!(result.val, 0x77);
        }

        #[test]
        fn helper_load_reports_the_fault_with_the_instruction_rip() {
            let mut cpu = Harness::new(&[0xf4]).cpu;
            let result = helper_load(&mut cpu, 0x1_0000_0000, 8, 0x5000);
            assert_eq!(result.status, STATUS_EXCEPTION);
            assert_eq!(result.val, 0);
            assert_eq!(
                cpu.rip, 0x5000,
                "generated code does not keep rip current, the helper stores it"
            );
            assert!(matches!(
                cpu.pending,
                Some(Exception::Fault { vector: 14, .. })
            ));
        }

        #[test]
        fn helper_store_writes_memory_and_reports_faults_with_the_rip() {
            let mut harness = Harness::new(&[0xf4]);
            assert_eq!(
                helper_store(&mut harness.cpu, SCRATCH, 2, 0xbeef, 0x5000),
                STATUS_OK
            );
            assert_eq!(harness.read(SCRATCH, 2), vec![0xef, 0xbe]);
            assert_eq!(
                helper_store(&mut harness.cpu, 0x1_0000_0000, 8, 1, 0x6000),
                STATUS_EXCEPTION
            );
            assert_eq!(harness.cpu.rip, 0x6000);
        }

        #[test]
        fn load_result_is_returned_in_two_registers() {
            // x0 = value, x1 = status (AAPCS64 returns a 16-byte struct of two u64 in x0/x1); the
            // emitters read them that way.
            assert_eq!(std::mem::size_of::<LoadResult>(), 16);
            assert_eq!(std::mem::offset_of!(LoadResult, val), 0);
            assert_eq!(std::mem::offset_of!(LoadResult, status), 8);
        }
    }

    mod flag_records {
        use super::*;

        /// Decodes a block from concatenated instruction encodings.
        fn decode_all(code: &[u8]) -> Vec<Insn> {
            let mut insns = Vec::new();
            let mut offset = 0;
            while offset < code.len() {
                let insn = decode::decode(&code[offset..]).expect("valid encoding");
                offset += insn.len as usize;
                insns.push(insn);
            }
            insns
        }

        const ADD_RAX_RCX: [u8; 3] = [0x48, 0x01, 0xc8];
        const ADD_RDX_RSI: [u8; 3] = [0x48, 0x01, 0xf2];
        const CMP_RAX_RCX: [u8; 3] = [0x48, 0x39, 0xc8];
        const MOV_RAX_RCX: [u8; 3] = [0x48, 0x89, 0xc8];
        const LEA_RAX_RBX_8: [u8; 4] = [0x48, 0x8d, 0x43, 0x08];
        const MOVZX_EAX_CL: [u8; 3] = [0x0f, 0xb6, 0xc1];
        const MOV_RAX_FROM_RBX: [u8; 3] = [0x48, 0x8b, 0x03];
        const ADD_TO_RBX_MEMORY: [u8; 3] = [0x48, 0x01, 0x03];
        const ADC_RDX_RSI: [u8; 3] = [0x48, 0x11, 0xf2];
        const INC_RAX: [u8; 3] = [0x48, 0xff, 0xc0];
        const PUSH_RAX: [u8; 1] = [0x50];
        const JNZ_SELF: [u8; 2] = [0x75, 0xfe];
        const HLT: [u8; 1] = [0xf4];

        fn needed(parts: &[&[u8]]) -> Vec<bool> {
            flag_record_needed(&decode_all(&parts.concat()), Vec::new())
        }

        #[test]
        fn a_flag_write_overwritten_before_anything_can_look_is_not_needed() {
            assert_eq!(
                needed(&[&ADD_RAX_RCX, &ADD_RDX_RSI, &HLT]),
                [false, true, true]
            );
            assert_eq!(
                needed(&[&ADD_RAX_RCX, &CMP_RAX_RCX, &JNZ_SELF]),
                [false, true, true]
            );
            // Instructions that neither touch flags nor can fault do not end the window.
            assert_eq!(
                needed(&[
                    &ADD_RAX_RCX,
                    &MOV_RAX_RCX,
                    &LEA_RAX_RBX_8,
                    &MOVZX_EAX_CL,
                    &ADD_RDX_RSI,
                    &HLT
                ]),
                [false, true, true, true, true, true]
            );
        }

        #[test]
        fn the_last_flag_write_of_a_block_is_needed_by_the_next_block() {
            assert_eq!(needed(&[&ADD_RAX_RCX]), [true]);
            assert_eq!(needed(&[&ADD_RAX_RCX, &ADD_RDX_RSI]), [false, true]);
        }

        #[test]
        fn a_flag_write_stays_needed_when_something_can_look_at_it() {
            // A reader.
            assert!(needed(&[&ADD_RAX_RCX, &ADC_RDX_RSI, &HLT])[0]);
            assert!(needed(&[&ADD_RAX_RCX, &INC_RAX, &ADD_RDX_RSI, &HLT])[0]);
            assert!(needed(&[&ADD_RAX_RCX, &JNZ_SELF])[0]);
            // A memory access may fault, and the exception frame holds the flags.
            assert!(needed(&[&ADD_RAX_RCX, &MOV_RAX_FROM_RBX, &ADD_RDX_RSI, &HLT])[0]);
            assert!(needed(&[&ADD_RAX_RCX, &PUSH_RAX, &ADD_RDX_RSI, &HLT])[0]);
            assert!(needed(&[&ADD_RAX_RCX, &ADD_TO_RBX_MEMORY, &HLT])[0]);
        }
    }
}
