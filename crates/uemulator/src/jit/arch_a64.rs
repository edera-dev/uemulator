//! aarch64 glue for `native.rs`: the entry/exit trampoline, helper addresses and the block
//! compiler entry point. The x86_64 host has the same three functions in `arch_x64.rs`.

#[cfg(freestanding)]
use crate::prelude::*;
use core::mem::offset_of;

use super::a64::{self, Asm, NOP_WORD};
use super::blocks::{JUMP_CACHE_BITS, PAGE_SIZE, SLOT_BLOCK_BITS, SLOT_BLOCK_MASK, STRADDLER_TAG};
use super::emit::{
    ADDRESS, CALL_TARGET, CPU, FLUSH_SCRATCH, Gen, ICOUNT, ICOUNT_SIGN_BIT, PAGE_BASE,
    PINNED_HOSTS, SAVED_EXTRA, SCRATCH_A, SCRATCH_B, SCRATCH_C, SLOW_INFO, SLOW_RESULT,
    STACK_SLOT_SIZES, TLB_BASE, VALUE, host_has_cssc, host_has_lse, host_has_lse2, host_has_rcpc,
    host_has_rcpc2, stack_slot_index,
};
use super::helpers::{self, EXIT_COUNT_SHIFT, STATUS_EXIT_REQUESTED};
use super::native::{
    CompiledBlock, JUMP_ENTRY_BLOCK_OFFSET, JUMP_ENTRY_CODE_OFFSET, JUMP_ENTRY_PHYS_OFFSET,
    JUMP_ENTRY_SHIFT, ResolveTarget, jump_cache_mask,
};
use super::transitions::{self, Transition};
#[cfg(all(test, host_mmu))]
use crate::cpu::decode::CodeMode;
use crate::cpu::decode::Insn;
use crate::cpu::flags::{
    AF, ARITH, CF, HOST_COMPARE_EQUAL_BIT, HOST_COMPARE_LESS_BIT, HOST_COMPARE_UNORDERED_BIT,
    LazyFlagsOp, OF, PF, RESERVED_ONE, SF, SZP_CF_OF_SRC_CF_BIT, ZF,
};
use crate::cpu::{Cpu, TLB_DISPLACED_OFFSET, TLB_ENTRIES_PER_MODE, TLB_EXEC_OFFSET, TlbEntry};

/// The exec entry of a slot is `TLB_EXEC_OFFSET` past its data entry, which the exec probes add
/// to the entry address with one `add_imm_lsl12`.
const TLB_EXEC_PAGES: u32 = (TLB_EXEC_OFFSET >> 12) as u32;

pub(crate) use super::emit::{Addrs, Scratch};

/// The trampoline placed at the start of the code buffer, followed by the stubs and thunks
/// every block reaches with a direct branch. See the module docs of `emit.rs`.
pub(crate) struct Prologue {
    pub code: Vec<u8>,
    /// Of the direct prologue's stubs, as offsets into `code`, in increasing order.
    #[cfg(host_mmu)]
    pub fault_sites: Vec<super::host_mmu::FaultSite>,
    addrs: Addrs,
}

/// A prologue stub or memory thunk a block may call (`Gen::call`). Only this file makes them, and
/// every one that reaches Rust stores the pinned guest registers to `Cpu::gpr` before its helper
/// runs and loads them back after (`spill_pinned`, `reload_pinned`; the flag stubs of
/// `flags_stub` never touch them and spill only on their way to Rust): a helper reads and writes guest registers
/// through `Cpu`, and the Rust call clobbers x8..x15 and x17. A helper reached any other way would see
/// stale registers and lose the guest's, which is why `Gen::call` takes this and not an address.
#[derive(Clone, Copy)]
pub(crate) struct Stub(u64);

impl Stub {
    /// For generator tests that never call a stub.
    #[cfg(test)]
    pub(super) const DUMMY: Stub = Stub(0);

    pub(super) fn address(self) -> u64 {
        self.0
    }
}

const GPR_BYTES: usize = 8;
const ICOUNT_OFFSET: u32 = offset_of!(Cpu, icount) as u32;
const ICOUNT_LIMIT_OFFSET: u32 = offset_of!(Cpu, icount_limit) as u32;
/// `Cpu::icount_limit` is less than 2 to this. No machine lives to retire that many
/// instructions, and with both below it the sign of `ICOUNT` says which is larger, for a
/// `next_event` of `u64::MAX` too.
const ICOUNT_LIMIT_BITS: u32 = 62;
/// `Cpu::icount_limit` once the block was asked to leave: minus 2^62, below any count. Not 0,
/// which a count can be below in the first block or two of a vCPU: a jump inside a block takes
/// what it skipped off the count before the block pays for what ran
/// (`emit::Gen::enter_join`), and then a store into the block's own code would not end it.
const ICOUNT_LIMIT_EXIT_REQUESTED: u64 = (1u64 << ICOUNT_LIMIT_BITS).wrapping_neg();
/// `Cpu::gpr` is the first field, so `stp`/`ldp` (offsets up to 504) reach its slots.
const _: () = assert!(offset_of!(Cpu, gpr) + GPR_BYTES * PINNED_HOSTS.len() <= 504);

/// The host registers of each pair of guest registers, and the `Cpu` offset of the first.
fn pinned_pairs() -> impl Iterator<Item = (u32, u32, i32)> {
    (0..PINNED_HOSTS.len()).step_by(2).map(|guest| {
        let offset = offset_of!(Cpu, gpr) + GPR_BYTES * guest;
        (PINNED_HOSTS[guest], PINNED_HOSTS[guest + 1], offset as i32)
    })
}

/// Stores the pinned guest registers (`emit::PINNED_HOSTS`) to `Cpu::gpr`, and `Cpu::icount` from
/// `ICOUNT`,
/// whose register Rust wants as the frame pointer: the trampoline's frame, with sp where the
/// trampoline left it. Clobbers the pinned registers.
fn spill_pinned(asm: &mut Asm) {
    /// A guest register's own, free once that is stored: the callers hold helper arguments and
    /// exit codes in the scratch registers.
    const LIMIT: u32 = PINNED_HOSTS[11];
    for (first, second, offset) in pinned_pairs() {
        asm.stp_off(first, second, CPU, offset);
    }
    asm.ldr(LIMIT, CPU, ICOUNT_LIMIT_OFFSET);
    asm.add(ICOUNT, ICOUNT, LIMIT, true);
    asm.str(ICOUNT, CPU, ICOUNT_OFFSET);
    asm.add_imm(FRAME_POINTER, a64::SP, 0, true);
}

/// Loads the pinned guest registers from `Cpu::gpr`, and `ICOUNT` from `Cpu::icount` (the
/// interpreter's `rep` counts its iterations there) and a new `Cpu::icount_limit`: Rust may have
/// moved the deadline or asked the block to stop. Clobbers x16 and the host flags.
fn reload_pinned(asm: &mut Asm) {
    const LIMIT: u32 = 16;
    /// Before the guest registers are loaded, this one among them.
    const EXIT_REQUESTED: u32 = PINNED_HOSTS[11];
    asm.ldr(LIMIT, CPU, offset_of!(Cpu, next_event) as u32);
    asm.ldrb(
        EXIT_REQUESTED,
        CPU,
        offset_of!(Cpu, block_exit_requested) as u32,
    );
    asm.ldr(ICOUNT, CPU, ICOUNT_OFFSET);
    assert!(asm.and_imm(LIMIT, LIMIT, (1 << ICOUNT_LIMIT_BITS) - 1, true));
    asm.cmp_imm(EXIT_REQUESTED, 0, false);
    // Leaves the host flags alone.
    asm.mov_imm(EXIT_REQUESTED, ICOUNT_LIMIT_EXIT_REQUESTED);
    asm.csel(LIMIT, LIMIT, EXIT_REQUESTED, a64::EQ);
    asm.str(LIMIT, CPU, ICOUNT_LIMIT_OFFSET);
    asm.sub(ICOUNT, ICOUNT, LIMIT, true);
    for (first, second, offset) in pinned_pairs() {
        asm.ldp_off(first, second, CPU, offset);
    }
    // In tests, every call out of block code wipes the vector registers the calling convention
    // lets Rust clobber (of v8..v15 the high halves), so code that keeps something there across a
    // call (the block's vector cache, `emit::VectorCache`) fails at once instead of only when the
    // helper happens to use them.
    #[cfg(test)]
    {
        for register in (8..=15).chain(16..=31) {
            asm.vec_zero(register);
        }
    }
}

fn bytes(words: &[u32]) -> &[u8] {
    // The host is little-endian too, so the words' bytes are in order already.
    const _: () = assert!(cfg!(target_endian = "little"));
    // SAFETY: any initialized word is four bytes.
    unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, size_of_val(words)) }
}

const JUMP_CACHE_ARGUMENT: u32 = 2;
const VALID_ARGUMENT: u32 = 3;
const PAGE_SHIFT: u32 = 12;
const PAGE_OFFSET_MASK: u64 = (1 << PAGE_SHIFT) - 1;
const FRAME_POINTER: u32 = 29;
const LINK_REGISTER: u32 = 30;
const _: () = assert!(ICOUNT == FRAME_POINTER);
/// 16-byte aligned frame: fp/lr, then the callee-saved registers the blocks use. Those are x19 and
/// x20 (`CPU`, `TLB_BASE`), x21 (`PAGE_BASE`) and x22..x28 (guest registers), then the slots
/// below.
pub(super) const FRAME_SIZE: i32 = 400;
const SAVE_X21: u32 = 88;
/// The jump cache of the vCPU running the block, which the run loop passes to the trampoline: the
/// code (and so the chain stub) is shared by every vCPU, the cache is not.
const JUMP_CACHE_SLOT: u32 = 96;
/// The validity table (`Jit::valid`), passed the same way.
const VALID_SLOT: u32 = 104;
/// Whether the host's floating point was armed when a memory thunk was called.
const THUNK_ARMED_SLOT: u32 = 120;
const SAVE_X19_X20: i32 = 16;
const SAVE_X22_X23: i32 = 32;
const SAVE_X24_X25: i32 = 48;
const SAVE_X26_X27: i32 = 64;
const SAVE_X28: i32 = 80;
/// Where a memory thunk keeps the host flags, the address of its info pair, its return address
/// and the scratch registers it preserves across the helper call (`thunk`), and a helper stub its
/// return address (`helper_stub`). The callee-saved registers all hold guest registers. Stubs and
/// thunks never nest, so the two share `STUB_RETURN_SLOT`.
const THUNK_ADDRESS_SLOT: u32 = 128;
/// The slot after the address: the two are stored as a pair.
const THUNK_NZCV_SLOT: u32 = 136;
const _: () = assert!(THUNK_NZCV_SLOT == THUNK_ADDRESS_SLOT + 8);
const THUNK_INFO_SLOT: u32 = 144;
/// The same slot outside a thunk: where block code puts a register aside for a moment, and where
/// `record_carry_stub` leaves its result.
pub(super) const STUB_SCRATCH_SLOT: u32 = THUNK_INFO_SLOT;
const STUB_RETURN_SLOT: u32 = 152;
/// x0 and x1, then `VALUE` and `SAVED_EXTRA`.
const THUNK_X0_X1: i32 = 160;
const THUNK_VALUE_EXTRA: i32 = 176;
/// d8..d15, which the vector cache uses (`emit::VECTOR_CACHE_REGISTERS`) and Rust expects back.
const SAVE_VECTORS: i32 = 192;
const SAVED_VECTORS: [u32; 4] = [8, 10, 12, 14];
const _: () = assert!(
    THUNK_VALUE_EXTRA + 16 <= SAVE_VECTORS
        && SAVE_VECTORS + 16 * SAVED_VECTORS.len() as i32 <= FRAME_SIZE
        && FRAME_SIZE % 16 == 0
);
/// A shift's operand from before the shift, while its flag record is pending
/// (`emit::FlagOperand::ShiftOut`).
pub(crate) const SHIFT_OPERAND_SLOT: u32 = 256;
/// The memory operand of an ALU instruction, while its flag record is pending
/// (`emit::FlagOperand::MemoryOperand`).
pub(crate) const MEMORY_OPERAND_SLOT: u32 = 264;
/// The host flags across an interpreter fallback that keeps them (`emit::SlowPath::keeps_nzcv`).
pub(crate) const FALLBACK_NZCV_SLOT: u32 = 272;
/// The CF of a bt, or of a chain of adcx and adox, and the OF of the latter, while they are
/// pending (`emit::FlagOperand::BitTested`, `SplitCarries`).
pub(crate) const CARRY_SLOT: u32 = 280;
pub(crate) const OVERFLOW_SLOT: u32 = 288;
/// What `record_eflags_stub` saves: x0, x2..x7, NZCV, the return address and x16.
const EFLAGS_STUB_SLOTS: i32 = 296;
const _: () = assert!(
    SAVE_VECTORS + 16 * SAVED_VECTORS.len() as i32 <= SHIFT_OPERAND_SLOT as i32
        && OVERFLOW_SLOT as i32 + 8 <= EFLAGS_STUB_SLOTS
        && EFLAGS_STUB_SLOTS + 10 * 8 <= SAVED_FLAG_RESULT_SLOT as i32
        && SAVED_FLAG_SOURCE_SLOT as i32 + 8 <= FRAME_SIZE
);
/// What a pending flag record names, once the guest register it was in has been written: the
/// result or first operand, and the second operand (`emit::FlagOperand::Saved`).
pub(crate) const SAVED_FLAG_RESULT_SLOT: u32 = 376;
pub(crate) const SAVED_FLAG_SOURCE_SLOT: u32 = 384;
/// Where the helper of a direct load leaves the value (`direct_load`).
#[cfg(host_mmu)]
const DIRECT_LOAD_SLOT: u32 = 392;
#[cfg(host_mmu)]
const _: () = assert!(
    SAVED_FLAG_SOURCE_SLOT + 8 <= DIRECT_LOAD_SLOT && DIRECT_LOAD_SLOT + 8 <= FRAME_SIZE as u32
);

/// Builds `extern "C" fn(cpu: *mut Cpu, block: u64, jump_cache: u64, valid: u64)
/// -> u64` (the call in `Cpu::step_block`).
/// It saves the callee-saved registers the blocks use, latches `CPU` and `TLB_BASE`, and jumps
/// into the block. Blocks call helpers with `blr`, which overwrites x30, so the return address
/// is saved in the frame and the stubs return through the restored x30.
pub(crate) fn prologue(base: u64) -> Prologue {
    build_prologue(base, false)
}

/// The direct tier's `prologue`, for the same `base` (a host address, not biased): the trampoline
/// that `HostMmu::run` has called, then stubs of its own, all for code that runs inside the VM
/// (`docs/plans/53-host-mmu-vm.md`). They differ from the soft tier's in this:
/// - Rust is behind the doorbell (`host_mmu::emit_call`), which takes four arguments, returns one
///   value and turns only the first argument back into a host address.
/// - A pointer to the library's memory is of use only biased (`flip_bias`). `CPU`, sp, whatever
///   `adr` makes and the trampoline's arguments are, and so are `Cpu::return_ring` and the
///   code addresses in the jump cache and the return rings; `Cpu::tlb_active_base` is not. Host
///   addresses that are only compared (`cross_page_check`, `chain_stub`) stay as they are.
/// - The thunks do not look at the soft TLB, which guest accesses here never go through.
///
/// FPCR and FPSR are the vCPU's own: `arm_float_stub` puts the VM's FPCR aside in
/// `Cpu::host_fpcr`, and every way out disarms, so nothing the host sees changes.
#[cfg(host_mmu)]
pub(crate) fn direct_prologue(base: u64) -> Prologue {
    build_prologue(base, true)
}

/// Between a host address and the one it has in the VM, either way (`host_mmu::HOST_BIAS`).
/// Leaves NZCV alone.
pub(super) fn flip_bias(asm: &mut Asm, register: u32) {
    #[cfg(host_mmu)]
    {
        let encodable = asm.eor_imm(register, register, super::host_mmu::HOST_BIAS, true);
        debug_assert!(encodable);
    }
    #[cfg(not(host_mmu))]
    let _ = (asm, register);
}

/// Calls the Rust function in `CALL_TARGET`: with `blr`, or out of the VM.
fn call_host(asm: &mut Asm, direct: bool) {
    #[cfg(host_mmu)]
    if direct {
        super::host_mmu::emit_call(asm);
        return;
    }
    debug_assert!(!direct);
    asm.blr(CALL_TARGET);
}

/// `helper_load` for the direct tier's thunks: the value goes to `out`, since a call out of the
/// VM returns only one.
#[cfg(host_mmu)]
extern "C" fn direct_load<const SIZE: u64, const STACK: bool>(
    cpu: &mut Cpu,
    linear_addr: u64,
    out: &mut u64,
    rip: u64,
) -> u64 {
    let result = if STACK {
        helpers::helper_load_stack(cpu, linear_addr, SIZE, rip)
    } else {
        helpers::helper_load(cpu, linear_addr, SIZE, rip)
    };
    *out = result.val;
    result.status
}

/// `helper_store` with the four arguments a call out of the VM has.
#[cfg(host_mmu)]
extern "C" fn direct_store<const SIZE: u64, const STACK: bool>(
    cpu: &mut Cpu,
    linear_addr: u64,
    value: u64,
    rip: u64,
) -> u64 {
    if STACK {
        helpers::helper_store_stack(cpu, linear_addr, SIZE, value, rip)
    } else {
        helpers::helper_store(cpu, linear_addr, SIZE, value, rip)
    }
}

/// The helper of a direct thunk.
#[cfg(host_mmu)]
fn direct_helper(access: Access) -> u64 {
    let helper = match access {
        Access::Load { size: 1, .. } => direct_load::<1, false> as *const (),
        Access::Load { size: 2, .. } => direct_load::<2, false> as *const (),
        Access::Load { size: 4, .. } => direct_load::<4, false> as *const (),
        Access::Load { .. } => direct_load::<8, false> as *const (),
        Access::LoadStack { size: 4 } => direct_load::<4, true> as *const (),
        Access::LoadStack { .. } => direct_load::<8, true> as *const (),
        Access::Store { size: 1 } => direct_store::<1, false> as *const (),
        Access::Store { size: 2 } => direct_store::<2, false> as *const (),
        Access::Store { size: 4 } => direct_store::<4, false> as *const (),
        Access::Store { .. } => direct_store::<8, false> as *const (),
        Access::StoreStack { size: 4 } => direct_store::<4, true> as *const (),
        Access::StoreStack { .. } => direct_store::<8, true> as *const (),
    };
    helper as usize as u64
}

fn build_prologue(base: u64, direct: bool) -> Prologue {
    /// What direct blocks never call.
    const NO_STUB: Stub = Stub(0);
    let mut asm = Asm::new(base);
    asm.stp_pre(FRAME_POINTER, LINK_REGISTER, a64::SP, -FRAME_SIZE);
    asm.stp_off(19, 20, a64::SP, SAVE_X19_X20);
    asm.stp_off(22, 23, a64::SP, SAVE_X22_X23);
    asm.stp_off(24, 25, a64::SP, SAVE_X24_X25);
    asm.stp_off(26, 27, a64::SP, SAVE_X26_X27);
    asm.str(28, a64::SP, SAVE_X28 as u32);
    asm.str(PAGE_BASE, a64::SP, SAVE_X21);
    for (pair, register) in SAVED_VECTORS.into_iter().enumerate() {
        let offset = SAVE_VECTORS + 16 * pair as i32;
        asm.stp_d(register, register + 1, a64::SP, offset);
    }
    asm.str(JUMP_CACHE_ARGUMENT, a64::SP, JUMP_CACHE_SLOT);
    asm.str(VALID_ARGUMENT, a64::SP, VALID_SLOT);
    asm.mov(CPU, 0);
    asm.ldr(
        TLB_BASE,
        CPU,
        core::mem::offset_of!(Cpu, tlb_active_base) as u32,
    );
    if direct {
        flip_bias(&mut asm, TLB_BASE);
    }
    // The run loop enters at `Cpu::rip`, so that is the page the block runs from.
    asm.ldr(PAGE_BASE, CPU, offset_of!(Cpu, rip) as u32);
    assert!(asm.and_imm(PAGE_BASE, PAGE_BASE, !PAGE_OFFSET_MASK, true));
    reload_pinned(&mut asm);
    asm.br(1);
    let arm_float = arm_float_stub(&mut asm);
    let disarm = disarm_float(&mut asm);
    // Block exit with a helper status in x0 and the stopping instruction's index in x1: the
    // exit code is `status | retired << EXIT_COUNT_SHIFT`, where an instruction that
    // completed (`STATUS_EXIT_REQUESTED`) counts as retired and one that faulted does not.
    // Both store the pinned guest registers back first: the run loop reads `Cpu`.
    let exit_fail = asm.here();
    spill_pinned(&mut asm);
    call_if_armed(&mut asm, disarm);
    asm.cmp_imm(0, STATUS_EXIT_REQUESTED as u32, true);
    asm.cinc_eq(1, 1);
    asm.lsl_imm(1, 1, EXIT_COUNT_SHIFT);
    asm.orr(0, 0, 1, true);
    let restore = asm.label();
    asm.b(restore);
    // Normal block exit: x0 already holds the finished exit code.
    let exit_ok = asm.here();
    spill_pinned(&mut asm);
    call_if_armed(&mut asm, disarm);
    asm.bind(restore);
    for (pair, register) in SAVED_VECTORS.into_iter().enumerate() {
        let offset = SAVE_VECTORS + 16 * pair as i32;
        asm.ldp_d(register, register + 1, a64::SP, offset);
    }
    asm.ldr(PAGE_BASE, a64::SP, SAVE_X21);
    asm.ldr(28, a64::SP, SAVE_X28 as u32);
    asm.ldp_off(26, 27, a64::SP, SAVE_X26_X27);
    asm.ldp_off(24, 25, a64::SP, SAVE_X24_X25);
    asm.ldp_off(22, 23, a64::SP, SAVE_X22_X23);
    asm.ldp_off(19, 20, a64::SP, SAVE_X19_X20);
    asm.ldp_post(FRAME_POINTER, LINK_REGISTER, a64::SP, FRAME_SIZE);
    asm.ret();
    let chain = chain_stub(&mut asm, exit_ok);
    let cross_page_check = cross_page_check(&mut asm);
    let addrs = Addrs {
        direct,
        exec: exec_stub(&mut asm, disarm, direct),
        arm_float,
        cond: {
            let rust = helper_stub(
                &mut asm,
                helpers::helper_cond as *const () as usize as u64,
                None,
                direct,
            );
            flags_stub(&mut asm, FlagsStub::Condition, rust)
        },
        rotate_flags: helper_stub(
            &mut asm,
            helpers::helper_set_rotate_flags as *const () as usize as u64,
            None,
            direct,
        ),
        whole_vector: helper_stub(
            &mut asm,
            helpers::helper_whole_vector as *const () as usize as u64,
            None,
            direct,
        ),
        record_eflags: {
            let rust = helper_stub(
                &mut asm,
                helpers::helper_materialize_flags as *const () as usize as u64,
                None,
                direct,
            );
            let materialize = flags_stub(&mut asm, FlagsStub::Materialize, rust);
            record_eflags_stub(&mut asm, materialize)
        },
        record_carry: record_carry_stub(&mut asm),
        rdtsc: helper_stub(
            &mut asm,
            helpers::helper_rdtsc as *const () as usize as u64,
            Some(disarm),
            direct,
        ),
        pause: helper_stub(
            &mut asm,
            helpers::helper_pause as *const () as usize as u64,
            Some(disarm),
            direct,
        ),
        sti: helper_stub(
            &mut asm,
            helpers::helper_sti as *const () as usize as u64,
            Some(disarm),
            direct,
        ),
        exit_ok,
        exit_fail,
        chain,
        cross_page_check,
        load: SIZES.map(|size| {
            thunk(
                &mut asm,
                Access::Load {
                    size,
                    signed: false,
                },
                exit_fail,
                arm_float,
                disarm,
                direct,
            )
        }),
        load_signed: [1u8, 2, 4].map(|size| {
            thunk(
                &mut asm,
                Access::Load { size, signed: true },
                exit_fail,
                arm_float,
                disarm,
                direct,
            )
        }),
        load_stack: STACK_SLOT_SIZES.map(|size| {
            thunk(
                &mut asm,
                Access::LoadStack { size },
                exit_fail,
                arm_float,
                disarm,
                direct,
            )
        }),
        store: SIZES.map(|size| {
            thunk(
                &mut asm,
                Access::Store { size },
                exit_fail,
                arm_float,
                disarm,
                direct,
            )
        }),
        store_stack: STACK_SLOT_SIZES.map(|size| {
            thunk(
                &mut asm,
                Access::StoreStack { size },
                exit_fail,
                arm_float,
                disarm,
                direct,
            )
        }),
        displaced_probe: [false, true].map(|stores| {
            core::array::from_fn(|shift| match direct {
                true => NO_STUB,
                false => displaced_probe(&mut asm, stores, 1 << shift),
            })
        }),
        stack_refill: [false, true].map(|stores| {
            core::array::from_fn(|shift| match direct {
                true => NO_STUB,
                false => stack_refill(&mut asm, stores, 1 << shift),
            })
        }),
    };
    asm.finish();
    Prologue {
        code: bytes(&asm.code).to_vec(),
        #[cfg(host_mmu)]
        fault_sites: Vec::new(),
        addrs,
    }
}

const HOST_FLOAT_ARMED_OFFSET: u32 = offset_of!(Cpu, host_float_armed) as u32;
const HOST_FPCR_OFFSET: u32 = offset_of!(Cpu, host_fpcr) as u32;
const MXCSR_OFFSET: u32 = offset_of!(Cpu, mxcsr) as u32;

/// Whether the blocks of code tag `tag` run on the host's floating point unchecked.
pub(crate) fn host_float_blocks(tag: u64) -> bool {
    Cpu::host_float_blocks(tag)
}

/// `flags` (FPSR's cumulative exception flags) as MXCSR's, into `mxcsr_flags`. Clobbers `temp`.
fn exception_flags(asm: &mut Asm, mxcsr_flags: u32, flags: u32, temp: u32) {
    /// Invalid is bit 0 of both. FPSR has divide-by-zero, overflow, underflow and inexact in
    /// bits 1 to 4, MXCSR in 2 to 5, with denormal operand (FPSR bit 7) in bit 1.
    const FPSR_DIVIDE_BY_ZERO_BIT: u32 = 1;
    const FPSR_INPUT_DENORMAL_BIT: u32 = 7;
    const MXCSR_DENORMAL_BIT: u32 = 1;
    const MXCSR_DIVIDE_BY_ZERO_BIT: u32 = 2;
    const CONSECUTIVE_FLAGS: u32 = 4;
    assert!(asm.and_imm(mxcsr_flags, flags, 1, false));
    asm.lsr_imm(temp, flags, FPSR_DIVIDE_BY_ZERO_BIT);
    asm.bfi(
        mxcsr_flags,
        temp,
        MXCSR_DIVIDE_BY_ZERO_BIT,
        CONSECUTIVE_FLAGS,
        true,
    );
    asm.lsr_imm(temp, flags, FPSR_INPUT_DENORMAL_BIT);
    asm.bfi(mxcsr_flags, temp, MXCSR_DENORMAL_BIT, 1, true);
}

/// Arms the host's floating point for the guest: FPCR takes the guest's rounding mode, DAZ and
/// FTZ and FEAT_AFP's x86 behavior, and FPSR starts to collect the guest's exception flags
/// (`emit/host_float.rs` has what that makes of the host's instructions). `disarm_float` undoes it
/// and brings the flags home into `Cpu::mxcsr`.
///
/// Blocks arm at their first float instruction and leave it armed for the next block, because
/// writing FPCR costs some 8 ns on an M5, clearing FPSR 10, and reading either 0.2 to 2.
/// **No Rust code runs while it is armed**: Rust assumes the default FPCR, its own arithmetic
/// would raise the guest's flags, and whatever looks at `Cpu::mxcsr` would miss those not brought
/// home. So every way from a block into Rust disarms first: both exit stubs, the stubs of
/// `helper_exec` and the clock helpers, and the memory thunks, which arm again. The exceptions are
/// the stubs `helper_stub` makes without `disarm` (conditions, flag records and
/// `helper_whole_vector`): integer code only, that neither reads MXCSR nor calls out. Keep them
/// so. FPSR may hold flags of host code from before; those MXCSR has anyway need no clearing,
/// which after a program's first few operations is all of them.
///
/// Uses x2..x6 and leaves NZCV alone: x7 and x16 may hold a block's translations
/// (`emit::TRANSLATION_HOSTS`), which outlive it.
fn arm_float_stub(asm: &mut Asm) -> Stub {
    /// FPCR.AH and FPCR.NEP: x86's choice of NaN, tininess after rounding, flush rules and
    /// min/max; and a scalar result keeps the elements above it.
    const FPCR_ALTERNATE_HANDLING: u64 = 1 << 1;
    const FPCR_PRESERVE_ELEMENTS: u64 = 1 << 2;
    /// MXCSR.DAZ is FPCR.FIZ (bit 0) and MXCSR.FTZ is FPCR.FZ. RC counts nearest, down, up,
    /// zero and RMode nearest, up, down, zero: the same two bits the other way around.
    const MXCSR_DAZ_BIT: u32 = 6;
    const MXCSR_ROUNDING_BIT: u32 = 13;
    const MXCSR_FTZ_BIT: u32 = 15;
    const FPCR_ROUNDING_BIT: u32 = 22;
    const FPCR_FTZ_BIT: u32 = 24;
    let (mxcsr, control, temp, flags, raised) = (2, 3, 4, 5, 6);
    let start = asm.here();
    asm.ldr_w(mxcsr, CPU, MXCSR_OFFSET);
    asm.mrs_fpsr(flags);
    exception_flags(asm, raised, flags, temp);
    asm.orr(raised, raised, mxcsr, false);
    asm.eor(raised, raised, mxcsr, false);
    let clean = asm.label();
    asm.cbz(raised, clean, false);
    asm.msr_fpsr(a64::XZR);
    asm.bind(clean);
    asm.mrs_fpcr(temp);
    asm.str(temp, CPU, HOST_FPCR_OFFSET);
    asm.mov_imm(control, FPCR_ALTERNATE_HANDLING | FPCR_PRESERVE_ELEMENTS);
    asm.lsr_imm(temp, mxcsr, MXCSR_DAZ_BIT);
    asm.bfi(control, temp, 0, 1, true);
    asm.lsr_imm(temp, mxcsr, MXCSR_FTZ_BIT);
    asm.bfi(control, temp, FPCR_FTZ_BIT, 1, true);
    asm.lsr_imm(temp, mxcsr, MXCSR_ROUNDING_BIT);
    asm.bfi(control, temp, FPCR_ROUNDING_BIT + 1, 1, true);
    asm.lsr_imm(temp, temp, 1);
    asm.bfi(control, temp, FPCR_ROUNDING_BIT, 1, true);
    asm.msr_fpcr(control);
    asm.mov_imm(temp, 1);
    asm.strb(temp, CPU, HOST_FLOAT_ARMED_OFFSET);
    asm.ret();
    Stub(start)
}

/// The subroutine that ends what `arm_float_stub` began. Uses x8..x11 and leaves NZCV alone: for
/// after `spill_pinned`, with the helper's arguments in x0..x7.
fn disarm_float(asm: &mut Asm) -> u64 {
    let (flags, raised, temp, mxcsr) = (8, 9, 10, 11);
    let start = asm.here();
    asm.mrs_fpsr(flags);
    exception_flags(asm, raised, flags, temp);
    asm.ldr_w(mxcsr, CPU, MXCSR_OFFSET);
    asm.orr(mxcsr, mxcsr, raised, false);
    asm.str_w(mxcsr, CPU, MXCSR_OFFSET);
    asm.ldr(temp, CPU, HOST_FPCR_OFFSET);
    asm.msr_fpcr(temp);
    asm.strb(a64::XZR, CPU, HOST_FLOAT_ARMED_OFFSET);
    asm.ret();
    start
}

/// Calls `disarm_float` if there is anything to disarm. Clobbers x30 and x8..x11.
fn call_if_armed(asm: &mut Asm, disarm: u64) {
    const ARMED: u32 = 8;
    let skip = asm.label();
    asm.ldrb(ARMED, CPU, HOST_FLOAT_ARMED_OFFSET);
    asm.cbz(ARMED, skip, false);
    asm.bl_stub(disarm);
    asm.bind(skip);
}

#[derive(Clone, Copy, PartialEq)]
enum FlagsStub {
    /// `helper_cond(cpu, cc)`: x0 = 1 when x86 condition `cc` (x1, low nibble) holds, else 0.
    Condition,
    /// `helper_materialize_flags(cpu)`: the arithmetic flags into `Cpu::eflags`, `lazy_op` to
    /// `Eflags`.
    Materialize,
}

/// `flags::compute` in machine code for the lazy records a block leaves, HostCompare included, so a
/// condition the host flags no longer hold (a jcc
/// starting a block, one after a memory access, one after `bt`) and the materializing of
/// bt/pushf/adcx cost a few dozen instructions instead of a Rust call: the stub touches only x0,
/// x2..x7 and x16, so the pinned guest registers stay where they are. A record of an unknown size,
/// which no block writes, tail-jumps to `rust`, the `helper_stub` of the same helper, with x0, x1
/// and x30 as the block set them.
/// `the_flag_stubs_match_compute_for_every_record` (below) holds the two to the same answers;
/// change them together.
fn flags_stub(asm: &mut Asm, kind: FlagsStub, rust: Stub) -> Stub {
    const LAZY_OP: u32 = offset_of!(Cpu, lazy_op) as u32;
    const LAZY_SIZE: u32 = offset_of!(Cpu, lazy_size) as u32;
    const LAZY_DST: u32 = offset_of!(Cpu, lazy_dst) as u32;
    const LAZY_SRC: u32 = offset_of!(Cpu, lazy_src) as u32;
    const LAZY_SRC2: u32 = offset_of!(Cpu, lazy_src2) as u32;
    const EFLAGS: u32 = offset_of!(Cpu, eflags) as u32;
    const CONDITION: u32 = 1;
    /// Parity of a nibble, bit n set when n has an even number of ones (x86 PF set).
    const EVEN_PARITY_NIBBLES: u64 = 0x9669;
    const NIBBLE: u64 = 0xf;
    const HIGHEST_BIT: u32 = 63;
    const BYTE_BITS_SHIFT: u32 = 3;
    const WIDEST: u32 = 8;
    let (op, shift, result, source, flags, temp, aligned_result, aligned_source) =
        (2, 3, 4, 5, 6, 7, 16, 0);
    let start = asm.here();
    let (eflags, add, sub, done, fallback) = (
        asm.label(),
        asm.label(),
        asm.label(),
        asm.label(),
        asm.label(),
    );
    asm.ldrb(op, CPU, LAZY_OP);
    asm.cbz(op, eflags, false);
    // shift = 64 - 8 * size aligns the operand's sign bit with bit 63 (a size of 8, or 0 from
    // a record that never set it, shifts by 0 mod 64: `mask` treats anything else as 8 bytes).
    asm.ldrb(shift, CPU, LAZY_SIZE);
    asm.cmp_imm(shift, WIDEST, false);
    asm.b_cond(a64::HI, fallback);
    asm.mov_imm(temp, WIDEST as u64);
    asm.sub(shift, temp, shift, true);
    asm.lsl_imm(shift, shift, BYTE_BITS_SHIFT);
    asm.ldr(result, CPU, LAZY_DST);
    asm.ldr(source, CPU, LAZY_SRC);
    // PF from the low byte of the result, whatever the width.
    asm.lsr_imm(temp, result, 4);
    asm.eor(temp, temp, result, true);
    assert!(asm.and_imm(temp, temp, NIBBLE, true));
    asm.mov_imm(flags, EVEN_PARITY_NIBBLES);
    asm.lsrv(flags, flags, temp, true);
    assert!(asm.and_imm(flags, flags, 1, true));
    asm.lsl_imm(flags, flags, PF.trailing_zeros());
    // ZF and SF from the aligned result.
    asm.lslv(aligned_result, result, shift, true);
    asm.cmp_imm(aligned_result, 0, true);
    asm.cset(temp, a64::EQ);
    asm.bfi(flags, temp, ZF.trailing_zeros(), 1, true);
    asm.lsr_imm(temp, aligned_result, HIGHEST_BIT);
    asm.bfi(flags, temp, SF.trailing_zeros(), 1, true);
    let szp_only = done;
    asm.cmp_imm(op, LazyFlagsOp::Logic as u32, false);
    asm.b_cond(a64::EQ, szp_only);
    asm.cmp_imm(op, LazyFlagsOp::Add as u32, false);
    asm.b_cond(a64::EQ, add);
    asm.cmp_imm(op, LazyFlagsOp::Sub as u32, false);
    asm.b_cond(a64::EQ, sub);
    let (inc, dec, adc, sbb) = (asm.label(), asm.label(), asm.label(), asm.label());
    asm.cmp_imm(op, LazyFlagsOp::Adc as u32, false);
    asm.b_cond(a64::EQ, adc);
    asm.cmp_imm(op, LazyFlagsOp::Sbb as u32, false);
    asm.b_cond(a64::EQ, sbb);
    asm.cmp_imm(op, LazyFlagsOp::Inc as u32, false);
    asm.b_cond(a64::EQ, inc);
    asm.cmp_imm(op, LazyFlagsOp::Dec as u32, false);
    asm.b_cond(a64::EQ, dec);
    let host_compare = asm.label();
    asm.cmp_imm(op, LazyFlagsOp::HostCompare as u32, false);
    asm.b_cond(a64::EQ, host_compare);
    asm.cmp_imm(op, LazyFlagsOp::SzpCfOf as u32, false);
    asm.b_cond(a64::NE, fallback);
    // SzpCfOf: CF and OF are bits 0 and 1 of `lazy_src`, AF clear.
    asm.bfi(flags, source, CF.trailing_zeros(), 1, true);
    asm.lsr_imm(temp, source, 1);
    asm.bfi(flags, temp, OF.trailing_zeros(), 1, true);
    asm.b(done);
    asm.bind(host_compare);
    asm.ubfx(temp, result, HOST_COMPARE_UNORDERED_BIT, 1, true);
    asm.ubfx(op, result, HOST_COMPARE_LESS_BIT, 1, true);
    asm.orr(op, op, temp, true);
    asm.ubfx(source, result, HOST_COMPARE_EQUAL_BIT, 1, true);
    asm.orr(source, source, temp, true);
    asm.lsl_imm(flags, temp, PF.trailing_zeros());
    asm.bfi(flags, op, CF.trailing_zeros(), 1, true);
    asm.bfi(flags, source, ZF.trailing_zeros(), 1, true);
    asm.b(done);
    // Add, Adc, Sub, Sbb, Inc and Dec: `a` (the first operand) is recovered from the result and `b`; the
    // carry is an unsigned compare of the aligned values, OF the sign of the aligned operands'
    // agreement, AF bit 4 of a ^ b ^ result. Inc and Dec are Add and Sub of 1 that keep CF,
    // which rides in bit 0 of `lazy_src`. Adc and Sbb have a carry-in in bit 0 of `lazy_src2`,
    // which waits in `op`.
    for (entry, adding, keeps_carry, carry_in) in [
        (add, true, false, false),
        (sub, false, false, false),
        (adc, true, false, true),
        (sbb, false, false, true),
        (inc, true, true, false),
        (dec, false, true, false),
    ] {
        asm.bind(entry);
        if keeps_carry {
            asm.bfi(flags, source, CF.trailing_zeros(), 1, true);
            asm.mov_imm(source, 1);
        }
        asm.lslv(aligned_source, source, shift, true);
        // AF: (a ^ b ^ result) & AF, with a = result -+ b (bit 4 needs no masking).
        if adding {
            asm.sub(temp, result, source, true);
        } else {
            asm.add(temp, result, source, true);
        }
        if carry_in {
            asm.ldr(op, CPU, LAZY_SRC2);
            assert!(asm.and_imm(op, op, 1, true));
            if adding {
                asm.sub(temp, temp, op, true);
            } else {
                asm.add(temp, temp, op, true);
            }
            asm.lslv(op, op, shift, true);
        }
        asm.eor(temp, temp, source, true);
        asm.eor(temp, temp, result, true);
        asm.lsr_imm(temp, temp, AF.trailing_zeros());
        asm.bfi(flags, temp, AF.trailing_zeros(), 1, true);
        // `a` aligned: result - b for an add, result + b for a subtraction (wrapping, like the
        // operation itself at this width).
        if adding {
            asm.sub(temp, aligned_result, aligned_source, true);
        } else {
            asm.add(temp, aligned_result, aligned_source, true);
        }
        if carry_in {
            if adding {
                asm.sub(temp, temp, op, true);
            } else {
                asm.add(temp, temp, op, true);
            }
            asm.lsrv(op, op, shift, true);
        }
        if !keeps_carry {
            // Add: carry when result < b. Sub: borrow when a < b.
            if adding {
                asm.cmp(aligned_result, aligned_source, true);
            } else {
                asm.cmp(temp, aligned_source, true);
            }
            if carry_in {
                // With a carry in, equal operands carry too.
                asm.cset(source, a64::EQ);
                asm.and(source, source, op, true);
            }
            asm.cset(op, a64::CC);
            if carry_in {
                asm.orr(op, op, source, true);
            }
            asm.bfi(flags, op, CF.trailing_zeros(), 1, true);
        }
        // OF: add when a and b agree in sign and the result does not; sub when a and b differ
        // and the result differs from a.
        if adding {
            asm.eor(op, aligned_result, temp, true);
            asm.eor(source, aligned_result, aligned_source, true);
        } else {
            asm.eor(op, temp, aligned_source, true);
            asm.eor(source, temp, aligned_result, true);
        }
        asm.and(op, op, source, true);
        asm.lsr_imm(op, op, HIGHEST_BIT);
        asm.bfi(flags, op, OF.trailing_zeros(), 1, true);
        asm.b(done);
    }
    asm.bind(eflags);
    asm.ldr(flags, CPU, EFLAGS);
    if kind == FlagsStub::Materialize {
        // Already materialized.
        asm.ret();
    } else {
        asm.mov_imm(temp, ARITH);
        asm.and(flags, flags, temp, true);
    }
    asm.bind(done);
    match kind {
        FlagsStub::Materialize => {
            asm.ldr(temp, CPU, EFLAGS);
            asm.mov_imm(op, !ARITH | RESERVED_ONE);
            asm.and(temp, temp, op, true);
            asm.orr(temp, temp, flags, true);
            asm.mov_imm(op, RESERVED_ONE);
            asm.orr(temp, temp, op, true);
            asm.str(temp, CPU, EFLAGS);
            asm.strb(a64::XZR, CPU, LAZY_OP);
            asm.ret();
        }
        FlagsStub::Condition => {
            // Bit n of `table` is whether condition pair n (O, B, E, BE, S, P, L, LE) holds;
            // the low bit of `cc` negates it.
            let (table, bit) = (op, temp);
            asm.lsr_imm(table, flags, OF.trailing_zeros());
            assert!(asm.and_imm(table, table, 1, true));
            asm.bfi(table, flags, 1, 1, true);
            asm.lsr_imm(bit, flags, ZF.trailing_zeros());
            asm.bfi(table, bit, 2, 1, true);
            asm.orr(bit, bit, flags, true);
            asm.bfi(table, bit, 3, 1, true);
            asm.lsr_imm(bit, flags, SF.trailing_zeros());
            asm.bfi(table, bit, 4, 1, true);
            asm.lsr_imm(source, flags, PF.trailing_zeros());
            asm.bfi(table, source, 5, 1, true);
            asm.lsr_imm(source, flags, OF.trailing_zeros());
            asm.eor(bit, bit, source, true);
            asm.bfi(table, bit, 6, 1, true);
            asm.lsr_imm(source, flags, ZF.trailing_zeros());
            asm.orr(bit, bit, source, true);
            asm.bfi(table, bit, 7, 1, true);
            asm.ubfx(bit, CONDITION, 1, 3, true);
            asm.lsrv(table, table, bit, true);
            asm.eor(table, table, CONDITION, true);
            assert!(asm.and_imm(0, table, 1, true));
            asm.ret();
        }
    }
    asm.bind(fallback);
    // Two of the branches here come after x0 (`aligned_source`) may have been in use.
    asm.mov(0, CPU);
    asm.b_abs(rust.address());
    Stub(start)
}

/// The CF (0 or 1) of the flag record in `Cpu`, whatever its kind, in `STUB_SCRATCH_SLOT`. Keeps
/// NZCV and every register but the link register (its own scratch waits in the memory thunks' frame
/// slots, which are free: a thunk never runs block code), so `Gen::flush_flags` can call it
/// between any two instructions, with a translation in x7 or x16 (`emit::TRANSLATION_HOSTS`). The
/// formulas are `flags::compute`'s, on operands aligned to bit 63;
/// `the_carry_stub_matches_compute_for_every_record` holds the two to the same answers.
fn record_carry_stub(asm: &mut Asm) -> Stub {
    const LAZY_OP: u32 = offset_of!(Cpu, lazy_op) as u32;
    const LAZY_SIZE: u32 = offset_of!(Cpu, lazy_size) as u32;
    const LAZY_DST: u32 = offset_of!(Cpu, lazy_dst) as u32;
    const LAZY_SRC: u32 = offset_of!(Cpu, lazy_src) as u32;
    const LAZY_SRC2: u32 = offset_of!(Cpu, lazy_src2) as u32;
    const EFLAGS: u32 = offset_of!(Cpu, eflags) as u32;
    /// Set in the discriminants of the kinds without a carry-in (Add, Sub), clear in Adc and Sbb.
    const NO_CARRY_IN_BIT: u32 = 0;
    const _: () = assert!(
        LazyFlagsOp::Add as u32 & 1 == 1
            && LazyFlagsOp::Sub as u32 & 1 == 1
            && LazyFlagsOp::Adc as u32 & 1 == 0
            && LazyFlagsOp::Sbb as u32 & 1 == 0
    );
    const _: () = assert!(CF == 1 && SZP_CF_OF_SRC_CF_BIT == 0);
    let (op, result, temp, source) = (0, 1, 2, 3);
    let start = asm.here();
    let (kept, eflags, logic, host_compare, adding, compare, done) = (
        asm.label(),
        asm.label(),
        asm.label(),
        asm.label(),
        asm.label(),
        asm.label(),
        asm.label(),
    );
    asm.stp_off(op, result, a64::SP, THUNK_X0_X1);
    asm.stp_off(temp, source, a64::SP, THUNK_VALUE_EXTRA);
    asm.mrs_nzcv(op);
    asm.str(op, a64::SP, THUNK_NZCV_SLOT);
    asm.ldrb(op, CPU, LAZY_OP);
    asm.ldr(source, CPU, LAZY_SRC);
    asm.cbz(op, eflags, false);
    asm.cmp_imm(op, LazyFlagsOp::Logic as u32, false);
    asm.b_cond(a64::EQ, logic);
    asm.cmp_imm(op, LazyFlagsOp::HostCompare as u32, false);
    asm.b_cond(a64::EQ, host_compare);
    asm.cmp_imm(op, LazyFlagsOp::Logic as u32, false);
    asm.b_cond(a64::HI, kept);
    asm.ldr(result, CPU, LAZY_DST);
    asm.cmp_imm(op, LazyFlagsOp::Sub as u32, false);
    asm.b_cond(a64::CC, adding);
    // The first operand of a subtraction, result + source + borrow-in, takes the result's place.
    asm.add(result, result, source, true);
    asm.tbnz(op, NO_CARRY_IN_BIT, compare);
    asm.ldr(temp, CPU, LAZY_SRC2);
    assert!(asm.and_imm(temp, temp, 1, true));
    asm.add(result, result, temp, true);
    asm.bind(adding);
    asm.bind(compare);
    asm.ldrb(temp, CPU, LAZY_SIZE);
    // -8 * size is 64 - 8 * size to a 64-bit shift.
    asm.lsl_imm(temp, temp, 3);
    asm.sub(temp, a64::XZR, temp, true);
    asm.lslv(result, result, temp, true);
    asm.lslv(source, source, temp, true);
    asm.cmp(result, source, true);
    asm.cset(source, a64::CC);
    asm.tbnz(op, NO_CARRY_IN_BIT, done);
    asm.ldr(temp, CPU, LAZY_SRC2);
    asm.tbz(temp, 0, done);
    // With a carry in, equal operands carry too.
    asm.cset(source, a64::LS);
    asm.b(done);
    asm.bind(logic);
    asm.mov_imm(source, 0);
    asm.b(done);
    asm.bind(host_compare);
    asm.ldr(result, CPU, LAZY_DST);
    asm.ubfx(source, result, HOST_COMPARE_LESS_BIT, 1, true);
    asm.ubfx(result, result, HOST_COMPARE_UNORDERED_BIT, 1, true);
    asm.orr(source, source, result, true);
    asm.b(done);
    asm.bind(eflags);
    asm.ldr(source, CPU, EFLAGS);
    // Inc, Dec and SzpCfOf keep CF in bit 0 of their source.
    asm.bind(kept);
    assert!(asm.and_imm(source, source, CF, true));
    asm.bind(done);
    asm.str(source, a64::SP, STUB_SCRATCH_SLOT);
    asm.ldr(op, a64::SP, THUNK_NZCV_SLOT);
    asm.msr_nzcv(op);
    asm.ldp_off(op, result, a64::SP, THUNK_X0_X1);
    asm.ldp_off(temp, source, a64::SP, THUNK_VALUE_EXTRA);
    asm.ret();
    Stub(start)
}

/// `materialize` (`FlagsStub::Materialize`), but changing no register other than the link register
/// and leaving NZCV alone, so that `Gen::flush_flags` can call it between any two instructions. x7
/// and x16 in particular: they hold translations (`emit::TRANSLATION_HOSTS`), and a `bl_leaf`
/// does not make the generator forget them.
fn record_eflags_stub(asm: &mut Asm, materialize: Stub) -> Stub {
    const LAZY_OP: u32 = offset_of!(Cpu, lazy_op) as u32;
    /// Free once they are saved.
    const OP: u32 = 0;
    const NZCV: u32 = 0;
    const PAIRS: [(u32, u32); 3] = [(0, 2), (3, 4), (5, 6)];
    const LAST_PAIR: i32 = EFLAGS_STUB_SLOTS + 16 * PAIRS.len() as i32;
    let slot = |index: usize| EFLAGS_STUB_SLOTS + 16 * index as i32;
    let start = asm.here();
    let done = asm.label();
    asm.stp_off(PAIRS[0].0, PAIRS[0].1, a64::SP, slot(0));
    asm.ldrb(OP, CPU, LAZY_OP);
    asm.cbz(OP, done, false);
    for (index, (first, second)) in PAIRS.into_iter().enumerate().skip(1) {
        asm.stp_off(first, second, a64::SP, slot(index));
    }
    asm.mrs_nzcv(NZCV);
    asm.stp_off(7, NZCV, a64::SP, LAST_PAIR);
    asm.stp_off(LINK_REGISTER, CALL_TARGET, a64::SP, LAST_PAIR + 16);
    asm.mov(0, CPU);
    asm.bl_leaf(materialize.address());
    asm.ldp_off(LINK_REGISTER, CALL_TARGET, a64::SP, LAST_PAIR + 16);
    asm.ldp_off(7, NZCV, a64::SP, LAST_PAIR);
    asm.msr_nzcv(NZCV);
    for (index, (first, second)) in PAIRS.into_iter().enumerate().skip(1) {
        asm.ldp_off(first, second, a64::SP, slot(index));
    }
    asm.bind(done);
    asm.ldp_off(PAIRS[0].0, PAIRS[0].1, a64::SP, slot(0));
    asm.ret();
    Stub(start)
}

/// Operand sizes of the memory thunks, indexed by `Gen::size_index`.
const SIZES: [u8; 4] = [1, 2, 4, 8];

/// A stub that calls a Rust helper with the block's x0..x7 as arguments, so a block reaches it
/// with a one-instruction `bl` instead of materializing a 64-bit address, and spills and reloads
/// the pinned guest registers around it (see `Stub`). The return address waits in
/// `STUB_RETURN_SLOT`. With `disarm` (`disarm_float`) the block has to arm the host's floating
/// point again after the call; without it the helper is one that `arm_float_stub` names.
fn helper_stub(asm: &mut Asm, helper: u64, disarm: Option<u64>, direct: bool) -> Stub {
    let start = asm.here();
    asm.str(LINK_REGISTER, a64::SP, STUB_RETURN_SLOT);
    spill_pinned(asm);
    if let Some(disarm) = disarm {
        call_if_armed(asm, disarm);
    }
    asm.mov_imm(CALL_TARGET, helper);
    call_host(asm, direct);
    reload_pinned(asm);
    asm.ldr(LINK_REGISTER, a64::SP, STUB_RETURN_SLOT);
    asm.ret();
    Stub(start)
}

/// `helper_exec_pair(cpu, pair, page_base)`: the pair holds the instruction's page offset, and the
/// helper needs the page base to turn it into its `rip` (see `PAGE_BASE`).
fn exec_stub(asm: &mut Asm, disarm: u64, direct: bool) -> Stub {
    const PAIR_ARGUMENT: u32 = 1;
    const PAGE_BASE_ARGUMENT: u32 = 2;
    let start = asm.here();
    asm.mov(PAGE_BASE_ARGUMENT, PAGE_BASE);
    if direct {
        // The block's `adr` made it.
        flip_bias(asm, PAIR_ARGUMENT);
    }
    let call = helper_stub(
        asm,
        helpers::helper_exec_pair as *const () as usize as u64,
        Some(disarm),
        direct,
    );
    debug_assert_eq!(call.address(), start + if direct { 8 } else { 4 });
    Stub(start)
}

#[derive(Clone, Copy)]
enum Access {
    Load { size: u8, signed: bool },
    LoadStack { size: u8 },
    Store { size: u8 },
    StoreStack { size: u8 },
}

/// The out-of-line half of an inline memory access, shared by every block: what a block's slow
/// path does is `adr x16, info; bl thunk; mov dst, x16; b resume`, where `info` is the
/// instruction's `[page offset, block index]` pair next to the block (the thunk adds `PAGE_BASE`
/// to get the rip). The thunk calls the Rust helper with the address in x2 (and the value in
/// `VALUE` for stores), preserving the host flags, x0, x1, the address, `VALUE` and `SAVED_EXTRA`
/// across the call (what the generators may keep across any memory access), and returns to the
/// block with the loaded value in x16. If the helper reports an exception the thunk leaves the
/// block through `exit_fail` instead, with the status and the instruction's index.
///
/// A page that shares its TLB slot with the one that has the slot's data entry is found here
/// first (`displaced_access`), without a call.
///
/// The host's floating point is disarmed for the helper, which may run a device, and armed again
/// for the block if it was, since the block's code after a memory access goes on assuming it.
fn thunk(
    asm: &mut Asm,
    access: Access,
    exit_fail: u64,
    arm_float: Stub,
    disarm: u64,
    direct: bool,
) -> Stub {
    const LOAD_STATUS: u32 = 1;
    /// Free from the store of the return address to its reload.
    const TEMPORARY: u32 = LINK_REGISTER;
    let start = asm.here();
    if !direct {
        displaced_access(asm, access);
    }
    asm.str(LINK_REGISTER, a64::SP, STUB_RETURN_SLOT);
    asm.mrs_nzcv(TEMPORARY);
    asm.stp_off(ADDRESS, TEMPORARY, a64::SP, THUNK_ADDRESS_SLOT as i32);
    asm.stp_off(0, 1, a64::SP, THUNK_X0_X1);
    asm.stp_off(VALUE, SAVED_EXTRA, a64::SP, THUNK_VALUE_EXTRA);
    asm.str(SLOW_INFO, a64::SP, THUNK_INFO_SLOT);
    // Tell the clock where in the block this access is (`Cpu::slow_access_insn`, index + 1);
    // the helper clears it.
    asm.ldr(TEMPORARY, SLOW_INFO, 8);
    asm.add_imm(TEMPORARY, TEMPORARY, 1, true);
    asm.str(TEMPORARY, CPU, offset_of!(Cpu, slow_access_insn) as u32);
    asm.ldrb(TEMPORARY, CPU, HOST_FLOAT_ARMED_OFFSET);
    asm.str(TEMPORARY, a64::SP, THUNK_ARMED_SLOT);
    let fail = asm.label();
    let (helper, size, is_load) = match access {
        Access::Load { size, .. } => (
            helpers::helper_load as *const () as usize as u64,
            size,
            true,
        ),
        Access::LoadStack { size } => (
            helpers::helper_load_stack as *const () as usize as u64,
            size,
            true,
        ),
        Access::Store { size } => (
            helpers::helper_store as *const () as usize as u64,
            size,
            false,
        ),
        Access::StoreStack { size } => (
            helpers::helper_store_stack as *const () as usize as u64,
            size,
            false,
        ),
    };
    #[cfg(host_mmu)]
    let direct_helper = direct.then(|| direct_helper(access));
    #[cfg(not(host_mmu))]
    let direct_helper: Option<u64> = None;
    if let Some(helper) = direct_helper {
        // direct_load(cpu, address, out, rip) or direct_store(cpu, address, value, rip) -> status
        const _: () = assert!(ADDRESS == 2);
        asm.mov(1, ADDRESS);
        if is_load {
            #[cfg(host_mmu)]
            asm.add_imm(2, a64::SP, DIRECT_LOAD_SLOT, true);
            flip_bias(asm, 2);
        } else {
            asm.mov(2, VALUE);
        }
        asm.ldr(3, SLOW_INFO, 0);
        asm.add(3, 3, PAGE_BASE, true);
        asm.mov(0, CPU);
        spill_pinned(asm);
        call_if_armed(asm, disarm);
        asm.mov_imm(CALL_TARGET, helper);
        call_host(asm, direct);
        reload_pinned(asm);
        asm.cbnz(0, fail, true);
        #[cfg(host_mmu)]
        if is_load {
            asm.ldr(0, a64::SP, DIRECT_LOAD_SLOT);
            extend_result(asm, access, 0);
        }
    } else if is_load {
        // helper_load(cpu, address, size, rip) -> (value in x0, status in x1)
        asm.mov(1, ADDRESS);
        asm.mov(0, CPU);
        asm.mov_imm(2, size as u64);
        asm.ldr(3, SLOW_INFO, 0);
        asm.add(3, 3, PAGE_BASE, true);
        spill_pinned(asm);
        call_if_armed(asm, disarm);
        asm.mov_imm(CALL_TARGET, helper);
        asm.blr(CALL_TARGET);
        // Before the status check: the fail path's exit stub stores them again, and the call
        // clobbered the caller-saved ones.
        reload_pinned(asm);
        asm.cbnz(LOAD_STATUS, fail, true);
        extend_result(asm, access, 0);
    } else {
        // helper_store(cpu, address, size, value, rip) -> status
        asm.mov(3, VALUE);
        asm.mov(1, ADDRESS);
        asm.mov_imm(2, size as u64);
        asm.ldr(4, SLOW_INFO, 0);
        asm.add(4, 4, PAGE_BASE, true);
        asm.mov(0, CPU);
        spill_pinned(asm);
        call_if_armed(asm, disarm);
        asm.mov_imm(CALL_TARGET, helper);
        asm.blr(CALL_TARGET);
        reload_pinned(asm);
        asm.cbnz(0, fail, true);
    }
    // Before the registers below come back, which it uses; a loaded value in x16 it leaves alone.
    let stays_disarmed = asm.label();
    asm.ldr(TEMPORARY, a64::SP, THUNK_ARMED_SLOT);
    asm.cbz(TEMPORARY, stays_disarmed, false);
    asm.bl_stub(arm_float.address());
    asm.bind(stays_disarmed);
    asm.ldp_off(ADDRESS, TEMPORARY, a64::SP, THUNK_ADDRESS_SLOT as i32);
    asm.msr_nzcv(TEMPORARY);
    asm.ldp_off(0, 1, a64::SP, THUNK_X0_X1);
    asm.ldp_off(VALUE, SAVED_EXTRA, a64::SP, THUNK_VALUE_EXTRA);
    asm.ldr(LINK_REGISTER, a64::SP, STUB_RETURN_SLOT);
    asm.ret();
    asm.bind(fail);
    if is_load && !direct {
        // `exit_fail` wants the status in x0.
        asm.mov(0, LOAD_STATUS);
    }
    asm.ldr(1, a64::SP, THUNK_INFO_SLOT);
    asm.ldr(1, 1, 8);
    asm.b_abs(exit_fail);
    Stub(start)
}

/// The loaded value in `from` as the thunk returns it.
fn extend_result(asm: &mut Asm, access: Access, from: u32) {
    match access {
        Access::Load {
            size: 1,
            signed: true,
        } => asm.sxtb(SLOW_RESULT, from, true),
        Access::Load {
            size: 2,
            signed: true,
        } => asm.sxth(SLOW_RESULT, from, true),
        Access::Load { signed: true, .. } => asm.sxtw(SLOW_RESULT, from),
        _ => asm.mov(SLOW_RESULT, from),
    }
}

/// Makes a thunk's access through the slot's displaced entry (`TLB_DISPLACED_OFFSET`) and returns
/// to the block, or falls through with every register but the three scratch ones as it was. The
/// rules are the inline probe's (`Gen::probe_page`): any rights bit stops a store. Every
/// `TLB_DISPLACED_HITS_PER_SWAP`th hit falls through too, for `Cpu::displaced_hit` to swap the
/// entries. The thunks do not know whether the block orders its
/// accesses, so these always are (`ldar`, `stlr`), which wants them aligned.
fn displaced_access(asm: &mut Asm, access: Access) {
    let (tag, addend, scratch) = (SCRATCH_A, SCRATCH_B, SCRATCH_C);
    let (size, stores) = match access {
        Access::Load { size, .. } => (size, false),
        Access::LoadStack { size } => (size, false),
        Access::Store { size } => (size, true),
        Access::StoreStack { size } => (size, true),
    };
    let miss = asm.label();
    load_displaced_entry(asm, tag, addend, ADDRESS);
    // An aligned access is all in one page, so its start is enough.
    if stores {
        let encodable = asm.and_imm(scratch, ADDRESS, !PAGE_OFFSET_MASK, true);
        assert!(encodable);
        asm.eor(tag, tag, scratch, true);
    } else {
        asm.eor(tag, tag, ADDRESS, true);
        asm.lsr_imm(tag, tag, PAGE_SHIFT);
    }
    asm.cbnz(tag, miss, true);
    if size > 1 {
        let encodable = asm.and_imm(scratch, ADDRESS, size as u64 - 1, true);
        assert!(encodable);
        asm.cbnz(scratch, miss, true);
    }
    count_displaced_hit(asm, scratch, miss);
    asm.add(addend, addend, ADDRESS, true);
    if stores {
        asm.stlr(VALUE, addend, size);
    } else {
        asm.ldar(scratch, addend, size);
        extend_result(asm, access, scratch);
    }
    asm.ret();
    asm.bind(miss);
}

/// `tag` and `addend` = the displaced entry of the slot of the address in `address`, which may be
/// `tag`.
fn load_displaced_entry(asm: &mut Asm, tag: u32, addend: u32, address: u32) {
    const TLB_ENTRY_SHIFT: u32 = core::mem::size_of::<TlbEntry>().trailing_zeros();
    const DISPLACED_PAGES: u32 = (TLB_DISPLACED_OFFSET >> 12) as u32;
    const _: () = assert!(TLB_DISPLACED_OFFSET.is_multiple_of(1 << 12) && DISPLACED_PAGES < 4096);
    asm.ubfx(
        tag,
        address,
        PAGE_SHIFT,
        TLB_ENTRIES_PER_MODE.trailing_zeros(),
        true,
    );
    asm.add_lsl(tag, TLB_BASE, tag, TLB_ENTRY_SHIFT);
    asm.add_imm_lsl12(tag, tag, DISPLACED_PAGES);
    asm.ldp_off(tag, addend, tag, 0);
}

/// Branches to `swap`, for Rust to swap the slot's entries, when this hit is the
/// `TLB_DISPLACED_HITS_PER_SWAP`th.
fn count_displaced_hit(asm: &mut Asm, scratch: u32, swap: a64::Label) {
    const HITS_LEFT: u32 = offset_of!(Cpu, tlb_displaced_hits_left) as u32;
    asm.ldr(scratch, CPU, HITS_LEFT);
    asm.sub_imm(scratch, scratch, 1, true);
    asm.cbz(scratch, swap, true);
    asm.str(scratch, CPU, HITS_LEFT);
}

/// The lookup of `Gen::probe_page` in the slot's displaced entry, for a probe that missed the
/// other one. In: the address whose slot it is in `SCRATCH_A`, and in `SCRATCH_C` the one the tag
/// must name the page of, a multiple of `alignment`. Out: zero in `SCRATCH_C` and the addend in
/// `SCRATCH_B`, or anything else in `SCRATCH_C`. Touches nothing but these and the link register.
///
/// Unlike a hit, a swap that is due is a miss: the accesses then go through a thunk or the
/// interpreter, which reach `Cpu::displaced_hit`.
fn displaced_probe(asm: &mut Asm, stores: bool, alignment: u64) -> Stub {
    let (tag, addend, page) = (SCRATCH_A, SCRATCH_B, SCRATCH_C);
    let compared_bits = !PAGE_OFFSET_MASK | (alignment - 1);
    let start = asm.here();
    let (miss, swap) = (asm.label(), asm.label());
    load_displaced_entry(asm, tag, addend, tag);
    // A read ignores the tag's rights bits, a write wants them clear.
    if stores {
        assert!(asm.and_imm(page, page, compared_bits, true));
        asm.eor(page, tag, page, true);
    } else {
        asm.eor(page, tag, page, true);
        assert!(asm.and_imm(page, page, compared_bits, true));
    }
    asm.cbnz(page, miss, true);
    count_displaced_hit(asm, tag, swap);
    asm.bind(miss);
    asm.ret();
    asm.bind(swap);
    asm.mov_imm(page, 1);
    asm.ret();
    Stub(start)
}

/// Where a probe of the stack entry (`Gen::probe_stack_entry`) goes that missed: looks for the
/// range in the slot's data and displaced entries, and copies one that lets stores through to the
/// stack entry, for the next. In: the range's start in `SCRATCH_A` and its last access's in
/// `SCRATCH_C`, both multiples of `alignment` or neither. Out: as `displaced_probe`, and it touches
/// no more than that either.
fn stack_refill(asm: &mut Asm, stores: bool, alignment: u64) -> Stub {
    const STACK_ENTRY: i32 = -(core::mem::size_of::<TlbEntry>() as i32);
    const TLB_ENTRY_SHIFT: u32 = core::mem::size_of::<TlbEntry>().trailing_zeros();
    const SLOT_BITS: u32 = TLB_ENTRIES_PER_MODE.trailing_zeros();
    let (tag, addend, page) = (SCRATCH_A, SCRATCH_B, SCRATCH_C);
    let start = asm.here();
    let (miss, copy, hit) = (asm.label(), asm.label(), asm.label());
    // In two pages.
    asm.eor(tag, tag, page, true);
    asm.lsr_imm(tag, tag, PAGE_SHIFT);
    asm.cbnz(tag, miss, true);
    if alignment > 1 {
        assert!(asm.and_imm(tag, page, alignment - 1, true));
        asm.cbnz(tag, miss, true);
    }
    // The page's number from here on.
    asm.lsr_imm(page, page, PAGE_SHIFT);
    asm.ubfx(tag, page, 0, SLOT_BITS, true);
    asm.add_lsl(tag, TLB_BASE, tag, TLB_ENTRY_SHIFT);
    asm.ldp_off(tag, addend, tag, 0);
    asm.eor_lsl(tag, tag, page, PAGE_SHIFT);
    asm.cbz(tag, copy, true);
    if !stores {
        // Rights bits alone do not stop a load, but such an entry is not for the stack's.
        asm.lsr_imm(tag, tag, PAGE_SHIFT);
        asm.cbz(tag, hit, true);
    }
    asm.lsl_imm(tag, page, PAGE_SHIFT);
    load_displaced_entry(asm, tag, addend, tag);
    asm.eor_lsl(tag, tag, page, PAGE_SHIFT);
    asm.cbz(tag, copy, true);
    if !stores {
        asm.lsr_imm(tag, tag, PAGE_SHIFT);
        asm.cbnz(tag, miss, true);
        count_displaced_hit(asm, tag, miss);
        asm.b(hit);
    }
    asm.bind(miss);
    asm.mov_imm(page, 1);
    asm.ret();
    asm.bind(copy);
    asm.stp_off(page, addend, TLB_BASE, STACK_ENTRY);
    asm.bind(hit);
    asm.mov(page, a64::XZR);
    asm.ret();
    Stub(start)
}

/// Registers of the chain stub's calling convention (see `Gen::chain_exit`): the block
/// has paid `ICOUNT`, and x1 holds the guest rip to continue at.
const CHAIN_RIP: u32 = 1;

/// One more of `kind` in `Cpu::jit_transitions` (`jit::transitions`), with the `jit-stats`
/// feature; nothing without. Uses x16 and x30 and leaves NZCV alone, so it fits between any two
/// instructions' worth of block code (x30 is `emit::FLUSH_SCRATCH`, free outside a flush) and
/// anywhere in the chain stub, which uses x0..x7 and is entered with a `b`.
pub(super) fn count_transition(asm: &mut Asm, kind: Transition) {
    const COUNTER_ADDRESS: u32 = CALL_TARGET;
    const COUNTER: u32 = FLUSH_SCRATCH;
    if let Some(offset) = transitions::counter_offset(kind) {
        // `jit_transitions` is the last field of `Cpu`, past an `ldr` offset's reach.
        asm.mov_imm(COUNTER_ADDRESS, offset as u64);
        asm.add(COUNTER_ADDRESS, CPU, COUNTER_ADDRESS, true);
        asm.ldr(COUNTER, COUNTER_ADDRESS, 0);
        asm.add_imm(COUNTER, COUNTER, 1, true);
        asm.str(COUNTER, COUNTER_ADDRESS, 0);
    }
}

/// Block-to-block transfer, the equivalent of QEMU's `lookup_and_goto_ptr`. Entered with
/// `ICOUNT` as just paid by the block (already charged for the first instruction of the
/// successor, as `Cpu::run` does before `step_block`) and `x1` = the guest rip to continue at.
///
/// It jumps straight into the successor block when all of these hold, and otherwise leaves for
/// the run loop with `Cpu::rip` set, which then takes the normal path (event servicing,
/// interrupts, page walk, translation):
/// - `icount` has not reached `Cpu::next_event`, so the device tick and interrupt check the loop
///   does at block boundaries are not starved (`ICOUNT`'s sign, with the next one);
/// - `block_exit_requested` is clear: a store of the block just left (for example the push of a
///   `call`) hit a page holding translated code, and the successor may be stale;
/// - the exec TLB (the half `TLB_BASE` selects) has the page, so the
///   physical address is known without a walk and permissions were already checked;
/// - the jump cache has a block for exactly this rip and physical address, the same key as
///   `Jit::lookup`, and the block was not invalidated since (`Jit::valid`). A block that straddles
///   its page's end needs the next page checked too (`enter_straddler`).
///
/// The miss path gives back the successor's pre-charge: the loop adds it again.
fn chain_stub(asm: &mut Asm, exit_ok: u64) -> u64 {
    const TLB_SLOT_MASK: u64 = (TLB_ENTRIES_PER_MODE - 1) as u64;
    const TLB_ENTRY_SHIFT: u32 = core::mem::size_of::<TlbEntry>().trailing_zeros();
    // `jump_cache_hash` in `native.rs`: rip ^ (rip >> bits), masked.
    const JUMP_HASH_FOLD_SHIFT: u32 = JUMP_CACHE_BITS as u32;
    let (entry, page, tag, phys, slot, key) = (2, 3, 4, 5, 2, 4);
    let (miss, other_block) = (asm.label(), asm.label());
    let start = asm.here();
    asm.branch_if_bit_clear(ICOUNT, ICOUNT_SIGN_BIT, miss);
    asm.lsr_imm(entry, CHAIN_RIP, PAGE_SHIFT);
    assert!(asm.and_imm(entry, entry, TLB_SLOT_MASK, true));
    asm.add_lsl(entry, TLB_BASE, entry, TLB_ENTRY_SHIFT);
    asm.add_imm_lsl12(entry, entry, TLB_EXEC_PAGES);
    assert!(asm.and_imm(page, CHAIN_RIP, !PAGE_OFFSET_MASK, true));
    asm.ldr(tag, entry, offset_of!(TlbEntry, tag) as u32);
    asm.cmp(page, tag, true);
    asm.b_cond(a64::NE, miss);
    // phys = rip + addend - ram_base, with the vCPU's code tag ORed in (`Cpu::chain_phys_bias`)
    asm.ldr(phys, entry, offset_of!(TlbEntry, addend) as u32);
    asm.add(phys, phys, CHAIN_RIP, true);
    asm.ldr(tag, CPU, offset_of!(Cpu, chain_phys_bias) as u32);
    asm.sub(phys, phys, tag, true);
    asm.lsr_imm(slot, CHAIN_RIP, JUMP_HASH_FOLD_SHIFT);
    asm.eor(slot, slot, CHAIN_RIP, true);
    assert!(asm.and_imm(slot, slot, jump_cache_mask(), true));
    asm.ldr(key, a64::SP, JUMP_CACHE_SLOT);
    asm.add_lsl(slot, key, slot, JUMP_ENTRY_SHIFT);
    asm.ldr(key, slot, 0);
    asm.cmp(key, CHAIN_RIP, true);
    asm.b_cond(a64::NE, miss);
    asm.ldr(key, slot, JUMP_ENTRY_PHYS_OFFSET);
    asm.cmp(key, phys, true);
    asm.b_cond(a64::NE, other_block);
    asm.ldr(key, slot, JUMP_ENTRY_CODE_OFFSET);
    asm.cbz(key, miss, true);
    // The slot may name a block whose page was written since (`Jit::valid`).
    asm.ldr(phys, slot, JUMP_ENTRY_BLOCK_OFFSET);
    asm.ldr(slot, a64::SP, VALID_SLOT);
    asm.ldr_r(slot, slot, phys, 1, false);
    asm.cbz(slot, miss, false);
    // The successor is entered with its own page as `PAGE_BASE`; `page` still holds it.
    asm.mov(PAGE_BASE, page);
    count_transition(asm, Transition::StubHit);
    asm.br(key);
    asm.bind(miss);
    count_transition(asm, Transition::StubMiss);
    asm.sub_imm(ICOUNT, ICOUNT, 1, true);
    asm.str(CHAIN_RIP, CPU, offset_of!(Cpu, rip) as u32);
    // One instruction retired in the exit code: `step_block` then adds nothing more.
    asm.mov_imm(0, 1 << EXIT_COUNT_SHIFT);
    asm.b_abs(exit_ok);
    asm.bind(other_block);
    enter_straddler(asm, slot, page, key, phys, miss);
    start
}

/// The chain stub's way into a block that straddles the end of its page: with `slot` a jump cache
/// slot for `CHAIN_RIP` whose physical address, in `slot_phys`, is not `phys`, jumps to `miss`
/// unless that is only `STRADDLER_TAG` and the exec TLB still maps the page after `page` where the
/// block was decoded, the checks of `Jit::lookup_straddler`. The second page has to be looked at
/// on every entry: another address space, or a remap, may put another page behind the same first
/// one, and the block's bytes with it.
fn enter_straddler(
    asm: &mut Asm,
    slot: u32,
    page: u32,
    slot_phys: u32,
    phys: u32,
    miss: a64::Label,
) {
    const TLB_SLOT_MASK: u64 = (TLB_ENTRIES_PER_MODE - 1) as u64;
    const TLB_ENTRY_SHIFT: u32 = core::mem::size_of::<TlbEntry>().trailing_zeros();
    const NEXT_PAGE_LSL12: u32 = (PAGE_SIZE >> 12) as u32;
    let (next_page, entry, value, block) = (phys, slot_phys, 6, 7);
    asm.eor(value, slot_phys, phys, true);
    asm.mov_imm(block, STRADDLER_TAG);
    asm.cmp(value, block, true);
    asm.b_cond(a64::NE, miss);
    asm.add_imm_lsl12(next_page, page, NEXT_PAGE_LSL12);
    asm.lsr_imm(entry, next_page, PAGE_SHIFT);
    assert!(asm.and_imm(entry, entry, TLB_SLOT_MASK, true));
    asm.add_lsl(entry, TLB_BASE, entry, TLB_ENTRY_SHIFT);
    asm.add_imm_lsl12(entry, entry, TLB_EXEC_PAGES);
    asm.ldr(value, entry, offset_of!(TlbEntry, tag) as u32);
    asm.cmp(value, next_page, true);
    asm.b_cond(a64::NE, miss);
    asm.ldr(value, entry, offset_of!(TlbEntry, addend) as u32);
    asm.add(value, value, next_page, true);
    asm.ldr(entry, CPU, offset_of!(Cpu, ram_base) as u32);
    asm.sub(value, value, entry, true);
    asm.lsr_imm(value, value, PAGE_SHIFT);
    // The slot has the second page's physical number above the block's index.
    asm.ldr(block, slot, JUMP_ENTRY_BLOCK_OFFSET);
    asm.lsr_imm(entry, block, SLOT_BLOCK_BITS);
    asm.cmp(value, entry, true);
    asm.b_cond(a64::NE, miss);
    assert!(asm.and_imm(block, block, SLOT_BLOCK_MASK, true));
    let code = value;
    asm.ldr(code, slot, JUMP_ENTRY_CODE_OFFSET);
    asm.ldr(slot, a64::SP, VALID_SLOT);
    asm.ldr_r(slot, slot, block, 1, false);
    asm.cbz(slot, miss, false);
    asm.mov(PAGE_BASE, page);
    count_transition(asm, Transition::StubHit);
    asm.br(code);
}

/// The mapping check of a cross-page link (`Gen::fixed_exit`), called with `bl` and x1 = the
/// target rip, x2 = the host address its page had when the block was translated. Returns with the
/// host flags EQ when the exec TLB half the block runs in (the one the chain stub would probe)
/// maps the target's page to that host page, having set `PAGE_BASE` to the target's page for the
/// successor, and NE otherwise, when the block goes through the chain stub instead. A plain
/// subroutine that returns either way, so the return predictor stays balanced; it calls no Rust
/// and touches only x2..x5, so the pinned guest registers stay live across it.
///
/// Comparing host addresses is the same test as the chain stub's physical one (`ram_base` is
/// fixed), one load shorter. The tag check covers everything a TLB fill checked (present,
/// executable at this privilege); a remap or flush of the target page changes or empties the
/// entry, so a link made for another mapping is never taken.
fn cross_page_check(asm: &mut Asm) -> u64 {
    const TLB_SLOT_MASK: u64 = (TLB_ENTRIES_PER_MODE - 1) as u64;
    const TLB_ENTRY_SHIFT: u32 = core::mem::size_of::<TlbEntry>().trailing_zeros();
    const TARGET: u32 = 1;
    const EXPECTED_HOST_PAGE: u32 = 2;
    let (entry, page, value) = (3, 4, 5);
    let start = asm.here();
    let done = asm.label();
    asm.lsr_imm(entry, TARGET, PAGE_SHIFT);
    assert!(asm.and_imm(entry, entry, TLB_SLOT_MASK, true));
    asm.add_lsl(entry, TLB_BASE, entry, TLB_ENTRY_SHIFT);
    asm.add_imm_lsl12(entry, entry, TLB_EXEC_PAGES);
    assert!(asm.and_imm(page, TARGET, !PAGE_OFFSET_MASK, true));
    asm.ldr(value, entry, offset_of!(TlbEntry, tag) as u32);
    asm.cmp(page, value, true);
    asm.b_cond(a64::NE, done);
    asm.ldr(value, entry, offset_of!(TlbEntry, addend) as u32);
    asm.add(value, value, page, true);
    asm.cmp(value, EXPECTED_HOST_PAGE, true);
    asm.b_cond(a64::NE, done);
    // `mov` leaves NZCV alone, so the caller still sees EQ.
    asm.mov(PAGE_BASE, page);
    asm.bind(done);
    asm.ret();
    start
}

/// `addrs` for a `direct_prologue`: what makes `compile_block` generate direct code.
#[cfg(host_mmu)]
pub(crate) fn direct_addrs(prologue: &Prologue, chaining: bool) -> Addrs {
    debug_assert!(prologue.addrs.direct);
    addrs(prologue, chaining)
}

/// The addresses blocks are compiled against. Without `chaining` the chain address is 0 and
/// every control transfer returns to the run loop.
pub(crate) fn addrs(prologue: &Prologue, chaining: bool) -> Addrs {
    let mut addrs = prologue.addrs.clone();
    if !chaining {
        addrs.chain = 0;
    }
    addrs
}

#[cfg(test)]
std::thread_local! {
    /// Compiles this thread's blocks as if each were too long for a `tbz`, which none in the tests
    /// is.
    pub(crate) static FAR_TEST_BRANCHES: core::cell::Cell<bool> =
        const { core::cell::Cell::new(false) };
    /// Host features this thread's blocks are compiled without, for the fallbacks that no
    /// machine the tests run on needs.
    pub(crate) static WITHOUT_FEATURES: core::cell::Cell<WithoutFeatures> =
        const { core::cell::Cell::new(WithoutFeatures::NONE) };
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WithoutFeatures {
    pub rcpc: bool,
    pub rcpc2: bool,
    pub lse2: bool,
    pub cssc: bool,
}

#[cfg(test)]
impl WithoutFeatures {
    pub const NONE: Self = WithoutFeatures {
        rcpc: false,
        rcpc2: false,
        lse2: false,
        cssc: false,
    };
}

/// Compiles one block to machine code meant to run at `addr` (the encoder bakes in pc-relative
/// branches to the exit stubs). `exclusive_loops` keeps locked read-modify-writes as exclusive
/// load/store loops on a host with LSE atomics: a test knob, so both lowerings run against the
/// interpreter on such a host. `shadow_stack`: the block runs only while one is in use, and
/// otherwise only while none is (`Cpu::code_tag`). `host_float`:
/// `host_float_blocks` of the block's code tag.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_block(
    addr: u64,
    addrs: &Addrs,
    insns: &[Insn],
    rips: &[u64],
    end_rip: u64,
    ordered: bool,
    exclusive_loops: bool,
    shadow_stack: bool,
    host_float: bool,
    resolve: ResolveTarget,
    scratch: &mut Scratch,
) -> CompiledBlock {
    let compile = |far_test_branches: bool, scratch: Scratch| {
        let mut generator = Gen::reusing(addr, addrs, insns, scratch);
        generator.asm.far_test_branches = far_test_branches;
        generator.ordered_memory = ordered;
        generator.rcpc = ordered && host_has_rcpc();
        generator.rcpc2 = ordered && host_has_rcpc2();
        generator.lse2 = ordered && host_has_lse2();
        generator.atomics = host_has_lse() && !exclusive_loops;
        generator.lse = ordered && generator.atomics;
        generator.cssc = host_has_cssc();
        #[cfg(test)]
        {
            let without = WITHOUT_FEATURES.with(|without| without.get());
            generator.rcpc &= !without.rcpc;
            generator.rcpc2 &= !without.rcpc2;
            generator.lse2 &= !without.lse2;
            generator.cssc &= !without.cssc;
        }
        generator.shadow_stack = shadow_stack;
        generator.host_float = host_float;
        generator.resolve = resolve;
        #[cfg(jit_profile)]
        {
            // Enough for every instruction and out-of-line path of nearly any block; one that has
            // more goes on uncounted.
            const COUNTERS_PER_INSN: usize = 6;
            let capacity = COUNTERS_PER_INSN * (insns.len() + 1);
            generator.profile = super::profile::BlockProfile::new(insns, rips, capacity);
        }
        debug_assert!(
            !(addrs.direct && shadow_stack),
            "shadow stacks have no direct form"
        );
        generator.compile(rips, end_rip);
        generator
    };
    #[cfg(test)]
    let far = FAR_TEST_BRANCHES.with(|far| far.get());
    #[cfg(not(test))]
    let far = false;
    let mut code = core::mem::take(&mut scratch.code);
    let mut generator = compile(far, core::mem::take(scratch));
    if generator.asm.test_branch_out_of_reach {
        generator = compile(true, generator.into_scratch());
        debug_assert!(
            !generator.asm.test_branch_out_of_reach,
            "a tbz without a long form"
        );
    }
    #[cfg(jit_profile)]
    {
        generator.profile.code = bytes(&generator.asm.code).to_vec();
        generator.profile.host = core::mem::take(&mut generator.asm.roles)
            .into_iter()
            .enumerate()
            .map(|(word, role)| super::profile::HostInsn {
                start: word as u32 * 4,
                length: 4,
                role: Some(role),
            })
            .collect();
    }
    code.extend_from_slice(bytes(&generator.asm.code));
    let compiled = CompiledBlock {
        code,
        inlined: generator.inlined,
        body_offset: generator.body_offset,
        links: core::mem::take(&mut generator.links),
        flag_records_skipped: generator.flag_records_skipped,
        relocs: core::mem::take(&mut generator.asm.relocs),
        #[cfg(host_mmu)]
        fault_sites: generator.fault_sites(),
        #[cfg(test)]
        instruction_words: generator.asm.instruction_words,
        #[cfg(jit_profile)]
        profile: Some(core::mem::replace(
            &mut generator.profile,
            super::profile::BlockProfile::new(&[], &[], 0),
        )),
    };
    *scratch = generator.into_scratch();
    #[cfg(all(test, host_mmu))]
    if addrs.direct {
        super::emit::direct_check::check(&compiled, addr, addrs);
    } else if insns[0].mode == CodeMode::Long64 && addrs.chain != 0 && !shadow_stack {
        // The direct form of every block a test compiles, for that check.
        compile_block(
            DIRECT_TEST_BASE + DIRECT_TEST_BLOCK,
            &direct_test_addrs(),
            insns,
            rips,
            end_rip,
            ordered,
            exclusive_loops,
            shadow_stack,
            host_float,
            resolve,
            &mut Scratch::default(),
        );
    }
    compiled
}

/// Where the direct forms that are only looked at pretend to be.
#[cfg(all(test, host_mmu))]
const DIRECT_TEST_BASE: u64 = 1 << 32;
#[cfg(all(test, host_mmu))]
const DIRECT_TEST_BLOCK: u64 = 1 << 20;

#[cfg(all(test, host_mmu))]
pub(super) fn direct_test_addrs() -> Addrs {
    static ADDRS: std::sync::OnceLock<Addrs> = std::sync::OnceLock::new();
    let made = ADDRS.get_or_init(|| direct_addrs(&direct_prologue(DIRECT_TEST_BASE), true));
    made.clone()
}

/// Every host address a block compiled against `addrs` may name in a relocation
/// (`jit/reloc.rs`), in an order fixed by this build: the persistent cache stores a relocation as
/// an index into this list and finds the address again in the next process, where the prologue
/// copies and the binary are elsewhere. Only append to it, and keep it in step with `Addrs`.
pub(crate) fn relocation_symbols(addrs: &Addrs) -> Vec<u64> {
    let stubs = [
        addrs.exec,
        addrs.cond,
        addrs.rotate_flags,
        addrs.whole_vector,
        addrs.rdtsc,
        addrs.pause,
        addrs.sti,
        addrs.load_stack[stack_slot_index(8)],
        addrs.store_stack[stack_slot_index(8)],
        addrs.record_carry,
        addrs.record_eflags,
    ];
    let mut symbols: Vec<u64> = stubs.iter().map(|stub| stub.address()).collect();
    symbols.extend([
        addrs.exit_ok,
        addrs.exit_fail,
        addrs.chain,
        addrs.cross_page_check,
    ]);
    for table in [&addrs.load[..], &addrs.load_signed[..], &addrs.store[..]] {
        symbols.extend(table.iter().map(|stub| stub.address()));
    }
    symbols.push(addrs.arm_float.address());
    symbols.push(addrs.load_stack[stack_slot_index(4)].address());
    symbols.push(addrs.store_stack[stack_slot_index(4)].address());
    let displaced_probes = addrs.displaced_probe.iter().chain(&addrs.stack_refill);
    let displaced_probes = displaced_probes.flatten();
    symbols.extend(displaced_probes.map(|stub| stub.address()));
    symbols
}

/// A link slot is one instruction, patched whole.
pub(crate) const LINK_WORD_OFFSET: usize = 0;

const BRANCH_OPCODE: u32 = 0x1400_0000;
const BRANCH_IMM26_MASK: u32 = 0x03ff_ffff;
const INSN_BYTES: i64 = 4;
/// `b` reaches +-2^25 instructions.
const BRANCH_REACH_INSNS: i64 = 1 << 25;

/// The instruction that makes the slot at `site` jump to `destination`, or `None` when the two
/// are further apart than a `b` reaches (blocks in different code segments). Written with
/// `ExecMem::write_word`: another vCPU may be executing the slot, and aarch64 allows a `nop` to
/// be replaced by a branch (and back) under a running thread.
pub(crate) fn link_word(site: u64, destination: u64) -> Option<u32> {
    let offset = (destination as i64 - site as i64) / INSN_BYTES;
    if offset.abs() >= BRANCH_REACH_INSNS {
        return None;
    }
    Some(BRANCH_OPCODE | (offset as u32 & BRANCH_IMM26_MASK))
}

/// What an unlinked slot holds: a nop, so execution falls into the chain stub sequence after it.
pub(crate) fn unlink_word() -> u32 {
    NOP_WORD
}

#[cfg(test)]
mod tests {
    use super::*;

    const SITE: u64 = 0x1_0000_0000;

    #[test]
    fn a_link_to_the_next_instruction_is_branch_plus_one() {
        assert_eq!(link_word(SITE, SITE + 4), Some(0x1400_0001));
    }

    #[test]
    fn a_link_to_itself_is_branch_zero_and_one_backwards_is_all_ones() {
        assert_eq!(link_word(SITE, SITE), Some(0x1400_0000));
        assert_eq!(link_word(SITE, SITE - 4), Some(0x17ff_ffff));
    }

    #[test]
    fn links_reach_just_under_128_mebibytes_either_way() {
        let reach = (BRANCH_REACH_INSNS - 1) * INSN_BYTES;
        assert!(link_word(SITE, SITE + reach as u64).is_some());
        assert!(link_word(SITE, SITE - reach as u64).is_some());
        assert_eq!(link_word(SITE, SITE + reach as u64 + 4), None);
        assert_eq!(link_word(SITE, SITE - reach as u64 - 4), None);
    }

    #[test]
    fn a_link_word_branches_where_it_says_when_decoded() {
        for delta in [-1_000_000i64, -4, 0, 4, 8, 1_000_000, 100_000_000] {
            let destination = (SITE as i64 + delta) as u64;
            let word = link_word(SITE, destination).unwrap();
            assert_eq!(word & !BRANCH_IMM26_MASK, BRANCH_OPCODE);
            let offset = ((word & BRANCH_IMM26_MASK) << 6) as i32 >> 6;
            assert_eq!(SITE as i64 + offset as i64 * INSN_BYTES, destination as i64);
        }
    }

    /// Runs `flags_stub` of `kind` on `cpu` with `cc` in x1 and returns x0, or `None` when it
    /// handed the record to the Rust helper.
    fn run_flags_stub(kind: FlagsStub, cpu: &mut Cpu, cc: u64) -> Option<u64> {
        const FALLBACK_MARKER: u64 = 0xfa11;
        let memory = crate::sys::ExecMem::new(16384).unwrap();
        let mut asm = Asm::new(memory.base());
        // fn(cpu, cc) -> u64 with x19 = cpu, as in a block.
        asm.stp_pre(29, 30, a64::SP, -32);
        asm.stp_off(19, 20, a64::SP, 16);
        asm.mov(CPU, 0);
        let call = asm.here();
        asm.nop();
        asm.ldp_off(19, 20, a64::SP, 16);
        asm.ldp_post(29, 30, a64::SP, 32);
        asm.ret();
        let rust = Stub(asm.here());
        asm.mov_imm(0, FALLBACK_MARKER);
        asm.ret();
        let stub = flags_stub(&mut asm, kind, rust);
        asm.finish();
        let offset = (stub.address() - call) as i64 / 4;
        let at = ((call - memory.base()) / 4) as usize;
        asm.code[at] = 0x9400_0000u32 | (offset as u32 & 0x03ff_ffff);
        let _guard = crate::jit::serialize_jit_tests();
        memory.write(0, &asm.code);
        let function: extern "C" fn(*mut Cpu, u64) -> u64 =
            unsafe { core::mem::transmute(memory.base() as usize) };
        let value = function(cpu, cc);
        (value != FALLBACK_MARKER).then_some(value)
    }

    #[test]
    fn the_flag_stubs_match_compute_for_every_record() {
        use crate::cpu::flags::{LazyFlagsOp::*, compute};
        const VALUES: [u64; 14] = [
            0,
            1,
            0xf,
            0x10,
            0x7f,
            0x80,
            0xff,
            0x7fff,
            0x8000,
            0x7fff_ffff,
            0x8000_0000,
            i64::MAX as u64,
            1 << 63,
            0xdead_beef_cafe_f00d,
        ];
        let mut harness = crate::testkit::Harness::new(&[]);
        let cpu = &mut harness.cpu;
        let mut checked = 0;
        for op in [
            Eflags,
            Add,
            Adc,
            Sub,
            Sbb,
            Logic,
            Inc,
            Dec,
            SzpCfOf,
            HostCompare,
        ] {
            for size in [1u8, 2, 4, 8] {
                for dst in VALUES {
                    for src in VALUES {
                        let carries = if matches!(op, Adc | Sbb) {
                            &[0, 1][..]
                        } else {
                            &[1]
                        };
                        for &carry in carries {
                            let eflags = (dst ^ src.rotate_left(7)) & 0x3f_7fd7 | RESERVED_ONE;
                            let record = |cpu: &mut Cpu| {
                                cpu.lazy_op = op;
                                cpu.lazy_size = size;
                                cpu.lazy_dst = dst;
                                cpu.lazy_src = src;
                                cpu.lazy_src2 = carry;
                                cpu.eflags = eflags;
                            };
                            let expected = (eflags & !ARITH)
                                | compute(op, size, dst, src, carry, eflags)
                                | RESERVED_ONE;
                            for cc in 0..16u64 {
                                record(cpu);
                                let holds = cpu.condition_holds(cc as u8) as u64;
                                let got = run_flags_stub(FlagsStub::Condition, cpu, cc);
                                assert_eq!(
                                    got,
                                    Some(holds),
                                    "cc {cc:#x} {op:?} size {size} dst {dst:#x} src {src:#x} {carry}"
                                );
                            }
                            record(cpu);
                            run_flags_stub(FlagsStub::Materialize, cpu, 0).expect("not to Rust");
                            assert_eq!(
                                (cpu.eflags, cpu.lazy_op),
                                (expected, Eflags),
                                "materialize {op:?} size {size} dst {dst:#x} src {src:#x} {carry}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, (8 + 2 * 2) * 4 * VALUES.len() * VALUES.len());
    }

    #[test]
    fn the_carry_stub_matches_compute_for_every_record() {
        use crate::cpu::flags::{LazyFlagsOp::*, compute};
        const VALUES: [u64; 9] = [
            0,
            1,
            0x7f,
            0x80,
            0xff,
            0xffff,
            0x8000_0000,
            0xffff_ffff,
            u64::MAX,
        ];
        const REPORT: u32 = 20;
        const SCRATCH_VALUE: u64 = 0x1234;
        const NZCV_VALUES: [u64; 2] = [0xa000_0000, 0x5000_0000];
        let memory = crate::sys::ExecMem::new(16384).unwrap();
        let mut asm = Asm::new(memory.base());
        // fn(cpu, report, nzcv): x19 = cpu, x20 = report, x0..x3 seeded, and a block's frame.
        asm.stp_pre(29, 30, a64::SP, -32);
        asm.stp_off(19, 20, a64::SP, 16);
        asm.stp_pre(29, 30, a64::SP, -FRAME_SIZE);
        asm.mov(CPU, 0);
        asm.mov(REPORT, 1);
        asm.msr_nzcv(2);
        for register in 0..4 {
            asm.mov_imm(register, SCRATCH_VALUE + register as u64);
        }
        let call = asm.here();
        asm.nop();
        for register in 0..4 {
            asm.str(register, REPORT, 8 * register);
        }
        asm.mrs_nzcv(0);
        asm.str(0, REPORT, 32);
        asm.ldr(0, a64::SP, STUB_SCRATCH_SLOT);
        asm.str(0, REPORT, 40);
        asm.ldp_post(29, 30, a64::SP, FRAME_SIZE);
        asm.ldp_off(19, 20, a64::SP, 16);
        asm.ldp_post(29, 30, a64::SP, 32);
        asm.ret();
        let stub = record_carry_stub(&mut asm);
        asm.finish();
        let offset = (stub.address() - call) as i64 / 4;
        let at = ((call - memory.base()) / 4) as usize;
        asm.code[at] = 0x9400_0000u32 | (offset as u32 & 0x03ff_ffff);
        let _guard = crate::jit::serialize_jit_tests();
        memory.write(0, &asm.code);
        let function: extern "C" fn(*mut Cpu, *mut [u64; 6], u64) =
            unsafe { core::mem::transmute(memory.base() as usize) };
        let mut harness = crate::testkit::Harness::new(&[]);
        let cpu = &mut harness.cpu;
        for op in [
            Eflags,
            Add,
            Adc,
            Sub,
            Sbb,
            Logic,
            Inc,
            Dec,
            SzpCfOf,
            HostCompare,
        ] {
            for size in [1u8, 2, 4, 8] {
                for dst in VALUES {
                    for src in VALUES {
                        for src2 in [0, 1] {
                            cpu.lazy_op = op;
                            cpu.lazy_size = size;
                            (cpu.lazy_dst, cpu.lazy_src, cpu.lazy_src2) = (dst, src, src2);
                            cpu.eflags = dst ^ src;
                            let carry = compute(op, size, dst, src, src2, cpu.eflags) & CF;
                            for nzcv in NZCV_VALUES {
                                let mut report = [0; 6];
                                function(cpu, &mut report, nzcv);
                                assert_eq!(
                                    report,
                                    [
                                        SCRATCH_VALUE,
                                        SCRATCH_VALUE + 1,
                                        SCRATCH_VALUE + 2,
                                        SCRATCH_VALUE + 3,
                                        nzcv,
                                        carry
                                    ],
                                    "{op:?} size {size} {dst:#x} {src:#x} {src2}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_eflags_stub_matches_compute_for_every_record() {
        use crate::cpu::flags::{LazyFlagsOp::*, compute};
        const VALUES: [u64; 9] = [
            0,
            1,
            0x7f,
            0x80,
            0xff,
            0xffff,
            0x8000_0000,
            0xffff_ffff,
            u64::MAX,
        ];
        const REPORT: u32 = 20;
        const SCRATCH_VALUE: u64 = 0x1234;
        const NZCV_VALUES: [u64; 2] = [0xa000_0000, 0x5000_0000];
        let memory = crate::sys::ExecMem::new(16384).unwrap();
        let mut asm = Asm::new(memory.base());
        // fn(cpu, report, nzcv): x19 = cpu, x20 = report, x0..x2 seeded, and a block's frame.
        asm.stp_pre(29, 30, a64::SP, -32);
        asm.stp_off(19, 20, a64::SP, 16);
        asm.stp_pre(29, 30, a64::SP, -FRAME_SIZE);
        asm.mov(CPU, 0);
        asm.mov(REPORT, 1);
        asm.msr_nzcv(2);
        // x7 and x16 can hold a translation.
        const KEPT: [u32; 9] = [0, 1, 2, 3, 4, 5, 6, 7, CALL_TARGET];
        const NZCV_AT: u32 = 8 * KEPT.len() as u32;
        for register in KEPT {
            asm.mov_imm(register, SCRATCH_VALUE + register as u64);
        }
        let call = asm.here();
        asm.nop();
        for (index, register) in KEPT.into_iter().enumerate() {
            asm.str(register, REPORT, 8 * index as u32);
        }
        asm.mrs_nzcv(0);
        asm.str(0, REPORT, NZCV_AT);
        asm.ldp_post(29, 30, a64::SP, FRAME_SIZE);
        asm.ldp_off(19, 20, a64::SP, 16);
        asm.ldp_post(29, 30, a64::SP, 32);
        asm.ret();
        let materialize = flags_stub(&mut asm, FlagsStub::Materialize, Stub(call));
        let stub = record_eflags_stub(&mut asm, materialize);
        asm.finish();
        let offset = (stub.address() - call) as i64 / 4;
        let at = ((call - memory.base()) / 4) as usize;
        asm.code[at] = 0x9400_0000u32 | (offset as u32 & 0x03ff_ffff);
        let _guard = crate::jit::serialize_jit_tests();
        memory.write(0, &asm.code);
        let function: extern "C" fn(*mut Cpu, *mut [u64; KEPT.len() + 1], u64) =
            unsafe { core::mem::transmute(memory.base() as usize) };
        let mut harness = crate::testkit::Harness::new(&[]);
        let cpu = &mut harness.cpu;
        for op in [
            Eflags,
            Add,
            Adc,
            Sub,
            Sbb,
            Logic,
            Inc,
            Dec,
            SzpCfOf,
            HostCompare,
        ] {
            for size in [1u8, 2, 4, 8] {
                for dst in VALUES {
                    for src in VALUES {
                        for src2 in [0, 1] {
                            cpu.lazy_op = op;
                            cpu.lazy_size = size;
                            (cpu.lazy_dst, cpu.lazy_src, cpu.lazy_src2) = (dst, src, src2);
                            cpu.eflags = dst ^ src;
                            let before = cpu.eflags;
                            let expected = if op == Eflags {
                                before
                            } else {
                                before & !ARITH
                                    | RESERVED_ONE
                                    | compute(op, size, dst, src, src2, before)
                            };
                            for nzcv in NZCV_VALUES {
                                cpu.lazy_op = op;
                                cpu.eflags = before;
                                let mut report = [0; KEPT.len() + 1];
                                function(cpu, &mut report, nzcv);
                                let mut kept: Vec<u64> = KEPT
                                    .map(|register| SCRATCH_VALUE + register as u64)
                                    .to_vec();
                                kept.push(nzcv);
                                let case = format!("{op:?} size {size} {dst:#x} {src:#x} {src2}");
                                assert_eq!(report[..], kept[..], "{case}");
                                assert_eq!(cpu.eflags, expected, "{case}");
                                assert!(cpu.lazy_op == Eflags, "{case}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn an_unlinked_slot_is_a_nop_and_the_word_replaces_the_whole_instruction() {
        assert_eq!(unlink_word(), NOP_WORD);
        assert_eq!(LINK_WORD_OFFSET, 0);
    }
}
