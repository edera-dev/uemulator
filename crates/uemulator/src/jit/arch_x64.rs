use super::blocks::{JUMP_CACHE_BITS, PAGE_SIZE, SLOT_BLOCK_BITS, SLOT_BLOCK_MASK, STRADDLER_TAG};
pub(crate) use super::emit_x64::{Addrs, Scratch};
use super::emit_x64::{
    CPU, FRAME, Gen, ICOUNT_SLOT, JUMP_CACHE_SLOT, PAGE_BASE_SLOT, PINNED, PRESERVES_VECTOR_CACHE,
    TLB_BASE, VALID_SLOT, VECTOR_CACHE_FIRST, VECTOR_CACHE_SAVE_SLOT, VECTOR_CACHE_SLOTS, XMM_SIZE,
};
use super::helpers::{self, EXIT_COUNT_SHIFT, STATUS_EXIT_REQUESTED};
use super::native::{
    CompiledBlock, JUMP_ENTRY_BLOCK_OFFSET, JUMP_ENTRY_CODE_OFFSET, JUMP_ENTRY_PHYS_OFFSET,
    JUMP_ENTRY_SHIFT, ResolveTarget, jump_cache_mask,
};
use super::transitions::{self, Transition};
use super::x64::*;
use crate::cpu::decode::Insn;
use crate::cpu::flags::{ARITH, LazyFlagsOp};
use crate::cpu::modes::{MXCSR_GUARDED_BITS, MXCSR_HOST_FLOAT};
use crate::cpu::{Cpu, TLB_DISPLACED_OFFSET, TLB_ENTRIES_PER_MODE, TLB_EXEC_OFFSET, TlbEntry};
#[cfg(freestanding)]
use crate::prelude::*;
use core::mem::{offset_of, size_of};

/// Entry/exit stubs placed at the start of the code buffer, shared by all blocks.
pub(crate) struct Prologue {
    pub code: Vec<u8>,
    /// Of the direct prologue's stubs, as offsets into `code`, in increasing order.
    #[cfg(host_mmu)]
    pub fault_sites: Vec<super::host_mmu::FaultSite>,
    /// Absolute address of the success exit (rax already holds the exit code).
    pub exit_ok: u64,
    /// Absolute address of the failure exit (rax = helper status, rcx = failing instruction index).
    pub exit_fail: u64,
    /// Block-to-block transfer stub; see `chain_stub`.
    pub chain: u64,
    /// See `pinned_call`.
    pub pinned_call: u64,
    /// See `pure_call`.
    pub pure_call: u64,
    /// See `flags_stub`.
    pub flags: u64,
    /// See `arm_float_stub`.
    pub arm_float: u64,
    /// See `displaced_probe`, by whether the access stores.
    pub displaced_probe: [u64; 2],
    /// `Addrs::opmask_expansion`; what says that this is the direct tier's.
    opmask_expansion: Option<u64>,
}

#[cfg(host_mmu)]
pub(crate) use super::host_mmu::HOST_BIAS;
/// Without the VM there is no direct code to use it.
#[cfg(not(host_mmu))]
pub(crate) const HOST_BIAS: u64 = 0;

/// Pushed in this order and popped in reverse. This is the Win64 callee-saved set (RSI/RDI are
/// callee-saved there and blocks write both); on System V the extra saves are harmless.
const SAVED_REGS: [u8; 8] = [RBX, RBP, RSI, RDI, R12, R13, R14, R15];

/// Builds `enter(cpu: *mut Cpu, code: u64, jump_cache: u64, valid: u64) -> exit_code`, which `Cpu::step_block` calls through a
/// function pointer: it sets up the frame, pins the `Cpu` pointer and TLB base for the block (see
/// `emit_x64`), then jumps to `code`. Blocks never return themselves; they jump to `exit_ok` or
/// `exit_fail` below.
pub(crate) fn prologue(base: u64) -> Prologue {
    prologue_for(base, false)
}

/// The stubs for soft blocks, or for `direct` ones. Those run in the VM with `CPU`, `TLB_BASE`, rsp
/// and the trampoline's arguments biased (`host_mmu::biased`), and reach Rust through the monitor's
/// doorbell, which wants every argument but the first as the host has it.
fn prologue_for(base: u64, direct: bool) -> Prologue {
    let mut a = Asm::new(base);
    for r in SAVED_REGS {
        a.push(r);
    }
    a.alu_ri(SUB, RSP, FRAME, true);
    let vector_cache_save = |slot: usize| {
        (
            VECTOR_CACHE_FIRST + slot as u8,
            mem(RSP, VECTOR_CACHE_SAVE_SLOT + XMM_SIZE * slot as i32),
        )
    };
    if PRESERVES_VECTOR_CACHE {
        for slot in 0..VECTOR_CACHE_SLOTS {
            let (register, save) = vector_cache_save(slot);
            a.xmm_st(save, register);
        }
    }
    a.mov_rr(CPU, ARGS[0], true);
    a.st(mem(RSP, JUMP_CACHE_SLOT), ARGS[2], 8);
    a.st(mem(RSP, VALID_SLOT), ARGS[3], 8);
    let active_base = mem(CPU, offset_of!(Cpu, tlb_active_base) as i32);
    if direct {
        a.mov_imm(TLB_BASE, HOST_BIAS);
        a.alu_rm(XOR, TLB_BASE, active_base);
    } else {
        a.ld(TLB_BASE, active_base);
    }
    // The run loop enters at `Cpu::rip`, so that is the page the block runs from. rax is neither
    // an argument register nor needed by the block.
    a.ld(RAX, mem(CPU, offset_of!(Cpu, rip) as i32));
    a.alu_ri(AND, RAX, PAGE_BASE_MASK, true);
    a.st(mem(RSP, PAGE_BASE_SLOT), RAX, 8);
    // The argument registers are pinned ones on some ABI, so the block's address moves out first.
    a.mov_rr(RAX, ARGS[1], true);
    load_icount(&mut a, 0);
    load_pinned(&mut a);
    a.jmp_reg(RAX);
    // rax = helper status, rcx = index of the failing instruction. Fold into the exit code
    // `(retired << EXIT_COUNT_SHIFT) | status`: an exception means rcx instructions retired, but
    // STATUS_EXIT_REQUESTED means the instruction itself retired too. The xor runs before the cmp
    // because it clobbers flags and sete only writes the low byte.
    let exit_fail = a.here();
    a.alu_rr(XOR, RDX, RDX, false);
    a.alu_ri(CMP, RAX, STATUS_EXIT_REQUESTED as i32, true);
    a.sete(RDX);
    a.alu_rr(ADD, RCX, RDX, true);
    a.shift_ri(SHL, RCX, EXIT_COUNT_SHIFT as u8, true);
    a.alu_rr(OR, RAX, RCX, true);
    let exit_ok = a.here();
    // Every way out of generated code comes through here: `exit_fail` falls into it, and the
    // chain stub's miss path and the blocks' own exits jump to it.
    let disarmed = a.label();
    a.cmp_m8_imm(mem(CPU, HOST_FLOAT_ARMED), 0);
    a.jcc(E, disarmed);
    disarm_float(&mut a);
    a.bind(disarmed);
    store_pinned(&mut a);
    store_icount(&mut a, 0);
    if PRESERVES_VECTOR_CACHE {
        for slot in 0..VECTOR_CACHE_SLOTS {
            let (register, save) = vector_cache_save(slot);
            a.xmm_ld(register, save);
        }
    }
    a.alu_ri(ADD, RSP, FRAME, true);
    for r in SAVED_REGS.iter().rev() {
        a.pop(*r);
    }
    a.ret();
    let chain = chain_stub(&mut a, exit_ok);
    let pinned_call = pinned_call(&mut a, direct);
    let pure_call = pure_call(&mut a, direct);
    let flags = flags_stub(&mut a);
    let arm_float = arm_float_stub(&mut a);
    let displaced_probe = [false, true].map(|stores| displaced_probe(&mut a, stores));
    a.finish();
    let opmask_expansion = direct.then(|| {
        while !a.here().is_multiple_of(size_of::<u64>() as u64) {
            a.code.push(INT3);
        }
        let table = a.here();
        let entries = helpers::OPMASK_EXPANSION.as_flattened().iter();
        a.code.extend(entries.flat_map(|entry| entry.to_le_bytes()));
        table
    });
    Prologue {
        code: a.code,
        // The stubs touch no guest memory.
        #[cfg(host_mmu)]
        fault_sites: Vec::new(),
        exit_ok,
        exit_fail,
        chain,
        pinned_call,
        pure_call,
        flags,
        arm_float,
        displaced_probe,
        opmask_expansion,
    }
}

/// Calls the Rust function in rax with its arguments in `ARGS`.
fn call_rust(a: &mut Asm, direct: bool) {
    #[cfg(host_mmu)]
    if direct {
        super::host_mmu::emit_call(a);
        return;
    }
    debug_assert!(!direct);
    a.call_reg(RAX);
}

/// The lookup of `Gen::tlb_entry` in the slot's displaced entry (`TLB_DISPLACED_OFFSET`), for a
/// probe that missed the data entry; `arch_a64::displaced_probe` is the same. Called with the
/// slot's byte offset in rsi and in r8 the address of the access's last byte for a load, the tag
/// it needs for a store. Moves rsi on to the displaced entry and returns ZF set for a hit.
/// Clobbers r8 only besides.
///
/// The hit that makes a swap due (`TLB_DISPLACED_HITS_PER_SWAP`) is a miss: the access then goes
/// to Rust, whose `Cpu::displaced_hit` counts it and swaps the slot's entries.
fn displaced_probe(a: &mut Asm, stores: bool) -> u64 {
    let (slot, page) = (RSI, R8);
    let hits_left = mem(CPU, offset_of!(Cpu, tlb_displaced_hits_left) as i32);
    let start = a.here();
    let (miss, swap) = (a.label(), a.label());
    a.alu_ri(ADD, slot, TLB_DISPLACED_OFFSET as i32, false);
    let tag = mem_idx(TLB_BASE, slot, 0, offset_of!(TlbEntry, tag) as i32);
    if stores {
        a.cmp_mr(tag, page);
    } else {
        // A read ignores the tag's rights bits.
        a.alu_rm(XOR, page, tag);
        a.shift_ri(SHR, page, PAGE_SHIFT, true);
    }
    a.jcc(NE, miss);
    a.ld(page, hits_left);
    a.alu_ri(SUB, page, 1, true);
    a.jcc(E, swap);
    a.st(hits_left, page, 8);
    a.alu_rr(CMP, page, page, false);
    a.bind(miss);
    a.ret();
    a.bind(swap);
    a.alu_ri(OR, page, 1, false);
    a.ret();
    start
}

/// Puts the guest's arithmetic flags into the host's from the lazy record, for a condition the
/// generator could not take from live host flags (`emit_x64::Gen::host_flags_from_record`),
/// instead of calling `helper_cond`: on aarch64 the same job is `arch_a64`'s condition stub
/// (`20-jit-perf.md` round 14). Called with the record in `Cpu`; returns with rcx = 1 and the
/// host CF, ZF, SF and OF those of the record, or rcx = 0 for a record it does not handle (adc,
/// sbb, `SzpCfOf`), which the caller sends to `helper_cond` with `jrcxz`. PF is right only for
/// an `Eflags` record (callers send parity conditions to Rust otherwise), AF never.
///
/// Each kind is redone at the host's width on operands shifted up by 64 - 8 * size, so the
/// narrow operation's carry, sign, zero and overflow land in the host flags: a sub as `cmp`, an
/// add as `add` of the first operand recovered from the result, a logic result as `test`. inc
/// and dec keep CF, the carry-in their record holds in `lazy_src`, which `stc`/`clc` put back
/// after the add or sub that sets the rest. An `Eflags` record is loaded with `popfq` into the
/// host's own flags with only the arithmetic ones replaced, so the host's DF, TF, AC, IF and IOPL
/// stay as they were (at ring 0 `popfq` would otherwise clear IF).
///
/// Clobbers rax, rcx, rdx, rsi and r8 (block code keeps nothing in them across a condition) and
/// the 8 bytes below the return address.
fn flags_stub(a: &mut Asm) -> u64 {
    let (first, second, shift, kind, carry) = (RAX, RDX, RCX, RSI, R8);
    const LAZY_SIZE_SHIFT: u8 = 8;
    const BYTE_BITS: u8 = 3;
    let start = a.here();
    let unhandled = a.label();
    let not_eflags = a.label();
    let fix_carry = a.label();
    a.ld_ext(first, mem(CPU, offset_of!(Cpu, lazy_op) as i32), 2, false);
    a.ext_rr(kind, first, 1, false);
    a.alu_ri(CMP, kind, LazyFlagsOp::Eflags as i32, false);
    a.jcc(NE, not_eflags);
    a.ld(first, mem(CPU, offset_of!(Cpu, eflags) as i32));
    a.alu_ri(AND, first, ARITH as i32, false);
    // Only the arithmetic bits change: at ring 0 (the UEFI app) `popfq` also loads IF and IOPL,
    // so the image is the host's own flags with ARITH replaced, not the guest's alone.
    a.pushfq();
    a.pop(second);
    a.alu_ri(AND, second, !ARITH as i32, true);
    a.alu_rr(OR, second, first, true);
    a.push(second);
    a.popfq();
    a.mov_imm(shift, 1);
    a.ret();
    a.bind(not_eflags);
    // shift = 64 - 8 * size, the count the shifts below take from cl
    a.shift_ri(SHR, first, LAZY_SIZE_SHIFT, false);
    a.mov_imm(shift, size_of::<u64>() as u64);
    a.alu_rr(SUB, shift, first, false);
    a.shift_ri(SHL, shift, BYTE_BITS, false);
    a.ld(first, mem(CPU, offset_of!(Cpu, lazy_dst) as i32));
    a.ld(second, mem(CPU, offset_of!(Cpu, lazy_src) as i32));
    for op in [
        LazyFlagsOp::Sub,
        LazyFlagsOp::Add,
        LazyFlagsOp::Logic,
        LazyFlagsOp::Inc,
        LazyFlagsOp::Dec,
    ] {
        let next = a.label();
        a.alu_ri(CMP, kind, op as i32, false);
        a.jcc(NE, next);
        match op {
            LazyFlagsOp::Sub => {
                // The first operand is result + second.
                a.alu_rr(ADD, first, second, true);
                a.shift_cl(SHL, first, true);
                a.shift_cl(SHL, second, true);
                a.alu_rr(CMP, first, second, true);
            }
            LazyFlagsOp::Add => {
                a.alu_rr(SUB, first, second, true);
                a.shift_cl(SHL, first, true);
                a.shift_cl(SHL, second, true);
                a.alu_rr(ADD, first, second, true);
            }
            LazyFlagsOp::Logic => {
                a.shift_cl(SHL, first, true);
                a.test_rr(first, first, true);
            }
            _ => {
                let increment = op == LazyFlagsOp::Inc;
                a.mov_rr(carry, second, true);
                a.alu_ri(AND, carry, 1, false);
                // The operand before the inc or dec, then the step of one at the narrow width.
                a.alu_ri(if increment { SUB } else { ADD }, first, 1, true);
                a.shift_cl(SHL, first, true);
                a.mov_imm(second, 1);
                a.shift_cl(SHL, second, true);
                a.alu_rr(if increment { ADD } else { SUB }, first, second, true);
                a.jmp(fix_carry);
            }
        }
        if !matches!(op, LazyFlagsOp::Inc | LazyFlagsOp::Dec) {
            a.mov_imm(shift, 1);
            a.ret();
        }
        a.bind(next);
    }
    a.jmp(unhandled);
    a.bind(fix_carry);
    let clear = a.label();
    a.mov_rr(shift, carry, true);
    a.jrcxz_to(clear);
    a.set_carry(true);
    a.mov_imm(shift, 1);
    a.ret();
    a.bind(clear);
    a.set_carry(false);
    a.mov_imm(shift, 1);
    a.ret();
    a.bind(unhandled);
    a.mov_imm(shift, 0);
    a.ret();
    start
}

fn gpr_slot(guest: u8) -> Mem {
    mem(
        CPU,
        (offset_of!(Cpu, gpr) + size_of::<u64>() * guest as usize) as i32,
    )
}

/// Loads the pinned guest registers (`emit_x64::PINNED`) from `Cpu`.
fn load_pinned(a: &mut Asm) {
    for (guest, host) in PINNED {
        a.ld(host, gpr_slot(guest));
    }
}

/// Stores the pinned guest registers to `Cpu`.
fn store_pinned(a: &mut Asm) {
    for (guest, host) in PINNED {
        a.st(gpr_slot(guest), host, 8);
    }
}

/// `Cpu::icount_limit` is less than 2 to this. No machine lives to retire that many
/// instructions, and with both below it the sign of `ICOUNT_SLOT` says which is larger, for a
/// `next_event` of `u64::MAX` too.
const ICOUNT_LIMIT_BITS: u8 = 62;
/// `Cpu::icount_limit` once the block was asked to leave: minus 2^62, below any count. Not 0,
/// which a count can be below in the first block or two of a vCPU: a jump inside a block takes
/// what it skipped off the count before the block pays for what ran.
const ICOUNT_LIMIT_EXIT_REQUESTED: u64 = (1u64 << ICOUNT_LIMIT_BITS).wrapping_neg();
/// What the `call` that entered a stub pushed below the block's frame.
const RETURN_ADDRESS_BYTES: i32 = 8;

/// Stores `Cpu::icount` from `ICOUNT_SLOT`, with rsp `below` bytes under the block's frame. After
/// `store_pinned`: uses pinned host registers, since the argument and result registers are taken.
fn store_icount(a: &mut Asm, below: i32) {
    let count = PINNED[0].1;
    a.ld(count, mem(RSP, below + ICOUNT_SLOT));
    a.alu_rm(ADD, count, mem(CPU, offset_of!(Cpu, icount_limit) as i32));
    a.st(mem(CPU, offset_of!(Cpu, icount) as i32), count, 8);
}

/// The reverse, with a new `Cpu::icount_limit`: Rust may have moved the deadline, asked the block
/// to stop or advanced the count (the interpreter's `rep`). Before `load_pinned`, for the same
/// reason.
fn load_icount(a: &mut Asm, below: i32) {
    let (limit, other) = (PINNED[0].1, PINNED[1].1);
    const UNUSED_BITS: u8 = u64::BITS as u8 - ICOUNT_LIMIT_BITS;
    a.ld(limit, mem(CPU, offset_of!(Cpu, next_event) as i32));
    a.shift_ri(SHL, limit, UNUSED_BITS, true);
    a.shift_ri(SHR, limit, UNUSED_BITS, true);
    a.mov_imm(other, ICOUNT_LIMIT_EXIT_REQUESTED);
    a.cmp_m8_imm(mem(CPU, offset_of!(Cpu, block_exit_requested) as i32), 0);
    a.cmov_rr(NE, limit, other, true);
    a.st(mem(CPU, offset_of!(Cpu, icount_limit) as i32), limit, 8);
    a.ld(other, mem(CPU, offset_of!(Cpu, icount) as i32));
    a.alu_rr(SUB, other, limit, true);
    a.st(mem(RSP, below + ICOUNT_SLOT), other, 8);
}

/// For a call that leaves `Cpu::icount` alone, where `load_icount` cannot be: if the library ended
/// the run (`Cpu::end_direct_run`), makes 0 the limit. Clobbers rcx.
fn meet_moved_deadline(a: &mut Asm, below: i32) {
    let count = mem(RSP, below + ICOUNT_SLOT);
    let limit = mem(CPU, offset_of!(Cpu, icount_limit) as i32);
    let done = a.label();
    a.alu_mi(CMP, mem(CPU, offset_of!(Cpu, next_event) as i32), 0);
    a.jcc(NE, done);
    // Past its limit already, which may be `ICOUNT_LIMIT_EXIT_REQUESTED` and has to stay.
    a.alu_mi(CMP, count, 0);
    a.jcc(NS, done);
    a.ld(RCX, limit);
    a.alu_mr(ADD, count, RCX);
    a.st_imm(limit, 0);
    a.bind(done);
}

/// Stack bytes the call stubs reserve around their call: the 32 bytes of Win64 shadow space, plus
/// 8 to bring rsp back to a multiple of 16 after the `call` that entered the stub (blocks call
/// from an aligned rsp, see `emit_x64::FRAME`).
const STUB_CALL_FRAME: i32 = 40;

/// Entered by `call` from block code with the helper's arguments but the first in place and its
/// address in rax (`emit_x64::Gen::call`; no ABI passes an argument there): stores the pinned
/// guest registers to `Cpu`, calls the helper with `CPU` as its first argument, and loads them
/// back, so the helper sees and may change every guest register in `Cpu`. Leaves rax (the
/// helper's result) alone. A call and a `ret` each, so the return predictor stays balanced. One
/// shared copy instead of the moves at every call site keeps blocks small.
///
/// The first argument register is set only here because on System V it is rdi, a pinned one.
///
/// A block that armed the host's floating point (`arm_float_stub`) gets it back armed, with what
/// the helper made of the guest's MXCSR, so the generator arms once per block. Unless the helper
/// left MXCSR such that the block must not go on (`Cpu::float_code_tag`), in which case it does
/// not: `helper_exec` said so in its status.
fn pinned_call(a: &mut Asm, direct: bool) -> u64 {
    const ENABLED: u8 = RCX;
    let start = a.here();
    let (armed, done) = (a.label(), a.label());
    store_pinned(a);
    store_icount(a, RETURN_ADDRESS_BYTES);
    a.mov_rr(ARGS[0], CPU, true);
    a.alu_ri(SUB, RSP, STUB_CALL_FRAME, true);
    a.cmp_m8_imm(mem(CPU, HOST_FLOAT_ARMED), 0);
    a.jcc(NE, armed);
    call_rust(a, direct);
    a.bind(done);
    a.alu_ri(ADD, RSP, STUB_CALL_FRAME, true);
    load_icount(a, RETURN_ADDRESS_BYTES);
    load_pinned(a);
    a.ret();
    a.bind(armed);
    disarm_float(a);
    call_rust(a, direct);
    a.ld_ext(ENABLED, mem(CPU, MXCSR), 4, false);
    a.alu_ri(AND, ENABLED, MXCSR_GUARDED_BITS as i32, false);
    a.alu_ri(CMP, ENABLED, MXCSR_HOST_FLOAT as i32, false);
    a.jcc(NE, done);
    arm_float(a);
    a.jmp(done);
    start
}

/// `pinned_call` for a helper that neither reads nor writes guest registers: only the pinned ones
/// a callee may clobber are kept, in the same slots. rdi counts as one on Win64 too, where it is
/// callee-saved, for the sake of one stub.
fn pure_call(a: &mut Asm, direct: bool) -> u64 {
    const CALLEE_SAVED: [u8; 4] = [R12, R13, R14, R15];
    let clobbered = || {
        PINNED
            .into_iter()
            .filter(|(_, host)| !CALLEE_SAVED.contains(host))
    };
    let start = a.here();
    for (guest, host) in clobbered() {
        a.st(gpr_slot(guest), host, 8);
    }
    a.mov_rr(ARGS[0], CPU, true);
    a.alu_ri(SUB, RSP, STUB_CALL_FRAME, true);
    call_rust(a, direct);
    a.alu_ri(ADD, RSP, STUB_CALL_FRAME, true);
    if direct {
        meet_moved_deadline(a, RETURN_ADDRESS_BYTES);
    }
    for (guest, host) in clobbered() {
        a.ld(host, gpr_slot(guest));
    }
    a.ret();
    start
}

const HOST_FLOAT_ARMED: i32 = offset_of!(Cpu, host_float_armed) as i32;
const HOST_MXCSR: i32 = offset_of!(Cpu, host_fpcr) as i32;
const MXCSR: i32 = offset_of!(Cpu, mxcsr) as i32;

/// Arms the host's floating point for the guest: the guest's MXCSR becomes the host's, which
/// from then on collects the guest's exception flags. `disarm_float` undoes it.
///
/// Blocks arm at their first float instruction and leave it armed for the next block: `stmxcsr`
/// and `ldmxcsr` cost some 5 ns each under Rosetta and tens of cycles elsewhere. **No Rust code
/// that computes with floats or looks at `Cpu::mxcsr` runs while it is armed**: `exit_ok` and
/// `pinned_call` disarm. What `Gen::call_pure` calls is integer code only. Keep it so.
/// The host faults on an unmasked exception, and an Intel one on loading AMD's MXCSR.MM, so
/// neither may be set (`Cpu::float_code_tag`).
fn arm_float(a: &mut Asm) {
    a.stmxcsr(mem(CPU, HOST_MXCSR));
    a.ldmxcsr(mem(CPU, MXCSR));
    a.st_imm8(mem(CPU, HOST_FLOAT_ARMED), 1);
}

fn arm_float_stub(a: &mut Asm) -> u64 {
    let start = a.here();
    arm_float(a);
    a.ret();
    start
}

fn disarm_float(a: &mut Asm) {
    a.stmxcsr(mem(CPU, MXCSR));
    a.ldmxcsr(mem(CPU, HOST_MXCSR));
    a.st_imm8(mem(CPU, HOST_FLOAT_ARMED), 0);
}

const PAGE_SHIFT: u8 = 12;
/// Sign-extends to `!0xfff` in a 64-bit `and`.
const PAGE_BASE_MASK: i32 = !((1 << PAGE_SHIFT) - 1);

/// Registers of the chain stub's calling convention (see `Gen::chain_exit`). The scratch
/// registers are caller-saved on both ABIs and hold nothing a block needs across the jump;
/// rbx and rbp (`CPU`, `TLB_BASE`) are read, never written.
const CHAIN_RIP: u8 = RCX;

/// Block-to-block transfer, the equivalent of QEMU's `lookup_and_goto_ptr`. Entered by a `jmp`
/// with `ICOUNT_SLOT` as just paid by the block (already charged for the first
/// instruction of the successor, as `Cpu::run` does before `step_block`) and `rcx` = the guest
/// rip to continue at. The stack is as the prologue left it, so a successor block starts exactly
/// like one entered from `enter`.
///
/// It jumps straight into the successor block when all of these hold, and otherwise leaves for
/// the run loop with `Cpu::rip` set, which then takes the normal path (event servicing,
/// interrupts, page walk, translation):
/// - `icount` has not reached `Cpu::next_event`, so the device tick and interrupt check the loop
///   does at block boundaries are not starved (`ICOUNT_SLOT`'s sign, with the next one);
/// - `block_exit_requested` is clear: a store of the block just left (for example the push of a
///   `call`) hit a page holding translated code, and the successor may be stale;
/// - the exec TLB (the half `TLB_BASE` selects) has the page, so the
///   physical address is known without a walk and permissions were already checked;
/// - the jump cache has a block for exactly this rip and physical address, the same key as
///   `Jit::lookup`, and the block was not invalidated since (`Jit::valid`). A block that straddles
///   its page's end needs the next page checked too (`enter_straddler`).
///
/// The miss path gives back the successor's pre-charge: the loop adds it again. It reports one
/// retired instruction in the exit code, which `step_block` counts as nothing further (it
/// subtracts the first instruction, which `Cpu::run` already counted).
fn chain_stub(a: &mut Asm, exit_ok: u64) -> u64 {
    const TLB_ENTRY_SHIFT: u8 = size_of::<TlbEntry>().trailing_zeros() as u8;
    // The in-half byte offset of the slot's entry, `(rip >> 8) & 0xfff0`, as in `emit_x64`.
    const TLB_SLOT_SHIFT: u8 = PAGE_SHIFT - TLB_ENTRY_SHIFT;
    const TLB_SLOT_BYTES_MASK: i32 = ((TLB_ENTRIES_PER_MODE - 1) << TLB_ENTRY_SHIFT) as i32;
    const TLB_TAG_EXEC: i32 = (TLB_EXEC_OFFSET + offset_of!(TlbEntry, tag)) as i32;
    const TLB_ADDEND_EXEC: i32 = (TLB_EXEC_OFFSET + offset_of!(TlbEntry, addend)) as i32;
    // `jump_cache_hash` in `native.rs`: rip ^ (rip >> bits), masked.
    const JUMP_HASH_FOLD_SHIFT: u8 = JUMP_CACHE_BITS as u8;
    // Caller-saved scratch the blocks keep nothing in.
    let (entry, page, phys, slot, block, valid) = (RDX, RSI, RDX, RSI, R8, R9);
    let (miss, other_block) = (a.label(), a.label());
    let start = a.here();
    a.alu_mi(CMP, mem(RSP, ICOUNT_SLOT), 0);
    a.jcc(NS, miss);
    a.mov_rr(page, CHAIN_RIP, true);
    a.alu_ri(AND, page, PAGE_BASE_MASK, true);
    // The successor is entered with its own page as the page base. Stored before the checks (a
    // miss leaves the block anyway, and the next entry sets it again).
    a.st(mem(RSP, PAGE_BASE_SLOT), page, 8);
    a.mov_rr(entry, CHAIN_RIP, false);
    a.shift_ri(SHR, entry, TLB_SLOT_SHIFT, false);
    a.alu_ri(AND, entry, TLB_SLOT_BYTES_MASK, false);
    a.cmp_mr(mem_idx(TLB_BASE, entry, 0, TLB_TAG_EXEC), page);
    a.jcc(NE, miss);
    // phys = rip + addend - ram_base, with the vCPU's code tag ORed in (`Cpu::chain_phys_bias`)
    a.ld(phys, mem_idx(TLB_BASE, entry, 0, TLB_ADDEND_EXEC));
    a.alu_rr(ADD, phys, CHAIN_RIP, true);
    a.alu_rm(SUB, phys, mem(CPU, offset_of!(Cpu, chain_phys_bias) as i32));
    a.mov_rr(slot, CHAIN_RIP, true);
    a.shift_ri(SHR, slot, JUMP_HASH_FOLD_SHIFT, true);
    a.alu_rr(XOR, slot, CHAIN_RIP, false);
    a.alu_ri(AND, slot, jump_cache_mask() as i32, false);
    a.shift_ri(SHL, slot, JUMP_ENTRY_SHIFT as u8, false);
    a.alu_rm(ADD, slot, mem(RSP, JUMP_CACHE_SLOT));
    a.cmp_mr(mem(slot, 0), CHAIN_RIP);
    a.jcc(NE, miss);
    a.cmp_mr(mem(slot, JUMP_ENTRY_PHYS_OFFSET as i32), phys);
    a.jcc(NE, other_block);
    // The slot may name a block whose page was written since (`Jit::valid`). An empty slot has a
    // physical address no guest page has, so it never gets here.
    a.ld(block, mem(slot, JUMP_ENTRY_BLOCK_OFFSET as i32));
    a.ld(valid, mem(RSP, VALID_SLOT));
    a.cmp_m8_imm(mem_idx(valid, block, 0, 0), 0);
    a.jcc(E, miss);
    count_transition(a, Transition::StubHit);
    a.jmp_mem(mem(slot, JUMP_ENTRY_CODE_OFFSET as i32));
    a.bind(miss);
    count_transition(a, Transition::StubMiss);
    a.alu_mi(SUB, mem(RSP, ICOUNT_SLOT), 1);
    a.st(mem(CPU, offset_of!(Cpu, rip) as i32), CHAIN_RIP, 8);
    a.mov_imm(RAX, 1 << EXIT_COUNT_SHIFT);
    a.jmp_abs(exit_ok);
    a.bind(other_block);
    enter_straddler(a, slot, phys, miss);
    start
}

/// The chain stub's way into a block that straddles the end of its page: with `slot` a jump cache
/// slot for `CHAIN_RIP` whose physical address is not `phys`, jumps to `miss` unless they differ
/// only by `STRADDLER_TAG` and the exec TLB still maps the page after `CHAIN_RIP`'s where the
/// block was decoded, the checks of `Jit::lookup_straddler`. The second page has to be looked at
/// on every entry: another address space, or a remap, may put another page behind the same first
/// one, and the block's bytes with it.
fn enter_straddler(a: &mut Asm, slot: u8, phys: u8, miss: Label) {
    const TLB_ENTRY_SHIFT: u8 = size_of::<TlbEntry>().trailing_zeros() as u8;
    const TLB_SLOT_SHIFT: u8 = PAGE_SHIFT - TLB_ENTRY_SHIFT;
    const TLB_SLOT_BYTES_MASK: i32 = ((TLB_ENTRIES_PER_MODE - 1) << TLB_ENTRY_SHIFT) as i32;
    const TLB_TAG_EXEC: i32 = (TLB_EXEC_OFFSET + offset_of!(TlbEntry, tag)) as i32;
    const TLB_ADDEND_EXEC: i32 = (TLB_EXEC_OFFSET + offset_of!(TlbEntry, addend)) as i32;
    let (next_page, value) = (R8, R9);
    a.ld(next_page, mem(slot, JUMP_ENTRY_PHYS_OFFSET as i32));
    a.alu_rr(XOR, next_page, phys, true);
    a.mov_imm(value, STRADDLER_TAG);
    a.alu_rr(CMP, next_page, value, true);
    a.jcc(NE, miss);
    a.mov_rr(next_page, CHAIN_RIP, true);
    a.alu_ri(AND, next_page, PAGE_BASE_MASK, true);
    a.alu_ri(ADD, next_page, PAGE_SIZE as i32, true);
    let entry = phys;
    a.mov_rr(entry, next_page, true);
    a.shift_ri(SHR, entry, TLB_SLOT_SHIFT, true);
    a.alu_ri(AND, entry, TLB_SLOT_BYTES_MASK, true);
    a.alu_rr(ADD, entry, TLB_BASE, true);
    a.cmp_mr(mem(entry, TLB_TAG_EXEC), next_page);
    a.jcc(NE, miss);
    a.ld(value, mem(entry, TLB_ADDEND_EXEC));
    a.alu_rr(ADD, value, next_page, true);
    let ram_base = next_page;
    a.ld(ram_base, mem(CPU, offset_of!(Cpu, ram_base) as i32));
    a.alu_rr(SUB, value, ram_base, true);
    a.shift_ri(SHR, value, PAGE_SHIFT, true);
    // The slot has the second page's physical number above the block's index.
    let (block, second_page) = (entry, next_page);
    a.ld(block, mem(slot, JUMP_ENTRY_BLOCK_OFFSET as i32));
    a.mov_rr(second_page, block, true);
    a.shift_ri(SHR, second_page, SLOT_BLOCK_BITS as u8, true);
    a.alu_rr(CMP, value, second_page, true);
    a.jcc(NE, miss);
    a.alu_ri(AND, block, SLOT_BLOCK_MASK as i32, false);
    a.ld(value, mem(RSP, VALID_SLOT));
    a.cmp_m8_imm(mem_idx(value, block, 0, 0), 0);
    a.jcc(E, miss);
    count_transition(a, Transition::StubHit);
    a.ld(value, mem(slot, JUMP_ENTRY_CODE_OFFSET as i32));
    a.jmp_reg(value);
}

/// `Gen::count_transition` for the stubs. Clobbers the host flags.
fn count_transition(a: &mut Asm, kind: Transition) {
    if let Some(offset) = transitions::counter_offset(kind) {
        a.inc_m64(mem(CPU, offset as i32));
    }
}

/// The direct tier's `prologue`, for the same `base` (a host address, not biased): the trampoline
/// for `HostMmu::run` first, then stubs of its own.
#[cfg(host_mmu)]
pub(crate) fn direct_prologue(base: u64) -> Prologue {
    prologue_for(base, true)
}

/// `addrs` for a `direct_prologue`: what makes `compile_block` generate direct code.
#[cfg(host_mmu)]
pub(crate) fn direct_addrs(prologue: &Prologue, chaining: bool) -> Addrs {
    addrs(prologue, chaining)
}

pub(crate) fn addrs(prologue: &Prologue, chaining: bool) -> Addrs {
    Addrs {
        exec: helpers::helper_exec as *const () as usize as u64,
        ld: helpers::helper_load_via_out as *const () as usize as u64,
        st: helpers::helper_store_x64 as *const () as usize as u64,
        ld_stack: helpers::helper_load_stack_via_out as *const () as usize as u64,
        st_stack: helpers::helper_store_stack_x64 as *const () as usize as u64,
        cond: helpers::helper_cond as *const () as usize as u64,
        whole_vector: helpers::helper_whole_vector as *const () as usize as u64,
        materialize_flags: helpers::helper_materialize_flags as *const () as usize as u64,
        rdtsc: helpers::helper_rdtsc as *const () as usize as u64,
        pause: helpers::helper_pause as *const () as usize as u64,
        sti: helpers::helper_sti as *const () as usize as u64,
        rotate_flags: helpers::helper_set_rotate_flags as *const () as usize as u64,
        vector_features: super::emit_x64::HostVectorFeatures::detect(),
        exit_ok: prologue.exit_ok,
        exit_fail: prologue.exit_fail,
        chain: if chaining { prologue.chain } else { 0 },
        pinned_call: prologue.pinned_call,
        pure_call: prologue.pure_call,
        flags: prologue.flags,
        arm_float: prologue.arm_float,
        displaced_probe: prologue.displaced_probe,
        direct: prologue.opmask_expansion.is_some(),
        opmask_expansion: prologue.opmask_expansion,
    }
}

/// Every host address a block compiled against `addrs` may name in a relocation
/// (`jit/reloc.rs`), in an order fixed by this build: the persistent cache stores a relocation as
/// an index into this list and finds the address again in the next process, where the prologue
/// copies and the binary are elsewhere. Only append to it, and keep it in step with `Addrs`.
pub(crate) fn relocation_symbols(addrs: &Addrs) -> Vec<u64> {
    let mut symbols = vec![
        addrs.exec,
        addrs.ld,
        addrs.st,
        addrs.ld_stack,
        addrs.st_stack,
        addrs.cond,
        addrs.whole_vector,
        addrs.materialize_flags,
        addrs.rdtsc,
        addrs.pause,
        addrs.rotate_flags,
        addrs.exit_ok,
        addrs.exit_fail,
        addrs.chain,
    ];
    symbols.extend(helpers::relocation_statics());
    symbols.push(addrs.pinned_call);
    symbols.push(addrs.flags);
    symbols.push(addrs.sti);
    symbols.push(addrs.arm_float);
    symbols.extend(addrs.displaced_probe);
    symbols.push(addrs.pure_call);
    symbols
}

/// Whether the blocks of code tag `tag` run on the host's floating point unchecked.
pub(crate) fn host_float_blocks(tag: u64) -> bool {
    Cpu::host_float_blocks(tag)
}

/// Generates host code for one block placed at `addr`, which must be its final address
/// (`jmp_abs` encodes displacements relative to it). Returns the code and the number of
/// instructions lowered inline. `insns` must outlive the code, which points into it.
/// `exclusive_loops` is the aarch64 generator's; locked instructions here are the host's own.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_block(
    addr: u64,
    addrs: &Addrs,
    insns: &[Insn],
    rips: &[u64],
    end_rip: u64,
    ordered: bool,
    _exclusive_loops: bool,
    shadow_stack: bool,
    host_float: bool,
    resolve: ResolveTarget,
    scratch: &mut Scratch,
) -> CompiledBlock {
    debug_assert!(
        !(addrs.direct && shadow_stack),
        "the shadow stack's accesses go by the soft TLB (`Cpu::runs_direct`)"
    );
    let mut generator = Gen::reusing(addr, addrs, insns, core::mem::take(scratch));
    generator.ordered_memory = ordered;
    generator.host_float = host_float;
    generator.shadow_stack = shadow_stack;
    generator.resolve = resolve;
    #[cfg(jit_profile)]
    if !addrs.direct {
        // It counts in host memory the VM does not map.
        generator.a.recorder.profile = Some(super::profile::BlockProfile::for_block(insns, rips));
    }
    generator.compile(rips, end_rip);
    let compiled = CompiledBlock {
        #[cfg(jit_profile)]
        profile: generator
            .a
            .recorder
            .finish(&generator.a.code, host_instruction_length),
        code: core::mem::take(&mut generator.a.code),
        inlined: generator.inlined,
        body_offset: 0,
        links: core::mem::take(&mut generator.links),
        flag_records_skipped: generator.flag_records_skipped,
        relocs: core::mem::take(&mut generator.a.relocs),
        #[cfg(host_mmu)]
        fault_sites: fault_sites(&generator.a),
    };
    *scratch = generator.into_scratch();
    compiled
}

/// `CompiledBlock::fault_sites` of a finished block. Code is emitted front to back, so they
/// increase.
#[cfg(host_mmu)]
fn fault_sites(a: &Asm) -> Vec<super::host_mmu::FaultSite> {
    let sites = a.faults.iter().map(|fault| super::host_mmu::FaultSite {
        start: fault.start as u32,
        end: fault.end as u32,
        recovery: a
            .label_offset(fault.recovery)
            .expect("bound by `emit_slows`"),
    });
    sites.collect()
}

/// `Recorder::finish`'s `measure`. The guest decoder reads the host's instructions as well.
#[cfg(jit_profile)]
fn host_instruction_length(code: &[u8]) -> Option<(usize, bool)> {
    use crate::cpu::decode::{CodeMode, decode_in_mode};
    const MAX_INSTRUCTION_BYTES: usize = 15;
    let code = &code[..code.len().min(MAX_INSTRUCTION_BYTES)];
    let insn = decode_in_mode(code, CodeMode::Long64).ok()?;
    Some((insn.len as usize, true))
}

const JMP_REL32_BYTES: i64 = 5;
/// A link slot is a `jmp rel32` or `js rel32` (`emit_x64::Gen::link_slot`), taken to begin one byte
/// before its displacement; only the displacement is
/// rewritten, as one aligned 32-bit store.
pub(crate) const LINK_WORD_OFFSET: usize = 1;

/// The displacement that makes the slot at `site` (its opcode byte) jump to `destination`, or
/// `None` when it does not fit (the buffer is far smaller than 2 GiB, so only a corrupt address).
pub(crate) fn link_word(site: u64, destination: u64) -> Option<u32> {
    let rel = i32::try_from(destination as i64 - (site as i64 + JMP_REL32_BYTES)).ok()?;
    Some(rel as u32)
}

/// The displacement of an unlinked slot: zero, a jump to the next instruction, which is the chain
/// stub sequence.
pub(crate) fn unlink_word() -> u32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    const SITE: u64 = 0x7000_0000_0000;

    /// What a wrapper returns when the stub left the record to Rust.
    const FALLBACK_MARKER: u64 = 0xfa11_bac4;
    /// Where the wrappers start in the test's code buffer, past the prologue.
    const WRAPPERS: usize = 0x4000;
    const WRAPPER_BYTES: usize = 64;

    /// The prologue at the start of an executable buffer, followed by one wrapper per condition
    /// code, `extern "C" fn(cpu) -> u64`: 1 or 0 for whether the condition holds on the host
    /// flags `flags_stub` set, or `FALLBACK_MARKER` when it returned rcx = 0.
    fn flags_stub_wrappers() -> crate::sys::ExecMem {
        let memory = crate::sys::ExecMem::new(WRAPPERS + 16 * WRAPPER_BYTES).unwrap();
        let prologue = prologue(memory.base());
        assert!(prologue.code.len() <= WRAPPERS);
        memory.write_bytes(0, &prologue.code);
        for cc in 0..16u8 {
            let at = WRAPPERS + cc as usize * WRAPPER_BYTES;
            let mut a = Asm::new(memory.base() + at as u64);
            let fallback = a.label();
            a.push(CPU);
            a.mov_rr(CPU, ARGS[0], true);
            a.call_abs(prologue.flags);
            a.jrcxz_to(fallback);
            a.mov_imm(RAX, 0);
            a.setcc(cc, RAX);
            a.pop(CPU);
            a.ret();
            a.bind(fallback);
            a.mov_imm(RAX, FALLBACK_MARKER);
            a.pop(CPU);
            a.ret();
            a.finish();
            assert!(a.code.len() <= WRAPPER_BYTES);
            memory.write_bytes(at, &a.code);
        }
        memory
    }

    #[test]
    fn the_flags_stub_matches_the_interpreter_for_every_record() {
        use crate::cpu::flags::LazyFlagsOp::*;
        use crate::cpu::flags::RESERVED_ONE;
        /// Condition codes 0xa and 0xb (p, np) read PF, which the stub gets right only from an
        /// `Eflags` record; the generator sends them to Rust otherwise.
        const PARITY: [u8; 2] = [0xa, 0xb];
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
        let _turn = crate::jit::serialize_jit_tests();
        let memory = flags_stub_wrappers();
        let wrapper = |cc: u8| -> extern "C" fn(*mut Cpu) -> u64 {
            let address = memory.base() as usize + WRAPPERS + cc as usize * WRAPPER_BYTES;
            unsafe { core::mem::transmute(address) }
        };
        let mut harness = crate::testkit::Harness::new(&[]);
        let cpu = &mut harness.cpu;
        for op in [Eflags, Add, Adc, Sub, Sbb, Logic, Inc, Dec, SzpCfOf] {
            for size in [1u8, 2, 4, 8] {
                for dst in VALUES {
                    for src in VALUES {
                        let eflags = (dst ^ src.rotate_left(7)) & 0x3f_7fd7 | RESERVED_ONE;
                        for cc in 0..16u8 {
                            cpu.lazy_op = op;
                            cpu.lazy_size = size;
                            cpu.lazy_dst = dst;
                            cpu.lazy_src = src;
                            cpu.lazy_src2 = 1;
                            cpu.eflags = eflags;
                            let holds = cpu.condition_holds(cc) as u64;
                            let got = wrapper(cc)(cpu);
                            if matches!(op, Adc | Sbb | SzpCfOf) {
                                assert_eq!(got, FALLBACK_MARKER, "{op:?} goes to Rust");
                            } else if op == Eflags || !PARITY.contains(&cc) {
                                assert_eq!(
                                    got, holds,
                                    "cc {cc:#x} {op:?} size {size} dst {dst:#x} src {src:#x}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_link_to_the_next_instruction_after_the_jump_is_displacement_zero() {
        assert_eq!(link_word(SITE, SITE + 5), Some(0));
        assert_eq!(
            unlink_word(),
            0,
            "unlinked is the same jump to the same place"
        );
    }

    #[test]
    fn displacements_count_from_the_end_of_the_five_byte_jump() {
        assert_eq!(link_word(SITE, SITE + 5 + 0x100), Some(0x100));
        assert_eq!(link_word(SITE, SITE), Some((-5i32) as u32));
        assert_eq!(link_word(SITE, SITE - 0x100), Some((-0x105i32) as u32));
    }

    #[test]
    fn links_reach_two_gibibytes_either_way_and_no_further() {
        assert!(link_word(SITE, SITE + 5 + i32::MAX as u64).is_some());
        assert_eq!(link_word(SITE, SITE + 6 + i32::MAX as u64), None);
        assert!(link_word(SITE, SITE + 5 - (1 << 31)).is_some());
        assert_eq!(link_word(SITE, SITE + 4 - (1 << 31)), None);
    }

    #[test]
    fn the_patched_word_is_the_displacement_after_the_opcode_byte() {
        assert_eq!(LINK_WORD_OFFSET, 1);
        assert_eq!(super::super::emit_x64::LINK_JMP.len(), LINK_WORD_OFFSET);
        assert_eq!(
            super::super::emit_x64::LINK_JMP[0],
            JMP_REL32_OPCODE_FOR_TEST
        );
    }

    const JMP_REL32_OPCODE_FOR_TEST: u8 = 0xe9;
}
