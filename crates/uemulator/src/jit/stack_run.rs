//! Runs of stack accesses the generators lower behind one TLB probe (`Gen::stack_run` in `emit.rs`
//! and `emit_x64.rs`, `emit_wasm::Gen::translation_slot`): which instructions belong to one, and
//! the bytes it covers.

use super::blocks::RegionPlan;
use super::lower::{self, ALU_ADC, ALU_CMP, ALU_SBB, has_segment_base};
use crate::cpu::decode::{CodeMode, Insn};

const RAX: u8 = 0;
const RSP: u8 = 4;
const MODRM_MOD_REGISTER: u8 = 3;
const REX_B: u8 = 1;
/// Bytes of one push or pop.
pub(super) const SLOT: i64 = 8;
/// Most bytes a run may cover: the last offset from its lowest slot that `ldapur` and `stlur`
/// reach, rounded down to a slot.
const MAX_SPAN: i64 = 248;
/// Most instructions of one run: its out-of-line fallback lowers all of them again.
const MAX_INSNS: usize = 24;

/// One instruction of a run.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum StackStep {
    PushRegister(u8),
    PushImmediate(i64),
    Pop(u8),
    /// `leave`, only as the first instruction: the run's addresses then start from rbp.
    Leave,
    /// A mov, lea, movzx, movsx or ALU instruction between registers and immediates, which writes
    /// this register if any: no memory, no fault, no helper, no carry-in, rsp not written.
    Compute(Option<u8>),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct StackRun {
    pub instructions: usize,
    /// Offset of the lowest slot from where the run starts (rsp, or rbp for `leave`).
    pub low: i64,
    /// Bytes from there to the end of the highest slot.
    pub span: i64,
    pub stores: bool,
    pub accesses: usize,
}

/// The run that starts at instruction `index` with a push, a pop or `leave` and ends with its last
/// access: 64-bit code only, never past an instruction that has another way in.
pub(super) fn stack_run(insns: &[Insn], plan: &RegionPlan, index: usize) -> Option<StackRun> {
    let mut run: Option<StackRun> = None;
    let mut offset = 0;
    for (count, insn) in insns[index..].iter().take(MAX_INSNS).enumerate() {
        if count > 0 && plan.joins[index + count] {
            break;
        }
        let (accessed, stores) = match stack_step(insn) {
            Some(StackStep::PushRegister(_) | StackStep::PushImmediate(_)) => {
                offset -= SLOT;
                (offset, true)
            }
            Some(StackStep::Pop(_)) => {
                offset += SLOT;
                (offset - SLOT, false)
            }
            Some(StackStep::Leave) if count == 0 => {
                offset = SLOT;
                (0, false)
            }
            Some(StackStep::Compute(_)) if count > 0 => continue,
            _ => break,
        };
        let before = run.unwrap_or(StackRun {
            instructions: 0,
            low: accessed,
            span: 0,
            stores: false,
            accesses: 0,
        });
        let low = before.low.min(accessed);
        let span = (before.low + before.span).max(accessed + SLOT) - low;
        if span > MAX_SPAN {
            break;
        }
        run = Some(StackRun {
            instructions: count + 1,
            low,
            span,
            stores: before.stores || stores,
            accesses: before.accesses + 1,
        });
    }
    run
}

/// What `insn` is in a run, or `None` if it ends one. `push rsp` and `pop rsp` do.
pub(super) fn stack_step(insn: &Insn) -> Option<StackStep> {
    if insn.mode != CodeMode::Long64 || insn.lock || insn.rep != 0 || insn.p66 || insn.addr32 {
        return None;
    }
    let named = embedded_register(insn);
    match insn.op {
        0x50..=0x57 if named != RSP => Some(StackStep::PushRegister(named)),
        0x58..=0x5f if named != RSP => Some(StackStep::Pop(named)),
        0x68 | 0x6a => Some(StackStep::PushImmediate(insn.imm)),
        0xc9 => Some(StackStep::Leave),
        _ => {
            let written = computes(insn)?;
            (written != Some(RSP)).then_some(StackStep::Compute(written))
        }
    }
}

fn embedded_register(insn: &Insn) -> u8 {
    (insn.op as u8 & 7) | (insn.rex & REX_B) << 3
}

/// The register a `StackStep::Compute` instruction writes; the outer `None` for any other. Every
/// form here is one the generator lowers inline without a slow path.
fn computes(insn: &Insn) -> Option<Option<u8>> {
    let register_form = insn.has_modrm && insn.md == MODRM_MOD_REGISTER;
    let size = if insn.op & 1 == 0 { 1 } else { insn.opsize };
    let register = |number, size| Some(lower::named_register(insn, number, size).0);
    let unless_compare = |row: u8, written| if row == ALU_CMP { None } else { written };
    Some(match insn.op {
        0x00..=0x3f if insn.op & 7 < 6 => {
            let row = (insn.op >> 3) as u8 & 7;
            if matches!(row, ALU_ADC | ALU_SBB) || insn.op & 7 < 4 && !register_form {
                return None;
            }
            let written = match insn.op & 7 {
                0 | 1 => register(insn.rm, size),
                2 | 3 => register(insn.reg, size),
                _ => Some(RAX),
            };
            unless_compare(row, written)
        }
        0x80 | 0x81 | 0x83 if register_form => {
            let row = insn.reg & 7;
            if matches!(row, ALU_ADC | ALU_SBB) {
                return None;
            }
            unless_compare(row, register(insn.rm, size))
        }
        0x84 | 0x85 if register_form => None,
        0xa8 | 0xa9 => None,
        0x88 | 0x89 if register_form => register(insn.rm, size),
        0x8a | 0x8b if register_form => register(insn.reg, size),
        0xc6 | 0xc7 if register_form && insn.reg & 7 == 0 => register(insn.rm, size),
        0xb0..=0xb7 => register(embedded_register(insn), 1),
        0xb8..=0xbf => Some(embedded_register(insn)),
        // `try_inline` leaves an lea with an FS or GS prefix to the interpreter.
        0x8d if insn.md != MODRM_MOD_REGISTER && !has_segment_base(insn) => Some(insn.reg),
        0x63 if register_form && insn.opsize == 8 => Some(insn.reg),
        0x1b6 | 0x1b7 | 0x1be | 0x1bf if register_form => Some(insn.reg),
        _ => return None,
    })
}

/// Whether a `StackStep::Compute` instruction may read or write `register`, going by every field
/// that could name it (a high-byte register counts as the one it is part of).
#[cfg(any(test, not(target_arch = "wasm32")))]
pub(super) fn mentions(insn: &Insn, register: u8) -> bool {
    [
        insn.reg,
        insn.rm,
        insn.base,
        insn.index,
        embedded_register(insn),
        RAX,
    ]
    .into_iter()
    .any(|named| named == register || (4..8).contains(&named) && named - 4 == register)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::decode::decode;

    fn run_of(code: &[u8]) -> Option<StackRun> {
        let mut insns = Vec::new();
        let mut rips = Vec::new();
        let mut at = 0;
        while at < code.len() {
            let insn = decode(&code[at..]).unwrap();
            rips.push(at as u64);
            at += insn.len as usize;
            insns.push(insn);
        }
        stack_run(&insns, &RegionPlan::of(&insns, &rips), 0)
    }

    #[test]
    fn a_prologue_is_one_run_up_to_its_last_push() {
        // push r15; mov r15, rdi; push rbp; mov rbp, rsp; push rbx; sub rsp, 40; push rax
        let run = run_of(&[
            0x41, 0x57, 0x49, 0x89, 0xff, 0x55, 0x48, 0x89, 0xe5, 0x53, 0x48, 0x83, 0xec, 0x28,
            0x50,
        ]);
        let expected = StackRun {
            instructions: 5,
            low: -24,
            span: 24,
            stores: true,
            accesses: 3,
        };
        assert_eq!(run, Some(expected));
    }

    #[test]
    fn pops_and_leave_start_at_offset_zero() {
        // leave; pop rbx and push 2; pop rsi; pop rdi
        for (code, instructions, low, span, stores) in [
            (&[0xc9, 0x5b][..], 2, 0, 16, false),
            (&[0x6a, 0x02, 0x5e, 0x5f], 3, -8, 16, true),
        ] {
            let expected = StackRun {
                instructions,
                low,
                span,
                stores,
                accesses: instructions,
            };
            assert_eq!(run_of(code), Some(expected), "{code:02x?}");
        }
    }

    #[test]
    fn what_can_fault_read_the_carry_or_move_rsp_ends_a_run() {
        // push rax, then: mov rax, [rbx]; adc rax, rbx; push rsp; pop rsp; mov rsp, rbp;
        // push ax; leave; then pop rcx
        for middle in [
            &[0x48, 0x8b, 0x03][..],
            &[0x48, 0x11, 0xd8],
            &[0x54],
            &[0x5c],
            &[0x48, 0x89, 0xec],
            &[0x66, 0x50],
            &[0xc9],
        ] {
            let code = [&[0x50][..], middle, &[0x59]].concat();
            assert_eq!(run_of(&code).unwrap().instructions, 1, "{middle:02x?}");
        }
        assert_eq!(run_of(&[0x48, 0x89, 0xd8, 0x50]), None);
    }

    #[test]
    fn high_byte_registers_count_as_the_register_they_are_part_of() {
        // mov ah, cl; movzx ecx, bh
        let ah = decode(&[0x88, 0xcc]).unwrap();
        assert_eq!(stack_step(&ah), Some(StackStep::Compute(Some(0))));
        let bh = decode(&[0x0f, 0xb6, 0xcf]).unwrap();
        assert_eq!(stack_step(&bh), Some(StackStep::Compute(Some(1))));
        assert!(mentions(&bh, 3));
    }
}
