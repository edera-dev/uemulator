//! Runs of pushes and pops, which the aarch64 generator lowers behind one TLB probe
//! (`stack_run`): random runs with register instructions among them, on one mapped page whose
//! neighbours fault, so that a run may fault at any of its slots.

use super::diff_tests::*;
use crate::cpu::test_support::{PAGE, PTE_PRESENT_WRITABLE_USER, PageTables};
use crate::testkit::*;

/// The page the stack is on, low enough for a disp32.
const STACK_PAGE: u64 = 0x7000_1000;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const HLT: u8 = 0xf4;
const CR4_OSFXSR: u64 = 1 << 9;

/// `or byte ptr [STACK_PAGE + 0x800], 0`: the page's TLB entry is there before the run, for
/// reads and writes.
const TOUCH_STACK_PAGE: [u8; 8] = [0x80, 0x0c, 0x25, 0x00, 0x18, 0x00, 0x70, 0x00];
/// The same as a `cmp`: an entry that stores must miss (`TLB_TAG_READ_ONLY`), at any alignment,
/// or the page would not become dirty.
const READ_STACK_PAGE: [u8; 8] = [0x80, 0x3c, 0x25, 0x00, 0x18, 0x00, 0x70, 0x00];

fn map_stack_page(harness: &mut Harness) {
    seed_registers_and_memory(harness);
    harness.cpu.cr4 |= CR4_OSFXSR;
    let mut tables = PageTables::new(&mut harness.cpu);
    let code_page = CODE_BASE & !(PAGE - 1);
    for (page, physical) in [(code_page, code_page), (STACK_PAGE, SCRATCH)] {
        tables.map_4k(&mut harness.cpu, page, physical, PTE_PRESENT_WRITABLE_USER);
    }
}

fn any_register(rng: &mut Rng) -> u8 {
    rng.below(16) as u8
}

fn any_but_rsp(rng: &mut Rng) -> u8 {
    match any_register(rng) {
        RSP => RBP,
        register => register,
    }
}

/// REX.W with R and B for `reg` and `rm`, `opcode`, and the ModRM of the register form.
fn wide(opcode: u8, reg: u8, rm: u8) -> Vec<u8> {
    vec![
        0x48 | (reg >> 3) << 2 | rm >> 3,
        opcode,
        0xc0 | (reg & 7) << 3 | rm & 7,
    ]
}

fn embedded(opcode: u8, register: u8) -> Vec<u8> {
    vec![0x40 | register >> 3, opcode | register & 7]
}

fn stack_instruction(rng: &mut Rng) -> Vec<u8> {
    match rng.below(20) {
        0 => vec![0x6a, rng.next() as u8],
        1 => vec![0x68, rng.next() as u8, 0x34, 0x12, rng.next() as u8],
        2 => vec![0x6a, 0],
        3 => vec![0xc9],
        // push rsp, pop rsp
        4 => vec![*rng.pick(&[0x54, 0x5c])],
        5..=11 => embedded(0x50, any_but_rsp(rng)),
        _ => embedded(0x58, any_but_rsp(rng)),
    }
}

fn register_instruction(rng: &mut Rng) -> Vec<u8> {
    let (source, written) = (any_register(rng), any_but_rsp(rng));
    match rng.below(12) {
        0..=2 => wide(0x89, source, written),
        3 => wide(0x8b, written, source),
        // add, or, and, sub, xor, cmp, test
        4 | 5 => wide(
            *rng.pick(&[0x01, 0x09, 0x21, 0x29, 0x31, 0x39, 0x85]),
            source,
            written,
        ),
        // Without REX: ah, ch, dh and bh too.
        6 => vec![
            *rng.pick(&[0x88, 0x28, 0x30, 0x38, 0x84]),
            0xc0 | rng.next() as u8 & 0x3f,
        ],
        // movzx, movsx r32, r8
        7 => {
            let destination = [0, 1, 2, 3, 5, 6, 7][rng.below(7) as usize];
            let source = rng.next() as u8 & 7;
            vec![
                0x0f,
                *rng.pick(&[0xb6, 0xbe]),
                0xc0 | destination << 3 | source,
            ]
        }
        // movsxd
        8 => wide(0x63, written, source),
        // lea written, [rsp + disp8]
        9 => vec![
            0x48 | (written >> 3) << 2,
            0x8d,
            0x44 | (written & 7) << 3,
            0x24,
            rng.next() as u8,
        ],
        // cmp or add r32, imm8
        10 => vec![
            0x83,
            *rng.pick(&[0xf8, 0xc0]) | [0, 1, 3, 6][rng.below(4) as usize],
            0x7f,
        ],
        // xor r32, r32
        _ => {
            let register = [0, 1, 2, 3, 5, 6, 7][rng.below(7) as usize];
            vec![0x31, 0xc0 | register << 3 | register]
        }
    }
}

fn random_run(rng: &mut Rng) -> Vec<u8> {
    let mut code = match rng.below(4) {
        0 => READ_STACK_PAGE.to_vec(),
        _ => TOUCH_STACK_PAGE.to_vec(),
    };
    if rng.below(2) == 0 {
        // movd xmm1, ecx; pxor xmm2, xmm2: lanes that may still be in host registers only.
        code.extend([0x66, 0x0f, 0x6e, 0xc9, 0x66, 0x0f, 0xef, 0xd2]);
    }
    // Translations (`emit::Translation`) that the run and its fallback must keep right or drop.
    let around = rng.below(4);
    if around & 1 != 0 {
        // mov eax, [rbx+8]; mov [rbx+16], eax
        code.extend([0x8b, 0x43, 0x08, 0x89, 0x43, 0x10]);
    }
    if around & 2 != 0 {
        // mov eax, [rsp]; mov [rsp+4], eax
        code.extend([0x8b, 0x04, 0x24, 0x89, 0x44, 0x24, 0x04]);
    }
    // A flag record, and host flags, from before the run.
    let register = any_but_rsp(rng);
    code.extend(match rng.below(5) {
        // inc r64; shl r64, 3
        0 => wide(0xff, 0, register),
        1 => [wide(0xc1, 4, register), vec![3]].concat(),
        _ => wide(*rng.pick(&[0x39, 0x01, 0x85]), register, RBX),
    });
    for _ in 0..1 + rng.below(9) {
        if rng.below(3) == 0 {
            code.extend(register_instruction(rng));
        }
        code.extend(stack_instruction(rng));
    }
    if rng.below(2) == 0 {
        // sub rsp, 24; setb al; jz over the inc; inc ecx
        code.extend([0x48, 0x83, 0xec, 0x18]);
    }
    code.extend([0x0f, 0x92, 0xc0, 0x74, 0x02, 0xff, 0xc1]);
    if around & 1 != 0 {
        // mov esi, [rbx+24]; mov [rbx+20], esi
        code.extend([0x8b, 0x73, 0x18, 0x89, 0x73, 0x14]);
    }
    if around & 2 != 0 {
        // mov edi, [rsp+8]; mov [rsp], edi
        code.extend([0x8b, 0x7c, 0x24, 0x08, 0x89, 0x3c, 0x24]);
    }
    // movd edx, xmm1
    code.extend([0x66, 0x0f, 0x7e, 0xca, HLT]);
    code
}

/// Slots at both ends and in the middle of the page, and addresses off their alignment.
fn stack_pointer(rng: &mut Rng) -> u64 {
    let offset = match rng.below(8) {
        0 | 1 => 8 * rng.below(8),
        2 | 3 => PAGE - 8 * rng.below(8),
        4 => rng.below(PAGE),
        _ => 0x400 + 8 * rng.below(16),
    };
    STACK_PAGE + offset
}

const RUNS: u64 = 3000;

#[test]
fn random_stack_runs_match_the_interpreter() {
    let mut rng = Rng(0x5eed_0f57_ac5e_ed01);
    let mut halted = 0;
    for run in 0..RUNS {
        let code = random_run(&mut rng);
        let (rsp, rbp) = (stack_pointer(&mut rng), stack_pointer(&mut rng));
        let result = run_serialized(&code, |harness| {
            map_stack_page(harness);
            harness.cpu.gpr[RBX as usize] = STACK_PAGE + 0x600;
            harness.cpu.gpr[RSP as usize] = rsp;
            harness.cpu.gpr[RBP as usize] = rbp;
        });
        if let Some(difference) = difference_in(&result, HOT_RAM) {
            panic!("run {run}, rsp {rsp:#x}, rbp {rbp:#x}, code {code:02x?}: {difference}");
        }
        halted += u64::from(result.interpreter_stop == Stop::Halted);
    }
    // Both ends of a run are worth testing: the fast path and the faults.
    assert!((RUNS / 2..RUNS * 9 / 10).contains(&halted), "{halted}");
}

/// The same with threads' ordering, where each slot is its own `ldapr` or `stlr`.
#[test]
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn random_stack_runs_match_the_interpreter_with_ordered_memory() {
    let _guard = super::serialize_jit_tests();
    let mut rng = Rng(0x5eed_0f57_ac5e_ed02);
    for run in 0..RUNS {
        let code = random_run(&mut rng);
        let (rsp, rbp) = (stack_pointer(&mut rng), stack_pointer(&mut rng));
        let prepare = |harness: &mut Harness| {
            map_stack_page(harness);
            harness.cpu.gpr[RBX as usize] = STACK_PAGE + 0x600;
            harness.cpu.gpr[RSP as usize] = rsp;
            harness.cpu.gpr[RBP as usize] = rbp;
            harness.cpu.ordered_memory = true;
        };
        let mut interpreter = Harness::new(&code);
        prepare(&mut interpreter);
        let interpreter_stop = interpreter.run(1000);
        let mut jitted = Harness::new(&code);
        if !jitted.enable_jit() {
            return;
        }
        prepare(&mut jitted);
        jitted.cpu.jit.as_mut().unwrap().set_ordered_memory(true);
        let jit_stop = jitted.run(1000);
        let result = Differential {
            interpreter,
            interpreter_stop,
            jit: Some((jitted, jit_stop)),
        };
        if let Some(difference) = difference_in(&result, HOT_RAM) {
            panic!("run {run}, rsp {rsp:#x}, rbp {rbp:#x}, code {code:02x?}: {difference}");
        }
    }
}

/// A run over the code after it, the patched slot being each of the run's in turn: the block is
/// left after the push that wrote it, with the later ones still to run.
#[test]
fn a_run_of_pushes_over_the_following_code_runs_the_new_code() {
    // push rbx; mov rax, rsp; push rcx; xor edx, edx; push rsi; mov dl, 1; hlt; nops
    const RUN: [u8; 11] = [
        0x53, 0x48, 0x89, 0xe0, 0x51, 0x31, 0xd2, 0x56, 0xb2, 0x01, HLT,
    ];
    const RUN_BYTES: u64 = 8;
    // mov dl, 7; hlt; nops
    const NEW_CODE: u64 = 0x9090_9090_90f4_07b2;
    const NOPS: u64 = 0x9090_9090_9090_9090;
    let code = [&RUN[..], &[0x90; 32]].concat();
    for slot in 1..=3 {
        let result = check_with(&code, |harness| {
            seed_registers_and_memory(harness);
            harness.cpu.gpr[RSP as usize] = CODE_BASE + RUN_BYTES + 8 * slot;
            for (pushed, register) in [(1, 3), (2, 1), (3, 6)] {
                harness.cpu.gpr[register] = if pushed == slot { NEW_CODE } else { NOPS };
            }
        });
        assert_eq!(result.interpreter.cpu.gpr[2] & 0xff, 7, "slot {slot}");
    }
}
