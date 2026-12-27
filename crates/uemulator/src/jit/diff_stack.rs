//! Runs of pushes and pops, which the aarch64 generator lowers behind one TLB probe
//! (`stack_run`): random runs with register instructions among them, on one mapped page whose
//! neighbours fault, so that a run may fault at any of its slots.

use super::diff_tests::*;
use crate::cpu::CR0_WP;
use crate::cpu::cet::{CET_SH_STK_EN, CR4_CET};
use crate::cpu::test_support::{
    PAGE, PTE_A, PTE_D, PTE_P, PTE_PRESENT_WRITABLE_USER, PTE_W, PageTables,
};
use crate::testkit::*;

/// The page the stack is on, low enough for a disp32.
const STACK_PAGE: u64 = 0x7000_1000;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const R12: u8 = 12;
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
    let runs = RUNS / fewer_rounds();
    for run in 0..runs {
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
    assert!((runs / 2..runs * 9 / 10).contains(&halted), "{halted}");
}

/// `code` on both engines with threads' ordering, where each slot of a run is its own `ldapr` or
/// `stlr`; `None` without a JIT.
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn run_ordered(code: &[u8], prepare: impl Fn(&mut Harness)) -> Option<Differential> {
    let mut interpreter = Harness::new(code);
    prepare(&mut interpreter);
    interpreter.cpu.ordered_memory = true;
    let interpreter_stop = interpreter.run(1000);
    let mut jitted = Harness::new(code);
    if !jitted.enable_jit() {
        return None;
    }
    prepare(&mut jitted);
    jitted.cpu.ordered_memory = true;
    jitted.cpu.jit.as_mut().unwrap().set_ordered_memory(true);
    let jit_stop = jitted.run(1000);
    Some(Differential {
        interpreter,
        interpreter_stop,
        jit: Some((jitted, jit_stop)),
    })
}

#[test]
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn random_stack_runs_match_the_interpreter_with_ordered_memory() {
    with_ordered_fallbacks(check_ordered_stack_runs);
}

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn check_ordered_stack_runs(missing_features: &str) {
    let runs = if missing_features.is_empty() {
        RUNS
    } else {
        RUNS / 4
    } / fewer_rounds();
    let _guard = super::serialize_jit_tests();
    let mut rng = Rng(0x5eed_0f57_ac5e_ed02);
    for run in 0..runs {
        let code = random_run(&mut rng);
        let (rsp, rbp) = (stack_pointer(&mut rng), stack_pointer(&mut rng));
        let Some(result) = run_ordered(&code, |harness| {
            map_stack_page(harness);
            harness.cpu.gpr[RBX as usize] = STACK_PAGE + 0x600;
            harness.cpu.gpr[RSP as usize] = rsp;
            harness.cpu.gpr[RBP as usize] = rbp;
        }) else {
            return;
        };
        if let Some(difference) = difference_in(&result, HOT_RAM) {
            panic!(
                "{missing_features}: run {run}, rsp {rsp:#x}, rbp {rbp:#x}, code {code:02x?}: {difference}"
            );
        }
    }
}

const PUSH_RUNS: [&[u8]; 2] = [&[0x50], &[0x50, 0x51, 0x56]];
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
const POP_RUNS: [&[u8]; 2] = [&[0x58], &[0x58, 0x59, 0x5e]];

/// Pops of which the last one faults, after one overwrote the register that the flags' record is
/// of. A direct block does the first ones before it knows.
#[test]
fn pops_that_fault_late_keep_the_flags_of_a_register_they_overwrote() {
    for code in [
        // inc rdi; pop rdi; pop rcx; hlt
        &[0x48, 0xff, 0xc7, 0x5f, 0x59, 0xf4][..],
        // cmp rcx, rdi; pop rdi; pop rcx; pop rdx; hlt
        &[0x48, 0x39, 0xf9, 0x5f, 0x59, 0x5a, 0xf4],
        // add rbx, rsi; pop rsi; pop rbx; pop rdx; hlt
        &[0x48, 0x01, 0xf3, 0x5e, 0x5b, 0x5a, 0xf4],
    ] {
        for slots_before_the_end in 1..=2 {
            let result = run_serialized(code, |harness| {
                map_stack_page(harness);
                harness.cpu.gpr[RSP as usize] = STACK_PAGE + PAGE - 8 * slots_before_the_end;
                harness.cpu.gpr[RDI as usize] = u64::MAX;
            });
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!("{code:02x?}, {slots_before_the_end} slots: {difference}");
            }
        }
    }
}

/// What the probe of a run must refuse though the page itself hits: a last slot that reaches into
/// the next page, which is not mapped, and with threads a slot across a 16-byte granule, which
/// faults in the host's `stlr` and `ldapr`.
#[test]
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn misaligned_stack_runs_match_the_interpreter() {
    const ACROSS_THE_END: u64 = PAGE + 4;
    const ACROSS_A_GRANULE: u64 = 0x404;
    for ordered in [false, true] {
        for (runs, popped) in [(PUSH_RUNS, 0), (POP_RUNS, 8)] {
            for run in runs {
                // `top` is the end of the highest slot either way.
                let pops = run.len() as u64 * popped;
                for (top, faults) in [(ACROSS_THE_END, true), (ACROSS_A_GRANULE, false)] {
                    let code = [&TOUCH_STACK_PAGE[..], run, &[HLT]].concat();
                    let prepare = |harness: &mut Harness| {
                        map_stack_page(harness);
                        harness.cpu.gpr[RSP as usize] = STACK_PAGE + top - pops;
                    };
                    let result = if ordered {
                        let _guard = super::serialize_jit_tests();
                        match run_ordered(&code, prepare) {
                            Some(result) => result,
                            None => return,
                        }
                    } else {
                        run_serialized(&code, prepare)
                    };
                    let case = format!("ordered {ordered}, run {run:02x?}, top {top:#x}");
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!("{case}: {difference}");
                    }
                    assert_eq!(result.interpreter_stop != Stop::Halted, faults, "{case}");
                }
            }
        }
    }
}

/// Pushes to a page the TLB holds for reading only, and to a shadow-stack page it holds for
/// shadow-stack accesses only: the tag names the right page, and only its rights bits
/// (`TLB_TAG_READ_ONLY`, `TLB_TAG_SHADOW_STACK`) keep the run from writing it.
#[test]
fn pushes_to_pages_an_ordinary_store_may_not_write_fault() {
    const SSP: u64 = STACK_PAGE + 0xc00;
    // call over; nop; over: with a shadow stack in use, its push puts the shadow-stack entry into
    // the TLB. (A call to the next instruction, displacement 0, pushes nothing there.)
    const CALL_OVER: [u8; 6] = [0xe8, 1, 0, 0, 0, 0x90];
    // mov rsp, rbx
    const SWITCH_STACK: [u8; 3] = [0x48, 0x89, 0xdc];
    for (first, shadow) in [(&READ_STACK_PAGE[..], false), (&CALL_OVER[..], true)] {
        for run in PUSH_RUNS {
            let code = [first, &SWITCH_STACK, run, &[HLT]].concat();
            let result = run_serialized(&code, |harness| {
                seed_registers_and_memory(harness);
                let mut tables = PageTables::new(&mut harness.cpu);
                let ordinary_stack = STACK_PAGE - 2 * PAGE;
                let code_page = CODE_BASE & !(PAGE - 1);
                for (page, physical, flags) in [
                    (code_page, code_page, PTE_P | PTE_W),
                    (ordinary_stack, SCRATCH + PAGE, PTE_P | PTE_W),
                    // Read-only and dirty under writable tables: a shadow-stack page too.
                    (STACK_PAGE, SCRATCH, PTE_P | PTE_A | PTE_D),
                ] {
                    let upper = PTE_P | PTE_W;
                    let levels = [upper, upper, upper, flags];
                    tables.map(&mut harness.cpu, page, physical, &levels);
                }
                harness.cpu.cr0 |= CR0_WP;
                if shadow {
                    harness.cpu.cr4 |= CR4_CET;
                    harness.cpu.cet.s_cet = CET_SH_STK_EN;
                    harness.cpu.cet.ssp = SSP;
                }
                harness.cpu.gpr[RSP as usize] = ordinary_stack + 0x800;
                harness.cpu.gpr[RBX as usize] = STACK_PAGE + 0x400;
            });
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!("shadow {shadow}, run {run:02x?}: {difference}");
            }
            assert_eq!(result.interpreter.cpu.cr2, STACK_PAGE + 0x3f8);
            if shadow {
                assert_eq!(result.interpreter.cpu.cet.ssp, SSP - 8);
            }
            assert_ne!(result.interpreter_stop, Stop::Halted);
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

/// A run has no way out for an instruction the generator then refuses to lower, so `stack_step`
/// must know every refusal: an lea with an FS or GS prefix is one, and was left out of the code.
#[test]
fn register_instructions_with_a_segment_prefix_between_pops_all_run() {
    // cs, fs, gs
    const PREFIXES: [u8; 3] = [0x2e, 0x64, 0x65];
    let instructions: [&[u8]; 8] = [
        // lea r12d, [rbp+rax*8]
        &[0x44, 0x8d, 0x64, 0xc5, 0x00],
        // lea r12, [rip+16]
        &[0x4c, 0x8d, 0x25, 0x10, 0x00, 0x00, 0x00],
        // mov r12, rbp
        &[0x49, 0x89, 0xec],
        // add r12, rax
        &[0x49, 0x01, 0xc4],
        // xor r12d, 5
        &[0x41, 0x83, 0xf4, 0x05],
        // movzx r12d, bpl
        &[0x44, 0x0f, 0xb6, 0xe5],
        // movsxd r12, eax
        &[0x4c, 0x63, 0xe0],
        // mov r12d, 5
        &[0x41, 0xbc, 0x05, 0x00, 0x00, 0x00],
    ];
    for prefix in PREFIXES {
        for instruction in instructions {
            // push rax; push rbx; pop rcx; (prefixed instruction); pop r14; hlt
            let code = [&[0x50, 0x53, 0x59, prefix], instruction, &[0x41, 0x5e, HLT]].concat();
            let result = super::diff_tests::run_checked(&code, |h| {
                h.cpu.gpr[RAX] = 0x2c;
                h.cpu.gpr[RBP as usize] = SCRATCH;
                h.cpu.gpr[R12 as usize] = 0xff;
            });
            assert_eq!(result.interpreter_stop, Stop::Halted, "{code:02x?}");
        }
    }
}
