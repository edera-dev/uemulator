//! A store into the code that is running, through every way the JITs have of storing. x86 runs the
//! new bytes from the next instruction on, wherever the store came from: this block, a block linked
//! from it, or another mapping of the page. Each generated store path must find that out for itself
//! (`Gen::defer_code_check` on aarch64), so each has its own line in `STORES`. A link into a block
//! that another block's store changed is `diff_cross_page`'s.

use super::diff_tests::*;
use crate::cpu::test_support::{PAGE, PTE_PRESENT_WRITABLE_USER, PageTables};
use crate::testkit::*;

const R12: usize = 12;

/// A store at rdi with the registers `prepare` sets, that turns the victims it covers into other
/// valid instructions.
struct Store {
    code: &'static [u8],
    bytes: u64,
    /// Where in the first victim it goes: a byte store can only change the immediate.
    offset: u64,
    aligned: bool,
}

const fn store(code: &'static [u8], bytes: u64, offset: u64, aligned: bool) -> Store {
    Store {
        code,
        bytes,
        offset,
        aligned,
    }
}

const STORES: &[Store] = &[
    // mov dword ptr [rdi], 0x10c48349
    store(&[0xc7, 0x07, 0x49, 0x83, 0xc4, 0x10], 4, 0, false),
    // mov word ptr [rdi], 0x10c4
    store(&[0x66, 0xc7, 0x07, 0xc4, 0x10], 2, 2, false),
    // mov byte ptr [rdi], 0x10
    store(&[0xc6, 0x07, 0x10], 1, 3, false),
    // mov [rdi], eax
    store(&[0x89, 0x07], 4, 0, false),
    // mov [rdi], rax
    store(&[0x48, 0x89, 0x07], 8, 0, false),
    // mov [rdi], r10w
    store(&[0x66, 0x44, 0x89, 0x17], 2, 2, false),
    // mov [rdi], r9b
    store(&[0x44, 0x88, 0x0f], 1, 3, false),
    // mov dh, 16; mov [rdi], dh
    store(&[0xb6, 0x10, 0x88, 0x37], 1, 3, false),
    // movbe [rdi], r11d
    store(&[0x44, 0x0f, 0x38, 0xf1, 0x1f], 4, 0, false),
    // movnti [rdi], rax
    store(&[0x48, 0x0f, 0xc3, 0x07], 8, 0, false),
    // seto byte ptr [rdi]
    store(&[0x0f, 0x90, 0x07], 1, 3, false),
    // add [rdi], edx
    store(&[0x01, 0x17], 4, 0, false),
    // sub [rdi], edx
    store(&[0x29, 0x17], 4, 0, false),
    // xor [rdi], edx
    store(&[0x31, 0x17], 4, 0, false),
    // or [rdi], edx
    store(&[0x09, 0x17], 4, 0, false),
    // and [rdi], r13b
    store(&[0x44, 0x20, 0x2f], 1, 3, false),
    // adc byte ptr [rdi], 5
    store(&[0x80, 0x17, 0x05], 1, 3, false),
    // sbb byte ptr [rdi], 5
    store(&[0x80, 0x1f, 0x05], 1, 3, false),
    // add word ptr [rdi], 0x500
    store(&[0x66, 0x81, 0x07, 0x00, 0x05], 2, 2, false),
    // inc byte ptr [rdi]
    store(&[0xfe, 0x07], 1, 3, false),
    // neg byte ptr [rdi]
    store(&[0xf6, 0x1f], 1, 3, false),
    // not byte ptr [rdi]
    store(&[0xf6, 0x17], 1, 3, false),
    // shl byte ptr [rdi], cl
    store(&[0xd2, 0x27], 1, 3, false),
    // rol byte ptr [rdi], 3
    store(&[0xc0, 0x07, 0x03], 1, 3, false),
    // bts dword ptr [rdi], 28
    store(&[0x0f, 0xba, 0x2f, 0x1c], 4, 0, false),
    // xadd [rdi], edx
    store(&[0x0f, 0xc1, 0x17], 4, 0, false),
    // xchg [rdi], eax
    store(&[0x87, 0x07], 4, 0, false),
    // mov eax, r14d; cmpxchg [rdi], r8d
    store(&[0x44, 0x89, 0xf0, 0x44, 0x0f, 0xb1, 0x07], 4, 0, false),
    // lock add [rdi], edx
    store(&[0xf0, 0x01, 0x17], 4, 0, false),
    // lock add [rdi], r9b
    store(&[0xf0, 0x44, 0x00, 0x0f], 1, 3, false),
    // lock inc byte ptr [rdi]
    store(&[0xf0, 0xfe, 0x07], 1, 3, false),
    // lock not byte ptr [rdi]
    store(&[0xf0, 0xf6, 0x17], 1, 3, false),
    // lock bts dword ptr [rdi], 28
    store(&[0xf0, 0x0f, 0xba, 0x2f, 0x1c], 4, 0, false),
    // lock xadd [rdi], edx
    store(&[0xf0, 0x0f, 0xc1, 0x17], 4, 0, false),
    // mov eax, r14d; lock cmpxchg [rdi], r8d
    store(
        &[0x44, 0x89, 0xf0, 0xf0, 0x44, 0x0f, 0xb1, 0x07],
        4,
        0,
        false,
    ),
    // mov eax, r14d; mov edx, eax; mov ecx, ebx; lock cmpxchg8b [rdi]
    store(
        &[
            0x44, 0x89, 0xf0, 0x89, 0xc2, 0x89, 0xd9, 0xf0, 0x0f, 0xc7, 0x0f,
        ],
        8,
        0,
        false,
    ),
    // mov rax, r15; mov rdx, r15; mov rcx, rbx; lock cmpxchg16b [rdi]
    store(
        &[
            0x4c, 0x89, 0xf8, 0x4c, 0x89, 0xfa, 0x48, 0x89, 0xd9, 0xf0, 0x48, 0x0f, 0xc7, 0x0f,
        ],
        16,
        0,
        true,
    ),
    // lea rsp, [rdi + 8]; push rax
    store(&[0x48, 0x8d, 0x67, 0x08, 0x50], 8, 0, false),
    // lea rsp, [rdi + 8]; push qword ptr [rsi]
    store(&[0x48, 0x8d, 0x67, 0x08, 0xff, 0x36], 8, 0, false),
    // lea rsp, [rdi + 2]; push r10w
    store(&[0x48, 0x8d, 0x67, 0x02, 0x66, 0x41, 0x52], 2, 2, false),
    // lea rsp, [rdi + 24]; push rax; push rbx; push rax
    store(&[0x48, 0x8d, 0x67, 0x18, 0x50, 0x53, 0x50], 24, 0, false),
    // mov rsp, rsi; pop qword ptr [rdi]
    store(&[0x48, 0x89, 0xf4, 0x8f, 0x07], 8, 0, false),
    // stosd
    store(&[0xab], 4, 0, false),
    // stosq
    store(&[0x48, 0xab], 8, 0, false),
    // movsd
    store(&[0xa5], 4, 0, false),
    // movsq
    store(&[0x48, 0xa5], 8, 0, false),
    // rep stosd
    store(&[0xf3, 0xab], 16, 0, false),
    // rep stosq
    store(&[0xf3, 0x48, 0xab], 32, 0, false),
    // mov ecx, 16; rep movsb
    store(&[0xb9, 0x10, 0x00, 0x00, 0x00, 0xf3, 0xa4], 16, 0, false),
    // mov ecx, 64; rep movsb
    store(&[0xb9, 0x40, 0x00, 0x00, 0x00, 0xf3, 0xa4], 64, 0, false),
    // rep movsq
    store(&[0xf3, 0x48, 0xa5], 32, 0, false),
    // mov [rdi], eax; mov [rdi + 4], eax
    store(&[0x89, 0x07, 0x89, 0x47, 0x04], 8, 0, false),
    // mov ecx, [rdi + 64]; mov [rdi], rax; mov ecx, [rdi + 32]
    store(
        &[0x8b, 0x4f, 0x40, 0x48, 0x89, 0x07, 0x8b, 0x4f, 0x20],
        8,
        0,
        false,
    ),
    // mov ecx, [rdi]; add [rdi + 4], edx; mov [rdi + 8], eax
    store(
        &[0x8b, 0x0f, 0x01, 0x57, 0x04, 0x89, 0x47, 0x08],
        12,
        0,
        false,
    ),
    // fild qword ptr [rsi]; fistp qword ptr [rdi]
    store(&[0xdf, 0x2e, 0xdf, 0x3f], 8, 0, false),
    // movq mm1, [rsi]; movq [rdi], mm1
    store(&[0x0f, 0x6f, 0x0e, 0x0f, 0x7f, 0x0f], 8, 0, false),
    // movq mm1, [rsi]; movntq [rdi], mm1
    store(&[0x0f, 0x6f, 0x0e, 0x0f, 0xe7, 0x0f], 8, 0, false),
    // movq mm1, [rsi]; pcmpeqd mm2, mm2; maskmovq mm1, mm2
    store(
        &[0x0f, 0x6f, 0x0e, 0x0f, 0x76, 0xd2, 0x0f, 0xf7, 0xca],
        8,
        0,
        false,
    ),
    // movd [rdi], xmm1
    store(&[0x66, 0x0f, 0x7e, 0x0f], 4, 0, false),
    // movq qword ptr [rdi], xmm1
    store(&[0x66, 0x0f, 0xd6, 0x0f], 8, 0, false),
    // movss [rdi], xmm1
    store(&[0xf3, 0x0f, 0x11, 0x0f], 4, 0, false),
    // movsd [rdi], xmm1
    store(&[0xf2, 0x0f, 0x11, 0x0f], 8, 0, false),
    // movlps [rdi], xmm1
    store(&[0x0f, 0x13, 0x0f], 8, 0, false),
    // movhps [rdi], xmm1
    store(&[0x0f, 0x17, 0x0f], 8, 0, false),
    // movdqu [rdi], xmm1
    store(&[0xf3, 0x0f, 0x7f, 0x0f], 16, 0, false),
    // movaps [rdi], xmm1
    store(&[0x0f, 0x29, 0x0f], 16, 0, true),
    // movntdq [rdi], xmm1
    store(&[0x66, 0x0f, 0xe7, 0x0f], 16, 0, true),
    // maskmovdqu xmm1, xmm2
    store(&[0x66, 0x0f, 0xf7, 0xca], 16, 0, false),
    // pextrb [rdi], xmm1, 3
    store(&[0x66, 0x0f, 0x3a, 0x14, 0x0f, 0x03], 1, 3, false),
    // pextrw [rdi], xmm1, 1
    store(&[0x66, 0x0f, 0x3a, 0x15, 0x0f, 0x01], 2, 2, false),
    // pextrd [rdi], xmm1, 1
    store(&[0x66, 0x0f, 0x3a, 0x16, 0x0f, 0x01], 4, 0, false),
    // pextrq [rdi], xmm1, 1
    store(&[0x66, 0x48, 0x0f, 0x3a, 0x16, 0x0f, 0x01], 8, 0, false),
    // extractps [rdi], xmm1, 2
    store(&[0x66, 0x0f, 0x3a, 0x17, 0x0f, 0x02], 4, 0, false),
    // vmovdqu [rdi], ymm1
    store(&[0xc5, 0xfe, 0x7f, 0x0f], 32, 0, false),
    // vextracti128 [rdi], ymm1, 1
    store(&[0xc4, 0xe3, 0x7d, 0x39, 0x0f, 0x01], 16, 0, false),
    // vpmaskmovd [rdi], ymm2, ymm1
    store(&[0xc4, 0xe2, 0x6d, 0x8e, 0x0f], 32, 0, false),
    // vmaskmovps [rdi], xmm2, xmm1
    store(&[0xc4, 0xe2, 0x69, 0x2e, 0x0f], 16, 0, false),
    // vmovdqu64 [rdi], zmm1
    store(&[0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x0f], 64, 0, false),
    // vmovdqu32 [rdi] {k1}, zmm1
    store(&[0x62, 0xf1, 0x7e, 0x49, 0x7f, 0x0f], 64, 0, false),
    // vextracti64x4 [rdi], zmm1, 1
    store(&[0x62, 0xf3, 0xfd, 0x48, 0x3b, 0x0f, 0x01], 32, 0, false),
    // vpcompressd [rdi] {k1}, xmm1
    store(&[0x62, 0xf2, 0x7d, 0x09, 0x8b, 0x0f], 16, 0, false),
    // kmovw k3, k1; vpscatterdd [rdi + 4*xmm3] {k3}, xmm1
    store(
        &[
            0xc5, 0xf8, 0x90, 0xd9, 0x62, 0xf2, 0x7d, 0x0b, 0xa0, 0x0c, 0x9f,
        ],
        16,
        0,
        false,
    ),
    // kmovq [rdi], k2
    store(&[0xc4, 0xe1, 0xf8, 0x91, 0x17], 8, 0, false),
];

/// `add r12, 1`, what follows the store, and `add r12, 16`, what it becomes. r12 at the end says
/// which bytes ran.
const OLD_VICTIM: [u8; 4] = [0x49, 0x83, 0xc4, 0x01];
const NEW_VICTIM: [u8; 4] = [0x49, 0x83, 0xc4, 0x10];
const VICTIMS: usize = 26;
/// The first victim of a store that leaves the next instruction alone.
const LATER_VICTIM: u64 = 8;
/// What `movaps` and `lock cmpxchg16b` need, and a cache line for good measure.
const VICTIM_ALIGNMENT: u64 = 64;

/// cmp ecx, ecx; je over; 40 * nop; over: `icount` is below zero on a new CPU after this, until
/// the block pays for what ran.
const SKIPPED_NOPS: usize = 40;
/// jmp victims
const JUMP_OPCODE: u8 = 0xe9;
const JUMP_BYTES: usize = 5;
const INT3: u8 = 0xcc;
/// mov rsp, rbp; hlt
const TAIL: [u8; 4] = [0x48, 0x89, 0xec, 0xf4];

const CODE_PAGE: u64 = CODE_BASE & !(PAGE - 1);
/// A second mapping of the code.
const CODE_ALIAS: u64 = 0x5000_0000;
const NEW_BYTES: u64 = SCRATCH;
/// Two pages of victims that nothing runs.
const DECOY: u64 = SCRATCH + PAGE;
const BUDGET: u64 = 1000;
const SAVED_RSP: u64 = STACK_TOP - 64;

const CR4_OSFXSR: u64 = 1 << 9;
const CR4_OSXSAVE: u64 = 1 << 18;

#[derive(Clone, Copy, Debug)]
struct Case {
    later: bool,
    /// The victims are in a block of their own, which the store's block links to. They start the
    /// next page unless `across_pages`, so that the store leaves its own block valid.
    linked: bool,
    through_alias: bool,
    skipped_region: bool,
    /// The code runs once with the store going to `DECOY` first, so the block is compiled and
    /// linked, the store hits the TLB, and `icount` is no longer near zero.
    warm: bool,
    across_pages: bool,
    ordered: bool,
}

struct Layout {
    code: Vec<u8>,
    start: u64,
    target: u64,
    /// Where the store goes when it is to leave the code alone.
    decoy: u64,
}

fn lay_out(store: &Store, case: Case) -> Layout {
    let mut head = Vec::new();
    if case.skipped_region {
        head.extend([0x39, 0xc9, 0x74, SKIPPED_NOPS as u8]);
        head.extend([0x90; SKIPPED_NOPS]);
    }
    head.extend(store.code);
    if case.linked {
        head.extend([INT3; JUMP_BYTES]);
    }
    let first_victim = if case.later { LATER_VICTIM } else { 0 };
    let within = first_victim * OLD_VICTIM.len() as u64 + store.offset;
    let victims = if case.across_pages {
        CODE_PAGE + PAGE - store.bytes / 2 - within
    } else if case.linked {
        CODE_PAGE + PAGE
    } else {
        (CODE_BASE + head.len() as u64).next_multiple_of(VICTIM_ALIGNMENT)
    };
    // A linked head is far enough ahead of the victims that nothing decodes from one to the other.
    let start = if case.linked {
        CODE_BASE
    } else {
        victims - head.len() as u64
    };
    if case.linked {
        let end = head.len();
        let displacement = (victims - start) as u32 - end as u32;
        head[end - JUMP_BYTES] = JUMP_OPCODE;
        head[end - JUMP_BYTES + 1..].copy_from_slice(&displacement.to_le_bytes());
    }
    let mut code = vec![INT3; (start - CODE_BASE) as usize];
    code.extend(head);
    code.resize((victims - CODE_BASE) as usize, INT3);
    code.extend(OLD_VICTIM.repeat(VICTIMS));
    code.extend(TAIL);
    Layout {
        code,
        start,
        target: victims + within,
        decoy: DECOY + (victims + within - CODE_PAGE),
    }
}

fn prepare(harness: &mut Harness, start: u64, target: u64) {
    let new = u32::from_le_bytes(NEW_VICTIM);
    let old = u32::from_le_bytes(OLD_VICTIM);
    let twice = |value: u32| (value as u64) << 32 | value as u64;
    let lane = |value: u32| (twice(value) as u128) << 64 | twice(value) as u128;
    let cpu = &mut harness.cpu;
    cpu.gpr = [
        twice(new),
        // The count of the plain rep forms, and a shift.
        4,
        // Turns 1 into 16 in a victim's immediate.
        0x0f00_0000,
        twice(new),
        SAVED_RSP,
        SAVED_RSP,
        NEW_BYTES,
        target,
        new as u64,
        NEW_VICTIM[3] as u64,
        (new >> 16) as u64,
        new.swap_bytes() as u64,
        0,
        0,
        old as u64,
        twice(old),
    ];
    for (register, value) in [
        (1, lane(new)),
        (2, u128::MAX),
        (3, 0x3_0000_0002_0000_0001_0000_0000),
    ] {
        cpu.xmm[register] = value;
        cpu.ymm_hi[register] = value;
        cpu.zmm_hi[register] = [value; 2];
    }
    cpu.opmask[1] = u64::MAX;
    cpu.opmask[2] = twice(new);
    cpu.rip = start;
    cpu.halted = false;
}

/// Runs the case and returns the CPU after it with its last stop; `None` without a JIT.
fn run(store: &Store, case: Case, layout: &Layout, jit: bool) -> Option<(Harness, Stop)> {
    let mut harness = Harness::new(&layout.code);
    if jit && !harness.enable_jit() {
        return None;
    }
    harness.cpu.cr4 |= CR4_OSFXSR | CR4_OSXSAVE;
    harness.cpu.xcr0 = crate::cpu::xsave::XCR0_SUPPORTED;
    let mut tables = PageTables::new(&mut harness.cpu);
    let stack = SAVED_RSP & !(PAGE - 1);
    for (page, physical) in [
        (CODE_PAGE, CODE_PAGE),
        (CODE_PAGE + PAGE, CODE_PAGE + PAGE),
        (CODE_ALIAS, CODE_PAGE),
        (CODE_ALIAS + PAGE, CODE_PAGE + PAGE),
        (NEW_BYTES, NEW_BYTES),
        (DECOY, DECOY),
        (DECOY + PAGE, DECOY + PAGE),
        (stack, stack),
    ] {
        tables.map_4k(&mut harness.cpu, page, physical, PTE_PRESENT_WRITABLE_USER);
    }
    harness.write(NEW_BYTES, &NEW_VICTIM.repeat(VICTIMS));
    let victims = OLD_VICTIM.repeat(2 * PAGE as usize / OLD_VICTIM.len());
    // In step with the target's place in its own victim.
    let shift = (layout.decoy - store.offset) % OLD_VICTIM.len() as u64;
    harness.write(DECOY + shift, &victims[..victims.len() - shift as usize]);
    if case.ordered {
        harness.cpu.ordered_memory = true;
        #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
        if let Some(jit) = harness.cpu.jit.as_mut() {
            jit.set_ordered_memory(true);
        }
    }
    if case.warm {
        prepare(&mut harness, layout.start, layout.decoy);
        assert_eq!(harness.run(BUDGET), Stop::Halted);
        assert_eq!(harness.cpu.gpr[R12], VICTIMS as u64);
    }
    let target = if case.through_alias {
        layout.target - CODE_PAGE + CODE_ALIAS
    } else {
        layout.target
    };
    prepare(&mut harness, layout.start, target);
    let stop = harness.run(BUDGET);
    Some((harness, stop))
}

fn check_every_store(ordered: bool) {
    const R12_ADDS_OLD: u64 = VICTIMS as u64;
    let _guard = super::serialize_jit_tests();
    let mut wrong = Vec::new();
    for store in STORES {
        for bits in 0..1u32 << 6 {
            let flag = |bit: u32| bits >> bit & 1 != 0;
            let case = Case {
                later: flag(0),
                linked: flag(1),
                through_alias: flag(2),
                skipped_region: flag(3),
                warm: flag(4),
                across_pages: flag(5),
                ordered,
            };
            if case.across_pages && (store.aligned || store.bytes == 1) {
                continue;
            }
            // Where the victim is within a block matters only to the block that stores, and the
            // mapping is the store's slow path's business, the same with threads.
            if case.later && (case.linked || case.across_pages)
                || case.ordered && case.through_alias
            {
                continue;
            }
            // Each case is a module for the engine to compile.
            if cfg!(target_family = "wasm") && (case.linked || case.across_pages) {
                continue;
            }
            let layout = lay_out(store, case);
            let (interpreter, interpreter_stop) = run(store, case, &layout, false).unwrap();
            let described = || format!("{:02x?} {case:?}", store.code);
            assert_eq!(interpreter_stop, Stop::Halted, "{}", described());
            assert_ne!(interpreter.cpu.gpr[R12], R12_ADDS_OLD, "{}", described());
            let result = Differential {
                interpreter,
                interpreter_stop,
                jit: run(store, case, &layout, true),
            };
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                wrong.push(format!(
                    "{}: {}",
                    described(),
                    &difference[..difference.len().min(400)]
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} cases ran old bytes or lost state, the first: {:#?}",
        wrong.len(),
        &wrong[..wrong.len().min(5)]
    );
}

#[test]
fn every_store_into_the_running_code_takes_effect_at_the_next_instruction() {
    check_every_store(false);
}

/// With threads' ordering, where the stores are `stlr`, single slots and locked forms of their own.
#[test]
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn every_ordered_store_into_the_running_code_takes_effect_at_the_next_instruction() {
    check_every_store(true);
}

/// Two pages used in turns share a TLB slot, so the store reaches its page through the slot's
/// displaced entry (`TLB_DISPLACED_OFFSET`). The page has no code when that entry is made, and is
/// translated, by another mapping, before the next store: the entry must no longer let it through.
/// The store is ahead of the call to the code, or in it just before the bytes it changes.
#[test]
fn a_displaced_entry_lets_no_store_into_a_page_translated_since() {
    /// mov edx, [rdi]; mov [rdi], edx
    const FIRST_STORE: [u8; 4] = [0x8b, 0x17, 0x89, 0x17];
    /// again: mov [rsi], r8; add eax, ebp; movd xmm1, eax
    const DISPLACE: [u8; 9] = [0x4c, 0x89, 0x06, 0x01, 0xe8, 0x66, 0x0f, 0x6e, 0xc8];
    /// mov [rsi], r8; call rbx; dec ecx; jnz again; hlt, but for the distance
    const CALL: [u8; 9] = [0x4c, 0x89, 0x06, 0xff, 0xd3, 0xff, 0xc9, 0x75, 0];
    const HLT: u8 = 0xf4;
    const RET: u8 = 0xc3;
    const VICTIM_STORES: [&[u8]; 4] = [
        // mov [rdi], eax
        &[0x89, 0x07],
        // add [rdi], ebp
        &[0x01, 0x2f],
        // lock add [rdi], ebp
        &[0xf0, 0x01, 0x2f],
        // movd [rdi], xmm1
        &[0x66, 0x0f, 0x7e, 0x0f],
    ];
    const ITERATIONS: u64 = 20;
    const IMMEDIATE_STEP: u64 = 1 << 24;
    const VICTIM_PAGE: u64 = CODE_PAGE + PAGE;
    const RIVAL_OF_ALIAS: u64 = CODE_ALIAS + crate::cpu::TLB_ENTRIES_PER_MODE as u64 * PAGE;
    // The immediates are 2, 3 and so on.
    const SUM: u64 = ITERATIONS * (ITERATIONS + 3) / 2;

    for store in VICTIM_STORES {
        for in_the_victim in [false, true] {
            let (ahead, inside): (&[u8], &[u8]) = match in_the_victim {
                false => (store, &[]),
                true => (&[], store),
            };
            let mut code = [&FIRST_STORE[..], &DISPLACE, ahead, &CALL].concat();
            let distance = FIRST_STORE.len() as i64 - code.len() as i64;
            *code.last_mut().unwrap() = distance as u8;
            code.push(HLT);
            code.resize((VICTIM_PAGE - CODE_BASE) as usize, INT3);
            code.extend(inside);
            code.extend(OLD_VICTIM);
            code.push(RET);
            let setup = |harness: &mut Harness| {
                harness.cpu.cr4 |= CR4_OSFXSR;
                let mut tables = PageTables::new(&mut harness.cpu);
                let stack = SAVED_RSP & !(PAGE - 1);
                for (page, physical) in [
                    (CODE_PAGE, CODE_PAGE),
                    (VICTIM_PAGE, VICTIM_PAGE),
                    (CODE_ALIAS, VICTIM_PAGE),
                    (RIVAL_OF_ALIAS, NEW_BYTES),
                    (stack, stack),
                ] {
                    tables.map_4k(&mut harness.cpu, page, physical, PTE_PRESENT_WRITABLE_USER);
                }
                let gpr = &mut harness.cpu.gpr;
                gpr[RAX] = u32::from_le_bytes(OLD_VICTIM) as u64;
                gpr[RCX] = ITERATIONS;
                gpr[RBX] = VICTIM_PAGE;
                gpr[RSP] = SAVED_RSP;
                gpr[RBP] = IMMEDIATE_STEP;
                gpr[RSI] = RIVAL_OF_ALIAS;
                gpr[RDI] = CODE_ALIAS + inside.len() as u64;
                gpr[R12] = 0;
            };
            let result = check_with(&code, setup);
            assert_eq!(result.interpreter.cpu.gpr[R12], SUM, "{store:02x?}");
        }
    }
}
