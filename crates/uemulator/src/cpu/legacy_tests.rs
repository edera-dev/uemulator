//! Real-mode and flat 32-bit tests of the instructions in `legacy.rs` and `legacy_flow.rs`. The
//! snippets are assembled by `hack/asm.sh` (`BITS=16` / `BITS=32`); real-mode ones run at
//! 0000:7c00.

use super::decode::CodeMode;
use super::legacy_support::*;
use super::*;
use crate::testkit::*;

fn real(code: &[u8]) -> Harness {
    let mut h = Harness::real(code);
    h.run_to_halt();
    h
}

fn real_fault(code: &[u8]) -> (u8, Option<u32>) {
    let mut h = Harness::real(code);
    match h.run(10_000) {
        Stop::Fault {
            vector, error_code, ..
        } => (vector, error_code),
        other => panic!("expected a fault, got {other:?}"),
    }
}

fn reg16(h: &Harness, index: usize) -> u64 {
    h.cpu.gpr[index] & 0xffff
}

const HANDLER: u64 = 0x60_0000;
const RING3_CODE: u64 = 0x61_0000;
const RING3_STACK: u64 = 0x62_0000;
const DATA: u64 = 0x63_0000;

fn prot(code: &[u8]) -> Harness {
    protected32(code)
}

fn halted(h: &mut Harness) {
    assert_eq!(
        h.run_delivering(100_000),
        Stop::Halted,
        "{}",
        h.cpu.dump_regs()
    );
}

fn prot_fault(h: &mut Harness) -> (u8, Option<u32>) {
    match h.run(100_000) {
        Stop::Fault {
            vector, error_code, ..
        } => (vector, error_code),
        other => panic!("expected a fault, got {other:?}"),
    }
}

fn dword(h: &Harness, address: u64) -> u32 {
    u32::from_le_bytes(h.read(address, 4).try_into().unwrap())
}

#[test]
fn sixteen_bit_addressing_forms_use_the_data_segment() {
    let code = [
        0xb8, 0x34, 0x12, 0x8e, 0xd8, 0xbb, 0x02, 0x00, 0xbe, 0x03, 0x00, 0xc6, 0x40, 0x05, 0x77,
        0x8a, 0x40, 0x05, 0x8a, 0x0e, 0x0a, 0x00, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(h.read(0x12340 + 10, 1), [0x77]);
    assert_eq!(h.cpu.gpr[RAX] & 0xff, 0x77);
    assert_eq!(h.cpu.gpr[RCX] & 0xff, 0x77);
}

#[test]
fn sixteen_bit_effective_addresses_wrap_at_64_kib() {
    let code = [
        0xbb, 0xff, 0xff, 0xc6, 0x06, 0x01, 0x00, 0x5a, 0x8a, 0x47, 0x02, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(h.cpu.gpr[RAX] & 0xff, 0x5a);
}

#[test]
fn bp_based_addresses_default_to_the_stack_segment() {
    let code = [
        0xb8, 0x00, 0x01, 0x8e, 0xd0, 0xbd, 0x10, 0x00, 0xc7, 0x46, 0x00, 0xef, 0xbe, 0xbb, 0x10,
        0x00, 0x3e, 0x8b, 0x0f, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(h.read(0x1010, 2), [0xef, 0xbe]);
    assert_eq!(reg16(&h, RCX), 0, "ds:[0x10] is not ss:[0x10]");
}

#[test]
fn push_pop_call_and_ret_use_sixteen_bit_slots() {
    let code = [
        0xb8, 0x34, 0x12, 0x50, 0x5b, 0x66, 0xe8, 0x04, 0x00, 0x00, 0x00, 0xba, 0x07, 0x00, 0xf4,
        0xb9, 0x05, 0x00, 0x66, 0xc3,
    ];
    let h = real(&code);
    assert_eq!(reg16(&h, RBX), 0x1234);
    assert_eq!(reg16(&h, RCX), 5);
    assert_eq!(reg16(&h, RDX), 7);
    assert_eq!(reg16(&h, RSP), REAL_STACK);
}

#[test]
fn sixteen_bit_stack_pointer_wraps_without_touching_the_upper_half() {
    let code = [0x66, 0xbc, 0x00, 0x00, 0x34, 0x12, 0x31, 0xe4, 0x50, 0xf4];
    let h = real(&code);
    assert_eq!(h.cpu.gpr[RSP], 0x1234fffe);
}

#[test]
fn operand_size_prefix_gives_thirty_two_bit_registers_in_real_mode() {
    let code = [
        0x66, 0xb8, 0x78, 0x56, 0x34, 0x12, 0x66, 0x31, 0xdb, 0x66, 0x01, 0xc3, 0x66, 0xc1, 0xeb,
        0x10, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(h.cpu.gpr[RBX], 0x1234);
    assert_eq!(h.cpu.gpr[RAX], 0x1234_5678);
}

#[test]
fn address_size_prefix_allows_offsets_up_to_the_segment_limit_only() {
    let code = [
        0x66, 0xbb, 0x00, 0x20, 0x00, 0x00, 0x67, 0x66, 0xc7, 0x03, 0xef, 0xbe, 0xad, 0xde, 0x67,
        0x66, 0x8b, 0x0b, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(h.cpu.gpr[RCX], 0xdead_beef);
}

#[test]
fn offset_above_the_real_mode_limit_is_a_general_protection_fault() {
    let code = [0x66, 0xbb, 0x00, 0x00, 0x01, 0x00, 0x67, 0x8a, 0x03, 0xf4];
    assert_eq!(real_fault(&code), (13, Some(0)));
}

#[test]
fn int_through_the_vector_table_and_iret() {
    let code = [
        0xc7, 0x06, 0x84, 0x00, 0x00, 0x7d, 0xc7, 0x06, 0x86, 0x00, 0x00, 0x00, 0xfb, 0xcd, 0x21,
        0xba, 0x09, 0x00, 0xf4,
    ];
    let handler = [0xb8, 0x55, 0x00, 0xcf];
    let mut h = Harness::real(&code);
    h.write(0x7d00, &handler);
    assert_eq!(h.run_delivering(10_000), Stop::Halted);
    assert_eq!(reg16(&h, RAX), 0x55);
    assert_eq!(reg16(&h, RDX), 9);
    assert_eq!(reg16(&h, RSP), REAL_STACK);
    assert_ne!(h.cpu.eflags_full() & flags::IF, 0, "iret restores IF");
}

#[test]
fn int_pushes_flags_cs_ip_and_clears_if_and_tf() {
    let code = [
        0xc7, 0x06, 0x84, 0x00, 0x00, 0x7d, 0xc7, 0x06, 0x86, 0x00, 0x00, 0x00, 0xfb, 0x9c, 0x58,
        0x0d, 0x00, 0x01, 0x50, 0x9d, 0xcd, 0x21, 0xf4,
    ];
    let handler = [0xf4];
    let mut h = Harness::real(&code);
    h.write(0x7d00, &handler);
    assert_eq!(h.run_delivering(10_000), Stop::Halted);
    assert_eq!(h.cpu.rip, 0x7d01, "stopped on the handler's hlt");
    assert_eq!(reg16(&h, RSP), REAL_STACK - 6);
    let frame = h.read(REAL_STACK - 6, 6);
    let return_ip = u16::from_le_bytes([frame[0], frame[1]]);
    assert_eq!(return_ip as u64, REAL_CODE + code.len() as u64 - 1);
    assert_eq!(u16::from_le_bytes([frame[2], frame[3]]), 0);
    let pushed_flags = u16::from_le_bytes([frame[4], frame[5]]) as u64;
    assert_ne!(pushed_flags & flags::IF, 0);
    assert_ne!(pushed_flags & flags::TF, 0);
    assert_eq!(h.cpu.eflags_full() & (flags::IF | flags::TF), 0);
}

#[test]
fn far_jump_call_and_return_in_real_mode() {
    let code = [0xea, 0x20, 0x00, 0x00, 0x10];
    let far_code = [0xb8, 0x44, 0x00, 0x9a, 0x40, 0x00, 0x00, 0x20, 0xf4];
    let callee = [0xcb];
    let mut h = Harness::real(&code);
    h.write(0x10020, &far_code);
    h.write(0x20040, &callee);
    h.run_to_halt();
    assert_eq!(h.cpu.seg[SEG_CS].sel, 0x1000);
    assert_eq!(h.cpu.seg[SEG_CS].base, 0x10000);
    assert_eq!(reg16(&h, RAX), 0x44);
    assert_eq!(reg16(&h, RSP), REAL_STACK);
}

#[test]
fn rep_movsb_applies_the_segment_bases_of_ds_and_es() {
    let code = [
        0xb8, 0x00, 0x01, 0x8e, 0xd8, 0xb8, 0x00, 0x02, 0x8e, 0xc0, 0x31, 0xf6, 0xbf, 0x10, 0x00,
        0xb9, 0x04, 0x00, 0xf3, 0xa4, 0xf4,
    ];
    let mut h = Harness::real(&code);
    h.write(0x1000, &[1, 2, 3, 4, 5]);
    h.run_to_halt();
    assert_eq!(h.read(0x2010, 5), [1, 2, 3, 4, 0]);
    assert_eq!(reg16(&h, RCX), 0);
    assert_eq!(reg16(&h, RSI), 4);
    assert_eq!(reg16(&h, RDI), 0x14);
}

#[test]
fn string_instructions_with_a_sixteen_bit_counter_leave_the_upper_halves_alone() {
    let code = [
        0x66, 0xb9, 0x03, 0x00, 0xcd, 0xab, 0x66, 0xbf, 0x00, 0x00, 0x23, 0x01, 0xbf, 0x00, 0x01,
        0xb0, 0x7e, 0xf3, 0xaa, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(h.cpu.gpr[RCX], 0xabcd_0000);
    assert_eq!(h.cpu.gpr[RDI], 0x0123_0103);
    assert_eq!(h.read(0x100, 3), [0x7e; 3]);
}

#[test]
fn pusha_and_popa_round_trip_the_registers() {
    let code = [
        0xb8, 0x01, 0x00, 0xb9, 0x02, 0x00, 0xba, 0x03, 0x00, 0xbb, 0x04, 0x00, 0xbd, 0x06, 0x00,
        0xbe, 0x07, 0x00, 0xbf, 0x08, 0x00, 0x60, 0x31, 0xc0, 0x31, 0xc9, 0x31, 0xdb, 0xbf, 0x00,
        0x00, 0x61, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(
        [RAX, RCX, RDX, RBX, RBP, RSI, RDI].map(|r| reg16(&h, r)),
        [1, 2, 3, 4, 6, 7, 8]
    );
    assert_eq!(reg16(&h, RSP), REAL_STACK);
}

#[test]
fn enter_and_leave_build_and_tear_down_a_frame() {
    let code = [
        0xbd, 0x11, 0x11, 0xc8, 0x08, 0x00, 0x00, 0x89, 0xe8, 0xc9, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(reg16(&h, RAX), REAL_STACK - 2);
    assert_eq!(reg16(&h, RBP), 0x1111);
    assert_eq!(reg16(&h, RSP), REAL_STACK);
}

#[test]
fn inc_and_dec_registers_are_opcodes_outside_64_bit_mode() {
    let code = [
        0xb8, 0xff, 0xff, 0x40, 0x9c, 0x59, 0xbb, 0x01, 0x00, 0x4b, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(reg16(&h, RAX), 0);
    assert_ne!(reg16(&h, RCX) & flags::ZF, 0);
    assert_eq!(reg16(&h, RBX), 0);
    assert_eq!(reg16(&h, RCX) & flags::CF, 0, "inc leaves CF alone");
}

#[test]
fn lea_truncates_to_the_address_size() {
    let code = [0xbb, 0xff, 0xff, 0x8d, 0x47, 0x02, 0xf4];
    let h = real(&code);
    assert_eq!(reg16(&h, RAX), 1);
}

#[test]
fn daa_and_aam_adjust_decimal_values() {
    let code = [
        0xb0, 0x15, 0x04, 0x27, 0x27, 0x88, 0xc3, 0xb0, 0x19, 0xd4, 0x0a, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(h.cpu.gpr[RBX] & 0xff, 0x42);
    assert_eq!(reg16(&h, RAX), 0x0205);
}

/// The pseudocode of SDM vol. 2, DAA and DAS, for every AL, AF and CF. daa ends with CF clear when the high digit needed
/// no adjustment; das keeps the borrow of the low digit's.
#[test]
fn daa_and_das_follow_the_manual_for_every_input() {
    const FLAGS: u64 = flags::CF | flags::AF;
    for opcode in [0x27u8, 0x2f] {
        let mut h = Harness::real(&[opcode, HLT]);
        for al in 0..=0xffu8 {
            for flags_before in [0, flags::CF, flags::AF, FLAGS] {
                let (old_carry, old_aux) =
                    (flags_before & flags::CF != 0, flags_before & flags::AF != 0);
                let low = al & 0xf > 9 || old_aux;
                let high = al > 0x99 || old_carry;
                let (step, borrow) = if low {
                    if opcode == 0x27 {
                        (al.wrapping_add(6), false)
                    } else {
                        al.overflowing_sub(6)
                    }
                } else {
                    (al, false)
                };
                let expected = match (high, opcode) {
                    (false, _) => step,
                    (true, 0x27) => step.wrapping_add(0x60),
                    (true, _) => step.wrapping_sub(0x60),
                };
                h.cpu.halted = false;
                h.cpu.rip = REAL_CODE;
                h.cpu.gpr[RAX] = al as u64;
                h.cpu.set_eflags_arith(flags_before);
                h.run_to_halt();
                let after = h.cpu.eflags_full();
                let context = format!("{opcode:#x} al {al:#x} flags {flags_before:#x}");
                assert_eq!(h.cpu.gpr[RAX], expected as u64, "{context}");
                assert_eq!(after & flags::CF != 0, high || borrow, "CF: {context}");
                assert_eq!(after & flags::AF != 0, low, "AF: {context}");
                assert_eq!(after & flags::ZF != 0, expected == 0, "ZF: {context}");
                assert_eq!(after & flags::SF != 0, expected >= 0x80, "SF: {context}");
            }
        }
    }
}

#[test]
fn loop_and_jcxz_count_in_cx() {
    let code = [
        0x66, 0xb9, 0x03, 0x00, 0x01, 0x00, 0x31, 0xc0, 0x40, 0xe2, 0xfd, 0xe3, 0x03, 0xb8, 0xad,
        0xde, 0xf4,
    ];
    let h = real(&code);
    assert_eq!(reg16(&h, RAX), 3);
    assert_eq!(h.cpu.gpr[RCX], 0x10000);
}

#[test]
fn xlat_indexes_through_bx_in_the_data_segment() {
    let code = [0xbb, 0x00, 0x03, 0xb0, 0x02, 0xd7, 0xf4];
    let mut h = Harness::real(&code);
    h.write(0x300, &[0x10, 0x20, 0x30]);
    h.run_to_halt();
    assert_eq!(h.cpu.gpr[RAX] & 0xff, 0x30);
}

#[test]
fn les_and_lds_load_a_far_pointer() {
    let code = [0xbb, 0x00, 0x04, 0xc4, 0x3f, 0xc5, 0x77, 0x04, 0xf4];
    let mut h = Harness::real(&code);
    h.write(0x400, &[0x34, 0x12, 0x00, 0x20, 0x78, 0x56, 0x00, 0x30]);
    h.run_to_halt();
    assert_eq!(reg16(&h, RDI), 0x1234);
    assert_eq!(h.cpu.seg[SEG_ES].sel, 0x2000);
    assert_eq!(h.cpu.seg[SEG_ES].base, 0x20000);
    assert_eq!(reg16(&h, RSI), 0x5678);
    assert_eq!(h.cpu.seg[SEG_DS].sel, 0x3000);
}

#[test]
fn les_and_lds_behind_a_prefix_are_not_vex() {
    // cs les bx, [0x400]; ds lds si, [0x404]; hlt
    let code = [
        0x2e, 0xc4, 0x1e, 0x00, 0x04, 0x3e, 0xc5, 0x36, 0x04, 0x04, 0xf4,
    ];
    let mut h = Harness::real(&code);
    h.write(0x400, &[0x34, 0x12, 0x00, 0x20, 0x78, 0x56, 0x00, 0x30]);
    h.run_to_halt();
    assert_eq!(reg16(&h, RBX), 0x1234);
    assert_eq!(h.cpu.seg[SEG_ES].sel, 0x2000);
    assert_eq!(reg16(&h, RSI), 0x5678);
    assert_eq!(h.cpu.seg[SEG_DS].sel, 0x3000);
}

#[test]
fn prefixed_c4_and_c5_decode_by_the_byte_after_the_opcode() {
    use super::decode::decode_in_mode;
    // 66 les ebx, [0x1234] in 16-bit code.
    let les = decode_in_mode(&[0x66, 0xc4, 0x1e, 0x34, 0x12, 0, 0, 0], CodeMode::Bits16).unwrap();
    assert_eq!((les.op, les.len), (0xc4, 5));
    // cs es vzeroupper in 32-bit code: VEX behind two prefixes.
    let vex = decode_in_mode(&[0x2e, 0x26, 0xc5, 0xf8, 0x77, 0, 0, 0], CodeMode::Bits32).unwrap();
    assert_eq!(vex.len, 5);
    assert_ne!(vex.op, 0xc5);
}

#[test]
fn flat_thirty_two_bit_code_uses_dword_stack_slots() {
    let code = [
        0x40, 0x4b, 0x50, 0xe8, 0x07, 0x00, 0x00, 0x00, 0x59, 0xba, 0x09, 0x00, 0x00, 0x00, 0xf4,
        0xc3,
    ];
    let mut h = prot(&code);
    let esp = h.cpu.gpr[RSP];
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RAX], 1);
    assert_eq!(h.cpu.gpr[RBX] & 0xffff_ffff, 0xffff_ffff);
    assert_eq!(h.cpu.gpr[RCX], 1, "the popped eax");
    assert_eq!(h.cpu.gpr[RDX], 9);
    assert_eq!(
        h.cpu.gpr[RSP], esp,
        "balanced pushes and pops of 4 bytes each"
    );
}

#[test]
fn data_segment_base_offsets_every_access() {
    let code = [
        0x66, 0xb8, 0x38, 0x00, 0x66, 0x8e, 0xd8, 0xc7, 0x05, 0x10, 0x00, 0x00, 0x00, 0x78, 0x56,
        0x34, 0x12, 0x8b, 0x1d, 0x10, 0x00, 0x00, 0x00, 0xf4,
    ];
    let mut h = prot(&code);
    set_descriptor(
        &mut h,
        0x38,
        super::test_support::descriptor(DATA as u32, 0xfffff, 0x92, 0xc),
    );
    halted(&mut h);
    assert_eq!(dword(&h, DATA + 0x10), 0x1234_5678);
    assert_eq!(h.cpu.gpr[RBX], 0x1234_5678);
    assert_eq!(h.cpu.seg[SEG_DS].base, DATA);
}

#[test]
fn access_past_the_segment_limit_is_a_general_protection_fault() {
    let code = [
        0x66, 0xb8, 0x38, 0x00, 0x66, 0x8e, 0xd8, 0xa1, 0x00, 0x10, 0x00, 0x00, 0xf4,
    ];
    let mut h = prot(&code);
    set_descriptor(
        &mut h,
        0x38,
        super::test_support::descriptor(DATA as u32, 0xfff, 0x92, 0x4),
    );
    assert_eq!(prot_fault(&mut h), (13, Some(0)));
}

#[test]
fn stack_segment_limit_violation_is_a_stack_fault() {
    let code = [
        0x66, 0xb8, 0x38, 0x00, 0x66, 0x8e, 0xd0, 0xbc, 0x00, 0x20, 0x00, 0x00, 0x50, 0xf4,
    ];
    let mut h = prot(&code);
    set_descriptor(
        &mut h,
        0x38,
        super::test_support::descriptor(DATA as u32, 0xfff, 0x92, 0x4),
    );
    assert_eq!(prot_fault(&mut h), (12, Some(0)));
}

#[test]
fn loading_a_not_present_segment_faults_with_the_selector() {
    let code = [0x66, 0xb8, 0x38, 0x00, 0x66, 0x8e, 0xd8, 0xf4];
    let mut h = prot(&code);
    set_descriptor(
        &mut h,
        0x38,
        super::test_support::descriptor(0, 0xfffff, 0x12, 0xc),
    );
    assert_eq!(prot_fault(&mut h), (11, Some(0x38)));
}

#[test]
fn loading_ds_with_a_selector_beyond_the_gdt_is_a_general_protection_fault() {
    let code = [0x66, 0xb8, 0x38, 0x12, 0x66, 0x8e, 0xd8, 0xf4];
    let mut h = prot(&code);
    assert_eq!(prot_fault(&mut h), (13, Some(0x1238)));
}

#[test]
fn interrupt_gate_pushes_eflags_cs_eip_and_clears_if() {
    let code = [0xfb, 0xcd, 0x30, 0xba, 0x05, 0x00, 0x00, 0x00, 0xf4];
    let handler = [0xb8, 0x77, 0x00, 0x00, 0x00, 0x9c, 0x5b, 0xcf];
    let mut h = prot(&code);
    set_idt_gate(&mut h, 0x30, LEGACY_CS, HANDLER as u32, 0x8e);
    h.write(HANDLER, &handler);
    let esp = h.cpu.gpr[RSP];
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RAX], 0x77);
    assert_eq!(h.cpu.gpr[RDX], 5);
    assert_eq!(h.cpu.gpr[RSP], esp, "iretd restored the stack");
    assert_eq!(
        h.cpu.gpr[RBX] & flags::IF,
        0,
        "IF was clear inside an interrupt gate"
    );
    assert_ne!(h.cpu.eflags_full() & flags::IF, 0, "iretd restored IF");
}

#[test]
fn trap_gate_leaves_if_set() {
    let code = [0xfb, 0xcd, 0x31, 0xf4];
    let handler = [0x9c, 0x5b, 0xcf];
    let mut h = prot(&code);
    set_idt_gate(&mut h, 0x31, LEGACY_CS, HANDLER as u32, 0x8f);
    h.write(HANDLER, &handler);
    halted(&mut h);
    assert_ne!(h.cpu.gpr[RBX] & flags::IF, 0);
}

#[test]
fn exception_with_an_error_code_pushes_it_below_eip() {
    let code = [0x66, 0xb8, 0x38, 0x12, 0x66, 0x8e, 0xd8, 0xf4];
    let handler = [0x5b, 0x59, 0xf4];
    let mut h = prot(&code);
    set_idt_gate(&mut h, 13, LEGACY_CS, HANDLER as u32, 0x8e);
    h.write(HANDLER, &handler);
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0x1238, "the error code");
    assert_eq!(h.cpu.gpr[RCX], CODE_BASE + 4, "the faulting eip");
}

#[test]
fn gate_through_a_missing_idt_entry_is_a_general_protection_fault_with_the_idt_flag() {
    let code = [0xcd, 0x90, 0xf4];
    let handler = [0x5b, 0xf4];
    let mut h = prot(&code);
    h.cpu.idtr.limit = 0x7f;
    set_idt_gate(&mut h, 13, LEGACY_CS, HANDLER as u32, 0x8e);
    h.write(HANDLER, &handler);
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0x90 * 8 + 2);
}

#[test]
fn software_interrupt_through_a_gate_with_lower_dpl_is_refused_in_ring_three() {
    let code = [0xcd, 0x30, 0xf4];
    let handler = [0x5b, 0xf4];
    let mut h = prot(&code);
    set_idt_gate(&mut h, 0x30, LEGACY_CS, HANDLER as u32, 0x8e);
    set_idt_gate(&mut h, 13, LEGACY_CS, HANDLER as u32, 0x8e);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    h.write(HANDLER, &handler);
    h.write(RING3_CODE, &code);
    enter_ring3(&mut h, RING3_STACK);
    h.cpu.rip = RING3_CODE;
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0x30 * 8 + 2);
}

/// A fault raised while delivering a software interrupt is reported at the interrupt
/// instruction itself, not after it (SDM 3A 6.12.1.1, 6.5): Windows' HAL emulates `int n` in
/// virtual-8086 mode from its #GP handler by reading the opcode at the saved EIP.
fn saved_eip_of_refused_software_interrupt(code: &[u8]) -> (u64, u64) {
    // #GP handler: pop the error code into ebx and the saved EIP into ecx.
    let handler = [0x5b, 0x59, 0xf4];
    let mut h = prot(&[0xf4]);
    set_idt_gate(&mut h, 0x30, LEGACY_CS, HANDLER as u32, 0x8e);
    set_idt_gate(&mut h, 3, LEGACY_CS, HANDLER as u32, 0x8e);
    set_idt_gate(&mut h, 13, LEGACY_CS, HANDLER as u32, 0x8e);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    h.write(HANDLER, &handler);
    h.write(RING3_CODE, code);
    enter_ring3(&mut h, RING3_STACK);
    h.cpu.rip = RING3_CODE;
    halted(&mut h);
    (h.cpu.gpr[RBX], h.cpu.gpr[RCX])
}

#[test]
fn a_refused_int_n_faults_at_the_int_instruction() {
    let (error_code, eip) = saved_eip_of_refused_software_interrupt(&[0xcd, 0x30, 0xf4]);
    assert_eq!(error_code, 0x30 * 8 + 2);
    assert_eq!(
        eip, RING3_CODE,
        "saved EIP is the int, not the instruction after it"
    );
}

#[test]
fn a_refused_int3_faults_at_the_int3_instruction() {
    let (error_code, eip) = saved_eip_of_refused_software_interrupt(&[0xcc, 0xf4]);
    assert_eq!(error_code, 3 * 8 + 2);
    assert_eq!(eip, RING3_CODE);
}

#[test]
fn int_n_in_virtual_8086_mode_through_a_dpl0_gate_faults_at_the_int() {
    // What the Windows XP HAL's BIOS calls do: IOPL 3 in V86 mode, so int 0x10 goes to the
    // IDT, whose gate has DPL 0: #GP(0x10 * 8 + 2) with CS:EIP on the int.
    let handler = [0x5b, 0x59, 0xf4];
    let mut h = prot(&[0xf4]);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    set_idt_gate(&mut h, 0x10, LEGACY_CS, HANDLER as u32 + 0x100, 0x8e);
    set_idt_gate(&mut h, 13, LEGACY_CS, HANDLER as u32, 0x8e);
    h.write(HANDLER, &handler);
    const V86_IP: u32 = 0x41e;
    // mov eax, 0x12; int 0x10; then the HAL's c4 c4 return opcode
    h.write(
        0x20000 + V86_IP as u64,
        &[0x66, 0xb8, 0x12, 0, 0, 0, 0xcd, 0x10, 0xc4, 0xc4],
    );
    // iretd frame: eip, cs, eflags, esp, ss, es, ds, fs, gs
    let frame: [u32; 9] = [
        V86_IP,
        0x2000,
        (flags::VM as u32) | 0x2 | 0x3000,
        0xc24,
        0x2000,
        0,
        0,
        0,
        0,
    ];
    let mut sp = 0x50_0000u64;
    h.cpu.gpr[RSP] = sp;
    for word in frame {
        h.write(sp, &word.to_le_bytes());
        sp += 4;
    }
    h.write(CODE_BASE, &[0xcf]);
    h.cpu.rip = CODE_BASE;
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0x10 * 8 + 2);
    assert_eq!(
        h.cpu.gpr[RCX],
        V86_IP as u64 + 6,
        "saved IP is the int 0x10"
    );
}

/// The vector whose handler `code` reaches from virtual-8086 mode at IOPL 0, where every IDT gate
/// has DPL 3.
fn vector_reached_from_v86_at_iopl_zero(code: &[u8]) -> u64 {
    const OVERFLOW_SET: u32 = 1 << 11;
    let mut h = prot(&[0xcf]);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    for vector in [3u8, 4, 13, 0x21] {
        let handler = HANDLER + vector as u64 * 0x10;
        set_idt_gate(&mut h, vector, LEGACY_CS, handler as u32, 0xee);
        // mov bl, vector; hlt
        h.write(handler, &[0xb3, vector, 0xf4]);
    }
    h.write(0x20000, code);
    let eflags = flags::VM as u32 | 0x2 | OVERFLOW_SET;
    let frame: [u32; 9] = [0, 0x2000, eflags, 0x1000, 0x3000, 0, 0, 0, 0];
    let frame_base = 0x50_0000u64;
    for (word, at) in frame.iter().zip((frame_base..).step_by(4)) {
        h.write(at, &word.to_le_bytes());
    }
    h.cpu.gpr[RSP] = frame_base;
    halted(&mut h);
    h.cpu.gpr[RBX] & 0xff
}

/// SDM vol. 2, INT n/INTO/INT3/INT1: only `int n` is IOPL-sensitive.
#[test]
fn int3_and_into_do_not_need_iopl_three_in_virtual_8086_mode() {
    assert_eq!(vector_reached_from_v86_at_iopl_zero(&[0xcc]), 3);
    assert_eq!(vector_reached_from_v86_at_iopl_zero(&[0xce]), 4);
    assert_eq!(vector_reached_from_v86_at_iopl_zero(&[0xcd, 0x21]), 13);
    assert_eq!(vector_reached_from_v86_at_iopl_zero(&[0xcd, 0x03]), 13);
}

/// SDM vol. 2, real-address mode: far JMP's limit check, far CALL's check of the offset's upper
/// half, and RET's exception list.
#[test]
fn a_real_mode_far_branch_past_64_kib_faults_with_nothing_changed() {
    // jmp far, call far to 1000:00010000 with a 32-bit offset
    for opcode in [0xeau8, 0x9a] {
        let mut h = Harness::real(&[0x66, opcode, 0, 0, 1, 0, 0, 0x10]);
        assert_eq!(h.run(10), gp_zero());
        assert_eq!(h.cpu.seg[SEG_CS].sel, 0, "{opcode:#x}");
        assert_eq!(h.cpu.rip, REAL_CODE, "{opcode:#x}");
        assert_eq!(reg16(&h, RSP), REAL_STACK, "{opcode:#x}");
    }
    // push dword 1000h; push dword 10000h; retfd
    let mut h = Harness::real(&[
        0x66, 0x68, 0, 0x10, 0, 0, 0x66, 0x68, 0, 0, 1, 0, 0x66, 0xcb,
    ]);
    assert_eq!(h.run(10), gp_zero());
    assert_eq!(h.cpu.seg[SEG_CS].sel, 0);
    assert_eq!(reg16(&h, RSP), REAL_STACK - 8);
}

fn gp_zero() -> Stop {
    Stop::Fault {
        vector: 13,
        error_code: Some(0),
        software: false,
    }
}

#[test]
fn interrupt_from_ring_three_switches_to_the_tss_stack_and_iretd_returns() {
    let code = [
        0xb8, 0x01, 0x00, 0x00, 0x00, 0xcd, 0x30, 0xb8, 0x02, 0x00, 0x00, 0x00, 0xcd, 0x32,
    ];
    let handler = [0x8b, 0x5c, 0x24, 0x0c, 0x89, 0xe1, 0xcf];
    let mut h = prot(&[0xf4]);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    set_idt_gate(&mut h, 0x30, LEGACY_CS, HANDLER as u32, 0xee);
    set_idt_gate(&mut h, 0x32, LEGACY_CS, HANDLER as u32 + 0x100, 0xee);
    h.write(HANDLER, &handler);
    h.write(HANDLER + 0x100, &[0xf4]);
    h.write(RING3_CODE, &code);
    enter_ring3(&mut h, RING3_STACK);
    h.cpu.rip = RING3_CODE;
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RAX], 2);
    assert_eq!(
        h.cpu.gpr[RBX], RING3_STACK as u32 as u64,
        "the handler saw the user ESP in the frame"
    );
    assert_eq!(
        h.cpu.gpr[RCX],
        KERNEL_STACK - 20,
        "frame of 5 dwords on the kernel stack"
    );
    assert_eq!(h.cpu.cpl, 0, "stopped in the ring 0 handler of int 0x32");
}

#[test]
fn v86_task_enters_through_iretd_and_interrupts_back_to_ring_zero() {
    let code = [0xf4];
    let handler = [0x8b, 0x5c, 0x24, 0x10, 0x8b, 0x54, 0x24, 0x20, 0xf4];
    let mut h = prot(&code);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    set_idt_gate(&mut h, 0x21, LEGACY_CS, HANDLER as u32, 0xee);
    h.write(HANDLER, &handler);
    // v86 code at 0x2000:0x0000 = 0x20000: int 0x21; hlt
    h.write(0x20000, &[0xcd, 0x21, 0xf4]);
    // iretd frame: eip, cs, eflags, esp, ss, es, ds, fs, gs
    let frame: [u32; 9] = [
        0,
        0x2000,
        (flags::VM as u32) | 0x2 | 0x3000,
        0x1000,
        0x3000,
        0x4000,
        0x5000,
        0x6000,
        0x7000,
    ];
    let mut sp = 0x50_0000u64;
    h.cpu.gpr[RSP] = sp;
    for word in frame {
        h.write(sp, &word.to_le_bytes());
        sp += 4;
    }
    h.cpu.eflags |= 0x3000;
    h.write(CODE_BASE, &[0xcf]);
    h.cpu.rip = CODE_BASE;
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0x3000, "SS of the interrupted v86 frame");
    assert_eq!(h.cpu.gpr[RDX], 0x7000, "GS was pushed first");
}

#[test]
fn sysenter_and_sysexit_switch_between_ring_zero_and_three() {
    let code = [0xf4];
    let handler = [0xf4];
    let user = [0x0f, 0x34];
    let mut h = prot(&code);
    h.cpu.sysenter = [LEGACY_CS as u64, KERNEL_STACK, HANDLER];
    h.write(HANDLER, &handler);
    h.write(RING3_CODE, &user);
    // sysexit selectors: CS+16 and CS+24 are the ring 3 code/data descriptors
    set_descriptor(
        &mut h,
        0x18,
        super::test_support::descriptor(0, 0xfffff, 0xfa, 0xc),
    );
    set_descriptor(
        &mut h,
        0x20,
        super::test_support::descriptor(0, 0xfffff, 0xf2, 0xc),
    );
    h.write(CODE_BASE, &[0xf4]);
    enter_ring3(&mut h, RING3_STACK);
    h.cpu.rip = RING3_CODE;
    let stop = h.run_delivering(100);
    assert_eq!(stop, Stop::Halted, "{}", h.cpu.dump_regs());
    assert_eq!(h.cpu.cpl, 0);
    assert_eq!(h.cpu.gpr[RSP], KERNEL_STACK);
}

#[test]
fn sgdt_with_a_sixteen_bit_operand_stores_a_24_bit_base() {
    let code = [
        0xbb, 0x00, 0x00, 0x63, 0x00, 0x66, 0x0f, 0x01, 0x03, 0x0f, 0x01, 0x43, 0x10, 0xf4,
    ];
    let mut h = prot(&code);
    halted(&mut h);
    let limit = u16::from_le_bytes([h.read(DATA, 1)[0], h.read(DATA + 1, 1)[0]]);
    assert_eq!(limit, h.cpu.gdtr.limit);
    assert_eq!(dword(&h, DATA + 2), (h.cpu.gdtr.base & 0x00ff_ffff) as u32);
    assert_eq!(dword(&h, DATA + 18), h.cpu.gdtr.base as u32);
}

#[test]
fn real_mode_boot_code_reaches_flat_protected_mode() {
    let code = [
        0xfa, 0x0f, 0x01, 0x16, 0x00, 0x7e, 0x0f, 0x20, 0xc0, 0x66, 0x83, 0xc8, 0x01, 0x0f, 0x22,
        0xc0, 0x66, 0xea, 0x00, 0x7d, 0x00, 0x00, 0x08, 0x00,
    ];
    let entry32 = [
        0x66, 0xb8, 0x10, 0x00, 0x66, 0x8e, 0xd8, 0x66, 0x8e, 0xd0, 0xbc, 0x00, 0x90, 0x00, 0x00,
        0xbb, 0x34, 0x12, 0x00, 0x00, 0xf4,
    ];
    let mut h = Harness::real(&code);
    install_legacy_gdt(&mut h);
    h.cpu.gdtr = DescriptorTable::default();
    let mut pointer = (h.cpu.gdtr.limit).to_le_bytes().to_vec();
    pointer.clear();
    pointer.extend_from_slice(&0x6fu16.to_le_bytes());
    pointer.extend_from_slice(&0x6000u32.to_le_bytes());
    h.write(0x7e00, &pointer);
    h.write(0x7d00, &entry32);
    halted(&mut h);
    assert_ne!(h.cpu.cr0 & CR0_PE, 0);
    assert_eq!(h.cpu.seg[SEG_CS].sel, LEGACY_CS);
    assert_eq!(h.cpu.code_mode(), CodeMode::Bits32);
    assert_eq!(h.cpu.gpr[RBX], 0x1234);
    assert_eq!(h.cpu.seg[SEG_DS].sel, LEGACY_DS);
}

#[test]
fn protected_mode_boot_code_enters_long_mode_through_a_far_jump() {
    let code = [
        0x0f, 0x20, 0xe0, 0x83, 0xc8, 0x20, 0x0f, 0x22, 0xe0, 0xb8, 0x00, 0x40, 0x00, 0x00, 0x0f,
        0x22, 0xd8, 0xb9, 0x80, 0x00, 0x00, 0xc0, 0x0f, 0x32, 0x0d, 0x00, 0x01, 0x00, 0x00, 0x0f,
        0x30, 0x0f, 0x20, 0xc0, 0x0d, 0x00, 0x00, 0x00, 0x80, 0x0f, 0x22, 0xc0, 0xea, 0x00, 0x7d,
        0x00, 0x00, 0x60, 0x00,
    ];
    let entry64 = [
        0x48, 0xb8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xf4,
    ];
    let mut h = prot(&code);
    // the harness' boot identity map is the page table to load
    let boot_cr3 = {
        let reference = Harness::new(&[HLT]);
        reference.cpu.cr3
    };
    let code = {
        let mut patched = code.to_vec();
        let position = patched
            .windows(4)
            .position(|window| window == [0x00, 0x40, 0x00, 0x00])
            .unwrap();
        patched[position..position + 4].copy_from_slice(&(boot_cr3 as u32).to_le_bytes());
        patched
    };
    h.write(CODE_BASE, &code);
    h.write(0x7d00, &entry64);
    halted(&mut h);
    assert_ne!(h.cpu.efer & EFER_LMA, 0);
    assert_eq!(h.cpu.code_mode(), CodeMode::Long64);
    assert_eq!(h.cpu.gpr[RAX], 0x1122_3344_5566_7788);
}

#[test]
fn compatibility_mode_runs_thirty_two_bit_code_under_long_mode() {
    let code = [0x40, 0x50, 0x5b, 0xea, 0x00, 0x7d, 0x00, 0x00, 0x60, 0x00];
    let entry64 = [0x48, 0xc7, 0xc1, 0x66, 0x55, 0x00, 0x00, 0xf4];
    let mut h = Harness::new(&code);
    h.cpu.gpr[RAX] = 0xffff_ffff;
    // the boot GDT has no compatibility segment, so install one
    set_descriptor(
        &mut h,
        LEGACY_COMPAT_CS,
        super::test_support::descriptor(0, 0xfffff, 0x9a, 0xc),
    );
    set_descriptor(
        &mut h,
        LEGACY_LONG_CS,
        super::test_support::descriptor(0, 0xfffff, 0x9a, 0xa),
    );
    h.cpu.gdtr = DescriptorTable {
        base: super::test_support::GDT_BASE,
        limit: 0x6f,
    };
    h.cpu.seg[SEG_CS] = seg_from_descriptor(
        LEGACY_COMPAT_CS,
        super::test_support::descriptor(0, 0xfffff, 0x9a, 0xc),
    );
    h.write(0x7d00, &entry64);
    assert_eq!(h.cpu.code_mode(), CodeMode::Bits32);
    halted(&mut h);
    assert_eq!(
        h.cpu.gpr[RAX], 0,
        "32-bit inc wrapped and cleared the upper half"
    );
    assert_eq!(h.cpu.gpr[RBX], 0, "pushed and popped a dword");
    assert_eq!(
        h.cpu.code_mode(),
        CodeMode::Long64,
        "the far jump to a long-mode segment re-entered 64-bit mode"
    );
    assert_eq!(h.cpu.gpr[RCX], 0x5566);
}

#[test]
fn call_gate_from_ring_three_switches_stacks_and_copies_parameters() {
    let code = [
        0x6a, 0x55, 0x9a, 0x00, 0x00, 0x00, 0x00, 0x43, 0x00, 0xcd, 0x32,
    ];
    let handler = [
        0x8b, 0x5c, 0x24, 0x08, 0x8b, 0x4c, 0x24, 0x0c, 0xca, 0x04, 0x00,
    ];
    let mut h = prot(&[0xf4]);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    set_descriptor(
        &mut h,
        0x40,
        gate_descriptor(LEGACY_CS, HANDLER as u32, 0xec, 1),
    );
    set_idt_gate(&mut h, 0x32, LEGACY_CS, HANDLER as u32 + 0x100, 0xee);
    h.write(HANDLER, &handler);
    h.write(HANDLER + 0x100, &[0xf4]);
    h.write(RING3_CODE, &code);
    enter_ring3(&mut h, RING3_STACK);
    h.cpu.rip = RING3_CODE;
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0x55, "the copied parameter");
    assert_eq!(
        h.cpu.gpr[RCX],
        RING3_STACK - 4,
        "the old ESP saved by the gate"
    );
}

#[test]
fn jump_to_a_tss_switches_tasks() {
    let code = [
        0xb8, 0x07, 0x00, 0x00, 0x00, 0xea, 0x00, 0x00, 0x00, 0x00, 0x30, 0x00,
    ];
    let mut h = prot(&code);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    let mut tss = [0u8; 0x68];
    tss[32..36].copy_from_slice(&(HANDLER as u32).to_le_bytes());
    tss[36..40].copy_from_slice(&2u32.to_le_bytes());
    tss[56..60].copy_from_slice(&(KERNEL_STACK as u32).to_le_bytes());
    tss[72..76].copy_from_slice(&(LEGACY_DS as u32).to_le_bytes());
    tss[76..80].copy_from_slice(&(LEGACY_CS as u32).to_le_bytes());
    tss[80..84].copy_from_slice(&(LEGACY_DS as u32).to_le_bytes());
    tss[84..88].copy_from_slice(&(LEGACY_DS as u32).to_le_bytes());
    h.write(LEGACY_SECOND_TSS_BASE, &tss);
    h.write(HANDLER, &[0xb8, 0x99, 0, 0, 0, 0xf4]);
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RAX], 0x99);
    assert_eq!(h.cpu.tr.sel, LEGACY_SECOND_TSS);
    assert_eq!(
        dword(&h, LEGACY_TSS_BASE + 40),
        7,
        "the old task's EAX was saved"
    );
    assert_eq!(
        dword(&h, LEGACY_TSS_BASE + 32),
        CODE_BASE as u32 + code.len() as u32,
        "and the EIP after the jump"
    );
    assert_ne!(
        h.cpu.cr0 & super::sys::CR0_TS,
        0,
        "TS is set by a task switch"
    );
}

#[test]
fn call_to_a_tss_links_back_and_iret_with_nt_returns() {
    let code = [
        0xb8, 0x07, 0x00, 0x00, 0x00, 0x9a, 0x00, 0x00, 0x00, 0x00, 0x30, 0x00, 0x8b, 0x1d, 0x00,
        0x00, 0x63, 0x00, 0xf4,
    ];
    let handler = [
        0xc7, 0x05, 0x00, 0x00, 0x63, 0x00, 0x99, 0x00, 0x00, 0x00, 0xcf,
    ];
    let mut h = prot(&code);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    let mut tss = [0u8; 0x68];
    tss[32..36].copy_from_slice(&(HANDLER as u32).to_le_bytes());
    tss[36..40].copy_from_slice(&2u32.to_le_bytes());
    tss[56..60].copy_from_slice(&(KERNEL_STACK as u32).to_le_bytes());
    for offset in [72, 80, 84] {
        tss[offset..offset + 4].copy_from_slice(&(LEGACY_DS as u32).to_le_bytes());
    }
    tss[76..80].copy_from_slice(&(LEGACY_CS as u32).to_le_bytes());
    h.write(LEGACY_SECOND_TSS_BASE, &tss);
    h.write(HANDLER, &handler);
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0x99);
    assert_eq!(h.cpu.gpr[RAX], 7, "the first task got its registers back");
    assert_eq!(h.cpu.tr.sel, LEGACY_TSS);
    assert_eq!(h.cpu.eflags_full() & flags::NT, 0);
    assert_eq!(
        dword(&h, LEGACY_SECOND_TSS_BASE + 32),
        (HANDLER + handler.len() as u64) as u32,
        "the task iret left resumes after the iret, not on it"
    );
}

#[test]
fn ldt_descriptors_can_be_loaded_into_segment_registers() {
    let code = [
        0x66, 0xb8, 0x58, 0x00, 0x0f, 0x00, 0xd0, 0x66, 0xb8, 0x04, 0x00, 0x66, 0x8e, 0xd8, 0x8b,
        0x1d, 0x10, 0x00, 0x00, 0x00, 0xf4,
    ];
    let mut h = prot(&code);
    h.write(
        LEGACY_LDT_BASE,
        &super::test_support::descriptor(DATA as u32, 0xfffff, 0x92, 0xc).to_le_bytes(),
    );
    h.write(DATA + 0x10, &0xcafe_f00du32.to_le_bytes());
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0xcafe_f00d);
    assert_eq!(h.cpu.ldtr.base, LEGACY_LDT_BASE);
}

#[test]
fn sixteen_bit_code_segment_runs_under_protected_mode() {
    let code = [0xea, 0x00, 0x70, 0x00, 0x00, 0x38, 0x00];
    let code16 = [0xb8, 0x34, 0x12, 0x50, 0x5b, 0xf4];
    let mut h = prot(&code);
    h.write(0x7000, &code16);
    halted(&mut h);
    assert_eq!(h.cpu.code_mode(), CodeMode::Bits16);
    assert_eq!(h.cpu.gpr[RAX] & 0xffff, 0x1234);
    assert_eq!(
        h.cpu.gpr[RSP] & 0xffff_0000,
        crate::testkit::STACK_TOP & 0xffff_0000,
        "push ax only moved SP"
    );
}

#[test]
fn thirty_two_bit_string_instructions_in_protected_mode() {
    let code = [
        0xbe, 0x00, 0x00, 0x63, 0x00, 0xbf, 0x00, 0x01, 0x63, 0x00, 0xb9, 0x03, 0x00, 0x00, 0x00,
        0xf3, 0xa5, 0xb8, 0x05, 0x00, 0x00, 0x00, 0xab, 0xf4,
    ];
    let mut h = prot(&code);
    h.write(DATA, &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
    halted(&mut h);
    assert_eq!(
        h.read(DATA + 0x100, 12),
        [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]
    );
    assert_eq!(dword(&h, DATA + 0x10c), 5);
    assert_eq!(h.cpu.gpr[RCX], 0);
}

#[test]
fn bound_faults_when_the_index_is_out_of_range() {
    let code = [
        0xb8, 0x0a, 0x00, 0x00, 0x00, 0xbb, 0x00, 0x00, 0x63, 0x00, 0x62, 0x03, 0xf4,
    ];
    let mut h = prot(&code);
    h.write(DATA, &[0, 0, 0, 0, 5, 0, 0, 0]);
    assert_eq!(prot_fault(&mut h), (5, None));
}

#[test]
fn arpl_raises_the_rpl_of_a_selector() {
    let code = [
        0x66, 0xb8, 0x10, 0x00, 0x66, 0xbb, 0x03, 0x00, 0x63, 0xd8, 0x9c, 0x59, 0xf4,
    ];
    let mut h = prot(&code);
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RAX] & 0xffff, 0x13);
    assert_ne!(h.cpu.gpr[RCX] & flags::ZF, 0);
}

#[test]
fn fnstenv_with_a_sixteen_bit_operand_size_writes_a_14_byte_image() {
    let code = [0xbb, 0x00, 0x03, 0xd9, 0xee, 0xd9, 0x37, 0xf4];
    let h = real(&code);
    assert_eq!(h.read(0x300, 2), 0x37fu16.to_le_bytes());
    assert_eq!(
        h.read(0x304, 2),
        0x7fffu16.to_le_bytes(),
        "tag word: register 7 holds zero"
    );
    assert_eq!(h.read(0x30e, 2), [0, 0], "nothing past the 14-byte image");
}

/// The real-address formats hold linear addresses, their upper bits next to the opcode.
#[test]
fn x87_pointers_in_the_real_address_formats() {
    const IMAGE: u64 = 0x3000;
    // mov ax, 1234h; mov ds, ax; fld dword ptr [0056h]; then with CS for its segment and a 16-bit
    // or 32-bit operand size, fnstenv [3000h]; hlt
    const FLD: usize = 5;
    for prefix in [&[0x2e][..], &[0x2e, 0x66]] {
        let mut code = vec![0xb8, 0x34, 0x12, 0x8e, 0xd8, 0xd9, 0x06, 0x56, 0x00];
        code.extend(prefix);
        code.extend([0xd9, 0x36, 0x00, 0x30, 0xf4]);
        let h = real(&code);
        let instruction = crate::testkit::REAL_CODE + FLD as u64;
        let word = |at| u16::from_le_bytes(h.read(IMAGE + at, 2).try_into().unwrap());
        if prefix.len() == 1 {
            let words = [6, 8, 10, 12].map(word);
            assert_eq!(words, [instruction as u16, 0x106, 0x2396, 0x1000]);
        } else {
            let words = [12, 16, 18, 20, 24, 26].map(word);
            assert_eq!(words, [instruction as u16, 0x106, 0, 0x2396, 0x1000, 0]);
        }
    }
}

#[test]
fn mov_to_and_from_control_registers_are_thirty_two_bits_wide_outside_long_mode() {
    let code = [0x0f, 0x20, 0xc0, 0x89, 0xc3, 0x0f, 0x20, 0xe0, 0xf4];
    let mut h = prot(&code);
    h.cpu.gpr[RAX] = u64::MAX;
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], CR0_PE | CR0_ET);
    assert_eq!(h.cpu.gpr[RAX], 0);
}

#[test]
fn lar_and_lsl_read_access_rights_and_limits() {
    let code = [
        0x66, 0xb8, 0x10, 0x00, 0x0f, 0x03, 0xd8, 0x0f, 0x02, 0xc8, 0x9c, 0x5a, 0xf4,
    ];
    let mut h = prot(&code);
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0xffff_ffff);
    assert_eq!(h.cpu.gpr[RCX], 0x00cf_9200);
    assert_ne!(h.cpu.gpr[RDX] & flags::ZF, 0);
}

#[test]
fn lar_with_an_unusable_selector_clears_zf_and_keeps_the_destination() {
    let code = [
        0xbb, 0x34, 0x12, 0x00, 0x00, 0x66, 0xb8, 0x38, 0x12, 0x0f, 0x02, 0xd8, 0x9c, 0x5a, 0xf4,
    ];
    let mut h = prot(&code);
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0x1234);
    assert_eq!(h.cpu.gpr[RDX] & flags::ZF, 0);
}

#[test]
fn lar_is_undefined_in_real_mode() {
    let code = [0x0f, 0x02, 0xc3, 0xf4];
    assert_eq!(real_fault(&code), (6, None));
}

/// SDM vol. 2, SLDT, STR, LLDT, LTR, VERR/VERW: not recognized in real-address mode, #UD.
#[test]
fn system_segment_instructions_are_undefined_in_real_mode() {
    // sldt ax; str ax; lldt ax; ltr ax; verr ax; verw ax
    for modrm in [0xc0, 0xc8, 0xd0, 0xd8, 0xe0, 0xe8] {
        assert_eq!(real_fault(&[0x0f, 0x00, modrm, 0xf4]), (6, None));
    }
}

/// SDM vol. 2, SWAPGS: #UD in every mode but 64-bit mode.
#[test]
fn swapgs_is_undefined_outside_64_bit_mode() {
    let mut h = prot(&[0x0f, 0x01, 0xf8, 0xf4]);
    assert!(matches!(h.run(1), Stop::Fault { vector: 6, .. }));
}

#[test]
fn compatibility_mode_system_calls_enter_at_cstar_and_sysretl_returns() {
    let code = [
        0xbb, 0x06, 0x00, 0x00, 0x00, 0xb8, 0x05, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x43, 0x0f, 0x05,
        0xf4,
    ];
    let handler = [0x83, 0xfb, 0x07, 0x74, 0x02, 0x0f, 0x07, 0xf4];
    let mut h = Harness::new(&code);
    h.cpu.efer |= 1;
    h.cpu.star = (0x1bu64 << 48) | (0x08u64 << 32);
    h.cpu.cstar = HANDLER;
    h.cpu.seg[SEG_CS] = flat_segment(0x1b, dpl(0x9a, 3), 0xc);
    h.cpu.set_cpl(3);
    make_identity_map_user_accessible(&mut h);
    h.write(HANDLER, &handler);
    assert_eq!(h.cpu.code_mode(), CodeMode::Bits32);
    halted(&mut h);
    assert_eq!(
        h.cpu.gpr[RBX], 7,
        "inc ebx ran as 32-bit code after sysretl"
    );
    assert_eq!(
        h.cpu.cpl, 0,
        "the second syscall stopped in the 64-bit handler"
    );
    assert_eq!(h.cpu.code_mode(), CodeMode::Long64);
}

#[test]
fn an_access_that_straddles_the_segment_limit_faults_but_one_that_fits_does_not() {
    let code = [
        0x66, 0xb8, 0x38, 0x00, 0x66, 0x8e, 0xd8, 0x66, 0xa1, 0xfe, 0x0f, 0x00, 0x00, 0x8b, 0x1d,
        0xfe, 0x0f, 0x00, 0x00, 0xf4,
    ];
    let mut h = prot(&code);
    set_descriptor(
        &mut h,
        0x38,
        super::test_support::descriptor(DATA as u32, 0xfff, 0x92, 0x4),
    );
    h.write(DATA + 0xffe, &[0x34, 0x12]);
    assert_eq!(prot_fault(&mut h), (13, Some(0)));
    assert_eq!(
        h.cpu.gpr[RAX] & 0xffff,
        0x1234,
        "the 16-bit load at the limit worked"
    );
    assert_eq!(h.cpu.gpr[RBX], 0);
}

#[test]
fn storing_into_a_read_only_data_segment_is_a_general_protection_fault() {
    let code = [
        0x66, 0xb8, 0x38, 0x00, 0x66, 0x8e, 0xd8, 0xa1, 0x10, 0x00, 0x00, 0x00, 0xa3, 0x20, 0x00,
        0x00, 0x00, 0xf4,
    ];
    let mut h = prot(&code);
    set_descriptor(
        &mut h,
        0x38,
        super::test_support::descriptor(DATA as u32, 0xfffff, 0x90, 0xc),
    );
    h.write(DATA + 0x10, &0xabcdu32.to_le_bytes());
    assert_eq!(prot_fault(&mut h), (13, Some(0)));
    assert_eq!(h.cpu.gpr[RAX], 0xabcd, "reading it is fine");
    assert_eq!(dword(&h, DATA + 0x20), 0);
}

#[test]
fn writing_through_a_cs_override_is_refused_in_protected_mode() {
    let code = [0x2e, 0xa3, 0x10, 0x00, 0x00, 0x00, 0xf4];
    let mut h = prot(&code);
    assert_eq!(prot_fault(&mut h), (13, Some(0)));
}

#[test]
fn an_expand_down_segment_accepts_only_offsets_above_the_limit() {
    let code = [
        0x66, 0xb8, 0x38, 0x00, 0x66, 0x8e, 0xd8, 0xa1, 0x00, 0x20, 0x00, 0x00, 0x8b, 0x1d, 0x00,
        0x10, 0x00, 0x00, 0xf4,
    ];
    let mut h = prot(&code);
    set_descriptor(
        &mut h,
        0x38,
        super::test_support::descriptor(DATA as u32 - 0x2000, 0x1fff, 0x96, 0x4),
    );
    h.write(DATA, &0xfeedu32.to_le_bytes());
    assert_eq!(prot_fault(&mut h), (13, Some(0)));
    assert_eq!(
        h.cpu.gpr[RAX], 0xfeed,
        "[0x2000] is above the limit, so it is valid"
    );
    assert_eq!(h.cpu.gpr[RBX], 0, "[0x1000] is not");
}

#[test]
fn a_task_with_its_t_bit_set_traps_before_its_first_instruction() {
    const TSS_TRAP_WORD: usize = 100;
    const DR6_TASK_SWITCH: u64 = 1 << 15;
    // mov eax, 7; jmp far 0x30:0
    let code = [
        0xb8, 0x07, 0x00, 0x00, 0x00, 0xea, 0x00, 0x00, 0x00, 0x00, 0x30, 0x00,
    ];
    let mut h = prot(&code);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    let mut tss = [0u8; 0x68];
    tss[32..36].copy_from_slice(&(HANDLER as u32).to_le_bytes());
    tss[36..40].copy_from_slice(&2u32.to_le_bytes());
    tss[56..60].copy_from_slice(&(KERNEL_STACK as u32).to_le_bytes());
    tss[72..76].copy_from_slice(&(LEGACY_DS as u32).to_le_bytes());
    tss[76..80].copy_from_slice(&(LEGACY_CS as u32).to_le_bytes());
    tss[80..84].copy_from_slice(&(LEGACY_DS as u32).to_le_bytes());
    tss[84..88].copy_from_slice(&(LEGACY_DS as u32).to_le_bytes());
    tss[TSS_TRAP_WORD] = 1;
    h.write(LEGACY_SECOND_TSS_BASE, &tss);
    h.write(HANDLER, &[0xb8, 0x99, 0, 0, 0, 0xf4]);
    assert_eq!(
        h.run(100),
        Stop::Fault {
            vector: 1,
            error_code: None,
            software: false
        }
    );
    assert_eq!(h.cpu.tr.sel, LEGACY_SECOND_TSS);
    assert_eq!(h.cpu.rip, HANDLER, "a trap, before the new task runs");
    assert_ne!(h.cpu.dr[6] & DR6_TASK_SWITCH, 0);
    assert_eq!(h.cpu.gpr[RAX], 0);
}

/// bt/bts/btr/btc with a register offset move the address by the offset's words or dwords, and
/// the moved address wraps at the address size like any effective address: 64 KiB with 16-bit
/// addressing, 4 GiB with 32-bit (it used to run past the segment limit and raise #GP).
#[test]
fn a_bit_test_register_offset_wraps_at_the_address_size() {
    const WRAPPED_16: u64 = 0xfff0;
    const WRAPPED_32: u64 = 0x70;
    // mov bx, 0x10; mov ax, -0x100; bts word ptr [bx], ax; hlt: 0x10 - 0x20 is 0xfff0
    let mut h = Harness::real(&[0xbb, 0x10, 0x00, 0xb8, 0x00, 0xff, 0x0f, 0xab, 0x07, 0xf4]);
    let before = h.read(WRAPPED_16, 2);
    h.run_to_halt();
    assert_eq!(h.read(WRAPPED_16, 2), [before[0] | 1, before[1]]);
    // mov ebx, 0xfffffff0; mov eax, 0x400; bts dword ptr [ebx], eax; hlt: 0xfffffff0 + 0x80
    let mut h = prot(&[
        0xbb, 0xf0, 0xff, 0xff, 0xff, 0xb8, 0x00, 0x04, 0x00, 0x00, 0x0f, 0xab, 0x03, 0xf4,
    ]);
    let before = dword(&h, WRAPPED_32);
    halted(&mut h);
    assert_eq!(dword(&h, WRAPPED_32), before | 1);
}

/// An instruction with implicit stack accesses, for `stack_accesses_are_checked_whole`.
struct StackCase {
    name: &'static str,
    /// 32-bit code; runs with a 66 prefix too, which halves the slots.
    code: Vec<u8>,
    /// The register the slots are relative to.
    pointer: usize,
    /// Each slot's index from the pointer, in the order they are accessed: negative for a push.
    slots: Vec<i32>,
    /// What a pop finds in its slots.
    contents: Vec<u32>,
}

/// A stack segment, by the offsets it accepts.
struct StackShape {
    name: &'static str,
    /// Granularity and B, the descriptor's high flags.
    flags: u8,
    access: u8,
    limit: u32,
    /// The last offset that is inside.
    last: u64,
    /// For an expand-down segment, the first one.
    first: Option<u64>,
}

const STACK_SELECTOR: u16 = 0x40;
/// Where the transfers of `StackCase` go; below 64 KiB, so a 16-bit EIP reaches it.
const STACK_CASE_TARGET: u32 = 0x7000;

fn stack_shapes() -> Vec<StackShape> {
    const EXPAND_DOWN: u8 = 0x96;
    let shape = |name, flags, access, limit, last, first| StackShape {
        name,
        flags,
        access,
        limit,
        last,
        first,
    };
    vec![
        shape("4 GiB", 0xc, 0x92, 0xfffff, 0xffff_ffff, None),
        shape("4 KiB", 0x4, 0x92, 0xfff, 0xfff, None),
        shape("16-bit", 0, 0x92, 0xffff, 0xffff, None),
        shape("16-bit, 4 KiB", 0, 0x92, 0xfff, 0xfff, None),
        shape("down", 0x4, EXPAND_DOWN, 0xfff, 0xffff_ffff, Some(0x1000)),
        shape("16-bit down", 0, EXPAND_DOWN, 0xfff, 0xffff, Some(0x1000)),
    ]
}

/// `case` in 32-bit code on the stack `shape`, its pointer at `pointer`.
fn stack_case(shape: &StackShape, case: &StackCase, width: u64, pointer: u64) -> Harness {
    let mut code = case.code.clone();
    if width == 2 {
        code.insert(0, 0x66);
    }
    code.push(HLT);
    let mut h = prot(&code);
    let descriptor =
        super::test_support::descriptor(DATA as u32, shape.limit, shape.access, shape.flags);
    set_descriptor(&mut h, STACK_SELECTOR, descriptor);
    h.cpu.seg[SEG_SS] = seg_from_descriptor(STACK_SELECTOR, descriptor);
    h.write(STACK_CASE_TARGET as u64, &[HLT]);
    let after = (CODE_BASE + code.len() as u64 - 1) & 0xffff;
    h.write(after, &[HLT]); // where a call with a 16-bit EIP lands
    for (register, value) in h.cpu.gpr.iter_mut().take(8).enumerate() {
        *value = HANDLER + 0x1000 * register as u64;
    }
    // A pointer the case does not test is somewhere valid in every shape.
    let (mask, high) = if shape.flags & 0x4 == 0 {
        (0xffff, 0x1234_0000)
    } else {
        (0xffff_ffff, 0)
    };
    let elsewhere = if shape.first.is_some() { 0x4000 } else { 0x800 };
    h.cpu.gpr[RSP] = elsewhere | high;
    h.cpu.gpr[RBP] = elsewhere | high;
    h.cpu.gpr[case.pointer] = (pointer & mask) | high;
    h.cpu.gpr[RCX] = STACK_CASE_TARGET as u64;
    for (&slot, &value) in case.slots.iter().zip(&case.contents) {
        let offset = pointer.wrapping_add((slot as i64 * width as i64) as u64) & mask;
        let bytes = &value.to_le_bytes()[..width as usize];
        h.write((DATA + offset) & 0xffff_ffff, bytes);
    }
    h
}

/// Every byte of an implicit stack access is inside the segment or it is #SS(0) and nothing of the
/// instruction happened, for 32- and 16-bit slots on every kind of stack segment; a stack pointer
/// that wraps between slots is no violation.
#[test]
fn stack_accesses_are_checked_whole() {
    let case = |name, code: &[u8], pointer, slots: &[i32], contents: &[u32]| StackCase {
        name,
        code: code.to_vec(),
        pointer,
        slots: slots.to_vec(),
        contents: contents.to_vec(),
    };
    let target = STACK_CASE_TARGET;
    let cs = LEGACY_CS as u32;
    let descending: Vec<i32> = (1..=8).map(|slot| -slot).collect();
    let ascending: Vec<i32> = (0..8).collect();
    let pop_segment = [LEGACY_DS as u32];
    let cases = [
        case("push eax", &[0x50], RSP, &[-1], &[]),
        case("push 1", &[0x6a, 1], RSP, &[-1], &[]),
        case("push [ebx]", &[0xff, 0x33], RSP, &[-1], &[]),
        case("push es", &[0x06], RSP, &[-1], &[]),
        case("push fs", &[0x0f, 0xa0], RSP, &[-1], &[]),
        case("pushf", &[0x9c], RSP, &[-1], &[]),
        case("pusha", &[0x60], RSP, &descending, &[]),
        case("enter 0, 0", &[0xc8, 0, 0, 0], RSP, &[-1], &[]),
        case("enter 0, 3", &[0xc8, 0, 0, 3], RSP, &[-1, -2, -3, -4], &[]),
        case("enter's frames", &[0xc8, 0, 0, 3], RBP, &[-1, -2], &[1, 2]),
        case("call ecx", &[0xff, 0xd1], RSP, &[-1], &[]),
        case("pop eax", &[0x58], RSP, &[0], &[7]),
        case("pop [ebx]", &[0x8f, 0x03], RSP, &[0], &[7]),
        case("pop es", &[0x07], RSP, &[0], &pop_segment),
        case("popf", &[0x9d], RSP, &[0], &[2]),
        case("popa", &[0x61], RSP, &ascending, &[7; 8]),
        case("leave", &[0xc9], RBP, &[0], &[7]),
        case("ret", &[0xc3], RSP, &[0], &[target]),
        case("ret 8", &[0xc2, 8, 0], RSP, &[0], &[target]),
        case("retf", &[0xcb], RSP, &[0, 1], &[target, cs]),
        case("iret", &[0xcf], RSP, &[0, 1, 2], &[target, cs, 2]),
        case(
            "iret to virtual-8086 mode",
            &[0xcf],
            RSP,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8],
            &[0, 0x2000, flags::VM as u32 | 2, 0x1000, 0x3000, 0, 0, 0, 0],
        ),
    ];
    let mut wrong = Vec::new();
    for shape in stack_shapes() {
        for case in &cases {
            for width in [4u64, 2] {
                let to_virtual_8086 = case.contents.len() == 9;
                if to_virtual_8086 && width == 2 {
                    continue; // a 16-bit image has no VM
                }
                let mut check = |pointer: u64, violation: bool| {
                    let mut h = stack_case(&shape, case, width, pointer);
                    let registers = h.cpu.gpr;
                    let selectors = h.cpu.seg.map(|seg| seg.sel);
                    let stop = h.run(2);
                    let right = if violation {
                        let fault = Stop::Fault {
                            vector: 12,
                            error_code: Some(0),
                            software: false,
                        };
                        stop == fault
                            && h.cpu.gpr == registers
                            && h.cpu.seg.map(|seg| seg.sel) == selectors
                            && h.cpu.rip == CODE_BASE
                    } else if to_virtual_8086 {
                        h.cpu.eflags & flags::VM != 0
                    } else {
                        stop == Stop::Halted
                    };
                    if !right {
                        wrong.push(format!(
                            "{} stack, {}, {width}-byte slots, pointer {pointer:#x}: {stop:?} at {:#x}",
                            shape.name, case.name, h.cpu.rip
                        ));
                    }
                };
                let wraps = shape.last & 0xffff == 0xffff && shape.first.is_none();
                let end = shape.last + 1;
                for &slot in &case.slots {
                    let pointer_for =
                        |offset: u64| offset.wrapping_sub((slot as i64 * width as i64) as u64);
                    for outside in 1..width {
                        check(pointer_for(end - width + outside), true);
                        if let Some(first) = shape.first {
                            check(pointer_for(first - outside), true);
                        }
                    }
                    if wraps {
                        check(pointer_for(end - width), false);
                    }
                }
                // All of it just inside the end, and the start of an expand-down segment.
                let highest = *case.slots.iter().max().unwrap();
                let lowest = *case.slots.iter().min().unwrap();
                let last_slot = end - width;
                check(
                    last_slot.wrapping_sub((highest as i64 * width as i64) as u64),
                    false,
                );
                if let Some(first) = shape.first {
                    check(
                        first.wrapping_sub((lowest as i64 * width as i64) as u64),
                        false,
                    );
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// `call ptr16:32`, whose target is in the instruction: both slots, on every stack.
#[test]
fn a_far_call_checks_both_of_its_stack_slots_whole() {
    let mut wrong = Vec::new();
    for shape in stack_shapes() {
        for width in [4u64, 2] {
            let mut code = vec![0x9a];
            code.extend(&STACK_CASE_TARGET.to_le_bytes()[..width as usize]);
            code.extend(LEGACY_CS.to_le_bytes());
            let case = StackCase {
                name: "call far",
                code,
                pointer: RSP,
                slots: vec![-1, -2],
                contents: Vec::new(),
            };
            for slot in 1..=2 {
                for outside in 0..width {
                    let pointer = shape.last + 1 - width + outside + slot * width;
                    let wraps = shape.last & 0xffff == 0xffff && shape.first.is_none();
                    // The first slot of a stack that does not wrap is outside when the second is
                    // at its end.
                    let violation = outside != 0 || slot == 2 && !wraps;
                    let mut h = stack_case(&shape, &case, width, pointer);
                    let esp = h.cpu.gpr[RSP];
                    let stop = h.run(2);
                    let right = if violation {
                        matches!(
                            stop,
                            Stop::Fault {
                                vector: 12,
                                error_code: Some(0),
                                ..
                            }
                        ) && h.cpu.gpr[RSP] == esp
                            && h.cpu.rip == CODE_BASE
                    } else {
                        stop == Stop::Halted
                    };
                    if !right {
                        wrong.push(format!(
                            "{} stack, {width}-byte slots, esp {esp:#x}: {stop:?}, esp {:#x}",
                            shape.name, h.cpu.gpr[RSP]
                        ));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Real mode: SP wraps between words, but a word at SP 0xffff runs past the 64 KiB limit. There is
/// no stack left to deliver the #SS on either, so an odd SP ends in a shutdown.
#[test]
fn a_real_mode_word_across_the_end_of_the_stack_segment_is_a_stack_fault() {
    let on_stack = |code: &[u8], sp: u64| {
        let mut h = Harness::real(code);
        h.cpu.gpr[RSP] = sp;
        h
    };
    let stack_fault = Stop::Fault {
        vector: 12,
        error_code: Some(0),
        software: false,
    };
    for (code, sp) in [
        (&[0x50, HLT][..], 1),       // push ax
        (&[0x58, HLT], 0xffff),      // pop ax
        (&[0x9a, 0, 0, 0, 0x20], 1), // call 0x2000:0
        (&[0x9a, 0, 0, 0, 0x20], 3), // its second word
        (&[0xcb], 0xffff),           // retf
        (&[0xcf], 0xfffd),           // iret
        (&[0x66, 0x50, HLT], 2),     // push eax
    ] {
        let mut h = on_stack(code, sp);
        assert_eq!(h.run(1), stack_fault, "{code:02x?} at {sp:#x}");
        assert_eq!(h.cpu.gpr[RSP], sp, "{code:02x?}");
        assert_eq!(h.cpu.rip, REAL_CODE, "{code:02x?}");
    }
    let mut h = on_stack(&[0x50, 0x59, HLT], 0); // push ax; pop cx
    h.cpu.gpr[RAX] = 0x1234;
    h.run_to_halt();
    assert_eq!((reg16(&h, RCX), h.cpu.gpr[RSP]), (0x1234, 0));
    // int 0x21 pushes three words.
    for sp in [1, 3, 5] {
        let mut h = on_stack(&[0xcd, 0x21, HLT], sp);
        assert_eq!(
            h.run_delivering(100),
            Stop::Exit("TripleFault".into()),
            "{sp}"
        );
    }
    for sp in [0, 2, 4] {
        let mut h = on_stack(&[0xcd, 0x21, HLT], sp);
        h.write(0x21 * 4, &[0x00, 0x90, 0, 0]); // 0000:9000
        h.write(0x9000, &[0xcf]);
        h.run_delivering(100);
        assert!(h.cpu.halted, "{sp}");
        assert_eq!(h.cpu.gpr[RSP], sp);
    }
}

/// Points `vector` at a task whose own stack is `esp`, where `hlt` waits.
fn install_task_gate(h: &mut Harness, vector: u8, esp: u64) {
    const TASK_GATE: u8 = 0x85;
    install_legacy_tss(h, KERNEL_STACK as u32, LEGACY_DS);
    let mut tss = [0u8; 0x68];
    tss[32..36].copy_from_slice(&(HANDLER as u32).to_le_bytes());
    tss[36..40].copy_from_slice(&2u32.to_le_bytes());
    tss[56..60].copy_from_slice(&(esp as u32).to_le_bytes());
    for offset in [72, 80, 84] {
        tss[offset..offset + 4].copy_from_slice(&(LEGACY_DS as u32).to_le_bytes());
    }
    tss[76..80].copy_from_slice(&(LEGACY_CS as u32).to_le_bytes());
    h.write(LEGACY_SECOND_TSS_BASE, &tss);
    h.write(HANDLER, &[HLT]);
    set_idt_gate(h, vector, LEGACY_SECOND_TSS, 0, TASK_GATE);
}

/// mov ds, 0x1238: #GP(0x1238), a contributory fault.
const LOAD_BAD_DS: [u8; 7] = [0x66, 0xb8, 0x38, 0x12, 0x66, 0x8e, 0xd8];

/// A frame slot that runs over 4 GiB while an exception is delivered is #SS, which with a
/// contributory first fault is #DF; the task gate gives that a stack of its own.
#[test]
fn a_stack_fault_during_delivery_is_a_double_fault() {
    for slot in 1..=4 {
        for outside in 0..4 {
            let mut h = prot(&LOAD_BAD_DS);
            install_task_gate(&mut h, 8, KERNEL_STACK);
            set_idt_gate(&mut h, 13, LEGACY_CS, HANDLER as u32, 0x8e);
            let esp = (slot - 1) * 4 + outside;
            // Not flat, so the frame lands in RAM.
            h.cpu.seg[SEG_SS].base = DATA;
            h.cpu.gpr[RSP] = esp;
            halted(&mut h);
            if outside == 0 {
                assert_eq!(h.cpu.tr.sel, LEGACY_TSS, "esp {esp}: delivered");
                continue;
            }
            assert_eq!(h.cpu.tr.sel, LEGACY_SECOND_TSS, "esp {esp}");
            assert_eq!(dword(&h, h.cpu.gpr[RSP]), 0, "#DF's error code");
            assert_eq!(dword(&h, LEGACY_TSS_BASE + 56), esp as u32);
            assert_eq!(dword(&h, LEGACY_TSS_BASE + 32), CODE_BASE as u32 + 4);
        }
    }
}

/// The error code goes on the new task's stack, whose limit counts like any other.
#[test]
fn a_task_gate_checks_the_slot_of_the_error_code_it_pushes() {
    for (esp, fits) in [(KERNEL_STACK, true), (4, true), (3, false), (1, false)] {
        let mut h = prot(&LOAD_BAD_DS);
        install_task_gate(&mut h, 13, esp);
        let expected = if fits {
            Stop::Halted
        } else {
            Stop::Exit("TripleFault".into())
        };
        assert_eq!(h.run_delivering(100), expected, "esp {esp:#x}");
    }
}

/// The inner stack of an interrupt from ring 3, with an expand-down segment: valid above its limit,
/// #SS(selector) below it.
#[test]
fn an_inner_stack_can_be_an_expand_down_segment() {
    const LIMIT: u32 = 0xfff;
    const FRAME: u64 = 20;
    for (esp0, fits) in [
        (0x3000u64, true),
        (LIMIT as u64 + 1 + FRAME, true),
        (LIMIT as u64 + FRAME, false),
        (0x800, false),
        (0, true),
        (2, false),
    ] {
        let mut h = prot(&[HLT]);
        install_task_gate(&mut h, 12, KERNEL_STACK);
        install_legacy_tss(&mut h, esp0 as u32, STACK_SELECTOR);
        let stack = super::test_support::descriptor(DATA as u32, LIMIT, 0x96, 0x4);
        set_descriptor(&mut h, STACK_SELECTOR, stack);
        set_idt_gate(&mut h, 0x30, LEGACY_CS, HANDLER as u32, 0xee);
        h.write(RING3_CODE, &[0xcd, 0x30]);
        enter_ring3(&mut h, RING3_STACK);
        h.cpu.rip = RING3_CODE;
        halted(&mut h);
        if fits {
            assert_eq!(h.cpu.tr.sel, LEGACY_TSS, "esp0 {esp0:#x}");
            assert_eq!(h.cpu.seg[SEG_SS].sel, STACK_SELECTOR);
            assert_eq!(h.cpu.gpr[RSP], esp0.wrapping_sub(FRAME) & 0xffff_ffff);
        } else {
            assert_eq!(h.cpu.tr.sel, LEGACY_SECOND_TSS, "esp0 {esp0:#x}");
            assert_eq!(dword(&h, h.cpu.gpr[RSP]), STACK_SELECTOR as u32);
        }
    }
}

/// Nothing is mapped here in the tests below that turn paging on.
const UNMAPPED: u64 = 0x4000_0000;
const ALIAS: u64 = 0x5000_0000;
const NOT_PRESENT_READ: (u8, Option<u32>) = (14, Some(0));

/// `protected32` with 32-bit paging, everything up to `UNMAPPED` that is RAM identity-mapped.
fn paged(code: &[u8]) -> Harness {
    paged_with(code, 0, 0)
}

/// `paged` with `frame` mapped at `ALIAS` too, with the table entry flags `flags`.
fn paged_with(code: &[u8], frame: u64, flags: u64) -> Harness {
    use super::test_support::{LegacyTables, PTE_P, PTE_U, PTE_W};
    const IDENTITY_MIB: u64 = 32;
    let mut h = prot(code);
    let mut tables = LegacyTables::new(&mut h.cpu);
    tables.identity_map(&mut h.cpu, IDENTITY_MIB);
    tables.map_4k(&mut h.cpu, ALIAS, frame, PTE_P | PTE_W | PTE_U, flags);
    h
}

/// A 32-bit TSS image entering `HANDLER` with flat segments.
fn task_image(cr3: u64, cs: u16, ldt: u16) -> [u8; 0x68] {
    let mut tss = [0u8; 0x68];
    let mut put = |offset: usize, value: u32| {
        tss[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    };
    put(28, cr3 as u32);
    put(32, HANDLER as u32);
    put(36, 2);
    put(56, KERNEL_STACK as u32);
    for offset in [72, 80, 84] {
        put(offset, LEGACY_DS as u32);
    }
    put(76, cs as u32);
    put(96, ldt as u32);
    tss
}

/// ljmp LEGACY_SECOND_TSS:0
const JUMP_TO_SECOND_TASK: [u8; 7] = [0xea, 0, 0, 0, 0, LEGACY_SECOND_TSS as u8, 0];

/// A descriptor table that is not mapped is a page fault the guest can repair, whatever fault a
/// bad descriptor would be.
#[test]
fn an_unmapped_descriptor_table_is_a_page_fault_not_an_invalid_tss() {
    let mut h = paged(&[0xcf]);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    h.write(LEGACY_TSS_BASE, &LEGACY_SECOND_TSS.to_le_bytes());
    h.cpu.eflags |= flags::NT;
    h.cpu.gdtr.base = UNMAPPED;
    assert_eq!(prot_fault(&mut h), NOT_PRESENT_READ, "iret to a task");
    assert_eq!(h.cpu.cr2, UNMAPPED + LEGACY_SECOND_TSS as u64);

    const FIRST_LDT_SELECTOR: u16 = 0xc;
    let mut h = paged(&JUMP_TO_SECOND_TASK);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    let ldt = super::test_support::descriptor(UNMAPPED as u32, 0xff, 0x82, 0);
    set_descriptor(&mut h, LEGACY_LDT, ldt);
    let image = task_image(h.cpu.cr3, FIRST_LDT_SELECTOR, LEGACY_LDT);
    h.write(LEGACY_SECOND_TSS_BASE, &image);
    assert_eq!(prot_fault(&mut h), NOT_PRESENT_READ, "the new task's CS");
    assert_eq!(h.cpu.cr2, UNMAPPED + 8);

    let mut h = paged(&[HLT]);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, FIRST_LDT_SELECTOR);
    h.cpu.ldtr = seg_from_descriptor(LEGACY_LDT, ldt);
    set_idt_gate(&mut h, 0x30, LEGACY_CS, HANDLER as u32, 0xee);
    set_idt_gate(&mut h, 14, LEGACY_SECOND_TSS, 0, 0x85);
    let image = task_image(h.cpu.cr3, LEGACY_CS, 0);
    h.write(LEGACY_SECOND_TSS_BASE, &image);
    h.write(HANDLER, &[HLT]);
    h.write(RING3_CODE, &[0xcd, 0x30]);
    enter_ring3(&mut h, RING3_STACK);
    h.cpu.rip = RING3_CODE;
    halted(&mut h);
    assert_eq!(h.cpu.tr.sel, LEGACY_SECOND_TSS, "the inner stack segment");
    assert_eq!(h.cpu.cr2, UNMAPPED + 8);
}

/// A task switch loads CR3 as a mov does: the PAE PDPT entries with it.
#[test]
fn a_task_switch_loads_the_pdpt_entries_of_the_new_page_tables() {
    const GIB: u64 = 1 << 30;
    const PRESENT_WRITABLE_LARGE: u64 = 0x83;
    let mut h = prot(&JUMP_TO_SECOND_TASK);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    let mut tables = super::test_support::PaeTables::new(&mut h.cpu);
    tables.identity_map(&mut h.cpu, 32);
    tables.latch(&mut h.cpu);
    let second_pdpt = tables.alloc(&mut h.cpu);
    let directory = tables.alloc(&mut h.cpu);
    let low = h.read_u64(tables.pdpt);
    h.write_u64(second_pdpt, low);
    h.write_u64(second_pdpt + 8, directory | 1);
    h.write_u64(directory, 0x60_0000 | PRESENT_WRITABLE_LARGE);
    h.write_u64(DATA, 0x1234_5678);
    h.write(
        LEGACY_SECOND_TSS_BASE,
        &task_image(second_pdpt, LEGACY_CS, 0),
    );
    let alias = (GIB + DATA - 0x60_0000) as u32;
    let mut handler = vec![0xa1];
    handler.extend(alias.to_le_bytes());
    handler.push(HLT);
    h.write(HANDLER, &handler);
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RAX], 0x1234_5678);
    assert_eq!(h.cpu.cr3, second_pdpt);
}

/// SDM vol. 3 18.2.4: a task switch clears L0-L3, so a debugger's breakpoints stay in its task.
#[test]
fn a_task_switch_clears_the_local_breakpoint_enables() {
    let mut h = prot(&JUMP_TO_SECOND_TASK);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    h.write(LEGACY_SECOND_TSS_BASE, &task_image(0, LEGACY_CS, 0));
    h.write(HANDLER, &[HLT]);
    h.cpu.dr[0] = HANDLER;
    h.cpu.write_debug_register(7, 0x455).unwrap();
    h.cpu.write_debug_register(3, 0x1000).unwrap();
    assert_eq!(h.run(100), Stop::Halted);
    assert_eq!(h.cpu.dr[7], 0x400);
}

/// Outside 64-bit mode a mov to a debug or control register takes the low 32 bits of the
/// register: what 64-bit code left above them is not there.
#[test]
fn mov_to_debug_registers_ignores_the_upper_halves_outside_64_bit_mode() {
    // mov dr7, eax; mov dr0, eax; mov ebx, dr0; hlt
    let code = [0x0f, 0x23, 0xf8, 0x0f, 0x23, 0xc0, 0x0f, 0x21, 0xc3, HLT];
    let mut h = prot(&code);
    h.cpu.gpr[RAX] = 0xffff_ffff_0000_0400;
    halted(&mut h);
    assert_eq!(h.cpu.dr[7], 0x400);
    assert_eq!(h.cpu.dr[0], 0x400);

    let mut h = Harness::new(&[]);
    h.write(CODE_BASE, &code);
    install_legacy_gdt(&mut h);
    h.cpu.seg[SEG_CS] = flat_segment(LEGACY_COMPAT_CS, 0x9a, 0xc);
    h.cpu.set_cpl(0);
    h.cpu.gpr[RAX] = 0xffff_ffff_0000_0400;
    halted(&mut h);
    assert_eq!(h.cpu.dr[7], 0x400, "compatibility mode");
}

/// SDM vol. 2, IRET: in IA-32e mode NT is a general protection fault, not a task to return to.
#[test]
fn iret_with_nt_set_is_a_general_protection_fault_in_compatibility_mode() {
    let mut h = Harness::new(&[]);
    h.write(CODE_BASE, &[0xcf]);
    install_legacy_gdt(&mut h);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    h.write(LEGACY_TSS_BASE, &LEGACY_SECOND_TSS.to_le_bytes());
    h.cpu.seg[SEG_CS] = flat_segment(LEGACY_COMPAT_CS, 0x9a, 0xc);
    h.cpu.set_cpl(0);
    h.cpu.eflags |= flags::NT;
    assert_eq!(prot_fault(&mut h), (13, Some(0)));
}

/// A string input whose store faults must not have read the port: a device that hands out its
/// data once (an IDE data register, a UART) would lose it.
#[test]
fn a_faulting_string_input_leaves_the_device_alone() {
    const PIT_CHANNEL_0: u16 = 0x40;
    const PIT_COMMAND: u16 = 0x43;
    const COUNT_HIGH: u32 = 0x12;
    let mut h = Harness::new(&[0x6c, HLT]);
    let now = h.cpu.now_ns();
    {
        let mut devices = h.cpu.dev.lock();
        // Channel 0, low then high byte, mode 2; then latch the count.
        devices.io_out(PIT_COMMAND, 1, 0x34, now);
        devices.io_out(PIT_CHANNEL_0, 1, 0xff, now);
        devices.io_out(PIT_CHANNEL_0, 1, COUNT_HIGH, now);
        devices.io_out(PIT_COMMAND, 1, 0, now);
    }
    h.cpu.gpr[RDX] = PIT_CHANNEL_0 as u64;
    h.cpu.gpr[RDI] = 0x40_0000_0000;
    assert_eq!(prot_fault(&mut h), (14, Some(2)));
    let mut devices = h.cpu.dev.lock();
    devices.io_in(PIT_CHANNEL_0, 1, now);
    assert_eq!(devices.io_in(PIT_CHANNEL_0, 1, now), COUNT_HIGH);
}

/// MONITOR checks its address as a byte load does (SDM vol. 2, MONITOR).
#[test]
fn monitor_of_an_unmapped_address_is_a_page_fault() {
    for (code, name) in [
        ([0x0f, 0x01, 0xc8], "monitor"),
        ([0x0f, 0x01, 0xfa], "monitorx"),
    ] {
        let mut h = paged(&code);
        h.cpu.gpr[RAX] = UNMAPPED;
        h.cpu.gpr[RCX] = 0;
        h.cpu.gpr[RDX] = 0;
        assert_eq!(prot_fault(&mut h), NOT_PRESENT_READ, "{name}");
        assert_eq!(h.cpu.cr2, UNMAPPED, "{name}");
        assert!(!h.cpu.monitor_armed, "{name}");
    }
}

/// A fault while a virtual-8086 interrupt is delivered, the last one the shadow stack's, finds the
/// interrupted code's data segments: the frame of the second delivery has them.
#[test]
fn a_delivery_from_v86_that_faults_on_the_shadow_stack_keeps_the_data_segments() {
    const MISALIGNED_SSP: u64 = 0x1001;
    let mut h = prot(&[HLT]);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    set_idt_gate(&mut h, 0x21, LEGACY_CS, HANDLER as u32, 0x8e);
    enter_ring3(&mut h, RING3_STACK);
    h.cpu.eflags |= flags::VM;
    for (index, selector) in [
        (SEG_ES, 0x4000),
        (SEG_DS, 0x5000),
        (SEG_FS, 0x6000),
        (SEG_GS, 0x7000),
    ] {
        h.cpu.seg[index].sel = selector;
    }
    h.cpu.cr0 |= super::CR0_WP;
    h.cpu.cr4 |= super::cet::CR4_CET;
    h.cpu.cet.s_cet = super::cet::CET_SH_STK_EN;
    h.cpu.cet.pl_ssp[0] = MISALIGNED_SSP;
    let before = format!("{:?}", h.cpu.seg);
    assert!(h.cpu.deliver_legacy(0x21, None, false).is_err());
    assert_eq!(format!("{:?}", h.cpu.seg), before);
}

/// SDM vol. 3, table "Exception Conditions Checked During a Task Switch": what is wrong with a
/// segment of the new task decides the vector, as a handler that pages segments in needs.
#[test]
fn a_task_switch_faults_by_what_is_wrong_with_the_new_segment() {
    const NEW: u16 = 0x38;
    const PRESENT: u8 = 0x80;
    const CS_SLOT: usize = 76;
    const SS_SLOT: usize = 80;
    const DS_SLOT: usize = 84;
    const LDT_SLOT: usize = 96;
    let faults = |slot: usize, selector: u16, access: u8| {
        let mut h = prot(&JUMP_TO_SECOND_TASK);
        install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
        set_descriptor(
            &mut h,
            NEW,
            super::test_support::descriptor(0, 0xfffff, access, 0xc),
        );
        let mut image = task_image(0, LEGACY_CS, 0);
        image[slot..slot + 2].copy_from_slice(&selector.to_le_bytes());
        h.write(LEGACY_SECOND_TSS_BASE, &image);
        h.write(HANDLER, &[HLT]);
        match h.run(100) {
            Stop::Fault {
                vector, error_code, ..
            } => Some((vector, error_code)),
            _ => None,
        }
    };
    let new = Some(NEW as u32);
    let (code, conforming, data) = (0x9a, 0x9e, 0x92);
    assert_eq!(faults(CS_SLOT, NEW, code), None);
    assert_eq!(faults(CS_SLOT, NEW, data), Some((10, new)));
    assert_eq!(faults(CS_SLOT, NEW, code & !PRESENT), Some((11, new)));
    // DPL 3 code through a selector with RPL 0
    assert_eq!(faults(CS_SLOT, NEW, code | 0x60), Some((10, new)));
    assert_eq!(faults(CS_SLOT, NEW, conforming), None);
    assert_eq!(faults(CS_SLOT, NEW, conforming | 0x60), Some((10, new)));
    assert_eq!(faults(SS_SLOT, NEW, data & !PRESENT), Some((12, new)));
    assert_eq!(faults(SS_SLOT, NEW, code), Some((10, new)));
    assert_eq!(faults(DS_SLOT, NEW, data & !PRESENT), Some((11, new)));
    assert_eq!(faults(DS_SLOT, 0x1000, data), Some((10, Some(0x1000))));
    let ldt = 0x82;
    assert_eq!(faults(LDT_SLOT, NEW, ldt), None);
    assert_eq!(faults(LDT_SLOT, NEW, ldt & !PRESENT), Some((10, new)));
}

/// #PF error codes of refused accesses to a page that is present.
const DENIED_USER_READ: (u8, Option<u32>) = (14, Some(5));
const DENIED_USER_WRITE: (u8, Option<u32>) = (14, Some(7));
const DENIED_SUPERVISOR_WRITE: (u8, Option<u32>) = (14, Some(3));

/// The call through a gate reads its parameters with the caller's rights: ring 3 cannot point ESP
/// at the kernel's memory, or past its stack segment, and have the call copy from there.
#[test]
fn call_gate_parameters_are_read_with_the_callers_rights() {
    use super::test_support::{PTE_P, PTE_W};
    const CALL_GATE: [u8; 7] = [0x9a, 0, 0, 0, 0, STACK_SELECTOR as u8 | 3, 0];
    let ring3_call = |esp: u64| {
        let mut h = paged_with(&[HLT], DATA, PTE_P | PTE_W);
        install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
        let gate = gate_descriptor(LEGACY_CS, HANDLER as u32, 0xec, 1);
        set_descriptor(&mut h, STACK_SELECTOR, gate);
        h.write(HANDLER, &[HLT]);
        h.write(RING3_CODE, &CALL_GATE);
        enter_ring3(&mut h, esp);
        h.cpu.rip = RING3_CODE;
        h
    };
    let mut h = ring3_call(ALIAS + 0x100);
    assert_eq!(prot_fault(&mut h), DENIED_USER_READ);
    assert_eq!(h.cpu.cr2, ALIAS + 0x100);
    assert_eq!(h.cpu.cpl, 3);
    let mut h = ring3_call(RING3_STACK);
    h.cpu.seg[SEG_SS].limit = RING3_STACK as u32 + 2;
    assert_eq!(prot_fault(&mut h), (12, Some(0)));
}

/// An event that ring 3 handles itself pushes with ring 3's rights, and so does a task gate on
/// the stack of a ring 3 task: `int n` cannot write to the kernel's memory.
#[test]
fn a_frame_for_ring_three_is_written_with_its_rights() {
    use super::test_support::{PTE_P, PTE_W, fault_of};
    let mut h = paged_with(&[HLT], DATA, PTE_P | PTE_W);
    install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
    set_idt_gate(&mut h, 0x30, LEGACY_USER_CS, HANDLER as u32, 0xee);
    enter_ring3(&mut h, ALIAS + 0x100);
    let delivered = h.cpu.deliver_legacy(0x30, None, true);
    assert_eq!(fault_of(delivered), DENIED_USER_WRITE);
    assert_eq!(h.read(DATA + 0xf0, 16), [0; 16]);

    let mut h = paged_with(&[HLT], DATA, PTE_P | PTE_W);
    install_task_gate(&mut h, 13, KERNEL_STACK);
    let mut image = task_image(h.cpu.cr3, LEGACY_USER_CS, 0);
    image[56..60].copy_from_slice(&(ALIAS as u32 + 0x100).to_le_bytes());
    for offset in [72, 80, 84] {
        image[offset..offset + 2].copy_from_slice(&LEGACY_USER_DS.to_le_bytes());
    }
    h.write(LEGACY_SECOND_TSS_BASE, &image);
    let delivered = h.cpu.deliver_legacy(13, Some(0), false);
    assert_eq!(fault_of(delivered), DENIED_USER_WRITE);
}

/// SDM vol. 2, INT n: the EXT bit of a fault raised by a delivery is clear for `int n`, `int3` and
/// `into`, and set for everything the program did not ask for.
#[test]
fn a_fault_during_delivery_has_the_ext_bit_unless_the_program_asked_for_the_event() {
    // pop ebx; hlt
    const POP_ERROR_CODE: [u8; 2] = [0x5b, HLT];
    let rig = |code: &[u8]| {
        let mut h = prot(code);
        set_idt_gate(&mut h, 13, LEGACY_CS, HANDLER as u32, 0x8e);
        h.write(HANDLER, &POP_ERROR_CODE);
        h
    };
    for (code, error_code) in [
        (&[0xcd, 0x30][..], 0x30 * 8 + 2),
        (&[0xcc], 3 * 8 + 2),
        (&[0x0f, 0x0b], 6 * 8 + 2 + 1),
    ] {
        let mut h = rig(code);
        halted(&mut h);
        assert_eq!(h.cpu.gpr[RBX], error_code, "{code:02x?}");
    }
    let mut h = rig(&[HLT]);
    assert!(h.cpu.deliver_hardware_interrupt(0x30).is_none());
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 0x30 * 8 + 2 + 1);
    // ud2 through a gate with a null selector.
    let mut h = rig(&[0x0f, 0x0b]);
    set_idt_gate(&mut h, 6, 0, HANDLER as u32, 0x8e);
    halted(&mut h);
    assert_eq!(h.cpu.gpr[RBX], 1);
}

/// SDM vol. 2, IRET: a 32-bit one loads RF going into virtual-8086 mode and inside it; a 16-bit
/// one has no RF to load.
#[test]
fn iretd_loads_rf_into_and_in_virtual_8086_mode() {
    const V86_FLAGS: u64 = flags::VM | flags::RF | 0x3002;
    let put = |h: &mut Harness, at: u64, words: &[u64], size: usize| {
        for (index, word) in words.iter().enumerate() {
            h.write(at + (index * size) as u64, &word.to_le_bytes()[..size]);
        }
    };
    for (code, size, loads) in [(&[0x66, 0xcf][..], 4, true), (&[0xcf], 2, false)] {
        let mut h = prot(&[0xcf]);
        h.write(0x20000, code);
        let frame = [0, 0x2000, V86_FLAGS, 0x1000, 0x3000, 0, 0, 0, 0];
        h.cpu.gpr[RSP] = DATA;
        put(&mut h, DATA, &frame, 4);
        assert_eq!(h.run(1), Stop::Limit);
        assert_ne!(h.cpu.eflags_full() & flags::VM, 0);
        assert_ne!(h.cpu.eflags_full() & flags::RF, 0, "entering");
        put(&mut h, 0x31000, &[0x10, 0x2000, V86_FLAGS], size);
        assert_eq!(h.run(1), Stop::Limit);
        assert_eq!(h.cpu.rip, 0x10);
        assert_eq!(h.cpu.eflags_full() & flags::RF != 0, loads, "{code:02x?}");
    }
}

/// A return to an outer stack writes what SS.B makes the stack pointer: SP leaves the rest of ESP
/// as it was, whatever the operand size (the leak Linux's espfix hides).
#[test]
fn an_outer_return_to_a_sixteen_bit_stack_writes_sp_only() {
    const NEW_ESP: u64 = 0x1234_5678;
    const RELEASED: u64 = 4;
    const EFLAGS: u64 = 2;
    let code = |size: usize| if size == 4 { RING3_CODE } else { 0x7000 };
    for size in [4usize, 2] {
        for iret in [true, false] {
            for wide_stack in [false, true] {
                let mut snippet = if size == 2 { vec![0x66] } else { vec![] };
                if iret {
                    snippet.push(0xcf);
                } else {
                    snippet.extend([0xca, RELEASED as u8, 0]);
                }
                let mut h = prot(&snippet);
                let flags = if wide_stack { 0xc } else { 0 };
                let stack = super::test_support::descriptor(0, 0xffff, 0xf2, flags);
                set_descriptor(&mut h, STACK_SELECTOR, stack);
                let (cs, ss) = (LEGACY_USER_CS as u64, STACK_SELECTOR as u64 | 3);
                let frame = if iret {
                    vec![code(size), cs, EFLAGS, NEW_ESP, ss]
                } else {
                    // The released bytes.
                    let mut frame = vec![code(size), cs];
                    frame.extend(vec![0; RELEASED as usize / size]);
                    frame.extend([NEW_ESP, ss]);
                    frame
                };
                h.cpu.gpr[RSP] = DATA;
                for (index, word) in frame.iter().enumerate() {
                    h.write(DATA + (index * size) as u64, &word.to_le_bytes()[..size]);
                }
                assert_eq!(h.run(1), Stop::Limit, "{snippet:02x?}");
                assert_eq!(h.cpu.cpl, 3);
                let popped = NEW_ESP & if size == 4 { 0xffff_ffff } else { 0xffff };
                let new = popped + if iret { 0 } else { RELEASED };
                let expected = if wide_stack {
                    new
                } else {
                    DATA & !0xffff | new & 0xffff
                };
                assert_eq!(h.cpu.gpr[RSP], expected, "{snippet:02x?}, B {wide_stack}");
            }
        }
    }
}

/// call far [esp - 8]: the return address goes over the operand, which the call has to find again
/// after its fault.
const CALL_FAR_BELOW_ESP: [u8; 4] = [0xff, 0x5c, 0x24, 0xf8];

/// The descriptor's accessed bit is the last thing that can fault.
#[test]
fn a_far_call_that_cannot_mark_its_descriptor_changes_nothing() {
    use super::test_support::{GDT_BASE, PTE_P};
    let mut h = paged_with(&CALL_FAR_BELOW_ESP, GDT_BASE, PTE_P);
    h.cpu.cr0 |= CR0_WP;
    h.cpu.gdtr.base = ALIAS;
    h.cpu.gpr[RSP] = KERNEL_STACK;
    let mut operand = (HANDLER as u32).to_le_bytes().to_vec();
    operand.extend((LEGACY_CS as u32).to_le_bytes());
    h.write(KERNEL_STACK - 8, &operand);
    assert_eq!(prot_fault(&mut h), DENIED_SUPERVISOR_WRITE);
    assert_eq!(h.cpu.cr2, ALIAS + LEGACY_CS as u64);
    assert_eq!(h.cpu.gpr[RSP], KERNEL_STACK);
    assert_eq!(h.read(KERNEL_STACK - 8, 8), operand);
}

#[test]
fn a_far_call_with_a_faulting_shadow_stack_leaves_its_operand() {
    // Not below 4 GiB, as a far call to 32-bit code needs it: #GP(0).
    const HIGH_SSP: u64 = 1 << 32;
    const SH_STK_EN: u64 = 1;
    for selector in [LEGACY_CS, STACK_SELECTOR] {
        let mut h = prot(&CALL_FAR_BELOW_ESP);
        let gate = gate_descriptor(LEGACY_CS, HANDLER as u32, 0x8c, 0);
        set_descriptor(&mut h, STACK_SELECTOR, gate);
        h.cpu.cr0 |= CR0_WP;
        h.cpu.cr4 |= super::cet::CR4_CET;
        h.cpu.cet.s_cet = SH_STK_EN;
        h.cpu.cet.ssp = HIGH_SSP;
        h.cpu.gpr[RSP] = KERNEL_STACK;
        let mut operand = (HANDLER as u32).to_le_bytes().to_vec();
        operand.extend((selector as u32).to_le_bytes());
        h.write(KERNEL_STACK - 8, &operand);
        assert_eq!(prot_fault(&mut h), (13, Some(0)), "{selector:#x}");
        assert_eq!(h.cpu.gpr[RSP], KERNEL_STACK);
        assert_eq!(h.read(KERNEL_STACK - 8, 8), operand, "{selector:#x}");
    }
}

/// Real mode, call far [bx] with the first slot over the operand and the second across the end of
/// the stack segment.
#[test]
fn a_real_mode_far_call_whose_second_push_faults_stores_nothing() {
    let mut h = Harness::real(&[0xff, 0x1f]);
    let operand = [0x00, 0x7d, 0x34, 0x12];
    h.write(1, &operand);
    h.cpu.gpr[RBX] = 1;
    h.cpu.gpr[RSP] = 3;
    assert!(matches!(h.run(1), Stop::Fault { vector: 12, .. }));
    assert_eq!(reg16(&h, RSP), 3);
    assert_eq!(h.read(1, 4), operand);
}

/// The SDM's VEX and EVEX chapters: both prefixes are #UD in real and virtual-8086 mode, whatever
/// CR4 and XCR0 enable, though 16-bit protected mode has them.
#[test]
fn vex_and_evex_do_not_exist_in_real_or_virtual_8086_mode() {
    // vpxor xmm1, xmm1, xmm1; vpxord zmm1, zmm1, zmm1; andn eax, eax, eax
    let snippets: [&[u8]; 3] = [
        &[0xc5, 0xf1, 0xef, 0xc9, 0xf4],
        &[0x62, 0xf1, 0x75, 0x48, 0xef, 0xc9, 0xf4],
        &[0xc4, 0xe2, 0x78, 0xf2, 0xc0, 0xf4],
    ];
    let undefined = |stop: Stop| {
        matches!(
            stop,
            Stop::Fault {
                vector: exception::VECTOR_INVALID_OPCODE,
                ..
            }
        )
    };
    for code in snippets {
        let enable = |h: &mut Harness| {
            h.cpu.cr4 |= sys::CR4_OSFXSR | sys::CR4_OSXSAVE;
            h.cpu.xcr0 = xsave::XCR0_SUPPORTED;
        };
        let mut h = Harness::real(code);
        enable(&mut h);
        assert!(undefined(h.run(1)), "real mode, {code:02x?}");
        let mut h = Harness::real(code);
        enable(&mut h);
        h.cpu.cr0 |= CR0_PE;
        assert_eq!(h.run(1), Stop::Limit, "protected mode, {code:02x?}");
        let mut h = Harness::real(code);
        enable(&mut h);
        h.cpu.cr0 |= CR0_PE;
        h.cpu.eflags |= flags::VM;
        assert!(undefined(h.run(1)), "virtual-8086 mode, {code:02x?}");
    }
}

/// The last dword of the 32-bit x87 environment has a reserved half in protected mode only; in the
/// real-address format, which virtual-8086 mode uses too, there are zeros above the pointer.
#[test]
fn fnstenv_ends_in_zeros_in_real_and_virtual_8086_mode() {
    const IMAGE: u64 = 0x3000;
    const LAST_WORD: u64 = IMAGE + 24;
    // fnstenv [bx] with a 32-bit operand size; hlt
    const CODE: [u8; 4] = [0x66, 0xd9, 0x37, 0xf4];
    for (cr0, eflags, upper_half) in [
        (0, 0, [0, 0]),
        (CR0_PE, 0, [0xff, 0xff]),
        (CR0_PE, flags::VM, [0, 0]),
    ] {
        let mut h = Harness::real(&CODE);
        h.cpu.gpr[RBX] = IMAGE;
        h.cpu.cr0 |= cr0;
        h.cpu.eflags |= eflags;
        h.write(IMAGE, &[0xaa; 28]);
        assert_eq!(h.run(1), Stop::Limit);
        assert_eq!(h.read(LAST_WORD + 2, 2), upper_half, "{cr0:#x} {eflags:#x}");
    }
}
