//! Device registers through the slow path at every operand width: the interpreter and the JIT
//! must agree, and a narrow load must get the bytes of the register it names and nothing else.

use super::diff_tests::*;
use crate::testkit::*;

const APIC_LVT_ERROR: u64 = 0xfee0_0370;
const APIC_TIMER_INITIAL: u64 = 0xfee0_0380;
const IOAPIC_WINDOW: u64 = 0xfec0_0010;
const HPET_COMPARATOR: u64 = 0xfed0_0108;
/// 00:00.0's SMN index register, in ECAM.
const HOST_BRIDGE_SMN_INDEX: u64 = 0xe000_0060;
/// Registers the guest can read back, 32 bits wide or more.
const REGISTERS: [u64; 5] = [
    APIC_LVT_ERROR,
    APIC_TIMER_INITIAL,
    IOAPIC_WINDOW,
    HPET_COMPARATOR,
    HOST_BRIDGE_SMN_INDEX,
];
/// What a program writes to the register before every instruction under test. No byte of it is
/// zero and both its halves are negative, so a missing extension or mask shows.
const PATTERN: u32 = 0x9d8e_afb7;
/// rax before every instruction under test (r15 keeps it).
const RAX_BEFORE: u64 = 0x1122_3344_5566_7788;
const RBX: usize = 3;
const RSI: usize = 6;
const RDI: usize = 7;
const R12: usize = 12;
const R15: usize = 15;

// mov dword ptr [r12], ebx; mov rax, r15; mov edx, 0x41
const BEFORE: &[u8] = &[
    0x41, 0x89, 0x1c, 0x24, 0x4c, 0x89, 0xf8, 0xba, 0x41, 0, 0, 0,
];
// mov [rdi], rax; mov [rdi+8], rdx; pushfq; pop qword ptr [rdi+16]; mov ecx, [r12];
// mov [rdi+24], rcx; add rdi, 32
const RECORD: &[u8] = &[
    0x48, 0x89, 0x07, 0x48, 0x89, 0x57, 0x08, 0x9c, 0x8f, 0x47, 0x10, 0x41, 0x8b, 0x0c, 0x24, 0x48,
    0x89, 0x4f, 0x18, 0x48, 0x83, 0xc7, 0x20,
];
const RECORD_BYTES: usize = 32;

/// Runs each instruction on `address`, in the register at `register`, and returns what each left
/// in rax as the interpreter has it.
fn run_each(register: u64, address: u64, instructions: &[&[u8]]) -> Vec<u64> {
    // mov ecx, 0xfec00000; mov dword ptr [rcx], 0x10: the I/O APIC's first redirection entry.
    let mut code = vec![0xb9, 0, 0, 0xc0, 0xfe, 0xc7, 0x01, 0x10, 0, 0, 0];
    for instruction in instructions {
        code.extend([BEFORE, instruction, RECORD].concat());
    }
    code.push(0xf4);
    let result = check_with(&code, |harness| {
        seed_registers_and_memory(harness);
        harness.cpu.gpr[RBX] = PATTERN as u64;
        harness.cpu.gpr[RSI] = address;
        harness.cpu.gpr[RDI] = SCRATCH;
        harness.cpu.gpr[R12] = register;
        harness.cpu.gpr[R15] = RAX_BEFORE;
    });
    (0..instructions.len())
        .map(|index| {
            let at = SCRATCH as usize + index * RECORD_BYTES;
            u64::from_le_bytes(result.interpreter.cpu.ram[at..][..8].try_into().unwrap())
        })
        .collect()
}

/// An instruction, and what it leaves in rax when the bytes at its operand are the argument.
type Load = (&'static [u8], fn(u64) -> u64);

#[test]
fn loads_of_device_registers_get_the_bytes_they_name() {
    let loads: &[Load] = &[
        // mov al, [rsi]; mov ax, [rsi]; mov eax, [rsi]
        (&[0x8a, 0x06], |v| RAX_BEFORE & !0xff | v & 0xff),
        (&[0x66, 0x8b, 0x06], |v| RAX_BEFORE & !0xffff | v & 0xffff),
        (&[0x8b, 0x06], |v| v & 0xffff_ffff),
        // movzx eax, byte ptr [rsi]; movzx eax, word ptr [rsi]
        (&[0x0f, 0xb6, 0x06], |v| v & 0xff),
        (&[0x0f, 0xb7, 0x06], |v| v & 0xffff),
        // movsx eax, byte ptr [rsi]; movsx eax, word ptr [rsi]
        (&[0x0f, 0xbe, 0x06], |v| v as i8 as u32 as u64),
        (&[0x0f, 0xbf, 0x06], |v| v as i16 as u32 as u64),
        // movsx rax, byte ptr [rsi]; movsx rax, word ptr [rsi]; movsxd rax, dword ptr [rsi]
        (&[0x48, 0x0f, 0xbe, 0x06], |v| v as i8 as u64),
        (&[0x48, 0x0f, 0xbf, 0x06], |v| v as i16 as u64),
        (&[0x48, 0x63, 0x06], |v| v as i32 as u64),
        // movbe ax, [rsi]; movbe eax, [rsi]
        (&[0x66, 0x0f, 0x38, 0xf0, 0x06], |v| {
            RAX_BEFORE & !0xffff | (v as u16).swap_bytes() as u64
        }),
        (&[0x0f, 0x38, 0xf0, 0x06], |v| {
            (v as u32).swap_bytes() as u64
        }),
    ];
    let instructions: Vec<&[u8]> = loads.iter().map(|load| load.0).collect();
    for lane in 0..4 {
        let seen = run_each(APIC_TIMER_INITIAL, APIC_TIMER_INITIAL + lane, &instructions);
        for ((bytes, expected), seen) in loads.iter().zip(seen) {
            assert_eq!(
                seen,
                expected(PATTERN as u64 >> (8 * lane)),
                "{bytes:02x?} at byte {lane}"
            );
        }
    }
    for register in REGISTERS {
        for lane in 0..8 {
            run_each(register, register + lane, &instructions);
        }
    }
}

/// Instructions whose operand is a device register, by width: the arithmetic ones would show the
/// register's other bytes in their flags or their result.
#[test]
fn arithmetic_on_device_registers_agrees_at_every_width() {
    // The byte, word, dword and qword forms of an opcode pair with `rest` after the opcode.
    let widths = |opcode: &[u8], byte_rest: &[u8], rest: &[u8]| -> Vec<Vec<u8>> {
        let (last, escape) = opcode.split_last().unwrap();
        let form =
            |prefix: &[u8], opcode: u8, rest: &[u8]| [prefix, escape, &[opcode], rest].concat();
        vec![
            form(&[], last & !1, byte_rest),
            form(&[0x66], *last, rest),
            form(&[], *last, rest),
            form(&[0x48], *last, rest),
        ]
    };
    let same = |opcode: &[u8], rest: &[u8]| widths(opcode, rest, rest);
    let mut instructions: Vec<Vec<u8>> = Vec::new();
    // add, or, adc, sbb, and, sub, xor, cmp: rax with [rsi], then [rsi] with rax.
    for operation in 0..8u8 {
        instructions.extend(same(&[operation << 3 | 3], &[0x06]));
        instructions.extend(same(&[operation << 3 | 1], &[0x06]));
    }
    instructions.extend(same(&[0x85], &[0x06])); // test [rsi], rax
    instructions.extend(same(&[0x89], &[0x06])); // mov [rsi], rax
    instructions.extend(same(&[0x87], &[0x06])); // xchg [rsi], rax
    instructions.extend(same(&[0x0f, 0xc1], &[0x06])); // xadd [rsi], rax
    instructions.extend(same(&[0x0f, 0xb1], &[0x16])); // cmpxchg [rsi], rdx
    // not, neg, mul, imul on [rsi]
    for extension in 2..6u8 {
        instructions.extend(same(&[0xf7], &[extension << 3 | 6]));
    }
    // inc, dec [rsi]
    instructions.extend(same(&[0xff], &[0x06]));
    instructions.extend(same(&[0xff], &[0x0e]));
    // rol, ror, rcl, rcr, shl, shr, sar [rsi], 3
    for extension in [0u8, 1, 2, 3, 4, 5, 7] {
        instructions.extend(same(&[0xc1], &[extension << 3 | 6, 3]));
    }
    // test [rsi], imm and mov [rsi], imm, whose immediates vary with the width
    for (opcode, extension) in [(0xf7u8, 0u8), (0xc7, 0)] {
        let modrm = extension << 3 | 6;
        instructions.push(vec![opcode & !1, modrm, 0x81]);
        instructions.push(vec![0x66, opcode, modrm, 0x81, 0x7e]);
        instructions.push(vec![opcode, modrm, 0x81, 0x7e, 0x3c, 0xa5]);
        instructions.push(vec![0x48, opcode, modrm, 0x81, 0x7e, 0x3c, 0xa5]);
    }
    // bt, bts, btr, btc [rsi], 5
    for extension in 4..8u8 {
        for prefix in [&[0x66][..], &[], &[0x48]] {
            let tail = [0x0f, 0xba, extension << 3 | 6, 5];
            instructions.push([prefix, &tail].concat());
        }
    }
    // lock add [rsi], eax; lock or word ptr [rsi], ax; sete [rsi]; imul ax, [rsi]; popcnt ax, [rsi]
    instructions.push(vec![0xf0, 0x01, 0x06]);
    instructions.push(vec![0x66, 0xf0, 0x09, 0x06]);
    instructions.push(vec![0x0f, 0x94, 0x06]);
    instructions.push(vec![0x66, 0x0f, 0xaf, 0x06]);
    instructions.push(vec![0x66, 0xf3, 0x0f, 0xb8, 0x06]);
    for register in REGISTERS {
        for lane in 0..3 {
            // Few enough for a program of a page or so.
            for batch in instructions.chunks(24) {
                let batch: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
                run_each(register, register + lane, &batch);
            }
        }
    }
}

/// The divide lowerings take a divisor extended to the host register.
#[test]
fn a_divide_by_a_device_register_divides_by_the_bytes_it_names() {
    // div word ptr [rsi]; div dword ptr [rsi]
    let divides: [&[u8]; 2] = [&[0x66, 0xf7, 0x36], &[0xf7, 0x36]];
    for lane in 0..=2 {
        let quotients = run_each(APIC_TIMER_INITIAL, APIC_TIMER_INITIAL + lane, &divides);
        let divisor = PATTERN >> (8 * lane);
        // rdx holds 0x41 and rax `RAX_BEFORE`.
        let word = 0x41_7788 / (divisor & 0xffff);
        assert_eq!(quotients[0], RAX_BEFORE & !0xffff | word as u64);
        assert_eq!(quotients[1], 0x41_5566_7788 / divisor as u64);
    }
}
