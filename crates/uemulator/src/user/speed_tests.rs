//! What the shortcuts for speed must not change: the stop at `syscall`, and code that starts in the
//! interpreter and goes on compiled.

use super::UserExit;
use super::testkit::run_code;

/// Prefixes that `syscall` ignores belong to it: RIP and RCX end up behind all of it.
#[test]
fn a_system_call_with_a_prefix_returns_behind_the_instruction() {
    // mov eax, 110; rex.w syscall; lea rdx, [rip]; sub rdx, rcx; mov edi, edx; mov eax, 231; syscall
    let code = [
        0xb8, 0x6e, 0x00, 0x00, 0x00, 0x48, 0x0f, 0x05, 0x48, 0x8d, 0x15, 0x00, 0x00, 0x00, 0x00,
        0x48, 0x29, 0xca, 0x89, 0xd7, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f, 0x05,
    ];
    const LEA_BYTES: u8 = 7;
    assert_eq!(run_code(&code, &[], |_| {}).0, UserExit::Exited(LEA_BYTES));
}

/// A function that adds its immediate is called 40 times and changed in between, so it is written
/// while it is cold and after it was compiled.
#[test]
fn code_changes_while_it_warms_up() {
    // xor ebx, ebx; mov ebp, 40; l: call f; add ebx, eax; inc byte ptr [rip + f + 1]; dec ebp
    // jnz l; mov edi, ebx; mov eax, 231; syscall; f: mov eax, 1; ret
    let code = [
        0x31, 0xdb, 0xbd, 0x28, 0x00, 0x00, 0x00, 0xe8, 0x15, 0x00, 0x00, 0x00, 0x01, 0xc3, 0xfe,
        0x05, 0x0e, 0x00, 0x00, 0x00, 0xff, 0xcd, 0x75, 0xef, 0x89, 0xdf, 0xb8, 0xe7, 0x00, 0x00,
        0x00, 0x0f, 0x05, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3,
    ];
    let sum: u32 = (1..=40).sum();
    assert_eq!(run_code(&code, &[], |_| {}).0, UserExit::Exited(sum as u8));
}
