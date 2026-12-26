// enter.S for footprint.c: the same state, but entered through iretq, which loads rip, cs, rflags
// and rsp at once. RFLAGS can then have TF or AC set without the loads here trapping, and rsp may
// be any value at all.
    .intel_syntax noprefix
    .text
    .globl footprint_enter
// rdi = struct entry_state (runner.c), rsi = the five quadwords iretq pops.
footprint_enter:
    fxrstor64 [rdi + 192]
    .irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    vmovdqu64 zmm\n, [rdi + 704 + 64 * \n]
    .endr
    .irp n, 0,1,2,3,4,5,6,7
    kmovq k\n, [rdi + 2752 + 8 * \n]
    .endr
    cmp qword ptr [rdi + 2824], 0
    je 1f
    // A 64-bit process runs with null DS and ES, which compatibility mode cannot use.
    mov eax, 0x2b
    mov ds, eax
    mov es, eax
1:
    mov rsp, rsi
    mov rax, [rdi + 0]
    mov rcx, [rdi + 8]
    mov rdx, [rdi + 16]
    mov rbx, [rdi + 24]
    mov rbp, [rdi + 40]
    mov rsi, [rdi + 48]
    mov r8, [rdi + 64]
    mov r9, [rdi + 72]
    mov r10, [rdi + 80]
    mov r11, [rdi + 88]
    mov r12, [rdi + 96]
    mov r13, [rdi + 104]
    mov r14, [rdi + 112]
    mov r15, [rdi + 120]
    mov rdi, [rdi + 56]
    iretq
    .section .note.GNU-stack,"",@progbits
