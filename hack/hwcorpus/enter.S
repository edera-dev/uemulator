// Loads the whole architectural state of a case and jumps to it. The case ends by executing
// hlt (a #GP in user mode, so a SIGSEGV) or by faulting; runner.c's signal handler captures
// the state from the signal frame and longjmps back, so there is no return path here.
    .intel_syntax noprefix
    .text
    .globl hw_enter
// rdi = struct entry_state (see runner.c): gpr[16] at 0, rflags at 128, fxsave image at 192,
// zmm[32] at 704, k[8] at 2752, target rip at 2816.
hw_enter:
    fxrstor64 [rdi + 192]
    .irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    vmovdqu64 zmm\n, [rdi + 704 + 64 * \n]
    .endr
    .irp n, 0,1,2,3,4,5,6,7
    kmovq k\n, [rdi + 2752 + 8 * \n]
    .endr
    mov rax, [rdi + 2816]
    mov [rip + hw_target], rax
    lea rsp, [rdi + 128]
    popfq
    mov rax, [rdi + 0]
    mov rcx, [rdi + 8]
    mov rdx, [rdi + 16]
    mov rbx, [rdi + 24]
    mov rsp, [rdi + 32]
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
    jmp [rip + hw_target]
    .data
hw_target: .quad 0
    .section .note.GNU-stack,"",@progbits
