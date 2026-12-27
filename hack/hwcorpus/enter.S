// Loads the whole architectural state of a case and jumps to it. The case ends by executing
// hlt (a #GP in user mode, so a SIGSEGV) or by faulting; runner.c's signal handler captures
// the state from the signal frame and longjmps back, so there is no return path here.
    .intel_syntax noprefix
    .text
    .globl hw_enter
// rdi = struct entry_state (see runner.c): gpr[16] at 0, rflags at 128, fxsave image at 192,
// zmm[32] at 704, k[8] at 2752, target rip at 2816, compat32 at 2824,
// selectors (cs, ss, ds, es, fs, gs) at 2832, segmented at 2844.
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
    cmp dword ptr [rdi + 2844], 0
    jne 3f
    cmp qword ptr [rdi + 2824], 0
    jne 1f
    mov word ptr [rip + hw_target + 8], cs
    jmp 2f
1:
    // A 64-bit process runs with null DS and ES, which compatibility mode cannot use.
    mov eax, 0x2b
    mov ds, eax
    mov es, eax
    mov word ptr [rip + hw_target + 8], 0x23
    jmp 2f
3:
    // 64-bit mode ignores what is loaded here, but for ss's selector and the fs and gs bases.
    mov ax, [rdi + 2832]
    mov [rip + hw_target + 8], ax
    mov ss, [rdi + 2834]
    mov ds, [rdi + 2836]
    mov es, [rdi + 2838]
    mov fs, [rdi + 2840]
    mov gs, [rdi + 2842]
2:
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
    rex.w jmp fword ptr [rip + hw_target]
    .data
hw_target: .quad 0, 0
    .section .note.GNU-stack,"",@progbits
