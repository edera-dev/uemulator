// Runs one processor's part of a list of litmus tests. The same bytes run on the host
// (litmus_runner.c) and in the emulator (hwcorpus/litmus.rs), so both run the same tests.
//
// rdi = this processor's first job, 128 bytes each, the last one with a zero body:
//     0 body           8 memory of instance 0    16 bytes per instance    24 instances
//    32 results       40 delays                  48 barrier counter       56 processors
//    64 a barrier when (instance & this) == 0    72 the counter's value that opens the next one
//    80 (last job only) the counter of processors that are done
//
// The body gets r15 = the instance's memory and leaves what it read in r8-r13, rsi and rdi, which
// start at zero and end up in the instance's 64 bytes of results. It may use rax, rbx, rcx, rdx
// and the vector registers. A driver that waited for the others before every instance would be at
// the mercy of the host's scheduler; between barriers the processors run through their instances
// side by side.
    .intel_syntax noprefix
    .text
    .globl litmus_driver
litmus_driver:
    mov rbp, rdi
    cld
next_job:
    cmp qword ptr [rbp], 0
    je done
    xor r14d, r14d
instance:
    test r14, [rbp + 64]
    jnz delay
    mov rcx, [rbp + 48]
    mov rax, [rbp + 72]
    lock inc dword ptr [rcx]
wait_barrier:
    pause
    cmp dword ptr [rcx], eax
    jb wait_barrier
    add rax, [rbp + 56]
    mov [rbp + 72], rax
delay:
    mov rax, [rbp + 40]
    movzx ecx, byte ptr [rax + r14]
spin:
    sub ecx, 1
    jns spin
    mov r15, [rbp + 16]
    imul r15, r14
    add r15, [rbp + 8]
    xor r8d, r8d
    xor r9d, r9d
    xor r10d, r10d
    xor r11d, r11d
    xor r12d, r12d
    xor r13d, r13d
    xor esi, esi
    xor edi, edi
    call qword ptr [rbp]
    mov rax, r14
    shl rax, 6
    add rax, [rbp + 32]
    mov [rax], r8
    mov [rax + 8], r9
    mov [rax + 16], r10
    mov [rax + 24], r11
    mov [rax + 32], r12
    mov [rax + 40], r13
    mov [rax + 48], rsi
    mov [rax + 56], rdi
    inc r14
    cmp r14, [rbp + 24]
    jb instance
    sub rbp, -128
    jmp next_job
done:
    mov rcx, [rbp + 80]
    mov eax, [rbp + 56]
    lock inc dword ptr [rcx]
wait_done:
    pause
    cmp dword ptr [rcx], eax
    jb wait_done
    ret
