// Runs one instruction over many input vectors on the host CPU, fast: what undefined.py and
// approx.py measure with, where runner.c's whole-state cases would take hours. Linked without PIE
// (undefined.py builds it), so that its code and stack lie below 4 GiB, where 32-bit code can
// reach them.
//
// Input on stdin, repeated until EOF: u32 code length, u32 bits (64 or 32), u32 vector count, the
// code bytes, then the vectors. Output: the vectors after the instruction. A vector that raised a
// signal comes back with `fault` set to its number and the rest as it went in.
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define MAX_CODE_BYTES 64
#define NOISE_KINDS 4

struct vector {
    uint64_t gpr[6]; // rax, rcx, rdx, rbx, rsi, rdi
    uint64_t rflags;
    uint32_t noise; // what ran before the instruction, and how the junk registers start
    uint32_t fault;
    uint8_t xmm[2][16];
    uint32_t mxcsr;
    uint8_t x87[108]; // fnsave's 32-bit image
};
_Static_assert(__builtin_offsetof(struct vector, rflags) == 48, "layout");
_Static_assert(__builtin_offsetof(struct vector, xmm) == 64, "layout");
_Static_assert(__builtin_offsetof(struct vector, mxcsr) == 96, "layout");
_Static_assert(__builtin_offsetof(struct vector, x87) == 100, "layout");
_Static_assert(sizeof(struct vector) == 208, "layout");

// Far pointer to the 32-bit copy of the code, and the stack both kinds run on.
struct {
    uint32_t offset;
    uint16_t selector;
} __attribute__((packed)) probe_far = {0, 0x23};
uint8_t probe_stack[1 << 14] __attribute__((aligned(64)));
void *probe_near;

void probe_run(struct vector *v, uint64_t compat);

// The noise leaves the flags, the ports and the merge state of the flags different before the
// vector's own flags and registers are loaded; a result that depends on it is not a function of
// the instruction's inputs.
__asm__(".intel_syntax noprefix\n"
        ".text\n"
        "probe_run:\n"
        "push rbx\n push rbp\n push r12\n push r13\n push r14\n push r15\n"
        "mov r15, rdi\n mov r14, rsi\n mov r13, rsp\n"
        "lea rsp, [probe_stack + 0x3f00]\n"
        "ldmxcsr [r15 + 96]\n"
        "frstor [r15 + 100]\n"
        "movups xmm0, [r15 + 64]\n movups xmm1, [r15 + 80]\n"
        "mov eax, [r15 + 56]\n mov r8d, eax\n and eax, 3\n"
        "imul r9, r8, 0x5bd1e995\n mov r10, r9\n not r10\n mov r11, r8\n ror r11, 7\n"
        "cmp eax, 1\n je 1f\n cmp eax, 2\n je 2f\n cmp eax, 3\n je 3f\n jmp 4f\n"
        "1: mov ecx, r8d\n shl r9, cl\n rcl r10d, 5\n jmp 4f\n"
        "2: mov rax, r9\n xor edx, edx\n lea rcx, [r8 + 3]\n div rcx\n bsf r12d, edx\n jmp 4f\n"
        "3: mul r10\n imul r11, r9\n  add r11b, 0x7f\n"
        "4: push [r15 + 48]\n"
        "mov rax, [r15]\n mov rcx, [r15 + 8]\n mov rdx, [r15 + 16]\n mov rbx, [r15 + 24]\n"
        "mov rsi, [r15 + 32]\n mov rdi, [r15 + 40]\n"
        "test r14, r14\n jnz 5f\n"
        "popfq\n call [probe_near]\n jmp 6f\n"
        "5: popfq\n call fword ptr [probe_far]\n"
        "6: pushfq\n pop [r15 + 48]\n"
        "mov [r15], rax\n mov [r15 + 8], rcx\n mov [r15 + 16], rdx\n mov [r15 + 24], rbx\n"
        "mov [r15 + 32], rsi\n mov [r15 + 40], rdi\n"
        "movups [r15 + 64], xmm0\n movups [r15 + 80], xmm1\n"
        "stmxcsr [r15 + 96]\n"
        "fnsave [r15 + 100]\n"
        "cld\n mov rsp, r13\n"
        "pop r15\n pop r14\n pop r13\n pop r12\n pop rbp\n pop rbx\n"
        "ret\n"
        ".att_syntax\n");

static sigjmp_buf back;

static void on_signal(int signal) {
    siglongjmp(back, signal);
}

static int read_exact(void *buffer, size_t len) {
    return fread(buffer, 1, len, stdin) == len;
}

int main(void) {
    uint8_t *code = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (code == MAP_FAILED) return 1;
    probe_near = code;
    probe_far.offset = (uint32_t)(uintptr_t)code;
    static uint8_t altstack[1 << 16];
    stack_t alt = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&alt, NULL);
    struct sigaction action = {.sa_handler = on_signal, .sa_flags = SA_ONSTACK};
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGTRAP, SIGBUS};
    for (unsigned i = 0; i < sizeof signals / sizeof *signals; i++)
        sigaction(signals[i], &action, NULL);
    uint32_t header[3];
    while (read_exact(header, sizeof header)) {
        uint32_t code_len = header[0], bits = header[1], count = header[2];
        uint8_t body[MAX_CODE_BYTES];
        if (code_len >= sizeof body || !read_exact(body, code_len)) return 2;
        body[code_len] = bits == 32 ? 0xcb : 0xc3; // retf, ret
        memset(code, 0xf4, 256);
        memcpy(code, body, code_len + 1);
        __builtin___clear_cache((char *)code, (char *)code + 256);
        struct vector *vectors = malloc((size_t)count * sizeof *vectors);
        if (!vectors || !read_exact(vectors, (size_t)count * sizeof *vectors)) return 2;
        for (volatile uint32_t i = 0; i < count; i++) {
            struct vector before = vectors[i];
            int signal = sigsetjmp(back, 1);
            if (!signal) {
                probe_run(&vectors[i], bits == 32);
            } else {
                __asm__ volatile("fninit");
                vectors[i] = before;
                vectors[i].fault = signal;
            }
        }
        fwrite(vectors, sizeof *vectors, count, stdout);
        free(vectors);
    }
    return 0;
}
