// Runs the floating-point stubs of float_tables.py on the host CPU, at the addresses the replay
// (crates/uemulator/src/cpu/hwcorpus/float_tables.rs) uses, so that both run the same bytes.
//
// A stub gets arrays of operands in rsi, rdx and rcx, the control word (MXCSR or FCW) at r8, room
// for results at rdi and for status words at rbx, a count in r9, and ends in hlt.
//
// Input on stdin, repeated until EOF: a struct request, the code, the three operand arrays.
//   BATCH: the stub loops over the arrays itself. Output: the result and status areas.
//   SINGLE: the stub handles one vector and is run `count` times, each with pointers STRIDE
//   further and a control word of its own (after the operands: count u32). Output per run: struct
//   outcome.
#define _GNU_SOURCE
#include <cpuid.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#define CODE_PAGE 0x1000000ull
#define CODE_BASE 0x1000200ull
#define SCRATCH 0x400000ull
#define SCRATCH_BYTES 0x100000ull
#define AREA_BYTES 0x20000ull
#define RESULTS (SCRATCH + 3 * AREA_BYTES)
#define STATUS (SCRATCH + 4 * AREA_BYTES)
#define CONTROL (SCRATCH + 5 * AREA_BYTES)
#define STRIDE 64
#define PATTERN 0xa5
#define MAX_CODE 4096
#define HLT 0xf4

enum { BATCH, SINGLE };

struct request {
    uint32_t kind, code_bytes, count, control;
    uint32_t operand_bytes[3];
    uint32_t result_bytes, status_bytes;
};

struct outcome {
    uint32_t vector, mxcsr;
    uint8_t zmm0[64];
    uint64_t rax, k1, rflags;
};
_Static_assert(sizeof(struct outcome) == 96, "layout");

static sigjmp_buf back;
static struct outcome outcome;
static uint32_t avx_offset, opmask_offset, zmm_hi256_offset;

static void on_signal(int signal, siginfo_t *info, void *context) {
    (void)signal;
    (void)info;
    ucontext_t *uc = context;
    const uint8_t *xs = (const uint8_t *)uc->uc_mcontext.fpregs;
    uint64_t present;
    memcpy(&present, xs + 512, 8);
    memset(&outcome, 0, sizeof outcome);
    outcome.vector = uc->uc_mcontext.gregs[REG_TRAPNO];
    uint64_t rip = uc->uc_mcontext.gregs[REG_RIP];
    if (outcome.vector == 13 && rip >= CODE_PAGE && rip < CODE_PAGE + MAX_CODE + 512 &&
        *(uint8_t *)rip == HLT)
        outcome.vector = 0;
    memcpy(&outcome.mxcsr, xs + 24, 4);
    if (present & 2) memcpy(outcome.zmm0, xs + 160, 16);
    if (present & 4) memcpy(outcome.zmm0 + 16, xs + avx_offset, 16);
    if (present & 0x40) memcpy(outcome.zmm0 + 32, xs + zmm_hi256_offset, 32);
    if (present & 0x20) memcpy(&outcome.k1, xs + opmask_offset + 8, 8);
    outcome.rax = uc->uc_mcontext.gregs[REG_RAX];
    outcome.rflags = uc->uc_mcontext.gregs[REG_EFL];
    siglongjmp(back, 1);
}

static int read_exact(void *buffer, size_t len) {
    return fread(buffer, 1, len, stdin) == len;
}

// Every register a stub may leave to chance starts as the same pattern: rax, k1 and zmm0.
static void enter(uint64_t run, uint64_t count, uint64_t control) {
    static uint8_t pattern[64] __attribute__((aligned(64)));
    memset(pattern, PATTERN, sizeof pattern);
    if (sigsetjmp(back, 0)) return;
    register uint64_t rcx __asm__("rcx") = SCRATCH + 2 * AREA_BYTES + run * STRIDE;
    register uint64_t r8 __asm__("r8") = control;
    register uint64_t r9 __asm__("r9") = count;
    register uint64_t rax __asm__("rax") = 0xa5a5a5a5a5a5a5a5ull;
    register uint64_t r10 __asm__("r10") = CODE_BASE;
    register const uint8_t *r11 __asm__("r11") = pattern;
    __asm__ volatile("vmovdqu64 (%%r11), %%zmm0\n kmovq %%rax, %%k1\n fninit\n"
                     "cmp %%rax, %%rax\n" // ZF and PF, nothing else
                     "jmp *%%r10"
                     :
                     : "S"(SCRATCH + run * STRIDE), "d"(SCRATCH + AREA_BYTES + run * STRIDE),
                       "r"(rcx), "D"(RESULTS), "b"(STATUS), "r"(r8), "r"(r9), "r"(rax), "r"(r10),
                       "r"(r11)
                     : "memory", "cc");
    __builtin_unreachable();
}

int main(void) {
    unsigned eax, ebx, ecx, edx;
    __cpuid_count(0xd, 2, eax, ebx, ecx, edx);
    avx_offset = ebx;
    __cpuid_count(0xd, 5, eax, ebx, ecx, edx);
    opmask_offset = ebx;
    __cpuid_count(0xd, 6, eax, ebx, ecx, edx);
    zmm_hi256_offset = ebx;
    uint8_t *code = mmap((void *)CODE_PAGE, MAX_CODE + 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    uint8_t *scratch = mmap((void *)SCRATCH, SCRATCH_BYTES, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (code != (void *)CODE_PAGE || scratch != (void *)SCRATCH) {
        perror("mmap");
        return 1;
    }
    static uint8_t altstack[1 << 16];
    stack_t alt = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&alt, NULL);
    // Not masked while the handler runs, so that leaving it needs no system call.
    struct sigaction action = {.sa_sigaction = on_signal,
                               .sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER};
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGTRAP, SIGBUS};
    for (unsigned i = 0; i < sizeof signals / sizeof *signals; i++)
        sigaction(signals[i], &action, NULL);

    struct request request;
    while (read_exact(&request, sizeof request)) {
        if (request.code_bytes > MAX_CODE) return 2;
        memset(code, HLT, MAX_CODE + 4096);
        if (!read_exact(code + (CODE_BASE - CODE_PAGE), request.code_bytes)) return 2;
        memset(scratch, 0, SCRATCH_BYTES);
        for (int i = 0; i < 3; i++)
            if (request.operand_bytes[i] > AREA_BYTES ||
                !read_exact(scratch + i * AREA_BYTES, request.operand_bytes[i]))
                return 2;
        if (request.kind == BATCH) {
            if (request.result_bytes > AREA_BYTES || request.status_bytes > AREA_BYTES) return 2;
            memcpy((void *)CONTROL, &request.control, 4);
            enter(0, request.count, CONTROL);
            if (outcome.vector) {
                fprintf(stderr, "vector %u in a batch\n", outcome.vector);
                return 3;
            }
            fwrite((void *)RESULTS, 1, request.result_bytes, stdout);
            fwrite((void *)STATUS, 1, request.status_bytes, stdout);
        } else {
            if (!read_exact((void *)CONTROL, 4 * (size_t)request.count)) return 2;
            for (volatile uint32_t run = 0; run < request.count; run++) {
                enter(run, 1, CONTROL + 4 * run);
                fwrite(&outcome, sizeof outcome, 1, stdout);
            }
        }
        fflush(stdout);
    }
    return 0;
}
