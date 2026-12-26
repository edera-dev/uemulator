// Runs AMX instructions on the host for host_only.py. Each job is a tile configuration, the
// contents of tiles 0 to 2 (each in its configured shape, rows packed), and an instruction or two.
// The answer is how it ended, the configuration sttilecfg reports, MXCSR, and the 8 tiles.

#define _GNU_SOURCE
#include <immintrin.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18
#define TILES 8
#define TILE_BYTES 1024
#define ROW_BYTES 64
#define MAX_CODE 64
#define RET 0xc3
#define MXCSR_IN 0x1f80

struct job {
    uint8_t config[64];
    uint8_t sources[3][TILE_BYTES];
    uint32_t load_first;  // whether ldtilecfg and the loads come before the code, or the code is all
    uint32_t code_bytes;
    uint8_t code[MAX_CODE];
};

struct answer {
    uint32_t signal, trap;  // both 0: it returned
    uint32_t mxcsr, tiles_lost;
    uint8_t config[64];
    uint8_t tiles[TILES][TILE_BYTES];
};

static sigjmp_buf escape;
static volatile int caught, trap;

static void handler(int number, siginfo_t *info, void *context) {
    (void)info;
    caught = number;
    trap = ((ucontext_t *)context)->uc_mcontext.gregs[REG_TRAPNO];
    siglongjmp(escape, 1);
}

#define STORE(n) _tile_stored(n, answer.tiles[n], ROW_BYTES)

__attribute__((target("amx-tile"))) static void load(const struct job *job) {
    _tile_loadconfig(job->config);
    if (job->config[48] && job->config[16]) _tile_loadd(0, job->sources[0], ROW_BYTES);
    if (job->config[49] && job->config[18]) _tile_loadd(1, job->sources[1], ROW_BYTES);
    if (job->config[50] && job->config[20]) _tile_loadd(2, job->sources[2], ROW_BYTES);
}

int main(void) {
    static struct job job;
    static struct answer answer;
    if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)) return 2;
    struct sigaction action = {.sa_sigaction = handler, .sa_flags = SA_SIGINFO | SA_NODEFER};
    sigaction(SIGILL, &action, 0);
    sigaction(SIGSEGV, &action, 0);
    sigaction(SIGFPE, &action, 0);
    uint8_t *code = mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    while (fread(&job, sizeof job, 1, stdin) == 1) {
        memset(&answer, 0, sizeof answer);
        memcpy(code, job.code, job.code_bytes);
        code[job.code_bytes] = RET;
        caught = trap = 0;
        if (!sigsetjmp(escape, 1)) {
            if (job.load_first) load(&job);
            _mm_setcsr(MXCSR_IN);
            // rdi: the configuration; rsi: tile 1's bytes; rdx: a stride; rcx: where tile 7 is
            // stored, for instructions that take memory.
            ((void (*)(const void *, const void *, uint64_t, void *))code)(job.config, job.sources[1], 32, answer.tiles[7]);
        }
        answer.mxcsr = _mm_getcsr();
        answer.signal = caught;
        answer.trap = trap;
        __asm__ volatile("sttilecfg %0" : "=m"(answer.config));
        // A tile with no rows cannot be stored, tile 7's place holds the code's own store, and some
        // configurations that load do not let a tile be stored at all.
#define KEEP(n) if (answer.config[48 + n] && answer.config[16 + 2 * n]) STORE(n)
        if (sigsetjmp(escape, 1)) {
            answer.tiles_lost = 1;
        } else {
            KEEP(0); KEEP(1); KEEP(2); KEEP(3); KEEP(4); KEEP(5); KEEP(6);
        }
        __asm__ volatile("tilerelease");
        fwrite(&answer, sizeof answer, 1, stdout);
    }
    return 0;
}
