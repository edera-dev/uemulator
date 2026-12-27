// Which blocks a compiled program executes: runs the jobs of runner.c with a breakpoint on each
// block, taken away when it is hit. A code of its own (not SAME_CODE) is followed by u32 count and
// the blocks' u32 offsets. Prints for each job u8 stop (0 at the final hlt, 1 at a fault, 2 out of
// time), u8 vector, u32 count and the offsets of the blocks hit, in the order of the first time.
// compiled.py chooses what to commit by it.
#define main runner_main
#include "runner.c"
#undef main
#include <sys/time.h>

#define HLT 0xf4
#define TIME_LIMIT_USEC 500000

static uint8_t blob[CODE_MAP];
static uint32_t blocks[CODE_MAP / 4], block_count;
static uint32_t hits[CODE_MAP / 4], hit_count;

// Must leave the segment registers alone: 32-bit code goes on with the ones it has.
static void on_breakpoint(int signal, siginfo_t *info, void *context) {
    ucontext_t *uc = context;
    uint64_t at = uc->uc_mcontext.gregs[REG_RIP] - 1 - CODE_BASE;
    if (at >= CODE_PAGE + CODE_MAP - CODE_BASE || blob[at] == INT3) on_signal(signal, info, context);
    ((uint8_t *)CODE_BASE)[at] = blob[at];
    uc->uc_mcontext.gregs[REG_RIP]--;
    hits[hit_count++] = at;
}

int main(void) {
    __asm__ volatile("rdfsbase %0" : "=r"(host_fs_base));
    unsigned eax, ebx, ecx, edx;
    __cpuid_count(0xd, 0, eax, ebx, ecx, edx);
    xsave_size = ebx;
    uint8_t *code = mmap((void *)CODE_PAGE, CODE_MAP, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    uint8_t *scratch = mmap((void *)SCRATCH, SCRATCH_BYTES, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    uint8_t *stack = mmap((void *)STACK_MAP, STACK_MAP_BYTES, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (code != (void *)CODE_PAGE || scratch != (void *)SCRATCH || stack != (void *)STACK_MAP) {
        perror("mmap");
        return 1;
    }
    static uint8_t altstack[1 << 16];
    stack_t alt = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&alt, NULL);
    struct sigaction action = {0};
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    action.sa_sigaction = on_signal;
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGBUS, SIGALRM};
    for (unsigned i = 0; i < sizeof signals / sizeof *signals; i++)
        sigaction(signals[i], &action, NULL);
    action.sa_sigaction = on_breakpoint;
    sigaction(SIGTRAP, &action, NULL);

    uint32_t code_len, last_code_len = 0;
    while (read_exact(&code_len, 4)) {
        uint32_t entry_offset;
        uint64_t seed;
        uint8_t overrides;
        int same = code_len == SAME_CODE;
        if (same) code_len = last_code_len;
        last_code_len = code_len;
        if (code_len > CODE_MAP - (CODE_BASE - CODE_PAGE) || (!same && !read_exact(blob, code_len)) ||
            (!same && (!read_exact(&block_count, 4) || block_count > CODE_MAP / 4 ||
                       !read_exact(blocks, 4 * block_count))) ||
            !read_exact(&entry_offset, 4) || !read_exact(&seed, 8) || !read_exact(&overrides, 1))
            return 2;
        derive_state(seed);
        for (int i = 0; i < overrides; i++) {
            uint8_t reg;
            uint64_t value;
            if (!read_exact(&reg, 1) || !read_exact(&value, 8)) return 2;
            if (reg < 16) entry.gpr[reg] = value;
            else if (reg == OVERRIDE_MODE) entry.compat32 = value == MODE_COMPAT32;
            else return 3;
        }
        memset(code, 0, CODE_MAP);
        memcpy(code + (CODE_BASE - CODE_PAGE), blob, code_len);
        for (uint32_t i = 0; i < block_count; i++) code[CODE_BASE - CODE_PAGE + blocks[i]] = INT3;
        memcpy(scratch, initial_scratch, SCRATCH_BYTES);
        memset(stack, 0, STACK_MAP_BYTES);
        entry.target = CODE_BASE + entry_offset;
        hit_count = 0;
        memset(&cap, 0, sizeof cap);
        struct itimerval limit = {.it_value.tv_usec = TIME_LIMIT_USEC}, none = {0};
        setitimer(ITIMER_REAL, &limit, NULL);
        if (!sigsetjmp(back, 1)) hw_enter(&entry);
        setitimer(ITIMER_REAL, &none, NULL);

        uint64_t rip = cap.gregs[REG_RIP];
        uint8_t vector = cap.gregs[REG_TRAPNO];
        uint8_t stop = cap.signal == SIGALRM ? 2 : 1;
        if (cap.signal == SIGSEGV && vector == 13 && rip >= CODE_BASE &&
            rip < CODE_PAGE + CODE_MAP && code[rip - CODE_PAGE] == HLT)
            stop = 0;
        fwrite(&stop, 1, 1, stdout);
        fwrite(&vector, 1, 1, stdout);
        fwrite(&hit_count, 4, 1, stdout);
        fwrite(hits, 4, hit_count, stdout);
    }
    return 0;
}
