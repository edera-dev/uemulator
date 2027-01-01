// Runs hardware-corpus cases on the host CPU and records what the hardware did, so the
// emulator's interpreter and JIT can be checked against real silicon rather than against each
// other. gen.py drives it; the record format is docs/spec/hardware-corpus-format.md.
//
// Every case runs at the guest addresses the test harness uses (code at CODE_BASE, data at
// SCRATCH, stack below STACK_TOP), so pointers left in registers compare equal. The initial
// state is derived from a seed by the same generator the Rust side implements (derive_state
// below and `State::derive` there): change one, change both.
//
// Input on stdin, repeated until EOF:
//   u32 code_len, code bytes (placed at CODE_BASE; none if code_len is SAME_CODE, which means those
//   of the case before), u32 entry offset, u64 seed,
//   u8 override count, (u8 register, u64 value) per override.
// Output on stdout per case: u32 length, then the expected-state record.
//
// `runner --probe` reads the same input but resets only the first page of code between cases
// and prints just u8 stop, u8 vector, u64 rip for each: enough to map which encodings exist,
// fast enough to ask about hundreds of thousands of them (opcode_space.py).
//
// `runner --quick` writes the same records with 0 for the hash of a region whose runs are all there,
// and clears only the first QUICK_CODE_BYTES of code between cases: the hashes are most of the time
// of a short case. For programs that are replayed and thrown away (sequences.py).
#define _GNU_SOURCE
#include <cpuid.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>

#define CODE_PAGE 0x1000000ull
#define CODE_BASE 0x1000200ull
#define CODE_MAP 0x200000ull
#define SCRATCH 0x400000ull
#define SCRATCH_BYTES 0x100000ull
#define SEEDED_BYTES 0x10000ull
#define STACK_MAP 0x700000ull
#define STACK_MAP_BYTES 0x110000ull
#define STACK_TOP 0x800000ull
#define STACK_WINDOW 0x10000ull
#define MAX_RUN_BYTES 4096
#define PROBE_CODE_BYTES 4096
#define QUICK_CODE_BYTES 0x10000
#define INT3 0xcc
#define SAME_CODE 0xffffffffu

#define OVERRIDE_RFLAGS 16
#define OVERRIDE_MXCSR 17
#define OVERRIDE_FCW 18
// How the case runs: 0 or 1 in 64-bit mode (the emulator replays 1 at CPL 3, natively they are
// the same), 2 in 32-bit compatibility mode.
#define OVERRIDE_MODE 19
#define MODE_COMPAT32 2
// Segmented cases (segments.h): the starting selectors and the LDT.
#define OVERRIDE_SELECTORS 20
#define OVERRIDE_FS_GS 21
#define OVERRIDE_LDT 22
// 40 to 49 say what the replay must not compare; they mean nothing here.
#define FIRST_LABEL_OVERRIDE 40
#define LAST_LABEL_OVERRIDE 49
// Where to map the code a second time, for cases that store to it through another address.
#define OVERRIDE_CODE_ALIAS 60

#define PAGE_FAULT_VECTOR 14

#define ARITH_FLAGS 0x8d5ull
#define RFLAGS_RESERVED 0x2ull

struct entry_state {
    uint64_t gpr[16];
    uint64_t rflags;
    uint64_t pad[7];
    uint8_t fx[512] __attribute__((aligned(16)));
    uint8_t zmm[32][64];
    uint64_t k[8];
    uint64_t target;
    uint64_t compat32;
    // cs, ss, ds, es, fs, gs of a segmented case; `segmented` is 0 for every other one.
    uint16_t selectors[6];
    uint32_t segmented;
} __attribute__((aligned(64)));

_Static_assert(__builtin_offsetof(struct entry_state, rflags) == 128, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, fx) == 192, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, zmm) == 704, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, k) == 2752, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, target) == 2816, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, compat32) == 2824, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, selectors) == 2832, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, segmented) == 2844, "layout");

void hw_enter(struct entry_state *state) __attribute__((noreturn));

#include "segments.h"

static uint64_t rng;
static uint64_t next(void) {
    rng += 0x9e3779b97f4a7c15ull;
    uint64_t z = rng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static const uint64_t BOUNDARIES[16] = {
    0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000,
    0xffffffff, 0x7fffffffffffffffull, 0x8000000000000000ull, 0x100000000ull,
    0xffffffff00000000ull, 0x8000000000000001ull, 0x8080808080808080ull, 0x0101010101010101ull,
};

// Each draw is its own statement: C leaves the order of two calls in one expression open, and the
// format (docs/spec/hardware-corpus-format.md) does not.
static uint64_t interesting(void) {
    uint64_t pick = next() % 16, boundary;
    switch (pick) {
    case 0: return 0;
    case 1: return 1;
    case 2: return ~0ull;
    case 3: return next() & 0xff;
    case 4: return next() & 0xffff;
    case 5: return next() & 0xffffffff;
    case 6: return BOUNDARIES[next() % 16];
    case 7:
        boundary = BOUNDARIES[next() % 16];
        return boundary + (next() % 3) - 1;
    case 8: return (uint64_t)((int64_t)(next() % 512) - 256);
    default: return next();
    }
}

static const uint32_t SINGLES[32] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x3fc00000, 0x3dcccccd, 0x40400000, 0xc0200000,
    0x501502f9, 0x2edbe6ff, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0x00000001, 0x7f7fffff,
    0x4b800001, 0x3f000000, 0x477fe000, 0xf149f2ca, 0x00800000, 0x807fffff, 0x47f12065, 0x4f000000,
    0xcf000001, 0x3eaaaaab, 0x40e00000, 0x437f8000, 0xbf400000, 0x7e967699, 0x4f800000, 0xffc00001,
};

static const uint64_t DOUBLES[16] = {
    0x0000000000000000ull, 0x8000000000000000ull, 0x3ff0000000000000ull, 0xbff8000000000000ull,
    0x3fb999999999999aull, 0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff8000000000000ull,
    0x7ff0000000000001ull, 0x0000000000000001ull, 0x7fefffffffffffffull, 0x41e0000000000000ull,
    0xc3e0000000000000ull, 0x4415af1d78b58c40ull, 0x3fd5555555555555ull, 0x0010000000000000ull,
};

static uint64_t vector_lane(void) {
    uint64_t pick = next() % 8, low;
    switch (pick) {
    case 4:
        low = SINGLES[next() % 32];
        return low | (uint64_t)SINGLES[next() % 32] << 32;
    case 5: return DOUBLES[next() % 16];
    case 6: return next() & 0x00ff00ff00ff00ffull;
    case 7: return interesting();
    default: return next();
    }
}

static struct entry_state entry;
static uint8_t initial_scratch[SCRATCH_BYTES];
static uint8_t initial_code[CODE_MAP - (CODE_BASE - CODE_PAGE)];

static void derive_state(uint64_t seed) {
    memset(&entry, 0, sizeof entry);
    rng = seed;
    for (int i = 0; i < 16; i++) entry.gpr[i] = interesting();
    entry.rflags = (next() & ARITH_FLAGS) | RFLAGS_RESERVED;
    for (int v = 0; v < 32; v++)
        for (int lane = 0; lane < 8; lane++) {
            uint64_t value = vector_lane();
            memcpy(&entry.zmm[v][lane * 8], &value, 8);
        }
    for (int i = 0; i < 8; i++) entry.k[i] = next();
    memset(initial_scratch, 0, sizeof initial_scratch);
    for (uint64_t at = 0; at < SEEDED_BYTES; at += 8) {
        uint64_t value = vector_lane();
        memcpy(initial_scratch + at, &value, 8);
    }
    entry.gpr[4] = STACK_TOP;
    // fninit state: control word 0x37f, everything else zero; MXCSR at its reset value.
    uint16_t fcw = 0x37f;
    uint32_t mxcsr = 0x1f80;
    memcpy(entry.fx + 0, &fcw, 2);
    memcpy(entry.fx + 24, &mxcsr, 4);
}

static size_t xsave_size;
static uint32_t avx_offset, opmask_offset, zmm_hi256_offset, hi16_zmm_offset;

struct captured {
    int signal;
    uint64_t gregs[NGREG];
    uint8_t xsave[16384];
};
static struct captured cap;
static sigjmp_buf back;

// The runner's own FS base (its thread pointer); a case may change it.
static uint64_t host_fs_base;

// Undoes what a case can leave behind that would break the C code below: RFLAGS.AC (which would
// make every misaligned access of memcpy raise #AC), the segment registers and their bases.
// Runs first in the handler, which must not touch thread-local data before it.
static inline __attribute__((always_inline)) void restore_host_state(void) {
    capture_segments();
    __asm__ volatile("pushfq\n andq $~0x40000, (%%rsp)\n popfq\n"
                     "movl %3, %%ss\n"
                     "movl %0, %%ds\n movl %0, %%es\n movl %0, %%fs\n movl %0, %%gs\n"
                     "wrfsbase %1\n wrgsbase %2\n"
                     :
                     : "r"(0), "r"(host_fs_base), "r"(0ull), "r"(USER_DS)
                     : "memory", "cc");
}

static void on_signal(int signal, siginfo_t *info, void *context) {
    restore_host_state();
    (void)info;
    ucontext_t *uc = context;
    cap.signal = signal;
    memcpy(cap.gregs, uc->uc_mcontext.gregs, sizeof cap.gregs);
    memcpy(cap.xsave, uc->uc_mcontext.fpregs, xsave_size);
    siglongjmp(back, 1);
}

static void out(const void *bytes, size_t len, uint8_t **cursor) {
    memcpy(*cursor, bytes, len);
    *cursor += len;
}

static uint64_t fnv(const uint8_t *bytes, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; i++) hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    return hash;
}

static int quick;

// Hash of the final region plus the runs that differ from the initial contents, or no runs
// (count 0xffffffff) when more than MAX_RUN_BYTES changed.
static void region(uint64_t base, const uint8_t *now, const uint8_t *before, size_t len,
                   uint8_t **cursor) {
    uint32_t len32 = len;
    uint64_t hash = quick ? 0 : fnv(now, len);
    out(&base, 8, cursor);
    out(&len32, 4, cursor);
    uint8_t *hash_at = *cursor;
    out(&hash, 8, cursor);
    uint8_t *count_at = *cursor;
    uint32_t count = 0, total = 0;
    out(&count, 4, cursor);
    for (size_t i = 0; i < len;) {
        if (i + 8 <= len && !memcmp(now + i, before + i, 8)) {
            i += 8;
            continue;
        }
        if (now[i] == before[i]) {
            i++;
            continue;
        }
        size_t end = i;
        // Merge runs separated by short equal gaps so a record stays readable.
        while (end < len && end - i < 0xffff) {
            if (now[end] != before[end]) {
                end++;
                continue;
            }
            size_t gap = end;
            while (gap < len && gap - end < 8 && now[gap] == before[gap]) gap++;
            if (gap < len && gap - end < 8 && gap - i < 0xffff) end = gap;
            else break;
        }
        total += end - i;
        if (total > MAX_RUN_BYTES) {
            count = 0xffffffff;
            *cursor = count_at + 4;
            break;
        }
        uint32_t offset = i;
        uint16_t run = end - i;
        out(&offset, 4, cursor);
        out(&run, 2, cursor);
        out(now + i, run, cursor);
        count++;
        i = end;
    }
    memcpy(count_at, &count, 4);
    if (quick && count == 0xffffffff) {
        hash = fnv(now, len);
        memcpy(hash_at, &hash, 8);
    }
}

static uint8_t record[1 << 20];

static int read_exact(void *buffer, size_t len) {
    return fread(buffer, 1, len, stdin) == len;
}

int main(int argc, char **argv) {
    int probe = argc > 1 && !strcmp(argv[1], "--probe");
    quick = argc > 1 && !strcmp(argv[1], "--quick");
    __asm__ volatile("rdfsbase %0" : "=r"(host_fs_base));
    // The hash State::derive's test in the Rust module pins, so the two derivations agree.
    if (argc > 1 && !strcmp(argv[1], "--derive-hash")) {
        derive_state(1);
        printf("%#llx\n", (unsigned long long)fnv(initial_scratch, SEEDED_BYTES));
        return 0;
    }
    unsigned eax, ebx, ecx, edx;
    __cpuid_count(0xd, 0, eax, ebx, ecx, edx);
    xsave_size = ebx;
    __cpuid_count(0xd, 2, eax, ebx, ecx, edx);
    avx_offset = ebx;
    __cpuid_count(0xd, 5, eax, ebx, ecx, edx);
    opmask_offset = ebx;
    __cpuid_count(0xd, 6, eax, ebx, ecx, edx);
    zmm_hi256_offset = ebx;
    __cpuid_count(0xd, 7, eax, ebx, ecx, edx);
    hi16_zmm_offset = ebx;
    if (xsave_size > sizeof cap.xsave) abort();

    int code_file = memfd_create("code", MFD_CLOEXEC);
    if (code_file < 0 || ftruncate(code_file, CODE_MAP)) {
        perror("memfd");
        return 1;
    }
    uint8_t *code = mmap((void *)CODE_PAGE, CODE_MAP, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_SHARED | MAP_FIXED_NOREPLACE, code_file, 0);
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
    action.sa_sigaction = on_signal;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGTRAP, SIGBUS, SIGPROF};
    for (unsigned i = 0; i < sizeof signals / sizeof *signals; i++)
        sigaction(signals[i], &action, NULL);

    static uint8_t blob[CODE_MAP];
    static struct entry_state first;
    int derived = 0;
    uint32_t code_len, last_code_len = 0;
    while (read_exact(&code_len, 4)) {
        uint32_t entry_offset;
        uint64_t seed;
        uint8_t overrides;
        int same = code_len == SAME_CODE;
        if (same) code_len = last_code_len;
        last_code_len = code_len;
        if (code_len > CODE_MAP - (CODE_BASE - CODE_PAGE) || (!same && !read_exact(blob, code_len)) ||
            !read_exact(&entry_offset, 4) || !read_exact(&seed, 8) || !read_exact(&overrides, 1))
            return 2;
        // Every probe starts from the first one's state; deriving it is most of a case's time.
        if (!probe || !derived) derive_state(seed);
        else entry = first;
        if (!derived) first = entry;
        derived = 1;
        volatile uint64_t alias = 0; // read after the longjmp back
        for (int i = 0; i < overrides; i++) {
            uint8_t reg;
            uint64_t value;
            if (!read_exact(&reg, 1) || !read_exact(&value, 8)) return 2;
            if (reg < 16) entry.gpr[reg] = value;
            else if (reg == OVERRIDE_RFLAGS) entry.rflags = (value & ARITH_FLAGS) | RFLAGS_RESERVED;
            else if (reg == OVERRIDE_MXCSR) memcpy(entry.fx + 24, &value, 4);
            else if (reg == OVERRIDE_FCW) memcpy(entry.fx + 0, &value, 2);
            else if (reg == OVERRIDE_MODE) entry.compat32 = value == MODE_COMPAT32;
            else if (reg >= OVERRIDE_SELECTORS && reg < OVERRIDE_LDT + CASE_LDT_ENTRIES)
                segment_override(&entry, reg, value);
            else if (reg == OVERRIDE_CODE_ALIAS) alias = value;
            else if (reg < FIRST_LABEL_OVERRIDE || reg > LAST_LABEL_OVERRIDE) return 3;
        }
        if (entry.segmented) install_ldt();
        struct entry_state initial = entry;
        // A segmented probe that branches backwards would run through zeroes (add [bx+si], al) and
        // around again for ever; int3 ends it.
        memset(code, probe && entry.segmented ? INT3 : 0,
               probe ? PROBE_CODE_BYTES : quick ? QUICK_CODE_BYTES : CODE_MAP);
        memcpy(code + (CODE_BASE - CODE_PAGE), blob, code_len);
        memcpy(initial_code, blob, code_len);
        if (!probe) {
            memcpy(scratch, initial_scratch, SCRATCH_BYTES);
            memset(stack, 0, STACK_MAP_BYTES);
        }
        entry.target = CODE_BASE + entry_offset - code_base(&entry, entry.selectors[0]);
        __builtin___clear_cache((char *)code, (char *)code + CODE_MAP);

        if (alias && mmap((void *)alias, CODE_MAP, PROT_READ | PROT_WRITE | PROT_EXEC,
                          MAP_SHARED | MAP_FIXED_NOREPLACE, code_file, 0) != (void *)alias) {
            perror("alias");
            return 1;
        }

        memset(&cap, 0, sizeof cap);
        if (!sigsetjmp(back, 1)) {
            // CPU time, so that a busy host does not look like a runaway case.
            struct itimerval timer = {.it_value = {.tv_sec = 2}};
            setitimer(ITIMER_PROF, &timer, NULL);
            hw_enter(&entry);
        }
        struct itimerval off = {0};
        setitimer(ITIMER_PROF, &off, NULL);
        if (alias) munmap((void *)alias, CODE_MAP);

        uint8_t *cursor = record;
        uint64_t rip = cap.gregs[REG_RIP];
        uint64_t cs_base = code_base(&entry, cap.gregs[REG_CSGSFS]);
        uint64_t linear_rip = cs_base ? (uint32_t)(rip + cs_base) : rip;
        uint8_t stop, vector = cap.gregs[REG_TRAPNO];
        uint32_t error_code = cap.gregs[REG_ERR];
        if (cap.signal == SIGSEGV && vector == 13 && linear_rip >= CODE_BASE &&
            linear_rip < CODE_PAGE + CODE_MAP && code[linear_rip - CODE_PAGE] == 0xf4) {
            stop = 0;
            linear_rip += 1;
            rip += 1; // the emulator retires hlt; the host faulted on it
        } else if (cap.signal == SIGPROF) {
            stop = 2;
        } else {
            stop = 1;
        }
        if (probe) {
            fwrite(&stop, 1, 1, stdout);
            fwrite(&vector, 1, 1, stdout);
            fwrite(&linear_rip, 8, 1, stdout);
            continue;
        }
        out(&stop, 1, &cursor);
        out(&vector, 1, &cursor);
        out(&error_code, 4, &cursor);
        out(&rip, 8, &cursor);

        static const int GREG_OF[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP,
                                        REG_RSI, REG_RDI, REG_R8,  REG_R9,  REG_R10, REG_R11,
                                        REG_R12, REG_R13, REG_R14, REG_R15};
        uint16_t changed = 0;
        for (int i = 0; i < 16; i++)
            if (cap.gregs[GREG_OF[i]] != initial.gpr[i]) changed |= 1 << i;
        out(&changed, 2, &cursor);
        for (int i = 0; i < 16; i++)
            if (changed & 1 << i) out(&cap.gregs[GREG_OF[i]], 8, &cursor);
        uint64_t rflags = cap.gregs[REG_EFL];
        out(&rflags, 8, &cursor);

        uint8_t *xs = cap.xsave;
        uint64_t xstate_bv;
        memcpy(&xstate_bv, xs + 512, 8);
        uint8_t fx[512];
        memcpy(fx, xs, 512);
        if (!(xstate_bv & 1)) {
            memset(fx, 0, 160);
            fx[0] = 0x7f;
            fx[1] = 0x03;
        }
        if (!(xstate_bv & 2)) memset(fx + 160, 0, 256);
        out(fx + 24, 4, &cursor); // MXCSR
        // x87: control, status, abridged tag, then ST(0)-ST(7) in stack order.
        int x87_changed = memcmp(fx, initial.fx, 4) != 0 || fx[4] != 0;
        for (int i = 0; i < 8 && !x87_changed; i++)
            for (int b = 0; b < 10; b++) x87_changed |= fx[32 + 16 * i + b] != 0;
        uint8_t flag = x87_changed;
        out(&flag, 1, &cursor);
        if (x87_changed) {
            out(fx + 0, 2, &cursor);
            out(fx + 2, 2, &cursor);
            out(fx + 4, 1, &cursor);
            for (int i = 0; i < 8; i++) out(fx + 32 + 16 * i, 10, &cursor);
        }

        uint8_t zmm[32][64];
        memset(zmm, 0, sizeof zmm);
        for (int v = 0; v < 16; v++) memcpy(zmm[v], fx + 160 + 16 * v, 16);
        if (xstate_bv & 4)
            for (int v = 0; v < 16; v++) memcpy(zmm[v] + 16, xs + avx_offset + 16 * v, 16);
        if (xstate_bv & 0x40)
            for (int v = 0; v < 16; v++) memcpy(zmm[v] + 32, xs + zmm_hi256_offset + 32 * v, 32);
        if (xstate_bv & 0x80)
            for (int v = 0; v < 16; v++) memcpy(zmm[16 + v], xs + hi16_zmm_offset + 64 * v, 64);
        uint64_t k[8] = {0};
        if (xstate_bv & 0x20) memcpy(k, xs + opmask_offset, 64);
        uint32_t vectors_changed = 0;
        for (int v = 0; v < 32; v++)
            if (memcmp(zmm[v], initial.zmm[v], 64)) vectors_changed |= 1u << v;
        out(&vectors_changed, 4, &cursor);
        for (int v = 0; v < 32; v++)
            if (vectors_changed & 1u << v) out(zmm[v], 64, &cursor);
        uint8_t masks_changed = 0;
        for (int i = 0; i < 8; i++)
            if (k[i] != initial.k[i]) masks_changed |= 1 << i;
        out(&masks_changed, 1, &cursor);
        for (int i = 0; i < 8; i++)
            if (masks_changed & 1 << i) out(&k[i], 8, &cursor);

        static uint8_t zero_stack[STACK_WINDOW];
        uint8_t regions = 3;
        out(&regions, 1, &cursor);
        region(SCRATCH, scratch, initial_scratch, SCRATCH_BYTES, &cursor);
        region(STACK_TOP - STACK_WINDOW, stack + (STACK_TOP - STACK_WINDOW - STACK_MAP),
               zero_stack, STACK_WINDOW, &cursor);
        region(CODE_BASE, code + (CODE_BASE - CODE_PAGE), initial_code, code_len, &cursor);
        if (stop == 1 && vector == PAGE_FAULT_VECTOR) out(&cap.gregs[REG_CR2], 8, &cursor);
        if (entry.segmented) out_segments(cap.gregs[REG_CSGSFS], &cursor);

        uint32_t len = cursor - record;
        fwrite(&len, 4, 1, stdout);
        fwrite(record, 1, len, stdout);
    }
    return 0;
}
