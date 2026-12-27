// Records the vector forms (vector.py): one instruction, many starting states. The format of a row
// and the starting state are in docs/spec/hardware-corpus-format.md, "Vector forms"; derive_state
// here and `State::derive` in crates/uemulator/src/cpu/hwcorpus/vector.rs must agree draw by draw.
//
// Input on stdin until EOF: rows without their results. Output for each: u8 status, u32 length,
// the results. Status 0 is a row that can go in the corpus; otherwise it is why not (REJECT_* or
// the vector of an exception that is not #GP(0)), and there are no results.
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
#define PAGE 0x1000ull
// The two pages that hold the operands, and the seeded bytes across their boundary.
#define PAGES 0x404000ull
#define PAGES_BYTES 0x2000ull
#define WINDOW 0x404e00ull
#define WINDOW_BYTES 0x400ull
#define WINDOW_OFFSET (WINDOW - PAGES)
#define LINE_BYTES 64

#define ROW_COMPAT32 1
#define ROW_X87 2
#define ROW_GPRS_SHIFT 2
#define ROW_GPRS_MASK 3
#define ROW_SHAPED 0x10

#define HALTED 0xff
#define HLT 0xf4
#define GENERAL_PROTECTION 13
#define REJECT_LENGTH 0xf0
#define REJECT_MEMORY 0xf1
#define REJECT_MXCSR 0xf2
#define REJECT_SIZE 0xf3

#define HAS_VECTORS 1
#define HAS_MASKS 2
#define HAS_GPRS 4
#define HAS_RFLAGS 8
#define HAS_MEMORY 0x10
#define HAS_X87 0x20

#define ARITH_FLAGS 0x8d5ull
#define RFLAGS_RESERVED 0x2ull
#define MXCSR_RESET 0x1f80
#define FCW_RESET 0x37f
#define TOP_SHIFT 11

struct entry_state { // enter.S has the offsets
    uint64_t gpr[16];
    uint64_t rflags;
    uint64_t pad[7];
    uint8_t fx[512] __attribute__((aligned(16)));
    uint8_t zmm[32][64];
    uint64_t k[8];
    uint64_t target;
    uint64_t compat32;
} __attribute__((aligned(64)));

_Static_assert(__builtin_offsetof(struct entry_state, k) == 2752, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, compat32) == 2824, "layout");

void hw_enter(struct entry_state *state) __attribute__((noreturn));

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
static const uint8_t BYTES[16] = {
    0x00, 0x01, 0x02, 0x07, 0x08, 0x0f, 0x10, 0x3f, 0x40, 0x7e, 0x7f, 0x80, 0x81, 0xaa, 0xfe, 0xff,
};
static const uint16_t WORDS[16] = {
    0x0000, 0x0001, 0x000f, 0x0010, 0x007f, 0x0080, 0x00ff, 0x0100,
    0x7ffe, 0x7fff, 0x8000, 0x8001, 0xff7f, 0xff80, 0xfffe, 0xffff,
};
static const uint32_t DWORDS[16] = {
    0x00000000, 0x00000001, 0x0000001f, 0x00000020, 0x00007fff, 0x00008000, 0x0000ffff, 0x00010000,
    0x7ffffffe, 0x7fffffff, 0x80000000, 0x80000001, 0xffff7fff, 0xffff8000, 0xfffffffe, 0xffffffff,
};

static uint64_t integer(void) {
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

static uint64_t pool[4];

enum shape {
    SHAPE_RANDOM, SHAPE_BYTES, SHAPE_WORDS, SHAPE_DWORDS, SHAPE_INTEGERS, SHAPE_SMALL,
    SHAPE_COUNT, SHAPE_POOL, SHAPE_SPARSE, SHAPE_TEXT, SHAPE_UNIFORM, SHAPE_REPEATED,
    SHAPES,
    // Only by request, for the index vector of a gather or scatter.
    SHAPE_DWORD_INDICES = SHAPES, SHAPE_QWORD_INDICES, SHAPE_QWORD_INDICES_WILD,
};

#define INDEX_RANGE 112
#define INDEX_BIAS 56

static void fill(uint8_t *out, unsigned shape) {
    uint64_t lanes[8], draw, keep;
    unsigned width;
    switch (shape) {
    case SHAPE_RANDOM:
        for (int i = 0; i < 8; i++) lanes[i] = next();
        break;
    case SHAPE_BYTES:
        for (int i = 0; i < 64; i++) {
            if (i % 16 == 0) draw = next();
            out[i] = BYTES[draw >> 4 * (i % 16) & 15];
        }
        return;
    case SHAPE_WORDS:
        for (int i = 0; i < 32; i++) {
            if (i % 16 == 0) draw = next();
            memcpy(out + 2 * i, &WORDS[draw >> 4 * (i % 16) & 15], 2);
        }
        return;
    case SHAPE_DWORDS:
        draw = next();
        for (int i = 0; i < 16; i++) memcpy(out + 4 * i, &DWORDS[draw >> 4 * i & 15], 4);
        return;
    case SHAPE_INTEGERS:
        for (int i = 0; i < 8; i++) lanes[i] = integer();
        break;
    case SHAPE_SMALL:
        width = 1 << next() % 4;
        for (unsigned at = 0; at < 64; at += width) {
            draw = next() % (16 * width + 3);
            memcpy(out + at, &draw, width);
        }
        return;
    case SHAPE_COUNT:
        draw = next() % 8;
        width = 8 << next() % 4;
        lanes[0] = draw < 3 ? next() % width : draw < 7 ? width + next() % 3 - 1 : integer();
        for (int i = 1; i < 8; i++) lanes[i] = next();
        break;
    case SHAPE_POOL:
        width = 1 << next() % 4;
        for (unsigned i = 0; i < 64 / width; i++) {
            if (i % 32 == 0) draw = next();
            memcpy(out + i * width, &pool[draw >> 2 * (i % 32) & 3], width);
        }
        return;
    case SHAPE_SPARSE:
        for (int i = 0; i < 8; i++) lanes[i] = next();
        keep = next();
        keep &= next();
        memcpy(out, lanes, 64);
        for (int i = 0; i < 64; i++)
            if (!(keep >> i & 1)) out[i] = 0;
        return;
    case SHAPE_TEXT:
        for (int i = 0; i < 64; i++) {
            if (i % 16 == 0) draw = next();
            uint8_t nibble = draw >> 4 * (i % 16) & 15;
            out[i] = nibble == 15 ? 0 : 'a' + (nibble & 3);
        }
        return;
    case SHAPE_UNIFORM:
        memset(out, next() & 1 ? 0xff : 0, 64);
        return;
    case SHAPE_REPEATED:
        lanes[0] = integer();
        for (int i = 1; i < 8; i++) lanes[i] = lanes[0];
        break;
    default: {
        int32_t values[16];
        int count = shape == SHAPE_DWORD_INDICES ? 16 : 8;
        for (int i = 0; i < count; i++) {
            draw = next();
            values[i] = i > 0 && draw % 4 == 0 ? values[(draw >> 2) % i]
                                               : (int32_t)((draw >> 2) % INDEX_RANGE) - INDEX_BIAS;
        }
        if (shape == SHAPE_DWORD_INDICES) {
            memcpy(out, values, 64);
            return;
        }
        for (int i = 0; i < 8; i++) {
            lanes[i] = (uint64_t)(int64_t)values[i];
            if (shape == SHAPE_QWORD_INDICES_WILD) lanes[i] = (uint32_t)lanes[i] | next() << 32;
        }
    }
    }
    memcpy(out, lanes, 64);
}

static uint64_t opmask(void) {
    uint64_t pick = next() % 8, first;
    switch (pick) {
    case 0: return 0;
    case 1: return ~0ull;
    case 2: return 1ull << next() % 64;
    case 3:
        first = next();
        return first & next();
    case 4:
        first = next();
        return first | next();
    case 5: return next() & 0xff;
    default: return next();
    }
}

struct row {
    uint8_t length, flags, states;
    uint8_t code[15];
    struct { uint8_t reg; int32_t value; } gprs[ROW_GPRS_MASK];
    uint8_t shaped_register, shape;
    uint32_t seed;
};

static struct entry_state entry;
static uint8_t window[WINDOW_BYTES];

static void derive_state(const struct row *row, uint64_t seed) {
    memset(&entry, 0, sizeof entry);
    rng = seed;
    for (int i = 0; i < 4; i++) pool[i] = integer();
    for (int i = 0; i < 16; i++) entry.gpr[i] = integer();
    entry.rflags = (next() & ARITH_FLAGS) | RFLAGS_RESERVED;
    uint64_t draw = next();
    uint32_t mxcsr = draw & 1 ? MXCSR_RESET : draw >> 16 & 0xffff;
    for (int i = 0; i < 8; i++) entry.k[i] = opmask();
    for (int v = 0; v < 32; v++) {
        unsigned shape = next() % SHAPES;
        if (row->flags & ROW_SHAPED && row->shaped_register == v) shape = row->shape;
        fill(entry.zmm[v], shape);
    }
    for (unsigned at = 0; at < WINDOW_BYTES; at += LINE_BYTES) {
        unsigned shape = next() % SHAPES;
        fill(window + at, shape);
    }
    uint16_t fcw = FCW_RESET, fsw = 0;
    if (row->flags & ROW_X87) {
        unsigned top = next() % 8;
        fsw = top << TOP_SHIFT;
        entry.fx[4] = next();
        for (unsigned i = 0; i < 8; i++) {
            uint8_t line[64];
            unsigned shape = next() % SHAPES;
            fill(line, shape);
            uint16_t exponent = next();
            uint8_t *slot = entry.fx + 32 + 16 * ((i - top) & 7); // i is the physical register
            memcpy(slot, line, 8);
            memcpy(slot + 8, &exponent, 2);
        }
    }
    memcpy(entry.fx + 0, &fcw, 2);
    memcpy(entry.fx + 2, &fsw, 2);
    memcpy(entry.fx + 24, &mxcsr, 4);
    for (int i = 0; i < (row->flags >> ROW_GPRS_SHIFT & ROW_GPRS_MASK); i++)
        entry.gpr[row->gprs[i].reg] = (uint64_t)(int64_t)row->gprs[i].value;
    entry.compat32 = row->flags & ROW_COMPAT32;
    if (entry.compat32)
        for (int i = 0; i < 16; i++) entry.gpr[i] = (uint32_t)entry.gpr[i];
}

static size_t xsave_size;
static uint32_t avx_offset, opmask_offset, zmm_hi256_offset, hi16_zmm_offset;
static int captured_signal;
static uint64_t gregs[NGREG];
static uint8_t xsave[16384];
static sigjmp_buf back;

static void on_signal(int signal, siginfo_t *info, void *context) {
    (void)info;
    ucontext_t *uc = context;
    captured_signal = signal;
    memcpy(gregs, uc->uc_mcontext.gregs, sizeof gregs);
    memcpy(xsave, uc->uc_mcontext.fpregs, xsave_size);
    siglongjmp(back, 1);
}

static uint8_t record[1 << 20];
static uint8_t *cursor;
static void out(const void *bytes, size_t len) {
    memcpy(cursor, bytes, len);
    cursor += len;
}
static void out8(uint8_t value) { *cursor++ = value; }

#define UPPER_ZERO 8
#define VALUE_DWORDS 0x10
static const uint8_t SIZES[8] = {0, 1, 2, 4, 8, 16, 32, 64};

// A changed vector register in the fewest bytes: its low part with the rest zero or as it was, or
// the doublewords that changed.
static void out_vector(int v, const uint8_t *now, const uint8_t *before) {
    static const uint8_t zeros[64];
    int kept = 0, cleared = 0;
    while (memcmp(now + SIZES[kept], before + SIZES[kept], 64 - SIZES[kept])) kept++;
    while (memcmp(now + SIZES[cleared], zeros, 64 - SIZES[cleared])) cleared++;
    uint16_t changed = 0;
    for (int i = 0; i < 16; i++)
        if (memcmp(now + 4 * i, before + 4 * i, 4)) changed |= 1 << i;
    int size = kept <= cleared ? kept : cleared;
    out8(v);
    if (2 + 4 * __builtin_popcount(changed) < SIZES[size]) {
        out8(VALUE_DWORDS);
        out(&changed, 2);
        for (int i = 0; i < 16; i++)
            if (changed & 1 << i) out(now + 4 * i, 4);
        return;
    }
    out8(size | (kept <= cleared ? 0 : UPPER_ZERO));
    out(now, SIZES[size]);
}

// The results of one state; 0, or why the row is no good.
static int run_state(const struct row *row, uint64_t seed, uint8_t *memory) {
    derive_state(row, seed);
    struct entry_state initial = entry;
    entry.target = CODE_BASE;
    memcpy(memory + WINDOW_OFFSET, window, WINDOW_BYTES);
    if (!sigsetjmp(back, 0)) hw_enter(&entry);
    __asm__ volatile("vzeroupper");

    uint64_t rip = gregs[REG_RIP];
    uint8_t vector = gregs[REG_TRAPNO], outcome;
    if (captured_signal != SIGSEGV || vector != GENERAL_PROTECTION || gregs[REG_ERR])
        return vector;
    if (rip == CODE_BASE + row->length) outcome = HALTED;
    else if (rip == CODE_BASE) outcome = GENERAL_PROTECTION;
    else return REJECT_LENGTH;
    static const uint8_t zeros[PAGES_BYTES];
    if (memcmp(memory, zeros, WINDOW_OFFSET) ||
        memcmp(memory + WINDOW_OFFSET + WINDOW_BYTES, zeros,
               PAGES_BYTES - WINDOW_OFFSET - WINDOW_BYTES)) {
        memset(memory, 0, PAGES_BYTES);
        return REJECT_MEMORY;
    }

    uint64_t xstate_bv;
    memcpy(&xstate_bv, xsave + 512, 8);
    uint8_t *fx = xsave;
    if (!(xstate_bv & 1)) {
        memset(fx, 0, 24);
        memset(fx + 32, 0, 128);
        fx[0] = 0x7f;
        fx[1] = 0x03;
    }
    if (!(xstate_bv & 2)) memset(fx + 160, 0, 256);
    if (memcmp(fx + 24, initial.fx + 24, 4)) return REJECT_MXCSR;
    uint8_t zmm[32][64];
    memset(zmm, 0, sizeof zmm);
    for (int v = 0; v < 16; v++) memcpy(zmm[v], fx + 160 + 16 * v, 16);
    if (xstate_bv & 4)
        for (int v = 0; v < 16; v++) memcpy(zmm[v] + 16, xsave + avx_offset + 16 * v, 16);
    if (xstate_bv & 0x40)
        for (int v = 0; v < 16; v++) memcpy(zmm[v] + 32, xsave + zmm_hi256_offset + 32 * v, 32);
    if (xstate_bv & 0x80)
        for (int v = 0; v < 16; v++) memcpy(zmm[16 + v], xsave + hi16_zmm_offset + 64 * v, 64);
    uint64_t k[8] = {0};
    if (xstate_bv & 0x20) memcpy(k, xsave + opmask_offset, 64);

    out8(outcome);
    uint8_t *present = cursor;
    out8(0);
    uint8_t *count = cursor;
    out8(0);
    for (int v = 0; v < 32; v++)
        if (memcmp(zmm[v], initial.zmm[v], 64)) {
            out_vector(v, zmm[v], initial.zmm[v]);
            ++*count;
        }
    if (*count) *present |= HAS_VECTORS;
    else cursor = count;
    count = cursor;
    out8(0);
    for (int i = 0; i < 8; i++)
        if (k[i] != initial.k[i]) {
            int size = 0;
            while (size < 4 && SIZES[size] < 8 && k[i] >> 8 * SIZES[size]) size++;
            out8(i);
            out8(size);
            out(&k[i], SIZES[size]);
            ++*count;
        }
    if (*count) *present |= HAS_MASKS;
    else cursor = count;
    static const int GREG_OF[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP,
                                    REG_RSI, REG_RDI, REG_R8,  REG_R9,  REG_R10, REG_R11,
                                    REG_R12, REG_R13, REG_R14, REG_R15};
    count = cursor;
    out8(0);
    for (int i = 0; i < 16; i++) {
        uint64_t value = gregs[GREG_OF[i]];
        if (value != initial.gpr[i]) {
            int size = 0;
            while (size < 4 && value >> 8 * SIZES[size]) size++;
            out8(i);
            out8(size);
            out(&value, SIZES[size]);
            ++*count;
        }
    }
    if (*count) *present |= HAS_GPRS;
    else cursor = count;
    uint16_t rflags = gregs[REG_EFL] & ARITH_FLAGS;
    if (rflags != (initial.rflags & ARITH_FLAGS)) {
        *present |= HAS_RFLAGS;
        out(&rflags, 2);
    }
    const uint8_t *now = memory + WINDOW_OFFSET;
    count = cursor;
    out8(0);
    for (unsigned at = 0; at < WINDOW_BYTES;) {
        if (now[at] == window[at]) {
            at++;
            continue;
        }
        unsigned end = at + 1, last = at + 1;
        // Three equal bytes cost what a new run does.
        while (end < WINDOW_BYTES && end - last < 3 && end - at < 255)
            if (now[end] != window[end]) last = ++end;
            else end++;
        uint16_t offset = at;
        out(&offset, 2);
        out8(last - at);
        out(now + at, last - at);
        ++*count;
        at = last;
    }
    if (*count) *present |= HAS_MEMORY;
    else cursor = count;
    int x87_changed = memcmp(fx, initial.fx, 4) || fx[4] != initial.fx[4];
    for (int i = 0; i < 8; i++)
        x87_changed |= memcmp(fx + 32 + 16 * i, initial.fx + 32 + 16 * i, 10) != 0;
    if (x87_changed) {
        *present |= HAS_X87;
        unsigned top_before = (initial.fx[3] >> 3) & 7, top = (fx[3] >> 3) & 7;
        out(fx, 5); // control, status, abridged tag
        count = cursor;
        out8(0);
        for (unsigned i = 0; i < 8; i++) { // by physical register, a bit each that changed
            const uint8_t *value = fx + 32 + 16 * ((i - top) & 7);
            if (memcmp(value, initial.fx + 32 + 16 * ((i - top_before) & 7), 10)) {
                *count |= 1 << i;
                out(value, 10);
            }
        }
    }
    return 0;
}

static int read_exact(void *buffer, size_t len) { return fread(buffer, 1, len, stdin) == len; }

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--derive-hash")) {
        // What the test in vector.rs pins, so that the two derivations agree.
        uint64_t hash = 0xcbf29ce484222325ull;
        struct row row = {.flags = ROW_X87 | ROW_SHAPED};
        for (int seed = 0; seed < 64; seed++) {
            row.shaped_register = seed % 32;
            row.shape = SHAPES + seed % 3;
            derive_state(&row, seed);
            const uint8_t *parts[] = {(uint8_t *)entry.gpr, (uint8_t *)entry.zmm, window,
                                      (uint8_t *)entry.k,   entry.fx};
            size_t sizes[] = {sizeof entry.gpr, sizeof entry.zmm, sizeof window, sizeof entry.k,
                              160};
            for (int part = 0; part < 5; part++)
                for (size_t i = 0; i < sizes[part]; i++)
                    hash = (hash ^ parts[part][i]) * 0x100000001b3ull;
        }
        printf("%#llx\n", (unsigned long long)hash);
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
    // AMX's part is last and never in use here.
    uint32_t used = hi16_zmm_offset + 16 * 64;
    if (xsave_size > used) xsave_size = used;
    if (xsave_size > sizeof xsave) abort();

    uint8_t *code = mmap((void *)CODE_PAGE, PAGE, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    uint8_t *memory = mmap((void *)PAGES, PAGES_BYTES, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (code != (void *)CODE_PAGE || memory != (void *)PAGES) {
        perror("mmap");
        return 1;
    }
    static uint8_t altstack[1 << 16];
    stack_t alt = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&alt, NULL);
    struct sigaction action = {0};
    action.sa_sigaction = on_signal;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGTRAP, SIGBUS};
    for (unsigned i = 0; i < sizeof signals / sizeof *signals; i++)
        sigaction(signals[i], &action, NULL);

    struct row row;
    while (read_exact(&row.length, 1)) {
        if (row.length > sizeof row.code || !read_exact(row.code, row.length) ||
            !read_exact(&row.flags, 1))
            return 2;
        for (int i = 0; i < (row.flags >> ROW_GPRS_SHIFT & ROW_GPRS_MASK); i++)
            if (!read_exact(&row.gprs[i].reg, 1) || !read_exact(&row.gprs[i].value, 4)) return 2;
        if (row.flags & ROW_SHAPED &&
            (!read_exact(&row.shaped_register, 1) || !read_exact(&row.shape, 1)))
            return 2;
        if (!read_exact(&row.seed, 4) || !read_exact(&row.states, 1)) return 2;
        memset(code + (CODE_BASE - CODE_PAGE), HLT, 32);
        memcpy(code + (CODE_BASE - CODE_PAGE), row.code, row.length);
        __builtin___clear_cache((char *)code, (char *)code + PAGE);
        cursor = record;
        uint8_t status = 0;
        for (unsigned i = 0; i < row.states && !status; i++) {
            if (cursor - record > (long)sizeof record - 8192) status = REJECT_SIZE;
            else status = run_state(&row, (uint64_t)row.seed + i, memory);
        }
        uint32_t len = status ? 0 : cursor - record;
        fwrite(&status, 1, 1, stdout);
        fwrite(&len, 4, 1, stdout);
        fwrite(record, 1, len, stdout);
    }
    return 0;
}
