// Runs one instruction many times with its operand at many addresses, among pages that are
// absent, read-only or writable, and reports what each run did: what footprint.py and priority.py
// find footprints, alignment checks and fault priorities with. The starting state, the signal
// handler and its state capture are runner.c's.
//
// Memory is a window of WINDOW_PAGES pages at WINDOW, whose protections the commands set. The
// window is also mapped a second time, always writable, so it can be read back and reset.
//
// Commands on stdin, each a letter:
//   C u32 offset, u32 length, bytes      code, at CODE_BASE + offset; everything else is hlt
//   S u8 count, (u8 id, u64 value)...    the starting state: that of BASE_SEED, then overrides
//   F u8 fill                            what the window holds before each run (FILL_*)
//   P u8[WINDOW_PAGES]                   protections (PROTECT_*)
//   R u32 entry offset, u8 length, u8 slide override, u64 start, u64 step, u32 count
//        runs the instruction of that length `count` times, the slide override (a register) being
//        start + i * step, or start << i when step is 0, and answers u32 bytes, then runs of equal
//        outcomes: u32 count, u32 length, outcome. NO_SLIDE leaves the state as it is
//   W u32 entry offset, u8 slide register, u64 value
//        runs once with everything as it is and answers a bitmap of the bytes of the window that
//        the run changed, over two runs from complementary contents
// An outcome is described at `describe` below.
#define main runner_main
#include "runner.c"
#undef main

#define WINDOW 0x440000ull
#define WINDOW_PAGES 8
#define PAGE_BYTES 4096ull
#define WINDOW_BYTES (WINDOW_PAGES * PAGE_BYTES)
// The page boundary operands slide across; the outcome names CR2 relative to it.
#define BOUNDARY (WINDOW + 2 * PAGE_BYTES)
#define HLT 0xf4
#define BASE_SEED 1
#define PATTERN_SEED 2
#define RUNAWAY_SECONDS 60
// More than footprint_enter is long.
#define LOADER_BYTES 1024

#define PROTECT_NONE 0
#define PROTECT_READ 1
#define PROTECT_WRITE 2

// Bytes no divide faults on, or zeros for what refuses arbitrary memory contents.
#define FILL_PATTERN 0
#define FILL_ZERO 1

// Overrides beyond runner.c's: the opmask registers, FSW and the abridged FTW. RFLAGS is taken
// whole here, TF and AC included.
#define OVERRIDE_K0 30
#define OVERRIDE_FSW 38
#define OVERRIDE_FTW 39

// From here on: quadword (id - OVERRIDE_VECTOR) % 8 of zmm (id - OVERRIDE_VECTOR) / 8.
#define OVERRIDE_VECTOR 64
#define NO_SLIDE 0xff

#define USER_CS 0x33
#define USER32_CS 0x23
#define USER_DS 0x2b

#define COMPLETED 0xff
#define RIP_AT_INSTRUCTION 0
#define RIP_AFTER_INSTRUCTION 1
#define RIP_ELSEWHERE 2
#define CR2_NONE 0
#define CR2_FROM_SLIDE 1
#define CR2_FROM_BOUNDARY 2
#define CR2_ABSOLUTE 3
#define CHANGED_RFLAGS 1
#define CHANGED_MXCSR 2
#define CHANGED_X87 4
#define CHANGED_VECTORS 8
#define CHANGED_MASKS 16
#define CHANGED_MEMORY 32
#define RESUME_FLAG 0x10000ull
#define INTERRUPT_FLAG 0x200ull

struct interrupt_return {
    uint64_t rip, cs, rflags, rsp, ss;
} __attribute__((aligned(16)));

void footprint_enter(struct entry_state *state, struct interrupt_return *frame)
    __attribute__((noreturn));

static uint8_t *window_alias;
static uint8_t window_before[WINDOW_BYTES];

static void fill_window(uint8_t fill) {
    memset(window_before, 0, WINDOW_BYTES);
    if (fill == FILL_ZERO) return;
    rng = PATTERN_SEED;
    for (uint64_t at = 0; at < WINDOW_BYTES; at += 8) {
        // No zero byte, so no divisor of any size is zero.
        uint64_t value = next() | 0x0101010101010101ull;
        memcpy(window_before + at, &value, 8);
    }
}

static uint8_t *code_at;

static void run_once(const struct entry_state *start, uint32_t entry_offset) {
    static struct interrupt_return frame;
    static struct entry_state now;
    now = *start;
    frame.rip = CODE_BASE + entry_offset;
    frame.cs = now.compat32 ? USER32_CS : USER_CS;
    frame.rflags = now.rflags;
    frame.rsp = now.gpr[4];
    frame.ss = USER_DS;
    cap.signal = 0;
    // A popf may have left NT set, with which iretq is #GP.
    __asm__ volatile("pushq $0x202\n popfq" : : : "memory", "cc");
    if (!sigsetjmp(back, 0)) footprint_enter(&now, &frame);
    uint64_t loader = cap.gregs[REG_RIP] - (uint64_t)footprint_enter;
    if (loader < LOADER_BYTES) {
        fprintf(stderr, "loading the state of the instruction at offset %#x faulted\n",
                entry_offset);
        exit(5);
    }
    if (cap.signal == SIGPROF) {
        fprintf(stderr, "runaway instruction at offset %#x\n", entry_offset);
        exit(4);
    }
}

// The user-visible state in the last signal frame, in the layout of `struct entry_state`.
static void captured_state(struct entry_state *final) {
    static const int GREG_OF[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP,
                                    REG_RSI, REG_RDI, REG_R8,  REG_R9,  REG_R10, REG_R11,
                                    REG_R12, REG_R13, REG_R14, REG_R15};
    memset(final, 0, sizeof *final);
    for (int i = 0; i < 16; i++) final->gpr[i] = cap.gregs[GREG_OF[i]];
    final->rflags = cap.gregs[REG_EFL] & ~RESUME_FLAG;
    uint8_t *xs = cap.xsave;
    uint64_t xstate_bv;
    memcpy(&xstate_bv, xs + 512, 8);
    memcpy(final->fx, xs, 160);
    if (!(xstate_bv & 1)) {
        memset(final->fx, 0, 160);
        final->fx[0] = 0x7f;
        final->fx[1] = 0x03;
    }
    memcpy(final->fx + 24, xs + 24, 4);
    if (xstate_bv & 2)
        for (int v = 0; v < 16; v++) memcpy(final->zmm[v], xs + 160 + 16 * v, 16);
    if (xstate_bv & 4)
        for (int v = 0; v < 16; v++) memcpy(final->zmm[v] + 16, xs + avx_offset + 16 * v, 16);
    if (xstate_bv & 0x40)
        for (int v = 0; v < 16; v++) memcpy(final->zmm[v] + 32, xs + zmm_hi256_offset + 32 * v, 32);
    if (xstate_bv & 0x80)
        for (int v = 0; v < 16; v++) memcpy(final->zmm[16 + v], xs + hi16_zmm_offset + 64 * v, 64);
    if (xstate_bv & 0x20) memcpy(final->k, xs + opmask_offset, 64);
}

static int completed(uint32_t entry_offset, uint8_t length) {
    return cap.signal == SIGSEGV && cap.gregs[REG_TRAPNO] == 13 &&
           cap.gregs[REG_RIP] == CODE_BASE + entry_offset + length;
}

// What the last run did:
//   u8 COMPLETED, and nothing else, when the instruction retired; otherwise
//   u8 vector, u32 error code, u8 RIP_*, (RIP_ELSEWHERE: u64 rip),
//   u8 CR2_*, (not CR2_NONE: i64 offset), and what differs from the state before it:
//   u16 mask of general registers, u64 each; u8 CHANGED_*, then for each bit that is set
//   u32 rflags; u32 mxcsr; u16 fcw, u16 fsw, u8 abridged tag, 8 * 10 bytes st(0)-st(7);
//   u32 mask of zmm registers, 64 bytes each; u8 mask of opmask registers, u64 each;
//   u16 number of runs of changed bytes, each u16 offset in the window, u16 length, bytes.
static size_t describe(const struct entry_state *start, uint32_t entry_offset, uint8_t length,
                       const uint64_t *slide, uint8_t *into) {
    if (completed(entry_offset, length)) {
        *into = COMPLETED;
        return 1;
    }
    uint8_t *cursor = into;
    uint8_t vector = cap.gregs[REG_TRAPNO];
    uint32_t error_code = cap.gregs[REG_ERR];
    out(&vector, 1, &cursor);
    out(&error_code, 4, &cursor);
    uint64_t rip = cap.gregs[REG_RIP] - (CODE_BASE + entry_offset);
    uint8_t where = rip == 0        ? RIP_AT_INSTRUCTION
                    : rip == length ? RIP_AFTER_INSTRUCTION
                                    : RIP_ELSEWHERE;
    out(&where, 1, &cursor);
    if (where == RIP_ELSEWHERE) out(&cap.gregs[REG_RIP], 8, &cursor);
    uint8_t relative = CR2_NONE;
    uint64_t cr2 = cap.gregs[REG_CR2];
    if (vector == PAGE_FAULT_VECTOR) {
        relative = !slide ? CR2_ABSOLUTE : cr2 == BOUNDARY ? CR2_FROM_BOUNDARY : CR2_FROM_SLIDE;
        if (relative == CR2_FROM_BOUNDARY) cr2 = 0;
        if (relative == CR2_FROM_SLIDE) cr2 -= *slide;
    }
    out(&relative, 1, &cursor);
    if (relative != CR2_NONE) out(&cr2, 8, &cursor);

    static struct entry_state final;
    captured_state(&final);
    uint16_t registers = 0;
    for (int i = 0; i < 16; i++)
        if (final.gpr[i] != start->gpr[i]) registers |= 1 << i;
    out(&registers, 2, &cursor);
    for (int i = 0; i < 16; i++)
        if (registers & 1 << i) out(&final.gpr[i], 8, &cursor);

    uint32_t vectors = 0;
    for (int v = 0; v < 32; v++)
        if (memcmp(final.zmm[v], start->zmm[v], 64)) vectors |= 1u << v;
    uint8_t masks = 0;
    for (int i = 0; i < 8; i++)
        if (final.k[i] != start->k[i]) masks |= 1 << i;
    int x87 = memcmp(final.fx, start->fx, 5) != 0;
    for (int i = 0; i < 8; i++) x87 |= memcmp(final.fx + 32 + 16 * i, start->fx + 32 + 16 * i, 10);
    uint8_t changed = 0;
    if (final.rflags != start->rflags) changed |= CHANGED_RFLAGS;
    if (memcmp(final.fx + 24, start->fx + 24, 4)) changed |= CHANGED_MXCSR;
    if (x87) changed |= CHANGED_X87;
    if (vectors) changed |= CHANGED_VECTORS;
    if (masks) changed |= CHANGED_MASKS;
    if (memcmp(window_alias, window_before, WINDOW_BYTES)) changed |= CHANGED_MEMORY;
    out(&changed, 1, &cursor);
    if (changed & CHANGED_RFLAGS) out(&final.rflags, 4, &cursor);
    if (changed & CHANGED_MXCSR) out(final.fx + 24, 4, &cursor);
    if (changed & CHANGED_X87) {
        out(final.fx, 5, &cursor);
        for (int i = 0; i < 8; i++) out(final.fx + 32 + 16 * i, 10, &cursor);
    }
    if (changed & CHANGED_VECTORS) {
        out(&vectors, 4, &cursor);
        for (int v = 0; v < 32; v++)
            if (vectors & 1u << v) out(final.zmm[v], 64, &cursor);
    }
    if (changed & CHANGED_MASKS) {
        out(&masks, 1, &cursor);
        for (int i = 0; i < 8; i++)
            if (masks & 1 << i) out(&final.k[i], 8, &cursor);
    }
    if (changed & CHANGED_MEMORY) {
        uint8_t *count_at = cursor;
        uint16_t count = 0;
        out(&count, 2, &cursor);
        for (uint32_t i = 0; i < WINDOW_BYTES; i++) {
            if (window_alias[i] == window_before[i]) continue;
            uint32_t end = i;
            while (end < WINDOW_BYTES && window_alias[end] != window_before[end]) end++;
            uint16_t offset = i, run = end - i;
            out(&offset, 2, &cursor);
            out(&run, 2, &cursor);
            out(window_alias + i, run, &cursor);
            count++;
            i = end;
        }
        memcpy(count_at, &count, 2);
    }
    return cursor - into;
}

static void need(void *into, size_t length) {
    if (!read_exact(into, length)) {
        fprintf(stderr, "truncated command\n");
        exit(2);
    }
}

static void override(struct entry_state *state, uint8_t id, uint64_t value) {
    if (id < 16) state->gpr[id] = value;
    else if (id == OVERRIDE_RFLAGS) state->rflags = value | RFLAGS_RESERVED | INTERRUPT_FLAG;
    else if (id == OVERRIDE_MXCSR) memcpy(state->fx + 24, &value, 4);
    else if (id == OVERRIDE_FCW) memcpy(state->fx, &value, 2);
    else if (id == OVERRIDE_MODE) state->compat32 = value == MODE_COMPAT32;
    else if (id >= OVERRIDE_K0 && id < OVERRIDE_K0 + 8) state->k[id - OVERRIDE_K0] = value;
    else if (id == OVERRIDE_FSW) memcpy(state->fx + 2, &value, 2);
    else if (id == OVERRIDE_FTW) memcpy(state->fx + 4, &value, 1);
    else if (id >= OVERRIDE_VECTOR)
        memcpy(&state->zmm[(id - OVERRIDE_VECTOR) / 8][(id - OVERRIDE_VECTOR) % 8 * 8], &value, 8);
    else exit(3);
}

int main(int argc, char **argv) {
    __asm__ volatile("rdfsbase %0" : "=r"(host_fs_base));
    unsigned eax, ebx, ecx, edx;
    __cpuid_count(0xd, 0, eax, ebx, ecx, edx);
    xsave_size = ebx;
    static const struct { unsigned leaf; uint32_t *offset; } COMPONENTS[] = {
        {2, &avx_offset}, {5, &opmask_offset}, {6, &zmm_hi256_offset}, {7, &hi16_zmm_offset}};
    for (unsigned i = 0; i < 4; i++) {
        __cpuid_count(0xd, COMPONENTS[i].leaf, eax, ebx, ecx, edx);
        *COMPONENTS[i].offset = ebx;
    }
    if (xsave_size > sizeof cap.xsave) abort();

    code_at = mmap((void *)CODE_PAGE, CODE_MAP, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    int memory = memfd_create("window", 0);
    if (memory < 0 || ftruncate(memory, WINDOW_BYTES)) abort();
    uint8_t *window = mmap((void *)WINDOW, WINDOW_BYTES, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_FIXED_NOREPLACE, memory, 0);
    window_alias = mmap(NULL, WINDOW_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, memory, 0);
    if (code_at != (void *)CODE_PAGE || window != (void *)WINDOW || window_alias == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    memset(code_at, HLT, CODE_MAP);

    static uint8_t altstack[1 << 16];
    stack_t alt = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&alt, NULL);
    struct sigaction action = {0};
    action.sa_sigaction = on_signal;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGTRAP, SIGBUS, SIGPROF};
    for (unsigned i = 0; i < sizeof signals / sizeof *signals; i++)
        sigaction(signals[i], &action, NULL);

    static struct entry_state base, start;
    derive_state(BASE_SEED);
    base = entry;
    base.rflags = RFLAGS_RESERVED | INTERRUPT_FLAG;
    static uint8_t outcomes[2][1 << 16];
    static uint8_t answer[1 << 24];
    if (argc > 1 && !strcmp(argv[1], "--pattern-hash")) {
        fill_window(FILL_PATTERN);
        printf("%#llx\n", (unsigned long long)fnv(window_before, WINDOW_BYTES));
        return 0;
    }
    int command;
    while ((command = getchar()) != EOF) {
        switch (command) {
        case 'C': {
            uint32_t offset, length;
            need(&offset, 4);
            need(&length, 4);
            if (offset + length > CODE_MAP - (CODE_BASE - CODE_PAGE)) return 2;
            need(code_at + (CODE_BASE - CODE_PAGE) + offset, length);
            break;
        }
        case 'S': {
            start = base;
            uint8_t overrides;
            need(&overrides, 1);
            while (overrides--) {
                uint8_t id;
                uint64_t value;
                need(&id, 1);
                need(&value, 8);
                override(&start, id, value);
            }
            break;
        }
        case 'F': {
            uint8_t fill;
            need(&fill, 1);
            fill_window(fill);
            break;
        }
        case 'P': {
            uint8_t protections[WINDOW_PAGES];
            need(protections, sizeof protections);
            for (int page = 0; page < WINDOW_PAGES; page++) {
                static const int PROTECTION[] = {PROT_NONE, PROT_READ, PROT_READ | PROT_WRITE};
                volatile uint8_t *start_of = window + page * PAGE_BYTES;
                if (mprotect(window + page * PAGE_BYTES, PAGE_BYTES, PROTECTION[protections[page]]))
                    return 1;
                // In the page table before a case can fault on it: the error code of a store to a
                // read-only page the kernel has not mapped yet says that it is absent.
                if (protections[page] != PROTECT_NONE) (void)*start_of;
                if (protections[page] == PROTECT_WRITE) *start_of = *start_of;
            }
            break;
        }
        case 'R': {
            uint32_t entry_offset, count;
            uint8_t length, slide;
            uint64_t value, step;
            need(&entry_offset, 4);
            need(&length, 1);
            need(&slide, 1);
            need(&value, 8);
            need(&step, 8);
            need(&count, 4);
            struct itimerval timer = {.it_value = {.tv_sec = RUNAWAY_SECONDS}};
            setitimer(ITIMER_PROF, &timer, NULL);
            uint8_t *cursor = answer;
            uint32_t equal = 0;
            size_t previous = 0;
            int current = 0;
            for (uint32_t i = 0; i < count; i++) {
                memcpy(window_alias, window_before, WINDOW_BYTES);
                if (slide != NO_SLIDE) override(&start, slide, value);
                run_once(&start, entry_offset);
                size_t size = describe(&start, entry_offset, length,
                                       slide == NO_SLIDE ? NULL : &value, outcomes[current]);
                value = step ? value + step : value << 1;
                if (equal && size == previous && !memcmp(outcomes[0], outcomes[1], size)) {
                    equal++;
                    continue;
                }
                if (equal) {
                    uint32_t size32 = previous;
                    out(&equal, 4, &cursor);
                    out(&size32, 4, &cursor);
                    out(outcomes[!current], previous, &cursor);
                }
                equal = 1;
                previous = size;
                current = !current;
            }
            uint32_t size32 = previous;
            out(&equal, 4, &cursor);
            out(&size32, 4, &cursor);
            out(outcomes[!current], previous, &cursor);
            uint32_t total = cursor - answer;
            fwrite(&total, 4, 1, stdout);
            fwrite(answer, 1, total, stdout);
            break;
        }
        case 'W': {
            uint32_t entry_offset;
            uint8_t slide;
            uint64_t value;
            need(&entry_offset, 4);
            need(&slide, 1);
            need(&value, 8);
            override(&start, slide, value);
            static uint8_t changed[WINDOW_BYTES / 8], contents[WINDOW_BYTES];
            memset(changed, 0, sizeof changed);
            for (int complement = 0; complement < 2; complement++) {
                for (uint32_t i = 0; i < WINDOW_BYTES; i++)
                    contents[i] = window_before[i] ^ (complement ? 0xff : 0);
                memcpy(window_alias, contents, WINDOW_BYTES);
                run_once(&start, entry_offset);
                for (uint32_t i = 0; i < WINDOW_BYTES; i++)
                    if (window_alias[i] != contents[i]) changed[i / 8] |= 1 << i % 8;
            }
            fwrite(changed, 1, sizeof changed, stdout);
            break;
        }
        default:
            fprintf(stderr, "unknown command %d\n", command);
            return 2;
        }
    }
    return 0;
}
