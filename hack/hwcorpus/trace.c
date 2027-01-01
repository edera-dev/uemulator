// Single-steps corpus cases on the host CPU (RFLAGS.TF, a #DB after every instruction) and records
// what each step changed. traces.py drives it and `cpu/hwcorpus/trace.rs` replays the result; the
// record format is in docs/plans/52-formal-corpus.md.
//
// Everything about how a case starts is runner.c's: its code is included, not copied, so that a
// trace and the end-to-end record of one case begin in the same state.
//
// Input on stdin, repeated until EOF: a case as runner.c reads it, then
//   u32 cap (steps after which to give up), u8 what (WHAT_*),
//   u32 count, that many rules: u32 code offset, u32 undefined bits, u8 shift kind, u8 operand
//   bits, u8 count (COUNT_IN_CL: the count is in cl),
//   and for WHAT_CHOSEN u32 count, that many u32 step numbers from 1, ascending.
// Output per case: u32 length, u8 end (END_*), u32 steps taken, u32 records, then the records, or
// for WHAT_OUTLINE `struct outline`s.
#define main runner_main
#include "runner.c"
#undef main
#include <stddef.h>
#include <sys/syscall.h>

enum { WHAT_OUTLINE, WHAT_ALL, WHAT_CHOSEN };
enum { END_CAPPED, END_HALTED, END_FAULT };

// The parts of a record, by bit of its first byte.
#define RECORD_SKIP 0x01
#define RECORD_GPR 0x02
#define RECORD_RFLAGS 0x04
#define RECORD_MEMORY 0x08
#define RECORD_EXTENDED 0x10
#define RECORD_UNDEFINED 0x20
#define RECORD_FAULT 0x40
// The parts of its extended state.
#define EXTENDED_MXCSR 0x01
#define EXTENDED_OPMASK 0x02
#define EXTENDED_ZMM 0x04
#define EXTENDED_X87 0x08
#define EXTENDED_SELECTORS 0x10

#define RFLAGS_CF 0x001u
#define RFLAGS_AF 0x010u
#define RFLAGS_TF 0x100u
#define RFLAGS_OF 0x800u
#define RFLAGS_RF 0x10000u
#define EVEX_ESCAPE 0x62
// Bit of a rule's undefined bits, with the RFLAGS bits below and the FSW bits from 16 up: the
// result itself is up to the processor.
#define RESULT_UNDEFINED 0x80000000u

// Rules that are not just a set of undefined bits.
enum { ALWAYS, SHIFT_LEFT_RIGHT, SHIFT_ARITHMETIC, SHIFT_ROTATE, SHIFT_DOUBLE,
       STRING_COMPARE };
#define COUNT_IN_CL 0xff

#define PAGE 4096ull
#define DEBUG_VECTOR 1
#define GENERAL_PROTECTION_VECTOR 13
#define HLT_OPCODE 0xf4
// Page-fault error code of a write to a page that is there.
#define WRITE_PROTECTED 3
#define RUN_GAP 3

struct state {
    uint64_t gpr[16];
    uint64_t rip, rflags;
    uint32_t mxcsr;
    uint16_t fcw, fsw;
    uint8_t ftw;
    // By physical register, not from the top of the stack, so that a push is one change.
    uint8_t st[8][10];
    uint8_t zmm[32][64];
    uint64_t k[8];
    // es, cs, ss, ds, fs, gs: the order of their numbers in an instruction
    uint16_t selector[6];
};
enum { ES, CS, SS, DS, FS, GS };
#define USER32_CS 0x23
#define USER_DS 0x2b
#define USER_CS 0x33

struct rule {
    uint32_t offset, undefined;
    uint8_t kind, bits, count;
};

struct outline {
    uint32_t step, offset, before, after, mxcsr, fsw;
    int32_t advance;
} __attribute__((packed));

// Memory a case can write, watched a page at a time: all of it is read-only but for the few pages
// written last, so a step's writes are found by comparing those with `shadow`, not by decoding.
struct window {
    uint64_t base, bytes;
    uint8_t *shadow;
};
static struct window windows[3] = {
    {SCRATCH, SCRATCH_BYTES, NULL},
    {STACK_MAP, STACK_MAP_BYTES, NULL},
    {CODE_PAGE, CODE_MAP, NULL},
};
#define OPEN_PAGES 8
static uint64_t open_pages[OPEN_PAGES];
static unsigned open_count, open_next;
// Pages closed again since the last record, whose changes no record has yet.
static uint64_t closed_pages[2048];
static unsigned closed_count;
static int compare_everything;

static struct state last, current;
static struct rule *rules;
static uint32_t rule_count;
static uint32_t *chosen;
static uint32_t chosen_count, chosen_at;
static uint8_t what;
static uint32_t cap_steps, steps, records;
static int started;
// The guest's, while the handler runs with its own.
static uint32_t interrupted_ds, interrupted_es;
static uint8_t end_reason;
static uint8_t *output, *output_end;
static uint8_t *cursor;

static struct window *window_of(uint64_t address) {
    for (int i = 0; i < 3; i++)
        if (address - windows[i].base < windows[i].bytes) return &windows[i];
    return NULL;
}

static int is_open(uint64_t page) {
    for (unsigned i = 0; i < open_count; i++)
        if (open_pages[i] == page) return 1;
    return 0;
}

static void protect(uint64_t page, uint64_t bytes, int writable) {
    int code = page - CODE_PAGE < CODE_MAP ? PROT_EXEC : 0;
    if (mprotect((void *)page, bytes, PROT_READ | code | (writable ? PROT_WRITE : 0))) abort();
}

static void open_page(uint64_t page) {
    protect(page, PAGE, 1);
    if (open_count < OPEN_PAGES) {
        open_pages[open_count++] = page;
        return;
    }
    uint64_t oldest = open_pages[open_next];
    protect(oldest, PAGE, 0);
    int known = 0;
    for (unsigned i = 0; i < closed_count; i++) known |= closed_pages[i] == oldest;
    if (!known) closed_pages[closed_count++] = oldest;
    open_pages[open_next] = page;
    open_next = (open_next + 1) % OPEN_PAGES;
}

static void put(const void *bytes, size_t len) {
    memcpy(cursor, bytes, len);
    cursor += len;
}

static void put_varint(uint64_t value) {
    while (value >= 0x80) {
        *cursor++ = value | 0x80;
        value >>= 7;
    }
    *cursor++ = value;
}

static void put_signed(uint64_t from, uint64_t to) {
    int64_t delta = to - from;
    put_varint((uint64_t)delta << 1 ^ (uint64_t)(delta >> 63));
}

static void capture(const ucontext_t *uc, struct state *s) {
    static const int GREG_OF[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP,
                                    REG_RSI, REG_RDI, REG_R8,  REG_R9,  REG_R10, REG_R11,
                                    REG_R12, REG_R13, REG_R14, REG_R15};
    const greg_t *gregs = uc->uc_mcontext.gregs;
    for (int i = 0; i < 16; i++) s->gpr[i] = gregs[GREG_OF[i]];
    s->rip = gregs[REG_RIP];
    s->rflags = gregs[REG_EFL];
    const uint8_t *xs = (const uint8_t *)uc->uc_mcontext.fpregs;
    uint64_t present;
    memcpy(&present, xs + 512, 8);
    memcpy(&s->mxcsr, xs + 24, 4);
    memset(s->st, 0, sizeof s->st);
    s->fcw = 0x37f;
    s->fsw = 0;
    s->ftw = 0;
    if (present & 1) {
        memcpy(&s->fcw, xs, 2);
        memcpy(&s->fsw, xs + 2, 2);
        s->ftw = xs[4];
        for (int i = 0; i < 8; i++)
            memcpy(s->st[((s->fsw >> 11) + i) & 7], xs + 32 + 16 * i, 10);
    }
    memset(s->zmm, 0, sizeof s->zmm);
    for (int v = 0; v < 16; v++) {
        if (present & 2) memcpy(s->zmm[v], xs + 160 + 16 * v, 16);
        if (present & 4) memcpy(s->zmm[v] + 16, xs + avx_offset + 16 * v, 16);
        if (present & 0x40) memcpy(s->zmm[v] + 32, xs + zmm_hi256_offset + 32 * v, 32);
        if (present & 0x80) memcpy(s->zmm[16 + v], xs + hi16_zmm_offset + 64 * v, 64);
    }
    memset(s->k, 0, sizeof s->k);
    if (present & 0x20) memcpy(s->k, xs + opmask_offset, 64);
    uint64_t csgsfs = gregs[REG_CSGSFS];
    s->selector[CS] = csgsfs;
    s->selector[GS] = csgsfs >> 16;
    s->selector[FS] = csgsfs >> 32;
    s->selector[SS] = csgsfs >> 48;
    s->selector[DS] = interrupted_ds;
    s->selector[ES] = interrupted_es;
}

// The flags a shift leaves undefined depend on its count (SDM vol. 2, SAL/SAR/SHL/SHR, RCL/...,
// SHLD, SHRD).
static uint32_t undefined_by(const struct rule *rule, uint64_t rcx) {
    if (rule->kind == ALWAYS) return rule->undefined;
    // Between the iterations of repe cmps this host shows the flags from before the instruction,
    // which the SDM promises only for a fault there.
    if (rule->kind == STRING_COMPARE) return current.rip == last.rip ? ARITH_FLAGS : 0;
    unsigned count = rule->count == COUNT_IN_CL ? rcx & 0xff : rule->count;
    count &= rule->bits == 64 ? 63 : 31;
    if (count == 0) return 0;
    uint32_t mask = rule->kind == SHIFT_ROTATE ? 0 : RFLAGS_AF;
    if (count > 1) mask |= RFLAGS_OF;
    if (rule->kind == SHIFT_LEFT_RIGHT && count >= rule->bits) mask |= RFLAGS_CF;
    if (rule->kind == SHIFT_DOUBLE && count > rule->bits) mask = ARITH_FLAGS | RESULT_UNDEFINED;
    return mask;
}

static const struct rule *rule_at(uint64_t rip) {
    uint32_t offset = rip - CODE_BASE, low = 0, high = rule_count;
    while (low < high) {
        uint32_t middle = (low + high) / 2;
        if (rules[middle].offset < offset) low = middle + 1;
        else high = middle;
    }
    return low < rule_count && rules[low].offset == offset ? &rules[low] : NULL;
}

// A memory record's runs in one page; returns how many.
static unsigned put_page(uint64_t page) {
    struct window *window = window_of(page);
    const uint8_t *now = (const uint8_t *)page;
    uint8_t *before = window->shadow + (page - window->base);
    if (!memcmp(now, before, PAGE)) return 0;
    unsigned runs = 0;
    for (size_t i = 0; i < PAGE;) {
        if (now[i] == before[i]) {
            i++;
            continue;
        }
        size_t end = i + 1;
        for (size_t at = end; at < PAGE && at - end <= RUN_GAP; at++)
            if (now[at] != before[at]) end = at + 1;
        put_varint(page + i);
        put_varint(end - i);
        put(now + i, end - i);
        runs++;
        i = end;
    }
    memcpy(before, now, PAGE);
    return runs;
}

static int by_address(const void *a, const void *b) {
    uint64_t left = *(const uint64_t *)a, right = *(const uint64_t *)b;
    return (left > right) - (left < right);
}

static int put_memory(void) {
    uint64_t pages[2048 + OPEN_PAGES];
    unsigned count = 0;
    if (compare_everything) {
        for (int w = 0; w < 3; w++)
            for (uint64_t at = 0; at < windows[w].bytes; at += PAGE)
                if (memcmp((void *)(windows[w].base + at), windows[w].shadow + at, PAGE))
                    pages[count++] = windows[w].base + at;
    } else {
        for (unsigned i = 0; i < open_count; i++) pages[count++] = open_pages[i];
        for (unsigned i = 0; i < closed_count; i++)
            if (!is_open(closed_pages[i])) pages[count++] = closed_pages[i];
    }
    qsort(pages, count, sizeof *pages, by_address);
    // The number of runs goes first and is not known yet.
    static uint8_t held[sizeof(uint64_t) << 21];
    uint8_t *start = cursor;
    unsigned runs = 0;
    cursor = held;
    for (unsigned i = 0; i < count; i++) runs += put_page(pages[i]);
    size_t bytes = cursor - held;
    cursor = start;
    closed_count = 0;
    if (runs == 0) return 0;
    put_varint(runs);
    put(held, bytes);
    return 1;
}

// Appends the change from `last` to `current`.
static void put_record(int skip, int signal, const siginfo_t *info, const greg_t *gregs) {
    if (output_end - cursor < 1 << 22) {
        size_t used = cursor - output, size = output_end - output;
        // Not malloc: this runs in a signal handler, though never one that interrupted malloc.
        output = mremap(output, size, size * 2, MREMAP_MAYMOVE);
        if (output == MAP_FAILED) abort();
        output_end = output + size * 2;
        cursor = output + used;
    }
    uint8_t *head = cursor++;
    *head = skip ? RECORD_SKIP : 0;
    records++;
    put_signed(last.rip, current.rip);
    uint32_t changed = 0;
    for (int i = 0; i < 16; i++) changed |= (current.gpr[i] != last.gpr[i]) << i;
    if (changed) {
        *head |= RECORD_GPR;
        put_varint(changed);
        for (int i = 0; i < 16; i++)
            if (changed & 1 << i) put_signed(last.gpr[i], current.gpr[i]);
    }
    if (current.rflags != last.rflags) {
        *head |= RECORD_RFLAGS;
        put_varint(current.rflags ^ last.rflags);
    }
    if (put_memory()) *head |= RECORD_MEMORY;
    int x87 = current.fcw != last.fcw || current.fsw != last.fsw || current.ftw != last.ftw ||
              memcmp(current.st, last.st, sizeof last.st);
    int opmask = memcmp(current.k, last.k, sizeof last.k);
    int zmm = memcmp(current.zmm, last.zmm, sizeof last.zmm);
    int selectors = memcmp(current.selector, last.selector, sizeof last.selector);
    if (x87 || opmask || zmm || selectors || current.mxcsr != last.mxcsr) {
        *head |= RECORD_EXTENDED;
        uint8_t *parts = cursor++;
        *parts = 0;
        if (current.mxcsr != last.mxcsr) {
            *parts |= EXTENDED_MXCSR;
            put_varint(current.mxcsr ^ last.mxcsr);
        }
        if (opmask) {
            *parts |= EXTENDED_OPMASK;
            uint8_t which = 0;
            for (int i = 0; i < 8; i++) which |= (current.k[i] != last.k[i]) << i;
            put(&which, 1);
            for (int i = 0; i < 8; i++)
                if (which & 1 << i) put_varint(current.k[i]);
        }
        if (zmm) {
            *parts |= EXTENDED_ZMM;
            uint32_t which = 0;
            for (int v = 0; v < 32; v++)
                which |= (uint32_t)!!memcmp(current.zmm[v], last.zmm[v], 64) << v;
            put_varint(which);
            for (int v = 0; v < 32; v++) {
                if (!(which & 1u << v)) continue;
                uint8_t lanes = 0;
                for (int q = 0; q < 8; q++)
                    lanes |= !!memcmp(current.zmm[v] + 8 * q, last.zmm[v] + 8 * q, 8) << q;
                put(&lanes, 1);
                for (int q = 0; q < 8; q++)
                    if (lanes & 1 << q) put(current.zmm[v] + 8 * q, 8);
            }
        }
        if (x87) {
            *parts |= EXTENDED_X87;
            put(&current.fcw, 2);
            put(&current.fsw, 2);
            put(&current.ftw, 1);
            uint8_t which = 0;
            for (int i = 0; i < 8; i++) which |= !!memcmp(current.st[i], last.st[i], 10) << i;
            put(&which, 1);
            for (int i = 0; i < 8; i++)
                if (which & 1 << i) put(current.st[i], 10);
        }
        if (selectors) {
            *parts |= EXTENDED_SELECTORS;
            uint8_t which = 0;
            for (int i = 0; i < 6; i++) which |= (current.selector[i] != last.selector[i]) << i;
            put(&which, 1);
            for (int i = 0; i < 6; i++)
                if (which & 1 << i) put(&current.selector[i], 2);
        }
    }
    const struct rule *rule = skip ? NULL : rule_at(last.rip);
    uint32_t undefined = rule ? undefined_by(rule, last.gpr[1]) : 0;
    if (undefined) {
        *head |= RECORD_UNDEFINED;
        put_varint(undefined);
    }
    if (signal) {
        *head |= RECORD_FAULT;
        uint8_t vector = gregs[REG_TRAPNO];
        put(&vector, 1);
        put_varint(gregs[REG_ERR]);
        if (vector == PAGE_FAULT_VECTOR) put_varint((uint64_t)info->si_addr);
    }
    last = current;
}

// Which (rip, flags before, flags after, exceptions, successor) an outline has had.
#define SEEN_SLOTS (1u << 20)
static uint32_t seen_generation[SEEN_SLOTS];
static uint64_t seen_key[SEEN_SLOTS];
static uint32_t generation;

static int first_time(uint64_t key) {
    if (!generation) return 1;
    for (uint32_t slot = key ^ key >> 32;; slot++) {
        slot %= SEEN_SLOTS;
        if (seen_generation[slot] != generation) {
            seen_generation[slot] = generation;
            seen_key[slot] = key;
            return 1;
        }
        if (seen_key[slot] == key) return 0;
    }
}

static uint64_t previous_rip, previous_rflags;
static uint32_t previous_mxcsr;

// The step just made, if this trace has not had one like it.
static void note_outline(const ucontext_t *uc) {
    const greg_t *gregs = uc->uc_mcontext.gregs;
    const uint8_t *fx = (const uint8_t *)uc->uc_mcontext.fpregs;
    uint32_t mxcsr;
    uint16_t fsw;
    memcpy(&mxcsr, fx + 24, 4);
    memcpy(&fsw, fx + 2, 2);
    struct outline line = {
        .step = steps,
        .offset = previous_rip - CODE_BASE,
        .before = previous_rflags,
        .after = gregs[REG_EFL],
        .mxcsr = mxcsr ^ previous_mxcsr,
        .fsw = fsw & ~0x3800u,
        .advance = gregs[REG_RIP] - previous_rip,
    };
    uint64_t key = fnv((const uint8_t *)&line + 4, sizeof line - 4);
    if (records < SEEN_SLOTS / 2 && first_time(key)) {
        if (output_end - cursor < (ptrdiff_t)sizeof line) abort();
        put(&line, sizeof line);
        records++;
    }
    previous_mxcsr = mxcsr;
}

static int is_chosen(uint32_t step) {
    while (chosen_at < chosen_count && chosen[chosen_at] < step) chosen_at++;
    return chosen_at < chosen_count && chosen[chosen_at] == step;
}

// Whether a trap came in the middle of a scatter. One that faults after some of its elements
// delivers a pending trap in place of the fault (SDM vol. 2, VPSCATTERDD), and with the pages
// closed it faults a lot. It goes on from the mask it left, and only its end is a step.
static int inside_scatter(const greg_t *gregs) {
    if (gregs[REG_RIP] != (greg_t)previous_rip || !(gregs[REG_EFL] & RFLAGS_RF)) return 0;
    const uint8_t *code = (const uint8_t *)previous_rip;
    while (memchr("\x26\x2e\x36\x3e\x64\x65\x67", *code, 7)) code++;
    return *code == EVEX_ESCAPE;
}

static void on_step(int signal, const siginfo_t *info, ucontext_t *uc) {
    greg_t *gregs = uc->uc_mcontext.gregs;
    uint64_t rip = gregs[REG_RIP];
    int trap = signal == SIGTRAP && gregs[REG_TRAPNO] == DEBUG_VECTOR;
    if (!started) {
        // hw_enter steps too, from its popfq to the jump.
        if (!trap) abort();
        if (rip != entry.target) return;
        started = 1;
        capture(uc, &current);
        if (memcmp(&current, &last, sizeof last)) {
            fprintf(stderr, "a case did not start in its derived state\n");
            abort();
        }
        previous_rip = rip;
        previous_rflags = gregs[REG_EFL];
        previous_mxcsr = current.mxcsr;
        if (what == WHAT_CHOSEN && chosen_count == 0) siglongjmp(back, 1);
        return;
    }
    if (!trap) {
        struct window *window = window_of(rip);
        int hlt = gregs[REG_TRAPNO] == GENERAL_PROTECTION_VECTOR && window &&
                  *(const uint8_t *)rip == HLT_OPCODE;
        end_reason = hlt ? END_HALTED : END_FAULT;
        if (hlt) siglongjmp(back, 1);
    }
    if (trap && inside_scatter(gregs)) return;
    steps++;
    if (what == WHAT_OUTLINE) {
        note_outline(uc);
    } else {
        int now = what == WHAT_ALL || is_chosen(steps);
        if (now || is_chosen(steps + 1)) {
            capture(uc, &current);
            put_record(!now, trap ? 0 : signal, info, gregs);
        }
        if (what == WHAT_CHOSEN && steps >= chosen[chosen_count - 1]) siglongjmp(back, 1);
    }
    if (!trap || steps >= cap_steps) siglongjmp(back, 1);
    // popf may have cleared it. The next step starts with it set, as every one does.
    gregs[REG_EFL] |= RFLAGS_TF;
    last.rflags |= RFLAGS_TF;
    previous_rip = rip;
    previous_rflags = gregs[REG_EFL];
}

static void on_trace_signal(int signal, siginfo_t *info, void *context) {
    uint32_t ds, es, fs, gs;
    uint64_t fs_base, gs_base;
    __asm__ volatile("movl %%ds, %0\n movl %%es, %1\n movl %%fs, %2\n movl %%gs, %3\n"
                     "rdfsbase %4\n rdgsbase %5\n"
                     : "=r"(ds), "=r"(es), "=r"(fs), "=r"(gs), "=r"(fs_base), "=r"(gs_base));
    restore_host_state();
    interrupted_ds = ds;
    interrupted_es = es;
    ucontext_t *uc = context;
    const greg_t *gregs = uc->uc_mcontext.gregs;
    uint64_t page = (uint64_t)info->si_addr & ~(PAGE - 1);
    if (signal == SIGSEGV && gregs[REG_TRAPNO] == PAGE_FAULT_VECTOR &&
        (gregs[REG_ERR] & WRITE_PROTECTED) == WRITE_PROTECTED && window_of(page) &&
        !is_open(page)) {
        // Ours. The instruction has not completed and starts over.
        open_page(page);
    } else {
        on_step(signal, info, uc);
    }
    __asm__ volatile("movl %0, %%ds\n movl %1, %%es\n movl %2, %%fs\n movl %3, %%gs\n"
                     "wrfsbase %4\n wrgsbase %5\n"
                     :
                     : "r"(ds), "r"(es), "r"(fs), "r"(gs), "r"(fs_base), "r"(gs_base));
}

static void need(void *buffer, size_t len) {
    if (!read_exact(buffer, len)) {
        fprintf(stderr, "short input\n");
        exit(2);
    }
}

static size_t xsave_offset(unsigned component) {
    unsigned eax, ebx, ecx, edx;
    __cpuid_count(0xd, component, eax, ebx, ecx, edx);
    return ebx;
}

int main(int argc, char **argv) {
    compare_everything = argc > 1 && !strcmp(argv[1], "--compare-everything");
    __asm__ volatile("rdfsbase %0" : "=r"(host_fs_base));
    avx_offset = xsave_offset(2);
    opmask_offset = xsave_offset(5);
    zmm_hi256_offset = xsave_offset(6);
    hi16_zmm_offset = xsave_offset(7);
    for (int i = 0; i < 3; i++) {
        int executable = windows[i].base == CODE_PAGE ? PROT_EXEC : 0;
        void *at = mmap((void *)windows[i].base, windows[i].bytes,
                        PROT_READ | PROT_WRITE | executable,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (at != (void *)windows[i].base) {
            perror("mmap");
            return 1;
        }
        windows[i].shadow = malloc(windows[i].bytes);
    }
    size_t size = 1 << 26;
    output = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    output_end = output + size;

    static uint8_t altstack[1 << 18];
    stack_t alt = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&alt, NULL);
    struct sigaction action = {0};
    action.sa_sigaction = on_trace_signal;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGTRAP, SIGBUS};
    for (unsigned i = 0; i < sizeof signals / sizeof *signals; i++)
        sigaction(signals[i], &action, NULL);

    static uint8_t blob[CODE_MAP];
    uint32_t code_len;
    while (read_exact(&code_len, 4)) {
        uint32_t entry_offset;
        uint64_t seed;
        uint8_t overrides;
        if (code_len > CODE_MAP - (CODE_BASE - CODE_PAGE)) return 2;
        need(blob, code_len);
        need(&entry_offset, 4);
        need(&seed, 8);
        need(&overrides, 1);
        derive_state(seed);
        for (int i = 0; i < overrides; i++) {
            uint8_t reg;
            uint64_t value;
            need(&reg, 1);
            need(&value, 8);
            if (reg < 16) entry.gpr[reg] = value;
            else if (reg == OVERRIDE_RFLAGS) entry.rflags = (value & ARITH_FLAGS) | RFLAGS_RESERVED;
            else if (reg == OVERRIDE_MXCSR) memcpy(entry.fx + 24, &value, 4);
            else if (reg == OVERRIDE_FCW) memcpy(entry.fx + 0, &value, 2);
            else if (reg == OVERRIDE_MODE) entry.compat32 = value == MODE_COMPAT32;
            else return 3;
        }
        need(&cap_steps, 4);
        need(&what, 1);
        need(&rule_count, 4);
        rules = realloc(rules, (rule_count + 1) * sizeof *rules);
        for (uint32_t i = 0; i < rule_count; i++) {
            need(&rules[i].offset, 4);
            need(&rules[i].undefined, 4);
            need(&rules[i].kind, 1);
            need(&rules[i].bits, 1);
            need(&rules[i].count, 1);
        }
        chosen_count = chosen_at = 0;
        if (what == WHAT_CHOSEN) {
            need(&chosen_count, 4);
            chosen = realloc(chosen, (chosen_count + 1) * sizeof *chosen);
            need(chosen, chosen_count * sizeof *chosen);
        }

        for (int i = 0; i < 3; i++) protect(windows[i].base, windows[i].bytes, 1);
        memset((void *)CODE_PAGE, 0, CODE_MAP);
        memcpy((void *)CODE_BASE, blob, code_len);
        memcpy((void *)SCRATCH, initial_scratch, SCRATCH_BYTES);
        memset((void *)STACK_MAP, 0, STACK_MAP_BYTES);
        for (int i = 0; i < 3; i++) {
            memcpy(windows[i].shadow, (void *)windows[i].base, windows[i].bytes);
            protect(windows[i].base, windows[i].bytes, 0);
        }
        open_count = open_next = closed_count = 0;

        entry.target = CODE_BASE + entry_offset;
        memset(&last, 0, sizeof last);
        memset(&current, 0, sizeof current);
        memcpy(last.gpr, entry.gpr, sizeof last.gpr);
        last.rip = entry.target;
        // IF is always set in a user process.
        last.rflags = entry.rflags | RFLAGS_TF | 0x200;
        memcpy(&last.mxcsr, entry.fx + 24, 4);
        memcpy(&last.fcw, entry.fx, 2);
        memcpy(last.zmm, entry.zmm, sizeof last.zmm);
        memcpy(last.k, entry.k, sizeof last.k);
        last.selector[CS] = entry.compat32 ? USER32_CS : USER_CS;
        last.selector[SS] = USER_DS;
        last.selector[DS] = last.selector[ES] = entry.compat32 ? USER_DS : 0;
        entry.rflags |= RFLAGS_TF;
        started = 0;
        steps = records = 0;
        generation++;
        end_reason = END_CAPPED;
        cursor = output;
        if (!sigsetjmp(back, 1)) hw_enter(&entry);

        uint32_t bytes = cursor - output, len = bytes + 9;
        fwrite(&len, 4, 1, stdout);
        fwrite(&end_reason, 1, 1, stdout);
        fwrite(&steps, 4, 1, stdout);
        fwrite(&records, 4, 1, stdout);
        fwrite(output, 1, bytes, stdout);
    }
    return 0;
}
