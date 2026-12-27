// Runs the forms of an integer corpus on the host CPU (integer.py drives it; the format is
// docs/spec/hardware-corpus-format.md, "Integer forms"). A form is one instruction with many
// inputs, and an input costs one signal, so this does a few hundred thousand of them a second
// where runner.c, which resets all of its mappings for every case, does a few thousand.
//
// Input on stdin: the corpus file up to and without the rows, with a u16 flags mask for each row in
// their place. Output on stdout: the host (put_host), then for each form u32 length
// and its rows, and the host again, since a virtual machine can move to another one.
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

#define SCRATCH 0x400000ull
#define SCRATCH_BYTES 0x10000ull
#define DRAWN_SCRATCH_BYTES 0xf000ull
#define STACK 0x7ff000ull
#define STACK_BYTES 0x2000ull
#define STACK_TOP 0x800000ull
#define CODE_PAGE 0x1000000ull
#define CODE_BYTES 0x4000ull
#define CODE_BASE 0x1000200ull
#define HLT 0xf4

#define RSP 4
#define TARGET_RFLAGS 16
#define TARGET_CELLS 17
#define TARGET_MEMORY 0xff
#define ARITH_FLAGS 0x8d5ull
#define RFLAGS_FIXED 0x202ull
#define RFLAGS_RF 0x10000ull
#define MODE_COMPAT32 2
#define MAX_CELLS 32
#define MAX_COLUMNS 64

#define ROW_REGISTERS 7
#define ROW_FLAGS 0x08
#define ROW_RIP 0x10
#define ROW_FAULT 0x20
#define ROW_MEMORY 0x40
#define ROW_MASK 0x80

#define PAGE_FAULT_VECTOR 14
#define GENERAL_PROTECTION_VECTOR 13
#define RUNAWAY_TICKS 3

struct entry_state {
    uint64_t gpr[16];
    uint64_t rflags;
    uint64_t target;
    uint64_t compat32;
};

void integer_enter(struct entry_state *state) __attribute__((noreturn));
__asm__(".intel_syntax noprefix\n"
        ".text\n"
        "integer_enter:\n"
        "    mov rax, [rdi + 136]\n"
        "    mov [rip + integer_target], rax\n"
        "    cmp qword ptr [rdi + 144], 0\n"
        "    jne 1f\n"
        "    mov word ptr [rip + integer_target + 8], cs\n"
        "    jmp 2f\n"
        // A 64-bit process runs with null DS and ES, which compatibility mode cannot use.
        "1:  mov eax, 0x2b\n"
        "    mov ds, eax\n"
        "    mov es, eax\n"
        "    mov word ptr [rip + integer_target + 8], 0x23\n"
        "2:  lea rsp, [rdi + 128]\n"
        "    popfq\n"
        "    mov rax, [rdi + 0]\n"
        "    mov rcx, [rdi + 8]\n"
        "    mov rdx, [rdi + 16]\n"
        "    mov rbx, [rdi + 24]\n"
        "    mov rsp, [rdi + 32]\n"
        "    mov rbp, [rdi + 40]\n"
        "    mov rsi, [rdi + 48]\n"
        "    mov r8, [rdi + 64]\n"
        "    mov r9, [rdi + 72]\n"
        "    mov r10, [rdi + 80]\n"
        "    mov r11, [rdi + 88]\n"
        "    mov r12, [rdi + 96]\n"
        "    mov r13, [rdi + 104]\n"
        "    mov r14, [rdi + 112]\n"
        "    mov r15, [rdi + 120]\n"
        "    mov rdi, [rdi + 56]\n"
        "    rex.w jmp fword ptr [rip + integer_target]\n"
        ".data\n"
        "integer_target: .quad 0, 0\n"
        ".text\n"
        ".att_syntax\n");

_Static_assert(__builtin_offsetof(struct entry_state, rflags) == 128, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, target) == 136, "layout");
_Static_assert(__builtin_offsetof(struct entry_state, compat32) == 144, "layout");

static uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static uint64_t rng;
static uint64_t next(void) {
    rng += 0x9e3779b97f4a7c15ull;
    return mix(rng);
}

static const uint64_t BOUNDARIES[16] = {
    0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000,
    0xffffffff, 0x7fffffffffffffffull, 0x8000000000000000ull, 0x100000000ull,
    0xffffffff00000000ull, 0x8000000000000001ull, 0x8080808080808080ull, 0x0101010101010101ull,
};

// integer() of runner.c and of the format's page.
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

// Every input has a generator of its own, so that a reader can compute one without the others.
static void start_draw(uint32_t seed, uint32_t row, uint8_t target) {
    rng = (uint64_t)seed << 32 | row << 8 | target;
}

static struct {
    int signal;
    uint64_t gregs[NGREG];
} cap;
static sigjmp_buf back;
static uint64_t host_fs_base;
static volatile sig_atomic_t in_guest;
static struct entry_state entry;

static void on_signal(int signal, siginfo_t *info, void *context) {
    // First, before anything touches thread-local data or memory that may be misaligned: what a
    // case can leave behind (RFLAGS.AC, the segment registers).
    __asm__ volatile("pushfq\n andq $~0x40000, (%%rsp)\n popfq\n"
                     "movl %0, %%ds\n movl %0, %%es\n movl %0, %%fs\n movl %0, %%gs\n"
                     "wrfsbase %1\n"
                     :
                     : "r"(0), "r"(host_fs_base)
                     : "memory", "cc");
    (void)info;
    if (signal == SIGPROF && !in_guest) return;
    ucontext_t *uc = context;
    cap.signal = signal;
    memcpy(cap.gregs, uc->uc_mcontext.gregs, sizeof cap.gregs);
    siglongjmp(back, 1);
}

// Runs `entry` to its end, which leaves `cap`; 0 if the timer came first.
static __attribute__((noinline)) int run_entry(void) {
    if (!sigsetjmp(back, 0)) {
        in_guest = 1;
        integer_enter(&entry);
    }
    in_guest = 0;
    return cap.signal != SIGPROF;
}

static uint8_t *file;
static size_t file_bytes, file_at;
static uint64_t take(int bytes) {
    uint64_t value = 0;
    if (file_at + bytes > file_bytes) {
        fprintf(stderr, "truncated input\n");
        exit(2);
    }
    memcpy(&value, file + file_at, bytes);
    file_at += bytes;
    return value;
}

static uint8_t *record;
static size_t record_bytes, record_room;
static void put(const void *bytes, size_t len) {
    if (record_bytes + len > record_room) {
        record_room = 2 * (record_bytes + len) + 65536;
        record = realloc(record, record_room);
        if (!record) abort();
    }
    memcpy(record + record_bytes, bytes, len);
    record_bytes += len;
}
static void put_byte(uint8_t byte) { put(&byte, 1); }
static void put_leb(uint64_t value) {
    do {
        put_byte((value & 0x7f) | (value > 0x7f ? 0x80 : 0));
        value >>= 7;
    } while (value);
}

struct region {
    uint64_t base, bytes;
    uint8_t *before;
};
static uint8_t scratch_before[SCRATCH_BYTES], stack_before[STACK_BYTES], code_before[CODE_BYTES];
static const struct region REGIONS[3] = {
    {SCRATCH, SCRATCH_BYTES, scratch_before},
    {STACK, STACK_BYTES, stack_before},
    {CODE_PAGE, CODE_BYTES, code_before},
};

// The guest address and its copy in the memory every row starts from.
static uint8_t *before_of(uint64_t address, uint64_t bytes) {
    for (int i = 0; i < 3; i++)
        if (address >= REGIONS[i].base && address + bytes <= REGIONS[i].base + REGIONS[i].bytes)
            return REGIONS[i].before + (address - REGIONS[i].base);
    fprintf(stderr, "a cell at %#llx is outside the memory\n", (unsigned long long)address);
    exit(2);
}

// Appends the runs of bytes that changed to `runs` and puts the memory back.
static int changed_runs(void) {
    int count = 0;
    for (int i = 0; i < 3; i++) {
        uint8_t *now = (uint8_t *)REGIONS[i].base, *before = REGIONS[i].before;
        for (uint64_t block = 0; block < REGIONS[i].bytes; block += 0x1000) {
            if (!memcmp(now + block, before + block, 0x1000)) continue;
            for (uint64_t at = block; at < block + 0x1000;) {
                if (now[at] == before[at]) {
                    at++;
                    continue;
                }
                uint64_t end = at;
                while (end < block + 0x1000 && now[end] != before[end]) end++;
                put_leb(REGIONS[i].base + at - SCRATCH);
                put_leb(end - at);
                put(now + at, end - at);
                memcpy(now + at, before + at, end - at);
                count++;
                at = end;
            }
        }
    }
    return count;
}

struct table {
    uint32_t len;
    uint64_t *values;
};
struct column {
    uint8_t target;
    uint16_t stride;
    const struct table *table;
};
struct cell {
    uint64_t address;
    int bytes;
};

// Vendor and signature, from CPUID itself: /proc/cpuinfo is from the last boot.
static void put_host(void) {
    unsigned a, b, c, d;
    uint32_t host[4];
    __cpuid(0, a, host[0], host[2], host[1]);
    __cpuid(1, host[3], b, c, d);
    fwrite(host, sizeof host, 1, stdout);
}

int main(void) {
    __asm__ volatile("rdfsbase %0" : "=r"(host_fs_base));
    size_t room = 1 << 20;
    file = malloc(room);
    for (size_t got; (got = fread(file + file_bytes, 1, room - file_bytes, stdin)) > 0;) {
        file_bytes += got;
        if (file_bytes == room) file = realloc(file, room *= 2);
    }
    for (int i = 0; i < 3; i++) {
        int protection = PROT_READ | PROT_WRITE | (REGIONS[i].base == CODE_PAGE ? PROT_EXEC : 0);
        void *at = mmap((void *)REGIONS[i].base, REGIONS[i].bytes, protection,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (at != (void *)REGIONS[i].base) {
            perror("mmap");
            return 1;
        }
    }
    static uint8_t altstack[1 << 16];
    stack_t alt = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&alt, NULL);
    struct sigaction action = {0};
    action.sa_sigaction = on_signal;
    // No mask to restore, so that the jump out of the handler costs no system call.
    action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGTRAP, SIGBUS, SIGPROF};
    for (unsigned i = 0; i < sizeof signals / sizeof *signals; i++)
        sigaction(signals[i], &action, NULL);
    struct itimerval timer = {.it_value = {.tv_sec = 1}, .it_interval = {.tv_sec = 1}};
    setitimer(ITIMER_PROF, &timer, NULL);

    put_host();
    if (take(4) != 0x31495748) {
        fprintf(stderr, "not an integer corpus\n");
        return 2;
    }
    take(8), take(8); // the host, which is not known yet
    uint32_t memory_seed = take(4);
    start_draw(memory_seed, 0, TARGET_MEMORY);
    for (uint64_t at = 0; at < DRAWN_SCRATCH_BYTES; at += 8) {
        uint64_t value = integer();
        memcpy(scratch_before + at, &value, 8);
    }
    for (uint64_t at = 0; at < STACK_BYTES; at += 8) {
        uint64_t value = integer();
        memcpy(stack_before + at, &value, 8);
    }
    memset(code_before, HLT, sizeof code_before);
    for (int i = 0; i < 3; i++) memcpy((void *)REGIONS[i].base, REGIONS[i].before, REGIONS[i].bytes);

    uint32_t table_count = take(4);
    struct table *tables = calloc(table_count + 1, sizeof *tables);
    for (uint32_t i = 0; i < table_count; i++) {
        int width = take(1);
        tables[i].len = take(2);
        tables[i].values = calloc(tables[i].len + 1, 8);
        for (uint32_t j = 0; j < tables[i].len; j++) tables[i].values[j] = take(width);
    }
    for (uint32_t groups = take(4); groups; groups--) file_at += take(1);
    uint32_t forms = take(4);
    for (uint32_t form = 0; form < forms; form++) {
        take(2); // the group
        uint8_t mode = take(1);
        uint8_t code_bytes = take(1);
        uint8_t *code = file + file_at;
        file_at += code_bytes;
        uint32_t seed = take(4), first_row = take(4), rows = take(2);
        uint16_t form_mask = take(2);
        int cells = take(1);
        struct cell cell[MAX_CELLS];
        if (cells > MAX_CELLS) return 2;
        for (int i = 0; i < cells; i++) {
            cell[i].address = take(4);
            cell[i].bytes = take(1);
        }
        int columns = take(1);
        struct column column[MAX_COLUMNS];
        if (columns > MAX_COLUMNS) return 2;
        for (int i = 0; i < columns; i++) {
            column[i].target = take(1);
            uint16_t table = take(2);
            if (table >= table_count) return 2;
            column[i].table = &tables[table];
            column[i].stride = take(2);
        }

        memcpy(code_before + (CODE_BASE - CODE_PAGE), code, code_bytes);
        memcpy((void *)CODE_BASE, code, code_bytes);
        record_bytes = 0;
        for (uint32_t index = 0; index < rows; index++) {
            uint32_t row = first_row + index;
            uint16_t mask = take(2);
            uint64_t values[TARGET_CELLS + MAX_CELLS];
            for (int target = 0; target < TARGET_CELLS + cells; target++) {
                start_draw(seed, row, target);
                values[target] = target == TARGET_RFLAGS ? next() & ARITH_FLAGS : integer();
            }
            values[RSP] = STACK_TOP;
            for (int i = 0; i < columns; i++)
                values[column[i].target] =
                    column[i].table->values[row / column[i].stride % column[i].table->len];
            for (int i = 0; i < 16; i++)
                entry.gpr[i] = mode == MODE_COMPAT32 ? (uint32_t)values[i] : values[i];
            entry.rflags = values[TARGET_RFLAGS] | RFLAGS_FIXED;
            entry.target = CODE_BASE;
            entry.compat32 = mode == MODE_COMPAT32;
            uint8_t saved[MAX_CELLS][8];
            for (int i = 0; i < cells; i++) {
                uint8_t *before = before_of(cell[i].address, cell[i].bytes);
                memcpy(saved[i], before, cell[i].bytes);
                memcpy(before, &values[TARGET_CELLS + i], cell[i].bytes);
                memcpy((void *)cell[i].address, before, cell[i].bytes);
            }
            uint64_t initial_flags = entry.rflags;

            int ticks = 0;
            while (!run_entry()) {
                if (++ticks == RUNAWAY_TICKS) {
                    fprintf(stderr, "form %u row %u does not end\n", form, row);
                    return 3;
                }
                // The timer came in this row, which need not be its doing: from the start again.
                for (int i = 0; i < 3; i++)
                    memcpy((void *)REGIONS[i].base, REGIONS[i].before, REGIONS[i].bytes);
            }
            uint64_t rip = cap.gregs[REG_RIP];
            uint8_t vector = cap.gregs[REG_TRAPNO];
            uint8_t header = 0;
            int fault = !(cap.signal == SIGSEGV && vector == GENERAL_PROTECTION_VECTOR &&
                          rip >= CODE_PAGE && rip < CODE_PAGE + CODE_BYTES &&
                          *(uint8_t *)rip == HLT);
            size_t header_at = record_bytes;
            put_byte(0);
            if (mask != form_mask) {
                header |= ROW_MASK;
                put(&mask, 2);
            }
            if (fault) {
                header |= ROW_FAULT;
                put_byte(vector);
                put_leb(cap.gregs[REG_ERR]);
                if (vector == PAGE_FAULT_VECTOR) put_leb(cap.gregs[REG_CR2]);
            }
            uint64_t expected_rip = fault ? CODE_BASE : CODE_BASE + code_bytes;
            if (rip != expected_rip) {
                header |= ROW_RIP;
                put_leb(rip ^ expected_rip);
            }
            uint64_t flags = (cap.gregs[REG_EFL] & ~RFLAGS_RF) ^ initial_flags;
            if (flags) {
                header |= ROW_FLAGS;
                put_leb(flags);
            }
            static const int GREG_OF[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP,
                                            REG_RSI, REG_RDI, REG_R8,  REG_R9,  REG_R10, REG_R11,
                                            REG_R12, REG_R13, REG_R14, REG_R15};
            int changed = 0;
            for (int i = 0; i < 16; i++) changed += cap.gregs[GREG_OF[i]] != entry.gpr[i];
            header |= changed < ROW_REGISTERS ? changed : ROW_REGISTERS;
            if (changed >= ROW_REGISTERS) put_byte(changed);
            for (int i = 0; i < 16; i++) {
                uint64_t now = cap.gregs[GREG_OF[i]], difference = now ^ entry.gpr[i];
                if (!difference) continue;
                uint8_t bytes = 0;
                for (int b = 0; b < 8; b++) bytes |= ((difference >> 8 * b & 0xff) != 0) << b;
                put_byte(i);
                put_byte(bytes);
                for (int b = 0; b < 8; b++)
                    if (bytes >> b & 1) put_byte(now >> 8 * b);
            }
            size_t count_at = record_bytes;
            put_byte(0);
            int runs = changed_runs();
            if (runs > 0xff) {
                fprintf(stderr, "form %u row %u changes too much\n", form, row);
                return 3;
            }
            if (runs) {
                header |= ROW_MEMORY;
                record[count_at] = runs;
            } else {
                record_bytes = count_at;
            }
            record[header_at] = header;
            for (int i = cells - 1; i >= 0; i--) {
                uint8_t *before = before_of(cell[i].address, cell[i].bytes);
                memcpy(before, saved[i], cell[i].bytes);
                memcpy((void *)cell[i].address, before, cell[i].bytes);
            }
        }
        memset(code_before + (CODE_BASE - CODE_PAGE), HLT, code_bytes);
        memset((void *)CODE_BASE, HLT, code_bytes);
        uint32_t len = record_bytes;
        fwrite(&len, 4, 1, stdout);
        fwrite(record, 1, record_bytes, stdout);
    }
    put_host();
    return file_at == file_bytes ? 0 : 2;
}
