// Runs the operation tables of tables.py on the host CPU: enumerates the inputs of one table,
// feeds them to the table's guest loop a buffer at a time, and hashes (and, for small tables,
// keeps) what the loop stored. crates/uemulator/src/cpu/hwcorpus/tables.rs does the same on the
// emulator with the same loop: change the enumeration, the record layout or the hash in both, and
// in docs/spec/hardware-corpus-format.md, which specifies them.
//
// Input on stdin, one job, little-endian:
//   u32 loop length, loop bytes, u32 op offset, u32 resume offset, u8 compat32, u32 lanes,
//   u32 fault byte offset in an output record (~0 without one),
//   u32 inputs, each: u32 width, u8 once, u32 axes, each: u8 kind (0 range, 1 list),
//     u64 count, then u128 start, u128 step | count x u128
//   u32 outputs, each: u32 width, u8 once, u128 mask
//   u64 inputs per block, u64 first block, u64 blocks, u8 what (0 hashes, 1 also the packed
//   outputs, 2 the raw input and output records instead)
// Output: the hashes (u32 each); with 1 then u64 length and the packed outputs; with 2 for each
// buffer u64 input bytes, u64 output bytes, the input records and the output records.
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>

typedef unsigned __int128 u128;

#define CODE_PAGE 0x1000000ull
#define CODE_BASE 0x1000200ull
#define CODE_MAP 0x200000ull
#define INPUT_BUFFER 0x400000ull
#define OUTPUT_BUFFER 0x1100000ull
#define BUFFER_BYTES 0x100000ull
#define STACK_MAP 0x700000ull
#define STACK_MAP_BYTES 0x110000ull
#define STACK_TOP 0x800000ull

#define HASH_START 0xcbf29ce484222325ull
#define HASH_FACTOR 0x9e3779b97f4a7c15ull
#define FAULTED 0x80
// The low half of the hash is kept.
#define HASH_BYTES 4
#define MAX_OPERANDS 16
#define MAX_AXES 8
#define HLT 0xf4
// Exit status when the instruction is #UD.
#define NO_SUCH_INSTRUCTION 4

// As in enter.S.
struct entry_state {
    uint64_t gpr[16];
    uint64_t rflags;
    uint64_t pad[7];
    uint8_t fx[512] __attribute__((aligned(16)));
    uint8_t zmm[32][64];
    uint64_t k[8];
    uint64_t target;
    uint64_t compat32;
} __attribute__((aligned(64)));
void hw_enter(struct entry_state *state) __attribute__((noreturn));

enum axis_kind { RANGE, LIST };
struct axis {
    uint8_t kind;
    uint64_t count;
    u128 start, step;
    u128 *values;
};
struct operand {
    uint32_t width;
    uint8_t once;
    uint32_t axes;
    struct axis axis[MAX_AXES];
    u128 mask;
    // Bytes from the start of a record.
    uint32_t offset;
};

static struct operand in[MAX_OPERANDS], outs[MAX_OPERANDS];
static uint32_t in_count, out_count, lanes, in_bytes, out_bytes;
static uint32_t op_offset, resume_offset, fault_offset;
static uint8_t compat32;

static sigjmp_buf back;
static int failed_signal;
static uint64_t failed_rip;

static void on_signal(int signal, siginfo_t *info, void *context) {
    (void)info;
    ucontext_t *uc = context;
    greg_t *regs = uc->uc_mcontext.gregs;
    // #UD would only say that this processor lacks the instruction, which is no result.
    if ((uint64_t)regs[REG_RIP] == CODE_BASE + op_offset && fault_offset != ~0u &&
        signal != SIGILL) {
        uint64_t record = compat32 ? (uint32_t)regs[REG_RDI] : (uint64_t)regs[REG_R15];
        *(uint8_t *)(record + fault_offset) = FAULTED | regs[REG_TRAPNO];
        regs[REG_RIP] = CODE_BASE + resume_offset;
        return;
    }
    failed_signal = signal;
    failed_rip = regs[REG_RIP];
    siglongjmp(back, 1);
}

static void need(void *buffer, size_t len) {
    if (fread(buffer, 1, len, stdin) != len) exit(2);
}
#define READ(type) ({ type value_; need(&value_, sizeof value_); value_; })

static u128 axis_value(const struct axis *axis, uint64_t digit) {
    return axis->kind == RANGE ? axis->start + axis->step * digit : axis->values[digit];
}

static u128 rest_value(const struct operand *operand, uint64_t digits) {
    u128 rest = 0;
    for (uint32_t a = 1; a < operand->axes; a++) {
        rest |= axis_value(&operand->axis[a], digits % operand->axis[a].count);
        digits /= operand->axis[a].count;
    }
    return rest;
}

// Writes `value` to elements `e` up to `end`; `elements` of them are together in a record.
static inline __attribute__((always_inline)) void fill(uint8_t *at, uint64_t e, uint64_t end,
                                                       uint64_t elements, uint32_t width,
                                                       u128 value, uint64_t step) {
    uint64_t g = e / elements;
    e -= g * elements;
    end -= g * elements;
    at += g * in_bytes;
    while (end) {
        uint64_t stop = end < elements ? end : elements;
        for (; e < stop; e++, value += step) memcpy(at + e * width, &value, width);
        end -= stop;
        at += in_bytes;
        e = 0;
    }
}

// Writes the input records of `groups` groups from input number `first` on. Goes by runs of
// inputs over which an operand stands still or, if it is the fastest, counts up.
static void enumerate(uint64_t first, uint64_t groups, uint8_t *buffer) {
    uint64_t below = 1;
    for (uint32_t o = 0; o < in_count; o++) {
        struct operand *operand = &in[o];
        uint64_t spacing = operand->once ? lanes : 1;
        uint64_t elements = operand->once ? 1 : lanes;
        struct axis *fast = &operand->axis[0];
        uint64_t total = groups * elements;
        for (uint64_t e = 0; e < total;) {
            uint64_t index = first + e * spacing;
            uint64_t digit = index / below % fast->count;
            u128 rest = rest_value(operand, index / below / fast->count);
            u128 value = axis_value(fast, digit) | rest;
            uint64_t run = (below - index % below + spacing - 1) / spacing, step = 0;
            // ORing the rest is adding it when it lies below a power-of-two step.
            int adds = !rest || (rest < fast->step && !(fast->step & (fast->step - 1)) &&
                                 !(fast->start & (fast->step - 1)));
            if (below == 1 && spacing == 1 && fast->kind == RANGE && adds) {
                run = fast->count - digit;
                step = fast->step;
            }
            if (run > total - e) run = total - e;
            uint8_t *at = buffer + operand->offset;
            switch (operand->width) {
            case 1: fill(at, e, e + run, elements, 1, value, step); break;
            case 2: fill(at, e, e + run, elements, 2, value, step); break;
            case 4: fill(at, e, e + run, elements, 4, value, step); break;
            case 8: fill(at, e, e + run, elements, 8, value, step); break;
            default: fill(at, e, e + run, elements, operand->width, value, step);
            }
            e += run;
        }
        for (uint32_t a = 0; a < operand->axes; a++) below *= operand->axis[a].count;
    }
}

static struct entry_state entry;

static void run_loop(uint64_t groups) {
    memset(entry.gpr, 0, sizeof entry.gpr);
    entry.gpr[4] = STACK_TOP;
    // rsi, rdi and rbp in 32-bit code, r14, r15 and r13 in 64-bit code.
    entry.gpr[6] = entry.gpr[14] = INPUT_BUFFER;
    entry.gpr[7] = entry.gpr[15] = OUTPUT_BUFFER;
    entry.gpr[5] = entry.gpr[13] = groups;
    entry.rflags = 2;
    uint16_t fcw = 0x37f;
    uint32_t mxcsr = 0x1f80;
    memcpy(entry.fx, &fcw, 2);
    memcpy(entry.fx + 24, &mxcsr, 4);
    entry.target = CODE_BASE;
    entry.compat32 = compat32;
    if (!sigsetjmp(back, 1)) hw_enter(&entry);
    if (failed_signal != SIGSEGV || *(uint8_t *)failed_rip != HLT) {
        if (failed_signal == SIGILL && failed_rip == CODE_BASE + op_offset)
            exit(NO_SUCH_INSTRUCTION);
        fprintf(stderr, "signal %d at loop offset %#llx\n", failed_signal,
                (unsigned long long)(failed_rip - CODE_BASE));
        exit(3);
    }
}

static void put_varint(uint8_t **at, uint64_t value) {
    while (value >= 0x80) {
        *(*at)++ = value | 0x80;
        value >>= 7;
    }
    *(*at)++ = value;
}

#define HASH_BITS 18
#define MIN_MATCH 5
#define CHAIN 64
static uint32_t match_key(const uint8_t *at) {
    uint64_t word = 0;
    memcpy(&word, at, MIN_MATCH);
    return word * 0x9e3779b185ebca87ull >> (64 - HASH_BITS);
}

// Literal count, literals, match length, distance, over and over (all LEB128); a match length of
// zero has no distance and ends the data.
static size_t pack(const uint8_t *data, size_t len, uint8_t *packed) {
    int64_t *head = malloc(sizeof *head << HASH_BITS), *previous = malloc(len * sizeof *previous);
    for (size_t i = 0; i < 1u << HASH_BITS; i++) head[i] = -1;
    uint8_t *out = packed;
    size_t literals = 0, at = 0;
    while (at + 8 <= len) {
        size_t best = 0, distance = 0;
        int64_t candidate = head[match_key(data + at)];
        for (int tries = 0; candidate >= 0 && tries < CHAIN; tries++) {
            size_t length = 0;
            while (at + length < len && data[candidate + length] == data[at + length]) length++;
            if (length > best) {
                best = length;
                distance = at - candidate;
            }
            candidate = previous[candidate];
        }
        size_t advance = 1;
        if (best > MIN_MATCH) {
            put_varint(&out, at - literals);
            memcpy(out, data + literals, at - literals);
            out += at - literals;
            put_varint(&out, best);
            put_varint(&out, distance);
            advance = best;
            literals = at + best;
        }
        for (size_t end = at + advance; at < end; at++)
            if (at + 8 <= len) {
                uint32_t key = match_key(data + at);
                previous[at] = head[key];
                head[key] = at;
            }
    }
    put_varint(&out, len - literals);
    memcpy(out, data + literals, len - literals);
    out += len - literals;
    put_varint(&out, 0);
    free(head);
    free(previous);
    return out - packed;
}

static void read_operands(struct operand *operands, uint32_t *count, uint32_t *bytes, int inputs) {
    *count = READ(uint32_t);
    if (*count > MAX_OPERANDS) exit(2);
    *bytes = 0;
    for (uint32_t o = 0; o < *count; o++) {
        struct operand *operand = &operands[o];
        operand->width = READ(uint32_t);
        operand->once = READ(uint8_t);
        operand->offset = *bytes;
        *bytes += operand->width * (operand->once ? 1 : lanes);
        if (!inputs) {
            operand->mask = READ(u128);
            continue;
        }
        operand->axes = READ(uint32_t);
        if (operand->axes > MAX_AXES) exit(2);
        for (uint32_t a = 0; a < operand->axes; a++) {
            struct axis *axis = &operand->axis[a];
            axis->kind = READ(uint8_t);
            axis->count = READ(uint64_t);
            if (axis->kind == RANGE) {
                axis->start = READ(u128);
                axis->step = READ(u128);
            } else {
                axis->values = malloc(axis->count * sizeof(u128));
                need(axis->values, axis->count * sizeof(u128));
            }
        }
    }
}

static void *map(uint64_t at, uint64_t bytes, int protection) {
    void *mapped = mmap((void *)at, bytes, protection,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (mapped != (void *)at) {
        perror("mmap");
        exit(1);
    }
    return mapped;
}

int main(void) {
    uint8_t *code = map(CODE_PAGE, CODE_MAP, PROT_READ | PROT_WRITE | PROT_EXEC);
    uint8_t *input = map(INPUT_BUFFER, BUFFER_BYTES, PROT_READ | PROT_WRITE);
    map(STACK_MAP, STACK_MAP_BYTES, PROT_READ | PROT_WRITE);
    uint8_t *output = (uint8_t *)OUTPUT_BUFFER;

    static uint8_t altstack[1 << 16];
    stack_t alt = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&alt, NULL);
    struct sigaction action = {.sa_sigaction = on_signal, .sa_flags = SA_SIGINFO | SA_ONSTACK};
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGTRAP, SIGBUS};
    for (unsigned i = 0; i < sizeof signals / sizeof *signals; i++)
        sigaction(signals[i], &action, NULL);

    uint32_t loop_bytes = READ(uint32_t);
    if (loop_bytes > 4096) return 2;
    need(code + (CODE_BASE - CODE_PAGE), loop_bytes);
    op_offset = READ(uint32_t);
    resume_offset = READ(uint32_t);
    compat32 = READ(uint8_t);
    lanes = READ(uint32_t);
    fault_offset = READ(uint32_t);
    read_operands(in, &in_count, &in_bytes, 1);
    read_operands(outs, &out_count, &out_bytes, 0);
    uint64_t block = READ(uint64_t), first_block = READ(uint64_t), blocks = READ(uint64_t);
    uint8_t what = READ(uint8_t);

    uint64_t widest = in_bytes > out_bytes ? in_bytes : out_bytes;
    // A whole number of 8-byte words, so that a block's hash can run over several buffers.
    uint64_t buffer_groups = BUFFER_BYTES / widest & ~7ull;
    uint64_t block_groups = block / lanes;

    uint8_t *masks = calloc(1, buffer_groups * out_bytes + 8);
    for (uint64_t g = 0; g < buffer_groups; g++)
        for (uint32_t o = 0; o < out_count; o++)
            for (uint32_t e = 0; e < (outs[o].once ? 1 : lanes); e++)
                memcpy(masks + g * out_bytes + outs[o].offset + e * outs[o].width, &outs[o].mask,
                       outs[o].width);

    uint64_t all_groups = block_groups * blocks, done = 0;
    uint8_t *kept = what == 1 ? malloc(all_groups * out_bytes) : NULL;
    for (uint64_t b = 0; b < blocks; b++) {
        uint64_t hash = HASH_START;
        for (uint64_t g = 0; g < block_groups;) {
            uint64_t groups = block_groups - g < buffer_groups ? block_groups - g : buffer_groups;
            uint64_t first = (first_block + b) * block + g * lanes;
            enumerate(first, groups, input);
            uint64_t bytes = groups * out_bytes;
            memset(output, 0, fault_offset == ~0u ? 0 : bytes);
            run_loop(groups);
            if (what == 2) {
                uint64_t lengths[2] = {groups * in_bytes, bytes};
                fwrite(lengths, 8, 2, stdout);
                fwrite(input, 1, lengths[0], stdout);
                fwrite(output, 1, bytes, stdout);
            }
            if (kept) memcpy(kept + done * out_bytes, output, bytes);
            memset(output + bytes, 0, -bytes & 7);
            for (uint64_t at = 0; at < bytes; at += 8) {
                uint64_t word, mask;
                memcpy(&word, output + at, 8);
                memcpy(&mask, masks + at, 8);
                hash = (hash ^ (word & mask)) * HASH_FACTOR;
                hash ^= hash >> 32;
            }
            g += groups;
            done += groups;
        }
        if (what != 2) fwrite(&hash, HASH_BYTES, 1, stdout);
    }
    if (what == 1) {
        // By output, then by byte of the element, then by input: neighbours resemble each other.
        size_t len = all_groups * out_bytes;
        uint8_t *planes = malloc(len + 8), *at = planes;
        for (uint32_t o = 0; o < out_count; o++) {
            uint32_t elements = outs[o].once ? 1 : lanes;
            for (uint32_t byte = 0; byte < outs[o].width; byte++)
                for (uint64_t g = 0; g < all_groups; g++)
                    for (uint32_t e = 0; e < elements; e++)
                        *at++ = kept[g * out_bytes + outs[o].offset + e * outs[o].width + byte];
        }
        uint8_t *packed = malloc(2 * len + 64);
        uint64_t packed_len = pack(planes, len, packed);
        fwrite(&packed_len, 8, 1, stdout);
        fwrite(packed, 1, packed_len, stdout);
    }
    return 0;
}
