// Asks the host CPU how long arbitrary byte strings are as instructions, and what kind of
// instruction they make, without trusting any disassembler. decode.py drives it.
//
// The bytes are put so that they end where an executable page ends and the page after it cannot be
// executed. While the CPU needs more bytes than are there it faults fetching the next page, so the
// string is grown by a byte until something else happens: that many bytes is the instruction. The
// trap flag stops it after one instruction, and every register points at unmapped memory, so
// nothing it does reaches this process.
//
//   decode_probe FAMILY MODE BOUNDARY SEED FIRST COUNT
//
// writes a `struct row` per string on stdout. The strings are a function of the arguments
// (`make_string`); `hwcorpus/decode_strings.rs` makes the same ones: change one, change both.
#define _GNU_SOURCE
#include <asm/ldt.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>

#define PAGE 4096ull
#define STRING_BYTES 16
#define MAX_INSTRUCTION 15
#define HLT 0xf4 // what the rest of the code page holds: #GP in user mode

enum { MODE_64, MODE_32, MODE_16 };
// What follows the executable page: nothing, or a readable page of zeros without execute rights.
enum { BOUNDARY_UNMAPPED, BOUNDARY_NO_EXECUTE };

// The page the strings end in. Nothing else is within the 2 GiB a displacement reaches, nor (for
// the other modes) in the low 4 GiB.
#define CODE_PAGE_64 0x600000000000ull
#define CODE_PAGE_32 0x08000000ull
// fs and gs bases for 64-bit code, so that a faulting address tells which segment was used.
#define FS_BASE 0x200000000000ull
#define GS_BASE 0x400000000000ull

#define USER32_CS 0x23
#define USER_DS 0x2b
#define USER_CS 0x33
#define LDT_ENTRY 1
#define CODE16_CS (LDT_ENTRY << 3 | 7)

#define VECTOR_DE 0
#define VECTOR_DB 1
#define VECTOR_BP 3
#define VECTOR_OF 4
#define VECTOR_UD 6
#define VECTOR_SS 12
#define VECTOR_GP 13
#define VECTOR_PF 14
#define PF_USER 4
#define PF_FETCH 16
#define RFLAGS_START 0x302ull // TF, IF and the reserved bit

// The outcome of the string, as it goes into the corpus (decode.py, decoding.rs).
enum {
    UNDEFINED,     // #UD
    TOO_LONG,      // #GP(0) for being over 15 bytes, however many more it has
    COMPLETED,     // ran, and rip is just after it
    BRANCHED,      // ran, and rip is elsewhere: at `detail`, or 0 for an xbegin
    PAGE_FAULT,    // a data access faulted at `detail`
    PROTECTION,    // #GP(0) from executing it
    SELECTOR,      // #GP(selector) or #GP(vector)
    STACK,         // #SS
    DIVIDE,        // #DE
    SOFTWARE_TRAP, // int3, int 3 or int 4: `detail` is the vector
    OTHER,         // another fault: `detail` is the vector
    NOT_RUN,       // would enter the host's kernel or hypervisor; only its length is known
};

struct row {
    uint8_t string[STRING_BYTES];
    uint8_t outcome;
    uint8_t length; // bytes the CPU wanted before that outcome
    // UNDEFINED and TOO_LONG: whether the bytes are an instruction but for prefixes it may not
    // have, so that `length` is the instruction's and not this CPU's idea of an unassigned opcode.
    uint8_t has_extent;
    uint8_t fetches_too_far; // TOO_LONG, by a fault fetching the sixteenth byte
    uint8_t pad[4];
    uint64_t detail;
};

/* ---- the strings ---- */

enum {
    FAMILY_UNIFORM,
    FAMILY_PREFIXED,
    FAMILY_OPCODES,
    FAMILY_PREFIX_ORDER,
    FAMILY_ADDRESSING,
    FAMILY_LENGTH_LIMIT,
    FAMILY_EVEX_BITS,
    FAMILY_VEX_FORMS,
};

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

struct writer {
    uint8_t *bytes;
    unsigned at;
};

// Bytes past the sixteenth are dropped: the CPU never looks at them.
static void put(struct writer *w, uint8_t byte) {
    if (w->at < STRING_BYTES) w->bytes[w->at++] = byte;
}

static void put_hex(struct writer *w, const char *hex) {
    for (; *hex; hex += 2) {
        unsigned byte;
        sscanf(hex, "%2x", &byte);
        put(w, byte);
    }
}

#define COUNT(array) (sizeof(array) / sizeof *(array))

// REX is written 0 and gets random bits; outside 64-bit code it would be inc or dec.
static const uint8_t RANDOM_PREFIXES[16] = {0x26, 0x2e, 0x36, 0x3e, 0x64, 0x65, 0x66, 0x66,
                                            0x67, 0x67, 0xf0, 0xf2, 0xf3, 0,    0,    0};
static const uint8_t PREFIX_COUNTS[16] = {0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 7, 9, 11, 13, 14};

static void random_string(struct writer *w, int mode) {
    unsigned prefixes = PREFIX_COUNTS[next() % 16];
    for (unsigned i = 0; i < prefixes; i++) {
        uint64_t r = next();
        uint8_t prefix = RANDOM_PREFIXES[r % 16];
        if (!prefix) prefix = mode == MODE_64 ? 0x40 | (r >> 8 & 15) : 0x66 + (r >> 8 & 1);
        put(w, prefix);
    }
    uint64_t shape = next(), fields = next();
    uint8_t p0 = fields, p1 = fields >> 8, p2 = fields >> 16;
    uint8_t map = 1 + (fields >> 24) % 3;
    int odd_map = (fields >> 32) % 8 == 0;
    if (shape >> 8 & 1) p1 |= 0x78; // vvvv unused
    if (mode != MODE_64) p0 |= 0xc0; // else les, lds or bound
    switch (shape % 16) {
    case 0: case 1: case 2: case 3: case 4:
        break;
    case 5: case 6: case 7: case 8:
        put(w, 0x0f);
        break;
    case 9:
        put_hex(w, "0f38");
        break;
    case 10:
        put_hex(w, "0f3a");
        break;
    case 11:
        put(w, 0xc5);
        put(w, mode == MODE_64 ? p1 : p1 | 0xc0);
        break;
    case 12: case 13:
        put(w, 0xc4);
        put(w, odd_map ? p0 : (p0 & 0xe0) | map);
        put(w, p1);
        break;
    default:
        put(w, 0x62);
        put(w, odd_map ? p0 : (p0 & 0xf0) | map);
        put(w, (fields >> 40) % 8 == 0 ? p1 : p1 | 4);
        put(w, shape >> 9 & 1 ? p2 | 8 : p2);
    }
    uint64_t low = next(), high = next();
    for (int i = 0; i < 8; i++) put(w, low >> 8 * i);
    for (int i = 0; i < 8; i++) put(w, high >> 8 * i);
}

static const char *const ESCAPES[4] = {"", "0f", "0f38", "0f3a"};

// What each opcode is walked under. The second list is for code without REX.
static const char *const OPCODE_PREFIXES[2][16] = {
    {"", "66", "67", "f2", "f3", "40", "48", "4f", "6648", "4866", "f0", "f066", "f2f3", "f3f2",
     "64", "6667"},
    {"", "66", "67", "f2", "f3", "26", "2e", "36", "3e", "65", "f0", "f066", "f2f3", "f3f2", "64",
     "6667"},
};

// Prefix, map, opcode, then ModRM.reg of a register and of a memory operand.
static void opcode_string(struct writer *w, int mode, uint64_t index) {
    unsigned reg = index & 7, memory = index >> 3 & 1;
    put_hex(w, OPCODE_PREFIXES[mode != MODE_64][index >> 14 & 15]);
    put_hex(w, ESCAPES[index >> 12 & 3]);
    put(w, index >> 4);
    put(w, (memory ? 0 : 0xc0) | reg << 3 | 1);
}

static const char *const ORDERED_PREFIXES[2][16] = {
    {"", "26", "2e", "36", "3e", "64", "65", "66", "67", "f0", "f2", "f3", "40", "48", "41", "4f"},
    {"", "26", "2e", "36", "3e", "64", "65", "66", "67", "f0", "f2", "f3", "6667", "6766", "f0f0",
     "6464"},
};
// Instructions that tell prefixes apart, by the address, the length or whether they exist.
static const char *const ORDER_TAILS[16] = {
    "8b01",         // mov r, [rcx]
    "0101",         // add [rcx], eax: takes lock
    "c701",         // mov [rcx], imm
    "b8",           // mov eax, imm
    "a1",           // mov eax, [moffs]
    "90",           // nop, pause, xchg r8
    "0f1001",       // movups and its three siblings
    "0fb8c1",       // popcnt with f3, else #UD
    "0f38f001",     // movbe, crc32
    "0fc7c9",       // cmpxchg8b of a register: #UD
    "c4e17858c1",   // vaddps
    "c5f858c1",     // the same
    "62f17c4858c1", // the same
    "e9",           // jmp rel
    "0f01d0",       // xgetbv: none allowed
    "a4",           // movsb
};

static void prefix_order_string(struct writer *w, int mode, uint64_t index) {
    for (int shift = 0; shift < 12; shift += 4)
        put_hex(w, ORDERED_PREFIXES[mode != MODE_64][index >> shift & 15]);
    put_hex(w, ORDER_TAILS[index >> 12 & 15]);
}

static const char *const ADDRESSING_PREFIXES[2][8] = {
    {"", "67", "41", "42", "43", "674f", "64", "6567"},
    {"", "67", "36", "2e", "2667", "3667", "64", "6567"},
};
// The opcode in front of the ModRM byte; the immediate behind it, if any, is the fill.
static const char *const ADDRESSING_OPCODES[16] = {
    "8a", "88", "8d", "81", "80", "f7", "69", "6b", "d9", "0f28", "0fa4", "0f38f0", "0f3a0f",
    "c5f810", "c4e27990", "62f17c4810",
};

// Every ModRM byte, then every SIB byte under each mod that has one. The displacement is 11 22 33 44.
static void addressing_string(struct writer *w, int mode, uint64_t index) {
    unsigned form = index & 1023;
    put_hex(w, ADDRESSING_PREFIXES[mode != MODE_64][index >> 10 & 7]);
    put_hex(w, ADDRESSING_OPCODES[index >> 13 & 15]);
    if (form < 256) {
        put(w, form);
    } else {
        put(w, ((form >> 8) - 1) << 6 | 4);
        put(w, form);
    }
    put_hex(w, "11223344");
}

static const char *const PADDINGS[2][8] = {
    {"66", "2e", "67", "f2", "f3", "48", "64", "f0"},
    {"66", "2e", "67", "f2", "f3", "26", "64", "f0"},
};

// 8 to 15 prefixes of one kind, then an opcode of the first two maps with a register, an 8-bit
// and a 32-bit displacement form.
static void length_limit_string(struct writer *w, int mode, uint64_t index) {
    static const char *const OPERANDS[4] = {"c1", "41", "81", "8424"};
    for (unsigned i = 0; i < 8 + (index >> 3 & 7); i++)
        put_hex(w, PADDINGS[mode != MODE_64][index & 7]);
    put_hex(w, ESCAPES[index >> 16 & 1]);
    put(w, index >> 8);
    put_hex(w, OPERANDS[index >> 6 & 3]);
}

// EVEX instructions as they are normally encoded; each has one payload byte replaced by each value.
static const char *const EVEX_FORMS[16] = {
    "62f17c4858c1",   // vaddps zmm
    "62f17c0858c1",   // vaddps xmm
    "62f17c4810c1",   // vmovups
    "62f17c481001",   // vmovups load
    "62f17c485801",   // vaddps load
    "62f27d489004b1", // vpgatherdd without a mask
    "62f27d499004b1", // with one
    "62f17d48e701",   // vmovntdq
    "62f27d481801",   // vbroadcastss
    "62f17d486ec1",   // vmovd
    "62f1fe482ac1",   // vcvtsi2ss
    "62f37d4825c1ff", // vpternlogd
    "62f17d4872f105", // vpslld by an immediate: vvvv is the destination
    "62f27d4839c1",   // vpminsd
    "62f57c4858c1",   // vaddph, in map 5
    "62f27e482801",   // vpmovm2b: no memory form
};

static void evex_bits_string(struct writer *w, uint64_t index) {
    unsigned byte = (index >> 8) % 3;
    put_hex(w, EVEX_FORMS[(index >> 8) / 3 & 15]);
    w->bytes[1 + byte] = index;
}

// Every opcode of map 0f as VEX, in the two-byte form and the same in the three-byte one: the
// payload is R, vvvv (all ones, all zeros or 0111), L and pp.
static void vex_forms_string(struct writer *w, int mode, uint64_t index) {
    static const uint8_t VVVV[4] = {0x00, 0x38, 0x40, 0x78};
    unsigned three = index >> 7 & 1, memory = index >> 4 & 1, pp = index >> 5 & 3;
    uint8_t payload = VVVV[index >> 1 & 3] | (index >> 3 & 1) << 2 | pp;
    uint8_t r = index & 1 && mode == MODE_64 ? 0 : 0x80;
    if (three) {
        put(w, 0xc4);
        put(w, r | 0x61);
        put(w, payload);
    } else {
        put(w, 0xc5);
        // Outside 64-bit code bit 6 has to be set, or it is lds.
        put(w, r | payload | (mode == MODE_64 ? 0 : 0x40));
    }
    put(w, index >> 8);
    put(w, memory ? 0x01 : 0xc1);
}

static void make_string(uint8_t *bytes, int family, int mode, uint64_t seed, uint64_t index) {
    struct writer w = {bytes, 0};
    memset(bytes, 0, STRING_BYTES);
    rng = mix(seed ^ mix(index + 1));
    switch (family) {
    case FAMILY_UNIFORM: {
        uint64_t words[2] = {next(), next()};
        memcpy(bytes, words, sizeof words);
        break;
    }
    case FAMILY_PREFIXED: random_string(&w, mode); break;
    case FAMILY_OPCODES: opcode_string(&w, mode, index); break;
    case FAMILY_PREFIX_ORDER: prefix_order_string(&w, mode, index); break;
    case FAMILY_ADDRESSING: addressing_string(&w, mode, index); break;
    case FAMILY_LENGTH_LIMIT: length_limit_string(&w, mode, index); break;
    case FAMILY_EVEX_BITS: evex_bits_string(&w, index); break;
    case FAMILY_VEX_FORMS: vex_forms_string(&w, mode, index); break;
    default: abort();
    }
}

/* ---- running one ---- */

static void *back[5];
static struct {
    int signal;
    uint64_t rip, vector, error, cr2;
} volatile cap;
static uint64_t host_fs_base;
static int mode;
static uint16_t code_selector;
static uint64_t code_page, segment_base;

// Loads fs, gs, the registers and the flags, and enters the string through iretq, which arms the
// trap flag for exactly the one instruction.
void enter(uint64_t *frame, uint64_t data_selector) __attribute__((noreturn));
__asm__(".intel_syntax noprefix\n.text\n.globl enter\nenter:\n"
        "fninit\n vzeroall\n ldmxcsr [rip + default_mxcsr]\n"
        ".irp n, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n vpxord zmm\\n, zmm\\n, zmm\\n\n.endr\n"
        ".irp n, 0,1,2,3,4,5,6,7\n kxnorq k\\n, k\\n, k\\n\n.endr\n"
        "mov ds, esi\n mov es, esi\n"
        "mov rsp, rdi\n" // 15 registers, then the iretq frame
        "pop rax\n pop rcx\n pop rdx\n pop rbx\n pop rbp\n pop rsi\n pop rdi\n"
        "pop r8\n pop r9\n pop r10\n pop r11\n pop r12\n pop r13\n pop r14\n pop r15\n"
        "iretq\n"
        ".data\ndefault_mxcsr: .long 0x1f80\n.text\n.att_syntax\n");

// Runs before anything that may touch thread-local data.
static inline __attribute__((always_inline)) void restore_host_state(void) {
    __asm__ volatile("pushfq\n andq $~0x40000, (%%rsp)\n popfq\n"
                     "movl %0, %%ds\n movl %0, %%es\n movl %0, %%fs\n movl %0, %%gs\n"
                     "wrfsbase %1\n"
                     :
                     : "r"(0), "r"(host_fs_base)
                     : "memory", "cc");
}

static void on_signal(int signal, siginfo_t *info, void *context) {
    restore_host_state();
    (void)info;
    greg_t *gregs = ((ucontext_t *)context)->uc_mcontext.gregs;
    cap.signal = signal;
    cap.rip = gregs[REG_RIP];
    cap.vector = gregs[REG_TRAPNO];
    cap.error = gregs[REG_ERR];
    cap.cr2 = gregs[REG_CR2];
    __builtin_longjmp(back, 1);
}

// Register i holds (0x100 + 0x10 i) << 32 | (0x10 + i) << 24 | 0x340 (i + 1): unmapped with any
// index, scale and displacement, in all 64 bits, in the low 32 and in the low 16, aligned to 64, no
// valid selector, and different in each of the three widths. The low 32 bits are what matters
// outside 64-bit code.
static uint64_t register_value(int i) {
    return (0x100ull + 0x10 * i) << 32 | (0x10ull + i) << 24 | 0x340ull * (i + 1);
}

static __attribute__((noinline)) void run_at(uint64_t linear) {
    static const uint8_t ORDER[15] = {0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    uint64_t frame[20];
    for (int i = 0; i < 15; i++) frame[i] = register_value(ORDER[i]);
    frame[15] = linear - segment_base;
    frame[16] = code_selector;
    frame[17] = RFLAGS_START;
    frame[18] = register_value(4);
    frame[19] = USER_DS;
    if (__builtin_setjmp(back) == 0) {
        __asm__ volatile("wrgsbase %0" : : "r"(mode == MODE_64 ? GS_BASE : 0));
        __asm__ volatile("wrfsbase %0" : : "r"(mode == MODE_64 ? FS_BASE : 0));
        if (mode != MODE_64)
            __asm__ volatile("movl %0, %%fs\n movl %0, %%gs" : : "r"(USER_DS));
        enter(frame, mode == MODE_64 ? 0 : USER_DS);
    }
}

static int legacy_prefix(uint8_t b) {
    return b == 0x26 || b == 0x2e || b == 0x36 || b == 0x3e || (b >= 0x64 && b <= 0x67) ||
           b == 0xf0 || b == 0xf2 || b == 0xf3;
}

static int rex(uint8_t b) { return mode == MODE_64 && (b & 0xf0) == 0x40; }

static unsigned after_prefixes(const uint8_t *bytes, unsigned length) {
    unsigned at = 0;
    while (at < length && (legacy_prefix(bytes[at]) || rex(bytes[at]))) at++;
    return at;
}

static int is_xbegin(const uint8_t *bytes, unsigned length) {
    unsigned at = after_prefixes(bytes, length);
    return at + 1 < length && bytes[at] == 0xc7 && bytes[at + 1] == 0xf8;
}

// Whether the complete instruction would call the host's kernel or hypervisor: syscall, sysenter,
// int 0x80 (which 32-bit system calls use), vmcall and the rest of 0f 01 c0-c7, cc-cf, d4, d9.
static int leaves_the_process(const uint8_t *bytes, unsigned length) {
    unsigned at = after_prefixes(bytes, length);
    const uint8_t *op = bytes + at;
    unsigned left = length - at;
    if (left >= 2 && op[0] == 0xcd && op[1] == 0x80) return 1;
    if (left < 2 || op[0] != 0x0f) return 0;
    if (op[1] == 0x05 || op[1] == 0x34) return 1;
    if (left < 3 || op[1] != 0x01) return 0;
    uint8_t modrm = op[2];
    return (modrm >= 0xc0 && modrm <= 0xc7) || (modrm >= 0xcc && modrm <= 0xcf) || modrm == 0xd4 ||
           modrm == 0xd9;
}

static void die(const struct row *row, const char *why) {
    fprintf(stderr, "decode_probe: %s:", why);
    for (int i = 0; i < STRING_BYTES; i++) fprintf(stderr, " %02x", row->string[i]);
    fprintf(stderr, " (length %u, signal %d, vector %llu, error %#llx, rip %#llx, cr2 %#llx)\n",
            row->length, cap.signal, (unsigned long long)cap.vector, (unsigned long long)cap.error,
            (unsigned long long)cap.rip, (unsigned long long)cap.cr2);
    exit(1);
}

// Grows the first `limit` bytes of the string until the CPU wants no more.
static void measure(struct row *row, unsigned limit, uint64_t fetch_error) {
    uint64_t end = code_page + PAGE;
    for (unsigned length = 1; length <= limit; length++) {
        uint64_t start = end - length;
        row->length = length;
        row->detail = 0;
        if (leaves_the_process(row->string, length)) {
            row->outcome = NOT_RUN;
            return;
        }
        memcpy((void *)start, row->string, length);
        run_at(start);
        memset((void *)start, HLT, length);
        uint64_t rip = cap.rip + segment_base;
        if (cap.signal == SIGPROF) die(row, "ran away");
        if (rip != start && is_xbegin(row->string, length)) {
            // Aborted by the trap flag, and went on at its fallback address, anywhere, without a
            // trap: up to the next fault.
            row->outcome = BRANCHED;
            return;
        }
        if (cap.vector == VECTOR_PF && cap.error & PF_FETCH) {
            if (rip == start) {
                if (cap.cr2 != end || cap.error != fetch_error) die(row, "odd fetch fault");
                continue;
            }
            // It ran without a trap, because the kernel stepped over it (UMIP), and the CPU
            // faulted on what comes next.
            if (cap.cr2 != rip || rip != end) die(row, "fetch fault elsewhere");
            row->outcome = COMPLETED;
            return;
        }
        switch (cap.vector) {
        case VECTOR_DB:
            row->outcome = rip == end ? COMPLETED : BRANCHED;
            row->detail = rip == end ? 0 : cap.rip;
            return;
        case VECTOR_BP:
        case VECTOR_OF:
            if (rip != end) die(row, "trap elsewhere");
            row->outcome = SOFTWARE_TRAP;
            row->detail = cap.vector;
            return;
        }
        if (rip != start) die(row, "fault elsewhere");
        switch (cap.vector) {
        case VECTOR_UD: row->outcome = UNDEFINED; break;
        case VECTOR_DE: row->outcome = DIVIDE; break;
        case VECTOR_SS: row->outcome = STACK; break;
        case VECTOR_PF:
            row->outcome = PAGE_FAULT;
            row->detail = cap.cr2;
            break;
        case VECTOR_GP: row->outcome = cap.error ? SELECTOR : PROTECTION; break;
        default:
            row->outcome = OTHER;
            row->detail = cap.vector;
        }
        return;
    }
    // Family 6 model 85 faults fetching the sixteenth byte; model 207 raises #GP(0) without it.
    row->outcome = TOO_LONG;
    row->fetches_too_far = 1;
}

// The index of a prefix whose removal leaves the length of the rest alone: any but the only 66 or
// 67 and the REX in front of the opcode. An instruction of 15 bytes has one, as no instruction has
// more than 11 without prefixes and those three are the only ones that are not.
static int spare_prefix(const struct row *row) {
    int operand = -1, address = -1;
    for (int at = 0; at < MAX_INSTRUCTION; at++) {
        uint8_t b = row->string[at];
        if (rex(b)) {
            uint8_t after = row->string[at + 1];
            if (legacy_prefix(after) || rex(after)) return at;
            break;
        }
        if (!legacy_prefix(b)) break;
        if (b != 0x66 && b != 0x67) return at;
        int *seen = b == 0x66 ? &operand : &address;
        if (*seen >= 0) return at;
        *seen = at;
    }
    die(row, "15 bytes and no prefix to spare");
    return 0;
}

static int is_vex_or_evex(const uint8_t *op) {
    return (op[0] == 0x62 || op[0] == 0xc4 || op[0] == 0xc5) && (mode == MODE_64 || op[1] >= 0xc0);
}

// Whether the string is an instruction once every prefix that is repeated, that another overrides
// or that the instruction is #UD for is gone.
static int has_extent(const struct row *row, uint64_t fetch_error) {
    const uint8_t *bytes = row->string;
    unsigned prefixes = after_prefixes(bytes, STRING_BYTES);
    if (prefixes >= STRING_BYTES - 1) return 0;
    int vector = is_vex_or_evex(bytes + prefixes);
    struct row bare = {0};
    struct writer w = {bare.string, 0};
    uint8_t segment = 0, repeat = 0, operand = 0, address = 0;
    for (unsigned i = 0; i < prefixes; i++) {
        uint8_t b = bytes[i];
        if (b == 0x66) operand = b;
        else if (b == 0x67) address = b;
        else if (b == 0xf2 || b == 0xf3) repeat = b;
        else if (b != 0xf0 && !rex(b)) segment = b;
    }
    if (segment) put(&w, segment);
    if (address) put(&w, address);
    if (operand && !vector) put(&w, operand);
    if (repeat && !vector) put(&w, repeat);
    if (prefixes && rex(bytes[prefixes - 1]) && !vector) put(&w, bytes[prefixes - 1]);
    for (unsigned i = prefixes; i < STRING_BYTES; i++) put(&w, bytes[i]);
    measure(&bare, MAX_INSTRUCTION, fetch_error);
    return bare.outcome != UNDEFINED;
}

static void probe(struct row *row, uint64_t fetch_error) {
    measure(row, MAX_INSTRUCTION, fetch_error);
    if (row->length == MAX_INSTRUCTION && row->outcome == PROTECTION) {
        // This CPU does not fetch a sixteenth byte: it raises #GP(0) after the fifteenth, which an
        // instruction of exactly 15 bytes may do as well. They differ without a prefix.
        struct row shorter = {0};
        unsigned spare = spare_prefix(row);
        memcpy(shorter.string, row->string, spare);
        memcpy(shorter.string + spare, row->string + spare + 1, STRING_BYTES - 1 - spare);
        measure(&shorter, MAX_INSTRUCTION, fetch_error);
        if (shorter.length == MAX_INSTRUCTION) row->outcome = TOO_LONG;
    }
    if (row->outcome == UNDEFINED || row->outcome == TOO_LONG)
        row->has_extent = has_extent(row, fetch_error);
}

int main(int argc, char **argv) {
    if (argc != 7) return 2;
    int family = atoi(argv[1]), boundary = atoi(argv[3]);
    mode = atoi(argv[2]);
    uint64_t seed = strtoull(argv[4], 0, 0), first = strtoull(argv[5], 0, 0),
             count = strtoull(argv[6], 0, 0);
    __asm__ volatile("rdfsbase %0" : "=r"(host_fs_base));

    code_page = mode == MODE_64 ? CODE_PAGE_64 : CODE_PAGE_32;
    code_selector = mode == MODE_64 ? USER_CS : USER32_CS;
    if (mode == MODE_16) {
        // The string's page is at offset 0 of a 16-bit segment.
        struct user_desc segment = {
            .entry_number = LDT_ENTRY, .base_addr = code_page, .limit = 0xffff,
            .contents = MODIFY_LDT_CONTENTS_CODE, .useable = 1};
        if (syscall(SYS_modify_ldt, 1, &segment, sizeof segment)) {
            perror("modify_ldt");
            return 1;
        }
        code_selector = CODE16_CS;
        segment_base = code_page;
    }
    int follows = boundary == BOUNDARY_NO_EXECUTE ? PROT_READ : PROT_NONE;
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE;
    if (mmap((void *)code_page, PAGE, PROT_READ | PROT_WRITE | PROT_EXEC, flags, -1, 0) !=
            (void *)code_page ||
        mmap((void *)(code_page + PAGE), PAGE, follows, flags, -1, 0) != (void *)(code_page + PAGE)) {
        perror("mmap");
        return 1;
    }
    // A page never touched has no PTE, and its fetch fault would say not present.
    if (boundary == BOUNDARY_NO_EXECUTE) (void)*(volatile uint8_t *)(code_page + PAGE);
    memset((void *)code_page, HLT, PAGE);
    uint64_t fetch_error = PF_FETCH | PF_USER | (boundary == BOUNDARY_NO_EXECUTE);

    static uint8_t altstack[1 << 16];
    stack_t alt = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&alt, NULL);
    struct sigaction action = {0};
    action.sa_sigaction = on_signal;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
    int signals[] = {SIGSEGV, SIGFPE, SIGILL, SIGTRAP, SIGBUS, SIGPROF};
    for (unsigned i = 0; i < COUNT(signals); i++) sigaction(signals[i], &action, NULL);

    static uint8_t buffer[1 << 20];
    setvbuf(stdout, (char *)buffer, _IOFBF, sizeof buffer);
    for (uint64_t index = first; index < first + count; index++) {
        if (index % 1024 == 0) {
            // CPU time: a string that never comes back would otherwise hang the recording.
            struct itimerval timer = {.it_value = {.tv_sec = 10}};
            setitimer(ITIMER_PROF, &timer, NULL);
        }
        struct row row = {0};
        make_string(row.string, family, mode, seed, index);
        probe(&row, fetch_error);
        fwrite(&row, sizeof row, 1, stdout);
    }
    return fflush(stdout) ? 1 : 0;
}
