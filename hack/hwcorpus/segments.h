// The part of runner.c that runs segmented cases (segments.py, code16.py): the LDT they start
// with, the segment registers they load, and what those hold when the case ends.
//
// Overrides of a segmented case:
//   20 (OVERRIDE_SELECTORS): cs | ss << 16 | ds << 32 | es << 48. Makes the case segmented.
//   21 (OVERRIDE_FS_GS):     fs | gs << 16.
//   22-29 (OVERRIDE_LDT):    the eight LDT descriptors, as the processor reads them; 0 if absent.
// The case starts at the offset of CODE_BASE + entry in cs, and its record ends with six u16
// (cs, ss, ds, es, fs, gs) and two u64 (the hidden bases of fs and gs).
//
// Linux decides what an LDT may hold: DPL 3, S set, L clear, the accessed bit already set, and
// conforming code only when it is not present. install_ldt checks that what it installed is what
// the case says, so a record never depends on a descriptor nobody asked for.
#include <asm/ldt.h>
#include <sys/syscall.h>

#define USER_DS 0x2b
#define SELECTOR_TI 4
#define CASE_LDT_ENTRIES 8

static void out(const void *bytes, size_t len, uint8_t **cursor);

static uint64_t wanted_ldt[CASE_LDT_ENTRIES], installed_ldt[CASE_LDT_ENTRIES];

struct captured_segments {
    uint16_t ds, es, fs, gs;
    uint64_t fs_base, gs_base;
};
static struct captured_segments captured_segments;

// First thing in the signal handler. cs and ss are in the signal frame.
static inline __attribute__((always_inline)) void capture_segments(void) {
    __asm__ volatile("movw %%ds, %0\n movw %%es, %1\n movw %%fs, %2\n movw %%gs, %3\n"
                     : "=m"(captured_segments.ds), "=m"(captured_segments.es),
                       "=m"(captured_segments.fs), "=m"(captured_segments.gs));
    uint64_t base;
    __asm__ volatile("rdfsbase %0" : "=r"(base));
    captured_segments.fs_base = base;
    __asm__ volatile("rdgsbase %0" : "=r"(base));
    captured_segments.gs_base = base;
}

static void segment_override(struct entry_state *state, uint8_t reg, uint64_t value) {
    if (reg == OVERRIDE_SELECTORS) {
        // The first override of the three kinds, as they come in order: nothing is left of the
        // last case's LDT.
        memset(wanted_ldt, 0, sizeof wanted_ldt);
        state->segmented = 1;
        memcpy(state->selectors, &value, 8);
    } else if (reg == OVERRIDE_FS_GS) {
        memcpy(state->selectors + 4, &value, 4);
    } else {
        wanted_ldt[reg - OVERRIDE_LDT] = value;
    }
}

static uint32_t descriptor_base(uint64_t descriptor) {
    return (descriptor >> 16 & 0xffffff) | (descriptor >> 56 << 24);
}

static void install_ldt(void) {
    static int installed;
    if (installed && !memcmp(wanted_ldt, installed_ldt, sizeof wanted_ldt)) return;
    for (int i = 0; i < CASE_LDT_ENTRIES; i++) {
        uint64_t d = wanted_ldt[i];
        struct user_desc desc = {
            .entry_number = i,
            .base_addr = descriptor_base(d),
            .limit = (d & 0xffff) | (d >> 32 & 0xf0000),
            .seg_32bit = d >> 54 & 1,
            .contents = d >> 42 & 3,
            .read_exec_only = !(d >> 41 & 1),
            .limit_in_pages = d >> 55 & 1,
            .seg_not_present = !(d >> 47 & 1),
            .useable = d >> 52 & 1,
        };
        if (syscall(SYS_modify_ldt, 0x11, &desc, sizeof desc) != 0) {
            fprintf(stderr, "modify_ldt refuses entry %d: %#llx\n", i, (unsigned long long)d);
            exit(4);
        }
    }
    long bytes = syscall(SYS_modify_ldt, 0, installed_ldt, sizeof installed_ldt);
    if (bytes != sizeof installed_ldt || memcmp(wanted_ldt, installed_ldt, sizeof wanted_ldt)) {
        for (int i = 0; i < CASE_LDT_ENTRIES; i++)
            fprintf(stderr, "LDT entry %d: wanted %#llx, Linux made %#llx\n", i,
                    (unsigned long long)wanted_ldt[i], (unsigned long long)installed_ldt[i]);
        exit(4);
    }
    installed = 1;
}

// Base of the code segment `selector` names; only LDT segments have one.
static uint64_t code_base(const struct entry_state *state, uint16_t selector) {
    if (!state->segmented || !(selector & SELECTOR_TI) || selector >> 3 >= CASE_LDT_ENTRIES) return 0;
    return descriptor_base(wanted_ldt[selector >> 3]);
}

static void out_segments(uint64_t csgsfs, uint8_t **cursor) {
    uint16_t selectors[6] = {csgsfs, csgsfs >> 48, captured_segments.ds, captured_segments.es,
                             captured_segments.fs, captured_segments.gs};
    out(selectors, sizeof selectors, cursor);
    out(&captured_segments.fs_base, 8, cursor);
    out(&captured_segments.gs_base, 8, cursor);
}
