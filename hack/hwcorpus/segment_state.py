"""Descriptors, selectors and the starting state of a segmented case (segments.h), for the
categories that run one: segments.py and code16.py."""

import struct

from hwcorpus import (Case, Rng, ARITH, DF, MODE_USER64, OVERRIDE_MODE, SCRATCH, STACK_TOP)

OVERRIDE_SELECTORS = 20
OVERRIDE_FS_GS = 21
OVERRIDE_LDT = 22
LDT_ENTRIES = 8

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)

# Selectors of Linux's x86-64 GDT (asm/segment.h), the same on every kernel.
KERNEL_CS, KERNEL_DS = 0x10, 0x18
USER32_CS, USER_DS, USER_CS = 0x23, 0x2B, 0x33

CODE_PAGE = 0x1000000
# The offset of the case's first byte in a code segment based at CODE_PAGE.
CODE_OFFSET = 0x200
# A 16-bit stack segment's base: SP 0 to 0xffff is the stack window the record holds.
STACK16 = STACK_TOP - 0x10000

# Descriptor type bits 3:1 (bit 0, accessed, Linux has already set).
READ_ONLY, READ_WRITE, DOWN_READ_ONLY, DOWN_READ_WRITE = 0, 1, 2, 3
EXECUTE_ONLY, EXECUTE_READ, CONFORMING, CONFORMING_READ = 4, 5, 6, 7


def descriptor(base, limit, kind, big=1, pages=0, present=1, avl=0):
    """An 8-byte DPL 3 code or data descriptor; `limit` is the 20-bit field."""
    base %= 1 << 32
    access = 0x71 | kind << 1 | present << 7
    return (limit & 0xFFFF | (base & 0xFFFFFF) << 16 | access << 40 | (limit >> 16) << 48 |
            avl << 52 | big << 54 | pages << 55 | (base >> 24) << 56)


def ldt(index, rpl=3):
    """The selector of LDT entry `index`."""
    return index << 3 | 4 | rpl


# What most cases start with. Entries 0 to 3 are fixed, 4 to 7 are the case's own.
# Entry 0 is a segment like any other: selector 7 is not null.
DATA, CODE16, CODE32, STACK = range(4)
CODE16_DESCRIPTOR = descriptor(CODE_PAGE, 0xFFFF, EXECUTE_READ, big=0)
CODE32_DESCRIPTOR = descriptor(CODE_PAGE, 0xFFFF, EXECUTE_READ)
STACK16_DESCRIPTOR = descriptor(STACK16, 0xFFFF, READ_WRITE, big=0)
DATA_DESCRIPTOR = descriptor(SCRATCH, 0xFFFF, READ_WRITE)
STANDARD_LDT = {CODE16: CODE16_DESCRIPTOR, CODE32: CODE32_DESCRIPTOR,
                STACK: STACK16_DESCRIPTOR, DATA: DATA_DESCRIPTOR}

BITS = {16: ldt(CODE16), 32: ldt(CODE32), 64: USER_CS}


def segment_overrides(cs, ss=ldt(STACK), ds=ldt(DATA), es=ldt(DATA), fs=0, gs=0, table=None):
    entries = {**STANDARD_LDT, **(table or {})}
    overrides = {OVERRIDE_MODE: MODE_USER64,
                 OVERRIDE_SELECTORS: cs | ss << 16 | ds << 32 | es << 48}
    if fs or gs:
        overrides[OVERRIDE_FS_GS] = fs | gs << 16
    for index, value in entries.items():
        if value:
            overrides[OVERRIDE_LDT + index] = value
    return overrides


def thinned(cases, rng, most):
    """At most `most` cases of each name, always the same ones for a seed."""
    groups = {}
    for case in cases:
        groups.setdefault(case.name, []).append(case)
    kept = []
    for group in groups.values():
        while len(group) > most:
            group.pop(rng.below(len(group)))
        kept += group
    return kept


class SegmentCases:
    """Collects cases that start in 16-, 32- or 64-bit code with a given LDT and selectors."""

    def __init__(self, seed):
        self.rng = Rng(seed)
        self.cases = []

    def add(self, name, bits, asm, registers=None, flags=ARITH | DF, uncompared=None, **segments):
        """`asm` may use {start}, whose offset in CODE16 and CODE32 is CODE_OFFSET."""
        overrides = segment_overrides(segments.pop("cs", BITS[bits]), **segments)
        stack = 0xFFF0 if segments.get("ss", ldt(STACK)) == ldt(STACK) else STACK_TOP - 0x10
        overrides[RSP] = stack
        overrides.update(registers or {})
        # An interrupt during the case returns with rsp[63:32] cleared or, with a 16-bit stack,
        # holding whatever espfix64 left there.
        overrides[RSP] &= 0xFFFFFFFF
        text = f"{{L}}start:\n.code{bits}\n" + asm.replace("{start}", "{L}start")
        self.cases.append(Case(f"{name}_{bits}", text, self.rng.next(), overrides, flags))
        self.cases[-1].uncompared = uncompared

    def by_name(self):
        order = {}
        for case in self.cases:
            order.setdefault(case.name, len(order))
        return sorted(self.cases, key=lambda case: order[case.name])


# A source that starts with this is recorded but not compared (NOT_COMPARED in segment_state.rs).
NOT_COMPARED = "# not compared: "
STOP_FAULT = 1
STACK_FAULT, PAGE_FAULT = 12, 14


def changed_stack(case):
    """Whether the record of `case` has a change in the stack window."""
    record = case.expected
    changed, at = struct.unpack_from("<H", record, 14)[0], 16
    at += 8 * changed.bit_count() + 8 + 4
    at += 1 + (85 if record[at] else 0)
    vectors = struct.unpack_from("<I", record, at)[0]
    at += 4 + 64 * vectors.bit_count()
    at += 1 + 8 * record[at].bit_count()
    regions = record[at]
    at += 1
    for _ in range(regions):
        base, _length, _hash, runs = struct.unpack_from("<QIQI", record, at)
        at += 24
        if base != SCRATCH and base < STACK_TOP and runs:
            return True
        for _ in range(0 if runs == 0xFFFFFFFF else runs):
            at += 6 + struct.unpack_from("<H", record, at + 4)[0]
    return False


def mark_uncompared(cases):
    """Puts the reason in the source of the cases in which the host did what only this processor is
    known to do. Called on recorded cases: some of it shows only in the record."""
    for case in cases:
        reason = case.uncompared
        faulted = case.expected[0] == STOP_FAULT
        stack = faulted and case.expected[1] in (STACK_FAULT, PAGE_FAULT)
        if stack and "popa" in case.asm:
            reason = "a popa that faults part way has loaded some registers"
        elif faulted and case.name.startswith("transfer_call") and changed_stack(case):
            reason = "a far call that faults has pushed something"
        elif faulted and ("fbstp" in case.asm or "fstp tbyte" in case.asm):
            reason = "a store of ten bytes whose last cannot be stored has stored the first eight"
        if reason:
            case.source = f"{NOT_COMPARED}{reason}\n{case.asm}"
