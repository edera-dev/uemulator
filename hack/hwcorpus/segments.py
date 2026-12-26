"""Protected-mode segmentation from user mode: 16-, 32- and 64-bit code with an LDT of the case's
own (segments.h). Limits, segment types, loads of every segment register, far transfers, and the
stack and branch instructions whose width a descriptor decides."""

from hwcorpus import ARITH, DF, SCRATCH, STACK_TOP
from segment_state import (
    CODE16, CODE32, CODE_OFFSET, CODE_PAGE, CONFORMING, CONFORMING_READ, DATA, DOWN_READ_ONLY,
    DOWN_READ_WRITE, EXECUTE_ONLY, EXECUTE_READ, KERNEL_CS, KERNEL_DS, RAX, RBP, RBX, RCX, RDI,
    RDX, READ_ONLY, READ_WRITE, RSI, RSP, STACK, STACK16, USER32_CS, USER_CS, USER_DS, SegmentCases, thinned,
    descriptor, ldt)

COMMITTED_SEED = 0x5E60
COMMITTED_MOST = 16
# The case's own LDT entries.
A, B, C, D = 4, 5, 6, 7
CODE_BASE = CODE_PAGE + CODE_OFFSET
LOW_HALF = 0xFFFF
STACK_FILL = 0xABCD0000  # a high half of ESP that a 16-bit stack must keep

# (size, load, store, needs 32-bit registers for nothing else) by the address in {m}
ACCESSES = [
    (1, "mov al, byte ptr {m}", "mov byte ptr {m}, al"),
    (2, "mov ax, word ptr {m}", "mov word ptr {m}, ax"),
    (4, "mov eax, dword ptr {m}", "mov dword ptr {m}, eax"),
    (4, "fld dword ptr {m}", "fst dword ptr {m}"),
    (8, "movq mm1, qword ptr {m}", "movq qword ptr {m}, mm1"),
    (8, "movlps xmm1, qword ptr {m}", "movlps qword ptr {m}, xmm1"),
    (10, "fld tbyte ptr {m}", "fstp tbyte ptr {m}"),
    (16, "movups xmm1, xmmword ptr {m}", "movups xmmword ptr {m}, xmm1"),
    (32, "vmovups ymm1, ymmword ptr {m}", "vmovups ymmword ptr {m}, ymm1"),
    (64, "vmovups zmm1, zmmword ptr {m}", "vmovups zmmword ptr {m}, zmm1"),
]


# Reasons for not comparing a case: what the recorder's processor did there is not what every one
# has to do (docs/plans/52-formal-corpus.md).
SELECTOR_SLOT = "a 32-bit push or pop of a selector touches only the word here"
FINAL_SP = "only Intel documents that enter checks the final stack pointer"
FRAME_BORROW = "whether the push of enter borrows from the high half of ESP is not documented"
UNSELECTED = "whether bytes the mask leaves out are checked against the limit is up to the processor"
CALL_TO_LONG = "whether a far call into 64-bit code pushes with the old stack's base is not documented"


def segment_of(name, selector):
    """The `SegmentCases.add` arguments that put `selector` in segment register `name`."""
    return {name: selector}


def limit_cases(c):
    """The last and the first bytes an access may touch, for every size, type and register."""
    page = 0x1000
    # (name, descriptor, offsets the segment ends (or, expand-down, starts) at)
    segments = [
        ("bytes", descriptor(SCRATCH, 0x7FF, READ_WRITE), 0x7FF, "last"),
        ("pages", descriptor(SCRATCH + 0x100, 1, READ_WRITE, pages=1), 2 * page - 1, "last"),
        ("small", descriptor(SCRATCH, 0xFFF, READ_WRITE, big=0), 0xFFF, "last"),
        ("down16", descriptor(SCRATCH, 0x7FF, DOWN_READ_WRITE, big=0), 0x7FF, "first"),
        ("down16", descriptor(SCRATCH, 0x7FF, DOWN_READ_WRITE, big=0), 0xFFFF, "last"),
        ("down32", descriptor(SCRATCH, 0x7FF, DOWN_READ_WRITE), 0x7FF, "first"),
        ("down_pages", descriptor(SCRATCH, 1, DOWN_READ_WRITE, pages=1), 2 * page - 1, "first"),
        ("full16", descriptor(SCRATCH, 0xFFFF, READ_WRITE, big=0), 0xFFFF, "last"),
    ]
    for name, entry, edge, side in segments:
        for size, load, store in ACCESSES:
            if side == "last":
                offsets = {edge + 1 - size, edge + 2 - size, edge, edge + 1}
            else:
                offsets = {edge + 1, edge, edge + 1 - size}
            for offset in sorted(offsets):
                for text in (load, store):
                    for bits in (16, 32):
                        if bits == 16 and offset > LOW_HALF:
                            continue
                        memory = "[bx]" if bits == 16 else "[ebx]"
                        c.add(f"limit_{name}", bits, text.replace("{m}", memory), {RBX: offset},
                              ds=ldt(A), table={A: entry})
    # The same edge through each register, by override and by the default of a base register.
    entry = descriptor(SCRATCH + 0x40, 0x3FF, READ_WRITE)
    for size, load, store in ACCESSES[:3] + ACCESSES[7:8]:
        for register in ("ds", "es", "fs", "gs", "ss"):
            for offset in (0x400 - size, 0x401 - size):
                for bits in (16, 32):
                    memory = f"{register}:[{'bx' if bits == 16 else 'ebx'}]"
                    for text in (load, store):
                        c.add(f"limit_{register}", bits, text.replace("{m}", memory),
                              {RBX: offset, RSP: 0x80},
                              **segment_of(register, ldt(A)), table={A: entry})
        for offset in (0x400 - size, 0x401 - size):
            for bits, memory in ((16, "[bp]"), (16, "[bp+si]"), (16, "[bp+di+4]"), (16, "[esp+ebx]"),
                                 (16, "ds:[bp]"), (32, "[ebp]"), (32, "[esp+ebx]"), (32, "[ebp+esi]"),
                                 (32, "[esi+ebp]"), (32, "[ebx+ebp*1]"), (32, "[bp+di]"),
                                 (32, "ds:[ebp]")):
                bases = {RBP: offset, RSI: 0, RDI: 0, RBX: 0}
                if "di+4" in memory:
                    bases[RDI] = 0xFFFC
                if "esp" in memory:
                    bases.update({RSP: 0x100, RBX: offset - 0x100})
                selector = {"ds": ldt(A)} if memory.startswith("ds") else {}
                c.add("limit_default_segment", bits, load.replace("{m}", memory),
                      {RSP: 0x80, **bases}, ss=ldt(A), table={A: entry}, **selector)
    # Instructions whose operand is not one plain access.
    for text, size in (
            ("add dword ptr {m}, ecx", 4), ("lock add dword ptr {m}, ecx", 4),
            ("xchg word ptr {m}, cx", 2), ("lock cmpxchg8b qword ptr {m}", 8),
            ("bts dword ptr {m}, 3", 4), ("shld dword ptr {m}, ecx, 5", 4),
            ("push dword ptr {m}", 4), ("pop dword ptr {m}", 4), ("push word ptr {m}", 2),
            ("bound eax, {m}", 8), ("bound ax, {m}", 4),
            ("les eax, fword ptr {m}", 6), ("lfs ax, dword ptr {m}", 4),
            ("fldcw word ptr {m}", 2), ("fnstcw word ptr {m}", 2), ("fild qword ptr {m}", 8),
            ("fistp word ptr {m}", 2), ("fbld tbyte ptr {m}", 10), ("fbstp tbyte ptr {m}", 10),
            ("ldmxcsr dword ptr {m}", 4), ("stmxcsr dword ptr {m}", 4),
            ("addps xmm1, xmmword ptr {m}", 16), ("addss xmm1, dword ptr {m}", 4),
            ("paddb mm1, qword ptr {m}", 8), ("cvtsi2sd xmm1, dword ptr {m}", 4),
            ("pextrw word ptr {m}, xmm1, 1", 2), ("movnti dword ptr {m}, ecx", 4),
            ("vaddps ymm1, ymm2, ymmword ptr {m}", 32), ("vpaddd zmm1, zmm2, zmmword ptr {m}", 64),
            ("vpbroadcastd zmm1, dword ptr {m}", 4), ("vaddps zmm1, zmm2, dword ptr {m}{1to16}", 4),
            ("vmovdqu8 zmm1 {k1}, zmmword ptr {m}", 64), ("vmovdqu8 zmmword ptr {m} {k1}, zmm1", 64),
            ("vpmovdb xmmword ptr {m}, zmm1", 16), ("vextracti128 xmmword ptr {m}, ymm1, 1", 16),
            ("movbe eax, dword ptr {m}", 4), ("crc32 eax, dword ptr {m}", 4),
            ("jmp word ptr {m}", 2), ("jmp dword ptr {m}", 4),
            ("clflush byte ptr {m}", 1), ("prefetcht0 byte ptr {m}", 1), ("sete byte ptr {m}", 1),
            ("vmaskmovps ymm1, ymm2, ymmword ptr {m}", 32)):
        for bits, memory in ((16, "[bx]"), (32, "[ebx]")):
            # aligned to what the instruction asks, and one element past the end
            for offset in (0x400 - size, 0x400 - size + (16 if size >= 16 else 1)):
                if text.startswith("jmp") and offset == 0x400 - size:
                    continue
                if text.startswith(("les", "lfs")) and offset == 0x400 - size:
                    continue
                flags = (ARITH | DF) & ~0x810 if text.startswith("shld") else ARITH | DF
                c.add(f"limit_operand_{text.split()[1] if text.startswith('lock') else text.split()[0]}",
                      bits, text.replace("{m}", memory), {RBX: offset}, flags, ds=ldt(A),
                      table={A: descriptor(SCRATCH, 0x3FF, READ_WRITE)})
    # Flat 32-bit code with one segment that is not, which the aarch64 and WebAssembly JITs compile.
    flat = {"cs": USER32_CS, "ss": USER_DS, "ds": USER_DS, "es": USER_DS}
    small = descriptor(SCRATCH + 0x40, 0x3FF, READ_WRITE)
    read_only = descriptor(SCRATCH + 0x40, 0x3FF, READ_ONLY)
    for register in ("fs", "gs"):
        operand = f"{register}:[ebx]"
        for size, load, store in ACCESSES + [
                (4, "add ecx, dword ptr {m}", "add dword ptr {m}, ecx"),
                (4, "cvtsi2sd xmm1, dword ptr {m}", "lock xadd dword ptr {m}, ecx"),
                (16, "paddd xmm1, xmmword ptr {m}", "movntps xmmword ptr {m}, xmm1"),
                (2, "movzx ecx, word ptr {m}", "movd dword ptr {m}, xmm1")]:
            for offset in (0x400 - size, 0x401 - size, 0x400):
                for text in (load, store):
                    c.add(f"limit_flat_{register}", 32, text.replace("{m}", operand), {RBX: offset},
                          table={A: small}, **flat, **{register: ldt(A)})
            c.add(f"limit_flat_{register}_write", 32, store.replace("{m}", operand), {RBX: 0x40},
                  table={A: read_only}, **flat, **{register: ldt(A)})
    # 64-bit code ignores limits, types and the bases of all but fs and gs.
    for register in ("ds", "es", "fs", "gs", "ss"):
        for text in (f"mov eax, dword ptr {register}:[rbx]", f"mov dword ptr {register}:[rbx], eax"):
            for kind in (READ_WRITE, READ_ONLY) if register != "ss" else (READ_WRITE,):
                base = 0x100
                c.add("limit_long_mode", 64, text, {RBX: SCRATCH + 0x5000}, ss=USER_DS,
                      **({} if register == "ss" else {register: ldt(A)}),
                      table={A: descriptor(base, 0x10, kind)})


def wrap_cases(c):
    """Offsets that wrap at 64 KiB or 4 GiB, and linear addresses that wrap at 4 GiB."""
    for registers, memory in (({RBX: 0xFFF0, RSI: 0x20}, "[bx+si]"),
                              ({RBX: 0x9000, RDI: 0x8000}, "[bx+di-0x20]"),
                              ({RSI: 0xFFFF}, "[si+1]"), ({RDI: 0}, "[di-0x10]"),
                              ({RBX: 0x12340008}, "[bx]"), ({RBX: 0x8000}, "[bx+0x7ffc]")):
        for bits in (16, 32):
            for text in ("mov eax, dword ptr {m}", "mov word ptr {m}, cx"):
                c.add("wrap_address16", bits, text.replace("{m}", memory), registers)
    big = descriptor(SCRATCH, 0xFFFFF, READ_WRITE, pages=1)
    for offset in (0xFFFD, 0xFFFE, 0xFFFF):
        # no wrap inside an operand: the segment goes on past 64 KiB
        for bits in (16, 32):
            for text in ("mov eax, dword ptr [bx]", "mov dword ptr [bx], eax",
                         "movups xmm1, xmmword ptr [bx]"):
                c.add("wrap_inside_operand", bits, text, {RBX: offset}, ds=ldt(A), table={A: big})
    for registers, memory in (({RBX: 0xFFFFFFF0, RSI: 0x20}, "[ebx+esi]"),
                              ({RBX: 0x10, RSI: 0x40000010}, "[ebx+esi*4]"),
                              ({RBX: 0x20}, "[ebx-0x10]"),
                              ({RBX: 0x80000000, RSI: 0x40000004}, "[ebx+esi*2+8]")):
        for bits in (16, 32):
            for text in ("mov eax, dword ptr {m}", "mov word ptr {m}, cx"):
                c.add("wrap_address32", bits, text.replace("{m}", memory), registers, ds=ldt(A),
                      table={A: big})
    for base in (0xFFFFF000, 0x80000000, SCRATCH + 0x1000):
        high = descriptor(base, 0xFFFFF, READ_WRITE, pages=1)
        for size, load, store in ACCESSES:
            for bits in (16, 32):
                for text in (load, store):
                    c.add("wrap_linear", bits, text.replace("{m}", "[ebx]"),
                          {RBX: (SCRATCH + 0x3010 - base) % (1 << 32)}, ds=ldt(A), table={A: high})
    # The 4 GiB edge of a segment with a smaller limit is not the implementation-specific one.
    for offset in (0xFFFFFFFC, 0xFFFFFFFD, 0xFFFFFFFF):
        c.add("wrap_past_limit", 32, "mov eax, dword ptr [ebx]", {RBX: offset})
    # fs and gs bases in 64-bit code: 64-bit addition, 32-bit address size before it.
    for register in ("fs", "gs"):
        for memory, value in (("[rbx]", 0x1000), ("[ebx]", 0xF00001000), ("[rbx]", -0x1000)):
            c.add("wrap_long_mode", 64, f"mov rax, qword ptr {register}:{memory}", {RBX: value},
                  ss=USER_DS, **{register: ldt(A)},
                  table={A: descriptor(SCRATCH + 0x2000, 0xFFFFF, READ_WRITE, pages=1)})


# Every kind of descriptor Linux allows in an LDT.
KINDS = [
    ("read_only", descriptor(SCRATCH, 0xFFF, READ_ONLY)),
    ("read_write", descriptor(SCRATCH + 0x100, 0xFFF, READ_WRITE)),
    ("down_read_only", descriptor(SCRATCH, 0xFF, DOWN_READ_ONLY)),
    ("down_read_write", descriptor(SCRATCH, 0xFF, DOWN_READ_WRITE, big=0)),
    ("execute_only", descriptor(CODE_PAGE, 0xFFFF, EXECUTE_ONLY)),
    ("execute_read", descriptor(CODE_PAGE, 0xFFFF, EXECUTE_READ, big=0)),
    ("absent_read_write", descriptor(SCRATCH, 0xFFF, READ_WRITE, present=0)),
    ("absent_read_only", descriptor(SCRATCH, 0x12345, READ_ONLY, present=0, avl=1)),
    ("absent_down", descriptor(SCRATCH, 0xFFF, DOWN_READ_WRITE, present=0)),
    ("absent_execute_only", descriptor(CODE_PAGE, 0xFFFF, EXECUTE_ONLY, present=0)),
    ("absent_execute_read", descriptor(CODE_PAGE, 0xFFFF, EXECUTE_READ, present=0)),
    ("absent_conforming", descriptor(CODE_PAGE, 0xFFFF, CONFORMING, present=0)),
    ("absent_conforming_read", descriptor(CODE_PAGE, 0xFFFF, CONFORMING_READ, present=0)),
    ("empty", 0),
]
# (name, selector, table)
NULL_SELECTORS = [(f"null{rpl}", rpl, {}) for rpl in range(4)]
OTHER_SELECTORS = [
    ("kernel_code", KERNEL_CS, {}), ("kernel_code_rpl3", KERNEL_CS | 3, {}),
    ("kernel_data", KERNEL_DS, {}), ("kernel_data_rpl3", KERNEL_DS | 3, {}),
    ("user_code", USER_CS, {}), ("user32_code", USER32_CS, {}), ("user_data", USER_DS, {}),
    ("user_data_rpl0", USER_DS & ~3, {}),
    ("system", 0x43, {}), ("empty_gdt", 0x63, {}),
    ("past_gdt", 0x83, {}), ("past_ldt", 0x47, {}), ("far_past_gdt", 0xFFFB, {}),
    ("far_past_ldt", 0xFFFF, {}),
]


def all_selectors():
    yield from NULL_SELECTORS
    for name, entry in KINDS:
        for rpl in (0, 3) if name in ("read_write", "read_only", "execute_read") else (3,):
            yield f"{name}_rpl{rpl}", ldt(A, rpl), {A: entry}
    # entry 0 of the LDT is not a null selector
    yield "ldt_entry_0", ldt(0, 0), {}
    yield from OTHER_SELECTORS


def load_cases(c):
    """Loads of every segment register from every selector, and what a failed one leaves."""
    pointer = SCRATCH + 0x800
    for _name, selector, table in all_selectors():
        for bits in (16, 32, 64):
            stack = {"ss": USER_DS} if bits == 64 else {}
            address = "rbx" if bits == 64 else "ebx"
            for register in ("ds", "es", "ss", "fs", "gs"):
                if register == "ds" and bits != 64:
                    # read through it, so a loaded base and a null segment both show
                    after = "mov edx, dword ptr [0x10]"
                elif bits == 64 and register != "fs" and register != "gs":
                    after = "nop"
                else:
                    after = f"mov edx, dword ptr {register}:[0x10]"
                if bits == 64 and register in ("fs", "gs"):
                    after = "nop"  # a null base would read the recorder's page 0
                # The read back says which null selector it was: the fault that ends the case loses it.
                c.add(f"load_mov_{register}", bits, f"mov {register}, eax\nmov ecx, {register}\n{after}",
                      {RAX: selector},
                      table=table, fs=ldt(DATA), gs=USER_DS, **stack)
                if bits != 64 or register in ("fs", "gs"):
                    c.add(f"load_pop_{register}", bits,
                          f"push {'rax' if bits == 64 else 'eax' if bits == 32 else 'ax'}\n"
                          f"pop {register}\nnop", {RAX: selector}, table=table, fs=ldt(DATA),
                          gs=USER_DS, **stack)
                    if bits == 64:
                        size = "eax, fword"
                    else:
                        size = c.rng.choice(["eax, fword", "ax, dword"])
                    store = 4 if "fword" in size else 2
                    c.add(f"load_far_pointer_{register}", bits,
                          f"mov dword ptr es:[{address}], 0x89abcdef\n"
                          f"mov word ptr es:[{address} + {store}], ax\nl{register} {size} ptr es:[{address}]\n"
                          "nop", {RAX: selector, RBX: pointer}, es=USER_DS, table=table, fs=ldt(DATA),
                          gs=USER_DS, **stack)
    # A null or loaded segment used afterwards; type checks on reads and writes.
    for name, entry in KINDS[:6]:
        for register in ("ds", "es", "fs", "gs"):
            if name == "execute_only":
                continue
            for bits in (16, 32):
                for text in (f"mov eax, dword ptr {register}:[0x40]",
                             f"mov dword ptr {register}:[0x40], eax",
                             f"add word ptr {register}:[0x100], ax",
                             f"movups xmmword ptr {register}:[0x100], xmm1",
                             f"fnstcw word ptr {register}:[0x100]"):
                    c.add("type_check", bits, text, table={A: entry}, **{register: ldt(A)})
    for bits in (16, 32):
        for kind in (EXECUTE_ONLY, EXECUTE_READ):
            entry = descriptor(CODE_PAGE, 0xFFFF, kind, big=int(bits == 32))
            for text in ("mov eax, dword ptr cs:[{start}_offset]", "mov dword ptr cs:[{start}_offset], eax",
                         "lock inc byte ptr cs:[{start}_offset]", "movups xmm1, xmmword ptr cs:[{start}_offset]"):
                c.add("type_check_cs", bits, text.replace("{start}_offset", str(CODE_OFFSET)),
                      cs=ldt(A), table={A: entry})
    for register in ("ds", "es", "fs", "gs"):
        for bits in (16, 32):
            for text in (f"mov eax, dword ptr {register}:[0x40]", f"mov byte ptr {register}:[0x40], al",
                         f"fld qword ptr {register}:[0x40]", f"movaps xmm1, xmmword ptr {register}:[0x41]",
                         f"prefetcht0 byte ptr {register}:[0x40]", f"clflush byte ptr {register}:[0x40]",
                         f"lea eax, {register}:[0x40]"):
                c.add("null_segment_use", bits, text, **{register: 0})


def rights_cases(c):
    """lar, lsl, verr and verw: ZF and the destination for every selector."""
    for _name, selector, table in all_selectors():
        for bits in (16, 32, 64):
            stack = {"ss": USER_DS} if bits == 64 else {}
            widths = (("dx", "ax"), ("edx", "eax")) + ((("rdx", "eax"),) if bits == 64 else ())
            for instruction in ("lar", "lsl"):
                for destination, source in widths:
                    c.add(f"rights_{instruction}", bits, f"{instruction} {destination}, {source}",
                          {RAX: selector | 0x5A5A0000}, table=table, **stack)
            for instruction in ("verr", "verw"):
                c.add(f"rights_{instruction}", bits, f"{instruction} ax", {RAX: selector},
                      table=table, **stack)
    # limits by granularity
    for limit, pages in ((0, 0), (0xFFFFF, 0), (0, 1), (0x12345, 1), (0xFFFFF, 1)):
        for kind in (READ_WRITE, DOWN_READ_WRITE):
            for bits in (16, 32, 64):
                for destination, source in (("dx", "ax"), ("edx", "eax")):
                    c.add("rights_lsl", bits, f"lsl {destination}, {source}", {RAX: ldt(A)},
                          table={A: descriptor(SCRATCH, limit, kind, pages=pages, avl=1)},
                          **({"ss": USER_DS} if bits == 64 else {}))
    # memory operands are words; the selector's address obeys the limit
    for instruction in ("lar edx,", "lsl dx,", "verr", "verw"):
        for bits, memory in ((16, "[bx]"), (32, "[ebx]")):
            for offset in (0x3FE, 0x3FF):
                c.add(f"rights_{instruction.split()[0]}", bits,
                      f"mov word ptr es:[0x3fe], {ldt(A)}\n{instruction} word ptr {memory}",
                      {RBX: offset}, ds=ldt(A), table={A: descriptor(SCRATCH, 0x3FF, READ_WRITE)})
    # arpl changes RPL and ZF only
    for bits in (16, 32):
        for destination in range(4):
            for source in range(4):
                c.add("rights_arpl", bits, "arpl ax, cx",
                      {RAX: 0x1230 | destination, RCX: 0xABC0 | source})
        c.add("rights_arpl", bits, "arpl word ptr [0x3ff], cx", ds=ldt(A),
              table={A: descriptor(SCRATCH, 0x3FF, READ_WRITE)})


def transfer_targets():
    """(name, selector, offset adjustment, table): code segments that work, and that do not."""
    for name, selector in (("code16", ldt(CODE16)), ("code32", ldt(CODE32)), ("long", USER_CS),
                           ("flat32", USER32_CS)):
        yield name, selector, 0, {}
    yield "rpl0", ldt(CODE16, 0), 0, {}
    yield "rpl1_long", USER_CS & ~3 | 1, 0, {}
    yield "execute_only", ldt(A), 0, {A: descriptor(CODE_PAGE, 0xFFFF, EXECUTE_ONLY)}
    yield "limit_over", ldt(A), 0, {A: descriptor(CODE_PAGE, 0x20F, EXECUTE_READ)}
    yield "based", ldt(A), -0x100, {A: descriptor(CODE_PAGE + 0x100, 0xFFF, EXECUTE_READ, big=0)}
    yield "high_base", ldt(A), 0x2000000, {
        A: descriptor(CODE_PAGE - 0x2000000, 0xFFFFF, EXECUTE_READ, pages=1)}
    for name, entry in KINDS:
        if name not in ("execute_only", "execute_read"):
            yield name, ldt(A), 0, {A: entry}
    for name, selector, table in NULL_SELECTORS + OTHER_SELECTORS:
        if name not in ("user_code", "user32_code"):
            yield name, selector, 0, table


# Where a transfer case puts what it goes to, from the start of its code.
THERE = 0x50


def target_offset(selector, adjustment):
    """The offset of THERE in the segment `selector` names."""
    flat = not selector & 4
    return (CODE_PAGE if flat else 0) + CODE_OFFSET + adjustment + THERE


# After a transfer: what the new mode makes of these bytes says which one it is (in 16-bit code
# `b8` takes two bytes, so the third is an instruction, `inc ax`; 48 is REX.W in 64-bit code).
ARRIVED = f"hlt\n.org {{L}}start + {THERE}\n.byte 0xb8, 0x11, 0x22, 0x40, 0x48, 0x89, 0xe2, 0x90\nhlt"


def transfer_cases(c):
    """Far jumps, calls, returns and iret at every operand size, to every selector."""
    stack64 = {"ss": USER_DS}
    for name, selector, adjustment, table in transfer_targets():
        offset = target_offset(selector, adjustment)
        for bits in (16, 32, 64):
            stack = stack64 if bits == 64 else {}
            for size in (2, 4):
                data = ".long" if size == 4 else ".short"
                fits = offset & (0xFFFF if size == 2 else 0xFFFFFFFF)
                far = "fword" if size == 4 else "dword"
                prefix = ".byte 0x66\n" if (bits == 16) == (size == 4) else ""
                for operation, opcode in (("jmp", 0xEA), ("call", 0x9A)):
                    to_long = CALL_TO_LONG if operation == "call" and bits != 64 and \
                        selector & ~3 == USER_CS & ~3 else None
                    if bits != 64:
                        c.add(f"transfer_{operation}_pointer", bits,
                              f"{prefix}.byte {opcode:#x}\n{data} {fits}\n.short {selector}\n{ARRIVED}",
                              table=table, uncompared=to_long, **stack)
                    # through memory in scratch, where the case writes the pointer
                    es = {"es": USER_DS}
                    base = "rbx" if bits == 64 else "ebx"
                    c.add(f"transfer_{operation}_memory", bits,
                          f"mov dword ptr es:[{base}], {fits}\n"
                          f"mov word ptr es:[{base} + {size}], {selector}\n"
                          f"{operation} {far} ptr es:[{base}]\n{ARRIVED}",
                          {RBX: SCRATCH + 0x100}, table=table, uncompared=to_long, **es, **stack)
            # retf and iret at each operand size, from a frame the case pushes
            sizes = {16: (2, 4), 32: (2, 4), 64: (2, 4, 8)}[bits]
            for size in sizes:
                sp = {16: "esp", 32: "esp", 64: "rsp"}[bits]
                memory = "word" if size == 2 else "dword"
                mask = 0xFFFF if size == 2 else 0xFFFFFFFF
                prefix = {2: "" if bits == 16 else ".byte 0x66\n",
                          4: ".byte 0x66\n" if bits == 16 else "", 8: ".byte 0x48\n"}[size]
                frame = (f"mov {memory} ptr ss:[{sp}], {offset & mask}\n"
                         f"mov {memory} ptr ss:[{sp} + {size}], {selector}\n")
                start = {RSP: STACK_TOP - 0x40 if bits == 64 else 0xFFC0}
                for opcode in (".byte 0xcb", ".byte 0xca\n.short 8"):
                    c.add("transfer_retf", bits, f"{frame}{prefix}{opcode}\n{ARRIVED}", start,
                          table=table, **stack)
                flags = f"mov {memory} ptr ss:[{sp} + {2 * size}], 0x4d7\n"
                pop_stack = ""
                if bits == 64:
                    pop_stack = (f"mov {memory} ptr ss:[{sp} + {3 * size}], 0x5678\n"
                                 f"mov {memory} ptr ss:[{sp} + {4 * size}], {USER_DS}\n")
                c.add("transfer_iret", bits, f"{frame}{flags}{pop_stack}{prefix}.byte 0xcf\n{ARRIVED}",
                      start, table=table, **stack)

    # iret in 64-bit code always pops the stack, whose segment is checked like a load of SS.
    for name, selector, table in all_selectors():
        for size in (4, 8):
            for cs in (USER_CS, ldt(CODE32), ldt(CODE16)):
                offset = target_offset(cs, 0)
                memory = "dword"
                prefix = ".byte 0x48\n" if size == 8 else ""
                c.add("transfer_iret_stack", 64,
                      f"mov {memory} ptr [rsp], {offset}\nmov {memory} ptr [rsp + {size}], {cs}\n"
                      f"mov {memory} ptr [rsp + {2 * size}], 0x8d7\n"
                      f"mov {memory} ptr [rsp + {3 * size}], 0x12345678\n"
                      f"mov {memory} ptr [rsp + {4 * size}], {selector}\n{prefix}.byte 0xcf\n{ARRIVED}",
                      {RSP: STACK_TOP - 0x40}, ss=USER_DS, table=table)

    # What is left when a transfer cannot use its stack: nothing, or the first of two pushes.
    small = descriptor(STACK16, 0xFFF, READ_WRITE, big=0)
    down = descriptor(STACK16, 0xFFF, DOWN_READ_WRITE, big=0)
    for bits in (16, 32):
        for table, pointers in (({}, (0, 1, 2, 3, 4, 5, 6, 7, 8)),
                                ({A: small}, (0x1000, 0x1001, 0x1002, 0x1004, 0x1006, 0)),
                                ({A: down}, (0x1000, 0x1002, 0x1004, 0x1008, 0x100A, 0))):
            for pointer in pointers:
                for size in (2, 4):
                    prefix = ".byte 0x66\n" if (bits == 16) == (size == 4) else ""
                    data = ".long" if size == 4 else ".short"
                    ss = {"ss": ldt(A)} if table else {}
                    offset = target_offset(ldt(CODE16), 0)
                    c.add("transfer_call_stack", bits,
                          f"{prefix}.byte 0x9a\n{data} {offset}\n.short {ldt(CODE16)}\n{ARRIVED}",
                          {RSP: STACK_FILL | pointer}, table=table, **ss)
                    for opcode, words in ((0xCB, 2), (0xCF, 3)):
                        at = 0x10000 - words * size + pointer if not table else pointer
                        if table and A in table and table[A] == small:
                            at = 0x1000 - words * size + (pointer & 7)
                        frame = "".join(
                            f"mov {'word' if size == 2 else 'dword'} ptr es:[esi + {n * size}], {value}\n"
                            for n, value in enumerate((offset, ldt(CODE16), 0xD7)[:words]))
                        c.add("transfer_return_stack", bits,
                              f"{frame}{prefix}.byte {opcode:#x}\n{ARRIVED}",
                              {RSP: STACK_FILL | at & 0xFFFF,
                               RSI: STACK16 + (at & 0xFFFF)},
                              uncompared=SELECTOR_SLOT if size == 4 and any(
                                  (at & 0xFFFF) + 6 <= end < (at & 0xFFFF) + 8
                                  for end in ((0x1000,) if table and table[A] == small else (0x10000,)))
                              else None,
                              es=USER_DS, table=table, **ss)


def base_cases(c):
    """The hidden bases of fs and gs across selector loads and wrfsbase, in 64-bit code."""
    table = {A: descriptor(SCRATCH + 0x1230, 0xFFF, READ_WRITE),
             B: descriptor(0xFFFFF000, 0xFFF, READ_WRITE),
             C: descriptor(SCRATCH, 0xFFF, READ_WRITE, present=0)}
    for register in ("fs", "gs"):
        for first in (0, 3, ldt(A), USER_DS):
            for second in (0, 1, 3, ldt(A), ldt(B), ldt(C), USER_DS, KERNEL_DS):
                for write in ("", f"wr{register}base rcx\n"):
                    c.add(f"base_{register}", 64,
                          f"mov {register}, edx\n{write}mov {register}, eax\nrd{register}base rsi\n"
                          f"rd{register}base edi",
                          {RDX: first, RAX: second, RCX: 0x7FFF12345678}, ss=USER_DS, table=table)
        for prefix in ("", "data16 "):
            c.add(f"base_{register}", 64, f"push rax\n{prefix}pop {register}\n{prefix}push {register}",
                  {RAX: ldt(A)}, ss=USER_DS, table=table)
        # compatibility mode has no wrfsbase; it uses the base 64-bit code left
        for bits in (16, 32):
            c.add(f"base_{register}", bits, f".byte 0xf3, 0x0f, 0xae, {0xd1 if register == 'fs' else 0xd9:#x}",
                  {RCX: SCRATCH})
        c.add(f"base_{register}", 64,
              f"wr{register}base rcx\npush {USER32_CS}\nlea rbx, [rip + {{L}}there]\npush rbx\n"
              f"retfq\n{{L}}there:\n.code32\nmov eax, dword ptr {register}:[0x40]\n"
              f"mov dword ptr {register}:[0x48], eax",
              {RCX: SCRATCH + 0x300}, ss=USER_DS, table=table, ds=USER_DS)


# Stack pointers around both ends of a 16-bit stack.
POINTERS = (0xFFF0, 0x100, 0, 1, 2, 3, 4, 6, 7, 8, 0xFFFF, 0xFFFE, 0xFFFD, 0xFFFC, 0xFFF9)


def enter_reason(pointer, width, level, size, big, lowest=0):
    """Why an enter at SP = `pointer` is not compared, if it is not: `width` is a slot's, `lowest`
    the first offset of the stack segment."""
    level %= 32
    last = pointer - width * (1 + level)
    if last >= lowest > last - size and (big or lowest):
        return FINAL_SP
    if width == 4 and not big and pointer < width:
        return FRAME_BORROW
    return None


def stack_cases(c):
    """Every stack instruction on 16-bit stacks from both code sizes, and on 32-bit ones."""
    pushes = ["push ax", "push eax", "push sp", "push esp", "push 0x1234", ".byte 0x66\npush 0x1234",
              "push -2", "push word ptr [0x20]", "push dword ptr [0x20]", "pushf", ".byte 0x66\npushf",
              "push cs", "push ss", "push ds", "push es", "push fs", "push gs",
              ".byte 0x66\npush cs", ".byte 0x66\npush ds", ".byte 0x66\npush fs",
              "pusha", ".byte 0x66\npusha",
              "call {L}there\nnop\n{L}there:\nnop", ".byte 0x66\ncall {L}there\nnop\n{L}there:\nnop"]
    pops = ["pop ax", "pop eax", "pop sp", "pop esp", "pop word ptr [0x20]", "pop dword ptr [0x20]",
            "pop word ptr [esp]", "pop dword ptr [esp + 4]", "popa", ".byte 0x66\npopa",
            "leave", ".byte 0x66\nleave"]
    big_stack = descriptor(STACK16, 0xFFFF, READ_WRITE)
    for bits in (16, 32):
        # a relocation-free 66-prefixed near call needs its own bytes
        for text in pushes + pops:
            if text.startswith(".byte 0x66\ncall"):
                text = ".byte 0x66, 0xe8\n" + (".long 0" if bits == 16 else ".short 0") + "\nnop"
                if bits == 32:
                    # 16-bit operand size: the target is truncated to 16 bits, still inside CODE32
                    pass
            name = "stack_" + ("push" if text in pushes or "0xe8" in text else "pop")
            for big in (0, 1):
                for pointer in POINTERS:
                    if big and pointer in (0xFFFE, 0xFFFC, 3, 7):
                        continue
                    registers = {RSP: pointer if big else STACK_FILL | pointer}
                    if "leave" in text:
                        registers = {RSP: 0x5550, RBP: pointer if big else STACK_FILL | pointer}
                    fill = ""
                    if name == "stack_pop":
                        # something to pop: the window starts zeroed
                        fill = ("mov dword ptr es:[esi], 0x11223344\n"
                                "mov dword ptr es:[esi + 4], 0x55667788\n")
                        registers[RSI] = STACK16 + min(pointer, 0xFFF8)
                    dword_selector = text[-2:] in ("cs", "ds", "es", "fs", "gs", "ss") and \
                        (bits == 32) != text.startswith(".byte")
                    c.add(name, bits, fill + text, registers, es=USER_DS,
                          uncompared=SELECTOR_SLOT if dword_selector and pointer in (1, 2) else None,
                          ss=ldt(A) if big else ldt(STACK), fs=ldt(DATA), table={A: big_stack} if big else {})
        for text in ("ret", "ret 4", ".byte 0x66\nret", ".byte 0x66\nret 0x7ffe"):
            for pointer in (0xFFC0, 0xFFFC, 0xFFFE, 0xFFFF, 0xFFFD):
                wide = (bits == 32) != text.startswith(".byte")
                size = "dword" if wide else "word"
                at = pointer
                c.add("stack_ret", bits,
                      f"mov {size} ptr es:[esi], {CODE_OFFSET + THERE}\n{text}\nhlt\n"
                      f".org {{L}}start + {THERE}\nmov cl, 1", {RSP: STACK_FILL | at, RSI: STACK16 + at}, es=USER_DS)
        # enter: frame sizes, nesting levels, and a frame that ends below the segment
        for level in (0, 1, 2, 3, 31, 32 + 2):
            for prefix in ("", ".byte 0x66\n"):
                for pointer, size, base in ((0xFFF0, 0x20, 0xFFE0), (0x80, 0x10, 0x4000), (4, 0, 0x4000),
                                            (2, 0, 0x4000), (1, 0, 0x4000), (8, 0x10, 0x4000),
                                            (0x40, 0x7FFF, 6), (0, 0xFFF0, 2)):
                    for big in (0, 1):
                        high = 0 if big else STACK_FILL
                        width = 4 if (bits == 32) == (prefix == "") else 2
                        c.add("stack_enter", bits, f"{prefix}.byte 0xc8\n.short {size}\n.byte {level}",
                              {RSP: high | pointer, RBP: high | base},
                              uncompared=enter_reason(pointer, width, level, size, big),
                              ss=ldt(A) if big else ldt(STACK), table={A: big_stack} if big else {})
        # limits of the stack segment itself, both directions
        for entry in (descriptor(STACK16, 0xFF, READ_WRITE, big=0),
                      descriptor(STACK16, 0xFF, DOWN_READ_WRITE, big=0),
                      descriptor(STACK16, 0xFF, DOWN_READ_WRITE),
                      descriptor(STACK16, 0xFF, READ_WRITE)):
            for pointer in (0xFC, 0xFE, 0xFF, 0x100, 0x101, 0x102, 0x104, 0x108, 0x110, 0x120, 0):
                for text in ("push ax", "push eax", "pop ax", "pop eax", "pusha", "popa",
                             "call {L}there\nnop\n{L}there:\nnop", "ret", "enter 8, 0", "enter 8, 2",
                             "leave", "pushf", "push ds", "pop fs"):
                    registers = {RSP: pointer, RBP: pointer}
                    reason = None
                    if text.startswith("enter"):
                        # both expand-down segments start at 0x100
                        reason = enter_reason(pointer, bits // 8, int(text[-1]), 8, entry >> 54 & 1,
                                              0x100 if entry & 1 << 42 else 0)
                    c.add("stack_limit", bits, text, registers, ss=ldt(A), table={A: entry},
                          uncompared=reason)
        # changing SS changes the stack's width at once
        c.add("stack_switch", bits, f"mov cx, {ldt(A)}\nmov ss, cx\npush eax\npush ax",
              {RSP: 0xFFF0}, table={A: big_stack})
        c.add("stack_switch", bits, f"mov cx, {ldt(STACK)}\nmov ss, cx\npush eax\npush ax",
              {RSP: 0xFFF0}, ss=ldt(A), table={A: big_stack})
        c.add("stack_switch", bits, "mov word ptr [0], 0xff00\nmov word ptr [2], " + str(ldt(A)) +
              "\nlss sp, dword ptr [0]\npush eax", {RSP: STACK_FILL | 0xFFF0}, table={A: big_stack})
        c.add("stack_switch", bits, "mov dword ptr [0], 0xff00\nmov word ptr [4], " + str(ldt(A)) +
              "\nlss esp, fword ptr [0]\npush eax", {RSP: STACK_FILL | 0xFFF0}, table={A: big_stack})
    # 64-bit code uses all of rsp whatever SS says.
    for text in ("push rax", "call {L}there\n{L}there:\nnop", "push 5\npop rcx", "enter 16, 1", "pushfq"):
        c.add("stack_long_mode", 64, text, {RSP: STACK_TOP - 0x100, RBP: STACK_TOP - 0x80})
    c.add("stack_long_mode", 64, f"mov eax, {ldt(A)}\nmov ss, eax\npush rax", {RSP: STACK_TOP - 0x100},
          ss=USER_DS, table={A: descriptor(0x1000, 0xF, READ_WRITE, big=0)})


def flag_cases(c):
    """pushf and popf at both operand sizes, on 16-bit stacks, with every flag user code may ask for."""
    settable = 0xFFFF & ~0x100  # TF would trap
    for bits in (16, 32):
        for prefix in ("", ".byte 0x66\n"):
            wide = (bits == 32) == (prefix == "")
            for value in (0, 0xFFFF & settable, 0x4000, 0x3000, 0x200, 0xD5, 0x400, 0x20202, 0x10002):
                if value > 0xFFFF and not wide:
                    continue
                push = f"mov eax, {value}\npush eax" if wide else f"mov ax, {value}\npush ax"
                c.add("flags_popf", bits, f"{push}\n{prefix}popf\n{prefix}pushf")


def branch_cases(c):
    """Near branches in 16- and 32-bit code segments: targets truncated to the operand size, checked
    against the limit before anything is pushed, and code that runs into the end of its segment."""
    # A segment in which the case starts just below 64 KiB: a target that wraps is in an unmapped
    # page, so the page fault's address says where the branch went.
    near_top = 0xFFC0
    top16 = descriptor(CODE_BASE - near_top, 0xFFFF, EXECUTE_READ, big=0)
    top32 = descriptor(CODE_BASE - near_top, 0xFFFF, EXECUTE_READ)
    open16 = descriptor(CODE_BASE - near_top, 0xFFFFF, EXECUTE_READ, big=0, pages=1)
    open32 = descriptor(CODE_BASE - near_top, 0xFFFFF, EXECUTE_READ, pages=1)
    for bits, entries in ((16, (top16, open16)), (32, (top32, open32))):
        for entry in entries:
            for displacement in (0x60, 0x7F, 0x20):
                byte = displacement & 0xFF
                for text in (f".byte 0xeb, {byte}", f".byte 0x74, {byte}", f".byte 0x75, {byte}",
                             f".byte 0xe2, {byte}", f".byte 0xe3, {byte}", f".byte 0x67, 0xe2, {byte}",
                             f".byte 0x67, 0xe3, {byte}", f".byte 0x66, 0xeb, {byte}",
                             f".byte 0x66, 0x75, {byte}", f".byte 0x66, 0xe2, {byte}"):
                    if displacement == 0x20:
                        text += "\n" + ".rept 0x30\nnop\n.endr"
                    c.add("branch_short_wrap", bits, text, {RCX: 0x10000}, cs=ldt(A), table={A: entry},
                          flags=ARITH | DF)
            for displacement in (0x100, 0x7FFF, -0xFFD0, 0x20000):
                for prefix in ("", "0x66, "):
                    wide = (bits == 32) == (prefix == "")
                    value = (f".long {displacement}" if wide else f".short {displacement} & 0xffff")
                    for opcode in ("0xe9", "0xe8", "0x0f, 0x84", "0x0f, 0x85"):
                        c.add("branch_near_wrap", bits, f".byte {prefix}{opcode}\n{value}",
                              cs=ldt(A), table={A: entry})
            for target in (0x20, 0x12345678, 0xFFFF, 0x10000, 0x1FFFF):
                for text in ("jmp ax", "jmp eax", "call ax", "call eax", "push ax\nret",
                             "push eax\n.byte 0x66\nret" if bits == 16 else "push eax\nret"):
                    c.add("branch_indirect_wrap", bits, text, {RAX: target}, cs=ldt(A), table={A: entry})
            # straight-line code across 64 KiB
            for tail in ("nop", "mov ecx, 1", "mov eax, 0x12345678"):
                for pad in (0x3F, 0x3E, 0x3C, 0x40):
                    c.add("branch_fall_off", bits, f".rept {pad}\nnop\n.endr\n{tail}\nmov dx, 7",
                          cs=ldt(A), table={A: entry})
    # A small limit: the branch faults, with rip on it, and pushes nothing.
    for bits in (16, 32):
        entry = descriptor(CODE_PAGE, CODE_OFFSET + 0x1F, EXECUTE_READ, big=int(bits == 32))
        for text in ("jmp {L}far", "call {L}far", "jz {L}far", "jnz {L}far", "loop {L}far", "loope {L}far",
                     "jcxz {L}far", "jecxz {L}far", f"mov ax, {CODE_OFFSET + 0x20}\njmp ax",
                     f"mov eax, {CODE_OFFSET + 0x20}\ncall eax", f"push {CODE_OFFSET + 0x20}\nret",
                     f"push {CODE_OFFSET + 0x20}\nret 6", f"push {CODE_OFFSET + 0x1F}\nret",
                     f"mov eax, {CODE_OFFSET + 0x1F}\ncall eax"):
            for count in (0, 1, 2):
                c.add("branch_limit", bits,
                      f"{text}\nhlt\n.org {{start}} + 0x1f\nnop\n{{L}}far:\nnop", {RCX: count}, cs=ldt(A),
                      table={A: entry})
        for tail in ("mov eax, 0x11223344", "nop", "add al, 1", "movaps xmm1, xmm2"):
            for at in range(0x1A, 0x21):
                c.add("branch_code_limit", bits,
                      f"jmp {{L}}end\n.org {{start}} + {at}\n{{L}}end:\n{tail}\nnop\nnop", cs=ldt(A),
                      table={A: entry})


def string_cases(c):
    """String instructions: SI, DI and CX wrap at the address size, and a limit in the middle."""
    operations = ("movsb", "movsw", "movsd", "stosb", "stosw", "stosd", "lodsb", "lodsw", "lodsd",
                  "cmpsb", "cmpsw", "cmpsd", "scasb", "scasw", "scasd")
    small = descriptor(SCRATCH + 0x4000, 0x3FF, READ_WRITE)
    for bits in (16, 32):
        for text in operations:
            size = {"b": 1, "w": 2, "d": 4}[text[-1]]
            flags = ARITH | DF
            for down in ("", "std\n"):
                for address in ("", ".byte 0x67\n"):
                    address16 = (bits == 16) == (address == "")
                    for prefix in ("", ".byte 0xf3\n", ".byte 0xf2\n"):
                        if prefix == ".byte 0xf2\n" and text[:4] not in ("cmps", "scas"):
                            continue
                        source, destination = ((0xFFFC, 0x1000), (0x1000, 0xFFFC), (0x1000, 0xFFFF),
                                               (0xFFFE, 0xFFF8), (2, 0x2000))[c.rng.below(5)]
                        count = c.rng.choice([5, 0x10003, 0xABCD0000, 9]) if address16 else \
                            c.rng.choice([5, 0, 3])
                        high = 0x7E570000 if address16 else 0
                        registers = {RSI: high | source, RDI: high | destination, RCX: count}
                        c.add(f"string_wrap_{text[:4]}", bits, f"{down}{address}{prefix}{text}", registers,
                              flags)
                    # the limit of either segment stops it part of the way
                    for ds, es in (((ldt(A), ldt(DATA))), ((ldt(DATA), ldt(A)))):
                        edge = 0x400 - 3 * size + c.rng.below(2) * (size > 1) if not down else 2 * size
                        registers = {RSI: edge, RDI: edge, RCX: 6, RAX: 0}
                        repeat = ".byte 0xf3\n"
                        c.add(f"string_limit_{text[:4]}", bits, f"{down}{address}{repeat}{text}",
                              registers, flags, ds=ds, es=es, table={A: small})
        # The source segment can be overridden, the destination's cannot.
        for text in ("movsb", "lodsw", "cmpsd", "stosb", "scasw"):
            for override in (0x2E, 0x36, 0x64, 0x65, 0x26):
                c.add("string_override", bits, f".byte {override:#x}\n{text}", {RSI: 0x40, RDI: 0x80},
                      fs=ldt(A), gs=ldt(A), table={A: small})
        for text in ("xlatb", ".byte 0x67\nxlatb", ".byte 0x64\nxlatb"):
            for base, index in ((0xFFF0, 0xF), (0xFFF0, 0x20), (0x3F0, 0xF), (0x3F0, 0x10)):
                c.add("string_xlat", bits, text, {RBX: base, RAX: index}, fs=ldt(A), table={A: small})
        for text in ("maskmovdqu xmm1, xmm2", "maskmovq mm1, mm2"):
            size = 16 if "dqu" in text else 8
            for offset in (0x400 - size, 0x401 - size):
                c.add("string_maskmov", bits, text, {RDI: offset}, ds=ldt(A), table={A: small},
                      uncompared=UNSELECTED if offset + size > 0x400 else None)


PARTS = [limit_cases, wrap_cases, load_cases, rights_cases, transfer_cases, base_cases, stack_cases,
         flag_cases, branch_cases, string_cases]


def segment_cases(seed=COMMITTED_SEED, most=COMMITTED_MOST, only=None):
    """At most `most` cases of each name; None is for hunt.py, and three times as many."""
    c = SegmentCases(seed)
    for part in PARTS:
        if only is None or part.__name__ == only:
            part(c)
    if most:
        c.cases = thinned(c.cases, c.rng, most)
    return c.by_name(), []


CATEGORIES = {
    "segments": ("Segment limits, types, loads and transfers with an LDT.", segment_cases),
}
