"""Cases around what the manuals leave undefined: every row of undefined_table.py, each under its own
condition, so that a flag undefined only for some counts is compared for the others. The host's value
of an undefined flag or result is in the record all the same; the flags mask and the
OVERRIDE_UNDEFINED_* labels say that it is not architecture."""

from hwcorpus import (ARITH, Case, DF, MODE_COMPAT32, MODE_USER64, OVERRIDE_MODE, OVERRIDE_RFLAGS,
                      OVERRIDE_UNDEFINED_BITS, OVERRIDE_UNDEFINED_REGISTER, Rng, SCRATCH)
import undefined
import undefined_table as table
from categories_misc import FSW_IGNORE_SHIFT
from undefined import IN_32_BIT_CODE, RAX, RBX, RCX, RDX

RSI = 6
AT = SCRATCH + 0x4000
POINTERS = {8: "byte", 16: "word", 32: "dword", 64: "qword"}
COMMITTED_SEED = 0x7401


def immediates(when, bits):
    limit = 64 if bits == 64 else 32
    fits = [n for n in (0, 1, 2, 3, bits - 1, bits, bits + 1, bits + 9, limit - 1, limit + 1, 0x80 | 5)
            if table.CONDITIONS[when](table.Operands(count=n % limit, bits=bits))]
    return list(dict.fromkeys(fits))


def flag_cases(rng, samples):
    """Every form undefined.py measures, and with a memory operand where the instruction has one."""
    for row in table.ROWS:
        for mnemonic in row.mnemonics.split():
            for bits in undefined.FORMS.get(mnemonic, ((), ()))[0]:
                for form in undefined.FORMS[mnemonic][1]:
                    if bits == 8 and mnemonic == "imul" and "{a}" in form:
                        continue
                    if "{i}" in form and mnemonic not in undefined.COUNTED:
                        counts = [rng.below(256)]
                    else:
                        counts = immediates(row.when, bits) if "{i}" in form else [None]
                    for count in counts[:3]:
                        yield from register_and_memory(row, mnemonic, bits, form, count, rng, samples)


def register_and_memory(row, mnemonic, bits, form, count, rng, samples):
    text = undefined.form_code(mnemonic, form, bits, count)
    texts = [(text, None)]
    pointer = f"{POINTERS[bits]} ptr [rsi]"
    a, b, _c = undefined.SIZE_NAMES[bits]
    if not row.result and mnemonic not in IN_32_BIT_CODE and not form.startswith("group"):
        if mnemonic in ("and", "or", "xor", "test", *undefined.COUNTED, "bt", "bts", "btr", "btc"):
            texts.append((text.replace(f" {a},", f" {pointer},", 1), "a"))
        elif mnemonic != "andn" and f", {b}" in text or text.endswith(f" {b}"):
            texts.append((text.replace(b, pointer, 1), "b"))
    for text, in_memory in texts:
        for s in undefined.draw(rng, mnemonic, text, bits, count, row.when, samples):
            yield flag_case(row, mnemonic, text, s, in_memory, rng)


def flag_case(row, mnemonic, text, s, in_memory, rng):
    code32 = mnemonic in IN_32_BIT_CODE
    overrides = {OVERRIDE_MODE: MODE_COMPAT32 if code32 else MODE_USER64,
                 OVERRIDE_RFLAGS: rng.next() & ARITH}
    keep = 2**s.bits - 1
    for register, value in ((RAX, s.a), (RBX, s.b), (RCX, s.c), (RDX, s.d)):
        overrides[register] = rng.next() & ~keep | value
    if code32:
        overrides.update({RAX: s.a, 4: 0x7FF000})
    elif s.bits == 8 and mnemonic in ("div", "idiv"):
        overrides[RAX] = s.d << 8 | s.a
    lines = [".code32"] if code32 else []
    if in_memory:
        overrides[RSI] = AT + rng.below(0x100) * 8
        if mnemonic in ("bt", "bts", "btr", "btc") and text.endswith(undefined.SIZE_NAMES[s.bits][1]):
            overrides[RBX] = rng.below(0x8000) - 0x4000  # a bit string reaches outside its operand
        lines.append(f"mov {POINTERS[s.bits]} ptr [rsi], {undefined.SIZE_NAMES[s.bits][in_memory == 'b']}")
    lines.append(text)
    open_flags = table.mask_of(row.intel, "U") | table.mask_of(row.amd, "U")
    if row.result:
        overrides[OVERRIDE_UNDEFINED_REGISTER] = RAX
        # A 16-bit bswap has no defined operation at all; the others write a 16-bit register.
        whole = s.bits != 16 or mnemonic == "bswap"
        overrides[OVERRIDE_UNDEFINED_BITS] = 2**64 - 1 if whole else 0xFFFF
    return Case(mnemonic, "\n".join(lines), rng.next(), overrides, ARITH & ~open_flags | DF)


# Leave each of C3, C2 and C0 set once: compare equal, unordered, and below.
SET_CODES = ("fldz\nftst\nfstp st(0)", "fld1\nfld dword ptr [rsi + 4]\nfucompp", "fld1\nfchs\nftst\nfstp st(0)")


def code_cases(rng):
    """The x87 instructions that leave condition codes undefined, after each way of setting them."""
    for row in table.X87_ROWS:
        ignored = (table.mask_of(row.intel, "U", table.CODE_ORDER) |
                   table.mask_of(row.amd, "U", table.CODE_ORDER))
        if row.mnemonics.startswith(("fprem", "fsin")):
            continue  # approx.py has them
        for name in row.mnemonics.split():
            if name in ("f2xm1", "fpatan", "fyl2x", "fyl2xp1"):
                continue
            text = undefined.X87_FORMS.get(name, name).replace("[rsp - 64]", "[rsi]")
            for codes in SET_CODES:
                lines = ["mov dword ptr [rsi + 4], 0x7fc00000", codes,
                         "fld qword ptr [rsi + 8]", "fld qword ptr [rsi + 16]", text]
                if name == "fnstenv":
                    # the instruction and operand pointers; the `state` category's reason
                    lines += [f"mov dword ptr [rsi + {n}], 0" for n in (12, 16, 20, 24)]
                overrides = {RSI: AT + rng.below(0x100) * 8, OVERRIDE_MODE: MODE_USER64}
                yield Case("codes_" + name, "\n".join(lines), rng.next(), overrides,
                           ARITH | DF | ignored << FSW_IGNORE_SHIFT)


def cases(seed=COMMITTED_SEED, samples=1):
    rng = Rng(seed)
    return sorted([*flag_cases(rng, samples), *code_cases(rng)], key=lambda case: case.name), []


CATEGORIES = {
    "undefined": ("Flags, condition codes and results the manuals leave undefined, recorded and not "
                  "compared, and what the same instructions do define.", cases),
}
