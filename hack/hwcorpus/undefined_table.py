"""What the manuals leave open, as data: which RFLAGS bits, x87 condition codes and result bits each
instruction leaves undefined, unchanged or defined, by condition. `undefined.py` measures what the
recording host does with each and checks the generators' own bookkeeping against this file.

The two claims of a row are what the Intel SDM and the AMD APM say *as their author remembers them*:
neither manual was open while this was written, so `sure` is False where the wording should be looked
up before a proof rests on it. Nothing here comes from the host; what the host does is in
undefined.json.

A claim is one letter per flag, in the order OF SF ZF AF PF CF:
  M defined by the operation   0 1 always that value   - left as it was   U undefined
and for x87 instructions one per condition code, C3 C2 C1 C0."""

from collections import namedtuple

from hwcorpus import AF, CF, OF, PF, SF, ZF

FLAG_ORDER = (("OF", OF), ("SF", SF), ("ZF", ZF), ("AF", AF), ("PF", PF), ("CF", CF))
CODE_ORDER = (("C3", 0x4000), ("C2", 0x400), ("C1", 0x200), ("C0", 0x100))

# `when` names a condition of CONDITIONS; `result` says which result bits are undefined, if any.
Row = namedtuple("Row", "mnemonics when intel amd sure note result", defaults=(True, "", None))

# A condition is a predicate over the operands: a is the destination, b the source, count the
# masked count, bits the operand size.
CONDITIONS = {
    "always": lambda o: True,
    "count = 0": lambda o: o.count == 0,
    "count = 1": lambda o: o.count == 1,
    "1 < count < size": lambda o: 1 < o.count < o.bits,
    "count = size": lambda o: o.count == o.bits,
    "count > size": lambda o: o.count > o.bits,
    "count > 1": lambda o: o.count > 1,
    "source = 0": lambda o: o.b == 0,
    "source != 0": lambda o: o.b != 0,
    "16-bit operand": lambda o: o.bits == 16,
}

ROWS = [
    Row("and or xor test test1", "always", "0MMUM0", "0MMUM0"),
    # Shifts. The count is masked to 5 bits, or 6 with REX.W, first; so it can reach the size only
    # for 8- and 16-bit operands.
    Row("shl sal sal6 shr sar", "count = 0", "------", "------"),
    Row("shl sal sal6 shr", "count = 1", "MMMUMM", "MMMUMM"),
    Row("shl sal sal6 shr", "1 < count < size", "UMMUMM", "UMMUMM"),
    Row("shl sal sal6 shr", "count = size", "UMMUMU", "UMMUMM", False,
        "The SDM leaves CF undefined for SHL and SHR when the count reaches the size; the APM has "
        "no such exception, which makes CF the last bit shifted out."),
    Row("shl sal sal6 shr", "count > size", "UMMUMU", "UMMUMM", False, "As for count = size."),
    Row("sar", "count = 1", "0MMUMM", "0MMUMM"),
    Row("sar", "1 < count < size", "UMMUMM", "UMMUMM"),
    Row("sar", "count = size", "UMMUMM", "UMMUMM", True,
        "The SDM's exception for CF names SHL and SHR only: SAR's is the sign."),
    Row("sar", "count > size", "UMMUMM", "UMMUMM", True, "As for count = size."),
    Row("shld shrd", "count = 0", "------", "------"),
    Row("shld shrd", "count = 1", "MMMUMM", "MMMUMM"),
    Row("shld shrd", "1 < count < size", "UMMUMM", "UMMUMM"),
    Row("shld shrd", "count = size", "UMMUMM", "UMMUMM", False,
        "Only a 16-bit operand gets here; both manuals make an exception of counts greater than the "
        "size, not equal to it."),
    Row("shld shrd", "count > size", "UUUUUU", "UUUUUU", True, "Only a 16-bit operand gets here.",
        "the 16 bits of the destination"),
    # Rotates leave SF, ZF, AF and PF alone.
    Row("rol ror rcl rcr", "count = 0", "------", "------"),
    Row("rol ror rcl rcr", "count = 1", "M----M", "M----M"),
    Row("rol ror rcl rcr", "count > 1", "U----M", "U----M"),
    Row("mul", "always", "MUUUUM", "MUUUUM"),
    Row("imul", "always", "MMUUUM", "MUUUUM", False,
        "Older SDMs call SF undefined, newer ones the sign of the result cut to the operand size; "
        "the APM leaves it undefined."),
    Row("div idiv", "always", "UUUUUU", "UUUUUU"),
    Row("bt bts btr btc", "always", "UU-UUM", "UUUUUM", False,
        "The SDM says ZF is unaffected; the APM's table marks it undefined."),
    Row("bsf bsr", "source != 0", "UUMUUU", "UUMUUU"),
    Row("bsf bsr", "source = 0", "UUMUUU", "UUMUUU", True,
        "The APM says the destination is left as it was; the SDM calls it undefined, and since 2023 "
        "adds that processors leave it, some with bits 63:32 cleared for a 32-bit operand.",
        "the destination (Intel only)"),
    Row("lzcnt tzcnt", "always", "UUMUUM", "UUMUUM"),
    Row("andn", "always", "0MMUU0", "0MMUU0"),
    Row("bextr", "always", "0UMUU0", "0UMUU0"),
    Row("blsi blsr bzhi", "always", "0MMUUM", "0MMUUM"),
    Row("blsmsk", "always", "0M0UUM", "0M0UUM"),
    Row("aaa aas", "always", "UUUMUM", "UUUMUM"),
    Row("daa das", "always", "UMMMMM", "UMMMMM"),
    Row("aam aad", "always", "UMMUMU", "UMMUMU"),
    Row("bswap", "16-bit operand", "------", "------", True, "", "the 16 bits of the destination"),
]

# The x87's condition codes. C1 is not here where it is defined (rounding direction, stack fault);
# Table 8-1 of SDM volume 1 and the APM's per-instruction tables agree on all but `sure=False`.
X87_ROWS = [
    Row("fadd faddp fiadd fsub fsubp fsubr fsubrp fisub fisubr fmul fmulp fimul fdiv fdivp fdivr "
        "fdivrp fidiv fidivr fsqrt frndint fscale fxtract fabs fchs fld fild fbld fst fstp fist fistp "
        "fisttp fbstp fld1 fldz fldpi fldl2e fldl2t fldlg2 fldln2 fxch fincstp fdecstp f2xm1 fpatan "
        "fyl2x fyl2xp1 fcmovb fcmove fcmovbe fcmovu fcmovnb fcmovne fcmovnbe fcmovnu",
        "always", "UUMU", "UUMU"),
    Row("ffree fnop fldcw fnstcw fnstenv", "always", "UUUU", "UUUU", False),
    Row("fnclex fnstsw", "always", "UUUU", "UUUU", False,
        "A status word that the store itself leaves undefined would be of no use to anybody: every "
        "processor keeps the four bits."),
    Row("fcom fcomp fcompp fucom fucomp fucompp ficom ficomp ftst fxam", "always", "MMMM", "MMMM"),
    Row("fcomi fcomip fucomi fucomip", "always", "--0-", "--0-", False),
    Row("fprem fprem1", "always", "MMMM", "MMMM", True,
        "C2 = 1 (a partial remainder) leaves the other three undefined, and how far one step reduces "
        "is up to the processor: by 32 to 63 bits of quotient."),
    Row("fsin fcos fsincos fptan", "always", "UMMU", "UMMU"),
]


def mask_of(claim, letters, order=FLAG_ORDER):
    return sum(bit for (_name, bit), letter in zip(order, claim) if letter in letters)


def rows_for(mnemonic, rows=tuple(ROWS)):
    return [row for row in rows if mnemonic in row.mnemonics.split()]


def undefined_by_either(mnemonic):
    """The flags no comparison may look at whatever the operands are: undefined in either manual
    under some condition."""
    return _union(mnemonic, "U")


def _union(mnemonic, letters):
    mask = 0
    for row in rows_for(mnemonic):
        mask |= mask_of(row.intel, letters) | mask_of(row.amd, letters)
    return mask


class Operands:
    def __init__(self, a=0, b=0, count=0, bits=64):
        self.a, self.b, self.count, self.bits = a, b, count, bits


def undefined_flags(mnemonic, operands):
    """The flags undefined in either manual for these operands."""
    mask = 0
    for row in rows_for(mnemonic):
        if CONDITIONS[row.when](operands):
            mask |= mask_of(row.intel, "U") | mask_of(row.amd, "U")
    return mask
