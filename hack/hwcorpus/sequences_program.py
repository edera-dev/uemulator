"""Random programs for sequences.py: what one is made of, which flags are undefined where in it, and
its machine code.

A program is a list of atoms. An atom is one instruction, or a few that only make sense together (a
scan and the `or` that makes its source nonzero); a label; or a branch. `undefined_at` follows every
path through them, so a program that reads a flag the manuals leave undefined is known without
running it, and what may be compared at the end depends on where the program stopped."""

from hwcorpus import CODE_BASE

PLAIN, LABEL, JUMP, BRANCH, CALL, RETURN, SWITCH, HALT = range(8)


class Atom:
    """`reads`, `defines` and `undefines` are over RFLAGS's arithmetic bits, and the x87 condition
    codes shifted left by 16. `target` is a label, or a list of them for a switch. `fixes` are places
    in `code` to patch: (offset, label or address, relative), four bytes each."""

    __slots__ = ("kind", "code", "reads", "defines", "undefines", "target", "fixes", "note")

    def __init__(self, kind, code=b"", reads=0, defines=0, undefines=0, target=None, fixes=(),
                 note=None):
        self.kind, self.code, self.reads, self.defines = kind, code, reads, defines
        self.undefines, self.target, self.fixes, self.note = undefines, target, fixes, note


def undefined_at(atoms):
    """(the undefined flags before each atom, or None where no path leads; the first atom that reads
    one, or None)."""
    labels = {atom.target: index for index, atom in enumerate(atoms) if atom.kind == LABEL}
    returns = {}
    function = None
    owner = []
    for index, atom in enumerate(atoms):
        if atom.kind == LABEL and atom.note == "function":
            function = atom.target
        owner.append(function)
        if atom.kind == CALL:
            returns.setdefault(atom.target, []).append(index + 1)
    count = len(atoms)
    before = [None] * (count + 1)
    before[0] = 0
    changed = True
    while changed:
        changed = False
        for index, atom in enumerate(atoms):
            state = before[index]
            if state is None:
                continue
            kind = atom.kind
            state = state & ~atom.defines | atom.undefines
            if kind <= LABEL:
                targets = (index + 1,)
            elif kind == BRANCH:
                targets = (index + 1, labels[atom.target])
            elif kind == JUMP or kind == CALL:
                targets = (labels[atom.target],)
            elif kind == SWITCH:
                targets = [labels[label] for label in atom.target]
            elif kind == RETURN:
                targets = returns.get(owner[index], ())
            else:
                continue
            for target in targets:
                old = before[target]
                new = state if old is None else old | state
                if new != old:
                    before[target] = new
                    if target <= index:
                        changed = True
    for index, atom in enumerate(atoms):
        if atom.reads and before[index] is not None and atom.reads & before[index]:
            return before, index
    return before, None


LONG_BRANCH_SLACK = 100


def link(atoms, entry=0, short=True):
    """(code from CODE_BASE on, the offset of each atom). `entry` bytes of int3 come first."""
    # Lengths with every branch long; a branch is short if it is even then.
    offsets, at = [], entry
    for atom in atoms:
        offsets.append(at)
        at += len(atom.code) + (6 if atom.kind == BRANCH else 5 if atom.kind == JUMP else 0)
    labels = {atom.target: index for index, atom in enumerate(atoms) if atom.kind == LABEL}
    is_short = {}
    for index, atom in enumerate(atoms):
        if atom.kind in (BRANCH, JUMP):
            distance = offsets[labels[atom.target]] - offsets[index]
            is_short[index] = atom.note == "short" or (
                short and atom.note != "long" and abs(distance) < LONG_BRANCH_SLACK)
    final, at = [], entry
    for index, atom in enumerate(atoms):
        final.append(at)
        at += len(atom.code)
        if index in is_short:
            at += 2 if is_short[index] else 6 if atom.kind == BRANCH else 5
    # A switch's table follows the code.
    out = bytearray(b"\xcc" * entry)
    tables = bytearray()
    end = at
    for index, atom in enumerate(atoms):
        code = atom.code
        if index in is_short:
            target = final[labels[atom.target]]
            here = final[index] + len(code)
            opcode = atom.fixes
            if is_short[index]:
                distance = target - here - 2
                if not -128 <= distance < 128:
                    return None, None
                code = code + bytes((opcode, distance & 0xFF))
            elif atom.kind == JUMP:
                code = code + b"\xe9" + (target - here - 5).to_bytes(4, "little", signed=True)
            else:
                code = code + bytes((0x0F, opcode + 0x10)) + (target - here - 6).to_bytes(
                    4, "little", signed=True)
        elif atom.fixes:
            code = bytearray(code)
            for offset, target, relative in atom.fixes:
                if target == "table":
                    address = CODE_BASE + end + len(tables)
                    width = atom.note
                    for label in atom.target:
                        tables += (CODE_BASE + final[labels[label]]).to_bytes(width, "little")
                elif isinstance(target, str):
                    address = CODE_BASE + final[labels[target]]
                else:
                    address = target
                if relative:
                    # Counted from the end of the instruction, `relative` bytes past the field.
                    address -= CODE_BASE + final[index] + offset + relative
                code[offset:offset + 4] = (address & 0xFFFFFFFF).to_bytes(4, "little")
        out += code
    return bytes(out + tables), final


def mask_at(rip, stopped_at_halt, offsets, before):
    """The flags mask of a program that ended at `rip`, an offset into its code: what is defined
    before the atom there, and for a fault in the middle of an atom, before it as well."""
    if stopped_at_halt:
        rip -= 1
    low, high = 0, len(offsets) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if offsets[middle] <= rip:
            low = middle
        else:
            high = middle - 1
    # Labels take no room: the last atom at an offset is the instruction.
    return low, before[low]

