"""An operational model of the x86 memory ordering, after x86-TSO (Owens, Sarkar, Sewell: "A
better x86 memory model: x86-TSO"), run over every interleaving of a small test to get the set of
outcomes it allows.

The machine: one memory; per processor, its registers and a store buffer. A step of the machine is
one of

  - a load: each byte comes from the newest store of this processor's buffer that has it, else from
    memory;
  - a store, which joins the back of the buffer;
  - a store leaving a buffer for memory, seen by everybody from then on;
  - a locked instruction, once this processor's buffer is empty: load and store in one step;
  - mfence, once the buffer is empty. (cpuid, a serializing instruction, does the same.)

A plain store leaves only after every plain store before it: that and forwarding are all of TSO.
Extensions, each from a sentence of the manuals:

  - A non-temporal store passes, and is passed by, the others in the buffer unless they overlap
    (SDM vol. 1, 10.4.6.2; APM vol. 2, 7.4.1). sfence keeps what is on its two sides apart.
  - The elements a string instruction stores become visible in any order, though never before an
    earlier plain store nor after a later one (SDM vol. 3, 9.2.4). maskmovdqu is stores of bytes:
    no manual says that several of them are one.
  - An access the manuals do not promise to be atomic is several, one for each naturally aligned
    quadword it touches, in any order. What they promise differs: `atomic`. The quadword is this
    model's choice, the manuals name no unit for accesses wider than one: `unit_unspecified` in
    litmus.py.
  - lfence, the cache line flushes and prefetches do nothing here: loads are in order already, and
    a flush of write-back memory shows no other processor anything.

Addresses are offsets into the test's memory, an `Op`'s value the bytes it stores."""

from collections import namedtuple

# kind: "R", "W", "LOCK" (a locked read-modify-write), "RMW" (one without the prefix),
# "FENCE" (mfence and anything as strong), "SFENCE", "NOP".
# reg: where a load or a read-modify-write puts what it read.
# modify: old bytes -> new bytes, for LOCK and RMW.
# streaming: a non-temporal store. elements: the size of what a string instruction or maskmovdqu
# stores one by one, or 0.
# aligned_form: an instruction the SDM names among those whose 16-byte accesses are atomic.
# single: always one access (movdir64b).
Op = namedtuple("Op", "kind reg at size value modify streaming elements aligned_form single",
                defaults=(None, 0, 0, None, None, False, 0, False, False))

QWORD = 8
CACHE_LINE = 64
SDM, APM = "sdm", "apm"


def atomic(vendor, op):
    """Whether the vendor's manual promises that `op` is one access. SDM vol. 3, 9.1.1; APM vol. 2,
    7.3.2. Both processors are taken to have AVX, which both make the condition for 16 bytes."""
    if op.single or op.size == 1:
        return True
    if op.size == 16 and op.at % 16 == 0:
        return op.aligned_form or vendor == APM
    if op.size > QWORD:
        return False
    # Naturally aligned accesses are within these too.
    boundary = CACHE_LINE if vendor == SDM else QWORD
    return op.at // boundary == (op.at + op.size - 1) // boundary


def pieces(vendor, op):
    """The accesses `op` consists of, as (offset, size), to be made in any order."""
    if op.elements:
        parts = []
        for at in range(op.at, op.at + op.size, op.elements):
            parts += pieces(vendor, op._replace(at=at, size=op.elements, elements=0))
        return parts
    if atomic(vendor, op):
        return [(op.at, op.size)]
    parts, at, end = [], op.at, op.at + op.size
    while at < end:
        stop = min(end, (at // QWORD + 1) * QWORD)
        parts.append((at, stop - at))
        at = stop
    return parts


def overlap(a, b):
    return a[0] < b[0] + b[1] and b[0] < a[0] + a[1]


# An entry of a store buffer: what is left of one store, a set of (offset, bytes).
Entry = namedtuple("Entry", "streaming parts")
SFENCE = Entry(False, None)


def may_leave(buffer, index, part):
    """Whether a part of entry `index` may go to memory now."""
    entry = buffer[index]
    for earlier in buffer[:index]:
        if earlier is SFENCE or earlier.parts is None:
            return False
        if not (entry.streaming or earlier.streaming):
            return False
        if any(overlap((part[0], len(part[1])), (at, len(data))) for at, data in earlier.parts):
            return False
    return True


def store(memory, at, data):
    return memory[:at] + data + memory[at + len(data):]


def load(memory, buffer, at, size):
    data = bytearray(memory[at:at + size])
    for entry in buffer:
        for start, stored in entry.parts or ():
            for n, byte in enumerate(stored):
                if at <= start + n < at + size:
                    data[start + n - at] = byte
    return bytes(data)


def register_with(registers, name, op, at, data):
    """Registers are a set of (name, offset, bytes), so that a load can arrive in parts."""
    return registers | {(name, at - op.at, data)}


def register_bytes(registers, name):
    return b"".join(data for _, data in sorted(
        (offset, data) for register, offset, data in registers if register == name))


def outcomes(threads, memory, vendor, watched, sequential=False):
    """Every (registers, final memory) that running `threads`, lists of `Op`, over `memory` can end
    in. Stores to bytes that are not in `watched` are left out: nobody looks there. With
    `sequential` stores skip the buffer and every access is one: sequential consistency, for telling
    apart what needs a buffer or a torn access."""
    # What a thread is doing: (index of its instruction, the parts of it still to do, registers,
    # buffer). None for the parts: the instruction has not begun.
    start = (tuple((0, None, frozenset(), ()) for _ in threads), memory)
    seen, pending, results = {start}, [start], set()
    while pending:
        state = pending.pop()
        successors = list(steps(threads, state, vendor, watched, sequential))
        if not successors:
            processors, memory = state
            results.add((tuple(registers for _, _, registers, _ in processors), memory))
        for successor in successors:
            if successor not in seen:
                seen.add(successor)
                pending.append(successor)
    return results


def steps(threads, state, vendor, watched, sequential):
    processors, memory = state
    for index, (at, parts, registers, buffer) in enumerate(processors):
        def become(at=at, parts=parts, registers=registers, buffer=buffer, memory=memory):
            changed = (at, parts, registers, buffer)
            return processors[:index] + (changed,) + processors[index + 1:], memory

        # A store leaves the buffer.
        for number, entry in enumerate(buffer):
            if entry.parts is None:
                if number == 0:
                    yield become(buffer=buffer[1:])
                continue
            for part in entry.parts:
                if may_leave(buffer, number, part):
                    left = entry.parts - {part}
                    entries = (entry._replace(parts=left),) if left else ()
                    yield become(buffer=buffer[:number] + entries + buffer[number + 1:],
                                 memory=store(memory, *part))
        if at == len(threads[index]):
            continue
        op = threads[index][at]
        if op.kind == "NOP":
            yield become(at=at + 1)
        elif op.kind == "SFENCE":
            yield become(at=at + 1, buffer=buffer + (SFENCE,) if buffer else buffer)
        elif op.kind == "FENCE":
            if not buffer:
                yield become(at=at + 1)
        elif op.kind == "LOCK":
            if not buffer:
                old = memory[op.at:op.at + op.size]
                registers = register_with(registers, op.reg, op, op.at, old)
                yield become(at=at + 1, registers=registers, memory=store(memory, op.at, op.modify(old)))
        elif op.kind == "R" or op.kind == "RMW" and parts != "store":
            todo = parts
            if parts is None:
                todo = frozenset([(op.at, op.size)] if sequential else pieces(vendor, op))
            for part in todo:
                got = register_with(registers, op.reg, op, part[0], load(memory, buffer, *part))
                left = todo - {part}
                if left:
                    yield become(parts=left, registers=got)
                elif op.kind == "RMW":
                    yield become(parts="store", registers=got)
                else:
                    yield become(at=at + 1, parts=None, registers=got)
        else:
            value = op.value
            if op.kind == "RMW":
                value = op.modify(register_bytes(registers, op.reg))
            stored = frozenset((start, value[start - op.at:start - op.at + size])
                               for start, size in pieces(vendor, op)
                               if not watched.isdisjoint(range(start, start + size)))
            if sequential:
                yield become(at=at + 1, parts=None, memory=store(memory, op.at, value))
            else:
                entry = (Entry(op.streaming, stored),) if stored else ()
                yield become(at=at + 1, parts=None, buffer=buffer + entry)


def unordered_outcomes(threads, memory, watched):
    """What a machine could do that promises nothing at all: a processor's accesses in any order,
    halves of an access apart, fences ignored and nothing locked. (With more than two operations on
    a processor accesses stay whole, or there would be thousands of outcomes and no news.) An outcome in here which the
    model above does not allow is one that the architecture rules out, worth naming."""
    split = []
    halve = max(len(ops) for ops in threads) <= 2
    for ops in threads:
        parts = []
        for op in ops:
            if op.kind in ("NOP", "FENCE", "SFENCE"):
                continue
            unit = QWORD if op.size > 2 * QWORD else op.size // 2 if halve and op.size > 1 else op.size
            starts = [at for at in range(op.at, op.at + op.size, unit)
                      if not watched.isdisjoint(range(at, at + unit))]
            if op.kind == "W":
                parts += [("W", op, at, op.value[at - op.at:at - op.at + unit]) for at in starts]
            elif op.kind == "R":
                parts += [("R", op, at, unit) for at in starts]
            else:
                parts.append(("RMW", op, op.at, op.size))
        split.append(tuple(parts))
    start = (tuple(frozenset(range(len(parts))) for parts in split),
             tuple(frozenset() for _ in split), memory)
    seen, pending, results = {start}, [start], set()
    while pending:
        todo, registers, memory = pending.pop()
        if not any(todo):
            results.add((registers, memory))
            continue
        for index, left in enumerate(todo):
            for number in left:
                kind, op, at, what = split[index][number]
                mine, new_memory, rest = registers[index], memory, left - {number}
                if kind == "W":
                    new_memory = store(memory, at, what)
                elif kind == "R":
                    mine = register_with(mine, op.reg, op, at, memory[at:at + what])
                elif not register_bytes(mine, op.reg):
                    # The load of a read-modify-write; its store is what remains to do.
                    mine = register_with(mine, op.reg, op, at, memory[at:at + what])
                    rest = left
                else:
                    new_memory = store(memory, at, op.modify(register_bytes(mine, op.reg)))
                successor = (todo[:index] + (rest,) + todo[index + 1:],
                             registers[:index] + (mine,) + registers[index + 1:], new_memory)
                if successor not in seen:
                    seen.add(successor)
                    pending.append(successor)
    return results
