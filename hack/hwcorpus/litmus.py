#!/usr/bin/env python3
"""Litmus tests: small multiprocessor programs, what the manuals let them observe (computed by the
model in litmus_tso.py) and what this host's processors did observe, written to
crates/uemulator/src/cpu/hwcorpus/data/litmus.txt.

    python3 hack/hwcorpus/litmus.py                       # record, and merge into the file
    python3 hack/hwcorpus/litmus.py --instances 1e8 --only 'SB|MP'
    python3 hack/hwcorpus/litmus.py --model               # no host run: rewrite the model's part
    python3 hack/hwcorpus/litmus.py --show IRIW

How often an outcome comes up varies between runs, so recording merges: an outcome once seen stays
seen, and the file keeps the largest order of magnitude of any run. Recording on a quiet machine
again changes little or nothing. An outcome the model does not allow stops the recording."""

import argparse
import itertools
import os
import re
import struct
import subprocess
import sys

from hwcorpus import BUILD, HERE, OUT, Case, assemble
from litmus_tso import APM, CACHE_LINE, QWORD, SDM, Op, atomic, outcomes, pieces, register_bytes, unordered_outcomes
import litmus_tests

FILE = os.path.join(OUT, "data", "litmus.txt")
# Where a body leaves what it read (litmus_driver.S).
SLOTS = ["r8", "r9", "r10", "r11", "r12", "r13", "rsi", "rdi"]
SLOT_BYTES = 8
RESULT_BYTES = 64
SCRATCH_GPRS = ["rbx", "rdx", "rcx"]
PART = {8: {}, 4: {}, 2: {}, 1: {}}
for register, parts in {"rax": ("eax", "ax", "al"), "rbx": ("ebx", "bx", "bl"),
                        "rcx": ("ecx", "cx", "cl"), "rdx": ("edx", "dx", "dl"),
                        "rsi": ("esi", "si", "sil"), "rdi": ("edi", "di", "dil")}.items():
    for size, name in zip((8, 4, 2, 1), (register, *parts)):
        PART[size][register] = name
for number in range(8, 16):
    for size, suffix in ((8, ""), (4, "d"), (2, "w"), (1, "b")):
        PART[size][f"r{number}"] = f"r{number}{suffix}"
WORD = {1: "byte", 2: "word", 4: "dword", 8: "qword", 16: "xmmword", 32: "ymmword", 64: "zmmword"}
# Too many forbidden outcomes to name: only their number is kept.
NAMED_FORBIDDEN = 24

# The instruction for a 16-, 32- or 64-byte access, and whether the SDM lists it as atomic when
# aligned (vol. 3, 9.1.1: the aligned moves only).
WIDE = {"aps": ("vmovaps", True), "dqa": ("vmovdqa", True), "ups": ("vmovups", False),
        "dqu": ("vmovdqu", False), "sse": ("movaps", True), "sseu": ("movups", False),
        "zdqa": ("vmovdqa64", True), "lddqu": ("vlddqu", False), "ntdqa": ("vmovntdqa", False)}


class Location:
    def __init__(self, name, at, size):
        self.name, self.at, self.size = name, at, size
        # Where the model has it: the same place in a cache line, without the space between.
        self.model_at = 0


class Thread:
    """One processor's program: its operations for the model, and its machine code."""

    def __init__(self, test, index, lines):
        self.test, self.index = test, index
        self.ops, self.texts, self.observed = [], [], []
        self.before, self.asm, self.after = [], [], []
        # cpuid destroys the scratch registers, so there the constants are in slots nobody else has.
        serialized = any(line == "CPUID" for line in lines)
        self.gprs = iter(SLOTS[:4:-1] if serialized else SCRATCH_GPRS)
        self.vectors = iter(range(1, 8))
        self.slots = iter(SLOTS)
        self.uses_mmx = False
        self.string_instructions = 0
        for line in lines:
            self.add(line)
        if self.uses_mmx:
            self.after.append("emms")
        if serialized:
            self.after += [f"xor {slot}, {slot}" for slot in SLOTS[5:]]

    def address(self, text):
        name, _, offset = text.partition("+")
        location = self.test.locations[name]
        return location, int(offset or 0)

    def add(self, line):
        word, *operands = line.split()
        match = re.fullmatch(r"([A-Z]+)(\d*)(?:x(\d+))?(?:\.(\w+))?", word)
        kind, size, count, how = match.groups()
        size, count = int(size or 0), int(count or 1)
        at = len(self.asm)
        op = getattr(self, "op_" + kind.lower())(size, count, how, *operands)
        self.ops.append(op)
        self.texts.append((line, "; ".join(self.asm[at:])))

    def slot(self, name, size):
        slots = [next(self.slots) for _ in range(max(1, size // SLOT_BYTES))]
        self.observed.append((name, slots, size))
        return slots

    def constant(self, value, size):
        """A register holding `value`, loaded before the first operation."""
        register = next(self.gprs)
        if value:
            self.before.append(f"mov {register}, {value:#x}")
        else:
            self.before.append(f"xor {PART[4][register]}, {PART[4][register]}")
        return PART[size][register]

    def vector(self, data, size):
        number = next(self.vectors)
        assert len(set(data)) == 1
        self.before += [f"mov eax, {data[0]}", f"vpbroadcastb zmm{number}, eax"]
        return {16: "xmm", 32: "ymm", 64: "zmm"}.get(size, "xmm") + str(number)

    @staticmethod
    def data(value, size):
        """`*1` is the byte 1 all over, `1` the number."""
        if value.startswith("*"):
            return bytes([int(value[1:], 0)]) * size
        return int(value, 0).to_bytes(size, "little")

    def op_w(self, size, _count, how, where, value):
        location, offset = self.address(where)
        data = self.data(value, size)
        number = int.from_bytes(data, "little")
        memory = f"{WORD.get(size, '')} ptr [r15 + {location.at + offset}]"
        op = Op("W", None, location.model_at + offset, size, data)
        if size > QWORD or how in WIDE:
            mnemonic, aligned = WIDE[how or "ups"]
            if size == 64 and how in ("dqa", "dqu"):
                mnemonic += "64"
            self.asm.append(f"{mnemonic} {memory}, {self.vector(data, size)}")
            return op._replace(aligned_form=aligned)
        if how is None:
            if number < 2**31:
                self.asm.append(f"mov {memory}, {number:#x}")
            else:
                self.asm.append(f"mov {memory}, {self.constant(number, size)}")
        elif how == "reg":
            self.asm.append(f"mov {memory}, {self.constant(number, size)}")
        elif how == "movq":
            self.asm.append(f"movq {memory}, {self.vector(data, 16)}")
        elif how == "mmx":
            self.uses_mmx = True
            self.before.append(f"movq mm1, {self.constant(number, 8)}")
            self.asm.append(f"movq {memory}, mm1")
        elif how == "fistp":
            self.before.append(f"mov qword ptr [rsp - 16], {self.constant(number, 8)}\nfild qword ptr [rsp - 16]")
            self.asm.append(f"fistp {memory}")
        elif how == "stos":
            self.before += [f"lea rdi, [r15 + {location.at + offset}]", f"mov eax, {number:#x}"]
            self.after.append("xor edi, edi")
            self.asm.append({1: "stosb", 2: "stosw", 4: "stosd", 8: "stosq"}[size])
        elif how == "push":
            self.before += ["mov rdx, rsp", f"lea rsp, [r15 + {location.at + offset + size}]"]
            self.asm.append(f"push {number:#x}")
            self.after.insert(0, "mov rsp, rdx")
        else:
            raise ValueError(how)
        return op

    def op_nt(self, size, _count, how, where, value):
        """A non-temporal store."""
        location, offset = self.address(where)
        data = self.data(value, size)
        place = f"[r15 + {location.at + offset}]"
        op = Op("W", None, location.model_at + offset, size, data, streaming=True)
        if how == "direct":
            if size == 64:
                self.before += [f"vmovdqu64 [rsp - 128], {self.vector(data, 64)}",
                                f"lea rbx, {place}", "lea rcx, [rsp - 128]"]
                next(self.gprs), next(self.gprs)
                self.asm.append("movdir64b rbx, [rcx]")
                return op._replace(single=True)
            self.asm.append(f"movdiri {place}, {self.constant(int.from_bytes(data, 'little'), size)}")
        elif how == "maskmov":
            self.before += ["vpcmpeqd xmm7, xmm7, xmm7", f"lea rdi, {place}"]
            self.after.append("xor edi, edi")
            self.asm.append(f"maskmovdqu {self.vector(data, 16)}, xmm7")
            return op._replace(elements=1)
        elif size <= QWORD:
            self.asm.append(f"movnti {place}, {self.constant(int.from_bytes(data, 'little'), size)}")
        else:
            self.asm.append(f"vmovntdq {place}, {self.vector(data, size)}")
        return op

    def op_r(self, size, _count, how, register, where):
        location, offset = self.address(where)
        memory = f"{WORD.get(size, '')} ptr [r15 + {location.at + offset}]"
        slots = self.slot(register, size)
        op = Op("R", register, location.model_at + offset, size)
        if size > QWORD or how in WIDE:
            mnemonic, aligned = WIDE[how or "ups"]
            if size == 64 and how in ("dqa", "dqu"):
                mnemonic += "64"
            number = next(self.vectors)
            name = {16: "xmm", 32: "ymm", 64: "zmm"}[size] + str(number)
            self.asm.append(f"{mnemonic} {name}, {memory}")
            self.after.append(f"vmovdqu64 [rsp - 128], zmm{number}")
            self.after += [f"mov {slot}, [rsp - 128 + {SLOT_BYTES * n}]" for n, slot in enumerate(slots)]
            return op._replace(aligned_form=aligned)
        slot, = slots
        if how is None:
            narrow = {1: f"movzx {PART[4][slot]}", 2: f"movzx {PART[4][slot]}"}
            self.asm.append(f"{narrow.get(size, 'mov ' + PART[size][slot])}, {memory}")
        elif how == "movq":
            number = next(self.vectors)
            self.asm.append(f"movq xmm{number}, {memory}")
            self.after.append(f"movq {slot}, xmm{number}")
        elif how == "mmx":
            self.uses_mmx = True
            self.asm.append(f"movq mm2, {memory}")
            self.after.append(f"movq {slot}, mm2")
        elif how == "fild":
            self.asm.append(f"fild {memory}")
            self.after += ["fistp qword ptr [rsp - 16]", f"mov {slot}, [rsp - 16]"]
        elif how == "pop":
            self.before += ["mov rdx, rsp", f"lea rsp, [r15 + {location.at + offset}]"]
            self.asm.append(f"pop {slot}")
            self.after.insert(0, "mov rsp, rdx")
        else:
            raise ValueError(how)
        return op

    def op_x(self, size, _count, _how, register, where, value):
        """xchg, locked with or without the prefix."""
        location, offset = self.address(where)
        slot, = self.slot(register, size)
        data = self.data(value, size)
        self.before.append(f"mov {slot}, {int.from_bytes(data, 'little'):#x}")
        self.asm.append(f"xchg {WORD[size]} ptr [r15 + {location.at + offset}], {PART[size][slot]}")
        return Op("LOCK", register, location.model_at + offset, size, modify=lambda _old: data)

    def op_a(self, size, _count, how, register, where, value):
        """An add that returns the old value: `.lock` and `.plain` xadd."""
        location, offset = self.address(where)
        slot, = self.slot(register, size)
        number = int(value, 0)
        self.before.append(f"mov {slot}, {number:#x}")
        lock = "lock " if how == "lock" else ""
        self.asm.append(f"{lock}xadd {WORD[size]} ptr [r15 + {location.at + offset}], {PART[size][slot]}")

        def modify(old):
            return ((int.from_bytes(old, "little") + number) % 2**(8 * size)).to_bytes(size, "little")
        return Op("LOCK" if how == "lock" else "RMW", register, location.model_at + offset, size, modify=modify)

    def op_c(self, size, _count, how, register, where, expected, value):
        """cmpxchg, 8b and 16b: stores `value` if it finds `expected`."""
        location, offset = self.address(where)
        slots = self.slot(register, size)
        old, new = self.data(expected, size), self.data(value, size)
        lock = "lock " if how == "lock" else ""
        place = f"[r15 + {location.at + offset}]"
        half = QWORD if size == 16 else size
        for name, data in (("rax", old[:half]), ("rbx", new[:half])):
            self.before.append(f"mov {name}, {int.from_bytes(data, 'little'):#x}")
        next(self.gprs)
        if size == 16:
            next(self.gprs), next(self.gprs)
            self.before += [f"mov rdx, {int.from_bytes(old[half:], 'little'):#x}",
                            f"mov rcx, {int.from_bytes(new[half:], 'little'):#x}"]
            self.asm.append(f"{lock}cmpxchg16b {place}")
            self.after += [f"mov {slots[0]}, rax", f"mov {slots[1]}, rdx"]
        else:
            self.asm.append(f"{lock}cmpxchg {WORD[size]} ptr {place}, {PART[size]['rbx']}")
            self.after.append(f"mov {slots[0]}, rax")
        return Op("LOCK" if how == "lock" else "RMW", register, location.model_at + offset, size,
                  modify=lambda found: new if found == old else found)

    def op_s(self, size, count, how, where, value):
        """rep stos, `.down` with the direction flag set. The element is `size` bytes."""
        location, offset = self.address(where)
        data = self.data(value, size)
        first = location.at + offset + (size * (count - 1) if how == "down" else 0)
        value = int.from_bytes(data, "little")
        self.string_instruction("stos", size, how, [
            f"mov {PART[size]['rax']}, {value:#x}", f"lea rdi, [r15 + {first}]", f"mov ecx, {count}"])
        return Op("W", None, location.model_at + offset, size * count, data * count, elements=size)

    def op_m(self, size, count, how, where, source):
        """rep movs from `source`, which nobody writes."""
        location, offset = self.address(where)
        origin = self.test.locations[source]
        back = size * (count - 1) if how == "down" else 0
        self.string_instruction("movs", size, how, [
            f"lea rdi, [r15 + {location.at + offset + back}]", f"lea rsi, [r15 + {origin.at + back}]",
            f"mov ecx, {count}"])
        data = self.test.initial_of(origin)[:size * count]
        return Op("W", None, location.model_at + offset, size * count, data, elements=size)

    def string_instruction(self, name, size, how, setup):
        # A second one needs its registers again, in between.
        (self.asm if self.string_instructions else self.before).extend(setup)
        self.string_instructions += 1
        if how == "down":
            self.before.append("std")
            self.after.append("cld")
        self.asm.append(f"rep {name}{ {1: 'b', 2: 'w', 4: 'd', 8: 'q'}[size] }")
        self.after += ["xor edi, edi", "xor esi, esi"]

    def simple(self, kind, asm):
        self.asm.append(asm)
        return Op(kind)

    def op_mf(self, *_):
        return self.simple("FENCE", "mfence")

    def op_sf(self, *_):
        return self.simple("SFENCE", "sfence")

    def op_lf(self, *_):
        return self.simple("NOP", "lfence")

    def op_cpuid(self, *_):
        return self.simple("FENCE", "cpuid")

    def op_stacklock(self, *_):
        """The fence compilers use: a locked instruction on the processor's own stack."""
        return self.simple("FENCE", "lock or dword ptr [rsp - 8], 0")

    def flush(self, mnemonic, where):
        location, offset = self.address(where)
        return self.simple("NOP", f"{mnemonic} byte ptr [r15 + {location.at + offset}]")

    def op_fl(self, _size, _count, _how, where):
        return self.flush("clflush", where)

    def op_fo(self, _size, _count, _how, where):
        return self.flush("clflushopt", where)

    def op_wb(self, _size, _count, _how, where):
        return self.flush("clwb", where)

    def op_pw(self, _size, _count, _how, where):
        return self.flush("prefetchw", where)

    def source(self):
        return "\n".join([*self.before, *self.asm, *self.after, "ret"])


class Test:
    """`threads`: each a string of operations separated by semicolons (litmus_tests.py)."""

    def __init__(self, name, threads, layout=None, init=None, final=None, about=""):
        self.name, self.about, self.init = name, about, dict(init or {})
        words = " ".join(threads).replace(";", " ").split()
        names = layout or {name: 8 for name in ("x", "y", "z", "p", "q")
                           if any(re.fullmatch(name + r"(\+\d+)?", word) for word in words)}
        # A location is (offset, size), or a size: then it starts a pair of cache lines of its own,
        # as a processor may fetch both.
        self.locations, at, model_at = {}, 0, 0
        for name_, place in names.items():
            start, size = place if isinstance(place, tuple) else (at, place)
            location = self.locations[name_] = Location(name_, start, size)
            location.model_at = model_at + start % CACHE_LINE
            at = (start + size + 2 * CACHE_LINE - 1) // (2 * CACHE_LINE) * 2 * CACHE_LINE
            model_at = (location.model_at + size + CACHE_LINE - 1) // CACHE_LINE * CACHE_LINE
        self.bytes = max(location.at + location.size for location in self.locations.values())
        self.bytes = (self.bytes + 7) // 8 * 8
        unit = 2 * CACHE_LINE if self.bytes <= 2048 else 4096
        self.stride = (self.bytes + unit - 1) // unit * unit
        self.model_bytes = model_at
        self.threads = [Thread(self, index, [line.strip() for line in text.split(";")])
                        for index, text in enumerate(threads)]
        self.final = final if final is not None else self.contended()
        # [description, thread or None, slots or model offset, size]
        self.observed = [(f"{thread.index}:{name_}", thread.index, slots, size)
                         for thread in self.threads for name_, slots, size in thread.observed]
        for text in self.final:
            name_, _, size = text.partition(":")
            location, offset = self.threads[0].address(name_)
            self.observed.append((f"[{name_}]", None, (location.at + offset, location.model_at + offset),
                                  int(size)))

    def splits_a_lock(self):
        return any(op.kind == "LOCK" and op.at // CACHE_LINE != (op.at + op.size - 1) // CACHE_LINE
                   for thread in self.threads for op in thread.ops)

    def contended(self):
        """The places two operations write: which came last is an outcome too."""
        writes = [op for thread in self.threads for op in thread.ops if op.kind in ("W", "LOCK", "RMW")]
        final = []
        for location in self.locations.values():
            here = [op for op in writes
                    if location.model_at <= op.at < location.model_at + location.size]
            if len(here) > 1:
                first = min(op.at for op in here)
                end = max(op.at + op.size for op in here)
                offset = first - location.model_at
                final.append(f"{location.name}{f'+{offset}' if offset else ''}:{end - first}")
        return final

    def initial_of(self, location):
        value = self.init.get(location.name, 0)
        return Thread.data(str(value), location.size) if value else bytes(location.size)

    def memory(self):
        memory, model = bytearray(self.bytes), bytearray(self.model_bytes)
        for location in self.locations.values():
            data = self.initial_of(location)
            memory[location.at:location.at + location.size] = data
            model[location.model_at:location.model_at + location.size] = data
        return bytes(memory), bytes(model)

    def model_outcome(self, registers, memory):
        values = []
        for name, thread, where, size in self.observed:
            if thread is None:
                values.append(memory[where[1]:where[1] + size])
            else:
                register = name.partition(":")[2]
                values.append(register_bytes(registers[thread], register))
        return tuple(values)

    def host_outcome(self, key):
        values = []
        memory = key[len(self.threads) * RESULT_BYTES:]
        for _name, thread, where, size in self.observed:
            if thread is None:
                values.append(memory[where[0]:where[0] + size])
            else:
                data = b"".join(key[thread * RESULT_BYTES + SLOTS.index(slot) * SLOT_BYTES:][:SLOT_BYTES]
                                for slot in where)
                assert not any(data[size:]), f"{self.name}: a register has more than its load"
                values.append(data[:size])
        return tuple(values)

    def explore(self):
        """The model's verdicts: what each manual allows, what sequential consistency would, and what
        the architecture rules out."""
        ops, memory = [thread.ops for thread in self.threads], self.memory()[1]
        # Bytes nobody looks at only multiply the states of a string store.
        watched = {at for thread in ops for op in thread if op.kind in ("R", "LOCK", "RMW")
                   for at in range(op.at, op.at + op.size)}
        for _name, thread, where, size in self.observed:
            if thread is None:
                watched |= set(range(where[1], where[1] + size))

        def named(states):
            return {self.model_outcome(registers, final) for registers, final in states}
        self.allowed = {SDM: named(outcomes(ops, memory, SDM, watched))}
        accesses = [op for thread in ops for op in thread if op.size]
        self.allowed[APM] = self.allowed[SDM] if all(pieces(SDM, op) == pieces(APM, op) for op in accesses) \
            else named(outcomes(ops, memory, APM, watched))
        self.sequential = named(outcomes(ops, memory, SDM, watched, sequential=True))
        everything = self.allowed[SDM] | self.allowed[APM]
        # The manuals say that such an access may be several and not how large they are, so what only
        # another split explains is not ruled out.
        self.unit_unspecified = any(op.size > QWORD and not op.elements and not atomic(APM, op)
                                    for op in accesses)
        self.forbidden = named(unordered_outcomes(ops, memory, watched)) - everything
        if self.unit_unspecified:
            self.forbidden = {outcome for outcome in self.forbidden
                              if not allowed_byte_by_byte(outcome, everything)}


def allowed_byte_by_byte(outcome, allowed):
    """Whether, whichever byte is looked at of each value, an allowed outcome has the same ones: what
    accesses made in pieces of any size can show. `litmus.rs` has the same rule."""
    return all(any(all(other[n][at] == outcome[n][at] for n, at in enumerate(places))
                   for other in allowed)
               for places in itertools.product(*(range(len(value)) for value in outcome)))


def text_of(values):
    """An outcome: each value as the bytes in memory order when they repeat, else as a number."""
    return " ".join(f"*{value[0]:x}" if len(value) > 1 and len(set(value)) == 1 and value[0]
                    else f"{int.from_bytes(value, 'little'):x}" for value in values)


def assemble_bodies(tests):
    cases = [Case(f"{test.name}/{thread.index}", thread.source(), 0)
             for test in tests for thread in test.threads]
    count = len(cases)
    assemble(cases)
    assert len(cases) == count, "a body does not assemble"
    bodies = iter(cases)
    for test in tests:
        # Without the hlt `assemble` ends a snippet with.
        test.code = [next(bodies).code[:-1] for _ in test.threads]


def build(name, sources, options):
    os.makedirs(BUILD, exist_ok=True)
    binary = os.path.join(BUILD, name)
    sources = [os.path.join(HERE, source) for source in sources]
    subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", *options, "-o", binary, *sources], check=True)
    return binary


def driver_code():
    built = build("litmus_driver.o", ["litmus_driver.S"], ["-c"])
    subprocess.run(["objcopy", "-O", "binary", "-j", ".text", built, built + ".bin"], check=True)
    with open(built + ".bin", "rb") as f:
        return f.read()


# A batch's instances; fewer when each needs pages of its own.
BATCH_INSTANCES = 1024
BATCH_BYTES = 4 << 20
# A locked access across two cache lines locks the bus, which hosts catch and throttle: it took a
# third of a millisecond where this was written, instead of 6 ns.
SPLIT_LOCK_BATCH = 64
SPLIT_LOCK_INSTANCES = 4096


def run_on_host(tests, driver, instances):
    """{test name: {outcome: count}}"""
    runner = build("litmus_runner", ["litmus_runner.c"], ["-pthread", "-mavx512f"])
    process = subprocess.Popen([runner], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    process.stdin.write(struct.pack("<I", len(driver)) + driver)
    results = {}
    for test in tests:
        memory, _model = test.memory()
        per_batch = min(BATCH_INSTANCES, BATCH_BYTES // test.stride)
        if test.splits_a_lock():
            per_batch = SPLIT_LOCK_BATCH
            instances_here = min(instances, SPLIT_LOCK_INSTANCES)
        else:
            instances_here = instances
        batches = max(1, int(instances_here) // per_batch)
        job = struct.pack("<5I", len(test.threads), test.stride, len(memory), per_batch, batches) + memory
        for code in test.code:
            job += struct.pack("<I", len(code)) + code
        process.stdin.write(job)
        process.stdin.flush()
        header = process.stdout.read(4)
        if len(header) != 4:
            sys.exit(f"{test.name}: the runner stopped ({process.wait()})")
        if sys.stderr.isatty():
            print(f"\r{len(results)}/{len(tests)}", end="", file=sys.stderr, flush=True)
        counts = results[test.name] = {}
        key_bytes = len(test.threads) * RESULT_BYTES + len(memory)
        for _ in range(struct.unpack("<I", header)[0]):
            count, = struct.unpack("<Q", process.stdout.read(8))
            outcome = test.host_outcome(process.stdout.read(key_bytes))
            counts[outcome] = counts.get(outcome, 0) + count
    process.stdin.close()
    process.wait()
    return results


def magnitude(count):
    return len(str(count)) - 1


def recorded():
    """{test name: (its code, magnitude of its runs, {outcome text: magnitude})} from the file."""
    tests = {}
    if not os.path.exists(FILE):
        return tests
    with open(FILE) as f:
        for line in f:
            word, _, rest = line.rstrip("\n").partition(" ")
            if word == "test":
                seen, code = {}, []
                name, runs = rest, None
            elif word == "code":
                code.append(rest)
            elif word == "runs":
                runs = int(rest.removeprefix("1e"))
                tests[name] = (code, runs, seen)
            elif word == "outcome":
                _verdict, count, values = rest.split(" ", 2)
                if count != "-":
                    seen[values] = int(count.removeprefix("1e"))
    return tests


HEADER = """\
# Litmus tests recorded on real processors: hack/hwcorpus/litmus.py writes this file, and
# docs/plans/52-formal-corpus.md describes it. Do not edit.
"""


def provenance():
    with open("/proc/cpuinfo") as f:
        lines = dict(line.split(":", 1) for line in f.read().split("\n\n")[0].splitlines() if ":" in line)
    fields = {key.strip(): value.strip() for key, value in lines.items()}
    return (f"# host: {fields['vendor_id']} family {fields['cpu family']} model {fields['model']} "
            f"stepping {fields['stepping']} microcode {fields.get('microcode', '?')}, "
            f"{os.cpu_count()} processors, virtualized\n")


def write(tests, driver, results):
    before = recorded()
    out = [HEADER, provenance(), f"driver {driver.hex()}\n"]
    for test in tests:
        code = [body.hex() for body in test.code]
        old_code, runs, seen = before.get(test.name, (None, None, {}))
        if old_code != code:
            runs, seen = None, {}
        for outcome, count in results.get(test.name, {}).items():
            text = text_of(outcome)
            seen[text] = max(seen.get(text, 0), magnitude(count))
        if test.name in results:
            total = sum(results[test.name].values())
            runs = max(runs or 0, magnitude(total))
        if runs is None:
            sys.exit(f"{test.name} was never recorded in this form")
        memory, _model = test.memory()
        out.append(f"\ntest {test.name}\n")
        if test.about:
            out.append(f"about {test.about}\n")
        locations = " ".join(f"{location.name}@{location.at}:{location.size}"
                             for location in test.locations.values())
        out.append(f"memory {test.stride} {locations}\n")
        for location in test.locations.values():
            if any(test.initial_of(location)):
                out.append(f"init {location.at} {test.initial_of(location).hex()}\n")
        for thread in test.threads:
            for text, asm in thread.texts:
                out.append(f"P{thread.index} {text} | {asm}\n")
        out += [f"code {body}\n" for body in code]
        for name, thread, where, size in test.observed:
            if thread is None:
                out.append(f"observe {name} memory {where[0]} {size}\n")
            else:
                out.append(f"observe {name} P{thread} {SLOTS.index(where[0]) * SLOT_BYTES} {size}\n")
        if test.unit_unspecified:
            out.append("unit-unspecified\n")
        out.append(f"runs 1e{runs}\n")
        everything = test.allowed[SDM] | test.allowed[APM]
        named = {text_of(outcome): outcome for outcome in everything}
        strangers = set(seen) - set(named)
        if strangers:
            sys.exit(f"{test.name}: seen but not allowed: {strangers}")
        for text, outcome in sorted(named.items()):
            verdict = "sequential" if outcome in test.sequential else \
                "allowed" if outcome in test.allowed[SDM] and outcome in test.allowed[APM] else \
                "sdm" if outcome in test.allowed[SDM] else "apm"
            count = f"1e{seen[text]}" if text in seen else "-"
            out.append(f"outcome {verdict} {count} {text}\n")
        forbidden = sorted(text_of(outcome) for outcome in test.forbidden)
        if len(forbidden) <= NAMED_FORBIDDEN:
            out += [f"forbidden {text}\n" for text in forbidden]
        else:
            out.append(f"forbidden-count {len(forbidden)}\n")
    with open(FILE, "w") as f:
        f.write("".join(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", type=float, default=1e6, help="runs of each test")
    parser.add_argument("--only", default="", help="regular expression over test names")
    parser.add_argument("--model", action="store_true", help="run nothing on the host")
    parser.add_argument("--show", action="store_true", help="print the outcomes, write nothing")
    options = parser.parse_args()
    tests = [Test(**test) for test in litmus_tests.all_tests()]
    names = [test.name for test in tests]
    assert len(set(names)) == len(names), sorted(n for n in names if names.count(n) > 1)
    wanted = [test for test in tests if re.search(options.only, test.name)]
    assemble_bodies(tests)
    for test in wanted if options.show else tests:
        test.explore()
    driver = driver_code()
    results = {}
    if not options.model:
        results = run_on_host(wanted, driver, options.instances)
    bad = 0
    for test in wanted:
        counts = results.get(test.name, {})
        everything = test.allowed[SDM] | test.allowed[APM]
        for outcome, count in sorted(counts.items(), key=lambda item: -item[1]):
            if outcome not in everything:
                bad += 1
                print(f"{test.name}: NOT ALLOWED {text_of(outcome)} seen {count} times")
        if options.show:
            print(f"{test.name}: {' '.join(name for name, *_ in test.observed)}")
            for outcome in sorted(everything | set(counts)):
                verdict = "sequential" if outcome in test.sequential else \
                    f"{'sdm ' if outcome in test.allowed[SDM] else ''}{'apm' if outcome in test.allowed[APM] else ''}"
                print(f"  {text_of(outcome):40} {verdict:12} {counts.get(outcome, 0)}")
            print(f"  {len(test.forbidden)} forbidden: {[text_of(o) for o in sorted(test.forbidden)][:8]}")
    if bad:
        sys.exit("outcomes the model forbids: a wrong test, a wrong model or a finding")
    if not options.show:
        write(tests, driver, results)
        print(f"{len(tests)} tests, {sum(len(t.threads) for t in tests)} programs in {FILE}")


if __name__ == "__main__":
    main()
