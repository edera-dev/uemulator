//! Integer, logic, permute, shuffle, mask and memory-moving vector instructions, every encoding
//! with many operands. A row is one instruction with several starting states and what the hardware
//! made of each, in a format of its own (docs/spec/hardware-corpus-format.md, "Vector forms"), so
//! that a case costs some tens of bytes; `hack/hwcorpus/vector.py` records the files and hunts for
//! bugs with fresh ones.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{
    CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE, Engine, FCW_RESET, FSW_TOP_SHIFT, GPR_NAMES,
    MXCSR_RESET, Reader, Rng, X87_REGISTERS, XCR0_SUPPORTED, environment, fnv, hex, set_zmm,
    zmm_of,
};
use crate::cpu::exception::VECTOR_GENERAL_PROTECTION;
use crate::cpu::flags::ARITH;
use crate::testkit::{CODE_BASE, HLT, Harness, Stop};

const MAGIC: &[u8] = b"HWV1";

/// The two pages the operands lie in, and the seeded bytes across the boundary between them. What
/// is outside the window starts zero and must stay zero.
const PAGES: u64 = 0x40_4000;
const PAGES_BYTES: usize = 0x2000;
const WINDOW: u64 = 0x40_4e00;
const WINDOW_BYTES: usize = 0x400;
const WINDOW_OFFSET: usize = (WINDOW - PAGES) as usize;
const LINE_BYTES: usize = 64;

/// The flags byte of a row.
const ROW_COMPAT32: u8 = 1;
const ROW_X87: u8 = 2;
const ROW_GPRS_SHIFT: u8 = 2;
const ROW_GPRS_MASK: u8 = 3;
const ROW_SHAPED: u8 = 0x10;

/// The outcome of a state whose instruction completed; otherwise it is the vector of its fault.
const COMPLETED: u8 = 0xff;
/// What a result has.
const HAS_VECTORS: u8 = 1;
const HAS_MASKS: u8 = 2;
const HAS_GPRS: u8 = 4;
const HAS_RFLAGS: u8 = 8;
const HAS_MEMORY: u8 = 0x10;
const HAS_X87: u8 = 0x20;
/// How a changed vector register is written: the size of its low part, and whether the rest is
/// zero or as it was; or a bitmap of the doublewords that follow.
const VALUE_SIZE: u8 = 7;
const VALUE_UPPER_ZERO: u8 = 8;
const VALUE_DWORDS: u8 = 0x10;
const SIZES: [usize; 8] = [0, 1, 2, 4, 8, 16, 32, 64];

/// Each row's code has a slot of its own, so that one harness runs many rows without throwing its
/// translations away between them. Nothing recorded depends on where the code is.
const SLOT_BYTES: usize = 32;
const ROWS_PER_HARNESS: usize = 0x8000;
/// The instruction and the `hlt` after it, and room for a wrong turn.
const INSTRUCTION_LIMIT: u64 = 8;

/// The ways to fill 64 bytes (`fill`): these are drawn, the rest a row asks for.
const SHAPES: u64 = 12;
const SHAPE_RANDOM: u64 = 0;
const SHAPE_BYTES: u64 = 1;
const SHAPE_WORDS: u64 = 2;
const SHAPE_DWORDS: u64 = 3;
const SHAPE_INTEGERS: u64 = 4;
const SHAPE_SMALL: u64 = 5;
const SHAPE_COUNT: u64 = 6;
const SHAPE_POOL: u64 = 7;
const SHAPE_SPARSE: u64 = 8;
const SHAPE_TEXT: u64 = 9;
const SHAPE_UNIFORM: u64 = 10;
const SHAPE_REPEATED: u64 = 11;
const SHAPE_DWORD_INDICES: u64 = 12;
const SHAPE_QWORD_INDICES: u64 = 13;
/// Quadword indices whose upper halves are random, which 32-bit addressing drops.
const SHAPE_QWORD_INDICES_WILD: u64 = 14;
/// An index is from -56 to 55, so that eight times it stays in the window.
const INDEX_RANGE: u64 = 112;
const INDEX_BIAS: i32 = 56;

struct Row {
    code: &'static [u8],
    flags: u8,
    gprs: Vec<(u8, i32)>,
    shaped: Option<(u8, u8)>,
    seed: u32,
    results: Vec<Outcome>,
}

struct Outcome {
    outcome: u8,
    vectors: Vec<(u8, Value)>,
    masks: Vec<(u8, u64)>,
    gprs: Vec<(u8, u64)>,
    rflags: Option<u64>,
    memory: Vec<(usize, &'static [u8])>,
    x87: Option<X87Change>,
}

enum Value {
    Low {
        bytes: &'static [u8],
        upper_zero: bool,
    },
    Dwords(u16, &'static [u8]),
}

struct X87Change {
    fcw: u16,
    fsw: u16,
    ftw: u8,
    registers: Vec<(usize, [u8; 10])>,
}

/// A mnemonic and where its rows are.
struct Section {
    name: &'static str,
    rows: usize,
    bytes: &'static [u8],
}

fn sections(bytes: &'static [u8]) -> Vec<Section> {
    let mut r = Reader { bytes, at: 0 };
    assert_eq!(r.take(4), MAGIC, "not a file of vector forms");
    // The family, model and stepping of the processor that recorded it.
    r.take(3);
    let count = r.u16();
    let sections = (0..count)
        .map(|_| {
            let name_len = r.u8() as usize;
            let name = r.str(name_len);
            let rows = r.u32() as usize;
            let len = r.u32() as usize;
            Section {
                name,
                rows,
                bytes: r.take(len),
            }
        })
        .collect();
    assert_eq!(r.at, bytes.len(), "trailing bytes");
    sections
}

impl Section {
    fn parse(&self) -> Vec<Row> {
        let mut r = Reader {
            bytes: self.bytes,
            at: 0,
        };
        let rows = (0..self.rows).map(|_| Row::parse(&mut r)).collect();
        assert_eq!(r.at, self.bytes.len(), "{}: trailing bytes", self.name);
        rows
    }
}

/// An integer of a register that changed: its low bytes, the rest being zero.
fn short_integer(r: &mut Reader) -> u64 {
    let size = SIZES[r.u8() as usize];
    let mut value = [0; 8];
    value[..size].copy_from_slice(r.take(size));
    u64::from_le_bytes(value)
}

impl Row {
    fn parse(r: &mut Reader) -> Row {
        let len = r.u8() as usize;
        let code = r.take(len);
        let flags = r.u8();
        let gprs = (0..flags >> ROW_GPRS_SHIFT & ROW_GPRS_MASK)
            .map(|_| (r.u8(), r.u32() as i32))
            .collect();
        let shaped = (flags & ROW_SHAPED != 0).then(|| (r.u8(), r.u8()));
        let seed = r.u32();
        let states = r.u8();
        Row {
            code,
            flags,
            gprs,
            shaped,
            seed,
            results: (0..states).map(|_| Outcome::parse(r)).collect(),
        }
    }

    fn compat32(&self) -> bool {
        self.flags & ROW_COMPAT32 != 0
    }
}

impl Outcome {
    fn parse(r: &mut Reader) -> Outcome {
        let outcome = r.u8();
        let has = r.u8();
        let count = |r: &mut Reader, part: u8| if has & part != 0 { r.u8() } else { 0 };
        let vectors = (0..count(r, HAS_VECTORS))
            .map(|_| {
                let register = r.u8();
                let form = r.u8();
                let value = if form == VALUE_DWORDS {
                    let changed = r.u16();
                    Value::Dwords(changed, r.take(4 * changed.count_ones() as usize))
                } else {
                    Value::Low {
                        bytes: r.take(SIZES[(form & VALUE_SIZE) as usize]),
                        upper_zero: form & VALUE_UPPER_ZERO != 0,
                    }
                };
                (register, value)
            })
            .collect();
        let masks = (0..count(r, HAS_MASKS))
            .map(|_| (r.u8(), short_integer(r)))
            .collect();
        let gprs = (0..count(r, HAS_GPRS))
            .map(|_| (r.u8(), short_integer(r)))
            .collect();
        let rflags = (has & HAS_RFLAGS != 0).then(|| r.u16() as u64);
        let memory = (0..count(r, HAS_MEMORY))
            .map(|_| {
                let offset = r.u16() as usize;
                let len = r.u8() as usize;
                (offset, r.take(len))
            })
            .collect();
        let x87 = (has & HAS_X87 != 0).then(|| {
            let (fcw, fsw, ftw, changed) = (r.u16(), r.u16(), r.u8(), r.u8());
            X87Change {
                fcw,
                fsw,
                ftw,
                registers: (0..X87_REGISTERS)
                    .filter(|register| changed >> register & 1 != 0)
                    .map(|register| (register, r.take(10).try_into().unwrap()))
                    .collect(),
            }
        });
        Outcome {
            outcome,
            vectors,
            masks,
            gprs,
            rflags,
            memory,
            x87,
        }
    }
}

/// The state a row starts from, and, after `apply`, the one it must end in.
#[derive(Clone)]
struct State {
    gpr: [u64; 16],
    rflags: u64,
    mxcsr: u32,
    opmask: [u64; 8],
    zmm: [[u8; 64]; 32],
    window: [u8; WINDOW_BYTES],
    fcw: u16,
    fsw: u16,
    ftw: u8,
    /// By physical register.
    st: [[u8; 10]; X87_REGISTERS],
}

struct Draws {
    rng: Rng,
    pool: [u64; 4],
}

impl Draws {
    fn opmask(&mut self) -> u64 {
        let rng = &mut self.rng;
        match rng.next() % 8 {
            0 => 0,
            1 => !0,
            2 => 1 << (rng.next() % 64),
            3 => rng.next() & rng.next(),
            4 => rng.next() | rng.next(),
            5 => rng.next() & 0xff,
            _ => rng.next(),
        }
    }

    /// `N` lanes, each the entry of `table` that four bits of a draw name.
    fn table_lanes<const N: usize, T: Copy>(&mut self, table: &[T; 16]) -> [T; N] {
        let mut draw = 0;
        std::array::from_fn(|i| {
            if i % 16 == 0 {
                draw = self.rng.next();
            }
            table[(draw >> (4 * (i % 16)) & 15) as usize]
        })
    }

    /// Must consume the generator exactly as `fill` in `vector_runner.c` does.
    fn fill(&mut self, shape: u64) -> [u8; 64] {
        const BYTES: [u8; 16] = [
            0x00, 0x01, 0x02, 0x07, 0x08, 0x0f, 0x10, 0x3f, 0x40, 0x7e, 0x7f, 0x80, 0x81, 0xaa,
            0xfe, 0xff,
        ];
        const WORDS: [u16; 16] = [
            0x0000, 0x0001, 0x000f, 0x0010, 0x007f, 0x0080, 0x00ff, 0x0100, 0x7ffe, 0x7fff, 0x8000,
            0x8001, 0xff7f, 0xff80, 0xfffe, 0xffff,
        ];
        const DWORDS: [u32; 16] = [
            0x0000_0000,
            0x0000_0001,
            0x0000_001f,
            0x0000_0020,
            0x0000_7fff,
            0x0000_8000,
            0x0000_ffff,
            0x0001_0000,
            0x7fff_fffe,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            0xffff_7fff,
            0xffff_8000,
            0xffff_fffe,
            0xffff_ffff,
        ];
        let mut out = [0; 64];
        let mut lanes = [0u64; 8];
        match shape {
            SHAPE_RANDOM => lanes = std::array::from_fn(|_| self.rng.next()),
            SHAPE_BYTES => return self.table_lanes(&BYTES),
            SHAPE_WORDS => {
                let words: [u16; 32] = self.table_lanes(&WORDS);
                for (lane, word) in out.as_chunks_mut().0.iter_mut().zip(words) {
                    *lane = word.to_le_bytes();
                }
                return out;
            }
            SHAPE_DWORDS => {
                let dwords: [u32; 16] = self.table_lanes(&DWORDS);
                for (lane, dword) in out.as_chunks_mut().0.iter_mut().zip(dwords) {
                    *lane = dword.to_le_bytes();
                }
                return out;
            }
            SHAPE_INTEGERS => lanes = std::array::from_fn(|_| self.rng.interesting()),
            SHAPE_SMALL => {
                let width = 1 << (self.rng.next() % 4);
                for lane in out.chunks_mut(width) {
                    let value = self.rng.next() % (16 * width as u64 + 3);
                    lane.copy_from_slice(&value.to_le_bytes()[..width]);
                }
                return out;
            }
            SHAPE_COUNT => {
                let kind = self.rng.next() % 8;
                let bits = 8 << (self.rng.next() % 4);
                lanes[0] = match kind {
                    0..3 => self.rng.next() % bits,
                    3..7 => bits + self.rng.next() % 3 - 1,
                    _ => self.rng.interesting(),
                };
                for lane in &mut lanes[1..] {
                    *lane = self.rng.next();
                }
            }
            SHAPE_POOL => {
                let width = 1 << (self.rng.next() % 4);
                let mut draw = 0;
                for (i, lane) in out.chunks_mut(width).enumerate() {
                    if i % 32 == 0 {
                        draw = self.rng.next();
                    }
                    let value = self.pool[(draw >> (2 * (i % 32)) & 3) as usize];
                    lane.copy_from_slice(&value.to_le_bytes()[..width]);
                }
                return out;
            }
            SHAPE_SPARSE => {
                for lane in out.as_chunks_mut().0 {
                    *lane = self.rng.next().to_le_bytes();
                }
                let keep = self.rng.next() & self.rng.next();
                for (i, byte) in out.iter_mut().enumerate() {
                    if keep >> i & 1 == 0 {
                        *byte = 0;
                    }
                }
                return out;
            }
            SHAPE_TEXT => {
                const NUL_AT: usize = 15;
                let letters =
                    std::array::from_fn(|i| if i == NUL_AT { 0 } else { b'a' + (i & 3) as u8 });
                return self.table_lanes(&letters);
            }
            SHAPE_UNIFORM => return [if self.rng.next() & 1 != 0 { 0xff } else { 0 }; 64],
            SHAPE_REPEATED => lanes = [self.rng.interesting(); 8],
            SHAPE_DWORD_INDICES => {
                let indices: [i32; 16] = self.indices();
                for (lane, index) in out.as_chunks_mut().0.iter_mut().zip(indices) {
                    *lane = index.to_le_bytes();
                }
                return out;
            }
            SHAPE_QWORD_INDICES => {
                lanes = self.indices::<8>().map(|index| index as i64 as u64);
            }
            SHAPE_QWORD_INDICES_WILD => {
                lanes = self
                    .indices::<8>()
                    .map(|index| index as u32 as u64 | self.rng.next() << 32);
            }
            _ => panic!("unknown shape {shape}"),
        }
        for (lane, value) in out.as_chunks_mut().0.iter_mut().zip(lanes) {
            *lane = value.to_le_bytes();
        }
        out
    }

    /// Small signed indices, about a quarter of them repeated.
    fn indices<const N: usize>(&mut self) -> [i32; N] {
        let mut values = [0; N];
        for i in 0..N {
            let draw = self.rng.next();
            values[i] = if i > 0 && draw.is_multiple_of(4) {
                values[((draw >> 2) % i as u64) as usize]
            } else {
                ((draw >> 2) % INDEX_RANGE) as i32 - INDEX_BIAS
            };
        }
        values
    }
}

impl State {
    /// Must consume the generator exactly as `derive_state` in `vector_runner.c` does.
    fn derive(row: &Row, seed: u64) -> State {
        let mut rng = Rng(seed);
        let pool = std::array::from_fn(|_| rng.interesting());
        let mut gpr: [u64; 16] = std::array::from_fn(|_| rng.interesting());
        let rflags = rng.next() & ARITH;
        let draw = rng.next();
        let mxcsr = if draw & 1 != 0 {
            MXCSR_RESET
        } else {
            (draw >> 16) as u32 & 0xffff
        };
        let mut draws = Draws { rng, pool };
        let opmask = std::array::from_fn(|_| draws.opmask());
        let zmm = std::array::from_fn(|register| {
            let drawn = draws.rng.next() % SHAPES;
            draws.fill(match row.shaped {
                Some((shaped, shape)) if shaped as usize == register => shape as u64,
                _ => drawn,
            })
        });
        let mut window = [0; WINDOW_BYTES];
        for line in window.as_chunks_mut::<LINE_BYTES>().0 {
            let shape = draws.rng.next() % SHAPES;
            *line = draws.fill(shape);
        }
        let (mut fsw, mut ftw, mut st) = (0, 0, [[0; 10]; X87_REGISTERS]);
        if row.flags & ROW_X87 != 0 {
            fsw = ((draws.rng.next() % X87_REGISTERS as u64) as u16) << FSW_TOP_SHIFT;
            ftw = draws.rng.next() as u8;
            for register in &mut st {
                let shape = draws.rng.next() % SHAPES;
                register[..8].copy_from_slice(&draws.fill(shape)[..8]);
                register[8..].copy_from_slice(&(draws.rng.next() as u16).to_le_bytes());
            }
        }
        for &(register, value) in &row.gprs {
            gpr[register as usize] = value as i64 as u64;
        }
        if row.compat32() {
            gpr = gpr.map(|value| value as u32 as u64);
        }
        State {
            gpr,
            rflags,
            mxcsr,
            opmask,
            zmm,
            window,
            fcw: FCW_RESET,
            fsw,
            ftw,
            st,
        }
    }

    fn apply(&mut self, result: &Outcome) {
        for (register, value) in &result.vectors {
            let register = &mut self.zmm[*register as usize];
            match value {
                Value::Low { bytes, upper_zero } => {
                    register[..bytes.len()].copy_from_slice(bytes);
                    if *upper_zero {
                        register[bytes.len()..].fill(0);
                    }
                }
                Value::Dwords(changed, bytes) => {
                    let changed = (0..16).filter(|lane| changed >> lane & 1 != 0);
                    for (lane, dword) in changed.zip(bytes.as_chunks::<4>().0) {
                        register[4 * lane..4 * lane + 4].copy_from_slice(dword);
                    }
                }
            }
        }
        for &(register, value) in &result.masks {
            self.opmask[register as usize] = value;
        }
        for &(register, value) in &result.gprs {
            self.gpr[register as usize] = value;
        }
        if let Some(rflags) = result.rflags {
            self.rflags = rflags;
        }
        for &(offset, bytes) in &result.memory {
            self.window[offset..offset + bytes.len()].copy_from_slice(bytes);
        }
        if let Some(x87) = &result.x87 {
            (self.fcw, self.fsw, self.ftw) = (x87.fcw, x87.fsw, x87.ftw);
            for &(register, value) in &x87.registers {
                self.st[register] = value;
            }
        }
    }

    fn load(&self, h: &mut Harness) {
        h.cpu.gpr = self.gpr;
        h.cpu.set_eflags_arith(self.rflags);
        for (register, bytes) in self.zmm.iter().enumerate() {
            set_zmm(h, register, bytes);
        }
        h.cpu.opmask = self.opmask;
        h.cpu.mxcsr = self.mxcsr;
        h.cpu.fcw = self.fcw;
        h.cpu.fsw = self.fsw;
        h.cpu.ftw = self.ftw.into();
        h.cpu.st = self.st;
        h.write(WINDOW, &self.window);
    }

    /// Appends how `h` differs from this state.
    fn compare(&self, h: &Harness, differences: &mut Vec<String>) {
        let mut differ = |what: &str, want: String, have: String| {
            differences.push(format!("{what}: hardware {want}, emulator {have}"));
        };
        for (i, name) in GPR_NAMES.iter().enumerate() {
            if h.cpu.gpr[i] != self.gpr[i] {
                differ(
                    name,
                    format!("{:#x}", self.gpr[i]),
                    format!("{:#x}", h.cpu.gpr[i]),
                );
            }
        }
        let rflags = h.cpu.eflags_full() & ARITH;
        if rflags != self.rflags {
            differ(
                "rflags",
                format!("{:#x}", self.rflags),
                format!("{rflags:#x}"),
            );
        }
        if h.cpu.mxcsr != self.mxcsr {
            differ(
                "mxcsr",
                format!("{:#x}", self.mxcsr),
                format!("{:#x}", h.cpu.mxcsr),
            );
        }
        for (i, want) in self.zmm.iter().enumerate() {
            let have = zmm_of(h, i);
            if have != *want {
                differ(&format!("zmm{i}"), hex(want), hex(&have));
            }
        }
        for (i, (want, have)) in self.opmask.iter().zip(h.cpu.opmask).enumerate() {
            if have != *want {
                differ(&format!("k{i}"), format!("{want:#x}"), format!("{have:#x}"));
            }
        }
        let x87 = (h.cpu.fcw, h.cpu.fsw, h.cpu.ftw as u8);
        if x87 != (self.fcw, self.fsw, self.ftw) {
            differ(
                "fcw, fsw, ftw",
                format!("{:x?}", (self.fcw, self.fsw, self.ftw)),
                format!("{x87:x?}"),
            );
        }
        for (i, (want, have)) in self.st.iter().zip(h.cpu.st).enumerate() {
            if have != *want {
                differ(&format!("x87 register {i}"), hex(want), hex(&have));
            }
        }
        let start = PAGES as usize;
        let pages = &h.cpu.ram[start..start + PAGES_BYTES];
        let (before, rest) = pages.split_at(WINDOW_OFFSET);
        let (window, after) = rest.split_at(WINDOW_BYTES);
        if window != self.window {
            let at = (0..WINDOW_BYTES)
                .find(|&at| window[at] != self.window[at])
                .unwrap();
            let line = at..(at + LINE_BYTES).min(WINDOW_BYTES);
            differ(
                &format!("memory from {:#x}", WINDOW + at as u64),
                hex(&self.window[line.clone()]),
                hex(&window[line]),
            );
        }
        if before.iter().chain(after).any(|&byte| byte != 0) {
            differ("memory outside the window", "zero".into(), "written".into());
        }
    }
}

/// A process with the code of `rows` in it, or `None` when `engine` is not available here.
fn harness(rows: &[&Row], compat32: bool, engine: Engine) -> Option<Harness> {
    let mut code = vec![HLT; rows.len() * SLOT_BYTES];
    for (slot, row) in code.chunks_mut(SLOT_BYTES).zip(rows) {
        slot[..row.code.len()].copy_from_slice(row.code);
    }
    let mut h = Harness::new(&code);
    if engine == Engine::Jit && !h.enable_jit() {
        return None;
    }
    h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
    h.cpu.xcr0 = XCR0_SUPPORTED;
    environment::enter_user_process(&mut h, compat32);
    Some(h)
}

/// The differences between one run and the hardware's.
fn replay(h: &mut Harness, slot: usize, row: &Row, start: &State, index: usize) -> Vec<String> {
    let result = &row.results[index];
    start.load(h);
    let base = CODE_BASE + (slot * SLOT_BYTES) as u64;
    h.cpu.rip = base;
    let stop = h.run(INSTRUCTION_LIMIT);
    let mut differences = Vec::new();
    // The end of a case is the `hlt`, which is a #GP in ring 3 like the faults that are recorded:
    // rip tells them apart.
    let (vector, want_rip) = match result.outcome {
        COMPLETED => (VECTOR_GENERAL_PROTECTION, base + row.code.len() as u64),
        vector => (vector, base),
    };
    if !matches!(stop, Stop::Fault { vector: have, error_code: Some(0), .. } if have == vector)
        || h.cpu.rip != want_rip
    {
        differences.push(format!(
            "stop: hardware {} at +{:#x}, emulator {stop:?} at +{:#x}",
            match result.outcome {
                COMPLETED => "completed".into(),
                vector => format!("fault {vector}"),
            },
            want_rip - base,
            h.cpu.rip.wrapping_sub(base)
        ));
        h.cpu.halted = false;
    }
    let mut want = start.clone();
    want.apply(result);
    want.compare(h, &mut differences);
    if !differences.is_empty() {
        // Whatever it wrote outside the window is not the next case's.
        h.write(PAGES, &[0; PAGES_BYTES]);
    }
    differences
}

fn describe(name: &str, row: &Row, index: usize, start: &State) -> String {
    let mut out = format!(
        "{name} {} ({}-bit code), state {index} of seed {:#x}, registers {:x?}, shaped {:?}\n",
        hex(row.code),
        if row.compat32() { 32 } else { 64 },
        row.seed,
        row.gprs,
        row.shaped,
    );
    // The registers the ModRM byte and the prefix could name are not worked out here; the first
    // failures are few enough to look at all that differ.
    let _ = writeln!(
        out,
        "  mxcsr {:#x} rflags {:#x} k {:x?}",
        start.mxcsr, start.rflags, start.opmask
    );
    let _ = writeln!(out, "  gpr {:x?}", start.gpr);
    for (register, bytes) in start.zmm.iter().enumerate() {
        let _ = writeln!(out, "  zmm{register} = {}", hex(bytes));
    }
    out
}

/// Replays rows and returns how many cases there were and the reports of those that failed, by
/// mnemonic.
fn failures(rows: &[(&str, &Row)], engines: &[Engine]) -> (usize, BTreeMap<String, Vec<String>>) {
    let mut cases = 0;
    let mut failed = BTreeMap::<String, Vec<String>>::new();
    for compat32 in [false, true] {
        let rows: Vec<_> = rows
            .iter()
            .filter(|(_, row)| row.compat32() == compat32)
            .collect();
        for rows in rows.chunks(ROWS_PER_HARNESS) {
            let code: Vec<&Row> = rows.iter().map(|(_, row)| *row).collect();
            let mut harnesses: Vec<(Engine, Harness)> = engines
                .iter()
                .filter_map(|&engine| Some((engine, harness(&code, compat32, engine)?)))
                .collect();
            for (slot, (name, row)) in rows.iter().enumerate() {
                for index in 0..row.results.len() {
                    cases += 1;
                    let start = State::derive(row, row.seed as u64 + index as u64);
                    let mut report = String::new();
                    for (engine, h) in &mut harnesses {
                        for line in replay(h, slot, row, &start, index) {
                            let _ = writeln!(report, "    {engine:?}: {line}");
                        }
                    }
                    if !report.is_empty() {
                        let report = describe(name, row, index, &start) + &report;
                        failed.entry(name.to_string()).or_default().push(report);
                    }
                }
            }
        }
    }
    (cases, failed)
}

fn summary(failed: &BTreeMap<String, Vec<String>>, shown: usize) -> String {
    let mut out = String::new();
    for (name, reports) in failed {
        let _ = writeln!(out, "FAIL {name}: {} cases", reports.len());
        for report in reports.iter().take(shown) {
            let _ = writeln!(out, "{report}");
        }
    }
    out
}

/// Replays one of `parts` roughly equal parts of a file on both engines.
#[track_caller]
fn check(bytes: &'static [u8], part: usize, parts: usize) {
    let sections: Vec<(&str, Vec<Row>)> = sections(bytes)
        .iter()
        .skip(part)
        .step_by(parts)
        .map(|section| (section.name, section.parse()))
        .collect();
    let rows: Vec<(&str, &Row)> = sections
        .iter()
        .flat_map(|(name, rows)| rows.iter().map(move |row| (*name, row)))
        .collect();
    assert!(!rows.is_empty(), "an empty part");
    let (_, failed) = failures(&rows, &[Engine::Interpreter, Engine::Jit]);
    assert!(failed.is_empty(), "{}", summary(&failed, 1));
}

/// A test for each part of a file.
macro_rules! parts {
    ($module:ident, $file:literal, $parts:literal: $($name:ident = $part:literal),+ $(,)?) => {
        mod $module {
            static BYTES: &[u8] = include_bytes!(concat!("data/", $file, ".bin"));
            $(#[test]
            fn $name() {
                super::check(BYTES, $part, $parts);
            })+
        }
    };
}

parts!(legacy, "vector_legacy", 3: part_0 = 0, part_1 = 1, part_2 = 2);
parts!(vex, "vector_vex", 4: part_0 = 0, part_1 = 1, part_2 = 2, part_3 = 3);
parts!(evex, "vector_evex", 6: part_0 = 0, part_1 = 1, part_2 = 2, part_3 = 3, part_4 = 4,
       part_5 = 5);
parts!(immediates, "vector_immediates", 3: part_0 = 0, part_1 = 1, part_2 = 2);

parts!(found, "vector_found", 1: all = 0);
parts!(hidden, "vector_hidden", 2: part_0 = 0, part_1 = 1);
parts!(added, "vector_added", 1: all = 0);

/// The same constant as `vector_runner --derive-hash` prints: the recorder and the replay start
/// from the same states.
#[test]
fn state_derivation_matches_the_recorder() {
    const RECORDER_HASH: u64 = 0xa690_41d8_d545_a738;
    let mut bytes = Vec::new();
    for seed in 0..64u8 {
        let row = Row {
            code: &[],
            flags: ROW_X87 | ROW_SHAPED,
            gprs: Vec::new(),
            shaped: Some((seed % 32, (SHAPE_DWORD_INDICES as u8) + seed % 3)),
            seed: 0,
            results: Vec::new(),
        };
        let state = State::derive(&row, seed.into());
        bytes.extend(state.gpr.iter().flat_map(|value| value.to_le_bytes()));
        bytes.extend(state.zmm.as_flattened());
        bytes.extend(state.window);
        bytes.extend(state.opmask.iter().flat_map(|value| value.to_le_bytes()));
        // The first 160 bytes of the FXSAVE image.
        let mut fx = [0; 160];
        fx[0..2].copy_from_slice(&state.fcw.to_le_bytes());
        fx[2..4].copy_from_slice(&state.fsw.to_le_bytes());
        fx[4] = state.ftw;
        fx[24..28].copy_from_slice(&state.mxcsr.to_le_bytes());
        let top = (state.fsw >> FSW_TOP_SHIFT) as usize;
        for i in 0..X87_REGISTERS {
            let register = state.st[(top + i) % X87_REGISTERS];
            fx[32 + 16 * i..][..10].copy_from_slice(&register);
        }
        bytes.extend(fx);
    }
    assert_eq!(fnv(&bytes), RECORDER_HASH);
}

/// Every wrong byte of an expectation must be noticed.
#[test]
fn a_changed_expectation_fails() {
    let section = &sections(include_bytes!("data/vector_evex.bin"))[0];
    let mut rows = section.parse();
    let row = &mut rows[0];
    row.results[0].gprs.push((0, 0x1234_5678_9abc));
    let (cases, failed) = failures(&[("changed", row)], &[Engine::Interpreter]);
    assert_eq!(cases, row.results.len());
    assert_eq!(failed["changed"].len(), 1);
}

/// Replays the file in `UEMULATOR_HWCORPUS_HUNT`, on every host thread.
#[test]
#[ignore = "hunting: hack/hwcorpus/vector.py runs it on freshly recorded rows"]
fn replay_file() {
    let path = std::env::var("UEMULATOR_HWCORPUS_HUNT").expect("vector.py sets the file");
    let shown = std::env::var("UEMULATOR_HWCORPUS_SHOWN").map_or(1, |n| n.parse().unwrap());
    let sections = sections(std::fs::read(path).unwrap().leak());
    let next = AtomicUsize::new(0);
    let total = Mutex::new((0, BTreeMap::new()));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                const SECTIONS_AT_ONCE: usize = 8;
                loop {
                    let first = next.fetch_add(SECTIONS_AT_ONCE, Ordering::Relaxed);
                    if first >= sections.len() {
                        return;
                    }
                    let last = (first + SECTIONS_AT_ONCE).min(sections.len());
                    let parsed: Vec<_> = sections[first..last]
                        .iter()
                        .map(|section| (section.name, section.parse()))
                        .collect();
                    let rows: Vec<_> = parsed
                        .iter()
                        .flat_map(|(name, rows)| rows.iter().map(move |row| (*name, row)))
                        .collect();
                    let (cases, mut failed) = failures(&rows, &[Engine::Interpreter, Engine::Jit]);
                    let mut total = total.lock().unwrap();
                    total.0 += cases;
                    total.1.append(&mut failed);
                }
            });
        }
    });
    let (cases, failed) = total.into_inner().unwrap();
    let count: usize = failed.values().map(Vec::len).sum();
    println!(
        "{}{cases} cases, {count} failed cases",
        summary(&failed, shown)
    );
}
