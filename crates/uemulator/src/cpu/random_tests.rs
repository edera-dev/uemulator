//! Random instructions on random machine state: whatever a guest executes, the library must not
//! panic. A build with overflow checks (`cargo test` without `--release`) also catches address
//! arithmetic that wraps. `UEMULATOR_RANDOM_CASES` runs more than the default, and
//! `UEMULATOR_RANDOM_SEED` other ones.

use super::legacy_support::*;
use super::*;
use crate::testkit::{CODE_BASE, Harness, RSP, SCRATCH, STACK_TOP};
use std::panic::{AssertUnwindSafe, catch_unwind};

const DEFAULT_CASES: u64 = 20_000;
/// A fresh machine this often: building one costs far more than a case.
const CASES_PER_MACHINE: u64 = 200;
const STEPS_PER_CASE: u64 = 4;
const CODE_BYTES: usize = 48;

pub(crate) struct Random(u64);

impl Random {
    pub(crate) fn new(seed: u64) -> Self {
        Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub(crate) fn below(&mut self, limit: u64) -> u64 {
        (self.next() >> 32) % limit
    }

    fn one_in(&mut self, chances: u64) -> bool {
        self.below(chances) == 0
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }

    /// An operand near something that matters: RAM, its end, the ends of the address space, the
    /// canonical boundary, device registers, a small number, or anything.
    pub(crate) fn value(&mut self) -> u64 {
        const EDGES: [u64; 14] = [
            0,
            u64::MAX,
            1 << 31,
            1 << 32,
            1 << 47,
            !0 << 47,
            1 << 56,
            1 << 63,
            crate::testkit::HARNESS_RAM_BYTES as u64,
            0xa_0000,
            0xc000_0000,
            0xfec0_0000,
            0xfed0_0000,
            0xfee0_0000,
        ];
        match self.below(6) {
            0 => self
                .pick(&EDGES)
                .wrapping_add(self.below(64))
                .wrapping_sub(32),
            1 => SCRATCH + self.below(0x2000),
            2 => self.below(0x1_0000),
            3 => 0xfee0_0000 + self.below(0x400),
            4 => 0xc000_0000 + self.below(0x4000_0000),
            _ => self.next(),
        }
    }

    /// Bytes that mostly decode: optional prefixes, an opcode of some map, then anything.
    pub(crate) fn code(&mut self) -> [u8; CODE_BYTES] {
        const PREFIXES: [u8; 11] = [
            0x66, 0xf2, 0xf3, 0x67, 0xf0, 0x64, 0x65, 0x2e, 0x48, 0x4c, 0x41,
        ];
        let mut code: [u8; CODE_BYTES] = core::array::from_fn(|_| self.next() as u8);
        let mut at = 0;
        while self.one_in(3) && at < 4 {
            code[at] = self.pick(&PREFIXES);
            at += 1;
        }
        let map: &[u8] = match self.below(8) {
            0..=2 => &[],
            3..=5 => &[0x0f],
            6 => &[0x0f, 0x01],
            _ => &[0x0f, 0x38],
        };
        code[at..at + map.len()].copy_from_slice(map);
        code
    }
}

pub(crate) fn cases(default: u64) -> (u64, u64) {
    let read = |name: &str| std::env::var(name).ok().and_then(|text| text.parse().ok());
    (
        read("UEMULATOR_RANDOM_CASES").unwrap_or(default),
        read("UEMULATOR_RANDOM_SEED").unwrap_or(1),
    )
}

fn machine(random: &mut Random) -> Harness {
    match random.below(5) {
        0 => Harness::real(&[0xf4]),
        1 => {
            let mut h = protected32(&[0xf4]);
            install_legacy_tss(&mut h, KERNEL_STACK as u32, LEGACY_DS);
            h
        }
        _ => {
            let mut h = Harness::new(&[0xf4]);
            make_identity_map_user_accessible(&mut h);
            h
        }
    }
}

fn scramble(h: &mut Harness, random: &mut Random) {
    h.cpu.halted = false;
    h.cpu.wait_for_sipi = false;
    for register in 0..h.cpu.gpr.len() {
        h.cpu.gpr[register] = random.value();
    }
    if random.one_in(2) {
        h.cpu.gpr[RSP] = STACK_TOP - random.below(64);
    }
    // MSR numbers and ports
    match random.below(4) {
        0 => h.cpu.gpr[1] = 0xc000_0000 + random.below(0x3000),
        1 => h.cpu.gpr[1] = 0xc001_0000 + random.below(0x2000),
        2 => h.cpu.gpr[1] = random.below(0x1000),
        _ => {}
    }
    if random.one_in(2) {
        h.cpu.gpr[2] = random.below(0x1000);
    }
    if random.one_in(4) {
        for _ in 0..32 {
            let at = SCRATCH + random.below(0x2000 / 8) * 8;
            let value = random.value();
            h.write_u64(at, value);
        }
    }
    let tables = [&mut h.cpu.gdtr, &mut h.cpu.idtr];
    for table in tables {
        if random.one_in(6) {
            table.base = random.value();
            table.limit = random.next() as u16;
        }
    }
    for segment in [&mut h.cpu.tr, &mut h.cpu.ldtr] {
        if random.one_in(6) {
            segment.base = random.value();
            segment.limit = random.next() as u32 >> random.below(32);
        }
    }
    if h.cpu.is_long64() {
        for segment in [SEG_FS, SEG_GS] {
            h.cpu.seg[segment].base = random.value();
        }
        let user = random.one_in(3);
        h.cpu.set_cpl(if user { USER_CPL } else { 0 });
        h.cpu.xcr0 = random.pick(&[1, 3, 7, 0xe7, 0x2e7]);
        let cr4 = sys::CR4_OSFXSR | sys::CR4_OSXSAVE | random.pick(&[0, sys::CR4_PKE]);
        h.cpu.cr4 |= cr4;
        if random.one_in(2) {
            h.cpu.efer |= svm::EFER_SVME;
        }
    }
}

#[test]
fn random_instructions_never_panic() {
    let (cases, seed) = cases(DEFAULT_CASES);
    let mut random = Random::new(seed);
    let mut failures = std::collections::BTreeMap::<String, String>::new();
    let mut h = machine(&mut random);
    for case in 0..cases {
        if case % CASES_PER_MACHINE == 0 {
            h = machine(&mut random);
        }
        scramble(&mut h, &mut random);
        let code = random.code();
        let at = if h.cpu.cr0 & CR0_PE == 0 {
            crate::testkit::REAL_CODE
        } else {
            CODE_BASE
        };
        h.write(at, &code);
        h.cpu.flush_decode();
        h.cpu.rip = at;
        let before = format!(
            "case {case}: {code:02x?} cpl {} cr0 {:#x} cr4 {:#x} efer {:#x} gpr {:x?}",
            h.cpu.cpl, h.cpu.cr0, h.cpu.cr4, h.cpu.efer, h.cpu.gpr
        );
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            h.run(STEPS_PER_CASE);
        }));
        // An instruction that turned paging off, moved the tables or loaded segments leaves a
        // machine the next case cannot start on.
        let usable = h.cpu.seg[SEG_CS].base == 0 && h.cpu.eflags & flags::VM == 0;
        if let Err(panic) = outcome {
            let message = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()))
                .unwrap_or_default();
            failures.entry(message).or_insert(before);
            h = machine(&mut random);
        } else if !usable || random.one_in(20) {
            h = machine(&mut random);
        }
    }
    for (message, case) in &failures {
        println!("{message}\n  {case}");
    }
    assert!(failures.is_empty(), "{} distinct panics", failures.len());
}
