//! Segmented cases: 16-, 32- and 64-bit code started with chosen selectors and an LDT, and
//! compared on every segment register besides the usual state. `hack/hwcorpus/segments.h` is the
//! recorder's half and describes the overrides.

use super::Reader;
use super::environment::{GDT_LINEAR, LDT_OFFSET};
use crate::cpu::test_support::GDT_BASE;
use crate::cpu::{SEG_CS, SEG_DS, SEG_ES, SEG_FS, SEG_GS, SEG_SS, Seg};
use crate::testkit::{CODE_BASE, Harness};

/// The first of the overrides 20-29.
pub(super) const OVERRIDE_SELECTORS: u8 = 20;
const OVERRIDE_FS_GS: u8 = 21;
const OVERRIDE_LDT: u8 = 22;
pub(super) const OVERRIDE_LAST: u8 = OVERRIDE_LDT + LDT_ENTRIES as u8 - 1;
const LDT_ENTRIES: usize = 8;
const DESCRIPTOR_BYTES: usize = 8;

/// A source that starts with this holds what the host did but is not compared; the reason follows.
pub(super) const NOT_COMPARED: &str = "# not compared: ";

/// The order of the selectors, in the overrides and in a record.
const REGISTERS: [(usize, &str); 6] = [
    (SEG_CS, "cs"),
    (SEG_SS, "ss"),
    (SEG_DS, "ds"),
    (SEG_ES, "es"),
    (SEG_FS, "fs"),
    (SEG_GS, "gs"),
];

/// The segmentation state a case starts from.
#[derive(Clone, Copy, Default)]
pub(super) struct SegmentStart {
    selectors: [u16; 6],
    ldt: [u64; LDT_ENTRIES],
}

impl SegmentStart {
    pub(super) fn apply(&mut self, override_number: u8, value: u64) {
        let selector = |n: u32| (value >> (16 * n)) as u16;
        match override_number {
            OVERRIDE_SELECTORS => self.selectors[..4].copy_from_slice(&[
                selector(0),
                selector(1),
                selector(2),
                selector(3),
            ]),
            OVERRIDE_FS_GS => {
                self.selectors[4..].copy_from_slice(&[selector(0), selector(1)]);
            }
            _ => self.ldt[(override_number - OVERRIDE_LDT) as usize] = value,
        }
    }

    /// Loads the LDT and the segment registers of `h`, which `enter_user_process` prepared, and
    /// makes `rip` the offset in CS of the linear address it holds.
    pub(super) fn enter(&self, h: &mut Harness) {
        for (index, descriptor) in self.ldt.iter().enumerate() {
            let address = GDT_BASE + LDT_OFFSET + (index * DESCRIPTOR_BYTES) as u64;
            h.write_u64(address, *descriptor);
        }
        h.cpu.ldtr = Seg {
            base: GDT_LINEAR + LDT_OFFSET,
            limit: (LDT_ENTRIES * DESCRIPTOR_BYTES - 1) as u32,
            ..Seg::default()
        };
        for ((register, name), selector) in REGISTERS.into_iter().zip(self.selectors) {
            let null = selector & !3 == 0;
            h.cpu.seg[register] = if null {
                Seg {
                    sel: selector,
                    ..Seg::default()
                }
            } else {
                h.cpu
                    .load_desc_seg(selector, true)
                    .unwrap_or_else(|_| panic!("the case starts with a bad {name} {selector:#x}"))
            };
        }
        h.cpu.rip -= h.cpu.seg[SEG_CS].base;
        h.cpu.flush_decode();
    }
}

/// The end of a segmented case's record.
pub(super) struct SegmentEnd {
    selectors: [u16; 6],
    fs_base: u64,
    gs_base: u64,
}

impl SegmentEnd {
    pub(super) fn parse(r: &mut Reader) -> Self {
        SegmentEnd {
            selectors: std::array::from_fn(|_| r.u16()),
            fs_base: r.u64(),
            gs_base: r.u64(),
        }
    }

    pub(super) fn compare(&self, h: &Harness, differences: &mut Vec<String>) {
        let mut compare = |name: &str, want: u64, have: u64| {
            if want != have {
                differences.push(format!("{name}: hardware {want:#x}, emulator {have:#x}"));
            }
        };
        for ((register, name), want) in REGISTERS.into_iter().zip(self.selectors) {
            // The return from the recorder's fault to ring 3 makes selectors 1 to 3 zero in ds, es,
            // fs and gs (SDM vol. 2, IRET: a register whose DPL is below the new CPL), so which
            // null selector the case left is not known. The cases read it back themselves.
            let known = |selector: u16| match selector {
                0..=3 => 0,
                _ => selector as u64,
            };
            compare(name, known(want), known(h.cpu.seg[register].sel));
        }
        compare("fs base", self.fs_base, h.cpu.seg[SEG_FS].base);
        compare("gs base", self.gs_base, h.cpu.seg[SEG_GS].base);
    }
}

/// The linear address of `rip`, for looking at the instruction there.
pub(super) fn linear_rip(h: &Harness) -> usize {
    if h.cpu.is_long64() {
        h.cpu.rip as usize
    } else {
        h.cpu.seg[SEG_CS].base.wrapping_add(h.cpu.rip) as u32 as usize
    }
}

/// A data file that lost its segment records would compare nothing and pass.
#[test]
fn a_wrong_selector_or_base_is_a_difference() {
    let mut h = Harness::new(&[]);
    super::environment::enter_user_process(&mut h, false);
    let mut start = SegmentStart::default();
    const USER_CS: u64 = 0x33;
    const USER_DS: u64 = 0x2b;
    start.apply(OVERRIDE_SELECTORS, USER_CS | USER_DS << 16);
    start.enter(&mut h);
    assert_eq!(h.cpu.rip, CODE_BASE);
    let same = SegmentEnd {
        selectors: [USER_CS as u16, USER_DS as u16, 0, 0, 0, 0],
        fs_base: 0,
        gs_base: 0,
    };
    let mut differences = Vec::new();
    same.compare(&h, &mut differences);
    assert_eq!(differences, Vec::<String>::new());
    let other = SegmentEnd {
        selectors: [USER_CS as u16, USER_DS as u16, 0, USER_DS as u16, 0, 0],
        fs_base: 0,
        gs_base: 1,
    };
    other.compare(&h, &mut differences);
    assert_eq!(differences.len(), 2, "{differences:?}");
}
