//! Randomized control-flow differential test: programs of instructions drawn from the whole
//! opcode space the generators lower (not only the templates of `diff_random`), cut up by forward
//! and backward branches, calls and self-modifying stores, over a window of pages that are
//! scattered in RAM, read-only, not present, user or supervisor. It is there for what a
//! straight-line test cannot reach: joins whose arms leave different flags, deferred records and
//! cached vector registers, faults and TLB misses on one arm, and blocks entered at every offset.
//!
//! Each program runs several times on one interpreter and one JIT, in lockstep: the JIT runs
//! until it stops (a fault, the `hlt`, or a random deadline), the interpreter runs the same
//! number of instructions, and everything observable is compared (`Lockstep::compare`). A fault
//! is not delivered: the run goes on after the faulting instruction or the next round begins.
//!
//! The normal suite runs a few fixed seeds of each configuration. To hunt, run the ignored test:
//!
//! ```text
//! UEMULATOR_FUZZ_SECONDS=600 UEMULATOR_FUZZ_SEED=1 cargo test --release -p uemulator --lib -- \
//!     --ignored --nocapture diff_fuzz::hunt
//! ```
//!
//! A failure is reduced to the items that matter and printed as bytes, a register file and the
//! difference (disassemble with `objdump -D -b binary -m i386:x86-64`).

use super::diff_float::host_compares_flag_denormals_beside_nans;
use super::diff_tests::{Rng, without_bit_count_instructions};
use super::diff_vector_forms::host_shifts_by_half_a_count;
use crate::cpu::cet::{CET_SH_STK_EN, CR4_CET};
use crate::cpu::decode::{self, CodeMode, DecodeErr};
use crate::cpu::exception::{
    VECTOR_GENERAL_PROTECTION, VECTOR_INVALID_OPCODE, VECTOR_PAGE_FAULT, VECTOR_STACK_FAULT,
};
use crate::cpu::flags::{AC, ARITH, DF};
use crate::cpu::legacy_support::{enter_protected32, enter_ring3};
use crate::cpu::test_support::{FOUR_MIB, LegacyTables, PTE_P, PTE_U, PTE_W};
use crate::cpu::xsave::{XCR0_AVX512, XCR0_SUPPORTED};
use crate::cpu::{SEG_FS, SEG_GS, Seg};
use crate::testkit::*;
use std::collections::VecDeque;

mod guest;
mod memory;
#[cfg(all(target_arch = "x86_64", unix))]
mod native;
mod shapes;
mod system;
use shapes::Route;

const PAGE: u64 = 4096;
const PTE_ACCESSED: u64 = 1 << 5;
const PTE_DIRTY: u64 = 1 << 6;
const PTE_LARGE: u64 = 1 << 7;
const PTE_ADDRESS: u64 = 0x000f_ffff_ffff_f000;
const CR0_TASK_SWITCHED: u64 = 1 << 3;
const CR0_WRITE_PROTECT: u64 = 1 << 16;
const CR4_OSFXSR: u64 = 1 << 9;
const CR4_OSXSAVE: u64 = 1 << 18;
const CR4_SMAP: u64 = 1 << 21;

/// The data window: `WINDOW_PAGES` pages with rights of their own, mapped a second time where
/// every page falls in the same soft-TLB slot as in the first (`cpu::TLB_ENTRIES_PER_MODE` pages
/// further), so accesses through both evict each other. Below 2 GiB, for 32-bit code and absolute
/// addressing.
const WINDOW: u64 = 0x4000_0000;
const WINDOW_AGAIN: u64 = WINDOW + crate::cpu::TLB_ENTRIES_PER_MODE as u64 * PAGE;
/// And a third time, with `Config::memory`: a slot has room for two pages.
const WINDOW_THIRD: u64 = WINDOW + 2 * (WINDOW_AGAIN - WINDOW);
const WINDOW_PAGES: u64 = 64;
/// The physical pages the window maps, and its page table in 64-bit mode.
const WINDOW_PHYS: u64 = 0x60_0000;
const WINDOW_TABLE: u64 = 0x70_0000;
/// What a page-directory entry maps in long mode. Everything below `CODE_AREA` is unmapped, or a
/// stray store could change the page tables under the TLB, which each engine would see at another
/// time.
const PDE_SPAN: u64 = 2 << 20;
/// The last pages of the window are shadow stacks when CET is on (supervisor, then user).
const SHADOW_PAGES: u64 = 2;

/// The window's device pages (`Config::devices`), the last one read-only. What a program reads
/// from them depends on the instruction count at that very access, so a slow path that has not
/// paid the instructions before it shows. The registers are 32 bits wide, so one that takes more
/// than its operand from the device shows too.
const DEVICE_PAGES: [u64; 3] = [2, 9, 10];
const APIC_BASE: u64 = 0xfee0_0000;
const APIC_PAGE_REGISTERS: std::ops::Range<u32> = 0..0x400;
const APIC_REGISTER_STRIDE: usize = 0x10;
const APIC_ID: u32 = 0x20;
const APIC_TIMER_INITIAL: u32 = 0x380;
const APIC_TIMER_CURRENT: u32 = 0x390;
const APIC_TIMER_DIVIDE: u32 = 0x3e0;
const APIC_DIVIDE_BY_1: u32 = 0xb;

/// Programs go one after another into this many slots of the code area before the harnesses are
/// replaced, so the caches carry other programs' blocks too.
const CODE_AREA: u64 = CODE_BASE & !(PAGE - 1);
const CODE_SLOT_BYTES: u64 = 8 * PAGE;
const CODE_SLOTS: u64 = 48;
/// The code area again: programs run from here too (blocks are position independent), and some
/// self-modifying stores go through the mapping the code does not run at.
const CODE_ALIAS: u64 = 0x5000_0000;

/// #DB, from a stray popf that set TF: the rest of the round would be single steps.
const VECTOR_DEBUG: u8 = 1;

const ROUNDS: u64 = 12;
const ROUND_BUDGET: u64 = 1500;
/// How often a round starts its program again with `Config::repeats`.
const REPEATS: u32 = 8;
/// Stops of one round, after which it is over whatever is left of the budget.
const MAX_STOPS: usize = 40;

const TRAILING_HALTS: usize = 16;

const PROGRAM_ITEMS: usize = 44;
const FUNCTIONS: usize = 2;
const FUNCTION_ITEMS: usize = 7;

const RSP_NUMBER: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Config {
    /// Flat 32-bit code with 32-bit paging instead of long mode.
    legacy: bool,
    /// CR4.SMAP, with the code on supervisor pages (long mode) and `stac`/`clac` in programs.
    smap: bool,
    /// Rounds run at CPL 0 and 3 in turn, from the same blocks.
    user: bool,
    shadow_stack: bool,
    vectors: bool,
    /// Most of the vector instructions are floating point, and MXCSR changes more often.
    floats: bool,
    /// Both engines order guest accesses as they do with several vCPUs (`Cpu::ordered_memory`).
    ordered: bool,
    /// Mostly instructions that write, keep or read flags (`Generator::flag_instruction`).
    flags: bool,
    /// Many of the vector instructions come as sequences the generators know as a whole
    /// (`Generator::sequence`).
    sequences: bool,
    /// Some instructions the general mix has none of (`Generator::uncommon`).
    uncommon: bool,
    /// Pages of the window are the local APIC, its timer counting (`Machine::arm_timer`).
    devices: bool,
    /// Many instructions come in the runs of `shapes.rs`, and calls and jumps by its detours.
    shapes: bool,
    /// 32-bit code with FS and GS limits that some accesses exceed, and more accesses through
    /// them. The other segments stay flat: with any other the JIT runs nothing.
    segments: bool,
    /// Interrupts, system calls, privileged instructions and pages that change (`system.rs`).
    /// 64-bit code without shadow stacks only.
    system: bool,
    /// Many instructions in the encodings random bits seldom make (`Generator::rare_form`).
    rare_forms: bool,
    /// Runs of accesses through rsp and pointers to pages that share a TLB slot, with changes to
    /// the pages in between (`memory.rs`).
    memory: bool,
    /// Runs as an SVM guest whose nested pages miss rights (`guest.rs`).
    guest: bool,
    /// Only the JIT's machine is a guest, which must make no difference.
    /// One it may make, so rare that nothing looks for it: a `rep stos` that has overwritten
    /// itself is fetched again after a #VMEXIT, and without one runs to its end.
    transparent: bool,
    /// `system` programs also return and call with the frames of `system::far_transfer`.
    far_transfers: bool,
    /// Runs the program over and over in a round, with nothing flushed or rewritten in between,
    /// at the addresses whose mapping it changes: what the JIT remembers of where jumps led is
    /// still there when it goes stale. A store to code, or a flush, would have emptied it.
    repeats: bool,
    /// With `floats`: operands and MXCSR are mostly such that the JITs compute in line, which a
    /// packed instruction does only if every lane allows it, and more FMA, AES and pclmulqdq.
    ordinary_floats: bool,
}

/// A (configuration, seed) names a program in reports: add configurations at the end, and draw
/// nothing more from the random numbers of the ones there are.
const CONFIGS: [Config; 50] = {
    const PLAIN: Config = Config {
        legacy: false,
        smap: false,
        user: false,
        shadow_stack: false,
        vectors: false,
        floats: false,
        ordered: false,
        flags: false,
        sequences: false,
        uncommon: false,
        devices: false,
        shapes: false,
        segments: false,
        system: false,
        rare_forms: false,
        memory: false,
        guest: false,
        transparent: false,
        far_transfers: false,
        repeats: false,
        ordinary_floats: false,
    };
    [
        PLAIN,
        Config {
            vectors: true,
            ..PLAIN
        },
        Config {
            user: true,
            vectors: true,
            ..PLAIN
        },
        Config {
            smap: true,
            ..PLAIN
        },
        Config {
            shadow_stack: true,
            user: true,
            ..PLAIN
        },
        Config {
            legacy: true,
            ..PLAIN
        },
        Config {
            legacy: true,
            vectors: true,
            user: true,
            ..PLAIN
        },
        Config {
            smap: true,
            vectors: true,
            shadow_stack: true,
            ..PLAIN
        },
        Config {
            vectors: true,
            floats: true,
            user: true,
            ..PLAIN
        },
        Config {
            legacy: true,
            vectors: true,
            floats: true,
            ..PLAIN
        },
        Config {
            vectors: true,
            sequences: true,
            user: true,
            ..PLAIN
        },
        Config {
            legacy: true,
            vectors: true,
            sequences: true,
            ..PLAIN
        },
        Config {
            vectors: true,
            uncommon: true,
            user: true,
            ..PLAIN
        },
        Config {
            vectors: true,
            uncommon: true,
            devices: true,
            user: true,
            ..PLAIN
        },
        Config {
            legacy: true,
            devices: true,
            ..PLAIN
        },
        Config {
            shapes: true,
            ..PLAIN
        },
        Config {
            shapes: true,
            vectors: true,
            user: true,
            ..PLAIN
        },
        Config {
            shapes: true,
            vectors: true,
            smap: true,
            shadow_stack: true,
            ..PLAIN
        },
        Config {
            shapes: true,
            legacy: true,
            vectors: true,
            user: true,
            ..PLAIN
        },
        Config {
            shapes: true,
            legacy: true,
            segments: true,
            ..PLAIN
        },
        Config {
            shapes: true,
            vectors: true,
            devices: true,
            ..PLAIN
        },
        Config {
            system: true,
            ..PLAIN
        },
        Config {
            system: true,
            shapes: true,
            user: true,
            vectors: true,
            ..PLAIN
        },
        Config {
            system: true,
            shapes: true,
            smap: true,
            ..PLAIN
        },
        Config {
            rare_forms: true,
            vectors: true,
            user: true,
            ..PLAIN
        },
        Config {
            rare_forms: true,
            shapes: true,
            vectors: true,
            smap: true,
            ..PLAIN
        },
        Config {
            memory: true,
            system: true,
            user: true,
            ..PLAIN
        },
        Config {
            memory: true,
            system: true,
            smap: true,
            vectors: true,
            ..PLAIN
        },
        Config {
            memory: true,
            smap: true,
            vectors: true,
            ..PLAIN
        },
        Config {
            memory: true,
            legacy: true,
            vectors: true,
            user: true,
            ..PLAIN
        },
        Config {
            memory: true,
            shadow_stack: true,
            user: true,
            ..PLAIN
        },
        Config {
            memory: true,
            devices: true,
            vectors: true,
            ordered: true,
            ..PLAIN
        },
        Config {
            guest: true,
            memory: true,
            vectors: true,
            user: true,
            ..PLAIN
        },
        Config {
            guest: true,
            shapes: true,
            vectors: true,
            ..PLAIN
        },
        Config {
            guest: true,
            legacy: true,
            shapes: true,
            vectors: true,
            ..PLAIN
        },
        Config {
            guest: true,
            shadow_stack: true,
            shapes: true,
            smap: true,
            ..PLAIN
        },
        Config {
            far_transfers: true,
            system: true,
            user: true,
            ..PLAIN
        },
        Config {
            far_transfers: true,
            system: true,
            shapes: true,
            vectors: true,
            ..PLAIN
        },
        Config {
            guest: true,
            system: true,
            user: true,
            ..PLAIN
        },
        Config {
            guest: true,
            system: true,
            memory: true,
            shapes: true,
            vectors: true,
            far_transfers: true,
            ..PLAIN
        },
        Config {
            guest: true,
            transparent: true,
            system: true,
            user: true,
            ..PLAIN
        },
        Config {
            guest: true,
            transparent: true,
            memory: true,
            shadow_stack: true,
            smap: true,
            vectors: true,
            ..PLAIN
        },
        Config {
            guest: true,
            transparent: true,
            legacy: true,
            shapes: true,
            vectors: true,
            ..PLAIN
        },
        Config {
            guest: true,
            transparent: true,
            system: true,
            memory: true,
            shapes: true,
            vectors: true,
            far_transfers: true,
            ..PLAIN
        },
        Config {
            repeats: true,
            system: true,
            shapes: true,
            user: true,
            ..PLAIN
        },
        Config {
            repeats: true,
            system: true,
            shapes: true,
            vectors: true,
            far_transfers: true,
            user: true,
            ..PLAIN
        },
        Config {
            repeats: true,
            system: true,
            shapes: true,
            user: true,
            guest: true,
            transparent: true,
            ..PLAIN
        },
        Config {
            repeats: true,
            system: true,
            user: true,
            guest: true,
            ..PLAIN
        },
        Config {
            ordinary_floats: true,
            floats: true,
            vectors: true,
            user: true,
            ..PLAIN
        },
        Config {
            ordinary_floats: true,
            floats: true,
            vectors: true,
            flags: true,
            shapes: true,
            ..PLAIN
        },
    ]
};

#[derive(Clone, Debug)]
enum Item {
    /// Deleted by the reducer: no bytes.
    Nothing,
    Raw(Vec<u8>),
    /// A branch to the start of another item. `near` asks for the 32-bit displacement form even
    /// where the short one reaches.
    Jcc {
        condition: u8,
        target: usize,
        near: bool,
    },
    /// `jrcxz`/`jecxz`, or one of the `loop`s; becomes nothing if the target is out of its reach.
    CountBranch {
        opcode: u8,
        target: usize,
    },
    Jmp {
        target: usize,
        near: bool,
    },
    Call {
        target: usize,
    },
    /// Loads the address of `target` into a register and jumps or calls through it.
    Indirect {
        target: usize,
        register: u8,
        call: bool,
    },
    /// Loads the address of `target` into a register and gets there by `route`.
    Detour {
        target: usize,
        register: u8,
        route: Route,
    },
    /// Stores `value` over the last bytes of item `target` (its immediate, if it has one).
    Patch {
        target: usize,
        value: u32,
        byte: bool,
        through_alias: bool,
    },
    /// `Patch` through rsp, which `register` keeps meanwhile.
    StackPatch {
        target: usize,
        value: u32,
        access: memory::StackAccess,
        register: u8,
        through_alias: bool,
    },
    /// Points a page of the program in the alias mapping at the original or the twin
    /// (`system::remap_code`).
    RemapCode {
        page: u8,
        twin: bool,
        user: bool,
    },
}

struct Program {
    items: Vec<Item>,
    legacy: bool,
}

impl Program {
    /// The bytes with the first one at linear address `base`, and where each item starts.
    fn assemble(&self, base: u64) -> (Vec<u8>, Vec<usize>) {
        let count = self.items.len();
        // Branches start out short and only ever grow, so this settles.
        let mut long = vec![false; count];
        loop {
            let mut code = Vec::new();
            let mut starts = Vec::with_capacity(count + 1);
            for (index, item) in self.items.iter().enumerate() {
                starts.push(code.len());
                code.extend(self.encode(item, long[index], None));
            }
            starts.push(code.len());
            let mut grew = false;
            for (index, item) in self.items.iter().enumerate() {
                let target = match item {
                    Item::Jcc { target, .. }
                    | Item::Jmp { target, .. }
                    | Item::CountBranch { target, .. } => *target,
                    _ => continue,
                };
                let distance = starts[target] as i64 - starts[index + 1] as i64;
                if i8::try_from(distance).is_err() && !long[index] {
                    long[index] = true;
                    grew = true;
                }
            }
            if grew {
                continue;
            }
            let mut code = Vec::new();
            for (index, item) in self.items.iter().enumerate() {
                code.extend(self.encode(item, long[index], Some((index, &starts, base))));
            }
            return (code, starts);
        }
    }

    fn encode(&self, item: &Item, long: bool, place: Option<(usize, &Vec<usize>, u64)>) -> Vec<u8> {
        let relative = |target: usize| -> i32 {
            place.map_or(0, |(index, starts, _)| {
                starts[target] as i32 - starts[index + 1] as i32
            })
        };
        let absolute = |target: usize| -> u32 {
            place.map_or(0, |(_, starts, base)| (base + starts[target] as u64) as u32)
        };
        // The address of the last `width` bytes of `target` in the mapping the code runs at, or in
        // the other one.
        let last_bytes = |target: usize, width: usize, through_alias: bool| -> u64 {
            place.map_or(0, |(_, starts, base)| {
                let here = base + starts[target + 1] as u64 - width as u64;
                let other = if here >= CODE_ALIAS {
                    here - CODE_ALIAS + CODE_AREA
                } else {
                    here - CODE_AREA + CODE_ALIAS
                };
                if through_alias { other } else { here }
            })
        };
        let with = |opcode: &[u8], tail: &[u8]| [opcode, tail].concat();
        // `transfer` behind an instruction that loads the address of `target` into `register`.
        let through_register = |target: usize, register: u8, transfer: &[u8]| {
            if self.legacy {
                // mov r32, imm32
                let load = with(&[0xb8 | register], &absolute(target).to_le_bytes());
                with(&load, transfer)
            } else {
                // lea r64, [rip + disp]
                let displacement = relative(target) + transfer.len() as i32;
                let load = with(
                    &[0x48, 0x8d, register << 3 | 5],
                    &displacement.to_le_bytes(),
                );
                with(&load, transfer)
            }
        };
        match *item {
            Item::Nothing => vec![],
            Item::Raw(ref bytes) => bytes.clone(),
            Item::Jcc {
                condition,
                target,
                near,
            } => {
                if near || long {
                    with(&[0x0f, 0x80 | condition], &relative(target).to_le_bytes())
                } else {
                    vec![0x70 | condition, relative(target) as u8]
                }
            }
            Item::CountBranch { opcode, target } => {
                if long {
                    vec![]
                } else {
                    vec![opcode, relative(target) as u8]
                }
            }
            Item::Jmp { target, near } => {
                if near || long {
                    with(&[0xe9], &relative(target).to_le_bytes())
                } else {
                    vec![0xeb, relative(target) as u8]
                }
            }
            Item::Call { target } => with(&[0xe8], &relative(target).to_le_bytes()),
            Item::Indirect {
                target,
                register,
                call,
            } => {
                let transfer = [0xff, if call { 0xd0 } else { 0xe0 } | register];
                through_register(target, register, &transfer)
            }
            Item::Detour {
                target,
                register,
                route,
            } => through_register(target, register, &route.encode(self.legacy, register)),
            Item::RemapCode { page, twin, user } => {
                let base = place.map_or(CODE_AREA, |(_, _, base)| base);
                system::remap_code(base, page, twin, user)
            }
            Item::StackPatch {
                target,
                value,
                access,
                register,
                through_alias,
            } => {
                let immediate = last_bytes(target, 4, through_alias);
                access.encode(self.legacy, register, immediate, value)
            }
            Item::Patch {
                target,
                value,
                byte,
                through_alias,
            } => {
                let opcode = if byte { 0xc6 } else { 0xc7 };
                let width = if byte { 1 } else { 4 };
                let immediate = &value.to_le_bytes()[..width];
                let patched = |starts: &Vec<usize>| starts[target + 1] as i64 - width as i64;
                if self.legacy || through_alias {
                    let address = last_bytes(target, width, through_alias) as u32;
                    let form: &[u8] = if self.legacy { &[0x05] } else { &[0x04, 0x25] };
                    [&[opcode], form, &address.to_le_bytes(), immediate].concat()
                } else {
                    let displacement = place.map_or(0, |(index, starts, _)| {
                        (patched(starts) - starts[index + 1] as i64) as i32
                    });
                    [&[opcode, 0x05], &displacement.to_le_bytes()[..], immediate].concat()
                }
            }
        }
    }
}

/// How a program uses the general registers. Nothing keeps an instruction from overwriting a
/// pointer: accesses through it then fault, which is a case too, and the next round reloads it.
struct Roles {
    pointers: Vec<u8>,
    index: u8,
    data: Vec<u8>,
}

struct Generator<'a> {
    rng: Rng,
    config: Config,
    roles: Roles,
    probe: &'a mut Probe,
    /// What is left of a sequence, for the next items.
    pending: VecDeque<Step>,
    /// The items with a `Step::LoopStart` whose `Step::LoopEnd` is still to come.
    loop_starts: Vec<usize>,
}

/// An item of a sequence (`Generator::sequence`, `Generator::shape`).
enum Step {
    Code(Vec<u8>),
    /// The first instruction of a loop.
    LoopStart(Vec<u8>),
    /// The branch to it.
    LoopEnd(Back),
    /// A jcc over the next `count` items.
    Skip {
        condition: u8,
        count: usize,
    },
}

/// The branch at the end of a loop.
enum Back {
    /// A jcc.
    Condition(u8),
    /// `loop`, `loope` or `loopne`, by opcode.
    Count(u8),
}

/// An interpreter that says whether an encoding is an instruction.
struct Probe {
    machine: Machine,
    mode: CodeMode,
    host_flags_wrongly: bool,
    host_shifts_wrongly: bool,
}

impl Probe {
    fn new(config: Config) -> Probe {
        Probe {
            machine: Machine::new(config, MACHINE_SEED),
            mode: if config.legacy {
                CodeMode::Bits32
            } else {
                CodeMode::Long64
            },
            host_flags_wrongly: host_compares_flag_denormals_beside_nans(),
            host_shifts_wrongly: host_shifts_by_half_a_count(),
        }
    }

    /// Whether the instruction is one Rosetta runs in another way than a CPU, which generated
    /// code then shows.
    fn host_gets_wrong(&self, bytes: &[u8]) -> bool {
        const OPCODE_BITS: u16 = 0xfff;
        const COMPARE_FLOATS: u16 = 0x1c2;
        /// cmpunord and cmpord, in the low three bits of all the predicates of that kind.
        const UNORDERED: u64 = 3;
        /// Bits of the predicates only VEX and EVEX have.
        const AVX_PREDICATES: u64 = 0x18;
        const SHIFT_RIGHT_BY_ELEMENTS: u16 = 0x245;
        const SHIFT_LEFT_BY_ELEMENTS: u16 = 0x247;
        if !self.host_flags_wrongly && !self.host_shifts_wrongly {
            return false;
        }
        let mut padded = bytes.to_vec();
        padded.resize(bytes.len() + IMMEDIATE_BYTES, 0);
        let Ok(insn) = decode::decode_in_mode(&padded, self.mode) else {
            return false;
        };
        match insn.op & OPCODE_BITS {
            COMPARE_FLOATS => {
                let predicate = insn.imm as u64;
                self.host_flags_wrongly
                    && (predicate & UNORDERED == UNORDERED
                        || (insn.vex || insn.evex) && predicate & AVX_PREDICATES != 0)
            }
            SHIFT_RIGHT_BY_ELEMENTS | SHIFT_LEFT_BY_ELEMENTS => {
                self.host_shifts_wrongly && insn.opsize == 8
            }
            _ => false,
        }
    }

    fn accepts(&mut self, bytes: &[u8]) -> bool {
        if self.host_gets_wrong(bytes) {
            return false;
        }
        self.machine.write_code(CODE_AREA, bytes);
        let cpu = &mut self.machine.harness.cpu;
        cpu.rip = CODE_AREA;
        cpu.gpr = [WINDOW; 16];
        cpu.eflags = 0;
        cpu.mxcsr = random_mxcsr(&mut Rng(1));
        !matches!(
            self.machine.harness.run(1),
            Stop::Fault {
                vector: VECTOR_INVALID_OPCODE,
                ..
            }
        )
    }
}

/// One-byte opcodes with a ModRM operand and no effect beyond registers, flags and memory.
const INTEGER_OPCODES: [u8; 34] = [
    0x00, 0x01, 0x02, 0x03, 0x08, 0x09, 0x0b, 0x10, 0x11, 0x13, 0x18, 0x19, 0x1b, 0x20, 0x21, 0x23,
    0x28, 0x29, 0x2b, 0x30, 0x31, 0x33, 0x38, 0x39, 0x3a, 0x3b, 0x69, 0x6b, 0x84, 0x85, 0x86, 0x87,
    0x8d, 0x63,
];
const SHIFT_OPCODES: [u8; 6] = [0xc0, 0xc1, 0xd0, 0xd1, 0xd2, 0xd3];
/// `0f xx` integer instructions with a ModRM operand.
const INTEGER_0F_OPCODES: [u8; 24] = [
    0xa3, 0xab, 0xb3, 0xbb, 0xa4, 0xa5, 0xac, 0xad, 0xaf, 0xaf, 0xb0, 0xb1, 0xb6, 0xb7, 0xbe, 0xbf,
    0xbc, 0xbd, 0xc0, 0xc1, 0xb6, 0xb7, 0x1f, 0xc3,
];
/// Shortest and longest generated instruction operands: random bytes after the ModRM operand
/// that the decoder takes its immediate from.
const IMMEDIATE_BYTES: usize = 8;

const INTERESTING: [u64; 14] = [
    0,
    1,
    2,
    0x7f,
    0x80,
    0xff,
    0x7fff,
    0x8000,
    0xffff,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
];

impl Generator<'_> {
    fn new(seed: u64, config: Config, probe: &mut Probe) -> Generator<'_> {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        for _ in 0..8 {
            rng.next();
        }
        let count = if config.legacy { 8 } else { 16 };
        let mut free: Vec<u8> = (0..count).filter(|&r| r != RSP_NUMBER).collect();
        let mut take = |rng: &mut Rng| free.remove(rng.below(free.len() as u64) as usize);
        let pointers = (0..if config.legacy { 3 } else { 5 })
            .map(|_| take(&mut rng))
            .collect();
        let index = take(&mut rng);
        let roles = Roles {
            pointers,
            index,
            data: free,
        };
        Generator {
            rng,
            config,
            roles,
            probe,
            pending: VecDeque::new(),
            loop_starts: Vec::new(),
        }
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.rng.below(100) < percent
    }

    /// A register to put in a ModRM register field: mostly data, sometimes a pointer.
    fn register(&mut self) -> u8 {
        if self.chance(82) {
            *self.rng.pick(&self.roles.data)
        } else if self.chance(20) {
            self.roles.index
        } else {
            *self.rng.pick(&self.roles.pointers)
        }
    }

    fn window_address(&mut self) -> u32 {
        let page = self.rng.below(WINDOW_PAGES);
        (WINDOW + page * PAGE + page_offset(&mut self.rng)) as u32
    }

    /// ModRM, SIB and displacement with `reg` in the register field, and the REX.RXB bits.
    /// `base_choice` makes the operand memory through that register.
    fn modrm(&mut self, reg: u8, memory_percent: u64) -> (u8, Vec<u8>) {
        let mut rex = (reg >> 3) << 2;
        let field = (reg & 7) << 3;
        if !self.chance(memory_percent) {
            let rm = self.register();
            rex |= rm >> 3;
            return (rex, vec![0xc0 | field | (rm & 7)]);
        }
        if self.chance(6) {
            let address = self.window_address().to_le_bytes();
            let form: &[u8] = if self.config.legacy {
                &[field | 5]
            } else {
                &[field | 4, 0x25]
            };
            return (rex, [form, &address].concat());
        }
        let base = if self.chance(8) {
            RSP_NUMBER
        } else {
            *self.rng.pick(&self.roles.pointers)
        };
        let index = self.chance(25).then_some(self.roles.index);
        let displacement: i32 = match self.rng.below(5) {
            0 | 1 => 0,
            2 | 3 => self.rng.below(256) as i32 - 128,
            _ => self.rng.below(0x1000) as i32 - 0x800,
        };
        let short = i8::try_from(displacement).is_ok();
        let mode = if displacement == 0 && base & 7 != 5 {
            0
        } else if short {
            1
        } else {
            2
        };
        rex |= base >> 3;
        let mut bytes = Vec::new();
        if index.is_some() || base & 7 == RSP_NUMBER {
            let (index_field, scale) = match index {
                Some(index) => {
                    rex |= (index >> 3) << 1;
                    (index & 7, self.rng.below(4) as u8)
                }
                None => (4, 0),
            };
            bytes.push(mode << 6 | field | 4);
            bytes.push(scale << 6 | index_field << 3 | (base & 7));
        } else {
            bytes.push(mode << 6 | field | (base & 7));
        }
        match mode {
            1 => bytes.push(displacement as u8),
            2 => bytes.extend(displacement.to_le_bytes()),
            _ => {}
        }
        (rex, bytes)
    }

    /// Appends random immediate bytes and lets the decoder say how long the instruction is.
    /// `None` if it is not one.
    fn cut(&mut self, mut bytes: Vec<u8>) -> Option<Vec<u8>> {
        for _ in 0..IMMEDIATE_BYTES {
            bytes.push(self.rng.next() as u8);
        }
        let mode = if self.config.legacy {
            CodeMode::Bits32
        } else {
            CodeMode::Long64
        };
        match decode::decode_in_mode(&bytes, mode) {
            Ok(insn) => {
                bytes.truncate(insn.len as usize);
                Some(bytes)
            }
            Err(DecodeErr::Truncated | DecodeErr::Invalid) => None,
        }
    }

    /// `[prefixes] [rex] opcode modrm [immediate]` in the legacy encoding.
    fn legacy_encoded(
        &mut self,
        prefixes: &[u8],
        opcode: &[u8],
        reg: u8,
        wide_percent: u64,
        memory_percent: u64,
    ) -> Option<Vec<u8>> {
        let (rex, operand) = self.modrm(reg, memory_percent);
        let mut bytes = Vec::new();
        if self.chance(2) || (self.config.segments && self.chance(30)) {
            bytes.push(if self.chance(50) { 0x64 } else { 0x65 });
        }
        if self.chance(1) && !self.config.legacy {
            bytes.push(0x67);
        }
        bytes.extend_from_slice(prefixes);
        if !self.config.legacy {
            let wide = self.chance(wide_percent);
            let rex = 0x40 | rex | (wide as u8) << 3;
            if rex != 0x40 || self.chance(15) {
                bytes.push(rex);
            }
        }
        bytes.extend_from_slice(opcode);
        bytes.extend(operand);
        self.cut(bytes)
    }

    fn integer(&mut self) -> Option<Vec<u8>> {
        let word: &[u8] = if self.chance(12) { &[0x66] } else { &[] };
        let reg = self.register();
        let bit_extension = 4 + self.rng.below(4) as u8;
        match self.rng.below(100) {
            0..=29 => {
                let opcode = *self.rng.pick(&INTEGER_OPCODES);
                let locked: &[u8] = if self.chance(3) { &[0xf0] } else { &[] };
                self.legacy_encoded(&[word, locked].concat(), &[opcode], reg, 50, 40)
            }
            30..=47 => {
                // mov loads and stores
                let opcode = *self
                    .rng
                    .pick(&[0x88u8, 0x89, 0x8a, 0x8b, 0x89, 0x8b, 0xc7, 0xc6]);
                let reg = if opcode >= 0xc6 { 0 } else { reg };
                self.legacy_encoded(word, &[opcode], reg, 50, 80)
            }
            48..=59 => {
                // group 1 with an immediate
                let extension = self.rng.below(8) as u8;
                let opcode = *self.rng.pick(&[0x80u8, 0x81, 0x83, 0x83]);
                self.legacy_encoded(word, &[opcode], extension, 50, 30)
            }
            60..=68 => {
                let extension = self.rng.below(8) as u8;
                let opcode = *self.rng.pick(&SHIFT_OPCODES);
                self.legacy_encoded(word, &[opcode], extension, 50, 20)
            }
            69..=76 => {
                let (opcode, extension) = match self.rng.below(3) {
                    0 => (0xf6 | self.rng.below(2) as u8, self.rng.below(8) as u8),
                    _ => (0xfe | self.rng.below(2) as u8, self.rng.below(2) as u8),
                };
                self.legacy_encoded(word, &[opcode], extension, 50, 25)
            }
            77..=88 => {
                let opcode = *self.rng.pick(&INTEGER_0F_OPCODES);
                let repeat: &[u8] = if matches!(opcode, 0xbc | 0xbd) && self.chance(40) {
                    &[0xf3]
                } else {
                    &[]
                };
                self.legacy_encoded(&[word, repeat].concat(), &[0x0f, opcode], reg, 50, 35)
            }
            89..=94 => {
                let opcode = *self.rng.pick(&[0x40u8, 0x90]) | self.rng.below(16) as u8;
                self.legacy_encoded(word, &[0x0f, opcode], reg, 50, 25)
            }
            95 => self.legacy_encoded(word, &[0x0f, 0xba], bit_extension, 50, 40),
            96 => {
                // popcnt, crc32, movbe
                match self.rng.below(3) {
                    0 => self.legacy_encoded(&[word, &[0xf3]].concat(), &[0x0f, 0xb8], reg, 50, 40),
                    1 => {
                        let opcode = 0xf0 | self.rng.below(2) as u8;
                        self.legacy_encoded(&[0xf2], &[0x0f, 0x38, opcode], reg, 50, 40)
                    }
                    _ => {
                        let opcode = 0xf0 | self.rng.below(2) as u8;
                        self.legacy_encoded(word, &[0x0f, 0x38, opcode], reg, 50, 100)
                    }
                }
            }
            97 => {
                // cmpxchg8b/16b
                self.legacy_encoded(&[], &[0x0f, 0xc7], 1, 50, 100)
            }
            _ => {
                // BMI
                let (map, opcode, prefix) = match self.rng.below(5) {
                    0 => (2, 0xf2, 0),
                    1 => (2, 0xf3, 0),
                    2 => (2, 0xf5, *self.rng.pick(&[0u8, 2, 3])),
                    3 => (2, 0xf6, 3),
                    _ => (2, 0xf7, self.rng.below(4) as u8),
                };
                let reg = if opcode == 0xf3 {
                    1 + self.rng.below(3) as u8
                } else {
                    reg
                };
                self.vex(map, opcode, prefix, reg, Some(false), 30)
            }
        }
    }

    /// Instructions without a ModRM byte.
    fn short_form(&mut self) -> Option<Vec<u8>> {
        let register = self.register();
        let low = register & 7;
        let rex_b: Vec<u8> = if register >= 8 { vec![0x41] } else { vec![] };
        let word: Vec<u8> = if self.chance(8) { vec![0x66] } else { vec![] };
        let long = !self.config.legacy;
        Some(match self.rng.below(24) {
            0..=2 => [word, rex_b, vec![0x50 | low]].concat(),
            3..=5 => [word, rex_b, vec![0x58 | low]].concat(),
            6 | 7 => return self.cut([word, rex_b, vec![0xb8 | low]].concat()),
            8 => return self.cut([rex_b, vec![0xb0 | low]].concat()),
            9 => {
                // op al/eax, imm
                let opcode = (self.rng.below(8) as u8) << 3 | 4 | self.rng.below(2) as u8;
                return self.cut([word, vec![opcode]].concat());
            }
            10 => {
                let opcode = 0xa8 | self.rng.below(2) as u8;
                return self.cut([word, vec![opcode]].concat());
            }
            11 => vec![*self.rng.pick(&[0xf5u8, 0xf8, 0xf9, 0x9e, 0x9f, 0x90])],
            12 => [word, vec![0x98 | self.rng.below(2) as u8]].concat(),
            13 if long => vec![0x48, 0x98 | self.rng.below(2) as u8],
            14 => [word, rex_b, vec![0x90 | low]].concat(),
            15 => vec![0x9c],
            16 => {
                let opcode = 0xc8 | low;
                if long {
                    vec![0x48 | register >> 3, 0x0f, opcode]
                } else {
                    vec![0x0f, opcode]
                }
            }
            17 => vec![0x0f, 0x31],
            18 => vec![0x0f, 0xa2],
            19 => vec![0xc9],
            20 => vec![0xc8, self.rng.below(64) as u8, 0, 0],
            21 => {
                // push imm
                let opcode = *self.rng.pick(&[0x68u8, 0x6a]);
                return self.cut(vec![opcode]);
            }
            22 => vec![0x0f, 0x01, 0xd0],
            _ => {
                if long {
                    vec![0x48 | register >> 3, 0xff, 0xc0 | low]
                } else {
                    vec![0x40 | (self.rng.below(2) as u8 * 8) | low]
                }
            }
        })
    }

    /// What the general mix has little or nothing of: chains that carry through CF and OF
    /// (`adcx`, `adox`, `adc`, `sbb`, around `inc`, `dec` and `mulx`), bit tests, shifts and
    /// rotates by counts that are often 0, narrow operands, and readers of single flags.
    fn flag_instruction(&mut self) -> Option<Vec<u8>> {
        const WORD: &[u8] = &[0x66];
        const REP: &[u8] = &[0xf3];
        const MEMORY_PERCENT: u64 = 20;
        let word: &[u8] = if self.chance(20) { WORD } else { &[] };
        let reg = self.register();
        match self.rng.below(100) {
            0..=17 => {
                let prefix = if self.chance(50) { WORD } else { REP };
                self.legacy_encoded(prefix, &[0x0f, 0x38, 0xf6], reg, 70, MEMORY_PERCENT)
            }
            18..=20 => self.vex(2, 0xf6, 3, reg, Some(false), MEMORY_PERCENT),
            21..=30 => {
                // adc and sbb, half of them of a register with itself or an immediate
                let subtract = self.rng.below(2) as u8 * 8;
                match self.rng.below(4) {
                    0 => {
                        let operand = [0x11 | subtract, 0xc0 | ((reg & 7) * 9)];
                        if reg >= 8 {
                            Some([&[0x4d][..], &operand].concat())
                        } else {
                            Some(operand.to_vec())
                        }
                    }
                    1 => {
                        let opcode = *self.rng.pick(&[0x80u8, 0x81, 0x83]);
                        self.legacy_encoded(
                            word,
                            &[opcode],
                            2 | (subtract >> 3),
                            50,
                            MEMORY_PERCENT,
                        )
                    }
                    _ => {
                        let opcode = 0x10 | subtract | self.rng.below(4) as u8;
                        self.legacy_encoded(word, &[opcode], reg, 50, MEMORY_PERCENT)
                    }
                }
            }
            31..=39 => {
                let opcode = *self.rng.pick(&[0xa3u8, 0xa3, 0xab, 0xb3, 0xbb]);
                self.legacy_encoded(word, &[0x0f, opcode], reg, 50, MEMORY_PERCENT)
            }
            40..=44 => {
                let operation = 4 + self.rng.below(4) as u8;
                self.legacy_encoded(word, &[0x0f, 0xba], operation, 50, MEMORY_PERCENT)
            }
            45..=56 => {
                // By cl, half the time right after cl is given a count, mostly one that is 0 once
                // masked to 5 or 6 bits, or 0 modulo the width of a narrow operand.
                let mut code = Vec::new();
                if self.chance(50) && self.roles.data.contains(&1) {
                    let count = match self.rng.below(4) {
                        0 | 1 => *self.rng.pick(&[0u8, 0x20, 0x40, 0x80]),
                        2 => *self.rng.pick(&[1u8, 8, 9, 16, 17, 31, 63]),
                        _ => self.rng.next() as u8,
                    };
                    code.extend([0xb1, count]);
                }
                let shift = if self.chance(15) {
                    let opcode = *self.rng.pick(&[0xa5u8, 0xad]);
                    self.legacy_encoded(word, &[0x0f, opcode], reg, 50, MEMORY_PERCENT)?
                } else {
                    let opcode = 0xd2 | self.rng.below(2) as u8;
                    let operation = self.rng.below(8) as u8;
                    self.legacy_encoded(word, &[opcode], operation, 50, MEMORY_PERCENT)?
                };
                code.extend(shift);
                Some(code)
            }
            57..=66 => {
                // by a constant, narrow ones first
                let opcode = *self.rng.pick(&[0xc0u8, 0xd0, 0xc0, 0xc1, 0xd1]);
                let operation = self.rng.below(8) as u8;
                self.legacy_encoded(word, &[opcode], operation, 50, MEMORY_PERCENT)
            }
            67..=74 => {
                let opcode = *self
                    .rng
                    .pick(&[0x38u8, 0x39, 0x3a, 0x3b, 0x84, 0x85, 0x28, 0x02, 0x22]);
                self.legacy_encoded(word, &[opcode], reg, 40, 40)
            }
            75..=79 => {
                let opcode = *self.rng.pick(&[0x80u8, 0x81, 0x83]);
                self.legacy_encoded(word, &[opcode], 7, 40, 40)
            }
            80..=84 => {
                let opcode = 0xfe | self.rng.below(2) as u8;
                let operation = self.rng.below(2) as u8;
                self.legacy_encoded(word, &[opcode], operation, 50, MEMORY_PERCENT)
            }
            85..=90 => {
                // imul, bsf/tzcnt, bsr/lzcnt, popcnt, neg and mul
                let (repeat, opcode): (&[u8], &[u8]) = *self.rng.pick(&[
                    (&[][..], &[0x0f, 0xaf][..]),
                    (&[], &[0x0f, 0xbc]),
                    (REP, &[0x0f, 0xbc]),
                    (&[], &[0x0f, 0xbd]),
                    (REP, &[0x0f, 0xbd]),
                    (REP, &[0x0f, 0xb8]),
                    (&[], &[0xf7]),
                ]);
                let reg = match opcode {
                    [0xf7] => 3 + self.rng.below(3) as u8,
                    _ => reg,
                };
                let prefixes = [word, repeat].concat();
                self.legacy_encoded(&prefixes, opcode, reg, 50, MEMORY_PERCENT)
            }
            91..=97 => {
                let opcode = *self.rng.pick(&[0x40u8, 0x90]) | self.rng.below(16) as u8;
                self.legacy_encoded(word, &[0x0f, opcode], reg, 50, MEMORY_PERCENT)
            }
            // cmc, clc, stc, sahf, lahf, pushf
            _ => Some(vec![
                *self.rng.pick(&[0xf5u8, 0xf8, 0xf9, 0x9e, 0x9f, 0x9c]),
            ]),
        }
    }

    /// Loads of the program's own bytes through rip, which are data in a page of code, `rorx`,
    /// double shifts by a constant, and fences.
    fn uncommon(&mut self) -> Option<Vec<u8>> {
        const RIP_RELATIVE: u8 = 0x05;
        let word: &[u8] = if self.chance(12) { &[0x66] } else { &[] };
        let reg = self.register();
        match self.rng.below(10) {
            0..=4 if !self.config.legacy => {
                let opcode: &[u8] = self.rng.pick(&[
                    &[0x8b][..],   // mov
                    &[0x8a],       // mov r8
                    &[0x03],       // add
                    &[0x13],       // adc
                    &[0x3b],       // cmp
                    &[0x63],       // movsxd
                    &[0x0f, 0xb6], // movzx
                    &[0x0f, 0xaf], // imul
                    &[0x0f, 0xa3], // bt
                    &[0x0f, 0x10], // movups
                ]);
                let displacement = if self.chance(50) {
                    self.rng.below(64) as i32 * 8
                } else {
                    self.rng.below(2000) as i32 - 100
                };
                let rex = 0x40 | (reg >> 3) << 2 | (self.rng.below(2) as u8) << 3;
                let operand = [(reg & 7) << 3 | RIP_RELATIVE];
                Some([&[rex], opcode, &operand, &displacement.to_le_bytes()].concat())
            }
            0..=6 => {
                // rorx names no second source: any other VEX.vvvv is #UD
                const NO_SOURCE: u8 = 0xf << 3;
                let mut code = self.vex(3, 0xf0, 3, reg, Some(false), 25)?;
                code[2] |= NO_SOURCE;
                Some(code)
            }
            7 | 8 => {
                let opcode = *self.rng.pick(&[0xa4u8, 0xac]);
                self.legacy_encoded(word, &[0x0f, opcode], reg, 50, 15)
            }
            // lfence, mfence, sfence
            _ => Some(vec![0x0f, 0xae, *self.rng.pick(&[0xe8u8, 0xf0, 0xf8])]),
        }
    }

    /// Forms the generators lower and the rest of the mix makes one time in thousands, or never:
    /// 64-bit immediates and accumulator forms, mask register moves and tests, and VEX and EVEX
    /// instructions whose unused `vvvv` has to be all ones (`forms_never_generated` lists what
    /// is still missing). 64-bit code only.
    fn rare_form(&mut self) -> Option<Vec<u8>> {
        const REX_W: u8 = 0x48;
        const PREFIX_66: u8 = 1;
        const MASK_OPCODES: [u8; 6] = [0x92, 0x93, 0x98, 0x99, 0x90, 0x44];
        /// Maps 2 and 3, all with the 66 prefix.
        const VEX_OPCODES: [(u8, &[u8]); 2] = [
            (
                2,
                &[
                    0x18, 0x19, 0x1c, 0x1d, 0x1e, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x30, 0x31,
                    0x32, 0x33, 0x34, 0x35, 0x58, 0x59, 0x78, 0x79,
                ],
            ),
            (
                3,
                &[
                    0x04, 0x05, 0x06, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x20, 0x21, 0x22, 0x38,
                    0x39, 0x46,
                ],
            ),
        ];
        const EVEX_OPCODES: [(u8, &[u8]); 3] = [
            (
                1,
                &[
                    0x10, 0x11, 0x12, 0x16, 0x5b, 0x6e, 0x6f, 0x6f, 0x70, 0x71, 0x7e, 0x7f, 0x7f,
                ],
            ),
            (
                2,
                &[
                    0x18, 0x19, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x30, 0x31, 0x32, 0x33, 0x34,
                    0x35, 0x39, 0x45, 0x58, 0x59, 0x7a, 0x7b, 0x7c,
                ],
            ),
            (
                3,
                &[
                    0x04, 0x05, 0x0f, 0x14, 0x15, 0x16, 0x1f, 0x20, 0x22, 0x25, 0x39, 0x3b, 0x3f,
                    0x44,
                ],
            ),
        ];
        let register = self.register();
        let (low, rex_b) = (register & 7, register >> 3);
        let bytes = match self.rng.below(16) {
            0 => {
                // movabs, half of them with a value that has a shorter encoding
                let value = match self.rng.below(4) {
                    0 => self.rng.below(256),
                    1 => self.rng.next() as i32 as u64,
                    _ => self.rng.next(),
                };
                let mut code = vec![REX_W | rex_b, 0xb8 | low];
                code.extend(value.to_le_bytes());
                return Some(code);
            }
            1 => {
                // op rax, imm32 or test rax, imm32
                let opcode = *self
                    .rng
                    .pick(&[0x05u8, 0x0d, 0x15, 0x1d, 0x25, 0x2d, 0x35, 0x3d, 0xa9]);
                return self.cut(vec![REX_W, opcode]);
            }
            2 => return Some(vec![REX_W | rex_b, 0x90 | low]), // xchg rax, r
            3 => return Some(vec![0x40 | rex_b, 0x0f, 0xc8 | low]), // bswap r32
            4 => return self.legacy_encoded(&[0x66, 0xf2], &[0x0f, 0x38, 0xf1], register, 30, 40),
            5 if self.chance(30) => return Some(vec![0xf3, 0x0f, 0x1e, 0xfa]), // endbr64
            5 => {
                let opcode = *self.rng.pick(&[0x0au8, 0x1a, 0x2a, 0x32]);
                return self.legacy_encoded(&[], &[opcode], register, 0, 60);
            }
            6 | 7 => {
                let opcode = *self.rng.pick(&MASK_OPCODES);
                let prefix = self.rng.below(4) as u8;
                self.vex(1, opcode, prefix, register, Some(false), 20)?
            }
            8..=10 => {
                let (map, opcodes) = *self.rng.pick(&VEX_OPCODES);
                let opcode = *self.rng.pick(opcodes);
                let reg = self.vector_register();
                self.vex(map, opcode, PREFIX_66, reg, None, 35)?
            }
            _ => {
                let (map, opcodes) = *self.rng.pick(&EVEX_OPCODES);
                let opcode = *self.rng.pick(opcodes);
                let prefix = if map == 1 {
                    self.rng.below(4) as u8
                } else {
                    PREFIX_66
                };
                self.evex(map, opcode, prefix)?
            }
        };
        self.with_accepted_source(bytes)
    }

    /// A VEX or EVEX instruction, with its source register taken out if it may not have one.
    fn with_accepted_source(&mut self, mut bytes: Vec<u8>) -> Option<Vec<u8>> {
        const NO_SOURCE: u8 = 0xf << 3;
        const EVEX_PREFIX: u8 = 0x62;
        const NO_HIGH_SOURCE: u8 = 1 << 3;
        if self.probe.accepts(&bytes) {
            return Some(bytes);
        }
        bytes[2] |= NO_SOURCE;
        if bytes[0] == EVEX_PREFIX {
            bytes[3] |= NO_HIGH_SOURCE;
        }
        self.probe.accepts(&bytes).then_some(bytes)
    }

    /// `pushf`, an edit of the image, `popf`: the ways DF and AC change besides cld/std and
    /// stac/clac. TF and IF stay clear.
    fn popf_edit(&mut self) -> Vec<u8> {
        let mut code = vec![0x9c];
        let bits = *self
            .rng
            .pick(&[AC as u32, DF as u32, 0x8d5, 0x8d5 | AC as u32]);
        if self.chance(50) {
            // or dword [esp], bits
            code.extend([0x81, 0x0c, 0x24]);
            code.extend(bits.to_le_bytes());
        } else {
            // and dword [esp], !bits
            code.extend([0x81, 0x24, 0x24]);
            code.extend((!bits).to_le_bytes());
        }
        code.push(0x9d);
        code
    }

    /// A string instruction with its registers set up for the window.
    fn string(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        if self.chance(90) {
            for opcode in [0xbeu8, 0xbf] {
                code.push(opcode);
                code.extend(self.window_address().to_le_bytes());
            }
        }
        let opcode = *self.rng.pick(&[
            0xa4u8, 0xa5, 0xa4, 0xa5, 0xaa, 0xab, 0xaa, 0xab, 0xa6, 0xa7, 0xae, 0xaf, 0xac, 0xad,
        ]);
        let count = match self.rng.below(4) {
            0 => self.rng.below(8),
            1 => self.rng.below(64),
            2 => self.rng.below(1200),
            // Whole pages, for the copies over several of them.
            _ => self.rng.below(5) * PAGE / if opcode & 1 == 0 { 1 } else { 8 },
        } as u32;
        // `Config::transparent` counts instructions, and one more for each part the interpreter does
        // a long one in; an exit moves where those end.
        let count = if self.config.transparent && self.config.legacy {
            count.min(PAGE as u32)
        } else {
            count
        };
        code.push(0xb9);
        code.extend(count.to_le_bytes());
        if self.chance(15) {
            code.push(0xfc | self.rng.below(2) as u8);
        }
        if self.chance(10) {
            code.push(0x66);
        }
        if self.chance(92) {
            code.push(if self.chance(75) { 0xf3 } else { 0xf2 });
        }
        if !self.config.legacy && self.chance(50) {
            code.push(0x48);
        }
        code.push(opcode);
        code
    }

    /// `mandatory_prefix` as VEX.pp and EVEX.pp encode it.
    fn vex(
        &mut self,
        map: u8,
        opcode: u8,
        mandatory_prefix: u8,
        reg: u8,
        wide_vector: Option<bool>,
        memory_percent: u64,
    ) -> Option<Vec<u8>> {
        let (rex, operand) = self.modrm(reg, memory_percent);
        let wide_vector = wide_vector.unwrap_or_else(|| self.chance(50));
        let source = match self.rng.below(5) {
            0 => 0,
            _ => self.rng.below(if self.config.legacy { 8 } else { 16 }) as u8,
        };
        let w = self.rng.below(2) as u8;
        let mut bytes = vec![
            0xc4,
            (!rex & 7) << 5 | map,
            w << 7 | (!source & 0xf) << 3 | (wide_vector as u8) << 2 | mandatory_prefix,
            opcode,
        ];
        bytes.extend(operand);
        self.cut(bytes)
    }

    fn evex(&mut self, map: u8, opcode: u8, mandatory_prefix: u8) -> Option<Vec<u8>> {
        let reg = self.vector_register();
        let (rex, operand) = self.modrm(reg, 45);
        let source = self.rng.below(if self.config.legacy { 8 } else { 32 }) as u8;
        let mask = if self.chance(60) {
            0
        } else {
            self.rng.below(8) as u8
        };
        let high_reg = !self.config.legacy && self.chance(15);
        let length = self.rng.below(3) as u8;
        let broadcast = self.chance(12) as u8;
        let zeroing = (mask != 0 && self.chance(50)) as u8;
        let w = self.rng.below(2) as u8;
        let mut bytes = vec![
            0x62,
            (!rex & 7) << 5 | (!high_reg as u8) << 4 | map,
            w << 7 | (!source & 0xf) << 3 | 1 << 2 | mandatory_prefix,
            zeroing << 7 | length << 5 | broadcast << 4 | (!(source >> 4) & 1) << 3 | mask,
            opcode,
        ];
        bytes.extend(operand);
        self.cut(bytes)
    }

    /// Few vector registers, so values flow from one instruction to the next and the cache of
    /// them (`Gen`'s vector slots) is hit, evicted and written back.
    fn vector_register(&mut self) -> u8 {
        if self.config.legacy || self.chance(80) {
            self.rng.below(6) as u8
        } else {
            self.rng.below(16) as u8
        }
    }

    /// Arithmetic, compares and conversions of floats in map 1, or FMA and its AVX-512 kin in map 2.
    fn float_opcode(&mut self) -> (u8, u8) {
        const ARITHMETIC: [u8; 7] = [0x51, 0x58, 0x59, 0x5c, 0x5d, 0x5e, 0x5f];
        const COMPARES_AND_CONVERSIONS: [u8; 9] =
            [0x2a, 0x2c, 0x2d, 0x2e, 0x2f, 0x5a, 0x5b, 0xc2, 0xe6];
        match self.rng.below(10) {
            0..=4 => (1, *self.rng.pick(&ARITHMETIC)),
            5..=7 => (1, *self.rng.pick(&COMPARES_AND_CONVERSIONS)),
            _ => {
                // 132, 213 and 231 forms: rows 9, a and b, columns 6 to f
                let row = 0x90 + 0x10 * self.rng.below(3) as u8;
                (2, row + 6 + self.rng.below(10) as u8)
            }
        }
    }

    /// An opcode of the SSE, AVX and AVX-512 parts of map 1, 2 or 3.
    fn vector_opcode(&mut self) -> (u8, u8) {
        if self.config.ordinary_floats && self.chance(30) {
            const CRYPTOGRAPHY: [(u8, u8); 7] = [
                (2, 0xdb),
                (2, 0xdc),
                (2, 0xdd),
                (2, 0xde),
                (2, 0xdf),
                (3, 0xdf),
                (3, 0x44),
            ];
            if self.chance(35) {
                return *self.rng.pick(&CRYPTOGRAPHY);
            }
            // The fused multiply-adds, as in `float_opcode`.
            let row = 0x90 + 0x10 * self.rng.below(3) as u8;
            return (2, row + 6 + self.rng.below(10) as u8);
        }
        if self.config.floats && self.chance(70) {
            return self.float_opcode();
        }
        match self.rng.below(10) {
            0..=6 => loop {
                let opcode = self.rng.next() as u8;
                if matches!(opcode, 0x10..=0x17 | 0x28..=0x2f | 0x50..=0x76 | 0x7c..=0x7f | 0xc2 | 0xc4..=0xc6 | 0xd0..=0xfe)
                {
                    return (1, opcode);
                }
            },
            7 | 8 => (2, self.rng.next() as u8),
            _ => (3, self.rng.next() as u8),
        }
    }

    /// A vector instruction, nearly always one that exists: most of the encoding space is #UD,
    /// and a program of those would never get anywhere.
    fn vector(&mut self) -> Option<Vec<u8>> {
        let bytes = self.vector_encoding()?;
        if self.probe.accepts(&bytes) || self.chance(1) && !self.probe.host_gets_wrong(&bytes) {
            Some(bytes)
        } else {
            None
        }
    }

    fn vector_encoding(&mut self) -> Option<Vec<u8>> {
        let (map, opcode) = self.vector_opcode();
        let prefix = match self.rng.below(8) {
            0..=2 => 0,
            3..=5 => 1,
            6 => 2,
            _ => 3,
        };
        match self.rng.below(10) {
            0..=4 => {
                // crc32/movbe/BMI rows of maps 2 and 3 come out too, which is fine; the CET
                // (f5, f6) and key-locker (d8..) corners of map 2 only in their vector forms.
                if map == 2 && matches!(opcode, 0x80..=0x82 | 0xf5 | 0xf6 | 0xf8..=0xff) {
                    return None;
                }
                let prefixes: &[u8] = [&[][..], &[0x66], &[0xf3], &[0xf2]][prefix as usize];
                let escape: &[u8] = match map {
                    1 => &[0x0f, opcode],
                    2 => &[0x0f, 0x38, opcode],
                    _ => &[0x0f, 0x3a, opcode],
                };
                let reg = self.vector_register();
                self.legacy_encoded(prefixes, escape, reg, 15, 45)
            }
            5..=7 => {
                let reg = self.vector_register();
                self.vex(map, opcode, prefix, reg, None, 45)
            }
            _ => self.evex(map, opcode, prefix),
        }
    }

    /// `ldmxcsr` of a value made on the stack, or `stmxcsr`.
    fn mxcsr(&mut self) -> Vec<u8> {
        if self.chance(40) {
            // push rax; stmxcsr [rsp]; pop rax
            return vec![0x50, 0x0f, 0xae, 0x1c, 0x24, 0x58];
        }
        let value = random_mxcsr_for(self.config, &mut self.rng);
        let mut code = vec![0x68];
        code.extend(value.to_le_bytes());
        // ldmxcsr [rsp]; pop rax
        code.extend([0x0f, 0xae, 0x14, 0x24, 0x58]);
        code
    }

    /// `[prefix] [REX] 0f opcode modrm [immediate]` between xmm registers.
    fn between_xmm(
        &self,
        prefix: Option<u8>,
        opcode: &[u8],
        reg: u8,
        rm: u8,
        immediate: Option<u8>,
    ) -> Vec<u8> {
        let mut code: Vec<u8> = prefix.into_iter().collect();
        let rex = 0x40 | (reg >> 3) << 2 | rm >> 3;
        if rex != 0x40 {
            code.push(rex);
        }
        code.push(0x0f);
        code.extend(opcode);
        code.push(0xc0 | (reg & 7) << 3 | rm & 7);
        code.extend(immediate);
        code
    }

    /// The two registers of a hash state: nearly always two different ones other than xmm0, the
    /// implicit operand of `sha256rnds2`.
    fn hash_state(&mut self) -> (u8, u8) {
        loop {
            let pair = (self.vector_register(), self.vector_register());
            if (pair.0 != pair.1 && pair.0 != 0 && pair.1 != 0) || self.chance(5) {
                return pair;
            }
        }
    }

    /// An instruction found between the rounds of a hash: message schedule work and moves, on
    /// any registers, the state's among them.
    fn schedule_step(&mut self) -> Vec<u8> {
        let (reg, rm) = (self.vector_register(), self.vector_register());
        let immediate = 4 * self.rng.below(4) as u8;
        match self.rng.below(12) {
            0 | 1 => self.between_xmm(None, &[0x38, 0xcc], reg, rm, None), // sha256msg1
            2 | 3 => self.between_xmm(None, &[0x38, 0xcd], reg, rm, None), // sha256msg2
            4 => self.between_xmm(None, &[0x38, 0xc9], reg, rm, None),     // sha1msg1
            5 => self.between_xmm(None, &[0x38, 0xca], reg, rm, None),     // sha1msg2
            6 => self.between_xmm(Some(0x66), &[0x3a, 0x0f], reg, rm, Some(immediate)), // palignr
            7 => self.between_xmm(Some(0x66), &[0x6f], reg, rm, None),     // movdqa
            8 => self.between_xmm(Some(0x66), &[0xfe], reg, rm, None),     // paddd
            9 => self.between_xmm(Some(0x66), &[0xfe], 0, rm, None),       // the next words
            10 => self
                .legacy_encoded(&[0xf3], &[0x0f, 0x6f], reg, 0, 100) // movdqu load
                .unwrap_or_else(|| vec![0x90]),
            _ => self
                .legacy_encoded(&[0xf3], &[0x0f, 0x7f], reg, 0, 100) // movdqu store
                .unwrap_or_else(|| vec![0x90]),
        }
    }

    fn schedule_steps(&mut self, steps: &mut Vec<Vec<u8>>, percent: u64) {
        while self.chance(percent) {
            let step = self.schedule_step();
            steps.push(step);
        }
    }

    fn sha256_rounds(&mut self, (cdgh, abef): (u8, u8)) -> Vec<u8> {
        const ROUNDS: [u8; 2] = [0x38, 0xcb];
        if self.chance(6)
            && let Some(from_memory) =
                self.legacy_encoded(&[], &[0x0f, ROUNDS[0], ROUNDS[1]], cdgh, 0, 100)
        {
            return from_memory;
        }
        self.between_xmm(None, &ROUNDS, cdgh, abef, None)
    }

    /// Four rounds at a time of SHA-256 or SHA-1, on two states in any order: the pairs of
    /// `sha256rnds2` around a `pshufd` that the aarch64 generator computes at once, the state it
    /// keeps from one pair to the next, and everything that comes close.
    fn hash(&mut self) -> Vec<Vec<u8>> {
        const PSHUFD: [u8; 1] = [0x70];
        const HIGH_HALF_DOWN: u8 = 0x0e;
        let sha1 = self.chance(25);
        let states = [self.hash_state(), self.hash_state()];
        let mut steps = Vec::new();
        for _ in 0..1 + self.rng.below(5) {
            let (first, second) = match self.rng.below(10) {
                0..=4 => states[0],
                5..=7 => states[1],
                8 => (states[0].1, states[0].0),
                _ => self.hash_state(),
            };
            if sha1 {
                // sha1nexte e, message; sha1rnds4 abcd, e, function
                let message = self.vector_register();
                let function = self.rng.below(4) as u8;
                steps.push(self.between_xmm(None, &[0x38, 0xc8], second, message, None));
                self.schedule_steps(&mut steps, 20);
                steps.push(self.between_xmm(None, &[0x3a, 0xcc], first, second, Some(function)));
                self.schedule_steps(&mut steps, 40);
                continue;
            }
            steps.push(self.sha256_rounds((first, second)));
            self.schedule_steps(&mut steps, 20);
            let order = if self.chance(92) {
                HIGH_HALF_DOWN
            } else {
                self.rng.next() as u8
            };
            steps.push(self.between_xmm(Some(0x66), &PSHUFD, 0, 0, Some(order)));
            self.schedule_steps(&mut steps, 20);
            let after = if self.chance(90) {
                (second, first)
            } else {
                self.hash_state()
            };
            steps.push(self.sha256_rounds(after));
            self.schedule_steps(&mut steps, 35);
        }
        steps
    }

    /// The steps of something the generators know as a whole: rounds of a hash, or a loop with
    /// vector registers, which `emit::Gen::vector_loop` compiles twice.
    fn sequence(&mut self) -> VecDeque<Step> {
        const MOST_ROUNDS: u64 = 6;
        if self.chance(60) {
            return self.hash().into_iter().map(Step::Code).collect();
        }
        let mut body = if self.chance(20) {
            self.hash()
        } else {
            Vec::new()
        };
        for _ in 0..1 + self.rng.below(6) {
            if self.chance(15) {
                // pxor of a register with itself: a lane known to be zero.
                let zeroed = self.vector_register();
                body.push(self.between_xmm(Some(0x66), &[0xef], zeroed, zeroed, None));
            } else if let Some(bytes) = self.vector() {
                body.push(bytes);
            }
        }
        let counter = *self.rng.pick(&self.roles.data);
        let rex = (counter >= 8).then_some(0x41);
        let set: Vec<u8> = rex.into_iter().chain([0xb8 | counter & 7]).collect();
        let rounds = 1 + self.rng.below(MOST_ROUNDS) as u32;
        // dec r32
        body.push(rex.into_iter().chain([0xff, 0xc8 | counter & 7]).collect());
        let mut body = body.into_iter();
        let mut steps = VecDeque::from([Step::Code([&set[..], &rounds.to_le_bytes()].concat())]);
        steps.extend(body.next().map(Step::LoopStart));
        steps.extend(body.map(Step::Code));
        steps.push_back(Step::LoopEnd(Back::Condition(5)));
        steps
    }

    /// The next item of a sequence, now and then with something else between two of them.
    fn sequence_item(&mut self, index: usize, end: usize) -> Option<Item> {
        if self.pending.is_empty() {
            if self.config.sequences && self.chance(25) {
                self.pending = self.sequence();
            } else if self.config.shapes && self.chance(45) {
                self.pending = self.shape();
            } else if self.config.memory && self.chance(55) {
                self.pending = self.memory_run();
            }
        }
        if self.pending.is_empty() || self.chance(8) {
            return None;
        }
        Some(match self.pending.pop_front()? {
            Step::Code(bytes) => Item::Raw(bytes),
            Step::LoopStart(bytes) => {
                self.loop_starts.push(index);
                Item::Raw(bytes)
            }
            Step::LoopEnd(back) => {
                let target = self.loop_starts.pop()?;
                match back {
                    Back::Condition(condition) => Item::Jcc {
                        condition,
                        target,
                        near: false,
                    },
                    Back::Count(opcode) => Item::CountBranch { opcode, target },
                }
            }
            Step::Skip { condition, count } => Item::Jcc {
                condition,
                target: (index + 1 + count).min(end),
                near: false,
            },
        })
    }

    fn instruction(&mut self) -> Vec<u8> {
        loop {
            if self.config.uncommon
                && self.chance(10)
                && let Some(bytes) = self.uncommon()
            {
                return bytes;
            }
            if self.config.rare_forms
                && self.chance(45)
                && let Some(bytes) = self.rare_form()
            {
                return bytes;
            }
            let choice = self.rng.below(100);
            if self.config.vectors && choice < 45 {
                if self.chance(if self.config.floats { 10 } else { 4 }) {
                    return self.mxcsr();
                }
                match self.vector() {
                    Some(bytes) => return bytes,
                    None => continue,
                }
            }
            if self.config.smap && self.chance(18) {
                return match self.rng.below(5) {
                    0 | 1 => vec![0x0f, 0x01, 0xcb],
                    2 | 3 => vec![0x0f, 0x01, 0xca],
                    _ => self.popf_edit(),
                };
            }
            if self.config.flags && self.chance(75) {
                match self.flag_instruction() {
                    Some(bytes) => return bytes,
                    None => continue,
                }
            }
            let made = match self.rng.below(100) {
                0..=74 => self.integer(),
                75..=91 => self.short_form(),
                92..=97 => Some(self.string()),
                98 => Some(self.popf_edit()),
                _ => Some(vec![0xfc | self.rng.below(2) as u8]),
            };
            if let Some(bytes) = made {
                return bytes;
            }
        }
    }

    /// An instruction whose last four bytes are an immediate, for `Item::Patch`.
    fn patchable(&mut self) -> Vec<u8> {
        let immediate = (self.rng.next() as u32).to_le_bytes();
        let register = *self.rng.pick(&self.roles.data) & 7;
        let register = if register == RSP_NUMBER { 0 } else { register };
        let opcode: &[u8] = match self.rng.below(3) {
            0 => &[0xb8 | register],
            1 => &[0x81, 0xc0 | register],
            _ => &[0x05],
        };
        [opcode, &immediate].concat()
    }

    fn body_item(&mut self, index: usize, end: usize, functions: &[usize]) -> Item {
        let start = if index >= functions[0] {
            *functions.iter().rev().find(|&&f| f <= index).unwrap()
        } else {
            0
        };
        if self.config.sequences || self.config.shapes || self.config.memory {
            if index == start {
                // Not from one function into the next.
                self.pending.clear();
                self.loop_starts.clear();
            }
            if let Some(item) = self.sequence_item(index, end) {
                return item;
            }
        }
        let ahead = |generator: &mut Self, reach: u64| {
            (index + 1 + generator.rng.below(reach) as usize).min(end)
        };
        if self.config.repeats && self.chance(12) {
            return Item::Indirect {
                target: if index < functions[0] {
                    *self.rng.pick(functions)
                } else {
                    ahead(self, 6)
                },
                register: *self.rng.pick(&[0, 1, 2, 3, 6, 7]),
                call: index < functions[0],
            };
        }
        if self.config.system && self.chance(14) {
            let target = ahead(self, 6);
            return self.system_item(target);
        }
        if self.config.memory && self.chance(5) {
            return self.stack_patch();
        }
        match self.rng.below(100) {
            0..=15 => Item::Jcc {
                condition: self.rng.below(16) as u8,
                target: ahead(self, 9),
                near: self.chance(10),
            },
            16 => Item::CountBranch {
                opcode: 0xe3,
                target: ahead(self, 9),
            },
            17..=19 => Item::Jmp {
                target: ahead(self, 6),
                near: self.chance(10),
            },
            20 | 21 if index > start => Item::Jcc {
                condition: self.rng.below(16) as u8,
                target: start + self.rng.below((index - start) as u64) as usize,
                near: self.chance(10),
            },
            22..=24 if self.config.shapes && self.chance(50) => {
                let target = if index < functions[0] && self.chance(70) {
                    *self.rng.pick(functions)
                } else {
                    ahead(self, 6)
                };
                self.detour(target)
            }
            22 | 23 if index < functions[0] => Item::Call {
                target: *self.rng.pick(functions),
            },
            24 => Item::Indirect {
                target: if index < functions[0] && self.chance(70) {
                    *self.rng.pick(functions)
                } else {
                    ahead(self, 6)
                },
                register: *self.rng.pick(&[0, 1, 2, 3, 6, 7]),
                call: self.chance(70),
            },
            25 | 26 => Item::Raw(self.patchable()),
            // Few: a patch in a loop makes the JIT translate and link everything again each time
            // round, which is most of the run time.
            27 if self.chance(if self.config.repeats { 5 } else { 40 }) => Item::Patch {
                // `program` picks one.
                target: 0,
                value: self.rng.next() as u32,
                byte: self.chance(40),
                through_alias: self.chance(40),
            },
            _ => Item::Raw(self.instruction()),
        }
    }

    fn program(&mut self) -> Program {
        let functions: Vec<usize> = (0..FUNCTIONS)
            .map(|index| PROGRAM_ITEMS + 1 + index * (FUNCTION_ITEMS + 1))
            .collect();
        let mut items = Vec::new();
        for index in 0..PROGRAM_ITEMS {
            items.push(self.body_item(index, PROGRAM_ITEMS, &functions));
        }
        items.push(Item::Raw(vec![HLT]));
        for &start in &functions {
            for index in start..start + FUNCTION_ITEMS {
                items.push(self.body_item(index, start + FUNCTION_ITEMS, &functions));
            }
            let takes_arguments = self.config.shapes && self.chance(15);
            items.push(Item::Raw(if takes_arguments {
                vec![0xc2, 8 * self.rng.below(4) as u8, 0]
            } else {
                vec![0xc3]
            }));
        }
        // A patch must land on an immediate: anywhere else it would make other instructions,
        // among them ones that reach devices or control registers.
        let patchable: Vec<usize> = (0..items.len())
            .filter(|&index| matches!(&items[index], Item::Raw(bytes) if is_patchable(bytes)))
            .collect();
        for item in &mut items {
            if let Item::Patch { target, .. } | Item::StackPatch { target, .. } = item {
                if patchable.is_empty() {
                    *item = Item::Raw(self.patchable());
                } else {
                    *target = *self.rng.pick(&patchable);
                }
            }
        }
        Program {
            items,
            legacy: self.config.legacy,
        }
    }
}

fn is_patchable(bytes: &[u8]) -> bool {
    match bytes {
        [0xb8..=0xbf, rest @ ..] | [0x05, rest @ ..] => rest.len() == 4,
        [0x81, modrm, rest @ ..] => *modrm >= 0xc0 && rest.len() == 4,
        _ => false,
    }
}

/// An offset in a page: often near its end, so accesses cross into the next one.
fn page_offset(rng: &mut Rng) -> u64 {
    match rng.below(4) {
        0 => PAGE - 1 - rng.below(72),
        1 => 0,
        2 => rng.below(PAGE / 64) * 64,
        _ => rng.below(PAGE),
    }
}

fn random_mxcsr(rng: &mut Rng) -> u32 {
    const DEFAULT: u32 = 0x1f80;
    const STICKY_AND_CONTROL: u32 = 0xe07f;
    let mut value = DEFAULT;
    if rng.below(2) == 0 {
        value |= rng.next() as u32 & STICKY_AND_CONTROL;
    }
    if rng.below(12) == 0 {
        value &= !(1 << (7 + rng.below(6)));
    }
    value
}

fn random_value(rng: &mut Rng) -> u64 {
    match rng.below(4) {
        0 => *rng.pick(&INTERESTING),
        1 => rng.below(256),
        _ => rng.next(),
    }
}

/// A 32-bit data segment that covers the window's addresses in part: up to a limit in it, or
/// from one (an expand-down segment), some with a base that brings the limit off a page's edge.
fn random_segment(rng: &mut Rng) -> crate::cpu::Seg {
    const WRITABLE_DATA: u8 = 0x92;
    const EXPAND_DOWN_DATA: u8 = 0x96;
    const READ_ONLY_DATA: u8 = 0x90;
    const BIG: u8 = 4;
    const GRANULAR: u8 = 8;
    let access = match rng.below(12) {
        0..=7 => WRITABLE_DATA,
        8..=10 => EXPAND_DOWN_DATA,
        _ => READ_ONLY_DATA,
    };
    let selector = crate::cpu::legacy_support::LEGACY_DS;
    let limit_page = (WINDOW / PAGE + rng.below(WINDOW_PAGES)) as u32;
    let base = [0, 8, PAGE as u32, 0xffff_f000, 0x7_fff0][rng.below(5) as usize];
    let descriptor = crate::cpu::test_support::descriptor(base, limit_page, access, BIG | GRANULAR);
    let mut segment = crate::cpu::legacy_support::seg_from_descriptor(selector, descriptor);
    if rng.below(4) == 0 {
        // Off a page's edge, which a descriptor of a limit this large cannot say.
        segment.limit = segment.limit.wrapping_sub(rng.below(PAGE) as u32);
    }
    if access != EXPAND_DOWN_DATA && rng.below(3) == 0 {
        segment.limit = u32::MAX;
    }
    segment
}

fn random_mxcsr_for(config: Config, rng: &mut Rng) -> u32 {
    /// Round to nearest, every exception masked, precision already raised.
    const EXACT: u32 = 0x1fa0;
    /// The other flags, DAZ and FTZ.
    const FREE: u32 = 0x805f;
    /// Every exception's mask but precision's.
    const OTHER_MASKS: u32 = 0x0f80;
    if !config.ordinary_floats || rng.below(8) == 0 {
        return random_mxcsr(rng);
    }
    let mut value = EXACT | rng.next() as u32 & FREE;
    if rng.below(4) == 0 {
        value &= !(rng.next() as u32 & OTHER_MASKS);
    }
    value
}

/// A double or two singles, mostly near 1 and often with few bits, so that results stay normal
/// and some cancel out; now and then with an exponent near an end of the range.
fn ordinary_quadword(rng: &mut Rng) -> u64 {
    fn float(rng: &mut Rng, exponent_bits: u32, mantissa_bits: u32) -> u64 {
        const NEAR: u64 = 6;
        let infinity = (1u64 << exponent_bits) - 1;
        let exponent = match rng.below(40) {
            0 => rng.below(NEAR),
            1 => infinity - rng.below(NEAR),
            // The product of two such is near an end.
            2 => infinity / 4 + rng.below(NEAR),
            3 => infinity / 4 * 3 + rng.below(NEAR),
            _ => infinity / 2 - NEAR / 2 + rng.below(NEAR),
        };
        let mantissa = rng.next() & ((1 << mantissa_bits) - 1);
        let mantissa = match rng.below(4) {
            0 => 0,
            1 => mantissa & (0xf << (mantissa_bits - 4)),
            _ => mantissa,
        };
        if rng.below(40) == 0 {
            return 0;
        }
        rng.below(2) << (exponent_bits + mantissa_bits) | exponent << mantissa_bits | mantissa
    }
    if rng.below(2) == 0 {
        float(rng, 11, 52)
    } else {
        float(rng, 8, 23) | float(rng, 8, 23) << 32
    }
}

fn ordinary_lane(rng: &mut Rng) -> u128 {
    if rng.below(10) == 0 {
        return random_lane(rng);
    }
    ordinary_quadword(rng) as u128 | (ordinary_quadword(rng) as u128) << 64
}

/// A vector lane pair: random bits, or floats that make every kind of result.
fn random_lane(rng: &mut Rng) -> u128 {
    const DOUBLES: [f64; 10] = [
        0.0,
        -0.0,
        1.0,
        -1.5,
        1e300,
        -1e-310,
        f64::INFINITY,
        f64::NAN,
        3.999,
        2147483648.0,
    ];
    let mut half = || match rng.below(5) {
        0 => rng.pick(&DOUBLES).to_bits(),
        1 => {
            let low = (*rng.pick(&DOUBLES) as f32).to_bits() as u64;
            low | ((*rng.pick(&DOUBLES) as f32).to_bits() as u64) << 32
        }
        2 => 0,
        _ => rng.next(),
    };
    half() as u128 | (half() as u128) << 64
}

/// Sets up one of the two CPUs. Called with the same arguments for both.
struct Machine {
    harness: Harness,
    /// Address of the window's first page-table entry.
    table: u64,
    /// `Cpu::cr3` of every round.
    page_tables: u64,
    /// The descriptor tables and handlers of `system.rs`, for every round.
    system_image: Vec<u8>,
    /// CS and SS of CPL 0 and 3, for `start_again`.
    privileges: [(Seg, Seg); 2],
    /// The end of the last `int n` or `int3` delivered.
    after_interrupt: u64,
    /// The window page that the instruction bytes of an exit reached into, this round
    /// (`Lockstep::allow_read_ahead`).
    read_ahead: Vec<u64>,
}

impl Machine {
    fn new(config: Config, seed: u64) -> Machine {
        let mut harness = Harness::new(&[HLT]);
        let table = if config.legacy {
            Self::legacy_tables(&mut harness, config)
        } else {
            Self::long_tables(&mut harness, config)
        };
        harness.cpu.cr4 |= CR4_OSFXSR | CR4_OSXSAVE;
        harness.cpu.cr0 |= CR0_WRITE_PROTECT;
        harness.cpu.xcr0 = XCR0_SUPPORTED;
        if config.smap {
            harness.cpu.cr4 |= CR4_SMAP;
        }
        if config.shadow_stack {
            harness.cpu.cr4 |= CR4_CET;
            harness.cpu.cet.s_cet = CET_SH_STK_EN;
            harness.cpu.cet.u_cet = CET_SH_STK_EN;
        }
        let page_tables = harness.cpu.cr3;
        let mut machine = Machine {
            harness,
            table,
            page_tables,
            system_image: Vec::new(),
            privileges: Default::default(),
            after_interrupt: 0,
            read_ahead: Vec::new(),
        };
        if config.system {
            machine.install_system(config);
        }
        if config.guest {
            machine.install_guest();
        }
        let mut rng = Rng(seed | 1);
        for page in 0..WINDOW_PAGES {
            // Runs of pages contiguous in RAM and single ones, in a permutation of the frames.
            let run = page / 8;
            let frame = if run.is_multiple_of(2) {
                page
            } else {
                run * 8 + (page * 5 + 3) % 8
            };
            machine.map(config, page, frame, &mut rng);
        }
        machine.harness.cpu.flush_tlb();
        machine
    }

    fn long_tables(harness: &mut Harness, config: Config) -> u64 {
        /// Where `boot::load` puts its tables.
        const BOOT_PAGE_TABLES: std::ops::Range<u64> = 0x9000..0x1_0000;
        let entry = |harness: &Harness, table: u64, linear: u64, shift: u32| {
            (harness.read_u64(table) & PTE_ADDRESS) + ((linear >> shift) & 0x1ff) * 8
        };
        // With SMAP the code is on supervisor pages: programs store to it with AC clear.
        if config.user {
            for address in BOOT_PAGE_TABLES.step_by(8) {
                let value = harness.read_u64(address);
                if value & PTE_P != 0 {
                    harness.write_u64(address, value | PTE_U);
                }
            }
        }
        let pml4e = harness.cpu.cr3 & PTE_ADDRESS;
        let first_directory = entry(harness, entry(harness, pml4e, 0, 30), 0, 21);
        for index in 0..CODE_AREA / PDE_SPAN {
            harness.write_u64(first_directory + index * 8, 0);
        }
        let pdpte = entry(harness, pml4e, WINDOW, 30);
        for upper in [pml4e, pdpte] {
            let value = harness.read_u64(upper);
            assert_ne!(value & PTE_P, 0, "the boot map covers the window's GiB");
            harness.write_u64(upper, value | PTE_U);
        }
        for window in [WINDOW, WINDOW_AGAIN, WINDOW_THIRD] {
            if window == WINDOW_THIRD && !config.memory {
                continue;
            }
            assert_eq!(window % PDE_SPAN, 0);
            let pde = entry(harness, pdpte, window, 21);
            harness.write_u64(pde, WINDOW_TABLE | PTE_P | PTE_W | PTE_U);
        }
        let pde = entry(harness, pdpte, CODE_ALIAS, 21);
        let user = if config.user { PTE_U } else { 0 };
        harness.write_u64(pde, CODE_AREA | PTE_P | PTE_W | PTE_LARGE | user);
        WINDOW_TABLE
    }

    fn legacy_tables(harness: &mut Harness, config: Config) -> u64 {
        enter_protected32(harness);
        let mut tables = LegacyTables::new(&mut harness.cpu);
        let flags = PTE_P | PTE_W | PTE_U;
        for linear in (CODE_AREA..HARNESS_RAM_BYTES as u64).step_by(FOUR_MIB as usize) {
            tables.map_4m(&mut harness.cpu, linear, linear, flags);
        }
        let table = tables.map_4k(&mut harness.cpu, WINDOW, WINDOW_PHYS, flags, flags);
        // The other mappings share the first one's page table.
        let first = tables.directory_entry_address(WINDOW) as usize;
        let entry = harness.read(first as u64, 4);
        for window in [WINDOW_AGAIN, WINDOW_THIRD] {
            if window == WINDOW_AGAIN || config.memory {
                let again = tables.directory_entry_address(window) as usize;
                harness.write(again as u64, &entry);
            }
        }
        assert_eq!(CODE_AREA % FOUR_MIB, 0);
        tables.map_4m(&mut harness.cpu, CODE_ALIAS, CODE_AREA, flags);
        table
    }

    /// Points window page `page` at frame `frame`, with random rights.
    fn map(&mut self, config: Config, page: u64, frame: u64, rng: &mut Rng) {
        let mut flags = match rng.below(20) {
            0..=8 => PTE_P | PTE_W,
            9..=14 => PTE_P | PTE_W | PTE_U,
            15 | 16 => PTE_P,
            17 => PTE_P | PTE_U,
            _ => 0,
        };
        // Pages that both privileges and both SMAP states can use keep programs going.
        if config.user && rng.below(3) != 0 {
            flags |= PTE_U;
        }
        flags |= rng.next() & (PTE_ACCESSED | PTE_DIRTY);
        if config.shadow_stack && page >= WINDOW_PAGES - SHADOW_PAGES {
            flags = PTE_P | PTE_ACCESSED | PTE_DIRTY;
            if page == WINDOW_PAGES - 1 {
                flags |= PTE_U;
            }
        }
        let mut entry = (WINDOW_PHYS + frame * PAGE) | flags;
        if config.devices && DEVICE_PAGES.contains(&page) {
            entry = APIC_BASE | PTE_P | PTE_ACCESSED | PTE_DIRTY;
            if page != DEVICE_PAGES[DEVICE_PAGES.len() - 1] {
                entry |= PTE_W;
            }
            if config.user {
                entry |= PTE_U;
            }
        }
        if config.legacy {
            self.harness
                .write(self.table + page * 4, &(entry as u32).to_le_bytes());
        } else {
            self.harness.write_u64(self.table + page * 8, entry);
        }
    }

    fn page_flags(&self, config: Config, page: u64) -> u64 {
        if config.legacy {
            let entry = self.harness.read(self.table + page * 4, 4);
            u32::from_le_bytes(entry.try_into().unwrap()) as u64
        } else {
            self.harness.read_u64(self.table + page * 8)
        }
    }

    /// Puts the APIC back as it was for the first program and starts its timer, which counts
    /// guest time by the instruction from here. Its interrupt stays masked.
    fn arm_timer(&mut self) {
        let now = self.harness.cpu.now_ns();
        let mut devices = self.harness.cpu.dev.lock();
        let apic = devices.lapic_mut();
        apic.init_reset();
        for (register, value) in [
            (APIC_ID, 0),
            (APIC_TIMER_DIVIDE, APIC_DIVIDE_BY_1),
            (APIC_TIMER_INITIAL, u32::MAX),
        ] {
            apic.write_register(register, value, now).unwrap();
        }
    }

    /// Every register of the APIC, for programs that write them.
    fn apic_registers(&self) -> Vec<Option<u32>> {
        let now = self.harness.cpu.now_ns();
        let mut devices = self.harness.cpu.dev.lock();
        let apic = devices.lapic_mut();
        APIC_PAGE_REGISTERS
            .step_by(APIC_REGISTER_STRIDE)
            .map(|register| apic.read_register(register, now))
            .collect()
    }

    fn fill_window(&mut self, config: Config, seed: u64) {
        let mut rng = Rng(seed ^ 0x5555_aaaa | 1);
        let mut data = vec![0u8; (WINDOW_PAGES * PAGE) as usize];
        for chunk in data.chunks_mut(8) {
            let value = match rng.0 & 3 {
                0 => 0,
                _ if config.ordinary_floats => ordinary_quadword(&mut rng),
                _ => rng.next(),
            };
            chunk.copy_from_slice(&value.to_le_bytes());
            rng.next();
        }
        // As code: a wild jump may have had an earlier program run the window's old contents.
        self.write_code(WINDOW_PHYS, &data);
    }

    /// The state a round starts in: registers by role, vector registers, flags and privilege.
    fn begin_round(&mut self, config: Config, roles: &Roles, start: u64, seed: u64) {
        let mut rng = Rng(seed | 1);
        rng.next();
        let user = config.user && rng.below(2) == 0;
        let usable: Vec<u64> = (0..WINDOW_PAGES)
            .filter(|&page| {
                let flags = self.page_flags(config, page);
                flags & PTE_P != 0 && flags & PTE_W != 0 && (!user || flags & PTE_U != 0)
            })
            .collect();
        let pointer = |rng: &mut Rng| {
            if config.devices && rng.below(3) == 0 {
                let register = *rng.pick(&[APIC_TIMER_CURRENT, APIC_TIMER_INITIAL]) as u64;
                let byte = if rng.below(2) == 0 { 0 } else { rng.below(8) };
                return WINDOW + *rng.pick(&DEVICE_PAGES) * PAGE + register + byte;
            }
            // A program can have cleared the whole page table (`rep stos` at CR3).
            let page = if rng.below(12) == 0 || usable.is_empty() {
                rng.below(WINDOW_PAGES)
            } else {
                *rng.pick(&usable[..usable.len().min(12)])
            };
            let window = if rng.below(8) == 0 {
                WINDOW_AGAIN
            } else {
                WINDOW
            };
            window + page * PAGE + page_offset(rng)
        };
        if config.devices {
            self.arm_timer();
        }
        if config.legacy {
            if user {
                enter_ring3(&mut self.harness, 0);
            } else {
                let cs = crate::cpu::legacy_support::LEGACY_CS;
                let ds = crate::cpu::legacy_support::LEGACY_DS;
                use crate::cpu::legacy_support::flat_segment;
                self.harness.cpu.seg = [flat_segment(ds, 0x92, 0xc); 6];
                self.harness.cpu.seg[crate::cpu::SEG_CS] = flat_segment(cs, 0x9a, 0xc);
                self.harness.cpu.set_cpl(0);
            }
        } else if config.system {
            self.begin_system_round(config, user, &mut rng);
        } else {
            self.harness.cpu.set_cpl(if user { 3 } else { 0 });
        }
        let cpu = &mut self.harness.cpu;
        let mask = if config.legacy {
            u32::MAX as u64
        } else {
            u64::MAX
        };
        for register in 0..16u8 {
            let value = if roles.pointers.contains(&register) || register == RSP_NUMBER {
                let address = pointer(&mut rng);
                if register == RSP_NUMBER && rng.below(4) != 0 {
                    address & !7
                } else {
                    address
                }
            } else if register == roles.index {
                rng.below(64)
            } else {
                random_value(&mut rng) & mask
            };
            cpu.gpr[register as usize] = if config.legacy && register >= 8 {
                0
            } else {
                value
            };
        }
        let lane = if config.ordinary_floats {
            ordinary_lane
        } else {
            random_lane
        };
        for register in 0..16 {
            cpu.xmm[register] = lane(&mut rng);
            cpu.ymm_hi[register] = lane(&mut rng);
            cpu.zmm_hi[register] = [lane(&mut rng), lane(&mut rng)];
            cpu.zmm_extra[register] = std::array::from_fn(|_| lane(&mut rng));
        }
        for mask in &mut cpu.opmask {
            *mask = random_value(&mut rng);
        }
        cpu.mxcsr = random_mxcsr_for(config, &mut rng);
        cpu.fcw = 0x37f;
        cpu.fsw = 0;
        cpu.ftw = 0;
        cpu.seg[SEG_FS].base = rng.below(3) * PAGE;
        cpu.seg[SEG_GS].base = rng.below(3) * 8;
        if config.segments {
            for index in [SEG_FS, SEG_GS] {
                cpu.seg[index] = random_segment(&mut rng);
            }
        }
        // Whole: a stray popf can have set TF, which would single-step from then on.
        cpu.eflags = 0;
        cpu.set_eflags_arith(rng.next() & ARITH);
        if rng.below(10) == 0 {
            cpu.eflags |= DF;
        }
        if rng.below(3) == 0 {
            cpu.eflags |= AC;
        }
        if config.shadow_stack {
            let page = WINDOW_PAGES - if user { 1 } else { 2 };
            cpu.cet.ssp = WINDOW + page * PAGE + PAGE / 2;
        }
        if config.vectors {
            // Now and then one reason for vector instructions to fault. A block checks once, so
            // a way into a join that has not checked must not count as one that has.
            cpu.cr0 &= !CR0_TASK_SWITCHED;
            cpu.cr4 |= CR4_OSFXSR | CR4_OSXSAVE;
            cpu.xcr0 = XCR0_SUPPORTED;
            match rng.below(32) {
                0 | 1 => cpu.cr0 |= CR0_TASK_SWITCHED,
                2 => cpu.cr4 &= !CR4_OSFXSR,
                3 => cpu.cr4 &= !CR4_OSXSAVE,
                4 => cpu.xcr0 &= !XCR0_AVX512,
                _ => {}
            }
        }
        cpu.rip = start;
        cpu.halted = false;
    }
}

struct Lockstep {
    config: Config,
    interpreter: Machine,
    jit: Machine,
    /// The registers the last round began with.
    round_start: String,
    describe_rounds: bool,
    /// The engines may differ from here on, so the rest of the program says nothing: after an exit
    /// the harness has no answer to (`run_jit`), or where they used a stale translation.
    gave_up: bool,
    /// How far apart the clocks may be after the last `run_jit` (`cut_long_rep`).
    clock_slack: u64,
    coverage: Coverage,
}

/// What the programs reached, printed by `hunt`: a change to the generator that makes most rounds
/// end in their first instructions would otherwise go unnoticed.
#[derive(Default, Debug)]
struct Coverage {
    rounds: u64,
    halted: u64,
    deadlines: u64,
    page_faults: u64,
    protection_faults: u64,
    invalid_opcodes: u64,
    other_faults: u64,
    vm_exits: u64,
    /// Of `vm_exits`, those from the middle of an event's delivery.
    delivery_exits: u64,
    /// Programs that `run_jit` gave up on, and differences dropped because of a page-table entry
    /// changed without its `invlpg`. Either hides bugs if it is more than a tiny share.
    given_up: u64,
    stale_translations: u64,
    /// Stops after such a change without a difference, where both TLBs were flushed.
    stale_translations_flushed: u64,
    /// Stops where the clocks differed by a tick a cut `rep` explains.
    clock_differences: u64,
    instructions: u64,
}

/// What a round is told to do, all of it derived from the seed.
struct RoundPlan {
    index: u64,
    seed: u64,
    /// Deadlines at random points, not only the end of the budget.
    deadlines: bool,
}

impl Lockstep {
    /// Machines for the batch of the program `seed`; `None` on a host without a JIT.
    fn new(config: Config, seed: u64) -> Option<Lockstep> {
        /// Where the JIT's RAM starts in a host page. A machine's starts one (`GuestRam::zeroed`),
        /// which would hide a test of the host address where the guest's counts. The host's
        /// atomics need 8 bytes, natively cmpxchg16b's 16. So do x86-64's SSE instructions, which
        /// take an operand the guest has aligned straight from its RAM.
        const RAM_PAGE_OFFSETS: &[usize] = if cfg!(target_arch = "wasm32") {
            &[0, 8, 16, 40]
        } else if cfg!(target_arch = "x86_64") {
            &[0, 16, 32, 48]
        } else {
            &[0, 8, 16, 32, 40]
        };
        let mut interpreter = Machine::new(config, MACHINE_SEED);
        let mut jit = Machine::new(config, MACHINE_SEED);
        let batch = (seed / CODE_SLOTS) as usize;
        let offset = RAM_PAGE_OFFSETS[batch % RAM_PAGE_OFFSETS.len()];
        jit.harness.place_ram_at_page_offset(offset);
        if !jit.harness.enable_jit() {
            return None;
        }
        if config.ordered {
            for machine in [&mut interpreter, &mut jit] {
                machine.harness.cpu.ordered_memory = true;
            }
            let compiler = jit.harness.cpu.jit.as_mut().unwrap();
            compiler.set_ordered_memory(true);
        }
        Some(Lockstep {
            config,
            interpreter,
            jit,
            round_start: String::new(),
            describe_rounds: false,
            gave_up: false,
            clock_slack: 0,
            coverage: Coverage::default(),
        })
    }

    fn both(&mut self) -> [&mut Machine; 2] {
        [&mut self.interpreter, &mut self.jit]
    }

    /// Runs the interpreter's machine for the `retired` ticks the JIT's took to `stop`. Where the
    /// clocks may differ (`clock_slack`) it goes to the same state instead, if one is that near,
    /// and takes over the JIT's clock.
    fn run_interpreter(&mut self, retired: u64, stop: &Stop, slot_address: u64) -> Stop {
        let slack = std::mem::take(&mut self.clock_slack);
        if slack == 0 {
            return self.interpreter.harness.run(retired);
        }
        let clock = self.jit.harness.cpu.icount;
        let mut expected = self
            .interpreter
            .harness
            .run(retired.saturating_sub(slack).max(1));
        loop {
            let ticks = self.interpreter.harness.cpu.icount;
            if ticks.abs_diff(clock) <= slack && expected == *stop {
                self.interpreter.harness.cpu.icount = clock;
                if self.compare(slot_address).is_none() {
                    self.coverage.clock_differences += (ticks != clock) as u64;
                    return expected;
                }
                self.interpreter.harness.cpu.icount = ticks;
            }
            if expected != Stop::Limit || ticks >= clock + slack {
                return expected;
            }
            expected = self.interpreter.harness.run(1);
        }
    }

    fn compare(&mut self, slot_address: u64) -> Option<String> {
        self.allow_read_ahead();
        let (jit, interpreter) = (&self.jit.harness, &self.interpreter.harness);
        let (ours, oracle) = (jit.snapshot(), interpreter.snapshot());
        if ours != oracle {
            return Some(describe(&ours, &oracle));
        }
        if jit.cpu.cr2 != interpreter.cpu.cr2 {
            return Some(format!(
                "cr2: jit {:#x}, interpreter {:#x}",
                jit.cpu.cr2, interpreter.cpu.cr2
            ));
        }
        if self.config.devices {
            let (ours, oracle) = (self.jit.apic_registers(), self.interpreter.apic_registers());
            if ours != oracle {
                return Some(format!("APIC: jit {ours:x?}, interpreter {oracle:x?}"));
            }
        }
        let table = self.interpreter.table;
        let mut ranges = vec![
            ("window", WINDOW_PHYS, WINDOW_PAGES * PAGE),
            ("page table", table, PAGE),
            ("code", slot_address, CODE_SLOT_BYTES),
        ];
        if self.config.guest && !self.config.transparent {
            ranges.extend(guest::CHANGING_MEMORY);
        }
        if self.config.system {
            ranges.extend(system::changing_memory(slot_address));
            let (ours, oracle) = (
                self.jit.system_registers(),
                self.interpreter.system_registers(),
            );
            if ours != oracle {
                return Some(format!("jit {ours:x?}, interpreter {oracle:x?}"));
            }
        }
        for (name, start, length) in ranges {
            let range = start as usize..(start + length) as usize;
            let (ours, oracle) = (&jit.cpu.ram[range.clone()], &interpreter.cpu.ram[range]);
            if ours != oracle {
                let offset = ours.iter().zip(oracle).position(|(a, b)| a != b).unwrap();
                return Some(format!(
                    "{name} differs at +{offset:#x}: jit {:02x?}, interpreter {:02x?}",
                    &ours[offset..(offset + 16).min(ours.len())],
                    &oracle[offset..(offset + 16).min(ours.len())]
                ));
            }
        }
        None
    }

    /// Interrupts both; `Some` if the round is over, with the difference if there is one.
    fn interrupt(
        &mut self,
        vector: u8,
        software: bool,
        slot_address: u64,
        rng: &mut Rng,
    ) -> Option<Option<String>> {
        let mut ends = self
            .both()
            .map(|machine| machine.interrupt(vector, software));
        if self.config.transparent && !self.settle(slot_address, rng) {
            if self.gave_up {
                return Some(None);
            }
            ends[1] = Some(guest::TRIPLE_FAULT.into());
        }
        let [oracle, ours] = &ends;
        if ours != oracle {
            return Some(Some(format!(
                "interrupt {vector:#x}: jit {ours:?}, interpreter {oracle:?}"
            )));
        }
        ours.is_some().then_some(None)
    }

    /// One round of the program at `slot_address + offset`.
    fn round(
        &mut self,
        program: &Program,
        roles: &Roles,
        slot_address: u64,
        offset: u64,
        plan: &RoundPlan,
    ) -> Option<String> {
        let config = self.config;
        let mut rng = Rng(plan.seed ^ 0xc3c3_3c3c | 1);
        rng.next();
        if config.guest {
            for machine in self.both() {
                machine.leave_guest();
                machine.read_ahead.clear();
            }
        }
        if plan.index != 0 && rng.below(5) == 0 {
            let page = rng.below(WINDOW_PAGES);
            let frame = rng.below(WINDOW_PAGES - SHADOW_PAGES);
            let rights = rng.next();
            for machine in self.both() {
                machine.map(config, page, frame, &mut Rng(rights | 1));
                machine.harness.cpu.flush_tlb();
            }
        }
        let code_base = if rng.below(3) == 0 || config.repeats {
            CODE_ALIAS + (slot_address - CODE_AREA)
        } else {
            slot_address
        };
        let base = code_base + offset;
        // Absolute addresses in the code depend on where it runs.
        let (mut code, starts) = program.assemble(base);
        let end = code.len();
        // For a program that runs off its end (a reduced one may).
        code.extend([HLT; TRAILING_HALTS]);
        let twin = config.system.then(|| {
            // The same one every round with `Config::repeats`, or writing it would drop its blocks.
            let seed = if config.repeats {
                slot_address
            } else {
                plan.seed
            };
            let (mut twin, _) = program.twin(seed).assemble(base);
            twin.extend([HLT; TRAILING_HALTS]);
            twin
        });
        for machine in self.both() {
            machine.write_code(slot_address + offset, &code);
            if let Some(twin) = &twin {
                machine.write_code(slot_address + offset + system::TWIN_DISTANCE, twin);
            }
            machine.begin_round(config, roles, base, plan.seed);
            if config.guest && !config.transparent {
                machine.enter_guest(config, slot_address, plan.seed);
            }
        }
        if config.transparent {
            self.jit.enter_guest(config, slot_address, plan.seed);
        }
        self.round_start = if self.describe_rounds {
            self.interpreter.harness.cpu.dump_regs()
        } else {
            String::new()
        };
        self.coverage.rounds += 1;
        let first_registers = self.interpreter.harness.cpu.gpr;
        let mut repeats = if config.repeats { REPEATS } else { 0 };
        let begin = self.interpreter.harness.cpu.icount;
        for _ in 0..MAX_STOPS {
            let used = self.interpreter.harness.cpu.icount - begin;
            if used >= ROUND_BUDGET {
                break;
            }
            let budget = if plan.deadlines && rng.below(3) == 0 {
                1 + rng.below(60)
            } else {
                ROUND_BUDGET - used
            };
            let from = self.interpreter.harness.cpu.rip;
            let mapped = config.system.then(|| self.interpreter.mappings());
            let stop = self.run_jit(slot_address, budget, &mut rng);
            if self.gave_up {
                self.coverage.given_up += 1;
                return None;
            }
            let retired = self
                .jit
                .harness
                .cpu
                .icount
                .wrapping_sub(self.interpreter.harness.cpu.icount);
            if retired as i64 <= 0 {
                return Some(format!(
                    "the JIT's icount moved by {} from {from:#x} ({stop:?})",
                    retired as i64
                ));
            }
            let expected = self.run_interpreter(retired, &stop, slot_address);
            // Without the `invlpg` of a `remap` either translation may be used (SDM 3A 4.10), and
            // each engine's TLB holds what it happens to hold.
            if mapped.is_some_and(|mapped| {
                self.interpreter.has_stray_mapping(
                    &mapped,
                    slot_address + offset,
                    &code,
                    twin.as_deref(),
                )
            }) {
                if stop != expected || self.compare(slot_address).is_some() {
                    self.coverage.stale_translations += 1;
                    self.gave_up = true;
                    return None;
                }
                for machine in self.both() {
                    machine.harness.cpu.flush_tlb();
                }
                self.coverage.stale_translations_flushed += 1;
            }
            if stop != expected {
                let difference = self.compare(slot_address).unwrap_or_default();
                return Some(format!(
                    "round {} from {from:#x}, {retired} instructions: jit {stop:?} at {:#x}, interpreter {expected:?} at {:#x}, {difference}",
                    plan.index, self.jit.harness.cpu.rip, self.interpreter.harness.cpu.rip,
                ));
            }
            if let Some(difference) = self.compare(slot_address) {
                return Some(format!(
                    "round {} from {from:#x}, {retired} instructions, {stop:?}: {difference}",
                    plan.index
                ));
            }
            let coverage = &mut self.coverage;
            coverage.instructions += retired;
            *match stop {
                Stop::Halted | Stop::Exit(_) => &mut coverage.halted,
                Stop::Limit => &mut coverage.deadlines,
                Stop::Fault {
                    vector: VECTOR_PAGE_FAULT,
                    ..
                } => &mut coverage.page_faults,
                Stop::Fault {
                    vector: VECTOR_GENERAL_PROTECTION | VECTOR_STACK_FAULT,
                    ..
                } => &mut coverage.protection_faults,
                Stop::Fault {
                    vector: VECTOR_INVALID_OPCODE,
                    ..
                } => &mut coverage.invalid_opcodes,
                Stop::Fault { .. } => &mut coverage.other_faults,
            } += 1;
            let in_program = |machine: &Machine| {
                let at = machine.harness.cpu.rip.wrapping_sub(base);
                starts.contains(&(at as usize))
            };
            match stop {
                Stop::Halted if config.guest && !self.jit.harness.cpu.runs_guest() => {
                    let seed = rng.next();
                    let coverage = &mut self.coverage;
                    let entered =
                        self.interpreter
                            .handle_exit(config, slot_address, seed, coverage);
                    let ours = &mut Coverage::default();
                    if self.jit.handle_exit(config, slot_address, seed, ours) != entered {
                        return Some("only one guest was shut down".into());
                    }
                    if !entered {
                        break;
                    }
                }
                Stop::Halted if repeats > 0 => {
                    repeats -= 1;
                    let user = config.user && rng.below(2) == 0;
                    for machine in self.both() {
                        machine.start_again(base, first_registers, user);
                    }
                }
                Stop::Halted | Stop::Exit(_) => break,
                Stop::Fault {
                    vector,
                    software: true,
                    ..
                } if config.system => {
                    if let Some(end) = self.interrupt(vector, true, slot_address, &mut rng) {
                        return end;
                    }
                }
                // Only between items: one of them must not be interrupted halfway (`system.rs`).
                Stop::Limit if config.system && in_program(&self.interpreter) => {
                    if rng.below(2) == 0 {
                        let vector = system::random_interrupt(&mut rng);
                        if let Some(end) = self.interrupt(vector, false, slot_address, &mut rng) {
                            return end;
                        }
                    }
                }
                Stop::Limit => {}
                Stop::Fault {
                    vector: VECTOR_DEBUG,
                    ..
                } => break,
                Stop::Fault {
                    vector, error_code, ..
                } if config.guest && config.system && rng.below(3) == 0 => {
                    let mut ends = self.both().map(|machine| machine.fault(vector, error_code));
                    if config.transparent && !self.settle(slot_address, &mut rng) {
                        if self.gave_up {
                            return None;
                        }
                        ends[1] = Some(guest::TRIPLE_FAULT.into());
                    }
                    if ends[0] != ends[1] {
                        return Some(format!("fault {vector:#x}: interpreter and jit {ends:?}"));
                    }
                    if ends[0].is_some() {
                        break;
                    }
                }
                Stop::Fault { .. } => {
                    let at = self.interpreter.harness.cpu.rip.wrapping_sub(base);
                    let next = starts.iter().find(|&&start| start as u64 > at);
                    match next {
                        Some(&next) if next < end && rng.below(4) != 0 => {
                            for machine in self.both() {
                                machine.harness.cpu.rip = base + next as u64;
                            }
                            if config.system && rng.below(4) == 0 {
                                let vector = system::random_interrupt(&mut rng);
                                if let Some(end) =
                                    self.interrupt(vector, false, slot_address, &mut rng)
                                {
                                    return end;
                                }
                            }
                        }
                        _ if repeats > 0 => {
                            repeats -= 1;
                            let user = config.user && rng.below(2) == 0;
                            for machine in self.both() {
                                machine.start_again(base, first_registers, user);
                            }
                        }
                        _ => break,
                    }
                }
            }
        }
        None
    }
}

impl Machine {
    /// Replaces the program's bytes where they changed, as a store or DMA would.
    fn write_code(&mut self, address: u64, code: &[u8]) {
        if self.harness.read(address, code.len()) == code {
            return;
        }
        self.harness.write(address, code);
        for page in address / PAGE..=(address + code.len() as u64 - 1) / PAGE {
            if self.harness.cpu.page_has_code[page as usize] != 0 {
                self.harness.cpu.code_written(page as usize);
            }
        }
        self.harness.cpu.block_exit_requested = false;
    }
}

/// The fields of two snapshots that differ.
fn describe(ours: &Snapshot, oracle: &Snapshot) -> String {
    let mut text = String::new();
    let mut note = |name: String, ours: String, oracle: String| {
        if ours != oracle {
            text += &format!("{name}: jit {ours}, interpreter {oracle}; ");
        }
    };
    for index in 0..16 {
        note(
            format!("r{index}"),
            format!("{:#x}", ours.gpr[index]),
            format!("{:#x}", oracle.gpr[index]),
        );
        let vector = |state: &Snapshot| {
            format!(
                "{:032x?} {:032x} {:032x}",
                state.zmm_hi[index], state.ymm_hi[index], state.xmm[index]
            )
        };
        note(format!("zmm{index}"), vector(ours), vector(oracle));
        note(
            format!("zmm{}", index + 16),
            format!("{:032x?}", ours.zmm_extra[index]),
            format!("{:032x?}", oracle.zmm_extra[index]),
        );
    }
    let rest = |state: &Snapshot| {
        format!(
            "rip {:#x} eflags {:#x} k {:x?} mxcsr {:#x} icount {} ssp {:#x} x87 {:x?} {:x} {:x} {:x} cpl {}",
            state.rip,
            state.eflags,
            state.opmask,
            state.mxcsr,
            state.icount,
            state.ssp,
            state.st,
            state.fcw,
            state.fsw,
            state.ftw,
            state.cpl
        )
    };
    note("state".into(), rest(ours), rest(oracle));
    text
}

struct Case {
    config: Config,
    seed: u64,
    program: Program,
    roles: Roles,
    slot: u64,
    offset: u64,
}

impl Case {
    fn new(config: Config, seed: u64, slot: u64, probe: &mut Probe) -> Case {
        let mut generator = Generator::new(seed, config, probe);
        let program = generator.program();
        // Anywhere in the first page, so programs cross into the next one at every point.
        let offset = generator.rng.below(PAGE);
        Case {
            config,
            seed,
            program,
            roles: generator.roles,
            slot,
            offset,
        }
    }

    fn slot_address(&self) -> u64 {
        CODE_AREA + self.slot * CODE_SLOT_BYTES
    }

    fn run(&self, lockstep: &mut Lockstep, rounds: &[u64], deadlines: bool) -> Option<String> {
        let slot_address = self.slot_address();
        for machine in lockstep.both() {
            machine.fill_window(self.config, self.seed);
        }
        lockstep.gave_up = false;
        rounds.iter().find_map(|&index| {
            let plan = RoundPlan {
                index,
                seed: self
                    .seed
                    .wrapping_mul(0x2545_f491_4f6c_dd1d)
                    .wrapping_add(index.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                deadlines,
            };
            // An assertion in either engine is a failure like any other, to be reduced. (Where a
            // panic aborts, as in WebAssembly, it ends the run.)
            if lockstep.gave_up {
                return None;
            }
            let round = std::panic::AssertUnwindSafe(|| {
                lockstep.round(&self.program, &self.roles, slot_address, self.offset, &plan)
            });
            std::panic::catch_unwind(round).unwrap_or_else(|panic| {
                let message = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()));
                Some(format!("panicked: {}", message.unwrap_or_default()))
            })
        })
    }

    fn run_alone(&self, rounds: &[u64], deadlines: bool) -> Option<String> {
        let mut lockstep = Lockstep::new(self.config, self.seed)?;
        lockstep.describe_rounds = true;
        let difference = self.run(&mut lockstep, rounds, deadlines)?;
        Some(format!("{difference}\nstart {}", lockstep.round_start))
    }

    /// Drops whatever the failure does not need and describes what is left.
    fn reduce(mut self, first_difference: String) -> String {
        let mut rounds: Vec<u64> = (0..ROUNDS).collect();
        let mut deadlines = true;
        let Some(mut difference) = self.run_alone(&rounds, deadlines) else {
            return format!(
                "{:?} seed {}: only after other programs: {first_difference}",
                self.config, self.seed
            );
        };
        if let Some(simpler) = self.run_alone(&rounds, false) {
            (deadlines, difference) = (false, simpler);
        }
        for index in (0..ROUNDS).rev() {
            let fewer: Vec<u64> = rounds.iter().copied().filter(|&r| r != index).collect();
            if let Some(simpler) = self.run_alone(&fewer, deadlines) {
                (rounds, difference) = (fewer, simpler);
            }
        }
        loop {
            let mut progress = false;
            for index in 0..self.program.items.len() {
                if matches!(self.program.items[index], Item::Nothing) {
                    continue;
                }
                let kept = std::mem::replace(&mut self.program.items[index], Item::Nothing);
                match self.run_alone(&rounds, deadlines) {
                    Some(simpler) => {
                        difference = simpler;
                        progress = true;
                    }
                    None => self.program.items[index] = kept,
                }
            }
            if !progress {
                break;
            }
        }
        let (code, _) = self.program.assemble(self.slot_address() + self.offset);
        let hex: Vec<String> = code.iter().map(|byte| format!("{byte:02x}")).collect();
        let items: Vec<&Item> = self
            .program
            .items
            .iter()
            .filter(|item| !matches!(item, Item::Nothing))
            .collect();
        format!(
            "{:?} seed {} rounds {rounds:?} deadlines {deadlines} at {:#x}: {difference}\ncode {}\nitems {items:x?}",
            self.config,
            self.seed,
            self.slot_address() + self.offset,
            hex.join("")
        )
    }
}

/// The page rights and frames a pair of machines starts with.
const MACHINE_SEED: u64 = 0x1357_9bdf;

/// Runs programs `first..first + count` of `config`; returns the first failure.
fn run_batch(config: Config, first: u64, count: u64, coverage: &mut Coverage) -> Option<String> {
    let mut lockstep = Lockstep::new(config, first)?;
    lockstep.coverage = std::mem::take(coverage);
    let mut probe = Probe::new(config);
    let rounds: Vec<u64> = (0..ROUNDS).collect();
    for index in 0..count {
        // Its machines have gone different ways.
        if lockstep.gave_up {
            let coverage = std::mem::take(&mut lockstep.coverage);
            lockstep = Lockstep::new(config, first)?;
            lockstep.coverage = coverage;
        }
        let case = Case::new(config, first + index, index % CODE_SLOTS, &mut probe);
        if let Some(difference) = case.run(&mut lockstep, &rounds, true) {
            *coverage = std::mem::take(&mut lockstep.coverage);
            drop(lockstep);
            return Some(case.reduce(difference));
        }
    }
    *coverage = lockstep.coverage;
    None
}

#[track_caller]
fn check_config(config: Config) {
    const PROGRAMS: u64 = 48;
    let _guard = super::serialize_jit_tests();
    if let Some(failure) = run_batch(
        config,
        1,
        PROGRAMS / fewer_rounds(),
        &mut Coverage::default(),
    ) {
        panic!("{failure}");
    }
}

macro_rules! fuzz_tests {
    ($($name:ident => $config:expr,)*) => {
        $(#[test]
        fn $name() {
            check_config(CONFIGS[$config]);
        })*
    };
}

fuzz_tests! {
    integer_programs => 0,
    vector_programs => 1,
    vector_programs_at_both_privileges => 2,
    programs_under_smap => 3,
    programs_with_shadow_stacks => 4,
    flat_32_bit_programs => 5,
    flat_32_bit_vector_programs_at_both_privileges => 6,
    vector_programs_under_smap_with_shadow_stacks => 7,
    float_programs_at_both_privileges => 8,
    flat_32_bit_float_programs => 9,
    programs_of_vector_sequences_at_both_privileges => 10,
    flat_32_bit_programs_of_vector_sequences => 11,
    programs_with_uncommon_instructions => 12,
    programs_with_device_pages_at_both_privileges => 13,
    flat_32_bit_programs_with_device_pages => 14,
    shaped_programs => 15,
    shaped_vector_programs_at_both_privileges => 16,
    shaped_vector_programs_under_smap_with_shadow_stacks => 17,
    shaped_flat_32_bit_vector_programs_at_both_privileges => 18,
    shaped_flat_32_bit_programs_with_segment_limits => 19,
    shaped_vector_programs_with_device_pages => 20,
    programs_with_interrupts_and_remapped_pages => 21,
    shaped_vector_programs_with_interrupts_at_both_privileges => 22,
    shaped_programs_with_interrupts_under_smap => 23,
    memory_programs_with_remapped_pages_at_both_privileges => 26,
    memory_programs_under_smap => 28,
    flat_32_bit_memory_programs_at_both_privileges => 29,
    memory_programs_in_a_guest_at_both_privileges => 32,
    shaped_flat_32_bit_vector_programs_in_a_guest => 34,
    shaped_programs_under_smap_with_shadow_stacks_in_a_guest => 35,
    programs_with_far_transfers_at_both_privileges => 36,
    programs_with_interrupts_in_a_guest_at_both_privileges => 38,
    programs_with_interrupts_that_must_not_notice_a_hypervisor => 40,
    memory_programs_with_shadow_stacks_that_must_not_notice_a_hypervisor => 41,
    repeated_programs_with_remapped_code_at_both_privileges => 44,
    repeated_programs_that_must_not_notice_a_hypervisor => 46,
    float_programs_the_jit_computes_in_line => 48,
    float_programs_the_jit_computes_in_line_with_flags_in_flight => 49,
}

#[test]
fn programs_with_ordered_memory() {
    const VECTORS: usize = 1;
    const SHADOW_STACKS: usize = 4;
    for config in [VECTORS, SHADOW_STACKS] {
        check_config(Config {
            ordered: true,
            ..CONFIGS[config]
        });
    }
}

#[test]
fn programs_of_flag_instructions() {
    const VECTORS_AT_BOTH_PRIVILEGES: usize = 2;
    for config in [CONFIGS[0], CONFIGS[VECTORS_AT_BOTH_PRIVILEGES]] {
        check_config(Config {
            flags: true,
            ..config
        });
    }
}

#[test]
fn programs_of_flag_instructions_without_bit_count_instructions() {
    without_bit_count_instructions(|| {
        check_config(Config {
            flags: true,
            ..CONFIGS[0]
        })
    });
}

/// Runs until `UEMULATOR_FUZZ_SECONDS` have passed, from `UEMULATOR_FUZZ_SEED` on (in millions),
/// printing every failure; `UEMULATOR_FUZZ_CONFIG` keeps to one of `CONFIGS`, and
/// `UEMULATOR_FUZZ_ORDERED=1`, `UEMULATOR_FUZZ_FLAGS=1` and `UEMULATOR_FUZZ_SEQUENCES=1` set
/// `Config::ordered`, `Config::flags` and, where there are vectors, `Config::sequences`.
/// `UEMULATOR_FUZZ_UNCOMMON=1` and `UEMULATOR_FUZZ_DEVICES=1` set the fields of those names.
/// `UEMULATOR_FUZZ_WITHOUT_CSSC=1` is for `without_bit_count_instructions`.
#[test]
#[ignore = "runs for as long as UEMULATOR_FUZZ_SECONDS says"]
fn hunt() {
    if std::env::var("UEMULATOR_FUZZ_WITHOUT_CSSC").is_ok_and(|value| value != "0") {
        without_bit_count_instructions(run_hunt);
    } else {
        run_hunt();
    }
}

fn run_hunt() {
    const SEEDS_PER_START: u64 = 1_000_000;
    const DEFAULT_SECONDS: u64 = 60;
    const MAX_FAILURES: usize = 12;
    let setting = |name: &str| std::env::var(name).ok().and_then(|text| text.parse().ok());
    let seconds: u64 = setting("UEMULATOR_FUZZ_SECONDS").unwrap_or(DEFAULT_SECONDS);
    let only: Option<usize> = setting("UEMULATOR_FUZZ_CONFIG").map(|config: u64| config as usize);
    let ordered = setting("UEMULATOR_FUZZ_ORDERED").is_some_and(|value| value != 0);
    let flags = setting("UEMULATOR_FUZZ_FLAGS").is_some_and(|value| value != 0);
    let sequences = setting("UEMULATOR_FUZZ_SEQUENCES").is_some_and(|value| value != 0);
    let uncommon = setting("UEMULATOR_FUZZ_UNCOMMON").is_some_and(|value| value != 0);
    let devices = setting("UEMULATOR_FUZZ_DEVICES").is_some_and(|value| value != 0);
    // The offset, a multiple of `CODE_SLOTS`, goes straight to the batch with a reported seed.
    let mut seed = setting("UEMULATOR_FUZZ_SEED").unwrap_or(0) * SEEDS_PER_START
        + setting("UEMULATOR_FUZZ_OFFSET").unwrap_or(0) / CODE_SLOTS * CODE_SLOTS;
    let _guard = super::serialize_jit_tests();
    let started = std::time::Instant::now();
    let mut failures = 0;
    let mut programs = 0;
    let mut coverage: [Coverage; CONFIGS.len()] = std::array::from_fn(|_| Coverage::default());
    'hunt: loop {
        for (index, &config) in CONFIGS.iter().enumerate() {
            let config = Config {
                ordered: config.ordered || ordered,
                flags: config.flags || flags,
                sequences: config.sequences || (sequences && config.vectors),
                uncommon: config.uncommon || uncommon,
                devices: config.devices || devices,
                ..config
            };
            if only.is_some_and(|only| only != index) {
                continue;
            }
            if started.elapsed().as_secs() >= seconds {
                break 'hunt;
            }
            if let Some(failure) = run_batch(config, seed, CODE_SLOTS, &mut coverage[index]) {
                println!("FAILURE config {index}: {failure}\n");
                failures += 1;
                if failures >= MAX_FAILURES {
                    break 'hunt;
                }
            }
            programs += CODE_SLOTS;
        }
        seed += CODE_SLOTS;
    }
    for (index, coverage) in coverage.iter().enumerate() {
        if coverage.rounds != 0 {
            println!("config {index}: {coverage:?}");
        }
    }
    println!("{programs} programs up to seed {seed}, {failures} failures");
    assert_eq!(failures, 0);
}

/// Prints the instruction forms the hardware corpus has and this backend lowers that no
/// configuration ever generates: where the generators above are thin.
#[test]
#[ignore = "prints; for whoever extends the generators"]
fn forms_never_generated() {
    use crate::cpu::hwcorpus::{CORPORA, Census};
    const PROGRAMS: u64 = 2_000;
    let _guard = super::serialize_jit_tests();
    let mut generated = std::collections::BTreeSet::new();
    for config in CONFIGS {
        let mut probe = Probe::new(config);
        let mode = if config.legacy {
            CodeMode::Bits32
        } else {
            CodeMode::Long64
        };
        for seed in 0..PROGRAMS {
            let case = Case::new(config, seed, 0, &mut probe);
            let (code, starts) = case.program.assemble(case.slot_address() + case.offset);
            for item in starts.windows(2) {
                let mut at = item[0];
                while at < item[1] {
                    let Ok(insn) = decode::decode_in_mode(&code[at..], mode) else {
                        break;
                    };
                    generated.insert(insn.histogram_key());
                    at += insn.len as usize;
                }
            }
        }
    }
    let mut census = Census::default();
    for corpus in CORPORA {
        corpus.take_census(&mut census);
    }
    let mut missing = 0;
    for (key, executed) in &census.executed {
        let interpreted = census.interpreted.get(key).copied().unwrap_or(0);
        if interpreted < *executed && !generated.contains(key) {
            missing += 1;
            println!("{}\t{}", decode::histogram_label(*key), census.example[key]);
        }
    }
    println!("{missing} of {} forms", census.executed.len());
}
