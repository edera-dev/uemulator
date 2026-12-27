//! The security test of the direct tier (`emit/direct.rs`): `check` proves, from the words of a
//! compiled block and nothing the generator says of them, that whatever the guest's registers and
//! memory hold, a load or store reaches either the library's own memory at an address the guest
//! has no say in, or an address below the upper half by at most `BIAS_GUARD`, and the latter only
//! where a fault has somewhere to go. It is an abstract interpretation: every register has a
//! `Value` that holds on every path to a word. What it does not know is an error, not a pass.
//!
//! Every direct block compiled in the test build goes through it, and every soft one that could
//! run directly is compiled a second time for it (`arch_a64::check_direct_form`), so the
//! differential corpus and the fuzzer's programs are its input, on hosts without KVM too.

use super::{
    Addrs, CALL_TARGET, CPU, CompiledBlock, FLUSH_SCRATCH as LINK, LinkEntry, PINNED_HOSTS,
    RETURN_RING_OFFSET, SP, TLB_ACTIVE_BASE_OFFSET, TLB_BASE,
};
use crate::cpu::{Cpu, TLB_DISPLACED_OFFSET, TLB_EXEC_OFFSET};
use crate::jit::a64::Asm;
use crate::jit::arch::FRAME_SIZE;
use crate::jit::host_mmu::BIAS_GUARD;
use crate::jit::native::{RETURN_RING_ENTRIES, ReturnEntry};
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock, PoisonError};

/// What is known of a register.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Value {
    /// Nothing: the guest may have chosen it.
    Any,
    /// The address of one of the library's own things, plus something in this range.
    Host(Thing, i64, i64),
    /// A number between 0 and 2^63 - 1, plus something in this range.
    Below(i64, i64),
}

/// What of the library's the code of a block has an address of.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Thing {
    Cpu,
    Frame,
    Tlb,
    ReturnRing,
    /// The block, from the instruction at this offset.
    Code(i64),
}

impl Thing {
    /// Where an access may be, from the address of the thing.
    fn extent(self, code_bytes: usize) -> core::ops::RangeInclusive<i64> {
        match self {
            Thing::Cpu => 0..=size_of::<Cpu>() as i64,
            Thing::Frame => 0..=FRAME_SIZE as i64,
            // The exec entries, where an exit to another page finds out whether its link holds.
            // Guest accesses have no use for the data entries around them.
            Thing::Tlb => TLB_EXEC_OFFSET as i64..=TLB_DISPLACED_OFFSET as i64,
            Thing::ReturnRing => 0..=size_of::<[ReturnEntry; RETURN_RING_ENTRIES]>() as i64,
            Thing::Code(at) => -at..=code_bytes as i64 - at,
        }
    }
}

/// Offsets past this are of no use: the sums stay far from overflowing.
const LARGEST_OFFSET: i64 = 1 << 32;
const GUARD: i64 = BIAS_GUARD as i64;
const UPPER_HALF_BIT: u32 = 63;
const ZERO_REGISTER: usize = 31;
/// `State` has sp here; register number 31 is it or zero depending on the instruction.
const STACK_POINTER: usize = 31;
/// Times a jump back may change what is known where it goes before what still changes is `Any`,
/// which only makes loops end. The slow paths of a run of pushes jump back too, and each has rsp
/// a slot further down.
const PATIENCE: u32 = 64;

impl Value {
    fn below(low: i64, high: i64) -> Value {
        if low < -LARGEST_OFFSET || high > LARGEST_OFFSET {
            Value::Any
        } else {
            Value::Below(low, high)
        }
    }

    fn host(thing: Thing, low: i64, high: i64) -> Value {
        if low < -LARGEST_OFFSET || high > LARGEST_OFFSET {
            Value::Any
        } else {
            Value::Host(thing, low, high)
        }
    }

    fn join(self, other: Value) -> Value {
        match (self, other) {
            (Value::Host(one, a, b), Value::Host(other, c, d)) if one == other => {
                Value::Host(one, a.min(c), b.max(d))
            }
            (Value::Below(a, b), Value::Below(c, d)) => Value::Below(a.min(c), b.max(d)),
            _ => Value::Any,
        }
    }
}

/// `Value`s and, for the numbers that are used as offsets, the range they are in.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Register {
    value: Value,
    /// The register is a number in this range, whatever else it is.
    number: Option<(i64, i64)>,
}

const ANY: Register = Register {
    value: Value::Any,
    number: None,
};

impl Register {
    const fn host(thing: Thing) -> Register {
        Register {
            value: Value::Host(thing, 0, 0),
            number: None,
        }
    }

    /// A number in `low..=high`.
    fn number(low: i64, high: i64) -> Register {
        let value = if low >= 0 {
            Value::Below(0, 0)
        } else {
            Value::below(low, 0)
        };
        Register {
            value,
            number: (low >= -LARGEST_OFFSET && high <= LARGEST_OFFSET).then_some((low, high)),
        }
    }

    /// Any number with bit 63 clear.
    fn clear() -> Register {
        Register {
            value: Value::Below(0, 0),
            number: None,
        }
    }

    fn join(self, other: Register) -> Register {
        let number = match (self.number, other.number) {
            (Some((a, b)), Some((c, d))) => Some((a.min(c), b.max(d))),
            _ => None,
        };
        Register {
            value: self.value.join(other.value),
            number,
        }
    }

    fn plus(self, other: Register) -> Register {
        if let (Some((a, b)), Some((c, d))) = (self.number, other.number) {
            return Register::number(a + c, b + d);
        }
        let add = |base: Register, (low, high): (i64, i64)| match base.value {
            Value::Any => ANY,
            Value::Host(thing, a, b) => Register {
                value: Value::host(thing, a + low, b + high),
                number: None,
            },
            Value::Below(a, b) => Register {
                value: Value::below(a + low, b + high),
                number: None,
            },
        };
        match (self.number, other.number) {
            (_, Some(number)) => add(self, number),
            (Some(number), _) => add(other, number),
            _ => ANY,
        }
    }

    fn negated(self) -> Register {
        match self.number {
            Some((low, high)) => Register::number(-high, -low),
            None => ANY,
        }
    }

    fn shifted_left(self, shift: u32) -> Register {
        match self.number {
            Some((low, high)) if low >= 0 && shift < 31 => {
                Register::number(low << shift, high << shift)
            }
            _ if shift == 0 => self,
            _ => ANY,
        }
    }

    /// As an instruction that writes a 32-bit register leaves it.
    fn truncated(self) -> Register {
        match self.number {
            Some((low, high)) if low >= 0 && high <= u32::MAX as i64 => self,
            _ => Register::number(0, u32::MAX as i64),
        }
    }
}

type State = [Register; 32];

fn join(ours: &State, others: &State) -> State {
    core::array::from_fn(|index| ours[index].join(others[index]))
}

fn bits(word: u32, low: u32, count: u32) -> u32 {
    word >> low & ((1 << count) - 1)
}

fn signed(field: u32, width: u32) -> i64 {
    ((field << (32 - width)) as i32 >> (32 - width)) as i64
}

fn low_ones(count: u32) -> u64 {
    if count >= 64 {
        u64::MAX
    } else {
        (1 << count) - 1
    }
}

/// A load or store: `base + offset`, or `base + index`.
struct Access {
    base: usize,
    offset: i64,
    index: Option<usize>,
    bytes: i64,
    /// General registers the instruction writes, with what they hold.
    writes: [Option<(usize, Register)>; 3],
    /// What it adds to its base register.
    writeback: Option<i64>,
    prefetch: bool,
    stores: bool,
}

/// The loads and stores the encoders in `a64.rs` make; `None` for a literal load, which reads
/// the block itself. Panics on any other.
fn decode_access(word: u32) -> Option<Access> {
    let rt = bits(word, 0, 5) as usize;
    let rn = bits(word, 5, 5) as usize;
    let rt2 = bits(word, 10, 5) as usize;
    let rm = bits(word, 16, 5) as usize;
    let size = bits(word, 30, 2);
    let vector = bits(word, 26, 1) == 1;
    let loaded = |bytes: u32, sign_extended: bool| match bytes {
        1 | 2 | 4 if !sign_extended => Register::number(0, low_ones(8 * bytes) as i64),
        _ => ANY,
    };
    let mut access = Access {
        base: rn,
        offset: 0,
        index: None,
        bytes: 1 << size,
        writes: [None; 3],
        writeback: None,
        prefetch: false,
        // Unless told otherwise below.
        stores: true,
    };
    let general = |register: usize, value: Register| {
        (!vector && register != ZERO_REGISTER).then_some((register, value))
    };
    match bits(word, 24, 6) {
        0b001000 => {
            let (o2, load, o1) = (bits(word, 23, 1), bits(word, 22, 1), bits(word, 21, 1));
            match (o2, o1) {
                // Exclusives: ldaxr, stlxr and (o1) their pairs.
                (0, _) if o1 == 0 || size >= 2 => {
                    access.bytes <<= o1;
                    if load == 1 {
                        access.writes[0] = general(rt, loaded(1 << size, false));
                        access.writes[1] = general(rt2, ANY).filter(|_| o1 == 1);
                    } else {
                        access.writes[0] = general(rm, Register::number(0, 1));
                    }
                }
                // casp: size is one bit.
                (0, _) => {
                    access.bytes = 8 << size;
                    access.writes[0] = general(rm, ANY);
                    access.writes[1] = general(rm + 1, ANY);
                }
                // ldar, stlr
                (_, 0) => {
                    if load == 1 {
                        access.writes[0] = general(rt, loaded(1 << size, false));
                    }
                }
                // cas
                _ => access.writes[0] = general(rm, loaded(1 << size, false)),
            }
        }
        // ld1r
        0b001101 if word & 0xbfff_f000 == 0x0d40_c000 => access.bytes = 1 << bits(word, 10, 2),
        // Literals.
        0b011000 | 0b011100 => return None,
        // Pairs.
        0b101000 | 0b101001 | 0b101100 | 0b101101 => {
            let load = bits(word, 22, 1) == 1;
            let one = match vector {
                true => 4 << size,
                false => match size {
                    0 => 4,
                    2 => 8,
                    _ => panic!("pair {word:#010x}"),
                },
            };
            access.bytes = 2 * one;
            let offset = signed(bits(word, 15, 7), 7) * one;
            match bits(word, 23, 2) {
                0b01 => access.writeback = Some(offset),
                0b10 => access.offset = offset,
                0b11 => {
                    access.offset = offset;
                    access.writeback = Some(offset);
                }
                _ => panic!("pair {word:#010x}"),
            }
            access.stores = !load;
            if load {
                access.writes[0] = general(rt, loaded(one as u32, false));
                access.writes[1] = general(rt2, loaded(one as u32, false));
            }
        }
        // ldapur and stlur
        0b011001 => {
            access.offset = signed(bits(word, 12, 9), 9);
            let operation = bits(word, 22, 2);
            if operation != 0 {
                access.writes[0] = general(rt, loaded(1 << size, operation != 1));
            }
        }
        class @ (0b111000 | 0b111001 | 0b111100 | 0b111101) => {
            let operation = bits(word, 22, 2);
            if vector && operation >= 2 {
                access.bytes = 16;
            }
            access.stores = operation == 0 || vector && operation == 2;
            access.prefetch = !vector && size == 3 && operation == 2;
            let mut load = operation != 0;
            let mut sign_extended = operation >= 2;
            if class & 1 == 1 {
                access.offset = bits(word, 10, 12) as i64 * access.bytes;
            } else if bits(word, 21, 1) == 0 {
                assert_eq!(bits(word, 10, 2), 0, "indexed access {word:#010x}");
                access.offset = signed(bits(word, 12, 9), 9);
            } else if bits(word, 10, 2) == 0b10 {
                assert_eq!(bits(word, 12, 4), 0b0110, "scaled index {word:#010x}");
                access.index = Some(rm);
            } else {
                // Atomics and ldapr.
                assert!(!vector && bits(word, 10, 2) == 0, "access {word:#010x}");
                (load, sign_extended) = (true, false);
                access.stores = true;
            }
            if load && !access.prefetch {
                access.writes[0] = general(rt, loaded(1 << size, sign_extended));
            }
        }
        _ => panic!("unknown load or store {word:#010x}"),
    }
    Some(access)
}

/// Whether `word`, from between a check and the slow path it goes with, accesses guest memory.
pub(super) fn is_guest_access(word: u32) -> bool {
    bits(word, 27, 1) == 1
        && bits(word, 25, 1) == 0
        && decode_access(word).is_some_and(|access| {
            !access.prefetch && ![CPU, SP, TLB_BASE].contains(&(access.base as u32))
        })
}

/// Whether `word` could write a vector register.
pub(super) fn may_write_vector(word: u32) -> bool {
    const LOADS: u32 = 1 << 22;
    let is_vector_access =
        bits(word, 27, 1) == 1 && bits(word, 25, 1) == 0 && bits(word, 26, 1) == 1;
    bits(word, 25, 3) == 0b111 || is_vector_access && word & LOADS != 0
}

/// The value a logical immediate stands for (the inverse of `encode_bitmask`).
fn logical_immediate(word: u32, is64: bool) -> u64 {
    let (n, rotate, ones) = (bits(word, 22, 1), bits(word, 16, 6), bits(word, 10, 6));
    let length = 31 - (n << 6 | (!ones & 0x3f)).leading_zeros();
    let size = 1 << length;
    let (rotate, ones) = (rotate & (size - 1), (ones & (size - 1)) + 1);
    let element = low_ones(ones);
    let element = match rotate {
        0 => element,
        _ => (element >> rotate | element << (size - rotate)) & low_ones(size),
    };
    let mut value = 0;
    for at in (0..64).step_by(size as usize) {
        value |= element << at;
    }
    if is64 { value } else { value & u32::MAX as u64 }
}

/// Runs a data-processing instruction on `state`.
fn compute(word: u32, state: &mut State) {
    let is64 = bits(word, 31, 1) == 1;
    let rd = bits(word, 0, 5) as usize;
    let rn = bits(word, 5, 5) as usize;
    let rm = bits(word, 16, 5) as usize;
    let read = |register: usize| match register {
        ZERO_REGISTER => Register::number(0, 0),
        _ => state[register],
    };
    let (mut result, mut to_stack_pointer) = (ANY, false);
    match bits(word, 23, 6) {
        // add and sub, immediate
        0b100010 => {
            let sets_flags = bits(word, 29, 1) == 1;
            to_stack_pointer = !sets_flags;
            let immediate = (bits(word, 10, 12) as i64) << (12 * bits(word, 22, 1));
            let immediate = if bits(word, 30, 1) == 1 {
                -immediate
            } else {
                immediate
            };
            result = state[rn].plus(Register::number(immediate, immediate));
        }
        // Logical, immediate
        0b100100 => {
            let operation = bits(word, 29, 2);
            to_stack_pointer = operation != 3;
            let mask = logical_immediate(word, is64);
            match operation {
                0 | 3 if mask <= LARGEST_OFFSET as u64 => {
                    let high = match read(rn).number {
                        Some((low, high)) if low >= 0 => high.min(mask as i64),
                        _ => mask as i64,
                    };
                    result = Register::number(0, high);
                }
                0 | 3 if mask >> UPPER_HALF_BIT == 0 => result = Register::clear(),
                1 if rn == ZERO_REGISTER => result = Register::number(mask as i64, mask as i64),
                _ => {}
            }
        }
        // movn, movz, movk
        0b100101 => {
            let shift = 16 * bits(word, 21, 2);
            let part = (bits(word, 5, 16) as u64) << shift;
            let value = match bits(word, 29, 2) {
                0 => Some(!part),
                2 => Some(part),
                _ => match read(rd).number {
                    Some((low, high)) if low == high => {
                        Some(low as u64 & !(0xffff << shift) | part)
                    }
                    _ => None,
                },
            };
            if let Some(value) = value {
                let value = if is64 { value } else { value & low_ones(32) } as i64;
                result = Register::number(value, value);
            }
        }
        // sbfm, bfm, ubfm
        0b100110 if bits(word, 29, 2) == 2 => {
            let (rotate, last) = (bits(word, 16, 6), bits(word, 10, 6));
            let width = if is64 { 64 } else { 32 };
            if last >= rotate {
                // ubfx and lsr
                let field = last - rotate + 1;
                let high = match read(rn).number {
                    Some((low, high)) if low >= 0 => high >> rotate,
                    _ => i64::MAX,
                };
                result = if field >= u64::BITS {
                    read(rn)
                } else {
                    Register::number(0, high.min(low_ones(field) as i64))
                };
            } else {
                result = read(rn).shifted_left(width - rotate);
            }
        }
        0b100110 | 0b100111 => {}
        // adr
        0b100000..=0b100001 => {
            assert_eq!(bits(word, 31, 1), 0, "adrp");
            // `verdict` knows of what.
            result = ANY;
        }
        _ => {
            if word & 0x1f20_0000 == 0x0b00_0000 {
                // add and sub, shifted register
                if bits(word, 22, 2) == 0 {
                    let mut operand = read(rm).shifted_left(bits(word, 10, 6));
                    if bits(word, 30, 1) == 1 {
                        operand = operand.negated();
                    }
                    result = read(rn).plus(operand);
                }
            } else if word & 0x1f20_0000 == 0x0b20_0000 {
                // add and sub, extended register: 31 is the stack pointer to those that set no
                // flags. The generator has only compares of this form, so nothing is said of the
                // result, and one into the stack pointer loses it.
                to_stack_pointer = bits(word, 29, 1) == 0;
            } else if word & 0x7fe0_ffe0 == 0x2a00_03e0 {
                result = read(rm);
            } else if word & 0x7fe0_0c00 == 0x1a80_0000 {
                // csel
                result = read(rn).join(read(rm));
            } else if word & 0x7fe0_0c00 == 0x1a80_0400 {
                // cset and cinc
                result = read(rn).join(read(rm)).plus(Register::number(0, 1));
            } else {
                // Any other instruction on registers says nothing of its result.
                assert_eq!(bits(word, 25, 3), 0b101, "unknown instruction {word:#010x}");
            }
        }
    }
    if !is64 {
        result = result.truncated();
    }
    if rd != ZERO_REGISTER || to_stack_pointer {
        state[rd] = result;
    }
}

/// The general register a floating-point or vector instruction writes.
fn written_by_vector(word: u32) -> Option<usize> {
    let rd = bits(word, 0, 5) as usize;
    // umov and smov
    let element = word & 0xbfe0_fc00 == 0x0e00_3c00 || word & 0xbfe0_fc00 == 0x0e00_2c00;
    // The conversions between the two files, but for scvtf, ucvtf and fmov to a vector register.
    let converts = word & 0x7f20_fc00 == 0x1e20_0000 && !matches!(bits(word, 16, 3), 2 | 3 | 7);
    ((element || converts) && rd != ZERO_REGISTER).then_some(rd)
}

/// What a `bl` to `target` leaves of `state`.
fn call(target: u64, addrs: &Addrs, state: &mut State) {
    let load = addrs.load.iter().chain(&addrs.load_signed);
    let load = load.chain(&addrs.load_stack);
    let mut thunks = load.chain(&addrs.store).chain(&addrs.store_stack);
    let leaves = [addrs.record_carry, addrs.record_eflags];
    let is_thunk = thunks.any(|thunk| thunk.address() == target);
    if !leaves.iter().any(|leaf| leaf.address() == target) {
        // The argument and scratch registers, but for those `arch_a64::thunk` keeps.
        const KEPT_BY_THUNKS: [usize; 5] = [0, 1, 2, 6, 7];
        for (register, value) in state[..8].iter_mut().enumerate() {
            if !(is_thunk && KEPT_BY_THUNKS.contains(&register)) {
                *value = ANY;
            }
        }
        if !is_thunk && target != addrs.arm_float.address() {
            // The interpreter may have changed any guest register.
            for host in PINNED_HOSTS {
                state[host as usize] = ANY;
            }
        }
    }
    for register in [CALL_TARGET, LINK] {
        state[register as usize] = ANY;
    }
}

/// Panics, saying why, unless the direct block `block`, compiled for `address`, keeps the rule.
pub(in crate::jit) fn check(block: &CompiledBlock, address: u64, addrs: &Addrs) {
    // Many tests compile the same code for each of thousands of operands.
    static SEEN: OnceLock<Mutex<HashSet<Vec<u8>>>> = OnceLock::new();
    const ENOUGH: usize = 4096;
    let mut key = block.code[..4 * block.instruction_words].to_vec();
    for site in &block.fault_sites {
        for field in [site.start, site.end, site.recovery] {
            key.extend(field.to_le_bytes());
        }
    }
    // Which stub a `bl` goes to depends on how far the prologue is.
    key.extend(addrs.exit_ok.wrapping_sub(address).to_le_bytes());
    let seen = || {
        let seen = SEEN.get_or_init(Default::default).lock();
        seen.unwrap_or_else(PoisonError::into_inner)
    };
    // Where a link goes is not in the code.
    let has_loop = (block.links.iter()).any(|link| matches!(link.entry, LinkEntry::Loop(_)));
    if !has_loop && seen().contains(&key) {
        return;
    }
    if let Err(reason) = verdict(block, address, addrs) {
        let mut listing = String::new();
        for (at, word) in words(block).iter().enumerate() {
            listing.push_str(&format!("{:#06x} {word:08x}\n", 4 * at));
        }
        panic!("{reason}\nfault sites: {:x?}\n{listing}", block.fault_sites);
    }
    let mut seen = seen();
    if seen.len() < ENOUGH {
        seen.insert(key);
    }
}

fn words(block: &CompiledBlock) -> Vec<u32> {
    let (code, _) = block.code[..4 * block.instruction_words].as_chunks();
    code.iter().copied().map(u32::from_le_bytes).collect()
}

fn verdict(block: &CompiledBlock, address: u64, addrs: &Addrs) -> Result<(), String> {
    let words = words(block);
    let sites = &block.fault_sites;
    for site in sites {
        if site.start >= site.end || site.recovery as usize >= 4 * words.len() {
            return Err(format!("a bad fault site: {site:?}"));
        }
    }
    if !sites.is_sorted_by(|before, after| before.end <= after.start) {
        return Err("fault sites that are not in order".into());
    }
    // What a block does to `TLB_BASE` after a call that may have changed the mode.
    let [load_of_the_tlb, bias_of_the_tlb] = {
        let mut asm = Asm::new(0);
        asm.ldr(TLB_BASE, CPU, TLB_ACTIVE_BASE_OFFSET);
        crate::jit::arch::flip_bias(&mut asm, TLB_BASE);
        [asm.code[0], asm.code[1]]
    };
    let mut entry = [ANY; 32];
    entry[CPU as usize] = Register::host(Thing::Cpu);
    entry[TLB_BASE as usize] = Register::host(Thing::Tlb);
    entry[SP as usize] = Register::host(Thing::Frame);
    let mut states: Vec<Option<(State, u32)>> = vec![None; words.len()];
    let mut work = Vec::new();
    let reach = |from: usize,
                 at: usize,
                 state: &State,
                 states: &mut Vec<Option<(State, u32)>>,
                 work: &mut Vec<usize>|
     -> Result<(), String> {
        let slot = (states.get_mut(at)).ok_or("the code runs off its end")?;
        match slot {
            None => *slot = Some((*state, 0)),
            Some((known, rounds)) => {
                let mut joined = join(known, state);
                if joined == *known {
                    return Ok(());
                }
                // Every loop has a jump back.
                *rounds += (at <= from) as u32;
                if at <= from && *rounds > PATIENCE {
                    for (new, old) in joined.iter_mut().zip(known.iter()) {
                        if new != old {
                            *new = ANY;
                        }
                    }
                }
                *known = joined;
            }
        }
        work.push(at);
        Ok(())
    };
    reach(0, 0, &entry, &mut states, &mut work)?;
    reach(
        0,
        block.body_offset as usize / 4,
        &entry,
        &mut states,
        &mut work,
    )?;
    while let Some(at) = work.pop() {
        let word = words[at];
        let mut state = states[at].expect("reached").0;
        let relative = |field: i64| (at as i64 + field) as usize;
        let mut falls_through = true;
        // A loop's link slot is a jump into the block once `Jit::install` has filled it in.
        for link in &block.links {
            if link.code_offset as usize == 4 * at
                && let LinkEntry::Loop(target) = link.entry
            {
                reach(at, target as usize / 4, &state, &mut states, &mut work)?;
            }
        }
        if word & 0x7c00_0000 == 0x1400_0000 {
            let target = relative(signed(bits(word, 0, 26), 26));
            let inside = (0..words.len()).contains(&target);
            if bits(word, 31, 1) == 1 {
                if inside {
                    return Err(format!("a call into the block at {:#x}", 4 * at));
                }
                let distance = 4 * signed(bits(word, 0, 26), 26);
                let from = address + 4 * at as u64;
                call(from.wrapping_add_signed(distance), addrs, &mut state);
            } else {
                falls_through = false;
                if inside {
                    reach(at, target, &state, &mut states, &mut work)?;
                }
            }
        } else if word & 0xff00_0010 == 0x5400_0000 || word & 0x7e00_0000 == 0x3400_0000 {
            let target = relative(signed(bits(word, 5, 19), 19));
            reach(at, target, &state, &mut states, &mut work)?;
        } else if word & 0x7e00_0000 == 0x3600_0000 {
            let target = relative(signed(bits(word, 5, 14), 14));
            let register = bits(word, 0, 5) as usize;
            let bit = bits(word, 31, 1) << 5 | bits(word, 19, 5);
            let mut clear = state;
            if bit == UPPER_HALF_BIT && register != ZERO_REGISTER {
                let number = state[register].number.filter(|&(low, _)| low >= 0);
                clear[register] = Register {
                    number,
                    ..Register::clear()
                };
            }
            let branches_if_set = bits(word, 24, 1) == 1;
            let (taken, next) = match branches_if_set {
                true => (state, clear),
                false => (clear, state),
            };
            reach(at, target, &taken, &mut states, &mut work)?;
            state = next;
        } else if word & 0xff9f_fc1f == 0xd61f_0000 {
            // br and ret; a blr would leave through no stub.
            if bits(word, 21, 2) == 1 {
                return Err(format!("a blr at {:#x}", 4 * at));
            }
            falls_through = false;
        } else if bits(word, 22, 10) == 0b11_0101_0100 {
            // mrs writes its register; barriers, hints and msr none.
            let register = bits(word, 0, 5) as usize;
            if bits(word, 20, 2) == 3 && register != ZERO_REGISTER {
                state[register] = ANY;
            }
        } else if bits(word, 27, 1) == 1 && bits(word, 25, 1) == 0 {
            if let Some(access) = decode_access(word) {
                let base = state[access.base];
                let index = access.index.map(|index| match index {
                    ZERO_REGISTER => Register::number(0, 0),
                    _ => state[index],
                });
                let place = match index {
                    Some(index) => base.plus(index),
                    None => base,
                };
                let offset = 4 * at as u32;
                let site = sites
                    .iter()
                    .find(|site| (site.start..site.end).contains(&offset));
                match place.value {
                    Value::Host(thing, low, high) => {
                        let extent = thing.extent(block.code.len());
                        let (first, last) =
                            (low + access.offset, high + access.offset + access.bytes);
                        let pointers = [RETURN_RING_OFFSET, TLB_ACTIVE_BASE_OFFSET]
                            .map(|offset| offset as i64)
                            .into_iter()
                            .any(|pointer| first < pointer + 8 && last > pointer);
                        let forbidden = match thing {
                            // The pointers the code goes by, which it only loads.
                            Thing::Cpu => pointers && access.stores,
                            Thing::Tlb | Thing::Code(_) => access.stores,
                            _ => false,
                        };
                        if forbidden || !extent.contains(&first) || !extent.contains(&last) {
                            return Err(format!(
                                "an access outside {thing:?} or to what is only read at \
                                 {offset:#x}, {word:#010x}: {place:?}"
                            ));
                        }
                    }
                    Value::Below(low, high)
                        if low + access.offset >= -GUARD
                            && high + access.offset + access.bytes <= GUARD =>
                    {
                        match site {
                            Some(site) => {
                                let recovery = site.recovery as usize / 4;
                                reach(at, recovery, &state, &mut states, &mut work)?;
                            }
                            None if access.prefetch => {}
                            None => {
                                return Err(format!(
                                    "a guest access outside the fault sites at {offset:#x}"
                                ));
                            }
                        }
                    }
                    _ => {
                        return Err(format!(
                            "an unchecked access at {offset:#x}, {word:#010x}: {place:?}"
                        ));
                    }
                }
                if let Some(added) = access.writeback {
                    state[access.base] = base.plus(Register::number(added, added));
                }
                // A pointer the library keeps there for generated code (`native::ReturnRings`).
                let own = access.base == CPU as usize
                    && access.index.is_none()
                    && access.offset == RETURN_RING_OFFSET as i64
                    && access.bytes == 8;
                for (register, value) in access.writes.into_iter().flatten() {
                    state[register] = match own {
                        true => Register::host(Thing::ReturnRing),
                        false => value,
                    };
                }
            } else if bits(word, 26, 1) == 0 && bits(word, 0, 5) as usize != ZERO_REGISTER {
                state[bits(word, 0, 5) as usize] = ANY;
            }
        } else if bits(word, 25, 3) == 0b111 {
            if let Some(register) = written_by_vector(word) {
                state[register] = ANY;
            }
        } else {
            if word & 0x9f00_0000 == 0x1000_0000 {
                // An `adr` of code is where a return lands, from any block.
                let field = (bits(word, 5, 19) << 2 | bits(word, 29, 2)) as i64;
                let field = field << 43 >> 43;
                let target = relative(field >> 2);
                if target < words.len() {
                    reach(at, target, &entry, &mut states, &mut work)?;
                }
            }
            compute(word, &mut state);
            if word & 0x9f00_0000 == 0x1000_0000 {
                let field = (bits(word, 5, 19) << 2 | bits(word, 29, 2)) as i64;
                let field = field << 43 >> 43;
                state[bits(word, 0, 5) as usize] =
                    Register::host(Thing::Code(4 * at as i64 + field));
            }
            if at > 0 && word == bias_of_the_tlb && words[at - 1] == load_of_the_tlb {
                state[TLB_BASE as usize] = Register::host(Thing::Tlb);
            }
        }
        if [CPU, SP]
            .iter()
            .any(|&own| state[own as usize] != entry[own as usize])
        {
            return Err(format!("a register of the library lost at {:#x}", 4 * at));
        }
        if falls_through {
            reach(at, at + 1, &state, &mut states, &mut work)?;
        }
    }
    Ok(())
}

const _: () = assert!(STACK_POINTER == SP as usize);

mod tests {
    use super::*;
    use crate::jit::a64::XZR;
    use crate::jit::host_mmu::FaultSite;

    const ADDRESS: u64 = 0x1_0010_0000;

    /// The verdict on a block whose words `build` emits; it returns the words that may fault.
    fn judge(build: impl FnOnce(&mut Asm) -> core::ops::Range<usize>) -> Result<(), String> {
        let mut asm = Asm::new(ADDRESS);
        let range = build(&mut asm);
        let recovery = asm.code.len() as u32 * 4;
        asm.ret();
        asm.finish();
        let sites = (!range.is_empty()).then(|| FaultSite {
            start: 4 * range.start as u32,
            end: 4 * range.end as u32,
            recovery,
        });
        let block = CompiledBlock {
            code: asm
                .code
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect(),
            inlined: 0,
            body_offset: 0,
            links: Vec::new(),
            flag_records_skipped: 0,
            relocs: Vec::new(),
            fault_sites: sites.into_iter().collect(),
            instruction_words: asm.code.len(),
            #[cfg(jit_profile)]
            profile: None,
        };
        verdict(&block, ADDRESS, &crate::jit::arch::direct_test_addrs())
    }

    /// tbnz x8, #63 around an access `access` emits.
    fn checked(access: impl FnOnce(&mut Asm)) -> Result<(), String> {
        judge(|asm| {
            let slow = asm.label();
            asm.tbnz(8, 63, slow);
            let start = asm.code.len();
            access(asm);
            let end = asm.code.len();
            asm.bind(slow);
            start..end
        })
    }

    #[test]
    fn a_checked_access_passes_and_what_is_not_does_not() {
        assert_eq!(checked(|asm| asm.ldr(0, 8, 16)), Ok(()));
        assert_eq!(checked(|asm| asm.str(8, 8, 16)), Ok(()));
        assert_eq!(checked(|asm| asm.ldr(0, CPU, 16)), Ok(()));
        assert!(checked(|asm| asm.ldr(0, 9, 0)).is_err(), "another register");
        assert!(
            judge(|asm| {
                asm.ldr(0, 8, 0);
                0..1
            })
            .is_err()
        );
        assert!(
            judge(|asm| {
                let slow = asm.label();
                asm.tbnz(8, 63, slow);
                asm.ldr(0, 8, 0);
                asm.bind(slow);
                0..0
            })
            .is_err(),
            "no fault site"
        );
        assert!(
            judge(|asm| {
                let slow = asm.label();
                asm.tbnz(8, 62, slow);
                asm.ldr(0, 8, 0);
                asm.bind(slow);
                1..2
            })
            .is_err(),
            "another bit"
        );
    }

    #[test]
    fn displacements_count_against_the_guard() {
        let moved = |by: i64| {
            checked(|asm| {
                asm.add_constant(2, 8, by, 2, true);
                asm.ldr(0, 2, 0);
            })
        };
        assert_eq!(moved(i32::MAX as i64 - 8), Ok(()));
        assert_eq!(moved(i32::MIN as i64), Ok(()));
        assert!(moved(1 << 31).is_err());
        assert!(moved(-(1 << 31) - 8).is_err());
    }

    #[test]
    fn a_check_ends_with_the_value_it_was_of() {
        assert!(
            checked(|asm| {
                asm.mov(8, 9);
                asm.ldr(0, 8, 0);
            })
            .is_err()
        );
        assert!(
            checked(|asm| {
                asm.add(2, 8, 9, true);
                asm.ldr(0, 2, 0);
            })
            .is_err(),
            "an index of any size"
        );
        assert_eq!(
            checked(|asm| {
                asm.ubfx(2, 9, 0, 12, true);
                asm.ldr_r(0, 8, 2, 8, false);
                asm.ldr_r(0, 8, XZR, 8, false);
            }),
            Ok(())
        );
        assert!(checked(|asm| asm.ldr_r(0, 8, 9, 8, false)).is_err());
        assert!(
            checked(|asm| {
                asm.ldr_r(0, CPU, 9, 8, false);
            })
            .is_err(),
            "the library's memory at the guest's index"
        );
    }

    #[test]
    fn the_librarys_memory_is_only_what_the_code_was_given() {
        const CPU_BYTES: i64 = size_of::<Cpu>() as i64;
        assert!(checked(|asm| asm.ldr(0, SP, FRAME_SIZE as u32 - 8)).is_ok());
        assert!(checked(|asm| asm.ldr(0, SP, FRAME_SIZE as u32)).is_err());
        assert!(checked(|asm| asm.ldr(0, TLB_BASE, 0)).is_err());
        let exec_entry = |stores: bool| {
            checked(|asm| {
                asm.add_constant(2, TLB_BASE, TLB_EXEC_OFFSET as i64, 3, true);
                match stores {
                    true => asm.str(9, 2, 0),
                    false => asm.ldr(0, 2, 0),
                }
            })
        };
        assert_eq!(exec_entry(false), Ok(()));
        assert!(exec_entry(true).is_err());
        assert!(checked(|asm| asm.str(9, CPU, RETURN_RING_OFFSET)).is_err());
        assert!(checked(|asm| asm.str(9, CPU, TLB_ACTIVE_BASE_OFFSET)).is_err());
        assert!(
            checked(|asm| {
                asm.add_constant(2, CPU, CPU_BYTES, 3, true);
                asm.ldr(0, 2, 0);
            })
            .is_err()
        );
        let indexed = |bits: u32| {
            checked(|asm| {
                asm.ubfx(2, 9, 0, bits, true);
                asm.ldr_r(0, CPU, 2, 8, false);
            })
        };
        assert_eq!(indexed(8), Ok(()));
        assert!(indexed(32).is_err(), "a guest's 32-bit register");
        let code = |stores: bool| {
            judge(|asm| {
                let own = asm.label();
                asm.adr(2, own);
                match stores {
                    true => asm.str(9, 2, 0),
                    false => asm.ldr(0, 2, 0),
                }
                asm.bind(own);
                asm.nop();
                0..0
            })
        };
        assert_eq!(code(false), Ok(()));
        assert!(code(true).is_err());
    }

    #[test]
    fn the_stack_pointer_plus_an_extended_register_is_not_the_frame() {
        const ADD_SP_SP_X9: u32 = 0x8b29_63ff;
        const ADD_X2_SP_X9: u32 = 0x8b29_63e2;
        assert!(checked(|asm| asm.code.push(ADD_SP_SP_X9)).is_err());
        assert!(
            checked(|asm| {
                asm.code.push(ADD_X2_SP_X9);
                asm.ldr(0, 2, 0);
            })
            .is_err()
        );
        let compared = checked(|asm| {
            asm.cmp_sign_extended_word(8, 9);
            asm.ldr(0, SP, 0);
        });
        assert_eq!(compared, Ok(()));
    }

    #[test]
    fn a_loop_that_walks_away_is_noticed() {
        let walk = |bounded: bool| {
            checked(|asm| {
                asm.mov_imm(2, 0);
                let top = asm.label();
                asm.bind(top);
                if bounded {
                    assert!(asm.and_imm(2, 2, 0x1fff, true));
                }
                asm.ldr_r(0, 8, 2, 8, false);
                asm.add_imm(2, 2, 8, true);
                asm.cbnz(0, top, true);
            })
        };
        assert_eq!(walk(true), Ok(()));
        assert!(walk(false).is_err());
    }
}
