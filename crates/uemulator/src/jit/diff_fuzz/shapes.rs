//! Runs of instructions shaped the way compilers and kernels write them, for `Config::shapes`.
//! The generators keep state from one instruction to the next where code has a certain shape
//! (`06-jit.md`, "State an aarch64 block keeps"): one probe for accesses through one base
//! register, one for a run of pushes, flags across instructions that leave them alone, vector
//! registers and translations around a loop. Independent random instructions seldom line up to
//! make such a shape, and here nearly all do, each with something in it now and then that ends
//! the state early.

use super::*;

const RBP_NUMBER: u8 = 5;
const RCX_NUMBER: u8 = 1;
const WORD: &[u8] = &[0x66];
const REP: &[u8] = &[0xf3];
const REPNE: &[u8] = &[0xf2];

/// `jnz`, `jb`, `jl` and `jg` as condition numbers.
const NOT_ZERO: u8 = 5;
const BELOW: u8 = 2;
const LESS: u8 = 0xc;
const GREATER: u8 = 0xf;

/// Opcodes a LOCK prefix may stand before, with their operation where that is in ModRM.
const LOCKABLE: [(&[u8], Option<u8>); 27] = [
    (&[0x00], None),
    (&[0x01], None),
    (&[0x09], None),
    (&[0x11], None),
    (&[0x19], None),
    (&[0x20], None),
    (&[0x21], None),
    (&[0x29], None),
    (&[0x31], None),
    (&[0x80], Some(0)),
    (&[0x81], Some(1)),
    (&[0x83], Some(4)),
    (&[0x83], Some(5)),
    (&[0xf6], Some(2)),
    (&[0xf7], Some(3)),
    (&[0xfe], Some(0)),
    (&[0xff], Some(1)),
    (&[0xff], Some(0)),
    (&[0x86], None),
    (&[0x87], None),
    (&[0x0f, 0xc0], None),
    (&[0x0f, 0xc1], None),
    (&[0x0f, 0xab], None),
    (&[0x0f, 0xb3], None),
    (&[0x0f, 0xba], Some(5)),
    (&[0x0f, 0xba], Some(7)),
    (&[0x0f, 0xc7], Some(1)),
];

/// A memory operand spelled out, where `Generator::modrm` picks one at random.
#[derive(Clone, Copy)]
pub(super) struct Address {
    pub(super) base: u8,
    /// The index register and the scale's exponent.
    pub(super) index: Option<(u8, u8)>,
    pub(super) displacement: i32,
}

impl Address {
    /// The REX bits and the ModRM, SIB and displacement bytes, with `reg` in the register field.
    pub(super) fn encode(self, reg: u8) -> (u8, Vec<u8>) {
        let base = self.base & 7;
        let short = i8::try_from(self.displacement).is_ok();
        let mode = match (self.displacement, short) {
            (0, _) if base != RBP_NUMBER => 0,
            (_, true) => 1,
            _ => 2,
        };
        let mut rex = (reg >> 3) << 2 | self.base >> 3;
        let mut bytes = vec![mode << 6 | (reg & 7) << 3 | base];
        if self.index.is_some() || base == RSP_NUMBER {
            let (index, scale) = self.index.unwrap_or((RSP_NUMBER, 0));
            rex |= (index >> 3) << 1;
            bytes[0] = mode << 6 | (reg & 7) << 3 | 4;
            bytes.push(scale << 6 | (index & 7) << 3 | base);
        }
        match mode {
            1 => bytes.push(self.displacement as u8),
            2 => bytes.extend(self.displacement.to_le_bytes()),
            _ => {}
        }
        (rex, bytes)
    }
}

/// `[prefixes] [REX] opcode modrm immediate` on a spelled-out memory operand.
pub(super) fn access(
    prefixes: &[u8],
    wide: bool,
    opcode: &[u8],
    reg: u8,
    address: Address,
    immediate: &[u8],
) -> Vec<u8> {
    let (rex, operand) = address.encode(reg);
    let rex = rex | (wide as u8) << 3;
    let rex: &[u8] = if rex == 0 { &[] } else { &[0x40 | rex] };
    [prefixes, rex, opcode, &operand, immediate].concat()
}

/// `opcode` with a register in the low bits of its ModRM byte (`modrm`), at 32 bits.
fn on_register(opcode: u8, modrm: u8, register: u8, immediate: &[u8]) -> Vec<u8> {
    let rex = (register >= 8).then_some(0x41);
    let operation = [opcode, modrm | register & 7];
    rex.into_iter()
        .chain(operation)
        .chain(immediate.iter().copied())
        .collect()
}

pub(super) fn load_immediate(register: u8, value: u32) -> Vec<u8> {
    let rex = (register >= 8).then_some(0x41);
    rex.into_iter()
        .chain([0xb8 | register & 7])
        .chain(value.to_le_bytes())
        .collect()
}

impl Generator<'_> {
    pub(super) fn shape(&mut self) -> VecDeque<Step> {
        match self.rng.below(20) {
            0..=3 => self.stack_run(),
            4..=8 => self.shared_base(true),
            9..=12 => self.counted_loop(true),
            13..=15 => self.flags_kept(),
            16 => self.x87(),
            17 => self.locked(),
            18 => self.saved_state(),
            _ => self.calls_and_pops(),
        }
        .into()
    }

    fn any_register(&mut self) -> u8 {
        self.rng.below(if self.config.legacy { 8 } else { 16 }) as u8
    }

    pub(super) fn filler(&mut self) -> Step {
        Step::Code(self.instruction())
    }

    /// Points `register` into the window, mostly just before the end of a page.
    fn aim(&mut self, register: u8, room: u64) -> Vec<u8> {
        let page = self.rng.below(WINDOW_PAGES);
        let offset = if self.chance(60) {
            PAGE - self.rng.below(room)
        } else {
            page_offset(&mut self.rng)
        };
        let mut address = (WINDOW + page * PAGE + offset) as u32;
        if self.chance(80) {
            address &= !7;
        }
        load_immediate(register, address)
    }

    /// Pushes, perhaps a frame, a few instructions, and the pops that undo them, or not quite.
    fn stack_run(&mut self) -> Vec<Step> {
        const MOST_SLOTS: u64 = 9;
        let long = !self.config.legacy;
        let mut steps = Vec::new();
        if self.chance(35) {
            steps.push(Step::Code(self.aim(RSP_NUMBER, 100)));
        }
        let saved: Vec<u8> = (0..1 + self.rng.below(MOST_SLOTS))
            .map(|_| self.any_register())
            .collect();
        let push = |register: u8, opcode: u8| -> Vec<u8> {
            let rex = (register >= 8).then_some(0x41);
            rex.into_iter().chain([opcode | register & 7]).collect()
        };
        let framed = self.chance(25);
        if framed {
            steps.push(Step::Code(push(RBP_NUMBER, 0x50)));
            // mov rbp, rsp
            let copy: &[u8] = if long {
                &[0x48, 0x89, 0xe5]
            } else {
                &[0x89, 0xe5]
            };
            steps.push(Step::Code(copy.to_vec()));
        }
        let odd = |generator: &mut Self| {
            let address = generator.stack_address();
            match generator.rng.below(6) {
                0 => access(&[], false, &[0xff], 6, address, &[]), // push [mem]
                1 => access(&[], false, &[0x8f], 0, address, &[]), // pop [mem]
                2 => vec![0x6a, generator.rng.next() as u8],
                3 => vec![0x66, 0x50 | generator.rng.below(16) as u8],
                4 => vec![0x9c],
                _ => access(&[], long, &[0x8b], generator.register(), address, &[]),
            }
        };
        for &register in &saved {
            steps.push(Step::Code(push(register, 0x50)));
            if self.chance(12) {
                steps.push(Step::Code(odd(self)));
            }
            if self.chance(12) {
                steps.push(Step::Code(self.neutral()));
            }
        }
        // sub rsp, n; the frame; add rsp, n or lea rsp, [rsp + n]
        let frame = self.chance(50).then(|| self.rng.below(16) as u8 * 8);
        let rex_w: &[u8] = if long { &[0x48] } else { &[] };
        if let Some(bytes) = frame {
            steps.push(Step::Code([rex_w, &[0x83, 0xec, bytes]].concat()));
        }
        for _ in 0..self.rng.below(5) {
            let step = match self.rng.below(4) {
                0 => self.filler(),
                1 => self.skip(3),
                _ => {
                    let (opcode, reg) = (0x89 | (self.rng.below(2) as u8 * 2), self.register());
                    let address = self.stack_address();
                    let wide = long && self.chance(70);
                    Step::Code(access(&[], wide, &[opcode], reg, address, &[]))
                }
            };
            steps.push(step);
        }
        if let Some(bytes) = frame {
            let release: &[u8] = if self.chance(50) {
                &[0x83, 0xc4, bytes]
            } else {
                &[0x8d, 0x64, 0x24, bytes]
            };
            steps.push(Step::Code([rex_w, release].concat()));
        }
        if framed && self.chance(40) {
            steps.push(Step::Code(vec![0xc9]));
            return steps;
        }
        for &register in saved.iter().rev() {
            let register = if self.chance(6) {
                self.any_register()
            } else {
                register
            };
            steps.push(Step::Code(push(register, 0x58)));
            if self.chance(8) {
                steps.push(Step::Code(odd(self)));
            }
            if self.chance(10) {
                steps.push(Step::Code(self.neutral()));
            }
        }
        if framed {
            steps.push(Step::Code(push(RBP_NUMBER, 0x58)));
        }
        steps
    }

    fn stack_address(&mut self) -> Address {
        Address {
            base: RSP_NUMBER,
            index: None,
            displacement: self.rng.below(24) as i32 * 8 - 16,
        }
    }

    /// Accesses of every kind and size through one base register, at displacements that share a
    /// range or do not, with the base stepping or changing between some of them.
    fn shared_base(&mut self, alone: bool) -> Vec<Step> {
        const SPANS: [u64; 6] = [24, 64, 128, 250, 300, 700];
        let base = *self.rng.pick(&self.roles.pointers);
        let index = self
            .chance(20)
            .then(|| (self.roles.index, self.rng.below(4) as u8));
        let span = *self.rng.pick(&SPANS);
        let start = self.rng.below(300) as i32 - 150;
        let mut steps = Vec::new();
        if alone && self.chance(45) {
            steps.push(Step::Code(self.aim(base, 330)));
        }
        let count = 2 + self.rng.below(if alone { 8 } else { 4 });
        for _ in 0..count {
            let mut displacement = start + self.rng.below(span) as i32;
            if self.chance(70) {
                displacement &= !7;
            }
            let address = Address {
                base,
                index,
                displacement,
            };
            let step = self.access_at(address);
            steps.push(Step::Code(step));
            match self.rng.below(20) {
                0..=3 => steps.push(Step::Code(self.pointer_step(base))),
                4 => steps.push(self.skip(4)),
                5 => steps.push(self.filler()),
                6 => steps.push(Step::Code(self.neutral())),
                7 => {
                    // mov base, another pointer
                    let other = *self.rng.pick(&self.roles.pointers);
                    let copy = [0x89, 0xc0 | (other & 7) << 3 | base & 7];
                    let rex = 0x48 | (other >> 3) << 2 | base >> 3;
                    let rex: &[u8] = if self.config.legacy { &[] } else { &[rex] };
                    steps.push(Step::Code([rex, &copy].concat()));
                }
                _ => {}
            }
        }
        steps
    }

    /// add, sub, lea, inc or dec of a pointer by a little.
    pub(super) fn pointer_step(&mut self, base: u8) -> Vec<u8> {
        let amount = match self.rng.below(4) {
            0 => self.rng.next() as i8,
            1 => -8 * (1 + self.rng.below(8) as i8),
            _ => 8 * (1 + self.rng.below(8) as i8),
        };
        let long = !self.config.legacy;
        // Now and then at 32 bits, which clears the upper half (already clear here).
        let wide = long && self.chance(90);
        let rex = 0x40 | (wide as u8) << 3 | base >> 3;
        let rex: &[u8] = if long { &[rex] } else { &[] };
        let low = base & 7;
        match self.rng.below(5) {
            0 | 1 => [rex, &[0x83, 0xc0 | low, amount as u8]].concat(),
            2 => [rex, &[0x83, 0xe8 | low, amount as u8]].concat(),
            3 => {
                let address = Address {
                    base,
                    index: None,
                    displacement: amount as i32,
                };
                access(&[], wide, &[0x8d], base, address, &[])
            }
            _ => [rex, &[0xff, 0xc0 | (self.rng.below(2) as u8) << 3 | low]].concat(),
        }
    }

    pub(super) fn access_at(&mut self, address: Address) -> Vec<u8> {
        let long = !self.config.legacy;
        if self.config.vectors && self.chance(35) {
            return self.vector_access_at(address);
        }
        let reg = if self.chance(3) {
            address.base
        } else {
            self.register()
        };
        let wide = long && self.chance(55);
        let word: &[u8] = if self.chance(8) { WORD } else { &[] };
        let (opcode, reg, immediate): (&[u8], u8, usize) = match self.rng.below(24) {
            0..=6 => (&[0x8b], reg, 0),
            7..=11 => (&[0x89], reg, 0),
            12 => (&[0x8a], reg, 0),
            13 => (&[0x88], reg, 0),
            14 => (
                *self
                    .rng
                    .pick(&[&[0x0fu8, 0xb6][..], &[0x0f, 0xb7], &[0x0f, 0xbe]]),
                reg,
                0,
            ),
            15 if long => (&[0x63], reg, 0),
            16 => (&[0xc6], 0, 1),
            17 => (&[0xc7], 0, if word.is_empty() { 4 } else { 2 }),
            18 | 19 => (
                *self.rng.pick(&[&[0x03u8][..], &[0x3b], &[0x33], &[0x13]]),
                reg,
                0,
            ),
            20 => (
                *self.rng.pick(&[&[0x01u8][..], &[0x29], &[0x09], &[0x11]]),
                reg,
                0,
            ),
            21 => (&[0x83], self.rng.below(8) as u8, 1),
            22 => (&[0x80], 7, 1),
            _ => (&[0xff], self.rng.below(2) as u8, 0),
        };
        // An operand-size prefix changes the immediate's length only without REX.W.
        let wide = wide && word.is_empty();
        let immediate = &self.rng.next().to_le_bytes()[..immediate];
        access(word, wide, opcode, reg, address, immediate)
    }

    fn vector_access_at(&mut self, address: Address) -> Vec<u8> {
        let reg = self.vector_register();
        if self.chance(35) {
            // vmovdqu, vmovups, vpxor and vpaddb of xmm or ymm
            let (prefix, opcode) = *self.rng.pick(&[
                (2u8, 0x6fu8),
                (2, 0x7f),
                (0, 0x10),
                (0, 0x11),
                (1, 0xef),
                (1, 0xfc),
            ]);
            let has_source = prefix == 1;
            let source = if has_source {
                self.vector_register()
            } else {
                0
            };
            let (rex, operand) = address.encode(reg);
            let length = (self.chance(65) as u8) << 2;
            let head = [
                0xc4,
                (!rex & 7) << 5 | 1,
                (!source & 0xf) << 3 | length | prefix,
                opcode,
            ];
            return [&head[..], &operand].concat();
        }
        let (prefix, opcode): (&[u8], u8) = *self.rng.pick(&[
            (&[][..], 0x10u8), // movups
            (&[], 0x11),
            (REP, 0x6f), // movdqu
            (REP, 0x7f),
            (REP, 0x10), // movss
            (REP, 0x11),
            (REPNE, 0x10), // movsd
            (REPNE, 0x11),
            (REP, 0x7e), // movq
            (WORD, 0xd6),
            (WORD, 0x6e), // movd
            (WORD, 0x7e),
            (WORD, 0x6f),  // movdqa
            (WORD, 0xef),  // pxor
            (REPNE, 0x58), // addsd
            (&[], 0x16),   // movhps
        ]);
        access(prefix, false, &[0x0f, opcode], reg, address, &[])
    }

    /// A jcc over the next few items.
    pub(super) fn skip(&mut self, most: u64) -> Step {
        Step::Skip {
            condition: self.rng.below(16) as u8,
            count: 1 + self.rng.below(most) as usize,
        }
    }

    /// A loop that ends, with branches, accesses that step through memory, and perhaps another
    /// loop in it.
    fn counted_loop(&mut self, outer: bool) -> Vec<Step> {
        let counter = *self.rng.pick(&self.roles.data);
        let most = if self.chance(60) { 6 } else { 40 };
        let rounds = 1 + self.rng.below(most) as u8;
        let mut body = Vec::new();
        for _ in 0..1 + self.rng.below(3) {
            match self.rng.below(10) {
                0..=3 => body.extend(self.shared_base(false)),
                4 | 5 => body.extend(self.flags_kept()),
                6 => {
                    body.push(self.skip(3));
                    body.push(self.filler());
                }
                7 if outer => body.extend(self.counted_loop(false)),
                _ => body.push(self.filler()),
            }
        }
        if self.chance(40) {
            let base = *self.rng.pick(&self.roles.pointers);
            body.push(Step::Code(self.pointer_step(base)));
        }
        let counts_up = self.chance(25);
        let mut end = Vec::new();
        let condition = if counts_up {
            // inc; cmp counter, rounds
            end.push(on_register(0xff, 0xc0, counter, &[]));
            end.push(on_register(0x83, 0xf8, counter, &[rounds]));
            *self.rng.pick(&[NOT_ZERO, BELOW, LESS])
        } else {
            match self.rng.below(4) {
                0 | 1 => end.push(on_register(0xff, 0xc8, counter, &[])), // dec
                2 => end.push(on_register(0x83, 0xe8, counter, &[1])),    // sub counter, 1
                _ => end.push(on_register(0x83, 0xc0, counter, &[0xff])), // add counter, -1
            }
            *self.rng.pick(&[NOT_ZERO, NOT_ZERO, GREATER])
        };
        if self.chance(20) {
            end.push(self.neutral());
        }
        let first = if counts_up { 0 } else { rounds };
        let mut steps = vec![Step::Code(load_immediate(counter, first as u32))];
        // What the loop comes back to is an instruction, whatever the body starts with.
        steps.push(Step::LoopStart(self.neutral()));
        steps.extend(body);
        if counter == RCX_NUMBER && !counts_up && self.chance(30) {
            // loop, loope and loopne count rcx down themselves.
            let opcode = *self.rng.pick(&[0xe2u8, 0xe2, 0xe1, 0xe0]);
            steps.push(Step::LoopEnd(Back::Count(opcode)));
            return steps;
        }
        steps.extend(end.into_iter().map(Step::Code));
        steps.push(Step::LoopEnd(Back::Condition(condition)));
        steps
    }

    /// An instruction that neither reads nor writes the arithmetic flags.
    pub(super) fn neutral(&mut self) -> Vec<u8> {
        let reg = self.register();
        let word: &[u8] = if self.chance(6) { WORD } else { &[] };
        loop {
            let made = match self.rng.below(16) {
                0..=4 => {
                    let opcode = *self.rng.pick(&[0x89u8, 0x8b, 0x8b, 0x88, 0x8a]);
                    self.legacy_encoded(word, &[opcode], reg, 60, 40)
                }
                5 | 6 => self.legacy_encoded(word, &[0x8d], reg, 60, 100),
                7 | 8 => {
                    let opcode = *self.rng.pick(&[0xb6u8, 0xb7, 0xbe, 0xbf]);
                    self.legacy_encoded(&[], &[0x0f, opcode], reg, 50, 30)
                }
                9 => self.legacy_encoded(word, &[0xf7], 2, 50, 20), // not
                10 => Some(load_immediate(reg, self.rng.next() as u32)),
                11 => {
                    // shlx, shrx, sarx
                    let prefix = 1 + self.rng.below(3) as u8;
                    self.vex(2, 0xf7, prefix, reg, Some(false), 20)
                }
                12 => self.legacy_encoded(&[], &[0x87], reg, 50, 0),
                13 if self.config.vectors => {
                    let (reg, rm) = (self.vector_register(), self.vector_register());
                    let opcode = *self.rng.pick(&[0x6fu8, 0xef, 0xfe, 0xdb, 0x62]);
                    Some(self.between_xmm(Some(0x66), &[opcode], reg, rm, None))
                }
                14 => Some(vec![0x90]),
                _ => self.legacy_encoded(word, &[0xc7], 0, 50, 60),
            };
            if let Some(bytes) = made {
                return bytes;
            }
        }
    }

    /// Something that writes flags, instructions that leave them alone, and readers.
    fn flags_kept(&mut self) -> Vec<Step> {
        let mut steps = Vec::new();
        let reg = self.register();
        let word: &[u8] = if self.chance(12) { WORD } else { &[] };
        let producer = loop {
            let made = match self.rng.below(12) {
                0..=4 => {
                    let opcode = *self
                        .rng
                        .pick(&[0x39u8, 0x3b, 0x38, 0x85, 0x84, 0x01, 0x29, 0x21, 0x31, 0x19]);
                    self.legacy_encoded(word, &[opcode], reg, 50, 30)
                }
                5 | 6 => {
                    let operation = self.rng.below(8) as u8;
                    self.legacy_encoded(word, &[0x83], operation, 50, 30)
                }
                7 => {
                    let operation = self.rng.below(2) as u8;
                    self.legacy_encoded(word, &[0xff], operation, 50, 20)
                }
                8 => {
                    let operation = 4 + self.rng.below(4) as u8;
                    self.legacy_encoded(word, &[0xc1], operation, 50, 10)
                }
                9 if self.config.vectors => {
                    // comisd, ucomiss and ptest
                    let (reg, rm) = (self.vector_register(), self.vector_register());
                    Some(match self.rng.below(3) {
                        0 => self.between_xmm(Some(0x66), &[0x2f], reg, rm, None),
                        1 => self.between_xmm(None, &[0x2e], reg, rm, None),
                        _ => self.between_xmm(Some(0x66), &[0x38, 0x17], reg, rm, None),
                    })
                }
                _ => self.flag_instruction(),
            };
            if let Some(bytes) = made {
                break bytes;
            }
        };
        steps.push(Step::Code(producer));
        for _ in 0..1 + self.rng.below(3) {
            for _ in 0..self.rng.below(4) {
                steps.push(Step::Code(self.neutral()));
            }
            let reg = self.register();
            let condition = self.rng.below(16) as u8;
            let consumer = match self.rng.below(9) {
                0..=3 => {
                    steps.push(self.skip(4));
                    continue;
                }
                4 => self.legacy_encoded(&[], &[0x0f, 0x90 | condition], 0, 0, 25),
                5 => self.legacy_encoded(&[], &[0x0f, 0x40 | condition], reg, 50, 25),
                6 => {
                    let opcode = *self.rng.pick(&[0x11u8, 0x19, 0x13, 0x1b]);
                    self.legacy_encoded(&[], &[opcode], reg, 50, 15)
                }
                7 => Some(vec![*self.rng.pick(&[0x9cu8, 0x9f, 0xf5])]),
                _ => {
                    // rcl, rcr
                    let operation = 2 + self.rng.below(2) as u8;
                    self.legacy_encoded(&[], &[0xd1], operation, 50, 10)
                }
            };
            steps.extend(consumer.map(Step::Code));
        }
        steps
    }

    fn x87(&mut self) -> Vec<Step> {
        let mut steps = Vec::new();
        for _ in 0..2 + self.rng.below(8) {
            let opcode = 0xd8 | self.rng.below(8) as u8;
            let operation = self.rng.below(8) as u8;
            let made = self.legacy_encoded(&[], &[opcode], operation, 0, 55);
            if let Some(bytes) = made
                && self.probe.accepts(&bytes)
            {
                steps.push(Step::Code(bytes));
            }
        }
        steps
    }

    /// Locked instructions, some of them on what another access has just used.
    fn locked(&mut self) -> Vec<Step> {
        let mut steps = Vec::new();
        for _ in 0..1 + self.rng.below(3) {
            let base = *self.rng.pick(&self.roles.pointers);
            let mut displacement = self.rng.below(32) as i32 * 8;
            if self.chance(20) {
                displacement += self.rng.below(8) as i32;
            }
            let address = Address {
                base,
                index: None,
                displacement,
            };
            let wide = !self.config.legacy && self.chance(50);
            let prefixes: &[u8] =
                self.rng
                    .pick(&[&[0xf0u8][..], &[0xf0], &[0xf0], &[], &[0x66, 0xf0]]);
            if self.chance(40) {
                // mov rax, [mem]; lock cmpxchg [mem], reg, which then mostly succeeds
                let opcode = 0xb0 | self.rng.below(2) as u8;
                steps.push(Step::Code(access(&[], wide, &[0x8b], 0, address, &[])));
                if self.chance(30) {
                    steps.push(Step::Code(self.neutral()));
                }
                let reg = self.register();
                let exchange = access(prefixes, wide, &[0x0f, opcode], reg, address, &[]);
                steps.push(Step::Code(exchange));
                continue;
            }
            let (opcode, operation) = *self.rng.pick(&LOCKABLE);
            let reg = operation.unwrap_or_else(|| self.register());
            let bytes = access(prefixes, wide, opcode, reg, address, &[]);
            steps.extend(self.cut(bytes).map(Step::Code));
        }
        steps
    }

    /// `fxsave` or an `xsave`, vector instructions, and the restore: the state the generators
    /// keep in host registers read and replaced through memory.
    fn saved_state(&mut self) -> Vec<Step> {
        const MASKS: [u32; 7] = [7, 0xe7, 3, 1, 4, 0xe0, 0xffff_ffff];
        const SAVES_AND_RESTORES: [([u8; 2], u8, u8); 5] = [
            ([0x0f, 0xae], 0, 1), // fxsave, fxrstor
            ([0x0f, 0xae], 0, 1),
            ([0x0f, 0xae], 4, 5), // xsave, xrstor
            ([0x0f, 0xae], 6, 5), // xsaveopt, xrstor
            ([0x0f, 0xc7], 4, 5), // xsavec, xrstor
        ];
        let base = *self.rng.pick(&self.roles.pointers);
        let page = self.rng.below(WINDOW_PAGES - SHADOW_PAGES - 1);
        let mut steps = vec![Step::Code(load_immediate(
            base,
            (WINDOW + page * PAGE) as u32,
        ))];
        let (opcode, save, restore) = *self.rng.pick(&SAVES_AND_RESTORES);
        let address = Address {
            base,
            index: None,
            displacement: 0,
        };
        let wide = !self.config.legacy && self.chance(50);
        let mask = |generator: &mut Self, steps: &mut Vec<Step>| {
            let mask = *generator.rng.pick(&MASKS);
            steps.push(Step::Code(load_immediate(0, mask)));
            steps.push(Step::Code(vec![0x31, 0xd2]));
        };
        let vectors = |generator: &mut Self, steps: &mut Vec<Step>| {
            for _ in 0..generator.rng.below(4) {
                let made = if generator.config.vectors {
                    generator.vector()
                } else {
                    Some(generator.neutral())
                };
                steps.extend(made.map(Step::Code));
            }
        };
        vectors(self, &mut steps);
        mask(self, &mut steps);
        steps.push(Step::Code(access(&[], wide, &opcode, save, address, &[])));
        vectors(self, &mut steps);
        if self.chance(70) {
            if self.chance(60) {
                mask(self, &mut steps);
            }
            let restored = access(&[], wide, &[0x0f, 0xae], restore, address, &[]);
            steps.push(Step::Code(restored));
            vectors(self, &mut steps);
        }
        steps
    }

    /// Calls that never return and returns nobody called: `call` to the next instruction and
    /// over one, whose return address is popped, dropped or returned to.
    pub(super) fn calls_and_pops(&mut self) -> Vec<Step> {
        let register = self.rng.pick(&self.roles.data) & 7;
        let register = if register == RSP_NUMBER { 0 } else { register };
        let over = self.rng.below(2) as u8;
        // call +0, or call +1 over a nop
        let mut code = vec![0xe8, over, 0, 0, 0];
        code.extend([0x90].iter().take(over as usize));
        let mut steps = vec![Step::Code(code)];
        match self.rng.below(3) {
            0 => {}
            1 => steps.push(self.filler()),
            _ => steps.push(Step::Code(self.neutral())),
        }
        let drop: &[u8] = if self.config.legacy {
            &[0x83, 0xc4, 4]
        } else {
            &[0x48, 0x83, 0xc4, 8]
        };
        steps.push(Step::Code(if self.chance(75) {
            vec![0x58 | register]
        } else {
            drop.to_vec()
        }));
        steps
    }

    /// A jump or call that goes a long way round (`Item::Detour`).
    pub(super) fn detour(&mut self, target: usize) -> Item {
        let route = match self.rng.below(4) {
            0 => Route::PushAndReturn,
            1 => Route::Retpoline,
            kind => Route::Memory {
                base: *self.rng.pick(&self.roles.pointers),
                call: kind == 2,
            },
        };
        Item::Detour {
            target,
            register: *self.rng.pick(&[0, 1, 2, 3, 6, 7]),
            route,
        }
    }
}

/// How an `Item::Detour` gets to its target, whose address is in a register already.
#[derive(Clone, Copy, Debug)]
pub(super) enum Route {
    /// `push register; ret`
    PushAndReturn,
    /// `call` over a loop that spins to code that puts the target in the return address's place
    /// and returns: what kernels do instead of an indirect jump.
    Retpoline,
    /// Stored to `[base]`, then `call [base]` or `jmp [base]`.
    Memory { base: u8, call: bool },
    /// `iretq`, `lretq` or `sysretq` (`system::privileged_route`).
    Privileged { way: u8, user: bool },
}

impl Route {
    pub(super) fn encode(self, legacy: bool, register: u8) -> Vec<u8> {
        const RET: u8 = 0xc3;
        match self {
            Route::PushAndReturn => vec![0x50 | register, RET],
            Route::Retpoline => {
                // call over { pause; jmp back }; mov [rsp], register; ret
                const OVER: [u8; 9] = [0xe8, 4, 0, 0, 0, 0xf3, 0x90, 0xeb, 0xfc];
                let store = [0x89, register << 3 | 4, 0x24, RET];
                let rex: &[u8] = if legacy { &[] } else { &[0x48] };
                [&OVER[..], rex, &store].concat()
            }
            Route::Privileged { way, user } => system::privileged_route(way, user, register),
            Route::Memory { base, call } => {
                let address = Address {
                    base,
                    index: None,
                    displacement: 0,
                };
                let operation = if call { 2 } else { 4 };
                [
                    access(&[], !legacy, &[0x89], register, address, &[]),
                    access(&[], false, &[0xff], operation, address, &[]),
                ]
                .concat()
            }
        }
    }
}
