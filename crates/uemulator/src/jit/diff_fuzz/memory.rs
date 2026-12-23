//! Accesses that a page lookup kept for some register, or the entries behind it, could get wrong,
//! for `Config::memory`. rsp and two pointers are aimed at a few pages that share a soft-TLB slot
//! or touch each other, and between the accesses through them the page changes under the lookup:
//! another page of the slot, other rights, another frame, EFLAGS.AC, or a store to code.
//!
//! Not here: a page walked again after its entry changed without an `invlpg`, which programs never
//! do (`system.rs`). That such a walk empties the aarch64 stack entry is tested by
//! `whatever_takes_a_translation_or_the_write_right_empties_the_stack_entry`.

use super::shapes::{Address, access, load_immediate};
use super::*;

const VECTOR_REGISTERS: u64 = 6;

/// How an `Item::StackPatch` reaches the immediate through rsp.
#[derive(Clone, Copy, Debug)]
pub(super) enum StackAccess {
    /// `push imm16` over its last two bytes.
    Push,
    /// `mov dword [rsp + displacement], value`
    Store { displacement: u8 },
    /// `mov byte [rsp + displacement], value`, of its last byte.
    StoreByte { displacement: u8 },
    /// `mov eax, [rsp + displacement]`: a page of code that lets loads through, not stores.
    Load { displacement: u8 },
}

impl StackAccess {
    /// With rsp kept in `register` meanwhile. `immediate` is the address of the four bytes.
    pub(super) fn encode(self, legacy: bool, register: u8, immediate: u64, value: u32) -> Vec<u8> {
        const WIDTH: u64 = 4;
        let value = value.to_le_bytes();
        let (stack, body) = match self {
            StackAccess::Push => (immediate + WIDTH, [&[0x66, 0x68], &value[..2]].concat()),
            StackAccess::Store { displacement } => (
                immediate.wrapping_sub(displacement as u64),
                [&[0xc7, 0x44, 0x24, displacement], &value[..]].concat(),
            ),
            StackAccess::StoreByte { displacement } => (
                (immediate + WIDTH - 1).wrapping_sub(displacement as u64),
                vec![0xc6, 0x44, 0x24, displacement, value[0]],
            ),
            StackAccess::Load { displacement } => (
                immediate.wrapping_sub(displacement as u64),
                vec![0x8b, 0x44, 0x24, displacement],
            ),
        };
        let rex: &[u8] = if legacy { &[] } else { &[0x48] };
        [
            rex,
            &[0x89, 0xc0 | RSP_NUMBER << 3 | register], // mov register, rsp
            &load_immediate(RSP_NUMBER, stack as u32),
            &body,
            rex,
            &[0x89, 0xc0 | register << 3 | RSP_NUMBER], // mov rsp, register
        ]
        .concat()
    }
}

impl Generator<'_> {
    pub(super) fn stack_patch(&mut self) -> Item {
        let displacement = self.rng.below(16) as u8 * 8;
        Item::StackPatch {
            // `program` picks one.
            target: 0,
            value: self.rng.next() as u32,
            access: match self.rng.below(5) {
                0 | 1 => StackAccess::Push,
                2 => StackAccess::Store { displacement },
                3 => StackAccess::StoreByte { displacement },
                _ => StackAccess::Load { displacement },
            },
            // Not eax, which `StackAccess::Load` writes.
            register: *self.rng.pick(&[1, 2, 3, 6, 7]),
            through_alias: self.chance(40),
        }
    }

    /// `register` into one of `pages`, in any of the windows, mostly close to an end of it.
    fn aim_at(&mut self, register: u8, pages: &[u64]) -> Vec<u8> {
        const NEAR: u64 = 80;
        let page = *self.rng.pick(pages);
        let window = *self.rng.pick(&[WINDOW, WINDOW, WINDOW_AGAIN, WINDOW_THIRD]);
        let offset = match self.rng.below(10) {
            0..=3 => PAGE - 1 - self.rng.below(NEAR),
            4 | 5 => self.rng.below(NEAR),
            _ => self.rng.below(PAGE),
        };
        let mut address = window + page * PAGE + offset;
        if self.chance(85) {
            address &= !7;
        }
        load_immediate(register, address as u32)
    }

    /// A page that a program may load from and store to before anything remaps it, with a page
    /// after it.
    fn usable_page(&mut self) -> u64 {
        let needed = if self.config.user {
            PTE_P | PTE_W | PTE_U
        } else {
            PTE_P | PTE_W
        };
        let usable: Vec<u64> = (0..WINDOW_PAGES - 1)
            .filter(|&page| self.probe.machine.page_flags(self.config, page) & needed == needed)
            .collect();
        *self.rng.pick(&usable)
    }

    pub(super) fn memory_run(&mut self) -> VecDeque<Step> {
        let page = if self.chance(85) {
            self.usable_page()
        } else {
            self.rng.below(WINDOW_PAGES - 1)
        };
        let pages = [page, page, page + 1];
        let pointers = [
            *self.rng.pick(&self.roles.pointers),
            *self.rng.pick(&self.roles.pointers),
        ];
        let mut steps = vec![Step::Code(self.aim_at(RSP_NUMBER, &pages))];
        for pointer in pointers {
            if self.chance(70) {
                steps.push(Step::Code(self.aim_at(pointer, &pages)));
            }
        }
        for _ in 0..3 + self.rng.below(12) {
            match self.rng.below(100) {
                0..=29 => steps.push(Step::Code(self.implicit_stack_access())),
                30..=54 => steps.push(Step::Code(self.access_through(RSP_NUMBER))),
                55..=72 => {
                    let pointer = *self.rng.pick(&pointers);
                    steps.push(Step::Code(self.access_through(pointer)));
                }
                73..=87 => steps.push(Step::Code(self.disturb(&pages, pointers))),
                88..=91 => steps.push(self.skip(3)),
                92..=95 => steps.extend(self.calls_and_pops()),
                96 => steps.push(Step::Code(self.neutral())),
                97 => steps.push(Step::Code(self.code_on_the_stack(&pages))),
                _ => steps.push(self.filler()),
            }
        }
        steps.into()
    }

    /// Pushes a function, calls it, changes it through rsp and calls it again. The page gains code
    /// after the push looked it up, so the lookup may not serve the store.
    fn code_on_the_stack(&mut self, pages: &[u64]) -> Vec<u8> {
        const CALL_RSP: [u8; 2] = [0xff, 0xd4];
        let long = !self.config.legacy;
        // push { mov al, value; ret }
        let push = |value: u8| [0x68, 0xb0, value, 0xc3, 0];
        let drop: &[u8] = if long {
            &[0x48, 0x83, 0xc4, 8]
        } else {
            &[0x83, 0xc4, 4]
        };
        let (before, after) = (self.rng.next() as u8, self.rng.next() as u8);
        let mut code = self.aim_at(RSP_NUMBER, pages);
        code.extend(push(before));
        code.extend(CALL_RSP);
        if self.chance(50) {
            code.extend([0xc6, 0x44, 0x24, 1, after]); // mov byte [rsp + 1], after
        } else {
            code.extend(drop);
            code.extend(push(after));
        }
        code.extend(CALL_RSP);
        code.extend(drop);
        code
    }

    /// push, pop, pushf, enter and leave.
    fn implicit_stack_access(&mut self) -> Vec<u8> {
        let register = self.register();
        let low = register & 7;
        let rex: &[u8] = if register >= 8 { &[0x41] } else { &[] };
        let address = self.near(RSP_NUMBER);
        match self.rng.below(20) {
            0..=5 => [rex, &[0x50 | low]].concat(),
            6..=11 => [rex, &[0x58 | low]].concat(),
            12 => vec![0x6a, self.rng.next() as u8],
            13 => [&[0x66], rex, &[0x50 | low]].concat(),
            14 => [&[0x66], rex, &[0x58 | low]].concat(),
            15 => access(&[], false, &[0xff], 6, address, &[]), // push [mem]
            16 => access(&[], false, &[0x8f], 0, address, &[]), // pop [mem]
            17 => vec![0x9c],
            18 => vec![0xc8, self.rng.below(8) as u8 * 8, 0, 0], // enter
            _ if self.config.legacy => vec![0x89, 0xe5, 0xc9],   // mov ebp, esp; leave
            _ => vec![0x48, 0x89, 0xe5, 0xc9],
        }
    }

    fn near(&mut self, base: u8) -> Address {
        let index = self
            .chance(10)
            .then(|| (self.roles.index, self.rng.below(4) as u8));
        let displacement = match self.rng.below(10) {
            0..=2 => 0,
            3..=6 => self.rng.below(24) as i32 * 8 - 64,
            7 | 8 => self.rng.below(160) as i32 - 80,
            _ => self.rng.below(2 * PAGE) as i32 - PAGE as i32,
        };
        Address {
            base,
            index,
            displacement,
        }
    }

    fn access_through(&mut self, base: u8) -> Vec<u8> {
        let address = self.near(base);
        if self.config.vectors && !self.config.legacy && self.chance(12) {
            return self.zmm_move(address);
        }
        if self.chance(6) {
            // xchg, lock xadd or lock cmpxchg
            let (prefixes, opcode): (&[u8], &[u8]) = *self.rng.pick(&[
                (&[][..], &[0x87u8][..]),
                (&[0xf0], &[0x0f, 0xc1]),
                (&[0xf0], &[0x0f, 0xb1]),
            ]);
            let register = self.register();
            let wide = !self.config.legacy && self.chance(50);
            return access(prefixes, wide, opcode, register, address, &[]);
        }
        self.access_at(address)
    }

    /// `vmovdqu64` of a whole zmm register, whose 8-bit displacement counts in 64 bytes.
    fn zmm_move(&mut self, address: Address) -> Vec<u8> {
        const EVEX: u8 = 0x62;
        const NO_SOURCE: u8 = 0xf << 3;
        const LENGTH_512: u8 = 2 << 5;
        const NOT_HIGH: u8 = 1 << 3;
        let (rex, operand) = address.encode(self.rng.below(VECTOR_REGISTERS) as u8);
        let opcode = *self.rng.pick(&[0x6fu8, 0x7f]);
        let head = [
            EVEX,
            (!rex & 7) << 5 | 1 << 4 | 1,
            1 << 7 | NO_SOURCE | 1 << 2 | 2,
            LENGTH_512 | NOT_HIGH,
            opcode,
        ];
        [&head[..], &operand].concat()
    }

    /// What must empty a lookup, or give rsp another page.
    fn disturb(&mut self, pages: &[u64], pointers: [u8; 2]) -> Vec<u8> {
        let long = !self.config.legacy;
        let rex_w: &[u8] = if long { &[0x48] } else { &[] };
        if self.config.system && self.chance(55) {
            let page = *self.rng.pick(pages);
            return match self.rng.below(8) {
                0..=4 => {
                    let frame = if self.chance(50) {
                        page
                    } else {
                        self.rng.below(WINDOW_PAGES - SHADOW_PAGES)
                    };
                    self.remap(page, frame)
                }
                5 => system::invalidate_window(page),
                // mov rax, cr3; mov cr3, rax
                6 => vec![0x0f, 0x20, 0xd8, 0x0f, 0x22, 0xd8],
                // An interrupt, whose handler has a stack of its own.
                _ => vec![0xcd, system::random_interrupt(&mut self.rng)],
            };
        }
        if self.config.smap && self.chance(60) {
            return if self.chance(85) {
                vec![0x0f, 0x01, 0xca | self.rng.below(2) as u8] // clac, stac
            } else {
                self.popf_edit()
            };
        }
        match self.rng.below(10) {
            0..=2 => self.aim_at(RSP_NUMBER, pages),
            3 | 4 => {
                // xchg rsp, pointer
                let pointer = *self.rng.pick(&pointers);
                let modrm = 0xc0 | RSP_NUMBER << 3 | pointer & 7;
                if long {
                    vec![0x48 | pointer >> 3, 0x87, modrm]
                } else {
                    vec![0x87, modrm]
                }
            }
            5 => {
                // and rsp, -16 or -64
                let mask = *self.rng.pick(&[0xf0u8, 0xc0]);
                [rex_w, &[0x83, 0xe4, mask]].concat()
            }
            6 => {
                // sub or add rsp, a page or so
                let operation = *self.rng.pick(&[0xecu8, 0xc4]);
                let bytes = (PAGE - 64 + self.rng.below(16) * 8) as u32;
                [rex_w, &[0x81, operation], &bytes.to_le_bytes()].concat()
            }
            _ => self.pointer_step(RSP_NUMBER),
        }
    }
}
