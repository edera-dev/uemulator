//! The kernel's side of things, for `Config::system`: interrupts and system calls that arrive in the
//! middle of a program and return into it, instructions only CPL 0 may run, and pages that change
//! under the program, those it runs from among them. This is what the generators' links, return
//! rings and the chain past `iretq`, `sysretq` and `mov cr3` (`helpers::chains_after`) have to get
//! right.
//!
//! The descriptor tables, the handlers, their stacks and the page tables a program changes are
//! mapped at `SYSTEM`, for the supervisor only and far from anything a program points at.
//!
//! A page-table entry is only ever changed together with an `invlpg` of the page in the next
//! instruction: what an access through a stale entry finds may differ between the engines.

use super::*;
use crate::cpu::SEG_CS;
use crate::cpu::SEG_SS;
use crate::cpu::flags::IF;
use crate::cpu::test_support::{Gate, KERNEL_CS, KERNEL_DS, descriptor};

/// The linear addresses of `SYSTEM_PAGES` pages, in the GiB of the window.
const SYSTEM: u64 = 0x6000_0000;
const SYSTEM_PHYS: u64 = 0x71_0000;
const SYSTEM_TABLE: u64 = 0x70_8000;
/// Maps `CODE_ALIAS`, in place of a large page.
const ALIAS_TABLE: u64 = 0x70_9000;
const DESCRIPTORS: u64 = 0;
const TASK_STATE: u64 = 0x800;
const GATES: u64 = PAGE;
const HANDLERS: u64 = 2 * PAGE;
const HANDLER_SPACING: u64 = 0x140;
/// The top of the stack of system calls and of interrupts from CPL 3, and of those that switch
/// stacks whatever the privilege.
const KERNEL_STACK: u64 = 3 * PAGE + 0x800;
const INTERRUPT_STACK: u64 = 4 * PAGE;
/// What the GS base points at in the kernel. The handlers have its address in their code.
const PER_CPU: u64 = 4 * PAGE;
const WINDOW_TABLE_PAGE: u64 = 5 * PAGE;
const ALIAS_TABLE_PAGE: u64 = 6 * PAGE;

/// Every page behind an event's delivery and a program's way through it.
pub(super) const SYSTEM_PAGES: [u64; 7] = [
    SYSTEM_PHYS,
    SYSTEM_PHYS + GATES,
    SYSTEM_PHYS + HANDLERS,
    SYSTEM_PHYS + 3 * PAGE,
    SYSTEM_PHYS + PER_CPU,
    SYSTEM_TABLE,
    ALIAS_TABLE,
];

/// The descriptor tables, task state and handlers. Only a wild store or stack changes them.
const FIXED_BYTES: u64 = 3 * PAGE;
/// The rest: stacks and `PER_CPU`.
const CHANGING: std::ops::Range<u64> = FIXED_BYTES..PER_CPU + PAGE;

/// In the order `sysretq` wants: data right before code.
const USER_DS: u16 = 0x20 | 3;
const USER_CS: u16 = 0x28 | 3;
const TASK_SELECTOR: u16 = 0x30;
const STAR: u64 = (KERNEL_CS as u64) << 32 | (KERNEL_DS as u64 | 3) << 48;
const EFER_SCE: u64 = 1;
const CR4_FSGSBASE: u64 = 1 << 16;
const TF: u64 = 1 << 8;

/// The vectors of the interrupts, one per handler of `INTERRUPTS`. Programs raise them too.
const FIRST_INTERRUPT: u8 = 0x40;
const EXCEPTIONS: u8 = 32;

/// Another copy of the program, `TWIN_DISTANCE` further on in RAM: the same instructions with
/// other immediates, for alias pages to change to.
pub(super) const TWIN_DISTANCE: u64 = 0x20_0000;

/// `swapgs; mov gs:[0], rsp; mov rsp, gs:[8]; push rcx; push r11; push rax; mov rax, gs:[16]`
/// `add rax, 1; mov gs:[16], rax; pop rax; pop r11; pop rcx; mov rsp, gs:[0]; swapgs; sysretq`
const COUNTING_SYSCALL: &[u8] = &[
    0x0f, 0x01, 0xf8, 0x65, 0x48, 0x89, 0x24, 0x25, 0x00, 0x00, 0x00, 0x00, 0x65, 0x48, 0x8b, 0x24,
    0x25, 0x08, 0x00, 0x00, 0x00, 0x51, 0x41, 0x53, 0x50, 0x65, 0x48, 0x8b, 0x04, 0x25, 0x10, 0x00,
    0x00, 0x00, 0x48, 0x83, 0xc0, 0x01, 0x65, 0x48, 0x89, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00, 0x58,
    0x41, 0x5b, 0x59, 0x65, 0x48, 0x8b, 0x24, 0x25, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x01, 0xf8, 0x48,
    0x0f, 0x07,
];

/// `swapgs; mov gs:[0], rsp; mov rsp, gs:[8]; sti; push rcx; push r11; push rax; mov rax, cr3`
/// `mov cr3, rax; call 1f; pop rax; pop r11; pop rcx; cli; mov rsp, gs:[0]; swapgs; sysretq`
/// `1: inc qword ptr gs:[24]; ret`
const FLUSHING_SYSCALL: &[u8] = &[
    0x0f, 0x01, 0xf8, 0x65, 0x48, 0x89, 0x24, 0x25, 0x00, 0x00, 0x00, 0x00, 0x65, 0x48, 0x8b, 0x24,
    0x25, 0x08, 0x00, 0x00, 0x00, 0xfb, 0x51, 0x41, 0x53, 0x50, 0x0f, 0x20, 0xd8, 0x0f, 0x22, 0xd8,
    0xe8, 0x14, 0x00, 0x00, 0x00, 0x58, 0x41, 0x5b, 0x59, 0xfa, 0x65, 0x48, 0x8b, 0x24, 0x25, 0x00,
    0x00, 0x00, 0x00, 0x0f, 0x01, 0xf8, 0x48, 0x0f, 0x07, 0x65, 0x48, 0xff, 0x04, 0x25, 0x18, 0x00,
    0x00, 0x00, 0xc3,
];

/// `swapgs; mov gs:[0], rsp; mov rsp, gs:[8]; push 0x23; push qword ptr gs:[0]; push r11; push 0x2b`
/// `push rcx; add qword ptr gs:[32], 3; swapgs; iretq`
const SYSCALL_WITH_IRETQ: &[u8] = &[
    0x0f, 0x01, 0xf8, 0x65, 0x48, 0x89, 0x24, 0x25, 0x00, 0x00, 0x00, 0x00, 0x65, 0x48, 0x8b, 0x24,
    0x25, 0x08, 0x00, 0x00, 0x00, 0x6a, 0x23, 0x65, 0xff, 0x34, 0x25, 0x00, 0x00, 0x00, 0x00, 0x41,
    0x53, 0x6a, 0x2b, 0x51, 0x65, 0x48, 0x83, 0x04, 0x25, 0x20, 0x00, 0x00, 0x00, 0x03, 0x0f, 0x01,
    0xf8, 0x48, 0xcf,
];

/// `push rax; push rcx; mov rcx, [rsp + 16]; inc qword ptr [0x60004028]; bt rcx, 3; adc rax, rcx`
/// `pop rcx; pop rax; iretq`
const SHORT_INTERRUPT: &[u8] = &[
    0x50, 0x51, 0x48, 0x8b, 0x4c, 0x24, 0x10, 0x48, 0xff, 0x04, 0x25, 0x28, 0x40, 0x00, 0x60, 0x48,
    0x0f, 0xba, 0xe1, 0x03, 0x48, 0x11, 0xc8, 0x59, 0x58, 0x48, 0xcf,
];

/// `test byte ptr [rsp + 8], 3; jz 1f; swapgs; 1: push rdi; push rsi; push rdx; push rcx; push rax`
/// `push r8; push r9; push r10; push r11; push rbx; push rbp; push r12; push r13; push r14; push r15`
/// `mov rdi, rsp; call 3f; pop r15; pop r14; pop r13; pop r12; pop rbp; pop rbx; pop r11; pop r10`
/// `pop r9; pop r8; pop rax; pop rcx; pop rdx; pop rsi; pop rdi; test byte ptr [rsp + 8], 3; jz 2f; swapgs`
/// `2: iretq; 3: mov rax, [rdi + 120]; xor r12d, r12d; cmp rax, r12; sete bl; add [0x60004030], rax; ret`
const WHOLE_INTERRUPT: &[u8] = &[
    0xf6, 0x44, 0x24, 0x08, 0x03, 0x74, 0x03, 0x0f, 0x01, 0xf8, 0x57, 0x56, 0x52, 0x51, 0x50, 0x41,
    0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, 0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41,
    0x57, 0x48, 0x89, 0xe7, 0xe8, 0x23, 0x00, 0x00, 0x00, 0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41,
    0x5c, 0x5d, 0x5b, 0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59, 0x41, 0x58, 0x58, 0x59, 0x5a, 0x5e, 0x5f,
    0xf6, 0x44, 0x24, 0x08, 0x03, 0x74, 0x03, 0x0f, 0x01, 0xf8, 0x48, 0xcf, 0x48, 0x8b, 0x47, 0x78,
    0x45, 0x31, 0xe4, 0x4c, 0x39, 0xe0, 0x0f, 0x94, 0xc3, 0x48, 0x01, 0x04, 0x25, 0x30, 0x40, 0x00,
    0x60, 0xc3,
];

/// `push rax; mov rax, cr3; mov cr3, rax; mov rax, cr2; mov [0x60004038], rax; sub rsp, 24`
/// `movups [rsp], xmm1; pxor xmm1, xmm1; movups xmm1, [rsp]; add rsp, 24; pop rax; iretq`
const FLUSHING_INTERRUPT: &[u8] = &[
    0x50, 0x0f, 0x20, 0xd8, 0x0f, 0x22, 0xd8, 0x0f, 0x20, 0xd0, 0x48, 0x89, 0x04, 0x25, 0x38, 0x40,
    0x00, 0x60, 0x48, 0x83, 0xec, 0x18, 0x0f, 0x11, 0x0c, 0x24, 0x66, 0x0f, 0xef, 0xc9, 0x0f, 0x10,
    0x0c, 0x24, 0x48, 0x83, 0xc4, 0x18, 0x58, 0x48, 0xcf,
];

const SYSTEM_CALLS: [&[u8]; 3] = [COUNTING_SYSCALL, FLUSHING_SYSCALL, SYSCALL_WITH_IRETQ];
/// With the stack each runs on: 0 for the current one if the privilege does not change.
const INTERRUPTS: [(&[u8], u8); 4] = [
    (SHORT_INTERRUPT, 1),
    (WHOLE_INTERRUPT, 1),
    (WHOLE_INTERRUPT, 0),
    (FLUSHING_INTERRUPT, 1),
];

fn handler(index: usize) -> u64 {
    SYSTEM + HANDLERS + index as u64 * HANDLER_SPACING
}

/// Where the program finds the entry of window page `page`, and of alias page `page`.
fn window_entry(page: u64) -> u32 {
    (SYSTEM + WINDOW_TABLE_PAGE + page * 8) as u32
}

impl Machine {
    pub(super) fn install_system(&mut self, config: Config) {
        let h = &mut self.harness;
        let pages = [
            SYSTEM_PHYS,
            SYSTEM_PHYS + PAGE,
            SYSTEM_PHYS + 2 * PAGE,
            SYSTEM_PHYS + 3 * PAGE,
            SYSTEM_PHYS + 4 * PAGE,
            WINDOW_TABLE,
            ALIAS_TABLE,
        ];
        for (index, physical) in pages.into_iter().enumerate() {
            let entry = physical | PTE_P | PTE_W | PTE_ACCESSED | PTE_DIRTY;
            h.write_u64(SYSTEM_TABLE + index as u64 * 8, entry);
        }
        let entry_address = |harness: &Harness, linear: u64| {
            let pml4 = harness.cpu.cr3 & PTE_ADDRESS;
            let upper = harness.read_u64(pml4) & PTE_ADDRESS;
            let directory = harness.read_u64(upper + (linear >> 30) * 8) & PTE_ADDRESS;
            directory + ((linear >> 21) & 0x1ff) * 8
        };
        let system = entry_address(h, SYSTEM);
        h.write_u64(system, SYSTEM_TABLE | PTE_P | PTE_W);
        let alias = entry_address(h, CODE_ALIAS);
        h.write_u64(alias, ALIAS_TABLE | PTE_P | PTE_W | PTE_U);

        const LONG: u8 = 0xa;
        const BIG: u8 = 0xc;
        const TASK: u8 = 0x8b;
        const TASK_LIMIT: u32 = 0x67;
        for (selector, access, flags) in [
            (KERNEL_CS, 0x9b, LONG),
            (KERNEL_DS, 0x93, BIG),
            (USER_DS, 0xf3, BIG),
            (USER_CS, 0xfb, LONG),
        ] {
            let address = SYSTEM_PHYS + DESCRIPTORS + (selector & !7) as u64;
            h.write_u64(address, descriptor(0, 0xfffff, access, flags));
        }
        let task = SYSTEM_PHYS + DESCRIPTORS + TASK_SELECTOR as u64;
        let task_base = SYSTEM + TASK_STATE;
        h.write_u64(task, descriptor(task_base as u32, TASK_LIMIT, TASK, 0));
        h.write_u64(SYSTEM_PHYS + TASK_STATE + 4, SYSTEM + KERNEL_STACK);
        h.write_u64(SYSTEM_PHYS + TASK_STATE + 36, SYSTEM + INTERRUPT_STACK);
        h.write_u64(SYSTEM_PHYS + PER_CPU + 8, SYSTEM + KERNEL_STACK);

        // An exception while an interrupt is delivered ends the round.
        let halt = SYSTEM_CALLS.len() + INTERRUPTS.len();
        for vector in 0..EXCEPTIONS {
            let mut gate = Gate::interrupt(handler(halt));
            gate.ist = 1;
            h.write(SYSTEM_PHYS + GATES + vector as u64 * 16, &gate.encode());
        }
        h.write(
            SYSTEM_PHYS + HANDLERS + halt as u64 * HANDLER_SPACING,
            &[HLT],
        );
        for (index, code) in SYSTEM_CALLS.into_iter().enumerate() {
            let offset = HANDLERS + index as u64 * HANDLER_SPACING;
            assert!(code.len() as u64 <= HANDLER_SPACING);
            h.write(SYSTEM_PHYS + offset, code);
        }
        for (index, (code, stack)) in INTERRUPTS.into_iter().enumerate() {
            let number = SYSTEM_CALLS.len() + index;
            assert!(code.len() as u64 <= HANDLER_SPACING);
            h.write(
                SYSTEM_PHYS + HANDLERS + number as u64 * HANDLER_SPACING,
                code,
            );
            let mut gate = Gate::interrupt(handler(number));
            gate.ist = stack;
            gate.dpl = 3;
            let vector = FIRST_INTERRUPT as u64 + index as u64;
            h.write(SYSTEM_PHYS + GATES + vector * 16, &gate.encode());
        }

        let cpu = &mut h.cpu;
        cpu.tr.sel = TASK_SELECTOR;
        cpu.tr.base = task_base;
        cpu.tr.limit = TASK_LIMIT;
        cpu.efer |= EFER_SCE;
        cpu.cr4 |= CR4_FSGSBASE;
        cpu.star = STAR;
        cpu.sfmask = TF | IF | DF | AC;
        self.system_image = self
            .harness
            .read(SYSTEM_PHYS, FIXED_BYTES as usize)
            .to_vec();
        self.reset_alias(config);
    }

    /// Points every alias page at the page of `CODE_AREA` it is an alias of.
    fn reset_alias(&mut self, config: Config) {
        let user = if config.user { PTE_U } else { 0 };
        let flags = PTE_P | PTE_W | PTE_ACCESSED | PTE_DIRTY | user;
        for page in 0..PDE_SPAN / PAGE {
            let entry = (CODE_AREA + page * PAGE) | flags;
            self.harness.write_u64(ALIAS_TABLE + page * 8, entry);
        }
    }

    /// The entries programs change, with where they are, without the bits the processor sets.
    pub(super) fn mappings(&self) -> Vec<(u64, u64)> {
        [(WINDOW_TABLE, WINDOW_PAGES), (ALIAS_TABLE, PDE_SPAN / PAGE)]
            .into_iter()
            .flat_map(|(table, entries)| (0..entries).map(move |index| table + index * 8))
            .map(|entry| (entry, self.harness.read_u64(entry) & !SET_BY_PROCESSOR))
            .collect()
    }

    /// Whether an entry has changed since `before`, but not to what a `remap` or `remap_code` of
    /// the program at `address` or its twin writes there: a wild store did it, or a store into the
    /// program changed the item first, in either copy: which one ran is not known. Nothing need
    /// have invalidated the page then.
    pub(super) fn has_stray_mapping(
        &self,
        before: &[(u64, u64)],
        address: u64,
        code: &[u8],
        twin: Option<&[u8]>,
    ) -> bool {
        let now = self.mappings();
        let changed = now.iter().zip(before).filter(|(now, before)| now != before);
        let mut changed = changed.map(|(now, _)| now).peekable();
        if changed.peek().is_none() {
            return false;
        }
        let (mut meant, mut damaged) = (Vec::new(), Vec::new());
        let mut sort = |address: u64, code: &[u8]| {
            let now = self.harness.read(address, code.len());
            for (range, mapping) in remappings(code) {
                let intact = now[range.clone()] == code[range];
                if intact { &mut meant } else { &mut damaged }.push(mapping);
            }
        };
        sort(address, code);
        if let Some(twin) = twin {
            sort(address + TWIN_DISTANCE, twin);
        }
        changed.any(|mapping| !meant.contains(mapping) || damaged.contains(mapping))
    }

    /// Undoes what a program may have done to the system in the round before.
    pub(super) fn begin_system_round(&mut self, config: Config, user: bool, rng: &mut Rng) {
        self.reset_alias(config);
        // A program can read LSTAR and store through it.
        let image = std::mem::take(&mut self.system_image);
        self.write_code(SYSTEM_PHYS, &image);
        self.system_image = image;
        let cpu = &mut self.harness.cpu;
        cpu.cr0 &= !CR0_TASK_SWITCHED;
        // A store into the code can leave a `mov cr3` or `lgdt` of anything.
        cpu.cr3 = self.page_tables;
        cpu.gdtr.base = SYSTEM + DESCRIPTORS;
        cpu.gdtr.limit = TASK_SELECTOR + 15;
        cpu.idtr.base = SYSTEM + GATES;
        cpu.idtr.limit = PAGE as u16 - 1;
        cpu.set_cpl(0);
        cpu.flush_tlb();
        for index in 0..6 {
            cpu.seg[index] = Default::default();
        }
        self.privileges = [(KERNEL_CS, KERNEL_DS), (USER_CS, USER_DS)].map(|(code, stack)| {
            let code = cpu.load_desc_seg(code, true).unwrap();
            (code, cpu.load_desc_seg(stack, true).unwrap())
        });
        (cpu.seg[SEG_CS], cpu.seg[SEG_SS]) = self.privileges[user as usize];
        cpu.set_cpl(if user { 3 } else { 0 });
        cpu.lstar = handler(rng.below(SYSTEM_CALLS.len() as u64) as usize);
        cpu.kgsbase = SYSTEM + PER_CPU;
    }

    /// Has the program start over at `start`, for `Config::repeats`: flushes nothing.
    pub(super) fn start_again(&mut self, start: u64, registers: [u64; 16], user: bool) {
        let cpu = &mut self.harness.cpu;
        cpu.halted = false;
        cpu.rip = start;
        cpu.gpr = registers;
        (cpu.seg[SEG_CS], cpu.seg[SEG_SS]) = self.privileges[user as usize];
        cpu.set_cpl(if user { 3 } else { 0 });
    }

    /// What `Snapshot` leaves out.
    pub(super) fn system_registers(&self) -> Vec<(&'static str, u64)> {
        let cpu = &self.harness.cpu;
        vec![
            ("cr0", cpu.cr0),
            ("cr3", cpu.cr3),
            ("cr4", cpu.cr4),
            (
                "cr8",
                cpu.dev
                    .lock()
                    .lapic_mut()
                    .read_register(0x80, 0)
                    .unwrap_or(0) as u64,
            ),
            ("efer", cpu.efer),
            ("fs base", cpu.seg[SEG_FS].base),
            ("gs base", cpu.seg[SEG_GS].base),
            ("kernel gs base", cpu.kgsbase),
        ]
    }

    /// Delivers a fault the program ran into; `Some` ends the run.
    pub(super) fn fault(&mut self, vector: u8, error_code: Option<u32>) -> Option<String> {
        let exit = self.harness.cpu.deliver_event(vector, error_code, false);
        exit.map(|reason| format!("{reason:?}"))
    }

    /// Delivers the interrupt or `int n` with this vector; `Some` ends the run.
    pub(super) fn interrupt(&mut self, vector: u8, software: bool) -> Option<String> {
        let cpu = &mut self.harness.cpu;
        self.after_interrupt = cpu.rip;
        let exit = if software {
            cpu.deliver_event(vector, None, true)
        } else {
            cpu.deliver_hardware_interrupt(vector)
        };
        exit.map(|reason| format!("{reason:?}"))
    }
}

pub(super) fn random_interrupt(rng: &mut Rng) -> u8 {
    FIRST_INTERRUPT + rng.below(INTERRUPTS.len() as u64) as u8
}

/// The physical ranges of the system for `Lockstep::compare`.
pub(super) fn changing_memory(slot_address: u64) -> [(&'static str, u64, u64); 4] {
    [
        ("system tables", SYSTEM_PHYS, FIXED_BYTES),
        (
            "system",
            SYSTEM_PHYS + CHANGING.start,
            CHANGING.end - CHANGING.start,
        ),
        ("alias table", ALIAS_TABLE, PAGE),
        ("twin", slot_address + TWIN_DISTANCE, CODE_SLOT_BYTES),
    ]
}

impl Program {
    /// The program with other immediates in some of the items a patch may change.
    pub(super) fn twin(&self, seed: u64) -> Program {
        let mut rng = Rng(seed | 1);
        rng.next();
        let items = self.items.iter().map(|item| match item {
            Item::Raw(bytes) if is_patchable(bytes) && rng.below(4) != 0 => {
                let mut bytes = bytes.clone();
                let immediate = bytes.len() - 4;
                bytes[immediate] ^= rng.next() as u8;
                Item::Raw(bytes)
            }
            item => item.clone(),
        });
        Program {
            items: items.collect(),
            legacy: self.legacy,
        }
    }
}

/// `mov qword [entry], value; invlpg [page]` for a page of the program's own code in the alias
/// mapping, from now on the original or the twin.
pub(super) fn remap_code(base: u64, page: u8, twin: bool, user: bool) -> Vec<u8> {
    let area = if base >= CODE_ALIAS {
        CODE_ALIAS
    } else {
        CODE_AREA
    };
    let slot = (base - area) / CODE_SLOT_BYTES;
    let index = slot * CODE_SLOT_BYTES / PAGE + page as u64;
    let entry = (SYSTEM + ALIAS_TABLE_PAGE + index * 8) as u32;
    let physical = CODE_AREA + index * PAGE + if twin { TWIN_DISTANCE } else { 0 };
    let flags = PTE_P | PTE_W | PTE_ACCESSED | PTE_DIRTY | if user { PTE_U } else { 0 };
    let store = change_entry(entry, (physical | flags) as u32);
    [store, invlpg((CODE_ALIAS + index * PAGE) as u32)].concat()
}

/// Where `code` has a `change_entry` of a page table with its `invlpg`s, and the physical address
/// and value (as in `Machine::mappings`) of the entry.
fn remappings(code: &[u8]) -> impl Iterator<Item = (std::ops::Range<usize>, (u64, u64))> {
    const STORE_BYTES: usize = 12;
    const INVLPG_BYTES: usize = 8;
    (0..code.len().saturating_sub(STORE_BYTES)).filter_map(|start| {
        let operands = code[start..].strip_prefix(&STORE_IMMEDIATE)?;
        let operand = |at: usize| u32::from_le_bytes(operands[at..at + 4].try_into().unwrap());
        let offset = (operand(0) as u64).checked_sub(SYSTEM)?;
        let entry = match offset & !(PAGE - 1) {
            WINDOW_TABLE_PAGE => WINDOW_TABLE,
            ALIAS_TABLE_PAGE => ALIAS_TABLE,
            _ => return None,
        } + offset % PAGE;
        let mut end = start + STORE_BYTES;
        while code[end..].starts_with(&INVLPG_ABSOLUTE) {
            end += INVLPG_BYTES;
        }
        Some((start..end, (entry, operand(4) as u64 & !SET_BY_PROCESSOR)))
    })
}

const SET_BY_PROCESSOR: u64 = PTE_ACCESSED | PTE_DIRTY;

/// `mov qword [disp32], imm32` and `invlpg [disp32]` without their operands.
const STORE_IMMEDIATE: [u8; 4] = [0x48, 0xc7, 0x04, 0x25];
const INVLPG_ABSOLUTE: [u8; 4] = [0x0f, 0x01, 0x3c, 0x25];

/// `mov qword [entry], value`
fn change_entry(entry: u32, value: u32) -> Vec<u8> {
    let mut code = STORE_IMMEDIATE.to_vec();
    code.extend(entry.to_le_bytes());
    code.extend(value.to_le_bytes());
    code
}

fn invlpg(page: u32) -> Vec<u8> {
    let mut code = INVLPG_ABSOLUTE.to_vec();
    code.extend(page.to_le_bytes());
    code
}

/// Window page `page` in the two mappings every program has, whose entry is one.
pub(super) fn invalidate_window(page: u64) -> Vec<u8> {
    [WINDOW, WINDOW_AGAIN]
        .map(|window| invlpg((window + page * PAGE) as u32))
        .concat()
}

impl Generator<'_> {
    pub(super) fn system_item(&mut self, target: usize) -> Item {
        const PAGES_OF_CODE: u64 = 2;
        match self.rng.below(40) {
            0..=7 => Item::Raw(vec![0x0f, 0x05]),
            8..=12 => Item::Raw(vec![0xcd, random_interrupt(&mut self.rng)]),
            13..=16 => Item::RemapCode {
                page: self.rng.below(PAGES_OF_CODE) as u8,
                twin: self.chance(60),
                // For the supervisor alone, a jump that is good at CPL 0 faults at CPL 3.
                user: self.config.user && !(self.config.repeats && self.chance(30)),
            },
            17..=20 => Item::Raw(self.remap_window()),
            21..=24 => Item::Detour {
                target,
                register: *self.rng.pick(&[0, 1, 2, 3, 6, 7]),
                route: Route::Privileged {
                    way: if self.config.far_transfers && self.chance(75) {
                        FIRST_FAR_TRANSFER + self.rng.below(4) as u8
                    } else {
                        self.rng.below(4) as u8
                    },
                    user: self.config.user && self.chance(50),
                },
            },
            _ => Item::Raw(self.privileged()),
        }
    }

    /// Another frame, other rights or nothing for a page of the window.
    fn remap_window(&mut self) -> Vec<u8> {
        let page = self.rng.below(WINDOW_PAGES - SHADOW_PAGES);
        let frame = self.rng.below(WINDOW_PAGES - SHADOW_PAGES);
        self.remap(page, frame)
    }

    pub(super) fn remap(&mut self, page: u64, frame: u64) -> Vec<u8> {
        let mut flags = *self.rng.pick(&[
            PTE_P | PTE_W | PTE_U,
            PTE_P | PTE_W | PTE_U,
            PTE_P | PTE_W | PTE_U,
            PTE_P | PTE_W,
            PTE_P | PTE_U,
            0,
        ]);
        if self.chance(50) {
            flags |= PTE_ACCESSED | PTE_DIRTY;
        }
        let value = (WINDOW_PHYS + frame * PAGE) | flags;
        [
            change_entry(window_entry(page), value as u32),
            invalidate_window(page),
            if self.config.memory {
                invlpg((WINDOW_THIRD + page * PAGE) as u32)
            } else {
                Vec::new()
            },
        ]
        .concat()
    }

    fn privileged(&mut self) -> Vec<u8> {
        const FS_BASE: u32 = 0xc000_0100;
        const GS_BASE: u32 = 0xc000_0101;
        const READABLE_MSRS: [u32; 5] = [0xc000_0080, FS_BASE, GS_BASE, 0xc000_0102, 0xc000_0082];
        let register = self.register();
        let (low, extended) = (register & 7, register >> 3);
        match self.rng.below(18) {
            0 | 1 => vec![0xfa], // cli
            2 | 3 => vec![0xfb], // sti
            4 => {
                // swapgs, something, swapgs
                let between = self.instruction();
                [&[0x0f, 0x01, 0xf8][..], &between, &[0x0f, 0x01, 0xf8]].concat()
            }
            5 | 6 => {
                // mov r, cr3; mov cr3, r
                let rex = 0x40 | extended;
                let modrm = 0xc0 | 3 << 3 | low;
                vec![rex, 0x0f, 0x20, modrm, rex, 0x0f, 0x22, modrm]
            }
            7 => {
                // mov r, cr0 or cr2 or cr3 or cr4
                let control = *self.rng.pick(&[0u8, 2, 3, 4]);
                vec![0x40 | extended, 0x0f, 0x20, 0xc0 | control << 3 | low]
            }
            8 => {
                // mov r, cr8; mov eax, n; mov cr8, rax
                let mut code = vec![0x44 | extended, 0x0f, 0x20, 0xc0 | low, 0xb8];
                code.extend((self.rng.below(16) as u32).to_le_bytes());
                code.extend([0x44, 0x0f, 0x22, 0xc0]);
                code
            }
            9 => vec![0x0f, 0x06], // clts
            10 => {
                // mov rax, cr0; xor rax, 8 (TS); mov cr0, rax; clts most of the time
                let mut code = vec![0x0f, 0x20, 0xc0, 0x48, 0x83, 0xf0, 0x08, 0x0f, 0x22, 0xc0];
                if self.chance(85) {
                    code.extend([0x0f, 0x06]);
                }
                code
            }
            11 => {
                // mov ecx, msr; rdmsr
                let mut code = vec![0xb9];
                code.extend(self.rng.pick(&READABLE_MSRS).to_le_bytes());
                code.extend([0x0f, 0x32]);
                code
            }
            12 => {
                // mov ecx, FS_BASE or GS_BASE; mov eax, base; xor edx, edx; wrmsr
                let mut code = vec![0xb9];
                code.extend(self.rng.pick(&[FS_BASE, GS_BASE]).to_le_bytes());
                code.push(0xb8);
                code.extend((self.rng.below(4) as u32 * 0x800).to_le_bytes());
                code.extend([0x31, 0xd2, 0x0f, 0x30]);
                code
            }
            13 => {
                // rdfsbase, rdgsbase
                let operation = self.rng.below(2) as u8;
                vec![
                    0xf3,
                    0x48 | extended,
                    0x0f,
                    0xae,
                    0xc0 | operation << 3 | low,
                ]
            }
            14 => {
                // mov eax, base; wrfsbase rax
                let mut code = vec![0xb8];
                code.extend((self.rng.below(4) as u32 * 0x800).to_le_bytes());
                code.extend([0xf3, 0x48, 0x0f, 0xae, 0xd0]);
                code
            }
            15 => self
                .legacy_encoded(&[], &[0x0f, 0x01], 7, 0, 100) // invlpg
                .unwrap_or_else(|| vec![0x90]),
            16 => {
                // mov r32, sreg
                let segment = self.rng.below(6) as u8;
                vec![0x40 | extended, 0x8c, 0xc0 | segment << 3 | low]
            }
            _ => vec![0x31, 0xc0, 0x8e, *self.rng.pick(&[0xd8u8, 0xc0])], // mov ds or es, 0
        }
    }
}

/// The first `way` of `privileged_route` that is a `far_transfer`.
const FIRST_FAR_TRANSFER: u8 = 4;

/// `iretq`, `lretq` or `sysretq` to the address in `register`, at either privilege level, or a
/// `far_transfer`.
pub(super) fn privileged_route(way: u8, user: bool, register: u8) -> Vec<u8> {
    let (code, stack) = if user {
        (USER_CS as u8, USER_DS as u8)
    } else {
        (KERNEL_CS as u8, KERNEL_DS as u8)
    };
    match way {
        // push ss; push rsp; pushf; push cs; push register; iretq
        0 | 1 => vec![
            0x6a,
            stack,
            0x54,
            0x9c,
            0x6a,
            code,
            0x50 | register,
            0x48,
            0xcf,
        ],
        // push cs; push register; lretq
        2 => vec![0x6a, KERNEL_CS as u8, 0x50 | register, 0x48, 0xcb],
        FIRST_FAR_TRANSFER.. => far_transfer(way - FIRST_FAR_TRANSFER, code, stack, register),
        // mov rcx, register; pushf; pop r11; sysretq
        _ => vec![
            0x48,
            0x89,
            0xc1 | register << 3,
            0x9c,
            0x41,
            0x5b,
            0x48,
            0x0f,
            0x07,
        ],
    }
}

/// `iret` or `lret` without REX.W, or `call` or `jmp` through a far pointer: 64-bit code with a
/// frame or pointer of doublewords, which is written below rsp first.
fn far_transfer(way: u8, code: u8, stack: u8, register: u8) -> Vec<u8> {
    /// Every arithmetic flag and IF.
    const FLAGS: [u8; 4] = [0xd7, 0x0a, 0, 0];
    const RSP: u8 = 4;
    // mov [rsp + displacement], r32 and mov dword ptr [rsp + displacement], immediate
    let store =
        |displacement: i8, register: u8| vec![0x89, 0x44 | register << 3, 0x24, displacement as u8];
    let set = |displacement: i8, value: [u8; 4]| {
        [&[0xc7, 0x44, 0x24, displacement as u8][..], &value].concat()
    };
    let lower_rsp = |bytes: i8| vec![0x48, 0x8d, 0x64, 0x24, -bytes as u8];
    let (code, stack) = ([code, 0, 0, 0], [stack, 0, 0, 0]);
    let parts = match way {
        0 => vec![
            store(-20, register),
            set(-16, code),
            set(-12, FLAGS),
            store(-8, RSP),
            set(-4, stack),
            lower_rsp(20),
            vec![0xcf],
        ],
        1 => vec![
            store(-16, register),
            set(-12, code),
            store(-8, RSP),
            set(-4, stack),
            lower_rsp(16),
            vec![0xcb],
        ],
        _ => vec![
            store(-8, register),
            set(-4, code),
            // call or jmp far [rsp - 8]
            vec![0xff, if way == 2 { 0x5c } else { 0x6c }, 0x24, 0xf8],
        ],
    };
    parts.concat()
}
