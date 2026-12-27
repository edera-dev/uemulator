//! The kernel's entry, exit and address-space switch instructions (`helpers::chains_after`) and
//! `sti` run without the run loop unless it has something to do: that they do, that the run
//! matches the interpreter's, and that the run loop still gets its turn exactly where an
//! interrupt, an NMI or a debug trap is due. The kernel and user halves are in pages of their own
//! rights, and every case is warmed up first, so the blocks to run on into exist.

use crate::cpu::flags::{IF, TF};
use crate::cpu::test_support::*;
use crate::testkit::*;

const USER_PAGE: u64 = 0x0000_3000_0000_0000;
/// Not at the same page offset as `KERNEL_CODE`: they would share a jump cache entry, evict one
/// another, and nothing here would ever chain.
const USER_CODE: u64 = USER_PAGE + USER_OFFSET;
const USER_OFFSET: u64 = 0x40;
const KERNEL_CODE: u64 = 0xffff_8000_0000_0000;
const HANDLER_CODE: u64 = KERNEL_CODE + 0x1000;
/// In a page only the kernel can touch. The user halves run on it too, without using it.
const KERNEL_STACK: u64 = KERNEL_CODE + 0x4000;
const USER_FRAME: u64 = SCRATCH + 0x6000;
const KERNEL_FRAME: u64 = SCRATCH + 0x7000;
const HANDLER_FRAME: u64 = SCRATCH + 0x8000;
const STACK_FRAME: u64 = SCRATCH + 0x9000;
/// Where the handlers for what a test waits for and for the #UD that ends a run are.
const EXPECTED_HANDLER: u64 = HANDLER_CODE;
const UD_HANDLER: u64 = HANDLER_CODE + 0x100;

/// RFLAGS bit 1 always reads 1.
const RESERVED_ONE: u64 = 1 << 1;
const EFER_SCE: u64 = 1;
/// syscall loads 0x10 and 0x18, sysretq 0x23 and 0x1b, sysretl CS 0x13.
const STAR: u64 = 0x10 << 32 | 0x10 << 48;
const VECTOR_DB: u8 = 1;
const VECTOR_NMI: u8 = 2;
const VECTOR_UD: u8 = 6;
const R12: usize = 12;

// l: syscall; dec r8; jnz l; ud2
const USER_LOOP: &[u8] = &[0x0f, 0x05, 0x49, 0xff, 0xc8, 0x75, 0xf9, 0x0f, 0x0b];
// add rbx, 1; ud2
const USER_ONCE: &[u8] = &[0x48, 0x83, 0xc3, 0x01, 0x0f, 0x0b];

// swapgs; mov rax, cr3; mov cr3, rax; sti; add r10, 1; cli; swapgs; sysretq
const SWITCH_AND_SYSRET: &[u8] = &[
    0x0f, 0x01, 0xf8, 0x0f, 0x20, 0xd8, 0x0f, 0x22, 0xd8, 0xfb, 0x49, 0x83, 0xc2, 0x01, 0xfa, 0x0f,
    0x01, 0xf8, 0x48, 0x0f, 0x07,
];
// push 0x2b; push rdi; push r11; or qword ptr [rsp], 0x10000 (RF); push 0x23; push rcx;
// add r10, 1; iretq
const IRETQ_WITH_RF: &[u8] = &[
    0x6a, 0x2b, 0x57, 0x41, 0x53, 0x48, 0x81, 0x0c, 0x24, 0x00, 0x00, 0x01, 0x00, 0x6a, 0x23, 0x51,
    0x49, 0x83, 0xc2, 0x01, 0x48, 0xcf,
];
// invlpg [rsi]; mov r12, cr0; mov r13, cr2; mov r14, cr3; mov r15, cr4; add r10, 1; sysretq
const INVLPG_AND_READS: &[u8] = &[
    0x0f, 0x01, 0x3e, 0x41, 0x0f, 0x20, 0xc4, 0x41, 0x0f, 0x20, 0xd5, 0x41, 0x0f, 0x20, 0xde, 0x41,
    0x0f, 0x20, 0xe7, 0x49, 0x83, 0xc2, 0x01, 0x48, 0x0f, 0x07,
];
// add r10, 1; sysretq
const SYSRETQ: &[u8] = &[0x49, 0x83, 0xc2, 0x01, 0x48, 0x0f, 0x07];

fn rig(user: &[u8], kernel: &[u8], jit: bool) -> Option<Harness> {
    // mov al, 0xfe; out 0x64, al; hlt: a reset
    const RESET: &[u8] = &[0xb0, 0xfe, 0xe6, 0x64, HLT];
    const SUPERVISOR: u64 = PTE_P | PTE_W;
    let mut h = Harness::new(&[HLT]);
    if jit && !h.enable_jit() {
        return None;
    }
    let mut tables = PageTables::new(&mut h.cpu);
    for (linear, physical, flags) in [
        (USER_PAGE, USER_FRAME, PTE_PRESENT_WRITABLE_USER),
        (KERNEL_CODE, KERNEL_FRAME, SUPERVISOR),
        (HANDLER_CODE, HANDLER_FRAME, SUPERVISOR),
        (KERNEL_STACK - PAGE, STACK_FRAME, SUPERVISOR),
        (GDT_BASE, GDT_BASE, SUPERVISOR),
        (IDT_BASE, IDT_BASE, SUPERVISOR),
        (TSS_BASE, TSS_BASE, SUPERVISOR),
    ] {
        tables.map_4k(&mut h.cpu, linear, physical, flags);
    }
    install_idt(&mut h);
    install_tss(&mut h, [KERNEL_STACK, 0, 0], [0; 7]);
    set_gate(&mut h, VECTOR_UD, Gate::interrupt(UD_HANDLER));
    h.write(USER_FRAME + USER_OFFSET, user);
    h.write(KERNEL_FRAME, kernel);
    h.write(HANDLER_FRAME, RESET);
    h.write(HANDLER_FRAME + (UD_HANDLER - HANDLER_CODE), &[HLT]);
    h.cpu.efer |= EFER_SCE;
    h.cpu.star = STAR;
    h.cpu.lstar = KERNEL_CODE;
    h.cpu.cstar = KERNEL_CODE;
    h.cpu.sfmask = IF;
    Some(h)
}

fn enter_user(h: &mut Harness) {
    enter_user_mode(h);
    h.cpu.rip = USER_CODE;
    h.cpu.eflags = RESERVED_ONE | IF;
    h.cpu.gpr[RSP] = KERNEL_STACK;
    h.cpu.gpr[RDI] = KERNEL_STACK;
    h.cpu.gpr[RSI] = USER_CODE;
}

/// Enters the kernel half with IF clear and `rflags` for it to return with.
fn enter_kernel(h: &mut Harness, rflags: u64) {
    h.cpu.set_cpl(0);
    h.cpu.seg[crate::cpu::SEG_CS] = h.cpu.load_desc_seg(KERNEL_CS, true).unwrap();
    h.cpu.seg[crate::cpu::SEG_SS] = h.cpu.load_desc_seg(KERNEL_DS, true).unwrap();
    h.cpu.halted = false;
    h.cpu.rip = KERNEL_CODE;
    h.cpu.eflags = RESERVED_ONE;
    h.cpu.gpr = [0; 16];
    h.cpu.gpr[RSP] = KERNEL_STACK;
    h.cpu.gpr[RDI] = KERNEL_STACK;
    h.cpu.gpr[RCX] = USER_CODE;
    h.cpu.gpr[R11] = rflags;
}

/// Runs the user loop `iterations` times to its `ud2`; returns the steps the run loop took.
fn run_loop(h: &mut Harness, iterations: u64) -> u64 {
    enter_user(h);
    h.cpu.gpr[R8] = iterations;
    h.cpu.next_event = u64::MAX;
    for steps in 1.. {
        h.cpu.interrupt_shadow = false;
        h.cpu.icount += 1;
        if let Err(exception) = h.cpu.dispatch_step() {
            let (vector, _) = fault_of::<()>(Err(exception));
            assert_eq!(vector, VECTOR_UD, "{}", h.cpu.dump_regs());
            return steps;
        }
    }
    unreachable!()
}

#[test]
fn round_trips_through_the_kernel_stay_in_generated_code() {
    const ITERATIONS: u64 = 1000;
    // The first entry, and what the return to the first round's flags or the last `ud2` take.
    const FEW: u64 = 5;
    for kernel in [SYSRETQ, SWITCH_AND_SYSRET, IRETQ_WITH_RF, INVLPG_AND_READS] {
        // Direct blocks reach the kernel's half only through the slow path, and its stack is there.
        if kernel == IRETQ_WITH_RF && test_host_mmu_mode() == crate::HostMmuMode::On {
            continue;
        }
        let mut interpreted = rig(USER_LOOP, kernel, false).unwrap();
        let Some(mut jitted) = rig(USER_LOOP, kernel, true) else {
            return;
        };
        for h in [&mut interpreted, &mut jitted] {
            run_loop(h, 20);
        }
        let steps = run_loop(&mut jitted, ITERATIONS);
        run_loop(&mut interpreted, ITERATIONS);
        assert_eq!(jitted.snapshot(), interpreted.snapshot(), "{kernel:x?}");
        assert_eq!(jitted.cpu.gpr[R10], 20 + ITERATIONS);
        // A CR3 write or invlpg empties the TLB: each round trip then finds its pages again
        // through the run loop.
        let refills = if kernel == SWITCH_AND_SYSRET || kernel == INVLPG_AND_READS {
            2 * ITERATIONS
        } else {
            0
        };
        assert!(steps <= refills + FEW, "{steps} steps: {kernel:x?}");
    }
}

/// sysretl changes the mode blocks are compiled for, so the run loop has to pick the block.
#[test]
fn round_trips_from_compatibility_mode_match_the_interpreter() {
    // l: syscall; dec esi; jnz l; ud2
    const COMPAT_LOOP: &[u8] = &[0x0f, 0x05, 0x4e, 0x75, 0xfb, 0x0f, 0x0b];
    const LOW_PAGE: u64 = 0x3000_0000;
    const LOW_CODE: u64 = LOW_PAGE + USER_OFFSET;
    // add r10, 1; sysretl
    const SYSRETL: &[u8] = &[0x49, 0x83, 0xc2, 0x01, 0x0f, 0x07];
    let run = |jit| {
        let mut h = Harness::new(&[HLT]);
        if jit && !h.enable_jit() {
            return None;
        }
        // Before the page tables, which do not map the GDT.
        enter_user_mode(&mut h);
        let mut tables = PageTables::new(&mut h.cpu);
        let user = PTE_PRESENT_WRITABLE_USER;
        tables.map_4k(&mut h.cpu, LOW_PAGE, USER_FRAME, user);
        tables.map_4k(&mut h.cpu, KERNEL_CODE, KERNEL_FRAME, PTE_P | PTE_W);
        h.write(USER_FRAME + USER_OFFSET, COMPAT_LOOP);
        h.write(KERNEL_FRAME, SYSRETL);
        // Blocks of 64-bit code at the loop's second instruction, which is a `jnz` there: the way
        // back to compatibility mode must not find them.
        const ZF: u64 = 1 << 6;
        for _ in 0..3 {
            h.cpu.rip = LOW_CODE + 2;
            h.cpu.eflags = RESERVED_ONE | ZF;
            assert!(matches!(h.run(10), Stop::Fault { .. }));
        }
        h.cpu.set_cpl(0);
        h.cpu.seg[crate::cpu::SEG_CS].sel = KERNEL_CS;
        h.cpu.seg[crate::cpu::SEG_SS].sel = KERNEL_DS;
        h.cpu.efer |= EFER_SCE;
        h.cpu.star = STAR;
        h.cpu.cstar = KERNEL_CODE;
        h.cpu.eflags = RESERVED_ONE;
        h.cpu.rip = KERNEL_CODE;
        h.cpu.gpr[R11] = RESERVED_ONE;
        h.cpu.gpr[RCX] = LOW_CODE;
        h.cpu.gpr[RSI] = 200;
        let stop = h.run(1_000_000);
        assert!(
            matches!(
                stop,
                Stop::Fault {
                    vector: VECTOR_UD,
                    ..
                }
            ),
            "{stop:?}"
        );
        Some(h.snapshot())
    };
    let interpreted = run(false).unwrap();
    // The run starts on its way out of the kernel.
    assert_eq!(interpreted.gpr[R10], 201);
    if let Some(jitted) = run(true) {
        assert_eq!(jitted, interpreted);
    }
}

/// A call at one privilege level and the ret of its return address, from the same place on the
/// stack, at the other: the page the call ran in is not executable there, which a return-ring
/// landing (`Gen::return_landing`) does not look at. The rounds before the last link the landing.
#[test]
fn a_return_at_another_privilege_level_than_its_call_checks_the_page_again() {
    const ROUNDS: u64 = 5;
    const CR4_SMEP: u64 = 1 << 20;
    const VECTOR_PF: u8 = 14;
    // again: call f; add r10, 1; dec r8d; jnz again; ud2
    // f: cmp r8d, 1; jne out; lea rax, [rsp]; push 0x2b; push rax; push 2; push 0x23; push rcx;
    //    iretq; out: ret
    const KERNEL_CALLS: &[u8] = &[
        0xe8, 0x0b, 0x00, 0x00, 0x00, 0x49, 0x83, 0xc2, 0x01, 0x41, 0xff, 0xc8, 0x75, 0xf2, 0x0f,
        0x0b, 0x41, 0x83, 0xf8, 0x01, 0x75, 0x0e, 0x48, 0x8d, 0x04, 0x24, 0x6a, 0x2b, 0x50, 0x6a,
        0x02, 0x6a, 0x23, 0x51, 0x48, 0xcf, 0xc3,
    ];
    // The same with f: cmp r8d, 1; jne out; syscall; out: ret
    const USER_CALLS: &[u8] = &[
        0xe8, 0x0b, 0x00, 0x00, 0x00, 0x49, 0x83, 0xc2, 0x01, 0x41, 0xff, 0xc8, 0x75, 0xf2, 0x0f,
        0x0b, 0x41, 0x83, 0xf8, 0x01, 0x75, 0x02, 0x0f, 0x05, 0xc3,
    ];
    const RET: &[u8] = &[0xc3];
    const STACK: u64 = USER_PAGE + PAGE;
    let run = |calls_from_kernel: bool, jit| {
        let (user, kernel) = if calls_from_kernel {
            (RET, KERNEL_CALLS)
        } else {
            (USER_CALLS, RET)
        };
        let mut h = rig(user, kernel, jit)?;
        h.cpu.cr4 |= CR4_SMEP;
        h.cpu.flush_tlb();
        if calls_from_kernel {
            enter_kernel(&mut h, RESERVED_ONE);
        } else {
            enter_user(&mut h);
            h.cpu.gpr[R10] = 0;
        }
        h.cpu.gpr[RSP] = STACK;
        h.cpu.gpr[R8] = ROUNDS;
        let stop = h.run(1_000);
        assert!(
            matches!(
                stop,
                Stop::Fault {
                    vector: VECTOR_PF,
                    ..
                }
            ),
            "calls from the kernel: {calls_from_kernel}, jit {jit}: {stop:?}"
        );
        assert_eq!(h.cpu.gpr[R10], ROUNDS - 1);
        Some((stop, h.snapshot()))
    };
    for calls_from_kernel in [true, false] {
        let interpreted = run(calls_from_kernel, false).unwrap();
        if let Some(jitted) = run(calls_from_kernel, true) {
            assert_eq!(jitted, interpreted);
        }
    }
}

/// A call in 64-bit mode and the ret of its return address in compatibility mode: the
/// continuation is the same address and the same bytes, which mean something else there, and a
/// return-ring landing leads to the block compiled for 64-bit mode.
#[test]
fn a_return_in_another_mode_than_its_call_runs_the_code_of_that_mode() {
    // again: call f; inc rax (dec eax; inc eax in compatibility mode); dec ecx; jnz again; hlt
    // f: cmp ecx, 1; jne out; push COMPAT_CS; lea rdx, [rip + out]; push rdx; lretq; out: ret
    const CODE: &[u8] = &[
        0xe8, 0x08, 0x00, 0x00, 0x00, 0x48, 0xff, 0xc0, 0xff, 0xc9, 0x75, 0xf4, 0xf4, 0x83, 0xf9,
        0x01, 0x75, 0x0c, 0x6a, 0x58, 0x48, 0x8d, 0x15, 0x03, 0x00, 0x00, 0x00, 0x52, 0x48, 0xcb,
        0xc3,
    ];
    const ROUNDS: u64 = 5;
    // The return address goes to a multiple of 2 KiB: the ring counts 8-byte slots in one mode
    // and 4-byte ones in the other, and only there do both find the same entry.
    const STACK: u64 = STACK_TOP - 0x1000 + 8;
    let run = |jit| {
        let mut h = Harness::new(CODE);
        if jit && !h.enable_jit() {
            return None;
        }
        install_test_gdt(&mut h);
        h.cpu.gpr[RSP] = STACK;
        h.cpu.gpr[RAX] = 0;
        h.cpu.gpr[RCX] = ROUNDS;
        assert_eq!(h.run(1_000), Stop::Halted, "jit {jit}");
        assert_eq!(h.cpu.gpr[RAX], ROUNDS - 1, "jit {jit}");
        Some(h.snapshot())
    };
    let interpreted = run(false).unwrap();
    if let Some(jitted) = run(true) {
        assert_eq!(jitted, interpreted);
    }
}

/// A callee that changes MXCSR's exception masks returns through the ring to a landing compiled
/// for the old ones (`GUARDED_FLOAT_CODE_TAG`), linked by the rounds before. Code for unmasked
/// exceptions has to run after they are unmasked: the multiplication of a signaling NaN faults.
#[test]
fn a_return_from_a_callee_that_changed_the_exception_masks_runs_the_code_for_the_new_ones() {
    use crate::cpu::xsave::XCR0_SUPPORTED;
    const CR4_OSFXSR: u64 = 1 << 9;
    const CR4_OSXMMEXCPT: u64 = 1 << 10;
    const CR4_OSXSAVE: u64 = 1 << 18;
    const VECTOR_XM: u8 = 19;
    const MASKED: u32 = 0x1f80;
    const INVALID_UNMASKED: u32 = 0x1f00;
    const SIGNALING_NAN: u64 = 0x7ff0_0000_0000_0001;
    const ROUNDS: u64 = 12;
    /// The round whose callee changes the masks, counted down.
    const CHANGING_ROUND: u64 = 3;
    // mov ecx, 12; (an image to restore, with the new MXCSR in it)
    // again: call f; movapd xmm1, xmm4; mulsd xmm1, xmm5; movsd [rbx+32], xmm1; add r10, 1;
    //        dec ecx; jnz again; hlt
    // f: cmp ecx, 3; jne out; (load the new MXCSR); movsd xmm5, [rbx+16]; out: ret
    const CASES: [(&str, &[u8]); 3] = [
        (
            "ldmxcsr [rbx+4]",
            &[
                0xb9, 0x0c, 0x00, 0x00, 0x00, 0xe8, 0x16, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x28, 0xcc,
                0xf2, 0x0f, 0x59, 0xcd, 0xf2, 0x0f, 0x11, 0x4b, 0x20, 0x49, 0x83, 0xc2, 0x01, 0xff,
                0xc9, 0x75, 0xe6, 0xf4, 0x83, 0xf9, 0x03, 0x75, 0x09, 0x0f, 0xae, 0x53, 0x04, 0xf2,
                0x0f, 0x10, 0x6b, 0x10, 0xc3,
            ],
        ),
        (
            "fxrstor [rbx+64]",
            &[
                0xb9, 0x0c, 0x00, 0x00, 0x00, 0x0f, 0xae, 0x43, 0x40, 0x8b, 0x43, 0x04, 0x89, 0x43,
                0x58, 0xe8, 0x16, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x28, 0xcc, 0xf2, 0x0f, 0x59, 0xcd,
                0xf2, 0x0f, 0x11, 0x4b, 0x20, 0x49, 0x83, 0xc2, 0x01, 0xff, 0xc9, 0x75, 0xe6, 0xf4,
                0x83, 0xf9, 0x03, 0x75, 0x09, 0x0f, 0xae, 0x4b, 0x40, 0xf2, 0x0f, 0x10, 0x6b, 0x10,
                0xc3,
            ],
        ),
        (
            "xrstor [rbx+64]",
            &[
                0xb9, 0x0c, 0x00, 0x00, 0x00, 0xb8, 0x02, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x0f, 0xae,
                0x63, 0x40, 0x8b, 0x7b, 0x04, 0x89, 0x7b, 0x58, 0xe8, 0x16, 0x00, 0x00, 0x00, 0x66,
                0x0f, 0x28, 0xcc, 0xf2, 0x0f, 0x59, 0xcd, 0xf2, 0x0f, 0x11, 0x4b, 0x20, 0x49, 0x83,
                0xc2, 0x01, 0xff, 0xc9, 0x75, 0xe6, 0xf4, 0x83, 0xf9, 0x03, 0x75, 0x09, 0x0f, 0xae,
                0x6b, 0x40, 0xf2, 0x0f, 0x10, 0x6b, 0x10, 0xc3,
            ],
        ),
    ];
    for (name, code) in CASES {
        for (before, after) in [(MASKED, INVALID_UNMASKED), (INVALID_UNMASKED, MASKED)] {
            let run = |jit| {
                let mut h = Harness::new(code);
                if jit && !h.enable_jit() {
                    return None;
                }
                h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
                h.cpu.xcr0 = XCR0_SUPPORTED;
                h.cpu.mxcsr = before;
                h.cpu.gpr[RBX] = SCRATCH;
                h.cpu.gpr[R10] = 0;
                h.cpu.xmm[4] = (1f64 / 3.0).to_bits() as u128;
                h.cpu.xmm[5] = 3.1f64.to_bits() as u128;
                h.write_u64(SCRATCH, (after as u64) << 32);
                h.write_u64(SCRATCH + 16, SIGNALING_NAN);
                let stop = h.run(10_000);
                Some((stop, h.snapshot()))
            };
            let case = format!("{name}, mxcsr {before:#x} then {after:#x}");
            let interpreted = run(false).unwrap();
            if after == MASKED {
                assert_eq!(interpreted.0, Stop::Halted, "{case}");
            } else {
                assert!(
                    matches!(
                        interpreted.0,
                        Stop::Fault {
                            vector: VECTOR_XM,
                            ..
                        }
                    ),
                    "{case}: {:?}",
                    interpreted.0
                );
                assert_eq!(interpreted.1.gpr[R10], ROUNDS - CHANGING_ROUND, "{case}");
            }
            if let Some(jitted) = run(true) {
                assert_eq!(jitted, interpreted, "{case}");
            }
        }
    }
}

/// Makes the 8259 master deliver IRQ 1 at `IRQ_VECTOR`, and raises it.
const IRQ_VECTOR: u8 = 0x21;

fn raise_irq(h: &mut Harness) {
    const COMMAND: u16 = 0x20;
    const DATA: u16 = 0x21;
    const ICW1_INIT_WITH_ICW4: u32 = 0x11;
    const ICW3_SLAVE_ON_IRQ2: u32 = 4;
    const ICW4_8086: u32 = 1;
    let vector_base = (IRQ_VECTOR & !7) as u32;
    h.cpu.dev.io_out(COMMAND, 1, ICW1_INIT_WITH_ICW4, 0);
    for word in [vector_base, ICW3_SLAVE_ON_IRQ2, ICW4_8086] {
        h.cpu.dev.io_out(DATA, 1, word, 0);
    }
    h.cpu.dev.pic.raise(1);
}

fn raise_nmi(h: &mut Harness) {
    use crate::dev::apic::{DELIVERY_NMI, Interrupt};
    h.cpu.dev.lapic_of(0).accept_addressed(&Interrupt {
        vector: 0,
        delivery_mode: DELIVERY_NMI,
        logical: false,
        level_triggered: false,
        destination: 0,
    });
}

/// What is waiting when an instruction lets it in.
#[derive(Clone, Copy)]
enum Waiting {
    Irq,
    Nmi,
}

/// The guest is at `KERNEL_CODE` with IF clear (and NMIs blocked for an NMI) when the event
/// arrives. The handler must find it interrupted at `resumes_at`.
#[track_caller]
fn assert_taken_at(kernel: &[u8], rflags: u64, waiting: Waiting, resumes_at: u64) {
    for jit in [false, true] {
        let Some(mut h) = rig(USER_ONCE, kernel, jit) else {
            return;
        };
        for vector in [IRQ_VECTOR, VECTOR_NMI] {
            set_gate(&mut h, vector, Gate::interrupt(EXPECTED_HANDLER));
        }
        for _ in 0..3 {
            enter_kernel(&mut h, rflags);
            let reason = h.cpu.run();
            assert!(
                matches!(reason, crate::ExitReason::Shutdown),
                "warm-up: {reason:?}"
            );
        }
        enter_kernel(&mut h, rflags);
        match waiting {
            Waiting::Irq => raise_irq(&mut h),
            Waiting::Nmi => {
                h.cpu.nmi_blocked = true;
                raise_nmi(&mut h);
            }
        }
        let reason = h.cpu.run();
        assert!(
            matches!(reason, crate::ExitReason::Reset),
            "jit {jit}: never taken, {reason:?}"
        );
        assert_eq!(h.cpu.gpr[RBX], 0, "jit {jit}: user code ran first");
        let stack = STACK_FRAME + h.cpu.gpr[RSP] - (KERNEL_STACK - PAGE);
        assert_eq!(read_frame(&h, stack, false).rip, resumes_at, "jit {jit}");
    }
}

/// `assert_taken_at` for code that never gets hot, which the WebAssembly backend interprets a
/// block at a time (`Cpu::step_cold_block`).
#[cfg(target_arch = "wasm32")]
#[test]
fn a_waiting_interrupt_is_taken_one_instruction_after_sti_in_a_cold_block() {
    // sti; nop; nop; cli; ud2
    let mut h = rig(USER_ONCE, &[0xfb, 0x90, 0x90, 0xfa, 0x0f, 0x0b], true).unwrap();
    let jit = h.cpu.jit.as_ref().unwrap();
    jit.set_compile_threshold(u32::MAX);
    set_gate(&mut h, IRQ_VECTOR, Gate::interrupt(EXPECTED_HANDLER));
    enter_kernel(&mut h, RESERVED_ONE);
    raise_irq(&mut h);
    let reason = h.cpu.run();
    assert!(
        matches!(reason, crate::ExitReason::Reset),
        "never taken, {reason:?}"
    );
    let stack = STACK_FRAME + h.cpu.gpr[RSP] - (KERNEL_STACK - PAGE);
    assert_eq!(read_frame(&h, stack, false).rip, KERNEL_CODE + 2);
}

#[test]
fn a_waiting_interrupt_is_taken_when_sysret_or_iretq_sets_if() {
    let rflags = RESERVED_ONE | IF;
    for kernel in [SYSRETQ, IRETQ_WITH_RF] {
        assert_taken_at(kernel, rflags, Waiting::Irq, USER_CODE);
    }
}

#[test]
fn a_waiting_nmi_is_taken_when_iretq_unblocks_it() {
    assert_taken_at(IRETQ_WITH_RF, RESERVED_ONE, Waiting::Nmi, USER_CODE);
}

#[test]
fn a_waiting_interrupt_is_taken_one_instruction_after_sti() {
    // sti; add r10, 1; add r12, 1; ud2
    const STI_THEN_ADDS: &[u8] = &[
        0xfb, 0x49, 0x83, 0xc2, 0x01, 0x49, 0x83, 0xc4, 0x01, 0x0f, 0x0b,
    ];
    let after_the_shadow = KERNEL_CODE + 5;
    assert_taken_at(STI_THEN_ADDS, RESERVED_ONE, Waiting::Irq, after_the_shadow);
    // The same with sti as its block's last instruction: the one in its shadow is in the next.
    let leading_nops = super::blocks::MAX_INSNS - 1;
    let code = [&vec![0x90; leading_nops][..], STI_THEN_ADDS].concat();
    assert_taken_at(
        &code,
        RESERVED_ONE,
        Waiting::Irq,
        after_the_shadow + leading_nops as u64,
    );
}

/// An interrupt that arrives after `sti` closed its block must not be taken before the
/// instruction in the shadow: `sti; hlt` would sleep through the wakeup it waits for.
#[test]
fn sti_at_the_end_of_a_block_leaves_the_shadow_open() {
    let leading_nops = super::blocks::MAX_INSNS - 1;
    // sti; hlt
    let code = [&vec![0x90; leading_nops][..], &[0xfb, HLT]].concat();
    let mut h = Harness::new(&code);
    if !h.enable_jit() {
        return;
    }
    h.cpu.eflags = RESERVED_ONE;
    h.cpu.next_event = u64::MAX;
    h.cpu.icount += 1;
    h.cpu.dispatch_step().unwrap();
    assert_eq!(h.cpu.rip, CODE_BASE + leading_nops as u64 + 1);
    assert!(h.cpu.interrupt_shadow);
    assert!(!h.cpu.halted);
}

/// The same when the event deadline passes at the `sti`: the events it is there for include the
/// timer interrupt the shadow holds back.
#[test]
fn a_deadline_passed_at_sti_does_not_close_the_shadow() {
    // nop; sti; hlt
    let code = [0x90, 0xfb, HLT];
    let shadowed = CODE_BASE + 2;
    for instructions_left in 0..=code.len() as u64 {
        let mut h = Harness::new(&code);
        if !h.enable_jit() {
            return;
        }
        h.cpu.eflags = RESERVED_ONE;
        h.cpu.next_event = h.cpu.icount + instructions_left;
        h.cpu.icount += 1;
        h.cpu.dispatch_step().unwrap();
        assert!(
            h.cpu.halted || h.cpu.rip == shadowed && h.cpu.interrupt_shadow,
            "{instructions_left} left: stopped at {:#x}, shadow {}",
            h.cpu.rip,
            h.cpu.interrupt_shadow
        );
    }
}

#[test]
fn a_trap_flag_loaded_on_the_way_out_traps_after_one_instruction() {
    // sysretq with TF traps before the first user instruction, iretq after it.
    for (kernel, user_instructions) in [(SYSRETQ, 0), (IRETQ_WITH_RF, 1)] {
        for jit in [false, true] {
            let Some(mut h) = rig(USER_ONCE, kernel, jit) else {
                return;
            };
            for _ in 0..3 {
                enter_kernel(&mut h, RESERVED_ONE);
                h.run(1000);
            }
            enter_kernel(&mut h, RESERVED_ONE | TF);
            let stop = h.run(1000);
            assert!(
                matches!(
                    stop,
                    Stop::Fault {
                        vector: VECTOR_DB,
                        ..
                    }
                ),
                "jit {jit}: {stop:?}"
            );
            assert_eq!(h.cpu.gpr[RBX], user_instructions, "jit {jit}");
        }
    }
}

/// RF is gone after iretq's target ran, but an iretq the run stops right behind still shows it:
/// an interrupt taken there would push it.
#[test]
fn resume_flag_survives_an_iretq_the_deadline_stops_at() {
    const RF: u64 = 1 << 16;
    let kernel_instructions = 8;
    for jit in [false, true] {
        let Some(mut h) = rig(USER_ONCE, IRETQ_WITH_RF, jit) else {
            return;
        };
        for _ in 0..3 {
            enter_kernel(&mut h, RESERVED_ONE);
            h.run(1000);
        }
        enter_kernel(&mut h, RESERVED_ONE);
        assert_eq!(h.run(kernel_instructions), Stop::Limit);
        assert_eq!(h.cpu.rip, USER_CODE, "jit {jit}");
        assert_eq!(h.cpu.eflags & RF, RF, "jit {jit}");
        assert_eq!(h.cpu.gpr[R12], 0);
    }
}

mod task_priority {
    use super::*;
    use crate::dev::apic::{DELIVERY_FIXED, Interrupt, Lapic};
    use crate::snapshot::{MemorySnapshot, Reader, Snapshot as _, Writer};

    const REG_TPR: u32 = 0x80;
    const REG_SPURIOUS: u32 = 0xf0;
    const APIC_SOFTWARE_ENABLE: u32 = 1 << 8;
    const MSR_APIC_BASE: u32 = 0x1b;
    const MSR_X2APIC_TPR: u32 = 0x808;
    const APIC_BASE_X2APIC: u64 = 1 << 10;
    const APIC_BASE_ENABLE: u64 = 1 << 11;
    const APIC_TPR_ADDRESS: u64 = 0xfee0_0000 + REG_TPR as u64;

    // mov rbx, cr8; hlt
    const READ: &[u8] = &[0x44, 0x0f, 0x20, 0xc3, HLT];

    fn enabled_apic(h: &mut Harness) {
        h.cpu
            .dev
            .lapic_mut()
            .write_register(REG_SPURIOUS, APIC_SOFTWARE_ENABLE | 0xff, 0)
            .unwrap();
    }

    /// What `mov rbx, cr8` reads now.
    fn cr8(h: &mut Harness) -> u64 {
        h.cpu.halted = false;
        h.cpu.rip = CODE_BASE;
        h.cpu.gpr[RBX] = u64::MAX;
        assert_eq!(h.run(10), Stop::Halted);
        h.cpu.gpr[RBX]
    }

    #[test]
    fn cr8_reads_what_every_writer_of_the_register_left() {
        for jit in [false, true] {
            let mut h = Harness::new(READ);
            if jit && !h.enable_jit() {
                return;
            }
            enabled_apic(&mut h);
            assert_eq!(cr8(&mut h), 0);
            // The APIC page.
            h.cpu.write(APIC_TPR_ADDRESS, 4, 0x75).unwrap();
            assert_eq!(cr8(&mut h), 7);
            // The x2APIC MSR.
            let base = h.cpu.rdmsr(MSR_APIC_BASE).unwrap();
            h.cpu.wrmsr(MSR_APIC_BASE, base | APIC_BASE_X2APIC).unwrap();
            h.cpu.wrmsr(MSR_X2APIC_TPR, 0x93).unwrap();
            assert_eq!(cr8(&mut h), 9);
            // An INIT, and turning the APIC off, reset it.
            h.cpu.dev.lapic_mut().init_reset();
            assert_eq!(cr8(&mut h), 0);
            h.cpu.wrmsr(MSR_X2APIC_TPR, 0xa0).unwrap();
            h.cpu
                .wrmsr(MSR_APIC_BASE, base & !APIC_BASE_ENABLE)
                .unwrap();
            assert_eq!(cr8(&mut h), 0);
            h.cpu.wrmsr(MSR_APIC_BASE, base).unwrap();
            // And it is still the register the APIC compares with.
            h.cpu.task_priority.set(0xb0);
            assert_eq!(h.cpu.dev.lapic().tpr(), 0xb0);
        }
    }

    #[test]
    fn a_restored_task_priority_reaches_cr8() {
        let mut h = Harness::new(READ);
        h.enable_jit();
        // `Devices` saves its local APICs as a list and loads them in place.
        let mut saved = vec![Lapic::new(0)];
        saved[0].set_tpr(0x60);
        let mut sink = MemorySnapshot::default();
        let mut writer = Writer::new(&mut sink);
        saved.save(&mut writer).unwrap();
        writer.finish().unwrap();
        let mut lapics = vec![Lapic::new(0)];
        core::mem::swap(h.cpu.dev.lapic_mut(), &mut lapics[0]);
        let mut source = MemorySnapshot::new(sink.bytes);
        lapics.load(&mut Reader::new(&mut source)).unwrap();
        core::mem::swap(h.cpu.dev.lapic_mut(), &mut lapics[0]);
        assert_eq!(cr8(&mut h), 6);
        assert_eq!(h.cpu.dev.lapic().tpr(), 0x60);
    }

    #[test]
    fn moves_to_cr8_check_reserved_bits_and_the_privilege_level() {
        // mov cr8, rax; hlt
        const WRITE: &[u8] = &[0x44, 0x0f, 0x22, 0xc0, HLT];
        const VECTOR_GP: u8 = 13;
        for jit in [false, true] {
            for (value, tpr) in [
                (0, Some(0)),
                (3, Some(0x30)),
                (15, Some(0xf0)),
                (16, None),
                (1 << 63, None),
            ] {
                let mut h = Harness::new(WRITE);
                if jit && !h.enable_jit() {
                    return;
                }
                // Reads as CR8 = 3; writing 3 clears the low bits.
                h.cpu.task_priority.set(0x35);
                h.cpu.gpr[RAX] = value;
                let stop = h.run(10);
                match tpr {
                    Some(tpr) => {
                        assert_eq!(stop, Stop::Halted);
                        assert_eq!(h.cpu.task_priority.get(), tpr, "jit {jit} cr8 {value}");
                    }
                    None => {
                        assert!(
                            matches!(
                                stop,
                                Stop::Fault {
                                    vector: VECTOR_GP,
                                    ..
                                }
                            ),
                            "{stop:?}"
                        );
                        assert_eq!(h.cpu.task_priority.get(), 0x35);
                    }
                }
            }
        }
    }

    /// Raising the priority over a waiting interrupt holds it back; lowering it again ends the
    /// block, so the interrupt is taken right behind the move.
    #[test]
    fn a_waiting_interrupt_follows_the_task_priority() {
        // mov cr8, rax; sti; add r10, 1; mov r12, cr8; mov cr8, rcx; add r13, 1; ud2
        const KERNEL: &[u8] = &[
            0x44, 0x0f, 0x22, 0xc0, 0xfb, 0x49, 0x83, 0xc2, 0x01, 0x45, 0x0f, 0x20, 0xc4, 0x44,
            0x0f, 0x22, 0xc1, 0x49, 0x83, 0xc5, 0x01, 0x0f, 0x0b,
        ];
        const BEHIND_THE_LOWERING: u64 = KERNEL_CODE + 17;
        const VECTOR: u8 = 0x51;
        const R13: usize = 13;
        for jit in [false, true] {
            let Some(mut h) = rig(&[HLT], KERNEL, jit) else {
                return;
            };
            enabled_apic(&mut h);
            set_gate(&mut h, VECTOR, Gate::interrupt(EXPECTED_HANDLER));
            let enter = |h: &mut Harness| {
                enter_kernel(h, 0);
                h.cpu.gpr[RAX] = 9;
                h.cpu.gpr[RCX] = 0;
            };
            for _ in 0..3 {
                enter(&mut h);
                let reason = h.cpu.run();
                assert!(matches!(reason, crate::ExitReason::Shutdown), "{reason:?}");
            }
            enter(&mut h);
            h.cpu.dev.lapic_mut().accept_addressed(&Interrupt {
                vector: VECTOR,
                delivery_mode: DELIVERY_FIXED,
                logical: false,
                level_triggered: false,
                destination: 0,
            });
            let reason = h.cpu.run();
            assert!(
                matches!(reason, crate::ExitReason::Reset),
                "jit {jit}: {reason:?}"
            );
            assert_eq!(h.cpu.gpr[R12], 9, "jit {jit}");
            assert_eq!(h.cpu.gpr[R13], 0, "jit {jit}");
            let stack = STACK_FRAME + h.cpu.gpr[RSP] - (KERNEL_STACK - PAGE);
            assert_eq!(
                read_frame(&h, stack, false).rip,
                BEHIND_THE_LOWERING,
                "jit {jit}"
            );
        }
    }

    #[test]
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn raising_and_reading_cr8_run_without_the_interpreter() {
        // mov ecx, 100; l: mov cr8, rax; mov rbx, cr8; dec ecx; jnz l; hlt
        const LOOP: &[u8] = &[
            0xb9, 0x64, 0x00, 0x00, 0x00, 0x44, 0x0f, 0x22, 0xc0, 0x44, 0x0f, 0x20, 0xc3, 0xff,
            0xc9, 0x75, 0xf4, HLT,
        ];
        // The VM does not map the task priority, so direct blocks leave CR8 to the interpreter.
        if test_host_mmu_mode() == crate::HostMmuMode::On {
            return;
        }
        let mut h = Harness::new(LOOP);
        if !h.enable_jit() {
            return;
        }
        h.cpu.gpr[RAX] = 5;
        h.cpu.helper_histogram = Some(Default::default());
        assert_eq!(h.run(10_000), Stop::Halted);
        assert_eq!(h.cpu.gpr[RBX], 5);
        let histogram = h.cpu.helper_histogram.as_ref().unwrap();
        for instruction in [[0x44, 0x0f, 0x22, 0xc0], [0x44, 0x0f, 0x20, 0xc3]] {
            let key = crate::cpu::decode::decode(&instruction)
                .unwrap()
                .histogram_key();
            assert_eq!(histogram.get(&key), None, "{instruction:x?}");
        }
    }
}
