//! Tests of the VM itself. They need a hypervisor, and are skipped without one unless
//! `UEMULATOR_TEST_REQUIRE_HOST_MMU=1` says that there must be one; `hack/host-mmu/kvm-rig.sh`
//! runs them on a Linux host that has none.

use super::*;

std::thread_local! {
    /// The VM of a `Cpu` that is gone, for this thread's next. A differential test makes hundreds
    /// of vCPUs one after the other, and a VM takes longer than most of what they run.
    static USED: core::cell::RefCell<Option<Box<HostMmu>>> = const { core::cell::RefCell::new(None) };
}

/// `Box<HostMmu>`, but its VM is kept for the next one on this thread. `None` only while it drops.
pub(crate) struct VcpuVm(Option<Box<HostMmu>>);

impl VcpuVm {
    pub fn used() -> Option<VcpuVm> {
        let vm = USED.with(|used| used.borrow_mut().take())?;
        Some(VcpuVm(Some(vm)))
    }
}

impl From<HostMmu> for VcpuVm {
    fn from(vm: HostMmu) -> VcpuVm {
        VcpuVm(Some(Box::new(vm)))
    }
}

impl core::ops::Deref for VcpuVm {
    type Target = HostMmu;

    fn deref(&self) -> &HostMmu {
        self.0.as_ref().unwrap()
    }
}

impl core::ops::DerefMut for VcpuVm {
    fn deref_mut(&mut self) -> &mut HostMmu {
        self.0.as_mut().unwrap()
    }
}

impl Drop for VcpuVm {
    fn drop(&mut self) {
        let mut vm = self.0.take().unwrap();
        // After a panic it may be in the middle of a run.
        if vm.platform.is_none() || std::thread::panicking() {
            return;
        }
        vm.tables.clear_guest();
        // The memory of the `Cpu` it belonged to goes away.
        if vm.set_regions(&[]).is_ok() {
            vm.take_counts();
            // The thread may be ending, and its variables with it.
            let _ = USED.try_with(|used| *used.borrow_mut() = Some(vm));
        }
    }
}

/// A VM for a test, or `None` after saying why not.
pub(crate) fn vm_or_skip() -> Option<HostMmu> {
    match HostMmu::new() {
        Ok(vm) => Some(vm),
        Err(Unavailable(why)) => {
            crate::testkit::missing_host_mmu(&why);
            eprintln!("skipped, no host MMU: {why}");
            None
        }
    }
}

#[test]
fn a_new_vm_passes_its_self_test() {
    let Some(mut vm) = vm_or_skip() else { return };
    assert_eq!(vm.take_counts(), Counts::default());
    // And another beside it, whose memory and descriptors are its own.
    let other = HostMmu::new();
    if cfg!(target_os = "macos") {
        // Not on the same thread.
        assert!(other.is_err());
        drop(vm);
        assert!(vm_or_skip().is_some());
        return;
    }
    drop(vm);
    let mut other = other.unwrap_or_else(|why| panic!("{why:?}"));
    other.enter(0, [0; 4]);
    // Nothing is mapped at 0: a fetch that fails, which no site expects.
    let Ok(Ring::Fault(fault)) = other.next_ring() else {
        panic!("no fault");
    };
    assert!(!fault.is_access && fault.pc == 0, "{fault:x?}");
}

#[test]
fn the_same_fault_again_and_again_takes_the_slow_path() {
    let Some(mut vm) = vm_or_skip() else { return };
    let fault = Fault {
        pc: 1,
        address: Some(2),
        write: false,
        is_access: true,
    };
    let retries = (0..100).take_while(|_| vm.may_retry(&fault)).count();
    assert_eq!(retries, REPEATED_FAULTS as usize);
    let elsewhere = Fault { pc: 3, ..fault };
    assert!(vm.may_retry(&elsewhere) && vm.may_retry(&fault));
}

#[cfg(target_arch = "x86_64")]
mod x64 {
    use super::*;
    // `x64` has one too.
    use crate::jit::host_mmu::Fault;
    use crate::jit::x64::*;

    const PAGE: usize = PAGE_BYTES as usize;

    fn put_code(memory: &Memory, a: &Asm) {
        assert!(a.code.len() <= PAGE);
        // SAFETY: a page at least, which nothing runs yet.
        unsafe {
            memory
                .base()
                .copy_from_nonoverlapping(a.code.as_ptr(), a.code.len())
        };
    }

    #[test]
    fn regions_are_mapped_moved_and_forgotten() {
        let Some(mut vm) = vm_or_skip() else { return };
        let code = Memory::new(PAGE);
        let (first, second) = (Memory::new(3 * PAGE), Memory::new(3 * PAGE));
        let mut a = Asm::new(biased(code.base() as u64));
        let load = a.here();
        a.ld(RAX, mem(ARGS[0], 0));
        let done = a.here();
        a.ret();
        let store = a.here();
        a.st(mem(ARGS[0], 0), ARGS[1], 8);
        a.ret();
        put_code(&code, &a);
        let word = PAGE as u64 + 8;
        let (place, moved) = (first.base() as u64 + word, second.base() as u64 + word);
        // SAFETY: within the two, which are this test's.
        unsafe {
            (place as *mut u64).write(1);
            (moved as *mut u64).write(2);
        }
        let run = |vm: &mut HostMmu, function: u64, address: u64, value: u64| {
            vm.enter(function, [address, value, 0, 0]);
            vm.next_ring().expect("the VM runs")
        };
        // Neither of the two starts or ends with a page, and they share one.
        let regions = |memory: &Memory| {
            let host = memory.base() as u64;
            [
                (HostMemory::Code, code.base() as u64, PAGE as u64),
                (HostMemory::Cpu, host + 100, PAGE as u64),
                (HostMemory::Tlb, host + PAGE as u64 + 200, PAGE as u64),
            ]
        };
        vm.set_regions(&regions(&first)).unwrap();
        let ring = run(&mut vm, load, biased(place), 0);
        assert!(matches!(ring, Ring::Idle(1)));
        let ring = run(&mut vm, store, biased(place), 77);
        assert!(matches!(ring, Ring::Idle(_)));
        // SAFETY: as above.
        assert_eq!(unsafe { (place as *const u64).read_volatile() }, 77);

        let Ring::Fault(fault) = run(&mut vm, store, load, 0) else {
            panic!("wrote code");
        };
        assert_eq!((fault.address, fault.write), (Some(load), true));
        vm.finish_fault(&fault, Some(done));
        assert!(matches!(vm.next_ring(), Ok(Ring::Idle(_))));

        vm.set_regions(&regions(&second)).unwrap();
        let ring = run(&mut vm, load, biased(moved), 0);
        assert!(matches!(ring, Ring::Idle(2)));
        let ring = run(&mut vm, load, biased(place), 0);
        assert!(
            matches!(ring, Ring::Fault(fault) if fault.address == Some(biased(place))),
            "the old memory is still there"
        );
    }

    /// A fault changes no register at all, and a call only rax (and the flags).
    #[test]
    fn faults_and_calls_keep_every_register() {
        extern "C" fn add_first_and_fourth(first: u64, _: u64, _: u64, fourth: u64) -> u64 {
            first + fourth
        }
        /// All but rsp.
        const KEPT: [u8; 15] = [
            RAX, RCX, RDX, RBX, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15,
        ];
        const LINEAR: u64 = 1 << 30;
        const VECTOR: u8 = 7;
        let Some(mut vm) = vm_or_skip() else { return };
        let (code, data) = (Memory::new(PAGE), Memory::new(PAGE));
        let value = |register: u8| 0x0101_0101_0101_0101 * (register as u64 + 1);
        let mut a = Asm::new(biased(code.base() as u64));
        let function = a.here();
        let wrong = a.label();
        let set = |a: &mut Asm| {
            for register in KEPT {
                a.mov_imm(register, value(register));
            }
        };
        let check_all_but_rax = |a: &mut Asm| {
            for register in KEPT.into_iter().filter(|&register| register != RAX) {
                a.mov_imm(RAX, value(register));
                a.alu_rr(CMP, RAX, register, true);
                a.jcc(NE, wrong);
            }
            a.movq_gpr_xmm(RAX, VECTOR);
            a.alu_rr(CMP, RAX, RCX, true);
            a.jcc(NE, wrong);
        };
        // The trampoline's job: this function is called and returns.
        set(&mut a);
        a.movq_xmm_gpr(VECTOR, RCX);
        a.mov_imm(RAX, LINEAR);
        a.set_carry(true);
        let access = a.here();
        a.ld(RAX, mem(RAX, 0));
        a.jcc(AE, wrong);
        check_all_but_rax(&mut a);
        a.mov_imm(RAX, add_first_and_fourth as *const () as u64);
        emit_call(&mut a);
        a.push(RAX);
        check_all_but_rax(&mut a);
        a.pop(RAX);
        a.ret();
        a.bind(wrong);
        a.mov_imm(RAX, 0);
        // The push may be in the way of the return address: stop here instead, visibly.
        a.ld(RAX, mem(RAX, 0));
        a.finish();
        put_code(&code, &a);
        vm.set_regions(&[
            (HostMemory::Code, code.base() as u64, PAGE as u64),
            (HostMemory::Ram, data.base() as u64, PAGE as u64),
        ])
        .unwrap();
        vm.enter(function, [0; 4]);
        let Ok(Ring::Fault(fault)) = vm.next_ring() else {
            panic!("no fault");
        };
        assert_eq!((fault.pc, fault.address), (access, Some(LINEAR)));
        let physical = vm.ram_physical();
        vm.tables.map_guest(LINEAR, physical, false);
        vm.finish_fault(&fault, None);
        let Ok(Ring::Call(call)) = vm.next_ring() else {
            panic!("a register changed: {}", vm.describe());
        };
        assert_eq!(call.arguments, ARGS.map(value));
        // A helper that flushes the guest's TLB: the flush goes through the call's own registers.
        vm.tables.clear_guest();
        // SAFETY: the function above.
        let result = unsafe { call.call() };
        vm.finish_call(result);
        let Ok(Ring::Idle(result)) = vm.next_ring() else {
            panic!("a register changed: {}", vm.describe());
        };
        assert_eq!(result, value(ARGS[0]) + value(ARGS[3]));
    }

    /// Through every base register, as the two that imply SS raise another exception.
    #[test]
    fn an_address_that_is_not_canonical_faults_without_one() {
        let Some(mut vm) = vm_or_skip() else { return };
        let code = Memory::new(PAGE);
        let mut a = Asm::new(biased(code.base() as u64));
        for base in [RAX, RBP] {
            let function = a.here();
            a.push(RBP);
            a.mov_rr(base, ARGS[0], true);
            let access = a.here();
            a.ld(RAX, mem(base, 0));
            let done = a.here();
            a.pop(RBP);
            a.ret();
            put_code(&code, &a);
            vm.set_regions(&[(HostMemory::Code, code.base() as u64, PAGE as u64)])
                .unwrap();
            vm.enter(function, [1 << 62, 0, 0, 0]);
            let Ok(Ring::Fault(fault)) = vm.next_ring() else {
                panic!("no fault");
            };
            let expected = Fault {
                pc: access,
                address: None,
                write: false,
                is_access: true,
            };
            assert_eq!(fault, expected);
            vm.finish_fault(&fault, Some(done));
            assert!(matches!(vm.next_ring(), Ok(Ring::Idle(_))));
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod a64 {
    use super::*;
    use crate::jit::a64::*;
    use crate::jit::emit::host_has_lse;

    const PAGE: usize = PAGE_BYTES as usize;
    const LINEAR: u64 = 1 << 30;

    /// A VM, a page of code and one of data that is its guest physical memory.
    struct Bench {
        vm: HostMmu,
        code: Memory,
        data: Memory,
    }

    impl Bench {
        fn new() -> Option<Bench> {
            let (code, data) = (Memory::new(PAGE), Memory::new(PAGE));
            Some(Bench {
                vm: vm_or_skip()?,
                code,
                data,
            })
        }

        fn asm(&self) -> Asm {
            Asm::new(biased(self.code.base() as u64))
        }

        fn install(&mut self, mut a: Asm) {
            a.finish();
            let bytes = size_of_val(a.code.as_slice());
            assert!(bytes <= PAGE);
            // SAFETY: a page, which the VM does not run while this does.
            unsafe {
                self.code
                    .base()
                    .cast::<u32>()
                    .copy_from_nonoverlapping(a.code.as_ptr(), a.code.len());
                crate::sys::flush_code(self.code.base(), bytes);
            }
            self.vm
                .set_regions(&[
                    (HostMemory::Code, self.code.base() as u64, PAGE as u64),
                    (HostMemory::Ram, self.data.base() as u64, PAGE as u64),
                ])
                .unwrap();
        }

        fn word(&self) -> u64 {
            // SAFETY: a page, which the VM does not write while this runs.
            unsafe { self.data.base().cast::<u64>().read_volatile() }
        }

        fn set_word(&self, value: u64) {
            // SAFETY: as above.
            unsafe { self.data.base().cast::<u64>().write_volatile(value) }
        }

        /// Runs `function`, which has nothing but accesses to `LINEAR`'s page, mapping it as each
        /// fault asks. Returns the result and which faults were writes.
        fn run_mapping(&mut self, function: u64) -> (u64, Vec<bool>) {
            let mut faults = Vec::new();
            self.vm.enter(function, [LINEAR, 0, 0, 0]);
            loop {
                match self.vm.next_ring().expect("the VM runs") {
                    Ring::Idle(result) => return (result, faults),
                    Ring::Call(_) => panic!("called"),
                    Ring::Fault(fault) => {
                        assert_eq!(fault.address, Some(LINEAR), "{}", self.vm.describe());
                        faults.push(fault.write);
                        assert!(faults.len() < 10, "faults for ever");
                        let physical = self.vm.ram_physical();
                        self.vm.tables.map_guest(LINEAR, physical, fault.write);
                        self.vm.finish_fault(&fault, None);
                    }
                }
            }
        }
    }

    /// A fault changes no register and no flag, and a call only x0, x16 and x17, also when each
    /// drops the TLB on the way.
    #[test]
    fn faults_and_calls_keep_every_register() {
        extern "C" fn add_first_and_fourth(first: u64, _: u64, _: u64, fourth: u64) -> u64 {
            first + fourth
        }
        const FLAGS: u64 = 0b1011 << 28;
        const VECTORS: u32 = 32;
        const FRAME: i32 = 112;
        let Some(mut bench) = Bench::new() else {
            return;
        };
        let value = |register: u32| 0x0101_0101_0101_0101 * (register as u64 + 1);
        let mut a = bench.asm();
        let wrong = a.label();
        // Leaves NZCV alone, and uses the stack for the two registers it needs.
        let check = |a: &mut Asm, changed: &[u32]| {
            for register in (0..31).filter(|register| !changed.contains(register)) {
                let other = if register == 1 { 2 } else { 1 };
                a.stp_pre(other, 30, SP, -16);
                a.mov_imm(other, value(register));
                a.eor(other, other, register, true);
                a.cbnz(other, wrong, true);
                a.ldp_post(other, 30, SP, 16);
            }
        };
        let function = a.here();
        a.stp_pre(29, 30, SP, -FRAME);
        for pair in 0..5 {
            let register = 19 + 2 * pair;
            a.stp_off(register, register + 1, SP, 16 + 16 * pair as i32);
        }
        a.mov_imm(1, FLAGS);
        a.msr_nzcv(1);
        for register in 0..31 {
            a.mov_imm(register, value(register));
        }
        for vector in 0..VECTORS {
            a.fmov_d_x(vector, vector.min(30));
        }
        // Only x16 is lost, which has the address and gets the value there: its own.
        a.mov_imm(16, LINEAR);
        let access = a.here();
        a.ldr(16, 16, 0);
        check(&mut a, &[]);
        a.mov_imm(16, add_first_and_fourth as *const () as u64);
        emit_call(&mut a);
        check(&mut a, &[0, 16, 17]);
        a.mrs_nzcv(1);
        a.mov_imm(2, FLAGS);
        a.eor(1, 1, 2, true);
        a.cbnz(1, wrong, true);
        for vector in 0..VECTORS {
            a.fmov_general_from_vector(1, vector, true);
            a.mov_imm(2, value(vector.min(30)));
            a.eor(1, 1, 2, true);
            a.cbnz(1, wrong, true);
        }
        for pair in 0..5 {
            let register = 19 + 2 * pair;
            a.ldp_off(register, register + 1, SP, 16 + 16 * pair as i32);
        }
        a.ldp_post(29, 30, SP, FRAME);
        a.ret();
        a.bind(wrong);
        // Stops here, visibly.
        a.mov_imm(1, 0);
        a.ldr(1, 1, 0);
        bench.install(a);
        bench.set_word(value(16));

        let vm = &mut bench.vm;
        vm.enter(function, [0; 4]);
        let Ok(Ring::Fault(fault)) = vm.next_ring() else {
            panic!("no fault");
        };
        assert_eq!((fault.pc, fault.address), (access, Some(LINEAR)));
        let physical = vm.ram_physical();
        // Over another page, so that the handler has a TLB to drop.
        vm.tables.map_guest(LINEAR, physical + PAGE_BYTES, true);
        vm.tables.map_guest(LINEAR, physical, false);
        vm.finish_fault(&fault, None);
        let ring = vm.next_ring();
        let Ok(Ring::Call(call)) = ring else {
            panic!("a register changed: {}", vm.describe());
        };
        assert_eq!(call.arguments, [0, 1, 2, 3].map(value));
        vm.tables.clear_guest();
        // SAFETY: the function above.
        let result = unsafe { call.call() };
        vm.finish_call(result);
        let ring = vm.next_ring();
        let Ok(Ring::Idle(result)) = ring else {
            panic!("a register changed: {}", vm.describe());
        };
        assert_eq!(result, value(0) + value(3));
    }

    /// An exception opens the exclusive monitor, so a loop around `stlxr` must go round again
    /// after the fault that made its page writable, and then get done.
    #[test]
    fn an_exclusive_pair_gets_past_its_faults() {
        let Some(mut bench) = Bench::new() else {
            return;
        };
        let mut a = bench.asm();
        let function = a.here();
        let again = a.label();
        a.bind(again);
        a.ldaxr(1, 0, 8);
        a.add_imm(2, 1, 5, true);
        a.stlxr(3, 2, 0, 8);
        a.cbnz(3, again, false);
        a.mov(0, 1);
        a.ret();
        bench.install(a);
        bench.set_word(37);
        assert_eq!(bench.run_mapping(function), (37, vec![false, true]));
        assert_eq!(bench.word(), 42);
        // The host's own atomics and the VM's are on the same memory.
        // SAFETY: an aligned word of the page, which the VM does not use now.
        let word = unsafe { core::sync::atomic::AtomicU64::from_ptr(bench.data.base().cast()) };
        word.fetch_add(8, core::sync::atomic::Ordering::SeqCst);
        assert_eq!(bench.run_mapping(function), (50, vec![]));
        assert_eq!(bench.word(), 55);
    }

    /// An atomic reads and writes: the CPU reports the missing read first, then the missing write.
    #[test]
    fn an_atomic_gets_past_its_faults() {
        if !host_has_lse() {
            return;
        }
        let Some(mut bench) = Bench::new() else {
            return;
        };
        let mut a = bench.asm();
        let function = a.here();
        a.mov_imm(1, 5);
        a.ld_atomic(AtomicOp::Add, 1, 0, 0, 8);
        a.ret();
        bench.install(a);
        bench.set_word(37);
        let (old, faults) = bench.run_mapping(function);
        assert_eq!((old, bench.word()), (37, 42));
        assert!(
            faults.len() <= 2 && faults.last() == Some(&true),
            "{faults:?}"
        );
    }

    /// A misaligned exclusive faults on a mapped page too: mapping it again would not help.
    /// (Across a 16-byte boundary: within one, FEAT_LSE2 allows it.)
    #[test]
    fn a_misaligned_exclusive_is_an_access_to_recover_from() {
        let Some(mut bench) = Bench::new() else {
            return;
        };
        let mut a = bench.asm();
        let access = a.here();
        a.ldaxr(0, 0, 8);
        let done = a.here();
        a.ret();
        bench.install(a);
        let physical = bench.vm.ram_physical();
        bench.vm.tables.map_guest(LINEAR, physical, true);
        bench.vm.enter(access, [LINEAR + 9, 0, 0, 0]);
        let Ok(Ring::Fault(fault)) = bench.vm.next_ring() else {
            panic!("no fault");
        };
        let expected = Fault {
            pc: access,
            address: None,
            write: false,
            is_access: true,
        };
        assert_eq!(fault, expected, "{}", bench.vm.describe());
        bench.vm.finish_fault(&fault, Some(done));
        assert!(matches!(bench.vm.next_ring(), Ok(Ring::Idle(_))));
    }

    /// What a guest base with bit 63 clear and a displacement can reach. Bits above the 48 of an
    /// address must not be ignored, and nothing may be at either end of what they reach.
    #[test]
    fn addresses_outside_the_guests_half_fault_with_their_address() {
        let Some(mut bench) = Bench::new() else {
            return;
        };
        let mut a = bench.asm();
        let access = a.here();
        a.ldr(0, 0, 0);
        let done = a.here();
        a.ret();
        bench.install(a);
        let physical = bench.vm.ram_physical();
        bench.vm.tables.map_guest(LINEAR, physical, true);
        for address in [
            LINEAR | 1 << 56,
            LINEAR | 1 << 48,
            LINEAR | 1 << 47,
            (1 << 63) - 8,
            (1 << 63) + (1 << 31) - 8,
            0u64.wrapping_sub(1 << 31),
            0u64.wrapping_sub(8),
        ] {
            bench.vm.enter(access, [address, 0, 0, 0]);
            let Ok(Ring::Fault(fault)) = bench.vm.next_ring() else {
                panic!("no fault at {address:#x}");
            };
            assert_eq!((fault.address, fault.is_access), (Some(address), true));
            bench.vm.finish_fault(&fault, Some(done));
            assert!(matches!(bench.vm.next_ring(), Ok(Ring::Idle(_))));
        }
    }

    /// New code at an address the VM has run other code at, written as the JIT writes it.
    #[test]
    fn rewritten_code_is_run() {
        let Some(mut bench) = Bench::new() else {
            return;
        };
        for value in 0..200 {
            let mut a = bench.asm();
            let function = a.here();
            a.mov_imm(0, value);
            a.ret();
            bench.install(a);
            assert_eq!(bench.run_mapping(function).0, value);
        }
    }
}

#[cfg(target_os = "linux")]
#[path = "run_tests.rs"]
mod run;

#[test]
fn pieces_are_rounded_out_and_merged_with_the_rights_of_both() {
    let piece = |host, length, writable, executable| Region {
        host,
        length,
        physical: 0,
        writable,
        executable,
    };
    let pieces = [
        piece(0x9000, 0x1000, false, true),
        piece(0x3010, 0x10, true, false),
        piece(0x1ff8, 0x1010, false, false),
        piece(0x5000, 0x0, true, true),
        piece(0x8000, 0x1000, true, false),
    ];
    assert_eq!(
        rounded_out(&pieces, 0x1000),
        [
            piece(0x1000, 0x3000, true, false),
            piece(0x8000, 0x1000, true, false),
            piece(0x9000, 0x1000, false, true),
        ]
    );
}

#[test]
fn a_bias_is_undone_and_leads_to_the_upper_half() {
    for host in [0x1000, 0x5555_5555_4000, 0x7fff_ffff_f000] {
        let inside = biased(host);
        assert!(inside >> 47 == (1 << 17) - 1 || cfg!(target_arch = "aarch64"));
        assert!(inside >> 63 == 1 && inside < BIAS_GUARD.wrapping_neg());
        assert_eq!(unbiased(inside), host);
        assert_eq!(unbiased(host), host);
    }
}
