//! Tests of the VM itself. They need a hypervisor, and are skipped without one unless
//! `UEMULATOR_TEST_REQUIRE_HOST_MMU=1` says that there must be one; `hack/host-mmu/kvm-rig.sh`
//! runs them on a Linux host that has none.

use super::*;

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
            let expected = super::Fault {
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

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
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
