//! `HostMmu::run` on a real `Cpu`, with code written by hand in place of the generator's.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::*;
#[cfg(target_arch = "aarch64")]
use crate::jit::a64::*;
#[cfg(target_arch = "x86_64")]
use crate::jit::x64::*;
use crate::testkit::{HLT, Harness, SCRATCH};

const PAGE: u64 = PAGE_BYTES;
/// What the test program adds for a load that took its slow path.
const RECOVERED: u64 = 1 << 40;
/// What it adds for each helper call.
const CALLED: u64 = 1 << 20;

/// A `Cpu` with a VM, its regions set, and a page of code for it.
struct Guest {
    harness: Box<Harness>,
    code: Memory,
}

impl Guest {
    fn new() -> Option<Guest> {
        let vm = vm_or_skip()?;
        let mut harness = Box::new(Harness::new(&[HLT]));
        harness.cpu.host_mmu = Some(Box::new(vm));
        Some(Guest {
            harness,
            code: Memory::new(PAGE as usize),
        })
    }

    fn vm(&mut self) -> &mut HostMmu {
        self.harness.cpu.host_mmu.as_deref_mut().unwrap()
    }

    fn assembler(&self) -> Asm {
        Asm::new(biased(self.code.base() as u64))
    }

    /// Takes the code, whose accesses at the first of each pair go on at the second (biased).
    fn load(&mut self, mut a: Asm, sites: &[(u64, u64)]) {
        a.finish();
        let bytes = size_of_val(a.code.as_slice());
        assert!(bytes <= PAGE as usize);
        // SAFETY: a page, which nothing runs.
        unsafe {
            self.code
                .base()
                .copy_from_nonoverlapping(a.code.as_ptr().cast(), bytes);
            crate::sys::flush_code(self.code.base(), bytes);
        };
        let regions = self.regions();
        let vm = self.vm();
        vm.set_regions(&regions).unwrap();
        vm.test_sites = sites
            .iter()
            .map(|&(from, to)| (unbiased(from), unbiased(to)))
            .collect();
    }

    fn regions(&self) -> Vec<(HostMemory, u64, u64)> {
        let cpu = &self.harness.cpu;
        vec![
            (HostMemory::Ram, cpu.ram_base, cpu.ram.len() as u64),
            (HostMemory::Code, self.code.base() as u64, PAGE),
            (
                HostMemory::Cpu,
                core::ptr::from_ref(cpu) as u64,
                size_of::<Cpu>() as u64,
            ),
        ]
    }

    /// Calls the function at the start of the code with the `Cpu` and three numbers.
    fn run(&mut self, second: u64, third: u64, fourth: u64) -> u64 {
        // `run` passes pointers: what it does to them is undone here.
        let entry = Entry {
            trampoline: self.code.base() as u64,
            code: biased(second),
            jump_cache: biased(third),
            valid: biased(fourth),
        };
        // SAFETY: the `Cpu` is this test's, and its VM's regions are set.
        unsafe { HostMmu::run(&raw mut self.harness.cpu, &entry) }
    }
}

type Helper = extern "C" fn(&mut Cpu, u64) -> u64;

/// Loads 8 bytes from each of `count` pages from `linear` on, and calls `helper` with the address
/// after each. Returns the sum of the loads (or `RECOVERED`) and the results.
#[cfg(target_arch = "x86_64")]
fn sum_pages(guest: &mut Guest, helper: Helper) {
    let (cpu, address, left, sum) = (RBX, R12, R13, R14);
    let mut a = guest.assembler();
    for register in [cpu, address, left, sum, RBP] {
        a.push(register);
    }
    a.mov_rr(cpu, ARGS[0], true);
    a.mov_rr(address, ARGS[1], true);
    a.mov_rr(left, ARGS[2], true);
    a.mov_imm(sum, 0);
    let again = a.label();
    a.bind(again);
    let access = a.here();
    a.ld(RAX, mem(address, 0));
    let after = a.label();
    a.bind(after);
    a.alu_rr(ADD, sum, RAX, true);
    a.mov_imm(RAX, helper as *const () as u64);
    a.mov_rr(ARGS[0], cpu, true);
    a.mov_rr(ARGS[1], address, true);
    emit_call(&mut a);
    a.alu_rr(ADD, sum, RAX, true);
    a.alu_ri(ADD, address, PAGE as i32, true);
    a.alu_ri(SUB, left, 1, true);
    a.jcc(NE, again);
    a.mov_rr(RAX, sum, true);
    for register in [RBP, sum, left, address, cpu] {
        a.pop(register);
    }
    a.ret();
    let recovery = a.here();
    a.mov_imm(RAX, RECOVERED);
    a.jmp(after);
    guest.load(a, &[(access, recovery)]);
}

/// As above.
#[cfg(target_arch = "aarch64")]
fn sum_pages(guest: &mut Guest, helper: Helper) {
    let (cpu, address, left, sum) = (19, 20, 21, 22);
    let mut a = guest.assembler();
    a.stp_pre(29, 30, SP, -48);
    a.stp_off(cpu, address, SP, 16);
    a.stp_off(left, sum, SP, 32);
    a.mov(cpu, 0);
    a.mov(address, 1);
    a.mov(left, 2);
    a.mov_imm(sum, 0);
    let again = a.label();
    a.bind(again);
    let access = a.here();
    a.ldr(0, address, 0);
    let after = a.label();
    a.bind(after);
    a.add(sum, sum, 0, true);
    a.mov_imm(16, helper as *const () as u64);
    a.mov(0, cpu);
    a.mov(1, address);
    emit_call(&mut a);
    a.add(sum, sum, 0, true);
    a.add_imm_lsl12(address, address, 1);
    a.sub_imm(left, left, 1, true);
    a.cbnz(left, again, true);
    a.mov(0, sum);
    a.ldp_off(left, sum, SP, 32);
    a.ldp_off(cpu, address, SP, 16);
    a.ldp_post(29, 30, SP, 48);
    a.ret();
    let recovery = a.here();
    a.mov_imm(0, RECOVERED);
    a.b(after);
    guest.load(a, &[(access, recovery)]);
}

/// Calls `helper` and adds the 8 bytes at its own second argument, which faults for good if they
/// are not there.
#[cfg(target_arch = "x86_64")]
fn call_and_load(guest: &mut Guest, helper: Helper) {
    let mut a = guest.assembler();
    a.push(RBX);
    a.mov_rr(RBX, ARGS[1], true);
    a.mov_imm(RAX, helper as *const () as u64);
    emit_call(&mut a);
    a.alu_rm(ADD, RAX, mem(RBX, 0));
    a.pop(RBX);
    a.ret();
    guest.load(a, &[]);
}

#[cfg(target_arch = "aarch64")]
fn call_and_load(guest: &mut Guest, helper: Helper) {
    let mut a = guest.assembler();
    a.mov(4, 1);
    a.mov_imm(16, helper as *const () as u64);
    emit_call(&mut a);
    a.ldr(4, 4, 0);
    a.add(0, 0, 4, true);
    a.ret();
    guest.load(a, &[]);
}

extern "C" fn count_call(cpu: &mut Cpu, _linear: u64) -> u64 {
    cpu.host_mmu
        .as_ref()
        .expect("the VM is there while it runs");
    CALLED
}

/// Forgets every translation, as a helper that reloads CR3 does.
extern "C" fn flush(cpu: &mut Cpu, linear: u64) -> u64 {
    let tables = &mut cpu.host_mmu.as_mut().unwrap().tables;
    tables.clear_guest();
    assert_eq!(tables.walk(linear), None);
    CALLED
}

/// Fills `count` pages with their number plus one, and returns the sum.
fn fill(guest: &mut Guest, count: u64) -> u64 {
    for page in 0..count {
        guest.harness.write_u64(SCRATCH + page * PAGE, page + 1);
    }
    count * (count + 1) / 2
}

#[test]
fn pages_are_mapped_on_their_faults_and_helpers_are_called() {
    const PAGES: u64 = 40;
    let Some(mut guest) = Guest::new() else {
        return;
    };
    let sum = fill(&mut guest, PAGES);
    sum_pages(&mut guest, count_call);
    assert_eq!(guest.run(SCRATCH, PAGES, 0), sum + PAGES * CALLED);
    let counts = guest.vm().take_counts();
    assert_eq!((counts.runs, counts.calls), (1, PAGES));
    assert!((1..=PAGES).contains(&counts.faults_mapped), "{counts:?}");
    assert_eq!(counts.faults_recovered, 0);

    // The second time every page is there.
    assert_eq!(guest.run(SCRATCH, PAGES, 0), sum + PAGES * CALLED);
    assert_eq!(guest.vm().take_counts().faults_mapped, 0);

    // Unless a helper empties the tables: the same access faults each time, and that is no loop.
    sum_pages(&mut guest, flush);
    assert_eq!(guest.run(SCRATCH, PAGES, 0), sum + PAGES * CALLED);
    let counts = guest.vm().take_counts();
    assert_eq!(counts.faults_recovered, 0);
    assert!(counts.faults_mapped >= PAGES - 1, "{counts:?}");
}

#[test]
fn what_cannot_be_mapped_takes_the_slow_path() {
    let Some(mut guest) = Guest::new() else {
        return;
    };
    sum_pages(&mut guest, count_call);
    let ram = guest.harness.cpu.ram.len() as u64;
    // Past RAM, not canonical, in the upper half, and in the memory of the VM's own monitor.
    let monitor = biased(guest.vm().mailbox as u64);
    for address in [
        ram + 16 * PAGE,
        GUEST_LINEAR_LIMIT - PAGE,
        GUEST_LINEAR_LIMIT,
        1 << 62,
        0xffff_8000_0000_0000,
    ] {
        assert_eq!(guest.run(address, 1, 0), RECOVERED + CALLED, "{address:#x}");
        assert!(guest.harness.cpu.pending.is_none());
    }
    assert_eq!(guest.vm().take_counts().faults_recovered, 5);
    // This is why the generator's check of bit 63 matters: nothing here stops it.
    assert_ne!(guest.run(monitor, 1, 0), RECOVERED + CALLED);
}

#[test]
fn a_helper_may_move_the_regions() {
    static PLACE: AtomicU64 = AtomicU64::new(0);
    extern "C" fn add_a_region(cpu: &mut Cpu, _linear: u64) -> u64 {
        let vm = cpu.host_mmu.as_deref_mut().unwrap();
        let mut regions = vm.given.clone();
        regions.push((HostMemory::JumpCache, PLACE.load(Ordering::Relaxed), 8));
        vm.set_regions(&regions).unwrap();
        CALLED
    }
    let Some(mut guest) = Guest::new() else {
        return;
    };
    let memory = Memory::new(PAGE as usize);
    // SAFETY: this test's.
    unsafe { memory.base().cast::<u64>().write(5) };
    PLACE.store(memory.base() as u64, Ordering::Relaxed);
    call_and_load(&mut guest, add_a_region);
    let address = biased(memory.base() as u64);
    assert_eq!(guest.run(address, 0, 0), CALLED + 5);
    // The `Cpu` and the code go as they came: back to the first regions.
    let regions = guest.regions();
    guest.vm().set_regions(&regions).unwrap();
    assert_eq!(guest.vm().tables.walk(address), None);
}

#[test]
fn a_fault_with_no_site_says_where_and_leaves_no_usable_vm() {
    let Some(mut guest) = Guest::new() else {
        return;
    };
    call_and_load(&mut guest, count_call);
    let message = |outcome: std::thread::Result<u64>| {
        let panic = outcome.expect_err("it must panic");
        match panic.downcast_ref::<&str>() {
            Some(text) => text.to_string(),
            None => panic.downcast_ref::<String>().cloned().unwrap_or_default(),
        }
    };
    let mut run = || {
        message(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || guest.run(SCRATCH, 0, 0),
        )))
    };
    let first = run();
    let exception = match cfg!(target_arch = "x86_64") {
        true => "exception 14",
        false => "class 0x25",
    };
    assert!(first.contains(exception), "{first}");
    assert!(first.contains(&format!("address {SCRATCH:#x}")), "{first}");
    assert!(run().contains("in the middle of a run"));
    // A new VM for the same `Cpu` is as good as the first, which has to go before: macOS allows a
    // thread one at a time.
    guest.harness.cpu.host_mmu = None;
    guest.harness.cpu.host_mmu = Some(Box::new(HostMmu::new().unwrap()));
    let sum = fill(&mut guest, 3);
    sum_pages(&mut guest, count_call);
    assert_eq!(guest.run(SCRATCH, 3, 0), sum + 3 * CALLED);
}

/// A signal makes `KVM_RUN` return early, at any instruction.
#[test]
fn signals_do_not_disturb_a_run() {
    static SIGNALS: AtomicU64 = AtomicU64::new(0);
    extern "C" fn on_signal(_: libc::c_int) {
        SIGNALS.fetch_add(1, Ordering::Relaxed);
    }
    /// Ignored by default, so a late one does no harm.
    const SIGNAL: libc::c_int = libc::SIGURG;
    const ROUNDS: u64 = 400;
    const PAGES: u64 = 20;
    let Some(mut guest) = Guest::new() else {
        return;
    };
    // SAFETY: a handler that only counts, for a signal nothing else here uses. Without SA_RESTART.
    let this = unsafe {
        let mut action: libc::sigaction = core::mem::zeroed();
        action.sa_sigaction = on_signal as *const () as usize;
        assert_eq!(libc::sigaction(SIGNAL, &action, core::ptr::null_mut()), 0);
        libc::pthread_self() as usize
    };
    let sum = fill(&mut guest, PAGES);
    sum_pages(&mut guest, flush);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                // SAFETY: the thread waits for this one.
                unsafe { libc::pthread_kill(this as libc::pthread_t, SIGNAL) };
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        });
        let results: Vec<u64> = (0..ROUNDS).map(|_| guest.run(SCRATCH, PAGES, 0)).collect();
        done.store(true, Ordering::Relaxed);
        assert!(results.iter().all(|&result| result == sum + PAGES * CALLED));
    });
    assert!(SIGNALS.load(Ordering::Relaxed) > 10);
}

#[test]
fn threads_have_vms_of_their_own() {
    const ROUNDS: u64 = 100;
    const PAGES: u64 = 16;
    if vm_or_skip().is_none() {
        return;
    }
    let work = |seed: u64| {
        let mut guest = Guest::new().unwrap();
        for page in 0..PAGES {
            guest.harness.write_u64(SCRATCH + page * PAGE, seed);
        }
        sum_pages(&mut guest, flush);
        for _ in 0..ROUNDS {
            assert_eq!(guest.run(SCRATCH, PAGES, 0), PAGES * (seed + CALLED));
        }
    };
    std::thread::scope(|scope| {
        for seed in 1..=3 {
            scope.spawn(move || work(seed));
        }
    });
}
