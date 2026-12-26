//! Which code runs in the direct tier (`docs/plans/53-host-mmu-vm.md`, "Two tiers").
//!
//! A probe of the soft TLB costs under a nanosecond, an exit from the VM one to three
//! microseconds. So `Auto` runs only user code in the VM, of address spaces (told apart by CR3)
//! that retire many instructions from one kernel entry to the next, and goes on measuring there
//! what each exit bought: helper calls and first accesses to pages exit too. All of it happens at
//! kernel entries and after runs of the VM, so blocks pay nothing for it.

use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::Counts;
use crate::machine::HostMmuMode;
use crate::sync::{Arc, Mutex};

/// Instructions of user code per kernel entry in the soft tier from which an address space is
/// tried in the VM. Twice the break-even point: every kernel entry is an exit, but not the only
/// kind, and translating the program's blocks again has to be earned back as well.
const ENTER_INSTRUCTIONS_PER_ENTRY: u64 = 40_000;
/// Instructions per exit below which it leaves again. At two microseconds an exit and 3e9
/// instructions a second an exit costs what 6,000 instructions take, and the VM saves a third or so
/// of the time of code that is all loads and stores: break-even is around 15,000 to 20,000.
const LEAVE_INSTRUCTIONS_PER_EXIT: u64 = 15_000;
/// An address space is judged each time it ran this many instructions in the soft tier (some 5 ms),
/// or entered the kernel this often. A program that ends before never costs a second translation.
/// One that turns from short stretches to long ones moves within two windows of instructions: what
/// is left of the short ones can spoil the first only.
const SOFT_WINDOW_INSTRUCTIONS: u64 = 15_000_000;
const SOFT_WINDOW_ENTRIES: u64 = 1_024;
/// Exits between two looks at how the VM pays. The first accesses to a program's pages come in a
/// burst after each change of address space, so a window holds more than a few of those.
const DIRECT_WINDOW_EXITS: u64 = 512;
/// How long an address space for which the VM did not pay stays out, in instructions the vCPU
/// retires: some 30 ms at first, twice as long each time it fails again, up to about 4 seconds.
const FIRST_BACKOFF_INSTRUCTIONS: u64 = 100_000_000;
const MAX_BACKOFF_INSTRUCTIONS: u64 = FIRST_BACKOFF_INSTRUCTIONS << 7;
/// Address spaces remembered, by a few bits of CR3. Two that share a place start over in turns.
const ADDRESS_SPACES: usize = 16;
const PAGE_SHIFT: u32 = 12;
/// The low bits of CR3 are a PCID, which Linux deals out anew on each CPU, and bit 63 a hint.
const CR3_ADDRESS_MASK: u64 = 0x000f_ffff_ffff_f000;

/// What the policy knows of one address space.
#[derive(Clone, Copy, Default)]
struct AddressSpace {
    cr3: u64,
    direct: bool,
    /// Since the last judgement: instructions, and kernel entries (soft) or exits (direct).
    instructions: u64,
    interruptions: u64,
    /// `Cpu::icount` until which it stays in the soft tier.
    soft_until: u64,
    /// How long that is the next time, 0 for the first.
    backoff: u64,
}

/// What the vCPUs of a machine share: whether the VM can be had, and counters for a log.
#[derive(Default)]
pub(crate) struct MachineStatus {
    unavailable: AtomicBool,
    why: Mutex<Option<String>>,
    instructions: AtomicU64,
    runs: AtomicU64,
    calls: AtomicU64,
    faults_mapped: AtomicU64,
    faults_recovered: AtomicU64,
}

impl MachineStatus {
    /// Notes that the VM cannot be had. True the first time.
    pub fn give_up(&self, why: &str) -> bool {
        if self.unavailable.swap(true, Ordering::Relaxed) {
            return false;
        }
        *self.why.lock().unwrap_or_else(|e| e.into_inner()) = Some(why.into());
        true
    }

    /// Why the VM cannot be had, once that is known.
    pub fn unavailable(&self) -> Option<String> {
        self.why.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Runs of the VM so far.
    #[cfg(test)]
    pub fn runs(&self) -> u64 {
        self.runs.load(Ordering::Relaxed)
    }

    /// A line for a log.
    pub fn report(&self, mode: HostMmuMode) -> String {
        let backend = if cfg!(target_os = "macos") {
            "Hypervisor.framework"
        } else if cfg!(windows) {
            "Windows Hypervisor Platform"
        } else {
            "KVM"
        };
        if let Some(why) = self.unavailable() {
            return format!("host MMU: {backend} not used: {why}");
        }
        let count = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        let runs = count(&self.runs);
        if mode == HostMmuMode::Off || runs == 0 {
            return format!("host MMU: {backend} not used ({mode:?})");
        }
        let (calls, mapped, recovered) = (
            count(&self.calls),
            count(&self.faults_mapped),
            count(&self.faults_recovered),
        );
        let instructions = count(&self.instructions);
        let mut line = format!("host MMU: {backend} ({mode:?}), {instructions} instructions");
        let exits = runs + calls + mapped + recovered;
        let _ = write!(
            line,
            " in {runs} runs, {} per exit; helper calls {calls}, faults mapped {mapped}, \
             recovered {recovered}",
            instructions / exits.max(1)
        );
        line
    }
}

/// One vCPU's.
#[derive(Default)]
pub(crate) struct Policy {
    /// Cleared for good when the VM cannot be had.
    enabled: bool,
    /// `HostMmuMode::On`: everything that can.
    always: bool,
    /// `Cpu::icount` when CPL 3 was last entered.
    user_since: u64,
    spaces: [AddressSpace; ADDRESS_SPACES],
    status: Arc<MachineStatus>,
}

impl Policy {
    pub fn new(mode: HostMmuMode, status: Arc<MachineStatus>) -> Policy {
        Policy {
            enabled: mode != HostMmuMode::Off,
            always: mode == HostMmuMode::On,
            status,
            ..Policy::default()
        }
    }

    /// For another vCPU of the machine.
    pub fn sibling(&self) -> Policy {
        Policy {
            enabled: self.enabled,
            always: self.always,
            status: self.status.clone(),
            ..Policy::default()
        }
    }

    /// Whether anything runs in the VM at all: the test every block entry makes first.
    #[inline]
    pub fn may_run(&self) -> bool {
        self.enabled
    }

    /// `HostMmuMode::On`.
    pub fn is_always(&self) -> bool {
        self.always
    }

    /// Whether the code of this privilege level and address space is to. The answer changes only
    /// at a CPL change and after a run of the VM, never within a chain of blocks.
    #[inline]
    pub fn wants_direct(&self, user: bool, cr3: u64) -> bool {
        if self.always {
            return true;
        }
        let cr3 = cr3 & CR3_ADDRESS_MASK;
        let space = &self.spaces[slot(cr3)];
        user && space.direct && space.cr3 == cr3
    }

    /// `Cpu::set_cpl`, before it: counts the user code of `cr3` that just ran.
    #[inline]
    pub fn cpl_changes(&mut self, from: u8, to: u8, cr3: u64, icount: u64) {
        const USER: u8 = crate::cpu::USER_CPL;
        if !self.enabled || self.always || from == to {
            return;
        }
        if to == USER {
            self.user_since = icount;
        } else if from == USER {
            self.left_user_code(cr3, icount);
        }
    }

    fn left_user_code(&mut self, cr3: u64, icount: u64) {
        let ran = icount.saturating_sub(self.user_since);
        let space = self.space(cr3);
        if space.direct {
            return;
        }
        space.instructions += ran;
        space.interruptions += 1;
        if space.instructions < SOFT_WINDOW_INSTRUCTIONS
            && space.interruptions < SOFT_WINDOW_ENTRIES
        {
            return;
        }
        space.direct = icount >= space.soft_until
            && space.instructions / space.interruptions >= ENTER_INSTRUCTIONS_PER_ENTRY;
        space.instructions = 0;
        space.interruptions = 0;
    }

    /// The VM ran `instructions` of `cr3`'s with the exits in `counts`.
    pub fn ran(&mut self, cr3: u64, icount: u64, instructions: u64, counts: Counts) {
        let status = &self.status;
        for (total, more) in [
            (&status.instructions, instructions),
            (&status.runs, counts.runs),
            (&status.calls, counts.calls),
            (&status.faults_mapped, counts.faults_mapped),
            (&status.faults_recovered, counts.faults_recovered),
        ] {
            total.fetch_add(more, Ordering::Relaxed);
        }
        if self.always {
            return;
        }
        let space = self.space(cr3);
        space.instructions += instructions;
        space.interruptions +=
            counts.runs + counts.calls + counts.faults_mapped + counts.faults_recovered;
        if !space.direct || space.interruptions < DIRECT_WINDOW_EXITS {
            return;
        }
        if space.instructions / space.interruptions < LEAVE_INSTRUCTIONS_PER_EXIT {
            space.direct = false;
            let backoff = space.backoff.max(FIRST_BACKOFF_INSTRUCTIONS);
            space.soft_until = icount.saturating_add(backoff);
            space.backoff = (backoff * 2).min(MAX_BACKOFF_INSTRUCTIONS);
        } else {
            space.backoff /= 2;
        }
        space.instructions = 0;
        space.interruptions = 0;
    }

    /// The VM cannot be had. True for the first vCPU of the machine to say so, which logs it.
    pub fn give_up(&mut self, why: &str) -> bool {
        self.enabled = false;
        self.status.give_up(why)
    }

    /// Whether another vCPU found out that the VM cannot be had.
    pub fn is_given_up(&self) -> bool {
        self.status.unavailable.load(Ordering::Relaxed)
    }

    fn space(&mut self, cr3: u64) -> &mut AddressSpace {
        let cr3 = cr3 & CR3_ADDRESS_MASK;
        let space = &mut self.spaces[slot(cr3)];
        if space.cr3 != cr3 {
            *space = AddressSpace {
                cr3,
                ..AddressSpace::default()
            };
        }
        space
    }
}

fn slot(cr3: u64) -> usize {
    // Linux hands out PGDs from an allocator that often returns neighbours.
    let page = cr3 >> PAGE_SHIFT;
    (page ^ page >> ADDRESS_SPACES.trailing_zeros()) as usize % ADDRESS_SPACES
}

#[cfg(test)]
mod tests {
    use super::*;

    const CR3: u64 = 0x1234_5000;
    const USER: u8 = 3;

    fn auto() -> Policy {
        Policy::new(HostMmuMode::Auto, Default::default())
    }

    /// `entries` stretches of `instructions` of user code; the count afterwards.
    fn run_soft(policy: &mut Policy, mut icount: u64, instructions: u64, entries: u64) -> u64 {
        for _ in 0..entries {
            policy.cpl_changes(0, USER, CR3, icount);
            icount += instructions;
            policy.cpl_changes(USER, 0, CR3, icount);
        }
        icount
    }

    fn exits(calls: u64) -> Counts {
        Counts {
            runs: 1,
            calls,
            ..Counts::default()
        }
    }

    #[test]
    fn long_user_stretches_go_to_the_vm_and_short_ones_do_not() {
        let mut policy = auto();
        assert!(!policy.wants_direct(true, CR3));
        // Leaves a window that is half full of short stretches.
        let now = run_soft(&mut policy, 0, 2_000, 20 * SOFT_WINDOW_ENTRIES + 512);
        assert!(!policy.wants_direct(true, CR3));
        const LONG: u64 = 1_000_000;
        run_soft(&mut policy, now, LONG, 2 * SOFT_WINDOW_INSTRUCTIONS / LONG);
        assert!(policy.wants_direct(true, CR3 | 7), "whatever the PCID");
        assert!(!policy.wants_direct(false, CR3), "the kernel stays");
        assert!(!policy.wants_direct(true, CR3 + 0x1000));
    }

    #[test]
    fn a_program_that_ends_soon_never_moves() {
        let mut policy = auto();
        run_soft(&mut policy, 0, 1_000_000, 10);
        assert!(!policy.wants_direct(true, CR3));
    }

    #[test]
    fn code_with_many_exits_leaves_and_waits_longer_each_time() {
        let mut policy = auto();
        let mut now = run_soft(&mut policy, 0, 1_000_000, 20);
        let mut waits = Vec::new();
        for _ in 0..3 {
            assert!(policy.wants_direct(true, CR3));
            policy.ran(CR3, now, 1_000_000, exits(DIRECT_WINDOW_EXITS));
            assert!(!policy.wants_direct(true, CR3));
            let left = now;
            while !policy.wants_direct(true, CR3) {
                now = run_soft(&mut policy, now, 1_000_000, 1);
            }
            waits.push(now - left);
        }
        assert!(waits[0] >= FIRST_BACKOFF_INSTRUCTIONS);
        assert!(waits[1] >= 2 * FIRST_BACKOFF_INSTRUCTIONS);
        assert!(waits[2] >= 4 * FIRST_BACKOFF_INSTRUCTIONS);
    }

    #[test]
    fn code_with_few_exits_stays() {
        let mut policy = auto();
        let now = run_soft(&mut policy, 0, 1_000_000, 20);
        for _ in 0..2 * DIRECT_WINDOW_EXITS {
            policy.ran(CR3, now, 60_000, exits(1));
        }
        assert!(policy.wants_direct(true, CR3));
    }

    #[test]
    fn only_the_first_vcpu_reports_a_missing_vm() {
        let status = Arc::new(MachineStatus::default());
        let mut first = Policy::new(HostMmuMode::On, status.clone());
        let mut second = Policy::new(HostMmuMode::On, status.clone());
        assert!(first.wants_direct(false, 0) && first.may_run());
        assert!(first.give_up("no /dev/kvm"));
        assert!(second.is_given_up() && !second.give_up("no /dev/kvm"));
        assert!(!first.may_run() && !second.may_run());
        assert!(status.report(HostMmuMode::On).contains("no /dev/kvm"));
    }
}
