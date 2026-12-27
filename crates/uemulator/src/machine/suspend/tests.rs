use super::*;
use crate::snapshot::{MemorySnapshot, SnapshotId};
use crate::testkit::fake_bzimage;
use std::sync::Mutex as StdMutex;
use std::time::{Duration, Instant};

/// Prints 'S', runs 10 million iterations of integer, memory, SSE and x87 work, then prints the
/// result as 16 hex digits and a newline and halts with interrupts off (a shutdown). Any state a
/// suspend loses changes the digits; the work is long enough that a suspend lands inside it.
/// The count is a trade: the loop takes about 1 s under the JIT on an M-series Mac against
/// 20-35 ms for the three checkpoints the tests take inside it (a shorter loop risks the guest
/// finishing first on a loaded CI runner), and about 5 s on the interpreter, which several
/// tests pay twice. Changing it changes `EXPECTED_CHECKSUM_OUTPUT`.
///
/// ```text
/// mov rax, cr4; or eax, 0x600; mov cr4, rax   (OSFXSR, OSXMMEXCPT: SSE is off at entry)
/// mov dx, 0x3f8; mov al, 'S'; out dx, al
/// xor eax, eax; movabs rbx, 0x9e3779b97f4a7c15; mov r8d, 10000000; mov r9d, 0x300000
/// pxor xmm0, xmm0; fld1
/// 2: imul rax, rbx; add rax, r8; rol rax, 13; mov [r9], rax; add rax, [r9 + 8]
///    mov [r9 + 8], rax; movq xmm1, rax; paddq xmm0, xmm1; fadd st(0), st(0); fsqrt
///    dec r8d; jnz 2b
/// fistp qword ptr [r9 + 16]; add rax, [r9 + 16]; movq rdi, xmm0; xor rax, rdi
/// mov esi, 16
/// 3: rol rax, 4; mov edi, eax; and edi, 15; add edi, '0'; cmp edi, '9'; jbe 4f; add edi, 7
/// 4: mov r10, rax; mov eax, edi; out dx, al; mov rax, r10; dec esi; jnz 3b
/// mov al, 10; out dx, al; cli; hlt
/// ```
const CHECKSUM_GUEST: [u8; 147] = [
    0x0f, 0x20, 0xe0, 0x0d, 0x00, 0x06, 0x00, 0x00, 0x0f, 0x22, 0xe0, 0x66, 0xba, 0xf8, 0x03, 0xb0,
    0x53, 0xee, 0x31, 0xc0, 0x48, 0xbb, 0x15, 0x7c, 0x4a, 0x7f, 0xb9, 0x79, 0x37, 0x9e, 0x41, 0xb8,
    0x80, 0x96, 0x98, 0x00, 0x41, 0xb9, 0x00, 0x00, 0x30, 0x00, 0x66, 0x0f, 0xef, 0xc0, 0xd9, 0xe8,
    0x48, 0x0f, 0xaf, 0xc3, 0x4c, 0x01, 0xc0, 0x48, 0xc1, 0xc0, 0x0d, 0x49, 0x89, 0x01, 0x49, 0x03,
    0x41, 0x08, 0x49, 0x89, 0x41, 0x08, 0x66, 0x48, 0x0f, 0x6e, 0xc8, 0x66, 0x0f, 0xd4, 0xc1, 0xd8,
    0xc0, 0xd9, 0xfa, 0x41, 0xff, 0xc8, 0x75, 0xd8, 0x41, 0xdf, 0x79, 0x10, 0x49, 0x03, 0x41, 0x10,
    0x66, 0x48, 0x0f, 0x7e, 0xc7, 0x48, 0x31, 0xf8, 0xbe, 0x10, 0x00, 0x00, 0x00, 0x48, 0xc1, 0xc0,
    0x04, 0x89, 0xc7, 0x83, 0xe7, 0x0f, 0x83, 0xc7, 0x30, 0x83, 0xff, 0x39, 0x76, 0x03, 0x83, 0xc7,
    0x07, 0x49, 0x89, 0xc2, 0x89, 0xf8, 0xee, 0x4c, 0x89, 0xd0, 0xff, 0xce, 0x75, 0xdf, 0xb0, 0x0a,
    0xee, 0xfa, 0xf4,
];
/// `CHECKSUM_GUEST`'s output format from a loop of doubles that rounds up, which depends on every
/// rounding (a logistic map), after one division by zero at its start that nothing repeats. The
/// digits are the last value, rotated left by 16, xor the MXCSR at the end: a suspend that loses
/// the rounding mode changes the first ones, one that loses the sticky ZE the last. The JIT may
/// hold both in the host's registers (`Cpu::host_float_armed`). About 5 s of the interpreter.
///
/// ```text
/// mov rax, cr4; or eax, 0x600; mov cr4, rax; mov r9d, 0x300000
/// mov dword ptr [r9], 0x5f80; ldmxcsr [r9]
/// (xmm3 = 1, xmm2 = 3.9, xmm5 = 10, xmm1 = 0.1, by cvtsi2sd and divsd)
/// mov dx, 0x3f8; mov al, 'S'; out dx, al; mov r8d, 8000000
/// pxor xmm6, xmm6; divsd xmm3, xmm6; movsd [r9 + 16], xmm3; mov eax, 1; cvtsi2sd xmm3, eax
/// 2: movapd xmm4, xmm3; subsd xmm4, xmm1; mulsd xmm1, xmm4; mulsd xmm1, xmm2
///    three times: sqrtsd xmm1, xmm1; mulsd xmm1, xmm1
///    movsd [r9 + 8], xmm1; dec r8d; jnz 2b
/// stmxcsr [r9]; mov rax, [r9 + 8]; rol rax, 16; mov edi, [r9]; xor rax, rdi
/// (the digits as in CHECKSUM_GUEST)
/// ```
const ROUNDED_GUEST: [u8; 215] = [
    0x0f, 0x20, 0xe0, 0x0d, 0x00, 0x06, 0x00, 0x00, 0x0f, 0x22, 0xe0, 0x41, 0xb9, 0x00, 0x00, 0x30,
    0x00, 0x41, 0xc7, 0x01, 0x80, 0x5f, 0x00, 0x00, 0x41, 0x0f, 0xae, 0x11, 0xb8, 0x01, 0x00, 0x00,
    0x00, 0xf2, 0x0f, 0x2a, 0xd8, 0xb8, 0x27, 0x00, 0x00, 0x00, 0xf2, 0x0f, 0x2a, 0xd0, 0xb8, 0x0a,
    0x00, 0x00, 0x00, 0xf2, 0x0f, 0x2a, 0xe8, 0xf2, 0x0f, 0x5e, 0xd5, 0x66, 0x0f, 0x28, 0xcb, 0xf2,
    0x0f, 0x5e, 0xcd, 0x66, 0xba, 0xf8, 0x03, 0xb0, 0x53, 0xee, 0x41, 0xb8, 0x00, 0x12, 0x7a, 0x00,
    0x66, 0x0f, 0xef, 0xf6, 0xf2, 0x0f, 0x5e, 0xde, 0xf2, 0x41, 0x0f, 0x11, 0x59, 0x10, 0xb8, 0x01,
    0x00, 0x00, 0x00, 0xf2, 0x0f, 0x2a, 0xd8, 0x66, 0x0f, 0x28, 0xe3, 0xf2, 0x0f, 0x5c, 0xe1, 0xf2,
    0x0f, 0x59, 0xcc, 0xf2, 0x0f, 0x59, 0xca, 0xf2, 0x0f, 0x51, 0xc9, 0xf2, 0x0f, 0x59, 0xc9, 0xf2,
    0x0f, 0x51, 0xc9, 0xf2, 0x0f, 0x59, 0xc9, 0xf2, 0x0f, 0x51, 0xc9, 0xf2, 0x0f, 0x59, 0xc9, 0xf2,
    0x41, 0x0f, 0x11, 0x49, 0x08, 0x41, 0xff, 0xc8, 0x75, 0xcd, 0x41, 0x0f, 0xae, 0x19, 0x49, 0x8b,
    0x41, 0x08, 0x48, 0xc1, 0xc0, 0x10, 0x41, 0x8b, 0x39, 0x48, 0x31, 0xf8, 0xbe, 0x10, 0x00, 0x00,
    0x00, 0x48, 0xc1, 0xc0, 0x04, 0x89, 0xc7, 0x83, 0xe7, 0x0f, 0x83, 0xc7, 0x30, 0x83, 0xff, 0x39,
    0x76, 0x03, 0x83, 0xc7, 0x07, 0x49, 0x89, 0xc2, 0x89, 0xf8, 0xee, 0x4c, 0x89, 0xd0, 0xff, 0xce,
    0x75, 0xdf, 0xb0, 0x0a, 0xee, 0xfa, 0xf4,
];
/// The marker `CHECKSUM_GUEST` prints before its loop, and the length of its whole output.
const STARTED: u8 = b'S';
const CHECKSUM_OUTPUT_BYTES: usize = 1 + 16 + 1;
/// mov dx, 0x3f8; mov al, 'k'; out dx, al; sti; hlt: halted for good with nothing pending, so a
/// machine resumed from it runs no instruction before a second suspend.
const PRINT_THEN_STI_HALT: [u8; 9] = [0x66, 0xba, 0xf8, 0x03, 0xb0, 0x6b, 0xee, 0xfb, 0xf4];
/// Only a hung guest gets here.
const LIMIT: Duration = Duration::from_secs(60);
const MEMORY_MIB: usize = 64;

/// A sink whose bytes the test can still read after the machine took it.
#[derive(Clone, Default)]
struct Shared {
    bytes: Arc<StdMutex<Vec<u8>>>,
    finished: Arc<AtomicBool>,
}

impl SnapshotSink for Shared {
    fn write(&mut self, bytes: &[u8]) -> Result<(), SnapshotError> {
        self.bytes.lock().unwrap().extend_from_slice(bytes);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), SnapshotError> {
        self.finished.store(true, Ordering::SeqCst);
        Ok(())
    }
}

/// A source that records whether the restore declared it consumed.
struct Consumed {
    inner: MemorySnapshot,
    finished: Arc<AtomicBool>,
}

impl SnapshotSource for Consumed {
    fn read(&mut self, buffer: &mut [u8]) -> Result<usize, SnapshotError> {
        self.inner.read(buffer)
    }

    fn finish(&mut self) -> Result<(), SnapshotError> {
        self.finished.store(true, Ordering::SeqCst);
        Ok(())
    }
}

struct Run {
    exit: ExitReason,
    output: Vec<u8>,
}

fn config(kernel: &[u8], jit: JitMode) -> MachineConfig {
    MachineConfig::new()
        .clock(ClockMode::Virtual)
        .rng(false)
        .kernel(fake_bzimage(kernel))
        .memory_mib(MEMORY_MIB)
        .jit(jit)
        .reboot(false)
}

/// Starts `config`; once the console shows `suspend_after` (if given) suspends the machine.
fn run(config: MachineConfig, suspend_after: Option<u8>) -> Run {
    let mut machine = EmulatedMachine::new(config).expect("valid config");
    let output = Arc::new(StdMutex::new(Vec::new()));
    let sink = output.clone();
    machine
        .console()
        .on_output(move |bytes| sink.lock().unwrap().extend_from_slice(bytes));
    let handle = machine.stop_handle();
    machine.start().expect("starts");
    let deadline = Instant::now() + LIMIT;
    if let Some(marker) = suspend_after {
        while !output.lock().unwrap().contains(&marker) {
            assert!(
                Instant::now() < deadline,
                "the guest never printed its marker"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        handle.suspend();
    }
    let watchdog = {
        let handle = handle.clone();
        std::thread::spawn(move || {
            std::thread::sleep(LIMIT);
            handle.stop();
        })
    };
    let exit = machine.wait();
    drop(watchdog);
    let output = output.lock().unwrap().clone();
    Run { exit, output }
}

fn suspend_mid_checksum(config: MachineConfig) -> (Vec<u8>, Vec<u8>) {
    let sink = Shared::default();
    let run = run(config.suspend_to(sink.clone()), Some(STARTED));
    assert_eq!(run.exit, ExitReason::Suspended);
    assert_eq!(
        run.output,
        [STARTED],
        "the guest finished before the suspend; lengthen its loop"
    );
    assert!(sink.finished.load(Ordering::SeqCst));
    let bytes = sink.bytes.lock().unwrap().clone();
    (bytes, run.output)
}

fn resume(config: MachineConfig, bytes: Vec<u8>) -> (Run, bool) {
    let finished = Arc::new(AtomicBool::new(false));
    let source = Consumed {
        inner: MemorySnapshot::new(bytes),
        finished: finished.clone(),
    };
    let run = run(config.resume_from(source), None);
    (run, finished.load(Ordering::SeqCst))
}

/// What `CHECKSUM_GUEST` prints when nothing interrupts it. A constant rather than a reference
/// run per test: each run of the loop costs seconds on the interpreter, and nextest runs every
/// test in its own process, so nothing could share one. If the guest changes,
/// `the_checksum_guest_prints_its_known_result` prints the new value.
const EXPECTED_CHECKSUM_OUTPUT: &[u8; CHECKSUM_OUTPUT_BYTES] = b"SE9AB5B3888721597\n";

/// A guest that computes for a while and what it prints.
#[derive(Clone, Copy)]
struct Computation {
    kernel: &'static [u8],
    output: &'static [u8; CHECKSUM_OUTPUT_BYTES],
}

const CHECKSUM: Computation = Computation {
    kernel: &CHECKSUM_GUEST,
    output: EXPECTED_CHECKSUM_OUTPUT,
};
const ROUNDED: Computation = Computation {
    kernel: &ROUNDED_GUEST,
    output: b"SBC2B12A17836607F\n",
};

/// `CHECKSUM` for the JIT. The x87 instructions make three helper calls a round, so with all code
/// in the host MMU's VM it takes 30 million exits, a minute or more: there it runs fewer rounds, and
/// the interpreter says what they come to.
#[cfg(feature = "jit")]
fn checksum_under_the_jit() -> Computation {
    use crate::testkit::{fewer_rounds, test_host_mmu_mode};
    const ROUNDS_IN_THE_VM: u32 = 500_000;
    /// The immediate of `mov r8d, 10000000`.
    const ROUNDS_AT: core::ops::Range<usize> = 32..36;
    if test_host_mmu_mode() != crate::HostMmuMode::On {
        return CHECKSUM;
    }
    let mut kernel = CHECKSUM_GUEST;
    assert_eq!(kernel[ROUNDS_AT], 10_000_000u32.to_le_bytes());
    let rounds = ROUNDS_IN_THE_VM / fewer_rounds() as u32;
    kernel[ROUNDS_AT].copy_from_slice(&rounds.to_le_bytes());
    let kernel = Box::leak(Box::new(kernel));
    let reference = run(config(kernel, JitMode::Off), None);
    assert_eq!(reference.exit, ExitReason::Shutdown);
    let output: [u8; CHECKSUM_OUTPUT_BYTES] = reference.output.try_into().expect("its output");
    Computation {
        kernel,
        output: Box::leak(Box::new(output)),
    }
}

fn assert_uninterrupted_result(guest: Computation, jit: JitMode) {
    let run = run(config(guest.kernel, jit), None);
    assert_eq!(run.exit, ExitReason::Shutdown, "{jit:?}");
    assert_eq!(
        String::from_utf8_lossy(&run.output),
        String::from_utf8_lossy(guest.output),
        "{jit:?}"
    );
}

#[test]
fn the_checksum_guest_prints_its_known_result() {
    assert_uninterrupted_result(CHECKSUM, JitMode::Off);
}

#[test]
fn the_rounded_guest_prints_its_known_result() {
    assert_uninterrupted_result(ROUNDED, JitMode::Off);
}

#[cfg(feature = "jit")]
#[test]
fn the_checksum_guest_prints_its_known_result_under_the_jit() {
    let _turn = crate::jit::serialize_jit_tests();
    assert_uninterrupted_result(checksum_under_the_jit(), JitMode::Auto);
    assert_uninterrupted_result(ROUNDED, JitMode::Auto);
}

fn suspend_and_resume_mid_computation(guest: Computation, jit: JitMode) {
    let (snapshot, before) = suspend_mid_checksum(config(guest.kernel, jit));
    let (after, consumed) = resume(config(guest.kernel, jit), snapshot);
    assert_eq!(after.exit, ExitReason::Shutdown, "{jit:?}");
    assert!(consumed, "the source was not told the restore finished");
    let mut whole = before;
    whole.extend_from_slice(&after.output);
    assert_eq!(
        String::from_utf8_lossy(&whole),
        String::from_utf8_lossy(guest.output),
        "{jit:?}"
    );
}

#[test]
fn a_machine_suspended_mid_computation_resumes_to_the_result_an_uninterrupted_one_gets() {
    suspend_and_resume_mid_computation(CHECKSUM, JitMode::Off);
}

// Without the `jit` feature `JitMode::Auto` is the interpreter, which the test above covers.
#[cfg(feature = "jit")]
#[test]
fn a_machine_suspended_mid_computation_under_the_jit_resumes_to_the_same_result() {
    let _turn = crate::jit::serialize_jit_tests();
    suspend_and_resume_mid_computation(checksum_under_the_jit(), JitMode::Auto);
}

/// `Cpu::mxcsr` lacks the flags raised since the host's floating point was armed: a snapshot
/// taken then would lose them.
#[cfg(feature = "jit")]
#[test]
fn a_suspend_in_a_rounded_float_loop_keeps_the_sticky_flags_and_the_rounding_mode() {
    let _turn = crate::jit::serialize_jit_tests();
    suspend_and_resume_mid_computation(ROUNDED, JitMode::Auto);
}

/// The interpreter's snapshot resumes under the JIT and the other way round: the snapshot
/// carries no generated code.
#[cfg(feature = "jit")]
fn resume_with_the_other_engine(taken: JitMode, resumed: JitMode) {
    let _turn = crate::jit::serialize_jit_tests();
    let guest = checksum_under_the_jit();
    let (snapshot, mut whole) = suspend_mid_checksum(config(guest.kernel, taken));
    let (after, _) = resume(config(guest.kernel, resumed), snapshot);
    assert_eq!(after.exit, ExitReason::Shutdown);
    whole.extend_from_slice(&after.output);
    assert_eq!(whole, guest.output, "{taken:?} then {resumed:?}");
}

#[cfg(feature = "jit")]
#[test]
fn an_interpreter_snapshot_resumes_under_the_jit() {
    resume_with_the_other_engine(JitMode::Off, JitMode::Auto);
}

#[cfg(feature = "jit")]
#[test]
fn a_jit_snapshot_resumes_on_the_interpreter() {
    resume_with_the_other_engine(JitMode::Auto, JitMode::Off);
}

/// The native engine runs vCPUs on threads, the WebKit one time-shares them: a snapshot from
/// either resumes in the other.
fn move_between_smp_modes(taken: SmpMode, resumed: SmpMode) {
    const CPUS: usize = 2;
    let smp = |mode: SmpMode| {
        config(&CHECKSUM_GUEST, JitMode::Off)
            .cpus(CPUS)
            .smp(mode)
            .clock(if mode == SmpMode::Threads {
                ClockMode::Realtime
            } else {
                ClockMode::Virtual
            })
    };
    let (snapshot, mut whole) = suspend_mid_checksum(smp(taken));
    let (after, _) = resume(smp(resumed), snapshot);
    assert_eq!(
        after.exit,
        ExitReason::Shutdown,
        "{taken:?} then {resumed:?}"
    );
    whole.extend_from_slice(&after.output);
    assert_eq!(
        whole, EXPECTED_CHECKSUM_OUTPUT,
        "{taken:?} then {resumed:?}"
    );
}

#[test]
fn a_snapshot_moves_from_threaded_to_time_shared_vcpus() {
    move_between_smp_modes(SmpMode::Threads, SmpMode::Timeshare);
}

#[test]
fn a_snapshot_moves_from_time_shared_to_threaded_vcpus() {
    move_between_smp_modes(SmpMode::Timeshare, SmpMode::Threads);
}

/// Every device a machine can have, so the byte comparison below covers each one's state.
fn every_device(kernel: &[u8]) -> MachineConfig {
    config(kernel, JitMode::Off)
        .disk(Disk::memory(vec![0; 1 << 20]))
        .net([2, 0, 0, 0, 0, 1])
        .tpm(true)
        .key_value_store(MemoryKeyValueStore::new())
        .display(DisplayMode::Framebuffer)
        .input(true)
        .rng(true)
        .random_seed(1)
}

/// What is saved is exactly what is restored: a machine resumed from a snapshot and suspended
/// again before it runs anything gives the same bytes. A field the restore misses, or one
/// `settle` changes, shows up here.
#[test]
fn resuming_and_suspending_again_without_running_gives_the_same_snapshot() {
    resume_and_suspend_again(every_device);
}

/// The same with the legacy-free input of a modern machine: the EHCI controller and its USB
/// keyboard and tablet in place of virtio input.
#[test]
fn a_machine_with_usb_resumes_and_suspends_again_to_the_same_snapshot() {
    resume_and_suspend_again(|kernel| every_device(kernel).usb(true));
}

fn resume_and_suspend_again(machine: fn(&[u8]) -> MachineConfig) {
    let first = Shared::default();
    let run = run(
        machine(&PRINT_THEN_STI_HALT).suspend_to(first.clone()),
        Some(b'k'),
    );
    assert_eq!(run.exit, ExitReason::Suspended);
    let first = first.bytes.lock().unwrap().clone();
    let second = Shared::default();
    let config = machine(&PRINT_THEN_STI_HALT)
        .resume_from(MemorySnapshot::new(first.clone()))
        .suspend_to(second.clone());
    let mut machine = EmulatedMachine::new(config).unwrap();
    // Before the start: the resumed vCPU is halted with nothing pending, so the run notices the
    // request before anything executes.
    machine.suspend();
    machine.start().unwrap();
    assert_eq!(machine.wait(), ExitReason::Suspended);
    let second = without_ids(second.bytes.lock().unwrap().clone());
    let first = without_ids(first);
    assert_eq!(first.len(), second.len());
    let differs = first.iter().zip(&second).position(|(a, b)| a != b);
    assert_eq!(
        differs, None,
        "the snapshots differ from byte {differs:?} on"
    );
}

#[test]
fn a_snapshot_of_another_machine_is_refused_before_anything_runs() {
    let (snapshot, _) = suspend_mid_checksum(config(&CHECKSUM_GUEST, JitMode::Off));
    let (run, consumed) = resume(
        config(&CHECKSUM_GUEST, JitMode::Off).memory_mib(MEMORY_MIB * 2),
        snapshot,
    );
    let ExitReason::ResumeFailed(message) = run.exit else {
        panic!("resumed into a bigger machine: {:?}", run.exit);
    };
    assert!(message.contains("another machine"), "{message}");
    assert!(run.output.is_empty());
    assert!(
        !consumed,
        "a failed restore told the host to drop the snapshot"
    );
}

#[test]
fn a_damaged_snapshot_is_refused_and_nothing_runs() {
    let (snapshot, _) = suspend_mid_checksum(config(&CHECKSUM_GUEST, JitMode::Off));
    for damage in [
        |bytes: &mut Vec<u8>| bytes.truncate(bytes.len() / 2),
        |bytes: &mut Vec<u8>| {
            let middle = bytes.len() / 2;
            bytes[middle] ^= 1;
        },
        |bytes: &mut Vec<u8>| bytes.push(0),
    ] {
        let mut bytes = snapshot.clone();
        damage(&mut bytes);
        let (run, consumed) = resume(config(&CHECKSUM_GUEST, JitMode::Off), bytes);
        assert!(
            matches!(run.exit, ExitReason::ResumeFailed(_)),
            "{:?}",
            run.exit
        );
        assert!(run.output.is_empty());
        assert!(!consumed);
    }
}

#[test]
fn a_check_of_a_resume_says_what_the_resume_would_and_keeps_the_snapshot() {
    let (snapshot, _) = suspend_mid_checksum(config(&CHECKSUM_GUEST, JitMode::Off));
    let check = |config: MachineConfig, bytes: Vec<u8>| {
        let finished = Arc::new(AtomicBool::new(false));
        let source = Consumed {
            inner: MemorySnapshot::new(bytes),
            finished: finished.clone(),
        };
        let machine = EmulatedMachine::new(config.resume_from(source)).unwrap();
        let console = machine.console();
        let reason = machine.check_resume();
        assert_eq!(
            console.read(&mut [0; 16], Some(Duration::ZERO)),
            0,
            "the guest ran"
        );
        assert!(
            !finished.load(Ordering::SeqCst),
            "the snapshot was consumed"
        );
        reason
    };
    let machine = || config(&CHECKSUM_GUEST, JitMode::Off);
    assert_eq!(check(machine(), snapshot.clone()), ExitReason::Stopped);
    let mut damaged = snapshot.clone();
    let middle = damaged.len() / 2;
    damaged[middle] ^= 1;
    for (config, bytes) in [
        (machine(), damaged),
        (machine().memory_mib(MIN_MEMORY_MIB * 2 + 1), snapshot),
    ] {
        assert!(matches!(check(config, bytes), ExitReason::ResumeFailed(_)));
    }
    let nothing = EmulatedMachine::new(machine()).unwrap().check_resume();
    assert!(matches!(nothing, ExitReason::ResumeFailed(_)));
}

/// A build from before `Queue::next_used` wrote another layout tag for its virtqueues. What
/// follows the tag does not matter: nothing past it is read.
#[test]
fn a_snapshot_with_an_older_layout_is_refused_and_kept() {
    fn tag(fields: &str) -> [u8; 4] {
        let hash = format!("Queue{{{fields}}}")
            .bytes()
            .fold(0x811c_9dc5u32, |hash, byte| {
                (hash ^ byte as u32).wrapping_mul(0x0100_0193)
            });
        hash.to_le_bytes()
    }
    const BEFORE: &str = "size,enabled,desc,avail,used,last_avail";
    const AFTER: &str = "broken,interrupt_due,indirect_desc,event_idx";
    let current = tag(&format!("{BEFORE},next_used,{AFTER}"));
    let older = tag(&format!("{BEFORE},{AFTER}"));
    let (mut snapshot, _) = suspend_mid_checksum(config(&CHECKSUM_GUEST, JitMode::Off));
    let at = snapshot
        .windows(4)
        .position(|bytes| bytes == current)
        .expect("a virtqueue in the snapshot");
    snapshot[at..at + 4].copy_from_slice(&older);
    let (run, consumed) = resume(config(&CHECKSUM_GUEST, JitMode::Off), snapshot);
    let ExitReason::ResumeFailed(message) = run.exit else {
        panic!("resumed an older layout: {:?}", run.exit);
    };
    assert!(
        message.contains("Queue is laid out differently")
            && message.contains("it comes from another build"),
        "{message}"
    );
    assert!(run.output.is_empty(), "the guest ran");
    assert!(!consumed, "the older build can still resume it");
}

#[test]
fn suspend_without_a_sink_is_a_plain_stop() {
    let run = run(config(&CHECKSUM_GUEST, JitMode::Off), Some(STARTED));
    assert_eq!(run.exit, ExitReason::Stopped);
}

#[test]
fn suspend_and_resume_refuse_verify_jit() {
    let config = config(&CHECKSUM_GUEST, JitMode::Off)
        .verify_jit(true)
        .suspend_to(Shared::default());
    assert!(matches!(
        EmulatedMachine::new(config),
        Err(Error::BadConfig(_))
    ));
}

/// Where a format-2 header keeps the snapshot's id, then its parent's.
const ID_AT: usize = MAGIC.len() + 4 + 1;
const IDS_END: usize = ID_AT + 32;

/// `bytes` with the id and parent fields blanked and without the checksum, which covers them:
/// two snapshots of one state differ only there.
fn without_ids(mut bytes: Vec<u8>) -> Vec<u8> {
    bytes[ID_AT..IDS_END].fill(0);
    bytes.truncate(bytes.len() - 4);
    bytes
}

/// Fills 32 pages at 4 MiB with 0x11 and prints '1'; spins long enough for a checkpoint; then
/// rewrites four of them with a pattern, zeroes one, stores one byte into another and adds to a
/// fifth with a locked instruction, prints '2', and halts for good with nothing pending.
///
/// ```text
/// mov dx, 0x3f8; mov edi, 0x400000; mov ecx, 16384; movabs rax, 0x1111111111111111; rep stosq
/// mov al, '1'; out dx, al; mov ecx, 30000000; 2: dec ecx; jnz 2b
/// mov edi, 0x410000; mov ecx, 2048; movabs rbx, 0x9e3779b97f4a7c15; mov rax, rbx
/// 3: mov [rdi], rax; add rax, rbx; add rdi, 8; dec ecx; jnz 3b
/// mov edi, 0x404000; mov ecx, 512; xor eax, eax; rep stosq
/// mov edi, 0x40c123; mov byte ptr [rdi], 0x5a; mov edi, 0x40d008; lock add qword ptr [rdi], 7
/// mov al, '2'; out dx, al; sti; hlt
/// ```
const DELTA_GUEST: [u8; 114] = [
    0x66, 0xba, 0xf8, 0x03, 0xbf, 0x00, 0x00, 0x40, 0x00, 0xb9, 0x00, 0x40, 0x00, 0x00, 0x48, 0xb8,
    0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0xf3, 0x48, 0xab, 0xb0, 0x31, 0xee, 0xb9, 0x80,
    0xc3, 0xc9, 0x01, 0xff, 0xc9, 0x75, 0xfc, 0xbf, 0x00, 0x00, 0x41, 0x00, 0xb9, 0x00, 0x08, 0x00,
    0x00, 0x48, 0xbb, 0x15, 0x7c, 0x4a, 0x7f, 0xb9, 0x79, 0x37, 0x9e, 0x48, 0x89, 0xd8, 0x48, 0x89,
    0x07, 0x48, 0x01, 0xd8, 0x48, 0x83, 0xc7, 0x08, 0xff, 0xc9, 0x75, 0xf2, 0xbf, 0x00, 0x40, 0x40,
    0x00, 0xb9, 0x00, 0x02, 0x00, 0x00, 0x31, 0xc0, 0xf3, 0x48, 0xab, 0xbf, 0x23, 0xc1, 0x40, 0x00,
    0xc6, 0x07, 0x5a, 0xbf, 0x08, 0xd0, 0x40, 0x00, 0xf0, 0x48, 0x83, 0x07, 0x07, 0xb0, 0x32, 0xee,
    0xfb, 0xf4,
];

/// A machine that is running, and what its console printed so far.
struct Running {
    machine: EmulatedMachine,
    output: Arc<StdMutex<Vec<u8>>>,
    handle: StopHandle,
}

fn start(config: MachineConfig) -> Running {
    let mut machine = EmulatedMachine::new(config).expect("valid config");
    let output = Arc::new(StdMutex::new(Vec::new()));
    let sink = output.clone();
    machine
        .console()
        .on_output(move |bytes| sink.lock().unwrap().extend_from_slice(bytes));
    let handle = machine.stop_handle();
    machine.start().expect("starts");
    Running {
        machine,
        output,
        handle,
    }
}

impl Running {
    fn wait_for(&self, marker: u8) {
        let deadline = Instant::now() + LIMIT;
        while !self.output.lock().unwrap().contains(&marker) {
            assert!(
                Instant::now() < deadline,
                "the guest never printed {marker}"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn output(&self) -> Vec<u8> {
        self.output.lock().unwrap().clone()
    }

    /// Takes a checkpoint and waits for it.
    fn checkpoint(&self) -> Result<(SnapshotInfo, Vec<u8>), SnapshotError> {
        self.checkpoint_and(|| ())
    }

    /// The same, with `then` called before the machine runs on.
    fn checkpoint_and(
        &self,
        then: impl FnOnce() + Send + 'static,
    ) -> Result<(SnapshotInfo, Vec<u8>), SnapshotError> {
        let sink = Shared::default();
        let (answer, answered) = std::sync::mpsc::channel();
        self.handle.checkpoint(sink.clone(), move |result| {
            then();
            answer.send(result).unwrap();
        });
        let info = answered
            .recv_timeout(LIMIT)
            .expect("the checkpoint was answered")?;
        assert!(sink.finished.load(Ordering::SeqCst));
        let bytes = sink.bytes.lock().unwrap().clone();
        Ok((info, bytes))
    }
}

fn chain(snapshots: &[&Vec<u8>]) -> Vec<Box<dyn SnapshotSource>> {
    snapshots
        .iter()
        .map(|bytes| Box::new(MemorySnapshot::new((*bytes).clone())) as Box<dyn SnapshotSource>)
        .collect()
}

/// A checkpoint, a delta after the guest rewrote some pages, and a suspend of the same moment:
/// the chain of the two checkpoints, resumed and suspended again before anything runs, gives the
/// suspend's bytes. Every write the delta missed, or a page it restored wrongly, shows up. The
/// dirty-log check runs too, so a store path that skips the log fails the second checkpoint.
#[test]
fn a_delta_chain_restores_exactly_the_machine_it_was_taken_from() {
    for (jit, cpus) in [(JitMode::Off, 1), (JitMode::Auto, 1), (JitMode::Off, 2)] {
        let _turn = (jit != JitMode::Off).then(crate::jit::serialize_jit_tests);
        let machine = || {
            config(&DELTA_GUEST, jit)
                .cpus(cpus)
                .smp(SmpMode::Timeshare)
                .check_dirty_tracking(true)
        };
        let suspended = Shared::default();
        let running = start(machine().suspend_to(suspended.clone()));
        running.wait_for(b'1');
        let (base, base_bytes) = running.checkpoint().expect("the first checkpoint");
        assert_eq!(base.parent, None, "the first checkpoint is full");
        assert!(
            !running.output().contains(&b'2'),
            "the guest finished before the checkpoint; lengthen its loop"
        );
        running.wait_for(b'2');
        // Asked for while the checkpoint still holds the machine: the guest may have `sti; hlt`
        // to run yet, and a later suspend would be of another moment.
        let handle = running.handle.clone();
        let (delta, delta_bytes) = running
            .checkpoint_and(move || handle.suspend())
            .expect("the delta");
        assert_eq!(delta.parent, Some(base.id), "{jit:?} {cpus}");
        let mut running = running;
        assert_eq!(running.machine.wait(), ExitReason::Suspended);
        let suspended = suspended.bytes.lock().unwrap().clone();

        // Resumed and suspended at once: through the same `settle` both ways, which re-anchors
        // the inactive vCPUs' counters, so the two are compared after it.
        let resume_then_suspend = |sources: Vec<Box<dyn SnapshotSource>>| {
            let again = Shared::default();
            let mut resumed = EmulatedMachine::new(
                machine()
                    .resume_from_chain(sources)
                    .suspend_to(again.clone()),
            )
            .unwrap();
            resumed.suspend();
            resumed.start().unwrap();
            assert_eq!(resumed.wait(), ExitReason::Suspended);
            again.bytes.lock().unwrap().clone()
        };
        let again = resume_then_suspend(chain(&[&base_bytes, &delta_bytes]));
        let expected = resume_then_suspend(chain(&[&suspended]));
        if cpus == 1 {
            assert_eq!(without_ids(expected.clone()), without_ids(suspended));
        }
        assert_eq!(again.len(), expected.len(), "{jit:?} {cpus}");
        let (again, expected) = (without_ids(again), without_ids(expected));
        let differs = again.iter().zip(&expected).position(|(a, b)| a != b);
        assert_eq!(
            differs, None,
            "{jit:?} {cpus}: differs from byte {differs:?} on"
        );
    }
}

/// Checkpoints taken during the computation change nothing the guest computes, and the chain of
/// them resumes to the same result, on threads and time-shared, with the interpreter and the JIT.
/// One test per configuration so nextest runs them side by side.
fn checkpoint_a_computation(guest: Computation, jit: JitMode, cpus: usize, smp: SmpMode) {
    let _turn = (jit != JitMode::Off).then(crate::jit::serialize_jit_tests);
    let machine = || {
        config(guest.kernel, jit)
            .cpus(cpus)
            .smp(smp)
            .clock(if smp == SmpMode::Threads {
                ClockMode::Realtime
            } else {
                ClockMode::Virtual
            })
            .check_dirty_tracking(true)
    };
    let mut running = start(machine());
    running.wait_for(STARTED);
    let mut taken = Vec::new();
    for _ in 0..3 {
        taken.push(running.checkpoint().expect("a checkpoint"));
    }
    assert_eq!(
        running.output(),
        [STARTED],
        "the guest finished before the checkpoints; lengthen its loop"
    );
    for pair in taken.windows(2) {
        assert_eq!(pair[1].0.parent, Some(pair[0].0.id));
    }
    assert_eq!(running.machine.wait(), ExitReason::Shutdown);
    assert_eq!(running.output(), guest.output, "{jit:?} {cpus} {smp:?}");

    let snapshots: Vec<&Vec<u8>> = taken.iter().map(|(_, bytes)| bytes).collect();
    let resumed = run(machine().resume_from_chain(chain(&snapshots)), None);
    assert_eq!(resumed.exit, ExitReason::Shutdown, "{jit:?} {cpus} {smp:?}");
    let mut whole = vec![STARTED];
    whole.extend_from_slice(&resumed.output);
    assert_eq!(whole, guest.output, "{jit:?} {cpus} {smp:?}");
}

#[test]
fn checkpoints_leave_an_interpreted_computation_alone_and_its_chain_resumes_it() {
    checkpoint_a_computation(CHECKSUM, JitMode::Off, 1, SmpMode::Auto);
}

#[cfg(feature = "jit")]
#[test]
fn checkpoints_leave_a_jit_computation_alone_and_its_chain_resumes_it() {
    checkpoint_a_computation(checksum_under_the_jit(), JitMode::Auto, 1, SmpMode::Auto);
}

#[cfg(feature = "jit")]
#[test]
fn delta_checkpoints_of_a_rounded_float_loop_keep_the_sticky_flags_and_the_rounding_mode() {
    checkpoint_a_computation(ROUNDED, JitMode::Auto, 1, SmpMode::Auto);
    checkpoint_a_computation(ROUNDED, JitMode::Auto, 2, SmpMode::Threads);
}

#[test]
fn checkpoints_leave_a_time_shared_computation_alone_and_its_chain_resumes_it() {
    checkpoint_a_computation(CHECKSUM, JitMode::Off, 2, SmpMode::Timeshare);
}

#[test]
fn checkpoints_leave_a_threaded_computation_alone_and_its_chain_resumes_it() {
    checkpoint_a_computation(CHECKSUM, JitMode::Off, 2, SmpMode::Threads);
}

#[cfg(feature = "jit")]
#[test]
fn checkpoints_leave_a_threaded_jit_computation_alone_and_its_chain_resumes_it() {
    checkpoint_a_computation(checksum_under_the_jit(), JitMode::Auto, 2, SmpMode::Threads);
}

/// A chain whose pieces do not fit together is refused before anything runs.
#[test]
fn a_chain_that_does_not_fit_together_is_refused() {
    let running = start(config(&DELTA_GUEST, JitMode::Off));
    running.wait_for(b'1');
    let (_, first) = running.checkpoint().unwrap();
    let (_, second) = running.checkpoint().unwrap();
    let (_, third) = running.checkpoint().unwrap();
    running.handle.stop();
    for (pieces, why) in [
        (vec![&second], "must be restored before it"),
        (vec![&first, &first], "not a delta"),
        (vec![&first, &third], "is a delta of"),
    ] {
        let resumed = run(
            config(&DELTA_GUEST, JitMode::Off).resume_from_chain(chain(&pieces)),
            None,
        );
        let ExitReason::ResumeFailed(message) = &resumed.exit else {
            panic!("resumed: {:?}", resumed.exit);
        };
        assert!(message.contains(why), "{message}");
        assert!(resumed.output.is_empty());
    }
}

/// A sink that refuses every write.
struct Refusing;

impl SnapshotSink for Refusing {
    fn write(&mut self, _: &[u8]) -> Result<(), SnapshotError> {
        Err(SnapshotError("disk full".into()))
    }

    fn finish(&mut self) -> Result<(), SnapshotError> {
        Err(SnapshotError("disk full".into()))
    }
}

/// A checkpoint that fails changes nothing: the machine runs on, and the next delta is against
/// the last checkpoint that was written.
#[test]
fn a_failed_checkpoint_leaves_the_machine_running_and_the_chain_intact() {
    let mut running = start(config(&CHECKSUM_GUEST, JitMode::Off));
    running.wait_for(STARTED);
    let (first, _) = running.checkpoint().unwrap();
    let (answer, answered) = std::sync::mpsc::channel();
    running
        .handle
        .checkpoint(Refusing, move |result| answer.send(result).unwrap());
    let refused = answered.recv_timeout(LIMIT).unwrap();
    assert!(refused.unwrap_err().0.contains("disk full"));
    let (second, _) = running.checkpoint().unwrap();
    assert_eq!(second.parent, Some(first.id));
    assert_eq!(running.machine.wait(), ExitReason::Shutdown);
    assert_eq!(running.output(), EXPECTED_CHECKSUM_OUTPUT);
}

/// A checkpoint asked for from the callback of the one before (so while the machine is paused
/// for it) is taken too, as its child, and the machine runs on to its result.
#[test]
fn a_checkpoint_asked_for_while_one_is_written_is_taken_too() {
    let mut running = start(config(&CHECKSUM_GUEST, JitMode::Off));
    running.wait_for(STARTED);
    let (answer, answered) = std::sync::mpsc::channel();
    let handle = running.handle.clone();
    let second_answer = answer.clone();
    running.handle.checkpoint(Shared::default(), move |first| {
        handle.checkpoint(Shared::default(), move |second| {
            second_answer.send(second).unwrap()
        });
        answer.send(first).unwrap();
    });
    let first = answered.recv_timeout(LIMIT).unwrap().unwrap();
    let second = answered.recv_timeout(LIMIT).unwrap().unwrap();
    assert_eq!(second.parent, Some(first.id));
    assert_eq!(running.machine.wait(), ExitReason::Shutdown);
    assert_eq!(running.output(), EXPECTED_CHECKSUM_OUTPUT);
    // And one asked for once the machine is gone is answered at once.
    let (answer, answered) = std::sync::mpsc::channel();
    running.handle.checkpoint(Shared::default(), move |result| {
        answer.send(result).unwrap()
    });
    assert!(answered.recv_timeout(LIMIT).unwrap().is_err());
}

/// A checkpoint asked for while the machine stops is answered, with an error, and the stop is a
/// stop.
#[test]
fn a_checkpoint_that_meets_a_stop_is_refused() {
    let mut machine = EmulatedMachine::new(config(&CHECKSUM_GUEST, JitMode::Off)).unwrap();
    let (answer, answered) = std::sync::mpsc::channel();
    machine
        .stop_handle()
        .checkpoint(Shared::default(), move |result| {
            answer.send(result).unwrap()
        });
    machine.stop();
    machine.start().unwrap();
    assert_eq!(machine.wait(), ExitReason::Stopped);
    assert!(answered.recv_timeout(LIMIT).unwrap().is_err());
}

/// What the builds before delta snapshots wrote (format 1: no id, every non-zero page raw), from
/// the stopped vCPUs of a harness.
fn save_format_1(cpus: &mut [Cpu], sink: &mut dyn SnapshotSink) {
    let guest_ns = cpus[0].now_ns();
    cpus[0].pmu_park();
    let shape = shape(cpus);
    let mut w = Writer::new(sink);
    w.bytes(MAGIC).unwrap();
    w.u32(FORMAT_VERSION_RAW_PAGES).unwrap();
    shape.save(&mut w).unwrap();
    w.u64(guest_ns).unwrap();
    w.len(cpus.len()).unwrap();
    for cpu in cpus.iter() {
        cpu.save(&mut w).unwrap();
    }
    w.u64(cpus[0].rng_state).unwrap();
    cpus[0].dev.lock().save(&mut w).unwrap();
    let ram = &cpus[0].ram;
    w.len(ram.len()).unwrap();
    let pages = ram.len() / PAGE_BYTES;
    for group in (0..pages).step_by(PAGES_PER_GROUP) {
        let end = (group + PAGES_PER_GROUP).min(pages);
        let present = (group..end)
            .filter(|&page| !is_filled_with(page_bytes(ram, page), 0))
            .fold(0u64, |bits, page| bits | 1 << (page - group));
        w.u64(present).unwrap();
        for page in group..end {
            if present & 1 << (page - group) != 0 {
                w.bytes(page_bytes(ram, page)).unwrap();
            }
        }
    }
    w.finish().unwrap();
}

/// mov rax, 0x1234; hlt
const SET_RAX_THEN_HALT: [u8; 8] = [0x48, 0xc7, 0xc0, 0x34, 0x12, 0x00, 0x00, 0xf4];

fn harness_ram(cpu: &Cpu) -> Vec<u8> {
    cpu.ram[0..cpu.ram.len()].to_vec()
}

/// Snapshots written before format 2 still resume.
#[test]
fn a_format_1_snapshot_still_loads() {
    let mut taken = crate::testkit::Harness::new(&SET_RAX_THEN_HALT);
    taken.run_to_halt();
    taken.write(0x40_0000, b"written before the upgrade");
    let mut bytes = MemorySnapshot::default();
    save_format_1(core::slice::from_mut(&mut taken.cpu), &mut bytes);
    let mut source = MemorySnapshot::new(bytes.bytes.clone());
    assert_eq!(
        read_snapshot_info(&mut source).unwrap(),
        SnapshotInfo {
            version: 1,
            id: SnapshotId::default(),
            parent: None
        }
    );
    let mut into = crate::testkit::Harness::new(&[crate::testkit::HLT]);
    let mut sources: Vec<Box<dyn SnapshotSource>> =
        vec![Box::new(MemorySnapshot::new(bytes.bytes))];
    let (info, parent_capable) =
        restore(core::slice::from_mut(&mut into.cpu), false, &mut sources).unwrap();
    assert_eq!(info.version, 1);
    assert!(
        !parent_capable,
        "a format-1 snapshot has no id to be a parent by"
    );
    assert_eq!(into.cpu.gpr[crate::testkit::RAX], 0x1234);
    assert_eq!(harness_ram(&into.cpu), harness_ram(&taken.cpu));
}

/// xorshift64*: deterministic noise for the page contents below.
fn noise(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

/// Rounds of device-style writes of every kind of page (zero, one byte repeated, compressible,
/// random, a few bytes), each followed by a delta; the chain restores the same RAM every time.
#[test]
fn random_page_writes_survive_a_long_delta_chain() {
    let mut machine = crate::testkit::Harness::new(&[crate::testkit::HLT]);
    let mut state = 0x5eed_u64;
    let mut snapshots: Vec<Vec<u8>> = Vec::new();
    let pages_in_ram = machine.cpu.ram.len() / PAGE_BYTES;
    for round in 0..8 {
        if round > 0 {
            let pages = machine.cpu.page_has_code.clone();
            let mut mem = crate::dev::guestmem::GuestMem::for_pages(&mut machine.cpu.ram, &pages);
            for _ in 0..40 {
                let page = (noise(&mut state) as usize % pages_in_ram) as u64;
                let mut bytes = vec![0u8; PAGE_BYTES];
                match noise(&mut state) % 5 {
                    0 => {}
                    1 => bytes.fill(noise(&mut state) as u8),
                    2 => {
                        for (index, byte) in bytes.iter_mut().enumerate() {
                            *byte = (index / 13) as u8;
                        }
                    }
                    3 => bytes
                        .iter_mut()
                        .for_each(|byte| *byte = noise(&mut state) as u8),
                    _ => {
                        let at = noise(&mut state) as usize % (PAGE_BYTES - 4);
                        let mut current = vec![0; 4];
                        mem.read(page * PAGE_BYTES as u64 + at as u64, &mut current);
                        current[0] ^= 0xff;
                        assert!(mem.write(page * PAGE_BYTES as u64 + at as u64, &current));
                        continue;
                    }
                }
                assert!(mem.write(page * PAGE_BYTES as u64, &bytes));
            }
        }
        let log = machine.cpu.page_has_code.dirty_log();
        let marked: u32 = (0..pages_in_ram.div_ceil(PAGES_PER_GROUP))
            .map(|word| log.word(word).count_ones())
            .sum();
        // Only what the forty writes touched (the in-place edits may land on a written page).
        assert!(marked <= 40, "round {round}: {marked} pages marked");
        let mut sink = MemorySnapshot::default();
        let cpus = core::slice::from_mut(&mut machine.cpu);
        let info = save(cpus, 0, false, &mut sink, SaveKind::Checkpoint).unwrap();
        unpark_after_save(cpus, 0, false);
        assert_eq!(info.parent.is_some(), round > 0);
        arm_dirty_log(cpus, info.id);
        snapshots.push(sink.bytes);

        let mut into = crate::testkit::Harness::new(&[crate::testkit::HLT]);
        let mut sources = chain(&snapshots.iter().collect::<Vec<_>>());
        restore(core::slice::from_mut(&mut into.cpu), false, &mut sources).unwrap();
        assert!(
            harness_ram(&into.cpu) == harness_ram(&machine.cpu),
            "round {round}: the restored RAM differs"
        );
    }
}

/// The persistent translation cache across a suspend: the suspend writes it to its store before
/// the snapshot (as the disks are flushed), the snapshot carries none of it, and the resumed
/// machine starts warm from the store and finishes with the uninterrupted result. Resuming
/// onto an empty store or one holding garbage is only colder.
#[cfg(feature = "jit")]
#[test]
fn a_suspend_saves_the_persistent_cache_and_the_resumed_machine_reuses_it() {
    use crate::jit_cache::MemoryJitCacheStore;
    let _turn = crate::jit::serialize_jit_tests();
    if !crate::jit::probe() {
        return;
    }
    const CACHE_BYTES: usize = 16 << 20;
    // Blocks of the direct tier are not kept, whatever the other tests run on.
    let on_the_soft_tier =
        || config(&CHECKSUM_GUEST, JitMode::On).host_mmu(crate::HostMmuMode::Off);
    let store = MemoryJitCacheStore::new();
    let (snapshot, before) =
        suspend_mid_checksum(on_the_soft_tier().jit_cache(store.clone(), CACHE_BYTES));
    assert!(
        store.image().is_some(),
        "the suspend did not save the cache"
    );
    let resumed_stores = [
        store.clone(),
        MemoryJitCacheStore::new(),
        MemoryJitCacheStore::with_image(vec![0x5a; 100]),
    ];
    for (case, resumed_store) in resumed_stores.into_iter().enumerate() {
        let mut machine = EmulatedMachine::new(
            on_the_soft_tier()
                .jit_cache(resumed_store, CACHE_BYTES)
                .resume_from(MemorySnapshot::new(snapshot.clone())),
        )
        .expect("valid config");
        let output = Arc::new(StdMutex::new(Vec::new()));
        let sink = output.clone();
        machine
            .console()
            .on_output(move |bytes| sink.lock().unwrap().extend_from_slice(bytes));
        let cache = machine.jit_cache().expect("a cache");
        machine.start().expect("starts");
        assert_eq!(machine.wait(), ExitReason::Shutdown, "case {case}");
        let mut whole = before.clone();
        whole.extend_from_slice(&output.lock().unwrap());
        assert_eq!(whole, EXPECTED_CHECKSUM_OUTPUT, "case {case}");
        let stats = cache.stats();
        assert_eq!(stats.hits > 0, case == 0, "case {case}: {stats:?}");
    }
}

/// Asks the first virtio disk (the function after the console, so the BAR at 0xc0008000) for a
/// flush, prints 'S', spins until the status byte is written, prints 'D' and halts.
///
/// ```text
/// mov dx, 0xcf8; mov eax, 0x80001004; out dx, eax; mov dx, 0xcfc; mov eax, 2; out dx, ax
///                            (slot 2's command register: memory space on)
/// mov r9d, 0x300000; mov ebx, 0xc0008000
/// mov dword [r9], 0x300c00; mov dword [r9+8], 16; mov dword [r9+12], 0x10001   (header, next 1)
/// mov dword [r9+16], 0x300d00; mov dword [r9+24], 1; mov dword [r9+28], 2      (status, write)
/// mov dword [r9+0x400], 0x10000; mov dword [r9+0xc00], 4; mov byte [r9+0xd00], 0xff
/// mov word [rbx+0x18], 4; mov dword [rbx+0x20], r9d; mov dword [rbx+0x28], 0x300400
/// mov dword [rbx+0x30], 0x300800; mov word [rbx+0x1c], 1; mov byte [rbx+0x14], 4 (DRIVER_OK)
/// mov word [rbx+0x3000], 0   (the doorbell)
/// mov dx, 0x3f8; mov al, 'S'; out dx, al
/// 2: pause; cmp byte [r9+0xd00], 0xff; je 2b
/// mov al, 'D'; out dx, al; cli; hlt
/// ```
const FLUSH_GUEST: [u8; 176] = [
    0x66, 0xba, 0xf8, 0x0c, 0xb8, 0x04, 0x10, 0x00, 0x80, 0xef, 0x66, 0xba, 0xfc, 0x0c, 0xb8, 0x02,
    0x00, 0x00, 0x00, 0x66, 0xef, 0x41, 0xb9, 0x00, 0x00, 0x30, 0x00, 0xbb, 0x00, 0x80, 0x00, 0xc0,
    0x41, 0xc7, 0x01, 0x00, 0x0c, 0x30, 0x00, 0x41, 0xc7, 0x41, 0x08, 0x10, 0x00, 0x00, 0x00, 0x41,
    0xc7, 0x41, 0x0c, 0x01, 0x00, 0x01, 0x00, 0x41, 0xc7, 0x41, 0x10, 0x00, 0x0d, 0x30, 0x00, 0x41,
    0xc7, 0x41, 0x18, 0x01, 0x00, 0x00, 0x00, 0x41, 0xc7, 0x41, 0x1c, 0x02, 0x00, 0x00, 0x00, 0x41,
    0xc7, 0x81, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x41, 0xc7, 0x81, 0x00, 0x0c, 0x00,
    0x00, 0x04, 0x00, 0x00, 0x00, 0x41, 0xc6, 0x81, 0x00, 0x0d, 0x00, 0x00, 0xff, 0x66, 0xc7, 0x43,
    0x18, 0x04, 0x00, 0x44, 0x89, 0x4b, 0x20, 0xc7, 0x43, 0x28, 0x00, 0x04, 0x30, 0x00, 0xc7, 0x43,
    0x30, 0x00, 0x08, 0x30, 0x00, 0x66, 0xc7, 0x43, 0x1c, 0x01, 0x00, 0xc6, 0x43, 0x14, 0x04, 0x66,
    0xc7, 0x83, 0x00, 0x30, 0x00, 0x00, 0x00, 0x00, 0x66, 0xba, 0xf8, 0x03, 0xb0, 0x53, 0xee, 0xf3,
    0x90, 0x41, 0x80, 0xb9, 0x00, 0x0d, 0x00, 0x00, 0xff, 0x74, 0xf4, 0xb0, 0x44, 0xee, 0xfa, 0xf4,
];

/// The disk is in the middle of the flush when the machine is suspended. The guest waits for the
/// completion, which has to be in its memory or in the snapshot: the worker that knew of it is
/// gone after the resume.
#[test]
fn a_suspend_during_a_disk_flush_does_not_lose_its_completion() {
    const TIME_FOR_THE_VCPUS_TO_STOP: Duration = Duration::from_millis(50);
    let machine = |disk| {
        config(&FLUSH_GUEST, JitMode::Off)
            .cpus(2)
            .smp(SmpMode::Threads)
            .clock(ClockMode::Realtime)
            .disk(disk)
    };
    let undisturbed = run(machine(Disk::memory(vec![0; 4096])), None);
    assert_eq!(undisturbed.output, b"SD");
    let (disk, gate, _log) = crate::dev::disk_port::tests::gated_disk(4096);
    let sink = Shared::default();
    let mut first = EmulatedMachine::new(machine(disk).suspend_to(sink.clone())).unwrap();
    let output = Arc::new(StdMutex::new(Vec::new()));
    let console = output.clone();
    first
        .console()
        .on_output(move |bytes| console.lock().unwrap().extend_from_slice(bytes));
    first.start().unwrap();
    let deadline = Instant::now() + LIMIT;
    while !output.lock().unwrap().contains(&STARTED) {
        assert!(Instant::now() < deadline, "the guest never started");
        std::thread::sleep(Duration::from_millis(1));
    }
    first.suspend();
    std::thread::sleep(TIME_FOR_THE_VCPUS_TO_STOP);
    // The guest's flush, and the suspend's own.
    gate.send(()).unwrap();
    gate.send(()).unwrap();
    let exit = first.wait();
    let mut whole = output.lock().unwrap().clone();
    // On a host so busy that the vCPUs outlived the wait above, the guest is done already.
    if exit == ExitReason::Suspended && whole == [STARTED] {
        let snapshot = sink.bytes.lock().unwrap().clone();
        let (after, _) = resume(machine(Disk::memory(vec![0; 4096])), snapshot);
        assert_eq!(after.exit, ExitReason::Shutdown);
        whole.extend_from_slice(&after.output);
    }
    assert_eq!(whole, b"SD");
}

/// A page's translation that another pushed out of its TLB slot (`TLB_DISPLACED_OFFSET`) is from
/// before the resume like the rest of the TLB, and names a frame the restored tables do not.
#[test]
fn a_displaced_translation_does_not_survive_a_resume() {
    use crate::cpu::mem::AccessKind;
    use crate::cpu::test_support::{PTE_PRESENT_WRITABLE_USER, PageTables};
    use crate::testkit::{Harness, SCRATCH};
    const VA: u64 = 0x0000_7f12_3456_0000;
    const RIVAL: u64 = VA + ((crate::cpu::TLB_ENTRIES_PER_MODE as u64) << 12);
    const RIVAL_FRAME: u64 = SCRATCH + 0x5000;
    const SAVED_FRAME: u64 = SCRATCH + 0x7000;
    let machine = |frame: u64| {
        let mut harness = Harness::new(&[0xf4]);
        let mut tables = PageTables::new(&mut harness.cpu);
        for (linear, physical) in [(VA, frame), (RIVAL, RIVAL_FRAME)] {
            tables.map_4k(
                &mut harness.cpu,
                linear,
                physical,
                PTE_PRESENT_WRITABLE_USER,
            );
        }
        for linear in [VA, RIVAL] {
            harness
                .cpu
                .translate(linear, AccessKind::Write, false)
                .unwrap();
        }
        assert_eq!(
            harness.cpu.cached_physical(VA, AccessKind::Write),
            Some(frame)
        );
        harness
    };
    let mut saved = machine(SAVED_FRAME);
    let sink = Shared::default();
    save(
        core::slice::from_mut(&mut saved.cpu),
        0,
        false,
        &mut sink.clone(),
        SaveKind::Full,
    )
    .unwrap();
    let bytes = sink.bytes.lock().unwrap().clone();
    let mut resumed = machine(SCRATCH);
    restore(
        core::slice::from_mut(&mut resumed.cpu),
        false,
        &mut chain(&[&bytes]),
    )
    .unwrap();
    assert_eq!(resumed.cpu.cached_physical(VA, AccessKind::Read), None);
    assert_eq!(
        resumed.cpu.translate(VA, AccessKind::Write, false).unwrap(),
        SAVED_FRAME
    );
}
