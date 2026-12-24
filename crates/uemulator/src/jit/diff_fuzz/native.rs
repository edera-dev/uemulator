//! Single random instructions on the host's own x86-64 CPU against the interpreter. A differential
//! run of the JIT cannot see what both engines get wrong, and the hardware corpus
//! (`docs/plans/37-hardware-corpus.md`) has the operands somebody thought of. On an Apple Silicon
//! host this runs under Rosetta, which is not hardware but was not written from this code either.
//!
//! ```text
//! ROSETTA_ADVERTISE_AVX=1 UEMULATOR_FUZZ_SECONDS=60 cargo test --release -p uemulator --lib \
//!     --target x86_64-apple-darwin -- --ignored --nocapture diff_fuzz::native::hunt
//! ```
//!
//! Rosetta runs AVX2 without that variable but its CPUID hides it.
//!
//! It prints what differs, by opcode and part of the state, with one example each, and judges
//! nothing: flags an instruction leaves undefined differ between vendors, and Rosetta has bugs of
//! its own. Read the manual for each line.

use super::*;
use crate::cpu::test_support::PageTables;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

/// What the assembly below loads and stores: general registers, RFLAGS, an fxsave image and the
/// ymm registers, at the offsets it has in numbers.
#[repr(C, align(64))]
struct State {
    gpr: [u64; 16],
    rflags: u64,
    padding: [u64; 7],
    legacy: [u8; 512],
    ymm: [[u8; 32]; 16],
}

static HOST_STACK: AtomicU64 = AtomicU64::new(0);
static STATE: AtomicU64 = AtomicU64::new(0);
static TARGET: AtomicU64 = AtomicU64::new(0);
static SAVED_RAX: AtomicU64 = AtomicU64::new(0);
static LAST_SIGNAL: AtomicI32 = AtomicI32::new(0);

core::arch::global_asm!(
    ".globl {enter}",
    "{enter}:",
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 8",
    "mov [rip + {host_stack}], rsp",
    "mov [rip + {state}], rdi",
    "fxrstor64 [rdi + 192]",
    ".irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15",
    "vmovups ymm\\n, [rdi + 704 + 32 * \\n]",
    ".endr",
    "lea rsp, [rdi + 128]",
    "popfq",
    "mov rax, [rdi + 0]",
    "mov rcx, [rdi + 8]",
    "mov rdx, [rdi + 16]",
    "mov rbx, [rdi + 24]",
    "mov rsp, [rdi + 32]",
    "mov rbp, [rdi + 40]",
    "mov rsi, [rdi + 48]",
    "mov r8, [rdi + 64]",
    "mov r9, [rdi + 72]",
    "mov r10, [rdi + 80]",
    "mov r11, [rdi + 88]",
    "mov r12, [rdi + 96]",
    "mov r13, [rdi + 104]",
    "mov r14, [rdi + 112]",
    "mov r15, [rdi + 120]",
    "mov rdi, [rdi + 56]",
    "jmp [rip + {target}]",
    ".globl {exit}",
    "{exit}:",
    "mov [rip + {saved_rax}], rax",
    "mov rax, [rip + {state}]",
    "mov [rax + 8], rcx",
    "mov [rax + 16], rdx",
    "mov [rax + 24], rbx",
    "mov [rax + 32], rsp",
    "mov [rax + 40], rbp",
    "mov [rax + 48], rsi",
    "mov [rax + 56], rdi",
    "mov [rax + 64], r8",
    "mov [rax + 72], r9",
    "mov [rax + 80], r10",
    "mov [rax + 88], r11",
    "mov [rax + 96], r12",
    "mov [rax + 104], r13",
    "mov [rax + 112], r14",
    "mov [rax + 120], r15",
    "mov rsp, [rip + {host_stack}]",
    "pushfq",
    "pop rcx",
    "mov [rax + 128], rcx",
    "mov rcx, [rip + {saved_rax}]",
    "mov [rax], rcx",
    "fxsave64 [rax + 192]",
    ".irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15",
    "vmovups [rax + 704 + 32 * \\n], ymm\\n",
    ".endr",
    ".globl {fault}",
    "{fault}:",
    "mov rsp, [rip + {host_stack}]",
    "cld",
    "fninit",
    "push 0x1f80",
    "ldmxcsr [rsp]",
    "add rsp, 16",
    "vzeroupper",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",
    enter = sym enter_native,
    exit = sym exit_native,
    fault = sym fault_native,
    host_stack = sym HOST_STACK,
    state = sym STATE,
    target = sym TARGET,
    saved_rax = sym SAVED_RAX,
);

unsafe extern "C" {
    fn enter_native(state: *mut State);
    fn exit_native();
    fn fault_native();
}

extern "C" fn on_signal(signal: i32, _: *mut libc::siginfo_t, context: *mut libc::c_void) {
    LAST_SIGNAL.store(signal, Ordering::Relaxed);
    let resume = fault_native as *const () as u64;
    let context = context.cast::<libc::ucontext_t>();
    // SAFETY: the kernel's own context, which it resumes from.
    unsafe {
        #[cfg(target_vendor = "apple")]
        {
            (*(*context).uc_mcontext).__ss.__rip = resume;
        }
        #[cfg(target_os = "linux")]
        {
            (*context).uc_mcontext.gregs[libc::REG_RIP as usize] = resume as i64;
        }
    }
}

const SIGNALS: [i32; 4] = [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE];

/// The handlers while a test runs.
struct Signals {
    old: Vec<(i32, libc::sigaction)>,
    _stack: Vec<u8>,
}

impl Signals {
    fn install() -> Signals {
        const STACK_BYTES: usize = 1 << 18;
        let mut stack = vec![0u8; STACK_BYTES];
        let mut old = Vec::new();
        // SAFETY: plain calls with valid structures; the stack outlives the handlers.
        unsafe {
            let alternate = libc::stack_t {
                ss_sp: stack.as_mut_ptr().cast(),
                ss_flags: 0,
                ss_size: STACK_BYTES,
            };
            assert_eq!(libc::sigaltstack(&alternate, std::ptr::null_mut()), 0);
            for signal in SIGNALS {
                let mut action: libc::sigaction = std::mem::zeroed();
                action.sa_sigaction = on_signal as *const () as usize;
                action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                let mut before: libc::sigaction = std::mem::zeroed();
                assert_eq!(libc::sigaction(signal, &action, &mut before), 0);
                old.push((signal, before));
            }
        }
        Signals { old, _stack: stack }
    }
}

impl Drop for Signals {
    fn drop(&mut self) {
        for (signal, action) in &self.old {
            // SAFETY: what `sigaction` returned before.
            unsafe { libc::sigaction(*signal, action, std::ptr::null_mut()) };
        }
        // SAFETY: turns the alternate stack off before it is freed.
        unsafe {
            let mut off: libc::stack_t = std::mem::zeroed();
            off.ss_flags = libc::SS_DISABLE;
            libc::sigaltstack(&off, std::ptr::null_mut());
        }
    }
}

const DATA_PAGES: usize = 4;
const DATA_BYTES: usize = DATA_PAGES * PAGE as usize;
const DATA_PHYS: u64 = SCRATCH;
const GUEST_CODE: u64 = CODE_AREA;

struct Rig {
    harness: Harness,
    /// Mapped in the guest at the address it has in the host.
    data: *mut u8,
    code: crate::sys::ExecMem,
    state: Box<State>,
}

impl Rig {
    fn new() -> Rig {
        // SAFETY: a fresh private mapping.
        let data = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                DATA_BYTES,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        }
        .cast::<u8>();
        assert_ne!(data as isize, -1);
        let mut harness = Harness::new(&[HLT]);
        let mut tables = PageTables::new(&mut harness.cpu);
        let flags = PTE_P | PTE_W | PTE_U;
        for page in 0..DATA_PAGES as u64 {
            let offset = page * PAGE;
            tables.map_4k(
                &mut harness.cpu,
                data as u64 + offset,
                DATA_PHYS + offset,
                flags,
            );
        }
        tables.map_4k(&mut harness.cpu, GUEST_CODE, GUEST_CODE, flags);
        harness.cpu.cr4 |= CR4_OSFXSR | CR4_OSXSAVE;
        harness.cpu.xcr0 = XCR0_SUPPORTED;
        Rig {
            harness,
            data,
            code: crate::sys::ExecMem::new(1 << 16).expect("executable memory"),
            // SAFETY: plain numbers.
            state: unsafe { Box::new(std::mem::zeroed()) },
        }
    }

    fn host_data(&mut self) -> &mut [u8] {
        // SAFETY: the mapping `new` made; nothing else refers to it.
        unsafe { std::slice::from_raw_parts_mut(self.data, DATA_BYTES) }
    }

    /// The same start for both.
    fn seed(&mut self, roles: &Roles, rng: &mut Rng) {
        let mut data = vec![0u8; DATA_BYTES];
        for chunk in data.chunks_mut(16) {
            chunk.copy_from_slice(&random_lane(rng).to_le_bytes());
        }
        self.host_data().copy_from_slice(&data);
        self.harness.write(DATA_PHYS, &data);
        let base = self.data as u64 + PAGE;
        let cpu = &mut self.harness.cpu;
        for register in 0..16u8 {
            cpu.gpr[register as usize] =
                if roles.pointers.contains(&register) || register == RSP_NUMBER {
                    let address = base + rng.below(PAGE);
                    if rng.below(3) == 0 {
                        address
                    } else {
                        address & !63
                    }
                } else if register == roles.index {
                    rng.below(64)
                } else {
                    random_value(rng)
                };
        }
        for register in 0..16 {
            cpu.xmm[register] = random_lane(rng);
            cpu.ymm_hi[register] = random_lane(rng);
            cpu.zmm_hi[register] = [0; 2];
        }
        cpu.mxcsr = random_mxcsr(rng) | 0x1f80;
        cpu.fcw = 0x37f;
        cpu.fsw = 0;
        cpu.ftw = 0;
        cpu.st = [[0; 10]; 8];
        cpu.eflags = 0;
        cpu.set_eflags_arith(rng.next() & ARITH);
        if rng.below(8) == 0 {
            cpu.eflags |= DF;
        }
        cpu.halted = false;

        let state = &mut *self.state;
        state.gpr = cpu.gpr;
        state.rflags = cpu.eflags_full() | 2;
        state.legacy = [0; 512];
        state.legacy[..2].copy_from_slice(&cpu.fcw.to_le_bytes());
        state.legacy[24..28].copy_from_slice(&cpu.mxcsr.to_le_bytes());
        for register in 0..16 {
            state.legacy[160 + 16 * register..][..16]
                .copy_from_slice(&cpu.xmm[register].to_le_bytes());
            state.ymm[register][..16].copy_from_slice(&cpu.xmm[register].to_le_bytes());
            state.ymm[register][16..].copy_from_slice(&cpu.ymm_hi[register].to_le_bytes());
        }
    }

    /// Runs `code` natively; the signal it raised, or 0.
    fn run_native(&mut self, code: &[u8]) -> i32 {
        // jmp [rip + 0]; the address of `exit_native`
        let exit = exit_native as *const () as u64;
        let tail = [&[0xff, 0x25, 0, 0, 0, 0][..], &exit.to_le_bytes()].concat();
        self.code.write_bytes(0, &[code, &tail].concat());
        TARGET.store(self.code.base(), Ordering::Relaxed);
        LAST_SIGNAL.store(0, Ordering::Relaxed);
        // SAFETY: the code is one instruction that touches registers and memory through them, and
        // a fault comes back through `on_signal`. A stray store could hit the host's memory: the
        // interpreter has run it and found every access inside `data`.
        unsafe { enter_native(&mut *self.state) };
        LAST_SIGNAL.load(Ordering::Relaxed)
    }

    /// The parts of the state that differ, with both values.
    fn differences(&mut self) -> Vec<(String, String)> {
        const FLAGS: [(&str, u32); 7] = [
            ("cf", 0),
            ("pf", 2),
            ("af", 4),
            ("zf", 6),
            ("sf", 7),
            ("df", 10),
            ("of", 11),
        ];
        let mut found = Vec::new();
        let guest = self.harness.snapshot();
        for register in 0..16 {
            let (ours, native) = (guest.gpr[register], self.state.gpr[register]);
            if ours != native {
                found.push((
                    "gpr".into(),
                    format!("r{register} {ours:#x} native {native:#x}"),
                ));
            }
            let ours = [
                guest.xmm[register].to_le_bytes(),
                guest.ymm_hi[register].to_le_bytes(),
            ]
            .concat();
            if ours != self.state.ymm[register] {
                let show = |bytes: &[u8]| -> String {
                    bytes
                        .iter()
                        .rev()
                        .map(|byte| format!("{byte:02x}"))
                        .collect()
                };
                found.push((
                    "vector".into(),
                    format!(
                        "ymm{register} {} native {}",
                        show(&ours),
                        show(&self.state.ymm[register])
                    ),
                ));
            }
        }
        for (name, bit) in FLAGS {
            let (ours, native) = (guest.eflags >> bit & 1, self.state.rflags >> bit & 1);
            if ours != native {
                found.push((name.into(), format!("{ours} native {native}")));
            }
        }
        let native = u32::from_le_bytes(self.state.legacy[24..28].try_into().unwrap());
        if guest.mxcsr != native {
            found.push((
                "mxcsr".into(),
                format!("{:#x} native {native:#x}", guest.mxcsr),
            ));
        }
        let ours = self.harness.read(DATA_PHYS, DATA_BYTES);
        let native = self.host_data();
        if let Some(offset) = (0..DATA_BYTES).find(|&offset| ours[offset] != native[offset]) {
            let end = (offset + 16).min(DATA_BYTES);
            found.push((
                "memory".into(),
                format!(
                    "+{offset:#x} {:02x?} native {:02x?}",
                    &ours[offset..end],
                    &native[offset..end]
                ),
            ));
        }
        found
    }
}

/// Instructions that say something about the machine they run on, or that need more than a page
/// of data and a flat address space.
fn is_comparable(insn: &decode::Insn, bytes: &[u8]) -> bool {
    const RDTSC: u32 = 0x131;
    const CPUID: u32 = 0x1a2;
    const PUSHF: u32 = 0x9c;
    const SYSTEM_GROUP: u32 = 0x101;
    let prefix_of_segment = bytes.iter().take(4).any(|byte| matches!(byte, 0x64 | 0x65));
    let op = insn.op as u32;
    !insn.evex && !prefix_of_segment && !matches!(op, RDTSC | CPUID | PUSHF | SYSTEM_GROUP)
}

fn describe_opcode(insn: &decode::Insn, bytes: &[u8]) -> String {
    let encoding = if insn.vex { "vex " } else { "" };
    let prefixes: Vec<String> = bytes
        .iter()
        .take_while(|byte| matches!(byte, 0x66 | 0xf2 | 0xf3 | 0xf0 | 0x67))
        .map(|byte| format!("{byte:02x} "))
        .collect();
    let pp = if insn.vex {
        format!("pp{} ", bytes[2] & 3)
    } else {
        String::new()
    };
    let operation = match insn.op as u32 {
        0x80..=0x83
        | 0xc0
        | 0xc1
        | 0xd0..=0xd3
        | 0xf6
        | 0xf7
        | 0xfe
        | 0xff
        | 0x1ba
        | 0x1c7
        | 0x171..=0x173
        | 0x2f3 => format!(" /{}", insn.reg & 7),
        _ => String::new(),
    };
    let size = insn.opsize;
    format!(
        "{encoding}{pp}{}{:x}{operation} size {size}",
        prefixes.concat(),
        insn.op
    )
}

#[test]
#[ignore = "compares with the host's CPU, and prints rather than fails"]
fn hunt() {
    const DEFAULT_SECONDS: u64 = 20;
    if !std::arch::is_x86_feature_detected!("avx2") {
        println!("needs a host with AVX2 (under Rosetta, ROSETTA_ADVERTISE_AVX=1)");
        return;
    }
    let setting = |name: &str| std::env::var(name).ok().and_then(|text| text.parse().ok());
    let seconds: u64 = setting("UEMULATOR_FUZZ_SECONDS").unwrap_or(DEFAULT_SECONDS);
    let mut seed: u64 = setting("UEMULATOR_FUZZ_SEED").unwrap_or(0) * 1_000_000;
    let _guard = crate::jit::serialize_jit_tests();
    let _signals = Signals::install();
    let config = CONFIGS[1];
    let mut probe = Probe::new(config);
    let mut rig = Rig::new();
    let started = std::time::Instant::now();
    let mut found: BTreeMap<(String, String), (u64, String)> = BTreeMap::new();
    let mut runs: BTreeMap<String, u64> = BTreeMap::new();
    let (mut compared, mut faulted) = (0u64, 0u64);
    while started.elapsed().as_secs() < seconds {
        let mut generator = Generator::new(seed, config, &mut probe);
        seed += 1;
        for _ in 0..40 {
            let bytes = match generator.rng.below(10) {
                0..=3 => generator.integer(),
                4 => generator.short_form(),
                5 => generator.flag_instruction(),
                _ => generator.vector_encoding(),
            };
            let Some(bytes) = bytes else { continue };
            // More than one instruction, from the shifts that set cl first.
            let Ok(insn) = decode::decode_in_mode(&bytes, CodeMode::Long64) else {
                continue;
            };
            if insn.len as usize != bytes.len() || !is_comparable(&insn, &bytes) {
                continue;
            }
            rig.seed(&generator.roles, &mut generator.rng);
            rig.harness.write(GUEST_CODE, &bytes);
            rig.harness.cpu.flush_decode();
            rig.harness.cpu.rip = GUEST_CODE;
            let before = rig.harness.cpu.dump_regs();
            let stop = rig.harness.run(1);
            let undefined = matches!(
                stop,
                Stop::Fault {
                    vector: VECTOR_INVALID_OPCODE,
                    ..
                }
            );
            if stop != Stop::Limit && !undefined {
                faulted += 1;
                continue;
            }
            let signal = rig.run_native(&bytes);
            let differences = match (undefined, signal) {
                (true, 0) => vec![("undefined here".into(), String::new())],
                (true, _) => continue,
                (false, 0) => rig.differences(),
                (false, signal) => vec![("signal".into(), format!("{signal}"))],
            };
            compared += 1;
            let opcode = describe_opcode(&insn, &bytes);
            *runs.entry(opcode.clone()).or_default() += 1;
            for (part, values) in differences {
                let entry = found.entry((opcode.clone(), part)).or_insert_with(|| {
                    let code: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
                    (0, format!("{code}: {values}\n{before}"))
                });
                entry.0 += 1;
            }
        }
    }
    for ((opcode, part), (count, example)) in &found {
        println!(
            "DIFFERS {opcode} {part}: {count} of {}: {example}\n",
            runs[opcode]
        );
    }
    println!(
        "{compared} instructions compared, {faulted} faulted, {} forms",
        runs.len()
    );
}
