//! Host JIT. `native` (translate, block cache, `Cpu::step_block`) and `helpers` are shared by the
//! aarch64 and x86-64 backends; `arch` is the per-host glue (prologue, helper addresses, block
//! compiler) and `emit*`/`a64`/`x64` are the code generators and assemblers. `wasm` is the
//! WebAssembly backend: its own single-threaded code cache (`wasm`), generator (`emit_wasm`) and
//! encoder (`wasm_encode`), with the host (`www/jit_host.js`) instantiating the modules. `blocks`
//! (how a block is read from RAM and keyed) and `helpers` serve all of them. Hosts or builds
//! without a backend use `stub`, so `Cpu` can hold an `Option<Jit>` unconditionally and the
//! interpreter runs alone. See `docs/plans/06-jit.md`.

#[cfg(all(feature = "jit", target_arch = "aarch64"))]
pub(crate) mod a64;
#[cfg(all(feature = "jit", target_arch = "aarch64"))]
#[path = "arch_a64.rs"]
mod arch;
#[cfg(all(feature = "jit", target_arch = "aarch64"))]
mod emit;
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
mod probe_groups;

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
#[path = "arch_x64.rs"]
mod arch;
#[cfg(all(feature = "jit", target_arch = "x86_64"))]
mod emit_x64;
#[cfg(all(feature = "jit", target_arch = "x86_64"))]
mod x64;

#[cfg(all(feature = "jit", target_arch = "wasm32"))]
mod emit_wasm;
#[cfg(all(feature = "jit", target_arch = "wasm32"))]
mod wasm;
#[cfg(any(all(feature = "jit", target_arch = "wasm32"), test))]
mod wasm_encode;
#[cfg(all(feature = "jit", target_arch = "wasm32"))]
mod wasm_persist;

#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
mod blocks;
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
mod helpers;
// Only the interfaces so far: the allowance goes when the generators use them (plan 53).
#[cfg(host_mmu)]
#[allow(dead_code, unused_imports)]
pub(crate) mod host_mmu;
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
mod lower;
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
mod native;
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
mod persist;
#[cfg(jit_profile)]
pub(crate) mod profile;
#[cfg(any(
    jit_profile,
    all(feature = "jit", any(target_arch = "x86_64", target_arch = "wasm32"))
))]
mod recorder;
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
mod reloc;
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
mod stack_run;
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
pub(crate) mod transitions;
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
mod vector;

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) use native::Jit;
/// The counters tests read to see what the cache did (`Jit::stats`).
#[cfg(all(
    test,
    feature = "jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) use native::JitStats;
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) use persist::PersistentCache;
#[cfg(all(feature = "jit", target_arch = "wasm32"))]
pub(crate) use wasm::Jit;
#[cfg(all(test, feature = "jit", target_arch = "wasm32"))]
pub(crate) use wasm::JitStats;
#[cfg(all(feature = "jit", target_arch = "wasm32"))]
pub(crate) use wasm_persist::PersistentCache;

/// Whether this host has FEAT_AFP and FEAT_FRINTTS, with which its floating point gives x86's
/// results and exception flags (`emit/host_float.rs`). Rust's feature detection has no name for
/// the first, so the OS is asked, once: every block entry needs the answer. A freestanding build
/// says no and keeps the checked sequences.
#[cfg(all(feature = "jit", target_arch = "aarch64"))]
pub(crate) fn host_has_afp() -> bool {
    #[cfg(all(target_vendor = "apple", not(freestanding)))]
    {
        static ANSWER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ANSWER.get_or_init(|| {
            [c"hw.optional.arm.FEAT_AFP", c"hw.optional.arm.FEAT_FRINTTS"]
                .iter()
                .all(|name| {
                    let mut value: libc::c_int = 0;
                    let mut length = size_of::<libc::c_int>();
                    // SAFETY: the name is NUL-terminated and `value` has the `length` bytes promised.
                    let status = unsafe {
                        libc::sysctlbyname(
                            name.as_ptr(),
                            (&raw mut value).cast(),
                            &mut length,
                            core::ptr::null_mut(),
                            0,
                        )
                    };
                    status == 0 && value == 1
                })
        })
    }
    #[cfg(all(target_os = "linux", not(freestanding)))]
    {
        // <asm/hwcap.h>
        const HWCAP2_FRINT: libc::c_ulong = 1 << 8;
        const HWCAP2_AFP: libc::c_ulong = 1 << 20;
        const NEEDED: libc::c_ulong = HWCAP2_FRINT | HWCAP2_AFP;
        static ANSWER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: reads the auxiliary vector.
        *ANSWER.get_or_init(|| unsafe { libc::getauxval(libc::AT_HWCAP2) } & NEEDED == NEEDED)
    }
    #[cfg(not(all(any(target_vendor = "apple", target_os = "linux"), not(freestanding))))]
    {
        false
    }
}

/// Whether guest float instructions run on the host's floating point with nothing checked, while
/// every exception is masked: an x86 host's is the guest's (`emit_x64/host_float.rs`), an Arm
/// one's with FEAT_AFP.
#[cfg(any(
    test,
    all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64"))
))]
pub(crate) fn host_float_is_exact() -> bool {
    #[cfg(all(feature = "jit", target_arch = "aarch64"))]
    return host_has_afp();
    #[cfg(not(all(feature = "jit", target_arch = "aarch64")))]
    cfg!(all(feature = "jit", target_arch = "x86_64"))
}

/// Whether a writable+executable mapping can be created and run on this host.
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) fn probe() -> bool {
    crate::sys::jit_probe()
}

/// Whether the host can turn a generated module into a function (see `wasm::probe`).
#[cfg(all(feature = "jit", target_arch = "wasm32"))]
pub(crate) fn probe() -> bool {
    wasm::probe()
}

/// Held by tests while generated code runs. Rosetta (macOS x86_64 on Apple Silicon) keeps a
/// translation cache keyed by address; when one thread unmaps a code buffer and another thread
/// maps a new one at the same address while generated code runs, it can execute the stale
/// translation (wrong register values, SIGBUS). A standalone probe that maps, writes, runs and
/// unmaps a tiny function on 8 threads reproduces it without any emulator code, while rewriting
/// one long-lived buffer from 8 threads, or doing the same on a single thread, never fails. So it
/// is a Rosetta limitation, not an emulator bug: a real machine has one `Jit` per process and
/// native x86_64 hosts have coherent instruction caches. Tests there take turns; native hosts
/// need no lock and get an empty guard.
#[cfg(test)]
pub(crate) fn serialize_jit_tests() -> JitTestGuard {
    #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
    {
        use std::cell::Cell;
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        thread_local!(static HELD: Cell<bool> = const { Cell::new(false) });
        // Reentrant: a test thread that already has its turn (a harness holding the lock for its
        // lifetime, or a test that took it explicitly) must not deadlock on a second request.
        if HELD.with(Cell::get) {
            return JitTestGuard::default();
        }
        let lock = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        HELD.with(|held| held.set(true));
        JitTestGuard {
            _lock: Some(lock),
            clear_held: Some(|| HELD.with(|held| held.set(false))),
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "macos")))]
    {
        JitTestGuard::default()
    }
}

/// A digest of the host code this thread's translations emit, for checking that a change to a
/// generator leaves its output alone (`jit::parity_tests`, `hack/jit/parity.sh`): the byte
/// count and an FNV-1a hash, with the bytes of relocations (host addresses, which move from run
/// to run) left out. Off until `code_digest::start`.
#[cfg(all(test, feature = "jit"))]
pub(crate) mod code_digest {
    use std::cell::Cell;

    thread_local!(static DIGEST: Cell<Option<(u64, u64)>> = const { Cell::new(None) });

    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    pub(crate) fn start() {
        DIGEST.with(|digest| digest.set(Some((0, FNV_OFFSET))));
    }

    /// The bytes and hash so far; stops recording.
    pub(crate) fn take() -> (u64, u64) {
        DIGEST
            .with(|digest| digest.take())
            .unwrap_or((0, FNV_OFFSET))
    }

    /// Adds `code` with the byte ranges in `masked` hashed as zeros.
    pub(crate) fn record(code: &[u8], masked: &[core::ops::Range<usize>]) {
        DIGEST.with(|digest| {
            let Some((bytes, mut hash)) = digest.get() else {
                return;
            };
            for (offset, &byte) in code.iter().enumerate() {
                let byte = if masked.iter().any(|range| range.contains(&offset)) {
                    0
                } else {
                    byte
                };
                hash = (hash ^ byte as u64).wrapping_mul(FNV_PRIME);
            }
            digest.set(Some((bytes + code.len() as u64, hash)));
        });
    }
}

/// Proof that this thread has its turn at running generated code; see `serialize_jit_tests`.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct JitTestGuard {
    _lock: Option<std::sync::MutexGuard<'static, ()>>,
    clear_held: Option<fn()>,
}

#[cfg(test)]
impl Drop for JitTestGuard {
    fn drop(&mut self) {
        if let Some(clear_held) = self.clear_held.take() {
            clear_held();
        }
    }
}

#[cfg(test)]
mod bench;
#[cfg(test)]
mod diff_alias;
#[cfg(test)]
mod diff_alias_cases;
#[cfg(test)]
mod diff_alu;
#[cfg(test)]
mod diff_bmi;
#[cfg(test)]
mod diff_coverage;
#[cfg(all(
    test,
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
mod diff_cross_page;
#[cfg(test)]
mod diff_crypto;
#[cfg(test)]
mod diff_evex;
#[cfg(test)]
mod diff_flag_records;
#[cfg(test)]
mod diff_flags;
#[cfg(test)]
mod diff_float;
#[cfg(test)]
mod diff_flow;
// Its long run needs a real JIT to compare with.
#[cfg(all(test, feature = "jit"))]
mod diff_fuzz;
#[cfg(test)]
mod diff_hazards;
#[cfg(test)]
mod diff_host_float;
#[cfg(test)]
mod diff_lanes;
#[cfg(test)]
mod diff_probe_groups;
#[cfg(test)]
mod diff_regions;
// The coverage check and the per-mode keying test need a real JIT.
#[cfg(all(test, feature = "jit"))]
mod diff_legacy;
#[cfg(test)]
mod diff_memory;
#[cfg(test)]
mod diff_misc;
#[cfg(test)]
mod diff_mmio;
#[cfg(test)]
mod diff_mov;
#[cfg(test)]
mod diff_paging;
#[cfg(test)]
mod diff_random;
#[cfg(test)]
mod diff_register_direct;
#[cfg(test)]
mod diff_registers;
#[cfg(test)]
mod diff_smc;
#[cfg(test)]
mod diff_smc_stores;
#[cfg(test)]
mod diff_stack;
#[cfg(test)]
mod diff_tests;
#[cfg(all(test, feature = "jit"))]
mod diff_transfers;
#[cfg(test)]
mod diff_vector_cache;
#[cfg(test)]
mod diff_vector_forms;
#[cfg(test)]
mod diff_vex;
#[cfg(test)]
mod diff_whole_vector;
#[cfg(all(test, feature = "jit"))]
mod parity_tests;

#[cfg(not(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
)))]
mod stub {
    use crate::cpu::Cpu;
    use crate::cpu::exception::Exception;

    /// Never constructed: `Jit::new` returns `None`, so `Cpu::step_block` is unreachable.
    pub(crate) struct Jit;

    #[cfg(test)]
    #[derive(Default)]
    pub(crate) struct JitStats {
        pub translated: u64,
        pub stale_decodes: u64,
        pub resets: u64,
    }

    impl Jit {
        pub fn new(_chaining: bool) -> Option<Jit> {
            None
        }
        pub fn with_code_memory(
            chaining: bool,
            _code_memory: Option<&crate::machine::CodeMemoryFn>,
        ) -> Option<Jit> {
            Jit::new(chaining)
        }
        pub fn sibling(&self) -> Jit {
            Jit
        }
        pub fn invalidate_page(&self, _ppn: u64, _flags: &crate::ram::CodePages) {}
        pub fn write_misses_code(&self, _pa: u64, _len: usize) -> bool {
            false
        }
        pub fn set_ordered_memory(&mut self, _on: bool) {}
        pub fn set_persistent_cache(
            &self,
            _cache: Option<crate::sync::Arc<crate::jit_cache::PersistentCache>>,
        ) {
        }
        pub fn stop_recording(&self) {}
        pub fn chains(&self) -> bool {
            false
        }
        #[cfg(test)]
        pub fn stats(&self) -> JitStats {
            JitStats::default()
        }
        #[cfg(test)]
        pub fn translate(
            &mut self,
            _cpu: &mut Cpu,
            _rip: u64,
            _phys: u64,
        ) -> Result<u64, Exception> {
            unreachable!()
        }
        #[cfg(test)]
        pub fn lookup(&mut self, _rip: u64, _phys: u64) -> Option<u64> {
            unreachable!()
        }
        #[cfg(test)]
        pub fn set_block_limit(&self, _limit: usize) {}
        #[cfg(test)]
        pub fn set_segment_limit(&self, _bytes: usize) {}
        #[cfg(test)]
        pub fn set_install_pause_micros(&self, _micros: u64) {}
        #[cfg(test)]
        pub fn set_exclusive_loops(&self, _on: bool) {}
    }

    impl Cpu {
        pub fn step_block(&mut self) -> Result<(), Exception> {
            unreachable!()
        }
    }
}

#[cfg(not(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
)))]
pub(crate) use stub::Jit;

#[cfg(not(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
)))]
pub(crate) fn probe() -> bool {
    false
}
