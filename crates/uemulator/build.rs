//! Defines `cfg(freestanding)` for the targets that have no threads, clock or filesystem behind
//! `std`: the library then builds `no_std`, runs the vCPU on the caller's thread and is driven
//! through `MachineConfig::poll`. UEFI and WebAssembly are such targets.
//!
//! Also defines `cfg(jit_stats)`: the `jit-stats` feature on a host with a JIT backend, which
//! compiles the block transition counters into generated code (`src/jit/transitions.rs`), and
//! `cfg(jit_profile)`, the `jit-profile` feature likewise (`src/jit/profile.rs`).
//!
//! And `cfg(host_mmu)`: the `host-mmu` feature on a host with a hypervisor interface the library
//! has a backend for (`src/jit/host_mmu/`).

fn main() {
    println!("cargo:rustc-check-cfg=cfg(freestanding)");
    println!("cargo:rustc-check-cfg=cfg(jit_stats)");
    println!("cargo:rustc-check-cfg=cfg(jit_profile)");
    println!("cargo:rustc-check-cfg=cfg(host_mmu)");
    build_id();
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if os == "uefi" || (arch == "wasm32" && os != "wasi") {
        println!("cargo:rustc-cfg=freestanding");
    }
    let has_backend = matches!(arch.as_str(), "aarch64" | "x86_64" | "wasm32");
    if has_backend && std::env::var_os("CARGO_FEATURE_JIT_STATS").is_some() {
        println!("cargo:rustc-cfg=jit_stats");
    }
    if has_backend && os != "uefi" && std::env::var_os("CARGO_FEATURE_JIT_PROFILE").is_some() {
        println!("cargo:rustc-cfg=jit_profile");
    }
    let has_hypervisor = matches!(os.as_str(), "linux" | "macos" | "windows")
        && matches!(arch.as_str(), "aarch64" | "x86_64");
    if has_hypervisor && std::env::var_os("CARGO_FEATURE_HOST_MMU").is_some() {
        println!("cargo:rustc-cfg=host_mmu");
    }
}

/// `UEMULATOR_BUILD_ID`: a hash of the library's sources, so the persistent translation cache
/// (`src/jit/persist.rs`) never runs code another build's generators made. Any source change
/// makes a new id, which is more than the generators need but never less. The compiler's version
/// and flags are in it too: the generators bake `Cpu` field offsets into code, and rustc lays out
/// a struct without `repr(C)` as it pleases, so the same sources under another toolchain, or with
/// other `RUSTFLAGS` (`-Zrandomize-layout`), can lay `Cpu` out differently.
fn build_id() {
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=build.rs");
    let mut files = Vec::new();
    collect_sources(std::path::Path::new("src"), &mut files);
    files.sort();
    // FNV-1a over each path and its contents.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for &byte in bytes {
            hash = (hash ^ byte as u64).wrapping_mul(0x0100_0000_01b3);
        }
    };
    feed(env!("CARGO_PKG_VERSION").as_bytes());
    // The counters change the generated code.
    feed(&[std::env::var_os("CARGO_FEATURE_JIT_STATS").is_some() as u8]);
    feed(std::env::var("TARGET").unwrap_or_default().as_bytes());
    feed(
        std::env::var("CARGO_CFG_TARGET_FEATURE")
            .unwrap_or_default()
            .as_bytes(),
    );
    println!("cargo:rerun-if-env-changed=RUSTC");
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    if let Ok(output) = std::process::Command::new(rustc).arg("-vV").output() {
        feed(&output.stdout);
    }
    feed(
        std::env::var("CARGO_ENCODED_RUSTFLAGS")
            .unwrap_or_default()
            .as_bytes(),
    );
    for file in files {
        feed(file.to_string_lossy().as_bytes());
        feed(&std::fs::read(&file).unwrap_or_default());
    }
    println!("cargo:rustc-env=UEMULATOR_BUILD_ID={hash:016x}");
}

fn collect_sources(directory: &std::path::Path, files: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_sources(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
}
