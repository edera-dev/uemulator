//! User mode: runs an x86-64 Linux program with no guest kernel (`docs/plans/52-user-mode.md`).
//! The kernel is host code. It keeps real x86 page tables in emulated RAM and runs the program at
//! CPL 3 on the same `Cpu` and JIT a machine uses, so page permissions, precise faults,
//! copy-on-write and self-modifying code are the emulator's own and do not depend on the host's
//! page size.
//!
//! One vCPU runs every task in turn (`kernel.rs`). What the program sees of the host goes through
//! `UserHost` (`host.rs`), which the embedder implements.

pub(crate) mod address_space;
pub(crate) mod context;
pub(crate) mod credentials;
pub(crate) mod elf;
pub(crate) mod epoll;
pub(crate) mod errno;
pub(crate) mod event_files;
pub(crate) mod exec;
pub(crate) mod file;
pub(crate) mod free_ranges;
pub(crate) mod futex;
pub mod host;
pub(crate) mod kernel;
pub(crate) mod lock;
pub(crate) mod memory;
pub(crate) mod memory_file;
#[cfg(test)]
pub(crate) mod memory_network;
#[cfg(test)]
mod memory_tests;
pub mod network;
pub(crate) mod page_cache;
pub(crate) mod pidfd;
pub(crate) mod pipe;
#[cfg(test)]
mod polling_tests;
pub(crate) mod process;
#[cfg(test)]
mod process_tests;
pub(crate) mod signal;
pub(crate) mod signal_frame;
#[cfg(test)]
mod signal_tests;
pub(crate) mod signalfd;
pub(crate) mod socket;
#[cfg(test)]
mod socket_tests;
#[cfg(test)]
mod speed_tests;
pub(crate) mod syscall;
pub(crate) mod task;
pub(crate) mod terminal;
pub mod termios;
#[cfg(test)]
pub(crate) mod testkit;
#[cfg(test)]
mod tests;
pub(crate) mod timer;
pub(crate) mod vfs;
pub(crate) mod wait_queue;

#[cfg(freestanding)]
use crate::prelude::*;
use crate::{Error, JitMode};

pub use errno::Errno;
pub use host::{
    ClockKind, DirectoryEntry, FileAccess, FileAllocation, FileKind, FilesystemStatistics,
    HostFile, HostToken, Identity, Metadata, OpenOptions, PollEvents, PollRequest, RenameMode,
    SeekOrigin, Terminal, TerminalChange, Termios, UserHost, WindowSize,
};
pub use network::{
    HostSocket, InterfaceAddress, NetworkInterface, ReceiveFlags, Received, SendFlags,
    SocketAddress, SocketFamily, SocketKind, SocketOption,
};

/// How the program ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UserExit {
    /// `exit` or `exit_group`, with the low eight bits of the status.
    Exited(u8),
    /// A signal ended it.
    Signaled(u8),
}

/// A program to run, and what it gets.
pub struct UserConfig {
    pub(crate) host: Box<dyn UserHost>,
    pub(crate) path: Vec<u8>,
    pub(crate) arguments: Vec<Vec<u8>>,
    pub(crate) environment: Vec<Vec<u8>>,
    pub(crate) working_directory: Vec<u8>,
    pub(crate) umask: u16,
    pub(crate) descriptor_limits: (u32, u32),
    pub(crate) memory_mib: u32,
    pub(crate) jit: JitMode,
    /// Times code is interpreted before it is compiled.
    pub(crate) cold_runs: u8,
}

const DEFAULT_MEMORY_MIB: u32 = 2048;
const DEFAULT_UMASK: u16 = 0o022;
/// What Linux gives the first process.
const DEFAULT_DESCRIPTOR_LIMITS: (u32, u32) = (1024, 4096);
/// Of 0 to 250, 16 to 64 started programs fastest, and long runs did not mind
/// (`docs/plans/52-user-mode.md`, "Measurements").
const DEFAULT_COLD_RUNS: u8 = 16;

impl UserConfig {
    /// `path` is the program's path as the host's filesystem (`UserHost::open`) knows it, or
    /// relative to `working_directory`; `arguments` starts with `argv[0]`.
    pub fn new(host: Box<dyn UserHost>, path: &[u8], arguments: Vec<Vec<u8>>) -> Self {
        UserConfig {
            host,
            path: path.to_vec(),
            arguments,
            environment: Vec::new(),
            working_directory: b"/".to_vec(),
            umask: DEFAULT_UMASK,
            descriptor_limits: DEFAULT_DESCRIPTOR_LIMITS,
            memory_mib: DEFAULT_MEMORY_MIB,
            jit: JitMode::Auto,
            cold_runs: DEFAULT_COLD_RUNS,
        }
    }

    /// `NAME=value` strings.
    pub fn environment(mut self, environment: Vec<Vec<u8>>) -> Self {
        self.environment = environment;
        self
    }

    pub fn working_directory(mut self, directory: &[u8]) -> Self {
        self.working_directory = directory.to_vec();
        self
    }

    /// The permissions that files made by the program do not get. The kernel applies it: the host's
    /// own should be 0.
    pub fn umask(mut self, umask: u16) -> Self {
        self.umask = umask & 0o777;
        self
    }

    /// The soft and the hard limit of open files that the program starts with. Every process has its
    /// own, but most of their files are also open in this one, whose limit they share.
    pub fn descriptor_limits(mut self, soft: u64, hard: u64) -> Self {
        let hard = hard.min(file::MOST_DESCRIPTORS) as u32;
        self.descriptor_limits = (soft.min(hard as u64) as u32, hard);
        self
    }

    /// The most memory all processes together may use. The host commits it as it is touched.
    pub fn memory_mib(mut self, memory_mib: u32) -> Self {
        self.memory_mib = memory_mib;
        self
    }

    pub fn jit(mut self, mode: JitMode) -> Self {
        self.jit = mode;
        self
    }
}

/// Loads the program and runs it, and every process it starts, until the first one ends.
pub fn run_user_program(config: UserConfig) -> Result<UserExit, Error> {
    let mut kernel = kernel::Kernel::new(config)?;
    Ok(kernel.run())
}
