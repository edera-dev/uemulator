//! `uemulator run`: an x86-64 Linux program on this host (`docs/plans/52-user-mode.md`).

use std::path::PathBuf;

use clap::Args;
use uemulator::{JitMode, UserConfig, UserExit, run_user_program};

use crate::user_host::StdHost;

/// Shells add the signal's number to this.
const SIGNAL_EXIT_BASE: u8 = 128;

#[derive(Args)]
pub struct ProgramArgs {
    /// The directory the program sees as /, with its libraries [default: this host's /]
    #[arg(long, value_name = "DIR")]
    root: Option<PathBuf>,
    /// Interpret, without the JIT
    #[arg(long)]
    no_jit: bool,
    /// Most memory the program and its children may use, in MiB
    #[arg(long, value_name = "MIB", default_value_t = 2048)]
    memory: u32,
    /// Print what the emulator has to say (missing system calls, fatal signals) on stderr
    #[arg(long)]
    debug: bool,
    /// The program, as a path under the root, and its arguments
    // One list: with the program apart, `run ls -h` would ask for our own help.
    #[arg(
        value_name = "PROGRAM [ARGUMENTS]",
        required = true,
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    pub(crate) command: Vec<String>,
}

pub fn run(args: ProgramArgs) -> Result<u8, Box<dyn std::error::Error>> {
    let host = StdHost::new(args.root.clone(), args.debug)?;
    let directory = host.working_directory();
    let program = &args.command[0];
    let path = if program.starts_with('/') {
        program.clone().into_bytes()
    } else {
        [directory.as_slice(), b"/", program.as_bytes()].concat()
    };
    let arguments = args.command.into_iter().map(String::into_bytes).collect();
    let environment = std::env::vars_os()
        .map(|(name, value)| [name.as_encoded_bytes(), b"=", value.as_encoded_bytes()].concat())
        .collect();
    // The kernel applies the program's umask itself, and it starts with ours.
    #[cfg(unix)]
    // SAFETY: only this process's own umask, before any thread creates files.
    let umask = unsafe { libc::umask(0) } as u16;
    #[cfg(not(unix))]
    let umask = 0o022;
    let config = UserConfig::new(Box::new(host), &path, arguments)
        .environment(environment)
        .working_directory(&directory)
        .umask(umask)
        .memory_mib(args.memory)
        .jit(if args.no_jit {
            JitMode::Off
        } else {
            JitMode::Auto
        });
    Ok(match run_user_program(config)? {
        UserExit::Exited(status) => status,
        UserExit::Signaled(signal) => SIGNAL_EXIT_BASE + signal,
    })
}
