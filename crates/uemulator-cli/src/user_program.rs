//! `uemulator run`: an x86-64 Linux program on this host (`docs/plans/52-user-mode.md`).

use std::path::PathBuf;

use clap::{Args, ValueEnum};
use uemulator::{JitMode, UserConfig, UserExit, run_user_program};

use crate::user_host::StdHost;

/// Shells add the signal's number to this.
const SIGNAL_EXIT_BASE: u8 = 128;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Network {
    /// No sockets but Unix sockets among the program's own processes
    None,
    /// This host's network, as this host's programs use it
    Host,
}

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
    /// What network the program has
    #[arg(long, value_enum, default_value_t = Network::Host)]
    network: Network,
    /// Print what the emulator has to say (missing system calls, fatal signals) on stderr
    #[arg(long)]
    debug: bool,
    /// The program, as a path under the root
    program: String,
    /// Its arguments
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    arguments: Vec<String>,
}

pub fn run(args: ProgramArgs) -> Result<u8, Box<dyn std::error::Error>> {
    let mut host = StdHost::new(args.root.clone(), args.debug)?;
    if args.network == Network::None {
        host = host.without_network();
    }
    let directory = host.working_directory();
    let path = if args.program.starts_with('/') {
        args.program.clone().into_bytes()
    } else {
        [directory.as_slice(), b"/", args.program.as_bytes()].concat()
    };
    let mut arguments = vec![args.program.into_bytes()];
    arguments.extend(args.arguments.into_iter().map(String::into_bytes));
    let environment = std::env::vars_os()
        .map(|(name, value)| [name.as_encoded_bytes(), b"=", value.as_encoded_bytes()].concat())
        .collect();
    let config = UserConfig::new(Box::new(host), &path, arguments)
        .environment(environment)
        .working_directory(&directory)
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
