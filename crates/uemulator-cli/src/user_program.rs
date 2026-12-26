//! `uemulator run`: an x86-64 Linux program on this host (`docs/plans/52-user-mode.md`).

use std::ffi::OsString;
use std::path::PathBuf;

use clap::{Args, ValueEnum};
use uemulator::{JitMode, UserConfig, UserExit, run_user_program};

use crate::user_host::StdHost;
use crate::user_program_check::explain;

/// Shells add the signal's number to this.
const SIGNAL_EXIT_BASE: u8 = 128;
/// Under `~/.uemulator`: an x86-64 Linux system for the hosts that are none.
const DEFAULT_SYSROOT: &str = "sysroot";
const HOST_RUNS_GUESTS: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));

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
    /// An x86-64 Linux system's root directory, for the libraries. The program sees it as / with
    /// this host's own files beside it: /c, /d and so on of Windows, /Users, /Volumes and /private
    /// of macOS, /home, /root, /mnt, /media and /tmp of Linux
    /// [default: ~/.uemulator/sysroot if it exists, except on x86-64 Linux]
    #[arg(long, value_name = "DIR", conflicts_with = "root")]
    sysroot: Option<PathBuf>,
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
    /// The program, as a path under the root, and its arguments
    // One list: with the program apart, `run ls -h` would ask for our own help.
    #[arg(
        value_name = "PROGRAM [ARGUMENTS]",
        required = true,
        trailing_var_arg = true
    )]
    pub(crate) command: Vec<OsString>,
}

impl ProgramArgs {
    fn host(&self) -> std::io::Result<StdHost> {
        let host = StdHost::new(self.root.clone(), self.debug)?;
        let default = || {
            let directory = crate::machines::home().ok()?.join(DEFAULT_SYSROOT);
            directory.is_dir().then_some(directory)
        };
        let sysroot = match &self.sysroot {
            None if self.root.is_none() && !HOST_RUNS_GUESTS => default(),
            sysroot => sysroot.clone(),
        };
        match sysroot {
            Some(directory) => host.sysroot(&directory),
            None => Ok(host),
        }
    }
}

pub fn run(args: ProgramArgs) -> Result<u8, Box<dyn std::error::Error>> {
    let mut host = args.host()?;
    if args.network == Network::None {
        host = host.without_network();
    }
    let directory = host.working_directory();
    let program = host.program_path(&args.command[0]);
    let path = program.clone();
    let mut arguments = vec![program];
    let encoded = |argument: &OsString| argument.as_encoded_bytes().to_vec();
    arguments.extend(args.command[1..].iter().map(encoded));
    let environment = host.environment();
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
    #[cfg(unix)]
    let config = match raise_descriptor_limit() {
        Some((soft, hard)) => config.descriptor_limits(soft, hard),
        None => config,
    };
    let exit = run_user_program(config).map_err(|error| {
        let reason = args
            .host()
            .ok()
            .and_then(|mut host| explain(&mut host, &path));
        reason.unwrap_or_else(|| error.to_string())
    })?;
    Ok(match exit {
        UserExit::Exited(status) => status,
        UserExit::Signaled(signal) => SIGNAL_EXIT_BASE + signal,
    })
}

/// The limits this process was started with, which are the program's. All the program's processes
/// have their files open here, so the soft one goes up to the hard one if the host lets it.
#[cfg(unix)]
fn raise_descriptor_limit() -> Option<(u64, u64)> {
    let mut limits = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limits` is a live structure of the right type.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limits) } != 0 {
        return None;
    }
    let started_with = (limits.rlim_cur, limits.rlim_max);
    limits.rlim_cur = limits.rlim_max;
    // macOS refuses more than OPEN_MAX, and then nothing changes.
    // SAFETY: as above.
    unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limits) };
    Some(started_with)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct Command {
        #[command(flatten)]
        program: ProgramArgs,
    }

    fn parse(arguments: &[&str]) -> Result<ProgramArgs, clap::Error> {
        let all = std::iter::once(&"run").chain(arguments);
        Command::try_parse_from(all).map(|command| command.program)
    }

    #[test]
    fn options_behind_the_program_are_the_programs() {
        let args = parse(&["--debug", "ls", "--root", "-l", "--", "--debug"]).unwrap();
        assert!(args.debug && args.root.is_none() && !args.no_jit);
        assert_eq!(args.command, ["ls", "--root", "-l", "--", "--debug"]);
        let args = parse(&["--no-jit", "--memory", "64", "--", "./program"]).unwrap();
        assert!(args.no_jit);
        assert_eq!(args.memory, 64);
        assert_eq!(args.command, ["./program"]);
    }

    #[test]
    fn one_root_at_most() {
        let args = parse(&["--sysroot", "/alpine", "sh"]).unwrap();
        assert_eq!(args.sysroot, Some(PathBuf::from("/alpine")));
        assert!(parse(&["--root", "/a", "--sysroot", "/b", "sh"]).is_err());
        assert!(parse(&["--root", "/a"]).is_err());
        assert!(parse(&[]).is_err());
        assert!(parse(&["--nonsense", "sh"]).is_err());
    }

    #[test]
    #[cfg(unix)]
    fn arguments_need_not_be_unicode() {
        use std::os::unix::ffi::OsStringExt;
        let name = OsString::from_vec(b"latin\xe9".to_vec());
        let all = ["run".into(), "cat".into(), name.clone()];
        let args = Command::try_parse_from(all).map(|command| command.program);
        assert_eq!(
            args.map(|args| args.command).ok(),
            Some(vec!["cat".into(), name])
        );
    }
}
