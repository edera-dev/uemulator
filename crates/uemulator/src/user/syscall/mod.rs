//! System calls, by Linux's x86-64 numbers. A handler is a method of `Kernel` in the module of its
//! subject that takes the calling task and returns a `SyscallResult`.

mod file;
mod memory;
mod pipe;
mod poll;
mod process;
mod system;
mod terminal;
mod time;

use super::errno::Errno;
use super::kernel::Kernel;
use super::task::{Task, Wait};
#[cfg(freestanding)]
use crate::prelude::*;

/// How a system call ends other than by returning a value.
pub(crate) enum SyscallEnd {
    Error(Errno),
    /// Sleep, then run the call again from the start: it must have had no effect yet.
    Sleep(Wait),
    /// The registers are new (`execve`, `rt_sigreturn`): there is nothing to return.
    ContextReplaced,
    /// The task is gone.
    Exited,
}

impl From<Errno> for SyscallEnd {
    fn from(errno: Errno) -> Self {
        SyscallEnd::Error(errno)
    }
}

pub(crate) type SyscallResult = Result<u64, SyscallEnd>;

/// Names and numbers of the calls that exist here.
pub(crate) mod number {
    pub const READ: u64 = 0;
    pub const WRITE: u64 = 1;
    pub const OPEN: u64 = 2;
    pub const CLOSE: u64 = 3;
    pub const STAT: u64 = 4;
    pub const FSTAT: u64 = 5;
    pub const LSTAT: u64 = 6;
    pub const POLL: u64 = 7;
    pub const LSEEK: u64 = 8;
    pub const MMAP: u64 = 9;
    pub const MPROTECT: u64 = 10;
    pub const MUNMAP: u64 = 11;
    pub const BRK: u64 = 12;
    pub const RT_SIGACTION: u64 = 13;
    pub const RT_SIGPROCMASK: u64 = 14;
    pub const IOCTL: u64 = 16;
    pub const PREAD64: u64 = 17;
    pub const PWRITE64: u64 = 18;
    pub const READV: u64 = 19;
    pub const WRITEV: u64 = 20;
    pub const PIPE: u64 = 22;
    pub const SELECT: u64 = 23;
    pub const NANOSLEEP: u64 = 35;
    pub const GETPID: u64 = 39;
    pub const EXIT: u64 = 60;
    pub const UNAME: u64 = 63;
    pub const FCNTL: u64 = 72;
    pub const GETCWD: u64 = 79;
    pub const READLINK: u64 = 89;
    pub const GETTIMEOFDAY: u64 = 96;
    pub const GETUID: u64 = 102;
    pub const GETGID: u64 = 104;
    pub const GETEUID: u64 = 107;
    pub const GETEGID: u64 = 108;
    pub const GETPPID: u64 = 110;
    pub const ARCH_PRCTL: u64 = 158;
    pub const GETTID: u64 = 186;
    pub const TIME: u64 = 201;
    pub const EPOLL_CREATE: u64 = 213;
    pub const SET_TID_ADDRESS: u64 = 218;
    pub const CLOCK_GETTIME: u64 = 228;
    pub const CLOCK_GETRES: u64 = 229;
    pub const CLOCK_NANOSLEEP: u64 = 230;
    pub const EXIT_GROUP: u64 = 231;
    pub const EPOLL_WAIT: u64 = 232;
    pub const EPOLL_CTL: u64 = 233;
    pub const OPENAT: u64 = 257;
    pub const NEWFSTATAT: u64 = 262;
    pub const READLINKAT: u64 = 267;
    pub const PSELECT6: u64 = 270;
    pub const PPOLL: u64 = 271;
    pub const SET_ROBUST_LIST: u64 = 273;
    pub const SPLICE: u64 = 275;
    pub const TEE: u64 = 276;
    pub const VMSPLICE: u64 = 278;
    pub const EPOLL_PWAIT: u64 = 281;
    pub const TIMERFD_CREATE: u64 = 283;
    pub const EVENTFD: u64 = 284;
    pub const TIMERFD_SETTIME: u64 = 286;
    pub const TIMERFD_GETTIME: u64 = 287;
    pub const EVENTFD2: u64 = 290;
    pub const EPOLL_CREATE1: u64 = 291;
    pub const PIPE2: u64 = 293;
    pub const PRLIMIT64: u64 = 302;
    pub const GETRANDOM: u64 = 318;
    pub const EPOLL_PWAIT2: u64 = 441;
}

pub(crate) fn dispatch(
    kernel: &mut Kernel,
    task: &mut Task,
    number: u64,
    arguments: [u64; 6],
) -> SyscallResult {
    use number::*;
    let [a, b, c, d, e, f] = arguments;
    match number {
        READ => kernel.sys_read(task, a, b, c),
        WRITE => kernel.sys_write(task, a, b, c),
        OPEN => kernel.sys_openat(task, file::AT_FDCWD, a, b, c),
        OPENAT => kernel.sys_openat(task, a, b, c, d),
        CLOSE => kernel.sys_close(task, a),
        STAT => kernel.sys_newfstatat(task, file::AT_FDCWD, a, b, 0),
        LSTAT => kernel.sys_newfstatat(task, file::AT_FDCWD, a, b, file::AT_SYMLINK_NOFOLLOW),
        FSTAT => kernel.sys_fstat(task, a, b),
        NEWFSTATAT => kernel.sys_newfstatat(task, a, b, c, d),
        LSEEK => kernel.sys_lseek(task, a, b, c),
        IOCTL => kernel.sys_ioctl(task, a, b, c),
        PREAD64 => kernel.sys_pread64(task, a, b, c, d),
        PWRITE64 => kernel.sys_pwrite64(task, a, b, c, d),
        READV => kernel.sys_readv(task, a, b, c),
        WRITEV => kernel.sys_writev(task, a, b, c),
        PIPE => kernel.sys_pipe2(task, a, 0),
        PIPE2 => kernel.sys_pipe2(task, a, b),
        SPLICE => kernel.sys_splice(task, [a, b, c, d, e, f]),
        TEE => kernel.sys_tee(task, a, b, c, d),
        VMSPLICE => kernel.sys_vmsplice(task, a, b, c, d),
        POLL => kernel.sys_poll(task, a, b, c),
        PPOLL => kernel.sys_ppoll(task, a, b, c, d, e),
        SELECT => kernel.sys_select(task, a, [b, c, d], e),
        PSELECT6 => kernel.sys_pselect6(task, a, [b, c, d], e, f),
        EPOLL_CREATE => kernel.sys_epoll_create(task, a),
        EPOLL_CREATE1 => kernel.sys_epoll_create1(task, a),
        EPOLL_CTL => kernel.sys_epoll_ctl(task, a, b, c, d),
        EPOLL_WAIT => kernel.sys_epoll_wait(task, a, b, c, d),
        EPOLL_PWAIT => kernel.sys_epoll_pwait(task, [a, b, c, d, e, f]),
        EPOLL_PWAIT2 => kernel.sys_epoll_pwait2(task, [a, b, c, d, e, f]),
        EVENTFD => kernel.sys_eventfd2(task, a, 0),
        EVENTFD2 => kernel.sys_eventfd2(task, a, b),
        TIMERFD_CREATE => kernel.sys_timerfd_create(task, a, b),
        TIMERFD_SETTIME => kernel.sys_timerfd_settime(task, a, b, c, d),
        TIMERFD_GETTIME => kernel.sys_timerfd_gettime(task, a, b),
        FCNTL => kernel.sys_fcntl(task, a, b, c),
        GETCWD => kernel.sys_getcwd(task, a, b),
        READLINK => kernel.sys_readlinkat(task, file::AT_FDCWD, a, b, c),
        READLINKAT => kernel.sys_readlinkat(task, a, b, c, d),
        MMAP => kernel.sys_mmap(task, [a, b, c, d, e, f]),
        MPROTECT => kernel.sys_mprotect(task, a, b, c),
        MUNMAP => kernel.sys_munmap(task, a, b),
        BRK => kernel.sys_brk(task, a),
        // TODO(signals)
        RT_SIGACTION | RT_SIGPROCMASK => Ok(0),
        NANOSLEEP => kernel.sys_nanosleep(task, a, b),
        CLOCK_NANOSLEEP => kernel.sys_clock_nanosleep(task, a, b, c, d),
        CLOCK_GETTIME => kernel.sys_clock_gettime(task, a, b),
        CLOCK_GETRES => kernel.sys_clock_getres(task, a, b),
        GETTIMEOFDAY => kernel.sys_gettimeofday(task, a, b),
        TIME => kernel.sys_time(task, a),
        GETPID => Ok(task.process as u64),
        GETTID => Ok(task.id as u64),
        GETPPID => kernel.sys_getppid(task),
        EXIT | EXIT_GROUP => kernel.sys_exit_group(task, a),
        ARCH_PRCTL => kernel.sys_arch_prctl(task, a, b),
        SET_TID_ADDRESS => kernel.sys_set_tid_address(task, a),
        SET_ROBUST_LIST => Ok(0),
        GETUID | GETEUID => Ok(super::exec::USER_ID as u64),
        GETGID | GETEGID => Ok(super::exec::GROUP_ID as u64),
        UNAME => kernel.sys_uname(task, a),
        PRLIMIT64 => kernel.sys_prlimit64(task, a, b, c, d),
        GETRANDOM => kernel.sys_getrandom(task, a, b, c),
        _ => {
            kernel.log_unimplemented(number, arguments);
            Err(Errno::ENOSYS.into())
        }
    }
}
