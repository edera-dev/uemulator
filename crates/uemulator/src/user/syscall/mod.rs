//! System calls, by Linux's x86-64 numbers. A handler is a method of `Kernel` in the module of its
//! subject that takes the calling task and returns a `SyscallResult`.

mod file;
mod memory;
mod process;
mod system;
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
    pub const MREMAP: u64 = 25;
    pub const MSYNC: u64 = 26;
    pub const MINCORE: u64 = 27;
    pub const MADVISE: u64 = 28;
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
    pub const MLOCK: u64 = 149;
    pub const MUNLOCK: u64 = 150;
    pub const MLOCKALL: u64 = 151;
    pub const MUNLOCKALL: u64 = 152;
    pub const ARCH_PRCTL: u64 = 158;
    pub const GETTID: u64 = 186;
    pub const TIME: u64 = 201;
    pub const SET_TID_ADDRESS: u64 = 218;
    pub const CLOCK_GETTIME: u64 = 228;
    pub const CLOCK_GETRES: u64 = 229;
    pub const CLOCK_NANOSLEEP: u64 = 230;
    pub const EXIT_GROUP: u64 = 231;
    pub const OPENAT: u64 = 257;
    pub const NEWFSTATAT: u64 = 262;
    pub const READLINKAT: u64 = 267;
    pub const SET_ROBUST_LIST: u64 = 273;
    pub const PRLIMIT64: u64 = 302;
    pub const GETRANDOM: u64 = 318;
    pub const MEMFD_CREATE: u64 = 319;
    pub const MLOCK2: u64 = 325;
    pub const PKEY_MPROTECT: u64 = 329;
    pub const PKEY_ALLOC: u64 = 330;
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
        FCNTL => kernel.sys_fcntl(task, a, b, c),
        GETCWD => kernel.sys_getcwd(task, a, b),
        READLINK => kernel.sys_readlinkat(task, file::AT_FDCWD, a, b, c),
        READLINKAT => kernel.sys_readlinkat(task, a, b, c, d),
        MMAP => kernel.sys_mmap(task, [a, b, c, d, e, f]),
        MPROTECT => kernel.sys_mprotect(task, a, b, c),
        MUNMAP => kernel.sys_munmap(task, a, b),
        BRK => kernel.sys_brk(task, a),
        MREMAP => kernel.sys_mremap(task, arguments),
        MSYNC => kernel.sys_msync(task, a, b, c),
        MINCORE => kernel.sys_mincore(task, a, b, c),
        MADVISE => kernel.sys_madvise(task, a, b, c),
        MLOCK => kernel.sys_mlock(task, a, b, 0),
        MLOCK2 => kernel.sys_mlock(task, a, b, c),
        MUNLOCK => kernel.sys_munlock(task, a, b),
        MLOCKALL => kernel.sys_mlockall(a),
        MUNLOCKALL => Ok(0),
        MEMFD_CREATE => kernel.sys_memfd_create(task, a, b),
        PKEY_MPROTECT => kernel.sys_pkey_mprotect(task, a, b, c, d),
        // What Linux says on a CPU without protection keys.
        PKEY_ALLOC => Err(Errno::ENOSPC.into()),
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
