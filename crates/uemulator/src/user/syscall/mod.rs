//! System calls, by Linux's x86-64 numbers. A handler is a method of `Kernel` in the module of its
//! subject that takes the calling task and returns a `SyscallResult`.

mod descriptor;
mod file;
mod memory;
mod path;
mod pipe;
mod poll;
mod process;
pub(crate) mod system;
mod terminal;
mod time;

use super::errno::Errno;
use super::file::{O_CREAT, O_TRUNC, O_WRONLY};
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
    pub const ACCESS: u64 = 21;
    pub const PIPE: u64 = 22;
    pub const SELECT: u64 = 23;
    pub const DUP: u64 = 32;
    pub const DUP2: u64 = 33;
    pub const NANOSLEEP: u64 = 35;
    pub const GETPID: u64 = 39;
    pub const SENDFILE: u64 = 40;
    pub const EXIT: u64 = 60;
    pub const UNAME: u64 = 63;
    pub const FCNTL: u64 = 72;
    pub const FLOCK: u64 = 73;
    pub const FSYNC: u64 = 74;
    pub const FDATASYNC: u64 = 75;
    pub const TRUNCATE: u64 = 76;
    pub const FTRUNCATE: u64 = 77;
    pub const GETDENTS: u64 = 78;
    pub const GETCWD: u64 = 79;
    pub const CHDIR: u64 = 80;
    pub const FCHDIR: u64 = 81;
    pub const RENAME: u64 = 82;
    pub const MKDIR: u64 = 83;
    pub const RMDIR: u64 = 84;
    pub const CREAT: u64 = 85;
    pub const LINK: u64 = 86;
    pub const UNLINK: u64 = 87;
    pub const SYMLINK: u64 = 88;
    pub const READLINK: u64 = 89;
    pub const CHMOD: u64 = 90;
    pub const FCHMOD: u64 = 91;
    pub const CHOWN: u64 = 92;
    pub const FCHOWN: u64 = 93;
    pub const LCHOWN: u64 = 94;
    pub const UMASK: u64 = 95;
    pub const GETTIMEOFDAY: u64 = 96;
    pub const GETUID: u64 = 102;
    pub const GETGID: u64 = 104;
    pub const GETEUID: u64 = 107;
    pub const GETEGID: u64 = 108;
    pub const GETPPID: u64 = 110;
    pub const UTIME: u64 = 132;
    pub const MKNOD: u64 = 133;
    pub const STATFS: u64 = 137;
    pub const FSTATFS: u64 = 138;
    pub const ARCH_PRCTL: u64 = 158;
    pub const SYNC: u64 = 162;
    pub const GETTID: u64 = 186;
    pub const READAHEAD: u64 = 187;
    pub const SETXATTR: u64 = 188;
    pub const LSETXATTR: u64 = 189;
    pub const FSETXATTR: u64 = 190;
    pub const GETXATTR: u64 = 191;
    pub const LGETXATTR: u64 = 192;
    pub const FGETXATTR: u64 = 193;
    pub const LISTXATTR: u64 = 194;
    pub const LLISTXATTR: u64 = 195;
    pub const FLISTXATTR: u64 = 196;
    pub const REMOVEXATTR: u64 = 197;
    pub const LREMOVEXATTR: u64 = 198;
    pub const FREMOVEXATTR: u64 = 199;
    pub const TIME: u64 = 201;
    pub const EPOLL_CREATE: u64 = 213;
    pub const GETDENTS64: u64 = 217;
    pub const SET_TID_ADDRESS: u64 = 218;
    pub const FADVISE64: u64 = 221;
    pub const CLOCK_GETTIME: u64 = 228;
    pub const CLOCK_GETRES: u64 = 229;
    pub const CLOCK_NANOSLEEP: u64 = 230;
    pub const EXIT_GROUP: u64 = 231;
    pub const EPOLL_WAIT: u64 = 232;
    pub const EPOLL_CTL: u64 = 233;
    pub const UTIMES: u64 = 235;
    pub const OPENAT: u64 = 257;
    pub const MKDIRAT: u64 = 258;
    pub const MKNODAT: u64 = 259;
    pub const FCHOWNAT: u64 = 260;
    pub const FUTIMESAT: u64 = 261;
    pub const NEWFSTATAT: u64 = 262;
    pub const UNLINKAT: u64 = 263;
    pub const RENAMEAT: u64 = 264;
    pub const LINKAT: u64 = 265;
    pub const SYMLINKAT: u64 = 266;
    pub const READLINKAT: u64 = 267;
    pub const FCHMODAT: u64 = 268;
    pub const FACCESSAT: u64 = 269;
    pub const PSELECT6: u64 = 270;
    pub const PPOLL: u64 = 271;
    pub const SET_ROBUST_LIST: u64 = 273;
    pub const SPLICE: u64 = 275;
    pub const TEE: u64 = 276;
    pub const SYNC_FILE_RANGE: u64 = 277;
    pub const VMSPLICE: u64 = 278;
    pub const UTIMENSAT: u64 = 280;
    pub const EPOLL_PWAIT: u64 = 281;
    pub const TIMERFD_CREATE: u64 = 283;
    pub const EVENTFD: u64 = 284;
    pub const FALLOCATE: u64 = 285;
    pub const TIMERFD_SETTIME: u64 = 286;
    pub const TIMERFD_GETTIME: u64 = 287;
    pub const EVENTFD2: u64 = 290;
    pub const EPOLL_CREATE1: u64 = 291;
    pub const DUP3: u64 = 292;
    pub const PIPE2: u64 = 293;
    pub const PREADV: u64 = 295;
    pub const PWRITEV: u64 = 296;
    pub const PRLIMIT64: u64 = 302;
    pub const SYNCFS: u64 = 306;
    pub const RENAMEAT2: u64 = 316;
    pub const GETRANDOM: u64 = 318;
    pub const COPY_FILE_RANGE: u64 = 326;
    pub const PREADV2: u64 = 327;
    pub const PWRITEV2: u64 = 328;
    pub const STATX: u64 = 332;
    pub const CLOSE_RANGE: u64 = 436;
    pub const OPENAT2: u64 = 437;
    pub const FACCESSAT2: u64 = 439;
    pub const EPOLL_PWAIT2: u64 = 441;
    pub const FCHMODAT2: u64 = 452;
}

pub(crate) fn dispatch(
    kernel: &mut Kernel,
    task: &mut Task,
    number: u64,
    arguments: [u64; 6],
) -> SyscallResult {
    use file::{AT_FDCWD, AT_SYMLINK_NOFOLLOW};
    use number::*;
    use path::AT_REMOVEDIR;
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
        CREAT => {
            let flags = O_CREAT | O_WRONLY | O_TRUNC;
            kernel.sys_openat(task, AT_FDCWD, a, flags as u64, b)
        }
        OPENAT2 => kernel.sys_openat2(task, a, b, c, d),
        CLOSE_RANGE => kernel.sys_close_range(task, a, b, c),
        DUP => kernel.sys_dup(task, a),
        DUP2 => kernel.sys_dup2(task, a, b),
        DUP3 => kernel.sys_dup3(task, a, b, c),
        STATX => kernel.sys_statx(task, a, b, c, d, e),
        STATFS => kernel.sys_statfs(task, a, b),
        FSTATFS => kernel.sys_fstatfs(task, a, b),
        ACCESS => kernel.sys_faccessat2(task, AT_FDCWD, a, b, 0),
        FACCESSAT => kernel.sys_faccessat2(task, a, b, c, 0),
        FACCESSAT2 => kernel.sys_faccessat2(task, a, b, c, d),
        GETDENTS => kernel.sys_getdents(task, a, b, c, true),
        GETDENTS64 => kernel.sys_getdents(task, a, b, c, false),
        MKDIR => kernel.sys_mkdirat(task, AT_FDCWD, a, b),
        MKDIRAT => kernel.sys_mkdirat(task, a, b, c),
        MKNOD => kernel.sys_mknodat(task, AT_FDCWD, a, b, c),
        MKNODAT => kernel.sys_mknodat(task, a, b, c, d),
        RMDIR => kernel.sys_unlinkat(task, AT_FDCWD, a, AT_REMOVEDIR),
        UNLINK => kernel.sys_unlinkat(task, AT_FDCWD, a, 0),
        UNLINKAT => kernel.sys_unlinkat(task, a, b, c),
        RENAME => kernel.sys_renameat2(task, [AT_FDCWD, a, AT_FDCWD, b], 0),
        RENAMEAT => kernel.sys_renameat2(task, [a, b, c, d], 0),
        RENAMEAT2 => kernel.sys_renameat2(task, [a, b, c, d], e),
        LINK => kernel.sys_linkat(task, [AT_FDCWD, a, AT_FDCWD, b], 0),
        LINKAT => kernel.sys_linkat(task, [a, b, c, d], e),
        SYMLINK => kernel.sys_symlinkat(task, a, AT_FDCWD, b),
        SYMLINKAT => kernel.sys_symlinkat(task, a, b, c),
        CHMOD => kernel.sys_fchmodat(task, AT_FDCWD, a, b, 0),
        FCHMOD => kernel.sys_fchmod(task, a, b),
        FCHMODAT => kernel.sys_fchmodat(task, a, b, c, 0),
        FCHMODAT2 => kernel.sys_fchmodat(task, a, b, c, d),
        CHOWN => kernel.sys_fchownat(task, AT_FDCWD, a, [b, c], 0),
        LCHOWN => kernel.sys_fchownat(task, AT_FDCWD, a, [b, c], AT_SYMLINK_NOFOLLOW),
        FCHOWN => kernel.sys_fchown(task, a, [b, c]),
        FCHOWNAT => kernel.sys_fchownat(task, a, b, [c, d], e),
        UTIME => kernel.sys_utime(task, a, b),
        UTIMES => kernel.sys_futimesat(task, AT_FDCWD, a, b),
        FUTIMESAT => kernel.sys_futimesat(task, a, b, c),
        UTIMENSAT => kernel.sys_utimensat(task, a, b, c, d),
        TRUNCATE => kernel.sys_truncate(task, a, b),
        FTRUNCATE => kernel.sys_ftruncate(task, a, b),
        FALLOCATE => kernel.sys_fallocate(task, a, b, c, d),
        FSYNC | FDATASYNC | SYNC_FILE_RANGE => kernel.sys_fsync(task, a),
        SYNCFS => kernel.sys_syncfs(task, a),
        SYNC => {
            kernel.host.sync();
            Ok(0)
        }
        FADVISE64 => kernel.sys_advise(task, a, d),
        READAHEAD => kernel.sys_advise(task, a, 0),
        CHDIR => kernel.sys_chdir(task, a),
        FCHDIR => kernel.sys_fchdir(task, a),
        UMASK => kernel.sys_umask(task, a),
        PREADV => kernel.sys_vectors_at(task, [a, b, c, d], None, false),
        PWRITEV => kernel.sys_vectors_at(task, [a, b, c, d], None, true),
        PREADV2 => kernel.sys_vectors_at(task, [a, b, c, d], Some(f), false),
        PWRITEV2 => kernel.sys_vectors_at(task, [a, b, c, d], Some(f), true),
        SENDFILE => kernel.sys_sendfile(task, a, b, c, d),
        COPY_FILE_RANGE => kernel.sys_copy_file_range(task, [a, b, c, d, e, f]),
        FLOCK => kernel.sys_flock(task, a, b),
        GETXATTR | SETXATTR | LISTXATTR | REMOVEXATTR => kernel.sys_path_attributes(task, a, true),
        LGETXATTR | LSETXATTR | LLISTXATTR | LREMOVEXATTR => {
            kernel.sys_path_attributes(task, a, false)
        }
        FGETXATTR | FSETXATTR | FLISTXATTR | FREMOVEXATTR => {
            kernel.sys_descriptor_attributes(task, a)
        }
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
