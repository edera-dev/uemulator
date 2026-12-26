//! System calls, by Linux's x86-64 numbers. A handler is a method of `Kernel` in the module of its
//! subject that takes the calling task and returns a `SyscallResult`.

mod descriptor;
mod file;
mod futex;
mod identity;
mod memory;
mod net;
mod net_ioctl;
mod net_option;
mod path;
mod pidfd;
mod pipe;
mod poll;
mod process;
mod scheduling;
mod signal;
pub(crate) mod system;
mod terminal;
mod time;
mod timer;

use self::identity::IdKind;
use super::errno::Errno;
use super::file::{O_CREAT, O_TRUNC, O_WRONLY};
use super::kernel::Kernel;
use super::process::{CLONE_VFORK, CLONE_VM};
use super::task::{Task, Wait};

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
    pub const RT_SIGRETURN: u64 = 15;
    pub const IOCTL: u64 = 16;
    pub const PREAD64: u64 = 17;
    pub const PWRITE64: u64 = 18;
    pub const READV: u64 = 19;
    pub const WRITEV: u64 = 20;
    pub const ACCESS: u64 = 21;
    pub const PIPE: u64 = 22;
    pub const SELECT: u64 = 23;
    pub const SCHED_YIELD: u64 = 24;
    pub const MREMAP: u64 = 25;
    pub const MSYNC: u64 = 26;
    pub const MINCORE: u64 = 27;
    pub const MADVISE: u64 = 28;
    pub const DUP: u64 = 32;
    pub const DUP2: u64 = 33;
    pub const PAUSE: u64 = 34;
    pub const NANOSLEEP: u64 = 35;
    pub const GETITIMER: u64 = 36;
    pub const ALARM: u64 = 37;
    pub const SETITIMER: u64 = 38;
    pub const GETPID: u64 = 39;
    pub const SENDFILE: u64 = 40;
    pub const SOCKET: u64 = 41;
    pub const CONNECT: u64 = 42;
    pub const ACCEPT: u64 = 43;
    pub const SENDTO: u64 = 44;
    pub const RECVFROM: u64 = 45;
    pub const SENDMSG: u64 = 46;
    pub const RECVMSG: u64 = 47;
    pub const SHUTDOWN: u64 = 48;
    pub const BIND: u64 = 49;
    pub const LISTEN: u64 = 50;
    pub const GETSOCKNAME: u64 = 51;
    pub const GETPEERNAME: u64 = 52;
    pub const SOCKETPAIR: u64 = 53;
    pub const SETSOCKOPT: u64 = 54;
    pub const GETSOCKOPT: u64 = 55;
    pub const CLONE: u64 = 56;
    pub const FORK: u64 = 57;
    pub const VFORK: u64 = 58;
    pub const EXECVE: u64 = 59;
    pub const EXIT: u64 = 60;
    pub const WAIT4: u64 = 61;
    pub const KILL: u64 = 62;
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
    pub const GETRLIMIT: u64 = 97;
    pub const GETRUSAGE: u64 = 98;
    pub const SYSINFO: u64 = 99;
    pub const TIMES: u64 = 100;
    pub const GETUID: u64 = 102;
    pub const GETGID: u64 = 104;
    pub const SETUID: u64 = 105;
    pub const SETGID: u64 = 106;
    pub const GETEUID: u64 = 107;
    pub const GETEGID: u64 = 108;
    pub const SETPGID: u64 = 109;
    pub const GETPPID: u64 = 110;
    pub const GETPGRP: u64 = 111;
    pub const SETSID: u64 = 112;
    pub const SETREUID: u64 = 113;
    pub const SETREGID: u64 = 114;
    pub const GETGROUPS: u64 = 115;
    pub const SETGROUPS: u64 = 116;
    pub const SETRESUID: u64 = 117;
    pub const GETRESUID: u64 = 118;
    pub const SETRESGID: u64 = 119;
    pub const GETRESGID: u64 = 120;
    pub const GETPGID: u64 = 121;
    pub const SETFSUID: u64 = 122;
    pub const SETFSGID: u64 = 123;
    pub const GETSID: u64 = 124;
    pub const CAPGET: u64 = 125;
    pub const CAPSET: u64 = 126;
    pub const RT_SIGPENDING: u64 = 127;
    pub const RT_SIGTIMEDWAIT: u64 = 128;
    pub const RT_SIGQUEUEINFO: u64 = 129;
    pub const RT_SIGSUSPEND: u64 = 130;
    pub const SIGALTSTACK: u64 = 131;
    pub const UTIME: u64 = 132;
    pub const MKNOD: u64 = 133;
    pub const STATFS: u64 = 137;
    pub const FSTATFS: u64 = 138;
    pub const GETPRIORITY: u64 = 140;
    pub const SETPRIORITY: u64 = 141;
    pub const SCHED_SETPARAM: u64 = 142;
    pub const SCHED_GETPARAM: u64 = 143;
    pub const SCHED_SETSCHEDULER: u64 = 144;
    pub const SCHED_GETSCHEDULER: u64 = 145;
    pub const SCHED_GET_PRIORITY_MAX: u64 = 146;
    pub const SCHED_GET_PRIORITY_MIN: u64 = 147;
    pub const SCHED_RR_GET_INTERVAL: u64 = 148;
    pub const MLOCK: u64 = 149;
    pub const MUNLOCK: u64 = 150;
    pub const MLOCKALL: u64 = 151;
    pub const MUNLOCKALL: u64 = 152;
    pub const PRCTL: u64 = 157;
    pub const ARCH_PRCTL: u64 = 158;
    pub const SETRLIMIT: u64 = 160;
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
    pub const TKILL: u64 = 200;
    pub const TIME: u64 = 201;
    pub const FUTEX: u64 = 202;
    pub const SCHED_SETAFFINITY: u64 = 203;
    pub const SCHED_GETAFFINITY: u64 = 204;
    pub const EPOLL_CREATE: u64 = 213;
    pub const GETDENTS64: u64 = 217;
    pub const SET_TID_ADDRESS: u64 = 218;
    pub const RESTART_SYSCALL: u64 = 219;
    pub const FADVISE64: u64 = 221;
    pub const TIMER_CREATE: u64 = 222;
    pub const TIMER_SETTIME: u64 = 223;
    pub const TIMER_GETTIME: u64 = 224;
    pub const TIMER_GETOVERRUN: u64 = 225;
    pub const TIMER_DELETE: u64 = 226;
    pub const CLOCK_GETTIME: u64 = 228;
    pub const CLOCK_GETRES: u64 = 229;
    pub const CLOCK_NANOSLEEP: u64 = 230;
    pub const EXIT_GROUP: u64 = 231;
    pub const EPOLL_WAIT: u64 = 232;
    pub const EPOLL_CTL: u64 = 233;
    pub const TGKILL: u64 = 234;
    pub const UTIMES: u64 = 235;
    pub const WAITID: u64 = 247;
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
    pub const GET_ROBUST_LIST: u64 = 274;
    pub const SPLICE: u64 = 275;
    pub const TEE: u64 = 276;
    pub const SYNC_FILE_RANGE: u64 = 277;
    pub const VMSPLICE: u64 = 278;
    pub const UTIMENSAT: u64 = 280;
    pub const EPOLL_PWAIT: u64 = 281;
    pub const SIGNALFD: u64 = 282;
    pub const TIMERFD_CREATE: u64 = 283;
    pub const EVENTFD: u64 = 284;
    pub const FALLOCATE: u64 = 285;
    pub const TIMERFD_SETTIME: u64 = 286;
    pub const TIMERFD_GETTIME: u64 = 287;
    pub const ACCEPT4: u64 = 288;
    pub const SIGNALFD4: u64 = 289;
    pub const EVENTFD2: u64 = 290;
    pub const EPOLL_CREATE1: u64 = 291;
    pub const DUP3: u64 = 292;
    pub const PIPE2: u64 = 293;
    pub const PREADV: u64 = 295;
    pub const PWRITEV: u64 = 296;
    pub const RT_TGSIGQUEUEINFO: u64 = 297;
    pub const RECVMMSG: u64 = 299;
    pub const PRLIMIT64: u64 = 302;
    pub const SYNCFS: u64 = 306;
    pub const SENDMMSG: u64 = 307;
    pub const GETCPU: u64 = 309;
    pub const RENAMEAT2: u64 = 316;
    pub const GETRANDOM: u64 = 318;
    pub const MEMFD_CREATE: u64 = 319;
    pub const EXECVEAT: u64 = 322;
    pub const MEMBARRIER: u64 = 324;
    pub const MLOCK2: u64 = 325;
    pub const COPY_FILE_RANGE: u64 = 326;
    pub const PREADV2: u64 = 327;
    pub const PWRITEV2: u64 = 328;
    pub const PKEY_MPROTECT: u64 = 329;
    pub const PKEY_ALLOC: u64 = 330;
    pub const STATX: u64 = 332;
    pub const RSEQ: u64 = 334;
    pub const PIDFD_SEND_SIGNAL: u64 = 424;
    pub const PIDFD_OPEN: u64 = 434;
    pub const CLONE3: u64 = 435;
    pub const CLOSE_RANGE: u64 = 436;
    pub const OPENAT2: u64 = 437;
    pub const PIDFD_GETFD: u64 = 438;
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
        // Before the calls for any file: sockets have time limits, and their messages are whole.
        READ | READV | WRITE | WRITEV if kernel.is_socket(task, a) => {
            kernel.sys_socket_transfer(task, number, a, b, c)
        }
        IOCTL if kernel.is_socket(task, a) => kernel.sys_socket_ioctl(task, a, b, c),
        SOCKET => kernel.sys_socket(task, a, b, c),
        SOCKETPAIR => kernel.sys_socketpair(task, a, b, c, d),
        BIND => kernel.sys_bind(task, a, b, c),
        LISTEN => kernel.sys_listen(task, a, b),
        ACCEPT => kernel.sys_accept4(task, a, b, c, 0),
        ACCEPT4 => kernel.sys_accept4(task, a, b, c, d),
        CONNECT => kernel.sys_connect(task, a, b, c),
        GETSOCKNAME => kernel.sys_getsockname(task, a, b, c),
        GETPEERNAME => kernel.sys_getpeername(task, a, b, c),
        SHUTDOWN => kernel.sys_shutdown(task, a, b),
        SENDTO => kernel.sys_sendto(task, [a, b, c, d, e, f]),
        RECVFROM => kernel.sys_recvfrom(task, [a, b, c, d, e, f]),
        SENDMSG => kernel.sys_sendmsg(task, a, b, c),
        RECVMSG => kernel.sys_recvmsg(task, a, b, c),
        SENDMMSG => kernel.sys_sendmmsg(task, a, b, c, d),
        RECVMMSG => kernel.sys_recvmmsg(task, a, b, c, d, e),
        SETSOCKOPT => kernel.sys_setsockopt(task, a, b, c, d, e),
        GETSOCKOPT => kernel.sys_getsockopt(task, a, b, c, d, e),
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
            kernel.memory.write_back_everything();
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
        RT_SIGACTION => kernel.sys_rt_sigaction(task, a, b, c, d),
        RT_SIGPROCMASK => kernel.sys_rt_sigprocmask(task, a, b, c, d),
        RT_SIGRETURN => kernel.sys_rt_sigreturn(task),
        RT_SIGPENDING => kernel.sys_rt_sigpending(task, a, b),
        RT_SIGTIMEDWAIT => kernel.sys_rt_sigtimedwait(task, a, b, c, d),
        RT_SIGQUEUEINFO => kernel.sys_rt_sigqueueinfo(task, a, b, c),
        RT_TGSIGQUEUEINFO => kernel.sys_rt_tgsigqueueinfo(task, a, b, c, d),
        RT_SIGSUSPEND => kernel.sys_rt_sigsuspend(task, a, b),
        SIGALTSTACK => kernel.sys_sigaltstack(task, a, b),
        PAUSE => Err(SyscallEnd::Sleep(Wait::default())),
        KILL => kernel.sys_kill(task, a, b),
        TKILL => kernel.sys_tkill(task, a, b),
        TGKILL => kernel.sys_tgkill(task, a, b, c),
        // Interrupted calls are executed again themselves, so there is never one to restart.
        RESTART_SYSCALL => Err(Errno::EINTR.into()),
        SIGNALFD => kernel.sys_signalfd4(task, a, b, c, 0),
        SIGNALFD4 => kernel.sys_signalfd4(task, a, b, c, d),
        ALARM => kernel.sys_alarm(task, a),
        SETITIMER => kernel.sys_setitimer(task, a, b, c),
        GETITIMER => kernel.sys_getitimer(task, a, b),
        TIMER_CREATE => kernel.sys_timer_create(task, a, b, c),
        TIMER_SETTIME => kernel.sys_timer_settime(task, a, b, c, d),
        TIMER_GETTIME => kernel.sys_timer_gettime(task, a, b),
        TIMER_GETOVERRUN => kernel.sys_timer_getoverrun(task, a),
        TIMER_DELETE => kernel.sys_timer_delete(task, a),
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
        NANOSLEEP => kernel.sys_nanosleep(task, a, b),
        CLOCK_NANOSLEEP => kernel.sys_clock_nanosleep(task, a, b, c, d),
        CLOCK_GETTIME => kernel.sys_clock_gettime(task, a, b),
        CLOCK_GETRES => kernel.sys_clock_getres(task, a, b),
        GETTIMEOFDAY => kernel.sys_gettimeofday(task, a, b),
        TIME => kernel.sys_time(task, a),
        GETPID => Ok(task.process as u64),
        GETTID => Ok(task.id as u64),
        GETPPID => kernel.sys_getppid(task),
        CLONE => kernel.sys_clone(task, arguments),
        CLONE3 => kernel.sys_clone3(task, a, b),
        FORK => kernel.sys_fork(task, 0),
        VFORK => kernel.sys_fork(task, CLONE_VFORK | CLONE_VM),
        EXECVE => kernel.sys_execve(task, a, b, c),
        EXECVEAT => kernel.sys_execveat(task, a, b, c, d, e),
        WAIT4 => kernel.sys_wait4(task, a, b, c, d),
        WAITID => kernel.sys_waitid(task, arguments),
        EXIT => kernel.sys_exit(task, a),
        EXIT_GROUP => kernel.sys_exit_group(task, a),
        ARCH_PRCTL => kernel.sys_arch_prctl(task, a, b),
        SET_TID_ADDRESS => kernel.sys_set_tid_address(task, a),
        FUTEX => kernel.sys_futex(task, arguments),
        SET_ROBUST_LIST => kernel.sys_set_robust_list(task, a, b),
        GET_ROBUST_LIST => kernel.sys_get_robust_list(task, a, b, c),
        PIDFD_OPEN => kernel.sys_pidfd_open(task, a, b),
        PIDFD_GETFD => kernel.sys_pidfd_getfd(task, a, b, c),
        PIDFD_SEND_SIGNAL => kernel.sys_pidfd_send_signal(task, a, b, c, d),
        GETPGRP => Ok(kernel.group_of(task) as u64),
        GETPGID => kernel.sys_getpgid(task, a),
        SETPGID => kernel.sys_setpgid(task, a, b),
        GETSID => kernel.sys_getsid(task, a),
        SETSID => kernel.sys_setsid(task),
        SETUID => kernel.sys_setid(task, IdKind::User, a),
        SETGID => kernel.sys_setid(task, IdKind::Group, a),
        SETREUID => kernel.sys_setreid(task, IdKind::User, a, b),
        SETREGID => kernel.sys_setreid(task, IdKind::Group, a, b),
        SETRESUID => kernel.sys_setresid(task, IdKind::User, [a, b, c]),
        SETRESGID => kernel.sys_setresid(task, IdKind::Group, [a, b, c]),
        GETRESUID => kernel.sys_getresid(task, IdKind::User, [a, b, c]),
        GETRESGID => kernel.sys_getresid(task, IdKind::Group, [a, b, c]),
        SETFSUID => Ok(task.credentials.change_filesystem_user(a as u32) as u64),
        SETFSGID => Ok(task.credentials.change_filesystem_group(a as u32) as u64),
        GETGROUPS => kernel.sys_getgroups(task, a, b),
        SETGROUPS => kernel.sys_setgroups(task, a, b),
        CAPGET => kernel.sys_capget(task, a, b),
        CAPSET => kernel.sys_capset(task, a, b),
        PRCTL => kernel.sys_prctl(task, arguments),
        GETRLIMIT => kernel.sys_getrlimit(task, a, b),
        SETRLIMIT => kernel.sys_setrlimit(task, a, b),
        GETRUSAGE => kernel.sys_getrusage(task, a, b),
        TIMES => kernel.sys_times(task, a),
        SYSINFO => kernel.sys_sysinfo(task, a),
        SCHED_YIELD => kernel.sys_sched_yield(),
        GETCPU => kernel.sys_getcpu(task, a, b),
        GETPRIORITY => kernel.sys_getpriority(task, a, b),
        SETPRIORITY => kernel.sys_setpriority(task, a, b, c),
        SCHED_GETAFFINITY => kernel.sys_sched_getaffinity(task, a, b, c),
        SCHED_SETAFFINITY => kernel.sys_sched_setaffinity(task, a, b, c),
        SCHED_GETSCHEDULER => kernel.sys_sched_getscheduler(task, a),
        SCHED_SETSCHEDULER => kernel.sys_sched_setscheduler(task, a, Some(b), c),
        SCHED_GETPARAM => kernel.sys_sched_getparam(task, a, b),
        SCHED_SETPARAM => kernel.sys_sched_setscheduler(task, a, None, b),
        SCHED_GET_PRIORITY_MAX => kernel.sys_sched_priority_limit(a, true),
        SCHED_GET_PRIORITY_MIN => kernel.sys_sched_priority_limit(a, false),
        SCHED_RR_GET_INTERVAL => kernel.sys_sched_rr_get_interval(task, a, b),
        MEMBARRIER => kernel.sys_membarrier(task, a, b),
        // glibc registers one for every thread and does without; no need to log each time.
        RSEQ => Err(Errno::ENOSYS.into()),
        GETUID => Ok(task.credentials.user.real as u64),
        GETEUID => Ok(task.credentials.user.effective as u64),
        GETGID => Ok(task.credentials.group.real as u64),
        GETEGID => Ok(task.credentials.group.effective as u64),
        UNAME => kernel.sys_uname(task, a),
        PRLIMIT64 => kernel.sys_prlimit64(task, a, b, c, d),
        GETRANDOM => kernel.sys_getrandom(task, a, b, c),
        _ => {
            kernel.log_unimplemented(number, arguments);
            Err(Errno::ENOSYS.into())
        }
    }
}
