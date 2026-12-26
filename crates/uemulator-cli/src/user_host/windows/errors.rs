//! Windows' error codes as Linux's.

use std::io;

use uemulator::Errno;
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Networking::WinSock::*;

const ERRORS: &[(u32, Errno)] = &[
    (ERROR_INVALID_FUNCTION, Errno::EINVAL),
    (ERROR_FILE_NOT_FOUND, Errno::ENOENT),
    (ERROR_PATH_NOT_FOUND, Errno::ENOENT),
    (ERROR_TOO_MANY_OPEN_FILES, Errno::EMFILE),
    (ERROR_ACCESS_DENIED, Errno::EACCES),
    (ERROR_INVALID_HANDLE, Errno::EBADF),
    (ERROR_NOT_ENOUGH_MEMORY, Errno::ENOMEM),
    (ERROR_OUTOFMEMORY, Errno::ENOMEM),
    (ERROR_INVALID_ACCESS, Errno::EACCES),
    (ERROR_INVALID_DRIVE, Errno::ENOENT),
    (ERROR_CURRENT_DIRECTORY, Errno::EBUSY),
    (ERROR_NOT_SAME_DEVICE, Errno::EXDEV),
    (ERROR_WRITE_PROTECT, Errno::EROFS),
    (ERROR_NOT_READY, Errno::ENXIO),
    (ERROR_SEEK, Errno::EINVAL),
    (ERROR_SHARING_VIOLATION, Errno::EBUSY),
    (ERROR_LOCK_VIOLATION, Errno::EAGAIN),
    (ERROR_NOT_SUPPORTED, Errno::EOPNOTSUPP),
    (ERROR_BAD_NETPATH, Errno::ENOENT),
    (ERROR_BAD_NET_NAME, Errno::ENOENT),
    (ERROR_NETNAME_DELETED, Errno::EIO),
    (ERROR_NETWORK_ACCESS_DENIED, Errno::EACCES),
    (ERROR_FILE_EXISTS, Errno::EEXIST),
    (ERROR_INVALID_PARAMETER, Errno::EINVAL),
    (ERROR_BROKEN_PIPE, Errno::EPIPE),
    (ERROR_DISK_FULL, Errno::ENOSPC),
    (ERROR_HANDLE_DISK_FULL, Errno::ENOSPC),
    (ERROR_DISK_QUOTA_EXCEEDED, Errno::EDQUOT),
    (ERROR_CALL_NOT_IMPLEMENTED, Errno::ENOSYS),
    (ERROR_INSUFFICIENT_BUFFER, Errno::ERANGE),
    (ERROR_INVALID_NAME, Errno::ENOENT),
    (ERROR_NEGATIVE_SEEK, Errno::EINVAL),
    (ERROR_DIR_NOT_EMPTY, Errno::ENOTEMPTY),
    (ERROR_BUSY, Errno::EBUSY),
    (ERROR_ALREADY_EXISTS, Errno::EEXIST),
    (ERROR_FILENAME_EXCED_RANGE, Errno::ENAMETOOLONG),
    (ERROR_FILE_TOO_LARGE, Errno::EFBIG),
    (ERROR_NO_DATA, Errno::EPIPE),
    (ERROR_PIPE_NOT_CONNECTED, Errno::EPIPE),
    (ERROR_PIPE_BUSY, Errno::EBUSY),
    (ERROR_DIRECTORY, Errno::ENOTDIR),
    (ERROR_DELETE_PENDING, Errno::ENOENT),
    (ERROR_OPERATION_ABORTED, Errno::EINTR),
    (ERROR_NOACCESS, Errno::EFAULT),
    (ERROR_IO_DEVICE, Errno::EIO),
    (ERROR_TOO_MANY_LINKS, Errno::EMLINK),
    (ERROR_USER_MAPPED_FILE, Errno::ETXTBSY),
    (ERROR_PRIVILEGE_NOT_HELD, Errno::EPERM),
    (ERROR_FILE_CORRUPT, Errno::EIO),
    (ERROR_NOT_A_REPARSE_POINT, Errno::EINVAL),
    // A link that Windows cannot follow, WSL's and ours among them.
    (ERROR_CANT_ACCESS_FILE, Errno::ELOOP),
    (ERROR_STOPPED_ON_SYMLINK, Errno::ELOOP),
    (ERROR_CANT_RESOLVE_FILENAME, Errno::ELOOP),
    (WSAEINTR as u32, Errno::EINTR),
    (WSAEBADF as u32, Errno::EBADF),
    (WSAEACCES as u32, Errno::EACCES),
    (WSAEFAULT as u32, Errno::EFAULT),
    (WSAEINVAL as u32, Errno::EINVAL),
    (WSAEMFILE as u32, Errno::EMFILE),
    (WSAEWOULDBLOCK as u32, Errno::EAGAIN),
    (WSAEINPROGRESS as u32, Errno::EINPROGRESS),
    (WSAEALREADY as u32, Errno::EALREADY),
    (WSAENOTSOCK as u32, Errno::ENOTSOCK),
    (WSAEDESTADDRREQ as u32, Errno::EDESTADDRREQ),
    (WSAEMSGSIZE as u32, Errno::EMSGSIZE),
    (WSAEPROTOTYPE as u32, Errno::EPROTOTYPE),
    (WSAENOPROTOOPT as u32, Errno::ENOPROTOOPT),
    (WSAEPROTONOSUPPORT as u32, Errno::EPROTONOSUPPORT),
    (WSAESOCKTNOSUPPORT as u32, Errno::ESOCKTNOSUPPORT),
    (WSAEOPNOTSUPP as u32, Errno::EOPNOTSUPP),
    (WSAEAFNOSUPPORT as u32, Errno::EAFNOSUPPORT),
    (WSAEADDRINUSE as u32, Errno::EADDRINUSE),
    (WSAEADDRNOTAVAIL as u32, Errno::EADDRNOTAVAIL),
    (WSAENETDOWN as u32, Errno::ENETDOWN),
    (WSAENETUNREACH as u32, Errno::ENETUNREACH),
    (WSAENETRESET as u32, Errno::ENETRESET),
    (WSAECONNABORTED as u32, Errno::ECONNABORTED),
    (WSAECONNRESET as u32, Errno::ECONNRESET),
    (WSAENOBUFS as u32, Errno::ENOBUFS),
    (WSAEISCONN as u32, Errno::EISCONN),
    (WSAENOTCONN as u32, Errno::ENOTCONN),
    (WSAESHUTDOWN as u32, Errno::EPIPE),
    (WSAETIMEDOUT as u32, Errno::ETIMEDOUT),
    (WSAECONNREFUSED as u32, Errno::ECONNREFUSED),
    (WSAEHOSTDOWN as u32, Errno::EHOSTDOWN),
    (WSAEHOSTUNREACH as u32, Errno::EHOSTUNREACH),
];

pub fn errno(error: io::Error) -> Errno {
    let code = error.raw_os_error().map(|code| code as u32);
    let known = ERRORS.iter().find(|(windows, _)| Some(*windows) == code);
    known.map_or(Errno::EIO, |&(_, errno)| errno)
}

/// The error of the Windows call that just failed.
pub fn last_errno() -> Errno {
    errno(io::Error::last_os_error())
}

/// For calls that return zero when they fail.
pub fn check(result: i32) -> Result<(), Errno> {
    if result == 0 {
        Err(last_errno())
    } else {
        Ok(())
    }
}
