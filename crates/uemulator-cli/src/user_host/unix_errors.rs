//! The host's error numbers as Linux's. They are the same up to ERANGE on every Unix but for two,
//! and unrelated from there on.

use std::io;

use uemulator::Errno;

/// `NAME` for each error that is called the same on both sides.
macro_rules! same_names {
    ($($name:ident),* $(,)?) => {
        [$((libc::$name, Errno::$name)),*]
    };
}

const ERRORS: &[(libc::c_int, Errno)] = &same_names![
    EPERM,
    ENOENT,
    ESRCH,
    EINTR,
    EIO,
    ENXIO,
    E2BIG,
    ENOEXEC,
    EBADF,
    ECHILD,
    EAGAIN,
    ENOMEM,
    EACCES,
    EFAULT,
    ENOTBLK,
    EBUSY,
    EEXIST,
    EXDEV,
    ENODEV,
    ENOTDIR,
    EISDIR,
    EINVAL,
    ENFILE,
    EMFILE,
    ENOTTY,
    ETXTBSY,
    EFBIG,
    ENOSPC,
    ESPIPE,
    EROFS,
    EMLINK,
    EPIPE,
    EDOM,
    ERANGE,
    EDEADLK,
    ENAMETOOLONG,
    ENOLCK,
    ENOSYS,
    ENOTEMPTY,
    ELOOP,
    ENOMSG,
    EIDRM,
    ENOSTR,
    ENODATA,
    ETIME,
    ENOSR,
    EREMOTE,
    ENOLINK,
    EPROTO,
    EMULTIHOP,
    EBADMSG,
    EOVERFLOW,
    EILSEQ,
    EUSERS,
    ENOTSOCK,
    EDESTADDRREQ,
    EMSGSIZE,
    EPROTOTYPE,
    ENOPROTOOPT,
    EPROTONOSUPPORT,
    ESOCKTNOSUPPORT,
    EOPNOTSUPP,
    EPFNOSUPPORT,
    EAFNOSUPPORT,
    EADDRINUSE,
    EADDRNOTAVAIL,
    ENETDOWN,
    ENETUNREACH,
    ENETRESET,
    ECONNABORTED,
    ECONNRESET,
    ENOBUFS,
    EISCONN,
    ENOTCONN,
    ESHUTDOWN,
    ETOOMANYREFS,
    ETIMEDOUT,
    ECONNREFUSED,
    EHOSTDOWN,
    EHOSTUNREACH,
    EALREADY,
    EINPROGRESS,
    ESTALE,
    EDQUOT,
    ECANCELED,
    EOWNERDEAD,
    ENOTRECOVERABLE,
];

/// Those Linux has and the BSDs do not.
#[cfg(any(target_os = "linux", target_os = "android"))]
const OWN_ERRORS: &[(libc::c_int, Errno)] = &same_names![
    ECHRNG,
    EL2NSYNC,
    EL3HLT,
    EL3RST,
    ELNRNG,
    EUNATCH,
    ENOCSI,
    EL2HLT,
    EBADE,
    EBADR,
    EXFULL,
    ENOANO,
    EBADRQC,
    EBADSLT,
    EBFONT,
    ENONET,
    ENOPKG,
    EADV,
    ESRMNT,
    ECOMM,
    EDOTDOT,
    ENOTUNIQ,
    EBADFD,
    EREMCHG,
    ELIBACC,
    ELIBBAD,
    ELIBSCN,
    ELIBMAX,
    ELIBEXEC,
    ERESTART,
    ESTRPIPE,
    EUCLEAN,
    ENOTNAM,
    ENAVAIL,
    EISNAM,
    EREMOTEIO,
    ENOMEDIUM,
    EMEDIUMTYPE,
    ENOKEY,
    EKEYEXPIRED,
    EKEYREVOKED,
    EKEYREJECTED,
    ERFKILL,
    EHWPOISON,
];

/// Those Darwin has and Linux does not.
#[cfg(target_vendor = "apple")]
const OWN_ERRORS: &[(libc::c_int, Errno)] = &[
    // A number of its own there; Linux has one for both names.
    (libc::ENOTSUP, Errno::EOPNOTSUPP),
    (libc::ENOATTR, Errno::ENODATA),
    (libc::EFTYPE, Errno::EINVAL),
    (libc::EAUTH, Errno::EACCES),
    (libc::ENEEDAUTH, Errno::EACCES),
    (libc::EPROCLIM, Errno::EAGAIN),
    (libc::EBADEXEC, Errno::ENOEXEC),
    (libc::EBADARCH, Errno::ENOEXEC),
    (libc::ESHLIBVERS, Errno::ENOEXEC),
    (libc::EBADMACHO, Errno::ENOEXEC),
    (libc::EPWROFF, Errno::EIO),
    (libc::EDEVERR, Errno::EIO),
    (libc::ENOPOLICY, Errno::EINVAL),
    (libc::EQFULL, Errno::ENOBUFS),
];

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
const OWN_ERRORS: &[(libc::c_int, Errno)] = &[];

pub fn errno(error: io::Error) -> Errno {
    let Some(number) = error.raw_os_error() else {
        // From `std` itself, before it asked the system.
        return match error.kind() {
            io::ErrorKind::InvalidInput => Errno::EINVAL,
            io::ErrorKind::WriteZero => Errno::ENOSPC,
            _ => Errno::EIO,
        };
    };
    let mut known = ERRORS.iter().chain(OWN_ERRORS);
    let found = known.find(|&&(host, _)| host == number);
    found.map_or(Errno::EIO, |&(_, errno)| errno)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_os = "linux")]
    fn on_linux_every_error_is_itself() {
        // 41 and 58 are EAGAIN and EDEADLK under other names, never used.
        let unused = [41, 58];
        for number in (1..=133).filter(|number| !unused.contains(number)) {
            assert_eq!(errno(io::Error::from_raw_os_error(number)), Errno(number));
        }
    }

    #[test]
    fn unknown_errors_are_input_output_errors() {
        assert_eq!(errno(io::Error::from_raw_os_error(9999)), Errno::EIO);
        assert_eq!(errno(io::Error::other("no number")), Errno::EIO);
    }
}
