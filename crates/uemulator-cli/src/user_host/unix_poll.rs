//! Waiting for descriptors.

use std::time::Duration;

use uemulator::PollEvents;

/// The events that every host has, with the host's bits, which need not be Linux's.
const EVENTS: [(PollEvents, libc::c_short); 4] = [
    (PollEvents::IN, libc::POLLIN),
    (PollEvents::OUT, libc::POLLOUT),
    (PollEvents::ERR, libc::POLLERR),
    (PollEvents::HUP, libc::POLLHUP),
];

/// Waits until a descriptor is ready for one of its events or `timeout` has passed, and leaves in
/// each entry what it is ready for.
pub fn poll(entries: &mut [(libc::c_int, PollEvents)], timeout: Option<Duration>) {
    let mut descriptors: Vec<libc::pollfd> = entries
        .iter()
        .map(|&(fd, events)| libc::pollfd {
            fd,
            events: EVENTS
                .iter()
                .filter(|(event, _)| events.intersects(*event))
                .fold(0, |bits, (_, bit)| bits | bit),
            revents: 0,
        })
        .collect();
    #[cfg(target_vendor = "apple")]
    if select_terminals(&mut descriptors, timeout) {
        return take_results(entries, &descriptors);
    }
    // SAFETY: a live array of that many `pollfd`s for the whole call.
    unsafe {
        libc::poll(
            descriptors.as_mut_ptr(),
            descriptors.len() as libc::nfds_t,
            timeout.map_or(-1, milliseconds),
        );
    }
    take_results(entries, &descriptors);
}

/// Rounded up, so a deadline has passed when `poll` returns. Zero stays zero.
fn milliseconds(timeout: Duration) -> libc::c_int {
    const NS_PER_MILLISECOND: u128 = 1_000_000;
    let milliseconds = timeout.as_nanos().div_ceil(NS_PER_MILLISECOND);
    libc::c_int::try_from(milliseconds).unwrap_or(libc::c_int::MAX)
}

fn take_results(entries: &mut [(libc::c_int, PollEvents)], descriptors: &[libc::pollfd]) {
    for (entry, descriptor) in entries.iter_mut().zip(descriptors) {
        entry.1 = EVENTS
            .iter()
            .filter(|(_, bit)| descriptor.revents & bit != 0)
            .fold(PollEvents::default(), |events, (event, _)| events | *event);
        // Closed: whoever reads it is to find out, not to wait.
        if descriptor.revents & libc::POLLNVAL != 0 {
            entry.1 = entry.1 | PollEvents::ERR;
        }
    }
}

/// `poll` says POLLNVAL for terminals and other devices on many versions of macOS, `select` works.
/// Returns false, having done nothing, when no entry is a terminal or `select` cannot take one.
#[cfg(any(target_vendor = "apple", test))]
fn select_terminals(entries: &mut [libc::pollfd], timeout: Option<Duration>) -> bool {
    // SAFETY: takes a number.
    let is_terminal = |fd| unsafe { libc::isatty(fd) } == 1;
    let fits = |fd| (0..libc::FD_SETSIZE as libc::c_int).contains(&fd);
    if !entries.iter().any(|entry| is_terminal(entry.fd))
        || !entries.iter().all(|entry| fits(entry.fd))
    {
        return false;
    }
    // SAFETY: a set of descriptors is an array of integers, and all zeros is the empty one.
    let mut sets: [libc::fd_set; 2] = unsafe { std::mem::zeroed() };
    let bits = [libc::POLLIN, libc::POLLOUT];
    for entry in &*entries {
        for (set, bit) in sets.iter_mut().zip(bits) {
            if entry.events & bit != 0 {
                // SAFETY: `fits` checked the number.
                unsafe { libc::FD_SET(entry.fd, set) };
            }
        }
    }
    let highest = entries.iter().map(|entry| entry.fd).max().unwrap_or(-1);
    let mut time = timeout.map(|timeout| libc::timeval {
        tv_sec: timeout.as_secs().min(i32::MAX as u64) as libc::time_t,
        tv_usec: timeout.subsec_nanos().div_ceil(1000).min(999_999) as libc::suseconds_t,
    });
    let [readable, writable] = &mut sets;
    // SAFETY: live sets, and a time or null.
    let count = unsafe {
        libc::select(
            highest + 1,
            readable,
            writable,
            std::ptr::null_mut(),
            time.as_mut().map_or(std::ptr::null_mut(), |time| time),
        )
    };
    if count < 0 {
        // The sets are undefined. EBADF comes back from `poll` with the entry it is about; after a
        // signal nothing is ready.
        return std::io::Error::last_os_error().raw_os_error() != Some(libc::EBADF);
    }
    for entry in entries {
        for (set, bit) in sets.iter().zip(bits) {
            // SAFETY: as above.
            if entry.events & bit != 0 && unsafe { libc::FD_ISSET(entry.fd, set) } {
                entry.revents |= bit;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::fd::AsRawFd;

    #[test]
    fn a_pipe_is_ready_once_it_has_data_and_after_its_end() {
        let (reader, mut writer) = std::io::pipe().unwrap();
        let ready = |fd: libc::c_int| {
            let mut entry = [(fd, PollEvents::IN)];
            poll(&mut entry, Some(Duration::ZERO));
            entry[0].1
        };
        assert_eq!(ready(reader.as_raw_fd()), PollEvents::default());
        writer.write_all(b"x").unwrap();
        assert_eq!(ready(reader.as_raw_fd()), PollEvents::IN);
        drop(writer);
        assert!(ready(reader.as_raw_fd()).intersects(PollEvents::HUP));
    }

    #[test]
    fn timeouts_round_up() {
        assert_eq!(milliseconds(Duration::ZERO), 0);
        assert_eq!(milliseconds(Duration::from_nanos(1)), 1);
        assert_eq!(milliseconds(Duration::from_millis(5)), 5);
        assert_eq!(milliseconds(Duration::MAX), libc::c_int::MAX);
    }

    #[test]
    fn a_terminal_is_waited_for_with_select() {
        let (mut primary, mut secondary) = (0, 0);
        // SAFETY: two numbers to write, and nothing else asked for.
        let result = unsafe {
            libc::openpty(
                &mut primary,
                &mut secondary,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(result, 0);
        let select = |fd: libc::c_int| {
            let mut entry = [libc::pollfd {
                fd,
                events: libc::POLLIN | libc::POLLOUT,
                revents: 0,
            }];
            let done = select_terminals(&mut entry, Some(Duration::from_millis(1)));
            done.then_some(entry[0].revents)
        };
        assert_eq!(select(secondary), Some(libc::POLLOUT));
        // SAFETY: open descriptors, closed once.
        unsafe {
            assert_eq!(libc::write(primary, b"line\n".as_ptr().cast(), 5), 5);
            assert_eq!(select(secondary), Some(libc::POLLIN | libc::POLLOUT));
            libc::close(primary);
            libc::close(secondary);
        }
        let (reader, _writer) = std::io::pipe().unwrap();
        assert_eq!(select(reader.as_raw_fd()), None);
    }
}
