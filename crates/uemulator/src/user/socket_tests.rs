//! Sockets through the system calls themselves: `Guest` is a loaded program whose task makes the
//! calls, with its arguments in its own memory.

use super::errno::Errno;
use super::file::{O_NONBLOCK, O_RDWR};
use super::host::PollEvents;
use super::kernel::Kernel;
use super::memory_network::STREAM_CAPACITY;
use super::socket::unix::BUFFER_BYTES;
use super::socket::{AF_INET, AF_NETLINK, AF_UNIX};
use super::syscall::{SyscallEnd, dispatch, number::*};
use super::task::{Resumed, Task, Wait};
use super::testkit::{MemoryHost, PROGRAM_BASE, elf_program, run_code};
use super::{UserConfig, UserExit};
use crate::JitMode;

const SOCK_STREAM: u64 = 1;
const SOCK_DGRAM: u64 = 2;
const SOCK_RAW: u64 = 3;
const SOCK_SEQPACKET: u64 = 5;
const SOL_SOCKET: u64 = 1;
const SO_ERROR: u64 = 4;
const SO_PASSCRED: u64 = 16;
const SO_PEERCRED: u64 = 17;
const SO_RCVTIMEO: u64 = 20;
const SO_LINGER: u64 = 13;
const SHUT_WR: u64 = 1;
const MSG_PEEK: u64 = 0x2;
const MSG_CTRUNC: u32 = 0x8;
const MSG_TRUNC: u64 = 0x20;
const MSG_DONTWAIT: u64 = 0x40;
const MSG_WAITALL: u64 = 0x100;
const SCM_RIGHTS: u32 = 1;
const SCM_CREDENTIALS: u32 = 2;
const F_GETFL: u64 = 3;
const F_SETFL: u64 = 4;
const FIONREAD: u64 = 0x541b;
const SIOCGIFCONF: u64 = 0x8912;
const SIOCGIFINDEX: u64 = 0x8933;

const DATA_BYTES: u64 = 4 << 20;
/// Where tests put arguments; `BULK` is far enough behind for them all.
const ARGUMENTS: u64 = PROGRAM_BASE + 0x1000;
const RESULTS: u64 = PROGRAM_BASE + 0x4000;
const BULK: u64 = PROGRAM_BASE + 0x1_0000;

struct Guest {
    kernel: Kernel,
    task: Box<Task>,
    host: MemoryHost,
}

/// A call's end as tests compare it.
#[derive(Debug, PartialEq)]
enum End {
    Value(u64),
    Failed(Errno),
    Sleeps,
}

impl Guest {
    fn new() -> Self {
        let host = MemoryHost::default();
        host.add_file("/program", &elf_program(&[0x90], DATA_BYTES));
        let config = UserConfig::new(
            Box::new(host.clone()),
            b"/program",
            vec![b"/program".to_vec()],
        )
        .memory_mib(32)
        .jit(JitMode::Off);
        let mut kernel = Kernel::new(config).unwrap();
        let task = Box::new(kernel.tasks.pop_first().unwrap().1);
        Guest { kernel, task, host }
    }

    /// Makes a call to its end or first sleep, and does what `Kernel::system_call` does then.
    fn try_call(&mut self, number: u64, arguments: &[u64]) -> Result<u64, SyscallEnd> {
        let mut all = [0; 6];
        all[..arguments.len()].copy_from_slice(arguments);
        let result = dispatch(&mut self.kernel, &mut self.task, number, all);
        self.task.resumed = None;
        if !matches!(result, Err(SyscallEnd::Sleep(_))) {
            self.task.sleep_deadline_ns = None;
            self.task.transferred = 0;
        }
        result
    }

    fn end(&mut self, number: u64, arguments: &[u64]) -> End {
        match self.try_call(number, arguments) {
            Ok(value) => End::Value(value),
            Err(SyscallEnd::Error(errno)) => End::Failed(errno),
            Err(SyscallEnd::Sleep(_)) => End::Sleeps,
            Err(_) => panic!("the program ended"),
        }
    }

    #[track_caller]
    fn call(&mut self, number: u64, arguments: &[u64]) -> u64 {
        match self.end(number, arguments) {
            End::Value(value) => value,
            other => panic!("system call {number}: {other:?}"),
        }
    }

    #[track_caller]
    fn errno(&mut self, number: u64, arguments: &[u64]) -> Errno {
        match self.end(number, arguments) {
            End::Failed(errno) => errno,
            other => panic!("system call {number}: {other:?}"),
        }
    }

    #[track_caller]
    fn sleep(&mut self, number: u64, arguments: &[u64]) -> Wait {
        match self.try_call(number, arguments) {
            Err(SyscallEnd::Sleep(wait)) => wait,
            Ok(value) => panic!("system call {number} returned {value}"),
            Err(_) => panic!("system call {number} failed"),
        }
    }

    fn put(&mut self, at: u64, bytes: &[u8]) {
        self.kernel.write(&self.task, at, bytes).unwrap();
    }

    fn get(&mut self, at: u64, count: usize) -> Vec<u8> {
        let mut bytes = vec![0; count];
        self.kernel.read(&self.task, at, &mut bytes).unwrap();
        bytes
    }

    fn get_u32(&mut self, at: u64) -> u32 {
        self.kernel.read_u32(&self.task, at).unwrap()
    }

    /// A pair of connected Unix sockets.
    fn pair(&mut self, kind: u64) -> (u64, u64) {
        self.call(SOCKETPAIR, &[AF_UNIX as u64, kind, 0, RESULTS]);
        (
            self.get_u32(RESULTS) as u64,
            self.get_u32(RESULTS + 4) as u64,
        )
    }

    fn write_text(&mut self, socket: u64, text: &str) {
        self.put(BULK, text.as_bytes());
        let count = text.len() as u64;
        assert_eq!(self.call(WRITE, &[socket, BULK, count]), count);
    }

    #[track_caller]
    fn read_text(&mut self, socket: u64) -> String {
        let count = self.call(READ, &[socket, BULK, 100]);
        String::from_utf8(self.get(BULK, count as usize)).unwrap()
    }

    fn inet_address(&mut self, port: u16) -> u64 {
        let mut address = [2, 0, 0, 0, 127, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        address[2..4].copy_from_slice(&port.to_be_bytes());
        self.put(ARGUMENTS, &address);
        ARGUMENTS
    }

    /// The address and length of a Unix name; an abstract one starts with a zero.
    fn unix_address(&mut self, name: &str) -> [u64; 2] {
        self.put(ARGUMENTS, &AF_UNIX.to_le_bytes());
        self.put(ARGUMENTS + 2, name.as_bytes());
        [ARGUMENTS, 2 + name.len() as u64]
    }

    /// A listening internet socket, a client and what accepting it gave.
    fn connection(&mut self) -> (u64, u64) {
        let listener = self.call(SOCKET, &[AF_INET as u64, SOCK_STREAM, 0]);
        let address = self.inet_address(80);
        self.call(BIND, &[listener, address, 16]);
        self.call(LISTEN, &[listener, 5]);
        let client = self.call(SOCKET, &[AF_INET as u64, SOCK_STREAM, 0]);
        self.sleep(CONNECT, &[client, address, 16]);
        assert_eq!(self.call(CONNECT, &[client, address, 16]), 0);
        let server = self.call(ACCEPT, &[listener]);
        self.call(CLOSE, &[listener]);
        (client, server)
    }

    /// Builds a `msghdr` for `count` bytes at `BULK` with control data at `ARGUMENTS + 0x200`.
    fn message(&mut self, count: u64, control: Option<&[u8]>, room: u64) -> u64 {
        let (at, vector, control_at) = (ARGUMENTS + 0x100, ARGUMENTS + 0x180, ARGUMENTS + 0x200);
        if let Some(control) = control {
            self.put(control_at, control);
        }
        self.put(vector, &[BULK.to_le_bytes(), count.to_le_bytes()].concat());
        let fields = [0, 0, vector, 1, control_at, room, 0];
        self.put(at, &fields.map(u64::to_le_bytes).concat());
        at
    }

    fn send_files(&mut self, socket: u64, text: &str, files: &[u64]) -> End {
        let mut control = (16 + 4 * files.len() as u64).to_le_bytes().to_vec();
        control.extend(1u32.to_le_bytes());
        control.extend(SCM_RIGHTS.to_le_bytes());
        for &file in files {
            control.extend((file as u32).to_le_bytes());
        }
        self.put(BULK, text.as_bytes());
        let room = control.len() as u64;
        let message = self.message(text.len() as u64, Some(&control), room);
        self.end(SENDMSG, &[socket, message, 0])
    }

    /// The text, the flags and the control messages by type.
    fn receive_message(&mut self, socket: u64, room: u64) -> (String, u32, Vec<(u32, Vec<u8>)>) {
        let message = self.message(100, None, room);
        let count = self.call(RECVMSG, &[socket, message, 0]);
        let text = String::from_utf8(self.get(BULK, count as usize)).unwrap();
        let flags = self.get_u32(message + 48);
        let length = self.kernel.read_u64(&self.task, message + 40).unwrap();
        let control = self.get(ARGUMENTS + 0x200, length as usize);
        let mut rest = control.as_slice();
        let mut messages = Vec::new();
        while rest.len() >= 16 {
            let length = u64::from_le_bytes(rest[..8].try_into().unwrap()) as usize;
            let kind = u32::from_le_bytes(rest[12..16].try_into().unwrap());
            messages.push((kind, rest[16..length].to_vec()));
            rest = &rest[length.next_multiple_of(8).min(rest.len())..];
        }
        (text, flags, messages)
    }
}

fn is_over(wait: &Wait) -> bool {
    let always = PollEvents::ERR | PollEvents::HUP;
    wait.files
        .iter()
        .any(|(file, events)| file.object.poll().intersects(*events | always))
}

#[test]
fn a_connection_carries_bytes_and_ends() {
    let mut guest = Guest::new();
    let (client, server) = guest.connection();
    let address = guest.inet_address(80);
    assert_eq!(guest.errno(CONNECT, &[client, address, 16]), Errno::EISCONN);

    let wait = guest.sleep(READ, &[server, BULK, 100]);
    assert!(!is_over(&wait));
    guest.write_text(client, "hello");
    assert!(is_over(&wait));
    guest.call(IOCTL, &[server, FIONREAD, RESULTS]);
    assert_eq!(guest.get_u32(RESULTS), 5);
    assert_eq!(guest.call(RECVFROM, &[server, BULK, 2, MSG_PEEK]), 2);
    assert_eq!(guest.read_text(server), "hello");

    guest.put(RESULTS, &6u32.to_le_bytes());
    guest.call(GETPEERNAME, &[client, RESULTS + 8, RESULTS]);
    assert_eq!(guest.get_u32(RESULTS), 16);
    assert_eq!(guest.get(RESULTS + 8, 8), [2, 0, 0, 80, 127, 0, 0, 0]);

    guest.call(SHUTDOWN, &[client, SHUT_WR]);
    assert_eq!(guest.read_text(server), "");
}

#[test]
fn a_nonblocking_connect_reports_through_so_error() {
    let mut guest = Guest::new();
    let socket = guest.call(
        SOCKET,
        &[AF_INET as u64, SOCK_STREAM | O_NONBLOCK as u64, 0],
    );
    let address = guest.inet_address(81);
    let connect = [socket, address, 16];
    assert_eq!(guest.errno(CONNECT, &connect), Errno::EINPROGRESS);
    guest.put(RESULTS, &4u32.to_le_bytes());
    for expected in [Errno::ECONNREFUSED.0 as u32, 0] {
        guest.call(
            GETSOCKOPT,
            &[socket, SOL_SOCKET, SO_ERROR, RESULTS + 4, RESULTS],
        );
        assert_eq!(guest.get_u32(RESULTS + 4), expected);
    }
    assert_eq!(guest.errno(CONNECT, &connect), Errno::ECONNABORTED);
    assert_eq!(guest.errno(CONNECT, &connect), Errno::EINPROGRESS);
    // Nobody took the error this time, so the call has it.
    assert_eq!(guest.errno(CONNECT, &connect), Errno::ECONNREFUSED);
}

#[test]
fn a_blocking_send_returns_only_when_everything_is_sent() {
    let mut guest = Guest::new();
    let (client, server) = guest.connection();
    let total = STREAM_CAPACITY as u64 * 2 + 7;
    let pattern: Vec<u8> = (0..total).map(|index| (index % 251) as u8).collect();
    guest.put(BULK, &pattern);
    let received_at = BULK + 0x10_0000;
    let mut received = 0;
    let send = [client, BULK, total];
    let mut end = guest.end(WRITE, &send);
    while end == End::Sleeps {
        received += guest_read(&mut guest, server, received_at + received);
        // `guest_read` is another task's call and must not disturb what this one counts.
        end = guest.end(WRITE, &send);
    }
    assert_eq!(end, End::Value(total));
    while received < total {
        received += guest_read(&mut guest, server, received_at + received);
    }
    assert!(guest.get(received_at, total as usize) == pattern);

    fn guest_read(guest: &mut Guest, socket: u64, at: u64) -> u64 {
        let transferred = std::mem::take(&mut guest.task.transferred);
        let count = guest.call(READ, &[socket, at, 6000]);
        guest.task.transferred = transferred;
        count
    }
}

#[test]
fn a_nonblocking_send_returns_what_fits() {
    let mut guest = Guest::new();
    let (client, _server) = guest.connection();
    let count = STREAM_CAPACITY as u64 + 100;
    let send = [client, BULK, count, MSG_DONTWAIT];
    assert_eq!(guest.call(SENDTO, &send), STREAM_CAPACITY as u64);
    assert_eq!(guest.errno(SENDTO, &send), Errno::EAGAIN);
}

#[test]
fn waiting_for_all_bytes_keeps_the_first_ones() {
    let mut guest = Guest::new();
    for connect in [Guest::connection, |guest: &mut Guest| {
        guest.pair(SOCK_STREAM)
    }] {
        let (client, server) = connect(&mut guest);
        guest.write_text(client, "abc");
        let receive = [server, BULK + 0x100, 6, MSG_WAITALL];
        let wait = guest.sleep(RECVFROM, &receive);
        assert!(!is_over(&wait), "it would spin");
        assert_eq!(guest.task.transferred, 3);
        guest.task.transferred = 0;
        guest.write_text(client, "defgh");
        assert!(is_over(&wait));
        guest.task.transferred = 3;
        assert_eq!(guest.call(RECVFROM, &receive), 6);
        assert_eq!(guest.get(BULK + 0x100, 6), b"abcdef");
        // An end before that is a short count.
        guest.call(CLOSE, &[client]);
        assert_eq!(guest.call(RECVFROM, &receive), 2);
    }
}

#[test]
fn a_receive_gives_up_at_its_time_limit() {
    let mut guest = Guest::new();
    let (one, _other) = guest.pair(SOCK_STREAM);
    let limit = [2u64.to_le_bytes(), 500_000u64.to_le_bytes()].concat();
    guest.put(ARGUMENTS, &limit);
    guest.call(SETSOCKOPT, &[one, SOL_SOCKET, SO_RCVTIMEO, ARGUMENTS, 16]);
    let wait = guest.sleep(READ, &[one, BULK, 1]);
    let deadline = guest.kernel.now_ns() + 2_500_000_000;
    assert_eq!(wait.deadline_ns, Some(deadline));
    guest.task.resumed = Some(Resumed::Deadline);
    assert_eq!(guest.errno(READ, &[one, BULK, 1]), Errno::EAGAIN);
    guest.put(
        ARGUMENTS,
        &[0u64.to_le_bytes(), 1_000_000u64.to_le_bytes()].concat(),
    );
    assert_eq!(
        guest.errno(SETSOCKOPT, &[one, SOL_SOCKET, SO_RCVTIMEO, ARGUMENTS, 16]),
        Errno::EDOM
    );
}

#[test]
fn datagrams_keep_their_ends_and_senders() {
    let mut guest = Guest::new();
    let receiver = guest.call(SOCKET, &[AF_INET as u64, SOCK_DGRAM, 0]);
    let sender = guest.call(SOCKET, &[AF_INET as u64, SOCK_DGRAM, 0]);
    let address = guest.inet_address(53);
    guest.call(BIND, &[receiver, address, 16]);
    guest.put(BULK, b"question");
    assert_eq!(guest.call(SENDTO, &[sender, BULK, 8, 0, address, 16]), 8);
    assert_eq!(guest.call(SENDTO, &[sender, BULK, 3, 0, address, 16]), 3);
    guest.put(RESULTS, &16u32.to_le_bytes());
    let receive = [receiver, BULK, 4, MSG_TRUNC, RESULTS + 8, RESULTS];
    assert_eq!(guest.call(RECVFROM, &receive), 8);
    assert_eq!(guest.get_u32(RESULTS), 16);
    assert_eq!(guest.get(RESULTS + 12, 4), [127, 0, 0, 1]);
    // `read` of nothing does not take the next one, `recv` of nothing does.
    assert_eq!(guest.call(READ, &[receiver, BULK, 0]), 0);
    assert_eq!(guest.call(RECVFROM, &[receiver, BULK, 0, MSG_TRUNC]), 3);
    assert_eq!(
        guest.errno(RECVFROM, &[receiver, BULK, 9, MSG_DONTWAIT]),
        Errno::EAGAIN
    );
}

#[test]
fn several_messages_go_in_one_call_that_may_sleep_between_them() {
    let mut guest = Guest::new();
    let (one, other) = guest.pair(SOCK_DGRAM);
    guest.put(BULK, b"abcdef");
    let (messages, vectors) = (ARGUMENTS + 0x400, ARGUMENTS + 0x800);
    for index in 0..3u64 {
        let vector = vectors + index * 16;
        let fields = [BULK + index, index + 1];
        guest.put(vector, &fields.map(u64::to_le_bytes).concat());
        let message = [0, 0, vector, 1, 0, 0, 0, 0];
        guest.put(
            messages + index * 64,
            &message.map(u64::to_le_bytes).concat(),
        );
    }
    let calls = [other, messages, 3, 0, 0];
    assert_eq!(guest.call(SENDMMSG, &[one, messages, 2, 0]), 2);
    guest.sleep(RECVMMSG, &calls);
    assert_eq!(guest.task.transferred, 2);
    guest.task.transferred = 0;
    guest.write_text(one, "xyz");
    guest.task.transferred = 2;
    assert_eq!(guest.call(RECVMMSG, &calls), 3);
    let lengths: Vec<u32> = (0..3)
        .map(|index| guest.get_u32(messages + index * 64 + 56))
        .collect();
    assert_eq!(lengths, [1, 2, 3]);
}

#[test]
fn unix_streams_run_together_and_other_kinds_do_not() {
    let mut guest = Guest::new();
    for (kind, reads) in [
        (SOCK_STREAM, &["onetwo"][..]),
        (SOCK_DGRAM, &["one", "two"]),
        (SOCK_SEQPACKET, &["one", "two"]),
    ] {
        let (one, other) = guest.pair(kind);
        guest.write_text(one, "one");
        guest.write_text(one, "two");
        for &expected in reads {
            assert_eq!(guest.read_text(other), expected);
        }
        assert_eq!(guest.end(READ, &[other, BULK, 1]), End::Sleeps);
        guest.call(CLOSE, &[one]);
        // Only a datagram socket does not hear that the other one is gone.
        let (at_end, sending) = match kind {
            SOCK_DGRAM => (End::Sleeps, Errno::ECONNREFUSED),
            _ => (End::Value(0), Errno::EPIPE),
        };
        assert_eq!(guest.end(READ, &[other, BULK, 1]), at_end);
        assert_eq!(guest.errno(WRITE, &[other, BULK, 1]), sending);
        guest.call(CLOSE, &[other]);
    }
}

#[test]
fn closing_with_unread_data_resets_the_other_end_once() {
    let mut guest = Guest::new();
    let (one, other) = guest.pair(SOCK_STREAM);
    guest.write_text(one, "lost");
    guest.write_text(other, "kept");
    guest.call(CLOSE, &[other]);
    assert_eq!(guest.read_text(one), "kept");
    assert_eq!(guest.errno(READ, &[one, BULK, 1]), Errno::ECONNRESET);
    assert_eq!(guest.read_text(one), "");
}

#[test]
fn a_full_unix_stream_wakes_its_writer_when_it_is_read() {
    let mut guest = Guest::new();
    let (one, other) = guest.pair(SOCK_STREAM);
    let total = BUFFER_BYTES as u64 + 5;
    let wait = guest.sleep(WRITE, &[one, BULK, total]);
    assert!(!is_over(&wait));
    guest.task.transferred = 0;
    assert_eq!(guest.call(READ, &[other, BULK, 100]), 100);
    assert!(is_over(&wait));
    guest.task.transferred = BUFFER_BYTES as u64;
    assert_eq!(guest.call(WRITE, &[one, BULK, total]), total);
}

#[test]
fn names_connect_until_the_listener_is_gone() {
    let mut guest = Guest::new();
    for name in ["\0abstract", "/socket"] {
        let listener = guest.call(SOCKET, &[AF_UNIX as u64, SOCK_STREAM, 0]);
        assert_eq!(guest.errno(LISTEN, &[listener, 0]), Errno::EINVAL);
        let [at, size] = guest.unix_address(name);
        guest.call(BIND, &[listener, at, size]);
        let client = guest.call(SOCKET, &[AF_UNIX as u64, SOCK_STREAM, 0]);
        assert_eq!(guest.errno(BIND, &[client, at, size]), Errno::EADDRINUSE);
        let connect = [client, at, size];
        assert_eq!(guest.errno(CONNECT, &connect), Errno::ECONNREFUSED);
        guest.call(LISTEN, &[listener, 0]);
        guest.call(CONNECT, &connect);
        // The backlog is full, and room in it is something to wait for.
        let second = guest.call(SOCKET, &[AF_UNIX as u64, SOCK_STREAM, 0]);
        let wait = guest.sleep(CONNECT, &[second, at, size]);
        assert!(!is_over(&wait));
        let server = guest.call(ACCEPT, &[listener]);
        assert!(is_over(&wait));
        guest.call(CONNECT, &[second, at, size]);
        guest.write_text(client, "hi");
        assert_eq!(guest.read_text(server), "hi");

        guest.put(RESULTS, &110u32.to_le_bytes());
        guest.call(GETPEERNAME, &[client, RESULTS + 8, RESULTS]);
        let zero = !name.starts_with('\0') as u64;
        assert_eq!(guest.get_u32(RESULTS) as u64, size + zero);
        assert_eq!(guest.get(RESULTS + 10, name.len()), name.as_bytes());

        // Nobody accepted the second connection.
        guest.call(CLOSE, &[listener]);
        assert_eq!(guest.errno(READ, &[second, BULK, 1]), Errno::ECONNRESET);
        let third = guest.call(SOCKET, &[AF_UNIX as u64, SOCK_STREAM, 0]);
        let [at, size] = guest.unix_address(name);
        assert_eq!(
            guest.errno(CONNECT, &[third, at, size]),
            Errno::ECONNREFUSED
        );
    }
}

#[test]
fn a_connected_datagram_socket_hears_only_its_peer() {
    let mut guest = Guest::new();
    let (one, _other) = guest.pair(SOCK_DGRAM);
    let [at, size] = guest.unix_address("\0busy");
    guest.call(BIND, &[one, at, size]);
    let stranger = guest.call(SOCKET, &[AF_UNIX as u64, SOCK_DGRAM, 0]);
    assert_eq!(
        guest.errno(SENDTO, &[stranger, BULK, 1, 0, at, size]),
        Errno::EPERM
    );
    assert_eq!(guest.errno(WRITE, &[stranger, BULK, 1]), Errno::ENOTCONN);
    // The names of other kinds of sockets are other names.
    let stream = guest.call(SOCKET, &[AF_UNIX as u64, SOCK_STREAM, 0]);
    assert_eq!(
        guest.errno(CONNECT, &[stream, at, size]),
        Errno::ECONNREFUSED
    );
}

#[test]
fn passed_files_arrive_with_their_first_byte() {
    let mut guest = Guest::new();
    let (one, other) = guest.pair(SOCK_STREAM);
    let (passed, far) = guest.pair(SOCK_STREAM);
    guest.write_text(one, "a");
    assert_eq!(guest.send_files(one, "b", &[passed]), End::Value(1));
    guest.write_text(one, "c");
    guest.call(CLOSE, &[passed]);
    // The descriptor that is free now is the one it gets.
    let (text, flags, messages) = guest.receive_message(other, 64);
    let descriptor = (passed as u32).to_le_bytes().to_vec();
    assert_eq!((text.as_str(), flags), ("ab", 0));
    assert_eq!(messages, [(SCM_RIGHTS, descriptor)]);
    guest.write_text(passed, "through it");
    assert_eq!(guest.read_text(far), "through it");
    assert_eq!(guest.read_text(other), "c");
    assert_eq!(
        guest.send_files(one, "x", &[999]),
        End::Failed(Errno::EBADF)
    );
}

#[test]
fn files_without_room_are_closed() {
    let mut guest = Guest::new();
    let (one, other) = guest.pair(SOCK_STREAM);
    let (passed, far) = guest.pair(SOCK_STREAM);
    guest.send_files(one, "x", &[passed]);
    guest.call(CLOSE, &[passed]);
    assert_eq!(guest.end(READ, &[far, BULK, 1]), End::Sleeps);
    let (_, flags, messages) = guest.receive_message(other, 0);
    assert_eq!((flags, messages.len()), (MSG_CTRUNC, 0));
    assert_eq!(guest.read_text(far), "", "the last reference is gone");
}

#[test]
fn a_file_in_flight_to_a_closed_socket_is_closed() {
    let mut guest = Guest::new();
    let (passed, far) = guest.pair(SOCK_STREAM);
    // Each socket is in flight to the next: closing must not recurse over them.
    const DEPTH: usize = 100_000;
    let mut inner = passed;
    for _ in 0..DEPTH {
        let (one, other) = guest.pair(SOCK_DGRAM);
        assert_eq!(guest.send_files(one, "x", &[inner]), End::Value(1));
        guest.call(CLOSE, &[inner]);
        guest.call(CLOSE, &[one]);
        inner = other;
    }
    assert_eq!(guest.end(READ, &[far, BULK, 1]), End::Sleeps);
    guest.call(CLOSE, &[inner]);
    assert_eq!(guest.read_text(far), "");
}

#[test]
fn credentials_say_who_is_there() {
    let mut guest = Guest::new();
    let (one, other) = guest.pair(SOCK_STREAM);
    let mut expected = guest.task.process.to_le_bytes().to_vec();
    expected.extend([0; 8]);
    guest.put(RESULTS, &12u32.to_le_bytes());
    guest.call(
        GETSOCKOPT,
        &[one, SOL_SOCKET, SO_PEERCRED, RESULTS + 4, RESULTS],
    );
    assert_eq!(guest.get(RESULTS + 4, 12), expected);
    guest.write_text(one, "before");
    assert_eq!(guest.receive_message(other, 64).2, []);
    guest.put(ARGUMENTS, &1u32.to_le_bytes());
    guest.call(SETSOCKOPT, &[other, SOL_SOCKET, SO_PASSCRED, ARGUMENTS, 4]);
    guest.write_text(one, "after");
    let messages = guest.receive_message(other, 64).2;
    assert_eq!(messages, [(SCM_CREDENTIALS, expected)]);
}

#[test]
fn options_go_to_the_host_and_come_back() {
    let mut guest = Guest::new();
    let socket = guest.call(SOCKET, &[AF_INET as u64, SOCK_STREAM, 0]);
    guest.put(ARGUMENTS, &[1, 0, 0, 0, 9, 0, 0, 0]);
    guest.put(RESULTS, &8u32.to_le_bytes());
    let linger = [socket, SOL_SOCKET, SO_LINGER];
    guest.call(SETSOCKOPT, &[&linger[..], &[ARGUMENTS, 8]].concat());
    guest.call(GETSOCKOPT, &[&linger[..], &[RESULTS + 4, RESULTS]].concat());
    assert_eq!(guest.get(RESULTS + 4, 8), [1, 0, 0, 0, 9, 0, 0, 0]);
    assert_eq!(
        guest.errno(SETSOCKOPT, &[socket, SOL_SOCKET, SO_LINGER, ARGUMENTS, 4]),
        Errno::EINVAL
    );
    const UNKNOWN: u64 = 999;
    assert_eq!(
        guest.errno(SETSOCKOPT, &[socket, SOL_SOCKET, UNKNOWN, ARGUMENTS, 4]),
        Errno::ENOPROTOOPT
    );
    assert!(
        guest
            .host
            .log
            .lock()
            .unwrap()
            .iter()
            .any(|line| line.contains("1/999"))
    );
}

#[test]
fn a_host_without_a_network_has_no_internet_sockets() {
    let mut guest = Guest::new();
    *guest.host.has_network.lock().unwrap() = false;
    let kinds = [AF_INET as u64, SOCK_STREAM, 0];
    assert_eq!(guest.errno(SOCKET, &kinds), Errno::EAFNOSUPPORT);
    guest.pair(SOCK_STREAM);
    assert_eq!(guest.errno(LISTEN, &[0, 1]), Errno::ENOTSOCK);
}

#[test]
fn flags_of_a_socket_are_set_with_it() {
    let mut guest = Guest::new();
    let kind = SOCK_STREAM | O_NONBLOCK as u64;
    let socket = guest.call(SOCKET, &[AF_UNIX as u64, kind, 0]);
    let flags = (O_RDWR | O_NONBLOCK) as u64;
    assert_eq!(guest.call(FCNTL, &[socket, F_GETFL, 0]), flags);
    guest.call(FCNTL, &[socket, F_SETFL, 0]);
    assert_eq!(guest.call(FCNTL, &[socket, F_GETFL, 0]), O_RDWR as u64);
}

/// Bytes at a wrong address, sizes that overflow, control data that lies about its length.
#[test]
fn nonsense_from_the_program_is_an_error() {
    let mut guest = Guest::new();
    let (one, other) = guest.pair(SOCK_STREAM);
    assert_eq!(guest.errno(WRITE, &[one, 8, 5]), Errno::EFAULT);
    assert_eq!(guest.errno(CONNECT, &[one, 8, 16]), Errno::EFAULT);
    assert_eq!(guest.errno(CONNECT, &[one, BULK, u64::MAX]), Errno::EINVAL);
    assert_eq!(guest.errno(SENDMSG, &[one, u64::MAX - 3, 0]), Errno::EFAULT);
    let huge = [BULK, u64::MAX, BULK, u64::MAX];
    guest.put(ARGUMENTS, &huge.map(u64::to_le_bytes).concat());
    assert_eq!(guest.errno(WRITEV, &[one, ARGUMENTS, 2]), Errno::EINVAL);
    assert_eq!(guest.errno(READV, &[other, ARGUMENTS, 2]), Errno::EINVAL);
    for length in [0u64, 15, 17, u64::MAX] {
        let mut control = length.to_le_bytes().to_vec();
        control.extend([1, 0, 0, 0, 1, 0, 0, 0]);
        let message = guest.message(1, Some(&control), 16);
        assert_eq!(guest.errno(SENDMSG, &[one, message, 0]), Errno::EINVAL);
    }
    let message = guest.message(1, None, u64::MAX);
    assert_eq!(guest.errno(SENDMSG, &[one, message, 0]), Errno::ENOBUFS);
    // A bad address in the middle of a stream's data ends it there.
    guest.put(ARGUMENTS, &[BULK, 4, 8, 4].map(u64::to_le_bytes).concat());
    assert_eq!(guest.call(WRITEV, &[one, ARGUMENTS, 2]), 4);
    let (one, _other) = guest.pair(SOCK_DGRAM);
    assert_eq!(guest.errno(WRITEV, &[one, ARGUMENTS, 2]), Errno::EFAULT);
}

#[test]
fn interfaces_are_listed_by_netlink_and_ioctl() {
    let mut guest = Guest::new();
    let socket = guest.call(SOCKET, &[AF_NETLINK as u64, SOCK_RAW, 0]);
    const RTM_NEWLINK: u8 = 16;
    const RTM_GETLINK: u8 = 18;
    const RTM_NEWADDR: u8 = 20;
    const RTM_GETADDR: u8 = 22;
    const RTM_NEWROUTE: u8 = 24;
    const NLMSG_ERROR: u8 = 2;
    const NLMSG_DONE: u8 = 3;
    let mut ask = |kind: u8, flags: u16| {
        let mut request = vec![0; 32];
        request[0] = 32;
        request[4] = kind;
        request[6..8].copy_from_slice(&flags.to_le_bytes());
        request[8] = 42;
        guest.put(BULK, &request);
        assert_eq!(guest.call(WRITE, &[socket, BULK, 32]), 32);
        let count = guest.call(READ, &[socket, BULK, 4096]) as usize;
        let reply = guest.get(BULK, count);
        let mut kinds = Vec::new();
        let mut rest = reply.as_slice();
        while !rest.is_empty() {
            assert_eq!(rest[8], 42, "the request's sequence number");
            kinds.push(rest[4]);
            let length = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
            rest = &rest[length.next_multiple_of(4)..];
        }
        (kinds, reply)
    };
    const REQUEST: u16 = 1;
    const DUMP: u16 = 0x300;
    let (kinds, reply) = ask(RTM_GETLINK, REQUEST | DUMP);
    assert_eq!(kinds, [RTM_NEWLINK, NLMSG_DONE]);
    assert!(reply.windows(3).any(|bytes| bytes == b"lo\0"));
    let (kinds, reply) = ask(RTM_GETADDR, REQUEST | DUMP);
    assert_eq!(kinds, [RTM_NEWADDR, NLMSG_DONE]);
    assert!(reply.windows(4).any(|bytes| bytes == [127, 0, 0, 1]));
    let (kinds, reply) = ask(RTM_NEWROUTE, REQUEST);
    assert_eq!(kinds, [NLMSG_ERROR]);
    assert_eq!(reply[16..20], (-Errno::EPERM.0).to_le_bytes());

    let mut request = [0; 40];
    request[..2].copy_from_slice(b"lo");
    guest.put(ARGUMENTS, &request);
    guest.call(IOCTL, &[socket, SIOCGIFINDEX, ARGUMENTS]);
    assert_eq!(guest.get_u32(ARGUMENTS + 16), 1);
    guest.put(ARGUMENTS, &[100, 0, 0, 0, 0, 0, 0, 0]);
    guest.put(ARGUMENTS + 8, &BULK.to_le_bytes());
    guest.call(IOCTL, &[socket, SIOCGIFCONF, ARGUMENTS]);
    assert_eq!(guest.get_u32(ARGUMENTS), 40);
    assert_eq!(guest.get(BULK + 20, 4), [127, 0, 0, 1]);
}

/// A watch is used up by any change, also by one that is none for the task.
#[test]
fn a_change_of_no_interest_does_not_lose_the_next_one() {
    let mut guest = Guest::new();
    let (one, other) = guest.pair(SOCK_STREAM);
    let id = guest.task.id;
    let socket = guest.task.files.lock().unwrap().get(one as u32).unwrap();
    let wait = Wait {
        files: vec![(socket, PollEvents::IN)],
        deadline_ns: None,
    };
    let files = guest.task.files.clone();
    guest.kernel.watch(id, &wait);
    guest.task.wait = Some(wait);
    guest.kernel.tasks.insert(id, *guest.task);
    let far = files.lock().unwrap().get(other as u32).unwrap();
    let queue = |events| {
        let near = files.lock().unwrap().get(one as u32).unwrap();
        let socket = near.object_as::<super::socket::Socket>().unwrap();
        if let super::socket::Backend::Unix(endpoint) = socket.backend() {
            endpoint.notify_for_test(events);
        }
    };
    assert!(!guest.kernel.resume_sleepers());
    queue(PollEvents::OUT);
    assert!(!guest.kernel.resume_sleepers());
    far.write(b"x").unwrap();
    assert!(guest.kernel.resume_sleepers());
}

/// The calls as a program makes them, on the interpreter and the JIT.
#[test]
fn a_program_talks_to_itself() {
    // sub rsp, 16; socketpair(AF_UNIX, SOCK_STREAM, 0, rsp)
    // mov byte [rsp + 8], 42; write([rsp], rsp + 8, 1); read([rsp + 4], rsp + 9, 1)
    // movzx edi, byte [rsp + 9]; exit_group(edi)
    let code = [
        0x48, 0x83, 0xec, 0x10, 0xb8, 0x35, 0x00, 0x00, 0x00, 0xbf, 0x01, 0x00, 0x00, 0x00, 0xbe,
        0x01, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x49, 0x89, 0xe2, 0x0f, 0x05, 0xc6, 0x44, 0x24, 0x08,
        0x2a, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x8b, 0x3c, 0x24, 0x48, 0x8d, 0x74, 0x24, 0x08, 0xba,
        0x01, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x31, 0xc0, 0x8b, 0x7c, 0x24, 0x04, 0x48, 0x8d, 0x74,
        0x24, 0x09, 0x0f, 0x05, 0x0f, 0xb6, 0x7c, 0x24, 0x09, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f,
        0x05,
    ];
    let (exit, host) = run_code(&code, &[], |_| {});
    assert_eq!(exit, UserExit::Exited(42), "{:?}", host.log);
}
