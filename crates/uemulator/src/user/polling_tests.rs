//! Pipes, epoll, timers and pseudo-terminals. What is expected here was read off a real Linux.

use std::sync::Arc;

use super::UserExit;
use super::epoll::{Epoll, can_be_polled};
use super::errno::Errno;
use super::event_files::EventCounter;
use super::file::{FileObject, O_RDONLY, O_RDWR, O_WRONLY, OpenFile};
use super::host::{Metadata, PollEvents};
use super::pidfd::ProcessFile;
use super::pipe::{PIPE_BUF, Pipe, PipeEnd};
use super::signalfd::SignalFile;
use super::terminal::{PtyMaster, PtySlave, TerminalControl, Terminals};
use super::termios::*;
use super::testkit::run_code;
use super::wait_queue::{Notified, Watcher};

const CAPACITY: usize = 64 << 10;
const EPOLLIN: u32 = 1;
const EPOLLOUT: u32 = 4;
const EPOLLERR_HUP: u32 = 0x18;
const EPOLLONESHOT: u32 = 1 << 30;
const EPOLLET: u32 = 1 << 31;

fn read(file: &dyn FileObject) -> Result<Vec<u8>, Errno> {
    let mut buffer = [0; 256];
    let count = file.read(&mut buffer)?;
    Ok(buffer[..count].to_vec())
}

#[test]
fn a_small_write_to_a_pipe_goes_in_whole_or_not_at_all() {
    let (reader, writer) = Pipe::pair(Metadata::default());
    assert_eq!(writer.write(&vec![1; CAPACITY + 1]), Ok(CAPACITY));
    assert_eq!(writer.poll(), PollEvents::PEER);
    let mut buffer = [0; 100];
    assert_eq!(reader.read(&mut buffer), Ok(100));
    assert_eq!(writer.write(&[2; 101]), Err(Errno::EAGAIN));
    assert_eq!(writer.write(&[2; PIPE_BUF + 1]), Err(Errno::EAGAIN));
    assert_eq!(writer.write(&[2; 100]), Ok(100));
    assert_eq!(reader.available(), Ok(CAPACITY));
}

#[test]
fn a_pipe_ends_with_its_last_writer_and_breaks_with_its_last_reader() {
    let (reader, writer) = Pipe::pair(Metadata::default());
    assert_eq!(read(&reader), Err(Errno::EAGAIN));
    writer.write(b"rest").unwrap();
    drop(writer);
    assert!(reader.poll().intersects(PollEvents::HUP));
    assert_eq!(read(&reader).unwrap(), b"rest");
    assert_eq!(read(&reader).unwrap(), b"");

    let (reader, writer) = Pipe::pair(Metadata::default());
    drop(reader);
    assert_eq!(
        writer.poll() & PollEvents(!PollEvents::PEER.0),
        PollEvents::OUT | PollEvents::ERR
    );
    assert_eq!(writer.write(b"x"), Err(Errno::EPIPE));
}

#[test]
fn a_fifo_opens_when_its_other_end_has_been_open_even_if_it_is_closed_again() {
    let fifo = Pipe::new(Metadata::default());
    let reader = fifo.open(O_RDONLY);
    assert!(!reader.has_met_peer());
    // No hang-up or error either: they would end the wait of `open`.
    assert_eq!(reader.poll(), PollEvents::default());
    drop(fifo.open(O_WRONLY));
    assert!(reader.has_met_peer());
    let writer = fifo.open(O_WRONLY);
    assert!(!writer.poll().intersects(PollEvents::ERR));
    drop(reader);
    assert!(writer.poll().intersects(PollEvents::ERR));
    drop(writer);
    let writer = fifo.open(O_WRONLY);
    assert!(!writer.has_met_peer());
    assert!(!writer.poll().intersects(PollEvents::ERR));
    assert!(fifo.open(O_RDWR).has_met_peer());
}

#[test]
fn pipe_capacity_is_a_power_of_two_that_holds_what_is_there() {
    let (_reader, writer) = Pipe::pair(Metadata::default());
    assert_eq!(writer.set_capacity(100_000), Ok(128 << 10));
    writer.write(&[0; 8192]).unwrap();
    assert_eq!(writer.set_capacity(1), Err(Errno::EBUSY));
    assert_eq!(writer.set_capacity(2 << 20), Err(Errno::EPERM));
    assert_eq!(writer.set_capacity(u64::MAX), Err(Errno::EINVAL));
}

#[test]
fn a_watcher_is_told_once_of_a_change() {
    let (reader, writer) = Pipe::pair(Metadata::default());
    let notified = Notified::default();
    let watcher = Watcher {
        task: 7,
        notified: notified.clone(),
    };
    reader.watch(&watcher);
    reader.watch(&watcher);
    writer.write(b"a").unwrap();
    writer.write(b"b").unwrap();
    assert_eq!(*notified.lock().unwrap(), [7]);
    reader.watch(&watcher);
    drop(writer);
    assert_eq!(*notified.lock().unwrap(), [7, 7]);
}

fn open(object: impl FileObject + 'static) -> Arc<OpenFile> {
    OpenFile::new(Box::new(object), b"", O_RDWR)
}

fn pipe() -> (Arc<OpenFile>, Arc<OpenFile>) {
    let (reader, writer): (PipeEnd, PipeEnd) = Pipe::pair(Metadata::default());
    (open(reader), open(writer))
}

fn wait(epoll: &Epoll) -> Vec<(u32, u64)> {
    let ready = epoll.take_ready(8).into_iter();
    ready.map(|event| (event.events, event.data)).collect()
}

#[test]
fn an_edge_is_reported_once_and_again_after_more_input() {
    let epoll = Epoll::default();
    let (reader, writer) = pipe();
    epoll.add(3, &reader, EPOLLIN | EPOLLET, 1).unwrap();
    assert_eq!(wait(&epoll), []);
    writer.object.write(b"abc").unwrap();
    assert_eq!(wait(&epoll), [(EPOLLIN, 1)]);
    assert_eq!(wait(&epoll), []);
    // Not looked at in between, and not empty: still an edge.
    writer.object.write(b"d").unwrap();
    assert_eq!(wait(&epoll), [(EPOLLIN, 1)]);
    reader.object.read(&mut [0]).unwrap();
    assert_eq!(wait(&epoll), []);
    epoll.modify(3, &reader, EPOLLIN | EPOLLET, 1).unwrap();
    assert_eq!(wait(&epoll), [(EPOLLIN, 1)]);
}

/// A host file cannot tell when more has come, so the program's own reads make the next edge.
struct AlwaysReady;

impl FileObject for AlwaysReady {
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(Metadata::default())
    }
}

#[test]
fn an_edge_of_a_host_file_comes_back_after_a_transfer() {
    let epoll = Epoll::default();
    let file = open(AlwaysReady);
    epoll.add(3, &file, EPOLLIN | EPOLLET, 1).unwrap();
    assert_eq!(wait(&epoll), [(EPOLLIN, 1)]);
    assert_eq!(wait(&epoll), []);
    file.transfers.notify(PollEvents::OUT);
    assert_eq!(wait(&epoll), []);
    file.transfers.notify(PollEvents::IN);
    assert_eq!(wait(&epoll), [(EPOLLIN, 1)]);
}

#[test]
fn one_shot_nesting_and_closed_files() {
    let epoll = Epoll::default();
    let (reader, writer) = pipe();
    writer.object.write(b"abc").unwrap();
    epoll.add(3, &reader, EPOLLIN | EPOLLONESHOT, 1).unwrap();
    assert_eq!(epoll.add(3, &reader, EPOLLIN, 1), Err(Errno::EEXIST));
    let (inner, outer) = (open(epoll), open(Epoll::default()));
    let instance = |file: &Arc<OpenFile>| file.object_as::<Epoll>().unwrap() as *const Epoll;
    // SAFETY: both live to the end of the test.
    let (inner_epoll, outer_epoll) = unsafe { (&*instance(&inner), &*instance(&outer)) };
    outer_epoll.add(4, &inner, EPOLLIN, 2).unwrap();
    assert_eq!(inner_epoll.add(5, &outer, EPOLLIN, 3), Err(Errno::ELOOP));
    assert_eq!(wait(outer_epoll), [(EPOLLIN, 2)]);
    assert_eq!(wait(inner_epoll), [(EPOLLIN, 1)]);
    assert_eq!(wait(inner_epoll), []);
    assert_eq!(wait(outer_epoll), []);
    inner_epoll.modify(3, &reader, EPOLLIN, 1).unwrap();
    drop(writer);
    assert_eq!(wait(inner_epoll), [(EPOLLIN | 0x10, 1)]);
    drop(reader);
    assert_eq!(wait(inner_epoll), []);
}

#[test]
fn epoll_takes_what_can_wait_and_nothing_else() {
    let process = ProcessFile {
        process: 1,
        has_ended: Arc::default(),
    };
    let signals = SignalFile {
        pending: Default::default(),
        mask: Default::default(),
    };
    for file in [open(process), open(signals), pipe().0] {
        assert!(can_be_polled(&file));
    }
    let mut host = super::testkit::MemoryHost::default();
    host.add_file("/file", b"");
    let regular = super::host::UserHost::open(&mut host, b"/file", &Default::default());
    assert!(!can_be_polled(&open(regular.unwrap())));
}

#[test]
fn a_small_result_array_gets_round_to_every_file() {
    let epoll = Epoll::default();
    let files: Vec<_> = (0..3).map(|_| open(EventCounter::new(1, false))).collect();
    for (number, file) in files.iter().enumerate() {
        epoll
            .add(number as u32, file, EPOLLOUT, number as u64)
            .unwrap();
    }
    let order: Vec<u64> = (0..6).map(|_| epoll.take_ready(1)[0].data).collect();
    assert_eq!(order, [0, 1, 2, 0, 1, 2]);
    assert_eq!(wait(&epoll)[0].0 & EPOLLERR_HUP, 0);
}

#[test]
fn a_timer_wakes_epoll_and_counts_its_expirations() {
    // timerfd_create(MONOTONIC); timerfd_settime(once, 50 ms); epoll_create1; EPOLL_CTL_ADD with
    // data 40; epoll_wait(-1); read; exit(events + data + expirations)
    let code = [
        0x48, 0x83, 0xec, 0x40, 0xb8, 0x1b, 0x01, 0x00, 0x00, 0xbf, 0x01, 0x00, 0x00, 0x00, 0x31,
        0xf6, 0x0f, 0x05, 0x89, 0xc3, 0x48, 0xc7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x00, 0x48, 0xc7,
        0x44, 0x24, 0x08, 0x00, 0x00, 0x00, 0x00, 0x48, 0xc7, 0x44, 0x24, 0x10, 0x00, 0x00, 0x00,
        0x00, 0x48, 0xc7, 0x44, 0x24, 0x18, 0x80, 0xf0, 0xfa, 0x02, 0xb8, 0x1e, 0x01, 0x00, 0x00,
        0x89, 0xdf, 0x31, 0xf6, 0x48, 0x89, 0xe2, 0x45, 0x31, 0xd2, 0x0f, 0x05, 0xb8, 0x23, 0x01,
        0x00, 0x00, 0x31, 0xff, 0x0f, 0x05, 0x89, 0xc5, 0xc7, 0x04, 0x24, 0x01, 0x00, 0x00, 0x00,
        0x48, 0xc7, 0x44, 0x24, 0x04, 0x28, 0x00, 0x00, 0x00, 0xb8, 0xe9, 0x00, 0x00, 0x00, 0x89,
        0xef, 0xbe, 0x01, 0x00, 0x00, 0x00, 0x89, 0xda, 0x49, 0x89, 0xe2, 0x0f, 0x05, 0xb8, 0xe8,
        0x00, 0x00, 0x00, 0x89, 0xef, 0x48, 0x8d, 0x74, 0x24, 0x10, 0xba, 0x01, 0x00, 0x00, 0x00,
        0x49, 0xc7, 0xc2, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x05, 0x41, 0x89, 0xc4, 0x44, 0x03, 0x64,
        0x24, 0x14, 0x31, 0xc0, 0x89, 0xdf, 0x48, 0x8d, 0x74, 0x24, 0x20, 0xba, 0x08, 0x00, 0x00,
        0x00, 0x0f, 0x05, 0x44, 0x03, 0x64, 0x24, 0x20, 0x44, 0x89, 0xe7, 0xb8, 0xe7, 0x00, 0x00,
        0x00, 0x0f, 0x05,
    ];
    let (exit, _) = run_code(&code, &[], |_| {});
    assert_eq!(exit, UserExit::Exited(1 + 40 + 1));
}

fn terminal() -> (Terminals, PtyMaster, PtySlave) {
    let mut terminals = Terminals::default();
    let master = terminals.open_master(0);
    assert_eq!(master.0.open_slave().err(), Some(Errno::EIO));
    master.0.set_locked(false);
    let slave = master.0.open_slave().unwrap();
    (terminals, master, slave)
}

fn typed(master: &PtyMaster, text: &[u8]) -> String {
    master.write(text).unwrap();
    String::from_utf8(read(master).unwrap_or_default()).unwrap()
}

#[test]
fn a_line_is_edited_echoed_and_read_whole() {
    let (_terminals, master, slave) = terminal();
    assert_eq!(typed(&master, b"abcd\x7f\x7fX"), "abcd\x08 \x08\x08 \x08X");
    assert_eq!(read(&slave), Err(Errno::EAGAIN));
    assert_eq!(typed(&master, b"\r"), "\r\n");
    assert_eq!(read(&slave).unwrap(), b"abX\n");
    assert_eq!(typed(&master, b"one two\x17Y\n").matches('\x08').count(), 6);
    assert_eq!(read(&slave).unwrap(), b"one Y\n");
    assert_eq!(
        typed(&master, b"a\tb\x7f\x7f\x7fz\n"),
        "a\tb\x08 \x08\x08\x08\x08\x08\x08\x08\x08\x08 \x08z\r\n"
    );
    assert_eq!(read(&slave).unwrap(), b"z\n");
}

#[test]
fn end_of_file_ends_a_line_without_a_trace() {
    let (_terminals, master, slave) = terminal();
    typed(&master, b"part\x04");
    assert_eq!(read(&slave).unwrap(), b"part");
    assert_eq!(read(&slave), Err(Errno::EAGAIN));
    typed(&master, b"\x04l1\nl2\n");
    assert_eq!(read(&slave).unwrap(), b"");
    assert_eq!(slave.read(&mut [0]), Ok(1));
    assert_eq!(read(&slave).unwrap(), b"1\n");
    assert_eq!(read(&slave).unwrap(), b"l2\n");
}

#[test]
fn control_characters_signal_the_foreground_group() {
    const SIGINT: u8 = 2;
    const SIGWINCH: u8 = 28;
    let (terminals, master, slave) = terminal();
    master.0.set_control(TerminalControl {
        session: Some(5),
        foreground: 9,
    });
    assert_eq!(typed(&master, b"typed\x03"), "^C");
    assert_eq!(read(&slave), Err(Errno::EAGAIN));
    let size = WindowSize {
        rows: 30,
        columns: 100,
        ..Default::default()
    };
    master.0.set_window_size(size).unwrap();
    master.0.set_window_size(size).unwrap();
    let signals = core::mem::take(&mut *terminals.signals.lock().unwrap());
    assert_eq!(signals, [(9, SIGINT), (9, SIGWINCH)]);
}

#[test]
fn raw_mode_passes_everything_and_waits_for_vmin() {
    let (_terminals, master, slave) = terminal();
    typed(&master, b"pending");
    let mut raw = Termios {
        input: 0,
        output: 0,
        local: 0,
        ..Default::default()
    };
    raw.characters[VMIN] = 3;
    slave.0.set_attributes(&raw, TerminalChange::Now).unwrap();
    assert_eq!(read(&slave).unwrap(), b"pending");
    assert_eq!(typed(&master, b"\x03\r"), "");
    assert_eq!(read(&slave), Err(Errno::EAGAIN));
    assert_eq!(slave.poll(), PollEvents::OUT);
    typed(&master, b"\x7f");
    assert_eq!(read(&slave).unwrap(), b"\x03\r\x7f");
    slave.write(b"\n").unwrap();
    assert_eq!(read(&master).unwrap(), b"\n");
}

#[test]
fn a_pseudo_terminal_hangs_up_both_ways() {
    let (terminals, master, slave) = terminal();
    slave.write(b"last").unwrap();
    drop(slave);
    assert_eq!(read(&master).unwrap(), b"last");
    assert_eq!(read(&master), Err(Errno::EIO));
    let slave = master.0.open_slave().unwrap();
    assert_eq!(read(&master), Err(Errno::EAGAIN));
    drop(master);
    assert_eq!(read(&slave).unwrap(), b"");
    assert_eq!(slave.write(b"x"), Err(Errno::EIO));
    assert!(slave.poll().intersects(PollEvents::HUP));
    assert!(terminals.pty(0).is_none());
}

#[test]
fn stopped_output_waits_for_the_start_character() {
    let (_terminals, master, slave) = terminal();
    typed(&master, b"\x13");
    assert_eq!(slave.write(b"held"), Err(Errno::EAGAIN));
    assert_eq!(slave.poll(), PollEvents::default());
    typed(&master, b"\x11");
    assert_eq!(slave.write(b"held"), Ok(4));
}

#[test]
fn speeds_and_their_codes_agree() {
    for speed in [0, 9600, 38400, 57600, 4_000_000] {
        assert_eq!(coded_speed(speed_code(speed)), Some(speed));
    }
    assert_eq!(coded_speed(speed_code(12345)), None);
}

/// Even with SA_RESTART: what went cannot go again.
#[test]
fn a_handler_ends_a_write_that_has_moved_something() {
    // mov eax, 13; mov edi, 14; lea rsi, [rip + action]; xor edx, edx; mov r10d, 8; syscall;
    // mov eax, 22; lea rdi, [rip + pipe]; syscall; mov eax, 37; mov edi, 1; syscall; mov eax,
    // 1; mov edi, [rip + pipe + 4]; lea rsi, [rsp - 100000]; mov edx, 100000; syscall; shr
    // eax, 12; mov edi, eax; mov eax, 231; syscall; handler: ret; restorer: mov eax, 15;
    // syscall; pipe: .long 0, 0; action: .quad 0x400078 + handler; .quad 0x14000000; .quad
    // 0x400078 + restorer; .quad 0;
    let code = [
        0xb8, 0x0d, 0x00, 0x00, 0x00, 0xbf, 0x0e, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x35, 0x5a, 0x00,
        0x00, 0x00, 0x31, 0xd2, 0x41, 0xba, 0x08, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xb8, 0x16, 0x00,
        0x00, 0x00, 0x48, 0x8d, 0x3d, 0x3c, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xb8, 0x25, 0x00, 0x00,
        0x00, 0xbf, 0x01, 0x00, 0x00, 0x00, 0x0f, 0x05, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x8b, 0x3d,
        0x27, 0x00, 0x00, 0x00, 0x48, 0x8d, 0xb4, 0x24, 0x60, 0x79, 0xfe, 0xff, 0xba, 0xa0, 0x86,
        0x01, 0x00, 0x0f, 0x05, 0xc1, 0xe8, 0x0c, 0x89, 0xc7, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f,
        0x05, 0xc3, 0xb8, 0x0f, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0xd3, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14, 0x00,
        0x00, 0x00, 0x00, 0xd4, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
    ];
    let (exit, host) = run_code(&code, &[], |_| {});
    assert_eq!(exit, UserExit::Exited(16), "{:?}", host.log);
}

/// The first process gets the terminal it opens; its child leaves the foreground group.
#[test]
fn a_background_read_of_the_terminal_stops_the_process() {
    // mov eax, 257; mov edi, -100; lea rsi, [rip + master]; mov edx, 2; syscall; mov ebx, eax;
    // mov eax, 16; mov edi, ebx; mov esi, 0x40045431; lea rdx, [rip + zero]; syscall; mov eax,
    // 257; mov edi, -100; lea rsi, [rip + slave]; mov edx, 2; syscall; mov ebx, eax; mov eax,
    // 57; syscall; test eax, eax; jz child; mov eax, 61; mov edi, -1; lea rsi, [rip + zero];
    // mov edx, 2; xor r10d, r10d; syscall; movzx edi, byte ptr [rip + zero + 1]; mov eax, 231;
    // syscall; child: mov eax, 109; xor edi, edi; xor esi, esi; syscall; xor eax, eax; mov
    // edi, ebx; lea rsi, [rip + zero]; mov edx, 1; syscall; mov edi, 99; mov eax, 231;
    // syscall; zero: .long 0; master: .asciz "/dev/ptmx"; slave: .asciz "/dev/pts/0";
    let code = [
        0xb8, 0x01, 0x01, 0x00, 0x00, 0xbf, 0x9c, 0xff, 0xff, 0xff, 0x48, 0x8d, 0x35, 0x99, 0x00,
        0x00, 0x00, 0xba, 0x02, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x89, 0xc3, 0xb8, 0x10, 0x00, 0x00,
        0x00, 0x89, 0xdf, 0xbe, 0x31, 0x54, 0x04, 0x40, 0x48, 0x8d, 0x15, 0x79, 0x00, 0x00, 0x00,
        0x0f, 0x05, 0xb8, 0x01, 0x01, 0x00, 0x00, 0xbf, 0x9c, 0xff, 0xff, 0xff, 0x48, 0x8d, 0x35,
        0x74, 0x00, 0x00, 0x00, 0xba, 0x02, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x89, 0xc3, 0xb8, 0x39,
        0x00, 0x00, 0x00, 0x0f, 0x05, 0x85, 0xc0, 0x74, 0x29, 0xb8, 0x3d, 0x00, 0x00, 0x00, 0xbf,
        0xff, 0xff, 0xff, 0xff, 0x48, 0x8d, 0x35, 0x41, 0x00, 0x00, 0x00, 0xba, 0x02, 0x00, 0x00,
        0x00, 0x45, 0x31, 0xd2, 0x0f, 0x05, 0x0f, 0xb6, 0x3d, 0x31, 0x00, 0x00, 0x00, 0xb8, 0xe7,
        0x00, 0x00, 0x00, 0x0f, 0x05, 0xb8, 0x6d, 0x00, 0x00, 0x00, 0x31, 0xff, 0x31, 0xf6, 0x0f,
        0x05, 0x31, 0xc0, 0x89, 0xdf, 0x48, 0x8d, 0x35, 0x13, 0x00, 0x00, 0x00, 0xba, 0x01, 0x00,
        0x00, 0x00, 0x0f, 0x05, 0xbf, 0x63, 0x00, 0x00, 0x00, 0xb8, 0xe7, 0x00, 0x00, 0x00, 0x0f,
        0x05, 0x00, 0x00, 0x00, 0x00, 0x2f, 0x64, 0x65, 0x76, 0x2f, 0x70, 0x74, 0x6d, 0x78, 0x00,
        0x2f, 0x64, 0x65, 0x76, 0x2f, 0x70, 0x74, 0x73, 0x2f, 0x30, 0x00,
    ];
    const SIGTTIN: u8 = 21;
    let (exit, host) = run_code(&code, &[], |_| {});
    assert_eq!(exit, UserExit::Exited(SIGTTIN), "{:?}", host.log);
}
