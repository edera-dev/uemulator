use super::*;
use crate::JitMode;
use crate::user::UserConfig;
use crate::user::address_space::{Backing, MapRequest, Protection};
use crate::user::file::{O_APPEND, O_RDWR};
use crate::user::process::FIRST_PROCESS;
use crate::user::syscall::number::*;
use crate::user::syscall::{SyscallEnd, dispatch};
use crate::user::testkit::{MemoryHost, elf_program};

const SCRATCH: u64 = 0x10_0000;
const SCRATCH_BYTES: u64 = 0x1_0000;
/// Where results go, behind the strings.
const RESULT: u64 = SCRATCH + 0x8000;
const AT_FDCWD: u64 = -100i64 as u64;
const RDWR: u64 = O_RDWR as u64;
const CREATE: u64 = O_CREAT as u64;

/// A kernel with one process that never runs: the test makes its system calls.
struct Fixture {
    kernel: Kernel,
    task: Task,
    host: MemoryHost,
    strings: u64,
}

impl Fixture {
    fn new(prepare: impl Fn(&MemoryHost)) -> Self {
        let host = MemoryHost::default();
        host.add_file("/program", &elf_program(&[0xf4], 0));
        prepare(&host);
        let arguments = vec![b"program".to_vec(), b"two words".to_vec()];
        let config = UserConfig::new(Box::new(host.clone()), b"/program", arguments)
            .environment(vec![b"A=1".to_vec()])
            .memory_mib(32)
            .jit(JitMode::Off);
        let mut kernel = Kernel::new(config).expect("the program loads");
        let task = *kernel.tasks.remove(&FIRST_PROCESS).expect("the first task");
        let request = MapRequest {
            address: SCRATCH,
            fixed: true,
            length: SCRATCH_BYTES,
            protection: Protection::READ_WRITE,
            shared: false,
            backing: Backing::Anonymous,
        };
        let mut space = task.address_space.lock().unwrap();
        space.map(&mut kernel.memory, request).expect("free");
        drop(space);
        kernel.caller.update(&task);
        Fixture {
            kernel,
            task,
            host,
            strings: SCRATCH,
        }
    }

    fn text(&mut self, text: &str) -> u64 {
        let at = self.strings;
        let bytes = [text.as_bytes(), b"\0"].concat();
        self.kernel.write(&self.task, at, &bytes).expect("mapped");
        self.strings += bytes.len() as u64;
        at
    }

    fn call(&mut self, number: u64, arguments: &[u64]) -> Result<u64, Errno> {
        let mut all = [0; 6];
        all[..arguments.len()].copy_from_slice(arguments);
        match dispatch(&mut self.kernel, &mut self.task, number, all) {
            Ok(value) => Ok(value),
            Err(SyscallEnd::Error(errno)) => Err(errno),
            Err(_) => panic!("system call {number} did not return"),
        }
    }

    fn with_path(&mut self, number: u64, path: &str, rest: &[u64]) -> Result<u64, Errno> {
        let path = self.text(path);
        self.call(number, &[&[path], rest].concat())
    }

    fn open(&mut self, path: &str, flags: u64) -> Result<u64, Errno> {
        self.with_path(OPEN, path, &[flags, 0o666])
    }

    fn two_paths(&mut self, number: u64, from: &str, to: &str) -> Result<u64, Errno> {
        let from = self.text(from);
        let to = self.text(to);
        self.call(number, &[from, to])
    }

    fn result(&mut self, size: u64) -> Vec<u8> {
        let mut bytes = vec![0; size as usize];
        self.kernel
            .read(&self.task, RESULT, &mut bytes)
            .expect("mapped");
        bytes
    }

    fn write_text(&mut self, fd: u64, text: &str) {
        let at = self.text(text);
        assert_eq!(
            self.call(WRITE, &[fd, at, text.len() as u64]),
            Ok(text.len() as u64)
        );
    }

    fn read_all(&mut self, fd: u64) -> String {
        let count = self.call(READ, &[fd, RESULT, 0x4000]).expect("readable");
        String::from_utf8(self.result(count)).expect("text")
    }

    fn contents(&mut self, path: &str) -> String {
        let fd = self.open(path, 0).expect(path);
        let text = self.read_all(fd);
        self.call(CLOSE, &[fd]).expect("open");
        text
    }

    fn link(&mut self, path: &str) -> Result<String, Errno> {
        let count = self.with_path(READLINK, path, &[RESULT, 0x1000])?;
        Ok(String::from_utf8(self.result(count)).expect("text"))
    }

    fn directory(&mut self) -> String {
        let count = self.call(GETCWD, &[RESULT, 0x1000]).expect("a directory");
        let mut text = self.result(count);
        text.pop();
        String::from_utf8(text).expect("text")
    }

    /// The names that `getdents64` gives with a buffer of `size` bytes, until it gives none.
    fn list(&mut self, fd: u64, size: u64) -> Vec<String> {
        let mut names = Vec::new();
        loop {
            let count = self.call(GETDENTS64, &[fd, RESULT, size]).expect("listed");
            if count == 0 {
                return names;
            }
            let bytes = self.result(count);
            let mut rest = &bytes[..];
            while !rest.is_empty() {
                let length = u16::from_le_bytes([rest[16], rest[17]]) as usize;
                let name = rest[19..length].split(|&byte| byte == 0).next().unwrap();
                names.push(String::from_utf8(name.to_vec()).expect("text"));
                rest = &rest[length..];
            }
        }
    }
}

#[test]
fn links_and_dots_stay_inside_the_root() {
    let mut fixture = Fixture::new(|host| {
        host.add_file("/etc/name", b"inside");
        host.add_link("/a/up", "../../../../etc");
        host.add_link("/a/absolute", "/etc/name");
        host.add_link("/a/loop", "loop");
        host.add_link("/a/file-as-directory", "/etc/name/");
        host.add_link("/a/directory", "../etc/");
    });
    fixture
        .with_path(CHDIR, "/a/directory", &[])
        .expect("there");
    assert_eq!(fixture.directory(), "/etc");
    for path in [
        "/../../etc/name",
        "/a/up/name",
        "/a/absolute",
        "/a/.././a//up/./name",
    ] {
        assert_eq!(fixture.contents(path), "inside", "{path}");
    }
    for (path, errno) in [
        ("/a/loop", Errno::ELOOP),
        ("/a/loop/x", Errno::ELOOP),
        ("/etc/name/", Errno::ENOTDIR),
        ("/etc/name/.", Errno::ENOTDIR),
        ("/etc/name/..", Errno::ENOTDIR),
        ("/a/file-as-directory", Errno::ENOTDIR),
        ("/a/missing/..", Errno::ENOENT),
        ("", Errno::ENOENT),
    ] {
        assert_eq!(fixture.open(path, 0), Err(errno), "{path}");
    }
    assert_eq!(
        fixture.open("/a/absolute", O_NOFOLLOW as u64),
        Err(Errno::ELOOP)
    );
    let long = "x".repeat(MAX_NAME + 1);
    assert_eq!(fixture.open(&long, 0), Err(Errno::ENAMETOOLONG));
}

#[test]
fn creating_through_a_dangling_link_makes_its_target() {
    let mut fixture = Fixture::new(|host| {
        host.add_directory("/d");
        host.add_link("/d/link", "made");
    });
    let exclusive = CREATE | O_EXCL as u64 | RDWR;
    assert_eq!(fixture.open("/d/link", exclusive), Err(Errno::EEXIST));
    fixture.open("/d/link", CREATE | RDWR).expect("made");
    assert!(
        fixture
            .host
            .files
            .lock()
            .unwrap()
            .contains_key(&b"/d/made"[..])
    );
    assert_eq!(fixture.open("/d/new/", CREATE | RDWR), Err(Errno::EISDIR));
    assert_eq!(fixture.open("/d", RDWR), Err(Errno::EISDIR));
}

#[test]
fn the_working_directory_and_open_files_follow_a_rename() {
    let mut fixture = Fixture::new(|host| {
        host.add_directory("/old/sub");
        host.add_file("/old/sub/file", b"x");
    });
    fixture.with_path(CHDIR, "/old/sub", &[]).expect("there");
    let directory = fixture.open(".", O_DIRECTORY as u64).expect("there");
    fixture
        .two_paths(RENAME, "/old", "/new")
        .expect("both are free");
    assert_eq!(fixture.directory(), "/new/sub");
    assert_eq!(fixture.contents("file"), "x");
    let name = fixture.text("file");
    fixture
        .call(OPENAT, &[directory, name, 0, 0])
        .expect("the directory's new name");
    assert_eq!(
        fixture.link(&format!("/proc/self/fd/{directory}")).unwrap(),
        "/new/sub"
    );
    fixture.with_path(UNLINK, "file", &[]).expect("there");
    fixture.with_path(RMDIR, "/new/sub", &[]).expect("empty");
    assert_eq!(fixture.call(GETCWD, &[RESULT, 0x1000]), Err(Errno::ENOENT));
}

#[test]
fn a_deleted_file_stays_open_and_a_new_one_with_its_name_is_another() {
    let mut fixture = Fixture::new(|_| {});
    let old = fixture.open("/file", CREATE | RDWR).expect("made");
    fixture.write_text(old, "old");
    fixture.with_path(UNLINK, "/file", &[]).expect("there");
    let new = fixture.open("/file", CREATE | RDWR).expect("made again");
    fixture.write_text(new, "new");
    fixture.call(LSEEK, &[old, 0, 0]).expect("a file");
    assert_eq!(fixture.read_all(old), "old");
    assert_eq!(
        fixture.link(&format!("/proc/self/fd/{old}")).unwrap(),
        "/file (deleted)"
    );
}

#[test]
fn renaming_one_name_of_a_file_over_the_other_changes_nothing() {
    let mut fixture = Fixture::new(|host| host.add_file("/one", b"x"));
    fixture.two_paths(LINK, "/one", "/two").expect("free");
    assert_eq!(fixture.two_paths(LINK, "/one", "/two"), Err(Errno::EEXIST));
    let fd = fixture.open("/one", 0).expect("there");
    let [one, two] = ["/one", "/one"].map(|path| fixture.text(path));
    fixture
        .call(RENAMEAT2, &[AT_FDCWD, one, AT_FDCWD, two, 0])
        .expect("nothing to do");
    assert_eq!(
        fixture.link(&format!("/proc/self/fd/{fd}")).unwrap(),
        "/one"
    );
}

#[test]
fn exchanging_names_exchanges_the_open_files_paths() {
    let mut fixture = Fixture::new(|host| {
        host.add_file("/one", b"1");
        host.add_file("/two", b"2");
    });
    let fds = ["/one", "/two"].map(|path| fixture.open(path, 0).expect(path));
    let [one, two] = ["/one", "/two"].map(|path| fixture.text(path));
    const RENAME_NOREPLACE: u64 = 1;
    const RENAME_EXCHANGE: u64 = 2;
    let arguments = |flags| [AT_FDCWD, one, AT_FDCWD, two, flags];
    assert_eq!(
        fixture.call(RENAMEAT2, &arguments(RENAME_NOREPLACE)),
        Err(Errno::EEXIST)
    );
    fixture
        .call(RENAMEAT2, &arguments(RENAME_EXCHANGE))
        .expect("both exist");
    let paths = fds.map(|fd| fixture.link(&format!("/proc/self/fd/{fd}")).unwrap());
    assert_eq!(paths, ["/two", "/one"]);
    assert_eq!(fixture.contents("/one"), "2");
}

#[test]
fn a_directory_lists_every_name_once_whatever_the_buffer() {
    let mut fixture = Fixture::new(|host| {
        for number in 0..20 {
            host.add_file(&format!("/many/file-{number:02}"), b"");
        }
    });
    let fd = fixture.open("/many", O_DIRECTORY as u64).expect("there");
    let small = fixture.list(fd, 100);
    assert_eq!(small.len(), 22);
    assert_eq!(&small[..3], [".", "..", "file-00"]);
    assert_eq!(fixture.call(GETDENTS64, &[fd, RESULT, 8]), Ok(0));
    fixture
        .with_path(UNLINK, "/many/file-00", &[])
        .expect("there");
    fixture.call(LSEEK, &[fd, 0, 0]).expect("rewound");
    assert_eq!(
        fixture.call(GETDENTS64, &[fd, RESULT, 8]),
        Err(Errno::EINVAL)
    );
    assert_eq!(fixture.list(fd, 0x4000).len(), 21);
}

#[test]
fn removing_the_wrong_kind_of_file_says_which() {
    let mut fixture = Fixture::new(|host| {
        host.add_file("/d/file", b"");
        host.add_link("/link", "d");
    });
    for (number, path, errno) in [
        (UNLINK, "/d", Errno::EISDIR),
        (RMDIR, "/d", Errno::ENOTEMPTY),
        (RMDIR, "/d/file", Errno::ENOTDIR),
        (RMDIR, "/d/.", Errno::EINVAL),
        (RMDIR, "/d/..", Errno::ENOTEMPTY),
        (RMDIR, "/proc", Errno::EBUSY),
        (UNLINK, "/dev/null", Errno::EPERM),
        (UNLINK, "/proc/self/maps", Errno::EPERM),
        (UNLINK, "/link/", Errno::ENOTDIR),
        (RMDIR, "/link/", Errno::ENOTDIR),
        (RMDIR, "/link", Errno::ENOTDIR),
        (MKDIR, "/link/", Errno::EEXIST),
        (MKDIR, "/d/file", Errno::EEXIST),
        (MKDIR, "/proc/made", Errno::ENOENT),
    ] {
        assert_eq!(fixture.with_path(number, path, &[]), Err(errno), "{path}");
    }
}

#[test]
fn devices_exist_without_the_hosts_help() {
    let mut fixture = Fixture::new(|_| {});
    let null = fixture.open("/dev/null", RDWR).expect("null");
    assert_eq!(fixture.call(WRITE, &[null, SCRATCH, 5]), Ok(5));
    assert_eq!(fixture.call(READ, &[null, RESULT, 5]), Ok(0));
    let zero = fixture.open("/dev/zero", 0).expect("zero");
    fixture.kernel.write(&fixture.task, RESULT, b"abc").unwrap();
    assert_eq!(fixture.call(READ, &[zero, RESULT, 3]), Ok(3));
    assert_eq!(fixture.result(3), [0; 3]);
    let full = fixture.open("/dev/full", RDWR).expect("full");
    assert_eq!(fixture.call(WRITE, &[full, SCRATCH, 5]), Err(Errno::ENOSPC));
    let random = fixture.open("/dev/urandom", 0).expect("urandom");
    let first = fixture
        .call(READ, &[random, RESULT, 64])
        .map(|_| fixture.result(64));
    let second = fixture
        .call(READ, &[random, RESULT, 64])
        .map(|_| fixture.result(64));
    assert_ne!(first, second);
    let root = fixture.open("/", O_DIRECTORY as u64).expect("the root");
    let names = fixture.list(root, 0x4000);
    assert!(names.contains(&"dev".into()) && names.contains(&"proc".into()));
}

#[test]
fn proc_describes_the_process_itself() {
    let mut fixture = Fixture::new(|_| {});
    assert_eq!(fixture.link("/proc/self").unwrap(), "2");
    assert_eq!(fixture.link("/proc/self/exe").unwrap(), "/program");
    assert_eq!(
        fixture.contents("/proc/self/cmdline"),
        "program\0two words\0"
    );
    assert_eq!(fixture.contents("/proc/2/environ"), "A=1\0");
    assert_eq!(fixture.contents("/proc/thread-self/comm"), "program\n");
    let maps = fixture.contents("/proc/self/maps");
    assert!(
        maps.contains("[stack]") && maps.contains("/program"),
        "{maps}"
    );
    let stat = fixture.contents("/proc/self/stat");
    assert_eq!(stat.split_whitespace().count(), 52, "{stat}");
    assert!(fixture.contents("/proc/cpuinfo").contains(" sse2 "));
    assert_eq!(fixture.open("/proc/3", 0), Err(Errno::ENOENT));
    assert_eq!(fixture.open("/proc/self/fd/99", 0), Err(Errno::ENOENT));
    let tasks = fixture.open("/proc/self/task", 0).expect("a directory");
    assert_eq!(fixture.list(tasks, 0x1000), [".", "..", "2"]);
}

#[test]
fn a_proc_file_is_new_when_read_from_the_start() {
    let mut fixture = Fixture::new(|_| {});
    let fd = fixture.open("/proc/self/status", 0).expect("there");
    assert!(fixture.read_all(fd).contains("Umask:\t0022\n"));
    assert_eq!(fixture.read_all(fd), "");
    fixture.call(UMASK, &[0o077]).expect("always");
    fixture.call(LSEEK, &[fd, 0, 0]).expect("a file");
    assert!(fixture.read_all(fd).contains("Umask:\t0077\n"));
}

#[test]
fn a_descriptor_opened_with_o_path_only_names_its_file() {
    let mut fixture = Fixture::new(|host| host.add_file("/d/file", b"text"));
    let place = fixture.open("/d/file", O_PATH as u64).expect("there");
    for (number, arguments) in [
        (READ, [place, RESULT, 1]),
        (WRITE, [place, RESULT, 1]),
        (LSEEK, [place, 0, 0]),
        (FSYNC, [place, 0, 0]),
        (FTRUNCATE, [place, 0, 0]),
        (FCHMOD, [place, 0, 0]),
    ] {
        assert_eq!(
            fixture.call(number, &arguments),
            Err(Errno::EBADF),
            "{number}"
        );
    }
    fixture.call(FSTAT, &[place, RESULT]).expect("allowed");
    assert_eq!(fixture.result(56)[48], 4);
    assert_eq!(fixture.contents(&format!("/proc/self/fd/{place}")), "text");
}

#[test]
fn openat2_keeps_a_path_in_its_directory() {
    let mut fixture = Fixture::new(|host| {
        host.add_file("/box/in", b"in");
        host.add_file("/in", b"out");
        host.add_link("/box/away", "/in");
        host.add_link("/box/back", "../in");
    });
    const BENEATH: u64 = 0x08;
    const IN_ROOT: u64 = 0x10;
    const NO_SYMLINKS: u64 = 0x04;
    const HOW_BYTES: u64 = 24;
    let directory = fixture.open("/box", O_DIRECTORY as u64).expect("there");
    let mut open = |path: &str, resolve: u64| {
        let path = fixture.text(path);
        let how: Vec<u8> = [0, 0, resolve]
            .iter()
            .flat_map(|word: &u64| word.to_le_bytes())
            .collect();
        fixture.kernel.write(&fixture.task, RESULT, &how).unwrap();
        let fd = fixture.call(OPENAT2, &[directory, path, RESULT, HOW_BYTES])?;
        Ok(fixture.read_all(fd))
    };
    for path in ["away", "back", "/in", "../in"] {
        assert_eq!(open(path, BENEATH), Err(Errno::EXDEV), "{path}");
        assert_eq!(open(path, IN_ROOT), Ok("in".into()), "{path}");
    }
    assert_eq!(open("in", BENEATH | NO_SYMLINKS), Ok("in".into()));
    assert_eq!(open("back", NO_SYMLINKS), Err(Errno::ELOOP));
}

#[test]
fn append_goes_to_the_end_and_copies_move_their_own_offsets() {
    let mut fixture = Fixture::new(|host| {
        host.add_file("/log", b"one ");
        host.add_file("/more", b"xxtwo");
    });
    let log = fixture.open("/log", O_APPEND as u64 | RDWR).expect("there");
    let more = fixture.open("/more", 0).expect("there");
    fixture
        .kernel
        .write(&fixture.task, RESULT, &2u64.to_le_bytes())
        .unwrap();
    assert_eq!(fixture.call(SENDFILE, &[log, more, RESULT, 100]), Ok(3));
    assert_eq!(fixture.result(8), 5u64.to_le_bytes());
    assert_eq!(fixture.call(LSEEK, &[more, 0, 1]), Ok(0));
    assert_eq!(fixture.contents("/log"), "one two");
    let copy = fixture.open("/copy", CREATE | RDWR).expect("made");
    assert_eq!(
        fixture.call(COPY_FILE_RANGE, &[more, 0, copy, 0, 100, 0]),
        Ok(5)
    );
    assert_eq!(fixture.call(LSEEK, &[copy, 0, 1]), Ok(5));
    assert_eq!(fixture.contents("/copy"), "xxtwo");
}

#[test]
fn descriptors_are_copied_and_closed_in_ranges() {
    const CLOEXEC: u64 = 1 << 2;
    const F_GETFD: u64 = 1;
    let mut fixture = Fixture::new(|_| {});
    assert_eq!(fixture.call(DUP2, &[1, 1]), Ok(1));
    assert_eq!(fixture.call(DUP3, &[1, 1, 0]), Err(Errno::EINVAL));
    assert_eq!(fixture.call(DUP2, &[1, 5000]), Err(Errno::EBADF));
    assert_eq!(fixture.call(DUP2, &[1, 9]), Ok(9));
    assert_eq!(fixture.call(CLOSE_RANGE, &[9, 9, CLOEXEC]), Ok(0));
    assert_eq!(fixture.call(FCNTL, &[9, F_GETFD]), Ok(1));
    assert_eq!(fixture.call(CLOSE_RANGE, &[1, u32::MAX as u64, 0]), Ok(0));
    assert_eq!(fixture.call(DUP, &[0]), Ok(1));
    assert_eq!(fixture.call(FCNTL, &[9, F_GETFD]), Err(Errno::EBADF));
}

#[test]
fn closing_any_descriptor_of_a_file_ends_the_process_locks_on_it() {
    const F_SETLK: u64 = 6;
    const F_OFD_SETLK: u64 = 37;
    const WRITE_LOCK: u16 = 1;
    let mut fixture = Fixture::new(|host| host.add_file("/file", b""));
    let [one, two] = [(); 2].map(|()| fixture.open("/file", RDWR).expect("there"));
    let mut request = [0; 32];
    request[..2].copy_from_slice(&WRITE_LOCK.to_le_bytes());
    fixture
        .kernel
        .write(&fixture.task, RESULT, &request)
        .unwrap();
    assert_eq!(fixture.call(FCNTL, &[one, F_SETLK, RESULT]), Ok(0));
    let by_description = [one, F_OFD_SETLK, RESULT];
    assert_eq!(fixture.call(FCNTL, &by_description), Err(Errno::EAGAIN));
    fixture.call(CLOSE, &[two]).expect("open");
    assert_eq!(fixture.call(FCNTL, &by_description), Ok(0));
}

#[test]
fn a_process_that_waits_for_a_lock_wakes_when_the_other_ends() {
    use crate::user::task::{Resumed, shared};
    const LOCK_EX: u64 = 2;
    const OTHER: TaskId = FIRST_PROCESS + 1;
    let mut fixture = Fixture::new(|host| host.add_file("/file", b""));
    let fd = fixture.open("/file", RDWR).expect("there");
    fixture.call(FLOCK, &[fd, LOCK_EX]).expect("free");
    // As after `fork` and opening the file again.
    let file = fixture
        .kernel
        .open_path(b"/", b"file", O_RDWR, 0, Lookup::FOLLOW)
        .expect("there");
    let mut files = FileTable::new(fd as u32 + 1);
    files.replace(fd as u32, file, false);
    let mut other = Box::new(fixture.task.clone());
    other.id = OTHER;
    other.process = OTHER;
    other.files = shared(files);
    let kernel = &mut fixture.kernel;
    let arguments = [fd, LOCK_EX, 0, 0, 0, 0];
    let Err(SyscallEnd::Sleep(wait)) = dispatch(kernel, &mut other, FLOCK, arguments) else {
        panic!("the lock is taken");
    };
    other.wait = Some(wait);
    kernel.tasks.insert(OTHER, other);
    kernel.wake_lock_waiters();
    assert!(kernel.tasks[&OTHER].wait.is_some());
    // The holder exits without a word.
    drop(core::mem::take(&mut *fixture.task.files.lock().unwrap()));
    kernel.wake_lock_waiters();
    let mut other = kernel.tasks.remove(&OTHER).expect("inserted");
    assert_eq!(other.resumed, Some(Resumed::Woken));
    assert!(matches!(
        dispatch(kernel, &mut other, FLOCK, arguments),
        Ok(0)
    ));
}

#[test]
fn a_process_file_has_no_end_to_seek_to() {
    const SEEK_END: u64 = 2;
    let mut fixture = Fixture::new(|_| {});
    let maps = fixture.open("/proc/self/maps", 0).expect("ours");
    assert_eq!(
        fixture.call(LSEEK, &[maps, 0, SEEK_END]),
        Err(Errno::EINVAL)
    );
}

#[test]
fn a_pseudo_terminal_has_a_path_without_the_hosts_help() {
    // The host has no /dev/pts.
    let mut fixture = Fixture::new(|_| ());
    let master = fixture.open("/dev/ptmx", RDWR).expect("a new one");
    // It starts locked: TIOCSPTLCK.
    const TIOCSPTLCK: u64 = 0x4004_5431;
    let unlocked = fixture.strings;
    fixture
        .kernel
        .write(&fixture.task, unlocked, &[0; 4])
        .expect("mapped");
    assert_eq!(fixture.call(IOCTL, &[master, TIOCSPTLCK, unlocked]), Ok(0));
    let slave = fixture.open("/dev/pts/0", RDWR).expect("the other side");
    fixture.write_text(slave, "hello");
    assert_eq!(fixture.read_all(master), "hello");
    assert_eq!(fixture.open("/dev/pts/7", RDWR), Err(Errno::ENOENT));
    assert!(fixture.with_path(ACCESS, "/dev/pts", &[0]).is_ok());
    let entries = fixture.kernel.list(b"/dev/pts").expect("a directory");
    assert!(entries.iter().any(|entry| entry.name == b"0"));
}

#[test]
fn the_soft_limit_bounds_descriptor_numbers_and_can_be_raised() {
    const RLIMIT_NOFILE: u64 = 7;
    const MANY: u64 = 3000;
    let mut fixture = Fixture::new(|host| host.add_file("/file", b""));
    let set_limit = |fixture: &mut Fixture, soft: u64| {
        let limits = [soft.to_le_bytes(), 4096u64.to_le_bytes()].concat();
        fixture
            .kernel
            .write(&fixture.task, RESULT, &limits)
            .expect("mapped");
        fixture.call(SETRLIMIT, &[RLIMIT_NOFILE, RESULT])
    };
    let first = fixture.open("/file", RDWR).expect("below 1024");
    assert_eq!(fixture.call(DUP2, &[first, 1024]), Err(Errno::EBADF));
    set_limit(&mut fixture, first + 2).expect("lower");
    assert_eq!(fixture.call(DUP, &[first]), Ok(first + 1));
    assert_eq!(fixture.call(DUP, &[first]), Err(Errno::EMFILE));
    set_limit(&mut fixture, MANY).expect("up to the hard limit");
    assert_eq!(fixture.call(DUP2, &[first, MANY - 1]), Ok(MANY - 1));
    assert_eq!(fixture.call(DUP, &[first]), Ok(first + 2));
    fixture.call(CLOSE, &[first + 1]).expect("open");
    assert_eq!(fixture.call(DUP, &[first]), Ok(first + 1));
}
