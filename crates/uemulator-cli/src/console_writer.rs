//! Guest console output on its way to stdout, written by a thread of its own.
//!
//! The library's console callback runs on the vCPU that wrote, inside the device lock: a UART
//! hands over one byte at a time, so writing there cost a system call per character of a boot
//! log, and a terminal that is slow to draw stopped every vCPU that needed a device.

use std::io::Write;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

/// After a write the thread lets output gather for this long. The first byte after a pause goes
/// out at once, so typing does not feel it.
const GATHER: Duration = Duration::from_millis(1);
/// A guest that writes faster than stdout takes it waits once this much is queued.
const QUEUE_LIMIT: usize = 1 << 20;

#[derive(Default)]
struct State {
    queued: Vec<u8>,
    /// The thread is in `arrived.wait`. While it writes or gathers it looks at the queue by
    /// itself, and the vCPU is spared the wake-up.
    idle: bool,
    closed: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    /// Output to write, or the end of it.
    arrived: Condvar,
    /// The queue was taken.
    taken: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self, bytes: &[u8]) {
        let mut state = self.lock();
        while state.queued.len() >= QUEUE_LIMIT && !state.closed {
            state = self
                .taken
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if state.closed {
            return;
        }
        state.queued.extend_from_slice(bytes);
        if state.idle {
            state.idle = false;
            self.arrived.notify_one();
        }
    }

    fn run(&self, mut out: impl Write) {
        let mut chunk = Vec::new();
        loop {
            {
                let mut state = self.lock();
                while state.queued.is_empty() {
                    if state.closed {
                        return;
                    }
                    state.idle = true;
                    state = self
                        .arrived
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                state.idle = false;
                std::mem::swap(&mut chunk, &mut state.queued);
            }
            self.taken.notify_all();
            // Nobody to tell: a closed stdout loses the output and leaves the machine running.
            let _ = out.write_all(&chunk);
            let _ = out.flush();
            chunk.clear();
            std::thread::sleep(GATHER);
        }
    }
}

pub struct ConsoleWriter {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl ConsoleWriter {
    pub fn new(out: impl Write + Send + 'static) -> std::io::Result<ConsoleWriter> {
        let shared = Arc::new(Shared::default());
        let writer = shared.clone();
        let thread = std::thread::Builder::new()
            .name("console-output".into())
            .spawn(move || writer.run(out))?;
        Ok(ConsoleWriter {
            shared,
            thread: Some(thread),
        })
    }

    /// What the console calls with the guest's output.
    pub fn sink(&self) -> impl Fn(&[u8]) + Send + 'static {
        let shared = self.shared.clone();
        move |bytes| shared.write(bytes)
    }
}

/// Everything queued is out once it is dropped.
impl Drop for ConsoleWriter {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.arrived.notify_one();
        self.shared.taken.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each `write` call's bytes, after an optional delay.
    #[derive(Clone, Default)]
    struct Recorder(Arc<Mutex<Vec<Vec<u8>>>>, Duration);

    impl Write for Recorder {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            std::thread::sleep(self.1);
            self.0.lock().unwrap().push(bytes.to_vec());
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn single_bytes_come_out_in_order_in_far_fewer_writes_and_all_before_the_drop_returns() {
        let recorder = Recorder::default();
        let writer = ConsoleWriter::new(recorder.clone()).unwrap();
        let sink = writer.sink();
        let sent: Vec<u8> = (0..100_000u32).map(|index| (index % 251) as u8).collect();
        for byte in &sent {
            sink(&[*byte]);
        }
        drop(writer);
        let writes = recorder.0.lock().unwrap();
        assert_eq!(writes.concat(), sent);
        assert!(writes.len() < sent.len() / 10, "{} writes", writes.len());
    }

    #[test]
    fn a_byte_after_a_pause_comes_out_without_more_output_behind_it() {
        let recorder = Recorder::default();
        let writer = ConsoleWriter::new(recorder.clone()).unwrap();
        let sink = writer.sink();
        for expected in 1..=3 {
            sink(b"x");
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while recorder.0.lock().unwrap().concat().len() < expected {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    #[test]
    fn a_slow_stdout_holds_the_guest_back_instead_of_queueing_without_end() {
        let recorder = Recorder(Arc::default(), Duration::from_millis(20));
        let writer = ConsoleWriter::new(recorder.clone()).unwrap();
        let sink = writer.sink();
        let block = vec![7u8; QUEUE_LIMIT / 2];
        const BLOCKS: usize = 9;
        for _ in 0..BLOCKS {
            sink(&block);
            assert!(writer.shared.lock().queued.len() <= QUEUE_LIMIT + block.len());
        }
        drop(writer);
        let written: usize = recorder.0.lock().unwrap().iter().map(Vec::len).sum();
        assert_eq!(written, BLOCKS * block.len());
        sink(&block);
    }
}
