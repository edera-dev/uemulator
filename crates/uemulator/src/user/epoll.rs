//! epoll instances. Like Linux's, an instance does not keep the files in it open.
//!
//! Readiness is asked for, not pushed: an instance looks at every file in it. What is pushed is
//! only that a sleeping task should look again (`WaitQueue`).

use alloc::collections::BTreeMap;
use core::any::Any;

use super::errno::Errno;
use super::event_files::anonymous_metadata;
use super::file::{FileObject, OpenFile};
use super::host::{FileKind, Metadata, PollEvents, PollRequest};
use super::wait_queue::{Changes, WaitQueue, Watcher};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, Weak};

pub(crate) const EPOLLEXCLUSIVE: u32 = 1 << 28;
const EPOLLWAKEUP: u32 = 1 << 29;
const EPOLLONESHOT: u32 = 1 << 30;
const EPOLLET: u32 = 1 << 31;
/// What EPOLLEXCLUSIVE may be combined with.
const EXCLUSIVE_FLAGS: u32 = EPOLLEXCLUSIVE
    | EPOLLWAKEUP
    | EPOLLET
    | (PollEvents::IN.0 | PollEvents::OUT.0 | PollEvents::ERR.0 | PollEvents::HUP.0) as u32;
/// Linux's EP_MAX_NESTS: instances in instances in instances.
const MAX_NESTING: usize = 4;

/// Files are found by descriptor number and description, as in Linux: a closed and reused number
/// is a new entry, and the old one lives as long as a duplicate does.
type Key = (u32, usize);

struct Interest {
    file: Weak<OpenFile>,
    events: u32,
    data: u64,
    /// EPOLLONESHOT has fired.
    is_spent: bool,
    /// The file's counts when EPOLLET last fired.
    reported: Option<Changes>,
}

fn changes_of(file: &OpenFile) -> Changes {
    file.object
        .changes()
        .unwrap_or_else(|| file.transfers.changes())
}

impl Interest {
    fn wanted(&self) -> PollEvents {
        PollEvents(self.events as u16) | PollEvents::ERR | PollEvents::HUP
    }

    /// Whether an edge has been reported and no new one has come since.
    fn is_awaiting_edge(&self, file: &OpenFile) -> bool {
        self.events & EPOLLET != 0
            && self.reported.is_some_and(|reported| {
                let now = changes_of(file);
                let wanted = self.wanted();
                let input = PollEvents::IN | PollEvents::RDHUP | PollEvents::PRI;
                !(wanted.intersects(input) && now.input != reported.input
                    || wanted.intersects(PollEvents::OUT) && now.output != reported.output)
            })
    }

    /// What `epoll_wait` would report now; empty if nothing.
    fn ready(&self, file: &OpenFile) -> PollEvents {
        if self.is_spent || self.is_awaiting_edge(file) {
            return PollEvents::default();
        }
        file.object.poll().with_aliases() & self.wanted()
    }
}

pub(crate) struct ReadyEvent {
    pub events: u32,
    pub data: u64,
}

#[derive(Default)]
struct State {
    interests: BTreeMap<Key, Interest>,
    /// The entry reported last. The next look starts behind it, so that busy files cannot keep
    /// others out of a small result array.
    last: Option<Key>,
}

impl State {
    fn remove_closed(&mut self) {
        self.interests
            .retain(|_, interest| interest.file.strong_count() > 0);
    }

    fn open(&self) -> impl Iterator<Item = (&Interest, Arc<OpenFile>)> {
        self.interests
            .values()
            .filter_map(|interest| Some((interest, interest.file.upgrade()?)))
    }
}

#[derive(Default)]
pub(crate) struct Epoll {
    state: Mutex<State>,
    /// Told when an entry is added or changed under a sleeping `epoll_wait`.
    queue: WaitQueue,
}

fn key(number: u32, file: &Arc<OpenFile>) -> Key {
    (number, Arc::as_ptr(file) as usize)
}

impl Epoll {
    pub fn add(
        &self,
        number: u32,
        file: &Arc<OpenFile>,
        events: u32,
        data: u64,
    ) -> Result<(), Errno> {
        if events & EPOLLEXCLUSIVE != 0
            && (events & !EXCLUSIVE_FLAGS != 0 || file.object_as::<Epoll>().is_some())
        {
            return Err(Errno::EINVAL);
        }
        if let Some(inner) = file.object_as::<Epoll>()
            && (inner.contains(self) || inner.depth() >= MAX_NESTING)
        {
            return Err(Errno::ELOOP);
        }
        let mut state = self.state.lock().unwrap();
        state.remove_closed();
        if state.interests.contains_key(&key(number, file)) {
            return Err(Errno::EEXIST);
        }
        state.interests.insert(
            key(number, file),
            Interest {
                file: Arc::downgrade(file),
                events,
                data,
                is_spent: false,
                reported: None,
            },
        );
        drop(state);
        self.queue.notify(PollEvents::IN);
        Ok(())
    }

    pub fn modify(
        &self,
        number: u32,
        file: &Arc<OpenFile>,
        events: u32,
        data: u64,
    ) -> Result<(), Errno> {
        let mut state = self.state.lock().unwrap();
        let interest = state
            .interests
            .get_mut(&key(number, file))
            .ok_or(Errno::ENOENT)?;
        if (events | interest.events) & EPOLLEXCLUSIVE != 0 {
            return Err(Errno::EINVAL);
        }
        interest.events = events;
        interest.data = data;
        interest.is_spent = false;
        interest.reported = None;
        drop(state);
        self.queue.notify(PollEvents::IN);
        Ok(())
    }

    pub fn remove(&self, number: u32, file: &Arc<OpenFile>) -> Result<(), Errno> {
        let mut state = self.state.lock().unwrap();
        state
            .interests
            .remove(&key(number, file))
            .map(drop)
            .ok_or(Errno::ENOENT)
    }

    fn inner_instances(&self) -> Vec<Arc<OpenFile>> {
        let state = self.state.lock().unwrap();
        let files = state.open().map(|(_, file)| file);
        files
            .filter(|file| file.object_as::<Epoll>().is_some())
            .collect()
    }

    /// Whether `other` is this instance or inside it. Terminates because `add` lets no cycle in.
    fn contains(&self, other: &Epoll) -> bool {
        core::ptr::eq(self, other)
            || self
                .inner_instances()
                .iter()
                .filter_map(|file| file.object_as::<Epoll>())
                .any(|inner| inner.contains(other))
    }

    fn depth(&self) -> usize {
        1 + self
            .inner_instances()
            .iter()
            .filter_map(|file| file.object_as::<Epoll>())
            .map(Epoll::depth)
            .max()
            .unwrap_or(0)
    }

    /// Up to `limit` events, which one-shot and edge-triggered entries then have reported.
    pub fn take_ready(&self, limit: usize) -> Vec<ReadyEvent> {
        let mut state = self.state.lock().unwrap();
        state.remove_closed();
        let mut keys: Vec<Key> = state.interests.keys().copied().collect();
        if let Some(last) = state.last {
            let next = keys.partition_point(|&key| key <= last);
            keys.rotate_left(next);
        }
        let mut found = Vec::new();
        for key in keys {
            if found.len() == limit {
                break;
            }
            let Some(interest) = state.interests.get_mut(&key) else {
                continue;
            };
            let Some(file) = interest.file.upgrade() else {
                continue;
            };
            let ready = interest.ready(&file);
            if ready == PollEvents::default() {
                continue;
            }
            interest.reported = Some(changes_of(&file));
            interest.is_spent = interest.events & EPOLLONESHOT != 0;
            found.push(ReadyEvent {
                events: ready.0 as u32,
                data: interest.data,
            });
            state.last = Some(key);
        }
        found
    }
}

/// /dev/null, /dev/zero and /dev/full, by Linux's numbers.
const DEVICES_WITHOUT_POLL: [u64; 3] = [0x103, 0x105, 0x107];

/// Whether epoll takes a file: not the ones that never have to wait.
pub(crate) fn can_be_polled(file: &OpenFile) -> bool {
    file.object
        .metadata()
        .is_ok_and(|metadata| match metadata.kind {
            FileKind::Regular | FileKind::Directory => false,
            FileKind::CharacterDevice => !DEVICES_WITHOUT_POLL.contains(&metadata.special_device),
            _ => true,
        })
}

impl FileObject for Epoll {
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(anonymous_metadata())
    }

    fn poll(&self) -> PollEvents {
        let state = self.state.lock().unwrap();
        let is_ready = state
            .open()
            .any(|(interest, file)| interest.ready(&file) != PollEvents::default());
        if is_ready {
            PollEvents::IN
        } else {
            PollEvents::default()
        }
    }

    fn host_requests(&self, _events: PollEvents, requests: &mut Vec<PollRequest>) {
        for (interest, file) in self.state.lock().unwrap().open() {
            // The host would find a reported edge still ready and never sleep.
            if !interest.is_spent && !interest.is_awaiting_edge(&file) {
                file.object
                    .host_requests(interest.wanted().without_aliases(), requests);
            }
        }
    }

    fn notifies(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.open().all(|(_, file)| file.object.notifies())
    }

    fn watch(&self, watcher: &Watcher) {
        self.queue.watch(watcher);
        for (_, file) in self.state.lock().unwrap().open() {
            file.object.watch(watcher);
        }
    }

    fn changes(&self) -> Option<Changes> {
        let mut sum = self.queue.changes();
        for (_, file) in self.state.lock().unwrap().open() {
            let changes = changes_of(&file);
            sum.input = sum.input.wrapping_add(changes.input);
            sum.input = sum.input.wrapping_add(changes.output);
        }
        Some(sum)
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}
