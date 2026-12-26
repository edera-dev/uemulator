//! How a change to an object inside the kernel (a pipe, an event counter, a terminal) reaches the
//! tasks that sleep on it, without asking every object after every turn.

use super::host::PollEvents;
use super::task::TaskId;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex};

/// Tasks whose waits something has changed for. `Kernel` drains it and looks at only those.
pub(crate) type Notified = Arc<Mutex<Vec<TaskId>>>;

/// A sleeping task, as an object remembers it.
#[derive(Clone)]
pub(crate) struct Watcher {
    pub task: TaskId,
    pub notified: Notified,
}

/// How often an object became readable or writable, or hung up. Edge-triggered epoll compares
/// them: a new edge is a count that moved, whether or not the program took what came before.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Changes {
    pub input: u64,
    pub output: u64,
}

#[derive(Default)]
struct State {
    changes: Changes,
    watchers: Vec<Watcher>,
}

#[derive(Default)]
pub(crate) struct WaitQueue {
    state: Mutex<State>,
}

impl WaitQueue {
    /// Has `watcher` told of the next change, once. A task that wakes for another reason leaves
    /// its entry, which costs one look at it later.
    pub fn watch(&self, watcher: &Watcher) {
        let mut state = self.state.lock().unwrap();
        if state.watchers.iter().all(|old| old.task != watcher.task) {
            state.watchers.push(watcher.clone());
        }
    }

    pub fn notify(&self, events: PollEvents) {
        let watchers = {
            let mut state = self.state.lock().unwrap();
            state.changes.input += events.intersects(PollEvents::IN) as u64;
            state.changes.output += events.intersects(PollEvents::OUT) as u64;
            core::mem::take(&mut state.watchers)
        };
        for watcher in watchers {
            watcher.notified.lock().unwrap().push(watcher.task);
        }
    }

    pub fn changes(&self) -> Changes {
        self.state.lock().unwrap().changes
    }
}
