//! Queries. A virgl query object names a buffer resource and an offset where the host writes
//! `struct virgl_host_query_state` (virgl_hw.h) once the result is known; Mesa's
//! `virgl_get_query_result` sends `GET_QUERY_RESULT`, then reads the buffer back until the state
//! says done. Here the result is written into the buffer's CPU copy when GL has it, and reads
//! of a buffer with a result still pending wait for it (`Renderer::poll`), so the guest's first
//! readback already sees it done.
//!
//! GLES 3.0 has only boolean occlusion queries. Occlusion counters answer 0 or 1, as
//! virglrenderer does on GLES (and Mesa's virgl is told occlusion queries exist on that
//! understanding). Timer queries need `EXT_disjoint_timer_query_webgl2`; queries GLES cannot do
//! at all (primitives generated, pipeline statistics, stream output) answer zero.

use super::context::{StateObject, SubContext};
use super::{POLLS_BEFORE_GIVING_UP, Region, Renderer};
use crate::decode::Query;
use crate::gl::{Gl, constants as gl};
use alloc::collections::BTreeSet;

/// `PIPE_QUERY_*`.
const OCCLUSION_COUNTER: u16 = 0;
const OCCLUSION_PREDICATE: u16 = 1;
const TIMESTAMP: u16 = 2;
const TIME_ELAPSED: u16 = 4;
const GPU_FINISHED: u16 = 9;
const OCCLUSION_PREDICATE_CONSERVATIVE: u16 = 11;

/// `VIRGL_QUERY_STATE_DONE`.
const QUERY_STATE_DONE: u32 = 1;
/// `struct virgl_host_query_state`: state, result size, then the 64-bit result.
const HOST_QUERY_STATE_BYTES: u32 = 16;

pub(crate) struct QueryObject {
    pub query: Query,
    /// The GL query, made at the first begin; 0 for kinds GL cannot count.
    gl_query: u32,
    /// The target it was begun with, while active.
    active: Option<u32>,
    /// Ended at least once since the last begin, so GL has a result coming.
    ended: bool,
}

/// A `GET_QUERY_RESULT` whose GL result is not in yet.
pub(crate) struct PendingQuery {
    pub resource: u32,
    offset: u32,
    gl_query: u32,
    timer: bool,
    polls: u32,
}

impl QueryObject {
    pub fn new(query: Query) -> QueryObject {
        QueryObject {
            query,
            gl_query: 0,
            active: None,
            ended: false,
        }
    }

    pub fn forget_gl(&mut self) {
        self.gl_query = 0;
        self.active = None;
        self.ended = false;
    }

    /// The result if GL already has it; never waits.
    pub fn available_result(&self, gl: &mut impl Gl) -> Option<u64> {
        if self.gl_query == 0 || !self.ended || self.active.is_some() {
            return None;
        }
        gl.get_query_result_available(self.gl_query)
            .then(|| gl.get_query_result(self.gl_query))
    }

    fn is_timer(&self) -> bool {
        matches!(self.query.query_type, TIMESTAMP | TIME_ELAPSED)
    }
}

impl<G: Gl> Renderer<G> {
    /// The GL target for a query type, if this host can count it.
    fn query_target(&self, query_type: u16) -> Option<u32> {
        match query_type {
            OCCLUSION_COUNTER | OCCLUSION_PREDICATE => Some(gl::ANY_SAMPLES_PASSED),
            OCCLUSION_PREDICATE_CONSERVATIVE => Some(gl::ANY_SAMPLES_PASSED_CONSERVATIVE),
            TIME_ELAPSED if self.features.timer_query => Some(gl::TIME_ELAPSED),
            _ => None,
        }
    }

    fn query_object<'a>(
        &mut self,
        sub: &'a mut SubContext,
        handle: u32,
    ) -> Option<&'a mut QueryObject> {
        match sub.objects.get_mut(&handle) {
            Some(StateObject::Query(query)) => Some(query),
            _ => None,
        }
    }

    pub(crate) fn begin_query(&mut self, sub: &mut SubContext, handle: u32) {
        let Some(query) = self.query_object(sub, handle) else {
            return;
        };
        let query_type = query.query.query_type;
        let Some(target) = self.query_target(query_type) else {
            if query_type != GPU_FINISHED && query_type != TIMESTAMP {
                self.log_once(
                    "query-type",
                    format_args!("query type {query_type} is not supported; it answers 0"),
                );
            }
            return;
        };
        let Some(query) = self.query_object(sub, handle) else {
            return;
        };
        if query.active.is_some() {
            return;
        }
        if query.gl_query == 0 {
            query.gl_query = self.gl.create_query();
        }
        if query.gl_query != 0 {
            self.gl.begin_query(target, query.gl_query);
            query.active = Some(target);
            query.ended = false;
        }
    }

    pub(crate) fn end_query(&mut self, sub: &mut SubContext, handle: u32) {
        let timer = self.features.timer_query;
        let Some(query) = self.query_object(sub, handle) else {
            return;
        };
        if query.query.query_type == TIMESTAMP && timer {
            // A timestamp is "ended" only; GL records it with `queryCounter`.
            if query.gl_query == 0 {
                query.gl_query = self.gl.create_query();
            }
            if query.gl_query != 0 {
                self.gl.query_counter(query.gl_query);
                query.ended = true;
            }
            return;
        }
        if let Some(target) = query.active.take() {
            self.gl.end_query(target);
            query.ended = true;
        }
    }

    pub(crate) fn get_query_result(
        &mut self,
        sub: &mut SubContext,
        attached: &BTreeSet<u32>,
        handle: u32,
    ) {
        let Some(query) = self.query_object(sub, handle) else {
            return;
        };
        let (resource, offset) = (query.query.resource, query.query.offset);
        if !attached.contains(&resource) {
            return;
        }
        let constant = match query.query.query_type {
            GPU_FINISHED => Some(1),
            _ if query.gl_query == 0 || !query.ended => Some(0),
            _ => None,
        };
        let timer = query.is_timer();
        match constant {
            Some(value) => self.write_query_state(resource, offset, value, timer),
            None => {
                let gl_query = query.gl_query;
                // A newer request for the same place replaces an older one.
                self.pending_queries
                    .retain(|pending| !(pending.resource == resource && pending.offset == offset));
                self.pending_queries.push(PendingQuery {
                    resource,
                    offset,
                    gl_query,
                    timer,
                    polls: 0,
                });
                self.gl.flush();
            }
        }
    }

    /// The query is gone: results still pending for its GL query answer zero.
    pub(crate) fn destroy_query(&mut self, query: QueryObject) {
        if query.gl_query == 0 {
            return;
        }
        if let Some(target) = query.active {
            self.gl.end_query(target);
        }
        let orphans: alloc::vec::Vec<(u32, u32, bool)> = self
            .pending_queries
            .iter()
            .filter(|pending| pending.gl_query == query.gl_query)
            .map(|pending| (pending.resource, pending.offset, pending.timer))
            .collect();
        self.pending_queries
            .retain(|pending| pending.gl_query != query.gl_query);
        for (resource, offset, timer) in orphans {
            self.write_query_state(resource, offset, 0, timer);
        }
        self.gl.delete_query(query.gl_query);
    }

    pub(crate) fn poll_queries(&mut self) {
        let mut index = 0;
        while index < self.pending_queries.len() {
            let pending = &mut self.pending_queries[index];
            pending.polls += 1;
            let gl_query = pending.gl_query;
            let result = if self.gl.get_query_result_available(gl_query) {
                Some(self.gl.get_query_result(gl_query))
            } else if self.pending_queries[index].polls >= POLLS_BEFORE_GIVING_UP {
                Some(0)
            } else {
                None
            };
            match result {
                Some(value) => {
                    let done = self.pending_queries.remove(index);
                    self.write_query_state(done.resource, done.offset, value, done.timer);
                }
                None => index += 1,
            }
        }
    }

    fn write_query_state(&mut self, resource: u32, offset: u32, result: u64, timer: bool) {
        // virglrenderer reports 8 bytes for timer results, 4 for the rest.
        let result_size: u32 = if timer { 8 } else { 4 };
        let mut state = [0u8; HOST_QUERY_STATE_BYTES as usize];
        state[0..4].copy_from_slice(&QUERY_STATE_DONE.to_le_bytes());
        state[4..8].copy_from_slice(&result_size.to_le_bytes());
        state[8..16].copy_from_slice(&result.to_le_bytes());
        let fits = self.resources.get(&resource).is_some_and(|found| {
            found.is_buffer()
                && offset
                    .checked_add(HOST_QUERY_STATE_BYTES)
                    .is_some_and(|end| end <= found.description.width)
        });
        if !fits {
            self.log_once(
                "query-buffer",
                format_args!("a query's result does not fit its buffer"),
            );
            return;
        }
        let region = Region {
            x: offset,
            width: HOST_QUERY_STATE_BYTES,
            height: 1,
            depth: 1,
            ..Region::default()
        };
        self.write_resource(resource, 0, region, &state);
    }
}
