//! The virgl renderer on a GLES 3.0 / WebGL2 host (route A of `docs/plans/25-gpu-3d.md`): takes
//! the device-level commands the library's `GpuLink` hands out ([`Command`], a borrowed mirror
//! of the library's `GpuCommand`, which this crate cannot depend on), decodes each `Submit`'s
//! virgl stream, keeps the Gallium-style state of every context and sub-context, and turns it
//! into calls on a [`Gl`]. virglrenderer's `vrend_renderer.c` is the behaviour it follows; the
//! code is written from scratch for GLES 3.0 only.
//!
//! The host's loop:
//!
//! 1. [`Renderer::handle`] every command, in the order `take_commands` gave them.
//! 2. [`Renderer::poll`] often (every turn of the render worker's loop), then
//!    [`Renderer::take_completions`] and hand each to the device (`complete_fence`,
//!    `complete_read`). Completions come out in command order: a fence only after every read
//!    queued before it, which is what the device requires. Reads wait on a GL fence sync, so
//!    a read finishes on a later `poll`, never inside `handle`.
//! 3. [`Renderer::take_display_events`] says when the scanout moved to or away from a 3D
//!    resource and when it was flushed; then [`Renderer::present`] gives the texture and a
//!    framebuffer to blit onto the canvas.
//!
//! Rows: texture row r of every resource is the guest's row r, Gallium's window y = r, which
//! for a box, a surface, a scissor or a blit is the y the guest sends, used as it comes. Nothing
//! ever reorders rows, whatever the resource's flags:
//!
//! - Transfers (`WriteResource`, `ReadResource`, inline writes) copy the guest's first row in
//!   memory to and from GL's row 0. Mesa keeps `glTexImage2D`'s first row (t = 0) in Gallium's
//!   row 0, so sampling at t = 0 reads it, as GL says, and the guest's `glReadPixels` comes out
//!   right because Mesa turns window-system rows over itself.
//! - Draws: Gallium's viewport maps NDC to window y with `translate + scale * y`, y counting
//!   from row 0; Mesa's st negates the scale for window-system buffers (`st_update_viewport`),
//!   whose row 0 is the top of the picture, and leaves it positive for FBOs, whose row 0 is
//!   GL's bottom. GL viewports cannot be negative, so for a negative scale the vertex shader
//!   negates `gl_Position.y` (`virgl_flip_y`) and `glViewport` gets the same rows: every vertex
//!   lands on the row Gallium would put it, as in virglrenderer's `winsys_adjust_y`. Front
//!   faces and `gl_FragCoord` follow from that (`draw.rs`, `tgsi`).
//! - Scanouts: a KMS scanout shows the buffer's row 0 as its top line, for Mesa's GBM buffers
//!   (no flags) and the device's 2D mirrors (Y_0_TOP) alike, so [`Present`]'s texture row 0
//!   is the top of the picture.
//!
//! virglrenderer differs in one place: it stores Y_0_TOP resources upside down (their row 0 at
//! GL's top), which is why QEMU, given `y_0_top` false, shows a GBM buffer with a flipped
//! blit and a 2D resource unflipped. Here no resource is stored upside down.
//!
//! Nothing the guest sends can panic or wedge it: unsupported features are logged through
//! [`Renderer::set_log`] (most only once) and skipped, malformed streams stop at the bad
//! command as in virglrenderer, and every fence and read completes, with zeros for a read
//! that cannot be done.

mod blit;
mod context;
mod draw;
pub(crate) mod format_table;
mod pixels;
mod program;
mod query;
mod resource;
mod state;
mod transfer;

#[cfg(test)]
mod fake;
#[cfg(test)]
mod tests;

use crate::caps::HostFeatures;
use crate::gl::{Gl, SyncStatus, constants as gl};
use crate::tgsi::Dialect;
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use context::Context;
use core::fmt;
use resource::{Attachment, FramebufferKey, Resource};
use state::StateCache;

/// `VIRTIO_GPU_RESOURCE_FLAG_Y_0_TOP`: row 0 of the resource is the top of the picture. The
/// device sets it on its 2D mirrors; it changes nothing here ("Rows" in the module doc).
pub const RESOURCE_FLAG_Y_0_TOP: u32 = 1 << 0;

/// A resource as `RESOURCE_CREATE_3D` describes it (the library's `GpuResource`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceDescription {
    pub id: u32,
    /// `PIPE_BUFFER` (0) or a `PIPE_TEXTURE_*`.
    pub target: u32,
    /// A virgl format.
    pub format: u32,
    /// `VIRGL_BIND_*`.
    pub bind: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_size: u32,
    pub last_level: u32,
    pub samples: u32,
    /// `RESOURCE_FLAG_Y_0_TOP` and friends.
    pub flags: u32,
}

/// A region of one level (the library's `GpuBox`); `z` and `depth` are layers for arrays and
/// cubes, slices for 3D textures, as the device checked them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// The library's `GpuCommand`, borrowed. Pixel data both ways is packed: rows of
/// `ceil(width / block width) * block bytes`, `ceil(height / block height)` rows a layer,
/// `depth` layers; a buffer is `width` bytes at `x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command<'a> {
    Reset,
    CreateContext {
        context: u32,
        name: &'a [u8],
    },
    DestroyContext {
        context: u32,
    },
    AttachResource {
        context: u32,
        resource: u32,
    },
    DetachResource {
        context: u32,
        resource: u32,
    },
    CreateResource(ResourceDescription),
    DestroyResource {
        resource: u32,
    },
    /// `context` 0 is the device's own upload of a 2D resource it mirrors to the renderer;
    /// one upload may arrive as several pieces.
    WriteResource {
        context: u32,
        resource: u32,
        level: u32,
        region: Region,
        data: &'a [u8],
    },
    /// Answer with exactly `bytes` bytes.
    ReadResource {
        context: u32,
        resource: u32,
        level: u32,
        region: Region,
        token: u64,
        bytes: u64,
    },
    Submit {
        context: u32,
        commands: &'a [u8],
    },
    SetScanout {
        scanout: u32,
        resource: u32,
        rect: Rect,
    },
    Flush {
        resource: u32,
        rect: Rect,
    },
    Fence {
        sequence: u64,
    },
}

/// What goes back to the device, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Completion {
    Fence(u64),
    Read { token: u64, data: Vec<u8> },
}

/// What the host's display needs to know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayEvent {
    /// The scanout now shows a 3D resource (`active`) or not; `rect` is the guest's.
    Scanout {
        scanout: u32,
        active: bool,
        rect: Rect,
    },
    /// The scanout's resource changed in `rect`: present it.
    Flush { scanout: u32, rect: Rect },
}

/// What [`Renderer::present`] gives the host to draw a scanout: blit `rect` of `framebuffer`
/// (a read framebuffer with the resource's level 0 in colour attachment 0) or sample
/// `texture` (a `TEXTURE_2D`). `rect.y` counts texture rows from row 0.
///
/// `y_0_top`: texture row 0 is the top of the picture. It is always true ("Rows" in the module
/// doc), for every resource whatever its flags, and kept so a presenter states the one thing it
/// must get right: row 0 goes to the top of the canvas, which in GL terms is a flipped blit
/// (`blitFramebuffer` with the source's y0 and y1 swapped, GL's row 0 being the bottom), and
/// a `glReadPixels` of the rectangle, which returns row 0 first, is already top row first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Present {
    pub texture: u32,
    pub framebuffer: u32,
    pub width: u32,
    pub height: u32,
    pub rect: Rect,
    pub y_0_top: bool,
}

/// Limits read from the host GL at start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GlLimits {
    pub fragment_texture_units: u32,
    pub vertex_texture_units: u32,
    pub uniform_buffer_bindings: u32,
    pub combined_texture_units: u32,
    pub draw_buffers: u32,
    pub vertex_attribs: u32,
}

/// What the renderer can do with a virgl format, for the capset (`caps.rs`).
pub(crate) struct FormatUse {
    pub sample: bool,
    render: format_table::Renderable,
    pub depth_stencil: bool,
    pub vertex: bool,
    pub readback: bool,
}

impl FormatUse {
    pub fn render(&self, color_buffer_float: bool) -> bool {
        match self.render {
            format_table::Renderable::Never => false,
            format_table::Renderable::Always => true,
            format_table::Renderable::WithColorBufferFloat => color_buffer_float,
        }
    }
}

pub(crate) fn format_use(format: u32) -> FormatUse {
    let info = format_table::lookup(format);
    let color = info.filter(|info| !info.is_depth_or_stencil());
    FormatUse {
        // GLES 3.0 cannot sample stencil, so `S8` is a renderbuffer only.
        sample: info.is_some_and(|info| info.aspect != format_table::Aspect::Stencil),
        render: color.map_or(format_table::Renderable::Never, |info| info.renderable),
        depth_stencil: info.is_some_and(|info| info.is_depth_or_stencil()),
        vertex: draw::vertex_format(format).is_some(),
        readback: color
            .is_some_and(|info| matches!(info.readback, format_table::Readback::Color { .. })),
    }
}

/// Polls after which a read or a query result that never became available is given up on
/// (answered with zeros), so a broken host GL costs the guest a wrong value, not a hang.
const POLLS_BEFORE_GIVING_UP: u32 = 100_000;

enum Pending {
    Fence(u64),
    /// A texture read in flight: `staging` holds `canonical` pixels once `sync` passes.
    TextureRead(Box<TextureRead>),
    /// Bytes already known (buffers, failures), or a buffer waiting on query results.
    Ready {
        token: u64,
        data: Vec<u8>,
    },
    BufferRead {
        token: u64,
        resource: u32,
        offset: usize,
        bytes: usize,
    },
}

pub(crate) struct TextureRead {
    token: u64,
    bytes: usize,
    staging: u32,
    sync: u32,
    staging_bytes: usize,
    canonical: pixels::Layout,
    guest: pixels::Layout,
    polls: u32,
}

/// Where [`Renderer::set_log`] sends warnings.
type LogSink = Box<dyn FnMut(&str)>;

#[derive(Clone, Copy, Debug)]
struct ScanoutState {
    resource: u32,
    rect: Rect,
}

pub struct Renderer<G: Gl> {
    gl: G,
    features: HostFeatures,
    limits: GlLimits,
    /// What shaders are translated to; the host's choice (`Gl::dialect`), fixed at start.
    dialect: Dialect,
    resources: BTreeMap<u32, Resource>,
    contexts: BTreeMap<u32, Context>,
    framebuffers: BTreeMap<FramebufferKey, u32>,
    scanouts: BTreeMap<u32, ScanoutState>,
    pending: VecDeque<Pending>,
    pending_queries: Vec<query::PendingQuery>,
    completions: Vec<Completion>,
    display_events: Vec<DisplayEvent>,
    state: StateCache,
    log: Option<LogSink>,
    logged_once: BTreeSet<&'static str>,
    next_serial: u64,
    /// Buffers whose copy has changes GL has not been given, which every use of a GL buffer
    /// uploads first (`upload_buffers`). Mesa writes a buffer in many small transfers between
    /// draws; one upload each is what made macOS's GL flush per write.
    buffers_to_upload: Vec<u32>,
}

impl<G: Gl> Renderer<G> {
    /// A renderer on `gl`, whose context it then owns the state of: the host must not change
    /// GL state behind its back (presenting is fine; [`Renderer::present`] says what it binds).
    pub fn new(mut gl: G) -> Renderer<G> {
        let features = HostFeatures::probe(&mut gl);
        let limits = probe_limits(&mut gl);
        let dialect = gl.dialect();
        Renderer {
            gl,
            features,
            limits,
            dialect,
            resources: BTreeMap::new(),
            contexts: BTreeMap::new(),
            framebuffers: BTreeMap::new(),
            scanouts: BTreeMap::new(),
            pending: VecDeque::new(),
            pending_queries: Vec::new(),
            completions: Vec::new(),
            display_events: Vec::new(),
            state: StateCache::default(),
            log: None,
            logged_once: BTreeSet::new(),
            next_serial: 1,
            buffers_to_upload: Vec::new(),
        }
    }

    /// Where warnings go: unsupported features, GLSL errors, malformed streams.
    pub fn set_log(&mut self, log: Box<dyn FnMut(&str)>) {
        self.log = Some(log);
    }

    /// The extensions found at start; the capset should be built from the same
    /// (`caps::capset_v2_with`).
    pub fn features(&self) -> HostFeatures {
        self.features
    }

    pub fn gl(&mut self) -> &mut G {
        &mut self.gl
    }

    pub fn handle(&mut self, command: Command<'_>) {
        match command {
            Command::Reset => self.reset(),
            Command::CreateContext { context, name } => self.create_context(context, name),
            Command::DestroyContext { context } => self.destroy_context(context),
            Command::AttachResource { context, resource } => {
                if let Some(found) = self.contexts.get_mut(&context) {
                    found.attached.insert(resource);
                }
            }
            Command::DetachResource { context, resource } => {
                if let Some(found) = self.contexts.get_mut(&context) {
                    found.attached.remove(&resource);
                }
            }
            Command::CreateResource(description) => self.create_resource(description),
            Command::DestroyResource { resource } => self.destroy_resource(resource),
            Command::WriteResource {
                context,
                resource,
                level,
                region,
                data,
            } => {
                if self.may_use(context, resource) {
                    self.write_resource(resource, level, region, data);
                }
            }
            Command::ReadResource {
                context,
                resource,
                level,
                region,
                token,
                bytes,
            } => {
                let bytes = usize::try_from(bytes).unwrap_or(0);
                if self.may_use(context, resource) {
                    self.read_resource(resource, level, region, token, bytes);
                } else {
                    self.pending.push_back(Pending::Ready {
                        token,
                        data: vec![0; bytes],
                    });
                }
            }
            Command::Submit { context, commands } => self.submit(context, commands),
            Command::SetScanout {
                scanout,
                resource,
                rect,
            } => self.set_scanout(scanout, resource, rect),
            Command::Flush { resource, rect } => {
                for (&scanout, shown) in &self.scanouts {
                    if shown.resource == resource {
                        self.display_events
                            .push(DisplayEvent::Flush { scanout, rect });
                    }
                }
                self.gl.flush();
            }
            Command::Fence { sequence } => self.pending.push_back(Pending::Fence(sequence)),
        }
    }

    /// Moves finished reads and query results along. Cheap when nothing is pending.
    pub fn poll(&mut self) {
        self.poll_queries();
        while let Some(front) = self.pending.front_mut() {
            let done = match front {
                Pending::Fence(sequence) => Some(Completion::Fence(*sequence)),
                Pending::Ready { token, data } => Some(Completion::Read {
                    token: *token,
                    data: core::mem::take(data),
                }),
                Pending::BufferRead {
                    token,
                    resource,
                    offset,
                    bytes,
                } => {
                    let (token, resource, offset, bytes) = (*token, *resource, *offset, *bytes);
                    if self
                        .pending_queries
                        .iter()
                        .any(|query| query.resource == resource)
                    {
                        None
                    } else {
                        Some(Completion::Read {
                            token,
                            data: self.buffer_bytes(resource, offset, bytes),
                        })
                    }
                }
                Pending::TextureRead(read) => {
                    read.polls += 1;
                    let status = if read.sync == 0 {
                        SyncStatus::Failed
                    } else {
                        self.gl.client_wait_sync(read.sync)
                    };
                    match status {
                        SyncStatus::Pending if read.polls < POLLS_BEFORE_GIVING_UP => None,
                        status => {
                            let read = match self.pending.pop_front() {
                                Some(Pending::TextureRead(read)) => read,
                                _ => break,
                            };
                            let data =
                                self.finish_texture_read(&read, status == SyncStatus::Signaled);
                            self.completions.push(Completion::Read {
                                token: read.token,
                                data,
                            });
                            continue;
                        }
                    }
                }
            };
            match done {
                Some(completion) => {
                    self.completions.push(completion);
                    self.pending.pop_front();
                }
                None => break,
            }
        }
    }

    /// Whether nothing waits on the host GPU (reads, query results): a host that sleeps until
    /// the next command may do so only then, or a fence behind a read never completes.
    pub fn is_idle(&self) -> bool {
        self.pending.is_empty() && self.pending_queries.is_empty()
    }

    /// Everything completed since the last call, oldest first. Polls first.
    pub fn take_completions(&mut self) -> Vec<Completion> {
        self.poll();
        core::mem::take(&mut self.completions)
    }

    /// For a host whose renderer failed and will draw no more: every completion the guest still
    /// waits on, oldest first, without calling GL (its state may be what failed). Finished
    /// completions come as they are, fences complete, and reads in flight answer with zeros.
    /// The renderer holds none of them afterwards.
    pub fn abandon(&mut self) -> Vec<Completion> {
        let mut all = core::mem::take(&mut self.completions);
        self.pending_queries.clear();
        for pending in core::mem::take(&mut self.pending) {
            all.push(match pending {
                Pending::Fence(sequence) => Completion::Fence(sequence),
                Pending::Ready { token, data } => Completion::Read { token, data },
                Pending::TextureRead(read) => Completion::Read {
                    token: read.token,
                    data: vec![0; read.bytes],
                },
                Pending::BufferRead { token, bytes, .. } => Completion::Read {
                    token,
                    data: vec![0; bytes],
                },
            });
        }
        all
    }

    pub fn take_display_events(&mut self) -> Vec<DisplayEvent> {
        core::mem::take(&mut self.display_events)
    }

    /// What scanout `scanout` shows, when it is a 3D resource the renderer holds as a texture.
    /// Binds nothing; the host may bind the framebuffer for reading and blit, and must leave
    /// `DRAW_FRAMEBUFFER`/`READ_FRAMEBUFFER` to the renderer's cache to rebind (it does, as
    /// every operation binds what it needs through [`StateCache`], which this call resets).
    pub fn present(&mut self, scanout: u32) -> Option<Present> {
        let shown = *self.scanouts.get(&scanout)?;
        let resource = self.resources.get(&shown.resource)?;
        let texture = resource.texture()?;
        let (width, height) = (resource.description.width, resource.description.height);
        let framebuffer = self.framebuffer(&FramebufferKey::color(Attachment {
            resource: shown.resource,
            level: 0,
            layer: 0,
        }))?;
        // The host is about to bind framebuffers of its own.
        self.state.forget_framebuffers();
        Some(Present {
            texture,
            framebuffer,
            width,
            height,
            rect: shown.rect,
            y_0_top: true,
        })
    }

    /// The host's GL context was lost (`webglcontextlost`): every GL object is gone. Forgets
    /// them without calling GL, answers pending reads with zeros, and keeps answering fences;
    /// the guest's programs misrender until they recreate their resources (virtio-gpu has no
    /// device-lost for virgl). Call [`Renderer::context_restored`] with the new context.
    pub fn lose_context(&mut self) {
        for pending in &mut self.pending {
            if let Pending::TextureRead(read) = pending {
                *pending = Pending::Ready {
                    token: read.token,
                    data: vec![0; read.bytes],
                };
            }
        }
        self.pending_queries.clear();
        self.framebuffers.clear();
        for resource in self.resources.values_mut() {
            resource.forget_gl();
        }
        for context in self.contexts.values_mut() {
            context.forget_gl();
        }
        self.state = StateCache::default();
    }

    /// After [`Renderer::lose_context`]: recreate the GL side of every resource (empty).
    pub fn context_restored(&mut self) {
        let ids: Vec<u32> = self.resources.keys().copied().collect();
        for id in ids {
            if let Some(resource) = self.resources.get_mut(&id) {
                resource.create_gl(&mut self.gl);
            }
        }
    }

    fn reset(&mut self) {
        let contexts: Vec<u32> = self.contexts.keys().copied().collect();
        for context in contexts {
            self.destroy_context(context);
        }
        let resources: Vec<u32> = self.resources.keys().copied().collect();
        for resource in resources {
            self.destroy_resource(resource);
        }
        // Answer what is in flight now; a late answer would land in a new device's state.
        self.pending_queries.clear();
        for pending in &mut self.pending {
            match pending {
                Pending::TextureRead(read) => {
                    self.gl.delete_buffer(read.staging);
                    self.gl.delete_sync(read.sync);
                    *pending = Pending::Ready {
                        token: read.token,
                        data: vec![0; read.bytes],
                    };
                }
                Pending::BufferRead { token, bytes, .. } => {
                    *pending = Pending::Ready {
                        token: *token,
                        data: vec![0; *bytes],
                    };
                }
                _ => {}
            }
        }
        for scanout in core::mem::take(&mut self.scanouts).into_keys() {
            self.display_events.push(DisplayEvent::Scanout {
                scanout,
                active: false,
                rect: Rect::default(),
            });
        }
    }

    fn create_context(&mut self, id: u32, _name: &[u8]) {
        if self.contexts.contains_key(&id) {
            self.destroy_context(id);
        }
        self.contexts.insert(id, Context::new());
    }

    fn destroy_context(&mut self, id: u32) {
        if let Some(mut context) = self.contexts.remove(&id) {
            context.destroy(self);
        }
    }

    /// Whether `context` may name `resource`: attached to it, or the device's own upload.
    fn may_use(&self, context: u32, resource: u32) -> bool {
        context == 0
            || self
                .contexts
                .get(&context)
                .is_some_and(|found| found.attached.contains(&resource))
    }

    fn set_scanout(&mut self, scanout: u32, resource: u32, rect: Rect) {
        let active = resource != 0 && self.resources.contains_key(&resource);
        if active {
            self.scanouts
                .insert(scanout, ScanoutState { resource, rect });
        } else {
            self.scanouts.remove(&scanout);
        }
        self.display_events.push(DisplayEvent::Scanout {
            scanout,
            active,
            rect,
        });
    }

    fn submit(&mut self, id: u32, stream: &[u8]) {
        let Some(mut context) = self.contexts.remove(&id) else {
            self.log_once(
                "submit-unknown-context",
                format_args!("submit to unknown context {id}"),
            );
            return;
        };
        context.execute(self, stream);
        self.contexts.insert(id, context);
    }

    /// Gives GL every buffer write it has not had. Anything that has GL read a buffer (draws,
    /// buffer copies) calls this first; the copy stays the truth either way.
    pub(crate) fn upload_buffers(&mut self) {
        for id in core::mem::take(&mut self.buffers_to_upload) {
            if let Some(resource) = self.resources.get_mut(&id) {
                resource.upload(&mut self.gl);
            }
        }
    }

    pub(crate) fn serial(&mut self) -> u64 {
        let serial = self.next_serial;
        self.next_serial += 1;
        serial
    }

    pub(crate) fn log(&mut self, message: fmt::Arguments<'_>) {
        if let Some(log) = &mut self.log {
            let mut text = String::new();
            let _ = fmt::write(&mut text, message);
            log(&text);
        }
    }

    /// Logs only the first time `key` comes up: for what a guest repeats every frame.
    pub(crate) fn log_once(&mut self, key: &'static str, message: fmt::Arguments<'_>) {
        if self.logged_once.insert(key) {
            self.log(message);
        }
    }

    /// The framebuffer object for `key`, made on first use. `None` when an attachment is
    /// missing or GL calls the result incomplete.
    pub(crate) fn framebuffer(&mut self, key: &FramebufferKey) -> Option<u32> {
        if let Some(&found) = self.framebuffers.get(key) {
            return (found != 0).then_some(found);
        }
        let framebuffer = self.gl.create_framebuffer();
        if framebuffer == 0 {
            return None;
        }
        self.state
            .bind_framebuffer(&mut self.gl, gl::DRAW_FRAMEBUFFER, framebuffer);
        let mut draw_buffers = Vec::new();
        let mut complete = true;
        for (slot, attachment) in key.colors.iter().enumerate() {
            match attachment {
                Some(attachment) => {
                    let point = gl::COLOR_ATTACHMENT0 + slot as u32;
                    complete &= self.attach(point, attachment);
                    draw_buffers.push(point);
                }
                None => draw_buffers.push(gl::NONE),
            }
        }
        while draw_buffers.last() == Some(&gl::NONE) {
            draw_buffers.pop();
        }
        if let Some(attachment) = &key.depth_stencil {
            let point = match self
                .resources
                .get(&attachment.resource)
                .and_then(|found| found.format)
            {
                Some(info)
                    if info.has_stencil() && info.aspect == format_table::Aspect::Stencil =>
                {
                    gl::STENCIL_ATTACHMENT
                }
                Some(info) if info.has_stencil() => gl::DEPTH_STENCIL_ATTACHMENT,
                _ => gl::DEPTH_ATTACHMENT,
            };
            complete &= self.attach(point, attachment);
        }
        self.gl.draw_buffers(&draw_buffers);
        let status = self.gl.check_framebuffer_status(gl::DRAW_FRAMEBUFFER);
        if !complete || status != gl::FRAMEBUFFER_COMPLETE {
            self.log_once(
                "incomplete-framebuffer",
                format_args!(
                    "framebuffer {key:?} is incomplete ({status:#x}); its draws are skipped"
                ),
            );
            self.state
                .bind_framebuffer(&mut self.gl, gl::DRAW_FRAMEBUFFER, 0);
            self.gl.delete_framebuffer(framebuffer);
            self.framebuffers.insert(key.clone(), 0);
            return None;
        }
        self.framebuffers.insert(key.clone(), framebuffer);
        Some(framebuffer)
    }

    fn attach(&mut self, point: u32, attachment: &Attachment) -> bool {
        let Some(resource) = self.resources.get(&attachment.resource) else {
            return false;
        };
        resource.attach(
            &mut self.gl,
            gl::DRAW_FRAMEBUFFER,
            point,
            attachment.level,
            attachment.layer,
        )
    }

    /// Drops every framebuffer that has `resource` attached.
    fn forget_framebuffers_of(&mut self, resource: u32) {
        let stale: Vec<FramebufferKey> = self
            .framebuffers
            .keys()
            .filter(|key| key.uses(resource))
            .cloned()
            .collect();
        for key in stale {
            if let Some(framebuffer) = self.framebuffers.remove(&key)
                && framebuffer != 0
            {
                self.state.framebuffer_deleted(framebuffer);
                self.gl.delete_framebuffer(framebuffer);
            }
        }
    }
}

fn probe_limits(gl: &mut impl Gl) -> GlLimits {
    let positive = |value: i32, fallback: u32| {
        u32::try_from(value)
            .ok()
            .filter(|&value| value > 0)
            .unwrap_or(fallback)
    };
    // GLES 3.0's minimums stand in when the host answers nothing (a test fake, a lost context).
    GlLimits {
        fragment_texture_units: positive(gl.get_integer(gl::MAX_TEXTURE_IMAGE_UNITS), 16),
        vertex_texture_units: positive(gl.get_integer(gl::MAX_VERTEX_TEXTURE_IMAGE_UNITS), 16),
        uniform_buffer_bindings: positive(gl.get_integer(gl::MAX_UNIFORM_BUFFER_BINDINGS), 24),
        combined_texture_units: positive(gl.get_integer(gl::MAX_COMBINED_TEXTURE_IMAGE_UNITS), 32),
        draw_buffers: positive(gl.get_integer(gl::MAX_DRAW_BUFFERS), 4),
        vertex_attribs: positive(gl.get_integer(gl::MAX_VERTEX_ATTRIBS), 16),
    }
}
