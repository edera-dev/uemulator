//! Resources: what a virtio-gpu resource id is on the GL side. Textures for every texture
//! target GLES has (1D as 2D of height 1, rectangles as 2D, 1D arrays as 2D arrays), a
//! renderbuffer for stencil-only, and for buffers a GL buffer plus a CPU copy.
//!
//! Why buffers keep a CPU copy: every write to a buffer the renderer supports comes from the
//! host side (transfers, inline writes, copies, query results), so the copy is always current,
//! and it buys three things WebGL2 makes hard otherwise. Readbacks need no GL round trip.
//! Query results land in the guest's query buffer without a GL buffer write. And index data
//! can live in a second GL buffer: WebGL2 forbids binding one buffer as both
//! `ELEMENT_ARRAY_BUFFER` and anything else, while Mesa's upload manager streams vertices and
//! indices through the same buffer.

use super::format_table::{self, Aspect, FormatInfo};
use super::{Renderer, ResourceDescription};
use crate::gl::{Gl, constants as gl};
use alloc::vec::Vec;

/// `enum pipe_texture_target`.
pub(crate) const PIPE_BUFFER: u32 = 0;
pub(crate) const PIPE_TEXTURE_1D: u32 = 1;
pub(crate) const PIPE_TEXTURE_2D: u32 = 2;
pub(crate) const PIPE_TEXTURE_3D: u32 = 3;
pub(crate) const PIPE_TEXTURE_CUBE: u32 = 4;
pub(crate) const PIPE_TEXTURE_RECT: u32 = 5;
pub(crate) const PIPE_TEXTURE_1D_ARRAY: u32 = 6;
pub(crate) const PIPE_TEXTURE_2D_ARRAY: u32 = 7;

/// Faces of a cube map.
pub(crate) const CUBE_FACES: u32 = 6;

#[derive(Debug)]
pub(crate) enum Storage {
    /// A format or target the host cannot hold, or a GL failure: everything on it is skipped.
    None,
    Buffer {
        shadow: Vec<u8>,
        buffer: u32,
        /// The `ELEMENT_ARRAY_BUFFER` twin, made when the buffer is first drawn with as indices.
        index_buffer: u32,
        /// Bytes changed since the twin was last brought up to date.
        index_dirty: Option<(usize, usize)>,
        /// Bytes of `shadow` GL does not have yet (`Resource::upload`).
        gl_dirty: Option<(usize, usize)>,
    },
    Texture {
        texture: u32,
        /// `TEXTURE_2D`, `TEXTURE_2D_ARRAY`, `TEXTURE_3D` or `TEXTURE_CUBE_MAP`.
        target: u32,
    },
    Renderbuffer {
        renderbuffer: u32,
    },
}

#[derive(Debug)]
pub(crate) struct Resource {
    pub description: ResourceDescription,
    pub format: Option<FormatInfo>,
    pub storage: Storage,
    /// Mip levels the texture has (GL may hold fewer than the guest asked for).
    pub levels: u32,
    /// `TEXTURE_BASE_LEVEL` and `TEXTURE_MAX_LEVEL` as last set, so draws set them only when a
    /// sampler view changes them.
    pub base_level: u32,
    pub max_level: u32,
}

/// One attachment of a framebuffer: a level and layer (cube face, array layer or 3D slice).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Attachment {
    pub resource: u32,
    pub level: u32,
    pub layer: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FramebufferKey {
    pub colors: [Option<Attachment>; crate::protocol::MAX_COLOR_BUFFERS],
    pub depth_stencil: Option<Attachment>,
}

impl FramebufferKey {
    pub fn color(attachment: Attachment) -> FramebufferKey {
        let mut key = FramebufferKey::default();
        key.colors[0] = Some(attachment);
        key
    }

    pub fn depth_stencil(attachment: Attachment) -> FramebufferKey {
        FramebufferKey {
            depth_stencil: Some(attachment),
            ..FramebufferKey::default()
        }
    }

    pub fn uses(&self, resource: u32) -> bool {
        self.colors
            .iter()
            .chain(core::iter::once(&self.depth_stencil))
            .flatten()
            .any(|attachment| attachment.resource == resource)
    }
}

impl Resource {
    pub fn is_buffer(&self) -> bool {
        self.description.target == PIPE_BUFFER
    }

    pub fn texture(&self) -> Option<u32> {
        match self.storage {
            Storage::Texture { texture, .. } if texture != 0 => Some(texture),
            _ => None,
        }
    }

    pub fn texture_target(&self) -> Option<u32> {
        match self.storage {
            Storage::Texture { target, .. } => Some(target),
            _ => None,
        }
    }

    pub fn buffer(&self) -> Option<u32> {
        match self.storage {
            Storage::Buffer { buffer, .. } if buffer != 0 => Some(buffer),
            _ => None,
        }
    }

    pub fn shadow(&self) -> Option<&[u8]> {
        match &self.storage {
            Storage::Buffer { shadow, .. } => Some(shadow),
            _ => None,
        }
    }

    /// Width, height and layers (or slices) of `level`, as the device checks boxes against.
    pub fn level_extent(&self, level: u32) -> (u32, u32, u32) {
        let description = &self.description;
        let shrink = |size: u32| (size >> level.min(31)).max(1);
        let layers = match description.target {
            PIPE_TEXTURE_3D => shrink(description.depth),
            PIPE_TEXTURE_CUBE => CUBE_FACES,
            _ => description.array_size.max(1),
        };
        let height = match description.target {
            PIPE_TEXTURE_1D | PIPE_TEXTURE_1D_ARRAY => 1,
            _ => shrink(description.height),
        };
        (shrink(description.width), height, layers)
    }

    /// Attaches `level`/`layer` at `point` of the framebuffer bound to `target`.
    pub fn attach(
        &self,
        gl: &mut impl Gl,
        target: u32,
        point: u32,
        level: u32,
        layer: u32,
    ) -> bool {
        match self.storage {
            Storage::Texture {
                texture,
                target: texture_target,
            } if texture != 0 => {
                if level >= self.levels || layer >= self.level_extent(level).2 {
                    return false;
                }
                match texture_target {
                    gl::TEXTURE_2D => {
                        gl.framebuffer_texture_2d(target, point, gl::TEXTURE_2D, texture, level)
                    }
                    gl::TEXTURE_CUBE_MAP => gl.framebuffer_texture_2d(
                        target,
                        point,
                        gl::TEXTURE_CUBE_MAP_POSITIVE_X + layer,
                        texture,
                        level,
                    ),
                    _ => gl.framebuffer_texture_layer(target, point, texture, level, layer),
                }
                true
            }
            Storage::Renderbuffer { renderbuffer } if renderbuffer != 0 => {
                gl.framebuffer_renderbuffer(target, point, renderbuffer);
                true
            }
            _ => false,
        }
    }

    /// Makes the GL objects (empty), on creation or after a lost context.
    pub fn create_gl(&mut self, gl: &mut impl Gl) {
        let description = self.description;
        match &mut self.storage {
            Storage::Buffer {
                shadow,
                buffer,
                index_buffer,
                index_dirty,
                gl_dirty,
            } => {
                *buffer = gl.create_buffer();
                *index_buffer = 0;
                *index_dirty = None;
                *gl_dirty = None;
                if *buffer != 0 {
                    gl.bind_buffer(gl::COPY_WRITE_BUFFER, *buffer);
                    gl.buffer_data_size(gl::COPY_WRITE_BUFFER, description.width, gl::DYNAMIC_DRAW);
                    if shadow.iter().any(|&byte| byte != 0) {
                        gl.buffer_sub_data(gl::COPY_WRITE_BUFFER, 0, shadow);
                    }
                    gl.bind_buffer(gl::COPY_WRITE_BUFFER, 0);
                }
            }
            Storage::Texture { texture, target } => {
                let Some(format) = self.format else { return };
                *texture = gl.create_texture();
                if *texture == 0 {
                    return;
                }
                let (width, height, layers) = level_zero(&description);
                gl.bind_texture(*target, *texture);
                match *target {
                    gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY => {
                        gl.tex_storage_3d(
                            *target,
                            self.levels,
                            format.internal_format,
                            width,
                            height,
                            layers,
                        );
                    }
                    _ => gl.tex_storage_2d(
                        *target,
                        self.levels,
                        format.internal_format,
                        width,
                        height,
                    ),
                }
                gl.bind_texture(*target, 0);
                self.base_level = 0;
                self.max_level = self.levels.saturating_sub(1);
            }
            Storage::Renderbuffer { renderbuffer } => {
                let Some(format) = self.format else { return };
                *renderbuffer = gl.create_renderbuffer();
                if *renderbuffer != 0 {
                    gl.bind_renderbuffer(*renderbuffer);
                    gl.renderbuffer_storage(
                        format.internal_format,
                        description.width,
                        description.height,
                    );
                    gl.bind_renderbuffer(0);
                }
            }
            Storage::None => {}
        }
    }

    pub fn delete_gl(&mut self, gl: &mut impl Gl) {
        match &mut self.storage {
            Storage::Buffer {
                buffer,
                index_buffer,
                ..
            } => {
                gl.delete_buffer(*buffer);
                if *index_buffer != 0 {
                    gl.delete_buffer(*index_buffer);
                }
            }
            Storage::Texture { texture, .. } => gl.delete_texture(*texture),
            Storage::Renderbuffer { renderbuffer } => gl.delete_renderbuffer(*renderbuffer),
            Storage::None => {}
        }
        self.forget_gl();
    }

    /// The GL objects are gone (a lost context): keep the description, drop the names.
    pub fn forget_gl(&mut self) {
        match &mut self.storage {
            Storage::Buffer {
                buffer,
                index_buffer,
                index_dirty,
                gl_dirty,
                ..
            } => {
                *buffer = 0;
                *index_buffer = 0;
                *index_dirty = None;
                *gl_dirty = None;
            }
            Storage::Texture { texture, .. } => *texture = 0,
            Storage::Renderbuffer { renderbuffer } => *renderbuffer = 0,
            Storage::None => {}
        }
    }

    /// Records that `range` of a buffer changed, for the index twin.
    pub fn buffer_changed(&mut self, start: usize, end: usize) {
        if let Storage::Buffer { index_dirty, .. } = &mut self.storage {
            *index_dirty = Some(union(*index_dirty, start, end));
        }
    }

    /// Records that `range` of a buffer's copy changed and GL has not been told; true if it
    /// had nothing pending before.
    pub fn buffer_awaits_upload(&mut self, start: usize, end: usize) -> bool {
        let Storage::Buffer { gl_dirty, .. } = &mut self.storage else {
            return false;
        };
        let was_clean = gl_dirty.is_none();
        *gl_dirty = Some(union(*gl_dirty, start, end));
        was_clean
    }

    /// Hands GL what changed in the copy since the last upload, in one call. A range of at
    /// least half the buffer replaces its storage first (orphaning): macOS's GL flushes its
    /// command buffer on every write to a buffer a pending draw uses, and waits for the GPU
    /// once too many are in flight, which fresh storage avoids.
    pub fn upload(&mut self, gl: &mut impl Gl) {
        let Storage::Buffer {
            shadow,
            buffer,
            gl_dirty,
            ..
        } = &mut self.storage
        else {
            return;
        };
        let Some((start, end)) = gl_dirty.take() else {
            return;
        };
        let end = end.min(shadow.len());
        if *buffer == 0 || start >= end {
            return;
        }
        gl.bind_buffer(gl::COPY_WRITE_BUFFER, *buffer);
        if (end - start) * 2 >= shadow.len() {
            gl.buffer_data_size(gl::COPY_WRITE_BUFFER, shadow.len() as u32, gl::DYNAMIC_DRAW);
            gl.buffer_sub_data(gl::COPY_WRITE_BUFFER, 0, shadow);
        } else {
            gl.buffer_sub_data(gl::COPY_WRITE_BUFFER, start as u32, &shadow[start..end]);
        }
        gl.bind_buffer(gl::COPY_WRITE_BUFFER, 0);
    }

    /// The `ELEMENT_ARRAY_BUFFER` twin, brought up to date.
    pub fn index_buffer(&mut self, gl: &mut impl Gl) -> Option<u32> {
        let Storage::Buffer {
            shadow,
            index_buffer,
            index_dirty,
            ..
        } = &mut self.storage
        else {
            return None;
        };
        if *index_buffer == 0 {
            *index_buffer = gl.create_buffer();
            if *index_buffer == 0 {
                return None;
            }
            // Binding it to `ELEMENT_ARRAY_BUFFER` first is what makes WebGL2 type it as an
            // index buffer. The caller has the draw's vertex array bound, which takes it.
            gl.bind_buffer(gl::ELEMENT_ARRAY_BUFFER, *index_buffer);
            gl.buffer_data_size(
                gl::ELEMENT_ARRAY_BUFFER,
                shadow.len() as u32,
                gl::DYNAMIC_DRAW,
            );
            *index_dirty = Some((0, shadow.len()));
        } else {
            gl.bind_buffer(gl::ELEMENT_ARRAY_BUFFER, *index_buffer);
        }
        if let Some((start, end)) = index_dirty.take() {
            let end = end.min(shadow.len());
            if start < end {
                gl.buffer_sub_data(gl::ELEMENT_ARRAY_BUFFER, start as u32, &shadow[start..end]);
            }
        }
        Some(*index_buffer)
    }
}

/// The smallest range holding `range` (if any) and `start..end`.
fn union(range: Option<(usize, usize)>, start: usize, end: usize) -> (usize, usize) {
    match range {
        Some((low, high)) => (low.min(start), high.max(end)),
        None => (start, end),
    }
}

/// Size of level 0 as GL takes it: layers are the depth of array and 3D textures.
fn level_zero(description: &ResourceDescription) -> (u32, u32, u32) {
    let width = description.width.max(1);
    match description.target {
        PIPE_TEXTURE_1D => (width, 1, 1),
        PIPE_TEXTURE_1D_ARRAY => (width, 1, description.array_size.max(1)),
        PIPE_TEXTURE_2D_ARRAY => (
            width,
            description.height.max(1),
            description.array_size.max(1),
        ),
        PIPE_TEXTURE_3D => (width, description.height.max(1), description.depth.max(1)),
        _ => (width, description.height.max(1), 1),
    }
}

/// Levels a texture of this size can have: GL refuses `texStorage` with more.
fn possible_levels(description: &ResourceDescription) -> u32 {
    let (width, height, depth) = level_zero(description);
    let largest = if description.target == PIPE_TEXTURE_3D {
        width.max(height).max(depth)
    } else {
        width.max(height)
    };
    u32::BITS - largest.leading_zeros()
}

impl<G: Gl> Renderer<G> {
    pub(crate) fn create_resource(&mut self, description: ResourceDescription) {
        if self.resources.contains_key(&description.id) {
            self.destroy_resource(description.id);
        }
        let format = format_table::lookup(description.format);
        let levels = (description.last_level + 1)
            .min(possible_levels(&description))
            .max(1);
        if description.samples > 1 {
            self.log_once(
                "multisample-resource",
                format_args!("multisampled resources are single-sampled (MSAA is M6)"),
            );
        }
        let storage = if description.target == PIPE_BUFFER {
            let mut shadow = Vec::new();
            if shadow
                .try_reserve_exact(description.width as usize)
                .is_err()
            {
                self.log(format_args!(
                    "buffer resource {} of {} bytes does not fit in host memory",
                    description.id, description.width
                ));
                Storage::None
            } else {
                shadow.resize(description.width as usize, 0);
                Storage::Buffer {
                    shadow,
                    buffer: 0,
                    index_buffer: 0,
                    index_dirty: None,
                    gl_dirty: None,
                }
            }
        } else {
            let target = match description.target {
                PIPE_TEXTURE_1D | PIPE_TEXTURE_2D | PIPE_TEXTURE_RECT => Some(gl::TEXTURE_2D),
                PIPE_TEXTURE_1D_ARRAY | PIPE_TEXTURE_2D_ARRAY => Some(gl::TEXTURE_2D_ARRAY),
                PIPE_TEXTURE_3D => Some(gl::TEXTURE_3D),
                PIPE_TEXTURE_CUBE => Some(gl::TEXTURE_CUBE_MAP),
                _ => None,
            };
            match (format, target) {
                (Some(info), Some(gl::TEXTURE_2D)) if info.aspect == Aspect::Stencil => {
                    Storage::Renderbuffer { renderbuffer: 0 }
                }
                (Some(info), Some(target)) if info.aspect != Aspect::Stencil => {
                    Storage::Texture { texture: 0, target }
                }
                _ => {
                    self.log(format_args!(
                        "resource {}: format {} ({}) on target {} is not supported here; it stays empty",
                        description.id,
                        description.format,
                        crate::formats::name(description.format).unwrap_or("unknown"),
                        description.target
                    ));
                    Storage::None
                }
            }
        };
        let mut resource = Resource {
            description,
            format,
            storage,
            levels,
            base_level: 0,
            max_level: levels - 1,
        };
        resource.create_gl(&mut self.gl);
        self.state.forget_textures();
        self.resources.insert(description.id, resource);
    }

    pub(crate) fn destroy_resource(&mut self, id: u32) {
        let Some(mut resource) = self.resources.remove(&id) else {
            return;
        };
        self.forget_framebuffers_of(id);
        resource.delete_gl(&mut self.gl);
        self.state.forget_textures();
        self.state.forget_buffers();
        for context in self.contexts.values_mut() {
            context.attached.remove(&id);
        }
        if self.scanouts.values().any(|shown| shown.resource == id) {
            let gone: Vec<u32> = self
                .scanouts
                .iter()
                .filter(|(_, shown)| shown.resource == id)
                .map(|(&scanout, _)| scanout)
                .collect();
            for scanout in gone {
                self.scanouts.remove(&scanout);
                self.display_events.push(super::DisplayEvent::Scanout {
                    scanout,
                    active: false,
                    rect: super::Rect::default(),
                });
            }
        }
    }
}
