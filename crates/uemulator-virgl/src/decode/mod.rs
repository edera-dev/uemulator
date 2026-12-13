//! The virgl command stream of `SUBMIT_3D`, decoded into typed commands.
//!
//! A stream is a run of commands, each a header dword (opcode, object type, payload length in
//! dwords; [`protocol`](crate::protocol)) and its payload. [`Decoder`] borrows the stream's bytes
//! and yields one [`Command`] per header, borrowing variable-length parts (handle lists, inline
//! data, shader text) from the stream rather than copying them.
//!
//! Errors and skipping: a command whose header length runs past the end of the stream yields a
//! [`DecodeError`] whose kind is [`ErrorKind::Truncated`], and the iterator ends there, since
//! nothing after it can be framed. Any other bad command (unknown opcode, a payload length the
//! command cannot have, a field out of range) yields an error and the iterator moves on to the
//! next header by the bad one's length, so one bad command costs only itself. virglrenderer
//! abandons the rest of a submit at its first error (`vrend_decode_ctx_submit_cmd`); a renderer
//! that wants that stops at the first `Err`.
//!
//! What is checked is what `vrend_decode.c` checks before it believes a field: lengths, counts
//! against Gallium's limits, and enum ranges it validates. Handles are not looked up (there is
//! no state here) and resource-relative bounds (a box inside a texture, inline data covering its
//! box) are left to the renderer, which knows the resources.
//!
//! Handles: object handles (`CREATE_OBJECT` and everything that names a state object, surface,
//! sampler view, query or streamout target) are guest-chosen numbers in one table per
//! sub-context; 0 means "none" wherever a handle is optional. Resource handles are virtio-gpu
//! resource ids, context-wide and shared by every sub-context; the device only lets a context
//! name resources attached to it.

mod objects;
mod shader;
mod words;

#[cfg(test)]
mod tests;

pub use objects::{
    Blend, BlendTarget, DepthStencilAlpha, Object, Query, Rasterizer, SamplerState, SamplerView,
    ShaderChunk, ShaderPart, StencilFace, StreamOutput, StreamOutputDeclaration, StreamoutTarget,
    Surface, VertexElement,
};
pub use shader::{AssembleError, MAX_SHADER_TEXT_BYTES, Shader, ShaderAssembler, StreamOutputInfo};
pub use words::{Record, Records, Words};

use crate::protocol::{
    HEADER_LENGTH_SHIFT, HEADER_OBJECT_BITS, HEADER_OBJECT_SHIFT, HEADER_OPCODE_BITS,
    MAX_ATOMIC_BUFFERS, MAX_CLIP_PLANES, MAX_COLOR_BUFFERS, MAX_CONSTANT_BUFFERS,
    MAX_RESOURCE_PLANES, MAX_SAMPLER_VIEWS, MAX_SAMPLERS, MAX_SHADER_BUFFERS, MAX_SHADER_IMAGES,
    MAX_STREAMOUT_TARGETS, MAX_VERTEX_ATTRIBS, MAX_VIEWPORTS, ObjectType, Opcode,
    POLYGON_STIPPLE_ROWS, SHADER_TYPE_COUNT, ShaderType, TRANSFER_FROM_HOST, TRANSFER_TO_HOST,
};
use core::fmt;
use core::iter::FusedIterator;
use words::{BitField, Cursor, bit};

const WORD_BYTES: usize = 4;

/// One decoded command. Field names follow Gallium's state structs; values that are Gallium
/// enums (`PIPE_PRIM_*`, `PIPE_FUNC_*` and so on) keep their numbers.
#[derive(Clone, Debug, PartialEq)]
pub enum Command<'a> {
    Nop,
    CreateObject {
        handle: u32,
        object: Object<'a>,
    },
    /// Only blend, rasterizer, depth-stencil-alpha and vertex elements bind this way; shaders
    /// bind with [`Command::BindShader`], the rest through their own `SET_*` commands. Handle 0
    /// unbinds.
    BindObject {
        object_type: ObjectType,
        handle: u32,
    },
    /// virglrenderer destroys by handle alone; the type is what the guest says it is.
    DestroyObject {
        object_type: ObjectType,
        handle: u32,
    },
    SetViewportState {
        start_slot: u32,
        viewports: Records<'a, Viewport>,
    },
    SetFramebufferState {
        /// Surface handle, 0 for none.
        depth_stencil_surface: u32,
        /// Surface handles, 0 for an unused slot.
        color_surfaces: Words<'a>,
    },
    /// Replaces the whole set: buffers past the list are unbound.
    SetVertexBuffers(Records<'a, VertexBuffer>),
    Clear(Clear),
    DrawVbo(DrawInfo),
    /// A small upload carried in the stream itself. `data` is whole dwords: the bytes the
    /// box and strides actually cover may be fewer, and may be more than were sent, so the
    /// renderer must check before it copies. Current Mesa no longer sends this; older guests do.
    ResourceInlineWrite {
        transfer: TransferBox,
        data: &'a [u8],
    },
    SetSamplerViews {
        shader_type: ShaderType,
        start_slot: u32,
        /// Sampler view handles, 0 to unbind a slot.
        views: Words<'a>,
    },
    /// A length-1 command (resource only) leaves index size and offset 0: Mesa sends it with
    /// resource 0 to unbind.
    SetIndexBuffer {
        resource: u32,
        index_size: u32,
        offset: u32,
    },
    /// Constant buffer 0 uploaded inline (Mesa's `virgl_encoder_write_constant_buffer`), as
    /// floats' bits; other indices go through uniform buffers. virglrenderer ignores `index`.
    SetConstantBuffer {
        shader_type: ShaderType,
        index: u32,
        data: Words<'a>,
    },
    SetStencilRef {
        front: u8,
        back: u8,
    },
    SetBlendColor([f32; 4]),
    SetScissorState {
        start_slot: u32,
        scissors: Records<'a, Scissor>,
    },
    Blit(Blit),
    ResourceCopyRegion(CopyRegion),
    BindSamplerStates {
        shader_type: ShaderType,
        start_slot: u32,
        /// Sampler state handles, 0 to unbind a slot.
        states: Words<'a>,
    },
    BeginQuery {
        query: u32,
    },
    EndQuery {
        query: u32,
    },
    /// Write the result into the query's buffer (`virgl_host_query_state`); `wait` asks the
    /// host to block until it is ready rather than leave the state at `WAIT_HOST`.
    GetQueryResult {
        query: u32,
        wait: bool,
    },
    SetPolygonStipple([u32; POLYGON_STIPPLE_ROWS]),
    /// User clip planes, `[a, b, c, d]` each.
    SetClipState([[f32; 4]; MAX_CLIP_PLANES]),
    SetSampleMask(u32),
    SetStreamoutTargets {
        /// Bit per target: append to what it holds rather than start at its offset.
        append_bitmask: u32,
        /// Streamout target handles.
        targets: Words<'a>,
    },
    /// `query` 0 turns conditional rendering off. `mode` is `PIPE_RENDER_COND_*`.
    SetRenderCondition {
        query: u32,
        condition: bool,
        mode: u32,
    },
    SetUniformBuffer {
        shader_type: ShaderType,
        index: u32,
        offset: u32,
        length: u32,
        resource: u32,
    },
    /// Make sub-context `id` current: later object handles, bindings and state are its own.
    /// Mesa gives each Gallium context a sub-context of its own (numbered from 1) and sets it
    /// at the head of every command buffer.
    SetSubContext(u32),
    /// Creating an id that exists does nothing (virglrenderer).
    CreateSubContext(u32),
    /// Sub-context 0 is never destroyed; destroying the current one makes 0 current.
    DestroySubContext(u32),
    BindShader {
        handle: u32,
        shader_type: ShaderType,
    },
    SetTessState {
        outer: [f32; 4],
        inner: [f32; 2],
    },
    SetMinSamples(u32),
    SetShaderBuffers {
        shader_type: ShaderType,
        start_slot: u32,
        buffers: Records<'a, BufferBinding>,
    },
    SetShaderImages {
        shader_type: ShaderType,
        start_slot: u32,
        images: Records<'a, ImageBinding>,
    },
    /// `PIPE_BARRIER_*` bits.
    MemoryBarrier {
        flags: u32,
    },
    LaunchGrid(LaunchGrid),
    /// The framebuffer's size when it has no attachments (`VIRGL_CAP_FB_NO_ATTACH`); Mesa sends
    /// it after every `SET_FRAMEBUFFER_STATE` when the host offers that.
    SetFramebufferStateNoAttach {
        width: u16,
        height: u16,
        layers: u16,
        samples: u8,
    },
    TextureBarrier {
        flags: u32,
    },
    SetAtomicBuffers {
        start_slot: u32,
        buffers: Records<'a, BufferBinding>,
    },
    /// The host's debug flag string, up to its NUL.
    SetDebugFlags(&'a [u8]),
    GetQueryResultQbo(QueryResultQbo),
    /// A transfer between a resource and its guest backing inside the stream. Mesa writes these
    /// only on vtest, into a separate transfer buffer; a virtio-gpu guest uses the
    /// `TRANSFER_*_HOST_3D` control commands instead.
    Transfer3d {
        transfer: TransferBox,
        /// Into the resource's backing.
        data_offset: u32,
        direction: TransferDirection,
    },
    /// Padding: Mesa fills the rest of a transfer buffer with one of these.
    EndTransfers,
    /// A copy between `transfer.resource` and a staging buffer resource, in `direction`
    /// (`ToHost`: staging buffer to resource).
    CopyTransfer3d {
        transfer: TransferBox,
        staging_resource: u32,
        staging_offset: u32,
        synchronized: bool,
        direction: TransferDirection,
    },
    /// `enum vrend_tweak_type`: 0 emulates BGRA on GLES, 1 swizzles BGRA destinations, 2 is a
    /// samples-passed multiplier. Mesa sends them at context creation, as driconf asks, and only
    /// when the host advertises `VIRGL_CAP_APP_TWEAK_SUPPORT`.
    SetTweaks {
        id: u32,
        value: u32,
    },
    ClearTexture {
        resource: u32,
        level: u32,
        region: Box3,
        /// One texel in the resource's format, padded with zeros.
        data: [u32; 4],
    },
    PipeResourceCreate(PipeResourceCreate),
    PipeResourceSetType(ResourceType<'a>),
    /// Write `virgl_memory_info` into `resource`.
    GetMemoryInfo {
        resource: u32,
    },
    /// A debug marker for the host's GL debug output.
    SendStringMarker(&'a [u8]),
    /// Handles indexed by [`ShaderType`]: link these into one program ahead of the draw.
    LinkShader {
        handles: [u32; SHADER_TYPE_COUNT],
    },
    /// A video-codec command, decoded only far enough to skip.
    Video {
        opcode: Opcode,
    },
    ClearSurface(ClearSurface),
    /// Write `virgl_resource_layout` of `resource` into `output`.
    GetPipeResourceLayout {
        output: u32,
        resource: u32,
    },
    /// Write the GBM format modifiers into `resource` (`virgl_gbm_format_modifier`).
    QueryGbmFormatModifier {
        resource: u32,
    },
}

/// `pipe_viewport_state`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Viewport {
    pub scale: [f32; 3],
    pub translate: [f32; 3],
}

impl Record for Viewport {
    const WORDS: usize = 6;

    fn read(cursor: &mut Cursor<'_>) -> Viewport {
        Viewport {
            scale: cursor.floats(),
            translate: cursor.floats(),
        }
    }
}

/// `pipe_scissor_state`: the max corner is exclusive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scissor {
    pub min_x: u16,
    pub min_y: u16,
    pub max_x: u16,
    pub max_y: u16,
}

const LOW_HALF: BitField = BitField::new(0, 16);
const HIGH_HALF: BitField = BitField::new(16, 16);

impl Record for Scissor {
    const WORDS: usize = 2;

    fn read(cursor: &mut Cursor<'_>) -> Scissor {
        let min = cursor.word();
        let max = cursor.word();
        Scissor {
            min_x: LOW_HALF.half(min),
            min_y: HIGH_HALF.half(min),
            max_x: LOW_HALF.half(max),
            max_y: HIGH_HALF.half(max),
        }
    }
}

/// `pipe_vertex_buffer`. The stride comes from the bound vertex elements on Mesa's side
/// (Gallium moved strides there), but the wire still carries it per buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexBuffer {
    pub stride: u32,
    pub offset: u32,
    pub resource: u32,
}

impl Record for VertexBuffer {
    const WORDS: usize = 3;

    fn read(cursor: &mut Cursor<'_>) -> VertexBuffer {
        VertexBuffer {
            stride: cursor.word(),
            offset: cursor.word(),
            resource: cursor.word(),
        }
    }
}

/// A shader storage or atomic counter buffer binding; all zero unbinds the slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferBinding {
    pub offset: u32,
    pub length: u32,
    pub resource: u32,
}

impl Record for BufferBinding {
    const WORDS: usize = 3;

    fn read(cursor: &mut Cursor<'_>) -> BufferBinding {
        BufferBinding {
            offset: cursor.word(),
            length: cursor.word(),
            resource: cursor.word(),
        }
    }
}

/// `pipe_image_view`. Mesa writes the buffer half of its union for every resource, so for a
/// texture the two middle words are the texture half's layers and level, packed as Mesa's
/// `pipe_image_view` lays them out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageBinding {
    pub format: u32,
    /// `PIPE_IMAGE_ACCESS_*`.
    pub access: u32,
    pub layer_or_offset: u32,
    pub level_or_size: u32,
    pub resource: u32,
}

impl Record for ImageBinding {
    const WORDS: usize = 5;

    fn read(cursor: &mut Cursor<'_>) -> ImageBinding {
        ImageBinding {
            format: cursor.word(),
            access: cursor.word(),
            layer_or_offset: cursor.word(),
            level_or_size: cursor.word(),
            resource: cursor.word(),
        }
    }
}

/// `pipe_resource_set_type`'s planes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plane {
    pub stride: u32,
    pub offset: u32,
}

impl Record for Plane {
    const WORDS: usize = 2;

    fn read(cursor: &mut Cursor<'_>) -> Plane {
        Plane {
            stride: cursor.word(),
            offset: cursor.word(),
        }
    }
}

/// `pipe_box`. Gallium's coordinates are signed; a negative one arrives as a huge `u32`, which
/// any bounds check refuses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Box3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl Box3 {
    fn read(cursor: &mut Cursor<'_>) -> Box3 {
        Box3 {
            x: cursor.word(),
            y: cursor.word(),
            z: cursor.word(),
            width: cursor.word(),
            height: cursor.word(),
            depth: cursor.word(),
        }
    }
}

/// `PIPE_CLEAR_*` bits of [`Clear::buffers`]: depth, stencil, then colour buffers 0 to 7.
pub const CLEAR_DEPTH: u32 = 1 << 0;
pub const CLEAR_STENCIL: u32 = 1 << 1;
pub const CLEAR_COLOR0: u32 = 1 << 2;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Clear {
    pub buffers: u32,
    /// The colour's bits: floats, or integers for an integer format.
    pub color: [u32; 4],
    pub depth: f64,
    pub stencil: u32,
}

/// `pipe_draw_info` with its start and count, flattened as `virgl_encoder_draw_vbo` sends it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawInfo {
    pub start: u32,
    pub count: u32,
    /// `PIPE_PRIM_*`.
    pub mode: u32,
    pub indexed: bool,
    pub instance_count: u32,
    pub index_bias: i32,
    pub start_instance: u32,
    pub primitive_restart: bool,
    pub restart_index: u32,
    pub min_index: u32,
    /// `!0` when the guest did not know the bounds.
    pub max_index: u32,
    /// Non-zero: draw as many vertices as stream output wrote, this being the target's size
    /// (`DrawTransformFeedback`).
    pub count_from_stream_output: u32,
    /// Present in the 14- and 20-dword forms: patches, or a non-zero draw id.
    pub tessellation: Option<DrawTessellation>,
    pub indirect: Option<IndirectDraw>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawTessellation {
    pub vertices_per_patch: u32,
    pub draw_id: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndirectDraw {
    pub resource: u32,
    pub offset: u32,
    pub stride: u32,
    pub draw_count: u32,
    pub draw_count_offset: u32,
    /// 0 when the count is `draw_count` itself.
    pub draw_count_resource: u32,
}

/// The first eleven dwords of `RESOURCE_INLINE_WRITE`, `TRANSFER3D` and `COPY_TRANSFER3D`
/// (`VIRGL_RESOURCE_IW_*`). A stride of 0 means the resource's own for that level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferBox {
    pub resource: u32,
    pub level: u32,
    /// `PIPE_MAP_*` flags of the guest's mapping; virglrenderer ignores them.
    pub usage: u32,
    pub stride: u32,
    pub layer_stride: u32,
    pub region: Box3,
}

/// `VIRGL_RESOURCE_IW_*` up to the data.
const TRANSFER_BOX_WORDS: usize = 11;

impl TransferBox {
    fn read(cursor: &mut Cursor<'_>) -> TransferBox {
        TransferBox {
            resource: cursor.word(),
            level: cursor.word(),
            usage: cursor.word(),
            stride: cursor.word(),
            layer_stride: cursor.word(),
            region: Box3::read(cursor),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferDirection {
    ToHost,
    FromHost,
}

/// `pipe_blit_info`. `mask` is `PIPE_MASK_*`, `filter` `PIPE_TEX_FILTER_*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Blit {
    pub mask: u8,
    pub filter: u8,
    pub scissor_enable: bool,
    pub render_condition_enable: bool,
    pub alpha_blend: bool,
    pub scissor: Scissor,
    pub destination: BlitSurface,
    pub source: BlitSurface,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlitSurface {
    pub resource: u32,
    pub level: u32,
    /// May differ from the resource's (a reinterpreting blit).
    pub format: u32,
    pub region: Box3,
}

impl BlitSurface {
    fn read(cursor: &mut Cursor<'_>) -> BlitSurface {
        BlitSurface {
            resource: cursor.word(),
            level: cursor.word(),
            format: cursor.word(),
            region: Box3::read(cursor),
        }
    }
}

// VIRGL_CMD_BLIT_S0_*.
const BLIT_MASK: BitField = BitField::new(0, 8);
const BLIT_FILTER: BitField = BitField::new(8, 2);
const BLIT_SCISSOR_ENABLE: BitField = bit(10);
const BLIT_RENDER_CONDITION_ENABLE: BitField = bit(11);
const BLIT_ALPHA_BLEND: BitField = bit(12);

/// `resource_copy_region`: a raw copy, no format conversion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyRegion {
    pub destination_resource: u32,
    pub destination_level: u32,
    pub destination_x: u32,
    pub destination_y: u32,
    pub destination_z: u32,
    pub source_resource: u32,
    pub source_level: u32,
    pub source_region: Box3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaunchGrid {
    pub block: [u32; 3],
    pub grid: [u32; 3],
    /// 0 for a direct launch.
    pub indirect_resource: u32,
    pub indirect_offset: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryResultQbo {
    pub query: u32,
    /// The query buffer object the result goes into.
    pub resource: u32,
    pub wait: bool,
    /// `PIPE_QUERY_TYPE_*`: the width and signedness written.
    pub result_type: u32,
    pub offset: u32,
    /// Which value of a multi-value query; -1 for availability.
    pub index: i32,
}

/// `VIRGL_CCMD_PIPE_RESOURCE_CREATE`: a resource for a blob (`blob_id`), described the way
/// `RESOURCE_CREATE_3D` describes one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeResourceCreate {
    pub target: u32,
    pub format: u32,
    pub bind: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_size: u32,
    pub last_level: u32,
    pub nr_samples: u32,
    pub flags: u32,
    pub blob_id: u32,
}

/// `VIRGL_CCMD_PIPE_RESOURCE_SET_TYPE`: give a blob resource a format and layout.
#[derive(Clone, Debug, PartialEq)]
pub struct ResourceType<'a> {
    pub resource: u32,
    pub format: u32,
    pub bind: u32,
    pub width: u32,
    pub height: u32,
    pub usage: u32,
    pub modifier: u64,
    pub planes: Records<'a, Plane>,
}

/// `VIRGL_CCMD_CLEAR_SURFACE`: clear a rectangle of one surface (`clear_render_target` or
/// `clear_depth_stencil`). For depth-stencil the colour words hold the depth as an `f64` in
/// the first two and the stencil in the third.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClearSurface {
    pub render_condition_enable: bool,
    /// `PIPE_CLEAR_*` bits of the depth-stencil kinds (3 bits wide); 0 for a colour clear.
    pub buffers: u8,
    pub surface: u32,
    pub color: [u32; 4],
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

const CLEAR_SURFACE_RENDER_CONDITION: BitField = bit(0);
const CLEAR_SURFACE_BUFFERS: BitField = BitField::new(1, 3);

/// Why a command did not decode. `offset` is the byte offset of its header in the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeError {
    pub offset: usize,
    /// The raw opcode byte, which may not be a known [`Opcode`].
    pub opcode: u8,
    /// The header's payload length in dwords.
    pub length: u16,
    pub kind: ErrorKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The payload runs past the end of the stream. Decoding stops here.
    Truncated,
    UnknownOpcode,
    /// A payload length the command cannot have.
    Length,
    /// A field the protocol does not allow this value in.
    Value {
        field: &'static str,
        value: u32,
    },
}

impl DecodeError {
    /// Whether the decoder stopped at this error rather than skip the command.
    pub fn is_fatal(&self) -> bool {
        self.kind == ErrorKind::Truncated
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "virgl command {} ({} dwords) at byte {}: ",
            self.opcode, self.length, self.offset
        )?;
        match self.kind {
            ErrorKind::Truncated => write!(formatter, "runs past the end of the stream"),
            ErrorKind::UnknownOpcode => write!(formatter, "unknown command"),
            ErrorKind::Length => write!(formatter, "wrong length"),
            ErrorKind::Value { field, value } => write!(formatter, "bad {field} {value:#x}"),
        }
    }
}

/// Decodes a `SUBMIT_3D` stream, borrowing it. See the module documentation for what happens
/// to malformed commands.
#[derive(Clone, Debug)]
pub struct Decoder<'a> {
    stream: &'a [u8],
    /// Byte offset of the next header.
    position: usize,
    finished: bool,
}

impl<'a> Decoder<'a> {
    /// The stream as the guest wrote it: little-endian dwords. A trailing partial dword is
    /// ignored.
    pub fn new(stream: &'a [u8]) -> Decoder<'a> {
        Decoder {
            stream: Words::new(stream).as_bytes(),
            position: 0,
            finished: false,
        }
    }

    /// The byte offset of the next command's header.
    pub fn position(&self) -> usize {
        self.position
    }
}

impl<'a> Iterator for Decoder<'a> {
    type Item = Result<Command<'a>, DecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished || self.position >= self.stream.len() {
            return None;
        }
        let offset = self.position;
        let header = Words::new(&self.stream[offset..]).get(0)?;
        let opcode = (header & HEADER_OPCODE_BITS) as u8;
        let object = ((header >> HEADER_OBJECT_SHIFT) & HEADER_OBJECT_BITS) as u8;
        let length = (header >> HEADER_LENGTH_SHIFT) as u16;
        let error = |kind| DecodeError {
            offset,
            opcode,
            length,
            kind,
        };
        let payload_start = offset + WORD_BYTES;
        let payload_end = payload_start + usize::from(length) * WORD_BYTES;
        if payload_end > self.stream.len() {
            self.finished = true;
            return Some(Err(error(ErrorKind::Truncated)));
        }
        self.position = payload_end;
        let payload = Words::new(&self.stream[payload_start..payload_end]);
        let Some(opcode_kind) = Opcode::from_u8(opcode) else {
            return Some(Err(error(ErrorKind::UnknownOpcode)));
        };
        Some(decode_command(opcode_kind, object, payload).map_err(error))
    }
}

impl FusedIterator for Decoder<'_> {}

fn exact(payload: Words<'_>, words: usize) -> Result<(), ErrorKind> {
    if payload.len() == words {
        Ok(())
    } else {
        Err(ErrorKind::Length)
    }
}

fn at_least(payload: Words<'_>, words: usize) -> Result<(), ErrorKind> {
    if payload.len() >= words {
        Ok(())
    } else {
        Err(ErrorKind::Length)
    }
}

fn shader_type(value: u32) -> Result<ShaderType, ErrorKind> {
    ShaderType::from_u32(value).ok_or(ErrorKind::Value {
        field: "shader type",
        value,
    })
}

fn object_type(value: u8) -> Result<ObjectType, ErrorKind> {
    ObjectType::from_u8(value).ok_or(ErrorKind::Value {
        field: "object type",
        value: u32::from(value),
    })
}

/// `count` slots from `start_slot` fit in `limit`, without overflow.
fn check_slots(start_slot: u32, count: usize, limit: usize) -> Result<(), ErrorKind> {
    if count > limit {
        return Err(ErrorKind::Length);
    }
    if start_slot as usize > limit - count {
        return Err(ErrorKind::Value {
            field: "start slot",
            value: start_slot,
        });
    }
    Ok(())
}

/// A payload of `leading` words then whole records of `record_words`: how many records.
fn record_count(
    payload: Words<'_>,
    leading: usize,
    record_words: usize,
) -> Result<usize, ErrorKind> {
    let rest = payload
        .len()
        .checked_sub(leading)
        .ok_or(ErrorKind::Length)?;
    if !rest.is_multiple_of(record_words) {
        return Err(ErrorKind::Length);
    }
    Ok(rest / record_words)
}

// DRAW_VBO's three sizes (`VIRGL_DRAW_VBO_SIZE`, `_TESS`, `_INDIRECT`).
const DRAW_WORDS: usize = 12;
const DRAW_TESS_WORDS: usize = 14;
const DRAW_INDIRECT_WORDS: usize = 20;

/// `VIRGL_COPY_TRANSFER3D_FLAGS_*`.
const COPY_TRANSFER_SYNCHRONIZED: BitField = bit(0);
const COPY_TRANSFER_READ_FROM_HOST: BitField = bit(1);

// SET_FRAMEBUFFER_STATE_NO_ATTACH's packing.
const NO_ATTACH_LAYERS: BitField = BitField::new(0, 16);
const NO_ATTACH_SAMPLES: BitField = BitField::new(16, 8);

const STENCIL_REF_FRONT: BitField = BitField::new(0, 8);
const STENCIL_REF_BACK: BitField = BitField::new(8, 8);

/// `VIRGL_PIPE_RES_SET_TYPE_SIZE(0)`: resource, format, bind, width, height, usage, modifier
/// (two words); planes follow.
const SET_TYPE_FIXED_WORDS: usize = 8;

fn decode_command(
    opcode: Opcode,
    object: u8,
    payload: Words<'_>,
) -> Result<Command<'_>, ErrorKind> {
    let mut cursor = Cursor::new(payload);
    let cursor = &mut cursor;
    let length = payload.len();
    Ok(match opcode {
        Opcode::Nop => Command::Nop,
        Opcode::CreateObject => {
            at_least(payload, 1)?;
            let object_type = object_type(object)?;
            let handle = cursor.word();
            if handle == 0 {
                return Err(ErrorKind::Value {
                    field: "object handle",
                    value: handle,
                });
            }
            Command::CreateObject {
                handle,
                object: objects::decode_object(object_type, cursor, length)?,
            }
        }
        Opcode::BindObject => {
            exact(payload, 1)?;
            let object_type = object_type(object)?;
            match object_type {
                ObjectType::Blend
                | ObjectType::Rasterizer
                | ObjectType::DepthStencilAlpha
                | ObjectType::VertexElements => {}
                _ => {
                    return Err(ErrorKind::Value {
                        field: "bound object type",
                        value: u32::from(object),
                    });
                }
            }
            Command::BindObject {
                object_type,
                handle: cursor.word(),
            }
        }
        Opcode::DestroyObject => {
            exact(payload, 1)?;
            Command::DestroyObject {
                object_type: object_type(object)?,
                handle: cursor.word(),
            }
        }
        Opcode::SetViewportState => {
            let count = record_count(payload, 1, Viewport::WORDS)?;
            let start_slot = cursor.word();
            check_slots(start_slot, count, MAX_VIEWPORTS)?;
            Command::SetViewportState {
                start_slot,
                viewports: Records::new(cursor.rest()),
            }
        }
        Opcode::SetFramebufferState => {
            at_least(payload, 2)?;
            let color_count = cursor.word();
            if color_count as usize > MAX_COLOR_BUFFERS || length != 2 + color_count as usize {
                return Err(ErrorKind::Length);
            }
            Command::SetFramebufferState {
                depth_stencil_surface: cursor.word(),
                color_surfaces: cursor.rest(),
            }
        }
        Opcode::SetVertexBuffers => {
            let count = record_count(payload, 0, VertexBuffer::WORDS)?;
            if count > MAX_VERTEX_ATTRIBS {
                return Err(ErrorKind::Length);
            }
            Command::SetVertexBuffers(Records::new(payload))
        }
        Opcode::Clear => {
            const CLEAR_WORDS: usize = 8;
            exact(payload, CLEAR_WORDS)?;
            Command::Clear(Clear {
                buffers: cursor.word(),
                color: cursor.words(),
                depth: f64::from_bits(cursor.qword()),
                stencil: cursor.word(),
            })
        }
        Opcode::DrawVbo => {
            if ![DRAW_WORDS, DRAW_TESS_WORDS, DRAW_INDIRECT_WORDS].contains(&length) {
                return Err(ErrorKind::Length);
            }
            let mut draw = DrawInfo {
                start: cursor.word(),
                count: cursor.word(),
                mode: cursor.word(),
                indexed: cursor.flag(),
                instance_count: cursor.word(),
                index_bias: cursor.word() as i32,
                start_instance: cursor.word(),
                primitive_restart: cursor.flag(),
                restart_index: cursor.word(),
                min_index: cursor.word(),
                max_index: cursor.word(),
                count_from_stream_output: cursor.word(),
                tessellation: None,
                indirect: None,
            };
            if length >= DRAW_TESS_WORDS {
                draw.tessellation = Some(DrawTessellation {
                    vertices_per_patch: cursor.word(),
                    draw_id: cursor.word(),
                });
            }
            if length == DRAW_INDIRECT_WORDS {
                draw.indirect = Some(IndirectDraw {
                    resource: cursor.word(),
                    offset: cursor.word(),
                    stride: cursor.word(),
                    draw_count: cursor.word(),
                    draw_count_offset: cursor.word(),
                    draw_count_resource: cursor.word(),
                });
            }
            Command::DrawVbo(draw)
        }
        Opcode::ResourceInlineWrite => {
            // virglrenderer wants at least one dword of data.
            at_least(payload, TRANSFER_BOX_WORDS + 1)?;
            Command::ResourceInlineWrite {
                transfer: TransferBox::read(cursor),
                data: cursor.rest().as_bytes(),
            }
        }
        Opcode::SetSamplerViews => {
            at_least(payload, 2)?;
            let shader_type = shader_type(cursor.word())?;
            let start_slot = cursor.word();
            check_slots(start_slot, length - 2, MAX_SAMPLER_VIEWS)?;
            Command::SetSamplerViews {
                shader_type,
                start_slot,
                views: cursor.rest(),
            }
        }
        Opcode::SetIndexBuffer => {
            if length != 1 && length != 3 {
                return Err(ErrorKind::Length);
            }
            Command::SetIndexBuffer {
                resource: cursor.word(),
                index_size: cursor.word(),
                offset: cursor.word(),
            }
        }
        Opcode::SetConstantBuffer => {
            at_least(payload, 2)?;
            Command::SetConstantBuffer {
                shader_type: shader_type(cursor.word())?,
                index: cursor.word(),
                data: cursor.rest(),
            }
        }
        Opcode::SetStencilRef => {
            exact(payload, 1)?;
            let packed = cursor.word();
            Command::SetStencilRef {
                front: STENCIL_REF_FRONT.byte(packed),
                back: STENCIL_REF_BACK.byte(packed),
            }
        }
        Opcode::SetBlendColor => {
            exact(payload, 4)?;
            Command::SetBlendColor(cursor.floats())
        }
        Opcode::SetScissorState => {
            let count = record_count(payload, 1, Scissor::WORDS)?;
            let start_slot = cursor.word();
            // virglrenderer refuses a start slot past the last even for an empty list.
            if start_slot as usize >= MAX_VIEWPORTS {
                return Err(ErrorKind::Value {
                    field: "start slot",
                    value: start_slot,
                });
            }
            check_slots(start_slot, count, MAX_VIEWPORTS)?;
            Command::SetScissorState {
                start_slot,
                scissors: Records::new(cursor.rest()),
            }
        }
        Opcode::Blit => {
            const BLIT_WORDS: usize = 21;
            exact(payload, BLIT_WORDS)?;
            let s0 = cursor.word();
            let scissor = Scissor::read(cursor);
            Command::Blit(Blit {
                mask: BLIT_MASK.byte(s0),
                filter: BLIT_FILTER.byte(s0),
                scissor_enable: BLIT_SCISSOR_ENABLE.flag(s0),
                render_condition_enable: BLIT_RENDER_CONDITION_ENABLE.flag(s0),
                alpha_blend: BLIT_ALPHA_BLEND.flag(s0),
                scissor,
                destination: BlitSurface::read(cursor),
                source: BlitSurface::read(cursor),
            })
        }
        Opcode::ResourceCopyRegion => {
            const COPY_REGION_WORDS: usize = 13;
            exact(payload, COPY_REGION_WORDS)?;
            Command::ResourceCopyRegion(CopyRegion {
                destination_resource: cursor.word(),
                destination_level: cursor.word(),
                destination_x: cursor.word(),
                destination_y: cursor.word(),
                destination_z: cursor.word(),
                source_resource: cursor.word(),
                source_level: cursor.word(),
                source_region: Box3::read(cursor),
            })
        }
        Opcode::BindSamplerStates => {
            at_least(payload, 2)?;
            let shader_type = shader_type(cursor.word())?;
            let start_slot = cursor.word();
            check_slots(start_slot, length - 2, MAX_SAMPLERS)?;
            Command::BindSamplerStates {
                shader_type,
                start_slot,
                states: cursor.rest(),
            }
        }
        Opcode::BeginQuery => {
            exact(payload, 1)?;
            Command::BeginQuery {
                query: cursor.word(),
            }
        }
        Opcode::EndQuery => {
            exact(payload, 1)?;
            Command::EndQuery {
                query: cursor.word(),
            }
        }
        Opcode::GetQueryResult => {
            exact(payload, 2)?;
            Command::GetQueryResult {
                query: cursor.word(),
                wait: cursor.flag(),
            }
        }
        Opcode::SetPolygonStipple => {
            exact(payload, POLYGON_STIPPLE_ROWS)?;
            Command::SetPolygonStipple(cursor.words())
        }
        Opcode::SetClipState => {
            exact(payload, MAX_CLIP_PLANES * 4)?;
            Command::SetClipState(core::array::from_fn(|_| cursor.floats()))
        }
        Opcode::SetSampleMask => {
            exact(payload, 1)?;
            Command::SetSampleMask(cursor.word())
        }
        Opcode::SetStreamoutTargets => {
            at_least(payload, 1)?;
            if length - 1 > MAX_STREAMOUT_TARGETS {
                return Err(ErrorKind::Length);
            }
            Command::SetStreamoutTargets {
                append_bitmask: cursor.word(),
                targets: cursor.rest(),
            }
        }
        Opcode::SetRenderCondition => {
            exact(payload, 3)?;
            let query = cursor.word();
            // virglrenderer takes only the low bit.
            let condition = cursor.word() & 1 != 0;
            Command::SetRenderCondition {
                query,
                condition,
                mode: cursor.word(),
            }
        }
        Opcode::SetUniformBuffer => {
            exact(payload, 5)?;
            let shader_type = shader_type(cursor.word())?;
            let index = cursor.word();
            if index as usize >= MAX_CONSTANT_BUFFERS {
                return Err(ErrorKind::Value {
                    field: "uniform buffer index",
                    value: index,
                });
            }
            Command::SetUniformBuffer {
                shader_type,
                index,
                offset: cursor.word(),
                length: cursor.word(),
                resource: cursor.word(),
            }
        }
        Opcode::SetSubContext => {
            exact(payload, 1)?;
            Command::SetSubContext(cursor.word())
        }
        Opcode::CreateSubContext => {
            exact(payload, 1)?;
            Command::CreateSubContext(cursor.word())
        }
        Opcode::DestroySubContext => {
            exact(payload, 1)?;
            Command::DestroySubContext(cursor.word())
        }
        Opcode::BindShader => {
            exact(payload, 2)?;
            let handle = cursor.word();
            Command::BindShader {
                handle,
                shader_type: shader_type(cursor.word())?,
            }
        }
        Opcode::SetTessState => {
            exact(payload, 6)?;
            Command::SetTessState {
                outer: cursor.floats(),
                inner: cursor.floats(),
            }
        }
        Opcode::SetMinSamples => {
            exact(payload, 1)?;
            Command::SetMinSamples(cursor.word())
        }
        Opcode::SetShaderBuffers => {
            let count = record_count(payload, 2, BufferBinding::WORDS)?;
            let shader_type = shader_type(cursor.word())?;
            let start_slot = cursor.word();
            if count > 0 {
                check_slots(start_slot, count, MAX_SHADER_BUFFERS)?;
            }
            Command::SetShaderBuffers {
                shader_type,
                start_slot,
                buffers: Records::new(cursor.rest()),
            }
        }
        Opcode::SetShaderImages => {
            let count = record_count(payload, 2, ImageBinding::WORDS)?;
            let shader_type = shader_type(cursor.word())?;
            let start_slot = cursor.word();
            if count > 0 {
                check_slots(start_slot, count, MAX_SHADER_IMAGES)?;
            }
            Command::SetShaderImages {
                shader_type,
                start_slot,
                images: Records::new(cursor.rest()),
            }
        }
        Opcode::MemoryBarrier => {
            exact(payload, 1)?;
            Command::MemoryBarrier {
                flags: cursor.word(),
            }
        }
        Opcode::LaunchGrid => {
            const LAUNCH_GRID_WORDS: usize = 8;
            exact(payload, LAUNCH_GRID_WORDS)?;
            Command::LaunchGrid(LaunchGrid {
                block: cursor.words(),
                grid: cursor.words(),
                indirect_resource: cursor.word(),
                indirect_offset: cursor.word(),
            })
        }
        Opcode::SetFramebufferStateNoAttach => {
            exact(payload, 2)?;
            let size = cursor.word();
            let layers_and_samples = cursor.word();
            Command::SetFramebufferStateNoAttach {
                width: LOW_HALF.half(size),
                height: HIGH_HALF.half(size),
                layers: NO_ATTACH_LAYERS.half(layers_and_samples),
                samples: NO_ATTACH_SAMPLES.byte(layers_and_samples),
            }
        }
        Opcode::TextureBarrier => {
            exact(payload, 1)?;
            Command::TextureBarrier {
                flags: cursor.word(),
            }
        }
        Opcode::SetAtomicBuffers => {
            let count = record_count(payload, 1, BufferBinding::WORDS)?;
            let start_slot = cursor.word();
            if count > 0 {
                check_slots(start_slot, count, MAX_ATOMIC_BUFFERS)?;
            }
            Command::SetAtomicBuffers {
                start_slot,
                buffers: Records::new(cursor.rest()),
            }
        }
        Opcode::SetDebugFlags => {
            // virglrenderer wants two dwords, but Mesa sends a flag string of three bytes or
            // fewer in one, so one is accepted here.
            at_least(payload, 1)?;
            Command::SetDebugFlags(up_to_nul(payload.as_bytes()))
        }
        Opcode::GetQueryResultQbo => {
            exact(payload, 6)?;
            Command::GetQueryResultQbo(QueryResultQbo {
                query: cursor.word(),
                resource: cursor.word(),
                wait: cursor.flag(),
                result_type: cursor.word(),
                offset: cursor.word(),
                index: cursor.word() as i32,
            })
        }
        Opcode::Transfer3d => {
            const TRANSFER3D_WORDS: usize = TRANSFER_BOX_WORDS + 2;
            at_least(payload, TRANSFER3D_WORDS)?;
            let transfer = TransferBox::read(cursor);
            let data_offset = cursor.word();
            let direction = match cursor.word() {
                TRANSFER_TO_HOST => TransferDirection::ToHost,
                TRANSFER_FROM_HOST => TransferDirection::FromHost,
                other => {
                    return Err(ErrorKind::Value {
                        field: "transfer direction",
                        value: other,
                    });
                }
            };
            Command::Transfer3d {
                transfer,
                data_offset,
                direction,
            }
        }
        Opcode::EndTransfers => Command::EndTransfers,
        Opcode::CopyTransfer3d => {
            const COPY_TRANSFER3D_WORDS: usize = TRANSFER_BOX_WORDS + 3;
            exact(payload, COPY_TRANSFER3D_WORDS)?;
            let transfer = TransferBox::read(cursor);
            let staging_resource = cursor.word();
            let staging_offset = cursor.word();
            let flags = cursor.word();
            Command::CopyTransfer3d {
                transfer,
                staging_resource,
                staging_offset,
                synchronized: COPY_TRANSFER_SYNCHRONIZED.flag(flags),
                direction: if COPY_TRANSFER_READ_FROM_HOST.flag(flags) {
                    TransferDirection::FromHost
                } else {
                    TransferDirection::ToHost
                },
            }
        }
        Opcode::SetTweaks => {
            at_least(payload, 2)?;
            Command::SetTweaks {
                id: cursor.word(),
                value: cursor.word(),
            }
        }
        Opcode::ClearTexture => {
            const CLEAR_TEXTURE_WORDS: usize = 12;
            exact(payload, CLEAR_TEXTURE_WORDS)?;
            Command::ClearTexture {
                resource: cursor.word(),
                level: cursor.word(),
                region: Box3::read(cursor),
                data: cursor.words(),
            }
        }
        Opcode::PipeResourceCreate => {
            const PIPE_RESOURCE_CREATE_WORDS: usize = 11;
            exact(payload, PIPE_RESOURCE_CREATE_WORDS)?;
            Command::PipeResourceCreate(PipeResourceCreate {
                target: cursor.word(),
                format: cursor.word(),
                bind: cursor.word(),
                width: cursor.word(),
                height: cursor.word(),
                depth: cursor.word(),
                array_size: cursor.word(),
                last_level: cursor.word(),
                nr_samples: cursor.word(),
                flags: cursor.word(),
                blob_id: cursor.word(),
            })
        }
        Opcode::PipeResourceSetType => {
            let planes = record_count(payload, SET_TYPE_FIXED_WORDS, Plane::WORDS)?;
            if planes == 0 || planes > MAX_RESOURCE_PLANES {
                return Err(ErrorKind::Length);
            }
            Command::PipeResourceSetType(ResourceType {
                resource: cursor.word(),
                format: cursor.word(),
                bind: cursor.word(),
                width: cursor.word(),
                height: cursor.word(),
                usage: cursor.word(),
                modifier: cursor.qword(),
                planes: Records::new(cursor.rest()),
            })
        }
        Opcode::GetMemoryInfo => {
            exact(payload, 1)?;
            Command::GetMemoryInfo {
                resource: cursor.word(),
            }
        }
        Opcode::SendStringMarker => {
            at_least(payload, 2)?;
            let string_length = cursor.word();
            let bytes = cursor.rest().as_bytes();
            let string = bytes
                .get(..string_length as usize)
                .ok_or(ErrorKind::Value {
                    field: "string length",
                    value: string_length,
                })?;
            Command::SendStringMarker(string)
        }
        Opcode::LinkShader => {
            exact(payload, SHADER_TYPE_COUNT)?;
            Command::LinkShader {
                handles: cursor.words(),
            }
        }
        Opcode::CreateVideoCodec
        | Opcode::DestroyVideoCodec
        | Opcode::CreateVideoBuffer
        | Opcode::DestroyVideoBuffer
        | Opcode::BeginFrame
        | Opcode::DecodeMacroblock
        | Opcode::DecodeBitstream
        | Opcode::EncodeBitstream
        | Opcode::EndFrame => Command::Video { opcode },
        Opcode::ClearSurface => {
            const CLEAR_SURFACE_WORDS: usize = 10;
            exact(payload, CLEAR_SURFACE_WORDS)?;
            let s0 = cursor.word();
            Command::ClearSurface(ClearSurface {
                render_condition_enable: CLEAR_SURFACE_RENDER_CONDITION.flag(s0),
                buffers: CLEAR_SURFACE_BUFFERS.byte(s0),
                surface: cursor.word(),
                color: cursor.words(),
                x: cursor.word(),
                y: cursor.word(),
                width: cursor.word(),
                height: cursor.word(),
            })
        }
        Opcode::GetPipeResourceLayout => {
            at_least(payload, 2)?;
            Command::GetPipeResourceLayout {
                output: cursor.word(),
                resource: cursor.word(),
            }
        }
        Opcode::QueryGbmFormatModifier => {
            at_least(payload, 1)?;
            Command::QueryGbmFormatModifier {
                resource: cursor.word(),
            }
        }
    })
}

/// The bytes before the first NUL, or all of them.
fn up_to_nul(bytes: &[u8]) -> &[u8] {
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    &bytes[..end]
}
