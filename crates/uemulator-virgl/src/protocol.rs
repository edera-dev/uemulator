//! The numbers of the virgl command stream: command opcodes (`enum virgl_context_cmd`), object
//! types (`enum virgl_object_type`), shader stages, and the limits virglrenderer checks counts
//! against. From virglrenderer's `src/virgl_protocol.h` and its copy of Gallium's
//! `pipe/p_defines.h` and `pipe/p_state.h`; Mesa's `virgl_encode.c` is the writer.
//!
//! The opcode list is append-only on both sides, so a number never changes meaning. Mesa only
//! sends a newer command when the capset advertises the matching `VIRGL_CAP_*` bit.

/// The command header is one dword: opcode in bits 0-7, object type in 8-15, the payload's
/// length in dwords (header excluded) in 16-31 (`VIRGL_CMD0`).
pub const HEADER_OPCODE_BITS: u32 = 0xff;
pub const HEADER_OBJECT_SHIFT: u32 = 8;
pub const HEADER_OBJECT_BITS: u32 = 0xff;
pub const HEADER_LENGTH_SHIFT: u32 = 16;

/// `enum virgl_context_cmd`. The nine video-codec commands sit in the middle of the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Opcode {
    Nop = 0,
    CreateObject = 1,
    BindObject = 2,
    DestroyObject = 3,
    SetViewportState = 4,
    SetFramebufferState = 5,
    SetVertexBuffers = 6,
    Clear = 7,
    DrawVbo = 8,
    ResourceInlineWrite = 9,
    SetSamplerViews = 10,
    SetIndexBuffer = 11,
    SetConstantBuffer = 12,
    SetStencilRef = 13,
    SetBlendColor = 14,
    SetScissorState = 15,
    Blit = 16,
    ResourceCopyRegion = 17,
    BindSamplerStates = 18,
    BeginQuery = 19,
    EndQuery = 20,
    GetQueryResult = 21,
    SetPolygonStipple = 22,
    SetClipState = 23,
    SetSampleMask = 24,
    SetStreamoutTargets = 25,
    SetRenderCondition = 26,
    SetUniformBuffer = 27,
    SetSubContext = 28,
    CreateSubContext = 29,
    DestroySubContext = 30,
    BindShader = 31,
    SetTessState = 32,
    SetMinSamples = 33,
    SetShaderBuffers = 34,
    SetShaderImages = 35,
    MemoryBarrier = 36,
    LaunchGrid = 37,
    SetFramebufferStateNoAttach = 38,
    TextureBarrier = 39,
    SetAtomicBuffers = 40,
    SetDebugFlags = 41,
    GetQueryResultQbo = 42,
    Transfer3d = 43,
    EndTransfers = 44,
    CopyTransfer3d = 45,
    SetTweaks = 46,
    ClearTexture = 47,
    PipeResourceCreate = 48,
    PipeResourceSetType = 49,
    GetMemoryInfo = 50,
    SendStringMarker = 51,
    LinkShader = 52,
    CreateVideoCodec = 53,
    DestroyVideoCodec = 54,
    CreateVideoBuffer = 55,
    DestroyVideoBuffer = 56,
    BeginFrame = 57,
    DecodeMacroblock = 58,
    DecodeBitstream = 59,
    EncodeBitstream = 60,
    EndFrame = 61,
    ClearSurface = 62,
    GetPipeResourceLayout = 63,
    QueryGbmFormatModifier = 64,
}

impl Opcode {
    const ALL: [Opcode; 65] = [
        Opcode::Nop,
        Opcode::CreateObject,
        Opcode::BindObject,
        Opcode::DestroyObject,
        Opcode::SetViewportState,
        Opcode::SetFramebufferState,
        Opcode::SetVertexBuffers,
        Opcode::Clear,
        Opcode::DrawVbo,
        Opcode::ResourceInlineWrite,
        Opcode::SetSamplerViews,
        Opcode::SetIndexBuffer,
        Opcode::SetConstantBuffer,
        Opcode::SetStencilRef,
        Opcode::SetBlendColor,
        Opcode::SetScissorState,
        Opcode::Blit,
        Opcode::ResourceCopyRegion,
        Opcode::BindSamplerStates,
        Opcode::BeginQuery,
        Opcode::EndQuery,
        Opcode::GetQueryResult,
        Opcode::SetPolygonStipple,
        Opcode::SetClipState,
        Opcode::SetSampleMask,
        Opcode::SetStreamoutTargets,
        Opcode::SetRenderCondition,
        Opcode::SetUniformBuffer,
        Opcode::SetSubContext,
        Opcode::CreateSubContext,
        Opcode::DestroySubContext,
        Opcode::BindShader,
        Opcode::SetTessState,
        Opcode::SetMinSamples,
        Opcode::SetShaderBuffers,
        Opcode::SetShaderImages,
        Opcode::MemoryBarrier,
        Opcode::LaunchGrid,
        Opcode::SetFramebufferStateNoAttach,
        Opcode::TextureBarrier,
        Opcode::SetAtomicBuffers,
        Opcode::SetDebugFlags,
        Opcode::GetQueryResultQbo,
        Opcode::Transfer3d,
        Opcode::EndTransfers,
        Opcode::CopyTransfer3d,
        Opcode::SetTweaks,
        Opcode::ClearTexture,
        Opcode::PipeResourceCreate,
        Opcode::PipeResourceSetType,
        Opcode::GetMemoryInfo,
        Opcode::SendStringMarker,
        Opcode::LinkShader,
        Opcode::CreateVideoCodec,
        Opcode::DestroyVideoCodec,
        Opcode::CreateVideoBuffer,
        Opcode::DestroyVideoBuffer,
        Opcode::BeginFrame,
        Opcode::DecodeMacroblock,
        Opcode::DecodeBitstream,
        Opcode::EncodeBitstream,
        Opcode::EndFrame,
        Opcode::ClearSurface,
        Opcode::GetPipeResourceLayout,
        Opcode::QueryGbmFormatModifier,
    ];

    pub fn from_u8(value: u8) -> Option<Opcode> {
        Opcode::ALL.get(usize::from(value)).copied()
    }

    /// The video-codec commands, which a GLES host never offers (`VIRGL_CAP_V2_VIDEO_MEMORY`
    /// and the video capset are what would make Mesa send them).
    pub fn is_video(self) -> bool {
        (Opcode::CreateVideoCodec as u8..=Opcode::EndFrame as u8).contains(&(self as u8))
    }
}

/// `enum virgl_object_type`, the header's middle byte for the object commands. 0 is
/// `VIRGL_OBJECT_NULL`, never valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ObjectType {
    Blend = 1,
    Rasterizer = 2,
    DepthStencilAlpha = 3,
    Shader = 4,
    VertexElements = 5,
    SamplerView = 6,
    SamplerState = 7,
    Surface = 8,
    Query = 9,
    StreamoutTarget = 10,
    MsaaSurface = 11,
}

impl ObjectType {
    pub fn from_u8(value: u8) -> Option<ObjectType> {
        Some(match value {
            1 => ObjectType::Blend,
            2 => ObjectType::Rasterizer,
            3 => ObjectType::DepthStencilAlpha,
            4 => ObjectType::Shader,
            5 => ObjectType::VertexElements,
            6 => ObjectType::SamplerView,
            7 => ObjectType::SamplerState,
            8 => ObjectType::Surface,
            9 => ObjectType::Query,
            10 => ObjectType::StreamoutTarget,
            11 => ObjectType::MsaaSurface,
            _ => return None,
        })
    }
}

/// `enum pipe_shader_type`. Mesa converts its own stage numbers to these
/// (`virgl_shader_stage_convert`), so the wire always carries Gallium's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShaderType {
    Vertex = 0,
    Fragment = 1,
    Geometry = 2,
    TessControl = 3,
    TessEvaluation = 4,
    Compute = 5,
}

/// `PIPE_SHADER_TYPES`.
pub const SHADER_TYPE_COUNT: usize = 6;

impl ShaderType {
    pub fn from_u32(value: u32) -> Option<ShaderType> {
        Some(match value {
            0 => ShaderType::Vertex,
            1 => ShaderType::Fragment,
            2 => ShaderType::Geometry,
            3 => ShaderType::TessControl,
            4 => ShaderType::TessEvaluation,
            5 => ShaderType::Compute,
            _ => return None,
        })
    }
}

// Gallium's limits (`pipe/p_state.h`), which bound every count the decoder accepts.
pub const MAX_COLOR_BUFFERS: usize = 8;
pub const MAX_CLIP_PLANES: usize = 8;
pub const MAX_VIEWPORTS: usize = 16;
pub const MAX_VERTEX_ATTRIBS: usize = 32;
pub const MAX_SAMPLERS: usize = 32;
pub const MAX_SAMPLER_VIEWS: usize = 128;
pub const MAX_CONSTANT_BUFFERS: usize = 32;
pub const MAX_SHADER_BUFFERS: usize = 32;
pub const MAX_SHADER_IMAGES: usize = 32;
pub const MAX_ATOMIC_BUFFERS: usize = 32;
pub const MAX_STREAM_OUTPUTS: usize = 64;
/// `PIPE_MAX_SO_BUFFERS`: the strides a shader's stream-output info carries.
pub const MAX_STREAMOUT_BUFFERS: usize = 4;
/// virglrenderer's own bound for `SET_STREAMOUT_TARGETS` (a 16-entry array in
/// `vrend_decode_set_streamout_targets`); Mesa never sends more than `MAX_STREAMOUT_BUFFERS`.
pub const MAX_STREAMOUT_TARGETS: usize = 16;
/// `VIRGL_GBM_MAX_PLANES`, for `PIPE_RESOURCE_SET_TYPE`.
pub const MAX_RESOURCE_PLANES: usize = 4;
/// `PIPE_MAX_TEXTURE_TYPES`: `PIPE_BUFFER` (0) to `PIPE_TEXTURE_CUBE_ARRAY` (8).
pub const TEXTURE_TARGET_COUNT: u32 = 9;
/// `PIPE_TEX_MIPFILTER_NONE`, the largest valid mip filter (after `NEAREST` and `LINEAR`).
pub const MIPFILTER_NONE: u32 = 2;
/// Rows of `pipe_poly_stipple`, one dword each.
pub const POLYGON_STIPPLE_ROWS: usize = 32;

/// `VIRGL_TRANSFER_TO_HOST` and `VIRGL_TRANSFER_FROM_HOST`, the direction word of `TRANSFER3D`.
pub const TRANSFER_TO_HOST: u32 = 1;
pub const TRANSFER_FROM_HOST: u32 = 2;
