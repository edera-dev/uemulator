//! The eleven object kinds `CREATE_OBJECT` makes, each decoded from its payload (the handle
//! already taken off the front). Layouts are Mesa's `virgl_encode.c` writers; the length and
//! range checks are the ones `vrend_decode.c` makes before it believes a field.

use super::ErrorKind;
use super::words::{BitField, Cursor, Record, Records, bit};
use crate::formats::FORMAT_COUNT;
use crate::protocol::{
    MAX_COLOR_BUFFERS, MAX_STREAM_OUTPUTS, MAX_STREAMOUT_BUFFERS, MAX_VERTEX_ATTRIBS,
    MIPFILTER_NONE, ObjectType, ShaderType, TEXTURE_TARGET_COUNT,
};

/// What `CREATE_OBJECT` creates. Handles live in one table per sub-context shared by every type
/// (virglrenderer's `object_hash`), and a lookup also checks the type.
#[derive(Clone, Debug, PartialEq)]
pub enum Object<'a> {
    Blend(Blend),
    Rasterizer(Rasterizer),
    DepthStencilAlpha(DepthStencilAlpha),
    Shader(ShaderChunk<'a>),
    VertexElements(Records<'a, VertexElement>),
    SamplerView(SamplerView),
    SamplerState(SamplerState),
    Surface(Surface),
    Query(Query),
    StreamoutTarget(StreamoutTarget),
    /// A surface rendered with implicit multisampling (`EXT_multisample_render_to_texture`),
    /// offered only with `VIRGL_CAP_V2_IMPLICIT_MSAA`.
    MsaaSurface {
        surface: Surface,
        sample_count: u32,
    },
}

impl Object<'_> {
    pub fn object_type(&self) -> ObjectType {
        match self {
            Object::Blend(_) => ObjectType::Blend,
            Object::Rasterizer(_) => ObjectType::Rasterizer,
            Object::DepthStencilAlpha(_) => ObjectType::DepthStencilAlpha,
            Object::Shader(_) => ObjectType::Shader,
            Object::VertexElements(_) => ObjectType::VertexElements,
            Object::SamplerView(_) => ObjectType::SamplerView,
            Object::SamplerState(_) => ObjectType::SamplerState,
            Object::Surface(_) => ObjectType::Surface,
            Object::Query(_) => ObjectType::Query,
            Object::StreamoutTarget(_) => ObjectType::StreamoutTarget,
            Object::MsaaSurface { .. } => ObjectType::MsaaSurface,
        }
    }
}

/// `pipe_blend_state`. Enum-valued fields keep Gallium's numbers (`PIPE_BLEND_*`,
/// `PIPE_BLENDFACTOR_*`, `PIPE_LOGICOP_*`, `PIPE_MASK_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Blend {
    pub independent_blend_enable: bool,
    pub logicop_enable: bool,
    pub dither: bool,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub logicop_func: u8,
    /// Mesa smuggles `advanced_blend_func` (KHR_blend_equation_advanced) in render target 0's
    /// `alpha_src_factor` when it is set, rather than change the protocol.
    pub render_targets: [BlendTarget; MAX_COLOR_BUFFERS],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlendTarget {
    pub blend_enable: bool,
    pub rgb_func: u8,
    pub rgb_src_factor: u8,
    pub rgb_dst_factor: u8,
    pub alpha_func: u8,
    pub alpha_src_factor: u8,
    pub alpha_dst_factor: u8,
    pub colormask: u8,
}

// VIRGL_OBJ_BLEND_S0_*, S1_* and S2_*.
const BLEND_INDEPENDENT: BitField = bit(0);
const BLEND_LOGICOP_ENABLE: BitField = bit(1);
const BLEND_DITHER: BitField = bit(2);
const BLEND_ALPHA_TO_COVERAGE: BitField = bit(3);
const BLEND_ALPHA_TO_ONE: BitField = bit(4);
const BLEND_LOGICOP_FUNC: BitField = BitField::new(0, 4);
const BLEND_RT_ENABLE: BitField = bit(0);
const BLEND_RT_RGB_FUNC: BitField = BitField::new(1, 3);
const BLEND_RT_RGB_SRC_FACTOR: BitField = BitField::new(4, 5);
const BLEND_RT_RGB_DST_FACTOR: BitField = BitField::new(9, 5);
const BLEND_RT_ALPHA_FUNC: BitField = BitField::new(14, 3);
const BLEND_RT_ALPHA_SRC_FACTOR: BitField = BitField::new(17, 5);
const BLEND_RT_ALPHA_DST_FACTOR: BitField = BitField::new(22, 5);
const BLEND_RT_COLORMASK: BitField = BitField::new(27, 4);

/// Handle, S0, S1, then one S2 per colour buffer (`VIRGL_OBJ_BLEND_SIZE`).
const BLEND_WORDS: usize = 3 + MAX_COLOR_BUFFERS;

fn decode_blend(cursor: &mut Cursor<'_>) -> Blend {
    let s0 = cursor.word();
    let s1 = cursor.word();
    Blend {
        independent_blend_enable: BLEND_INDEPENDENT.flag(s0),
        logicop_enable: BLEND_LOGICOP_ENABLE.flag(s0),
        dither: BLEND_DITHER.flag(s0),
        alpha_to_coverage: BLEND_ALPHA_TO_COVERAGE.flag(s0),
        alpha_to_one: BLEND_ALPHA_TO_ONE.flag(s0),
        logicop_func: BLEND_LOGICOP_FUNC.byte(s1),
        render_targets: core::array::from_fn(|_| {
            let s2 = cursor.word();
            BlendTarget {
                blend_enable: BLEND_RT_ENABLE.flag(s2),
                rgb_func: BLEND_RT_RGB_FUNC.byte(s2),
                rgb_src_factor: BLEND_RT_RGB_SRC_FACTOR.byte(s2),
                rgb_dst_factor: BLEND_RT_RGB_DST_FACTOR.byte(s2),
                alpha_func: BLEND_RT_ALPHA_FUNC.byte(s2),
                alpha_src_factor: BLEND_RT_ALPHA_SRC_FACTOR.byte(s2),
                alpha_dst_factor: BLEND_RT_ALPHA_DST_FACTOR.byte(s2),
                colormask: BLEND_RT_COLORMASK.byte(s2),
            }
        }),
    }
}

/// `pipe_rasterizer_state`. `cull_face` is `PIPE_FACE_*`, the fills `PIPE_POLYGON_MODE_*`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rasterizer {
    pub flatshade: bool,
    /// Gallium's `depth_clip_near`; virgl has one bit for both planes.
    pub depth_clip: bool,
    pub clip_halfz: bool,
    pub rasterizer_discard: bool,
    pub flatshade_first: bool,
    pub light_twoside: bool,
    pub sprite_coord_mode: bool,
    pub point_quad_rasterization: bool,
    pub cull_face: u8,
    pub fill_front: u8,
    pub fill_back: u8,
    pub scissor: bool,
    pub front_ccw: bool,
    pub clamp_vertex_color: bool,
    pub clamp_fragment_color: bool,
    pub offset_line: bool,
    pub offset_point: bool,
    pub offset_tri: bool,
    pub poly_smooth: bool,
    pub poly_stipple_enable: bool,
    pub point_smooth: bool,
    pub point_size_per_vertex: bool,
    pub multisample: bool,
    pub line_smooth: bool,
    pub line_stipple_enable: bool,
    pub line_last_pixel: bool,
    pub half_pixel_center: bool,
    pub bottom_edge_rule: bool,
    pub force_persample_interp: bool,
    pub point_size: f32,
    /// One bit per generic input that becomes a point sprite coordinate.
    pub sprite_coord_enable: u32,
    pub line_stipple_pattern: u16,
    pub line_stipple_factor: u8,
    pub clip_plane_enable: u8,
    pub line_width: f32,
    pub offset_units: f32,
    pub offset_scale: f32,
    pub offset_clamp: f32,
}

// VIRGL_OBJ_RS_S0_* and S3_*.
const RS_FLATSHADE: BitField = bit(0);
const RS_DEPTH_CLIP: BitField = bit(1);
const RS_CLIP_HALFZ: BitField = bit(2);
const RS_RASTERIZER_DISCARD: BitField = bit(3);
const RS_FLATSHADE_FIRST: BitField = bit(4);
const RS_LIGHT_TWOSIDE: BitField = bit(5);
const RS_SPRITE_COORD_MODE: BitField = bit(6);
const RS_POINT_QUAD_RASTERIZATION: BitField = bit(7);
const RS_CULL_FACE: BitField = BitField::new(8, 2);
const RS_FILL_FRONT: BitField = BitField::new(10, 2);
const RS_FILL_BACK: BitField = BitField::new(12, 2);
const RS_SCISSOR: BitField = bit(14);
const RS_FRONT_CCW: BitField = bit(15);
const RS_CLAMP_VERTEX_COLOR: BitField = bit(16);
const RS_CLAMP_FRAGMENT_COLOR: BitField = bit(17);
const RS_OFFSET_LINE: BitField = bit(18);
const RS_OFFSET_POINT: BitField = bit(19);
const RS_OFFSET_TRI: BitField = bit(20);
const RS_POLY_SMOOTH: BitField = bit(21);
const RS_POLY_STIPPLE_ENABLE: BitField = bit(22);
const RS_POINT_SMOOTH: BitField = bit(23);
const RS_POINT_SIZE_PER_VERTEX: BitField = bit(24);
const RS_MULTISAMPLE: BitField = bit(25);
const RS_LINE_SMOOTH: BitField = bit(26);
const RS_LINE_STIPPLE_ENABLE: BitField = bit(27);
const RS_LINE_LAST_PIXEL: BitField = bit(28);
const RS_HALF_PIXEL_CENTER: BitField = bit(29);
const RS_BOTTOM_EDGE_RULE: BitField = bit(30);
const RS_FORCE_PERSAMPLE_INTERP: BitField = bit(31);
const RS_LINE_STIPPLE_PATTERN: BitField = BitField::new(0, 16);
const RS_LINE_STIPPLE_FACTOR: BitField = BitField::new(16, 8);
const RS_CLIP_PLANE_ENABLE: BitField = BitField::new(24, 8);

/// `VIRGL_OBJ_RS_SIZE`: handle, S0, point size, sprite coords, S3, line width, three offsets.
const RASTERIZER_WORDS: usize = 9;

fn decode_rasterizer(cursor: &mut Cursor<'_>) -> Rasterizer {
    let s0 = cursor.word();
    let point_size = cursor.float();
    let sprite_coord_enable = cursor.word();
    let s3 = cursor.word();
    Rasterizer {
        flatshade: RS_FLATSHADE.flag(s0),
        depth_clip: RS_DEPTH_CLIP.flag(s0),
        clip_halfz: RS_CLIP_HALFZ.flag(s0),
        rasterizer_discard: RS_RASTERIZER_DISCARD.flag(s0),
        flatshade_first: RS_FLATSHADE_FIRST.flag(s0),
        light_twoside: RS_LIGHT_TWOSIDE.flag(s0),
        sprite_coord_mode: RS_SPRITE_COORD_MODE.flag(s0),
        point_quad_rasterization: RS_POINT_QUAD_RASTERIZATION.flag(s0),
        cull_face: RS_CULL_FACE.byte(s0),
        fill_front: RS_FILL_FRONT.byte(s0),
        fill_back: RS_FILL_BACK.byte(s0),
        scissor: RS_SCISSOR.flag(s0),
        front_ccw: RS_FRONT_CCW.flag(s0),
        clamp_vertex_color: RS_CLAMP_VERTEX_COLOR.flag(s0),
        clamp_fragment_color: RS_CLAMP_FRAGMENT_COLOR.flag(s0),
        offset_line: RS_OFFSET_LINE.flag(s0),
        offset_point: RS_OFFSET_POINT.flag(s0),
        offset_tri: RS_OFFSET_TRI.flag(s0),
        poly_smooth: RS_POLY_SMOOTH.flag(s0),
        poly_stipple_enable: RS_POLY_STIPPLE_ENABLE.flag(s0),
        point_smooth: RS_POINT_SMOOTH.flag(s0),
        point_size_per_vertex: RS_POINT_SIZE_PER_VERTEX.flag(s0),
        multisample: RS_MULTISAMPLE.flag(s0),
        line_smooth: RS_LINE_SMOOTH.flag(s0),
        line_stipple_enable: RS_LINE_STIPPLE_ENABLE.flag(s0),
        line_last_pixel: RS_LINE_LAST_PIXEL.flag(s0),
        half_pixel_center: RS_HALF_PIXEL_CENTER.flag(s0),
        bottom_edge_rule: RS_BOTTOM_EDGE_RULE.flag(s0),
        force_persample_interp: RS_FORCE_PERSAMPLE_INTERP.flag(s0),
        point_size,
        sprite_coord_enable,
        line_stipple_pattern: RS_LINE_STIPPLE_PATTERN.half(s3),
        line_stipple_factor: RS_LINE_STIPPLE_FACTOR.byte(s3),
        clip_plane_enable: RS_CLIP_PLANE_ENABLE.byte(s3),
        line_width: cursor.float(),
        offset_units: cursor.float(),
        offset_scale: cursor.float(),
        offset_clamp: cursor.float(),
    }
}

/// `pipe_depth_stencil_alpha_state`. Functions are `PIPE_FUNC_*`, operations
/// `PIPE_STENCIL_OP_*`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DepthStencilAlpha {
    pub depth_enabled: bool,
    pub depth_writemask: bool,
    pub depth_func: u8,
    pub alpha_enabled: bool,
    pub alpha_func: u8,
    pub alpha_ref_value: f32,
    /// Front, then back.
    pub stencil: [StencilFace; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StencilFace {
    pub enabled: bool,
    pub func: u8,
    pub fail_op: u8,
    pub zpass_op: u8,
    pub zfail_op: u8,
    pub valuemask: u8,
    pub writemask: u8,
}

// VIRGL_OBJ_DSA_S0_* and S1_*.
const DSA_DEPTH_ENABLE: BitField = bit(0);
const DSA_DEPTH_WRITEMASK: BitField = bit(1);
const DSA_DEPTH_FUNC: BitField = BitField::new(2, 3);
const DSA_ALPHA_ENABLED: BitField = bit(8);
const DSA_ALPHA_FUNC: BitField = BitField::new(9, 3);
const DSA_STENCIL_ENABLED: BitField = bit(0);
const DSA_STENCIL_FUNC: BitField = BitField::new(1, 3);
const DSA_STENCIL_FAIL_OP: BitField = BitField::new(4, 3);
const DSA_STENCIL_ZPASS_OP: BitField = BitField::new(7, 3);
const DSA_STENCIL_ZFAIL_OP: BitField = BitField::new(10, 3);
const DSA_STENCIL_VALUEMASK: BitField = BitField::new(13, 8);
const DSA_STENCIL_WRITEMASK: BitField = BitField::new(21, 8);

/// `VIRGL_OBJ_DSA_SIZE`: handle, S0, one word per stencil face, the alpha reference.
const DSA_WORDS: usize = 5;

fn decode_dsa(cursor: &mut Cursor<'_>) -> DepthStencilAlpha {
    let s0 = cursor.word();
    let stencil = core::array::from_fn(|_| {
        let face = cursor.word();
        StencilFace {
            enabled: DSA_STENCIL_ENABLED.flag(face),
            func: DSA_STENCIL_FUNC.byte(face),
            fail_op: DSA_STENCIL_FAIL_OP.byte(face),
            zpass_op: DSA_STENCIL_ZPASS_OP.byte(face),
            zfail_op: DSA_STENCIL_ZFAIL_OP.byte(face),
            valuemask: DSA_STENCIL_VALUEMASK.byte(face),
            writemask: DSA_STENCIL_WRITEMASK.byte(face),
        }
    });
    DepthStencilAlpha {
        depth_enabled: DSA_DEPTH_ENABLE.flag(s0),
        depth_writemask: DSA_DEPTH_WRITEMASK.flag(s0),
        depth_func: DSA_DEPTH_FUNC.byte(s0),
        alpha_enabled: DSA_ALPHA_ENABLED.flag(s0),
        alpha_func: DSA_ALPHA_FUNC.byte(s0),
        alpha_ref_value: cursor.float(),
        stencil,
    }
}

/// One `CREATE_OBJECT` of a shader. A shader's TGSI text longer than what fits in one command
/// buffer arrives as a `Start` chunk followed by `Continuation` chunks, and Mesa flushes the
/// command buffer between chunks, so they cross `SUBMIT_3D` boundaries: put the chunks through a
/// [`ShaderAssembler`](super::ShaderAssembler) to get whole shaders.
#[derive(Clone, Debug, PartialEq)]
pub struct ShaderChunk<'a> {
    pub shader_type: ShaderType,
    /// The guest's count of TGSI tokens, which virglrenderer sizes its parser with. Mesa adds
    /// one per `BARRIER` for an old host bug.
    pub num_tokens: u32,
    pub part: ShaderPart,
    /// Only on a start chunk of a non-compute shader with stream outputs (Mesa writes zero
    /// outputs on continuations).
    pub stream_output: Option<StreamOutputDeclaration<'a>>,
    /// The shared memory a compute shader asks for (`req_local_mem`), which takes the stream
    /// output count's place.
    pub compute_local_memory: Option<u32>,
    /// This chunk's bytes of the NUL-terminated text, zero-padded to a dword.
    pub text: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderPart {
    /// The first chunk: the whole text's length in bytes, NUL included.
    Start { total_length: u32 },
    /// A later chunk: where its bytes go in the whole text.
    Continuation { offset: u32 },
}

/// Bit 31 of the offset word marks a continuation (`VIRGL_OBJ_SHADER_OFFSET_CONT`); the other
/// bits are the total length or the offset.
const SHADER_CONTINUATION: BitField = bit(31);
const SHADER_OFFSET_VALUE: BitField = BitField::new(0, 31);
/// Handle, type, offset or length, token count, stream output count (`VIRGL_OBJ_SHADER_HDR_SIZE`).
const SHADER_HEADER_WORDS: usize = 5;

#[derive(Clone, Debug, PartialEq)]
pub struct StreamOutputDeclaration<'a> {
    /// Per stream-output buffer, in dwords.
    pub strides: [u32; MAX_STREAMOUT_BUFFERS],
    pub outputs: Records<'a, StreamOutput>,
}

/// `pipe_stream_output`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamOutput {
    pub register_index: u8,
    pub start_component: u8,
    pub num_components: u8,
    pub output_buffer: u8,
    /// In dwords.
    pub destination_offset: u16,
    pub stream: u8,
}

// VIRGL_OBJ_SHADER_SO_OUTPUT_*.
const SO_REGISTER_INDEX: BitField = BitField::new(0, 8);
const SO_START_COMPONENT: BitField = BitField::new(8, 2);
const SO_NUM_COMPONENTS: BitField = BitField::new(10, 3);
const SO_OUTPUT_BUFFER: BitField = BitField::new(13, 3);
const SO_DESTINATION_OFFSET: BitField = BitField::new(16, 16);
const SO_STREAM: BitField = BitField::new(0, 2);

impl Record for StreamOutput {
    const WORDS: usize = 2;

    fn read(cursor: &mut Cursor<'_>) -> StreamOutput {
        let packed = cursor.word();
        let stream = cursor.word();
        StreamOutput {
            register_index: SO_REGISTER_INDEX.byte(packed),
            start_component: SO_START_COMPONENT.byte(packed),
            num_components: SO_NUM_COMPONENTS.byte(packed),
            output_buffer: SO_OUTPUT_BUFFER.byte(packed),
            destination_offset: SO_DESTINATION_OFFSET.half(packed),
            stream: SO_STREAM.byte(stream),
        }
    }
}

fn decode_shader<'a>(cursor: &mut Cursor<'a>, length: usize) -> Result<ShaderChunk<'a>, ErrorKind> {
    if length < SHADER_HEADER_WORDS {
        return Err(ErrorKind::Length);
    }
    let raw_type = cursor.word();
    let shader_type = ShaderType::from_u32(raw_type).ok_or(ErrorKind::Value {
        field: "shader type",
        value: raw_type,
    })?;
    let offset_word = cursor.word();
    let part = if SHADER_CONTINUATION.flag(offset_word) {
        ShaderPart::Continuation {
            offset: SHADER_OFFSET_VALUE.get(offset_word),
        }
    } else {
        ShaderPart::Start {
            total_length: SHADER_OFFSET_VALUE.get(offset_word),
        }
    };
    let num_tokens = cursor.word();
    let fifth = cursor.word();
    let mut header_words = SHADER_HEADER_WORDS;
    let (stream_output, compute_local_memory) = if shader_type == ShaderType::Compute {
        (None, Some(fifth))
    } else if fifth == 0 {
        (None, None)
    } else {
        let count = fifth as usize;
        if count > MAX_STREAM_OUTPUTS {
            return Err(ErrorKind::Value {
                field: "stream output count",
                value: fifth,
            });
        }
        header_words += MAX_STREAMOUT_BUFFERS + count * StreamOutput::WORDS;
        if length < header_words {
            return Err(ErrorKind::Length);
        }
        let strides = cursor.words();
        let outputs = Records::new(cursor.take(count * StreamOutput::WORDS));
        (Some(StreamOutputDeclaration { strides, outputs }), None)
    };
    Ok(ShaderChunk {
        shader_type,
        num_tokens,
        part,
        stream_output,
        compute_local_memory,
        text: cursor.rest().as_bytes(),
    })
}

/// `pipe_vertex_element`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexElement {
    pub src_offset: u32,
    pub instance_divisor: u32,
    pub vertex_buffer_index: u32,
    /// A [`formats`](crate::formats) number, not range-checked (virglrenderer checks it when it
    /// builds the vertex layout).
    pub src_format: u32,
}

impl Record for VertexElement {
    const WORDS: usize = 4;

    fn read(cursor: &mut Cursor<'_>) -> VertexElement {
        VertexElement {
            src_offset: cursor.word(),
            instance_divisor: cursor.word(),
            vertex_buffer_index: cursor.word(),
            src_format: cursor.word(),
        }
    }
}

fn decode_vertex_elements<'a>(
    cursor: &mut Cursor<'a>,
    length: usize,
) -> Result<Records<'a, VertexElement>, ErrorKind> {
    let elements = length - 1;
    if !elements.is_multiple_of(VertexElement::WORDS)
        || elements / VertexElement::WORDS > MAX_VERTEX_ATTRIBS
    {
        return Err(ErrorKind::Length);
    }
    let records: Records<'a, VertexElement> = Records::new(cursor.rest());
    for element in records.clone() {
        if element.vertex_buffer_index as usize >= MAX_VERTEX_ATTRIBS {
            return Err(ErrorKind::Value {
                field: "vertex buffer index",
                value: element.vertex_buffer_index,
            });
        }
    }
    Ok(records)
}

/// `pipe_sampler_view`. Whether the range words mean buffer elements or texture layers and
/// levels depends on the resource's target, which the stream does not repeat: read them with
/// the method that matches the resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SamplerView {
    pub resource: u32,
    pub format: u32,
    /// `PIPE_TEXTURE_*` (or `PIPE_BUFFER`). Mesa sends it only when the host advertises
    /// `VIRGL_CAP_TEXTURE_VIEW`; otherwise it is 0 and the resource's own target applies.
    pub target: u8,
    pub range: [u32; 2],
    /// `PIPE_SWIZZLE_*` for red, green, blue and alpha.
    pub swizzle: [u8; 4],
}

impl SamplerView {
    /// First and last element, for a buffer resource.
    pub fn buffer_elements(&self) -> (u32, u32) {
        (self.range[0], self.range[1])
    }

    /// First and last layer, for a texture. Mesa puts a plane index here instead for planar
    /// (YUV) resources.
    pub fn texture_layers(&self) -> (u16, u16) {
        (
            VIEW_FIRST_LAYER.half(self.range[0]),
            VIEW_LAST_LAYER.half(self.range[0]),
        )
    }

    /// First and last mip level, for a texture.
    pub fn texture_levels(&self) -> (u8, u8) {
        (
            VIEW_FIRST_LEVEL.byte(self.range[1]),
            VIEW_LAST_LEVEL.byte(self.range[1]),
        )
    }
}

const VIEW_FORMAT: BitField = BitField::new(0, 24);
const VIEW_TARGET: BitField = BitField::new(24, 8);
const VIEW_FIRST_LAYER: BitField = BitField::new(0, 16);
const VIEW_LAST_LAYER: BitField = BitField::new(16, 16);
const VIEW_FIRST_LEVEL: BitField = BitField::new(0, 8);
const VIEW_LAST_LEVEL: BitField = BitField::new(8, 8);
const SWIZZLE_BITS: u32 = 3;

/// `VIRGL_OBJ_SAMPLER_VIEW_SIZE`: handle, resource, format and target, two range words, swizzle.
const SAMPLER_VIEW_WORDS: usize = 6;

fn decode_sampler_view(cursor: &mut Cursor<'_>) -> Result<SamplerView, ErrorKind> {
    let resource = cursor.word();
    let format_and_target = cursor.word();
    let format = VIEW_FORMAT.get(format_and_target);
    if format == 0 || format >= FORMAT_COUNT {
        return Err(ErrorKind::Value {
            field: "sampler view format",
            value: format_and_target,
        });
    }
    let target = VIEW_TARGET.get(format_and_target);
    if target >= TEXTURE_TARGET_COUNT {
        return Err(ErrorKind::Value {
            field: "sampler view target",
            value: format_and_target,
        });
    }
    let range = cursor.words();
    let swizzle_word = cursor.word();
    Ok(SamplerView {
        resource,
        format,
        target: target as u8,
        range,
        swizzle: core::array::from_fn(|channel| {
            BitField::new(channel as u32 * SWIZZLE_BITS, SWIZZLE_BITS).byte(swizzle_word)
        }),
    })
}

/// `pipe_sampler_state`. Wraps are `PIPE_TEX_WRAP_*`, filters `PIPE_TEX_FILTER_*` and
/// `PIPE_TEX_MIPFILTER_*`, the compare function `PIPE_FUNC_*`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplerState {
    pub wrap_s: u8,
    pub wrap_t: u8,
    pub wrap_r: u8,
    pub min_img_filter: u8,
    pub min_mip_filter: u8,
    pub mag_img_filter: u8,
    pub compare_mode: bool,
    pub compare_func: u8,
    pub seamless_cube_map: bool,
    pub max_anisotropy: u8,
    pub lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    /// As written: floats, or integers for an integer texture.
    pub border_color: [u32; 4],
}

// VIRGL_OBJ_SAMPLE_STATE_S0_*. The image filters used to be two bits wide and anisotropy six;
// the narrower fields are what both sides read now.
const SAMPLER_WRAP_S: BitField = BitField::new(0, 3);
const SAMPLER_WRAP_T: BitField = BitField::new(3, 3);
const SAMPLER_WRAP_R: BitField = BitField::new(6, 3);
const SAMPLER_MIN_IMG_FILTER: BitField = bit(9);
const SAMPLER_MIN_MIP_FILTER: BitField = BitField::new(11, 2);
const SAMPLER_MAG_IMG_FILTER: BitField = bit(13);
const SAMPLER_COMPARE_MODE: BitField = bit(15);
const SAMPLER_COMPARE_FUNC: BitField = BitField::new(16, 3);
const SAMPLER_SEAMLESS_CUBE_MAP: BitField = bit(19);
const SAMPLER_MAX_ANISOTROPY: BitField = BitField::new(20, 5);

/// `VIRGL_OBJ_SAMPLER_STATE_SIZE`: handle, S0, three LOD floats, four border colour words.
const SAMPLER_STATE_WORDS: usize = 9;

fn decode_sampler_state(cursor: &mut Cursor<'_>) -> Result<SamplerState, ErrorKind> {
    let s0 = cursor.word();
    let min_mip_filter = SAMPLER_MIN_MIP_FILTER.get(s0);
    if min_mip_filter > MIPFILTER_NONE {
        return Err(ErrorKind::Value {
            field: "min mip filter",
            value: min_mip_filter,
        });
    }
    Ok(SamplerState {
        wrap_s: SAMPLER_WRAP_S.byte(s0),
        wrap_t: SAMPLER_WRAP_T.byte(s0),
        wrap_r: SAMPLER_WRAP_R.byte(s0),
        min_img_filter: SAMPLER_MIN_IMG_FILTER.byte(s0),
        min_mip_filter: min_mip_filter as u8,
        mag_img_filter: SAMPLER_MAG_IMG_FILTER.byte(s0),
        compare_mode: SAMPLER_COMPARE_MODE.flag(s0),
        compare_func: SAMPLER_COMPARE_FUNC.byte(s0),
        seamless_cube_map: SAMPLER_SEAMLESS_CUBE_MAP.flag(s0),
        max_anisotropy: SAMPLER_MAX_ANISOTROPY.byte(s0),
        lod_bias: cursor.float(),
        min_lod: cursor.float(),
        max_lod: cursor.float(),
        border_color: cursor.words(),
    })
}

/// `pipe_surface` of a texture: Mesa never makes buffer surfaces (it asserts against them), so
/// the two last words are always a level and a layer range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Surface {
    pub resource: u32,
    pub format: u32,
    pub level: u32,
    pub first_layer: u16,
    pub last_layer: u16,
}

const SURFACE_FIRST_LAYER: BitField = BitField::new(0, 16);
const SURFACE_LAST_LAYER: BitField = BitField::new(16, 16);

/// `VIRGL_OBJ_SURFACE_SIZE`: handle, resource, format, level, layers.
const SURFACE_WORDS: usize = 5;
/// `VIRGL_OBJ_MSAA_SURFACE_SIZE`: a surface and its sample count.
const MSAA_SURFACE_WORDS: usize = SURFACE_WORDS + 1;

fn decode_surface(cursor: &mut Cursor<'_>) -> Result<Surface, ErrorKind> {
    let resource = cursor.word();
    let format = cursor.word();
    if format >= FORMAT_COUNT {
        return Err(ErrorKind::Value {
            field: "surface format",
            value: format,
        });
    }
    let level = cursor.word();
    let layers = cursor.word();
    let first_layer = SURFACE_FIRST_LAYER.half(layers);
    let last_layer = SURFACE_LAST_LAYER.half(layers);
    if last_layer < first_layer {
        return Err(ErrorKind::Value {
            field: "surface layers",
            value: layers,
        });
    }
    Ok(Surface {
        resource,
        format,
        level,
        first_layer,
        last_layer,
    })
}

/// `CREATE_OBJECT` of a query: results are written into `resource` at `offset` (Mesa gives
/// every query a small buffer whose `virgl_host_query_state` the guest polls).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Query {
    /// `PIPE_QUERY_*`.
    pub query_type: u16,
    /// The vertex stream, for the stream-output queries.
    pub index: u16,
    pub offset: u32,
    pub resource: u32,
}

const QUERY_TYPE: BitField = BitField::new(0, 16);
const QUERY_INDEX: BitField = BitField::new(16, 16);
/// `VIRGL_OBJ_QUERY_SIZE`: handle, type and index, offset, resource.
const QUERY_WORDS: usize = 4;

/// `pipe_stream_output_target`: a range of a buffer that stream output writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamoutTarget {
    pub resource: u32,
    pub buffer_offset: u32,
    pub buffer_size: u32,
}

/// `VIRGL_OBJ_STREAMOUT_SIZE`: handle, resource, offset, size.
const STREAMOUT_WORDS: usize = 4;

/// The cursor is past the handle, which the caller has read; `length` counts it.
pub(super) fn decode_object<'a>(
    object_type: ObjectType,
    cursor: &mut Cursor<'a>,
    length: usize,
) -> Result<Object<'a>, ErrorKind> {
    let exact = |words: usize| {
        if length == words {
            Ok(())
        } else {
            Err(ErrorKind::Length)
        }
    };
    Ok(match object_type {
        ObjectType::Blend => {
            exact(BLEND_WORDS)?;
            Object::Blend(decode_blend(cursor))
        }
        ObjectType::Rasterizer => {
            exact(RASTERIZER_WORDS)?;
            Object::Rasterizer(decode_rasterizer(cursor))
        }
        ObjectType::DepthStencilAlpha => {
            exact(DSA_WORDS)?;
            Object::DepthStencilAlpha(decode_dsa(cursor))
        }
        ObjectType::Shader => Object::Shader(decode_shader(cursor, length)?),
        ObjectType::VertexElements => {
            Object::VertexElements(decode_vertex_elements(cursor, length)?)
        }
        ObjectType::SamplerView => {
            exact(SAMPLER_VIEW_WORDS)?;
            Object::SamplerView(decode_sampler_view(cursor)?)
        }
        ObjectType::SamplerState => {
            exact(SAMPLER_STATE_WORDS)?;
            Object::SamplerState(decode_sampler_state(cursor)?)
        }
        ObjectType::Surface => {
            exact(SURFACE_WORDS)?;
            Object::Surface(decode_surface(cursor)?)
        }
        ObjectType::MsaaSurface => {
            exact(MSAA_SURFACE_WORDS)?;
            Object::MsaaSurface {
                surface: decode_surface(cursor)?,
                sample_count: cursor.word(),
            }
        }
        ObjectType::Query => {
            exact(QUERY_WORDS)?;
            let type_and_index = cursor.word();
            Object::Query(Query {
                query_type: QUERY_TYPE.half(type_and_index),
                index: QUERY_INDEX.half(type_and_index),
                offset: cursor.word(),
                resource: cursor.word(),
            })
        }
        ObjectType::StreamoutTarget => {
            exact(STREAMOUT_WORDS)?;
            Object::StreamoutTarget(StreamoutTarget {
                resource: cursor.word(),
                buffer_offset: cursor.word(),
                buffer_size: cursor.word(),
            })
        }
    })
}
