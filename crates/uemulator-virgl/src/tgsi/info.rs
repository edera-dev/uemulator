//! What the renderer needs to know about a translated shader besides its text: which uniforms
//! to set and how, which texture units the samplers are, where the attributes and colour
//! outputs are. GLSL ES 3.00 has no `layout(binding = n)`, so samplers and uniform blocks are
//! found by name after linking and bound with `uniform1i` and `uniformBlockBinding`.

use alloc::string::String;
use alloc::vec::Vec;

use super::Stage;
use super::key::Varying;
use super::names::{ReturnType, TextureTarget};

/// Set it to make the vertex shader negate `gl_Position.y`: when the guest's viewport has a
/// negative height (Gallium's `scale[1] < 0`), which `glViewport` cannot express
/// (virglrenderer's `winsys_adjust_y`). A `bool`, so a program left unset draws unflipped.
pub const FLIP_Y_UNIFORM: &str = "virgl_flip_y";
/// The bound framebuffer's height in pixels, `float`, for a fragment shader that flips
/// `gl_FragCoord` (`ShaderKey::lower_left_origin`).
pub const FRAMEBUFFER_HEIGHT_UNIFORM: &str = "virgl_framebuffer_height";
/// The alpha test's reference value, `float` (`ShaderKey::alpha_test`).
pub const ALPHA_REFERENCE_UNIFORM: &str = "virgl_alpha_reference";
/// The rasterizer's point size, `float`, for a vertex shader that writes none
/// (`ShaderKey::fixed_point_size`): GLES has no `glPointSize`, so points without a
/// `gl_PointSize` write are of undefined size.
pub const POINT_SIZE_UNIFORM: &str = "virgl_point_size";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderInfo {
    pub stage: Stage,
    /// Constant buffer 0, the default uniforms virgl's `SET_CONSTANT_BUFFER` uploads: a
    /// `uniform uvec4 <name>[constant_vectors]`, set with `uniform4uiv` from the guest's words
    /// as they are (floats travel as their bits). Zero when the shader reads none.
    pub constant_vectors: u32,
    /// `vs_const` or `fs_const`: the two stages' buffers are separate, so their names differ.
    pub constant_uniform: &'static str,
    /// Constant buffers 1 and up: virgl's `SET_UNIFORM_BUFFER` with the same index.
    pub uniform_blocks: Vec<UniformBlock>,
    pub samplers: Vec<Sampler>,
    /// Vertex shaders: the attributes read, each at `layout(location = index)`.
    pub attributes: Vec<Attribute>,
    /// Vertex shader outputs or fragment shader inputs, with the qualifiers used.
    pub varyings: Vec<Varying>,
    /// Fragment shaders: colour buffers written, bit n for `layout(location = n)`.
    pub color_outputs: u8,
    pub writes_depth: bool,
    pub writes_point_size: bool,
    /// Clip distances the vertex shader wrote, dropped: GLSL ES 3.00 has none without
    /// `EXT_clip_cull_distance`.
    pub dropped_clip_distances: bool,
    /// `FLIP_Y_UNIFORM` is declared.
    pub uses_flip_y: bool,
    /// `FRAMEBUFFER_HEIGHT_UNIFORM` is declared.
    pub uses_framebuffer_height: bool,
    /// `ALPHA_REFERENCE_UNIFORM` is declared.
    pub uses_alpha_reference: bool,
    /// `POINT_SIZE_UNIFORM` is declared.
    pub uses_point_size: bool,
    pub reads_frag_coord: bool,
    pub reads_front_facing: bool,
    pub reads_point_coord: bool,
    pub discards: bool,
    /// The shader's `FS_COORD_ORIGIN` and `FS_COORD_PIXEL_CENTER`, as declared.
    pub coord_origin_lower_left: bool,
    pub pixel_center_integer: bool,
    /// `FS_COLOR0_WRITES_ALL_CBUFS`: colour 0 went to `ShaderKey::color_buffer_count` outputs.
    pub color0_writes_all_buffers: bool,
}

/// `layout(std140) uniform <name> { uvec4 data[vectors]; } <name>;`: bound with
/// `uniformBlockBinding` by `name`. WebGL refuses a draw whose bound range is smaller than the
/// block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniformBlock {
    /// Gallium's constant buffer index, 1 and up.
    pub index: u32,
    pub name: String,
    pub vectors: u32,
}

/// A sampler uniform. TGSI's sampler n samples sampler view n with sampler state n, so a slot
/// is one texture unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sampler {
    pub slot: u32,
    pub name: String,
    /// As the shader samples it. 1D targets are 2D textures of height 1 (GLES has no 1D
    /// textures), rectangle targets 2D textures sampled with normalised coordinates, and the
    /// shadow targets need `TEXTURE_COMPARE_MODE` set on the texture or the sampler object.
    pub target: TextureTarget,
    pub return_type: ReturnType,
    /// `TXQ` asked for the level count, which GLSL ES 3.00 cannot query: an `int` uniform of
    /// this name has to hold it.
    pub level_count_uniform: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attribute {
    pub location: u32,
    pub kind: AttributeKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttributeKind {
    Float,
    SignedInt,
    UnsignedInt,
}
