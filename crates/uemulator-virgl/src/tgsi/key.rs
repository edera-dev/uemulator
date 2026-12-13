//! The shader key: the host-side GL state that changes the GLSL a shader becomes, as
//! virglrenderer's `vrend_shader_key` is. The renderer translates a shader once per distinct key
//! and caches the program under (shader, key); everything in here is therefore plain data with
//! `Eq` and `Hash`, and its `Default` is the most common state.

use alloc::vec::Vec;

use super::names::{Interpolation, InterpolationLocation, Semantic};

/// Sampler view slots a stage may use. GLES 3.0 guarantees 16 texture units per stage; virgl's
/// Gallium limit is 128, which no GLES host reaches.
pub const MAX_SAMPLER_VIEWS: usize = 32;
/// Colour buffers a fragment shader may write (`PIPE_MAX_COLOR_BUFS`).
pub const MAX_COLOR_BUFFERS: usize = 8;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ShaderKey {
    /// Applied to every texture read through the view in each slot. WebGL2 has neither BGRA
    /// textures nor `TEXTURE_SWIZZLE_*`, so both a sampler view's own swizzle and the swap of a
    /// BGRA format stored as RGBA happen here (`SamplerSwizzle::then` composes them). Shadow
    /// lookups are replicated to all four channels before the swizzle.
    pub sampler_swizzle: [SamplerSwizzle; MAX_SAMPLER_VIEWS],
    /// The rasterizer's `flatshade`: `COLOR`-interpolated varyings become `flat`. It has to
    /// reach both stages, since GLSL ES 3.00 links only varyings whose qualifiers agree.
    pub flatshade: bool,

    // Vertex shaders.
    /// Attributes fetched with `vertexAttribIPointer` from signed or unsigned integer formats,
    /// declared `ivec4`/`uvec4`, by attribute index (`IN[n]`).
    pub attribute_signed_int_mask: u32,
    pub attribute_unsigned_int_mask: u32,
    /// Attributes whose format is B8G8R8A8 and arrive red and blue swapped (WebGL2 has no BGRA
    /// vertex formats; virglrenderer's `attrib_zyxw_bitmask`).
    pub attribute_bgra_mask: u32,
    /// The varyings of the fragment shader this one is linked with, as its
    /// `Shader::varyings` gives them. GLSL ES 3.00 requires the interpolation qualifiers of a
    /// varying to agree between the stages, and the fragment shader decides them; without this
    /// every output is smooth, and colours flat when `flatshade` is set.
    pub fragment_inputs: Option<Vec<Varying>>,
    /// Points are drawn with the rasterizer's size, not one the shader writes: a vertex shader
    /// without a `PSIZE` output writes `POINT_SIZE_UNIFORM` to `gl_PointSize`.
    pub fixed_point_size: bool,

    // Fragment shaders.
    /// The varyings the linked vertex shader writes, as its `Shader::varyings` gives them. An
    /// input the vertex shader does not write would fail to link, so it reads as (0, 0, 0, 1)
    /// instead. `None` assumes every input is written.
    pub vertex_outputs: Option<Vec<Varying>>,
    /// The rasterizer's `light_twoside`: `COLOR[n]` reads `BCOLOR[n]` for back faces.
    pub color_two_side: bool,
    /// GLES has no alpha test: fragments whose colour 0 alpha fails this against the
    /// `ALPHA_REFERENCE_UNIFORM` are discarded.
    pub alpha_test: CompareFunction,
    /// Colour buffers bound, for `FS_COLOR0_WRITES_ALL_CBUFS` (0 counts as 1).
    pub color_buffer_count: u8,
    /// Colour buffers with signed or unsigned integer formats, written as `ivec4`/`uvec4`.
    pub color_buffer_signed_int_mask: u8,
    pub color_buffer_unsigned_int_mask: u8,
    /// Colour buffers with a BGRA format stored as RGBA, whose red and blue the shader swaps on
    /// the way out (virglrenderer's `swizzle_output_rgb_to_bgr`).
    pub color_buffer_bgra_mask: u8,
    /// The rasterizer's `sprite_coord_enable`: `GENERIC[n]` or `TEXCOORD[n]` inputs replaced
    /// by the point sprite coordinate when points are drawn.
    pub sprite_coord_replace: u32,
    /// The rasterizer's `sprite_coord_mode` is lower-left.
    pub sprite_coord_lower_left: bool,
    /// Row 0 of the bound framebuffer is what the guest calls the bottom (virglrenderer's
    /// `lower_left_origin`, the opposite of the surface's `y_0_top`). With the renderer keeping
    /// the guest's rows in order, which is the default, Gallium's "upper" is row 0, so a shader
    /// asking for a lower-left `gl_FragCoord` gets it flipped against
    /// `FRAMEBUFFER_HEIGHT_UNIFORM`, and point coordinates are flipped to match too.
    pub lower_left_origin: bool,
}

/// A varying as both stages see it: which semantic, and how the fragment shader interpolates it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Varying {
    pub semantic: Semantic,
    pub index: u32,
    pub interpolation: Interpolation,
    pub location: InterpolationLocation,
}

/// Where one channel of a sampled colour comes from (Gallium's `PIPE_SWIZZLE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureSwizzle {
    Red,
    Green,
    Blue,
    Alpha,
    Zero,
    One,
}

impl TextureSwizzle {
    /// `PIPE_SWIZZLE_X` (0) to `PIPE_SWIZZLE_1` (5), as virgl's sampler view object packs them.
    /// `PIPE_SWIZZLE_NONE` and anything past it read as zero.
    pub fn from_gallium(value: u32) -> Self {
        match value {
            0 => Self::Red,
            1 => Self::Green,
            2 => Self::Blue,
            3 => Self::Alpha,
            5 => Self::One,
            _ => Self::Zero,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerSwizzle(pub [TextureSwizzle; 4]);

impl Default for SamplerSwizzle {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl SamplerSwizzle {
    pub const IDENTITY: Self = Self([
        TextureSwizzle::Red,
        TextureSwizzle::Green,
        TextureSwizzle::Blue,
        TextureSwizzle::Alpha,
    ]);
    /// A BGRA texture uploaded as RGBA bytes: what the guest calls red is in blue.
    pub const BGRA: Self = Self([
        TextureSwizzle::Blue,
        TextureSwizzle::Green,
        TextureSwizzle::Red,
        TextureSwizzle::Alpha,
    ]);

    /// `self` first (the storage swizzle, such as `BGRA`), then `view` (the sampler view's).
    pub fn then(self, view: Self) -> Self {
        Self(view.0.map(|channel| match channel {
            TextureSwizzle::Red => self.0[0],
            TextureSwizzle::Green => self.0[1],
            TextureSwizzle::Blue => self.0[2],
            TextureSwizzle::Alpha => self.0[3],
            constant => constant,
        }))
    }
}

/// A comparison, in Gallium's `PIPE_FUNC_*` order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CompareFunction {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    #[default]
    Always,
}

impl CompareFunction {
    /// `PIPE_FUNC_NEVER` (0) to `PIPE_FUNC_ALWAYS` (7), as the depth-stencil-alpha object
    /// carries it; only the low three bits count.
    pub fn from_gallium(value: u32) -> Self {
        const FUNCTIONS: [CompareFunction; 8] = [
            CompareFunction::Never,
            CompareFunction::Less,
            CompareFunction::Equal,
            CompareFunction::LessEqual,
            CompareFunction::Greater,
            CompareFunction::NotEqual,
            CompareFunction::GreaterEqual,
            CompareFunction::Always,
        ];
        FUNCTIONS[(value & 7) as usize]
    }
}
