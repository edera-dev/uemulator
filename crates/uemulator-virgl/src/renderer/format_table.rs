//! Each virgl format the renderer can hold, as GLES 3.0 / WebGL2 stores it: the sized internal
//! format, what a texture upload passes, how the guest's bytes are converted on the way in and
//! on the way back, and the swizzle sampling needs to see the format the guest asked for.
//! virglrenderer's `vrend_formats.c` is the reference for which GL format each one maps to on a
//! GLES host; the conversions are ours, because WebGL2 has neither BGRA nor texture swizzles.
//!
//! Channel order: every colour format is stored with its red in GL's red, green in green and so
//! on, whatever byte order the guest's format has (`B8G8R8A8` is an `RGBA8` texture). Uploads
//! and readbacks convert. Sampling, rendering, blits and copies then need no swizzle at all,
//! which is why the renderer leaves the shader key's BGRA masks empty. What still needs a sampling swizzle is what
//! GLES has no format for: luminance and alpha formats are stored in red (and green), and X
//! formats read alpha as one.

use super::pixels::{self, Layout};
use crate::formats as virgl;
use crate::gl::constants as gl;

/// What a colour format's texels read as in a shader: GLSL needs `sampler2D`, `isampler2D` or
/// `usampler2D` and an output of the matching type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColorType {
    Float,
    Int,
    Uint,
}

/// `PIPE_SWIZZLE_*`.
pub(crate) const SWIZZLE_RED: u8 = 0;
pub(crate) const SWIZZLE_GREEN: u8 = 1;
pub(crate) const SWIZZLE_BLUE: u8 = 2;
pub(crate) const SWIZZLE_ALPHA: u8 = 3;
pub(crate) const SWIZZLE_ZERO: u8 = 4;
pub(crate) const SWIZZLE_ONE: u8 = 5;
pub(crate) const IDENTITY: [u8; 4] = [SWIZZLE_RED, SWIZZLE_GREEN, SWIZZLE_BLUE, SWIZZLE_ALPHA];
const ALPHA_ONE: [u8; 4] = [SWIZZLE_RED, SWIZZLE_GREEN, SWIZZLE_BLUE, SWIZZLE_ONE];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Aspect {
    Color(ColorType),
    Depth,
    DepthStencil,
    /// `S8_UINT`: GLES 3.0 cannot sample stencil, so it is a renderbuffer.
    Stencil,
}

/// How guest bytes become the bytes `texSubImage` takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Upload {
    Direct,
    Repack {
        from: Layout,
        to: Layout,
    },
    /// `Z24_UNORM_S8_UINT` to `UNSIGNED_INT_24_8`.
    RotateDepthStencil,
    Depth24Low,
    Depth24High,
    /// Decompressed to `channels` bytes per texel.
    Rgtc {
        channels: u8,
        signed: bool,
    },
}

/// How a readback reads (`readPixels` format and type, giving pixels of `canonical`) and what
/// the guest gets (`guest`, in storage terms: an `A8` texture is stored in red, so its guest
/// layout reads red).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Readback {
    Color {
        read_format: u32,
        read_type: u32,
        canonical: Layout,
        guest: Layout,
    },
    /// WebGL2 cannot read depth, stencil or snorm back, and R11G11B10/RGB9E5 would need packers
    /// nobody has asked for yet: the guest gets zeros.
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Renderable {
    Never,
    Always,
    /// Only with `EXT_color_buffer_float` (float and R11G11B10 targets).
    WithColorBufferFloat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FormatInfo {
    pub internal_format: u32,
    pub upload_format: u32,
    pub upload_type: u32,
    pub aspect: Aspect,
    /// Bytes of one block of the guest's format (one texel unless compressed).
    pub block_bytes: u32,
    /// Width and height of a block: 4 for RGTC, else 1.
    pub block_size: u32,
    /// Bytes per texel of what `texSubImage` gets after [`Upload`].
    pub upload_texel_bytes: u32,
    pub upload: Upload,
    pub readback: Readback,
    /// Applied when sampling, before the sampler view's own swizzle is composed on top.
    pub swizzle: [u8; 4],
    pub renderable: Renderable,
    /// An X format: alpha is stored as one and never written.
    pub alpha_forced: bool,
}

impl FormatInfo {
    pub fn color_type(&self) -> Option<ColorType> {
        match self.aspect {
            Aspect::Color(kind) => Some(kind),
            _ => None,
        }
    }

    pub fn is_depth_or_stencil(&self) -> bool {
        !matches!(self.aspect, Aspect::Color(_))
    }

    pub fn has_stencil(&self) -> bool {
        matches!(self.aspect, Aspect::DepthStencil | Aspect::Stencil)
    }
}

const fn rgba8_read(guest: Layout) -> Readback {
    Readback::Color {
        read_format: gl::RGBA,
        read_type: gl::UNSIGNED_BYTE,
        canonical: pixels::RGBA8,
        guest,
    }
}

const fn float_read(guest: Layout) -> Readback {
    Readback::Color {
        read_format: gl::RGBA,
        read_type: gl::FLOAT,
        canonical: pixels::RGBA32_FLOAT,
        guest,
    }
}

const fn uint_read(guest: Layout) -> Readback {
    Readback::Color {
        read_format: gl::RGBA_INTEGER,
        read_type: gl::UNSIGNED_INT,
        canonical: pixels::RGBA32_UINT,
        guest,
    }
}

const fn sint_read(guest: Layout) -> Readback {
    Readback::Color {
        read_format: gl::RGBA_INTEGER,
        read_type: gl::INT,
        canonical: pixels::RGBA32_SINT,
        guest,
    }
}

/// A colour format GL holds natively in the guest's own layout.
const fn native(
    internal_format: u32,
    upload_format: u32,
    upload_type: u32,
    kind: ColorType,
    layout: Layout,
    readback: Readback,
    renderable: Renderable,
) -> FormatInfo {
    FormatInfo {
        internal_format,
        upload_format,
        upload_type,
        aspect: Aspect::Color(kind),
        block_bytes: layout.bytes as u32,
        block_size: 1,
        upload_texel_bytes: layout.bytes as u32,
        upload: Upload::Direct,
        readback,
        swizzle: IDENTITY,
        renderable,
        alpha_forced: false,
    }
}

/// An 8-bit-per-channel unorm colour format stored as `RGBA8` (or `SRGB8_ALPHA8`), repacked.
const fn as_rgba8(internal_format: u32, guest: Layout, alpha_forced: bool) -> FormatInfo {
    FormatInfo {
        internal_format,
        upload_format: gl::RGBA,
        upload_type: gl::UNSIGNED_BYTE,
        aspect: Aspect::Color(ColorType::Float),
        block_bytes: guest.bytes as u32,
        block_size: 1,
        upload_texel_bytes: 4,
        upload: Upload::Repack {
            from: guest,
            to: pixels::RGBA8,
        },
        readback: rgba8_read(guest),
        swizzle: if alpha_forced { ALPHA_ONE } else { IDENTITY },
        renderable: Renderable::Always,
        alpha_forced,
    }
}

const fn swizzled(info: FormatInfo, swizzle: [u8; 4]) -> FormatInfo {
    FormatInfo { swizzle, ..info }
}

const fn not_renderable(info: FormatInfo) -> FormatInfo {
    FormatInfo {
        renderable: Renderable::Never,
        ..info
    }
}

const fn depth(
    internal_format: u32,
    upload_format: u32,
    upload_type: u32,
    aspect: Aspect,
    upload: Upload,
) -> FormatInfo {
    FormatInfo {
        internal_format,
        upload_format,
        upload_type,
        aspect,
        block_bytes: if internal_format == gl::DEPTH32F_STENCIL8 {
            8
        } else if internal_format == gl::DEPTH_COMPONENT16 {
            2
        } else if internal_format == gl::STENCIL_INDEX8 {
            1
        } else {
            4
        },
        block_size: 1,
        upload_texel_bytes: if internal_format == gl::DEPTH32F_STENCIL8 {
            8
        } else if internal_format == gl::DEPTH_COMPONENT16 {
            2
        } else if internal_format == gl::STENCIL_INDEX8 {
            1
        } else {
            4
        },
        upload,
        readback: Readback::Unsupported,
        swizzle: IDENTITY,
        renderable: Renderable::Always,
        alpha_forced: false,
    }
}

const fn rgtc(
    internal_format: u32,
    upload_format: u32,
    upload_type: u32,
    channels: u8,
    signed: bool,
) -> FormatInfo {
    FormatInfo {
        internal_format,
        upload_format,
        upload_type,
        aspect: Aspect::Color(ColorType::Float),
        block_bytes: 8 * channels as u32,
        block_size: pixels::RGTC_BLOCK,
        upload_texel_bytes: channels as u32,
        upload: Upload::Rgtc { channels, signed },
        readback: Readback::Unsupported,
        swizzle: IDENTITY,
        renderable: Renderable::Never,
        alpha_forced: false,
    }
}

use ColorType::{Float, Int, Uint};
use Renderable::{Always, Never, WithColorBufferFloat};

const R8: FormatInfo = native(
    gl::R8,
    gl::RED,
    gl::UNSIGNED_BYTE,
    Float,
    pixels::R8,
    rgba8_read(pixels::R8),
    Always,
);
const RG8: FormatInfo = native(
    gl::RG8,
    gl::RG,
    gl::UNSIGNED_BYTE,
    Float,
    pixels::RG8,
    rgba8_read(pixels::RG8),
    Always,
);

/// The format table. `None` for formats the host cannot hold; the renderer then keeps the
/// resource as a placeholder that draws, transfers and reads skip (reads answer zeros).
pub(crate) fn lookup(format: u32) -> Option<FormatInfo> {
    Some(match format {
        virgl::R8G8B8A8_UNORM => native(
            gl::RGBA8,
            gl::RGBA,
            gl::UNSIGNED_BYTE,
            Float,
            pixels::RGBA8,
            rgba8_read(pixels::RGBA8),
            Always,
        ),
        virgl::R8G8B8X8_UNORM => as_rgba8(gl::RGBA8, pixels::RGBX8, true),
        virgl::B8G8R8A8_UNORM => as_rgba8(gl::RGBA8, pixels::BGRA8, false),
        virgl::B8G8R8X8_UNORM => as_rgba8(gl::RGBA8, pixels::BGRX8, true),
        virgl::A8R8G8B8_UNORM => as_rgba8(gl::RGBA8, pixels::ARGB8, false),
        virgl::X8R8G8B8_UNORM => as_rgba8(gl::RGBA8, pixels::XRGB8, true),
        virgl::A8B8G8R8_UNORM => as_rgba8(gl::RGBA8, pixels::ABGR8, false),
        virgl::X8B8G8R8_UNORM => as_rgba8(gl::RGBA8, pixels::XBGR8, true),
        virgl::R8G8B8A8_SRGB => native(
            gl::SRGB8_ALPHA8,
            gl::RGBA,
            gl::UNSIGNED_BYTE,
            Float,
            pixels::RGBA8,
            rgba8_read(pixels::RGBA8),
            Always,
        ),
        virgl::R8G8B8X8_SRGB => as_rgba8(gl::SRGB8_ALPHA8, pixels::RGBX8, true),
        virgl::B8G8R8A8_SRGB => as_rgba8(gl::SRGB8_ALPHA8, pixels::BGRA8, false),
        virgl::B8G8R8X8_SRGB => as_rgba8(gl::SRGB8_ALPHA8, pixels::BGRX8, true),
        virgl::A8R8G8B8_SRGB => as_rgba8(gl::SRGB8_ALPHA8, pixels::ARGB8, false),
        virgl::X8R8G8B8_SRGB => as_rgba8(gl::SRGB8_ALPHA8, pixels::XRGB8, true),
        virgl::A8B8G8R8_SRGB => as_rgba8(gl::SRGB8_ALPHA8, pixels::ABGR8, false),
        virgl::X8B8G8R8_SRGB => as_rgba8(gl::SRGB8_ALPHA8, pixels::XBGR8, true),
        virgl::R8G8B8_SRGB => not_renderable(native(
            gl::SRGB8,
            gl::RGB,
            gl::UNSIGNED_BYTE,
            Float,
            pixels::RGB8,
            Readback::Unsupported,
            Never,
        )),
        virgl::R8_UNORM => R8,
        virgl::R8G8_UNORM => RG8,
        virgl::R8G8B8_UNORM => native(
            gl::RGB8,
            gl::RGB,
            gl::UNSIGNED_BYTE,
            Float,
            pixels::RGB8,
            rgba8_read(pixels::RGB8),
            Never,
        ),
        virgl::L8_UNORM => not_renderable(swizzled(
            R8,
            [SWIZZLE_RED, SWIZZLE_RED, SWIZZLE_RED, SWIZZLE_ONE],
        )),
        virgl::A8_UNORM => not_renderable(swizzled(
            R8,
            [SWIZZLE_ZERO, SWIZZLE_ZERO, SWIZZLE_ZERO, SWIZZLE_RED],
        )),
        virgl::L8A8_UNORM => not_renderable(swizzled(
            RG8,
            [SWIZZLE_RED, SWIZZLE_RED, SWIZZLE_RED, SWIZZLE_GREEN],
        )),
        // GL's 5-6-5 type packs red in the high bits, exactly Gallium's B5G6R5.
        virgl::B5G6R5_UNORM => native(
            gl::RGB565,
            gl::RGB,
            gl::UNSIGNED_SHORT_5_6_5,
            Float,
            pixels::B5G6R5,
            rgba8_read(pixels::B5G6R5),
            Always,
        ),
        // GL's 5-5-5-1 and 4-4-4-4 types put red at the top, the reverse of Gallium's; WebGL2
        // has no `_REV` types, so these live in RGBA8.
        virgl::B5G5R5A1_UNORM => as_rgba8(gl::RGBA8, pixels::B5G5R5A1, false),
        virgl::B5G5R5X1_UNORM => as_rgba8(gl::RGBA8, pixels::B5G5R5X1, true),
        virgl::B4G4R4A4_UNORM => as_rgba8(gl::RGBA8, pixels::B4G4R4A4, false),
        virgl::B4G4R4X4_UNORM => as_rgba8(gl::RGBA8, pixels::B4G4R4X4, true),
        virgl::R10G10B10A2_UNORM => native(
            gl::RGB10_A2,
            gl::RGBA,
            gl::UNSIGNED_INT_2_10_10_10_REV,
            Float,
            pixels::R10G10B10A2,
            rgba8_read(pixels::R10G10B10A2),
            Always,
        ),
        virgl::B10G10R10A2_UNORM => FormatInfo {
            upload: Upload::Repack {
                from: pixels::B10G10R10A2,
                to: pixels::R10G10B10A2,
            },
            readback: rgba8_read(pixels::B10G10R10A2),
            ..native(
                gl::RGB10_A2,
                gl::RGBA,
                gl::UNSIGNED_INT_2_10_10_10_REV,
                Float,
                pixels::B10G10R10A2,
                Readback::Unsupported,
                Always,
            )
        },
        virgl::R8_SNORM => native(
            gl::R8_SNORM,
            gl::RED,
            gl::BYTE,
            Float,
            pixels::R8,
            Readback::Unsupported,
            Never,
        ),
        virgl::R8G8_SNORM => native(
            gl::RG8_SNORM,
            gl::RG,
            gl::BYTE,
            Float,
            pixels::RG8,
            Readback::Unsupported,
            Never,
        ),
        virgl::R8G8B8_SNORM => native(
            gl::RGB8_SNORM,
            gl::RGB,
            gl::BYTE,
            Float,
            pixels::RGB8,
            Readback::Unsupported,
            Never,
        ),
        virgl::R8G8B8A8_SNORM => native(
            gl::RGBA8_SNORM,
            gl::RGBA,
            gl::BYTE,
            Float,
            pixels::RGBA8,
            Readback::Unsupported,
            Never,
        ),
        virgl::R16_FLOAT => native(
            gl::R16F,
            gl::RED,
            gl::HALF_FLOAT,
            Float,
            pixels::R16_FLOAT,
            float_read(pixels::R16_FLOAT),
            WithColorBufferFloat,
        ),
        virgl::R16G16_FLOAT => native(
            gl::RG16F,
            gl::RG,
            gl::HALF_FLOAT,
            Float,
            pixels::RG16_FLOAT,
            float_read(pixels::RG16_FLOAT),
            WithColorBufferFloat,
        ),
        virgl::R16G16B16_FLOAT => native(
            gl::RGB16F,
            gl::RGB,
            gl::HALF_FLOAT,
            Float,
            pixels::RGB16_FLOAT,
            float_read(pixels::RGB16_FLOAT),
            Never,
        ),
        virgl::R16G16B16A16_FLOAT => native(
            gl::RGBA16F,
            gl::RGBA,
            gl::HALF_FLOAT,
            Float,
            pixels::RGBA16_FLOAT,
            float_read(pixels::RGBA16_FLOAT),
            WithColorBufferFloat,
        ),
        virgl::R32_FLOAT => native(
            gl::R32F,
            gl::RED,
            gl::FLOAT,
            Float,
            pixels::R32_FLOAT,
            float_read(pixels::R32_FLOAT),
            WithColorBufferFloat,
        ),
        virgl::R32G32_FLOAT => native(
            gl::RG32F,
            gl::RG,
            gl::FLOAT,
            Float,
            pixels::RG32_FLOAT,
            float_read(pixels::RG32_FLOAT),
            WithColorBufferFloat,
        ),
        virgl::R32G32B32_FLOAT => native(
            gl::RGB32F,
            gl::RGB,
            gl::FLOAT,
            Float,
            pixels::RGB32_FLOAT,
            float_read(pixels::RGB32_FLOAT),
            Never,
        ),
        virgl::R32G32B32A32_FLOAT => native(
            gl::RGBA32F,
            gl::RGBA,
            gl::FLOAT,
            Float,
            pixels::RGBA32_FLOAT,
            float_read(pixels::RGBA32_FLOAT),
            WithColorBufferFloat,
        ),
        // Both packed float types are GL's in Gallium's bit order.
        virgl::R11G11B10_FLOAT => FormatInfo {
            block_bytes: 4,
            upload_texel_bytes: 4,
            ..native(
                gl::R11F_G11F_B10F,
                gl::RGB,
                gl::UNSIGNED_INT_10F_11F_11F_REV,
                Float,
                pixels::R32_UINT,
                Readback::Unsupported,
                WithColorBufferFloat,
            )
        },
        virgl::R9G9B9E5_FLOAT => native(
            gl::RGB9_E5,
            gl::RGB,
            gl::UNSIGNED_INT_5_9_9_9_REV,
            Float,
            pixels::R32_UINT,
            Readback::Unsupported,
            Never,
        ),
        virgl::R8_UINT => native(
            gl::R8UI,
            gl::RED_INTEGER,
            gl::UNSIGNED_BYTE,
            Uint,
            pixels::R8_UINT,
            uint_read(pixels::R8_UINT),
            Always,
        ),
        virgl::R8G8_UINT => native(
            gl::RG8UI,
            gl::RG_INTEGER,
            gl::UNSIGNED_BYTE,
            Uint,
            pixels::RG8_UINT,
            uint_read(pixels::RG8_UINT),
            Always,
        ),
        virgl::R8G8B8A8_UINT => native(
            gl::RGBA8UI,
            gl::RGBA_INTEGER,
            gl::UNSIGNED_BYTE,
            Uint,
            pixels::RGBA8_UINT,
            uint_read(pixels::RGBA8_UINT),
            Always,
        ),
        virgl::R8_SINT => native(
            gl::R8I,
            gl::RED_INTEGER,
            gl::BYTE,
            Int,
            pixels::R8_SINT,
            sint_read(pixels::R8_SINT),
            Always,
        ),
        virgl::R8G8_SINT => native(
            gl::RG8I,
            gl::RG_INTEGER,
            gl::BYTE,
            Int,
            pixels::RG8_SINT,
            sint_read(pixels::RG8_SINT),
            Always,
        ),
        virgl::R8G8B8A8_SINT => native(
            gl::RGBA8I,
            gl::RGBA_INTEGER,
            gl::BYTE,
            Int,
            pixels::RGBA8_SINT,
            sint_read(pixels::RGBA8_SINT),
            Always,
        ),
        virgl::R16_UINT => native(
            gl::R16UI,
            gl::RED_INTEGER,
            gl::UNSIGNED_SHORT,
            Uint,
            pixels::R16_UINT,
            uint_read(pixels::R16_UINT),
            Always,
        ),
        virgl::R16G16_UINT => native(
            gl::RG16UI,
            gl::RG_INTEGER,
            gl::UNSIGNED_SHORT,
            Uint,
            pixels::RG16_UINT,
            uint_read(pixels::RG16_UINT),
            Always,
        ),
        virgl::R16G16B16A16_UINT => native(
            gl::RGBA16UI,
            gl::RGBA_INTEGER,
            gl::UNSIGNED_SHORT,
            Uint,
            pixels::RGBA16_UINT,
            uint_read(pixels::RGBA16_UINT),
            Always,
        ),
        virgl::R16_SINT => native(
            gl::R16I,
            gl::RED_INTEGER,
            gl::SHORT,
            Int,
            pixels::R16_SINT,
            sint_read(pixels::R16_SINT),
            Always,
        ),
        virgl::R16G16_SINT => native(
            gl::RG16I,
            gl::RG_INTEGER,
            gl::SHORT,
            Int,
            pixels::RG16_SINT,
            sint_read(pixels::RG16_SINT),
            Always,
        ),
        virgl::R16G16B16A16_SINT => native(
            gl::RGBA16I,
            gl::RGBA_INTEGER,
            gl::SHORT,
            Int,
            pixels::RGBA16_SINT,
            sint_read(pixels::RGBA16_SINT),
            Always,
        ),
        virgl::R32_UINT => native(
            gl::R32UI,
            gl::RED_INTEGER,
            gl::UNSIGNED_INT,
            Uint,
            pixels::R32_UINT,
            uint_read(pixels::R32_UINT),
            Always,
        ),
        virgl::R32G32_UINT => native(
            gl::RG32UI,
            gl::RG_INTEGER,
            gl::UNSIGNED_INT,
            Uint,
            pixels::RG32_UINT,
            uint_read(pixels::RG32_UINT),
            Always,
        ),
        virgl::R32G32B32A32_UINT => native(
            gl::RGBA32UI,
            gl::RGBA_INTEGER,
            gl::UNSIGNED_INT,
            Uint,
            pixels::RGBA32_UINT,
            uint_read(pixels::RGBA32_UINT),
            Always,
        ),
        virgl::R32_SINT => native(
            gl::R32I,
            gl::RED_INTEGER,
            gl::INT,
            Int,
            pixels::R32_SINT,
            sint_read(pixels::R32_SINT),
            Always,
        ),
        virgl::R32G32_SINT => native(
            gl::RG32I,
            gl::RG_INTEGER,
            gl::INT,
            Int,
            pixels::RG32_SINT,
            sint_read(pixels::RG32_SINT),
            Always,
        ),
        virgl::R32G32B32A32_SINT => native(
            gl::RGBA32I,
            gl::RGBA_INTEGER,
            gl::INT,
            Int,
            pixels::RGBA32_SINT,
            sint_read(pixels::RGBA32_SINT),
            Always,
        ),
        virgl::Z16_UNORM => depth(
            gl::DEPTH_COMPONENT16,
            gl::DEPTH_COMPONENT,
            gl::UNSIGNED_SHORT,
            Aspect::Depth,
            Upload::Direct,
        ),
        virgl::Z32_FLOAT => depth(
            gl::DEPTH_COMPONENT32F,
            gl::DEPTH_COMPONENT,
            gl::FLOAT,
            Aspect::Depth,
            Upload::Direct,
        ),
        virgl::Z24X8_UNORM => depth(
            gl::DEPTH_COMPONENT24,
            gl::DEPTH_COMPONENT,
            gl::UNSIGNED_INT,
            Aspect::Depth,
            Upload::Depth24Low,
        ),
        virgl::X8Z24_UNORM => depth(
            gl::DEPTH_COMPONENT24,
            gl::DEPTH_COMPONENT,
            gl::UNSIGNED_INT,
            Aspect::Depth,
            Upload::Depth24High,
        ),
        virgl::Z24_UNORM_S8_UINT => depth(
            gl::DEPTH24_STENCIL8,
            gl::DEPTH_STENCIL,
            gl::UNSIGNED_INT_24_8,
            Aspect::DepthStencil,
            Upload::RotateDepthStencil,
        ),
        // Stencil in the low byte, depth above: GL's own order.
        virgl::S8_UINT_Z24_UNORM => depth(
            gl::DEPTH24_STENCIL8,
            gl::DEPTH_STENCIL,
            gl::UNSIGNED_INT_24_8,
            Aspect::DepthStencil,
            Upload::Direct,
        ),
        virgl::Z32_FLOAT_S8X24_UINT => depth(
            gl::DEPTH32F_STENCIL8,
            gl::DEPTH_STENCIL,
            gl::FLOAT_32_UNSIGNED_INT_24_8_REV,
            Aspect::DepthStencil,
            Upload::Direct,
        ),
        virgl::S8_UINT => depth(
            gl::STENCIL_INDEX8,
            gl::NONE,
            gl::NONE,
            Aspect::Stencil,
            Upload::Direct,
        ),
        virgl::RGTC1_UNORM => rgtc(gl::R8, gl::RED, gl::UNSIGNED_BYTE, 1, false),
        virgl::RGTC1_SNORM => rgtc(gl::R8_SNORM, gl::RED, gl::BYTE, 1, true),
        virgl::RGTC2_UNORM => rgtc(gl::RG8, gl::RG, gl::UNSIGNED_BYTE, 2, false),
        virgl::RGTC2_SNORM => rgtc(gl::RG8_SNORM, gl::RG, gl::BYTE, 2, true),
        _ => return None,
    })
}

/// 32-bit float formats, which GLES filters only with `OES_texture_float_linear`.
pub(crate) fn is_float32(info: &FormatInfo) -> bool {
    matches!(
        info.internal_format,
        gl::R32F | gl::RG32F | gl::RGB32F | gl::RGBA32F
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_is_consistent() {
        for format in 0..virgl::FORMAT_COUNT {
            let Some(info) = lookup(format) else { continue };
            assert!(info.block_bytes > 0, "format {format}");
            assert!(info.upload_texel_bytes > 0, "format {format}");
            if let Upload::Repack { from, to } = info.upload {
                assert_eq!(u32::from(from.bytes), info.block_bytes, "format {format}");
                assert_eq!(
                    u32::from(to.bytes),
                    info.upload_texel_bytes,
                    "format {format}"
                );
            }
            if let Readback::Color { guest, .. } = info.readback {
                assert_eq!(u32::from(guest.bytes), info.block_bytes, "format {format}");
            }
        }
    }
}
