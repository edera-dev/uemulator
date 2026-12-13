//! The bytes of `struct virgl_caps_v1` and `struct virgl_caps_v2` (virglrenderer's
//! `src/virgl_hw.h`, which Mesa copies), the answers to `GET_CAPSET` for capsets 1 and 2. Mesa
//! asks for capset 2 when the kernel has `VIRTGPU_PARAM_CAPSET_QUERY_FIX` and falls back to 1;
//! the kernel copies at most what the host says the capset holds and Mesa keeps its own defaults
//! (`virgl_ws_fill_new_caps_defaults`) for the rest, so a short capset is not an error, only a
//! less capable host.
//!
//! What is advertised is what a GLES 3.0 host (WebGL2, or ANGLE's GLES 3.0) can honestly do, the
//! way virglrenderer fills it on a GLES host (`vrend_renderer_fill_caps`): GLSL 1.30, which Mesa
//! turns into about desktop GL 3.0 and GLES 3.0, and `HOST_IS_GLES`, which makes Mesa avoid what
//! GLES lacks. Every offset below was measured from the header with `offsetof`; the tests pin
//! them, and the struct is append-only, so they never move.

use alloc::vec::Vec;

/// `max_version` of each capset, both in `GET_CAPSET_INFO` and as the struct's first field.
pub const VIRGL_VERSION: u32 = 1;
pub const VIRGL2_VERSION: u32 = 2;
pub const VIRGL_BYTES: usize = 308;
pub const VIRGL2_BYTES: usize = 1408;

/// GLSL ES 3.00 is what virglrenderer reports as 130 on a GLES 3.0 host
/// (`vrend_fill_caps_glsl_version`). Below 130 Mesa lowers integers away; 140 would claim
/// GL 3.1's texture buffers, which WebGL2 does not have.
const GLSL_LEVEL: u32 = 130;

/// One 512-bit mask per kind of use, indexed by `virgl_formats`.
const FORMAT_MASK_BYTES: usize = 64;

// virgl_caps_v1.
const MAX_VERSION: usize = 0;
const SAMPLER_FORMATS: usize = 4;
const RENDER_FORMATS: usize = 68;
const DEPTH_STENCIL_FORMATS: usize = 132;
const VERTEX_BUFFER_FORMATS: usize = 196;
const BOOL_SET1: usize = 260;
const GLSL_LEVEL_AT: usize = 264;
const MAX_TEXTURE_ARRAY_LAYERS: usize = 268;
const MAX_STREAMOUT_BUFFERS: usize = 272;
const MAX_RENDER_TARGETS: usize = 280;
const MAX_SAMPLES: usize = 284;
const PRIMITIVE_MASK: usize = 288;
const MAX_UNIFORM_BLOCKS: usize = 296;
const MAX_VIEWPORTS: usize = 300;
const MAX_TEXTURE_GATHER_COMPONENTS: usize = 304;

// virgl_caps_v2, after the v1 struct.
const MIN_ALIASED_POINT_SIZE: usize = 308;
const MAX_VERTEX_OUTPUTS: usize = 352;
const MAX_VERTEX_ATTRIBS: usize = 356;
const MIN_TEXEL_OFFSET: usize = 364;
const UNIFORM_BUFFER_OFFSET_ALIGNMENT: usize = 384;
const CAPABILITY_BITS: usize = 392;
const MAX_VERTEX_ATTRIB_STRIDE: usize = 428;
const MAX_TEXTURE_2D_SIZE: usize = 484;
const MAX_TEXTURE_3D_SIZE: usize = 488;
const MAX_TEXTURE_CUBE_SIZE: usize = 492;
// `host_feature_check_version` (556) stays 0. Mesa reads several fields only above some version:
// from 12 on, for example, constant buffer 0's size comes from `max_const_buffer_size`, which is
// zero here, so the guest's GL would allow no uniforms at all. Raise it only together with every
// field the versions up to it add (Mesa's `virgl_screen.c`).
const READBACK_FORMATS: usize = 560;
const SCANOUT_FORMATS: usize = 624;
const RENDERER_NAME: usize = 696;
const RENDERER_NAME_BYTES: usize = 64;
const MAX_TEXTURE_SAMPLERS: usize = 764;
const MAX_UNIFORM_BLOCK_SIZE: usize = 1372;

// `struct virgl_caps_bool_set1` bits, in declaration order.
const BSET_INDEPENDENT_BLEND_ENABLE: u32 = 1 << 0;
const BSET_INDEPENDENT_BLEND_FUNC: u32 = 1 << 1;
/// Emulated without waiting: see `renderer/draw.rs`.
const BSET_CONDITIONAL_RENDER: u32 = 1 << 4;
const BSET_PRIMITIVE_RESTART: u32 = 1 << 6;
const BSET_BLEND_EQUATION_SEPARATE: u32 = 1 << 7;
const BSET_INSTANCE_ID: u32 = 1 << 8;
const BSET_INSTANCE_DIVISOR: u32 = 1 << 9;
const BSET_SEAMLESS_CUBE_MAP: u32 = 1 << 10;
/// Boolean on GLES: counters answer 0 or 1, as virglrenderer's GLES path does.
const BSET_OCCLUSION_QUERY: u32 = 1 << 11;
const BSET_TIMER_QUERY: u32 = 1 << 12;
const BSET_UNIFORM_BUFFERS: u32 = 1 << 18;

const CAP_HOST_IS_GLES: u32 = 1 << 19;

/// `PIPE_PRIM_*` points to triangle fans: GLES has no quads or polygons (`prim_mask` tells Mesa
/// which to lower).
const PRIMITIVES_POINTS_TO_TRIANGLE_FANS: u32 = (1 << 7) - 1;

use crate::formats::{
    B8G8R8A8_UNORM, B8G8R8X8_UNORM, FORMAT_COUNT, R8G8B8A8_UNORM, R8G8B8X8_UNORM,
};
use crate::gl::Gl;
use crate::renderer::{FormatUse, format_use};

/// What the scanout (a page canvas, a viewer frame) can show.
const SCANOUT: &[u32] = &[
    B8G8R8A8_UNORM,
    B8G8R8X8_UNORM,
    R8G8B8A8_UNORM,
    R8G8B8X8_UNORM,
];

/// Optional GLES and WebGL2 extensions that change what the renderer can do, and so what the
/// capset may claim. The renderer probes them at start (`Renderer::features`); build the capset
/// from the same answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostFeatures {
    /// `EXT_color_buffer_float`: float and R11G11B10 render targets. Mesa needs them for GLES
    /// 3.0 (`EXT_packed_float`'s R11G11B10 must render) and desktop GL 3.0.
    pub color_buffer_float: bool,
    /// `OES_draw_buffers_indexed`: per-target blend state and masks (`EXT_draw_buffers2`, which
    /// desktop GL 3.0 needs).
    pub draw_buffers_indexed: bool,
    /// `EXT_disjoint_timer_query_webgl2` (or `EXT_disjoint_timer_query` on GLES).
    pub timer_query: bool,
    /// `OES_texture_float_linear`: 32-bit float textures may be filtered.
    pub float_linear: bool,
}

impl HostFeatures {
    pub fn probe(gl: &mut impl Gl) -> HostFeatures {
        HostFeatures {
            color_buffer_float: gl.has_extension("EXT_color_buffer_float"),
            draw_buffers_indexed: gl.has_extension("OES_draw_buffers_indexed"),
            timer_query: gl.has_extension("EXT_disjoint_timer_query_webgl2")
                || gl.has_extension("EXT_disjoint_timer_query"),
            float_linear: gl.has_extension("OES_texture_float_linear"),
        }
    }

    /// One bit per field, for a host that probes in one place (the web page's render worker)
    /// and builds the capset in another (the emulator's module): `uw_set_gpu` takes this word.
    /// Bits are append-only; an unknown bit is ignored.
    pub fn to_bits(self) -> u32 {
        let mut bits = 0;
        for (bit, set) in [
            (HostFeatures::COLOR_BUFFER_FLOAT, self.color_buffer_float),
            (
                HostFeatures::DRAW_BUFFERS_INDEXED,
                self.draw_buffers_indexed,
            ),
            (HostFeatures::TIMER_QUERY, self.timer_query),
            (HostFeatures::FLOAT_LINEAR, self.float_linear),
        ] {
            if set {
                bits |= bit;
            }
        }
        bits
    }

    pub fn from_bits(bits: u32) -> HostFeatures {
        HostFeatures {
            color_buffer_float: bits & HostFeatures::COLOR_BUFFER_FLOAT != 0,
            draw_buffers_indexed: bits & HostFeatures::DRAW_BUFFERS_INDEXED != 0,
            timer_query: bits & HostFeatures::TIMER_QUERY != 0,
            float_linear: bits & HostFeatures::FLOAT_LINEAR != 0,
        }
    }

    const COLOR_BUFFER_FLOAT: u32 = 1 << 0;
    const DRAW_BUFFERS_INDEXED: u32 = 1 << 1;
    const TIMER_QUERY: u32 = 1 << 2;
    const FLOAT_LINEAR: u32 = 1 << 3;
}

/// What the host's GL reports, for the capsets. On the web, the WebGL2 context's `getParameter`
/// answers; `Default` is the minimum GLES 3.0 guarantees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostLimits {
    /// `MAX_TEXTURE_SIZE`.
    pub max_texture_size: u32,
    /// `MAX_3D_TEXTURE_SIZE`.
    pub max_3d_texture_size: u32,
    /// `MAX_CUBE_MAP_TEXTURE_SIZE`.
    pub max_cube_map_size: u32,
    /// `MAX_ARRAY_TEXTURE_LAYERS`.
    pub max_array_layers: u32,
    /// `MAX_DRAW_BUFFERS`.
    pub max_draw_buffers: u32,
    /// `MAX_SAMPLES`.
    pub max_samples: u32,
    /// `MAX_VERTEX_ATTRIBS`.
    pub max_vertex_attribs: u32,
    /// `MAX_VERTEX_OUTPUT_COMPONENTS`, in components (four per vector).
    pub max_vertex_output_components: u32,
    /// `MAX_FRAGMENT_UNIFORM_BLOCKS` (per stage, as the guest counts them).
    pub max_uniform_blocks: u32,
    /// `MAX_UNIFORM_BLOCK_SIZE`, in bytes.
    pub max_uniform_block_size: u32,
    /// `UNIFORM_BUFFER_OFFSET_ALIGNMENT`, in bytes.
    pub uniform_buffer_offset_alignment: u32,
    /// `MAX_TEXTURE_IMAGE_UNITS`.
    pub max_texture_units: u32,
    /// `MIN_PROGRAM_TEXEL_OFFSET` and `MAX_PROGRAM_TEXEL_OFFSET`.
    pub texel_offsets: (i32, i32),
}

impl Default for HostLimits {
    /// The GLES 3.0 minimums (the spec's table 6.3x "Implementation Dependent Values").
    fn default() -> HostLimits {
        HostLimits {
            max_texture_size: 2048,
            max_3d_texture_size: 256,
            max_cube_map_size: 2048,
            max_array_layers: 256,
            max_draw_buffers: 4,
            max_samples: 4,
            max_vertex_attribs: 16,
            max_vertex_output_components: 64,
            max_uniform_blocks: 12,
            max_uniform_block_size: 16384,
            uniform_buffer_offset_alignment: 256,
            max_texture_units: 16,
            texel_offsets: (-8, 7),
        }
    }
}

/// Capset 1 (`VIRGL`): `struct virgl_caps_v1`, for a host without any optional extension.
pub fn capset_v1(limits: &HostLimits) -> Vec<u8> {
    capset_v1_with(limits, &HostFeatures::default())
}

/// Capset 1 for a host with `features`.
pub fn capset_v1_with(limits: &HostLimits, features: &HostFeatures) -> Vec<u8> {
    let mut caps = Caps(alloc::vec![0; VIRGL_BYTES]);
    caps.fill_v1(limits, features, VIRGL_VERSION);
    caps.0
}

/// Capset 2 (`VIRGL2`): `struct virgl_caps_v2`. `renderer` names the host GL (at most 63 bytes
/// are kept). Mesa puts it in the guest's `GL_RENDERER` ("virgl (renderer)") only from
/// `host_feature_check_version` 5 on, which this capset does not claim, so the guest sees plain
/// "virgl" for now.
pub fn capset_v2(limits: &HostLimits, renderer: &str) -> Vec<u8> {
    capset_v2_with(limits, renderer, &HostFeatures::default())
}

/// Capset 2 for a host with `features`. With `color_buffer_float` the guest's Mesa reaches
/// GLES 3.0; with `draw_buffers_indexed` as well, desktop GL 3.0 (Mesa's `compute_version`).
/// Without them it stops at GLES 2.0 and GL 2.1.
pub fn capset_v2_with(limits: &HostLimits, renderer: &str, features: &HostFeatures) -> Vec<u8> {
    let mut caps = Caps(alloc::vec![0; VIRGL2_BYTES]);
    caps.fill_v1(limits, features, VIRGL2_VERSION);
    // Mesa's defaults where nothing better is known; a zeroed capset would make them all 0.
    let point_and_line = [1.0f32, 255.0, 1.0, 190.0, 1.0, 10.0, 0.0, 10.0, 15.0];
    for (index, value) in point_and_line.iter().enumerate() {
        caps.float(MIN_ALIASED_POINT_SIZE + index * 4, *value);
    }
    caps.word(MAX_VERTEX_OUTPUTS, limits.max_vertex_output_components / 4);
    caps.word(MAX_VERTEX_ATTRIBS, limits.max_vertex_attribs);
    let (min_offset, max_offset) = limits.texel_offsets;
    caps.word(MIN_TEXEL_OFFSET, min_offset as u32);
    caps.word(MIN_TEXEL_OFFSET + 4, max_offset as u32);
    caps.word(
        UNIFORM_BUFFER_OFFSET_ALIGNMENT,
        limits.uniform_buffer_offset_alignment,
    );
    caps.word(CAPABILITY_BITS, CAP_HOST_IS_GLES);
    // GLES 3.0 has `MAX_VERTEX_ATTRIB_STRIDE` only from 3.1; 2048 is its minimum there and what
    // WebGL2 implementations accept.
    caps.word(MAX_VERTEX_ATTRIB_STRIDE, 2048);
    caps.word(MAX_TEXTURE_2D_SIZE, limits.max_texture_size);
    caps.word(MAX_TEXTURE_3D_SIZE, limits.max_3d_texture_size);
    caps.word(MAX_TEXTURE_CUBE_SIZE, limits.max_cube_map_size);
    caps.formats_where(READBACK_FORMATS, |usage| usage.readback);
    caps.formats(SCANOUT_FORMATS, SCANOUT);
    let name = renderer.as_bytes();
    let kept = name.len().min(RENDERER_NAME_BYTES - 1);
    caps.0[RENDERER_NAME..RENDERER_NAME + kept].copy_from_slice(&name[..kept]);
    caps.word(MAX_TEXTURE_SAMPLERS, limits.max_texture_units);
    caps.word(MAX_UNIFORM_BLOCK_SIZE, limits.max_uniform_block_size);
    caps.0
}

struct Caps(Vec<u8>);

impl Caps {
    fn fill_v1(&mut self, limits: &HostLimits, features: &HostFeatures, version: u32) {
        self.word(MAX_VERSION, version);
        // The formats are the renderer's own table: what it can hold, render, attach as depth
        // and fetch as vertices. RGTC is decompressed on upload, so sampling it is honest.
        let float = features.color_buffer_float;
        self.formats_where(SAMPLER_FORMATS, |usage| usage.sample);
        self.formats_where(RENDER_FORMATS, |usage| usage.render(float));
        self.formats_where(DEPTH_STENCIL_FORMATS, |usage| usage.depth_stencil);
        self.formats_where(VERTEX_BUFFER_FORMATS, |usage| usage.vertex);
        let mut bool_set = BSET_PRIMITIVE_RESTART
            | BSET_BLEND_EQUATION_SEPARATE
            | BSET_INSTANCE_ID
            | BSET_INSTANCE_DIVISOR
            | BSET_SEAMLESS_CUBE_MAP
            | BSET_UNIFORM_BUFFERS
            | BSET_OCCLUSION_QUERY
            | BSET_CONDITIONAL_RENDER;
        if features.draw_buffers_indexed {
            bool_set |= BSET_INDEPENDENT_BLEND_ENABLE | BSET_INDEPENDENT_BLEND_FUNC;
        }
        if features.timer_query {
            bool_set |= BSET_TIMER_QUERY;
        }
        self.word(BOOL_SET1, bool_set);
        self.word(GLSL_LEVEL_AT, GLSL_LEVEL);
        self.word(MAX_TEXTURE_ARRAY_LAYERS, limits.max_array_layers);
        // Transform feedback: claimed but not implemented (stream output is dropped, with a
        // log line). Mesa offers GLES 3.0 and GL 3.0 only with it, and few programs use it.
        self.word(MAX_STREAMOUT_BUFFERS, 4);
        self.word(MAX_RENDER_TARGETS, limits.max_draw_buffers);
        // One sample: Mesa then fakes multisampling (`PIPE_CAP_FAKE_SW_MSAA`), which is what
        // the renderer does with every multisampled resource; more would need
        // `texture_multisample` for GL 3.0 and real MSAA (M6). `limits.max_samples` waits for it.
        let _ = limits.max_samples;
        self.word(MAX_SAMPLES, 1);
        self.word(PRIMITIVE_MASK, PRIMITIVES_POINTS_TO_TRIANGLE_FANS);
        self.word(MAX_UNIFORM_BLOCKS, limits.max_uniform_blocks);
        self.word(MAX_VIEWPORTS, 1);
        // `textureGather` is GLES 3.1.
        self.word(MAX_TEXTURE_GATHER_COMPONENTS, 0);
    }

    fn word(&mut self, at: usize, value: u32) {
        self.0[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn float(&mut self, at: usize, value: f32) {
        self.word(at, value.to_bits());
    }

    fn formats_where(&mut self, mask: usize, wanted: impl Fn(&FormatUse) -> bool) {
        for format in 0..FORMAT_COUNT.min(FORMAT_MASK_BYTES as u32 * 8) {
            if wanted(&format_use(format)) {
                self.formats(mask, &[format]);
            }
        }
    }

    fn formats(&mut self, mask: usize, formats: &[u32]) {
        for &format in formats {
            let bit = format as usize;
            debug_assert!(bit < FORMAT_MASK_BYTES * 8);
            self.0[mask + bit / 8] |= 1 << (bit % 8);
        }
    }
}

#[cfg(test)]
mod tests;
