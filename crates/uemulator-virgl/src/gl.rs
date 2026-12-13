//! The host GL the renderer draws with: the OpenGL ES 3.0 entry points WebGL2 has, shaped so one
//! method is one JavaScript import on the web (a WebGL2 call each) and `glow` can implement it
//! for the CLI (ANGLE's GLES 3.0).
//!
//! Conventions a host binding follows:
//!
//! - Objects are `u32` names the binding hands out, never 0. 0 means "none" wherever a name is
//!   taken (`bind_texture(TEXTURE_2D, 0)` unbinds), exactly as in GL. On the web the binding
//!   keeps a table from name to `WebGLTexture` and friends; `create_*` returns 0 when it fails
//!   (a lost context), which the renderer treats as "no object" and survives.
//! - Enums are GL's own numbers ([`constants`]); a binding passes them through.
//! - No pointers: uploads take `&[u8]` (exactly the bytes the call covers), readbacks go
//!   through a pixel-pack buffer (`read_pixels_to_pack_buffer`) and a fence, then
//!   `get_buffer_sub_data` once `client_wait_sync` says the fence passed. WebGL2 allows only a
//!   zero timeout, so `client_wait_sync` never blocks: it is a poll.
//! - Queries the renderer asks for (`get_query_result_available`, `get_query_result`) are
//!   polls too; WebGL2 makes a result visible only after the worker returned to its event loop,
//!   which the renderer copes with by asking again on a later [`poll`](crate::renderer::Renderer::poll).
//! - Extensions: `has_extension` answers and, on WebGL, enables (`getExtension`), so the
//!   renderer calls it once per extension at start. Entry points of an extension
//!   (`*_indexed`, `query_counter`) are only called after it said yes; a binding without the
//!   extension may make them do nothing.
//! - Errors are GL's: a call the host refuses sets the GL error and does nothing. The renderer
//!   never depends on `get_error` for correctness.

use crate::tgsi::Dialect;
use alloc::string::String;

/// What `client_wait_sync` found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncStatus {
    /// `ALREADY_SIGNALED` or `CONDITION_SATISFIED`.
    Signaled,
    /// `TIMEOUT_EXPIRED`: ask again later.
    Pending,
    /// `WAIT_FAILED`, or the sync is gone (a lost context): it will never signal.
    Failed,
}

/// The GLES 3.0 / WebGL2 calls the renderer makes. Method names are GL's in snake case, minus
/// the `gl` prefix; where GL has overloads (WebGL's `readPixels` with an offset, `uniform4uiv`
/// with a slice) the method says which one.
pub trait Gl {
    /// The GLSL the host compiles. GLSL ES 3.00 on WebGL2 and GLES; a desktop core profile
    /// without `ARB_ES3_compatibility` (macOS's 4.1) needs `Glsl330`, which the translator
    /// writes with the same semantics.
    fn dialect(&self) -> Dialect {
        Dialect::Gles300
    }

    // Extensions and limits.
    /// Whether the extension is available (and, on WebGL, enabled from now on). Names are the
    /// WebGL ones (`EXT_color_buffer_float`, `OES_draw_buffers_indexed`,
    /// `EXT_disjoint_timer_query_webgl2`); a GLES host answers for its own names of the same
    /// thing.
    fn has_extension(&mut self, name: &str) -> bool;
    /// `getParameter` of an integer limit.
    fn get_integer(&mut self, parameter: u32) -> i32;
    fn get_error(&mut self) -> u32;
    fn flush(&mut self);

    // Textures.
    fn create_texture(&mut self) -> u32;
    fn delete_texture(&mut self, texture: u32);
    fn active_texture(&mut self, unit: u32);
    fn bind_texture(&mut self, target: u32, texture: u32);
    fn tex_storage_2d(
        &mut self,
        target: u32,
        levels: u32,
        internal_format: u32,
        width: u32,
        height: u32,
    );
    fn tex_storage_3d(
        &mut self,
        target: u32,
        levels: u32,
        internal_format: u32,
        width: u32,
        height: u32,
        depth: u32,
    );
    /// `target` is `TEXTURE_2D` or a cube face (`TEXTURE_CUBE_MAP_POSITIVE_X + face`).
    #[allow(clippy::too_many_arguments)]
    fn tex_sub_image_2d(
        &mut self,
        target: u32,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: u32,
        data_type: u32,
        pixels: &[u8],
    );
    #[allow(clippy::too_many_arguments)]
    fn tex_sub_image_3d(
        &mut self,
        target: u32,
        level: u32,
        x: u32,
        y: u32,
        z: u32,
        width: u32,
        height: u32,
        depth: u32,
        format: u32,
        data_type: u32,
        pixels: &[u8],
    );
    fn tex_parameter_i(&mut self, target: u32, parameter: u32, value: i32);
    fn pixel_store_i(&mut self, parameter: u32, value: i32);

    // Samplers.
    fn create_sampler(&mut self) -> u32;
    fn delete_sampler(&mut self, sampler: u32);
    fn bind_sampler(&mut self, unit: u32, sampler: u32);
    fn sampler_parameter_i(&mut self, sampler: u32, parameter: u32, value: i32);
    fn sampler_parameter_f(&mut self, sampler: u32, parameter: u32, value: f32);

    // Buffers.
    fn create_buffer(&mut self) -> u32;
    fn delete_buffer(&mut self, buffer: u32);
    fn bind_buffer(&mut self, target: u32, buffer: u32);
    fn bind_buffer_range(&mut self, target: u32, index: u32, buffer: u32, offset: u32, size: u32);
    fn bind_buffer_base(&mut self, target: u32, index: u32, buffer: u32);
    /// `bufferData(target, size, usage)`: storage of `size` zero bytes.
    fn buffer_data_size(&mut self, target: u32, size: u32, usage: u32);
    fn buffer_sub_data(&mut self, target: u32, offset: u32, data: &[u8]);
    fn copy_buffer_sub_data(
        &mut self,
        read_target: u32,
        write_target: u32,
        read_offset: u32,
        write_offset: u32,
        size: u32,
    );
    /// WebGL2's `getBufferSubData`: only after a fence covering the writes has signaled, or it
    /// stalls (and WebGL warns).
    fn get_buffer_sub_data(&mut self, target: u32, offset: u32, data: &mut [u8]);

    // Framebuffers and renderbuffers.
    fn create_framebuffer(&mut self) -> u32;
    fn delete_framebuffer(&mut self, framebuffer: u32);
    fn bind_framebuffer(&mut self, target: u32, framebuffer: u32);
    fn framebuffer_texture_2d(
        &mut self,
        target: u32,
        attachment: u32,
        texture_target: u32,
        texture: u32,
        level: u32,
    );
    fn framebuffer_texture_layer(
        &mut self,
        target: u32,
        attachment: u32,
        texture: u32,
        level: u32,
        layer: u32,
    );
    fn framebuffer_renderbuffer(&mut self, target: u32, attachment: u32, renderbuffer: u32);
    fn check_framebuffer_status(&mut self, target: u32) -> u32;
    fn draw_buffers(&mut self, buffers: &[u32]);
    fn read_buffer(&mut self, buffer: u32);
    #[allow(clippy::too_many_arguments)]
    fn blit_framebuffer(&mut self, source: [i32; 4], destination: [i32; 4], mask: u32, filter: u32);
    fn clear_buffer_fv(&mut self, buffer: u32, draw_buffer: u32, value: [f32; 4]);
    fn clear_buffer_iv(&mut self, buffer: u32, draw_buffer: u32, value: [i32; 4]);
    fn clear_buffer_uiv(&mut self, buffer: u32, draw_buffer: u32, value: [u32; 4]);
    fn clear_buffer_fi(&mut self, buffer: u32, draw_buffer: u32, depth: f32, stencil: i32);
    /// WebGL2's `readPixels(x, y, width, height, format, type, offset)` into the bound
    /// `PIXEL_PACK_BUFFER`.
    #[allow(clippy::too_many_arguments)]
    fn read_pixels_to_pack_buffer(
        &mut self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: u32,
        data_type: u32,
        offset: u32,
    );
    fn create_renderbuffer(&mut self) -> u32;
    fn delete_renderbuffer(&mut self, renderbuffer: u32);
    fn bind_renderbuffer(&mut self, renderbuffer: u32);
    fn renderbuffer_storage(&mut self, internal_format: u32, width: u32, height: u32);

    // Fixed-function state.
    fn enable(&mut self, capability: u32);
    fn disable(&mut self, capability: u32);
    fn blend_equation_separate(&mut self, rgb: u32, alpha: u32);
    fn blend_func_separate(
        &mut self,
        source_rgb: u32,
        destination_rgb: u32,
        source_alpha: u32,
        destination_alpha: u32,
    );
    fn blend_color(&mut self, color: [f32; 4]);
    fn color_mask(&mut self, mask: [bool; 4]);
    /// `OES_draw_buffers_indexed`: `enableiOES(BLEND, buffer)` and friends.
    fn enable_indexed(&mut self, capability: u32, buffer: u32);
    fn disable_indexed(&mut self, capability: u32, buffer: u32);
    fn blend_equation_separate_indexed(&mut self, buffer: u32, rgb: u32, alpha: u32);
    fn blend_func_separate_indexed(
        &mut self,
        buffer: u32,
        source_rgb: u32,
        destination_rgb: u32,
        source_alpha: u32,
        destination_alpha: u32,
    );
    fn color_mask_indexed(&mut self, buffer: u32, mask: [bool; 4]);
    fn depth_func(&mut self, function: u32);
    fn depth_mask(&mut self, enabled: bool);
    fn depth_range(&mut self, near: f32, far: f32);
    fn stencil_func_separate(&mut self, face: u32, function: u32, reference: i32, mask: u32);
    fn stencil_op_separate(
        &mut self,
        face: u32,
        stencil_fail: u32,
        depth_fail: u32,
        depth_pass: u32,
    );
    fn stencil_mask_separate(&mut self, face: u32, mask: u32);
    fn cull_face(&mut self, mode: u32);
    fn front_face(&mut self, mode: u32);
    fn polygon_offset(&mut self, factor: f32, units: f32);
    fn line_width(&mut self, width: f32);
    fn scissor(&mut self, x: i32, y: i32, width: i32, height: i32);
    fn viewport(&mut self, x: i32, y: i32, width: i32, height: i32);

    // Vertex input and drawing.
    fn create_vertex_array(&mut self) -> u32;
    fn delete_vertex_array(&mut self, vertex_array: u32);
    fn bind_vertex_array(&mut self, vertex_array: u32);
    fn enable_vertex_attrib_array(&mut self, index: u32);
    fn disable_vertex_attrib_array(&mut self, index: u32);
    /// The attribute reads from the bound `ARRAY_BUFFER` at `offset`.
    fn vertex_attrib_pointer(
        &mut self,
        index: u32,
        size: u32,
        data_type: u32,
        normalized: bool,
        stride: u32,
        offset: u32,
    );
    fn vertex_attrib_i_pointer(
        &mut self,
        index: u32,
        size: u32,
        data_type: u32,
        stride: u32,
        offset: u32,
    );
    fn vertex_attrib_divisor(&mut self, index: u32, divisor: u32);
    fn vertex_attrib_4f(&mut self, index: u32, value: [f32; 4]);
    fn draw_arrays_instanced(&mut self, mode: u32, first: u32, count: u32, instances: u32);
    /// Indices from the bound `ELEMENT_ARRAY_BUFFER` at byte `offset`.
    fn draw_elements_instanced(
        &mut self,
        mode: u32,
        count: u32,
        index_type: u32,
        offset: u32,
        instances: u32,
    );

    // Shaders and programs.
    fn create_shader(&mut self, stage: u32) -> u32;
    fn delete_shader(&mut self, shader: u32);
    fn shader_source(&mut self, shader: u32, source: &str);
    fn compile_shader(&mut self, shader: u32);
    fn get_shader_compile_status(&mut self, shader: u32) -> bool;
    fn get_shader_info_log(&mut self, shader: u32) -> String;
    fn create_program(&mut self) -> u32;
    fn delete_program(&mut self, program: u32);
    fn attach_shader(&mut self, program: u32, shader: u32);
    fn link_program(&mut self, program: u32);
    fn get_program_link_status(&mut self, program: u32) -> bool;
    fn get_program_info_log(&mut self, program: u32) -> String;
    fn use_program(&mut self, program: u32);
    /// `None` for a uniform the program does not have (or the compiler removed).
    fn get_uniform_location(&mut self, program: u32, name: &str) -> Option<u32>;
    /// `None` for `INVALID_INDEX`.
    fn get_uniform_block_index(&mut self, program: u32, name: &str) -> Option<u32>;
    fn uniform_block_binding(&mut self, program: u32, block: u32, binding: u32);
    fn uniform_1i(&mut self, location: u32, value: i32);
    fn uniform_1f(&mut self, location: u32, value: f32);
    /// `uniform4uiv(location, values)`: `values.len()` is a multiple of four.
    fn uniform_4uiv(&mut self, location: u32, values: &[u32]);

    // Queries and syncs.
    fn create_query(&mut self) -> u32;
    fn delete_query(&mut self, query: u32);
    fn begin_query(&mut self, target: u32, query: u32);
    fn end_query(&mut self, target: u32);
    /// `EXT_disjoint_timer_query_webgl2`'s `queryCounterEXT(query, TIMESTAMP_EXT)`.
    fn query_counter(&mut self, query: u32);
    fn get_query_result_available(&mut self, query: u32) -> bool;
    fn get_query_result(&mut self, query: u32) -> u64;
    /// `fenceSync(SYNC_GPU_COMMANDS_COMPLETE, 0)`; 0 on failure.
    fn fence_sync(&mut self) -> u32;
    /// `clientWaitSync(sync, 0, 0)`.
    fn client_wait_sync(&mut self, sync: u32) -> SyncStatus;
    fn delete_sync(&mut self, sync: u32);
}

/// GL's enum values the renderer passes, from the GLES 3.0 headers (`GLES3/gl3.h`) and the
/// extensions named.
pub mod constants {
    pub const NONE: u32 = 0;
    pub const ZERO: u32 = 0;
    pub const ONE: u32 = 1;

    // Texture targets.
    pub const TEXTURE_2D: u32 = 0x0DE1;
    pub const TEXTURE_3D: u32 = 0x806F;
    pub const TEXTURE_2D_ARRAY: u32 = 0x8C1A;
    pub const TEXTURE_CUBE_MAP: u32 = 0x8513;
    pub const TEXTURE_CUBE_MAP_POSITIVE_X: u32 = 0x8515;
    pub const TEXTURE0: u32 = 0x84C0;

    // Texture and sampler parameters.
    pub const TEXTURE_MAG_FILTER: u32 = 0x2800;
    pub const TEXTURE_MIN_FILTER: u32 = 0x2801;
    pub const TEXTURE_WRAP_S: u32 = 0x2802;
    pub const TEXTURE_WRAP_T: u32 = 0x2803;
    pub const TEXTURE_WRAP_R: u32 = 0x8072;
    pub const TEXTURE_MIN_LOD: u32 = 0x813A;
    pub const TEXTURE_MAX_LOD: u32 = 0x813B;
    pub const TEXTURE_BASE_LEVEL: u32 = 0x813C;
    pub const TEXTURE_MAX_LEVEL: u32 = 0x813D;
    pub const TEXTURE_COMPARE_MODE: u32 = 0x884C;
    pub const TEXTURE_COMPARE_FUNC: u32 = 0x884D;
    pub const COMPARE_REF_TO_TEXTURE: u32 = 0x884E;
    /// `EXT_texture_filter_anisotropic`.
    pub const TEXTURE_MAX_ANISOTROPY: u32 = 0x84FE;
    pub const NEAREST: u32 = 0x2600;
    pub const LINEAR: u32 = 0x2601;
    pub const NEAREST_MIPMAP_NEAREST: u32 = 0x2700;
    pub const LINEAR_MIPMAP_NEAREST: u32 = 0x2701;
    pub const NEAREST_MIPMAP_LINEAR: u32 = 0x2702;
    pub const LINEAR_MIPMAP_LINEAR: u32 = 0x2703;
    pub const REPEAT: u32 = 0x2901;
    pub const CLAMP_TO_EDGE: u32 = 0x812F;
    pub const MIRRORED_REPEAT: u32 = 0x8370;

    // Comparison functions: `NEVER + PIPE_FUNC_*`, the two lists share their order.
    pub const NEVER: u32 = 0x0200;

    // Stencil operations.
    pub const KEEP: u32 = 0x1E00;
    pub const REPLACE: u32 = 0x1E01;
    pub const INCR: u32 = 0x1E02;
    pub const DECR: u32 = 0x1E03;
    pub const INVERT: u32 = 0x150A;
    pub const INCR_WRAP: u32 = 0x8507;
    pub const DECR_WRAP: u32 = 0x8508;

    // Blending.
    pub const FUNC_ADD: u32 = 0x8006;
    pub const MIN: u32 = 0x8007;
    pub const MAX: u32 = 0x8008;
    pub const FUNC_SUBTRACT: u32 = 0x800A;
    pub const FUNC_REVERSE_SUBTRACT: u32 = 0x800B;
    pub const SRC_COLOR: u32 = 0x0300;
    pub const ONE_MINUS_SRC_COLOR: u32 = 0x0301;
    pub const SRC_ALPHA: u32 = 0x0302;
    pub const ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
    pub const DST_ALPHA: u32 = 0x0304;
    pub const ONE_MINUS_DST_ALPHA: u32 = 0x0305;
    pub const DST_COLOR: u32 = 0x0306;
    pub const ONE_MINUS_DST_COLOR: u32 = 0x0307;
    pub const SRC_ALPHA_SATURATE: u32 = 0x0308;
    pub const CONSTANT_COLOR: u32 = 0x8001;
    pub const ONE_MINUS_CONSTANT_COLOR: u32 = 0x8002;
    pub const CONSTANT_ALPHA: u32 = 0x8003;
    pub const ONE_MINUS_CONSTANT_ALPHA: u32 = 0x8004;

    // Capabilities.
    pub const BLEND: u32 = 0x0BE2;
    pub const CULL_FACE: u32 = 0x0B44;
    pub const DEPTH_TEST: u32 = 0x0B71;
    pub const STENCIL_TEST: u32 = 0x0B90;
    pub const SCISSOR_TEST: u32 = 0x0C11;
    pub const DITHER: u32 = 0x0BD0;
    pub const POLYGON_OFFSET_FILL: u32 = 0x8037;
    pub const RASTERIZER_DISCARD: u32 = 0x8C89;
    pub const SAMPLE_ALPHA_TO_COVERAGE: u32 = 0x809E;

    pub const FRONT: u32 = 0x0404;
    pub const BACK: u32 = 0x0405;
    pub const FRONT_AND_BACK: u32 = 0x0408;
    pub const CW: u32 = 0x0900;
    pub const CCW: u32 = 0x0901;

    // Buffers.
    pub const ARRAY_BUFFER: u32 = 0x8892;
    pub const ELEMENT_ARRAY_BUFFER: u32 = 0x8893;
    pub const PIXEL_PACK_BUFFER: u32 = 0x88EB;
    pub const PIXEL_UNPACK_BUFFER: u32 = 0x88EC;
    pub const UNIFORM_BUFFER: u32 = 0x8A11;
    pub const COPY_READ_BUFFER: u32 = 0x8F36;
    pub const COPY_WRITE_BUFFER: u32 = 0x8F37;
    pub const DYNAMIC_DRAW: u32 = 0x88E8;
    pub const STREAM_READ: u32 = 0x88E1;

    // Framebuffers.
    pub const FRAMEBUFFER: u32 = 0x8D40;
    pub const READ_FRAMEBUFFER: u32 = 0x8CA8;
    pub const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
    pub const RENDERBUFFER: u32 = 0x8D41;
    pub const COLOR_ATTACHMENT0: u32 = 0x8CE0;
    pub const DEPTH_ATTACHMENT: u32 = 0x8D00;
    pub const STENCIL_ATTACHMENT: u32 = 0x8D20;
    pub const DEPTH_STENCIL_ATTACHMENT: u32 = 0x821A;
    pub const FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
    pub const COLOR_BUFFER_BIT: u32 = 0x4000;
    pub const DEPTH_BUFFER_BIT: u32 = 0x0100;
    pub const STENCIL_BUFFER_BIT: u32 = 0x0400;
    /// `clearBuffer*` buffer names.
    pub const COLOR: u32 = 0x1800;
    pub const DEPTH: u32 = 0x1801;
    pub const STENCIL: u32 = 0x1802;
    pub const DEPTH_STENCIL: u32 = 0x84F9;

    // Pixel transfer.
    pub const UNPACK_ROW_LENGTH: u32 = 0x0CF2;
    pub const UNPACK_ALIGNMENT: u32 = 0x0CF5;
    pub const PACK_ROW_LENGTH: u32 = 0x0D02;
    pub const PACK_ALIGNMENT: u32 = 0x0D05;
    pub const UNPACK_IMAGE_HEIGHT: u32 = 0x806E;

    // Pixel formats.
    pub const DEPTH_COMPONENT: u32 = 0x1902;
    pub const RED: u32 = 0x1903;
    pub const RGB: u32 = 0x1907;
    pub const RGBA: u32 = 0x1908;
    pub const RG: u32 = 0x8227;
    pub const RG_INTEGER: u32 = 0x8228;
    pub const RED_INTEGER: u32 = 0x8D94;
    pub const RGB_INTEGER: u32 = 0x8D98;
    pub const RGBA_INTEGER: u32 = 0x8D99;

    // Pixel types.
    pub const BYTE: u32 = 0x1400;
    pub const UNSIGNED_BYTE: u32 = 0x1401;
    pub const SHORT: u32 = 0x1402;
    pub const UNSIGNED_SHORT: u32 = 0x1403;
    pub const INT: u32 = 0x1404;
    pub const UNSIGNED_INT: u32 = 0x1405;
    pub const FLOAT: u32 = 0x1406;
    pub const HALF_FLOAT: u32 = 0x140B;
    pub const UNSIGNED_SHORT_5_6_5: u32 = 0x8363;
    pub const UNSIGNED_INT_2_10_10_10_REV: u32 = 0x8368;
    pub const INT_2_10_10_10_REV: u32 = 0x8D9F;
    pub const UNSIGNED_INT_24_8: u32 = 0x84FA;
    pub const UNSIGNED_INT_10F_11F_11F_REV: u32 = 0x8C3B;
    pub const UNSIGNED_INT_5_9_9_9_REV: u32 = 0x8C3E;
    pub const FLOAT_32_UNSIGNED_INT_24_8_REV: u32 = 0x8DAD;

    // Sized internal formats.
    pub const R8: u32 = 0x8229;
    pub const RG8: u32 = 0x822B;
    pub const RGB8: u32 = 0x8051;
    pub const RGBA8: u32 = 0x8058;
    pub const SRGB8: u32 = 0x8C41;
    pub const SRGB8_ALPHA8: u32 = 0x8C43;
    pub const R8_SNORM: u32 = 0x8F94;
    pub const RG8_SNORM: u32 = 0x8F95;
    pub const RGB8_SNORM: u32 = 0x8F96;
    pub const RGBA8_SNORM: u32 = 0x8F97;
    pub const RGB565: u32 = 0x8D62;
    pub const RGB10_A2: u32 = 0x8059;
    pub const RGB10_A2UI: u32 = 0x906F;
    pub const R16F: u32 = 0x822D;
    pub const RG16F: u32 = 0x822F;
    pub const RGB16F: u32 = 0x881B;
    pub const RGBA16F: u32 = 0x881A;
    pub const R32F: u32 = 0x822E;
    pub const RG32F: u32 = 0x8230;
    pub const RGB32F: u32 = 0x8815;
    pub const RGBA32F: u32 = 0x8814;
    pub const R11F_G11F_B10F: u32 = 0x8C3A;
    pub const RGB9_E5: u32 = 0x8C3D;
    pub const R8I: u32 = 0x8231;
    pub const R8UI: u32 = 0x8232;
    pub const R16I: u32 = 0x8233;
    pub const R16UI: u32 = 0x8234;
    pub const R32I: u32 = 0x8235;
    pub const R32UI: u32 = 0x8236;
    pub const RG8I: u32 = 0x8237;
    pub const RG8UI: u32 = 0x8238;
    pub const RG16I: u32 = 0x8239;
    pub const RG16UI: u32 = 0x823A;
    pub const RG32I: u32 = 0x823B;
    pub const RG32UI: u32 = 0x823C;
    pub const RGBA32UI: u32 = 0x8D70;
    pub const RGBA16UI: u32 = 0x8D76;
    pub const RGBA8UI: u32 = 0x8D7C;
    pub const RGBA32I: u32 = 0x8D82;
    pub const RGBA16I: u32 = 0x8D88;
    pub const RGBA8I: u32 = 0x8D8E;
    pub const DEPTH_COMPONENT16: u32 = 0x81A5;
    pub const DEPTH_COMPONENT24: u32 = 0x81A6;
    pub const DEPTH_COMPONENT32F: u32 = 0x8CAC;
    pub const DEPTH24_STENCIL8: u32 = 0x88F0;
    pub const DEPTH32F_STENCIL8: u32 = 0x8CAD;
    pub const STENCIL_INDEX8: u32 = 0x8D48;

    // Primitives: `PIPE_PRIM_*` from points to triangle fans share GL's numbers.
    pub const TRIANGLES: u32 = 0x0004;

    // Shaders.
    pub const FRAGMENT_SHADER: u32 = 0x8B30;
    pub const VERTEX_SHADER: u32 = 0x8B31;

    // Queries.
    pub const ANY_SAMPLES_PASSED: u32 = 0x8C2F;
    pub const ANY_SAMPLES_PASSED_CONSERVATIVE: u32 = 0x8D6A;
    pub const TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN: u32 = 0x8C88;
    /// `EXT_disjoint_timer_query_webgl2`.
    pub const TIME_ELAPSED: u32 = 0x88BF;

    // Limits.
    pub const MAX_TEXTURE_IMAGE_UNITS: u32 = 0x8872;
    pub const MAX_VERTEX_TEXTURE_IMAGE_UNITS: u32 = 0x8B4C;
    pub const MAX_COMBINED_TEXTURE_IMAGE_UNITS: u32 = 0x8B4D;
    pub const MAX_UNIFORM_BUFFER_BINDINGS: u32 = 0x8A2F;
    pub const MAX_DRAW_BUFFERS: u32 = 0x8824;
    pub const MAX_VERTEX_ATTRIBS: u32 = 0x8869;
}
