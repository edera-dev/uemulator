//! `uemulator_virgl::gl::Gl` over `glow`, on the render thread's context. The renderer speaks
//! GLES 3.0 / WebGL2; on a desktop core profile (macOS's 4.1, the 3.3 fallbacks) this adapter
//! makes the differences invisible to it:
//!
//! - Primitive restart: GLES always restarts at the index type's largest value
//!   (`PRIMITIVE_RESTART_FIXED_INDEX`, 4.3 on the desktop), so `PRIMITIVE_RESTART` stays on and
//!   its index follows the type of each indexed draw.
//! - Points: GLES takes the size from `gl_PointSize` and always makes sprites; a core profile
//!   makes sprites too but needs `PROGRAM_POINT_SIZE` on for the shader's size to count.
//! - `glTexStorage*` is 4.2: without it, storage is every level specified with
//!   `glTexImage*` and the level range clamped as immutable storage would.
//! - Wide lines are an error in a forward-compatible core profile; widths are clamped to 1.
//! - `ANY_SAMPLES_PASSED_CONSERVATIVE` is 4.3; the exact query answers the same question.
//! - `glGetBufferSubData` is desktop only, so reads map the buffer on every host.
//!
//! Object names are GL's own (glow's `Native*` wrap them), so a `u32` crosses unchanged. Syncs
//! are pointers in GL and get names from a table here.

use std::collections::HashMap;
use std::num::NonZeroU32;

use glow::HasContext;
use uemulator_virgl::gl::{Gl, SyncStatus};
use uemulator_virgl::tgsi::Dialect;

use super::context::GlContext;

// Desktop enums the GLES headers (`uemulator_virgl::gl::constants`) do not have.
const PRIMITIVE_RESTART: u32 = 0x8F9D;
const PROGRAM_POINT_SIZE: u32 = 0x8642;
const TIMESTAMP: u32 = 0x8E28;
const ANY_SAMPLES_PASSED: u32 = 0x8C2F;
const ANY_SAMPLES_PASSED_CONSERVATIVE: u32 = 0x8D6A;
// 16-bit normalized formats (`EXT_texture_norm16` on GLES).
const R16: u32 = 0x822A;
const RG16: u32 = 0x822C;
const RGB16: u32 = 0x8054;
const RGBA16: u32 = 0x805B;

type PrimitiveRestartIndex = unsafe extern "system" fn(u32);

pub(super) struct GlowGl {
    context: GlContext,
    /// A desktop profile, not GLES.
    desktop: bool,
    /// `(major, minor)` of the context.
    version: (u32, u32),
    texture_storage: bool,
    primitive_restart_index: Option<PrimitiveRestartIndex>,
    restart_index: u32,
    syncs: HashMap<u32, glow::NativeFence>,
    next_sync: u32,
}

fn wrap<T>(name: u32, make: fn(NonZeroU32) -> T) -> Option<T> {
    NonZeroU32::new(name).map(make)
}

/// The format and type a `glTexImage*` with no data needs for `internal_format`: any pair the
/// spec allows will do, as no pixels are passed.
fn unpack_format(internal_format: u32) -> (u32, u32) {
    use uemulator_virgl::gl::constants as gl;
    match internal_format {
        gl::R8 => (gl::RED, gl::UNSIGNED_BYTE),
        gl::RG8 => (gl::RG, gl::UNSIGNED_BYTE),
        gl::RGB8 | gl::SRGB8 => (gl::RGB, gl::UNSIGNED_BYTE),
        gl::R8_SNORM => (gl::RED, gl::BYTE),
        gl::RG8_SNORM => (gl::RG, gl::BYTE),
        gl::RGB8_SNORM => (gl::RGB, gl::BYTE),
        gl::RGBA8_SNORM => (gl::RGBA, gl::BYTE),
        gl::RGB565 => (gl::RGB, gl::UNSIGNED_SHORT_5_6_5),
        gl::RGB10_A2 => (gl::RGBA, gl::UNSIGNED_INT_2_10_10_10_REV),
        gl::RGB10_A2UI => (gl::RGBA_INTEGER, gl::UNSIGNED_INT_2_10_10_10_REV),
        R16 => (gl::RED, gl::UNSIGNED_SHORT),
        RG16 => (gl::RG, gl::UNSIGNED_SHORT),
        RGB16 => (gl::RGB, gl::UNSIGNED_SHORT),
        RGBA16 => (gl::RGBA, gl::UNSIGNED_SHORT),
        gl::R16F => (gl::RED, gl::HALF_FLOAT),
        gl::RG16F => (gl::RG, gl::HALF_FLOAT),
        gl::RGB16F => (gl::RGB, gl::HALF_FLOAT),
        gl::RGBA16F => (gl::RGBA, gl::HALF_FLOAT),
        gl::R32F => (gl::RED, gl::FLOAT),
        gl::RG32F => (gl::RG, gl::FLOAT),
        gl::RGB32F | gl::R11F_G11F_B10F | gl::RGB9_E5 => (gl::RGB, gl::FLOAT),
        gl::RGBA32F => (gl::RGBA, gl::FLOAT),
        gl::R8I => (gl::RED_INTEGER, gl::BYTE),
        gl::R8UI => (gl::RED_INTEGER, gl::UNSIGNED_BYTE),
        gl::R16I => (gl::RED_INTEGER, gl::SHORT),
        gl::R16UI => (gl::RED_INTEGER, gl::UNSIGNED_SHORT),
        gl::R32I => (gl::RED_INTEGER, gl::INT),
        gl::R32UI => (gl::RED_INTEGER, gl::UNSIGNED_INT),
        gl::RG8I => (gl::RG_INTEGER, gl::BYTE),
        gl::RG8UI => (gl::RG_INTEGER, gl::UNSIGNED_BYTE),
        gl::RG16I => (gl::RG_INTEGER, gl::SHORT),
        gl::RG16UI => (gl::RG_INTEGER, gl::UNSIGNED_SHORT),
        gl::RG32I => (gl::RG_INTEGER, gl::INT),
        gl::RG32UI => (gl::RG_INTEGER, gl::UNSIGNED_INT),
        gl::RGBA8I => (gl::RGBA_INTEGER, gl::BYTE),
        gl::RGBA8UI => (gl::RGBA_INTEGER, gl::UNSIGNED_BYTE),
        gl::RGBA16I => (gl::RGBA_INTEGER, gl::SHORT),
        gl::RGBA16UI => (gl::RGBA_INTEGER, gl::UNSIGNED_SHORT),
        gl::RGBA32I => (gl::RGBA_INTEGER, gl::INT),
        gl::RGBA32UI => (gl::RGBA_INTEGER, gl::UNSIGNED_INT),
        gl::DEPTH_COMPONENT16 => (gl::DEPTH_COMPONENT, gl::UNSIGNED_SHORT),
        gl::DEPTH_COMPONENT24 => (gl::DEPTH_COMPONENT, gl::UNSIGNED_INT),
        gl::DEPTH_COMPONENT32F => (gl::DEPTH_COMPONENT, gl::FLOAT),
        gl::DEPTH24_STENCIL8 => (gl::DEPTH_STENCIL, gl::UNSIGNED_INT_24_8),
        gl::DEPTH32F_STENCIL8 => (gl::DEPTH_STENCIL, gl::FLOAT_32_UNSIGNED_INT_24_8_REV),
        _ => (gl::RGBA, gl::UNSIGNED_BYTE),
    }
}

/// The largest index of a type, where GLES restarts.
fn restart_index_for(index_type: u32) -> u32 {
    use uemulator_virgl::gl::constants as gl;
    match index_type {
        gl::UNSIGNED_BYTE => u8::MAX.into(),
        gl::UNSIGNED_SHORT => u16::MAX.into(),
        _ => u32::MAX,
    }
}

impl GlowGl {
    /// Takes the context over and sets the state the GLES emulation keeps on for good.
    pub fn new(context: GlContext) -> GlowGl {
        let version = context.gl.version();
        let desktop = !version.is_embedded;
        let version_pair = (version.major, version.minor);
        let texture_storage = !desktop
            || version_pair >= (4, 2)
            || context
                .gl
                .supported_extensions()
                .contains("GL_ARB_texture_storage");
        let primitive_restart_index = if desktop {
            let address = context.proc_address(c"glPrimitiveRestartIndex");
            // Safety: the entry point's signature, when the context has it (3.1 and later).
            (!address.is_null()).then(|| unsafe {
                std::mem::transmute::<*const std::ffi::c_void, PrimitiveRestartIndex>(address)
            })
        } else {
            None
        };
        if desktop {
            // Safety: the context is current on this thread.
            unsafe {
                context.gl.enable(PRIMITIVE_RESTART);
                context.gl.enable(PROGRAM_POINT_SIZE);
            }
        }
        let mut gl = GlowGl {
            context,
            desktop,
            version: version_pair,
            texture_storage,
            primitive_restart_index,
            restart_index: 0,
            syncs: HashMap::new(),
            next_sync: 1,
        };
        gl.set_restart_index(u32::MAX);
        gl
    }

    pub fn context(&self) -> &glow::Context {
        &self.context.gl
    }

    fn gl(&self) -> &glow::Context {
        &self.context.gl
    }

    fn set_restart_index(&mut self, index: u32) {
        if self.restart_index == index {
            return;
        }
        if let Some(primitive_restart_index) = self.primitive_restart_index {
            // Safety: loaded from this context, which is current.
            unsafe { primitive_restart_index(index) };
            self.restart_index = index;
        }
    }

    /// `glTexStorage*` by hand: every level of every face or layer with no data. A bound
    /// unpack buffer would turn the null pointer into an offset into it, so it is unbound for
    /// the duration.
    fn emulate_storage(
        &mut self,
        target: u32,
        levels: u32,
        internal_format: u32,
        size: (u32, u32, u32),
        three_d: bool,
    ) {
        use uemulator_virgl::gl::constants as gl;
        let (format, data_type) = unpack_format(internal_format);
        let gl = self.gl();
        // Safety: the context is current; no pixels are read.
        unsafe {
            let unpack = gl.get_parameter_i32(glow::PIXEL_UNPACK_BUFFER_BINDING);
            gl.bind_buffer(gl::PIXEL_UNPACK_BUFFER, None);
            let (width, height, depth) = size;
            for level in 0..levels {
                let level_width = (width >> level).max(1) as i32;
                let level_height = (height >> level).max(1) as i32;
                if three_d {
                    // Only a 3D texture's depth shrinks with the level; arrays keep their layers.
                    let level_depth = if target == gl::TEXTURE_3D {
                        (depth >> level).max(1)
                    } else {
                        depth
                    } as i32;
                    gl.tex_image_3d(
                        target,
                        level as i32,
                        internal_format as i32,
                        level_width,
                        level_height,
                        level_depth,
                        0,
                        format,
                        data_type,
                        glow::PixelUnpackData::Slice(None),
                    );
                    continue;
                }
                let faces: &[u32] = if target == gl::TEXTURE_CUBE_MAP {
                    &[0, 1, 2, 3, 4, 5]
                } else {
                    &[0]
                };
                for face in faces {
                    let face_target = if target == gl::TEXTURE_CUBE_MAP {
                        gl::TEXTURE_CUBE_MAP_POSITIVE_X + face
                    } else {
                        target
                    };
                    gl.tex_image_2d(
                        face_target,
                        level as i32,
                        internal_format as i32,
                        level_width,
                        level_height,
                        0,
                        format,
                        data_type,
                        glow::PixelUnpackData::Slice(None),
                    );
                }
            }
            gl.tex_parameter_i32(
                target,
                gl::TEXTURE_MAX_LEVEL,
                levels.saturating_sub(1) as i32,
            );
            gl.bind_buffer(
                gl::PIXEL_UNPACK_BUFFER,
                wrap(unpack as u32, glow::NativeBuffer),
            );
        }
    }
}

// Every method is a GL call on the context this thread made current; the safety argument is the
// same everywhere, so the `unsafe` blocks carry no comment of their own.
impl Gl for GlowGl {
    fn dialect(&self) -> Dialect {
        self.context.dialect
    }

    fn has_extension(&mut self, name: &str) -> bool {
        if self.desktop {
            // Core desktop GL has these without the WebGL names: float render targets and
            // linear float filtering since 3.0, timer queries since 3.3, per-buffer blending
            // since 4.0 (glow loads only the core `*i` entry points).
            return match name {
                "EXT_color_buffer_float" | "OES_texture_float_linear" => true,
                "EXT_disjoint_timer_query_webgl2" | "EXT_disjoint_timer_query" => {
                    self.version >= (3, 3)
                }
                "OES_draw_buffers_indexed" => self.version >= (4, 0),
                _ => self
                    .gl()
                    .supported_extensions()
                    .contains(&format!("GL_{name}")),
            };
        }
        match name {
            // GLES 3.2 has the core entry points glow loads; the OES ones it would not find.
            "OES_draw_buffers_indexed" => self.version >= (3, 2),
            // glow loads `glQueryCounter`, not the EXT name a GLES driver exports.
            "EXT_disjoint_timer_query_webgl2" | "EXT_disjoint_timer_query" => false,
            _ => self
                .gl()
                .supported_extensions()
                .contains(&format!("GL_{name}")),
        }
    }

    fn get_integer(&mut self, parameter: u32) -> i32 {
        unsafe { self.gl().get_parameter_i32(parameter) }
    }

    fn get_error(&mut self) -> u32 {
        unsafe { self.gl().get_error() }
    }

    fn flush(&mut self) {
        unsafe { self.gl().flush() }
    }

    fn create_texture(&mut self) -> u32 {
        unsafe { self.gl().create_texture().map_or(0, |name| name.0.get()) }
    }

    fn delete_texture(&mut self, texture: u32) {
        if let Some(texture) = wrap(texture, glow::NativeTexture) {
            unsafe { self.gl().delete_texture(texture) }
        }
    }

    fn active_texture(&mut self, unit: u32) {
        unsafe { self.gl().active_texture(unit) }
    }

    fn bind_texture(&mut self, target: u32, texture: u32) {
        unsafe {
            self.gl()
                .bind_texture(target, wrap(texture, glow::NativeTexture))
        }
    }

    fn tex_storage_2d(
        &mut self,
        target: u32,
        levels: u32,
        internal_format: u32,
        width: u32,
        height: u32,
    ) {
        if !self.texture_storage {
            self.emulate_storage(target, levels, internal_format, (width, height, 1), false);
            return;
        }
        unsafe {
            self.gl().tex_storage_2d(
                target,
                levels as i32,
                internal_format,
                width as i32,
                height as i32,
            )
        }
    }

    fn tex_storage_3d(
        &mut self,
        target: u32,
        levels: u32,
        internal_format: u32,
        width: u32,
        height: u32,
        depth: u32,
    ) {
        if !self.texture_storage {
            self.emulate_storage(
                target,
                levels,
                internal_format,
                (width, height, depth),
                true,
            );
            return;
        }
        unsafe {
            self.gl().tex_storage_3d(
                target,
                levels as i32,
                internal_format,
                width as i32,
                height as i32,
                depth as i32,
            )
        }
    }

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
    ) {
        unsafe {
            self.gl().tex_sub_image_2d(
                target,
                level as i32,
                x as i32,
                y as i32,
                width as i32,
                height as i32,
                format,
                data_type,
                glow::PixelUnpackData::Slice(Some(pixels)),
            )
        }
    }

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
    ) {
        unsafe {
            self.gl().tex_sub_image_3d(
                target,
                level as i32,
                x as i32,
                y as i32,
                z as i32,
                width as i32,
                height as i32,
                depth as i32,
                format,
                data_type,
                glow::PixelUnpackData::Slice(Some(pixels)),
            )
        }
    }

    fn tex_parameter_i(&mut self, target: u32, parameter: u32, value: i32) {
        unsafe { self.gl().tex_parameter_i32(target, parameter, value) }
    }

    fn pixel_store_i(&mut self, parameter: u32, value: i32) {
        unsafe { self.gl().pixel_store_i32(parameter, value) }
    }

    fn create_sampler(&mut self) -> u32 {
        unsafe { self.gl().create_sampler().map_or(0, |name| name.0.get()) }
    }

    fn delete_sampler(&mut self, sampler: u32) {
        if let Some(sampler) = wrap(sampler, glow::NativeSampler) {
            unsafe { self.gl().delete_sampler(sampler) }
        }
    }

    fn bind_sampler(&mut self, unit: u32, sampler: u32) {
        unsafe {
            self.gl()
                .bind_sampler(unit, wrap(sampler, glow::NativeSampler))
        }
    }

    fn sampler_parameter_i(&mut self, sampler: u32, parameter: u32, value: i32) {
        if let Some(sampler) = wrap(sampler, glow::NativeSampler) {
            unsafe { self.gl().sampler_parameter_i32(sampler, parameter, value) }
        }
    }

    fn sampler_parameter_f(&mut self, sampler: u32, parameter: u32, value: f32) {
        if let Some(sampler) = wrap(sampler, glow::NativeSampler) {
            unsafe { self.gl().sampler_parameter_f32(sampler, parameter, value) }
        }
    }

    fn create_buffer(&mut self) -> u32 {
        unsafe { self.gl().create_buffer().map_or(0, |name| name.0.get()) }
    }

    fn delete_buffer(&mut self, buffer: u32) {
        if let Some(buffer) = wrap(buffer, glow::NativeBuffer) {
            unsafe { self.gl().delete_buffer(buffer) }
        }
    }

    fn bind_buffer(&mut self, target: u32, buffer: u32) {
        unsafe {
            self.gl()
                .bind_buffer(target, wrap(buffer, glow::NativeBuffer))
        }
    }

    fn bind_buffer_range(&mut self, target: u32, index: u32, buffer: u32, offset: u32, size: u32) {
        unsafe {
            self.gl().bind_buffer_range(
                target,
                index,
                wrap(buffer, glow::NativeBuffer),
                offset as i32,
                size as i32,
            )
        }
    }

    fn bind_buffer_base(&mut self, target: u32, index: u32, buffer: u32) {
        unsafe {
            self.gl()
                .bind_buffer_base(target, index, wrap(buffer, glow::NativeBuffer))
        }
    }

    fn buffer_data_size(&mut self, target: u32, size: u32, usage: u32) {
        unsafe { self.gl().buffer_data_size(target, size as i32, usage) }
    }

    fn buffer_sub_data(&mut self, target: u32, offset: u32, data: &[u8]) {
        unsafe {
            self.gl()
                .buffer_sub_data_u8_slice(target, offset as i32, data)
        }
    }

    fn copy_buffer_sub_data(
        &mut self,
        read_target: u32,
        write_target: u32,
        read_offset: u32,
        write_offset: u32,
        size: u32,
    ) {
        unsafe {
            self.gl().copy_buffer_sub_data(
                read_target,
                write_target,
                read_offset as i32,
                write_offset as i32,
                size as i32,
            )
        }
    }

    fn get_buffer_sub_data(&mut self, target: u32, offset: u32, data: &mut [u8]) {
        if data.is_empty() {
            return;
        }
        unsafe {
            let gl = self.gl();
            let mapped =
                gl.map_buffer_range(target, offset as i32, data.len() as i32, glow::MAP_READ_BIT);
            if mapped.is_null() {
                data.fill(0);
                return;
            }
            data.copy_from_slice(std::slice::from_raw_parts(mapped, data.len()));
            gl.unmap_buffer(target);
        }
    }

    fn create_framebuffer(&mut self) -> u32 {
        unsafe {
            self.gl()
                .create_framebuffer()
                .map_or(0, |name| name.0.get())
        }
    }

    fn delete_framebuffer(&mut self, framebuffer: u32) {
        if let Some(framebuffer) = wrap(framebuffer, glow::NativeFramebuffer) {
            unsafe { self.gl().delete_framebuffer(framebuffer) }
        }
    }

    fn bind_framebuffer(&mut self, target: u32, framebuffer: u32) {
        unsafe {
            self.gl()
                .bind_framebuffer(target, wrap(framebuffer, glow::NativeFramebuffer))
        }
    }

    fn framebuffer_texture_2d(
        &mut self,
        target: u32,
        attachment: u32,
        texture_target: u32,
        texture: u32,
        level: u32,
    ) {
        unsafe {
            self.gl().framebuffer_texture_2d(
                target,
                attachment,
                texture_target,
                wrap(texture, glow::NativeTexture),
                level as i32,
            )
        }
    }

    fn framebuffer_texture_layer(
        &mut self,
        target: u32,
        attachment: u32,
        texture: u32,
        level: u32,
        layer: u32,
    ) {
        unsafe {
            self.gl().framebuffer_texture_layer(
                target,
                attachment,
                wrap(texture, glow::NativeTexture),
                level as i32,
                layer as i32,
            )
        }
    }

    fn framebuffer_renderbuffer(&mut self, target: u32, attachment: u32, renderbuffer: u32) {
        unsafe {
            self.gl().framebuffer_renderbuffer(
                target,
                attachment,
                glow::RENDERBUFFER,
                wrap(renderbuffer, glow::NativeRenderbuffer),
            )
        }
    }

    fn check_framebuffer_status(&mut self, target: u32) -> u32 {
        unsafe { self.gl().check_framebuffer_status(target) }
    }

    fn draw_buffers(&mut self, buffers: &[u32]) {
        unsafe { self.gl().draw_buffers(buffers) }
    }

    fn read_buffer(&mut self, buffer: u32) {
        unsafe { self.gl().read_buffer(buffer) }
    }

    fn blit_framebuffer(
        &mut self,
        source: [i32; 4],
        destination: [i32; 4],
        mask: u32,
        filter: u32,
    ) {
        let [sx0, sy0, sx1, sy1] = source;
        let [dx0, dy0, dx1, dy1] = destination;
        unsafe {
            self.gl()
                .blit_framebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter)
        }
    }

    fn clear_buffer_fv(&mut self, buffer: u32, draw_buffer: u32, value: [f32; 4]) {
        unsafe {
            self.gl()
                .clear_buffer_f32_slice(buffer, draw_buffer, &value)
        }
    }

    fn clear_buffer_iv(&mut self, buffer: u32, draw_buffer: u32, value: [i32; 4]) {
        unsafe {
            self.gl()
                .clear_buffer_i32_slice(buffer, draw_buffer, &value)
        }
    }

    fn clear_buffer_uiv(&mut self, buffer: u32, draw_buffer: u32, value: [u32; 4]) {
        unsafe {
            self.gl()
                .clear_buffer_u32_slice(buffer, draw_buffer, &value)
        }
    }

    fn clear_buffer_fi(&mut self, buffer: u32, draw_buffer: u32, depth: f32, stencil: i32) {
        unsafe {
            self.gl()
                .clear_buffer_depth_stencil(buffer, draw_buffer, depth, stencil)
        }
    }

    fn read_pixels_to_pack_buffer(
        &mut self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: u32,
        data_type: u32,
        offset: u32,
    ) {
        unsafe {
            self.gl().read_pixels(
                x as i32,
                y as i32,
                width as i32,
                height as i32,
                format,
                data_type,
                glow::PixelPackData::BufferOffset(offset),
            )
        }
    }

    fn create_renderbuffer(&mut self) -> u32 {
        unsafe {
            self.gl()
                .create_renderbuffer()
                .map_or(0, |name| name.0.get())
        }
    }

    fn delete_renderbuffer(&mut self, renderbuffer: u32) {
        if let Some(renderbuffer) = wrap(renderbuffer, glow::NativeRenderbuffer) {
            unsafe { self.gl().delete_renderbuffer(renderbuffer) }
        }
    }

    fn bind_renderbuffer(&mut self, renderbuffer: u32) {
        unsafe {
            self.gl().bind_renderbuffer(
                glow::RENDERBUFFER,
                wrap(renderbuffer, glow::NativeRenderbuffer),
            )
        }
    }

    fn renderbuffer_storage(&mut self, internal_format: u32, width: u32, height: u32) {
        unsafe {
            self.gl().renderbuffer_storage(
                glow::RENDERBUFFER,
                internal_format,
                width as i32,
                height as i32,
            )
        }
    }

    fn enable(&mut self, capability: u32) {
        unsafe { self.gl().enable(capability) }
    }

    fn disable(&mut self, capability: u32) {
        unsafe { self.gl().disable(capability) }
    }

    fn blend_equation_separate(&mut self, rgb: u32, alpha: u32) {
        unsafe { self.gl().blend_equation_separate(rgb, alpha) }
    }

    fn blend_func_separate(
        &mut self,
        source_rgb: u32,
        destination_rgb: u32,
        source_alpha: u32,
        destination_alpha: u32,
    ) {
        unsafe {
            self.gl().blend_func_separate(
                source_rgb,
                destination_rgb,
                source_alpha,
                destination_alpha,
            )
        }
    }

    fn blend_color(&mut self, color: [f32; 4]) {
        let [red, green, blue, alpha] = color;
        unsafe { self.gl().blend_color(red, green, blue, alpha) }
    }

    fn color_mask(&mut self, mask: [bool; 4]) {
        let [red, green, blue, alpha] = mask;
        unsafe { self.gl().color_mask(red, green, blue, alpha) }
    }

    fn enable_indexed(&mut self, capability: u32, buffer: u32) {
        unsafe { self.gl().enable_draw_buffer(capability, buffer) }
    }

    fn disable_indexed(&mut self, capability: u32, buffer: u32) {
        unsafe { self.gl().disable_draw_buffer(capability, buffer) }
    }

    fn blend_equation_separate_indexed(&mut self, buffer: u32, rgb: u32, alpha: u32) {
        unsafe {
            self.gl()
                .blend_equation_separate_draw_buffer(buffer, rgb, alpha)
        }
    }

    fn blend_func_separate_indexed(
        &mut self,
        buffer: u32,
        source_rgb: u32,
        destination_rgb: u32,
        source_alpha: u32,
        destination_alpha: u32,
    ) {
        unsafe {
            self.gl().blend_func_separate_draw_buffer(
                buffer,
                source_rgb,
                destination_rgb,
                source_alpha,
                destination_alpha,
            )
        }
    }

    fn color_mask_indexed(&mut self, buffer: u32, mask: [bool; 4]) {
        let [red, green, blue, alpha] = mask;
        unsafe {
            self.gl()
                .color_mask_draw_buffer(buffer, red, green, blue, alpha)
        }
    }

    fn depth_func(&mut self, function: u32) {
        unsafe { self.gl().depth_func(function) }
    }

    fn depth_mask(&mut self, enabled: bool) {
        unsafe { self.gl().depth_mask(enabled) }
    }

    fn depth_range(&mut self, near: f32, far: f32) {
        // `glDepthRangef` is GLES and desktop 4.1; 3.3 has only the double one.
        unsafe {
            if self.desktop {
                self.gl().depth_range_f64(near.into(), far.into())
            } else {
                self.gl().depth_range_f32(near, far)
            }
        }
    }

    fn stencil_func_separate(&mut self, face: u32, function: u32, reference: i32, mask: u32) {
        unsafe {
            self.gl()
                .stencil_func_separate(face, function, reference, mask)
        }
    }

    fn stencil_op_separate(
        &mut self,
        face: u32,
        stencil_fail: u32,
        depth_fail: u32,
        depth_pass: u32,
    ) {
        unsafe {
            self.gl()
                .stencil_op_separate(face, stencil_fail, depth_fail, depth_pass)
        }
    }

    fn stencil_mask_separate(&mut self, face: u32, mask: u32) {
        unsafe { self.gl().stencil_mask_separate(face, mask) }
    }

    fn cull_face(&mut self, mode: u32) {
        unsafe { self.gl().cull_face(mode) }
    }

    fn front_face(&mut self, mode: u32) {
        unsafe { self.gl().front_face(mode) }
    }

    fn polygon_offset(&mut self, factor: f32, units: f32) {
        unsafe { self.gl().polygon_offset(factor, units) }
    }

    fn line_width(&mut self, width: f32) {
        let width = if self.desktop { 1.0 } else { width };
        unsafe { self.gl().line_width(width) }
    }

    fn scissor(&mut self, x: i32, y: i32, width: i32, height: i32) {
        unsafe { self.gl().scissor(x, y, width, height) }
    }

    fn viewport(&mut self, x: i32, y: i32, width: i32, height: i32) {
        unsafe { self.gl().viewport(x, y, width, height) }
    }

    fn create_vertex_array(&mut self) -> u32 {
        unsafe {
            self.gl()
                .create_vertex_array()
                .map_or(0, |name| name.0.get())
        }
    }

    fn delete_vertex_array(&mut self, vertex_array: u32) {
        if let Some(vertex_array) = wrap(vertex_array, glow::NativeVertexArray) {
            unsafe { self.gl().delete_vertex_array(vertex_array) }
        }
    }

    fn bind_vertex_array(&mut self, vertex_array: u32) {
        unsafe {
            self.gl()
                .bind_vertex_array(wrap(vertex_array, glow::NativeVertexArray))
        }
    }

    fn enable_vertex_attrib_array(&mut self, index: u32) {
        unsafe { self.gl().enable_vertex_attrib_array(index) }
    }

    fn disable_vertex_attrib_array(&mut self, index: u32) {
        unsafe { self.gl().disable_vertex_attrib_array(index) }
    }

    fn vertex_attrib_pointer(
        &mut self,
        index: u32,
        size: u32,
        data_type: u32,
        normalized: bool,
        stride: u32,
        offset: u32,
    ) {
        unsafe {
            self.gl().vertex_attrib_pointer_f32(
                index,
                size as i32,
                data_type,
                normalized,
                stride as i32,
                offset as i32,
            )
        }
    }

    fn vertex_attrib_i_pointer(
        &mut self,
        index: u32,
        size: u32,
        data_type: u32,
        stride: u32,
        offset: u32,
    ) {
        unsafe {
            self.gl().vertex_attrib_pointer_i32(
                index,
                size as i32,
                data_type,
                stride as i32,
                offset as i32,
            )
        }
    }

    fn vertex_attrib_divisor(&mut self, index: u32, divisor: u32) {
        unsafe { self.gl().vertex_attrib_divisor(index, divisor) }
    }

    fn vertex_attrib_4f(&mut self, index: u32, value: [f32; 4]) {
        let [x, y, z, w] = value;
        unsafe { self.gl().vertex_attrib_4_f32(index, x, y, z, w) }
    }

    fn draw_arrays_instanced(&mut self, mode: u32, first: u32, count: u32, instances: u32) {
        unsafe {
            self.gl()
                .draw_arrays_instanced(mode, first as i32, count as i32, instances as i32)
        }
    }

    fn draw_elements_instanced(
        &mut self,
        mode: u32,
        count: u32,
        index_type: u32,
        offset: u32,
        instances: u32,
    ) {
        if self.desktop {
            self.set_restart_index(restart_index_for(index_type));
        }
        unsafe {
            self.gl().draw_elements_instanced(
                mode,
                count as i32,
                index_type,
                offset as i32,
                instances as i32,
            )
        }
    }

    fn create_shader(&mut self, stage: u32) -> u32 {
        unsafe {
            self.gl()
                .create_shader(stage)
                .map_or(0, |name| name.0.get())
        }
    }

    fn delete_shader(&mut self, shader: u32) {
        if let Some(shader) = wrap(shader, glow::NativeShader) {
            unsafe { self.gl().delete_shader(shader) }
        }
    }

    fn shader_source(&mut self, shader: u32, source: &str) {
        if let Some(shader) = wrap(shader, glow::NativeShader) {
            unsafe { self.gl().shader_source(shader, source) }
        }
    }

    fn compile_shader(&mut self, shader: u32) {
        if let Some(shader) = wrap(shader, glow::NativeShader) {
            unsafe { self.gl().compile_shader(shader) }
        }
    }

    fn get_shader_compile_status(&mut self, shader: u32) -> bool {
        wrap(shader, glow::NativeShader)
            .is_some_and(|shader| unsafe { self.gl().get_shader_compile_status(shader) })
    }

    fn get_shader_info_log(&mut self, shader: u32) -> String {
        wrap(shader, glow::NativeShader)
            .map(|shader| unsafe { self.gl().get_shader_info_log(shader) })
            .unwrap_or_default()
    }

    fn create_program(&mut self) -> u32 {
        unsafe { self.gl().create_program().map_or(0, |name| name.0.get()) }
    }

    fn delete_program(&mut self, program: u32) {
        if let Some(program) = wrap(program, glow::NativeProgram) {
            unsafe { self.gl().delete_program(program) }
        }
    }

    fn attach_shader(&mut self, program: u32, shader: u32) {
        if let (Some(program), Some(shader)) = (
            wrap(program, glow::NativeProgram),
            wrap(shader, glow::NativeShader),
        ) {
            unsafe { self.gl().attach_shader(program, shader) }
        }
    }

    fn link_program(&mut self, program: u32) {
        if let Some(program) = wrap(program, glow::NativeProgram) {
            unsafe { self.gl().link_program(program) }
        }
    }

    fn get_program_link_status(&mut self, program: u32) -> bool {
        wrap(program, glow::NativeProgram)
            .is_some_and(|program| unsafe { self.gl().get_program_link_status(program) })
    }

    fn get_program_info_log(&mut self, program: u32) -> String {
        wrap(program, glow::NativeProgram)
            .map(|program| unsafe { self.gl().get_program_info_log(program) })
            .unwrap_or_default()
    }

    fn use_program(&mut self, program: u32) {
        unsafe { self.gl().use_program(wrap(program, glow::NativeProgram)) }
    }

    fn get_uniform_location(&mut self, program: u32, name: &str) -> Option<u32> {
        let program = wrap(program, glow::NativeProgram)?;
        unsafe { self.gl().get_uniform_location(program, name) }.map(|location| location.0)
    }

    fn get_uniform_block_index(&mut self, program: u32, name: &str) -> Option<u32> {
        let program = wrap(program, glow::NativeProgram)?;
        unsafe { self.gl().get_uniform_block_index(program, name) }
    }

    fn uniform_block_binding(&mut self, program: u32, block: u32, binding: u32) {
        if let Some(program) = wrap(program, glow::NativeProgram) {
            unsafe { self.gl().uniform_block_binding(program, block, binding) }
        }
    }

    fn uniform_1i(&mut self, location: u32, value: i32) {
        let location = glow::NativeUniformLocation(location);
        unsafe { self.gl().uniform_1_i32(Some(&location), value) }
    }

    fn uniform_1f(&mut self, location: u32, value: f32) {
        let location = glow::NativeUniformLocation(location);
        unsafe { self.gl().uniform_1_f32(Some(&location), value) }
    }

    fn uniform_4uiv(&mut self, location: u32, values: &[u32]) {
        let location = glow::NativeUniformLocation(location);
        unsafe { self.gl().uniform_4_u32_slice(Some(&location), values) }
    }

    fn create_query(&mut self) -> u32 {
        unsafe { self.gl().create_query().map_or(0, |name| name.0.get()) }
    }

    fn delete_query(&mut self, query: u32) {
        if let Some(query) = wrap(query, glow::NativeQuery) {
            unsafe { self.gl().delete_query(query) }
        }
    }

    fn begin_query(&mut self, target: u32, query: u32) {
        let target =
            if self.desktop && self.version < (4, 3) && target == ANY_SAMPLES_PASSED_CONSERVATIVE {
                ANY_SAMPLES_PASSED
            } else {
                target
            };
        if let Some(query) = wrap(query, glow::NativeQuery) {
            unsafe { self.gl().begin_query(target, query) }
        }
    }

    fn end_query(&mut self, target: u32) {
        let target =
            if self.desktop && self.version < (4, 3) && target == ANY_SAMPLES_PASSED_CONSERVATIVE {
                ANY_SAMPLES_PASSED
            } else {
                target
            };
        unsafe { self.gl().end_query(target) }
    }

    fn query_counter(&mut self, query: u32) {
        if let Some(query) = wrap(query, glow::NativeQuery) {
            unsafe { self.gl().query_counter(query, TIMESTAMP) }
        }
    }

    fn get_query_result_available(&mut self, query: u32) -> bool {
        wrap(query, glow::NativeQuery).is_some_and(|query| unsafe {
            self.gl()
                .get_query_parameter_u32(query, glow::QUERY_RESULT_AVAILABLE)
                != 0
        })
    }

    fn get_query_result(&mut self, query: u32) -> u64 {
        let Some(query) = wrap(query, glow::NativeQuery) else {
            return 0;
        };
        // `glGetQueryObjectui64v` is desktop 3.3; GLES 3.0 has only the 32-bit one.
        unsafe {
            if self.desktop {
                self.gl().get_query_parameter_u64(query, glow::QUERY_RESULT)
            } else {
                self.gl()
                    .get_query_parameter_u32(query, glow::QUERY_RESULT)
                    .into()
            }
        }
    }

    fn fence_sync(&mut self) -> u32 {
        let Ok(fence) = (unsafe { self.gl().fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) })
        else {
            return 0;
        };
        // A zero-timeout poll never flushes (no `SYNC_FLUSH_COMMANDS_BIT`, which WebGL2 does
        // not allow either); without a flush the fence might never reach the GPU.
        unsafe { self.gl().flush() };
        let name = self.next_sync;
        self.next_sync = self.next_sync.checked_add(1).unwrap_or(1);
        self.syncs.insert(name, fence);
        name
    }

    fn client_wait_sync(&mut self, sync: u32) -> SyncStatus {
        let Some(&fence) = self.syncs.get(&sync) else {
            return SyncStatus::Failed;
        };
        match unsafe { self.gl().client_wait_sync(fence, 0, 0) } {
            glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED => SyncStatus::Signaled,
            glow::TIMEOUT_EXPIRED => SyncStatus::Pending,
            _ => SyncStatus::Failed,
        }
    }

    fn delete_sync(&mut self, sync: u32) {
        if let Some(fence) = self.syncs.remove(&sync) {
            unsafe { self.gl().delete_sync(fence) }
        }
    }
}
