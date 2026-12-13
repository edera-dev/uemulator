//! Draws and clears: the sub-context's Gallium state turned into GL state, then the call.
//! virglrenderer's `vrend_draw_vbo` and the `vrend_*_state` functions are the reference for
//! the mapping; what GLES 3.0 cannot do is emulated or skipped as each comment says.
//!
//! Rows: the renderer keeps Gallium's row 0 as GL's row 0 in every texture, so viewports and
//! scissors pass through unflipped. Mesa draws window-system buffers upside down (a negative
//! viewport y scale); GL viewports cannot be negative, so the vertex shader negates
//! `gl_Position.y` instead (`virgl_flip_y`), which also swaps which winding is front.

use super::Renderer;
use super::context::{FRAGMENT, IndexBuffer, STAGES, StateObject, SubContext, VERTEX};
use super::format_table::{Aspect, ColorType, FormatInfo};
use super::program::{Program, ShaderObject};
use super::resource::{Attachment, FramebufferKey};
use crate::decode::{
    Blend, CLEAR_COLOR0, CLEAR_DEPTH, CLEAR_STENCIL, Clear, ClearSurface, DepthStencilAlpha,
    DrawInfo, Rasterizer, Surface,
};
use crate::formats as virgl;
use crate::gl::{Gl, constants as gl};
use crate::protocol::{MAX_COLOR_BUFFERS, ShaderType};
use crate::tgsi::{
    self, CompareFunction, SamplerSwizzle, ShaderKey, TextureSwizzle, TextureTarget,
};
use alloc::vec::Vec;

/// `PIPE_PRIM_TRIANGLE_FAN`: points to fans are numbered as in GL; quads, polygons and the
/// adjacency kinds are not offered (`caps.rs`'s primitive mask) and Mesa lowers them.
const LAST_GLES_PRIMITIVE: u32 = 6;
const PIPE_PRIM_POINTS: u32 = 0;

/// `PIPE_FACE_*` for the rasterizer's cull face.
const FACE_FRONT: u8 = 1;
const FACE_BACK: u8 = 2;
const FACE_FRONT_AND_BACK: u8 = 3;
/// `PIPE_POLYGON_MODE_FILL`.
const POLYGON_MODE_FILL: u8 = 0;

/// `PIPE_MASK_*` in a blend target's colour mask.
const MASK_RED: u8 = 1 << 0;
const MASK_GREEN: u8 = 1 << 1;
const MASK_BLUE: u8 = 1 << 2;
const MASK_ALPHA: u8 = 1 << 3;

/// `PIPE_BLENDFACTOR_*`.
mod factor {
    pub const ONE: u8 = 0x01;
    pub const SRC_COLOR: u8 = 0x02;
    pub const SRC_ALPHA: u8 = 0x03;
    pub const DST_ALPHA: u8 = 0x04;
    pub const DST_COLOR: u8 = 0x05;
    pub const SRC_ALPHA_SATURATE: u8 = 0x06;
    pub const CONST_COLOR: u8 = 0x07;
    pub const CONST_ALPHA: u8 = 0x08;
    pub const ZERO: u8 = 0x11;
    pub const INV_SRC_COLOR: u8 = 0x12;
    pub const INV_SRC_ALPHA: u8 = 0x13;
    pub const INV_DST_ALPHA: u8 = 0x14;
    pub const INV_DST_COLOR: u8 = 0x15;
    pub const INV_CONST_COLOR: u8 = 0x17;
    pub const INV_CONST_ALPHA: u8 = 0x18;
}

/// A Gallium blend factor in GL terms. `alpha_forced`: the target is an X format whose stored
/// alpha means nothing, so destination alpha reads as one (virglrenderer's
/// `conv_dst_blend` does the same for its RGBX emulation). Dual-source factors are not
/// offered (`max_dual_source_render_targets` 0) and fall back to one.
fn blend_factor(value: u8, alpha_forced: bool, rgb: bool) -> u32 {
    match value {
        factor::ONE => gl::ONE,
        factor::SRC_COLOR => gl::SRC_COLOR,
        factor::SRC_ALPHA => gl::SRC_ALPHA,
        factor::DST_ALPHA if alpha_forced => gl::ONE,
        factor::DST_ALPHA => gl::DST_ALPHA,
        factor::DST_COLOR => gl::DST_COLOR,
        // min(As, 1 - Ad) with Ad = 1 is zero for colour; its alpha factor is one anyway.
        factor::SRC_ALPHA_SATURATE if alpha_forced => {
            if rgb {
                gl::ZERO
            } else {
                gl::ONE
            }
        }
        factor::SRC_ALPHA_SATURATE => gl::SRC_ALPHA_SATURATE,
        factor::CONST_COLOR => gl::CONSTANT_COLOR,
        factor::CONST_ALPHA => gl::CONSTANT_ALPHA,
        factor::ZERO => gl::ZERO,
        factor::INV_SRC_COLOR => gl::ONE_MINUS_SRC_COLOR,
        factor::INV_SRC_ALPHA => gl::ONE_MINUS_SRC_ALPHA,
        factor::INV_DST_ALPHA if alpha_forced => gl::ZERO,
        factor::INV_DST_ALPHA => gl::ONE_MINUS_DST_ALPHA,
        factor::INV_DST_COLOR => gl::ONE_MINUS_DST_COLOR,
        factor::INV_CONST_COLOR => gl::ONE_MINUS_CONSTANT_COLOR,
        factor::INV_CONST_ALPHA => gl::ONE_MINUS_CONSTANT_ALPHA,
        _ => gl::ONE,
    }
}

/// `PIPE_BLEND_ADD` to `PIPE_BLEND_MAX`.
fn blend_equation(value: u8) -> u32 {
    const EQUATIONS: [u32; 5] = [
        gl::FUNC_ADD,
        gl::FUNC_SUBTRACT,
        gl::FUNC_REVERSE_SUBTRACT,
        gl::MIN,
        gl::MAX,
    ];
    EQUATIONS
        .get(usize::from(value))
        .copied()
        .unwrap_or(gl::FUNC_ADD)
}

/// `PIPE_STENCIL_OP_KEEP` to `PIPE_STENCIL_OP_INVERT`.
fn stencil_operation(value: u8) -> u32 {
    const OPERATIONS: [u32; 8] = [
        gl::KEEP,
        gl::ZERO,
        gl::REPLACE,
        gl::INCR,
        gl::DECR,
        gl::INCR_WRAP,
        gl::DECR_WRAP,
        gl::INVERT,
    ];
    OPERATIONS[usize::from(value & 7)]
}

/// `PIPE_FUNC_*` is GL's comparison order from `NEVER`.
fn compare(value: u8) -> u32 {
    gl::NEVER + u32::from(value & 7)
}

/// How a vertex element's format is fetched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VertexFormat {
    size: u32,
    data_type: u32,
    normalized: bool,
    /// Fetched as integers (`vertexAttribIPointer`), with the signedness for the shader key.
    integer: Option<bool>,
    /// `B8G8R8A8`: fetched as RGBA, swapped by the shader (`attribute_bgra_mask`).
    bgra: bool,
}

/// Formats come in runs of one to four channels with the same type.
pub(crate) fn vertex_format(format: u32) -> Option<VertexFormat> {
    let run = |first: u32, data_type: u32, normalized: bool, integer: Option<bool>| {
        (first..first + 4)
            .contains(&format)
            .then_some(VertexFormat {
                size: format - first + 1,
                data_type,
                normalized,
                integer,
                bgra: false,
            })
    };
    let packed = |data_type: u32, normalized: bool| VertexFormat {
        size: 4,
        data_type,
        normalized,
        integer: None,
        bgra: false,
    };
    match format {
        virgl::B8G8R8A8_UNORM => Some(VertexFormat {
            bgra: true,
            ..packed(gl::UNSIGNED_BYTE, true)
        }),
        virgl::R10G10B10A2_UNORM => Some(packed(gl::UNSIGNED_INT_2_10_10_10_REV, true)),
        virgl::R10G10B10A2_USCALED => Some(packed(gl::UNSIGNED_INT_2_10_10_10_REV, false)),
        virgl::R10G10B10A2_SNORM => Some(packed(gl::INT_2_10_10_10_REV, true)),
        virgl::R10G10B10A2_SSCALED => Some(packed(gl::INT_2_10_10_10_REV, false)),
        _ => run(virgl::R32_FLOAT, gl::FLOAT, false, None)
            .or_else(|| run(virgl::R16_FLOAT, gl::HALF_FLOAT, false, None))
            .or_else(|| run(virgl::R32_UNORM, gl::UNSIGNED_INT, true, None))
            .or_else(|| run(virgl::R32_USCALED, gl::UNSIGNED_INT, false, None))
            .or_else(|| run(virgl::R32_SNORM, gl::INT, true, None))
            .or_else(|| run(virgl::R32_SSCALED, gl::INT, false, None))
            .or_else(|| run(virgl::R16_UNORM, gl::UNSIGNED_SHORT, true, None))
            .or_else(|| run(virgl::R16_USCALED, gl::UNSIGNED_SHORT, false, None))
            .or_else(|| run(virgl::R16_SNORM, gl::SHORT, true, None))
            .or_else(|| run(virgl::R16_SSCALED, gl::SHORT, false, None))
            .or_else(|| run(virgl::R8_UNORM, gl::UNSIGNED_BYTE, true, None))
            .or_else(|| run(virgl::R8_USCALED, gl::UNSIGNED_BYTE, false, None))
            .or_else(|| run(virgl::R8_SNORM, gl::BYTE, true, None))
            .or_else(|| run(virgl::R8_SSCALED, gl::BYTE, false, None))
            .or_else(|| run(virgl::R8_UINT, gl::UNSIGNED_BYTE, false, Some(false)))
            .or_else(|| run(virgl::R8_SINT, gl::BYTE, false, Some(true)))
            .or_else(|| run(virgl::R16_UINT, gl::UNSIGNED_SHORT, false, Some(false)))
            .or_else(|| run(virgl::R16_SINT, gl::SHORT, false, Some(true)))
            .or_else(|| run(virgl::R32_UINT, gl::UNSIGNED_INT, false, Some(false)))
            .or_else(|| run(virgl::R32_SINT, gl::INT, false, Some(true))),
    }
}

/// The bound framebuffer as a draw sees it.
pub(crate) struct BoundFramebuffer {
    pub height: u32,
    pub colors: [Option<FormatInfo>; MAX_COLOR_BUFFERS],
    pub depth_stencil: Option<FormatInfo>,
}

impl BoundFramebuffer {
    fn color_buffer_count(&self) -> u8 {
        self.colors
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |last| last as u8 + 1)
    }
}

/// The GL target a translated sampler declares.
fn sampler_gl_target(target: TextureTarget) -> Option<u32> {
    match target {
        TextureTarget::OneD
        | TextureTarget::TwoD
        | TextureTarget::Rect
        | TextureTarget::Shadow1D
        | TextureTarget::Shadow2D
        | TextureTarget::ShadowRect => Some(gl::TEXTURE_2D),
        TextureTarget::OneDArray
        | TextureTarget::TwoDArray
        | TextureTarget::Shadow1DArray
        | TextureTarget::Shadow2DArray => Some(gl::TEXTURE_2D_ARRAY),
        TextureTarget::ThreeD => Some(gl::TEXTURE_3D),
        TextureTarget::Cube | TextureTarget::ShadowCube => Some(gl::TEXTURE_CUBE_MAP),
        _ => None,
    }
}

fn swizzle_of(values: [u8; 4]) -> SamplerSwizzle {
    SamplerSwizzle(values.map(|value| TextureSwizzle::from_gallium(u32::from(value))))
}

fn object(sub: &SubContext, handle: u32) -> Option<&StateObject> {
    if handle == 0 {
        None
    } else {
        sub.objects.get(&handle)
    }
}

fn surface(sub: &SubContext, handle: u32) -> Option<Surface> {
    match object(sub, handle) {
        Some(StateObject::Surface(surface)) => Some(*surface),
        _ => None,
    }
}

impl<G: Gl> Renderer<G> {
    /// Binds the sub-context's framebuffer for drawing. `None` when it has no attachment the
    /// host can render to (the draw is skipped).
    pub(crate) fn bind_framebuffer_state(&mut self, sub: &SubContext) -> Option<BoundFramebuffer> {
        let mut key = FramebufferKey::default();
        let mut colors = [None; MAX_COLOR_BUFFERS];
        let mut depth_stencil = None;
        let mut width = u32::MAX;
        let mut height = u32::MAX;
        let mut attach =
            |resources: &alloc::collections::BTreeMap<u32, super::resource::Resource>,
             surface: Surface|
             -> Option<(Attachment, FormatInfo)> {
                let resource = resources.get(&surface.resource)?;
                let format = resource.format?;
                if surface.level >= resource.levels {
                    return None;
                }
                let (level_width, level_height, _) = resource.level_extent(surface.level);
                width = width.min(level_width);
                height = height.min(level_height);
                Some((
                    Attachment {
                        resource: surface.resource,
                        level: surface.level,
                        layer: u32::from(surface.first_layer),
                    },
                    format,
                ))
            };
        for (slot, &handle) in sub
            .color_surfaces
            .iter()
            .enumerate()
            .take(MAX_COLOR_BUFFERS)
        {
            if let Some(found) = surface(sub, handle)
                && let Some((attachment, format)) = attach(&self.resources, found)
                && !format.is_depth_or_stencil()
            {
                key.colors[slot] = Some(attachment);
                colors[slot] = Some(format);
            }
        }
        if let Some(found) = surface(sub, sub.depth_stencil_surface)
            && let Some((attachment, format)) = attach(&self.resources, found)
            && format.is_depth_or_stencil()
        {
            key.depth_stencil = Some(attachment);
            depth_stencil = Some(format);
        }
        if width == u32::MAX {
            return None;
        }
        let framebuffer = self.framebuffer(&key)?;
        self.state
            .bind_framebuffer(&mut self.gl, gl::DRAW_FRAMEBUFFER, framebuffer);
        Some(BoundFramebuffer {
            height,
            colors,
            depth_stencil,
        })
    }

    /// Whether `SET_RENDER_CONDITION` says to skip rendering. GLES has no conditional
    /// rendering; it is emulated without waiting (`PIPE_RENDER_COND_NO_WAIT`): a result not yet
    /// available renders, which Gallium allows for that mode and is merely slower otherwise.
    fn render_condition_skips(&mut self, sub: &SubContext) -> bool {
        let Some((handle, condition)) = sub.render_condition else {
            return false;
        };
        let Some(StateObject::Query(query)) = sub.objects.get(&handle) else {
            return false;
        };
        match query.available_result(&mut self.gl) {
            Some(result) => (result != 0) == condition,
            None => false,
        }
    }

    /// Gallium clears ignore the scissor, masks and rasterizer discard; GL clears obey them.
    fn prepare_clear(&mut self) {
        self.state
            .set_capability(&mut self.gl, gl::SCISSOR_TEST, false);
        self.state
            .set_capability(&mut self.gl, gl::RASTERIZER_DISCARD, false);
        self.state.color_mask(&mut self.gl, [true; 4]);
        self.state.depth_mask(&mut self.gl, true);
        for face in 0..2 {
            self.state.stencil_write_mask(&mut self.gl, face, u32::MAX);
        }
    }

    fn clear_color(&mut self, buffer: u32, format: &FormatInfo, color: [u32; 4]) {
        match format.color_type() {
            Some(ColorType::Int) => {
                self.gl
                    .clear_buffer_iv(gl::COLOR, buffer, color.map(|bits| bits as i32))
            }
            Some(ColorType::Uint) => self.gl.clear_buffer_uiv(gl::COLOR, buffer, color),
            _ => self
                .gl
                .clear_buffer_fv(gl::COLOR, buffer, color.map(f32::from_bits)),
        }
    }

    fn clear_depth_stencil(&mut self, format: &FormatInfo, buffers: u32, depth: f32, stencil: i32) {
        let depth_wanted = buffers & CLEAR_DEPTH != 0
            && matches!(format.aspect, Aspect::Depth | Aspect::DepthStencil);
        let stencil_wanted = buffers & CLEAR_STENCIL != 0 && format.has_stencil();
        match (depth_wanted, stencil_wanted) {
            (true, true) => self
                .gl
                .clear_buffer_fi(gl::DEPTH_STENCIL, 0, depth, stencil),
            (true, false) => self
                .gl
                .clear_buffer_fv(gl::DEPTH, 0, [depth, 0.0, 0.0, 0.0]),
            (false, true) => self.gl.clear_buffer_iv(gl::STENCIL, 0, [stencil, 0, 0, 0]),
            (false, false) => {}
        }
    }

    pub(crate) fn clear(&mut self, sub: &SubContext, clear: &Clear) {
        if self.render_condition_skips(sub) {
            return;
        }
        let Some(bound) = self.bind_framebuffer_state(sub) else {
            return;
        };
        self.prepare_clear();
        for (slot, format) in bound.colors.iter().enumerate() {
            if let Some(format) = format
                && clear.buffers & (CLEAR_COLOR0 << slot) != 0
            {
                self.clear_color(slot as u32, format, clear.color);
            }
        }
        if let Some(format) = bound.depth_stencil {
            self.clear_depth_stencil(
                &format,
                clear.buffers,
                clear.depth as f32,
                clear.stencil as i32,
            );
        }
    }

    /// `CLEAR_SURFACE` (Mesa's `clear_render_target`/`clear_depth_stencil`): one surface, one
    /// rectangle.
    pub(crate) fn clear_surface(&mut self, sub: &SubContext, clear: &ClearSurface) {
        if clear.render_condition_enable && self.render_condition_skips(sub) {
            return;
        }
        let Some(target) = surface(sub, clear.surface) else {
            return;
        };
        let Some(format) = self
            .resources
            .get(&target.resource)
            .and_then(|found| found.format)
        else {
            return;
        };
        let attachment = Attachment {
            resource: target.resource,
            level: target.level,
            layer: u32::from(target.first_layer),
        };
        let key = if format.is_depth_or_stencil() {
            FramebufferKey::depth_stencil(attachment)
        } else {
            FramebufferKey::color(attachment)
        };
        let Some(framebuffer) = self.framebuffer(&key) else {
            return;
        };
        self.state
            .bind_framebuffer(&mut self.gl, gl::DRAW_FRAMEBUFFER, framebuffer);
        self.prepare_clear();
        self.state
            .set_capability(&mut self.gl, gl::SCISSOR_TEST, true);
        let clamp = |value: u32| i32::try_from(value).unwrap_or(i32::MAX);
        self.state.scissor(
            &mut self.gl,
            [
                clamp(clear.x),
                clamp(clear.y),
                clamp(clear.width),
                clamp(clear.height),
            ],
        );
        if format.is_depth_or_stencil() {
            // The depth is a float in the first word, the stencil value in the second.
            let depth = f32::from_bits(clear.color[0]);
            self.clear_depth_stencil(
                &format,
                u32::from(clear.buffers),
                depth,
                clear.color[1] as i32,
            );
        } else {
            self.clear_color(0, &format, clear.color);
        }
    }

    pub(crate) fn draw(&mut self, sub: &mut SubContext, draw: &DrawInfo) {
        if draw.indirect.is_some() || draw.count_from_stream_output != 0 {
            self.log_once(
                "indirect-draw",
                format_args!(
                    "indirect and stream-output draws are not supported on a GLES 3.0 host"
                ),
            );
            return;
        }
        if draw.mode > LAST_GLES_PRIMITIVE {
            self.log_once(
                "primitive",
                format_args!("primitive {} has no GLES equivalent", draw.mode),
            );
            return;
        }
        if draw.count == 0 || self.render_condition_skips(sub) {
            return;
        }
        for (stage, &handle) in sub.shaders.iter().enumerate().skip(2) {
            if handle != 0 && stage != ShaderType::Compute as usize {
                self.log_once(
                    "geometry-tessellation",
                    format_args!("geometry and tessellation shaders are not supported; draws with them are skipped"),
                );
                return;
            }
        }
        let rasterizer = match object(sub, sub.rasterizer) {
            Some(StateObject::Rasterizer(rasterizer)) => *rasterizer,
            _ => Rasterizer::default(),
        };
        let dsa = match object(sub, sub.depth_stencil_alpha) {
            Some(StateObject::DepthStencilAlpha(dsa)) => *dsa,
            _ => DepthStencilAlpha::default(),
        };
        let Some(bound) = self.bind_framebuffer_state(sub) else {
            return;
        };
        let elements: Vec<crate::decode::VertexElement> = match object(sub, sub.vertex_elements) {
            Some(StateObject::VertexElements(elements)) => elements.clone(),
            _ => Vec::new(),
        };
        let Some(keys) = self.shader_keys(sub, &rasterizer, &dsa, &bound, &elements, draw.mode)
        else {
            return;
        };
        let mut programs = core::mem::take(&mut sub.programs);
        let (Some(StateObject::Shader(vertex)), Some(StateObject::Shader(fragment))) = (
            object(sub, sub.shaders[ShaderType::Vertex as usize]),
            object(sub, sub.shaders[ShaderType::Fragment as usize]),
        ) else {
            sub.programs = programs;
            return;
        };
        let index = self.program(&mut programs, [vertex, fragment], keys);
        let program = &programs[index];
        if program.program != 0 {
            self.draw_with(sub, program, draw, &rasterizer, &dsa, &bound, &elements);
        }
        sub.programs = programs;
    }

    fn shader_keys(
        &mut self,
        sub: &SubContext,
        rasterizer: &Rasterizer,
        dsa: &DepthStencilAlpha,
        bound: &BoundFramebuffer,
        elements: &[crate::decode::VertexElement],
        mode: u32,
    ) -> Option<[ShaderKey; STAGES]> {
        let shader = |stage: ShaderType| match object(sub, sub.shaders[stage as usize]) {
            Some(StateObject::Shader(shader)) if shader.shader.is_some() => Some(shader),
            _ => None,
        };
        let (vertex, fragment): (&ShaderObject, &ShaderObject) =
            (shader(ShaderType::Vertex)?, shader(ShaderType::Fragment)?);
        let points = mode == PIPE_PRIM_POINTS;
        let mut vertex_key = ShaderKey {
            fragment_inputs: Some(fragment.varyings.clone()),
            flatshade: rasterizer.flatshade,
            fixed_point_size: points && !rasterizer.point_size_per_vertex,
            ..ShaderKey::default()
        };
        for (location, element) in elements.iter().enumerate().take(32) {
            let Some(format) = vertex_format(element.src_format) else {
                continue;
            };
            let bit = 1 << location;
            match format.integer {
                Some(true) => vertex_key.attribute_signed_int_mask |= bit,
                Some(false) => vertex_key.attribute_unsigned_int_mask |= bit,
                None => {}
            }
            if format.bgra {
                vertex_key.attribute_bgra_mask |= bit;
            }
        }
        let mut fragment_key = ShaderKey {
            vertex_outputs: Some(vertex.varyings.clone()),
            flatshade: rasterizer.flatshade,
            color_two_side: rasterizer.light_twoside,
            sprite_coord_replace: if points && rasterizer.point_quad_rasterization {
                rasterizer.sprite_coord_enable
            } else {
                0
            },
            sprite_coord_lower_left: rasterizer.sprite_coord_mode,
            lower_left_origin: false,
            alpha_test: if dsa.alpha_enabled {
                CompareFunction::from_gallium(u32::from(dsa.alpha_func))
            } else {
                CompareFunction::Always
            },
            color_buffer_count: bound.color_buffer_count(),
            ..ShaderKey::default()
        };
        for (slot, format) in bound.colors.iter().enumerate() {
            match format.and_then(|format| format.color_type()) {
                Some(ColorType::Int) => fragment_key.color_buffer_signed_int_mask |= 1 << slot,
                Some(ColorType::Uint) => fragment_key.color_buffer_unsigned_int_mask |= 1 << slot,
                _ => {}
            }
        }
        for (stage, key) in [(VERTEX, &mut vertex_key), (FRAGMENT, &mut fragment_key)] {
            for (slot, &handle) in sub.sampler_views[stage]
                .iter()
                .enumerate()
                .take(tgsi::MAX_SAMPLER_VIEWS)
            {
                let Some(StateObject::SamplerView(view)) = object(sub, handle) else {
                    continue;
                };
                let storage = self
                    .resources
                    .get(&view.resource)
                    .and_then(|resource| resource.format)
                    .map_or(SamplerSwizzle::IDENTITY, |format| {
                        swizzle_of(format.swizzle)
                    });
                key.sampler_swizzle[slot] = storage.then(swizzle_of(view.swizzle));
            }
        }
        Some([vertex_key, fragment_key])
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_with(
        &mut self,
        sub: &mut SubContext,
        program: &Program,
        draw: &DrawInfo,
        rasterizer: &Rasterizer,
        dsa: &DepthStencilAlpha,
        bound: &BoundFramebuffer,
        elements: &[crate::decode::VertexElement],
    ) -> bool {
        self.state.use_program(&mut self.gl, program.program);
        let flip_y = sub.viewport.scale[1] < 0.0;
        self.apply_viewport(sub, rasterizer);
        self.apply_rasterizer(sub, rasterizer, flip_y, bound);
        self.apply_depth_stencil(sub, dsa, bound);
        self.apply_blend(sub, bound);
        self.upload_uniforms(sub, program, rasterizer, dsa, bound, flip_y);
        if !self.bind_textures(sub, program) || !self.bind_uniform_buffers(sub, program) {
            return false;
        }
        if !self.bind_vertex_arrays(sub, draw, elements) {
            return false;
        }
        let instances = draw.instance_count.max(1);
        if draw.start_instance != 0 {
            self.log_once(
                "start-instance",
                format_args!("draws with a start instance ignore it (no GLES equivalent)"),
            );
        }
        if draw.indexed {
            let Some(index) = sub.index_buffer else {
                return false;
            };
            self.draw_indexed(sub, draw, index, instances)
        } else {
            self.gl
                .draw_arrays_instanced(draw.mode, draw.start, draw.count, instances);
            true
        }
    }

    fn draw_indexed(
        &mut self,
        sub: &SubContext,
        draw: &DrawInfo,
        index: IndexBuffer,
        instances: u32,
    ) -> bool {
        let data_type = match index.index_size {
            1 => gl::UNSIGNED_BYTE,
            2 => gl::UNSIGNED_SHORT,
            4 => gl::UNSIGNED_INT,
            _ => return false,
        };
        // GLES 3.0 always restarts at the type's largest value (`PRIMITIVE_RESTART_FIXED_INDEX`)
        // and has no switch: the guest's restart index must be that, and without restart a
        // maximal index is assumed never used.
        let largest = if index.index_size == 4 {
            u32::MAX
        } else {
            (1u32 << (index.index_size * 8)) - 1
        };
        if draw.primitive_restart && draw.restart_index != largest {
            self.log_once(
                "restart-index",
                format_args!(
                    "primitive restart index {:#x} is not the GLES fixed index",
                    draw.restart_index
                ),
            );
        }
        let Some(offset) = draw
            .start
            .checked_mul(index.index_size)
            .and_then(|start| start.checked_add(index.offset))
        else {
            return false;
        };
        let Some(resource) = self.resources.get_mut(&index.resource) else {
            return false;
        };
        let size = resource.description.width;
        if offset > size {
            return false;
        }
        // The vertex array is bound; the index twin goes into it.
        if resource.index_buffer(&mut self.gl).is_none() {
            return false;
        }
        let _ = sub;
        self.gl
            .draw_elements_instanced(draw.mode, draw.count, data_type, offset, instances);
        true
    }

    fn apply_viewport(&mut self, sub: &SubContext, rasterizer: &Rasterizer) {
        let viewport = sub.viewport;
        let half_width = viewport.scale[0].abs();
        let half_height = viewport.scale[1].abs();
        // Halves away from zero, as `f32::round` would (which `core` lacks); `as` saturates,
        // which is what a viewport out of range should do, and makes NaN 0.
        let round = |value: f32| {
            if value < 0.0 {
                -((-value + 0.5) as i32)
            } else {
                (value + 0.5) as i32
            }
        };
        let x = round(viewport.translate[0] - half_width);
        let y = round(viewport.translate[1] - half_height);
        let width = round(2.0 * half_width).max(0);
        let height = round(2.0 * half_height).max(0);
        self.state.viewport(&mut self.gl, [x, y, width, height]);
        let (near, far) = if rasterizer.clip_halfz {
            (
                viewport.translate[2],
                viewport.translate[2] + viewport.scale[2],
            )
        } else {
            (
                viewport.translate[2] - viewport.scale[2],
                viewport.translate[2] + viewport.scale[2],
            )
        };
        self.state.depth_range(&mut self.gl, near, far);
    }

    fn apply_rasterizer(
        &mut self,
        sub: &SubContext,
        rasterizer: &Rasterizer,
        flip_y: bool,
        bound: &BoundFramebuffer,
    ) {
        let _ = bound;
        self.state.set_capability(
            &mut self.gl,
            gl::RASTERIZER_DISCARD,
            rasterizer.rasterizer_discard,
        );
        let cull = match rasterizer.cull_face {
            FACE_FRONT => Some(gl::FRONT),
            FACE_BACK => Some(gl::BACK),
            FACE_FRONT_AND_BACK => Some(gl::FRONT_AND_BACK),
            _ => None,
        };
        self.state
            .set_capability(&mut self.gl, gl::CULL_FACE, cull.is_some());
        if let Some(mode) = cull {
            self.state.cull_face(&mut self.gl, mode);
        }
        // Gallium measures `front_ccw` in its window space, where y grows downwards, so a
        // triangle laid out with the guest's viewport has the opposite winding in GL's y-up
        // window space. Negating y in the shader mirrors it once more, but only when the
        // viewport's y scale is negative does that mirror match Gallium's: then the host draws
        // what Gallium would and the front face is the opposite of `front_ccw`. Mesa's FBO
        // passes have a positive scale and flip `front_ccw` themselves; taking it unchanged
        // culls every front face there (glmark2's terrain drew only its clear colour).
        let viewport_negative = sub.viewport.scale[1] < 0.0;
        let counter_clockwise = rasterizer.front_ccw == (flip_y != viewport_negative);
        self.state.front_face(
            &mut self.gl,
            if counter_clockwise { gl::CCW } else { gl::CW },
        );
        self.state
            .set_capability(&mut self.gl, gl::POLYGON_OFFSET_FILL, rasterizer.offset_tri);
        if rasterizer.offset_tri {
            self.state.polygon_offset(
                &mut self.gl,
                rasterizer.offset_scale,
                rasterizer.offset_units,
            );
        }
        if rasterizer.fill_front != POLYGON_MODE_FILL || rasterizer.fill_back != POLYGON_MODE_FILL {
            self.log_once(
                "polygon-mode",
                format_args!("GLES has no polygon modes; polygons are filled"),
            );
        }
        self.state
            .line_width(&mut self.gl, rasterizer.line_width.max(1.0));
        self.state
            .set_capability(&mut self.gl, gl::SCISSOR_TEST, rasterizer.scissor);
        if rasterizer.scissor {
            let scissor = sub.scissor;
            self.state.scissor(
                &mut self.gl,
                [
                    i32::from(scissor.min_x),
                    i32::from(scissor.min_y),
                    i32::from(scissor.max_x.saturating_sub(scissor.min_x)),
                    i32::from(scissor.max_y.saturating_sub(scissor.min_y)),
                ],
            );
        }
    }

    fn apply_depth_stencil(
        &mut self,
        sub: &SubContext,
        dsa: &DepthStencilAlpha,
        bound: &BoundFramebuffer,
    ) {
        let has_depth = bound
            .depth_stencil
            .is_some_and(|format| matches!(format.aspect, Aspect::Depth | Aspect::DepthStencil));
        let depth_test = dsa.depth_enabled && has_depth;
        self.state
            .set_capability(&mut self.gl, gl::DEPTH_TEST, depth_test);
        if depth_test {
            self.state.depth_func(&mut self.gl, compare(dsa.depth_func));
        }
        self.state.depth_mask(&mut self.gl, dsa.depth_writemask);
        let stencil_test = dsa.stencil[0].enabled
            && bound
                .depth_stencil
                .is_some_and(|format| format.has_stencil());
        self.state
            .set_capability(&mut self.gl, gl::STENCIL_TEST, stencil_test);
        if stencil_test {
            for face in 0..2 {
                // A back face without its own state uses the front's (Gallium's one-sided stencil).
                let state = if face == 1 && dsa.stencil[1].enabled {
                    dsa.stencil[1]
                } else {
                    dsa.stencil[0]
                };
                self.state.stencil(
                    &mut self.gl,
                    face,
                    (
                        compare(state.func),
                        i32::from(sub.stencil_reference[face]),
                        u32::from(state.valuemask),
                    ),
                    [
                        stencil_operation(state.fail_op),
                        stencil_operation(state.zfail_op),
                        stencil_operation(state.zpass_op),
                    ],
                    u32::from(state.writemask),
                );
            }
        }
    }

    fn apply_blend(&mut self, sub: &SubContext, bound: &BoundFramebuffer) {
        let blend = match object(sub, sub.blend) {
            Some(StateObject::Blend(blend)) => *blend,
            _ => Blend::default(),
        };
        if blend.logicop_enable {
            self.log_once(
                "logic-op",
                format_args!("GLES has no logic ops; blending is used instead"),
            );
        }
        self.state
            .set_capability(&mut self.gl, gl::DITHER, blend.dither);
        self.state.set_capability(
            &mut self.gl,
            gl::SAMPLE_ALPHA_TO_COVERAGE,
            blend.alpha_to_coverage,
        );
        self.state.blend_color(&mut self.gl, sub.blend_color);
        let alpha_forced =
            |slot: usize| bound.colors[slot].is_some_and(|format| format.alpha_forced);
        let mask = |target: &crate::decode::BlendTarget| {
            [
                target.colormask & MASK_RED != 0,
                target.colormask & MASK_GREEN != 0,
                target.colormask & MASK_BLUE != 0,
                target.colormask & MASK_ALPHA != 0,
            ]
        };
        let functions = |target: &crate::decode::BlendTarget, forced: bool| {
            (
                [
                    blend_equation(target.rgb_func),
                    blend_equation(target.alpha_func),
                ],
                [
                    blend_factor(target.rgb_src_factor, forced, true),
                    blend_factor(target.rgb_dst_factor, forced, true),
                    blend_factor(target.alpha_src_factor, forced, false),
                    blend_factor(target.alpha_dst_factor, forced, false),
                ],
            )
        };
        let independent = blend.independent_blend_enable
            && self.features.draw_buffers_indexed
            && (1..MAX_COLOR_BUFFERS).any(|slot| {
                blend.render_targets[slot] != blend.render_targets[0]
                    || alpha_forced(slot) != alpha_forced(0)
            });
        if independent {
            // The cache tracks only the non-indexed state; indexed calls make it stale.
            self.state.forget_blend();
            self.state.forget_color_mask();
            for slot in 0..usize::from(bound.color_buffer_count()) {
                let target = &blend.render_targets[slot];
                let buffer = slot as u32;
                if target.blend_enable {
                    self.gl.enable_indexed(gl::BLEND, buffer);
                    let (equation, factors) = functions(target, alpha_forced(slot));
                    self.gl
                        .blend_equation_separate_indexed(buffer, equation[0], equation[1]);
                    self.gl.blend_func_separate_indexed(
                        buffer, factors[0], factors[1], factors[2], factors[3],
                    );
                } else {
                    self.gl.disable_indexed(gl::BLEND, buffer);
                }
                self.gl.color_mask_indexed(buffer, mask(target));
            }
            return;
        }
        let target = &blend.render_targets[0];
        self.state
            .set_capability(&mut self.gl, gl::BLEND, target.blend_enable);
        if target.blend_enable {
            let (equation, factors) = functions(target, alpha_forced(0));
            self.state.blend(&mut self.gl, equation, factors);
        }
        self.state.color_mask(&mut self.gl, mask(target));
    }

    fn upload_uniforms(
        &mut self,
        sub: &SubContext,
        program: &Program,
        rasterizer: &Rasterizer,
        dsa: &DepthStencilAlpha,
        bound: &BoundFramebuffer,
        flip_y: bool,
    ) {
        for stage in [VERTEX, FRAGMENT] {
            let bindings = &program.stages[stage];
            let Some(location) = bindings.constants else {
                continue;
            };
            // GL takes the array whole; constants the guest did not set read as zero.
            let words = bindings.constant_vectors as usize * 4;
            let mut values = sub.constants[stage].clone();
            values.resize(words, 0);
            self.gl.uniform_4uiv(location, &values);
        }
        if let Some(location) = program.flip_y {
            self.gl.uniform_1i(location, i32::from(flip_y));
        }
        if let Some(location) = program.framebuffer_height {
            self.gl.uniform_1f(location, bound.height as f32);
        }
        if let Some(location) = program.alpha_reference {
            self.gl.uniform_1f(location, dsa.alpha_ref_value);
        }
        if let Some(location) = program.point_size {
            self.gl.uniform_1f(location, rasterizer.point_size);
        }
    }

    /// Binds every sampler the program reads. A missing view or one of the wrong target binds
    /// no texture, which samples as black, as an unbound Gallium slot does.
    fn bind_textures(&mut self, sub: &mut SubContext, program: &Program) -> bool {
        for stage in [VERTEX, FRAGMENT] {
            for binding in &program.stages[stage].samplers {
                let Some(target) = sampler_gl_target(binding.target) else {
                    self.log_once(
                        "texture-buffers",
                        format_args!("buffer textures are not supported on GLES 3.0"),
                    );
                    continue;
                };
                let slot = binding.slot as usize;
                let view_handle = sub.sampler_views[stage].get(slot).copied().unwrap_or(0);
                let view = match object(sub, view_handle) {
                    Some(StateObject::SamplerView(view)) => Some(*view),
                    _ => None,
                };
                let mut texture = 0;
                let mut format = None;
                if let Some(view) = view
                    && let Some(resource) = self.resources.get_mut(&view.resource)
                    && resource.texture_target() == Some(target)
                    && let Some(name) = resource.texture()
                {
                    texture = name;
                    format = resource.format;
                    let (first, last) = view.texture_levels();
                    let top = resource.levels.saturating_sub(1);
                    let base = u32::from(first).min(top);
                    let max = u32::from(last).clamp(base, top);
                    if (resource.base_level, resource.max_level) != (base, max) {
                        self.state
                            .bind_texture(&mut self.gl, binding.unit, target, name);
                        self.gl
                            .tex_parameter_i(target, gl::TEXTURE_BASE_LEVEL, base as i32);
                        self.gl
                            .tex_parameter_i(target, gl::TEXTURE_MAX_LEVEL, max as i32);
                        resource.base_level = base;
                        resource.max_level = max;
                    }
                    if let Some(location) = binding.levels {
                        self.gl.uniform_1i(location, (max - base + 1) as i32);
                    }
                }
                self.state
                    .bind_texture(&mut self.gl, binding.unit, target, texture);
                let state_handle = sub.sampler_states[stage].get(slot).copied().unwrap_or(0);
                let float_linear = self.features.float_linear;
                let sampler = match sub.objects.get_mut(&state_handle) {
                    Some(StateObject::SamplerState(object)) if state_handle != 0 => {
                        // GLES calls a texture incomplete when it filters what cannot be
                        // filtered: integers, depth without comparison, 32-bit floats without
                        // `OES_texture_float_linear`.
                        let nearest = format.is_some_and(|format| match format.aspect {
                            Aspect::Color(ColorType::Int | ColorType::Uint) => true,
                            Aspect::Color(ColorType::Float) => {
                                !float_linear && super::format_table::is_float32(&format)
                            }
                            _ => !object.state.compare_mode,
                        });
                        let mut taken = core::mem::replace(
                            object,
                            super::context::SamplerObject {
                                state: object.state,
                                sampler: 0,
                                nearest: 0,
                            },
                        );
                        let name = self.sampler_for(&mut taken, nearest);
                        if let Some(StateObject::SamplerState(object)) =
                            sub.objects.get_mut(&state_handle)
                        {
                            *object = taken;
                        }
                        name
                    }
                    _ => 0,
                };
                self.state.bind_sampler(&mut self.gl, binding.unit, sampler);
            }
        }
        true
    }

    fn bind_uniform_buffers(&mut self, sub: &SubContext, program: &Program) -> bool {
        for stage in [VERTEX, FRAGMENT] {
            for block in &program.stages[stage].blocks {
                let bound = sub.uniform_buffers[stage]
                    .get(block.index as usize)
                    .copied()
                    .flatten();
                let Some(bound) = bound else {
                    self.log_once(
                        "ubo-unbound",
                        format_args!("a draw reads a uniform block with no buffer bound; skipped"),
                    );
                    return false;
                };
                let Some(resource) = self.resources.get(&bound.resource) else {
                    return false;
                };
                let Some(buffer) = resource.buffer() else {
                    return false;
                };
                // WebGL refuses a draw whose bound range is smaller than the block.
                let size = bound.length.max(block.bytes);
                if bound
                    .offset
                    .checked_add(size)
                    .is_none_or(|end| end > resource.description.width)
                {
                    self.log_once(
                        "ubo-range",
                        format_args!("a uniform buffer range is smaller than its block; skipped"),
                    );
                    return false;
                }
                self.gl.bind_buffer_range(
                    gl::UNIFORM_BUFFER,
                    block.binding,
                    buffer,
                    bound.offset,
                    size,
                );
            }
        }
        true
    }

    /// Points the sub-context's vertex array at the vertex buffers. GLES 3.0 has no base
    /// vertex (`glDrawElementsBaseVertex` is 3.2), so an indexed draw's index bias moves every
    /// per-vertex attribute's offset by `bias * stride` instead; a bias that would move one
    /// before the buffer's start cannot be done and the draw is skipped.
    fn bind_vertex_arrays(
        &mut self,
        sub: &mut SubContext,
        draw: &DrawInfo,
        elements: &[crate::decode::VertexElement],
    ) -> bool {
        if sub.vertex_array == 0 {
            sub.vertex_array = self.gl.create_vertex_array();
            if sub.vertex_array == 0 {
                return false;
            }
        }
        self.state.bind_vertex_array(&mut self.gl, sub.vertex_array);
        let limit = (self.limits.vertex_attribs as usize).min(32);
        let bias = if draw.indexed {
            i64::from(draw.index_bias)
        } else {
            0
        };
        let mut enabled = 0u32;
        for (location, element) in elements.iter().enumerate().take(limit) {
            let index = location as u32;
            let source = sub
                .vertex_buffers
                .get(element.vertex_buffer_index as usize)
                .copied();
            let buffer = source.and_then(|source| {
                self.resources
                    .get(&source.resource)
                    .and_then(|found| found.buffer())
            });
            let format = vertex_format(element.src_format);
            let (Some(source), Some(buffer), Some(format)) = (source, buffer, format) else {
                if format.is_none() {
                    self.log_once(
                        "vertex-format",
                        format_args!("vertex format {} is not supported", element.src_format),
                    );
                }
                self.gl.disable_vertex_attrib_array(index);
                self.gl.vertex_attrib_4f(index, [0.0, 0.0, 0.0, 1.0]);
                continue;
            };
            let mut offset = i64::from(source.offset) + i64::from(element.src_offset);
            if element.instance_divisor == 0 {
                offset += bias * i64::from(source.stride);
            }
            let Ok(offset) = u32::try_from(offset) else {
                self.log_once(
                    "index-bias",
                    format_args!("an index bias moves vertices before their buffer; skipped"),
                );
                return false;
            };
            self.state.bind_array_buffer(&mut self.gl, buffer);
            match format.integer {
                Some(_) => self.gl.vertex_attrib_i_pointer(
                    index,
                    format.size,
                    format.data_type,
                    source.stride,
                    offset,
                ),
                None => self.gl.vertex_attrib_pointer(
                    index,
                    format.size,
                    format.data_type,
                    format.normalized,
                    source.stride,
                    offset,
                ),
            }
            self.gl
                .vertex_attrib_divisor(index, element.instance_divisor);
            self.gl.enable_vertex_attrib_array(index);
            enabled |= 1 << index;
        }
        // Arrays an earlier draw of this vertex array enabled and this one does not use.
        let stale = sub.enabled_attributes & !enabled;
        for index in 0..32 {
            if stale & (1 << index) != 0 {
                self.gl.disable_vertex_attrib_array(index);
            }
        }
        sub.enabled_attributes = enabled;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_formats_come_in_runs() {
        let format = vertex_format(virgl::R32G32B32_FLOAT).unwrap();
        assert_eq!(
            (format.size, format.data_type, format.normalized),
            (3, gl::FLOAT, false)
        );
        let format = vertex_format(virgl::R8G8B8A8_UNORM).unwrap();
        assert_eq!(
            (format.size, format.data_type, format.normalized),
            (4, gl::UNSIGNED_BYTE, true)
        );
        let format = vertex_format(virgl::R16G16_SINT).unwrap();
        assert_eq!((format.size, format.integer), (2, Some(true)));
        assert!(vertex_format(virgl::B8G8R8A8_UNORM).unwrap().bgra);
        assert_eq!(vertex_format(virgl::DXT1_RGB), None);
    }

    #[test]
    fn x_targets_read_destination_alpha_as_one() {
        assert_eq!(blend_factor(factor::DST_ALPHA, true, true), gl::ONE);
        assert_eq!(blend_factor(factor::INV_DST_ALPHA, true, false), gl::ZERO);
        assert_eq!(
            blend_factor(factor::SRC_ALPHA_SATURATE, true, true),
            gl::ZERO
        );
        assert_eq!(blend_factor(factor::DST_ALPHA, false, true), gl::DST_ALPHA);
    }
}
