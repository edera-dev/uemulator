//! The GL state the renderer last set, so a draw that changes nothing makes no call. On the web
//! every GL call crosses from wasm into JavaScript and is validated by WebGL, and a virgl frame
//! re-sends most of its state per draw, so this is where most calls are saved.
//!
//! The cache must never claim a state GL is not in: whenever something changes GL state behind
//! it (the host presenting, a lost context, a deleted object that GL unbinds by itself), the
//! affected part is forgotten and set again on next use.

use crate::gl::{Gl, constants as gl};
use alloc::collections::BTreeMap;

#[derive(Default)]
pub(crate) struct StateCache {
    capabilities: BTreeMap<u32, bool>,
    draw_framebuffer: Option<u32>,
    read_framebuffer: Option<u32>,
    program: Option<u32>,
    vertex_array: Option<u32>,
    active_texture: Option<u32>,
    /// Per unit: target and texture.
    textures: BTreeMap<u32, (u32, u32)>,
    samplers: BTreeMap<u32, u32>,
    viewport: Option<[i32; 4]>,
    scissor: Option<[i32; 4]>,
    depth_range: Option<[u32; 2]>,
    color_mask: Option<[bool; 4]>,
    depth_mask: Option<bool>,
    depth_func: Option<u32>,
    blend_equation: Option<[u32; 2]>,
    blend_function: Option<[u32; 4]>,
    blend_color: Option<[u32; 4]>,
    cull_face: Option<u32>,
    front_face: Option<u32>,
    polygon_offset: Option<[u32; 2]>,
    line_width: Option<u32>,
    pixel_store: BTreeMap<u32, i32>,
    /// Front and back: function, reference, value mask; operations; write mask.
    stencil_function: [Option<(u32, i32, u32)>; 2],
    stencil_operation: [Option<[u32; 3]>; 2],
    stencil_write_mask: [Option<u32>; 2],
    /// The buffer bound to `ARRAY_BUFFER` (not part of a vertex array's state).
    array_buffer: Option<u32>,
}

const FACES: [u32; 2] = [gl::FRONT, gl::BACK];

impl StateCache {
    pub fn set_capability(&mut self, gl: &mut impl Gl, capability: u32, enabled: bool) {
        if self.capabilities.get(&capability) != Some(&enabled) {
            if enabled {
                gl.enable(capability);
            } else {
                gl.disable(capability);
            }
            self.capabilities.insert(capability, enabled);
        }
    }

    pub fn bind_framebuffer(&mut self, gl: &mut impl Gl, target: u32, framebuffer: u32) {
        let (draw, read) = match target {
            gl::DRAW_FRAMEBUFFER => (true, false),
            gl::READ_FRAMEBUFFER => (false, true),
            _ => (true, true),
        };
        let draw_stale = draw && self.draw_framebuffer != Some(framebuffer);
        let read_stale = read && self.read_framebuffer != Some(framebuffer);
        if draw_stale || read_stale {
            gl.bind_framebuffer(target, framebuffer);
            if draw {
                self.draw_framebuffer = Some(framebuffer);
            }
            if read {
                self.read_framebuffer = Some(framebuffer);
            }
        }
    }

    pub fn forget_framebuffers(&mut self) {
        self.draw_framebuffer = None;
        self.read_framebuffer = None;
    }

    /// GL unbinds a deleted framebuffer by itself.
    pub fn framebuffer_deleted(&mut self, framebuffer: u32) {
        if self.draw_framebuffer == Some(framebuffer) {
            self.draw_framebuffer = Some(0);
        }
        if self.read_framebuffer == Some(framebuffer) {
            self.read_framebuffer = Some(0);
        }
    }

    pub fn use_program(&mut self, gl: &mut impl Gl, program: u32) {
        if self.program != Some(program) {
            gl.use_program(program);
            self.program = Some(program);
        }
    }

    pub fn forget_program(&mut self) {
        self.program = None;
    }

    pub fn bind_vertex_array(&mut self, gl: &mut impl Gl, vertex_array: u32) {
        if self.vertex_array != Some(vertex_array) {
            gl.bind_vertex_array(vertex_array);
            self.vertex_array = Some(vertex_array);
        }
    }

    pub fn forget_vertex_array(&mut self) {
        self.vertex_array = None;
    }

    pub fn bind_array_buffer(&mut self, gl: &mut impl Gl, buffer: u32) {
        if self.array_buffer != Some(buffer) {
            gl.bind_buffer(gl::ARRAY_BUFFER, buffer);
            self.array_buffer = Some(buffer);
        }
    }

    pub fn forget_buffers(&mut self) {
        self.array_buffer = None;
    }

    pub fn bind_texture(&mut self, gl: &mut impl Gl, unit: u32, target: u32, texture: u32) {
        if self.textures.get(&unit) == Some(&(target, texture)) {
            return;
        }
        self.active_texture(gl, unit);
        gl.bind_texture(target, texture);
        self.textures.insert(unit, (target, texture));
    }

    pub fn active_texture(&mut self, gl: &mut impl Gl, unit: u32) {
        if self.active_texture != Some(unit) {
            gl.active_texture(gl::TEXTURE0 + unit);
            self.active_texture = Some(unit);
        }
    }

    /// After anything bound textures without the cache (uploads bind to the active unit).
    pub fn forget_textures(&mut self) {
        self.textures.clear();
        self.active_texture = None;
    }

    pub fn bind_sampler(&mut self, gl: &mut impl Gl, unit: u32, sampler: u32) {
        if self.samplers.get(&unit) != Some(&sampler) {
            gl.bind_sampler(unit, sampler);
            self.samplers.insert(unit, sampler);
        }
    }

    pub fn forget_samplers(&mut self) {
        self.samplers.clear();
    }

    pub fn viewport(&mut self, gl: &mut impl Gl, rect: [i32; 4]) {
        if self.viewport != Some(rect) {
            gl.viewport(rect[0], rect[1], rect[2], rect[3]);
            self.viewport = Some(rect);
        }
    }

    pub fn scissor(&mut self, gl: &mut impl Gl, rect: [i32; 4]) {
        if self.scissor != Some(rect) {
            gl.scissor(rect[0], rect[1], rect[2], rect[3]);
            self.scissor = Some(rect);
        }
    }

    pub fn depth_range(&mut self, gl: &mut impl Gl, near: f32, far: f32) {
        let bits = [near.to_bits(), far.to_bits()];
        if self.depth_range != Some(bits) {
            gl.depth_range(near, far);
            self.depth_range = Some(bits);
        }
    }

    pub fn color_mask(&mut self, gl: &mut impl Gl, mask: [bool; 4]) {
        if self.color_mask != Some(mask) {
            gl.color_mask(mask);
            self.color_mask = Some(mask);
        }
    }

    /// Indexed calls change one buffer's state, which the cache does not track per buffer.
    pub fn forget_color_mask(&mut self) {
        self.color_mask = None;
    }

    pub fn depth_mask(&mut self, gl: &mut impl Gl, enabled: bool) {
        if self.depth_mask != Some(enabled) {
            gl.depth_mask(enabled);
            self.depth_mask = Some(enabled);
        }
    }

    pub fn depth_func(&mut self, gl: &mut impl Gl, function: u32) {
        if self.depth_func != Some(function) {
            gl.depth_func(function);
            self.depth_func = Some(function);
        }
    }

    pub fn blend(&mut self, gl: &mut impl Gl, equation: [u32; 2], function: [u32; 4]) {
        if self.blend_equation != Some(equation) {
            gl.blend_equation_separate(equation[0], equation[1]);
            self.blend_equation = Some(equation);
        }
        if self.blend_function != Some(function) {
            gl.blend_func_separate(function[0], function[1], function[2], function[3]);
            self.blend_function = Some(function);
        }
    }

    pub fn forget_blend(&mut self) {
        self.blend_equation = None;
        self.blend_function = None;
        self.capabilities.remove(&gl::BLEND);
    }

    pub fn blend_color(&mut self, gl: &mut impl Gl, color: [f32; 4]) {
        let bits = color.map(f32::to_bits);
        if self.blend_color != Some(bits) {
            gl.blend_color(color);
            self.blend_color = Some(bits);
        }
    }

    pub fn cull_face(&mut self, gl: &mut impl Gl, mode: u32) {
        if self.cull_face != Some(mode) {
            gl.cull_face(mode);
            self.cull_face = Some(mode);
        }
    }

    pub fn front_face(&mut self, gl: &mut impl Gl, mode: u32) {
        if self.front_face != Some(mode) {
            gl.front_face(mode);
            self.front_face = Some(mode);
        }
    }

    pub fn polygon_offset(&mut self, gl: &mut impl Gl, factor: f32, units: f32) {
        let bits = [factor.to_bits(), units.to_bits()];
        if self.polygon_offset != Some(bits) {
            gl.polygon_offset(factor, units);
            self.polygon_offset = Some(bits);
        }
    }

    pub fn line_width(&mut self, gl: &mut impl Gl, width: f32) {
        if self.line_width != Some(width.to_bits()) {
            gl.line_width(width);
            self.line_width = Some(width.to_bits());
        }
    }

    pub fn pixel_store(&mut self, gl: &mut impl Gl, parameter: u32, value: i32) {
        if self.pixel_store.get(&parameter) != Some(&value) {
            gl.pixel_store_i(parameter, value);
            self.pixel_store.insert(parameter, value);
        }
    }

    /// `face` 0 is the front, 1 the back.
    pub fn stencil(
        &mut self,
        gl: &mut impl Gl,
        face: usize,
        function: (u32, i32, u32),
        operation: [u32; 3],
        write_mask: u32,
    ) {
        if self.stencil_function[face] != Some(function) {
            gl.stencil_func_separate(FACES[face], function.0, function.1, function.2);
            self.stencil_function[face] = Some(function);
        }
        if self.stencil_operation[face] != Some(operation) {
            gl.stencil_op_separate(FACES[face], operation[0], operation[1], operation[2]);
            self.stencil_operation[face] = Some(operation);
        }
        self.stencil_write_mask(gl, face, write_mask);
    }

    pub fn stencil_write_mask(&mut self, gl: &mut impl Gl, face: usize, mask: u32) {
        if self.stencil_write_mask[face] != Some(mask) {
            gl.stencil_mask_separate(FACES[face], mask);
            self.stencil_write_mask[face] = Some(mask);
        }
    }
}
