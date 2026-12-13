//! Shaders and programs. A shader object keeps the guest's TGSI parsed (`tgsi::Shader`); a GL
//! program is built per vertex shader, fragment shader and the two shader keys the draw's state
//! gives them, as virglrenderer's `vrend_shader_select` and `add_cso_program` do, and kept in
//! the sub-context's cache until one of its shaders is destroyed.
//!
//! What a linked program needs bound, all by the translator's names (`tgsi::ShaderInfo`):
//! texture units handed out in order, fragment samplers first; uniform block bindings in order,
//! vertex blocks first; and the locations of the constant arrays and fixed uniforms. Units and
//! bindings are fixed at link, so a draw only binds textures and buffers to them.

use super::Renderer;
use super::context::{FRAGMENT, STAGES, VERTEX};
use crate::gl::{Gl, constants as gl};
use crate::tgsi::{self, Dialect, ShaderKey, TextureTarget, Varying};
use alloc::vec::Vec;

pub(crate) struct ShaderObject {
    pub serial: u64,
    /// `None` until the last chunk arrives, or when the text does not parse.
    pub shader: Option<tgsi::Shader>,
    pub varyings: Vec<Varying>,
}

impl ShaderObject {
    pub fn new(serial: u64) -> ShaderObject {
        ShaderObject {
            serial,
            shader: None,
            varyings: Vec::new(),
        }
    }

    pub fn set_text<G: Gl>(&mut self, renderer: &mut Renderer<G>, text: &str) {
        match tgsi::Shader::parse(text.as_bytes()) {
            Ok(shader) => {
                self.varyings = shader.varyings();
                self.shader = Some(shader);
            }
            Err(error) => renderer.log(format_args!("TGSI shader does not parse: {error}")),
        }
    }
}

/// A sampler the program reads, at the texture unit it was given.
#[derive(Clone, Debug)]
pub(crate) struct SamplerBinding {
    pub slot: u32,
    pub unit: u32,
    pub target: TextureTarget,
    /// `<name>_levels`, for `TXQ`: the view's level count.
    pub levels: Option<u32>,
}

#[derive(Clone, Debug)]
pub(crate) struct BlockBinding {
    /// The constant buffer, `CONST[index]`, `index` > 0.
    pub index: u32,
    pub binding: u32,
    /// The bytes GL requires bound: WebGL refuses a draw with a smaller range bound.
    pub bytes: u32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct StageBindings {
    pub constants: Option<u32>,
    pub constant_vectors: u32,
    pub blocks: Vec<BlockBinding>,
    pub samplers: Vec<SamplerBinding>,
}

pub(crate) struct Program {
    vertex: u64,
    fragment: u64,
    vertex_key: ShaderKey,
    fragment_key: ShaderKey,
    /// 0 when it did not translate, compile or link: its draws are skipped.
    pub program: u32,
    pub stages: [StageBindings; STAGES],
    pub flip_y: Option<u32>,
    pub framebuffer_height: Option<u32>,
    pub alpha_reference: Option<u32>,
    pub point_size: Option<u32>,
}

impl Program {
    pub fn uses(&self, serial: u64) -> bool {
        self.vertex == serial || self.fragment == serial
    }

    pub fn delete<G: Gl>(self, renderer: &mut Renderer<G>) {
        if self.program != 0 {
            renderer.gl.delete_program(self.program);
            renderer.state.forget_program();
        }
    }

    fn matches(
        &self,
        vertex: u64,
        fragment: u64,
        vertex_key: &ShaderKey,
        fragment_key: &ShaderKey,
    ) -> bool {
        self.vertex == vertex
            && self.fragment == fragment
            && &self.vertex_key == vertex_key
            && &self.fragment_key == fragment_key
    }
}

/// Programs one sub-context keeps. Keys change with state (sampler swizzles, framebuffer
/// formats), so a guest can make many; past this the oldest go.
const MAX_PROGRAMS: usize = 256;

impl<G: Gl> Renderer<G> {
    /// The index in `programs` of the program for these shaders and keys, linked on first use.
    pub(crate) fn program(
        &mut self,
        programs: &mut Vec<Program>,
        shaders: [&ShaderObject; STAGES],
        keys: [ShaderKey; STAGES],
    ) -> usize {
        let (vertex, fragment) = (shaders[VERTEX].serial, shaders[FRAGMENT].serial);
        if let Some(found) = programs
            .iter()
            .position(|program| program.matches(vertex, fragment, &keys[VERTEX], &keys[FRAGMENT]))
        {
            return found;
        }
        if programs.len() >= MAX_PROGRAMS {
            let oldest = programs.remove(0);
            oldest.delete(self);
        }
        let [vertex_key, fragment_key] = keys;
        let mut program = Program {
            vertex,
            fragment,
            vertex_key,
            fragment_key,
            program: 0,
            stages: [StageBindings::default(), StageBindings::default()],
            flip_y: None,
            framebuffer_height: None,
            alpha_reference: None,
            point_size: None,
        };
        self.link(&mut program, shaders);
        programs.push(program);
        programs.len() - 1
    }

    fn link(&mut self, program: &mut Program, shaders: [&ShaderObject; STAGES]) {
        let keys = [&program.vertex_key, &program.fragment_key];
        let mut translations = Vec::new();
        for stage in [VERTEX, FRAGMENT] {
            let Some(shader) = &shaders[stage].shader else {
                return;
            };
            match shader.translate(keys[stage], Dialect::Gles300) {
                Ok(translation) => translations.push(translation),
                Err(error) => {
                    self.log(format_args!("shader does not translate: {error}"));
                    return;
                }
            }
        }
        let mut compiled = Vec::new();
        for (stage, translation) in translations.iter().enumerate() {
            let gl_stage = if stage == VERTEX {
                gl::VERTEX_SHADER
            } else {
                gl::FRAGMENT_SHADER
            };
            let shader = self.gl.create_shader(gl_stage);
            if shader == 0 {
                break;
            }
            self.gl.shader_source(shader, &translation.glsl);
            self.gl.compile_shader(shader);
            if !self.gl.get_shader_compile_status(shader) {
                let log = self.gl.get_shader_info_log(shader);
                self.log(format_args!(
                    "GLSL does not compile: {log}\n{}",
                    translation.glsl
                ));
                self.gl.delete_shader(shader);
                break;
            }
            compiled.push(shader);
        }
        if compiled.len() != STAGES {
            for shader in compiled {
                self.gl.delete_shader(shader);
            }
            return;
        }
        let linked = self.gl.create_program();
        if linked == 0 {
            for shader in compiled {
                self.gl.delete_shader(shader);
            }
            return;
        }
        for &shader in &compiled {
            self.gl.attach_shader(linked, shader);
        }
        self.gl.link_program(linked);
        // The program keeps what it linked; the shader objects can go now.
        for shader in compiled {
            self.gl.delete_shader(shader);
        }
        if !self.gl.get_program_link_status(linked) {
            let log = self.gl.get_program_info_log(linked);
            self.log(format_args!("GLSL does not link: {log}"));
            self.gl.delete_program(linked);
            return;
        }
        program.program = linked;
        self.state.use_program(&mut self.gl, linked);
        let combined_units = self.limits.combined_texture_units;
        let mut next_unit = 0;
        let mut next_binding = 0;
        // Fragment first: a program that runs out of units loses vertex texturing, which is
        // rarer.
        for stage in [FRAGMENT, VERTEX] {
            let info = &translations[stage].info;
            let bindings = &mut program.stages[stage];
            bindings.constant_vectors = info.constant_vectors;
            if info.constant_vectors > 0 {
                bindings.constants = self.gl.get_uniform_location(linked, info.constant_uniform);
            }
            for block in &info.uniform_blocks {
                let Some(index) = self.gl.get_uniform_block_index(linked, &block.name) else {
                    continue;
                };
                if next_binding >= self.limits.uniform_buffer_bindings {
                    self.log_once(
                        "ubo-bindings",
                        format_args!("a program uses more uniform blocks than the host has"),
                    );
                    break;
                }
                self.gl.uniform_block_binding(linked, index, next_binding);
                bindings.blocks.push(BlockBinding {
                    index: block.index,
                    binding: next_binding,
                    bytes: block.vectors * 16,
                });
                next_binding += 1;
            }
            for sampler in &info.samplers {
                let Some(location) = self.gl.get_uniform_location(linked, &sampler.name) else {
                    continue;
                };
                if next_unit >= combined_units {
                    self.log_once(
                        "texture-units",
                        format_args!("a program samples more textures than the host has units"),
                    );
                    break;
                }
                self.gl.uniform_1i(location, next_unit as i32);
                let levels = sampler
                    .level_count_uniform
                    .as_ref()
                    .and_then(|name| self.gl.get_uniform_location(linked, name));
                bindings.samplers.push(SamplerBinding {
                    slot: sampler.slot,
                    unit: next_unit,
                    target: sampler.target,
                    levels,
                });
                next_unit += 1;
            }
        }
        let vertex = &translations[VERTEX].info;
        let fragment = &translations[FRAGMENT].info;
        if vertex.uses_flip_y {
            program.flip_y = self.gl.get_uniform_location(linked, tgsi::FLIP_Y_UNIFORM);
        }
        if vertex.uses_point_size {
            program.point_size = self
                .gl
                .get_uniform_location(linked, tgsi::POINT_SIZE_UNIFORM);
        }
        if fragment.uses_framebuffer_height {
            program.framebuffer_height = self
                .gl
                .get_uniform_location(linked, tgsi::FRAMEBUFFER_HEIGHT_UNIFORM);
        }
        if fragment.uses_alpha_reference {
            program.alpha_reference = self
                .gl
                .get_uniform_location(linked, tgsi::ALPHA_REFERENCE_UNIFORM);
        }
    }
}
