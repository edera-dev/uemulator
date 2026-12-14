//! A `Gl` for tests: records every call as text (`"draw_arrays_instanced(4, 0, 3, 1)"`), hands
//! out names, compiles and links everything, and models just enough memory to check transfers:
//! buffer contents, 8-bit RGBA and RGB565 texture images, framebuffer attachments, and
//! `readPixels` into a pack buffer.

use crate::gl::{Gl, SyncStatus, constants as gl};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Debug, Default)]
struct Image {
    width: u32,
    texel_bytes: u32,
    data: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct FakeGl {
    pub calls: Vec<String>,
    next_name: u32,
    pub extensions: BTreeSet<&'static str>,
    buffers: BTreeMap<u32, Vec<u8>>,
    bound_buffers: BTreeMap<u32, u32>,
    /// Texture and its internal format.
    texture_formats: BTreeMap<u32, u32>,
    /// (texture, level, layer) to the image.
    images: BTreeMap<(u32, u32, u32), Image>,
    bound_textures: BTreeMap<u32, u32>,
    /// Framebuffer to attachment point to (texture, level, layer).
    framebuffers: BTreeMap<u32, BTreeMap<u32, (u32, u32, u32)>>,
    draw_framebuffer: u32,
    read_framebuffer: u32,
    pub query_result: u64,
    /// `clientWaitSync` answers pending this many times before it signals.
    pub sync_delay: u32,
    sync_waits: BTreeMap<u32, u32>,
    pub uniform_names: BTreeMap<u32, String>,
    pub shader_sources: Vec<String>,
    /// Calls `compile_shader` fails on, by source substring.
    pub fail_compile: Option<&'static str>,
    pub dialect: crate::tgsi::Dialect,
}

/// Bytes per texel of the internal formats the tests store.
fn texel_bytes(internal_format: u32) -> u32 {
    match internal_format {
        gl::R8 => 1,
        gl::RG8 | gl::RGB565 => 2,
        gl::RGBA32F => 16,
        _ => 4,
    }
}

impl FakeGl {
    pub fn new() -> FakeGl {
        FakeGl {
            next_name: 1,
            query_result: 1,
            ..FakeGl::default()
        }
    }

    fn name(&mut self) -> u32 {
        let name = self.next_name;
        self.next_name += 1;
        name
    }

    /// What GL holds in buffer `name`.
    pub fn buffer_contents(&self, name: u32) -> Option<&[u8]> {
        self.buffers.get(&name).map(Vec::as_slice)
    }

    fn record(&mut self, call: String) {
        self.calls.push(call);
    }

    pub fn count(&self, prefix: &str) -> usize {
        self.calls
            .iter()
            .filter(|call| call.starts_with(prefix))
            .count()
    }

    pub fn find(&self, prefix: &str) -> Vec<&String> {
        self.calls
            .iter()
            .filter(|call| call.starts_with(prefix))
            .collect()
    }

    fn bound(&self, target: u32) -> u32 {
        self.bound_buffers.get(&target).copied().unwrap_or(0)
    }

    fn store(&mut self, texture: u32, level: u32, layer: u32, region: [u32; 4], pixels: &[u8]) {
        let Some(image) = self.images.get_mut(&(texture, level, layer)) else {
            return;
        };
        let [x, y, width, height] = region;
        let texel = image.texel_bytes as usize;
        for row in 0..height {
            let source = (row * width) as usize * texel;
            let destination = (((y + row) * image.width + x) as usize) * texel;
            let length = width as usize * texel;
            if let (Some(from), Some(to)) = (
                pixels.get(source..source + length),
                image.data.get_mut(destination..destination + length),
            ) {
                to.copy_from_slice(from);
            }
        }
    }

    fn texture_bound_to(&self, target: u32) -> u32 {
        self.bound_textures.get(&target).copied().unwrap_or(0)
    }
}

impl Gl for FakeGl {
    fn dialect(&self) -> crate::tgsi::Dialect {
        self.dialect
    }

    fn has_extension(&mut self, name: &str) -> bool {
        self.extensions.contains(name)
    }
    fn get_integer(&mut self, _parameter: u32) -> i32 {
        0
    }
    fn get_error(&mut self) -> u32 {
        0
    }
    fn flush(&mut self) {
        self.record(String::from("flush()"));
    }

    fn create_texture(&mut self) -> u32 {
        let name = self.name();
        self.record(format!("create_texture() = {name}"));
        name
    }
    fn delete_texture(&mut self, texture: u32) {
        self.images.retain(|&(owner, _, _), _| owner != texture);
        self.record(format!("delete_texture({texture})"));
    }
    fn active_texture(&mut self, unit: u32) {
        self.record(format!("active_texture({unit:#x})"));
    }
    fn bind_texture(&mut self, target: u32, texture: u32) {
        self.bound_textures.insert(target, texture);
        self.record(format!("bind_texture({target:#x}, {texture})"));
    }
    fn tex_storage_2d(
        &mut self,
        target: u32,
        levels: u32,
        internal_format: u32,
        width: u32,
        height: u32,
    ) {
        self.tex_storage_3d(target, levels, internal_format, width, height, 1);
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
        let texture = self.texture_bound_to(target);
        self.texture_formats.insert(texture, internal_format);
        let texel = texel_bytes(internal_format);
        let layers = if target == gl::TEXTURE_CUBE_MAP {
            6
        } else {
            depth
        };
        for level in 0..levels {
            let (w, h) = ((width >> level).max(1), (height >> level).max(1));
            let layers = if target == gl::TEXTURE_3D {
                (depth >> level).max(1)
            } else {
                layers
            };
            for layer in 0..layers {
                self.images.insert(
                    (texture, level, layer),
                    Image {
                        width: w,
                        texel_bytes: texel,
                        data: vec![0; (w * h * texel) as usize],
                    },
                );
            }
        }
        self.record(format!(
            "tex_storage({target:#x}, {levels}, {internal_format:#x}, {width}, {height}, {depth})"
        ));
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
        let (bind_target, layer) = if (gl::TEXTURE_CUBE_MAP_POSITIVE_X
            ..gl::TEXTURE_CUBE_MAP_POSITIVE_X + 6)
            .contains(&target)
        {
            (
                gl::TEXTURE_CUBE_MAP,
                target - gl::TEXTURE_CUBE_MAP_POSITIVE_X,
            )
        } else {
            (target, 0)
        };
        let texture = self.texture_bound_to(bind_target);
        self.store(texture, level, layer, [x, y, width, height], pixels);
        self.record(format!(
            "tex_sub_image_2d({target:#x}, {level}, {x}, {y}, {width}, {height}, {format:#x}, {data_type:#x}, {pixels:?})"
        ));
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
        let texture = self.texture_bound_to(target);
        let texel = self
            .texture_formats
            .get(&texture)
            .map_or(4, |&format| texel_bytes(format));
        let layer_bytes = (width * height * texel) as usize;
        for slice in 0..depth {
            let start = slice as usize * layer_bytes;
            if let Some(bytes) = pixels.get(start..start + layer_bytes) {
                let bytes = bytes.to_vec();
                self.store(texture, level, z + slice, [x, y, width, height], &bytes);
            }
        }
        self.record(format!(
            "tex_sub_image_3d({target:#x}, {level}, {x}, {y}, {z}, {width}, {height}, {depth}, {format:#x}, {data_type:#x})"
        ));
    }
    fn tex_parameter_i(&mut self, target: u32, parameter: u32, value: i32) {
        self.record(format!(
            "tex_parameter_i({target:#x}, {parameter:#x}, {value})"
        ));
    }
    fn pixel_store_i(&mut self, parameter: u32, value: i32) {
        self.record(format!("pixel_store_i({parameter:#x}, {value})"));
    }

    fn create_sampler(&mut self) -> u32 {
        let name = self.name();
        self.record(format!("create_sampler() = {name}"));
        name
    }
    fn delete_sampler(&mut self, sampler: u32) {
        self.record(format!("delete_sampler({sampler})"));
    }
    fn bind_sampler(&mut self, unit: u32, sampler: u32) {
        self.record(format!("bind_sampler({unit}, {sampler})"));
    }
    fn sampler_parameter_i(&mut self, sampler: u32, parameter: u32, value: i32) {
        self.record(format!(
            "sampler_parameter_i({sampler}, {parameter:#x}, {value:#x})"
        ));
    }
    fn sampler_parameter_f(&mut self, sampler: u32, parameter: u32, value: f32) {
        self.record(format!(
            "sampler_parameter_f({sampler}, {parameter:#x}, {value})"
        ));
    }

    fn create_buffer(&mut self) -> u32 {
        let name = self.name();
        self.buffers.insert(name, Vec::new());
        self.record(format!("create_buffer() = {name}"));
        name
    }
    fn delete_buffer(&mut self, buffer: u32) {
        self.buffers.remove(&buffer);
        self.record(format!("delete_buffer({buffer})"));
    }
    fn bind_buffer(&mut self, target: u32, buffer: u32) {
        self.bound_buffers.insert(target, buffer);
        self.record(format!("bind_buffer({target:#x}, {buffer})"));
    }
    fn bind_buffer_range(&mut self, target: u32, index: u32, buffer: u32, offset: u32, size: u32) {
        self.record(format!(
            "bind_buffer_range({target:#x}, {index}, {buffer}, {offset}, {size})"
        ));
    }
    fn bind_buffer_base(&mut self, target: u32, index: u32, buffer: u32) {
        self.record(format!("bind_buffer_base({target:#x}, {index}, {buffer})"));
    }
    fn buffer_data_size(&mut self, target: u32, size: u32, usage: u32) {
        let buffer = self.bound(target);
        self.buffers.insert(buffer, vec![0; size as usize]);
        self.record(format!("buffer_data_size({target:#x}, {size}, {usage:#x})"));
    }
    fn buffer_sub_data(&mut self, target: u32, offset: u32, data: &[u8]) {
        let buffer = self.bound(target);
        if let Some(contents) = self.buffers.get_mut(&buffer)
            && let Some(slice) = contents.get_mut(offset as usize..offset as usize + data.len())
        {
            slice.copy_from_slice(data);
        }
        self.record(format!("buffer_sub_data({target:#x}, {offset}, {data:?})"));
    }
    fn copy_buffer_sub_data(
        &mut self,
        read_target: u32,
        write_target: u32,
        read_offset: u32,
        write_offset: u32,
        size: u32,
    ) {
        let (from, to) = (self.bound(read_target), self.bound(write_target));
        let bytes = self
            .buffers
            .get(&from)
            .and_then(|contents| contents.get(read_offset as usize..(read_offset + size) as usize))
            .map(<[u8]>::to_vec);
        if let Some(bytes) = bytes
            && let Some(contents) = self.buffers.get_mut(&to)
            && let Some(slice) =
                contents.get_mut(write_offset as usize..(write_offset + size) as usize)
        {
            slice.copy_from_slice(&bytes);
        }
        self.record(format!(
            "copy_buffer_sub_data({read_offset}, {write_offset}, {size})"
        ));
    }
    fn get_buffer_sub_data(&mut self, target: u32, offset: u32, data: &mut [u8]) {
        let buffer = self.bound(target);
        if let Some(contents) = self.buffers.get(&buffer)
            && let Some(slice) = contents.get(offset as usize..offset as usize + data.len())
        {
            data.copy_from_slice(slice);
        }
        self.record(format!(
            "get_buffer_sub_data({target:#x}, {offset}, {})",
            data.len()
        ));
    }

    fn create_framebuffer(&mut self) -> u32 {
        let name = self.name();
        self.framebuffers.insert(name, BTreeMap::new());
        self.record(format!("create_framebuffer() = {name}"));
        name
    }
    fn delete_framebuffer(&mut self, framebuffer: u32) {
        self.framebuffers.remove(&framebuffer);
        self.record(format!("delete_framebuffer({framebuffer})"));
    }
    fn bind_framebuffer(&mut self, target: u32, framebuffer: u32) {
        if target != gl::READ_FRAMEBUFFER {
            self.draw_framebuffer = framebuffer;
        }
        if target != gl::DRAW_FRAMEBUFFER {
            self.read_framebuffer = framebuffer;
        }
        self.record(format!("bind_framebuffer({target:#x}, {framebuffer})"));
    }
    fn framebuffer_texture_2d(
        &mut self,
        target: u32,
        attachment: u32,
        texture_target: u32,
        texture: u32,
        level: u32,
    ) {
        let layer = texture_target
            .saturating_sub(gl::TEXTURE_CUBE_MAP_POSITIVE_X)
            .min(5)
            * u32::from(texture_target != gl::TEXTURE_2D);
        let framebuffer = if target == gl::READ_FRAMEBUFFER {
            self.read_framebuffer
        } else {
            self.draw_framebuffer
        };
        if let Some(points) = self.framebuffers.get_mut(&framebuffer) {
            points.insert(attachment, (texture, level, layer));
        }
        self.record(format!(
            "framebuffer_texture_2d({target:#x}, {attachment:#x}, {texture_target:#x}, {texture}, {level})"
        ));
    }
    fn framebuffer_texture_layer(
        &mut self,
        target: u32,
        attachment: u32,
        texture: u32,
        level: u32,
        layer: u32,
    ) {
        let framebuffer = if target == gl::READ_FRAMEBUFFER {
            self.read_framebuffer
        } else {
            self.draw_framebuffer
        };
        if let Some(points) = self.framebuffers.get_mut(&framebuffer) {
            points.insert(attachment, (texture, level, layer));
        }
        self.record(format!(
            "framebuffer_texture_layer({target:#x}, {attachment:#x}, {texture}, {level}, {layer})"
        ));
    }
    fn framebuffer_renderbuffer(&mut self, target: u32, attachment: u32, renderbuffer: u32) {
        self.record(format!(
            "framebuffer_renderbuffer({target:#x}, {attachment:#x}, {renderbuffer})"
        ));
    }
    fn check_framebuffer_status(&mut self, _target: u32) -> u32 {
        gl::FRAMEBUFFER_COMPLETE
    }
    fn draw_buffers(&mut self, buffers: &[u32]) {
        self.record(format!("draw_buffers({buffers:x?})"));
    }
    fn read_buffer(&mut self, buffer: u32) {
        self.record(format!("read_buffer({buffer:#x})"));
    }
    fn blit_framebuffer(
        &mut self,
        source: [i32; 4],
        destination: [i32; 4],
        mask: u32,
        filter: u32,
    ) {
        self.record(format!(
            "blit_framebuffer({source:?}, {destination:?}, {mask:#x}, {filter:#x})"
        ));
    }
    fn clear_buffer_fv(&mut self, buffer: u32, draw_buffer: u32, value: [f32; 4]) {
        self.record(format!(
            "clear_buffer_fv({buffer:#x}, {draw_buffer}, {value:?})"
        ));
    }
    fn clear_buffer_iv(&mut self, buffer: u32, draw_buffer: u32, value: [i32; 4]) {
        self.record(format!(
            "clear_buffer_iv({buffer:#x}, {draw_buffer}, {value:?})"
        ));
    }
    fn clear_buffer_uiv(&mut self, buffer: u32, draw_buffer: u32, value: [u32; 4]) {
        self.record(format!(
            "clear_buffer_uiv({buffer:#x}, {draw_buffer}, {value:?})"
        ));
    }
    fn clear_buffer_fi(&mut self, buffer: u32, draw_buffer: u32, depth: f32, stencil: i32) {
        self.record(format!(
            "clear_buffer_fi({buffer:#x}, {draw_buffer}, {depth}, {stencil})"
        ));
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
        self.record(format!(
            "read_pixels_to_pack_buffer({x}, {y}, {width}, {height}, {format:#x}, {data_type:#x}, {offset})"
        ));
        let Some(&(texture, level, layer)) = self
            .framebuffers
            .get(&self.read_framebuffer)
            .and_then(|points| points.get(&gl::COLOR_ATTACHMENT0))
        else {
            return;
        };
        let Some(image) = self.images.get(&(texture, level, layer)).cloned() else {
            return;
        };
        let internal = self
            .texture_formats
            .get(&texture)
            .copied()
            .unwrap_or(gl::RGBA8);
        let mut out = Vec::new();
        for row in y..y + height {
            for column in x..x + width {
                let at = ((row * image.width + column) * image.texel_bytes) as usize;
                let texel = image
                    .data
                    .get(at..at + image.texel_bytes as usize)
                    .unwrap_or(&[]);
                // `readPixels` gives RGBA bytes; only what the tests store is converted.
                match (internal, format, data_type) {
                    (gl::RGB565, gl::RGBA, gl::UNSIGNED_BYTE) => {
                        let value = u16::from_le_bytes([texel[0], texel[1]]);
                        let expand = |bits: u16, width: u32| {
                            ((u32::from(bits) * 255 + ((1 << width) - 1) / 2) / ((1 << width) - 1))
                                as u8
                        };
                        out.extend_from_slice(&[
                            expand(value >> 11, 5),
                            expand((value >> 5) & 0x3f, 6),
                            expand(value & 0x1f, 5),
                            255,
                        ]);
                    }
                    (gl::R8, gl::RGBA, gl::UNSIGNED_BYTE) => {
                        out.extend_from_slice(&[texel[0], 0, 0, 255])
                    }
                    _ => out.extend_from_slice(texel),
                }
            }
        }
        let pack = self.bound(gl::PIXEL_PACK_BUFFER);
        if let Some(contents) = self.buffers.get_mut(&pack)
            && let Some(slice) = contents.get_mut(offset as usize..offset as usize + out.len())
        {
            slice.copy_from_slice(&out);
        }
    }
    fn create_renderbuffer(&mut self) -> u32 {
        let name = self.name();
        self.record(format!("create_renderbuffer() = {name}"));
        name
    }
    fn delete_renderbuffer(&mut self, renderbuffer: u32) {
        self.record(format!("delete_renderbuffer({renderbuffer})"));
    }
    fn bind_renderbuffer(&mut self, renderbuffer: u32) {
        self.record(format!("bind_renderbuffer({renderbuffer})"));
    }
    fn renderbuffer_storage(&mut self, internal_format: u32, width: u32, height: u32) {
        self.record(format!(
            "renderbuffer_storage({internal_format:#x}, {width}, {height})"
        ));
    }

    fn enable(&mut self, capability: u32) {
        self.record(format!("enable({capability:#x})"));
    }
    fn disable(&mut self, capability: u32) {
        self.record(format!("disable({capability:#x})"));
    }
    fn blend_equation_separate(&mut self, rgb: u32, alpha: u32) {
        self.record(format!("blend_equation_separate({rgb:#x}, {alpha:#x})"));
    }
    fn blend_func_separate(
        &mut self,
        source_rgb: u32,
        destination_rgb: u32,
        source_alpha: u32,
        destination_alpha: u32,
    ) {
        self.record(format!(
            "blend_func_separate({source_rgb:#x}, {destination_rgb:#x}, {source_alpha:#x}, {destination_alpha:#x})"
        ));
    }
    fn blend_color(&mut self, color: [f32; 4]) {
        self.record(format!("blend_color({color:?})"));
    }
    fn color_mask(&mut self, mask: [bool; 4]) {
        self.record(format!("color_mask({mask:?})"));
    }
    fn enable_indexed(&mut self, capability: u32, buffer: u32) {
        self.record(format!("enable_indexed({capability:#x}, {buffer})"));
    }
    fn disable_indexed(&mut self, capability: u32, buffer: u32) {
        self.record(format!("disable_indexed({capability:#x}, {buffer})"));
    }
    fn blend_equation_separate_indexed(&mut self, buffer: u32, rgb: u32, alpha: u32) {
        self.record(format!(
            "blend_equation_separate_indexed({buffer}, {rgb:#x}, {alpha:#x})"
        ));
    }
    fn blend_func_separate_indexed(
        &mut self,
        buffer: u32,
        source_rgb: u32,
        destination_rgb: u32,
        source_alpha: u32,
        destination_alpha: u32,
    ) {
        self.record(format!(
            "blend_func_separate_indexed({buffer}, {source_rgb:#x}, {destination_rgb:#x}, {source_alpha:#x}, {destination_alpha:#x})"
        ));
    }
    fn color_mask_indexed(&mut self, buffer: u32, mask: [bool; 4]) {
        self.record(format!("color_mask_indexed({buffer}, {mask:?})"));
    }
    fn depth_func(&mut self, function: u32) {
        self.record(format!("depth_func({function:#x})"));
    }
    fn depth_mask(&mut self, enabled: bool) {
        self.record(format!("depth_mask({enabled})"));
    }
    fn depth_range(&mut self, near: f32, far: f32) {
        self.record(format!("depth_range({near}, {far})"));
    }
    fn stencil_func_separate(&mut self, face: u32, function: u32, reference: i32, mask: u32) {
        self.record(format!(
            "stencil_func_separate({face:#x}, {function:#x}, {reference}, {mask:#x})"
        ));
    }
    fn stencil_op_separate(
        &mut self,
        face: u32,
        stencil_fail: u32,
        depth_fail: u32,
        depth_pass: u32,
    ) {
        self.record(format!(
            "stencil_op_separate({face:#x}, {stencil_fail:#x}, {depth_fail:#x}, {depth_pass:#x})"
        ));
    }
    fn stencil_mask_separate(&mut self, face: u32, mask: u32) {
        self.record(format!("stencil_mask_separate({face:#x}, {mask:#x})"));
    }
    fn cull_face(&mut self, mode: u32) {
        self.record(format!("cull_face({mode:#x})"));
    }
    fn front_face(&mut self, mode: u32) {
        self.record(format!("front_face({mode:#x})"));
    }
    fn polygon_offset(&mut self, factor: f32, units: f32) {
        self.record(format!("polygon_offset({factor}, {units})"));
    }
    fn line_width(&mut self, width: f32) {
        self.record(format!("line_width({width})"));
    }
    fn scissor(&mut self, x: i32, y: i32, width: i32, height: i32) {
        self.record(format!("scissor({x}, {y}, {width}, {height})"));
    }
    fn viewport(&mut self, x: i32, y: i32, width: i32, height: i32) {
        self.record(format!("viewport({x}, {y}, {width}, {height})"));
    }

    fn create_vertex_array(&mut self) -> u32 {
        let name = self.name();
        self.record(format!("create_vertex_array() = {name}"));
        name
    }
    fn delete_vertex_array(&mut self, vertex_array: u32) {
        self.record(format!("delete_vertex_array({vertex_array})"));
    }
    fn bind_vertex_array(&mut self, vertex_array: u32) {
        self.record(format!("bind_vertex_array({vertex_array})"));
    }
    fn enable_vertex_attrib_array(&mut self, index: u32) {
        self.record(format!("enable_vertex_attrib_array({index})"));
    }
    fn disable_vertex_attrib_array(&mut self, index: u32) {
        self.record(format!("disable_vertex_attrib_array({index})"));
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
        self.record(format!(
            "vertex_attrib_pointer({index}, {size}, {data_type:#x}, {normalized}, {stride}, {offset})"
        ));
    }
    fn vertex_attrib_i_pointer(
        &mut self,
        index: u32,
        size: u32,
        data_type: u32,
        stride: u32,
        offset: u32,
    ) {
        self.record(format!(
            "vertex_attrib_i_pointer({index}, {size}, {data_type:#x}, {stride}, {offset})"
        ));
    }
    fn vertex_attrib_divisor(&mut self, index: u32, divisor: u32) {
        self.record(format!("vertex_attrib_divisor({index}, {divisor})"));
    }
    fn vertex_attrib_4f(&mut self, index: u32, value: [f32; 4]) {
        self.record(format!("vertex_attrib_4f({index}, {value:?})"));
    }
    fn draw_arrays_instanced(&mut self, mode: u32, first: u32, count: u32, instances: u32) {
        self.record(format!(
            "draw_arrays_instanced({mode}, {first}, {count}, {instances})"
        ));
    }
    fn draw_elements_instanced(
        &mut self,
        mode: u32,
        count: u32,
        index_type: u32,
        offset: u32,
        instances: u32,
    ) {
        self.record(format!(
            "draw_elements_instanced({mode}, {count}, {index_type:#x}, {offset}, {instances})"
        ));
    }

    fn create_shader(&mut self, stage: u32) -> u32 {
        let name = self.name();
        self.record(format!("create_shader({stage:#x}) = {name}"));
        name
    }
    fn delete_shader(&mut self, shader: u32) {
        self.record(format!("delete_shader({shader})"));
    }
    fn shader_source(&mut self, shader: u32, source: &str) {
        self.shader_sources.push(String::from(source));
        self.record(format!("shader_source({shader})"));
    }
    fn compile_shader(&mut self, shader: u32) {
        self.record(format!("compile_shader({shader})"));
    }
    fn get_shader_compile_status(&mut self, _shader: u32) -> bool {
        let last = self.shader_sources.last().cloned().unwrap_or_default();
        !self
            .fail_compile
            .is_some_and(|marker| last.contains(marker))
    }
    fn get_shader_info_log(&mut self, _shader: u32) -> String {
        String::from("ERROR: 0:1: fake failure")
    }
    fn create_program(&mut self) -> u32 {
        let name = self.name();
        self.record(format!("create_program() = {name}"));
        name
    }
    fn delete_program(&mut self, program: u32) {
        self.record(format!("delete_program({program})"));
    }
    fn attach_shader(&mut self, program: u32, shader: u32) {
        self.record(format!("attach_shader({program}, {shader})"));
    }
    fn link_program(&mut self, program: u32) {
        self.record(format!("link_program({program})"));
    }
    fn get_program_link_status(&mut self, _program: u32) -> bool {
        true
    }
    fn get_program_info_log(&mut self, _program: u32) -> String {
        String::new()
    }
    fn use_program(&mut self, program: u32) {
        self.record(format!("use_program({program})"));
    }
    fn get_uniform_location(&mut self, _program: u32, name: &str) -> Option<u32> {
        let location = self.name();
        self.uniform_names.insert(location, String::from(name));
        Some(location)
    }
    fn get_uniform_block_index(&mut self, _program: u32, name: &str) -> Option<u32> {
        let index = self.name();
        self.uniform_names.insert(index, String::from(name));
        Some(index)
    }
    fn uniform_block_binding(&mut self, program: u32, block: u32, binding: u32) {
        self.record(format!(
            "uniform_block_binding({program}, {block}, {binding})"
        ));
    }
    fn uniform_1i(&mut self, location: u32, value: i32) {
        let name = self
            .uniform_names
            .get(&location)
            .cloned()
            .unwrap_or_default();
        self.record(format!("uniform_1i({name}, {value})"));
    }
    fn uniform_1f(&mut self, location: u32, value: f32) {
        let name = self
            .uniform_names
            .get(&location)
            .cloned()
            .unwrap_or_default();
        self.record(format!("uniform_1f({name}, {value})"));
    }
    fn uniform_4uiv(&mut self, location: u32, values: &[u32]) {
        let name = self
            .uniform_names
            .get(&location)
            .cloned()
            .unwrap_or_default();
        self.record(format!("uniform_4uiv({name}, {values:x?})"));
    }

    fn create_query(&mut self) -> u32 {
        let name = self.name();
        self.record(format!("create_query() = {name}"));
        name
    }
    fn delete_query(&mut self, query: u32) {
        self.record(format!("delete_query({query})"));
    }
    fn begin_query(&mut self, target: u32, query: u32) {
        self.record(format!("begin_query({target:#x}, {query})"));
    }
    fn end_query(&mut self, target: u32) {
        self.record(format!("end_query({target:#x})"));
    }
    fn query_counter(&mut self, query: u32) {
        self.record(format!("query_counter({query})"));
    }
    fn get_query_result_available(&mut self, _query: u32) -> bool {
        true
    }
    fn get_query_result(&mut self, _query: u32) -> u64 {
        self.query_result
    }
    fn fence_sync(&mut self) -> u32 {
        let name = self.name();
        self.record(format!("fence_sync() = {name}"));
        name
    }
    fn client_wait_sync(&mut self, sync: u32) -> SyncStatus {
        let waits = self.sync_waits.entry(sync).or_insert(0);
        *waits += 1;
        if *waits > self.sync_delay {
            SyncStatus::Signaled
        } else {
            SyncStatus::Pending
        }
    }
    fn delete_sync(&mut self, sync: u32) {
        self.record(format!("delete_sync({sync})"));
    }
}
