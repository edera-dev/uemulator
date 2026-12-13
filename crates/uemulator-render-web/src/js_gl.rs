//! `Gl` as JavaScript imports, one per method (`www/gl.js` implements them over WebGL2, or over
//! its null context under Node). Only numbers cross: names are `u32` (0 for none or failure),
//! `bool` is 0 or 1, a fixed array is its elements, a slice or `str` is a pointer and a length
//! into this module's memory, which the import reads before it returns. A string coming back
//! (an info log) is announced by its UTF-8 length and then copied in by `gl_take_string`.

use uemulator_virgl::gl::{Gl, SyncStatus};

#[link(wasm_import_module = "gl")]
unsafe extern "C" {
    fn gl_has_extension(name: *const u8, name_len: usize) -> i32;
    fn gl_get_integer(parameter: u32) -> i32;
    fn gl_get_error() -> u32;
    fn gl_flush();

    fn gl_create_texture() -> u32;
    fn gl_delete_texture(texture: u32);
    fn gl_active_texture(unit: u32);
    fn gl_bind_texture(target: u32, texture: u32);
    fn gl_tex_storage_2d(target: u32, levels: u32, internal_format: u32, width: u32, height: u32);
    fn gl_tex_storage_3d(
        target: u32,
        levels: u32,
        internal_format: u32,
        width: u32,
        height: u32,
        depth: u32,
    );
    fn gl_tex_sub_image_2d(
        target: u32,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: u32,
        data_type: u32,
        pixels: *const u8,
        pixels_len: usize,
    );
    fn gl_tex_sub_image_3d(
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
        pixels: *const u8,
        pixels_len: usize,
    );
    fn gl_tex_parameter_i(target: u32, parameter: u32, value: i32);
    fn gl_pixel_store_i(parameter: u32, value: i32);

    fn gl_create_sampler() -> u32;
    fn gl_delete_sampler(sampler: u32);
    fn gl_bind_sampler(unit: u32, sampler: u32);
    fn gl_sampler_parameter_i(sampler: u32, parameter: u32, value: i32);
    fn gl_sampler_parameter_f(sampler: u32, parameter: u32, value: f32);

    fn gl_create_buffer() -> u32;
    fn gl_delete_buffer(buffer: u32);
    fn gl_bind_buffer(target: u32, buffer: u32);
    fn gl_bind_buffer_range(target: u32, index: u32, buffer: u32, offset: u32, size: u32);
    fn gl_bind_buffer_base(target: u32, index: u32, buffer: u32);
    fn gl_buffer_data_size(target: u32, size: u32, usage: u32);
    fn gl_buffer_sub_data(target: u32, offset: u32, data: *const u8, data_len: usize);
    fn gl_copy_buffer_sub_data(
        read_target: u32,
        write_target: u32,
        read_offset: u32,
        write_offset: u32,
        size: u32,
    );
    fn gl_get_buffer_sub_data(target: u32, offset: u32, data: *mut u8, data_len: usize);

    fn gl_create_framebuffer() -> u32;
    fn gl_delete_framebuffer(framebuffer: u32);
    fn gl_bind_framebuffer(target: u32, framebuffer: u32);
    fn gl_framebuffer_texture_2d(
        target: u32,
        attachment: u32,
        texture_target: u32,
        texture: u32,
        level: u32,
    );
    fn gl_framebuffer_texture_layer(
        target: u32,
        attachment: u32,
        texture: u32,
        level: u32,
        layer: u32,
    );
    fn gl_framebuffer_renderbuffer(target: u32, attachment: u32, renderbuffer: u32);
    fn gl_check_framebuffer_status(target: u32) -> u32;
    fn gl_draw_buffers(buffers: *const u32, count: usize);
    fn gl_read_buffer(buffer: u32);
    fn gl_blit_framebuffer(
        source_x0: i32,
        source_y0: i32,
        source_x1: i32,
        source_y1: i32,
        destination_x0: i32,
        destination_y0: i32,
        destination_x1: i32,
        destination_y1: i32,
        mask: u32,
        filter: u32,
    );
    fn gl_clear_buffer_fv(buffer: u32, draw_buffer: u32, r: f32, g: f32, b: f32, a: f32);
    fn gl_clear_buffer_iv(buffer: u32, draw_buffer: u32, r: i32, g: i32, b: i32, a: i32);
    fn gl_clear_buffer_uiv(buffer: u32, draw_buffer: u32, r: u32, g: u32, b: u32, a: u32);
    fn gl_clear_buffer_fi(buffer: u32, draw_buffer: u32, depth: f32, stencil: i32);
    fn gl_read_pixels_to_pack_buffer(
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: u32,
        data_type: u32,
        offset: u32,
    );
    fn gl_create_renderbuffer() -> u32;
    fn gl_delete_renderbuffer(renderbuffer: u32);
    fn gl_bind_renderbuffer(renderbuffer: u32);
    fn gl_renderbuffer_storage(internal_format: u32, width: u32, height: u32);

    fn gl_enable(capability: u32);
    fn gl_disable(capability: u32);
    fn gl_blend_equation_separate(rgb: u32, alpha: u32);
    fn gl_blend_func_separate(
        source_rgb: u32,
        destination_rgb: u32,
        source_alpha: u32,
        destination_alpha: u32,
    );
    fn gl_blend_color(r: f32, g: f32, b: f32, a: f32);
    fn gl_color_mask(r: i32, g: i32, b: i32, a: i32);
    fn gl_enable_indexed(capability: u32, buffer: u32);
    fn gl_disable_indexed(capability: u32, buffer: u32);
    fn gl_blend_equation_separate_indexed(buffer: u32, rgb: u32, alpha: u32);
    fn gl_blend_func_separate_indexed(
        buffer: u32,
        source_rgb: u32,
        destination_rgb: u32,
        source_alpha: u32,
        destination_alpha: u32,
    );
    fn gl_color_mask_indexed(buffer: u32, r: i32, g: i32, b: i32, a: i32);
    fn gl_depth_func(function: u32);
    fn gl_depth_mask(enabled: i32);
    fn gl_depth_range(near: f32, far: f32);
    fn gl_stencil_func_separate(face: u32, function: u32, reference: i32, mask: u32);
    fn gl_stencil_op_separate(face: u32, stencil_fail: u32, depth_fail: u32, depth_pass: u32);
    fn gl_stencil_mask_separate(face: u32, mask: u32);
    fn gl_cull_face(mode: u32);
    fn gl_front_face(mode: u32);
    fn gl_polygon_offset(factor: f32, units: f32);
    fn gl_line_width(width: f32);
    fn gl_scissor(x: i32, y: i32, width: i32, height: i32);
    fn gl_viewport(x: i32, y: i32, width: i32, height: i32);

    fn gl_create_vertex_array() -> u32;
    fn gl_delete_vertex_array(vertex_array: u32);
    fn gl_bind_vertex_array(vertex_array: u32);
    fn gl_enable_vertex_attrib_array(index: u32);
    fn gl_disable_vertex_attrib_array(index: u32);
    fn gl_vertex_attrib_pointer(
        index: u32,
        size: u32,
        data_type: u32,
        normalized: i32,
        stride: u32,
        offset: u32,
    );
    fn gl_vertex_attrib_i_pointer(index: u32, size: u32, data_type: u32, stride: u32, offset: u32);
    fn gl_vertex_attrib_divisor(index: u32, divisor: u32);
    fn gl_vertex_attrib_4f(index: u32, x: f32, y: f32, z: f32, w: f32);
    fn gl_draw_arrays_instanced(mode: u32, first: u32, count: u32, instances: u32);
    fn gl_draw_elements_instanced(
        mode: u32,
        count: u32,
        index_type: u32,
        offset: u32,
        instances: u32,
    );

    fn gl_create_shader(stage: u32) -> u32;
    fn gl_delete_shader(shader: u32);
    fn gl_shader_source(shader: u32, source: *const u8, source_len: usize);
    fn gl_compile_shader(shader: u32);
    fn gl_get_shader_compile_status(shader: u32) -> i32;
    /// The log's length in UTF-8 bytes; `gl_take_string` copies it.
    fn gl_get_shader_info_log(shader: u32) -> usize;
    fn gl_create_program() -> u32;
    fn gl_delete_program(program: u32);
    fn gl_attach_shader(program: u32, shader: u32);
    fn gl_link_program(program: u32);
    fn gl_get_program_link_status(program: u32) -> i32;
    fn gl_get_program_info_log(program: u32) -> usize;
    fn gl_use_program(program: u32);
    /// 0 when the program has no such uniform.
    fn gl_get_uniform_location(program: u32, name: *const u8, name_len: usize) -> u32;
    /// GL's index; `INVALID_INDEX` (all ones) when there is no such block.
    fn gl_get_uniform_block_index(program: u32, name: *const u8, name_len: usize) -> u32;
    fn gl_uniform_block_binding(program: u32, block: u32, binding: u32);
    fn gl_uniform_1i(location: u32, value: i32);
    fn gl_uniform_1f(location: u32, value: f32);
    fn gl_uniform_4uiv(location: u32, values: *const u32, count: usize);

    fn gl_create_query() -> u32;
    fn gl_delete_query(query: u32);
    fn gl_begin_query(target: u32, query: u32);
    fn gl_end_query(target: u32);
    fn gl_query_counter(query: u32);
    fn gl_get_query_result_available(query: u32) -> i32;
    fn gl_get_query_result(query: u32) -> u64;
    fn gl_fence_sync() -> u32;
    /// `SYNC_SIGNALED`, `SYNC_PENDING` or `SYNC_FAILED`.
    fn gl_client_wait_sync(sync: u32) -> u32;
    fn gl_delete_sync(sync: u32);

    /// Copies the string the last `*_info_log` announced to `out`, which has room for it.
    fn gl_take_string(out: *mut u8);
}

/// `gl_client_wait_sync`'s answers (`www/gl.js` has the same numbers).
const SYNC_SIGNALED: u32 = 0;
const SYNC_PENDING: u32 = 1;

/// GL's `INVALID_INDEX`.
const INVALID_INDEX: u32 = u32::MAX;

/// The page's WebGL2 context, through `www/gl.js`. Holds nothing: the tables are in JavaScript.
pub struct JsGl;

fn flag(value: bool) -> i32 {
    i32::from(value)
}

fn take_string(len: usize) -> String {
    let mut bytes = vec![0u8; len];
    if len > 0 {
        unsafe { gl_take_string(bytes.as_mut_ptr()) };
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

impl Gl for JsGl {
    fn has_extension(&mut self, name: &str) -> bool {
        unsafe { gl_has_extension(name.as_ptr(), name.len()) != 0 }
    }
    fn get_integer(&mut self, parameter: u32) -> i32 {
        unsafe { gl_get_integer(parameter) }
    }
    fn get_error(&mut self) -> u32 {
        unsafe { gl_get_error() }
    }
    fn flush(&mut self) {
        unsafe { gl_flush() }
    }

    fn create_texture(&mut self) -> u32 {
        unsafe { gl_create_texture() }
    }
    fn delete_texture(&mut self, texture: u32) {
        unsafe { gl_delete_texture(texture) }
    }
    fn active_texture(&mut self, unit: u32) {
        unsafe { gl_active_texture(unit) }
    }
    fn bind_texture(&mut self, target: u32, texture: u32) {
        unsafe { gl_bind_texture(target, texture) }
    }
    fn tex_storage_2d(
        &mut self,
        target: u32,
        levels: u32,
        internal_format: u32,
        width: u32,
        height: u32,
    ) {
        unsafe { gl_tex_storage_2d(target, levels, internal_format, width, height) }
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
        unsafe { gl_tex_storage_3d(target, levels, internal_format, width, height, depth) }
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
            gl_tex_sub_image_2d(
                target,
                level,
                x,
                y,
                width,
                height,
                format,
                data_type,
                pixels.as_ptr(),
                pixels.len(),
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
            gl_tex_sub_image_3d(
                target,
                level,
                x,
                y,
                z,
                width,
                height,
                depth,
                format,
                data_type,
                pixels.as_ptr(),
                pixels.len(),
            )
        }
    }
    fn tex_parameter_i(&mut self, target: u32, parameter: u32, value: i32) {
        unsafe { gl_tex_parameter_i(target, parameter, value) }
    }
    fn pixel_store_i(&mut self, parameter: u32, value: i32) {
        unsafe { gl_pixel_store_i(parameter, value) }
    }

    fn create_sampler(&mut self) -> u32 {
        unsafe { gl_create_sampler() }
    }
    fn delete_sampler(&mut self, sampler: u32) {
        unsafe { gl_delete_sampler(sampler) }
    }
    fn bind_sampler(&mut self, unit: u32, sampler: u32) {
        unsafe { gl_bind_sampler(unit, sampler) }
    }
    fn sampler_parameter_i(&mut self, sampler: u32, parameter: u32, value: i32) {
        unsafe { gl_sampler_parameter_i(sampler, parameter, value) }
    }
    fn sampler_parameter_f(&mut self, sampler: u32, parameter: u32, value: f32) {
        unsafe { gl_sampler_parameter_f(sampler, parameter, value) }
    }

    fn create_buffer(&mut self) -> u32 {
        unsafe { gl_create_buffer() }
    }
    fn delete_buffer(&mut self, buffer: u32) {
        unsafe { gl_delete_buffer(buffer) }
    }
    fn bind_buffer(&mut self, target: u32, buffer: u32) {
        unsafe { gl_bind_buffer(target, buffer) }
    }
    fn bind_buffer_range(&mut self, target: u32, index: u32, buffer: u32, offset: u32, size: u32) {
        unsafe { gl_bind_buffer_range(target, index, buffer, offset, size) }
    }
    fn bind_buffer_base(&mut self, target: u32, index: u32, buffer: u32) {
        unsafe { gl_bind_buffer_base(target, index, buffer) }
    }
    fn buffer_data_size(&mut self, target: u32, size: u32, usage: u32) {
        unsafe { gl_buffer_data_size(target, size, usage) }
    }
    fn buffer_sub_data(&mut self, target: u32, offset: u32, data: &[u8]) {
        unsafe { gl_buffer_sub_data(target, offset, data.as_ptr(), data.len()) }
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
            gl_copy_buffer_sub_data(read_target, write_target, read_offset, write_offset, size)
        }
    }
    fn get_buffer_sub_data(&mut self, target: u32, offset: u32, data: &mut [u8]) {
        unsafe { gl_get_buffer_sub_data(target, offset, data.as_mut_ptr(), data.len()) }
    }

    fn create_framebuffer(&mut self) -> u32 {
        unsafe { gl_create_framebuffer() }
    }
    fn delete_framebuffer(&mut self, framebuffer: u32) {
        unsafe { gl_delete_framebuffer(framebuffer) }
    }
    fn bind_framebuffer(&mut self, target: u32, framebuffer: u32) {
        unsafe { gl_bind_framebuffer(target, framebuffer) }
    }
    fn framebuffer_texture_2d(
        &mut self,
        target: u32,
        attachment: u32,
        texture_target: u32,
        texture: u32,
        level: u32,
    ) {
        unsafe { gl_framebuffer_texture_2d(target, attachment, texture_target, texture, level) }
    }
    fn framebuffer_texture_layer(
        &mut self,
        target: u32,
        attachment: u32,
        texture: u32,
        level: u32,
        layer: u32,
    ) {
        unsafe { gl_framebuffer_texture_layer(target, attachment, texture, level, layer) }
    }
    fn framebuffer_renderbuffer(&mut self, target: u32, attachment: u32, renderbuffer: u32) {
        unsafe { gl_framebuffer_renderbuffer(target, attachment, renderbuffer) }
    }
    fn check_framebuffer_status(&mut self, target: u32) -> u32 {
        unsafe { gl_check_framebuffer_status(target) }
    }
    fn draw_buffers(&mut self, buffers: &[u32]) {
        unsafe { gl_draw_buffers(buffers.as_ptr(), buffers.len()) }
    }
    fn read_buffer(&mut self, buffer: u32) {
        unsafe { gl_read_buffer(buffer) }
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
        unsafe { gl_blit_framebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter) }
    }
    fn clear_buffer_fv(&mut self, buffer: u32, draw_buffer: u32, value: [f32; 4]) {
        let [r, g, b, a] = value;
        unsafe { gl_clear_buffer_fv(buffer, draw_buffer, r, g, b, a) }
    }
    fn clear_buffer_iv(&mut self, buffer: u32, draw_buffer: u32, value: [i32; 4]) {
        let [r, g, b, a] = value;
        unsafe { gl_clear_buffer_iv(buffer, draw_buffer, r, g, b, a) }
    }
    fn clear_buffer_uiv(&mut self, buffer: u32, draw_buffer: u32, value: [u32; 4]) {
        let [r, g, b, a] = value;
        unsafe { gl_clear_buffer_uiv(buffer, draw_buffer, r, g, b, a) }
    }
    fn clear_buffer_fi(&mut self, buffer: u32, draw_buffer: u32, depth: f32, stencil: i32) {
        unsafe { gl_clear_buffer_fi(buffer, draw_buffer, depth, stencil) }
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
        unsafe { gl_read_pixels_to_pack_buffer(x, y, width, height, format, data_type, offset) }
    }
    fn create_renderbuffer(&mut self) -> u32 {
        unsafe { gl_create_renderbuffer() }
    }
    fn delete_renderbuffer(&mut self, renderbuffer: u32) {
        unsafe { gl_delete_renderbuffer(renderbuffer) }
    }
    fn bind_renderbuffer(&mut self, renderbuffer: u32) {
        unsafe { gl_bind_renderbuffer(renderbuffer) }
    }
    fn renderbuffer_storage(&mut self, internal_format: u32, width: u32, height: u32) {
        unsafe { gl_renderbuffer_storage(internal_format, width, height) }
    }

    fn enable(&mut self, capability: u32) {
        unsafe { gl_enable(capability) }
    }
    fn disable(&mut self, capability: u32) {
        unsafe { gl_disable(capability) }
    }
    fn blend_equation_separate(&mut self, rgb: u32, alpha: u32) {
        unsafe { gl_blend_equation_separate(rgb, alpha) }
    }
    fn blend_func_separate(
        &mut self,
        source_rgb: u32,
        destination_rgb: u32,
        source_alpha: u32,
        destination_alpha: u32,
    ) {
        unsafe {
            gl_blend_func_separate(source_rgb, destination_rgb, source_alpha, destination_alpha)
        }
    }
    fn blend_color(&mut self, color: [f32; 4]) {
        let [r, g, b, a] = color;
        unsafe { gl_blend_color(r, g, b, a) }
    }
    fn color_mask(&mut self, mask: [bool; 4]) {
        let [r, g, b, a] = mask.map(flag);
        unsafe { gl_color_mask(r, g, b, a) }
    }
    fn enable_indexed(&mut self, capability: u32, buffer: u32) {
        unsafe { gl_enable_indexed(capability, buffer) }
    }
    fn disable_indexed(&mut self, capability: u32, buffer: u32) {
        unsafe { gl_disable_indexed(capability, buffer) }
    }
    fn blend_equation_separate_indexed(&mut self, buffer: u32, rgb: u32, alpha: u32) {
        unsafe { gl_blend_equation_separate_indexed(buffer, rgb, alpha) }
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
            gl_blend_func_separate_indexed(
                buffer,
                source_rgb,
                destination_rgb,
                source_alpha,
                destination_alpha,
            )
        }
    }
    fn color_mask_indexed(&mut self, buffer: u32, mask: [bool; 4]) {
        let [r, g, b, a] = mask.map(flag);
        unsafe { gl_color_mask_indexed(buffer, r, g, b, a) }
    }
    fn depth_func(&mut self, function: u32) {
        unsafe { gl_depth_func(function) }
    }
    fn depth_mask(&mut self, enabled: bool) {
        unsafe { gl_depth_mask(flag(enabled)) }
    }
    fn depth_range(&mut self, near: f32, far: f32) {
        unsafe { gl_depth_range(near, far) }
    }
    fn stencil_func_separate(&mut self, face: u32, function: u32, reference: i32, mask: u32) {
        unsafe { gl_stencil_func_separate(face, function, reference, mask) }
    }
    fn stencil_op_separate(
        &mut self,
        face: u32,
        stencil_fail: u32,
        depth_fail: u32,
        depth_pass: u32,
    ) {
        unsafe { gl_stencil_op_separate(face, stencil_fail, depth_fail, depth_pass) }
    }
    fn stencil_mask_separate(&mut self, face: u32, mask: u32) {
        unsafe { gl_stencil_mask_separate(face, mask) }
    }
    fn cull_face(&mut self, mode: u32) {
        unsafe { gl_cull_face(mode) }
    }
    fn front_face(&mut self, mode: u32) {
        unsafe { gl_front_face(mode) }
    }
    fn polygon_offset(&mut self, factor: f32, units: f32) {
        unsafe { gl_polygon_offset(factor, units) }
    }
    fn line_width(&mut self, width: f32) {
        unsafe { gl_line_width(width) }
    }
    fn scissor(&mut self, x: i32, y: i32, width: i32, height: i32) {
        unsafe { gl_scissor(x, y, width, height) }
    }
    fn viewport(&mut self, x: i32, y: i32, width: i32, height: i32) {
        unsafe { gl_viewport(x, y, width, height) }
    }

    fn create_vertex_array(&mut self) -> u32 {
        unsafe { gl_create_vertex_array() }
    }
    fn delete_vertex_array(&mut self, vertex_array: u32) {
        unsafe { gl_delete_vertex_array(vertex_array) }
    }
    fn bind_vertex_array(&mut self, vertex_array: u32) {
        unsafe { gl_bind_vertex_array(vertex_array) }
    }
    fn enable_vertex_attrib_array(&mut self, index: u32) {
        unsafe { gl_enable_vertex_attrib_array(index) }
    }
    fn disable_vertex_attrib_array(&mut self, index: u32) {
        unsafe { gl_disable_vertex_attrib_array(index) }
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
            gl_vertex_attrib_pointer(index, size, data_type, flag(normalized), stride, offset)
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
        unsafe { gl_vertex_attrib_i_pointer(index, size, data_type, stride, offset) }
    }
    fn vertex_attrib_divisor(&mut self, index: u32, divisor: u32) {
        unsafe { gl_vertex_attrib_divisor(index, divisor) }
    }
    fn vertex_attrib_4f(&mut self, index: u32, value: [f32; 4]) {
        let [x, y, z, w] = value;
        unsafe { gl_vertex_attrib_4f(index, x, y, z, w) }
    }
    fn draw_arrays_instanced(&mut self, mode: u32, first: u32, count: u32, instances: u32) {
        unsafe { gl_draw_arrays_instanced(mode, first, count, instances) }
    }
    fn draw_elements_instanced(
        &mut self,
        mode: u32,
        count: u32,
        index_type: u32,
        offset: u32,
        instances: u32,
    ) {
        unsafe { gl_draw_elements_instanced(mode, count, index_type, offset, instances) }
    }

    fn create_shader(&mut self, stage: u32) -> u32 {
        unsafe { gl_create_shader(stage) }
    }
    fn delete_shader(&mut self, shader: u32) {
        unsafe { gl_delete_shader(shader) }
    }
    fn shader_source(&mut self, shader: u32, source: &str) {
        unsafe { gl_shader_source(shader, source.as_ptr(), source.len()) }
    }
    fn compile_shader(&mut self, shader: u32) {
        unsafe { gl_compile_shader(shader) }
    }
    fn get_shader_compile_status(&mut self, shader: u32) -> bool {
        unsafe { gl_get_shader_compile_status(shader) != 0 }
    }
    fn get_shader_info_log(&mut self, shader: u32) -> String {
        take_string(unsafe { gl_get_shader_info_log(shader) })
    }
    fn create_program(&mut self) -> u32 {
        unsafe { gl_create_program() }
    }
    fn delete_program(&mut self, program: u32) {
        unsafe { gl_delete_program(program) }
    }
    fn attach_shader(&mut self, program: u32, shader: u32) {
        unsafe { gl_attach_shader(program, shader) }
    }
    fn link_program(&mut self, program: u32) {
        unsafe { gl_link_program(program) }
    }
    fn get_program_link_status(&mut self, program: u32) -> bool {
        unsafe { gl_get_program_link_status(program) != 0 }
    }
    fn get_program_info_log(&mut self, program: u32) -> String {
        take_string(unsafe { gl_get_program_info_log(program) })
    }
    fn use_program(&mut self, program: u32) {
        unsafe { gl_use_program(program) }
    }
    fn get_uniform_location(&mut self, program: u32, name: &str) -> Option<u32> {
        let location = unsafe { gl_get_uniform_location(program, name.as_ptr(), name.len()) };
        (location != 0).then_some(location)
    }
    fn get_uniform_block_index(&mut self, program: u32, name: &str) -> Option<u32> {
        let index = unsafe { gl_get_uniform_block_index(program, name.as_ptr(), name.len()) };
        (index != INVALID_INDEX).then_some(index)
    }
    fn uniform_block_binding(&mut self, program: u32, block: u32, binding: u32) {
        unsafe { gl_uniform_block_binding(program, block, binding) }
    }
    fn uniform_1i(&mut self, location: u32, value: i32) {
        unsafe { gl_uniform_1i(location, value) }
    }
    fn uniform_1f(&mut self, location: u32, value: f32) {
        unsafe { gl_uniform_1f(location, value) }
    }
    fn uniform_4uiv(&mut self, location: u32, values: &[u32]) {
        unsafe { gl_uniform_4uiv(location, values.as_ptr(), values.len()) }
    }

    fn create_query(&mut self) -> u32 {
        unsafe { gl_create_query() }
    }
    fn delete_query(&mut self, query: u32) {
        unsafe { gl_delete_query(query) }
    }
    fn begin_query(&mut self, target: u32, query: u32) {
        unsafe { gl_begin_query(target, query) }
    }
    fn end_query(&mut self, target: u32) {
        unsafe { gl_end_query(target) }
    }
    fn query_counter(&mut self, query: u32) {
        unsafe { gl_query_counter(query) }
    }
    fn get_query_result_available(&mut self, query: u32) -> bool {
        unsafe { gl_get_query_result_available(query) != 0 }
    }
    fn get_query_result(&mut self, query: u32) -> u64 {
        unsafe { gl_get_query_result(query) }
    }
    fn fence_sync(&mut self) -> u32 {
        unsafe { gl_fence_sync() }
    }
    fn client_wait_sync(&mut self, sync: u32) -> SyncStatus {
        match unsafe { gl_client_wait_sync(sync) } {
            SYNC_SIGNALED => SyncStatus::Signaled,
            SYNC_PENDING => SyncStatus::Pending,
            _ => SyncStatus::Failed,
        }
    }
    fn delete_sync(&mut self, sync: u32) {
        unsafe { gl_delete_sync(sync) }
    }
}
