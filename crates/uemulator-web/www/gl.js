// The `gl` imports of the render module (crates/uemulator-render-web, js_gl.rs): uemulator-virgl's
// `Gl` trait over a WebGL2 context, one function per method. Objects cross as u32 names into one
// table (0 is "none", and what a failed create returns); enums pass through, as the Rust side
// uses GL's own numbers; slices arrive as a pointer and a length into the module's memory, read
// before the import returns. A string going back (an info log) is announced by its UTF-8 length
// and then copied in by gl_take_string.
//
// createNullContext() is a stand-in WebGL2 context that draws nothing, hands out objects and says
// every compile, link, framebuffer and fence succeeded: hack/wasm/boot.mjs runs the renderer on it
// under Node, which has no WebGL, so fences and reads still complete.

// The WebGL2 enums this file needs itself (the rest arrive as numbers from Rust).
const RENDERBUFFER = 0x8d41;
const COMPILE_STATUS = 0x8b81;
const LINK_STATUS = 0x8b82;
const SYNC_GPU_COMMANDS_COMPLETE = 0x9117;
const ALREADY_SIGNALED = 0x911a;
const TIMEOUT_EXPIRED = 0x911b;
const CONDITION_SATISFIED = 0x911c;
const QUERY_RESULT = 0x8866;
const QUERY_RESULT_AVAILABLE = 0x8867;
const FRAMEBUFFER_COMPLETE = 0x8cd5;
const NO_ERROR = 0;
// gl_client_wait_sync's answers (js_gl.rs's SYNC_*).
const SYNC_SIGNALED = 0;
const SYNC_PENDING = 1;
const SYNC_FAILED = 2;

// The typed array texSubImage* wants for a pixel type: WebGL refuses a Uint8Array for anything
// but byte types. FLOAT_32_UNSIGNED_INT_24_8_REV cannot be uploaded at all (null).
const PIXEL_ARRAYS = new Map([
  [0x1400, Int8Array], // BYTE
  [0x1401, Uint8Array], // UNSIGNED_BYTE
  [0x1402, Int16Array], // SHORT
  [0x1403, Uint16Array], // UNSIGNED_SHORT
  [0x8363, Uint16Array], // UNSIGNED_SHORT_5_6_5
  [0x8033, Uint16Array], // UNSIGNED_SHORT_4_4_4_4
  [0x8034, Uint16Array], // UNSIGNED_SHORT_5_5_5_1
  [0x140b, Uint16Array], // HALF_FLOAT
  [0x1404, Int32Array], // INT
  [0x1405, Uint32Array], // UNSIGNED_INT
  [0x8368, Uint32Array], // UNSIGNED_INT_2_10_10_10_REV
  [0x84fa, Uint32Array], // UNSIGNED_INT_24_8
  [0x8c3b, Uint32Array], // UNSIGNED_INT_10F_11F_11F_REV
  [0x8c3e, Uint32Array], // UNSIGNED_INT_5_9_9_9_REV
  [0x1406, Float32Array], // FLOAT
]);

const decoder = new TextDecoder();
const encoder = new TextEncoder();

// How many failures of one import checkErrors' caller should log before it goes quiet.
export const ERRORS_LOGGED_PER_CALL = 5;

// The imports for `gl` (a WebGL2RenderingContext or createNullContext()). `memory()` returns the
// module's WebAssembly.Memory, which exists only once the module is instantiated with these.
// Returns { imports, object(name), forget() }: `object` is the WebGL object behind a name (for
// the blit render.js does), `forget` drops every name after webglcontextlost.
// With `checkErrors(name, args, error)`, every import asks getError after its call and reports a
// failure there: for finding the call a renderer bug makes WebGL refuse, as WebGL itself only
// logs to a worker's console, which the page does not show.
export function createGlBinding(gl, memory, checkErrors = null) {
  // Name -> WebGL object; freed names are reused, so the table stays as small as what is alive.
  let objects = [null];
  let free = [];
  // Program name -> the uniform location names handed out for it, freed with the program.
  let locations = new Map();
  const extensions = {};
  let pendingString = new Uint8Array(0);
  let byteView = new Uint8Array(0);

  const bytes = () => {
    // A grown memory detaches the old buffer.
    if (byteView.buffer !== memory().buffer) byteView = new Uint8Array(memory().buffer);
    return byteView;
  };
  const string = (ptr, len) => decoder.decode(bytes().subarray(ptr, ptr + len));
  const add = (object) => {
    if (object === null || object === undefined) return 0;
    const name = free.length ? free.pop() : objects.length;
    objects[name] = object;
    return name;
  };
  const get = (name) => (name ? objects[name] ?? null : null);
  const remove = (name) => {
    if (!name || objects[name] === undefined || objects[name] === null) return null;
    const object = objects[name];
    objects[name] = null;
    free.push(name);
    return object;
  };
  const deleter = (method) => (name) => {
    const object = remove(name);
    if (object) gl[method](object);
  };
  const announce = (text) => {
    pendingString = encoder.encode(text ?? "");
    return pendingString.length;
  };
  const pixels = (type, ptr, len) => {
    const ArrayType = PIXEL_ARRAYS.get(type);
    if (!ArrayType) return null;
    const size = ArrayType.BYTES_PER_ELEMENT;
    // A view must start at a multiple of its element size; Rust's &[u8] need not.
    if (ptr % size) return new ArrayType(bytes().slice(ptr, ptr + len).buffer, 0, Math.floor(len / size));
    return new ArrayType(memory().buffer, ptr, Math.floor(len / size));
  };

  const imports = {
    gl_has_extension(ptr, len) {
      const name = string(ptr, len);
      if (!(name in extensions)) extensions[name] = gl.getExtension(name);
      return extensions[name] ? 1 : 0;
    },
    gl_get_integer: (parameter) => Number(gl.getParameter(parameter)) | 0,
    gl_get_error: () => gl.getError(),
    gl_flush: () => gl.flush(),

    gl_create_texture: () => add(gl.createTexture()),
    gl_delete_texture: deleter("deleteTexture"),
    gl_active_texture: (unit) => gl.activeTexture(unit),
    gl_bind_texture: (target, texture) => gl.bindTexture(target, get(texture)),
    gl_tex_storage_2d: (target, levels, format, width, height) => gl.texStorage2D(target, levels, format, width, height),
    gl_tex_storage_3d: (target, levels, format, width, height, depth) =>
      gl.texStorage3D(target, levels, format, width, height, depth),
    gl_tex_sub_image_2d(target, level, x, y, width, height, format, type, ptr, len) {
      gl.texSubImage2D(target, level, x, y, width, height, format, type, pixels(type, ptr, len));
    },
    gl_tex_sub_image_3d(target, level, x, y, z, width, height, depth, format, type, ptr, len) {
      gl.texSubImage3D(target, level, x, y, z, width, height, depth, format, type, pixels(type, ptr, len));
    },
    gl_tex_parameter_i: (target, parameter, value) => gl.texParameteri(target, parameter, value),
    gl_pixel_store_i: (parameter, value) => gl.pixelStorei(parameter, value),

    gl_create_sampler: () => add(gl.createSampler()),
    gl_delete_sampler: deleter("deleteSampler"),
    gl_bind_sampler: (unit, sampler) => gl.bindSampler(unit, get(sampler)),
    gl_sampler_parameter_i: (sampler, parameter, value) => gl.samplerParameteri(get(sampler), parameter, value),
    gl_sampler_parameter_f: (sampler, parameter, value) => gl.samplerParameterf(get(sampler), parameter, value),

    gl_create_buffer: () => add(gl.createBuffer()),
    gl_delete_buffer: deleter("deleteBuffer"),
    gl_bind_buffer: (target, buffer) => gl.bindBuffer(target, get(buffer)),
    gl_bind_buffer_range: (target, index, buffer, offset, size) => gl.bindBufferRange(target, index, get(buffer), offset, size),
    gl_bind_buffer_base: (target, index, buffer) => gl.bindBufferBase(target, index, get(buffer)),
    gl_buffer_data_size: (target, size, usage) => gl.bufferData(target, size, usage),
    gl_buffer_sub_data: (target, offset, ptr, len) => gl.bufferSubData(target, offset, bytes(), ptr, len),
    gl_copy_buffer_sub_data: (readTarget, writeTarget, readOffset, writeOffset, size) =>
      gl.copyBufferSubData(readTarget, writeTarget, readOffset, writeOffset, size),
    gl_get_buffer_sub_data: (target, offset, ptr, len) => gl.getBufferSubData(target, offset, bytes(), ptr, len),

    gl_create_framebuffer: () => add(gl.createFramebuffer()),
    gl_delete_framebuffer: deleter("deleteFramebuffer"),
    gl_bind_framebuffer: (target, framebuffer) => gl.bindFramebuffer(target, get(framebuffer)),
    gl_framebuffer_texture_2d: (target, attachment, textureTarget, texture, level) =>
      gl.framebufferTexture2D(target, attachment, textureTarget, get(texture), level),
    gl_framebuffer_texture_layer: (target, attachment, texture, level, layer) =>
      gl.framebufferTextureLayer(target, attachment, get(texture), level, layer),
    gl_framebuffer_renderbuffer: (target, attachment, renderbuffer) =>
      gl.framebufferRenderbuffer(target, attachment, RENDERBUFFER, get(renderbuffer)),
    gl_check_framebuffer_status: (target) => gl.checkFramebufferStatus(target),
    gl_draw_buffers: (ptr, count) => gl.drawBuffers(Array.from(new Uint32Array(memory().buffer, ptr, count))),
    gl_read_buffer: (buffer) => gl.readBuffer(buffer),
    gl_blit_framebuffer: (sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter) =>
      gl.blitFramebuffer(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter),
    gl_clear_buffer_fv: (buffer, drawBuffer, r, g, b, a) => gl.clearBufferfv(buffer, drawBuffer, [r, g, b, a]),
    gl_clear_buffer_iv: (buffer, drawBuffer, r, g, b, a) => gl.clearBufferiv(buffer, drawBuffer, [r, g, b, a]),
    gl_clear_buffer_uiv: (buffer, drawBuffer, r, g, b, a) =>
      gl.clearBufferuiv(buffer, drawBuffer, [r >>> 0, g >>> 0, b >>> 0, a >>> 0]),
    gl_clear_buffer_fi: (buffer, drawBuffer, depth, stencil) => gl.clearBufferfi(buffer, drawBuffer, depth, stencil),
    gl_read_pixels_to_pack_buffer: (x, y, width, height, format, type, offset) =>
      gl.readPixels(x, y, width, height, format, type, offset),
    gl_create_renderbuffer: () => add(gl.createRenderbuffer()),
    gl_delete_renderbuffer: deleter("deleteRenderbuffer"),
    gl_bind_renderbuffer: (renderbuffer) => gl.bindRenderbuffer(RENDERBUFFER, get(renderbuffer)),
    gl_renderbuffer_storage: (format, width, height) => gl.renderbufferStorage(RENDERBUFFER, format, width, height),

    gl_enable: (capability) => gl.enable(capability),
    gl_disable: (capability) => gl.disable(capability),
    gl_blend_equation_separate: (rgb, alpha) => gl.blendEquationSeparate(rgb, alpha),
    gl_blend_func_separate: (sourceRgb, destinationRgb, sourceAlpha, destinationAlpha) =>
      gl.blendFuncSeparate(sourceRgb, destinationRgb, sourceAlpha, destinationAlpha),
    gl_blend_color: (r, g, b, a) => gl.blendColor(r, g, b, a),
    gl_color_mask: (r, g, b, a) => gl.colorMask(!!r, !!g, !!b, !!a),
    // OES_draw_buffers_indexed: Rust calls these only after gl_has_extension said yes.
    gl_enable_indexed: (capability, buffer) => extensions.OES_draw_buffers_indexed?.enableiOES(capability, buffer),
    gl_disable_indexed: (capability, buffer) => extensions.OES_draw_buffers_indexed?.disableiOES(capability, buffer),
    gl_blend_equation_separate_indexed: (buffer, rgb, alpha) =>
      extensions.OES_draw_buffers_indexed?.blendEquationSeparateiOES(buffer, rgb, alpha),
    gl_blend_func_separate_indexed: (buffer, sourceRgb, destinationRgb, sourceAlpha, destinationAlpha) =>
      extensions.OES_draw_buffers_indexed?.blendFuncSeparateiOES(buffer, sourceRgb, destinationRgb, sourceAlpha, destinationAlpha),
    gl_color_mask_indexed: (buffer, r, g, b, a) =>
      extensions.OES_draw_buffers_indexed?.colorMaskiOES(buffer, !!r, !!g, !!b, !!a),
    gl_depth_func: (func) => gl.depthFunc(func),
    gl_depth_mask: (enabled) => gl.depthMask(!!enabled),
    gl_depth_range: (near, far) => gl.depthRange(near, far),
    gl_stencil_func_separate: (face, func, reference, mask) => gl.stencilFuncSeparate(face, func, reference, mask >>> 0),
    gl_stencil_op_separate: (face, fail, depthFail, depthPass) => gl.stencilOpSeparate(face, fail, depthFail, depthPass),
    gl_stencil_mask_separate: (face, mask) => gl.stencilMaskSeparate(face, mask >>> 0),
    gl_cull_face: (mode) => gl.cullFace(mode),
    gl_front_face: (mode) => gl.frontFace(mode),
    gl_polygon_offset: (factor, units) => gl.polygonOffset(factor, units),
    gl_line_width: (width) => gl.lineWidth(width),
    gl_scissor: (x, y, width, height) => gl.scissor(x, y, width, height),
    gl_viewport: (x, y, width, height) => gl.viewport(x, y, width, height),

    gl_create_vertex_array: () => add(gl.createVertexArray()),
    gl_delete_vertex_array: deleter("deleteVertexArray"),
    gl_bind_vertex_array: (vertexArray) => gl.bindVertexArray(get(vertexArray)),
    gl_enable_vertex_attrib_array: (index) => gl.enableVertexAttribArray(index),
    gl_disable_vertex_attrib_array: (index) => gl.disableVertexAttribArray(index),
    gl_vertex_attrib_pointer: (index, size, type, normalized, stride, offset) =>
      gl.vertexAttribPointer(index, size, type, !!normalized, stride, offset),
    gl_vertex_attrib_i_pointer: (index, size, type, stride, offset) => gl.vertexAttribIPointer(index, size, type, stride, offset),
    gl_vertex_attrib_divisor: (index, divisor) => gl.vertexAttribDivisor(index, divisor),
    gl_vertex_attrib_4f: (index, x, y, z, w) => gl.vertexAttrib4f(index, x, y, z, w),
    gl_draw_arrays_instanced: (mode, first, count, instances) => gl.drawArraysInstanced(mode, first, count, instances),
    gl_draw_elements_instanced: (mode, count, type, offset, instances) =>
      gl.drawElementsInstanced(mode, count, type, offset, instances),

    gl_create_shader: (stage) => add(gl.createShader(stage)),
    gl_delete_shader: deleter("deleteShader"),
    gl_shader_source: (shader, ptr, len) => gl.shaderSource(get(shader), string(ptr, len)),
    gl_compile_shader: (shader) => gl.compileShader(get(shader)),
    gl_get_shader_compile_status: (shader) => (gl.getShaderParameter(get(shader), COMPILE_STATUS) ? 1 : 0),
    gl_get_shader_info_log: (shader) => announce(gl.getShaderInfoLog(get(shader))),
    gl_create_program: () => add(gl.createProgram()),
    gl_delete_program(program) {
      for (const location of locations.get(program) ?? []) remove(location);
      locations.delete(program);
      const object = remove(program);
      if (object) gl.deleteProgram(object);
    },
    gl_attach_shader: (program, shader) => gl.attachShader(get(program), get(shader)),
    gl_link_program: (program) => gl.linkProgram(get(program)),
    gl_get_program_link_status: (program) => (gl.getProgramParameter(get(program), LINK_STATUS) ? 1 : 0),
    gl_get_program_info_log: (program) => announce(gl.getProgramInfoLog(get(program))),
    gl_use_program: (program) => gl.useProgram(get(program)),
    gl_get_uniform_location(program, ptr, len) {
      const name = add(gl.getUniformLocation(get(program), string(ptr, len)));
      if (name) {
        if (!locations.has(program)) locations.set(program, []);
        locations.get(program).push(name);
      }
      return name;
    },
    // INVALID_INDEX is all ones, which is what Rust checks for.
    gl_get_uniform_block_index: (program, ptr, len) => gl.getUniformBlockIndex(get(program), string(ptr, len)) >>> 0,
    gl_uniform_block_binding: (program, block, binding) => gl.uniformBlockBinding(get(program), block, binding),
    gl_uniform_1i: (location, value) => gl.uniform1i(get(location), value),
    gl_uniform_1f: (location, value) => gl.uniform1f(get(location), value),
    gl_uniform_4uiv: (location, ptr, count) => gl.uniform4uiv(get(location), new Uint32Array(memory().buffer, ptr, count)),

    gl_create_query: () => add(gl.createQuery()),
    gl_delete_query: deleter("deleteQuery"),
    gl_begin_query: (target, query) => gl.beginQuery(target, get(query)),
    gl_end_query: (target) => gl.endQuery(target),
    gl_query_counter(query) {
      const timer = extensions.EXT_disjoint_timer_query_webgl2;
      timer?.queryCounterEXT(get(query), timer.TIMESTAMP_EXT);
    },
    gl_get_query_result_available: (query) => (gl.getQueryParameter(get(query), QUERY_RESULT_AVAILABLE) ? 1 : 0),
    gl_get_query_result(query) {
      const result = gl.getQueryParameter(get(query), QUERY_RESULT);
      return BigInt(typeof result === "boolean" ? Number(result) : Math.max(0, Math.trunc(Number(result) || 0)));
    },
    gl_fence_sync: () => add(gl.fenceSync(SYNC_GPU_COMMANDS_COMPLETE, 0)),
    gl_client_wait_sync(sync) {
      const object = get(sync);
      if (!object) return SYNC_FAILED;
      const status = gl.clientWaitSync(object, 0, 0);
      if (status === ALREADY_SIGNALED || status === CONDITION_SATISFIED) return SYNC_SIGNALED;
      return status === TIMEOUT_EXPIRED ? SYNC_PENDING : SYNC_FAILED;
    },
    gl_delete_sync: deleter("deleteSync"),

    gl_take_string(ptr) {
      bytes().set(pendingString, ptr);
      pendingString = new Uint8Array(0);
    },
  };

  if (checkErrors) {
    for (const [name, call] of Object.entries(imports)) {
      if (name === "gl_get_error") continue;
      imports[name] = (...args) => {
        const result = call(...args);
        const error = gl.getError();
        if (error !== NO_ERROR) checkErrors(name, args, error);
        return result;
      };
    }
  }

  return {
    imports,
    object: get,
    // webglcontextlost: every object is gone and the renderer forgets their names without
    // deleting them (Renderer::lose_context).
    forget() {
      objects = [null];
      free = [];
      locations = new Map();
      for (const name of Object.keys(extensions)) delete extensions[name];
    },
  };
}

// The extensions the null context claims: what desktop Chromium's WebGL2 offers, so a guest
// under Node takes the same paths (and reports the same GL version) as on the page.
const NULL_EXTENSIONS = new Set(["EXT_color_buffer_float", "OES_draw_buffers_indexed", "OES_texture_float_linear"]);

// A WebGL2 context that draws nothing (see the top of this file). getParameter answers 0, and
// the renderer takes GLES 3.0's minimums for a limit it cannot read.
export function createNullContext() {
  const nothing = () => undefined;
  const object = () => ({});
  const answers = {
    getExtension: (name) => (NULL_EXTENSIONS.has(name) ? new Proxy({}, { get: () => nothing }) : null),
    getParameter: () => 0,
    getError: () => NO_ERROR,
    isContextLost: () => false,
    checkFramebufferStatus: () => FRAMEBUFFER_COMPLETE,
    getShaderParameter: () => true,
    getProgramParameter: () => true,
    getShaderInfoLog: () => "",
    getProgramInfoLog: () => "",
    getUniformLocation: object,
    getUniformBlockIndex: () => 0,
    getQueryParameter: (query, parameter) => (parameter === QUERY_RESULT_AVAILABLE ? true : 0),
    clientWaitSync: () => ALREADY_SIGNALED,
    fenceSync: object,
  };
  return new Proxy(answers, {
    get(target, name) {
      if (name in target) return target[name];
      if (typeof name === "string" && name.startsWith("create")) return object;
      return nothing;
    },
  });
}
