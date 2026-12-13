//! Contexts and sub-contexts: the guest's Gallium state, kept as the decoder hands it over and
//! turned into GL only when a draw, clear or blit needs it (`draw.rs`).
//!
//! A virtio-gpu context is one DRM file in the guest; its sub-contexts are Mesa's Gallium
//! contexts within it (Mesa numbers its own from 1 and sets one at the head of every command
//! buffer). Sub-context 0 always exists. Object handles are one table per sub-context, shared
//! by every object type; resource ids are context-wide. Everything a sub-context binds is kept
//! as handles and ids and looked up at use, so destroying an object or resource that is still
//! bound leaves a dangling handle that simply finds nothing, as in virglrenderer.

use super::Renderer;
use super::program::{Program, ShaderObject};
use super::query::QueryObject;
use crate::decode::{
    Blend, Command, DecodeError, Decoder, DepthStencilAlpha, Object, Rasterizer, SamplerState,
    SamplerView, ShaderAssembler, Surface, VertexBuffer, VertexElement, Viewport,
};
use crate::gl::{Gl, constants as gl};
use crate::protocol::{MAX_CONSTANT_BUFFERS, ObjectType, ShaderType};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

/// The two stages GLES has, as indices into per-stage state.
pub(crate) const VERTEX: usize = 0;
pub(crate) const FRAGMENT: usize = 1;
pub(crate) const STAGES: usize = 2;

pub(crate) fn stage_index(shader_type: ShaderType) -> Option<usize> {
    match shader_type {
        ShaderType::Vertex => Some(VERTEX),
        ShaderType::Fragment => Some(FRAGMENT),
        _ => None,
    }
}

/// A sampler state with the GL sampler object made from it. `nearest` is a second one with
/// nearest filtering, for integer textures, which GLES calls incomplete with linear filters.
pub(crate) struct SamplerObject {
    pub state: SamplerState,
    pub sampler: u32,
    pub nearest: u32,
}

pub(crate) enum StateObject {
    Blend(Blend),
    Rasterizer(Rasterizer),
    DepthStencilAlpha(DepthStencilAlpha),
    Shader(ShaderObject),
    VertexElements(Vec<VertexElement>),
    SamplerView(SamplerView),
    SamplerState(SamplerObject),
    Surface(Surface),
    Query(QueryObject),
    StreamoutTarget,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct UniformBinding {
    pub resource: u32,
    pub offset: u32,
    pub length: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct IndexBuffer {
    pub resource: u32,
    pub index_size: u32,
    pub offset: u32,
}

pub(crate) struct SubContext {
    pub objects: BTreeMap<u32, StateObject>,
    pub assembler: ShaderAssembler,
    pub blend: u32,
    pub rasterizer: u32,
    pub depth_stencil_alpha: u32,
    pub vertex_elements: u32,
    /// Shader handles bound per stage; stages GLES lacks are kept so a draw can refuse them.
    pub shaders: [u32; crate::protocol::SHADER_TYPE_COUNT],
    pub color_surfaces: Vec<u32>,
    pub depth_stencil_surface: u32,
    pub viewport: Viewport,
    pub scissor: crate::decode::Scissor,
    pub vertex_buffers: Vec<VertexBuffer>,
    pub index_buffer: Option<IndexBuffer>,
    pub constants: [Vec<u32>; STAGES],
    pub uniform_buffers: [[Option<UniformBinding>; MAX_CONSTANT_BUFFERS]; STAGES],
    pub sampler_views: [Vec<u32>; STAGES],
    pub sampler_states: [Vec<u32>; STAGES],
    pub blend_color: [f32; 4],
    pub stencil_reference: [u8; 2],
    /// Query handle and the condition that skips rendering.
    pub render_condition: Option<(u32, bool)>,
    /// The vertex array object draws of this sub-context use.
    pub vertex_array: u32,
    /// Attribute arrays enabled in it, a bit each.
    pub enabled_attributes: u32,
    /// Linked programs, by the shader objects' serials.
    pub programs: Vec<Program>,
}

impl SubContext {
    fn new() -> SubContext {
        SubContext {
            objects: BTreeMap::new(),
            assembler: ShaderAssembler::new(),
            blend: 0,
            rasterizer: 0,
            depth_stencil_alpha: 0,
            vertex_elements: 0,
            shaders: [0; crate::protocol::SHADER_TYPE_COUNT],
            color_surfaces: Vec::new(),
            depth_stencil_surface: 0,
            viewport: Viewport::default(),
            scissor: crate::decode::Scissor::default(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            constants: [Vec::new(), Vec::new()],
            uniform_buffers: [[None; MAX_CONSTANT_BUFFERS]; STAGES],
            sampler_views: [Vec::new(), Vec::new()],
            sampler_states: [Vec::new(), Vec::new()],
            blend_color: [0.0; 4],
            stencil_reference: [0; 2],
            render_condition: None,
            vertex_array: 0,
            enabled_attributes: 0,
            programs: Vec::new(),
        }
    }
}

pub(crate) struct Context {
    pub attached: BTreeSet<u32>,
    pub sub_contexts: BTreeMap<u32, SubContext>,
    pub current: u32,
}

/// Sub-contexts one context may create: Mesa makes one per Gallium context, so a handful; the
/// bound keeps a hostile guest from making GL objects without end.
const MAX_SUB_CONTEXTS: usize = 1024;

/// Slots `SET_*` commands may address per stage. Gallium allows more, but a GLES host never has
/// more texture units than this.
const MAX_SLOTS: usize = crate::tgsi::MAX_SAMPLER_VIEWS;

impl Context {
    pub fn new() -> Context {
        let mut sub_contexts = BTreeMap::new();
        sub_contexts.insert(0, SubContext::new());
        Context {
            attached: BTreeSet::new(),
            sub_contexts,
            current: 0,
        }
    }

    pub fn destroy<G: Gl>(&mut self, renderer: &mut Renderer<G>) {
        let ids: Vec<u32> = self.sub_contexts.keys().copied().collect();
        for id in ids {
            if let Some(sub) = self.sub_contexts.remove(&id) {
                destroy_sub_context(renderer, sub);
            }
        }
    }

    pub fn forget_gl(&mut self) {
        for sub in self.sub_contexts.values_mut() {
            sub.vertex_array = 0;
            sub.enabled_attributes = 0;
            sub.programs.clear();
            for object in sub.objects.values_mut() {
                match object {
                    StateObject::SamplerState(sampler) => {
                        sampler.sampler = 0;
                        sampler.nearest = 0;
                    }
                    StateObject::Query(query) => query.forget_gl(),
                    _ => {}
                }
            }
        }
    }

    /// Runs one `SUBMIT_3D` stream. Like virglrenderer (`vrend_decode_ctx_submit_cmd`), the
    /// first command that fails to decode ends the submit; what came before it stands.
    pub fn execute<G: Gl>(&mut self, renderer: &mut Renderer<G>, stream: &[u8]) {
        for command in Decoder::new(stream) {
            match command {
                Ok(command) => self.command(renderer, command),
                Err(error) => {
                    report(renderer, &error);
                    return;
                }
            }
        }
    }

    fn sub(&mut self) -> &mut SubContext {
        // `current` always names an existing sub-context: destroying it makes 0 current.
        self.sub_contexts
            .entry(self.current)
            .or_insert_with(SubContext::new)
    }

    fn command<G: Gl>(&mut self, renderer: &mut Renderer<G>, command: Command<'_>) {
        match command {
            Command::Nop
            | Command::EndTransfers
            | Command::SetDebugFlags(_)
            | Command::SendStringMarker(_) => {}
            Command::CreateObject { handle, object } => {
                self.create_object(renderer, handle, object)
            }
            Command::BindObject {
                object_type,
                handle,
            } => {
                let sub = self.sub();
                match object_type {
                    ObjectType::Blend => sub.blend = handle,
                    ObjectType::Rasterizer => sub.rasterizer = handle,
                    ObjectType::DepthStencilAlpha => sub.depth_stencil_alpha = handle,
                    ObjectType::VertexElements => sub.vertex_elements = handle,
                    _ => {}
                }
            }
            Command::DestroyObject { handle, .. } => {
                let sub = self.sub();
                if let Some(object) = sub.objects.remove(&handle) {
                    destroy_object(renderer, sub, object);
                }
            }
            Command::BindShader {
                handle,
                shader_type,
            } => {
                self.sub().shaders[shader_type as usize] = handle;
            }
            Command::SetViewportState {
                start_slot,
                viewports,
            } => {
                // GLES has one viewport; the others (`ARB_viewport_array`) are not advertised.
                if start_slot == 0
                    && let Some(viewport) = viewports.clone().next()
                {
                    self.sub().viewport = viewport;
                }
            }
            Command::SetScissorState {
                start_slot,
                scissors,
            } => {
                if start_slot == 0
                    && let Some(scissor) = scissors.clone().next()
                {
                    self.sub().scissor = scissor;
                }
            }
            Command::SetFramebufferState {
                depth_stencil_surface,
                color_surfaces,
            } => {
                let sub = self.sub();
                sub.depth_stencil_surface = depth_stencil_surface;
                sub.color_surfaces = color_surfaces.to_vec();
            }
            Command::SetFramebufferStateNoAttach { .. } => {}
            Command::SetVertexBuffers(buffers) => self.sub().vertex_buffers = buffers.collect(),
            Command::SetIndexBuffer {
                resource,
                index_size,
                offset,
            } => {
                self.sub().index_buffer = (resource != 0).then_some(IndexBuffer {
                    resource,
                    index_size,
                    offset,
                });
            }
            Command::SetConstantBuffer {
                shader_type, data, ..
            } => {
                if let Some(stage) = stage_index(shader_type) {
                    self.sub().constants[stage] = data.to_vec();
                }
            }
            Command::SetUniformBuffer {
                shader_type,
                index,
                offset,
                length,
                resource,
            } => {
                if let (Some(stage), Some(slot)) =
                    (stage_index(shader_type), usize::try_from(index).ok())
                    && slot < MAX_CONSTANT_BUFFERS
                {
                    self.sub().uniform_buffers[stage][slot] =
                        (resource != 0).then_some(UniformBinding {
                            resource,
                            offset,
                            length,
                        });
                }
            }
            Command::SetSamplerViews {
                shader_type,
                start_slot,
                views,
            } => {
                if let Some(stage) = stage_index(shader_type) {
                    set_slots(
                        &mut self.sub().sampler_views[stage],
                        start_slot,
                        &views.to_vec(),
                    );
                }
            }
            Command::BindSamplerStates {
                shader_type,
                start_slot,
                states,
            } => {
                if let Some(stage) = stage_index(shader_type) {
                    set_slots(
                        &mut self.sub().sampler_states[stage],
                        start_slot,
                        &states.to_vec(),
                    );
                }
            }
            Command::SetStencilRef { front, back } => self.sub().stencil_reference = [front, back],
            Command::SetBlendColor(color) => self.sub().blend_color = color,
            Command::Clear(clear) => {
                let sub = self.sub_contexts.get(&self.current);
                if let Some(sub) = sub {
                    renderer.clear(sub, &clear);
                }
            }
            Command::DrawVbo(draw) => {
                if let Some(sub) = self.sub_contexts.get_mut(&self.current) {
                    renderer.draw(sub, &draw);
                }
            }
            Command::ResourceInlineWrite { transfer, data } => {
                if self.attached.contains(&transfer.resource) {
                    renderer.inline_write(&transfer, data);
                }
            }
            Command::Blit(blit) => {
                if self.attached.contains(&blit.source.resource)
                    && self.attached.contains(&blit.destination.resource)
                {
                    let sub = &self.sub_contexts[&self.current];
                    renderer.blit(sub, &blit);
                }
            }
            Command::ResourceCopyRegion(copy) => {
                if self.attached.contains(&copy.source_resource)
                    && self.attached.contains(&copy.destination_resource)
                {
                    renderer.copy_region(&copy);
                }
            }
            Command::BeginQuery { query } => renderer.begin_query(self.sub(), query),
            Command::EndQuery { query } => renderer.end_query(self.sub(), query),
            Command::GetQueryResult { query, .. } => {
                let attached = &self.attached;
                let sub = self
                    .sub_contexts
                    .entry(self.current)
                    .or_insert_with(SubContext::new);
                renderer.get_query_result(sub, attached, query);
            }
            Command::SetRenderCondition {
                query, condition, ..
            } => {
                self.sub().render_condition = (query != 0).then_some((query, condition));
            }
            Command::SetSubContext(id) => {
                if self.sub_contexts.contains_key(&id) {
                    self.current = id;
                } else {
                    renderer.log(format_args!("set sub-context {id}, which does not exist"));
                }
            }
            Command::CreateSubContext(id) => {
                if !self.sub_contexts.contains_key(&id) {
                    if self.sub_contexts.len() >= MAX_SUB_CONTEXTS {
                        renderer.log(format_args!("too many sub-contexts"));
                    } else {
                        self.sub_contexts.insert(id, SubContext::new());
                    }
                }
            }
            Command::DestroySubContext(id) => {
                if id != 0
                    && let Some(sub) = self.sub_contexts.remove(&id)
                {
                    destroy_sub_context(renderer, sub);
                    if self.current == id {
                        self.current = 0;
                    }
                }
            }
            Command::SetTweaks { .. } => {
                // The BGRA tweaks matter to hosts that store BGRA as swizzled RGBA; this one
                // converts on transfer, so there is nothing to tweak.
            }
            Command::SetStreamoutTargets { targets, .. } => {
                if !targets.is_empty() {
                    renderer.log_once(
                        "streamout",
                        format_args!(
                            "transform feedback is not implemented; stream output is dropped"
                        ),
                    );
                }
            }
            Command::SetPolygonStipple(_) => {}
            Command::SetClipState(_) => {}
            Command::SetSampleMask(_) | Command::SetMinSamples(_) => {}
            Command::TextureBarrier { .. } | Command::MemoryBarrier { .. } => {}
            Command::ClearSurface(clear) => {
                if let Some(sub) = self.sub_contexts.get(&self.current) {
                    renderer.clear_surface(sub, &clear);
                }
            }
            other => {
                renderer.log_once(
                    unsupported_key(&other),
                    format_args!("virgl command not supported on a GLES 3.0 host: {other:?}"),
                );
            }
        }
    }

    fn create_object<G: Gl>(
        &mut self,
        renderer: &mut Renderer<G>,
        handle: u32,
        object: Object<'_>,
    ) {
        let sub = self.sub();
        if let Object::Shader(chunk) = &object {
            // The handle is taken at the first chunk, as virglrenderer does: a long shader's
            // later chunks arrive in later submits, and the guest may bind it in between.
            let first = matches!(chunk.part, crate::decode::ShaderPart::Start { .. });
            if first && let Some(old) = sub.objects.remove(&handle) {
                destroy_object(renderer, sub, old);
            }
            match sub.assembler.push(handle, chunk) {
                Ok(done) => {
                    let serial = renderer.serial();
                    let entry = sub
                        .objects
                        .entry(handle)
                        .or_insert_with(|| StateObject::Shader(ShaderObject::new(serial)));
                    if let (Some(shader), StateObject::Shader(object)) = (done, entry) {
                        object.set_text(renderer, &shader.text);
                    }
                }
                Err(error) => renderer.log(format_args!("shader {handle}: {error}")),
            }
            return;
        }
        let state = match object {
            Object::Blend(blend) => StateObject::Blend(blend),
            Object::Rasterizer(rasterizer) => StateObject::Rasterizer(rasterizer),
            Object::DepthStencilAlpha(dsa) => StateObject::DepthStencilAlpha(dsa),
            Object::VertexElements(elements) => StateObject::VertexElements(elements.collect()),
            Object::SamplerView(view) => StateObject::SamplerView(view),
            Object::SamplerState(state) => {
                StateObject::SamplerState(renderer.create_sampler(state))
            }
            Object::Surface(surface) => StateObject::Surface(surface),
            Object::MsaaSurface { surface, .. } => {
                renderer.log_once(
                    "msaa-surface",
                    format_args!("MSAA surfaces are single-sampled"),
                );
                StateObject::Surface(surface)
            }
            Object::Query(query) => StateObject::Query(QueryObject::new(query)),
            Object::StreamoutTarget(_) => StateObject::StreamoutTarget,
            Object::Shader(_) => return,
        };
        if let Some(old) = sub.objects.insert(handle, state) {
            destroy_object(renderer, sub, old);
        }
    }
}

fn set_slots(slots: &mut Vec<u32>, start: u32, handles: &[u32]) {
    let start = start as usize;
    let end = start + handles.len();
    if end > MAX_SLOTS {
        return;
    }
    if slots.len() < end {
        slots.resize(end, 0);
    }
    slots[start..end].copy_from_slice(handles);
}

fn report<G: Gl>(renderer: &mut Renderer<G>, error: &DecodeError) {
    renderer.log(format_args!("{error}; the rest of the submit is dropped"));
}

fn unsupported_key(command: &Command<'_>) -> &'static str {
    match command {
        Command::SetTessState { .. } => "tessellation",
        Command::SetShaderBuffers { .. } => "shader-buffers",
        Command::SetShaderImages { .. } => "shader-images",
        Command::LaunchGrid(_) => "compute",
        Command::SetAtomicBuffers { .. } => "atomic-buffers",
        Command::GetQueryResultQbo(_) => "query-buffer-objects",
        Command::Transfer3d { .. } | Command::CopyTransfer3d { .. } => "stream-transfers",
        Command::ClearTexture { .. } => "clear-texture",
        Command::PipeResourceCreate(_) | Command::PipeResourceSetType(_) => "pipe-resources",
        Command::GetMemoryInfo { .. } => "memory-info",
        Command::LinkShader { .. } => "link-shader",
        Command::Video { .. } => "video",
        Command::GetPipeResourceLayout { .. } | Command::QueryGbmFormatModifier { .. } => "gbm",
        _ => "other-command",
    }
}

fn destroy_object<G: Gl>(renderer: &mut Renderer<G>, sub: &mut SubContext, object: StateObject) {
    match object {
        StateObject::Shader(shader) => {
            let serial = shader.serial;
            let (stale, kept): (Vec<Program>, Vec<Program>) = core::mem::take(&mut sub.programs)
                .into_iter()
                .partition(|program| program.uses(serial));
            sub.programs = kept;
            for program in stale {
                program.delete(renderer);
            }
        }
        StateObject::SamplerState(sampler) => {
            renderer.gl.delete_sampler(sampler.sampler);
            if sampler.nearest != 0 {
                renderer.gl.delete_sampler(sampler.nearest);
            }
            renderer.state.forget_samplers();
        }
        StateObject::Query(query) => renderer.destroy_query(query),
        _ => {}
    }
}

fn destroy_sub_context<G: Gl>(renderer: &mut Renderer<G>, mut sub: SubContext) {
    let objects = core::mem::take(&mut sub.objects);
    for object in objects.into_values() {
        destroy_object(renderer, &mut sub, object);
    }
    for program in core::mem::take(&mut sub.programs) {
        program.delete(renderer);
    }
    if sub.vertex_array != 0 {
        renderer.gl.delete_vertex_array(sub.vertex_array);
        renderer.state.forget_vertex_array();
    }
}

impl<G: Gl> Renderer<G> {
    fn create_sampler(&mut self, state: SamplerState) -> SamplerObject {
        let sampler = self.gl.create_sampler();
        if sampler != 0 {
            configure_sampler(&mut self.gl, sampler, &state, false);
        }
        SamplerObject {
            state,
            sampler,
            nearest: 0,
        }
    }

    /// The GL sampler for `object`, the nearest-filtering variant when `integer`.
    pub(crate) fn sampler_for(&mut self, object: &mut SamplerObject, integer: bool) -> u32 {
        if !integer {
            return object.sampler;
        }
        if object.nearest == 0 {
            object.nearest = self.gl.create_sampler();
            if object.nearest != 0 {
                configure_sampler(&mut self.gl, object.nearest, &object.state, true);
            }
        }
        object.nearest
    }
}

/// `PIPE_TEX_WRAP_*` to GL. GLES has no `CLAMP` (to the border's half texel) or border colours:
/// both clamp to the edge, as virglrenderer does on GLES.
fn wrap(mode: u8) -> u32 {
    const REPEAT: u8 = 0;
    const MIRROR_REPEAT: u8 = 4;
    match mode {
        REPEAT => gl::REPEAT,
        MIRROR_REPEAT => gl::MIRRORED_REPEAT,
        _ => gl::CLAMP_TO_EDGE,
    }
}

const FILTER_LINEAR: u8 = 1;
const MIPFILTER_NEAREST: u8 = 0;
const MIPFILTER_LINEAR: u8 = 1;

fn configure_sampler(gl: &mut impl Gl, sampler: u32, state: &SamplerState, nearest: bool) {
    let linear = |filter: u8| filter == FILTER_LINEAR && !nearest;
    let minify = match (linear(state.min_img_filter), state.min_mip_filter) {
        (false, MIPFILTER_NEAREST) => gl::NEAREST_MIPMAP_NEAREST,
        (true, MIPFILTER_NEAREST) => gl::LINEAR_MIPMAP_NEAREST,
        (false, MIPFILTER_LINEAR) => gl::NEAREST_MIPMAP_LINEAR,
        (true, MIPFILTER_LINEAR) => gl::LINEAR_MIPMAP_LINEAR,
        (false, _) => gl::NEAREST,
        (true, _) => gl::LINEAR,
    };
    let magnify = if linear(state.mag_img_filter) {
        gl::LINEAR
    } else {
        gl::NEAREST
    };
    gl.sampler_parameter_i(sampler, gl::TEXTURE_MIN_FILTER, minify as i32);
    gl.sampler_parameter_i(sampler, gl::TEXTURE_MAG_FILTER, magnify as i32);
    gl.sampler_parameter_i(sampler, gl::TEXTURE_WRAP_S, wrap(state.wrap_s) as i32);
    gl.sampler_parameter_i(sampler, gl::TEXTURE_WRAP_T, wrap(state.wrap_t) as i32);
    gl.sampler_parameter_i(sampler, gl::TEXTURE_WRAP_R, wrap(state.wrap_r) as i32);
    gl.sampler_parameter_f(sampler, gl::TEXTURE_MIN_LOD, state.min_lod);
    gl.sampler_parameter_f(sampler, gl::TEXTURE_MAX_LOD, state.max_lod);
    let compare = if state.compare_mode {
        gl::COMPARE_REF_TO_TEXTURE
    } else {
        gl::NONE
    };
    gl.sampler_parameter_i(sampler, gl::TEXTURE_COMPARE_MODE, compare as i32);
    gl.sampler_parameter_i(
        sampler,
        gl::TEXTURE_COMPARE_FUNC,
        (gl::NEVER + u32::from(state.compare_func)) as i32,
    );
}
