//! The renderer driven by synthetic virgl streams, built the way Mesa's `virgl_encode.c` writes
//! them, against the recording `FakeGl`.

#![allow(clippy::identity_op)]

use super::fake::FakeGl;
use super::*;
use crate::decode::{CLEAR_COLOR0, CLEAR_DEPTH};
use crate::formats;
use crate::protocol::{ObjectType, Opcode, ShaderType};
use alloc::rc::Rc;
use alloc::string::ToString;
use core::cell::RefCell;

const CONTEXT: u32 = 1;
const PIPE_TEXTURE_2D: u32 = 2;
const BIND_RENDER_TARGET: u32 = 1 << 1;
const BIND_SAMPLER_VIEW: u32 = 1 << 3;
const PIPE_PRIM_TRIANGLES: u32 = 4;

fn float(value: f32) -> u32 {
    value.to_bits()
}

fn header(opcode: Opcode, object: u8, length: usize) -> u32 {
    opcode as u32 | u32::from(object) << 8 | (length as u32) << 16
}

#[derive(Default)]
struct Stream(Vec<u32>);

impl Stream {
    fn command(mut self, opcode: Opcode, object: u8, payload: &[u32]) -> Stream {
        self.0.push(header(opcode, object, payload.len()));
        self.0.extend_from_slice(payload);
        self
    }

    fn create(self, object: ObjectType, payload: &[u32]) -> Stream {
        self.command(Opcode::CreateObject, object as u8, payload)
    }

    fn surface(self, handle: u32, resource: u32, format: u32) -> Stream {
        self.create(ObjectType::Surface, &[handle, resource, format, 0, 0])
    }

    fn framebuffer(self, depth: u32, colors: &[u32]) -> Stream {
        let mut payload = vec![colors.len() as u32, depth];
        payload.extend_from_slice(colors);
        self.command(Opcode::SetFramebufferState, 0, &payload)
    }

    fn shader(self, handle: u32, shader_type: ShaderType, text: &str) -> Stream {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        let total = bytes.len() as u32;
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        let mut payload = vec![handle, shader_type as u32, total, 0, 0];
        payload.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word)),
        );
        self.create(ObjectType::Shader, &payload).command(
            Opcode::BindShader,
            0,
            &[handle, shader_type as u32],
        )
    }

    fn viewport(self, width: f32, height: f32) -> Stream {
        let half = [width / 2.0, height / 2.0];
        self.command(
            Opcode::SetViewportState,
            0,
            &[
                0,
                float(half[0]),
                float(half[1]),
                float(0.5),
                float(half[0]),
                float(half[1]),
                float(0.5),
            ],
        )
    }

    fn draw(
        self,
        mode: u32,
        start: u32,
        count: u32,
        indexed: bool,
        instances: u32,
        bias: i32,
    ) -> Stream {
        self.command(
            Opcode::DrawVbo,
            0,
            &[
                start,
                count,
                mode,
                u32::from(indexed),
                instances,
                bias as u32,
                0,
                0,
                0,
                0,
                !0,
                0,
            ],
        )
    }

    fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|word| word.to_le_bytes()).collect()
    }
}

const VERTEX_SHADER: &str = "VERT
DCL IN[0]
DCL IN[1]
DCL OUT[0], POSITION
DCL OUT[1], GENERIC[0]
  0: MOV OUT[0], IN[0]
  1: MOV OUT[1], IN[1]
  2: END
";

const TEXTURED_FRAGMENT_SHADER: &str = "FRAG
DCL IN[0], GENERIC[0], PERSPECTIVE
DCL OUT[0], COLOR
DCL SAMP[0]
DCL SVIEW[0], 2D, FLOAT
  0: TEX OUT[0], IN[0], SAMP[0], 2D
  1: END
";

const CONSTANT_FRAGMENT_SHADER: &str = "FRAG
DCL IN[0], GENERIC[0], PERSPECTIVE
DCL OUT[0], COLOR
DCL CONST[0][0]
  0: MOV OUT[0], CONST[0][0]
  1: END
";

fn texture(id: u32, format: u32, width: u32, height: u32) -> ResourceDescription {
    ResourceDescription {
        id,
        target: PIPE_TEXTURE_2D,
        format,
        bind: BIND_RENDER_TARGET | BIND_SAMPLER_VIEW,
        width,
        height,
        depth: 1,
        array_size: 1,
        ..ResourceDescription::default()
    }
}

fn buffer(id: u32, bytes: u32) -> ResourceDescription {
    ResourceDescription {
        id,
        target: 0,
        format: formats::R8_UNORM,
        width: bytes,
        height: 1,
        depth: 1,
        array_size: 1,
        ..ResourceDescription::default()
    }
}

struct Setup {
    renderer: Renderer<FakeGl>,
    log: Rc<RefCell<Vec<String>>>,
}

impl Setup {
    fn new() -> Setup {
        Setup::with(FakeGl::new())
    }

    fn with(gl: FakeGl) -> Setup {
        let mut renderer = Renderer::new(gl);
        let log = Rc::new(RefCell::new(Vec::new()));
        let sink = log.clone();
        renderer.set_log(Box::new(move |line| {
            sink.borrow_mut().push(line.to_string())
        }));
        renderer.handle(Command::CreateContext {
            context: CONTEXT,
            name: b"test",
        });
        Setup { renderer, log }
    }

    fn resource(&mut self, description: ResourceDescription) {
        self.renderer.handle(Command::CreateResource(description));
        self.renderer.handle(Command::AttachResource {
            context: CONTEXT,
            resource: description.id,
        });
    }

    fn submit(&mut self, stream: Stream) {
        let bytes = stream.bytes();
        self.renderer.handle(Command::Submit {
            context: CONTEXT,
            commands: &bytes,
        });
    }

    fn write(&mut self, resource: u32, region: Region, data: &[u8]) {
        self.renderer.handle(Command::WriteResource {
            context: CONTEXT,
            resource,
            level: 0,
            region,
            data,
        });
    }

    fn read(&mut self, resource: u32, region: Region, bytes: u64) -> Vec<u8> {
        self.renderer.handle(Command::ReadResource {
            context: CONTEXT,
            resource,
            level: 0,
            region,
            token: 77,
            bytes,
        });
        self.renderer.handle(Command::Fence { sequence: 5 });
        let completions = self.renderer.take_completions();
        assert_eq!(completions.len(), 2, "{completions:?}");
        assert_eq!(completions[1], Completion::Fence(5));
        match &completions[0] {
            Completion::Read { token: 77, data } => data.clone(),
            other => panic!("{other:?}"),
        }
    }

    fn gl(&mut self) -> &mut FakeGl {
        self.renderer.gl()
    }

    fn fence_completes(&mut self, sequence: u64) {
        self.renderer.handle(Command::Fence { sequence });
        assert!(
            self.renderer
                .take_completions()
                .contains(&Completion::Fence(sequence))
        );
    }
}

fn rect(width: u32, height: u32) -> Region {
    Region {
        width,
        height,
        depth: 1,
        ..Region::default()
    }
}

/// A sub-context with a 4x4 RGBA8 render target (resource 10, surface 1), shaders and a
/// vertex buffer (resource 20) of position and texture coordinate.
fn triangle_setup(fragment: &str) -> Setup {
    triangle_setup_on(FakeGl::new(), fragment)
}

fn triangle_setup_on(gl: FakeGl, fragment: &str) -> Setup {
    let mut setup = Setup::with(gl);
    setup.resource(texture(10, formats::R8G8B8A8_UNORM, 4, 4));
    setup.resource(buffer(20, 256));
    let stream = Stream::default()
        .surface(1, 10, formats::R8G8B8A8_UNORM)
        .framebuffer(0, &[1])
        .viewport(4.0, 4.0)
        .shader(2, ShaderType::Vertex, VERTEX_SHADER)
        .shader(3, ShaderType::Fragment, fragment)
        .create(
            ObjectType::VertexElements,
            &[
                4,
                0,
                0,
                0,
                formats::R32G32B32A32_FLOAT,
                16,
                0,
                0,
                formats::R32G32_FLOAT,
            ],
        )
        .command(Opcode::BindObject, ObjectType::VertexElements as u8, &[4])
        .command(Opcode::SetVertexBuffers, 0, &[24, 0, 20]);
    setup.submit(stream);
    setup
}

#[test]
fn a_clear_clears_the_bound_colour_and_depth_buffers() {
    let mut setup = Setup::new();
    setup.resource(texture(10, formats::B8G8R8X8_UNORM, 8, 8));
    setup.resource(texture(11, formats::Z24_UNORM_S8_UINT, 8, 8));
    let depth = 0.5f64.to_bits();
    let stream = Stream::default()
        .surface(1, 10, formats::B8G8R8X8_UNORM)
        .surface(2, 11, formats::Z24_UNORM_S8_UINT)
        .framebuffer(2, &[1])
        .command(
            Opcode::Clear,
            0,
            &[
                CLEAR_COLOR0 | CLEAR_DEPTH,
                float(1.0),
                float(0.0),
                float(0.0),
                float(1.0),
                depth as u32,
                (depth >> 32) as u32,
                0,
            ],
        );
    setup.submit(stream);
    let gl = setup.gl();
    assert_eq!(
        gl.count("clear_buffer_fv(0x1800, 0, [1.0, 0.0, 0.0, 1.0])"),
        1,
        "{:#?}",
        gl.calls
    );
    assert_eq!(
        gl.count("clear_buffer_fv(0x1801, 0, [0.5"),
        1,
        "depth only, not stencil"
    );
    assert_eq!(
        gl.count("framebuffer_texture_2d(0x8ca9, 0x821a"),
        1,
        "depth-stencil attachment"
    );
    // Gallium clears ignore the scissor.
    assert!(gl.count("disable(0xc11)") <= 1);
    setup.fence_completes(1);
}

#[test]
fn shaders_are_written_in_the_hosts_dialect() {
    let draw = || Stream::default().draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0);
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    setup.submit(draw());
    let sources = &setup.gl().shader_sources;
    assert!(
        sources
            .iter()
            .all(|source| source.starts_with("#version 300 es"))
    );
    let mut desktop = FakeGl::new();
    desktop.dialect = crate::tgsi::Dialect::Glsl330;
    let mut setup = triangle_setup_on(desktop, CONSTANT_FRAGMENT_SHADER);
    setup.submit(draw());
    let sources = &setup.gl().shader_sources;
    assert_eq!(sources.len(), 2);
    assert!(
        sources
            .iter()
            .all(|source| source.starts_with("#version 330 core"))
    );
}

#[test]
fn a_textured_triangle_draws_with_its_texture_and_sampler() {
    let mut setup = triangle_setup(TEXTURED_FRAGMENT_SHADER);
    setup.resource(texture(30, formats::B8G8R8A8_UNORM, 2, 2));
    // Linear filtering, clamp to edge.
    let sampler_s0 = 2 | 2 << 3 | 2 << 6 | 1 << 9 | 2 << 11 | 1 << 13;
    let swizzle = 0 | 1 << 3 | 2 << 6 | 3 << 9;
    let stream = Stream::default()
        .create(
            ObjectType::SamplerView,
            &[5, 30, formats::B8G8R8A8_UNORM | 2 << 24, 0, 0, swizzle],
        )
        .command(
            Opcode::SetSamplerViews,
            0,
            &[ShaderType::Fragment as u32, 0, 5],
        )
        .create(
            ObjectType::SamplerState,
            &[6, sampler_s0, 0, 0, float(1000.0), 0, 0, 0, 0],
        )
        .command(
            Opcode::BindSamplerStates,
            0,
            &[ShaderType::Fragment as u32, 0, 6],
        )
        .draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0);
    setup.submit(stream);
    let gl = setup.gl();
    assert_eq!(
        gl.count("draw_arrays_instanced(4, 0, 3, 1)"),
        1,
        "{:#?}",
        gl.calls
    );
    assert_eq!(gl.count("uniform_1i(fs_samp0, 0)"), 1);
    assert_eq!(gl.count("bind_sampler(0, "), 1);
    assert!(
        gl.shader_sources
            .iter()
            .any(|source| source.contains("fs_samp0"))
    );
    assert_eq!(
        gl.count("vertex_attrib_pointer(0, 4, 0x1406, false, 24, 0)"),
        1
    );
    assert_eq!(
        gl.count("vertex_attrib_pointer(1, 2, 0x1406, false, 24, 16)"),
        1
    );
    assert_eq!(gl.count("viewport(0, 0, 4, 4)"), 1);
    // A positive viewport scale draws without the flip.
    assert_eq!(gl.count("uniform_1i(virgl_flip_y, 0)"), 1);
    // A second draw reuses the program and changes no state.
    let before = gl.calls.len();
    setup.submit(Stream::default().draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0));
    let gl = setup.gl();
    assert_eq!(gl.count("link_program"), 1);
    assert!(gl.calls.len() - before < 20, "{:#?}", &gl.calls[before..]);
}

#[test]
fn constants_reach_the_fragment_uniform_array() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    let color = [float(0.25), float(0.5), float(0.75), float(1.0)];
    let mut payload = vec![ShaderType::Fragment as u32, 0];
    payload.extend_from_slice(&color);
    setup.submit(
        Stream::default()
            .command(Opcode::SetConstantBuffer, 0, &payload)
            .draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0),
    );
    let gl = setup.gl();
    assert_eq!(
        gl.count("uniform_4uiv(fs_const, [3e800000, 3f000000, 3f400000, 3f800000])"),
        1,
        "{:#?}",
        gl.calls
    );
}

/// Mesa sends an indexed draw's first index twice: as `start` and already folded into the index
/// buffer's offset (`ib.offset = start * index_size` in `virgl_draw_vbo`), so the offset alone
/// says where the indices are, as virglrenderer reads it. Adding `start` again sent every draw
/// after the first in a stream buffer to the wrong indices: Mesa's own quads (converted to
/// indexed triangles), and with them glxgears and Xorg's glamor, lost all but their first quad.
#[test]
fn an_indexed_draw_finds_its_indices_at_the_index_buffer_offset_alone() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    setup.resource(buffer(21, 64));
    setup.submit(
        Stream::default()
            .command(Opcode::SetIndexBuffer, 0, &[21, 2, 24])
            .draw(PIPE_PRIM_TRIANGLES, 12, 12, true, 1, 0),
    );
    let gl = setup.gl();
    assert_eq!(
        gl.count("draw_elements_instanced(4, 12, 0x1403, 24, 1)"),
        1,
        "{:#?}",
        gl.calls
    );
}

#[test]
fn an_indexed_instanced_draw_moves_vertices_by_the_index_bias() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    setup.resource(buffer(21, 64));
    let indices: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect();
    setup.write(
        21,
        Region {
            x: 8,
            width: indices.len() as u32,
            height: 1,
            depth: 1,
            ..Region::default()
        },
        &indices,
    );
    setup.submit(
        Stream::default()
            .command(Opcode::SetIndexBuffer, 0, &[21, 2, 8])
            .draw(PIPE_PRIM_TRIANGLES, 0, 6, true, 3, 2),
    );
    let gl = setup.gl();
    assert_eq!(
        gl.count("draw_elements_instanced(4, 6, 0x1403, 8, 3)"),
        1,
        "{:#?}",
        gl.calls
    );
    // Two vertices of 24 bytes in.
    assert_eq!(
        gl.count("vertex_attrib_pointer(0, 4, 0x1406, false, 24, 48)"),
        1
    );
    // The indices went into the ELEMENT_ARRAY_BUFFER twin.
    let twin = gl.find("bind_buffer(0x8893, ").len();
    assert_eq!(twin, 1);
}

#[test]
fn bgra_and_packed_formats_go_in_and_come_back_as_written() {
    let mut setup = Setup::new();
    setup.resource(texture(10, formats::B8G8R8A8_UNORM, 2, 1));
    let bgra = [1, 2, 3, 4, 5, 6, 7, 8];
    setup.write(10, rect(2, 1), &bgra);
    // Stored as RGBA.
    assert_eq!(
        setup.gl().count(
            "tex_sub_image_2d(0xde1, 0, 0, 0, 2, 1, 0x1908, 0x1401, [3, 2, 1, 4, 7, 6, 5, 8])"
        ),
        1
    );
    assert_eq!(setup.read(10, rect(2, 1), 8), bgra);

    setup.resource(texture(11, formats::B5G6R5_UNORM, 2, 1));
    let rgb565 = [0x00, 0xf8, 0xe0, 0x07];
    setup.write(11, rect(2, 1), &rgb565);
    assert_eq!(setup.read(11, rect(2, 1), 4), rgb565);

    setup.resource(texture(12, formats::B5G5R5A1_UNORM, 2, 1));
    let rgb5551 = [0x1f, 0x80, 0xe0, 0x03];
    setup.write(12, rect(2, 1), &rgb5551);
    assert_eq!(setup.read(12, rect(2, 1), 4), rgb5551);

    // A read answers exactly the bytes asked for.
    assert_eq!(
        setup.read(10, rect(2, 1), 12),
        [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0]
    );
}

#[test]
fn x8_formats_read_back_with_the_bytes_written() {
    let mut setup = Setup::new();
    setup.resource(texture(10, formats::B8G8R8X8_UNORM, 1, 1));
    setup.write(10, rect(1, 1), &[9, 8, 7, 0]);
    // Alpha is stored as one, so sampling and blending see an opaque texel.
    assert_eq!(
        setup
            .gl()
            .count("tex_sub_image_2d(0xde1, 0, 0, 0, 1, 1, 0x1908, 0x1401, [7, 8, 9, 255])"),
        1
    );
    let back = setup.read(10, rect(1, 1), 4);
    assert_eq!(back[..3], [9, 8, 7]);
}

/// Mesa sends a `TRANSFER_TO_HOST_3D` per `glBufferSubData` range, dozens a frame. Each one
/// that reached GL at once cost a command buffer flush on macOS's GL; they reach it as one
/// upload when something next draws.
#[test]
fn buffer_writes_reach_gl_once_when_something_next_draws() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    let uploads = |setup: &mut Setup| setup.gl().count("buffer_sub_data(");
    let before = uploads(&mut setup);
    for (offset, byte) in [(0u32, 1u8), (32, 2), (64, 3)] {
        let region = Region {
            x: offset,
            width: 4,
            height: 1,
            depth: 1,
            ..Region::default()
        };
        setup.write(20, region, &[byte; 4]);
    }
    assert_eq!(uploads(&mut setup), before, "nothing drew yet");
    setup.submit(Stream::default().draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0));
    assert_eq!(uploads(&mut setup), before + 1);
    let name = setup.renderer.resources[&20].buffer().unwrap();
    let contents = setup.gl().buffer_contents(name).unwrap();
    assert_eq!(contents[..4], [1; 4]);
    assert_eq!(contents[32..36], [2; 4]);
    assert_eq!(contents[64..68], [3; 4]);
    setup.submit(Stream::default().draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0));
    assert_eq!(uploads(&mut setup), before + 1, "nothing changed since");
}

#[test]
fn buffers_read_back_from_their_copy() {
    let mut setup = Setup::new();
    setup.resource(buffer(20, 16));
    let region = Region {
        x: 4,
        width: 4,
        height: 1,
        depth: 1,
        ..Region::default()
    };
    setup.write(20, region, &[1, 2, 3, 4]);
    assert_eq!(
        setup.read(
            20,
            Region {
                x: 2,
                width: 8,
                ..region
            },
            8
        ),
        [0, 0, 1, 2, 3, 4, 0, 0]
    );
}

#[test]
fn reads_wait_for_their_sync_and_fences_wait_for_reads() {
    let mut gl = FakeGl::new();
    gl.sync_delay = 2;
    let mut setup = Setup::with(gl);
    setup.resource(texture(10, formats::R8G8B8A8_UNORM, 1, 1));
    setup.renderer.handle(Command::Fence { sequence: 1 });
    setup.renderer.handle(Command::ReadResource {
        context: CONTEXT,
        resource: 10,
        level: 0,
        region: rect(1, 1),
        token: 3,
        bytes: 4,
    });
    setup.renderer.handle(Command::Fence { sequence: 2 });
    assert_eq!(setup.renderer.take_completions(), [Completion::Fence(1)]);
    assert!(!setup.renderer.is_idle(), "a host must keep polling");
    assert_eq!(setup.renderer.take_completions(), []);
    assert_eq!(
        setup.renderer.take_completions(),
        [
            Completion::Read {
                token: 3,
                data: vec![0; 4]
            },
            Completion::Fence(2)
        ]
    );
    assert!(setup.renderer.is_idle());
}

#[test]
fn reads_of_resources_the_context_cannot_see_answer_zeros() {
    let mut setup = Setup::new();
    setup.renderer.handle(Command::CreateResource(texture(
        10,
        formats::R8G8B8A8_UNORM,
        1,
        1,
    )));
    // The device's own upload (context 0) may write it without an attachment.
    setup.renderer.handle(Command::WriteResource {
        context: 0,
        resource: 10,
        level: 0,
        region: rect(1, 1),
        data: &[1, 2, 3, 4],
    });
    assert_eq!(setup.gl().count("tex_sub_image_2d"), 1);
    assert_eq!(setup.read(10, rect(1, 1), 4), [0, 0, 0, 0]);
    assert_eq!(setup.read(99, rect(1, 1), 4), [0, 0, 0, 0]);
}

#[test]
fn a_blit_flips_through_blit_framebuffer() {
    let mut setup = Setup::new();
    setup.resource(texture(10, formats::R8G8B8A8_UNORM, 8, 8));
    setup.resource(texture(11, formats::R8G8B8A8_UNORM, 8, 8));
    // Colour, linear; destination 11 at level 0 flipped vertically; source 10.
    let mask_filter = 0xf | 1 << 8;
    let destination = [
        11,
        0,
        formats::R8G8B8A8_UNORM,
        0,
        8,
        0,
        8,
        (-8i32) as u32,
        1,
    ];
    let source = [10, 0, formats::R8G8B8A8_UNORM, 0, 0, 0, 8, 8, 1];
    let mut payload = vec![mask_filter, 0, 0];
    payload.extend_from_slice(&destination);
    payload.extend_from_slice(&source);
    setup.submit(Stream::default().command(Opcode::Blit, 0, &payload));
    let gl = setup.gl();
    assert_eq!(
        gl.count("blit_framebuffer([0, 0, 8, 8], [0, 8, 8, 0], 0x4000, 0x2601)"),
        1,
        "{:#?}",
        gl.calls
    );
}

#[test]
fn a_copy_region_between_buffers_copies_both_copies() {
    let mut setup = Setup::new();
    setup.resource(buffer(20, 8));
    setup.resource(buffer(21, 8));
    setup.write(20, rect(4, 1), &[1, 2, 3, 4]);
    setup.submit(Stream::default().command(
        Opcode::ResourceCopyRegion,
        0,
        &[21, 0, 2, 0, 0, 20, 0, 0, 0, 0, 4, 1, 1],
    ));
    assert_eq!(setup.read(21, rect(8, 1), 8), [0, 0, 1, 2, 3, 4, 0, 0]);
    assert_eq!(setup.gl().count("copy_buffer_sub_data(0, 2, 4)"), 1);
}

#[test]
fn query_results_land_in_the_query_buffer() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    setup.resource(buffer(40, 32));
    setup.submit(
        Stream::default()
            .create(ObjectType::Query, &[9, 0, 16, 40])
            .command(Opcode::BeginQuery, 0, &[9])
            .draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0)
            .command(Opcode::EndQuery, 0, &[9])
            .command(Opcode::GetQueryResult, 0, &[9, 0]),
    );
    let state = setup.read(
        40,
        Region {
            x: 16,
            width: 16,
            height: 1,
            depth: 1,
            ..Region::default()
        },
        16,
    );
    // VIRGL_QUERY_STATE_DONE, a 4-byte result, the result 1 (a sample passed).
    assert_eq!(state, [1, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(setup.gl().count("begin_query(0x8c2f, "), 1);
}

#[test]
fn a_long_shader_arrives_across_two_submits() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    let mut bytes = TEXTURED_FRAGMENT_SHADER.as_bytes().to_vec();
    bytes.push(0);
    let total = bytes.len() as u32;
    let half = 64;
    let words = |piece: &[u8]| -> Vec<u32> {
        let mut padded = piece.to_vec();
        while !padded.len().is_multiple_of(4) {
            padded.push(0);
        }
        padded
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    };
    let mut first = vec![7, ShaderType::Fragment as u32, total, 0, 0];
    first.extend(words(&bytes[..half]));
    let mut second = vec![7, ShaderType::Fragment as u32, half as u32 | 1 << 31, 0, 0];
    second.extend(words(&bytes[half..]));
    setup.submit(Stream::default().create(ObjectType::Shader, &first));
    setup.submit(
        Stream::default()
            .create(ObjectType::Shader, &second)
            .command(Opcode::BindShader, 0, &[7, ShaderType::Fragment as u32])
            .draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0),
    );
    let gl = setup.gl();
    assert_eq!(
        gl.count("draw_arrays_instanced"),
        1,
        "{:?}",
        setup.log.borrow()
    );
    assert!(
        gl.shader_sources
            .iter()
            .any(|source| source.contains("fs_samp0"))
    );
}

#[test]
fn sub_contexts_keep_their_own_state() {
    let mut setup = Setup::new();
    setup.resource(texture(10, formats::R8G8B8A8_UNORM, 4, 4));
    setup.resource(texture(11, formats::R8G8B8A8_UNORM, 4, 4));
    let clear = [CLEAR_COLOR0, 0, 0, 0, 0, 0, 0, 0];
    setup.submit(
        Stream::default()
            .surface(1, 10, formats::R8G8B8A8_UNORM)
            .framebuffer(0, &[1])
            .command(Opcode::CreateSubContext, 0, &[1])
            .command(Opcode::SetSubContext, 0, &[1])
            // The same handle names another surface here.
            .surface(1, 11, formats::R8G8B8A8_UNORM)
            .framebuffer(0, &[1])
            .command(Opcode::Clear, 0, &clear)
            .command(Opcode::SetSubContext, 0, &[0])
            .command(Opcode::Clear, 0, &clear),
    );
    let gl = setup.gl();
    let attached: Vec<&String> = gl.find("framebuffer_texture_2d(0x8ca9, 0x8ce0");
    assert_eq!(attached.len(), 2, "{:#?}", gl.calls);
    assert_ne!(attached[0], attached[1]);
    assert_eq!(gl.count("clear_buffer_fv(0x1800, 0"), 2);
    // A sub-context that was never made cannot be switched to.
    setup.submit(Stream::default().command(Opcode::SetSubContext, 0, &[5]));
    assert!(
        setup
            .log
            .borrow()
            .iter()
            .any(|line| line.contains("sub-context 5"))
    );
}

#[test]
fn destroying_bound_resources_leaves_draws_harmless() {
    let mut setup = triangle_setup(TEXTURED_FRAGMENT_SHADER);
    setup.resource(texture(30, formats::R8G8B8A8_UNORM, 2, 2));
    setup.submit(
        Stream::default()
            .create(
                ObjectType::SamplerView,
                &[5, 30, formats::R8G8B8A8_UNORM, 0, 0, 0],
            )
            .command(
                Opcode::SetSamplerViews,
                0,
                &[ShaderType::Fragment as u32, 0, 5],
            ),
    );
    setup
        .renderer
        .handle(Command::DestroyResource { resource: 30 });
    setup.submit(Stream::default().draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0));
    assert_eq!(setup.gl().count("draw_arrays_instanced"), 1);
    // The render target goes too: its framebuffer is deleted and draws stop.
    setup
        .renderer
        .handle(Command::DestroyResource { resource: 10 });
    assert_eq!(setup.gl().count("delete_framebuffer"), 1);
    setup.submit(Stream::default().draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0));
    assert_eq!(setup.gl().count("draw_arrays_instanced"), 1);
    setup.fence_completes(3);
}

/// A viewport of `scale_y` (negative for a window-system buffer, as Mesa's st sends it) over
/// the 4x4 target, centred.
fn viewport_words(scale_y: f32) -> [u32; 7] {
    [
        0,
        float(2.0),
        float(scale_y),
        float(0.5),
        float(2.0),
        float(2.0),
        float(0.5),
    ]
}

/// `PIPE_FACE_BACK` culled (bits 8-9 of the rasterizer's first word) and `front_ccw` (bit 15) as given.
fn culling_rasterizer(handle: u32, front_ccw: bool) -> [u32; 9] {
    const CULL_BACK: u32 = 2 << 8;
    const FRONT_CCW: u32 = 1 << 15;
    let s0 = CULL_BACK | if front_ccw { FRONT_CCW } else { 0 };
    [handle, s0, float(1.0), 0, 0, float(1.0), 0, 0, 0]
}

#[test]
fn a_flipped_viewport_flips_in_the_shader_only() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    setup.submit(
        Stream::default()
            .command(Opcode::SetViewportState, 0, &viewport_words(-2.0))
            .draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0),
    );
    let gl = setup.gl();
    assert_eq!(gl.count("uniform_1i(virgl_flip_y, 1)"), 1);
    // The same rectangle either way up: the shader's negated y and this viewport land each
    // vertex on the row Gallium's negative-scale viewport would.
    assert_eq!(gl.count("viewport(0, 0, 4, 4)"), 1);
}

#[test]
fn the_front_face_is_gallium_s_turned_over_either_way_up() {
    // Gallium judges winding in window coordinates with y down, GL with y up, and the renderer
    // reproduces Gallium's window coordinates exactly (flipped viewport or not), so GL's front
    // is always the other winding (virglrenderer's `vrend_update_frontface_state` for a
    // resource without Y_0_TOP; Mesa's st already folded the FBO/window difference into
    // `front_ccw`). A draw into an FBO, the unflipped case, used to cull its front faces.
    const GL_CW: &str = "front_face(0x900)";
    const GL_CCW: &str = "front_face(0x901)";
    for (front_ccw, expected) in [(false, GL_CCW), (true, GL_CW)] {
        for scale_y in [2.0, -2.0] {
            let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
            setup.submit(
                Stream::default()
                    .create(ObjectType::Rasterizer, &culling_rasterizer(9, front_ccw))
                    .command(Opcode::BindObject, ObjectType::Rasterizer as u8, &[9])
                    .command(Opcode::SetViewportState, 0, &viewport_words(scale_y))
                    .draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0),
            );
            let gl = setup.gl();
            assert_eq!(
                gl.count(expected),
                1,
                "front_ccw {front_ccw}, viewport scale {scale_y}: {:#?}",
                gl.find("front_face")
            );
            assert_eq!(gl.count("cull_face(0x405)"), 1);
        }
    }
}

#[test]
fn transfers_keep_the_guest_s_row_0_in_texture_row_0_whatever_the_flags() {
    // A 1x2 texture: row 0 green, row 1 white, in memory order. Gallium's row 0 is GL's row 0
    // (t = 0 when sampled) for every resource, Y_0_TOP or not, so no transfer reorders rows.
    let green = [0, 0xff, 0, 0xff];
    let white = [0xff; 4];
    for flags in [0, RESOURCE_FLAG_Y_0_TOP] {
        let mut setup = Setup::new();
        let mut description = texture(10, formats::R8G8B8A8_UNORM, 1, 2);
        description.flags = flags;
        setup.resource(description);
        setup.write(10, rect(1, 2), &[green, white].concat());
        assert_eq!(
            setup.gl().count(
                "tex_sub_image_2d(0xde1, 0, 0, 0, 1, 2, 0x1908, 0x1401, [0, 255, 0, 255, 255"
            ),
            1,
            "flags {flags}"
        );
        // A box's y counts rows from row 0 both ways.
        let row_1 = Region { y: 1, ..rect(1, 1) };
        assert_eq!(setup.read(10, row_1, 4), white, "flags {flags}");
        setup.write(10, row_1, &green);
        assert_eq!(
            setup
                .gl()
                .count("tex_sub_image_2d(0xde1, 0, 0, 1, 1, 1, 0x1908, 0x1401, [0, 255, 0, 255])"),
            1,
            "flags {flags}"
        );
    }
}

/// Mesa renders into a texture (an FBO) with a positive viewport scale and flips `front_ccw`
/// for it, so the same counter-clockwise triangles that face front on the window still face
/// front here. glmark2's terrain draws every pass this way with back faces culled; taking
/// `front_ccw` as is culled every triangle and left only the clear colour.
#[test]
fn an_unflipped_viewport_keeps_gallium_front_faces_in_y_down_space() {
    const CULL_BACK: u32 = 2 << 8;
    const FRONT_CCW: u32 = 1 << 15;
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    let rasterizer = |handle: u32, s0: u32| [handle, s0, float(1.0), 0, 0, float(1.0), 0, 0, 0];
    setup.submit(
        Stream::default()
            .create(ObjectType::Rasterizer, &rasterizer(6, CULL_BACK))
            .command(Opcode::BindObject, ObjectType::Rasterizer as u8, &[6])
            .draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0),
    );
    assert_eq!(setup.gl().count("uniform_1i(virgl_flip_y, 0)"), 1);
    assert_eq!(
        setup
            .gl()
            .find("front_face(")
            .last()
            .map(|call| call.as_str()),
        Some("front_face(0x901)")
    );
    setup.submit(
        Stream::default()
            .create(
                ObjectType::Rasterizer,
                &rasterizer(7, CULL_BACK | FRONT_CCW),
            )
            .command(Opcode::BindObject, ObjectType::Rasterizer as u8, &[7])
            .draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0),
    );
    assert_eq!(
        setup
            .gl()
            .find("front_face(")
            .last()
            .map(|call| call.as_str()),
        Some("front_face(0x900)")
    );
}

#[test]
fn malformed_streams_stop_the_submit_and_fences_still_complete() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    // A clear whose header claims more words than follow.
    let mut stream = Stream::default()
        .command(Opcode::Clear, 0, &[CLEAR_COLOR0, 0, 0, 0, 0, 0, 0, 0])
        .0;
    stream.push(header(Opcode::Clear, 0, 40));
    stream.push(1);
    setup.submit(Stream(stream));
    assert_eq!(setup.gl().count("clear_buffer_fv"), 1);
    assert!(!setup.log.borrow().is_empty());
    // A shader that does not parse: its draws are skipped.
    setup.submit(
        Stream::default()
            .shader(8, ShaderType::Fragment, "FRAG\nNOT TGSI\n")
            .draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0),
    );
    assert_eq!(setup.gl().count("draw_arrays_instanced"), 0);
    // Submits to contexts that do not exist.
    setup.renderer.handle(Command::Submit {
        context: 42,
        commands: &[1, 2, 3],
    });
    setup.fence_completes(9);
}

#[test]
fn glsl_that_does_not_compile_is_logged_and_skipped() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    setup.gl().fail_compile = Some("fs_const");
    setup.submit(Stream::default().draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0));
    setup.submit(Stream::default().draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0));
    assert_eq!(setup.gl().count("draw_arrays_instanced"), 0);
    // Tried once, not per draw.
    assert_eq!(setup.gl().count("compile_shader"), 2);
    assert!(
        setup
            .log
            .borrow()
            .iter()
            .any(|line| line.contains("does not compile"))
    );
}

#[test]
fn present_s_row_0_is_the_top_of_the_picture_with_or_without_y_0_top() {
    // Mesa's GBM scanout buffers have no flags and the device's 2D mirrors have Y_0_TOP; both
    // keep the guest's row 0, the scanout's top line, in texture row 0. QEMU shows the
    // flagless ones flipped only because virglrenderer stores Y_0_TOP resources upside down.
    for flags in [0, RESOURCE_FLAG_Y_0_TOP] {
        present_of(flags);
    }
}

fn present_of(flags: u32) {
    let mut setup = Setup::new();
    let mut description = texture(10, formats::B8G8R8X8_UNORM, 64, 32);
    description.flags = flags;
    setup.resource(description);
    let full = Rect {
        x: 0,
        y: 0,
        width: 64,
        height: 32,
    };
    setup.renderer.handle(Command::SetScanout {
        scanout: 0,
        resource: 10,
        rect: full,
    });
    setup.renderer.handle(Command::Flush {
        resource: 10,
        rect: full,
    });
    assert_eq!(
        setup.renderer.take_display_events(),
        [
            DisplayEvent::Scanout {
                scanout: 0,
                active: true,
                rect: full
            },
            DisplayEvent::Flush {
                scanout: 0,
                rect: full
            }
        ]
    );
    let present = setup.renderer.present(0).unwrap();
    assert!(present.y_0_top, "flags {flags}");
    assert_eq!((present.width, present.height), (64, 32));
    setup
        .renderer
        .handle(Command::DestroyResource { resource: 10 });
    assert_eq!(setup.renderer.present(0), None);
}

#[test]
fn a_lost_context_answers_pending_reads_with_zeros() {
    let mut gl = FakeGl::new();
    gl.sync_delay = 1000;
    let mut setup = Setup::with(gl);
    setup.resource(texture(10, formats::R8G8B8A8_UNORM, 1, 1));
    setup.renderer.handle(Command::ReadResource {
        context: CONTEXT,
        resource: 10,
        level: 0,
        region: rect(1, 1),
        token: 1,
        bytes: 4,
    });
    setup.renderer.handle(Command::Fence { sequence: 1 });
    assert_eq!(setup.renderer.take_completions(), []);
    setup.renderer.lose_context();
    assert_eq!(
        setup.renderer.take_completions(),
        [
            Completion::Read {
                token: 1,
                data: vec![0; 4]
            },
            Completion::Fence(1)
        ]
    );
    setup.renderer.context_restored();
    setup.write(10, rect(1, 1), &[1, 2, 3, 4]);
    assert_eq!(setup.gl().count("tex_storage"), 2);
}

#[test]
fn an_abandoned_renderer_answers_every_pending_fence_and_read_without_gl() {
    let mut gl = FakeGl::new();
    gl.sync_delay = 1000;
    let mut setup = Setup::with(gl);
    setup.resource(texture(10, formats::R8G8B8A8_UNORM, 1, 1));
    setup.renderer.handle(Command::ReadResource {
        context: CONTEXT,
        resource: 10,
        level: 0,
        region: rect(1, 1),
        token: 1,
        bytes: 4,
    });
    setup.renderer.handle(Command::Fence { sequence: 1 });
    assert_eq!(setup.renderer.take_completions(), []);
    let calls = setup.gl().calls.len();
    assert_eq!(
        setup.renderer.abandon(),
        [
            Completion::Read {
                token: 1,
                data: vec![0; 4]
            },
            Completion::Fence(1)
        ]
    );
    assert_eq!(setup.gl().calls.len(), calls, "abandon calls no GL");
    assert!(setup.renderer.is_idle());
    assert_eq!(setup.renderer.abandon(), []);
}

#[test]
fn a_reset_destroys_everything_and_answers_what_is_pending() {
    let mut setup = triangle_setup(CONSTANT_FRAGMENT_SHADER);
    setup.renderer.handle(Command::Fence { sequence: 4 });
    setup.renderer.handle(Command::Reset);
    assert!(
        setup
            .renderer
            .take_completions()
            .contains(&Completion::Fence(4))
    );
    assert!(setup.gl().count("delete_texture") >= 1);
    // The context is gone with the reset.
    setup.submit(Stream::default().draw(PIPE_PRIM_TRIANGLES, 0, 3, false, 1, 0));
    assert_eq!(setup.gl().count("draw_arrays_instanced"), 0);
}

/// xorshift64, so the fuzz cases are the same on every run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit.max(1)
    }
}

#[test]
fn random_and_mutated_streams_never_panic_and_fences_complete() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let valid = Stream::default()
        .surface(1, 10, formats::R8G8B8A8_UNORM)
        .framebuffer(0, &[1])
        .viewport(4.0, 4.0)
        .shader(2, ShaderType::Vertex, VERTEX_SHADER)
        .shader(3, ShaderType::Fragment, TEXTURED_FRAGMENT_SHADER)
        .create(
            ObjectType::VertexElements,
            &[
                4,
                0,
                0,
                0,
                formats::R32G32B32A32_FLOAT,
                16,
                0,
                0,
                formats::R32G32_FLOAT,
            ],
        )
        .command(Opcode::BindObject, ObjectType::VertexElements as u8, &[4])
        .command(Opcode::SetVertexBuffers, 0, &[24, 0, 20])
        .create(
            ObjectType::SamplerView,
            &[5, 30, formats::B8G8R8A8_UNORM, 0, 0, 0],
        )
        .command(Opcode::SetSamplerViews, 0, &[1, 0, 5])
        .command(Opcode::SetIndexBuffer, 0, &[20, 2, 0])
        .create(ObjectType::Query, &[9, 0, 0, 20])
        .command(Opcode::BeginQuery, 0, &[9])
        .draw(PIPE_PRIM_TRIANGLES, 0, 3, true, 2, -1)
        .command(Opcode::EndQuery, 0, &[9])
        .command(Opcode::GetQueryResult, 0, &[9, 1])
        .command(
            Opcode::ResourceCopyRegion,
            0,
            &[30, 0, 0, 0, 0, 10, 0, 0, 0, 0, 2, 2, 1],
        )
        .0;
    for case in 0..400u64 {
        let mut setup = Setup::new();
        setup.resource(texture(10, formats::R8G8B8A8_UNORM, 4, 4));
        setup.resource(buffer(20, 64));
        setup.resource(texture(30, formats::B8G8R8A8_UNORM, 2, 2));
        let words: Vec<u32> = if case % 2 == 0 {
            let mut words = valid.clone();
            for _ in 0..1 + random.below(6) {
                let at = random.below(words.len() as u64) as usize;
                words[at] = match random.below(4) {
                    0 => random.next() as u32,
                    1 => words[at] ^ (1 << random.below(32)),
                    2 => random.below(16) as u32,
                    _ => !0,
                };
            }
            words
        } else {
            (0..random.below(64))
                .map(|_| random.next() as u32)
                .collect()
        };
        setup.submit(Stream(words));
        setup.renderer.handle(Command::ReadResource {
            context: CONTEXT,
            resource: 20,
            level: 0,
            region: rect(64, 1),
            token: case,
            bytes: 64,
        });
        setup.renderer.handle(Command::Fence { sequence: case });
        let mut completions = Vec::new();
        for _ in 0..4 {
            completions.extend(setup.renderer.take_completions());
        }
        assert_eq!(
            completions.last(),
            Some(&Completion::Fence(case)),
            "case {case}"
        );
    }
}
