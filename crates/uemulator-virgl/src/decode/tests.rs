//! Golden streams, assembled by hand the way Mesa's `virgl_encode.c` writes them, decoded into
//! the values they encode; then malformed streams, and random ones that must never panic.

// Zero fields are written out (`0 << 14`) so each packed word reads as its layout.
#![allow(clippy::identity_op)]

use super::*;
use crate::formats;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

fn header(opcode: Opcode, object: u8, length: usize) -> u32 {
    opcode as u32 | u32::from(object) << 8 | (length as u32) << 16
}

fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// One command: header and payload, as bytes.
fn command(opcode: Opcode, object: u8, payload: &[u32]) -> Vec<u8> {
    let mut words = vec![header(opcode, object, payload.len())];
    words.extend_from_slice(payload);
    bytes_of(&words)
}

fn create(object: ObjectType, payload: &[u32]) -> Vec<u8> {
    command(Opcode::CreateObject, object as u8, payload)
}

/// Golden tests compare borrowed commands against values built after the stream; leaking the
/// few small streams they make keeps each test a single expression.
fn leak<S: AsRef<[u8]>>(stream: S) -> &'static [u8] {
    Vec::leak(stream.as_ref().to_vec())
}

/// The single command a stream holds.
fn only<S: AsRef<[u8]>>(stream: S) -> Command<'static> {
    let mut all: Vec<_> = Decoder::new(leak(stream)).collect();
    assert_eq!(all.len(), 1, "{all:?}");
    all.pop().unwrap().unwrap()
}

fn only_error<S: AsRef<[u8]>>(stream: S) -> DecodeError {
    let mut all: Vec<_> = Decoder::new(stream.as_ref()).collect();
    assert_eq!(all.len(), 1, "{all:?}");
    all.pop().unwrap().unwrap_err()
}

fn kind<S: AsRef<[u8]>>(stream: S) -> ErrorKind {
    only_error(stream).kind
}

fn created<S: AsRef<[u8]>>(stream: S) -> (u32, Object<'static>) {
    match only(stream) {
        Command::CreateObject { handle, object } => (handle, object),
        other => panic!("not a create: {other:?}"),
    }
}

fn float(value: f32) -> u32 {
    value.to_bits()
}

/// TGSI text as Mesa sends it: NUL-terminated and zero-padded to a dword.
fn text_words(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect()
}

#[test]
fn nop_and_end_transfers_take_any_length() {
    assert_eq!(only(command(Opcode::Nop, 0, &[])), Command::Nop);
    assert_eq!(only(command(Opcode::Nop, 0, &[1, 2, 3])), Command::Nop);
    assert_eq!(
        only(command(Opcode::EndTransfers, 0, &[0; 9])),
        Command::EndTransfers
    );
}

#[test]
fn blend_state_unpacks_every_render_target() {
    // independent blend, alpha to coverage; logic op 12 (COPY).
    let s0 = 1 | 1 << 3;
    let s1 = 12;
    // Target 0: enabled, ADD, SRC_ALPHA (3) / INV_SRC_ALPHA (0x13), alpha ONE (1) / ZERO
    // (0x11), RGBA mask.
    let target0 = 1 | 0 << 1 | 3 << 4 | 0x13 << 9 | 0 << 14 | 1 << 17 | 0x11 << 22 | 0xf << 27;
    // Target 1: disabled, REVERSE_SUBTRACT (2) both, red and alpha only.
    let target1 = 2 << 1 | 2 << 14 | 0x9 << 27;
    let mut payload = vec![7, s0, s1, target0, target1];
    payload.extend_from_slice(&[0; 6]);
    let (handle, object) = created(create(ObjectType::Blend, &payload));
    assert_eq!(handle, 7);
    let Object::Blend(blend) = object else {
        panic!("{object:?}")
    };
    assert!(blend.independent_blend_enable && blend.alpha_to_coverage);
    assert!(!blend.logicop_enable && !blend.dither && !blend.alpha_to_one);
    assert_eq!(blend.logicop_func, 12);
    assert_eq!(
        blend.render_targets[0],
        BlendTarget {
            blend_enable: true,
            rgb_func: 0,
            rgb_src_factor: 3,
            rgb_dst_factor: 0x13,
            alpha_func: 0,
            alpha_src_factor: 1,
            alpha_dst_factor: 0x11,
            colormask: 0xf,
        }
    );
    assert_eq!(
        blend.render_targets[1],
        BlendTarget {
            rgb_func: 2,
            alpha_func: 2,
            colormask: 0x9,
            ..BlendTarget::default()
        }
    );
    assert_eq!(blend.render_targets[7], BlendTarget::default());
    assert_eq!(
        kind(create(ObjectType::Blend, &payload[..10])),
        ErrorKind::Length
    );
}

#[test]
fn rasterizer_state_unpacks_s0_and_s3() {
    // flatshade, depth clip, cull back (2), fill front line (1), fill back point (2), scissor,
    // front ccw, half pixel center, force per-sample interpolation.
    let s0 = 1 | 1 << 1 | 2 << 8 | 1 << 10 | 2 << 12 | 1 << 14 | 1 << 15 | 1 << 29 | 1 << 31;
    // Stipple pattern 0xf0f0, factor 3, clip planes 0 and 2.
    let s3 = 0xf0f0 | 3 << 16 | 0b101 << 24;
    let payload = [
        9,
        s0,
        float(4.0),
        0x5,
        s3,
        float(1.5),
        float(0.25),
        float(2.0),
        float(-1.0),
    ];
    let (_, object) = created(create(ObjectType::Rasterizer, &payload));
    assert_eq!(
        object,
        Object::Rasterizer(Rasterizer {
            flatshade: true,
            depth_clip: true,
            cull_face: 2,
            fill_front: 1,
            fill_back: 2,
            scissor: true,
            front_ccw: true,
            half_pixel_center: true,
            force_persample_interp: true,
            point_size: 4.0,
            sprite_coord_enable: 0x5,
            line_stipple_pattern: 0xf0f0,
            line_stipple_factor: 3,
            clip_plane_enable: 0b101,
            line_width: 1.5,
            offset_units: 0.25,
            offset_scale: 2.0,
            offset_clamp: -1.0,
            ..Rasterizer::default()
        })
    );
}

#[test]
fn depth_stencil_alpha_unpacks_both_faces() {
    // Depth on, writes, LEQUAL (3); alpha test GREATER (4).
    let s0 = 1 | 1 << 1 | 3 << 2 | 1 << 8 | 4 << 9;
    // Front: on, ALWAYS (7), fail KEEP, zpass REPLACE (2), zfail INCR (3), masks 0xff and 0x0f.
    let front = 1 | 7 << 1 | 0 << 4 | 2 << 7 | 3 << 10 | 0xff << 13 | 0x0f << 21;
    let back = 0;
    let (_, object) = created(create(
        ObjectType::DepthStencilAlpha,
        &[3, s0, front, back, float(0.5)],
    ));
    assert_eq!(
        object,
        Object::DepthStencilAlpha(DepthStencilAlpha {
            depth_enabled: true,
            depth_writemask: true,
            depth_func: 3,
            alpha_enabled: true,
            alpha_func: 4,
            alpha_ref_value: 0.5,
            stencil: [
                StencilFace {
                    enabled: true,
                    func: 7,
                    fail_op: 0,
                    zpass_op: 2,
                    zfail_op: 3,
                    valuemask: 0xff,
                    writemask: 0x0f,
                },
                StencilFace::default(),
            ],
        })
    );
}

const VERTEX_SHADER: &str =
    "VERT\nDCL IN[0]\nDCL OUT[0], POSITION\n  0: MOV OUT[0], IN[0]\n  1: END\n";

/// A shader in one chunk, as `virgl_encode_shader_state` writes one that fits.
fn shader_command(handle: u32, shader_type: ShaderType, text: &str, fifth: u32) -> Vec<u8> {
    let total = text.len() as u32 + 1;
    let mut payload = vec![handle, shader_type as u32, total, 42, fifth];
    payload.extend(text_words(text));
    create(ObjectType::Shader, &payload)
}

#[test]
fn a_short_shader_is_one_chunk() {
    let stream = shader_command(5, ShaderType::Vertex, VERTEX_SHADER, 0);
    let (handle, object) = created(&stream);
    let Object::Shader(chunk) = object else {
        panic!("{object:?}")
    };
    assert_eq!(chunk.shader_type, ShaderType::Vertex);
    assert_eq!(chunk.num_tokens, 42);
    assert_eq!(
        chunk.part,
        ShaderPart::Start {
            total_length: VERTEX_SHADER.len() as u32 + 1
        }
    );
    assert_eq!(chunk.stream_output, None);
    assert_eq!(chunk.compute_local_memory, None);
    assert!(chunk.text.starts_with(VERTEX_SHADER.as_bytes()));

    let shader = ShaderAssembler::new()
        .push(handle, &chunk)
        .unwrap()
        .unwrap();
    assert_eq!(
        shader,
        Shader {
            handle: 5,
            shader_type: ShaderType::Vertex,
            num_tokens: 42,
            text: String::from(VERTEX_SHADER),
            stream_output: None,
            compute_local_memory: None,
        }
    );
}

#[test]
fn stream_output_info_comes_with_the_start_chunk() {
    let text = "VERT\nEND\n";
    // Two outputs: OUT[1].xy to buffer 0 at dword 0; OUT[2].zw (start 2, two components) to
    // buffer 1 at dword 4, stream 1.
    let output0 = 1 | 0 << 8 | 2 << 10 | 0 << 13 | 0 << 16;
    let output1 = 2 | 2 << 8 | 2 << 10 | 1 << 13 | 4 << 16;
    let mut payload = vec![6, ShaderType::Vertex as u32, text.len() as u32 + 1, 10, 2];
    payload.extend_from_slice(&[2, 6, 0, 0, output0, 0, output1, 1]);
    payload.extend(text_words(text));
    let stream = create(ObjectType::Shader, &payload);
    let (handle, object) = created(&stream);
    let Object::Shader(chunk) = object else {
        panic!("{object:?}")
    };
    let declaration = chunk.stream_output.clone().unwrap();
    assert_eq!(declaration.strides, [2, 6, 0, 0]);
    let outputs: Vec<_> = declaration.outputs.collect();
    let expected = vec![
        StreamOutput {
            register_index: 1,
            num_components: 2,
            ..StreamOutput::default()
        },
        StreamOutput {
            register_index: 2,
            start_component: 2,
            num_components: 2,
            output_buffer: 1,
            destination_offset: 4,
            stream: 1,
        },
    ];
    assert_eq!(outputs, expected);
    let shader = ShaderAssembler::new()
        .push(handle, &chunk)
        .unwrap()
        .unwrap();
    assert_eq!(shader.text, text);
    assert_eq!(
        shader.stream_output,
        Some(StreamOutputInfo {
            strides: [2, 6, 0, 0],
            outputs: expected,
        })
    );

    // A count that the payload cannot hold.
    let mut short = payload[..7].to_vec();
    short[4] = 2;
    assert_eq!(kind(create(ObjectType::Shader, &short)), ErrorKind::Length);
}

#[test]
fn a_compute_shader_carries_its_local_memory_in_place_of_stream_outputs() {
    let stream = shader_command(8, ShaderType::Compute, "COMP\nEND\n", 4096);
    let (_, object) = created(&stream);
    let Object::Shader(chunk) = object else {
        panic!("{object:?}")
    };
    assert_eq!(chunk.compute_local_memory, Some(4096));
    assert_eq!(chunk.stream_output, None);
}

/// Splits a shader the way Mesa does when it does not fit: each chunk fills what is left of a
/// command buffer, and the buffer is flushed between them, so each chunk is its own stream.
fn long_shader_streams(handle: u32, text: &str, chunk_bytes: usize) -> Vec<Vec<u8>> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    let total = bytes.len() as u32;
    bytes
        .chunks(chunk_bytes)
        .enumerate()
        .map(|(index, piece)| {
            let offset_word = if index == 0 {
                total
            } else {
                (index * chunk_bytes) as u32 | 1 << 31
            };
            let mut payload = vec![handle, ShaderType::Fragment as u32, offset_word, 99, 0];
            let mut padded = piece.to_vec();
            while padded.len() % 4 != 0 {
                padded.push(0);
            }
            payload.extend(
                padded
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word)),
            );
            create(ObjectType::Shader, &payload)
        })
        .collect()
}

#[test]
fn a_long_shader_is_put_together_across_submits() {
    let mut text = String::from("FRAG\nDCL OUT[0], COLOR\n");
    for line in 0..200 {
        text.push_str(&alloc::format!("{line:4}: MOV OUT[0], IMM[0]\n"));
    }
    text.push_str("END\n");
    let streams = long_shader_streams(11, &text, 1024);
    assert!(streams.len() > 3);

    let mut assembler = ShaderAssembler::new();
    let mut whole = None;
    for (index, stream) in streams.iter().enumerate() {
        let (handle, object) = created(stream);
        let Object::Shader(chunk) = object else {
            panic!("{object:?}")
        };
        let expected_part = if index == 0 {
            ShaderPart::Start {
                total_length: text.len() as u32 + 1,
            }
        } else {
            ShaderPart::Continuation {
                offset: (index * 1024) as u32,
            }
        };
        assert_eq!(chunk.part, expected_part);
        let result = assembler.push(handle, &chunk).unwrap();
        if index + 1 < streams.len() {
            assert_eq!(result, None);
            assert_eq!(assembler.in_progress(ShaderType::Fragment), Some(11));
        } else {
            whole = result;
        }
    }
    let shader = whole.unwrap();
    assert_eq!(shader.text, text);
    assert_eq!(shader.handle, 11);
    assert_eq!(assembler.in_progress(ShaderType::Fragment), None);
}

fn chunk_of<S: AsRef<[u8]>>(stream: S) -> (u32, ShaderChunk<'static>) {
    match created(stream) {
        (handle, Object::Shader(chunk)) => (handle, chunk),
        (_, other) => panic!("{other:?}"),
    }
}

#[test]
fn the_assembler_refuses_what_virglrenderer_refuses() {
    let text = "FRAG\n".repeat(100);
    let streams = long_shader_streams(3, &text, 128);
    let (start_handle, start) = chunk_of(&streams[0]);
    let (_, second) = chunk_of(&streams[1]);
    let (_, third) = chunk_of(&streams[2]);

    let mut assembler = ShaderAssembler::new();
    assert_eq!(
        assembler.push(start_handle, &second),
        Err(AssembleError::NothingInProgress {
            shader_type: ShaderType::Fragment
        })
    );
    assert_eq!(assembler.push(start_handle, &start), Ok(None));
    assert_eq!(
        assembler.push(start_handle, &start),
        Err(AssembleError::AlreadyInProgress {
            shader_type: ShaderType::Fragment
        })
    );
    assert_eq!(
        assembler.push(4, &second),
        Err(AssembleError::WrongHandle {
            expected: 3,
            found: 4
        })
    );
    // Both refusals kept the shader in progress; skipping a chunk drops it.
    assert_eq!(assembler.in_progress(ShaderType::Fragment), Some(3));
    assert_eq!(
        assembler.push(3, &third),
        Err(AssembleError::WrongOffset {
            expected: 128,
            found: 256
        })
    );
    assert_eq!(assembler.in_progress(ShaderType::Fragment), None);

    // Another type is independent of a fragment shader in progress.
    assembler.push(start_handle, &start).unwrap();
    let vertex = shader_command(9, ShaderType::Vertex, VERTEX_SHADER, 0);
    let (handle, chunk) = chunk_of(&vertex);
    assert!(assembler.push(handle, &chunk).unwrap().is_some());
    assembler.clear();
    assert_eq!(assembler.in_progress(ShaderType::Fragment), None);

    // A start chunk with more text than it declares.
    let mut payload = vec![1, ShaderType::Vertex as u32, 4, 1, 0];
    payload.extend(text_words("VERT\nEND\n"));
    let stream = create(ObjectType::Shader, &payload);
    let (handle, chunk) = chunk_of(&stream);
    assert_eq!(assembler.push(handle, &chunk), Err(AssembleError::TooLong));

    // A declared length no Mesa produces.
    let stream = create(
        ObjectType::Shader,
        &[
            1,
            ShaderType::Vertex as u32,
            MAX_SHADER_TEXT_BYTES + 4,
            1,
            0,
            0,
        ],
    );
    let (handle, chunk) = chunk_of(&stream);
    assert_eq!(
        assembler.push(handle, &chunk),
        Err(AssembleError::TooLarge {
            total_length: MAX_SHADER_TEXT_BYTES + 4
        })
    );

    // Text that is not UTF-8.
    let stream = create(
        ObjectType::Shader,
        &[1, ShaderType::Vertex as u32, 4, 1, 0, 0x00ff_feff],
    );
    let (handle, chunk) = chunk_of(&stream);
    assert_eq!(assembler.push(handle, &chunk), Err(AssembleError::NotText));
}

#[test]
fn shader_headers_are_checked() {
    assert_eq!(
        kind(create(ObjectType::Shader, &[1, 6, 4, 1, 0])),
        ErrorKind::Value {
            field: "shader type",
            value: 6
        }
    );
    assert_eq!(
        kind(create(ObjectType::Shader, &[1, 0, 4, 1])),
        ErrorKind::Length
    );
    let mut too_many = vec![1, 0, 4, 1, 65];
    too_many.extend_from_slice(&[0; 4 + 130]);
    assert_eq!(
        kind(create(ObjectType::Shader, &too_many)),
        ErrorKind::Value {
            field: "stream output count",
            value: 65
        }
    );
}

#[test]
fn vertex_elements_are_records_of_four() {
    let payload = [
        2,
        0,
        0,
        0,
        formats::R32G32B32_FLOAT,
        12,
        1,
        1,
        formats::R8G8B8A8_UNORM,
    ];
    let (_, object) = created(create(ObjectType::VertexElements, &payload));
    let Object::VertexElements(elements) = object else {
        panic!("{object:?}")
    };
    assert_eq!(elements.len(), 2);
    assert_eq!(
        elements.collect::<Vec<_>>(),
        [
            VertexElement {
                src_offset: 0,
                instance_divisor: 0,
                vertex_buffer_index: 0,
                src_format: formats::R32G32B32_FLOAT,
            },
            VertexElement {
                src_offset: 12,
                instance_divisor: 1,
                vertex_buffer_index: 1,
                src_format: formats::R8G8B8A8_UNORM,
            },
        ]
    );
    assert_eq!(
        kind(create(ObjectType::VertexElements, &payload[..8])),
        ErrorKind::Length
    );
    assert_eq!(
        kind(create(ObjectType::VertexElements, &[2, 0, 0, 32, 0])),
        ErrorKind::Value {
            field: "vertex buffer index",
            value: 32
        }
    );
    let mut too_many = vec![2];
    too_many.extend_from_slice(&[0; 33 * 4]);
    assert_eq!(
        kind(create(ObjectType::VertexElements, &too_many)),
        ErrorKind::Length
    );
    // No elements at all is allowed.
    let (_, object) = created(create(ObjectType::VertexElements, &[2]));
    assert!(matches!(object, Object::VertexElements(elements) if elements.len() == 0));
}

#[test]
fn sampler_views_split_format_target_and_swizzle() {
    // 2D array (7), layers 1..3, levels 0..4, swizzle B G R ONE (2, 1, 0, 5).
    let format_and_target = formats::B8G8R8A8_UNORM | 7 << 24;
    let swizzle = 2 | 1 << 3 | 0 << 6 | 5 << 9;
    let payload = [4, 30, format_and_target, 1 | 3 << 16, 4 << 8, swizzle];
    let (_, object) = created(create(ObjectType::SamplerView, &payload));
    let Object::SamplerView(view) = object else {
        panic!("{object:?}")
    };
    assert_eq!(
        view,
        SamplerView {
            resource: 30,
            format: formats::B8G8R8A8_UNORM,
            target: 7,
            range: [1 | 3 << 16, 4 << 8],
            swizzle: [2, 1, 0, 5],
        }
    );
    assert_eq!(view.texture_layers(), (1, 3));
    assert_eq!(view.texture_levels(), (0, 4));
    assert_eq!(view.buffer_elements(), (1 | 3 << 16, 4 << 8));

    for bad in [0, formats::FORMAT_COUNT, 9 << 24 | 1] {
        let payload = [4, 30, bad, 0, 0, 0];
        assert!(matches!(
            kind(create(ObjectType::SamplerView, &payload)),
            ErrorKind::Value { .. }
        ));
    }
}

#[test]
fn sampler_state_unpacks_s0() {
    // Wraps CLAMP_TO_EDGE (2), REPEAT (0), MIRROR_REPEAT (4); min linear, mip nearest (0),
    // mag linear; compare on, LESS (1); seamless; anisotropy 16.
    let s0 =
        2 | 0 << 3 | 4 << 6 | 1 << 9 | 0 << 11 | 1 << 13 | 1 << 15 | 1 << 16 | 1 << 19 | 16 << 20;
    let payload = [
        5,
        s0,
        float(0.5),
        float(0.0),
        float(1000.0),
        float(1.0),
        0,
        0,
        float(1.0),
    ];
    let (_, object) = created(create(ObjectType::SamplerState, &payload));
    assert_eq!(
        object,
        Object::SamplerState(SamplerState {
            wrap_s: 2,
            wrap_t: 0,
            wrap_r: 4,
            min_img_filter: 1,
            min_mip_filter: 0,
            mag_img_filter: 1,
            compare_mode: true,
            compare_func: 1,
            seamless_cube_map: true,
            max_anisotropy: 16,
            lod_bias: 0.5,
            min_lod: 0.0,
            max_lod: 1000.0,
            border_color: [float(1.0), 0, 0, float(1.0)],
        })
    );
    let mut bad = payload;
    bad[1] = 3 << 11;
    assert_eq!(
        kind(create(ObjectType::SamplerState, &bad)),
        ErrorKind::Value {
            field: "min mip filter",
            value: 3
        }
    );
}

#[test]
fn surfaces_and_msaa_surfaces() {
    let surface = Surface {
        resource: 40,
        format: formats::B8G8R8X8_UNORM,
        level: 2,
        first_layer: 1,
        last_layer: 5,
    };
    let payload = [6, 40, formats::B8G8R8X8_UNORM, 2, 1 | 5 << 16];
    let (handle, object) = created(create(ObjectType::Surface, &payload));
    assert_eq!((handle, object), (6, Object::Surface(surface)));

    let mut msaa = payload.to_vec();
    msaa.push(4);
    let (_, object) = created(create(ObjectType::MsaaSurface, &msaa));
    assert_eq!(
        object,
        Object::MsaaSurface {
            surface,
            sample_count: 4
        }
    );
    assert_eq!(object.object_type(), ObjectType::MsaaSurface);
    assert_eq!(kind(create(ObjectType::Surface, &msaa)), ErrorKind::Length);
    assert!(matches!(
        kind(create(ObjectType::Surface, &[6, 40, 1, 0, 2])),
        ErrorKind::Value {
            field: "surface layers",
            ..
        }
    ));
    assert!(matches!(
        kind(create(
            ObjectType::Surface,
            &[6, 40, formats::FORMAT_COUNT, 0, 0]
        )),
        ErrorKind::Value {
            field: "surface format",
            ..
        }
    ));
}

#[test]
fn queries_and_streamout_targets() {
    // PIPE_QUERY_PRIMITIVES_EMITTED (6) on stream 2.
    let (_, object) = created(create(ObjectType::Query, &[12, 6 | 2 << 16, 64, 50]));
    assert_eq!(
        object,
        Object::Query(Query {
            query_type: 6,
            index: 2,
            offset: 64,
            resource: 50,
        })
    );
    let (_, object) = created(create(ObjectType::StreamoutTarget, &[13, 51, 256, 1024]));
    assert_eq!(
        object,
        Object::StreamoutTarget(StreamoutTarget {
            resource: 51,
            buffer_offset: 256,
            buffer_size: 1024,
        })
    );
}

#[test]
fn creating_needs_a_known_type_and_a_handle() {
    assert_eq!(
        kind(command(Opcode::CreateObject, 12, &[1])),
        ErrorKind::Value {
            field: "object type",
            value: 12
        }
    );
    assert_eq!(
        kind(command(Opcode::CreateObject, 0, &[1])),
        ErrorKind::Value {
            field: "object type",
            value: 0
        }
    );
    assert_eq!(
        kind(create(ObjectType::Query, &[0, 0, 0, 0])),
        ErrorKind::Value {
            field: "object handle",
            value: 0
        }
    );
    assert_eq!(
        kind(command(Opcode::CreateObject, ObjectType::Query as u8, &[])),
        ErrorKind::Length
    );
}

#[test]
fn bind_and_destroy_objects() {
    assert_eq!(
        only(command(Opcode::BindObject, ObjectType::Blend as u8, &[7])),
        Command::BindObject {
            object_type: ObjectType::Blend,
            handle: 7
        }
    );
    assert_eq!(
        only(command(
            Opcode::BindObject,
            ObjectType::VertexElements as u8,
            &[0]
        )),
        Command::BindObject {
            object_type: ObjectType::VertexElements,
            handle: 0
        }
    );
    assert!(matches!(
        kind(command(Opcode::BindObject, ObjectType::Shader as u8, &[7])),
        ErrorKind::Value {
            field: "bound object type",
            ..
        }
    ));
    assert_eq!(
        only(command(
            Opcode::DestroyObject,
            ObjectType::SamplerView as u8,
            &[9]
        )),
        Command::DestroyObject {
            object_type: ObjectType::SamplerView,
            handle: 9
        }
    );
    assert_eq!(
        kind(command(
            Opcode::DestroyObject,
            ObjectType::Blend as u8,
            &[9, 9]
        )),
        ErrorKind::Length
    );
}

#[test]
fn viewports_and_scissors() {
    let stream = command(
        Opcode::SetViewportState,
        0,
        &[
            0,
            float(640.0),
            float(-400.0),
            float(0.5),
            float(640.0),
            float(400.0),
            float(0.5),
        ],
    );
    let Command::SetViewportState {
        start_slot,
        viewports,
    } = only(&stream)
    else {
        panic!()
    };
    assert_eq!(start_slot, 0);
    assert_eq!(
        viewports.collect::<Vec<_>>(),
        [Viewport {
            scale: [640.0, -400.0, 0.5],
            translate: [640.0, 400.0, 0.5],
        }]
    );
    assert_eq!(
        kind(command(Opcode::SetViewportState, 0, &[0, 1, 2])),
        ErrorKind::Length
    );
    assert!(matches!(
        kind(command(
            Opcode::SetViewportState,
            0,
            &[16, 0, 0, 0, 0, 0, 0]
        )),
        ErrorKind::Value {
            field: "start slot",
            ..
        }
    ));

    let stream = command(
        Opcode::SetScissorState,
        0,
        &[1, 10 | 20 << 16, 1280 | 800 << 16],
    );
    let Command::SetScissorState {
        start_slot,
        scissors,
    } = only(&stream)
    else {
        panic!()
    };
    assert_eq!(start_slot, 1);
    assert_eq!(
        scissors.collect::<Vec<_>>(),
        [Scissor {
            min_x: 10,
            min_y: 20,
            max_x: 1280,
            max_y: 800,
        }]
    );
    assert!(matches!(
        kind(command(Opcode::SetScissorState, 0, &[16])),
        ErrorKind::Value { .. }
    ));
    assert_eq!(
        kind(command(Opcode::SetScissorState, 0, &[0, 1])),
        ErrorKind::Length
    );
}

#[test]
fn framebuffer_state() {
    let Command::SetFramebufferState {
        depth_stencil_surface,
        color_surfaces,
    } = only(command(Opcode::SetFramebufferState, 0, &[2, 9, 7, 0]))
    else {
        panic!()
    };
    assert_eq!(depth_stencil_surface, 9);
    assert_eq!(color_surfaces.to_vec(), [7, 0]);
    // The count must match the length and stay within eight.
    assert_eq!(
        kind(command(Opcode::SetFramebufferState, 0, &[2, 9, 7])),
        ErrorKind::Length
    );
    let mut nine = vec![9, 0];
    nine.extend_from_slice(&[1; 9]);
    assert_eq!(
        kind(command(Opcode::SetFramebufferState, 0, &nine)),
        ErrorKind::Length
    );
    assert_eq!(
        only(command(
            Opcode::SetFramebufferStateNoAttach,
            0,
            &[1280 | 800 << 16, 1 | 4 << 16]
        )),
        Command::SetFramebufferStateNoAttach {
            width: 1280,
            height: 800,
            layers: 1,
            samples: 4
        }
    );
}

#[test]
fn vertex_and_index_buffers() {
    let Command::SetVertexBuffers(buffers) = only(command(
        Opcode::SetVertexBuffers,
        0,
        &[16, 0, 60, 8, 32, 61],
    )) else {
        panic!()
    };
    assert_eq!(
        buffers.collect::<Vec<_>>(),
        [
            VertexBuffer {
                stride: 16,
                offset: 0,
                resource: 60
            },
            VertexBuffer {
                stride: 8,
                offset: 32,
                resource: 61
            },
        ]
    );
    assert_eq!(
        kind(command(Opcode::SetVertexBuffers, 0, &[16, 0])),
        ErrorKind::Length
    );
    assert_eq!(
        only(command(Opcode::SetIndexBuffer, 0, &[62, 2, 128])),
        Command::SetIndexBuffer {
            resource: 62,
            index_size: 2,
            offset: 128
        }
    );
    assert_eq!(
        only(command(Opcode::SetIndexBuffer, 0, &[0])),
        Command::SetIndexBuffer {
            resource: 0,
            index_size: 0,
            offset: 0
        }
    );
    assert_eq!(
        kind(command(Opcode::SetIndexBuffer, 0, &[62, 2])),
        ErrorKind::Length
    );
}

#[test]
fn clear_carries_a_double_depth() {
    let depth = 0.75f64.to_bits();
    let stream = command(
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
            0x80,
        ],
    );
    assert_eq!(
        only(&stream),
        Command::Clear(Clear {
            buffers: CLEAR_COLOR0 | CLEAR_DEPTH,
            color: [float(1.0), 0, 0, float(1.0)],
            depth: 0.75,
            stencil: 0x80,
        })
    );
}

#[test]
fn draws_in_all_three_sizes() {
    // An indexed triangle list (4) of 36 indices, 2 instances, restart at 0xffff.
    let base = [0, 36, 4, 1, 2, (-4i32) as u32, 0, 1, 0xffff, 0, 23, 0];
    let draw = DrawInfo {
        start: 0,
        count: 36,
        mode: 4,
        indexed: true,
        instance_count: 2,
        index_bias: -4,
        start_instance: 0,
        primitive_restart: true,
        restart_index: 0xffff,
        min_index: 0,
        max_index: 23,
        count_from_stream_output: 0,
        tessellation: None,
        indirect: None,
    };
    assert_eq!(
        only(command(Opcode::DrawVbo, 0, &base)),
        Command::DrawVbo(draw)
    );

    let mut tess = base.to_vec();
    tess.extend_from_slice(&[3, 1]);
    let tessellation = Some(DrawTessellation {
        vertices_per_patch: 3,
        draw_id: 1,
    });
    assert_eq!(
        only(command(Opcode::DrawVbo, 0, &tess)),
        Command::DrawVbo(DrawInfo {
            tessellation,
            ..draw
        })
    );

    let mut indirect = tess.clone();
    indirect.extend_from_slice(&[70, 16, 20, 4, 0, 71]);
    assert_eq!(
        only(command(Opcode::DrawVbo, 0, &indirect)),
        Command::DrawVbo(DrawInfo {
            tessellation,
            indirect: Some(IndirectDraw {
                resource: 70,
                offset: 16,
                stride: 20,
                draw_count: 4,
                draw_count_offset: 0,
                draw_count_resource: 71,
            }),
            ..draw
        })
    );
    assert_eq!(
        kind(command(Opcode::DrawVbo, 0, &indirect[..13])),
        ErrorKind::Length
    );
}

#[test]
fn inline_writes_borrow_their_data() {
    let transfer = [80, 0, 2, 64, 0, 4, 8, 0, 16, 1, 1];
    let mut payload = transfer.to_vec();
    payload.extend_from_slice(&[0x0403_0201, 0x0807_0605]);
    let stream = command(Opcode::ResourceInlineWrite, 0, &payload);
    assert_eq!(
        only(&stream),
        Command::ResourceInlineWrite {
            transfer: TransferBox {
                resource: 80,
                level: 0,
                usage: 2,
                stride: 64,
                layer_stride: 0,
                region: Box3 {
                    x: 4,
                    y: 8,
                    z: 0,
                    width: 16,
                    height: 1,
                    depth: 1
                },
            },
            data: &[1, 2, 3, 4, 5, 6, 7, 8],
        }
    );
    assert_eq!(
        kind(command(Opcode::ResourceInlineWrite, 0, &transfer)),
        ErrorKind::Length
    );
}

#[test]
fn sampler_views_and_states_by_slot() {
    let Command::SetSamplerViews {
        shader_type,
        start_slot,
        views,
    } = only(command(Opcode::SetSamplerViews, 0, &[1, 2, 14, 0, 15]))
    else {
        panic!()
    };
    assert_eq!(
        (shader_type, start_slot, views.to_vec()),
        (ShaderType::Fragment, 2, vec![14, 0, 15])
    );
    assert!(matches!(
        kind(command(Opcode::SetSamplerViews, 0, &[1, 127, 14, 15])),
        ErrorKind::Value {
            field: "start slot",
            ..
        }
    ));
    assert!(matches!(
        kind(command(Opcode::SetSamplerViews, 0, &[7, 0])),
        ErrorKind::Value {
            field: "shader type",
            ..
        }
    ));
    let Command::BindSamplerStates {
        shader_type,
        start_slot,
        states,
    } = only(command(Opcode::BindSamplerStates, 0, &[0, 0, 16]))
    else {
        panic!()
    };
    assert_eq!(
        (shader_type, start_slot, states.to_vec()),
        (ShaderType::Vertex, 0, vec![16])
    );
    assert!(matches!(
        kind(command(Opcode::BindSamplerStates, 0, &[0, 32, 16])),
        ErrorKind::Value { .. }
    ));
}

#[test]
fn constant_and_uniform_buffers() {
    let Command::SetConstantBuffer {
        shader_type,
        index,
        data,
    } = only(command(
        Opcode::SetConstantBuffer,
        0,
        &[0, 0, float(1.0), float(2.0)],
    ))
    else {
        panic!()
    };
    assert_eq!((shader_type, index), (ShaderType::Vertex, 0));
    assert_eq!(data.to_vec(), [float(1.0), float(2.0)]);
    assert_eq!(data.as_bytes(), bytes_of(&[float(1.0), float(2.0)]));
    assert_eq!(
        only(command(Opcode::SetUniformBuffer, 0, &[1, 3, 256, 64, 90])),
        Command::SetUniformBuffer {
            shader_type: ShaderType::Fragment,
            index: 3,
            offset: 256,
            length: 64,
            resource: 90,
        }
    );
    assert!(matches!(
        kind(command(Opcode::SetUniformBuffer, 0, &[1, 32, 0, 0, 0])),
        ErrorKind::Value {
            field: "uniform buffer index",
            ..
        }
    ));
}

#[test]
fn small_state_commands() {
    assert_eq!(
        only(command(Opcode::SetStencilRef, 0, &[0x12 | 0x34 << 8])),
        Command::SetStencilRef {
            front: 0x12,
            back: 0x34
        }
    );
    assert_eq!(
        only(command(
            Opcode::SetBlendColor,
            0,
            &[float(0.1), float(0.2), float(0.3), float(0.4)]
        )),
        Command::SetBlendColor([0.1, 0.2, 0.3, 0.4])
    );
    let stipple: Vec<u32> = (0..32).map(|row| 0xaaaa_5555 ^ row).collect();
    let Command::SetPolygonStipple(rows) = only(command(Opcode::SetPolygonStipple, 0, &stipple))
    else {
        panic!()
    };
    assert_eq!(rows.as_slice(), stipple.as_slice());
    let planes: Vec<u32> = (0..32).map(|index| float(index as f32)).collect();
    let Command::SetClipState(clip) = only(command(Opcode::SetClipState, 0, &planes)) else {
        panic!()
    };
    assert_eq!(clip[0], [0.0, 1.0, 2.0, 3.0]);
    assert_eq!(clip[7], [28.0, 29.0, 30.0, 31.0]);
    assert_eq!(
        only(command(Opcode::SetSampleMask, 0, &[0xf])),
        Command::SetSampleMask(0xf)
    );
    assert_eq!(
        only(command(Opcode::SetMinSamples, 0, &[4])),
        Command::SetMinSamples(4)
    );
    assert_eq!(
        only(command(
            Opcode::SetTessState,
            0,
            &[
                float(1.0),
                float(2.0),
                float(3.0),
                float(4.0),
                float(5.0),
                float(6.0)
            ]
        )),
        Command::SetTessState {
            outer: [1.0, 2.0, 3.0, 4.0],
            inner: [5.0, 6.0]
        }
    );
    assert_eq!(
        only(command(Opcode::MemoryBarrier, 0, &[0x30])),
        Command::MemoryBarrier { flags: 0x30 }
    );
    assert_eq!(
        only(command(Opcode::TextureBarrier, 0, &[1])),
        Command::TextureBarrier { flags: 1 }
    );
    assert_eq!(
        only(command(Opcode::SetTweaks, 0, &[0, 1])),
        Command::SetTweaks { id: 0, value: 1 }
    );
}

#[test]
fn blit_and_copy_region() {
    // Colour mask (0xf), linear filter (1), scissor on.
    let s0 = 0xf | 1 << 8 | 1 << 10;
    let payload = [
        s0,
        5 | 6 << 16,
        100 | 200 << 16,
        // Destination.
        20,
        0,
        formats::B8G8R8X8_UNORM,
        0,
        0,
        0,
        1280,
        800,
        1,
        // Source.
        21,
        1,
        formats::B8G8R8A8_UNORM,
        0,
        0,
        0,
        640,
        400,
        1,
    ];
    assert_eq!(
        only(command(Opcode::Blit, 0, &payload)),
        Command::Blit(Blit {
            mask: 0xf,
            filter: 1,
            scissor_enable: true,
            render_condition_enable: false,
            alpha_blend: false,
            scissor: Scissor {
                min_x: 5,
                min_y: 6,
                max_x: 100,
                max_y: 200
            },
            destination: BlitSurface {
                resource: 20,
                level: 0,
                format: formats::B8G8R8X8_UNORM,
                region: Box3 {
                    width: 1280,
                    height: 800,
                    depth: 1,
                    ..Box3::default()
                },
            },
            source: BlitSurface {
                resource: 21,
                level: 1,
                format: formats::B8G8R8A8_UNORM,
                region: Box3 {
                    width: 640,
                    height: 400,
                    depth: 1,
                    ..Box3::default()
                },
            },
        })
    );
    assert_eq!(
        only(command(
            Opcode::ResourceCopyRegion,
            0,
            &[30, 0, 1, 2, 0, 31, 0, 3, 4, 0, 16, 8, 1]
        )),
        Command::ResourceCopyRegion(CopyRegion {
            destination_resource: 30,
            destination_level: 0,
            destination_x: 1,
            destination_y: 2,
            destination_z: 0,
            source_resource: 31,
            source_level: 0,
            source_region: Box3 {
                x: 3,
                y: 4,
                z: 0,
                width: 16,
                height: 8,
                depth: 1
            },
        })
    );
}

#[test]
fn queries_and_conditions() {
    assert_eq!(
        only(command(Opcode::BeginQuery, 0, &[12])),
        Command::BeginQuery { query: 12 }
    );
    assert_eq!(
        only(command(Opcode::EndQuery, 0, &[12])),
        Command::EndQuery { query: 12 }
    );
    assert_eq!(
        only(command(Opcode::GetQueryResult, 0, &[12, 1])),
        Command::GetQueryResult {
            query: 12,
            wait: true
        }
    );
    assert_eq!(
        only(command(
            Opcode::GetQueryResultQbo,
            0,
            &[12, 55, 0, 3, 8, u32::MAX]
        )),
        Command::GetQueryResultQbo(QueryResultQbo {
            query: 12,
            resource: 55,
            wait: false,
            result_type: 3,
            offset: 8,
            index: -1,
        })
    );
    assert_eq!(
        only(command(Opcode::SetRenderCondition, 0, &[12, 3, 1])),
        Command::SetRenderCondition {
            query: 12,
            condition: true,
            mode: 1
        }
    );
}

#[test]
fn streamout_targets() {
    let Command::SetStreamoutTargets {
        append_bitmask,
        targets,
    } = only(command(Opcode::SetStreamoutTargets, 0, &[0b10, 13, 14]))
    else {
        panic!()
    };
    assert_eq!((append_bitmask, targets.to_vec()), (0b10, vec![13, 14]));
    assert_eq!(
        kind(command(Opcode::SetStreamoutTargets, 0, &[0; 18])),
        ErrorKind::Length
    );
}

#[test]
fn sub_contexts_and_shader_binding() {
    assert_eq!(
        only(command(Opcode::CreateSubContext, 0, &[1])),
        Command::CreateSubContext(1)
    );
    assert_eq!(
        only(command(Opcode::SetSubContext, 0, &[1])),
        Command::SetSubContext(1)
    );
    assert_eq!(
        only(command(Opcode::DestroySubContext, 0, &[1])),
        Command::DestroySubContext(1)
    );
    assert_eq!(
        only(command(Opcode::BindShader, 0, &[5, 1])),
        Command::BindShader {
            handle: 5,
            shader_type: ShaderType::Fragment
        }
    );
    assert_eq!(
        only(command(Opcode::LinkShader, 0, &[5, 6, 0, 0, 0, 0])),
        Command::LinkShader {
            handles: [5, 6, 0, 0, 0, 0]
        }
    );
}

#[test]
fn shader_resources_and_compute() {
    let Command::SetShaderBuffers {
        shader_type,
        start_slot,
        buffers,
    } = only(command(
        Opcode::SetShaderBuffers,
        0,
        &[5, 1, 0, 256, 100, 0, 0, 0],
    ))
    else {
        panic!()
    };
    assert_eq!((shader_type, start_slot), (ShaderType::Compute, 1));
    assert_eq!(
        buffers.collect::<Vec<_>>(),
        [
            BufferBinding {
                offset: 0,
                length: 256,
                resource: 100
            },
            BufferBinding::default()
        ]
    );
    let Command::SetShaderImages { images, .. } = only(command(
        Opcode::SetShaderImages,
        0,
        &[1, 0, formats::R32_FLOAT, 2, 0, 0, 101],
    )) else {
        panic!()
    };
    assert_eq!(
        images.collect::<Vec<_>>(),
        [ImageBinding {
            format: formats::R32_FLOAT,
            access: 2,
            layer_or_offset: 0,
            level_or_size: 0,
            resource: 101,
        }]
    );
    let Command::SetAtomicBuffers {
        start_slot,
        buffers,
    } = only(command(Opcode::SetAtomicBuffers, 0, &[0, 4, 4, 102]))
    else {
        panic!()
    };
    assert_eq!(start_slot, 0);
    assert_eq!(
        buffers.collect::<Vec<_>>(),
        [BufferBinding {
            offset: 4,
            length: 4,
            resource: 102
        }]
    );
    assert!(matches!(
        kind(command(Opcode::SetShaderBuffers, 0, &[5, 32, 0, 0, 0])),
        ErrorKind::Value { .. }
    ));
    assert_eq!(
        kind(command(Opcode::SetShaderImages, 0, &[5, 0, 0])),
        ErrorKind::Length
    );
    assert_eq!(
        only(command(Opcode::LaunchGrid, 0, &[8, 8, 1, 16, 16, 1, 0, 0])),
        Command::LaunchGrid(LaunchGrid {
            block: [8, 8, 1],
            grid: [16, 16, 1],
            indirect_resource: 0,
            indirect_offset: 0,
        })
    );
}

#[test]
fn strings_stop_where_they_should() {
    let flags = bytes_of(&[
        u32::from_le_bytes(*b"tgsi"),
        u32::from_le_bytes(*b"\0\0\0\0"),
    ]);
    let mut stream = vec![];
    stream.extend_from_slice(&header(Opcode::SetDebugFlags, 0, 2).to_le_bytes());
    stream.extend_from_slice(&flags);
    assert_eq!(only(&stream), Command::SetDebugFlags(b"tgsi"));
    assert_eq!(
        only(command(
            Opcode::SetDebugFlags,
            0,
            &[u32::from_le_bytes(*b"ab\0\0")]
        )),
        Command::SetDebugFlags(b"ab")
    );

    let marker = command(
        Opcode::SendStringMarker,
        0,
        &[
            5,
            u32::from_le_bytes(*b"hell"),
            u32::from_le_bytes(*b"o\0\0\0"),
        ],
    );
    assert_eq!(only(&marker), Command::SendStringMarker(b"hello"));
    assert_eq!(
        kind(command(Opcode::SendStringMarker, 0, &[9, 0])),
        ErrorKind::Value {
            field: "string length",
            value: 9
        }
    );
}

#[test]
fn transfers_in_the_stream() {
    let transfer = TransferBox {
        resource: 80,
        level: 1,
        usage: 0,
        stride: 0,
        layer_stride: 0,
        region: Box3 {
            x: 0,
            y: 0,
            z: 0,
            width: 64,
            height: 64,
            depth: 1,
        },
    };
    let words = [80, 1, 0, 0, 0, 0, 0, 0, 64, 64, 1];
    let mut payload = words.to_vec();
    payload.extend_from_slice(&[4096, 2]);
    assert_eq!(
        only(command(Opcode::Transfer3d, 0, &payload)),
        Command::Transfer3d {
            transfer,
            data_offset: 4096,
            direction: TransferDirection::FromHost
        }
    );
    payload[12] = 3;
    assert_eq!(
        kind(command(Opcode::Transfer3d, 0, &payload)),
        ErrorKind::Value {
            field: "transfer direction",
            value: 3
        }
    );

    let mut copy = words.to_vec();
    copy.extend_from_slice(&[81, 512, 1]);
    assert_eq!(
        only(command(Opcode::CopyTransfer3d, 0, &copy)),
        Command::CopyTransfer3d {
            transfer,
            staging_resource: 81,
            staging_offset: 512,
            synchronized: true,
            direction: TransferDirection::ToHost,
        }
    );
    copy[13] = 0b11;
    assert!(matches!(
        only(command(Opcode::CopyTransfer3d, 0, &copy)),
        Command::CopyTransfer3d {
            direction: TransferDirection::FromHost,
            ..
        }
    ));
}

#[test]
fn texture_and_surface_clears() {
    assert_eq!(
        only(command(
            Opcode::ClearTexture,
            0,
            &[90, 0, 1, 2, 0, 3, 4, 1, 0xff00_00ff, 0, 0, 0]
        )),
        Command::ClearTexture {
            resource: 90,
            level: 0,
            region: Box3 {
                x: 1,
                y: 2,
                z: 0,
                width: 3,
                height: 4,
                depth: 1
            },
            data: [0xff00_00ff, 0, 0, 0],
        }
    );
    // Render condition on, depth and stencil (0b11).
    assert_eq!(
        only(command(
            Opcode::ClearSurface,
            0,
            &[1 | 0b11 << 1, 6, 0, 0, 0, 0, 10, 20, 30, 40]
        )),
        Command::ClearSurface(ClearSurface {
            render_condition_enable: true,
            buffers: 0b11,
            surface: 6,
            color: [0; 4],
            x: 10,
            y: 20,
            width: 30,
            height: 40,
        })
    );
}

#[test]
fn pipe_resources_and_queries_about_them() {
    assert_eq!(
        only(command(
            Opcode::PipeResourceCreate,
            0,
            &[2, formats::B8G8R8A8_UNORM, 0xa, 256, 256, 1, 1, 0, 0, 0, 77]
        )),
        Command::PipeResourceCreate(PipeResourceCreate {
            target: 2,
            format: formats::B8G8R8A8_UNORM,
            bind: 0xa,
            width: 256,
            height: 256,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: 0,
            blob_id: 77,
        })
    );
    let Command::PipeResourceSetType(set_type) = only(command(
        Opcode::PipeResourceSetType,
        0,
        &[
            91,
            formats::Y8_U8V8_420_UNORM,
            2,
            64,
            64,
            0,
            0x0000_0001,
            0x0100_0000,
            64,
            0,
            64,
            4096,
        ],
    )) else {
        panic!()
    };
    assert_eq!(set_type.resource, 91);
    assert_eq!(set_type.modifier, 0x0100_0000_0000_0001);
    assert_eq!(
        set_type.planes.collect::<Vec<_>>(),
        [
            Plane {
                stride: 64,
                offset: 0
            },
            Plane {
                stride: 64,
                offset: 4096
            }
        ]
    );
    assert_eq!(
        kind(command(Opcode::PipeResourceSetType, 0, &[0; 8])),
        ErrorKind::Length
    );
    assert_eq!(
        kind(command(Opcode::PipeResourceSetType, 0, &[0; 9])),
        ErrorKind::Length
    );
    assert_eq!(
        only(command(Opcode::GetMemoryInfo, 0, &[92])),
        Command::GetMemoryInfo { resource: 92 }
    );
    assert_eq!(
        only(command(Opcode::GetPipeResourceLayout, 0, &[93, 94])),
        Command::GetPipeResourceLayout {
            output: 93,
            resource: 94
        }
    );
    assert_eq!(
        only(command(Opcode::QueryGbmFormatModifier, 0, &[95])),
        Command::QueryGbmFormatModifier { resource: 95 }
    );
}

#[test]
fn video_commands_are_skipped_by_length() {
    let mut stream = command(Opcode::CreateVideoCodec, 0, &[1, 2, 3, 4, 5, 6, 7, 8]);
    stream.extend(command(Opcode::Nop, 0, &[]));
    let all: Vec<_> = Decoder::new(&stream).collect();
    assert_eq!(
        all,
        [
            Ok(Command::Video {
                opcode: Opcode::CreateVideoCodec
            }),
            Ok(Command::Nop)
        ]
    );
    for opcode in 0..=u8::MAX {
        let Some(opcode) = Opcode::from_u8(opcode) else {
            continue;
        };
        if opcode.is_video() {
            assert_eq!(only(command(opcode, 0, &[0; 3])), Command::Video { opcode });
        }
    }
}

#[test]
fn opcode_numbers_match_the_header() {
    assert_eq!(Opcode::from_u8(52), Some(Opcode::LinkShader));
    assert_eq!(Opcode::from_u8(53), Some(Opcode::CreateVideoCodec));
    assert_eq!(Opcode::from_u8(61), Some(Opcode::EndFrame));
    assert_eq!(Opcode::from_u8(64), Some(Opcode::QueryGbmFormatModifier));
    assert_eq!(Opcode::from_u8(65), None);
    for value in 0..=64u8 {
        assert_eq!(
            Opcode::from_u8(value).map(|opcode| opcode as u8),
            Some(value)
        );
    }
}

#[test]
fn a_truncated_command_ends_the_stream() {
    let mut stream = command(Opcode::SetSampleMask, 0, &[1]);
    // Claims four dwords, has two.
    stream.extend(bytes_of(&[header(Opcode::Clear, 0, 4), 0, 0]));
    let mut decoder = Decoder::new(&stream);
    assert_eq!(decoder.next(), Some(Ok(Command::SetSampleMask(1))));
    let error = decoder.next().unwrap().unwrap_err();
    assert_eq!(
        error,
        DecodeError {
            offset: 8,
            opcode: Opcode::Clear as u8,
            length: 4,
            kind: ErrorKind::Truncated
        }
    );
    assert!(error.is_fatal());
    assert_eq!(decoder.next(), None);
    assert_eq!(decoder.next(), None);
}

#[test]
fn a_bad_command_is_skipped_and_decoding_goes_on() {
    let mut stream = bytes_of(&[200 | 2 << 16, 0xdead, 0xbeef]);
    stream.extend(command(Opcode::SetSampleMask, 0, &[1, 2]));
    stream.extend(command(Opcode::SetSampleMask, 0, &[3]));
    let all: Vec<_> = Decoder::new(&stream).collect();
    assert_eq!(all.len(), 3);
    assert_eq!(
        all[0],
        Err(DecodeError {
            offset: 0,
            opcode: 200,
            length: 2,
            kind: ErrorKind::UnknownOpcode
        })
    );
    assert_eq!(all[1].clone().unwrap_err().kind, ErrorKind::Length);
    assert!(!all[1].clone().unwrap_err().is_fatal());
    assert_eq!(all[2], Ok(Command::SetSampleMask(3)));
}

#[test]
fn a_trailing_partial_dword_is_ignored() {
    let mut stream = command(Opcode::SetSampleMask, 0, &[1]);
    stream.extend_from_slice(&[1, 2, 3]);
    assert_eq!(only(&stream), Command::SetSampleMask(1));
    assert_eq!(Decoder::new(&[]).next(), None);
    assert_eq!(Decoder::new(&[7, 0]).next(), None);
}

#[test]
fn errors_print_where_they_happened() {
    let error = only_error(command(Opcode::SetSampleMask, 0, &[]));
    assert_eq!(
        alloc::format!("{error}"),
        "virgl command 24 (0 dwords) at byte 0: wrong length"
    );
}

/// A frame shaped like M0's `eglclear` (`docs/plans/25-gpu-3d.md`, "What M0 built"): Mesa's
/// sub-context set at the head of the buffer, a surface on the scanout resource, the
/// framebuffer with its no-attachment size, and the clear. Synthetic, not a capture.
#[test]
fn an_eglclear_frame_decodes_in_order() {
    const SCANOUT: u32 = 2;
    let red = float(1.0);
    let mut stream = vec![];
    stream.extend(command(Opcode::CreateSubContext, 0, &[1]));
    stream.extend(command(Opcode::SetSubContext, 0, &[1]));
    stream.extend(create(
        ObjectType::Surface,
        &[3, SCANOUT, formats::B8G8R8X8_UNORM, 0, 0],
    ));
    stream.extend(command(Opcode::SetFramebufferState, 0, &[1, 0, 3]));
    stream.extend(command(
        Opcode::SetFramebufferStateNoAttach,
        0,
        &[1280 | 800 << 16, 1],
    ));
    stream.extend(command(
        Opcode::Clear,
        0,
        &[CLEAR_COLOR0, red, 0, 0, red, 0, 0, 0],
    ));
    let commands: Vec<_> = Decoder::new(&stream).map(Result::unwrap).collect();
    assert_eq!(commands.len(), 6);
    assert_eq!(commands[0], Command::CreateSubContext(1));
    assert_eq!(commands[1], Command::SetSubContext(1));
    assert_eq!(
        commands[2],
        Command::CreateObject {
            handle: 3,
            object: Object::Surface(Surface {
                resource: SCANOUT,
                format: formats::B8G8R8X8_UNORM,
                level: 0,
                first_layer: 0,
                last_layer: 0,
            })
        }
    );
    let Command::SetFramebufferState { color_surfaces, .. } = &commands[3] else {
        panic!()
    };
    assert_eq!(color_surfaces.to_vec(), [3]);
    assert_eq!(
        commands[4],
        Command::SetFramebufferStateNoAttach {
            width: 1280,
            height: 800,
            layers: 1,
            samples: 0
        }
    );
    assert_eq!(
        commands[5],
        Command::Clear(Clear {
            buffers: CLEAR_COLOR0,
            color: [red, 0, 0, red],
            depth: 0.0,
            stencil: 0,
        })
    );
}

/// Marsaglia's xorshift: enough randomness to shake the decoder, no dependency.
struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }
}

/// Decodes everything, touching every borrowed part and pushing shaders through an assembler,
/// so a bad length or slice anywhere would panic here. Returns how many commands decoded.
fn shake(stream: &[u8], assembler: &mut ShaderAssembler) -> usize {
    let mut decoded = 0;
    for result in Decoder::new(stream) {
        let Ok(command) = result else { continue };
        decoded += 1;
        let _ = alloc::format!("{command:?}");
        match command {
            Command::CreateObject {
                handle,
                object: Object::Shader(chunk),
            } => {
                let _ = assembler.push(handle, &chunk);
            }
            Command::CreateObject {
                object: Object::SamplerView(view),
                ..
            } => {
                let _ = (view.texture_layers(), view.texture_levels());
            }
            Command::SetVertexBuffers(records) => {
                assert_eq!(records.clone().count(), records.len());
            }
            _ => {}
        }
    }
    decoded
}

#[test]
fn random_streams_never_panic() {
    let mut random = Xorshift(0x9e37_79b9_7f4a_7c15);
    let mut assembler = ShaderAssembler::new();
    for _ in 0..4000 {
        let length = random.below(256) as usize;
        let stream: Vec<u8> = (0..length).map(|_| random.next() as u8).collect();
        shake(&stream, &mut assembler);
    }
}

#[test]
fn random_well_framed_commands_never_panic() {
    // Real opcodes and object types with short, plausible lengths, so most commands get past
    // the framing and into the field checks.
    let mut random = Xorshift(0x2545_f491_4f6c_dd1d);
    let mut assembler = ShaderAssembler::new();
    let mut decoded = 0;
    for _ in 0..4000 {
        let mut words = vec![];
        for _ in 0..random.below(12) {
            let opcode = random.below(68) as u32;
            let object = random.below(13) as u32;
            let length = random.below(24) as u32;
            words.push(opcode | object << 8 | length << 16);
            for _ in 0..length {
                // Small values hit the valid ranges; large ones the limits.
                let word = match random.below(4) {
                    0 => random.below(4) as u32,
                    1 => random.below(64) as u32,
                    2 => 1 << random.below(32),
                    _ => random.next() as u32,
                };
                words.push(word);
            }
        }
        decoded += shake(&bytes_of(&words), &mut assembler);
    }
    // About 6,300 with this seed: enough get through to exercise the decoders, not just the
    // length checks.
    assert!(decoded > 5_000);
}

#[test]
fn mutated_real_streams_never_panic() {
    let mut original = vec![];
    original.extend(shader_command(5, ShaderType::Vertex, VERTEX_SHADER, 0));
    original.extend(command(
        Opcode::DrawVbo,
        0,
        &[0, 3, 4, 0, 1, 0, 0, 0, 0, 0, 2, 0],
    ));
    original.extend(command(Opcode::SetVertexBuffers, 0, &[16, 0, 60]));
    original.extend(create(ObjectType::SamplerView, &[4, 30, 1, 0, 0, 0]));
    for stream in long_shader_streams(11, &"FRAG\n".repeat(80), 64) {
        original.extend(stream);
    }
    let mut random = Xorshift(0x1234_5678_9abc_def1);
    let mut assembler = ShaderAssembler::new();
    for _ in 0..4000 {
        let mut stream = original.clone();
        for _ in 0..1 + random.below(8) {
            let at = random.below(stream.len() as u64) as usize;
            stream[at] = random.next() as u8;
        }
        if random.below(4) == 0 {
            stream.truncate(random.below(stream.len() as u64) as usize);
        }
        shake(&stream, &mut assembler);
    }
}
