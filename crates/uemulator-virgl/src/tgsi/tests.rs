//! Golden translations of realistic shaders (`testdata/*.tgsi`, written the way Mesa's virgl
//! driver dumps them: numbered instructions, `FLT32` immediates as hex bits), their metadata,
//! the errors, and a fuzz pass over mutated text.
//!
//! The expected GLSL is checked in next to each input. After a deliberate change to the
//! output, `UPDATE_GOLDENS=1 cargo test --release -p uemulator-virgl` rewrites them; review the
//! diff as you would code, since nothing here compiles the GLSL.

extern crate std;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::names::Opcode;
use super::*;

macro_rules! testdata {
    ($name:literal) => {
        include_str!(concat!("testdata/", $name))
    };
}

fn check_golden(name: &str, actual: &str, expected: &str) {
    if std::env::var_os("UPDATE_GOLDENS").is_some() {
        let path = format!("{}/src/tgsi/testdata/{name}", env!("CARGO_MANIFEST_DIR"));
        std::fs::write(path, actual).unwrap();
        return;
    }
    assert!(
        actual == expected,
        "{name} differs from the golden (UPDATE_GOLDENS=1 rewrites it):\n{actual}"
    );
}

fn translate(text: &str, key: &ShaderKey) -> Translation {
    let shader = Shader::parse(text.as_bytes()).unwrap();
    shader.translate(key, Dialect::Gles300).unwrap()
}

fn varying(semantic: Semantic, index: u32, interpolation: Interpolation) -> Varying {
    Varying {
        semantic,
        index,
        interpolation,
        location: InterpolationLocation::Center,
    }
}

fn translate_error(text: &str) -> Error {
    match Shader::parse(text.as_bytes()) {
        Ok(shader) => shader
            .translate(&ShaderKey::default(), Dialect::Gles300)
            .unwrap_err(),
        Err(error) => error,
    }
}

#[test]
fn the_opcode_table_follows_the_enum() {
    // `Opcode::info` indexes the table by discriminant.
    for (index, info) in OPCODE_SAMPLES.iter().enumerate() {
        assert_eq!(info.info().opcode, *info, "{index}");
    }
    assert_eq!(
        Opcode::from_name("mov").map(|info| info.opcode),
        Some(Opcode::Mov)
    );
    assert_eq!(
        Opcode::from_name("DDX_FINE").map(|info| info.opcode),
        Some(Opcode::DdxFine)
    );
    assert_eq!(Opcode::Txd.info().sources, 4);
    assert!(Opcode::from_name("LIT").is_none());
}

const OPCODE_SAMPLES: &[Opcode] = &[
    Opcode::Arl,
    Opcode::Mov,
    Opcode::Tex,
    Opcode::KillIf,
    Opcode::End,
    Opcode::Endswitch,
    Opcode::Sample,
    Opcode::Gather4,
    Opcode::Ucmp,
    Opcode::Tex2,
    Opcode::Umsb,
    Opcode::Ddiv,
];

#[test]
fn kmscube_vertex_shader() {
    let translation = translate(testdata!("kmscube_vs.tgsi"), &ShaderKey::default());
    check_golden(
        "kmscube_vs.glsl",
        &translation.glsl,
        testdata!("kmscube_vs.glsl"),
    );
    let info = &translation.info;
    assert_eq!(info.stage, Stage::Vertex);
    assert_eq!(info.constant_vectors, 11);
    assert_eq!(info.constant_uniform, "vs_const");
    assert_eq!(info.attributes.len(), 3);
    assert!(
        info.attributes
            .iter()
            .all(|attribute| attribute.kind == AttributeKind::Float)
    );
    assert_eq!(
        info.varyings,
        vec![varying(Semantic::Generic, 9, Interpolation::Perspective)]
    );
    assert!(info.uses_flip_y);
    assert!(info.samplers.is_empty());
}

#[test]
fn kmscube_vertex_shader_as_desktop_glsl() {
    let shader = Shader::parse(testdata!("kmscube_vs.tgsi").as_bytes()).unwrap();
    let translation = shader
        .translate(&ShaderKey::default(), Dialect::Glsl330)
        .unwrap();
    check_golden(
        "kmscube_vs.330.glsl",
        &translation.glsl,
        testdata!("kmscube_vs.330.glsl"),
    );
    // Only the header differs.
    let gles = shader
        .translate(&ShaderKey::default(), Dialect::Gles300)
        .unwrap();
    let body = |glsl: &str| String::from(&glsl[glsl.find("uniform").unwrap()..]);
    assert_eq!(body(&gles.glsl), body(&translation.glsl));
}

#[test]
fn kmscube_fragment_shader_writes_every_buffer_and_tests_alpha() {
    let key = ShaderKey {
        color_buffer_count: 2,
        color_buffer_bgra_mask: 0b10,
        alpha_test: CompareFunction::Greater,
        ..ShaderKey::default()
    };
    let translation = translate(testdata!("kmscube_fs.tgsi"), &key);
    check_golden(
        "kmscube_fs.glsl",
        &translation.glsl,
        testdata!("kmscube_fs.glsl"),
    );
    let info = &translation.info;
    assert_eq!(info.color_outputs, 0b11);
    assert!(info.color0_writes_all_buffers);
    assert!(info.uses_alpha_reference && info.discards);
    assert_eq!(
        info.varyings,
        vec![varying(Semantic::Generic, 9, Interpolation::Perspective)]
    );
}

#[test]
fn textured_fragment_shader_with_swizzles_and_two_sided_colour() {
    let mut key = ShaderKey {
        flatshade: true,
        color_two_side: true,
        vertex_outputs: Some(vec![
            varying(Semantic::TexCoord, 0, Interpolation::Perspective),
            varying(Semantic::Color, 0, Interpolation::Perspective),
            varying(Semantic::BackColor, 0, Interpolation::Perspective),
        ]),
        ..ShaderKey::default()
    };
    key.sampler_swizzle[0] = SamplerSwizzle::BGRA;
    key.sampler_swizzle[1] = SamplerSwizzle::BGRA.then(SamplerSwizzle([
        TextureSwizzle::Red,
        TextureSwizzle::Green,
        TextureSwizzle::Blue,
        TextureSwizzle::One,
    ]));
    let translation = translate(testdata!("textured_fs.tgsi"), &key);
    check_golden(
        "textured_fs.glsl",
        &translation.glsl,
        testdata!("textured_fs.glsl"),
    );
    let info = &translation.info;
    assert_eq!(info.samplers.len(), 2);
    assert_eq!(info.samplers[0].name, "fs_samp0");
    assert_eq!(info.samplers[1].slot, 1);
    assert_eq!(info.samplers[1].target, TextureTarget::TwoD);
    assert_eq!(info.constant_vectors, 2);
    assert!(info.reads_front_facing && info.discards);
    // The colour is flat under flatshade, and the back colour follows it.
    assert!(translation.glsl.contains("flat in vec4 v_color0;"));
    assert!(translation.glsl.contains("flat in vec4 v_bcolor0;"));
}

#[test]
fn loops_switches_and_indirect_addressing() {
    let translation = translate(testdata!("flow_fs.tgsi"), &ShaderKey::default());
    check_golden("flow_fs.glsl", &translation.glsl, testdata!("flow_fs.glsl"));
    assert_eq!(
        translation.info.varyings,
        vec![varying(Semantic::Generic, 0, Interpolation::Constant)]
    );
}

#[test]
fn integer_vertex_shader_with_system_values_and_a_uniform_block() {
    let key = ShaderKey {
        flatshade: true,
        attribute_signed_int_mask: 0b10,
        attribute_bgra_mask: 0b1,
        fragment_inputs: Some(vec![
            varying(Semantic::Generic, 0, Interpolation::Constant),
            Varying {
                location: InterpolationLocation::Centroid,
                ..varying(Semantic::Generic, 1, Interpolation::Perspective)
            },
            varying(Semantic::Color, 0, Interpolation::Color),
        ]),
        ..ShaderKey::default()
    };
    let translation = translate(testdata!("integer_vs.tgsi"), &key);
    check_golden(
        "integer_vs.glsl",
        &translation.glsl,
        testdata!("integer_vs.glsl"),
    );
    let info = &translation.info;
    assert_eq!(
        info.attributes,
        vec![
            Attribute {
                location: 0,
                kind: AttributeKind::Float
            },
            Attribute {
                location: 1,
                kind: AttributeKind::SignedInt
            },
        ]
    );
    assert_eq!(
        info.uniform_blocks,
        vec![UniformBlock {
            index: 1,
            name: "vs_ubo1".into(),
            vectors: 16
        }]
    );
    assert!(info.writes_point_size && info.dropped_clip_distances);
    let interpolations: Vec<_> = info
        .varyings
        .iter()
        .map(|varying| (varying.semantic, varying.interpolation))
        .collect();
    assert_eq!(
        interpolations,
        vec![
            (Semantic::Generic, Interpolation::Constant),
            (Semantic::Generic, Interpolation::Perspective),
            (Semantic::Color, Interpolation::Color),
            (Semantic::BackColor, Interpolation::Color),
        ]
    );
}

#[test]
fn texture_targets_lookups_and_queries() {
    let translation = translate(testdata!("textures_fs.tgsi"), &ShaderKey::default());
    check_golden(
        "textures_fs.glsl",
        &translation.glsl,
        testdata!("textures_fs.glsl"),
    );
    let samplers: Vec<_> = translation
        .info
        .samplers
        .iter()
        .map(|sampler| (sampler.slot, sampler.target, sampler.return_type))
        .collect();
    assert_eq!(
        samplers,
        vec![
            (0, TextureTarget::TwoD, ReturnType::Float),
            (1, TextureTarget::TwoDArray, ReturnType::Float),
            (2, TextureTarget::Shadow2D, ReturnType::Float),
            (3, TextureTarget::Cube, ReturnType::Float),
            (4, TextureTarget::ThreeD, ReturnType::UnsignedInt),
            (5, TextureTarget::OneD, ReturnType::Float),
            (6, TextureTarget::Rect, ReturnType::Float),
            (7, TextureTarget::ShadowCube, ReturnType::Float),
            (8, TextureTarget::TwoD, ReturnType::SignedInt),
        ]
    );
    assert_eq!(
        translation.info.samplers[4].level_count_uniform.as_deref(),
        Some("fs_samp4_levels")
    );
    assert_eq!(translation.info.samplers[0].level_count_uniform, None);
}

#[test]
fn fragment_inputs_system_values_and_outputs() {
    let key = ShaderKey {
        color_two_side: true,
        sprite_coord_replace: 1 << 3,
        color_buffer_unsigned_int_mask: 0b10,
        vertex_outputs: Some(vec![
            varying(Semantic::Color, 0, Interpolation::Perspective),
            varying(Semantic::BackColor, 0, Interpolation::Perspective),
            varying(Semantic::Color, 1, Interpolation::Perspective),
            varying(Semantic::Fog, 0, Interpolation::Perspective),
        ]),
        ..ShaderKey::default()
    };
    let translation = translate(testdata!("fragment_io_fs.tgsi"), &key);
    check_golden(
        "fragment_io_fs.glsl",
        &translation.glsl,
        testdata!("fragment_io_fs.glsl"),
    );
    let info = &translation.info;
    assert!(info.reads_frag_coord && info.reads_front_facing && info.reads_point_coord);
    assert!(info.writes_depth && info.uses_framebuffer_height);
    assert!(info.coord_origin_lower_left && info.pixel_center_integer);
    assert_eq!(info.color_outputs, 0b11);
    // GENERIC[0] is not written by the vertex shader and GENERIC[3] is a sprite coordinate.
    assert!(!translation.glsl.contains("v_generic"));
}

#[test]
fn the_key_flips_frag_coord_only_against_the_declared_origin() {
    let text =
        "FRAG\nDCL IN[0], POSITION, LINEAR\nDCL OUT[0], COLOR\n0: MOV OUT[0], IN[0]\n1: END\n";
    let plain = translate(text, &ShaderKey::default());
    assert!(plain.glsl.contains("in_0 = gl_FragCoord;"));
    assert!(!plain.info.uses_framebuffer_height);
    let flipped = translate(
        text,
        &ShaderKey {
            lower_left_origin: true,
            ..ShaderKey::default()
        },
    );
    assert!(
        flipped
            .glsl
            .contains("virgl_framebuffer_height - gl_FragCoord.y")
    );
}

#[test]
fn varyings_link_the_stages_by_semantic() {
    let vertex = Shader::parse(testdata!("integer_vs.tgsi").as_bytes()).unwrap();
    let fragment = Shader::parse(testdata!("fragment_io_fs.tgsi").as_bytes()).unwrap();
    assert_eq!(fragment.stage(), Stage::Fragment);
    let fragment_inputs = fragment.varyings();
    assert!(fragment_inputs.contains(&varying(Semantic::Color, 1, Interpolation::Color)));
    assert!(fragment_inputs.contains(&varying(Semantic::Fog, 0, Interpolation::Perspective)));
    let vertex_outputs = vertex.varyings();
    assert_eq!(vertex_outputs.len(), 4);
    let key = ShaderKey {
        fragment_inputs: Some(fragment_inputs),
        ..ShaderKey::default()
    };
    let vertex_glsl = vertex.translate(&key, Dialect::Gles300).unwrap().glsl;
    let key = ShaderKey {
        vertex_outputs: Some(vertex_outputs),
        ..ShaderKey::default()
    };
    let fragment_glsl = fragment.translate(&key, Dialect::Gles300).unwrap().glsl;
    // Every fragment input is a vertex output with the same declaration.
    for line in fragment_glsl
        .lines()
        .filter(|line| line.contains(" in vec4 v_"))
    {
        let as_output = line.replace(" in ", " out ");
        assert!(
            vertex_glsl.contains(&as_output),
            "{line} has no match in\n{vertex_glsl}"
        );
    }
}

#[test]
fn immediates_read_as_any_type_keep_their_bits() {
    let text = "VERT\nDCL OUT[0], POSITION\nDCL OUT[1], GENERIC[0]\n\
        IMM[0] FLT32 {1.5, -0.0, 0x7fc00000, 0x00000001}\nIMM[1] INT32 {-2147483648, -7, 7, 0}\n\
        0: MOV OUT[0], IMM[0]\n1: ADD OUT[1], IMM[0].xxxx, -IMM[0].yyyy\n\
        2: I2F OUT[1].xy, IMM[1].xyyy\n3: UADD OUT[1].z, IMM[1].zzzz, IMM[0].xxxx\n4: END\n";
    let glsl = translate(text, &ShaderKey::default()).glsl;
    // An untyped move copies bits, NaN and denormal included.
    assert!(
        glsl.contains("out_0 = uvec4(1069547520u, 2147483648u, 2143289344u, 1u);"),
        "{glsl}"
    );
    assert!(
        glsl.contains("out_1 = floatBitsToUint(vec4(1.5) + vec4(0.0));"),
        "{glsl}"
    );
    assert!(
        glsl.contains("out_1.xy = floatBitsToUint(vec2(ivec2(int(0x80000000u), -7)));"),
        "{glsl}"
    );
    assert!(glsl.contains("out_1.z = 7u + 1069547520u;"), "{glsl}");
}

#[test]
fn float_literals_round_trip() {
    for value in [
        1.0f32,
        0.1,
        -2.5,
        1e-7,
        3.4028235e38,
        1.1754944e-38,
        123456.79,
    ] {
        let literal = super::glsl::float_literal(value.to_bits());
        assert_eq!(
            literal.parse::<f32>().unwrap().to_bits(),
            value.to_bits(),
            "{literal}"
        );
        assert!(literal.contains('.') || literal.contains('e'), "{literal}");
    }
    assert_eq!(
        super::glsl::float_literal(0x7f80_0000),
        "uintBitsToFloat(0x7f800000u)"
    );
}

#[test]
fn parse_errors_say_where() {
    let error = translate_error("FRAG\nDCL OUT[0], COLOR\n  0: MOV OUT[0], BOGUS[0]\n  1: END\n");
    assert_eq!(
        error,
        Error::Syntax {
            line: 3,
            column: 18,
            expected: "a register file"
        }
    );
    assert!(matches!(
        translate_error("NOPE"),
        Error::Syntax {
            line: 1,
            column: 1,
            ..
        }
    ));
    assert!(matches!(
        translate_error("FRAG\n0: FROB TEMP[0]\n"),
        Error::Syntax { line: 2, .. }
    ));
    assert!(matches!(
        translate_error("FRAG\nIMM[1] FLT32 {0, 0, 0, 0}\n"),
        Error::Syntax {
            expected: "immediates numbered in order",
            ..
        }
    ));
}

#[test]
fn shaders_glsl_es_lacks_are_unsupported() {
    for text in [
        "GEOM\nPROPERTY GS_INPUT_PRIMITIVE TRIANGLES\n",
        "TESS_CTRL\n",
        "TESS_EVAL\n",
        "COMP\n",
        "FRAG\nIMM[0] FLT64 {1.0, 2.0}\n",
        "FRAG\nDCL IMAGE[0], 2D, PIPE_FORMAT_R8G8B8A8_UNORM\n",
        "FRAG\n0: LOAD TEMP[0], BUFFER[0], IMM[0]\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL SAMP[0]\nDCL TEMP[0]\n0: LODQ TEMP[0], TEMP[0], SAMP[0], 2D\n1: END\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL SAMP[0]\nDCL TEMP[0]\n0: TEX TEMP[0], TEMP[0], SAMP[0], CUBEARRAY\n1: END\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL TEMP[0]\n0: IBFE TEMP[0], TEMP[0], TEMP[0], TEMP[0]\n1: END\n",
        "FRAG\nDCL OUT[0], STENCIL\n0: END\n",
        "FRAG\nDCL IN[0], PRIM_ID, CONSTANT\nDCL OUT[0], COLOR\n0: END\n",
        "VERT\nDCL OUT[0], LAYER\n0: END\n",
        "VERT\nDCL OUT[0], POSITION\nDCL TEMP[0..1]\nDCL ADDR[0]\n0: MOV OUT[0], TEMP[ADDR[0].x]\n1: END\n",
    ] {
        assert!(
            matches!(translate_error(text), Error::Unsupported(_)),
            "{text}"
        );
    }
}

#[test]
fn invalid_shaders_are_refused() {
    for text in [
        "FRAG\nDCL OUT[0], COLOR\n0: MOV OUT[0], TEMP[0]\n1: END\n",
        "FRAG\nDCL OUT[0], COLOR\n0: MOV OUT[0], IMM[0]\n1: END\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL TEMP[0]\n0: ELSE\n1: END\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL TEMP[0]\n0: IF TEMP[0].xxxx\n1: END\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL TEMP[0]\n0: MOV OUT[0], TEMP[0]\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL TEMP[0]\n0: BRK\n1: END\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL TEMP[0]\n0: SWITCH TEMP[0].xxxx\n1: MOV TEMP[0], TEMP[0]\n2: ENDSWITCH\n3: END\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL IN[0], COLOR, COLOR\n0: MOV IN[0], OUT[0]\n1: END\n",
        "FRAG\nDCL OUT[0], COLOR\nDCL CONST[0][0..1]\n0: MOV OUT[0], CONST[0][2]\n1: END\n",
        "VERT\nDCL OUT[0], POSITION\nDCL TEMP[0]\n0: KILL\n1: END\n",
        "FRAG\nDCL OUT[0], COLOR\n0: END\n1: MOV OUT[0], OUT[0]\n",
        "FRAG\nDCL TEMP[3..1]\n",
    ] {
        assert!(
            matches!(translate_error(text), Error::Invalid(_)),
            "{text}: {:?}",
            translate_error(text)
        );
    }
}

#[test]
fn bounds_hold_against_huge_shaders() {
    assert_eq!(
        translate_error("FRAG\nDCL TEMP[4096]\n"),
        Error::TooLarge("register index")
    );
    let mut deep = String::from("FRAG\nDCL OUT[0], COLOR\nDCL TEMP[0]\n");
    for _ in 0..300 {
        deep.push_str("BGNLOOP\n");
    }
    assert_eq!(
        translate_error(&deep),
        Error::TooLarge("flow control nesting")
    );
    let mut wide = String::from("FRAG\n");
    for _ in 0..20 {
        wide.push_str("DCL TEMP[0..4095]\n");
    }
    assert_eq!(
        translate_error(&wide),
        Error::TooLarge("declared registers")
    );
    let huge = vec![b' '; MAX_TEXT_BYTES + 1];
    assert_eq!(
        Shader::parse(&huge).unwrap_err(),
        Error::TooLarge("shader text")
    );
}

#[test]
fn the_text_ends_at_the_first_nul() {
    let mut text = Vec::from(testdata!("kmscube_fs.tgsi").as_bytes());
    text.extend_from_slice(b"\0garbage that is not TGSI\0\0\0");
    assert!(Shader::parse(&text).is_ok());
}

/// Xorshift64: deterministic and dependency-free.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound.max(1) as u64) as usize
    }
}

const FUZZ_INPUTS: &[&str] = &[
    testdata!("kmscube_vs.tgsi"),
    testdata!("kmscube_fs.tgsi"),
    testdata!("textured_fs.tgsi"),
    testdata!("flow_fs.tgsi"),
    testdata!("integer_vs.tgsi"),
    testdata!("textures_fs.tgsi"),
    testdata!("fragment_io_fs.tgsi"),
];

/// Pieces of TGSI that make mutations land on interesting paths.
const FUZZ_SNIPPETS: &[&str] = &[
    "TEMP[",
    "ADDR[0].x+",
    "ADDR[0].y-",
    "]",
    "](1)",
    "IMM[0]",
    "IMM[ADDR[0].x]",
    ".xyzw",
    ".wzyx",
    ".x",
    ",",
    " ",
    "\n",
    "-",
    "|",
    "\n IF TEMP[0].xxxx\n",
    "\n ENDIF\n",
    "\n BGNLOOP\n",
    "\n ENDLOOP\n",
    "\n SWITCH TEMP[0].xxxx\n",
    "\n CASE IMM[0].xxxx\n",
    "\n DEFAULT\n",
    "\n ENDSWITCH\n",
    "\n BRK\n",
    "\n RET\n",
    "\n END\n",
    "\n ELSE\n",
    "4095",
    "4096",
    "4294967296",
    "-2147483648",
    "0x7fc00000",
    "{",
    "}",
    "\nDCL ",
    "SV[0]",
    "SAMP[31]",
    "SAMP[0]",
    "2D_ARRAY",
    "SHADOWCUBE",
    "1D",
    "RECT",
    "_SAT",
    "(1)",
    "..",
    "CONST[1][",
    "CONST[ADDR[0].x]",
    ", ARRAY(1)",
    ", LOCAL",
    ", COLOR",
    ", CONSTANT",
    ", CENTROID",
    "GENERIC[63]",
    "OUT[0]",
    "IN[0]",
    "\nPROPERTY FS_COORD_ORIGIN LOWER_LEFT\n",
    "\nPROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n",
    "TXQ",
    "TXF",
    "TXB2",
    "TXD",
    "UCMP",
    "\0",
    "\u{e9}",
    "\r\n",
];

fn mutate(random: &mut Random, text: &mut Vec<u8>) {
    for _ in 0..1 + random.below(3) {
        let at = random.below(text.len() + 1);
        match random.below(5) {
            0 if at < text.len() => {
                const ALPHABET: &[u8] = b" \n\t.,[]()|-+:0123456789xyzwABCDEFIMNOPRSTUX";
                text[at] = ALPHABET[random.below(ALPHABET.len())];
            }
            1 => {
                let end = (at + random.below(24)).min(text.len());
                text.drain(at..end);
            }
            2 | 3 => {
                let snippet = FUZZ_SNIPPETS[random.below(FUZZ_SNIPPETS.len())].as_bytes();
                text.splice(at..at, snippet.iter().copied());
            }
            _ => {
                let end = (at + random.below(80)).min(text.len());
                let copy: Vec<u8> = text[at..end].to_vec();
                let to = random.below(text.len() + 1);
                text.splice(to..to, copy);
            }
        }
    }
}

/// Words that can stand in for each other without breaking the grammar: opcodes with the same
/// operands, texture targets, register files, swizzles.
const FUZZ_SWAPS: &[&[&str]] = &[
    &[
        "MOV", "RCP", "FRC", "F2I", "I2F", "U2F", "F2U", "NOT", "INEG", "IABS", "DDX", "DDY",
        "SQRT", "EX2", "LG2", "RSQ", "SIN", "FLR", "ROUND", "TRUNC", "SSG", "ISSG", "MOV_SAT",
        "UARL",
    ],
    &[
        "ADD", "MUL", "SLT", "SGE", "FSLT", "FSEQ", "USEQ", "USNE", "ISLT", "AND", "OR", "XOR",
        "SHL", "ISHR", "USHR", "DP2", "DP3", "DP4", "POW", "MIN", "IMAX", "UMIN", "UMUL", "IDIV",
        "UDIV", "UMOD", "MOD", "LDEXP", "UADD", "DIV", "ADD_SAT",
    ],
    &["MAD", "LRP", "CMP", "UCMP", "UMAD", "FMA"],
    &["TEX", "TXP", "TXB", "TXL", "TXF", "TXQ", "TEX_SAT"],
    &[
        "2D",
        "3D",
        "CUBE",
        "SHADOW2D",
        "1D",
        "RECT",
        "2D_ARRAY",
        "1D_ARRAY",
        "SHADOW1D",
        "SHADOWRECT",
        "SHADOW1D_ARRAY",
        "SHADOW2D_ARRAY",
        "SHADOWCUBE",
        "CUBEARRAY",
        "2D_MSAA",
    ],
    &[
        "TEMP[0]", "TEMP[1]", "TEMP[2]", "IN[0]", "IN[1]", "OUT[0]", "IMM[0]", "IMM[1]", "SV[0]",
    ],
    &[".xxxx", ".yyyy", ".xyzw", ".wzyx", ".zzzz", ".xyyy"],
    &["FLOAT", "UINT", "SINT", "UNORM"],
    &["PERSPECTIVE", "CONSTANT", "LINEAR", "COLOR"],
    &[
        "GENERIC[0]",
        "TEXCOORD[1]",
        "COLOR",
        "COLOR[1]",
        "FOG",
        "POSITION",
        "FACE",
        "PCOORD",
    ],
];

/// Line-level and word-level edits, which mostly keep the text grammatical so the translator
/// sees shaders that parse.
fn mutate_lines(random: &mut Random, text: &mut Vec<u8>) {
    let source = String::from_utf8_lossy(text).into_owned();
    let mut lines: Vec<String> = source.lines().map(String::from).collect();
    for _ in 0..1 + random.below(3) {
        let at = 1 + random.below(lines.len().saturating_sub(1));
        match random.below(4) {
            0 if at < lines.len() => {
                lines.remove(at);
            }
            1 if at < lines.len() => {
                let copy = lines[at].clone();
                let to = 1 + random.below(lines.len().saturating_sub(1));
                lines.insert(to.min(lines.len()), copy);
            }
            _ if at < lines.len() => {
                let group = FUZZ_SWAPS[random.below(FUZZ_SWAPS.len())];
                let from = group[random.below(group.len())];
                let to = group[random.below(group.len())];
                lines[at] = lines[at].replacen(from, to, 1);
            }
            _ => {}
        }
    }
    *text = lines.join("\n").into_bytes();
}

fn fuzz_keys() -> Vec<ShaderKey> {
    let mut busy = ShaderKey {
        flatshade: true,
        attribute_signed_int_mask: 0b0101,
        attribute_unsigned_int_mask: 0b1000,
        attribute_bgra_mask: 0b11,
        fragment_inputs: Some(vec![varying(Semantic::Generic, 0, Interpolation::Constant)]),
        vertex_outputs: Some(vec![varying(
            Semantic::Color,
            0,
            Interpolation::Perspective,
        )]),
        color_two_side: true,
        alpha_test: CompareFunction::LessEqual,
        color_buffer_count: 8,
        color_buffer_signed_int_mask: 0b100,
        color_buffer_unsigned_int_mask: 0b1000,
        color_buffer_bgra_mask: 0b11,
        sprite_coord_replace: u32::MAX,
        sprite_coord_lower_left: true,
        lower_left_origin: true,
        ..ShaderKey::default()
    };
    busy.sampler_swizzle = [SamplerSwizzle([
        TextureSwizzle::Zero,
        TextureSwizzle::Alpha,
        TextureSwizzle::One,
        TextureSwizzle::Red,
    ]); MAX_SAMPLER_VIEWS];
    vec![ShaderKey::default(), busy]
}

#[test]
fn mutated_shaders_never_panic() {
    let keys = fuzz_keys();
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut translated = 0;
    for round in 0..20_000 {
        let mut text = Vec::from(FUZZ_INPUTS[round % FUZZ_INPUTS.len()].as_bytes());
        if round % 2 == 0 {
            mutate(&mut random, &mut text);
        } else {
            mutate_lines(&mut random, &mut text);
        }
        let Ok(shader) = Shader::parse(&text) else {
            continue;
        };
        let _ = shader.varyings();
        for key in &keys {
            for dialect in [Dialect::Gles300, Dialect::Glsl330] {
                if let Ok(translation) = shader.translate(key, dialect) {
                    assert!(translation.glsl.contains("void main()"));
                    translated += 1;
                }
            }
        }
    }
    // The mutations are mild enough that many shaders still translate, so the translator was
    // exercised and not only the parser.
    assert!(translated > 5_000, "{translated}");
}

#[test]
fn every_golden_input_translates_under_every_fuzz_key() {
    for text in FUZZ_INPUTS {
        let shader = Shader::parse(text.as_bytes()).unwrap();
        for key in fuzz_keys() {
            let translation = shader.translate(&key, Dialect::Gles300).unwrap();
            assert!(translation.glsl.starts_with("#version 300 es\n"));
        }
    }
}
