//! The translator: declarations and I/O here, instructions in `ops.rs` and `texture.rs`.
//!
//! One pass over the declarations builds the register homes and the epilogue (the stores to the
//! GLSL outputs, needed at every `RET`), one pass over the instructions writes `main`'s body
//! and records what it used, and only then is the header written, so it declares exactly the
//! samplers, constants and helpers the body needed. Nothing recurses: flow control is a stack
//! with a fixed bound.

mod ops;
mod texture;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use super::info::{
    ALPHA_REFERENCE_UNIFORM, Attribute, AttributeKind, FLIP_Y_UNIFORM, FRAMEBUFFER_HEIGHT_UNIFORM,
    POINT_SIZE_UNIFORM, Sampler, ShaderInfo, UniformBlock,
};
use super::key::{CompareFunction, MAX_COLOR_BUFFERS, MAX_SAMPLER_VIEWS, ShaderKey, Varying};
use super::names::{
    File, ImmediateType, Interpolation, InterpolationLocation, Property, ReturnType, Semantic,
    TextureTarget,
};
use super::parse::{Destination, Immediate, Indirect, Program, Register, Source, WRITE_MASK_ALL};
use super::{Dialect, Error, Stage, Translation};

/// Gallium's constant buffer slots (`PIPE_MAX_CONSTANT_BUFFERS`); GLES 3.0 guarantees 12
/// uniform blocks per stage, which the renderer checks against the host's limit.
const MAX_CONSTANT_BUFFERS: u32 = 32;
/// The sum of every declaration's range. Mesa's shaders declare a few hundred registers; the
/// bound keeps a shader of repeated `DCL TEMP[0..4095]` from costing billions of steps.
const MAX_DECLARED_REGISTERS: u32 = 1 << 16;
/// Nested `IF`, `BGNLOOP` and `SWITCH`. GLSL compilers give up long before this.
const MAX_NESTING: usize = 256;
const INDENT: &str = "    ";

/// How a GLSL value holds its 32 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Float,
    Int,
    Uint,
}

fn type_name(kind: Kind, width: usize) -> &'static str {
    const FLOAT: [&str; 4] = ["float", "vec2", "vec3", "vec4"];
    const INT: [&str; 4] = ["int", "ivec2", "ivec3", "ivec4"];
    const UINT: [&str; 4] = ["uint", "uvec2", "uvec3", "uvec4"];
    let names = match kind {
        Kind::Float => &FLOAT,
        Kind::Int => &INT,
        Kind::Uint => &UINT,
    };
    names[width.clamp(1, 4) - 1]
}

/// `expr` without one pair of parentheses around all of it, for places that add their own.
fn unwrap(expr: &str) -> &str {
    let Some(inner) = expr
        .strip_prefix('(')
        .and_then(|rest| rest.strip_suffix(')'))
    else {
        return expr;
    };
    // `(a) + (b)` starts and ends with parentheses that are not a pair.
    let mut depth = 0usize;
    for byte in inner.bytes() {
        match byte {
            b'(' => depth += 1,
            b')' if depth == 0 => return expr,
            b')' => depth -= 1,
            _ => {}
        }
    }
    inner
}

/// Reinterprets the bits of `expr` (`width` channels of `from`) as `to`. A uint-int
/// constructor keeps the bit pattern (GLSL ES 3.00 section 5.4.1).
fn bitcast(expr: &str, from: Kind, to: Kind, width: usize) -> String {
    let inner = unwrap(expr);
    match (from, to) {
        (Kind::Float, Kind::Uint) => format!("floatBitsToUint({inner})"),
        (Kind::Float, Kind::Int) => format!("floatBitsToInt({inner})"),
        (Kind::Uint, Kind::Float) => format!("uintBitsToFloat({inner})"),
        (Kind::Int, Kind::Float) => format!("intBitsToFloat({inner})"),
        (Kind::Uint, Kind::Int) | (Kind::Int, Kind::Uint) => {
            format!("{}({inner})", type_name(to, width))
        }
        _ => expr.to_string(),
    }
}

const CHANNEL_NAMES: [char; 4] = ['x', 'y', 'z', 'w'];

fn swizzle_suffix(channels: &[u8]) -> String {
    let mut suffix = String::from(".");
    suffix.extend(
        channels
            .iter()
            .map(|&channel| CHANNEL_NAMES[usize::from(channel & 3)]),
    );
    suffix
}

fn mask_channels(mask: u8) -> Vec<u8> {
    (0..4)
        .filter(|channel| mask & (1 << channel) != 0)
        .collect()
}

/// A float literal that reads back as exactly `bits`. Rust's shortest round-trip form is valid
/// GLSL (`1.0`, `0.1`, `1e-7`); infinities, NaNs and denormals (which a GPU may flush) are
/// written as their bits.
pub(super) fn float_literal(bits: u32) -> String {
    let value = f32::from_bits(bits);
    if value.is_normal() || value == 0.0 {
        format!("{value:?}")
    } else {
        format!("uintBitsToFloat({bits:#010x}u)")
    }
}

fn int_literal(value: i32) -> String {
    // -2147483648 is a negated literal that does not fit an int.
    if value == i32::MIN {
        "int(0x80000000u)".into()
    } else {
        format!("{value}")
    }
}

/// Where a register lives in the GLSL, and how its bits are held.
struct Access {
    expression: String,
    kind: Kind,
    /// Storage channel of each TGSI channel; not the identity only for BGRA attributes.
    permutation: [u8; 4],
}

#[derive(Clone, Copy)]
enum TemporaryHome {
    Single,
    Array { id: u32, first: u32 },
}

#[derive(Clone, Copy)]
struct Input {
    semantic: Option<(Semantic, u32)>,
    interpolation: Interpolation,
    location: InterpolationLocation,
}

#[derive(Clone, Copy)]
struct Output {
    semantic: Semantic,
    index: u32,
}

#[derive(Clone, Copy)]
struct SamplerUse {
    target: TextureTarget,
    return_type: ReturnType,
    needs_level_count: bool,
}

/// What the instruction stream opened and has not closed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    If { has_else: bool },
    Loop,
    Switch { has_label: bool },
}

/// Helper functions the body asked for, written once each before `main`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Helper {
    /// `virgl_select(bvecN, uvecN, uvecN)`: GLSL ES 3.00's `mix` takes only floats.
    Select(usize),
    /// `<prefix>_swizzle<slot>`: a sampler view swizzle with constant channels.
    Swizzle(u32),
}

pub(super) fn varyings(program: &Program) -> Vec<Varying> {
    let mut varyings = BTreeSet::new();
    let file = match program.stage {
        Stage::Vertex => File::Output,
        Stage::Fragment => File::Input,
    };
    for declaration in program
        .declarations
        .iter()
        .filter(|declaration| declaration.file == file)
    {
        let Some((semantic, first_index)) = declaration.semantic else {
            continue;
        };
        if !is_varying(semantic) {
            continue;
        }
        let (interpolation, location) = match program.stage {
            Stage::Vertex => (Interpolation::Perspective, InterpolationLocation::Center),
            Stage::Fragment => (
                declaration
                    .interpolation
                    .unwrap_or(Interpolation::Perspective),
                declaration.location,
            ),
        };
        // A range covers consecutive semantic indices; the parser bounds both.
        for offset in 0..=declaration.last.saturating_sub(declaration.first).min(255) {
            varyings.insert(Varying {
                semantic,
                index: first_index.saturating_add(offset),
                interpolation,
                location,
            });
        }
    }
    varyings.into_iter().collect()
}

fn is_varying(semantic: Semantic) -> bool {
    matches!(
        semantic,
        Semantic::Color
            | Semantic::BackColor
            | Semantic::Generic
            | Semantic::TexCoord
            | Semantic::Fog
    )
}

fn varying_name(semantic: Semantic, index: u32) -> String {
    let stem = match semantic {
        Semantic::Color => "color",
        Semantic::BackColor => "bcolor",
        Semantic::TexCoord => "texcoord",
        Semantic::Fog => "fog",
        _ => "generic",
    };
    format!("v_{stem}{index}")
}

/// GLSL ES 3.00 has no `noperspective` and no `sample`, so `LINEAR` is smooth and `SAMPLE` is
/// centroid (virglrenderer does the same without `NV_shader_noperspective_interpolation`).
/// `flat centroid` is legal but means nothing, so flat drops the location.
fn interpolation_qualifier(
    interpolation: Interpolation,
    location: InterpolationLocation,
    flatshade: bool,
) -> &'static str {
    let flat = interpolation == Interpolation::Constant
        || (interpolation == Interpolation::Color && flatshade);
    if flat {
        "flat "
    } else if location != InterpolationLocation::Center {
        "centroid "
    } else {
        ""
    }
}

pub(super) fn translate(
    program: &Program,
    key: &ShaderKey,
    dialect: Dialect,
) -> Result<Translation, Error> {
    let mut translator = Translator::new(program, key, dialect);
    translator.properties()?;
    translator.declarations()?;
    translator.epilogue = translator.epilogue()?;
    translator.prologue()?;
    translator.body()?;
    let glsl = translator.assemble()?;
    Ok(Translation {
        glsl,
        info: translator.info,
    })
}

struct Translator<'a> {
    program: &'a Program,
    key: &'a ShaderKey,
    dialect: Dialect,
    stage: Stage,
    /// `vs` or `fs`, on every uniform: the stages' constant buffers and samplers are separate,
    /// but GLSL links uniforms of the same name.
    prefix: &'static str,
    temporaries: BTreeMap<u32, TemporaryHome>,
    /// Array id to (first register, length).
    temporary_arrays: BTreeMap<u32, (u32, u32)>,
    inputs: BTreeMap<u32, Input>,
    system_values: BTreeMap<u32, Semantic>,
    outputs: BTreeMap<u32, Output>,
    addresses: BTreeSet<u32>,
    /// Constant buffer to its declared length in vectors.
    constant_buffers: BTreeMap<u32, u32>,
    sampler_declared: BTreeSet<u32>,
    sampler_views: BTreeMap<u32, (TextureTarget, ReturnType)>,
    samplers: BTreeMap<u32, SamplerUse>,
    helpers: BTreeSet<Helper>,
    indirect_immediates: bool,
    coord_origin_lower_left: bool,
    pixel_center_integer: bool,
    color0_writes_all: bool,
    /// Varying declarations, by name so the two-sided colours are declared once.
    varying_declarations: BTreeMap<String, String>,
    prologue: String,
    epilogue: Vec<String>,
    body: String,
    depth: usize,
    flow: Vec<Flow>,
    /// The last thing written was a `case` or `default` label.
    after_label: bool,
    info: ShaderInfo,
}

impl<'a> Translator<'a> {
    fn new(program: &'a Program, key: &'a ShaderKey, dialect: Dialect) -> Self {
        let stage = program.stage;
        let prefix = match stage {
            Stage::Vertex => "vs",
            Stage::Fragment => "fs",
        };
        Self {
            program,
            key,
            dialect,
            stage,
            prefix,
            temporaries: BTreeMap::new(),
            temporary_arrays: BTreeMap::new(),
            inputs: BTreeMap::new(),
            system_values: BTreeMap::new(),
            outputs: BTreeMap::new(),
            addresses: BTreeSet::new(),
            constant_buffers: BTreeMap::new(),
            sampler_declared: BTreeSet::new(),
            sampler_views: BTreeMap::new(),
            samplers: BTreeMap::new(),
            helpers: BTreeSet::new(),
            indirect_immediates: false,
            coord_origin_lower_left: false,
            pixel_center_integer: false,
            color0_writes_all: false,
            varying_declarations: BTreeMap::new(),
            prologue: String::new(),
            epilogue: Vec::new(),
            body: String::new(),
            depth: 1,
            flow: Vec::new(),
            after_label: false,
            info: ShaderInfo {
                stage,
                constant_vectors: 0,
                constant_uniform: match stage {
                    Stage::Vertex => "vs_const",
                    Stage::Fragment => "fs_const",
                },
                uniform_blocks: Vec::new(),
                samplers: Vec::new(),
                attributes: Vec::new(),
                varyings: Vec::new(),
                color_outputs: 0,
                writes_depth: false,
                writes_point_size: false,
                dropped_clip_distances: false,
                uses_flip_y: false,
                uses_framebuffer_height: false,
                uses_alpha_reference: false,
                uses_point_size: false,
                reads_frag_coord: false,
                reads_front_facing: false,
                reads_point_coord: false,
                discards: false,
                coord_origin_lower_left: false,
                pixel_center_integer: false,
                color0_writes_all_buffers: false,
            },
        }
    }

    fn properties(&mut self) -> Result<(), Error> {
        for &(property, value) in &self.program.properties {
            match property {
                Property::FsCoordOrigin => self.coord_origin_lower_left = value != 0,
                Property::FsCoordPixelCenter => self.pixel_center_integer = value != 0,
                Property::FsColor0WritesAllColorBuffers => self.color0_writes_all = value != 0,
                Property::VsWindowSpacePosition if value != 0 => {
                    return Err(Error::Unsupported("window-space vertex positions".into()));
                }
                Property::FsBlendEquationAdvanced if value != 0 => {
                    return Err(Error::Unsupported("advanced blend equations".into()));
                }
                // Everything else either does not change the code GLSL ES can have (early
                // depth tests, depth layout, legacy math rules, the next stage) or belongs to
                // stages refused by the parser.
                _ => {}
            }
        }
        self.info.coord_origin_lower_left = self.coord_origin_lower_left;
        self.info.pixel_center_integer = self.pixel_center_integer;
        self.info.color0_writes_all_buffers = self.color0_writes_all;
        Ok(())
    }

    fn declarations(&mut self) -> Result<(), Error> {
        let mut declared: u32 = 0;
        for declaration in &self.program.declarations {
            let count = declaration.last - declaration.first + 1;
            declared = declared.saturating_add(count);
            if declared > MAX_DECLARED_REGISTERS {
                return Err(Error::TooLarge("declared registers"));
            }
            let registers = declaration.first..=declaration.last;
            if declaration.dimension.is_some() && declaration.file != File::Constant {
                return Err(Error::Invalid("a two-dimensional declaration".into()));
            }
            match declaration.file {
                File::Temporary => {
                    let home = if declaration.array_id != 0 {
                        let range = (declaration.first, count);
                        let previous = self.temporary_arrays.insert(declaration.array_id, range);
                        if previous.is_some_and(|previous| previous != range) {
                            return Err(Error::Invalid(format!(
                                "array {} declared twice",
                                declaration.array_id
                            )));
                        }
                        TemporaryHome::Array {
                            id: declaration.array_id,
                            first: declaration.first,
                        }
                    } else {
                        TemporaryHome::Single
                    };
                    for register in registers {
                        self.temporaries.insert(register, home);
                    }
                }
                File::Input => {
                    if self.stage == Stage::Fragment && declaration.semantic.is_none() {
                        return Err(Error::Invalid("a fragment input without a semantic".into()));
                    }
                    for register in registers {
                        let semantic = declaration.semantic.map(|(semantic, index)| {
                            (semantic, index.saturating_add(register - declaration.first))
                        });
                        let interpolation = declaration
                            .interpolation
                            .unwrap_or(Interpolation::Perspective);
                        let input = Input {
                            semantic,
                            interpolation,
                            location: declaration.location,
                        };
                        self.inputs.insert(register, input);
                    }
                }
                File::SystemValue => {
                    let Some((semantic, _)) = declaration.semantic else {
                        return Err(Error::Invalid("a system value without a semantic".into()));
                    };
                    for register in registers {
                        self.system_values.insert(register, semantic);
                    }
                }
                File::Output => {
                    let Some((semantic, first_index)) = declaration.semantic else {
                        return Err(Error::Invalid("an output without a semantic".into()));
                    };
                    for register in registers {
                        let index = first_index.saturating_add(register - declaration.first);
                        let output = Output { semantic, index };
                        if let Some(previous) = self.outputs.insert(register, output)
                            && (previous.semantic, previous.index) != (semantic, index)
                        {
                            return Err(Error::Unsupported(
                                "two semantics packed into one output register".into(),
                            ));
                        }
                    }
                }
                File::Address => self.addresses.extend(registers),
                File::Constant => {
                    let buffer = declaration.dimension.unwrap_or(0);
                    if buffer >= MAX_CONSTANT_BUFFERS {
                        return Err(Error::TooLarge("constant buffer index"));
                    }
                    let length = self.constant_buffers.entry(buffer).or_insert(0);
                    *length = (*length).max(declaration.last + 1);
                }
                File::Sampler => {
                    if declaration.last as usize >= MAX_SAMPLER_VIEWS {
                        return Err(Error::TooLarge("sampler index"));
                    }
                    self.sampler_declared.extend(registers);
                }
                File::SamplerView => {
                    let Some(view) = declaration.sampler_view else {
                        return Err(Error::Invalid("a sampler view without a target".into()));
                    };
                    for register in registers {
                        self.sampler_views.insert(register, view);
                    }
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "a declaration of {other:?} registers"
                    )));
                }
            }
        }
        Ok(())
    }

    fn varying_qualifier_for_output(&self, semantic: Semantic, index: u32) -> &'static str {
        // A back colour is read by the fragment shader under its colour's qualifiers.
        let linked_semantic = if semantic == Semantic::BackColor {
            Semantic::Color
        } else {
            semantic
        };
        let from_fragment = self.key.fragment_inputs.as_ref().and_then(|inputs| {
            inputs
                .iter()
                .find(|input| input.semantic == linked_semantic && input.index == index)
        });
        let (interpolation, location) = match from_fragment {
            Some(input) => (input.interpolation, input.location),
            None if linked_semantic == Semantic::Color => {
                (Interpolation::Color, InterpolationLocation::Center)
            }
            None => (Interpolation::Perspective, InterpolationLocation::Center),
        };
        interpolation_qualifier(interpolation, location, self.key.flatshade)
    }

    fn declare_varying(&mut self, direction: &str, qualifier: &str, name: &str, varying: Varying) {
        if !self.varying_declarations.contains_key(name) {
            self.varying_declarations.insert(
                name.to_string(),
                format!("{qualifier}{direction} vec4 {name};"),
            );
            self.info.varyings.push(varying);
        }
    }

    /// The stores from the output registers to GLSL's outputs, with the key's fix-ups.
    fn epilogue(&mut self) -> Result<Vec<String>, Error> {
        let mut lines = Vec::new();
        let outputs: Vec<(u32, Output)> = self.outputs.iter().map(|(&r, &o)| (r, o)).collect();
        match self.stage {
            Stage::Vertex => {
                for (register, output) in outputs {
                    self.vertex_output(&mut lines, register, output)?;
                }
                if self.key.fixed_point_size && !self.info.writes_point_size {
                    lines.push(format!("gl_PointSize = {POINT_SIZE_UNIFORM};"));
                    self.info.uses_point_size = true;
                }
            }
            Stage::Fragment => {
                // The alpha test and depth first: a discarded fragment needs no colour.
                let color0 = outputs
                    .iter()
                    .find(|(_, output)| output.semantic == Semantic::Color && output.index == 0);
                if let Some(&(register, _)) = color0 {
                    self.alpha_test(&mut lines, register);
                }
                for (register, output) in outputs {
                    self.fragment_output(&mut lines, register, output)?;
                }
            }
        }
        Ok(lines)
    }

    fn vertex_output(
        &mut self,
        lines: &mut Vec<String>,
        register: u32,
        output: Output,
    ) -> Result<(), Error> {
        let value = format!("uintBitsToFloat(out_{register})");
        match output.semantic {
            Semantic::Position if output.index == 0 => {
                lines.push(format!("gl_Position = {value};"));
                lines.push(format!(
                    "if ({FLIP_Y_UNIFORM}) gl_Position.y = -gl_Position.y;"
                ));
                self.info.uses_flip_y = true;
            }
            Semantic::PointSize => {
                lines.push(format!("gl_PointSize = uintBitsToFloat(out_{register}.x);"));
                self.info.writes_point_size = true;
            }
            Semantic::Color | Semantic::BackColor | Semantic::Generic | Semantic::TexCoord => {
                let name = varying_name(output.semantic, output.index);
                let qualifier = self.varying_qualifier_for_output(output.semantic, output.index);
                let varying = self.output_varying(output);
                self.declare_varying("out", qualifier, &name, varying);
                lines.push(format!("{name} = {value};"));
            }
            Semantic::Fog => {
                // Only x is the fog coordinate; a fragment shader reads (f, 0, 0, 1).
                let name = varying_name(output.semantic, output.index);
                let qualifier = self.varying_qualifier_for_output(output.semantic, output.index);
                let varying = self.output_varying(output);
                self.declare_varying("out", qualifier, &name, varying);
                lines.push(format!(
                    "{name} = vec4(uintBitsToFloat(out_{register}.x), 0.0, 0.0, 1.0);"
                ));
            }
            // GLSL ES 3.00 has no clip distances without `EXT_clip_cull_distance` (M6);
            // user clip planes and edge flags are fixed-function leftovers it has no use for.
            Semantic::ClipDistance => self.info.dropped_clip_distances = true,
            Semantic::ClipVertex | Semantic::EdgeFlag => {}
            other => {
                return Err(Error::Unsupported(format!(
                    "vertex shader output {}[{}]",
                    other.name(),
                    output.index
                )));
            }
        }
        Ok(())
    }

    fn output_varying(&self, output: Output) -> Varying {
        let linked = if output.semantic == Semantic::BackColor {
            Semantic::Color
        } else {
            output.semantic
        };
        let from_fragment = self.key.fragment_inputs.as_ref().and_then(|inputs| {
            inputs
                .iter()
                .find(|input| input.semantic == linked && input.index == output.index)
        });
        Varying {
            semantic: output.semantic,
            index: output.index,
            interpolation: from_fragment.map_or(
                if linked == Semantic::Color {
                    Interpolation::Color
                } else {
                    Interpolation::Perspective
                },
                |input| input.interpolation,
            ),
            location: from_fragment.map_or(InterpolationLocation::Center, |input| input.location),
        }
    }

    fn alpha_test(&mut self, lines: &mut Vec<String>, register: u32) {
        let integer =
            (self.key.color_buffer_signed_int_mask | self.key.color_buffer_unsigned_int_mask) & 1
                != 0;
        if integer {
            return;
        }
        let operator = match self.key.alpha_test {
            CompareFunction::Always => return,
            CompareFunction::Never => {
                lines.push("discard;".into());
                self.info.discards = true;
                return;
            }
            CompareFunction::Less => "<",
            CompareFunction::Equal => "==",
            CompareFunction::LessEqual => "<=",
            CompareFunction::Greater => ">",
            CompareFunction::NotEqual => "!=",
            CompareFunction::GreaterEqual => ">=",
        };
        lines.push(format!(
            "if (!(uintBitsToFloat(out_{register}.w) {operator} {ALPHA_REFERENCE_UNIFORM})) discard;"
        ));
        self.info.uses_alpha_reference = true;
        self.info.discards = true;
    }

    fn fragment_output(
        &mut self,
        lines: &mut Vec<String>,
        register: u32,
        output: Output,
    ) -> Result<(), Error> {
        match output.semantic {
            Semantic::Color => {
                let buffers = if self.color0_writes_all {
                    if output.index != 0 {
                        return Ok(());
                    }
                    0..u32::from(
                        self.key
                            .color_buffer_count
                            .clamp(1, MAX_COLOR_BUFFERS as u8),
                    )
                } else {
                    output.index..output.index.saturating_add(1)
                };
                if buffers.end as usize > MAX_COLOR_BUFFERS {
                    return Err(Error::Unsupported(format!(
                        "colour output {}",
                        output.index
                    )));
                }
                for buffer in buffers {
                    lines.push(self.color_store(register, buffer));
                }
            }
            Semantic::Position => {
                lines.push(format!("gl_FragDepth = uintBitsToFloat(out_{register}.z);"));
                self.info.writes_depth = true;
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "fragment shader output {} (GLSL ES 3.00 has none)",
                    other.name()
                )));
            }
        }
        Ok(())
    }

    fn color_store(&mut self, register: u32, buffer: u32) -> String {
        let bit = 1u8 << buffer;
        self.info.color_outputs |= bit;
        let name = format!("fsout_c{buffer}");
        let source = format!("out_{register}");
        if self.key.color_buffer_signed_int_mask & bit != 0 {
            format!("{name} = ivec4({source});")
        } else if self.key.color_buffer_unsigned_int_mask & bit != 0 {
            format!("{name} = {source};")
        } else if self.key.color_buffer_bgra_mask & bit != 0 {
            format!("{name} = uintBitsToFloat({source}.zyxw);")
        } else {
            format!("{name} = uintBitsToFloat({source});")
        }
    }

    /// Fragment shader inputs and system values, copied into globals at the top of `main`.
    fn prologue(&mut self) -> Result<(), Error> {
        let inputs: Vec<(u32, Input)> = self.inputs.iter().map(|(&r, &i)| (r, i)).collect();
        let system_values: Vec<(u32, Semantic)> =
            self.system_values.iter().map(|(&r, &s)| (r, s)).collect();
        let mut lines = Vec::new();
        if self.stage == Stage::Fragment {
            for (register, input) in inputs {
                let Some((semantic, index)) = input.semantic else {
                    continue;
                };
                let value = self.fragment_input(semantic, index, input)?;
                lines.push(format!("in_{register} = {value};"));
            }
        }
        for (register, semantic) in system_values {
            let value = self.system_value(semantic)?;
            lines.push(format!("sv_{register} = {value};"));
        }
        for line in lines {
            let _ = writeln!(self.prologue, "{INDENT}{line}");
        }
        Ok(())
    }

    fn vertex_writes(&self, semantic: Semantic, index: u32) -> bool {
        self.key.vertex_outputs.as_ref().is_none_or(|outputs| {
            outputs
                .iter()
                .any(|output| output.semantic == semantic && output.index == index)
        })
    }

    fn fragment_input(
        &mut self,
        semantic: Semantic,
        index: u32,
        input: Input,
    ) -> Result<String, Error> {
        let replaced_by_sprite = matches!(semantic, Semantic::Generic | Semantic::TexCoord)
            && index < 32
            && self.key.sprite_coord_replace & (1 << index) != 0;
        if semantic == Semantic::PointCoord || replaced_by_sprite {
            return Ok(self.point_coord());
        }
        match semantic {
            Semantic::Position => Ok(self.frag_coord()),
            Semantic::Face => {
                self.info.reads_front_facing = true;
                Ok("vec4(gl_FrontFacing ? 1.0 : -1.0, 0.0, 0.0, 1.0)".into())
            }
            Semantic::Color | Semantic::Generic | Semantic::TexCoord | Semantic::Fog => {
                let qualifier = interpolation_qualifier(
                    input.interpolation,
                    input.location,
                    self.key.flatshade,
                );
                let varying = Varying {
                    semantic,
                    index,
                    interpolation: input.interpolation,
                    location: input.location,
                };
                let front = self.linked_varying(semantic, index, qualifier, varying);
                if semantic == Semantic::Color && self.key.color_two_side {
                    let back_varying = Varying {
                        semantic: Semantic::BackColor,
                        ..varying
                    };
                    if let Some(back) =
                        self.linked_varying(Semantic::BackColor, index, qualifier, back_varying)
                    {
                        self.info.reads_front_facing = true;
                        let front = front.unwrap_or_else(|| "vec4(0.0, 0.0, 0.0, 1.0)".into());
                        return Ok(format!("gl_FrontFacing ? {front} : {back}"));
                    }
                }
                // An input the vertex shader does not write would not link.
                Ok(front.unwrap_or_else(|| "vec4(0.0, 0.0, 0.0, 1.0)".into()))
            }
            other => Err(Error::Unsupported(format!(
                "fragment shader input {} (GLSL ES 3.00 has none)",
                other.name()
            ))),
        }
    }

    fn linked_varying(
        &mut self,
        semantic: Semantic,
        index: u32,
        qualifier: &str,
        varying: Varying,
    ) -> Option<String> {
        if !self.vertex_writes(semantic, index) {
            return None;
        }
        let name = varying_name(semantic, index);
        self.declare_varying("in", qualifier, &name, varying);
        Some(name)
    }

    /// `gl_FragCoord` with the origin and pixel centre the shader declared. GL's is lower-left
    /// with half-integer centres, measured from row 0 (`ShaderKey::lower_left_origin`).
    fn frag_coord(&mut self) -> String {
        self.info.reads_frag_coord = true;
        let flip = self.coord_origin_lower_left != self.key.lower_left_origin;
        if !flip && !self.pixel_center_integer {
            return "gl_FragCoord".into();
        }
        let center = if self.pixel_center_integer {
            " - 0.5"
        } else {
            ""
        };
        let y = if flip {
            self.info.uses_framebuffer_height = true;
            format!("{FRAMEBUFFER_HEIGHT_UNIFORM} - gl_FragCoord.y{center}")
        } else {
            format!("gl_FragCoord.y{center}")
        };
        format!("vec4(gl_FragCoord.x{center}, {y}, gl_FragCoord.z, gl_FragCoord.w)")
    }

    /// GL's `gl_PointCoord` counts t down from the point's highest row; Gallium's upper-left
    /// sprite mode counts it from its upper side, which is row 0 unless the framebuffer is
    /// lower-left.
    fn point_coord(&mut self) -> String {
        self.info.reads_point_coord = true;
        if self.key.sprite_coord_lower_left == self.key.lower_left_origin {
            "vec4(gl_PointCoord.x, 1.0 - gl_PointCoord.y, 0.0, 1.0)".into()
        } else {
            "vec4(gl_PointCoord, 0.0, 1.0)".into()
        }
    }

    fn system_value_kind(semantic: Semantic) -> Kind {
        match semantic {
            Semantic::InstanceId | Semantic::VertexId | Semantic::VertexIdNoBase => Kind::Int,
            _ => Kind::Float,
        }
    }

    fn system_value(&mut self, semantic: Semantic) -> Result<String, Error> {
        match (self.stage, semantic) {
            (Stage::Vertex, Semantic::InstanceId) => Ok("ivec4(gl_InstanceID, 0, 0, 0)".into()),
            // GLES 3.0 draws have no base vertex, so the two are the same.
            (Stage::Vertex, Semantic::VertexId | Semantic::VertexIdNoBase) => {
                Ok("ivec4(gl_VertexID, 0, 0, 0)".into())
            }
            (Stage::Fragment, Semantic::Position) => Ok(self.frag_coord()),
            (Stage::Fragment, Semantic::Face) => {
                self.info.reads_front_facing = true;
                Ok("vec4(gl_FrontFacing ? 1.0 : -1.0, 0.0, 0.0, 1.0)".into())
            }
            (_, other) => Err(Error::Unsupported(format!(
                "system value {} (GLSL ES 3.00 has none)",
                other.name()
            ))),
        }
    }

    /// Where `register` lives and how its bits are held. `writing` refuses the read-only files.
    fn access(&mut self, register: &Register, writing: bool) -> Result<Access, Error> {
        const IDENTITY: [u8; 4] = [0, 1, 2, 3];
        let file = register.file;
        if register.dimension.is_some() && file != File::Constant {
            return Err(Error::Unsupported(format!(
                "two-dimensional {file:?} registers"
            )));
        }
        if writing && !matches!(file, File::Temporary | File::Output | File::Address) {
            return Err(Error::Invalid(format!("a write to {file:?} registers")));
        }
        let undeclared = || Error::Invalid(format!("{file:?}[{}] is not declared", register.index));
        let direct_index = || u32::try_from(register.index).map_err(|_| undeclared());
        let access = |expression: String, kind: Kind| Access {
            expression,
            kind,
            permutation: IDENTITY,
        };
        match file {
            File::Temporary => {
                if let Some(indirect) = &register.indirect {
                    return self.indirect_temporary(register.index, indirect);
                }
                let index = direct_index()?;
                match self.temporaries.get(&index) {
                    Some(TemporaryHome::Single) => Ok(access(format!("temp{index}"), Kind::Uint)),
                    Some(&TemporaryHome::Array { id, first }) => Ok(access(
                        format!("temp_array{id}[{}]", index - first),
                        Kind::Uint,
                    )),
                    None => Err(undeclared()),
                }
            }
            File::Output | File::Input | File::SystemValue | File::Address => {
                if register.indirect.is_some() {
                    return Err(Error::Unsupported(format!("indirect {file:?} registers")));
                }
                let index = direct_index()?;
                match file {
                    File::Output if self.outputs.contains_key(&index) => {
                        Ok(access(format!("out_{index}"), Kind::Uint))
                    }
                    File::Address if self.addresses.contains(&index) => {
                        Ok(access(format!("addr{index}"), Kind::Int))
                    }
                    File::SystemValue => {
                        let semantic = *self.system_values.get(&index).ok_or_else(undeclared)?;
                        Ok(access(
                            format!("sv_{index}"),
                            Self::system_value_kind(semantic),
                        ))
                    }
                    File::Input if self.inputs.contains_key(&index) => Ok(self.input_access(index)),
                    _ => Err(undeclared()),
                }
            }
            File::Constant => {
                let buffer = match register.dimension {
                    None => 0,
                    Some(dimension) if dimension.indirect.is_none() => {
                        u32::try_from(dimension.index).map_err(|_| undeclared())?
                    }
                    Some(_) => {
                        return Err(Error::Unsupported(
                            "indexing constant buffers indirectly (GLSL ES 3.10)".into(),
                        ));
                    }
                };
                let length = *self.constant_buffers.get(&buffer).ok_or_else(undeclared)?;
                let array = if buffer == 0 {
                    format!("{}_const", self.prefix)
                } else {
                    format!("{}_ubo{buffer}_data", self.prefix)
                };
                let index = self.array_index(register, length)?;
                Ok(access(format!("{array}[{index}]"), Kind::Uint))
            }
            File::Immediate => {
                let length = u32::try_from(self.program.immediates.len()).unwrap_or(u32::MAX);
                if length == 0 {
                    return Err(undeclared());
                }
                let index = self.array_index(register, length)?;
                self.indirect_immediates = true;
                Ok(access(format!("immediates[{index}]"), Kind::Uint))
            }
            _ => Err(Error::Invalid(format!("{file:?} registers as an operand"))),
        }
    }

    fn input_access(&self, index: u32) -> Access {
        let mut permutation = [0, 1, 2, 3];
        let bit = if index < 32 { 1u32 << index } else { 0 };
        let kind = match self.stage {
            Stage::Vertex if self.key.attribute_signed_int_mask & bit != 0 => Kind::Int,
            Stage::Vertex if self.key.attribute_unsigned_int_mask & bit != 0 => Kind::Uint,
            _ => Kind::Float,
        };
        if self.stage == Stage::Vertex && self.key.attribute_bgra_mask & bit != 0 {
            permutation = [2, 1, 0, 3];
        }
        Access {
            expression: format!("in_{index}"),
            kind,
            permutation,
        }
    }

    /// The index into an array of `length` vectors: a literal, or the indirect value plus the
    /// offset clamped into the array (out of range is undefined in GLSL; TGSI says nothing).
    fn array_index(&mut self, register: &Register, length: u32) -> Result<String, Error> {
        match &register.indirect {
            None => {
                let index = u32::try_from(register.index)
                    .ok()
                    .filter(|&index| index < length)
                    .ok_or_else(|| {
                        Error::Invalid(format!(
                            "{:?}[{}] is past its declaration",
                            register.file, register.index
                        ))
                    })?;
                Ok(format!("{index}"))
            }
            Some(indirect) => {
                let value = self.indirect_value(indirect)?;
                Ok(clamped_index(&value, i64::from(register.index), length))
            }
        }
    }

    fn indirect_temporary(&mut self, offset: i32, indirect: &Indirect) -> Result<Access, Error> {
        // `TEMP[ADDR[0].x+2](1)` stays inside `ARRAY(1)`; without an id, the array holding the
        // base register is the one meant.
        let id = if indirect.array_id != 0 {
            indirect.array_id
        } else {
            let base = u32::try_from(offset)
                .ok()
                .and_then(|base| self.temporaries.get(&base));
            match base {
                Some(&TemporaryHome::Array { id, .. }) => id,
                _ => {
                    return Err(Error::Unsupported(
                        "indirect addressing of temporaries outside an array".into(),
                    ));
                }
            }
        };
        let &(first, length) = self
            .temporary_arrays
            .get(&id)
            .ok_or_else(|| Error::Invalid(format!("array {id} is not declared")))?;
        let value = self.indirect_value(indirect)?;
        let index = clamped_index(&value, i64::from(offset) - i64::from(first), length);
        Ok(Access {
            expression: format!("temp_array{id}[{index}]"),
            kind: Kind::Uint,
            permutation: [0, 1, 2, 3],
        })
    }

    fn indirect_value(&mut self, indirect: &Indirect) -> Result<String, Error> {
        let channel = CHANNEL_NAMES[usize::from(indirect.component & 3)];
        let register = Register {
            file: indirect.file,
            index: indirect.index as i32,
            indirect: None,
            dimension: None,
        };
        match indirect.file {
            File::Address | File::Temporary => {
                let access = self.access(&register, false)?;
                let value = format!("{}.{channel}", access.expression);
                Ok(bitcast(&value, access.kind, Kind::Int, 1))
            }
            other => Err(Error::Unsupported(format!(
                "indirect addressing through {other:?}"
            ))),
        }
    }

    /// A source operand as `width = channels.len()` channels of `kind`: `channels` are the
    /// instruction's channels, which the operand's swizzle maps to the register's.
    fn source(&mut self, source: &Source, kind: Kind, channels: &[u8]) -> Result<String, Error> {
        let register = &source.register;
        if register.file == File::Immediate && register.indirect.is_none() {
            let immediate = usize::try_from(register.index)
                .ok()
                .and_then(|index| self.program.immediates.get(index))
                .ok_or_else(|| {
                    Error::Invalid(format!("IMM[{}] is not declared", register.index))
                })?;
            return Ok(immediate_literal(immediate, source, kind, channels));
        }
        let access = self.access(register, false)?;
        let picked: Vec<u8> = channels
            .iter()
            .map(|&channel| access.permutation[usize::from(source.swizzle[usize::from(channel)])])
            .collect();
        let mut expression = access.expression;
        if picked != [0, 1, 2, 3] {
            expression.push_str(&swizzle_suffix(&picked));
        }
        let width = channels.len();
        let mut value = bitcast(&expression, access.kind, kind, width);
        if source.absolute {
            value = match kind {
                Kind::Uint => {
                    format!(
                        "{}(abs({}({value})))",
                        type_name(Kind::Uint, width),
                        type_name(Kind::Int, width)
                    )
                }
                _ => format!("abs({value})"),
            };
        }
        if source.negate {
            value = match kind {
                Kind::Uint => {
                    format!(
                        "{}(-{}({value}))",
                        type_name(Kind::Uint, width),
                        type_name(Kind::Int, width)
                    )
                }
                _ => format!("(-{value})"),
            };
        }
        Ok(value)
    }

    /// `destination = value`, `value` being `width` channels of `kind`, one per write-mask bit.
    fn store(
        &mut self,
        destination: &Destination,
        value: &str,
        kind: Kind,
        saturate: bool,
    ) -> Result<(), Error> {
        let access = self.access(&destination.register, true)?;
        let channels = mask_channels(destination.write_mask);
        let mut target = access.expression;
        if destination.write_mask != WRITE_MASK_ALL {
            target.push_str(&swizzle_suffix(&channels));
        }
        // Saturation is a float modifier; on integer results it means nothing.
        let value = if saturate && kind == Kind::Float {
            format!("clamp({}, 0.0, 1.0)", unwrap(value))
        } else {
            value.to_string()
        };
        let value = bitcast(&value, kind, access.kind, channels.len());
        self.line(&format!("{target} = {};", unwrap(&value)))
    }

    /// Writes one statement of the body.
    fn line(&mut self, text: &str) -> Result<(), Error> {
        if let Some(Flow::Switch { has_label: false }) = self.flow.last() {
            return Err(Error::Invalid(
                "a statement before a switch's first case".into(),
            ));
        }
        for _ in 0..self.depth {
            self.body.push_str(INDENT);
        }
        self.body.push_str(text);
        self.body.push('\n');
        self.after_label = false;
        Ok(())
    }

    fn assemble(&mut self) -> Result<String, Error> {
        let mut text = String::new();
        let highp = match self.dialect {
            Dialect::Gles300 => {
                text.push_str("#version 300 es\nprecision highp float;\nprecision highp int;\n");
                "highp "
            }
            Dialect::Glsl330 => {
                text.push_str("#version 330 core\n");
                ""
            }
        };
        text.push('\n');
        let prefix = self.prefix;
        if self.info.uses_flip_y {
            let _ = writeln!(text, "uniform bool {FLIP_Y_UNIFORM};");
        }
        if self.info.uses_framebuffer_height {
            let _ = writeln!(text, "uniform float {FRAMEBUFFER_HEIGHT_UNIFORM};");
        }
        if self.info.uses_alpha_reference {
            let _ = writeln!(text, "uniform float {ALPHA_REFERENCE_UNIFORM};");
        }
        if self.info.uses_point_size {
            let _ = writeln!(text, "uniform float {POINT_SIZE_UNIFORM};");
        }
        for (&buffer, &vectors) in &self.constant_buffers {
            if buffer == 0 {
                let _ = writeln!(text, "uniform uvec4 {prefix}_const[{vectors}];");
                self.info.constant_vectors = vectors;
            } else {
                let name = format!("{prefix}_ubo{buffer}");
                let _ = writeln!(
                    text,
                    "layout(std140) uniform {name} {{ uvec4 {name}_data[{vectors}]; }};"
                );
                self.info.uniform_blocks.push(UniformBlock {
                    index: buffer,
                    name,
                    vectors,
                });
            }
        }
        for (&slot, sampler) in &self.samplers {
            let glsl_type = texture::sampler_type(sampler.target, sampler.return_type)?;
            let name = format!("{prefix}_samp{slot}");
            let _ = writeln!(text, "uniform {highp}{glsl_type} {name};");
            let level_count_uniform = sampler.needs_level_count.then(|| {
                let uniform = format!("{name}_levels");
                let _ = writeln!(text, "uniform int {uniform};");
                uniform
            });
            self.info.samplers.push(Sampler {
                slot,
                name,
                target: sampler.target,
                return_type: sampler.return_type,
                level_count_uniform,
            });
        }
        if self.stage == Stage::Vertex {
            for &register in self.inputs.keys() {
                let access = self.input_access(register);
                let (glsl_type, kind) = match access.kind {
                    Kind::Int => ("ivec4", AttributeKind::SignedInt),
                    Kind::Uint => ("uvec4", AttributeKind::UnsignedInt),
                    Kind::Float => ("vec4", AttributeKind::Float),
                };
                let _ = writeln!(
                    text,
                    "layout(location = {register}) in {glsl_type} in_{register};"
                );
                self.info.attributes.push(Attribute {
                    location: register,
                    kind,
                });
            }
        }
        for declaration in self.varying_declarations.values() {
            let _ = writeln!(text, "{declaration}");
        }
        for buffer in 0..MAX_COLOR_BUFFERS as u8 {
            let bit = 1 << buffer;
            if self.info.color_outputs & bit == 0 {
                continue;
            }
            let glsl_type = if self.key.color_buffer_signed_int_mask & bit != 0 {
                "ivec4"
            } else if self.key.color_buffer_unsigned_int_mask & bit != 0 {
                "uvec4"
            } else {
                "vec4"
            };
            let _ = writeln!(
                text,
                "layout(location = {buffer}) out {glsl_type} fsout_c{buffer};"
            );
        }
        if self.indirect_immediates {
            let count = self.program.immediates.len();
            let values: Vec<String> = self
                .program
                .immediates
                .iter()
                .map(|immediate| {
                    let [x, y, z, w] = immediate.bits;
                    format!("uvec4({x:#x}u, {y:#x}u, {z:#x}u, {w:#x}u)")
                })
                .collect();
            let _ = writeln!(
                text,
                "const uvec4 immediates[{count}] = uvec4[{count}]({});",
                values.join(", ")
            );
        }
        if self.stage == Stage::Fragment {
            for &register in self.inputs.keys() {
                let _ = writeln!(text, "vec4 in_{register};");
            }
        }
        for (&register, &semantic) in &self.system_values {
            let glsl_type = type_name(Self::system_value_kind(semantic), 4);
            let _ = writeln!(text, "{glsl_type} sv_{register};");
        }
        for register in &self.addresses {
            let _ = writeln!(text, "ivec4 addr{register};");
        }
        for (&register, home) in &self.temporaries {
            if let TemporaryHome::Single = home {
                let _ = writeln!(text, "uvec4 temp{register};");
            }
        }
        for (id, (_, length)) in &self.temporary_arrays {
            let _ = writeln!(text, "uvec4 temp_array{id}[{length}];");
        }
        for register in self.outputs.keys() {
            let _ = writeln!(text, "uvec4 out_{register};");
        }
        for helper in &self.helpers {
            text.push('\n');
            match *helper {
                Helper::Select(width) => {
                    let condition = match width {
                        2 => "bvec2",
                        3 => "bvec3",
                        _ => "bvec4",
                    };
                    let value = type_name(Kind::Uint, width);
                    let channels: Vec<String> = CHANNEL_NAMES[..width.clamp(2, 4)]
                        .iter()
                        .map(|channel| format!("condition.{channel} ? a.{channel} : b.{channel}"))
                        .collect();
                    let _ = writeln!(
                        text,
                        "{value} virgl_select({condition} condition, {value} a, {value} b)\n{{\n{INDENT}return {value}({});\n}}",
                        channels.join(", ")
                    );
                }
                Helper::Swizzle(slot) => {
                    let sampler = self.samplers.get(&slot).copied();
                    let return_type = sampler.map_or(ReturnType::Float, |s| s.return_type);
                    let swizzle = self
                        .key
                        .sampler_swizzle
                        .get(slot as usize)
                        .copied()
                        .unwrap_or_default();
                    text.push_str(&texture::swizzle_function(
                        prefix,
                        slot,
                        return_type,
                        swizzle,
                    ));
                }
            }
        }
        text.push_str("\nvoid main()\n{\n");
        text.push_str(&self.prologue);
        text.push_str(&self.body);
        text.push_str("}\n");
        Ok(text)
    }
}

fn clamped_index(value: &str, offset: i64, length: u32) -> String {
    let last = length.saturating_sub(1);
    let sum = match offset {
        0 => value.to_string(),
        offset if offset > 0 => format!("{value} + {offset}"),
        offset => format!("{value} - {}", -offset),
    };
    format!("clamp({sum}, 0, {last})")
}

/// An immediate operand folded to a literal, modifiers included.
fn immediate_literal(
    immediate: &Immediate,
    source: &Source,
    kind: Kind,
    channels: &[u8],
) -> String {
    const SIGN: u32 = 0x8000_0000;
    let values: Vec<String> = channels
        .iter()
        .map(|&channel| {
            let mut bits = immediate.bits[usize::from(source.swizzle[usize::from(channel)])];
            match kind {
                Kind::Float => {
                    if source.absolute {
                        bits &= !SIGN;
                    }
                    if source.negate {
                        bits ^= SIGN;
                    }
                    if immediate.kind == ImmediateType::Float32 {
                        float_literal(bits)
                    } else {
                        // An integer immediate read as a float is its bits, not its value.
                        format!("uintBitsToFloat({bits:#010x}u)")
                    }
                }
                Kind::Int | Kind::Uint => {
                    let mut value = bits as i32;
                    if source.absolute {
                        value = value.wrapping_abs();
                    }
                    if source.negate {
                        value = value.wrapping_neg();
                    }
                    if kind == Kind::Int {
                        int_literal(value)
                    } else {
                        format!("{}u", value as u32)
                    }
                }
            }
        })
        .collect();
    let type_name = type_name(kind, values.len());
    match values.as_slice() {
        [value] if value.starts_with('-') => format!("({value})"),
        [value] => value.clone(),
        [first, rest @ ..] if rest.iter().all(|value| value == first) => {
            format!("{type_name}({first})")
        }
        _ => format!("{type_name}({})", values.join(", ")),
    }
}
