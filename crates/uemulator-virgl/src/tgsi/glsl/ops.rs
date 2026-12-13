//! Arithmetic, conversions and flow control. Each TGSI instruction becomes one GLSL statement
//! (two for `KILL_IF`-style conditionals), computed on the destination's write-mask channels
//! only, so `MUL TEMP[0].xy, ...` becomes a `vec2` expression stored to `temp0.xy`.
//!
//! The opcode semantics are those of Gallium's `tgsi.rst`; the GLSL each becomes was chosen
//! with virglrenderer's `vrend_shader.c` alongside, minus what GLSL ES 3.00 lacks.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::names::{File, Opcode};
use super::super::parse::Instruction;
use super::super::{Error, Stage};
use super::{Flow, Helper, Kind, MAX_NESTING, Translator, mask_channels, type_name, unwrap};

use Kind::{Float, Int, Uint};

/// `if (cond) discard;`-style comparisons: the GLSL vector function and scalar operator.
struct Comparison {
    function: &'static str,
    operator: &'static str,
}

const LESS: Comparison = Comparison {
    function: "lessThan",
    operator: "<",
};
const GREATER_EQUAL: Comparison = Comparison {
    function: "greaterThanEqual",
    operator: ">=",
};
const EQUAL: Comparison = Comparison {
    function: "equal",
    operator: "==",
};
const NOT_EQUAL: Comparison = Comparison {
    function: "notEqual",
    operator: "!=",
};
const GREATER: Comparison = Comparison {
    function: "greaterThan",
    operator: ">",
};
const LESS_EQUAL: Comparison = Comparison {
    function: "lessThanEqual",
    operator: "<=",
};

/// TGSI's integer comparisons answer with all bits set for true.
const TRUE_BITS: &str = "0xffffffffu";

fn compare(comparison: &Comparison, a: &str, b: &str, width: usize) -> String {
    if width == 1 {
        format!("{} {} {}", a, comparison.operator, b)
    } else {
        format!("{}({}, {})", comparison.function, unwrap(a), unwrap(b))
    }
}

/// `SLT`-style: 1.0 or 0.0.
fn float_set(comparison: &Comparison, sources: &[String], width: usize) -> String {
    let test = compare(comparison, &sources[0], &sources[1], width);
    format!("{}({test})", type_name(Float, width))
}

/// `FSLT`-style: ~0 or 0.
fn mask_set(comparison: &Comparison, sources: &[String], width: usize) -> String {
    let test = compare(comparison, &sources[0], &sources[1], width);
    format!("({}({test}) * {TRUE_BITS})", type_name(Uint, width))
}

fn call(function: &str, sources: &[String]) -> String {
    let arguments: Vec<&str> = sources.iter().map(|source| unwrap(source)).collect();
    format!("{function}({})", arguments.join(", "))
}

fn binary(operator: &str, sources: &[String]) -> String {
    format!("({} {operator} {})", sources[0], sources[1])
}

impl Translator<'_> {
    pub(super) fn body(&mut self) -> Result<(), Error> {
        let program = self.program;
        let mut ended = false;
        for (number, instruction) in program.instructions.iter().enumerate() {
            if ended {
                return Err(if instruction.opcode == Opcode::Bgnsub {
                    Error::Unsupported("subroutines".into())
                } else {
                    Error::Invalid(format!("instruction {number} follows END"))
                });
            }
            if instruction.sources.len() != usize::from(instruction.opcode.info().sources)
                || instruction.destinations.len()
                    != usize::from(instruction.opcode.info().destinations)
            {
                return Err(Error::Invalid(format!("instruction {number}'s operands")));
            }
            ended = self.instruction(instruction).map_err(|error| match error {
                Error::Invalid(what) => Error::Invalid(format!("instruction {number}: {what}")),
                Error::Unsupported(what) => {
                    Error::Unsupported(format!("instruction {number}: {what}"))
                }
                other => other,
            })?;
        }
        if !ended {
            return Err(Error::Invalid("no END".into()));
        }
        Ok(())
    }

    /// Lowers one instruction; true for `END`.
    fn instruction(&mut self, instruction: &Instruction) -> Result<bool, Error> {
        use Opcode as O;
        let opcode = instruction.opcode;
        let fragment_only =
            |what: &str| Error::Invalid(format!("{what} outside a fragment shader"));
        match opcode {
            O::Mov => {
                // Untyped: the bits move as they are, unless a modifier makes it float math.
                let source = &instruction.sources[0];
                if instruction.saturate || source.negate || source.absolute {
                    self.componentwise(instruction, &[Float], Float, |s, _| s[0].clone())?;
                } else {
                    self.componentwise(instruction, &[Uint], Uint, |s, _| s[0].clone())?;
                }
            }
            O::Add => self.componentwise(instruction, &[Float], Float, |s, _| binary("+", s))?,
            O::Mul => self.componentwise(instruction, &[Float], Float, |s, _| binary("*", s))?,
            O::Div => self.componentwise(instruction, &[Float], Float, |s, _| binary("/", s))?,
            // GLSL ES 3.00 has no `fma`; Gallium allows an unfused one.
            O::Mad | O::Fma => self.componentwise(instruction, &[Float], Float, |s, _| {
                format!("({} * {} + {})", s[0], s[1], s[2])
            })?,
            O::Min => self.componentwise(instruction, &[Float], Float, |s, _| call("min", s))?,
            O::Max => self.componentwise(instruction, &[Float], Float, |s, _| call("max", s))?,
            // dst = src0 * src1 + (1 - src0) * src2.
            O::Lrp => self.componentwise(instruction, &[Float], Float, |s, _| {
                call("mix", &[s[2].clone(), s[1].clone(), s[0].clone()])
            })?,
            O::Frc => self.componentwise(instruction, &[Float], Float, |s, _| call("fract", s))?,
            O::Flr => self.componentwise(instruction, &[Float], Float, |s, _| call("floor", s))?,
            O::Ceil => self.componentwise(instruction, &[Float], Float, |s, _| call("ceil", s))?,
            O::Trunc => {
                self.componentwise(instruction, &[Float], Float, |s, _| call("trunc", s))?
            }
            // TGSI rounds half to even (it is what GLSL's `round` usually does, but only
            // `roundEven` promises it).
            O::Round => {
                self.componentwise(instruction, &[Float], Float, |s, _| call("roundEven", s))?;
            }
            O::Ssg => self.componentwise(instruction, &[Float], Float, |s, _| call("sign", s))?,
            // `ldexp` is GLSL ES 3.10.
            O::Ldexp => self.componentwise(instruction, &[Float, Int], Float, |s, width| {
                format!(
                    "({} * exp2({}({})))",
                    s[0],
                    type_name(Float, width),
                    unwrap(&s[1])
                )
            })?,
            O::Rcp => self.scalar(instruction, Float, 1, |s| format!("(1.0 / {})", s[0]))?,
            O::Rsq => self.scalar(instruction, Float, 1, |s| call("inversesqrt", s))?,
            O::Sqrt => self.scalar(instruction, Float, 1, |s| call("sqrt", s))?,
            O::Ex2 => self.scalar(instruction, Float, 1, |s| call("exp2", s))?,
            O::Lg2 => self.scalar(instruction, Float, 1, |s| call("log2", s))?,
            O::Pow => self.scalar(instruction, Float, 1, |s| call("pow", s))?,
            O::Sin => self.scalar(instruction, Float, 1, |s| call("sin", s))?,
            O::Cos => self.scalar(instruction, Float, 1, |s| call("cos", s))?,
            O::Dp2 => self.scalar(instruction, Float, 2, |s| call("dot", s))?,
            O::Dp3 => self.scalar(instruction, Float, 3, |s| call("dot", s))?,
            O::Dp4 => self.scalar(instruction, Float, 4, |s| call("dot", s))?,
            O::Slt => {
                self.componentwise(instruction, &[Float], Float, |s, w| float_set(&LESS, s, w))?
            }
            O::Sge => self.componentwise(instruction, &[Float], Float, |s, w| {
                float_set(&GREATER_EQUAL, s, w)
            })?,
            O::Seq => {
                self.componentwise(instruction, &[Float], Float, |s, w| float_set(&EQUAL, s, w))?
            }
            O::Sne => {
                self.componentwise(instruction, &[Float], Float, |s, w| {
                    float_set(&NOT_EQUAL, s, w)
                })?;
            }
            O::Sgt => self.componentwise(instruction, &[Float], Float, |s, w| {
                float_set(&GREATER, s, w)
            })?,
            O::Sle => {
                self.componentwise(instruction, &[Float], Float, |s, w| {
                    float_set(&LESS_EQUAL, s, w)
                })?;
            }
            O::Fslt => {
                self.componentwise(instruction, &[Float], Uint, |s, w| mask_set(&LESS, s, w))?
            }
            O::Fsge => self.componentwise(instruction, &[Float], Uint, |s, w| {
                mask_set(&GREATER_EQUAL, s, w)
            })?,
            O::Fseq => {
                self.componentwise(instruction, &[Float], Uint, |s, w| mask_set(&EQUAL, s, w))?
            }
            O::Fsne => {
                self.componentwise(instruction, &[Float], Uint, |s, w| {
                    mask_set(&NOT_EQUAL, s, w)
                })?;
            }
            O::Islt => {
                self.componentwise(instruction, &[Int], Uint, |s, w| mask_set(&LESS, s, w))?
            }
            O::Isge => {
                self.componentwise(instruction, &[Int], Uint, |s, w| {
                    mask_set(&GREATER_EQUAL, s, w)
                })?;
            }
            O::Uslt => {
                self.componentwise(instruction, &[Uint], Uint, |s, w| mask_set(&LESS, s, w))?
            }
            O::Usge => {
                self.componentwise(instruction, &[Uint], Uint, |s, w| {
                    mask_set(&GREATER_EQUAL, s, w)
                })?;
            }
            O::Useq => {
                self.componentwise(instruction, &[Uint], Uint, |s, w| mask_set(&EQUAL, s, w))?
            }
            O::Usne => {
                self.componentwise(instruction, &[Uint], Uint, |s, w| {
                    mask_set(&NOT_EQUAL, s, w)
                })?;
            }
            // dst = src0 < 0 ? src1 : src2. `mix` with a bool vector selects, it does not blend.
            O::Cmp => self.componentwise(instruction, &[Float], Float, |s, width| {
                if width == 1 {
                    format!("({} < 0.0 ? {} : {})", s[0], s[1], s[2])
                } else {
                    format!(
                        "mix({}, {}, lessThan({}, {}(0.0)))",
                        unwrap(&s[2]),
                        unwrap(&s[1]),
                        unwrap(&s[0]),
                        type_name(Float, width)
                    )
                }
            })?,
            // dst = src0 != 0 ? src1 : src2, on bits.
            O::Ucmp => {
                let width = mask_channels(instruction.destinations[0].write_mask).len();
                if width > 1 {
                    self.helpers.insert(Helper::Select(width));
                }
                self.componentwise(instruction, &[Uint], Uint, |s, width| {
                    if width == 1 {
                        format!("({} != 0u ? {} : {})", s[0], s[1], s[2])
                    } else {
                        format!(
                            "virgl_select(notEqual({}, {}(0u)), {}, {})",
                            unwrap(&s[0]),
                            type_name(Uint, width),
                            unwrap(&s[1]),
                            unwrap(&s[2])
                        )
                    }
                })?;
            }
            O::I2f => self.componentwise(instruction, &[Int], Float, |s, w| {
                format!("{}({})", type_name(Float, w), unwrap(&s[0]))
            })?,
            O::U2f => self.componentwise(instruction, &[Uint], Float, |s, w| {
                format!("{}({})", type_name(Float, w), unwrap(&s[0]))
            })?,
            O::F2i => self.componentwise(instruction, &[Float], Int, |s, w| {
                format!("{}({})", type_name(Int, w), unwrap(&s[0]))
            })?,
            O::F2u => self.componentwise(instruction, &[Float], Uint, |s, w| {
                format!("{}({})", type_name(Uint, w), unwrap(&s[0]))
            })?,
            O::Iabs => self.componentwise(instruction, &[Int], Int, |s, _| call("abs", s))?,
            O::Ineg => {
                self.componentwise(instruction, &[Int], Int, |s, _| format!("(-{})", s[0]))?
            }
            O::Issg => self.componentwise(instruction, &[Int], Int, |s, _| call("sign", s))?,
            O::Imax => self.componentwise(instruction, &[Int], Int, |s, _| call("max", s))?,
            O::Imin => self.componentwise(instruction, &[Int], Int, |s, _| call("min", s))?,
            O::Umax => self.componentwise(instruction, &[Uint], Uint, |s, _| call("max", s))?,
            O::Umin => self.componentwise(instruction, &[Uint], Uint, |s, _| call("min", s))?,
            // Two's complement makes unsigned add and multiply right for signed values too.
            O::Uadd => self.componentwise(instruction, &[Uint], Uint, |s, _| binary("+", s))?,
            O::Umul => self.componentwise(instruction, &[Uint], Uint, |s, _| binary("*", s))?,
            O::Umad => self.componentwise(instruction, &[Uint], Uint, |s, _| {
                format!("({} * {} + {})", s[0], s[1], s[2])
            })?,
            // Division by zero is undefined in GLSL; TGSI wants ~0 from UDIV. Not emulated.
            O::Idiv => self.componentwise(instruction, &[Int], Int, |s, _| binary("/", s))?,
            O::Udiv => self.componentwise(instruction, &[Uint], Uint, |s, _| binary("/", s))?,
            O::Umod => self.componentwise(instruction, &[Uint], Uint, |s, _| binary("%", s))?,
            O::Mod => self.componentwise(instruction, &[Int], Int, |s, _| binary("%", s))?,
            O::And => self.componentwise(instruction, &[Uint], Uint, |s, _| binary("&", s))?,
            O::Or => self.componentwise(instruction, &[Uint], Uint, |s, _| binary("|", s))?,
            O::Xor => self.componentwise(instruction, &[Uint], Uint, |s, _| binary("^", s))?,
            O::Not => {
                self.componentwise(instruction, &[Uint], Uint, |s, _| format!("(~{})", s[0]))?
            }
            // TGSI shifts by the count's low five bits; GLSL leaves 32 and up undefined.
            O::Shl => self.componentwise(instruction, &[Uint], Uint, |s, _| {
                format!("({} << ({} & 31u))", s[0], s[1])
            })?,
            O::Ishr => self.componentwise(instruction, &[Int, Uint], Int, |s, _| {
                format!("({} >> ({} & 31u))", s[0], s[1])
            })?,
            O::Ushr => self.componentwise(instruction, &[Uint], Uint, |s, _| {
                format!("({} >> ({} & 31u))", s[0], s[1])
            })?,
            // ARL rounds down, UARL takes an integer.
            O::Arl => self.componentwise(instruction, &[Float], Int, |s, w| {
                format!("{}(floor({}))", type_name(Int, w), unwrap(&s[0]))
            })?,
            O::Uarl => self.componentwise(instruction, &[Int], Int, |s, _| s[0].clone())?,
            // GLSL ES 3.00 has no fine derivatives; the coarse ones are what most GPUs give.
            O::Ddx | O::DdxFine | O::Ddy | O::DdyFine => {
                if self.stage != Stage::Fragment {
                    return Err(fragment_only("a derivative"));
                }
                let function = if matches!(opcode, O::Ddx | O::DdxFine) {
                    "dFdx"
                } else {
                    "dFdy"
                };
                self.componentwise(instruction, &[Float], Float, |s, _| call(function, s))?;
            }
            O::Kill => {
                if self.stage != Stage::Fragment {
                    return Err(fragment_only("KILL"));
                }
                self.info.discards = true;
                self.line("discard;")?;
            }
            O::KillIf => {
                if self.stage != Stage::Fragment {
                    return Err(fragment_only("KILL_IF"));
                }
                let value = self.source(&instruction.sources[0], Float, &[0, 1, 2, 3])?;
                self.info.discards = true;
                self.line(&format!(
                    "if (any(lessThan({}, vec4(0.0)))) discard;",
                    unwrap(&value)
                ))?;
            }
            O::If | O::Uif => {
                let (kind, zero) = if opcode == O::If {
                    (Float, "0.0")
                } else {
                    (Uint, "0u")
                };
                let condition = self.source(&instruction.sources[0], kind, &[0])?;
                self.line(&format!("if ({condition} != {zero}) {{"))?;
                self.open(Flow::If { has_else: false })?;
            }
            O::Else => {
                match self.flow.last_mut() {
                    Some(Flow::If { has_else }) if !*has_else => *has_else = true,
                    _ => return Err(Error::Invalid("ELSE without IF".into())),
                }
                self.depth -= 1;
                self.line("} else {")?;
                self.depth += 1;
            }
            O::Endif => {
                if !matches!(self.flow.last(), Some(Flow::If { .. })) {
                    return Err(Error::Invalid("ENDIF without IF".into()));
                }
                self.close()?;
                self.line("}")?;
            }
            O::Bgnloop => {
                self.line("while (true) {")?;
                self.open(Flow::Loop)?;
            }
            O::Endloop => {
                if self.flow.last() != Some(&Flow::Loop) {
                    return Err(Error::Invalid("ENDLOOP without BGNLOOP".into()));
                }
                self.close()?;
                self.line("}")?;
            }
            O::Brk => {
                let inside = self
                    .flow
                    .iter()
                    .any(|flow| matches!(flow, Flow::Loop | Flow::Switch { .. }));
                if !inside {
                    return Err(Error::Invalid("BRK outside a loop or switch".into()));
                }
                self.line("break;")?;
            }
            O::Cont => {
                if !self.flow.contains(&Flow::Loop) {
                    return Err(Error::Invalid("CONT outside a loop".into()));
                }
                self.line("continue;")?;
            }
            O::Switch => {
                let value = self.source(&instruction.sources[0], Int, &[0])?;
                self.line(&format!("switch ({}) {{", unwrap(&value)))?;
                // Labels go one level in, the statements under them two.
                self.open(Flow::Switch { has_label: false })?;
                self.depth += 1;
            }
            O::Case | O::Default => {
                let label = if opcode == O::Case {
                    // GLSL wants a constant expression; Mesa always cases on an immediate.
                    let source = &instruction.sources[0];
                    if source.register.file != File::Immediate || source.register.indirect.is_some()
                    {
                        return Err(Error::Unsupported("CASE on a register".into()));
                    }
                    format!("case {}:", self.source(source, Int, &[0])?)
                } else {
                    "default:".into()
                };
                match self.flow.last_mut() {
                    Some(Flow::Switch { has_label }) => *has_label = true,
                    _ => return Err(Error::Invalid("CASE or DEFAULT outside a switch".into())),
                }
                self.depth -= 1;
                self.line(&label)?;
                self.depth += 1;
                self.after_label = true;
            }
            O::Endswitch => {
                if !matches!(self.flow.last(), Some(Flow::Switch { .. })) {
                    return Err(Error::Invalid("ENDSWITCH without SWITCH".into()));
                }
                // GLSL ES rejects a label with nothing after it at the end of a switch.
                if self.after_label {
                    self.line("break;")?;
                }
                self.depth -= 1;
                self.close()?;
                self.line("}")?;
            }
            O::Ret => {
                self.write_epilogue()?;
                self.line("return;")?;
            }
            O::End => {
                if !self.flow.is_empty() {
                    return Err(Error::Invalid("END inside flow control".into()));
                }
                self.write_epilogue()?;
                return Ok(true);
            }
            O::Nop => {}
            O::Tex
            | O::Txp
            | O::Txb
            | O::Txl
            | O::Txd
            | O::Txf
            | O::Txq
            | O::Tex2
            | O::Txb2
            | O::Txl2
            | O::Tg4
            | O::Lodq => self.texture(instruction)?,
            other => {
                return Err(Error::Unsupported(format!(
                    "{} has no GLSL ES 3.00 counterpart here",
                    other.name()
                )));
            }
        }
        Ok(false)
    }

    fn open(&mut self, flow: Flow) -> Result<(), Error> {
        if self.flow.len() >= MAX_NESTING {
            return Err(Error::TooLarge("flow control nesting"));
        }
        self.flow.push(flow);
        self.depth += 1;
        Ok(())
    }

    fn close(&mut self) -> Result<(), Error> {
        self.flow
            .pop()
            .ok_or_else(|| Error::Invalid("unbalanced flow control".into()))?;
        self.depth -= 1;
        Ok(())
    }

    fn write_epilogue(&mut self) -> Result<(), Error> {
        let lines = core::mem::take(&mut self.epilogue);
        let result = lines.iter().try_for_each(|line| self.line(line));
        self.epilogue = lines;
        result
    }

    /// An instruction that works channel by channel: each source is read in its `kinds` entry
    /// (the last one repeating) on the write mask's channels, and `build` makes the value from
    /// them and the width.
    fn componentwise(
        &mut self,
        instruction: &Instruction,
        kinds: &[Kind],
        result: Kind,
        build: impl FnOnce(&[String], usize) -> String,
    ) -> Result<(), Error> {
        let destination = &instruction.destinations[0];
        let channels = mask_channels(destination.write_mask);
        let mut sources = Vec::with_capacity(instruction.sources.len());
        for (number, source) in instruction.sources.iter().enumerate() {
            let kind = kinds.get(number).or(kinds.last()).copied().unwrap_or(Float);
            sources.push(self.source(source, kind, &channels)?);
        }
        let value = build(&sources, channels.len());
        self.store(destination, &value, result, instruction.saturate)
    }

    /// An instruction with one result replicated to every written channel (`REPL` in
    /// `tgsi_info_opcodes.h`): the sources are read on their first `width` channels.
    fn scalar(
        &mut self,
        instruction: &Instruction,
        kind: Kind,
        width: usize,
        build: impl FnOnce(&[String]) -> String,
    ) -> Result<(), Error> {
        const FIRST_CHANNELS: [u8; 4] = [0, 1, 2, 3];
        let destination = &instruction.destinations[0];
        let channels = mask_channels(destination.write_mask).len();
        let mut sources = Vec::with_capacity(instruction.sources.len());
        for source in &instruction.sources {
            sources.push(self.source(source, kind, &FIRST_CHANNELS[..width])?);
        }
        let value = build(&sources);
        let value = if channels == 1 {
            value
        } else {
            format!("{}({})", type_name(kind, channels), unwrap(&value))
        };
        self.store(destination, &value, kind, instruction.saturate)
    }
}
