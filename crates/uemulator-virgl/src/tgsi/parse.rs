//! TGSI's text form, as `tgsi_dump` writes it and Mesa's virgl driver sends it in a shader
//! object, read into a `Program`. The grammar follows Mesa's `tgsi_text.c`, which is what
//! virglrenderer parses with, except that:
//!
//! - every failure is an `Error` rather than a `false` and a debug print, and nothing past
//!   `MAX_*` is accepted, because the text comes from the guest;
//! - `FLT32` immediates written as `0x3f800000` are bit patterns, not hexadecimal numbers: the
//!   virgl driver dumps with `TGSI_DUMP_FLOAT_AS_HEX` and virglrenderer's copy of the parser
//!   reads them back this way (Mesa's `strtof` would read the integer value);
//! - a declaration's trailing clauses (`ARRAY`, `LOCAL`, semantic, interpolation, location,
//!   `INVARIANT`) are taken in that order but each may be left out, which accepts what
//!   `tgsi_dump` writes and a little more;
//! - geometry, tessellation and compute shaders, and the image, buffer and atomic opcodes, are
//!   refused as unsupported as soon as they are seen.

use alloc::vec::Vec;

use super::Error;
use super::Stage;
use super::names::{
    COORD_ORIGIN_NAMES, File, ImmediateType, Interpolation, InterpolationLocation, Opcode,
    OperandKind, PIXEL_CENTER_NAMES, PRIMITIVE_NAMES, PROCESSOR_NAMES, Property, ReturnType,
    Semantic, TextureTarget,
};

/// The largest shader text accepted. Real shaders are a few kilobytes; the biggest seen from
/// games are a few hundred.
pub const MAX_TEXT_BYTES: usize = 4 << 20;
/// Register indices (and declaration ranges) stop below this in every file. Mesa allows 4096
/// temporaries; constant buffers hold at most 4096 vectors (64 KiB).
pub const MAX_REGISTER_INDEX: u32 = 4096;
/// Semantic indices: `GENERIC[n]` goes up to 63 in Mesa, `TEXCOORD[n]` to 7.
pub const MAX_SEMANTIC_INDEX: u32 = 255;
/// Array ids of `ARRAY(n)` declarations.
pub const MAX_ARRAY_ID: u32 = 1024;
/// Declarations, immediates, properties and instructions together. Mesa's biggest shaders have
/// a few thousand instructions; this keeps a hostile one from making megabytes of GLSL.
pub const MAX_STATEMENTS: usize = 1 << 16;
/// Gallium allows at most 4 texel offsets per texture instruction (`TGSI_FULL_MAX_TEX_OFFSETS`).
const MAX_TEXEL_OFFSETS: usize = 4;

pub const WRITE_MASK_ALL: u8 = 0b1111;
pub const IDENTITY_SWIZZLE: [u8; 4] = [0, 1, 2, 3];

#[derive(Clone, Debug)]
pub struct Program {
    pub stage: Stage,
    pub properties: Vec<(Property, u32)>,
    pub declarations: Vec<Declaration>,
    pub immediates: Vec<Immediate>,
    pub instructions: Vec<Instruction>,
}

#[derive(Clone, Copy, Debug)]
pub struct Immediate {
    pub kind: ImmediateType,
    /// Each channel's 32 bits; a float is its IEEE bits.
    pub bits: [u32; 4],
}

#[derive(Clone, Debug)]
pub struct Declaration {
    pub file: File,
    pub first: u32,
    pub last: u32,
    /// `CONST[1][0..3]`: the constant buffer.
    pub dimension: Option<u32>,
    /// `ARRAY(n)`; 0 when the range is not an array.
    pub array_id: u32,
    pub semantic: Option<(Semantic, u32)>,
    pub interpolation: Option<Interpolation>,
    pub location: InterpolationLocation,
    /// `SVIEW` only. The return type is the first channel's; a view whose channels differ is
    /// refused.
    pub sampler_view: Option<(TextureTarget, ReturnType)>,
}

/// `ADDR[0].x` inside an index bracket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indirect {
    pub file: File,
    pub index: u32,
    pub component: u8,
    /// `(n)` after the bracket: the `ARRAY(n)` range the access stays inside.
    pub array_id: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Register {
    pub file: File,
    /// The register, or with `indirect` the signed offset added to the indirect value.
    pub index: i32,
    pub indirect: Option<Indirect>,
    /// The first bracket of `CONST[1][2]`.
    pub dimension: Option<Dimension>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dimension {
    pub index: i32,
    pub indirect: Option<Indirect>,
}

#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub register: Register,
    /// Which channel feeds each of x, y, z, w.
    pub swizzle: [u8; 4],
    pub negate: bool,
    pub absolute: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Destination {
    pub register: Register,
    pub write_mask: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct TexelOffset {
    pub file: File,
    pub index: u32,
    pub swizzle: [u8; 3],
}

#[derive(Clone, Debug)]
pub struct Instruction {
    pub opcode: Opcode,
    pub saturate: bool,
    pub destinations: Vec<Destination>,
    pub sources: Vec<Source>,
    pub texture: Option<TextureTarget>,
    pub offsets: Vec<TexelOffset>,
}

pub fn parse(text: &[u8]) -> Result<Program, Error> {
    // The guest's string is NUL-terminated, and the stream pads it to whole words.
    let text = match text.iter().position(|&byte| byte == 0) {
        Some(end) => &text[..end],
        None => text,
    };
    if text.len() > MAX_TEXT_BYTES {
        return Err(Error::TooLarge("shader text"));
    }
    Parser { text, at: 0 }.program()
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn component(byte: u8) -> Option<u8> {
    match byte.to_ascii_uppercase() {
        b'X' => Some(0),
        b'Y' => Some(1),
        b'Z' => Some(2),
        b'W' => Some(3),
        _ => None,
    }
}

impl<'a> Parser<'a> {
    fn error(&self, expected: &'static str) -> Error {
        let before = &self.text[..self.at.min(self.text.len())];
        let line = before.iter().filter(|&&byte| byte == b'\n').count() + 1;
        let line_start = before
            .iter()
            .rposition(|&byte| byte == b'\n')
            .map_or(0, |at| at + 1);
        Error::Syntax {
            line: u32::try_from(line).unwrap_or(u32::MAX),
            column: u32::try_from(before.len() - line_start + 1).unwrap_or(u32::MAX),
            expected,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.text.get(self.at.checked_add(offset)?).copied()
    }

    fn skip_white(&mut self) -> bool {
        let start = self.at;
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
        self.at > start
    }

    /// Skips white space, then takes `byte` if it is next.
    fn eat(&mut self, byte: u8) -> bool {
        self.skip_white();
        if self.peek() == Some(byte) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, byte: u8, expected: &'static str) -> Result<(), Error> {
        if self.eat(byte) {
            Ok(())
        } else {
            Err(self.error(expected))
        }
    }

    /// A run of letters, digits and underscores (texture targets such as `2D` start with a
    /// digit), without skipping white space first.
    fn word(&mut self) -> Option<&'a str> {
        let start = self.at;
        while self.peek().is_some_and(is_word_byte) {
            self.at += 1;
        }
        if self.at == start {
            return None;
        }
        // Only ASCII word bytes were taken, so this cannot fail.
        core::str::from_utf8(&self.text[start..self.at]).ok()
    }

    /// The next word looked up by `lookup`; on failure the error points at the word.
    fn named<T>(
        &mut self,
        lookup: impl FnOnce(&str) -> Option<T>,
        expected: &'static str,
    ) -> Result<T, Error> {
        self.skip_white();
        let start = self.at;
        match self.word().and_then(lookup) {
            Some(found) => Ok(found),
            None => {
                self.at = start;
                Err(self.error(expected))
            }
        }
    }

    /// The next word if it satisfies `accept`, leaving the position alone otherwise.
    fn word_if<T>(&mut self, accept: impl FnOnce(&str) -> Option<T>) -> Option<T> {
        let start = self.at;
        self.skip_white();
        let found = self.word().and_then(accept);
        if found.is_none() {
            self.at = start;
        }
        found
    }

    fn uint(&mut self, expected: &'static str) -> Result<u32, Error> {
        self.skip_white();
        let start = self.at;
        let mut value: u32 = 0;
        while let Some(digit @ b'0'..=b'9') = self.peek() {
            value = value
                .checked_mul(10)
                .and_then(|value| value.checked_add(u32::from(digit - b'0')))
                .ok_or_else(|| self.error("a number that fits 32 bits"))?;
            self.at += 1;
        }
        if self.at == start {
            Err(self.error(expected))
        } else {
            Ok(value)
        }
    }

    fn int(&mut self, expected: &'static str) -> Result<i32, Error> {
        self.skip_white();
        let negative = match self.peek() {
            Some(b'-') => {
                self.at += 1;
                true
            }
            Some(b'+') => {
                self.at += 1;
                false
            }
            _ => false,
        };
        let magnitude = i64::from(self.uint(expected)?);
        let value = if negative { -magnitude } else { magnitude };
        i32::try_from(value).map_err(|_| self.error("a number that fits 32 bits"))
    }

    fn index(&mut self, expected: &'static str) -> Result<u32, Error> {
        let value = self.uint(expected)?;
        if value >= MAX_REGISTER_INDEX {
            return Err(Error::TooLarge("register index"));
        }
        Ok(value)
    }

    fn program(mut self) -> Result<Program, Error> {
        self.skip_white();
        let start = self.at;
        let stage = match self.word() {
            Some(word) if word.eq_ignore_ascii_case("VERT") => Stage::Vertex,
            Some(word) if word.eq_ignore_ascii_case("FRAG") => Stage::Fragment,
            Some(word) if word.eq_ignore_ascii_case("GEOM") => {
                return Err(Error::Unsupported(
                    "geometry shaders (GLSL ES 3.00 has none)".into(),
                ));
            }
            Some(word)
                if word.eq_ignore_ascii_case("TESS_CTRL")
                    || word.eq_ignore_ascii_case("TESS_EVAL") =>
            {
                return Err(Error::Unsupported(
                    "tessellation shaders (GLSL ES 3.00 has none)".into(),
                ));
            }
            Some(word) if word.eq_ignore_ascii_case("COMP") => {
                return Err(Error::Unsupported(
                    "compute shaders (GLSL ES 3.00 has none)".into(),
                ));
            }
            _ => {
                self.at = start;
                return Err(self.error("VERT or FRAG"));
            }
        };
        let mut program = Program {
            stage,
            properties: Vec::new(),
            declarations: Vec::new(),
            immediates: Vec::new(),
            instructions: Vec::new(),
        };
        for _ in 0..=MAX_STATEMENTS {
            let separated = self.skip_white();
            if self.peek().is_none() {
                return Ok(program);
            }
            if !separated {
                return Err(self.error("white space between statements"));
            }
            if self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                // `  12: MOV ...`: tgsi_dump numbers every instruction. The number means nothing.
                self.uint("an instruction number")?;
                self.expect(b':', "`:` after the instruction number")?;
                self.skip_white();
                let instruction = self.instruction()?;
                program.instructions.push(instruction);
                continue;
            }
            let start = self.at;
            let word = self
                .word()
                .ok_or_else(|| self.error("DCL, IMM, PROPERTY or an opcode"))?;
            if word.eq_ignore_ascii_case("DCL") {
                let declaration = self.declaration()?;
                program.declarations.push(declaration);
            } else if word.eq_ignore_ascii_case("IMM") {
                let immediate = self.immediate(program.immediates.len())?;
                program.immediates.push(immediate);
            } else if word.eq_ignore_ascii_case("PROPERTY") {
                let property = self.property()?;
                program.properties.push(property);
            } else {
                self.at = start;
                let instruction = self.instruction()?;
                program.instructions.push(instruction);
            }
        }
        Err(Error::TooLarge("statement count"))
    }

    fn file(&mut self) -> Result<File, Error> {
        self.named(File::from_name, "a register file")
    }

    /// The inside of an operand's bracket, after `[`: `5`, or `ADDR[0].x+5`, then `]` and an
    /// optional `(array id)`.
    fn bracket(&mut self) -> Result<(i32, Option<Indirect>), Error> {
        self.skip_white();
        let result = if self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
            let index = self.index("a register index")?;
            // `index` is below MAX_REGISTER_INDEX, which fits an i32.
            (index as i32, None)
        } else {
            let file = self.file()?;
            self.expect(b'[', "`[`")?;
            let index = self.index("a register index")?;
            self.expect(b']', "`]`")?;
            let component = if self.eat(b'.') {
                self.skip_white();
                let found = self.peek().and_then(component);
                let component = found.ok_or_else(|| self.error("x, y, z or w"))?;
                self.at += 1;
                component
            } else {
                0
            };
            self.skip_white();
            let offset = if matches!(self.peek(), Some(b'+' | b'-')) {
                let offset = self.int("an offset")?;
                if offset.unsigned_abs() >= MAX_REGISTER_INDEX {
                    return Err(Error::TooLarge("register index"));
                }
                offset
            } else {
                0
            };
            (
                offset,
                Some(Indirect {
                    file,
                    index,
                    component,
                    array_id: 0,
                }),
            )
        };
        self.expect(b']', "`]`")?;
        let (index, mut indirect) = result;
        if self.peek() == Some(b'(') {
            self.at += 1;
            let array_id = self.uint("an array id")?;
            if array_id > MAX_ARRAY_ID {
                return Err(Error::TooLarge("array id"));
            }
            self.expect(b')', "`)`")?;
            if let Some(indirect) = &mut indirect {
                indirect.array_id = array_id;
            }
        }
        Ok((index, indirect))
    }

    fn register(&mut self) -> Result<Register, Error> {
        let file = self.file()?;
        self.expect(b'[', "`[`")?;
        let (index, indirect) = self.bracket()?;
        let start = self.at;
        if self.eat(b'[') {
            let (second, second_indirect) = self.bracket()?;
            return Ok(Register {
                file,
                index: second,
                indirect: second_indirect,
                dimension: Some(Dimension { index, indirect }),
            });
        }
        self.at = start;
        Ok(Register {
            file,
            index,
            indirect,
            dimension: None,
        })
    }

    fn write_mask(&mut self) -> Result<u8, Error> {
        let start = self.at;
        if !self.eat(b'.') {
            self.at = start;
            return Ok(WRITE_MASK_ALL);
        }
        self.skip_white();
        // The channels in order, each at most once (`parse_opt_writemask`).
        let mut mask = 0;
        for channel in 0..4 {
            if self.peek().and_then(component) == Some(channel) {
                mask |= 1 << channel;
                self.at += 1;
            }
        }
        if mask == 0 {
            Err(self.error("a write mask"))
        } else {
            Ok(mask)
        }
    }

    fn swizzle<const N: usize>(&mut self) -> Result<Option<[u8; N]>, Error> {
        let start = self.at;
        if !self.eat(b'.') {
            self.at = start;
            return Ok(None);
        }
        self.skip_white();
        let mut swizzle = [0; N];
        for channel in &mut swizzle {
            *channel = self
                .peek()
                .and_then(component)
                .ok_or_else(|| self.error("a swizzle"))?;
            self.at += 1;
        }
        Ok(Some(swizzle))
    }

    fn source(&mut self) -> Result<Source, Error> {
        let negate = self.eat(b'-');
        let absolute = self.eat(b'|');
        let register = self.register()?;
        let swizzle = self.swizzle::<4>()?.unwrap_or(IDENTITY_SWIZZLE);
        if absolute {
            self.expect(b'|', "`|`")?;
        }
        Ok(Source {
            register,
            swizzle,
            negate,
            absolute,
        })
    }

    fn instruction(&mut self) -> Result<Instruction, Error> {
        let start = self.at;
        let mut name = self.word().ok_or_else(|| self.error("an opcode"))?;
        // `_SAT` then `_PRECISE` (`match_inst`). Precision qualifiers mean nothing to GLSL ES.
        let mut saturate = false;
        if let Some(stripped) = strip_suffix_ignore_case(name, "_PRECISE") {
            name = stripped;
        }
        if let Some(stripped) = strip_suffix_ignore_case(name, "_SAT") {
            name = stripped;
            saturate = true;
        }
        let Some(info) = Opcode::from_name(name) else {
            self.at = start;
            return Err(self.error("a known opcode"));
        };
        let opcode = info.opcode;
        if opcode.is_memory() {
            return Err(Error::Unsupported(alloc::format!(
                "{} (images, buffers and atomics need GLSL ES 3.10)",
                info.name
            )));
        }
        let mut instruction = Instruction {
            opcode,
            saturate,
            destinations: Vec::new(),
            sources: Vec::new(),
            texture: None,
            offsets: Vec::new(),
        };
        let operands = info.destinations + info.sources;
        for operand in 0..operands {
            if operand > 0 {
                self.expect(b',', "`,` between operands")?;
            }
            if operand < info.destinations {
                let register = self.register()?;
                let write_mask = self.write_mask()?;
                instruction.destinations.push(Destination {
                    register,
                    write_mask,
                });
            } else {
                instruction.sources.push(self.source()?);
            }
        }
        if info.kind == OperandKind::Texture {
            if operands > 0 {
                self.expect(b',', "`,` before the texture target")?;
            }
            instruction.texture = Some(self.named(TextureTarget::from_name, "a texture target")?);
        }
        if opcode.takes_texel_offsets() {
            while instruction.offsets.len() < MAX_TEXEL_OFFSETS {
                let start = self.at;
                if !self.eat(b',') {
                    self.at = start;
                    break;
                }
                let file = self.file()?;
                self.expect(b'[', "`[`")?;
                let index = self.index("a register index")?;
                self.expect(b']', "`]`")?;
                let swizzle = self.swizzle::<3>()?.unwrap_or([0, 1, 2]);
                instruction.offsets.push(TexelOffset {
                    file,
                    index,
                    swizzle,
                });
            }
        }
        if info.kind == OperandKind::Branch {
            let start = self.at;
            if self.eat(b':') {
                self.uint("a label")?;
            } else {
                self.at = start;
            }
        }
        Ok(instruction)
    }

    /// `[first]`, `[first..last]`; the bracket is already open.
    fn range(&mut self) -> Result<(u32, u32), Error> {
        let first = self.index("a register index")?;
        self.skip_white();
        let last = if self.peek() == Some(b'.') && self.peek_at(1) == Some(b'.') {
            self.at += 2;
            self.index("the last register of the range")?
        } else {
            first
        };
        self.expect(b']', "`]` or `..`")?;
        if last < first {
            return Err(Error::Invalid(alloc::format!(
                "declaration range {first}..{last}"
            )));
        }
        Ok((first, last))
    }

    fn declaration(&mut self) -> Result<Declaration, Error> {
        let file = self.file()?;
        if matches!(
            file,
            File::Image | File::Buffer | File::Memory | File::ConstantBuffer | File::HardwareAtomic
        ) {
            return Err(Error::Unsupported(
                "images, buffers and atomics (GLSL ES 3.10 and later)".into(),
            ));
        }
        self.expect(b'[', "`[`")?;
        let (mut first, mut last) = self.range()?;
        let mut dimension = None;
        let start = self.at;
        if self.eat(b'[') {
            dimension = Some(first);
            (first, last) = self.range()?;
        } else {
            self.at = start;
        }
        // The usage mask (`DCL TEMP[0].xy`) only helps register allocators.
        self.write_mask()?;
        let mut declaration = Declaration {
            file,
            first,
            last,
            dimension,
            array_id: 0,
            semantic: None,
            interpolation: None,
            location: InterpolationLocation::Center,
            sampler_view: None,
        };
        if file == File::SamplerView {
            self.expect(b',', "`,` and the view's target")?;
            let target = self.named(TextureTarget::from_name, "a texture target")?;
            self.expect(b',', "`,` and the view's return type")?;
            let return_type = self.named(ReturnType::from_name, "a return type")?;
            // `UNORM` alone, or one type per channel.
            let start = self.at;
            if self.eat(b',') {
                for _ in 1..4 {
                    let other = self.word_if(ReturnType::from_name);
                    if other.ok_or_else(|| self.error("a return type"))? != return_type {
                        return Err(Error::Unsupported(
                            "a sampler view whose channels have different types".into(),
                        ));
                    }
                    let start = self.at;
                    if !self.eat(b',') {
                        self.at = start;
                        break;
                    }
                }
            } else {
                self.at = start;
            }
            declaration.sampler_view = Some((target, return_type));
            return Ok(declaration);
        }
        // The optional clauses, each in its place: `ARRAY(n)`, `LOCAL`, a semantic, an
        // interpolation, a location, `INVARIANT`. `COLOR` is both a semantic and an
        // interpolation, which the order settles (`DCL IN[0], COLOR, COLOR`).
        const ARRAY: u8 = 0;
        const LOCAL: u8 = 1;
        const SEMANTIC: u8 = 2;
        const INTERPOLATION: u8 = 3;
        const LOCATION: u8 = 4;
        const INVARIANT: u8 = 5;
        let mut next_clause = ARRAY;
        loop {
            let start = self.at;
            if !self.eat(b',') {
                self.at = start;
                return Ok(declaration);
            }
            self.skip_white();
            let word = self
                .word()
                .ok_or_else(|| self.error("a declaration attribute"))?;
            if next_clause == ARRAY && word.eq_ignore_ascii_case("ARRAY") {
                self.expect(b'(', "`(`")?;
                let id = self.uint("an array id")?;
                if id == 0 || id > MAX_ARRAY_ID {
                    return Err(Error::Invalid(alloc::format!("array id {id}")));
                }
                self.expect(b')', "`)`")?;
                declaration.array_id = id;
                next_clause = LOCAL;
            } else if next_clause <= LOCAL && word.eq_ignore_ascii_case("LOCAL") {
                next_clause = SEMANTIC;
            } else if let Some(semantic) =
                Semantic::from_name(word).filter(|_| next_clause <= SEMANTIC)
            {
                let start = self.at;
                let index = if self.eat(b'[') {
                    let index = self.uint("a semantic index")?;
                    if index > MAX_SEMANTIC_INDEX {
                        return Err(Error::TooLarge("semantic index"));
                    }
                    self.expect(b']', "`]`")?;
                    index
                } else {
                    self.at = start;
                    0
                };
                declaration.semantic = Some((semantic, index));
                next_clause = INTERPOLATION;
            } else if let Some(interpolation) =
                Interpolation::from_name(word).filter(|_| next_clause <= INTERPOLATION)
            {
                declaration.interpolation = Some(interpolation);
                next_clause = LOCATION;
            } else if let Some(location) =
                InterpolationLocation::from_name(word).filter(|_| next_clause <= LOCATION)
            {
                declaration.location = location;
                next_clause = INVARIANT;
            } else if next_clause <= INVARIANT && word.eq_ignore_ascii_case("INVARIANT") {
                // GLSL ES 3.00 makes invariance an output-only, both-stages-agree affair that
                // the translator does not attempt; the qualifier is dropped.
                next_clause = INVARIANT + 1;
            } else if word.eq_ignore_ascii_case("STREAM") {
                return Err(Error::Unsupported("geometry shader streams".into()));
            } else {
                return Err(self.error("ARRAY, LOCAL, a semantic, an interpolation or INVARIANT"));
            }
        }
    }

    fn immediate(&mut self, count: usize) -> Result<Immediate, Error> {
        let start = self.at;
        if self.eat(b'[') {
            let index = self.uint("the immediate's index")?;
            if usize::try_from(index).ok() != Some(count) {
                return Err(self.error("immediates numbered in order"));
            }
            self.expect(b']', "`]`")?;
        } else {
            self.at = start;
        }
        if count >= MAX_REGISTER_INDEX as usize {
            return Err(Error::TooLarge("immediate count"));
        }
        let kind = self.named(ImmediateType::from_name, "FLT32, UINT32 or INT32")?;
        if matches!(
            kind,
            ImmediateType::Float64 | ImmediateType::Uint64 | ImmediateType::Int64
        ) {
            return Err(Error::Unsupported(
                "64-bit immediates (GLSL ES has no doubles)".into(),
            ));
        }
        self.expect(b'{', "`{`")?;
        let mut bits = [0; 4];
        for (channel, value) in bits.iter_mut().enumerate() {
            if channel > 0 {
                self.expect(b',', "`,` between immediate values")?;
            }
            self.skip_white();
            *value = match kind {
                ImmediateType::Float32 => self.float_bits()?,
                ImmediateType::Uint32 => self.uint("an unsigned integer")?,
                _ => self.int("an integer")? as u32,
            };
        }
        self.expect(b'}', "`}`")?;
        Ok(Immediate { kind, bits })
    }

    /// One `FLT32` value: `0x3f800000` as bits, or a decimal (`tgsi_dump` without hex prints
    /// `%10.4f`, and C's `strtof` reads `inf` and `nan` too).
    fn float_bits(&mut self) -> Result<u32, Error> {
        let start = self.at;
        while self
            .peek()
            .is_some_and(|byte| is_word_byte(byte) || matches!(byte, b'.' | b'+' | b'-'))
        {
            self.at += 1;
        }
        let token = core::str::from_utf8(&self.text[start..self.at]).unwrap_or("");
        let hex = token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"));
        let value = match hex {
            Some(digits) => u32::from_str_radix(digits, 16).ok(),
            None => token.parse::<f32>().ok().map(f32::to_bits),
        };
        value.ok_or_else(|| {
            self.at = start;
            self.error("a float")
        })
    }

    fn property(&mut self) -> Result<(Property, u32), Error> {
        let property = self.named(Property::from_name, "a property name")?;
        let named = |table: &'static [&'static str]| {
            move |word: &str| {
                table
                    .iter()
                    .position(|name| name.eq_ignore_ascii_case(word))
                    .map(|at| at as u32)
            }
        };
        let value = match property {
            Property::GsInputPrimitive | Property::GsOutputPrimitive => {
                self.word_if(named(PRIMITIVE_NAMES))
            }
            Property::FsCoordOrigin => self.word_if(named(COORD_ORIGIN_NAMES)),
            Property::FsCoordPixelCenter => self.word_if(named(PIXEL_CENTER_NAMES)),
            Property::NextShader => self.word_if(named(PROCESSOR_NAMES)),
            _ => Some(self.uint("the property's value")?),
        };
        Ok((
            property,
            value.ok_or_else(|| self.error("the property's value"))?,
        ))
    }
}

fn strip_suffix_ignore_case<'s>(word: &'s str, suffix: &str) -> Option<&'s str> {
    let split = word.len().checked_sub(suffix.len())?;
    let (head, tail) = (word.get(..split)?, word.get(split..)?);
    tail.eq_ignore_ascii_case(suffix).then_some(head)
}
