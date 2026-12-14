//! TGSI, Gallium's shader language, to GLSL ES 3.00 (`docs/plans/25-gpu-3d.md`, M3). Mesa's
//! virgl driver sends every shader as TGSI text in a shader object; the renderer parses it once
//! (`Shader::parse`) and translates it for each shader key it is drawn with
//! (`Shader::translate`), the way virglrenderer's `vrend_shader.c` does for its GL and GLES
//! hosts. Only vertex and fragment shaders exist in GLSL ES 3.00; the rest are refused.
//!
//! The model the generated code keeps, which the renderer and anyone changing this need to know:
//!
//! - TGSI registers are untyped 32-bit channels. Temporaries and outputs are `uvec4` globals
//!   holding bits, and every instruction converts its sources to the type it computes in
//!   (`uintBitsToFloat`, `ivec4(...)`) and its result back. Integers never pass through a float
//!   variable, so no NaN pattern can be canonicalised on the way (virglrenderer keeps `vec4`
//!   temporaries and has that hazard).
//! - Inputs and system values are copied into globals at the top of `main` (fragment shaders)
//!   or read in place (vertex attributes); outputs are copied to the GLSL outputs at `END` and
//!   at every `RET`, where the key's output fix-ups (alpha test, BGRA swap, y flip) happen.
//! - Names: `vs_`/`fs_` prefixes on every uniform, since the stages' constant buffers and
//!   samplers are separate but GLSL links uniforms by name; varyings are `v_<semantic><index>`
//!   in both stages, which is how a vertex output meets its fragment input.

mod glsl;
mod info;
mod key;
mod names;
mod parse;

#[cfg(test)]
mod tests;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

pub use info::{
    ALPHA_REFERENCE_UNIFORM, Attribute, AttributeKind, FLIP_Y_UNIFORM, FRAMEBUFFER_HEIGHT_UNIFORM,
    POINT_SIZE_UNIFORM, Sampler, ShaderInfo, UniformBlock,
};
pub use key::{
    CompareFunction, MAX_COLOR_BUFFERS, MAX_SAMPLER_VIEWS, SamplerSwizzle, ShaderKey,
    TextureSwizzle, Varying,
};
pub use names::{Interpolation, InterpolationLocation, ReturnType, Semantic, TextureTarget};
pub use parse::MAX_TEXT_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Fragment,
}

/// The GLSL the translator writes. The two differ only in the header and precision qualifiers:
/// desktop GLSL 3.30 core exists for a desktop GL backend (macOS's GL 4.1 core profile has no
/// ES 3.0 compatibility), and everything GLES lacks is emulated the same way in both, so the
/// renderer treats textures alike either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Dialect {
    #[default]
    Gles300,
    Glsl330,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The text does not follow TGSI's grammar.
    Syntax {
        line: u32,
        column: u32,
        expected: &'static str,
    },
    /// Grammatical but not a valid shader: undeclared registers, unbalanced flow control.
    Invalid(String),
    /// Valid TGSI that GLSL ES 3.00, or this translator, cannot express.
    Unsupported(String),
    /// Past one of the bounds that keep a hostile shader from costing unbounded time or memory.
    TooLarge(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax {
                line,
                column,
                expected,
            } => {
                write!(
                    formatter,
                    "TGSI syntax error at {line}:{column}: expected {expected}"
                )
            }
            Self::Invalid(what) => write!(formatter, "invalid TGSI: {what}"),
            Self::Unsupported(what) => write!(formatter, "unsupported TGSI: {what}"),
            Self::TooLarge(what) => write!(formatter, "TGSI shader too large: {what}"),
        }
    }
}

/// A parsed shader, independent of any key.
#[derive(Clone, Debug)]
pub struct Shader {
    program: parse::Program,
}

/// A translation: the GLSL source and what the renderer needs to set it up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translation {
    pub glsl: String,
    pub info: ShaderInfo,
}

impl Shader {
    /// Reads TGSI text, up to the first NUL. Geometry, tessellation and compute shaders are
    /// `Error::Unsupported`.
    pub fn parse(text: &[u8]) -> Result<Self, Error> {
        Ok(Self {
            program: parse::parse(text)?,
        })
    }

    pub fn stage(&self) -> Stage {
        self.program.stage
    }

    /// The varyings this shader links through, with the interpolation the fragment shader
    /// declares for them (`Interpolation::Perspective` for vertex outputs, which have none):
    /// what the other stage's `ShaderKey::fragment_inputs` or `ShaderKey::vertex_outputs`
    /// wants.
    pub fn varyings(&self) -> Vec<Varying> {
        glsl::varyings(&self.program)
    }

    pub fn translate(&self, key: &ShaderKey, dialect: Dialect) -> Result<Translation, Error> {
        glsl::translate(&self.program, key, dialect)
    }
}
