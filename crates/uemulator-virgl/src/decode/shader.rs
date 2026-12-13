//! Whole shaders from `CREATE_OBJECT` shader chunks.
//!
//! Mesa (`virgl_encode_shader_state`) sends a shader's TGSI text in one command when it fits in
//! the command buffer and otherwise fills the buffer with a start chunk, flushes, and goes on
//! with continuation chunks, each in a later `SUBMIT_3D`. So a shader can only be put together
//! across submits, by state that outlives one stream: one [`ShaderAssembler`] per sub-context,
//! as virglrenderer keeps `long_shader_in_progress` per sub-context and shader type. Shaders of
//! different types may be in progress at once; two of the same type may not.

use super::objects::{ShaderChunk, ShaderPart, StreamOutput};
use crate::protocol::{MAX_STREAMOUT_BUFFERS, SHADER_TYPE_COUNT, ShaderType};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// The longest text accepted, NUL included. Mesa gives up on a shader whose dump does not fit
/// in 32 MiB (`tgsi_dump_str` retried with doubling buffers up to 65536 * 512 bytes), so a
/// longer claim is not a Mesa guest.
pub const MAX_SHADER_TEXT_BYTES: u32 = 32 << 20;

const WORD_BYTES: usize = 4;

/// A complete shader, ready to parse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shader {
    pub handle: u32,
    pub shader_type: ShaderType,
    pub num_tokens: u32,
    /// The TGSI text without its NUL.
    pub text: String,
    pub stream_output: Option<StreamOutputInfo>,
    pub compute_local_memory: Option<u32>,
}

/// `pipe_stream_output_info`, owned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamOutputInfo {
    pub strides: [u32; MAX_STREAMOUT_BUFFERS],
    pub outputs: Vec<StreamOutput>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssembleError {
    /// A start chunk while a shader of the same type is still incomplete. The incomplete one is
    /// kept, as virglrenderer keeps it.
    AlreadyInProgress { shader_type: ShaderType },
    /// A continuation for a different handle than the one in progress; the one in progress is
    /// kept.
    WrongHandle { expected: u32, found: u32 },
    /// A continuation with nothing in progress for its type.
    NothingInProgress { shader_type: ShaderType },
    /// A continuation that does not start where the text so far ends. The shader in progress is
    /// dropped.
    WrongOffset { expected: u32, found: u32 },
    /// More text than the start chunk declared; the shader in progress is dropped.
    TooLong,
    /// A declared length over [`MAX_SHADER_TEXT_BYTES`].
    TooLarge { total_length: u32 },
    /// The text is not UTF-8 (TGSI is ASCII).
    NotText,
}

impl fmt::Display for AssembleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AssembleError::AlreadyInProgress { shader_type } => {
                write!(formatter, "a {shader_type:?} shader is already in progress")
            }
            AssembleError::WrongHandle { expected, found } => {
                write!(
                    formatter,
                    "continuation of shader {found}, expected {expected}"
                )
            }
            AssembleError::NothingInProgress { shader_type } => {
                write!(
                    formatter,
                    "continuation with no {shader_type:?} shader in progress"
                )
            }
            AssembleError::WrongOffset { expected, found } => {
                write!(
                    formatter,
                    "continuation at byte {found}, expected {expected}"
                )
            }
            AssembleError::TooLong => write!(formatter, "more shader text than declared"),
            AssembleError::TooLarge { total_length } => {
                write!(
                    formatter,
                    "shader text of {total_length} bytes is too large"
                )
            }
            AssembleError::NotText => write!(formatter, "shader text is not UTF-8"),
        }
    }
}

#[derive(Clone, Debug)]
struct InProgress {
    handle: u32,
    num_tokens: u32,
    /// The declared length rounded up to whole dwords, the way virglrenderer counts it: the
    /// last chunk arrives padded, so the text ends up to three bytes past the declared length.
    expected_bytes: usize,
    text: Vec<u8>,
    stream_output: Option<StreamOutputInfo>,
    compute_local_memory: Option<u32>,
}

/// Collects shader chunks into whole shaders. Keep one per sub-context; clear it when the
/// sub-context is destroyed.
#[derive(Clone, Debug, Default)]
pub struct ShaderAssembler {
    in_progress: [Option<InProgress>; SHADER_TYPE_COUNT],
}

impl ShaderAssembler {
    pub fn new() -> ShaderAssembler {
        ShaderAssembler::default()
    }

    /// Takes the chunk that `CREATE_OBJECT` of `handle` carried. A whole shader comes back once
    /// its last chunk is in; until then, `Ok(None)`. virglrenderer creates the shader object at
    /// the start chunk, so the handle names it (incomplete) from then on.
    pub fn push(
        &mut self,
        handle: u32,
        chunk: &ShaderChunk<'_>,
    ) -> Result<Option<Shader>, AssembleError> {
        let slot = &mut self.in_progress[chunk.shader_type as usize];
        match chunk.part {
            ShaderPart::Start { total_length } => {
                if slot.is_some() {
                    return Err(AssembleError::AlreadyInProgress {
                        shader_type: chunk.shader_type,
                    });
                }
                if total_length > MAX_SHADER_TEXT_BYTES {
                    return Err(AssembleError::TooLarge { total_length });
                }
                let expected_bytes = (total_length as usize).div_ceil(WORD_BYTES) * WORD_BYTES;
                if chunk.text.len() > expected_bytes {
                    return Err(AssembleError::TooLong);
                }
                let shader = InProgress {
                    handle,
                    num_tokens: chunk.num_tokens,
                    expected_bytes,
                    text: chunk.text.to_vec(),
                    stream_output: chunk.stream_output.as_ref().map(|declaration| {
                        StreamOutputInfo {
                            strides: declaration.strides,
                            outputs: declaration.outputs.clone().collect(),
                        }
                    }),
                    compute_local_memory: chunk.compute_local_memory,
                };
                if shader.text.len() == expected_bytes {
                    return finish(chunk.shader_type, shader).map(Some);
                }
                *slot = Some(shader);
                Ok(None)
            }
            ShaderPart::Continuation { offset } => {
                let Some(shader) = slot else {
                    return Err(AssembleError::NothingInProgress {
                        shader_type: chunk.shader_type,
                    });
                };
                if shader.handle != handle {
                    return Err(AssembleError::WrongHandle {
                        expected: shader.handle,
                        found: handle,
                    });
                }
                if offset as usize != shader.text.len() {
                    let expected = shader.text.len() as u32;
                    *slot = None;
                    return Err(AssembleError::WrongOffset {
                        expected,
                        found: offset,
                    });
                }
                if shader.expected_bytes - shader.text.len() < chunk.text.len() {
                    *slot = None;
                    return Err(AssembleError::TooLong);
                }
                shader.text.extend_from_slice(chunk.text);
                if shader.text.len() < shader.expected_bytes {
                    return Ok(None);
                }
                match slot.take() {
                    Some(shader) => finish(chunk.shader_type, shader).map(Some),
                    None => Ok(None),
                }
            }
        }
    }

    /// The handle of the incomplete shader of `shader_type`, if any.
    pub fn in_progress(&self, shader_type: ShaderType) -> Option<u32> {
        self.in_progress[shader_type as usize]
            .as_ref()
            .map(|shader| shader.handle)
    }

    /// Forget every incomplete shader.
    pub fn clear(&mut self) {
        *self = ShaderAssembler::default();
    }
}

fn finish(shader_type: ShaderType, shader: InProgress) -> Result<Shader, AssembleError> {
    let mut text = shader.text;
    if let Some(end) = text.iter().position(|&byte| byte == 0) {
        text.truncate(end);
    }
    let text = String::from_utf8(text).map_err(|_| AssembleError::NotText)?;
    Ok(Shader {
        handle: shader.handle,
        shader_type,
        num_tokens: shader.num_tokens,
        text,
        stream_output: shader.stream_output,
        compute_local_memory: shader.compute_local_memory,
    })
}
