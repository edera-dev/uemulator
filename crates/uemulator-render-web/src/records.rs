//! The records the rings carry, decoded into the renderer's `Command`s and encoded from its
//! completions and display events. The command records are what `uemulator-web`'s `gpu.rs`
//! encodes, and the completion records what it decodes (`www/gpu.js` names the same kinds):
//! a `u32` kind, a `u32` payload length in bytes, the payload padded to four bytes, every
//! number a little-endian `u32` (a `u64` is two, low word first). Change all three together.

use uemulator_virgl::renderer::{
    Command, Completion, DisplayEvent, Rect, Region, ResourceDescription,
};

// Command record kinds (`gpu.rs`'s `RECORD_*`).
const RECORD_RESET: u32 = 1;
const RECORD_CREATE_CONTEXT: u32 = 2;
const RECORD_DESTROY_CONTEXT: u32 = 3;
const RECORD_ATTACH_RESOURCE: u32 = 4;
const RECORD_DETACH_RESOURCE: u32 = 5;
const RECORD_CREATE_RESOURCE: u32 = 6;
const RECORD_DESTROY_RESOURCE: u32 = 7;
const RECORD_WRITE_RESOURCE: u32 = 8;
const RECORD_READ_RESOURCE: u32 = 9;
const RECORD_SUBMIT: u32 = 10;
const RECORD_SET_SCANOUT: u32 = 11;
const RECORD_FLUSH: u32 = 12;
const RECORD_FENCE: u32 = 13;

// Completion record kinds (`gpu.rs`'s `COMPLETION_*`).
const COMPLETION_FENCE: u32 = 1;
const COMPLETION_READ: u32 = 2;
const COMPLETION_READ_PART: u32 = 3;

/// A readback bigger than this goes as `COMPLETION_READ_PART` pieces and a last
/// `COMPLETION_READ`, so no completion record outgrows the completion ring (`www/gpu.js`'s
/// `READ_CHUNK_BYTES`, which sizes that ring).
pub const READ_CHUNK_BYTES: usize = 4 << 20;

// Display event record kinds, for `www/render.js` only.
/// Scanout, active (0 or 1), then the guest's rect: x, y, width, height.
pub const EVENT_SCANOUT: u32 = 1;
/// Scanout, then the damaged rect.
pub const EVENT_FLUSH: u32 = 2;

const HEADER_BYTES: usize = 8;
const WORD_BYTES: usize = 4;
const CREATE_RESOURCE_WORDS: usize = 11;
/// Context, resource, level, then the box's six words.
const TRANSFER_WORDS: usize = 9;

/// Calls `handle` with each command in `bytes`, a run of whole records, in order. A record
/// whose payload is shorter than its kind needs, or of a kind this module does not know (a
/// newer emulator module), is skipped; the device then waits on nothing it sent, as it only
/// waits on fences and reads, which are never short.
pub fn for_each_command(mut bytes: &[u8], mut handle: impl FnMut(Command<'_>)) {
    while bytes.len() >= HEADER_BYTES {
        let kind = word_at(bytes, 0);
        let length = word_at(bytes, 1) as usize;
        let Some(payload) = bytes.get(HEADER_BYTES..HEADER_BYTES + length) else {
            return;
        };
        if let Some(command) = decode(kind, payload) {
            handle(command);
        }
        let next = (HEADER_BYTES + length.next_multiple_of(WORD_BYTES)).min(bytes.len());
        bytes = &bytes[next..];
    }
}

fn decode(kind: u32, payload: &[u8]) -> Option<Command<'_>> {
    let words = payload.len() / WORD_BYTES;
    let word = |index: usize| word_at(payload, index);
    let long = |index: usize| u64::from(word(index)) | u64::from(word(index + 1)) << 32;
    let need = |count: usize| (words >= count).then_some(());
    let region = |at: usize| Region {
        x: word(at),
        y: word(at + 1),
        z: word(at + 2),
        width: word(at + 3),
        height: word(at + 4),
        depth: word(at + 5),
    };
    let rect = |at: usize| Rect {
        x: word(at),
        y: word(at + 1),
        width: word(at + 2),
        height: word(at + 3),
    };
    Some(match kind {
        RECORD_RESET => Command::Reset,
        RECORD_CREATE_CONTEXT => {
            need(1)?;
            Command::CreateContext {
                context: word(0),
                name: &payload[WORD_BYTES..],
            }
        }
        RECORD_DESTROY_CONTEXT => {
            need(1)?;
            Command::DestroyContext { context: word(0) }
        }
        RECORD_ATTACH_RESOURCE => {
            need(2)?;
            Command::AttachResource {
                context: word(0),
                resource: word(1),
            }
        }
        RECORD_DETACH_RESOURCE => {
            need(2)?;
            Command::DetachResource {
                context: word(0),
                resource: word(1),
            }
        }
        RECORD_CREATE_RESOURCE => {
            need(CREATE_RESOURCE_WORDS)?;
            Command::CreateResource(ResourceDescription {
                id: word(0),
                target: word(1),
                format: word(2),
                bind: word(3),
                width: word(4),
                height: word(5),
                depth: word(6),
                array_size: word(7),
                last_level: word(8),
                samples: word(9),
                flags: word(10),
            })
        }
        RECORD_DESTROY_RESOURCE => {
            need(1)?;
            Command::DestroyResource { resource: word(0) }
        }
        RECORD_WRITE_RESOURCE => {
            need(TRANSFER_WORDS)?;
            Command::WriteResource {
                context: word(0),
                resource: word(1),
                level: word(2),
                region: region(3),
                data: &payload[TRANSFER_WORDS * WORD_BYTES..],
            }
        }
        RECORD_READ_RESOURCE => {
            need(TRANSFER_WORDS + 4)?;
            Command::ReadResource {
                context: word(0),
                resource: word(1),
                level: word(2),
                region: region(3),
                token: long(TRANSFER_WORDS),
                bytes: long(TRANSFER_WORDS + 2),
            }
        }
        RECORD_SUBMIT => {
            need(1)?;
            Command::Submit {
                context: word(0),
                commands: &payload[WORD_BYTES..],
            }
        }
        RECORD_SET_SCANOUT => {
            need(6)?;
            Command::SetScanout {
                scanout: word(0),
                resource: word(1),
                rect: rect(2),
            }
        }
        RECORD_FLUSH => {
            need(5)?;
            Command::Flush {
                resource: word(0),
                rect: rect(1),
            }
        }
        RECORD_FENCE => {
            need(2)?;
            Command::Fence { sequence: long(0) }
        }
        _ => return None,
    })
}

/// Appends `completion`'s records to `out`: one, or a readback in `READ_CHUNK_BYTES` pieces.
pub fn encode_completion(out: &mut Vec<u8>, completion: &Completion) {
    match completion {
        Completion::Fence(sequence) => {
            encode(out, COMPLETION_FENCE, &split(*sequence), &[]);
        }
        Completion::Read { token, data } => {
            let token = split(*token);
            let mut pieces = data.chunks(READ_CHUNK_BYTES).peekable();
            if pieces.peek().is_none() {
                encode(out, COMPLETION_READ, &token, &[]);
            }
            while let Some(piece) = pieces.next() {
                let kind = if pieces.peek().is_some() {
                    COMPLETION_READ_PART
                } else {
                    COMPLETION_READ
                };
                encode(out, kind, &token, piece);
            }
        }
    }
}

pub fn encode_display_event(out: &mut Vec<u8>, event: &DisplayEvent) {
    match *event {
        DisplayEvent::Scanout {
            scanout,
            active,
            rect,
        } => encode(
            out,
            EVENT_SCANOUT,
            &[
                scanout,
                u32::from(active),
                rect.x,
                rect.y,
                rect.width,
                rect.height,
            ],
            &[],
        ),
        DisplayEvent::Flush { scanout, rect } => encode(
            out,
            EVENT_FLUSH,
            &[scanout, rect.x, rect.y, rect.width, rect.height],
            &[],
        ),
    }
}

fn encode(out: &mut Vec<u8>, kind: u32, words: &[u32], tail: &[u8]) {
    let length = words.len() * WORD_BYTES + tail.len();
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(&(length as u32).to_le_bytes());
    for word in words {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.extend_from_slice(tail);
    out.resize(out.len().next_multiple_of(WORD_BYTES), 0);
}

fn split(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

fn word_at(bytes: &[u8], index: usize) -> u32 {
    let at = index * WORD_BYTES;
    u32::from_le_bytes(bytes[at..at + WORD_BYTES].try_into().unwrap())
}

#[cfg(test)]
mod tests;
