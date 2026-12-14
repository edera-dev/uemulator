//! Borrowed views of a command's payload: little-endian dwords over the stream's bytes, a cursor
//! that reads them in the order the encoder wrote them, and fixed-size records of several dwords
//! (vertex buffers, viewports and the like), decoded only when iterated.

use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

const WORD_BYTES: usize = 4;

/// Dwords of the stream, borrowed. The wire is little-endian whatever the host.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Words<'a> {
    /// Always a whole number of dwords.
    bytes: &'a [u8],
}

impl<'a> Words<'a> {
    /// The whole dwords of `bytes`; a trailing partial dword is dropped, as virglrenderer
    /// drops it (`size / sizeof(uint32_t)` in `vrend_decode_ctx_submit_cmd`).
    pub(crate) fn new(bytes: &'a [u8]) -> Words<'a> {
        let whole = bytes.len() - bytes.len() % WORD_BYTES;
        Words {
            bytes: &bytes[..whole],
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len() / WORD_BYTES
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn get(&self, index: usize) -> Option<u32> {
        let start = index.checked_mul(WORD_BYTES)?;
        let bytes = self.bytes.get(start..start.checked_add(WORD_BYTES)?)?;
        Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = u32> + 'a {
        self.bytes
            .as_chunks::<WORD_BYTES>()
            .0
            .iter()
            .map(|bytes| u32::from_le_bytes(*bytes))
    }

    pub fn to_vec(&self) -> Vec<u32> {
        self.iter().collect()
    }

    /// The dwords as the guest's bytes, for data that is bytes on the guest's side too (inline
    /// writes, constants handed to GL as a block).
    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Dwords `start..start + count`, or fewer if the payload is shorter.
    pub(crate) fn slice(&self, start: usize, count: usize) -> Words<'a> {
        let begin = start.saturating_mul(WORD_BYTES).min(self.bytes.len());
        let end = start
            .saturating_add(count)
            .saturating_mul(WORD_BYTES)
            .min(self.bytes.len());
        Words {
            bytes: &self.bytes[begin..end],
        }
    }
}

impl fmt::Debug for Words<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_list()
            .entries(self.iter().map(HexWord))
            .finish()
    }
}

struct HexWord(u32);

impl fmt::Debug for HexWord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:#x}", self.0)
    }
}

/// Reads a payload front to back. The decoder checks a command's length before it reads, so a
/// read past the end never happens on a well-checked path; if one did, it reads 0 rather than
/// panic, because guest bytes must never take the host down.
#[doc(hidden)]
pub struct Cursor<'a> {
    words: Words<'a>,
    index: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(words: Words<'a>) -> Cursor<'a> {
        Cursor { words, index: 0 }
    }

    pub(crate) fn word(&mut self) -> u32 {
        let word = self.words.get(self.index).unwrap_or(0);
        self.index = self.index.saturating_add(1);
        word
    }

    pub(crate) fn float(&mut self) -> f32 {
        f32::from_bits(self.word())
    }

    /// Gallium's booleans go over the wire as whole dwords; virglrenderer takes any non-zero.
    pub(crate) fn flag(&mut self) -> bool {
        self.word() != 0
    }

    /// A little-endian qword in two dwords, low first (`virgl_encoder_write_qword`).
    pub(crate) fn qword(&mut self) -> u64 {
        let low = u64::from(self.word());
        let high = u64::from(self.word());
        low | high << 32
    }

    pub(crate) fn words<const COUNT: usize>(&mut self) -> [u32; COUNT] {
        core::array::from_fn(|_| self.word())
    }

    pub(crate) fn floats<const COUNT: usize>(&mut self) -> [f32; COUNT] {
        core::array::from_fn(|_| self.float())
    }

    pub(crate) fn take(&mut self, count: usize) -> Words<'a> {
        let taken = self.words.slice(self.index, count);
        self.index = self.index.saturating_add(count);
        taken
    }

    pub(crate) fn rest(&mut self) -> Words<'a> {
        self.take(usize::MAX)
    }
}

/// A fixed-size group of dwords that decodes into one value.
pub trait Record: Sized {
    const WORDS: usize;
    #[doc(hidden)]
    fn read(cursor: &mut Cursor<'_>) -> Self;
}

/// A run of records in the payload, decoded as it is iterated.
pub struct Records<'a, T> {
    words: Words<'a>,
    next: usize,
    _record: PhantomData<fn() -> T>,
}

impl<'a, T: Record> Records<'a, T> {
    /// The caller has checked that `words` holds a whole number of records.
    pub(crate) fn new(words: Words<'a>) -> Records<'a, T> {
        Records {
            words,
            next: 0,
            _record: PhantomData,
        }
    }

    pub fn get(&self, index: usize) -> Option<T> {
        if index >= self.total() {
            return None;
        }
        Some(T::read(&mut Cursor::new(
            self.words.slice(index.checked_mul(T::WORDS)?, T::WORDS),
        )))
    }

    /// The payload these records came from.
    pub fn words(&self) -> Words<'a> {
        self.words
    }

    fn total(&self) -> usize {
        self.words.len() / T::WORDS
    }
}

// Written out rather than derived: a derive would demand `T: Clone`/`T: PartialEq`, which the
// marker does not need.
impl<T> Clone for Records<'_, T> {
    fn clone(&self) -> Self {
        Records {
            words: self.words,
            next: self.next,
            _record: PhantomData,
        }
    }
}

impl<T> PartialEq for Records<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        self.words == other.words && self.next == other.next
    }
}

impl<T: Record> Iterator for Records<'_, T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        let record = self.get(self.next)?;
        self.next += 1;
        Some(record)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.total().saturating_sub(self.next);
        (left, Some(left))
    }
}

impl<T: Record> ExactSizeIterator for Records<'_, T> {}

impl<T: Record + fmt::Debug> fmt::Debug for Records<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_list().entries(self.clone()).finish()
    }
}

/// One packed field of a state dword: `width` bits from bit `shift` (the `VIRGL_OBJ_*_S0_*`
/// macros of `virgl_protocol.h`, read the other way round).
#[derive(Clone, Copy)]
pub(crate) struct BitField {
    shift: u32,
    width: u32,
}

impl BitField {
    pub(crate) const fn new(shift: u32, width: u32) -> BitField {
        BitField { shift, width }
    }

    pub(crate) const fn get(self, word: u32) -> u32 {
        let mask = if self.width >= u32::BITS {
            u32::MAX
        } else {
            (1 << self.width) - 1
        };
        (word >> self.shift) & mask
    }

    /// The field as a byte: every field this is used on is at most 8 bits wide.
    pub(crate) const fn byte(self, word: u32) -> u8 {
        self.get(word) as u8
    }

    pub(crate) const fn half(self, word: u32) -> u16 {
        self.get(word) as u16
    }

    pub(crate) const fn flag(self, word: u32) -> bool {
        self.get(word) != 0
    }
}

/// A one-bit field.
pub(crate) const fn bit(shift: u32) -> BitField {
    BitField::new(shift, 1)
}
