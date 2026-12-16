//! Moving the image's absolute addresses to where the OS maps the runtime region.
//!
//! The firmware is linked position independent with its relocations kept in the image
//! (`link.ld`'s `.rela.dyn`, `build.rs`) and already applied for the load address. After
//! `SetVirtualAddressMap` the OS calls runtime services at the new address with the physical
//! one unmapped: Windows does, where Linux happens to keep both, so a vtable, a function
//! pointer table or a jump table still holding a physical address sends Windows' kernel to a
//! low address it has no mapping for (bug check 0x1E, an execute fault). Every relocation is
//! `R_X86_64_RELATIVE` in a static PIE, whose value is the addend plus the image's base; moving
//! the image adds the distance it moved.

/// `Elf64_Rela`: offset, info (symbol << 32 | type), addend.
pub const RELA_BYTES: usize = 24;
/// ELF x86-64 psABI: the word at the offset becomes the image base plus the addend.
const R_X86_64_RELATIVE: u32 = 8;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// A relocation of a type a static PIE should not have, by its type number.
    Unsupported(u32),
    /// A relocation whose word is not inside the image.
    OutOfImage(u64),
}

/// The (link address, new value) of each word of `table` (`Elf64_Rela` entries) for an image
/// that moved by `delta` bytes, checked first so that nothing is written when any entry is wrong:
/// a half-relocated image would fault in a later call instead of failing this one.
pub fn moved_words(
    table: &[u8],
    image_start: u64,
    image_end: u64,
    delta: u64,
) -> Result<impl Iterator<Item = (u64, u64)> + '_, Error> {
    for entry in table.as_chunks::<RELA_BYTES>().0 {
        let (offset, kind, _) = fields(entry);
        if kind != R_X86_64_RELATIVE {
            return Err(Error::Unsupported(kind));
        }
        if offset < image_start || offset.saturating_add(8) > image_end {
            return Err(Error::OutOfImage(offset));
        }
    }
    Ok(table.as_chunks::<RELA_BYTES>().0.iter().map(move |entry| {
        let (offset, _, addend) = fields(entry);
        (offset, addend.wrapping_add(delta))
    }))
}

fn fields(entry: &[u8]) -> (u64, u32, u64) {
    let word = |at: usize| u64::from_le_bytes(entry[at..at + 8].try_into().unwrap());
    (word(0), word(8) as u32, word(16))
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE_START: u64 = 0x10_0000;
    const IMAGE_END: u64 = 0x20_0000;

    fn rela(offset: u64, kind: u32, addend: u64) -> [u8; RELA_BYTES] {
        let mut entry = [0; RELA_BYTES];
        entry[0..8].copy_from_slice(&offset.to_le_bytes());
        entry[8..16].copy_from_slice(&u64::from(kind).to_le_bytes());
        entry[16..24].copy_from_slice(&addend.to_le_bytes());
        entry
    }

    #[test]
    fn relative_words_become_the_addend_at_the_new_address() {
        let table = [
            rela(0x16_a000, R_X86_64_RELATIVE, 0x11_3fc4),
            rela(0x16_a008, R_X86_64_RELATIVE, 0x15_b9a0),
        ]
        .concat();
        let delta = 0xffff_fffe_0000_0000u64.wrapping_sub(IMAGE_START);
        let words: Vec<_> = moved_words(&table, IMAGE_START, IMAGE_END, delta)
            .unwrap()
            .collect();
        assert_eq!(
            words,
            [
                (0x16_a000, 0xffff_fffe_0001_3fc4),
                (0x16_a008, 0xffff_fffe_0005_b9a0)
            ]
        );
    }

    #[test]
    fn any_other_type_is_refused_before_anything_moves() {
        let table = [
            rela(0x16_a000, R_X86_64_RELATIVE, 0x11_3fc4),
            rela(0x16_a008, 1, 0),
        ]
        .concat();
        assert_eq!(
            moved_words(&table, IMAGE_START, IMAGE_END, 0x1000).err(),
            Some(Error::Unsupported(1))
        );
    }

    #[test]
    fn a_word_outside_the_image_is_refused() {
        let table = rela(IMAGE_END - 4, R_X86_64_RELATIVE, 0);
        assert_eq!(
            moved_words(&table, IMAGE_START, IMAGE_END, 0x1000).err(),
            Some(Error::OutOfImage(IMAGE_END - 4))
        );
    }
}
