//! The places in a compiled block that depend on where it and the host's code and data are, which
//! the assemblers record as they emit them, so the persistent translation cache
//! (`jit/persist.rs`, `docs/plans/40-jit-persistence.md`) can put the same code somewhere else in
//! another process. Everything else a block holds is either relative to the block itself or
//! reached through registers the trampoline sets (`Cpu`, the TLB, the jump cache).
//!
//! A new lowering that bakes an address into the code (a host function, a static table, a decoded
//! instruction) must go through one of the recording methods (`Asm::literal_relocated`,
//! `Asm::mov_imm64_relocated` and the absolute branches), or the cache would run a stale address in
//! the next process. In tests every translation is compiled a second time at another address with
//! another copy of its instructions and compared with the relocated first one (`native.rs`,
//! `check_relocations`), which catches a code or instruction address that was not recorded.

/// What a recorded place holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RelocTarget {
    /// A host address: a stub or thunk in the segment's prologue, a Rust helper, a static table.
    Address(u64),
    /// The address of the block's `index`th decoded instruction (`helper_exec` reads it).
    Insn(u32),
}

/// How the place is encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RelocEncoding {
    /// aarch64 `b`/`bl`: a 26-bit word displacement in the instruction at the offset.
    Branch26,
    /// x86-64 `jmp`/`call rel32`: the 32-bit displacement at the offset, relative to its end.
    Rel32,
    /// A little-endian 64-bit value at the offset (a literal, a `movabs` immediate).
    Abs64,
}

impl RelocEncoding {
    /// How many bytes at the relocation's offset it rewrites.
    #[cfg(test)]
    pub(crate) fn bytes(self) -> usize {
        match self {
            RelocEncoding::Branch26 | RelocEncoding::Rel32 => 4,
            RelocEncoding::Abs64 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reloc {
    /// Byte offset in the block's code.
    pub offset: u32,
    pub encoding: RelocEncoding,
    pub target: RelocTarget,
}
