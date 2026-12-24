//! What the x86-64 and WebAssembly assemblers note about the code they emit for the
//! `jit-profile` feature (`profile.rs`). A generator calls the same methods in every build;
//! without the feature they do nothing, so it needs no `cfg`.

#[cfg(all(jit_profile, freestanding, not(target_arch = "aarch64")))]
use crate::prelude::*;

#[cfg(all(jit_profile, not(target_arch = "aarch64")))]
use super::profile::BlockProfile;

/// What a host instruction is for. The innermost function that sets one wins, except inside
/// `ShadowStack`, whose own probe is part of its price.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(jit_profile), allow(dead_code))]
#[repr(u8)]
pub(crate) enum Role {
    /// The operation itself, and whatever no other role claims.
    #[default]
    Compute,
    /// The guest address of a memory operand.
    Address,
    /// The soft-TLB probe in front of a guest access.
    Probe,
    /// Moves between scratch registers and the guest's, pinned or in `Cpu`.
    Registers,
    /// Storing the lazy flag record.
    FlagRecord,
    /// Evaluating or materializing a lazy flag record.
    FlagRead,
    /// Guest vector registers between `Cpu`, the vector cache and the operands.
    VectorMove,
    /// Shadow-stack accesses and the test for one.
    ShadowStack,
    /// The self-modifying-code check after a store.
    CodeCheck,
    /// Leaving the block: `icount`, links, the return ring.
    Exit,
    /// Calling the interpreter for an instruction without an inline lowering. The call only: what
    /// the interpreter then runs, a hundred host instructions and more, is not counted.
    Interpreter,
}

/// The profile of the block being emitted, and the role in force from each offset on. Offsets
/// are bytes of the assembler's code.
#[cfg(not(target_arch = "aarch64"))]
#[derive(Default)]
pub(crate) struct Recorder {
    #[cfg(jit_profile)]
    role: Role,
    #[cfg(jit_profile)]
    roles: Vec<(usize, Role)>,
    #[cfg(jit_profile)]
    pub profile: Option<BlockProfile>,
}

/// What `Recorder::interrupt` interrupted.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
pub(crate) struct Interrupted {
    #[cfg(jit_profile)]
    span: Option<usize>,
}

#[cfg(not(target_arch = "aarch64"))]
#[cfg_attr(not(jit_profile), allow(unused_variables))]
impl Recorder {
    /// What the code from offset `at` until `leave_role` is for. Returns what to give that.
    #[inline]
    pub fn enter_role(&mut self, at: usize, role: Role) -> Role {
        #[cfg(jit_profile)]
        {
            let outer = self.role;
            if outer != Role::ShadowStack {
                self.leave_role(at, role);
            }
            outer
        }
        #[cfg(not(jit_profile))]
        role
    }

    #[inline]
    pub fn leave_role(&mut self, at: usize, outer: Role) {
        #[cfg(jit_profile)]
        {
            self.role = outer;
            self.roles.push((at, outer));
        }
    }

    /// Ends the open span at offset `at` and claims a counter for the next one: its index and
    /// address. The caller emits the code that counts, then calls `begin`.
    #[cfg(jit_profile)]
    pub fn claim_counter(&mut self, at: usize) -> Option<(usize, u64)> {
        let profile = self.profile.as_mut()?;
        profile.end(at);
        profile.claim_counter()
    }

    #[cfg(jit_profile)]
    pub fn begin(&mut self, insn: Option<usize>, tail: &'static str, counter: usize, at: usize) {
        if let Some(profile) = &mut self.profile {
            profile.begin(insn, tail, counter, at);
        }
    }

    /// The code from offset `at` on is counted no more.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn end(&mut self, at: usize) {
        #[cfg(jit_profile)]
        if let Some(profile) = &mut self.profile {
            profile.end(at);
        }
    }

    /// The span open now, for `resume` once the arm inside it (counted apart) is emitted.
    #[cfg(target_arch = "wasm32")]
    #[inline]
    pub fn interrupt(&self) -> Interrupted {
        Interrupted {
            #[cfg(jit_profile)]
            span: self.profile.as_ref().and_then(BlockProfile::open_span),
        }
    }

    /// Goes on with the span an arm interrupted, whose counter counts the code from `at` on too.
    #[cfg(target_arch = "wasm32")]
    #[inline]
    pub fn resume(&mut self, interrupted: Interrupted, at: usize) {
        #[cfg(jit_profile)]
        if let Some(profile) = &mut self.profile {
            profile.end(at);
            if let Some(span) = interrupted.span {
                profile.resume(span, at);
            }
        }
    }

    /// The finished profile of `code`. `measure` is the length of the host instruction the
    /// bytes start with and whether it counts as one.
    #[cfg(jit_profile)]
    pub fn finish(
        &mut self,
        code: &[u8],
        measure: impl Fn(&[u8]) -> Option<(usize, bool)>,
    ) -> Option<BlockProfile> {
        let mut profile = self.profile.take()?;
        profile.end(code.len());
        profile.attach_code(code, &self.roles, measure);
        Some(profile)
    }
}
