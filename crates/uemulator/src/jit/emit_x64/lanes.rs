//! Guest vector registers in host ones within a block (`VectorCache`), as `emit.rs` keeps them on
//! aarch64 (`docs/plans/39-vector-jit.md`), and the second copy of a block that loops to itself.

use super::*;

/// Win64 (and UEFI, which uses it) makes xmm6-15 callee-saved, so the trampoline saves and
/// restores them around block code; System V lets any call clobber them. Inside block code the
/// rule is the same on both: every call out clobbers them (see `LaneState`).
pub(crate) const PRESERVES_VECTOR_CACHE: bool =
    cfg!(any(target_os = "windows", target_os = "uefi"));
/// `VectorCache` slot `i` is host xmm(`VECTOR_CACHE_FIRST` + i): xmm6-15, which nothing else in
/// this backend uses (the vector paths keep to xmm0-5).
pub(crate) const VECTOR_CACHE_FIRST: u8 = 6;
pub(crate) const VECTOR_CACHE_SLOTS: usize = 10;

/// Where the guest's vector lanes are at one point of a block: slot `i` is
/// xmm(`VECTOR_CACHE_FIRST` + i) and holds the 128-bit lane at `Cpu` offset `slots[i]`
/// (`vector_lane_offset`). The cache is write-back: a lane an instruction wrote stays in its slot
/// (`dirty`), or is only known to be zero (`zero_unwritten`), and `Cpu` holds an old value until
/// `Gen::write_back_lanes`. So:
/// - block code reaches the vector registers only through `lane_source`, `load_lane`,
///   `store_lane`, `lane_destination`, `zero_vector_lanes` and the pair forms of these, or at
///   their `Cpu` offsets through `lane_in_memory`;
/// - whatever leaves the block or calls Rust stores the unwritten lanes first: `call_with`,
///   `helper`, `exit_ok`, `chain_exit`, `chain_to`, `return_exit`, `fail_exit`, the flush
///   `compile_body` puts before an instruction that ends the block, and every out-of-line path,
///   which carries the state of the place it branched off at;
/// - an instruction's slow path runs it again in the interpreter, so where it branches off the
///   registers must still hold what `Cpu` lacks: no dirty slot is reused before the last such
///   branch (`Gen::make_room`), and nothing is written before it (`check_lane_writes`);
/// - any call out of block code clobbers the slots, so whatever goes on after one loads them
///   again from `Cpu` (`reload_lanes`).
///
/// Slots stay 128 bits on AVX2 and AVX-512 hosts too, and the wide lowerings (`Gen::wide`)
/// assemble a ymm from two of them with vinserti128. Win64 and UEFI preserve only xmm6-15's low
/// halves, which the trampoline saves; the upper halves the wide code dirties are volatile.
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct LaneState {
    slots: [Option<i32>; VECTOR_CACHE_SLOTS],
    /// One bit per slot: `Cpu` lacks its value.
    dirty: u32,
    /// One bit per lane (`zero_lane_bit`): it is zero, whichever path ran. A lane that is has no
    /// dirty slot; it may have a clean one, holding the zero.
    zero: u128,
    /// The lanes of `zero` that are not zero in `Cpu` yet.
    zero_unwritten: u128,
    /// The lanes whose values `SHA256_STATE_SLOTS` hold as well (`Gen::sha256_rounds`).
    pub sha256_state: [Option<i32>; 2],
}

/// The bit of a lane in `LaneState::zero`: the 128 lanes of zmm0-31, in the order they have in
/// `Cpu`.
fn zero_lane_bit(offset: i32) -> u128 {
    const YMM_HI: i32 = offset_of!(Cpu, ymm_hi) as i32;
    const ZMM_HI: i32 = offset_of!(Cpu, zmm_hi) as i32;
    const _: () = assert!(
        ZMM_HI == YMM_HI + 16 * XMM_SIZE
            && YMM_HI == XMM + 16 * XMM_SIZE
            && offset_of!(Cpu, zmm_extra) as i32 == ZMM_HI + 32 * XMM_SIZE
    );
    1 << ((offset - XMM) / XMM_SIZE)
}

impl LaneState {
    fn slot_of(&self, offset: i32) -> Option<usize> {
        self.slots.iter().position(|&held| held == Some(offset))
    }

    fn is_dirty(&self, slot: usize) -> bool {
        self.dirty >> slot & 1 != 0
    }

    fn is_zero(&self, offset: i32) -> bool {
        self.zero & zero_lane_bit(offset) != 0
    }

    /// The lane at `offset` gets a new value, not yet in a slot.
    fn forget(&mut self, offset: i32) {
        if let Some(slot) = self.slot_of(offset) {
            self.slots[slot] = None;
            self.dirty &= !(1 << slot);
        }
        self.forget_zero(offset);
    }

    fn forget_zero(&mut self, offset: i32) {
        self.zero &= !zero_lane_bit(offset);
        self.zero_unwritten &= !zero_lane_bit(offset);
        // Every new value of a lane comes through here.
        for kept in &mut self.sha256_state {
            if *kept == Some(offset) {
                *kept = None;
            }
        }
    }

    /// The lane at `offset` becomes zero.
    fn set_zero(&mut self, offset: i32) {
        if !self.is_zero(offset) {
            self.forget(offset);
            self.zero |= zero_lane_bit(offset);
            self.zero_unwritten |= zero_lane_bit(offset);
        }
    }

    /// What a join may rely on: slots that hold the same lane on both ways in, unwritten if
    /// either way has it so (storing a clean slot again is harmless), and lanes zero on both.
    /// What a way in has unwritten beyond that it must store (`left_behind`).
    fn meet(self, other: LaneState) -> LaneState {
        let mut met = self;
        met.dirty |= other.dirty;
        for (slot, held) in met.slots.iter_mut().enumerate() {
            if *held != other.slots[slot] {
                *held = None;
            }
            if held.is_none() {
                met.dirty &= !(1 << slot);
            }
        }
        met.zero &= other.zero;
        met.zero_unwritten = (self.zero_unwritten | other.zero_unwritten) & met.zero;
        met.sha256_state = [None; 2];
        met
    }

    /// The unwritten lanes of this state that `join`, a `meet` it was part of, does not carry.
    pub(super) fn left_behind(self, join: &LaneState) -> LaneState {
        let mut left = self;
        for slot in 0..VECTOR_CACHE_SLOTS {
            if self.slots[slot] == join.slots[slot] {
                left.dirty &= !(1 << slot);
            }
        }
        left.zero_unwritten &= !join.zero;
        left
    }

    /// Whether the slots or what is known to be zero could save the next round of a loop
    /// anything.
    fn holds_something(&self) -> bool {
        self.zero != 0 || self.slots.iter().any(Option::is_some)
    }
}

/// `LaneState` and the order its slots were used in.
#[derive(Clone, Copy, Default)]
pub(super) struct VectorCache {
    pub lanes: LaneState,
    last_used: [u32; VECTOR_CACHE_SLOTS],
    clock: u32,
    /// `clock` when the current instruction began: a slot used since may be an operand's.
    instruction_began: u32,
}

impl VectorCache {
    pub(super) fn meet(self, other: VectorCache) -> VectorCache {
        VectorCache {
            lanes: self.lanes.meet(other.lanes),
            ..self
        }
    }

    /// Whether code generated from this state is right to enter in the state `other` once
    /// `Gen::match_lanes` made the slots the same.
    pub(super) fn fits(&self, other: &VectorCache) -> bool {
        self.lanes.zero & !other.lanes.zero == 0
    }

    fn touch(&mut self, slot: usize) {
        self.clock += 1;
        self.last_used[slot] = self.clock;
    }

    /// The slot to give to a new lane: an empty one, else the least recently used of those
    /// `Cpu` has too, else the least recently used of all.
    fn victim(&self) -> usize {
        let oldest = |dirty: bool| {
            (0..VECTOR_CACHE_SLOTS)
                .filter(|&slot| self.lanes.is_dirty(slot) == dirty)
                .min_by_key(|&slot| self.last_used[slot])
        };
        let empty = self.lanes.slots.iter().position(Option::is_none);
        empty
            .or_else(|| oldest(false))
            .or_else(|| oldest(true))
            .unwrap()
    }
}

/// Where code wrote a slot, for `check_lane_writes`.
#[cfg(test)]
pub(super) struct LaneWrite {
    at: usize,
    slot: usize,
    /// How many slow paths there were: later ones carry the new value.
    slow_paths: usize,
}

impl Gen<'_> {
    /// Stores the unwritten lanes of `lanes` to `Cpu`. Changes nothing the generator knows, so it
    /// also serves paths taken only sometimes. Leaves the host flags alone; clobbers
    /// `HOST_XMM_ZERO`.
    ///
    /// Every exit, slow path and call of every block comes here, and most blocks have no vector
    /// instruction: nothing to store has to cost nothing. So for `reload_lanes`.
    pub(super) fn write_back_lanes(&mut self, lanes: &LaneState) {
        if lanes.dirty == 0 && lanes.zero_unwritten == 0 {
            return;
        }
        let outer = self.a.enter_role(Role::VectorMove);
        for slot in 0..VECTOR_CACHE_SLOTS {
            if lanes.is_dirty(slot) {
                let offset = lanes.slots[slot].expect("a dirty slot holds a lane");
                self.a
                    .xmm_st(mem(CPU, offset), VECTOR_CACHE_FIRST + slot as u8);
            }
        }
        if lanes.zero_unwritten != 0 {
            self.a.xmm_op(OPCODE_PXOR, HOST_XMM_ZERO, HOST_XMM_ZERO);
        }
        let mut unwritten = lanes.zero_unwritten;
        while unwritten != 0 {
            let lane = unwritten.trailing_zeros() as i32;
            unwritten &= unwritten - 1;
            self.a
                .xmm_st(mem(CPU, XMM + XMM_SIZE * lane), HOST_XMM_ZERO);
        }
        self.a.leave_role(outer);
    }

    /// Loads the slots of `lanes` from `Cpu`, after a call that clobbered them. Leaves the host
    /// flags alone.
    pub(super) fn reload_lanes(&mut self, lanes: &LaneState) {
        if lanes.slots == LaneState::default().slots {
            return;
        }
        let outer = self.a.enter_role(Role::VectorMove);
        for (slot, offset) in lanes.slots.into_iter().enumerate() {
            if let Some(offset) = offset {
                self.a
                    .xmm_ld(VECTOR_CACHE_FIRST + slot as u8, mem(CPU, offset));
            }
        }
        self.a.leave_role(outer);
    }

    /// Makes `Cpu` hold every vector lane, on the way the block goes on: the slots stay.
    pub(super) fn flush_vectors(&mut self) {
        let lanes = self.vector_cache.lanes;
        self.write_back_lanes(&lanes);
        self.vector_cache.lanes.dirty = 0;
        self.vector_cache.lanes.zero_unwritten = 0;
    }

    /// `flush_vectors`, then an empty cache: for a call that may read and write any vector
    /// register, which every way through the instruction must make.
    pub(super) fn forget_vector_registers(&mut self) {
        self.flush_vectors();
        self.vector_cache = VectorCache::default();
    }

    /// Starts instruction `index`, which uses vector registers: its operands' slots become the
    /// most recently used, and if the operands without one need more slots than are empty or
    /// clean, the oldest dirty ones are stored now. After this no dirty slot is reused while the
    /// instruction reads its operands, so its slow path, whose branch may come after any of the
    /// loads, finds the unwritten lanes of `Slow::lanes` where they were.
    pub(super) fn make_room(&mut self, index: u32) {
        /// xmm0 as an implicit operand, and one so that a lane is not claimed over the operands
        /// next to it.
        const SPARE_LANES: u32 = 2;
        self.vector_cache.instruction_began = self.vector_cache.clock;
        let insn = &self.insns[index as usize];
        let lanes = if insn.evex {
            VECTOR_LANES
        } else if insn.vex_l {
            2
        } else {
            1
        };
        let registers = [
            Some(insn.reg),
            (insn.md == MODRM_MOD_REGISTER).then_some(insn.rm),
            (insn.vex || insn.evex).then_some(insn.vex_v),
        ];
        // Of the slots that are not dirty: those the operands lack, and those of clean operands.
        let mut wanted = SPARE_LANES;
        for register in registers.into_iter().flatten() {
            for lane in 0..lanes {
                let offset = vector_lane_offset(register, lane) as i32;
                match self.vector_cache.lanes.slot_of(offset) {
                    Some(slot) => {
                        self.vector_cache.touch(slot);
                        wanted += !self.vector_cache.lanes.is_dirty(slot) as u32;
                    }
                    None => wanted += 1,
                }
            }
        }
        let free = VECTOR_CACHE_SLOTS as u32 - self.vector_cache.lanes.dirty.count_ones();
        for _ in free..wanted {
            let oldest = (0..VECTOR_CACHE_SLOTS)
                .filter(|&slot| self.vector_cache.lanes.is_dirty(slot))
                .min_by_key(|&slot| self.vector_cache.last_used[slot]);
            let Some(slot) = oldest else { break };
            self.write_back_slot(slot);
        }
    }

    fn write_back_slot(&mut self, slot: usize) {
        let outer = self.a.enter_role(Role::VectorMove);
        let offset = self.vector_cache.lanes.slots[slot].expect("a dirty slot holds a lane");
        self.lane_store(mem(CPU, offset), VECTOR_CACHE_FIRST + slot as u8);
        self.vector_cache.lanes.dirty &= !(1 << slot);
        self.a.leave_role(outer);
    }

    /// In the later rounds of a loop, the slot the lane at `offset` has to be in for the next
    /// round (`match_lanes`), if that is there for the taking.
    fn slot_next_round_wants(&self, offset: i32) -> Option<usize> {
        let (_, start) = self.later_rounds.as_ref()?;
        let slot = start.vector_cache.lanes.slot_of(offset)?;
        let cache = &self.vector_cache;
        let unused = cache.lanes.slots[slot].is_none()
            || !cache.lanes.is_dirty(slot) && cache.last_used[slot] <= cache.instruction_began;
        unused.then_some(slot)
    }

    /// The slot of the lane at `offset`, one taken from another lane if it has none, and whether
    /// it holds the lane's value.
    fn claim_slot(&mut self, offset: i32) -> (usize, bool) {
        let held = self.vector_cache.lanes.slot_of(offset);
        let slot = held.unwrap_or_else(|| {
            let slot = self
                .slot_next_round_wants(offset)
                .unwrap_or_else(|| self.vector_cache.victim());
            // Otherwise the instruction's slow path would store the wrong lane.
            debug_assert!(
                !self.vector_cache.lanes.is_dirty(slot),
                "make_room left no clean slot"
            );
            if self.vector_cache.lanes.is_dirty(slot) {
                self.write_back_slot(slot);
            }
            self.vector_cache.lanes.slots[slot] = Some(offset);
            slot
        });
        self.vector_cache.touch(slot);
        (slot, held.is_some())
    }

    /// The host xmm register that holds the guest lane at `Cpu` offset `offset`, its cache slot
    /// (loaded first if need be), for an operand the instruction only reads: never write it. It
    /// stays valid until the instruction writes the lane, or has used `VECTOR_CACHE_SLOTS`
    /// others.
    pub(super) fn lane_source(&mut self, offset: i32) -> u8 {
        let (slot, held) = self.claim_slot(offset);
        let register = VECTOR_CACHE_FIRST + slot as u8;
        if !held {
            let outer = self.a.enter_role(Role::VectorMove);
            if self.vector_cache.lanes.is_zero(offset) {
                self.lane_zero(register);
            } else {
                self.lane_load(register, mem(CPU, offset));
            }
            self.a.leave_role(outer);
        }
        register
    }

    /// Host xmm register `x` = the guest lane at `Cpu` offset `offset`, a copy to change.
    pub(super) fn load_lane(&mut self, x: u8, offset: i32) {
        let source = self.lane_source(offset);
        self.lane_copy(x, source);
    }

    /// The host register the instruction being lowered must write the new value of the guest lane
    /// at `Cpu` offset `offset` to, all 128 bits: its cache slot, which is an operand's too if the
    /// instruction reads the same lane. Only after the last branch to the instruction's slow path
    /// and the last read of the lane's old value, except by the host instruction that writes it.
    pub(super) fn lane_destination(&mut self, offset: i32) -> u8 {
        let (slot, _) = self.claim_slot(offset);
        self.vector_cache.lanes.forget_zero(offset);
        self.vector_cache.lanes.dirty |= 1 << slot;
        #[cfg(test)]
        self.lane_writes.push(LaneWrite {
            at: self.a.code.len(),
            slot,
            slow_paths: self.slows.len(),
        });
        VECTOR_CACHE_FIRST + slot as u8
    }

    /// The guest lane at `Cpu` offset `offset` = host xmm register `x`. `lane_destination` saves
    /// the copy where the result can be computed in place.
    pub(super) fn store_lane(&mut self, x: u8, offset: i32) {
        let destination = self.lane_destination(offset);
        self.lane_copy(destination, x);
    }

    /// The guest lane at `Cpu` offset `offset` in `Cpu`, up to date, for code that reads parts of
    /// it with general registers.
    pub(super) fn lane_in_memory(&mut self, offset: i32) -> Mem {
        if let Some(slot) = self.vector_cache.lanes.slot_of(offset)
            && self.vector_cache.lanes.is_dirty(slot)
        {
            self.write_back_slot(slot);
        }
        let zero = zero_lane_bit(offset);
        if self.vector_cache.lanes.zero_unwritten & zero != 0 {
            self.lane_zero(HOST_XMM_ZERO);
            self.lane_store(mem(CPU, offset), HOST_XMM_ZERO);
            self.vector_cache.lanes.zero_unwritten &= !zero;
        }
        mem(CPU, offset)
    }

    fn lane_zero(&mut self, x: u8) {
        if self.wide {
            self.a.vex_rr(VexOp::sse2(OPCODE_PXOR), false, x, x, x);
        } else {
            self.a.xmm_op(OPCODE_PXOR, x, x);
        }
    }

    /// ymm `y` = the guest lanes at `Cpu` offsets `low` and `high` (`wide` only), from their
    /// cache slots where they have one. A miss does not fill a slot: nothing claims one, so the
    /// slots another operand of the instruction is still reading stay put.
    pub(super) fn load_lane_pair(&mut self, y: u8, low: i32, high: i32) {
        debug_assert!(self.wide);
        let slot_register = |this: &mut Self, offset: i32| {
            let slot = this.vector_cache.lanes.slot_of(offset)?;
            this.vector_cache.touch(slot);
            Some(VECTOR_CACHE_FIRST + slot as u8)
        };
        let low_register = slot_register(self, low).unwrap_or_else(|| {
            if self.vector_cache.lanes.is_zero(low) {
                self.lane_zero(y);
            } else {
                self.lane_load(y, mem(CPU, low));
            }
            y
        });
        if self.vector_cache.lanes.is_zero(high) {
            // VEX.128 clears the upper half.
            self.lane_copy(y, low_register);
        } else if let Some(held) = slot_register(self, high) {
            self.a
                .vex_rri(VEX_INSERTI128, true, y, low_register, held, UPPER_LANE);
        } else {
            let high = mem(CPU, high);
            self.a
                .vex_rmi(VEX_INSERTI128, true, y, low_register, high, UPPER_LANE);
        }
    }

    /// Zeroes the 128-bit lanes `from..4` of vector register `register`: every VEX or EVEX write
    /// of a vector shorter than 512 bits clears the rest of the register.
    pub(super) fn zero_vector_lanes(&mut self, register: u8, from: u32) {
        for lane in from..VECTOR_LANES {
            let offset = vector_lane_offset(register, lane) as i32;
            self.vector_cache.lanes.set_zero(offset);
        }
    }

    /// Whether the generator is at a branch back to the block's start, `target`, that
    /// `vector_loop` can keep vector lanes or a flag record across. Never without chaining, where one block is one
    /// step (`--verify`).
    pub(super) fn is_vector_loop_branch(&self, target: u64) -> bool {
        self.addrs.chain != 0
            && target == self.entry_rip
            && (self.vector_cache.lanes.holds_something()
                || self
                    .pending_flags
                    .is_some_and(|pending| pending.outlives_round()))
    }

    /// If the block just generated branches back to its own start with vector lanes in slots or a
    /// flag record pending, generates it a second time from the state at that branch, for all
    /// rounds of the loop but the first: what the first left in the slots stays there, the
    /// state gates it passed and the lanes it zeroed need no second look, and the record stays
    /// pending for the next round to replace. The loop stores its registers and flags only where
    /// it leaves.
    ///
    /// The first copy is the only way in, so nothing has to establish that state but the branch
    /// itself. Whatever leaves the generated code in the middle of the loop comes back to the
    /// first copy.
    pub(super) fn vector_loop(&mut self, rips: &[u64], end_rip: u64) {
        let Some(first) = self
            .side_exits
            .iter()
            .position(|exit| exit.loop_state.is_some())
        else {
            return;
        };
        let exit = self.side_exits.remove(first);
        let mut state = exit.loop_state.expect("just found");
        self.a.bind(exit.label);
        self.a.count_from(None, "loop entry");
        self.vector_cache = VectorCache::default();
        self.pending_flags = exit.flags;
        if !exit.flags.is_some_and(|pending| pending.outlives_round()) {
            self.flush_flags();
        }
        state.pending_flags = self.pending_flags;
        self.prepaid_insns = exit.prepaid;
        self.count_exit(ExitSource::Branch, exit.next, exit.target);
        let outer = self.a.enter_role(Role::Exit);
        let miss = self.a.label();
        self.forget_prepayment();
        self.pay_icount(exit.retired);
        self.a.jcc(NS, miss);
        self.loop_miss = Some((miss, exit.lanes, state.pending_flags));
        self.a.leave_role(outer);
        let start = self.a.label();
        self.a.bind(start);

        self.prepaid_insns = 0;
        self.first_join = self.insns.len();
        self.live = false;
        // The later rounds come with the same record pending, or with whatever their own branch
        // stored.
        self.stored_flags = None;
        // `JoinState::fits` does not compare these, so a round must not count on any from the one
        // before: the loop moves the registers they are about, by a constant or not. A proof
        // kept here lets a direct block access whatever address its register has come to, bit 63
        // set or not, which gives a guest's user code the library's memory to read and write.
        state.translations = Default::default();
        state.proofs = Default::default();
        self.take_checked_state(&state);
        self.later_rounds = Some((start, state));
        // The statistics count guest instructions, not copies.
        let counted = (self.inlined, self.flag_records_skipped);
        self.compile_body(rips, end_rip);
        (self.inlined, self.flag_records_skipped) = counted;
    }

    /// The taken side of a branch back to the start, `exit`, with its flag record stored or as
    /// `start`, which expects `lanes`, has it: on to there.
    ///
    /// Through a link slot, which `Jit::install` fills in at once, and not a plain branch:
    /// another vCPU that writes to this code sets nothing this one looks at, but takes the
    /// links into the block out, and the loop then leaves through the chain stub.
    pub(super) fn next_round(&mut self, exit: &SideExit, start: Label, lanes: &LaneState) {
        let outer = self.a.enter_role(Role::Exit);
        self.match_lanes(&exit.lanes, lanes);
        self.forget_prepayment();
        self.pay_icount(exit.retired);
        let start = self.a.label_offset(start).expect("bound before its loop");
        self.link_slot(exit.target, None, LinkEntry::Loop(start));
        self.a.count_from(None, "unlinked loop");
        self.flush_flags();
        self.write_back_lanes(lanes);
        self.rip_to(OPERAND, exit.target);
        self.count_transition(Transition::StubSamePage);
        self.a.jmp_abs(self.addrs.chain);
        self.a.leave_role(outer);
    }

    /// Brings the slots and `Cpu` from the state `from` to `to`, whose zero lanes are all zero in
    /// `from` too (`JoinState::fits`). A value in another slot than `to` wants moves straight
    /// there.
    fn match_lanes(&mut self, from: &LaneState, to: &LaneState) {
        let outer = self.a.enter_role(Role::VectorMove);
        let mut left = *from;
        for (slot, held) in from.slots.iter().enumerate() {
            // A slot `to` has as clean must be in `Cpu`: nothing after this stores it.
            if held
                .and_then(|offset| to.slot_of(offset))
                .is_some_and(|wanted| to.is_dirty(wanted))
            {
                left.dirty &= !(1 << slot);
            }
        }
        left.zero_unwritten &= !to.zero_unwritten;
        self.write_back_lanes(&left);

        // `sources[slot]`: the register `slot` still has to be copied from.
        let mut sources = [None; VECTOR_CACHE_SLOTS];
        for (slot, &wanted) in to.slots.iter().enumerate() {
            sources[slot] = wanted
                .and_then(|offset| from.slot_of(offset))
                .filter(|&held| held != slot)
                .map(|held| VECTOR_CACHE_FIRST + held as u8);
        }
        while let Some(pending) = sources.iter().position(Option::is_some) {
            let is_read = |slot: usize| sources.contains(&Some(VECTOR_CACHE_FIRST + slot as u8));
            let free =
                (0..VECTOR_CACHE_SLOTS).find(|&slot| sources[slot].is_some() && !is_read(slot));
            let Some(slot) = free else {
                // Only cycles are left: one register of one of them waits elsewhere.
                let register = VECTOR_CACHE_FIRST + pending as u8;
                self.lane_copy(HOST_XMM_DST, register);
                for source in sources
                    .iter_mut()
                    .filter(|source| **source == Some(register))
                {
                    *source = Some(HOST_XMM_DST);
                }
                continue;
            };
            let source = sources[slot].take().expect("just found");
            self.lane_copy(VECTOR_CACHE_FIRST + slot as u8, source);
        }
        for (slot, &wanted) in to.slots.iter().enumerate() {
            if let Some(offset) = wanted
                && from.slot_of(offset).is_none()
            {
                let register = VECTOR_CACHE_FIRST + slot as u8;
                if from.is_zero(offset) {
                    self.lane_zero(register);
                } else {
                    self.a.xmm_ld(register, mem(CPU, offset));
                }
            }
        }
        self.a.leave_role(outer);
    }

    /// Panics if a slow path stores a slot that has a later value where the path branches off:
    /// `lane_destination` before the last branch to the instruction's slow path. The interpreter
    /// would read, and a fault leave, the new value for the old. In the test build only, for
    /// every block a test compiles: the wrong path itself is rarely taken.
    #[cfg(test)]
    pub(super) fn check_lane_writes(&self) {
        for (index, slow) in self.slows.iter().enumerate() {
            let Some(branch) = self.a.last_branch_to(slow.slow) else {
                continue;
            };
            for write in &self.lane_writes {
                assert!(
                    write.slow_paths <= index
                        || write.at > branch
                        || !slow.lanes.is_dirty(write.slot),
                    "the instruction at {:#x} writes the lane of slot {} before its last \
                     branch to a slow path",
                    slow.rip,
                    write.slot
                );
            }
        }
    }
}
