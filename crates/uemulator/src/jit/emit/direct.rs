//! Guest accesses of direct blocks, which run inside a VM whose page tables map the guest's linear
//! addresses (`docs/plans/53-host-mmu-vm.md`): one host access at the guest's own address, and the
//! CPU does the walk. What cannot be mapped faults, and goes on where the soft probe's miss goes.
//!
//! **The security rule.** The library's memory is in the upper half of the same address space, so
//! no address the guest chose may get there: every one is made from a register that had bit 63
//! clear when the block tested it (`tbnz`), plus at most a signed 32-bit displacement
//! (`host_mmu::BIAS_GUARD`). `direct_check.rs` proves that for the generated code of every
//! differential case, whatever this file says; keep it that way when you add an access.
//!
//! **What a fault may find.** The soft probe comes before anything an instruction does, a fault
//! comes at an access. The code from an access to where its slow path begins is a fault range
//! (`Gen::fault_ranges`), and nothing the slow path reads may have changed in it before the last
//! access that can fault. For lowerings with several accesses, or stores that could be half done,
//! that access is the first: `check_span` sees to it that the whole operand is in one page, or
//! touches both of its ends with the strongest right the instruction needs, and nothing leaves
//! the VM in between, so what one access reached the next one reaches too. (An access that the
//! library maps a page for runs again, and mapping a page may drop others: then a later access
//! faults and is mapped in turn. Only another vCPU that takes the mapping away in that instant
//! without telling this one could make it fail for good.)
//!
//! A load that faults leaves its destination registers alone, which the slow paths rely on. The
//! architecture lets a pair's be UNKNOWN; a pair here is inside one page, so either both of its
//! halves fault or none does.

use super::probe_groups::constant_step;
use super::*;

/// The bit that tells the library's half of the address space.
const UPPER_HALF_BIT: u32 = u64::BITS - 1;
/// How far constant steps may take a register from the value that was checked.
const MAX_MOVED: i64 = 1 << 20;
/// How far from the checked value an access may be. Together with `MAX_MOVED`, which
/// `Gen::resume_if` may add (it checks the value anew), below `host_mmu::BIAS_GUARD`.
const CHECKED_REACH: i64 = (1 << 31) - 2 * MAX_MOVED;
#[cfg(host_mmu)]
const _: () = assert!(CHECKED_REACH + MAX_MOVED < crate::jit::host_mmu::BIAS_GUARD as i64);

const GUEST_REGISTERS: usize = PINNED_HOSTS.len();
/// The index of `PAGE_BASE` in `CheckedBases`, after the guest registers.
const PAGE: usize = GUEST_REGISTERS;
const SLOT_BYTES: u64 = 8;

/// A base register that had bit 63 clear on every path to here.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct CheckedBase {
    /// What constant steps have added to it since.
    moved: i64,
    /// It is a multiple of 8. Only looked at for rsp.
    slot_aligned: bool,
}

/// By guest register, then `PAGE_BASE`.
pub(super) type CheckedBases = [Option<CheckedBase>; GUEST_REGISTERS + 1];

/// What every way into a join knows.
pub(super) fn meet_checked_bases(ours: CheckedBases, others: CheckedBases) -> CheckedBases {
    core::array::from_fn(|index| {
        let (ours, others) = (ours[index]?, others[index]?);
        (ours.moved == others.moved).then_some(CheckedBase {
            moved: ours.moved,
            slot_aligned: ours.slot_aligned && others.slot_aligned,
        })
    })
}

/// `Assumptions::checked_bases` when rsp is known to be a multiple of 8 besides.
const RSP_ALIGNED: u32 = 1 << (PAGE + 1);

/// Words of the block's code whose guest accesses go on at `recovery` when they fault.
pub(super) struct FaultRange {
    start: usize,
    end: usize,
    recovery: Label,
}

/// Where an access is: `offset` from the host register `base`, which is a checked guest base, or
/// `ADDRESS` with the whole address.
#[derive(Clone, Copy)]
struct Place {
    base: u32,
    offset: i64,
    /// What `base` is known to be a multiple of.
    alignment: u64,
}

/// The out-of-line half of an access that has to be aligned to be made in line, for when it is not.
pub(super) struct UnalignedAccess {
    entry: Label,
    resume: Label,
    slow: Label,
    place: Place,
    transfer: Transfer,
    size: u8,
}

/// The out-of-line half of `Gen::check_span`, for an operand in two pages.
pub(super) struct SplitSpan {
    entry: Label,
    resume: Label,
    slow: Label,
    start: u32,
    last: u32,
    stores: bool,
}

impl Gen<'_> {
    pub(super) fn direct(&self) -> bool {
        self.addrs.direct
    }

    /// From here to `close_fault_range`, or the next range, a guest access that faults goes on at
    /// `recovery`.
    fn open_fault_range(&mut self, recovery: Label) {
        self.close_fault_range();
        self.open_fault_range = Some((self.asm.code.len(), recovery));
    }

    pub(super) fn close_fault_range(&mut self) {
        if let Some((start, recovery)) = self.open_fault_range.take() {
            let end = self.asm.code.len();
            if end > start {
                self.fault_ranges.push(FaultRange {
                    start,
                    end,
                    recovery,
                });
            }
        }
    }

    /// Whether a guest access may fault in what was emitted since `label` was bound.
    pub(super) fn faults_since(&self, label: Label) -> bool {
        let start = self
            .asm
            .label_offset(label)
            .map(|offset| offset as usize / 4);
        self.open_fault_range.is_some()
            || (self.fault_ranges.last()).is_some_and(|range| start.is_none_or(|at| range.end > at))
    }

    /// `check_lane_writes` for the accesses of a direct block: the first in a fault range may go to
    /// the slow path like a branch, and may itself load the lane.
    #[cfg(all(test, host_mmu))]
    pub(super) fn check_lane_writes_before_a_fault(&self, index: usize, path: &SlowPath) {
        let ranges = self.fault_ranges.iter();
        for range in ranges.filter(|range| range.recovery == path.entry) {
            let mut words = range.start..range.end;
            let Some(access) = words.find(|&at| direct_check::is_guest_access(self.asm.code[at]))
            else {
                continue;
            };
            for write in &self.lane_writes {
                let written = write.at as usize / 4;
                assert!(
                    write.slow_paths <= index
                        || path.lanes.dirty >> write.slot & 1 == 0
                        || !(written..access)
                            .any(|at| direct_check::may_write_vector(self.asm.code[at])),
                    "the instruction at {:#x} writes the lane of slot {} before an access that \
                     may fault: {:08x?} in {:?}",
                    path.rip,
                    write.slot,
                    self.asm.code.get(written..=access),
                    self.insns[path.insn_index as usize],
                );
            }
        }
    }

    /// `CompiledBlock::fault_sites`, once the labels are resolved.
    #[cfg(host_mmu)]
    pub(in crate::jit) fn fault_sites(&self) -> Vec<crate::jit::host_mmu::FaultSite> {
        let ranges = self.fault_ranges.iter();
        ranges
            .map(|range| crate::jit::host_mmu::FaultSite {
                start: range.start as u32 * 4,
                end: range.end as u32 * 4,
                recovery: (self.asm.label_offset(range.recovery)).expect("a slow path is emitted"),
            })
            .collect()
    }

    /// `sync_translations_after` for the checked bases: `written` are the host registers written
    /// since the last time and `called` whether Rust ran, which may have changed any guest
    /// register.
    pub(super) fn sync_checked_bases(&mut self, written: u64, called: bool, steps: &[Insn]) {
        for (register, base) in self.checked_bases[..GUEST_REGISTERS].iter_mut().enumerate() {
            let Some(checked) = *base else {
                continue;
            };
            if called {
                *base = None;
                continue;
            }
            if written >> PINNED_HOSTS[register] & 1 == 0 {
                continue;
            }
            let mut moved = (!steps.is_empty()).then_some(checked.moved);
            for insn in steps {
                moved = match constant_step(insn) {
                    Some((stepped, step)) if stepped as usize == register => {
                        moved.and_then(|moved| moved.checked_add(step))
                    }
                    _ => None,
                };
            }
            *base = moved
                .filter(|moved| moved.unsigned_abs() <= MAX_MOVED as u64)
                .map(|moved| CheckedBase {
                    moved,
                    slot_aligned: checked.slot_aligned && moved % SLOT_BYTES as i64 == 0,
                });
        }
    }

    /// The bases that code at the end of the instruction relies on, for `check_bases_again`.
    pub(super) fn assumed_bases(&self) -> u32 {
        let checked = self.checked_bases.iter().enumerate();
        let mask = checked
            .filter(|(_, base)| base.is_some())
            .map(|(base, _)| 1 << base)
            .sum::<u32>();
        let aligned = self.checked_bases[RSP as usize].is_some_and(|rsp| rsp.slot_aligned);
        mask | if aligned { RSP_ALIGNED } else { 0 }
    }

    /// After the interpreter ran an instruction for a block that goes on: branches to `leave`
    /// unless the bases in `assumed` still are what was checked. The interpreter writes what the
    /// generated code would have, so they are; the security rule does not take its word for it.
    /// Leaves NZCV alone; clobbers `SCRATCH_A`.
    pub(super) fn check_bases_again(&mut self, assumed: u32, leave: Label) {
        // `PAGE_BASE` too: this may be the way from a branch in front of its check.
        for (base, &host) in PINNED_HOSTS.iter().chain(&[PAGE_BASE]).enumerate() {
            if assumed >> base & 1 != 0 {
                self.asm.branch_if_bit_set(host, UPPER_HALF_BIT, leave);
            }
        }
        if assumed & RSP_ALIGNED != 0 {
            self.and_constant(SCRATCH_A, pinned_host(RSP), SLOT_BYTES - 1);
            self.asm.cbnz(SCRATCH_A, leave, true);
        }
    }

    /// Whether an instruction after `index` addresses memory through the same base.
    fn base_used_again(&self, key: AddressKey, index: usize) -> bool {
        (index + 1..self.insns.len()).any(|later| {
            let insn = &self.insns[later];
            insn.has_modrm
                && insn.md != MODRM_MOD_REGISTER
                && GuestAddress::of_operand(insn, 0).is_some_and(|address| address.key == key)
        })
    }

    /// Checks `address` and says where it is. An address in the upper half goes to `slow`, or, if
    /// the block relies on the check later, to the interpreter and out of the block. Clobbers
    /// `ADDRESS` and `SCRATCH_A..C`; leaves NZCV alone, as does everything here.
    fn direct_place(&mut self, address: GuestAddress, slow: Label) -> Place {
        self.sync_translations();
        let first_access = !core::mem::replace(&mut self.accessed, true);
        let base = match address.key {
            AddressKey::Page => PAGE,
            AddressKey::Registers {
                base: Some(base),
                index: None,
            } => base as usize,
            _ => {
                self.compute_address(address, ADDRESS);
                self.asm.branch_if_bit_set(ADDRESS, UPPER_HALF_BIT, slow);
                return Place {
                    base: ADDRESS,
                    offset: 0,
                    alignment: 1,
                };
            }
        };
        let (host, page_aligned) = match base {
            PAGE => (PAGE_BASE, true),
            register => (PINNED_HOSTS[register], false),
        };
        let place = |slot_aligned: bool| Place {
            base: host,
            offset: address.displacement,
            alignment: match (page_aligned, slot_aligned) {
                (true, _) => PAGE_MASK + 1,
                (false, true) => SLOT_BYTES,
                (false, false) => 1,
            },
        };
        let reach = -CHECKED_REACH..CHECKED_REACH;
        if let Some(checked) = self.checked_bases[base]
            && reach.contains(&checked.moved.saturating_add(address.displacement))
        {
            return place(checked.slot_aligned);
        }
        // An operand's displacement is 32 bits; one relative to the page has up to a page more.
        if !reach.contains(&address.displacement) {
            self.compute_address(address, ADDRESS);
            self.asm.branch_if_bit_set(ADDRESS, UPPER_HALF_BIT, slow);
            return Place {
                base: ADDRESS,
                offset: 0,
                alignment: 1,
            };
        }
        // The interpreter starts the instruction again, which is right only while it has done
        // nothing, a read from a device included.
        let (index, rip) = self.current;
        if first_access && !self.in_stack_run && self.base_used_again(address.key, index as usize) {
            let leave = self.leaving_fallback(index, rip);
            self.asm.branch_if_bit_set(host, UPPER_HALF_BIT, leave);
            // Any code keeps rsp aligned, and testing it once saves testing every access.
            let slot_aligned = base == RSP as usize;
            if slot_aligned {
                self.and_constant(SCRATCH_C, host, SLOT_BYTES - 1);
                self.asm.cbnz(SCRATCH_C, leave, true);
            }
            self.checked_bases[base] = Some(CheckedBase {
                moved: 0,
                slot_aligned,
            });
            return place(slot_aligned);
        }
        self.asm.branch_if_bit_set(host, UPPER_HALF_BIT, slow);
        place(false)
    }

    /// `guest_access` in a direct block.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn direct_access(
        &mut self,
        address: GuestAddress,
        transfer: Transfer,
        size: u8,
        stack: bool,
        insn_index: u32,
        rip: u64,
    ) -> HostAddress {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Probe);
        if let Transfer::HostAddress {
            stores,
            alignment,
            slow,
        } = transfer
        {
            let place = self.direct_place(address, slow);
            let register = if place.offset == 0 {
                place.base
            } else {
                self.add_displacement(ADDRESS, place.base, place.offset, ADDRESS);
                ADDRESS
            };
            self.direct_operand(register, size, stores, alignment, slow);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return HostAddress::Guest(register);
        }
        let slow = self.asm.label();
        let place = self.direct_place(address, slow);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
        self.direct_transfer(place, transfer, size, stack, slow, insn_index, rip);
        HostAddress::Whole
    }

    /// `single_access` in a direct block: a load or store at the address in `address`, `ADDRESS` or
    /// a guest register.
    pub(super) fn direct_single_access(
        &mut self,
        address: u32,
        transfer: Transfer,
        size: u8,
        stack: bool,
        insn_index: u32,
        rip: u64,
    ) {
        let slow = self.asm.label();
        self.check_address(address, slow);
        let place = Place {
            base: address,
            offset: 0,
            alignment: 1,
        };
        self.direct_transfer(place, transfer, size, stack, slow, insn_index, rip);
    }

    /// Sends an address in the upper half to `slow`.
    pub(super) fn check_address(&mut self, address: u32, slow: Label) {
        self.accessed = true;
        self.asm.branch_if_bit_set(address, UPPER_HALF_BIT, slow);
    }

    /// The load or store at `place`, whose slow path begins at `slow`.
    #[allow(clippy::too_many_arguments)]
    fn direct_transfer(
        &mut self,
        place: Place,
        transfer: Transfer,
        size: u8,
        stack: bool,
        slow: Label,
        insn_index: u32,
        rip: u64,
    ) {
        let flags = self.pending_flags;
        let resume = self.asm.label();
        let access = match transfer {
            Transfer::HostAddress { .. } => unreachable!("not a transfer"),
            Transfer::Load { dst, extension } => SlowAccess::Load {
                dst,
                size,
                extension,
                stack,
            },
            Transfer::Store { value } => SlowAccess::Store {
                value,
                size,
                stack,
                code_check: None,
            },
        };
        if !self.fits_in_line(place, transfer.stores(), size) {
            let entry = self.asm.label();
            let low_bits = size as u64 - 1;
            let misplaced = place.offset & low_bits as i64;
            let low = if misplaced == 0 {
                place.base
            } else {
                self.asm
                    .add_imm(SCRATCH_C, place.base, misplaced as u32, true);
                SCRATCH_C
            };
            self.and_constant(SCRATCH_C, low, low_bits);
            self.asm.cbnz(SCRATCH_C, entry, true);
            self.unaligned_accesses.push(UnalignedAccess {
                entry,
                resume,
                slow,
                place,
                transfer,
                size,
            });
        }
        self.open_fault_range(slow);
        self.translated_transfer(place.base, place.offset, transfer, size);
        self.close_fault_range();
        self.asm.bind(resume);
        self.slow_paths.push(SlowPath {
            entry: slow,
            resume,
            access,
            address: place.base,
            offset: place.offset,
            extra_claimed: self.extra_is_claimed(),
            insn_index,
            rip,
            flags,
            lanes: self.vector_cache.lanes,
            resume_lanes: self.vector_cache.lanes,
            keeps_nzcv: false,
        });
    }

    /// Whether the access is known to be at an address where it can be made as it is: an ordered
    /// one where `ldapr` and `stlr` take it (`tlb_probe_alignment`; the guest's granules are the
    /// host's here), and a store not in two pages, of which it could write one and then fault.
    fn fits_in_line(&self, place: Place, stores: bool, size: u8) -> bool {
        if size == 1 || !self.ordered_memory && !stores {
            return true;
        }
        let within = |unit: u64| {
            let unit = unit as i64;
            place.offset.rem_euclid(unit) + size as i64 <= unit
        };
        let naturally = place.alignment >= size as u64 && within(size as u64);
        naturally
            || !self.ordered_memory && within(place.alignment)
            || self.lse2 && within(place.alignment.min(LSE2_GRANULE_BYTES))
    }

    /// The accesses `fits_in_line` could not vouch for that turned out misaligned. Any alignment
    /// is fine for a plain load or store with a barrier for the order; x86 promises no atomicity
    /// across a cache line, nor does this give any past the host's 16-byte granule.
    pub(super) fn emit_unaligned_accesses(&mut self) {
        let mut accesses = core::mem::take(&mut self.unaligned_accesses);
        for access in accesses.drain(..) {
            self.asm.bind(access.entry);
            #[cfg(jit_profile)]
            self.profile_begin(None, "unaligned access");
            let Place { base, offset, .. } = access.place;
            let address = if offset == 0 {
                base
            } else {
                self.add_displacement(SCRATCH_B, base, offset, SCRATCH_B);
                SCRATCH_B
            };
            let stores = access.transfer.stores();
            if stores {
                self.check_span(address, access.size as u32 - 1, true, access.slow);
            }
            let ordered = core::mem::replace(&mut self.ordered_memory, false);
            if ordered && stores {
                self.asm.dmb_ish();
            }
            self.open_fault_range(access.slow);
            self.translated_transfer(address, 0, access.transfer, access.size);
            self.close_fault_range();
            if ordered && !stores {
                self.asm.dmb_ishld();
            }
            self.ordered_memory = ordered;
            self.asm.b(access.resume);
        }
        self.unaligned_accesses = accesses;
    }

    /// Makes sure that of the accesses to come within `start..=start + last`, less than a page, only
    /// the first can fault: the range is in one page, or the CPU has just reached both of its
    /// ends (to write them, for a store). Clobbers `SCRATCH_C`, and out of line `SCRATCH_A` and
    /// `FLUSH_SCRATCH`.
    fn check_span(&mut self, start: u32, last: u32, stores: bool, slow: Label) {
        let entry = self.asm.label();
        let resume = self.asm.label();
        self.asm.add_imm(SCRATCH_C, start, last, true);
        self.asm.eor(SCRATCH_C, SCRATCH_C, start, true);
        self.asm.branch_if_bit_set(SCRATCH_C, PAGE_SHIFT, entry);
        self.asm.bind(resume);
        self.split_spans.push(SplitSpan {
            entry,
            resume,
            slow,
            start,
            last,
            stores,
        });
    }

    pub(super) fn emit_split_spans(&mut self) {
        let mut spans = core::mem::take(&mut self.split_spans);
        for span in spans.drain(..) {
            self.asm.bind(span.entry);
            #[cfg(jit_profile)]
            self.profile_begin(None, "operand in two pages");
            self.open_fault_range(span.slow);
            if span.stores {
                self.prove_writable(span.start, SCRATCH_C);
                self.asm.add_imm(SCRATCH_A, span.start, span.last, true);
                self.prove_writable(SCRATCH_A, SCRATCH_C);
            } else {
                self.asm.ldrb(SCRATCH_C, span.start, 0);
                self.asm.ldrb(SCRATCH_C, span.start, span.last);
            }
            self.close_fault_range();
            self.asm.b(span.resume);
        }
        self.split_spans = spans;
    }

    /// Writes the byte at guest address `address`, checked, in a fault range, as it is: atomically,
    /// since another vCPU may be writing it. Clobbers `byte` and `FLUSH_SCRATCH`.
    pub(super) fn prove_writable(&mut self, address: u32, byte: u32) {
        if self.atomics {
            self.asm
                .ld_atomic(AtomicOp::Set, XZR, FLUSH_SCRATCH, address, 1);
            return;
        }
        let retry = self.asm.label();
        self.asm.bind(retry);
        self.asm.ldaxr(byte, address, 1);
        self.asm.stlxr(FLUSH_SCRATCH, byte, address, 1);
        self.asm.cbnz(FLUSH_SCRATCH, retry, false);
    }

    /// Tells `direct_check` what the loops of the string instructions guarantee: `offset`, which goes
    /// on a checked address, is less than two pages.
    pub(super) fn bound_page_offset(&mut self, offset: u32) {
        if self.direct() {
            self.and_constant(offset, offset, 2 * PAGE_MASK + 1);
        }
    }

    /// Readies the memory operand at the checked address in `register` for the accesses the
    /// instruction makes from here on: only the first can fault, and goes on at `slow` then, the
    /// interpreter fallback of the whole instruction.
    pub(super) fn direct_operand(
        &mut self,
        register: u32,
        size: u8,
        stores: bool,
        alignment: u64,
        slow: Label,
    ) {
        /// Loads up to this size are one host access, for which there is nothing to check.
        const SINGLE_LOAD_BYTES: u8 = 8;
        if alignment > 1 {
            self.and_constant(SCRATCH_C, register, alignment - 1);
            self.asm.cbnz(SCRATCH_C, slow, true);
        }
        let one_access = size == 1 || !stores && size <= SINGLE_LOAD_BYTES;
        if !one_access && alignment < size as u64 {
            self.check_span(register, size as u32 - 1, stores, slow);
        }
        self.open_fault_range(slow);
    }

    /// `tlb_probe` in a direct block: the address in `ADDRESS` is the one to access, so the
    /// "addend" in `SCRATCH_B` is zero.
    pub(super) fn direct_probe(&mut self, size: u8, stores: bool, slow: Label) {
        self.check_address(ADDRESS, slow);
        let ordered_alignment = self.ordered_memory && size > 1 && size <= MAX_ORDERED_ACCESS_BYTES;
        if ordered_alignment {
            self.tlb_probe_alignment(ADDRESS, None, size, slow);
        } else if size > 1 {
            self.check_span(ADDRESS, size as u32 - 1, stores, slow);
        }
        self.asm.mov(SCRATCH_B, XZR);
        self.open_fault_range(slow);
    }

    /// The checks of a stack run (`Gen::stack_run`) of `slots` from `start + low`, before anything
    /// else; the register its accesses go through. What is not right goes to `fallback`.
    /// `loads_first`: the run stores, but not first.
    pub(super) fn direct_stack_run(
        &mut self,
        start: u8,
        run: &StackRun,
        leaves: bool,
        loads_first: bool,
        fallback: Label,
    ) -> u32 {
        self.sync_translations();
        let known = self.checked_bases[start as usize];
        let start = pinned_host(start);
        if known.is_none() {
            self.asm.branch_if_bit_set(start, UPPER_HALF_BIT, fallback);
        }
        if !known.is_some_and(|base| base.slot_aligned) {
            self.and_constant(SCRATCH_C, start, SLOT_BYTES - 1);
            self.asm.cbnz(SCRATCH_C, fallback, true);
        }
        // The register instructions of a run use the other scratch registers, and rsp moves.
        let copied = run.accesses > 1 || leaves;
        let base = if copied {
            SAVED_EXTRA
        } else if run.low == 0 {
            start
        } else {
            ADDRESS
        };
        if run.low != 0 {
            let below = run.low.unsigned_abs() as u32;
            self.asm.sub_imm(base, start, below, true);
        } else if copied {
            self.asm.mov(base, start);
        }
        if run.span > SLOT {
            self.asm
                .add_imm(SCRATCH_C, base, (run.span - SLOT) as u32, true);
            self.asm.eor(SCRATCH_C, SCRATCH_C, base, true);
            self.asm.branch_if_bit_set(SCRATCH_C, PAGE_SHIFT, fallback);
        }
        self.open_fault_range(fallback);
        if loads_first {
            self.prove_writable(base, SCRATCH_C);
        }
        base
    }
}
