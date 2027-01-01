//! What differs outside 64-bit mode: how CS selects the decoding mode, segmentation (bases,
//! limits, real-mode selectors) and the instruction and stack pointer widths.
//!
//! 64-bit mode ignores the ES/CS/SS/DS bases and every limit. The JIT compiles 64-bit code and
//! flat 32-bit code, where those bases are 0 and the limits 4 GiB (`JitMode`,
//! `docs/plans/42-legacy-jit.md`); everything else here is the interpreter's business.

use super::decode::CodeMode;
use super::exception::Exception;
use super::flags::VM;
use super::*;
use crate::boot::BootState;

/// Real mode and virtual-8086 mode form a linear address as `selector << 4` plus the offset.
const REAL_MODE_SEGMENT_SHIFT: u32 = 4;
const REAL_MODE_LIMIT: u32 = 0xffff;
/// Descriptor type bit 2 of a data segment: the valid offsets are above the limit.
const SEG_TYPE_EXPAND_DOWN: u32 = 1 << 10;
/// Linear addresses wrap at 4 GiB outside 64-bit mode.
const LINEAR_MASK_32: u64 = 0xffff_ffff;
const STACK_MASK_16: u64 = 0xffff;
const STACK_MASK_32: u64 = 0xffff_ffff;
/// Largest offset of a segment whose D/B bit is clear or set, for the expand-down limit check.
const OFFSET_MAX_16: u64 = 0xffff;
const OFFSET_MAX_32: u64 = 0xffff_ffff;

/// The modes the JIT compiles code in. A block is compiled for one of them and only runs in it:
/// `code_tag` goes into its key (`jit/blocks.rs`, `BlockKey`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JitMode {
    /// 64-bit mode.
    Long64,
    /// 32-bit code (protected mode or compatibility mode, not virtual-8086) whose CS, DS, ES and
    /// SS are flat: base 0, limit 4 GiB, so a linear address is the 32-bit effective address and
    /// only FS and GS can have a base. Windows NT, 32-bit Linux and 32-bit processes under a
    /// 64-bit kernel all run like this.
    Flat32,
}

/// Far above any physical address and below `jit::blocks::STRADDLER_TAG` (bit 63).
const FLAT32_CODE_TAG: u64 = 1 << 62;
/// With `FLAT32_CODE_TAG`'s constraints: the code runs with a shadow stack in use
/// (`Cpu::code_tag`).
#[cfg_attr(
    not(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64"))),
    allow(dead_code)
)]
pub(crate) const SHADOW_STACK_CODE_TAG: u64 = 1 << 61;
/// With the same constraints, on hosts whose floating point can stand in for the guest's
/// (`jit::host_float_is_exact`): MXCSR unmasks an exception, or has a bit the host may not take.
/// Those blocks check every operation before they commit it, as on other hosts, because the host
/// only collects flags (an x86 one would fault, but in the emulator). The blocks without it never
/// look at the masks.
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
const GUARDED_FLOAT_CODE_TAG: u64 = 1 << 60;
/// With the same constraints: a direct block, which only runs in the host MMU's VM
/// (`jit/host_mmu/`).
#[cfg(host_mmu)]
pub(crate) const HOST_MMU_CODE_TAG: u64 = 1 << 59;
#[cfg(all(
    not(host_mmu),
    feature = "jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) const HOST_MMU_CODE_TAG: u64 = 0;
/// What of MXCSR decides that: the six exception masks and AMD's MM (bit 17), which `ldmxcsr`
/// faults on where the host is Intel's. Blocks without the tag run with `MXCSR_HOST_FLOAT` in
/// these bits.
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) const MXCSR_GUARDED_BITS: u32 = MXCSR_HOST_FLOAT | super::fpu::MXCSR_MISALIGNED_MASK;
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) const MXCSR_HOST_FLOAT: u32 = 0x1f80;
/// The limit of a flat segment (4 GiB with the granularity bit).
const FLAT_LIMIT: u32 = 0xffff_ffff;

impl JitMode {
    /// Every mode, for what must visit the blocks of each (`jit::wasm`'s pending blocks of an
    /// invalidated page).
    #[cfg_attr(
        any(not(feature = "jit"), not(target_arch = "wasm32")),
        allow(dead_code)
    )]
    pub(crate) const ALL: [JitMode; 2] = [JitMode::Long64, JitMode::Flat32];

    /// What the mode ORs into a block's physical address in its key. 0 for 64-bit mode, so the
    /// keys of 64-bit code are plain physical addresses as they always were.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn code_tag(self) -> u64 {
        match self {
            JitMode::Long64 => 0,
            JitMode::Flat32 => FLAT32_CODE_TAG,
        }
    }

    /// The mode whose `code_tag` is in `tag`, a block's (`Cpu::code_tag`).
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn from_code_tag(tag: u64) -> JitMode {
        if tag & FLAT32_CODE_TAG != 0 {
            JitMode::Flat32
        } else {
            JitMode::Long64
        }
    }

    /// The decoding mode of the mode's code.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn code_mode(self) -> CodeMode {
        match self {
            JitMode::Long64 => CodeMode::Long64,
            JitMode::Flat32 => CodeMode::Bits32,
        }
    }
}

/// A data segment as real mode and virtual-8086 mode load it: present, writable, 64 KiB, with the
/// descriptor-privilege-level the caller passes (3 in virtual-8086 mode).
pub(crate) fn real_mode_segment(selector: u16, dpl: u8) -> Seg {
    Seg {
        sel: selector,
        base: (selector as u64) << REAL_MODE_SEGMENT_SHIFT,
        limit: REAL_MODE_LIMIT,
        flags: SEG_PRESENT | SEG_NON_SYSTEM | SEG_TYPE_READ_WRITE | ((dpl as u32) << SEG_DPL_SHIFT),
    }
}

impl Cpu {
    /// Whether CS selects 64-bit mode: CS.L with EFER.LMA. Compatibility mode (LMA with CS.L
    /// clear) is a 16- or 32-bit mode as far as decoding and addressing go.
    pub(crate) fn is_long64(&self) -> bool {
        self.seg[SEG_CS].flags & SEG_LONG != 0 && self.efer & EFER_LMA != 0
    }

    pub(crate) fn code_mode(&self) -> CodeMode {
        if self.is_long64() {
            CodeMode::Long64
        } else if self.seg[SEG_CS].flags & SEG_DEFAULT_BIG != 0 {
            CodeMode::Bits32
        } else {
            CodeMode::Bits16
        }
    }

    /// `code_tag`'s part for floating point.
    #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn float_code_tag(&self) -> u64 {
        #[cfg(test)]
        if self.test_guarded_float {
            return GUARDED_FLOAT_CODE_TAG;
        }
        if self.mxcsr & MXCSR_GUARDED_BITS != MXCSR_HOST_FLOAT && crate::jit::host_float_is_exact()
        {
            GUARDED_FLOAT_CODE_TAG
        } else {
            0
        }
    }

    #[cfg(not(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64"))))]
    fn float_code_tag(&self) -> u64 {
        0
    }

    /// Whether the running chain's blocks are for exception masks that MXCSR no longer has.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn left_float_blocks(&self) -> bool {
        #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
        return self.float_code_tag() != self.jit_code_tag & GUARDED_FLOAT_CODE_TAG;
        #[cfg(not(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64"))))]
        false
    }

    /// Whether blocks with code tag `tag` run on the host's own floating point.
    #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
    pub(crate) fn host_float_blocks(tag: u64) -> bool {
        tag & GUARDED_FLOAT_CODE_TAG == 0 && crate::jit::host_float_is_exact()
    }

    /// The mode the JIT can compile the code at CS:rip in, or `None` for the interpreter. Asked
    /// before every block (`uses_jit`), so it must stay cheap.
    pub(crate) fn jit_mode(&self) -> Option<JitMode> {
        if self.is_long64() {
            return Some(JitMode::Long64);
        }
        let cs = &self.seg[SEG_CS];
        let flat_code = cs.flags & SEG_DEFAULT_BIG != 0
            && cs.is_code()
            && cs.present()
            && cs.base == 0
            && cs.limit == FLAT_LIMIT;
        let flat_data = |seg: &Seg| {
            seg.present()
                && seg.flags & SEG_NON_SYSTEM != 0
                && !seg.is_code()
                && seg.flags & (SEG_TYPE_READ_WRITE | SEG_TYPE_EXPAND_DOWN) == SEG_TYPE_READ_WRITE
                && seg.base == 0
                && seg.limit == FLAT_LIMIT
        };
        let flat = self.segments_are_protected()
            && flat_code
            && self.seg[SEG_SS].flags & SEG_DEFAULT_BIG != 0
            && flat_data(&self.seg[SEG_SS])
            && flat_data(&self.seg[SEG_DS])
            && flat_data(&self.seg[SEG_ES]);
        flat.then_some(JitMode::Flat32)
    }

    /// What goes into the key of a block compiled for the code about to run (`jit/blocks.rs`,
    /// `BlockKey`), 0 if the JIT does not compile it: the mode's tag and, on the native backends,
    /// whether a shadow stack is in use, so near calls and returns there test nothing at run
    /// time (WebAssembly tests `Cpu::shadow_stack_on`), and whether MXCSR unmasks an exception
    /// (`GUARDED_FLOAT_CODE_TAG`), and the tier (`HOST_MMU_CODE_TAG`).
    #[cfg_attr(
        not(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64"))),
        allow(dead_code)
    )]
    pub(crate) fn code_tag(&self) -> u64 {
        let mode = self.jit_mode().map_or(0, JitMode::code_tag) | self.float_code_tag();
        #[cfg(host_mmu)]
        let mode = mode | self.host_mmu_code_tag();
        if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) && self.shadow_stack_active()
        {
            mode | SHADOW_STACK_CODE_TAG
        } else {
            mode
        }
    }

    /// Protected mode, virtual-8086 mode excluded: the segment checks of the SDM apply only here.
    pub(crate) fn segments_are_protected(&self) -> bool {
        self.cr0 & CR0_PE != 0 && self.eflags & VM == 0
    }

    /// Linear address of `offset` in segment register `index` for a one-byte read; see
    /// `segment_access`.
    pub(crate) fn segment_linear(&self, index: usize, offset: u64) -> ExecResult<u64> {
        self.segment_access(index, offset, 1, false)
    }

    /// Linear address of `offset` in segment register `index`, checked for an access of `size`
    /// bytes against the segment limit (expand-down segments included) and, in protected mode, that
    /// the segment is present, readable (or, for a write, a writable data segment). A violation is
    /// #SS(0) through SS and #GP(0) otherwise. 64-bit mode only applies the FS and GS bases.
    pub(crate) fn segment_access(
        &self,
        index: usize,
        offset: u64,
        size: u8,
        write: bool,
    ) -> ExecResult<u64> {
        let seg = &self.seg[index];
        if self.is_long64() {
            return Ok(match index {
                SEG_FS | SEG_GS => offset.wrapping_add(seg.base),
                _ => offset,
            });
        }
        let violation = || {
            if index == SEG_SS {
                Exception::stack_fault(0)
            } else {
                Exception::general_protection(0)
            }
        };
        if self.segments_are_protected() {
            // A null or not-present selector cannot be used; code is never writable and may be
            // execute-only; data needs its write bit to be stored to.
            let unusable = !seg.present()
                || if write {
                    seg.is_code() || seg.flags & SEG_TYPE_READ_WRITE == 0
                } else {
                    seg.is_code() && seg.flags & SEG_TYPE_READ_WRITE == 0
                };
            if unusable {
                return Err(violation());
            }
        }
        if !seg.contains(offset, size) {
            return Err(violation());
        }
        Ok(seg.base.wrapping_add(offset) & LINEAR_MASK_32)
    }

    /// Checks the whole extent of the operand `linear_address` last formed (outside 64-bit
    /// mode): `load_operand` and `store_operand` know the size and direction, `linear_address`
    /// does not.
    pub(crate) fn check_operand_extent(&self, size: u8, write: bool) -> ExecResult<()> {
        if let Some((index, offset)) = self.pending_operand.get() {
            self.segment_access(index as usize, offset, size, write)?;
        }
        Ok(())
    }

    /// Checks the `bytes` at `linear` against the segment of the operand `linear_address` last
    /// formed, if they are part of that operand. The x87 and vector instructions make their
    /// accesses a piece at a time and know only the linear address.
    pub(crate) fn check_within_segment(
        &self,
        linear: u64,
        bytes: u64,
        write: bool,
    ) -> ExecResult<()> {
        // xsave has the largest operand, less than this.
        const OPERAND_BYTES_MAX: u64 = 0x4000;
        let Some((index, offset)) = self.pending_operand.get() else {
            return Ok(());
        };
        let index = index as usize;
        let start = self.seg[index].base.wrapping_add(offset);
        let displacement = linear.wrapping_sub(start) & LINEAR_MASK_32;
        if displacement >= OPERAND_BYTES_MAX {
            return Ok(());
        }
        let first = offset + displacement;
        self.segment_access(index, first, 1, write)?;
        self.segment_access(index, first + bytes - 1, 1, write)?;
        Ok(())
    }

    /// Linear address of the instruction at `rip`, faulting (#GP(0)) if it lies beyond the CS limit.
    pub(crate) fn fetch_linear(&self) -> ExecResult<u64> {
        if self.is_long64() {
            return Ok(self.rip);
        }
        let cs = &self.seg[SEG_CS];
        let offset = self.rip & LINEAR_MASK_32;
        if offset > cs.limit as u64 {
            return Err(Exception::general_protection(0));
        }
        Ok(cs.base.wrapping_add(offset) & LINEAR_MASK_32)
    }

    /// The part of RSP the stack uses: all of it in 64-bit mode, ESP or SP by SS.B otherwise.
    pub(crate) fn stack_mask(&self) -> u64 {
        if self.is_long64() {
            u64::MAX
        } else if self.seg[SEG_SS].flags & SEG_DEFAULT_BIG != 0 {
            STACK_MASK_32
        } else {
            STACK_MASK_16
        }
    }

    pub(crate) fn stack_pointer(&self) -> u64 {
        self.gpr[GPR_RSP] & self.stack_mask()
    }

    /// Writes the stack pointer, leaving the bits above the stack width alone as hardware does
    /// for a 16-bit SP.
    pub(crate) fn set_stack_pointer(&mut self, sp: u64) {
        let mask = self.stack_mask();
        self.gpr[GPR_RSP] = if mask == STACK_MASK_32 {
            // Writing ESP clears the upper half, like any 32-bit register write.
            sp & mask
        } else {
            (self.gpr[GPR_RSP] & !mask) | (sp & mask)
        };
    }

    /// The architectural reset state: real mode, CS:IP = F000:FFF0 with the base at 0xFFFF0000,
    /// paging and long mode off, every data segment 0 with a 64 KiB limit, the interrupt vector
    /// table at 0 with its 256 four-byte entries.
    pub(crate) fn reset_to_real_mode(&mut self) {
        self.reset_real_mode_registers();
        self.flush_tlb();
        self.flush_decode();
    }

    /// `reset_to_real_mode` without the TLB and decode-cache flushes, for an INIT that arrives
    /// while the machine runs: `flush_decode` also forgets which pages hold translated code,
    /// which the shared JIT cache cannot afford.
    pub(crate) fn reset_real_mode_registers(&mut self) {
        const RESET_CODE_SELECTOR: u16 = 0xf000;
        const RESET_CODE_BASE: u64 = 0xffff_0000;
        const RESET_IP: u64 = 0xfff0;
        const IVT_LIMIT: u16 = 0x3ff;
        const CR0_RESET: u64 = CR0_ET;
        for index in [SEG_ES, SEG_SS, SEG_DS, SEG_FS, SEG_GS] {
            self.seg[index] = real_mode_segment(0, 0);
        }
        self.seg[SEG_CS] = Seg {
            sel: RESET_CODE_SELECTOR,
            base: RESET_CODE_BASE,
            ..real_mode_segment(0, 0)
        };
        self.seg[SEG_CS].flags |= SEG_TYPE_EXECUTABLE;
        self.cr0 = CR0_RESET;
        self.cr3 = 0;
        self.cr4 = 0;
        self.efer = 0;
        self.eflags = flags::RESERVED_ONE;
        self.lazy_op = LazyFlagsOp::Eflags;
        self.idtr = DescriptorTable {
            base: 0,
            limit: IVT_LIMIT,
        };
        self.gdtr = DescriptorTable::default();
        self.ldtr = Seg::default();
        self.tr = Seg::default();
        self.rip = RESET_IP;
        self.halted = false;
        self.cet.ssp = 0;
        self.set_cpl(0);
    }

    /// The 32-bit Linux boot protocol's CPU state (Documentation/arch/x86/boot.rst): protected
    /// mode with flat 4 GiB code and data segments, paging off, interrupts off, ESI pointing at
    /// `boot_params` and EBP, EDI and EBX zero.
    pub(crate) fn enter_boot_protected_mode(&mut self, boot: BootState) {
        let flat = |selector: u16, flags: u32| Seg {
            sel: selector,
            base: 0,
            limit: SEG_LIMIT_4GIB,
            flags,
        };
        let code_flags = SEG_GRANULARITY
            | SEG_DEFAULT_BIG
            | SEG_PRESENT
            | SEG_NON_SYSTEM
            | SEG_TYPE_EXECUTABLE
            | SEG_TYPE_READ_WRITE;
        self.seg[SEG_CS] = flat(boot.cs, code_flags);
        for index in [SEG_ES, SEG_SS, SEG_DS, SEG_FS, SEG_GS] {
            self.seg[index] = flat(boot.ds, SEG_FLAGS_FLAT_DATA);
        }
        self.cr0 = CR0_PE | CR0_ET;
        self.cr3 = 0;
        self.cr4 = 0;
        self.efer = 0;
        self.eflags = flags::RESERVED_ONE;
        self.lazy_op = LazyFlagsOp::Eflags;
        self.set_cpl(0);
        self.flush_tlb();
        self.flush_decode();
    }

    /// Linear address of an implicit access to the `size`-byte stack slot at stack offset `sp`,
    /// #SS(0) unless the whole slot is inside the segment. A stack pointer wraps between slots, not
    /// inside one: a word pushed with SP = 1 runs past a 64 KiB limit. A slot across the end of a
    /// 4 GiB segment faults too, as a data operand there does (`segment_access`).
    pub(crate) fn stack_linear(&self, sp: u64, size: u8, write: bool) -> ExecResult<u64> {
        self.segment_access(SEG_SS, sp, size, write)
    }
}

impl Seg {
    /// Whether all of the `size` bytes at `offset` are within the segment limit, outside 64-bit
    /// mode. An expand-down segment holds the offsets above its limit, up to 64 KiB or 4 GiB by B.
    pub(crate) fn contains(&self, offset: u64, size: u8) -> bool {
        let last = offset.wrapping_add(size.max(1) as u64 - 1);
        if last < offset {
            return false;
        }
        if self.flags & SEG_TYPE_EXPAND_DOWN != 0 && !self.is_code() {
            let top = if self.flags & SEG_DEFAULT_BIG != 0 {
                OFFSET_MAX_32
            } else {
                OFFSET_MAX_16
            };
            offset > self.limit as u64 && last <= top
        } else {
            last <= self.limit as u64
        }
    }
}
