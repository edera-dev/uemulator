//! A task's registers while another one runs.

use crate::cpu::flags::LazyFlagsOp;
use crate::cpu::{Cpu, SEG_FS, SEG_GS, Seg};

const MXCSR_RESET: u32 = 0x1f80;
/// What Linux starts a program with: every x87 exception masked, extended precision.
const FCW_LINUX: u16 = 0x37f;
const RAX: usize = 0;
const RCX: usize = 1;
const R11: usize = 11;
pub(crate) const SYSCALL_INSTRUCTION: [u8; 2] = [0x0f, 0x05];
const EFLAGS_RESET: u64 = 0x202;

/// Everything of `Cpu` that belongs to the program.
#[derive(Clone)]
pub(crate) struct Context {
    pub gpr: [u64; 16],
    pub rip: u64,
    /// Complete: no deferred flags.
    pub eflags: u64,
    pub fs_base: u64,
    pub gs_base: u64,
    pub xmm: [u128; 16],
    pub ymm_hi: [u128; 16],
    pub zmm_hi: [[u128; 2]; 16],
    pub zmm_extra: [[u128; 4]; 16],
    pub opmask: [u64; 8],
    pub mxcsr: u32,
    pub fcw: u16,
    pub fsw: u16,
    pub ftw: u16,
    pub st: [[u8; 10]; 8],
}

impl Default for Context {
    fn default() -> Self {
        Context {
            gpr: [0; 16],
            rip: 0,
            eflags: EFLAGS_RESET,
            fs_base: 0,
            gs_base: 0,
            xmm: [0; 16],
            ymm_hi: [0; 16],
            zmm_hi: [[0; 2]; 16],
            zmm_extra: [[0; 4]; 16],
            opmask: [0; 8],
            mxcsr: MXCSR_RESET,
            fcw: FCW_LINUX,
            fsw: 0,
            ftw: 0,
            st: [[0; 10]; 8],
        }
    }
}

impl Context {
    /// Puts it behind the `syscall` it is at, as if the call had returned `value`.
    pub fn finish_call(&mut self, value: u64) {
        self.rip = self.rip.wrapping_add(SYSCALL_INSTRUCTION.len() as u64);
        self.gpr[RAX] = value;
        self.gpr[RCX] = self.rip;
        self.gpr[R11] = self.eflags;
    }

    pub fn save(cpu: &Cpu) -> Context {
        Context {
            gpr: cpu.gpr,
            rip: cpu.rip,
            eflags: cpu.eflags_full(),
            fs_base: cpu.seg[SEG_FS].base,
            gs_base: cpu.seg[SEG_GS].base,
            xmm: cpu.xmm,
            ymm_hi: cpu.ymm_hi,
            zmm_hi: cpu.zmm_hi,
            zmm_extra: cpu.zmm_extra,
            opmask: cpu.opmask,
            mxcsr: cpu.mxcsr,
            fcw: cpu.fcw,
            fsw: cpu.fsw,
            ftw: cpu.ftw,
            st: cpu.st,
        }
    }

    pub fn load(&self, cpu: &mut Cpu) {
        cpu.gpr = self.gpr;
        cpu.rip = self.rip;
        cpu.eflags = self.eflags;
        cpu.lazy_op = LazyFlagsOp::Eflags;
        let segment = |base| Seg {
            base,
            ..Seg::default()
        };
        cpu.seg[SEG_FS] = segment(self.fs_base);
        cpu.seg[SEG_GS] = segment(self.gs_base);
        cpu.xmm = self.xmm;
        cpu.ymm_hi = self.ymm_hi;
        cpu.zmm_hi = self.zmm_hi;
        cpu.zmm_extra = self.zmm_extra;
        cpu.opmask = self.opmask;
        cpu.mxcsr = self.mxcsr;
        cpu.fcw = self.fcw;
        cpu.fsw = self.fsw;
        cpu.ftw = self.ftw;
        cpu.st = self.st;
    }
}
