//! The frame a handler runs on, x86-64's `struct rt_sigframe`. Programs read and change it:
//! unwinders find the interrupted registers in it, garbage collectors move `rip`.
//!
//! From the top down: the red zone, the XSAVE image (64-byte aligned), and the frame itself, whose
//! first word is the return address, so that `rsp + 8` is 16-byte aligned as after a `call`.

use super::address_space::{Access, page_up};
use super::errno::Errno;
use super::kernel::{Kernel, R8, R9, R10, R11, RAX, RCX, RDI, RDX, RSI};
use super::memory::{PAGE_BYTES, PAGE_MASK};
use super::signal::{
    AlternateStack, SA_ONSTACK, SA_RESTORER, SS_AUTODISARM, SignalAction, SignalInfo, SignalSet,
};
use super::task::Task;
use crate::cpu::GPR_RSP;
use crate::cpu::flags::{AC, AF, CF, DF, LazyFlagsOp, OF, PF, RF, SF, TF, ZF};
#[cfg(freestanding)]
use crate::prelude::*;

const RBX: usize = 3;
const RBP: usize = 5;

const RED_ZONE: u64 = 128;
const EXTENDED_STATE_ALIGNMENT: u64 = 64;
const FRAME_ALIGNMENT: u64 = 16;
/// Return address, `ucontext`, `siginfo`.
const FRAME_BYTES: usize = 440;
const CONTEXT: usize = 8;
const CONTEXT_BYTES: usize = 304;
const INFO: usize = CONTEXT + CONTEXT_BYTES;

// Offsets in `ucontext`, whose link at 8 stays null.
const CONTEXT_STACK: usize = 16;
/// `struct sigcontext`: the registers in `REGISTERS`' order, then `rip` and the rest.
const CONTEXT_REGISTERS: usize = 40;
const CONTEXT_RIP: usize = 168;
const CONTEXT_FLAGS: usize = 176;
const CONTEXT_CS: usize = 184;
const CONTEXT_SS: usize = 190;
const CONTEXT_ERROR_CODE: usize = 192;
const CONTEXT_TRAP: usize = 200;
const CONTEXT_OLD_MASK: usize = 208;
const CONTEXT_FAULT_ADDRESS: usize = 216;
const CONTEXT_EXTENDED_STATE: usize = 224;
const CONTEXT_MASK: usize = 296;

const REGISTERS: [usize; 16] = [
    R8, R9, R10, R11, 12, 13, 14, 15, RDI, RSI, RBP, RBX, RDX, RAX, RCX, GPR_RSP,
];

/// UC_FP_XSTATE, UC_SIGCONTEXT_SS and UC_STRICT_RESTORE_SS.
const CONTEXT_KIND: u64 = 0b111;

const USER_CODE_SELECTOR: u16 = 0x33;
const USER_STACK_SELECTOR: u16 = 0x2b;
/// The flags a program may set through the frame.
const RESTORED_FLAGS: u64 = AC | OF | DF | TF | SF | ZF | AF | PF | CF | RF;

/// `struct _fpx_sw_bytes` in the part of the FXSAVE image the processor leaves alone, and a second
/// magic number behind the image, tell a reader that there is more than FXSAVE's part.
const SOFTWARE_BYTES: u64 = 464;
const MAGIC1: u32 = 0x4650_5853;
const MAGIC2: u32 = 0x4650_5845;
const MAGIC2_BYTES: u64 = 4;
/// The FXSAVE image.
const LEGACY_STATE: u64 = 512;
/// That and the XSAVE header.
const SMALLEST_EXTENDED_STATE: u64 = 576;

/// The most a handler's frame takes, for `AT_MINSIGSTKSZ`.
pub(crate) fn largest_frame(extended_state_bytes: u64) -> u64 {
    let slack = EXTENDED_STATE_ALIGNMENT + FRAME_ALIGNMENT + 8;
    (extended_state_bytes + MAGIC2_BYTES + FRAME_BYTES as u64 + slack)
        .next_multiple_of(FRAME_ALIGNMENT)
}

fn put(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn get(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

impl Kernel {
    /// Saves the registers on the stack `action` asks for and points them at its handler. An error
    /// leaves them as they were.
    pub(super) fn push_signal_frame(
        &mut self,
        task: &mut Task,
        action: &SignalAction,
        info: &SignalInfo,
    ) -> Result<(), Errno> {
        // x86-64 has no other way back.
        if action.flags & SA_RESTORER == 0 {
            return Err(Errno::EFAULT);
        }
        let stack = task.signals.alternate_stack;
        let interrupted = self.memory.cpu.gpr[GPR_RSP];
        let was_on_stack = stack.is_on(interrupted);
        let mut pointer = interrupted.wrapping_sub(RED_ZONE);
        let enters_stack =
            action.flags & SA_ONSTACK != 0 && stack.size != 0 && !stack.is_on(pointer);
        if enters_stack {
            pointer = stack.base.wrapping_add(stack.size);
        }
        let state_bytes = self.memory.cpu.extended_state_bytes();
        let state =
            pointer.wrapping_sub(state_bytes + MAGIC2_BYTES) & !(EXTENDED_STATE_ALIGNMENT - 1);
        let frame = (state.wrapping_sub(FRAME_BYTES as u64) & !(FRAME_ALIGNMENT - 1))
            .wrapping_sub(CONTEXT as u64);
        // An overflow must not run into what lies below the stack.
        if (was_on_stack || enters_stack) && !stack.contains(frame) {
            return Err(Errno::EFAULT);
        }

        self.save_extended_state(task, state, state_bytes)?;
        let cpu = &self.memory.cpu;
        let trap = task.signals.trap;
        // The call that set a temporary mask is over; the handler returns to the one before.
        let mask = task.signals.saved_mask.unwrap_or(task.blocked_signals);
        let mut bytes = [0; FRAME_BYTES];
        put(&mut bytes, 0, action.restorer);
        let context = &mut bytes[CONTEXT..INFO];
        put(context, 0, CONTEXT_KIND);
        put_stack(context, CONTEXT_STACK, &stack);
        for (index, &register) in REGISTERS.iter().enumerate() {
            put(context, CONTEXT_REGISTERS + index * 8, cpu.gpr[register]);
        }
        put(context, CONTEXT_RIP, cpu.rip);
        put(context, CONTEXT_FLAGS, cpu.eflags_full());
        context[CONTEXT_CS..CONTEXT_CS + 2].copy_from_slice(&USER_CODE_SELECTOR.to_le_bytes());
        context[CONTEXT_SS..CONTEXT_SS + 2].copy_from_slice(&USER_STACK_SELECTOR.to_le_bytes());
        put(context, CONTEXT_ERROR_CODE, trap.error_code);
        put(context, CONTEXT_TRAP, trap.number);
        put(context, CONTEXT_OLD_MASK, mask.0);
        put(context, CONTEXT_FAULT_ADDRESS, trap.address);
        put(context, CONTEXT_EXTENDED_STATE, state);
        put(context, CONTEXT_MASK, mask.0);
        bytes[INFO..].copy_from_slice(&info.bytes);
        self.write(task, frame, &bytes)?;

        task.signals.saved_mask = None;
        if stack.flags & SS_AUTODISARM != 0 {
            task.signals.alternate_stack = AlternateStack::NONE;
        }
        let cpu = &mut self.memory.cpu;
        let flags = cpu.eflags_full() & !(DF | RF | TF);
        cpu.eflags = flags;
        cpu.lazy_op = LazyFlagsOp::Eflags;
        cpu.rip = action.handler;
        cpu.gpr[GPR_RSP] = frame;
        cpu.gpr[RDI] = info.number() as u64;
        cpu.gpr[RSI] = frame + INFO as u64;
        cpu.gpr[RDX] = frame + CONTEXT as u64;
        // The number of vector arguments, for a handler declared without a prototype.
        cpu.gpr[RAX] = 0;
        cpu.reset_extended_state();
        Ok(())
    }

    fn save_extended_state(&mut self, task: &Task, at: u64, size: u64) -> Result<(), Errno> {
        // XSAVE leaves the reserved parts and the header's as they are. The image's pages are
        // writable after this, so it cannot fault.
        self.write(task, at, &vec![0; size as usize])?;
        self.write(task, at.wrapping_add(size), &MAGIC2.to_le_bytes())?;
        if self.memory.cpu.save_extended_state(at).is_err() {
            return Err(Errno::EFAULT);
        }
        let mut software = [0; 20];
        software[..4].copy_from_slice(&MAGIC1.to_le_bytes());
        software[4..8].copy_from_slice(&((size + MAGIC2_BYTES) as u32).to_le_bytes());
        software[8..16].copy_from_slice(&self.memory.cpu.xcr0.to_le_bytes());
        software[16..].copy_from_slice(&(size as u32).to_le_bytes());
        self.write(task, at + SOFTWARE_BYTES, &software)
    }

    /// `rt_sigreturn`: takes the registers back from the frame, `rsp` being just above its first
    /// word.
    pub(super) fn pop_signal_frame(&mut self, task: &mut Task) -> Result<(), Errno> {
        let frame = self.memory.cpu.gpr[GPR_RSP].wrapping_sub(CONTEXT as u64);
        let mut context = [0; CONTEXT_BYTES];
        self.read(task, frame.wrapping_add(CONTEXT as u64), &mut context)?;
        let mask = SignalSet(get(&context, CONTEXT_MASK));
        task.blocked_signals = mask.without(SignalSet::UNBLOCKABLE);
        let cpu = &mut self.memory.cpu;
        for (index, &register) in REGISTERS.iter().enumerate() {
            cpu.gpr[register] = get(&context, CONTEXT_REGISTERS + index * 8);
        }
        cpu.rip = get(&context, CONTEXT_RIP);
        let flags = get(&context, CONTEXT_FLAGS) & RESTORED_FLAGS;
        cpu.eflags = (cpu.eflags_full() & !RESTORED_FLAGS) | flags;
        cpu.lazy_op = LazyFlagsOp::Eflags;
        self.load_extended_state(task, get(&context, CONTEXT_EXTENDED_STATE))?;
        // Refused while the task is on it, which is not an error here.
        let stack = get_stack(&context, CONTEXT_STACK);
        let _ = task
            .signals
            .set_alternate_stack(stack, self.memory.cpu.gpr[GPR_RSP]);
        Ok(())
    }

    fn load_extended_state(&mut self, task: &Task, at: u64) -> Result<(), Errno> {
        self.memory.cpu.reset_extended_state();
        // A program may drop the state by clearing the pointer.
        if at == 0 {
            return Ok(());
        }
        let mut software = [0; 20];
        self.read(task, at.wrapping_add(SOFTWARE_BYTES), &mut software)?;
        let word = |at: usize| u32::from_le_bytes(software[at..at + 4].try_into().unwrap());
        let components = get(&software, 8);
        let extended_bytes = word(4) as u64;
        let state_bytes = word(16) as u64;
        let is_extended = word(0) == MAGIC1
            && state_bytes >= SMALLEST_EXTENDED_STATE
            && state_bytes <= self.memory.cpu.extended_state_bytes()
            && state_bytes <= extended_bytes
            && self.read_u32(task, at.wrapping_add(state_bytes))? == MAGIC2;
        // Present, so that loading cannot fault: what is left to fail is a bad image.
        let bytes = if is_extended {
            state_bytes
        } else {
            LEGACY_STATE
        };
        self.touch_range(task, at, bytes)?;
        let cpu = &mut self.memory.cpu;
        let loaded = if is_extended {
            cpu.load_extended_state(at, components)
        } else {
            cpu.fxrstor(at)
        };
        loaded.map_err(|_| Errno::EFAULT)
    }

    fn touch_range(&mut self, task: &Task, start: u64, length: u64) -> Result<(), Errno> {
        let end = start
            .checked_add(length)
            .and_then(page_up)
            .ok_or(Errno::EFAULT)?;
        let mut space = task.address_space.lock().unwrap();
        for page in (start & !PAGE_MASK..end).step_by(PAGE_BYTES as usize) {
            space
                .touch(&mut self.memory, page, Access::Read)
                .map_err(|_| Errno::EFAULT)?;
        }
        Ok(())
    }
}

/// Size of a `stack_t`.
pub(crate) const STACK_BYTES: usize = 24;

/// Writes a `stack_t`.
pub(crate) fn put_stack(bytes: &mut [u8], at: usize, stack: &AlternateStack) {
    put(bytes, at, stack.base);
    put(bytes, at + 8, stack.flags as u64);
    put(bytes, at + 16, stack.size);
}

/// Reads a `stack_t`.
pub(crate) fn get_stack(bytes: &[u8], at: usize) -> AlternateStack {
    AlternateStack {
        base: get(bytes, at),
        flags: get(bytes, at + 8) as u32,
        size: get(bytes, at + 16),
    }
}
