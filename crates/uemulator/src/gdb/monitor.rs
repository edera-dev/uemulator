//! `monitor` commands (`qRcmd`): what the stopped machine shows that gdb's own commands do not,
//! such as the hidden parts of the segment registers and any MSR. Every command looks at the
//! selected vCPU (`Hg`, else the one that stopped) and none changes anything.

#[cfg(freestanding)]
use crate::prelude::*;

use crate::cpu::gdb::{DR6, DR7, Vcpus, describe};
use crate::cpu::{Cpu, Seg};
use core::fmt::Write;

pub(super) const HELP: &str = "\
help                show this list
info registers      general, segment (with base, limit and flags), table, control and debug registers
info cpus           every vCPU with its rip and state; * marks the selected one
msr INDEX           read MSR INDEX as rdmsr would
translate ADDRESS   the physical address ADDRESS maps to through the page tables
Numbers are hex, with or without 0x.
";

/// `Cpu::gpr` is in instruction-encoding order.
const GPR_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];
/// `Cpu::seg` order (`SEG_ES`..`SEG_GS`).
const SEGMENT_NAMES: [&str; 6] = ["es", "cs", "ss", "ds", "fs", "gs"];
const GPRS_PER_LINE: usize = 4;

/// What `command` prints, newline-terminated.
pub(super) fn run(command: &str, vcpus: &mut dyn Vcpus, selected: usize) -> String {
    let words: Vec<&str> = command.split_whitespace().collect();
    match words.as_slice() {
        [] | ["help"] => HELP.into(),
        ["info", "registers"] => match vcpus.cpu(selected) {
            Some(cpu) => info_registers(cpu),
            None => not_running(selected),
        },
        ["info", "cpus"] => info_cpus(vcpus, selected),
        ["msr", index] => {
            let Some(index) = parse_hex(index).and_then(|index| u32::try_from(index).ok()) else {
                return format!("not an MSR index: {index}\n");
            };
            match vcpus.cpu(selected) {
                // Under x2AVIC `rdmsr` of such a register is a #VMEXIT, which is the guest's
                // doing and not a debugger's.
                Some(cpu) if cpu.avic_x2apic_read_would_exit(index) => {
                    format!(
                        "msr {index:#x}: not readable here (x2AVIC would exit to the hypervisor)\n"
                    )
                }
                // `rdmsr` is the instruction's own handler: an MSR it does not know raises #GP.
                Some(cpu) => match cpu.rdmsr(index) {
                    Ok(value) => format!("msr {index:#x} = {value:#018x}\n"),
                    Err(_) => format!("msr {index:#x}: #GP (no such MSR)\n"),
                },
                None => not_running(selected),
            }
        }
        ["translate", address] => {
            let Some(linear) = parse_hex(address) else {
                return format!("not an address: {address}\n");
            };
            let Some(paging) = vcpus.cpu(selected).map(|cpu| cpu.debug_paging()) else {
                return not_running(selected);
            };
            match vcpus.machine().debug_translate(&paging, linear) {
                Some(physical) => format!("{linear:#018x} -> {physical:#x}\n"),
                None => format!("{linear:#018x} is not mapped\n"),
            }
        }
        _ => format!("unknown command: {command}\n{HELP}"),
    }
}

fn not_running(index: usize) -> String {
    format!("CPU#{index} is not running\n")
}

fn parse_hex(text: &str) -> Option<u64> {
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    u64::from_str_radix(digits, 16).ok()
}

fn segment(text: &mut String, name: &str, segment: &Seg) {
    let _ = writeln!(
        text,
        "{name:<4} {:04x} base={:016x} limit={:08x} flags={:08x}",
        segment.sel, segment.base, segment.limit, segment.flags
    );
}

fn info_registers(cpu: &Cpu) -> String {
    let mut text = String::new();
    let _ = writeln!(
        text,
        "rip={:016x} rflags={:016x} cpl={}{}",
        cpu.rip,
        cpu.eflags_full(),
        cpu.cpl,
        if cpu.halted { " halted" } else { "" }
    );
    for (index, value) in cpu.gpr.iter().enumerate() {
        let _ = write!(text, "{:<3}={value:016x}", GPR_NAMES[index]);
        text.push(if (index + 1) % GPRS_PER_LINE == 0 {
            '\n'
        } else {
            ' '
        });
    }
    for (name, register) in SEGMENT_NAMES.iter().zip(&cpu.seg) {
        segment(&mut text, name, register);
    }
    segment(&mut text, "ldtr", &cpu.ldtr);
    segment(&mut text, "tr", &cpu.tr);
    for (name, table) in [("gdtr", &cpu.gdtr), ("idtr", &cpu.idtr)] {
        let _ = writeln!(
            text,
            "{name:<4} base={:016x} limit={:04x}",
            table.base, table.limit
        );
    }
    let _ = writeln!(
        text,
        "cr0={:016x} cr2={:016x} cr3={:016x} cr4={:016x}",
        cpu.cr0, cpu.cr2, cpu.cr3, cpu.cr4
    );
    let _ = writeln!(
        text,
        "efer={:016x} k_gs_base={:016x}",
        cpu.efer, cpu.kgsbase
    );
    let [dr0, dr1, dr2, dr3, ..] = cpu.dr;
    let _ = writeln!(
        text,
        "dr0={dr0:016x} dr1={dr1:016x} dr2={dr2:016x} dr3={dr3:016x}"
    );
    let _ = writeln!(text, "dr6={:016x} dr7={:016x}", cpu.dr[DR6], cpu.dr[DR7]);
    text
}

fn info_cpus(vcpus: &mut dyn Vcpus, selected: usize) -> String {
    let mut text = String::new();
    for index in 0..vcpus.count() {
        let marker = if index == selected { '*' } else { ' ' };
        let rip = vcpus
            .cpu(index)
            .map(|cpu| format!(" rip={:016x}", cpu.rip))
            .unwrap_or_default();
        let _ = writeln!(text, "{marker} {}{rip}", describe(vcpus, index));
    }
    text
}
