//! The dirty log (`ram::DirtyLog`) behind delta snapshots must see every write to guest RAM: a
//! store it misses leaves a delta silently wrong. One test per way a write reaches RAM, each
//! built so that it fails if that path stops marking. The threaded case is in `smp_tests.rs`,
//! and `machine/suspend/tests.rs` checks whole machines (with `check_dirty_tracking`).

use super::sys::{CR4_OSFXSR, CR4_OSXSAVE};
use super::test_support::*;
use super::*;
use crate::dev::guestmem::GuestMem;
use crate::testkit::{Harness, R9, RAX, RCX, RDI, RSI, SCRATCH};

const FIRST: u64 = SCRATCH;
const SECOND: u64 = SCRATCH + 0x3000;
const UNTOUCHED: u64 = SCRATCH + 0x8000;
const PARENT: [u8; 16] = [7; 16];
/// mov [rdi], rax; mov [rsi], rax; hlt
const STORE_TWICE: [u8; 7] = [0x48, 0x89, 0x07, 0x48, 0x89, 0x06, 0xf4];
/// mov rbx, [rdi]; mov [rdi], rax; hlt
const LOAD_THEN_STORE: [u8; 7] = [0x48, 0x8b, 0x1f, 0x48, 0x89, 0x07, 0xf4];
/// mov ecx, 1024; rep stosq; hlt: two pages through `rep_bulk`'s host fill.
const FILL_TWO_PAGES: [u8; 9] = [0xb9, 0x00, 0x04, 0x00, 0x00, 0xf3, 0x48, 0xab, 0xf4];

fn page(address: u64) -> usize {
    (address >> PAGE_SHIFT) as usize
}

fn dirty(cpu: &Cpu, address: u64) -> bool {
    cpu.page_has_code.dirty_log().is_dirty(page(address))
}

/// What a checkpoint does to the one vCPU: a new generation, and no write tag left over.
fn arm(cpu: &mut Cpu) {
    cpu.page_has_code.dirty_log().arm(PARENT);
    cpu.revoke_all_write_tags();
}

fn rerun(h: &mut Harness) {
    h.cpu.rip = crate::testkit::CODE_BASE;
    h.cpu.halted = false;
    h.run_to_halt();
}

/// Stores through the soft TLB: the first run leaves write tags for both pages; once armed, the
/// same stores (the JIT's inline ones, the interpreter's fast path) must take the slow path.
fn stores_mark_after_arming(jit: bool) {
    let mut h = Harness::new(&STORE_TWICE);
    if jit {
        let has_jit = h.enable_jit();
        // On the three hosts with a backend this test must run it.
        #[cfg(all(
            feature = "jit",
            any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                target_arch = "wasm32"
            )
        ))]
        assert!(has_jit, "no JIT on a host that has one");
        if !has_jit {
            return;
        }
    }
    h.cpu.gpr[RDI] = FIRST;
    h.cpu.gpr[RSI] = SECOND;
    h.cpu.gpr[RAX] = 1;
    h.run_to_halt();
    assert!(!dirty(&h.cpu, FIRST), "the log is not armed yet");
    arm(&mut h.cpu);
    h.cpu.gpr[RAX] = 2;
    rerun(&mut h);
    if let Some(jit) = &h.cpu.jit {
        assert!(jit.stats().translated > 0, "the stores ran interpreted");
    }
    assert_eq!(h.read_u64(FIRST), 2);
    assert!(dirty(&h.cpu, FIRST) && dirty(&h.cpu, SECOND));
    assert!(!dirty(&h.cpu, UNTOUCHED));
    // The tag comes back once the page is marked: the next stores are fast again.
    let slot = &h.cpu.tlb_view(page(FIRST) & (TLB_ENTRIES_PER_MODE - 1));
    assert_eq!(slot.tag_w, FIRST);
}

#[test]
fn interpreter_stores_mark_their_pages() {
    stores_mark_after_arming(false);
}

#[test]
fn jit_stores_mark_their_pages() {
    stores_mark_after_arming(true);
}

/// Stores through rsp have a TLB entry of their own on aarch64 (`TLB_HEADER_ENTRIES`), which a
/// checkpoint must take too: the second run's push must mark the page again.
#[test]
fn a_push_after_a_checkpoint_marks_its_page() {
    /// mov rsp, rdi; push rax; mov rsp, rdi; push rax; hlt
    const PUSH_TWICE: [u8; 9] = [0x48, 0x89, 0xfc, 0x50, 0x48, 0x89, 0xfc, 0x50, 0xf4];
    for jit in [false, true] {
        let mut h = Harness::new(&PUSH_TWICE);
        if jit && !h.enable_jit() {
            continue;
        }
        h.cpu.gpr[RDI] = FIRST + 0x100;
        h.run_to_halt();
        for value in 1..4 {
            arm(&mut h.cpu);
            h.cpu.gpr[RAX] = value;
            rerun(&mut h);
            assert_eq!(h.read_u64(FIRST + 0xf8), value);
            assert!(dirty(&h.cpu, FIRST), "jit {jit}, checkpoint {value}");
            assert!(!dirty(&h.cpu, UNTOUCHED), "jit {jit}");
        }
    }
}

/// A load fills the TLB entry first; it must not hand out the write tag of a clean page that the
/// store after it would then use without marking. The first run sets the page's Dirty bit, so
/// only the dirty log can withhold the tag.
#[test]
fn a_load_does_not_grant_a_clean_page_its_write_tag() {
    for jit in [false, true] {
        let mut h = Harness::new(&LOAD_THEN_STORE);
        if jit && !h.enable_jit() {
            continue;
        }
        h.cpu.gpr[RDI] = FIRST;
        h.run_to_halt();
        arm(&mut h.cpu);
        h.cpu.flush_tlb();
        rerun(&mut h);
        assert!(dirty(&h.cpu, FIRST), "jit {jit}");
    }
}

#[test]
fn rep_stos_marks_every_page_it_fills() {
    for jit in [false, true] {
        let mut h = Harness::new(&FILL_TWO_PAGES);
        if jit && !h.enable_jit() {
            continue;
        }
        h.cpu.gpr[RDI] = FIRST;
        h.cpu.gpr[RAX] = 0x5a;
        arm(&mut h.cpu);
        h.run_to_halt();
        assert!(
            dirty(&h.cpu, FIRST) && dirty(&h.cpu, FIRST + 0x1000),
            "jit {jit}"
        );
        assert!(!dirty(&h.cpu, FIRST + 0x2000), "jit {jit}");
    }
}

/// The JIT's inline `rep movs`/`rep stos` store through the TLB's write tag only, which arming
/// revokes: run warm, armed, they must still mark the pages they write, and a run after that
/// is inline again. Gated like `Insn::histogram_key`, which tells what reached the interpreter.
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
#[test]
fn inline_rep_movs_and_stos_mark_their_pages() {
    /// mov ecx, 64; rep movsb; mov ecx, 64; rep stosb; hlt: within one page each, which the JIT
    /// runs inline (`Gen::rep_string`) once the TLB holds the pages' tags.
    const COPY_AND_FILL_IN_PAGE: [u8; 15] = [
        0xb9, 0x40, 0x00, 0x00, 0x00, 0xf3, 0xa4, 0xb9, 0x40, 0x00, 0x00, 0x00, 0xf3, 0xaa, 0xf4,
    ];
    let mut h = Harness::new(&COPY_AND_FILL_IN_PAGE);
    if !h.enable_jit() {
        return;
    }
    let start = |h: &mut Harness| {
        h.cpu.gpr[RSI] = SECOND;
        h.cpu.gpr[RDI] = FIRST;
    };
    start(&mut h);
    h.run_to_halt();
    arm(&mut h.cpu);
    start(&mut h);
    rerun(&mut h);
    assert!(dirty(&h.cpu, FIRST), "the copy's and the fill's page");
    assert!(!dirty(&h.cpu, SECOND), "the copy's source");
    h.cpu.helper_histogram = Some(Default::default());
    start(&mut h);
    rerun(&mut h);
    let mut interpreted = h.cpu.helper_histogram.take().unwrap();
    interpreted.remove(
        &decode::decode(&[crate::testkit::HLT])
            .unwrap()
            .histogram_key(),
    );
    assert!(interpreted.is_empty(), "{} interpreted", interpreted.len());
}

/// Backward (DF = 1) `rep stosb` and `rep movsb` over two pages, which `Cpu::rep_bulk` writes a
/// page at a time downward from `rdi`: both pages and only them are marked.
#[test]
fn backward_rep_stos_and_movs_mark_every_page_they_write() {
    // std; mov ecx, 0x2000; rep stosb; cld; hlt
    const FILL_BACKWARD: [u8; 10] = [0xfd, 0xb9, 0x00, 0x20, 0x00, 0x00, 0xf3, 0xaa, 0xfc, 0xf4];
    // std; mov ecx, 0x2000; rep movsb; cld; hlt
    const COPY_BACKWARD: [u8; 10] = [0xfd, 0xb9, 0x00, 0x20, 0x00, 0x00, 0xf3, 0xa4, 0xfc, 0xf4];
    const LAST_BYTE: u64 = FIRST + 0x2fff;
    for (code, name) in [(FILL_BACKWARD, "stos"), (COPY_BACKWARD, "movs")] {
        for jit in [false, true] {
            let mut h = Harness::new(&code);
            if jit && !h.enable_jit() {
                continue;
            }
            h.cpu.gpr[RDI] = LAST_BYTE;
            h.cpu.gpr[RSI] = UNTOUCHED + 0x1fff;
            h.cpu.gpr[RAX] = 0x5a;
            arm(&mut h.cpu);
            h.run_to_halt();
            assert!(
                dirty(&h.cpu, FIRST + 0x1000) && dirty(&h.cpu, FIRST + 0x2000),
                "{name} jit {jit}"
            );
            assert!(
                !dirty(&h.cpu, FIRST) && !dirty(&h.cpu, FIRST + 0x3000),
                "{name} jit {jit}"
            );
        }
    }
}

/// The walker's Accessed and Dirty updates write the page tables.
#[test]
fn page_table_accessed_and_dirty_updates_mark_the_table() {
    const VA: u64 = 0x7000_0000;
    let mut h = Harness::new(&[crate::testkit::HLT]);
    let mut tables = PageTables::new(&mut h.cpu);
    let leaf = tables.map_4k(&mut h.cpu, VA, FIRST, PTE_PRESENT_WRITABLE_USER);
    arm(&mut h.cpu);
    h.cpu.translate(VA, mem::AccessKind::Read, false).unwrap();
    assert_ne!(read_pte(&h.cpu, leaf) & PTE_A, 0);
    assert!(
        dirty(&h.cpu, leaf),
        "setting Accessed did not mark the table"
    );
    assert!(!dirty(&h.cpu, FIRST), "a load marked its page");
    h.cpu.translate(VA, mem::AccessKind::Write, false).unwrap();
    assert!(dirty(&h.cpu, FIRST));
}

/// Writes by physical address: what the VMCB, the AVIC and shadow stacks use.
#[test]
fn physical_writes_mark_their_pages() {
    let mut h = Harness::new(&[crate::testkit::HLT]);
    arm(&mut h.cpu);
    h.cpu.phys_write(SECOND + 8, 8, 1);
    assert!(dirty(&h.cpu, SECOND));
    assert!(!dirty(&h.cpu, FIRST));
}

/// Device DMA bypasses every CPU path; `GuestMem` marks for it.
#[test]
fn device_writes_mark_every_page_they_touch() {
    let mut h = Harness::new(&[crate::testkit::HLT]);
    arm(&mut h.cpu);
    let pages = h.cpu.page_has_code.clone();
    let mut mem = GuestMem::for_pages(&mut h.cpu.ram, &pages);
    // Straddles two pages.
    assert!(mem.write(FIRST + 0xffc, &[1; 8]));
    assert!(crate::dev::iommu::PhysWrite::fetch_or_u32(
        &mut mem, SECOND, 1
    ));
    drop(mem);
    assert!(dirty(&h.cpu, FIRST) && dirty(&h.cpu, FIRST + 0x1000) && dirty(&h.cpu, SECOND));
    assert!(!dirty(&h.cpu, UNTOUCHED));
}

#[test]
fn an_unarmed_log_records_nothing_and_has_no_parent() {
    let mut h = Harness::new(&STORE_TWICE);
    h.cpu.gpr[RDI] = FIRST;
    h.cpu.gpr[RSI] = SECOND;
    h.run_to_halt();
    let log = h.cpu.page_has_code.dirty_log();
    assert!(!log.is_dirty(page(FIRST)));
    assert_eq!(log.parent(), None);
    log.arm(PARENT);
    assert_eq!(log.parent(), Some(PARENT));
    log.disarm();
    assert_eq!(log.parent(), None);
}

/// Runs of accesses that share a TLB probe (`Gen::guest_access` and `Gen::stack_run` on aarch64).
/// The log is armed before the loop starts and in the middle of it, and exactly the pages whose
/// bytes change afterwards must be marked: each iteration stores other values, and nothing else
/// writes. `rdi` puts the accesses inside a page and across two, `rsi` points to a third.
#[track_caller]
fn check_probe_group(body: &[u8]) {
    /// mov r9d, 4
    const HEAD: [u8; 6] = [0x41, 0xb9, 0x04, 0x00, 0x00, 0x00];
    /// add rax, rcx; vpaddb ymm0, ymm0, ymm1; dec r9d; jnz (rel32 follows). Every byte of rax and
    /// ymm0 changes, so that a store of any part of them changes the page.
    const TAIL: [u8; 12] = [
        0x48, 0x01, 0xc8, 0xc5, 0xfd, 0xfc, 0xc1, 0x41, 0xff, 0xc9, 0x0f, 0x85,
    ];
    const REL32_BYTES: usize = 4;
    const OFFSETS: [u64; 6] = [0x100, 0xfd0, 0xfe0, 0xfe8, 0xff0, 0xffc];
    /// `None`: before the first instruction. The others end up at the start of an iteration in
    /// the JIT, which looks at its budget there.
    const ARMED_AFTER: [Option<u64>; 5] = [None, Some(1), Some(7), Some(13), Some(19)];
    const WINDOW: core::ops::Range<u64> = FIRST..UNTOUCHED + PAGE_SIZE;
    let mut code = [&HEAD[..], body, &TAIL].concat();
    let back = HEAD.len() as i64 - (code.len() + REL32_BYTES) as i64;
    code.extend_from_slice(&(back as i32).to_le_bytes());
    code.push(crate::testkit::HLT);
    let mut armed_in_the_loop = false;
    for (offset, armed_after, flush, ordered, jit) in OFFSETS.into_iter().flat_map(|offset| {
        ARMED_AFTER.into_iter().flat_map(move |armed_after| {
            (0..8).map(move |bits| {
                (
                    offset,
                    armed_after,
                    bits & 1 != 0,
                    bits & 2 != 0,
                    bits & 4 != 0,
                )
            })
        })
    }) {
        let mut h = Harness::new(&code);
        if jit {
            if !h.enable_jit() {
                continue;
            }
            h.cpu.jit.as_mut().unwrap().set_ordered_memory(ordered);
        }
        h.cpu.ordered_memory = ordered;
        h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXSAVE;
        h.cpu.xcr0 = xsave::XCR0_SUPPORTED;
        let start = |h: &mut Harness| {
            h.cpu.gpr[RDI] = FIRST + offset;
            h.cpu.gpr[RSI] = SECOND + offset;
            h.cpu.rip = crate::testkit::CODE_BASE;
            h.cpu.halted = false;
        };
        h.cpu.gpr[RAX] = 0x1111_1111_1111_1111;
        h.cpu.gpr[RCX] = u64::from_le_bytes([1; 8]);
        h.cpu.xmm[0] = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
        h.cpu.xmm[1] = u128::from_le_bytes([1; 16]);
        h.cpu.ymm_hi[0] = h.cpu.xmm[0];
        h.cpu.ymm_hi[1] = h.cpu.xmm[1];
        // Leaves the block compiled and every tag it uses in the TLB.
        start(&mut h);
        h.run_to_halt();
        start(&mut h);
        if let Some(instructions) = armed_after {
            h.run(instructions);
            armed_in_the_loop |= jit && !h.cpu.halted && h.cpu.gpr[R9] > 0;
        }
        arm(&mut h.cpu);
        if flush {
            h.cpu.flush_tlb();
        }
        let window = WINDOW.start as usize..WINDOW.end as usize;
        let before = h.cpu.ram[window.clone()].to_vec();
        if !h.cpu.halted {
            h.run_to_halt();
        }
        let after = &h.cpu.ram[window];
        for (index, (before, after)) in before
            .chunks(PAGE_SIZE as usize)
            .zip(after.chunks(PAGE_SIZE as usize))
            .enumerate()
        {
            let address = FIRST + index as u64 * PAGE_SIZE;
            assert_eq!(
                dirty(&h.cpu, address),
                before != after,
                "marked against written, page {address:#x}: offset {offset:#x}, armed after \
                 {armed_after:?}, flushed {flush}, ordered {ordered}, jit {jit}"
            );
        }
        if let Some(jit) = &h.cpu.jit {
            assert!(jit.stats().translated > 0, "the group ran interpreted");
        }
    }
    #[cfg(all(feature = "jit", target_arch = "aarch64"))]
    assert!(
        armed_in_the_loop,
        "the log was never armed between two iterations"
    );
    #[cfg(not(all(feature = "jit", target_arch = "aarch64")))]
    let _ = armed_in_the_loop;
}

macro_rules! probe_groups {
    ($($(#[$attribute:meta])* $name:ident => $body:expr,)*) => {
        $($(#[$attribute])*
        #[test]
        fn $name() {
            check_probe_group(&$body);
        })*
    };
}

probe_groups! {
    /// `mov [rdi], rax; mov [rdi+8], eax; mov [rdi+16], ax; mov [rdi+24], al`
    scalar_stores_behind_one_probe => [0x48, 0x89, 0x07, 0x89, 0x47, 0x08, 0x66, 0x89, 0x47, 0x10, 0x88, 0x47, 0x18],
    /// `mov rbx, [rdi]; mov rdx, [rdi+8]; mov [rdi+16], rax; mov rbx, [rdi+24]`
    a_store_behind_the_probe_of_loads => [0x48, 0x8b, 0x1f, 0x48, 0x8b, 0x57, 0x08, 0x48, 0x89, 0x47, 0x10, 0x48, 0x8b, 0x5f, 0x18],
    /// `add [rdi], rax; inc dword ptr [rdi+16]; xor [rdi+25], al`
    read_modify_writes_behind_one_probe => [0x48, 0x01, 0x07, 0xff, 0x47, 0x10, 0x30, 0x47, 0x19],
    /// `mov rbx, [rdi+8]; add [rdi], rax`
    a_read_modify_write_behind_the_probe_of_a_load => [0x48, 0x8b, 0x5f, 0x08, 0x48, 0x01, 0x07],
    /// `movups [rdi], xmm0; movups [rdi+16], xmm0; vmovdqu [rdi+32], ymm0`
    vector_stores_behind_one_probe => [0x0f, 0x11, 0x07, 0x0f, 0x11, 0x47, 0x10, 0xc5, 0xfe, 0x7f, 0x47, 0x20],
    /// `movups xmm2, [rdi]; movups xmm3, [rdi+16]; movups [rdi+8], xmm0`
    a_vector_store_behind_the_probe_of_vector_loads => [0x0f, 0x10, 0x17, 0x0f, 0x10, 0x5f, 0x10, 0x0f, 0x11, 0x47, 0x08],
    /// `mov r10, rdi; and r10, -16; movaps xmm2, [r10]; movaps [r10+16], xmm0; movdqa [r10+32], xmm0`
    aligned_vector_stores_behind_one_probe => [0x49, 0x89, 0xfa, 0x49, 0x83, 0xe2, 0xf0, 0x41, 0x0f, 0x28, 0x12, 0x41, 0x0f, 0x29, 0x42, 0x10, 0x66, 0x41, 0x0f, 0x7f, 0x42, 0x20],
    /// `mov rbx, [rdi]; movups [rdi+16], xmm0; mov [rdi+40], rax; movups xmm2, [rdi+24]; movss dword ptr [rdi+48], xmm0`
    scalar_and_vector_stores_behind_one_probe => [0x48, 0x8b, 0x1f, 0x0f, 0x11, 0x47, 0x10, 0x48, 0x89, 0x47, 0x28, 0x0f, 0x10, 0x57, 0x18, 0xf3, 0x0f, 0x11, 0x47, 0x30],
    /// `movq rbx, xmm0; movq qword ptr [rdi], xmm0; movhps [rdi+8], xmm0; movd dword ptr [rdi+20], xmm0; pextrb [rdi+30], xmm0, 3`
    partial_vector_stores_behind_one_probe => [0x66, 0x48, 0x0f, 0x7e, 0xc3, 0x66, 0x0f, 0xd6, 0x07, 0x0f, 0x17, 0x47, 0x08, 0x66, 0x0f, 0x7e, 0x47, 0x14, 0x66, 0x0f, 0x3a, 0x14, 0x47, 0x1e, 0x03],
    /// `mov rbx, [rdi]; test al, 1; jz 1f; mov [rdi+8], rax; 1: mov rdx, [rdi+16]; mov rbx, [rdi+24]`
    a_store_on_one_way_behind_the_probe_of_a_load => [0x48, 0x8b, 0x1f, 0xa8, 0x01, 0x74, 0x04, 0x48, 0x89, 0x47, 0x08, 0x48, 0x8b, 0x57, 0x10, 0x48, 0x8b, 0x5f, 0x18],
    /// `mov rbx, [rdi]; add rdi, 16; mov [rdi], rax; mov [rdi+8], rax; sub rdi, 16; mov [rdi], eax`
    stores_through_a_base_that_moves => [0x48, 0x8b, 0x1f, 0x48, 0x83, 0xc7, 0x10, 0x48, 0x89, 0x07, 0x48, 0x89, 0x47, 0x08, 0x48, 0x83, 0xef, 0x10, 0x89, 0x07],
    /// `mov rbx, [rdi]; mov rdx, [rsi]; mov rbx, [rdi+8]; mov [rsi+8], rax; mov rdx, [rsi+16]`
    stores_through_two_bases => [0x48, 0x8b, 0x1f, 0x48, 0x8b, 0x16, 0x48, 0x8b, 0x5f, 0x08, 0x48, 0x89, 0x46, 0x08, 0x48, 0x8b, 0x56, 0x10],
    /// `mov rbx, [rdi]; mov rdx, [rdi+8]; movups xmm2, [rdi+16]; mov [rsi], rax`
    loads_behind_one_probe_mark_nothing => [0x48, 0x8b, 0x1f, 0x48, 0x8b, 0x57, 0x08, 0x0f, 0x10, 0x57, 0x10, 0x48, 0x89, 0x06],
    /// `mov r8, rsp; lea rsp, [rdi+64]; push rax; push rax; push rax; push rax; push rax; mov rsp, r8`
    a_run_of_pushes => [0x49, 0x89, 0xe0, 0x48, 0x8d, 0x67, 0x40, 0x50, 0x50, 0x50, 0x50, 0x50, 0x4c, 0x89, 0xc4],
    /// `mov r8, rsp; lea rsp, [rdi+64]; push rax; mov rsp, r8`
    one_push => [0x49, 0x89, 0xe0, 0x48, 0x8d, 0x67, 0x40, 0x50, 0x4c, 0x89, 0xc4],
    /// `mov r8, rsp; lea rsp, [rdi+32]; pop rbx; pop rdx; push rax; push rax; mov rsp, r8`
    pushes_after_pops => [0x49, 0x89, 0xe0, 0x48, 0x8d, 0x67, 0x20, 0x5b, 0x5a, 0x50, 0x50, 0x4c, 0x89, 0xc4],
    /// `mov r8, rsp; lea rsp, [rdi+32]; pop rbx; pop rdx; pop rbx; mov rsp, r8; mov [rsi], rax`
    pops_mark_nothing => [0x49, 0x89, 0xe0, 0x48, 0x8d, 0x67, 0x20, 0x5b, 0x5a, 0x5b, 0x4c, 0x89, 0xc4, 0x48, 0x89, 0x06],
}
