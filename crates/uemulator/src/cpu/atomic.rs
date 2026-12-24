//! Guest memory accesses with x86 ordering, for vCPUs running on separate host threads.
//!
//! x86 is TSO: loads are not reordered with other loads, stores are not reordered with other
//! stores or with earlier loads, and only a store may pass a later load. Acquire loads and
//! release stores give exactly that (plus store-to-load ordering that x86 does not require), and
//! on an x86 host they are plain `mov`s. On an aarch64 host they are `ldar`/`stlr`, which is what
//! keeps a guest spin lock (`lock cmpxchg` to take, a plain `mov` to release) correct.
//!
//! These take host addresses (the soft TLB's `addend` already produced one), so the caller has
//! done the translation and the bounds check. Natural alignment is what makes an access a single
//! host atomic. x86 also promises one for a misaligned access that stays inside a quadword (AMD
//! APM vol. 2, 7.3.2), which a single plain host access of the same width gives (on aarch64 with
//! FEAT_LSE2), next to a fence for its order.

use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering, fence};

/// Loads `size` (1, 2, 4 or 8) bytes at `host` with acquire ordering.
///
/// # Safety
/// `host..host + size` must be readable memory.
#[inline(always)]
pub(crate) unsafe fn load(host: *const u8, size: u8) -> u64 {
    unsafe {
        match size {
            1 => (*host.cast::<AtomicU8>()).load(Ordering::Acquire) as u64,
            2 if host as usize & 1 == 0 => {
                (*host.cast::<AtomicU16>()).load(Ordering::Acquire) as u64
            }
            4 if host as usize & 3 == 0 => {
                (*host.cast::<AtomicU32>()).load(Ordering::Acquire) as u64
            }
            8 if host as usize & 7 == 0 => (*host.cast::<AtomicU64>()).load(Ordering::Acquire),
            _ => {
                let value = unaligned_load(host, size);
                fence(Ordering::Acquire);
                value
            }
        }
    }
}

/// Reads exactly `size` (1 to 8) bytes, whatever the alignment, at once if the host has a load of
/// that size. A page-straddling guest access
/// reaches `load` and `store` in pieces of any size up to 7; reading or writing a whole `u64`
/// there would take in the neighbouring bytes.
unsafe fn unaligned_load(host: *const u8, size: u8) -> u64 {
    unsafe {
        match size {
            2 => host.cast::<u16>().read_unaligned() as u64,
            4 => host.cast::<u32>().read_unaligned() as u64,
            8 => host.cast::<u64>().read_unaligned(),
            _ => {
                let mut bytes = [0u8; 8];
                core::ptr::copy_nonoverlapping(host, bytes.as_mut_ptr(), size as usize);
                u64::from_le_bytes(bytes)
            }
        }
    }
}

/// The exact-width counterpart of `unaligned_load`.
unsafe fn unaligned_store(host: *mut u8, size: u8, value: u64) {
    unsafe {
        match size {
            2 => host.cast::<u16>().write_unaligned(value as u16),
            4 => host.cast::<u32>().write_unaligned(value as u32),
            8 => host.cast::<u64>().write_unaligned(value),
            _ => {
                let bytes = value.to_le_bytes();
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), host, size as usize);
            }
        }
    }
}

/// Stores the low `size` bytes of `value` at `host` with release ordering.
///
/// # Safety
/// `host..host + size` must be writable memory.
#[inline(always)]
pub(crate) unsafe fn store(host: *mut u8, size: u8, value: u64) {
    unsafe {
        match size {
            1 => (*host.cast::<AtomicU8>()).store(value as u8, Ordering::Release),
            2 if host as usize & 1 == 0 => {
                (*host.cast::<AtomicU16>()).store(value as u16, Ordering::Release)
            }
            4 if host as usize & 3 == 0 => {
                (*host.cast::<AtomicU32>()).store(value as u32, Ordering::Release)
            }
            8 if host as usize & 7 == 0 => {
                (*host.cast::<AtomicU64>()).store(value, Ordering::Release)
            }
            _ => {
                fence(Ordering::Release);
                unaligned_store(host, size, value);
            }
        }
    }
}

/// Loads 16 bytes with acquire ordering, at once where the host can: every aarch64 with FEAT_LSE2
/// and every x86-64 with AVX does it for these instructions, which are also what the JIT's vector
/// loads and stores use, so both see each other's whole. Elsewhere the halves may be two accesses.
///
/// # Safety
/// `host` must point at 16-byte aligned, readable memory.
#[inline]
pub(crate) unsafe fn load_u128(host: *const u8) -> u128 {
    // `asm!`, as the compiler may split a plain 16-byte copy.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let value: core::arch::aarch64::uint8x16_t;
        core::arch::asm!(
            "ldr {value:q}, [{host}]",
            "dmb ishld",
            value = out(vreg) value,
            host = in(reg) host,
            options(nostack, preserves_flags, readonly),
        );
        core::mem::transmute(value)
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        // xmm0 by name and through memory: the UEFI target is soft-float, where `asm!` takes no
        // `xmm_reg` operand, though the processor has SSE2 on. Any call may clobber xmm0, so
        // generated code never keeps a value in it across a helper.
        let mut value = 0u128;
        core::arch::asm!(
            "movdqa xmm0, xmmword ptr [{host}]",
            "movdqu xmmword ptr [{value}], xmm0",
            value = in(reg) &mut value,
            host = in(reg) host,
            out("xmm0") _,
            options(nostack, preserves_flags),
        );
        value
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    unsafe {
        load(host, 8) as u128 | ((load(host.add(8), 8) as u128) << 64)
    }
}

/// The release store that goes with `load_u128`.
///
/// # Safety
/// `host` must point at 16-byte aligned, writable memory.
#[inline]
pub(crate) unsafe fn store_u128(host: *mut u8, value: u128) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let value: core::arch::aarch64::uint8x16_t = core::mem::transmute(value);
        core::arch::asm!(
            "dmb ish",
            "str {value:q}, [{host}]",
            value = in(vreg) value,
            host = in(reg) host,
            options(nostack, preserves_flags),
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!(
            "movdqu xmm0, xmmword ptr [{value}]",
            "movdqa xmmword ptr [{host}], xmm0",
            value = in(reg) &value,
            host = in(reg) host,
            out("xmm0") _,
            options(nostack, preserves_flags),
        );
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    unsafe {
        store(host, 8, value as u64);
        store(host.add(8), 8, (value >> 64) as u64);
    }
}

/// Whether `compare_exchange` can be one host atomic: `size` bytes at `host` are naturally aligned.
pub(crate) fn is_atomic_operand(host: *const u8, size: u8) -> bool {
    matches!(size, 1 | 2 | 4 | 8) && host as usize & (size as usize - 1) == 0
}

/// Replaces the `size` bytes at `host` with `new` if they still hold `expected`, with the full
/// barrier a `lock` prefix implies. `Err` carries the value found.
///
/// # Safety
/// `host..host + size` must be writable memory, and `is_atomic_operand(host, size)` must hold.
pub(crate) unsafe fn compare_exchange(
    host: *mut u8,
    size: u8,
    expected: u64,
    new: u64,
) -> Result<(), u64> {
    const ORDER: Ordering = Ordering::SeqCst;
    unsafe {
        match size {
            1 => (*host.cast::<AtomicU8>())
                .compare_exchange(expected as u8, new as u8, ORDER, ORDER)
                .map(drop)
                .map_err(u64::from),
            2 => (*host.cast::<AtomicU16>())
                .compare_exchange(expected as u16, new as u16, ORDER, ORDER)
                .map(drop)
                .map_err(u64::from),
            4 => (*host.cast::<AtomicU32>())
                .compare_exchange(expected as u32, new as u32, ORDER, ORDER)
                .map(drop)
                .map_err(u64::from),
            _ => (*host.cast::<AtomicU64>())
                .compare_exchange(expected, new, ORDER, ORDER)
                .map(drop),
        }
    }
}

/// Atomically sets `bits` in the 8-byte entry at `host` if it still holds `expected`; the page
/// walker's Accessed/Dirty update. `Err` carries the value found.
///
/// # Safety
/// `host` must point at an 8-byte aligned, writable entry.
pub(crate) unsafe fn update_entry_u64(host: *mut u8, expected: u64, new: u64) -> Result<(), u64> {
    unsafe { compare_exchange(host, 8, expected, new) }
}

/// The 32-bit counterpart of `update_entry_u64`.
///
/// # Safety
/// `host` must point at a 4-byte aligned, writable entry.
pub(crate) unsafe fn update_entry_u32(host: *mut u8, expected: u32, new: u32) -> Result<(), u32> {
    unsafe { compare_exchange(host, 4, expected as u64, new as u64).map_err(|found| found as u32) }
}

/// 16-byte compare-and-swap for `cmpxchg16b`. `None`: this host has no such instruction for the
/// guest to share, and the caller must run the access in an exclusive section instead.
/// `Some(Ok(()))` swapped; `Some(Err(found))` did not.
///
/// # Safety
/// `host` must point at 16-byte aligned, writable memory.
pub(crate) unsafe fn compare_exchange_u128(
    host: *mut u8,
    expected: u128,
    new: u128,
) -> Option<Result<(), u128>> {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let (expected_low, expected_high) = (expected as u64, (expected >> 64) as u64);
        let (new_low, new_high) = (new as u64, (new >> 64) as u64);
        let (found_low, found_high): (u64, u64);
        // Load-exclusive pair, compare both halves, store-exclusive pair; retry when another
        // observer broke the reservation. A mismatch stores what was read: without FEAT_LSE2 the
        // two halves are one read only if the store-exclusive succeeds, and x86 writes the
        // destination back too. The JIT's exclusive loop does the same.
        core::arch::asm!(
            "2:",
            "ldaxp {found_low}, {found_high}, [{host}]",
            "cmp {found_low}, {expected_low}",
            "ccmp {found_high}, {expected_high}, #0, eq",
            "csel {stored_low}, {new_low}, {found_low}, eq",
            "csel {stored_high}, {new_high}, {found_high}, eq",
            "stlxp {status:w}, {stored_low}, {stored_high}, [{host}]",
            "cbnz {status:w}, 2b",
            host = in(reg) host,
            expected_low = in(reg) expected_low,
            expected_high = in(reg) expected_high,
            new_low = in(reg) new_low,
            new_high = in(reg) new_high,
            found_low = out(reg) found_low,
            found_high = out(reg) found_high,
            stored_low = out(reg) _,
            stored_high = out(reg) _,
            status = out(reg) _,
            options(nostack),
        );
        let found = found_low as u128 | ((found_high as u128) << 64);
        Some(if found == expected {
            Ok(())
        } else {
            Err(found)
        })
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        // Inline `lock cmpxchg16b` rather than `core::arch::x86_64::cmpxchg16b`: without the
        // target feature enabled crate-wide, rustc 1.97 lowers the intrinsic to a call to
        // `__atomic_compare_exchange_16`, which nothing links (on Linux or UEFI). The
        // instruction takes the new value in rcx:rbx, but rbx is LLVM's, so the low half is
        // swapped into it around the instruction. Every operand is pinned to a named register:
        // rustc 1.100 gives a plain `reg` operand rbx itself (1.97 never did), and the swap would
        // then overwrite the address before the instruction used it. Failure leaves the found
        // value in rdx:rax; success leaves `expected` there, which is then what was found.
        unsafe fn exchange(host: *mut u8, expected: u128, new: u128) -> u128 {
            let (found_low, found_high): (u64, u64);
            unsafe {
                core::arch::asm!(
                    "xchg rsi, rbx",
                    "lock cmpxchg16b xmmword ptr [rdi]",
                    "mov rbx, rsi",
                    in("rdi") host,
                    inout("rsi") new as u64 => _,
                    in("rcx") (new >> 64) as u64,
                    inout("rax") expected as u64 => found_low,
                    inout("rdx") (expected >> 64) as u64 => found_high,
                    options(nostack),
                );
            }
            found_low as u128 | ((found_high as u128) << 64)
        }
        // CPUID.1:ECX bit 13. Every x86-64 part but the earliest Opterons has it.
        const CPUID_ECX_CMPXCHG16B: u32 = 1 << 13;
        if core::arch::x86_64::__cpuid(1).ecx & CPUID_ECX_CMPXCHG16B == 0 {
            return None;
        }
        let found = exchange(host, expected, new);
        Some(if found == expected {
            Ok(())
        } else {
            Err(found)
        })
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = (host, expected, new);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// 16-byte aligned scratch memory.
    #[repr(align(16))]
    struct Aligned([u8; 64]);

    #[test]
    fn loads_and_stores_round_trip_every_size_and_alignment() {
        let mut memory = Aligned([0; 64]);
        let base = memory.0.as_mut_ptr();
        for size in [1u8, 2, 4, 8] {
            for offset in 0..9usize {
                let value = 0x1122_3344_5566_7788u64 >> (8 * (8 - size as u32) % 64);
                let masked = if size == 8 {
                    value
                } else {
                    value & ((1u64 << (8 * size as u32)) - 1)
                };
                unsafe {
                    store(base.add(offset), size, masked);
                    assert_eq!(load(base.add(offset), size), masked, "{size} at {offset}");
                }
            }
        }
    }

    #[test]
    fn every_size_up_to_eight_touches_exactly_its_bytes() {
        // The pieces of a page-straddling access are 1 to 7 bytes: 3, 5, 6 and 7 are not a host
        // atomic width and must not read or write the bytes around them.
        for size in 1u8..=8 {
            for offset in 8..17usize {
                let mut memory = Aligned([0xaa; 64]);
                let base = memory.0.as_mut_ptr();
                let value = 0x0102_0304_0506_0708u64;
                let expected = if size == 8 {
                    value
                } else {
                    value & ((1u64 << (8 * size as u32)) - 1)
                };
                unsafe { store(base.add(offset), size, value) };
                for (position, byte) in memory.0.iter().enumerate() {
                    let inside = (offset..offset + size as usize).contains(&position);
                    assert_eq!(
                        *byte == 0xaa,
                        !inside,
                        "size {size} at {offset}, byte {position}"
                    );
                }
                assert_eq!(unsafe { load(base.add(offset), size) }, expected);
            }
        }
    }

    #[test]
    fn a_store_writes_exactly_its_width() {
        let mut memory = Aligned([0xff; 64]);
        let base = memory.0.as_mut_ptr();
        unsafe { store(base.add(4), 2, 0) };
        assert_eq!(memory.0[3], 0xff);
        assert_eq!(&memory.0[4..6], [0, 0]);
        assert_eq!(memory.0[6], 0xff);
    }

    #[test]
    fn compare_exchange_swaps_only_on_a_match() {
        let mut memory = Aligned([0; 64]);
        let base = memory.0.as_mut_ptr();
        unsafe {
            store(base, 4, 7);
            assert_eq!(compare_exchange(base, 4, 6, 9), Err(7));
            assert_eq!(load(base, 4), 7);
            assert_eq!(compare_exchange(base, 4, 7, 9), Ok(()));
            assert_eq!(load(base, 4), 9);
        }
    }

    #[test]
    fn only_naturally_aligned_operands_are_atomic() {
        let mut memory = Aligned([0; 64]);
        let base = memory.0.as_mut_ptr();
        unsafe {
            assert!(is_atomic_operand(base, 8));
            assert!(!is_atomic_operand(base.add(4), 8));
            assert!(is_atomic_operand(base.add(4), 4));
            assert!(!is_atomic_operand(base.add(2), 4));
            assert!(!is_atomic_operand(base, 16));
        }
    }

    #[test]
    fn threads_incrementing_with_compare_exchange_lose_no_update() {
        const THREADS: usize = 4;
        const INCREMENTS: u64 = 20_000;
        let memory = Arc::new(Aligned([0; 64]));
        let address = memory.0.as_ptr() as usize;
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                std::thread::spawn(move || {
                    let host = address as *mut u8;
                    for _ in 0..INCREMENTS {
                        loop {
                            let seen = unsafe { load(host, 8) };
                            if unsafe { compare_exchange(host, 8, seen, seen + 1) }.is_ok() {
                                break;
                            }
                        }
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(
            unsafe { load(memory.0.as_ptr(), 8) },
            THREADS as u64 * INCREMENTS
        );
    }

    #[test]
    fn the_sixteen_byte_exchange_swaps_both_halves_or_neither() {
        let mut memory = Aligned([0; 64]);
        let base = memory.0.as_mut_ptr();
        let first = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
        let second = 0x1111_2222_3333_4444_5555_6666_7777_8888u128;
        unsafe {
            store(base, 8, first as u64);
            store(base.add(8), 8, (first >> 64) as u64);
            let Some(mismatch) = compare_exchange_u128(base, second, 0) else {
                return; // no 16-byte atomic on this host
            };
            assert_eq!(mismatch, Err(first));
            assert_eq!(load(base, 8), first as u64);
            assert_eq!(compare_exchange_u128(base, first, second), Some(Ok(())));
            assert_eq!(load(base, 8), second as u64);
            assert_eq!(load(base.add(8), 8), (second >> 64) as u64);
        }
    }

    /// The pattern a guest spin lock relies on: data written before a flag is visible to whoever
    /// sees the flag. On an aarch64 host with plain loads or stores every form fails, which takes
    /// the data and the flag in different cache lines: in one, an Apple core never showed it.
    #[test]
    fn message_passing_through_release_and_acquire_never_shows_stale_data() {
        const ROUNDS: u64 = 2_000_000;
        const FLAG: usize = 0;
        const DATA: usize = 0x200;
        #[repr(align(1024))]
        struct Lines([u8; 1024]);
        type Load = unsafe fn(*const u8) -> u64;
        type Store = unsafe fn(*mut u8, u64);
        // Each at the offset from `FLAG` and `DATA` that makes it the form it is.
        const FORMS: [(&str, Load, Store); 3] = [
            (
                "aligned",
                |host| unsafe { load(host, 8) },
                |host, value| unsafe { store(host, 8, value) },
            ),
            (
                "misaligned",
                |host| unsafe { load(host.add(1), 8) },
                |host, value| unsafe { store(host.add(1), 8, value) },
            ),
            (
                "16 bytes",
                |host| unsafe { load_u128(host) as u64 },
                |host, value| unsafe { store_u128(host, value as u128) },
            ),
        ];
        for (form, load, store) in FORMS {
            let memory = Arc::new(Lines([0; 1024]));
            let address = memory.0.as_ptr() as usize;
            let reader = std::thread::spawn(move || {
                let host = address as *const u8;
                let mut violations = 0u64;
                loop {
                    let flag = unsafe { load(host.wrapping_add(FLAG)) };
                    let data = unsafe { load(host.wrapping_add(DATA)) };
                    violations += (data < flag) as u64;
                    if flag == ROUNDS {
                        return violations;
                    }
                }
            });
            let host = address as *mut u8;
            for round in 1..=ROUNDS {
                unsafe {
                    store(host.wrapping_add(DATA), round);
                    store(host.wrapping_add(FLAG), round);
                }
            }
            assert_eq!(reader.join().unwrap(), 0, "{form}");
        }
    }

    /// The two halves a failed compare returns must be one read: an `ldaxp` pair is single-copy
    /// atomic only if the `stlxp` after it succeeds (Arm ARM, B2.2.1; FEAT_LSE2 promises more, so
    /// a host that has it, as every one that runs the tests, cannot show the torn value). So no
    /// path out of the loop may skip the store.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a_failed_16_byte_exchange_stores_what_it_read() {
        const LDAXP_MASK: u32 = 0xffff_8000;
        const LDAXP: u32 = 0xc87f_8000;
        const STLXP_MASK: u32 = 0xffe0_8000;
        const STLXP: u32 = 0xc820_8000;
        const CONDITIONAL_BRANCH_MASK: u32 = 0xff00_0000;
        const CONDITIONAL_BRANCH: u32 = 0x5400_0000;
        const FUNCTION_WORDS: usize = 256;
        let function = compare_exchange_u128 as *const () as *const u32;
        let code = (0..FUNCTION_WORDS).map(|index| unsafe { function.add(index).read() });
        let exchange: Vec<u32> = code
            .skip_while(|word| word & LDAXP_MASK != LDAXP)
            .take_while(|word| word & STLXP_MASK != STLXP)
            .collect();
        assert!(!exchange.is_empty() && exchange.len() < 10);
        assert!(
            exchange
                .iter()
                .all(|word| word & CONDITIONAL_BRANCH_MASK != CONDITIONAL_BRANCH),
            "{exchange:x?}"
        );
    }
}
