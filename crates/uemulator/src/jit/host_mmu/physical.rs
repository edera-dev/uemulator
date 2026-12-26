//! Places in a VM's physical space.

use std::collections::BTreeMap;

use super::tables::LARGE_PAGE_BYTES;
use super::{Space, Unavailable};

/// Above the holes that x86-64 platforms have below 4 GiB (local and I/O APIC, KVM's own pages).
const START: u64 = 1 << 32;

#[derive(Clone, Copy, Debug)]
struct Reservation {
    host: u64,
    length: u64,
    /// More than one only by `reserve_shared`.
    users: usize,
    shared: bool,
}

pub(crate) struct PhysicalSpace {
    end: u64,
    /// By physical address.
    taken: BTreeMap<u64, Reservation>,
}

impl PhysicalSpace {
    pub fn new(address_bits: u32) -> PhysicalSpace {
        PhysicalSpace {
            end: 1 << address_bits,
            taken: BTreeMap::new(),
        }
    }

    /// `Space::reserve`, but the same memory asked for again has the same place, which then takes
    /// one more `release`: for VMs that share a space.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub fn reserve_shared(&mut self, host: u64, length: u64) -> Result<u64, Unavailable> {
        for (&physical, reservation) in &mut self.taken {
            if reservation.shared && (reservation.host, reservation.length) == (host, length) {
                reservation.users += 1;
                return Ok(physical);
            }
        }
        self.reserve_new(host, length, true)
    }

    /// How many still have the place at `physical`.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub fn users(&self, physical: u64) -> usize {
        self.taken.get(&physical).map_or(0, |taken| taken.users)
    }

    fn reserve_new(&mut self, host: u64, length: u64, shared: bool) -> Result<u64, Unavailable> {
        let place = self.first_fit(host, length).ok_or_else(|| {
            Unavailable(format!(
                "{length:#x} bytes do not fit the hypervisor's physical address space"
            ))
        })?;
        let reservation = Reservation {
            host,
            length,
            users: 1,
            shared,
        };
        self.taken.insert(place, reservation);
        Ok(place)
    }

    fn first_fit(&self, host: u64, length: u64) -> Option<u64> {
        if length == 0 {
            return None;
        }
        let congruent = |from: u64| from + host.wrapping_sub(from) % LARGE_PAGE_BYTES;
        let mut place = congruent(START);
        for (&physical, reservation) in &self.taken {
            if place.checked_add(length)? <= physical {
                break;
            }
            place = place.max(congruent(physical + reservation.length));
        }
        (place.checked_add(length)? <= self.end).then_some(place)
    }
}

impl Space for PhysicalSpace {
    fn reserve(&mut self, host: u64, length: u64) -> Result<u64, Unavailable> {
        self.reserve_new(host, length, false)
    }

    fn release(&mut self, physical: u64, length: u64) {
        let Some(reservation) = self.taken.get_mut(&physical) else {
            debug_assert!(false, "{physical:#x} is not reserved");
            return;
        };
        debug_assert_eq!(reservation.length, length);
        reservation.users -= 1;
        if reservation.users == 0 {
            self.taken.remove(&physical);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BITS: u32 = 36;
    const MIB: u64 = 1 << 20;

    #[test]
    fn places_have_the_hosts_offset_in_a_large_page() {
        let mut space = PhysicalSpace::new(BITS);
        for host in [0x7f12_3456_7000, 0x1000, 0x20_0000, 0x7fff_ffe0_0000] {
            let physical = space.reserve(host, 0x3000).unwrap();
            assert_eq!((physical ^ host) % LARGE_PAGE_BYTES, 0, "{host:#x}");
            assert!(physical >= START);
        }
    }

    #[test]
    fn places_never_overlap_and_holes_are_used_again() {
        let mut space = PhysicalSpace::new(BITS);
        let mut state = 1u64;
        let mut held: Vec<(u64, u64)> = Vec::new();
        for _ in 0..2000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            if state >> 62 == 0 && !held.is_empty() {
                let (physical, length) = held.swap_remove((state >> 32) as usize % held.len());
                space.release(physical, length);
                continue;
            }
            let host = (state >> 17) & 0x7fff_ffff_f000;
            let length = (((state >> 40) & 0x7ff) + 1) << 12;
            let physical = space.reserve(host, length).unwrap();
            for &(other, other_length) in &held {
                assert!(physical + length <= other || other + other_length <= physical);
            }
            held.push((physical, length));
        }
        for (physical, length) in held {
            space.release(physical, length);
        }
        assert!(space.taken.is_empty());
        assert_eq!(space.reserve(0, 64 * MIB).unwrap(), START);
    }

    #[test]
    fn shared_memory_keeps_its_place_until_its_last_user_is_gone() {
        let mut space = PhysicalSpace::new(BITS);
        let own = space.reserve(0x5000, MIB).unwrap();
        let shared = space.reserve_shared(0x5000, MIB).unwrap();
        assert_ne!(shared, own);
        assert_eq!(space.reserve_shared(0x5000, MIB).unwrap(), shared);
        assert_ne!(space.reserve_shared(0x5000, 2 * MIB).unwrap(), shared);
        assert_ne!(space.reserve(0x5000, MIB).unwrap(), shared);
        assert_eq!(space.users(shared), 2);
        space.release(shared, MIB);
        assert_eq!(space.users(shared), 1);
        space.release(shared, MIB);
        assert_eq!(space.users(shared), 0);
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        let mut space = PhysicalSpace::new(BITS);
        assert!(space.reserve(0, 0).is_err());
        assert!(space.reserve(0, 1 << BITS).is_err());
        assert!(space.reserve(0, u64::MAX).is_err());
        assert_eq!(space.reserve(0, (1 << BITS) - START).unwrap(), START);
        assert!(space.reserve(0, 1 << 12).is_err());
    }
}
