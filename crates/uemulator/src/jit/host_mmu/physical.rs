//! Places in the physical space of a VM that has one to itself.

use core::ops::Range;

use super::tables::LARGE_PAGE_BYTES;
use super::{Space, Unavailable};

/// Above the holes that x86-64 platforms have below 4 GiB (local and I/O APIC, KVM's own pages).
const START: u64 = 1 << 32;

pub(crate) struct PhysicalSpace {
    end: u64,
    taken: Vec<Range<u64>>,
}

impl PhysicalSpace {
    pub fn new(address_bits: u32) -> PhysicalSpace {
        PhysicalSpace {
            end: 1 << address_bits,
            taken: Vec::new(),
        }
    }
}

impl Space for PhysicalSpace {
    /// The first gap that is large enough.
    fn reserve(&mut self, host: u64, length: u64) -> Result<u64, Unavailable> {
        let fits = |start: u64| {
            let end = start.saturating_add(length);
            let free = |taken: &Range<u64>| end <= taken.start || taken.end <= start;
            end <= self.end && self.taken.iter().all(free)
        };
        let place = core::iter::once(START)
            .chain(self.taken.iter().map(|range| range.end))
            .map(|from| from + host.wrapping_sub(from) % LARGE_PAGE_BYTES)
            .filter(|&start| fits(start))
            .min()
            .ok_or_else(|| {
                Unavailable(format!(
                    "{length:#x} bytes do not fit the hypervisor's physical address space"
                ))
            })?;
        self.taken.push(place..place + length);
        Ok(place)
    }

    fn release(&mut self, physical: u64, length: u64) {
        self.taken
            .retain(|range| *range != (physical..physical + length));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_are_congruent_and_apart_and_used_again() {
        const HOST: u64 = 0x7f00_0012_3000;
        const BYTES: u64 = 0x5000;
        let mut space = PhysicalSpace::new(36);
        let first = space.reserve(HOST, BYTES).unwrap();
        let second = space.reserve(HOST, BYTES).unwrap();
        let third = space.reserve(HOST + BYTES, 1 << 30).unwrap();
        for (host, place) in [(HOST, first), (HOST, second), (HOST + BYTES, third)] {
            assert_eq!((host ^ place) % LARGE_PAGE_BYTES, 0);
            assert!(place >= START);
        }
        assert!(first + BYTES <= second && first + BYTES <= third);
        assert!(second + BYTES <= third || third + (1 << 30) <= second);
        space.release(first, BYTES);
        assert_eq!(space.reserve(HOST, BYTES).unwrap(), first);
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        let mut space = PhysicalSpace::new(36);
        assert!(space.reserve(0, 1 << 36).is_err());
        assert!(space.reserve(0, (1 << 36) - START).is_ok());
        assert!(space.reserve(0, 1 << 12).is_err());
    }
}
