//! The unmapped ranges of an address space, for finding room without walking every area.

use alloc::collections::{BTreeMap, BTreeSet};

#[cfg(freestanding)]
use crate::prelude::*;

/// Ranges of `2^n..2^(n + 1)` bytes for every `n` an address can have.
const SIZE_CLASSES: usize = u64::BITS as usize;

#[derive(Clone)]
pub(crate) struct FreeRanges {
    /// Start to end; never touching.
    ranges: BTreeMap<u64, u64>,
    /// The starts of the ranges of each size class.
    by_size: Vec<BTreeSet<u64>>,
}

fn size_class(length: u64) -> usize {
    length.ilog2() as usize
}

impl FreeRanges {
    pub fn new(start: u64, end: u64) -> Self {
        let mut free = FreeRanges {
            ranges: BTreeMap::new(),
            by_size: vec![BTreeSet::new(); SIZE_CLASSES],
        };
        free.insert(start, end);
        free
    }

    fn insert(&mut self, start: u64, end: u64) {
        if start < end {
            self.ranges.insert(start, end);
            self.by_size[size_class(end - start)].insert(start);
        }
    }

    fn remove(&mut self, start: u64) -> Option<u64> {
        let end = self.ranges.remove(&start)?;
        self.by_size[size_class(end - start)].remove(&start);
        Some(end)
    }

    /// The free range that holds `address`.
    fn around(&self, address: u64) -> Option<(u64, u64)> {
        let (&start, &end) = self.ranges.range(..=address).next_back()?;
        (address < end).then_some((start, end))
    }

    pub fn is_free(&self, start: u64, end: u64) -> bool {
        self.around(start).is_some_and(|(_, last)| end <= last)
    }

    /// Takes `start..end`, which must be free, out.
    pub fn occupy(&mut self, start: u64, end: u64) {
        debug_assert!(self.is_free(start, end));
        if let Some((from, to)) = self.around(start) {
            self.remove(from);
            self.insert(from, start);
            self.insert(end, to);
        }
    }

    /// Puts `start..end`, none of which may be free, back.
    pub fn vacate(&mut self, start: u64, end: u64) {
        let below = self.ranges.range(..start).next_back();
        let from = match below {
            Some((&from, &to)) if to == start => from,
            _ => start,
        };
        self.remove(from);
        let to = self.remove(end).unwrap_or(end);
        self.insert(from, to);
    }

    /// The highest free `length` bytes between `low` and `high`.
    pub fn highest(&self, length: u64, low: u64, high: u64) -> Option<u64> {
        let fit = |start: u64, end: u64| {
            let end = end.min(high);
            (end.checked_sub(start.max(low))? >= length).then(|| end - length)
        };
        let mut best: Option<u64> = None;
        for class in &self.by_size[size_class(length)..] {
            for &start in class.range(..high).rev() {
                if best.is_some_and(|best| start <= best) {
                    break;
                }
                if let Some(found) = fit(start, self.ranges[&start]) {
                    best = Some(found);
                    break;
                }
                if start <= low {
                    break;
                }
            }
        }
        best
    }

    #[cfg(test)]
    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.ranges.iter().map(|(&start, &end)| (start, end))
    }
}

#[cfg(test)]
mod tests {
    use super::FreeRanges;

    #[test]
    fn the_highest_range_that_is_long_enough_wins() {
        let mut free = FreeRanges::new(0x1000, 0x10_0000);
        assert_eq!(free.highest(0x1000, 0x1000, 0x8_0000), Some(0x7_f000));
        free.occupy(0x7_f000, 0x8_0000);
        free.occupy(0x7_0000, 0x7_d000);
        assert_eq!(free.highest(0x2000, 0x1000, 0x8_0000), Some(0x7_d000));
        assert_eq!(free.highest(0x3000, 0x1000, 0x8_0000), Some(0x6_d000));
        assert_eq!(free.highest(0x3000, 0x6_e000, 0x8_0000), None);
        free.vacate(0x7_f000, 0x8_0000);
        assert_eq!(free.highest(0x3000, 0x1000, 0x8_0000), Some(0x7_d000));
        free.vacate(0x7_0000, 0x7_d000);
        assert_eq!(free.iter().collect::<Vec<_>>(), [(0x1000, 0x10_0000)]);
    }
}
