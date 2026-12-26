use super::*;

const PHYSICAL: u64 = 0x1_4000_0000;
const HOST: u64 = 0x7f12_3440_0000;
const LINEAR: u64 = 0x5555_5555_5000;

fn tables() -> Tables {
    Tables::new(Memory::new(Tables::BYTES), PHYSICAL)
}

fn region(host: u64, length: u64, physical: u64) -> Region {
    Region {
        host,
        length,
        physical,
        writable: true,
        executable: false,
    }
}

#[test]
fn a_region_is_at_its_biased_address_and_only_there() {
    let mut tables = tables();
    let region = region(
        HOST - PAGE_BYTES,
        2 * LARGE_PAGE_BYTES,
        0x2_0000_0000 - PAGE_BYTES,
    );
    tables.map_region(&region).unwrap();
    assert!(!tables.take_flush(), "nothing was there before");
    for offset in [0, 1, PAGE_BYTES, LARGE_PAGE_BYTES + 5, region.length - 1] {
        assert_eq!(
            tables.walk(biased(region.host + offset)),
            Some((region.physical + offset, Rights::WRITE))
        );
        assert_eq!(tables.walk(region.host + offset), None);
    }
    assert_eq!(tables.walk(biased(region.host - 1)), None);
    assert_eq!(tables.walk(biased(region.host + region.length)), None);
}

#[test]
fn a_large_congruent_region_takes_large_pages() {
    let mut tables = tables();
    let before = tables.fresh;
    let gigabytes = 8 << 30;
    tables
        .map_region(&region(HOST, gigabytes, 0x10_0000_0000))
        .unwrap();
    // One table per GiB, one more as it starts within one, and one above them.
    assert_eq!(tables.fresh - before, 8 + 1 + 1);
    assert_eq!(
        tables.walk(biased(HOST + gigabytes - 1)),
        Some((0x10_0000_0000 + gigabytes - 1, Rights::WRITE))
    );
}

#[test]
fn an_unmapped_region_gives_its_tables_back_and_leaves_its_neighbour() {
    let mut tables = tables();
    let one = region(HOST + PAGE_BYTES, PAGE_BYTES, 0x2_0000_1000);
    let two = region(HOST + 2 * PAGE_BYTES, PAGE_BYTES, 0x2_0000_2000);
    tables.map_region(&one).unwrap();
    let used = tables.fresh;
    tables.map_region(&two).unwrap();
    tables.unmap_region(&one);
    assert!(tables.take_flush());
    assert_eq!(tables.walk(biased(one.host)), None);
    assert!(tables.walk(biased(two.host)).is_some());
    assert!(tables.free.is_empty());
    tables.unmap_region(&two);
    assert_eq!(tables.free.len(), 3);
    tables.map_region(&one).unwrap();
    assert_eq!(tables.fresh, used, "new pages where free ones are left");
    let old = tables.walk(biased(two.host));
    assert_eq!(old, None, "a reused table keeps old entries");
}

#[test]
fn memory_in_the_guard_or_across_the_end_is_refused() {
    let mut tables = tables();
    // The host address after the one that is the end of the biased half.
    let end = 1 << 46;
    let guard = region(end - BIAS_GUARD, PAGE_BYTES, 0);
    assert!(tables.map_region(&guard).is_err());
    let across = region(end - PAGE_BYTES, 2 * PAGE_BYTES, 0);
    assert!(tables.map_region(&across).is_err());
    let last = region(end - BIAS_GUARD - PAGE_BYTES, PAGE_BYTES, 0);
    assert!(tables.map_region(&last).is_ok());
}

#[test]
fn guest_pages_come_and_go_and_say_when_to_flush() {
    let mut tables = tables();
    let page = 0x2_0000_3000;
    tables.map_guest(LINEAR, page, false);
    assert!(!tables.take_flush(), "a new mapping needs none");
    assert_eq!(tables.walk(LINEAR + 9), Some((page + 9, Rights::READ)));
    assert_eq!(tables.walk(biased(LINEAR)), None);
    tables.map_guest(LINEAR, page, true);
    assert_eq!(tables.take_flush(), !format::WIDENS_WITHOUT_FLUSH);
    assert_eq!(tables.walk(LINEAR), Some((page, Rights::WRITE)));
    tables.map_guest(LINEAR, page + PAGE_BYTES, true);
    assert!(tables.take_flush(), "it maps another page now");
    tables.unmap_guest(LINEAR + PAGE_BYTES, PAGE_SHIFT);
    assert!(!tables.take_flush(), "nothing was there");
    tables.unmap_guest(LINEAR + 5, PAGE_SHIFT);
    assert!(tables.take_flush());
    assert_eq!(tables.walk(LINEAR), None);
}

#[test]
fn an_aligned_range_is_unmapped_and_its_surroundings_stay() {
    for shift in [LARGE_PAGE_SHIFT, 30, 39] {
        let mut tables = tables();
        let start = LINEAR >> shift << shift;
        let size = 1u64 << shift;
        let inside = [start, LINEAR, start + size - PAGE_BYTES];
        let outside = [start - PAGE_BYTES, start + size];
        for page in inside.into_iter().chain(outside) {
            tables.map_guest(page, 0x2_0000_0000, true);
        }
        tables.take_flush();
        tables.unmap_guest(LINEAR, shift);
        assert!(tables.take_flush());
        assert!(inside.iter().all(|&page| tables.walk(page).is_none()));
        assert!(outside.iter().all(|&page| tables.walk(page).is_some()));
    }
    let mut tables = tables();
    tables.map_guest(LINEAR, 0x2_0000_0000, true);
    tables.unmap_guest(0, u64::BITS);
    assert_eq!(tables.walk(LINEAR), None);
}

#[test]
fn clearing_the_guest_half_leaves_the_biased_one_and_reuses_the_tables() {
    let mut tables = tables();
    tables
        .map_region(&region(HOST, PAGE_BYTES, 0x2_0000_0000))
        .unwrap();
    tables.clear_guest();
    assert!(!tables.take_flush(), "there was nothing to forget");
    let mut used = None;
    for round in 0..3 {
        let page = LINEAR + (round << 40);
        tables.map_guest(page, 0x2_0000_0000, true);
        tables.map_guest(page + LARGE_PAGE_BYTES, 0x2_0000_0000, true);
        tables.clear_guest();
        assert!(tables.take_flush());
        assert_eq!(tables.walk(page), None);
        assert_eq!(*used.get_or_insert(tables.fresh), tables.fresh);
    }
    assert!(tables.walk(biased(HOST)).is_some());
}

#[test]
fn out_of_tables_the_guest_half_starts_over() {
    let mut tables = tables();
    for index in 0..2 * TABLE_PAGES as u64 {
        let page = index * LARGE_PAGE_BYTES;
        tables.map_guest(page, 0x2_0000_0000, true);
        assert!(tables.walk(page).is_some());
    }
    assert!(tables.take_flush());
    assert_eq!(tables.walk(0), None);
}

#[test]
fn writes_are_revoked_from_all_pages_or_from_every_alias_of_one() {
    let (page, other) = (0x2_0000_0000, 0x2_0000_1000);
    let mut tables = tables();
    let alias = LINEAR + (1 << 32);
    tables.map_guest(LINEAR, page, true);
    tables.map_guest(alias, page, true);
    tables.map_guest(LINEAR + PAGE_BYTES, other, true);
    let writable = |tables: &Tables, linear| tables.walk(linear).unwrap().1.write;
    tables.revoke_guest_writes_to(page + 8);
    assert!(tables.take_flush());
    assert!(!writable(&tables, LINEAR) && !writable(&tables, alias));
    assert!(writable(&tables, LINEAR + PAGE_BYTES));
    tables.revoke_guest_writes_to(page);
    assert!(!tables.take_flush(), "nothing was left to revoke");
    tables.map_guest(LINEAR, page, true);
    tables.revoke_guest_writes();
    assert!(!writable(&tables, LINEAR) && !writable(&tables, LINEAR + PAGE_BYTES));
}

#[test]
fn a_page_mapped_elsewhere_since_is_not_taken_for_the_old_one() {
    let (page, other) = (0x2_0000_0000, 0x2_0000_1000);
    let mut tables = tables();
    tables.map_guest(LINEAR, page, true);
    tables.map_guest(LINEAR, other, true);
    tables.revoke_guest_writes_to(page);
    assert!(tables.walk(LINEAR).unwrap().1.write);
    tables.revoke_guest_writes_to(other);
    assert!(!tables.walk(LINEAR).unwrap().1.write);
}

#[test]
fn the_list_of_writable_pages_stays_short_and_complete() {
    let mut tables = tables();
    tables.map_guest(LINEAR + PAGE_BYTES, 0x2_0000_1000, true);
    for _ in 0..4 * WRITABLE_LIMIT {
        tables.map_guest(LINEAR, 0x2_0000_0000, true);
        tables.unmap_guest(LINEAR, PAGE_SHIFT);
    }
    assert!(tables.writable.len() <= WRITABLE_LIMIT);
    tables.revoke_guest_writes();
    assert!(!tables.walk(LINEAR + PAGE_BYTES).unwrap().1.write);
}
