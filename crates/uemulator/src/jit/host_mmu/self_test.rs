//! What `HostMmu::new` tries before any guest code depends on it: that the VM translates,
//! protects, faults, recovers, calls out and forgets translations as the design needs. A
//! hypervisor that fails one is not used.

use super::{
    Fault, GUEST_LINEAR_LIMIT, HostMmu, Memory, PAGE_BYTES, Platform, Probes, Region, Ring, Space,
    Unavailable, biased, placed, platform, rounded_out,
};

const FIRST: u64 = 0x1111_2222_3333_4444;
const SECOND: u64 = 0x5555_6666_7777_8888;
/// Any user address: the guest's half has nothing yet.
const LINEAR: u64 = 0x7fff_1234_5000;

extern "C" fn add_to(first: u64, second: u64) -> u64 {
    first.wrapping_mul(3).wrapping_add(second)
}

/// Calls the VM's `function` (biased). `mapped` maps the page of a fault and lets it go on, or
/// says that it cannot; then the probe goes on at `Probes::recovery`.
fn call(
    mmu: &mut HostMmu,
    probes: &Probes,
    function: u64,
    arguments: [u64; 4],
    mapped: &mut dyn FnMut(&mut HostMmu, &Fault) -> bool,
) -> Result<u64, String> {
    /// No probe has more than one access and one call.
    const MOST_RINGS: usize = 8;
    mmu.enter(function, arguments);
    for _ in 0..MOST_RINGS {
        match mmu.next_ring()? {
            Ring::Idle(result) => return Ok(result),
            Ring::Call(call) => {
                if call.function != add_to as *const () as u64 {
                    return Err(format!("called {:#x}", call.function));
                }
                // SAFETY: it is `add_to`, which is safe.
                let result = unsafe { call.call() };
                mmu.finish_call(result);
            }
            Ring::Fault(fault) => {
                if !fault.is_access || fault.pc != function {
                    return Err(mmu.describe());
                }
                let recovery = (!mapped(mmu, &fault)).then_some(probes.recovery);
                mmu.finish_fault(&fault, recovery);
            }
        }
    }
    Err(format!("does not get on: {}", mmu.describe()))
}

pub(super) fn run(mmu: &mut HostMmu, probes: &Probes) -> Result<(), Unavailable> {
    let memory = Memory::new(2 * PAGE_BYTES as usize);
    let piece = Region {
        host: memory.base() as u64,
        length: 2 * PAGE_BYTES,
        physical: 0,
        writable: true,
        executable: false,
    };
    let region = rounded_out(&[piece], platform::Platform::MAP_GRANULE)[0];
    let region = placed(mmu.space(), region)?;
    mmu.platform().map(&region)?;
    let result = checks(mmu, probes, &memory, region.physical)
        .map_err(|why| Unavailable(format!("the VM fails its self-test: {why}")));
    mmu.tables.clear_guest();
    mmu.platform().unmap(&region)?;
    mmu.space().release(region.physical, region.length);
    result
}

fn checks(
    mmu: &mut HostMmu,
    probes: &Probes,
    memory: &Memory,
    physical: u64,
) -> Result<(), String> {
    let first = memory.base().cast::<u64>();
    // SAFETY: within `memory`, two pages that only this thread and the VM it runs use.
    let second = unsafe { first.byte_add(PAGE_BYTES as usize) };
    let expect = |what: &str, got: Result<u64, String>, expected: u64| match got {
        Ok(got) if got == expected => Ok(()),
        Ok(got) => Err(format!("{what}: {got:#x} instead of {expected:#x}")),
        Err(why) => Err(format!("{what}: {why}")),
    };
    let arguments = |first, second| [first, second, 0, 0];
    let never = &mut |_: &mut HostMmu, _: &Fault| false;
    // SAFETY: as for `second`, here and below.
    unsafe {
        first.write_volatile(FIRST);
        second.write_volatile(SECOND);
    }

    let mut faults = Vec::new();
    let map_first = &mut |mmu: &mut HostMmu, fault: &Fault| {
        faults.push(*fault);
        mmu.tables.map_guest(LINEAR, physical, false);
        true
    };
    let got = call(mmu, probes, probes.load, arguments(LINEAR, 0), map_first);
    expect("a load from a page mapped on its fault", got, FIRST)?;
    let expected = Fault {
        pc: probes.load,
        address: Some(LINEAR),
        write: false,
        is_access: true,
    };
    if faults != [expected] {
        return Err(format!("the load's faults: {faults:x?}"));
    }

    let mut faults = Vec::new();
    let refuse = &mut |_: &mut HostMmu, fault: &Fault| {
        faults.push(*fault);
        false
    };
    let got = call(mmu, probes, probes.store, arguments(LINEAR, SECOND), refuse);
    expect("a store to a read-only page", got, Probes::RECOVERED)?;
    let expected = Fault {
        pc: probes.store,
        address: Some(LINEAR),
        write: true,
        is_access: true,
    };
    if faults != [expected] || unsafe { first.read_volatile() } != FIRST {
        return Err(format!("the read-only store's faults: {faults:x?}"));
    }

    let widen = &mut |mmu: &mut HostMmu, _: &Fault| {
        mmu.tables.map_guest(LINEAR, physical, true);
        true
    };
    let got = call(mmu, probes, probes.store, arguments(LINEAR, SECOND), widen);
    expect("a store to a page made writable", got, Probes::DONE)?;
    if unsafe { first.read_volatile() } != SECOND {
        return Err("a store did not reach memory".into());
    }

    mmu.tables.revoke_guest_writes();
    let got = call(mmu, probes, probes.store, arguments(LINEAR, FIRST), never);
    expect("a store to a page made read-only", got, Probes::RECOVERED)?;

    unsafe { first.write_volatile(FIRST) };
    mmu.tables.map_guest(LINEAR, physical + PAGE_BYTES, false);
    let got = call(mmu, probes, probes.load, arguments(LINEAR, 0), never);
    expect("a load from a page mapped elsewhere", got, SECOND)?;
    mmu.tables.clear_guest();
    let got = call(mmu, probes, probes.load, arguments(LINEAR, 0), never);
    expect("a load from an unmapped page", got, Probes::RECOVERED)?;

    // Between the halves: not canonical on x86-64, in neither table's range on arm64.
    const BETWEEN: u64 = 1 << 62 | GUEST_LINEAR_LIMIT;
    let got = call(mmu, probes, probes.load, arguments(BETWEEN, 0), never);
    expect("a load between the halves", got, Probes::RECOVERED)?;
    // The biased half has only what `map_region` was given, and not this.
    let other = biased(memory.base() as u64);
    let got = call(mmu, probes, probes.load, arguments(other, 0), never);
    expect("a load of other host memory", got, Probes::RECOVERED)?;

    let function = add_to as *const () as u64;
    let got = call(mmu, probes, probes.call, [function, 5, 7, 0], never);
    expect("a call", got, add_to(5, 7))?;
    let got = call(mmu, probes, probes.vectors, [0; 4], never);
    expect("vector instructions", got, Probes::DONE)
}
