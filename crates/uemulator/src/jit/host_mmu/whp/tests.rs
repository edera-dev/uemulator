//! The platform against a fake `WinHvPlatform.dll` that records what it is told and hands out
//! exits. It shows that the calls are right by what the interface's headers say, not that a
//! hypervisor agrees.

use super::super::Platform as _;
use super::api::Api;
use super::*;
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;

const FAILED: HRESULT = 0x8007_0057_u32 as i32;

/// What a partition's handle points to. `platform` frees it with the partition.
#[derive(Default)]
struct Fake {
    exits: VecDeque<arch::ExitContext>,
    properties: Vec<(i32, Vec<u8>)>,
    set_up: bool,
    registers: Vec<(u32, [u64; 2])>,
    /// Registers of each call that set some.
    register_calls: Vec<usize>,
    mapped: Vec<(u64, u64, u64, i32)>,
    advised: Vec<(u64, u64, i32)>,
}

unsafe fn fake<'a>(partition: PartitionHandle) -> &'a mut Fake {
    unsafe { &mut *(partition as *mut Fake) }
}

unsafe extern "system" fn get_capability(
    code: i32,
    buffer: *mut c_void,
    _length: u32,
    _written: *mut u32,
) -> HRESULT {
    if code != 0 {
        return FAILED;
    }
    unsafe { buffer.cast::<u32>().write(1) };
    0
}

unsafe extern "system" fn no_hypervisor(
    _code: i32,
    buffer: *mut c_void,
    _length: u32,
    _written: *mut u32,
) -> HRESULT {
    unsafe { buffer.cast::<u32>().write(0) };
    0
}

unsafe extern "system" fn create_partition(partition: *mut PartitionHandle) -> HRESULT {
    unsafe { partition.write(Box::into_raw(Box::<Fake>::default()) as PartitionHandle) };
    0
}

unsafe extern "system" fn set_up_partition(partition: PartitionHandle) -> HRESULT {
    unsafe { fake(partition) }.set_up = true;
    0
}

unsafe extern "system" fn delete_partition(partition: PartitionHandle) -> HRESULT {
    drop(unsafe { Box::from_raw(partition as *mut Fake) });
    0
}

unsafe extern "system" fn get_partition_property(
    _partition: PartitionHandle,
    _code: i32,
    _buffer: *mut c_void,
    _length: u32,
    _written: *mut u32,
) -> HRESULT {
    FAILED
}

unsafe extern "system" fn set_partition_property(
    partition: PartitionHandle,
    code: i32,
    buffer: *const c_void,
    length: u32,
) -> HRESULT {
    let value = unsafe { core::slice::from_raw_parts(buffer.cast::<u8>(), length as usize) };
    let fake = unsafe { fake(partition) };
    assert!(!fake.set_up, "properties come before WHvSetupPartition");
    fake.properties.push((code, value.to_vec()));
    0
}

unsafe extern "system" fn map_range(
    partition: PartitionHandle,
    host: *const c_void,
    physical: u64,
    length: u64,
    flags: i32,
) -> HRESULT {
    let range = (host as u64, physical, length, flags);
    unsafe { fake(partition) }.mapped.push(range);
    0
}

unsafe extern "system" fn unmap_range(
    partition: PartitionHandle,
    physical: u64,
    length: u64,
) -> HRESULT {
    let mapped = &mut unsafe { fake(partition) }.mapped;
    let before = mapped.len();
    mapped.retain(|range| (range.1, range.2) != (physical, length));
    if mapped.len() == before { FAILED } else { 0 }
}

unsafe extern "system" fn advise_range(
    partition: PartitionHandle,
    ranges: *const c_void,
    count: u32,
    advice: i32,
    buffer: *const c_void,
    length: u32,
) -> HRESULT {
    assert_eq!((count, advice, length), (1, ADVISE_POPULATE, 8));
    let (range, populate) =
        unsafe { (&*ranges.cast::<MemoryRange>(), &*buffer.cast::<Populate>()) };
    let advised = (range.physical, range.length, populate.access);
    unsafe { fake(partition) }.advised.push(advised);
    0
}

unsafe extern "system" fn create_processor(
    partition: PartitionHandle,
    _index: u32,
    _flags: u32,
) -> HRESULT {
    assert!(unsafe { fake(partition) }.set_up);
    0
}

unsafe extern "system" fn delete_processor(_partition: PartitionHandle, _index: u32) -> HRESULT {
    0
}

unsafe extern "system" fn run_processor(
    partition: PartitionHandle,
    _index: u32,
    context: *mut c_void,
    length: u32,
) -> HRESULT {
    assert_eq!(length as usize, size_of::<arch::ExitContext>());
    match unsafe { fake(partition) }.exits.pop_front() {
        Some(exit) => {
            unsafe { context.cast::<arch::ExitContext>().write(exit) };
            0
        }
        None => FAILED,
    }
}

unsafe extern "system" fn set_registers(
    partition: PartitionHandle,
    _index: u32,
    names: *const u32,
    count: u32,
    values: *const c_void,
) -> HRESULT {
    assert!(values.cast::<RegisterValue>().is_aligned());
    let count = count as usize;
    let (names, values) = unsafe {
        (
            core::slice::from_raw_parts(names, count),
            core::slice::from_raw_parts(values.cast::<[u64; 2]>(), count),
        )
    };
    let fake = unsafe { fake(partition) };
    fake.registers
        .extend(names.iter().copied().zip(values.iter().copied()));
    fake.register_calls.push(count);
    0
}

const FAKE: Api = Api {
    get_capability,
    create_partition,
    set_up_partition,
    delete_partition,
    get_partition_property,
    set_partition_property,
    map_range,
    unmap_range,
    advise_range: Some(advise_range),
    create_processor,
    delete_processor,
    run_processor,
    set_registers,
};

const START: u64 = 0xffff_9000_0000_0000;

#[cfg(target_arch = "x86_64")]
mod machine {
    use super::*;

    pub fn state() -> VcpuState {
        VcpuState {
            rip: START,
            rsp: START + 0x1000,
            rflags: 2,
            cr0: 0x8005_0033,
            cr3: 0x3000,
            cr4: 0x4_0620,
            efer: 0xd00,
            xcr0: 7,
            gs_base: START + 0x2000,
            gdt_base: START + 0x3000,
            gdt_limit: 0x27,
            idt_base: START + 0x4000,
            idt_limit: 0xfff,
            tss_base: START + 0x5000,
            tss_limit: 0x67,
            code_selector: 0x08,
            data_selector: 0x10,
            task_selector: 0x18,
        }
    }

    pub const DOORBELL_LENGTH: u64 = 2;

    pub fn doorbell(pc: u64) -> arch::ExitContext {
        let mut context = arch::ExitContext::new();
        context.reason = 2;
        context.instruction_length_and_cr8 = DOORBELL_LENGTH as u8;
        context.rip = pc;
        context.access = 1 | 1 << 1;
        context.place = crate::jit::host_mmu::monitor::DOORBELL_PORT.into();
        context
    }

    pub fn canceled() -> arch::ExitContext {
        let mut context = arch::ExitContext::new();
        context.reason = 0x2001;
        context
    }

    pub fn memory(physical: u64, write: bool) -> arch::ExitContext {
        let mut context = arch::ExitContext::new();
        context.reason = 1;
        context.access = write.into();
        context.place = physical;
        context
    }
}

#[cfg(target_arch = "aarch64")]
mod machine {
    use super::*;

    pub fn state() -> VcpuState {
        VcpuState {
            pc: START,
            sp_el1: START + 0x1000,
            pstate: 0x3c5,
            sctlr_el1: 0x30d0_198d,
            tcr_el1: 0x5_b510_3510,
            ttbr0_el1: 0x3000_3000,
            ttbr1_el1: 0x3000_4000,
            mair_el1: 0xff,
            vbar_el1: START + 0x2000,
            cpacr_el1: 3 << 20,
            tpidr_el1: START + 0x3000,
        }
    }

    pub const DOORBELL_LENGTH: u64 = 4;

    pub fn doorbell(pc: u64) -> arch::ExitContext {
        let crate::jit::host_mmu::monitor::Doorbell::Store(physical) = a64::DOORBELL else {
            panic!("WHP does not hand over hvc");
        };
        let mut context = memory(physical, true);
        context.pc = pc;
        context
    }

    pub fn canceled() -> arch::ExitContext {
        let mut context = arch::ExitContext::new();
        context.reason = 0xffff_ffff;
        context
    }

    pub fn memory(physical: u64, write: bool) -> arch::ExitContext {
        let mut context = arch::ExitContext::new();
        context.reason = 0x8000_0000;
        context.physical = physical;
        context.syndrome = 0x24 << 26 | 1 << 25 | u64::from(write) << 6;
        context
    }
}

use machine::{DOORBELL_LENGTH, canceled, doorbell, memory, state};

fn platform(exits: Vec<arch::ExitContext>) -> Platform {
    let mut platform = Platform::with_api(FAKE, &state()).expect("the fake refuses nothing");
    let fake = told(&mut platform);
    fake.exits = exits.into();
    fake.register_calls.clear();
    platform
}

fn told(platform: &mut Platform) -> &mut Fake {
    // SAFETY: the handle is a leaked `Fake`'s address, which nothing else uses until the next call
    // of the platform.
    unsafe { fake(platform.partition.handle) }
}

/// Two pages of memory and the region for them.
fn region(memory: &mut [u8], physical: u64, writable: bool) -> Region {
    let host = (memory.as_mut_ptr() as u64).next_multiple_of(PAGE_SIZE);
    Region {
        host,
        length: 2 * PAGE_SIZE,
        physical,
        writable,
        executable: false,
    }
}

const PHYSICAL: u64 = 0x1_0000_0000;

fn memory_of_region() -> Vec<u8> {
    vec![0x5a; 3 * PAGE_SIZE as usize]
}

#[test]
fn a_new_processor_starts_in_the_given_state() {
    let mut platform = Platform::with_api(FAKE, &state()).expect("the fake refuses nothing");
    let fake = told(&mut platform);
    assert!(fake.set_up);
    assert_eq!(fake.properties[0], (0x1fff, vec![1, 0, 0, 0]));
    let program_counter = fake
        .registers
        .iter()
        .find(|register| register.0 == arch::PROGRAM_COUNTER);
    assert_eq!(program_counter.map(|register| register.1), Some([START, 0]));
    // All that must be there in one call.
    assert_eq!(
        fake.register_calls[0],
        arch::initial_registers(&state()).len()
    );
}

#[test]
fn a_run_ends_at_the_doorbell_and_goes_on_after_it() {
    let pc = START + 0x40;
    let mut platform = platform(vec![doorbell(pc), canceled(), canceled(), doorbell(START)]);
    for pc in [pc, START] {
        assert_eq!(platform.run(), Ok(()));
        let last = told(&mut platform).registers.last().copied();
        assert_eq!(
            last,
            Some((arch::PROGRAM_COUNTER, [pc + DOORBELL_LENGTH, 0]))
        );
    }
    assert_eq!(told(&mut platform).register_calls, [1, 1]);
}

#[test]
fn a_failed_run_and_an_unexpected_exit_are_errors() {
    let mut platform = platform(vec![arch::ExitContext::new()]);
    let error = platform.run().expect_err("exit reason 0");
    assert!(error.contains("exit reason 0x0 at pc 0x0"), "{error}");
    let error = platform.run().expect_err("no more exits");
    assert!(error.contains("invalid argument (0x80070057)"), "{error}");
}

#[test]
fn regions_are_mapped_with_their_rights() {
    let mut platform = platform(Vec::new());
    let mut backing = memory_of_region();
    let read_only = region(&mut backing, PHYSICAL, false);
    let code = Region {
        physical: 2 * PHYSICAL,
        writable: true,
        executable: true,
        ..read_only
    };
    platform.map(&read_only).unwrap();
    platform.map(&code).unwrap();
    let length = 2 * PAGE_SIZE;
    assert_eq!(
        told(&mut platform).mapped,
        [
            (read_only.host, PHYSICAL, length, 1),
            (code.host, 2 * PHYSICAL, length, 7)
        ]
    );
    platform.unmap(&read_only).unwrap();
    assert_eq!(told(&mut platform).mapped.len(), 1);
    assert!(platform.unmap(&read_only).is_err());
}

#[test]
fn a_page_that_is_not_present_yet_is_provided() {
    let second_page = PHYSICAL + PAGE_SIZE;
    let mut platform = platform(vec![
        memory(second_page + 0x123, true),
        memory(second_page, false),
        doorbell(START),
    ]);
    let mut backing = memory_of_region();
    platform.map(&region(&mut backing, PHYSICAL, true)).unwrap();
    assert_eq!(platform.run(), Ok(()));
    assert_eq!(
        told(&mut platform).advised,
        [
            (second_page, PAGE_SIZE, ACCESS_WRITE),
            (second_page, PAGE_SIZE, ACCESS_READ)
        ]
    );
    assert!(backing.iter().all(|byte| *byte == 0x5a));
}

#[test]
fn accesses_the_regions_do_not_allow_are_errors() {
    let end = PHYSICAL + 2 * PAGE_SIZE;
    let mut platform = platform(vec![
        memory(PHYSICAL - 1, false),
        memory(end, false),
        memory(PHYSICAL, true),
    ]);
    let mut backing = memory_of_region();
    platform
        .map(&region(&mut backing, PHYSICAL, false))
        .unwrap();
    for _ in 0..3 {
        let error = platform.run().expect_err("not mapped for it");
        assert!(error.contains("not mapped for it"), "{error}");
    }
    assert!(told(&mut platform).advised.is_empty());
}

#[test]
fn a_page_that_never_becomes_present_is_an_error() {
    let exits = vec![memory(PHYSICAL, true); PROVIDE_ATTEMPTS as usize + 1];
    let mut platform = platform(exits);
    let mut backing = memory_of_region();
    platform.map(&region(&mut backing, PHYSICAL, true)).unwrap();
    let error = platform.run().expect_err("never present");
    assert!(error.contains("does not become present"), "{error}");
}

#[test]
fn a_hypervisor_that_does_not_run_is_unavailable() {
    assert!(FAKE.require_hypervisor().is_ok());
    let api = Api {
        get_capability: no_hypervisor,
        ..FAKE
    };
    let text = api.require_hypervisor().expect_err("not running").0;
    assert!(text.contains("Windows Hypervisor Platform"), "{text}");
    assert!(text.contains("restart"), "{text}");
}

/// On Windows without the feature (and under Wine) the DLL is not there. Where it is, this only
/// shows that every function was found.
#[cfg(windows)]
#[test]
fn a_missing_library_is_unavailable_and_says_what_to_do() {
    if let Err(Unavailable(text)) = Api::load() {
        assert!(text.contains("Windows Hypervisor Platform"), "{text}");
        assert!(text.contains("restart"), "{text}");
    }
}
