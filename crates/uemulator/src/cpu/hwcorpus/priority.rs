//! Which fault wins when more than one thing is wrong with an instruction, and what it had done by
//! then: `hack/hwcorpus/priority.py` ran every form with its operands at every bad address, under
//! every combination of RFLAGS.AC and TF. The file has the format of the footprints.

use super::footprint::{File, Positions};

static PRIORITIES: File = File::new(include_bytes!("data/priority.bin"));

#[test]
fn accesses() {
    PRIORITIES.check("accesses", Positions::Every);
}

#[test]
fn undefined() {
    PRIORITIES.check("undefined", Positions::Every);
}

#[test]
fn pairs() {
    PRIORITIES.check("pairs", Positions::Every);
}

#[test]
fn floating_point() {
    PRIORITIES.check("floating_point", Positions::Every);
}

#[test]
fn x87_pending() {
    PRIORITIES.check("x87_pending", Positions::Every);
}
