//! Looking for bugs with more cases than the repository keeps. `hack/hwcorpus/hunt.py` records
//! files of generated cases under `target/hwcorpus/hunt` and runs these ignored tests on them:
//!
//! ```text
//! python3 hack/hwcorpus/hunt.py sweep64 --seed 7 --repeats 20
//! ```

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Corpus, parse};

/// The corpus file to replay.
pub(super) const FILE_VARIABLE: &str = "UEMULATOR_HWCORPUS_HUNT";
/// How many cases of one name to print in full.
const SHOWN_VARIABLE: &str = "UEMULATOR_HWCORPUS_SHOWN";

/// Replays every case of a file and prints the failures by case name (one instruction form
/// each), with an example.
#[test]
#[ignore = "hunting: hack/hwcorpus/hunt.py runs it on freshly recorded cases"]
fn replay_file() {
    let Ok(path) = std::env::var(FILE_VARIABLE) else {
        panic!("set {FILE_VARIABLE} to a file hack/hwcorpus/hunt.py wrote");
    };
    let shown: usize = std::env::var(SHOWN_VARIABLE).map_or(1, |n| n.parse().unwrap());
    let bytes: &'static [u8] = std::fs::read(path).unwrap().leak();
    let corpus = Corpus::new("hunt", bytes);
    let cases = parse(bytes).cases.len();
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(BTreeMap::<String, Vec<String>>::new());
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= cases {
                        return;
                    }
                    let report = std::panic::catch_unwind(|| corpus.failure(index))
                        .unwrap_or_else(|_| Some(format!("case {index} panicked")));
                    if let Some(report) = report {
                        let name = corpus.parsed().cases[index].name.to_string();
                        failures
                            .lock()
                            .unwrap()
                            .entry(name)
                            .or_default()
                            .push(report);
                    }
                }
            });
        }
    });
    let failures = failures.into_inner().unwrap();
    for (name, reports) in &failures {
        println!("FAIL {name}: {} cases", reports.len());
        for report in reports.iter().take(shown) {
            println!("{report}");
        }
    }
    let failed: usize = failures.values().map(Vec::len).sum();
    println!("{cases} cases, {failed} failed in {} forms", failures.len());
}
