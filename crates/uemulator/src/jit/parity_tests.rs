//! The parity census: which instruction forms each backend lowers inline and which it sends to
//! the interpreter, counted over the hardware corpus (`cpu/hwcorpus/`), one test per category.
//! Each backend can only run on its own host, so every test writes its count to a file under a
//! directory per backend and `hack/jit/parity.py` lines the backends up
//! (`docs/plans/48-jit-lowering-layer.md`). The tests run only when asked (`hack/jit/parity.sh`):
//! together they walk every case a second time, one interpreter step at a time.

use std::fmt::Write as _;

use crate::cpu::decode::histogram_label;
use crate::cpu::hwcorpus::{CORPORA, Census, Corpus};

/// The directory the census goes into, as `<backend>/<category>.tsv`; without it the counts go
/// to the test's output.
const OUTPUT_VARIABLE: &str = "UEMULATOR_JIT_PARITY";

fn census_of(category: &str) {
    let corpus: &Corpus = CORPORA
        .iter()
        .find(|corpus| corpus.category() == category)
        .unwrap_or_else(|| panic!("no corpus category {category}"));
    let mut census = Census::default();
    super::code_digest::start();
    corpus.take_census(&mut census);
    let (code_bytes, code_hash) = super::code_digest::take();
    if census.executed.is_empty() {
        // No JIT on this host.
        return;
    }
    let backend = std::env::consts::ARCH;
    let mut report = String::new();
    // The x86-64 backend's vector lowerings depend on what the host offers; say what they had.
    let host_vector = std::env::var("UEMULATOR_TEST_HOST_VECTOR").unwrap_or("all".into());
    let _ = writeln!(report, "# backend {backend} host-vector {host_vector}");
    // What the translations emitted: the same before and after a change that should not
    // touch generated code (`hack/jit/parity.py --code`).
    let _ = writeln!(report, "# code {code_bytes} bytes, hash {code_hash:016x}");
    let _ = writeln!(report, "# form\texecuted\tinterpreted\texample");
    for (key, executed) in &census.executed {
        let interpreted = census.interpreted.get(key).copied().unwrap_or(0);
        let _ = writeln!(
            report,
            "{}\t{executed}\t{interpreted}\t{}",
            histogram_label(*key),
            census.example[key]
        );
    }
    // A form the JIT sent to the interpreter that the interpreter never stepped onto would mean
    // the two runs went different ways; listed so that it shows.
    for (key, interpreted) in &census.interpreted {
        if !census.executed.contains_key(key) {
            let _ = writeln!(report, "{}\t0\t{interpreted}\t-", histogram_label(*key));
        }
    }
    match std::env::var(OUTPUT_VARIABLE) {
        Ok(directory) => {
            let directory = format!("{directory}/{backend}");
            std::fs::create_dir_all(&directory).unwrap();
            let path = format!("{directory}/{category}.tsv");
            std::fs::write(&path, report).unwrap_or_else(|error| panic!("{path}: {error}"));
        }
        Err(_) => print!("{report}"),
    }
}

macro_rules! census {
    ($($category:ident),* $(,)?) => {
        $(
            #[test]
            #[ignore = "slow; hack/jit/parity.sh runs it on each backend"]
            fn $category() {
                census_of(stringify!($category));
            }
        )*

        /// Every category has a census test.
        #[test]
        fn every_category_is_counted() {
            let counted = [$(stringify!($category)),*];
            for corpus in CORPORA {
                assert!(counted.contains(&corpus.category()), "{}", corpus.category());
            }
        }
    };
}

census!(
    addressing,
    alu,
    approx_forms,
    avx,
    avx512,
    bits,
    bmi,
    code16,
    compiled32,
    compiled64,
    crypto,
    faults,
    float_sequences,
    flow,
    lanes,
    mmx,
    moves,
    muldiv,
    programs,
    programs32,
    segments,
    sequences,
    sequences_x87,
    shifts,
    smc,
    sse_fp,
    sse_int,
    state,
    stepping,
    strings,
    sweep32,
    sweep64,
    sweep_evex,
    sweep_evex32,
    sweep_vex,
    sweep_vex32,
    system,
    undefined,
    undefined_state,
    x87,
);
