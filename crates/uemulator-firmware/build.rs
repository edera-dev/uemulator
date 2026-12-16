//! Links the firmware as a flat image at its load address (`link.ld`). Host builds, which only
//! run the unit tests, link normally.

fn main() {
    println!("cargo:rerun-if-changed=link.ld");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("none") {
        let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        println!("cargo:rustc-link-arg-bins=-T{dir}/link.ld");
        // An ELF with symbols, for objdump, when debugging the firmware itself.
        println!("cargo:rerun-if-env-changed=UEMULATOR_FIRMWARE_ELF");
        if std::env::var_os("UEMULATOR_FIRMWARE_ELF").is_none() {
            println!("cargo:rustc-link-arg-bins=--oformat=binary");
        }
        // Position independent, with the relocations kept in the image (`link.ld`) and also
        // applied for the link address, where the library loads it: `SetVirtualAddressMap`
        // applies them again for the address the OS moves the image to (`relocate.rs`).
        println!("cargo:rustc-link-arg-bins=-pie");
        println!("cargo:rustc-link-arg-bins=--apply-dynamic-relocs");
        println!("cargo:rustc-link-arg-bins=--no-dynamic-linker");
        // A relocation in .text (mapped read-only) is a link error: tables of addresses go in data.
        println!("cargo:rustc-link-arg-bins=-ztext");
    }
}
