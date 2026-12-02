//! Builds the x86 UEFI firmware the application embeds (`src/firmware.rs`) for `firmware=uefi`,
//! the same image the CLI boots disks through. Only for the UEFI targets: the host build of this
//! crate is its tests, which do not boot anything.

include!("../uemulator-firmware/embed.rs");

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("uefi") {
        build_embedded_firmware();
    }
}
