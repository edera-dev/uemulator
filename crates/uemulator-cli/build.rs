//! Builds the UEFI firmware the CLI embeds (`src/firmware.rs`).

include!("../uemulator-firmware/embed.rs");

fn main() {
    build_embedded_firmware();
}
