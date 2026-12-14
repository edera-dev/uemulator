//! The web page's guest 3D renderer (`docs/plans/25-gpu-3d.md`, route A): `uemulator-virgl`'s
//! `Renderer` compiled to its own WebAssembly module, which the render worker (`www/render.js`)
//! instantiates next to its WebGL2 context. The emulator's module (`uemulator-web`, `gpu.rs`)
//! encodes the device's commands as records into a `SharedArrayBuffer` ring; the render worker
//! copies whole records into this module (`ur_input`, `ur_handle_records`), which decodes them
//! (`records`) and drives the renderer; fences, readbacks and display events come back as
//! records too (`ur_take_completions`, `ur_take_display_events`), which the worker copies into
//! the completion ring or acts on.
//!
//! GL is one JavaScript import per `Gl` method (`gl_*` in the `gl` import module, `js_gl.rs`),
//! which `www/gl.js` implements over WebGL2 with tables from `u32` names to WebGL objects.
//! Under Node (`hack/wasm/boot.mjs --gpu`) the same module runs over `gl.js`'s null context.
//!
//! A module of its own, not part of `uemulator-web`'s: that one runs in the emulator's worker,
//! which never yields, and module memory is not shared between workers.
//!
//! `records` is plain Rust and builds (and is tested) everywhere; the C ABI and the imports only
//! on wasm32.

pub mod records;

#[cfg(target_arch = "wasm32")]
mod abi;
#[cfg(target_arch = "wasm32")]
mod js_gl;
