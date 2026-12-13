//! The host side of virgl, the protocol Mesa's virgl driver speaks through virtio-gpu
//! (`docs/plans/25-gpu-3d.md`). The library's device only checks and forwards; what the guest's
//! command streams mean is decided here, outside it: the capsets (`caps`), the stream decoder
//! (`decode`), the TGSI to GLSL translator (`tgsi`) and the renderer that runs it all on a GLES
//! 3.0 / WebGL2 host through the `gl::Gl` trait (`renderer`). `no_std` with no dependencies, so
//! the web page's module and the CLI can both link it.
#![no_std]

extern crate alloc;

pub mod caps;
pub mod decode;
pub mod formats;
pub mod gl;
pub mod protocol;
pub mod renderer;
pub mod tgsi;
