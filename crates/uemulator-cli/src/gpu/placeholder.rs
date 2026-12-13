//! A stand-in for the virgl renderer until `uemulator-virgl`'s lands, M0's web renderer in Rust:
//! it keeps a texture per 2D colour resource and draws only `CLEAR`s into whichever one the
//! framebuffer state names, skipping everything else in the stream. Every fence completes once
//! the commands before it are handed to GL, and readbacks answer with zeros of the right length,
//! so a guest never waits on it; programs that draw more than clears show only their clears.

use std::collections::HashMap;

use glow::HasContext;
use uemulator::{GpuCommand, GpuLink, GpuResource};
use uemulator_virgl::decode::{Command, Decoder, Object};
use uemulator_virgl::formats;

use super::present::ScanoutTexture;

/// `PIPE_TEXTURE_2D` and `PIPE_TEXTURE_RECT`, the targets a scanout can be.
const PIPE_TEXTURE_2D: u32 = 2;
const PIPE_TEXTURE_RECT: u32 = 4;
/// `PIPE_CLEAR_COLOR0`: bits 0 and 1 are depth and stencil.
const PIPE_CLEAR_COLOR0: u32 = 1 << 2;
const VIRTIO_GPU_RESOURCE_FLAG_Y_0_TOP: u32 = 1 << 0;

/// The formats kept as RGBA8: the 32-bit colour ones a scanout uses.
const COLOR_FORMATS: [u32; 5] = [
    formats::B8G8R8A8_UNORM,
    formats::B8G8R8X8_UNORM,
    formats::R8G8B8A8_UNORM,
    formats::R8G8B8X8_UNORM,
    formats::X8R8G8B8_UNORM,
];

struct Resource {
    texture: glow::NativeTexture,
    description: GpuResource,
}

#[derive(Default)]
struct Context {
    /// Surface handle to the resource it views. One table for all sub-contexts, which only
    /// matters to a guest that reuses handles across them.
    surfaces: HashMap<u32, u32>,
    /// The resource of colour buffer 0, if any.
    target: Option<u32>,
}

pub(super) struct Placeholder {
    resources: HashMap<u32, Resource>,
    contexts: HashMap<u32, Context>,
    framebuffer: glow::NativeFramebuffer,
    max_texture_size: u32,
}

impl Placeholder {
    pub fn new(gl: &glow::Context, max_texture_size: u32) -> Result<Placeholder, String> {
        Ok(Placeholder {
            resources: HashMap::new(),
            contexts: HashMap::new(),
            // Safety: the context is current on this thread.
            framebuffer: unsafe { gl.create_framebuffer()? },
            max_texture_size,
        })
    }

    pub fn execute(&mut self, gl: &glow::Context, command: GpuCommand, link: &GpuLink) {
        match command {
            GpuCommand::Reset => {
                for (_, resource) in self.resources.drain() {
                    unsafe { gl.delete_texture(resource.texture) };
                }
                self.contexts.clear();
            }
            GpuCommand::CreateContext { context, .. } => {
                self.contexts.insert(context, Context::default());
            }
            GpuCommand::DestroyContext { context } => {
                self.contexts.remove(&context);
            }
            GpuCommand::CreateResource(description) => self.create_resource(gl, description),
            GpuCommand::DestroyResource { resource } => {
                if let Some(resource) = self.resources.remove(&resource) {
                    unsafe { gl.delete_texture(resource.texture) };
                }
            }
            GpuCommand::Submit { context, commands } => self.submit(gl, context, &commands),
            GpuCommand::ReadResource { token, bytes, .. } => {
                // The device refuses transfers larger than its byte budget, far below usize.
                link.complete_read(token, vec![0; bytes as usize]);
            }
            GpuCommand::Fence { sequence } => link.complete_fence(sequence),
            _ => {}
        }
    }

    fn create_resource(&mut self, gl: &glow::Context, description: GpuResource) {
        let shown = matches!(description.target, PIPE_TEXTURE_2D | PIPE_TEXTURE_RECT)
            && COLOR_FORMATS.contains(&description.format)
            && (1..=self.max_texture_size).contains(&description.width)
            && (1..=self.max_texture_size).contains(&description.height);
        if !shown {
            return;
        }
        // Safety: the context is current; the size is within its limits.
        unsafe {
            let Ok(texture) = gl.create_texture() else {
                return;
            };
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                description.width as i32,
                description.height as i32,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(None),
            );
            gl.bind_texture(glow::TEXTURE_2D, None);
            if let Some(old) = self.resources.insert(
                description.id,
                Resource {
                    texture,
                    description,
                },
            ) {
                gl.delete_texture(old.texture);
            }
        }
    }

    fn submit(&mut self, gl: &glow::Context, context: u32, stream: &[u8]) {
        let Some(state) = self.contexts.get_mut(&context) else {
            return;
        };
        for command in Decoder::new(stream).flatten() {
            match command {
                Command::CreateObject {
                    handle,
                    object: Object::Surface(surface),
                } => {
                    state.surfaces.insert(handle, surface.resource);
                }
                Command::SetFramebufferState { color_surfaces, .. } => {
                    state.target = color_surfaces
                        .iter()
                        .next()
                        .and_then(|handle| state.surfaces.get(&handle).copied());
                }
                Command::Clear(clear) if clear.buffers & PIPE_CLEAR_COLOR0 != 0 => {
                    let Some(resource) = state.target.and_then(|id| self.resources.get(&id)) else {
                        continue;
                    };
                    let [red, green, blue, alpha] = clear.color.map(f32::from_bits);
                    // Safety: the context is current; the texture is alive.
                    unsafe {
                        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.framebuffer));
                        gl.framebuffer_texture_2d(
                            glow::DRAW_FRAMEBUFFER,
                            glow::COLOR_ATTACHMENT0,
                            glow::TEXTURE_2D,
                            Some(resource.texture),
                            0,
                        );
                        gl.clear_color(red, green, blue, alpha);
                        gl.clear(glow::COLOR_BUFFER_BIT);
                        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None);
                    }
                }
                _ => {}
            }
        }
    }

    /// The texture of `resource` for the presenter. The clear colour went in as RGBA whatever
    /// the format's channel order, so nothing is swapped.
    pub fn scanout_texture(&self, resource: u32) -> Option<ScanoutTexture> {
        let resource = self.resources.get(&resource)?;
        Some(ScanoutTexture {
            texture: resource.texture,
            width: resource.description.width,
            height: resource.description.height,
            y_0_top: resource.description.flags & VIRTIO_GPU_RESOURCE_FLAG_Y_0_TOP != 0,
            red_blue_swapped: false,
        })
    }

    /// Releases the GL objects; the context must still be current.
    pub fn destroy(self, gl: &glow::Context) {
        unsafe {
            for resource in self.resources.into_values() {
                gl.delete_texture(resource.texture);
            }
            gl.delete_framebuffer(self.framebuffer);
        }
    }
}
