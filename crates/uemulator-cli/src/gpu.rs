//! Guest 3D for the CLI (`--gpu`, M5 of `docs/plans/25-gpu-3d.md`): a render thread owns a
//! headless GL context (`context.rs`), drains the machine's `GpuLink`, completes its fences and
//! readbacks, and reads the 3D scanout back into the `DisplayHandle` (`present.rs`), so the
//! viewer shows it like any 2D frame.
//!
//! Order of events: the context is made first, because the capsets the guest probes are built
//! from its limits and must be in the `MachineConfig`. The thread then waits for the machine's
//! display, and renders until the host is dropped. A host without GL gets an error back from
//! `GpuHost::start`, and the caller builds the machine without a renderer (a 2D screen).
//!
//! The renderer itself is a placeholder for now (`placeholder.rs`): clears only.

mod context;
mod placeholder;
mod present;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;

use glow::HasContext;
use uemulator::{DisplayHandle, GpuCapset, GpuCommand, GpuLimits, GpuLink};
use uemulator_virgl::caps::{self, HostLimits};

use context::GlContext;
use placeholder::Placeholder;
use present::Presenter;

/// What the device holds one buffer resource and all 3D resources together to. GL has no
/// portable way to ask how much video memory there is; the web page uses the same numbers.
const MAX_BUFFER_BYTES: u32 = 256 << 20;
const MAX_RESOURCE_BYTES: u64 = 1 << 30;

/// The render thread, from its GL context to its last frame.
pub struct GpuHost {
    link: GpuLink,
    /// Sending the display starts rendering; dropping the sender unsent ends the thread.
    display: Option<mpsc::Sender<DisplayHandle>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    /// The startup line: the host's GL renderer and context.
    pub description: String,
}

impl GpuHost {
    /// Makes the GL context on a new thread and the link from its limits, or says why it could
    /// not.
    pub fn start() -> Result<GpuHost, String> {
        let (ready_sender, ready) = mpsc::channel();
        let (display, display_receiver) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = stop.clone();
        let thread = std::thread::Builder::new()
            .name("gpu".into())
            .spawn(move || {
                let context = match GlContext::create() {
                    Ok(context) => context,
                    Err(message) => {
                        let _ = ready_sender.send(Err(message));
                        return;
                    }
                };
                let limits = host_limits(&context.gl);
                // Safety: the context is current on this thread.
                let renderer = unsafe { context.gl.get_parameter_string(glow::RENDERER) };
                let link = link(&limits, &renderer);
                let description = format!(
                    "{renderer}, {} ({:?} shaders)",
                    context.kind, context.dialect
                );
                if ready_sender.send(Ok((link.clone(), description))).is_err() {
                    return;
                }
                let Ok(display) = display_receiver.recv() else {
                    return;
                };
                render(&context.gl, &link, display, &limits, &stopping);
            })
            .map_err(|error| format!("cannot start the render thread: {error}"))?;
        let (link, description) = match ready.recv() {
            Ok(Ok(ready)) => ready,
            Ok(Err(message)) => {
                let _ = thread.join();
                return Err(message);
            }
            Err(_) => {
                let _ = thread.join();
                return Err("the render thread ended before it had a context".into());
            }
        };
        let waker = thread.thread().clone();
        // Runs on the emulator's thread after the device queues commands; an unpark is a flag,
        // so one that lands before the render thread parks is not lost.
        link.on_commands(move || waker.unpark());
        Ok(GpuHost {
            link,
            display: Some(display),
            stop,
            thread: Some(thread),
            description,
        })
    }

    /// For `MachineConfig::gpu`.
    pub fn link(&self) -> GpuLink {
        self.link.clone()
    }

    /// Starts rendering, with the scanout shown on `display`.
    pub fn present_to(&mut self, display: DisplayHandle) {
        if let Some(sender) = self.display.take() {
            let _ = sender.send(display);
        }
    }
}

impl Drop for GpuHost {
    /// Ends the render thread and waits for it, so the context is gone when the run is.
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.display = None;
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

/// The capsets and the device's limits from the host's.
fn link(limits: &HostLimits, renderer: &str) -> GpuLink {
    let capsets = vec![
        GpuCapset {
            id: GpuCapset::VIRGL,
            max_version: caps::VIRGL_VERSION,
            data: caps::capset_v1(limits),
        },
        GpuCapset {
            id: GpuCapset::VIRGL2,
            max_version: caps::VIRGL2_VERSION,
            data: caps::capset_v2(limits, renderer),
        },
    ];
    GpuLink::new(
        capsets,
        GpuLimits {
            max_texture_size: limits.max_texture_size,
            max_texture_3d_size: limits.max_3d_texture_size,
            max_array_layers: limits.max_array_layers,
            max_buffer_bytes: MAX_BUFFER_BYTES,
            max_resource_bytes: MAX_RESOURCE_BYTES,
        },
    )
}

/// What the context reports. A limit a driver answers with 0 (an enum its profile lacks) takes
/// the GLES 3.0 minimum instead: the guest is told it is on a GLES host either way (`caps.rs`).
fn host_limits(gl: &glow::Context) -> HostLimits {
    let minimum = HostLimits::default();
    // Safety: the context is current on this thread.
    let query = |name: u32, fallback: u32| match unsafe { gl.get_parameter_i32(name) } {
        value if value > 0 => value as u32,
        _ => fallback,
    };
    let texel_offsets = unsafe {
        (
            gl.get_parameter_i32(glow::MIN_PROGRAM_TEXEL_OFFSET),
            gl.get_parameter_i32(glow::MAX_PROGRAM_TEXEL_OFFSET),
        )
    };
    let limits = HostLimits {
        max_texture_size: query(glow::MAX_TEXTURE_SIZE, minimum.max_texture_size),
        max_3d_texture_size: query(glow::MAX_3D_TEXTURE_SIZE, minimum.max_3d_texture_size),
        max_cube_map_size: query(glow::MAX_CUBE_MAP_TEXTURE_SIZE, minimum.max_cube_map_size),
        max_array_layers: query(glow::MAX_ARRAY_TEXTURE_LAYERS, minimum.max_array_layers),
        max_draw_buffers: query(glow::MAX_DRAW_BUFFERS, minimum.max_draw_buffers),
        max_samples: query(glow::MAX_SAMPLES, minimum.max_samples),
        max_vertex_attribs: query(glow::MAX_VERTEX_ATTRIBS, minimum.max_vertex_attribs),
        max_vertex_output_components: query(
            glow::MAX_VERTEX_OUTPUT_COMPONENTS,
            minimum.max_vertex_output_components,
        ),
        max_uniform_blocks: query(
            glow::MAX_FRAGMENT_UNIFORM_BLOCKS,
            minimum.max_uniform_blocks,
        ),
        max_uniform_block_size: query(glow::MAX_UNIFORM_BLOCK_SIZE, minimum.max_uniform_block_size),
        uniform_buffer_offset_alignment: query(
            glow::UNIFORM_BUFFER_OFFSET_ALIGNMENT,
            minimum.uniform_buffer_offset_alignment,
        ),
        max_texture_units: query(glow::MAX_TEXTURE_IMAGE_UNITS, minimum.max_texture_units),
        texel_offsets: if texel_offsets.0 < texel_offsets.1 {
            texel_offsets
        } else {
            minimum.texel_offsets
        },
    };
    // Safety: as above; drops the error a missing enum left, so it is not blamed on a later call.
    unsafe { while gl.get_error() != glow::NO_ERROR {} }
    limits
}

/// The render thread's loop: execute what the device queued, in order, then present. Sleeps
/// until the device queues more (`on_commands`) or a readback needs polling.
fn render(
    gl: &glow::Context,
    link: &GpuLink,
    display: DisplayHandle,
    limits: &HostLimits,
    stop: &AtomicBool,
) {
    let (mut renderer, mut presenter) = match (
        Placeholder::new(gl, limits.max_texture_size),
        Presenter::new(gl, display),
    ) {
        (Ok(renderer), Ok(presenter)) => (renderer, presenter),
        (Err(message), _) | (_, Err(message)) => {
            eprint!("\r\ngpu: {message}; the guest's 3D draws nothing\r\n");
            drain_without_gl(link, stop);
            return;
        }
    };
    while !stop.load(Ordering::Acquire) {
        for command in link.take_commands() {
            if matches!(
                command,
                GpuCommand::SetScanout { .. } | GpuCommand::Flush { .. }
            ) {
                presenter.mark_dirty();
            }
            renderer.execute(gl, command, link);
        }
        match presenter.poll(gl, |resource| renderer.scanout_texture(resource)) {
            Some(timeout) => std::thread::park_timeout(timeout),
            None => std::thread::park(),
        }
    }
    presenter.destroy(gl);
    renderer.destroy(gl);
}

/// Keeps the guest from waiting forever when GL objects could not even be made: every fence
/// completes and every readback is zeros.
fn drain_without_gl(link: &GpuLink, stop: &AtomicBool) {
    while !stop.load(Ordering::Acquire) {
        for command in link.take_commands() {
            match command {
                GpuCommand::Fence { sequence } => link.complete_fence(sequence),
                GpuCommand::ReadResource { token, bytes, .. } => {
                    link.complete_read(token, vec![0; bytes as usize]);
                }
                _ => {}
            }
        }
        std::thread::park();
    }
}
