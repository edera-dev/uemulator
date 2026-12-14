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
//! The renderer is `uemulator_virgl`'s, on `glow` (`gl_glow.rs`, which also hides what a desktop
//! core profile does differently from the GLES 3.0 it was written for).

mod context;
mod gl_glow;
mod present;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;

use glow::HasContext;
use uemulator::{DisplayHandle, GpuCapset, GpuCommand, GpuLimits, GpuLink};
use uemulator_virgl::caps::{self, HostFeatures, HostLimits};
use uemulator_virgl::renderer::{self, Command, Completion, Renderer};

use context::GlContext;
use gl_glow::GlowGl;
use present::Presenter;

/// What the device holds one buffer resource and all 3D resources together to. GL has no
/// portable way to ask how much video memory there is; the web page uses the same numbers.
const MAX_BUFFER_BYTES: u32 = 256 << 20;
const MAX_RESOURCE_BYTES: u64 = 1 << 30;
/// How often the renderer is polled while a guest read or query waits on the GPU.
const RENDERER_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(1);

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
                let renderer_name = unsafe { context.gl.get_parameter_string(glow::RENDERER) };
                let description = format!(
                    "{renderer_name}, {} ({:?} shaders)",
                    context.kind, context.dialect
                );
                let mut gl = GlowGl::new(context);
                let features = HostFeatures::probe(&mut gl);
                let link = link(&limits, &renderer_name, &features);
                if ready_sender.send(Ok((link.clone(), description))).is_err() {
                    return;
                }
                let Ok(display) = display_receiver.recv() else {
                    return;
                };
                render(gl, &link, display, &stopping);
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

/// The capsets and the device's limits from the host's. The features are what the renderer
/// will find too (`Renderer::new` probes the same way), so the guest is promised only what it
/// gets.
fn link(limits: &HostLimits, renderer: &str, features: &HostFeatures) -> GpuLink {
    let capsets = vec![
        GpuCapset {
            id: GpuCapset::VIRGL,
            max_version: caps::VIRGL_VERSION,
            data: caps::capset_v1_with(limits, features),
        },
        GpuCapset {
            id: GpuCapset::VIRGL2,
            max_version: caps::VIRGL2_VERSION,
            data: caps::capset_v2_with(limits, renderer, features),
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

/// The render thread's loop: execute what the device queued, in order, hand back what the
/// renderer finished, then present. Sleeps until the device queues more (`on_commands`), or
/// briefly while a guest read or a readback waits on the GPU.
fn render(gl: GlowGl, link: &GpuLink, display: DisplayHandle, stop: &AtomicBool) {
    let presenter = Presenter::new(gl.context(), display);
    let mut renderer = Renderer::new(gl);
    renderer.set_log(Box::new(|message| eprint!("\r\ngpu: {message}\r\n")));
    let mut presenter = match presenter {
        Ok(presenter) => presenter,
        Err(message) => {
            eprint!("\r\ngpu: {message}; the guest's 3D draws nothing\r\n");
            drain_without_gl(link, stop);
            return;
        }
    };
    // A panic in the renderer or in a GL binding (an entry point the driver lacks) must not
    // leave the guest waiting on fences nobody completes: from then on they complete unrendered,
    // those the render thread had already taken included. `batch[handled..]` is what it had not
    // finished (the command that panicked first), and the renderer holds what it had queued.
    let mut batch: Vec<GpuCommand> = Vec::new();
    let mut handled = 0;
    let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        while !stop.load(Ordering::Acquire) {
            batch = link.take_commands();
            handled = 0;
            while let Some(command) = batch.get(handled) {
                if let Some(command) = renderer_command(command) {
                    renderer.handle(command);
                }
                handled += 1;
            }
            batch.clear();
            handled = 0;
            for completion in renderer.take_completions() {
                match completion {
                    Completion::Fence(sequence) => link.complete_fence(sequence),
                    Completion::Read { token, data } => link.complete_read(token, data),
                }
            }
            if !renderer.take_display_events().is_empty() {
                presenter.mark_dirty();
            }
            let mut wait = presenter.poll(&mut renderer);
            if !renderer.is_idle() {
                wait = Some(wait.map_or(RENDERER_POLL_INTERVAL, |wait| {
                    wait.min(RENDERER_POLL_INTERVAL)
                }));
            }
            match wait {
                Some(timeout) => std::thread::park_timeout(timeout),
                None => std::thread::park(),
            }
        }
        presenter.destroy(renderer.gl().context());
    }));
    if rendered.is_err() {
        eprint!("\r\ngpu: the renderer failed; the guest's 3D draws nothing from here on\r\n");
        let rest = batch.get(handled..).unwrap_or_default();
        for completion in unanswered(renderer.abandon(), rest) {
            match completion {
                Completion::Fence(sequence) => link.complete_fence(sequence),
                Completion::Read { token, data } => link.complete_read(token, data),
            }
        }
        drain_without_gl(link, stop);
    }
}

/// The renderer's borrowed mirror of a device command. `None` for a kind this renderer does not
/// know yet (`GpuCommand` may grow).
fn renderer_command(command: &GpuCommand) -> Option<Command<'_>> {
    let rect = |rect: &uemulator::Rect| renderer::Rect {
        x: rect.x,
        y: rect.y,
        width: rect.width,
        height: rect.height,
    };
    let region = |region: &uemulator::GpuBox| renderer::Region {
        x: region.x,
        y: region.y,
        z: region.z,
        width: region.width,
        height: region.height,
        depth: region.depth,
    };
    Some(match command {
        GpuCommand::Reset => Command::Reset,
        GpuCommand::CreateContext { context, name } => Command::CreateContext {
            context: *context,
            name,
        },
        GpuCommand::DestroyContext { context } => Command::DestroyContext { context: *context },
        GpuCommand::AttachResource { context, resource } => Command::AttachResource {
            context: *context,
            resource: *resource,
        },
        GpuCommand::DetachResource { context, resource } => Command::DetachResource {
            context: *context,
            resource: *resource,
        },
        GpuCommand::CreateResource(resource) => {
            Command::CreateResource(renderer::ResourceDescription {
                id: resource.id,
                target: resource.target,
                format: resource.format,
                bind: resource.bind,
                width: resource.width,
                height: resource.height,
                depth: resource.depth,
                array_size: resource.array_size,
                last_level: resource.last_level,
                samples: resource.samples,
                flags: resource.flags,
            })
        }
        GpuCommand::DestroyResource { resource } => Command::DestroyResource {
            resource: *resource,
        },
        GpuCommand::WriteResource {
            context,
            resource,
            level,
            region: area,
            data,
        } => Command::WriteResource {
            context: *context,
            resource: *resource,
            level: *level,
            region: region(area),
            data,
        },
        GpuCommand::ReadResource {
            context,
            resource,
            level,
            region: area,
            token,
            bytes,
        } => Command::ReadResource {
            context: *context,
            resource: *resource,
            level: *level,
            region: region(area),
            token: *token,
            bytes: *bytes,
        },
        GpuCommand::Submit { context, commands } => Command::Submit {
            context: *context,
            commands,
        },
        GpuCommand::SetScanout {
            scanout,
            resource,
            rect: area,
        } => Command::SetScanout {
            scanout: *scanout,
            resource: *resource,
            rect: rect(area),
        },
        GpuCommand::Flush {
            resource,
            rect: area,
        } => Command::Flush {
            resource: *resource,
            rect: rect(area),
        },
        GpuCommand::Fence { sequence } => Command::Fence {
            sequence: *sequence,
        },
        _ => return None,
    })
}

/// What the guest still waits on after the renderer failed: the completions the renderer gave up
/// (`Renderer::abandon`), then a fence or a read among the commands it never finished that is
/// not among them already (the command it failed on may have queued its own answer first). Reads
/// answer with `bytes` zeros.
fn unanswered(abandoned: Vec<Completion>, rest: &[GpuCommand]) -> Vec<Completion> {
    let mut all = abandoned;
    let known = all.len();
    for command in rest {
        match command {
            GpuCommand::Fence { sequence }
                if !all[..known].contains(&Completion::Fence(*sequence)) =>
            {
                all.push(Completion::Fence(*sequence));
            }
            GpuCommand::ReadResource { token, bytes, .. }
                if !all[..known].iter().any(
                    |done| matches!(done, Completion::Read { token: t, .. } if t == token),
                ) =>
            {
                all.push(Completion::Read {
                    token: *token,
                    data: vec![0; *bytes as usize],
                });
            }
            _ => {}
        }
    }
    all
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

#[cfg(test)]
mod tests {
    use super::*;

    fn read(token: u64, bytes: u64) -> GpuCommand {
        GpuCommand::ReadResource {
            context: 1,
            resource: 2,
            level: 0,
            region: uemulator::GpuBox::default(),
            token,
            bytes,
        }
    }

    #[test]
    fn a_failed_renderer_answers_what_it_held_then_what_it_never_reached() {
        let held = vec![
            Completion::Fence(1),
            Completion::Read {
                token: 7,
                data: vec![9; 2],
            },
        ];
        // Fence 2 and read 7 were queued by the command that failed, which is first in `rest`.
        let rest = [
            read(7, 2),
            GpuCommand::Fence { sequence: 2 },
            read(8, 3),
            GpuCommand::Fence { sequence: 1 },
            GpuCommand::Fence { sequence: 3 },
        ];
        assert_eq!(
            unanswered(held, &rest),
            [
                Completion::Fence(1),
                Completion::Read {
                    token: 7,
                    data: vec![9; 2]
                },
                Completion::Fence(2),
                Completion::Read {
                    token: 8,
                    data: vec![0; 3]
                },
                Completion::Fence(3),
            ]
        );
    }
}
