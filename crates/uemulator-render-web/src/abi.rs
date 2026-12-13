//! The C ABI `www/render.js` (and `hack/wasm/boot.mjs`) drive the renderer through. One
//! renderer per module instance; every call is from the render worker's one thread.
//!
//! The loop on the JavaScript side:
//!
//! 1. `ur_new()` once its context is up; it returns the feature bits for `uw_set_gpu`.
//! 2. Copy whole command records into `ur_input(capacity)` and call `ur_handle_records(len)`.
//! 3. `ur_take_completions()` and copy that many bytes from `ur_output()` into the completion
//!    ring; `ur_take_display_events()` likewise, for the canvas.
//! 4. While `ur_outstanding()` is not 0, come back soon even without new records: reads wait on
//!    GL fence syncs, which WebGL signals only after the worker returned to its event loop.
//! 5. On a flush, `ur_present(scanout)` and blit what it describes onto the canvas.

use crate::js_gl::JsGl;
use crate::records;
use std::cell::RefCell;
use uemulator_virgl::renderer::{Command, Renderer};

#[link(wasm_import_module = "host")]
unsafe extern "C" {
    /// A warning from the renderer, UTF-8.
    fn ur_log(text: *const u8, len: usize);
}

/// `ur_present`'s answer, `u32`s: texture, framebuffer, width, height, the rect's x, y, width
/// and height, then 1 when row 0 is the top of the picture (`Present::y_0_top`).
const PRESENT_WORDS: usize = 9;

struct State {
    renderer: Renderer<JsGl>,
    input: Vec<u8>,
    output: Vec<u8>,
    present: [u32; PRESENT_WORDS],
    /// Fences and reads handed to the renderer and not yet answered.
    outstanding: u64,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

fn with_state<T>(default: T, body: impl FnOnce(&mut State) -> T) -> T {
    STATE.with(|state| state.borrow_mut().as_mut().map_or(default, body))
}

/// Makes the renderer on the context `www/gl.js` holds (probing its extensions and limits) and
/// returns `HostFeatures::to_bits` of what it found, which the capset must be built from.
#[unsafe(no_mangle)]
pub extern "C" fn ur_new() -> u32 {
    let mut renderer = Renderer::new(JsGl);
    renderer.set_log(Box::new(|text: &str| unsafe {
        ur_log(text.as_ptr(), text.len())
    }));
    let features = renderer.features().to_bits();
    STATE.with(|state| {
        *state.borrow_mut() = Some(State {
            renderer,
            input: Vec::new(),
            output: Vec::new(),
            present: [0; PRESENT_WORDS],
            outstanding: 0,
        })
    });
    features
}

/// Where to copy up to `capacity` bytes of records for `ur_handle_records`. Valid until the
/// next call into this module that allocates (any but `ur_output`).
#[unsafe(no_mangle)]
pub extern "C" fn ur_input(capacity: usize) -> *mut u8 {
    with_state(core::ptr::null_mut(), |state| {
        if state.input.len() < capacity {
            state.input.resize(capacity, 0);
        }
        state.input.as_mut_ptr()
    })
}

/// Handles the first `len` bytes of the input buffer: whole records, in order.
#[unsafe(no_mangle)]
pub extern "C" fn ur_handle_records(len: usize) {
    with_state((), |state| {
        let input = core::mem::take(&mut state.input);
        let renderer = &mut state.renderer;
        let outstanding = &mut state.outstanding;
        records::for_each_command(&input[..len.min(input.len())], |command| {
            if matches!(
                command,
                Command::Fence { .. } | Command::ReadResource { .. }
            ) {
                *outstanding += 1;
            }
            renderer.handle(command);
        });
        state.input = input;
    })
}

/// Moves reads and queries along; `ur_take_completions` does too.
#[unsafe(no_mangle)]
pub extern "C" fn ur_poll() {
    with_state((), |state| state.renderer.poll())
}

/// How many fences and reads wait for an answer.
#[unsafe(no_mangle)]
pub extern "C" fn ur_outstanding() -> u32 {
    with_state(0, |state| {
        u32::try_from(state.outstanding).unwrap_or(u32::MAX)
    })
}

/// Encodes everything completed since the last call as completion records into the output
/// buffer and returns their length in bytes.
#[unsafe(no_mangle)]
pub extern "C" fn ur_take_completions() -> usize {
    with_state(0, |state| {
        state.output.clear();
        for completion in state.renderer.take_completions() {
            // Every fence and read handled answers exactly once.
            records::encode_completion(&mut state.output, &completion);
            state.outstanding = state.outstanding.saturating_sub(1);
        }
        state.output.len()
    })
}

/// Encodes the display events since the last call (`records::EVENT_*`) into the output buffer
/// and returns their length in bytes.
#[unsafe(no_mangle)]
pub extern "C" fn ur_take_display_events() -> usize {
    with_state(0, |state| {
        state.output.clear();
        for event in state.renderer.take_display_events() {
            records::encode_display_event(&mut state.output, &event);
        }
        state.output.len()
    })
}

/// What the last `ur_take_*` wrote.
#[unsafe(no_mangle)]
pub extern "C" fn ur_output() -> *const u8 {
    with_state(core::ptr::null(), |state| state.output.as_ptr())
}

/// What scanout `scanout` shows, as `PRESENT_WORDS` `u32`s, or null when it shows no 3D
/// resource. The names are `www/gl.js`'s; blit from the framebuffer, and leave the framebuffer
/// bindings as they fall (the renderer rebinds its own).
#[unsafe(no_mangle)]
pub extern "C" fn ur_present(scanout: u32) -> *const u32 {
    with_state(core::ptr::null(), |state| {
        let Some(present) = state.renderer.present(scanout) else {
            return core::ptr::null();
        };
        state.present = [
            present.texture,
            present.framebuffer,
            present.width,
            present.height,
            present.rect.x,
            present.rect.y,
            present.rect.width,
            present.rect.height,
            u32::from(present.y_0_top),
        ];
        state.present.as_ptr()
    })
}

/// `webglcontextlost`: forget every GL object without calling GL.
#[unsafe(no_mangle)]
pub extern "C" fn ur_lose_context() {
    with_state((), |state| state.renderer.lose_context())
}

/// `webglcontextrestored`: make every resource's GL side again (empty).
#[unsafe(no_mangle)]
pub extern "C" fn ur_context_restored() {
    with_state((), |state| state.renderer.context_restored())
}
