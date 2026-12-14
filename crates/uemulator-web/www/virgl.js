// The render module (crates/uemulator-render-web: uemulator-virgl's renderer in WebAssembly) and
// its WebGL2 binding (gl.js), behind one object. render.js drives it on the page, and
// hack/wasm/boot.mjs under Node on gl.js's null context. No DOM here.
import { ERRORS_LOGGED_PER_CALL, createGlBinding } from "./gl.js";
import { COMPLETION, RECORD, encodeCompletion } from "./gpu.js";

// The module's display event records (records.rs's EVENT_*).
export const EVENT = { SCANOUT: 1, FLUSH: 2 };
// ur_present's answer, in u32s (abi.rs's PRESENT_WORDS).
const PRESENT_WORDS = 9;
const HEADER_BYTES = 8;
const padded = (length) => (length + 3) & ~3;

export class VirglRenderer {
  // `source` is what WebAssembly.instantiate takes (bytes or a compiled module), or a Response
  // for instantiateStreaming. `log(text)` hears the renderer's warnings, and with `debug` the GL
  // calls WebGL refused (gl.js's checkErrors), a few of each.
  static async load(source, gl, log, debug = false) {
    let instance = null;
    const logged = new Map();
    const checkErrors = (name, args, error) => {
      const count = (logged.get(name) ?? 0) + 1;
      logged.set(name, count);
      if (count <= ERRORS_LOGGED_PER_CALL) log(`GL error 0x${error.toString(16)} from ${name}(${args.join(", ")})`);
    };
    const binding = createGlBinding(gl, () => instance.exports.memory, debug ? checkErrors : null);
    const imports = {
      gl: binding.imports,
      host: {
        ur_log: (ptr, len) => log(new TextDecoder().decode(new Uint8Array(instance.exports.memory.buffer, ptr, len))),
      },
    };
    const result = source instanceof Response
      ? await WebAssembly.instantiateStreaming(source, imports)
      : await WebAssembly.instantiate(source, imports);
    instance = result.instance ?? result;
    return new VirglRenderer(instance, binding, log);
  }

  constructor(instance, binding, log) {
    this.exports = instance.exports;
    this.binding = binding;
    this.log = log;
    // A trap in the module (a renderer bug) leaves it unusable. From then on records are
    // answered here without drawing, fences done and reads zeros, so the guest never hangs.
    this.broken = false;
    // HostFeatures bits for uw_set_gpu: what the capset may claim.
    this.features = this.call(() => this.exports.ur_new(), 0);
    this.fallback = [];
  }

  call(body, otherwise) {
    if (this.broken) return otherwise;
    try {
      return body();
    } catch (error) {
      this.broken = true;
      this.log(`renderer stopped: ${error?.stack ?? error}; fences and reads are answered without drawing from now on`);
      return otherwise;
    }
  }

  memory() {
    return this.exports.memory.buffer;
  }

  // A view of `capacity` bytes in the module to copy records into; valid until the next call.
  input(capacity) {
    const ptr = this.call(() => this.exports.ur_input(capacity), 0);
    return ptr ? new Uint8Array(this.memory(), ptr, capacity) : new Uint8Array(capacity);
  }

  // Handles the first `length` bytes of what input() returned: whole records.
  handle(input, length) {
    // Copied first: a call that grows the module's memory detaches the buffer `input` views, and
    // when that call then traps, the records are still needed to answer their fences and reads.
    const records = input.slice(0, length);
    if (!this.broken) {
      this.call(() => this.exports.ur_handle_records(length));
      if (!this.broken) return;
    }
    this.answerWithoutDrawing(records);
  }

  answerWithoutDrawing(records) {
    const view = new DataView(records.buffer, records.byteOffset, records.byteLength);
    for (let at = 0; at + HEADER_BYTES <= records.length;) {
      const kind = view.getUint32(at, true);
      const length = view.getUint32(at + 4, true);
      const word = (index) => view.getUint32(at + HEADER_BYTES + index * 4, true);
      // A fence's sequence is its first two words; a read's token is at word 9 and the byte
      // count it must be answered with at word 11 (src/gpu.rs's encode).
      if (kind === RECORD.FENCE) this.fallback.push(...encodeCompletion(COMPLETION.FENCE, [word(0), word(1)]));
      if (kind === RECORD.READ_RESOURCE) {
        this.fallback.push(...encodeCompletion(COMPLETION.READ, [word(9), word(10)], new Uint8Array(word(11) + word(12) * 2 ** 32)));
      }
      at += HEADER_BYTES + padded(length);
    }
  }

  // Whether fences or reads wait on GL: poll again soon even without new records.
  outstanding() {
    return this.call(() => this.exports.ur_outstanding(), 0);
  }

  // Completion records (a copy) ready for the completion ring, oldest first.
  takeCompletions() {
    const out = this.copyOutput(() => this.exports.ur_take_completions());
    if (!this.fallback.length) return out;
    const all = [out, ...this.fallback];
    this.fallback = [];
    const joined = new Uint8Array(all.reduce((sum, part) => sum + part.length, 0));
    let at = 0;
    for (const part of all) {
      joined.set(part, at);
      at += part.length;
    }
    return joined;
  }

  // Display events since the last call: [{ kind, words: Uint32Array }] (EVENT).
  takeDisplayEvents() {
    const bytes = this.copyOutput(() => this.exports.ur_take_display_events());
    const events = [];
    const view = new DataView(bytes.buffer);
    for (let at = 0; at + HEADER_BYTES <= bytes.length;) {
      const length = view.getUint32(at + 4, true);
      events.push({ kind: view.getUint32(at, true), words: new Uint32Array(bytes.buffer, at + HEADER_BYTES, length / 4) });
      at += HEADER_BYTES + padded(length);
    }
    return events;
  }

  copyOutput(take) {
    const length = this.call(take, 0);
    if (!length) return new Uint8Array(0);
    return new Uint8Array(this.memory(), this.exports.ur_output(), length).slice();
  }

  // What `scanout` shows: { framebuffer (a WebGLFramebuffer), width, height, rect, y0Top }, or
  // null when it is not a 3D resource the renderer holds.
  present(scanout) {
    const ptr = this.call(() => this.exports.ur_present(scanout), 0);
    if (!ptr) return null;
    const [texture, framebuffer, width, height, x, y, rectWidth, rectHeight, y0Top] =
      new Uint32Array(this.memory(), ptr, PRESENT_WORDS);
    return {
      texture: this.binding.object(texture),
      framebuffer: this.binding.object(framebuffer),
      width,
      height,
      rect: { x, y, width: rectWidth, height: rectHeight },
      y0Top: !!y0Top,
    };
  }

  loseContext() {
    this.call(() => this.exports.ur_lose_context());
    this.binding.forget();
  }

  restoreContext() {
    this.call(() => this.exports.ur_context_restored());
  }
}
