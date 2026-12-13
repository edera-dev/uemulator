// The render worker (docs/plans/25-gpu-3d.md): owns the 3D screen's canvas as an OffscreenCanvas
// with a WebGL2 context, runs the virgl renderer (virgl.js: uemulator-virgl in WebAssembly, over
// gl.js's WebGL2 binding) on the records worker.js puts in the command ring, and answers fences
// and readbacks through the completion ring. A worker of its own because the emulator's never
// returns to its event loop, and a WebGL canvas in a worker shows its frame only when that
// worker does.
//
// The page sends { type: "start", canvas, commands, completions, control, debug } and gets back
// { type: "ready", limits, renderer } (what uw_set_gpu takes: the limits end with the renderer's
// feature bits) or { type: "failed", message }; then { type: "scanout", active, width, height }
// whenever the guest's scanout moves to a 3D resource or away from one (or GL is lost, which
// puts the 2D screen back in front), and { type: "log", text }. { type: "screenshot", id } is
// answered with { type: "screenshot", id, blob } (a PNG of the 3D screen, or null when it shows
// nothing).
import { LIMIT_PARAMETERS, openRing, readRecords, writeRecords } from "./gpu.js";
import { CTRL, RING_OFFSET } from "./protocol.js";
import { EVENT, VirglRenderer } from "./virgl.js";

// The scanout the canvas shows; the device has one.
const SCANOUT = 0;
// Bytes of records copied into the renderer per turn before the worker yields, so the canvas
// shows frames under a stream that never pauses. A single bigger record (a 4 MiB transfer piece,
// a long submit) still goes whole.
const BYTES_PER_TURN = 4 << 20;
// Without Atomics.waitAsync (older Firefox), how often the rings are looked at.
const POLL_MS = 2;
// While reads or fences wait on GL (a fence sync, which WebGL signals only after this worker
// returned to its event loop), how soon the loop looks again.
const OUTSTANDING_POLL_MS = 1;
// While completions wait for room, how long one wait on the ring's TAIL lasts before the loop
// looks again; readRecords notifies TAIL, so this only bounds a missed wake-up.
const ROOM_WAIT_MS = 50;
// The rings' HEAD and TAIL words (gpu.js).
const RING_HEAD = 0;
const RING_TAIL = 1;

let gl;
let canvas;
let commands;
let completions;
let control;
let renderer;
// Encoded completion records the ring had no room for yet, oldest first.
let unsent = [];
// The scanout's resource changed since it was last drawn to the canvas.
let dirty = false;
let showing = false;

const log = (text) => postMessage({ type: "log", text });

// Draws what the scanout shows onto the canvas. GL's row 0 is the bottom, of the canvas's
// drawing buffer as of a texture. A resource whose row 0 is the top of the picture (y0Top) is
// flipped on the way; the renderer reports that for every scanout, GBM buffers and 2D mirrors
// alike ("Rows" in uemulator-virgl's renderer/mod.rs); the other branch is for a picture stored
// bottom row first. The guest's rect counts the texture's rows from row 0.
function blitToCanvas() {
  const shown = renderer.present(SCANOUT);
  if (!shown?.framebuffer) return false;
  const { rect, height, y0Top } = shown;
  // The renderer's state cache assumes these stay as it left them; the clear and the blit obey
  // all of them (GLES 3.0 4.3.3: scissor and rasterizer discard apply to blits).
  const scissor = gl.isEnabled(gl.SCISSOR_TEST);
  const discard = gl.isEnabled(gl.RASTERIZER_DISCARD);
  const mask = gl.getParameter(gl.COLOR_WRITEMASK);
  const clearColor = gl.getParameter(gl.COLOR_CLEAR_VALUE);
  gl.disable(gl.SCISSOR_TEST);
  gl.disable(gl.RASTERIZER_DISCARD);
  gl.colorMask(true, true, true, true);
  gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
  // Without this a blit in a later task than the frame before it left the canvas black
  // (Chromium on macOS, M0), though the texture held the picture. The likely cause is the
  // implicit clear of a drawing buffer that has been shown landing after the blit.
  gl.clearColor(0, 0, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, shown.framebuffer);
  const top = y0Top ? rect.y : height - rect.y - rect.height;
  const [destinationTop, destinationBottom] = y0Top ? [canvas.height, 0] : [0, canvas.height];
  gl.blitFramebuffer(
    rect.x, top, rect.x + rect.width, top + rect.height,
    0, destinationTop, canvas.width, destinationBottom,
    gl.COLOR_BUFFER_BIT, gl.NEAREST,
  );
  if (scissor) gl.enable(gl.SCISSOR_TEST);
  if (discard) gl.enable(gl.RASTERIZER_DISCARD);
  gl.colorMask(...mask);
  gl.clearColor(...clearColor);
  return true;
}

function handleDisplayEvents() {
  for (const { kind, words } of renderer.takeDisplayEvents()) {
    if (words[0] !== SCANOUT) continue;
    if (kind === EVENT.SCANOUT) {
      const [, active, , , width, height] = words;
      showing = !!active;
      if (showing && width && height && (canvas.width !== width || canvas.height !== height)) {
        canvas.width = width;
        canvas.height = height;
      }
      dirty = showing;
      postMessage({ type: "scanout", active: showing, width, height });
    } else if (kind === EVENT.FLUSH) {
      dirty = showing;
    }
  }
}

function takeCompletions() {
  const records = renderer.takeCompletions();
  if (records.length) unsent.push(records);
  sendCompletions();
}

function sendCompletions() {
  let sent = false;
  while (unsent.length) {
    // writeRecords takes whole records, as many as fit; records.rs keeps each far below the
    // ring's size.
    const taken = writeRecords(completions, unsent[0], (kind, bytes) => log(`dropped a ${bytes}-byte completion of kind ${kind}`));
    if (taken === 0) break;
    sent = true;
    if (taken < unsent[0].length) {
      unsent[0] = unsent[0].subarray(taken);
      break;
    }
    unsent.shift();
  }
  // The emulator's worker sleeps on HEAD while its guest is halted; a halted guest is often
  // waiting for exactly this fence.
  if (sent) Atomics.notify(control, CTRL.HEAD);
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// A new task right away, so the frame drawn so far reaches the screen. Not `sleep(0)`: timers
// nested past five deep wait at least 4 ms, which capped a guest that never stops sending at
// about 210 turns a second, and with them its fences and frames.
const yielder = new MessageChannel();
const yielded = [];
yielder.port1.onmessage = () => yielded.shift()?.();
function nextTask() {
  return new Promise((resolve) => {
    yielded.push(resolve);
    yielder.port2.postMessage(null);
  });
}

// Resolves when there may be something to do: commands past `head`, room in the completion
// ring while completions wait for it (so a guest blocked on a held fence is never left behind
// because it sends no more commands), or soon when the renderer waits on GL.
function waitForWork(head) {
  if (renderer.outstanding()) return sleep(OUTSTANDING_POLL_MS);
  if (!Atomics.waitAsync) return sleep(POLL_MS);
  const waits = [];
  const forCommands = Atomics.waitAsync(commands.words, RING_HEAD, head);
  waits.push(forCommands.async ? forCommands.value : Promise.resolve());
  if (unsent.length) {
    const tail = Atomics.load(completions.words, RING_TAIL);
    const forRoom = Atomics.waitAsync(completions.words, RING_TAIL, tail, ROOM_WAIT_MS);
    waits.push(forRoom.async ? forRoom.value : Promise.resolve());
  }
  return Promise.race(waits);
}

async function run() {
  for (;;) {
    let input = renderer.input(BYTES_PER_TURN);
    let length = readRecords(commands, input);
    if (length < 0) {
      // One record bigger than a turn's worth: take it alone.
      input = renderer.input(-length);
      length = readRecords(commands, input);
    }
    if (length > 0) renderer.handle(input, length);
    handleDisplayEvents();
    takeCompletions();
    if (dirty && blitToCanvas()) dirty = false;
    const head = Atomics.load(commands.words, RING_HEAD);
    if (head !== Atomics.load(commands.words, RING_TAIL)) {
      // More to do: yield so the frame drawn so far reaches the screen, then go on.
      await nextTask();
      continue;
    }
    await waitForWork(head);
  }
}

// A PNG of what the 3D screen shows. The drawing buffer is cleared once composited, so the
// shown resource is drawn again in this task before the canvas is read.
async function screenshot(id) {
  let blob = null;
  try {
    if (showing && blitToCanvas()) blob = await canvas.convertToBlob({ type: "image/png" });
  } catch (error) {
    log(`screenshot failed: ${error?.message ?? error}`);
  }
  postMessage({ type: "screenshot", id, blob });
}

async function start(data) {
  canvas = data.canvas;
  gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false });
  if (!gl) {
    postMessage({ type: "failed", message: "no WebGL2 in a worker" });
    return;
  }
  try {
    const module = await fetch(new URL("./uemulator_render_web.wasm", import.meta.url));
    if (!module.ok) throw new Error(`${module.url}: ${module.status}`);
    renderer = await VirglRenderer.load(module, gl, log, data.debug);
  } catch (error) {
    postMessage({ type: "failed", message: `the renderer module did not load: ${error?.message ?? error}` });
    return;
  }
  // A GPU reset or the browser reclaiming contexts takes every texture: the renderer forgets
  // them (the guest's programs misrender until they make new ones), fences keep completing,
  // and the page puts the 2D screen back in front until a scanout after the restore.
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    renderer.loseContext();
    showing = false;
    postMessage({ type: "scanout", active: false, width: 0, height: 0 });
  });
  canvas.addEventListener("webglcontextrestored", () => renderer.restoreContext());
  commands = openRing(data.commands);
  completions = openRing(data.completions);
  control = new Int32Array(data.control, 0, RING_OFFSET / 4);
  const debug = gl.getExtension("WEBGL_debug_renderer_info");
  const name = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  log(`renderer on ${name}, features ${renderer.features.toString(2)}`);
  postMessage({
    type: "ready",
    limits: [...LIMIT_PARAMETERS.map((parameter) => gl.getParameter(gl[parameter])), renderer.features],
    renderer: "WebGL2",
  });
  run().catch((error) => log(`render worker stopped: ${error?.stack ?? error}`));
}

onmessage = ({ data }) => {
  if (data.type === "start") start(data);
  else if (data.type === "screenshot") screenshot(data.id);
};
