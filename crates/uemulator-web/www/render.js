// The render worker (docs/plans/25-gpu-3d.md): owns the 3D screen's canvas as an OffscreenCanvas
// with a WebGL2 context, reads the guest's GPU commands from the ring worker.js fills, and answers
// fences and readbacks through the completion ring. A worker of its own because the emulator's
// never returns to its event loop, and a WebGL canvas in a worker shows its frame only when that
// worker does.
//
// The page sends { type: "start", canvas, commands, completions, control } and gets back
// { type: "ready", limits, renderer } (what uw_set_gpu takes) or { type: "failed", message };
// then { type: "scanout", active, width, height } whenever the guest's scanout moves to a 3D
// resource or away from one (or GL is lost, which puts the 2D screen back in front), and
// { type: "log", text }. { type: "screenshot", id } is answered with { type: "screenshot", id,
// blob } (a PNG of the 3D screen, or null when it shows nothing).
import {
  LIMIT_PARAMETERS, RESOURCE_Y_0_TOP, Renderer, encodeCompletion, openRing, takeRecord, writeRecords,
} from "./gpu.js";
import { CTRL, RING_OFFSET } from "./protocol.js";

// PIPE_TEXTURE_2D and PIPE_TEXTURE_RECT: what M0 can clear and show.
const TEXTURE_2D = 2;
const TEXTURE_RECT = 5;
// Records handled before the worker yields, so the canvas gets to show frames under a stream
// that never pauses.
const RECORDS_PER_TURN = 4096;
// Without Atomics.waitAsync (older Firefox), how often the rings are looked at.
const POLL_MS = 2;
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
// Wakes run() from its wait when a completion settles while it waits for commands.
let wakeLoop = null;
// The GL side of each resource drawn to: { texture, framebuffer }, made on first use.
const targets = new Map();
let shown = null;

const log = (text) => postMessage({ type: "log", text });

function target(resource) {
  let found = targets.get(resource.id);
  if (found) return found;
  if ((resource.target !== TEXTURE_2D && resource.target !== TEXTURE_RECT) || !resource.width || !resource.height) return null;
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  // Every colour format is RGBA8 in M0: a clear is the same colour in any channel order.
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, resource.width, resource.height);
  const framebuffer = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  found = { texture, framebuffer };
  targets.set(resource.id, found);
  return found;
}

function forget(id) {
  const found = targets.get(id);
  if (!found) return;
  gl.deleteFramebuffer(found.framebuffer);
  gl.deleteTexture(found.texture);
  targets.delete(id);
}

// Copies `resource` onto the canvas. GL's row 0 is the bottom, of the canvas's drawing buffer
// as of a texture, and a resource's row 0 is its texture's row 0. A resource whose row 0 is the
// top of the picture (RESOURCE_Y_0_TOP, which the guest sets on a resource it fills top row
// first, and which every 2D resource the device mirrors has) is flipped on the way; one without it is
// already the right way up for GL and is copied straight. Readbacks never flip: they hand the
// guest its rows in its own order.
function blitToCanvas(resource) {
  const found = targets.get(resource.id);
  if (!found) return false;
  const { width, height } = resource;
  gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
  // Without this a blit in a later task than the frame before it left the canvas black
  // (Chromium on macOS), though the texture held the colour and a readPixels before the blit
  // made it work. The likely cause is the implicit clear of a drawing buffer that has been
  // shown landing after the blit; clearing it here first is what was seen to fix it.
  gl.clearColor(0, 0, 0, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, found.framebuffer);
  const flip = resource.flags & RESOURCE_Y_0_TOP;
  gl.blitFramebuffer(0, 0, width, height, 0, flip ? canvas.height : 0, width, flip ? 0 : canvas.height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  return true;
}

const backend = {
  resource() {},
  destroyResource: forget,
  // M0 keeps no guest pixels: uploads are dropped, and reads answer zeros of the right length
  // (Renderer's default), so the guest's backing gets what it asked for in size.
  write() {},
  clear(resource, [red, green, blue, alpha]) {
    const found = target(resource);
    if (!found) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, found.framebuffer);
    gl.disable(gl.SCISSOR_TEST);
    gl.colorMask(true, true, true, true);
    gl.clearColor(red, green, blue, alpha);
    gl.clear(gl.COLOR_BUFFER_BIT);
  },
  scanout(resource, rect) {
    shown = resource;
    if (resource && (canvas.width !== rect.width || canvas.height !== rect.height)) {
      canvas.width = rect.width;
      canvas.height = rect.height;
    }
    postMessage({ type: "scanout", active: !!resource, width: rect.width, height: rect.height });
  },
  flush(resource) {
    if (resource === shown) blitToCanvas(resource);
  },
  reset() {
    for (const id of [...targets.keys()]) forget(id);
    shown = null;
    postMessage({ type: "scanout", active: false, width: 0, height: 0 });
  },
};

function respond(kind, words, data) {
  unsent.push(...encodeCompletion(kind, words, data));
  sendCompletions();
  wakeLoop?.();
}

function sendCompletions() {
  let sent = false;
  while (unsent.length) {
    // encodeCompletion keeps every record far below the ring's size, so nothing is dropped.
    const taken = writeRecords(completions, unsent[0], (kind, bytes) => log(`dropped a ${bytes}-byte completion of kind ${kind}`));
    if (taken === 0) break;
    unsent.shift();
    sent = true;
  }
  // The emulator's worker sleeps on HEAD while its guest is halted; a halted guest is often
  // waiting for exactly this fence.
  if (sent) Atomics.notify(control, CTRL.HEAD);
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Resolves when there may be something to do: commands past `head`, room in the completion
// ring while completions wait for it (so a guest blocked on a held fence is never left behind
// because it sends no more commands), or a completion that settled meanwhile.
function waitForWork(head) {
  const woken = new Promise((resolve) => (wakeLoop = resolve));
  if (!Atomics.waitAsync) return Promise.race([woken, sleep(POLL_MS)]);
  const waits = [woken];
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
    let handled = 0;
    let record;
    while (handled < RECORDS_PER_TURN && (record = takeRecord(commands))) {
      renderer.handle(record.kind, record.payload);
      handled++;
    }
    sendCompletions();
    const head = Atomics.load(commands.words, RING_HEAD);
    if (handled === RECORDS_PER_TURN || head !== Atomics.load(commands.words, RING_TAIL)) {
      await sleep(0);
      continue;
    }
    await waitForWork(head);
    wakeLoop = null;
  }
}

// A PNG of what the 3D screen shows. The drawing buffer is cleared once composited, so the
// shown resource is drawn again in this task before the canvas is read.
async function screenshot(id) {
  let blob = null;
  try {
    if (shown && !renderer.lost && blitToCanvas(shown)) blob = await canvas.convertToBlob({ type: "image/png" });
  } catch (error) {
    log(`screenshot failed: ${error?.message ?? error}`);
  }
  postMessage({ type: "screenshot", id, blob });
}

function start(data) {
  canvas = data.canvas;
  gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false });
  if (!gl) {
    postMessage({ type: "failed", message: "no WebGL2 in a worker" });
    return;
  }
  // A GPU reset or the browser reclaiming contexts takes every texture: the guest's contexts
  // are lost for good (Renderer.loseContext), fences keep completing without drawing, and the
  // page puts the 2D screen back in front (black under a 3D scanout, as the device left it)
  // until a scanout after the restore.
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    targets.clear();
    shown = null;
    renderer.loseContext();
    postMessage({ type: "scanout", active: false, width: 0, height: 0 });
  });
  canvas.addEventListener("webglcontextrestored", () => renderer.restoreContext());
  commands = openRing(data.commands);
  completions = openRing(data.completions);
  control = new Int32Array(data.control, 0, RING_OFFSET / 4);
  renderer = new Renderer(backend, respond, log);
  postMessage({
    type: "ready",
    limits: LIMIT_PARAMETERS.map((name) => gl.getParameter(gl[name])),
    renderer: "WebGL2",
  });
  run().catch((error) => log(`render worker stopped: ${error?.stack ?? error}`));
}

onmessage = ({ data }) => {
  if (data.type === "start") start(data);
  else if (data.type === "screenshot") screenshot(data.id);
};
