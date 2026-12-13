// Runs the emulator. `uw_run` blocks until the guest exits, so it lives here and not on the page.
// While it runs this worker cannot receive messages: keystrokes, screen input, resizes, frame
// acknowledgements, the stop request and the frames from other tabs come through the
// SharedArrayBuffer `control` that main.js shares with us (layout in protocol.js), and so do the
// Wisp server's messages (wisp.js).
import {
  BYTES_PER_PIXEL, CTRL, EVENT_OFFSET, EVENT_RECORDS, EVENT_WORDS, FRAME_READY, NET_OFFSET, NET_RING_BYTES,
  RECT_WORDS, RING_BYTES, RING_OFFSET, WISP_OFFSET, WISP_RING_BYTES,
} from "./protocol.js";
import { openRing, readRecords, writeRecords } from "./gpu.js";
import { createJitHost } from "./jit_host.js";
import { openOverlay } from "./overlays.js";
import { createSegmentSender, netRingHasFrames, takeFrame } from "./segment.js";
import { createWispSender, takeWispRecord, wispRingHasRecords } from "./wisp.js";

const OUTPUT_FLUSH_MS = 16;
const OUTPUT_FLUSH_BYTES = 1 << 16;
// Also the latency of a guest timer that falls due while the guest is halted.
const IDLE_WAIT_MS = 1;

let wasm;
let control;
// Disk sources by the number `uw_add_disk` was given: { url } or { file }, and `readOnly` or
// `writeThrough` (a URL that takes the guest's writes: the Apple app's page, apple/WebEngine), and
// `retryUnreachable` (the app's loopback server, which comes back: `sendSync`). A disk's saved
// changes are a source too, { handle }: an OPFS sync access handle on its overlay (overlays.js),
// held until the machine ends.
const diskSources = [];
// Where the JIT cache's image goes (`uw_set_jit_cache`): { url, retryUnreachable } from the
// Apple app's page, written with `replace=1` like the NVRAM; null hands it to the page, which
// keeps it in IndexedDB (main.js `storeJitCache`).
let jitCacheSource = null;
// The NVRAM log's source (`uw_set_nvram`): { url, retryUnreachable }, from the Apple app's page
// only. The web page keeps no NVRAM across loads.
let nvramSource = null;
// Where a suspend writes the snapshot and where a resume reads it (`uw_set_snapshots`), each
// { url, retryUnreachable } with the position reached; the Apple app's page only.
let snapshotSink = null;
let snapshotSource = null;
let ring;
let events;
let netRing;
let wispRing;
// Posts the guest's frames to the other tabs; only with a network (`uw_set_network`).
let segment = null;
// Posts the Wisp client's packets to the page's WebSocket; with any network, since the gateway
// is there with or without a Wisp server.
let wispSender = null;
// The rings to and from the render worker (render.js); only with a GPU (`uw_set_gpu`).
let gpuCommands = null;
let gpuCompletions = null;
let outputChunks = [];
let outputBytes = 0;
let lastFlush = 0;
let lastResizeGeneration = 0;
const decoder = new TextDecoder();

// Pointers from the module arrive as signed i32: `>>> 0` makes the ones past 2 GiB of module
// memory (a machine with more than about 1.5 GiB of RAM) positive again. Every view on the
// module's memory goes through this.
const address = (ptr) => ptr >>> 0;

function memoryBytes(ptr, len) {
  return new Uint8Array(wasm.memory.buffer, address(ptr), len);
}

function flushOutput() {
  lastFlush = performance.now();
  if (outputBytes === 0) return;
  const merged = new Uint8Array(outputBytes);
  let offset = 0;
  for (const chunk of outputChunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  outputChunks = [];
  outputBytes = 0;
  postMessage({ type: "output", bytes: merged.buffer }, [merged.buffer]);
}

// Instantiates the modules the library's WebAssembly JIT generates (see jit_host.js).
const jit = createJitHost();

const host = {
  ...jit.host,
  host_output(ptr, len) {
    outputChunks.push(memoryBytes(ptr, len).slice());
    outputBytes += len;
    if (outputBytes >= OUTPUT_FLUSH_BYTES) flushOutput();
  },
  host_input(ptr, cap) {
    if (performance.now() - lastFlush >= OUTPUT_FLUSH_MS) flushOutput();
    const head = Atomics.load(control, CTRL.HEAD);
    let tail = Atomics.load(control, CTRL.TAIL);
    let count = 0;
    const out = memoryBytes(ptr, cap);
    while (tail !== head && count < cap) {
      out[count++] = ring[tail];
      tail = (tail + 1) % RING_BYTES;
    }
    Atomics.store(control, CTRL.TAIL, tail);
    return count;
  },
  host_resize(ptr) {
    const generation = Atomics.load(control, CTRL.RESIZE_GENERATION);
    if (generation === lastResizeGeneration) return 0;
    lastResizeGeneration = generation;
    // `ptr` is two u16; it is 2-aligned because it points at a Rust `[u16; 2]`.
    const size = new Uint16Array(wasm.memory.buffer, address(ptr), 2);
    size[0] = Atomics.load(control, CTRL.COLS);
    size[1] = Atomics.load(control, CTRL.ROWS);
    return 1;
  },
  host_should_stop() {
    return Atomics.load(control, CTRL.STOP);
  },
  host_idle() {
    flushOutput();
    const head = Atomics.load(control, CTRL.HEAD);
    const noEvents = Atomics.load(control, CTRL.EVENT_HEAD) === Atomics.load(control, CTRL.EVENT_TAIL);
    const noRings = !netRingHasFrames(control) && !wispRingHasRecords(control);
    if (head === Atomics.load(control, CTRL.TAIL) && noEvents && noRings) {
      Atomics.wait(control, CTRL.HEAD, head, IDLE_WAIT_MS);
    }
  },
  host_input_events(ptr, capacity) {
    const head = Atomics.load(control, CTRL.EVENT_HEAD);
    let tail = Atomics.load(control, CTRL.EVENT_TAIL);
    // `ptr` points at a Rust `[i32; N]`, so it is 4-aligned.
    const out = new Int32Array(wasm.memory.buffer, address(ptr), capacity * EVENT_WORDS);
    let count = 0;
    while (tail !== head && count < capacity) {
      for (let word = 0; word < EVENT_WORDS; word++) out[count * EVENT_WORDS + word] = events[tail * EVENT_WORDS + word];
      count++;
      tail = (tail + 1) % EVENT_RECORDS;
    }
    Atomics.store(control, CTRL.EVENT_TAIL, tail);
    return count;
  },
  host_net_recv(ptr, capacity, fromPtr) {
    const frame = takeFrame(control, netRing, memoryBytes(ptr, capacity));
    if (!frame) return 0;
    // `fromPtr` points at a Rust `u32`, so it is 4-aligned.
    new Uint32Array(wasm.memory.buffer, address(fromPtr), 1)[0] = frame.from;
    return frame.length;
  },
  host_net_send(ptr, len, destination, tab) {
    segment.queue(destination, tab >>> 0, memoryBytes(ptr, len).slice());
  },
  host_net_flush() {
    segment.flush();
  },
  host_net_serving() {
    return Atomics.load(control, CTRL.NET_SERVING);
  },
  host_net_status(address, peers, serving) {
    postMessage({ type: "network", address: address >>> 0, peers, serving: serving !== 0 });
  },
  host_wisp_recv(ptr, capacity, eventPtr) {
    const record = takeWispRecord(control, wispRing, memoryBytes(ptr, capacity));
    if (!record) return -1;
    // `eventPtr` points at a Rust `u32`, so it is 4-aligned.
    new Uint32Array(wasm.memory.buffer, address(eventPtr), 1)[0] = record.event;
    return record.length;
  },
  host_wisp_send(ptr, len) {
    wispSender.queue(memoryBytes(ptr, len).slice());
  },
  host_wisp_flush() {
    wispSender.flush();
  },
  host_wisp_status(state, closeReason) {
    postMessage({ type: "wisp-status", state, closeReason });
  },
  host_frame_ready() {
    return Atomics.load(control, CTRL.FRAME_ACK);
  },
  host_frame(screenWidth, screenHeight, rectsPtr, rectCount, pixelsPtr, stride) {
    Atomics.store(control, CTRL.FRAME_ACK, FRAME_READY.NOT);
    // The rectangles' rows, packed one rectangle after another, into a buffer of their own:
    // WebGL refuses views on shared memory, and the module's memory moves on as soon as this
    // returns. This is the one copy a frame costs this thread; the page reorders the channels.
    const rects = new Uint32Array(wasm.memory.buffer, address(rectsPtr), rectCount * RECT_WORDS).slice();
    let total = 0;
    for (let i = 0; i < rects.length; i += RECT_WORDS) total += rects[i + 2] * rects[i + 3] * BYTES_PER_PIXEL;
    const pixels = new Uint8Array(total);
    const screen = new Uint8Array(wasm.memory.buffer);
    const base = address(pixelsPtr);
    let at = 0;
    for (let i = 0; i < rects.length; i += RECT_WORDS) {
      const [x, y, width, height] = rects.subarray(i, i + RECT_WORDS);
      const rowBytes = width * BYTES_PER_PIXEL;
      for (let row = y; row < y + height; row++) {
        const start = base + row * stride + x * BYTES_PER_PIXEL;
        pixels.set(screen.subarray(start, start + rowBytes), at);
        at += rowBytes;
      }
    }
    postMessage({ type: "frame", screenWidth, screenHeight, rects, pixels: pixels.buffer }, [rects.buffer, pixels.buffer]);
  },
  host_cursor(kind, width, height, hotX, hotY, ptr, len) {
    const pixels = memoryBytes(ptr, len).slice();
    postMessage({ type: "cursor", kind, width, height, hotX, hotY, pixels: pixels.buffer }, [pixels.buffer]);
  },
  host_gpu_send(ptr, len) {
    return writeRecords(gpuCommands, memoryBytes(ptr, len), (kind, bytes) => {
      postMessage({ type: "log", text: `gpu: dropped a ${bytes}-byte record of kind ${kind}, larger than the ring` });
    });
  },
  host_gpu_receive(ptr, capacity) {
    return readRecords(gpuCompletions, memoryBytes(ptr, capacity));
  },
  host_random(ptr, len) {
    // getRandomValues takes at most 65536 bytes per call and refuses a view on shared memory.
    const MAX_BYTES = 65536;
    for (let offset = 0; offset < len; offset += MAX_BYTES) {
      const piece = new Uint8Array(Math.min(MAX_BYTES, len - offset));
      crypto.getRandomValues(piece);
      memoryBytes(ptr + offset, piece.length).set(piece);
    }
  },
  host_now_ms() {
    return performance.now();
  },
  host_log(ptr, len) {
    postMessage({ type: "log", text: decoder.decode(memoryBytes(ptr, len)) });
  },
  // Blocks the emulator until the bytes are here: the guest's disk request is served on this
  // thread inside `uw_run`. A worker may make synchronous requests (a page may not).
  // Blocks like the reads: the guest's write completes when the app has it.
  host_disk_write(source, offset, ptr, len) {
    try {
      // A copy: XHR refuses views on shared memory, and so may a sync access handle.
      const bytes = memoryBytes(ptr, len).slice();
      const { handle } = diskSources[source];
      if (handle) {
        if (handle.write(bytes, { at: offset }) !== len) throw new Error("short write");
      } else {
        postToDisk(diskSources[source], `offset=${offset}`, bytes);
      }
      return 0;
    } catch (error) {
      postMessage({ type: "log", text: `disk write at ${offset} failed: ${error}` });
      return 1;
    }
  },
  host_disk_flush(source) {
    try {
      const { handle } = diskSources[source];
      if (handle) handle.flush();
      else postToDisk(diskSources[source], "flush=1", null);
      return 0;
    } catch (error) {
      postMessage({ type: "log", text: `disk flush failed: ${error}` });
      return 1;
    }
  },
  // The NVRAM store's writes (src/lib.rs `HostNvram`). The app makes each one durable before it
  // answers, as the store's contract requires.
  host_nvram_write(offset, ptr, len) {
    try {
      postToDisk(nvramSource, `offset=${offset}`, memoryBytes(ptr, len).slice());
      return 0;
    } catch (error) {
      postMessage({ type: "log", text: `NVRAM write at ${offset} failed: ${error}` });
      return 1;
    }
  },
  host_jit_cache_save(ptr, len) {
    const bytes = memoryBytes(ptr, len).slice();
    try {
      if (jitCacheSource) postToDisk(jitCacheSource, "replace=1", bytes);
      else postMessage({ type: "jit-cache", bytes: bytes.buffer }, [bytes.buffer]);
      return 0;
    } catch (error) {
      postMessage({ type: "log", text: `JIT cache save failed: ${error}` });
      return 1;
    }
  },
  host_nvram_replace(ptr, len) {
    try {
      postToDisk(nvramSource, "replace=1", memoryBytes(ptr, len).slice());
      return 0;
    } catch (error) {
      postMessage({ type: "log", text: `NVRAM replace failed: ${error}` });
      return 1;
    }
  },
  // Snapshot writes go to an offset, like the disks', so a retried POST lands where it did
  // the first time; the app writes them to a temporary file that `finish=1` renames.
  host_snapshot_write(ptr, len) {
    try {
      postToDisk(snapshotSink, `offset=${snapshotSink.offset}`, memoryBytes(ptr, len).slice());
      snapshotSink.offset += len;
      return 0;
    } catch (error) {
      postMessage({ type: "log", text: `snapshot write failed: ${error}` });
      return 1;
    }
  },
  host_snapshot_finish() {
    try {
      postToDisk(snapshotSink, "finish=1", null);
      return 0;
    } catch (error) {
      postMessage({ type: "log", text: `snapshot finish failed: ${error}` });
      return 1;
    }
  },
  host_snapshot_read(ptr, capacity) {
    try {
      const source = snapshotSource;
      source.length ??= diskLength(source);
      const count = Math.min(capacity, source.length - source.offset);
      if (count <= 0) return 0;
      const bytes = readDiskSource(source, source.offset, count);
      memoryBytes(ptr, bytes.byteLength).set(bytes);
      source.offset += bytes.byteLength;
      return bytes.byteLength;
    } catch (error) {
      postMessage({ type: "log", text: `snapshot read failed: ${error}` });
      return -1;
    }
  },
  host_snapshot_consumed() {
    try {
      postToDisk(snapshotSource, "consumed=1", null);
      return 0;
    } catch (error) {
      postMessage({ type: "log", text: `snapshot retire failed: ${error}` });
      return 1;
    }
  },
  host_disk_read(source, offset, ptr, len) {
    try {
      const bytes = readDiskSource(diskSources[source], offset, len);
      if (bytes.byteLength !== len) return 1;
      // After the read: the view must be made on the memory as it is now.
      memoryBytes(ptr, len).set(bytes);
      return 0;
    } catch (error) {
      postMessage({ type: "log", text: `disk read at ${offset} failed: ${error}` });
      return 1;
    }
  },
};

// `uw_add_disk`'s modes (DISK_* in src/lib.rs).
const DISK_MODE = { OVERLAY: 0, READ_ONLY: 1, WRITE_THROUGH: 2 };

function diskMode(source) {
  if (source.readOnly) return DISK_MODE.READ_ONLY;
  return source.writeThrough && source.url ? DISK_MODE.WRITE_THROUGH : DISK_MODE.OVERLAY;
}

// How long a disk request to a `retryUnreachable` source keeps trying while the server cannot be
// reached at all (status 0, or a network error thrown by `send`). The Apple app's loopback server
// goes away when iOS reclaims a suspended app's sockets and comes back on the same port when the
// app returns (apple/App/Loopback.swift); failing the request instead would hand the guest an I/O
// error, which is what corrupts an install. An answer with a status, even an error, is never
// retried, and the web page's URL disks are not: a blocked or dead URL fails at once.
const DISK_RETRY_TOTAL_MS = 20000;
const DISK_RETRY_FIRST_MS = 50;
const DISK_RETRY_MAX_MS = 1000;
// A worker may block: this is a sleep.
const sleepCell = new Int32Array(new SharedArrayBuffer(4));

function sendSync(open, body, retry) {
  let waitedMs = 0;
  let delayMs = DISK_RETRY_FIRST_MS;
  for (;;) {
    const xhr = open();
    let failure = null;
    try {
      xhr.send(body);
    } catch (error) {
      failure = error;
    }
    if (!failure && xhr.status !== 0) return xhr;
    if (!retry || waitedMs >= DISK_RETRY_TOTAL_MS) {
      if (failure) throw failure;
      return xhr;
    }
    Atomics.wait(sleepCell, 0, 0, delayMs);
    waitedMs += delayMs;
    delayMs = Math.min(delayMs * 2, DISK_RETRY_MAX_MS);
  }
}

// A synchronous POST to a write-through source: `?offset=N` with the bytes, or `?flush=1`.
// Retrying a write is safe: the same bytes land at the same offset.
function postToDisk(source, query, body) {
  const xhr = sendSync(() => {
    const request = new XMLHttpRequest();
    request.open("POST", `${source.url}?${query}`, false);
    return request;
  }, body, source.retryUnreachable);
  if (xhr.status !== 200) throw new Error(`${source.url}: ${query} answered with ${xhr.status}`);
}

// One synchronous range request. A 200 instead of 206 means the server ignored the range and
// sent the whole image, which would make every read a full download; that is refused.
function rangeRequest(url, first, last, retry) {
  const xhr = sendSync(() => {
    const request = new XMLHttpRequest();
    request.open("GET", url, false);
    request.responseType = "arraybuffer";
    request.setRequestHeader("Range", `bytes=${first}-${last}`);
    return request;
  }, null, retry);
  if (xhr.status !== 206) {
    throw new Error(`${url}: range request answered with ${xhr.status}; the server must support range requests`);
  }
  return xhr;
}

function readDiskSource(source, offset, len) {
  if (source.handle) {
    // Into a buffer of its own, then copied: the module's memory is shared.
    const bytes = new Uint8Array(len);
    const count = source.handle.read(bytes, { at: offset });
    return bytes.subarray(0, count);
  }
  if (source.file) {
    return new Uint8Array(new FileReaderSync().readAsArrayBuffer(source.file.slice(offset, offset + len)));
  }
  return new Uint8Array(rangeRequest(source.url, offset, offset + len - 1, source.retryUnreachable).response);
}

function diskLength(source) {
  if (source.file) return source.file.size;
  const total = rangeRequest(source.url, 0, 0, source.retryUnreachable).getResponseHeader("Content-Range")?.split("/")[1];
  if (!total || total === "*") throw new Error(`${source.url}: no length in Content-Range`);
  return Number(total);
}

// The whole NVRAM log: small (variables and TPM state, compacted at every start). 404 is a
// machine that has none yet.
function loadNvram(source) {
  const xhr = sendSync(() => {
    const request = new XMLHttpRequest();
    request.open("GET", source.url, false);
    request.responseType = "arraybuffer";
    return request;
  }, null, source.retryUnreachable);
  if (xhr.status === 404) return new Uint8Array(0);
  if (xhr.status !== 200) throw new Error(`${source.url}: answered with ${xhr.status}`);
  return new Uint8Array(xhr.response);
}

// The sync access handle on a disk's saved changes (`overlay` in the boot message: { name,
// locator }, from main.js), or null to keep its writes in memory: no `overlay` (the Apple app's
// page, which writes through instead), no OPFS, or the handle is taken. A handle is exclusive, so
// a second tab on the same disk gets here instead of corrupting the first one's overlay.
async function keptOverlay(source) {
  if (!source.overlay) return null;
  try {
    return await openOverlay(source.overlay.name);
  } catch (error) {
    const label = source.label ?? "disk";
    const why = error?.name === "NoModificationAllowedError"
      ? "it is open in another tab"
      : `the browser's storage is unavailable (${error?.name ?? error})`;
    postMessage({ type: "notice", text: `${label}: changes are not saved this time, ${why}; they stay in memory` });
    return null;
  }
}

function closeOverlays() {
  for (const source of diskSources) {
    if (!source.handle) continue;
    try {
      source.handle.flush();
      source.handle.close();
    } catch (error) {
      postMessage({ type: "log", text: `closing a disk's saved changes failed: ${error}` });
    }
  }
}

function lastError() {
  const text = decoder.decode(memoryBytes(wasm.uw_error_ptr(), wasm.uw_error_len()));
  return text;
}

// Copies into module memory. `uw_alloc` may grow (and so detach) the memory, so the view is made
// after it returns.
function upload(bytes) {
  const ptr = wasm.uw_alloc(bytes.byteLength);
  memoryBytes(ptr, bytes.byteLength).set(new Uint8Array(bytes.buffer ?? bytes, bytes.byteOffset ?? 0, bytes.byteLength));
  return ptr;
}

async function boot(message) {
  jit.useCompileQueue(message.compileQueue);
  // Absent means allowed. The web page (main.js, `chainingWorks`) and the Apple app's page
  // (apple/WebEngine/engine.js) say no on iOS and iPadOS.
  jit.allowChaining(message.jitChaining ?? true);
  control = new Int32Array(message.control, 0, RING_OFFSET / 4);
  ring = new Uint8Array(message.control, RING_OFFSET, RING_BYTES);
  events = new Int32Array(message.control, EVENT_OFFSET, EVENT_RECORDS * EVENT_WORDS);
  netRing = new Uint8Array(message.control, NET_OFFSET, NET_RING_BYTES);
  wispRing = new Uint8Array(message.control, WISP_OFFSET, WISP_RING_BYTES);
  const response = await fetch(new URL("uemulator_web.wasm", import.meta.url));
  const { instance } = await WebAssembly.instantiate(await response.arrayBuffer(), { host });
  wasm = instance.exports;
  jit.attach(wasm);

  const kernel = message.kernel ? new Uint8Array(message.kernel) : new Uint8Array(0);
  const initrd = message.initrd ? new Uint8Array(message.initrd) : new Uint8Array(0);
  const cmdline = new TextEncoder().encode(message.cmdline);
  const firmwareImage = message.firmware.image ? new Uint8Array(message.firmware.image) : new Uint8Array(0);
  if (wasm.uw_set_firmware(message.firmware.kind, upload(firmwareImage), firmwareImage.length)) {
    postMessage({ type: "exit", code: -2, message: `firmware: ${lastError()}` });
    return;
  }
  if (message.hypervisor) {
    const hypervisor = new Uint8Array(message.hypervisor);
    const hypervisorCmdline = new TextEncoder().encode(message.hypervisorCmdline ?? "");
    wasm.uw_set_hypervisor(
      upload(hypervisor), hypervisor.length, upload(hypervisorCmdline), hypervisorCmdline.length,
    );
  }
  if (message.network) {
    const mac = new Uint8Array(message.network.mac);
    if (wasm.uw_set_network(upload(mac), mac.length, message.network.tab)) {
      postMessage({ type: "exit", code: -2, message: `network: ${lastError()}` });
      return;
    }
    segment = createSegmentSender(message.network.tab);
    wispSender = createWispSender((reply, transfer) => postMessage(reply, transfer));
    // `wisp` is { resolver, port }, the resolver an IPv4 address as a big-endian u32
    // (`uw_set_wisp`), or null for the default; the WebSocket itself is the page's (wisp.js).
    if (message.wisp && wasm.uw_set_wisp(message.wisp.resolver >>> 0, message.wisp.port)) {
      postMessage({ type: "exit", code: -2, message: `wisp: ${lastError()}` });
      return;
    }
  }
  if (message.gpu) {
    gpuCommands = openRing(message.gpu.commands);
    gpuCompletions = openRing(message.gpu.completions);
    const limits = new Uint8Array(new Int32Array(message.gpu.limits).buffer);
    const name = new TextEncoder().encode(message.gpu.renderer);
    if (wasm.uw_set_gpu(upload(limits), limits.length, upload(name), name.length)) {
      postMessage({ type: "exit", code: -2, message: `gpu: ${lastError()}` });
      return;
    }
  }
  if (message.snapshot?.suspend || message.snapshot?.resume) {
    snapshotSink = message.snapshot.suspend ? { ...message.snapshot.suspend, offset: 0 } : null;
    snapshotSource = message.snapshot.resume ? { ...message.snapshot.resume, offset: 0 } : null;
    wasm.uw_set_snapshots(snapshotSink ? 1 : 0, snapshotSource ? 1 : 0);
  }
  if (message.jitCache) {
    jitCacheSource = message.jitCache.url ?? null;
    const image = jitCacheSource ? loadNvram(jitCacheSource) : new Uint8Array(message.jitCache.image ?? 0);
    wasm.uw_set_jit_cache(upload(image), image.length, message.jitCache.mib);
  }
  if (message.nvram) {
    nvramSource = message.nvram;
    const log = loadNvram(nvramSource);
    wasm.uw_set_nvram(upload(log), log.length);
  }
  const kernelPtr = upload(kernel);
  const initrdPtr = upload(initrd);
  const cmdlinePtr = upload(cmdline);
  for (const source of message.disks ?? []) {
    const index = diskSources.push(source) - 1;
    let overlay = diskMode(source) === DISK_MODE.OVERLAY ? await keptOverlay(source) : null;
    // Chromium 102-107 and older WebKit answer getSize, flush and close with Promises, which
    // the library's synchronous calls cannot use: keep such a disk's writes in memory instead.
    const overlaySize = overlay?.getSize();
    if (overlay && typeof overlaySize !== "number") {
      try { await overlay.close(); } catch { /* released with the worker */ }
      postMessage({ type: "notice", text: `${source.label ?? "disk"}: this browser cannot save changes synchronously; they stay in memory` });
      overlay = null;
    }
    let failed;
    if (overlay) {
      const locator = new TextEncoder().encode(source.overlay.locator);
      const overlayIndex = diskSources.push({ handle: overlay }) - 1;
      failed = wasm.uw_add_persistent_disk(
        index, diskLength(source), overlayIndex, overlaySize, upload(locator), locator.length,
      );
    } else {
      failed = wasm.uw_add_disk(index, diskLength(source), diskMode(source));
    }
    if (failed) {
      const reset = overlay ? " (Reset disk discards the changes saved for it)" : "";
      postMessage({ type: "exit", code: -2, message: `${source.label ?? "disk"}: ${lastError()}${reset}` });
      return;
    }
  }
  const failed = wasm.uw_create(
    kernelPtr, kernel.length, initrdPtr, initrd.length, cmdlinePtr, cmdline.length,
    message.memoryMib, message.cpus, Math.floor(Date.now() / 1000), message.cols, message.rows, message.options,
  );
  if (failed) {
    postMessage({ type: "exit", code: -2, message: lastError() });
    return;
  }
  postMessage({ type: "started" });
  lastFlush = performance.now();
  const code = wasm.uw_run();
  // `uw_run` dropped the machine, which flushed the overlays' maps; now let go of them, so the
  // next run (or another tab) can open them before this worker is gone.
  closeOverlays();
  flushOutput();
  postMessage({ type: "exit", code, message: code === 4 ? lastError() : "" });
}

onmessage = (event) => {
  boot(event.data).catch((error) => {
    postMessage({ type: "exit", code: -2, message: String(error?.stack ?? error) });
  });
};
