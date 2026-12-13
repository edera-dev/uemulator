// The guest's 3D (docs/plans/25-gpu-3d.md): the records src/gpu.rs encodes and the rings that
// carry them between the emulator worker (worker.js) and the render worker (render.js), which
// hands them to the renderer in WebAssembly (virgl.js, crates/uemulator-render-web). No DOM here,
// so hack/wasm/boot.mjs uses the same code under Node.

// Record kinds, the RECORD_* and COMPLETION_* constants in src/gpu.rs. A record is a Uint32 kind,
// a Uint32 payload length in bytes, then the payload padded to four bytes.
export const RECORD = {
  RESET: 1,
  CREATE_CONTEXT: 2,
  DESTROY_CONTEXT: 3,
  ATTACH_RESOURCE: 4,
  DETACH_RESOURCE: 5,
  CREATE_RESOURCE: 6,
  DESTROY_RESOURCE: 7,
  WRITE_RESOURCE: 8,
  READ_RESOURCE: 9,
  SUBMIT: 10,
  SET_SCANOUT: 11,
  FLUSH: 12,
  FENCE: 13,
};
export const RECORD_NAMES = Object.fromEntries(Object.entries(RECORD).map(([name, kind]) => [kind, name]));
// READ is token (two words) then the bytes. A readback bigger than READ_CHUNK_BYTES goes as
// READ_PART records with the same token and a piece each, then a READ with the last piece;
// src/gpu.rs joins them (encodeCompletion).
export const COMPLETION = { FENCE: 1, READ: 2, READ_PART: 3 };
export const READ_CHUNK_BYTES = 4 << 20;
const HEADER_BYTES = 8;
const padded = (length) => (length + 3) & ~3;

// The HostLimits words uw_set_gpu takes, in its order (crates/uemulator-virgl/src/caps.rs); the
// renderer's feature bits (VirglRenderer.features) follow them as one more word.
export const LIMIT_PARAMETERS = [
  "MAX_TEXTURE_SIZE", "MAX_3D_TEXTURE_SIZE", "MAX_CUBE_MAP_TEXTURE_SIZE", "MAX_ARRAY_TEXTURE_LAYERS",
  "MAX_DRAW_BUFFERS", "MAX_SAMPLES", "MAX_VERTEX_ATTRIBS", "MAX_VERTEX_OUTPUT_COMPONENTS",
  "MAX_FRAGMENT_UNIFORM_BLOCKS", "MAX_UNIFORM_BLOCK_SIZE", "UNIFORM_BUFFER_OFFSET_ALIGNMENT",
  "MAX_TEXTURE_IMAGE_UNITS", "MIN_PROGRAM_TEXEL_OFFSET", "MAX_PROGRAM_TEXEL_OFFSET",
];
// What GLES 3.0 guarantees, for a host without a GL context (Node).
export const MINIMUM_LIMITS = [2048, 256, 2048, 256, 4, 4, 16, 64, 12, 16384, 256, 16, -8, 7];

// A ring is a SharedArrayBuffer: Int32 HEAD (where the writer writes next) and TAIL (where the
// reader reads next) as byte offsets into the data after RING_DATA_OFFSET, which wraps. One byte
// stays free so HEAD === TAIL means empty. Only whole records go in, but one may wrap.
const RING_HEAD = 0;
const RING_TAIL = 1;
const RING_DATA_OFFSET = 64;
// Above the 32 MiB the library queues before it stops the guest (gpu.rs's QUEUE_BYTES), so the
// emulator's side never holds back more than one batch.
export const COMMAND_RING_BYTES = 48 << 20;
// Readbacks come back here: room for four 1920x1080 RGBA frames. A readback goes in pieces
// (READ_CHUNK_BYTES), so one bigger than the ring still fits as the emulator drains it.
export const COMPLETION_RING_BYTES = 32 << 20;

export function createRing(bytes) {
  return new SharedArrayBuffer(RING_DATA_OFFSET + bytes);
}

export function openRing(buffer) {
  return {
    words: new Int32Array(buffer, 0, 2),
    data: new Uint8Array(buffer, RING_DATA_OFFSET),
    capacity: buffer.byteLength - RING_DATA_OFFSET,
  };
}

const used = (ring, head, tail) => (head - tail + ring.capacity) % ring.capacity;

function copyIn(ring, at, bytes) {
  const first = Math.min(bytes.length, ring.capacity - at);
  ring.data.set(bytes.subarray(0, first), at);
  if (first < bytes.length) ring.data.set(bytes.subarray(first), 0);
  return (at + bytes.length) % ring.capacity;
}

function copyOut(ring, at, out) {
  const first = Math.min(out.length, ring.capacity - at);
  out.set(ring.data.subarray(at, at + first));
  if (first < out.length) out.set(ring.data.subarray(0, out.length - first), first);
  return out;
}

// The Uint32 at byte `at` of a record in the ring, wherever the wrap falls.
function ringWord(ring, at) {
  const bytes = copyOut(ring, at % ring.capacity, new Uint8Array(4));
  return new DataView(bytes.buffer).getUint32(0, true);
}

// Copies whole records from `source` (a view on the module's memory) into the ring, as many as
// fit, and returns the bytes taken. A first record too big for the ring ever is dropped and
// counted as taken (`onDrop` hears of it): waiting for room would wait forever.
export function writeRecords(ring, source, onDrop) {
  const view = new DataView(source.buffer, source.byteOffset, source.byteLength);
  let head = Atomics.load(ring.words, RING_HEAD);
  const tail = Atomics.load(ring.words, RING_TAIL);
  let taken = 0;
  while (taken + HEADER_BYTES <= source.length) {
    const total = HEADER_BYTES + padded(view.getUint32(taken + 4, true));
    if (total > ring.capacity - 1) {
      onDrop?.(view.getUint32(taken, true), total);
      taken += total;
      continue;
    }
    if (total > ring.capacity - 1 - used(ring, head, tail)) break;
    head = copyIn(ring, head, source.subarray(taken, taken + total));
    taken += total;
  }
  Atomics.store(ring.words, RING_HEAD, head);
  Atomics.notify(ring.words, RING_HEAD);
  return Math.min(taken, source.length);
}

// Copies whole records into `out` and returns the bytes copied, or minus what the next record
// needs when it alone does not fit.
export function readRecords(ring, out) {
  const head = Atomics.load(ring.words, RING_HEAD);
  let tail = Atomics.load(ring.words, RING_TAIL);
  let copied = 0;
  while (tail !== head) {
    const total = HEADER_BYTES + padded(ringWord(ring, tail + 4));
    if (copied + total > out.length) {
      if (copied === 0) return -total;
      break;
    }
    copyOut(ring, tail, out.subarray(copied, copied + total));
    tail = (tail + total) % ring.capacity;
    copied += total;
  }
  Atomics.store(ring.words, RING_TAIL, tail);
  // The writer may be waiting for room (render.js waits on TAIL while completions are held).
  if (copied) Atomics.notify(ring.words, RING_TAIL);
  return copied;
}

// One completion's records: a READ bigger than READ_CHUNK_BYTES split as COMPLETION describes,
// anything else one record. Never a record larger than the completion ring.
export function encodeCompletion(kind, words, data = new Uint8Array(0)) {
  if (kind !== COMPLETION.READ || data.length <= READ_CHUNK_BYTES) return [encodeRecord(kind, words, data)];
  const records = [];
  for (let at = 0; at < data.length; at += READ_CHUNK_BYTES) {
    const last = at + READ_CHUNK_BYTES >= data.length;
    records.push(encodeRecord(last ? COMPLETION.READ : COMPLETION.READ_PART, words, data.subarray(at, at + READ_CHUNK_BYTES)));
  }
  return records;
}

// One record's bytes: `words` (Uint32) then `data`.
export function encodeRecord(kind, words, data = new Uint8Array(0)) {
  const length = words.length * 4 + data.length;
  const bytes = new Uint8Array(HEADER_BYTES + padded(length));
  const view = new DataView(bytes.buffer);
  view.setUint32(0, kind, true);
  view.setUint32(4, length, true);
  words.forEach((word, index) => view.setUint32(HEADER_BYTES + index * 4, word >>> 0, true));
  bytes.set(data, HEADER_BYTES + words.length * 4);
  return bytes;
}

// The records in `bytes`, as { kind, payload } views.
export function* splitRecords(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 0;
  while (at + HEADER_BYTES <= bytes.length) {
    const kind = view.getUint32(at, true);
    const length = view.getUint32(at + 4, true);
    yield { kind, payload: bytes.subarray(at + HEADER_BYTES, at + HEADER_BYTES + length) };
    at += HEADER_BYTES + padded(length);
  }
}
