// The compile worker of the library's WebAssembly JIT (see jit_host.js): takes block modules
// from the compile queue in order, compiles each one and keeps it alive for a while, so that the
// emulator's thread, making a module of the same bytes, gets V8's compiled code from its native
// module cache instead of compiling again.
//
// The page starts it (main.js): a worker started by the emulator's worker never runs in Chrome,
// whose thread is busy in `uw_run` from the start. hack/wasm/jit_compiler.mjs runs it under Node.

import { QUEUE, QUEUE_HEADER_WORDS, QUEUE_WRAP, alignRecord } from "./jit_host.js";

const RECORD_HEADER_BYTES = 4;
// Modules kept alive after they are compiled. The cache holds a module only while someone does;
// the emulator's thread has at most `MAX_IN_FLIGHT` (jit/wasm.rs, 1) of ours out at a time, and
// past this many behind it would just compile them itself. More would only keep dead code alive.
const KEEP_MODULES = 16;
// A block called with this `Cpu` pointer goes straight to its end and returns, after V8 has
// compiled it (it compiles lazily, on the first call); `Code::enter_unless_warming` in
// jit/wasm_encode.rs. The engine compiles the code the same whatever the imports are bound to, so
// the emulator's thread still finds it in the cache.
const NULL_CPU = 0;
// V8 optimizes a function once its runs have used up a budget, 13 million bytes of machine code
// run through (`--wasm-tiering-budget`), which belongs to the module and is shared by its
// instances on every thread, as the code is. That is thousands of runs of a block, all in
// baseline code, and most blocks of a guest that starts many short programs never get there. So
// once a block is compiled this thread, when it has nothing to compile, uses up most of the
// budget with runs that only enter and leave it; the emulator's own runs of the block then use
// up the rest. How much a run takes is the size of the block's baseline code, which nothing here
// can see; `baselineSize` fits the 25,000 blocks of an Alpine boot on arm64, nine in ten of them
// within 19%. A wrong guess is harmless: the block is optimized at once, or somewhat later.
const TIERING_BUDGET = 13_000_000;
const BUDGET_LEFT = 3_000_000;
const baselineSize = (bodySize) => 3.25 * bodySize + 390;
// Blocks waiting to be warmed up, at most: each keeps its module alive. The newest go first, since
// the oldest have had the most time to warm up by themselves.
const MAX_COLD = 4096;

// `(module (import "env" "blocks" (table 1 funcref))
//    (func (export "run") (param $count i32)
//      (loop (drop (call_indirect (param i32) (result i64) (i32.const 0) (i32.const 0)))
//        (br_if 0 (local.tee $count (i32.sub (local.get $count) (i32.const 1)))))))`
// Calls the block in slot 0 `count` times with a null `Cpu`: a call from JavaScript costs ten times
// as much.
// prettier-ignore
const RUNNER = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x0a, 0x02, 0x60, 0x01, 0x7f, 0x01, 0x7e, 0x60, 0x01, 0x7f, 0x00,
  0x02, 0x10, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x06, 0x62, 0x6c, 0x6f, 0x63, 0x6b, 0x73, 0x01, 0x70, 0x00, 0x01,
  0x03, 0x02, 0x01, 0x01,
  0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00, 0x00,
  0x0a, 0x18, 0x01, 0x16, 0x00, 0x03, 0x40, 0x41, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x1a,
  0x20, 0x00, 0x41, 0x01, 0x6b, 0x22, 0x00, 0x0d, 0x00, 0x0b, 0x0b,
]);

function stop() {
  throw new WebAssembly.RuntimeError("no block calls anything here");
}

const CODE_SECTION = 10;

// The sizes of the function bodies of a module, in order.
function bodySizes(bytes) {
  let at = 8; // past the magic number and the version
  const number = () => {
    let value = 0;
    for (let shift = 0; ; shift += 7) {
      const byte = bytes[at++];
      value |= (byte & 0x7f) << shift;
      if (byte < 0x80) return value;
    }
  };
  while (at < bytes.length) {
    const section = bytes[at++];
    const size = number();
    if (section !== CODE_SECTION) {
      at += size;
      continue;
    }
    return Array.from({ length: number() }, () => {
      const body = number();
      at += body;
      return body;
    });
  }
  return [];
}

export function runJitCompiler(buffer) {
  const header = new Int32Array(buffer, 0, QUEUE_HEADER_WORDS);
  const ring = new Uint8Array(buffer, QUEUE_HEADER_WORDS * 4);
  const view = new DataView(buffer, QUEUE_HEADER_WORDS * 4);
  const imports = {
    env: {
      memory: new WebAssembly.Memory({ initial: 1 }),
      table: new WebAssembly.Table({ initial: 1, element: "anyfunc" }),
    },
    // Whatever a block imports (jit_host.js, `slotImports`).
    slot: new Proxy({}, { get: () => stop }),
  };
  const running = new WebAssembly.Table({ initial: 1, element: "anyfunc" });
  const { run } = new WebAssembly.Instance(new WebAssembly.Module(RUNNER), { env: { blocks: running } }).exports;
  const kept = new Array(KEEP_MODULES);
  // Compiled blocks not warmed up yet, with the sizes of their bodies.
  const cold = [];
  let compiled = 0;
  let read = Atomics.load(header, QUEUE.READ);
  Atomics.store(header, QUEUE.STARTED, 1);
  for (;;) {
    const write = Atomics.load(header, QUEUE.WRITE);
    if (read === write) {
      const next = cold.pop();
      if (next) {
        running.set(0, next.block);
        run(Math.ceil((TIERING_BUDGET - BUDGET_LEFT) / baselineSize(next.size)));
      } else {
        Atomics.wait(header, QUEUE.WRITE, write);
      }
      continue;
    }
    const length = view.getInt32(read, true);
    if (length === QUEUE_WRAP) {
      read = 0;
      Atomics.store(header, QUEUE.READ, read);
      continue;
    }
    const bytes = ring.slice(read + RECORD_HEADER_BYTES, read + RECORD_HEADER_BYTES + length);
    read = (read + RECORD_HEADER_BYTES + alignRecord(length)) % ring.length;
    // The writer may reuse the space now: the bytes are copied.
    Atomics.store(header, QUEUE.READ, read);
    try {
      const module = new WebAssembly.Module(bytes);
      const instance = new WebAssembly.Instance(module, imports);
      const sizes = bodySizes(bytes);
      Object.values(instance.exports).forEach((block, index) => {
        block(NULL_CPU);
        cold.push({ block, size: sizes[index] });
      });
      if (cold.length > MAX_COLD) cold.splice(0, cold.length - MAX_COLD / 2);
      kept[compiled % KEEP_MODULES] = module;
    } catch {
      // The emulator's thread will find out for itself, and interpret these blocks.
    }
    compiled++;
    Atomics.add(header, QUEUE.FINISHED, 1);
  }
}

if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) {
  onmessage = ({ data }) => runJitCompiler(data.queue);
}
