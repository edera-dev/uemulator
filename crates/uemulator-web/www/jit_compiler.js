// The compile worker of the library's WebAssembly JIT (see jit_host.js): takes block modules
// from the compile queue in order, compiles each one and keeps it alive for a while, so that the
// emulator's thread, making a module of the same bytes, gets V8's compiled code from its native
// module cache instead of compiling again.
//
// The page starts it (main.js): a worker started by the emulator's worker never runs in Chrome,
// whose thread is busy in `uw_run` from the start. hack/wasm/jit_compiler.mjs runs it under Node.

import {
  BLOCK_STATE, QUEUE, QUEUE_WRAP, TICKET_MASK, TRACKED_MODULES, alignRecord, blockStateIndex, openCompileQueue,
} from "./jit_host.js";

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
// can see; `baselineSize` is a line fitted to the 21,000 blocks of an Alpine boot on arm64. A wrong
// guess is harmless for one block, which is optimized at once or somewhat later, but fit the line
// again when what blocks look like changes (docs/plans/13-web.md): 13% too low for the median block
// had two in three optimized at once, and a boot take 25% more instructions.
const TIERING_BUDGET = 13_000_000;
// Less left makes blocks fast sooner and costs more CPU time on code that never gets hot: with 1
// million against 3, starting processes took 15% less time and an Alpine boot 20% more cycles, all
// threads together (docs/plans/13-web.md).
const BUDGET_LEFT = 1_000_000;
const baselineSize = (bodySize) => 3.84 * bodySize + 438;
// Blocks waiting to be warmed up, at most: each keeps its module alive. The newest go first, since
// the oldest have had the most time to warm up by themselves.
const MAX_COLD = 4096;
// Below this many cores nothing is warmed up. Not measured on such a machine: with all but about two
// of 18 cores kept busy a warm-up still never made anything slower. But it makes a boot take 1.5
// times the CPU cycles, and with few cores the emulator's thread (one, however many vCPUs the guest
// has), this one and the engine's own compile threads would share them.
const MIN_CORES_TO_WARM_UP = 4;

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

// Whether to warm blocks up on a machine with this many cores.
export const warmUpPays = (cores) => cores >= MIN_CORES_TO_WARM_UP;

// The compiled blocks that wait to be warmed up, by what the emulator's thread says of them in
// `blockStates` (jit_host.js, `BLOCK_STATE`). `next` is the ticket the next module will have.
export function createColdBlocks(blockStates) {
  // Oldest first.
  let cold = [];
  const stateOf = ({ ticket, index }, next) =>
    ((next - ticket) & TICKET_MASK) <= TRACKED_MODULES
      ? Atomics.load(blockStates, blockStateIndex(ticket, index))
      : BLOCK_STATE.RELEASED;
  return {
    add(block, size, ticket, index) {
      cold.push({ block, size, ticket, index });
    },
    trim(next) {
      if (cold.length <= MAX_COLD) return;
      cold = cold.filter((block) => stateOf(block, next) !== BLOCK_STATE.RELEASED);
      if (cold.length > MAX_COLD) cold = cold.slice(-MAX_COLD / 2);
    },
    // Takes out the newest block the emulator has installed, or returns null, and drops the
    // released ones it passes. The library has one module out at a time (`MAX_IN_FLIGHT`), so a
    // block still waiting when a later module is here never was installed: its page was written
    // first, say.
    take(next) {
      const newest = (next - 1) & TICKET_MASK;
      for (let at = cold.length - 1; at >= 0; at--) {
        const state = stateOf(cold[at], next);
        if (state === BLOCK_STATE.WAITING && cold[at].ticket === newest) continue;
        const [block] = cold.splice(at, 1);
        if (state === BLOCK_STATE.INSTALLED) return block;
      }
      return null;
    },
    get length() {
      return cold.length;
    },
  };
}

export function runJitCompiler(buffer, cores = globalThis.navigator?.hardwareConcurrency ?? 1) {
  const { header, blockStates, ring, view } = openCompileQueue(buffer);
  const warmsUp = warmUpPays(cores);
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
  const cold = createColdBlocks(blockStates);
  // Also the ticket of the module being compiled.
  let compiled = Atomics.load(header, QUEUE.FINISHED) & TICKET_MASK;
  let read = Atomics.load(header, QUEUE.READ);
  Atomics.store(header, QUEUE.STARTED, 1);
  for (;;) {
    // Read before looking for work, so that whatever comes after the look ends the wait.
    const events = Atomics.load(header, QUEUE.EVENTS);
    if (read === Atomics.load(header, QUEUE.WRITE)) {
      const next = cold.take(compiled);
      if (next) {
        running.set(0, next.block);
        run(Math.ceil((TIERING_BUDGET - BUDGET_LEFT) / baselineSize(next.size)));
      } else {
        Atomics.wait(header, QUEUE.EVENTS, events);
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
        if (warmsUp) cold.add(block, sizes[index], compiled, index);
      });
      cold.trim((compiled + 1) & TICKET_MASK);
      kept[compiled % KEEP_MODULES] = module;
    } catch {
      // The emulator's thread will find out for itself, and interpret these blocks.
    }
    compiled = (compiled + 1) & TICKET_MASK;
    Atomics.add(header, QUEUE.FINISHED, 1);
  }
}

if (typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope) {
  onmessage = ({ data }) => runJitCompiler(data.queue);
}
