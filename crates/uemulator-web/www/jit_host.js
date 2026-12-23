// The host half of the library's WebAssembly JIT (crates/uemulator/src/jit/wasm.rs). The library
// generates modules of one or more block functions and hands the bytes to `host_jit_compile`,
// which instantiates them against the emulator's own memory and returns the table slots the
// functions now occupy; Rust calls a block through its slot as a plain function pointer. A block
// module calls the functions it needs (the library's helpers, the chain stubs) through the table,
// which it imports as `env.table`, where the engine frees such an instance (`tableImportsFreed`);
// an older V8 (Node 22) never does, so there it imports them instead, from the module "slot",
// each under its table slot number (`slotImports`; jit/wasm_encode.rs, `module_of_functions`).
//
// With a compile worker (jit_compiler.js, sharing a compile queue with us) the library first
// hands a module to `host_jit_submit` and keeps interpreting the block until `host_jit_ready`
// says the worker is done. The worker compiled the very same bytes, so V8 finds them in its
// process-wide native module cache when `host_jit_compile` makes the module here, compiled code
// included: the emulator's thread pays a few microseconds instead of ~38 a block
// (docs/plans/13-web.md). Engines without such a cache would compile everything twice, so the
// queue is only used on V8.
//
// Also loaded by hack/wasm/run-wasi.mjs, so it must not touch anything a worker has and Node lacks.

// Slots appended to the table at a time. Growing is cheap but not free, and a boot adds thousands.
const TABLE_GROW_STEP = 4096;
const COMPILE_OK = 0;
const COMPILE_FAILED = -1;
const NO_TICKET = -1;

// What a block module's import of slot 0 gets. The library names slot 0 for a function it does
// not generate calls to (no chaining, or the probe modules), so this is never called.
function unboundImport() {
  throw new WebAssembly.RuntimeError("uemulator: a JIT block called an import it does not have");
}

// The "slot" import module: import "N" is what table slot N holds. Read when a module is
// instantiated, not cached: a slot given back (a dropped machine's stubs) holds another function
// later.
function slotImports(table) {
  return new Proxy({}, { get: (_, name) => (name === "0" ? unboundImport : table.get(Number(name))) });
}

// The compile queue: a SharedArrayBuffer of `QUEUE_HEADER_WORDS` Int32 words, the block states
// (`BLOCK_STATE`) and a byte ring of modules the worker reads in order. Each record is its length (an Int32) and its bytes,
// padded to 4; a length of `QUEUE_WRAP` sends the reader back to the ring's start. The writer
// never fills the ring completely (`WRITE == READ` means empty), and a module that does not fit
// is compiled by the emulator's thread instead.
export const QUEUE = {
  // Ring offset where the next record goes.
  WRITE: 0,
  // Ring offset of the next record the worker reads.
  READ: 1,
  // Set by the worker once it runs: until then nothing is handed to it.
  STARTED: 2,
  // Modules the worker has finished, in order: ticket t is done once this exceeds t.
  FINISHED: 3,
  // Goes up, with a wake-up, when the worker may have something to do: a module was queued or
  // installed. The worker waits on this word.
  EVENTS: 4,
};
export const QUEUE_HEADER_WORDS = 8;
// What became of each block of the last `TRACKED_MODULES` modules, a byte each (`BLOCK_STATE`) at
// `blockStateIndex`, between the header and the ring: the worker warms up only blocks the guest can
// still run. A stale byte costs a warm-up or the lack of one, nothing else.
export const BLOCK_STATE = { WAITING: 0, INSTALLED: 1, RELEASED: 2 };
export const TRACKED_MODULES = 4096;
// At least `MAX_BATCH_BLOCKS` in jit/wasm.rs.
const BLOCKS_PER_MODULE = 64;
export const blockStateIndex = (ticket, block) => (ticket % TRACKED_MODULES) * BLOCKS_PER_MODULE + block;
const BLOCK_STATES_START = QUEUE_HEADER_WORDS * 4;
const RING_START = BLOCK_STATES_START + TRACKED_MODULES * BLOCKS_PER_MODULE;

// The parts of a queue made by `createCompileQueue`.
export function openCompileQueue(buffer) {
  return {
    header: new Int32Array(buffer, 0, QUEUE_HEADER_WORDS),
    blockStates: new Uint8Array(buffer, BLOCK_STATES_START, RING_START - BLOCK_STATES_START),
    ring: new Uint8Array(buffer, RING_START),
    view: new DataView(buffer, RING_START),
  };
}
export const QUEUE_WRAP = -1;
const QUEUE_RING_BYTES = 8 << 20;
const RECORD_HEADER_BYTES = 4;
// A ticket the worker has not finished after this long is reported ready anyway: the emulator's
// thread then compiles the module itself (or waits for V8 to finish the worker's compile of it)
// rather than interpret the block indefinitely.
const READY_TIMEOUT_MS = 250;
export const TICKET_MASK = 0x7fffffff;
// When each recent ticket was handed out, by ticket modulo this. The library has at most a few
// tickets out at a time (`MAX_IN_FLIGHT` in jit/wasm.rs), so older ones are never asked about.
const SUBMIT_TIMES = 1024;

export const alignRecord = (length) => (length + 3) & ~3;

export function createCompileQueue() {
  return new SharedArrayBuffer(RING_START + QUEUE_RING_BYTES);
}

// Whether a compile worker pays here: V8 shares compiled modules across threads by their bytes.
export function compileWorkerHelps() {
  return Boolean(globalThis.process?.versions?.v8) || /\bChrom(e|ium)\//.test(globalThis.navigator?.userAgent ?? "");
}

// Whether blocks may chain through the tail-calling stubs (`allowChaining`). Not in Safari
// outside macOS: JavaScriptCore on an iPad compiles the stubs and then crashes the tab the first
// time a block chains (docs/plans/28-apple.md, "WebKitEngine on devices"). Every iOS and iPadOS
// browser is Safari's WebKit underneath, and iPadOS Safari says it is a Mac, so a "Macintosh" with
// a touch screen is an iPad. The simulator matches too and runs unchained, which costs only speed.
export function chainingWorks() {
  const agent = globalThis.navigator?.userAgent ?? "";
  if (/\b(iPhone|iPad|iPod)\b/.test(agent)) return false;
  return !(/\bMacintosh\b/.test(agent) && (globalThis.navigator?.maxTouchPoints ?? 0) > 1);
}

// Whether the engine frees an instance that imports a table once nothing else holds it. V8 12.4
// (Node 22, Chrome 124) keeps every one alive with the table, and a table-sized copy of its
// dispatch table each; V8 13.6 (Node 24, Chrome 136) shares one and frees them. Versions between
// were not tried, so they count as old. Other engines import it, as they did before the check:
// the other way (fourteen function imports a module, and a tail call through the dispatcher for
// every linked exit) made the Alpine boot 6% slower under Node 24.
const V8_SHARED_DISPATCH_TABLES = [13, 6];
const CHROME_SHARED_DISPATCH_TABLES = 136;
export function tableImportsFreed() {
  const v8 = globalThis.process?.versions?.v8;
  if (v8) {
    const [major, minor] = v8.split(".").map(Number);
    const [wantMajor, wantMinor] = V8_SHARED_DISPATCH_TABLES;
    return major > wantMajor || (major === wantMajor && minor >= wantMinor);
  }
  const chrome = /\bChrom(?:e|ium)\/(\d+)/.exec(globalThis.navigator?.userAgent ?? "");
  return chrome ? Number(chrome[1]) >= CHROME_SHARED_DISPATCH_TABLES : true;
}

export function createJitHost() {
  let exports = null;
  // Slots handed out so far, and the ones given back. The first slots of the table are the
  // function pointers the Rust module put there itself; blocks start after them.
  let nextSlot = 0;
  const freeSlots = [];
  let queue = null;
  let chaining = true;
  let imports = null;
  // The ticket and number of each block from a queued module, by its table slot.
  const queuedBlocks = new Map();

  function wakeWorker() {
    Atomics.add(queue.header, QUEUE.EVENTS, 1);
    Atomics.notify(queue.header, QUEUE.EVENTS);
  }

  function allocateSlot(table) {
    if (nextSlot === 0) nextSlot = table.length;
    let slot = freeSlots.pop();
    if (slot === undefined) {
      if (nextSlot >= table.length) table.grow(TABLE_GROW_STEP);
      slot = nextSlot++;
    }
    return slot;
  }

  const host = {
    // `ptr`/`len` locate the module's bytes in the emulator's memory; its exports "0" to
    // `count - 1` go into table slots whose numbers are written to `slotsPtr` (u32 each).
    // Returns 0, or -1 if the engine rejected the module (a bug in the generator; the library
    // then interprets those blocks). `ticket` is what `host_jit_submit` returned for it, or -1.
    host_jit_compile(ptr, len, slotsPtr, count, ticket) {
      const { memory, __indirect_function_table: table } = exports;
      try {
        // Copied out: the memory may grow (and move its buffer) before the engine is done with it,
        // and a view on shared memory is not accepted everywhere.
        // `>>> 0`: a pointer past 2 GiB of module memory arrives as a negative i32.
        const bytes = new Uint8Array(memory.buffer, ptr >>> 0, len).slice();
        imports ??= { env: { memory, table }, slot: slotImports(table) };
        const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), imports);
        const slots = new Uint32Array(memory.buffer, slotsPtr >>> 0, count);
        for (let index = 0; index < count; index++) {
          const slot = allocateSlot(table);
          table.set(slot, instance.exports[index]);
          slots[index] = slot;
          if (queue && ticket !== NO_TICKET) {
            queuedBlocks.set(slot, { ticket, index });
            Atomics.store(queue.blockStates, blockStateIndex(ticket, index), BLOCK_STATE.INSTALLED);
          }
        }
        if (queue && ticket !== NO_TICKET) wakeWorker();
        return COMPILE_OK;
      } catch (error) {
        host.lastError = error;
        return COMPILE_FAILED;
      }
    },
    // The library dropped a block (its page was written, or the cache made room): empty its slot
    // so the engine can free the instance once every block of its module is gone, and hand the
    // slot out again.
    host_jit_release(slot) {
      exports.__indirect_function_table.set(slot, null);
      freeSlots.push(slot);
      const block = queuedBlocks.get(slot);
      if (!block) return;
      queuedBlocks.delete(slot);
      // An older module's bytes are another module's by now.
      if (((queue.submitted - block.ticket) & TICKET_MASK) <= TRACKED_MODULES) {
        Atomics.store(queue.blockStates, blockStateIndex(block.ticket, block.index), BLOCK_STATE.RELEASED);
      }
    },
    host_jit_table_imports_freed() {
      return tableImportsFreed() ? 1 : 0;
    },
    // Whether blocks may tail-call each other through the chain stubs (`Jit::new`).
    host_jit_chaining() {
      return chaining ? 1 : 0;
    },
    // Whether modules go to a compile worker, which warms the blocks up (jit_compiler.js). Asked
    // once, before the machine runs; the worker may start later.
    host_jit_compile_worker() {
      return queue ? 1 : 0;
    },
    // Copies the module into the compile queue. Returns its ticket, or -1 when there is no
    // worker (yet) or no room: the library then compiles it at once.
    host_jit_submit(ptr, len) {
      if (!queue || !Atomics.load(queue.header, QUEUE.STARTED)) return NO_TICKET;
      const record = RECORD_HEADER_BYTES + alignRecord(len);
      const size = queue.ring.length;
      const read = Atomics.load(queue.header, QUEUE.READ);
      let write = queue.write;
      // Leave the last 4 bytes before `read` free, so a full ring never looks empty.
      if (write >= read) {
        if (write + record > size - (read === 0 ? RECORD_HEADER_BYTES : 0)) {
          if (record >= read) return NO_TICKET;
          queue.view.setInt32(write, QUEUE_WRAP, true);
          write = 0;
        }
      } else if (write + record >= read) {
        return NO_TICKET;
      }
      queue.view.setInt32(write, len, true);
      queue.ring.set(new Uint8Array(exports.memory.buffer, ptr >>> 0, len), write + RECORD_HEADER_BYTES);
      write = (write + record) % size;
      const ticket = queue.submitted;
      const states = blockStateIndex(ticket, 0);
      queue.blockStates.fill(BLOCK_STATE.WAITING, states, states + BLOCKS_PER_MODULE);
      queue.write = write;
      Atomics.store(queue.header, QUEUE.WRITE, write);
      wakeWorker();
      queue.submitted = (queue.submitted + 1) & TICKET_MASK;
      queue.submittedAt[ticket % SUBMIT_TIMES] = performance.now();
      return ticket;
    },
    host_jit_ready(ticket) {
      if (!queue) return 1;
      const finished = Atomics.load(queue.header, QUEUE.FINISHED);
      // Both count up from 0 and wrap together; a ticket is done once it is behind `finished`. 0
      // behind is the module the worker has now: taking it for done has this thread compile it too.
      const behind = (finished - ticket) & TICKET_MASK;
      if (behind !== 0 && behind <= TICKET_MASK >>> 1) return 1;
      return performance.now() - queue.submittedAt[ticket % SUBMIT_TIMES] > READY_TIMEOUT_MS ? 1 : 0;
    },
  };

  return {
    host,
    // Call with the emulator's instance exports before anything runs.
    attach(instanceExports) {
      exports = instanceExports;
    },
    // `false` keeps blocks from chaining: every block returns to the run loop. For an engine
    // that compiles tail calls and then crashes running them, which no probe survives
    // (`chainingWorks`).
    allowChaining(allowed) {
      chaining = allowed;
    },
    // Hand modules to the compile worker reading `buffer` (`createCompileQueue`) from now on.
    useCompileQueue(buffer) {
      if (!buffer || !compileWorkerHelps()) return;
      const parts = openCompileQueue(buffer);
      queue = {
        ...parts,
        write: Atomics.load(parts.header, QUEUE.WRITE),
        submitted: Atomics.load(parts.header, QUEUE.FINISHED) & TICKET_MASK,
        submittedAt: new Float64Array(SUBMIT_TIMES),
      };
    },
  };
}
