// Tests of the JIT's compile worker (crates/uemulator-web/www/jit_compiler.js) and its queue, with a
// hand-made block in place of the library's: `node --test hack/wasm/test_jit_compiler.mjs`.
import assert from "node:assert/strict";
import { test } from "node:test";
import { Worker } from "node:worker_threads";
import { createColdBlocks, warmUpPays } from "../../crates/uemulator-web/www/jit_compiler.js";
import { QUEUE, createCompileQueue, createJitHost, openCompileQueue } from "../../crates/uemulator-web/www/jit_host.js";

// Where the "machine" keeps its Cpu, with a counter in its second word, and the module's bytes.
const CPU = 1024;
const COUNTER = 8;
const MODULE = 4096;
const SLOTS = 2048;

const leb = (value) => {
  const bytes = [];
  do {
    bytes.push((value & 0x7f) | (value > 0x7f ? 0x80 : 0));
    value >>>= 7;
  } while (value);
  return bytes;
};
const text = (string) => [string.length, ...new TextEncoder().encode(string)];
const section = (id, contents) => [id, ...leb(contents.length), ...contents];

// `(func (param $cpu i32) (result i64))` as `Code::enter_unless_warming` shapes a block: a null
// `cpu` goes to the end; any other adds 1 to its counter `adds` times.
function blockModule(adds) {
  const body = [0, 0x02, 0x40, 0x20, 0, 0x45, 0x0d, 0];
  for (let i = 0; i < adds; i++) {
    body.push(0x20, 0, 0x20, 0, 0x29, 0, COUNTER, 0x42, 1, 0x7c, 0x37, 0, COUNTER);
  }
  body.push(0x42, 1, 0x0f, 0x0b, 0x42, 0, 0x0b);
  return new Uint8Array([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, [1, 0x60, 1, 0x7f, 1, 0x7e]),
    ...section(2, [2, ...text("env"), ...text("memory"), 2, 0, 0, ...text("env"), ...text("table"), 1, 0x70, 0, 0]),
    ...section(3, [1, 0]),
    ...section(7, [1, ...text("0"), 0, 0]),
    ...section(10, [1, ...leb(body.length), ...body]),
  ]);
}

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

test("warming a block up on the worker does not touch the machine running it", async () => {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const table = new WebAssembly.Table({ initial: 4, element: "anyfunc" });
  const jit = createJitHost();
  jit.attach({ memory, __indirect_function_table: table });
  assert.equal(jit.host.host_jit_compile_worker(), 0);
  const queue = createCompileQueue();
  const worker = new Worker(new URL("./jit_compiler.mjs", import.meta.url), { workerData: queue });
  try {
    jit.useCompileQueue(queue);
    assert.equal(jit.host.host_jit_compile_worker(), 1);
    const header = new Int32Array(queue);
    while (!Atomics.load(header, QUEUE.STARTED)) await pause(1);

    // Many blocks, so that the worker is still warming some up while this thread runs them all.
    const adds = Array.from({ length: 200 }, (_, index) => 300 + index);
    const slots = [];
    for (const count of adds) {
      const bytes = blockModule(count);
      new Uint8Array(memory.buffer).set(bytes, MODULE);
      const ticket = jit.host.host_jit_submit(MODULE, bytes.length);
      assert.notEqual(ticket, -1);
      while (!jit.host.host_jit_ready(ticket)) await pause(0);
      assert.equal(jit.host.host_jit_compile(MODULE, bytes.length, SLOTS, 1, ticket), 0);
      slots.push(new Uint32Array(memory.buffer, SLOTS, 1)[0]);
    }
    new Uint8Array(memory.buffer).fill(0);
    const ROUNDS = 200;
    for (let round = 0; round < ROUNDS; round++) {
      for (const slot of slots) assert.equal(table.get(slot)(CPU), 1n);
    }
    const expected = new BigUint64Array(memory.buffer.byteLength / 8);
    expected[(CPU + COUNTER) / 8] = BigInt(ROUNDS * adds.reduce((sum, count) => sum + count));
    assert.deepEqual(new BigUint64Array(memory.buffer), expected);
  } finally {
    await worker.terminate();
  }
});

test("a module is ready only once the worker has finished it, also when the tickets wrap", () => {
  const LAST_TICKET = 0x7fffffff;
  for (const first of [0, 5, LAST_TICKET]) {
    const memory = new WebAssembly.Memory({ initial: 1 });
    const jit = createJitHost();
    jit.attach({ memory });
    // No worker: this thread stands in for it.
    const queue = createCompileQueue();
    const header = new Int32Array(queue);
    header[QUEUE.STARTED] = 1;
    header[QUEUE.FINISHED] = first;
    jit.useCompileQueue(queue);
    const tickets = [jit.host.host_jit_submit(MODULE, 8), jit.host.host_jit_submit(MODULE, 8)];
    const ready = () => tickets.map((ticket) => jit.host.host_jit_ready(ticket));
    assert.deepEqual(ready(), [0, 0]);
    Atomics.add(header, QUEUE.FINISHED, 1);
    assert.deepEqual(ready(), [1, 0]);
    Atomics.add(header, QUEUE.FINISHED, 1);
    assert.deepEqual(ready(), [1, 1]);
  }
});

test("only blocks the machine has installed and not released are warmed up", () => {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const table = new WebAssembly.Table({ initial: 4, element: "anyfunc" });
  const jit = createJitHost();
  jit.attach({ memory, __indirect_function_table: table });
  const buffer = createCompileQueue();
  const { header, blockStates } = openCompileQueue(buffer);
  header[QUEUE.STARTED] = 1;
  jit.useCompileQueue(buffer);
  const cold = createColdBlocks(blockStates);
  const bytes = blockModule(1);
  new Uint8Array(memory.buffer).set(bytes, MODULE);
  const submit = (name) => {
    const ticket = jit.host.host_jit_submit(MODULE, bytes.length);
    cold.add(name, 1, ticket, 0);
    header[QUEUE.READ] = header[QUEUE.WRITE];
    return ticket;
  };
  const install = (ticket) => {
    assert.equal(jit.host.host_jit_compile(MODULE, bytes.length, SLOTS, 1, ticket), 0);
    return new Uint32Array(memory.buffer, SLOTS, 1)[0];
  };

  const first = submit("first");
  assert.equal(cold.take(first + 1), null);
  assert.equal(cold.length, 1);
  const events = header[QUEUE.EVENTS];
  const firstSlot = install(first);
  assert.notEqual(header[QUEUE.EVENTS], events);

  // Released before its turn, as by a write to its page or by dropping the machine.
  jit.host.host_jit_release(install(submit("released")));
  const third = submit("third");
  assert.equal(cold.take(third + 1).block, "first");
  // The newest may still be installed, the released one is gone.
  assert.equal(cold.length, 1);
  jit.host.host_jit_release(firstSlot);
  // Never installed, and a later module is out.
  const last = submit("last");
  install(last);
  assert.equal(cold.take(last + 1).block, "last");
  assert.equal(cold.take(last + 1), null);
  assert.equal(cold.length, 0);
});

test("a machine with few cores warms nothing up", () => {
  assert.equal(warmUpPays(1), false);
  assert.equal(warmUpPays(2), false);
  assert.equal(warmUpPays(8), true);
});
