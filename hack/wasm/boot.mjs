// Boots a Linux kernel on the browser build (target/web/uemulator_web.wasm) under Node: the same
// module and the same host imports as www/worker.js, with the console on stdout. For measuring
// and for checking the WebAssembly JIT against a real guest without a browser.
//
//   node hack/wasm/boot.mjs [--kernel K] [--initrd I] [--disk D [--overlay O]]... [--cdrom ISO]... [--cmdline S] [--memory MiB]
//                           [--firmware none|uefi|bios] [--cpus N] [--iommu] [--tpm] [--secure-boot] [--no-acpi] [--serial] [--reboot]
//                           [--nvram FILE] [--suspend-to FILE] [--resume-from FILE]
//                           [--jit-cache FILE [--jit-cache-size MIB]]
//                           [--hypervisor XEN [--hypervisor-cmdline S]]
//                           [--gpu] [--no-jit] [--no-compile-worker] [--debug] [--wasm FILE] [--until TEXT]
//                           [--seconds N] [--mark TEXT]... [--keys TEXT [--keys-after TEXT]] [--report SECONDS]
//
// --disk is a raw or udisk image (a file, or an http(s) URL served with range requests) attached
// the way the page attaches one: read on demand, writes kept in memory. --cdrom attaches an
// image read-only, as the page attaches an ISO. Both repeat; the drives are vda, vdb, ... with
// every --disk before every --cdrom. --overlay keeps the writes of the --disk in the same place
// in FILE instead, a udisk overlay over it made on first use, the way the page keeps them in
// OPFS (`uw_add_persistent_disk`, www/overlays.js): a second run with the same --overlay sees
// them. --cmdline is appended to the library's default command line, as on the page. --firmware uefi reads
// target/web/uemulator-firmware.bin (hack/web.sh builds it) and boots the kernel through it, or the
// disk when there is no kernel. --debug turns on the library's debug mode: on exit the state dump,
// with the JIT's counters and the instructions that went through the interpreter, goes to stderr
// (it costs time; do not measure with it). --no-compile-worker compiles the JIT's modules on the
// emulator's thread, as engines other than V8 do (www/jit_host.js); `compile=` is the time that
// thread spent instantiating them either way. --wasm boots another build of the module, for comparing
// two builds (with --firmware uefi the firmware image is looked for next to it). --hypervisor
// boots Xen (xen.gz, xen or xen.efi) through the UEFI firmware with the kernel as its dom0, as the
// page does; --cmdline is then dom0's and --hypervisor-cmdline Xen's (empty: the library's default).
//
// --nvram keeps the machine's key-value store (UEFI variables, Secure Boot keys, TPM state) in
// FILE, the format of a named machine's nvram.kv, the way the Apple app's WebKit engine keeps one
// (uw_set_nvram): read whole at the start, written back at an offset, and replaced through
// FILE.tmp and a rename. Without it the store lasts one run.
//
// --jit-cache keeps the JIT's persistent cache in FILE (uw_set_jit_cache,
// docs/plans/40-jit-persistence.md): read at the start, replaced through FILE.tmp and a rename
// when the run ends and every 30 s while it runs. --jit-cache-size caps it (default 128 MiB, 0
// turns it off). The library logs its counters at the end of the run ("log: jit cache: ...").
//
// --suspend-to makes the end of the run (--until's text, or --seconds) a suspend to FILE instead
// of a stop; --resume-from resumes the machine suspended to FILE instead of booting it, and
// deletes FILE once it runs (`uw_set_snapshots`, docs/plans/29-snapshots.md). The file is the
// format `uemulator advanced boot --suspend-to` writes, so a machine moves between the native
// build and this one.
//
// --gpu gives the machine a screen and a 3D GPU (uw_set_gpu, with GLES 3.0's minimum limits)
// whose commands go to the page's renderer, uemulator_render_web.wasm from next to the module
// (www/virgl.js), here on www/gl.js's null context: it decodes, translates and makes every GL
// call, draws nothing, and logs its warnings and each scanout to stderr. A guest's virgl traffic
// and its fences without a browser (docs/plans/25-gpu-3d.md).
//
// Stops when TEXT shows up on the console or after N seconds, and prints the wall time and what the
// JIT host did to stderr. --mark prints the time since the start when its text first shows up, for
// timing the stages of a boot. --keys types TEXT on the console (JSON string escapes: "\r" is Enter)
// once --keys-after's text has shown up, or at once: a boot loader menu that waits for a key.
// --reboot restarts the machine when the guest resets it, as the page can, instead of ending the run.
// --report prints the same numbers every SECONDS while it runs, with the length of the function
// table the JIT's blocks occupy: whether a long run's memory stays bounded.
import {
  closeSync, existsSync, fstatSync, fsyncSync, openSync, readFileSync, readSync, realpathSync, renameSync,
  unlinkSync, writeSync,
} from "node:fs";
import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";
import { parseArgs } from "node:util";
import { createCompileQueue, createJitHost } from "../../crates/uemulator-web/www/jit_host.js";
import { EXIT_NAMES, FIRMWARE, OPTION, STOP } from "../../crates/uemulator-web/www/protocol.js";
import {
  COMPLETION, LIMIT_PARAMETERS, MINIMUM_LIMITS, RECORD_NAMES, encodeRecord, splitRecords,
} from "../../crates/uemulator-web/www/gpu.js";
import { createNullContext } from "../../crates/uemulator-web/www/gl.js";
import { EVENT, VirglRenderer } from "../../crates/uemulator-web/www/virgl.js";

const { values } = parseArgs({
  options: {
    kernel: { type: "string" },
    initrd: { type: "string" },
    disk: { type: "string", multiple: true, default: [] },
    cdrom: { type: "string", multiple: true, default: [] },
    overlay: { type: "string", multiple: true, default: [] },
    cmdline: { type: "string", default: "earlycon=uart8250,io,0x3f8" },
    memory: { type: "string", default: "256" },
    cpus: { type: "string", default: "1" },
    firmware: { type: "string", default: "none" },
    iommu: { type: "boolean", default: false },
    tpm: { type: "boolean", default: false },
    "secure-boot": { type: "boolean", default: false },
    "no-acpi": { type: "boolean", default: false },
    serial: { type: "boolean", default: false },
    reboot: { type: "boolean", default: false },
    nvram: { type: "string" },
    "jit-cache": { type: "string" },
    "jit-cache-size": { type: "string", default: "128" },
    "suspend-to": { type: "string" },
    "resume-from": { type: "string" },
    hypervisor: { type: "string" },
    "hypervisor-cmdline": { type: "string", default: "" },
    wasm: { type: "string", default: new URL("../../target/web/uemulator_web.wasm", import.meta.url).pathname },
    gpu: { type: "boolean", default: false },
    "no-jit": { type: "boolean", default: false },
    "no-compile-worker": { type: "boolean", default: false },
    debug: { type: "boolean", default: false },
    until: { type: "string" },
    seconds: { type: "string", default: "120" },
    quiet: { type: "boolean", default: false },
    mark: { type: "string", multiple: true, default: [] },
    keys: { type: "string" },
    "keys-after": { type: "string" },
    report: { type: "string" },
  },
});
if (!values.kernel && !values.disk.length && !values.cdrom.length) throw new Error("--kernel, --disk or --cdrom is required");

const start = performance.now();
const deadline = start + Number(values.seconds) * 1000;
const reportEveryMs = values.report === undefined ? Infinity : Number(values.report) * 1000;
let nextReport = start + reportEveryMs;
let wasm;
let seen = "";
let found = false;
// The snapshot files' descriptors, opened at the first write or read.
let snapshotOut = null;
let snapshotIn = null;
let compileMs = 0;
let compiled = 0;
const decoder = new TextDecoder();
const jit = createJitHost();
// Pointers arrive as signed i32: `>>> 0` makes the ones past 2 GiB of module memory positive.
const bytes = (ptr, len) => new Uint8Array(wasm.memory.buffer, ptr >>> 0, len);
const sleeper = new Int32Array(new SharedArrayBuffer(4));
const marks = values.mark.map((text) => ({ text, at: undefined }));
let pendingKeys = values.keys === undefined ? undefined : new TextEncoder().encode(JSON.parse(`"${values.keys}"`));
let keysArmed = values["keys-after"] === undefined;

// Completion records the renderer produced, until the module asks for them.
let gpuCompletions = [];
const gpuLog = (text) => console.error(`gpu: ${text}`);
let gpuFences = 0;
let gpuReads = 0;
// Records handed to the renderer, by kind (gpu.js's RECORD).
const gpuRecords = new Map();
// Loaded below, once the arguments are known.
let gpuRenderer = null;

function gpuHandle(records) {
  for (const { kind } of splitRecords(records)) gpuRecords.set(kind, (gpuRecords.get(kind) ?? 0) + 1);
  const input = gpuRenderer.input(records.length);
  input.set(records);
  gpuRenderer.handle(input, records.length);
  for (const { kind, words } of gpuRenderer.takeDisplayEvents()) {
    if (kind === EVENT.SCANOUT) gpuLog(`scanout ${words[0]} ${words[1] ? "on" : "off"} ${words[4]}x${words[5]}`);
  }
  const completions = gpuRenderer.takeCompletions();
  for (const { kind } of splitRecords(completions)) {
    if (kind === COMPLETION.FENCE) gpuFences++;
    else if (kind === COMPLETION.READ) gpuReads++;
  }
  if (completions.length) gpuCompletions.push(...[...splitRecords(completions)].map(({ kind, payload }) => encodeRecord(kind, [], payload)));
}

const megabytes = (bytes) => (bytes / 2 ** 20).toFixed(0);
function report() {
  const seconds = ((performance.now() - start) / 1000).toFixed(0);
  console.error(
    `report: t=${seconds}s modules=${compiled} compile=${compileMs.toFixed(0)}ms ` +
      `rss=${megabytes(process.memoryUsage().rss)}MiB table=${wasm.__indirect_function_table.length}`,
  );
}

const host = {
  ...jit.host,
  host_jit_compile(...module) {
    const before = performance.now();
    const status = jit.host.host_jit_compile(...module);
    compileMs += performance.now() - before;
    compiled++;
    if (status < 0) console.error("jit: module refused:", jit.host.lastError);
    return status;
  },
  host_output(ptr, len) {
    const text = decoder.decode(bytes(ptr, len));
    if (!values.quiet) process.stdout.write(text);
    seen = (seen + text).slice(-4096);
    if (values.until && seen.includes(values.until)) found = true;
    if (!keysArmed && seen.includes(values["keys-after"])) keysArmed = true;
    for (const mark of marks) {
      if (mark.at === undefined && seen.includes(mark.text)) {
        mark.at = performance.now() - start;
        console.error(`\nmark ${(mark.at / 1000).toFixed(2)}s ${JSON.stringify(mark.text)}`);
      }
    }
  },
  host_input(ptr, cap) {
    if (!keysArmed || !pendingKeys?.length) return 0;
    const count = Math.min(cap, pendingKeys.length);
    bytes(ptr, count).set(pendingKeys.subarray(0, count));
    pendingKeys = pendingKeys.subarray(count);
    return count;
  },
  host_resize: () => 0,
  // No screen here: nothing to draw and no keyboard or pointer events.
  host_input_events: () => 0,
  host_frame_ready: () => 0,
  host_frame() {},
  host_cursor() {},
  host_gpu_send(ptr, len) {
    gpuHandle(bytes(ptr, len));
    return len;
  },
  host_gpu_receive(ptr, capacity) {
    let copied = 0;
    while (gpuCompletions.length) {
      const record = gpuCompletions[0];
      if (copied + record.length > capacity) return copied || -record.length;
      bytes(ptr + copied, record.length).set(record);
      copied += record.length;
      gpuCompletions.shift();
    }
    return copied;
  },
  // No network here (hack/wasm/segment.mjs boots machines on a shared segment).
  host_net_recv: () => 0,
  host_net_send() {},
  host_net_flush() {},
  host_net_serving: () => 0,
  host_net_status() {},
  host_wisp_recv: () => -1,
  host_wisp_send() {},
  host_wisp_flush() {},
  host_wisp_status() {},
  host_should_stop: () => {
    const now = performance.now();
    if (now >= nextReport) {
      report();
      nextReport = now + reportEveryMs;
    }
    if (!found && now <= deadline) return 0;
    return values["suspend-to"] ? STOP.SUSPEND : STOP.STOP;
  },
  host_snapshot_write(ptr, len) {
    snapshotOut ??= openSync(`${values["suspend-to"]}.tmp`, "w");
    writeSync(snapshotOut, bytes(ptr, len), 0, len);
    return 0;
  },
  host_snapshot_finish() {
    snapshotOut ??= openSync(`${values["suspend-to"]}.tmp`, "w");
    fsyncSync(snapshotOut);
    closeSync(snapshotOut);
    renameSync(`${values["suspend-to"]}.tmp`, values["suspend-to"]);
    return 0;
  },
  host_snapshot_read(ptr, capacity) {
    snapshotIn ??= openSync(values["resume-from"], "r");
    return readSync(snapshotIn, bytes(ptr, capacity), 0, capacity, null);
  },
  host_snapshot_consumed() {
    closeSync(snapshotIn);
    unlinkSync(values["resume-from"]);
    return 0;
  },
  host_idle: () => Atomics.wait(sleeper, 0, 0, 1),
  host_random(ptr, len) {
    crypto.getRandomValues(bytes(ptr, len));
  },
  host_now_ms: () => performance.now(),
  host_log: (ptr, len) => console.error("log:", decoder.decode(bytes(ptr, len))),
  // Only an --overlay's source takes writes (www/worker.js's OPFS handle does the same).
  host_disk_write(source, offset, ptr, len) {
    try {
      diskSources[source].write(offset, bytes(ptr, len));
      return 0;
    } catch (error) {
      console.error("disk:", error.message);
      return 1;
    }
  },
  host_disk_flush(source) {
    try {
      diskSources[source].flush();
      return 0;
    } catch (error) {
      console.error("disk:", error.message);
      return 1;
    }
  },
  // Durable before they return, as the store requires (the app's loopback server does the same).
  host_nvram_write(offset, ptr, len) {
    const fd = openSync(values.nvram, existsSync(values.nvram) ? "r+" : "w+");
    try {
      writeSync(fd, bytes(ptr, len), 0, len, offset);
      fsyncSync(fd);
      return 0;
    } catch (error) {
      console.error("nvram:", error.message);
      return 1;
    } finally {
      closeSync(fd);
    }
  },
  host_jit_cache_save(ptr, len) {
    const temporary = `${values["jit-cache"]}.tmp`;
    try {
      const fd = openSync(temporary, "w");
      try {
        writeSync(fd, bytes(ptr, len), 0, len);
      } finally {
        closeSync(fd);
      }
      renameSync(temporary, values["jit-cache"]);
      return 0;
    } catch (error) {
      console.error("jit cache:", error.message);
      return 1;
    }
  },
  host_nvram_replace(ptr, len) {
    const temporary = `${values.nvram}.tmp`;
    try {
      const fd = openSync(temporary, "w");
      try {
        writeSync(fd, bytes(ptr, len), 0, len);
        fsyncSync(fd);
      } finally {
        closeSync(fd);
      }
      renameSync(temporary, values.nvram);
      return 0;
    } catch (error) {
      console.error("nvram:", error.message);
      return 1;
    }
  },
  host_disk_read(source, offset, ptr, len) {
    try {
      const data = diskSources[source].read(offset, len);
      if (data.length !== len) return 1;
      bytes(ptr, len).set(data);
      diskReads++;
      diskBytes += len;
      return 0;
    } catch (error) {
      console.error("disk:", error.message);
      return 1;
    }
  },
};

// Node has no synchronous fetch; a URL is read with curl, which is slow per request but blocks,
// like the page's synchronous XMLHttpRequest. The library caches and reads ahead either way.
function openDiskSource(name) {
  if (/^https?:\/\//.test(name)) {
    const head = execFileSync("curl", ["-sf", "-r", "0-0", "-D", "-", "-o", "/dev/null", name], { encoding: "utf8" });
    const total = /content-range: bytes 0-0\/(\d+)/i.exec(head)?.[1];
    if (!total) throw new Error(`${name}: no range support`);
    return {
      length: Number(total),
      read: (offset, len) =>
        execFileSync("curl", ["-sf", "-r", `${offset}-${offset + len - 1}`, name], { maxBuffer: len + 1 }),
    };
  }
  const fd = openSync(name, "r");
  return {
    length: fstatSync(fd).size,
    read(offset, len) {
      const out = Buffer.alloc(len);
      const count = readSync(fd, out, 0, len, offset);
      return out.subarray(0, count);
    },
    close: () => closeSync(fd),
  };
}
// An --overlay: read, written and fsynced in place, created empty when missing.
function openOverlaySource(name) {
  const fd = openSync(name, existsSync(name) ? "r+" : "w+");
  return {
    length: fstatSync(fd).size,
    read(offset, len) {
      const out = Buffer.alloc(len);
      return out.subarray(0, readSync(fd, out, 0, len, offset));
    },
    write(offset, data) {
      if (writeSync(fd, data, 0, data.length, offset) !== data.length) throw new Error(`${name}: short write`);
    },
    flush: () => fsyncSync(fd),
  };
}
const diskSources = [];
let diskReads = 0;
let diskBytes = 0;

const { instance } = await WebAssembly.instantiate(readFileSync(values.wasm), { host });
wasm = instance.exports;
jit.attach(wasm);
if (!values["no-jit"] && !values["no-compile-worker"]) {
  const compileQueue = createCompileQueue();
  new Worker(new URL("./jit_compiler.mjs", import.meta.url), { workerData: compileQueue }).unref();
  jit.useCompileQueue(compileQueue);
}

function upload(data) {
  const ptr = wasm.uw_alloc(data.byteLength);
  bytes(ptr, data.byteLength).set(data);
  return ptr;
}
const kernel = values.kernel ? readFileSync(values.kernel) : new Uint8Array(0);
const initrd = values.initrd ? readFileSync(values.initrd) : new Uint8Array(0);
const cmdline = new TextEncoder().encode(values.cmdline);
if (values.overlay.length > values.disk.length) throw new Error("--overlay needs a --disk for each");
for (const [name, readOnly, overlay] of [
  ...values.disk.map((d, i) => [d, 0, values.overlay[i]]), ...values.cdrom.map((d) => [d, 1]),
]) {
  const index = diskSources.push(openDiskSource(name)) - 1;
  let failed;
  if (overlay) {
    const overlayIndex = diskSources.push(openOverlaySource(overlay)) - 1;
    const locator = new TextEncoder().encode(/^https?:\/\//.test(name) ? name : realpathSync(name));
    failed = wasm.uw_add_persistent_disk(
      index, diskSources[index].length, overlayIndex, diskSources[overlayIndex].length, upload(locator), locator.length,
    );
  } else {
    failed = wasm.uw_add_disk(index, diskSources[index].length, readOnly);
  }
  if (failed) {
    console.error(`${name}:`, decoder.decode(bytes(wasm.uw_error_ptr(), wasm.uw_error_len())));
    process.exit(2);
  }
}
if (values["suspend-to"] || values["resume-from"]) {
  wasm.uw_set_snapshots(values["suspend-to"] ? 1 : 0, values["resume-from"] ? 1 : 0);
}
if (values["jit-cache"] && !values["no-jit"]) {
  const image = existsSync(values["jit-cache"]) ? readFileSync(values["jit-cache"]) : new Uint8Array(0);
  wasm.uw_set_jit_cache(upload(image), image.length, Number(values["jit-cache-size"]));
}
if (values.nvram) {
  const log = existsSync(values.nvram) ? readFileSync(values.nvram) : new Uint8Array(0);
  wasm.uw_set_nvram(upload(log), log.length);
}
const firmwareKind = FIRMWARE[values.firmware.toUpperCase()];
if (firmwareKind === undefined) throw new Error(`--firmware ${values.firmware}: none, uefi or bios`);
const firmwareImage = firmwareKind === FIRMWARE.UEFI
  ? readFileSync(new URL("uemulator-firmware.bin", pathToFileURL(resolve(values.wasm))))
  : new Uint8Array(0);
if (wasm.uw_set_firmware(firmwareKind, upload(firmwareImage), firmwareImage.length)) {
  console.error("firmware:", decoder.decode(bytes(wasm.uw_error_ptr(), wasm.uw_error_len())));
  process.exit(2);
}
if (values.hypervisor) {
  const hypervisor = readFileSync(values.hypervisor);
  const hypervisorCmdline = new TextEncoder().encode(values["hypervisor-cmdline"]);
  wasm.uw_set_hypervisor(upload(hypervisor), hypervisor.length, upload(hypervisorCmdline), hypervisorCmdline.length);
}
if (values.gpu) {
  if (MINIMUM_LIMITS.length !== LIMIT_PARAMETERS.length) throw new Error("gpu.js: one limit per parameter");
  const module = readFileSync(new URL("uemulator_render_web.wasm", pathToFileURL(resolve(values.wasm))));
  gpuRenderer = await VirglRenderer.load(module, createNullContext(), gpuLog);
  const limits = new Uint8Array(new Int32Array([...MINIMUM_LIMITS, gpuRenderer.features]).buffer);
  const name = new TextEncoder().encode("uemulator boot.mjs");
  if (wasm.uw_set_gpu(upload(limits), limits.length, upload(name), name.length)) {
    console.error("gpu:", decoder.decode(bytes(wasm.uw_error_ptr(), wasm.uw_error_len())));
    process.exit(2);
  }
}
const options =
  (values.gpu ? OPTION.DISPLAY : 0) | (values["no-jit"] ? 0 : OPTION.JIT) | (values["no-acpi"] ? 0 : OPTION.ACPI) |
  (values.iommu ? OPTION.IOMMU : 0) | (values.serial ? OPTION.SERIAL_CONSOLE : 0) | OPTION.RNG |
  (values.reboot ? OPTION.REBOOT : 0) |
  (values.debug ? OPTION.DEBUG : 0) | (values.tpm ? OPTION.TPM : 0) | (values["secure-boot"] ? OPTION.SECURE_BOOT : 0);
const failed = wasm.uw_create(
  upload(kernel), kernel.length, upload(initrd), initrd.length, upload(cmdline), cmdline.length,
  Number(values.memory), Number(values.cpus), Math.floor(Date.now() / 1000), 80, 25, options,
);
if (failed) {
  console.error("create failed:", decoder.decode(bytes(wasm.uw_error_ptr(), wasm.uw_error_len())));
  process.exit(2);
}
const runStart = performance.now();
const code = wasm.uw_run();
const seconds = ((performance.now() - runStart) / 1000).toFixed(2);
console.error(
  `\nexit=${code} found=${found} run=${seconds}s jit=${values["no-jit"] ? "off" : "on"} ` +
    `modules=${compiled} compile=${compileMs.toFixed(0)}ms rss=${(process.memoryUsage().rss / 2 ** 20).toFixed(0)}MiB` +
    (diskSources.length ? ` disk-reads=${diskReads} disk-bytes=${diskBytes}` : ""),
);
if (values.gpu) {
  console.error(`gpu: ${gpuFences} fences and ${gpuReads} reads completed; ` +
    [...gpuRecords].map(([kind, count]) => `${RECORD_NAMES[kind] ?? kind} ${count}`).join(", "));
}
console.error(`exit: ${EXIT_NAMES[code] ?? code}`);
// Internal error, failed suspend or resume: the library's message.
if ([4, 6, 7].includes(code)) console.error(decoder.decode(bytes(wasm.uw_error_ptr(), wasm.uw_error_len())));
