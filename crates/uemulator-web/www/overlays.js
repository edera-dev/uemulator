// The disks' saved changes: one udisk overlay per disk in the origin private file system (OPFS),
// over the page's image as its base (`uw_add_persistent_disk`, docs/plans/13-web.md). main.js
// names them and offers to discard them; worker.js opens them with a sync access handle, which
// is also the lock that keeps two tabs off one overlay. The Pages site shares its origin with
// the rest of the repository's pages, hence the directory of our own.
const DIRECTORY = ["uemulator", "disks"];
// A udisk header has room for 3.9 KB of locator; a longer URL (a signed one) is recorded by hash.
const MAX_LOCATOR_CHARS = 1024;

// What names a drive's base across page loads: its absolute URL, or for a picked file (which
// the page cannot reopen by itself, so the user picks it again) its name, size and modification
// time. An overlay records it, and the library refuses an overlay made over another base.
export function baseKey(drive, page = location.href) {
  if (drive.file) return `file:${drive.file.name}:${drive.file.size}:${drive.file.lastModified}`;
  return new URL(drive.url, page).href;
}

async function sha256Hex(text) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

// The base key, or null when the drive's URL does not parse: the page lists such a drive (it
// fails when launched, with its own message) but has no saved changes to look up for it.
export function baseKeyOrNull(drive, page = location.href) {
  try {
    return baseKey(drive, page);
  } catch {
    return null;
  }
}

// What a URL drive's server says identifies its current content (ETag, else Last-Modified), ""
// when the server answers but says nothing the page can read (no validator, a cross-origin server
// that does not expose them), and null when the check itself failed (a network error, a 4xx or
// 5xx): the caller must not guess then, since a locator that lost its validator would no longer
// match the overlay saved under it. It asks for the first byte with a Range GET, the request the
// worker reads the disk with, not HEAD: a server may refuse HEAD (a URL presigned for GET, a CORS
// rule allowing only GET) and still serve the disk. A server that ignores Range sends the whole
// image, so the body is cancelled as soon as the headers are in. A URL alone does not tell a
// rebuilt image from the old one of the same size.
export async function urlValidator(url) {
  const controller = new AbortController();
  try {
    const response = await fetch(url, { headers: { Range: "bytes=0-0" }, cache: "no-cache", signal: controller.signal });
    if (!response.ok) return null;
    const etag = response.headers.get("ETag")?.replace(/^W\//, "");
    const modified = response.headers.get("Last-Modified");
    return etag ? `etag:${etag}` : modified ? `modified:${modified}` : "";
  } catch {
    return null;
  } finally {
    controller.abort();
  }
}

// { name, locator } for a drive's base key: the overlay's file name in DIRECTORY (from the key
// alone, so the page finds it without asking the server) and the locator `uw_add_persistent_disk`
// records, which also holds the base's `validator` so that the library refuses the overlay when
// the image behind the URL changed.
export async function overlayFor(key, validator = "") {
  const name = `${await sha256Hex(key)}.udisk`;
  const locator = validator ? `${key}\n${validator}` : key;
  return { name, locator: locator.length <= MAX_LOCATOR_CHARS ? locator : `sha256:${await sha256Hex(locator)}` };
}

export const overlaysSupported = () =>
  typeof navigator !== "undefined" && typeof navigator.storage?.getDirectory === "function";

async function directory(create) {
  let handle = await navigator.storage.getDirectory();
  for (const name of DIRECTORY) handle = await handle.getDirectoryHandle(name, { create });
  return handle;
}

// The overlay's size in bytes, null when there is none, or "busy" while a machine (in this tab
// or another) holds it: some browsers refuse to read a file under a sync access handle.
export async function overlaySize(name) {
  try {
    const file = await (await (await directory(false)).getFileHandle(name)).getFile();
    return file.size;
  } catch (error) {
    if (error?.name === "NotFoundError" || error?.name === "TypeError") return null;
    if (error?.name === "NoModificationAllowedError" || error?.name === "InvalidStateError") return "busy";
    return null;
  }
}

// Discards a drive's saved changes. Throws NoModificationAllowedError while a machine holds it.
export async function removeOverlay(name) {
  try {
    await (await directory(false)).removeEntry(name);
  } catch (error) {
    if (error?.name !== "NotFoundError") throw error;
  }
}

// The worker's side: a sync access handle on the overlay, made empty if there is none. Throws
// NoModificationAllowedError when another tab's machine holds it (the handle is exclusive), and
// whatever the browser throws without OPFS (a private window, an insecure context).
export async function openOverlay(name) {
  const file = await (await directory(true)).getFileHandle(name, { create: true });
  return file.createSyncAccessHandle();
}
