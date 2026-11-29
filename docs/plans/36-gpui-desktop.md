# Desktop app on GPUI

**Status:** proposal. Nothing is built. The GPUI facts below were read from `gpui` 0.2.2 on crates.io and docs.rs (2026-11-29); see "GPUI as it is".

A desktop app for macOS, Linux and Windows that does what the Apple app does (`28-apple.md`, "The UI as it is"): a library of named machines, New → Demo, Install or Custom, the Install sheet, a Settings sheet, Terminal | Screen, Suspend and Resume. It is written in Rust on GPUI, Zed's UI framework, and links the library directly. The SwiftUI app stays: it is the only UI on iOS and iPadOS, and the Mac's native app. This app is for Linux and Windows, which have no UI today but the CLI and the browser page, and it runs on macOS too, so the two UIs can be compared side by side.

## Why GPUI, and why a second app

- **Linux and Windows have no app.** The CLI is the only native host there. The web page runs anywhere, but on the wasm JIT, under 4 GiB, with no files of its own.
- **GPUI is Rust.** The app calls `EmulatedMachine`, `DisplayHandle`, `ConsoleHandle` and the snapshot sinks directly. It needs no C ABI, no callbacks hopping threads through Swift, and no second copy of the machine format. It uses the code the CLI already has.
- **GPUI renders on the GPU on all three desktops.** It uses Metal on macOS, Blade (Vulkan) on Linux under Wayland or X11, and DirectX on Windows. It ships under Apache-2.0, which is compatible with the workspace.
- **Rejected alternatives.** egui and iced would work too. GPUI was asked for. It also has the best text and layout of the three, it is what a terminal-heavy app like Zed is built on, and `gpui-component` adds the sheets, lists and inputs the Apple app has.

GPUI has no iOS or Android backend, so this app does not replace the SwiftUI app's reason to exist: the WebKit engine on iOS (`28-apple.md`, "Why there are two engines").

## One engine

The app has only the native engine. Every desktop host may map executable memory, so the library's JIT runs as it does under the CLI: aarch64 or x86_64, one thread per vCPU, no RAM cap. A WebKit-style engine would only make it slower. The Mac app's engine picker therefore has no counterpart, and the state chip says `JIT` or `interpreted` (`Jit::new`'s probe still decides).

## Layout

```
desktop/                        its own Cargo workspace (see "Workspace"), like apple/ is its own project
  Cargo.toml                    [workspace] with one member; path dependencies on ../crates/*
  Cargo.lock                    GPUI's tree pinned apart from the main workspace's
  src/main.rs                   arguments, App::new().run(...)
  src/library.rs                the sidebar: machines, run dot, context menu
  src/machine_view.rs           toolbar, state chip, Terminal | Screen, the not-yet-started summary
  src/screen.rs                 the screen element: frames, keys, pointer, guest cursor overlay
  src/terminal.rs               the terminal element over alacritty_terminal
  src/keys.rs                   keystroke to HID usage (see "Keyboard")
  src/settings.rs               the Settings sheet
  src/install.rs                the Install sheet (quick bootstrap)
  src/runner.rs                 a running machine: threads, handles, suspend, exit
crates/uemulator-host/          new: the CLI's machine store and launch code, shared by the CLI and the app
```

### `uemulator-host`

The machine format exists twice today. The CLI's `machines.rs` creates, loads, edits, prepares boots and reinstalls. `uemulator-apple`'s `machine_file.rs` is a TOML-to-JSON bridge. The installer URLs exist twice too: `quick.rs`, and `Presets.swift`, which copies them by hand. A third UI must not make a third copy.

So step one moves what the CLI's `quick` commands are built from into a hosted library crate, `crates/uemulator-host` (std, ureq, toml, serde). It takes, unchanged in behaviour:

- `machines.rs`: `load`, `create`, `edit`, `prepare_boot`, `bootstrap_launch`, `fetch_artifacts`, `reinstall`, `list`, `delete`.
- `quick.rs`'s distro presets and URLs.
- `images.rs`'s downloads.
- `firmware.rs`, the embedded UEFI image.
- `usernet.rs` and `netgw.rs`, the user-mode NAT behind `link = "user"`.
- The part of `run.rs` that turns a `Machine` and a `Launch` into a `MachineConfig`.

The CLI keeps argument parsing, the terminal frontend, the web viewer and prompting. `uemulator-apple` can later read its presets through it instead of from `Presets.swift`; that is not needed for this plan.

It is a refactor with no behaviour change: the CLI's tests move with the code, and `quick create`/`boot`/`bootstrap` must behave identically afterwards (`hack/` checks and one real `quick bootstrap --install alpine` are the evidence).

The app's machines are the CLI's: `~/.uemulator/machines/` (`UEMULATOR_HOME` moves it), so a machine made in one is booted in the other. The Apple app's `suspended.snapshot` and `suspended.json` convention moves into `uemulator-host` too, so a machine suspended by the CLI's `--suspend-to` path or by either app resumes in any of them.

Two hosts on one machine directory is new. Neither the CLI nor the Apple app locks a machine today. `uemulator-host` adds a `running.lock` in the machine's directory (an advisory `flock`/`LockFileEx` held while it runs), and both the CLI and the app refuse to start a locked machine and say who holds it.

## Workspace

GPUI is a large tree. On Linux it needs xkbcommon, wayland, X11, fontconfig and Vulkan headers. Adding it to the main workspace would make `cargo test --release --workspace` and `cargo clippy --release --all-targets` (CLAUDE.md's zero-warning gate) need those libraries on every machine and in every CI job, the wasm, UEFI and Apple ones included, and would put GPUI's pre-1.0 churn into the main `Cargo.lock`.

So `desktop/` is its own workspace, as `apple/` is its own Xcode project:

- `cargo build --release --manifest-path desktop/Cargo.toml` builds it.
- `cargo clippy --release --manifest-path desktop/Cargo.toml --all-targets` must print zero warnings, the same rule as the other targets.
- `hack/autofix.sh` learns to run there too.
- CI gets one job per OS (macOS, Linux, Windows) that builds and lints it. The main workspace's jobs do not change.
- The main workspace lists `desktop` in `exclude`.

The cost: `uemulator` and `uemulator-host` are built twice, against two lockfiles. Shared dependency versions can drift; `cargo update` in both is the fix, and the crates the app shares are few (`toml`, `serde`, `ureq`).

**Dependency:** `gpui = "0.2.2"` from crates.io, pinned. GPUI's README says it is pre-1.0 with frequent breaking changes, and Zed's own `main` moves daily. If the app needs something only `main` has (see "Keyboard"), it switches to a `git` dependency on a pinned Zed revision, never a branch.

**Widgets:** `gpui-component` (Apache-2.0, 60+ components: sidebar, dialog, input, select, number input, table). Its module names changed between 0.2 and 0.5, so it is pinned with GPUI and the two are upgraded together.

## GPUI as it is

These shape the design (`gpui` 0.2.2, read on docs.rs; the macOS-only items were not visible in the Linux docs build and are unconfirmed):

| need | what GPUI has | consequence |
|---|---|---|
| physical keys for virtio-input | `KeyDownEvent { keystroke, is_held }`; `Keystroke { modifiers, key, key_char }`; `Modifiers { control, alt, shift, platform, function }`. No scan code, no native key code, no left/right modifiers | the biggest risk; "Keyboard" |
| the guest's pointer image as the host cursor | `CursorStyle` is a fixed set of system cursors plus `None` (hidden) | hide the host cursor over the screen and draw the guest's as an overlay, as the iOS app does |
| a bitmap that changes every frame | `RenderImage::new(frames)`, BGRA, made from `image::Frame`s and shown through `img(ImageSource::Render(..))`. No partial update: a change is a new image. `Window::drop_image` frees the old one from the atlas (one-line summary, to verify). `surface()` exists and looks macOS-only (`SurfaceSource` has no variants on Linux) | "Screen" |
| custom drawing | `canvas(prepaint, paint)` with `paint_quad`, `paint_image`, ... | the terminal's grid |
| work off the UI thread | `BackgroundExecutor::spawn`, `::timer`, `Window::spawn`, `Window::request_animation_frame` | the 60 Hz poll and the console drain |

## Keyboard

The guest takes USB HID usages (`DisplayHandle` input, as `ua_key` does). The Mac app builds them from `NSEvent.keyCode`, which is a key position. The iPad hardware-keyboard path builds them from `UIKey.keyCode`. GPUI gives neither: `Keystroke.key` is the logical key ("s", "enter", "f5", "left"), after the host's layout.

- **M1 (no GPUI change):** `keys.rs` maps `Keystroke.key` to a HID usage as if the host layout were US: letters and digits by name, shifted symbols to their base key with Shift, named keys (`enter`, `escape`, `tab`, `backspace`, arrows, `f1`..`f24`, `home`, ...) by table. This is what the iOS software keyboard does (`28-apple.md`, "M3 as built"). Modifiers come from `ModifiersChangedEvent` as left-side keys. Repeats (`is_held`) are dropped; the guest repeats.
  - What it loses: right Shift, Ctrl and Alt as distinct keys; keys a non-US host layout puts elsewhere (on an AZERTY host, the guest sees the character's US position, which is right for typing text into a US-layout guest and wrong for a guest configured AZERTY); dead keys and keys GPUI swallows as input-method composition.
- **M3:** give GPUI a physical key, then switch `keys.rs` to it. Every platform layer has the code already: macOS `NSEvent.keyCode`, Linux the evdev code xkbcommon is handed (keycode − 8), Windows the scan code in `WM_KEYDOWN`'s `lParam`. The change is an `Option<u32>` native code on `KeyDownEvent`/`KeyUpEvent` and a modifier side on `ModifiersChangedEvent`. It goes upstream to Zed first, and the app runs on a pinned git revision until a release carries it. The three tables (kVK, evdev, set-1 scan codes to HID usage) live in `keys.rs`; the Mac one is `MachineView.swift`'s, ported.

If upstream declines, a fork pinned by revision is the fallback. That is a maintenance cost, which is why M1 does not depend on it.

## Screen

The library's frame is XRGB8888 little-endian, bytes B, G, R, X: GPUI's BGRA with the X byte forced to 0xFF.

- **M2:** a 60 Hz timer on the UI thread calls `DisplayHandle::sync_mirror` (what `ua_screen_update` does). It reads into an owned `Vec<u8>` in the screen view. When any rectangle changed, it builds a new `RenderImage` from the whole mirror, swaps it into the `img()` element, and `drop_image`s the previous one. That is a 3 MiB copy plus a whole-texture upload per changed frame at 1024×768, about 180 MiB/s at 60 Hz. It is affordable on a desktop. The view aspect-fits, nearest-neighbour when magnified, and "Resize to Fit" asks the guest for the view's size in device pixels.
- **Upgrade, if measured to matter:** on macOS, `surface()` with a `CVPixelBuffer` written in place (rectangles only). Elsewhere, a small GPUI addition for sub-rectangle texture updates, upstreamed like the key code. Neither is done without a profile showing the copy.
- **Pointer:** absolute tablet events through the inverse of the aspect fit, buttons and the wheel (trackpad pixels to notches, as the Mac app does). Over the screen the host cursor is `CursorStyle::None`, and the guest's pointer image (`cursor_update`'s generation) is a second `img()` positioned at the pointer.

## Terminal

`alacritty_terminal` (Apache-2.0) holds the grid and parses the escape sequences, as in Zed's `terminal` crate. Here there is no PTY: console bytes from `ConsoleHandle` go into its parser, and keystrokes go out as bytes through `input`, with sizes through `resize`. `terminal.rs` paints the grid with `canvas` (cell backgrounds as quads, runs of text as shaped lines), with selection, copy and paste, and scrollback.

`gpui-terminal` 0.1 already does this over caller-supplied I/O streams; M1 tries it first and writes `terminal.rs` only if it does not fit (it is young, and pinned to some GPUI version that must match ours).

## The UI, item by item

What the Apple app has (`28-apple.md`, "The UI as it is", "Install sheet", "Suspend and resume") and what it becomes here:

| Apple app | here |
|---|---|
| Library: split view, logo, rows with screen/terminal icon, green dot while running, summary; context menu Start/Stop, Delete | the same, in a `gpui-component` sidebar over `uemulator-host::list`; Delete through `delete` (machine folder and disks) |
| Empty library offers Try a Demo | the same; the demos' kernel and initramfs are downloaded and cached by `uemulator-host`, since there is no app bundle to carry them (the web build's `hack/web/demo.py` sources) |
| New (+): Demo (Alpine, Edera Xen), Install (Alpine, Debian, Fedora, netboot.xyz), Custom | the same menu; Install and Custom are `create` with the CLI's presets |
| Install sheet: unattended on by default; user, password, root password, hostname, SSH key, timezone, locale, keymap, packages; passwords in memory only | the same fields; `bootstrap_launch` and `uemulator-bootstrap` as the CLI uses them; the completion-marker watch and the reset-to-disk switch are the CLI's run loop's |
| Settings sheet: memory, processors, display, network, Boot From, disks (add ISO, image, new udisk, detach), TPM, Secure Boot; Advanced: firmware, kernel/initrd, command line, hypervisor, consoles; Reinstall… | the same fields over `edit`; no engine row; no 3 GiB cap. Reinstall… through `reinstall` |
| Toolbar: state chip (Running + uptime, Starting, Stopped, error; `JIT`/`interp`), Terminal \| Screen, Resize to Fit, Settings, Start/Stop, Suspend (⇧⌘S) | the same; shortcuts are GPUI actions, with Ctrl in place of ⌘ off macOS |
| Not-yet-started summary with Settings and Start; why the last start failed | the same |
| Full screen (⌃⌘F) | the window's full screen and the sidebar hidden |
| Suspend and Resume: `suspended.snapshot` + `suspended.json`, Resume when it matches, Discard Suspended State | the same files through `uemulator-host`; macOS-style "only on request" everywhere |
| NVRAM, TPM, Secure Boot in `nvram.kv` | the same file, `FileKeyValueStore`, as the CLI |
| Network: `[[networks]]`, Wisp relay in Swift (native engine) | the CLI's user-mode NAT (`usernet`), no Wisp: a desktop process may open sockets itself |
| Launch arguments: `-machine NAME -autostart`, `-new-machine`, `-debug-log FILE` | `--machine NAME --autostart`, `--new-machine NAME --new-source ...` (same sources), `--debug-log FILE`, for scripted checks |
| iOS keyboard bar, folded layout, backgrounding | none: desktop only |
| Machine segment between running machines | not in this plan (28 has not built it either) |

The 16 ms console batching and every callback from a vCPU thread go through a channel drained on the UI thread, as `NativeEngine` hops to the main actor. A running machine is owned by `runner.rs` on its own threads and the views only hold its handles, so closing a window never stops a guest without asking.

## Milestones

- **M0: `uemulator-host`.** The CLI's machine store, presets, downloads, firmware, user-mode NAT and launch code move into the crate, plus the `running.lock`. Exit: `cargo test --release --workspace` passes unchanged, `quick create test --install alpine` and `quick bootstrap` behave as before (a real Alpine bootstrap on a scratch `UEMULATOR_HOME`), and a second `quick boot` of a running machine is refused.
- **M1: terminal.** `desktop/` with GPUI 0.2.2, the sidebar over `~/.uemulator/machines`, Start/Stop, the state chip, the terminal. Exit: the Alpine demo machine boots to a shell in the GPUI terminal on macOS and Linux (Wayland and X11), with the JIT, typing and resizing working; clippy clean in `desktop/` on both.
- **M2: screen and input.** The screen element, the US-layout key map, pointer and guest cursor, Resize to Fit. Exit: a Debian netinst ISO's graphical installer driven with keyboard and mouse to its partitioning page, on macOS, Linux and Windows; frame time measured at 1024×768 and 1920×1080 and written here.
- **M3: physical keys.** The native key code in GPUI (upstream PR, pinned revision meanwhile) and `keys.rs` on it. Exit: right-side modifiers reach the guest (`evtest` in the guest), and an AZERTY host typing into a US-layout guest gets the keys by position.
- **M4: machines.** New (Demo, Install, Custom), the Install sheet, Settings, disks, Delete, Suspend and Resume, NVRAM/TPM/Secure Boot. Exit: an unattended Alpine install from the Install sheet boots to its login prompt; it is suspended in the app and resumed by `quick boot`; Secure Boot on, the Fedora install boots.
- **M5: Windows and packaging.** The Windows build in CI, an app bundle on macOS (signed with `allow-jit`, as the Apple app's entitlements), an AppImage or Flatpak on Linux. Exit: the M1 and M2 exits on Windows from a CI-built artifact.
- **Later:** guest 3D (`25-gpu-3d.md`) through GPUI's renderer or a native surface; the segment between running machines; a shared machine folder for the Apple app on macOS (`28-apple.md` notes the bookmark is not built), which would make all three hosts share one library.

## Open questions

- Upstream appetite for a native key code on GPUI's key events. Zed's own terminal does not need it, so it may be declined; a fork is the fallback.
- Whether `RenderImage` churn at 60 Hz holds up: atlas growth if `drop_image` is late, upload stalls on large screens. M2 measures it.
- Whether `gpui-terminal` is usable or `terminal.rs` is written from Zed's crate as a reference.
- Whether the app should be a `uemulator gui` subcommand instead of its own binary. Its own binary keeps GPUI out of the CLI's build, which is the reason for the separate workspace; a subcommand would undo that.
- IME: GPUI routes composed text through `InputHandler`. The screen wants raw keys, the terminal wants text. Which one the terminal takes on a host with an input method, and how a CJK user types into a guest, is not designed.
