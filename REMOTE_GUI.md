# Remote GUI access — options & decisions

How the operator connects to this machine: **SSH over Tailscale** (no X11, no
console). This doc records what is feasible for viewing/controlling
`powtowfrac-gui` remotely, what was chosen, and why — the options below are
the "permanent solution" candidates for future work.

## Architecture facts that bound the options

- **Rendering is already remote-ready.** `engine_metal.cpp` drives the
  headless `powertower-metal` CLI as a subprocess (fork/exec → PTFR frame).
  Metal *compute* needs no window server: the CLI renders fine inside a bare
  SSH session (verified repeatedly — all deep-zoom verification ran this way).
- **The UI is not.** GLFW on macOS is the Cocoa backend (NSWindow +
  OpenGL 3.2 + Dear ImGui). NSWindow requires macOS's WindowServer, which
  only exists in the console (aqua) session — a bare SSH session cannot
  create windows. So "remote GUI" means either *viewing the console session
  remotely* (A) or *replacing the windowed UI with something SSH-translatable*
  (B/C/D).
- `ssh -X` (X11 forwarding) does **not** apply to the current app: the X
  server would run on the operator's machine and the Mac side would need an
  X11 *client* app. This GUI is a Cocoa app, macOS ships no Xlib, XQuartz is
  not installed, and the vendored GLFW has no X11 backend (macOS GLFW is
  Cocoa-only — no x11 sources in `third_party/glfw/src/`).

## Option A — Screen Sharing / VNC (ADOPTED 2026-12-08)

macOS built-in remote desktop. View/control the real console session at full
resolution; run the **unmodified** GUI at full Metal speed.

Machine state when adopted: console session active (`jespers`, logged in at
the physical console), 1920×1080 display attached (asleep — wakes on
connect), `RemoteManagementAgent` running but port 5900 not listening.

Enable (needs sudo — run once):

    sudo launchctl enable system/com.apple.screensharing
    sudo launchctl bootstrap system /System/Library/LaunchDaemons/com.apple.screensharing.plist

(or System Settings → General → Sharing → Screen Sharing). For third-party
VNC clients (TigerVNC, Remmina, …), set the VNC password under the Screen
Sharing settings ("VNC viewers may control screen with password"); macOS's
own Screen Sharing.app does not need it.

Launch the GUI from SSH into the console session (**verified 2026-12-08** —
the process connected to WindowServer and survived; window appears on the
console display):

    launchctl asuser 501 /Users/jespers/Projects/powtowfrac-gui/powtowfrac-gui &

Connect: any VNC client → `<mac tailscale ip>:5900`.

Limits: the console login must persist (after a FileVault reboot someone must
log in physically); deep renders are slow anyway (see DEEP_INTEGRATION.md —
the exact fpx fallback costs ~40×), so interactive deep zooming over VNC is
bounded by render time, not by the remote-desktop transport.

## Option B — Web explorer over an SSH tunnel (permanent SSH-native candidate)

A small HTTP server on the Mac serving a JS UI (center RE/IM, epsilon,
max-iter, precision dropdown, drag-zoom, pan); each render request invokes
the same headless CLI (reuse the spawn/PTFR logic from `engine_metal.cpp`);
responses are PNG (PTFR→PNG is ~40 lines of zlib/struct, or ImageIO/`sips`).
Operator accesses it via `ssh -L 8080:localhost:8080` →
`http://localhost:8080`.

- Pros: **no console-session dependency** (the CLI works in any SSH session —
  survives reboots with nobody logged in), robust HTTP transport, works from
  any device/browser, no VNC client needed.
- Cons: a parallel UX to keep in sync with the ImGui app (session state,
  precision wall/hints, deep-mode progress for 78s+ renders → async/polling).
- Effort: small-to-medium (few hundred lines; no new runtime dependencies).

## Option C — Terminal image mode (add-on)

CLI render → inline image via the kitty graphics protocol / sixel / iTerm2
inline-PNG; keyboard pan/zoom (arrows, +/-), view state in a status line.

- Effort: minimal (a wrapper script around the CLI + PTFR→image encoding).
- Limits: client-terminal support required; viewing-focused, mouse interaction
  limited. Nice add-on to A or B, not a full explorer on its own.

## Option D — True X11 port (REJECTED)

The Linux mental model (`ssh -X`, X server on the client) inverted on macOS:
it would require installing XQuartz (build-time libX11), replacing the
GLFW/Cocoa windowing with an Xlib window plus a software ImGui backend
(OpenGL over X11 forwarding is obsolete and slow — ImGui's OpenGL3 backend is
not a good fit), and running under `ssh -X` against the operator's X server.

Rejected because: highest effort (new windowing layer + backend), worst
resulting UX (the X11 protocol is chatty — full-resolution frames over SSH
arrive in seconds unless downscaled), and it only serves this one app. It
would only be justified if X11 were needed for many other tools too.

## Decision log

- **2026-12-08 — A adopted** for immediate use (demo): zero code, machine
  already has an active console session + 1080p display; the
  `launchctl asuser` launch path from SSH was verified working.
- **B is the designated permanent solution** (operator: the non-demo options
  are "the more permanent solutions"): build when interactive remote use
  becomes a workflow rather than a demo. C is an optional add-on. D rejected.