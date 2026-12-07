# powtowfrac-gui

A portable desktop explorer for the **power-tower fractal**
(z^z^z^… iteration), rewritten in C++ with Dear ImGui + GLFW so it builds on
macOS, Linux, and Windows. The old Python 2 / GTK 3 application lives in
[`legacy/`](legacy/) for reference.

```
canvas (left)                      controls (right)
┌─────────────────────────┐        ┌──────────────────────┐
│                         │        │ Render   Cancel      │
│      fractal image      │        │ Zoom in  Zoom out    │
│   scroll = zoom at      │        │ Up / Left Down Right │
│   cursor, click = zoom  │        │ Real / Imaginary     │
│   onto the point        │        │ Epsilon / iterations │
│                         │        │ Sharpness / precision│
└─────────────────────────┘        │ Display / status     │
                                   └──────────────────────┘
```

## Architecture

The UI layer is fully portable; everything platform- or vendor-specific sits
behind a small engine interface ([`src/engine.h`](src/engine.h)):

- **[`src/engine_metal.cpp`](src/engine_metal.cpp)** — the current backend.
  It runs the [`powertower-metal`](../power-tower-fractal/metal) CLI (the Metal
  port of the original CUDA renderers) as a subprocess and consumes its raw
  `--raw` PTFR frame output (magic `PTFR`, uint32 width/height/format, then
  RGBA8 bytes). Rendering is asynchronous: the GUI stays responsive, jobs can
  be cancelled, and while you are actively interacting (scrolling, clicking,
  typing) frames render at a reduced 400px preview width; a full-resolution
  frame starts once input settles.
- Engine location: `$PTF_METAL_BIN`, else
  `~/Projects/power-tower-fractal/metal/powertower-metal`.
- A future backend (e.g. an in-process CUDA dylib on Windows/Linux, or a
  direct library link) only needs to implement the `ptf::Engine` interface —
  the GUI code does not change.

Vendored dependencies (no package manager needed):

- `third_party/imgui` — Dear ImGui (+ GLFW and OpenGL3 backends)
- `third_party/glfw` — GLFW 3.4

The app draws the fractal straight into an OpenGL texture — no PNG encode or
disk round-trip. The display modes are applied client-side from the cached
raw frame (see below).

## Build

### macOS (no cmake required)

```sh
make -j          # clang++ from the Command Line Tools is enough
./powtowfrac-gui
```

### Linux / Windows

```sh
cmake -B build && cmake --build build -j
```

Linux needs a GL development package (e.g. `libgl1-mesa-dev`); Windows links
`opengl32` automatically.

## The render engine

Build the Metal engine first (from the `power-tower-fractal` repository):

```sh
make -C metal        # produces metal/powertower-metal
```

or point `PTF_METAL_BIN` at an existing binary. Without an engine the GUI
still starts and tells you what is missing.

## Controls

| Input | Action |
| --- | --- |
| Scroll wheel over the image | zoom ×1.05 per notch, centred on the cursor |
| Left click on the image | zoom ×0.7 onto the clicked point (legacy behaviour) |
| Zoom in / Zoom out buttons | ×0.7 / ×1.4 about the centre (legacy factors) |
| Up / Down / Left / Right | pan by ±¼ ε |
| Real / Imaginary / Epsilon | editable in full precision (`%.17g`) |
| Precision | Auto (host picks float32 vs double-float), forced DF, or fast float32 |
| Display | dropdown: Color / Black & white / Greyscale (see below) |
| File → Save session | writes `session.txt` |

`session.txt` uses the same five-line format as the legacy explorer
(real, imaginary, epsilon, sharpness, max-iter) and is loaded on startup and
saved on exit, so old session files just work.

Deep-zoom note: below ε ≈ 10⁻¹⁴ the double-float kernels run out of
resolution; the status line warns you when that happens.

Display modes are display-only conversions of the engine's colour frame, so
switching them is instant and never re-renders:

- **Color** — the engine's saturated HSV palette as-is (default).
- **Black & white** — reproduces the *legacy* explorer's greyscale: bounded
  points become white islands on a black background (the old CUDA engine
  swapped to a binary palette and disabled smooth shading in that mode).
- **Greyscale** — the look from the reference zoom video: bright filaments on
  black. Grey level = 255 − escape shade, so points that escape early (the
  exposed filament bodies) come out white and fade smoothly to dark grey
  towards the slow-escape boundaries; bounded points stay black. The mapping
  is exact: the engine's palette is injective, so every escaped pixel maps
  back to its shade without ambiguity.

## Development notes

- `PTF_GUI_DEBUG=1 ./powtowfrac-gui` logs render start/completion to stderr.
- The engine's progress lines (chunked renders print `... N%`) are shown in
  the controls panel while rendering.
- `make clean` removes the binary and objects.