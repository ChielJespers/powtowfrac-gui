# Deep-zoom integration plan (`--deep`)

Tracking doc for wiring powertower-metal's `--deep` mode (256-bit fixed-point
reference orbit + float32 delta perturbation) into the explorer GUI.
Check boxes off as steps land; amend decisions inline.

Renderer side (done, for reference): power-tower-fractal `metal/main.swift` +
`metal/Shaders.metal`, commits `a3df159`, `cbc1571`, `2df54f1`.

## Current state (baseline `00ff642`)

- `src/engine.h`: `Precision { Auto, DoubleFloat, Fast }`; `RenderParams`
  carries `double re/im/epsilon`.
- `src/engine_metal.cpp`: execs
  `powertower-metal single --center RE IM --epsilon E --sharpness W
  --max-iter M --raw TMP [--df|--fast]`; doubles formatted with `%.17g`
  (`fmtDouble`, line ~92) — the rounded Double, not an exact decimal.
- `src/main.cpp`: `View { double re, im, epsilon }` (line ~59); zoom/pan in
  Double arithmetic (`zoomAt` line ~231: `newEps = epsilon * factor`,
  `re = cx + (re-cx)*factor`; `pan` line ~241: `re += dre`); hard cap
  `kEpsMin = 1e-14` ("below this, double-float loses pixels"); session file
  saves via `%.17g` (line ~107).

## What `--deep` requires from the caller

1. **Exact decimal strings** for `--center`/`--epsilon`. The CLI parses raw
   strings (`fpxFromDecimal`) and never round-trips through a Double. Any
   `%.17g` or Double-arithmetic step before exec forfeits the depth.
2. `single` only; **mutually exclusive with `--fast`**.
3. **Square domain enforced**: with `--deep` the CLI forces height = width
   (PTFR comes back square).
4. Host-side guard: the kernel engages only when `|c_ref| >= 64*eps`;
   otherwise the CLI falls back to the DF kernel and prints a note to stdout
   (engine already drains stdout for progress — surface it).
5. Practical ceiling: 128 fractional bits ⇒ eps down to ~1e-38 (center
   magnitude eats into the integer bits).

## Phases

### Phase 1 — Decimal view state (`src/main.cpp`) — DONE 2026-12-07

- [x] Add a scientific-decimal value type (`DecVal`): sign + digit string +
    base-10 exponent, ~60–80 significant digits (decision #1). Supports
    `fromString`, `toString` (CLI/session format), `toDouble`
    (display/picking only), schoolbook multiply, aligned add, compare.
    Implemented in `src/decval.h` (header-only) with unit tests in
    `src/decval_test.cpp` (`make test`); kMaxSig = 80, truncating cap.
- [x] `View` gains `DecVal` fields for `re`, `im`, `epsilon`; doubles are
    derived on demand (`toDouble`) for display, session diagnostics and the
    non-deep engine path.
- [x] Zoom/pan reworked on `DecVal`:
  - [x] `zoomAt(double factor, const DecVal& cx, const DecVal& cy)`: factor
    enters via `%.17g` (display-scale, rounding accepted per decision #1);
    center/epsilon math stays exact.
  - [x] `pan(double fracRe, double fracIm)`: fractions of the current
    epsilon, computed as `DecVal` (buttons pass ±0.25).
  - [x] `screenToComplex` now returns `DecVal` — fidelity fix beyond the
    original plan: a double center mirror carries ~1e-17 absolute error,
    which at eps ~1e-38 is astronomic; screen coords (u, v) stay doubles
    (sub-pixel is all picking needs) and enter via `%.17g`, whose rounding
    is ~1e-17 *relative* to eps and harmless. Click-zoom in
    `handleInteraction` commits `DecVal` throughout.
- [x] `kEpsMin` gating becomes precision-dependent (decision #3):
    `epsilonFloor()` returns 1e-14 for Auto/DF/Fast, 1e-38 for Deep; the
    status area shows the wall hint within a decade of the floor (wording
    from phase 3 pulled forward).

### Phase 2 — Engine plumbing (`src/engine.h`, `src/engine_metal.cpp`) — DONE 2026-12-07

- [x] `Precision::Deep` enum case (decision #2); combo label
    `"Deep (256-bit fixed point)"`.
- [x] `RenderParams`: added `centerReStr`, `centerImStr`, `epsilonStr`
    (exact strings; empty falls back to the `%.17g` doubles).
    `scheduleRender` fills them from `DecVal::toString()` when Deep is
    selected.
- [x] `MetalEngine::start`: Deep passes the raw strings (no `%.17g` anywhere
    in its path) and `--deep`; never `--fast`.
- [x] Square-frame handling: verified no change needed — PTFR dimensions
    come from the frame header and `drawCanvas` already renders square
    (`side = min(avail)`); `applyAndUpload`/preview logic is size-agnostic.
- [x] DF-fallback note surfaced: `MetalEngine` captures the first stdout
    line starting with `"deep perturbation:"` into `notice()` (new virtual
    on `Engine`, default empty); `drawControls` displays it persistently.

### Phase 3 — UI + session (`src/main.cpp`) — DONE 2026-12-07

- [x] Precision combo gains the Deep entry (4th item).
- [x] Epsilon field: `DoubleField` replaced by `DecField` (full decimal
    input, commits only fully-parsable content, resyncs by canonical string
    equality so 80-digit values compare digit-exact); same field serves
    Real/Imaginary/Epsilon. Clamping per `epsilonFloor()` (phase 1).
- [x] Status line: zoom-depth readout `zoom depth ~10^N` whenever
    eps < 1e-3, plus the decision-#3 wall hint.
- [x] Session file: saves `DecVal::toString()` (exact, no `%.17g`);
    `loadSession` parses via `tryParse` (legacy `%.17g` files still load);
    line buffer widened to 256 for deep strings. (Pulled forward from
    phase 3 — the `View` type change forced it.)

### Phase 4 — Verification — PARTIAL (engine-level done 2026-12-07)

- [x] **Byte-identity vs CLI**: `src/engine_test.cpp` (`make test`) drives
    the real `MetalEngine` headless and compares RGBA bytes against direct
    CLI invocations — deep (exact strings, plain-decimal eps 1e-20, square
    64×64 verified) and auto (double mirrors): both byte-for-byte identical.
    The GUI's only remaining role is filling `RenderParams` from `DecVal`
    (one line per field, compile-checked).
- [x] **CLI format compatibility**: plain-decimal epsilon
    (`0.00000000000000000001`) renders byte-identically to exponent form
    (`1e-20`) through the CLI's `--deep` parser.
- [x] **Regression**: auto path byte-identical (engine_test); non-deep CLI
    args unchanged (`%.17g` of the same doubles — `DecVal`→`toDouble`→
    `%.17g` is a stable round-trip for all values that were already
    `%.17g` text).
- [ ] **Deep fidelity spot-check through the GUI**: mpmath truth script
    already validates CLI deep renders (renderer repo `deepsMOKE/truth.py`);
    engine == CLI byte-for-byte, so this is transitively covered. A manual
    GUI pass (zoom past 1e-14 into Deep, check structure + no drift + the
    fallback note at the |c| < 64·eps boundary) is still worth doing.
- [ ] Interaction sanity: manual — zoom past the wall in Deep, pan, verify
    the structure stays pinned and the hint/notice appear correctly.
    (First GUI attempt 2026-12-07 hit the renderer parse bug below.)
- [x] **Renderer bug found via first GUI run (fixed 2026-12-08)**: the CLI's
    `fpxFromDecimal` trapped (SIGTRAP) on plain decimals with >51 fractional
    digits — `divRound` sizes its quotient by the pre-division bit length,
    leaving high zero words that overran the 8-uint limb packing. Every test
    so far used short strings or exponent form. Fix: trim high zero words
    before packing + selftest regression cases (renderer repo); the GUI's
    `engine_test` now covers the exact long-decimal strings `DecVal`
    produces. Previously-working inputs render byte-identically (the trim
    only removes padding zeros).
- [x] **Renderer bug #2 — blocky deep frames (fixed 2026-12-08)**:
    user-reported banding/blockiness in deep frames (eps < 1e-15, maxIter
    10000). Root cause: the deep kernel's handoff fallback restarted the DF
    orbit from `c_ref` with `Log c = orb[0..1] + dL` — but at deep eps the
    per-pixel Log correction dL (~eps/|c_ref| ~ 1e-15) is below the df ulp
    of L_ref (~2.5), and `c_ref + offset` is not df-representable, so both
    per-pixel quantities vanished. The δ>0.25 guard fires at nearly the same
    k for every pixel (δ growth is pixel-independent at leading order), so
    nearly all handed-off pixels collapsed onto a couple of shared orbits →
    paired rows/bands. Earlier truth checks missed it: they sampled only even
    rows, and some verified views were completely flat.
    Fix (renderer repo): handed-off pixels are marked with a per-pixel flag
    and handled by a second kernel `fillColorPalettePerturbDeepFix`, which
    iterates each pixel's own exact orbit in 256-bit fixed point from
    `c_pixel = c_ref + offset` (same loop semantics as `refOrbitDeep`:
    escape test Re(w·Log c) > 700 checked before the w update, bounded →
    maxIter → shade 255). Verified: all-pixel mpmath exactness at
    maxIter 10000 on both user deep views (eps 1.31e-16 and 9.15e-17):
    0 mismatches; A/B byte-identity vs the pre-fix binary on non-handoff
    views (handoff views differ, as the fix intends); GUI `make test` green.
    Verification-methodology note: always check against the *same* view the
    render used — a stale hard-coded view in the truth script once masqueraded
    as a fpx precision horizon at maxIter > 4000 (the truth scripts live in
    the session temp dir `deepsMOKE/`; `checkview.py` there reads the live
    `session.txt`).
- [ ] **Deep fallback performance (follow-up, user decision)**: the exact fpx
    fallback costs ~40× the old DF path (512² @ maxIter 10000: 78 s vs
    1.9 s; ~100% of pixels hand off at eps ~1e-16, so the fallback is the
    whole render). A 4000² @ 10000 deep frame extrapolates to ~80 min.
    Options if that becomes painful: fpx kernel optimization (64-bit limbs,
    ILP/occupancy), tiled/progressive deep rendering with cancel, or a
    documented draft mode. Correctness was the mandate — the fix restores
    mpmath exactness at any cost; speed is a separate project.

### Phase 5 — Polish (optional)

- [ ] Remote GUI access: see `REMOTE_GUI.md` — Screen Sharing/VNC adopted
    2026-12-08 for demo use; web-explorer-over-SSH-tunnel is the designated
    permanent solution; X11 port rejected (feasibility analysis in the doc).
- [ ] Preset deep targets (the Maths-Town-style exact centers) as strings.
- [ ] Keyboard/scroll zoom cadence tuned for depth (factor 0.7 per step
    reaches 1e-38 in ~86 steps — consider a "dive" multiplier in Deep mode).
- [ ] Non-square canvas in Deep: letterbox the square frame instead of
    requesting a squashed domain.

## Decision log (all decided 2026-12-07)

1. **Arithmetic: scientific decimal** — digit string + base-10 exponent,
   ~60–80 significant digits, schoolbook mul/add. Rationale: epsilon spans
   42 orders of magnitude (1e3 … 1e-38) so fixed-point would need ~270+
   bits *and* decimal conversion for CLI/display/session anyway; the CLI
   interchange format is decimal, so strings pass through untouched.
   `zoomAt`'s `1/0.7` factor doesn't terminate in decimal — rounding at the
   digit cap is acceptable (fidelity goal is "enough digits", not exactness;
   verified by Phase-4 drift test).
2. **UI/API: `Precision::Deep` enum value** — deep combines with nothing
   (`--fast` excluded, forced square, `single` only, Auto never selects it),
   so it is a fourth mutually-exclusive kernel choice, matching the existing
   combo and CLI flags 1:1. No orthogonal toggle.
3. **Past-the-wall UX: refuse + hint** — Auto/DF/Fast keep the `kEpsMin`
   (1e-14) stop, but the status area shows a hint ("switch Precision to Deep
   to go deeper") once epsilon approaches the wall. No implicit kernel
   switching; Deep is always an explicit user choice.