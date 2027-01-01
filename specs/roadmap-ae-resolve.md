# `rastr` Roadmap — Declarative AE / DaVinci Resolve-Class Engine

> **Verified baseline:** `main` @ `7f5f6cf` (pushed to `origin/main`).
> - Full 45.083s (`1,082` frames @ `24/1` fps, `1080×1080`) Keyflow scene on Intel Iris Xe Mesa GL `wgpu`:
>   - **CPU v5 (`.rbc` v0.1):** `35m50s`, `.rseq` `498 MB`
>   - **GPU v7 (IR v0.2):** `8m42s` (`4.1×` faster), `.rseq` `168 MB` (`3×` smaller), overall `MAE = 14.07`
>   - **1080p microbenchmark (30 3D quads):** CPU `747.3 ms` → GPU `37.1 ms` (**`20.16×` speedup**, `MAE = 0.1312`)
> - `unsafe_code = "forbid"` workspace-wide, zero `.unwrap()` / `.expect()` outside tests, frozen `.rbc` v0.1 intact (`tests/golden_frames.rs` byte-identical).

## Architectural North Star

`rastr` separates **compilation** from **drawing** permanently:
- **`rastr-compiler`** compiles declarative YAML scenes into compact, undrawn, deterministic **IR v0.2** bytecode + content-addressed SHA-256 resource pools.
- **`rastr-backend`** is a **dumb executor**:
  - CPU executor (`execute_frame_v2`) = pure safe Rust bit-exact golden reference.
  - GPU executor (`execute_frame_v2_gpu`, `--features gpu`, default OFF) = fast `wgpu` hardware accelerator verified against CPU (`MAE <= 1.0` / 255 code value).
- **Zero hidden drift:** integer frame indices + rational `fps`; every frame snapshot is referentially transparent.

---

## Phase 1 — Full GPU Offscreen Graph & IR v0.2 Completion
**Goal:** eliminate remaining CPU baking bottlenecks and bring full 45s 1080p renders under **1–2 minutes**.
- Implement `PushTarget`, `PopTarget`, and `CompositeTarget` in both `rastr-backend/src/v2.rs` (CPU golden) and `rastr-backend/src/v2_gpu.rs` (WGSL offscreen render-target stack).
- Move per-element `glow`, `gaussian_blur`, masks (`alpha`, `alpha_inverted`, `luma`, `luma_inverted`), and blend modes (`SrcOver`, `Multiply`, `Screen`, `Overlay`, `Add`, `Difference`) into GPU offscreen target chains instead of compile-time CPU texture baking.
- Add `DrawPath` vector opcode to IR v0.2 so `svg_path` / rounded rects / typography stay razor sharp at arbitrary 3D zoom.
- Validate Vulkan ICD execution in addition to Mesa OpenGL `wgpu` when installed on host.
- Implement deterministic GOP + delta `.rseq` v0.2 compression for IR instruction streams (keeping `O(1)` seek and 100% lossless determinism).

## Phase 2 — DaVinci Resolve-Class Color Pipeline
**Goal:** studio-grade, linear-light color management and grading.
- Canonical linear working space (`ACEScg` / linear Rec.709) cleanly separated from display encoding (`sRGB`, `Rec.709`, `PQ`/`HLG` later).
- Lift / Gamma / Gain / Offset primary color wheels (CPU golden + WGSL parity).
- Parametric RGB, Luma, and Hue-vs-Sat / Hue-vs-Hue curves.
- `.cube` 3D LUT loader with strict validation and deterministic trilinear/tetrahedral interpolation.
- HSL qualifier / chroma key matte generator integrated with the existing 4 mask modes.
- Headless scopes / diagnostics (histogram, waveform, RGB parade, vectorscope JSON export).

## Phase 3 — Unreal / Blender-Class 3D PBR & Optics
**Goal:** physically-based 3D rendering inside the deterministic frame contract.
- GGX metallic/roughness PBR microfacet BRDF (`DrawMesh3D` opcode in IR v0.2).
- HDR environment IBL (diffuse irradiance + prefiltered specular mip chain + BRDF LUT).
- Deterministic soft shadow maps (PCF / cascade-ready) for directional/spot lights.
- Per-pixel velocity-buffer motion blur (replacing brute-force 8× unconditional shutter accumulation).
- Gather-based bokeh DOF with foreground bleed handling and stateless `autofocus_center` / `autofocus_target`.
- glTF 2.0 mesh + skeletal/morph animation loader into content-addressed `ResourcePoolV2`.

### Lens distortion & natural vignette (optional, opt-in only)
- Planned opt-in `camera3d.lens.lens_distortion` (radial k1/k2 brown-conrady model plus optional `cos⁴θ` natural illumination falloff) evaluated statelessly per frame in the linear HDR stage for both CPU golden and GPU parity.
- Must remain strictly opt-in and default off so existing Keyflow scenes keep their authored framing and photometric response unchanged; never force distortion or vignette onto scenes that do not request it.

## Phase 4 — After Effects-Class Motion Graphics & Typography
**Goal:** expressive, resolution-independent motion graphics and VFX.
- Deterministic expression / graph evaluation layer (pure, sandboxed, zero side effects, integer-frame indexed).
- Trim paths, stroke dash/offset, and SVG/shape morphing.
- Full typography shaping (HarfBuzz-class ligatures/BiDi), text-on-path, and deterministic **fallback font chains** covering emoji (`🎶`) and CJK glyphs.
- Procedural noise / displacement / turbulent distort, film grain, radial/spectral chromatic aberration, and motion-vector retiming.
- Soft radial bokeh sprite particle mode for `particular`-style particle systems.

## Phase 5 — Audio DSP, Custom Shaders & Ecosystem
**Goal:** full headless production engine powering external GUIs, web editors, and CI pipelines.
- Deterministic audio DSP graph: parametric EQ, compressor/limiter, convolution/algorithmic reverb, and keyframed gain/pan automation.
- Sandboxed custom WGSL post/effect shader API validated via `naga` (zero `unsafe`).
- Stable library API + CLI/JSON schema + Python/TypeScript bindings so any timeline GUI (desktop or web) can treat `rastr` as its deterministic compile-and-render engine.

---

## Quality Gates (Every Phase)
- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- `cargo test --workspace`
- `cargo test --release -p rastr-backend --features gpu --test v2_gpu`
- `tests/golden_frames.rs` stays byte-identical (v0.1 frozen).
- Every new GPU pass has a deterministic CPU golden test asserting `MAE <= 1.0` (1/255 code value).
- Zero new `unsafe`, zero `.unwrap()`, zero `.expect()`, zero silent fallbacks outside tests.
