# rastr Compiler Specification (v0.1 upgraded frontend)

`rastr-compiler` is a pure, safe, deterministic YAML frontend that lowers scenes
to validated Layer 0 `FrameProgram`s (`Clear`, `FillSpan`, `BlitRect`,
`BlitPixels`). Passes run in fixed order:

1. `spec`: strict YAML parse (`deny_unknown_fields`) + semantic validation into
   `NormalizedScene` (including `compositions`).
2. `precomp`: recursive flattening of `use_comp` instances (namespaced ids,
   rational time remap composition, global/per-element `param_overrides`,
   cycle detection with stack trace). Simulations inside compositions are
   rejected explicitly.
3. `expand`: procedural `repeat` expansion (`<id>_<i>`, shifted `pos`/`range`).
4. `sim`: deterministic physics/particle bake across `0..frames`.
5. `eval`: per-frame motion evaluation at integer frame `t` (fractional sampling
   for motion blur), time remapping, and parent hierarchy resolution.
6. `lower`/`composite`: fast-path `BlitRect` or software compositor
   `BlitPixels`, then `FrameProgram::validate()`.

## Animation, transforms, and parenting

- Keyframe tracks: `pos`/`dim` accept `[x, y]` (static), v0.1 `{ from, to,
  ease[, physics] }`, `{ keyframes: [{ frame, value, ease_out }, ...] }`, or a
  `track:` block (`pos`, `dim`, `anchor`, `scale`, `rotation`, `skew`,
  `opacity`).
- Easing curves (`Curve`): `hold`, `linear`, `ease_in`, `ease_out`,
  `ease_in_out`, `cubic_bezier: [x1, y1, x2, y2]` (or
  `{ type: cubic_bezier, x1, y1, x2, y2 }`), and
  `spring: { stiffness, damping, mass }`. All solvers use deterministic
  fixed-iteration arithmetic (no platform libm).
- `Transform2D` channels: `position`, `anchor`, `scale`, `rotation` (degrees),
  `skew` (degrees, x-shear), `opacity` (`0..=1`). Either top-level fields or a
  `transform:` block. Matrix order:
  `T(position) * R(rotation) * Skew(skew) * S(scale) * T(-anchor)`.
- `parent: <id>` on elements forms a scene graph. Parents must exist; cycles
  are rejected with the full path (`a -> b -> ... -> a`). World 3x3 affine
  matrices resolve in topological order.

## Deterministic simulation (`sim`)

- Substep count per frame: `max(1, ceil(fps.num / fps.den))`; `dt_frame =
  fps.den / fps.num` seconds, fixed semi-implicit Euler substeps.
- `simulation: { type: gravity, g: [gx, gy], velocity?: [vx, vy], restitution?,
  drag? }` integrates the element from its evaluated start position, bouncing
  against canvas bounds (`restitution` in `0..=1`, `drag >= 0`).
- `simulation: { type: particle_emitter, seed, spawn_rate, lifetime, pos?,
  spread, speed, gravity, dim?, fill_over_life?, restitution?, pre_roll?,
  soft? }` uses
  SplitMix64 seeded only by `seed`; particle colors interpolate through
  `fill_over_life` stops (`#rrggbb`); particles bounce against canvas bounds.
  Same seed + YAML produces byte-identical trajectories. `soft: true` renders
  each particle with a deterministic radial-falloff bokeh sprite instead of a
  hard rect (default `false`, existing outputs unchanged).

## Compositing, shapes, masks, and effects (`composite`, `effects`)

- Fast path: opaque `Rect` (no corner radius), `Normal` blend, opacity 1, no
  mask/effects, and world transform a pure translation -> emits `Op::BlitRect`
  with zero `BlitPixels`. Elements with no-op effects (e.g. `motion_blur`
  `samples: 1`, `box_blur` radius 0, identity `color_grade`) also take the fast
  path.
- Everything else renders in software into a premultiplied RGBA layer buffer
  using inverse affine rasterization (bilinear 2x2 supersampling or `nearest`),
  blends onto an opaque canvas with source-over/premultiplied math, and emits
  the affected region as `Op::BlitPixels` (u8 quantized bytes are mirrored back
  into the canvas so later layers stay exact). Final u8 clamping happens only at
  output.
- Shapes: `rect` (with optional `corner_radius`), `ellipse`, `circle`, `polygon`
  (`points: [[x, y], ...]`).
- Blend modes: `normal`, `multiply`, `screen`, `add`, `overlay`, `difference`.
- Masks: `mask: { target: <id>, mode: alpha | inverted_alpha | luma }`.
- Effects (per-element `effects` / alias `post_effects`, global
  `post_effects`): `box_blur { radius }`, `color_grade { brightness, contrast,
  saturation, gamma }`, `motion_blur { samples, shutter_angle }` (samples
  1..=64, sub-frame transform sampling in `[t - shutter, t]`; `samples: 1`
  matches the unblurred path exactly). At most one `motion_blur` per stack.
- `plan_summary` reports canvas/fps/frames, each expanded element's range with
  `path blit_rect|blit_pixels` and `sim gravity|particle_emitter`, sim count,
  and post-effect count.

## Multi-file projects (`main.yaml`) and incremental linking (`project`)

`rastr-compiler::project` implements the real compiler+linker workflow for
multi-file projects; `rastr-backend` remains a dumb executor with zero
knowledge of folders, groups, or manifests.

```yaml
# main.yaml (strict deny_unknown_fields)
canvas:
  width: 160
  height: 90
  fps: 24/1
  frames: 16
  background: "#05070a"
groups:                     # required, non-empty; declaration order = composite order
  - name: group_a           # optional (defaults to path directory/file stem)
    path: groups/group_a    # directory containing group.yaml, or a YAML file
    start_frame: 0          # global frame where local frame 0 plays (< frames)
    range: [4, 14]          # optional global [start, end) active window
    blend: normal           # optional blend mode (default normal)
    opacity: 0.75           # optional finite value in [0, 1] (default 1)
post_effects: [...]         # optional display-space EffectSpec list
audio: [...]                # optional master rastr_audio AudioClipSpec list
fx: [...]                   # optional master AudioFx chain (aliases audio_fx, master_fx)
```

- Each `groups/<name>/group.yaml` is a normal self-contained scene compiled at
  local frames `0..N` into a content-addressed `.rseq` v2 object at
  `<cache_dir>/<sha256>.rseq`. Default `cache_dir` is
  `<project_dir>/.rastr-cache`.
- **Strict cache key:** the SHA-256 key hashes a versioned domain separator,
  the raw `group.yaml` bytes, and every referenced external asset file (YAML
  string scalars resolving to existing regular files relative to the group
  directory plus transitive `.gltf` `buffers[].uri` / `images[].uri`), over
  sorted group-relative paths and file bytes. Editing a group YAML or any of
  its referenced assets invalidates only that group's key; unchanged groups are
  exact cache hits (no recompile, cache file bytes unchanged).
- **Linking:** per-group `ResourcePoolV2` entries are merged by SHA-256 content
  hash per resource category (deduplicating shared assets across groups) and
  every local resource id in every `OpV2` is remapped to the merged pool slot.
  Each active group frame is wrapped in `PushTarget` / group ops / `PopTarget`
  / `CompositeTarget` at its declared timeline placement (`start_frame`,
  optional `range`, `blend`, `opacity`), with group-internal target ids shifted
  by the wrapper base. Linked programs are validated against the merged pool.
- Group scenes must match the manifest canvas width/height/fps or fail loudly;
  group-local `audio`/`fx` are rejected because master audio is declared only in
  `main.yaml`. Project-level `post_effects` support display-space effects only
  (linearly-HDR-only effects fail with an explicit error).
- CLI entry point: `rastr build <main.yaml> [--gpu] [--render] [--out-dir DIR]
  [--cache-dir DIR] [--stitch]` (see `docs/cli.md`).

## Deterministic noise / turbulent displacement (`turbulent_displace`)

Global `post_effects` may declare `type: turbulent_displace` with strict keys:
`seed` (`u64`), `frequency` (finite in `(0, 1024]`), `octaves` (`1..=8`),
optional `persistence` in `[0, 1]` (default `0.5`), `amplitude_px` finite
`>= 0` (default `12.0`), and `speed` finite cycles/second (default `0.0`).
Unknown keys, negative/non-integer seeds, negative/zero frequency, invalid
ranges, and non-finite values fail loudly. The effect is emitted as
`PostOpV2::TurbulentDisplace` (display post-op tag 21), evaluated in display
space with two decorrelated integer-hash value-noise FBM fields (mirrored
bit-for-bit in WGSL), clamped bilinear resampling, deterministic animation
from the frame header's integer `frame_index` and rational `fps` (no float
seconds are stored in IR), and a bit-identical identity at `amplitude_px == 0`.
CPU golden and GPU parity are covered by deterministic tests (`MAE <= 1.0`).

## Wave D VFX post-effects (`zoom_blur`, `swirl`, `circular_ripple`, `edge_glow`, `replace_color`, `pixelate`, `spectral_map`, `radial_rays`)

Strict YAML effect types (aliases in parentheses) lower to per-element
`EffectSpec` variants and display-space IR v0.2 post ops:

| YAML `type` | Fields (defaults) | Validation |
| --- | --- | --- |
| `zoom_blur` (`zoomblur`) | `center?` `[0.5, 0.5]`, `strength?` `0.25`, `samples?` `16` | `center` finite in `[0, 1]^2`; `strength` in `[0, 2]`; `samples` in `[2, 64]`. `strength: 0` is a no-op. |
| `swirl` | `center?` `[0.5, 0.5]`, `radius?` `128`, `strength?` `1.0`, `angle_deg?` `90` | `radius >= 0`; `strength` in `[-4, 4]`; `angle_deg` in `[-360, 360]`. Zero radius/strength/angle is a no-op. |
| `circular_ripple` (`circularripple`) | `center?`, `frequency?` `4.0`, `amplitude?` `8.0`, `phase?` `0.0`, `radius?` `256`, `falloff?` `0.25` | `frequency` in `(0, 1024]`; `amplitude >= 0`; `phase` finite; `radius >= 0`; `falloff` in `[0, 1]`. |
| `edge_glow` (`edgeglow`) | `color?` `#ffffff`, `threshold?` `0.05`, `intensity?` `1.0`, `radius?` `4.0` | `threshold` in `[0, 1]`; `intensity` in `[0, 16]`; `radius` in `[0, 64]`. |
| `replace_color` (`replacecolor`) | `target_color?` `#000000`, `new_color?` `#ffffff`, `tolerance?` `0.15`, `softness?` `0.1` | `tolerance`/`softness` in `[0, 1]`. |
| `pixelate` | `block_size` required | integer in `[1, 1024]`; `1` is a no-op. |
| `spectral_map` (`spectralmap`) | `phase?` `0.0`, `spread?` `1.0`, `mix?` `1.0` | `phase`/`mix` in `[0, 1]`; `spread` in `[0, 4]`; `mix: 0` is a no-op. |
| `radial_rays` (`radialrays`) | `center?`, `intensity?` `1.0`, `decay?` `0.9`, `samples?` `24`, `threshold?` `0.6` | `intensity` in `[0, 16]`; `decay` in `[0, 1]`; `samples` in `[2, 64]`; `threshold` in `[0, 1]`. |

Unknown keys, non-finite numbers, negative radius/frequency/block size, or
out-of-range strengths/samples fail loudly at YAML parse and IR validation.
Global `post_effects` and per-element `effects` both accept these ops (they are
display-space ops, unlike linear-HDR grading). `--plan` prints one
`post_effect <name> display ...` line per op with the exact lowered math (see
`rastr_compiler::lower::post_effect_plan_lines`). CPU golden implementations
live in `rastr_ir::post::apply_*`; WGSL shaders in
`rastr_backend::v2_gpu_wgsl` mirror them and are covered by Vulkan parity tests
(`MAE <= 1.0`).

## Reusable compositions / pre-comps

```yaml
compositions:
  spinner:
    elements:
      - id: inner
        range: [0, 30]
        pos: [0, 0]
        dim: [10, 10]
        fill: "#ffffff"
elements:
  - id: a
    use_comp: spinner
    range: [0, 60]         # optional outer active window
    time_offset: -5
    speed: 2/1             # local = time_offset + outer * speed
    pos: [10, 10]          # top-level fields act as base global overrides
    param_overrides:       # direct fields (global) or inner-id map
      inner:
        fill: "#ff0000"
```

- Top-level `pos` (or `transform.position`) on a `use_comp` instance is a group
  origin/parent translation: flattening emits an implicit transform-only parent
  node (`dim: [0, 0]`) with the instance id, and inner root elements attach to
  it. Group `pos` supports static/tween/keyframes in the containing timeline
  and translates all inner elements without clobbering their relative
  positions. `param_overrides` remains the explicit override mechanism
  (including per-element `pos`, interpreted relative to the group origin);
  other top-level drawable fields remain global overrides merged with
  `param_overrides`.
- Instances namespace inner ids as `<instance>__<inner>` (nested prefixes
  compose); inner `parent`/`mask.target` references are rewritten.
- Time remaps compose rationally; `f64` conversion only happens when sampling
  leaf animation channels. Tween progress uses the element's local range.
- Unknown compositions and recursive composition cycles fail loudly with the
  expansion stack trace (`CompositionCycle { stack }`).

## Error policy

Unknown YAML keys, duplicate ids, invalid ranges/colors/fps, non-finite values,
negative dimensions, unknown shapes/curves/blends/effects, invalid masks,
unknown parents/mask targets, parent/composition cycles, unsupported
composited emitters, and failed Layer 0 validation all return explicit
`CompileError` values with element/scope context. No silent clamping of
geometry, dropping of frames, or fallback defaults.


## v2 declarative media, typography, 3D, and motion pass

- Shapes: `text` (procedural `text.rs` with deterministic built-in 8x8 bitmap
  glyphs or `ttf-parser` outline fill, `typewriter` track), `image` (PNG/JPEG
  decode + contain/cover/stretch), `svg_path` (`M/L/H/V/C/Q/Z` flattening +
  nonzero fill/stroke), `video` (ffmpeg frame extraction cache), and `model3d`
  (software 3D pipeline in `scene3d.rs`).
- Scene 3D: optional keyframeable `camera3d {pos,target,up,fov_deg,near,far}`,
  static `lights` (`directional`, `point`, `ambient`), optional linear depth
  `fog`; elements use `transform3d` channels with inline or `track:` keyframes.
- `.obj` parser supports `v`, `vn`, `f` (fan triangulation, automatic face
  normals when `vn` absent) and rejects malformed indices.
- Software renderer: deterministic `Vec3`/`Mat4`, backface culling, near/far
  clipping, perspective projection, barycentric rasterization with `f64`
  Z-buffer, `Flat`/`Lambert`/`BlinnPhong` shading, depth fog.
- Curves add `Bounce`, `Elastic`, `Cyclic { period }`.
- Elements support procedural `move_effects` (`oscillate`, `swing`,
  `auto_shake`, `pulse`, `echo`) applied deterministically from integer frame
  time and rational FPS.
- `repeat` supports `mode: linear | radial {radius,start_deg,sweep_deg} |
  grid {cols,spacing}`.


## v3 effects, unified 3D layers, masks, and text layout

- Masks: `alpha`, `alpha_inverted`/`inverted_alpha`, `luma`, `luma_inverted`;
  `matte_only` layers are hidden from direct output and used only as mask sources.
- Effects: `box_blur`, `gaussian_blur`, `glow`/`bloom`, `color_grade`,
  `hue_saturation`, `invert`, `sharpen`, `unsharp_mask`, `drop_shadow`, `stroke`,
  `motion_blur` (deterministic pure-Rust implementations on premultiplied RGBA).
- Unified 3D: elements with `is_3d` (or nonzero `z`/`rotate_x`/`rotate_y`/
  `rotate_z`) or scenes with `camera3d` render 2D layers as perspective-correct
  textured quads in the same `f64` Z-buffer as `.obj` meshes, with full 3D
  parent hierarchies, opaque-first + depth-sorted alpha compositing, and camera
  `dof` blur. Pure 2D scenes keep the affine fast path.
- Text: `overflow: visible|clip` fits tight boxes with padding; `animators`
  animate per-character/per-word `opacity`, `scale`, and `y_offset` (plus an
  optional Keyflow color-sweep `color`/`selector_start` fill) from a
  progress channel with optional stagger.
- Shapes: `linear_gradient {start_color, end_color, angle}`.

## Physical camera & optical pipeline (`camera_optics`)

Optional `camera3d` fields (all default off so existing scenes stay byte-identical):

```yaml
camera3d:
  exposure_ev: 0.0          # EV stops, multiplier 2^ev, range [-30, 30]
  tone_map: none            # none | reinhard | aces_filmic | agx
  shutter:                  # physical temporal integration
    angle_deg: 180.0        # (0, 360]
    phase_deg: -90.0        # offset relative to frame center
    samples: 8              # [1, 32]
  lens:                     # physical thin-lens DOF (mutually exclusive with legacy dof)
    focal_length_mm: 35.0
    sensor_width_mm: 36.0
    f_stop: 2.8
    focus_distance: 1500.0  # > focal_length_mm, animatable AnimScalar
    max_coc_px: 24.0
    lens_distortion:        # opt-in Brown-Conrady radial distortion (default off)
      k1: 0.0               # [-1, 1]
      k2: 0.0               # [-1, 1]
    cos4_vignette: false    # bool (true=1.0, false=0.0) or strength in [0, 1]
  bloom:                    # linear HDR optical bloom
    threshold: 1.0
    soft_knee: 0.5
    intensity: 0.5
    octaves: 5              # [1, 8]
```

- **Linear HDR working space:** scene sRGB pixels are converted to linear
  Rec.709, composited/premultiplied over the linearized background, and kept
  unclamped until final tone mapping and sRGB encoding.
- **Shutter motion blur:** with `samples > 1`, the entire scene (camera rig,
  keyframes, transforms, masks/effects) is evaluated at deterministic
  `t_k = frame + (phase_deg + (k + 0.5)/samples * angle_deg)/360` sub-frame
  times and accumulated in linear HDR, divided by `samples`.
- **Adaptive shutter sampling:** stateless per frame, the compiler estimates
  max projected screen displacement of active elements + camera across the
  shutter interval. `<= 0.25 px` uses one center sample (bit-identical to
  `samples: 1`); larger motion scales in powers of two with target step
  `<= 0.5 px` up to configured `samples`; non-finite motion (element/particle
  state appearing or disappearing inside the window) uses full `samples`.
- **Thin-lens DOF:** per-pixel CoC from the linear view-space Z-buffer:
  `CoC_mm = |z - d| / z * f^2 / (N * (d - f))`, converted to pixels via
  `width / sensor_width_mm`, clamped to `max_coc_px`; a deterministic
  Vogel-disk gather kernel (8/16/32 taps by radius) weights neighbors by their
  own CoC so foreground blur bleeds naturally without sharp-background haloing.
- **Lens distortion & natural vignette (opt-in):** `lens.lens_distortion.k1`
  and `k2` (each in `[-1, 1]`) resample the linear-HDR buffer around the
  frame center with `scale = 1 + k1 * r_norm^2 + k2 * r_norm^4` and clamped
  bilinear filtering; `lens.cos4_vignette` (boolean or strength in `[0, 1]`)
  multiplies premultiplied linear RGB by
  `1 + s * (cos^4(theta) - 1)` where
  `theta = atan(r_norm * tan(fov/2))`, preserving alpha. Both default off,
  emitting no new `PostOp`; only nonzero values emit `postop lens_distortion`
  after `Dof` and before `Exposure`/`ToneMap`.
- **Optical bloom:** soft-knee bright pass in linear HDR, multi-octave mip
  pyramid where downsample uses exact box-overlap resampling and each level is
  normalized Gaussian-blurred, then normalized weighted bilinear upsample and
  additive mix.
- **Opt-in `hdr_bloom`:** `camera3d.hdr_bloom: {threshold, intensity, radius}`
  (default off) emits `PostOpV2::HdrBloom` after `Exposure`/`Bloom` and before
  `ToneMap`. Hard bright pass only fires strictly above `threshold > 1.0`
  (`max(r,g,b) > threshold`), separable Gaussian blur (`sigma = radius / 2`,
  half-width `ceil(3 * sigma)` clamped to 192, clamped edges), additive
  `rgb + bloom * intensity` preserving alpha; SDR content at or below `1.0`
  never blooms. Validation rejects `threshold <= 1.0`, `intensity` outside
  `[0, 16]`, and `radius` outside `(0, 64]`.
- **Tone maps:** `none` (linear clamp), `reinhard` (`x/(1+x)`), `aces_filmic`
  (Narkowicz 2015 fitted curve), `agx` (log encoding + inset/outset matrices +
  smooth sigmoid).
- Physical `shutter.samples > 1` conflicts explicitly with global
  `post_effects` `motion_blur`, and `lens` conflicts with legacy `dof`.
- `plan_summary` prints `camera_optics` exposure/tone_map plus `shutter`,
  `shutter_adaptive`, `lens`, `lens_distortion` (when active), `bloom`, and
  `hdr_bloom` lines when active.
- Resampling / sub-range rendering: `compile_scene_at_times(scene, times,
  fps)` evaluates full keyframe tracks at exact continuous times without
  slicing/clamping outer keys. `tools/convert_keyflow.py
  --preview-start/--preview-end/--preview-fps` writes `preview.json` with the
  exact source frame times.

## Parallel frame compilation and streaming output

- `compile_scene_streaming(scene, jobs, on_frame)` expands and bakes
  simulations once, preloads immutable assets, then compiles frames with
  `std::thread::scope` workers (pure safe Rust, no new dependencies).
- `jobs == 1` runs sequentially on the calling thread. `jobs > 1` uses a
  bounded in-flight window of `2 * jobs` frames and delivers `.rbc` bytes to
  `on_frame` strictly in ascending frame index order; the first error (lowest
  frame index) is propagated after joining all workers cleanly.
- Asset payloads use immutable `Arc` values; each worker owns a cloned cache
  view, and video frame extraction uses unique temp paths with atomic rename
  and explicit error propagation.
- `compile_scene_to_rbc_with_jobs(scene, jobs)` returns the ordered `.rbc`
  bytes; `compile_scene_to_rbc` remains the sequential compatibility path.
- CLI `rastr compile --emit-rseq` streams frames through `compile_scene_streaming`
  directly into `RseqWriter`, keeping peak memory proportional to `jobs` rather
  than total frames. `--jobs <N>` defaults to available parallelism and rejects
  `0`; all job counts produce byte-identical `.rbc`/`.rseq` output.

## Phase 4+5: custom WGSL shaders, instanced 3D bokeh particles, and trim paths

### Camera-stage custom WGSL shader (`post_effects: type: custom_shader`)

```yaml
post_effects:
  - type: custom_shader
    stage: camera               # only valid stage in post_effects
    path: shaders/crt_scanlines.wgsl
    params: [[scan, density, vignette, chroma], [roll, 0, 0, 0]]  # up to 4 vec4s
```

- The file is read relative to the scene directory, interned into
  `ResourcePoolV2.shaders` with stage `camera`, and validated via `naga` (syntax,
  `fs_main` fragment entry point, capabilities, exact binding names/types/counts
  for `uniforms`, `t_color`, `t_depth`, `t_velocity`, `s_input`).
- Emitted as `postop custom_shader <shader_id> <16 params>` on the linear-HDR
  accumulation buffer immediately before `ToneMap` (alongside primary grade /
  LUT / curves). Requires a physical/linear-HDR camera pipeline; using it on a
  pipeline without linear accumulation fails loudly.
- `--plan` prints `post_effect custom_shader stage camera ...` plus the exact
  uniform/binding contract. CPU-only execution fails loudly with
  `BackendError::UnsupportedV2Op`.
- `stage: scene_3d` in `post_effects` is rejected; use the element shape below.

### Scene_3d instanced custom shader (`shape.type: custom_shader_3d`)

```yaml
elements:
  - id: bokeh_particles
    range: [0, 1]
    pos: [0, 0]
    dim: [512, 512]
    shape:
      type: custom_shader_3d
      stage: scene_3d            # required
      path: shaders/bokeh_particles.wgsl
      instances: 220             # 1..=4096
      seed: 20261227
      bounds_min: [-3.4, -0.9, -2.8]
      bounds_max: [3.4, 2.2, 2.8]
      size_world: 0.075
      speed: 0.3                 # world units / second (t = frame_index / fps)
      depth_test: true
      params: [[r, g, b, intensity], [r, g, b, softness], ...]
```

- Interned with stage `scene_3d` and validated via `naga` (`fs_main` with
  `@location(0..3)` inputs, `uniforms`/`t_shadow`/`s_shadow` bindings).
- Emitted inside the shutter accumulation pass after scalar 3D draws as
  `draw_custom3d <shader_id> <instances> <seed> ...`; shares the same camera
  projection (`view_proj`), `Depth32Float` Z-buffer, lighting state, and
  directional shadow map as `DrawMesh3D`. Depth test uses `LessEqual` without
  depth writes so particles are occluded behind meshes and blend in front.
- Element effects, masks, non-normal blend modes, and opacity != 1.0 are
  rejected loudly (fold them into the shader/params).
- CPU-only execution fails loudly with `BackendError::UnsupportedV2Op`.

### SVG trim paths (`svg_path`)

`shape: { type: svg_path, data, fill?, stroke?, trim_start?, trim_end?, trim_offset? }`

- `trim_start`, `trim_end`, and `trim_offset` accept a static number, a
  `{from, to, ease|curve}` tween, or a `keyframes` track; every value must be
  finite and within `[0, 1]` (validated loudly).
- Normalized arc length covers all subpaths in order; the visible window is
  `[trim_start + trim_offset, trim_end + trim_offset]` wrapped modulo 1.
  The bounding-box fit always comes from the untrimmed path so line-draw
  animation stays fixed in place. Identity trim `(0, 1, 0)` is bit-identical to
  untrimmed rendering.


## Textured glTF 2.0 PBR, HDR environment IBL, and expression channels

- **glTF 2.0 loader (`rastr-compiler::gltf`)**: pure-safe JSON/GLB parser with
  strict validation for triangle primitives (`POSITION`, optional `NORMAL`,
  `TEXCOORD_0`, indexed or non-indexed), node transforms (matrix or TRS),
  external/data-URI buffers, and embedded/external PNG/JPEG PBR textures
  (`baseColorTexture`, `metallicRoughnessTexture`, `normalTexture`). Sparse
  accessors, normalized integer attributes, non-triangle modes, multiple
  materials, alpha-mapped base color, malformed GLB chunks, and out-of-range
  accessors fail loudly. Textures are interned into `ResourcePoolV2.textures`
  with SHA-256 dedup; normal maps require mesh normals and texcoords.
- **PBR textures and normal mapping**: CPU golden (`rastr-backend::pbr`) and
  WGSL mesh shaders sample base-color (sRGB decoded), metallic-roughness
  (`G` = roughness, `B` = metallic), and tangent-space normal maps using
  deterministic bilinear filtering and identical per-vertex tangent frame math
  (`compute_mesh_tangents`), achieving CPU/GPU parity MAE <= 1.
- **HDR IBL**: `rastr_ir::parse_hdr` loads Radiance `.hdr` (RGBE, flat/new RLE)
  into `EnvironmentV2`, precomputing deterministic diffuse irradiance, GGX
  prefiltered specular cube maps, and a split-sum BRDF LUT. `camera3d.environment`
  or `lights: [{type: environment}]` (at most one; conflicts fail loudly) emits
  `set_lighting ... environment`, replacing the studio-gradient IBL; omitting
  it keeps the analytic studio default.
- **Expression channels**: `AnimScalar::Expr` parses `{expr: "..."}` with a
  sandboxed recursive-descent evaluator (arithmetic, `sin`, `cos`, `clamp`,
  `lerp`, variables `frame`, `fps`, `t`). Evaluation is pure/deterministic and
  fallible: syntax errors fail at parse, runtime domain errors fail at compile
  with `CompileError::InvalidExpression`.


## Wave A — 3D animation, color completion, vector DrawPath, ecosystem

- **glTF 2.0 skeletal skinning + morph targets**: `gltf.rs` parses `skins` (`joints`, `inverseBindMatrices`), `JOINTS_0`/`WEIGHTS_0` (FLOAT or normalized U8/U16 weights), morph `targets` (POSITION/NORMAL deltas, mesh/node weights, weights animation), and node `translation`/`rotation`/`scale` LINEAR/STEP animations; unsupported accessors/interpolation fail loudly. `GltfModel::evaluate_mesh(frame, fps)` evaluates linear-blend skinning and morph weights deterministically at integer frame + rational fps; the v0.2 emitter reposes animated glTF meshes per frame into content-addressed `DrawMesh3D` meshes.
- **Point/spot lights**: YAML `lights` accepts `point` (optional `range`, default `10.0`) and `spot` (`pos`, `target`, optional `color`/`intensity`/`range`/`inner_angle_deg`/`outer_angle_deg`). PBR shading adds deterministic inverse-square + smooth range-window attenuation and smoothstep cone falloff to directional light and ambient/IBL. `DrawMesh3D` carries optional per-object screen-space velocity (pixels/frame) consumed by `VelocityMotionBlur` identically on CPU and GPU.
- **Color pipeline**: `.cube` `lut3d` accepts `interpolation: trilinear | tetrahedral` (default trilinear). `curves` accepts optional `hue_vs_sat` (hue fraction -> saturation multiplier in `[0, 2]`, identity `1.0`) and `hue_vs_hue` (hue fraction -> offset turns in `[-1, 1]`, identity `0.0`) baked with the monotone cubic spline at 1024 samples. Global `hsl_qualifier` (aliases `hsl_key`/`chroma_key`) builds a display-space chroma-key matte with `matte_mode: alpha | alpha_inverted | luma | luma_inverted`. Scene-level `working_space: linear_rec709 | acescg` (default `linear_rec709`) converts the linear-HDR buffer to ACEScg around grading and back to Rec.709 before tone mapping using explicit matrices. **PQ/HLG are not implemented.**
- **Vector DrawPath**: `ShapeSpec::SvgPath` accepts `data` as a string or morph keyframe list `[{frame, data}]` (compatible topology required; incompatible command topology fails loudly), `stroke.join`, `stroke.cap`, `dash`, `dash_offset`, and existing trim channels. For plain 2D `svg_path` elements (no camera3d/parent/mask/effects, Normal blend), the emitter lowers `PathV2` (content-addressed in `ResourcePoolV2.paths`) + `OpV2::DrawPath` instead of rasterizing a texture; complex/3D cases keep the texture fallback. Trim offset wrapping emits up to two disjoint `DrawPath` ops; CPU and GPU share 4x4 supersampled nonzero-winding fill/stroke coverage (`MAE <= 1.0`).
- **Plan accuracy**: `--plan` prints light `range`/spot cone fields, `working_space` conversion when opted in, `svg_path` static/morph/dash/join/cap/trim lines, `lut3d` interpolation token, hue-curve identity/control points, and the `hsl_qualifier` matte formula.
- **Ecosystem**: `rastr schema [--kind scene|plan|scopes|all]` exports deterministic JSON Schema (draft 2020-12) documents; Python/TypeScript thin CLI JSON wrappers live under `bindings/`; library entry points are documented in `docs/library-api.md`. `.rseq` v2 format version is 8 (adds `paths`, `hue_curves`, and `instances` pools); IR v0.2 binary format version is 3.

## Wave C — instanced DrawMesh3D, AOV export, hdr_bloom, 3D extruded text

- **Instanced `model3d`:** `shape.instances` accepts exactly one of an explicit
  `list` or a deterministic procedural `grid` (`count: [nx, ny, nz]`,
  `spacing`, optional `origin`, `seed`, `jitter`, `scale`, `tint`). Grid cells
  are enumerated `z` outer, `y`, `x` inner as `origin + index * spacing` plus
  deterministic `SplitMix64(seed)` per-axis jitter in `[-jitter, jitter]`.
  Each placement carries a local affine matrix
  `T(pos) * Rx(rot_x) * Ry(rot_y) * Rz(rot_z) * S(scale)` multiplied by the
  element's resolved 3D world matrix, and a linear RGBA tint multiplier
  (RGB scales `base_color` and `emissive`, including HDR values `> 1.0`;
  alpha scales op opacity). The emitter interns one content-addressed
  `InstanceBufferV2` per frame into `ResourcePoolV2.instances` (deduplicated
  by SHA-256) and lowers the element to a single `OpV2::DrawMesh3DInstanced`
  replacing `N` separate `DrawMesh3D` ops, keeping `.rseq` tiny for hundreds
  or thousands of identical blocks. Invalid/zero/negative counts, overflowing
  products, zero/degenerate scales, negative tint RGB, tint alpha outside
  `[0, 1]`, empty lists, both/neither `list`/`grid`, and unknown keys all fail
  loudly. CPU golden and `wgpu` hardware-instanced rendering (including
  shadows, PBR, point/spot lights, and per-instance opacity runs) assert
  `MAE <= 1.0`.
- **3D extruded block text (`shape.type: text3d`):** deterministic voxel
  rasterization of the built-in `font8x8` font extruded into a watertight mesh
  with outward per-face normals, centered at the local origin (`x` occupied
  glyph columns, `y` `-4..+4`, `z` `[-extrude/2, +extrude/2]`). `text` is
  single-line `1..=64` chars (unknown glyphs/newlines fail loudly), `extrude`
  integer `1..=16` (default `1`), `letter_spacing` integer `0..=8` (default
  `1`), `material` required (emissive supplies the glowing face color). The
  generated mesh interns into `ResourcePoolV2.meshes` and renders through the
  real Z-buffer as `DrawMesh3D` with shadows, lights, and bloom; requires IR
  v0.2 (the v0.1 lowerer rejects `text3d` and instanced `model3d` loudly).
- **AOV breakdown export (`--aov`):** opt-in `depth,normal,albedo,emission,velocity`
  export from a dedicated deterministic linear pass over `DrawMesh3D` /
  `DrawMesh3DInstanced` draws without changing the beauty framebuffer
  (`MAE == 0`). AOV buffers are linear `f32` RGBA planes (`AovBuffersV2`) with
  canonical visualization mapping; CPU and GPU visualizations assert
  `MAE <= 1.0` and non-trivial output for every pass.
