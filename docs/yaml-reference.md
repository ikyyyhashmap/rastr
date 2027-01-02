# YAML Scene Reference

`rastr` parses a single YAML document into `SceneSpec` using strict
deserialization: every mapping rejects unknown keys (`deny_unknown_fields` or an
explicit key whitelist in custom deserializers), and validation rejects invalid
values with the offending element id and field path. There are no silent
defaults for missing geometry, colors, or malformed assets.

The working examples are [../examples/hello.yaml](../examples/hello.yaml),
[../examples/showcase.yaml](../examples/showcase.yaml), and the multi-file project
[../examples/project_demo/main.yaml](../examples/project_demo/main.yaml). Normative
pass-by-pass semantics are in [../specs/compiler.md](../specs/compiler.md) and
[../specs/audio.md](../specs/audio.md).

## Project manifests (`main.yaml`)

`rastr build <main.yaml>` links a multi-file project. `main.yaml` is strict
(`deny_unknown_fields`) and separate from scene YAML:

| Key | Type | Required | Constraints |
| --- | --- | --- | --- |
| `canvas` | mapping `{width, height, fps, frames, background}` | yes | Global timeline canvas; every group scene must match `width`/`height`/`fps`. |
| `groups` | list of group references | yes (non-empty) | Composited in declaration order (below). |
| `post_effects` | list of display-space effects | no | Applied after composited group targets (outside shutter accumulation); linear-HDR-only effects (`primary_grade`, `lut3d`, `curves`, `custom_shader`) fail loudly. |
| `audio` | list of audio clips | no | Master audio mixed via `rastr_audio` (`AudioClipSpec`). |
| `fx` | list of audio effects | no | Master audio effect chain (aliases `audio_fx`, `master_fx`). |

Each `groups` entry accepts:

| Field | Type | Required / default | Meaning |
| --- | --- | --- | --- |
| `name` | string | optional (derived from path) | Group identifier used in build output and diagnostics. |
| `path` | string | yes | Group directory containing `group.yaml`, or a group YAML file; resolved relative to `main.yaml`. |
| `start_frame` | `u64` | default `0` | Global frame where group local frame 0 plays (`< canvas.frames`). |
| `range` | `[start, end)` | optional | Global timeline active window; `0 <= start < end <= canvas.frames`. |
| `blend` | string | default `normal` | `normal`, `multiply`, `screen`, `add`, `overlay`, `difference`. |
| `opacity` | number | default `1.0` | Finite value in `[0, 1]`. |

Each group YAML is a normal self-contained scene compiled at local frames `0..N`
into a content-addressed `.rseq` cache object `<cache_dir>/<sha256>.rseq`
(default cache dir `<project_dir>/.rastr-cache`). The SHA-256 cache key covers
the raw `group.yaml` bytes plus every referenced external asset (including
transitive `.gltf` buffer/image URIs), so editing group A recompiles only group
A while group B remains an exact cache hit. Group scenes must not declare their
own `audio`/`fx`. Linked output deduplicates identical assets across groups by
SHA-256 and validates against the merged `ResourcePoolV2`.

## Top-level document (`SceneSpec`)

| Key | Type | Required | Default | Meaning |
| --- | --- | --- | --- | --- |
| `canvas` | mapping (`CanvasSpec`) | yes | — | Dimensions, rational FPS, frame count, background. |
| `elements` | list of `ElementSpec` | yes | — | Drawables in painter's order (bottom to top). May be empty (background only). |
| `post_effects` | list of effects | no | `[]` | Global effect stack applied to the whole frame. |
| `working_space` | string | no | `linear_rec709` | Opt-in linear working space: `linear_rec709` (bit-identical default) or `acescg` (converts to ACEScg around the linear-HDR grade chain via explicit Rec.709 <-> ACEScg matrices, then back to Rec.709 before tone mapping). PQ/HLG are not implemented. |
| `compositions` | mapping `name -> {elements: [...]}` | no | `{}` | Reusable pre-compositions invoked with `use_comp`. |
| `camera3d` | mapping | no | default camera | Declarative 3D camera (`pos`, `target`, `up`, `fov_deg`, `near`, `far`; all keyframeable). Optional `environment: path` or `{path, intensity}` selects a Radiance `.hdr` environment replacing studio IBL. |
| `lights` | list of light mappings | no | `[]` | `directional: {dir, cast_shadow?, shadow_map_size?}`, `point: {pos}`, `ambient`, and `environment: {path, intensity?}` each with optional `color` (`#rrggbb`) and `intensity`. IR v0.2 PBR supports directional, ambient, and HDR environment (`camera3d.environment` or `lights: [type: environment]`; at most one). |
| `fog` | `{color, near, far}` | no | none | Optional linear depth fog applied to 3D model renders. |
| `audio` | list of audio clips | no | `[]` | Deterministic audio clips compiled to `audio.wav` / embedded in `.rseq`. |
| `fx` | list of audio effects | no | `[]` | Master audio effect chain (aliases `audio_fx`, `master_fx`). |

## Canvas (`CanvasSpec`)

| Key | Type | Required | Constraints |
| --- | --- | --- | --- |
| `width` | `u32` | yes | Non-zero; `width * height * 3` must fit in `usize`. |
| `height` | `u32` | yes | Non-zero. |
| `fps` | string `<num>/<den>` | yes | Exactly one `/`; both decimal `u32`; numerator and denominator non-zero. |
| `frames` | `u64` | yes | Non-zero. |
| `background` | `#rrggbb` | yes | Hex RGB color; fills every frame via `Op::Clear`. |

---

# Elements (`ElementSpec`)

Each element is validated and lowered independently, then composited in
declaration order. Fields:

| Field | Type | Required / default | Meaning |
| --- | --- | --- | --- |
| `id` | non-empty string | required | Identifier; unique within the containing scene or composition scope. |
| `parent` | string | default none | Parent element id in the same scope; must exist and be acyclic. |
| `range` | `[start, end)` | required for drawables; optional for `use_comp` (defaults to `[0, frames]`) | Half-open active frame interval; `0 <= start < end <= canvas.frames`. |
| `use_comp` | string | optional | Invokes `compositions.<name>` instead of drawing a primitive. |
| `time_offset` | `i64` | default `0` | Pre-comp local time offset in frames (only valid with `use_comp`). |
| `speed` | rational string `<num>/<den>` | default `1/1` | Pre-comp time remap speed; non-zero `u32` numerator/denominator (only valid with `use_comp`). |
| `param_overrides` | mapping | optional | Pre-comp channel overrides (only valid with `use_comp`). |
| `pos` | `AnimVec2` | see requirements | Position channel. Required for 2D elements unless `track.pos`, `transform.position`, or a `particle_emitter` `simulation.pos` fallback supplies it. For `model3d` / `text3d` / `custom_shader_3d` shapes, omitting `pos` (with no `track.pos` / `transform.position`) defaults explicitly to `[0.0, 0.0]`. On a `use_comp` instance, top-level `pos` is the group origin/parent translation for the whole instance. |
| `dim` | `AnimVec2` | see requirements | Dimension channel; all values non-negative finite. Required for 2D elements unless `track.dim` or a `particle_emitter` `simulation.dim` fallback supplies it. For `model3d` / `text3d` / `custom_shader_3d` shapes, omitting `dim` (with no `track.dim`) defaults explicitly to `[canvas.width as f64, canvas.height as f64]`. |
| `track` | `ElementTrackSpec` | optional | Keyframe tracks for `pos`, `dim`, `anchor`, `scale`, `rotation`, `skew`, `opacity`, `z`, `rotate_x`, `rotate_y`, `rotate_z`. |
| `transform` | mapping | optional | Nested channels: `position`, `anchor`, `scale`, `rotation`, `skew`, `opacity`. |
| `transform3d` | mapping | optional | 3D channels for `model3d` / `text3d` shapes: `pos`, `rot_x`, `rot_y`, `rot_z`, `scale` and a `track` sub-block (`pos`, `rot_x`, `rot_y`, `rot_z`, `scale` keyframe tracks). |
| `anchor` | `AnimVec2` | default `[0, 0]` | Shorthand for `transform.anchor`. |
| `scale` | `AnimVec2` | default `[1, 1]` | Shorthand for `transform.scale`. |
| `rotation` | `AnimScalar` | default `0` | Degrees; shorthand for `transform.rotation`. |
| `skew` | `AnimScalar` | default `0` | Degrees (x-shear); shorthand for `transform.skew`. |
| `opacity` | `AnimScalar` | default `1` | Must stay within `[0, 1]` (static, endpoints, keys, and sampled values). |
| `fill` | `#rrggbb` | required | Fill color; optional only for a particle emitter when `fill_over_life` provides a first stop. |
| `move_effects` | list | default `[]` | Procedural motion effects: `oscillate`, `swing`, `auto_shake`, `pulse`, `echo` (see below). |
| `simulation` | mapping | optional | `gravity` or `particle_emitter` (see below). Not allowed on `use_comp` profiles or inside composition bodies. |
| `shape` | string or mapping | default plain `rect` | Shape primitive (see below). |
| `corner_radius` | number | default `0` | Shorthand for `shape: {type: rect, corner_radius: r}`; only valid for rect shapes. |
| `blend` | string | default `normal` | `normal`, `multiply`, `screen`, `add`, `overlay`, `difference`. |
| `mask` | mapping `{target, mode}` | optional | `target` element id, `mode`: `alpha`, `alpha_inverted`/`inverted_alpha`, `luma`, `luma_inverted`. |
| `matte_only` | bool (alias `is_matte`) | default `false` | Render this layer only as a mask source; it is hidden from direct output. |
| `is_3d` | bool (alias `is3D`) | default `false` | Participate in the unified 3D world (camera, 3D parents, Z-buffer). |
| `depth_test` | bool | default `true` | Test this 3D quad against the shared Z-buffer. When `false`, the quad composites in painter's order (no Z-buffer rejection or z write) while still contributing to autofocus depth. |
| `z` | `AnimScalar` | default `0` | 3D depth in pixels (positive = farther from camera, negative = closer). |
| `rotate_x` / `rotate_y` / `rotate_z` | `AnimScalar` | default `0` | 3D X/Y/Z rotation in degrees (aliases `rotateX`, `rotateY`, `rotateZ`). |
| `effects` | list of effects | default `[]` | Per-element effect stack. `post_effects` is accepted as an alias for this key on an element. |
| `sampling` | string | default `bilinear` | Rasterizer sampling for compositor shapes: `bilinear` (2x2 supersampling) or `nearest`. |
| `repeat` | mapping `{count, step_pos, step_delay}` | optional | Procedural copies `<id>_<i>` (see below). |

Notes and conflicts:

- `pos` conflicts with `track.pos` and with `transform.position`.
- `dim` conflicts with `track.dim`. (`transform` has `position`, not `dim`.)
- Each top-level shorthand (`anchor`, `scale`, `rotation`, `skew`, `opacity`)
  conflicts with the same-named field inside `transform:`.
- Any channel specified with both an inline value and a `track.*` entry is an
  explicit `ConflictingChannel` error.
- `time_offset`, `speed`, and `param_overrides` are rejected on non-`use_comp`
  elements.
- 2D elements still fail loudly with `MissingPos` / `MissingDim` when `pos` or
  `dim` is omitted; only `shape.type: model3d`, `shape.type: text3d`, and `shape.type: custom_shader_3d`
  receive the explicit `[0.0, 0.0]` / canvas-size defaults.
- `use_comp` instances may not set `simulation`, `mask`, `repeat`, or `track`.
  Their top-level `pos` (or `transform.position`) defines the instance group
  origin/parent translation; other top-level drawable fields are global
  overrides, and `param_overrides` supplies explicit global/per-inner-element
  overrides (including `pos` relative to the group origin).

## Core primitives

### `range`

Half-open `[start, end)` integer frames. Elements are active at integer frame
`t` when `start <= t < end`. Validation enforces `start < end` and
`end <= canvas.frames`. Repeat and pre-comp remapping may narrow or shift the
outer active window.

### `pos` and `dim`

`pos` and `dim` are 2-element vectors in canvas pixels (scalars/channels below
use numbers). Scalar animation channels (`AnimScalar`: `rotation`, `skew`,
`opacity`, `z`, `rotate_x/y/z`, `transform3d.rot_x/y/z`, camera `fov_deg`,
`near`, `far`, `focus_distance`, etc.) accept a static number, a tween, a
`keyframes` track, or a sandboxed deterministic expression mapping
`{ expr: "..." }` (alias `expression`). Expressions support numeric literals,
`+ - * / %`, parentheses, variables `frame`, `fps`, `t` (`t = frame / fps`),
and functions `sin(x)`, `cos(x)`, `clamp(x, lo, hi)`, `lerp(a, b, u)`; they have
no loops, assignments, or I/O and fail loudly on syntax errors, unknown
identifiers/functions, wrong arity, non-finite results, division/modulo by
zero, or inverted clamp bounds.

Accepted forms:

1. **Static vector**:

   ```yaml
   pos: [64, 32]
   dim: [16, 16]
   ```

2. **Tween** (`from`/`to` required; `ease` or `curve` optional, default linear;
   optional `physics` on `pos` only):

   ```yaml
   pos:
     from: [-16, 24]
     to: [128, 24]
     ease: ease_in_out
   dim:
     from: [4, 4]
     to: [12, 12]
     ease: step
   ```

   - Tween progress uses the element's local range:
     `u = (t_local - local_start) / (local_end - 1 - local_start)` clamped to
     `[0, 1]`. A one-frame range has `u = 0`.
   - Legacy `ease:` values (`Ease` enum): `linear`, `ease_in` (`u^2`),
     `ease_out` (`1-(1-u)^2`), `ease_in_out`, `step` (`0` until `u == 1`, then
     `1`). `hold` is also accepted and maps to `Curve::Hold`.
   - `curve:` accepts any `Curve` (see [Curves](#curves)).
   - `physics` is allowed on `pos` only (`dim.physics` is an error) and must
     specify exactly one of:
     - `gravity: <f64>` — adds `0.5 * gravity * dt^2` to `y`;
     - `velocity: [vx, vy]` — adds `[vx * dt, vy * dt]` to `[x, y]`.
     Here `dt = t_local - local_range.start` in frames, and all values must be
     finite. Physics is not supported on chained `keyframes` tracks.

3. **Inline keyframe mapping**:

   ```yaml
   pos:
     keyframes:
       - frame: 0
         value: [-16, 24]
         ease_out: linear
       - frame: 59
         value: [128, 24]
         ease_out: linear
   ```

   Only `keyframes` is allowed in this inline form. Keyframe fields `frame`,
   `value`, and `ease_out` are all required (no default easing). Frames must be
   strictly increasing; tracks hold the first value before the first key and the
   last value after the last key.

### `fill` and `corner_radius`

- `fill` is `#rrggbb` (six hex digits). For particle emitters, if `fill` is
  omitted the first `fill_over_life` stop is used.
- `corner_radius` is a finite number `>= 0`; it only applies to rect shapes and
  errors if `shape` is a non-rect shape.

### `repeat`

```yaml
repeat:
  count: 3
  step_pos: [0, 24]
  step_delay: 0
  mode: linear            # optional; default linear
```

- `count >= 1`; `step_pos` is `[dx, dy]`; `step_delay` is a `u64`.
- Emits copies with ids `<id>_0`, `<id>_1`, … in ascending order.
- `mode` selects the per-copy position offset:
  - `linear` (default): copy `i` shifts by `i * step_pos`.
  - `radial`: `{radial: {radius, start_deg, sweep_deg}}` (or
    `{type: radial, ...}`) places copy `i` at angle
    `start_deg + sweep_deg * i / count` on a circle of `radius` around the
    element base `pos`.
  - `grid`: `{grid: {cols, spacing: [sx, sy]}}` places copies row-major with
    column `i % cols` and row `i / cols`, offset by `[col*sx, row*sy]`.
- Copy `i` shifts the entire `pos` animation by its mode offset (endpoints,
  keys, and static values), and shifts `range` and `local_range` by
  `i * step_delay`.
- Shifted `end` must be `<= canvas.frames`; overflow or duplicate expanded ids
  are explicit errors. Animation keys themselves are not shifted.
- `repeat` is not allowed on `use_comp` instances.

---

# Animation

## Channels

| Channel | Type | Default | Notes |
| --- | --- | --- | --- |
| `pos` / `transform.position` | `AnimVec2` | required | Vector animation. |
| `dim` | `AnimVec2` | required | Vector animation; every sampled component must be finite and `>= 0`. |
| `anchor` / `transform.anchor` | `AnimVec2` | `[0, 0]` | Pivot in local shape coordinates. |
| `scale` / `transform.scale` | `AnimVec2` | `[1, 1]` | Finite scale factors. |
| `rotation` / `transform.rotation` | `AnimScalar` | `0` | Degrees. |
| `skew` / `transform.skew` | `AnimScalar` | `0` | Degrees; x-shear `tan(skew)`. |
| `opacity` / `transform.opacity` | `AnimScalar` | `1` | Must remain in `[0, 1]`. |

`AnimScalar` accepts a bare number (static), a tween mapping `{from, to,
curve?/ease?}`, a `{keyframes: [...]}` mapping, or a `track` channel. `AnimVec2`
accepts `[x, y]`, a tween mapping, or a `{keyframes: [...]}` mapping.

For scalar tween channels use `curve:`; the legacy `ease:` field on scalar
tweens only maps `hold` to a hold curve and otherwise falls back to linear.

## `track:` block

`track` can animate any subset of channels:

```yaml
track:
  pos:
    keyframes:
      - frame: 0
        value: [0, 0]
        ease_out: linear
      - frame: 29
        value: [96, 0]
        ease_out:
          cubic_bezier: [0.42, 0.0, 0.58, 1.0]
  rotation:
    keyframes:
      - frame: 0
        value: 0
        ease_out: linear
      - frame: 29
        value: 360
        ease_out: linear
```

- Keys: `pos`, `dim`, `anchor`, `scale`, `rotation`, `skew`, `opacity`.
- Each track value may be a mapping `{keyframes: [...]}` or a bare sequence of
  keyframes (see `Track<T>` deserialization). An inline `pos`/`dim` tween form
  only accepts the mapping form.
- Keyframe object: `{frame: <u64>, value: <number or [x, y]>, ease_out: <Curve>}`.
  All three fields are required. Keyframes must be non-empty with strictly
  increasing `frame`.
- Sampling is at the element's **local** frame time (after pre-comp time
  remapping): before the first key the first value is held; after the last key
  the last value is held; between keys `a` and `b`,
  `u = (t - a.frame) / (b.frame - a.frame)` and `a.ease_out` shapes
  `lerp(a.value, b.value, curve(u))`.

## Curves

The `Curve` enum supports these variants:

All curve solvers use fixed-iteration pure arithmetic (no platform `libm`), so
results are deterministic across platforms.

| Curve | YAML | Semantics |
| --- | --- | --- |
| `Hold` | `hold` (also `step` via `Curve` string parsing) | `0` until `u >= 1`, then `1` (holds the previous key until the next key). |
| `Linear` | `linear` | `u`. |
| `EaseIn` | `ease_in` | `u * u`. |
| `EaseOut` | `ease_out` | `1 - (1 - u)^2`. |
| `EaseInOut` | `ease_in_out` | Cubic smoothstep: `4u^3` for `u < 0.5`, else `1 - (-2u + 2)^3 / 2`. |
| `CubicBezier` | `{cubic_bezier: [x1, y1, x2, y2]}` or `{type: cubic_bezier, x1: .., y1: .., x2: .., y2: ..}` (also a bare 4-number sequence in `Curve` positions) | CSS-style `(0,0)-(x1,y1)-(x2,y2)-(1,1)` timing function. Newton–Raphson with bisection fallback, fixed iteration caps. `x1`/`x2` must be in `[0, 1]`; `y1`/`y2` may overshoot; all finite. |
| `Spring` | `{spring: {stiffness: k, damping: c, mass: m}}` or `{type: spring, stiffness: k, damping: c, mass: m}` | Damped harmonic oscillator normalized so `apply(0)=0`, `apply(1)=1`. Validation: finite, `stiffness > 0`, `damping >= 0`, `mass > 0`. Under-, critically-, and over-damped cases are handled analytically. |
| `Bounce` | `bounce` | Classic ease-out bounce curve (`apply(0)=0`, `apply(1)=1`). |
| `Elastic` | `elastic` | Elastic ease-out curve (`apply(0)=0`, `apply(1)=1`). |
| `Cyclic` | `{cyclic: {period: n}}` or `{type: cyclic, period: n}` | Repeating sawtooth `frac(u * n)` (`period >= 1`). |

Legacy `ease:` on vector tweens accepts `linear`, `ease_in`, `ease_out`,
`ease_in_out`, `step`, and `hold`. Unknown curve names and invalid parameters
are explicit errors (`InvalidCurve`).

---

# Transforms and parenting

## `transform:` block

```yaml
transform:
  position: [64, 64]
  anchor: [8, 8]
  scale: [1.0, 1.0]
  rotation: 45
  skew: 0
  opacity: 0.9
```

- `position` accepts the same `AnimVec2` forms as `pos`; `anchor` and `scale`
  also accept `AnimVec2`.
- `rotation`, `skew`, `opacity` accept `AnimScalar`.
- Equivalent top-level shorthand fields: `pos`, `anchor`, `scale`, `rotation`,
  `skew`, `opacity`. Do not specify both forms for the same channel.

## Matrix order and parenting

Local matrix:

```text
T(position) * R(rotation) * Skew(skew) * S(scale) * T(-anchor)
```

- Coordinates are y-down; positive `rotation` (degrees) and `skew` (x-shear
  via `tan`) therefore appear clockwise/sheared accordingly on screen.
- `parent: <id>` attaches an element to another element in the same scope.
  Parent ids must exist; unknown parents and cycles (`a -> b -> ... -> a`) are
  explicit errors. World matrix = `parent_world * local`, resolved in
  topological order. Inactive parents still contribute their transforms to
  active children.
- `dim: [0, 0]` is allowed and produces no pixels when used as a transform-only
  group parent (as with `rig` in `showcase.yaml`).

---

## Procedural `move_effects`

`move_effects` applies deterministic effects to the sampled 2D transform
channels after keyframe evaluation and before hierarchy/compositing:

| Effect | Fields | Semantics |
| --- | --- | --- |
| `oscillate` | `amp: [ax, ay]`, `freq_hz`, `phase?` | Adds `[ax*sin(360*f*t + phase), ay*cos(360*f*t + phase)]` to position (t in seconds from rational FPS + frame index). |
| `swing` | `angle_deg`, `freq_hz`, `phase?` | Adds `angle_deg * sin(360*f*t + phase)` degrees to rotation. |
| `auto_shake` | `seed`, `amp: [ax, ay]`, `freq_hz` | Deterministic `SplitMix64`-derived noise on position, smoothly interpolated between discrete ticks `floor(t*freq_hz)`, seeded strictly from `seed`. |
| `pulse` | `min_scale`, `max_scale`, `freq_hz` | Multiplies scale by `min + (max-min)*(0.5 + 0.5*sin(360*f*t))`. |
| `echo` | `copies`, `frame_step`, `opacity_decay` | Renders `copies` trailing ghost samples at `time - k*frame_step` behind the live element with opacity multiplied by `opacity_decay^k` (`copies <= 64`, `opacity_decay in [0,1]`). |

Effects accept either `{type: <name>, ...}` or a single-key mapping
`{<name>: {...}}`. Multiple effects compose in declaration order.

# Simulation

`simulation` is a mapping with a required `type` field: `gravity` or
`particle_emitter`. Simulation state is baked deterministically before
compositing.

Integration uses fixed semi-implicit Euler substeps derived from rational FPS:

```text
substeps_per_frame = max(1, ceil(fps.num / fps.den))
dt_frame           = fps.den / fps.num  seconds
dt                 = dt_frame / substeps_per_frame
```

Bouncing clamps position to `[0, canvas_dim - element_dim]` and reflects
velocity with restitution when moving into the boundary.

## `gravity`

```yaml
simulation:
  type: gravity
  g: [0, 400]            # required, px/s^2
  velocity: [50, 100]    # optional, px/s, default [0, 0]
  restitution: 0.8       # optional, [0, 1], default 0
  drag: 0.2              # optional, >= 0 (per second), default 0
```

- Integrates from the element's evaluated local position at `range.start` using
  the element's box bounds for bounces.
- Replaces the element's position with the baked trajectory for every frame of
  its active range.
- `g`, `velocity`, `restitution`, `drag` must be finite; `restitution` in
  `[0, 1]`; `drag >= 0`.

## `particle_emitter`

```yaml
simulation:
  type: particle_emitter
  seed: 1337                     # required u64 (SplitMix64 seed)
  spawn_rate: 1.25               # required >= 0, particles/frame (fractional accumulator)
  lifetime: 26                   # required > 0, frames
  pos: [128, 104]                # optional, defaults to element pos at range start
  spread: 75                     # required >= 0, cone spread degrees around upward (-90°)
  speed: 85                      # required >= 0, px/s (particles get 0.5..1.0 * speed)
  gravity: [0, 140]              # required, px/s^2
  dim: [3, 3]                    # optional, defaults to element dim at range start; non-negative
  fill_over_life: ["#ffd166", "#ff3b6b"]  # optional color string or non-empty list; defaults to [fill]
  restitution: 0.62              # optional, [0, 1], default 0.6
  pre_roll: 0                    # optional non-negative integer frames simulated before the active range, default 0
```

- Randomness comes strictly from `SplitMix64::new(seed)` (no OS entropy).
  Emission angle is `-90 ± spread/2`; speed is `speed * (0.5 + 0.5 * r)`.
- Particle color interpolates through `fill_over_life` stops over
  `age / (lifetime - 1)` and is quantized to RGB bytes.
- Particles age one frame per frame, are retained while `age < lifetime`, and
  bounce off canvas bounds with `restitution`.
- `pre_roll` advances the deterministic simulation for that many frames before
  the element's active range begins (including SplitMix64 progression, aging,
  spawning, gravity, and bounds bounces), so particles already exist at the
  first visible frame. Pre-roll frames are not emitted into per-frame output;
  the result matches the same simulation shifted earlier by `pre_roll` frames.
  Non-integer or negative values are rejected.
- If the element omits `fill`, the first `fill_over_life` stop is used as the
  element fill.
- `soft` (bool, default `false`): render each particle as a deterministic
  radial Gaussian-bokeh soft sprite (shared profile
  `soft_sprite_alpha(r^2/R^2)`: peak 1.0 at the center, smooth Gaussian core,
  soft shoulder, exactly 0 at the bounding circle) instead of an opaque hard
  rectangle, giving glowing bokeh-like orbs on the fast 2D particle path
  (`Canvas::blend_soft_sprite` in v0.1 and a 128x128 sprite texture in IR v0.2).
- **Rendering constraint:** particle clouds currently require the fast path:
  plain rect shape (`corner_radius == 0`), normal blend, constant opacity 1,
  constant rotation 0, skew 0, scale `[1, 1]`, anchor `[0, 0]`, no mask, no-op
  effect stack, and no parent. Any particle cloud that does not meet these
  conditions returns `UnsupportedFeature: composited particle emitter ...`.
- Simulations are not supported inside composition bodies (`compositions`).

---

# Shapes, blends, masks, sampling, and effects

## Shapes (`shape`)

Default: `rect` with `corner_radius: 0`. Accepted string shorthands: `rect`,
`ellipse`, `circle`. Mapping forms:

```yaml
shape:
  type: rect
  corner_radius: 22
```

```yaml
shape:
  type: ellipse
```

```yaml
shape:
  type: polygon
  points: [[0, 0], [20, 0], [10, 18]]
```

- `rect`: axis-aligned rectangle with optional `corner_radius` (`>= 0`,
  finite). A top-level shorthand `corner_radius` is also accepted for rects.
- `ellipse`: ellipse inscribed in the element's `dim` box.
- `circle`: circle with diameter `min(dim[0], dim[1])`, centered in the box.
- `polygon`: requires `points` with at least 3 finite `[x, y]` vertices in local
  coordinates (origin at the element's top-left).
- `text`: `{type: text, content, font_path?, fallback_fonts?, font_size?, color?, letter_spacing?, line_height?, align?, typewriter?}`
  rasterizes crisp UTF-8 text into premultiplied RGBA inside the element `dim`
  box. Defaults: `font_size: 32`, `color: "#ffffff"` (or `fill` when omitted),
  `letter_spacing: 0`, `line_height: 1.2`, `align: left` (`left|center|right`).
  `font_path: None` uses the deterministic built-in 8x8 bitmap font (scaled to
  the nearest multiple of 8); `font_path` loads a TrueType/OpenType font
  (relative paths resolve from the scene YAML directory) via pure-safe
  `ttf-parser` and fills outlines with our deterministic rasterizer.
  `fallback_fonts` is an optional ordered sequence of extra font paths tried
  when the primary font lacks a glyph (emoji/symbols/CJK); `fallback_fonts`
  requires `font_path` and each entry must be a non-empty path string.
  `typewriter` is an optional `Track<f64>` in `[0, 1]`; at `0.0` it emits zero
  pixels, at `1.0` the full string. `overflow` is `visible` (default: scale and
  pad text to fit `dim` so glyphs are never clipped) or `clip` (keep nominal
  size and clip at the box). `animator`/`animators` adds progress-driven
  per-character (`unit: char`) or per-word (`unit: word`) animation with
  `progress` (`AnimScalar`), `stagger`, and `[from, to]` ranges for `opacity`,
  `scale`, and `y_offset`; optional `color` (`#rrggbb`) plus `selector_start`
  apply Keyflow's AE color-sweep fill to trailing characters at or after the
  normalized selector position (both fields must be present together). An
  element with a text shape may omit `fill` (the
  text color is used).
- `linear_gradient`: `{type: linear_gradient, start_color, end_color, angle?}`
  fills the element box with a deterministic linear gradient (`angle` in
  degrees, 0 = +X, 90 = down, default 90).
- `image`: `{type: image, path, fit}` loads a PNG/JPEG (pure-Rust `image`
  crate with only `png`/`jpeg` features) once per compile into an immutable
  RGBA buffer and resizes it into `dim`. `fit` is `contain` (default,
  letterboxed), `cover` (cropped) or `stretch`. Relative paths resolve from the
  scene YAML directory.
- `svg_path`: `{type: svg_path, data, fill?, stroke?, dash?, dash_offset?, trim_start?, trim_end?, trim_offset?}` parses `M/L/H/V/C/Q/Z`
  and their relative lowercase forms, flattens Béziers deterministically
  (tolerance 0.25, recursion depth <= 8), fits the path bounds into `dim`
  preserving aspect ratio, and rasterizes nonzero-winding fill plus optional
  `stroke: {color, width, join?, cap?}` (width in element pixels; `join` = `miter|round|bevel`, default `miter`; `cap` = `butt|round|square`, default `butt`). Optional `dash` is an even-length list of positive pixel lengths, `dash_offset` shifts the pattern; existing `trim_*` channels animate the arc-length window. `data` is either a string or a non-empty morph keyframe list `[{frame: <u64>, data: "<svg path>"}]` with strictly increasing frames and compatible command topology (incompatible command kinds/counts/subpaths fail loudly). At least one of `fill` or `stroke` is required; if `fill` is omitted the element `fill` is used. In `--emit-v2`, plain 2D `svg_path` elements lower to `DrawPath` vector ops (content-addressed `PathV2` pool) with CPU/GPU anti-aliased parity; 3D/masked/effected cases use the rasterized-texture fallback.
- `video`: `{type: video, path, start_frame?, speed?, loop_clip?}` samples an
  external video clip by shelling out to `ffmpeg` per needed frame (raw PPM
  piped to a deterministic temp cache keyed by resolved path, frame index,
  mtime and size; `ffmpeg` is required and missing/out-of-range frames error
  explicitly). `start_frame` defaults to 0, `speed` is a rational string like
  `1/1` (default `1/1`), `loop_clip` (default false) wraps modulo the clip
  frame count (probed once with `ffprobe`). Frames are rendered with `contain`
  fit into `dim`.
- `model3d`: `{type: model3d, path, material?}` — supports `.obj` (material required) and glTF 2.0 `.gltf`/`.glb` (material optional; embedded/referenced PBR material and `baseColorTexture` / `metallicRoughnessTexture` / `normalTexture` are used automatically). glTF 2.0 skeletal skinning (`skins`, `JOINTS_0`/`WEIGHTS_0`, `inverseBindMatrices`), morph targets (`targets`, `mesh.weights`, `node.weights`, weights animation), and node TRS animations (LINEAR/STEP) are evaluated deterministically at the integer frame and rational fps (`GltfModel::evaluate_mesh`); unsupported accessor types/interpolation fail loudly. `model3d` never requires `pos`/`dim` (they default explicitly as documented above). Material fields: `base_color` (required when `material` is given), `shading?`, `shininess?`, `metallic?`, `roughness?`, `emissive?`, `base_color_texture?`, `metallic_roughness_texture?`, `normal_map?`, `normal_scale?` (default `1.0`). IR v0.2 renders PBR `DrawMesh3D` with sRGB-decoded base color, linear metallic/roughness (`G` roughness, `B` metallic), and tangent-space normal mapping; normal maps without mesh normals/texcoords fail loudly. Legacy v0.1 software shading uses `shading`/`shininess` and ignores textures.
  - `instances` (optional, IR v0.2): `{list: [...]}` or `{grid: {...}}` (exactly one, never both) lowers the element to a single content-addressed `DrawMesh3DInstanced` op backed by `ResourcePoolV2.instances`. Each list item is `{pos: [x,y,z] (required), scale?: number|[x,y,z], rot_x?/rot_y?/rot_z? (degrees), tint?: "#rrggbb" | [r,g,b] | [r,g,b,a]}`; local matrix is `T(pos) * Rx * Ry * Rz * S(scale)` multiplied by the element's resolved `transform3d` world matrix. Each grid cell is `{count: [nx,ny,nz], spacing: [dx,dy,dz], origin?: [0,0,0], seed?: 0, jitter?: 0.0, scale?: 1.0, tint?: "#ffffff"}` with integer counts `>= 1` (product `<= 100_000`, invalid/negative/zero counts and unknown keys fail loudly); cells are enumerated `z` outer, `y`, `x` inner as `origin + index * spacing`, with deterministic `SplitMix64(seed)` per-axis position jitter in `[-jitter, jitter]`. `tint` RGB is a linear multiplier applied to both `base_color` and `emissive` (numbers allow HDR `> 1.0` emissive boost); tint alpha multiplies op opacity. An explicit `#rrggbb` tint is decoded sRGB to linear RGB with alpha `1.0`. Instanced draws require IR v0.2 (`--emit-v2`).
- `text3d`: `{type: text3d, text, extrude?, letter_spacing?, material}` — deterministic procedural 3D extruded block text (IR v0.2 only). The built-in `font8x8` bitmap font is voxelized into a watertight union of boxes with outward per-face normals, centered at the local origin (`x` occupied glyph columns, `y` 8-row cell `-4..+4`, `z` `[-extrude/2, +extrude/2]`). `text` is single-line UTF-8 (`1..=64` chars, unknown glyphs and newlines fail loudly); `extrude` is an integer in `1..=16` (default `1`); `letter_spacing` is an integer in `0..=8` (default `1`); `material` is required (same fields as `model3d.material`, emissive supplies the glowing face color). The generated mesh interns into `ResourcePoolV2.meshes` and renders through `DrawMesh3D` with full Z-buffer, shadows, lights, and bloom.

  For `.obj`, loads vertices `v`, optional normals `vn`, faces `f` with
  fan triangulation and automatic face normals when `vn` is missing; malformed
  indices are explicit errors) and runs the deterministic software 3D pipeline:
  `Mat4` model/view transforms with deterministic math, backface culling, near
  and far plane clipping, perspective divide, barycentric rasterization with a
  deterministic `f64` Z-buffer, and `Flat`/`Lambert`/`BlinnPhong` shading against
  scene `lights`, optional depth `fog`, and `camera3d`. The rendered
  premultiplied RGBA layer flows through the normal 2D compositor, so it
  inherits `opacity`, `blend`, `mask`, and `effects`.
- Unknown shapes or fields are errors.

## Blend modes (`blend`)

`normal` (default, source-over), `multiply`, `screen`, `add`, `overlay`,
`difference`. Blending uses normalized `[0, 1]` channels; final clamping to
`u8` happens only at frame output.

## Masks (`mask`)

```yaml
mask:
  target: glass_multiply
  mode: inverted_alpha
```

- `target` must name an existing element in the same scope (rewritten for
  pre-comps); `mode` is required and one of `alpha`, `inverted_alpha`, `luma`.
- Alpha masks use target shape coverage. Luma multiplies coverage by the target
  fill color's Rec.709 luma. Inverted alpha uses `1 - coverage`.
- Masking forces the software compositor path (`BlitPixels`).

## Sampling (`sampling`)

- `bilinear` (default): 2x2 subpixel coverage supersampling in the software
  rasterizer.
- `nearest`: single center sample per pixel.
- Does not affect the `BlitRect` fast path.

## Effects (`post_effects` / `effects`)

Effects may appear in top-level `post_effects` (applied to the full frame) and
in per-element `effects` (alias `post_effects`). Each effect is a mapping with
`type:` or a single-key mapping. At most one `motion_blur` is allowed per stack.

| Effect | Fields | Defaults / validation |
| --- | --- | --- |
| `box_blur` | `radius: u32` required | `0..=512`; radius 0 is a no-op. Separable horizontal then vertical blur. |
| `color_grade` | `brightness`, `contrast`, `saturation`, `gamma` all optional | `brightness` default `0.0`, range `[-1, 1]`; `contrast` default `1.0`, `>= 0`; `saturation` default `1.0`, `>= 0`; `gamma` default `1.0`, `> 0`; all finite. Identity (0, 1, 1, 1) is a no-op. |
| `motion_blur` | `samples: u32` required, `shutter_angle` optional | `samples` in `1..=64`; `shutter_angle` default `180.0`, range `(0, 360]` degrees. `samples: 1` matches the unblurred path exactly; `> 1` averages sub-frame transform samples in `[t - shutter, t]`. |
| `gaussian_blur` | `radius` optional | Separable Gaussian blur (`sigma = radius * 0.5`), default `2.0`, range `[0, 128]`; `0` is a no-op. |
| `glow` / `bloom` | `threshold?`, `radius?`, `intensity?`, `color?`, plus Keyflow-compatible `exposure?`, `softness?`, `falloff?` | Bright-pass threshold in `[0,1]` (default `0.5`), Gaussian halo radius (default `4`, range `[0,128]`), additive intensity (default `1`, range `[0,10]`), optional tint color. |
| `hue_saturation` | `hue?`, `saturation?`, `lightness?` | Hue rotation in `[-360,360]` degrees, saturation multiplier `[0,10]` (default `1`), additive lightness `[-1,1]`. |
| `invert` | `amount?` | Invert mix in `[0,1]` (default `1`). |
| `sharpen` | `amount?` | 4-neighbor Laplacian sharpen percentage in `[0,100]` (default `50`). |
| `unsharp_mask` | `amount?`, `radius?`, `threshold?` | Gaussian-difference unsharp mask; amount `[0,500]` (default `100`), radius `[0,128]` (default `1.5`), threshold `[0,1]`. |
| `drop_shadow` | `offset?`, `radius?`, `color?`, `opacity?` | Layer-style shadow behind the source: `offset` default `[0,4]`, radius default `4` (max 64), color default `#000000`, opacity default `0.6`. |
| `stroke` | `width?`, `color?`, `opacity?` | Outer layer-style stroke via alpha dilation: width default `2` (max 32), color default `#ffffff`, opacity default `1`. |
| `film_grain` | `amount?` | Display-space deterministic film grain seeded by `(frame_index, x, y)`; amount in `[0, 1]` (default `0.08`, `0` = identity). Global `post_effects` only (`--emit-v2`). |
| `chromatic_aberration` | `strength?` (alias `amount?`) | Display-space radial lateral chromatic aberration (red scaled out, blue scaled in, bilinear resample); strength in `[0, 1]` (default `0.012`, `0` = identity). Global `post_effects` only (`--emit-v2`). |
| `turbulent_displace` | `seed`, `frequency`, `octaves`, `persistence?`, `amplitude_px?`, `speed?` | Deterministic display-space procedural turbulent displacement: two decorrelated integer-hash value-noise FBM fields displace premultiplied RGBA with clamped bilinear filtering. `seed` is a `u64` (negative/non-integer rejected); `frequency` in `(0, 1024]`; `octaves` in `[1, 8]`; `persistence` in `[0, 1]` (default `0.5`); `amplitude_px >= 0` (default `12.0`, `0` = bit-identical identity); `speed` finite cycles/second (default `0.0`), animated from header `frame_index` and rational `fps`. Global `post_effects` only (`--emit-v2`). |
| `zoom_blur` (alias `zoomblur`) | `center?`, `strength?`, `samples?` | Display-space radial zoom/streaks blur (post-op tag 23). `center` `[x, y]` in `[0, 1]^2` (default `[0.5, 0.5]`); `strength` in `[0, 2]` (default `0.25`, `0` = identity); `samples` in `[2, 64]` (default `16`). Per-element or global `post_effects` (`--emit-v2`). |
| `swirl` | `center?`, `radius?`, `strength?`, `angle_deg?` | Display-space radial UV swirl (post-op tag 24). `center` default `[0.5, 0.5]`; `radius >= 0` in pixels (default `128`); `strength` in `[-4, 4]` (default `1.0`); `angle_deg` in `[-360, 360]` (default `90`). Zero radius/strength/angle is identity. |
| `circular_ripple` (alias `circularripple`) | `center?`, `frequency?`, `amplitude?`, `phase?`, `radius?`, `falloff?` | Concentric circular ripple displacement (post-op tag 25). `center` default `[0.5, 0.5]`; `frequency` in `(0, 1024]` (default `4.0`); `amplitude >= 0` pixels (default `8.0`); `phase` degrees finite (default `0.0`); `radius >= 0` pixels (default `256`); `falloff` in `[0, 1]` (default `0.25`). |
| `edge_glow` (alias `edgeglow`) | `color?`, `threshold?`, `intensity?`, `radius?` | Sobel edge-detect glow/outline (post-op tag 26). `color` default `#ffffff`; `threshold` in `[0, 1]` (default `0.05`); `intensity` in `[0, 16]` (default `1.0`); `radius` in `[0, 64]` Gaussian blur radius (default `4.0`). |
| `replace_color` (alias `replacecolor`) | `target_color?`, `new_color?`, `tolerance?`, `softness?` | Smooth RGB color replacement (post-op tag 27). `target_color` default `#000000`, `new_color` default `#ffffff`; `tolerance` and `softness` in `[0, 1]` (defaults `0.15`, `0.1`). |
| `pixelate` | `block_size: u32` required | Crisp deterministic block quantization (post-op tag 28). `block_size` in `[1, 1024]`; `1` is a no-op. |
| `spectral_map` (alias `spectralmap`) | `phase?`, `spread?`, `mix?` | Chromatic/spectral gradient mapping (post-op tag 29). `phase` in `[0, 1]` (default `0.0`); `spread` in `[0, 4]` (default `1.0`); `mix` in `[0, 1]` (default `1.0`, `0` = identity). |
| `radial_rays` (alias `radialrays`) | `center?`, `intensity?`, `decay?`, `samples?`, `threshold?` | Volumetric radial light rays (post-op tag 30). `center` default `[0.5, 0.5]`; `intensity` in `[0, 16]` (default `1.0`); `decay` in `[0, 1]` (default `0.9`); `samples` in `[2, 64]` (default `24`); `threshold` in `[0, 1]` (default `0.6`). |
| `primary_grade` | `lift?`, `gamma?`, `gain?`, `offset?` | Linear-light Lift/Gamma/Gain/Offset color wheels (aliases `primary_color_grade`, `lift_gamma_gain`, `color_wheels`); global `post_effects` only (`--emit-v2`). |
| `lut3d` | `path`, `strength?`, `interpolation?` | Linear-light `.cube` 3D LUT (`strength` in `[0, 1]`, default 1; `interpolation` = `trilinear` default or `tetrahedral`). Strict `.cube` parsing; global `post_effects` only (`--emit-v2`). |
| `curves` | `rgb?`, `luma?`, `hue_vs_sat?`, `hue_vs_hue?` | Monotone cubic parametric curves baked into 1024-sample LUTs: `rgb`/`luma` map `[0,1]->[0,1]`; `hue_vs_sat` maps hue fraction to saturation multiplier in `[0,2]` (identity `1.0`); `hue_vs_hue` maps hue fraction to hue offset turns in `[-1,1]` (identity `0.0`). Global `post_effects` only (`--emit-v2`). |
| `hsl_qualifier` | `hue_center_deg`, `hue_range_deg`, `sat_min`, `sat_max`, `luma_min`, `luma_max`, `softness?`, `matte_mode?` | Display-space HSL chroma-key matte generator (aliases `hsl_key`, `chroma_key`). `hue_range_deg` in `(0,180]`, `0 <= sat_min < sat_max <= 1`, `0 <= luma_min < luma_max <= 1`, `softness` in `[0,1]` (default 0); `matte_mode` = `alpha` (default), `alpha_inverted`, `luma`, `luma_inverted`. Global `post_effects` only (`--emit-v2`). |

Compact forms work too:

```yaml
post_effects:
  - box_blur:
      radius: 1
  - color_grade:
      brightness: 0.02
      contrast: 1.05
      saturation: 1.08
      gamma: 1.0
```

Opt-in physical lens distortion / natural vignette (`camera3d.lens`, default
off; zero values emit no new `PostOp` so existing output is bit-identical):

```yaml
camera3d:
  pos: [0, 0, 5]
  lens:
    focal_length_mm: 35.0
    sensor_width_mm: 36.0
    f_stop: 2.8
    focus_distance: 6.0
    lens_distortion: {k1: 0.06, k2: -0.01}  # each in [-1, 1]
    cos4_vignette: 0.5                      # bool (true=1.0/false=0.0) or [0,1]
```

VFX post-effect example (display-space, per-element or global):

```yaml
post_effects:
  - type: zoom_blur
    center: [0.5, 0.5]
    strength: 0.35
    samples: 16
  - type: swirl
    center: [0.5, 0.5]
    radius: 160
    strength: 0.8
    angle_deg: 180
  - type: edge_glow
    color: "#ff8020"
    threshold: 0.05
    intensity: 1.5
    radius: 2.0
  - type: replace_color
    target_color: "#665a00"
    new_color: "#f4b446"
    tolerance: 0.7
    softness: 0.3
  - type: pixelate
    block_size: 12
  - type: spectral_map
    phase: 0.2
    spread: 1.5
    mix: 0.6
  - type: radial_rays
    center: [0.5, 0.5]
    intensity: 1.2
    decay: 0.85
    samples: 24
    threshold: 0.3
```

Deterministic procedural displacement example:

```yaml
post_effects:
  - type: turbulent_displace
    seed: 20261227
    frequency: 2.5
    octaves: 3
    persistence: 0.5
    amplitude_px: 12.0
    speed: 0.5          # cycles/second, animated from frame_index + rational fps
```

---

# Pre-comps (`compositions`, `use_comp`)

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
    range: [0, 60]         # optional outer active window, default [0, frames]
    time_offset: -5
    speed: 2/1             # local_time = time_offset + outer * speed
    pos: [10, 10]          # top-level fields act as global overrides
    param_overrides:       # direct fields (global) or inner-id map
      inner:
        fill: "#ff0000"
```

- `compositions` maps a non-empty name to `CompSpec { elements: [...] }`.
  Composition bodies are validated like the root scene.
- `use_comp` must name an existing composition. Unknown compositions and
  recursive composition cycles fail with the expansion stack trace.
- Flattening emits an implicit transform-only parent group node with the
  instance's id (`<instance>`, namespaced by any outer composition prefix) and
  `dim: [0, 0]`. The group node carries the instance's top-level `pos`
  (`AnimVec2`: static, tween, or keyframes in the containing timeline), so it
  translates every inner element relative to the instance origin without
  clobbering the inner elements' relative positions. If the instance has
  `parent`, the group node attaches to it; inner root elements attach to the
  group node. The group node appears in `expanded`/`--plan` output like other
  transform-only elements.
- Flattening namespaces inner ids as `<instance>__<inner>` (nested prefixes
  compose); inner `parent` and `mask.target` references are rewritten.
- Time remap is exact rational affine: `local = time_offset + outer * speed`.
  Nested remaps compose rationally; `f64` conversion happens only when sampling
  leaf animation channels. The instance's outer `range` and inner active ranges
  are intersected after remapping.
- `param_overrides` accepts either direct override fields (applied to every
  inner element) or a mapping `inner_id -> override fields`; mixing the two is
  an error, as is referencing an unknown inner id. `param_overrides` is the
  explicit way to override inner geometry (including `pos`, which is interpreted
  in the composition's local coordinates relative to the group origin).
- Override fields: `pos`, `dim`, `anchor`, `scale`, `rotation`, `skew`,
  `opacity`, `fill`, `blend`, `shape`, `corner_radius`, `sampling`, `effects`.
  Non-`pos` top-level fields on the `use_comp` element are converted into global
  overrides and merged with `param_overrides` (param overrides win); top-level
  `pos` is the group transform, not an override.
- `use_comp` instances cannot declare `simulation`, `mask`, `repeat`, or
  `track`; simulations inside composition bodies are rejected explicitly.

---

# 3D Scenes (`camera3d`, `lights`, `fog`, `transform3d`)

```yaml
camera3d:
  pos:
    keyframes:
      - {frame: 0, value: [0.0, 0.4, 6.2], ease_out: linear}
      - {frame: 179, value: [1.4, 0.9, 4.8], ease_out: linear}
  target: [0.0, 0.0, 0.0]
  up: [0.0, 1.0, 0.0]
  fov_deg: 45
  near: 0.1
  far: 100
lights:
  - {type: ambient, color: "#30364a", intensity: 1.0}
  - {type: directional, dir: [0.4, 0.8, 1.0], color: "#ffffff", intensity: 1.3}
  - {type: point, pos: [2.5, 1.8, 3.0], color: "#66d9ff", intensity: 2.2, range: 12.0}
  - {type: spot, pos: [-2.0, 2.0, 3.0], target: [0, 0, 0], color: "#ffaa55", intensity: 8.0, range: 14.0, inner_angle_deg: 18.0, outer_angle_deg: 40.0}
fog: {color: "#080d1a", near: 8.0, far: 20.0}
elements:
  - id: cube
    range: [0, 180]
    pos: [0, 0]
    dim: [640, 360]
    shape:
      type: model3d
      path: assets/cube.obj
      material: {base_color: "#ff9d4d", shading: BlinnPhong, shininess: 48}
    transform3d:
      track:
        rot_y:
          keyframes:
            - {frame: 0, value: 0, ease_out: linear}
            - {frame: 179, value: 360, ease_out: linear}
      scale: [1, 1, 1]
```

- `camera3d`: `pos`, `target`, `up` accept `[x, y, z]` (or scalar), `{from, to, curve/ease}`, or `{keyframes: [...]}`; `fov_deg`, `near`, `far` accept `AnimScalar`. Optional `dof: {focus_distance, near_range, far_range, max_blur}` adds deterministic depth-of-field blur; `shutter: {angle_deg, phase_deg, samples}` enables linear-HDR temporal shutter integration with stateless adaptive sample counts (static frames `<= 0.25 px` use one center sample bit-identical to `samples: 1`, larger motion scales in powers of two up to `samples` with target step `<= 0.5 px`); `lens: {focal_length_mm, sensor_width_mm, f_stop, focus_distance, max_coc_px, focus_mode, focus_target_id, af_smoothing, lens_distortion: {k1, k2}, cos4_vignette}` enables physical thin-lens DOF and opt-in Brown-Conrady radial lens distortion (`k1`, `k2` each finite in `[-1, 1]`, default `0.0`) plus natural `cos^4 theta` vignette (`cos4_vignette`: boolean `true` = `1.0` / `false` = `0.0`, or strength number in `[0, 1]`; default `0.0` / off). Both default off so scenes without them emit no new `PostOp` and stay bit-identical; `bloom`, `hdr_bloom`, `exposure_ev`, and `tone_map` also enable the physical camera path. Optional `hdr_bloom: {threshold?, intensity?, radius?}` (default off; defaults `1.5`, `0.6`, `8.0`) adds an opt-in linear-HDR post-op (`PostOpV2::HdrBloom`) whose hard bright pass only fires strictly above `threshold > 1.0` (so normal SDR content stays crisp); `threshold` must be in `(1.0, 64]`, `intensity` in `[0, 16]`, `radius` in `(0, 64]`. Defaults: `pos [0,0,5]`, `target [0,0,0]`, `up [0,1,0]`, `fov_deg 45`, `near 0.1`, `far 100`. Validation rejects degenerate camera axes, `fov_deg` outside `(0, 180)`, `near <= 0`, and `far <= near`.
- **Unified 3D layers:** Any element with `is_3d: true` (or nonzero `z`/`rotate_x`/`rotate_y`/`rotate_z`) or any scene with `camera3d` renders through the shared 3D world: 2D layers become perspective-correct textured quads rasterized into the same deterministic `f64` Z-buffer as `.obj` meshes, with full 3D parent hierarchies, opaque geometry first, then back-to-front depth-sorted alpha-blended quads. Pure 2D scenes (no 3D flags/camera) keep the fast 2D path byte-for-byte.
- `lights`: each has `type: directional | point | spot | ambient | environment`, optional `color` (`#rrggbb`, default `#ffffff`) and `intensity` (default `1.0`, finite `>= 0`). If no lights are declared, the v0.1 3D renderer uses full ambient white; IR v0.2 PBR mesh elements fail loudly when no directional/point/spot/ambient/environment light is declared. Directional lights accept optional `cast_shadow` (default `false`) and `shadow_map_size` (`32..=2048`, default `512`). Point lights accept optional `range` (finite `> 0`, default `10.0`) and contribute inverse-square attenuation with a smooth range cutoff. Spot lights require `pos` and `target` (must differ) and accept `color`, `intensity`, `range` (default `10.0`), `inner_angle_deg` (default `20.0`), and `outer_angle_deg` (default `35.0`) with `0 < inner <= outer <= 180`; shading uses the same range attenuation multiplied by a smoothstep cone falloff. Local point/spot lights add to directional and ambient/IBL shading and are implemented identically on CPU and GPU.
- `fog`: linear depth fog on camera distance between `near` and `far` with `0 <= near < far`; blends model pixels toward `color`.
- `transform3d`: `pos` and `scale` are `AnimVec3` (`[x,y,z]`, scalar, `{from,to,curve}` or keyframes); `rot_x`, `rot_y`, `rot_z` are `AnimScalar`; a `track:` sub-block provides keyframe tracks for any of those channels. Local matrix order is `T(pos) * Rz(rot_z) * Ry(rot_y) * Rx(rot_x) * S(scale)`.
- The model renders into a viewport-sized premultiplied RGBA buffer equal to the element `dim`, then composites through the normal 2D pipeline.

# Audio (`audio`)

Top-level `audio` is a list of clips mixed in declaration order into a 48,000 Hz
stereo PCM16 WAV. Each clip has strict keys:

| Field | Type | Required / default | Constraints |
| --- | --- | --- | --- |
| `range` | `[start, end)` | required | `start < end` and `end <= canvas.frames`. |
| `source` | mapping with `type` | required | `sine`, `noise`, or `wav_file` (below). |
| `gain` | number | default `1.0` | Finite, `>= 0`. |
| `pan` | number | default `0.0` | Finite, `[-1, 1]` (`-1` left, `+1` right). |
| `fade_in_frames` | `u64` | default `0` | Linear fade-in over the clip's first frames. |
| `fade_out_frames` | `u64` | default `0` | Linear fade-out over the clip's last frames. |

Sources:

```yaml
source:
  type: sine
  freq_hz: 220       # required finite >= 0
```

```yaml
source:
  type: noise
  seed: 20261227     # required u64
```

```yaml
source:
  type: wav_file
  path: assets/tone.wav   # required non-empty string; relative paths resolve against the scene YAML directory
```

Audio semantics:

- Sample boundaries use exact integer math with no cumulative drift:
  `start = (frame_index * fps_den * sample_rate) / fps_num`. Sample rate is
  fixed at 48,000 Hz and channels at 2 for compilation. Adjacent frame
  boundaries meet exactly.
- `sine` uses deterministic Taylor-series sin/cos (no platform `libm` or
  cumulative phase). `noise` uses SplitMix64 seeded strictly from `seed`.
- `wav_file` accepts PCM16 (format tag 1) and IEEE float32 (format tag 3) only.
  The file's sample rate and channel count must match the output format
  (48,000 Hz stereo); malformed files, unsupported encodings, non-finite
  samples, and format mismatches are explicit errors.
- Fades are sample-accurate on exact clock boundaries; the first fade-in sample
  and last fade-out sample are exactly `0.0`. Pan is constant-power for mono
  sources and linear balance for stereo WAV sources.
- Mixed samples are clamped to `[-1.0, 1.0]`; any non-finite mixed sample is an
  error. `audio.wav` is written by `compile --render` and embedded by
  `compile --emit-rseq`; see [cli.md](cli.md).

### Audio effects (`fx`)

Each clip may define a per-clip `fx:` chain (alias `effects:`) applied to the
clip's own sample buffer before mixing, and the scene root may define a master
`fx:` chain (aliases `audio_fx`, `master_fx`) applied to the summed mix before final
clamping.

| Effect | Fields | Defaults / validation |
| --- | --- | --- |
| `low_pass` | `cutoff_hz` required, `q` optional | Biquad low-pass; `cutoff_hz` in `(0, sample_rate/2)`, `q > 0` (default `0.70710678`). |
| `high_pass` | `cutoff_hz` required, `q` optional | Biquad high-pass with the same validation/defaults. |
| `soft_limiter` | `threshold`, `ceiling` optional | Smooth rational soft-knee limiter; defaults `threshold: 0.8`, `ceiling: 0.98`; requires finite `0 <= threshold < ceiling`. Small signals within `threshold` pass unchanged; output is always bounded by `ceiling` and finite. |
| `echo` | `delay_frames` required, `feedback?`, `mix?` | Feedback echo with delay computed by exact rational frame clock (`delay_frames * fps_den * sample_rate / fps_num`); defaults `feedback: 0.35`, `mix: 0.35`; `delay_frames > 0`, `feedback` and `mix` in `[0, 1]`. |
| `eq` (aliases `biquad_eq`, `parametric_eq`) | `freq_hz` required, `kind?`, `gain_db?`, `q?` | Single RBJ biquad band via `dsp::apply_biquad_eq`; `kind` `peaking` (default), `low_shelf`, `high_shelf`; `freq_hz` in `(0, Nyquist)`, `gain_db` in `[-24, 24]`, `q > 0` (default `0.70710678`). |
| `compressor` | `threshold_db`, `ratio` required; `attack_ms?`, `release_ms?`, `knee_db?`, `makeup_db?` | Feed-forward dynamics compressor via `dsp::apply_compressor`; defaults `attack_ms: 10`, `release_ms: 100`, `knee_db: 6`, `makeup_db: 0`; `threshold_db` in `[-120, 24]`, `ratio >= 1`, attack/release `> 0`, `knee_db >= 0`, `makeup_db` in `[-24, 24]`. |
| `limiter` (aliases `brickwall_limiter`, `brickwall`) | `threshold_db` required, `release_ms?` | Zero-lookahead brickwall limiter via `dsp::apply_brickwall_limiter`; `threshold_db` in `[-120, 24]`, `release_ms > 0` (default `50`). |
| `reverb` (alias `schroeder_reverb`) | `room_size?`, `damping?`, `wet_mix?` | Schroeder reverb via `dsp::apply_schroeder_reverb`; all fields in `[0, 1]` (defaults `0.5`, `0.5`, `0.25`). |

Effects accept `{type: <name>, ...}` or a single-key mapping
`{<name>: {...}}`. Chains run in declaration order.

```yaml
audio:
  - range: [0, 180]
    source: {type: sine, freq_hz: 55}
    gain: 0.16
    fx:
      - high_pass: {cutoff_hz: 70, q: 0.707}
fx:
  - low_pass: {cutoff_hz: 2200, q: 0.707}
  - soft_limiter: {threshold: 0.8, ceiling: 0.98}
```

---

# `BlitRect` fast path vs `BlitPixels` compositor path

Lowering emits `Op::BlitRect` only when the element is a plain axis-aligned
rectangle and all compositor features are inactive:

- Shape is `rect` with `corner_radius == 0` (no ellipse/circle/polygon).
- Blend is `normal`.
- Opacity is constantly `1` (no tween/keyframe changing it).
- Rotation is constantly `0`, skew constantly `0`, scale constantly `[1, 1]`.
- No mask.
- Effect stack is empty or all no-ops (`box_blur radius 0`, identity
  `color_grade`, `motion_blur samples <= 1`).
- World transform is a pure translation (so all ancestors in the parent chain
  must also avoid rotation/skew/non-unit scale).
- For `particle_emitter` elements: additionally no parent and anchor constantly
  `[0, 0]`.

The `--plan` summary labels such elements `path blit_rect`; everything else is
`path blit_pixels`.

Elements that do not qualify are rendered in software into a premultiplied RGBA
layer buffer using inverse affine rasterization (bilinear 2x2 supersampling or
nearest), masks/effects applied, then blended onto the opaque canvas with
premultiplied source-over math. The affected clipped region is emitted as
`Op::BlitPixels`; quantized `u8` bytes are mirrored back into the canvas so
later layers and the emitted op stream stay identical. Global `post_effects`
render the composited full frame into a full-canvas `Op::BlitPixels` after
`Op::Clear`.

## Minimal copy-pasteable scene

```yaml
canvas:
  width: 128
  height: 128
  fps: 30/1
  frames: 30
  background: "#101820"

elements:
  - id: box
    range: [0, 30]
    pos:
      from: [8, 80]
      to: [96, 80]
      curve:
        cubic_bezier: [0.42, 0.0, 0.58, 1.0]
    dim: [24, 24]
    fill: "#ff8800"

  - id: disc
    range: [0, 30]
    pos: [64, 32]
    dim: [20, 20]
    shape: circle
    fill: "#00d4ff"
    rotation:
      keyframes:
        - frame: 0
          value: 0
          ease_out: linear
        - frame: 29
          value: 360
          ease_out: linear

audio:
  - range: [0, 30]
    source:
      type: sine
      freq_hz: 220
    gain: 0.1
    fade_in_frames: 3
    fade_out_frames: 5
```

Compile it with:

```sh
rastr compile scene.yaml --out-dir out --render --emit-rseq out.rseq
```

`box` takes the `BlitRect` fast path; `disc` takes the `BlitPixels` compositor
path because `shape: circle` is not an unrounded rect. The audio clip is mixed
to 1 second of 48 kHz stereo PCM16 WAV.
