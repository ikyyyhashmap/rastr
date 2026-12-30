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
  spread, speed, gravity, dim?, fill_over_life?, restitution? }` uses
  SplitMix64 seeded only by `seed`; particle colors interpolate through
  `fill_over_life` stops (`#rrggbb`); particles bounce against canvas bounds.
  Same seed + YAML produces byte-identical trajectories.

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
