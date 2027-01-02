# Track 3 Integration Contract — Motion Graphics & Vector DrawPath

Status: implementation contract for the files owned by Track 3. This note is
the normative wiring guide for the files not owned by Track 3 (`v2.rs`,
`emit_v2.rs`, `v2_gpu*.rs`, `lower.rs`, `lib.rs`). Track 3 itself implements:

- `crates/rastr-ir/src/path.rs`
- `crates/rastr-compiler/src/path_morph.rs`
- `crates/rastr-compiler/src/composite.rs` (`ShapeSpec::SvgPath` extension)
- `crates/rastr-compiler/src/assets.rs` (added contain-fit helpers only;
  existing `parse_svg_path`/`render_svg_path*` are unchanged and bit-identical)
- `crates/rastr-backend/src/path.rs` (CPU golden rasterizer)

## 1. Exact APIs implemented (Track 3)

### `rastr_ir::path`

```rust
pub const MITER_LIMIT: f64 = 4.0;
pub const ROUND_ARC_STEPS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct PathError { pub message: String }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineJoin { #[default] Miter, Round, Bevel }
impl LineJoin {
    pub fn to_u8(self) -> u8;                 // 0 miter, 1 round, 2 bevel
    pub fn from_u8(value: u8) -> Option<Self>;
    pub fn token(self) -> &'static str;       // "miter" | "round" | "bevel"
    pub fn parse_token(token: &str) -> Option<Self>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineCap { #[default] Butt, Round, Square }
impl LineCap {
    pub fn to_u8(self) -> u8;                 // 0 butt, 1 round, 2 square
    pub fn from_u8(value: u8) -> Option<Self>;
    pub fn token(self) -> &'static str;       // "butt" | "round" | "square"
    pub fn parse_token(token: &str) -> Option<Self>;
}

pub struct PathSubpathV2 { pub points: Vec<[f64; 2]>, pub closed: bool }

pub struct PathV2 { pub id: u32, pub subpaths: Vec<PathSubpathV2>, pub sha256: [u8; 32] }
impl PathV2 {
    pub fn new(id: u32, subpaths: Vec<PathSubpathV2>) -> Result<Self, PathError>;
    pub fn validate(&self) -> Result<(), PathError>;
}

pub fn morph_paths(from: &PathV2, to: &PathV2, t: f64) -> Result<PathV2, PathError>;

pub struct DrawPathV2 {
    pub path: u32,
    pub fill: Option<[u8; 4]>,       // straight RGBA
    pub stroke: Option<[u8; 4]>,     // straight RGBA
    pub stroke_width: f64,
    pub join: LineJoin,
    pub cap: LineCap,
    pub dash: Vec<f64>,
    pub dash_offset: f64,
    pub trim_start: f64,
    pub trim_end: f64,
    pub opacity: u8,
}
impl DrawPathV2 { pub fn validate(&self) -> Result<(), PathError>; }

pub struct PathSegment { pub a: [f64; 2], pub b: [f64; 2] }

pub struct PreparedPath {
    pub fill_segments: Vec<PathSegment>,
    pub stroke_segments: Vec<PathSegment>,
    pub bounds: [f64; 4],            // [min_x, min_y, max_x, max_y] or [0;4]
}

pub fn prepare_path(path: &PathV2, draw: &DrawPathV2) -> Result<PreparedPath, String>;
pub fn winding_number(segments: &[PathSegment], x: f64, y: f64) -> i32;
```

Canonical `PathV2::sha256` content bytes (exact order):

1. `subpath_count: u64 LE`
2. For each subpath, in order:
   - `closed: u8` (`0` or `1`)
   - `point_count: u64 LE`
   - For each point: `x.to_bits(): f64 LE`, `y.to_bits(): f64 LE`
3. SHA-256 over the concatenated bytes.

Validation rules for `PathV2::new` / `validate`:

- `subpaths` non-empty.
- Every subpath has at least 2 points.
- Every coordinate is finite.
- `sha256` equals the canonical content hash.

`morph_paths` requires identical topology (same subpath count, per-subpath point
count, closed flags), rejects non-finite `t`, clamps `t` to `[0, 1]`, keeps
`from.id`, and re-hashes.

`DrawPathV2::validate` rejects:

- `stroke_width` non-finite or `< 0`.
- `dash_offset` non-finite.
- `dash.len() % 2 != 0`, or any dash entry non-finite / `<= 0`.
- `trim_start` / `trim_end` non-finite, outside `[0, 1]`, or `trim_start > trim_end`.

### Exact preparation math (`prepare_path`)

Pipeline order: **trim → fill edges / dash → join+cap expansion**.

1. **Trim** by normalized arc length over the total length of all subpaths
   (same formula as `assets::trim_polyline`, without circular offset):
   - `trim_start <= 0 && trim_end >= 1` → identity (closed flags preserved).
   - `span = (trim_end - trim_start).clamp(0, 1)`; `span <= 1e-12` → empty;
     `span >= 1 - 1e-12` → identity.
   - Otherwise window `[base, base + span]`, `base = trim_start.rem_euclid(1)`
     (wrapped at 1.0 into two windows). Pieces are emitted as open polylines
     with duplicate points removed at `1e-12`.
2. **Fill edges**: for each trimmed subpath (both open and closed), emit
   directed edges `p[i] -> p[i+1]` plus a closing edge `last -> first` when
   non-coincident. Skip zero-length edges (`<= 1e-15`). Edges are not
   re-oriented: nonzero winding cancels opposite-oriented holes.
3. **Dash** (stroke only, when `dash` non-empty): pattern position at path
   distance `s` is `(dash_offset + s) mod sum(dash)`; even dash indices are
   "on". The pattern resets per subpath. Duplicate points are removed
   (`1e-12`). Closed subpaths whose entire loop is "on" stay closed; closed
   subpaths whose first and last pieces meet at the seam are merged into one
   open polyline. On-intervals are sampled by exact segment interpolation. A
   per-subpath cap of `1_000_000` intervals returns an explicit error.
4. **Stroke expansion** (`stroke_width > 0`, `h = stroke_width / 2`): each
   stroked polyline becomes convex polygons:
   - Per segment `a -> b`: unit `d = (b-a)/len`, normal `n = (-d.y, d.x) * h`,
     quad `[a+n, b+n, b-n, a-n]`.
   - Per join vertex `p` between unit directions `d0, d1` (interior vertices,
     plus the closing vertex for closed subpaths; skipped when
     `|cross(d0, d1)| <= 1e-12`): `side = -1 if cross > 0 else +1`,
     `o0 = side · perp(d0)`, `o1 = side · perp(d1)`, `A = p + o0·h`,
     `B = p + o1·h`:
     - **Bevel**: `[p, A, B]`.
     - **Miter**: `t = cross(B - A, d1) / cross(d0, d1)`, `M = A + d0·t`; if
       `|M - p| > MITER_LIMIT * h` (or non-finite) fall back to bevel, else
       `[p, A, M, B]`.
     - **Round**: fan `[p, A, arc(1..=7), B]` over `ROUND_ARC_STEPS = 8` equal
       chords from `o0` to `o1`; the step angle is `theta / 8` computed from
       `cos(theta) = clamp(o0·o1, -1, 1)` by three half-angle steps
       `c <- sqrt((1 + c) / 2)`, `sin_step = sqrt(1 - cos_step^2)` with sign of
       `cross(o0, o1)`.
   - Per open endpoint cap (`outward` unit vector pointing away from the
     polyline): **butt** emits nothing; **square** emits the quad from the
     endpoint to `endpoint + outward·h` with normal `perp(outward)·h`;
     **round** emits a fan from the endpoint over 8 equal chords of the
     semicircle from `+n` to `-n` through `outward` (`n = perp(outward)`,
     `direction = sign(cross(n, outward)) = -1`).
   - Every polygon is cleaned of consecutive duplicates, skipped when fewer
     than 3 vertices or `|signed_area| <= 1e-18`, and reversed when signed area
     is negative. All stroke polygons therefore have positive signed area, so
     nonzero winding over their union is positive inside any covered polygon.
5. `fill_segments` is empty when `fill == None`; `stroke_segments` is empty
   when `stroke == None` or `stroke_width == 0` or trim is empty.
6. `bounds` is `[min_x, min_y, max_x, max_y]` over every endpoint of
   `fill_segments` and `stroke_segments`; `[0, 0, 0, 0]` when empty.
7. Non-finite expansion geometry returns an explicit error.

### `rastr_compiler::path_morph`

```rust
pub enum PathCommandKind { MoveTo, LineTo, CubicTo, QuadraticTo, Close }
impl PathCommandKind { pub fn name(self) -> &'static str; }
pub enum PathCommand { MoveTo([f64;2]), LineTo([f64;2]),
    CubicTo([f64;2], [f64;2], [f64;2]), QuadraticTo([f64;2], [f64;2]), Close }
impl PathCommand { pub fn kind(&self) -> PathCommandKind; }
pub struct PathTopologySignature { pub kinds: Vec<PathCommandKind>, pub subpath_count: usize }
impl PathTopologySignature { pub fn from_commands(commands: &[PathCommand]) -> Self; }

pub fn parse_svg_commands(data: &str) -> Result<Vec<PathCommand>, String>;
pub fn svg_path_topology_signature(data: &str) -> Result<PathTopologySignature, String>;
pub fn flatten_svg_commands(commands: &[PathCommand]) -> Result<Vec<PathSubpathV2>, String>;
pub fn flatten_svg_path(data: &str) -> Result<Vec<PathSubpathV2>, String>;
pub fn parse_and_flatten_svg_path(data: &str)
    -> Result<(PathTopologySignature, Vec<PathSubpathV2>), String>;
pub fn morph_svg_paths(from: &str, to: &str, t: f64) -> Result<Vec<PathSubpathV2>, String>;
pub fn polyline_length(points: &[[f64; 2]], closed: bool) -> f64;
```

Parser contract: supported commands `M/L/H/V/C/Q/Z` absolute and relative.
`H`/`V` are canonicalized to line-to; implicit repeated parameter groups are
expanded (`M` pairs become `LineTo`; other commands repeat). Path must start
with `M`/`m`. Unsupported commands (`A`, `S`, `T`, ...), malformed exponents,
missing numbers, non-finite numbers, trailing numbers after `Z`, and
moveto-only subpaths fail with byte offsets. Curves flatten with the same
adaptive tolerance `0.25` / depth cap `8` as `assets::parse_svg_path`.

`morph_svg_paths` compares `PathTopologySignature` (subpath count + canonical
command kinds); any mismatch returns
`incompatible SVG path topology ...` / `incompatible SVG path topology at command N: ...`.
`t` must be finite and is clamped to `[0, 1]`; `t = 0` and `t = 1` are
bit-identical to flattening `from`/`to`. For `0 < t < 1` absolute command
parameters are linearly interpolated and then flattened. No segment is ever
dropped.

### `rastr_compiler::composite` (`ShapeSpec::SvgPath`)

New public type and fields:

```rust
pub struct SvgPathKeyframe { pub frame: u64, pub data: String }

ShapeSpec::SvgPath {
    data: String,                        // first keyframe data when morphing
    fill: Option<Rgb>,
    stroke: Option<SvgStroke>,
    trim_start: Option<AnimScalar>,
    trim_end: Option<AnimScalar>,
    trim_offset: Option<AnimScalar>,
    join: LineJoin,                      // YAML stroke.join, default miter
    cap: LineCap,                        // YAML stroke.cap, default butt
    dash: Vec<f64>,                      // YAML dash
    dash_offset: f64,                    // YAML dash_offset, default 0
    morph_keyframes: Vec<SvgPathKeyframe>,
}
```

YAML accepted for `type: svg_path`:

- `data`: a string **or** a non-empty list of
  `{frame: <non-negative integer>, data: <non-empty string>}` mappings
  (unknown keyframe keys rejected; frames strictly increasing; consecutive
  keyframes must be topology-compatible via `path_morph`). When a list is
  given, `data` is set to the first keyframe's `data`.
- `stroke.join`: `miter` | `round` | `bevel` (inside `stroke` mapping).
- `stroke.cap`: `butt` | `round` | `square` (inside `stroke` mapping).
- `dash`: list of finite `> 0` numbers with even length.
- `dash_offset`: finite number.
- Existing `fill`, `stroke.color`, `stroke.width`, `trim_start`, `trim_end`,
  `trim_offset` are unchanged.

Unknown keys at shape or `stroke` or keyframe mapping level, non-increasing
frames, empty data/keyframe list, malformed paths, incompatible keyframe
topology, odd/zero/negative dash entries, and non-finite dash/dash_offset are
all rejected loudly.

`ShapeSpec::svg_path_at`:

```rust
pub fn svg_path_at(&self, time: f64, range: [u64; 2], fps: Rational)
    -> Result<Vec<rastr_ir::path::PathSubpathV2>, CompileError>;
```

- Non-`svg_path` shape: returns `Ok(vec![])`.
- No keyframes: `path_morph::flatten_svg_path(data)`.
- With keyframes: `time` is the local (possibly fractional) **frame index**;
  held at the first/last keyframe, linear interpolation
  `t = (time - a.frame) / (b.frame - a.frame)` for the surrounding pair, then
  `path_morph::morph_svg_paths(&a.data, &b.data, t)`.
- `fps.den == 0` returns `CompileError::ZeroFpsDenominator`.
- Path/morph errors map to `CompileError::InvalidShape { id: "<svg_path>", .. }`.

### `rastr_compiler::assets`

```rust
pub fn fit_svg_subpaths(subpaths: &[SvgSubpath], dim: [f64; 2]) -> Vec<SvgSubpath>;
pub fn fit_path_subpaths(subpaths: &[rastr_ir::path::PathSubpathV2], dim: [f64; 2])
    -> Vec<rastr_ir::path::PathSubpathV2>;
```

Both use the exact contain-fit transform of `render_svg_path_trimmed`:
`scale = min(dim[0]/w, dim[1]/h)` (falling back to single-axis scale or `1.0`
for degenerate bounds), `offset = (dim - size * scale) * 0.5`,
`p' = [(p.x - min_x) * scale + offset_x, (p.y - min_y) * scale + offset_y]`.
Empty input returns an empty vector. `render_svg_path` and
`render_svg_path_trimmed` are not modified.

### `rastr_backend::path`

```rust
pub fn composite_draw_path(
    framebuffer: &mut [u8],
    width: usize,
    height: usize,
    path: &PathV2,
    draw: &DrawPathV2,
) -> Result<(), String>;
```

- Framebuffer must be exactly `width * height * 4` bytes straight-alpha RGBA8
  row-major; zero dimensions or length mismatch fails loudly.
- Calls `prepare_path(path, draw)`; errors propagate as strings.
- For every pixel in the clipped prepared bounds, 4x4 subsamples at
  `x = px + (sx + 0.5) / 4`, `y = py + (sy + 0.5) / 4` (`sx, sy in 0..4`):
  `fill_hits` counts `winding_number(fill_segments, x, y) != 0`,
  `stroke_hits` counts `winding_number(stroke_segments, x, y) != 0`.
- Coverage = `hits / 16`. Fill is composited first, then stroke. Effective
  source alpha = `coverage * color[3] / 255 * opacity / 255`.
- Straight-alpha source-over:
  `da = dst[3] / 255`, `sa = alpha`, `oa = sa + da * (1 - sa)`,
  `out_c = (src_c * sa + dst_c * da * (1 - sa)) / oa` per channel,
  `out_a = oa`; quantize with `(value.clamp(0, 1) * 255).round() as u8`.

## 2. IR `PathV2` in `ResourcePoolV2`

Add to `crates/rastr-ir/src/v2.rs`:

- `use crate::path::{DrawPathV2, PathError, PathV2};` (module already declared
  in `lib.rs`).
- `ResourcePoolV2` field `pub paths: Vec<PathV2>` (append after `shaders`).
  Existing literals use `..ResourcePoolV2::default()`; any exhaustive literal
  without `..` must add `paths: Vec::new()`.
- Lookup:
  ```rust
  pub fn path(&self, id: u32) -> Option<&PathV2> {
      usize::try_from(id).ok().and_then(|slot| self.paths.get(slot))
  }
  ```
- `ResourcePoolV2::validate()` loop: for each `(slot, path)` enforce
  `path.id == slot as u32` (else `IrError::InvalidResourceV2`), then call
  `path.validate().map_err(|e| IrError::InvalidResourceV2 { message: format!("path {}: {}", path.id, e.message) })`.
- `ProgramV2::validate_references`: for every `OpV2::DrawPath(draw)` require
  `pool.path(draw.path)` exists, else
  `IrError::InvalidOpV2 { op_index, message: format!("draw_path references missing path pool slot {}", draw.path) }`.

### `.rseq` v2 resource serialization (`seq_v2.rs`)

Bump `RSEQ_V2_VERSION` from `6` to `7`. After the shader pool, append the path
pool (all integers LE):

```
path_count: u32
for each path in slot order:
    id: u32
    subpath_count: u32
    per subpath:
        closed: u8 (0/1)
        point_count: u32
        points: point_count * (x: f64, y: f64)
    sha256: [u8; 32]
```

Decoder reconstructs `PathV2 { id, subpaths, sha256 }`, enforces the same
bounds/truncation/count checks as other pools, and `pool.validate()` verifies
id == slot and the content hash. Dedup on encode by content `sha256` (shared
pool table).

## 3. `OpV2::DrawPath` codec, text syntax, and validation

Add to `crates/rastr-ir/src/v2.rs`:

```rust
pub const OPCODE_V2_DRAW_PATH: u8 = 0x11;
// OpV2 variant
DrawPath(DrawPathV2),
```

### Binary layout (tag `0x11`, after the tag byte)

| Field | Type |
|---|---|
| `path` | `u32 LE` pool slot |
| `has_fill` | `u8` (`0`/`1`); when `1`: `fill: [u8; 4]` (r,g,b,a straight) |
| `has_stroke` | `u8` (`0`/`1`); when `1`: `stroke: [u8; 4]` |
| `stroke_width` | `f64 LE` |
| `join` | `u8` (`0` miter, `1` round, `2` bevel) |
| `cap` | `u8` (`0` butt, `1` round, `2` square) |
| `dash_count` | `u32 LE` |
| `dash` | `dash_count × f64 LE` |
| `dash_offset` | `f64 LE` |
| `trim_start` | `f64 LE` |
| `trim_end` | `f64 LE` |
| `opacity` | `u8` |

Decode errors:

- `has_fill` / `has_stroke` bytes other than `0`/`1` →
  `IrError::InvalidOpV2` (`"draw_path has_fill byte X must be 0 or 1"`).
- Invalid `join` / `cap` byte → `IrError::InvalidOpV2` (`"draw_path join byte X is not a valid line join"`, etc.).
- `dash_count` conversion to `usize` failure → `IrError::IntegerOutOfRange { value, context: "draw_path dash_count" }`.
- `decode_op_v2`/`decode_rbc_v2` call `program.validate()`, which calls
  `DrawPathV2::validate()`; any error is wrapped as
  `IrError::InvalidOpV2 { op_index, message: format!("draw_path: {}", e.message) }`.

Encode validation: `encode_rbc_v2` already validates the program first; use
`usize_to_u64`/dash length checked against `u32` (`IrError::TooLargeOps` not
needed; dash count that overflows `u32` → `IrError::InvalidOpV2`).

### `.rir` v2 text (disasm/asm tokens)

`disasm_v2` emits one line (11 whitespace-separated tokens after the mnemonic):

```
draw_path <path_id> <fill|none> <stroke|none> <stroke_width> <join> <cap> <dash|none> <dash_offset> <trim_start> <trim_end> <opacity>
```

- `<fill>` / `<stroke>`: `none` or `format_rgba` (`#rrggbbaa`, lowercase).
- `<stroke_width>`, `<dash_offset>`, `<trim_start>`, `<trim_end>`: `{:?}` f64
  formatting (shortest round-trip).
- `<join>`: `LineJoin::token()`; `<cap>`: `LineCap::token()`.
- `<dash>`: `none` when empty, else comma-separated `{:?}` entries with no
  spaces (e.g. `4.0,2.0`).
- `<opacity>`: decimal `u8`.

`asm_v2` parses exactly 11 tokens; rejects wrong counts, unknown `join`/`cap`
tokens, invalid `#rrggbbaa` colors, non-finite numbers, malformed/odd/zero
dashes, trim outside `[0, 1]` / inverted, and invalid opacity (`parse_u8`)
with line-numbered `IrError::TextSyntax`. `disasm_v2(asm_v2(text))` must be
stable and `asm_v2(&disasm_v2(program)) == Ok(program.clone())`.

### Validation rules (`ProgramV2::validate`)

For `OpV2::DrawPath(draw)`:

- `draw.validate()` must pass: finite `stroke_width >= 0`; finite
  `dash_offset`; `dash.len()` even with every entry finite `> 0`; finite
  `trim_start`, `trim_end` in `[0, 1]` with `trim_start <= trim_end`.
- No camera/lighting prerequisites (it is a 2D display-space canvas op like
  `BlitRect`).
- Resource checks are performed in `validate_references` (path slot exists).

## 4. CPU executor wiring (`crates/rastr-backend/src/v2.rs`)

Add a `BackendError` variant (or reuse `V2State`):

```rust
/// A v0.2 draw references a path id absent from the resource pool.
#[error("op {op_index}: unknown path id {path_id}")]
UnknownPath { op_index: usize, path_id: u32 },
```

In `execute_frame_v2_inner`:

```rust
OpV2::DrawPath(draw) => {
    let path = pool.path(draw.path).ok_or(BackendError::UnknownPath {
        op_index,
        path_id: draw.path,
    })?;
    crate::path::composite_draw_path(
        &mut canvas.framebuffer,
        canvas.width,
        canvas.height,
        path,
        draw,
    )
    .map_err(|message| BackendError::V2State { op_index, message })?;
    // Display-space write clears HDR coverage for the clipped path bounds.
    let prepared = rastr_ir::path::prepare_path(path, draw)
        .map_err(|message| BackendError::V2State { op_index, message })?;
    let b = prepared.bounds;
    let x0 = b[0].floor().clamp(0.0, canvas.width as f64) as usize;
    let y0 = b[1].floor().clamp(0.0, canvas.height as f64) as usize;
    let x1 = b[2].ceil().clamp(0.0, canvas.width as f64) as usize;
    let y1 = b[3].ceil().clamp(0.0, canvas.height as f64) as usize;
    for py in y0..y1 {
        canvas.clear_linear_hdr_span(py * canvas.width + x0, x1.saturating_sub(x0));
    }
}
```

(To avoid preparing twice, `composite_draw_path` may be paired with a variant
that accepts `&PreparedPath`; the existing public signature remains the golden
API.)

`execute_frame_v2` / `execute_frame_v2_with_validated_pool` return the same
`width * height * 4` RGBA8 bytes; painter order and existing instructions are
unchanged. `DrawPath` does not modify depth/velocity/order buffers.

## 5. GPU WGSL shader + storage buffer layout/parity

Add to `crates/rastr-backend/src/v2_gpu_wgsl.rs` (contract; not yet wired in
Track 3):

### Storage buffers and uniforms

CPU prepares the path once with `rastr_ir::path::prepare_path(path, draw)`
(shared deterministic tessellation; trim/dash/join/cap are baked on CPU). Upload:

- `fill_segments`: `array<vec4<f32>>`, each segment `vec4(a.x, a.y, b.x, b.y)`.
  If empty, bind a 1-element dummy zero buffer and set `fill_count = 0`.
- `stroke_segments`: same layout; dummy buffer if empty.
- Uniform buffer `PathUniforms` (96 bytes, all `vec4` 16-byte aligned):

```wgsl
struct PathUniforms {
    canvas: vec4<f32>,       // width, height, 0, 0
    bounds: vec4<f32>,       // min_x, min_y, max_x, max_y
    fill_color: vec4<f32>,   // straight RGBA in 0..1 (0 when disabled)
    stroke_color: vec4<f32>, // straight RGBA in 0..1 (0 when disabled)
    params0: vec4<u32>,      // fill_count, stroke_count, fill_enabled, stroke_enabled
    params1: vec4<f32>,      // opacity (0..1), 0, 0, 0
};
```

Bind group: `@binding(0) fill_segments`, `@binding(1) stroke_segments`,
`@binding(2) uniform`, `@binding(3) t_dst: texture_2d<f32>` (a copy/read view
of the active canvas target, or render to an offscreen target and composite
with the existing GPU target compositor).

### WGSL prototype (identical coverage math to CPU)

```wgsl
fn edge_cross(a: vec2<f32>, b: vec2<f32>, p: vec2<f32>) -> f32 {
    return (b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y);
}

fn winding_fill(p: vec2<f32>) -> i32 {
    var w: i32 = 0;
    for (var i: u32 = 0u; i < u.params0.x; i = i + 1u) {
        let s = fill_segments[i];
        let a = s.xy;
        let b = s.zw;
        if (a.y <= p.y) {
            if (b.y > p.y && edge_cross(a, b, p) > 0.0) { w = w + 1; }
        } else if (b.y <= p.y && edge_cross(a, b, p) < 0.0) {
            w = w - 1;
        }
    }
    return w;
}

fn winding_stroke(p: vec2<f32>) -> i32 {
    var w: i32 = 0;
    for (var i: u32 = 0u; i < u.params0.y; i = i + 1u) {
        let s = stroke_segments[i];
        let a = s.xy;
        let b = s.zw;
        if (a.y <= p.y) {
            if (b.y > p.y && edge_cross(a, b, p) > 0.0) { w = w + 1; }
        } else if (b.y <= p.y && edge_cross(a, b, p) < 0.0) {
            w = w - 1;
        }
    }
    return w;
}

fn blend_over_straight(dst: vec4<f32>, rgb: vec3<f32>, alpha: f32) -> vec4<f32> {
    let sa = clamp(alpha, 0.0, 1.0);
    let da = dst.a;
    let oa = sa + da * (1.0 - sa);
    if (oa <= 1.0e-12) { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }
    let out_rgb = (rgb * sa + dst.rgb * da * (1.0 - sa)) / oa;
    return vec4<f32>(out_rgb, oa);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(floor(frag.xy));
    if (pixel.x < 0 || pixel.y < 0 ||
        f32(pixel.x) >= u.canvas.x || f32(pixel.y) >= u.canvas.y) {
        return textureLoad(t_dst, clamp(pixel, vec2<i32>(0), vec2<i32>(u.canvas) - vec2<i32>(1)), 0);
    }
    // Only pixels inside the prepared geometry bounds need sampling.
    let origin = vec2<f32>(f32(pixel.x), f32(pixel.y));
    var fill_hits: u32 = 0u;
    var stroke_hits: u32 = 0u;
    for (var sy: u32 = 0u; sy < 4u; sy = sy + 1u) {
        for (var sx: u32 = 0u; sx < 4u; sx = sx + 1u) {
            let p = origin + vec2<f32>((f32(sx) + 0.5) * 0.25, (f32(sy) + 0.5) * 0.25);
            if (u.params0.z != 0u && winding_fill(p) != 0) { fill_hits = fill_hits + 1u; }
            if (u.params0.w != 0u && winding_stroke(p) != 0) { stroke_hits = stroke_hits + 1u; }
        }
    }
    var dst = textureLoad(t_dst, pixel, 0);
    if (fill_hits > 0u) {
        let alpha = (f32(fill_hits) / 16.0) * u.fill_color.a * u.params1.x;
        dst = blend_over_straight(dst, u.fill_color.rgb, alpha);
    }
    if (stroke_hits > 0u) {
        let alpha = (f32(stroke_hits) / 16.0) * u.stroke_color.a * u.params1.x;
        dst = blend_over_straight(dst, u.stroke_color.rgb, alpha);
    }
    return dst;
}
```

Parity requirements (MAE <= 1.0 against `composite_draw_path`):

- Same 4x4 sample grid `px + (sx + 0.5) / 4`, top-left pixel origin, y down
  for both CPU and WGSL. `@builtin(position).xy` is `(px + 0.5, py + 0.5)`;
  `floor(pos.xy)` recovers integer pixel coordinates.
- Same nonzero half-open crossing rule (`a.y <= p.y < b.y` upward,
  `b.y <= p.y < a.y` downward, `edge_cross > 0` / `< 0`).
- Fill is blended before stroke using straight-alpha source-over with
  `coverage * color.a * opacity`, clamped to `[0, 1]`, then quantized to RGBA8.
- Prepared segments are computed on CPU in deterministic f64 and uploaded as
  f32; do not tessellate joins/caps on GPU.
- Golden parity test: render the same `(PathV2, DrawPathV2)` pair on CPU and
  GPU and assert per-channel MAE `<= 1.0` over the path bounds rectangle
  (f32-vs-f64 edge classification can differ on rare boundary samples by one
  sub-sample, and RGBA8 rounding can differ by 1 LSB; both are well within
  MAE 1.0).

## 6. Emitter wiring for `svg_path` (`emit_v2.rs`)

Current `emit_v2.rs` still rasterizes `SvgPath` through
`render_svg_path_trimmed` into a texture (unchanged by Track 3). To emit
`PathV2` + `OpV2::DrawPath`:

1. **Geometry**: `let flattened = shape.svg_path_at(local_time, meta.local_range, meta.fps)?;`
   (morph keyframes are interpolated in local frame time; static `data` is
   flattened directly).
2. **Fit**: `let fitted = crate::assets::fit_path_subpaths(&flattened, dim);`
   using contain-fit over the current (untrimmed) morphed path so trim
   animation draws in place without rescaling.
3. **World transform**: transform fitted local points through the element's
   2D world affine (`Affine2D`) into framebuffer pixel coordinates; stroke
   width scales by the world scale factor (`sqrt(|det(scale)|)` or the uniform
   scale when transforms are uniform). For 3D/rotated elements where a direct
   framebuffer-space path is not exact, keep the existing texture/quad route.
4. **Trim window**: sample `let trim = shape.svg_trim_at(local_time, meta.local_range, meta.fps)?;`.
   `DrawPathV2` has no circular `trim_offset`, so fold it into the window:
   - `span = (trim.end - trim.start).clamp(0, 1)`; if `span <= 1e-12`, emit
     nothing.
   - `base = (trim.start + trim.offset).rem_euclid(1.0)`; `top = base + span`.
   - If `top <= 1.0` emit one `DrawPath` with `trim_start = base`,
     `trim_end = top`; otherwise emit two `DrawPath` ops with `[base, 1.0]`
     and `[0.0, top - 1.0]`.
   - Painters order is preserved (fill then stroke inside each op; wrap pieces
     on the same path are disjoint arc intervals).
5. **Resource interning**: transform the fitted subpaths, then
   `PathV2::new(slot, transformed_subpaths)`; deduplicate pool entries by
   `sha256` (existing pool slot reused when content matches), assign slot =
   `pool.paths.len()` on push.
6. **Draw params**:
   - `fill`: `fill.map(|rgb| [rgb.0[0], rgb.0[1], rgb.0[2], 255])`.
   - `stroke`: `stroke.map(|s| [s.color.0[0], s.color.0[1], s.color.0[2], 255])`.
   - `stroke_width`: `stroke.width` scaled as above.
   - `join`, `cap`, `dash`, `dash_offset`: copied from `ShapeSpec::SvgPath`.
   - `opacity`: `(element.local.opacity.clamp(0.0, 1.0) * 255.0).round() as u8`.
7. **Eligibility**: direct `DrawPath` emission applies to 2D elements without
   per-element effects/masks/non-normal blends (which need the existing
   rasterized texture pipeline); keep the texture route as fallback so current
   static outputs remain bit-identical.
8. **Cache fingerprint**: extend `shape_fingerprint` for `SvgPath` with
   `svg_path_at(local_time, ...)` point bits, `join`, `cap`, `dash`,
   `dash_offset`, sampled trim values, fill, stroke, and stroke width so
   morphed/dashed frames never alias.

## 7. `--plan` lines (`lower.rs::plan_summary`)

Add a deterministic line per expanded `svg_path` element (after the existing
`expanded` element lines; values formatted with `{:.4}` for floats and
`{:?}`/`{}` for ids):

```
  svg_path <id> data <static|morph> morph_frames <none|f0,f1,...> fill <#rrggbb|none> stroke <#rrggbb|none> stroke_width <v> join <token> cap <token> dash <none|v1,v2,...> dash_offset <v> trim_start <v> trim_end <v> trim_offset <v>
```

- `join`/`cap` use `LineJoin::token()` / `LineCap::token()`.
- `dash` is `none` when empty, else comma-separated `{:.4}` values.
- `fill`/`stroke` use the existing `format_rgb` helper or `none`.
- `morph_frames` lists the integer keyframe frames in order when
  `morph_keyframes` is non-empty, else `none`.
- Plan values must match the lowered IR math (contain-fit transform, sampled
  trim/dash/join/cap and morph interpolation).

## 8. Compatibility notes for files not owned by Track 3

- `ShapeSpec::SvgPath` gained 5 fields; all existing matches outside Track 3
  already use `..` (`lower.rs`, `spec/validate.rs`, `emit_v2.rs`,
  `composite.rs`), so no match breakage. External code constructing
  `ShapeSpec::SvgPath` literally must supply the new fields.
- `lib.rs` (both crates) already declares `pub mod path;` /
  `pub mod path_morph;`. No `lib.rs` edit is required. Optional convenience
  re-exports (not required to compile): `rastr_compiler::assets::{fit_svg_subpaths, fit_path_subpaths}`,
  `rastr_compiler::composite::SvgPathKeyframe`,
  `rastr_compiler::path_morph::{flatten_svg_path, morph_svg_paths}`,
  `rastr_ir::path::*`.
- Adding `OpV2::DrawPath` and `ResourcePoolV2::paths` to `v2.rs` requires
  exhaustive-match arms in `v2.rs`, `rastr-backend/src/v2.rs`, and
  `rastr-backend/src/v2_gpu.rs`, plus `ResourcePoolV2` literals without `..`.
- `lower.rs`/`emit_v2.rs` legacy `SvgPath` render path calls
  `assets::parse_svg_path` and `render_svg_path_trimmed`; both are
  bit-identical. YAML with morph keyframes compiles (legacy render uses the
  first keyframe `data`) until the emitter wiring in section 6 is applied.
- `spec/validate.rs` `SvgPath { fill, .. }` fill fallback continues to work
  because `data` remains the first keyframe string.

## 9. Tests in Track 3

- `cargo test -p rastr-ir path` — path hashing/validation, morph topology,
  draw validation, fill/stroke/dash/trim preparation, deterministic sqrt/arc
  math.
- `cargo test -p rastr-compiler path_morph` — command parsing (absolute,
  relative, implicit repeats), midpoint morphs, incompatible topology errors,
  malformed input errors, determinism, endpoint exactness.
- `cargo test -p rastr-compiler composite` / `fit_helpers` — YAML strict
  parsing/rejection for `stroke.join`, `stroke.cap`, `dash`, `dash_offset`,
  morph keyframes; `svg_path_at` static/morph evaluation; contain-fit helper
  parity with `render_svg_path_trimmed`.
- `cargo test -p rastr-backend path` — fill interior/edge AA coverage,
  straight-alpha source-over over existing pixels, stroke width/caps,
  join ordering, dash/offset, trim, determinism, invalid input errors.
