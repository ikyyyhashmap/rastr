# rastr IR v0.2 Specification

> Status: Draft for v0.2 development. v0.1 (`LAYER0_SCHEMA_VERSION = 0`, `.rbc`, `.rir`, `.rseq` formats) remains **completely intact and frozen**. v0.2 is a new parallel encoding that does not alter v0.1 files.

## 1. Binary Framing & Versioning

All `.rbc` v0.2 files use a new magic prefix distinct from v0.1, ensuring zero ambiguity between the two formats.

| Field            | Size  | Format         | Description                                                                         |
|------------------|-------|----------------|-------------------------------------------------------------------------------------|
| Magic            | 4 bytes | `b"RBV2"`      | Fixed identifier for v0.2 binary format.                                            |
| Version          | 2 bytes | u16 LE         | Must be `3` (`V2_FORMAT_VERSION = 3`; Wave A extended `set_lighting`/`draw_mesh3d`). Decoders reject version != 3 with `IrError::UnsupportedV2Version`. |
| Width            | 4 bytes | u32 LE         | Framebuffer width in pixels; must be non-zero.                                      |
| Height           | 4 bytes | u32 LE         | Framebuffer height in pixels; must be non-zero.                                     |
| Frame index      | 8 bytes | u64 LE        | Zero-based integer frame index.                                                     |
| Rate numerator   | 4 bytes | u32 LE         | Numerator of the rational frame rate (`fps = num / den`).                           |
| Rate denominator | 4 bytes | u32 LE         | Denominator of the rational frame rate; must be non-zero.                           |
| Op count         | 4 bytes | u32 LE         | Number of operations in the program.                                                |
| Op data          | Variable | —            | Sequence of operations, each starting with a 1-byte opcode tag.                     |

### Opcode tags (v0.2)

| Tag | Mnemonic   | Operand fields (after tag)                                                                                                                                                          |
|-----|------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 0x01 | `clear`    | `r: u8, g: u8, b: u8`                                                                                                                                                               |
| 0x02 | `fill_span` | `offset: u64, count: u64, r: u8, g: u8, b: u8`                                                                                                                                    |
| 0x03 | `blit_rect` | `x: u32, y: u32, w: u32, h: u32, r: u8, g: u8, b: u8`                                                                                                                             |
| 0x04 | `blit_pixels` | `offset: u64, stride: u64, w: u32, h: u32, byte_len: u64, pixels: [u8; byte_len]`                                                                                                 |
| 0x05 | `set_camera` | `pos: [f64;3] LE, target: [f64;3] LE, up: [f64;3] LE, fov_deg: f64 LE, near: f64 LE, far: f64 LE`                                                                                  |
| 0x06 | `draw_quad3d` | `corners: [[f64;3] LE;4] (world-space quad corners in CCW order: TL, TR, BR, BL), texture_id: Option<u32> LE, tint: [u8;4] LE, opacity: u8 LE, blend: u8 LE, mask: Option<u32> LE, mask_mode: u8 LE` |
| 0x07 | `composite_target` | `source: u32 LE, blend: u8 LE, opacity: u8 LE, matte: u8 LE`                                                                                                                       |
| 0x08 | `push_target` | (no additional fields)                                                                                                                                                              |
| 0x09 | `pop_target`  | (no additional fields)                                                                                                                                                              |
| 0x0D | `set_velocity` | `corners: [[f64; 2] LE; 4]` (per-corner screen-space velocity in pixels per frame for `TL, TR, BR, BL`; applies to the immediately following `draw_quad3d`)                       |
| 0x0E | `set_lighting` | `has_directional: u8`, optional `dir/color/intensity/cast_shadow`, `ambient_color/intensity`, `shadow_map_size`, `has_environment: u8`, optional `environment map/intensity`, then Appended in v3: `point_count: u32` + 8 f64 per point (`pos xyz, color rgb, intensity, range`) and `spot_count: u32` + 13 f64 per spot (`pos xyz, target xyz, color rgb, intensity, range, inner_angle_deg, outer_angle_deg`) |
| 0x0F | `draw_mesh3d` | `mesh: u32 LE, transform: [f64;16] LE, base_color[3], metallic, roughness, emissive[3], opacity: u8, depth_test: u8, base_color_texture: Option<u32>, metallic_roughness_texture: Option<u32>, normal_map: Option<u32>, normal_scale: f64 LE`, then v3 appended `has_velocity: u8` (+ optional `velocity.x: f64 LE, velocity.y: f64 LE` screen pixels/frame written to the velocity buffer) |
| 0x10 | `draw_custom3d` | `shader: u32 LE, instances: u32 LE, seed: u64 LE, bounds_min: [f64;3] LE, bounds_max: [f64;3] LE, size_world: f64 LE, speed: f64 LE, params: [f64;16] LE, depth_test: u8` |
| 0x11 | `draw_path` | `path: u32 LE`, `has_fill: u8` (+`fill: [u8;4]`), `has_stroke: u8` (+`stroke: [u8;4]`), `stroke_width: f64 LE`, `join: u8` (0 miter,1 round,2 bevel), `cap: u8` (0 butt,1 round,2 square), `dash_count: u32 LE`, `dash: [f64; dash_count] LE`, `dash_offset: f64 LE`, `trim_start: f64 LE`, `trim_end: f64 LE`, `opacity: u8` (straight-alpha 4x4 supersampled canvas fill+stroke, nonzero winding; see `specs/wave-a/track3.md`) |
| 0x12 | `working_space` | `space: u8` (0 `linear_rec709`, 1 `acescg`); converts the active linear-HDR accumulation buffer from the current working space to `space` (multiple conversion ops are allowed and paired around grading) |
| 0x13 | `draw_mesh3d_instanced` | `mesh: u32 LE, instances: u32 LE, base_color[3], metallic, roughness, emissive[3], opacity: u8, depth_test: u8, base_color_texture: Option<u32>, metallic_roughness_texture: Option<u32>, normal_map: Option<u32>, normal_scale: f64 LE, has_velocity: u8` (+ optional `velocity.x/y: f64 LE`) — rasterizes `ResourcePoolV2.meshes[mesh]` once per record of the content-addressed `ResourcePoolV2.instances[instances]` buffer (per-instance affine 4x4 transform + linear RGBA tint multiplier) |

### Validation at decode time

- Must begin with magic `RBV2`; else `IrError::BadMagic { found: [...] }`.
- Version must be 2; else `IrError::UnsupportedVersion { found }`.
- Op count must not exceed the remaining input bytes divided by `MIN_OP_LEN` (= 1). Excess bytes trigger `IrError::TrailingBytes`.
- Each opcode tag must be one of the defined tags; unknown tags trigger `IrError::UnknownOpcode { tag, offset }`.
- All f64 values must be finite (reject NaN/inf); non-finite triggers `IrError::InvalidCameraV2` for camera fields or `IrError::InvalidOpV2` for quad corners.
- For `set_camera`: `near > 0`, `far > near`. If violated, `IrError::UnknownOpcode` with context "set_camera near/far invariants".
- For `draw_quad3d`: all four corners must be finite f64; texture_id if present must fit in u32.
- For `set_lighting`: all directional/ambient colors and intensities must be finite and `>= 0`; a present directional `dir` must be finite with `|dir|^2 > 1e-12`; `shadow_map_size` must be within `32..=2048`; optional environment intensity must be finite `>= 0` and the referenced environment slot must exist (`IrError::InvalidOpV2`).
- For `draw_mesh3d`: a preceding `set_lighting` is required; all 16 transform entries must be finite, the bottom row must be exactly `[0, 0, 0, 1]`, the upper-left 3x3 block must have `|det| > 1e-12`; `base_color` channels and `metallic` must be within `[0, 1]`; `roughness` must be within `[0.02, 1]`; `emissive` channels must be finite and `>= 0`; `normal_scale` must be finite `>= 0`. The referenced mesh slot must exist in `ResourcePoolV2.meshes`; any texture slots must exist in `ResourcePoolV2.textures`; a `normal_map` requires the mesh to carry both per-vertex normals and texcoords (loud validation error otherwise).
- For `draw_mesh3d_instanced`: same material/velocity validation as `draw_mesh3d`; the referenced mesh slot must exist in `ResourcePoolV2.meshes`, the instance buffer slot must exist in `ResourcePoolV2.instances`, and texture slots must exist in `ResourcePoolV2.textures`. Each instance record is validated at resource construction: affine bottom row `[0,0,0,1]`, invertible upper-left 3x3 (`|det| > 1e-12`), finite transform entries, finite tint RGB `>= 0` (unbounded above for HDR emissive multipliers) and tint alpha in `[0, 1]`. `MAX_MESH_INSTANCES_V2 = 100_000`.
- For `draw_custom3d`: a preceding `set_lighting` is required; `instances` must be within `1..=4096`; `bounds_min[axis] < bounds_max[axis]` on all axes; `size_world` finite `> 0`; `speed` finite `>= 0`; all 16 `params` finite; the referenced shader slot must exist in `ResourcePoolV2.shaders` and have `stage == scene_3d`.
- For post op `hdr_bloom` (tag 22: `threshold: f64, intensity: f64, radius: f64`): `threshold` must be finite and within `(1.0, 64.0]`, `intensity` finite in `[0, 16]`, `radius` finite in `(0, 64]`. Requires an active `begin_shutter` accumulation. `threshold <= 1.0` is rejected so SDR pixels never bloom.
- For post op `custom_shader` (tag 17: `shader_id: u32 LE, params: [f64;16] LE`): all 16 params finite and the referenced shader slot must exist with `stage == camera`. It requires an active `begin_shutter` accumulation and a prior `set_camera`; CPU-only execution fails loudly with `BackendError::UnsupportedV2Op`.
- Validate that no single operation writes beyond the framebuffer bounds implied by `width`/`height` (for clear/fill_span/blit_rect/blit_pixels). For `draw_quad3d`, corner projection must produce screen coordinates within `[0, width]` × `[0, height]`; overflow triggers `IrError::UnknownOpcode` with context "draw_quad3d projects out of bounds".
- Encode `encode_rbc_v2` validates the program first; invalid programs are **never** encoded.

### Maximum bounds

- `MAX_V2_OPS = 4_194_304` (2^22): encoded as u32; exceeding triggers `IrError::TooManyOps`.
- `MAX_V2_PROGRAM_BYTES = 1_073_741_824` (1 GiB): total encoded size must not exceed this; decoder rejects oversized inputs.
- `MAX_MESH_INSTANCES_V2 = 100_000`: maximum records per content-addressed instance buffer.
- `MAX_TEXT3D_CHARS = 64`: maximum glyph characters accepted by a `text3d` shape (compiler-side procedural mesh limit).

## 2. Content-Addressed Resource Tables

Layer 0 resource pools are shared across frames inside `.rseq` v0.2 containers. Resources are identified by their **SHA-256 digest**; content duplication is eliminated automatically.

### Texture (RGBA / sRGB / linear metadata)

| Field            | Type            | Description                                                                   |
|------------------|-----------------|-------------------------------------------------------------------------------|
| `content_sha256` | `[u8; 32]`      | SHA-256 of the raw pixel bytes; also serves as the content address.           |
| `width`          | `u32`           | Texture width in pixels; must be > 0.                                         |
| `height`         | `u32`           | Texture height in pixels; must be > 0.                                        |
| `format`         | `PixelFormat`   | `Rgba8Unorm` or `Rgba16Float`; indicates pixel layout.                        |
| `color_space`    | `ColorSpace`    | `SRgb` or `LinearHdr`; governs how the texture is sampled in the pipeline.    |
| `pixels`         | `Vec<u8>`       | Tightly packed pixel bytes (`width * height * 4` for RGBA8, or `width * height * 2` per channel for 16F).        |
| `id`             | `u32`           | Pool slot index; distinct from the SHA-256 content address.                    |

### Font / glyph atlases

| Field            | Type            | Description                                                                      |
|------------------|-----------------|----------------------------------------------------------------------------------|
| `content_sha256` | `[u8; 32]`      | SHA-256 of the combined atlas bitmap + coverage mask bytes.                      |
| `width`          | `u32`           | Atlas width in pixels; > 0.                                                      |
| `height`         | `u32`           | Atlas height in pixels; > 0.                                                     |
| `glyphs`         | `Vec<GlyphRef>` | Each glyph records: ascii code, UV rect `[u0,v0,u1,v1]`, pixel advance, bearings. |
| `id`             | `u32`           | Pool slot index.                                                                 |

### Static / dynamic mesh vertex + index buffers

| Field            | Type            | Description                                                                   |
|------------------|-----------------|-------------------------------------------------------------------------------|
| `content_sha256` | `[u8; 32]`      | SHA-256 of the concatenated position + normal + texcoord byte streams.         |
| `vertices`       | `Vec<[f64;3]>`  | Position coordinates in model space.                                          |
| `indices`        | `Vec<u32>`      | Triangle strip / list topology.                                               |
| `normals`        | `Vec<[f64;3]>`  | Vertex normals (optional; if absent, flat shading).                           |
| `texcoords`      | `Vec<[f64;2]>`  | Per-vertex texture coordinates (optional).                                    |
| `id`             | `u32`           | Pool slot index.                                                              |

`.rseq` v2 containers serialize `ResourcePoolV2.meshes` and `ResourcePoolV2.shaders`
(format version 8) as Zstd-compressed little-endian `u32`/`f64` streams
(`vertex_count`, vertices, `index_count`, indices, `normal_count`, normals,
`texcoord_count`, texcoords, `tangent_count`, tangents; then `shader_count`, per shader `id u32`, `stage u8`,
`raw_len u64`, `stored_len u64`, WGSL UTF-8 bytes) alongside textures, 3D LUTs, and curve LUTs.

### HDR environment resources (`ResourcePoolV2.environments`)

| Field | Type | Description |
|-------|------|-------------|
| `id` | `u32` | Pool slot index (must equal position). |
| `width`, `height` | `u32` | Linear equirectangular source dimensions (> 0). |
| `source` | `Vec<[f32;3]>` | Source equirectangular radiance (`width * height`, row-major). |
| `irradiance` | `Vec<[f32;4]>` | Diffuse irradiance cube map atlas (`6 * 16 * 16` RGBA texels, cosine-weighted hemisphere 64 spp). |
| `prefilter` | `Vec<[f32;4]>` | GGX prefiltered specular cube map atlas (`5 * 6 * 16 * 16` RGBA texels, roughness levels 0..=1, 64 spp). |
| `brdf_lut` | `Vec<[f32;2]>` | Split-sum BRDF integration LUT (`16 * 16` RG samples indexed `(N·V, roughness)`). |
| `sha256` | `[u8;32]` | SHA-256 over dimensions and all float tables. |

Built by `EnvironmentV2::new` from Radiance `.hdr` source parsed by pure-safe
`rastr_ir::parse_hdr` (header `FORMAT=32-bit_rle_rgbe`, `-Y H +X W`, flat and
new-style RLE scanlines, strict bounds/truncation errors). Runtime CPU/GPU
shading performs identical cube-face selection and manual bilinear sampling;
when `lighting.environment` is `None` the analytic studio-gradient IBL remains
the default. Mesh resources also carry optional per-vertex tangent frames
(`tangents: Vec<[f64;4]>`, empty or same length as vertices) used for
tangent-space normal mapping; missing tangents are computed deterministically
from positions, texcoords, and normals.

### Audio tracks (existing WAV / sample contract)

Unchanged from v0.1: a RIFF/WAVE payload with known chunk structure. SHA-256 of the WAV bytes serves as the content address; the pool stores the full `Vec<u8>` payload.

### 3D LUT resources (`.cube`)

| Field | Type | Description |
|-----------------------------|--------------|--------------------------------------------------------------------------------|
| `id` | `u32` | Pool slot index (`ResourcePoolV2.luts`). |
| `size` | `u32` | Cube edge length `N` in `2..=65`; data contains `N^3` RGB triples. |
| `domain_min`, `domain_max` | `[f64;3]` | Per-channel input domain (`max > min`, finite). |
| `values` | `Vec<[f64;3]>` | Output RGB triples ordered red-fastest (`index = r + N*(g + N*b)`). |
| `sha256` | `[u8;32]` | SHA-256 over size, domain bounds, and `f64` table bits (content address/dedup key). |

Parsed by the pure safe `rastr_ir::lut::parse_cube` from `.cube` text: optional
quoted `TITLE`, required `LUT_3D_SIZE`, optional `DOMAIN_MIN`/`DOMAIN_MAX`
(defaults `0 0 0` / `1 1 1`), `#` comments, and exactly `N^3` finite `r g b`
lines. Unknown directives, `LUT_1D_SIZE`, duplicates, non-finite values,
inverted domains, bad sizes, and wrong entry counts fail loudly with line
numbers. Inputs outside the domain clamp to the cube border; interpolation is
deterministic trilinear (default) or tetrahedral (opt-in per op / YAML `interpolation`), mirrored by WGSL.

### Vector path resources (`ResourcePoolV2.paths`)

`PathV2 { id, subpaths: Vec<PathSubpathV2{points: Vec<[f64;2]>, closed}>, sha256 }`
is content-addressed over its subpath geometry. Every polyline has >= 2 finite
points, the pool enforces `id == slot`, and `OpV2::DrawPath(DrawPathV2)` carries
straight RGBA fill/stroke colors, stroke width, join/cap tokens, dash array +
offset, trim start/end, and opacity. CPU golden tessellation/trim/dash/join/cap
lives in `rastr_ir::path::prepare_path` and is mirrored pixel-for-pixel by the
WGSL 4x4 supersampled path shader (see `specs/wave-a/track3.md`).

### Hue curve LUT resources (`ResourcePoolV2.hue_curves`)

`HueCurveLutV2 { id, size (2..=4096), values: [[sat_multiplier, hue_offset_turns]; size], sha256 }`
is content-addressed over sample bits. `sat_multiplier` is validated in
`[0, 2]` (identity 1.0) and `hue_offset_turns` in `[-1, 1]` (identity 0.0).

### Instance buffer resources (`ResourcePoolV2.instances`)

`InstanceBufferV2 { id: u32, instances: Vec<MeshInstanceV2>, sha256: [u8; 32] }` is
content-addressed over the ordered records. Each `MeshInstanceV2` stores
`transform: [[f64;4];4]` (row-major affine world matrix: bottom row `[0,0,0,1]`,
invertible upper-left 3x3 with `|det| > 1e-12`) and `tint: [f64;4]` (linear
multiplier: RGB scales both `base_color` and `emissive`, alpha scales the
op-level opacity). Buffers must contain `1..=MAX_MESH_INSTANCES_V2` records and
`id == slot index`. Thousands of identical blocks/props share one mesh slot
plus one compact instance buffer in `.rseq`.

### `.rseq` v2 resource serialization (format version 8)

`RSEQ_V2_VERSION` is 8. In addition to textures/environments/luts/curves/meshes/shaders,
the container serializes `hue_curves` (Zstd little-endian `f64` pairs),
`paths` (subpath count, closed byte, point count, `f64 x/y` pairs, SHA-256), and
`instances` (instance buffer count, per buffer `id u32`, Zstd little-endian
`u32 count` followed by `count * 160` bytes of `f64` transform/tint records).

### WGSL shader resources (`ResourcePoolV2.shaders`)

| Field | Type | Description |
|-----------------------|--------------|------------------------------------------------------------------------------|
| `id` | `u32` | Pool slot index (must equal position in `ResourcePoolV2.shaders`). |
| `stage` | `u8` | `0 = camera`, `1 = scene_3d`; controls the binding/entry-point contract. |
| `source` | UTF-8 text | Bounded WGSL source (`1..=65536` bytes, no NUL bytes). |
| `sha256` | `[u8;32]` | SHA-256 over `[stage_byte] ++ source bytes` (content address/dedup key). |

Every shader is parsed and validated with pure-safe-Rust `naga` (`Capabilities::empty()`,
`ValidationFlags::all()`, `validate_no_overrides`) when the resource is constructed and
re-validated by `ResourcePoolV2::validate`:

- Syntax errors report line:column and message.
- Disallowed capabilities: float64/int64, push constants, ray queries, subgroups,
  pipeline-overridable `override` constants, storage buffers/textures, workgroup memory.
- Entry points: exactly one fragment entry point named **`fs_main`** returning
  `@location(0) vec4<f32>` (or a single-member struct bound to location 0); missing/extra
  entry points fail with explicit errors.
- Bind group contract: only `@group(0)` bindings are allowed, with exact names, counts, and
  types per stage (any extra/missing/duplicate/misnamed/wrong-type binding fails loudly).

**Stage `camera` (5 bindings):**

| Binding | Name | WGSL declaration |
|---------|------------|-----------------------------------------------|
| 0 | `uniforms` | `var<uniform> uniforms: CameraUniforms` |
| 1 | `t_color` | `texture_2d<f32>` (current linear-HDR accumulation) |
| 2 | `t_depth` | `texture_2d<f32>` (accumulated linear view-space depth in `.r`, weight in `.g`) |
| 3 | `t_velocity` | `texture_2d<f32>` (xy screen-space velocity in pixels/frame) |
| 4 | `s_input` | `sampler` (filtering) |

```wgsl
struct CameraUniforms {
    resolution: vec2<f32>,
    frame_index: u32,
    fps: f32,
    cam_pos: vec3<f32>,
    fov_deg: f32,
    near: f32,
    far: f32,
    params: array<vec4<f32>, 4>,
};
```
Uniform layout (112 bytes): resolution at 0, frame_index at 8, fps at 12, cam_pos at 16,
fov_deg at 28, near at 32, far at 36, params at 48 (16-byte aligned, 64 bytes).
`fs_main` takes only `@builtin(position) pos: vec4<f32>` (the backend supplies the fullscreen
vertex stage). The shader output is linear-HDR RGBA written to a new accumulation buffer.

**Stage `scene_3d` (3 bindings):**

| Binding | Name | WGSL declaration |
|---------|------------|-----------------------------------------------|
| 0 | `uniforms` | `var<uniform> uniforms: Scene3DUniforms` |
| 1 | `t_shadow` | `texture_depth_2d` (shared `DrawMesh3D` shadow map) |
| 2 | `s_shadow` | `sampler_comparison` |

```wgsl
struct Scene3DUniforms {
    view_proj: mat4x4<f32>,   // world -> clip (same projection as DrawMesh3D)
    camera_pos: vec4<f32>,    // xyz cam pos, w = 1
    resolution: vec4<f32>,    // x = width, y = height, z = frame_index, w = fps
    planes: vec4<f32>,        // x = near, y = far, z = size_world, w = far
    bounds_min: vec4<f32>,    // xyz bounds min, w = instances
    bounds_max: vec4<f32>,    // xyz bounds max, w = speed
    seed: vec4<u32>,          // x = seed low, y = seed high
    ambient: vec4<f32>,       // rgb studio-gradient ambient radiance, w = shadow valid
    dir_dir: vec4<f32>,       // xyz dir toward light, w = intensity
    dir_color: vec4<f32>,     // rgb linear color, w = cast_shadow
    basis_right: vec4<f32>,   // xyz light basis right, w = min_x
    basis_up: vec4<f32>,      // xyz light basis up, w = max_x
    basis_fwd: vec4<f32>,     // xyz light basis forward, w = min_y
    shadow_bounds: vec4<f32>, // x = max_y, y = min_z, z = max_z, w = shadow_map_size
    cam_right: vec4<f32>,     // xyz camera right, w = aspect
    cam_up: vec4<f32>,        // xyz camera up, w = focal
    params: array<vec4<f32>, 4>,
};
```
Uniform layout (368 bytes): `view_proj` at 0 (64 bytes), then 15 `vec4` fields from offset 64
to 304, `params` at 304 (64 bytes).
`fs_main` must take exactly four `@location` inputs:
`@location(0) uv: vec2<f32>` (billboard local coordinates in `[-1, 1]`),
`@location(1) world_pos: vec3<f32>`, `@location(2) view_z: f32`,
`@location(3) seed: f32`, and return `@location(0) vec4<f32>` as **premultiplied linear HDR
RGBA**.
The backend supplies the instanced camera-facing billboard vertex stage: for each
`instance_index` it hashes `(seed, instance_index)` into `bounds_min..bounds_max`, applies a
closed-form drift `fract(phase + drift * t * speed / span)` with `t = frame_index / fps`,
expands a camera-facing quad of world half-size `size_world * (0.55..1.45)`, and projects it
through `view_proj`. Rendering targets the linear-HDR accumulation buffer with premultiplied
alpha blending and depth-tests against the shared `Depth32Float` Z-buffer (`LessEqual`, no
depth write), so particles are occluded by meshes in front and visible in front of meshes.
Requires an active `begin_shutter` accumulation (scene-linear HDR pass). Both custom shader
stages are GPU-only: the CPU executor returns `BackendError::UnsupportedV2Op` explicitly.

### 1D curve LUT resources

| Field | Type | Description |
|-----------------|-------------------|-------------------------------------------------------------------------|
| `id` | `u32` | Pool slot index (`ResourcePoolV2.curves`). |
| `size` | `u32` | Sample count (`2..=4096`; compiler bakes `1024` samples). |
| `values` | `Vec<[f64;4]>` | `[r_curve, g_curve, b_curve, luma_curve]` outputs at input `i/(size-1)`. |
| `sha256` | `[u8;32]` | SHA-256 over size and sample bits. |

Curves are baked at compile time from strictly increasing `[x, y]` control
points in `[0, 1]` using a monotonic cubic Hermite (Fritsch–Carlson) spline;
values outside the first/last control point clamp to
the endpoint value.

## 3. Minimal, Orthogonal IR v0.2 Opcode Set (Undrawn Instructions)

The following opcodes form the complete v0.2 instruction set. They are **undrawn**: they emit no pixels until executed by a backend. The executor (CPU golden or optional wgpu GPU) interprets them deterministically.

### Implementation status (Phase 2 vertical slice)

The codec (`rastr-ir::v2`) implements `Clear`, `FillSpan`, `BlitRect`, `BlitPixels`, `SetCamera`, `DrawQuad3D`, `SetLighting`, `DrawMesh3D`, `PushTarget`, `PopTarget`, `CompositeTarget`, `PostOp`, `BeginShutter`, and `EndShutterSample`. Reserved future opcodes (glyph-run) remain unimplemented and are rejected loudly rather than silently ignored.

The CPU golden executor implements `Clear`, `FillSpan`, `BlitRect`, `BlitPixels`, `SetCamera`, `SetVelocity`, `DrawQuad3D` (solid/textured, `depth_test` toggle, all blend modes, all four mask modes), the `PushTarget` / `PopTarget` / `CompositeTarget` offscreen target stack, display `PostOp` effects, and the linear-HDR shutter accumulation pipeline (`BeginShutter` / `EndShutterSample` / `VelocityMotionBlur` / `Dof` / `Bloom` / `LensDistortion` / `Exposure` / `ColorGrade` / `Lut3D` / `Curves` / `ToneMap`). The optional `wgpu` GPU backend implements the same instruction set (including hardware 3D textures for `.cube` LUTs and 2D LUT textures for curves) and matches the CPU golden executor with deterministic MAE parity tests.

The v0.2 camera shutter supports two explicit modes: `mode: velocity` (default) emits a single sample plus a per-pixel velocity buffer and `postop velocity_motion_blur`, while `mode: samples` keeps the temporal multi-sample accumulation used as the ground-truth reference. In multi-sample mode, deferred per-element `glow` / `gaussian_blur` effects are baked once per frame into the content-addressed element source texture instead of re-running the full-canvas target chain per sub-sample.

`autofocus_target` resolves the named element's world-space center through the full hierarchy at frame time and uses its camera-forward depth as an explicit `focus_distance` for `postop dof` (failing loudly if the target id is missing or behind the camera).

### Frame / pass setup

- **`SetCamera`** — establishes the camera for subsequent geometry draws.
  - Fields: `pos: Vec3` (world), `target: Vec3` (world), `up: Vec3` (world), `fov_deg: f64`, `near: f64`, `far: f64`.
  - Uses true pinhole projection: `focal = cot(fov_deg / 2)` where `cot(x) = 1 / tan(x)`. The same formula as the existing Layer 0 camera (`cos_half / sin_half` with `fov` in degrees).
  - Builds a right-handed view matrix: `forward = normalize(target - pos)`, `right = normalize(cross(forward, up))`, `true_up = cross(right, forward)`. All must be finite and non-degenerate (cross product magnitude > 1e-12).

- **`SetColorSpace`** (`srgb` / `linear_hdr`) — declares the color space of subsequent pixel operations. For the minimal slice, operations default to `srgb`; the executor applies `linear_to_srgb` conversion on output when `linear_hdr` is set. (Future expansion; not strictly required for the minimal slice.)

- **`Clear`** — fills the entire framebuffer with a single RGBA color. Identical encoding to v0.1 `Clear` opcode but placed in v0.2 stream.

### Geometry draws

- **`DrawQuad3D`** — rasterizes a textured or solid textured quad in perspective, with a depth buffer and Porter-Duff alpha blending.
  - Fields: four `Vec3` corners in world space (ordered `TL, TR, BR, BL` counter-clockwise when viewed from the front), `texture_id: Option<u32>`, `tint: [u8;4]` (RGBA, straight-alpha), `opacity: u8` (global opacity multiplier 0–255), `blend: BlendMode`, `mask: Option<u32>` (optional mask texture ID), `mask_mode: MaskMode` (optional mask application mode), `depth_test: bool` (Z-buffer test/write enable).
  - Perspective-correct interpolation of UVs and depth (view-space z) across the quad. Uses the camera established by the most recent `SetCamera`.
  - Depth test: when `depth_test` is `true`, `new_z <= existing_z` — later draw wins on ties (deterministic painter's-order tie-break); fully opaque source-over quads write the Z-buffer while translucent quads test against it without writing. When `depth_test` is `false`, the quad composites strictly in painter's order with no depth test or depth write.
  - Porter-Duff `source-over` blend for non-premultiplied RGBA8: `out_rgb = src_rgb*src_a + dst_rgb*(1-src_a)`, `out_a = src_a + dst_a*(1-src_a)`.

- **`DrawRect`** — axis-aligned 2D rectangle in screen space (convenience; equivalent to `DrawQuad3D` with corners at projected screen positions). Included for compatibility with existing pipelines; backend may reject it if only `DrawQuad3D` is supported.

### Physically-based mesh shading (`SetLighting`, `DrawMesh3D`)

- **`SetLighting(LightingV2)`** — establishes the deterministic lighting state for all subsequent `DrawMesh3D` instructions in the program:
  - `directional: Option<DirectionalLightV2>` — `dir` points **toward** the light, `color` is linear RGB, `intensity >= 0`, `cast_shadow` enables the deterministic directional shadow map.
  - `ambient: AmbientLightV2` — studio-gradient HDR IBL base radiance `base = color * intensity` (hemispheric sky/horizon/ground gradient, see below).
  - `shadow_map_size: u32` — square shadow-map edge length in texels (`32..=2048`).
- **`DrawMesh3D(DrawMesh3DV2)`** — rasterizes a content-addressed triangle mesh (`ResourcePoolV2.meshes`, `indices` must be a non-empty multiple of 3) with a metallic/roughness PBR material:
  - `mesh: u32` — mesh pool slot.
  - `transform: [[f64; 4]; 4]` — row-major affine world matrix. Normals use the inverse-transpose of the upper-left 3x3 block.
  - `material: PbrMaterialV2` — `base_color: [f64; 3]` (linear albedo `[0, 1]`), `metallic: [0, 1]`, `roughness: [0.02, 1]`, `emissive: [f64; 3]` (`>= 0`).
  - `opacity: u8` (`0..=255`), `depth_test: bool`.

The CPU golden executor and the WGSL GPU executor implement the same clean-room Cook-Torrance GGX BRDF:

- GGX/Trowbridge-Reitz normal distribution `D(N·H)` with `alpha = roughness^2`.
- Separable Smith GGX geometry masking/shadowing `G(N·V, N·L) = G1(N·V) * G1(N·L)`.
- Schlick Fresnel `F(V·H) = F0 + (1 - F0) (1 - V·H)^5`, with `F0 = mix(0.04, base_color, metallic)`.
- Energy-conserving diffuse `kD * base_color / pi` with `kD = (1 - F) * (1 - metallic)`.
- Analytic hemispheric **studio-gradient IBL** derived from `base = ambient.color * ambient.intensity`:
  - `horizon = 0.9 * base`, `gradient = 0.5 * base` (sky at `ω.y = +1` is `1.4 * base`, horizon `0.9 * base`, ground `0.4 * base`).
  - Diffuse irradiance is the exact closed-form cosine-weighted hemisphere integral of the linear-gradient environment: `E(n) = horizon + gradient * (2/3) * n.y`.
  - Specular environment reflection is GGX roughness-weighted along the up axis: `y = reflect_y * (1 - r^2) + (2/3) * n.y * r^2` with `reflect_y = 2*(N·V)*N.y - V.y`, sampled as `horizon + gradient * y`.
  - Roughness-aware Schlick Fresnel `F = F0 + (max(1 - roughness, F0) - F0) * (1 - N·V)^5`; ambient contribution is `base_color*(1-metallic)*(1-F)*E(n) + F*reflected`.
- Two-sided shading: the interpolated world normal is flipped toward the camera so back faces are lit consistently.
- **Per-vertex normals** are interpolated perspective-correct and renormalized per fragment (`MeshV2.normals`; OBJ `vn` entries or area-weighted smooth normals from the YAML/OBJ loader; `cube.obj` and `plane.obj` keep flat per-face normals via explicit `vn`).
- **HDR float headroom:** shading returns **unclamped scene-linear radiance**. Inside a `BeginShutter` accumulation, `DrawMesh3D` writes this radiance into a linear-HDR layer (`f64` on CPU golden, `Rgba16Float` on GPU) and `EndShutterSample` composites it directly over the background instead of the 8-bit clamped sRGB chunk; display-space canvas writes (quads, blits, clear, display post ops) clear linear coverage where they draw. Bright GGX highlights therefore roll off smoothly through `Exposure` / `ColorGrade` / `Lut3D` / `Curves` / `ToneMap` (ACES / Reinhard / AgX) instead of clipping at `[0, 1]`. Outside shutter accumulation, meshes write the clamped sRGB display pixel as before.
- Without a tone mapper (`ToneMap(None)`), accumulated HDR radiance clips at display white in the final sRGB transfer.

**Deterministic soft shadows (3x3 PCF):** when `directional.cast_shadow` is true, the executor builds an orthographic light-space volume covering all `DrawMesh3D` meshes in the program (light basis from `dir`, padded bounds, normalized depth). The CPU golden executor rasterizes the shadow map deterministically; the GPU executor renders the identical volume with an orthographic depth pass. Shading samples the map with a 3x3 PCF kernel after offsetting the receiver position along the shading normal (`SHADOW_NORMAL_OFFSET = 0.02`) and applying normalized depth bias (`SHADOW_BIAS = 0.0025`). Out-of-frustum and in-front-of-map samples return `1.0` (fully lit).

`.rir` v0.2 canonical text:

```text
set_lighting <0|1> <dir x> <dir y> <dir z> <r> <g> <b> <intensity> <cast 0|1> <amb r> <amb g> <amb b> <amb intensity> <shadow_map_size> <env_id|none> <env_intensity> <point_count> <8 f64 per point> <spot_count> <13 f64 per spot>
draw_mesh3d <mesh_id> <16 transform f64> <base r> <base g> <base b> <metallic> <roughness> <emissive r> <emissive g> <emissive b> <opacity> <depth_on|depth_off> <base_tex|none> <mr_tex|none> <normal_map|none> <normal_scale> <velocity none|<dx> <dy>>
draw_mesh3d_instanced <mesh_id> <instance_buffer_id> <base r> <base g> <base b> <metallic> <roughness> <emissive r> <emissive g> <emissive b> <opacity> <depth_on|depth_off> <base_tex|none> <mr_tex|none> <normal_map|none> <normal_scale> <velocity none|<dx> <dy>>
working_space <linear_rec709|acescg>
draw_path <path_id> <fill|none> <stroke|none> <stroke_width> <join> <cap> <dash|none> <dash_offset> <trim_start> <trim_end> <opacity>
```

`postop` tokens added: `postop lut3d <lut_id> <strength> <trilinear|tetrahedral>`, `postop hue_curves <lut_id>`, `postop hsl_qualifier <hue_center_deg> <hue_range_deg> <sat_min> <sat_max> <luma_min> <luma_max> <softness> <alpha|alpha_inverted|luma|luma_inverted>`.

With directional presence `0`, all directional fields must be zero; with `1`, `dir`/`color`/`intensity`/`cast` are encoded explicitly. Environment token `none` requires intensity `0.0`. `draw_mesh3d` and `set_lighting` round-trip byte-for-byte through `disasm_v2` / `asm_v2`.

### Typography

- **`DrawGlyphRun`** — renders positioned glyph quads from a glyph atlas. (Future; opcode present in enum for roundtrip but executor may return `UnsupportedOp` until implemented.)

### Post‑process / optics ops

- **`ApplyBlur`** (gaussian/box, radius) — blurs the current framebuffer. (Future.)
- **`ApplyGlow`** (threshold, softness, radius, intensity) — glows bright areas. (Future.)
- **`ApplyBloom`** (threshold, knee, intensity, octaves) — bloom effect. (Future.)
- **`ApplyDof`** (thin-lens parameters + focus distance/autofocus mode) — depth of field. (Future.)
- **`ApplyToneMap`** (`none` / `reinhard` / `aces_filmic` / `agx`) — tone mapping HDR to sRGB. (Future.)
- **`ApplyExposure`** (value) — exposure adjustment. (Future.)

### Compositing

The offscreen target stack has an explicit maximum nesting depth of `MAX_TARGET_DEPTH = 8`. Offscreen target identifiers are 1-based stack depths: the first `PushTarget` from the root canvas creates target `1`, the next nested push creates target `2`, and so on. Programs that push beyond `MAX_TARGET_DEPTH`, pop an empty stack, leave targets unclosed at program end, or reference an unknown/active/not-yet-created source are rejected loudly at validation (`IrError::InvalidOpV2`) and at execution (`BackendError::V2State`).

- **`PushTarget`** — saves the previously active canvas and switches to a fresh, transparent-black offscreen target of canvas dimensions with its own cleared depth buffers. Pushing at depth `d` assigns/initializes target id `d + 1`; reusing an id clears its previous contents.
- **`PopTarget`** — restores the previously saved canvas target; the popped offscreen target's contents are retained (addressable by `CompositeTarget` by id) until the same id is pushed again.
- **`CompositeTarget`** — composites the retained source target onto the active canvas using the specified blend mode, opacity (`0..=255`), and matte mode. The source and destination are handled as non-premultiplied RGBA8 pixels; the blend math matches `DrawQuad3D` (all `BlendMode` variants supported). The effective source alpha is `opacity/255 * matte_factor`, where `matte_factor` is:
  - `alpha`: `src_alpha`
  - `luminance`: `luma(straight_src_rgb) * src_alpha`
  - `alpha_inverted`: `1 - src_alpha`
  - `luminance_inverted`: `(1 - luma(straight_src_rgb)) * src_alpha`

  Compositing is a 2D display-space operation: it does not modify the destination depth buffers. Display `PostOp` instructions are permitted on a pushed offscreen target while a shutter accumulation is active, but still rejected on the root canvas inside `BeginShutter`.

**Project linking (compiler-emitted, no executor awareness):** `rastr-compiler` links a multi-file project (`main.yaml`) purely by emitting ordinary v0.2 programs over the existing target stack and one merged `ResourcePoolV2`. Each active group frame is wrapped in a fresh `PushTarget` (wrapper id 1 at stack base 0; group-internal `CompositeTarget` sources are shifted by +1), its ops run, `PopTarget` retains the wrapper, and `CompositeTarget { source: 1, blend, opacity, matte }` composites the group onto the root at the manifest's timeline placement. Per-group pools are merged by SHA-256 content hash per resource category with all local resource ids in every op remapped to the merged slots. `rastr-backend` stays a dumb executor with zero knowledge of folders, groups, or `main.yaml`.

### Post-process / optics operations (`post_op`, `begin_shutter`, `end_shutter_sample`)

Post operations are explicit undrawn instructions in the frame stream. `BeginShutter { samples, background }` starts temporal accumulation; each sample is rendered into the active canvas with normal `SetCamera`/`DrawQuad3D` instructions and committed with `EndShutterSample`, which composites the sample over `background` in sRGB, converts to linear HDR, and accumulates `1/samples` weight plus a per-pixel linear view-space depth buffer. After all samples, the following `PostOp` instructions run in order:

- `VelocityMotionBlur { shutter_angle_deg, phase_deg }` — single-pass velocity-buffer gather on the linear HDR accumulation buffer. Per-pixel velocity (pixels per frame) is scaled by `shutter_angle_deg / 360.0` and gathered over the shutter interval `[phase_deg, phase_deg + shutter_angle_deg]` relative to frame center. Zero-velocity frames are bit-identical to the unblurred buffer.
- `Dof { focal_length_mm, sensor_width_mm, f_stop, max_coc_px, focus_distance: Option<f64> }` — depth-aware thin-lens gather on the linear HDR buffer (`focus_distance = None` uses deterministic center-window autofocus). Foreground-bleed aware: nearer out-of-focus pixels bleed softly across sharper background pixels using a separable foreground CoC reach map, avoiding hard cutouts.
- `Bloom { threshold, soft_knee, intensity, octaves }` — multi-octave linear-HDR optical bloom.
- `LensDistortion { k1, k2, cos4_vignette, fov_deg }` — opt-in physical Brown-Conrady radial lens distortion and natural `cos^4 theta` vignette evaluated on the linear-HDR accumulation buffer (post-op tag 20). For each destination pixel center offset `(dx, dy)` from the buffer center with `r_norm = clamp(|(dx, dy)| / half_diagonal, 0, 1)`, radial distortion resamples premultiplied linear RGBA at `center + (dx, dy) * (1 + k1 * r_norm^2 + k2 * r_norm^4)` with clamped bilinear filtering; natural vignette uses `theta = atan(r_norm * tan(fov_deg / 2))`, `cos4 = 1 / (1 + r_norm^2 * tan^2(fov_deg / 2))^2`, and multiplies premultiplied linear RGB by `1 + cos4_vignette * (cos4 - 1)` while preserving alpha. `k1`/`k2` are in `[-1, 1]`, `cos4_vignette` in `[0, 1]`, `fov_deg` in `(0, 180)`. Zero `k1`, `k2`, and `cos4_vignette` is a bit-identical identity. `.rir`: `postop lens_distortion <k1> <k2> <cos4_vignette> <fov_deg>`.
- `Exposure { ev }` — linear exposure multiplier `2^ev`.
- `ColorGrade { lift: [f64;3], gamma: [f64;3], gain: [f64;3], offset: [f64;3] }` — exact primary color wheels in linear light. Per channel: `v = max(0, x * (1 - lift) + lift)`, `v = v^(1 / gamma)` (gamma > 0), `out = v * gain + offset` (gain >= 0). Identity at `lift=0, gamma=1, gain=1, offset=0`.
- `Lut3D { lut_id, strength }` — linear-light `.cube` 3D LUT lookup from `ResourcePoolV2.luts` using deterministic trilinear interpolation, mixed with the input by `strength` in `[0, 1]`.
- `Curves { lut_id, luma }` — linear-light 1D baked RGB curves from `ResourcePoolV2.curves`; when `luma` is true the resulting Rec.709 linear luminance is mapped through the luma curve and RGB is scaled by `mapped_luma / luma` (or set to neutral `mapped_luma` when `luma <= 1e-12`).
- `ToneMap { mode }` — resolves the linear HDR buffer to display sRGB (`none`/`reinhard`/`aces_filmic`/`agx`).

Display-space deterministic ops added in this phase:

- `HdrBloom { threshold, intensity, radius }` — post-op tag 22, opt-in linear-HDR bloom that only fires strictly above an HDR threshold (`threshold > 1.0`). Bright pass keeps `rgb * ((max(r,g,b) - threshold) / max(r,g,b))` only where `max(r,g,b) > threshold` (SDR pixels at or below `1.0` contribute zero); a separable Gaussian blur (`sigma = radius / 2`, kernel half-width `ceil(3 * sigma)` clamped to 192, clamped edges, normalized weights) is added back as `rgb + bloom * intensity` on the linear-HDR accumulation buffer preserving alpha. `.rir`: `postop hdr_bloom <threshold> <intensity> <radius>`. CPU golden lives in `rastr_ir::post::apply_hdr_bloom_hdr`; WGSL mirrors it with `HDR_BLOOM_BRIGHT/BLUR/COMBINE` shaders (`MAE <= 1.0`).
- `CustomShader { shader_id, params: [[f64;4];4] }` — linear-HDR `stage: camera` user WGSL shader pass (see WGSL shader resources). Requires an active shutter accumulation; CPU-only execution fails with `BackendError::UnsupportedV2Op`. `.rir`: `postop custom_shader <shader_id> <16 f64 params>`.
- `FilmGrain { amount }` — stateless monochrome additive grain on straight RGB: `delta = (unit * 2 - 1) * amount` where `unit = mix32(...) & 0x00FFFFFF / 16777215` is a 32-bit integer avalanche hash of `(frame_seed, x, y)` and `frame_seed = low32(frame_index) ^ high32(frame_index) * 0x9e3779b9`. `amount` in `[0, 1]`; `0` is a bit-identical identity.
- `ChromaticAberration { strength }` — radial lateral chromatic aberration: for each pixel center offset `d` from the frame center, `shift = strength * clamp(|d| / half_diagonal, 0, 1)`, red is bilinearly resampled at `center + d * (1 + shift)` and blue at `center + d * (1 - shift)`, green and alpha come from the center pixel. `strength` in `[0, 1]`; `0` is a bit-identical identity.
- `TurbulentDisplace { seed, frequency, octaves, persistence, amplitude_px, speed }` — deterministic display-space procedural turbulent displacement (post-op tag 21). Two decorrelated integer-hash value-noise FBM fields produce `(dx, dy) = ((nx * 2 - 1), (ny * 2 - 1)) * amplitude_px`; field X is sampled at `(u, v + cycles)` and field Y at `(u + cycles, v)` where `u, v` are pixel-center UVs in `[0, 1]` and `cycles = frame_index * speed / (rate.num / rate.den)` (computed from the self-contained frame header; no float seconds are stored). The hash is `(mix32(mix32(mix32(x ^ 0x9e3779b9) ^ y) ^ seed) & 0x00FFFFFF) / 16777215` with seeds `seed_x = low32(seed) ^ (high32(seed) * 0x9e3779b9)` and `seed_y = mix32(seed_x ^ 0x68bc21eb)`; each field sums octaves with frequency `frequency * 2^i` and persistence weight `persistence^i`, normalized by the amplitude sum, and resamples the premultiplied RGBA source with clamped bilinear filtering. `frequency` in `(0, 1024]`, `octaves` in `[1, 8]`, `persistence` in `[0, 1]`, `amplitude_px >= 0`, `speed` finite; `amplitude_px == 0` is a bit-identical identity. `.rir`: `postop turbulent_displace <seed> <frequency> <octaves> <persistence> <amplitude_px> <speed>`.

Wave D VFX post-effect additions (display-space, all on premultiplied RGBA with straight-color math and clamped bilinear filtering; each mirrors a WGSL shader with CPU/GPU parity `MAE <= 1.0`):

- `ZoomBlur { center: [f64;2], strength, samples }` — post-op tag 23. Each pixel gathers `samples` premultiplied RGBA taps along the radial line to `center * (width, height)` at scales `1 + strength * (t - 0.5)` for `t = i / (samples - 1)`, `i in 0..samples`, and averages them. `center` finite in `[0, 1]^2`; `strength` in `[0, 2]`; `samples` in `[2, 64]`; `strength == 0` is a bit-identical identity. `.rir`: `postop zoom_blur <center_x> <center_y> <strength> <samples>`.
- `Swirl { center: [f64;2], radius, strength, angle_deg }` — post-op tag 24. For a pixel offset `(dx, dy)` from `center * (width, height)` with `r = |(dx, dy)| < radius`, `falloff = 1 - (r / radius)^2` and the sample offset is rotated by `angle_deg * strength * falloff` degrees (`cos/sin` deterministic helpers); resampled with clamped bilinear filtering. `radius >= 0`; `strength` in `[-4, 4]`; `angle_deg` in `[-360, 360]`; zero `radius`/`strength`/`angle_deg` is a bit-identical identity. `.rir`: `postop swirl <center_x> <center_y> <radius> <strength> <angle_deg>`.
- `CircularRipple { center, frequency, amplitude, phase, radius, falloff }` — post-op tag 25. For radius `r` in pixels from `center * (width, height)` with `0 < r <= radius`, `wave = sin(2*pi*frequency*(r/radius) + radians(phase))`, radial weight `1` for `r <= radius*(1-falloff)` and linear ramp to `0` at `radius`, and radial displacement `amplitude * weight * wave` (`scale = (r + offset) / r`); clamped bilinear resample. `frequency` in `(0, 1024]`; `amplitude >= 0`; `phase` finite; `radius >= 0`; `falloff` in `[0, 1]`; zero `amplitude`/`radius` is a bit-identical identity. `.rir`: `postop circular_ripple <center_x> <center_y> <frequency> <amplitude> <phase> <radius> <falloff>`.
- `EdgeGlow { color: [u8;3], threshold, intensity, radius }` — post-op tag 26. Normalized 3x3 Sobel gradient magnitude over straight-color Rec.709 luma divided by 4, edge mask `clamp((mag - threshold) / max(1 - threshold, 1e-6), 0, 1)`, separable Gaussian blur (`sigma = radius / 2`) when `radius > 0`, then overlay composite `rgb = src*(1-cov) + color*cov`, `alpha = src_a*(1-cov) + cov` with `cov = clamp(mask * intensity, 0, 1)`. `threshold` in `[0, 1]`; `intensity` in `[0, 16]`; `radius` in `[0, 64]`; `intensity == 0` is a bit-identical identity. `.rir`: `postop edge_glow <#rrggbb> <threshold> <intensity> <radius>`.
- `ReplaceColor { target_color: [u8;3], new_color: [u8;3], tolerance, softness }` — post-op tag 27. Straight-color RGB distance `d = sqrt(((r-tr)^2 + (g-tg)^2 + (b-tb)^2) / 3)`; blend weight `1` for `d <= tolerance`, linear fade to `0` at `d = tolerance + softness`, then straight color blends toward `new_color` re-premultiplied by alpha. `tolerance` and `softness` in `[0, 1]`; `tolerance == 0 && softness == 0` is a bit-identical identity. `.rir`: `postop replace_color <#rrggbb> <#rrggbb> <tolerance> <softness>`.
- `Pixelate { block_size }` — post-op tag 28. Each `block_size x block_size` block samples the pixel at its integer center `(bx + block_size / 2, by + block_size / 2)` clamped to the buffer and replicates it. `block_size` in `[1, 1024]`; `1` is a bit-identical identity. `.rir`: `postop pixelate <block_size>`.
- `SpectralMap { phase, spread, mix }` — post-op tag 29. Straight-color Rec.709 luma `L` maps to hue `h = fract(phase + L * spread)`; the pure spectral wheel RGB at `h` is scaled by `L` and blended `straight*(1-mix) + spectral*mix`. `phase` in `[0, 1]`; `spread` in `[0, 4]`; `mix` in `[0, 1]`; `mix == 0` is a bit-identical identity. `.rir`: `postop spectral_map <phase> <spread> <mix>`.
- `RadialRays { center, intensity, decay, samples, threshold }` — post-op tag 30. Each pixel gathers `samples` premultiplied taps along the line from the pixel to `center * (width, height)` (`t = i / (samples - 1)`); each tap's straight-color luma bright pass `clamp((luma - threshold) / max(1 - threshold, 1e-6), 0, 1)` scales premultiplied RGB/alpha with geometric weight `decay^i`; accumulated light is scaled by `intensity / sum(weights)` and added to the source (`alpha = a + added * (1 - a)`). `intensity` in `[0, 16]`; `decay` in `[0, 1]`; `samples` in `[2, 64]`; `threshold` in `[0, 1]`; `intensity == 0` is a bit-identical identity. `.rir`: `postop radial_rays <center_x> <center_y> <intensity> <decay> <samples> <threshold>`.

Wave A color additions:
- `Lut3D { lut_id, strength, interpolation }` — `interpolation` token `trilinear` (default) or `tetrahedral`, persisted as a trailing byte on post-op tag 13 and printed as `postop lut3d <lut_id> <strength> <trilinear|tetrahedral>`; CPU/WGSL tetrahedral selection uses the six face branches documented in `specs/wave-a/track2.md`.
- `HueCurves { lut_id }` — post-op tag 18, linear-HDR HSL hue rotation from the Hue-vs-Hue curve plus saturation scaling from the Hue-vs-Sat curve (pool `ResourcePoolV2.hue_curves`).
- `HslQualifier { hue_center_deg, hue_range_deg, sat_min, sat_max, luma_min, luma_max, softness, matte_mode }` — post-op tag 19, display-space chroma-key matte generator using `MatteMode` semantics (`alpha`, `alpha_inverted`, `luma`, `luma_inverted`).
- `SetWorkingSpace` opcode 0x12 with `WorkingSpace` `linear_rec709`/`acescg` gates the same GradingKind path as above; default `linear_rec709` emits no conversion ops so existing output remains bit-identical.

`ColorGrade`, `Lut3D`, and `Curves` are linear-HDR operations and require an active `BeginShutter` accumulation; using them on the display canvas fails loudly. In `.rir` text they disassemble to `postop color_grade <12 values>`, `postop lut3d <lut_id> <strength>`, and `postop curves <lut_id> <true|false>`.

Global YAML `post_effects` map `primary_grade` (aliases `primary_color_grade`, `lift_gamma_gain`, `color_wheels`; `color_grade` also maps here when any of `lift`/`gamma`/`gain`/`offset` is supplied as a color-wheel field) to `ColorGrade`, `lut3d` (aliases `cube_lut`, `lut`; `path` resolved against the scene base dir) to `Lut3D`, and `curves` (`rgb` and/or `luma` monotonic control points) to `Curves`. They are emitted in the linear-HDR chain before `ToneMap`; remaining display effects are emitted after `ToneMap` in declared order. When a scene has no physical camera optics but uses linear grading, the emitter wraps rendering in a single-sample shutter accumulation. `--plan` prints the exact linear math for each global post effect.

`.rseq` v2 containers serialize `ResourcePoolV2.luts` and `ResourcePoolV2.curves` (format version 3) as Zstd-compressed little-endian `f64` streams alongside the texture pool.

Headless color scopes are exposed via `rastr_backend::compute_scopes_rgba` / `compute_scopes_rgb` with deterministic JSON report (`luma` min/max/avg, per-channel min/max/avg, 256-bin RGB/luma histograms, 64-column luma waveform, 64-column RGB parade, and a 32×32 `(Cb, Cr)` vectorscope) and the CLI command `rastr scopes <input.ppm|png|rbc|rir|rseq> [--frame N] [--compact]`.

Display-space post operations (on the active display canvas) are:

- `Invert { amount }`
- `GaussianBlur { radius }`
- `Glow { threshold, softness, radius, intensity, tint: Option<[u8;3]> }`
- `HazeFlare { strength, reflection, tint_r, tint_g, tint_b, spillage, softness, reach, exposure, reflection_exposure }`
- `HueSaturation { hue, saturation, lightness }`
- `Sharpen { amount }`
- `UnsharpMask { amount, radius, threshold }`

The `.rir` v0.2 text token for each is `postop <name> <explicit fields>` (e.g. `postop film_grain 0.08`, `postop chromatic_aberration 0.02`, `postop lens_distortion 0.12 -0.03 0.55 42.0`, `postop turbulent_displace 20261227 3.5 4 0.5 12.0 0.75`, `postop custom_shader <shader_id> <16 f64 params>`), `begin_shutter <samples> <#rrggbb>`, and `end_shutter_sample`. `draw_quad3d` appends an explicit `depth_on` or `depth_off` token. `set_velocity <x0> <y0> ... <x3> <y3>` precedes a `draw_quad3d`; `postop velocity_motion_blur <shutter_angle_deg> <phase_deg>` encodes the velocity blur pass. `draw_custom3d <shader_id> <instances> <seed> <min x y z> <max x y z> <size_world> <speed> <16 params> <depth_on|depth_off>` encodes the scene_3d instanced pass. `draw_mesh3d_instanced <mesh_id> <instance_buffer_id> ...` encodes the instanced PBR mesh op, and `postop hdr_bloom <threshold> <intensity> <radius>` encodes the opt-in linear-HDR bloom pass (post-op tag 22).

### `.rseq` v2 GOP + delta encoding (format version 8)

Header after `frame_count` carries `gop_size: u32` (> 0) and `gop_count: u32`
(`ceil(frame_count / gop_size)`), followed by pools (textures, environments,
3D LUTs, curves, meshes with tangents, shaders), then a fixed-size frame table
(`kind u8`, `data_offset u64`, `raw_len u64`, `stored_len u64`; 25 bytes per
frame), a GOP table (`start_frame u64`, `frame_count u32`, `key_offset u64`,
`key_raw_len u64`, `key_stored_len u64`; 36 bytes per GOP), then contiguous
Zstd-compressed frame payloads and optional WAV audio.

Frames at `index % gop_size == 0` are full canonical `.rbc` v2 keyframes.
Intervening frames store a lossless op-level delta relative to their GOP
keyframe: `frame_index: u64`, `op_count: u32`, then per op a tag `0` (copy the
keyframe op at the same index) or `1` (full encoded op length + op bytes).
`decode_rseq_v2` decodes all frames with canonical parity; `decode_rseq_v2_frame`
seeks in O(1) via the GOP/frame tables and decodes only the target GOP keyframe
and its delta. `encode_rseq_v2_with_gop_size` exposes the checkpoint interval
(default 24; CLI `--gop-size`, `1` disables deltas).

## 4. Canonical `.rir` v0.2 Text Disassembly

The `.rir` v0.2 text format is a 1-to-1 human-readable disassembly of the binary `.rbc` v0.2 format. It is the strict projection of the IR with no implicit defaults, no floats, and every value explicit.

### Layout

```text
rastr-ir 2
frame <u64>
rate <num>/<den>
size <width>x<height>
clear #rrggbb
set_camera [pos_x pos_y pos_z] [target_x target_y target_z] [up_x up_y up_z] <fov_deg> <near> <far>
draw_quad3d <cx1> <cy1> <cz1> <cx2> <cy2> <cz2> <cx3> <cy3> <cz3> <cx4> <cy4> <cz4> <texture_id> <r> <g> <b> <a> <opacity> <blend_mode> <mask_id> <mask_mode>
push_target
pop_target
composite_target <source> <blend> <opacity> <matte>
fill_span <offset> <count> #rrggbb
blit_rect <x> <y> <w> <h> #rrggbb
```

### Rules

- Line 1 must be `rastr-ir 2` (format identifier and schema version).
- The next three lines must be `frame <u64>`, `rate <num>/<den>`, and `size <width>x<height>`, in that order, with no duplicates or omissions.
- Blank lines and `#`-prefixed comment lines are ignored. `#` inside an op line is a color token, never a comment.
- Each remaining non-empty line is exactly one operation.
- Colors use exact lowercase `#rrggbb`.
- `draw_quad3d` corners are decimal f64 values; `{:?}` formatting is used (Rust shortest-roundtrip).
- `set_camera` f64 values use `{:?}` formatting.
- `blend_mode` and `matte_mode` use the canonical token names shown below.
- The parser rejects unknown directives, extra/missing tokens, uppercase hex, sign prefixes, and invalid numbers with 1-based line numbers.

### Blend mode tokens (`.rir` text)

| Token       | Meaning                              |
|-------------|--------------------------------------|
| `src_over`  | Porter-Duff source-over (default)    |
| `multiply`  | Multiply blend mode                  |
| `screen`    | Screen blend mode                    |
| `overlay`   | Overlay blend mode                   |
| `src_in`    | Source-in                            |
| `src_out`   | Source-out                           |
| `dst_in`    | Destination-in                       |
| `difference`| Absolute difference `|src - dst|`     |
| `add`       | Additive blend `min(1, src + dst)`   |

### Matte mode tokens (`.rir` text)

| Token  | Meaning                |
|--------|------------------------|
| `alpha`| Alpha matte (source a) |
| `alpha_inverted` | One minus alpha matte |
| `luminance` | Luminance matte   |
| `luminance_inverted` | One minus luminance matte |

### Disassembly function

```
pub fn disasm_v2(program: &ProgramV2) -> String
```

Produces the canonical layout with a single trailing newline and no comments or blank lines. 1-to-1 round-trip with `asm_v2` (parse).

### Assembly function

```
pub fn asm_v2(text: &str) -> Result<ProgramV2, IrError>
```

Parses `.rir` v0.2 text into a validated `ProgramV2`. Errors include 1-based line number and actionable message. Rejects malformed f64, out-of-range u32, duplicate header directives, and unknown directives with precise line reporting.

## 5. Determinism & Parity Contract

### CPU golden reference

- The CPU backend executes `execute_frame_v2(&ProgramV2, &ResourcePoolV2)` and produces a `Vec<u8>` of RGBA8 bytes (width * height * 4) in row-major order.
- Every frame snapshot is **self-contained**: the same `ProgramV2` + `ResourcePoolV2` always yields identical output, regardless of frame order or prior frames.
- Integer frame indices + rational `fps`; no floating-point seconds stored at Layer 0.
- The exact pinhole projection is: given camera `(pos, target, up, focal)` with `focal = 1 / tan(fov_deg * pi / 360)`, a world point `P` in camera space `(x, y, z)` projects to NDC `(x * focal / z, y * focal / z)`, then to screen `((ndc_x + 1) * width / 2, (1 - ndc_y) * height / 2)`. This matches the existing `scene3d.rs` pinhole formula (`focal = cos_half / sin_half`).

### GPU executor (optional `wgpu`, default OFF)

- The optional GPU backend (`--features gpu`) takes the **exact same** `ProgramV2` + `ResourcePoolV2` and executes the instruction stream on `/dev/dri/renderD128` via `wgpu`.
- **Parity test**: render a representative suite of frames through both CPU and GPU executors and compute the mean absolute error (MAE) across all u8 channel samples. The MAE must be `<= 1.0` code value (`1/255` normalized). Deterministic rasterization edge tie-breaks may differ by more than one count on a small number of edge pixels, but the per-pass MAE bound is enforced for every test case.
- GPU test is gated behind `cfg(feature = "gpu")`; when the feature is off, no GPU test runs.
- The GPU executor **must not** introduce non-determinism (e.g., no shader constants that vary across runs). All shader math must be deterministic given the same inputs.

### Bounded MAE contract

- Mean absolute channel error between CPU and GPU output must be `<= 1.0` code value (on the 0..255 u8 scale).
- If a case exceeds this bound, the parity test fails and reports the MAE and maximum error.

## 6. Migration Path

### From v0.1 to v0.2

1. **Compiler unchanged**: `rastr-compiler` continues emitting v0.1 `.rbc` / `.rseq` as before. No v0.1 files are modified or invalidated.
2. **New emit mode**: When the compiler is invoked with `--emit v0.2` (or a future CLI flag), it processes the YAML scene and emits **IR v0.2 instructions** into `.rbc_v2` and `.rseq_v2` containers instead of rasterizing final pixels. The compiler still emits a plain-text `--plan` summary, but the plan now references IR v0.2 opcodes instead of v0.1 pixel ops.
3. **Backend addition**: `rastr-backend` is extended with `execute_frame_v2`; the existing `execute_frame` / `execute_rbc` remain for v0.1 compatibility.
4. **`.rseq` pool**: v0.2 `.rseq` containers are layered **above** the frozen `.rbc` bitcode, sharing the same `.rbc` payloads for deduplication. The chunk pool entries reference the same `.rbc` bytes; no duplicate raster data is stored.
5. **No breaking changes**: All existing v0.1 golden fixtures (`golden_frames.rs`, `tests/` PPM files) remain byte-identical. Integration tests must continue to pass unmodified. New `--emit v0.2` output is a separate pipeline branch.

### Opt-in gating

- v0.2 is **off** by default. The CLI default remains `rastr compile <scene.yaml> --output my.rbc` (v0.1).
- Enabling v0.2: `rastr compile <scene.yaml> --features v0.2 --output my.rbv2` (or future CLI). The `--features v0.2` flag gates the new opcode set and the CPU golden executor; GPU `--features gpu` is separate.
- During transition, the compiler may emit both v0.1 and v0.2 outputs side-by-side; the user chooses the path.

## 7. Host GPU Probe Findings (at HEAD `21afd37`)

- **Device**: `/dev/dri/renderD128` — Intel Alder Lake-UP3 GT2 Iris Xe, driver `i915`.
- **Vulkan/wgpu status**: `wgpu` is **not installed** in the current environment; the optional GPU backend requires `wgpu` 1.x with `i915` Vulkan/GFX backend. When `wgpu` is available, the GPU executor will target this specific hardware.
- **Driver notes**: The `i915` Vulkan driver supports the `VK_KHR_swapchain` and `VK_KHR_dedicated_allocation` extensions. No additional FFI or `unsafe` code is required beyond the `wgpu` crate, which is layered behind a Cargo feature gate.

---

### Appendix A: Canonical `.rir` blend and matte tokens

```
# Blend mode tokens (lowercase, one per line in .rir):
src_over
multiply
screen
overlay
src_in
src_out
dst_in

# Matte mode tokens (lowercase, one per line in .rir):
alpha
luminance
alpha_inverted
luminance_inverted
```