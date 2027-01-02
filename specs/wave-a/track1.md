# Track 1 integration contract — 3D PBR Animation & Lighting

This note is the exact integration contract for the Track 1 deliverables landed in:

- `crates/rastr-compiler/src/skeletal.rs`
- `crates/rastr-compiler/src/gltf.rs`
- `crates/rastr-compiler/src/scene3d.rs` (additive only; existing enums untouched)
- `crates/rastr-backend/src/pbr.rs`

No files outside Track 1 ownership were modified, so the IR (`v2.rs`), binary
codec, disassembler, CPU/GPU v0.2 executors, WGPU shaders, and emitter changes
below are **required follow-up integration** and are specified precisely.

---

## 1. APIs implemented in Track 1

### 1.1 `crates/rastr-compiler/src/skeletal.rs`

Pure safe deterministic math. No libm trig: angles use `crate::math::sin_cos_rad`
and square roots use `crate::math::sqrt_f64`.

- `pub fn frame_time_seconds(frame: u64, fps: Rational) -> Result<f64, String>`
  - Exactly `frame as f64 * fps.den as f64 / fps.num as f64`.
  - Errors when `num == 0`, `den == 0`, or result is non-finite.
- `pub fn quat_normalize(q: [f64; 4]) -> Option<[f64; 4]>`
  - Quaternion `[x, y, z, w]`; `None` on non-finite or `len^2 <= 1e-24`.
- `pub fn quat_slerp(a: [f64; 4], b: [f64; 4], t: f64) -> Result<[f64; 4], String>`
  - Normalizes inputs, chooses shortest path (`dot < 0` flips `b`), exact slerp
    with deterministic `acos`/`sin_cos_rad`; near-parallel fallback is
    normalized lerp; returns normalized quaternion; errors on non-finite `t`
    or degenerate inputs.
- `pub fn blend_skin_matrix(joints: [u32; 4], weights: [f64; 4], joint_matrices: &[[[f64; 4]; 4]]) -> Result<[[f64; 4]; 4], String>`
  - Validates every weight finite/`>= 0` and **every** joint slot index
    `< joint_matrices.len()`, requires weight sum `> 1e-12`, normalizes by sum,
    accumulates row-major 4x4 matrices in slot order `0..4`; errors on
    non-finite blend result.
- `pub fn lbs_position(position: [f64; 3], joints: [u32; 4], weights: [f64; 4], joint_matrices: &[[[f64; 4]; 4]]) -> Result<[f64; 3], String>`
- `pub fn lbs_normal(normal: [f64; 3], joints: [u32; 4], weights: [f64; 4], joint_matrices: &[[[f64; 4]; 4]]) -> Result<[f64; 3], String>`
  - Linear-blend skin matrix applied to position; normals use inverse-transpose
    of blended matrix upper-left 3x3, normalized; singular matrix errors.
- `pub fn apply_morph_weights(base: [f64; 3], deltas: &[[f64; 3]], weights: &[f64]) -> Result<[f64; 3], String>`
  - `base + sum_k(delta[k] * weight[k])`, deterministic left-to-right in target
    order; errors on count mismatch, non-finite weight, or non-finite output.

### 1.2 `crates/rastr-compiler/src/gltf.rs`

Preserved API:

- `pub fn parse_gltf(bytes: &[u8], base_dir: &Path) -> Result<GltfModel, String>`
- `GltfModel { pub mesh: Arc<ObjMesh>, pub material: GltfMaterial, /* private scene data */ }`
  - `mesh` remains the rest-pose base mesh built exactly as before (bit-for-bit
    for existing fixtures).
  - PBR material loading unchanged.

Added API:

- `GltfModel::evaluate_mesh(&self, frame: u64, fps: Rational) -> Result<ObjMesh, String>`
  - No animation/skin/morph → `Ok((*self.mesh).clone())` (bit-for-bit equal).
  - Otherwise evaluates at `frame_time_seconds(frame, fps)`.

glTF 2.0 semantics implemented:

- **Skins**: `skins[].joints` (validated node indices, non-empty),
  `inverseBindMatrices` (MAT4 FLOAT accessor, count must equal joints; absent →
  identity per joint), `node.skin` (requires `node.mesh`; every primitive of a
  skinned node must define `JOINTS_0`/`WEIGHTS_0`). Joint matrices are
  `joint_global * inverseBindMatrix`; skinned mesh node transform is ignored per
  glTF 2.0. Joint nodes must be reachable from scene roots.
- **Skin attributes**: `JOINTS_0` must be VEC4 `UNSIGNED_BYTE` (5121) or
  `UNSIGNED_SHORT` (5123), `normalized=false`. `WEIGHTS_0` must be VEC4:
  `FLOAT` (5126, `normalized=false`), or `UNSIGNED_BYTE`/`UNSIGNED_SHORT` with
  `normalized=true` (decoded `/255` and `/65535`). Counts must equal POSITION
  count; weights finite in `[0, 1]`; joint indices `< skin.joints.len()`;
  per-vertex weight sum `> 1e-12`. `JOINTS_0`/`WEIGHTS_0` without a skin and a
  skinned node without both attributes fail loudly.
- **Morph targets**: `primitive.targets[]` accepts `POSITION` and `NORMAL` VEC3
  FLOAT delta accessors only (counts match base POSITION; `NORMAL` target
  requires base `NORMAL`; any other target attribute, e.g. `TANGENT`, fails
  loudly). Weight precedence: animation weights channel → `node.weights` →
  `mesh.weights` → zeros. Lengths must equal the mesh target count; all
  primitives in a mesh must have equal target counts. Morph deltas apply before
  skinning/node transform; normals renormalized by final triangle pass.
- **Animations**: `animations[].channels` target `node` +
  `translation`/`rotation`/`scale`/`weights`; `samplers[].input` is SCALAR FLOAT
  seconds (non-negative, strictly increasing), outputs are VEC3/VEC4/SCALAR
  FLOAT matching key count (weights: `keys * morph_targets`). Interpolation:
  `LINEAR` (default) and `STEP` only; `CUBICSPLINE`/unknown fails loudly.
  Rotation `LINEAR` uses `skeletal::quat_slerp`; all other channels interpolate
  componentwise. Time before first/after last key clamps to the endpoint. A
  node with `matrix` cannot be targeted by TRS channels. Duplicate channel
  targets `(node, path)` across all animations fail loudly. Multiple animations
  are combined; ambiguous duplicates are rejected.
- **Accessor rejection**: unknown/signed component types in skin/animation
  accessors, `normalized` on FLOAT joints/weights/matrices, MAT4 used for
  non-inverse-bind data, wrong `type` (e.g. VEC3 weights) all return
  actionable `Err` strings. Existing geometry readers still require FLOAT
  non-normalized VEC2/VEC3.

### 1.3 `crates/rastr-compiler/src/scene3d.rs` (additive)

Constants:

- `DEFAULT_POINT_LIGHT_RANGE: f64 = 10.0`
- `DEFAULT_SPOT_LIGHT_RANGE: f64 = 10.0`
- `DEFAULT_SPOT_INNER_ANGLE_DEG: f64 = 20.0`
- `DEFAULT_SPOT_OUTER_ANGLE_DEG: f64 = 35.0`

Extended:

- `PointLightSpec` gains `#[serde(default)] pub range: Option<f64>`.
  `LightSpec::normalize` validates `Some(range)` is finite and `> 0`.
  `NormalizedLight::Point` shape is unchanged.

Added:

- `SpotLightSpec` (`#[serde(deny_unknown_fields)]`): required `pos`, `target`;
  optional `color` (default `#ffffff`), `intensity` (default 1.0), `range`
  (default 10.0), `inner_angle_deg` (default 20.0), `outer_angle_deg`
  (default 35.0).
- `SpotLightSpec::normalize(&self) -> Result<NormalizedSpotLight, CompileError>`
  - Validates finite pos/target, non-zero cone direction, color, finite
    `intensity >= 0`, finite `range > 0`, and
    `0 < inner_angle_deg <= outer_angle_deg <= 180`.
- `NormalizedSpotLight { pos, target, color: [f64;3], intensity, range, inner_angle_deg, outer_angle_deg }`
  with `pub fn pbr_params(&self) -> SpotLightPbrParams`.
- `PointLightPbrParams { pos, color, intensity, range }` and
  `SpotLightPbrParams { pos, target, color, intensity, range, inner_angle_deg, outer_angle_deg }`
  — exact field mirrors of backend `PointLightPbr`/`SpotLightPbr` (compiler
  cannot depend on backend).
- `PointLightSpec::pbr_params(&self) -> Result<PointLightPbrParams, CompileError>`
  (resolves omitted range to `DEFAULT_POINT_LIGHT_RANGE`).
- `SpotLightSpec::pbr_params(&self) -> Result<SpotLightPbrParams, CompileError>`.
- Free helpers `point_light_pbr_params(&PointLightSpec)` and
  `spot_light_pbr_params(&SpotLightSpec)`.

Note: `LightSpec`/`NormalizedLight` intentionally gain no `Spot` variant in
Track 1 to avoid breaking exhaustive matches in `lower.rs`, `emit_v2.rs`,
`scene3d.rs`, and `spec/validate.rs`. Integration step 5 below wires spot lights
into YAML and lowering.

### 1.4 `crates/rastr-backend/src/pbr.rs`

- `pub struct PointLightPbr { pos: [f64;3], color: [f64;3], intensity: f64, range: f64 }`
- `pub struct SpotLightPbr { pos: [f64;3], target: [f64;3], color: [f64;3], intensity: f64, range: f64, inner_angle_deg: f64, outer_angle_deg: f64 }`
- `pub fn point_light_attenuation(distance: f64, range: f64) -> f64`
  - Formula (deterministic exact op order, `MIN_POINT_LIGHT_DISTANCE_SQ = 1e-6`):
    ```
    if !finite(d) || d < 0 || !finite(range) || range <= 0 -> 0
    ratio = d / range; if ratio >= 1 -> 0
    ratio2 = ratio * ratio
    ratio4 = ratio2 * ratio2
    window = clamp(1 - ratio4, 0, 1)
    distance_sq = max(d * d, 1e-6)
    return (window * window) / distance_sq
    ```
- `pub fn spot_cone_falloff(cos_angle: f64, inner_deg: f64, outer_deg: f64) -> f64`
  - Returns `0` for non-finite inputs, `inner < 0`, `outer <= 0`, `outer > 180`,
    or `inner > outer`.
  - `cos_inner = cos_deg(inner_deg)`, `cos_outer = cos_deg(outer_deg)` (via
    `rastr_ir::post::sin_cos_deg`); if `|cos_inner - cos_outer| <= 1e-12`,
    hard cutoff `1 if cos_angle >= cos_outer else 0`.
  - Else `t = clamp((cos_angle - cos_outer) / (cos_inner - cos_outer), 0, 1)`;
    return `t * t * (3 - 2 * t)`.
- `pub fn shade_pbr_with_local_lights(world_pos, world_normal, camera_pos, material, lighting, shadow_factor, points: &[PointLightPbr], spots: &[SpotLightPbr]) -> [f64;3]`
- `pub fn shade_pbr_textured_with_local_lights(world_pos, world_normal, tangent_world, texcoord, camera_pos, material, lighting, pool, shadow_factor, points, spots) -> [f64;3]`
  - `tangent_world: Option<[f64;4]>`, `texcoord: Option<[f64;2]>`, `pool: &ResourcePoolV2`.
  - Existing `shade_pbr` / `shade_pbr_textured` now delegate to these with
    `&[]`, `&[]`; signatures/behavior unchanged.
  - `shade_pbr_resolved` order: emissive → directional (`shadow_factor` applies
    only here) → point lights in slice order → spot lights in slice order →
    HDR environment or studio-gradient IBL.
  - Local light contribution uses the identical `ggx_brdf` path:
    - point: `l = normalize(pos - world_pos)`, distance `d = |pos - world_pos|`,
      `attenuation = point_light_attenuation(d, range)`, skip if `d <= 0`,
      `attenuation <= 0`, or `N·L <= 0`.
    - spot: `spot_dir = normalize(target - pos)`, `cos_angle = dot(spot_dir, -l)`,
      `cone = spot_cone_falloff(cos_angle, inner, outer)`,
      `attenuation = point_light_attenuation(d, range) * cone`.
    - contribution `(diffuse + specular) * color * (N·L) * intensity * attenuation`.
- Velocity helpers:
  - `pub fn screen_velocity_px(camera_pos, right, true_up, forward, focal, aspect, width: usize, height: usize, world_prev, world_next) -> Option<[f64;2]>`
    - Pinhole projection identical to `CameraFrame`: `cam = [dot(rel,right),
      dot(rel,true_up), dot(rel,forward)]`; `None` if either endpoint has
      `cam_z <= 0`, non-finite projection, degenerate `focal/aspect/width/height`,
      or non-finite world point.
    - `ndc_x = (cam_x * focal / aspect) / cam_z`, `ndc_y = (cam_y * focal) / cam_z`;
      `screen = [(ndc_x*0.5+0.5)*width, (1-(ndc_y*0.5+0.5))*height]`;
      returns `screen(world_next) - screen(world_prev)` in pixels/frame.
  - `pub fn screen_velocities_px(..., world_prev: &[[f64;3]], world_next: &[[f64;3]]) -> Result<Vec<Option<[f64;2]>>, String>`
    - Per-vertex variant; errors when slice lengths differ; behind-camera
      vertices map to `None`.

---

## 2. IR additions (`crates/rastr-ir/src/v2.rs`)

Add:

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct PointLightV2 {
    pub pos: [f64; 3],
    pub color: [f64; 3], // linear RGB
    pub intensity: f64,
    pub range: f64,      // finite > 0
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpotLightV2 {
    pub pos: [f64; 3],
    pub target: [f64; 3],
    pub color: [f64; 3], // linear RGB
    pub intensity: f64,
    pub range: f64,              // finite > 0
    pub inner_angle_deg: f64,    // 0 < inner <= outer
    pub outer_angle_deg: f64,    // outer <= 180
}

pub const MAX_POINT_LIGHTS_V2: usize = 32;
pub const MAX_SPOT_LIGHTS_V2: usize = 32;

pub struct LightingV2 {
    pub directional: Option<DirectionalLightV2>,
    pub ambient: AmbientLightV2,
    pub environment: Option<EnvironmentRefV2>,
    pub shadow_map_size: u32,
    pub point_lights: Vec<PointLightV2>,
    pub spot_lights: Vec<SpotLightV2>,
}
```

Validation additions in `validate_lighting`:
- `point_lights.len() <= MAX_POINT_LIGHTS_V2`,
  `spot_lights.len() <= MAX_SPOT_LIGHTS_V2`.
- For each point: finite `pos`, finite `color` channels `>= 0`, finite
  `intensity >= 0`, finite `range > 0`.
- For each spot: same field checks plus finite `target`, `target != pos` (length
  squared `> 1e-12`), finite angles with
  `0 < inner_angle_deg <= outer_angle_deg <= 180`.
- Existing `LightingV2` literal sites/tests gain empty vectors (or sample
  local lights); `DrawCustom3D`/mesh reference validation unchanged.

---

## 3. Binary codec, registry, disasm/asm (`crates/rastr-ir/src/v2.rs`)

No new opcode tag is required. Extend existing payloads at their end and bump
`V2_FORMAT_VERSION` from `2` to `3` (decoder already rejects version mismatch
loudly, so stale binaries fail explicitly rather than misparse).

### 3.1 `SetLighting` (opcode `0x0E`)

Existing payload bytes are unchanged up to and including the environment
presence block. Append:

```
u32 point_count (little-endian)
point_count * { f64 pos.x, pos.y, pos.z, color.r, color.g, color.b, intensity, range }  // 64 bytes each
u32 spot_count (little-endian)
spot_count * { f64 pos.x, pos.y, pos.z, target.x, target.y, target.z,
                color.r, color.g, color.b, intensity, range,
                inner_angle_deg, outer_angle_deg }                                   // 112 bytes each
```

Decoder reads the two counts and entries, builds
`LightingV2 { point_lights, spot_lights, .. }`; truncation/overflow/count >
`MAX_*` must produce `IrError::InvalidOpV2` with field path messages matching
existing cursor conventions. Encoder writes using existing `write_u32`/
`write_f64` LE helpers.

### 3.2 `DrawMesh3D` (opcode `0x0F`)

Append after `material.normal_scale`:

```
u8 has_velocity (0 or 1)
if has_velocity == 1: f64 velocity.x, velocity.y   // pixels/frame
```

Decoder rejects presence bytes other than 0/1; validation requires finite
velocity when present.

### 3.3 Disasm (`to_text`/plan v2) and asm (`parse_op`)

`set_lighting` line keeps the existing 17 tokens and appends:

```
set_lighting <existing 16 args> <point_count> <points 8 tokens each> <spot_count> <spots 14 tokens each>
```

- point tokens: `pos.x pos.y pos.z r g b intensity range`
- spot tokens: `pos.x pos.y pos.z target.x target.y target.z r g b intensity range inner outer`
- Disasm prints `f64` with `{:?}` (matching current style); asm computes expected
  token count `17 + 1 + point_count*8 + 1 + spot_count*14` and errors on count
  mismatch, non-numeric tokens, or trailing tokens.

`draw_mesh3d` keeps existing 32 tokens and appends two velocity tokens:
`velocity none` or `velocity <dx> <dy>` (total 34 tokens). Asm parses either
form and rejects other tokens; disasm emits `velocity none` for `None`.

---

## 4. CPU/GPU executors (`v2.rs`, `v2_gpu.rs`, `v2_gpu_wgsl.rs`)

### 4.1 CPU executor (`crates/rastr-backend/src/v2.rs`)

- `rasterize_mesh_triangle` currently writes `canvas.velocity[index] = [0.0; 2]`
  for covered mesh pixels. Thread `draw.velocity` into `draw_mesh` /
  `rasterize_mesh_triangle`; write `draw.velocity.unwrap_or([0.0; 2])` instead.
- In `rasterize_mesh_triangle`, replace `pbr::shade_pbr_textured(...)` with:
  ```rust
  let point_lights: Vec<pbr::PointLightPbr> = lighting.point_lights.iter().map(...).collect();
  let spot_lights: Vec<pbr::SpotLightPbr> = lighting.spot_lights.iter().map(...).collect();
  pbr::shade_pbr_textured_with_local_lights(
      world, normal, tangent, uv, camera.pos, &draw.material, lighting, pool,
      shadow_factor, &point_lights, &spot_lights,
  )
  ```
  (Build the converted slices once per `rasterize_mesh_triangle` or per frame
  outside the pixel loop for performance; conversion is field-for-field.)
- `DrawCustom3D` shader uniform configured lighting may forward local lights
  via the same `LightingV2` in its uniform builder (optional; at minimum mirror
  point/spot loops in custom shader if local lighting is exposed there).
- Shadow map build remains directional-only.

### 4.2 GPU WGSL mirror (`crates/rastr-backend/src/v2_gpu_wgsl.rs`)

Extend `MeshUniforms` (all fields `vec4<f32>` for 16-byte WGSL alignment) after
`env_params`:

```wgsl
light_counts: vec4<f32>,                      // x = point count, y = spot count
point_lights: array<vec4<f32>, 64>,           // 2 vec4 per light, max 32:
                                              // [i*2]   = (pos.xyz, range)
                                              // [i*2+1] = (color.rgb, intensity)
spot_lights: array<vec4<f32>, 128>,           // 4 vec4 per light, max 32:
                                              // [i*4]   = (pos.xyz, range)
                                              // [i*4+1] = (target.xyz, inner_angle_deg)
                                              // [i*4+2] = (color.rgb, intensity)
                                              // [i*4+3] = (outer_angle_deg, 0, 0, 0)
```

WGSL helper mirrors (f32 versions of the CPU formulas; constants
`PBR_MIN_POINT_LIGHT_DISTANCE_SQ: f32 = 1.0e-6`):

```wgsl
fn pbr_point_attenuation(distance: f32, range: f32) -> f32 {
    if (distance < 0.0 || range <= 0.0) { return 0.0; }
    let ratio = distance / range;
    if (ratio >= 1.0) { return 0.0; }
    let ratio2 = ratio * ratio;
    let ratio4 = ratio2 * ratio2;
    let window = clamp(1.0 - ratio4, 0.0, 1.0);
    let d2 = max(distance * distance, 1.0e-6);
    return (window * window) / d2;
}

fn pbr_spot_falloff(cos_angle: f32, inner_deg: f32, outer_deg: f32) -> f32 {
    let cos_inner = cos(inner_deg * PBR_PI / 180.0);
    let cos_outer = cos(outer_deg * PBR_PI / 180.0);
    let span = cos_inner - cos_outer;
    if (abs(span) <= 1.0e-6) {
        return select(0.0, 1.0, cos_angle >= cos_outer);
    }
    let t = clamp((cos_angle - cos_outer) / span, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
```

In `fs_main`, after the directional light block and before the IBL block, loop
`for (var i = 0u; i < u32(u.light_counts.x); i = i + 1u)` and
`for (var i = 0u; i < u32(u.light_counts.y); i = i + 1u)`:
- reconstruct `to_light = pos - in.world`, `distance = length(to_light)`; skip
  if `distance <= 1.0e-6` or intensity/range `<= 0`;
- `l = to_light / distance`, `n_dot_l = dot(n, l)`; skip unless `> 0`;
- spot: `axis = target - pos`; skip if `dot(axis, axis) <= 1e-12`; normalize
  `spot_dir = axis / sqrt(len2)`; `cos_angle = dot(spot_dir, -l)`; multiply
  attenuation by `pbr_spot_falloff(cos_angle, inner, outer)`; skip if `<= 0`;
- reuse the exact directional GGX factor code (`D`, `G`, `F`, `kD`,
  `out_rgb[ch] += (diffuse + specular) * color[ch] * intensity * n_dot_l * attenuation`);
- shadow factor does **not** scale local lights.

Update GPU mesh velocity output in `fs_main`: `out.velocity = vec4<f32>(u.mesh_velocity.xy, 0.0, 1.0)`.
Add `mesh_velocity: vec4<f32>` to WGSL `MeshUniforms` and Rust
`MeshUniforms` (after `env_params`; struct remains `#[repr(C)]` of `[f32;4]`
fields, uniform byte order updated in `build_mesh_uniforms` and the
`.chain(...)` serialization in `v2_gpu.rs`). Set it from
`draw.velocity.unwrap_or([0.0, 0.0])` as `(dx, dy, 0, 0)`.

If per-vertex mesh velocities are later enabled, add a per-vertex `@location(5)
velocity: vec2<f32>` to `vs_mesh`, append two f32 to `GpuMeshVertex` /
`push_mesh_vertex_bytes`, extend the mesh vertex buffer layout stride by 8
bytes, interpolate `in.velocity` (perspective-correct if desired), and write it
to `out.velocity`; the CPU equivalent uses `screen_velocities_px` and
`DrawMesh3DV2.velocity` can remain the uniform fallback.

---

## 5. Emitter / frontend integration (`scene3d.rs`, `validate.rs`, `emit_v2.rs`, `plan_summary`)

1. **Spot lights into YAML** (deferred from Track 1 to keep existing enums
   untouched):
   - Add `LightSpec::Spot(SpotLightSpec)` and extend
     `LightSpec::deserialize` match `"spot"` (update expected types message).
   - Add `NormalizedLight::Spot(NormalizedSpotLight)` (or flat fields matching
     `NormalizedSpotLight`); `LightSpec::normalize` delegates to
     `SpotLightSpec::normalize`.
   - Update exhaustive matches:
     - `scene3d.rs::shade_pixel` (legacy v0.1 software renderer): spot light
       diffuse/specular using `spot_cone_falloff`/`point_light_attenuation`
       mirrors or explicit unsupported error (must match declared behavior).
     - `spec/validate.rs`: only Environment is special-cased; verify spot
       passes through `other => lights.push(other)`.
     - `lower.rs::plan_summary` lines:
       - point: `  light point pos [x, y, z] color [r, g, b] intensity i range r`
       - spot: `  light spot pos [x, y, z] target [x, y, z] color [r, g, b] intensity i range r inner_angle_deg a outer_angle_deg b`
     - `emit_v2.rs::emit_lighting` as below.
   - Because `NormalizedLight::Point` intentionally keeps its current shape in
     Track 1, wire point `range` by either:
     - **Recommended**: add `range: f64` to `NormalizedLight::Point` (resolved
       to `DEFAULT_POINT_LIGHT_RANGE` when spec `None`) and update the matches
       in `lower.rs` (use `..` or print range), `emit_v2.rs`, `scene3d.rs`,
       and `validate.rs`; or
     - derive parameters during YAML normalization via
       `PointLightSpec::pbr_params()` and carry them in a parallel normalized
       field. Do not silently drop a non-default range.
2. **Emitter lighting**: in `emit_v2.rs::emit_lighting`, remove the
   `NormalizedLight::Point` rejection; convert point colors with
   `srgb_rgb_to_linear` and push
   `PointLightV2 { pos, color: linear, intensity, range }`; push
   `SpotLightV2` for spot entries similarly; pass both vectors into
   `LightingV2`. Emit explicit error when point/spot counts exceed
   `MAX_POINT_LIGHTS_V2`/`MAX_SPOT_LIGHTS_V2`. At least one light condition
   (directional/ambient/environment) may include local lights too: allow a
   scene with only point/spot lights (or keep explicit error if intentionally
   unsupported; contract requires local lights add to directional+ambient/IBL
   and work with zero directional/ambient).
3. **glTF animated mesh evaluation in emitter**:
   - `crates/rastr-compiler/src/assets.rs` currently returns
     `Arc::clone(&gltf.mesh)` from `load_mesh`. Add an additive helper (for
     example `evaluate_gltf_mesh(assets, id, path, frame, fps)`) that loads or
     reuses the cached `GltfModel` and calls `model.evaluate_mesh(frame, fps)`,
     mapping `String` errors to `CompileError::InvalidShape`/`InvalidGeometry`.
   - `emit_v2.rs::intern_mesh3d(&mut self, id, path)` is called once per frame;
     change it to accept `frame: u64` and use the posed mesh for glTF paths
     (non-glTF `.obj` stays unchanged). Because `mesh_by_hash` is content
     addressed, each distinct posed frame automatically interns a distinct
     `MeshV2` slot and identical poses deduplicate.
   - For static/rest glTF without animation/skin/morph, `evaluate_mesh` returns
     the exact existing mesh, preserving all golden frame outputs.
4. **DrawMesh3D velocity emission**:
   - `build_mesh_draw(...)` gains `velocity: Option<[f64; 2]>`.
   - In the linear-HDR/velocity shutter path (and `needs_linear_path` path),
     when motion blur/velocity is enabled (`emit_velocity` or shutter
     velocity mode), evaluate the model/mesh at the next frame
     (`frame.saturating_add(1)` clamped to `scene.frames.saturating_sub(1)`),
     compute a stable world-space reference point (e.g. model origin or mesh
     centroid transformed by `draw.transform`), resolve camera basis
     `(right, true_up, forward, focal, aspect, width, height)` from the current
     `CameraV2`, and call
     `pbr::screen_velocity_px(camera_pos, right, true_up, forward, focal, aspect, width, height, world_prev, world_next)`.
     Pass the `Option` result to `build_mesh_draw`; when velocity is not
     requested, pass `None`.
   - Per-vertex velocities: evaluate posed mesh at current and next frame, call
     `pbr::screen_velocities_px` on matching world vertex arrays; store the
     resulting `Vec<Option<[f64;2]>>` in a content-addressed pool resource (to
     be added in a follow-up IR change) or restrict to per-object velocity
     until that resource exists. Never silently drop non-finite/behind-camera
     results; behind-camera vertices map to `None` and fall back to
     `[0, 0]` velocity only if the integration contract explicitly documents
     it.
5. **Plan accuracy** (AGENTS rule 6): `plan_summary` must print the point/spot
   range/cone fields and `draw_mesh3d` velocity token exactly as emitted by IR
   so `--plan` stays verifiable against lowered IR math.
6. **Schema/docs**: Track 4's scene schema declares lights
   `directional/point(range)/spot/ambient/environment`; align it with the
   scene3d field names/defaults above (`spot` optional defaults, point optional
   `range`). Document new IR fields in any library API docs after wiring.

---

## 6. Track 1 tests (already passing)

- `skeletal.rs`: frame time rational conversion; slerp midpoint/shortest-path/
  degenerate; LBS blend/sum normalization/joint errors/normals; morph delta
  blend/mismatch.
- `gltf.rs`: minimal in-memory JSON with skin + morph + animation evaluated
  deterministically at frames 0 and 12 (fps 12/1); normalized U8/U16 and FLOAT
  weights match; no-feature `evaluate_mesh` bit-identical to `model.mesh`;
  loud rejection of CUBICSPLINE, unnormalized integer weights, wrong weight
  type, normalized FLOAT weights, FLOAT JOINTS_0, VEC3 inverseBindMatrices, and
  unsupported morph TANGENT.
- `pbr.rs`: attenuation monotonic/window/edge cases; spot smoothstep
  monotonic/edges; point/spot brightness, direction, tint, range cutoff,
  distance falloff, empty-slice delegation equality, textured parity; velocity
  projection/aspect/behind-camera and per-vertex helper.
- `scene3d.rs`: point/spot spec normalization, defaults, strict unknown-field
  rejection, invalid range/angle/direction errors, PBR param mapping.
