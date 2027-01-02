# Track 1 brief — 3D PBR Animation & Lighting

Read /home/work/rastr/AGENTS.md FIRST. Zero unsafe, zero `.unwrap()` / `.expect()` / `TODO` / `todo!` / `unimplemented!` outside tests. Deterministic code, explicit errors, integer frame + rational fps at Layer 0.

## Strict file ownership (only edit these)
- `crates/rastr-compiler/src/skeletal.rs` (new; declared in lib.rs as `pub mod skeletal;`, currently stub)
- `crates/rastr-compiler/src/gltf.rs`
- `crates/rastr-compiler/src/scene3d.rs` — ONLY additive types/helpers. Do NOT add variants or fields to existing `LightSpec` / `NormalizedLight` enums, and do NOT break exhaustive matches in `lower.rs` / `emit_v2.rs` / `validate.rs`. Keep `cargo check -p rastr-compiler` passing.
- `crates/rastr-backend/src/pbr.rs`
- `specs/wave-a/track1.md` (integration contract note)

Do NOT edit v2.rs, emit_v2.rs, v2_gpu.rs, v2_gpu_wgsl.rs, lib.rs, Cargo.toml, or any other file. Other agents edit other files in parallel; if cargo fails due to unrelated files, wait/retry.

## Deliverables
1. glTF 2.0 skeletal skinning + morph targets:
   - Parse `skins` (`joints`, `inverseBindMatrices`), `node.skin`, primitive `JOINTS_0`/`WEIGHTS_0` (support FLOAT and normalized UNSIGNED_BYTE/UNSIGNED_SHORT weights; MAT4 accessors for inverseBindMatrices; VEC4 for joints/weights), animations (channels target node translation/rotation/scale and weights; LINEAR and STEP interpolation; reject unsupported interpolation/accessors loudly with actionable errors), morph targets (primitive.targets POSITION/NORMAL deltas, mesh.weights, node.weights, animation weights).
   - Add `GltfModel::evaluate_mesh(&self, frame: u64, fps: Rational) -> Result<ObjMesh, String>` returning the posed world-space mesh. If no animation/skin/morph, must equal existing `*model.mesh` bit-for-bit.
   - Preserve existing `parse_gltf` API, PBR material loading, and tests.
   - Reject invalid/unsupported accessor component/type combinations loudly.
   - `skeletal.rs`: pure math helpers (LBS, quaternion interpolation, morph weights, deterministic frame time = `frame * den / num`) with unit tests.
   - `gltf.rs` unit tests: minimal in-memory glTF JSON with skin + morph + animation; deterministic evaluation at frames 0/12; loud rejection of unsupported accessors.
2. Point and spot lights in `pbr.rs`:
   - `PointLightPbr { pos:[f64;3], color:[f64;3], intensity:f64, range:f64 }`
   - `SpotLightPbr { pos:[f64;3], target:[f64;3], color:[f64;3], intensity:f64, range:f64, inner_angle_deg:f64, outer_angle_deg:f64 }`
   - `pub fn point_light_attenuation(distance: f64, range: f64) -> f64` — inverse-square with smooth range window cutoff `clamp(1-(d/range)^4,0,1)^2`; deterministic.
   - `pub fn spot_cone_falloff(cos_angle: f64, inner_deg: f64, outer_deg: f64) -> f64` — smoothstep between `cos(outer)` and `cos(inner)`.
   - `pub fn shade_pbr_with_local_lights(world_pos, world_normal, camera_pos, material, lighting, shadow_factor, points: &[PointLightPbr], spots: &[SpotLightPbr]) -> [f64;3]`
   - `pub fn shade_pbr_textured_with_local_lights(world_pos, world_normal, tangent_world, texcoord, camera_pos, material, lighting, pool, shadow_factor, points, spots) -> [f64;3]`
   - Reuse exact GGX BRDF path; keep existing functions' signatures/behavior unchanged (delegating with empty slices); point/spot add to directional + ambient/IBL.
   - Unit tests: attenuation/falloff monotonicity; point/spot shading brightness/direction.
   - `scene3d.rs`: additive `SpotLightSpec` (Deserialize: pos, target, color, intensity, range, inner_angle_deg, outer_angle_deg), `SpotLightSpec::normalize() -> NormalizedSpotLight`, extend `PointLightSpec` with optional `range: Option<f64>`; provide helper to derive Pbr point/spot params from specs. Keep `NormalizedLight::Point` shape unchanged.
3. Per-object DrawMesh3D velocity helper in `pbr.rs`:
   - `pub fn screen_velocity_px(camera_pos, right, true_up, forward, focal, aspect, width, height, world_prev, world_next) -> Option<[f64;2]>` computing `screen(world_next) - screen(world_prev)` in pixels/frame; None if behind camera. Optionally per-vertex velocities from two world-point arrays.
4. `specs/wave-a/track1.md`: exact integration contract — new IR `LightingV2` fields + binary encoding, registry/codec/disasm changes in v2.rs, WGSL mirror formulas, `DrawMesh3D` velocity field + GPU vertex/FS changes, emitter changes, exact APIs implemented.
5. Run `cargo test -p rastr-compiler` and `cargo test -p rastr-backend` (or targeted tests). Report APIs + test results.
