# Track 2 brief — Color Pipeline Completion

Read /home/work/rastr/AGENTS.md FIRST. Zero unsafe, zero `.unwrap()` / `.expect()` / `TODO` / `todo!` / `unimplemented!` outside tests. Deterministic f64 math, explicit validation errors.

## Strict file ownership (only edit)
- `crates/rastr-ir/src/lut.rs`
- `crates/rastr-ir/src/color.rs` (new; declared in lib.rs as `pub mod color;`, currently stub)
- `specs/roadmap-ae-resolve.md` (update Phase 2 status accurately)
- `specs/wave-a/track2.md` (integration contract note)

Do NOT edit lib.rs, v2.rs, post.rs, v2_gpu*, emit_v2.rs, Cargo.toml or any other file.

## Deliverables
1. `lut.rs`:
   - Add `pub enum LutInterpolation { Trilinear, Tetrahedral }` with token `trilinear`/`tetrahedral`, `to_u8`/`from_u8` (optional), `as_str`/`parse_token`. Keep existing `trilinear_sample` and `CubeLut::sample` bit-identical/default trilinear.
   - Add `pub fn tetrahedral_sample(size, domain_min, domain_max, values, rgb) -> Result<[f64;3], LutError>` — deterministic standard tetrahedral interpolation (clamped cube coords, face selection by frac ordering; document exact operation order to mirror in WGSL).
   - Add `CubeLut::sample_with(interpolation, rgb)`.
   - Tests: identity cube exact for both; nonlinear LUT deterministic & tetrahedral differs from trilinear; validation errors preserved.
2. Hue-vs-Sat and Hue-vs-Hue parametric curves matching existing curve validation/baking strictness (2..=64 points, finite, x strictly increasing in [0,1], monotone cubic Hermite Fritsch-Carlson spline):
   - Semantics: Hue-vs-Sat maps input hue fraction [0,1] -> saturation multiplier y in [0, 2] (identity constant 1.0). Hue-vs-Hue maps input hue fraction [0,1] -> hue offset in turns y in [-1, 1] (identity constant 0.0).
   - Add `validate_hue_vs_sat_points`, `validate_hue_vs_hue_points`, `bake_hue_vs_sat(points, size) -> Result<Vec<f64>, LutError>`, `bake_hue_vs_hue(points, size) -> Result<Vec<f64>, LutError>`, and deterministic linear LUT sampling helper `sample_curve_table(table: &[f64], input: f64) -> f64` (clamped edges).
   - Tests: determinism, bad points rejected, identity semantics.
3. `color.rs`:
   - `pub enum WorkingSpace { LinearRec709, AcesCg }` with token parse (`linear_rec709`, `acescg`) and exact 3x3 matrices Rec.709 linear <-> ACEScg (standard D65 linear Rec.709 to ACEScg matrix and inverse as const f64 matrices). Functions `convert_rgb(rgb, from, to)`, `convert_buffer_hdr`.
   - HSL qualifier chroma-key matte generator: `pub struct HslQualifier { hue_center_deg, hue_range_deg, sat_min, sat_max, luma_min, luma_max, softness }` with `validate() -> Result<(), String>` (strict bounds/finite); deterministic `hsl_qualifier_key(rgb_linear: [f64;3], q: &HslQualifier) -> f64` computing HSL hue/sat + Rec.709 luma with smooth soft-edge falloff (`softness` in [0,1]); `pub enum QualifierMatteMode { Alpha, AlphaInverted, Luma, LumaInverted }` and `apply_qualifier_matte(mode, key, luma, alpha) -> f64` integrating with existing 4 MatteModes semantics (Alpha=key*alpha, AlphaInverted=(1-key)*alpha, Luma=key*luma*alpha, LumaInverted=(1-key)*(1-luma)*alpha). Document clearly.
   - Tests: working-space matrix identities/round-trip; qualifier hue/sat selection and invalid params; matte modes.
4. Update `specs/roadmap-ae-resolve.md` Phase 2 accurately: mark tetrahedral LUT, hue-vs-sat/hue-vs-hue curves, HSL qualifier completed; working_space opt-in linear_rec709/acescg completed with note default stays linear_rec709; explicitly state PQ/HLG are NOT implemented and remain future work.
5. `specs/wave-a/track2.md`: integration contract — IR `PostOpV2` enum additions (Lut3D interpolation field, hue curve post op, HslQualifier post op, working_space op/scene field), binary tags, disasm tokens, WGSL mirror formulas, emitter changes, exact APIs implemented.
6. Run `cargo test -p rastr-ir` and report.
