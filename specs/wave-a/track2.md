# Track 2 — Color Pipeline Completion (Integration Contract)

Status: **math primitives implemented and unit-tested** in
`crates/rastr-ir/src/lut.rs` and `crates/rastr-ir/src/color.rs`.
IR v0.2 enum/binary/text/validation changes, CPU execution wiring, WGSL parity
shaders, and compiler emitter/YAML wiring described below are the **follow-up
integration** and are not yet implemented. This note is the contract for that
integration.

Zero `unsafe`, zero `.unwrap()` / `.expect()` / `TODO` / `todo!` /
`unimplemented!` outside tests. Deterministic `f64` math, explicit validation
errors.

---

## 1. Exact APIs implemented

### 1.1 `rastr_ir::lut`

```rust
pub enum LutInterpolation { Trilinear, Tetrahedral } // Debug, Clone, Copy, PartialEq, Eq, Hash
impl LutInterpolation {
    pub fn to_u8(self) -> u8;              // 0 = Trilinear, 1 = Tetrahedral
    pub fn from_u8(value: u8) -> Option<Self>;
    pub fn as_str(self) -> &'static str;   // "trilinear" | "tetrahedral"
    pub fn parse_token(token: &str) -> Option<Self>;
}
```

* `CubeLut::sample(&self, rgb: [f64; 3]) -> Result<[f64; 3], LutError>`
  — unchanged, still deterministic trilinear.
* `CubeLut::sample_with(&self, interpolation: LutInterpolation, rgb: [f64; 3]) -> Result<[f64; 3], LutError>`
  — `Trilinear` returns bit-identically what `sample` returns.
* `pub fn trilinear_sample(size, domain_min, domain_max, values, rgb) -> Result<[f64; 3], LutError>`
  — signature and bit-identical behavior preserved.
* `pub fn tetrahedral_sample(size, domain_min, domain_max, values, rgb) -> Result<[f64; 3], LutError>`
  — deterministic standard tetrahedral interpolation. Normalization/clamping
    is identical to `trilinear_sample` (normalize through `[domain_min,
    domain_max]`, clamp to `[0, 1]`, scale by `n - 1`; `lo = floor(coord)`,
    `hi = min(lo + 1, n - 1)`, `frac = coord - lo`). The exact branch order is
    the nested comparison below (ties resolve to the first matching branch;
    at a tie the intermediate corner weight is zero, so all branches agree):

    | branch condition | channel walk | corner path |
    |---|---|---|
    | `fr >= fg` and `fg >= fb` | r, g, b | `c000 -> c100 -> c110 -> c111` |
    | `fr >= fg` and `fg < fb` and `fr >= fb` | r, b, g | `c000 -> c100 -> c101 -> c111` |
    | `fr >= fg` and `fg < fb` and `fr < fb` | b, r, g | `c000 -> c001 -> c101 -> c111` |
    | `fr < fg` and `fb >= fg` | b, g, r | `c000 -> c001 -> c011 -> c111` |
    | `fr < fg` and `fb < fg` and `fb >= fr` | g, b, r | `c000 -> c010 -> c011 -> c111` |
    | `fr < fg` and `fb < fg` and `fb < fr` | g, r, b | `c000 -> c010 -> c110 -> c111` |

    Per channel the selected walk accumulates, in this exact order:

    ```
    out = c000 + (c1 - c000) * f1 + (c2 - c1) * f2 + (c111 - c2) * f3
    ```

    where `c1`/`c2` are the two intermediate corners and `f1 >= f2 >= f3` are
    the fractions in walk order. Validation errors (size, domain, entry count,
    non-finite input/domain) are the same `LutError`s as `trilinear_sample`.

* Hue-vs-Sat and Hue-vs-Hue parametric curves (monotone cubic Hermite
  Fritsch–Carlson spline, same strictness as `bake_monotone_curve`:
  `2..=64` points, finite, `x` strictly increasing in `[0, 1]`, size
  `2..=4096`):

  ```rust
  pub fn validate_hue_vs_sat_points(points: &[[f64; 2]]) -> Result<(), LutError>;
  pub fn validate_hue_vs_hue_points(points: &[[f64; 2]]) -> Result<(), LutError>;
  pub fn bake_hue_vs_sat(points: &[[f64; 2]], size: u32) -> Result<Vec<f64>, LutError>;
  pub fn bake_hue_vs_hue(points: &[[f64; 2]], size: u32) -> Result<Vec<f64>, LutError>;
  pub fn sample_curve_table(table: &[f64], input: f64) -> f64;
  ```

  * Hue-vs-Sat input is the hue fraction `[0, 1]`; output `y` is a saturation
    multiplier in `[0, 2]`. Identity curve: constant `1.0`.
  * Hue-vs-Hue input is the hue fraction `[0, 1]`; output `y` is a hue offset
    in turns in `[-1, 1]`. Identity curve: constant `0.0`.
  * Baked tables store `size` samples at `x = i / (size - 1)` and clamp every
    sample to the curve's `y` range (`[0, 2]` / `[-1, 1]`).
  * `sample_curve_table` linearly interpolates a baked table over `[0, 1]`
    with clamped edges (entry `i` is input `i / (table.len() - 1)`). It
    matches the WGSL `lookup_curve` arithmetic (`base = min(floor(pos), n-2)`,
    `frac = pos - base`, `a + (b - a) * frac`). A one-entry table returns that
    entry for every input; an empty table or `NaN` input returns `NaN`.

### 1.2 `rastr_ir::color`

```rust
pub enum WorkingSpace { LinearRec709, AcesCg } // Debug, Clone, Copy, PartialEq, Eq, Hash
impl WorkingSpace {
    pub fn as_str(self) -> &'static str;            // "linear_rec709" | "acescg"
    pub fn parse_token(token: &str) -> Option<Self>;
}

pub const LINEAR_REC709_TO_ACESCG: [[f64; 3]; 3];   // standard D65-adapted Rec.709 (sRGB primaries) -> ACEScg (AP1)
pub const ACESCG_TO_LINEAR_REC709: [[f64; 3]; 3];   // numerically exact inverse of the above

pub fn convert_rgb(rgb: [f64; 3], from: WorkingSpace, to: WorkingSpace) -> [f64; 3];
pub fn convert_buffer_hdr(buffer: &mut HdrBuffer, from: WorkingSpace, to: WorkingSpace);
```

* `convert_rgb` computes `M * rgb` (row-major dot products) for the requested
  direction; `from == to` returns the input bit-identically.
* `convert_buffer_hdr` converts the RGB channels of every pixel of an
  `HdrBuffer` in place. Because the conversion is linear, transforming
  premultiplied RGB directly equals converting straight color and
  re-premultiplying; alpha and depth are untouched; `from == to` is a no-op.
* The matrix rows sum to `1.0`, so linear Rec.709 white and ACEScg white map
  to each other. `M * M^-1` is the identity to `< 1e-15`.
* **Default working space remains `linear_rec709`.** `acescg` is strictly
  opt-in. **PQ and HLG are NOT implemented** and remain future work.

HSL qualifier / chroma key matte generator:

```rust
pub struct HslQualifier { // Debug, Clone, Copy, PartialEq
    pub hue_center_deg: f64, // [0, 360]
    pub hue_range_deg: f64,  // (0, 180]
    pub sat_min: f64,        // [0, 1]
    pub sat_max: f64,        // [0, 1], > sat_min
    pub luma_min: f64,       // [0, 1]
    pub luma_max: f64,       // [0, 1], > luma_min
    pub softness: f64,       // [0, 1]
}
impl HslQualifier {
    pub fn validate(&self) -> Result<(), String>;
}

pub fn hsl_qualifier_key(rgb_linear: [f64; 3], q: &HslQualifier) -> f64;

pub enum QualifierMatteMode { Alpha, AlphaInverted, Luma, LumaInverted } // Debug, Clone, Copy, PartialEq, Eq, Hash
impl QualifierMatteMode {
    pub fn as_str(self) -> &'static str; // "alpha" | "alpha_inverted" | "luma" | "luma_inverted"
    pub fn parse_token(token: &str) -> Option<Self>;
}

pub fn apply_qualifier_matte(
    mode: QualifierMatteMode,
    key: f64,
    luma: f64,
    alpha: f64,
) -> f64;
```

* `HslQualifier::validate` rejects non-finite fields, out-of-range bounds,
  `hue_range_deg` outside `(0, 180]`, `sat_min >= sat_max`, and
  `luma_min >= luma_max` with actionable messages. Callers validate once per
  effect, never per pixel.
* `hsl_qualifier_key` (precondition: `q.validate() == Ok(())`):
  * Non-finite input pixel → key `0.0`.
  * HSL from linear RGB: `max`, `min`, `delta = max - min`; if
    `delta <= 1e-12` → `hue = 0`, `sat = 0`; else
    `lightness = 0.5 * (max + min)`,
    `hue` from the standard sector formula (`max == r`: `60 * ((g - b) / delta)`,
    `max == g`: `60 * ((b - r) / delta + 2)`, else `60 * ((r - g) / delta + 4)`),
    normalized to `[0, 360)` with `rem_euclid(360)`;
    `sat = clamp(delta / (1 - |2 * lightness - 1|), 0, 1)` (denominator
    `<= 1e-12` → `1.0`).
  * Rec.709 luma: `0.2126 * r + 0.7152 * g + 0.0722 * b`.
  * Circular hue delta: `wrapped = (hue - hue_center_deg).rem_euclid(360)`;
    if `wrapped >= 180` then `delta = wrapped - 360` else `delta = wrapped`
    (range `[-180, 180)`).
  * Each criterion weight uses the shared soft-range helper:
    ```
    soft = clamp(softness, 0, 1)
    if hi <= lo: weight = 0
    if soft <= 0: weight = 1 if lo <= value <= hi else 0     // hard closed interval
    band = soft * 0.5 * (hi - lo)
    lower = smoothstep01(lo - band, lo + band, value)
    upper = 1 - smoothstep01(hi - band, hi + band, value)
    weight = lower * upper
    ```
    where `smoothstep01(e0, e1, v)` is `0` at/below `e0`, `1` at/above `e1`,
    Hermite `t*t*(3-2t)` with `t = clamp((v-e0)/(e1-e0), 0, 1)`, and a
    degenerate edge (`|e1-e0| <= 1e-15`) is a hard step at `e1`
    (identical to `post.rs::smoothstep01`). With `softness > 0` a value exactly
    on a bound gets weight `0.5`.
  * Hue weight: `soft_range_weight(delta, -hue_range_deg, hue_range_deg, softness)`.
    Saturation weight: `soft_range_weight(sat, sat_min, sat_max, softness)`.
    Luma weight: `soft_range_weight(luma, luma_min, luma_max, softness)`.
  * Key = `clamp(hue_weight * sat_weight * luma_weight, 0, 1)`.
* `apply_qualifier_matte` clamps `key`, `luma`, `alpha` to `[0, 1]` and returns
  `clamp(result, 0, 1)` with the four `MatteMode`-role formulas:
  * `Alpha` — `key * alpha`
  * `AlphaInverted` — `(1 - key) * alpha`
  * `Luma` — `key * luma * alpha`
  * `LumaInverted` — `(1 - key) * (1 - luma) * alpha`

### 1.3 Tests already present

`crates/rastr-ir/src/lut.rs` (`lut::tests`):
`lut_interpolation_tokens_and_bytes_round_trip`,
`identity_cube_is_exact_for_both_interpolations`,
`sample_with_trilinear_matches_legacy_sample_bit_identically`,
`nonlinear_lut_tetrahedral_is_deterministic_and_differs_from_trilinear`,
`tetrahedral_sample_preserves_validation_errors`,
`hue_vs_sat_and_hue_vs_hue_identity_semantics`,
`hue_curve_validation_rejects_bad_points_and_sizes`,
`hue_curves_bake_deterministically_and_sample_linearly`,
`sample_curve_table_clamps_edges_and_handles_degenerate_tables`.

`crates/rastr-ir/src/color.rs` (`color::tests`):
`working_space_tokens_round_trip`,
`working_space_matrices_are_inverse_and_preserve_white`,
`working_space_conversion_round_trips_and_is_identity_in_space`,
`convert_buffer_hdr_converts_rgb_and_preserves_alpha_and_depth`,
`qualifier_validation_accepts_valid_and_rejects_invalid_parameters`,
`qualifier_selects_by_hue_saturation_and_luma`,
`qualifier_softness_produces_smooth_partial_falloff`,
`qualifier_matte_modes_match_documented_formulas`.

---

## 2. IR v0.2 contract (`crates/rastr-ir/src/v2.rs`, `lib.rs` re-exports)

`lib.rs` should re-export the new public helpers as needed
(`LutInterpolation`, `tetrahedral_sample`, `validate_hue_vs_sat_points`,
`validate_hue_vs_hue_points`, `bake_hue_vs_sat`, `bake_hue_vs_hue`,
`sample_curve_table`, and the `color` items).

### 2.1 `PostOpV2` additions

1. **`Lut3D` interpolation field.** Change to:

   ```rust
   Lut3D {
       lut_id: u32,
       strength: f64,
       interpolation: LutInterpolation, // default: LutInterpolation::Trilinear
   }
   ```

   * Binary (tag `13`): existing `u32 lut_id`, `f64 strength`, then append one
     byte `interpolation.to_u8()` (`0` trilinear, `1` tetrahedral). Decoder
     rejects bytes `> 1` with `IrError::InvalidOpV2` mentioning
     `lut3d interpolation`.
   * Validation: existing `strength` finite/`[0, 1]` check unchanged.
   * Disasm text: `postop lut3d <lut_id> <strength> <trilinear|tetrahedral>`
     (5 tokens; parser requires exactly 5 and fails loudly on an unknown
     token via `LutInterpolation::parse_token`). No in-tree `.rir` golden
     contains `postop lut3d`, so the 4-token form is retired rather than
     defaulted.
   * `validate_with_pool` LUT reference check is unchanged.

2. **Hue curve post op.** Add a content-addressed hue curve resource so the
   baked tables stay in the pool instead of bloating `.rir` text:

   ```rust
   pub struct HueCurveLutV2 {
       pub id: u32,
       pub size: u32,              // 2..=4096, equals values.len()
       pub values: Vec<[f64; 2]>,  // [hue_vs_sat_multiplier, hue_vs_hue_offset_turns]
       pub sha256: [u8; 32],       // SHA-256 over size + table values
   }
   ```

   Add `pub hue_curves: Vec<HueCurveLutV2>` to `ResourcePoolV2` (with
   `hue_curve_lut(id)` accessor, slot/id validation, and canonical
   `values[i]` validation: finite,
   `values[i][0] in [0, 2]`, `values[i][1] in [-1, 1]`).

   ```rust
   PostOpV2::HueCurves { lut_id: u32 }
   ```

   * Binary tag `18`: `u32 lut_id`.
   * Disasm text: `postop hue_curves <lut_id>`.
   * `validate_with_pool`: missing pool slot fails loudly with
     `hue_curves references missing curve lut pool slot <id>`.
   * `post.rs` gets `apply_hue_curves_hdr(buffer: &mut HdrBuffer, curve:
     &HueCurveLutV2)` (linear-HDR stage, paired with `Curves`).

3. **HSL qualifier post op.**

   ```rust
   PostOpV2::HslQualifier {
       hue_center_deg: f64,
       hue_range_deg: f64,
       sat_min: f64,
       sat_max: f64,
       luma_min: f64,
       luma_max: f64,
       softness: f64,
       matte_mode: QualifierMatteMode,
   }
   ```

   * Binary tag `19`: seven `f64` fields in the struct order above, then one
     byte `matte_mode` tag (`0` alpha, `1` alpha_inverted, `2` luma,
     `3` luma_inverted); unknown bytes fail with `IrError::InvalidOpV2`.
     (`QualifierMatteMode` may gain `to_u8`/`from_u8` in `color.rs` with the
     same mapping if preferred.)
   * Disasm text:
     `postop hsl_qualifier <hue_center_deg> <hue_range_deg> <sat_min> <sat_max> <luma_min> <luma_max> <softness> <alpha|alpha_inverted|luma|luma_inverted>`.
   * Validation: run `HslQualifier::validate()`; map the error into
     `IrError::InvalidOpV2` with the message prefixed `hsl qualifier`.
   * Executor behavior (display canvas, in place, premultiplied RGBA): for
     each pixel compute `key = hsl_qualifier_key(straight_linear_rgb, &q)`
     and `luma` (Rec.709 luma of the same RGB), then set pixel alpha to
     `apply_qualifier_matte(mode, key, luma, alpha)` and premultiply RGB by
     the same ratio (or emit an `HslQualifier` matte stage before
     compositing). CPU golden and WGSL must share the exact formulas in
     §1.2.

4. **Working space op / scene field.**

   ```rust
   OpV2::SetWorkingSpace { space: WorkingSpace }
   ```

   * New opcode `pub const OPCODE_V2_SET_WORKING_SPACE: u8 = 0x11`.
   * Binary payload: one byte `space` tag (`0` = `linear_rec709`,
     `1` = `acescg`); unknown bytes fail with `IrError::InvalidOpV2`
     naming `working space`.
   * Disasm text: `working_space <linear_rec709|acescg>` (parsed with
     `WorkingSpace::parse_token`; unknown tokens fail loudly).
   * Semantics: declares the linear working space of the following
     linear-HDR grading chain. `LinearRec709` is the default and a bit-exact
     no-op; `AcesCg` converts the shutter accumulation buffer to ACEScg via
     `convert_buffer_hdr` / the WGSL matrix pass and (if a scene also
     requests display output back in Rec.709) converts back before tone
     mapping. Emitting the op for `LinearRec709` is optional; when omitted the
     default is `LinearRec709` (preserves existing `.rbc` bytes).
   * v0.2 validation: no numeric fields; reject duplicate declarations in one
     program only if the executor requires a single working space per frame,
     otherwise last-writer-wins must be documented. Recommended: reject
     duplicate `SetWorkingSpace` ops with `IrError::InvalidOpV2`.

### 2.2 Text / binary round-trip tests required by the integrator

* `postop lut3d` with both interpolation tokens binary/text round-trip and
  rejects unknown token/byte.
* `postop hue_curves` with a `HueCurveLutV2` resource round-trips binary and
  text, validates table bounds and SHA-256.
* `postop hsl_qualifier` with every `QualifierMatteMode` round-trips binary
  and text and rejects invalid bounds through `validate_post_op`.
* `working_space` op round-trips binary and text and rejects unknown
  token/byte.

---

## 3. WGSL mirror formulas (`crates/rastr-backend/src/v2_gpu_wgsl.rs`)

All WGSL work stays outside `unsafe` (wgpu only) and is verified against the
CPU golden with `MAE <= 1.0`.

### 3.1 Tetrahedral LUT (`LUT3D_HDR_SHADER`)

Carry the kernel in the unused fourth lane of the `lo` uniform
(`p.lo.w = 0.0` trilinear, `1.0` tetrahedral) so no new uniform is needed.
Keep the existing cell fetch (`lo_i`, `hi_i`, `frac`, `c000..c111`) and branch
exactly like the CPU contract:

```wgsl
var c1: vec3<f32>;
var c2: vec3<f32>;
var f1: f32;
var f2: f32;
var f3: f32;
if (frac.x >= frac.y) {
    if (frac.y >= frac.z) {
        c1 = c100; c2 = c110; f1 = frac.x; f2 = frac.y; f3 = frac.z;
    } else if (frac.x >= frac.z) {
        c1 = c100; c2 = c101; f1 = frac.x; f2 = frac.z; f3 = frac.y;
    } else {
        c1 = c001; c2 = c101; f1 = frac.z; f2 = frac.x; f3 = frac.y;
    }
} else if (frac.z >= frac.y) {
    c1 = c001; c2 = c011; f1 = frac.z; f2 = frac.y; f3 = frac.x;
} else if (frac.z >= frac.x) {
    c1 = c010; c2 = c011; f1 = frac.y; f2 = frac.z; f3 = frac.x;
} else {
    c1 = c010; c2 = c110; f1 = frac.y; f2 = frac.x; f3 = frac.z;
}
let mapped = c000 + (c1 - c000) * f1 + (c2 - c1) * f2 + (c111 - c2) * f3;
```

`p.lo.w <= 0.5` keeps the existing trilinear path bit-for-bit. Mix with
`strength` exactly as today (`px.rgb + (mapped - px.rgb) * strength`).

### 3.2 Hue curves (`HUE_CURVES_HDR_SHADER`)

Inputs: `t_hdr` linear-HDR texture, `t_sat` and `t_hue` 1-D lookup textures
baked at `CURVE_LUT_SIZE` (row 0, R channel). Per pixel:

```wgsl
fn hsl_hue_sat(c: vec3<f32>) -> vec2<f32> {
    let mx = max(c.x, max(c.y, c.z));
    let mn = min(c.x, min(c.y, c.z));
    let delta = mx - mn;
    if (delta <= 1.0e-12) { return vec2<f32>(0.0, 0.0); }
    let l = 0.5 * (mx + mn);
    var hue = 0.0;
    if (mx == c.x) { hue = 60.0 * ((c.y - c.z) / delta); }
    else if (mx == c.y) { hue = 60.0 * ((c.z - c.x) / delta + 2.0); }
    else { hue = 60.0 * ((c.x - c.y) / delta + 4.0); }
    hue = hue - 360.0 * floor(hue / 360.0);
    let denom = 1.0 - abs(2.0 * l - 1.0);
    let sat = select(clamp(delta / max(denom, 1.0e-12), 0.0, 1.0), 1.0, denom <= 1.0e-12);
    return vec2<f32>(hue, sat);
}

fn lookup_1d(tex: texture_2d<f32>, x: f32) -> f32 {
    let n = i32(textureDimensions(tex).x);
    let pos = clamp(x, 0.0, 1.0) * f32(n - 1);
    let base = min(i32(floor(pos)), n - 2);
    let frac = pos - f32(base);
    let a = textureLoad(tex, vec2<i32>(base, 0), 0).r;
    let b = textureLoad(tex, vec2<i32>(base + 1, 0), 0).r;
    return a + (b - a) * frac;
}
```

Per pixel, using straight linear RGB (divide by alpha, skip `alpha <= 0`):

1. `let hs = hsl_hue_sat(color); let h_frac = hs.x / 360.0;`
2. `let sat_mul = lookup_1d(t_sat, h_frac);`
3. `let hue_shift_deg = lookup_1d(t_hue, h_frac) * 360.0;`
4. Rotate with the existing `HUE_SAT_SHADER` 3x3 matrix at
   `hue_shift_deg` (the CPU side uses `post::sin_cos_deg` and the same
   coefficients in `apply_hue_saturation`):
   `m00 = 0.299 + 0.701*c + 0.168*s`, etc. (identical constants).
5. `luma = 0.2126*rot.r + 0.7152*rot.g + 0.0722*rot.b`;
   `out = clamp(luma + (rot - luma) * sat_mul, 0.0, 1.0)`.
6. Re-premultiply by `alpha`.

The CPU golden `apply_hue_curves_hdr` must use exactly this order (hue/sat
from the input pixel, rotate first, then scale saturation around the rotated
Rec.709 luma) and `sample_curve_table` for the linear table lookups.

### 3.3 HSL qualifier (`HSL_QUALIFIER_SHADER`)

Bind a uniform of `7 f64 -> 7 vec4<f32>` rows carrying the seven qualifier
fields plus matte-mode tag, and apply the §1.2 formulas verbatim in WGSL:

```wgsl
fn hsl_sat(c: vec3<f32>) -> vec2<f32> { /* same as §3.2 */ }
fn smooth01(e0: f32, e1: f32, v: f32) -> f32 {
    let d = e1 - e0;
    if (abs(d) <= 1.0e-6) { return select(0.0, 1.0, v >= e1); }
    let t = clamp((v - e0) / d, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn soft_range(v: f32, lo: f32, hi: f32, soft: f32) -> f32 {
    if (!(hi > lo)) { return 0.0; }
    if (soft <= 0.0) { return select(0.0, 1.0, v >= lo && v <= hi); }
    let band = clamp(soft, 0.0, 1.0) * 0.5 * (hi - lo);
    return smooth01(lo - band, lo + band, v) * (1.0 - smooth01(hi - band, hi + band, v));
}
```

Hue delta uses the same wrap (`wrapped = fract(...)`-free form:
`let w = (hue - center) - 360.0 * floor((hue - center) / 360.0);
let delta = select(w, w - 360.0, w >= 180.0);`). Key is
`soft_range(delta, -range, range, soft) * soft_range(sat, sat_min, sat_max, soft) * soft_range(luma, luma_min, luma_max, soft)` clamped
to `[0, 1]`. Alpha output follows `apply_qualifier_matte` per matte-mode tag.

### 3.4 Working space (`WORKING_SPACE_HDR_SHADER`)

Matrix upload as a uniform array of 3 `vec4<f32>` rows carrying the 3x3
matrix (w lane = 0). Per pixel:
`out.rgb = vec3(dot(m0, vec4(c, 0)), dot(m1, vec4(c, 0)), dot(m2, vec4(c, 0)));`
with `LINEAR_REC709_TO_ACESCG` or `ACESCG_TO_LINEAR_REC709` from
`rastr_ir::color` converted to `f32`; alpha unchanged. Same-space requests
must skip the pass entirely (bit-identical no-op).

---

## 4. CPU executor / post.rs wiring

* `post::apply_lut3d_hdr(buffer, lut, strength, interpolation)` (or a new
  function) selects `Lut3DV2::sample_with` instead of the hard-coded
  trilinear `sample`; `post::apply_display_post_op` must report
  `HueCurves`, `HslQualifier`, and `WorkingSpace`/`SetWorkingSpace` as
  linear-HDR/qualifier-stage operations (not silently ignored).
* `apply_hue_curves_hdr(buffer, curve)` implements the §3.2 order on
  `HdrBuffer`.
* The qualifier pass computes `hsl_qualifier_key` in the working space of
  the frame and writes the matte through `apply_qualifier_matte`.
* `SetWorkingSpace` executes `color::convert_buffer_hdr` on the active
  linear-HDR accumulation buffer.

---

## 5. Compiler emitter contract (`rastr-compiler`)

1. **`EffectSpec::Lut3D`** gains
   `interpolation: Option<String>` (or `LutInterpolation` parsed in
   `spec/validate.rs` with `LutInterpolation::parse_token`; unknown tokens
   fail loudly). Default `trilinear`. `emit_v2::map_global_post_effect`
   passes the parsed value into `PostOpV2::Lut3D { lut_id, strength,
   interpolation }`. `lower::post_effect_plan_lines` replaces its hard-coded
   `interpolation=trilinear` with the actual `interpolation` token so
   `--plan` matches the lowered IR kernel (AGENTS rule 6).
2. **`EffectSpec::Curves`** gains optional
   `hue_vs_sat: Vec<[f64; 2]>` and `hue_vs_hue: Vec<[f64; 2]>` (default
   empty = identity). `emit_v2` bakes each non-empty curve with
   `rastr_ir::bake_hue_vs_sat` / `bake_hue_vs_hue` at `CURVE_LUT_SIZE`,
   interns a content-addressed `HueCurveLutV2` (values `[sat_mul, hue_offset]`
   per sample), and emits `PostOpV2::HueCurves { lut_id }` after the RGB/Luma
   `PostOpV2::Curves` op. `post_effect_plan_lines` must print the baked
   curve points, identity semantics (`1.0` / `0.0`), and that sampling is
   linear over `CURVE_LUT_SIZE` samples.
3. **`EffectSpec::HslQualifier { hue_center_deg, hue_range_deg, sat_min,
   sat_max, luma_min, luma_max, softness, matte_mode }`** (YAML
   `type: hsl_qualifier`, `matte_mode` token parsed with
   `QualifierMatteMode::parse_token`, default `alpha`). Validate with
   `HslQualifier::validate` in `spec/validate.rs` so bad bounds fail at
   compile time, and emit `PostOpV2::HslQualifier`. `post_effect_plan_lines`
   prints the exact key formula and matte formula.
4. **Scene `working_space`**: add `#[serde(default)] pub working_space:
   Option<String>` to `SceneSpec` / `NormalizedScene`, parsed with
   `WorkingSpace::parse_token` (unknown tokens fail loudly). When
   `Some(AcesCg)`, `emit_v2` emits `OpV2::SetWorkingSpace { space:
   WorkingSpace::AcesCg }` at the start of the linear-HDR grading stage and
   converts back to `LinearRec709` before `ToneMap`/display encoding unless
   the scene explicitly requests `acescg` display output (not part of this
   track). `None` or `linear_rec709` emits nothing (bit-identical to today).
5. **`--plan`**: every new effect line states the actual lowered math (kernel
   token, curve points + bake size + identity values, qualifier bounds +
   softness formula + matte formula, working-space token + matrix source) per
   AGENTS rule 6.

---

## 6. Non-goals / future work

* **PQ and HLG display transfer functions are NOT implemented.** Only the
  existing sRGB/Rec.709 display encoding paths exist. PQ/HLG remain future
  work (display encoding stage, not working space).
* No new `unsafe`, no glue scripts, no hidden mutable state.
