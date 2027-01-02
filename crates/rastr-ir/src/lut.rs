//! Pure safe Rust `.cube` 3D LUT parsing, deterministic trilinear lookup, and
//! monotonic cubic curve baking.
//!
//! All math is deterministic IEEE-754 `f64` with a fixed operation order that
//! is mirrored exactly by the WGSL executor.

use thiserror::Error;

/// Minimum supported `.cube` 3D LUT edge size.
pub const MIN_LUT3D_SIZE: u32 = 2;
/// Maximum supported `.cube` 3D LUT edge size (bounded to keep GPU 3D
/// textures and pool validation memory-bounded).
pub const MAX_LUT3D_SIZE: u32 = 65;
/// Number of samples baked into every deterministic 1D curve lookup table.
pub const CURVE_LUT_SIZE: u32 = 1024;
/// Maximum supported curve control point count.
pub const MAX_CURVE_POINTS: usize = 64;

/// An actionable `.cube` parse or validation error.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct LutError {
    /// Human-readable, actionable diagnostic.
    pub message: String,
}

impl LutError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// 3D LUT interpolation kernel selection.
///
/// `Trilinear` is the default and keeps the original `.cube` lookup behavior
/// bit-identical; `Tetrahedral` selects the deterministic simplex kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LutInterpolation {
    /// Separable trilinear interpolation (the default kernel).
    Trilinear,
    /// Standard tetrahedral (simplex) interpolation.
    Tetrahedral,
}

impl LutInterpolation {
    /// Encodes the interpolation as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Trilinear => 0,
            Self::Tetrahedral => 1,
        }
    }

    /// Decodes a canonical byte value into an interpolation kernel.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Trilinear),
            1 => Some(Self::Tetrahedral),
            _ => None,
        }
    }

    /// Returns the canonical `.rir`/YAML token for this interpolation.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Trilinear => "trilinear",
            Self::Tetrahedral => "tetrahedral",
        }
    }

    /// Parses a canonical token into an interpolation kernel.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "trilinear" => Some(Self::Trilinear),
            "tetrahedral" => Some(Self::Tetrahedral),
            _ => None,
        }
    }
}

/// Parsed `.cube` 3D LUT data in canonical red-fastest order.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeLut {
    /// Optional `TITLE` metadata string.
    pub title: Option<String>,
    /// Cube edge size `N`; data contains `N * N * N` triples.
    pub size: u32,
    /// Input domain minimum per RGB channel.
    pub domain_min: [f64; 3],
    /// Input domain maximum per RGB channel.
    pub domain_max: [f64; 3],
    /// Output RGB triples ordered with red varying fastest, then green, then
    /// blue (`index = r + N * (g + N * b)`).
    pub values: Vec<[f64; 3]>,
}

impl CubeLut {
    /// Validates this LUT's bounds and entry count.
    pub fn validate(&self) -> Result<(), LutError> {
        validate_lut3d(self.size, self.domain_min, self.domain_max, &self.values)
    }

    /// Samples the LUT with deterministic trilinear interpolation.
    pub fn sample(&self, rgb: [f64; 3]) -> Result<[f64; 3], LutError> {
        trilinear_sample(
            self.size,
            self.domain_min,
            self.domain_max,
            &self.values,
            rgb,
        )
    }

    /// Samples the LUT with the selected deterministic interpolation kernel.
    pub fn sample_with(
        &self,
        interpolation: LutInterpolation,
        rgb: [f64; 3],
    ) -> Result<[f64; 3], LutError> {
        match interpolation {
            LutInterpolation::Trilinear => self.sample(rgb),
            LutInterpolation::Tetrahedral => tetrahedral_sample(
                self.size,
                self.domain_min,
                self.domain_max,
                &self.values,
                rgb,
            ),
        }
    }
}

/// Parses a `.cube` 3D LUT with strict validation.
///
/// Supported directives: optional `TITLE "..."`, required `LUT_3D_SIZE <N>`
/// (`2..=65`), optional `DOMAIN_MIN r g b` (default `0 0 0`), optional
/// `DOMAIN_MAX r g b` (default `1 1 1`), blank lines, and `#` comments.
/// Unknown directives, duplicate or missing size directives, 1D LUTs,
/// non-finite numbers, inverted domains, and wrong entry counts fail loudly.
pub fn parse_cube(text: &str) -> Result<CubeLut, LutError> {
    let mut title: Option<String> = None;
    let mut size: Option<u32> = None;
    let mut domain_min = [0.0_f64; 3];
    let mut domain_max = [1.0_f64; 3];
    let mut seen_domain_min = false;
    let mut seen_domain_max = false;
    let mut values: Vec<[f64; 3]> = Vec::new();
    let mut in_data = false;

    for (index, raw_line) in text.lines().enumerate() {
        let line_number = index + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let without_comment = match trimmed.split_once('#') {
            Some((before, _)) => before.trim(),
            None => trimmed,
        };
        if without_comment.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = without_comment.split_whitespace().collect();
        let keyword = tokens[0];
        match keyword {
            "TITLE" => {
                if in_data {
                    return Err(LutError::new(format!(
                        "line {line_number}: TITLE must appear before LUT data"
                    )));
                }
                if title.is_some() {
                    return Err(LutError::new(format!(
                        "line {line_number}: duplicate TITLE directive"
                    )));
                }
                let rest = without_comment
                    .strip_prefix("TITLE")
                    .map(str::trim)
                    .unwrap_or_default();
                title = Some(strip_title_quotes(rest, line_number)?);
            }
            "LUT_3D_SIZE" => {
                if in_data {
                    return Err(LutError::new(format!(
                        "line {line_number}: LUT_3D_SIZE must appear before LUT data"
                    )));
                }
                if size.is_some() {
                    return Err(LutError::new(format!(
                        "line {line_number}: duplicate LUT_3D_SIZE directive"
                    )));
                }
                if tokens.len() != 2 {
                    return Err(LutError::new(format!(
                        "line {line_number}: LUT_3D_SIZE expects exactly one integer, found `{without_comment}`"
                    )));
                }
                let parsed = tokens[1].parse::<i64>().map_err(|_| {
                    LutError::new(format!(
                        "line {line_number}: LUT_3D_SIZE `{}` is not an integer",
                        tokens[1]
                    ))
                })?;
                let n = u32::try_from(parsed).map_err(|_| {
                    LutError::new(format!(
                        "line {line_number}: LUT_3D_SIZE {parsed} must be within {MIN_LUT3D_SIZE}..={MAX_LUT3D_SIZE}"
                    ))
                })?;
                if !(MIN_LUT3D_SIZE..=MAX_LUT3D_SIZE).contains(&n) {
                    return Err(LutError::new(format!(
                        "line {line_number}: LUT_3D_SIZE {n} must be within {MIN_LUT3D_SIZE}..={MAX_LUT3D_SIZE}"
                    )));
                }
                size = Some(n);
            }
            "LUT_1D_SIZE" => {
                return Err(LutError::new(format!(
                    "line {line_number}: LUT_1D_SIZE is not supported; only 3D .cube LUTs (LUT_3D_SIZE) are supported"
                )));
            }
            "DOMAIN_MIN" | "DOMAIN_MAX" => {
                if in_data {
                    return Err(LutError::new(format!(
                        "line {line_number}: {keyword} must appear before LUT data"
                    )));
                }
                if keyword == "DOMAIN_MIN" && seen_domain_min {
                    return Err(LutError::new(format!(
                        "line {line_number}: duplicate DOMAIN_MIN directive"
                    )));
                }
                if keyword == "DOMAIN_MAX" && seen_domain_max {
                    return Err(LutError::new(format!(
                        "line {line_number}: duplicate DOMAIN_MAX directive"
                    )));
                }
                if tokens.len() != 4 {
                    return Err(LutError::new(format!(
                        "line {line_number}: {keyword} expects exactly 3 floats, found `{without_comment}`"
                    )));
                }
                let mut parsed = [0.0_f64; 3];
                for (channel, token) in tokens[1..].iter().enumerate() {
                    let value = token.parse::<f64>().map_err(|_| {
                        LutError::new(format!(
                            "line {line_number}: {keyword} component {} `{token}` is not a number",
                            channel
                        ))
                    })?;
                    if !value.is_finite() {
                        return Err(LutError::new(format!(
                            "line {line_number}: {keyword} component {channel} must be finite, found {value}"
                        )));
                    }
                    parsed[channel] = value;
                }
                if keyword == "DOMAIN_MIN" {
                    domain_min = parsed;
                    seen_domain_min = true;
                } else {
                    domain_max = parsed;
                    seen_domain_max = true;
                }
            }
            _ => {
                let Some(n) = size else {
                    return Err(LutError::new(format!(
                        "line {line_number}: unexpected token `{keyword}` before LUT_3D_SIZE"
                    )));
                };
                if tokens.len() != 3 {
                    return Err(LutError::new(format!(
                        "line {line_number}: unknown directive or malformed LUT data `{without_comment}` (expected `r g b` or a supported directive)"
                    )));
                }
                let mut entry = [0.0_f64; 3];
                for (channel, token) in tokens.iter().enumerate() {
                    let value = token.parse::<f64>().map_err(|_| {
                        LutError::new(format!(
                            "line {line_number}: LUT data component {channel} `{token}` is not a number"
                        ))
                    })?;
                    if !value.is_finite() {
                        return Err(LutError::new(format!(
                            "line {line_number}: LUT data component {channel} must be finite, found {value}"
                        )));
                    }
                    entry[channel] = value;
                }
                let expected = usize::try_from(n)
                    .ok()
                    .and_then(|n| n.checked_mul(n))
                    .and_then(|n| n.checked_mul(n))
                    .ok_or_else(|| {
                        LutError::new("LUT_3D_SIZE entry count overflows usize".to_string())
                    })?;
                if values.len() >= expected {
                    return Err(LutError::new(format!(
                        "line {line_number}: too many LUT entries for LUT_3D_SIZE {n} (expected {expected})"
                    )));
                }
                values.push(entry);
                in_data = true;
            }
        }
    }

    let Some(size) = size else {
        return Err(LutError::new(
            "missing required LUT_3D_SIZE directive".to_string(),
        ));
    };
    validate_lut3d(size, domain_min, domain_max, &values)?;
    Ok(CubeLut {
        title,
        size,
        domain_min,
        domain_max,
        values,
    })
}

fn strip_title_quotes(rest: &str, line_number: usize) -> Result<String, LutError> {
    if rest.len() < 2 || !rest.starts_with('"') || !rest.ends_with('"') {
        return Err(LutError::new(format!(
            "line {line_number}: TITLE must be a double-quoted string"
        )));
    }
    Ok(rest[1..rest.len() - 1].to_string())
}

/// Validates `.cube` 3D LUT invariants.
pub fn validate_lut3d(
    size: u32,
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    values: &[[f64; 3]],
) -> Result<(), LutError> {
    if !(MIN_LUT3D_SIZE..=MAX_LUT3D_SIZE).contains(&size) {
        return Err(LutError::new(format!(
            "LUT_3D_SIZE {size} must be within {MIN_LUT3D_SIZE}..={MAX_LUT3D_SIZE}"
        )));
    }
    for channel in 0..3 {
        if !domain_min[channel].is_finite() || !domain_max[channel].is_finite() {
            return Err(LutError::new(format!(
                "domain channel {channel} must be finite, found min={} max={}",
                domain_min[channel], domain_max[channel]
            )));
        }
        if domain_max[channel] <= domain_min[channel] {
            return Err(LutError::new(format!(
                "domain channel {channel} must satisfy max > min, found min={} max={}",
                domain_min[channel], domain_max[channel]
            )));
        }
    }
    let expected = lut_entry_count(size)?;
    if values.len() != expected {
        return Err(LutError::new(format!(
            "LUT size {size} requires {expected} entries, found {}",
            values.len()
        )));
    }
    for (index, entry) in values.iter().enumerate() {
        if entry.iter().any(|value| !value.is_finite()) {
            return Err(LutError::new(format!(
                "LUT entry {index} contains a non-finite value"
            )));
        }
    }
    Ok(())
}

fn lut_entry_count(size: u32) -> Result<usize, LutError> {
    let n = usize::try_from(size)
        .map_err(|_| LutError::new("LUT_3D_SIZE does not fit usize".to_string()))?;
    n.checked_mul(n)
        .and_then(|square| square.checked_mul(n))
        .ok_or_else(|| LutError::new("LUT_3D_SIZE entry count overflows usize".to_string()))
}

fn lut_index(size: usize, r: usize, g: usize, b: usize) -> usize {
    r + size * (g + size * b)
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Clamped cube cell coordinates shared by all 3D LUT interpolation kernels.
struct LutGrid {
    n: usize,
    lo: [usize; 3],
    hi: [usize; 3],
    frac: [f64; 3],
}

fn lut_grid(
    size: u32,
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    rgb: [f64; 3],
) -> Result<LutGrid, LutError> {
    let n = usize::try_from(size)
        .map_err(|_| LutError::new(format!("LUT_3D_SIZE {size} does not fit usize")))?;
    let mut norm = [0.0_f64; 3];
    for channel in 0..3 {
        let range = domain_max[channel] - domain_min[channel];
        if !range.is_finite() || range <= 0.0 || !rgb[channel].is_finite() {
            return Err(LutError::new(format!(
                "LUT sample channel {channel} input {} or domain is not finite",
                rgb[channel]
            )));
        }
        norm[channel] = ((rgb[channel] - domain_min[channel]) / range).clamp(0.0, 1.0);
    }
    let last = (n - 1) as f64;
    let coords = [norm[0] * last, norm[1] * last, norm[2] * last];
    let mut lo = [0_usize; 3];
    let mut hi = [0_usize; 3];
    let mut frac = [0.0_f64; 3];
    for channel in 0..3 {
        let base = (coords[channel].floor() as usize).min(n - 1);
        lo[channel] = base;
        hi[channel] = (base + 1).min(n - 1);
        frac[channel] = coords[channel] - base as f64;
    }
    Ok(LutGrid { n, lo, hi, frac })
}

/// Deterministic trilinear interpolation over a 3D LUT.
///
/// Input channels are normalized through `[domain_min, domain_max]` and
/// clamped to the cube; out-of-domain inputs sample the cube border.
/// The interpolation order (red, then green, then blue) is mirrored exactly
/// by the WGSL executor. Invalid LUT shapes fail loudly with [`LutError`].
pub fn trilinear_sample(
    size: u32,
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    values: &[[f64; 3]],
    rgb: [f64; 3],
) -> Result<[f64; 3], LutError> {
    validate_lut3d_shape(size, domain_min, domain_max, values.len())?;
    let grid = lut_grid(size, domain_min, domain_max, rgb)?;
    let n = grid.n;
    let lo = grid.lo;
    let hi = grid.hi;
    let frac = grid.frac;
    let at = |r: usize, g: usize, b: usize| values[lut_index(n, r, g, b)];
    let c00 = lerp3(at(lo[0], lo[1], lo[2]), at(hi[0], lo[1], lo[2]), frac[0]);
    let c10 = lerp3(at(lo[0], hi[1], lo[2]), at(hi[0], hi[1], lo[2]), frac[0]);
    let c01 = lerp3(at(lo[0], lo[1], hi[2]), at(hi[0], lo[1], hi[2]), frac[0]);
    let c11 = lerp3(at(lo[0], hi[1], hi[2]), at(hi[0], hi[1], hi[2]), frac[0]);
    let c0 = lerp3(c00, c10, frac[1]);
    let c1 = lerp3(c01, c11, frac[1]);
    Ok(lerp3(c0, c1, frac[2]))
}

/// Deterministic standard tetrahedral (simplex) interpolation over a 3D LUT.
///
/// Input normalization and clamping match [`trilinear_sample`] exactly: each
/// channel is normalized through `[domain_min, domain_max]`, clamped to
/// `[0, 1]`, and scaled by `n - 1` into clamped cell coordinates with
/// `lo = floor(coord)`, `hi = min(lo + 1, n - 1)`, `frac = coord - lo`.
///
/// The cube cell is split into six tetrahedra around the `c000`-`c111`
/// diagonal by the fractional ordering of `(fr, fg, fb)`. The exact branch
/// order is the nested comparison below (ties resolve to the first matching
/// branch; boundary ties only zero an intermediate weight, so all branches
/// agree there):
///
/// | branch condition | channel walk | corner path |
/// |---|---|---|
/// | `fr >= fg` and `fg >= fb` | r, g, b | `c000 -> c100 -> c110 -> c111` |
/// | `fr >= fg` and `fg < fb` and `fr >= fb` | r, b, g | `c000 -> c100 -> c101 -> c111` |
/// | `fr >= fg` and `fg < fb` and `fr < fb` | b, r, g | `c000 -> c001 -> c101 -> c111` |
/// | `fr < fg` and `fb >= fg` | b, g, r | `c000 -> c001 -> c011 -> c111` |
/// | `fr < fg` and `fb < fg` and `fb >= fr` | g, b, r | `c000 -> c010 -> c011 -> c111` |
/// | `fr < fg` and `fb < fg` and `fb < fr` | g, r, b | `c000 -> c010 -> c110 -> c111` |
///
/// Per channel the selected walk accumulates
/// `c000 + (c1 - c000) * f1 + (c2 - c1) * f2 + (c111 - c2) * f3` where
/// `c1`/`c2` are the two intermediate corners of the path and `f1 >= f2 >= f3`
/// are the fractions in walk order. This operation order is mirrored exactly
/// by the WGSL executor. Invalid LUT shapes and non-finite inputs fail loudly
/// with [`LutError`].
pub fn tetrahedral_sample(
    size: u32,
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    values: &[[f64; 3]],
    rgb: [f64; 3],
) -> Result<[f64; 3], LutError> {
    validate_lut3d_shape(size, domain_min, domain_max, values.len())?;
    let grid = lut_grid(size, domain_min, domain_max, rgb)?;
    let n = grid.n;
    let lo = grid.lo;
    let hi = grid.hi;
    let at = |r: usize, g: usize, b: usize| values[lut_index(n, r, g, b)];
    let c000 = at(lo[0], lo[1], lo[2]);
    let c100 = at(hi[0], lo[1], lo[2]);
    let c010 = at(lo[0], hi[1], lo[2]);
    let c110 = at(hi[0], hi[1], lo[2]);
    let c001 = at(lo[0], lo[1], hi[2]);
    let c101 = at(hi[0], lo[1], hi[2]);
    let c011 = at(lo[0], hi[1], hi[2]);
    let c111 = at(hi[0], hi[1], hi[2]);
    let (fr, fg, fb) = (grid.frac[0], grid.frac[1], grid.frac[2]);
    let (c1, c2, f1, f2, f3) = if fr >= fg {
        if fg >= fb {
            (c100, c110, fr, fg, fb)
        } else if fr >= fb {
            (c100, c101, fr, fb, fg)
        } else {
            (c001, c101, fb, fr, fg)
        }
    } else if fb >= fg {
        (c001, c011, fb, fg, fr)
    } else if fb >= fr {
        (c010, c011, fg, fb, fr)
    } else {
        (c010, c110, fg, fr, fb)
    };
    let mut out = [0.0_f64; 3];
    for channel in 0..3 {
        out[channel] = c000[channel]
            + (c1[channel] - c000[channel]) * f1
            + (c2[channel] - c1[channel]) * f2
            + (c111[channel] - c2[channel]) * f3;
    }
    Ok(out)
}

fn validate_lut3d_shape(
    size: u32,
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    entry_count: usize,
) -> Result<(), LutError> {
    if !(MIN_LUT3D_SIZE..=MAX_LUT3D_SIZE).contains(&size) {
        return Err(LutError::new(format!(
            "LUT_3D_SIZE {size} must be within {MIN_LUT3D_SIZE}..={MAX_LUT3D_SIZE}"
        )));
    }
    for channel in 0..3 {
        if !domain_min[channel].is_finite() || !domain_max[channel].is_finite() {
            return Err(LutError::new(format!(
                "LUT domain channel {channel} must be finite"
            )));
        }
        if domain_max[channel] <= domain_min[channel] {
            return Err(LutError::new(format!(
                "LUT domain channel {channel} must satisfy max > min"
            )));
        }
    }
    let expected = lut_entry_count(size)?;
    if entry_count != expected {
        return Err(LutError::new(format!(
            "LUT size {size} requires {expected} entries, found {entry_count}"
        )));
    }
    Ok(())
}

/// Minimum `y` output of a Hue-vs-Sat curve (0 = fully desaturated).
const HUE_VS_SAT_Y_MIN: f64 = 0.0;
/// Maximum `y` output of a Hue-vs-Sat curve (2 = 2x saturation).
const HUE_VS_SAT_Y_MAX: f64 = 2.0;
/// Minimum `y` output of a Hue-vs-Hue curve (-1 = full turn counter-clockwise).
const HUE_VS_HUE_Y_MIN: f64 = -1.0;
/// Maximum `y` output of a Hue-vs-Hue curve (1 = full turn clockwise).
const HUE_VS_HUE_Y_MAX: f64 = 1.0;

/// Validates curve control points with `x` in `[0, 1]` (strictly increasing)
/// and `y` in `[y_min, y_max]`.
fn validate_curve_points_in(
    points: &[[f64; 2]],
    y_min: f64,
    y_max: f64,
    label: &str,
) -> Result<(), LutError> {
    if points.len() < 2 {
        return Err(LutError::new(format!(
            "{label} requires at least 2 control points, found {}",
            points.len()
        )));
    }
    if points.len() > MAX_CURVE_POINTS {
        return Err(LutError::new(format!(
            "{label} has {} control points, exceeding maximum {MAX_CURVE_POINTS}",
            points.len()
        )));
    }
    for (index, point) in points.iter().enumerate() {
        for (channel, value) in point.iter().enumerate() {
            if !value.is_finite() {
                return Err(LutError::new(format!(
                    "{label} point {index} component {channel} must be finite, found {value}"
                )));
            }
            let (low, high) = if channel == 0 {
                (0.0, 1.0)
            } else {
                (y_min, y_max)
            };
            if !(low..=high).contains(value) {
                return Err(LutError::new(format!(
                    "{label} point {index} component {channel} must be within [{low}, {high}], found {value}"
                )));
            }
        }
        if index > 0 {
            let previous = points[index - 1][0];
            if point[0] <= previous {
                return Err(LutError::new(format!(
                    "{label} x values must be strictly increasing; point {index} x={} does not exceed previous x={previous}",
                    point[0]
                )));
            }
        }
    }
    Ok(())
}

/// Bakes a monotonic cubic Hermite (Fritsch–Carlson) spline through sorted
/// control points into a fixed-size 1D lookup table over `[0, 1]`.
///
/// `points` must contain `2..=64` pairs `[x, y]` with finite `x`, `y` in
/// `[0, 1]` and strictly increasing `x`. Values outside the first/last control
/// point clamp to the endpoint value. The resulting table is deterministic and
/// monotonic whenever the control points are monotonic.
pub fn validate_curve_points(points: &[[f64; 2]]) -> Result<(), LutError> {
    validate_curve_points_in(points, 0.0, 1.0, "curve")
}

/// Validates Hue-vs-Sat control points: `2..=64` pairs `[x, y]` with finite
/// `x` strictly increasing in `[0, 1]` and saturation multiplier `y` in
/// `[0, 2]` (identity is the constant `1.0`).
pub fn validate_hue_vs_sat_points(points: &[[f64; 2]]) -> Result<(), LutError> {
    validate_curve_points_in(
        points,
        HUE_VS_SAT_Y_MIN,
        HUE_VS_SAT_Y_MAX,
        "hue-vs-sat curve",
    )
}

/// Validates Hue-vs-Hue control points: `2..=64` pairs `[x, y]` with finite
/// `x` strictly increasing in `[0, 1]` and hue offset in turns `y` in
/// `[-1, 1]` (identity is the constant `0.0`).
pub fn validate_hue_vs_hue_points(points: &[[f64; 2]]) -> Result<(), LutError> {
    validate_curve_points_in(
        points,
        HUE_VS_HUE_Y_MIN,
        HUE_VS_HUE_Y_MAX,
        "hue-vs-hue curve",
    )
}

/// Bakes a monotonic cubic Hermite (Fritsch–Carlson) spline through sorted
/// control points into a fixed-size 1D lookup table over `[0, 1]`.
pub fn bake_monotone_curve(points: &[[f64; 2]], size: u32) -> Result<Vec<f64>, LutError> {
    bake_curve_in(points, size, 0.0, 1.0, "curve", validate_curve_points)
}

/// Bakes a Hue-vs-Sat parametric curve into a deterministic 1D lookup table.
///
/// The table maps input hue fraction `[0, 1]` (`sample / (size - 1)`) to a
/// saturation multiplier in `[0, 2]`; the identity curve is the constant
/// `1.0`. Points are validated with [`validate_hue_vs_sat_points`] and baked
/// with the same monotonic cubic Hermite (Fritsch–Carlson) spline used by
/// [`bake_monotone_curve`].
pub fn bake_hue_vs_sat(points: &[[f64; 2]], size: u32) -> Result<Vec<f64>, LutError> {
    bake_curve_in(
        points,
        size,
        HUE_VS_SAT_Y_MIN,
        HUE_VS_SAT_Y_MAX,
        "hue-vs-sat curve",
        validate_hue_vs_sat_points,
    )
}

/// Bakes a Hue-vs-Hue parametric curve into a deterministic 1D lookup table.
///
/// The table maps input hue fraction `[0, 1]` (`sample / (size - 1)`) to a
/// hue offset in turns in `[-1, 1]`; the identity curve is the constant
/// `0.0`. Points are validated with [`validate_hue_vs_hue_points`] and baked
/// with the same monotonic cubic Hermite (Fritsch–Carlson) spline used by
/// [`bake_monotone_curve`].
pub fn bake_hue_vs_hue(points: &[[f64; 2]], size: u32) -> Result<Vec<f64>, LutError> {
    bake_curve_in(
        points,
        size,
        HUE_VS_HUE_Y_MIN,
        HUE_VS_HUE_Y_MAX,
        "hue-vs-hue curve",
        validate_hue_vs_hue_points,
    )
}

fn bake_curve_in<F: Fn(&[[f64; 2]]) -> Result<(), LutError>>(
    points: &[[f64; 2]],
    size: u32,
    y_min: f64,
    y_max: f64,
    label: &str,
    validate: F,
) -> Result<Vec<f64>, LutError> {
    if !(2..=4096).contains(&size) {
        return Err(LutError::new(format!(
            "{label} LUT size {size} must be within 2..=4096"
        )));
    }
    validate(points)?;
    let n = points.len();
    let mut delta = Vec::with_capacity(n - 1);
    for index in 0..n - 1 {
        let dx = points[index + 1][0] - points[index][0];
        delta.push((points[index + 1][1] - points[index][1]) / dx);
    }
    let mut tangents = vec![0.0_f64; n];
    if n == 2 {
        tangents[0] = delta[0];
        tangents[1] = delta[0];
    } else {
        tangents[0] = delta[0];
        tangents[n - 1] = delta[n - 2];
        for index in 1..n - 1 {
            tangents[index] = if delta[index - 1] * delta[index] <= 0.0 {
                0.0
            } else {
                0.5 * (delta[index - 1] + delta[index])
            };
        }
        for index in 0..n - 1 {
            if delta[index] == 0.0 {
                tangents[index] = 0.0;
                tangents[index + 1] = 0.0;
                continue;
            }
            let alpha = tangents[index] / delta[index];
            let beta = tangents[index + 1] / delta[index];
            let sum_sq = alpha * alpha + beta * beta;
            if sum_sq > 9.0 {
                let tau = 3.0 / sum_sq.sqrt();
                tangents[index] = tau * alpha * delta[index];
                tangents[index + 1] = tau * beta * delta[index];
            }
        }
    }
    let last_index = (size - 1) as f64;
    let mut table = Vec::with_capacity(size as usize);
    for sample in 0..size {
        let x = f64::from(sample) / last_index;
        let y = eval_hermite(points, &tangents, x);
        table.push(y.clamp(y_min, y_max));
    }
    Ok(table)
}

/// Deterministic linear lookup into a baked 1D curve table over `[0, 1]`.
///
/// Entry `i` corresponds to input `i / (table.len() - 1)`. Inputs are clamped
/// to `[0, 1]` so out-of-range values sample the table edges. A one-entry
/// table returns that entry for every input; an empty table and a `NaN`
/// input return `NaN` (there is no sample to return). This matches the linear
/// interpolation mirrored by the WGSL executor.
#[must_use]
pub fn sample_curve_table(table: &[f64], input: f64) -> f64 {
    if table.is_empty() || input.is_nan() {
        return f64::NAN;
    }
    if table.len() == 1 {
        return table[0];
    }
    let x = input.clamp(0.0, 1.0);
    let n = table.len();
    let pos = x * (n - 1) as f64;
    let base = (pos.floor() as usize).min(n - 2);
    let frac = pos - base as f64;
    let a = table[base];
    let b = table[base + 1];
    a + (b - a) * frac
}

fn eval_hermite(points: &[[f64; 2]], tangents: &[f64], x: f64) -> f64 {
    let n = points.len();
    if x <= points[0][0] {
        return points[0][1];
    }
    if x >= points[n - 1][0] {
        return points[n - 1][1];
    }
    let mut index = 0_usize;
    while index + 1 < n && x > points[index + 1][0] {
        index += 1;
    }
    index = index.min(n - 2);
    let x0 = points[index][0];
    let x1 = points[index + 1][0];
    let h = x1 - x0;
    let t = (x - x0) / h;
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * points[index][1]
        + h10 * h * tangents[index]
        + h01 * points[index + 1][1]
        + h11 * h * tangents[index + 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_identity_cube_lut() -> Result<(), LutError> {
        let text = "
# identity 2x2x2
TITLE \"identity\"
LUT_3D_SIZE 2
0 0 0
1 0 0
0 1 0
1 1 0
0 0 1
1 0 1
0 1 1
1 1 1
";
        let lut = parse_cube(text)?;
        assert_eq!(lut.title.as_deref(), Some("identity"));
        assert_eq!(lut.size, 2);
        assert_eq!(lut.domain_min, [0.0, 0.0, 0.0]);
        assert_eq!(lut.domain_max, [1.0, 1.0, 1.0]);
        assert_eq!(lut.values.len(), 8);
        let sample = lut.sample([0.25, 0.5, 0.75])?;
        assert!((sample[0] - 0.25).abs() < 1e-12);
        assert!((sample[1] - 0.5).abs() < 1e-12);
        assert!((sample[2] - 0.75).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn rejects_malformed_cube_luts_loudly() {
        let cases = [
            "LUT_3D_SIZE 2\n0 0 0\n",
            "LUT_3D_SIZE 1\n0 0 0\n",
            "LUT_3D_SIZE 66\n",
            "LUT_1D_SIZE 16\n",
            "LUT_3D_SIZE 2\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n",
            "LUT_3D_SIZE 2\nDOMAIN_MIN 0.5 0 0\nDOMAIN_MAX 0.5 1 1\n",
            "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 nan\n",
            "BOGUS 1 2 3\nLUT_3D_SIZE 2\n",
            "LUT_3D_SIZE 2\nLUT_3D_SIZE 2\n",
            "0 0 0\nLUT_3D_SIZE 2\n",
            "TITLE unquoted\nLUT_3D_SIZE 2\n",
            "LUT_3D_SIZE two\n",
        ];
        for case in cases {
            let result = parse_cube(case);
            assert!(result.is_err(), "expected error for case:\n{case}");
        }
    }

    #[test]
    fn monotone_spline_is_deterministic_monotonic_and_clamped() -> Result<(), LutError> {
        let points = [[0.0, 0.0], [0.25, 0.15], [0.75, 0.85], [1.0, 1.0]];
        let table = bake_monotone_curve(&points, CURVE_LUT_SIZE)?;
        let again = bake_monotone_curve(&points, CURVE_LUT_SIZE)?;
        assert_eq!(table, again);
        assert_eq!(table.len(), CURVE_LUT_SIZE as usize);
        for pair in table.windows(2) {
            assert!(pair[1] >= pair[0] - 1e-12, "table must be monotonic");
        }
        assert!((table[0] - 0.0).abs() < 1e-12);
        assert!((table[table.len() - 1] - 1.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn monotone_spline_rejects_bad_control_points() {
        assert!(bake_monotone_curve(&[], CURVE_LUT_SIZE).is_err());
        assert!(bake_monotone_curve(&[[0.0, 0.0]], CURVE_LUT_SIZE).is_err());
        assert!(bake_monotone_curve(&[[0.5, 0.0], [0.5, 1.0]], CURVE_LUT_SIZE).is_err());
        assert!(bake_monotone_curve(&[[0.0, 0.0], [1.0, 1.5]], CURVE_LUT_SIZE).is_err());
        assert!(bake_monotone_curve(&[[0.0, 0.0], [1.0, f64::NAN]], CURVE_LUT_SIZE).is_err());
    }

    fn identity_cube(size: u32) -> Vec<[f64; 3]> {
        let n = size as usize;
        let last = f64::from(size - 1);
        let mut values = Vec::with_capacity(n * n * n);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    values.push([r as f64 / last, g as f64 / last, b as f64 / last]);
                }
            }
        }
        values
    }

    fn nonlinear_cube(size: u32) -> Vec<[f64; 3]> {
        let n = size as usize;
        let last = f64::from(size - 1);
        let mut values = Vec::with_capacity(n * n * n);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let x = r as f64 / last;
                    let y = g as f64 / last;
                    let z = b as f64 / last;
                    values.push([x * y, y * z, z * x]);
                }
            }
        }
        values
    }

    #[test]
    fn lut_interpolation_tokens_and_bytes_round_trip() {
        for interpolation in [LutInterpolation::Trilinear, LutInterpolation::Tetrahedral] {
            assert_eq!(
                LutInterpolation::from_u8(interpolation.to_u8()),
                Some(interpolation)
            );
            assert_eq!(
                LutInterpolation::parse_token(interpolation.as_str()),
                Some(interpolation)
            );
        }
        assert_eq!(LutInterpolation::Trilinear.to_u8(), 0);
        assert_eq!(LutInterpolation::Tetrahedral.to_u8(), 1);
        assert_eq!(LutInterpolation::from_u8(2), None);
        assert_eq!(LutInterpolation::parse_token("bicubic"), None);
        assert_eq!(LutInterpolation::parse_token("Trilinear"), None);
    }

    #[test]
    fn identity_cube_is_exact_for_both_interpolations() -> Result<(), LutError> {
        let small = identity_cube(2);
        let mut lut = CubeLut {
            title: None,
            size: 2,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            values: small,
        };
        let sample = [0.25, 0.5, 0.75];
        for interpolation in [LutInterpolation::Trilinear, LutInterpolation::Tetrahedral] {
            let out = lut.sample_with(interpolation, sample)?;
            assert_eq!(out, sample, "2x2x2 identity must be bit-exact");
        }
        // Larger cubes must reproduce the identity within float rounding.
        lut.size = 9;
        lut.values = identity_cube(9);
        for sample in [
            [0.0_f64, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.137, 0.642, 0.891],
            [0.5, 0.25, 0.875],
            [-0.5, 1.5, 0.5],
        ] {
            let expected = [
                sample[0].clamp(0.0, 1.0),
                sample[1].clamp(0.0, 1.0),
                sample[2].clamp(0.0, 1.0),
            ];
            for interpolation in [LutInterpolation::Trilinear, LutInterpolation::Tetrahedral] {
                let out = lut.sample_with(interpolation, sample)?;
                for channel in 0..3 {
                    assert!(
                        (out[channel] - expected[channel]).abs() < 1e-12,
                        "{interpolation:?} channel {channel} off: {out:?} vs {expected:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sample_with_trilinear_matches_legacy_sample_bit_identically() -> Result<(), LutError> {
        let values = nonlinear_cube(5);
        let lut = CubeLut {
            title: None,
            size: 5,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            values,
        };
        for sample in [
            [0.0, 0.0, 0.0],
            [0.33, 0.61, 0.17],
            [1.0, 1.0, 1.0],
            [0.2, 0.8, 0.4],
        ] {
            let legacy = lut.sample(sample)?;
            let explicit = lut.sample_with(LutInterpolation::Trilinear, sample)?;
            assert_eq!(legacy, explicit);
        }
        Ok(())
    }

    #[test]
    fn nonlinear_lut_tetrahedral_is_deterministic_and_differs_from_trilinear()
    -> Result<(), LutError> {
        let values = nonlinear_cube(5);
        let lut = CubeLut {
            title: None,
            size: 5,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            values,
        };
        let sample = [0.33, 0.61, 0.17];
        let tri_a = lut.sample_with(LutInterpolation::Trilinear, sample)?;
        let tri_b = lut.sample_with(LutInterpolation::Trilinear, sample)?;
        let tet_a = lut.sample_with(LutInterpolation::Tetrahedral, sample)?;
        let tet_b = lut.sample_with(LutInterpolation::Tetrahedral, sample)?;
        assert_eq!(tri_a, tri_b);
        assert_eq!(tet_a, tet_b);
        let max_diff = (0..3)
            .map(|channel| (tri_a[channel] - tet_a[channel]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff > 1e-4,
            "tetrahedral must differ from trilinear on a nonlinear LUT, max diff {max_diff}"
        );
        // Both kernels stay within the convex hull of the LUT values ([0, 1]).
        for channel in 0..3 {
            assert!((0.0..=1.0).contains(&tri_a[channel]));
            assert!((0.0..=1.0).contains(&tet_a[channel]));
        }
        Ok(())
    }

    #[test]
    fn tetrahedral_sample_preserves_validation_errors() {
        let values = identity_cube(2);
        let sample = [0.25, 0.5, 0.75];
        let rejects = |label: &str,
                       size: u32,
                       domain_min: [f64; 3],
                       domain_max: [f64; 3],
                       entries: &[[f64; 3]],
                       rgb: [f64; 3]| {
            assert!(
                tetrahedral_sample(size, domain_min, domain_max, entries, rgb).is_err(),
                "tetrahedral must reject: {label}"
            );
            assert!(
                trilinear_sample(size, domain_min, domain_max, entries, rgb).is_err(),
                "trilinear must reject: {label}"
            );
        };
        rejects("size too small", 1, [0.0; 3], [1.0; 3], &values, sample);
        rejects("size too large", 66, [0.0; 3], [1.0; 3], &values, sample);
        rejects(
            "inverted domain",
            2,
            [0.5, 0.0, 0.0],
            [0.5, 1.0, 1.0],
            &values,
            sample,
        );
        rejects(
            "wrong entry count",
            2,
            [0.0; 3],
            [1.0; 3],
            &values[..7],
            sample,
        );
        rejects(
            "non-finite input",
            2,
            [0.0; 3],
            [1.0; 3],
            &values,
            [0.25, f64::NAN, 0.75],
        );
        rejects(
            "non-finite domain",
            2,
            [0.0; 3],
            [1.0, f64::INFINITY, 1.0],
            &values,
            sample,
        );
    }

    #[test]
    fn hue_vs_sat_and_hue_vs_hue_identity_semantics() -> Result<(), LutError> {
        let sat_points = [[0.0, 1.0], [1.0, 1.0]];
        let sat_table = bake_hue_vs_sat(&sat_points, CURVE_LUT_SIZE)?;
        assert_eq!(sat_table.len(), CURVE_LUT_SIZE as usize);
        for value in &sat_table {
            assert!(
                (value - 1.0).abs() < 1e-12,
                "identity sat multiplier {value}"
            );
        }
        let hue_points = [[0.0, 0.0], [1.0, 0.0]];
        let hue_table = bake_hue_vs_hue(&hue_points, CURVE_LUT_SIZE)?;
        assert_eq!(hue_table.len(), CURVE_LUT_SIZE as usize);
        for value in &hue_table {
            assert!(value.abs() < 1e-12, "identity hue offset {value}");
        }
        Ok(())
    }

    #[test]
    fn hue_curve_validation_rejects_bad_points_and_sizes() {
        let too_many: Vec<[f64; 2]> = (0..=MAX_CURVE_POINTS)
            .map(|index| [index as f64 / MAX_CURVE_POINTS as f64, 1.0])
            .collect();
        let bad_hue_vs_sat: Vec<Vec<[f64; 2]>> = vec![
            vec![],
            vec![[0.0, 1.0]],
            too_many.clone(),
            vec![[0.0, 1.0], [0.5, f64::NAN]],
            vec![[0.0, 1.0], [f64::INFINITY, 1.0]],
            vec![[-0.1, 1.0], [1.0, 1.0]],
            vec![[0.0, 1.0], [1.1, 1.0]],
            vec![[0.5, 1.0], [0.5, 1.5]],
            vec![[0.6, 1.0], [0.4, 1.5]],
            vec![[0.0, -0.1], [1.0, 1.0]],
            vec![[0.0, 1.0], [1.0, 2.1]],
        ];
        for points in bad_hue_vs_sat {
            assert!(
                validate_hue_vs_sat_points(&points).is_err(),
                "hue-vs-sat must reject {points:?}"
            );
            assert!(bake_hue_vs_sat(&points, 16).is_err());
        }
        let bad_hue_vs_hue: Vec<Vec<[f64; 2]>> = vec![
            vec![],
            vec![[0.0, 0.0]],
            too_many,
            vec![[0.0, 0.0], [0.25, f64::NAN]],
            vec![[0.0, 0.0], [0.5, -1.01]],
            vec![[0.0, 0.0], [0.5, 1.01]],
            vec![[0.0, 0.0], [0.0, 0.5]],
        ];
        for points in bad_hue_vs_hue {
            assert!(
                validate_hue_vs_hue_points(&points).is_err(),
                "hue-vs-hue must reject {points:?}"
            );
            assert!(bake_hue_vs_hue(&points, 16).is_err());
        }
        // Boundary values are accepted.
        assert!(validate_hue_vs_sat_points(&[[0.0, 0.0], [1.0, 2.0]]).is_ok());
        assert!(validate_hue_vs_hue_points(&[[0.0, -1.0], [1.0, 1.0]]).is_ok());
        // Bad sizes are rejected for both curve types.
        let good_sat = [[0.0, 1.0], [1.0, 1.0]];
        let good_hue = [[0.0, 0.0], [1.0, 0.0]];
        assert!(bake_hue_vs_sat(&good_sat, 1).is_err());
        assert!(bake_hue_vs_sat(&good_sat, 4097).is_err());
        assert!(bake_hue_vs_hue(&good_hue, 1).is_err());
        assert!(bake_hue_vs_hue(&good_hue, 4097).is_err());
    }

    #[test]
    fn hue_curves_bake_deterministically_and_sample_linearly() -> Result<(), LutError> {
        let sat_points = [[0.0, 0.0], [1.0, 2.0]];
        let sat_table = bake_hue_vs_sat(&sat_points, CURVE_LUT_SIZE)?;
        assert_eq!(sat_table, bake_hue_vs_sat(&sat_points, CURVE_LUT_SIZE)?);
        assert!(sat_table[0].abs() < 1e-12);
        assert!((sat_table[sat_table.len() - 1] - 2.0).abs() < 1e-12);
        assert!((sample_curve_table(&sat_table, 0.5) - 1.0).abs() < 1e-9);
        assert!((sample_curve_table(&sat_table, 0.25) - 0.5).abs() < 1e-9);
        let hue_points = [[0.0, -1.0], [1.0, 1.0]];
        let hue_table = bake_hue_vs_hue(&hue_points, CURVE_LUT_SIZE)?;
        assert_eq!(hue_table, bake_hue_vs_hue(&hue_points, CURVE_LUT_SIZE)?);
        assert!((hue_table[0] + 1.0).abs() < 1e-12);
        assert!((hue_table[hue_table.len() - 1] - 1.0).abs() < 1e-12);
        assert!(sample_curve_table(&hue_table, 0.5).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn sample_curve_table_clamps_edges_and_handles_degenerate_tables() {
        let table = [0.0, 0.25, 1.0];
        assert!((sample_curve_table(&table, 0.0) - 0.0).abs() < 1e-15);
        assert!((sample_curve_table(&table, 0.25) - 0.125).abs() < 1e-15);
        assert!((sample_curve_table(&table, 0.5) - 0.25).abs() < 1e-15);
        assert!((sample_curve_table(&table, 0.75) - 0.625).abs() < 1e-15);
        assert!((sample_curve_table(&table, 1.0) - 1.0).abs() < 1e-15);
        assert!((sample_curve_table(&table, -3.0) - 0.0).abs() < 1e-15);
        assert!((sample_curve_table(&table, 7.0) - 1.0).abs() < 1e-15);
        assert!((sample_curve_table(&table, f64::INFINITY) - 1.0).abs() < 1e-15);
        assert!((sample_curve_table(&table, f64::NEG_INFINITY) - 0.0).abs() < 1e-15);
        assert!(sample_curve_table(&[1.5], 0.5) == 1.5);
        assert!(sample_curve_table(&[], 0.5).is_nan());
        assert!(sample_curve_table(&table, f64::NAN).is_nan());
    }
}
