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
    let at = |r: usize, g: usize, b: usize| values[lut_index(n, r, g, b)];
    let c00 = lerp3(at(lo[0], lo[1], lo[2]), at(hi[0], lo[1], lo[2]), frac[0]);
    let c10 = lerp3(at(lo[0], hi[1], lo[2]), at(hi[0], hi[1], lo[2]), frac[0]);
    let c01 = lerp3(at(lo[0], lo[1], hi[2]), at(hi[0], lo[1], hi[2]), frac[0]);
    let c11 = lerp3(at(lo[0], hi[1], hi[2]), at(hi[0], hi[1], hi[2]), frac[0]);
    let c0 = lerp3(c00, c10, frac[1]);
    let c1 = lerp3(c01, c11, frac[1]);
    Ok(lerp3(c0, c1, frac[2]))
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

/// Bakes a monotonic cubic Hermite (Fritsch–Carlson) spline through sorted
/// control points into a fixed-size 1D lookup table over `[0, 1]`.
///
/// `points` must contain `2..=64` pairs `[x, y]` with finite `x`, `y` in
/// `[0, 1]` and strictly increasing `x`. Values outside the first/last control
/// point clamp to the endpoint value. The resulting table is deterministic and
/// monotonic whenever the control points are monotonic.
pub fn validate_curve_points(points: &[[f64; 2]]) -> Result<(), LutError> {
    if points.len() < 2 {
        return Err(LutError::new(format!(
            "curve requires at least 2 control points, found {}",
            points.len()
        )));
    }
    if points.len() > MAX_CURVE_POINTS {
        return Err(LutError::new(format!(
            "curve has {} control points, exceeding maximum {MAX_CURVE_POINTS}",
            points.len()
        )));
    }
    for (index, point) in points.iter().enumerate() {
        for (channel, value) in point.iter().enumerate() {
            if !value.is_finite() {
                return Err(LutError::new(format!(
                    "curve point {index} component {channel} must be finite, found {value}"
                )));
            }
            if !(0.0..=1.0).contains(value) {
                return Err(LutError::new(format!(
                    "curve point {index} component {channel} must be within [0, 1], found {value}"
                )));
            }
        }
        if index > 0 {
            let previous = points[index - 1][0];
            if point[0] <= previous {
                return Err(LutError::new(format!(
                    "curve x values must be strictly increasing; point {index} x={} does not exceed previous x={previous}",
                    point[0]
                )));
            }
        }
    }
    Ok(())
}

/// Bakes a monotonic cubic Hermite (Fritsch–Carlson) spline through sorted
/// control points into a fixed-size 1D lookup table over `[0, 1]`.
pub fn bake_monotone_curve(points: &[[f64; 2]], size: u32) -> Result<Vec<f64>, LutError> {
    if !(2..=4096).contains(&size) {
        return Err(LutError::new(format!(
            "curve LUT size {size} must be within 2..=4096"
        )));
    }
    validate_curve_points(points)?;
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
        table.push(y.clamp(0.0, 1.0));
    }
    Ok(table)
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
}
