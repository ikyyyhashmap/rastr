//! Color pipeline helpers: linear working-space conversions and HSL qualifier
//! chroma-key mattes.
//!
//! All math is deterministic IEEE-754 `f64` with a fixed operation order that
//! is mirrored by the WGSL executor. No display encoding (`sRGB`, `PQ`, `HLG`)
//! is performed here: working-space conversions are linear-light 3x3 matrices.

use crate::post::HdrBuffer;

/// Canonical linear working color space.
///
/// `LinearRec709` is the default working space; `AcesCg` is strictly opt-in.
/// Display encoding (`PQ`/`HLG`) is not part of this enum and remains future
/// work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkingSpace {
    /// Linear-light Rec.709 primaries at D65 (the default working space).
    LinearRec709,
    /// ACEScg (AP1 primaries at the ACES white point, reached through the
    /// standard D65-to-ACES white-point-adapted Rec.709 matrix).
    AcesCg,
}

impl WorkingSpace {
    /// Returns the canonical token for this working space.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LinearRec709 => "linear_rec709",
            Self::AcesCg => "acescg",
        }
    }

    /// Parses a canonical working-space token.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "linear_rec709" => Some(Self::LinearRec709),
            "acescg" => Some(Self::AcesCg),
            _ => None,
        }
    }
}

/// Standard D65-adapted linear Rec.709 (sRGB primaries) to ACEScg (AP1)
/// matrix, using the published 10-decimal coefficients.
pub const LINEAR_REC709_TO_ACESCG: [[f64; 3]; 3] = [
    [0.613_097_403_1, 0.339_523_209_7, 0.047_379_387_2],
    [0.070_193_723_2, 0.916_353_902_9, 0.013_452_373_9],
    [0.020_615_594_0, 0.109_569_768_8, 0.869_814_637_2],
];

/// Numerically exact inverse of [`LINEAR_REC709_TO_ACESCG`]: ACEScg (AP1) to
/// D65 linear Rec.709.
pub const ACESCG_TO_LINEAR_REC709: [[f64; 3]; 3] = [
    [
        1.705_051_001_512_356_3,
        -0.621_792_239_466_100_1,
        -0.083_258_762_046_256_11,
    ],
    [
        -0.130_256_416_754_397_42,
        1.140_804_712_847_634_8,
        -0.010_548_296_093_237_272,
    ],
    [
        -0.024_003_359_836_741_487,
        -0.128_968_963_585_845_06,
        1.152_972_323_422_586_6,
    ],
];

fn mul3(matrix: [[f64; 3]; 3], rgb: [f64; 3]) -> [f64; 3] {
    [
        matrix[0][0] * rgb[0] + matrix[0][1] * rgb[1] + matrix[0][2] * rgb[2],
        matrix[1][0] * rgb[0] + matrix[1][1] * rgb[1] + matrix[1][2] * rgb[2],
        matrix[2][0] * rgb[0] + matrix[2][1] * rgb[1] + matrix[2][2] * rgb[2],
    ]
}

/// Converts a linear RGB triple between working spaces.
///
/// Converting a space to itself returns the input bit-identically.
#[must_use]
pub fn convert_rgb(rgb: [f64; 3], from: WorkingSpace, to: WorkingSpace) -> [f64; 3] {
    match (from, to) {
        (WorkingSpace::LinearRec709, WorkingSpace::AcesCg) => mul3(LINEAR_REC709_TO_ACESCG, rgb),
        (WorkingSpace::AcesCg, WorkingSpace::LinearRec709) => mul3(ACESCG_TO_LINEAR_REC709, rgb),
        _ => rgb,
    }
}

/// Converts every RGB pixel of a linear-HDR buffer between working spaces in
/// place.
///
/// Because the conversion is a linear 3x3 matrix, transforming the
/// premultiplied RGB channels directly is equivalent to converting straight
/// color and re-premultiplying by the unchanged alpha. Alpha and depth are
/// left untouched; converting a space to itself is a no-op.
pub fn convert_buffer_hdr(buffer: &mut HdrBuffer, from: WorkingSpace, to: WorkingSpace) {
    if from == to {
        return;
    }
    for pixel in &mut buffer.rgba {
        let converted = convert_rgb([pixel[0], pixel[1], pixel[2]], from, to);
        pixel[0] = converted[0];
        pixel[1] = converted[1];
        pixel[2] = converted[2];
    }
}

/// HSL qualifier (chroma-key) selection parameters over linear RGB.
///
/// The qualifier builds a matte key from three independent criteria — HSL hue
/// window, HSL saturation range, and Rec.709 linear luma range — each with an
/// optional smooth soft edge controlled by [`HslQualifier::softness`]. Always
/// call [`HslQualifier::validate`] before evaluating
/// [`hsl_qualifier_key`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HslQualifier {
    /// Hue selection center in degrees within `[0, 360]` (`0` = red).
    pub hue_center_deg: f64,
    /// Half-width of the circular hue selection window in degrees within
    /// `(0, 180]`.
    pub hue_range_deg: f64,
    /// Lower saturation bound within `[0, 1]`.
    pub sat_min: f64,
    /// Upper saturation bound within `[0, 1]`, strictly greater than
    /// `sat_min`.
    pub sat_max: f64,
    /// Lower Rec.709 luminance bound within `[0, 1]`.
    pub luma_min: f64,
    /// Upper Rec.709 luminance bound within `[0, 1]`, strictly greater than
    /// `luma_min`.
    pub luma_max: f64,
    /// Soft-edge falloff width in `[0, 1]`; `0` gives hard binary edges and
    /// `1` spans the full width of each selection range.
    pub softness: f64,
}

impl HslQualifier {
    /// Validates every qualifier field with strict finite bounds.
    ///
    /// # Errors
    ///
    /// Returns an actionable message when any field is non-finite or
    /// out of range, when `hue_range_deg` is not in `(0, 180]`, or when a
    /// minimum bound is not strictly below its maximum bound.
    pub fn validate(&self) -> Result<(), String> {
        let fields = [
            ("hue_center_deg", self.hue_center_deg),
            ("hue_range_deg", self.hue_range_deg),
            ("sat_min", self.sat_min),
            ("sat_max", self.sat_max),
            ("luma_min", self.luma_min),
            ("luma_max", self.luma_max),
            ("softness", self.softness),
        ];
        for (name, value) in fields {
            if !value.is_finite() {
                return Err(format!(
                    "hsl qualifier {name} must be finite, found {value}"
                ));
            }
        }
        if !(0.0..=360.0).contains(&self.hue_center_deg) {
            return Err(format!(
                "hsl qualifier hue_center_deg {} must be within [0, 360]",
                self.hue_center_deg
            ));
        }
        if self.hue_range_deg <= 0.0 || self.hue_range_deg > 180.0 {
            return Err(format!(
                "hsl qualifier hue_range_deg {} must be within (0, 180]",
                self.hue_range_deg
            ));
        }
        for (name, value) in [
            ("sat_min", self.sat_min),
            ("sat_max", self.sat_max),
            ("luma_min", self.luma_min),
            ("luma_max", self.luma_max),
            ("softness", self.softness),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!(
                    "hsl qualifier {name} {value} must be within [0, 1]"
                ));
            }
        }
        if self.sat_min >= self.sat_max {
            return Err(format!(
                "hsl qualifier sat_min {} must be < sat_max {}",
                self.sat_min, self.sat_max
            ));
        }
        if self.luma_min >= self.luma_max {
            return Err(format!(
                "hsl qualifier luma_min {} must be < luma_max {}",
                self.luma_min, self.luma_max
            ));
        }
        Ok(())
    }
}

/// Deterministic smoothstep matching the post-processing executor: `0` at or
/// below `edge0`, `1` at or above `edge1`, and a Hermite ease in between.
/// Degenerate edges (`edge1 == edge0`) reduce to a hard step at `edge1`.
fn smoothstep01(edge0: f64, edge1: f64, value: f64) -> f64 {
    let denom = edge1 - edge0;
    if denom.abs() <= 1e-15 {
        return if value >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((value - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Soft in-range weight for `value` inside `[lo, hi]`.
///
/// With `softness == 0` the weight is a hard closed-interval test: `1` for
/// `lo <= value <= hi` and `0` otherwise. With `softness > 0` the transition
/// band half-width is `softness * 0.5 * (hi - lo)`, centered on each bound,
/// so a value sitting exactly on a bound gets weight `0.5` and values in the
/// middle of the range stay fully selected. A degenerate range (`hi <= lo`)
/// selects nothing.
fn soft_range_weight(value: f64, lo: f64, hi: f64, softness: f64) -> f64 {
    if hi.is_nan() || lo.is_nan() || hi <= lo {
        return 0.0;
    }
    let soft = softness.clamp(0.0, 1.0);
    if soft <= 0.0 {
        return if value >= lo && value <= hi { 1.0 } else { 0.0 };
    }
    let band = soft * 0.5 * (hi - lo);
    let lower = smoothstep01(lo - band, lo + band, value);
    let upper = 1.0 - smoothstep01(hi - band, hi + band, value);
    lower * upper
}

/// Computes HSL `(hue_degrees, saturation)` from RGB values in `[0, 1]`.
///
/// Achromatic input (`max - min <= 1e-12`) reports hue `0` and saturation
/// `0`. Hue is normalized to `[0, 360)`; saturation is clamped to `[0, 1]`.
pub fn hsl_hue_saturation(rgb: [f64; 3]) -> (f64, f64) {
    let r = rgb[0];
    let g = rgb[1];
    let b = rgb[2];
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    if delta <= 1.0e-12 {
        return (0.0, 0.0);
    }
    let lightness = 0.5 * (max + min);
    let raw_hue = if max == r {
        60.0 * ((g - b) / delta)
    } else if max == g {
        60.0 * ((b - r) / delta + 2.0)
    } else {
        60.0 * ((r - g) / delta + 4.0)
    };
    let hue = raw_hue.rem_euclid(360.0);
    let denom = 1.0 - (2.0 * lightness - 1.0).abs();
    let saturation = if denom <= 1.0e-12 {
        1.0
    } else {
        (delta / denom).clamp(0.0, 1.0)
    };
    (hue, saturation)
}

/// Wraps `hue_deg - center_deg` to a signed angular delta in `[-180, 180)`.
fn hue_delta_deg(hue_deg: f64, center_deg: f64) -> f64 {
    let wrapped = (hue_deg - center_deg).rem_euclid(360.0);
    if wrapped >= 180.0 {
        wrapped - 360.0
    } else {
        wrapped
    }
}

/// Evaluates an HSL qualifier against one linear RGB pixel and returns a matte
/// key in `[0, 1]` (`1` = fully selected).
///
/// HSL hue and saturation are computed directly from the supplied linear RGB
/// values, and luma is Rec.709 linear luminance
/// `0.2126 R + 0.7152 G + 0.0722 B`. Each criterion contributes a `[0, 1]`
/// weight built from [`soft_range_weight`]:
///
/// * hue — signed angular delta wrapped to `[-180, 180)` evaluated against
///   `[-hue_range_deg, hue_range_deg]`,
/// * saturation — HSL saturation against `[sat_min, sat_max]`,
/// * luma — Rec.709 luma against `[luma_min, luma_max]`.
///
/// The returned key is the product of the three weights, clamped to `[0, 1]`.
/// With `softness == 0` the selection is a hard closed-interval test;
/// `softness > 0` fades the upper and lower edges of each range with a
/// Hermite smoothstep centered on the bounds (boundary values get weight
/// `0.5`). A non-finite input pixel is never selected (`0.0`). `q` must be
/// validated with [`HslQualifier::validate`] first; a degenerate range
/// selects nothing.
#[must_use]
pub fn hsl_qualifier_key(rgb_linear: [f64; 3], q: &HslQualifier) -> f64 {
    if rgb_linear.iter().any(|channel| !channel.is_finite()) {
        return 0.0;
    }
    let (hue, saturation) = hsl_hue_saturation(rgb_linear);
    let luma = 0.2126 * rgb_linear[0] + 0.7152 * rgb_linear[1] + 0.0722 * rgb_linear[2];
    let delta = hue_delta_deg(hue, q.hue_center_deg);
    let hue_weight = soft_range_weight(delta, -q.hue_range_deg, q.hue_range_deg, q.softness);
    let sat_weight = soft_range_weight(saturation, q.sat_min, q.sat_max, q.softness);
    let luma_weight = soft_range_weight(luma, q.luma_min, q.luma_max, q.softness);
    (hue_weight * sat_weight * luma_weight).clamp(0.0, 1.0)
}

/// Matte extraction mode for a qualifier key, matching the four existing
/// `MatteMode` roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QualifierMatteMode {
    /// Selected region keeps source alpha: `key * alpha`.
    Alpha,
    /// Unselected region keeps source alpha: `(1 - key) * alpha`.
    AlphaInverted,
    /// Selected region weighted by source luma: `key * luma * alpha`.
    Luma,
    /// Unselected region weighted by inverse source luma:
    /// `(1 - key) * (1 - luma) * alpha`.
    LumaInverted,
}

impl QualifierMatteMode {
    /// Encodes the matte mode as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Alpha => 0,
            Self::AlphaInverted => 1,
            Self::Luma => 2,
            Self::LumaInverted => 3,
        }
    }

    /// Decodes a canonical byte value into a qualifier matte mode.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Alpha),
            1 => Some(Self::AlphaInverted),
            2 => Some(Self::Luma),
            3 => Some(Self::LumaInverted),
            _ => None,
        }
    }

    /// Returns the canonical token for this matte mode.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::AlphaInverted => "alpha_inverted",
            Self::Luma => "luma",
            Self::LumaInverted => "luma_inverted",
        }
    }

    /// Parses a canonical qualifier matte mode token.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "alpha" => Some(Self::Alpha),
            "alpha_inverted" => Some(Self::AlphaInverted),
            "luma" => Some(Self::Luma),
            "luma_inverted" => Some(Self::LumaInverted),
            _ => None,
        }
    }
}

/// Applies a qualifier matte mode to a qualifier `key`, source `luma`, and
/// source `alpha`.
///
/// `key`, `luma`, and `alpha` are clamped to `[0, 1]`. The formulas mirror
/// the existing four `MatteMode` roles with the qualifier key replacing the
/// unqualified source selection:
///
/// * [`QualifierMatteMode::Alpha`] — `key * alpha`
/// * [`QualifierMatteMode::AlphaInverted`] — `(1 - key) * alpha`
/// * [`QualifierMatteMode::Luma`] — `key * luma * alpha`
/// * [`QualifierMatteMode::LumaInverted`] — `(1 - key) * (1 - luma) * alpha`
///
/// The result is clamped to `[0, 1]`.
#[must_use]
pub fn apply_qualifier_matte(mode: QualifierMatteMode, key: f64, luma: f64, alpha: f64) -> f64 {
    let key = key.clamp(0.0, 1.0);
    let luma = luma.clamp(0.0, 1.0);
    let alpha = alpha.clamp(0.0, 1.0);
    let matte = match mode {
        QualifierMatteMode::Alpha => key * alpha,
        QualifierMatteMode::AlphaInverted => (1.0 - key) * alpha,
        QualifierMatteMode::Luma => key * luma * alpha,
        QualifierMatteMode::LumaInverted => (1.0 - key) * (1.0 - luma) * alpha,
    };
    matte.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_red_qualifier() -> HslQualifier {
        HslQualifier {
            hue_center_deg: 0.0,
            hue_range_deg: 30.0,
            sat_min: 0.5,
            sat_max: 1.0,
            luma_min: 0.1,
            luma_max: 0.5,
            softness: 0.0,
        }
    }

    #[test]
    fn working_space_tokens_round_trip() {
        for space in [WorkingSpace::LinearRec709, WorkingSpace::AcesCg] {
            assert_eq!(WorkingSpace::parse_token(space.as_str()), Some(space));
        }
        assert_eq!(
            WorkingSpace::parse_token("linear_rec709"),
            Some(WorkingSpace::LinearRec709)
        );
        assert_eq!(
            WorkingSpace::parse_token("acescg"),
            Some(WorkingSpace::AcesCg)
        );
        assert_eq!(WorkingSpace::parse_token("pq"), None);
        assert_eq!(WorkingSpace::parse_token("ACEScg"), None);
    }

    #[test]
    fn working_space_matrices_are_inverse_and_preserve_white() {
        let matrix_column = |matrix: [[f64; 3]; 3], column: usize| {
            [matrix[0][column], matrix[1][column], matrix[2][column]]
        };
        let mut max_product_err = 0.0_f64;
        for (column, expected) in [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .iter()
            .enumerate()
        {
            let applied = mul3(
                LINEAR_REC709_TO_ACESCG,
                matrix_column(ACESCG_TO_LINEAR_REC709, column),
            );
            for (value, target) in applied.iter().zip(expected.iter()) {
                max_product_err = max_product_err.max((value - target).abs());
            }
        }
        assert!(
            max_product_err < 1e-12,
            "matrix product must be identity, max error {max_product_err}"
        );
        let white = convert_rgb(
            [1.0, 1.0, 1.0],
            WorkingSpace::LinearRec709,
            WorkingSpace::AcesCg,
        );
        for value in &white {
            assert!((value - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn working_space_conversion_round_trips_and_is_identity_in_space() {
        let colors = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.18, 0.42, 0.73],
        ];
        for rgb in colors {
            assert_eq!(
                convert_rgb(rgb, WorkingSpace::LinearRec709, WorkingSpace::LinearRec709),
                rgb
            );
            assert_eq!(
                convert_rgb(rgb, WorkingSpace::AcesCg, WorkingSpace::AcesCg),
                rgb
            );
            let aces = convert_rgb(rgb, WorkingSpace::LinearRec709, WorkingSpace::AcesCg);
            let back = convert_rgb(aces, WorkingSpace::AcesCg, WorkingSpace::LinearRec709);
            for channel in 0..3 {
                assert!(
                    (back[channel] - rgb[channel]).abs() < 1e-12,
                    "round trip channel {channel}: {back:?} vs {rgb:?}"
                );
            }
            let expected = mul3(LINEAR_REC709_TO_ACESCG, rgb);
            assert_eq!(aces, expected);
        }
        // Red in Rec.709 maps to a desaturated AP1 value (no gamut clipping).
        let red = convert_rgb(
            [1.0, 0.0, 0.0],
            WorkingSpace::LinearRec709,
            WorkingSpace::AcesCg,
        );
        assert!(red[1] > 0.0 && red[2] > 0.0);
    }

    #[test]
    fn convert_buffer_hdr_converts_rgb_and_preserves_alpha_and_depth() {
        let mut buffer = HdrBuffer::new(2, 1);
        buffer.rgba[0] = [0.5, 0.25, 0.125, 0.75];
        buffer.rgba[1] = [0.0, 1.0, 0.0, 1.0];
        buffer.depth = vec![2.5, f64::INFINITY];
        let original = buffer.clone();
        let mut same = buffer.clone();
        convert_buffer_hdr(&mut same, WorkingSpace::AcesCg, WorkingSpace::AcesCg);
        assert_eq!(same.rgba, original.rgba);
        assert_eq!(same.depth, original.depth);

        convert_buffer_hdr(
            &mut buffer,
            WorkingSpace::LinearRec709,
            WorkingSpace::AcesCg,
        );
        for (converted, source) in buffer.rgba.iter().zip(original.rgba.iter()) {
            let expected = convert_rgb(
                [source[0], source[1], source[2]],
                WorkingSpace::LinearRec709,
                WorkingSpace::AcesCg,
            );
            assert_eq!(converted[0], expected[0]);
            assert_eq!(converted[1], expected[1]);
            assert_eq!(converted[2], expected[2]);
            assert_eq!(converted[3], source[3]);
        }
        assert_eq!(buffer.depth, original.depth);
        convert_buffer_hdr(
            &mut buffer,
            WorkingSpace::AcesCg,
            WorkingSpace::LinearRec709,
        );
        for (restored, source) in buffer.rgba.iter().zip(original.rgba.iter()) {
            for channel in 0..3 {
                assert!((restored[channel] - source[channel]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn qualifier_validation_accepts_valid_and_rejects_invalid_parameters() {
        assert!(valid_red_qualifier().validate().is_ok());
        let mut boundary = valid_red_qualifier();
        boundary.hue_center_deg = 360.0;
        boundary.hue_range_deg = 180.0;
        boundary.softness = 1.0;
        assert!(boundary.validate().is_ok());

        let invalid: Vec<(&str, HslQualifier)> = vec![
            (
                "nan center",
                HslQualifier {
                    hue_center_deg: f64::NAN,
                    ..valid_red_qualifier()
                },
            ),
            (
                "infinite range",
                HslQualifier {
                    hue_range_deg: f64::INFINITY,
                    ..valid_red_qualifier()
                },
            ),
            (
                "center below 0",
                HslQualifier {
                    hue_center_deg: -1.0,
                    ..valid_red_qualifier()
                },
            ),
            (
                "center above 360",
                HslQualifier {
                    hue_center_deg: 361.0,
                    ..valid_red_qualifier()
                },
            ),
            (
                "zero range",
                HslQualifier {
                    hue_range_deg: 0.0,
                    ..valid_red_qualifier()
                },
            ),
            (
                "range above 180",
                HslQualifier {
                    hue_range_deg: 181.0,
                    ..valid_red_qualifier()
                },
            ),
            (
                "sat_min negative",
                HslQualifier {
                    sat_min: -0.1,
                    ..valid_red_qualifier()
                },
            ),
            (
                "sat_max above 1",
                HslQualifier {
                    sat_max: 1.1,
                    ..valid_red_qualifier()
                },
            ),
            (
                "sat_min equal sat_max",
                HslQualifier {
                    sat_min: 0.5,
                    sat_max: 0.5,
                    ..valid_red_qualifier()
                },
            ),
            (
                "luma_min above luma_max",
                HslQualifier {
                    luma_min: 0.6,
                    luma_max: 0.4,
                    ..valid_red_qualifier()
                },
            ),
            (
                "luma_max above 1",
                HslQualifier {
                    luma_max: 1.2,
                    ..valid_red_qualifier()
                },
            ),
            (
                "softness below 0",
                HslQualifier {
                    softness: -0.01,
                    ..valid_red_qualifier()
                },
            ),
            (
                "softness above 1",
                HslQualifier {
                    softness: 1.01,
                    ..valid_red_qualifier()
                },
            ),
            (
                "nan softness",
                HslQualifier {
                    softness: f64::NAN,
                    ..valid_red_qualifier()
                },
            ),
        ];
        for (label, qualifier) in invalid {
            assert!(
                qualifier.validate().is_err(),
                "qualifier must reject: {label}"
            );
        }
    }

    #[test]
    fn qualifier_selects_by_hue_saturation_and_luma() {
        let q = valid_red_qualifier();
        assert!(q.validate().is_ok());
        // Pure linear red: HSL hue 0, sat 1, Rec.709 luma 0.2126.
        assert_eq!(hsl_qualifier_key([1.0, 0.0, 0.0], &q), 1.0);
        // Pure green/blue are outside the red hue window.
        assert_eq!(hsl_qualifier_key([0.0, 1.0, 0.0], &q), 0.0);
        assert_eq!(hsl_qualifier_key([0.0, 0.0, 1.0], &q), 0.0);
        // Desaturated red fails the saturation window: max=0.5, min=0.4,
        // lightness=0.45, delta=0.1 -> sat = 0.1 / 0.9 ~= 0.111.
        assert_eq!(hsl_qualifier_key([0.5, 0.4, 0.4], &q), 0.0);
        // [1.0, 0.5, 0.5]: hue 0, sat 1.0, Rec.709 luma 0.6063 above luma_max.
        assert_eq!(hsl_qualifier_key([1.0, 0.5, 0.5], &q), 0.0);
        // Achromatic pixels (sat 0) never match a sat_min > 0 qualifier.
        assert_eq!(hsl_qualifier_key([0.3, 0.3, 0.3], &q), 0.0);
        // Non-finite pixels are never selected.
        assert_eq!(hsl_qualifier_key([f64::NAN, 0.0, 0.0], &q), 0.0);
        assert_eq!(hsl_qualifier_key([f64::INFINITY, 0.0, 0.0], &q), 0.0);

        // Circular hue wrap-around: center 350 with range 20 selects hue 3
        // (delta 13) and hue 357 (delta 7) but not hue 312 (delta -38).
        let wrapped = HslQualifier {
            hue_center_deg: 350.0,
            hue_range_deg: 20.0,
            sat_min: 0.5,
            sat_max: 1.0,
            luma_min: 0.0,
            luma_max: 1.0,
            softness: 0.0,
        };
        assert!(wrapped.validate().is_ok());
        assert_eq!(hsl_qualifier_key([1.0, 0.05, 0.0], &wrapped), 1.0);
        assert_eq!(hsl_qualifier_key([1.0, 0.0, 0.05], &wrapped), 1.0);
        assert_eq!(hsl_qualifier_key([1.0, 0.0, 0.8], &wrapped), 0.0);

        // Saturation-only window: neutral grays below sat_min are excluded,
        // saturated pixels are included regardless of hue when range is 180.
        let sat_wide = HslQualifier {
            hue_center_deg: 0.0,
            hue_range_deg: 180.0,
            sat_min: 0.2,
            sat_max: 0.8,
            luma_min: 0.0,
            luma_max: 1.0,
            softness: 0.0,
        };
        assert_eq!(hsl_qualifier_key([0.2, 0.2, 0.2], &sat_wide), 0.0);
        // [0.7, 0.3, 0.3]: l=0.5, delta=0.4 -> sat 0.4 inside [0.2, 0.8).
        assert_eq!(hsl_qualifier_key([0.7, 0.3, 0.3], &sat_wide), 1.0);
        // [1.0, 0.0, 0.0]: sat 1.0 above sat_max 0.8.
        assert_eq!(hsl_qualifier_key([1.0, 0.0, 0.0], &sat_wide), 0.0);
    }

    #[test]
    fn qualifier_softness_produces_smooth_partial_falloff() {
        let q = HslQualifier {
            hue_center_deg: 0.0,
            hue_range_deg: 30.0,
            sat_min: 0.2,
            sat_max: 0.8,
            luma_min: 0.0,
            luma_max: 1.0,
            softness: 0.5,
        };
        assert!(q.validate().is_ok());
        // [0.75, 0.25, 0.25]: hue 0, sat 0.5 (center of the sat window), luma
        // 0.3563 inside the flat luma region [0.25, 0.75] -> full weight.
        assert_eq!(hsl_qualifier_key([0.75, 0.25, 0.25], &q), 1.0);
        // [0.6, 0.4, 0.4]: hue 0, sat 0.2 sits exactly on the lower sat bound
        // (center of the transition band [0.05, 0.35]), luma 0.4425 inside the
        // flat luma region -> weight 0.5.
        let edge = hsl_qualifier_key([0.6, 0.4, 0.4], &q);
        assert!((edge - 0.5).abs() < 1e-12, "expected 0.5, got {edge}");
        // A sharper softness narrows the transition band: sat 0.3 is already
        // fully selected at softness 0.25 (flat region starts at 0.275) while
        // it is only partially selected at softness 0.5.
        let softer_partial = hsl_qualifier_key([0.65, 0.35, 0.35], &q);
        assert!(
            softer_partial > 0.9 && softer_partial < 1.0,
            "expected partial selection, got {softer_partial}"
        );
        let sharper = HslQualifier {
            softness: 0.25,
            ..q
        };
        let sharp_full = hsl_qualifier_key([0.65, 0.35, 0.35], &sharper);
        assert_eq!(sharp_full, 1.0);
        // Hard edges select fully inside and reject at/outside the boundary.
        let hard = HslQualifier { softness: 0.0, ..q };
        assert_eq!(hsl_qualifier_key([0.75, 0.25, 0.25], &hard), 1.0);
        assert_eq!(hsl_qualifier_key([0.65, 0.35, 0.35], &hard), 1.0);
        assert_eq!(hsl_qualifier_key([0.2, 0.2, 0.2], &hard), 0.0);
        // Determinism: repeated evaluation is bit-identical.
        assert_eq!(
            hsl_qualifier_key([0.55, 0.45, 0.35], &q),
            hsl_qualifier_key([0.55, 0.45, 0.35], &q)
        );
    }

    #[test]
    fn qualifier_matte_modes_match_documented_formulas() {
        assert_eq!(QualifierMatteMode::Alpha.as_str(), "alpha");
        assert_eq!(QualifierMatteMode::AlphaInverted.as_str(), "alpha_inverted");
        assert_eq!(QualifierMatteMode::Luma.as_str(), "luma");
        assert_eq!(QualifierMatteMode::LumaInverted.as_str(), "luma_inverted");
        for mode in [
            QualifierMatteMode::Alpha,
            QualifierMatteMode::AlphaInverted,
            QualifierMatteMode::Luma,
            QualifierMatteMode::LumaInverted,
        ] {
            assert_eq!(QualifierMatteMode::parse_token(mode.as_str()), Some(mode));
        }
        assert_eq!(QualifierMatteMode::parse_token("luminance"), None);

        let key = 0.25_f64;
        let luma = 0.6_f64;
        let alpha = 0.8_f64;
        assert_eq!(
            apply_qualifier_matte(QualifierMatteMode::Alpha, key, luma, alpha),
            0.25 * 0.8
        );
        assert_eq!(
            apply_qualifier_matte(QualifierMatteMode::AlphaInverted, key, luma, alpha),
            0.75 * 0.8
        );
        assert_eq!(
            apply_qualifier_matte(QualifierMatteMode::Luma, key, luma, alpha),
            0.25 * 0.6 * 0.8
        );
        assert_eq!(
            apply_qualifier_matte(QualifierMatteMode::LumaInverted, key, luma, alpha),
            0.75 * 0.4 * 0.8
        );
        // Inputs are clamped to [0, 1].
        assert_eq!(
            apply_qualifier_matte(QualifierMatteMode::Alpha, 2.0, 0.5, 2.0),
            1.0
        );
        assert_eq!(
            apply_qualifier_matte(QualifierMatteMode::LumaInverted, -1.0, -1.0, 0.5),
            0.5
        );
    }
}
