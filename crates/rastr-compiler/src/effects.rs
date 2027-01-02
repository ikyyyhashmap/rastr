//! Deterministic post-processing effects and blend-mode math.
//!
//! Effects operate on tightly packed RGB buffers (`width * height * 3`) and
//! use pure integer/fixed-order floating arithmetic. All buffers are processed
//! in a canonical row-major order so output bytes are reproducible.

use crate::math::{pow_f64, sin_cos_deg, sqrt_f64};
use crate::spec::CompileError;
use rastr_ir::Rgb;
use rastr_ir::color::{HslQualifier, QualifierMatteMode};
use rastr_ir::lut::LutInterpolation;
use serde::Deserialize;
use serde::de::Deserializer;

/// Declarative custom WGSL shader stage token (`stage:` YAML field).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CustomShaderStage {
    /// Linear-HDR post pass with 3D-aware camera G-buffer inputs.
    Camera,
    /// Depth-tested instanced 3D pass sharing camera/lights/shadow map.
    Scene3D,
}

impl CustomShaderStage {
    /// Returns the canonical YAML token.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Scene3D => "scene_3d",
        }
    }

    /// Parses the canonical stage token.
    #[must_use]
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "camera" => Some(Self::Camera),
            "scene_3d" => Some(Self::Scene3D),
            _ => None,
        }
    }
}

/// An adjustment/post-processing effect.
#[derive(Debug, Clone, PartialEq)]
pub enum EffectSpec {
    /// Separable box blur with the given integer radius.
    BoxBlur {
        /// Blur radius in pixels (0 is a no-op).
        radius: u32,
    },
    /// DaVinci-style lift/gamma/gain approximation.
    ColorGrade {
        /// Additive brightness offset in `[-1, 1]`.
        brightness: f64,
        /// Contrast multiplier around mid-gray (`>= 0`).
        contrast: f64,
        /// Saturation multiplier (`0` = grayscale, `1` = unchanged).
        saturation: f64,
        /// Gamma exponent (`> 0`).
        gamma: f64,
    },
    /// Primary Lift / Gamma / Gain / Offset color wheels evaluated in linear
    /// light (requires the IR v0.2 linear-HDR pipeline).
    PrimaryGrade {
        /// Per-channel lift `[r, g, b]`.
        lift: [f64; 3],
        /// Per-channel gamma `[r, g, b]` (`> 0`).
        gamma: [f64; 3],
        /// Per-channel gain `[r, g, b]` (`>= 0`).
        gain: [f64; 3],
        /// Per-channel additive offset `[r, g, b]`.
        offset: [f64; 3],
    },
    /// `.cube` 3D LUT applied in linear light; `path` is resolved against the
    /// scene base directory by the v0.2 emitter.
    Lut3D {
        /// Path to a `.cube` file.
        path: String,
        /// Linear mix strength in `[0, 1]`.
        strength: f64,
        /// LUT interpolation kernel (`trilinear` default or `tetrahedral`).
        interpolation: LutInterpolation,
    },
    /// Parametric RGB / Luma / Hue-vs-Sat / Hue-vs-Hue curves baked into a
    /// deterministic monotonic cubic spline 1D lookup table.
    Curves {
        /// Optional RGB control points `[x, y]` (identity when empty).
        rgb: Vec<[f64; 2]>,
        /// Optional Luma control points `[x, y]` (identity when empty).
        luma: Vec<[f64; 2]>,
        /// Optional Hue-vs-Sat control points `[hue_fraction, sat_multiplier]`
        /// (`sat_multiplier` in `[0, 2]`, identity `1.0`).
        hue_vs_sat: Vec<[f64; 2]>,
        /// Optional Hue-vs-Hue control points `[hue_fraction, offset_turns]`
        /// (`offset_turns` in `[-1, 1]`, identity `0.0`).
        hue_vs_hue: Vec<[f64; 2]>,
    },
    /// HSL qualifier / chroma-key matte generator integrated with the four
    /// matte modes (display-space IR v0.2 post op).
    HslQualifier {
        /// Strictly validated HSL selection bounds.
        qualifier: HslQualifier,
        /// Matte extraction mode.
        matte_mode: QualifierMatteMode,
    },
    /// Sub-frame transform averaging.
    MotionBlur {
        /// Number of samples (`>= 1`).
        samples: u32,
        /// Shutter angle in degrees in `(0, 360]`.
        shutter_angle: f64,
    },
    /// Separable Gaussian blur (`sigma = radius * 0.5`).
    GaussianBlur {
        /// Blur radius (`>= 0`; 0 is a no-op).
        radius: f64,
    },
    /// Bright-pass bloom/glow with additive composite.
    Glow {
        /// Luminance threshold in `[0, 1]`.
        threshold: f64,
        /// Threshold softness in `[0, 1]` (0 = hard cutoff).
        softness: f64,
        /// Glow blur radius (`>= 0`).
        radius: f64,
        /// Additive intensity multiplier (`>= 0`).
        intensity: f64,
        /// Optional RGB tint (defaults to the source pixel color).
        color: Option<Rgb>,
    },
    /// Deterministic haze/flare glow: blurred luminance-weighted light with
    /// optional mirror reflection and smooth exponential rolloff.
    HazeFlare {
        /// Strength multiplier (`>= 0`, max 4).
        strength: f64,
        /// Mirror the bright pass across the horizontal axis before adding.
        reflection: bool,
        /// Reflection tint multipliers.
        tint_r: f64,
        /// Reflection tint multiplier (green).
        tint_g: f64,
        /// Reflection tint multiplier (blue).
        tint_b: f64,
        /// Edge spill admission in `[0, 1]` (`1` admits the full frame).
        spillage: f64,
        /// Softness in `[0, 1]`, controlling blur reach.
        softness: f64,
        /// Normalized horizontal reach in `[0, 2]`.
        reach: f64,
        /// Log2 exposure of the direct haze pass in `[-8, 5]`.
        exposure: f64,
        /// Log2 exposure of the reflected haze pass in `[-8, 5]`.
        reflection_exposure: f64,
    },
    /// Hue rotation (degrees), saturation multiplier, and additive lightness.
    HueSaturation {
        /// Hue rotation in degrees.
        hue: f64,
        /// Saturation multiplier (`0` = grayscale, `1` = unchanged).
        saturation: f64,
        /// Additive lightness in `[-1, 1]`.
        lightness: f64,
    },
    /// Invert color channels by `amount` in `[0, 1]`.
    Invert {
        /// Invert mix (`0` = unchanged, `1` = fully inverted).
        amount: f64,
    },
    /// 4-neighbor Laplacian sharpening (`amount` in `[0, 100]`).
    Sharpen {
        /// Sharpen strength percentage.
        amount: f64,
    },
    /// Unsharp mask using a Gaussian blur difference.
    UnsharpMask {
        /// Strength percentage (`>= 0`).
        amount: f64,
        /// Gaussian blur radius (`>= 0`).
        radius: f64,
        /// Difference threshold in `[0, 1]` below which differences are ignored.
        threshold: f64,
    },
    /// Drop shadow layer style (RGBA layers).
    DropShadow {
        /// Pixel offset `[dx, dy]`.
        offset: [f64; 2],
        /// Blur radius (`>= 0`).
        radius: f64,
        /// Shadow color.
        color: Rgb,
        /// Shadow opacity in `[0, 1]`.
        opacity: f64,
    },
    /// Outer stroke layer style (RGBA layers).
    Stroke {
        /// Stroke width in pixels (`>= 0`, max 32).
        width: f64,
        /// Stroke color.
        color: Rgb,
        /// Stroke opacity in `[0, 1]`.
        opacity: f64,
    },
    /// Deterministic display-space film grain.
    FilmGrain {
        /// Grain strength in `[0, 1]` (0 = identity, 1 = +/- 0.5 full scale).
        amount: f64,
    },
    /// Deterministic radial (lateral) chromatic aberration.
    ChromaticAberration {
        /// Lateral channel shift strength in `[0, 1]` (0 = identity).
        strength: f64,
    },
    /// Deterministic display-space turbulent displacement VFX.
    ///
    /// Two decorrelated integer-hash value-noise FBM fields produce
    /// `(dx, dy)` displacement in pixels, resampling premultiplied RGBA with
    /// clamped bilinear filtering. Evolution is stateless:
    /// `cycles = frame_index * speed / (rate.num / rate.den)`. `amplitude_px
    /// == 0` is a bit-identical identity. Global `post_effects` only
    /// (`--emit-v2`).
    TurbulentDisplace {
        /// Integer seed (`u64`).
        seed: u64,
        /// Noise frequency within `(0, 1024]`.
        frequency: f64,
        /// FBM octave count within `[1, 8]`.
        octaves: u32,
        /// FBM persistence within `[0, 1]`.
        persistence: f64,
        /// Peak displacement amplitude in pixels (`>= 0`).
        amplitude_px: f64,
        /// Evolution speed in noise cycles per second (finite).
        speed: f64,
    },
    /// Deterministic display-space radial zoom/streaks blur (IR v0.2
    /// `PostOpV2::ZoomBlur`).
    ZoomBlur {
        /// Normalized center `[x, y]` within `[0, 1]^2`.
        center: [f64; 2],
        /// Radial blur strength within `[0, 2]`.
        strength: f64,
        /// Number of radial taps within `[2, 64]`.
        samples: u32,
    },
    /// Deterministic display-space radial swirl distortion (IR v0.2
    /// `PostOpV2::Swirl`).
    Swirl {
        /// Normalized center `[x, y]` within `[0, 1]^2`.
        center: [f64; 2],
        /// Influence radius in pixels (`>= 0`).
        radius: f64,
        /// Signed strength multiplier within `[-4, 4]`.
        strength: f64,
        /// Rotation angle in degrees within `[-360, 360]`.
        angle_deg: f64,
    },
    /// Concentric circular ripple displacement (IR v0.2
    /// `PostOpV2::CircularRipple`).
    CircularRipple {
        /// Normalized center `[x, y]` within `[0, 1]^2`.
        center: [f64; 2],
        /// Wave frequency in cycles across `radius`, within `(0, 1024]`.
        frequency: f64,
        /// Peak radial displacement in pixels (`>= 0`).
        amplitude: f64,
        /// Phase offset in degrees (finite).
        phase: f64,
        /// Outer influence radius in pixels (`>= 0`).
        radius: f64,
        /// Outer falloff fraction within `[0, 1]`.
        falloff: f64,
    },
    /// Sobel edge-detect glow / outline (IR v0.2 `PostOpV2::EdgeGlow`).
    EdgeGlow {
        /// Overlay glow color `[r, g, b]`.
        color: [u8; 3],
        /// Gradient threshold within `[0, 1]`.
        threshold: f64,
        /// Overlay strength within `[0, 16]`.
        intensity: f64,
        /// Gaussian blur radius in pixels within `[0, 64]`.
        radius: f64,
    },
    /// Smooth RGB color replacement (IR v0.2 `PostOpV2::ReplaceColor`).
    ReplaceColor {
        /// Source color `[r, g, b]` to replace.
        target_color: [u8; 3],
        /// Replacement color `[r, g, b]`.
        new_color: [u8; 3],
        /// Full-replacement distance radius within `[0, 1]`.
        tolerance: f64,
        /// Soft-edge width within `[0, 1]`.
        softness: f64,
    },
    /// Crisp deterministic block quantization (IR v0.2 `PostOpV2::Pixelate`).
    Pixelate {
        /// Block size in pixels within `[1, 1024]`.
        block_size: u32,
    },
    /// Chromatic / spectral gradient mapping (IR v0.2 `PostOpV2::SpectralMap`).
    SpectralMap {
        /// Hue cycle offset within `[0, 1]`.
        phase: f64,
        /// Luminance-to-hue spread within `[0, 4]`.
        spread: f64,
        /// Blend mix within `[0, 1]`.
        mix: f64,
    },
    /// Volumetric radial light rays (IR v0.2 `PostOpV2::RadialRays`).
    RadialRays {
        /// Normalized center `[x, y]` within `[0, 1]^2`.
        center: [f64; 2],
        /// Additive ray intensity within `[0, 16]`.
        intensity: f64,
        /// Per-sample decay multiplier within `[0, 1]`.
        decay: f64,
        /// Number of radial taps within `[2, 64]`.
        samples: u32,
        /// Bright-pass luminance threshold within `[0, 1]`.
        threshold: f64,
    },
    /// User WGSL shader (`stage: camera` in `post_effects`; `stage: scene_3d`
    /// is declared on a `custom_shader_3d` element shape instead).
    CustomShader {
        /// Shader stage token (`camera` or `scene_3d`).
        stage: CustomShaderStage,
        /// WGSL file path resolved against the scene base directory.
        path: String,
        /// Four `vec4<f32>` parameter slots (zeros when omitted).
        params: [[f64; 4]; 4],
    },
}

impl EffectSpec {
    /// Validates effect parameters.
    pub fn validate(&self, id: &str) -> Result<(), CompileError> {
        let err = |message: String| CompileError::InvalidEffect {
            id: id.to_string(),
            message,
        };
        match *self {
            Self::BoxBlur { radius } => {
                if radius > 512 {
                    return Err(err(format!("box_blur radius {radius} exceeds maximum 512")));
                }
                Ok(())
            }
            Self::ColorGrade {
                brightness,
                contrast,
                saturation,
                gamma,
            } => {
                for (name, value) in [
                    ("brightness", brightness),
                    ("contrast", contrast),
                    ("saturation", saturation),
                    ("gamma", gamma),
                ] {
                    if !value.is_finite() {
                        return Err(err(format!("{name} must be finite, found {value}")));
                    }
                }
                if !(-1.0..=1.0).contains(&brightness) {
                    return Err(err(format!(
                        "brightness must be within [-1, 1], found {brightness}"
                    )));
                }
                if contrast < 0.0 {
                    return Err(err(format!("contrast must be >= 0, found {contrast}")));
                }
                if saturation < 0.0 {
                    return Err(err(format!("saturation must be >= 0, found {saturation}")));
                }
                if gamma <= 0.0 {
                    return Err(err(format!("gamma must be > 0, found {gamma}")));
                }
                Ok(())
            }
            Self::PrimaryGrade {
                lift,
                gamma,
                gain,
                offset,
            } => {
                for (name, values) in [
                    ("lift", lift),
                    ("gamma", gamma),
                    ("gain", gain),
                    ("offset", offset),
                ] {
                    for (channel, value) in values.iter().enumerate() {
                        if !value.is_finite() {
                            return Err(err(format!(
                                "primary_grade {name} channel {channel} must be finite, found {value}"
                            )));
                        }
                    }
                }
                for channel in 0..3 {
                    if gamma[channel] <= 0.0 {
                        return Err(err(format!(
                            "primary_grade gamma channel {channel} must be > 0, found {}",
                            gamma[channel]
                        )));
                    }
                    if gain[channel] < 0.0 {
                        return Err(err(format!(
                            "primary_grade gain channel {channel} must be >= 0, found {}",
                            gain[channel]
                        )));
                    }
                }
                Ok(())
            }
            Self::Lut3D {
                ref path,
                strength,
                interpolation: _,
            } => {
                if path.is_empty() || path.contains('\0') {
                    return Err(err(
                        "lut3d path must be a non-empty path without NUL bytes".to_string()
                    ));
                }
                if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
                    return Err(err(format!(
                        "lut3d strength must be finite and within [0, 1], found {strength}"
                    )));
                }
                Ok(())
            }
            Self::Curves {
                ref rgb,
                ref luma,
                ref hue_vs_sat,
                ref hue_vs_hue,
            } => {
                if rgb.is_empty()
                    && luma.is_empty()
                    && hue_vs_sat.is_empty()
                    && hue_vs_hue.is_empty()
                {
                    return Err(err(
                        "curves requires at least one of `rgb`, `luma`, `hue_vs_sat`, or `hue_vs_hue` control points"
                            .to_string(),
                    ));
                }
                if !rgb.is_empty() {
                    rastr_ir::validate_curve_points(rgb)
                        .map_err(|error| err(format!("curves rgb: {}", error.message)))?;
                }
                if !luma.is_empty() {
                    rastr_ir::validate_curve_points(luma)
                        .map_err(|error| err(format!("curves luma: {}", error.message)))?;
                }
                if !hue_vs_sat.is_empty() {
                    rastr_ir::validate_hue_vs_sat_points(hue_vs_sat)
                        .map_err(|error| err(format!("curves hue_vs_sat: {}", error.message)))?;
                }
                if !hue_vs_hue.is_empty() {
                    rastr_ir::validate_hue_vs_hue_points(hue_vs_hue)
                        .map_err(|error| err(format!("curves hue_vs_hue: {}", error.message)))?;
                }
                Ok(())
            }
            Self::HslQualifier {
                qualifier,
                matte_mode: _,
            } => qualifier.validate().map_err(err),
            Self::MotionBlur {
                samples,
                shutter_angle,
            } => {
                if samples == 0 {
                    return Err(err("motion_blur samples must be >= 1".to_string()));
                }
                if samples > 64 {
                    return Err(err(format!(
                        "motion_blur samples {samples} exceeds maximum 64"
                    )));
                }
                if !shutter_angle.is_finite() || shutter_angle <= 0.0 || shutter_angle > 360.0 {
                    return Err(err(format!(
                        "shutter_angle must be within (0, 360], found {shutter_angle}"
                    )));
                }
                Ok(())
            }
            Self::GaussianBlur { radius } => {
                if !radius.is_finite() || radius < 0.0 || radius > 128.0 {
                    return Err(err(format!(
                        "gaussian_blur radius must be finite and within [0, 128], found {radius}"
                    )));
                }
                Ok(())
            }
            Self::Glow {
                threshold,
                softness,
                radius,
                intensity,
                color: _,
            } => {
                if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
                    return Err(err(format!(
                        "glow threshold must be within [0, 1], found {threshold}"
                    )));
                }
                if !softness.is_finite() || !(0.0..=1.0).contains(&softness) {
                    return Err(err(format!(
                        "glow softness must be within [0, 1], found {softness}"
                    )));
                }
                if !radius.is_finite() || radius < 0.0 || radius > 512.0 {
                    return Err(err(format!(
                        "glow radius must be finite and within [0, 512], found {radius}"
                    )));
                }
                if !intensity.is_finite() || intensity < 0.0 || intensity > 10.0 {
                    return Err(err(format!(
                        "glow intensity must be finite and within [0, 10], found {intensity}"
                    )));
                }
                Ok(())
            }
            Self::HazeFlare {
                strength,
                tint_r,
                tint_g,
                tint_b,
                spillage,
                softness,
                reach,
                exposure,
                reflection_exposure,
                ..
            } => {
                if !strength.is_finite() || strength < 0.0 || strength > 4.0 {
                    return Err(err(format!(
                        "haze_flare strength must be finite and within [0, 4], found {strength}"
                    )));
                }
                for (name, value) in [("tint_r", tint_r), ("tint_g", tint_g), ("tint_b", tint_b)] {
                    if !value.is_finite() || value < 0.0 || value > 4.0 {
                        return Err(err(format!(
                            "haze_flare {name} must be finite and within [0, 4], found {value}"
                        )));
                    }
                }
                if !spillage.is_finite() || !(0.0..=1.0).contains(&spillage) {
                    return Err(err(format!(
                        "haze_flare spillage must be finite and within [0, 1], found {spillage}"
                    )));
                }
                if !softness.is_finite() || !(0.0..=1.0).contains(&softness) {
                    return Err(err(format!(
                        "haze_flare softness must be finite and within [0, 1], found {softness}"
                    )));
                }
                if !reach.is_finite() || !(0.0..=2.0).contains(&reach) {
                    return Err(err(format!(
                        "haze_flare reach must be finite and within [0, 2], found {reach}"
                    )));
                }
                for (name, value) in [
                    ("exposure", exposure),
                    ("reflection_exposure", reflection_exposure),
                ] {
                    if !value.is_finite() || !(-8.0..=5.0).contains(&value) {
                        return Err(err(format!(
                            "haze_flare {name} must be finite and within [-8, 5], found {value}"
                        )));
                    }
                }
                Ok(())
            }
            Self::HueSaturation {
                hue,
                saturation,
                lightness,
            } => {
                if !hue.is_finite() || !saturation.is_finite() || !lightness.is_finite() {
                    return Err(err("hue_saturation parameters must be finite".to_string()));
                }
                if hue.abs() > 360.0 {
                    return Err(err(format!(
                        "hue_saturation hue must be within [-360, 360] degrees, found {hue}"
                    )));
                }
                if saturation < 0.0 || saturation > 10.0 {
                    return Err(err(format!(
                        "hue_saturation saturation must be within [0, 10], found {saturation}"
                    )));
                }
                if !(-1.0..=1.0).contains(&lightness) {
                    return Err(err(format!(
                        "hue_saturation lightness must be within [-1, 1], found {lightness}"
                    )));
                }
                Ok(())
            }
            Self::Invert { amount } => {
                if !amount.is_finite() || !(0.0..=1.0).contains(&amount) {
                    return Err(err(format!(
                        "invert amount must be within [0, 1], found {amount}"
                    )));
                }
                Ok(())
            }
            Self::Sharpen { amount } => {
                if !amount.is_finite() || !(0.0..=100.0).contains(&amount) {
                    return Err(err(format!(
                        "sharpen amount must be within [0, 100], found {amount}"
                    )));
                }
                Ok(())
            }
            Self::UnsharpMask {
                amount,
                radius,
                threshold,
            } => {
                if !amount.is_finite() || amount < 0.0 || amount > 500.0 {
                    return Err(err(format!(
                        "unsharp_mask amount must be within [0, 500], found {amount}"
                    )));
                }
                if !radius.is_finite() || radius < 0.0 || radius > 128.0 {
                    return Err(err(format!(
                        "unsharp_mask radius must be finite and within [0, 128], found {radius}"
                    )));
                }
                if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
                    return Err(err(format!(
                        "unsharp_mask threshold must be within [0, 1], found {threshold}"
                    )));
                }
                Ok(())
            }
            Self::DropShadow {
                offset,
                radius,
                color: _,
                opacity,
            } => {
                if !offset[0].is_finite() || !offset[1].is_finite() {
                    return Err(err("drop_shadow offset must be finite".to_string()));
                }
                if !radius.is_finite() || radius < 0.0 || radius > 64.0 {
                    return Err(err(format!(
                        "drop_shadow radius must be finite and within [0, 64], found {radius}"
                    )));
                }
                if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
                    return Err(err(format!(
                        "drop_shadow opacity must be within [0, 1], found {opacity}"
                    )));
                }
                Ok(())
            }
            Self::Stroke {
                width,
                color: _,
                opacity,
            } => {
                if !width.is_finite() || width < 0.0 || width > 32.0 {
                    return Err(err(format!(
                        "stroke width must be finite and within [0, 32], found {width}"
                    )));
                }
                if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
                    return Err(err(format!(
                        "stroke opacity must be within [0, 1], found {opacity}"
                    )));
                }
                Ok(())
            }
            Self::FilmGrain { amount } => {
                if !amount.is_finite() || !(0.0..=1.0).contains(&amount) {
                    return Err(err(format!(
                        "film_grain amount must be finite and within [0, 1], found {amount}"
                    )));
                }
                Ok(())
            }
            Self::ChromaticAberration { strength } => {
                if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
                    return Err(err(format!(
                        "chromatic_aberration strength must be finite and within [0, 1], found {strength}"
                    )));
                }
                Ok(())
            }
            Self::TurbulentDisplace {
                frequency,
                octaves,
                persistence,
                amplitude_px,
                speed,
                ..
            } => rastr_ir::post::validate_turbulent_displace_params(
                frequency,
                octaves,
                persistence,
                amplitude_px,
                speed,
            )
            .map_err(err),
            Self::ZoomBlur {
                center,
                strength,
                samples,
            } => rastr_ir::post::validate_zoom_blur_params(center, strength, samples).map_err(err),
            Self::Swirl {
                center,
                radius,
                strength,
                angle_deg,
            } => rastr_ir::post::validate_swirl_params(center, radius, strength, angle_deg)
                .map_err(err),
            Self::CircularRipple {
                center,
                frequency,
                amplitude,
                phase,
                radius,
                falloff,
            } => rastr_ir::post::validate_circular_ripple_params(
                center, frequency, amplitude, phase, radius, falloff,
            )
            .map_err(err),
            Self::EdgeGlow {
                threshold,
                intensity,
                radius,
                ..
            } => {
                rastr_ir::post::validate_edge_glow_params(threshold, intensity, radius).map_err(err)
            }
            Self::ReplaceColor {
                tolerance,
                softness,
                ..
            } => rastr_ir::post::validate_replace_color_params(tolerance, softness).map_err(err),
            Self::Pixelate { block_size } => {
                rastr_ir::post::validate_pixelate_params(block_size).map_err(err)
            }
            Self::SpectralMap { phase, spread, mix } => {
                rastr_ir::post::validate_spectral_map_params(phase, spread, mix).map_err(err)
            }
            Self::RadialRays {
                center,
                intensity,
                decay,
                samples,
                threshold,
            } => rastr_ir::post::validate_radial_rays_params(
                center, intensity, decay, samples, threshold,
            )
            .map_err(err),
            Self::CustomShader {
                stage,
                ref path,
                params,
            } => {
                if stage != CustomShaderStage::Camera {
                    return Err(err(format!(
                        "custom_shader `stage: {}` is not valid in post_effects; use `stage: camera` here or declare a `custom_shader_3d` element shape for stage scene_3d",
                        stage.token()
                    )));
                }
                if path.trim().is_empty() || path.contains('\0') {
                    return Err(err(
                        "custom_shader path must be a non-empty path without NUL bytes".to_string(),
                    ));
                }
                for (group, slot) in params.iter().enumerate() {
                    for (channel, value) in slot.iter().enumerate() {
                        if !value.is_finite() {
                            return Err(err(format!(
                                "custom_shader params[{group}][{channel}] must be finite, found {value}"
                            )));
                        }
                    }
                }
                Ok(())
            }
        }
    }

    /// Returns true when the effect requires the software compositor path.
    #[must_use]
    pub fn requires_compositor(&self) -> bool {
        match self {
            Self::BoxBlur { radius } => *radius > 0,
            Self::ColorGrade { .. } => true,
            Self::PrimaryGrade { .. }
            | Self::Lut3D { .. }
            | Self::Curves { .. }
            | Self::HslQualifier { .. } => true,
            Self::MotionBlur { .. } => true,
            Self::GaussianBlur { radius } => *radius > 0.0,
            Self::Glow {
                radius, intensity, ..
            } => *radius > 0.0 || *intensity > 0.0,
            Self::HazeFlare { strength, .. } => *strength > 0.0,
            Self::HueSaturation { .. }
            | Self::Invert { .. }
            | Self::Sharpen { .. }
            | Self::UnsharpMask { .. }
            | Self::DropShadow { .. }
            | Self::Stroke { .. }
            | Self::FilmGrain { .. }
            | Self::ChromaticAberration { .. }
            | Self::TurbulentDisplace { .. }
            | Self::ZoomBlur { .. }
            | Self::Swirl { .. }
            | Self::CircularRipple { .. }
            | Self::EdgeGlow { .. }
            | Self::ReplaceColor { .. }
            | Self::Pixelate { .. }
            | Self::SpectralMap { .. }
            | Self::RadialRays { .. }
            | Self::CustomShader { .. } => true,
        }
    }
}

impl<'de> Deserialize<'de> for EffectSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_effect(&value).map_err(serde::de::Error::custom)
    }
}

fn parse_effect(value: &serde_yaml_ng::Value) -> Result<EffectSpec, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "effect must be a mapping with a `type` field".to_string())?;
    if let Some(type_name) = map
        .get(serde_yaml_ng::Value::String("type".to_string()))
        .and_then(serde_yaml_ng::Value::as_str)
    {
        let mut fields = map.clone();
        fields.remove(serde_yaml_ng::Value::String("type".to_string()));
        return parse_effect_fields(type_name, &fields);
    }
    if map.len() == 1 {
        let (key, inner) = map
            .iter()
            .next()
            .ok_or_else(|| "empty effect mapping".to_string())?;
        let name = key
            .as_str()
            .ok_or_else(|| "effect keys must be strings".to_string())?;
        let inner_map = inner
            .as_mapping()
            .ok_or_else(|| format!("effect `{name}` must map to a mapping"))?;
        return parse_effect_fields(name, inner_map);
    }
    Err("effect mapping must contain a `type` field or exactly one effect key".to_string())
}

fn parse_effect_fields(name: &str, map: &serde_yaml_ng::Mapping) -> Result<EffectSpec, String> {
    let normalized = name.to_ascii_lowercase();
    match normalized.as_str() {
        "box_blur" | "boxblur" => {
            reject_unknown(map, &["radius"])?;
            Ok(EffectSpec::BoxBlur {
                radius: required_u32(map, "radius")?,
            })
        }
        "gaussian_blur" | "gaussianblur" | "blur" => {
            reject_unknown(map, &["radius"])?;
            let radius = match get(map, "radius") {
                Some(value) => value
                    .as_f64()
                    .ok_or_else(|| "gaussian_blur `radius` must be a number".to_string())?,
                None => 2.0,
            };
            Ok(EffectSpec::GaussianBlur { radius })
        }
        "color_grade" | "colorgrade" => {
            reject_unknown(
                map,
                &[
                    "brightness",
                    "contrast",
                    "saturation",
                    "gamma",
                    "lift",
                    "gain",
                    "offset",
                ],
            )?;
            let has_legacy = get(map, "brightness").is_some()
                || get(map, "contrast").is_some()
                || get(map, "saturation").is_some();
            let gamma_is_vector =
                get(map, "gamma").is_some_and(|value| value.as_sequence().is_some());
            let has_wheels = get(map, "lift").is_some()
                || get(map, "gain").is_some()
                || get(map, "offset").is_some()
                || gamma_is_vector;
            if has_wheels {
                if has_legacy {
                    return Err(
                        "color_grade cannot mix legacy brightness/contrast/saturation with linear lift/gamma/gain/offset color wheels"
                            .to_string(),
                    );
                }
                Ok(EffectSpec::PrimaryGrade {
                    lift: optional_vec3(map, "lift", 0.0)?,
                    gamma: optional_vec3(map, "gamma", 1.0)?,
                    gain: optional_vec3(map, "gain", 1.0)?,
                    offset: optional_vec3(map, "offset", 0.0)?,
                })
            } else {
                Ok(EffectSpec::ColorGrade {
                    brightness: optional_f64(map, "brightness")?.unwrap_or(0.0),
                    contrast: optional_f64(map, "contrast")?.unwrap_or(1.0),
                    saturation: optional_f64(map, "saturation")?.unwrap_or(1.0),
                    gamma: optional_f64(map, "gamma")?.unwrap_or(1.0),
                })
            }
        }
        "primary_grade" | "primary_color_grade" | "lift_gamma_gain" | "color_wheels" => {
            reject_unknown(map, &["lift", "gamma", "gain", "offset"])?;
            Ok(EffectSpec::PrimaryGrade {
                lift: optional_vec3(map, "lift", 0.0)?,
                gamma: optional_vec3(map, "gamma", 1.0)?,
                gain: optional_vec3(map, "gain", 1.0)?,
                offset: optional_vec3(map, "offset", 0.0)?,
            })
        }
        "lut3d" | "cube_lut" | "lut" => {
            reject_unknown(map, &["path", "strength", "interpolation"])?;
            let path = get(map, "path")
                .ok_or_else(|| "lut3d requires a `path` field".to_string())?
                .as_str()
                .ok_or_else(|| "lut3d `path` must be a string".to_string())?
                .to_string();
            let strength = optional_f64(map, "strength")?.unwrap_or(1.0);
            let interpolation = match get(map, "interpolation") {
                None | Some(serde_yaml_ng::Value::Null) => LutInterpolation::Trilinear,
                Some(value) => {
                    let token = value.as_str().ok_or_else(|| {
                        "lut3d `interpolation` must be `trilinear` or `tetrahedral`".to_string()
                    })?;
                    LutInterpolation::parse_token(token).ok_or_else(|| {
                        format!(
                            "unknown lut3d interpolation `{token}`; expected `trilinear` or `tetrahedral`"
                        )
                    })?
                }
            };
            Ok(EffectSpec::Lut3D {
                path,
                strength,
                interpolation,
            })
        }
        "curves" | "color_curves" => {
            reject_unknown(map, &["rgb", "luma", "hue_vs_sat", "hue_vs_hue"])?;
            Ok(EffectSpec::Curves {
                rgb: optional_curve_points(map, "rgb")?,
                luma: optional_curve_points(map, "luma")?,
                hue_vs_sat: optional_curve_points(map, "hue_vs_sat")?,
                hue_vs_hue: optional_curve_points(map, "hue_vs_hue")?,
            })
        }
        "hsl_qualifier" | "hsl_key" | "chroma_key" => {
            reject_unknown(
                map,
                &[
                    "hue_center_deg",
                    "hue_range_deg",
                    "sat_min",
                    "sat_max",
                    "luma_min",
                    "luma_max",
                    "softness",
                    "matte_mode",
                ],
            )?;
            let require_f64 = |key: &str| -> Result<f64, String> {
                optional_f64(map, key)?.ok_or_else(|| format!("hsl_qualifier requires `{key}`"))
            };
            let hue_center_deg = require_f64("hue_center_deg")?;
            let hue_range_deg = require_f64("hue_range_deg")?;
            let sat_min = require_f64("sat_min")?;
            let sat_max = require_f64("sat_max")?;
            let luma_min = require_f64("luma_min")?;
            let luma_max = require_f64("luma_max")?;
            let softness = optional_f64(map, "softness")?.unwrap_or(0.0);
            let matte_mode = match get(map, "matte_mode") {
                None | Some(serde_yaml_ng::Value::Null) => QualifierMatteMode::Alpha,
                Some(value) => {
                    let token = value
                        .as_str()
                        .ok_or_else(|| "hsl_qualifier `matte_mode` must be a string".to_string())?;
                    QualifierMatteMode::parse_token(token).ok_or_else(|| {
                        format!(
                            "unknown hsl_qualifier matte_mode `{token}`; expected alpha, alpha_inverted, luma, or luma_inverted"
                        )
                    })?
                }
            };
            Ok(EffectSpec::HslQualifier {
                qualifier: HslQualifier {
                    hue_center_deg,
                    hue_range_deg,
                    sat_min,
                    sat_max,
                    luma_min,
                    luma_max,
                    softness,
                },
                matte_mode,
            })
        }
        "custom_shader" | "wgsl_shader" => {
            reject_unknown(map, &["stage", "path", "params"])?;
            let stage_text = get(map, "stage")
                .ok_or_else(|| {
                    "custom_shader requires a `stage` field (`camera` or `scene_3d`)".to_string()
                })?
                .as_str()
                .ok_or_else(|| "custom_shader `stage` must be a string".to_string())?;
            let stage = CustomShaderStage::parse(stage_text).ok_or_else(|| {
                format!(
                    "unknown custom_shader stage `{stage_text}`; expected `camera` or `scene_3d`"
                )
            })?;
            let path = get(map, "path")
                .ok_or_else(|| "custom_shader requires a `path` field".to_string())?
                .as_str()
                .ok_or_else(|| "custom_shader `path` must be a string".to_string())?
                .to_string();
            let params = parse_custom_shader_params(map)?;
            Ok(EffectSpec::CustomShader {
                stage,
                path,
                params,
            })
        }
        "motion_blur" | "motionblur" => {
            reject_unknown(map, &["samples", "shutter_angle"])?;
            Ok(EffectSpec::MotionBlur {
                samples: required_u32(map, "samples")?,
                shutter_angle: optional_f64(map, "shutter_angle")?.unwrap_or(180.0),
            })
        }
        "glow" | "bloom" => {
            reject_unknown(
                map,
                &[
                    "threshold",
                    "radius",
                    "intensity",
                    "color",
                    "exposure",
                    "softness",
                    "falloff",
                ],
            )?;
            let threshold = optional_f64(map, "threshold")?.unwrap_or(0.5);
            let radius = optional_f64(map, "radius")?.unwrap_or(4.0);
            let intensity = match optional_f64(map, "intensity")? {
                Some(value) => value,
                None => optional_f64(map, "exposure")?.unwrap_or(1.0),
            };
            let color = match get(map, "color") {
                None | Some(serde_yaml_ng::Value::Null) => None,
                Some(value) => {
                    let text = value
                        .as_str()
                        .ok_or_else(|| "glow `color` must be a `#rrggbb` string".to_string())?;
                    Some(
                        crate::spec::parse_color("effect.glow.color", text)
                            .map_err(|error| error.to_string())?,
                    )
                }
            };
            // `softness` and `falloff` are accepted for Keyflow compatibility
            // and folded into the glow kernel/intensity deterministically.
            let softness = optional_f64(map, "softness")?.unwrap_or(0.0);
            let falloff = optional_f64(map, "falloff")?.unwrap_or(0.0);
            if !softness.is_finite() || !(0.0..=1.0).contains(&softness) {
                return Err("glow `softness` must be within [0, 1]".to_string());
            }
            if !falloff.is_finite() || !(0.0..=1.0).contains(&falloff) {
                return Err("glow `falloff` must be within [0, 1]".to_string());
            }
            Ok(EffectSpec::Glow {
                threshold,
                softness,
                radius,
                intensity,
                color,
            })
        }
        "haze_flare" => {
            reject_unknown(
                map,
                &[
                    "type",
                    "strength",
                    "reflection",
                    "tint_r",
                    "tint_g",
                    "tint_b",
                    "spillage",
                    "softness",
                    "reach",
                    "exposure",
                    "reflection_exposure",
                ],
            )?;
            let strength = optional_f64(map, "strength")?.unwrap_or(0.45);
            let reflection = match get(map, "reflection") {
                None | Some(serde_yaml_ng::Value::Null) => true,
                Some(value) => value
                    .as_bool()
                    .ok_or_else(|| "haze_flare `reflection` must be a boolean".to_string())?,
            };
            let tint_r = optional_f64(map, "tint_r")?.unwrap_or(0.98);
            let tint_g = optional_f64(map, "tint_g")?.unwrap_or(0.98);
            let tint_b = optional_f64(map, "tint_b")?.unwrap_or(0.98);
            let spillage = optional_f64(map, "spillage")?.unwrap_or(0.5);
            let softness = optional_f64(map, "softness")?.unwrap_or(0.65);
            let reach = optional_f64(map, "reach")?.unwrap_or(0.5);
            let exposure = optional_f64(map, "exposure")?.unwrap_or(-1.0);
            let reflection_exposure = optional_f64(map, "reflection_exposure")?.unwrap_or(0.0);
            Ok(EffectSpec::HazeFlare {
                strength,
                reflection,
                tint_r,
                tint_g,
                tint_b,
                spillage,
                softness,
                reach,
                exposure,
                reflection_exposure,
            })
        }
        "hue_saturation" | "huesaturation" => {
            reject_unknown(map, &["hue", "saturation", "lightness"])?;
            Ok(EffectSpec::HueSaturation {
                hue: optional_f64(map, "hue")?.unwrap_or(0.0),
                saturation: optional_f64(map, "saturation")?.unwrap_or(1.0),
                lightness: optional_f64(map, "lightness")?.unwrap_or(0.0),
            })
        }
        "invert" => {
            reject_unknown(map, &["amount"])?;
            Ok(EffectSpec::Invert {
                amount: optional_f64(map, "amount")?.unwrap_or(1.0),
            })
        }
        "film_grain" | "grain" => {
            reject_unknown(map, &["amount"])?;
            Ok(EffectSpec::FilmGrain {
                amount: optional_f64(map, "amount")?.unwrap_or(0.08),
            })
        }
        "chromatic_aberration" | "chromatic" => {
            reject_unknown(map, &["strength", "amount"])?;
            let strength = match optional_f64(map, "strength")? {
                Some(value) => value,
                None => optional_f64(map, "amount")?.unwrap_or(0.012),
            };
            Ok(EffectSpec::ChromaticAberration { strength })
        }
        "turbulent_displace" => {
            reject_unknown(
                map,
                &[
                    "seed",
                    "frequency",
                    "octaves",
                    "persistence",
                    "amplitude_px",
                    "speed",
                ],
            )?;
            let seed = required_u64_strict(map, "seed")?;
            let frequency = required_f64_strict(map, "frequency")?;
            let octaves = required_u32_strict(map, "octaves")?;
            let persistence = optional_f64(map, "persistence")?.unwrap_or(0.5);
            let amplitude_px = optional_f64(map, "amplitude_px")?.unwrap_or(12.0);
            let speed = optional_f64(map, "speed")?.unwrap_or(0.0);
            Ok(EffectSpec::TurbulentDisplace {
                seed,
                frequency,
                octaves,
                persistence,
                amplitude_px,
                speed,
            })
        }
        "zoom_blur" | "zoomblur" => {
            reject_unknown(map, &["center", "strength", "samples"])?;
            let center = optional_unit_vec2(map, "center", [0.5, 0.5])?;
            let strength = optional_f64(map, "strength")?.unwrap_or(0.25);
            let samples = match get(map, "samples") {
                None | Some(serde_yaml_ng::Value::Null) => 16,
                Some(_) => required_u32_strict(map, "samples")?,
            };
            Ok(EffectSpec::ZoomBlur {
                center,
                strength,
                samples,
            })
        }
        "swirl" => {
            reject_unknown(map, &["center", "radius", "strength", "angle_deg"])?;
            let center = optional_unit_vec2(map, "center", [0.5, 0.5])?;
            let radius = optional_f64(map, "radius")?.unwrap_or(128.0);
            let strength = optional_f64(map, "strength")?.unwrap_or(1.0);
            let angle_deg = optional_f64(map, "angle_deg")?.unwrap_or(90.0);
            Ok(EffectSpec::Swirl {
                center,
                radius,
                strength,
                angle_deg,
            })
        }
        "circular_ripple" | "circularripple" => {
            reject_unknown(
                map,
                &[
                    "center",
                    "frequency",
                    "amplitude",
                    "phase",
                    "radius",
                    "falloff",
                ],
            )?;
            let center = optional_unit_vec2(map, "center", [0.5, 0.5])?;
            let frequency = optional_f64(map, "frequency")?.unwrap_or(4.0);
            let amplitude = optional_f64(map, "amplitude")?.unwrap_or(8.0);
            let phase = optional_f64(map, "phase")?.unwrap_or(0.0);
            let radius = optional_f64(map, "radius")?.unwrap_or(256.0);
            let falloff = optional_f64(map, "falloff")?.unwrap_or(0.25);
            Ok(EffectSpec::CircularRipple {
                center,
                frequency,
                amplitude,
                phase,
                radius,
                falloff,
            })
        }
        "edge_glow" | "edgeglow" => {
            reject_unknown(map, &["color", "threshold", "intensity", "radius"])?;
            let color = optional_color_rgb(map, "color", [255, 255, 255])?;
            let threshold = optional_f64(map, "threshold")?.unwrap_or(0.05);
            let intensity = optional_f64(map, "intensity")?.unwrap_or(1.0);
            let radius = optional_f64(map, "radius")?.unwrap_or(4.0);
            Ok(EffectSpec::EdgeGlow {
                color,
                threshold,
                intensity,
                radius,
            })
        }
        "replace_color" | "replacecolor" => {
            reject_unknown(map, &["target_color", "new_color", "tolerance", "softness"])?;
            let target_color = optional_color_rgb(map, "target_color", [0, 0, 0])?;
            let new_color = optional_color_rgb(map, "new_color", [255, 255, 255])?;
            let tolerance = optional_f64(map, "tolerance")?.unwrap_or(0.15);
            let softness = optional_f64(map, "softness")?.unwrap_or(0.1);
            Ok(EffectSpec::ReplaceColor {
                target_color,
                new_color,
                tolerance,
                softness,
            })
        }
        "pixelate" => {
            reject_unknown(map, &["block_size"])?;
            Ok(EffectSpec::Pixelate {
                block_size: required_u32_strict(map, "block_size")?,
            })
        }
        "spectral_map" | "spectralmap" => {
            reject_unknown(map, &["phase", "spread", "mix"])?;
            let phase = optional_f64(map, "phase")?.unwrap_or(0.0);
            let spread = optional_f64(map, "spread")?.unwrap_or(1.0);
            let mix = optional_f64(map, "mix")?.unwrap_or(1.0);
            Ok(EffectSpec::SpectralMap { phase, spread, mix })
        }
        "radial_rays" | "radialrays" => {
            reject_unknown(
                map,
                &["center", "intensity", "decay", "samples", "threshold"],
            )?;
            let center = optional_unit_vec2(map, "center", [0.5, 0.5])?;
            let intensity = optional_f64(map, "intensity")?.unwrap_or(1.0);
            let decay = optional_f64(map, "decay")?.unwrap_or(0.9);
            let samples = match get(map, "samples") {
                None | Some(serde_yaml_ng::Value::Null) => 24,
                Some(_) => required_u32_strict(map, "samples")?,
            };
            let threshold = optional_f64(map, "threshold")?.unwrap_or(0.6);
            Ok(EffectSpec::RadialRays {
                center,
                intensity,
                decay,
                samples,
                threshold,
            })
        }
        "sharpen" => {
            reject_unknown(map, &["amount"])?;
            Ok(EffectSpec::Sharpen {
                amount: optional_f64(map, "amount")?.unwrap_or(50.0),
            })
        }
        "unsharp_mask" | "unsharp" => {
            reject_unknown(map, &["amount", "radius", "threshold"])?;
            Ok(EffectSpec::UnsharpMask {
                amount: optional_f64(map, "amount")?.unwrap_or(100.0),
                radius: optional_f64(map, "radius")?.unwrap_or(1.5),
                threshold: optional_f64(map, "threshold")?.unwrap_or(0.0),
            })
        }
        "drop_shadow" | "dropshadow" => {
            reject_unknown(map, &["offset", "radius", "color", "opacity"])?;
            let offset = match get(map, "offset") {
                None => [0.0, 4.0],
                Some(value) => {
                    let items = value
                        .as_sequence()
                        .ok_or_else(|| "drop_shadow `offset` must be [dx, dy]".to_string())?;
                    if items.len() != 2 {
                        return Err("drop_shadow `offset` must have 2 numbers".to_string());
                    }
                    [
                        items[0]
                            .as_f64()
                            .ok_or_else(|| "drop_shadow offset[0] must be a number".to_string())?,
                        items[1]
                            .as_f64()
                            .ok_or_else(|| "drop_shadow offset[1] must be a number".to_string())?,
                    ]
                }
            };
            let radius = optional_f64(map, "radius")?.unwrap_or(4.0);
            let color = match get(map, "color") {
                None | Some(serde_yaml_ng::Value::Null) => Rgb([0, 0, 0]),
                Some(value) => {
                    let text = value.as_str().ok_or_else(|| {
                        "drop_shadow `color` must be a `#rrggbb` string".to_string()
                    })?;
                    crate::spec::parse_color("effect.drop_shadow.color", text)
                        .map_err(|error| error.to_string())?
                }
            };
            let opacity = optional_f64(map, "opacity")?.unwrap_or(0.6);
            Ok(EffectSpec::DropShadow {
                offset,
                radius,
                color,
                opacity,
            })
        }
        "stroke" => {
            reject_unknown(map, &["width", "color", "opacity"])?;
            let width = optional_f64(map, "width")?.unwrap_or(2.0);
            let color = match get(map, "color") {
                None | Some(serde_yaml_ng::Value::Null) => Rgb([255, 255, 255]),
                Some(value) => {
                    let text = value
                        .as_str()
                        .ok_or_else(|| "stroke `color` must be a `#rrggbb` string".to_string())?;
                    crate::spec::parse_color("effect.stroke.color", text)
                        .map_err(|error| error.to_string())?
                }
            };
            let opacity = optional_f64(map, "opacity")?.unwrap_or(1.0);
            Ok(EffectSpec::Stroke {
                width,
                color,
                opacity,
            })
        }
        other => Err(format!(
            "unknown effect `{other}`; expected box_blur, gaussian_blur, glow, color_grade, primary_grade, lut3d, curves, hsl_qualifier, hue_saturation, invert, sharpen, unsharp_mask, drop_shadow, stroke, motion_blur, film_grain, chromatic_aberration, turbulent_displace, zoom_blur, swirl, circular_ripple, edge_glow, replace_color, pixelate, spectral_map, or radial_rays"
        )),
    }
}

pub(crate) fn parse_custom_shader_params(
    map: &serde_yaml_ng::Mapping,
) -> Result<[[f64; 4]; 4], String> {
    let Some(value) = get(map, "params") else {
        return Ok([[0.0_f64; 4]; 4]);
    };
    if matches!(value, serde_yaml_ng::Value::Null) {
        return Ok([[0.0_f64; 4]; 4]);
    }
    let items = value.as_sequence().ok_or_else(|| {
        "custom shader `params` must be a list of up to 4 [x, y, z, w] vec4s".to_string()
    })?;
    if items.len() > 4 {
        return Err(format!(
            "custom shader `params` accepts at most 4 vec4 slots, found {}",
            items.len()
        ));
    }
    let mut params = [[0.0_f64; 4]; 4];
    for (group, item) in items.iter().enumerate() {
        let slot = item
            .as_sequence()
            .ok_or_else(|| format!("custom shader `params[{group}]` must be a 4-number vec4"))?;
        if slot.len() != 4 {
            return Err(format!(
                "custom shader `params[{group}]` must have exactly 4 numbers, found {}",
                slot.len()
            ));
        }
        for (channel, value) in slot.iter().enumerate() {
            params[group][channel] = value.as_f64().ok_or_else(|| {
                format!("custom shader `params[{group}][{channel}]` must be a number")
            })?;
        }
    }
    Ok(params)
}

fn reject_unknown(map: &serde_yaml_ng::Mapping, allowed: &[&str]) -> Result<(), String> {
    for key in map.keys() {
        let Some(name) = key.as_str() else {
            return Err("effect keys must be strings".to_string());
        };
        if !allowed.contains(&name) {
            return Err(format!(
                "unknown effect field `{name}`; expected one of: {}",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

fn get<'a>(map: &'a serde_yaml_ng::Mapping, key: &str) -> Option<&'a serde_yaml_ng::Value> {
    map.get(serde_yaml_ng::Value::String(key.to_string()))
}

fn required_u32(map: &serde_yaml_ng::Mapping, key: &str) -> Result<u32, String> {
    get(map, key)
        .ok_or_else(|| format!("missing required field `{key}`"))?
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| format!("field `{key}` must be a u32"))
}

fn required_u64_strict(map: &serde_yaml_ng::Mapping, key: &str) -> Result<u64, String> {
    get(map, key)
        .ok_or_else(|| format!("missing required field `{key}`"))?
        .as_u64()
        .ok_or_else(|| format!("field `{key}` must be a non-negative integer (u64)"))
}

fn required_f64_strict(map: &serde_yaml_ng::Mapping, key: &str) -> Result<f64, String> {
    match optional_f64(map, key)? {
        Some(value) => Ok(value),
        None => Err(format!("missing required field `{key}`")),
    }
}

fn required_u32_strict(map: &serde_yaml_ng::Mapping, key: &str) -> Result<u32, String> {
    let raw = get(map, key)
        .ok_or_else(|| format!("missing required field `{key}`"))?
        .as_u64()
        .ok_or_else(|| format!("field `{key}` must be a non-negative integer (u32)"))?;
    u32::try_from(raw).map_err(|_| format!("field `{key}` must be within u32 range"))
}

fn optional_f64(map: &serde_yaml_ng::Mapping, key: &str) -> Result<Option<f64>, String> {
    match get(map, key) {
        None => Ok(None),
        Some(value) => {
            Ok(Some(value.as_f64().ok_or_else(|| {
                format!("field `{key}` must be a number")
            })?))
        }
    }
}

fn optional_unit_vec2(
    map: &serde_yaml_ng::Mapping,
    key: &str,
    default: [f64; 2],
) -> Result<[f64; 2], String> {
    let Some(value) = get(map, key) else {
        return Ok(default);
    };
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("field `{key}` must be a [x, y] list"))?;
    if items.len() != 2 {
        return Err(format!(
            "field `{key}` must be a 2-element [x, y] list, found {} elements",
            items.len()
        ));
    }
    let x = items[0]
        .as_f64()
        .ok_or_else(|| format!("field `{key}[0]` must be a number"))?;
    let y = items[1]
        .as_f64()
        .ok_or_else(|| format!("field `{key}[1]` must be a number"))?;
    Ok([x, y])
}

fn optional_color_rgb(
    map: &serde_yaml_ng::Mapping,
    key: &str,
    default: [u8; 3],
) -> Result<[u8; 3], String> {
    match get(map, key) {
        None | Some(serde_yaml_ng::Value::Null) => Ok(default),
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| format!("`{key}` must be a `#rrggbb` string"))?;
            crate::spec::parse_color(&format!("effect.{key}"), text)
                .map(|rgb| rgb.0)
                .map_err(|error| error.to_string())
        }
    }
}

fn optional_vec3(
    map: &serde_yaml_ng::Mapping,
    key: &str,
    default: f64,
) -> Result<[f64; 3], String> {
    let Some(value) = get(map, key) else {
        return Ok([default; 3]);
    };
    if let Some(values) = value.as_sequence() {
        if values.len() != 3 {
            return Err(format!(
                "field `{key}` must be a number or a 3-element [r, g, b] list, found {} elements",
                values.len()
            ));
        }
        let mut out = [0.0_f64; 3];
        for (index, item) in values.iter().enumerate() {
            out[index] = item
                .as_f64()
                .ok_or_else(|| format!("field `{key}[{index}]` must be a number"))?;
        }
        return Ok(out);
    }
    if let Some(scalar) = value.as_f64() {
        return Ok([scalar; 3]);
    }
    Err(format!(
        "field `{key}` must be a number or a 3-element [r, g, b] list"
    ))
}

fn optional_curve_points(map: &serde_yaml_ng::Mapping, key: &str) -> Result<Vec<[f64; 2]>, String> {
    let Some(value) = get(map, key) else {
        return Ok(Vec::new());
    };
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("field `{key}` must be a list of [x, y] control points"))?;
    if items.is_empty() {
        return Err(format!(
            "field `{key}` must contain at least 2 control points, found 0"
        ));
    }
    let mut points = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let pair = item
            .as_sequence()
            .ok_or_else(|| format!("field `{key}[{index}]` must be an [x, y] pair"))?;
        if pair.len() != 2 {
            return Err(format!(
                "field `{key}[{index}]` must have exactly 2 numbers, found {}",
                pair.len()
            ));
        }
        let x = pair[0]
            .as_f64()
            .ok_or_else(|| format!("field `{key}[{index}][0]` must be a number"))?;
        let y = pair[1]
            .as_f64()
            .ok_or_else(|| format!("field `{key}[{index}][1]` must be a number"))?;
        points.push([x, y]);
    }
    Ok(points)
}

/// Blend modes used when compositing source pixels over destination pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    /// Source-over (Porter-Duff normal).
    Normal,
    /// Multiplicative blend `dst * src`.
    Multiply,
    /// Screen blend `1 - (1 - src)(1 - dst)`.
    Screen,
    /// Additive blend `min(1, src + dst)`.
    Add,
    /// Overlay: multiply dark halves, screen light halves.
    Overlay,
    /// Absolute difference `|src - dst|`.
    Difference,
}

impl BlendMode {
    /// Parses a blend mode name (strict lowercase snake_case).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "normal" => Ok(Self::Normal),
            "multiply" => Ok(Self::Multiply),
            "screen" => Ok(Self::Screen),
            "add" => Ok(Self::Add),
            "overlay" => Ok(Self::Overlay),
            "difference" => Ok(Self::Difference),
            other => Err(format!(
                "unknown blend mode `{other}`; expected normal, multiply, screen, add, overlay, or difference"
            )),
        }
    }

    /// Blends normalized `src` over `dst` (`[0, 1]` channels) with source alpha.
    #[must_use]
    pub fn blend_channel(self, src: f64, dst: f64) -> f64 {
        match self {
            Self::Normal => src,
            Self::Multiply => src * dst,
            Self::Screen => 1.0 - (1.0 - src) * (1.0 - dst),
            Self::Add => (src + dst).min(1.0),
            Self::Overlay => {
                if dst < 0.5 {
                    2.0 * src * dst
                } else {
                    1.0 - 2.0 * (1.0 - src) * (1.0 - dst)
                }
            }
            Self::Difference => (src - dst).abs(),
        }
    }
}

pub use crate::camera_optics::{linear_to_srgb, srgb_to_linear};

/// Returns true when an effect chain is empty or all no-ops.
#[must_use]
pub fn effects_are_noop(effects: &[EffectSpec]) -> bool {
    effects.iter().all(|effect| match effect {
        EffectSpec::BoxBlur { radius } => *radius == 0,
        EffectSpec::ColorGrade {
            brightness,
            contrast,
            saturation,
            gamma,
        } => {
            brightness.abs() < 1e-12
                && (contrast - 1.0).abs() < 1e-12
                && (saturation - 1.0).abs() < 1e-12
                && (gamma - 1.0).abs() < 1e-12
        }
        EffectSpec::PrimaryGrade {
            lift,
            gamma,
            gain,
            offset,
        } => {
            lift.iter().all(|value| value.abs() < 1e-12)
                && gamma.iter().all(|value| (value - 1.0).abs() < 1e-12)
                && gain.iter().all(|value| (value - 1.0).abs() < 1e-12)
                && offset.iter().all(|value| value.abs() < 1e-12)
        }
        EffectSpec::Lut3D { .. } | EffectSpec::Curves { .. } => false,
        EffectSpec::HslQualifier { .. } => false,
        EffectSpec::MotionBlur { samples, .. } => *samples <= 1,
        EffectSpec::GaussianBlur { radius } => *radius <= 0.0,
        EffectSpec::Glow {
            radius, intensity, ..
        } => *radius <= 0.0 || *intensity <= 0.0,
        EffectSpec::HazeFlare { strength, .. } => *strength <= 0.0,
        EffectSpec::HueSaturation {
            hue,
            saturation,
            lightness,
        } => hue.abs() < 1e-12 && (saturation - 1.0).abs() < 1e-12 && lightness.abs() < 1e-12,
        EffectSpec::Invert { amount } => *amount <= 0.0,
        EffectSpec::Sharpen { amount } => *amount <= 0.0,
        EffectSpec::UnsharpMask { amount, .. } => *amount <= 0.0,
        EffectSpec::DropShadow { opacity, .. } => *opacity <= 0.0,
        EffectSpec::Stroke { width, opacity, .. } => *width <= 0.0 || *opacity <= 0.0,
        EffectSpec::FilmGrain { amount } => *amount <= 0.0,
        EffectSpec::ChromaticAberration { strength } => *strength <= 0.0,
        EffectSpec::TurbulentDisplace { amplitude_px, .. } => *amplitude_px <= 0.0,
        EffectSpec::ZoomBlur { strength, .. } => *strength <= 0.0,
        EffectSpec::Swirl {
            radius,
            strength,
            angle_deg,
            ..
        } => *radius <= 0.0 || *strength == 0.0 || *angle_deg == 0.0,
        EffectSpec::CircularRipple {
            amplitude, radius, ..
        } => *amplitude <= 0.0 || *radius <= 0.0,
        EffectSpec::EdgeGlow { intensity, .. } => *intensity <= 0.0,
        EffectSpec::ReplaceColor {
            tolerance,
            softness,
            ..
        } => *tolerance <= 0.0 && *softness <= 0.0,
        EffectSpec::Pixelate { block_size } => *block_size <= 1,
        EffectSpec::SpectralMap { mix, .. } => *mix <= 0.0,
        EffectSpec::RadialRays { intensity, .. } => *intensity <= 0.0,
        EffectSpec::CustomShader { .. } => false,
    })
}

/// Deterministic sub-frame sample times in `[frame - shutter, frame]`.
///
/// With `samples == 1` returns exactly `[frame]` so the unblurred path is
/// bit-identical. Otherwise samples are evenly spaced including both endpoints,
/// where `shutter` is `shutter_angle / 360` frames.
#[must_use]
pub fn motion_blur_sample_times(frame: f64, samples: u32, shutter_angle: f64) -> Vec<f64> {
    if samples <= 1 {
        return vec![frame];
    }
    let shutter_frames = (shutter_angle / 360.0).clamp(0.0, 1.0);
    let mut times = Vec::with_capacity(samples as usize);
    for index in 0..samples {
        let fraction = index as f64 / (samples - 1) as f64;
        times.push(frame - shutter_frames * (1.0 - fraction));
    }
    times
}

/// Separable box blur over a packed RGB buffer. Horizontal pass then vertical.
pub fn apply_box_blur(
    rgb: &mut [u8],
    width: u32,
    height: u32,
    radius: u32,
) -> Result<(), CompileError> {
    if radius == 0 {
        return Ok(());
    }
    let (w, h) = buffer_dims(rgb, width, height, "box_blur")?;
    let radius = usize::try_from(radius).map_err(|_| CompileError::InvalidEffect {
        id: "<buffer>".to_string(),
        message: "box_blur radius does not fit usize".to_string(),
    })?;
    if radius == 0 || w == 0 || h == 0 {
        return Ok(());
    }
    // Horizontal pass: average each row window, edge-clamped.
    let mut temp = vec![0_u8; rgb.len()];
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0_u32; 3];
            let mut count = 0_u32;
            let start = x.saturating_sub(radius);
            let end = (x + radius).min(w - 1);
            for sx in start..=end {
                let index = (y * w + sx) * 3;
                for channel in 0..3 {
                    sum[channel] += u32::from(rgb[index + channel]);
                }
                count += 1;
            }
            let out_index = (y * w + x) * 3;
            for channel in 0..3 {
                temp[out_index + channel] = average(sum[channel], count);
            }
        }
    }
    // Vertical pass: average each column window, edge-clamped.
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0_u32; 3];
            let mut count = 0_u32;
            let start = y.saturating_sub(radius);
            let end = (y + radius).min(h - 1);
            for sy in start..=end {
                let index = (sy * w + x) * 3;
                for channel in 0..3 {
                    sum[channel] += u32::from(temp[index + channel]);
                }
                count += 1;
            }
            let out_index = (y * w + x) * 3;
            for channel in 0..3 {
                rgb[out_index + channel] = average(sum[channel], count);
            }
        }
    }
    Ok(())
}

fn average(sum: u32, count: u32) -> u8 {
    let rounded = sum
        .checked_add(count / 2)
        .and_then(|v| v.checked_div(count.max(1)))
        .unwrap_or(0);
    u8::try_from(rounded.min(255)).unwrap_or(255)
}

/// Grades a single normalized RGB pixel (`[0, 1]` channels).
#[must_use]
pub fn grade_rgb_f64(
    rgb: [f64; 3],
    brightness: f64,
    contrast: f64,
    saturation: f64,
    gamma: f64,
) -> [f64; 3] {
    let mut r = rgb[0];
    let mut g = rgb[1];
    let mut b = rgb[2];
    // Contrast around 0.5, then lift/gain brightness.
    r = (r - 0.5) * contrast + 0.5 + brightness;
    g = (g - 0.5) * contrast + 0.5 + brightness;
    b = (b - 0.5) * contrast + 0.5 + brightness;
    // Saturation via luma (Rec.709 weights).
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    r = luma + (r - luma) * saturation;
    g = luma + (g - luma) * saturation;
    b = luma + (b - luma) * saturation;
    let inv_gamma = if gamma > 0.0 { 1.0 / gamma } else { 1.0 };
    let apply_gamma = |value: f64| -> f64 {
        let clamped = value.clamp(0.0, 1.0);
        if (inv_gamma - 1.0).abs() < 1e-12 {
            clamped
        } else {
            pow_f64(clamped, inv_gamma)
        }
    };
    [apply_gamma(r), apply_gamma(g), apply_gamma(b)]
}

/// Applies a brightness/contrast/saturation/gamma grade to a packed RGB buffer.
pub fn apply_color_grade(
    rgb: &mut [u8],
    width: u32,
    height: u32,
    brightness: f64,
    contrast: f64,
    saturation: f64,
    gamma: f64,
) -> Result<(), CompileError> {
    let _ = buffer_dims(rgb, width, height, "color_grade")?;
    for pixel in rgb.chunks_exact_mut(3) {
        let input = [
            f64::from(pixel[0]) / 255.0,
            f64::from(pixel[1]) / 255.0,
            f64::from(pixel[2]) / 255.0,
        ];
        let graded = grade_rgb_f64(input, brightness, contrast, saturation, gamma);
        for channel in 0..3 {
            let scaled = (graded[channel] * 255.0).round();
            pixel[channel] = if scaled.is_finite() {
                scaled.clamp(0.0, 255.0) as u8
            } else {
                0
            };
        }
    }
    Ok(())
}

/// Separable box blur over premultiplied RGBA pixels with transparent
/// out-of-bounds pixels. Returns an error if the buffer length mismatches.
pub fn box_blur_premultiplied(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    radius: u32,
) -> Result<(), CompileError> {
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: "box_blur: region dimensions overflow".to_string(),
        })?;
    if pixels.len() != expected {
        return Err(CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: format!(
                "box_blur: buffer length {} does not match {width}x{height}",
                pixels.len()
            ),
        });
    }
    if radius == 0 || width == 0 || height == 0 {
        return Ok(());
    }
    let r = usize::try_from(radius).map_err(|_| CompileError::InvalidEffect {
        id: "<buffer>".to_string(),
        message: "box_blur: radius does not fit usize".to_string(),
    })?;
    let window = (2 * r + 1) as f64;
    let mut temp = vec![[0.0_f64; 4]; pixels.len()];
    // Horizontal pass (transparent outside region).
    for y in 0..height {
        for x in 0..width {
            let mut sum = [0.0_f64; 4];
            let start = x.saturating_sub(r);
            let end = (x + r).min(width - 1);
            for sx in start..=end {
                let pixel = pixels[y * width + sx];
                for channel in 0..4 {
                    sum[channel] += pixel[channel];
                }
            }
            for channel in 0..4 {
                temp[y * width + x][channel] = sum[channel] / window;
            }
        }
    }
    // Vertical pass.
    for y in 0..height {
        for x in 0..width {
            let mut sum = [0.0_f64; 4];
            let start = y.saturating_sub(r);
            let end = (y + r).min(height - 1);
            for sy in start..=end {
                let pixel = temp[sy * width + x];
                for channel in 0..4 {
                    sum[channel] += pixel[channel];
                }
            }
            for channel in 0..4 {
                pixels[y * width + x][channel] = sum[channel] / window;
            }
        }
    }
    Ok(())
}

/// Applies a color grade directly to premultiplied RGBA pixels, preserving
/// alpha and re-premultiplying the graded color.
pub fn apply_color_grade_premultiplied(
    pixels: &mut [[f64; 4]],
    brightness: f64,
    contrast: f64,
    saturation: f64,
    gamma: f64,
) {
    for pixel in pixels {
        let alpha = pixel[3];
        if alpha <= 0.0 {
            continue;
        }
        let color = [pixel[0] / alpha, pixel[1] / alpha, pixel[2] / alpha];
        let graded = grade_rgb_f64(color, brightness, contrast, saturation, gamma);
        pixel[0] = graded[0] * alpha;
        pixel[1] = graded[1] * alpha;
        pixel[2] = graded[2] * alpha;
    }
}

/// Applies any non-motion-blur effect in place.
pub fn apply_effect(
    rgb: &mut [u8],
    width: u32,
    height: u32,
    effect: &EffectSpec,
) -> Result<(), CompileError> {
    match effect {
        EffectSpec::BoxBlur { radius } => apply_box_blur(rgb, width, height, *radius),
        EffectSpec::ColorGrade {
            brightness,
            contrast,
            saturation,
            gamma,
        } => apply_color_grade(
            rgb,
            width,
            height,
            *brightness,
            *contrast,
            *saturation,
            *gamma,
        ),
        EffectSpec::MotionBlur { .. } => Err(CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: "motion_blur requires the compositor motion-blur pass".to_string(),
        }),
        other => {
            // Convert packed RGB to a single-alpha RGBA buffer, run the shared
            // RGBA implementation, and write RGB back.
            let (w, h) = buffer_dims(rgb, width, height, "effect")?;
            let mut rgba: Vec<[f64; 4]> = rgb
                .chunks_exact(3)
                .map(|pixel| {
                    [
                        f64::from(pixel[0]) / 255.0,
                        f64::from(pixel[1]) / 255.0,
                        f64::from(pixel[2]) / 255.0,
                        1.0,
                    ]
                })
                .collect();
            apply_rgba_effect(&mut rgba, w, h, other)?;
            for (pixel, value) in rgb.chunks_exact_mut(3).zip(rgba.iter()) {
                for channel in 0..3 {
                    let scaled = (value[channel].clamp(0.0, 1.0) * 255.0).round();
                    pixel[channel] = if scaled.is_finite() {
                        scaled.clamp(0.0, 255.0) as u8
                    } else {
                        0
                    };
                }
            }
            Ok(())
        }
    }
}

/// Applies a single effect in place to premultiplied RGBA pixels.
///
/// This is the shared implementation used for both layer buffers and
/// full-frame global post effects. BoxBlur/ColorGrade/MotionBlur keep their
/// dedicated paths; new effects dispatch here.
pub fn apply_rgba_effect(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    effect: &EffectSpec,
) -> Result<(), CompileError> {
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: "effect: region dimensions overflow".to_string(),
        })?;
    if pixels.len() != expected {
        return Err(CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: format!(
                "effect: buffer length {} does not match {width}x{height}",
                pixels.len()
            ),
        });
    }
    match effect {
        EffectSpec::BoxBlur { radius } => box_blur_premultiplied(pixels, width, height, *radius),
        EffectSpec::ColorGrade {
            brightness,
            contrast,
            saturation,
            gamma,
        } => {
            apply_color_grade_premultiplied(pixels, *brightness, *contrast, *saturation, *gamma);
            Ok(())
        }
        EffectSpec::GaussianBlur { radius } => {
            gaussian_blur_premultiplied(pixels, width, height, *radius)
        }
        EffectSpec::Glow {
            threshold,
            softness,
            radius,
            intensity,
            color,
        } => apply_glow(
            pixels, width, height, *threshold, *softness, *radius, *intensity, *color,
        ),
        EffectSpec::HazeFlare {
            strength,
            reflection,
            tint_r,
            tint_g,
            tint_b,
            spillage,
            softness,
            reach,
            exposure,
            reflection_exposure,
        } => {
            apply_haze_flare(
                pixels,
                width,
                height,
                crate::effects::HazeFlareParams {
                    strength: *strength,
                    reflection: *reflection,
                    tint: [*tint_r, *tint_g, *tint_b],
                    spillage: *spillage,
                    softness: *softness,
                    reach: *reach,
                    exposure: *exposure,
                    reflection_exposure: *reflection_exposure,
                },
            );
            Ok(())
        }
        EffectSpec::HueSaturation {
            hue,
            saturation,
            lightness,
        } => {
            apply_hue_saturation(pixels, *hue, *saturation, *lightness);
            Ok(())
        }
        EffectSpec::Invert { amount } => {
            apply_invert(pixels, *amount);
            Ok(())
        }
        EffectSpec::Sharpen { amount } => apply_sharpen(pixels, width, height, *amount),
        EffectSpec::UnsharpMask {
            amount,
            radius,
            threshold,
        } => apply_unsharp_mask(pixels, width, height, *amount, *radius, *threshold),
        EffectSpec::DropShadow {
            offset,
            radius,
            color,
            opacity,
        } => apply_drop_shadow(pixels, width, height, *offset, *radius, *color, *opacity),
        EffectSpec::Stroke {
            width: stroke_width,
            color,
            opacity,
        } => apply_stroke(pixels, width, height, *stroke_width, *color, *opacity),
        EffectSpec::PrimaryGrade { .. }
        | EffectSpec::Lut3D { .. }
        | EffectSpec::Curves { .. }
        | EffectSpec::HslQualifier { .. } => Err(CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: "linear-light grading effects (primary_grade, lut3d, curves) require the IR v0.2 linear-HDR pipeline; use `--emit-v2` and place them in global `post_effects`".to_string(),
        }),
        EffectSpec::FilmGrain { .. } | EffectSpec::ChromaticAberration { .. } => {
            Err(CompileError::InvalidEffect {
                id: "<buffer>".to_string(),
                message: "film_grain and chromatic_aberration require the IR v0.2 display post pipeline; use `--emit-v2` and place them in global `post_effects`".to_string(),
            })
        }
        EffectSpec::TurbulentDisplace { .. } => Err(CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: "turbulent_displace requires the IR v0.2 display post pipeline; use `--emit-v2` and place it in global `post_effects`".to_string(),
        }),
        EffectSpec::ZoomBlur {
            center,
            strength,
            samples,
        } => {
            rastr_ir::post::apply_zoom_blur(pixels, width, height, *center, *strength, *samples);
            Ok(())
        }
        EffectSpec::Swirl {
            center,
            radius,
            strength,
            angle_deg,
        } => {
            rastr_ir::post::apply_swirl(
                pixels, width, height, *center, *radius, *strength, *angle_deg,
            );
            Ok(())
        }
        EffectSpec::CircularRipple {
            center,
            frequency,
            amplitude,
            phase,
            radius,
            falloff,
        } => {
            rastr_ir::post::apply_circular_ripple(
                pixels,
                width,
                height,
                *center,
                *frequency,
                *amplitude,
                *phase,
                *radius,
                *falloff,
            );
            Ok(())
        }
        EffectSpec::EdgeGlow {
            color,
            threshold,
            intensity,
            radius,
        } => {
            rastr_ir::post::apply_edge_glow(
                pixels, width, height, *color, *threshold, *intensity, *radius,
            );
            Ok(())
        }
        EffectSpec::ReplaceColor {
            target_color,
            new_color,
            tolerance,
            softness,
        } => {
            rastr_ir::post::apply_replace_color(
                pixels,
                width,
                height,
                *target_color,
                *new_color,
                *tolerance,
                *softness,
            );
            Ok(())
        }
        EffectSpec::Pixelate { block_size } => {
            rastr_ir::post::apply_pixelate(pixels, width, height, *block_size);
            Ok(())
        }
        EffectSpec::SpectralMap {
            phase,
            spread,
            mix,
        } => {
            rastr_ir::post::apply_spectral_map(pixels, width, height, *phase, *spread, *mix);
            Ok(())
        }
        EffectSpec::RadialRays {
            center,
            intensity,
            decay,
            samples,
            threshold,
        } => {
            rastr_ir::post::apply_radial_rays(
                pixels, width, height, *center, *intensity, *decay, *samples, *threshold,
            );
            Ok(())
        }
        EffectSpec::CustomShader { .. } => Err(CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: "custom_shader requires the IR v0.2 GPU linear-HDR pipeline; use `--emit-v2 --gpu` and place it in global `post_effects`".to_string(),
        }),
        EffectSpec::MotionBlur { .. } => Err(CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: "motion_blur requires the compositor motion-blur pass".to_string(),
        }),
    }
}

fn gaussian_kernel(radius: f64) -> Vec<f64> {
    let sigma = radius * 0.5;
    if sigma <= 1e-9 {
        return vec![1.0];
    }
    let half = (3.0 * sigma).ceil() as usize;
    let half = half.min(192);
    let mut kernel = Vec::with_capacity(half * 2 + 1);
    let mut sum = 0.0;
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    for i in -(half as i64)..=(half as i64) {
        let x = i as f64;
        let w = pow_f64(std::f64::consts::E, -(x * x) * inv2s2);
        kernel.push(w);
        sum += w;
    }
    if sum > 0.0 {
        for w in &mut kernel {
            *w /= sum;
        }
    }
    kernel
}

/// Separable Gaussian blur over premultiplied RGBA pixels (clamped edges).
pub fn gaussian_blur_premultiplied(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    radius: f64,
) -> Result<(), CompileError> {
    if radius <= 0.0 || width == 0 || height == 0 {
        return Ok(());
    }
    let kernel = gaussian_kernel(radius);
    let half = (kernel.len() / 2) as i64;
    let mut temp = vec![[0.0_f64; 4]; pixels.len()];
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 4];
            for (k, weight) in kernel.iter().enumerate() {
                let sx = (x as i64 + k as i64 - half).clamp(0, width as i64 - 1) as usize;
                let pixel = pixels[y * width + sx];
                for c in 0..4 {
                    acc[c] += pixel[c] * weight;
                }
            }
            temp[y * width + x] = acc;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 4];
            for (k, weight) in kernel.iter().enumerate() {
                let sy = (y as i64 + k as i64 - half).clamp(0, height as i64 - 1) as usize;
                let pixel = temp[sy * width + x];
                for c in 0..4 {
                    acc[c] += pixel[c] * weight;
                }
            }
            pixels[y * width + x] = acc;
        }
    }
    Ok(())
}

/// Parameters for the Keyflow-compatible haze/flare effect.
pub(crate) struct HazeFlareParams {
    pub(crate) strength: f64,
    pub(crate) reflection: bool,
    pub(crate) tint: [f64; 3],
    pub(crate) spillage: f64,
    pub(crate) softness: f64,
    pub(crate) reach: f64,
    pub(crate) exposure: f64,
    pub(crate) reflection_exposure: f64,
}

fn smoothstep01(edge0: f64, edge1: f64, value: f64) -> f64 {
    let denom = edge1 - edge0;
    if denom.abs() <= 1e-15 {
        return if value >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((value - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn apply_haze_flare(pixels: &mut [[f64; 4]], width: usize, height: usize, params: HazeFlareParams) {
    if width == 0 || height == 0 || params.strength <= 0.0 {
        return;
    }
    let spill = params.spillage.clamp(0.0, 1.0);
    let band = 0.015 + 0.65 * spill;
    let spill4 = spill * spill * spill * spill;
    let mut emission = vec![[0.0_f64; 4]; pixels.len()];
    for y in 0..height {
        let py = (y as f64 + 0.5) / height as f64;
        for x in 0..width {
            let idx = y * width + x;
            let pixel = pixels[idx];
            let alpha = pixel[3].clamp(0.0, 1.0);
            if alpha <= 1e-12 {
                continue;
            }
            let straight = [
                (pixel[0] / alpha).clamp(0.0, 1.0),
                (pixel[1] / alpha).clamp(0.0, 1.0),
                (pixel[2] / alpha).clamp(0.0, 1.0),
            ];
            let brightness = 0.2126 * straight[0] + 0.7152 * straight[1] + 0.0722 * straight[2];
            let px = (x as f64 + 0.5) / width as f64;
            let edge_distance = px.min(1.0 - px).min(py.min(1.0 - py)).max(0.0);
            let edge_light = 1.0 - smoothstep01(0.0, band, edge_distance);
            let admission = edge_light + (1.0 - edge_light) * spill4;
            let weight = brightness * admission;
            // Premultiplied colour emission: opaque pixels carry alpha=1; the
            // final pass applies light to straight colour and preserves source alpha.
            emission[idx] = [pixel[0] * weight, pixel[1] * weight, pixel[2] * weight, 0.0];
        }
    }
    let soft = params.softness.clamp(0.0, 1.0);
    let soft_sq = soft * soft;
    // Two horizontal passes (x1.0 and x0.25) and two vertical passes with
    // Keyflow's Gaussian basis (std of exp(-3x^2) on [-1,1] = 0.4082483).
    let combined_axis = 0.408_248_29 * 1.030_776_56; // sqrt(1 + 0.25^2)
    let axis_x = 0.5 * params.reach + 0.12 * soft_sq;
    let axis_y = 0.24 * soft_sq;
    let sigma_x = axis_x * width as f64 * combined_axis;
    let sigma_y = axis_y * height as f64 * combined_axis;
    fast_gaussian_blur_anisotropic_premultiplied(&mut emission, width, height, sigma_x, sigma_y);
    let direct_gain = exp2_approx(params.exposure);
    let reflected_gain = exp2_approx(params.reflection_exposure);
    let source = pixels.to_vec();
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let base = source[idx];
            let alpha = base[3].clamp(0.0, 1.0);
            let direct = [
                emission[idx][0] * direct_gain,
                emission[idx][1] * direct_gain,
                emission[idx][2] * direct_gain,
            ];
            let reflected = if params.reflection {
                let mirror_y = height - 1 - y;
                let mirrored = emission[mirror_y * width + x];
                [
                    mirrored[0] * reflected_gain * params.tint[0],
                    mirrored[1] * reflected_gain * params.tint[1],
                    mirrored[2] * reflected_gain * params.tint[2],
                ]
            } else {
                [0.0; 3]
            };
            if alpha <= 1e-12 {
                continue;
            }
            let straight_base = [
                (base[0] / alpha).clamp(0.0, 1.0),
                (base[1] / alpha).clamp(0.0, 1.0),
                (base[2] / alpha).clamp(0.0, 1.0),
            ];
            // emission was premultiplied by source alpha; undo it for opaque
            // canvas use and for premultiplied layer buffers.
            let mut out = [0.0; 4];
            for channel in 0..3 {
                let energy = ((direct[channel] + reflected[channel]) * params.strength).max(0.0);
                let light = 1.0 - crate::math::exp_f64(-energy);
                let value = straight_base[channel] + (1.0 - straight_base[channel]) * light;
                out[channel] = value.clamp(0.0, 1.0) * alpha;
            }
            out[3] = alpha;
            pixels[idx] = out;
        }
    }
}

fn exp2_approx(value: f64) -> f64 {
    crate::math::exp_f64(value * std::f64::consts::LN_2)
}

#[allow(clippy::too_many_arguments)]
fn apply_glow(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    threshold: f64,
    softness: f64,
    radius: f64,
    intensity: f64,
    tint: Option<Rgb>,
) -> Result<(), CompileError> {
    if width == 0 || height == 0 || intensity <= 0.0 {
        return Ok(());
    }
    let tint = tint.map(|rgb| {
        [
            f64::from(rgb.0[0]) / 255.0,
            f64::from(rgb.0[1]) / 255.0,
            f64::from(rgb.0[2]) / 255.0,
        ]
    });
    let mut glow = vec![[0.0_f64; 4]; pixels.len()];
    let lo = (threshold * (1.0 - softness)).clamp(0.0, 1.0);
    let denom = (threshold - lo).max(1e-9);
    for (dst, pixel) in glow.iter_mut().zip(pixels.iter()) {
        let alpha = pixel[3].clamp(0.0, 1.0);
        if alpha <= 1e-12 {
            continue;
        }
        let color = [
            (pixel[0] / alpha).clamp(0.0, 1.0),
            (pixel[1] / alpha).clamp(0.0, 1.0),
            (pixel[2] / alpha).clamp(0.0, 1.0),
        ];
        let luma = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
        let t = ((luma - lo) / denom).clamp(0.0, 1.0);
        let bright = t * t * (3.0 - 2.0 * t);
        if bright <= 0.0 {
            continue;
        }
        let source = tint.unwrap_or(color);
        let weight = bright * alpha;
        *dst = [
            source[0] * weight,
            source[1] * weight,
            source[2] * weight,
            weight,
        ];
    }
    if radius > 0.0 {
        fast_gaussian_blur_premultiplied(&mut glow, width, height, radius);
    }
    for (pixel, halo) in pixels.iter_mut().zip(glow.iter()) {
        let added_alpha = (halo[3] * intensity).clamp(0.0, 1.0);
        let alpha = pixel[3].clamp(0.0, 1.0);
        // Add halo color on top of the source, expanding alpha so glow is
        // visible outside the original shape.
        pixel[0] = (pixel[0] + halo[0] * intensity).clamp(0.0, 1.0);
        pixel[1] = (pixel[1] + halo[1] * intensity).clamp(0.0, 1.0);
        pixel[2] = (pixel[2] + halo[2] * intensity).clamp(0.0, 1.0);
        pixel[3] = (alpha + added_alpha * (1.0 - alpha)).clamp(0.0, 1.0);
    }
    Ok(())
}

/// O(width * height) separable 3-box approximation of a Gaussian blur. Used
/// for glow, where Keyflow radii can span a large fraction of the frame and a
/// direct kernel would be prohibitively expensive.
fn clamped_box_sum(
    prefix: &[[f64; 4]],
    first: [f64; 4],
    last: [f64; 4],
    len: usize,
    center: usize,
    half: i64,
) -> [f64; 4] {
    let left = center as i64 - half;
    let right = center as i64 + half;
    let start = left.max(0) as usize;
    let end = right.min((len - 1) as i64) as usize;
    let a = prefix[start];
    let b = prefix[end + 1];
    let mut sum = [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]];
    if left < 0 {
        let count = (-left) as f64;
        for channel in 0..4 {
            sum[channel] += first[channel] * count;
        }
    }
    if right >= len as i64 {
        let count = (right - (len as i64) + 1) as f64;
        for channel in 0..4 {
            sum[channel] += last[channel] * count;
        }
    }
    sum
}

fn fast_gaussian_blur_premultiplied(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    radius: f64,
) {
    if width == 0 || height == 0 || radius <= 0.0 || !radius.is_finite() {
        return;
    }
    let half = ((radius * 0.5).round().max(1.0)) as i64;
    let window = (2 * half + 1) as f64;
    for _ in 0..3 {
        let mut temp = vec![[0.0_f64; 4]; pixels.len()];
        let mut prefix = vec![[0.0_f64; 4]; width + 1];
        for y in 0..height {
            let row = &pixels[y * width..(y + 1) * width];
            prefix[0] = [0.0; 4];
            for x in 0..width {
                let p = row[x];
                let prev = prefix[x];
                prefix[x + 1] = [
                    prev[0] + p[0],
                    prev[1] + p[1],
                    prev[2] + p[2],
                    prev[3] + p[3],
                ];
            }
            for x in 0..width {
                let sum = clamped_box_sum(&prefix, row[0], row[width - 1], width, x, half);
                temp[y * width + x] = [
                    sum[0] / window,
                    sum[1] / window,
                    sum[2] / window,
                    sum[3] / window,
                ];
            }
        }
        let mut col_prefix = vec![[0.0_f64; 4]; height + 1];
        for x in 0..width {
            col_prefix[0] = [0.0; 4];
            for y in 0..height {
                let p = temp[y * width + x];
                let prev = col_prefix[y];
                col_prefix[y + 1] = [
                    prev[0] + p[0],
                    prev[1] + p[1],
                    prev[2] + p[2],
                    prev[3] + p[3],
                ];
            }
            let first = temp[x];
            let last = temp[(height - 1) * width + x];
            for y in 0..height {
                let sum = clamped_box_sum(&col_prefix, first, last, height, y, half);
                pixels[y * width + x] = [
                    sum[0] / window,
                    sum[1] / window,
                    sum[2] / window,
                    sum[3] / window,
                ];
            }
        }
    }
}

fn fast_gaussian_blur_anisotropic_premultiplied(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    sigma_x: f64,
    sigma_y: f64,
) {
    if width == 0 || height == 0 {
        return;
    }
    let half_x = ((sigma_x + 0.5).round().max(1.0)) as i64;
    let half_y = ((sigma_y + 0.5).round().max(1.0)) as i64;
    let window_x = (2 * half_x + 1) as f64;
    let window_y = (2 * half_y + 1) as f64;
    for _ in 0..3 {
        if sigma_x > 0.25 {
            let mut temp = vec![[0.0_f64; 4]; pixels.len()];
            let mut prefix = vec![[0.0_f64; 4]; width + 1];
            for y in 0..height {
                let row = &pixels[y * width..(y + 1) * width];
                prefix[0] = [0.0; 4];
                for x in 0..width {
                    let p = row[x];
                    let prev = prefix[x];
                    prefix[x + 1] = [
                        prev[0] + p[0],
                        prev[1] + p[1],
                        prev[2] + p[2],
                        prev[3] + p[3],
                    ];
                }
                for x in 0..width {
                    let sum = clamped_box_sum(&prefix, row[0], row[width - 1], width, x, half_x);
                    temp[y * width + x] = [
                        sum[0] / window_x,
                        sum[1] / window_x,
                        sum[2] / window_x,
                        sum[3] / window_x,
                    ];
                }
            }
            pixels.copy_from_slice(&temp);
        }
        if sigma_y > 0.25 {
            let mut col_prefix = vec![[0.0_f64; 4]; height + 1];
            for x in 0..width {
                col_prefix[0] = [0.0; 4];
                for y in 0..height {
                    let p = pixels[y * width + x];
                    let prev = col_prefix[y];
                    col_prefix[y + 1] = [
                        prev[0] + p[0],
                        prev[1] + p[1],
                        prev[2] + p[2],
                        prev[3] + p[3],
                    ];
                }
                let first = pixels[x];
                let last = pixels[(height - 1) * width + x];
                for y in 0..height {
                    let sum = clamped_box_sum(&col_prefix, first, last, height, y, half_y);
                    pixels[y * width + x] = [
                        sum[0] / window_y,
                        sum[1] / window_y,
                        sum[2] / window_y,
                        sum[3] / window_y,
                    ];
                }
            }
        }
    }
}

fn apply_hue_saturation(pixels: &mut [[f64; 4]], hue: f64, saturation: f64, lightness: f64) {
    let (sin_h, cos_h) = sin_cos_deg(hue);
    // Match Keyflow's hue-rotation basis (0.299/0.587/0.114 coefficients)
    // so degree-scale hue shifts agree with the reference renderer.
    let hue_matrix = [
        [
            0.299 + 0.701 * cos_h + 0.168 * sin_h,
            0.587 - 0.587 * cos_h + 0.330 * sin_h,
            0.114 - 0.114 * cos_h - 0.497 * sin_h,
        ],
        [
            0.299 - 0.299 * cos_h - 0.328 * sin_h,
            0.587 + 0.413 * cos_h + 0.035 * sin_h,
            0.114 - 0.114 * cos_h + 0.292 * sin_h,
        ],
        [
            0.299 - 0.300 * cos_h + 1.250 * sin_h,
            0.587 - 0.588 * cos_h - 1.050 * sin_h,
            0.114 + 0.886 * cos_h - 0.203 * sin_h,
        ],
    ];
    for pixel in pixels.iter_mut() {
        let alpha = pixel[3];
        if alpha <= 0.0 {
            continue;
        }
        let color = [pixel[0] / alpha, pixel[1] / alpha, pixel[2] / alpha];
        let mut rotated = [0.0_f64; 3];
        for row in 0..3 {
            rotated[row] = hue_matrix[row][0] * color[0]
                + hue_matrix[row][1] * color[1]
                + hue_matrix[row][2] * color[2];
        }
        let luma = 0.2126 * rotated[0] + 0.7152 * rotated[1] + 0.0722 * rotated[2];
        for channel in 0..3 {
            let saturated = luma + (rotated[channel] - luma) * saturation;
            let value = if lightness >= 0.0 {
                saturated + (1.0 - saturated) * lightness
            } else {
                saturated * (1.0 + lightness)
            };
            pixel[channel] = value.clamp(0.0, 1.0) * alpha;
        }
    }
}

fn apply_invert(pixels: &mut [[f64; 4]], amount: f64) {
    for pixel in pixels.iter_mut() {
        let alpha = pixel[3];
        if alpha <= 0.0 {
            continue;
        }
        let color = [pixel[0] / alpha, pixel[1] / alpha, pixel[2] / alpha];
        for channel in 0..3 {
            let inverted = color[channel] + amount * (1.0 - 2.0 * color[channel]);
            pixel[channel] = inverted.clamp(0.0, 1.0) * alpha;
        }
    }
}

fn apply_sharpen(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    amount: f64,
) -> Result<(), CompileError> {
    if amount <= 0.0 || width == 0 || height == 0 {
        return Ok(());
    }
    let factor = amount / 100.0;
    let source = pixels.to_vec();
    for y in 0..height {
        for x in 0..width {
            let center = source[y * width + x];
            let left = source[y * width + x.saturating_sub(1)];
            let right = source[y * width + (x + 1).min(width - 1)];
            let up = source[y.saturating_sub(1) * width + x];
            let down = source[(y + 1).min(height - 1) * width + x];
            let mut out = [0.0_f64; 4];
            for c in 0..4 {
                let neighbor_avg = 0.25 * (left[c] + right[c] + up[c] + down[c]);
                out[c] = (center[c] + factor * (center[c] - neighbor_avg)).clamp(0.0, 1.0);
            }
            pixels[y * width + x] = out;
        }
    }
    Ok(())
}

fn apply_unsharp_mask(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    amount: f64,
    radius: f64,
    threshold: f64,
) -> Result<(), CompileError> {
    if amount <= 0.0 || radius <= 0.0 || width == 0 || height == 0 {
        return Ok(());
    }
    let mut blurred = pixels.to_vec();
    gaussian_blur_premultiplied(&mut blurred, width, height, radius)?;
    let factor = amount / 100.0;
    for (pixel, blur) in pixels.iter_mut().zip(blurred.iter()) {
        for c in 0..4 {
            let diff = pixel[c] - blur[c];
            if diff.abs() >= threshold {
                pixel[c] = (pixel[c] + factor * diff).clamp(0.0, 1.0);
            }
        }
    }
    Ok(())
}

fn apply_drop_shadow(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    offset: [f64; 2],
    radius: f64,
    color: Rgb,
    opacity: f64,
) -> Result<(), CompileError> {
    if opacity <= 0.0 || width == 0 || height == 0 {
        return Ok(());
    }
    let mut shadow = vec![[0.0_f64; 4]; pixels.len()];
    let dx = offset[0].round() as i64;
    let dy = offset[1].round() as i64;
    let rgb = [
        f64::from(color.0[0]) / 255.0,
        f64::from(color.0[1]) / 255.0,
        f64::from(color.0[2]) / 255.0,
    ];
    for y in 0..height as i64 {
        for x in 0..width as i64 {
            let sx = x - dx;
            let sy = y - dy;
            if sx < 0 || sy < 0 || sx >= width as i64 || sy >= height as i64 {
                continue;
            }
            let alpha = pixels[(sy as usize) * width + sx as usize][3].clamp(0.0, 1.0) * opacity;
            if alpha > 0.0 {
                shadow[(y as usize) * width + x as usize] =
                    [rgb[0] * alpha, rgb[1] * alpha, rgb[2] * alpha, alpha];
            }
        }
    }
    if radius > 0.0 {
        gaussian_blur_premultiplied(&mut shadow, width, height, radius)?;
    }
    for (pixel, sh) in pixels.iter_mut().zip(shadow.iter()) {
        // Shadow behind the source: source over shadow.
        let sa = pixel[3].clamp(0.0, 1.0);
        let sha = sh[3].clamp(0.0, 1.0);
        let out_a = sa + sha * (1.0 - sa);
        if out_a <= 1e-12 {
            *pixel = [0.0; 4];
            continue;
        }
        for c in 0..3 {
            pixel[c] = (pixel[c] + sh[c] * (1.0 - sa)).clamp(0.0, 1.0);
        }
        pixel[3] = out_a.clamp(0.0, 1.0);
    }
    Ok(())
}

fn apply_stroke(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    stroke_width: f64,
    color: Rgb,
    opacity: f64,
) -> Result<(), CompileError> {
    if stroke_width <= 0.0 || opacity <= 0.0 || width == 0 || height == 0 {
        return Ok(());
    }
    let r = stroke_width.ceil().min(32.0) as i64;
    let rgb = [
        f64::from(color.0[0]) / 255.0,
        f64::from(color.0[1]) / 255.0,
        f64::from(color.0[2]) / 255.0,
    ];
    let alpha_map: Vec<f64> = pixels
        .iter()
        .map(|pixel| pixel[3].clamp(0.0, 1.0))
        .collect();
    let mut dilated = alpha_map.clone();
    for y in 0..height as i64 {
        for x in 0..width as i64 {
            let mut best = 0.0_f64;
            for dy in -r..=r {
                let sy = y + dy;
                if sy < 0 || sy >= height as i64 {
                    continue;
                }
                let max_dx = {
                    let rem = r * r - dy * dy;
                    if rem < 0 {
                        0
                    } else {
                        sqrt_f64(rem as f64).floor() as i64
                    }
                };
                for dx in -max_dx..=max_dx {
                    let sx = x + dx;
                    if sx < 0 || sx >= width as i64 {
                        continue;
                    }
                    let a = alpha_map[(sy as usize) * width + sx as usize];
                    if a > best {
                        best = a;
                    }
                }
            }
            dilated[(y as usize) * width + x as usize] = best;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let stroke_alpha =
                ((dilated[index] - alpha_map[index]).max(0.0) * opacity).clamp(0.0, 1.0);
            if stroke_alpha <= 1e-12 {
                continue;
            }
            let pixel = &mut pixels[index];
            let sa = pixel[3].clamp(0.0, 1.0);
            let out_a = sa + stroke_alpha * (1.0 - sa);
            if out_a <= 1e-12 {
                continue;
            }
            for c in 0..3 {
                let src = rgb[c] * stroke_alpha;
                pixel[c] = (pixel[c] * (1.0 - stroke_alpha) + src).clamp(0.0, 1.0);
            }
            pixel[3] = out_a.clamp(0.0, 1.0);
        }
    }
    Ok(())
}

fn buffer_dims(
    rgb: &[u8],
    width: u32,
    height: u32,
    effect: &str,
) -> Result<(usize, usize), CompileError> {
    let w = usize::try_from(width).map_err(|_| CompileError::InvalidEffect {
        id: "<buffer>".to_string(),
        message: format!("{effect}: width does not fit usize"),
    })?;
    let h = usize::try_from(height).map_err(|_| CompileError::InvalidEffect {
        id: "<buffer>".to_string(),
        message: format!("{effect}: height does not fit usize"),
    })?;
    let expected = w
        .checked_mul(h)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: format!("{effect}: buffer dimensions overflow"),
        })?;
    if rgb.len() != expected {
        return Err(CompileError::InvalidEffect {
            id: "<buffer>".to_string(),
            message: format!(
                "{effect}: rgb buffer length {} does not match {width}x{height}x3 = {expected}",
                rgb.len()
            ),
        });
    }
    Ok((w, h))
}

/// Composites a single source pixel over a destination pixel using premultiplied
/// alpha math, returning un-premultiplied clamped RGB.
#[must_use]
pub fn blend_pixel(mode: BlendMode, src: Rgb, src_alpha: f64, dst: Rgb) -> Rgb {
    let alpha = src_alpha.clamp(0.0, 1.0);
    let mut out = [0_u8; 3];
    for channel in 0..3 {
        let s = f64::from(src.0[channel]) / 255.0;
        let d = f64::from(dst.0[channel]) / 255.0;
        let blended = mode.blend_channel(s, d);
        // Premultiplied source-over: out = blended * alpha + d * (1 - alpha).
        let premul = blended * alpha + d * (1.0 - alpha);
        let value = (premul.clamp(0.0, 1.0) * 255.0).round();
        out[channel] = if value.is_finite() {
            value.clamp(0.0, 255.0) as u8
        } else {
            0
        };
    }
    Rgb(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(actual: Rgb, expected: [u8; 3]) {
        assert_eq!(actual.0, expected);
    }

    #[test]
    fn blend_modes_match_known_rgb_inputs() {
        let src = Rgb([200, 100, 50]);
        let dst = Rgb([100, 150, 250]);
        // Normal: source over with alpha 1.
        check(
            blend_pixel(BlendMode::Normal, src, 1.0, dst),
            [200, 100, 50],
        );
        // Multiply: src*dst/255.
        let multiply = blend_pixel(BlendMode::Multiply, src, 1.0, dst);
        assert_eq!(multiply.0[0], (200.0_f64 * 100.0 / 255.0).round() as u8);
        assert_eq!(multiply.0[1], (100.0_f64 * 150.0 / 255.0).round() as u8);
        assert_eq!(multiply.0[2], (50.0_f64 * 250.0 / 255.0).round() as u8);
        // Screen: 255 - (255-src)(255-dst)/255.
        let screen = blend_pixel(BlendMode::Screen, src, 1.0, dst);
        assert_eq!(
            screen.0[0],
            (255.0_f64 - (255.0 - 200.0) * (255.0 - 100.0) / 255.0).round() as u8
        );
        // Add: min(255, src + dst).
        check(blend_pixel(BlendMode::Add, src, 1.0, dst), [255, 250, 255]);
        // Difference: |src - dst|.
        check(
            blend_pixel(BlendMode::Difference, src, 1.0, dst),
            [100, 50, 200],
        );
    }

    #[test]
    fn partial_alpha_blends_toward_destination() {
        let src = Rgb([255, 255, 255]);
        let dst = Rgb([0, 0, 0]);
        check(
            blend_pixel(BlendMode::Normal, src, 0.5, dst),
            [128, 128, 128],
        );
        check(blend_pixel(BlendMode::Normal, src, 0.0, dst), [0, 0, 0]);
        check(
            blend_pixel(BlendMode::Normal, src, 1.0, dst),
            [255, 255, 255],
        );
    }

    #[test]
    fn box_blur_is_symmetric_and_deterministic() -> Result<(), CompileError> {
        // 3x1 buffer with impulse in center; blur radius 1 spreads symmetrically.
        let mut rgb = vec![0, 0, 0, 90, 90, 90, 0, 0, 0];
        let original = rgb.clone();
        apply_box_blur(&mut rgb, 3, 1, 1)?;
        assert_eq!(&rgb[0..3], &rgb[6..9], "horizontal symmetry");
        assert_ne!(rgb, original);
        assert!(rgb[3] > 0);

        let mut a = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let mut b = a.clone();
        apply_box_blur(&mut a, 2, 2, 1)?;
        apply_box_blur(&mut b, 2, 2, 1)?;
        assert_eq!(a, b);
        Ok(())
    }

    #[test]
    fn box_blur_symmetry_on_square() -> Result<(), CompileError> {
        let mut left = vec![0_u8; 5 * 5 * 3];
        let mut right = left.clone();
        let center = (2 * 5 + 2) * 3;
        left[center..center + 3].copy_from_slice(&[200, 100, 50]);
        right[center..center + 3].copy_from_slice(&[200, 100, 50]);
        apply_box_blur(&mut left, 5, 5, 1)?;
        apply_box_blur(&mut right, 5, 5, 1)?;
        assert_eq!(left, right);
        let symmetric = |buf: &[u8], a: usize, b: usize| buf[a..a + 3] == buf[b..b + 3];
        assert!(symmetric(&left, (2 * 5 + 1) * 3, (2 * 5 + 3) * 3));
        assert!(symmetric(&left, (5 + 2) * 3, (15 + 2) * 3));
        Ok(())
    }

    #[test]
    fn color_grade_is_deterministic_and_respects_identity() -> Result<(), CompileError> {
        let mut a = vec![0_u8, 0, 0, 64, 128, 255, 255, 255, 255];
        let mut b = a.clone();
        apply_color_grade(&mut a, 3, 1, 0.0, 1.0, 1.0, 1.0)?;
        assert_eq!(a, b);
        apply_color_grade(&mut a, 3, 1, 0.1, 1.2, 0.5, 1.5)?;
        apply_color_grade(&mut b, 3, 1, 0.1, 1.2, 0.5, 1.5)?;
        assert_eq!(a, b);
        Ok(())
    }

    #[test]
    fn color_grade_saturation_zero_is_gray() -> Result<(), CompileError> {
        let mut rgb = vec![200_u8, 50, 10];
        apply_color_grade(&mut rgb, 1, 1, 0.0, 1.0, 0.0, 1.0)?;
        assert_eq!(rgb[0], rgb[1]);
        assert_eq!(rgb[1], rgb[2]);
        Ok(())
    }

    #[test]
    fn blend_mode_parse_rejects_unknown() {
        assert_eq!(BlendMode::parse("normal"), Ok(BlendMode::Normal));
        assert_eq!(BlendMode::parse("multiply"), Ok(BlendMode::Multiply));
        assert!(BlendMode::parse("burn").is_err());
    }

    fn rgba_buffer(width: usize, height: usize) -> Vec<[f64; 4]> {
        vec![[0.0; 4]; width * height]
    }

    #[test]
    fn gaussian_blur_spreads_impulse_symmetrically_and_preserves_energy() -> Result<(), CompileError>
    {
        let mut pixels = rgba_buffer(9, 9);
        pixels[4 * 9 + 4] = [1.0, 1.0, 1.0, 1.0];
        let mut again = pixels.clone();
        apply_rgba_effect(&mut pixels, 9, 9, &EffectSpec::GaussianBlur { radius: 2.0 })?;
        apply_rgba_effect(&mut again, 9, 9, &EffectSpec::GaussianBlur { radius: 2.0 })?;
        assert_eq!(pixels, again);
        assert!(pixels[4 * 9 + 4][3] < 1.0);
        assert!(pixels[4 * 9 + 3][3] > 0.0);
        assert!((pixels[4 * 9 + 3][3] - pixels[4 * 9 + 5][3]).abs() < 1e-9);
        let sum: f64 = pixels.iter().map(|p| p[3]).sum();
        assert!((sum - 1.0).abs() < 1e-9, "energy sum {sum}");
        Ok(())
    }

    #[test]
    fn glow_adds_thresholded_halo_around_bright_pixels() -> Result<(), CompileError> {
        let mut pixels = rgba_buffer(11, 11);
        pixels[5 * 11 + 5] = [1.0, 1.0, 1.0, 1.0];
        let fx = EffectSpec::Glow {
            threshold: 0.5,
            softness: 0.0,
            radius: 3.0,
            intensity: 0.8,
            color: Some(Rgb([255, 200, 0])),
        };
        apply_rgba_effect(&mut pixels, 11, 11, &fx)?;
        let neighbor = pixels[5 * 11 + 4];
        assert!(neighbor[3] > 0.01, "glow halo should extend to neighbors");
        assert!(neighbor[0] > neighbor[2], "glow should carry tint");
        // Dark pixels below threshold should not glow.
        let mut dark = rgba_buffer(7, 7);
        dark[3 * 7 + 3] = [0.05, 0.05, 0.05, 1.0];
        apply_rgba_effect(&mut dark, 7, 7, &fx)?;
        assert!(dark.iter().all(|p| p[0] <= 0.06));
        Ok(())
    }

    #[test]
    fn hue_saturation_invert_sharpen_and_unsharp_mask_are_deterministic() -> Result<(), CompileError>
    {
        let base = vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.5, 0.25, 0.75, 1.0],
        ];
        let effects = [
            EffectSpec::HueSaturation {
                hue: 90.0,
                saturation: 0.5,
                lightness: 0.05,
            },
            EffectSpec::Invert { amount: 1.0 },
            EffectSpec::Sharpen { amount: 50.0 },
            EffectSpec::UnsharpMask {
                amount: 100.0,
                radius: 1.0,
                threshold: 0.0,
            },
        ];
        for effect in &effects {
            let mut a = base.clone();
            let mut b = base.clone();
            apply_rgba_effect(&mut a, 2, 2, effect)?;
            apply_rgba_effect(&mut b, 2, 2, effect)?;
            assert_eq!(a, b);
            assert!(a.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
        let mut inverted = vec![[0.2, 0.4, 0.6, 1.0]];
        apply_rgba_effect(&mut inverted, 1, 1, &EffectSpec::Invert { amount: 1.0 })?;
        assert!((inverted[0][0] - 0.8).abs() < 1e-9);
        assert!((inverted[0][1] - 0.6).abs() < 1e-9);
        assert!((inverted[0][2] - 0.4).abs() < 1e-9);

        let mut desat = vec![[1.0, 0.0, 0.0, 1.0]];
        apply_rgba_effect(
            &mut desat,
            1,
            1,
            &EffectSpec::HueSaturation {
                hue: 0.0,
                saturation: 0.0,
                lightness: 0.0,
            },
        )?;
        for channel in 1..3 {
            assert!((desat[0][channel] - desat[0][0]).abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn drop_shadow_and_stroke_layer_styles_modify_alpha_edges() -> Result<(), CompileError> {
        let mut shadow = rgba_buffer(7, 7);
        shadow[2 * 7 + 2] = [1.0, 1.0, 1.0, 1.0];
        apply_rgba_effect(
            &mut shadow,
            7,
            7,
            &EffectSpec::DropShadow {
                offset: [2.0, 1.0],
                radius: 1.0,
                color: Rgb([0, 0, 0]),
                opacity: 0.5,
            },
        )?;
        assert!(shadow[3 * 7 + 4][3] > 0.0, "shadow should appear at offset");
        assert!(shadow[2 * 7 + 2][3] >= 0.99, "source remains visible");

        let mut stroke = rgba_buffer(9, 9);
        for y in 4..=6 {
            for x in 4..=6 {
                stroke[y * 9 + x] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        apply_rgba_effect(
            &mut stroke,
            9,
            9,
            &EffectSpec::Stroke {
                width: 1.0,
                color: Rgb([255, 0, 0]),
                opacity: 1.0,
            },
        )?;
        let edge = stroke[4 * 9 + 3];
        assert!(edge[3] > 0.9, "stroke should expand outside alpha edge");
        assert!(edge[0] > edge[1], "stroke should be red");
        Ok(())
    }

    #[test]
    fn srgb_linear_helpers_round_trip_and_match_known_points() {
        assert!((srgb_to_linear(0.0) - 0.0).abs() < 1e-12);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-12);
        assert!((linear_to_srgb(0.0) - 0.0).abs() < 1e-12);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-12);
        for step in 0..=20 {
            let v = step as f64 / 20.0;
            let round = linear_to_srgb(srgb_to_linear(v));
            assert!((round - v).abs() < 1e-9, "roundtrip {v} -> {round}");
        }
        assert!((srgb_to_linear(0.5) - 0.21404114).abs() < 1e-5);
    }
}
