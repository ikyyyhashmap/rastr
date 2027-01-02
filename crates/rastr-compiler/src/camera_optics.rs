//! Physically based virtual camera and optical pipeline.
//!
//! This module implements deterministic, pure-safe-Rust camera optics modeled
//! on the published math used by Cycles, Filament, Godot, and real-time
//! renderers:
//!
//! - **Linear HDR working space:** sRGB/Rec.709 transfer functions, exposure
//!   in EV stops, and an [`HdrBuffer`] carrying linear premultiplied RGBA plus
//!   a linear view-space depth buffer.
//! - **Physical shutter motion blur:** deterministic sub-frame sample times and
//!   energy-conserving accumulation in linear space.
//! - **Thin-lens depth of field:** the physical circle-of-confusion equation
//!   with a deterministic Vogel-disk gather bokeh kernel.
//! - **Optical bloom/glare:** a multi-octave linear HDR mip pyramid with soft
//!   threshold, normalized Gaussian blur, and normalized weighted upsample.
//! - **Filmic tone mapping:** none, Reinhard, ACES Filmic, and AgX curves.
//!
//! Physics references (implemented from the published equations, no source
//! copied):
//! - ACES Filmic curve fit by Krzysztof Narkowicz (2015), as used by Unreal,
//!   Filament (Apache-2.0), and Godot (MIT).
//! - AgX tone mapping by Troy Sobotka; log encoding, inset/outset matrices,
//!   and smooth contrast curve implemented from the public AgX description.
//! - Thin-lens CoC from standard geometric optics
//!   `CoC = |z-d|/z * f^2 / (N*(d-f))` (Blender/Cycles manual, Godot/Filament
//!   camera models; no GPL source copied).
//! - Vogel/sunflower disk sampling (public bokeh sampling pattern).
//!
//! All transcendental math routes through [`crate::math`] fixed-iteration
//! helpers (no platform `libm`, no entropy, no hidden mutable state).

use crate::math::{exp_f64, ln_f64, pow_f64, sin_cos_rad, sqrt_f64};
use crate::spec::CompileError;
use rastr_ir::post::MAX_LENS_DISTORTION_COEFFICIENT;
use serde::Deserialize;

/// Camera autofocus mode for `camera3d.lens.focus_mode`.
///
/// Always stateless: the focus distance for one frame is derived only from
/// that frame (a rendered center-window depth sample for
/// `autofocus_center`, or the target's resolved hierarchy transform at the
/// exact frame time for `autofocus_target`). No value from previous frames is
/// carried forward, so rendering a disjoint frame range is identical to
/// rendering the full scene — `af_smoothing > 0` would require cross-frame
/// state and is rejected explicitly rather than approximated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusMode {
    /// Manual focus via `lens.focus_distance` (default; byte-identical to
    /// previous behaviour).
    #[default]
    Manual,
    /// Focus at the nearest rendered surface inside a deterministic center
    /// window of the frame's Z-buffer.
    AutofocusCenter,
    /// Focus at the camera-space depth of `lens.focus_target_id` resolved
    /// through the full 3D hierarchy at the exact frame time.
    AutofocusTarget,
}

impl FocusMode {
    /// Returns the lowercase configuration name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::AutofocusCenter => "autofocus_center",
            Self::AutofocusTarget => "autofocus_target",
        }
    }
}

/// Tone-mapping curve applied after linear HDR exposure and bloom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneMap {
    /// No filmic curve: clamp linear output to `[0, 1]` then encode sRGB.
    #[default]
    None,
    /// Standard extended Reinhard per-channel curve `x / (1 + x)`.
    Reinhard,
    /// ACES Filmic fitted curve (Narkowicz 2015).
    AcesFilmic,
    /// AgX log-encoded inset/sigmoid/outset curve (Sobotka).
    Agx,
}

impl ToneMap {
    /// Returns the lowercase configuration name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Reinhard => "reinhard",
            Self::AcesFilmic => "aces_filmic",
            Self::Agx => "agx",
        }
    }
}

/// Motion-blur integration mode for `camera3d.shutter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShutterMode {
    /// Single-pass velocity-buffer motion blur (default, fast physical path).
    #[default]
    Velocity,
    /// Temporal multi-sample shutter accumulation (ground-truth reference).
    Samples,
}

impl ShutterMode {
    /// Returns the lowercase configuration token.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Velocity => "velocity",
            Self::Samples => "samples",
        }
    }
}

/// Shutter declaration in YAML (`camera3d.shutter`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShutterSpec {
    /// Shutter open interval in degrees, within `(0, 360]` (default 180).
    #[serde(default = "default_shutter_angle")]
    pub angle_deg: f64,
    /// Sub-frame phase offset in degrees relative to frame center (default -90).
    #[serde(default = "default_shutter_phase")]
    pub phase_deg: f64,
    /// Number of uniformly spaced sub-frame samples in `[1, 32]` (default 8).
    #[serde(default = "default_shutter_samples")]
    pub samples: u32,
    /// Motion-blur integration mode (default `velocity`).
    #[serde(default)]
    pub mode: ShutterMode,
}

fn default_shutter_angle() -> f64 {
    180.0
}

fn default_shutter_phase() -> f64 {
    -90.0
}

fn default_shutter_samples() -> u32 {
    8
}

/// Validated shutter settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedShutter {
    /// Shutter open interval in degrees.
    pub angle_deg: f64,
    /// Phase offset in degrees.
    pub phase_deg: f64,
    /// Number of sub-frame samples.
    pub samples: u32,
    /// Motion-blur integration mode.
    pub mode: ShutterMode,
}

impl Default for NormalizedShutter {
    fn default() -> Self {
        Self {
            angle_deg: 180.0,
            phase_deg: -90.0,
            samples: 1,
            mode: ShutterMode::Velocity,
        }
    }
}

impl ShutterSpec {
    /// Validates and normalizes shutter parameters.
    pub fn normalize(&self) -> Result<NormalizedShutter, CompileError> {
        let err = |message: String| CompileError::InvalidGeometry {
            id: "<camera3d.shutter>".to_string(),
            message,
        };
        if !self.angle_deg.is_finite() || self.angle_deg <= 0.0 || self.angle_deg > 360.0 {
            return Err(err(format!(
                "shutter.angle_deg must be finite and within (0, 360], found {}",
                self.angle_deg
            )));
        }
        if !self.phase_deg.is_finite() {
            return Err(err(format!(
                "shutter.phase_deg must be finite, found {}",
                self.phase_deg
            )));
        }
        if !(1..=32).contains(&self.samples) {
            return Err(err(format!(
                "shutter.samples must be within [1, 32], found {}",
                self.samples
            )));
        }
        Ok(NormalizedShutter {
            angle_deg: self.angle_deg,
            phase_deg: self.phase_deg,
            samples: self.samples,
            mode: self.mode,
        })
    }
}

/// Brown-Conrady radial lens distortion coefficients in YAML
/// (`camera3d.lens.lens_distortion`).
///
/// Omitted fields default to `0.0`, meaning distortion is off. Unknown fields
/// are rejected loudly.
#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LensDistortionSpec {
    /// Radial coefficient `k1` in `[-1, 1]` (default `0.0`, off).
    #[serde(default)]
    pub k1: f64,
    /// Radial coefficient `k2` in `[-1, 1]` (default `0.0`, off).
    #[serde(default)]
    pub k2: f64,
}

fn deserialize_cos4_vignette<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error as _;
    let value = serde_yaml_ng::Value::deserialize(deserializer)?;
    match value {
        serde_yaml_ng::Value::Bool(true) => Ok(1.0),
        serde_yaml_ng::Value::Bool(false) => Ok(0.0),
        serde_yaml_ng::Value::Number(number) => {
            let Some(strength) = number.as_f64() else {
                return Err(D::Error::custom(
                    "lens.cos4_vignette must be a finite number within [0, 1]",
                ));
            };
            if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
                return Err(D::Error::custom(format!(
                    "lens.cos4_vignette strength must be finite and within [0, 1], found {strength}"
                )));
            }
            Ok(strength)
        }
        _ => Err(D::Error::custom(
            "lens.cos4_vignette must be a boolean or a number within [0, 1]",
        )),
    }
}

/// Thin-lens declaration in YAML (`camera3d.lens`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LensSpec {
    /// Focal length in millimetres (`> 0`).
    pub focal_length_mm: f64,
    /// Sensor width in millimetres (`> 0`, default full-frame 36 mm).
    #[serde(default = "default_sensor_width")]
    pub sensor_width_mm: f64,
    /// Aperture f-number `N` (`> 0`).
    pub f_stop: f64,
    /// Focus distance in world units (`> focal_length_mm`), animatable.
    /// Required for `focus_mode: manual`; ignored by autofocus modes.
    #[serde(default)]
    pub focus_distance: Option<crate::spec::AnimScalar>,
    /// Maximum circle-of-confusion radius in pixels (default 24).
    #[serde(default = "default_max_coc")]
    pub max_coc_px: f64,
    /// Autofocus mode (default `manual`; stateless per frame).
    #[serde(default = "default_focus_mode")]
    pub focus_mode: FocusMode,
    /// Focus target element id, required for `autofocus_target`.
    #[serde(default)]
    pub focus_target_id: Option<String>,
    /// Stateless focus smoothing in `[0, 1]` (default 0).
    /// Any value `> 0` is rejected because temporal smoothing requires
    /// cross-frame state, which breaks referential transparency.
    #[serde(default = "default_af_smoothing")]
    pub af_smoothing: f64,
    /// Opt-in Brown-Conrady radial lens distortion (`k1`, `k2` each in
    /// `[-1, 1]`, default all zeros / off).
    #[serde(default)]
    pub lens_distortion: LensDistortionSpec,
    /// Opt-in natural `cos^4 theta` vignette: YAML boolean (`true` -> `1.0`,
    /// `false` -> `0.0`) or a strength number in `[0, 1]` (default `0.0` /
    /// off).
    #[serde(default, deserialize_with = "deserialize_cos4_vignette")]
    pub cos4_vignette: f64,
}

/// Number of pixels spanning the deterministic center window used by
/// `autofocus_center` (one fifth of each dimension, at least 1 px).
const AF_CENTER_WINDOW_DIVISOR: usize = 5;

/// Returns the nearest rendered surface depth inside the deterministic center
/// window of a linear view-space Z-buffer, or `None` when the window contains
/// no geometry (`f64::INFINITY`/out-of-range sentinel values only).
///
/// The window is the central 20% of each dimension (`width/5` by
/// `height/5`, clamped to the canvas) whose top-left corner is
/// `((width - window_width)/2, (height - window_height)/2)`; only finite,
/// positive view-space depths are considered. This function is pure and
/// stateless: it reads only the supplied depth slice and never keeps state
/// between calls or frames.
#[must_use]
pub fn autofocus_center_depth(width: usize, height: usize, depth: &[f64]) -> Option<f64> {
    if width == 0 || height == 0 {
        return None;
    }
    let expected = width.checked_mul(height)?;
    if depth.len() != expected {
        return None;
    }
    let window_width = width.div_ceil(AF_CENTER_WINDOW_DIVISOR).max(1).min(width);
    let window_height = height.div_ceil(AF_CENTER_WINDOW_DIVISOR).max(1).min(height);
    let x0 = width.saturating_sub(window_width) / 2;
    let y0 = height.saturating_sub(window_height) / 2;
    let mut best: Option<f64> = None;
    for y in y0..y0 + window_height {
        for x in x0..x0 + window_width {
            let z = depth[y * width + x];
            if z.is_finite() && z > 0.0 {
                best = Some(best.map_or(z, |current| current.min(z)));
            }
        }
    }
    best
}

fn default_sensor_width() -> f64 {
    36.0
}

fn default_max_coc() -> f64 {
    24.0
}

fn default_focus_mode() -> FocusMode {
    FocusMode::Manual
}

fn default_af_smoothing() -> f64 {
    0.0
}

/// Validated thin-lens parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedLens {
    /// Focal length in millimetres.
    pub focal_length_mm: f64,
    /// Sensor width in millimetres.
    pub sensor_width_mm: f64,
    /// Aperture f-number.
    pub f_stop: f64,
    /// Focus distance animation channel (world units); required for manual
    /// focus, ignored by autofocus modes.
    pub focus_distance: Option<crate::spec::AnimScalar>,
    /// Maximum CoC radius in pixels.
    pub max_coc_px: f64,
    /// Autofocus mode (default `manual`).
    pub focus_mode: FocusMode,
    /// Focus target element id, required for `autofocus_target`.
    pub focus_target_id: Option<String>,
    /// Stateless focus smoothing in `[0, 1]`; always `0` after normalization
    /// because values `> 0` are rejected explicitly.
    pub af_smoothing: f64,
    /// Brown-Conrady radial distortion `k1` in `[-1, 1]` (`0` = off).
    pub lens_distortion_k1: f64,
    /// Brown-Conrady radial distortion `k2` in `[-1, 1]` (`0` = off).
    pub lens_distortion_k2: f64,
    /// Natural `cos^4 theta` vignette strength in `[0, 1]` (`0` = off).
    pub cos4_vignette: f64,
}

impl LensSpec {
    /// Validates and normalizes thin-lens parameters.
    pub fn normalize(&self) -> Result<NormalizedLens, CompileError> {
        let err = |message: String| CompileError::InvalidGeometry {
            id: "<camera3d.lens>".to_string(),
            message,
        };
        if !self.focal_length_mm.is_finite() || self.focal_length_mm <= 0.0 {
            return Err(err(format!(
                "lens.focal_length_mm must be finite and > 0, found {}",
                self.focal_length_mm
            )));
        }
        if !self.sensor_width_mm.is_finite() || self.sensor_width_mm <= 0.0 {
            return Err(err(format!(
                "lens.sensor_width_mm must be finite and > 0, found {}",
                self.sensor_width_mm
            )));
        }
        if !self.f_stop.is_finite() || self.f_stop <= 0.0 {
            return Err(err(format!(
                "lens.f_stop must be finite and > 0, found {}",
                self.f_stop
            )));
        }
        if !self.max_coc_px.is_finite() || self.max_coc_px < 0.0 || self.max_coc_px > 128.0 {
            return Err(err(format!(
                "lens.max_coc_px must be finite and within [0, 128], found {}",
                self.max_coc_px
            )));
        }
        if let Some(channel) = &self.focus_distance {
            validate_focus_channel(channel, self.focal_length_mm)?;
        }
        if !self.af_smoothing.is_finite() || self.af_smoothing < 0.0 || self.af_smoothing > 1.0 {
            return Err(err(format!(
                "lens.af_smoothing must be finite and within [0, 1], found {}",
                self.af_smoothing
            )));
        }
        if self.af_smoothing > 0.0 {
            return Err(err(format!(
                "lens.af_smoothing {} is not supported: temporal focus smoothing would require cross-frame state, which breaks referential transparency; keep af_smoothing at 0 (stateless manual focus or per-frame autofocus)",
                self.af_smoothing
            )));
        }
        match self.focus_mode {
            FocusMode::Manual => {
                if self.focus_target_id.is_some() {
                    return Err(err(
                        "lens.focus_target_id is only valid when focus_mode is autofocus_target"
                            .to_string(),
                    ));
                }
                if self.focus_distance.is_none() {
                    return Err(err(
                        "lens.focus_distance is required when focus_mode is manual".to_string(),
                    ));
                }
            }
            FocusMode::AutofocusCenter => {
                if self.focus_target_id.is_some() {
                    return Err(err(
                        "lens.focus_target_id is only valid when focus_mode is autofocus_target"
                            .to_string(),
                    ));
                }
            }
            FocusMode::AutofocusTarget => {
                let Some(target) = &self.focus_target_id else {
                    return Err(err(
                        "autofocus_target requires lens.focus_target_id".to_string()
                    ));
                };
                if target.trim().is_empty() {
                    return Err(err("lens.focus_target_id must not be empty".to_string()));
                }
            }
        }
        let k1 = self.lens_distortion.k1;
        let k2 = self.lens_distortion.k2;
        if !k1.is_finite()
            || !(-MAX_LENS_DISTORTION_COEFFICIENT..=MAX_LENS_DISTORTION_COEFFICIENT).contains(&k1)
        {
            return Err(err(format!(
                "lens.lens_distortion.k1 must be finite and within [-1, 1], found {k1}"
            )));
        }
        if !k2.is_finite()
            || !(-MAX_LENS_DISTORTION_COEFFICIENT..=MAX_LENS_DISTORTION_COEFFICIENT).contains(&k2)
        {
            return Err(err(format!(
                "lens.lens_distortion.k2 must be finite and within [-1, 1], found {k2}"
            )));
        }
        if !self.cos4_vignette.is_finite() || !(0.0..=1.0).contains(&self.cos4_vignette) {
            return Err(err(format!(
                "lens.cos4_vignette must be finite and within [0, 1], found {}",
                self.cos4_vignette
            )));
        }
        Ok(NormalizedLens {
            focal_length_mm: self.focal_length_mm,
            sensor_width_mm: self.sensor_width_mm,
            f_stop: self.f_stop,
            focus_distance: self.focus_distance.clone(),
            max_coc_px: self.max_coc_px,
            focus_mode: self.focus_mode,
            focus_target_id: self.focus_target_id.clone(),
            af_smoothing: 0.0,
            lens_distortion_k1: k1,
            lens_distortion_k2: k2,
            cos4_vignette: self.cos4_vignette,
        })
    }
}

fn validate_focus_channel(
    channel: &crate::spec::AnimScalar,
    focal_length_mm: f64,
) -> Result<(), CompileError> {
    let err = |message: String| CompileError::InvalidGeometry {
        id: "<camera3d.lens>".to_string(),
        message,
    };
    let check = |value: f64| -> Result<(), CompileError> {
        if !value.is_finite() || value <= focal_length_mm {
            return Err(err(format!(
                "lens.focus_distance must be finite and > focal_length_mm ({focal_length_mm}), found {value}"
            )));
        }
        Ok(())
    };
    match channel {
        crate::spec::AnimScalar::Static(value) => check(*value),
        crate::spec::AnimScalar::Tween { from, to, curve } => {
            check(*from)?;
            check(*to)?;
            curve
                .validate()
                .map_err(|message| err(format!("lens.focus_distance curve: {message}")))
        }
        crate::spec::AnimScalar::Track(track) => {
            for key in &track.keyframes {
                check(key.value)?;
                key.ease_out
                    .validate()
                    .map_err(|message| err(format!("lens.focus_distance curve: {message}")))?;
            }
            Ok(())
        }
        crate::spec::AnimScalar::Expr { .. } => Ok(()),
    }
}

/// Optical bloom declaration in YAML (`camera3d.bloom`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BloomSpec {
    /// Linear luminance threshold for the bright pass (default 1.0).
    #[serde(default = "default_bloom_threshold")]
    pub threshold: f64,
    /// Soft-knee width around the threshold (default 0.5).
    #[serde(default = "default_bloom_soft_knee")]
    pub soft_knee: f64,
    /// Additive bloom intensity multiplier (default 0.5).
    #[serde(default = "default_bloom_intensity")]
    pub intensity: f64,
    /// Number of mip octaves in `[1, 8]` (default 5).
    #[serde(default = "default_bloom_octaves")]
    pub octaves: u32,
}

fn default_bloom_threshold() -> f64 {
    1.0
}
fn default_bloom_soft_knee() -> f64 {
    0.5
}
fn default_bloom_intensity() -> f64 {
    0.5
}
fn default_bloom_octaves() -> u32 {
    5
}

/// Validated optical bloom settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedBloom {
    /// Bright-pass luminance threshold.
    pub threshold: f64,
    /// Soft knee width in linear light.
    pub soft_knee: f64,
    /// Additive bloom intensity.
    pub intensity: f64,
    /// Number of mip octaves.
    pub octaves: u32,
}

impl BloomSpec {
    /// Validates and normalizes bloom parameters.
    pub fn normalize(&self) -> Result<NormalizedBloom, CompileError> {
        let err = |message: String| CompileError::InvalidGeometry {
            id: "<camera3d.bloom>".to_string(),
            message,
        };
        if !self.threshold.is_finite() || self.threshold < 0.0 || self.threshold > 64.0 {
            return Err(err(format!(
                "bloom.threshold must be finite and within [0, 64], found {}",
                self.threshold
            )));
        }
        if !self.soft_knee.is_finite() || self.soft_knee < 0.0 || self.soft_knee > 16.0 {
            return Err(err(format!(
                "bloom.soft_knee must be finite and within [0, 16], found {}",
                self.soft_knee
            )));
        }
        if !self.intensity.is_finite() || self.intensity < 0.0 || self.intensity > 16.0 {
            return Err(err(format!(
                "bloom.intensity must be finite and within [0, 16], found {}",
                self.intensity
            )));
        }
        if !(1..=8).contains(&self.octaves) {
            return Err(err(format!(
                "bloom.octaves must be within [1, 8], found {}",
                self.octaves
            )));
        }
        Ok(NormalizedBloom {
            threshold: self.threshold,
            soft_knee: self.soft_knee,
            intensity: self.intensity,
            octaves: self.octaves,
        })
    }
}

/// Opt-in linear-HDR `hdr_bloom` declaration in YAML (`camera3d.hdr_bloom`).
///
/// Unlike the soft-knee optical `bloom`, `hdr_bloom` uses a hard HDR
/// luminance threshold strictly above `1.0`, so ordinary SDR content never
/// produces glare. Absent `camera3d.hdr_bloom` keeps the pass off.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HdrBloomSpec {
    /// HDR luminance threshold in `(1.0, 64.0]` (default `1.5`).
    #[serde(default = "default_hdr_bloom_threshold")]
    pub threshold: f64,
    /// Additive bloom intensity in `[0, 16]` (default `0.6`).
    #[serde(default = "default_hdr_bloom_intensity")]
    pub intensity: f64,
    /// Gaussian blur radius in pixels in `(0, 64]` (default `8.0`).
    #[serde(default = "default_hdr_bloom_radius")]
    pub radius: f64,
}

fn default_hdr_bloom_threshold() -> f64 {
    1.5
}
fn default_hdr_bloom_intensity() -> f64 {
    0.6
}
fn default_hdr_bloom_radius() -> f64 {
    8.0
}

/// Validated opt-in linear-HDR bloom settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedHdrBloom {
    /// HDR luminance threshold in `(1.0, 64.0]`.
    pub threshold: f64,
    /// Additive bloom intensity in `[0, 16]`.
    pub intensity: f64,
    /// Gaussian blur radius in pixels in `(0, 64]`.
    pub radius: f64,
}

impl HdrBloomSpec {
    /// Validates and normalizes `hdr_bloom` parameters.
    pub fn normalize(&self) -> Result<NormalizedHdrBloom, CompileError> {
        let err = |message: String| CompileError::InvalidGeometry {
            id: "<camera3d.hdr_bloom>".to_string(),
            message,
        };
        if !self.threshold.is_finite() || self.threshold <= 1.0 || self.threshold > 64.0 {
            return Err(err(format!(
                "hdr_bloom.threshold must be finite and within (1.0, 64.0], found {}",
                self.threshold
            )));
        }
        if !self.intensity.is_finite() || !(0.0..=16.0).contains(&self.intensity) {
            return Err(err(format!(
                "hdr_bloom.intensity must be finite and within [0, 16], found {}",
                self.intensity
            )));
        }
        if !self.radius.is_finite() || self.radius <= 0.0 || self.radius > 64.0 {
            return Err(err(format!(
                "hdr_bloom.radius must be finite and within (0, 64], found {}",
                self.radius
            )));
        }
        Ok(NormalizedHdrBloom {
            threshold: self.threshold,
            intensity: self.intensity,
            radius: self.radius,
        })
    }
}

/// Linear HDR framebuffer with a per-pixel linear view-space depth buffer.
///
/// `rgba` stores linear premultiplied RGBA. The physical camera pipeline keeps
/// RGB values unclamped until tone mapping; alpha stays in `[0, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct HdrBuffer {
    /// Buffer width in pixels.
    pub width: usize,
    /// Buffer height in pixels.
    pub height: usize,
    /// Row-major linear premultiplied RGBA pixels.
    pub rgba: Vec<[f64; 4]>,
    /// Row-major linear view-space depth (`f64::INFINITY` for background).
    pub depth: Vec<f64>,
}

impl HdrBuffer {
    /// Creates a transparent black HDR buffer with infinite depth.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        let len = width.saturating_mul(height);
        Self {
            width,
            height,
            rgba: vec![[0.0; 4]; len],
            depth: vec![f64::INFINITY; len],
        }
    }

    /// Returns the number of pixels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rgba.len()
    }

    /// Returns true when the buffer has zero pixels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rgba.is_empty()
    }

    /// Adds `sample * weight` into this buffer (RGBA only; depth is managed by
    /// the caller).
    pub fn add_weighted(&mut self, sample: &Self, weight: f64) -> Result<(), CompileError> {
        if self.width != sample.width || self.height != sample.height {
            return Err(CompileError::InvalidGeometry {
                id: "<camera3d>".to_string(),
                message: format!(
                    "HDR accumulation size mismatch: {}x{} vs {}x{}",
                    self.width, self.height, sample.width, sample.height
                ),
            });
        }
        for (dst, src) in self.rgba.iter_mut().zip(sample.rgba.iter()) {
            for channel in 0..4 {
                dst[channel] += src[channel] * weight;
            }
        }
        Ok(())
    }

    /// Multiplies RGB channels by a constant scalar (alpha is unchanged).
    pub fn multiply_rgb(&mut self, scale: f64) {
        for pixel in &mut self.rgba {
            for channel in &mut pixel[..3] {
                *channel *= scale;
            }
        }
    }
}

/// Converts one sRGB-encoded channel in `[0, 1]` to linear Rec.709 light.
#[must_use]
pub fn srgb_to_linear(channel: f64) -> f64 {
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        pow_f64((c + 0.055) / 1.055, 2.4)
    }
}

/// Converts one linear Rec.709 channel to sRGB in `[0, 1]`.
#[must_use]
pub fn linear_to_srgb(channel: f64) -> f64 {
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        (1.055 * pow_f64(c, 1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}

/// Converts linear RGB to sRGB-encoded RGB.
#[must_use]
pub fn linear_rgb_to_srgb(rgb: [f64; 3]) -> [f64; 3] {
    [
        linear_to_srgb(rgb[0]),
        linear_to_srgb(rgb[1]),
        linear_to_srgb(rgb[2]),
    ]
}

/// Converts sRGB-encoded RGB to linear Rec.709 RGB.
#[must_use]
pub fn srgb_rgb_to_linear(rgb: [f64; 3]) -> [f64; 3] {
    [
        srgb_to_linear(rgb[0]),
        srgb_to_linear(rgb[1]),
        srgb_to_linear(rgb[2]),
    ]
}

/// Returns the exposure multiplier for `exposure_ev` EV stops: `2^ev`.
#[must_use]
pub fn exposure_multiplier(exposure_ev: f64) -> f64 {
    pow_f64(2.0, exposure_ev)
}

/// Reinhard tone map (`x / (1 + x)`).
#[must_use]
pub fn reinhard_channel(x: f64) -> f64 {
    let x = x.max(0.0);
    if !x.is_finite() {
        return 1.0;
    }
    x / (1.0 + x)
}

/// ACES Filmic fitted curve (Krzysztof Narkowicz 2015).
#[must_use]
pub fn aces_filmic_channel(x: f64) -> f64 {
    const A: f64 = 2.51;
    const B: f64 = 0.03;
    const C: f64 = 2.43;
    const D: f64 = 0.59;
    const E: f64 = 0.14;
    let x = x.max(0.0);
    if !x.is_finite() {
        return 1.0;
    }
    let mapped = (x * (A * x + B)) / (x * (C * x + D) + E);
    mapped.clamp(0.0, 1.0)
}

/// AgX inset matrix (linear sRGB -> AgX working primaries).
const AGX_INSET: [[f64; 3]; 3] = [
    [0.842_479_062_253_094, 0.078_433_6, 0.079_223_745_147_764_3],
    [
        0.042_328_242_261_012_3,
        0.878_468_636_469_772,
        0.079_166_127_460_543_4,
    ],
    [0.042_375_654_905_705_1, 0.078_433_6, 0.879_142_973_793_104],
];

/// AgX outset matrix (AgX working primaries -> linear sRGB).
const AGX_OUTSET: [[f64; 3]; 3] = [
    [
        1.196_879_005_120_17,
        -0.098_020_881_140_136_8,
        -0.099_029_744_079_720_5,
    ],
    [
        -0.052_896_851_757_456_2,
        1.151_903_129_904_17,
        -0.098_961_176_844_843_3,
    ],
    [
        -0.052_971_635_514_443_8,
        -0.098_043_450_117_124_1,
        1.151_073_672_641_16,
    ],
];

const AGX_MIN_EV: f64 = -12.473_93;
const AGX_MAX_EV: f64 = 4.026_069;

fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn log2_deterministic(x: f64) -> f64 {
    // ln(x) / ln(2), using fixed-iteration math helpers.
    const LN2: f64 = std::f64::consts::LN_2;
    ln_f64(x) / LN2
}

fn agx_channel_curve(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    // AgX base contrast sigmoid approximation (smoothstep) followed by
    // slight toe/shoulder shaping close to the published curve.
    x * x * (3.0 - 2.0 * x)
}

/// AgX tone map on linear RGB (Sobotka AgX log encoding + inset/outset).
#[must_use]
pub fn agx_rgb(rgb: [f64; 3]) -> [f64; 3] {
    let inset = mat3_mul_vec(AGX_INSET, rgb.map(|v| v.max(0.0)));
    let mut encoded = [0.0_f64; 3];
    for channel in 0..3 {
        let safe = inset[channel].max(1.0e-10);
        let log_c = log2_deterministic(safe);
        let normalized = ((log_c - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV)).clamp(0.0, 1.0);
        encoded[channel] = agx_channel_curve(normalized);
    }
    let outset = mat3_mul_vec(AGX_OUTSET, encoded);
    [
        outset[0].clamp(0.0, 1.0),
        outset[1].clamp(0.0, 1.0),
        outset[2].clamp(0.0, 1.0),
    ]
}

/// Applies a scalar tone-map curve (Reinhard/ACES; AgX evaluated per channel
/// for scalar callers; prefer [`tone_map_rgb`] for color).
#[must_use]
pub fn tone_map_channel(tone_map: ToneMap, x: f64) -> f64 {
    match tone_map {
        ToneMap::None => {
            if x.is_finite() {
                x.clamp(0.0, 1.0)
            } else if x.is_sign_positive() {
                1.0
            } else {
                0.0
            }
        }
        ToneMap::Reinhard => reinhard_channel(x),
        ToneMap::AcesFilmic => aces_filmic_channel(x),
        ToneMap::Agx => {
            let mapped = agx_rgb([x.max(0.0); 3]);
            (mapped[0] + mapped[1] + mapped[2]) / 3.0
        }
    }
}

/// Applies the selected tone map to linear RGB, returning linear display RGB.
#[must_use]
pub fn tone_map_rgb(tone_map: ToneMap, rgb: [f64; 3]) -> [f64; 3] {
    match tone_map {
        ToneMap::None => [
            tone_map_channel(tone_map, rgb[0]),
            tone_map_channel(tone_map, rgb[1]),
            tone_map_channel(tone_map, rgb[2]),
        ],
        ToneMap::Reinhard => [
            reinhard_channel(rgb[0]),
            reinhard_channel(rgb[1]),
            reinhard_channel(rgb[2]),
        ],
        ToneMap::AcesFilmic => [
            aces_filmic_channel(rgb[0]),
            aces_filmic_channel(rgb[1]),
            aces_filmic_channel(rgb[2]),
        ],
        ToneMap::Agx => agx_rgb(rgb),
    }
}

/// Deterministic sub-frame sample times for a physical shutter.
///
/// Uses the exact formula from the camera model:
/// `t_k = frame + (phase_deg + (k + 0.5) / samples * angle_deg) / 360`.
/// With `samples <= 1` returns `[frame]` so the single-pass path is exact.
#[must_use]
pub fn shutter_sample_times(frame: f64, shutter: &NormalizedShutter) -> Vec<f64> {
    if shutter.samples <= 1 {
        return vec![frame];
    }
    let samples = shutter.samples as f64;
    let mut times = Vec::with_capacity(shutter.samples as usize);
    for k in 0..shutter.samples {
        let offset_deg = shutter.phase_deg + (f64::from(k) + 0.5) / samples * shutter.angle_deg;
        times.push(frame + offset_deg / 360.0);
    }
    times
}

/// Screen-space motion threshold below which adaptive shutter sampling uses a
/// single center-frame sample (pixels across the shutter interval).
pub const ADAPTIVE_SHUTTER_STATIC_PX: f64 = 0.25;

/// Target maximum projected displacement per sub-frame sample (pixels).
pub const ADAPTIVE_SHUTTER_STEP_PX: f64 = 0.5;

/// Chooses a deterministic, stateless sample count for the configured shutter.
///
/// `max_displacement_px` is the maximum projected screen-space displacement of
/// any active element or the camera across the shutter open interval. When the
/// displacement is at or below [`ADAPTIVE_SHUTTER_STATIC_PX`], one center-frame
/// sample is used (bit-identical to `samples: 1`). Otherwise the count scales
/// up in powers of two until each sub-frame step is at most
/// [`ADAPTIVE_SHUTTER_STEP_PX`], capped at `configured_samples`. Non-finite
/// displacement (for example, an element appearing/disappearing inside the
/// shutter window) always uses the full configured sample count.
#[must_use]
pub fn adaptive_shutter_sample_count(configured_samples: u32, max_displacement_px: f64) -> u32 {
    if configured_samples <= 1 {
        return 1;
    }
    if !max_displacement_px.is_finite() {
        return configured_samples;
    }
    if max_displacement_px <= ADAPTIVE_SHUTTER_STATIC_PX {
        return 1;
    }
    let mut count = 2_u32.min(configured_samples);
    while count < configured_samples
        && f64::from(count) * ADAPTIVE_SHUTTER_STEP_PX < max_displacement_px
    {
        count = count.saturating_mul(2).min(configured_samples);
    }
    count.max(2).min(configured_samples)
}

/// Thin-lens circle of confusion in millimetres (magnitude).
///
/// Implements `CoC_mm = |z - d| / z * (f^2 / (N * (d - f)))` where `f` is
/// focal length, `N` is f-stop, `d` is focus distance and `z` is the pixel's
/// linear view-space depth. `z == d` yields exactly zero.
#[must_use]
pub fn thin_lens_coc_mm(focal_length_mm: f64, f_stop: f64, focus_distance: f64, z: f64) -> f64 {
    let denominator = f_stop * (focus_distance - focal_length_mm);
    if denominator.abs() <= 1.0e-15 || focal_length_mm <= 0.0 || z <= 0.0 {
        return 0.0;
    }
    let lens_term = (focal_length_mm * focal_length_mm) / denominator;
    let depth_term = if z.is_finite() {
        (z - focus_distance).abs() / z
    } else {
        1.0
    };
    (depth_term * lens_term).abs()
}

/// Converts a CoC in millimetres to pixels on a sensor of `sensor_width_mm`.
#[must_use]
pub fn coc_mm_to_pixels(coc_mm: f64, image_width: usize, sensor_width_mm: f64) -> f64 {
    if sensor_width_mm <= 0.0 || image_width == 0 {
        return 0.0;
    }
    coc_mm * image_width as f64 / sensor_width_mm
}

/// Circle-of-confusion radius in pixels for a view-space depth.
#[must_use]
pub fn thin_lens_coc_px(lens: &NormalizedLens, focus_distance: f64, width: usize, z: f64) -> f64 {
    let mm = thin_lens_coc_mm(lens.focal_length_mm, lens.f_stop, focus_distance, z);
    let px = coc_mm_to_pixels(mm, width, lens.sensor_width_mm);
    px.abs().min(lens.max_coc_px)
}

/// Applies depth-aware thin-lens gather bokeh to a linear HDR buffer.
///
/// Uses deterministic Vogel-disk (sunflower) taps weighted by each tap's own
/// CoC so blurred foreground elements bleed naturally over the background
/// while sharp background areas do not halo over nearer foreground objects.
pub fn apply_dof_hdr(
    buffer: &mut HdrBuffer,
    lens: &NormalizedLens,
    focus_distance: f64,
) -> Result<(), CompileError> {
    if buffer.width == 0 || buffer.height == 0 || lens.max_coc_px <= 0.0 {
        return Ok(());
    }
    if !focus_distance.is_finite() || focus_distance <= lens.focal_length_mm {
        return Err(CompileError::InvalidGeometry {
            id: "<camera3d.lens>".to_string(),
            message: format!(
                "lens.focus_distance must be finite and > focal_length_mm ({}), found {focus_distance}",
                lens.focal_length_mm
            ),
        });
    }
    let expected =
        buffer
            .width
            .checked_mul(buffer.height)
            .ok_or_else(|| CompileError::InvalidGeometry {
                id: "<camera3d>".to_string(),
                message: "DOF buffer dimensions overflow".to_string(),
            })?;
    if buffer.rgba.len() != expected || buffer.depth.len() != expected {
        return Err(CompileError::InvalidGeometry {
            id: "<camera3d>".to_string(),
            message: "DOF buffer length does not match width*height".to_string(),
        });
    }
    let width = buffer.width;
    let height = buffer.height;
    let mut coc = Vec::with_capacity(expected);
    let mut any_blur = false;
    for &depth in &buffer.depth {
        let radius = if depth.is_finite() && depth > 0.0 {
            thin_lens_coc_px(lens, focus_distance, width, depth)
        } else {
            let infinite = thin_lens_coc_mm(
                lens.focal_length_mm,
                lens.f_stop,
                focus_distance,
                f64::INFINITY,
            );
            coc_mm_to_pixels(infinite, width, lens.sensor_width_mm).min(lens.max_coc_px)
        };
        if radius >= 0.5 {
            any_blur = true;
        }
        coc.push(radius);
    }
    if !any_blur {
        return Ok(());
    }
    // Foreground-bleed reach: exact separable max filter over the CoC map
    // (mirrored by the GPU DOF prepass) so nearer out-of-focus silhouettes
    // bleed softly across sharper background pixels.
    let half = (lens.max_coc_px.ceil().max(0.0) as usize).min(width.max(height));
    let mut reach_h = vec![0.0_f64; expected];
    for y in 0..height {
        for x in 0..width {
            let mut best = 0.0_f64;
            let x0 = x.saturating_sub(half);
            let x1 = (x + half).min(width - 1);
            for sx in x0..=x1 {
                best = best.max(coc[y * width + sx]);
            }
            reach_h[y * width + x] = best;
        }
    }
    let mut reach = vec![0.0_f64; expected];
    for y in 0..height {
        let y0 = y.saturating_sub(half);
        let y1 = (y + half).min(height - 1);
        for x in 0..width {
            let mut best = 0.0_f64;
            for sy in y0..=y1 {
                best = best.max(reach_h[sy * width + x]);
            }
            reach[y * width + x] = best;
        }
    }
    let source = buffer.rgba.clone();
    let mut output = source.clone();
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let center_radius = coc[index];
            let gather_radius = center_radius.max(reach[index]);
            if gather_radius < 0.5 {
                continue;
            }
            let taps: usize = if gather_radius < 2.0 {
                8
            } else if gather_radius < 6.0 {
                16
            } else {
                32
            };
            let center_depth = buffer.depth[index];
            let center_sharp = center_radius < 0.5;
            let mut acc = [0.0_f64; 4];
            let mut weight_sum = 0.0;
            // Always include the center sample so normalization stays stable.
            let center_weight = 1.0;
            for channel in 0..4 {
                acc[channel] += source[index][channel] * center_weight;
            }
            weight_sum += center_weight;
            for k in 0..taps {
                let fraction = (k as f64 + 0.5) / taps as f64;
                let tap_radius = gather_radius * sqrt_f64(fraction);
                let (sin_t, cos_t) = sin_cos_rad(k as f64 * GOLDEN_ANGLE);
                let sx = x as f64 + tap_radius * cos_t;
                let sy = y as f64 + tap_radius * sin_t;
                let neighbor_x = sx.floor().clamp(0.0, (width - 1) as f64) as usize;
                let neighbor_y = sy.floor().clamp(0.0, (height - 1) as f64) as usize;
                let neighbor_index = neighbor_y * width + neighbor_x;
                let neighbor_radius = coc[neighbor_index];
                let neighbor_depth = buffer.depth[neighbor_index];
                let depth_rel = relative_depth_optics(neighbor_depth, center_depth);
                // Depth-aware weight: nearer out-of-focus foreground bleeds
                // softly over background; farther background contributes only
                // through its own CoC; same-depth samples keep the physical
                // energy-conserving gather.
                let weight = if center_sharp {
                    if depth_rel < 0 && neighbor_radius > 0.0 {
                        (1.0 - tap_radius / neighbor_radius.max(1.0e-6)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else if depth_rel < 0 {
                    if neighbor_radius > 0.0 {
                        (1.0 - tap_radius / neighbor_radius.max(1.0e-6)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else if depth_rel > 0 {
                    (neighbor_radius / tap_radius.max(1.0e-6)).clamp(0.0, 1.0)
                } else {
                    (neighbor_radius / tap_radius.max(1.0e-6)).clamp(0.05, 1.0)
                };
                if weight > 0.0 {
                    let sample = bilinear_rgba(&source, width, height, sx, sy);
                    for channel in 0..4 {
                        acc[channel] += sample[channel] * weight;
                    }
                    weight_sum += weight;
                }
            }
            if weight_sum > 0.0 {
                for channel in 0..4 {
                    output[index][channel] = acc[channel] / weight_sum;
                }
            }
        }
    }
    buffer.rgba = output;
    Ok(())
}

fn relative_depth_optics(neighbor: f64, center: f64) -> i8 {
    if neighbor.is_finite() && center.is_finite() {
        if neighbor > center + 1.0e-3 {
            1
        } else if neighbor < center - 1.0e-3 {
            -1
        } else {
            0
        }
    } else if neighbor.is_infinite() && center.is_finite() {
        1
    } else if neighbor.is_finite() && center.is_infinite() {
        -1
    } else {
        0
    }
}

fn bilinear_rgba(source: &[[f64; 4]], width: usize, height: usize, sx: f64, sy: f64) -> [f64; 4] {
    let fx = (sx - 0.5).clamp(0.0, width.saturating_sub(1) as f64);
    let fy = (sy - 0.5).clamp(0.0, height.saturating_sub(1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;
    let p00 = source[y0 * width + x0];
    let p10 = source[y0 * width + x1];
    let p01 = source[y1 * width + x0];
    let p11 = source[y1 * width + x1];
    let mut out = [0.0_f64; 4];
    for channel in 0..4 {
        let top = p00[channel] * (1.0 - tx) + p10[channel] * tx;
        let bottom = p01[channel] * (1.0 - tx) + p11[channel] * tx;
        out[channel] = top * (1.0 - ty) + bottom * ty;
    }
    out
}

/// Gaussian kernel (`sum = 1`) for a deterministic linear-light blur.
fn linear_gaussian_kernel(sigma: f64) -> Vec<f64> {
    if !sigma.is_finite() || sigma <= 1.0e-9 {
        return vec![1.0];
    }
    let half = (3.0 * sigma).ceil().clamp(1.0, 128.0) as i64;
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut kernel = Vec::with_capacity((half * 2 + 1) as usize);
    let mut sum = 0.0;
    for i in -half..=half {
        let x = i as f64;
        let weight = exp_f64(-(x * x) * inv2s2);
        kernel.push(weight);
        sum += weight;
    }
    if sum > 0.0 {
        for weight in &mut kernel {
            *weight /= sum;
        }
    }
    kernel
}

struct OpticalPlane {
    width: usize,
    height: usize,
    pixels: Vec<[f64; 4]>,
}

fn plane_from_bright_pass(buffer: &HdrBuffer, bloom: &NormalizedBloom) -> OpticalPlane {
    let mut pixels = Vec::with_capacity(buffer.rgba.len());
    let knee = bloom.soft_knee;
    for pixel in &buffer.rgba {
        let rgb = [pixel[0], pixel[1], pixel[2]];
        let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        let factor = if knee > 1.0e-12 {
            if luma <= bloom.threshold - knee {
                0.0
            } else if luma < bloom.threshold + knee {
                let soft = luma - bloom.threshold + knee;
                let contribution = soft * soft / (4.0 * knee);
                contribution / luma.max(1.0e-12)
            } else {
                (luma - bloom.threshold) / luma.max(1.0e-12)
            }
        } else if luma > bloom.threshold {
            (luma - bloom.threshold) / luma.max(1.0e-12)
        } else {
            0.0
        };
        pixels.push([rgb[0] * factor, rgb[1] * factor, rgb[2] * factor, 1.0]);
    }
    OpticalPlane {
        width: buffer.width,
        height: buffer.height,
        pixels,
    }
}

fn blur_plane(plane: &OpticalPlane, sigma: f64) -> OpticalPlane {
    let kernel = linear_gaussian_kernel(sigma);
    let half = (kernel.len() / 2) as i64;
    let width = plane.width;
    let height = plane.height;
    let mut temp = vec![[0.0_f64; 4]; plane.pixels.len()];
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 4];
            for (k, weight) in kernel.iter().enumerate() {
                let sx = (x as i64 + k as i64 - half).clamp(0, width as i64 - 1) as usize;
                let pixel = plane.pixels[y * width + sx];
                for channel in 0..4 {
                    acc[channel] += pixel[channel] * weight;
                }
            }
            temp[y * width + x] = acc;
        }
    }
    let mut out = vec![[0.0_f64; 4]; plane.pixels.len()];
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 4];
            for (k, weight) in kernel.iter().enumerate() {
                let sy = (y as i64 + k as i64 - half).clamp(0, height as i64 - 1) as usize;
                let pixel = temp[sy * width + x];
                for channel in 0..4 {
                    acc[channel] += pixel[channel] * weight;
                }
            }
            out[y * width + x] = acc;
        }
    }
    OpticalPlane {
        width,
        height,
        pixels: out,
    }
}

fn resample_axis_box(
    source: &[[f64; 4]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    horizontal: bool,
) -> Vec<[f64; 4]> {
    if horizontal {
        let mut out = vec![[0.0_f64; 4]; dst_w * src_h];
        let scale = src_w as f64 / dst_w.max(1) as f64;
        for y in 0..src_h {
            for x in 0..dst_w {
                let start = x as f64 * scale;
                let end = (x + 1) as f64 * scale;
                let mut acc = [0.0_f64; 4];
                let mut weight_sum = 0.0;
                let first = start.floor() as usize;
                let last = end.ceil().min(src_w as f64) as usize;
                for sx in first..last.min(src_w) {
                    let overlap = (end.min(sx as f64 + 1.0) - start.max(sx as f64)).max(0.0);
                    if overlap <= 0.0 {
                        continue;
                    }
                    let pixel = source[y * src_w + sx];
                    for channel in 0..4 {
                        acc[channel] += pixel[channel] * overlap;
                    }
                    weight_sum += overlap;
                }
                if weight_sum > 0.0 {
                    for channel in &mut acc {
                        *channel /= weight_sum;
                    }
                }
                out[y * dst_w + x] = acc;
            }
        }
        out
    } else {
        let mut out = vec![[0.0_f64; 4]; src_w * dst_w];
        let scale = src_h as f64 / dst_w.max(1) as f64;
        for y in 0..dst_w {
            let start = y as f64 * scale;
            let end = (y + 1) as f64 * scale;
            let first = start.floor() as usize;
            let last = end.ceil().min(src_h as f64) as usize;
            for x in 0..src_w {
                let mut acc = [0.0_f64; 4];
                let mut weight_sum = 0.0;
                for sy in first..last.min(src_h) {
                    let overlap = (end.min(sy as f64 + 1.0) - start.max(sy as f64)).max(0.0);
                    if overlap <= 0.0 {
                        continue;
                    }
                    let pixel = source[sy * src_w + x];
                    for channel in 0..4 {
                        acc[channel] += pixel[channel] * overlap;
                    }
                    weight_sum += overlap;
                }
                if weight_sum > 0.0 {
                    for channel in &mut acc {
                        *channel /= weight_sum;
                    }
                }
                out[y * src_w + x] = acc;
            }
        }
        out
    }
}

fn downsample_plane(plane: &OpticalPlane) -> OpticalPlane {
    let out_w = plane.width.max(1).div_ceil(2);
    let out_h = plane.height.max(1).div_ceil(2);
    let horizontal = resample_axis_box(&plane.pixels, plane.width, plane.height, out_w, true);
    let pixels = resample_axis_box(&horizontal, out_w, plane.height, out_h, false);
    OpticalPlane {
        width: out_w,
        height: out_h,
        pixels,
    }
}

fn upsample_plane(plane: &OpticalPlane, out_w: usize, out_h: usize) -> Vec<[f64; 4]> {
    let mut out = vec![[0.0_f64; 4]; out_w * out_h];
    let src_w = plane.width;
    let src_h = plane.height;
    for y in 0..out_h {
        let src_y = ((y as f64 + 0.5) * src_h as f64 / out_h as f64) - 0.5;
        for x in 0..out_w {
            let src_x = ((x as f64 + 0.5) * src_w as f64 / out_w as f64) - 0.5;
            let fx = src_x.clamp(0.0, src_w.saturating_sub(1) as f64);
            let fy = src_y.clamp(0.0, src_h.saturating_sub(1) as f64);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let y1 = (y0 + 1).min(src_h - 1);
            let tx = fx - x0 as f64;
            let ty = fy - y0 as f64;
            let p00 = plane.pixels[y0 * src_w + x0];
            let p10 = plane.pixels[y0 * src_w + x1];
            let p01 = plane.pixels[y1 * src_w + x0];
            let p11 = plane.pixels[y1 * src_w + x1];
            let mut pixel = [0.0_f64; 4];
            for channel in 0..4 {
                let top = p00[channel] * (1.0 - tx) + p10[channel] * tx;
                let bottom = p01[channel] * (1.0 - tx) + p11[channel] * tx;
                pixel[channel] = top * (1.0 - ty) + bottom * ty;
            }
            out[y * out_w + x] = pixel;
        }
    }
    out
}

/// Applies energy-conserving optical bloom/glare in linear HDR.
///
/// Bright pixels pass through a soft-knee threshold, then a multi-octave mip
/// pyramid (downsample -> separable Gaussian blur) is normalized-weighted and
/// bilinearly upsampled back to full resolution before an additive linear mix.
pub fn apply_bloom_hdr(
    buffer: &mut HdrBuffer,
    bloom: &NormalizedBloom,
) -> Result<(), CompileError> {
    let expected =
        buffer
            .width
            .checked_mul(buffer.height)
            .ok_or_else(|| CompileError::InvalidGeometry {
                id: "<camera3d.bloom>".to_string(),
                message: "bloom buffer dimensions overflow".to_string(),
            })?;
    if buffer.rgba.len() != expected || buffer.depth.len() != expected {
        return Err(CompileError::InvalidGeometry {
            id: "<camera3d.bloom>".to_string(),
            message: "bloom buffer length does not match width*height".to_string(),
        });
    }
    if buffer.width == 0 || buffer.height == 0 || bloom.intensity <= 0.0 {
        return Ok(());
    }
    let full_w = buffer.width;
    let full_h = buffer.height;
    let mut levels = Vec::with_capacity(bloom.octaves as usize + 1);
    let mut current = blur_plane(&plane_from_bright_pass(buffer, bloom), 1.0);
    levels.push(OpticalPlane {
        width: current.width,
        height: current.height,
        pixels: current.pixels.clone(),
    });
    for _ in 0..bloom.octaves {
        let down = downsample_plane(&current);
        let blurred = blur_plane(&down, 1.0);
        current = blurred;
        levels.push(OpticalPlane {
            width: current.width,
            height: current.height,
            pixels: current.pixels.clone(),
        });
    }
    // Normalized convex weights (1, 1/2, 1/4, ...) keep total energy equal to
    // the bright-pass energy for any uniform input.
    let mut weights = Vec::with_capacity(levels.len());
    let mut weight = 1.0_f64;
    let mut weight_total = 0.0_f64;
    for _ in 0..levels.len() {
        weights.push(weight);
        weight_total += weight;
        weight *= 0.5;
    }
    let mut bloom_full = vec![[0.0_f64; 4]; expected];
    for (level, raw_weight) in levels.iter().zip(weights.iter()) {
        let weight = raw_weight / weight_total;
        let upsampled = upsample_plane(level, full_w, full_h);
        for (acc, sample) in bloom_full.iter_mut().zip(upsampled.iter()) {
            for channel in 0..4 {
                acc[channel] += sample[channel] * weight;
            }
        }
    }
    for (dst, halo) in buffer.rgba.iter_mut().zip(bloom_full.iter()) {
        for channel in 0..3 {
            dst[channel] += halo[channel] * bloom.intensity;
        }
    }
    Ok(())
}

/// Converts a rendered premultiplied display-space RGBA buffer over an sRGB
/// background into a linear HDR buffer. Depth is copied directly.
#[must_use]
pub fn display_rgba_to_hdr(
    width: usize,
    height: usize,
    premultiplied_srgb: &[[f64; 4]],
    depth: &[f64],
    background_srgb: [f64; 3],
) -> HdrBuffer {
    let background = srgb_rgb_to_linear(background_srgb);
    let mut rgba = Vec::with_capacity(width.saturating_mul(height));
    for pixel in premultiplied_srgb {
        let alpha = pixel[3].clamp(0.0, 1.0);
        let mut out = [0.0_f64; 4];
        if alpha > 1.0e-12 {
            for channel in 0..3 {
                let straight = (pixel[channel] / alpha).clamp(0.0, 1.0);
                let linear_premul = srgb_to_linear(straight) * alpha;
                out[channel] = linear_premul + background[channel] * (1.0 - alpha);
            }
        } else {
            out[..3].copy_from_slice(&background);
        }
        out[3] = 1.0;
        rgba.push(out);
    }
    HdrBuffer {
        width,
        height,
        rgba,
        depth: depth.to_vec(),
    }
}

/// Applies exposure, bloom, tone mapping, and sRGB encoding to an HDR buffer,
/// returning normalized display RGB pixels ready for a [`crate::composite::Canvas`].
///
/// Order: linear exposure (`2^ev`) -> linear optical bloom -> filmic tone map ->
/// sRGB transfer encoding.
pub fn finalize_hdr_to_srgb(
    buffer: &HdrBuffer,
    exposure_ev: f64,
    bloom: Option<&NormalizedBloom>,
    tone_map: ToneMap,
) -> Result<Vec<[f64; 3]>, CompileError> {
    let exposure = exposure_multiplier(exposure_ev);
    let mut exposed = buffer.clone();
    exposed.multiply_rgb(exposure);
    if let Some(bloom) = bloom {
        apply_bloom_hdr(&mut exposed, bloom)?;
    }
    let mut out = Vec::with_capacity(exposed.rgba.len());
    for pixel in &exposed.rgba {
        let mapped = tone_map_rgb(tone_map, [pixel[0], pixel[1], pixel[2]]);
        out.push(linear_rgb_to_srgb(mapped));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "{a} != {b} (eps {eps})");
    }

    fn lens(f_stop: f64) -> NormalizedLens {
        NormalizedLens {
            focal_length_mm: 35.0,
            sensor_width_mm: 36.0,
            f_stop,
            focus_distance: Some(crate::spec::AnimScalar::Static(1500.0)),
            max_coc_px: 24.0,
            focus_mode: FocusMode::Manual,
            focus_target_id: None,
            af_smoothing: 0.0,
            lens_distortion_k1: 0.0,
            lens_distortion_k2: 0.0,
            cos4_vignette: 0.0,
        }
    }

    #[test]
    fn adaptive_shutter_sample_count_scales_deterministically() {
        for (configured, displacement, expected) in [
            (1_u32, 0.0_f64, 1_u32),
            (1, 100.0, 1),
            (8, 0.0, 1),
            (8, 0.25, 1),
            (8, 0.26, 2),
            (8, 0.5, 2),
            (8, 1.0, 2),
            (8, 1.01, 4),
            (8, 2.0, 4),
            (8, 2.01, 8),
            (8, 100.0, 8),
            (8, f64::INFINITY, 8),
            (8, f64::NAN, 8),
            (4, 2.01, 4),
            (2, 100.0, 2),
            (32, 8.1, 32),
        ] {
            assert_eq!(
                adaptive_shutter_sample_count(configured, displacement),
                expected,
                "configured={configured} displacement={displacement}"
            );
        }
    }

    #[test]
    fn srgb_linear_round_trip_and_known_values() {
        for value in [0.0, 0.01, 0.05, 0.18, 0.5, 0.75, 1.0] {
            let round = linear_to_srgb(srgb_to_linear(value));
            approx(round, value, 1.0e-9);
        }
        approx(srgb_to_linear(0.5), 0.214_041_14, 1.0e-5);
        approx(srgb_to_linear(1.0), 1.0, 1.0e-12);
        approx(linear_to_srgb(1.0), 1.0, 1.0e-12);
    }

    #[test]
    fn filmic_tone_maps_are_monotonic_and_bounded() {
        let samples = [0.0, 0.002, 0.01, 0.05, 0.18, 0.5, 1.0, 2.0, 4.0, 16.0];
        for tone_map in [ToneMap::Reinhard, ToneMap::AcesFilmic, ToneMap::Agx] {
            let mut previous = -1.0;
            for x in samples {
                let mapped = tone_map_channel(tone_map, x);
                assert!(mapped.is_finite(), "{tone_map:?} at {x}");
                assert!(
                    (0.0..=1.0).contains(&mapped),
                    "{tone_map:?} at {x}: {mapped}"
                );
                assert!(
                    mapped >= previous,
                    "{tone_map:?} not monotonic at {x}: {mapped} < {previous}"
                );
                previous = mapped;
            }
            approx(tone_map_channel(tone_map, 0.0), 0.0, 1.0e-6);
        }
        approx(tone_map_channel(ToneMap::None, 4.0), 1.0, 1.0e-12);
        approx(tone_map_channel(ToneMap::Reinhard, 1.0), 0.5, 1.0e-12);
    }

    #[test]
    fn thin_lens_coc_is_zero_at_focus_and_monotonic() {
        let lens_a = lens(2.8);
        let focus = 1500.0;
        assert_eq!(
            thin_lens_coc_mm(35.0, 2.8, focus, focus),
            0.0,
            "pixels at focus distance must have zero CoC"
        );
        approx(thin_lens_coc_px(&lens_a, focus, 1080, focus), 0.0, 1.0e-12);
        let far1 = thin_lens_coc_px(&lens_a, focus, 1080, 1700.0);
        let far2 = thin_lens_coc_px(&lens_a, focus, 1080, 2200.0);
        let far3 = thin_lens_coc_px(&lens_a, focus, 1080, 3000.0);
        assert!(far1 > 0.0);
        assert!(
            far1 < far2 && far2 < far3,
            "far CoC must increase with distance"
        );
        let near1 = thin_lens_coc_px(&lens_a, focus, 1080, 1400.0);
        let near2 = thin_lens_coc_px(&lens_a, focus, 1080, 1000.0);
        let near3 = thin_lens_coc_px(&lens_a, focus, 1080, 500.0);
        assert!(near1 > 0.0);
        assert!(
            near1 < near2 && near2 < near3,
            "near CoC must grow away from focus"
        );
        let wide = lens(1.4);
        assert!(
            thin_lens_coc_px(&wide, focus, 1080, 2200.0)
                > thin_lens_coc_px(&lens_a, focus, 1080, 2200.0),
            "lower f-stop must produce larger blur"
        );
        assert!(thin_lens_coc_px(&lens_a, focus, 1080, 2200.0) <= lens_a.max_coc_px);
    }

    #[test]
    fn shutter_samples_match_exact_formula() {
        let shutter = NormalizedShutter {
            angle_deg: 180.0,
            phase_deg: -90.0,
            samples: 8,
            mode: ShutterMode::Samples,
        };
        let times = shutter_sample_times(10.0, &shutter);
        assert_eq!(times.len(), 8);
        for (k, t) in times.iter().enumerate() {
            let expected = 10.0 + (-90.0 + (k as f64 + 0.5) / 8.0 * 180.0) / 360.0;
            approx(*t, expected, 1.0e-12);
        }
        let single = NormalizedShutter {
            angle_deg: 180.0,
            phase_deg: -90.0,
            samples: 1,
            mode: ShutterMode::Samples,
        };
        assert_eq!(shutter_sample_times(10.0, &single), vec![10.0]);
        let defaulted = ShutterSpec {
            angle_deg: 180.0,
            phase_deg: -90.0,
            samples: 8,
            mode: ShutterMode::Velocity,
        }
        .normalize();
        assert!(defaulted.is_ok());
        assert!(
            ShutterSpec {
                angle_deg: 0.0,
                phase_deg: 0.0,
                samples: 1,
                mode: ShutterMode::Velocity,
            }
            .normalize()
            .is_err()
        );
        assert!(
            ShutterSpec {
                angle_deg: 180.0,
                phase_deg: 0.0,
                samples: 33,
                mode: ShutterMode::Velocity,
            }
            .normalize()
            .is_err()
        );
    }

    #[test]
    fn bloom_is_symmetric_and_energy_conserving_on_uniform_hdr()
    -> Result<(), Box<dyn std::error::Error>> {
        let bloom = NormalizedBloom {
            threshold: 0.0,
            soft_knee: 0.0,
            intensity: 1.0,
            octaves: 3,
        };
        // Uniform HDR input: normalized bright pass + normalized pyramid keeps
        // uniform energy, so additive bloom doubles RGB.
        let mut uniform = HdrBuffer::new(16, 16);
        uniform.rgba.fill([0.25, 0.5, 0.75, 1.0]);
        let before = uniform.rgba[0];
        apply_bloom_hdr(&mut uniform, &bloom)?;
        for pixel in &uniform.rgba {
            approx(pixel[0], before[0] * 2.0, 1.0e-9);
            approx(pixel[1], before[1] * 2.0, 1.0e-9);
            approx(pixel[2], before[2] * 2.0, 1.0e-9);
        }
        // Centered impulse remains symmetric across both axes and diagonals.
        let mut impulse = HdrBuffer::new(33, 33);
        impulse.rgba[16 * 33 + 16] = [8.0, 8.0, 8.0, 1.0];
        let original = impulse.clone();
        apply_bloom_hdr(&mut impulse, &bloom)?;
        assert!(impulse.rgba[16 * 33 + 16][0] > original.rgba[16 * 33 + 16][0]);
        for y in 0..33 {
            for x in 0..33 {
                let mirror_x = impulse.rgba[y * 33 + (32 - x)];
                let mirror_y = impulse.rgba[(32 - y) * 33 + x];
                let mirror_xy = impulse.rgba[(32 - y) * 33 + (32 - x)];
                let pixel = impulse.rgba[y * 33 + x];
                for channel in 0..3 {
                    approx(pixel[channel], mirror_x[channel], 1.0e-9);
                    approx(pixel[channel], mirror_y[channel], 1.0e-9);
                    approx(pixel[channel], mirror_xy[channel], 1.0e-9);
                }
            }
        }
        let center = impulse.rgba[16 * 33 + 16][0];
        let neighbor = impulse.rgba[16 * 33 + 18][0];
        assert!(neighbor > original.rgba[16 * 33 + 18][0]);
        assert!(center > neighbor);
        Ok(())
    }

    #[test]
    fn dof_gather_keeps_focus_sharp_and_blurs_out_of_focus_pixels()
    -> Result<(), Box<dyn std::error::Error>> {
        // Left half at focus depth, right half far away with a bright column.
        let width = 512_usize;
        let height = 32_usize;
        let mut hdr = HdrBuffer::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                hdr.depth[index] = if x < width / 2 { 1500.0 } else { 3000.0 };
                hdr.rgba[index] = if x == 400 {
                    [4.0, 4.0, 4.0, 1.0]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                };
            }
        }
        let before = hdr.rgba.clone();
        let lens_normalized = lens(2.8);
        apply_dof_hdr(&mut hdr, &lens_normalized, 1500.0)?;
        // Focused left half is untouched.
        for y in 0..height {
            for x in 0..width / 2 {
                let index = y * width + x;
                assert_eq!(hdr.rgba[index], before[index]);
            }
        }
        // Bright out-of-focus column spreads into neighbors on the right half.
        let spread = hdr.rgba[16 * width + 398][0];
        assert!(
            spread > 0.0,
            "out-of-focus highlight must blur into neighbor"
        );
        // Wider aperture spreads energy further outward (summed halo energy
        // increases as the CoC radius grows).
        let mut wider = HdrBuffer {
            width,
            height,
            rgba: before.clone(),
            depth: hdr.depth.clone(),
        };
        apply_dof_hdr(&mut wider, &lens(1.4), 1500.0)?;
        // At distance 4 px from the source, the narrow-aperture kernel
        // (max radius ~2.1 px) cannot reach, while the wide-aperture kernel
        // (max radius ~4.2 px) must contribute.
        assert_eq!(
            hdr.rgba[16 * width + 396][0],
            0.0,
            "narrow aperture must not reach 4 px"
        );
        assert!(
            wider.rgba[16 * width + 396][0] > 0.0,
            "lower f-stop must extend blur support farther"
        );
        Ok(())
    }

    #[test]
    fn autofocus_center_depth_uses_min_finite_center_depth_and_is_stateless()
    -> Result<(), Box<dyn std::error::Error>> {
        // Center window is central 20% (at least 1 px), corner-only depths are ignored.
        let width = 32_usize;
        let height = 32_usize;
        let mut depth = vec![f64::INFINITY; width * height];
        // Background depth outside center window
        depth[5 * width + 7] = 1000.0;
        depth[25 * width + 25] = 900.0;
        // Center contains a near foreground and a far background.
        depth[15 * width + 15] = 100.0;
        depth[16 * width + 16] = 200.0;
        let z = autofocus_center_depth(width, height, &depth)
            .ok_or("center window contains geometry")?;
        assert!(
            (z - 100.0).abs() < 1e-12,
            "expected nearest center depth 100, got {z}"
        );

        // Pure background center window (no geometry) returns None.
        let mut bg_only = vec![f64::INFINITY; width * height];
        bg_only[0] = 100.0;
        assert_eq!(autofocus_center_depth(width, height, &bg_only), None);

        // Depth slice length mismatch returns None (defensive, not a panic).
        assert_eq!(autofocus_center_depth(32, 32, &depth[..100]), None);

        // Pure manual focus distance (0) cannot be confused with AF result.
        assert!(autofocus_center_depth(width, height, &depth) != Some(0.0));
        // Calling twice is identical (stateless/no cross-frame state).
        assert_eq!(
            autofocus_center_depth(width, height, &depth),
            autofocus_center_depth(width, height, &depth)
        );
        Ok(())
    }

    #[test]
    fn autofocus_center_depth_handles_small_and_zero_canvases()
    -> Result<(), Box<dyn std::error::Error>> {
        let tiny = vec![100.0, 200.0, 300.0, 400.0];
        let depth = autofocus_center_depth(2, 2, &tiny).ok_or("expected depth")?;
        assert!((depth - 100.0).abs() < 1e-12);
        let mut one = vec![f64::INFINITY];
        assert_eq!(autofocus_center_depth(1, 1, &one), None);
        one[0] = 42.0;
        let depth_one = autofocus_center_depth(1, 1, &one).ok_or("expected depth")?;
        assert!((depth_one - 42.0).abs() < 1e-12);
        assert_eq!(autofocus_center_depth(0, 0, &[]), None);
        Ok(())
    }

    #[test]
    fn focus_mode_deserialization_and_defaults() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r#"
focal_length_mm: 35.0
f_stop: 2.8
focus_distance: 100.0
"#;
        let manual: LensSpec = serde_yaml_ng::from_str(yaml)?;
        assert_eq!(manual.focus_mode, FocusMode::Manual);
        assert_eq!(manual.focus_target_id, None);
        assert_eq!(manual.af_smoothing, 0.0);

        let yaml = r#"
focal_length_mm: 35.0
f_stop: 2.8
focus_mode: autofocus_target
focus_target_id: card
"#;
        let target: LensSpec = serde_yaml_ng::from_str(yaml)?;
        assert_eq!(target.focus_mode, FocusMode::AutofocusTarget);
        assert_eq!(target.focus_target_id.as_deref(), Some("card"));
        assert_eq!(target.af_smoothing, 0.0);

        let yaml = r#"
focal_length_mm: 35.0
f_stop: 2.8
focus_mode: autofocus_center
"#;
        let center: LensSpec = serde_yaml_ng::from_str(yaml)?;
        assert_eq!(center.focus_mode, FocusMode::AutofocusCenter);
        assert!(center.focus_distance.is_none());
        assert!(center.focus_target_id.is_none());
        assert_eq!(center.af_smoothing, 0.0);
        Ok(())
    }

    #[test]
    fn blade_validation_rejects_invalid_parameters() -> Result<(), Box<dyn std::error::Error>> {
        let valid = LensSpec {
            focal_length_mm: 35.0,
            sensor_width_mm: 36.0,
            f_stop: 2.8,
            focus_distance: Some(crate::spec::AnimScalar::Static(1500.0)),
            max_coc_px: 24.0,
            focus_mode: FocusMode::Manual,
            focus_target_id: None,
            af_smoothing: 0.0,
            lens_distortion: LensDistortionSpec::default(),
            cos4_vignette: 0.0,
        };
        assert!(
            LensSpec {
                focal_length_mm: 0.0,
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        assert!(
            LensSpec {
                focus_distance: Some(crate::spec::AnimScalar::Static(20.0)),
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        assert!(
            LensSpec {
                focus_target_id: Some("invalid".to_string()),
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        // autofocus_target requires a non-empty target id but not focus_distance.
        assert!(
            LensSpec {
                focus_distance: None,
                focus_mode: FocusMode::AutofocusTarget,
                focus_target_id: Some("valid".to_string()),
                ..valid.clone()
            }
            .normalize()
            .is_ok()
        );
        // autofocus_target with an empty target id is nonsensical.
        assert!(
            LensSpec {
                focus_distance: None,
                focus_mode: FocusMode::AutofocusTarget,
                focus_target_id: Some(String::new()),
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        // autofocus_center must not carry a target id.
        assert!(
            LensSpec {
                focus_distance: None,
                focus_mode: FocusMode::AutofocusCenter,
                focus_target_id: Some("x".to_string()),
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        // af_smoothing > 0 must be rejected explicitly: temporal smoothing
        // needs cross-frame state and would break referential transparency.
        assert!(
            LensSpec {
                focus_distance: None,
                focus_mode: FocusMode::AutofocusCenter,
                af_smoothing: 0.5,
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        // af_smoothing == 0 is valid.
        assert!(
            LensSpec {
                focus_distance: None,
                focus_mode: FocusMode::AutofocusCenter,
                ..valid.clone()
            }
            .normalize()
            .is_ok()
        );
        assert!(
            LensSpec {
                focus_distance: Some(crate::spec::AnimScalar::Static(20.0)),
                focus_mode: FocusMode::AutofocusCenter,
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        assert!(
            LensSpec {
                focus_distance: Some(crate::spec::AnimScalar::Static(500.0)),
                focus_mode: FocusMode::AutofocusTarget,
                focus_target_id: Some("valid".to_string()),
                ..valid.clone()
            }
            .normalize()
            .is_ok()
        );
        assert!(
            LensSpec {
                lens_distortion: LensDistortionSpec { k1: 1.5, k2: 0.0 },
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        assert!(
            LensSpec {
                lens_distortion: LensDistortionSpec { k1: 0.0, k2: -1.5 },
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        assert!(
            LensSpec {
                lens_distortion: LensDistortionSpec {
                    k1: f64::NAN,
                    k2: 0.0
                },
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        assert!(
            LensSpec {
                cos4_vignette: 1.5,
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        assert!(
            LensSpec {
                cos4_vignette: -0.1,
                ..valid.clone()
            }
            .normalize()
            .is_err()
        );
        assert!(
            LensSpec {
                lens_distortion: LensDistortionSpec {
                    k1: 0.12,
                    k2: -0.03
                },
                cos4_vignette: 0.55,
                ..valid.clone()
            }
            .normalize()
            .is_ok()
        );
        Ok(())
    }
}
