//! Deterministic post-processing effects and blend-mode math.
//!
//! Effects operate on tightly packed RGB buffers (`width * height * 3`) and
//! use pure integer/fixed-order floating arithmetic. All buffers are processed
//! in a canonical row-major order so output bytes are reproducible.

use crate::math::{pow_f64, sin_cos_deg, sqrt_f64};
use crate::spec::CompileError;
use rastr_ir::Rgb;
use serde::Deserialize;
use serde::de::Deserializer;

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
        /// Glow blur radius (`>= 0`).
        radius: f64,
        /// Additive intensity multiplier (`>= 0`).
        intensity: f64,
        /// Optional RGB tint (defaults to the source pixel color).
        color: Option<Rgb>,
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
                radius,
                intensity,
                color: _,
            } => {
                if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
                    return Err(err(format!(
                        "glow threshold must be within [0, 1], found {threshold}"
                    )));
                }
                if !radius.is_finite() || radius < 0.0 || radius > 128.0 {
                    return Err(err(format!(
                        "glow radius must be finite and within [0, 128], found {radius}"
                    )));
                }
                if !intensity.is_finite() || intensity < 0.0 || intensity > 10.0 {
                    return Err(err(format!(
                        "glow intensity must be finite and within [0, 10], found {intensity}"
                    )));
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
        }
    }

    /// Returns true when the effect requires the software compositor path.
    #[must_use]
    pub fn requires_compositor(&self) -> bool {
        match self {
            Self::BoxBlur { radius } => *radius > 0,
            Self::ColorGrade { .. } => true,
            Self::MotionBlur { .. } => true,
            Self::GaussianBlur { radius } => *radius > 0.0,
            Self::Glow {
                radius, intensity, ..
            } => *radius > 0.0 || *intensity > 0.0,
            Self::HueSaturation { .. }
            | Self::Invert { .. }
            | Self::Sharpen { .. }
            | Self::UnsharpMask { .. }
            | Self::DropShadow { .. }
            | Self::Stroke { .. } => true,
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
            reject_unknown(map, &["brightness", "contrast", "saturation", "gamma"])?;
            Ok(EffectSpec::ColorGrade {
                brightness: optional_f64(map, "brightness")?.unwrap_or(0.0),
                contrast: optional_f64(map, "contrast")?.unwrap_or(1.0),
                saturation: optional_f64(map, "saturation")?.unwrap_or(1.0),
                gamma: optional_f64(map, "gamma")?.unwrap_or(1.0),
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
            let softness = optional_f64(map, "softness")?.unwrap_or(1.0);
            let falloff = optional_f64(map, "falloff")?.unwrap_or(0.0);
            if !softness.is_finite() || softness < 0.0 {
                return Err("glow `softness` must be finite and >= 0".to_string());
            }
            if !falloff.is_finite() || !(0.0..=1.0).contains(&falloff) {
                return Err("glow `falloff` must be within [0, 1]".to_string());
            }
            let radius = radius * (0.5 + 0.5 * softness);
            let intensity = intensity * (1.0 + falloff * 0.5);
            Ok(EffectSpec::Glow {
                threshold,
                radius,
                intensity,
                color,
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
            "unknown effect `{other}`; expected box_blur, gaussian_blur, glow, color_grade, hue_saturation, invert, sharpen, unsharp_mask, drop_shadow, stroke, or motion_blur"
        )),
    }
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
        EffectSpec::MotionBlur { samples, .. } => *samples <= 1,
        EffectSpec::GaussianBlur { radius } => *radius <= 0.0,
        EffectSpec::Glow {
            radius, intensity, ..
        } => *radius <= 0.0 || *intensity <= 0.0,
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
            radius,
            intensity,
            color,
        } => apply_glow(
            pixels, width, height, *threshold, *radius, *intensity, *color,
        ),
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

fn apply_glow(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    threshold: f64,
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
    let denom = (1.0 - threshold).max(1e-6);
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
        let bright = ((luma - threshold) / denom).clamp(0.0, 1.0);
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
        gaussian_blur_premultiplied(&mut glow, width, height, radius)?;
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

fn apply_hue_saturation(pixels: &mut [[f64; 4]], hue: f64, saturation: f64, lightness: f64) {
    let (sin_h, cos_h) = sin_cos_deg(hue);
    let hue_matrix = [
        [
            0.213 + cos_h * 0.787 - sin_h * 0.213,
            0.715 - cos_h * 0.715 - sin_h * 0.715,
            0.072 - cos_h * 0.072 + sin_h * 0.928,
        ],
        [
            0.213 - cos_h * 0.213 + sin_h * 0.143,
            0.715 + cos_h * 0.285 + sin_h * 0.140,
            0.072 - cos_h * 0.072 - sin_h * 0.283,
        ],
        [
            0.213 - cos_h * 0.213 - sin_h * 0.787,
            0.715 - cos_h * 0.715 + sin_h * 0.715,
            0.072 + cos_h * 0.928 + sin_h * 0.072,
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
            rotated[row] = (hue_matrix[row][0] * color[0]
                + hue_matrix[row][1] * color[1]
                + hue_matrix[row][2] * color[2])
                .clamp(0.0, 1.0);
        }
        let luma = 0.2126 * rotated[0] + 0.7152 * rotated[1] + 0.0722 * rotated[2];
        for channel in 0..3 {
            let value = luma + (rotated[channel] - luma) * saturation + lightness;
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
