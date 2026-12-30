//! Deterministic post-processing effects and blend-mode math.
//!
//! Effects operate on tightly packed RGB buffers (`width * height * 3`) and
//! use pure integer/fixed-order floating arithmetic. All buffers are processed
//! in a canonical row-major order so output bytes are reproducible.

use crate::math::pow_f64;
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
        }
    }

    /// Returns true when the effect requires the software compositor path.
    #[must_use]
    pub fn requires_compositor(&self) -> bool {
        match self {
            Self::BoxBlur { radius } => *radius > 0,
            Self::ColorGrade { .. } => true,
            Self::MotionBlur { .. } => true,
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
    let type_name = map
        .get(serde_yaml_ng::Value::String("type".to_string()))
        .and_then(serde_yaml_ng::Value::as_str);
    if let Some(type_name) = type_name {
        return match type_name {
            "box_blur" => {
                reject_unknown(map, &["type", "radius"])?;
                Ok(EffectSpec::BoxBlur {
                    radius: required_u32(map, "radius")?,
                })
            }
            "color_grade" => {
                reject_unknown(
                    map,
                    &["type", "brightness", "contrast", "saturation", "gamma"],
                )?;
                Ok(EffectSpec::ColorGrade {
                    brightness: optional_f64(map, "brightness")?.unwrap_or(0.0),
                    contrast: optional_f64(map, "contrast")?.unwrap_or(1.0),
                    saturation: optional_f64(map, "saturation")?.unwrap_or(1.0),
                    gamma: optional_f64(map, "gamma")?.unwrap_or(1.0),
                })
            }
            "motion_blur" => {
                reject_unknown(map, &["type", "samples", "shutter_angle"])?;
                Ok(EffectSpec::MotionBlur {
                    samples: required_u32(map, "samples")?,
                    shutter_angle: optional_f64(map, "shutter_angle")?.unwrap_or(180.0),
                })
            }
            other => Err(format!(
                "unknown effect type `{other}`; expected `box_blur`, `color_grade`, or `motion_blur`"
            )),
        };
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
        return match name {
            "box_blur" => {
                reject_unknown(inner_map, &["radius"])?;
                Ok(EffectSpec::BoxBlur {
                    radius: required_u32(inner_map, "radius")?,
                })
            }
            "color_grade" => {
                reject_unknown(
                    inner_map,
                    &["brightness", "contrast", "saturation", "gamma"],
                )?;
                Ok(EffectSpec::ColorGrade {
                    brightness: optional_f64(inner_map, "brightness")?.unwrap_or(0.0),
                    contrast: optional_f64(inner_map, "contrast")?.unwrap_or(1.0),
                    saturation: optional_f64(inner_map, "saturation")?.unwrap_or(1.0),
                    gamma: optional_f64(inner_map, "gamma")?.unwrap_or(1.0),
                })
            }
            "motion_blur" => {
                reject_unknown(inner_map, &["samples", "shutter_angle"])?;
                Ok(EffectSpec::MotionBlur {
                    samples: required_u32(inner_map, "samples")?,
                    shutter_angle: optional_f64(inner_map, "shutter_angle")?.unwrap_or(180.0),
                })
            }
            other => Err(format!(
                "unknown effect `{other}`; expected box_blur, color_grade, or motion_blur"
            )),
        };
    }
    Err("effect mapping must contain a `type` field or exactly one effect key".to_string())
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
    }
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
}
