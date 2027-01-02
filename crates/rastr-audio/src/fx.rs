//! Deterministic audio effects chain: biquad filters, soft limiter, echo,
//! parametric EQ, compressor, brickwall limiter, and Schroeder reverb.
//!
//! All processing uses deterministic IEEE-754 arithmetic and fixed coefficient
//! formulas (no OS/random state). Per-clip effects run on the clip's local
//! buffer before mixing; master effects run on the summed interleaved mix.

use crate::AudioError;
use crate::clock::AudioFormat;
use crate::dsp::{BiquadEq, BrickwallLimiter, Compressor, EqBandKind, SchroederReverb};
use crate::synth::sin_cos_rad;
use rastr_ir::Rational;
use serde::Deserialize;
use serde::de::{self, Deserializer};

const PI: f64 = std::f64::consts::PI;

/// Declarative audio effect.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioFx {
    /// Second-order biquad low-pass filter.
    LowPass {
        /// Cutoff frequency in Hz (`> 0`, below Nyquist).
        cutoff_hz: f64,
        /// Quality factor (`> 0`).
        q: f64,
    },
    /// Second-order biquad high-pass filter.
    HighPass {
        /// Cutoff frequency in Hz (`> 0`, below Nyquist).
        cutoff_hz: f64,
        /// Quality factor (`> 0`).
        q: f64,
    },
    /// Smooth deterministic soft limiter.
    SoftLimiter {
        /// Knee threshold (`>= 0`).
        threshold: f64,
        /// Output ceiling (`> threshold`, typically `<= 1.0`).
        ceiling: f64,
    },
    /// Feedback echo delay.
    Echo {
        /// Delay in rational-clocked frames (`> 0`).
        delay_frames: u64,
        /// Feedback multiplier in `[0, 1]`.
        feedback: f64,
        /// Wet mix amount in `[0, 1]`.
        mix: f64,
    },
    /// Single RBJ biquad parametric EQ band (`rastr_audio::dsp::BiquadEq`).
    Eq {
        /// Band shape (`peaking`, `low_shelf`, `high_shelf`).
        kind: EqBandKind,
        /// Center/corner frequency in Hz (`0 < freq_hz < sample_rate/2`).
        freq_hz: f64,
        /// Boost/cut in dB within `[-24, 24]`.
        gain_db: f64,
        /// Quality factor (`> 0`).
        q: f64,
    },
    /// Feed-forward dynamics compressor (`rastr_audio::dsp::Compressor`).
    Compressor {
        /// Compression threshold in dB within `[-120, 24]`.
        threshold_db: f64,
        /// Compression ratio (`>= 1`).
        ratio: f64,
        /// Attack time in milliseconds (`> 0`).
        attack_ms: f64,
        /// Release time in milliseconds (`> 0`).
        release_ms: f64,
        /// Soft-knee width in dB (`>= 0`).
        knee_db: f64,
        /// Post-compression makeup gain in dB within `[-24, 24]`.
        makeup_db: f64,
    },
    /// Zero-lookahead brickwall limiter (`rastr_audio::dsp::BrickwallLimiter`).
    Limiter {
        /// Output ceiling in dB within `[-120, 24]`.
        threshold_db: f64,
        /// Release time in milliseconds (`> 0`).
        release_ms: f64,
    },
    /// Schroeder algorithmic reverb (`rastr_audio::dsp::SchroederReverb`).
    Reverb {
        /// Room size in `[0, 1]`.
        room_size: f64,
        /// High-frequency damping in `[0, 1]`.
        damping: f64,
        /// Wet mix in `[0, 1]`.
        wet_mix: f64,
    },
}

impl AudioFx {
    /// Validates effect parameters (sample-rate-independent checks).
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::LowPass { cutoff_hz, q } | Self::HighPass { cutoff_hz, q } => {
                if !cutoff_hz.is_finite() || *cutoff_hz <= 0.0 {
                    return Err(format!(
                        "filter cutoff_hz must be finite and > 0, found {cutoff_hz}"
                    ));
                }
                if !q.is_finite() || *q <= 0.0 {
                    return Err(format!("filter q must be finite and > 0, found {q}"));
                }
                Ok(())
            }
            Self::SoftLimiter { threshold, ceiling } => {
                if !threshold.is_finite() || *threshold < 0.0 {
                    return Err(format!(
                        "soft_limiter threshold must be finite and >= 0, found {threshold}"
                    ));
                }
                if !ceiling.is_finite() || *ceiling <= *threshold || *ceiling <= 0.0 {
                    return Err(format!(
                        "soft_limiter ceiling must be finite and > threshold, found ceiling={ceiling} threshold={threshold}"
                    ));
                }
                Ok(())
            }
            Self::Echo {
                delay_frames,
                feedback,
                mix,
            } => {
                if *delay_frames == 0 {
                    return Err("echo delay_frames must be > 0".to_string());
                }
                if !feedback.is_finite() || !(0.0..=1.0).contains(feedback) {
                    return Err(format!(
                        "echo feedback must be within [0, 1], found {feedback}"
                    ));
                }
                if !mix.is_finite() || !(0.0..=1.0).contains(mix) {
                    return Err(format!("echo mix must be within [0, 1], found {mix}"));
                }
                Ok(())
            }
            Self::Eq {
                kind,
                freq_hz,
                gain_db,
                q,
            } => BiquadEq {
                kind: *kind,
                freq_hz: *freq_hz,
                gain_db: *gain_db,
                q: *q,
            }
            .validate(AudioFormat::default())
            .map_err(|error| error.to_string()),
            Self::Compressor {
                threshold_db,
                ratio,
                attack_ms,
                release_ms,
                knee_db,
                makeup_db,
            } => Compressor {
                threshold_db: *threshold_db,
                ratio: *ratio,
                attack_ms: *attack_ms,
                release_ms: *release_ms,
                knee_db: *knee_db,
                makeup_db: *makeup_db,
            }
            .validate()
            .map_err(|error| error.to_string()),
            Self::Limiter {
                threshold_db,
                release_ms,
            } => BrickwallLimiter {
                threshold_db: *threshold_db,
                release_ms: *release_ms,
            }
            .validate()
            .map_err(|error| error.to_string()),
            Self::Reverb {
                room_size,
                damping,
                wet_mix,
            } => SchroederReverb {
                room_size: *room_size,
                damping: *damping,
                wet_mix: *wet_mix,
            }
            .validate()
            .map_err(|error| error.to_string()),
        }
    }

    /// Validates effect parameters against a concrete audio format.
    pub fn validate_format(&self, format: AudioFormat) -> Result<(), String> {
        self.validate()?;
        match self {
            Self::LowPass { cutoff_hz, .. } | Self::HighPass { cutoff_hz, .. } => {
                let nyquist = f64::from(format.sample_rate) * 0.5;
                if !cutoff_hz.is_finite() || *cutoff_hz <= 0.0 || *cutoff_hz >= nyquist {
                    return Err(format!(
                        "filter cutoff_hz {cutoff_hz} must be within (0, {nyquist}) for sample rate {}",
                        format.sample_rate
                    ));
                }
            }
            Self::Eq {
                kind,
                freq_hz,
                gain_db,
                q,
            } => {
                BiquadEq {
                    kind: *kind,
                    freq_hz: *freq_hz,
                    gain_db: *gain_db,
                    q: *q,
                }
                .validate(format)
                .map_err(|error| error.to_string())?;
            }
            _ => {}
        }
        Ok(())
    }
}

/// Validates a chain of effects.
pub fn validate_fx_chain(chain: &[AudioFx]) -> Result<(), String> {
    for (index, effect) in chain.iter().enumerate() {
        effect
            .validate()
            .map_err(|message| format!("effect {index}: {message}"))?;
    }
    Ok(())
}

impl<'de> Deserialize<'de> for AudioFx {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        let effect = parse_fx(&value).map_err(de::Error::custom)?;
        effect.validate().map_err(de::Error::custom)?;
        Ok(effect)
    }
}

fn parse_fx(value: &serde_yaml_ng::Value) -> Result<AudioFx, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "audio fx entry must be a mapping".to_string())?;
    let (kind, fields) = if let Some(kind) = map
        .get(serde_yaml_ng::Value::String("type".to_string()))
        .and_then(serde_yaml_ng::Value::as_str)
    {
        let mut copy = map.clone();
        copy.remove(serde_yaml_ng::Value::String("type".to_string()));
        (kind.to_string(), copy)
    } else if map.len() == 1 {
        let (key, inner) = map
            .iter()
            .next()
            .ok_or_else(|| "empty audio fx mapping".to_string())?;
        let kind = key
            .as_str()
            .ok_or_else(|| "audio fx keys must be strings".to_string())?
            .to_string();
        let inner_map = inner
            .as_mapping()
            .ok_or_else(|| "audio fx value must be a mapping".to_string())?
            .clone();
        (kind, inner_map)
    } else {
        return Err("audio fx requires a `type` field or a single effect key".to_string());
    };
    let normalized = kind.to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "low_pass" | "lowpass" => {
            reject_fx_fields(&fields, &["cutoff_hz", "q"])?;
            let cutoff_hz = required_fx_number(&fields, "cutoff_hz")?;
            let q = optional_fx_number(&fields, "q")?.unwrap_or(std::f64::consts::FRAC_1_SQRT_2);
            Ok(AudioFx::LowPass { cutoff_hz, q })
        }
        "high_pass" | "highpass" => {
            reject_fx_fields(&fields, &["cutoff_hz", "q"])?;
            let cutoff_hz = required_fx_number(&fields, "cutoff_hz")?;
            let q = optional_fx_number(&fields, "q")?.unwrap_or(std::f64::consts::FRAC_1_SQRT_2);
            Ok(AudioFx::HighPass { cutoff_hz, q })
        }
        "soft_limiter" | "softlimiter" => {
            reject_fx_fields(&fields, &["threshold", "ceiling"])?;
            let threshold = optional_fx_number(&fields, "threshold")?.unwrap_or(0.8);
            let ceiling = optional_fx_number(&fields, "ceiling")?.unwrap_or(0.98);
            Ok(AudioFx::SoftLimiter { threshold, ceiling })
        }
        "echo" => {
            reject_fx_fields(&fields, &["delay_frames", "feedback", "mix"])?;
            let delay_frames = fields
                .get(serde_yaml_ng::Value::String("delay_frames".to_string()))
                .ok_or_else(|| "echo requires `delay_frames`".to_string())?
                .as_u64()
                .ok_or_else(|| "echo `delay_frames` must be a u64".to_string())?;
            let feedback = optional_fx_number(&fields, "feedback")?.unwrap_or(0.35);
            let mix = optional_fx_number(&fields, "mix")?.unwrap_or(0.35);
            Ok(AudioFx::Echo {
                delay_frames,
                feedback,
                mix,
            })
        }
        "eq" | "biquad_eq" | "parametric_eq" => {
            reject_fx_fields(&fields, &["kind", "type", "freq_hz", "gain_db", "q"])?;
            let kind = match fields.get(serde_yaml_ng::Value::String("kind".to_string())) {
                None | Some(serde_yaml_ng::Value::Null) => EqBandKind::Peaking,
                Some(value) => {
                    let text = value
                        .as_str()
                        .ok_or_else(|| "eq `kind` must be a string".to_string())?
                        .to_ascii_lowercase()
                        .replace('-', "_");
                    match text.as_str() {
                        "peaking" | "peak" | "bell" => EqBandKind::Peaking,
                        "low_shelf" | "lowshelf" => EqBandKind::LowShelf,
                        "high_shelf" | "highshelf" => EqBandKind::HighShelf,
                        other => {
                            return Err(format!(
                                "unknown eq kind `{other}`; expected peaking, low_shelf, or high_shelf"
                            ));
                        }
                    }
                }
            };
            let freq_hz = required_fx_number(&fields, "freq_hz")?;
            let gain_db = optional_fx_number(&fields, "gain_db")?.unwrap_or(0.0);
            let q = optional_fx_number(&fields, "q")?.unwrap_or(std::f64::consts::FRAC_1_SQRT_2);
            Ok(AudioFx::Eq {
                kind,
                freq_hz,
                gain_db,
                q,
            })
        }
        "compressor" | "dynamics_compressor" => {
            reject_fx_fields(
                &fields,
                &[
                    "threshold_db",
                    "ratio",
                    "attack_ms",
                    "release_ms",
                    "knee_db",
                    "makeup_db",
                ],
            )?;
            let threshold_db = required_fx_number(&fields, "threshold_db")?;
            let ratio = required_fx_number(&fields, "ratio")?;
            let attack_ms = optional_fx_number(&fields, "attack_ms")?.unwrap_or(10.0);
            let release_ms = optional_fx_number(&fields, "release_ms")?.unwrap_or(100.0);
            let knee_db = optional_fx_number(&fields, "knee_db")?.unwrap_or(6.0);
            let makeup_db = optional_fx_number(&fields, "makeup_db")?.unwrap_or(0.0);
            Ok(AudioFx::Compressor {
                threshold_db,
                ratio,
                attack_ms,
                release_ms,
                knee_db,
                makeup_db,
            })
        }
        "limiter" | "brickwall_limiter" | "brickwall" => {
            reject_fx_fields(&fields, &["threshold_db", "release_ms"])?;
            let threshold_db = required_fx_number(&fields, "threshold_db")?;
            let release_ms = optional_fx_number(&fields, "release_ms")?.unwrap_or(50.0);
            Ok(AudioFx::Limiter {
                threshold_db,
                release_ms,
            })
        }
        "reverb" | "schroeder_reverb" => {
            reject_fx_fields(&fields, &["room_size", "damping", "wet_mix"])?;
            let room_size = optional_fx_number(&fields, "room_size")?.unwrap_or(0.5);
            let damping = optional_fx_number(&fields, "damping")?.unwrap_or(0.5);
            let wet_mix = optional_fx_number(&fields, "wet_mix")?.unwrap_or(0.25);
            Ok(AudioFx::Reverb {
                room_size,
                damping,
                wet_mix,
            })
        }
        other => Err(format!(
            "unknown audio fx `{other}`; expected low_pass, high_pass, soft_limiter, echo, eq, compressor, limiter, or reverb"
        )),
    }
}

fn reject_fx_fields(map: &serde_yaml_ng::Mapping, allowed: &[&str]) -> Result<(), String> {
    for key in map.keys() {
        let Some(name) = key.as_str() else {
            return Err("audio fx keys must be strings".to_string());
        };
        if !allowed.contains(&name) {
            return Err(format!(
                "unknown audio fx field `{name}`; expected one of: {}",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

fn required_fx_number(map: &serde_yaml_ng::Mapping, key: &str) -> Result<f64, String> {
    map.get(serde_yaml_ng::Value::String(key.to_string()))
        .ok_or_else(|| format!("missing required field `{key}`"))?
        .as_f64()
        .ok_or_else(|| format!("field `{key}` must be a number"))
}

fn optional_fx_number(map: &serde_yaml_ng::Mapping, key: &str) -> Result<Option<f64>, String> {
    match map.get(serde_yaml_ng::Value::String(key.to_string())) {
        None => Ok(None),
        Some(value) => {
            Ok(Some(value.as_f64().ok_or_else(|| {
                format!("field `{key}` must be a number")
            })?))
        }
    }
}

/// Applies an effect chain in-place to interleaved samples.
pub fn apply_fx_chain(
    samples: &mut [f32],
    channels: u16,
    format: AudioFormat,
    fps: Rational,
    chain: &[AudioFx],
) -> Result<(), AudioError> {
    format.validate()?;
    if channels == 0 {
        return Err(AudioError::InvalidFormat {
            message: "channels must be > 0".to_string(),
        });
    }
    let channel_count = usize::from(channels);
    if samples.len() % channel_count != 0 {
        return Err(AudioError::BufferLength {
            actual: samples.len(),
            message: format!("sample count must be a multiple of channels {channels}"),
        });
    }
    for (effect_index, effect) in chain.iter().enumerate() {
        effect
            .validate_format(format)
            .map_err(|message| AudioError::InvalidFx {
                message: format!("effect {effect_index}: {message}"),
            })?;
        match effect {
            AudioFx::LowPass { cutoff_hz, q } => {
                biquad_filter(
                    samples,
                    channel_count,
                    format.sample_rate,
                    *cutoff_hz,
                    *q,
                    true,
                );
            }
            AudioFx::HighPass { cutoff_hz, q } => {
                biquad_filter(
                    samples,
                    channel_count,
                    format.sample_rate,
                    *cutoff_hz,
                    *q,
                    false,
                );
            }
            AudioFx::SoftLimiter { threshold, ceiling } => {
                soft_limiter(samples, *threshold, *ceiling);
            }
            AudioFx::Echo {
                delay_frames,
                feedback,
                mix,
            } => {
                echo_fx(
                    samples,
                    channel_count,
                    format.sample_rate,
                    fps,
                    *delay_frames,
                    *feedback,
                    *mix,
                )?;
            }
            AudioFx::Eq {
                kind,
                freq_hz,
                gain_db,
                q,
            } => {
                crate::dsp::apply_biquad_eq(
                    samples,
                    channels,
                    format,
                    &BiquadEq {
                        kind: *kind,
                        freq_hz: *freq_hz,
                        gain_db: *gain_db,
                        q: *q,
                    },
                )
                .map_err(|error| AudioError::InvalidFx {
                    message: format!("effect {effect_index}: {error}"),
                })?;
            }
            AudioFx::Compressor {
                threshold_db,
                ratio,
                attack_ms,
                release_ms,
                knee_db,
                makeup_db,
            } => {
                crate::dsp::apply_compressor(
                    samples,
                    channels,
                    format,
                    &Compressor {
                        threshold_db: *threshold_db,
                        ratio: *ratio,
                        attack_ms: *attack_ms,
                        release_ms: *release_ms,
                        knee_db: *knee_db,
                        makeup_db: *makeup_db,
                    },
                )
                .map_err(|error| AudioError::InvalidFx {
                    message: format!("effect {effect_index}: {error}"),
                })?;
            }
            AudioFx::Limiter {
                threshold_db,
                release_ms,
            } => {
                crate::dsp::apply_brickwall_limiter(
                    samples,
                    channels,
                    format,
                    &BrickwallLimiter {
                        threshold_db: *threshold_db,
                        release_ms: *release_ms,
                    },
                )
                .map_err(|error| AudioError::InvalidFx {
                    message: format!("effect {effect_index}: {error}"),
                })?;
            }
            AudioFx::Reverb {
                room_size,
                damping,
                wet_mix,
            } => {
                crate::dsp::apply_schroeder_reverb(
                    samples,
                    channels,
                    format,
                    &SchroederReverb {
                        room_size: *room_size,
                        damping: *damping,
                        wet_mix: *wet_mix,
                    },
                )
                .map_err(|error| AudioError::InvalidFx {
                    message: format!("effect {effect_index}: {error}"),
                })?;
            }
        }
    }
    Ok(())
}

fn biquad_filter(
    samples: &mut [f32],
    channels: usize,
    sample_rate: u32,
    cutoff_hz: f64,
    q: f64,
    low_pass: bool,
) {
    let w0 = 2.0 * PI * cutoff_hz / f64::from(sample_rate);
    let (sin_w, cos_w) = sin_cos_rad(w0);
    let alpha = sin_w / (2.0 * q);
    let a0 = 1.0 + alpha;
    let (b0, b1, b2) = if low_pass {
        let one_minus_cos = 1.0 - cos_w;
        (
            one_minus_cos * 0.5 / a0,
            one_minus_cos / a0,
            one_minus_cos * 0.5 / a0,
        )
    } else {
        let one_plus_cos = 1.0 + cos_w;
        (
            one_plus_cos * 0.5 / a0,
            -one_plus_cos / a0,
            one_plus_cos * 0.5 / a0,
        )
    };
    let a1 = (-2.0 * cos_w) / a0;
    let a2 = (1.0 - alpha) / a0;
    let frames = samples.len() / channels;
    for channel in 0..channels {
        let mut x1 = 0.0_f64;
        let mut x2 = 0.0_f64;
        let mut y1 = 0.0_f64;
        let mut y2 = 0.0_f64;
        for n in 0..frames {
            let x = f64::from(samples[n * channels + channel]);
            let y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;
            samples[n * channels + channel] = y as f32;
        }
    }
}

fn soft_limiter(samples: &mut [f32], threshold: f64, ceiling: f64) {
    let range = ceiling - threshold;
    for sample in samples.iter_mut() {
        let x = f64::from(*sample);
        let mag = x.abs();
        let limited = if mag <= threshold {
            x
        } else {
            let z = (mag - threshold) / range;
            let soft = threshold + range * (z / (1.0 + z));
            if x < 0.0 { -soft } else { soft }
        };
        *sample = limited.clamp(-ceiling, ceiling) as f32;
    }
}

#[allow(clippy::too_many_arguments)]
fn echo_fx(
    samples: &mut [f32],
    channels: usize,
    sample_rate: u32,
    fps: Rational,
    delay_frames: u64,
    feedback: f64,
    mix: f64,
) -> Result<(), AudioError> {
    if fps.num == 0 || fps.den == 0 {
        return Err(AudioError::Clock {
            message: "fps numerator and denominator must be non-zero".to_string(),
        });
    }
    let delay_extended = u128::from(delay_frames)
        .checked_mul(u128::from(fps.den))
        .and_then(|v| v.checked_mul(u128::from(sample_rate)))
        .ok_or_else(|| AudioError::Clock {
            message: "echo delay sample computation overflowed".to_string(),
        })?;
    let delay_samples_u128 = delay_extended / u128::from(fps.num);
    let delay_samples = usize::try_from(delay_samples_u128).map_err(|_| AudioError::Clock {
        message: "echo delay exceeds usize".to_string(),
    })?;
    if delay_samples == 0 {
        return Err(AudioError::InvalidFx {
            message: format!(
                "echo delay {delay_frames} frames resolves to 0 samples at {}/{} fps and {sample_rate} Hz",
                fps.num, fps.den
            ),
        });
    }
    let input = samples.to_vec();
    let frames = samples.len() / channels;
    for channel in 0..channels {
        let mut echo_line = vec![0.0_f64; frames];
        for n in 0..frames {
            let src_idx = n * channels + channel;
            let delayed = if n >= delay_samples {
                f64::from(input[src_idx - delay_samples * channels])
                    + feedback * echo_line[n - delay_samples]
            } else {
                0.0
            };
            echo_line[n] = delayed;
            let out = f64::from(input[src_idx]) + mix * delayed;
            samples[src_idx] = out as f32;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mono() -> AudioFormat {
        AudioFormat {
            sample_rate: 48_000,
            channels: 1,
        }
    }

    fn stereo() -> AudioFormat {
        AudioFormat {
            sample_rate: 48_000,
            channels: 2,
        }
    }

    fn fps30() -> Rational {
        Rational { num: 30, den: 1 }
    }

    fn sine(freq: f64, samples: usize, rate: u32) -> Vec<f32> {
        (0..samples)
            .map(|i| {
                let cycles = freq * i as f64 / f64::from(rate);
                let frac = cycles - cycles.floor();
                (sin_cos_rad(frac * 2.0 * PI).0) as f32
            })
            .collect()
    }

    fn rms(samples: &[f32]) -> f64 {
        let sum: f64 = samples.iter().map(|s| f64::from(*s) * f64::from(*s)).sum();
        (sum / samples.len().max(1) as f64).sqrt()
    }

    #[test]
    fn low_pass_attenuates_high_frequency_relative_to_low() -> Result<(), Box<dyn std::error::Error>>
    {
        let format = mono();
        let low = sine(200.0, 4800, format.sample_rate);
        let high = sine(12000.0, 4800, format.sample_rate);
        let mut low_filtered = low.clone();
        let mut high_filtered = high.clone();
        let fx = [AudioFx::LowPass {
            cutoff_hz: 1000.0,
            q: 0.707,
        }];
        apply_fx_chain(&mut low_filtered, 1, format, fps30(), &fx)?;
        apply_fx_chain(&mut high_filtered, 1, format, fps30(), &fx)?;
        let low_ratio = rms(&low_filtered) / rms(&low);
        let high_ratio = rms(&high_filtered) / rms(&high);
        assert!(
            low_ratio > 0.8,
            "low frequency should pass, ratio {low_ratio}"
        );
        assert!(
            high_ratio < 0.2,
            "high frequency should be attenuated, ratio {high_ratio}"
        );
        assert!(high_ratio < low_ratio);

        // High-pass does the inverse.
        let mut low_hp = low.clone();
        let mut high_hp = high.clone();
        let hp = [AudioFx::HighPass {
            cutoff_hz: 4000.0,
            q: 0.707,
        }];
        apply_fx_chain(&mut low_hp, 1, format, fps30(), &hp)?;
        apply_fx_chain(&mut high_hp, 1, format, fps30(), &hp)?;
        assert!(rms(&high_hp) / rms(&high) > 0.7);
        assert!(rms(&low_hp) / rms(&low) < 0.2);
        Ok(())
    }

    #[test]
    fn soft_limiter_bounds_peaks_without_nans() -> Result<(), Box<dyn std::error::Error>> {
        let format = stereo();
        let mut samples: Vec<f32> = (0..100)
            .map(|i| {
                let x = (i as f32 - 50.0) / 10.0;
                x * 4.0
            })
            .collect();
        let fx = [AudioFx::SoftLimiter {
            threshold: 0.8,
            ceiling: 0.98,
        }];
        apply_fx_chain(&mut samples, 2, format, fps30(), &fx)?;
        assert!(samples.iter().all(|s| s.is_finite()));
        assert!(samples.iter().all(|s| s.abs() <= 0.98 + 1e-6));
        // Small signal inside threshold passes unchanged.
        let mut small = vec![0.25_f32, -0.25];
        apply_fx_chain(&mut small, 2, format, fps30(), &fx)?;
        assert!((small[0] - 0.25).abs() < 1e-6);
        assert!((small[1] + 0.25).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn echo_produces_exact_delayed_peaks() -> Result<(), Box<dyn std::error::Error>> {
        let format = mono();
        // 30 fps at 48 kHz => 1 frame delay = 1600 samples.
        let mut samples = vec![0.0_f32; 5000];
        samples[0] = 1.0;
        let fx = [AudioFx::Echo {
            delay_frames: 1,
            feedback: 0.5,
            mix: 0.5,
        }];
        apply_fx_chain(&mut samples, 1, format, fps30(), &fx)?;
        assert!((samples[0] - 1.0).abs() < 1e-6);
        assert!((samples[1600] - 0.5).abs() < 1e-5);
        assert!((samples[3200] - 0.25).abs() < 1e-5);
        assert!((samples[4800] - 0.125).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn fx_validation_rejects_bad_parameters() {
        assert!(
            AudioFx::LowPass {
                cutoff_hz: 0.0,
                q: 1.0
            }
            .validate()
            .is_err()
        );
        assert!(
            AudioFx::HighPass {
                cutoff_hz: 100.0,
                q: 0.0
            }
            .validate()
            .is_err()
        );
        assert!(
            AudioFx::SoftLimiter {
                threshold: 1.0,
                ceiling: 0.5
            }
            .validate()
            .is_err()
        );
        assert!(
            AudioFx::Echo {
                delay_frames: 0,
                feedback: 0.5,
                mix: 0.5
            }
            .validate()
            .is_err()
        );
        assert!(
            AudioFx::Echo {
                delay_frames: 1,
                feedback: 1.5,
                mix: 0.5
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn yaml_parses_eq_compressor_limiter_and_reverb_strictly() -> Result<(), String> {
        let eq: AudioFx = serde_yaml_ng::from_str(
            "type: eq\nkind: high_shelf\nfreq_hz: 4200\ngain_db: -6\nq: 0.9\n",
        )
        .map_err(|e| e.to_string())?;
        assert_eq!(
            eq,
            AudioFx::Eq {
                kind: crate::dsp::EqBandKind::HighShelf,
                freq_hz: 4200.0,
                gain_db: -6.0,
                q: 0.9,
            }
        );
        let comp: AudioFx = serde_yaml_ng::from_str(
            "type: compressor\nthreshold_db: -18\nratio: 4\nattack_ms: 5\nrelease_ms: 80\nknee_db: 6\nmakeup_db: 2\n",
        )
        .map_err(|e| e.to_string())?;
        assert!(matches!(comp, AudioFx::Compressor { .. }));
        let limiter: AudioFx =
            serde_yaml_ng::from_str("type: limiter\nthreshold_db: -3\nrelease_ms: 40\n")
                .map_err(|e| e.to_string())?;
        assert!(matches!(limiter, AudioFx::Limiter { .. }));
        let reverb: AudioFx =
            serde_yaml_ng::from_str("type: reverb\nroom_size: 0.7\ndamping: 0.4\nwet_mix: 0.3\n")
                .map_err(|e| e.to_string())?;
        assert!(matches!(reverb, AudioFx::Reverb { .. }));
        // Unknown keys and invalid ranges fail loudly.
        assert!(serde_yaml_ng::from_str::<AudioFx>("type: eq\nfreq_hz: 1000\nbogus: 1\n").is_err());
        assert!(
            serde_yaml_ng::from_str::<AudioFx>("type: compressor\nthreshold_db: -18\nratio: 0.5\n")
                .is_err()
        );
        assert!(
            serde_yaml_ng::from_str::<AudioFx>("type: limiter\nthreshold_db: -3\nrelease_ms: 0\n")
                .is_err()
        );
        assert!(serde_yaml_ng::from_str::<AudioFx>("type: reverb\nroom_size: 1.5\n").is_err());
        assert!(serde_yaml_ng::from_str::<AudioFx>("type: eq\nfreq_hz: 30000\n").is_err());
        Ok(())
    }

    #[test]
    fn dsp_fx_chain_modifies_mixed_audio_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        use sha2::{Digest, Sha256};
        let format = stereo();
        let clip = crate::synth::AudioClip {
            range: [0, 4],
            source: crate::synth::AudioSource::Sine { freq_hz: 440.0 },
            gain: 0.5,
            pan: 0.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: vec![
                AudioFx::Eq {
                    kind: crate::dsp::EqBandKind::Peaking,
                    freq_hz: 440.0,
                    gain_db: 6.0,
                    q: 1.0,
                },
                AudioFx::Reverb {
                    room_size: 0.5,
                    damping: 0.4,
                    wet_mix: 0.25,
                },
            ],
        };
        let dry_clip = crate::synth::AudioClip {
            fx: Vec::new(),
            ..clip.clone()
        };
        let master = [
            AudioFx::Compressor {
                threshold_db: -12.0,
                ratio: 4.0,
                attack_ms: 5.0,
                release_ms: 80.0,
                knee_db: 6.0,
                makeup_db: 0.0,
            },
            AudioFx::Limiter {
                threshold_db: -3.0,
                release_ms: 50.0,
            },
        ];
        let wet = crate::mix::mix_tracks_with_fx(
            std::slice::from_ref(&clip),
            &master,
            4,
            Rational { num: 30, den: 1 },
            format,
        )?;
        let wet_again = crate::mix::mix_tracks_with_fx(
            std::slice::from_ref(&clip),
            &master,
            4,
            Rational { num: 30, den: 1 },
            format,
        )?;
        let dry = crate::mix::mix_tracks(
            std::slice::from_ref(&dry_clip),
            4,
            Rational { num: 30, den: 1 },
            format,
        )?;
        assert_eq!(wet, wet_again);
        assert_ne!(wet, dry, "DSP effects must modify mixed output");
        assert!(wet.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        let digest = Sha256::digest(wet.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>());
        let digest_again = Sha256::digest(
            wet_again
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        assert_eq!(digest, digest_again);
        let wet_wav = crate::wav::encode_wav_pcm16(&wet, format)?;
        let wet_wav_again = crate::wav::encode_wav_pcm16(&wet_again, format)?;
        let dry_wav = crate::wav::encode_wav_pcm16(&dry, format)?;
        assert_eq!(
            Sha256::digest(&wet_wav),
            Sha256::digest(&wet_wav_again),
            "mixed WAV output must be byte-identical across runs"
        );
        assert_ne!(
            Sha256::digest(&wet_wav),
            Sha256::digest(&dry_wav),
            "DSP effects must modify the encoded WAV output"
        );
        Ok(())
    }
}
