//! Deterministic audio source definitions and validation.
//!
//! Synthesis math uses only IEEE-754 arithmetic with fixed-iteration Taylor
//! series (no platform libm), and noise/sine phase is derived from absolute
//! integer sample indices, so the same YAML/clip definition always produces
//! identical samples on every machine.

use crate::AudioError;
use crate::clock::AudioFormat;
use rastr_ir::Rational;
use serde::Deserialize;
use serde::de::{self, Deserializer};
use std::path::PathBuf;

const PI: f64 = std::f64::consts::PI;

/// Deterministic SplitMix64 PRNG (zero external randomness, zero OS entropy).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a generator with the given seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns the next `f64` in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        let value = self.next_u64() >> 11;
        value as f64 * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Returns the next white-noise sample in `[-1, 1)`.
    pub fn next_bipolar(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }
}

fn taylor_sin(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..=11_u32 {
        let denom = ((2 * n) * (2 * n + 1)) as f64;
        term = -term * x2 / denom;
        sum += term;
    }
    sum
}

fn taylor_cos(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=11_u32 {
        let denom = ((2 * n - 1) * (2 * n)) as f64;
        term = -term * x2 / denom;
        sum += term;
    }
    sum
}

/// Deterministic `(sin(x), cos(x))` for radians using Taylor series with
/// quadrant reduction to `[-pi/2, pi/2]`.
pub(crate) fn sin_cos_rad(x: f64) -> (f64, f64) {
    let reduced = x % (2.0 * PI);
    let (sin, cos) = if reduced > PI {
        sin_cos_rad(reduced - 2.0 * PI)
    } else if reduced < -PI {
        sin_cos_rad(reduced + 2.0 * PI)
    } else if reduced > PI / 2.0 {
        let (s, c) = sin_cos_rad(PI - reduced);
        (s, -c)
    } else if reduced < -PI / 2.0 {
        let (s, c) = sin_cos_rad(reduced + PI);
        (-s, -c)
    } else {
        (taylor_sin(reduced), taylor_cos(reduced))
    };
    (sin, cos)
}

/// Deterministic sine of a phase expressed in cycles: `sin(2*pi*cycles)`.
///
/// The integer part is discarded before multiplying by `2*pi`, which avoids
/// large-argument reduction error when the absolute sample index is huge.
#[must_use]
pub fn sin_cycles(cycles: f64) -> f64 {
    let frac = cycles - cycles.floor();
    sin_cos_rad(frac * (2.0 * PI)).0
}

/// Validated declarative audio clip ready for synthesis/mixing.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioClip {
    /// Active half-open frame range `[start_frame, end_frame)`.
    pub range: [u64; 2],
    /// Audio source.
    pub source: AudioSource,
    /// Linear gain multiplier (`>= 0`).
    pub gain: f64,
    /// Stereo pan in `[-1, 1]` (`-1` left, `+1` right).
    pub pan: f64,
    /// Linear fade-in length in frames.
    pub fade_in_frames: u64,
    /// Linear fade-out length in frames.
    pub fade_out_frames: u64,
    /// Per-clip effect chain applied before mixing.
    pub fx: Vec<crate::fx::AudioFx>,
}

/// Deterministic audio source.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioSource {
    /// Pure sine tone at `freq_hz`.
    Sine {
        /// Frequency in Hz (`>= 0`).
        freq_hz: f64,
    },
    /// Deterministic seeded white noise.
    Noise {
        /// SplitMix64 seed.
        seed: u64,
    },
    /// PCM16 or F32 RIFF/WAVE file.
    WavFile {
        /// Path to the WAV file.
        path: PathBuf,
    },
}

/// YAML-facing clip specification (deserialized from scene `audio:` entries).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioClipSpec {
    /// Active half-open frame range `[start_frame, end_frame)`.
    pub range: [u64; 2],
    /// Raw source spec.
    pub source: AudioSourceSpec,
    /// Linear gain multiplier (`>= 0`, default 1.0).
    pub gain: f64,
    /// Stereo pan in `[-1, 1]` (default 0.0).
    pub pan: f64,
    /// Linear fade-in length in frames (default 0).
    pub fade_in_frames: u64,
    /// Linear fade-out length in frames (default 0).
    pub fade_out_frames: u64,
    /// Per-clip effect chain applied before mixing.
    pub fx: Vec<crate::fx::AudioFx>,
}

/// YAML-facing source specification.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioSourceSpec {
    /// Sine tone.
    Sine {
        /// Frequency in Hz.
        freq_hz: f64,
    },
    /// Seeded noise.
    Noise {
        /// PRNG seed.
        seed: u64,
    },
    /// WAV file.
    WavFile {
        /// Path to the WAV file.
        path: PathBuf,
    },
}

impl AudioClipSpec {
    /// Validates and converts into a runtime [`AudioClip`].
    pub fn normalize(&self, clip_index: usize) -> Result<AudioClip, AudioError> {
        let err = |message: String| AudioError::InvalidClip {
            clip_index,
            message,
        };
        let [start, end] = self.range;
        if start >= end {
            return Err(err(format!(
                "invalid range [{start}, {end}): start must be less than end"
            )));
        }
        if !self.gain.is_finite() || self.gain < 0.0 {
            return Err(err(format!(
                "gain must be finite and >= 0, found {}",
                self.gain
            )));
        }
        if !self.pan.is_finite() || !(-1.0..=1.0).contains(&self.pan) {
            return Err(err(format!(
                "pan must be within [-1, 1], found {}",
                self.pan
            )));
        }
        let source = match &self.source {
            AudioSourceSpec::Sine { freq_hz } => {
                if !freq_hz.is_finite() || *freq_hz < 0.0 {
                    return Err(err(format!(
                        "sine freq_hz must be finite and >= 0, found {freq_hz}"
                    )));
                }
                AudioSource::Sine { freq_hz: *freq_hz }
            }
            AudioSourceSpec::Noise { seed } => AudioSource::Noise { seed: *seed },
            AudioSourceSpec::WavFile { path } => {
                if path.as_os_str().is_empty() {
                    return Err(err("wav_file path must not be empty".to_string()));
                }
                AudioSource::WavFile { path: path.clone() }
            }
        };
        for (fx_index, effect) in self.fx.iter().enumerate() {
            effect
                .validate()
                .map_err(|message| err(format!("fx[{fx_index}]: {message}")))?;
        }
        Ok(AudioClip {
            range: self.range,
            source,
            gain: self.gain,
            pan: self.pan,
            fade_in_frames: self.fade_in_frames,
            fade_out_frames: self.fade_out_frames,
            fx: self.fx.clone(),
        })
    }
}

impl AudioClip {
    /// Validates clip invariants without knowing the scene length.
    pub fn validate(&self, clip_index: usize) -> Result<(), AudioError> {
        let err = |message: String| AudioError::InvalidClip {
            clip_index,
            message,
        };
        let [start, end] = self.range;
        if start >= end {
            return Err(err(format!(
                "invalid range [{start}, {end}): start must be less than end"
            )));
        }
        if !self.gain.is_finite() || self.gain < 0.0 {
            return Err(err(format!(
                "gain must be finite and >= 0, found {}",
                self.gain
            )));
        }
        if !self.pan.is_finite() || !(-1.0..=1.0).contains(&self.pan) {
            return Err(err(format!(
                "pan must be within [-1, 1], found {}",
                self.pan
            )));
        }
        match &self.source {
            AudioSource::Sine { freq_hz } => {
                if !freq_hz.is_finite() || *freq_hz < 0.0 {
                    return Err(err(format!(
                        "sine freq_hz must be finite and >= 0, found {freq_hz}"
                    )));
                }
            }
            AudioSource::Noise { .. } => {}
            AudioSource::WavFile { path } => {
                if path.as_os_str().is_empty() {
                    return Err(err("wav_file path must not be empty".to_string()));
                }
            }
        }
        for (fx_index, effect) in self.fx.iter().enumerate() {
            effect
                .validate()
                .map_err(|message| err(format!("fx[{fx_index}]: {message}")))?;
        }
        Ok(())
    }

    /// Constant-power stereo pan gains `(left, right)` for this clip.
    pub(crate) fn pan_gains(&self) -> (f64, f64) {
        if self.pan <= -1.0 {
            return (1.0, 0.0);
        }
        if self.pan >= 1.0 {
            return (0.0, 1.0);
        }
        let angle = (self.pan + 1.0) * (PI / 4.0);
        let (sin, cos) = sin_cos_rad(angle);
        (cos, sin)
    }

    /// Linear stereo balance gains `(left, right)` for stereo WAV sources.
    pub(crate) fn balance_gains(&self) -> (f64, f64) {
        let left = (1.0 - self.pan).clamp(0.0, 1.0);
        let right = (1.0 + self.pan).clamp(0.0, 1.0);
        (left, right)
    }
}

/// Evaluates the deterministic mono sine value at absolute integer sample `s`.
pub(crate) fn sine_sample(freq_hz: f64, sample_index: u64, sample_rate: u32) -> f64 {
    if sample_rate == 0 {
        return 0.0;
    }
    let cycles = freq_hz * sample_index as f64 / f64::from(sample_rate);
    sin_cycles(cycles)
}

/// Deterministic validation helpers shared with tests.
pub fn clip_total_samples(
    clip: &AudioClip,
    fps: Rational,
    format: AudioFormat,
) -> Result<u64, AudioError> {
    let (start, _) = crate::clock::try_frame_sample_range(
        clip.range[0],
        u64::from(fps.num),
        u64::from(fps.den),
        u64::from(format.sample_rate),
    )?;
    let (end, _) = crate::clock::try_frame_sample_range(
        clip.range[1],
        u64::from(fps.num),
        u64::from(fps.den),
        u64::from(format.sample_rate),
    )?;
    Ok(end.saturating_sub(start))
}

// ---- YAML deserialization ----

fn default_gain() -> f64 {
    1.0
}

fn default_pan() -> f64 {
    0.0
}

impl<'de> Deserialize<'de> for AudioClipSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_clip(&value).map_err(de::Error::custom)
    }
}

impl<'de> Deserialize<'de> for AudioSourceSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_source(&value).map_err(de::Error::custom)
    }
}

fn parse_clip(value: &serde_yaml_ng::Value) -> Result<AudioClipSpec, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "audio clip must be a mapping".to_string())?;
    for key in map.keys() {
        let name = key
            .as_str()
            .ok_or_else(|| "audio clip keys must be strings".to_string())?;
        if !matches!(
            name,
            "range"
                | "source"
                | "gain"
                | "pan"
                | "fade_in_frames"
                | "fade_out_frames"
                | "fx"
                | "effects"
        ) {
            return Err(format!(
                "unknown audio clip field `{name}`; expected range, source, gain, pan, fade_in_frames, fade_out_frames, fx/effects"
            ));
        }
    }
    let range_value = get(map, "range").ok_or_else(|| "audio clip requires `range`".to_string())?;
    let range = parse_range(range_value)?;
    let source_value =
        get(map, "source").ok_or_else(|| "audio clip requires `source`".to_string())?;
    let source = parse_source(source_value)?;
    let gain = match get(map, "gain") {
        Some(v) => v
            .as_f64()
            .ok_or_else(|| "audio clip `gain` must be a number".to_string())?,
        None => default_gain(),
    };
    let pan = match get(map, "pan") {
        Some(v) => v
            .as_f64()
            .ok_or_else(|| "audio clip `pan` must be a number".to_string())?,
        None => default_pan(),
    };
    let fade_in_frames = match get(map, "fade_in_frames") {
        Some(v) => v
            .as_u64()
            .ok_or_else(|| "audio clip `fade_in_frames` must be a u64".to_string())?,
        None => 0,
    };
    let fade_out_frames = match get(map, "fade_out_frames") {
        Some(v) => v
            .as_u64()
            .ok_or_else(|| "audio clip `fade_out_frames` must be a u64".to_string())?,
        None => 0,
    };
    let fx_value = match (get(map, "fx"), get(map, "effects")) {
        (Some(_), Some(_)) => {
            return Err("audio clip cannot specify both `fx` and `effects`".to_string());
        }
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    };
    let fx = match fx_value {
        None => Vec::new(),
        Some(value) => {
            let items = value
                .as_sequence()
                .ok_or_else(|| "audio clip `fx`/`effects` must be a sequence".to_string())?;
            let mut chain = Vec::with_capacity(items.len());
            for item in items {
                let effect: crate::fx::AudioFx = serde_yaml_ng::from_value(item.clone())
                    .map_err(|error| format!("invalid audio clip fx: {error}"))?;
                chain.push(effect);
            }
            chain
        }
    };
    Ok(AudioClipSpec {
        range,
        source,
        gain,
        pan,
        fade_in_frames,
        fade_out_frames,
        fx,
    })
}

fn parse_range(value: &serde_yaml_ng::Value) -> Result<[u64; 2], String> {
    let items = value
        .as_sequence()
        .ok_or_else(|| "audio clip `range` must be an array of two integers".to_string())?;
    if items.len() != 2 {
        return Err(format!(
            "audio clip `range` must have exactly 2 integers, found {}",
            items.len()
        ));
    }
    let start = items[0]
        .as_u64()
        .ok_or_else(|| "audio clip `range[0]` must be a u64".to_string())?;
    let end = items[1]
        .as_u64()
        .ok_or_else(|| "audio clip `range[1]` must be a u64".to_string())?;
    Ok([start, end])
}

fn parse_source(value: &serde_yaml_ng::Value) -> Result<AudioSourceSpec, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "audio source must be a mapping with a `type` field".to_string())?;
    let type_name = get(map, "type")
        .and_then(serde_yaml_ng::Value::as_str)
        .ok_or_else(|| "audio source requires a string `type` field".to_string())?;
    match type_name {
        "sine" => {
            reject_unknown(map, &["type", "freq_hz"])?;
            let freq_hz = get(map, "freq_hz")
                .ok_or_else(|| "sine source requires `freq_hz`".to_string())?
                .as_f64()
                .ok_or_else(|| "sine `freq_hz` must be a number".to_string())?;
            Ok(AudioSourceSpec::Sine { freq_hz })
        }
        "noise" => {
            reject_unknown(map, &["type", "seed"])?;
            let seed = get(map, "seed")
                .ok_or_else(|| "noise source requires `seed`".to_string())?
                .as_u64()
                .ok_or_else(|| "noise `seed` must be a u64".to_string())?;
            Ok(AudioSourceSpec::Noise { seed })
        }
        "wav_file" => {
            reject_unknown(map, &["type", "path"])?;
            let path = get(map, "path")
                .ok_or_else(|| "wav_file source requires `path`".to_string())?
                .as_str()
                .ok_or_else(|| "wav_file `path` must be a string".to_string())?;
            Ok(AudioSourceSpec::WavFile {
                path: PathBuf::from(path),
            })
        }
        other => Err(format!(
            "unknown audio source type `{other}`; expected `sine`, `noise`, or `wav_file`"
        )),
    }
}

fn reject_unknown(map: &serde_yaml_ng::Mapping, allowed: &[&str]) -> Result<(), String> {
    for key in map.keys() {
        let name = key
            .as_str()
            .ok_or_else(|| "audio source keys must be strings".to_string())?;
        if !allowed.contains(&name) {
            return Err(format!(
                "unknown audio source field `{name}`; expected one of: {}",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

fn get<'a>(map: &'a serde_yaml_ng::Mapping, key: &str) -> Option<&'a serde_yaml_ng::Value> {
    map.get(serde_yaml_ng::Value::String(key.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_is_deterministic_and_seed_sensitive() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        let mut c = SplitMix64::new(43);
        for _ in 0..8 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        assert_ne!(a.next_u64(), c.next_u64());
    }

    #[test]
    fn deterministic_sine_matches_known_values() {
        assert!(sin_cycles(0.0).abs() < 1e-12);
        assert!((sin_cycles(0.25) - 1.0).abs() < 1e-12);
        assert!(sin_cycles(0.5).abs() < 1e-12);
        assert!((sin_cycles(0.75) + 1.0).abs() < 1e-12);
        // Large cycle counts reduce via fractional part.
        assert!((sin_cycles(1_000_000.25) - 1.0).abs() < 1e-9);
        // Negative reduced angles (fractions in (0.5, 1.0)) must keep sign.
        assert!((sin_cycles(2.625) + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
        assert!((sin_cycles(2.875) + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-9);
    }

    #[test]
    fn clips_validate_ranges_gain_pan_and_frequency() -> Result<(), Box<dyn std::error::Error>> {
        let base = AudioClip {
            range: [0, 10],
            source: AudioSource::Sine { freq_hz: 440.0 },
            gain: 1.0,
            pan: 0.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: Vec::new(),
        };
        base.validate(0)?;

        let mut bad = base.clone();
        bad.range = [10, 10];
        assert!(matches!(
            bad.validate(0),
            Err(AudioError::InvalidClip { clip_index: 0, .. })
        ));

        let mut bad_gain = base.clone();
        bad_gain.gain = -0.1;
        assert!(bad_gain.validate(0).is_err());

        let mut bad_pan = base.clone();
        bad_pan.pan = 1.5;
        assert!(bad_pan.validate(0).is_err());

        let mut bad_freq = base;
        bad_freq.source = AudioSource::Sine { freq_hz: f64::NAN };
        assert!(bad_freq.validate(0).is_err());
        Ok(())
    }

    #[test]
    fn yaml_source_parses_all_variants() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
- range: [0, 30]
  source:
    type: sine
    freq_hz: 440
  gain: 0.25
  pan: -0.5
  fade_in_frames: 2
  fade_out_frames: 4
- range: [10, 20]
  source:
    type: noise
    seed: 99
- range: [0, 5]
  source:
    type: wav_file
    path: /tmp/nonexistent.wav
";
        let clips: Vec<AudioClipSpec> = serde_yaml_ng::from_str(yaml)?;
        assert_eq!(clips.len(), 3);
        assert_eq!(clips[0].gain, 0.25);
        assert_eq!(clips[0].pan, -0.5);
        assert_eq!(clips[1].source, AudioSourceSpec::Noise { seed: 99 });
        assert_eq!(
            clips[2].source,
            AudioSourceSpec::WavFile {
                path: PathBuf::from("/tmp/nonexistent.wav")
            }
        );
        // Unknown fields and unknown source types must fail loudly.
        let bad_field = "range: [0, 1]\nsource: {type: sine, freq_hz: 1}\nbogus: 1\n";
        assert!(serde_yaml_ng::from_str::<Vec<AudioClipSpec>>(&format!("- {bad_field}")).is_err());
        let bad_type = "range: [0, 1]\nsource: {type: square, freq_hz: 1}\n";
        assert!(serde_yaml_ng::from_str::<Vec<AudioClipSpec>>(&format!("- {bad_type}")).is_err());
        let with_effects = "range: [0, 4]\nsource: {type: sine, freq_hz: 440}\neffects:\n  - type: eq\n    freq_hz: 1000\n    gain_db: 3\n  - type: limiter\n    threshold_db: -1\n";
        let indented = with_effects.replace('\n', "\n  ");
        let clips: Vec<AudioClipSpec> = serde_yaml_ng::from_str(&format!("- {indented}"))?;
        assert_eq!(clips[0].fx.len(), 2);
        let both = "range: [0, 4]\nsource: {type: sine, freq_hz: 440}\nfx: []\neffects: []\n";
        let both_indented = both.replace('\n', "\n  ");
        assert!(
            serde_yaml_ng::from_str::<Vec<AudioClipSpec>>(&format!("- {both_indented}")).is_err()
        );
        Ok(())
    }
}
