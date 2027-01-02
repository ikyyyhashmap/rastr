//! Deterministic, pure safe-Rust DSP processors for `rastr-audio`.
//!
//! Every processor is stateless across calls (all filter state is allocated
//! fresh inside the call), uses only IEEE-754 `f64` arithmetic and fixed
//! deterministic math routines (Taylor-series `sin`/`cos`/`exp`/`ln`, no
//! platform `libm`), and processes interleaved channels in ascending channel
//! order and frames in ascending index order. Identical input buffers therefore
//! produce bit-identical output on every run.

use crate::AudioError;
use crate::clock::AudioFormat;
use crate::synth::sin_cos_rad;
use std::f64::consts::{LN_2, LN_10, PI};

/// Maximum absolute EQ boost/cut in dB accepted by [`BiquadEq`].
const EQ_GAIN_DB_LIMIT: f64 = 24.0;
/// Minimum compressor threshold in dB accepted by [`Compressor`].
const COMPRESSOR_THRESHOLD_DB_MIN: f64 = -120.0;
/// Maximum compressor/limiter threshold in dB accepted by [`Compressor`] and
/// [`BrickwallLimiter`].
const THRESHOLD_DB_MAX: f64 = 24.0;
/// Maximum compressor makeup gain in dB accepted by [`Compressor`].
const MAKEUP_DB_LIMIT: f64 = 24.0;

const COMB_DELAYS_44K1: [usize; 4] = [1116, 1188, 1277, 1356];
const ALLPASS_DELAYS_44K1: [usize; 2] = [556, 441];
const COMB_FEEDBACK_BASE: f64 = 0.7;
const COMB_FEEDBACK_RANGE: f64 = 0.28;
const ALLPASS_FEEDBACK: f64 = 0.5;
const COMB_SUM_SCALE: f64 = 0.25;

// ---- Deterministic elementary math ----

/// Deterministic `exp(x)` using range reduction by `ln(2)` and a 20-term
/// Taylor series (no platform `libm`).
fn deterministic_exp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.78 {
        return f64::INFINITY;
    }
    if x < -745.0 {
        return 0.0;
    }
    let bias = if x >= 0.0 { 0.5 } else { -0.5 };
    let k_f = (x / LN_2 + bias).trunc();
    let r = x - k_f * LN_2;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=20_i32 {
        term *= r / f64::from(n);
        sum += term;
    }
    let k = k_f as i32;
    if k < -1022 {
        return 0.0;
    }
    if k > 1023 {
        // `x <= 709.78` implies `k == 1024`; scale in two steps so finite
        // values near `exp(709)` do not overflow prematurely.
        return (sum * 2.0) * f64::from_bits(2046_u64 << 52);
    }
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    sum * scale
}

/// Deterministic natural logarithm for positive finite `x`, using IEEE-754
/// bit decomposition plus an `atanh` series on the reduced mantissa.
fn deterministic_ln(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let bits = x.to_bits();
    let raw_exponent = ((bits >> 52) & 0x7ff) as i32;
    let (mut exponent, mut mantissa) = if raw_exponent == 0 {
        // Subnormal: scale by `2^52` to reach the normal range.
        let scaled = x * 4_503_599_627_370_496.0;
        let scaled_bits = scaled.to_bits();
        let scaled_exponent = ((scaled_bits >> 52) & 0x7ff) as i32;
        (
            scaled_exponent - 1023 - 52,
            f64::from_bits((scaled_bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000),
        )
    } else {
        (
            raw_exponent - 1023,
            f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000),
        )
    };
    if mantissa > std::f64::consts::SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    let z = (mantissa - 1.0) / (mantissa + 1.0);
    let z2 = z * z;
    let mut term = z;
    let mut sum = z;
    for n in 1..=12_i32 {
        term *= z2;
        sum += term / f64::from(2 * n + 1);
    }
    2.0 * sum + f64::from(exponent) * LN_2
}

/// Converts decibels to a linear amplitude ratio (`10^(db/20)`).
fn db_to_linear(db: f64) -> f64 {
    deterministic_exp(db * LN_10 / 20.0)
}

/// Converts a positive linear amplitude ratio to decibels (`20*log10(x)`).
fn linear_to_db(linear: f64) -> f64 {
    if linear <= 0.0 {
        return f64::NEG_INFINITY;
    }
    20.0 * deterministic_ln(linear) / LN_10
}

/// Validates the audio format, channel count, and interleaved buffer length.
fn prepare_buffer(
    samples_len: usize,
    channels: u16,
    format: AudioFormat,
) -> Result<usize, AudioError> {
    format.validate()?;
    if channels == 0 {
        return Err(AudioError::InvalidFormat {
            message: "channels must be > 0".to_string(),
        });
    }
    let channel_count = usize::from(channels);
    if samples_len.checked_rem(channel_count) != Some(0) {
        return Err(AudioError::BufferLength {
            actual: samples_len,
            message: format!("sample count must be a multiple of channels {channels}"),
        });
    }
    Ok(channel_count)
}

// ---- Parametric EQ ----

/// Kind of RBJ biquad equalizer band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EqBandKind {
    /// Low shelf: boosts/cuts frequencies below `freq_hz`, unity above.
    LowShelf,
    /// High shelf: unity below `freq_hz`, boosts/cuts frequencies above.
    HighShelf,
    /// Peaking EQ: bell-shaped boost/cut centered at `freq_hz`.
    Peaking,
}

/// Single RBJ biquad equalizer band.
///
/// Coefficients follow the RBJ Audio EQ Cookbook formulas with
/// `A = 10^(gain_db/40)`, `w0 = 2*pi*freq_hz/sample_rate`, and
/// `alpha = sin(w0)/(2*q)` for all band kinds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiquadEq {
    /// Band shape.
    pub kind: EqBandKind,
    /// Center/corner frequency in Hz (`0 < freq_hz < sample_rate/2`).
    pub freq_hz: f64,
    /// Boost/cut in dB, finite and within `[-24, 24]`.
    pub gain_db: f64,
    /// Quality factor, finite and `> 0`.
    pub q: f64,
}

impl BiquadEq {
    /// Validates all band parameters against a concrete audio format.
    pub fn validate(&self, format: AudioFormat) -> Result<(), AudioError> {
        format.validate()?;
        let nyquist = f64::from(format.sample_rate) * 0.5;
        if !self.freq_hz.is_finite() || self.freq_hz <= 0.0 || self.freq_hz >= nyquist {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "eq freq_hz must be finite and within (0, {nyquist}) for sample rate {}, found {}",
                    format.sample_rate, self.freq_hz
                ),
            });
        }
        if !self.gain_db.is_finite()
            || !(-EQ_GAIN_DB_LIMIT..=EQ_GAIN_DB_LIMIT).contains(&self.gain_db)
        {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "eq gain_db must be finite and within [-{EQ_GAIN_DB_LIMIT}, {EQ_GAIN_DB_LIMIT}], found {}",
                    self.gain_db
                ),
            });
        }
        if !self.q.is_finite() || self.q <= 0.0 {
            return Err(AudioError::InvalidFx {
                message: format!("eq q must be finite and > 0, found {}", self.q),
            });
        }
        Ok(())
    }
}

struct BiquadCoefficients {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

fn biquad_coefficients(
    band: &BiquadEq,
    sample_rate: u32,
) -> Result<BiquadCoefficients, AudioError> {
    let a = db_to_linear(band.gain_db / 2.0);
    let w0 = 2.0 * PI * band.freq_hz / f64::from(sample_rate);
    let (sin_w, cos_w) = sin_cos_rad(w0);
    let alpha = sin_w / (2.0 * band.q);
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
    let a_plus_1 = a + 1.0;
    let a_minus_1 = a - 1.0;
    let (b0, b1, b2, a0, a1, a2) = match band.kind {
        EqBandKind::Peaking => (
            1.0 + alpha * a,
            -2.0 * cos_w,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * cos_w,
            1.0 - alpha / a,
        ),
        EqBandKind::LowShelf => (
            a * (a_plus_1 - a_minus_1 * cos_w + two_sqrt_a_alpha),
            2.0 * a * (a_minus_1 - a_plus_1 * cos_w),
            a * (a_plus_1 - a_minus_1 * cos_w - two_sqrt_a_alpha),
            a_plus_1 + a_minus_1 * cos_w + two_sqrt_a_alpha,
            -2.0 * (a_minus_1 + a_plus_1 * cos_w),
            a_plus_1 + a_minus_1 * cos_w - two_sqrt_a_alpha,
        ),
        EqBandKind::HighShelf => (
            a * (a_plus_1 + a_minus_1 * cos_w + two_sqrt_a_alpha),
            -2.0 * a * (a_minus_1 + a_plus_1 * cos_w),
            a * (a_plus_1 + a_minus_1 * cos_w - two_sqrt_a_alpha),
            a_plus_1 - a_minus_1 * cos_w + two_sqrt_a_alpha,
            2.0 * (a_minus_1 - a_plus_1 * cos_w),
            a_plus_1 - a_minus_1 * cos_w - two_sqrt_a_alpha,
        ),
    };
    if !a0.is_finite() || a0 == 0.0 {
        return Err(AudioError::InvalidFx {
            message: format!(
                "eq coefficients have invalid denominator a0={a0} for freq_hz={} q={}",
                band.freq_hz, band.q
            ),
        });
    }
    let inv_a0 = 1.0 / a0;
    Ok(BiquadCoefficients {
        b0: b0 * inv_a0,
        b1: b1 * inv_a0,
        b2: b2 * inv_a0,
        a1: a1 * inv_a0,
        a2: a2 * inv_a0,
    })
}

/// Applies a single RBJ biquad EQ band to interleaved `f32` samples in place.
///
/// State is `f64` direct-form-I per channel, reset to zero at the start of the
/// call. Channels are processed independently in ascending channel-index order;
/// frames are processed in ascending sample order.
pub fn apply_biquad_eq(
    samples: &mut [f32],
    channels: u16,
    format: AudioFormat,
    band: &BiquadEq,
) -> Result<(), AudioError> {
    let channel_count = prepare_buffer(samples.len(), channels, format)?;
    band.validate(format)?;
    let coeffs = biquad_coefficients(band, format.sample_rate)?;
    let frames = samples.len() / channel_count;
    for channel in 0..channel_count {
        let mut x1 = 0.0_f64;
        let mut x2 = 0.0_f64;
        let mut y1 = 0.0_f64;
        let mut y2 = 0.0_f64;
        for n in 0..frames {
            let index = n * channel_count + channel;
            let x = f64::from(samples[index]);
            let y =
                coeffs.b0 * x + coeffs.b1 * x1 + coeffs.b2 * x2 - coeffs.a1 * y1 - coeffs.a2 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;
            samples[index] = y as f32;
        }
    }
    Ok(())
}

// ---- Compressor and brickwall limiter ----

/// Feed-forward dynamics compressor parameters.
///
/// Each channel uses its own independent peak envelope follower (channels are
/// **not** linked), so identical channels stay identical and channel ordering
/// cannot affect results.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Compressor {
    /// Compression threshold in dB, finite and within `[-120, 24]`.
    pub threshold_db: f64,
    /// Compression ratio, finite and `>= 1` (`1` is unity).
    pub ratio: f64,
    /// Attack time in milliseconds, finite and `> 0`.
    pub attack_ms: f64,
    /// Release time in milliseconds, finite and `> 0`.
    pub release_ms: f64,
    /// Soft-knee width in dB, finite and `>= 0` (`0` disables the knee).
    pub knee_db: f64,
    /// Post-compression makeup gain in dB, finite and within `[-24, 24]`.
    pub makeup_db: f64,
}

impl Compressor {
    /// Validates compressor parameters (sample-rate independent).
    pub fn validate(&self) -> Result<(), AudioError> {
        if !self.threshold_db.is_finite()
            || !(COMPRESSOR_THRESHOLD_DB_MIN..=THRESHOLD_DB_MAX).contains(&self.threshold_db)
        {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "compressor threshold_db must be finite and within [{COMPRESSOR_THRESHOLD_DB_MIN}, {THRESHOLD_DB_MAX}], found {}",
                    self.threshold_db
                ),
            });
        }
        if !self.ratio.is_finite() || self.ratio < 1.0 {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "compressor ratio must be finite and >= 1, found {}",
                    self.ratio
                ),
            });
        }
        if !self.attack_ms.is_finite() || self.attack_ms <= 0.0 {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "compressor attack_ms must be finite and > 0, found {}",
                    self.attack_ms
                ),
            });
        }
        if !self.release_ms.is_finite() || self.release_ms <= 0.0 {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "compressor release_ms must be finite and > 0, found {}",
                    self.release_ms
                ),
            });
        }
        if !self.knee_db.is_finite() || self.knee_db < 0.0 {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "compressor knee_db must be finite and >= 0, found {}",
                    self.knee_db
                ),
            });
        }
        if !self.makeup_db.is_finite()
            || !(-MAKEUP_DB_LIMIT..=MAKEUP_DB_LIMIT).contains(&self.makeup_db)
        {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "compressor makeup_db must be finite and within [-{MAKEUP_DB_LIMIT}, {MAKEUP_DB_LIMIT}], found {}",
                    self.makeup_db
                ),
            });
        }
        Ok(())
    }

    /// Computes the gain reduction in dB (always `<= 0`) for a detector level.
    fn gain_reduction_db(&self, level_db: f64) -> f64 {
        let over_db = level_db - self.threshold_db;
        let slope = 1.0 / self.ratio - 1.0;
        if self.knee_db > 0.0 && over_db > -self.knee_db * 0.5 && over_db < self.knee_db * 0.5 {
            let x = over_db + self.knee_db * 0.5;
            slope * x * x / (2.0 * self.knee_db)
        } else if over_db > 0.0 {
            over_db * slope
        } else {
            0.0
        }
    }
}

/// Applies a deterministic feed-forward compressor to interleaved `f32`
/// samples in place.
///
/// The detector is a per-channel rectified peak envelope follower with
/// exponential attack/release smoothing (`coeff = exp(-1/(time_ms/1000 * sr))`).
/// Gain reduction uses a quadratic soft knee of width `knee_db`; the same gain
/// (including `makeup_db`) is applied to the sample that produced the detector
/// value. State is `f64` per channel and reset at the start of the call.
pub fn apply_compressor(
    samples: &mut [f32],
    channels: u16,
    format: AudioFormat,
    compressor: &Compressor,
) -> Result<(), AudioError> {
    let channel_count = prepare_buffer(samples.len(), channels, format)?;
    compressor.validate()?;
    let sample_rate = f64::from(format.sample_rate);
    let attack_coeff = deterministic_exp(-1.0 / (compressor.attack_ms * 0.001 * sample_rate));
    let release_coeff = deterministic_exp(-1.0 / (compressor.release_ms * 0.001 * sample_rate));
    let makeup_gain = db_to_linear(compressor.makeup_db);
    let frames = samples.len() / channel_count;
    for channel in 0..channel_count {
        let mut envelope = 0.0_f64;
        for n in 0..frames {
            let index = n * channel_count + channel;
            let x = f64::from(samples[index]);
            let rectified = x.abs();
            let coeff = if rectified > envelope {
                attack_coeff
            } else {
                release_coeff
            };
            envelope = coeff * envelope + (1.0 - coeff) * rectified;
            let gain = if envelope <= 1e-300 {
                makeup_gain
            } else {
                let level_db = linear_to_db(envelope);
                let gain_db = compressor.gain_reduction_db(level_db) + compressor.makeup_db;
                db_to_linear(gain_db)
            };
            samples[index] = (x * gain) as f32;
        }
    }
    Ok(())
}

/// Zero-lookahead brickwall limiter parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrickwallLimiter {
    /// Output ceiling in dB (`10^(threshold_db/20)` linear), finite and within
    /// `[-120, 24]`.
    pub threshold_db: f64,
    /// Release time in milliseconds, finite and `> 0`.
    pub release_ms: f64,
}

impl BrickwallLimiter {
    /// Validates limiter parameters (sample-rate independent).
    pub fn validate(&self) -> Result<(), AudioError> {
        if !self.threshold_db.is_finite()
            || !(COMPRESSOR_THRESHOLD_DB_MIN..=THRESHOLD_DB_MAX).contains(&self.threshold_db)
        {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "limiter threshold_db must be finite and within [{COMPRESSOR_THRESHOLD_DB_MIN}, {THRESHOLD_DB_MAX}], found {}",
                    self.threshold_db
                ),
            });
        }
        if !self.release_ms.is_finite() || self.release_ms <= 0.0 {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "limiter release_ms must be finite and > 0, found {}",
                    self.release_ms
                ),
            });
        }
        Ok(())
    }
}

/// Converts a positive finite `f64` ceiling to the largest `f32` whose `f64`
/// value does not exceed it.
fn ceiling_f32_not_above(ceiling: f64) -> f32 {
    let rounded = ceiling as f32;
    if f64::from(rounded) > ceiling {
        f32::from_bits(rounded.to_bits() - 1)
    } else {
        rounded
    }
}

/// Applies a deterministic zero-lookahead brickwall limiter to interleaved
/// `f32` samples in place.
///
/// Each channel has its own independent gain-reduction state. Gain reduction
/// attacks instantaneously (zero lookahead) and releases exponentially with
/// `release_ms`. After gain reduction, every output sample is hard-clamped to
/// `|sample| <= 10^(threshold_db/20)` in the output `f32` domain, so the
/// ceiling is guaranteed exactly.
pub fn apply_brickwall_limiter(
    samples: &mut [f32],
    channels: u16,
    format: AudioFormat,
    limiter: &BrickwallLimiter,
) -> Result<(), AudioError> {
    let channel_count = prepare_buffer(samples.len(), channels, format)?;
    limiter.validate()?;
    let sample_rate = f64::from(format.sample_rate);
    let ceiling = db_to_linear(limiter.threshold_db);
    if !ceiling.is_finite() || ceiling <= 0.0 {
        return Err(AudioError::InvalidFx {
            message: format!(
                "limiter threshold_db {} produced non-positive ceiling {ceiling}",
                limiter.threshold_db
            ),
        });
    }
    let bound_f32 = ceiling_f32_not_above(ceiling);
    let bound = f64::from(bound_f32);
    let release_coeff = deterministic_exp(-1.0 / (limiter.release_ms * 0.001 * sample_rate));
    let frames = samples.len() / channel_count;
    for channel in 0..channel_count {
        let mut gain = 1.0_f64;
        for n in 0..frames {
            let index = n * channel_count + channel;
            let x = f64::from(samples[index]);
            let magnitude = x.abs();
            let desired_gain = if magnitude > ceiling {
                ceiling / magnitude
            } else {
                1.0
            };
            if desired_gain < gain {
                gain = desired_gain;
            } else if desired_gain > gain {
                gain = release_coeff * gain + (1.0 - release_coeff) * desired_gain;
                if gain > desired_gain {
                    gain = desired_gain;
                }
            }
            let limited = (x * gain).clamp(-bound, bound);
            samples[index] = limited as f32;
        }
    }
    Ok(())
}

// ---- Algorithmic Schroeder reverb ----

/// Classic Schroeder algorithmic reverb parameters.
///
/// The network is 4 parallel feedback comb filters (base delays `1116`, `1188`,
/// `1277`, `1356` samples at 44.1 kHz) followed by 2 series allpass filters
/// (base delays `556`, `441` samples at 44.1 kHz). Comb delay lengths are
/// `round(base * (sample_rate/44100) * room_size)` with a minimum of 1 sample;
/// allpass delay lengths are `round(base * (sample_rate/44100))` with a minimum
/// of 1 sample. Comb feedback is `0.7 + 0.28 * room_size` and the comb damping
/// one-pole coefficient is `damping`. Each channel has independent state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchroederReverb {
    /// Room size in `[0, 1]` (scales comb delay lengths).
    pub room_size: f64,
    /// High-frequency damping in `[0, 1]` (`0` = no damping).
    pub damping: f64,
    /// Wet mix in `[0, 1]` (`0` = dry only, `1` = wet only).
    pub wet_mix: f64,
}

impl SchroederReverb {
    /// Validates reverb parameters.
    pub fn validate(&self) -> Result<(), AudioError> {
        if !self.room_size.is_finite() || !(0.0..=1.0).contains(&self.room_size) {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "reverb room_size must be finite and within [0, 1], found {}",
                    self.room_size
                ),
            });
        }
        if !self.damping.is_finite() || !(0.0..=1.0).contains(&self.damping) {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "reverb damping must be finite and within [0, 1], found {}",
                    self.damping
                ),
            });
        }
        if !self.wet_mix.is_finite() || !(0.0..=1.0).contains(&self.wet_mix) {
            return Err(AudioError::InvalidFx {
                message: format!(
                    "reverb wet_mix must be finite and within [0, 1], found {}",
                    self.wet_mix
                ),
            });
        }
        Ok(())
    }
}

struct CombFilter {
    buffer: Vec<f64>,
    index: usize,
    filter_store: f64,
}

impl CombFilter {
    fn new(length: usize) -> Self {
        let len = length.max(1);
        Self {
            buffer: vec![0.0_f64; len],
            index: 0,
            filter_store: 0.0,
        }
    }

    fn process(&mut self, input: f64, feedback: f64, damping: f64) -> f64 {
        let output = self.buffer[self.index];
        self.filter_store = output * (1.0 - damping) + self.filter_store * damping;
        self.buffer[self.index] = input + self.filter_store * feedback;
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        output
    }
}

struct AllpassFilter {
    buffer: Vec<f64>,
    index: usize,
}

impl AllpassFilter {
    fn new(length: usize) -> Self {
        let len = length.max(1);
        Self {
            buffer: vec![0.0_f64; len],
            index: 0,
        }
    }

    fn process(&mut self, input: f64) -> f64 {
        let delayed = self.buffer[self.index];
        let output = -input + delayed;
        self.buffer[self.index] = input + delayed * ALLPASS_FEEDBACK;
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        output
    }
}

fn scaled_delay(base: usize, scale: f64) -> usize {
    let scaled = base as f64 * scale;
    if !scaled.is_finite() || scaled < 1.0 {
        1
    } else {
        scaled.round() as usize
    }
}

/// Applies a deterministic Schroeder reverb to interleaved `f32` samples in
/// place.
///
/// Each channel is processed independently with fresh `f64` comb/allpass state
/// (4 parallel feedback combs averaged by `0.25`, then 2 series allpasses).
/// Output is `dry * (1 - wet_mix) + wet * wet_mix`.
pub fn apply_schroeder_reverb(
    samples: &mut [f32],
    channels: u16,
    format: AudioFormat,
    reverb: &SchroederReverb,
) -> Result<(), AudioError> {
    let channel_count = prepare_buffer(samples.len(), channels, format)?;
    reverb.validate()?;
    let rate_scale = f64::from(format.sample_rate) / 44_100.0;
    let comb_scale = rate_scale * reverb.room_size;
    let feedback = COMB_FEEDBACK_BASE + COMB_FEEDBACK_RANGE * reverb.room_size;
    let comb_lengths = [
        scaled_delay(COMB_DELAYS_44K1[0], comb_scale),
        scaled_delay(COMB_DELAYS_44K1[1], comb_scale),
        scaled_delay(COMB_DELAYS_44K1[2], comb_scale),
        scaled_delay(COMB_DELAYS_44K1[3], comb_scale),
    ];
    let allpass_lengths = [
        scaled_delay(ALLPASS_DELAYS_44K1[0], rate_scale),
        scaled_delay(ALLPASS_DELAYS_44K1[1], rate_scale),
    ];
    let dry_mix = 1.0 - reverb.wet_mix;
    let frames = samples.len() / channel_count;
    for channel in 0..channel_count {
        let mut combs = [
            CombFilter::new(comb_lengths[0]),
            CombFilter::new(comb_lengths[1]),
            CombFilter::new(comb_lengths[2]),
            CombFilter::new(comb_lengths[3]),
        ];
        let mut allpasses = [
            AllpassFilter::new(allpass_lengths[0]),
            AllpassFilter::new(allpass_lengths[1]),
        ];
        for n in 0..frames {
            let index = n * channel_count + channel;
            let dry = f64::from(samples[index]);
            let mut wet = 0.0_f64;
            for comb in &mut combs {
                wet += comb.process(dry, feedback, reverb.damping);
            }
            wet *= COMB_SUM_SCALE;
            for allpass in &mut allpasses {
                wet = allpass.process(wet);
            }
            samples[index] = (dry * dry_mix + wet * reverb.wet_mix) as f32;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_sample;
    use sha2::{Digest, Sha256};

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

    fn sine(freq_hz: f64, len: usize, sample_rate: u32) -> Vec<f32> {
        (0..len)
            .map(|i| sine_sample(freq_hz, i as u64, sample_rate) as f32)
            .collect()
    }

    fn rms(samples: &[f32]) -> f64 {
        let sum: f64 = samples.iter().map(|s| f64::from(*s) * f64::from(*s)).sum();
        (sum / samples.len().max(1) as f64).sqrt()
    }

    fn sha256_samples(samples: &[f32]) -> String {
        let mut bytes = Vec::with_capacity(samples.len() * 4);
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        let mut text = String::with_capacity(64);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for byte in digest {
            text.push(char::from(HEX[usize::from(byte >> 4)]));
            text.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
        text
    }

    #[test]
    fn deterministic_exp_and_ln_match_std_reference() {
        for i in -300..=300 {
            let x = f64::from(i) * 0.1;
            let ours = deterministic_exp(x);
            let reference = x.exp();
            let tolerance = 1e-12 * reference.abs().max(1e-300);
            assert!(
                (ours - reference).abs() <= tolerance,
                "exp({x}): ours={ours} reference={reference}"
            );
        }
        for i in -120..=120 {
            let x = 10.0_f64.powf(f64::from(i) * 0.1);
            let ours = deterministic_ln(x);
            let reference = x.ln();
            let tolerance = 1e-11 * reference.abs().max(1.0);
            assert!(
                (ours - reference).abs() <= tolerance,
                "ln({x}): ours={ours} reference={reference}"
            );
        }
        assert_eq!(deterministic_exp(0.0), 1.0);
        assert_eq!(deterministic_ln(1.0), 0.0);
        assert!(deterministic_exp(f64::NAN).is_nan());
        assert!(deterministic_ln(-1.0).is_nan());
        assert_eq!(deterministic_ln(0.0), f64::NEG_INFINITY);
    }

    #[test]
    fn dsp_processors_are_bit_deterministic_with_identical_sha256()
    -> Result<(), Box<dyn std::error::Error>> {
        let format = stereo();
        let mono = sine(440.0, 4096, format.sample_rate);
        let mut input = Vec::with_capacity(mono.len() * 2);
        for sample in mono {
            input.push(sample);
            input.push(sample * 0.5);
        }

        let band = BiquadEq {
            kind: EqBandKind::Peaking,
            freq_hz: 1000.0,
            gain_db: -6.0,
            q: 1.0,
        };
        let compressor = Compressor {
            threshold_db: -12.0,
            ratio: 4.0,
            attack_ms: 5.0,
            release_ms: 50.0,
            knee_db: 6.0,
            makeup_db: 2.0,
        };
        let limiter = BrickwallLimiter {
            threshold_db: -3.0,
            release_ms: 20.0,
        };
        let reverb = SchroederReverb {
            room_size: 0.8,
            damping: 0.2,
            wet_mix: 0.5,
        };

        let mut first = input.clone();
        apply_biquad_eq(&mut first, 2, format, &band)?;
        apply_compressor(&mut first, 2, format, &compressor)?;
        apply_brickwall_limiter(&mut first, 2, format, &limiter)?;
        apply_schroeder_reverb(&mut first, 2, format, &reverb)?;

        let mut second = input;
        apply_biquad_eq(&mut second, 2, format, &band)?;
        apply_compressor(&mut second, 2, format, &compressor)?;
        apply_brickwall_limiter(&mut second, 2, format, &limiter)?;
        apply_schroeder_reverb(&mut second, 2, format, &reverb)?;

        let first_bits: Vec<u32> = first.iter().map(|s| s.to_bits()).collect();
        let second_bits: Vec<u32> = second.iter().map(|s| s.to_bits()).collect();
        assert_eq!(first_bits, second_bits);
        let digest_a = sha256_samples(&first);
        let digest_b = sha256_samples(&second);
        assert_eq!(digest_a, digest_b);
        // Golden digest for the deterministic processing chain above; proves
        // the same input hashes identically across independent runs.
        assert_eq!(
            digest_a,
            "1bf9871a22d046c2ce3a61a4dc5eebd8cd25090a0911beb8234b2f75bcea6b49"
        );
        Ok(())
    }

    #[test]
    fn peaking_eq_cuts_center_frequency_and_leaves_far_band()
    -> Result<(), Box<dyn std::error::Error>> {
        let format = mono();
        let len = 48_000;
        let center = sine(1000.0, len, format.sample_rate);
        let far = sine(100.0, len, format.sample_rate);
        let mut center_filtered = center.clone();
        let mut far_filtered = far.clone();
        let band = BiquadEq {
            kind: EqBandKind::Peaking,
            freq_hz: 1000.0,
            gain_db: -12.0,
            q: 1.0,
        };
        apply_biquad_eq(&mut center_filtered, 1, format, &band)?;
        apply_biquad_eq(&mut far_filtered, 1, format, &band)?;
        let tail = len / 2..len;
        let center_ratio = rms(&center_filtered[tail.clone()]) / rms(&center[tail.clone()]);
        let far_ratio = rms(&far_filtered[tail.clone()]) / rms(&far[tail.clone()]);
        // -12 dB at the center frequency => linear gain ~= 0.2512.
        let expected = 10.0_f64.powf(-12.0 / 20.0);
        assert!(
            (center_ratio - expected).abs() < 0.04,
            "center ratio {center_ratio}, expected ~{expected}"
        );
        assert!(
            (far_ratio - 1.0).abs() < 0.03,
            "far band ratio {far_ratio}, expected ~1.0"
        );
        Ok(())
    }

    #[test]
    fn low_shelf_boosts_low_and_leaves_high() -> Result<(), Box<dyn std::error::Error>> {
        let format = mono();
        let len = 48_000;
        let low = sine(50.0, len, format.sample_rate);
        let high = sine(8000.0, len, format.sample_rate);
        let mut low_filtered = low.clone();
        let mut high_filtered = high.clone();
        let band = BiquadEq {
            kind: EqBandKind::LowShelf,
            freq_hz: 120.0,
            gain_db: 9.0,
            q: std::f64::consts::FRAC_1_SQRT_2,
        };
        apply_biquad_eq(&mut low_filtered, 1, format, &band)?;
        apply_biquad_eq(&mut high_filtered, 1, format, &band)?;
        let tail = len / 2..len;
        let low_ratio = rms(&low_filtered[tail.clone()]) / rms(&low[tail.clone()]);
        let high_ratio = rms(&high_filtered[tail.clone()]) / rms(&high[tail]);
        let expected = 10.0_f64.powf(9.0 / 20.0);
        assert!(
            low_ratio > expected * 0.93 && low_ratio <= expected * 1.02,
            "low shelf boost ratio {low_ratio}, expected up to ~{expected}"
        );
        assert!(
            (high_ratio - 1.0).abs() < 0.05,
            "high band ratio {high_ratio}, expected ~1.0"
        );
        Ok(())
    }

    #[test]
    fn high_shelf_boosts_high_and_leaves_low() -> Result<(), Box<dyn std::error::Error>> {
        let format = mono();
        let len = 48_000;
        let low = sine(100.0, len, format.sample_rate);
        let high = sine(10_000.0, len, format.sample_rate);
        let mut low_filtered = low.clone();
        let mut high_filtered = high.clone();
        let band = BiquadEq {
            kind: EqBandKind::HighShelf,
            freq_hz: 4000.0,
            gain_db: 9.0,
            q: std::f64::consts::FRAC_1_SQRT_2,
        };
        apply_biquad_eq(&mut low_filtered, 1, format, &band)?;
        apply_biquad_eq(&mut high_filtered, 1, format, &band)?;
        let tail = len / 2..len;
        let low_ratio = rms(&low_filtered[tail.clone()]) / rms(&low[tail.clone()]);
        let high_ratio = rms(&high_filtered[tail.clone()]) / rms(&high[tail]);
        let expected = 10.0_f64.powf(9.0 / 20.0);
        assert!(
            (low_ratio - 1.0).abs() < 0.05,
            "low band ratio {low_ratio}, expected ~1.0"
        );
        assert!(
            high_ratio > expected * 0.85 && high_ratio <= expected * 1.02,
            "high shelf boost ratio {high_ratio}, expected up to ~{expected}"
        );
        Ok(())
    }

    #[test]
    fn biquad_eq_processes_stereo_channels_independently() -> Result<(), Box<dyn std::error::Error>>
    {
        let format = stereo();
        let left = sine(1000.0, 2048, format.sample_rate);
        let left_len = left.len();
        let mut samples = Vec::with_capacity(left.len() * 2);
        for sample in left {
            samples.push(sample);
            samples.push(0.0_f32);
        }
        let band = BiquadEq {
            kind: EqBandKind::Peaking,
            freq_hz: 1000.0,
            gain_db: -12.0,
            q: 1.0,
        };
        apply_biquad_eq(&mut samples, 2, format, &band)?;
        for frame in 0..left_len {
            assert_eq!(samples[frame * 2 + 1], 0.0);
        }
        assert!((0..left_len).any(|frame| samples[frame * 2].abs() > 0.01));
        Ok(())
    }

    #[test]
    fn biquad_eq_validation_rejects_bad_parameters() {
        let format = mono();
        let mut samples = vec![0.0_f32; 16];
        let good = BiquadEq {
            kind: EqBandKind::Peaking,
            freq_hz: 1000.0,
            gain_db: 6.0,
            q: 1.0,
        };
        assert!(apply_biquad_eq(&mut samples, 1, format, &good).is_ok());

        let bad_cases = [
            BiquadEq {
                freq_hz: 0.0,
                ..good
            },
            BiquadEq {
                freq_hz: -100.0,
                ..good
            },
            BiquadEq {
                freq_hz: 24_000.0,
                ..good
            },
            BiquadEq {
                freq_hz: 30_000.0,
                ..good
            },
            BiquadEq {
                freq_hz: f64::NAN,
                ..good
            },
            BiquadEq {
                freq_hz: f64::INFINITY,
                ..good
            },
            BiquadEq {
                gain_db: 25.0,
                ..good
            },
            BiquadEq {
                gain_db: -25.0,
                ..good
            },
            BiquadEq {
                gain_db: f64::NAN,
                ..good
            },
            BiquadEq { q: 0.0, ..good },
            BiquadEq { q: -1.0, ..good },
            BiquadEq {
                q: f64::NAN,
                ..good
            },
        ];
        for bad in bad_cases {
            assert!(
                matches!(
                    apply_biquad_eq(&mut samples, 1, format, &bad),
                    Err(AudioError::InvalidFx { .. })
                ),
                "expected InvalidFx for {bad:?}"
            );
        }
    }

    #[test]
    fn compressor_attenuates_loud_and_passes_quiet_signal() -> Result<(), Box<dyn std::error::Error>>
    {
        let format = mono();
        let len = 48_000;
        let compressor = Compressor {
            threshold_db: -12.0,
            ratio: 4.0,
            attack_ms: 1.0,
            release_ms: 50.0,
            knee_db: 0.0,
            makeup_db: 0.0,
        };
        let loud = sine(1000.0, len, format.sample_rate);
        let quiet: Vec<f32> = sine(1000.0, len, format.sample_rate)
            .into_iter()
            .map(|s| s * 0.01)
            .collect();
        let mut loud_filtered = loud.clone();
        let mut quiet_filtered = quiet.clone();
        apply_compressor(&mut loud_filtered, 1, format, &compressor)?;
        apply_compressor(&mut quiet_filtered, 1, format, &compressor)?;
        assert!(loud_filtered.iter().all(|s| s.is_finite()));
        let tail = len / 2..len;
        let loud_ratio = rms(&loud_filtered[tail.clone()]) / rms(&loud[tail.clone()]);
        let quiet_ratio = rms(&quiet_filtered[tail.clone()]) / rms(&quiet[tail]);
        assert!(
            loud_ratio < 0.75,
            "loud signal should be compressed, ratio {loud_ratio}"
        );
        assert!(
            (quiet_ratio - 1.0).abs() < 1e-6,
            "quiet signal below threshold should pass, ratio {quiet_ratio}"
        );
        Ok(())
    }

    #[test]
    fn compressor_soft_knee_curve_is_continuous_and_monotonic() {
        let compressor = Compressor {
            threshold_db: -12.0,
            ratio: 4.0,
            attack_ms: 1.0,
            release_ms: 50.0,
            knee_db: 12.0,
            makeup_db: 0.0,
        };
        let slope = 1.0 / compressor.ratio - 1.0;
        // Outside the knee: no reduction below, linear ratio above.
        assert_eq!(compressor.gain_reduction_db(-18.0), 0.0);
        assert_eq!(compressor.gain_reduction_db(-30.0), 0.0);
        let at_upper_edge = compressor.gain_reduction_db(-6.0);
        assert!((at_upper_edge - slope * 6.0).abs() < 1e-12);
        let far_above = compressor.gain_reduction_db(6.0);
        assert!((far_above - slope * 18.0).abs() < 1e-9);
        // At the threshold the quadratic knee is already partially engaged.
        let at_threshold = compressor.gain_reduction_db(-12.0);
        let expected_at_threshold = slope * 6.0 * 6.0 / (2.0 * 12.0);
        assert!((at_threshold - expected_at_threshold).abs() < 1e-12);
        assert!(at_threshold < 0.0);
        assert!(at_upper_edge < at_threshold);
        assert!(far_above < at_upper_edge);
        // The curve is continuous at both knee edges.
        let just_below_upper = compressor.gain_reduction_db(-6.0 - 1e-9);
        assert!((just_below_upper - at_upper_edge).abs() < 1e-9);
        let just_above_lower = compressor.gain_reduction_db(-18.0 + 1e-9);
        assert!(just_above_lower.abs() < 1e-9);
    }

    #[test]
    fn compressor_validation_rejects_bad_parameters() {
        let format = mono();
        let mut samples = vec![0.0_f32; 16];
        let good = Compressor {
            threshold_db: -12.0,
            ratio: 4.0,
            attack_ms: 5.0,
            release_ms: 50.0,
            knee_db: 6.0,
            makeup_db: 0.0,
        };
        assert!(apply_compressor(&mut samples, 1, format, &good).is_ok());
        let bad_cases = [
            Compressor {
                threshold_db: f64::NAN,
                ..good
            },
            Compressor {
                threshold_db: f64::NEG_INFINITY,
                ..good
            },
            Compressor {
                threshold_db: 25.0,
                ..good
            },
            Compressor {
                threshold_db: -121.0,
                ..good
            },
            Compressor { ratio: 0.5, ..good },
            Compressor {
                ratio: f64::NAN,
                ..good
            },
            Compressor {
                attack_ms: 0.0,
                ..good
            },
            Compressor {
                attack_ms: -1.0,
                ..good
            },
            Compressor {
                attack_ms: f64::INFINITY,
                ..good
            },
            Compressor {
                release_ms: 0.0,
                ..good
            },
            Compressor {
                release_ms: f64::NAN,
                ..good
            },
            Compressor {
                knee_db: -0.5,
                ..good
            },
            Compressor {
                knee_db: f64::NAN,
                ..good
            },
            Compressor {
                makeup_db: 25.0,
                ..good
            },
            Compressor {
                makeup_db: f64::NAN,
                ..good
            },
        ];
        for bad in bad_cases {
            assert!(
                matches!(
                    apply_compressor(&mut samples, 1, format, &bad),
                    Err(AudioError::InvalidFx { .. })
                ),
                "expected InvalidFx for {bad:?}"
            );
        }
    }

    #[test]
    fn brickwall_limiter_ceiling_is_exact_and_attack_is_instant()
    -> Result<(), Box<dyn std::error::Error>> {
        let format = mono();
        let threshold_db = -3.0;
        let limiter = BrickwallLimiter {
            threshold_db,
            release_ms: 20.0,
        };
        let ceiling = 10.0_f64.powf(threshold_db / 20.0);
        let mut samples = sine(1000.0, 4096, format.sample_rate)
            .into_iter()
            .map(|s| s * 2.0)
            .collect::<Vec<f32>>();
        // Start with an immediate full-scale spike to prove there is no
        // lookahead delay before gain reduction kicks in.
        samples[0] = 2.0;
        apply_brickwall_limiter(&mut samples, 1, format, &limiter)?;
        assert!(samples.iter().all(|s| s.is_finite()));
        assert!(
            samples
                .iter()
                .all(|s| f64::from(*s).abs() <= ceiling + 1e-6),
            "limiter exceeded ceiling {ceiling}"
        );
        assert!(
            samples.iter().all(|s| f64::from(*s).abs() <= ceiling),
            "limiter exceeded ceiling {ceiling} exactly"
        );
        assert!(
            (f64::from(samples[0]) - ceiling).abs() < 1e-5,
            "first spike should be limited immediately, got {}",
            samples[0]
        );
        let max_magnitude = samples
            .iter()
            .map(|s| f64::from(*s).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_magnitude > ceiling * 0.99,
            "loud material should still reach near the ceiling, max {max_magnitude}"
        );
        Ok(())
    }

    #[test]
    fn brickwall_limiter_passes_signal_below_ceiling_unchanged()
    -> Result<(), Box<dyn std::error::Error>> {
        let format = stereo();
        let limiter = BrickwallLimiter {
            threshold_db: -3.0,
            release_ms: 20.0,
        };
        let original = sine(440.0, 512, format.sample_rate)
            .into_iter()
            .map(|s| s * 0.1)
            .collect::<Vec<f32>>();
        let mut samples = original.clone();
        apply_brickwall_limiter(&mut samples, 1, format, &limiter)?;
        for (before, after) in original.iter().zip(samples.iter()) {
            assert_eq!(
                before.to_bits(),
                after.to_bits(),
                "signal below ceiling must be bit-identical"
            );
        }
        Ok(())
    }

    #[test]
    fn brickwall_limiter_validation_rejects_bad_parameters() {
        let format = mono();
        let mut samples = vec![0.0_f32; 16];
        let good = BrickwallLimiter {
            threshold_db: -3.0,
            release_ms: 20.0,
        };
        assert!(apply_brickwall_limiter(&mut samples, 1, format, &good).is_ok());
        let bad_cases = [
            BrickwallLimiter {
                threshold_db: f64::NAN,
                ..good
            },
            BrickwallLimiter {
                threshold_db: f64::INFINITY,
                ..good
            },
            BrickwallLimiter {
                threshold_db: 25.0,
                ..good
            },
            BrickwallLimiter {
                release_ms: 0.0,
                ..good
            },
            BrickwallLimiter {
                release_ms: -5.0,
                ..good
            },
            BrickwallLimiter {
                release_ms: f64::NAN,
                ..good
            },
        ];
        for bad in bad_cases {
            assert!(
                matches!(
                    apply_brickwall_limiter(&mut samples, 1, format, &bad),
                    Err(AudioError::InvalidFx { .. })
                ),
                "expected InvalidFx for {bad:?}"
            );
        }
    }

    #[test]
    fn schroeder_reverb_tail_is_nonzero_and_decays_without_nan()
    -> Result<(), Box<dyn std::error::Error>> {
        let format = mono();
        let len = 96_000;
        let mut samples = vec![0.0_f32; len];
        samples[0] = 1.0;
        let reverb = SchroederReverb {
            room_size: 0.8,
            damping: 0.2,
            wet_mix: 0.5,
        };
        apply_schroeder_reverb(&mut samples, 1, format, &reverb)?;
        assert!(samples.iter().all(|s| s.is_finite()));
        // Dry path preserves impulse at 0.5 mix, wet path is initially silent.
        assert!((samples[0] - 0.5).abs() < 1e-6);
        // Tail must contain non-zero energy after the initial impulse.
        assert!(
            samples[1..4000].iter().any(|s| s.abs() > 1e-4),
            "expected a non-zero reverb tail"
        );
        let window_len = 16_000;
        let mut window_rms = Vec::new();
        for start in (8_000..=64_000).step_by(window_len) {
            let end = start + window_len;
            window_rms.push(rms(&samples[start..end]));
        }
        for pair in window_rms.windows(2) {
            assert!(
                pair[1] < pair[0],
                "expected monotonic tail decay, window RMS values: {window_rms:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn schroeder_reverb_wet_mix_zero_is_dry_passthrough() -> Result<(), Box<dyn std::error::Error>>
    {
        let format = stereo();
        let original = sine(440.0, 2048, format.sample_rate);
        let original: Vec<f32> = original.into_iter().cycle().take(2048 * 2).collect();
        let mut samples = original.clone();
        let reverb = SchroederReverb {
            room_size: 0.8,
            damping: 0.2,
            wet_mix: 0.0,
        };
        apply_schroeder_reverb(&mut samples, 2, format, &reverb)?;
        let before: Vec<u32> = original.iter().map(|s| s.to_bits()).collect();
        let after: Vec<u32> = samples.iter().map(|s| s.to_bits()).collect();
        assert_eq!(before, after);
        Ok(())
    }

    #[test]
    fn schroeder_reverb_validation_rejects_bad_parameters() {
        let format = mono();
        let mut samples = vec![0.0_f32; 16];
        let good = SchroederReverb {
            room_size: 0.8,
            damping: 0.2,
            wet_mix: 0.5,
        };
        assert!(apply_schroeder_reverb(&mut samples, 1, format, &good).is_ok());
        let bad_cases = [
            SchroederReverb {
                room_size: -0.1,
                ..good
            },
            SchroederReverb {
                room_size: 1.1,
                ..good
            },
            SchroederReverb {
                room_size: f64::NAN,
                ..good
            },
            SchroederReverb {
                damping: -0.1,
                ..good
            },
            SchroederReverb {
                damping: 1.1,
                ..good
            },
            SchroederReverb {
                damping: f64::INFINITY,
                ..good
            },
            SchroederReverb {
                wet_mix: -0.1,
                ..good
            },
            SchroederReverb {
                wet_mix: 1.1,
                ..good
            },
            SchroederReverb {
                wet_mix: f64::NAN,
                ..good
            },
        ];
        for bad in bad_cases {
            assert!(
                matches!(
                    apply_schroeder_reverb(&mut samples, 1, format, &bad),
                    Err(AudioError::InvalidFx { .. })
                ),
                "expected InvalidFx for {bad:?}"
            );
        }
    }

    #[test]
    fn dsp_processors_reject_bad_buffers_and_formats() {
        let band = BiquadEq {
            kind: EqBandKind::Peaking,
            freq_hz: 1000.0,
            gain_db: 0.0,
            q: 1.0,
        };
        let compressor = Compressor {
            threshold_db: -12.0,
            ratio: 4.0,
            attack_ms: 5.0,
            release_ms: 50.0,
            knee_db: 0.0,
            makeup_db: 0.0,
        };
        let limiter = BrickwallLimiter {
            threshold_db: -3.0,
            release_ms: 20.0,
        };
        let reverb = SchroederReverb {
            room_size: 0.8,
            damping: 0.2,
            wet_mix: 0.5,
        };

        // Odd interleaved length with 2 channels.
        let mut odd = vec![0.0_f32; 15];
        let format = stereo();
        assert!(matches!(
            apply_biquad_eq(&mut odd, 2, format, &band),
            Err(AudioError::BufferLength { .. })
        ));
        assert!(matches!(
            apply_compressor(&mut odd, 2, format, &compressor),
            Err(AudioError::BufferLength { .. })
        ));
        assert!(matches!(
            apply_brickwall_limiter(&mut odd, 2, format, &limiter),
            Err(AudioError::BufferLength { .. })
        ));
        assert!(matches!(
            apply_schroeder_reverb(&mut odd, 2, format, &reverb),
            Err(AudioError::BufferLength { .. })
        ));

        // Zero channels.
        let mut even = vec![0.0_f32; 16];
        assert!(matches!(
            apply_biquad_eq(&mut even, 0, format, &band),
            Err(AudioError::InvalidFormat { .. })
        ));
        assert!(matches!(
            apply_compressor(&mut even, 0, format, &compressor),
            Err(AudioError::InvalidFormat { .. })
        ));
        assert!(matches!(
            apply_brickwall_limiter(&mut even, 0, format, &limiter),
            Err(AudioError::InvalidFormat { .. })
        ));
        assert!(matches!(
            apply_schroeder_reverb(&mut even, 0, format, &reverb),
            Err(AudioError::InvalidFormat { .. })
        ));

        // Zero sample rate.
        let bad_format = AudioFormat {
            sample_rate: 0,
            channels: 1,
        };
        assert!(matches!(
            apply_biquad_eq(&mut even, 1, bad_format, &band),
            Err(AudioError::InvalidFormat { .. })
        ));
        assert!(matches!(
            apply_compressor(&mut even, 1, bad_format, &compressor),
            Err(AudioError::InvalidFormat { .. })
        ));
        assert!(matches!(
            apply_brickwall_limiter(&mut even, 1, bad_format, &limiter),
            Err(AudioError::InvalidFormat { .. })
        ));
        assert!(matches!(
            apply_schroeder_reverb(&mut even, 1, bad_format, &reverb),
            Err(AudioError::InvalidFormat { .. })
        ));

        // Empty buffer is valid for every processor.
        assert!(apply_biquad_eq(&mut [], 2, format, &band).is_ok());
        assert!(apply_compressor(&mut [], 2, format, &compressor).is_ok());
        assert!(apply_brickwall_limiter(&mut [], 2, format, &limiter).is_ok());
        assert!(apply_schroeder_reverb(&mut [], 2, format, &reverb).is_ok());
    }
}
