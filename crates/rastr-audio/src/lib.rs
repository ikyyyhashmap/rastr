//! Deterministic, sample-accurate audio track compiler locked to `rastr`'s
//! rational integer frame clock.
//!
//! Time never drifts: per-frame sample boundaries are computed with exact
//! `u128` integer math from `(frame_index, fps_num/fps_den, sample_rate)`, and
//! all synthesis/envelopes/mixing happen in the compiler to produce flat
//! interleaved `f32` PCM.

#![warn(missing_docs)]

use std::path::PathBuf;
use thiserror::Error;

pub mod clock;
pub mod dsp;
pub mod fx;
pub mod mix;
pub mod synth;
pub mod wav;

pub use clock::{
    AudioFormat, frame_sample_range, total_samples, try_frame_sample_range, try_total_samples,
};
pub use dsp::{
    BiquadEq, BrickwallLimiter, Compressor, EqBandKind, SchroederReverb, apply_biquad_eq,
    apply_brickwall_limiter, apply_compressor, apply_schroeder_reverb,
};
pub use fx::{AudioFx, apply_fx_chain, validate_fx_chain};
pub use mix::{mix_tracks, mix_tracks_with_fx, validate_clips};
pub use synth::{AudioClip, AudioClipSpec, AudioSource, AudioSourceSpec, SplitMix64};
pub use wav::{DecodedWav, decode_wav, encode_wav_pcm16, read_wav_file};

/// Errors produced by audio scheduling, synthesis, mixing, and WAV I/O.
#[derive(Debug, Error)]
pub enum AudioError {
    /// Invalid audio format (zero rate/channels, unsupported layout).
    #[error("invalid audio format: {message}")]
    InvalidFormat {
        /// Actionable description.
        message: String,
    },
    /// Integer sample-clock error (zero FPS or arithmetic overflow).
    #[error("audio clock error: {message}")]
    Clock {
        /// Actionable description.
        message: String,
    },
    /// Invalid clip configuration.
    #[error("audio clip {clip_index}: {message}")]
    InvalidClip {
        /// 0-based clip index in declaration order.
        clip_index: usize,
        /// Actionable description.
        message: String,
    },
    /// Malformed or truncated WAV input.
    #[error("malformed WAV: {message}")]
    MalformedWav {
        /// Actionable description.
        message: String,
    },
    /// Unsupported WAV encoding (only PCM16 and IEEE F32 are accepted).
    #[error("unsupported WAV format: {message}")]
    UnsupportedWavFormat {
        /// Actionable description.
        message: String,
    },
    /// A WAV clip's channel count or sample rate does not match the output.
    #[error(
        "WAV `{path}` format mismatch: file is {file_channels}ch @ {file_rate}Hz, expected {expected_channels}ch @ {expected_rate}Hz"
    )]
    WavFormatMismatch {
        /// Clip file path.
        path: PathBuf,
        /// File channel count.
        file_channels: u16,
        /// File sample rate.
        file_rate: u32,
        /// Expected channel count.
        expected_channels: u16,
        /// Expected sample rate.
        expected_rate: u32,
    },
    /// I/O failure reading/writing an audio asset.
    #[error("audio i/o error for `{path}`: {source}")]
    Io {
        /// Path involved.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Mixed sample became NaN due to invalid arithmetic.
    #[error("non-finite mixed sample at index {index}")]
    NonFiniteMixedSample {
        /// Flat interleaved sample index.
        index: usize,
    },
    /// Audio effect validation or application failed.
    #[error("invalid audio effect: {message}")]
    InvalidFx {
        /// Actionable description.
        message: String,
    },
    /// Buffer length was not interleaved-compatible.
    #[error("bad audio buffer length {actual}: {message}")]
    BufferLength {
        /// Actual buffer length.
        actual: usize,
        /// Actionable description.
        message: String,
    },
}
