//! Deterministic audio compiler: synthesizes clips, applies sample-accurate
//! linear fade envelopes and stereo panning, sums in declaration order, and
//! clamps the result to `[-1.0, 1.0]`.
//!
//! The executor remains dumb: everything happens here into a flat interleaved
//! `f32` buffer. No floating-point time accumulation is used anywhere—clip
//! ranges are mapped to absolute sample indices with the exact integer clock.

use crate::AudioError;
use crate::clock::{AudioFormat, try_frame_sample_range, try_total_samples};
use crate::fx::{AudioFx, apply_fx_chain, validate_fx_chain};
use crate::synth::{AudioClip, AudioSource};
use crate::wav::read_wav_file;
use rastr_ir::Rational;

/// Linear envelope value for a sample at `sample_offset` within a clip that
/// spans `clip_samples` samples, with fade lengths given in frames converted to
/// samples with exact integer math.
fn fade_envelope(
    sample_offset: u64,
    clip_samples: u64,
    fade_in_samples: u64,
    fade_out_samples: u64,
) -> f64 {
    if clip_samples == 0 {
        return 0.0;
    }
    let mut env = 1.0_f64;
    if fade_in_samples > 0 {
        if sample_offset == 0 {
            return 0.0;
        }
        if sample_offset < fade_in_samples {
            env *= sample_offset as f64 / fade_in_samples as f64;
        }
    }
    if fade_out_samples > 0 {
        let remaining = clip_samples.saturating_sub(1).saturating_sub(sample_offset);
        if sample_offset == clip_samples.saturating_sub(1) {
            return 0.0;
        }
        if remaining < fade_out_samples {
            env *= remaining as f64 / fade_out_samples as f64;
        }
    }
    env
}

/// Validates clips against the total frame count.
pub fn validate_clips(
    clips: &[AudioClip],
    total_frames: u64,
    format: AudioFormat,
) -> Result<(), AudioError> {
    format.validate()?;
    for (clip_index, clip) in clips.iter().enumerate() {
        clip.validate(clip_index)?;
        for (fx_index, effect) in clip.fx.iter().enumerate() {
            effect
                .validate_format(format)
                .map_err(|message| AudioError::InvalidClip {
                    clip_index,
                    message: format!("fx[{fx_index}]: {message}"),
                })?;
        }
        if clip.range[1] > total_frames {
            return Err(AudioError::InvalidClip {
                clip_index,
                message: format!(
                    "range [{}, {}) exceeds total frames {total_frames}",
                    clip.range[0], clip.range[1]
                ),
            });
        }
    }
    Ok(())
}

/// Compiles and mixes `clips` into flat interleaved `f32` PCM for
/// `total_frames` video frames at `fps`, clamped to `[-1.0, 1.0]`.
pub fn mix_tracks(
    clips: &[AudioClip],
    total_frames: u64,
    fps: Rational,
    format: AudioFormat,
) -> Result<Vec<f32>, AudioError> {
    mix_tracks_with_fx(clips, &[], total_frames, fps, format)
}

/// Compiles and mixes clips plus an optional master effect chain.
pub fn mix_tracks_with_fx(
    clips: &[AudioClip],
    master_fx: &[AudioFx],
    total_frames: u64,
    fps: Rational,
    format: AudioFormat,
) -> Result<Vec<f32>, AudioError> {
    validate_clips(clips, total_frames, format)?;
    validate_fx_chain(master_fx).map_err(|message| AudioError::InvalidFx { message })?;
    let fps_num = u64::from(fps.num);
    let fps_den = u64::from(fps.den);
    if fps_num == 0 || fps_den == 0 {
        return Err(AudioError::Clock {
            message: "fps numerator and denominator must be non-zero".to_string(),
        });
    }
    let sample_rate_u64 = u64::from(format.sample_rate);
    let sample_count = try_total_samples(total_frames, fps_num, fps_den, sample_rate_u64)?;
    let channels = usize::from(format.channels);
    let total_values = usize::try_from(sample_count)
        .ok()
        .and_then(|count| count.checked_mul(channels))
        .ok_or_else(|| AudioError::BufferLength {
            actual: 0,
            message: format!(
                "audio buffer size overflows usize ({sample_count} samples x {channels} channels)"
            ),
        })?;
    let mut buffer = vec![0.0_f32; total_values];

    for (clip_index, clip) in clips.iter().enumerate() {
        let local = apply_clip(clip, clip_index, fps, format)?;
        let (clip_start, _) =
            try_frame_sample_range(clip.range[0], fps_num, fps_den, sample_rate_u64)?;
        let start = usize::try_from(clip_start)
            .map_err(|_| AudioError::BufferLength {
                actual: 0,
                message: "clip start sample does not fit usize".to_string(),
            })?
            .checked_mul(channels)
            .ok_or_else(|| AudioError::BufferLength {
                actual: 0,
                message: "clip start value overflow".to_string(),
            })?;
        let end = start
            .checked_add(local.len())
            .ok_or_else(|| AudioError::BufferLength {
                actual: 0,
                message: "clip end value overflow".to_string(),
            })?;
        if end > buffer.len() {
            return Err(AudioError::BufferLength {
                actual: buffer.len(),
                message: "clip exceeds master buffer".to_string(),
            });
        }
        for (dst, src) in buffer[start..end].iter_mut().zip(local.iter()) {
            *dst += *src;
        }
    }

    if !master_fx.is_empty() {
        apply_fx_chain(&mut buffer, format.channels, format, fps, master_fx)?;
    }

    for (index, sample) in buffer.iter_mut().enumerate() {
        if !sample.is_finite() {
            return Err(AudioError::NonFiniteMixedSample { index });
        }
        *sample = sample.clamp(-1.0, 1.0);
    }
    Ok(buffer)
}

fn apply_clip(
    clip: &AudioClip,
    clip_index: usize,
    fps: Rational,
    format: AudioFormat,
) -> Result<Vec<f32>, AudioError> {
    let fps_num = u64::from(fps.num);
    let fps_den = u64::from(fps.den);
    let sample_rate = u64::from(format.sample_rate);
    let channels = usize::from(format.channels);
    let (clip_start, _) = try_frame_sample_range(clip.range[0], fps_num, fps_den, sample_rate)?;
    let (clip_end, _) = try_frame_sample_range(clip.range[1], fps_num, fps_den, sample_rate)?;
    if clip_end <= clip_start {
        return Ok(Vec::new());
    }
    let clip_samples = clip_end - clip_start;
    let local_values = usize::try_from(clip_samples)
        .ok()
        .and_then(|count| count.checked_mul(channels))
        .ok_or_else(|| AudioError::BufferLength {
            actual: 0,
            message: "clip buffer size overflows usize".to_string(),
        })?;
    let mut local = vec![0.0_f32; local_values];

    let fade_in_samples = frame_span_samples(
        clip.fade_in_frames,
        clip.range[0],
        clip.range[1],
        fps_num,
        fps_den,
        sample_rate,
    );
    let fade_out_samples = frame_span_samples(
        clip.fade_out_frames,
        clip.range[0],
        clip.range[1],
        fps_num,
        fps_den,
        sample_rate,
    );
    let (left_pan, right_pan) = clip.pan_gains();
    let (left_balance, right_balance) = clip.balance_gains();

    match &clip.source {
        AudioSource::Sine { freq_hz } => {
            for offset in 0..clip_samples {
                let absolute_sample = clip_start + offset;
                let raw = crate::synth::sine_sample(*freq_hz, absolute_sample, format.sample_rate);
                let env = fade_envelope(offset, clip_samples, fade_in_samples, fade_out_samples)
                    * clip.gain;
                let value = raw * env;
                write_local(
                    &mut local,
                    offset as usize,
                    channels,
                    value,
                    left_pan,
                    right_pan,
                );
            }
        }
        AudioSource::Noise { seed } => {
            let mut rng = crate::synth::SplitMix64::new(*seed);
            for offset in 0..clip_samples {
                let raw = rng.next_bipolar();
                let env = fade_envelope(offset, clip_samples, fade_in_samples, fade_out_samples)
                    * clip.gain;
                let value = raw * env;
                write_local(
                    &mut local,
                    offset as usize,
                    channels,
                    value,
                    left_pan,
                    right_pan,
                );
            }
        }
        AudioSource::WavFile { path } => {
            let decoded = read_wav_file(path)?;
            if decoded.format.channels != format.channels
                || decoded.format.sample_rate != format.sample_rate
            {
                return Err(AudioError::WavFormatMismatch {
                    path: path.clone(),
                    file_channels: decoded.format.channels,
                    file_rate: decoded.format.sample_rate,
                    expected_channels: format.channels,
                    expected_rate: format.sample_rate,
                });
            }
            let source_channels = usize::from(decoded.format.channels);
            let source_frames = decoded.samples.len() / source_channels;
            for offset in 0..clip_samples {
                let source_index = offset as usize;
                let env = fade_envelope(offset, clip_samples, fade_in_samples, fade_out_samples)
                    * clip.gain;
                if source_index < source_frames {
                    let src_start = source_index * source_channels;
                    let dst_start = source_index.checked_mul(channels).ok_or_else(|| {
                        AudioError::BufferLength {
                            actual: clip_index,
                            message: "destination sample index overflow".to_string(),
                        }
                    })?;
                    if channels == 1 {
                        let raw = f64::from(decoded.samples[src_start]);
                        local[dst_start] += (raw * env) as f32;
                    } else if channels == 2 {
                        let left = f64::from(decoded.samples[src_start]);
                        let right = f64::from(decoded.samples[src_start + 1]);
                        let mono = 0.5 * (left + right);
                        let l_out = (left * left_balance + mono * (left_pan - left_balance)) * env;
                        let r_out =
                            (right * right_balance + mono * (right_pan - right_balance)) * env;
                        local[dst_start] += l_out as f32;
                        local[dst_start + 1] += r_out as f32;
                    } else {
                        for channel_index in 0..channels {
                            let raw = if channel_index < source_channels {
                                f64::from(decoded.samples[src_start + channel_index])
                            } else {
                                0.0
                            };
                            let pan_gain = if channel_index == 0 {
                                left_pan
                            } else {
                                right_pan
                            };
                            local[dst_start + channel_index] += (raw * pan_gain * env) as f32;
                        }
                    }
                }
            }
        }
    }
    if !clip.fx.is_empty() {
        apply_fx_chain(&mut local, format.channels, format, fps, &clip.fx)?;
    }
    Ok(local)
}

fn write_local(
    buffer: &mut [f32],
    sample_offset: usize,
    channels: usize,
    value: f64,
    left_pan: f64,
    right_pan: f64,
) {
    let base = sample_offset * channels;
    match channels {
        1 => buffer[base] += value as f32,
        2 => {
            buffer[base] += (value * left_pan) as f32;
            buffer[base + 1] += (value * right_pan) as f32;
        }
        _ => {
            let center = value / (channels as f64);
            for channel in 0..channels {
                let gain = if channel == 0 {
                    left_pan
                } else if channel == 1 {
                    right_pan
                } else {
                    1.0
                };
                buffer[base + channel] += (center * gain) as f32;
            }
        }
    }
}

fn frame_span_samples(
    frame_count: u64,
    range_start: u64,
    range_end: u64,
    fps_num: u64,
    fps_den: u64,
    sample_rate: u64,
) -> u64 {
    if frame_count == 0 {
        return 0;
    }
    let clamped = frame_count.min(range_end.saturating_sub(range_start));
    let end_frame = range_start.saturating_add(clamped);
    let start = try_frame_sample_range(range_start, fps_num, fps_den, sample_rate)
        .map(|(start, _)| start)
        .unwrap_or(0);
    let end = try_frame_sample_range(end_frame, fps_num, fps_den, sample_rate)
        .map(|(start, _)| start)
        .unwrap_or(start);
    end.saturating_sub(start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{frame_sample_range, total_samples};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path(name: &str) -> PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "rastr-audio-test-{}-{}-{}",
            std::process::id(),
            id,
            name
        ))
    }

    fn stereo() -> AudioFormat {
        AudioFormat {
            sample_rate: 48_000,
            channels: 2,
        }
    }

    fn mono() -> AudioFormat {
        AudioFormat {
            sample_rate: 48_000,
            channels: 1,
        }
    }

    fn fps30() -> Rational {
        Rational { num: 30, den: 1 }
    }

    #[test]
    fn same_noise_seed_is_byte_identical_and_different_seed_differs()
    -> Result<(), Box<dyn std::error::Error>> {
        let clip = |seed: u64| AudioClip {
            range: [0, 4],
            source: AudioSource::Noise { seed },
            gain: 0.5,
            pan: 0.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: Vec::new(),
        };
        let format = stereo();
        let a = mix_tracks(&[clip(17)], 4, fps30(), format)?;
        let b = mix_tracks(&[clip(17)], 4, fps30(), format)?;
        let c = mix_tracks(&[clip(18)], 4, fps30(), format)?;
        let a_bytes: Vec<u32> = a.iter().map(|s| s.to_bits()).collect();
        let b_bytes: Vec<u32> = b.iter().map(|s| s.to_bits()).collect();
        assert_eq!(a_bytes, b_bytes, "same seed must be byte-identical");
        assert_ne!(a, c, "different seed must differ");
        assert_eq!(a.len(), total_samples(4, 30, 1, 48_000) as usize * 2);
        Ok(())
    }

    #[test]
    fn fade_in_starts_at_zero_and_fade_out_ends_at_zero() -> Result<(), Box<dyn std::error::Error>>
    {
        let format = mono();
        // fps 30, 2 frames => 3200 samples; fade in 1 frame (1600 samples),
        // fade out 1 frame (1600 samples).
        let clip = AudioClip {
            range: [0, 2],
            source: AudioSource::Sine { freq_hz: 440.0 },
            gain: 1.0,
            pan: 0.0,
            fade_in_frames: 1,
            fade_out_frames: 1,
            fx: Vec::new(),
        };
        let mixed = mix_tracks(&[clip], 2, fps30(), format)?;
        let (_, _) = frame_sample_range(0, 30, 1, 48_000);
        let total = total_samples(2, 30, 1, 48_000) as usize;
        assert_eq!(mixed.len(), total);
        assert_eq!(mixed[0], 0.0, "first sample must be exactly zero");
        assert_eq!(mixed[total - 1], 0.0, "last sample must be exactly zero");
        // Interior samples must be non-zero somewhere.
        assert!(mixed.iter().any(|s| s.abs() > 1e-6));
        Ok(())
    }

    #[test]
    fn loud_tracks_sum_and_clamp_without_nans() -> Result<(), Box<dyn std::error::Error>> {
        let clip = AudioClip {
            range: [0, 1],
            source: AudioSource::Noise { seed: 3 },
            gain: 4.0,
            pan: 0.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: Vec::new(),
        };
        let mixed = mix_tracks(&[clip.clone(), clip.clone(), clip], 1, fps30(), stereo())?;
        assert!(mixed.iter().all(|sample| sample.is_finite()));
        assert!(mixed.iter().all(|sample| (-1.0..=1.0).contains(sample)));
        assert!(
            mixed.iter().any(|sample| sample.abs() >= 0.99),
            "expected loud sum to hit clamp"
        );
        Ok(())
    }

    #[test]
    fn pan_routes_all_energy_for_mono_center_and_sides() -> Result<(), Box<dyn std::error::Error>> {
        let base = || AudioClip {
            range: [0, 1],
            source: AudioSource::Sine { freq_hz: 100.0 },
            gain: 1.0,
            pan: -1.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: Vec::new(),
        };
        let format = stereo();
        let left_only = mix_tracks(&[base()], 1, fps30(), format)?;
        assert!(left_only.chunks_exact(2).all(|pair| pair[1] == 0.0));
        assert!(left_only.chunks_exact(2).any(|pair| pair[0].abs() > 0.1));

        let mut right = base();
        right.pan = 1.0;
        let right_only = mix_tracks(&[right], 1, fps30(), format)?;
        assert!(right_only.chunks_exact(2).all(|pair| pair[0] == 0.0));
        assert!(right_only.chunks_exact(2).any(|pair| pair[1].abs() > 0.1));
        Ok(())
    }

    #[test]
    fn clips_only_write_their_frame_range() -> Result<(), Box<dyn std::error::Error>> {
        let clip = AudioClip {
            range: [1, 2],
            source: AudioSource::Sine { freq_hz: 440.0 },
            gain: 1.0,
            pan: 0.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: Vec::new(),
        };
        let format = mono();
        let mixed = mix_tracks(&[clip], 3, fps30(), format)?;
        // Frame 0 is silence: 1600 samples.
        assert!(mixed[..1600].iter().all(|s| *s == 0.0));
        // Frame 1 has signal.
        assert!(mixed[1600..3200].iter().any(|s| s.abs() > 1e-6));
        // Frame 2 silence.
        assert!(mixed[3200..4800].iter().all(|s| *s == 0.0));
        Ok(())
    }

    #[test]
    fn wav_file_source_plays_back_in_sync() -> Result<(), Box<dyn std::error::Error>> {
        // Engineered WAV: frame 0 of a 30fps clip = 1600 samples => 1 frame.
        let format = mono();
        let source_samples = vec![0.5_f32; 1600];
        let wav_bytes = crate::wav::encode_wav_pcm16(&source_samples, format)?;
        let path = temp_path("source.wav");
        fs::write(&path, wav_bytes)?;
        let clip = AudioClip {
            range: [1, 2],
            source: AudioSource::WavFile { path: path.clone() },
            gain: 1.0,
            pan: 0.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: Vec::new(),
        };
        let mixed = mix_tracks(&[clip], 2, fps30(), format)?;
        assert!(mixed[..1600].iter().all(|s| *s == 0.0));
        assert!(mixed[1600..].iter().all(|s| (*s - 0.5).abs() < 1e-4));
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn wav_file_format_mismatch_and_missing_file_error() -> Result<(), Box<dyn std::error::Error>> {
        let path = temp_path("mismatch.wav");
        let wav_bytes = crate::wav::encode_wav_pcm16(
            &[0.0; 8],
            AudioFormat {
                sample_rate: 44_100,
                channels: 1,
            },
        )?;
        fs::write(&path, wav_bytes)?;
        let clip = AudioClip {
            range: [0, 1],
            source: AudioSource::WavFile { path: path.clone() },
            gain: 1.0,
            pan: 0.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: Vec::new(),
        };
        assert!(matches!(
            mix_tracks(&[clip], 1, fps30(), mono()),
            Err(AudioError::WavFormatMismatch { .. })
        ));
        let _ = fs::remove_file(&path);

        let missing = AudioClip {
            range: [0, 1],
            source: AudioSource::WavFile {
                path: temp_path("missing.wav"),
            },
            gain: 1.0,
            pan: 0.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: Vec::new(),
        };
        assert!(matches!(
            mix_tracks(&[missing], 1, fps30(), mono()),
            Err(AudioError::Io { .. })
        ));
        Ok(())
    }

    #[test]
    fn clip_range_beyond_total_frames_is_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let clip = AudioClip {
            range: [0, 5],
            source: AudioSource::Sine { freq_hz: 440.0 },
            gain: 1.0,
            pan: 0.0,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fx: Vec::new(),
        };
        assert!(matches!(
            mix_tracks(&[clip], 3, fps30(), mono()),
            Err(AudioError::InvalidClip { .. })
        ));
        Ok(())
    }

    #[test]
    fn deterministic_mix_is_byte_stable_across_runs() -> Result<(), Box<dyn std::error::Error>> {
        let clips = vec![
            AudioClip {
                range: [0, 10],
                source: AudioSource::Sine { freq_hz: 220.0 },
                gain: 0.4,
                pan: -0.3,
                fade_in_frames: 2,
                fade_out_frames: 2,
                fx: Vec::new(),
            },
            AudioClip {
                range: [2, 10],
                source: AudioSource::Noise { seed: 1234 },
                gain: 0.2,
                pan: 0.3,
                fade_in_frames: 1,
                fade_out_frames: 3,
                fx: Vec::new(),
            },
        ];
        let a = mix_tracks(&clips, 10, fps30(), stereo())?;
        let b = mix_tracks(&clips, 10, fps30(), stereo())?;
        let a_bits: Vec<u32> = a.iter().map(|s| s.to_bits()).collect();
        let b_bits: Vec<u32> = b.iter().map(|s| s.to_bits()).collect();
        assert_eq!(a_bits, b_bits);
        Ok(())
    }
}
