//! Minimal zero-dependency RIFF/WAVE encoder and parser.
//!
//! - Encoder: canonical 44-byte header + PCM16 little-endian data.
//! - Parser: accepts PCM16 (format tag 1) and IEEE float32 (format tag 3),
//!   rejects everything else explicitly.

use crate::AudioError;
use crate::clock::AudioFormat;
use std::fs;
use std::path::Path;

/// Decoded WAV file: validated format plus interleaved `f32` samples in
/// `[-1.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedWav {
    /// File format (sample rate and channel count).
    pub format: AudioFormat,
    /// Interleaved normalized samples.
    pub samples: Vec<f32>,
}

/// Converts a clamped `f32` in `[-1.0, 1.0]` to a little-endian `i16` sample.
///
/// Uses symmetric scaling by `32767.0` with round-to-nearest, so `1.0 ->
/// 32767`, `-1.0 -> -32767`, `0.0 -> 0`.
#[must_use]
pub fn f32_to_i16(sample: f32) -> i16 {
    let clamped = if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let scaled = (f64::from(clamped) * 32_767.0).round();
    scaled.clamp(-32_768.0, 32_767.0) as i16
}

/// Encodes interleaved `f32` samples as canonical PCM16 RIFF/WAVE bytes.
///
/// The sample count must be an exact multiple of `format.channels`. Samples
/// outside `[-1.0, 1.0]` are clamped; non-finite samples become `0`.
pub fn encode_wav_pcm16(samples: &[f32], format: AudioFormat) -> Result<Vec<u8>, AudioError> {
    format.validate()?;
    let channels = format.channels;
    if samples.len() % usize::from(channels) != 0 {
        return Err(AudioError::BufferLength {
            actual: samples.len(),
            message: format!(
                "sample count must be a multiple of channel count {channels} for interleaved PCM"
            ),
        });
    }
    let data_len_u64 =
        (samples.len() as u64)
            .checked_mul(2)
            .ok_or_else(|| AudioError::BufferLength {
                actual: samples.len(),
                message: "PCM16 data length overflows u64".to_string(),
            })?;
    let riff_size = 36_u64
        .checked_add(data_len_u64)
        .ok_or_else(|| AudioError::BufferLength {
            actual: samples.len(),
            message: "RIFF chunk size overflows u32".to_string(),
        })?;
    if riff_size > u64::from(u32::MAX) {
        return Err(AudioError::BufferLength {
            actual: samples.len(),
            message: "WAV file exceeds 4 GiB RIFF limit".to_string(),
        });
    }
    let block_align = channels
        .checked_mul(2)
        .ok_or_else(|| AudioError::InvalidFormat {
            message: "channels * 2 overflows u16".to_string(),
        })?;
    let byte_rate = u64::from(format.sample_rate)
        .checked_mul(u64::from(block_align))
        .ok_or_else(|| AudioError::InvalidFormat {
            message: "byte rate overflows u32".to_string(),
        })?;
    if byte_rate > u64::from(u32::MAX) {
        return Err(AudioError::InvalidFormat {
            message: "byte rate exceeds u32 range".to_string(),
        });
    }

    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_size as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&format.sample_rate.to_le_bytes());
    out.extend_from_slice(&(byte_rate as u32).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len_u64 as u32).to_le_bytes());
    for &sample in samples {
        out.extend_from_slice(&f32_to_i16(sample).to_le_bytes());
    }
    Ok(out)
}

/// Parses RIFF/WAVE bytes containing PCM16 or IEEE float32 audio.
pub fn decode_wav(bytes: &[u8]) -> Result<DecodedWav, AudioError> {
    if bytes.len() < 12 {
        return Err(AudioError::MalformedWav {
            message: format!("file too short for RIFF header ({} bytes)", bytes.len()),
        });
    }
    if &bytes[0..4] != b"RIFF" {
        return Err(AudioError::MalformedWav {
            message: "missing `RIFF` magic".to_string(),
        });
    }
    if &bytes[8..12] != b"WAVE" {
        return Err(AudioError::MalformedWav {
            message: "missing `WAVE` form type".to_string(),
        });
    }

    let mut offset = 12_usize;
    let mut fmt_info: Option<(u16, u16, u32, u16)> = None; // (format, channels, rate, bits)
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let body_start = offset + 8;
        let body_end =
            body_start
                .checked_add(chunk_size)
                .ok_or_else(|| AudioError::MalformedWav {
                    message: "chunk size overflows offset".to_string(),
                })?;
        if body_end > bytes.len() {
            return Err(AudioError::MalformedWav {
                message: format!(
                    "chunk `{}` declares {chunk_size} bytes but only {} remain",
                    String::from_utf8_lossy(chunk_id),
                    bytes.len() - body_start
                ),
            });
        }
        let body = &bytes[body_start..body_end];
        match chunk_id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err(AudioError::MalformedWav {
                        message: format!("`fmt ` chunk too short ({} bytes)", body.len()),
                    });
                }
                let format_tag = u16::from_le_bytes([body[0], body[1]]);
                let channels = u16::from_le_bytes([body[2], body[3]]);
                let sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                let block_align = u16::from_le_bytes([body[12], body[13]]);
                let bits = u16::from_le_bytes([body[14], body[15]]);
                if channels == 0 {
                    return Err(AudioError::MalformedWav {
                        message: "`fmt ` chunk declares 0 channels".to_string(),
                    });
                }
                if sample_rate == 0 {
                    return Err(AudioError::MalformedWav {
                        message: "`fmt ` chunk declares sample rate 0".to_string(),
                    });
                }
                let expected_align =
                    channels
                        .checked_mul(bits / 8)
                        .ok_or_else(|| AudioError::MalformedWav {
                            message: "block alignment overflows u16".to_string(),
                        })?;
                if block_align != expected_align && block_align != 0 {
                    return Err(AudioError::MalformedWav {
                        message: format!(
                            "block_align {block_align} does not match channels*bits/8 = {expected_align}"
                        ),
                    });
                }
                fmt_info = Some((format_tag, channels, sample_rate, bits));
            }
            b"data" => data_slice = Some(body),
            _ => {
                // Skip unknown metadata chunks (e.g. LIST) deterministically.
            }
        }
        offset = body_end + (chunk_size & 1);
    }

    let (format_tag, channels, sample_rate, bits) =
        fmt_info.ok_or_else(|| AudioError::MalformedWav {
            message: "missing `fmt ` chunk".to_string(),
        })?;
    let data = data_slice.ok_or_else(|| AudioError::MalformedWav {
        message: "missing `data` chunk".to_string(),
    })?;
    let format = AudioFormat {
        sample_rate,
        channels,
    };
    format.validate()?;

    match (format_tag, bits) {
        (1, 16) => decode_pcm16(data, format),
        (3, 32) => decode_f32(data, format),
        (tag, bits) => Err(AudioError::UnsupportedWavFormat {
            message: format!(
                "format tag {tag} with {bits} bits per sample; only PCM16 (tag 1, 16-bit) and IEEE F32 (tag 3, 32-bit) are supported"
            ),
        }),
    }
}

/// Reads and decodes a WAV file from disk.
pub fn read_wav_file(path: &Path) -> Result<DecodedWav, AudioError> {
    let bytes = fs::read(path).map_err(|source| AudioError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    decode_wav(&bytes)
}

fn decode_pcm16(data: &[u8], format: AudioFormat) -> Result<DecodedWav, AudioError> {
    let channels = usize::from(format.channels);
    if data.len() % (2 * channels) != 0 {
        return Err(AudioError::MalformedWav {
            message: format!(
                "PCM16 data length {} is not a multiple of frame size {}",
                data.len(),
                2 * channels
            ),
        });
    }
    let mut samples = Vec::with_capacity(data.len() / 2);
    for pair in data.chunks_exact(2) {
        let value = i16::from_le_bytes([pair[0], pair[1]]);
        samples.push(f32::from(value) / 32_768.0);
    }
    Ok(DecodedWav { format, samples })
}

fn decode_f32(data: &[u8], format: AudioFormat) -> Result<DecodedWav, AudioError> {
    let channels = usize::from(format.channels);
    if data.len() % (4 * channels) != 0 {
        return Err(AudioError::MalformedWav {
            message: format!(
                "F32 data length {} is not a multiple of frame size {}",
                data.len(),
                4 * channels
            ),
        });
    }
    let mut samples = Vec::with_capacity(data.len() / 4);
    for quad in data.chunks_exact(4) {
        let value = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
        if !value.is_finite() {
            return Err(AudioError::MalformedWav {
                message: format!("non-finite float sample {value}"),
            });
        }
        samples.push(value);
    }
    Ok(DecodedWav { format, samples })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_and_length_are_canonical() -> Result<(), AudioError> {
        let samples = vec![0.0_f32, 0.5, -0.5, 1.0];
        let format = AudioFormat {
            sample_rate: 48_000,
            channels: 2,
        };
        let bytes = encode_wav_pcm16(&samples, format)?;
        assert_eq!(bytes.len(), 44 + samples.len() * 2);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");
        assert_eq!(&bytes[36..40], b"data");
        let riff_size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        assert_eq!(riff_size as usize, bytes.len() - 8);
        let data_size = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
        assert_eq!(data_size as usize, samples.len() * 2);
        let channels = u16::from_le_bytes([bytes[22], bytes[23]]);
        let rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        assert_eq!(channels, 2);
        assert_eq!(rate, 48_000);
        Ok(())
    }

    #[test]
    fn pcm16_encodes_known_samples_and_round_trips() -> Result<(), AudioError> {
        let samples = vec![0.0_f32, 0.5, -0.5, 1.0, -1.0, 0.25];
        let format = AudioFormat {
            sample_rate: 48_000,
            channels: 1,
        };
        let bytes = encode_wav_pcm16(&samples, format)?;
        // Spot check first encoded sample and clamping.
        let i16_at = |index: usize| -> i16 {
            let start = 44 + index * 2;
            i16::from_le_bytes([bytes[start], bytes[start + 1]])
        };
        assert_eq!(i16_at(0), 0);
        assert_eq!(i16_at(1), 16_384); // 0.5 * 32768 (round of 0.5*32767 = 16384)
        assert_eq!(i16_at(3), 32_767);
        assert_eq!(i16_at(4), -32_767);

        let decoded = decode_wav(&bytes)?;
        assert_eq!(decoded.format, format);
        assert_eq!(decoded.samples.len(), samples.len());
        // Decoded values are within one quantization step of input.
        for (input, output) in samples.iter().zip(decoded.samples.iter()) {
            assert!(
                (*input - *output).abs() <= 2.0 / 32_768.0,
                "{input} vs {output}"
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_bad_channel_multiple() {
        let format = AudioFormat {
            sample_rate: 48_000,
            channels: 2,
        };
        assert!(matches!(
            encode_wav_pcm16(&[0.0, 0.0, 0.0], format),
            Err(AudioError::BufferLength { .. })
        ));
    }

    #[test]
    fn decode_rejects_bad_magic_and_unsupported_formats() -> Result<(), AudioError> {
        let good = encode_wav_pcm16(
            &[0.0; 4],
            AudioFormat {
                sample_rate: 48_000,
                channels: 2,
            },
        )?;
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            decode_wav(&bad_magic),
            Err(AudioError::MalformedWav { .. })
        ));
        // 8-bit PCM must be rejected explicitly.
        let mut eight_bit = good.clone();
        eight_bit[34] = 8; // bits per sample
        eight_bit[35] = 0;
        eight_bit[32] = 2; // block align = 2 channels * 1 byte
        eight_bit[33] = 0;
        assert!(matches!(
            decode_wav(&eight_bit),
            Err(AudioError::UnsupportedWavFormat { .. })
        ));
        Ok(())
    }

    #[test]
    fn decode_f32_round_trips_through_handcrafted_chunk() -> Result<(), AudioError> {
        // Build a minimal F32 WAV by hand.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&3_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&48_000_u32.to_le_bytes());
        bytes.extend_from_slice(&(48_000_u32 * 4).to_le_bytes());
        bytes.extend_from_slice(&4_u16.to_le_bytes());
        bytes.extend_from_slice(&32_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        bytes.extend_from_slice(&0.25_f32.to_le_bytes());
        bytes.extend_from_slice(&(-0.75_f32).to_le_bytes());
        let decoded = decode_wav(&bytes)?;
        assert_eq!(decoded.format.channels, 1);
        assert_eq!(decoded.format.sample_rate, 48_000);
        assert_eq!(decoded.samples.len(), 2);
        assert!((decoded.samples[0] - 0.25).abs() < 1e-6);
        assert!((decoded.samples[1] + 0.75).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn non_finite_f32_samples_are_rejected() {
        assert_eq!(f32_to_i16(f32::NAN), 0);
    }
}
