//! Drift-free audio sample clock locked to rastr's rational integer frame
//! clock.
//!
//! All boundary math uses `u128` intermediates and truncating integer division
//! exactly as specified; frame `k`'s end sample is frame `k+1`'s start sample,
//! so per-frame lengths telescope to [`total_samples`] with zero cumulative
//! floating-point drift.

use crate::AudioError;

/// Output audio format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    /// Sample rate in Hz (default 48_000).
    pub sample_rate: u32,
    /// Number of interleaved channels (default 2).
    pub channels: u16,
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            channels: 2,
        }
    }
}

impl AudioFormat {
    /// Validates format invariants (`sample_rate > 0`, `channels > 0`).
    pub fn validate(self) -> Result<(), AudioError> {
        if self.sample_rate == 0 {
            return Err(AudioError::InvalidFormat {
                message: "sample_rate must be > 0".to_string(),
            });
        }
        if self.channels == 0 {
            return Err(AudioError::InvalidFormat {
                message: "channels must be > 0".to_string(),
            });
        }
        Ok(())
    }
}

/// Computes sample boundary index at an integer frame boundary using exact
/// truncating integer math (`u128` intermediates).
pub(crate) fn sample_boundary(
    frame_index: u64,
    fps_num: u64,
    fps_den: u64,
    sample_rate: u64,
) -> Result<u64, AudioError> {
    if fps_num == 0 {
        return Err(AudioError::Clock {
            message: "fps numerator must be non-zero".to_string(),
        });
    }
    let extensive = u128::from(frame_index)
        .checked_mul(u128::from(fps_den))
        .and_then(|value| value.checked_mul(u128::from(sample_rate)))
        .ok_or_else(|| AudioError::Clock {
            message: format!(
                "sample boundary overflow for frame {frame_index}, fps {fps_num}/{fps_den}, rate {sample_rate}"
            ),
        })?;
    let quotient = extensive / u128::from(fps_num);
    u64::try_from(quotient).map_err(|_| AudioError::Clock {
        message: format!("sample boundary exceeds u64 range: {quotient}"),
    })
}

/// Computes the half-open sample index range `[start, end)` for integer
/// `frame_index` at rational FPS `fps_num / fps_den`.
///
/// Both endpoints use the exact integer formula:
/// - `start = (frame_index * fps_den * sample_rate) / fps_num`
/// - `end   = ((frame_index + 1) * fps_den * sample_rate) / fps_num`
///
/// Returns `(start, end)`. Panics on invalid/overflowing clock inputs; prefer
/// [`try_frame_sample_range`] when inputs are untrusted.
#[must_use]
pub fn frame_sample_range(
    frame_index: u64,
    fps_num: u64,
    fps_den: u64,
    sample_rate: u64,
) -> (u64, u64) {
    match try_frame_sample_range(frame_index, fps_num, fps_den, sample_rate) {
        Ok(range) => range,
        Err(error) => panic!("frame_sample_range: {error}"),
    }
}

/// Fallible variant of [`frame_sample_range`].
pub fn try_frame_sample_range(
    frame_index: u64,
    fps_num: u64,
    fps_den: u64,
    sample_rate: u64,
) -> Result<(u64, u64), AudioError> {
    let start = sample_boundary(frame_index, fps_num, fps_den, sample_rate)?;
    let next_frame = frame_index
        .checked_add(1)
        .ok_or_else(|| AudioError::Clock {
            message: "frame_index + 1 overflows u64".to_string(),
        })?;
    let end = sample_boundary(next_frame, fps_num, fps_den, sample_rate)?;
    Ok((start, end))
}

/// Total sample count for `frame_count` frames at the given rational FPS and
/// sample rate, using the same exact boundary formula as
/// [`frame_sample_range`].
///
/// Returns `0` when `frame_count == 0`. Panics on invalid/overflowing clock
/// inputs; prefer [`try_total_samples`] when inputs are untrusted.
#[must_use]
pub fn total_samples(frame_count: u64, fps_num: u64, fps_den: u64, sample_rate: u64) -> u64 {
    match try_total_samples(frame_count, fps_num, fps_den, sample_rate) {
        Ok(total) => total,
        Err(error) => panic!("total_samples: {error}"),
    }
}

/// Fallible variant of [`total_samples`].
pub fn try_total_samples(
    frame_count: u64,
    fps_num: u64,
    fps_den: u64,
    sample_rate: u64,
) -> Result<u64, AudioError> {
    sample_boundary(frame_count, fps_num, fps_den, sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_sample_ranges_for_integer_frame_rates() {
        // 30/1 @ 48000 => 1600 samples/frame.
        assert_eq!(frame_sample_range(0, 30, 1, 48_000), (0, 1600));
        assert_eq!(frame_sample_range(1, 30, 1, 48_000), (1600, 3200));
        assert_eq!(frame_sample_range(89, 30, 1, 48_000), (142_400, 144_000));
        assert_eq!(total_samples(90, 30, 1, 48_000), 144_000);

        // 60/1 @ 48000 => 800 samples/frame.
        assert_eq!(frame_sample_range(0, 60, 1, 48_000), (0, 800));
        assert_eq!(frame_sample_range(7, 60, 1, 48_000), (5600, 6400));
        assert_eq!(total_samples(2, 60, 1, 48_000), 1600);
    }

    #[test]
    fn adjacent_frame_boundaries_meet_exactly() {
        for frame in 0..500_u64 {
            let (_, end) = frame_sample_range(frame, 30_000, 1001, 48_000);
            let (next_start, _) = frame_sample_range(frame + 1, 30_000, 1001, 48_000);
            assert_eq!(end, next_start, "gap/overlap at frame {frame}");
        }
    }

    #[test]
    fn zero_cumulative_drift_over_ten_thousand_frames() {
        let fps_num = 30_000_u64;
        let fps_den = 1001_u64;
        let rate = 48_000_u64;
        let frames = 10_000_u64;

        let mut summed = 0_u64;
        for frame in 0..frames {
            let (start, end) = frame_sample_range(frame, fps_num, fps_den, rate);
            assert!(end >= start);
            summed += end - start;
        }
        let total = total_samples(frames, fps_num, fps_den, rate);
        assert_eq!(summed, total);
        // Exact expected value: floor(10000 * 1001 * 48000 / 30000).
        assert_eq!(total, 16_016_000);
        assert_eq!(total_samples(frames, fps_num, fps_den, rate), total);
    }

    #[test]
    fn zero_frames_is_zero_samples() {
        assert_eq!(total_samples(0, 30, 1, 48_000), 0);
        assert_eq!(total_samples(0, 30_000, 1001, 48_000), 0);
    }

    #[test]
    fn fallible_clock_rejects_bad_inputs() {
        assert!(matches!(
            try_frame_sample_range(0, 0, 1, 48_000),
            Err(AudioError::Clock { .. })
        ));
        assert!(matches!(
            try_frame_sample_range(u64::MAX, 1, u64::MAX, 48_000),
            Err(AudioError::Clock { .. })
        ));
    }
}
