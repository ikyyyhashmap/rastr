//! Headless color scope diagnostics for deterministic grading verification.
//!
//! All statistics are computed from display-referred 8-bit RGB code values
//! (Rec.709 luma weights `0.2126 R + 0.7152 G + 0.0722 B`) in a fixed
//! row-major order so JSON output is byte-deterministic across runs.

use crate::BackendError;
use serde::Serialize;

/// Number of bins in each RGB / luma histogram.
pub const SCOPE_HISTOGRAM_BINS: usize = 256;
/// Maximum horizontal resolution of the waveform and RGB parade scopes.
pub const SCOPE_WAVEFORM_MAX_COLUMNS: usize = 64;
/// Edge size of the 2D vectorscope chroma grid.
pub const SCOPE_VECTORSCOPE_BINS: usize = 32;

/// Min / max / average statistics for a single channel.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChannelStats {
    /// Minimum code value observed.
    pub min: u8,
    /// Maximum code value observed.
    pub max: u8,
    /// Mean code value observed.
    pub avg: f64,
}

/// Per-column luma waveform summary.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Waveform {
    /// Number of horizontal buckets.
    pub columns: u32,
    /// Minimum luma code value in each bucket.
    pub luma_min: Vec<u8>,
    /// Maximum luma code value in each bucket.
    pub luma_max: Vec<u8>,
    /// Mean luma code value in each bucket.
    pub luma_avg: Vec<f64>,
}

/// Per-column RGB parade summary.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RgbParade {
    /// Number of horizontal buckets.
    pub columns: u32,
    /// Per-bucket minimum red code value.
    pub r_min: Vec<u8>,
    /// Per-bucket maximum red code value.
    pub r_max: Vec<u8>,
    /// Per-bucket mean red code value.
    pub r_avg: Vec<f64>,
    /// Per-bucket minimum green code value.
    pub g_min: Vec<u8>,
    /// Per-bucket maximum green code value.
    pub g_max: Vec<u8>,
    /// Per-bucket mean green code value.
    pub g_avg: Vec<f64>,
    /// Per-bucket minimum blue code value.
    pub b_min: Vec<u8>,
    /// Per-bucket maximum blue code value.
    pub b_max: Vec<u8>,
    /// Per-bucket mean blue code value.
    pub b_avg: Vec<f64>,
}

/// 256-bin R/G/B and luma histograms.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Histogram {
    /// Luma histogram (`256` bins).
    pub luma: Vec<u64>,
    /// Red histogram (`256` bins).
    pub r: Vec<u64>,
    /// Green histogram (`256` bins).
    pub g: Vec<u64>,
    /// Blue histogram (`256` bins).
    pub b: Vec<u64>,
}

/// 2D vectorscope chroma histogram in `(Cb, Cr)` space.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Vectorscope {
    /// Edge size of the square `bins x bins` grid.
    pub bins: u32,
    /// Row-major chroma bin counts (`counts[cr_bin * bins + cb_bin]`).
    pub counts: Vec<u64>,
}

/// Complete JSON-serializable color scope report for one frame.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ColorScopes {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Total number of pixels analyzed.
    pub pixel_count: u64,
    /// Min / max / average Rec.709 luma code value.
    pub luma: ChannelStats,
    /// Per-channel min / max / average code values `[r, g, b]`.
    pub rgb: [ChannelStats; 3],
    /// 256-bin histograms.
    pub histogram: Histogram,
    /// Per-column luma waveform summary.
    pub waveform: Waveform,
    /// Per-column RGB parade summary.
    pub rgb_parade: RgbParade,
    /// 2D chroma histogram.
    pub vectorscope: Vectorscope,
}

impl ColorScopes {
    /// Serializes the report as deterministic pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, BackendError> {
        serde_json::to_string_pretty(self)
            .map_err(|error| BackendError::Scopes(format!("failed to serialize scopes: {error}")))
    }

    /// Serializes the report as deterministic compact single-line JSON.
    pub fn to_json_compact(&self) -> Result<String, BackendError> {
        serde_json::to_string(self)
            .map_err(|error| BackendError::Scopes(format!("failed to serialize scopes: {error}")))
    }
}

/// Computes color scopes from a packed RGBA8 buffer (`width * height * 4`).
pub fn compute_scopes_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<ColorScopes, BackendError> {
    let expected = buffer_len(width, height, 4)?;
    if rgba.len() != expected {
        return Err(BackendError::Scopes(format!(
            "RGBA buffer length {} does not match {width}x{height}x4 = {expected}",
            rgba.len()
        )));
    }
    compute_with_rgb_iter(
        width,
        height,
        rgba.chunks_exact(4)
            .map(|pixel| [pixel[0], pixel[1], pixel[2]]),
    )
}

/// Computes color scopes from a packed RGB8 buffer (`width * height * 3`).
pub fn compute_scopes_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
) -> Result<ColorScopes, BackendError> {
    let expected = buffer_len(width, height, 3)?;
    if rgb.len() != expected {
        return Err(BackendError::Scopes(format!(
            "RGB buffer length {} does not match {width}x{height}x3 = {expected}",
            rgb.len()
        )));
    }
    compute_with_rgb_iter(
        width,
        height,
        rgb.chunks_exact(3)
            .map(|pixel| [pixel[0], pixel[1], pixel[2]]),
    )
}

fn buffer_len(width: u32, height: u32, channels: usize) -> Result<usize, BackendError> {
    if width == 0 || height == 0 {
        return Err(BackendError::Scopes(format!(
            "invalid scope dimensions {width}x{height}: dimensions must be non-zero"
        )));
    }
    usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| {
            BackendError::Scopes(format!("scope buffer size overflow for {width}x{height}"))
        })
}

fn compute_with_rgb_iter<I>(width: u32, height: u32, pixels: I) -> Result<ColorScopes, BackendError>
where
    I: Iterator<Item = [u8; 3]>,
{
    let width_usize = usize::try_from(width)
        .map_err(|_| BackendError::Scopes("scope width does not fit usize".to_string()))?;
    let columns = width_usize.clamp(1, SCOPE_WAVEFORM_MAX_COLUMNS);
    let bins = SCOPE_VECTORSCOPE_BINS;

    let mut hist_luma = vec![0_u64; SCOPE_HISTOGRAM_BINS];
    let mut hist_r = vec![0_u64; SCOPE_HISTOGRAM_BINS];
    let mut hist_g = vec![0_u64; SCOPE_HISTOGRAM_BINS];
    let mut hist_b = vec![0_u64; SCOPE_HISTOGRAM_BINS];
    let mut count_col = vec![0_u64; columns];
    let mut sum_col = vec![0.0_f64; columns];
    let mut luma_min_col = vec![u8::MAX; columns];
    let mut luma_max_col = vec![0_u8; columns];
    let mut channel_min_col = [[u8::MAX; 3]; SCOPE_WAVEFORM_MAX_COLUMNS];
    let mut channel_max_col = [[0_u8; 3]; SCOPE_WAVEFORM_MAX_COLUMNS];
    let mut channel_sum_col = [[0.0_f64; 3]; SCOPE_WAVEFORM_MAX_COLUMNS];
    let mut vectorscope = vec![0_u64; bins * bins];

    let mut luma_min = u8::MAX;
    let mut luma_max = 0_u8;
    let mut luma_sum = 0.0_f64;
    let mut rgb_min = [u8::MAX; 3];
    let mut rgb_max = [0_u8; 3];
    let mut rgb_sum = [0.0_f64; 3];
    let mut pixel_count = 0_u64;

    for (index, pixel) in pixels.enumerate() {
        let x = index % width_usize;
        let column = (x * columns) / width_usize;
        let [r, g, b] = pixel;
        let r_f = f64::from(r);
        let g_f = f64::from(g);
        let b_f = f64::from(b);
        let luma_f = 0.2126 * r_f + 0.7152 * g_f + 0.0722 * b_f;
        let luma_code = (luma_f.round().clamp(0.0, 255.0)) as u8;

        hist_luma[usize::from(luma_code)] += 1;
        hist_r[usize::from(r)] += 1;
        hist_g[usize::from(g)] += 1;
        hist_b[usize::from(b)] += 1;

        luma_min = luma_min.min(luma_code);
        luma_max = luma_max.max(luma_code);
        luma_sum += luma_f;
        rgb_min[0] = rgb_min[0].min(r);
        rgb_min[1] = rgb_min[1].min(g);
        rgb_min[2] = rgb_min[2].min(b);
        rgb_max[0] = rgb_max[0].max(r);
        rgb_max[1] = rgb_max[1].max(g);
        rgb_max[2] = rgb_max[2].max(b);
        rgb_sum[0] += r_f;
        rgb_sum[1] += g_f;
        rgb_sum[2] += b_f;

        count_col[column] += 1;
        sum_col[column] += luma_f;
        luma_min_col[column] = luma_min_col[column].min(luma_code);
        luma_max_col[column] = luma_max_col[column].max(luma_code);
        channel_min_col[column][0] = channel_min_col[column][0].min(r);
        channel_min_col[column][1] = channel_min_col[column][1].min(g);
        channel_min_col[column][2] = channel_min_col[column][2].min(b);
        channel_max_col[column][0] = channel_max_col[column][0].max(r);
        channel_max_col[column][1] = channel_max_col[column][1].max(g);
        channel_max_col[column][2] = channel_max_col[column][2].max(b);
        channel_sum_col[column][0] += r_f;
        channel_sum_col[column][1] += g_f;
        channel_sum_col[column][2] += b_f;

        let cb = ((b_f - luma_f) / 1.8556).clamp(-0.5, 0.5);
        let cr = ((r_f - luma_f) / 1.5748).clamp(-0.5, 0.5);
        let u = (cb + 0.5).clamp(0.0, 1.0);
        let v = (cr + 0.5).clamp(0.0, 1.0);
        let bin_u = ((u * bins as f64).floor() as usize).min(bins - 1);
        let bin_v = ((v * bins as f64).floor() as usize).min(bins - 1);
        vectorscope[bin_v * bins + bin_u] += 1;

        pixel_count += 1;
    }

    let total = pixel_count.max(1) as f64;
    let mut luma_avg_col = Vec::with_capacity(columns);
    let mut parade_avg = [
        Vec::with_capacity(columns),
        Vec::with_capacity(columns),
        Vec::with_capacity(columns),
    ];
    for column in 0..columns {
        let count = count_col[column].max(1) as f64;
        luma_avg_col.push(sum_col[column] / count);
        for channel in 0..3 {
            parade_avg[channel].push(channel_sum_col[column][channel] / count);
        }
    }

    let luma_min_col = luma_min_col[..columns].to_vec();
    let luma_max_col = luma_max_col[..columns].to_vec();
    let mut parade = RgbParade {
        columns: columns as u32,
        r_min: Vec::with_capacity(columns),
        r_max: Vec::with_capacity(columns),
        r_avg: Vec::new(),
        g_min: Vec::with_capacity(columns),
        g_max: Vec::with_capacity(columns),
        g_avg: Vec::new(),
        b_min: Vec::with_capacity(columns),
        b_max: Vec::with_capacity(columns),
        b_avg: Vec::new(),
    };
    for column in 0..columns {
        parade.r_min.push(channel_min_col[column][0]);
        parade.r_max.push(channel_max_col[column][0]);
        parade.g_min.push(channel_min_col[column][1]);
        parade.g_max.push(channel_max_col[column][1]);
        parade.b_min.push(channel_min_col[column][2]);
        parade.b_max.push(channel_max_col[column][2]);
    }
    let [r_avg, g_avg, b_avg] = parade_avg;
    parade.r_avg = r_avg;
    parade.g_avg = g_avg;
    parade.b_avg = b_avg;

    Ok(ColorScopes {
        width,
        height,
        pixel_count,
        luma: ChannelStats {
            min: if pixel_count > 0 { luma_min } else { 0 },
            max: luma_max,
            avg: luma_sum / total,
        },
        rgb: [
            ChannelStats {
                min: if pixel_count > 0 { rgb_min[0] } else { 0 },
                max: rgb_max[0],
                avg: rgb_sum[0] / total,
            },
            ChannelStats {
                min: if pixel_count > 0 { rgb_min[1] } else { 0 },
                max: rgb_max[1],
                avg: rgb_sum[1] / total,
            },
            ChannelStats {
                min: if pixel_count > 0 { rgb_min[2] } else { 0 },
                max: rgb_max[2],
                avg: rgb_sum[2] / total,
            },
        ],
        histogram: Histogram {
            luma: hist_luma,
            r: hist_r,
            g: hist_g,
            b: hist_b,
        },
        waveform: Waveform {
            columns: columns as u32,
            luma_min: luma_min_col,
            luma_max: luma_max_col,
            luma_avg: luma_avg_col,
        },
        rgb_parade: parade,
        vectorscope: Vectorscope {
            bins: bins as u32,
            counts: vectorscope,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_known_two_pixel_image_are_exact() -> Result<(), BackendError> {
        // Pixels: black (0,0,0) and white (255,255,255).
        let rgb = [0_u8, 0, 0, 255, 255, 255];
        let scopes = compute_scopes_rgb(&rgb, 2, 1)?;
        assert_eq!(scopes.pixel_count, 2);
        assert_eq!(scopes.luma.min, 0);
        assert_eq!(scopes.luma.max, 255);
        assert!((scopes.luma.avg - 127.5).abs() < 1e-9);
        assert_eq!(scopes.histogram.luma[0], 1);
        assert_eq!(scopes.histogram.luma[255], 1);
        assert_eq!(scopes.histogram.r[0], 1);
        assert_eq!(scopes.histogram.r[255], 1);
        assert_eq!(scopes.waveform.columns, 2);
        assert_eq!(scopes.waveform.luma_min, vec![0, 255]);
        assert_eq!(scopes.waveform.luma_max, vec![0, 255]);
        assert_eq!(scopes.rgb_parade.r_min, vec![0, 255]);
        assert_eq!(scopes.rgb_parade.g_max, vec![0, 255]);
        assert_eq!(scopes.rgb_parade.b_avg, vec![0.0, 255.0]);
        assert_eq!(scopes.histogram.luma.iter().sum::<u64>(), 2);
        assert_eq!(scopes.vectorscope.counts.iter().sum::<u64>(), 2);
        let json = scopes.to_json()?;
        assert!(json.contains("\"luma\""));
        assert!(json.contains("\"histogram\""));
        assert!(json.contains("\"rgb_parade\""));
        Ok(())
    }

    #[test]
    fn scopes_reject_mismatched_buffers() {
        assert!(compute_scopes_rgb(&[0, 0, 0], 2, 1).is_err());
        assert!(compute_scopes_rgba(&[0, 0, 0, 255], 0, 1).is_err());
        assert!(compute_scopes_rgba(&[0, 0, 0], 1, 1).is_err());
    }
}
