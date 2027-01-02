//! Deterministic AOV (arbitrary output variable) pass descriptions and
//! visualization helpers shared by the CPU golden and optional `wgpu`
//! executors.
//!
//! The executors render AOV buffers as linear `f32` RGBA planes
//! (`width * height * 4` values, row-major). Written pixels carry `alpha = 1`
//! in depth/normal/albedo/emission passes and plain RG flags for velocity;
//! untouched background pixels are all zero. [`visualize_aov`] applies the
//! canonical deterministic display mapping used for exported PPM files.

use std::collections::BTreeMap;

/// Requested render-pass breakdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AovPassV2 {
    /// Linear camera-space depth (`R` channel, near = bright).
    Depth,
    /// World-space shading normal (`RGB` in `[-1, 1]`).
    Normal,
    /// Linear material albedo (`RGB`).
    Albedo,
    /// Linear emissive radiance (`RGB`).
    Emission,
    /// Per-pixel screen-space velocity in pixels per frame (`RG`).
    Velocity,
}

impl AovPassV2 {
    /// Canonical lowercase token used on the command line and in output paths.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::Depth => "depth",
            Self::Normal => "normal",
            Self::Albedo => "albedo",
            Self::Emission => "emission",
            Self::Velocity => "velocity",
        }
    }

    /// Parses a canonical lowercase token.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "depth" => Some(Self::Depth),
            "normal" => Some(Self::Normal),
            "albedo" => Some(Self::Albedo),
            "emission" => Some(Self::Emission),
            "velocity" => Some(Self::Velocity),
            _ => None,
        }
    }

    /// Every supported AOV pass in canonical order.
    #[must_use]
    pub fn all() -> [Self; 5] {
        [
            Self::Depth,
            Self::Normal,
            Self::Albedo,
            Self::Emission,
            Self::Velocity,
        ]
    }
}

/// Linear AOV buffers produced by one frame execution.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AovBuffersV2 {
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
    /// Per-pass linear RGBA `f32` planes (`width * height * 4` values).
    pub passes: BTreeMap<AovPassV2, Vec<f32>>,
}

impl AovBuffersV2 {
    /// Creates an empty buffer set for a frame size.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            passes: BTreeMap::new(),
        }
    }

    /// Returns the linear RGBA plane for `pass`, if it was requested.
    #[must_use]
    pub fn get(&self, pass: AovPassV2) -> Option<&[f32]> {
        self.passes.get(&pass).map(Vec::as_slice)
    }
}

fn linear_to_srgb_u8(value: f64) -> u8 {
    let clamped = value.clamp(0.0, 1.0);
    let srgb = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Converts one linear RGBA AOV plane into a deterministic packed RGB8
/// visualization image (`width * height * 3` bytes, row-major).
///
/// Mapping:
/// - `depth`: written pixels normalized between the frame's minimum and
///   maximum linear view depth, inverted so nearer surfaces are brighter;
/// - `normal`: `n * 0.5 + 0.5`;
/// - `albedo`: linear RGB encoded to display sRGB;
/// - `emission`: linear RGB mapped through `c / (1 + c)` then sRGB so HDR
///   emitters remain readable without clipping;
/// - `velocity`: `(0.5 + vx / 32, 0.5 + vy / 32, 0.5)` clamped, so zero
///   velocity maps to mid gray.
///
/// Returns an empty vector when the plane length does not match the frame.
#[must_use]
pub fn visualize_aov(pass: AovPassV2, width: u32, height: u32, data: &[f32]) -> Vec<u8> {
    let pixels = (width as usize).saturating_mul(height as usize);
    if data.len() != pixels.saturating_mul(4) {
        return Vec::new();
    }
    let mut out = vec![0_u8; pixels * 3];
    let (min_depth, max_depth) = if pass == AovPassV2::Depth {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for pixel in data.chunks_exact(4) {
            if pixel[3] > 0.5 && pixel[0].is_finite() && pixel[0] > 0.0 {
                min = min.min(f64::from(pixel[0]));
                max = max.max(f64::from(pixel[0]));
            }
        }
        (min, max)
    } else {
        (0.0, 0.0)
    };
    for (index, pixel) in data.chunks_exact(4).enumerate() {
        let written = pixel[3] > 0.5 || matches!(pass, AovPassV2::Velocity) && pixel[3] != 0.0;
        let rgb = match pass {
            AovPassV2::Depth => {
                if pixel[3] <= 0.5 || !pixel[0].is_finite() || pixel[0] <= 0.0 {
                    (0, 0, 0)
                } else if max_depth > min_depth {
                    let value = (max_depth - f64::from(pixel[0])) / (max_depth - min_depth);
                    let byte = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
                    (byte, byte, byte)
                } else {
                    (255, 255, 255)
                }
            }
            AovPassV2::Normal => {
                if !written {
                    (0, 0, 0)
                } else {
                    (
                        (f64::from(pixel[0]) * 0.5 + 0.5).clamp(0.0, 1.0),
                        (f64::from(pixel[1]) * 0.5 + 0.5).clamp(0.0, 1.0),
                        (f64::from(pixel[2]) * 0.5 + 0.5).clamp(0.0, 1.0),
                    )
                        .into_bytes()
                }
            }
            AovPassV2::Albedo => {
                if !written {
                    (0, 0, 0)
                } else {
                    (
                        linear_to_srgb_u8(f64::from(pixel[0])),
                        linear_to_srgb_u8(f64::from(pixel[1])),
                        linear_to_srgb_u8(f64::from(pixel[2])),
                    )
                }
            }
            AovPassV2::Emission => {
                if !written {
                    (0, 0, 0)
                } else {
                    let map = |value: f32| {
                        let v = f64::from(value).max(0.0);
                        linear_to_srgb_u8(v / (1.0 + v))
                    };
                    (map(pixel[0]), map(pixel[1]), map(pixel[2]))
                }
            }
            AovPassV2::Velocity => {
                if !written {
                    (0, 0, 0)
                } else {
                    (
                        ((0.5 + f64::from(pixel[0]) / 32.0).clamp(0.0, 1.0) * 255.0).round() as u8,
                        ((0.5 + f64::from(pixel[1]) / 32.0).clamp(0.0, 1.0) * 255.0).round() as u8,
                        128,
                    )
                }
            }
        };
        out[index * 3] = rgb.0;
        out[index * 3 + 1] = rgb.1;
        out[index * 3 + 2] = rgb.2;
    }
    out
}

trait RgbTupleBytes {
    fn into_bytes(self) -> (u8, u8, u8);
}

impl RgbTupleBytes for (f64, f64, f64) {
    fn into_bytes(self) -> (u8, u8, u8) {
        (
            (self.0.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.1.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.2.clamp(0.0, 1.0) * 255.0).round() as u8,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_round_trip() {
        for pass in AovPassV2::all() {
            assert_eq!(AovPassV2::parse_token(pass.token()), Some(pass));
        }
        assert_eq!(AovPassV2::parse_token("beauty"), None);
    }

    #[test]
    fn visualization_maps_non_trivial_values() {
        let mut depth = vec![0.0_f32; 2 * 4];
        depth[0] = 2.0;
        depth[3] = 1.0;
        depth[4] = 8.0;
        depth[7] = 1.0;
        let depth_img = visualize_aov(AovPassV2::Depth, 2, 1, &depth);
        assert!(depth_img[0] > depth_img[3], "near surface must be brighter");

        let mut normal = vec![0.0_f32; 2 * 4];
        normal[0] = 1.0;
        normal[3] = 1.0;
        normal[4] = -1.0;
        normal[7] = 1.0;
        let normal_img = visualize_aov(AovPassV2::Normal, 2, 1, &normal);
        assert_eq!(normal_img[0], 255);
        assert_eq!(normal_img[3], 0);

        let mut emission = vec![0.0_f32; 2 * 4];
        emission[0] = 4.0;
        emission[3] = 1.0;
        let emission_img = visualize_aov(AovPassV2::Emission, 2, 1, &emission);
        assert!(emission_img[0] > 150);

        let mut velocity = vec![0.0_f32; 2 * 4];
        velocity[0] = 8.0;
        velocity[1] = -8.0;
        velocity[3] = 1.0;
        let velocity_img = visualize_aov(AovPassV2::Velocity, 2, 1, &velocity);
        assert!(velocity_img[0] > 128);
        assert!(velocity_img[1] < 128);
    }
}
