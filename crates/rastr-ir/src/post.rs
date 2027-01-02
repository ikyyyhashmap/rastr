//! Pure, deterministic post-processing and physical-camera optics math for
//! IR v0.2.
//!
//! These functions are shared by the CPU golden executor and mirrored by the
//! optional `wgpu` executor. All transcendental math routes through
//! fixed-iteration IEEE-754 helpers so results are deterministic across
//! machines.

use crate::Rational;
use crate::color::{HslQualifier, hsl_qualifier_key};
use crate::lut::{LutInterpolation, sample_curve_table};
use crate::v2::{CurveLutV2, HueCurveLutV2, Lut3DV2, PostOpV2, ToneMapMode};

/// Maximum accepted magnitude for the Brown-Conrady radial coefficients
/// `k1` and `k2`.
pub const MAX_LENS_DISTORTION_COEFFICIENT: f64 = 1.0;
/// Maximum accepted noise frequency for [`PostOpV2::TurbulentDisplace`].
pub const MAX_TURBULENT_DISPLACE_FREQUENCY: f64 = 1024.0;
/// Maximum accepted FBM octave count for [`PostOpV2::TurbulentDisplace`].
pub const MAX_TURBULENT_DISPLACE_OCTAVES: u32 = 8;

const PI: f64 = std::f64::consts::PI;
const HALF_PI: f64 = PI / 2.0;
const QUARTER_PI: f64 = PI / 4.0;
const LN2: f64 = std::f64::consts::LN_2;
const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
const AF_CENTER_WINDOW_DIVISOR: usize = 5;

fn deg_to_rad(degrees: f64) -> f64 {
    degrees * (PI / 180.0)
}

fn reduce_rad(mut x: f64) -> f64 {
    let two_pi = PI * 2.0;
    x %= two_pi;
    if x > PI {
        x -= two_pi;
    } else if x < -PI {
        x += two_pi;
    }
    x
}

fn taylor_sin(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..=9_u32 {
        let denom = f64::from((2 * n) * (2 * n + 1));
        term = -term * x2 / denom;
        sum += term;
    }
    sum
}

fn taylor_cos(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=10_u32 {
        let denom = f64::from((2 * n - 1) * (2 * n));
        term = -term * x2 / denom;
        sum += term;
    }
    sum
}

/// Deterministic `(sin(x), cos(x))` for radians.
#[must_use]
pub fn sin_cos_rad(radians: f64) -> (f64, f64) {
    let reduced = reduce_rad(radians);
    let quadrant_f = (reduced / HALF_PI).round();
    let quadrant = (quadrant_f.rem_euclid(4.0)) as i32;
    let r = reduced - quadrant_f * HALF_PI;
    let (sin_r, cos_r) = if r.abs() <= QUARTER_PI {
        (taylor_sin(r), taylor_cos(r))
    } else {
        let (s, c) = sin_cos_rad(r - r.signum() * HALF_PI);
        if r > 0.0 { (c, -s) } else { (-c, s) }
    };
    match quadrant {
        0 => (sin_r, cos_r),
        1 => (cos_r, -sin_r),
        2 => (-sin_r, -cos_r),
        _ => (-cos_r, sin_r),
    }
}

/// Deterministic `(sin(deg), cos(deg))` for degrees.
#[must_use]
pub fn sin_cos_deg(degrees: f64) -> (f64, f64) {
    sin_cos_rad(deg_to_rad(degrees))
}

/// Deterministic `e^x` via range reduction and a fixed Taylor series.
#[must_use]
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 700.0 {
        return f64::INFINITY;
    }
    if x < -745.0 {
        return 0.0;
    }
    let k = (x / LN2).round();
    let r = x - k * LN2;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=18_u32 {
        term *= r / f64::from(n);
        sum += term;
    }
    let exponent = k as i32;
    let mut scale = 1.0;
    if exponent >= 0 {
        for _ in 0..exponent {
            scale *= 2.0;
        }
    } else {
        for _ in 0..(-exponent) {
            scale *= 0.5;
        }
    }
    sum * scale
}

/// Deterministic natural logarithm for positive `x`.
#[must_use]
pub fn ln_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return f64::NAN;
    }
    let mut mantissa = x;
    let mut exponent = 0_i32;
    while mantissa >= 2.0 {
        mantissa *= 0.5;
        exponent += 1;
    }
    while mantissa < 1.0 {
        mantissa *= 2.0;
        exponent -= 1;
    }
    let y = (mantissa - 1.0) / (mantissa + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = y;
    for n in 1..=12_u32 {
        term *= y2;
        sum += term / f64::from(2 * n + 1);
    }
    let ln_m = 2.0 * sum;
    ln_m + f64::from(exponent) * LN2
}

/// Deterministic square root via fixed-iteration Newton-Raphson.
#[must_use]
pub fn sqrt_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let mut guess = if x > 1.0 { x } else { 1.0 };
    for _ in 0..64 {
        let next = 0.5 * (guess + x / guess);
        if next == guess {
            break;
        }
        guess = next;
    }
    guess
}

/// Deterministic `base^exp` for non-negative `base`.
#[must_use]
pub fn pow_f64(base: f64, exp: f64) -> f64 {
    if base < 0.0 || base.is_nan() || exp.is_nan() {
        return f64::NAN;
    }
    if base == 0.0 {
        return if exp > 0.0 { 0.0 } else { 1.0 };
    }
    if base == 1.0 || exp == 0.0 {
        return 1.0;
    }
    exp_f64(exp * ln_f64(base))
}

/// Converts one sRGB-encoded channel in `[0, 1]` to linear Rec.709 light.
#[must_use]
pub fn srgb_to_linear(channel: f64) -> f64 {
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        pow_f64((c + 0.055) / 1.055, 2.4)
    }
}

/// Converts one linear Rec.709 channel to sRGB in `[0, 1]`.
#[must_use]
pub fn linear_to_srgb(channel: f64) -> f64 {
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        (1.055 * pow_f64(c, 1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}

/// Converts linear RGB to sRGB-encoded RGB.
#[must_use]
pub fn linear_rgb_to_srgb(rgb: [f64; 3]) -> [f64; 3] {
    [
        linear_to_srgb(rgb[0]),
        linear_to_srgb(rgb[1]),
        linear_to_srgb(rgb[2]),
    ]
}

/// Converts sRGB-encoded RGB to linear Rec.709 RGB.
#[must_use]
pub fn srgb_rgb_to_linear(rgb: [f64; 3]) -> [f64; 3] {
    [
        srgb_to_linear(rgb[0]),
        srgb_to_linear(rgb[1]),
        srgb_to_linear(rgb[2]),
    ]
}

fn smoothstep01(edge0: f64, edge1: f64, value: f64) -> f64 {
    let denom = edge1 - edge0;
    if denom.abs() <= 1e-15 {
        return if value >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((value - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn gaussian_kernel(radius: f64) -> Vec<f64> {
    let sigma = radius * 0.5;
    if sigma <= 1e-9 {
        return vec![1.0];
    }
    let half = ((3.0 * sigma).ceil() as usize).min(192);
    let mut kernel = Vec::with_capacity(half * 2 + 1);
    let mut sum = 0.0;
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    for i in -(half as i64)..=(half as i64) {
        let x = i as f64;
        let w = exp_f64(-(x * x) * inv2s2);
        kernel.push(w);
        sum += w;
    }
    if sum > 0.0 {
        for w in &mut kernel {
            *w /= sum;
        }
    }
    kernel
}

/// Separable Gaussian blur over premultiplied RGBA pixels (clamped edges).
pub fn gaussian_blur_premultiplied(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    radius: f64,
) {
    if radius <= 0.0 || width == 0 || height == 0 {
        return;
    }
    let kernel = gaussian_kernel(radius);
    let half = (kernel.len() / 2) as i64;
    let mut temp = vec![[0.0_f64; 4]; pixels.len()];
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 4];
            for (k, weight) in kernel.iter().enumerate() {
                let sx = (x as i64 + k as i64 - half).clamp(0, width as i64 - 1) as usize;
                let pixel = pixels[y * width + sx];
                for c in 0..4 {
                    acc[c] += pixel[c] * weight;
                }
            }
            temp[y * width + x] = acc;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 4];
            for (k, weight) in kernel.iter().enumerate() {
                let sy = (y as i64 + k as i64 - half).clamp(0, height as i64 - 1) as usize;
                let pixel = temp[sy * width + x];
                for c in 0..4 {
                    acc[c] += pixel[c] * weight;
                }
            }
            pixels[y * width + x] = acc;
        }
    }
}

fn clamped_box_sum(
    prefix: &[[f64; 4]],
    first: [f64; 4],
    last: [f64; 4],
    len: usize,
    center: usize,
    half: i64,
) -> [f64; 4] {
    let left = center as i64 - half;
    let right = center as i64 + half;
    let start = left.max(0) as usize;
    let end = right.min((len - 1) as i64) as usize;
    let a = prefix[start];
    let b = prefix[end + 1];
    let mut sum = [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]];
    if left < 0 {
        let count = (-left) as f64;
        for channel in 0..4 {
            sum[channel] += first[channel] * count;
        }
    }
    if right >= len as i64 {
        let count = (right - (len as i64) + 1) as f64;
        for channel in 0..4 {
            sum[channel] += last[channel] * count;
        }
    }
    sum
}

fn fast_gaussian_blur_premultiplied(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    radius: f64,
) {
    if width == 0 || height == 0 || radius <= 0.0 || !radius.is_finite() {
        return;
    }
    let half = ((radius * 0.5).round().max(1.0)) as i64;
    let window = (2 * half + 1) as f64;
    for _ in 0..3 {
        let mut temp = vec![[0.0_f64; 4]; pixels.len()];
        let mut prefix = vec![[0.0_f64; 4]; width + 1];
        for y in 0..height {
            let row = &pixels[y * width..(y + 1) * width];
            prefix[0] = [0.0; 4];
            for x in 0..width {
                let p = row[x];
                let prev = prefix[x];
                prefix[x + 1] = [
                    prev[0] + p[0],
                    prev[1] + p[1],
                    prev[2] + p[2],
                    prev[3] + p[3],
                ];
            }
            for x in 0..width {
                let sum = clamped_box_sum(&prefix, row[0], row[width - 1], width, x, half);
                temp[y * width + x] = [
                    sum[0] / window,
                    sum[1] / window,
                    sum[2] / window,
                    sum[3] / window,
                ];
            }
        }
        let mut col_prefix = vec![[0.0_f64; 4]; height + 1];
        for x in 0..width {
            col_prefix[0] = [0.0; 4];
            for y in 0..height {
                let p = temp[y * width + x];
                let prev = col_prefix[y];
                col_prefix[y + 1] = [
                    prev[0] + p[0],
                    prev[1] + p[1],
                    prev[2] + p[2],
                    prev[3] + p[3],
                ];
            }
            let first = temp[x];
            let last = temp[(height - 1) * width + x];
            for y in 0..height {
                let sum = clamped_box_sum(&col_prefix, first, last, height, y, half);
                pixels[y * width + x] = [
                    sum[0] / window,
                    sum[1] / window,
                    sum[2] / window,
                    sum[3] / window,
                ];
            }
        }
    }
}

fn fast_gaussian_blur_anisotropic_premultiplied(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    sigma_x: f64,
    sigma_y: f64,
) {
    if width == 0 || height == 0 {
        return;
    }
    let half_x = ((sigma_x + 0.5).round().max(1.0)) as i64;
    let half_y = ((sigma_y + 0.5).round().max(1.0)) as i64;
    let window_x = (2 * half_x + 1) as f64;
    let window_y = (2 * half_y + 1) as f64;
    for _ in 0..3 {
        if sigma_x > 0.25 {
            let mut temp = vec![[0.0_f64; 4]; pixels.len()];
            let mut prefix = vec![[0.0_f64; 4]; width + 1];
            for y in 0..height {
                let row = &pixels[y * width..(y + 1) * width];
                prefix[0] = [0.0; 4];
                for x in 0..width {
                    let p = row[x];
                    let prev = prefix[x];
                    prefix[x + 1] = [
                        prev[0] + p[0],
                        prev[1] + p[1],
                        prev[2] + p[2],
                        prev[3] + p[3],
                    ];
                }
                for x in 0..width {
                    let sum = clamped_box_sum(&prefix, row[0], row[width - 1], width, x, half_x);
                    temp[y * width + x] = [
                        sum[0] / window_x,
                        sum[1] / window_x,
                        sum[2] / window_x,
                        sum[3] / window_x,
                    ];
                }
            }
            pixels.copy_from_slice(&temp);
        }
        if sigma_y > 0.25 {
            let mut col_prefix = vec![[0.0_f64; 4]; height + 1];
            for x in 0..width {
                col_prefix[0] = [0.0; 4];
                for y in 0..height {
                    let p = pixels[y * width + x];
                    let prev = col_prefix[y];
                    col_prefix[y + 1] = [
                        prev[0] + p[0],
                        prev[1] + p[1],
                        prev[2] + p[2],
                        prev[3] + p[3],
                    ];
                }
                let first = pixels[x];
                let last = pixels[(height - 1) * width + x];
                for y in 0..height {
                    let sum = clamped_box_sum(&col_prefix, first, last, height, y, half_y);
                    pixels[y * width + x] = [
                        sum[0] / window_y,
                        sum[1] / window_y,
                        sum[2] / window_y,
                        sum[3] / window_y,
                    ];
                }
            }
        }
    }
}

fn exp2_approx(value: f64) -> f64 {
    exp_f64(value * LN2)
}

#[allow(clippy::too_many_arguments)]
fn apply_haze_flare(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    strength: f64,
    reflection: bool,
    tint: [f64; 3],
    spillage: f64,
    softness: f64,
    reach: f64,
    exposure: f64,
    reflection_exposure: f64,
) {
    if width == 0 || height == 0 || strength <= 0.0 {
        return;
    }
    let spill = spillage.clamp(0.0, 1.0);
    let band = 0.015 + 0.65 * spill;
    let spill4 = spill * spill * spill * spill;
    let mut emission = vec![[0.0_f64; 4]; pixels.len()];
    for y in 0..height {
        let py = (y as f64 + 0.5) / height as f64;
        for x in 0..width {
            let idx = y * width + x;
            let pixel = pixels[idx];
            let alpha = pixel[3].clamp(0.0, 1.0);
            if alpha <= 1e-12 {
                continue;
            }
            let straight = [
                (pixel[0] / alpha).clamp(0.0, 1.0),
                (pixel[1] / alpha).clamp(0.0, 1.0),
                (pixel[2] / alpha).clamp(0.0, 1.0),
            ];
            let brightness = 0.2126 * straight[0] + 0.7152 * straight[1] + 0.0722 * straight[2];
            let px = (x as f64 + 0.5) / width as f64;
            let edge_distance = px.min(1.0 - px).min(py.min(1.0 - py)).max(0.0);
            let edge_light = 1.0 - smoothstep01(0.0, band, edge_distance);
            let admission = edge_light + (1.0 - edge_light) * spill4;
            let weight = brightness * admission;
            emission[idx] = [pixel[0] * weight, pixel[1] * weight, pixel[2] * weight, 0.0];
        }
    }
    let soft = softness.clamp(0.0, 1.0);
    let soft_sq = soft * soft;
    let combined_axis = 0.408_248_29 * 1.030_776_56;
    let axis_x = 0.5 * reach + 0.12 * soft_sq;
    let axis_y = 0.24 * soft_sq;
    let sigma_x = axis_x * width as f64 * combined_axis;
    let sigma_y = axis_y * height as f64 * combined_axis;
    fast_gaussian_blur_anisotropic_premultiplied(&mut emission, width, height, sigma_x, sigma_y);
    let direct_gain = exp2_approx(exposure);
    let reflected_gain = exp2_approx(reflection_exposure);
    let source = pixels.to_vec();
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let base = source[idx];
            let alpha = base[3].clamp(0.0, 1.0);
            let direct = [
                emission[idx][0] * direct_gain,
                emission[idx][1] * direct_gain,
                emission[idx][2] * direct_gain,
            ];
            let reflected = if reflection {
                let mirror_y = height - 1 - y;
                let mirrored = emission[mirror_y * width + x];
                [
                    mirrored[0] * reflected_gain * tint[0],
                    mirrored[1] * reflected_gain * tint[1],
                    mirrored[2] * reflected_gain * tint[2],
                ]
            } else {
                [0.0; 3]
            };
            if alpha <= 1e-12 {
                continue;
            }
            let straight_base = [
                (base[0] / alpha).clamp(0.0, 1.0),
                (base[1] / alpha).clamp(0.0, 1.0),
                (base[2] / alpha).clamp(0.0, 1.0),
            ];
            let mut out = [0.0; 4];
            for channel in 0..3 {
                let energy = ((direct[channel] + reflected[channel]) * strength).max(0.0);
                let light = 1.0 - exp_f64(-energy);
                let value = straight_base[channel] + (1.0 - straight_base[channel]) * light;
                out[channel] = value.clamp(0.0, 1.0) * alpha;
            }
            out[3] = alpha;
            pixels[idx] = out;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_glow(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    threshold: f64,
    softness: f64,
    radius: f64,
    intensity: f64,
    tint: Option<[u8; 3]>,
) {
    if width == 0 || height == 0 || intensity <= 0.0 {
        return;
    }
    let tint = tint.map(|rgb| {
        [
            f64::from(rgb[0]) / 255.0,
            f64::from(rgb[1]) / 255.0,
            f64::from(rgb[2]) / 255.0,
        ]
    });
    let mut glow = vec![[0.0_f64; 4]; pixels.len()];
    let lo = (threshold * (1.0 - softness)).clamp(0.0, 1.0);
    let denom = (threshold - lo).max(1e-9);
    for (dst, pixel) in glow.iter_mut().zip(pixels.iter()) {
        let alpha = pixel[3].clamp(0.0, 1.0);
        if alpha <= 1e-12 {
            continue;
        }
        let color = [
            (pixel[0] / alpha).clamp(0.0, 1.0),
            (pixel[1] / alpha).clamp(0.0, 1.0),
            (pixel[2] / alpha).clamp(0.0, 1.0),
        ];
        let luma = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
        let t = ((luma - lo) / denom).clamp(0.0, 1.0);
        let bright = t * t * (3.0 - 2.0 * t);
        if bright <= 0.0 {
            continue;
        }
        let source = tint.unwrap_or(color);
        let weight = bright * alpha;
        *dst = [
            source[0] * weight,
            source[1] * weight,
            source[2] * weight,
            weight,
        ];
    }
    if radius > 0.0 {
        fast_gaussian_blur_premultiplied(&mut glow, width, height, radius);
    }
    for (pixel, halo) in pixels.iter_mut().zip(glow.iter()) {
        let added_alpha = (halo[3] * intensity).clamp(0.0, 1.0);
        let alpha = pixel[3].clamp(0.0, 1.0);
        pixel[0] = (pixel[0] + halo[0] * intensity).clamp(0.0, 1.0);
        pixel[1] = (pixel[1] + halo[1] * intensity).clamp(0.0, 1.0);
        pixel[2] = (pixel[2] + halo[2] * intensity).clamp(0.0, 1.0);
        pixel[3] = (alpha + added_alpha * (1.0 - alpha)).clamp(0.0, 1.0);
    }
}

fn apply_hue_saturation(pixels: &mut [[f64; 4]], hue: f64, saturation: f64, lightness: f64) {
    let (sin_h, cos_h) = sin_cos_deg(hue);
    let hue_matrix = [
        [
            0.299 + 0.701 * cos_h + 0.168 * sin_h,
            0.587 - 0.587 * cos_h + 0.330 * sin_h,
            0.114 - 0.114 * cos_h - 0.497 * sin_h,
        ],
        [
            0.299 - 0.299 * cos_h - 0.328 * sin_h,
            0.587 + 0.413 * cos_h + 0.035 * sin_h,
            0.114 - 0.114 * cos_h + 0.292 * sin_h,
        ],
        [
            0.299 - 0.300 * cos_h + 1.250 * sin_h,
            0.587 - 0.588 * cos_h - 1.050 * sin_h,
            0.114 + 0.886 * cos_h - 0.203 * sin_h,
        ],
    ];
    for pixel in pixels.iter_mut() {
        let alpha = pixel[3];
        if alpha <= 0.0 {
            continue;
        }
        let color = [pixel[0] / alpha, pixel[1] / alpha, pixel[2] / alpha];
        let mut rotated = [0.0_f64; 3];
        for row in 0..3 {
            rotated[row] = hue_matrix[row][0] * color[0]
                + hue_matrix[row][1] * color[1]
                + hue_matrix[row][2] * color[2];
        }
        let luma = 0.2126 * rotated[0] + 0.7152 * rotated[1] + 0.0722 * rotated[2];
        for channel in 0..3 {
            let saturated = luma + (rotated[channel] - luma) * saturation;
            let value = if lightness >= 0.0 {
                saturated + (1.0 - saturated) * lightness
            } else {
                saturated * (1.0 + lightness)
            };
            pixel[channel] = value.clamp(0.0, 1.0) * alpha;
        }
    }
}

fn apply_invert(pixels: &mut [[f64; 4]], amount: f64) {
    for pixel in pixels.iter_mut() {
        let alpha = pixel[3];
        if alpha <= 0.0 {
            continue;
        }
        let color = [pixel[0] / alpha, pixel[1] / alpha, pixel[2] / alpha];
        for channel in 0..3 {
            let inverted = color[channel] + amount * (1.0 - 2.0 * color[channel]);
            pixel[channel] = inverted.clamp(0.0, 1.0) * alpha;
        }
    }
}

fn mix32(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^= value >> 16;
    value
}

/// Deterministic 24-bit uniform grain unit in `[0, 1]` seeded by the integer
/// frame seed plus the pixel coordinate.
///
/// The same 32-bit integer hash is mirrored in the WGSL `film_grain` shader;
/// only the low 24 bits are kept so the value converts exactly to both `f32`
/// and `f64`.
#[must_use]
pub fn film_grain_unit(frame_seed: u32, x: u32, y: u32) -> f64 {
    let h = mix32(x ^ 0x9e37_79b9);
    let h = mix32(h ^ y);
    let h = mix32(h ^ frame_seed);
    f64::from(h & 0x00ff_ffff) / 16_777_215.0
}

/// Folds a `u64` frame index into the `u32` seed used by [`film_grain_unit`].
#[must_use]
pub fn film_grain_frame_seed(frame_index: u64) -> u32 {
    let low = frame_index as u32;
    let high = (frame_index >> 32) as u32;
    low ^ high.wrapping_mul(0x9e37_79b9)
}

fn apply_film_grain(pixels: &mut [[f64; 4]], width: usize, frame_index: u64, amount: f64) {
    if amount <= 0.0 {
        return;
    }
    let seed = film_grain_frame_seed(frame_index);
    for (index, pixel) in pixels.iter_mut().enumerate() {
        let alpha = pixel[3];
        if alpha <= 0.0 {
            continue;
        }
        let x = (index % width.max(1)) as u32;
        let y = (index / width.max(1)) as u32;
        let unit = film_grain_unit(seed, x, y);
        let delta = (unit * 2.0 - 1.0) * amount;
        for channel in pixel.iter_mut().take(3) {
            let straight = (*channel / alpha + delta).clamp(0.0, 1.0);
            *channel = straight * alpha;
        }
    }
}

fn sample_premultiplied_bilinear(
    source: &[[f64; 4]],
    width: usize,
    height: usize,
    px: f64,
    py: f64,
) -> [f64; 4] {
    let ix = px - 0.5;
    let iy = py - 0.5;
    let x0 = ix.floor();
    let y0 = iy.floor();
    let fx = ix - x0;
    let fy = iy - y0;
    let max_x = width.saturating_sub(1) as i64;
    let max_y = height.saturating_sub(1) as i64;
    let x0i = x0 as i64;
    let y0i = y0 as i64;
    let fetch = |ix: i64, iy: i64| -> [f64; 4] {
        let cx = ix.clamp(0, max_x) as usize;
        let cy = iy.clamp(0, max_y) as usize;
        source.get(cy * width + cx).copied().unwrap_or([0.0; 4])
    };
    let c00 = fetch(x0i, y0i);
    let c10 = fetch(x0i + 1, y0i);
    let c01 = fetch(x0i, y0i + 1);
    let c11 = fetch(x0i + 1, y0i + 1);
    let mut out = [0.0_f64; 4];
    for channel in 0..4 {
        let top = c00[channel] + (c10[channel] - c00[channel]) * fx;
        let bottom = c01[channel] + (c11[channel] - c01[channel]) * fx;
        out[channel] = top + (bottom - top) * fy;
    }
    out
}

fn apply_chromatic_aberration(pixels: &mut [[f64; 4]], width: usize, height: usize, strength: f64) {
    if strength <= 0.0 || width == 0 || height == 0 {
        return;
    }
    let source = pixels.to_vec();
    let cx = width as f64 * 0.5;
    let cy = height as f64 * 0.5;
    let max_r = (cx * cx + cy * cy).sqrt().max(1.0e-9);
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let center = source[index];
            let alpha = center[3].clamp(0.0, 1.0);
            let dx = x as f64 + 0.5 - cx;
            let dy = y as f64 + 0.5 - cy;
            let radius = (dx * dx + dy * dy).sqrt();
            let shift = strength * (radius / max_r).clamp(0.0, 1.0);
            let red = sample_premultiplied_bilinear(
                &source,
                width,
                height,
                cx + dx * (1.0 + shift),
                cy + dy * (1.0 + shift),
            );
            let blue = sample_premultiplied_bilinear(
                &source,
                width,
                height,
                cx + dx * (1.0 - shift),
                cy + dy * (1.0 - shift),
            );
            let red_straight = if red[3] > 1.0e-12 {
                (red[0] / red[3]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let blue_straight = if blue[3] > 1.0e-12 {
                (blue[2] / blue[3]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            pixels[index] = [
                red_straight * alpha,
                center[1],
                blue_straight * alpha,
                alpha,
            ];
        }
    }
}

/// Validates Brown-Conrady radial lens distortion and natural `cos^4`
/// vignette parameters.
///
/// `k1` and `k2` must be finite and within `[-1, 1]`, `cos4_vignette` must be
/// finite and within `[0, 1]`, and `fov_deg` must be finite and within
/// `(0, 180)`.
pub fn validate_lens_distortion_params(
    k1: f64,
    k2: f64,
    cos4_vignette: f64,
    fov_deg: f64,
) -> Result<(), String> {
    if !k1.is_finite()
        || !(-MAX_LENS_DISTORTION_COEFFICIENT..=MAX_LENS_DISTORTION_COEFFICIENT).contains(&k1)
    {
        return Err(format!(
            "lens_distortion k1 must be finite and within [-1, 1], found {k1}"
        ));
    }
    if !k2.is_finite()
        || !(-MAX_LENS_DISTORTION_COEFFICIENT..=MAX_LENS_DISTORTION_COEFFICIENT).contains(&k2)
    {
        return Err(format!(
            "lens_distortion k2 must be finite and within [-1, 1], found {k2}"
        ));
    }
    if !cos4_vignette.is_finite() || !(0.0..=1.0).contains(&cos4_vignette) {
        return Err(format!(
            "lens_distortion cos4_vignette must be finite and within [0, 1], found {cos4_vignette}"
        ));
    }
    if !fov_deg.is_finite() || fov_deg <= 0.0 || fov_deg >= 180.0 {
        return Err(format!(
            "lens_distortion fov_deg must be finite and within (0, 180), found {fov_deg}"
        ));
    }
    Ok(())
}

/// Validates deterministic turbulent displacement parameters.
///
/// `frequency` must be finite and within `(0, 1024]`, `octaves` within
/// `[1, 8]`, `persistence` within `[0, 1]`, `amplitude_px` finite and `>= 0`,
/// and `speed` finite.
pub fn validate_turbulent_displace_params(
    frequency: f64,
    octaves: u32,
    persistence: f64,
    amplitude_px: f64,
    speed: f64,
) -> Result<(), String> {
    if !frequency.is_finite() || frequency <= 0.0 || frequency > MAX_TURBULENT_DISPLACE_FREQUENCY {
        return Err(format!(
            "turbulent_displace frequency must be finite and within (0, {MAX_TURBULENT_DISPLACE_FREQUENCY}], found {frequency}"
        ));
    }
    if octaves == 0 || octaves > MAX_TURBULENT_DISPLACE_OCTAVES {
        return Err(format!(
            "turbulent_displace octaves must be within [1, {MAX_TURBULENT_DISPLACE_OCTAVES}], found {octaves}"
        ));
    }
    if !persistence.is_finite() || !(0.0..=1.0).contains(&persistence) {
        return Err(format!(
            "turbulent_displace persistence must be finite and within [0, 1], found {persistence}"
        ));
    }
    if !amplitude_px.is_finite() || amplitude_px < 0.0 {
        return Err(format!(
            "turbulent_displace amplitude_px must be finite and >= 0, found {amplitude_px}"
        ));
    }
    if !speed.is_finite() {
        return Err(format!(
            "turbulent_displace speed must be finite, found {speed}"
        ));
    }
    Ok(())
}

/// Applies opt-in Brown-Conrady radial lens distortion and natural `cos^4`
/// vignette in place to a linear-HDR accumulation buffer.
///
/// For each destination pixel center offset `(dx, dy)` from the buffer center
/// with normalized radius `r_norm = clamp(|(dx, dy)| / half_diagonal, 0, 1)`:
///
/// - radial distortion maps the destination normalized radius to the source
///   scale `scale = 1 + k1 * r_norm^2 + k2 * r_norm^4` and resamples the
///   premultiplied linear RGBA source at `center + (dx, dy) * scale` with
///   clamped bilinear filtering;
/// - natural vignette defines `theta = atan(r_norm * tan(fov_deg / 2))`,
///   `cos4 = 1 / (1 + r_norm^2 * tan^2(fov_deg / 2))^2`, and multiplies the
///   premultiplied linear RGB by `1 + cos4_vignette * (cos4 - 1)`, preserving
///   alpha.
///
/// `k1 == 0 && k2 == 0 && cos4_vignette == 0` returns before touching the
/// buffer (bit-identical identity). Depth is untouched.
pub fn apply_lens_distortion_hdr(
    buffer: &mut HdrBuffer,
    k1: f64,
    k2: f64,
    cos4_vignette: f64,
    fov_deg: f64,
) -> Result<(), String> {
    validate_lens_distortion_params(k1, k2, cos4_vignette, fov_deg)?;
    if k1 == 0.0 && k2 == 0.0 && cos4_vignette == 0.0 {
        return Ok(());
    }
    let width = buffer.width;
    let height = buffer.height;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let cx = width as f64 * 0.5;
    let cy = height as f64 * 0.5;
    let max_r = (cx * cx + cy * cy).max(1.0e-9).sqrt();
    let (sin_half, cos_half) = sin_cos_deg(fov_deg * 0.5);
    let tan_half = sin_half / cos_half;
    let tan_sq = tan_half * tan_half;
    let distort = k1 != 0.0 || k2 != 0.0;
    let source = if distort {
        buffer.rgba.clone()
    } else {
        Vec::new()
    };
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let dx = x as f64 + 0.5 - cx;
            let dy = y as f64 + 0.5 - cy;
            let radius = (dx * dx + dy * dy).sqrt();
            let r_norm = (radius / max_r).clamp(0.0, 1.0);
            let r2 = r_norm * r_norm;
            let mut pixel = if distort {
                let scale = 1.0 + k1 * r2 + k2 * r2 * r2;
                sample_premultiplied_bilinear(
                    &source,
                    width,
                    height,
                    cx + dx * scale,
                    cy + dy * scale,
                )
            } else {
                buffer.rgba[index]
            };
            if cos4_vignette > 0.0 {
                let denom = 1.0 + r2 * tan_sq;
                let cos4 = 1.0 / (denom * denom);
                let factor = 1.0 + cos4_vignette * (cos4 - 1.0);
                pixel[0] *= factor;
                pixel[1] *= factor;
                pixel[2] *= factor;
            }
            buffer.rgba[index] = pixel;
        }
    }
    Ok(())
}

/// Folds a `u64` turbulent displacement seed into the `u32` integer hash seed.
///
/// Mirrors the film-grain frame seed folding: the low 32 bits are XORed with
/// the high 32 bits multiplied by `0x9e3779b9` (wrapping).
#[must_use]
pub fn turbulent_seed_u32(seed: u64) -> u32 {
    let low = seed as u32;
    let high = (seed >> 32) as u32;
    low ^ high.wrapping_mul(0x9e37_79b9)
}

/// Derives the two decorrelated `u32` field seeds used by the turbulent
/// displacement noise from the integer `seed`.
///
/// The X field uses `turbulent_seed_u32(seed)`; the Y field uses the same
/// `mix32` avalanche applied to `seed_x ^ 0x68bc21eb`.
#[must_use]
pub fn turbulent_field_seeds(seed: u64) -> (u32, u32) {
    let seed_x = turbulent_seed_u32(seed);
    let seed_y = mix32(seed_x ^ 0x68bc_21eb);
    (seed_x, seed_y)
}

/// Returns the deterministic turbulent displacement evolution in noise cycles
/// for integer `frame_index` at rational frame rate `rate`:
/// `frame_index * speed / (rate.num / rate.den)`.
///
/// `speed == 0` always yields `0` without consulting the frame rate. A
/// non-zero `speed` with `rate.num == 0` fails loudly instead of dividing by
/// zero.
pub fn turbulent_frame_phase(frame_index: u64, rate: Rational, speed: f64) -> Result<f64, String> {
    if !speed.is_finite() {
        return Err(format!(
            "turbulent_displace speed must be finite, found {speed}"
        ));
    }
    if speed == 0.0 {
        return Ok(0.0);
    }
    if rate.den == 0 {
        return Err("turbulent_displace requires a non-zero frame rate denominator".to_string());
    }
    if rate.num == 0 {
        return Err(
            "turbulent_displace with speed != 0 requires a non-zero frame rate numerator"
                .to_string(),
        );
    }
    let fps = f64::from(rate.num) / f64::from(rate.den);
    let phase = frame_index as f64 * speed / fps;
    if !phase.is_finite() {
        return Err(format!(
            "turbulent_displace frame phase is not finite (speed {speed})"
        ));
    }
    Ok(phase)
}

fn turbulent_noise_unit(x: u32, y: u32, seed: u32) -> f64 {
    let h = mix32(x ^ 0x9e37_79b9);
    let h = mix32(h ^ y);
    let h = mix32(h ^ seed);
    f64::from(h & 0x00ff_ffff) / 16_777_215.0
}

fn turbulent_value_noise(x: f64, y: f64, seed: u32) -> f64 {
    let x0f = x.floor();
    let y0f = y.floor();
    let fx = x - x0f;
    let fy = y - y0f;
    let x0 = (x0f as i64) as i32 as u32;
    let y0 = (y0f as i64) as i32 as u32;
    let x1 = x0.wrapping_add(1);
    let y1 = y0.wrapping_add(1);
    let n00 = turbulent_noise_unit(x0, y0, seed);
    let n10 = turbulent_noise_unit(x1, y0, seed);
    let n01 = turbulent_noise_unit(x0, y1, seed);
    let n11 = turbulent_noise_unit(x1, y1, seed);
    let u = fx * fx * (3.0 - 2.0 * fx);
    let v = fy * fy * (3.0 - 2.0 * fy);
    let top = n00 + (n10 - n00) * u;
    let bottom = n01 + (n11 - n01) * u;
    top + (bottom - top) * v
}

fn turbulent_fbm(x: f64, y: f64, seed: u32, frequency: f64, octaves: u32, persistence: f64) -> f64 {
    let mut sum = 0.0_f64;
    let mut norm = 0.0_f64;
    let mut amplitude = 1.0_f64;
    let mut freq = frequency;
    for _ in 0..octaves {
        sum += amplitude * turbulent_value_noise(x * freq, y * freq, seed);
        norm += amplitude;
        amplitude *= persistence;
        freq *= 2.0;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

struct TurbulentDisplaceFields {
    seed: u64,
    frequency: f64,
    octaves: u32,
    persistence: f64,
    amplitude_px: f64,
    speed: f64,
    frame_index: u64,
    rate: Rational,
}

/// Applies deterministic integer-seeded turbulent displacement in place to a
/// premultiplied display-space RGBA buffer.
///
/// Two decorrelated value-noise FBM fields produce `(dx, dy)` displacement:
/// field X is sampled at `(u, v + cycles)` and field Y at `(u + cycles, v)`
/// where `u, v` are pixel-center UVs in `[0, 1]` and `cycles` is
/// [`turbulent_frame_phase`]. Each field is normalized by its persistence
/// amplitude sum and mapped to `(n * 2 - 1) * amplitude_px`. The source is
/// resampled with clamped bilinear filtering. `amplitude_px == 0` is a
/// bit-identical identity.
fn apply_turbulent_displace(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    fields: &TurbulentDisplaceFields,
) -> Result<(), String> {
    let TurbulentDisplaceFields {
        seed,
        frequency,
        octaves,
        persistence,
        amplitude_px,
        speed,
        frame_index,
        rate,
    } = *fields;
    validate_turbulent_displace_params(frequency, octaves, persistence, amplitude_px, speed)?;
    if amplitude_px == 0.0 || width == 0 || height == 0 {
        return Ok(());
    }
    let phase = turbulent_frame_phase(frame_index, rate, speed)?;
    let (seed_x, seed_y) = turbulent_field_seeds(seed);
    let source = pixels.to_vec();
    let width_f = width as f64;
    let height_f = height as f64;
    for y in 0..height {
        for x in 0..width {
            let u = (x as f64 + 0.5) / width_f;
            let v = (y as f64 + 0.5) / height_f;
            let nx = turbulent_fbm(u, v + phase, seed_x, frequency, octaves, persistence);
            let ny = turbulent_fbm(u + phase, v, seed_y, frequency, octaves, persistence);
            let dx = (nx * 2.0 - 1.0) * amplitude_px;
            let dy = (ny * 2.0 - 1.0) * amplitude_px;
            pixels[y * width + x] = sample_premultiplied_bilinear(
                &source,
                width,
                height,
                x as f64 + 0.5 + dx,
                y as f64 + 0.5 + dy,
            );
        }
    }
    Ok(())
}

fn apply_sharpen(pixels: &mut [[f64; 4]], width: usize, height: usize, amount: f64) {
    if amount <= 0.0 || width == 0 || height == 0 {
        return;
    }
    let factor = amount / 100.0;
    let source = pixels.to_vec();
    for y in 0..height {
        for x in 0..width {
            let center = source[y * width + x];
            let left = source[y * width + x.saturating_sub(1)];
            let right = source[y * width + (x + 1).min(width - 1)];
            let up = source[y.saturating_sub(1) * width + x];
            let down = source[(y + 1).min(height - 1) * width + x];
            let mut out = [0.0_f64; 4];
            for c in 0..4 {
                let neighbor_avg = 0.25 * (left[c] + right[c] + up[c] + down[c]);
                out[c] = (center[c] + factor * (center[c] - neighbor_avg)).clamp(0.0, 1.0);
            }
            pixels[y * width + x] = out;
        }
    }
}

fn apply_unsharp_mask(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    amount: f64,
    radius: f64,
    threshold: f64,
) {
    if amount <= 0.0 || radius <= 0.0 || width == 0 || height == 0 {
        return;
    }
    let mut blurred = pixels.to_vec();
    gaussian_blur_premultiplied(&mut blurred, width, height, radius);
    let factor = amount / 100.0;
    for (pixel, blur) in pixels.iter_mut().zip(blurred.iter()) {
        for c in 0..4 {
            let diff = pixel[c] - blur[c];
            if diff.abs() >= threshold {
                pixel[c] = (pixel[c] + factor * diff).clamp(0.0, 1.0);
            }
        }
    }
}

/// Maximum radial tap count for `zoom_blur` and `radial_rays`.
pub const MAX_VFX_SAMPLES: u32 = 64;
/// Minimum radial tap count for `zoom_blur` and `radial_rays`.
pub const MIN_VFX_SAMPLES: u32 = 2;
/// Maximum `zoom_blur` strength.
pub const MAX_ZOOM_BLUR_STRENGTH: f64 = 2.0;
/// Maximum magnitude of `swirl` strength.
pub const MAX_SWIRL_STRENGTH: f64 = 4.0;
/// Maximum magnitude of `swirl` angle in degrees.
pub const MAX_SWIRL_ANGLE_DEG: f64 = 360.0;
/// Maximum `circular_ripple` frequency in cycles across its radius.
pub const MAX_CIRCULAR_RIPPLE_FREQUENCY: f64 = 1024.0;
/// Maximum `edge_glow` intensity.
pub const MAX_EDGE_GLOW_INTENSITY: f64 = 16.0;
/// Maximum `edge_glow` Gaussian radius in pixels.
pub const MAX_EDGE_GLOW_RADIUS: f64 = 64.0;
/// Maximum `pixelate` block size in pixels.
pub const MAX_PIXELATE_BLOCK_SIZE: u32 = 1024;
/// Maximum `spectral_map` hue spread.
pub const MAX_SPECTRAL_MAP_SPREAD: f64 = 4.0;
/// Maximum `radial_rays` intensity.
pub const MAX_RADIAL_RAYS_INTENSITY: f64 = 16.0;

fn validate_normalized_center(center: [f64; 2], op: &str) -> Result<(), String> {
    for (axis, value) in center.iter().enumerate() {
        if !value.is_finite() || !(0.0..=1.0).contains(value) {
            return Err(format!(
                "{op} center[{axis}] must be finite and within [0, 1], found {value}"
            ));
        }
    }
    Ok(())
}

fn validate_sample_count(samples: u32, op: &str) -> Result<(), String> {
    if !(MIN_VFX_SAMPLES..=MAX_VFX_SAMPLES).contains(&samples) {
        return Err(format!(
            "{op} samples must be within [{MIN_VFX_SAMPLES}, {MAX_VFX_SAMPLES}], found {samples}"
        ));
    }
    Ok(())
}

/// Validates [`PostOpV2::ZoomBlur`] parameters.
pub fn validate_zoom_blur_params(
    center: [f64; 2],
    strength: f64,
    samples: u32,
) -> Result<(), String> {
    validate_normalized_center(center, "zoom_blur")?;
    if !strength.is_finite() || !(0.0..=MAX_ZOOM_BLUR_STRENGTH).contains(&strength) {
        return Err(format!(
            "zoom_blur strength must be finite and within [0, {MAX_ZOOM_BLUR_STRENGTH}], found {strength}"
        ));
    }
    validate_sample_count(samples, "zoom_blur")
}

/// Validates [`PostOpV2::Swirl`] parameters.
pub fn validate_swirl_params(
    center: [f64; 2],
    radius: f64,
    strength: f64,
    angle_deg: f64,
) -> Result<(), String> {
    validate_normalized_center(center, "swirl")?;
    if !radius.is_finite() || radius < 0.0 {
        return Err(format!(
            "swirl radius must be finite and >= 0, found {radius}"
        ));
    }
    if !strength.is_finite() || strength.abs() > MAX_SWIRL_STRENGTH {
        return Err(format!(
            "swirl strength must be finite and within [-{MAX_SWIRL_STRENGTH}, {MAX_SWIRL_STRENGTH}], found {strength}"
        ));
    }
    if !angle_deg.is_finite() || angle_deg.abs() > MAX_SWIRL_ANGLE_DEG {
        return Err(format!(
            "swirl angle_deg must be finite and within [-{MAX_SWIRL_ANGLE_DEG}, {MAX_SWIRL_ANGLE_DEG}], found {angle_deg}"
        ));
    }
    Ok(())
}

/// Validates [`PostOpV2::CircularRipple`] parameters.
pub fn validate_circular_ripple_params(
    center: [f64; 2],
    frequency: f64,
    amplitude: f64,
    phase: f64,
    radius: f64,
    falloff: f64,
) -> Result<(), String> {
    validate_normalized_center(center, "circular_ripple")?;
    if !frequency.is_finite() || frequency <= 0.0 || frequency > MAX_CIRCULAR_RIPPLE_FREQUENCY {
        return Err(format!(
            "circular_ripple frequency must be finite and within (0, {MAX_CIRCULAR_RIPPLE_FREQUENCY}], found {frequency}"
        ));
    }
    if !amplitude.is_finite() || amplitude < 0.0 {
        return Err(format!(
            "circular_ripple amplitude must be finite and >= 0, found {amplitude}"
        ));
    }
    if !phase.is_finite() {
        return Err(format!(
            "circular_ripple phase must be finite, found {phase}"
        ));
    }
    if !radius.is_finite() || radius < 0.0 {
        return Err(format!(
            "circular_ripple radius must be finite and >= 0, found {radius}"
        ));
    }
    if !falloff.is_finite() || !(0.0..=1.0).contains(&falloff) {
        return Err(format!(
            "circular_ripple falloff must be finite and within [0, 1], found {falloff}"
        ));
    }
    Ok(())
}

/// Validates [`PostOpV2::EdgeGlow`] parameters.
pub fn validate_edge_glow_params(
    threshold: f64,
    intensity: f64,
    radius: f64,
) -> Result<(), String> {
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(format!(
            "edge_glow threshold must be finite and within [0, 1], found {threshold}"
        ));
    }
    if !intensity.is_finite() || !(0.0..=MAX_EDGE_GLOW_INTENSITY).contains(&intensity) {
        return Err(format!(
            "edge_glow intensity must be finite and within [0, {MAX_EDGE_GLOW_INTENSITY}], found {intensity}"
        ));
    }
    if !radius.is_finite() || !(0.0..=MAX_EDGE_GLOW_RADIUS).contains(&radius) {
        return Err(format!(
            "edge_glow radius must be finite and within [0, {MAX_EDGE_GLOW_RADIUS}], found {radius}"
        ));
    }
    Ok(())
}

/// Validates [`PostOpV2::ReplaceColor`] parameters.
pub fn validate_replace_color_params(tolerance: f64, softness: f64) -> Result<(), String> {
    if !tolerance.is_finite() || !(0.0..=1.0).contains(&tolerance) {
        return Err(format!(
            "replace_color tolerance must be finite and within [0, 1], found {tolerance}"
        ));
    }
    if !softness.is_finite() || !(0.0..=1.0).contains(&softness) {
        return Err(format!(
            "replace_color softness must be finite and within [0, 1], found {softness}"
        ));
    }
    Ok(())
}

/// Validates [`PostOpV2::Pixelate`] parameters.
pub fn validate_pixelate_params(block_size: u32) -> Result<(), String> {
    if block_size == 0 || block_size > MAX_PIXELATE_BLOCK_SIZE {
        return Err(format!(
            "pixelate block_size must be within [1, {MAX_PIXELATE_BLOCK_SIZE}], found {block_size}"
        ));
    }
    Ok(())
}

/// Validates [`PostOpV2::SpectralMap`] parameters.
pub fn validate_spectral_map_params(phase: f64, spread: f64, mix: f64) -> Result<(), String> {
    if !phase.is_finite() || !(0.0..=1.0).contains(&phase) {
        return Err(format!(
            "spectral_map phase must be finite and within [0, 1], found {phase}"
        ));
    }
    if !spread.is_finite() || !(0.0..=MAX_SPECTRAL_MAP_SPREAD).contains(&spread) {
        return Err(format!(
            "spectral_map spread must be finite and within [0, {MAX_SPECTRAL_MAP_SPREAD}], found {spread}"
        ));
    }
    if !mix.is_finite() || !(0.0..=1.0).contains(&mix) {
        return Err(format!(
            "spectral_map mix must be finite and within [0, 1], found {mix}"
        ));
    }
    Ok(())
}

/// Validates [`PostOpV2::RadialRays`] parameters.
pub fn validate_radial_rays_params(
    center: [f64; 2],
    intensity: f64,
    decay: f64,
    samples: u32,
    threshold: f64,
) -> Result<(), String> {
    validate_normalized_center(center, "radial_rays")?;
    if !intensity.is_finite() || !(0.0..=MAX_RADIAL_RAYS_INTENSITY).contains(&intensity) {
        return Err(format!(
            "radial_rays intensity must be finite and within [0, {MAX_RADIAL_RAYS_INTENSITY}], found {intensity}"
        ));
    }
    if !decay.is_finite() || !(0.0..=1.0).contains(&decay) {
        return Err(format!(
            "radial_rays decay must be finite and within [0, 1], found {decay}"
        ));
    }
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(format!(
            "radial_rays threshold must be finite and within [0, 1], found {threshold}"
        ));
    }
    validate_sample_count(samples, "radial_rays")
}

fn straight_color(pixel: [f64; 4]) -> [f64; 3] {
    let alpha = pixel[3].clamp(0.0, 1.0);
    if alpha <= 1.0e-12 {
        [0.0; 3]
    } else {
        [
            (pixel[0] / alpha).clamp(0.0, 1.0),
            (pixel[1] / alpha).clamp(0.0, 1.0),
            (pixel[2] / alpha).clamp(0.0, 1.0),
        ]
    }
}

/// Applies radial zoom/streaks blur in place to premultiplied RGBA pixels.
pub fn apply_zoom_blur(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    center: [f64; 2],
    strength: f64,
    samples: u32,
) {
    if strength == 0.0 || samples < MIN_VFX_SAMPLES || width == 0 || height == 0 {
        return;
    }
    let source = pixels.to_vec();
    let cx = center[0] * width as f64;
    let cy = center[1] * height as f64;
    let count = samples as usize;
    for y in 0..height {
        for x in 0..width {
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            let mut acc = [0.0_f64; 4];
            for tap in 0..count {
                let t = tap as f64 / (count - 1) as f64;
                let scale = 1.0 + strength * (t - 0.5);
                let sx = cx + (px - cx) * scale;
                let sy = cy + (py - cy) * scale;
                let sample = sample_premultiplied_bilinear(&source, width, height, sx, sy);
                for channel in 0..4 {
                    acc[channel] += sample[channel];
                }
            }
            for channel in 0..4 {
                pixels[y * width + x][channel] = acc[channel] / count as f64;
            }
        }
    }
}

/// Applies radial UV swirl distortion in place to premultiplied RGBA pixels.
pub fn apply_swirl(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    center: [f64; 2],
    radius: f64,
    strength: f64,
    angle_deg: f64,
) {
    if radius <= 0.0 || strength == 0.0 || angle_deg == 0.0 || width == 0 || height == 0 {
        return;
    }
    let source = pixels.to_vec();
    let cx = center[0] * width as f64;
    let cy = center[1] * height as f64;
    let total_deg = angle_deg * strength;
    for y in 0..height {
        for x in 0..width {
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            let dx = px - cx;
            let dy = py - cy;
            let r = sqrt_f64(dx * dx + dy * dy);
            if r >= radius {
                continue;
            }
            let t = r / radius;
            let falloff = 1.0 - t * t;
            let theta = deg_to_rad(total_deg * falloff);
            let (sin_t, cos_t) = sin_cos_rad(theta);
            let sx = cx + dx * cos_t - dy * sin_t;
            let sy = cy + dx * sin_t + dy * cos_t;
            pixels[y * width + x] = sample_premultiplied_bilinear(&source, width, height, sx, sy);
        }
    }
}

/// Applies concentric circular ripple displacement in place to premultiplied
/// RGBA pixels.
#[allow(clippy::too_many_arguments)]
pub fn apply_circular_ripple(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    center: [f64; 2],
    frequency: f64,
    amplitude: f64,
    phase: f64,
    radius: f64,
    falloff: f64,
) {
    if amplitude == 0.0 || radius <= 0.0 || width == 0 || height == 0 {
        return;
    }
    let source = pixels.to_vec();
    let cx = center[0] * width as f64;
    let cy = center[1] * height as f64;
    let phase_rad = deg_to_rad(phase);
    let inner = radius * (1.0 - falloff.clamp(0.0, 1.0));
    for y in 0..height {
        for x in 0..width {
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            let dx = px - cx;
            let dy = py - cy;
            let r = sqrt_f64(dx * dx + dy * dy);
            if r <= 1.0e-12 || r > radius {
                continue;
            }
            let weight = if falloff <= 0.0 || r <= inner {
                1.0
            } else {
                let span = radius - inner;
                if span <= 1.0e-12 {
                    0.0
                } else {
                    ((radius - r) / span).clamp(0.0, 1.0)
                }
            };
            if weight <= 0.0 {
                continue;
            }
            let wave = sin_cos_rad(2.0 * PI * frequency * (r / radius) + phase_rad).0;
            let offset = amplitude * weight * wave;
            let scale = (r + offset) / r;
            let sx = cx + dx * scale;
            let sy = cy + dy * scale;
            pixels[y * width + x] = sample_premultiplied_bilinear(&source, width, height, sx, sy);
        }
    }
}

/// Applies Sobel edge-detect glow in place to premultiplied RGBA pixels.
pub fn apply_edge_glow(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    color: [u8; 3],
    threshold: f64,
    intensity: f64,
    radius: f64,
) {
    if intensity <= 0.0 || width == 0 || height == 0 {
        return;
    }
    let source = pixels.to_vec();
    let max_x = width.saturating_sub(1) as i64;
    let max_y = height.saturating_sub(1) as i64;
    let mut luma = vec![0.0_f64; width * height];
    for (index, pixel) in source.iter().enumerate() {
        let straight = straight_color(*pixel);
        luma[index] = 0.2126 * straight[0] + 0.7152 * straight[1] + 0.0722 * straight[2];
    }
    let fetch = |x: i64, y: i64| -> f64 {
        let cx = x.clamp(0, max_x) as usize;
        let cy = y.clamp(0, max_y) as usize;
        luma[cy * width + cx]
    };
    let denom = (1.0 - threshold).max(1.0e-6);
    let mut mask = vec![[0.0_f64; 4]; width * height];
    for y in 0..height {
        let yi = y as i64;
        for x in 0..width {
            let xi = x as i64;
            let gx = (fetch(xi + 1, yi - 1) + 2.0 * fetch(xi + 1, yi) + fetch(xi + 1, yi + 1))
                - (fetch(xi - 1, yi - 1) + 2.0 * fetch(xi - 1, yi) + fetch(xi - 1, yi + 1));
            let gy = (fetch(xi - 1, yi + 1) + 2.0 * fetch(xi, yi + 1) + fetch(xi + 1, yi + 1))
                - (fetch(xi - 1, yi - 1) + 2.0 * fetch(xi, yi - 1) + fetch(xi + 1, yi - 1));
            let magnitude = sqrt_f64(gx * gx + gy * gy) / 4.0;
            let edge = ((magnitude - threshold) / denom).clamp(0.0, 1.0);
            mask[y * width + x] = [edge, 0.0, 0.0, 1.0];
        }
    }
    if radius > 0.0 {
        gaussian_blur_premultiplied(&mut mask, width, height, radius);
    }
    let color_rgb = [
        f64::from(color[0]) / 255.0,
        f64::from(color[1]) / 255.0,
        f64::from(color[2]) / 255.0,
    ];
    for (index, pixel) in pixels.iter_mut().enumerate() {
        let coverage = (mask[index][0] * intensity).clamp(0.0, 1.0);
        if coverage <= 0.0 {
            continue;
        }
        let base = source[index];
        let alpha = base[3].clamp(0.0, 1.0);
        let mut out = [0.0_f64; 4];
        for channel in 0..3 {
            out[channel] =
                (base[channel] * (1.0 - coverage) + color_rgb[channel] * coverage).clamp(0.0, 1.0);
        }
        out[3] = (alpha * (1.0 - coverage) + coverage).clamp(0.0, 1.0);
        *pixel = out;
    }
}

/// Applies smooth RGB color replacement in place to premultiplied RGBA pixels.
pub fn apply_replace_color(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    target_color: [u8; 3],
    new_color: [u8; 3],
    tolerance: f64,
    softness: f64,
) {
    let _ = (width, height);
    let target = [
        f64::from(target_color[0]) / 255.0,
        f64::from(target_color[1]) / 255.0,
        f64::from(target_color[2]) / 255.0,
    ];
    let replacement = [
        f64::from(new_color[0]) / 255.0,
        f64::from(new_color[1]) / 255.0,
        f64::from(new_color[2]) / 255.0,
    ];
    for pixel in pixels.iter_mut() {
        let alpha = pixel[3].clamp(0.0, 1.0);
        if alpha <= 1.0e-12 {
            continue;
        }
        let straight = straight_color(*pixel);
        let dr = straight[0] - target[0];
        let dg = straight[1] - target[1];
        let db = straight[2] - target[2];
        let distance = sqrt_f64((dr * dr + dg * dg + db * db) / 3.0);
        let weight = if distance <= tolerance {
            1.0
        } else if softness <= 0.0 || distance >= tolerance + softness {
            0.0
        } else {
            ((tolerance + softness - distance) / softness).clamp(0.0, 1.0)
        };
        if weight <= 0.0 {
            continue;
        }
        for channel in 0..3 {
            let value = straight[channel] + (replacement[channel] - straight[channel]) * weight;
            pixel[channel] = value.clamp(0.0, 1.0) * alpha;
        }
    }
}

/// Applies crisp deterministic block quantization in place to premultiplied
/// RGBA pixels.
pub fn apply_pixelate(pixels: &mut [[f64; 4]], width: usize, height: usize, block_size: u32) {
    if block_size <= 1 || width == 0 || height == 0 {
        return;
    }
    let block = block_size as usize;
    let source = pixels.to_vec();
    for y in 0..height {
        let by = (y / block) * block;
        let sy = (by + block / 2).min(height - 1);
        for x in 0..width {
            let bx = (x / block) * block;
            let sx = (bx + block / 2).min(width - 1);
            pixels[y * width + x] = source[sy * width + sx];
        }
    }
}

fn spectral_wheel(hue: f64) -> [f64; 3] {
    let wrapped = hue - hue.floor();
    let scaled = wrapped * 6.0;
    let sector = (scaled.floor() as i64).rem_euclid(6);
    let frac = scaled - scaled.floor();
    match sector {
        0 => [1.0, frac, 0.0],
        1 => [1.0 - frac, 1.0, 0.0],
        2 => [0.0, 1.0, frac],
        3 => [0.0, 1.0 - frac, 1.0],
        4 => [frac, 0.0, 1.0],
        _ => [1.0, 0.0, 1.0 - frac],
    }
}

/// Applies chromatic spectral gradient mapping in place to premultiplied RGBA
/// pixels.
pub fn apply_spectral_map(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    phase: f64,
    spread: f64,
    mix: f64,
) {
    let _ = (width, height);
    if mix <= 0.0 {
        return;
    }
    for pixel in pixels.iter_mut() {
        let alpha = pixel[3].clamp(0.0, 1.0);
        if alpha <= 1.0e-12 {
            continue;
        }
        let straight = straight_color(*pixel);
        let luma = 0.2126 * straight[0] + 0.7152 * straight[1] + 0.0722 * straight[2];
        let spectral = spectral_wheel(phase + luma * spread);
        for channel in 0..3 {
            let mapped = spectral[channel] * luma;
            let value = straight[channel] * (1.0 - mix) + mapped * mix;
            pixel[channel] = value.clamp(0.0, 1.0) * alpha;
        }
    }
}

/// Applies volumetric radial light rays in place to premultiplied RGBA pixels.
#[allow(clippy::too_many_arguments)]
pub fn apply_radial_rays(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    center: [f64; 2],
    intensity: f64,
    decay: f64,
    samples: u32,
    threshold: f64,
) {
    if intensity <= 0.0 || samples < MIN_VFX_SAMPLES || width == 0 || height == 0 {
        return;
    }
    let source = pixels.to_vec();
    let cx = center[0] * width as f64;
    let cy = center[1] * height as f64;
    let denom = (1.0 - threshold).max(1.0e-6);
    let count = samples as usize;
    for y in 0..height {
        for x in 0..width {
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            let mut acc_rgb = [0.0_f64; 3];
            let mut acc_alpha = 0.0_f64;
            let mut weight_sum = 0.0_f64;
            let mut weight = 1.0_f64;
            for tap in 0..count {
                let t = tap as f64 / (count - 1) as f64;
                let sx = px + (cx - px) * t;
                let sy = py + (cy - py) * t;
                let sample = sample_premultiplied_bilinear(&source, width, height, sx, sy);
                let straight = straight_color(sample);
                let luma = 0.2126 * straight[0] + 0.7152 * straight[1] + 0.0722 * straight[2];
                let bright = ((luma - threshold) / denom).clamp(0.0, 1.0);
                for channel in 0..3 {
                    acc_rgb[channel] += sample[channel] * bright * weight;
                }
                acc_alpha += sample[3] * bright * weight;
                weight_sum += weight;
                weight *= decay;
            }
            if weight_sum <= 0.0 {
                continue;
            }
            let index = y * width + x;
            let base = source[index];
            let alpha = base[3].clamp(0.0, 1.0);
            let scale = intensity / weight_sum;
            for channel in 0..3 {
                pixels[index][channel] = (base[channel] + acc_rgb[channel] * scale).clamp(0.0, 1.0);
            }
            let added_alpha = (acc_alpha * scale).clamp(0.0, 1.0);
            pixels[index][3] = (alpha + added_alpha * (1.0 - alpha)).clamp(0.0, 1.0);
        }
    }
}

/// Applies a display-space post operation in place to premultiplied RGBA pixels.
///
/// `frame_index` feeds the stateless deterministic grain hash for
/// [`PostOpV2::FilmGrain`]. Returns an explicit error when handed an HDR-only
/// accumulation operation.
pub fn apply_display_post_op(
    pixels: &mut [[f64; 4]],
    width: usize,
    height: usize,
    post: &PostOpV2,
    frame_index: u64,
    rate: Rational,
) -> Result<(), String> {
    if pixels.len() != width.saturating_mul(height) {
        return Err(format!(
            "post op buffer length {} does not match {width}x{height}",
            pixels.len()
        ));
    }
    match post {
        PostOpV2::Invert { amount } => apply_invert(pixels, *amount),
        PostOpV2::GaussianBlur { radius } => {
            gaussian_blur_premultiplied(pixels, width, height, *radius);
        }
        PostOpV2::Glow {
            threshold,
            softness,
            radius,
            intensity,
            tint,
        } => apply_glow(
            pixels, width, height, *threshold, *softness, *radius, *intensity, *tint,
        ),
        PostOpV2::HazeFlare {
            strength,
            reflection,
            tint_r,
            tint_g,
            tint_b,
            spillage,
            softness,
            reach,
            exposure,
            reflection_exposure,
        } => apply_haze_flare(
            pixels,
            width,
            height,
            *strength,
            *reflection,
            [*tint_r, *tint_g, *tint_b],
            *spillage,
            *softness,
            *reach,
            *exposure,
            *reflection_exposure,
        ),
        PostOpV2::HueSaturation {
            hue,
            saturation,
            lightness,
        } => apply_hue_saturation(pixels, *hue, *saturation, *lightness),
        PostOpV2::Sharpen { amount } => apply_sharpen(pixels, width, height, *amount),
        PostOpV2::UnsharpMask {
            amount,
            radius,
            threshold,
        } => apply_unsharp_mask(pixels, width, height, *amount, *radius, *threshold),
        PostOpV2::FilmGrain { amount } => {
            apply_film_grain(pixels, width, frame_index, *amount);
        }
        PostOpV2::ChromaticAberration { strength } => {
            apply_chromatic_aberration(pixels, width, height, *strength);
        }
        PostOpV2::ZoomBlur {
            center,
            strength,
            samples,
        } => apply_zoom_blur(pixels, width, height, *center, *strength, *samples),
        PostOpV2::Swirl {
            center,
            radius,
            strength,
            angle_deg,
        } => apply_swirl(
            pixels, width, height, *center, *radius, *strength, *angle_deg,
        ),
        PostOpV2::CircularRipple {
            center,
            frequency,
            amplitude,
            phase,
            radius,
            falloff,
        } => apply_circular_ripple(
            pixels, width, height, *center, *frequency, *amplitude, *phase, *radius, *falloff,
        ),
        PostOpV2::EdgeGlow {
            color,
            threshold,
            intensity,
            radius,
        } => apply_edge_glow(
            pixels, width, height, *color, *threshold, *intensity, *radius,
        ),
        PostOpV2::ReplaceColor {
            target_color,
            new_color,
            tolerance,
            softness,
        } => apply_replace_color(
            pixels,
            width,
            height,
            *target_color,
            *new_color,
            *tolerance,
            *softness,
        ),
        PostOpV2::Pixelate { block_size } => apply_pixelate(pixels, width, height, *block_size),
        PostOpV2::SpectralMap { phase, spread, mix } => {
            apply_spectral_map(pixels, width, height, *phase, *spread, *mix)
        }
        PostOpV2::RadialRays {
            center,
            intensity,
            decay,
            samples,
            threshold,
        } => apply_radial_rays(
            pixels, width, height, *center, *intensity, *decay, *samples, *threshold,
        ),
        PostOpV2::TurbulentDisplace {
            seed,
            frequency,
            octaves,
            persistence,
            amplitude_px,
            speed,
        } => {
            apply_turbulent_displace(
                pixels,
                width,
                height,
                &TurbulentDisplaceFields {
                    seed: *seed,
                    frequency: *frequency,
                    octaves: *octaves,
                    persistence: *persistence,
                    amplitude_px: *amplitude_px,
                    speed: *speed,
                    frame_index,
                    rate,
                },
            )?;
        }
        PostOpV2::VelocityMotionBlur { .. }
        | PostOpV2::LensDistortion { .. }
        | PostOpV2::Dof { .. }
        | PostOpV2::Bloom { .. }
        | PostOpV2::Exposure { .. }
        | PostOpV2::ToneMap { .. }
        | PostOpV2::ColorGrade { .. }
        | PostOpV2::Lut3D { .. }
        | PostOpV2::Curves { .. }
        | PostOpV2::HueCurves { .. }
        | PostOpV2::HdrBloom { .. }
        | PostOpV2::CustomShader { .. } => {
            return Err(format!(
                "post operation `{}` requires the linear-HDR accumulation buffer",
                display_post_name(post)
            ));
        }
        PostOpV2::HslQualifier {
            hue_center_deg,
            hue_range_deg,
            sat_min,
            sat_max,
            luma_min,
            luma_max,
            softness,
            matte_mode,
        } => {
            let qualifier = HslQualifier {
                hue_center_deg: *hue_center_deg,
                hue_range_deg: *hue_range_deg,
                sat_min: *sat_min,
                sat_max: *sat_max,
                luma_min: *luma_min,
                luma_max: *luma_max,
                softness: *softness,
            };
            qualifier.validate()?;
            for pixel in pixels.iter_mut() {
                let alpha = pixel[3].clamp(0.0, 1.0);
                if alpha <= 1.0e-12 {
                    pixel[0] = 0.0;
                    pixel[1] = 0.0;
                    pixel[2] = 0.0;
                    pixel[3] = 0.0;
                    continue;
                }
                let straight = [
                    (pixel[0] / alpha).clamp(0.0, 1.0),
                    (pixel[1] / alpha).clamp(0.0, 1.0),
                    (pixel[2] / alpha).clamp(0.0, 1.0),
                ];
                let key = hsl_qualifier_key(straight, &qualifier);
                let luma = 0.2126 * straight[0] + 0.7152 * straight[1] + 0.0722 * straight[2];
                let matte = crate::color::apply_qualifier_matte(*matte_mode, key, luma, alpha);
                pixel[0] = (straight[0] * matte).clamp(0.0, 1.0);
                pixel[1] = (straight[1] * matte).clamp(0.0, 1.0);
                pixel[2] = (straight[2] * matte).clamp(0.0, 1.0);
                pixel[3] = matte.clamp(0.0, 1.0);
            }
        }
    }
    Ok(())
}

fn display_post_name(post: &PostOpV2) -> &'static str {
    match post {
        PostOpV2::Invert { .. } => "invert",
        PostOpV2::GaussianBlur { .. } => "gaussian_blur",
        PostOpV2::Glow { .. } => "glow",
        PostOpV2::HazeFlare { .. } => "haze_flare",
        PostOpV2::HueSaturation { .. } => "hue_saturation",
        PostOpV2::Sharpen { .. } => "sharpen",
        PostOpV2::UnsharpMask { .. } => "unsharp_mask",
        PostOpV2::VelocityMotionBlur { .. } => "velocity_motion_blur",
        PostOpV2::Dof { .. } => "dof",
        PostOpV2::Bloom { .. } => "bloom",
        PostOpV2::Exposure { .. } => "exposure",
        PostOpV2::ToneMap { .. } => "tone_map",
        PostOpV2::ColorGrade { .. } => "color_grade",
        PostOpV2::Lut3D { .. } => "lut3d",
        PostOpV2::Curves { .. } => "curves",
        PostOpV2::HueCurves { .. } => "hue_curves",
        PostOpV2::HslQualifier { .. } => "hsl_qualifier",
        PostOpV2::FilmGrain { .. } => "film_grain",
        PostOpV2::ChromaticAberration { .. } => "chromatic_aberration",
        PostOpV2::LensDistortion { .. } => "lens_distortion",
        PostOpV2::TurbulentDisplace { .. } => "turbulent_displace",
        PostOpV2::HdrBloom { .. } => "hdr_bloom",
        PostOpV2::CustomShader { .. } => "custom_shader",
        PostOpV2::ZoomBlur { .. } => "zoom_blur",
        PostOpV2::Swirl { .. } => "swirl",
        PostOpV2::CircularRipple { .. } => "circular_ripple",
        PostOpV2::EdgeGlow { .. } => "edge_glow",
        PostOpV2::ReplaceColor { .. } => "replace_color",
        PostOpV2::Pixelate { .. } => "pixelate",
        PostOpV2::SpectralMap { .. } => "spectral_map",
        PostOpV2::RadialRays { .. } => "radial_rays",
    }
}

/// Linear-HDR framebuffer with per-pixel linear view-space depth.
#[derive(Debug, Clone, PartialEq)]
pub struct HdrBuffer {
    /// Buffer width in pixels.
    pub width: usize,
    /// Buffer height in pixels.
    pub height: usize,
    /// Row-major linear premultiplied RGBA pixels.
    pub rgba: Vec<[f64; 4]>,
    /// Row-major linear view-space depth.
    pub depth: Vec<f64>,
}

impl HdrBuffer {
    /// Creates a transparent black HDR buffer with infinite depth.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        let len = width.saturating_mul(height);
        Self {
            width,
            height,
            rgba: vec![[0.0; 4]; len],
            depth: vec![f64::INFINITY; len],
        }
    }
}

/// Converts premultiplied display-space sRGB RGBA plus depth into linear HDR
/// composited over `background_srgb`.
#[must_use]
pub fn display_rgba_to_hdr(
    width: usize,
    height: usize,
    premultiplied_srgb: &[[f64; 4]],
    depth: &[f64],
    background_srgb: [f64; 3],
) -> HdrBuffer {
    let background = srgb_rgb_to_linear(background_srgb);
    let mut rgba = Vec::with_capacity(width.saturating_mul(height));
    for pixel in premultiplied_srgb {
        let alpha = pixel[3].clamp(0.0, 1.0);
        let mut out = [0.0_f64; 4];
        if alpha > 1.0e-12 {
            for channel in 0..3 {
                let straight = (pixel[channel] / alpha).clamp(0.0, 1.0);
                let linear_premul = srgb_to_linear(straight) * alpha;
                out[channel] = linear_premul + background[channel] * (1.0 - alpha);
            }
        } else {
            out[..3].copy_from_slice(&background);
        }
        out[3] = 1.0;
        rgba.push(out);
    }
    HdrBuffer {
        width,
        height,
        rgba,
        depth: depth.to_vec(),
    }
}

/// Nearest-neighbor-center autofocus on a deterministic center window.
#[must_use]
pub fn autofocus_center_depth(width: usize, height: usize, depth: &[f64]) -> Option<f64> {
    if width == 0 || height == 0 {
        return None;
    }
    let expected = width.checked_mul(height)?;
    if depth.len() != expected {
        return None;
    }
    let window_width = width.div_ceil(AF_CENTER_WINDOW_DIVISOR).max(1).min(width);
    let window_height = height.div_ceil(AF_CENTER_WINDOW_DIVISOR).max(1).min(height);
    let x0 = width.saturating_sub(window_width) / 2;
    let y0 = height.saturating_sub(window_height) / 2;
    let mut best: Option<f64> = None;
    for y in y0..y0 + window_height {
        for x in x0..x0 + window_width {
            let z = depth[y * width + x];
            if z.is_finite() && z > 0.0 {
                best = Some(best.map_or(z, |current| current.min(z)));
            }
        }
    }
    best
}

fn thin_lens_coc_mm(focal_length_mm: f64, f_stop: f64, focus_distance: f64, z: f64) -> f64 {
    let denominator = f_stop * (focus_distance - focal_length_mm);
    if denominator.abs() <= 1.0e-15 || focal_length_mm <= 0.0 || z <= 0.0 {
        return 0.0;
    }
    let lens_term = (focal_length_mm * focal_length_mm) / denominator;
    let depth_term = if z.is_finite() {
        (z - focus_distance).abs() / z
    } else {
        1.0
    };
    (depth_term * lens_term).abs()
}

fn coc_mm_to_pixels(coc_mm: f64, image_width: usize, sensor_width_mm: f64) -> f64 {
    if sensor_width_mm <= 0.0 || image_width == 0 {
        return 0.0;
    }
    coc_mm * image_width as f64 / sensor_width_mm
}

fn bilinear_rgba(source: &[[f64; 4]], width: usize, height: usize, sx: f64, sy: f64) -> [f64; 4] {
    let fx = (sx - 0.5).clamp(0.0, width.saturating_sub(1) as f64);
    let fy = (sy - 0.5).clamp(0.0, height.saturating_sub(1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;
    let p00 = source[y0 * width + x0];
    let p10 = source[y0 * width + x1];
    let p01 = source[y1 * width + x0];
    let p11 = source[y1 * width + x1];
    let mut out = [0.0_f64; 4];
    for channel in 0..4 {
        let top = p00[channel] * (1.0 - tx) + p10[channel] * tx;
        let bottom = p01[channel] * (1.0 - tx) + p11[channel] * tx;
        out[channel] = top * (1.0 - ty) + bottom * ty;
    }
    out
}

/// Applies depth-aware thin-lens gather bokeh to a linear-HDR buffer.
#[allow(clippy::too_many_arguments)]
pub fn apply_dof_hdr(
    buffer: &mut HdrBuffer,
    focal_length_mm: f64,
    sensor_width_mm: f64,
    f_stop: f64,
    max_coc_px: f64,
    focus_distance: Option<f64>,
) -> Result<(), String> {
    if buffer.width == 0 || buffer.height == 0 || max_coc_px <= 0.0 {
        return Ok(());
    }
    let focus_distance = match focus_distance {
        Some(value) => value,
        None => match autofocus_center_depth(buffer.width, buffer.height, &buffer.depth) {
            Some(value) => value,
            None => return Ok(()),
        },
    };
    if !focus_distance.is_finite() || focus_distance <= focal_length_mm {
        return Err(format!(
            "dof focus_distance must be finite and > focal_length_mm ({focal_length_mm}), found {focus_distance}"
        ));
    }
    let width = buffer.width;
    let height = buffer.height;
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| "dof buffer dimensions overflow".to_string())?;
    if buffer.rgba.len() != expected || buffer.depth.len() != expected {
        return Err("dof buffer length does not match width*height".to_string());
    }
    let coc_px = |z: f64| -> f64 {
        if z.is_finite() && z > 0.0 {
            let mm = thin_lens_coc_mm(focal_length_mm, f_stop, focus_distance, z);
            coc_mm_to_pixels(mm, width, sensor_width_mm)
                .abs()
                .min(max_coc_px)
        } else {
            let infinite = thin_lens_coc_mm(focal_length_mm, f_stop, focus_distance, f64::INFINITY);
            coc_mm_to_pixels(infinite, width, sensor_width_mm)
                .abs()
                .min(max_coc_px)
        }
    };
    let mut coc = Vec::with_capacity(expected);
    let mut any_blur = false;
    for &depth in &buffer.depth {
        let radius = coc_px(depth);
        if radius >= 0.5 {
            any_blur = true;
        }
        coc.push(radius);
    }
    if !any_blur {
        return Ok(());
    }
    // Foreground-bleed reach: every pixel gathers within a search radius that
    // covers the largest CoC anywhere within `max_coc_px`, so nearer
    // out-of-focus silhouettes can bleed softly over sharper background
    // without hard cutouts. Implemented as an exact separable max filter (two
    // passes) mirrored by the GPU DOF prepass.
    let half = (max_coc_px.ceil().max(0.0) as usize).min(width.max(height));
    let mut reach_h = vec![0.0_f64; expected];
    for y in 0..height {
        for x in 0..width {
            let mut best = 0.0_f64;
            let x0 = x.saturating_sub(half);
            let x1 = (x + half).min(width - 1);
            for sx in x0..=x1 {
                best = best.max(coc[y * width + sx]);
            }
            reach_h[y * width + x] = best;
        }
    }
    let mut reach = vec![0.0_f64; expected];
    for y in 0..height {
        let y0 = y.saturating_sub(half);
        let y1 = (y + half).min(height - 1);
        for x in 0..width {
            let mut best = 0.0_f64;
            for sy in y0..=y1 {
                best = best.max(reach_h[sy * width + x]);
            }
            reach[y * width + x] = best;
        }
    }
    let source = buffer.rgba.clone();
    let mut output = source.clone();
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let center_radius = coc[index];
            let gather_radius = center_radius.max(reach[index]);
            if gather_radius < 0.5 {
                continue;
            }
            let taps: usize = if gather_radius < 2.0 {
                8
            } else if gather_radius < 6.0 {
                16
            } else {
                32
            };
            let center_depth = buffer.depth[index];
            let center_sharp = center_radius < 0.5;
            let mut acc = [0.0_f64; 4];
            let mut weight_sum = 0.0;
            for channel in 0..4 {
                acc[channel] += source[index][channel];
            }
            weight_sum += 1.0;
            for k in 0..taps {
                let fraction = (k as f64 + 0.5) / taps as f64;
                let tap_radius = gather_radius * sqrt_f64(fraction);
                let (sin_t, cos_t) = sin_cos_rad(k as f64 * GOLDEN_ANGLE);
                let sx = x as f64 + tap_radius * cos_t;
                let sy = y as f64 + tap_radius * sin_t;
                let neighbor_x = sx.floor().clamp(0.0, (width - 1) as f64) as usize;
                let neighbor_y = sy.floor().clamp(0.0, (height - 1) as f64) as usize;
                let neighbor_index = neighbor_y * width + neighbor_x;
                let neighbor_radius = coc[neighbor_index];
                let neighbor_depth = buffer.depth[neighbor_index];
                let depth_rel = relative_depth(neighbor_depth, center_depth);
                let weight = if center_sharp {
                    // A sharp center only accepts spill from strictly nearer
                    // out-of-focus foreground whose own CoC disk reaches it.
                    if depth_rel < 0 && neighbor_radius > 0.0 {
                        (1.0 - tap_radius / neighbor_radius.max(1.0e-6)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else if depth_rel < 0 {
                    // Nearby foreground bleeds softly over the blurred center.
                    if neighbor_radius > 0.0 {
                        (1.0 - tap_radius / neighbor_radius.max(1.0e-6)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else if depth_rel > 0 {
                    // Farther background contributes only through its own CoC.
                    (neighbor_radius / tap_radius.max(1.0e-6)).clamp(0.0, 1.0)
                } else {
                    (neighbor_radius / tap_radius.max(1.0e-6)).clamp(0.05, 1.0)
                };
                if weight > 0.0 {
                    let sample = bilinear_rgba(&source, width, height, sx, sy);
                    for channel in 0..4 {
                        acc[channel] += sample[channel] * weight;
                    }
                    weight_sum += weight;
                }
            }
            if weight_sum > 0.0 {
                for channel in 0..4 {
                    output[index][channel] = acc[channel] / weight_sum;
                }
            }
        }
    }
    buffer.rgba = output;
    Ok(())
}

fn relative_depth(neighbor: f64, center: f64) -> i8 {
    if neighbor.is_finite() && center.is_finite() {
        if neighbor > center + 1.0e-3 {
            1
        } else if neighbor < center - 1.0e-3 {
            -1
        } else {
            0
        }
    } else if neighbor.is_infinite() && center.is_finite() {
        1
    } else if neighbor.is_finite() && center.is_infinite() {
        -1
    } else {
        0
    }
}

/// Applies single-pass velocity-buffer motion blur to a linear-HDR buffer.
///
/// `velocity` stores per-pixel screen-space velocity in pixels per frame. The
/// blur vector is the velocity scaled by `shutter_angle_deg / 360.0`, sampled
/// over the shutter interval `[phase_deg, phase_deg + shutter_angle_deg]`
/// relative to frame center. A zero-velocity frame is returned bit-identically.
#[allow(clippy::too_many_arguments)]
pub fn apply_velocity_motion_blur_hdr(
    buffer: &mut HdrBuffer,
    velocity: &[[f64; 2]],
    shutter_angle_deg: f64,
    phase_deg: f64,
) -> Result<(), String> {
    if !shutter_angle_deg.is_finite() || shutter_angle_deg <= 0.0 || shutter_angle_deg > 360.0 {
        return Err(format!(
            "velocity_motion_blur shutter_angle_deg must be finite and within (0, 360], found {shutter_angle_deg}"
        ));
    }
    if !phase_deg.is_finite() {
        return Err(format!(
            "velocity_motion_blur phase_deg must be finite, found {phase_deg}"
        ));
    }
    let width = buffer.width;
    let height = buffer.height;
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| "motion blur buffer dimensions overflow".to_string())?;
    if buffer.rgba.len() != expected {
        return Err("motion blur buffer length does not match width*height".to_string());
    }
    if velocity.len() != expected {
        return Err(format!(
            "velocity buffer length {} does not match width*height {expected}",
            velocity.len()
        ));
    }
    let angle = shutter_angle_deg / 360.0;
    let phase = phase_deg / 360.0;
    let any_motion = velocity
        .iter()
        .any(|value| (value[0] * angle).abs() > 1.0e-6 || (value[1] * angle).abs() > 1.0e-6);
    if !any_motion || width == 0 || height == 0 {
        return Ok(());
    }
    let source = buffer.rgba.clone();
    let mut output = source.clone();
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let vx = velocity[index][0];
            let vy = velocity[index][1];
            let blur_len = ((vx * angle).powi(2) + (vy * angle).powi(2)).sqrt();
            if blur_len <= 1.0e-6 {
                continue;
            }
            let taps: usize = if blur_len < 2.0 {
                8
            } else if blur_len < 8.0 {
                16
            } else {
                32
            };
            let mut acc = [0.0_f64; 4];
            for k in 0..taps {
                let s = phase + (k as f64 + 0.5) / taps as f64 * angle;
                let sx = x as f64 + 0.5 - vx * s;
                let sy = y as f64 + 0.5 - vy * s;
                let sample = bilinear_rgba(&source, width, height, sx, sy);
                for channel in 0..4 {
                    acc[channel] += sample[channel];
                }
            }
            for channel in 0..4 {
                output[index][channel] = acc[channel] / taps as f64;
            }
        }
    }
    buffer.rgba = output;
    Ok(())
}

struct OpticalPlane {
    width: usize,
    height: usize,
    pixels: Vec<[f64; 4]>,
}

fn linear_gaussian_kernel(sigma: f64) -> Vec<f64> {
    if !sigma.is_finite() || sigma <= 1.0e-9 {
        return vec![1.0];
    }
    let half = ((3.0 * sigma).ceil()).clamp(1.0, 128.0) as i64;
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut kernel = Vec::with_capacity((half * 2 + 1) as usize);
    let mut sum = 0.0;
    for i in -half..=half {
        let x = i as f64;
        let weight = exp_f64(-(x * x) * inv2s2);
        kernel.push(weight);
        sum += weight;
    }
    if sum > 0.0 {
        for weight in &mut kernel {
            *weight /= sum;
        }
    }
    kernel
}

fn plane_from_bright_pass(buffer: &HdrBuffer, threshold: f64, soft_knee: f64) -> OpticalPlane {
    let mut pixels = Vec::with_capacity(buffer.rgba.len());
    let knee = soft_knee;
    for pixel in &buffer.rgba {
        let rgb = [pixel[0], pixel[1], pixel[2]];
        let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        let factor = if knee > 1.0e-12 {
            if luma <= threshold - knee {
                0.0
            } else if luma < threshold + knee {
                let soft = luma - threshold + knee;
                let contribution = soft * soft / (4.0 * knee);
                contribution / luma.max(1.0e-12)
            } else {
                (luma - threshold) / luma.max(1.0e-12)
            }
        } else if luma > threshold {
            (luma - threshold) / luma.max(1.0e-12)
        } else {
            0.0
        };
        pixels.push([rgb[0] * factor, rgb[1] * factor, rgb[2] * factor, 1.0]);
    }
    OpticalPlane {
        width: buffer.width,
        height: buffer.height,
        pixels,
    }
}

fn blur_plane(plane: &OpticalPlane, sigma: f64) -> OpticalPlane {
    let kernel = linear_gaussian_kernel(sigma);
    let half = (kernel.len() / 2) as i64;
    let width = plane.width;
    let height = plane.height;
    let mut temp = vec![[0.0_f64; 4]; plane.pixels.len()];
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 4];
            for (k, weight) in kernel.iter().enumerate() {
                let sx = (x as i64 + k as i64 - half).clamp(0, width as i64 - 1) as usize;
                let pixel = plane.pixels[y * width + sx];
                for channel in 0..4 {
                    acc[channel] += pixel[channel] * weight;
                }
            }
            temp[y * width + x] = acc;
        }
    }
    let mut out = vec![[0.0_f64; 4]; plane.pixels.len()];
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 4];
            for (k, weight) in kernel.iter().enumerate() {
                let sy = (y as i64 + k as i64 - half).clamp(0, height as i64 - 1) as usize;
                let pixel = temp[sy * width + x];
                for channel in 0..4 {
                    acc[channel] += pixel[channel] * weight;
                }
            }
            out[y * width + x] = acc;
        }
    }
    OpticalPlane {
        width,
        height,
        pixels: out,
    }
}

fn resample_axis_box(
    source: &[[f64; 4]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    horizontal: bool,
) -> Vec<[f64; 4]> {
    if horizontal {
        let mut out = vec![[0.0_f64; 4]; dst_w * src_h];
        let scale = src_w as f64 / dst_w.max(1) as f64;
        for y in 0..src_h {
            for x in 0..dst_w {
                let start = x as f64 * scale;
                let end = (x + 1) as f64 * scale;
                let mut acc = [0.0_f64; 4];
                let mut weight_sum = 0.0;
                let first = start.floor() as usize;
                let last = end.ceil().min(src_w as f64) as usize;
                for sx in first..last.min(src_w) {
                    let overlap = (end.min(sx as f64 + 1.0) - start.max(sx as f64)).max(0.0);
                    if overlap <= 0.0 {
                        continue;
                    }
                    let pixel = source[y * src_w + sx];
                    for channel in 0..4 {
                        acc[channel] += pixel[channel] * overlap;
                    }
                    weight_sum += overlap;
                }
                if weight_sum > 0.0 {
                    for channel in &mut acc {
                        *channel /= weight_sum;
                    }
                }
                out[y * dst_w + x] = acc;
            }
        }
        out
    } else {
        let mut out = vec![[0.0_f64; 4]; src_w * dst_w];
        let scale = src_h as f64 / dst_w.max(1) as f64;
        for y in 0..dst_w {
            let start = y as f64 * scale;
            let end = (y + 1) as f64 * scale;
            let first = start.floor() as usize;
            let last = end.ceil().min(src_h as f64) as usize;
            for x in 0..src_w {
                let mut acc = [0.0_f64; 4];
                let mut weight_sum = 0.0;
                for sy in first..last.min(src_h) {
                    let overlap = (end.min(sy as f64 + 1.0) - start.max(sy as f64)).max(0.0);
                    if overlap <= 0.0 {
                        continue;
                    }
                    let pixel = source[sy * src_w + x];
                    for channel in 0..4 {
                        acc[channel] += pixel[channel] * overlap;
                    }
                    weight_sum += overlap;
                }
                if weight_sum > 0.0 {
                    for channel in &mut acc {
                        *channel /= weight_sum;
                    }
                }
                out[y * src_w + x] = acc;
            }
        }
        out
    }
}

fn downsample_plane(plane: &OpticalPlane) -> OpticalPlane {
    let out_w = plane.width.max(1).div_ceil(2);
    let out_h = plane.height.max(1).div_ceil(2);
    let horizontal = resample_axis_box(&plane.pixels, plane.width, plane.height, out_w, true);
    let pixels = resample_axis_box(&horizontal, out_w, plane.height, out_h, false);
    OpticalPlane {
        width: out_w,
        height: out_h,
        pixels,
    }
}

fn upsample_plane(plane: &OpticalPlane, out_w: usize, out_h: usize) -> Vec<[f64; 4]> {
    let mut out = vec![[0.0_f64; 4]; out_w * out_h];
    let src_w = plane.width;
    let src_h = plane.height;
    for y in 0..out_h {
        let src_y = ((y as f64 + 0.5) * src_h as f64 / out_h as f64) - 0.5;
        for x in 0..out_w {
            let src_x = ((x as f64 + 0.5) * src_w as f64 / out_w as f64) - 0.5;
            let fx = src_x.clamp(0.0, src_w.saturating_sub(1) as f64);
            let fy = src_y.clamp(0.0, src_h.saturating_sub(1) as f64);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let y1 = (y0 + 1).min(src_h - 1);
            let tx = fx - x0 as f64;
            let ty = fy - y0 as f64;
            let p00 = plane.pixels[y0 * src_w + x0];
            let p10 = plane.pixels[y0 * src_w + x1];
            let p01 = plane.pixels[y1 * src_w + x0];
            let p11 = plane.pixels[y1 * src_w + x1];
            let mut pixel = [0.0_f64; 4];
            for channel in 0..4 {
                let top = p00[channel] * (1.0 - tx) + p10[channel] * tx;
                let bottom = p01[channel] * (1.0 - tx) + p11[channel] * tx;
                pixel[channel] = top * (1.0 - ty) + bottom * ty;
            }
            out[y * out_w + x] = pixel;
        }
    }
    out
}

/// Applies energy-conserving optical bloom/glare in linear HDR.
pub fn apply_bloom_hdr(
    buffer: &mut HdrBuffer,
    threshold: f64,
    soft_knee: f64,
    intensity: f64,
    octaves: u32,
) {
    if buffer.width == 0 || buffer.height == 0 || intensity <= 0.0 {
        return;
    }
    let full_w = buffer.width;
    let full_h = buffer.height;
    let mut levels = Vec::with_capacity(octaves as usize + 1);
    let mut current = blur_plane(&plane_from_bright_pass(buffer, threshold, soft_knee), 1.0);
    levels.push(OpticalPlane {
        width: current.width,
        height: current.height,
        pixels: current.pixels.clone(),
    });
    for _ in 0..octaves {
        let down = downsample_plane(&current);
        let blurred = blur_plane(&down, 1.0);
        current = blurred;
        levels.push(OpticalPlane {
            width: current.width,
            height: current.height,
            pixels: current.pixels.clone(),
        });
    }
    let mut weights = Vec::with_capacity(levels.len());
    let mut weight = 1.0_f64;
    let mut weight_total = 0.0_f64;
    for _ in 0..levels.len() {
        weights.push(weight);
        weight_total += weight;
        weight *= 0.5;
    }
    let expected = full_w * full_h;
    let mut bloom_full = vec![[0.0_f64; 4]; expected];
    for (level, raw_weight) in levels.iter().zip(weights.iter()) {
        let weight = raw_weight / weight_total;
        let upsampled = upsample_plane(level, full_w, full_h);
        for (acc, sample) in bloom_full.iter_mut().zip(upsampled.iter()) {
            for channel in 0..4 {
                acc[channel] += sample[channel] * weight;
            }
        }
    }
    for (dst, halo) in buffer.rgba.iter_mut().zip(bloom_full.iter()) {
        for channel in 0..3 {
            dst[channel] += halo[channel] * intensity;
        }
    }
}

/// Applies the opt-in linear-HDR `hdr_bloom` pass in linear light.
///
/// Only pixels whose maximum channel strictly exceeds `threshold` contribute
/// (`threshold > 1.0` is enforced by IR validation, so SDR content never
/// produces glare). The bright pass scales RGB by
/// `(max_channel - threshold) / max_channel`, is blurred by a separable
/// Gaussian with `sigma = radius / 2` and kernel half-width
/// `ceil(3 * sigma)` using clamped edges, and is added back scaled by
/// `intensity` while preserving the base alpha channel.
pub fn apply_hdr_bloom_hdr(buffer: &mut HdrBuffer, threshold: f64, intensity: f64, radius: f64) {
    let width = buffer.width;
    let height = buffer.height;
    if width == 0 || height == 0 || intensity <= 0.0 || !radius.is_finite() || radius <= 0.0 {
        return;
    }
    let sigma = (radius * 0.5).max(0.5);
    let half = ((sigma * 3.0).ceil() as usize).min(192);
    let mut kernel = Vec::with_capacity(half * 2 + 1);
    let mut total = 0.0_f64;
    for k in 0..=half * 2 {
        let offset = k as f64 - half as f64;
        let weight = exp_f64(-0.5 * (offset / sigma) * (offset / sigma));
        kernel.push(weight);
        total += weight;
    }
    if total > 0.0 {
        for weight in &mut kernel {
            *weight /= total;
        }
    }
    let pixels = width * height;
    let mut bright = vec![[0.0_f64; 3]; pixels];
    for (src, dst) in buffer.rgba.iter().zip(bright.iter_mut()) {
        let max_channel = src[0].max(src[1]).max(src[2]).max(0.0);
        if max_channel > threshold {
            let scale = (max_channel - threshold) / max_channel;
            *dst = [src[0] * scale, src[1] * scale, src[2] * scale];
        }
    }
    let mut temp = vec![[0.0_f64; 3]; pixels];
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 3];
            for (k, weight) in kernel.iter().enumerate() {
                let sx = (x as i64 + k as i64 - half as i64).clamp(0, width as i64 - 1) as usize;
                let pixel = bright[y * width + sx];
                acc[0] += pixel[0] * weight;
                acc[1] += pixel[1] * weight;
                acc[2] += pixel[2] * weight;
            }
            temp[y * width + x] = acc;
        }
    }
    let mut blurred = vec![[0.0_f64; 3]; pixels];
    for y in 0..height {
        for x in 0..width {
            let mut acc = [0.0_f64; 3];
            for (k, weight) in kernel.iter().enumerate() {
                let sy = (y as i64 + k as i64 - half as i64).clamp(0, height as i64 - 1) as usize;
                let pixel = temp[sy * width + x];
                acc[0] += pixel[0] * weight;
                acc[1] += pixel[1] * weight;
                acc[2] += pixel[2] * weight;
            }
            blurred[y * width + x] = acc;
        }
    }
    for (dst, halo) in buffer.rgba.iter_mut().zip(blurred.iter()) {
        dst[0] += halo[0] * intensity;
        dst[1] += halo[1] * intensity;
        dst[2] += halo[2] * intensity;
    }
}

/// Multiplies RGB channels of a linear-HDR buffer by `2^ev`.
pub fn apply_exposure(buffer: &mut HdrBuffer, ev: f64) {
    let scale = pow_f64(2.0, ev);
    for pixel in &mut buffer.rgba {
        for channel in &mut pixel[..3] {
            *channel *= scale;
        }
    }
}

fn reinhard_channel(x: f64) -> f64 {
    let x = x.max(0.0);
    if !x.is_finite() {
        return 1.0;
    }
    x / (1.0 + x)
}

fn aces_filmic_channel(x: f64) -> f64 {
    const A: f64 = 2.51;
    const B: f64 = 0.03;
    const C: f64 = 2.43;
    const D: f64 = 0.59;
    const E: f64 = 0.14;
    let x = x.max(0.0);
    if !x.is_finite() {
        return 1.0;
    }
    let mapped = (x * (A * x + B)) / (x * (C * x + D) + E);
    mapped.clamp(0.0, 1.0)
}

const AGX_INSET: [[f64; 3]; 3] = [
    [0.842_479_062_253_094, 0.078_433_6, 0.079_223_745_147_764_3],
    [
        0.042_328_242_261_012_3,
        0.878_468_636_469_772,
        0.079_166_127_460_543_4,
    ],
    [0.042_375_654_905_705_1, 0.078_433_6, 0.879_142_973_793_104],
];

const AGX_OUTSET: [[f64; 3]; 3] = [
    [
        1.196_879_005_120_17,
        -0.098_020_881_140_136_8,
        -0.099_029_744_079_720_5,
    ],
    [
        -0.052_896_851_757_456_2,
        1.151_903_129_904_17,
        -0.098_961_176_844_843_3,
    ],
    [
        -0.052_971_635_514_443_8,
        -0.098_043_450_117_124_1,
        1.151_073_672_641_16,
    ],
];

const AGX_MIN_EV: f64 = -12.473_93;
const AGX_MAX_EV: f64 = 4.026_069;

fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn agx_rgb(rgb: [f64; 3]) -> [f64; 3] {
    let inset = mat3_mul_vec(AGX_INSET, rgb.map(|v| v.max(0.0)));
    let mut encoded = [0.0_f64; 3];
    for channel in 0..3 {
        let safe = inset[channel].max(1.0e-10);
        let log_c = ln_f64(safe) / LN2;
        let normalized = ((log_c - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV)).clamp(0.0, 1.0);
        encoded[channel] = normalized * normalized * (3.0 - 2.0 * normalized);
    }
    let outset = mat3_mul_vec(AGX_OUTSET, encoded);
    [
        outset[0].clamp(0.0, 1.0),
        outset[1].clamp(0.0, 1.0),
        outset[2].clamp(0.0, 1.0),
    ]
}

fn tone_map_rgb(mode: ToneMapMode, rgb: [f64; 3]) -> [f64; 3] {
    match mode {
        ToneMapMode::None => rgb.map(|value| {
            if value.is_finite() {
                value.clamp(0.0, 1.0)
            } else if value.is_sign_positive() {
                1.0
            } else {
                0.0
            }
        }),
        ToneMapMode::Reinhard => rgb.map(reinhard_channel),
        ToneMapMode::AcesFilmic => rgb.map(aces_filmic_channel),
        ToneMapMode::Agx => agx_rgb(rgb),
    }
}

/// Applies exact linear-light Lift / Gamma / Gain / Offset primary color
/// wheels to every RGB pixel of a linear-HDR buffer.
///
/// Per channel: `v = max(0, x * (1 - lift) + lift)`,
/// `v = v^(1 / gamma)` (gamma > 0), `out = v * gain + offset` (gain >= 0).
/// Alpha is preserved.
pub fn apply_color_grade_hdr(
    buffer: &mut HdrBuffer,
    lift: [f64; 3],
    gamma: [f64; 3],
    gain: [f64; 3],
    offset: [f64; 3],
) {
    for pixel in &mut buffer.rgba {
        for channel in 0..3 {
            let x = pixel[channel];
            let lifted = x * (1.0 - lift[channel]) + lift[channel];
            let nonneg = lifted.max(0.0);
            let shaped = if (gamma[channel] - 1.0).abs() <= 1.0e-12 {
                nonneg
            } else {
                pow_f64(nonneg, 1.0 / gamma[channel])
            };
            pixel[channel] = shaped * gain[channel] + offset[channel];
        }
    }
}

/// Applies a linear-light 3D LUT with deterministic trilinear interpolation
/// and a linear mix strength to every RGB pixel of a linear-HDR buffer.
pub fn apply_lut3d_hdr(buffer: &mut HdrBuffer, lut: &Lut3DV2, strength: f64) -> Result<(), String> {
    apply_lut3d_hdr_with_interpolation(buffer, lut, strength, LutInterpolation::Trilinear)
}

/// Applies a linear-light 3D LUT with an explicit interpolation kernel.
pub fn apply_lut3d_hdr_with_interpolation(
    buffer: &mut HdrBuffer,
    lut: &Lut3DV2,
    strength: f64,
    interpolation: LutInterpolation,
) -> Result<(), String> {
    for pixel in &mut buffer.rgba {
        let input = [pixel[0], pixel[1], pixel[2]];
        let mapped = lut
            .sample_with(interpolation, input)
            .map_err(|error| format!("lut3d {}: {}", lut.id, error.message))?;
        for channel in 0..3 {
            pixel[channel] = input[channel] + (mapped[channel] - input[channel]) * strength;
        }
    }
    Ok(())
}

/// Applies linear-light Hue-vs-Sat and Hue-vs-Hue parametric curves.
///
/// Uses the straight (un-premultiplied) linear RGB of each pixel, rotates hue
/// by the Hue-vs-Hue curve offset (`turns * 360` degrees) using the same 3x3
/// matrix as `HueSaturation`, then scales saturation around the rotated
/// Rec.709 luma by the Hue-vs-Sat multiplier.
pub fn apply_hue_curves_hdr(buffer: &mut HdrBuffer, curve: &HueCurveLutV2) -> Result<(), String> {
    let sat_table: Vec<f64> = curve.values.iter().map(|entry| entry[0]).collect();
    let hue_table: Vec<f64> = curve.values.iter().map(|entry| entry[1]).collect();
    for pixel in &mut buffer.rgba {
        let alpha = pixel[3].clamp(0.0, 1.0);
        if alpha <= 1.0e-12 {
            continue;
        }
        let rgb = [
            (pixel[0] / alpha).max(0.0),
            (pixel[1] / alpha).max(0.0),
            (pixel[2] / alpha).max(0.0),
        ];
        let (hue, _sat) = crate::color::hsl_hue_saturation(rgb);
        let h_frac = hue / 360.0;
        let sat_mul = sample_curve_table(&sat_table, h_frac);
        let hue_shift_deg = sample_curve_table(&hue_table, h_frac) * 360.0;
        let (s, c) = sin_cos_deg(hue_shift_deg);
        let rot = [
            (0.299 + 0.701 * c + 0.168 * s) * rgb[0]
                + (0.587 - 0.587 * c + 0.330 * s) * rgb[1]
                + (0.114 - 0.114 * c - 0.497 * s) * rgb[2],
            (0.299 - 0.299 * c - 0.328 * s) * rgb[0]
                + (0.587 + 0.413 * c + 0.035 * s) * rgb[1]
                + (0.114 - 0.114 * c + 0.292 * s) * rgb[2],
            (0.299 - 0.300 * c + 1.250 * s) * rgb[0]
                + (0.587 - 0.588 * c - 1.050 * s) * rgb[1]
                + (0.114 + 0.886 * c - 0.203 * s) * rgb[2],
        ];
        let luma = 0.2126 * rot[0] + 0.7152 * rot[1] + 0.0722 * rot[2];
        let out = [
            (luma + (rot[0] - luma) * sat_mul).clamp(0.0, 1.0),
            (luma + (rot[1] - luma) * sat_mul).clamp(0.0, 1.0),
            (luma + (rot[2] - luma) * sat_mul).clamp(0.0, 1.0),
        ];
        pixel[0] = out[0] * alpha;
        pixel[1] = out[1] * alpha;
        pixel[2] = out[2] * alpha;
    }
    Ok(())
}

/// Applies a baked linear-light 1D RGB and Luma curve LUT to every RGB pixel
/// of a linear-HDR buffer.
///
/// RGB channels are mapped through their baked channel curves first; the
/// resulting Rec.709 linear luminance is mapped through the luma curve and
/// RGB is scaled by `mapped_luma / luma` (or set to neutral `mapped_luma` when
/// `luma <= 1e-12`).
pub fn apply_curves_hdr(
    buffer: &mut HdrBuffer,
    curve: &CurveLutV2,
    apply_luma: bool,
) -> Result<(), String> {
    for pixel in &mut buffer.rgba {
        let input = [pixel[0], pixel[1], pixel[2]];
        let rgb = curve
            .sample_rgb(input)
            .map_err(|error| format!("curves {}: {}", curve.id, error.message))?;
        if !apply_luma {
            pixel[0] = rgb[0];
            pixel[1] = rgb[1];
            pixel[2] = rgb[2];
            continue;
        }
        let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        let mapped_luma = curve
            .sample_luma(luma)
            .map_err(|error| format!("curves {}: {}", curve.id, error.message))?;
        if luma > 1.0e-12 {
            let scale = mapped_luma / luma;
            pixel[0] = rgb[0] * scale;
            pixel[1] = rgb[1] * scale;
            pixel[2] = rgb[2] * scale;
        } else {
            pixel[0] = mapped_luma;
            pixel[1] = mapped_luma;
            pixel[2] = mapped_luma;
        }
    }
    Ok(())
}

/// Tone-maps a linear-HDR buffer to sRGB-encoded normalized RGB.
#[must_use]
pub fn tonemap_hdr_to_srgb(buffer: &HdrBuffer, mode: ToneMapMode) -> Vec<[f64; 3]> {
    buffer
        .rgba
        .iter()
        .map(|pixel| linear_rgb_to_srgb(tone_map_rgb(mode, [pixel[0], pixel[1], pixel[2]])))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_plane_scene() -> HdrBuffer {
        let width = 64_usize;
        let height = 16_usize;
        let mut hdr = HdrBuffer::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                if x < 32 {
                    // Near, strongly out-of-focus foreground card.
                    hdr.depth[index] = 500.0;
                    hdr.rgba[index] = [1.0, 0.0, 0.0, 1.0];
                } else {
                    // Sharp background card exactly at the focus distance.
                    hdr.depth[index] = 3000.0;
                    hdr.rgba[index] = [0.0, 0.0, 1.0, 1.0];
                }
            }
        }
        hdr
    }

    #[test]
    fn dof_foreground_bleed_softens_background_edge_without_hard_cutout()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut hdr = two_plane_scene();
        let before = hdr.clone();
        // 85 mm f/1.4 at 3000 focus gives the foreground card a clamped 8 px
        // CoC while the background plane sits exactly in focus.
        apply_dof_hdr(&mut hdr, 85.0, 36.0, 1.4, 8.0, Some(3000.0))?;
        let red = |x: usize| hdr.rgba[8 * 64 + x][0];
        let blue = |x: usize| hdr.rgba[8 * 64 + x][2];
        // Background pixel immediately next to the foreground silhouette
        // receives foreground red bleed instead of a hard blue cutout.
        assert!(
            red(32) > 0.05,
            "background pixel at the foreground edge must receive bleed, got red={}",
            red(32)
        );
        assert!(
            blue(32) < 0.999,
            "background edge must soften toward foreground"
        );
        // Bleed falls off monotonically away from the silhouette.
        let mut previous = red(32);
        for x in 33..48 {
            let current = red(x);
            assert!(
                current <= previous + 1.0e-9,
                "bleed must fall off monotonically at x={x}: {current} > {previous}"
            );
            previous = current;
        }
        // Multiple intermediate columns produce a soft transition, never a
        // single hard step.
        let softened = (32..64)
            .filter(|x| red(*x) > 0.01 && red(*x) < 0.99)
            .count();
        assert!(
            softened >= 2,
            "foreground bleed must soften multiple background columns, got {softened}"
        );
        // Far background and the focused interior stay untouched.
        assert_eq!(red(63), 0.0);
        assert_eq!(blue(63), 1.0);
        for x in 0..20 {
            assert_eq!(hdr.rgba[8 * 64 + x], before.rgba[8 * 64 + x]);
        }
        Ok(())
    }

    #[test]
    fn dof_stationary_card_blurs_monotonically_as_focus_diverges()
    -> Result<(), Box<dyn std::error::Error>> {
        let width = 64_usize;
        let height = 16_usize;
        let mut peaks = Vec::new();
        let mut spreads = Vec::new();
        for focus in [80.0_f64, 93.333_333, 106.666_667, 120.0] {
            let mut hdr = HdrBuffer::new(width, height);
            // Uniform depth plane (card + background at the same depth) so the
            // only variable is the divergence between focus and the card depth.
            for y in 0..height {
                for x in 0..width {
                    let index = y * width + x;
                    hdr.depth[index] = 80.0;
                    hdr.rgba[index] = if (28..36).contains(&x) && (4..12).contains(&y) {
                        [1.0, 1.0, 1.0, 1.0]
                    } else {
                        [0.0, 0.0, 0.0, 1.0]
                    };
                }
            }
            apply_dof_hdr(&mut hdr, 35.0, 36.0, 1.4, 10.0, Some(focus))?;
            let peak = hdr
                .rgba
                .iter()
                .map(|pixel| pixel[0])
                .fold(0.0_f64, f64::max);
            let spread = hdr.rgba.iter().filter(|pixel| pixel[0] > 1.0e-6).count();
            peaks.push(peak);
            spreads.push(spread);
        }
        assert!(peaks[0] > 0.99, "focused card must stay sharp: {peaks:?}");
        for pair in peaks.windows(2) {
            assert!(
                pair[0] > pair[1],
                "peak must decrease monotonically as focus diverges: {peaks:?}"
            );
        }
        for pair in spreads.windows(2) {
            assert!(
                pair[0] <= pair[1],
                "blur support must not shrink as focus diverges: {spreads:?}"
            );
        }
        assert!(
            spreads[3] > spreads[0],
            "defocused card must spread beyond its sharp footprint: {spreads:?}"
        );
        Ok(())
    }

    #[test]
    fn dof_focus_plane_is_bit_identical_when_no_pixel_blurs()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut hdr = HdrBuffer::new(16, 16);
        hdr.rgba.fill([0.25, 0.5, 0.75, 1.0]);
        hdr.depth.fill(1000.0);
        let before = hdr.clone();
        apply_dof_hdr(&mut hdr, 35.0, 36.0, 5.6, 4.0, Some(1000.0))?;
        assert_eq!(hdr, before);
        Ok(())
    }

    #[test]
    fn color_grade_linear_math_is_exact_and_identity_preserving() {
        let mut hdr = HdrBuffer::new(4, 1);
        hdr.rgba[0] = [0.0, 0.25, 0.5, 1.0];
        hdr.rgba[1] = [1.0, 2.0, 0.0, 1.0];
        let identity = hdr.clone();
        apply_color_grade_hdr(&mut hdr, [0.0; 3], [1.0; 3], [1.0; 3], [0.0; 3]);
        assert_eq!(hdr.rgba, identity.rgba);

        let mut graded = HdrBuffer::new(1, 1);
        graded.rgba[0] = [0.0, 0.25, 0.5, 1.0];
        apply_color_grade_hdr(
            &mut graded,
            [0.1, 0.2, 0.0],
            [1.0, 2.0, 0.5],
            [1.0, 1.0, 2.0],
            [0.05, -0.1, 0.25],
        );
        // channel 0: lifted = 0.0*(1-0.1)+0.1 = 0.1; gamma 1; *1 + 0.05 = 0.15
        assert!((graded.rgba[0][0] - 0.15).abs() < 1e-12);
        // channel 1: lifted = 0.25*(1-0.2)+0.2 = 0.4; gamma 2 -> sqrt(0.4); *1 - 0.1
        let expected_g = sqrt_f64(0.4) - 0.1;
        assert!((graded.rgba[0][1] - expected_g).abs() < 1e-12);
        // channel 2: lifted = 0.5; gamma 0.5 -> 0.25; *2 + 0.25 = 0.75
        assert!((graded.rgba[0][2] - 0.75).abs() < 1e-12);
    }

    #[test]
    fn lut3d_identity_and_warm_grade_behave_deterministically() -> Result<(), String> {
        let identity_values: Vec<[f64; 3]> = (0..2)
            .flat_map(|b| {
                (0..2).flat_map(move |g| (0..2).map(move |r| [r as f64, g as f64, b as f64]))
            })
            .collect();
        let identity = Lut3DV2::new(0, 2, [0.0; 3], [1.0; 3], identity_values)
            .map_err(|error| error.to_string())?;
        let mut hdr = HdrBuffer::new(3, 1);
        hdr.rgba[0] = [0.0, 0.0, 0.0, 1.0];
        hdr.rgba[1] = [0.25, 0.5, 0.75, 1.0];
        hdr.rgba[2] = [1.0, 1.0, 1.0, 1.0];
        let before = hdr.clone();
        apply_lut3d_hdr(&mut hdr, &identity, 1.0)?;
        for (a, b) in hdr.rgba.iter().zip(before.rgba.iter()) {
            for channel in 0..3 {
                assert!((a[channel] - b[channel]).abs() < 1e-12);
            }
        }

        // Warm LUT: red scaled 1.2, blue scaled 0.5.
        let warm_values: Vec<[f64; 3]> = identity
            .values
            .iter()
            .map(|v| [v[0] * 1.2, v[1], v[2] * 0.5])
            .collect();
        let warm = Lut3DV2::new(0, 2, [0.0; 3], [1.0; 3], warm_values)
            .map_err(|error| error.to_string())?;
        let mut warm_hdr = HdrBuffer::new(1, 1);
        warm_hdr.rgba[0] = [0.5, 0.4, 0.8, 1.0];
        apply_lut3d_hdr(&mut warm_hdr, &warm, 0.5)?;
        assert!((warm_hdr.rgba[0][0] - (0.5 + (0.6 - 0.5) * 0.5)).abs() < 1e-12);
        assert!((warm_hdr.rgba[0][1] - 0.4).abs() < 1e-12);
        assert!((warm_hdr.rgba[0][2] - (0.8 + (0.4 - 0.8) * 0.5)).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn curves_rgb_and_luma_are_monotonic_and_deterministic() -> Result<(), String> {
        let size = crate::lut::CURVE_LUT_SIZE;
        let rgb_table = crate::lut::bake_monotone_curve(
            &[[0.0, 0.0], [0.25, 0.2], [0.75, 0.8], [1.0, 1.0]],
            size,
        )
        .map_err(|error| error.message)?;
        let luma_table =
            crate::lut::bake_monotone_curve(&[[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]], size)
                .map_err(|error| error.message)?;
        let values: Vec<[f64; 4]> = rgb_table
            .iter()
            .zip(luma_table.iter())
            .map(|(rgb, luma)| [*rgb, *rgb, *rgb, *luma])
            .collect();
        let curve = CurveLutV2::new(0, size, values).map_err(|error| error.to_string())?;
        let mut hdr = HdrBuffer::new(2, 1);
        hdr.rgba[0] = [0.25, 0.25, 0.25, 1.0];
        hdr.rgba[1] = [0.0, 0.0, 0.0, 1.0];
        let mut rgb_only = hdr.clone();
        apply_curves_hdr(&mut rgb_only, &curve, false)?;
        for value in rgb_only.rgba[0].iter().take(3) {
            assert!((*value - 0.2).abs() < 1e-6);
        }
        apply_curves_hdr(&mut hdr, &curve, true)?;
        // RGB 0.25 -> 0.2; luma curve (0.2) approx ~0.2..0.24; scaled rgb.
        assert!(hdr.rgba[0][0] > 0.2 && hdr.rgba[0][0] < 0.5);
        assert_eq!(hdr.rgba[1][0..3], [0.0, 0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn hdr_bloom_only_fires_above_hdr_threshold_and_preserves_sdr() {
        let mut sdr = HdrBuffer::new(32, 32);
        sdr.rgba.fill([0.8, 0.9, 1.0, 1.0]);
        let before = sdr.clone();
        apply_hdr_bloom_hdr(&mut sdr, 1.0 + 1.0e-9, 2.0, 8.0);
        for (a, b) in sdr.rgba.iter().zip(before.rgba.iter()) {
            for channel in 0..3 {
                assert!(
                    (a[channel] - b[channel]).abs() <= 1.0e-9,
                    "SDR content must not bloom"
                );
            }
            assert_eq!(a[3], b[3]);
        }
        let mut hdr = HdrBuffer::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                let index = y * 32 + x;
                hdr.rgba[index] = if (14..18).contains(&x) && (14..18).contains(&y) {
                    [6.0, 2.0, 0.5, 1.0]
                } else {
                    [0.2, 0.3, 0.4, 1.0]
                };
            }
        }
        let untouched = hdr.clone();
        apply_hdr_bloom_hdr(&mut hdr, 1.0, 0.5, 6.0);
        let center = hdr.rgba[16 * 32 + 16];
        assert!(center[0] > 6.0, "HDR emitter must bloom additively");
        assert!((hdr.rgba[0][3] - 1.0).abs() <= 1.0e-12);
        let halo = hdr.rgba[16 * 32 + 8];
        assert!(
            halo[0] > untouched.rgba[16 * 32 + 8][0] + 1.0e-4,
            "nearby pixel must receive bloom halo"
        );
        let far = hdr.rgba[0];
        assert!(
            (far[0] - untouched.rgba[0][0]).abs() < 1.0e-6,
            "distant pixel must remain untouched by bounded kernel"
        );
        // Deterministic: identical inputs yield identical outputs.
        let mut repeat = untouched;
        apply_hdr_bloom_hdr(&mut repeat, 1.0, 0.5, 6.0);
        assert_eq!(repeat.rgba, hdr.rgba);
    }
}
