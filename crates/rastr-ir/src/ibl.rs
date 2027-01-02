//! Deterministic HDR environment precomputation (diffuse irradiance, GGX
//! prefiltered specular cube maps, and split-sum BRDF lookup table).
//!
//! All tables are precomputed on the CPU with fixed sample counts and pure
//! arithmetic. Runtime shading (CPU golden and WGSL GPU) only performs the
//! same deterministic cube-face selection and manual bilinear sampling, so
//! CPU/GPU parity does not depend on hardware texture filtering.

use crate::post::sin_cos_rad;
use crate::v2::{ENV_CUBE_FACES, ENV_IRRADIANCE_SIZE, ENV_PREFILTER_LEVELS, ENV_PREFILTER_SIZE};

const PI: f64 = std::f64::consts::PI;
const TWO_PI: f64 = PI * 2.0;

/// Deterministic arctangent (`|z|` reduced via `pi/4 + atan((z-1)/(z+1))`).
fn atan_unit(z: f64) -> f64 {
    let az = z.abs();
    let (x, offset) = if az > 1.0 {
        (1.0 / az, PI * 0.5)
    } else if az > 0.5 {
        ((az - 1.0) / (az + 1.0), PI * 0.25)
    } else {
        (az, 0.0)
    };
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..=15_u32 {
        let denom = f64::from(2 * n + 1);
        term *= -x2;
        sum += term / denom;
    }
    let value = offset + sum;
    if z < 0.0 { -value } else { value }
}

/// Deterministic `atan2(y, x)`.
pub fn atan2_f64(y: f64, x: f64) -> f64 {
    if x == 0.0 {
        if y > 0.0 {
            return PI * 0.5;
        }
        if y < 0.0 {
            return -PI * 0.5;
        }
        return 0.0;
    }
    let base = atan_unit(y / x);
    if x > 0.0 {
        base
    } else if y >= 0.0 {
        base + PI
    } else {
        base - PI
    }
}

/// Deterministic `acos(x)` for `x` in `[-1, 1]`.
fn acos_f64(x: f64) -> f64 {
    let clamped = x.clamp(-1.0, 1.0);
    atan2_f64((1.0 - clamped * clamped).max(0.0).sqrt(), clamped)
}

/// Radical-inverse van der Corput sequence value for Hammersley sampling.
fn radical_inverse_vdc(mut bits: u32) -> f64 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    f64::from(bits) * 2.328_306_436_538_696_3e-10
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1.0e-15 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Samples an equirectangular linear radiance image with deterministic bilinear
/// filtering (horizontal wrap, vertical clamp).
pub fn sample_equirect(source: &[[f32; 3]], width: u32, height: u32, dir: [f64; 3]) -> [f64; 3] {
    if width == 0 || height == 0 || source.is_empty() {
        return [0.0; 3];
    }
    let y = dir[1].clamp(-1.0, 1.0);
    let v = acos_f64(y) / PI;
    let mut u = atan2_f64(dir[2], dir[0]) / TWO_PI + 0.5;
    u -= u.floor();
    let fx = u * f64::from(width) - 0.5;
    let fy = v * f64::from(height) - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let x0i = x0 as i64;
    let y0i = y0 as i64;
    let w = width as usize;
    let fetch = |ix: i64, iy: i64| -> [f64; 3] {
        let cx = ix.rem_euclid(width as i64) as usize;
        let cy = iy.clamp(0, height as i64 - 1) as usize;
        let px = source[cy * w + cx];
        [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])]
    };
    let c00 = fetch(x0i, y0i);
    let c10 = fetch(x0i + 1, y0i);
    let c01 = fetch(x0i, y0i + 1);
    let c11 = fetch(x0i + 1, y0i + 1);
    let mut out = [0.0; 3];
    for channel in 0..3 {
        let top = c00[channel] + (c10[channel] - c00[channel]) * tx;
        let bottom = c01[channel] + (c11[channel] - c01[channel]) * tx;
        out[channel] = top + (bottom - top) * ty;
    }
    out
}

/// Maps a world direction to a cube face + face-local `(u, v)` in `[0, 1]`.
///
/// Face order: `0 = +X`, `1 = -X`, `2 = +Y`, `3 = -Y`, `4 = +Z`, `5 = -Z`.
/// The same mapping is mirrored exactly in WGSL.
#[must_use]
pub fn cube_face_uv(dir: [f32; 3]) -> (usize, f32, f32) {
    let ax = dir[0].abs();
    let ay = dir[1].abs();
    let az = dir[2].abs();
    let (face, sc, tc, ma) = if ax >= ay && ax >= az {
        let ma = ax.max(1.0e-20);
        if dir[0] >= 0.0 {
            (0, -dir[2], -dir[1], ma)
        } else {
            (1, dir[2], -dir[1], ma)
        }
    } else if ay >= ax && ay >= az {
        let ma = ay.max(1.0e-20);
        if dir[1] >= 0.0 {
            (2, dir[0], dir[2], ma)
        } else {
            (3, dir[0], -dir[2], ma)
        }
    } else {
        let ma = az.max(1.0e-20);
        if dir[2] >= 0.0 {
            (4, dir[0], -dir[1], ma)
        } else {
            (5, -dir[0], -dir[1], ma)
        }
    };
    let u = (sc / ma) * 0.5 + 0.5;
    let v = (tc / ma) * 0.5 + 0.5;
    (face, u, v)
}

/// Maps a cube face texel center back to a world direction (inverse of
/// [`cube_face_uv`]).
#[must_use]
pub fn cube_texel_dir(face: usize, size: u32, x: u32, y: u32) -> [f64; 3] {
    let u = ((x as f64) + 0.5) / f64::from(size) * 2.0 - 1.0;
    let v = ((y as f64) + 0.5) / f64::from(size) * 2.0 - 1.0;
    let dir = match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    };
    normalize3(dir)
}

fn sample_cube_layer(data: &[[f32; 4]], layer: u32, size: u32, dir: [f64; 3]) -> [f64; 3] {
    let (face, u, v) = cube_face_uv([dir[0] as f32, dir[1] as f32, dir[2] as f32]);
    let size_usize = size as usize;
    let base = (layer as usize * ENV_CUBE_FACES + face) * size_usize * size_usize;
    let x = f64::from(u) * f64::from(size) - 0.5;
    let y = f64::from(v) * f64::from(size) - 0.5;
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let x0i = x0 as i64;
    let y0i = y0 as i64;
    let fetch = |ix: i64, iy: i64| -> [f64; 3] {
        let cx = ix.clamp(0, size as i64 - 1) as usize;
        let cy = iy.clamp(0, size as i64 - 1) as usize;
        let px = data[base + cy * size_usize + cx];
        [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])]
    };
    let c00 = fetch(x0i, y0i);
    let c10 = fetch(x0i + 1, y0i);
    let c01 = fetch(x0i, y0i + 1);
    let c11 = fetch(x0i + 1, y0i + 1);
    let mut out = [0.0; 3];
    for channel in 0..3 {
        let top = c00[channel] + (c10[channel] - c00[channel]) * fx;
        let bottom = c01[channel] + (c11[channel] - c01[channel]) * fx;
        out[channel] = top + (bottom - top) * fy;
    }
    out
}

/// Samples a prefiltered cube map at a continuous roughness layer.
#[must_use]
pub fn sample_prefilter(
    prefilter: &[[f32; 4]],
    size: u32,
    levels: u32,
    dir: [f64; 3],
    roughness: f64,
) -> [f64; 3] {
    let levels = levels.max(1);
    let scaled = roughness.clamp(0.0, 1.0) * f64::from(levels - 1);
    let level0 = scaled.floor();
    let frac = scaled - level0;
    let l0 = (level0 as u32).min(levels - 1);
    let l1 = (l0 + 1).min(levels - 1);
    let a = sample_cube_layer(prefilter, l0, size, dir);
    if l1 == l0 || frac <= 0.0 {
        return a;
    }
    let b = sample_cube_layer(prefilter, l1, size, dir);
    [
        a[0] + (b[0] - a[0]) * frac,
        a[1] + (b[1] - a[1]) * frac,
        a[2] + (b[2] - a[2]) * frac,
    ]
}

/// Samples the diffuse irradiance cube map for a normal direction.
#[must_use]
pub fn sample_irradiance_map(irradiance: &[[f32; 4]], dir: [f64; 3]) -> [f64; 3] {
    sample_cube_layer(irradiance, 0, ENV_IRRADIANCE_SIZE, dir)
}

/// Samples the split-sum BRDF lookup table at `(n_dot_v, roughness)`.
#[must_use]
pub fn sample_brdf_lut(brdf: &[[f32; 2]], n_dot_v: f64, roughness: f64) -> [f64; 2] {
    let size = crate::v2::ENV_BRDF_SIZE;
    let size_usize = size as usize;
    if brdf.len() != size_usize * size_usize {
        return [0.0, 0.0];
    }
    let fx = n_dot_v.clamp(0.0, 1.0) * f64::from(size) - 0.5;
    let fy = roughness.clamp(0.0, 1.0) * f64::from(size) - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let x0i = x0 as i64;
    let y0i = y0 as i64;
    let fetch = |ix: i64, iy: i64| -> [f64; 2] {
        let cx = ix.clamp(0, size as i64 - 1) as usize;
        let cy = iy.clamp(0, size as i64 - 1) as usize;
        let px = brdf[cy * size_usize + cx];
        [f64::from(px[0]), f64::from(px[1])]
    };
    let c00 = fetch(x0i, y0i);
    let c10 = fetch(x0i + 1, y0i);
    let c01 = fetch(x0i, y0i + 1);
    let c11 = fetch(x0i + 1, y0i + 1);
    let mut out = [0.0; 2];
    for channel in 0..2 {
        let top = c00[channel] + (c10[channel] - c00[channel]) * tx;
        let bottom = c01[channel] + (c11[channel] - c01[channel]) * tx;
        out[channel] = top + (bottom - top) * ty;
    }
    out
}

/// Precomputed `(irradiance, prefilter, brdf_lut)` lookup tables.
pub type EnvironmentMaps = (Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 2]>);

/// Computes deterministic irradiance, GGX prefiltered specular, and split-sum
/// BRDF tables from linear equirectangular source radiance.
pub fn precompute_environment_maps(
    width: u32,
    height: u32,
    source: &[[f32; 3]],
) -> EnvironmentMaps {
    const IBL_SAMPLES: u32 = 64;
    // Diffuse irradiance cube map (cosine-weighted hemisphere average).
    let irr_size = ENV_IRRADIANCE_SIZE;
    let mut irradiance = vec![[0.0_f32; 4]; ENV_CUBE_FACES * irr_size as usize * irr_size as usize];
    for face in 0..ENV_CUBE_FACES {
        for y in 0..irr_size {
            for x in 0..irr_size {
                let n = cube_texel_dir(face, irr_size, x, y);
                let up = if n[1].abs() > 0.999 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let t = normalize3(cross3(up, n));
                let b = cross3(n, t);
                let mut sum = [0.0_f64; 3];
                for sample in 0..IBL_SAMPLES {
                    let u1 = (f64::from(sample) + 0.5) / f64::from(IBL_SAMPLES);
                    let u2 = radical_inverse_vdc(sample);
                    let r = u1.sqrt();
                    let phi = TWO_PI * u2;
                    let (sin_phi, cos_phi) = sin_cos_rad(phi);
                    let local_x = r * cos_phi;
                    let local_y = r * sin_phi;
                    let local_z = (1.0 - u1).max(0.0).sqrt();
                    let dir = normalize3([
                        t[0] * local_x + b[0] * local_y + n[0] * local_z,
                        t[1] * local_x + b[1] * local_y + n[1] * local_z,
                        t[2] * local_x + b[2] * local_y + n[2] * local_z,
                    ]);
                    let radiance = sample_equirect(source, width, height, dir);
                    for channel in 0..3 {
                        sum[channel] += radiance[channel];
                    }
                }
                let inv = 1.0 / f64::from(IBL_SAMPLES);
                let index =
                    (face * irr_size as usize + y as usize) * irr_size as usize + x as usize;
                irradiance[index] = [
                    (sum[0] * inv) as f32,
                    (sum[1] * inv) as f32,
                    (sum[2] * inv) as f32,
                    1.0,
                ];
            }
        }
    }

    // GGX prefiltered specular cube map pyramid.
    let pre_size = ENV_PREFILTER_SIZE;
    let levels = ENV_PREFILTER_LEVELS;
    let mut prefilter =
        vec![
            [0.0_f32; 4];
            levels as usize * ENV_CUBE_FACES * pre_size as usize * pre_size as usize
        ];
    for level in 0..levels {
        let roughness = if levels > 1 {
            f64::from(level) / f64::from(levels - 1)
        } else {
            0.0
        };
        let alpha = roughness * roughness;
        for face in 0..ENV_CUBE_FACES {
            for y in 0..pre_size {
                for x in 0..pre_size {
                    let n = normalize3(cube_texel_dir(face, pre_size, x, y));
                    let up = if n[1].abs() > 0.999 {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let t = normalize3(cross3(up, n));
                    let b = cross3(n, t);
                    let v = n;
                    let mut sum = [0.0_f64; 3];
                    let mut weight = 0.0_f64;
                    for sample in 0..IBL_SAMPLES {
                        let u1 = (f64::from(sample) + 0.5) / f64::from(IBL_SAMPLES);
                        let u2 = radical_inverse_vdc(sample);
                        let phi = TWO_PI * u2;
                        let (sin_phi, cos_phi) = sin_cos_rad(phi);
                        let cos_theta = ((1.0 - u1) / (1.0 + (alpha * alpha - 1.0) * u1))
                            .max(0.0)
                            .sqrt();
                        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
                        let h = [
                            t[0] * sin_theta * cos_phi
                                + b[0] * sin_theta * sin_phi
                                + n[0] * cos_theta,
                            t[1] * sin_theta * cos_phi
                                + b[1] * sin_theta * sin_phi
                                + n[1] * cos_theta,
                            t[2] * sin_theta * cos_phi
                                + b[2] * sin_theta * sin_phi
                                + n[2] * cos_theta,
                        ];
                        let v_dot_h = dot3(v, h);
                        let l = normalize3([
                            2.0 * v_dot_h * h[0] - v[0],
                            2.0 * v_dot_h * h[1] - v[1],
                            2.0 * v_dot_h * h[2] - v[2],
                        ]);
                        let n_dot_l = dot3(n, l).max(0.0);
                        if n_dot_l <= 0.0 {
                            continue;
                        }
                        let radiance = sample_equirect(source, width, height, l);
                        for channel in 0..3 {
                            sum[channel] += radiance[channel] * n_dot_l;
                        }
                        weight += n_dot_l;
                    }
                    let inv = if weight > 0.0 { 1.0 / weight } else { 0.0 };
                    let index = ((level as usize * ENV_CUBE_FACES + face) * pre_size as usize
                        + y as usize)
                        * pre_size as usize
                        + x as usize;
                    prefilter[index] = [
                        (sum[0] * inv) as f32,
                        (sum[1] * inv) as f32,
                        (sum[2] * inv) as f32,
                        1.0,
                    ];
                }
            }
        }
    }

    // Split-sum BRDF integration LUT (x = NdotV, y = roughness).
    let brdf_size = crate::v2::ENV_BRDF_SIZE;
    let mut brdf = vec![[0.0_f32; 2]; brdf_size as usize * brdf_size as usize];
    for y in 0..brdf_size {
        let roughness = (f64::from(y) + 0.5) / f64::from(brdf_size);
        let alpha = roughness * roughness;
        for x in 0..brdf_size {
            let n_dot_v = ((f64::from(x) + 0.5) / f64::from(brdf_size)).clamp(0.001, 1.0);
            let v = [(1.0 - n_dot_v * n_dot_v).max(0.0).sqrt(), 0.0, n_dot_v];
            let mut scale = 0.0_f64;
            let mut bias = 0.0_f64;
            for sample in 0..IBL_SAMPLES {
                let u1 = (f64::from(sample) + 0.5) / f64::from(IBL_SAMPLES);
                let u2 = radical_inverse_vdc(sample);
                let phi = TWO_PI * u2;
                let (sin_phi, cos_phi) = sin_cos_rad(phi);
                let cos_theta = ((1.0 - u1) / (1.0 + (alpha * alpha - 1.0) * u1))
                    .max(0.0)
                    .sqrt();
                let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
                let h = [sin_theta * cos_phi, sin_theta * sin_phi, cos_theta];
                let v_dot_h = dot3(v, h).clamp(0.0, 1.0);
                let n_dot_l = (2.0 * v_dot_h * h[2] - v[2]).max(0.0);
                let n_dot_h = h[2].max(0.0);
                if n_dot_l <= 0.0 || n_dot_h <= 0.0 {
                    continue;
                }
                let g1v = smith_g1(n_dot_v, alpha);
                let g1l = smith_g1(n_dot_l, alpha);
                let g_vis = (g1v * g1l * v_dot_h) / (n_dot_h * n_dot_v);
                let fc = (1.0 - v_dot_h).powi(5);
                scale += (1.0 - fc) * g_vis;
                bias += fc * g_vis;
            }
            let inv = 1.0 / f64::from(IBL_SAMPLES);
            brdf[y as usize * brdf_size as usize + x as usize] =
                [(scale * inv) as f32, (bias * inv) as f32];
        }
    }
    (irradiance, prefilter, brdf)
}

fn smith_g1(n_dot_x: f64, alpha: f64) -> f64 {
    let x = n_dot_x.clamp(0.0, 1.0);
    let denom = x + (alpha * alpha + (1.0 - alpha * alpha) * x * x).sqrt();
    if denom <= 1.0e-15 {
        0.0
    } else {
        2.0 * x / denom
    }
}
