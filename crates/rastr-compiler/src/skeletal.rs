//! Deterministic skeletal skinning and morph-target evaluation helpers.
//!
//! These helpers are pure safe Rust shared by the glTF 2.0 loader
//! ([`crate::gltf`]). All angle evaluation uses the fixed-iteration
//! deterministic `sin`/`cos`/`sqrt` helpers from [`crate::math`], and frame
//! timing is derived strictly from integer frame indices paired with a
//! rational frame rate (`frame * fps.den / fps.num` seconds).

use crate::math::{PI, sin_cos_rad, sqrt_f64};
use rastr_ir::Rational;

/// Converts an integer frame index and rational frame rate into animation time
/// in seconds: `frame * fps.den / fps.num`.
///
/// This is the only Layer 0 time conversion used by glTF animation sampling.
/// A non-zero numerator and denominator are required; invalid rates fail
/// loudly instead of silently producing zero or infinite time.
pub fn frame_time_seconds(frame: u64, fps: Rational) -> Result<f64, String> {
    if fps.num == 0 {
        return Err("frame rate numerator must be non-zero".to_string());
    }
    if fps.den == 0 {
        return Err("frame rate denominator must be non-zero".to_string());
    }
    let time = (frame as f64) * f64::from(fps.den) / f64::from(fps.num);
    if !time.is_finite() {
        return Err(format!(
            "frame {frame} at rate {}/{} produced non-finite time",
            fps.num, fps.den
        ));
    }
    Ok(time)
}

/// Normalizes a quaternion `[x, y, z, w]`, returning `None` when any component
/// is non-finite or the quaternion has zero/near-zero length.
#[must_use]
pub fn quat_normalize(q: [f64; 4]) -> Option<[f64; 4]> {
    if !q.iter().all(|value| value.is_finite()) {
        return None;
    }
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !len_sq.is_finite() || len_sq <= 1.0e-24 {
        return None;
    }
    let len = sqrt_f64(len_sq);
    if !len.is_finite() || len <= 0.0 {
        return None;
    }
    let inv = 1.0 / len;
    Some([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv])
}

/// Deterministic `atan(x)` using range reduction plus a fixed Taylor series.
fn atan_det(x: f64) -> f64 {
    fn atan_unit(z: f64) -> f64 {
        // Half-angle reduction: atan(z) = 2 * atan(z / (1 + sqrt(1 + z^2))).
        let mut reduced = z;
        let mut scale = 1.0_f64;
        for _ in 0..3 {
            let denom = 1.0 + sqrt_f64(1.0 + reduced * reduced);
            if !denom.is_finite() || denom <= 0.0 {
                break;
            }
            reduced /= denom;
            scale *= 2.0;
        }
        let z2 = reduced * reduced;
        let mut term = reduced;
        let mut sum = reduced;
        for n in 1..=14_u32 {
            term = -term * z2;
            sum += term / f64::from(2 * n + 1);
        }
        scale * sum
    }
    if !x.is_finite() {
        return f64::NAN;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax > 1.0 {
        sign * (PI * 0.5 - atan_unit(1.0 / ax))
    } else {
        sign * atan_unit(ax)
    }
}

/// Deterministic `acos(x)` for `x` clamped to `[-1, 1]`.
fn acos_det(x: f64) -> f64 {
    let x = x.clamp(-1.0, 1.0);
    if x == 0.0 {
        return PI * 0.5;
    }
    let s = sqrt_f64((1.0 - x * x).max(0.0));
    if x > 0.0 {
        atan_det(s / x)
    } else {
        PI - atan_det(s / (-x))
    }
}

/// Spherical linear interpolation between two quaternions `[x, y, z, w]`.
///
/// The inputs are normalized first and the shortest rotation path is chosen
/// (a negative dot product flips the second quaternion). Pairs that are nearly
/// parallel fall back to a deterministic normalized linear interpolation.
pub fn quat_slerp(a: [f64; 4], b: [f64; 4], t: f64) -> Result<[f64; 4], String> {
    if !t.is_finite() {
        return Err(format!(
            "quaternion interpolation t must be finite, got {t}"
        ));
    }
    let qa = quat_normalize(a).ok_or_else(|| "degenerate quaternion in slerp start".to_string())?;
    let mut qb =
        quat_normalize(b).ok_or_else(|| "degenerate quaternion in slerp end".to_string())?;
    let mut dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if dot < 0.0 {
        qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
        dot = -dot;
    }
    let dot = dot.clamp(-1.0, 1.0);
    if dot > 0.999_999 {
        let lerped = [
            qa[0] + (qb[0] - qa[0]) * t,
            qa[1] + (qb[1] - qa[1]) * t,
            qa[2] + (qb[2] - qa[2]) * t,
            qa[3] + (qb[3] - qa[3]) * t,
        ];
        return quat_normalize(lerped)
            .ok_or_else(|| "degenerate quaternion in slerp interpolation".to_string());
    }
    let theta = acos_det(dot);
    let sin_theta = sqrt_f64((1.0 - dot * dot).max(0.0));
    if !sin_theta.is_finite() || sin_theta <= 1.0e-15 {
        let lerped = [
            qa[0] + (qb[0] - qa[0]) * t,
            qa[1] + (qb[1] - qa[1]) * t,
            qa[2] + (qb[2] - qa[2]) * t,
            qa[3] + (qb[3] - qa[3]) * t,
        ];
        return quat_normalize(lerped)
            .ok_or_else(|| "degenerate quaternion in slerp interpolation".to_string());
    }
    let (sin_a, _) = sin_cos_rad((1.0 - t) * theta);
    let (sin_b, _) = sin_cos_rad(t * theta);
    let w0 = sin_a / sin_theta;
    let w1 = sin_b / sin_theta;
    let out = [
        qa[0] * w0 + qb[0] * w1,
        qa[1] * w0 + qb[1] * w1,
        qa[2] * w0 + qb[2] * w1,
        qa[3] * w0 + qb[3] * w1,
    ];
    quat_normalize(out).ok_or_else(|| "degenerate quaternion in slerp result".to_string())
}

/// Blends the four joint matrices referenced by a vertex into one linear blend
/// skinning matrix.
///
/// Weights are validated as finite and non-negative, then normalized by their
/// sum so exporters with tiny floating-point rounding errors still produce a
/// rigid transform. Every joint index (including slots with zero weight) must
/// address an existing joint matrix.
pub fn blend_skin_matrix(
    joints: [u32; 4],
    weights: [f64; 4],
    joint_matrices: &[[[f64; 4]; 4]],
) -> Result<[[f64; 4]; 4], String> {
    let mut total = 0.0_f64;
    for (slot, weight) in weights.iter().enumerate() {
        if !weight.is_finite() || *weight < 0.0 {
            return Err(format!(
                "skin weight slot {slot} must be finite and >= 0, got {weight}"
            ));
        }
        total += *weight;
        let joint = joints[slot] as usize;
        if joint >= joint_matrices.len() {
            return Err(format!(
                "skin joint index {joint} in slot {slot} is out of range for {} joints",
                joint_matrices.len()
            ));
        }
    }
    if !total.is_finite() || total <= 1.0e-12 {
        return Err(format!(
            "skin weights must sum to a positive value, got {total}"
        ));
    }
    let mut out = [[0.0_f64; 4]; 4];
    for slot in 0..4 {
        let weight = weights[slot];
        if weight == 0.0 {
            continue;
        }
        let matrix = &joint_matrices[joints[slot] as usize];
        let scaled = weight / total;
        for row in 0..4 {
            for col in 0..4 {
                out[row][col] += matrix[row][col] * scaled;
            }
        }
    }
    if !out.iter().flatten().all(|value| value.is_finite()) {
        return Err("blended skinning matrix contains non-finite values".to_string());
    }
    Ok(out)
}

fn transform_skin_point(matrix: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    [
        matrix[0][0] * p[0] + matrix[0][1] * p[1] + matrix[0][2] * p[2] + matrix[0][3],
        matrix[1][0] * p[0] + matrix[1][1] * p[1] + matrix[1][2] * p[2] + matrix[1][3],
        matrix[2][0] * p[0] + matrix[2][1] * p[1] + matrix[2][2] * p[2] + matrix[2][3],
    ]
}

/// Linear blend skinning for one vertex position.
pub fn lbs_position(
    position: [f64; 3],
    joints: [u32; 4],
    weights: [f64; 4],
    joint_matrices: &[[[f64; 4]; 4]],
) -> Result<[f64; 3], String> {
    let matrix = blend_skin_matrix(joints, weights, joint_matrices)?;
    let out = transform_skin_point(&matrix, position);
    if !out.iter().all(|value| value.is_finite()) {
        return Err("linear blend skinning produced a non-finite position".to_string());
    }
    Ok(out)
}

/// Linear blend skinning for one vertex normal.
///
/// The normal is transformed by the inverse-transpose of the blended skin
/// matrix's upper-left 3x3 block and renormalized. A singular blended matrix
/// fails loudly instead of silently dropping the normal.
pub fn lbs_normal(
    normal: [f64; 3],
    joints: [u32; 4],
    weights: [f64; 4],
    joint_matrices: &[[[f64; 4]; 4]],
) -> Result<[f64; 3], String> {
    let matrix = blend_skin_matrix(joints, weights, joint_matrices)?;
    let a = matrix[0][0];
    let b = matrix[0][1];
    let c = matrix[0][2];
    let d = matrix[1][0];
    let e = matrix[1][1];
    let f = matrix[1][2];
    let g = matrix[2][0];
    let h = matrix[2][1];
    let i = matrix[2][2];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() <= 1.0e-12 {
        return Err("blended skinning matrix is singular; cannot transform normal".to_string());
    }
    let inv = 1.0 / det;
    let inv_t = [
        [
            (e * i - f * h) * inv,
            -(d * i - f * g) * inv,
            (d * h - e * g) * inv,
        ],
        [
            -(b * i - c * h) * inv,
            (a * i - c * g) * inv,
            -(a * h - b * g) * inv,
        ],
        [
            (b * f - c * e) * inv,
            -(a * f - c * d) * inv,
            (a * e - b * d) * inv,
        ],
    ];
    let transformed = [
        inv_t[0][0] * normal[0] + inv_t[0][1] * normal[1] + inv_t[0][2] * normal[2],
        inv_t[1][0] * normal[0] + inv_t[1][1] * normal[1] + inv_t[1][2] * normal[2],
        inv_t[2][0] * normal[0] + inv_t[2][1] * normal[1] + inv_t[2][2] * normal[2],
    ];
    normalize_skeletal(transformed)
        .ok_or_else(|| "skinned normal is degenerate (zero length)".to_string())
}

fn normalize_skeletal(v: [f64; 3]) -> Option<[f64; 3]> {
    if !v.iter().all(|value| value.is_finite()) {
        return None;
    }
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 1.0e-24 {
        return None;
    }
    let len = sqrt_f64(len_sq);
    if !len.is_finite() || len <= 0.0 {
        return None;
    }
    Some([v[0] / len, v[1] / len, v[2] / len])
}

/// Applies morph-target position/normal deltas to a base vector:
/// `base + sum(deltas[k] * weights[k])`.
///
/// Target and weight counts must match and every weight must be finite; a
/// mismatch fails loudly rather than ignoring trailing targets.
pub fn apply_morph_weights(
    base: [f64; 3],
    deltas: &[[f64; 3]],
    weights: &[f64],
) -> Result<[f64; 3], String> {
    if deltas.len() != weights.len() {
        return Err(format!(
            "morph target count {} does not match morph weight count {}",
            deltas.len(),
            weights.len()
        ));
    }
    let mut out = base;
    for (target, (delta, weight)) in deltas.iter().zip(weights.iter()).enumerate() {
        if !weight.is_finite() {
            return Err(format!(
                "morph weight {target} must be finite, got {weight}"
            ));
        }
        out[0] += delta[0] * weight;
        out[1] += delta[1] * weight;
        out[2] += delta[2] * weight;
    }
    if !out.iter().all(|value| value.is_finite()) {
        return Err("morph target evaluation produced a non-finite value".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "{a} != {b} (eps {eps})");
    }

    #[test]
    fn frame_time_uses_integer_frame_and_rational_fps() -> Result<(), String> {
        let fps_24 = Rational { num: 24, den: 1 };
        approx(frame_time_seconds(0, fps_24)?, 0.0, 0.0);
        approx(frame_time_seconds(12, fps_24)?, 0.5, 0.0);
        let fps_ntsc = Rational {
            num: 30000,
            den: 1001,
        };
        approx(
            frame_time_seconds(30, fps_ntsc)?,
            30.0 * 1001.0 / 30000.0,
            1.0e-15,
        );
        assert!(frame_time_seconds(1, Rational { num: 0, den: 1 }).is_err());
        assert!(frame_time_seconds(1, Rational { num: 24, den: 0 }).is_err());
        Ok(())
    }

    #[test]
    fn quat_slerp_midpoint_matches_half_rotation() -> Result<(), String> {
        let identity = [0.0, 0.0, 0.0, 1.0];
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let q90 = [0.0, 0.0, half, half];
        let mid = quat_slerp(identity, q90, 0.5)?;
        let expected_sin = (22.5_f64.to_radians()).sin();
        let expected_cos = (22.5_f64.to_radians()).cos();
        approx(mid[0], 0.0, 1.0e-12);
        approx(mid[1], 0.0, 1.0e-12);
        approx(mid[2], expected_sin, 1.0e-9);
        approx(mid[3], expected_cos, 1.0e-9);
        // Endpoints are preserved.
        let start = quat_slerp(identity, q90, 0.0)?;
        approx(start[2], 0.0, 1.0e-12);
        approx(start[3], 1.0, 1.0e-12);
        let end = quat_slerp(identity, q90, 1.0)?;
        approx(end[2], half, 1.0e-12);
        approx(end[3], half, 1.0e-12);
        // The shortest path is chosen when the second quaternion is negated.
        let negated = quat_slerp(identity, [-0.0, 0.0, -half, -half], 0.5)?;
        approx(negated[2], expected_sin, 1.0e-9);
        approx(negated[3], expected_cos, 1.0e-9);
        // Near-parallel fallback and degenerate rejection.
        let parallel = quat_slerp(identity, identity, 0.25)?;
        approx(parallel[3], 1.0, 1.0e-12);
        assert!(quat_slerp([0.0; 4], identity, 0.5).is_err());
        assert!(quat_slerp(identity, q90, f64::NAN).is_err());
        Ok(())
    }

    #[test]
    fn lbs_blends_joint_matrices_and_transforms_normals() -> Result<(), String> {
        let translate = |x: f64| {
            let mut m = [[0.0_f64; 4]; 4];
            m[0][0] = 1.0;
            m[1][1] = 1.0;
            m[2][2] = 1.0;
            m[3][3] = 1.0;
            m[0][3] = x;
            m
        };
        let matrices = [translate(0.0), translate(2.0)];
        let p = lbs_position(
            [0.0, 0.0, 0.0],
            [0, 1, 0, 0],
            [0.5, 0.5, 0.0, 0.0],
            &matrices,
        )?;
        approx(p[0], 1.0, 1.0e-12);
        approx(p[1], 0.0, 1.0e-12);
        let single = lbs_position(
            [1.0, 2.0, 3.0],
            [1, 0, 0, 0],
            [1.0, 0.0, 0.0, 0.0],
            &matrices,
        )?;
        approx(single[0], 3.0, 1.0e-12);
        approx(single[1], 2.0, 1.0e-12);
        approx(single[2], 3.0, 1.0e-12);
        // Weights are normalized by their sum.
        let normalized = lbs_position(
            [0.0, 0.0, 0.0],
            [1, 0, 0, 0],
            [2.0, 0.0, 0.0, 0.0],
            &matrices,
        )?;
        approx(normalized[0], 2.0, 1.0e-12);
        let n = lbs_normal(
            [0.0, 0.0, 1.0],
            [0, 0, 0, 0],
            [1.0, 0.0, 0.0, 0.0],
            &matrices,
        )?;
        approx(n[2], 1.0, 1.0e-12);
        assert!(lbs_position([0.0; 3], [5, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], &matrices).is_err());
        assert!(lbs_position([0.0; 3], [0, 0, 0, 0], [0.0; 4], &matrices).is_err());
        assert!(lbs_position([0.0; 3], [0, 0, 0, 0], [-1.0, 2.0, 0.0, 0.0], &matrices).is_err());
        Ok(())
    }

    #[test]
    fn morph_weights_blend_deltas_and_reject_mismatches() -> Result<(), String> {
        let mut deltas = [[0.0_f64; 3]; 2];
        deltas[0] = [1.0, 0.0, 0.0];
        deltas[1] = [0.0, 2.0, 0.0];
        let out = apply_morph_weights([0.0, 0.0, 0.0], &deltas, &[0.25, 0.5])?;
        approx(out[0], 0.25, 1.0e-12);
        approx(out[1], 1.0, 1.0e-12);
        approx(out[2], 0.0, 1.0e-12);
        assert!(apply_morph_weights([0.0; 3], &deltas, &[0.5]).is_err());
        assert!(apply_morph_weights([0.0; 3], &deltas, &[0.5, f64::NAN]).is_err());
        Ok(())
    }
}
