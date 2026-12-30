//! Deterministic floating-point math helpers.
//!
//! These functions use only IEEE-754 arithmetic (`+`, `-`, `*`, `/`, `%`,
//! `sqrt`) with fixed iteration counts instead of platform libm calls, so
//! rotation matrices, springs, particle angles, and gamma grading produce the
//! same bits across machines.

pub(crate) const PI: f64 = std::f64::consts::PI;
const HALF_PI: f64 = PI / 2.0;
const QUARTER_PI: f64 = PI / 4.0;
const LN2: f64 = std::f64::consts::LN_2;

/// Converts degrees to radians using the fixed `PI` constant.
pub(crate) fn deg_to_rad(degrees: f64) -> f64 {
    degrees * (PI / 180.0)
}

/// Reduces an angle to `[-PI, PI]`.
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
        let denom = ((2 * n) * (2 * n + 1)) as f64;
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
        let denom = ((2 * n - 1) * (2 * n)) as f64;
        term = -term * x2 / denom;
        sum += term;
    }
    sum
}

/// Deterministic `(sin(x), cos(x))` for radians.
pub(crate) fn sin_cos_rad(radians: f64) -> (f64, f64) {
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
pub(crate) fn sin_cos_deg(degrees: f64) -> (f64, f64) {
    sin_cos_rad(deg_to_rad(degrees))
}

/// Deterministic sine for degrees.
pub(crate) fn sin_deg(degrees: f64) -> f64 {
    sin_cos_deg(degrees).0
}

/// Deterministic cosine for degrees.
pub(crate) fn cos_deg(degrees: f64) -> f64 {
    sin_cos_deg(degrees).1
}

/// Deterministic `e^x` via range reduction and a fixed Taylor series.
pub(crate) fn exp_f64(x: f64) -> f64 {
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
pub(crate) fn ln_f64(x: f64) -> f64 {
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
    // mantissa in [1, 2): ln(m) = 2 * atanh((m - 1) / (m + 1)).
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

/// Deterministic square root via fixed-iteration Newton-Raphson (no libm).
pub(crate) fn sqrt_f64(x: f64) -> f64 {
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
pub(crate) fn pow_f64(base: f64, exp: f64) -> f64 {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-10, "{a} != {b}");
    }

    #[test]
    fn trig_matches_known_angles() {
        approx(sin_deg(0.0), 0.0);
        approx(cos_deg(0.0), 1.0);
        approx(sin_deg(90.0), 1.0);
        approx(cos_deg(90.0), 0.0);
        approx(sin_deg(180.0), 0.0);
        approx(cos_deg(180.0), -1.0);
        approx(sin_deg(270.0), -1.0);
        approx(cos_deg(270.0), 0.0);
        approx(sin_deg(30.0), 0.5);
        approx(cos_deg(60.0), 0.5);
        let (s, c) = sin_cos_deg(45.0);
        approx(s, c);
        approx(s * s + c * c, 1.0);
    }

    #[test]
    fn exp_and_ln_round_trip() {
        for x in [-4.0, -1.0, -0.25, 0.0, 0.25, 1.0, 4.0] {
            approx(ln_f64(exp_f64(x)), x);
        }
        approx(exp_f64(0.0), 1.0);
        approx(ln_f64(1.0), 0.0);
    }

    #[test]
    fn pow_matches_simple_cases() {
        approx(pow_f64(4.0, 0.5), 2.0);
        approx(pow_f64(2.0, 3.0), 8.0);
        approx(pow_f64(0.0, 2.0), 0.0);
        approx(pow_f64(1.0, 7.0), 1.0);
    }
}
