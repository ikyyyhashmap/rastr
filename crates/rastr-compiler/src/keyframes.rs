//! Keyframe tracks, easing curves, and deterministic curve evaluation.
//!
//! A [`Track`] is an ordered list of keyframes `{ frame, value, ease_out }`.
//! Evaluation at a frame is deterministic and never extrapolates beyond the
//! first/last keyframe: before the first key the first value is held, after the
//! last key the last value is held. Between keys, `ease_out` of the earlier
//! keyframe shapes the normalized progress.
//!
//! All curve solvers use fixed iteration caps with pure arithmetic (no libm
//! calls) so results are byte-identical across platforms.

use crate::math::{exp_f64, pow_f64, sin_cos_rad};
use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};

/// Easing curve applied from one keyframe to the next (`ease_out`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Curve {
    /// Hold the previous keyframe's value until the next keyframe.
    Hold,
    /// Linear progress.
    Linear,
    /// Quadratic ease-in: `u * u`.
    EaseIn,
    /// Quadratic ease-out: `1 - (1 - u)^2`.
    EaseOut,
    /// Smooth cubic ease-in-out.
    EaseInOut,
    /// CSS-style cubic Bézier timing function `(x1, y1, x2, y2)` with
    /// `x1, x2` in `[0, 1]`; `y1, y2` may overshoot.
    CubicBezier(f64, f64, f64, f64),
    /// Damped harmonic oscillator with unit initial velocity at `u = 0`,
    /// settling to `1.0` at `u = 1`.
    Spring {
        /// Spring stiffness constant (`k > 0`).
        stiffness: f64,
        /// Damping coefficient (`c >= 0`).
        damping: f64,
        /// Mass (`m > 0`).
        mass: f64,
    },
    /// Classic ease-out bounce curve.
    Bounce,
    /// Elastic ease-out curve.
    Elastic,
    /// Repeating sawtooth oscillator with `period` cycles across the key span.
    Cyclic {
        /// Number of cycles (`>= 1`).
        period: u64,
    },
}

impl Curve {
    /// Applies the curve to normalized progress `u` in `[0, 1]`.
    pub fn apply(self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Self::Hold => {
                if u >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Linear => u,
            Self::EaseIn => u * u,
            Self::EaseOut => 1.0 - (1.0 - u) * (1.0 - u),
            Self::EaseInOut => {
                if u < 0.5 {
                    4.0 * u * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(3) / 2.0
                }
            }
            Self::CubicBezier(x1, y1, x2, y2) => cubic_bezier_ease(u, x1, y1, x2, y2),
            Self::Spring {
                stiffness,
                damping,
                mass,
            } => spring_ease(u, stiffness, damping, mass),
            Self::Bounce => ease_out_bounce(u),
            Self::Elastic => {
                if u <= 0.0 {
                    0.0
                } else if u >= 1.0 {
                    1.0
                } else {
                    let c4 = 2.0 * crate::math::PI / 3.0;
                    pow_f64(2.0, -10.0 * u) * sin_cos_rad((u * 10.0 - 0.75) * c4).0 + 1.0
                }
            }
            Self::Cyclic { period } => {
                let p = period.max(1) as f64;
                let scaled = u * p;
                scaled - scaled.floor()
            }
        }
    }
}

fn ease_out_bounce(u: f64) -> f64 {
    const N1: f64 = 7.5625;
    const D1: f64 = 2.75;
    if u < 1.0 / D1 {
        N1 * u * u
    } else if u < 2.0 / D1 {
        let t = u - 1.5 / D1;
        N1 * t * t + 0.75
    } else if u < 2.5 / D1 {
        let t = u - 2.25 / D1;
        N1 * t * t + 0.9375
    } else {
        let t = u - 2.625 / D1;
        N1 * t * t + 0.984375
    }
}

impl Curve {
    /// Validates finite parameters and legal control point ranges.
    pub fn validate(&self) -> Result<(), String> {
        match *self {
            Self::Hold
            | Self::Linear
            | Self::EaseIn
            | Self::EaseOut
            | Self::EaseInOut
            | Self::Bounce
            | Self::Elastic => Ok(()),
            Self::Cyclic { period } => {
                if period == 0 {
                    Err("cyclic period must be >= 1 cycle".to_string())
                } else {
                    Ok(())
                }
            }
            Self::CubicBezier(x1, y1, x2, y2) => {
                if !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
                    return Err("cubic_bezier control points must be finite".to_string());
                }
                if !(0.0..=1.0).contains(&x1) || !(0.0..=1.0).contains(&x2) {
                    return Err(format!(
                        "cubic_bezier x1/x2 must be within [0, 1], found ({x1}, {x2})"
                    ));
                }
                Ok(())
            }
            Self::Spring {
                stiffness,
                damping,
                mass,
            } => {
                if !stiffness.is_finite() || !damping.is_finite() || !mass.is_finite() {
                    return Err("spring parameters must be finite".to_string());
                }
                if stiffness <= 0.0 {
                    return Err(format!("spring stiffness must be > 0, found {stiffness}"));
                }
                if damping < 0.0 {
                    return Err(format!("spring damping must be >= 0, found {damping}"));
                }
                if mass <= 0.0 {
                    return Err(format!("spring mass must be > 0, found {mass}"));
                }
                Ok(())
            }
        }
    }
}

/// Solves a CSS cubic Bézier timing function `(0,0)-(x1,y1)-(x2,y2)-(1,1)` at
/// progress `u`. Uses Newton-Raphson with a bisection fallback, capped at a
/// fixed number of iterations.
fn cubic_bezier_ease(u: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let x1 = x1.clamp(0.0, 1.0);
    let x2 = x2.clamp(0.0, 1.0);
    if (x1 - y1).abs() < 1e-15 && (x2 - y2).abs() < 1e-15 {
        return u;
    }

    let sample_x = |t: f64| -> f64 {
        let mt = 1.0 - t;
        3.0 * mt * mt * t * x1 + 3.0 * mt * t * t * x2 + t * t * t
    };
    let sample_y = |t: f64| -> f64 {
        let mt = 1.0 - t;
        3.0 * mt * mt * t * y1 + 3.0 * mt * t * t * y2 + t * t * t
    };
    let derivative_x = |t: f64| -> f64 {
        let mt = 1.0 - t;
        3.0 * mt * mt * x1 + 6.0 * mt * t * (x2 - x1) + 3.0 * t * t * (1.0 - x2)
    };

    // Find t such that sample_x(t) == u.
    let mut t = u;
    for _ in 0..8 {
        let dx = sample_x(t) - u;
        if dx.abs() < 1e-9 {
            return sample_y(t);
        }
        let slope = derivative_x(t);
        if slope.abs() < 1e-12 {
            break;
        }
        t -= dx / slope;
        if t <= 0.0 || t >= 1.0 {
            break;
        }
    }

    // Bisection fallback with a fixed iteration cap.
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    let mut t = u.clamp(0.0, 1.0);
    for _ in 0..64 {
        let x = sample_x(t);
        if (x - u).abs() < 1e-9 {
            return sample_y(t);
        }
        if x < u {
            lo = t;
        } else {
            hi = t;
        }
        t = 0.5 * (lo + hi);
    }
    sample_y(t)
}

/// Deterministic damped spring easing.
///
/// The displacement response `d(t)` solves `m d'' + c d' + k d = 0` with
/// `d(0) = 0`, `d'(0) = 1`, and the eased output is normalized so the curve
/// ends at `1.0` at `u = 1`:
/// - underdamped: `1 - e^{-ζωt}(cos(ω_d t) + (ζω/ω_d) sin(ω_d t))`
/// - critically damped: `1 - e^{-ωt}(1 + ωt)`
/// - overdamped: analytic sum of two real exponentials
///
/// The result is normalized by the value at `u = 1` so trajectories land
/// exactly on the next keyframe.
fn spring_ease(u: f64, stiffness: f64, damping: f64, mass: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    if u >= 1.0 {
        return 1.0;
    }
    let m = mass;
    let c = damping;
    let k = stiffness;
    if m <= 0.0 || k <= 0.0 || c < 0.0 {
        return u;
    }
    let omega0 = (k / m).sqrt();
    let zeta = c / (2.0 * (k * m).sqrt());

    let response = |t: f64| -> f64 {
        if zeta < 1.0 - 1e-9 {
            let omega_d = omega0 * (1.0 - zeta * zeta).sqrt();
            let decay = exp_f64(-zeta * omega0 * t);
            let (s, co) = sin_cos_rad(omega_d * t);
            1.0 - decay * (co + (zeta * omega0 / omega_d) * s)
        } else if zeta <= 1.0 + 1e-9 {
            let decay = exp_f64(-omega0 * t);
            1.0 - decay * (1.0 + omega0 * t)
        } else {
            let root = (zeta * zeta - 1.0).sqrt();
            let r1 = -omega0 * (zeta - root);
            let r2 = -omega0 * (zeta + root);
            let c1 = 1.0 / (r2 - r1);
            let c2 = -c1;
            // response = 1 + c2 e^{r1 t} + c1 e^{r2 t}
            1.0 + c2 * exp_f64(r1 * t) + c1 * exp_f64(r2 * t)
        }
    };

    let end = response(1.0);
    let value = response(u);
    if end.abs() < 1e-12 || !end.is_finite() {
        return u;
    }
    let normalized = value / end;
    if normalized.is_finite() {
        normalized
    } else {
        u
    }
}

impl<'de> Deserialize<'de> for Curve {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_curve_value(&value).map_err(serde::de::Error::custom)
    }
}

fn parse_curve_value(value: &serde_yaml_ng::Value) -> Result<Curve, String> {
    match value {
        serde_yaml_ng::Value::String(name) => parse_curve_name(name),
        serde_yaml_ng::Value::Sequence(items) if items.len() == 4 => {
            let x1 = number(items, 0, "cubic_bezier x1")?;
            let y1 = number(items, 1, "cubic_bezier y1")?;
            let x2 = number(items, 2, "cubic_bezier x2")?;
            let y2 = number(items, 3, "cubic_bezier y2")?;
            Ok(Curve::CubicBezier(x1, y1, x2, y2))
        }
        serde_yaml_ng::Value::Mapping(map) => parse_curve_map(map),
        _ => Err("expected a curve name (`linear`, `ease_in`, ...), a `{ cubic_bezier: [x1, y1, x2, y2] }` mapping, or a `{ spring: { stiffness, damping, mass } }` mapping".to_string()),
    }
}

fn parse_curve_name(name: &str) -> Result<Curve, String> {
    match name {
        "hold" | "step" => Ok(Curve::Hold),
        "linear" => Ok(Curve::Linear),
        "ease_in" => Ok(Curve::EaseIn),
        "ease_out" => Ok(Curve::EaseOut),
        "ease_in_out" => Ok(Curve::EaseInOut),
        "bounce" => Ok(Curve::Bounce),
        "elastic" => Ok(Curve::Elastic),
        "cyclic" => {
            Err("curve `cyclic` requires a period; use `{ cyclic: { period: <u64> } }`".to_string())
        }
        other => Err(format!(
            "unknown curve `{other}`; expected hold, linear, ease_in, ease_out, ease_in_out, bounce, elastic, cyclic, cubic_bezier, or spring"
        )),
    }
}

fn parse_curve_map(map: &serde_yaml_ng::Mapping) -> Result<Curve, String> {
    let entries: Vec<(&serde_yaml_ng::Value, &serde_yaml_ng::Value)> = map.iter().collect();
    if let Some((key, type_value)) = entries.iter().find(|(k, _)| key_is(k, "type")) {
        let _ = key;
        let type_name = type_value
            .as_str()
            .ok_or_else(|| "curve `type` must be a string".to_string())?;
        let mut fields = serde_yaml_ng::Mapping::new();
        for (k, v) in &entries {
            if !key_is(k, "type") {
                fields.insert((*k).clone(), (*v).clone());
            }
        }
        return parse_tagged_curve(type_name, &fields);
    }
    if entries.len() == 1 {
        let (key, value) = entries[0];
        if let Some(name) = key.as_str() {
            if name == "cubic_bezier" {
                if let Some(items) = value.as_sequence() {
                    if items.len() != 4 {
                        return Err("cubic_bezier expects 4 numbers [x1, y1, x2, y2]".to_string());
                    }
                    return Ok(Curve::CubicBezier(
                        number(items, 0, "cubic_bezier x1")?,
                        number(items, 1, "cubic_bezier y1")?,
                        number(items, 2, "cubic_bezier x2")?,
                        number(items, 3, "cubic_bezier y2")?,
                    ));
                }
            }
            if name == "spring" {
                if let Some(mapping) = value.as_mapping() {
                    return parse_tagged_curve(name, mapping);
                }
                return Err("spring requires a mapping { stiffness, damping, mass }".to_string());
            }
            if name == "cyclic" {
                if let Some(mapping) = value.as_mapping() {
                    return parse_tagged_curve(name, mapping);
                }
                return Err("cyclic requires a mapping { period: <u64> }".to_string());
            }
            if name == "bounce" || name == "elastic" {
                return parse_curve_name(name);
            }
            if let Ok(simple) = parse_curve_name(name) {
                return Ok(simple);
            }
        }
    }
    Err("unrecognized curve mapping; expected `cubic_bezier` or `spring`".to_string())
}

fn parse_tagged_curve(name: &str, fields: &serde_yaml_ng::Mapping) -> Result<Curve, String> {
    match name {
        "hold" | "step" | "linear" | "ease_in" | "ease_out" | "ease_in_out" | "bounce"
        | "elastic" => {
            if !fields.is_empty() {
                return Err(format!("curve `{name}` does not accept fields"));
            }
            parse_curve_name(name)
        }
        "cyclic" => {
            for key in fields.keys() {
                let key_name = key.as_str().unwrap_or("");
                if key_name != "period" {
                    return Err(format!(
                        "unknown cyclic curve field `{key_name}`; expected period"
                    ));
                }
            }
            let value = fields
                .get(serde_yaml_ng::Value::String("period".to_string()))
                .ok_or_else(|| "curve field `period` is required".to_string())?;
            let period = value
                .as_u64()
                .ok_or_else(|| "curve field `period` must be a non-negative integer".to_string())?;
            Ok(Curve::Cyclic { period })
        }
        "cubic_bezier" => {
            let x1 = field_number(fields, "x1")?;
            let y1 = field_number(fields, "y1")?;
            let x2 = field_number(fields, "x2")?;
            let y2 = field_number(fields, "y2")?;
            Ok(Curve::CubicBezier(x1, y1, x2, y2))
        }
        "spring" => {
            let stiffness = field_number(fields, "stiffness")?;
            let damping = field_number(fields, "damping")?;
            let mass = field_number(fields, "mass")?;
            Ok(Curve::Spring {
                stiffness,
                damping,
                mass,
            })
        }
        other => Err(format!(
            "unknown curve type `{other}`; expected cubic_bezier or spring"
        )),
    }
}

fn key_is(key: &serde_yaml_ng::Value, expected: &str) -> bool {
    key.as_str().is_some_and(|s| s == expected)
}

fn number(items: &[serde_yaml_ng::Value], index: usize, what: &str) -> Result<f64, String> {
    items[index]
        .as_f64()
        .ok_or_else(|| format!("{what} must be a number"))
}

fn field_number(fields: &serde_yaml_ng::Mapping, name: &str) -> Result<f64, String> {
    let value = fields
        .get(serde_yaml_ng::Value::String(name.to_string()))
        .ok_or_else(|| format!("curve field `{name}` is required"))?;
    value
        .as_f64()
        .ok_or_else(|| format!("curve field `{name}` must be a number"))
}

/// A single keyframe in a track.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keyframe<T> {
    /// Integer frame index of this key.
    pub frame: u64,
    /// Value held at this key.
    pub value: T,
    /// Curve shaping progress from this key to the next.
    pub ease_out: Curve,
}

/// An ordered animation track over integer frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Track<T> {
    /// Keyframes ordered by strictly increasing frame index.
    pub keyframes: Vec<Keyframe<T>>,
}

impl<'de, T: Deserialize<'de> + Lerp> Deserialize<'de> for Track<T> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct TrackVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for TrackVisitor<T> {
            type Value = Vec<Keyframe<T>>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a sequence of keyframes or a mapping { keyframes: [...] }")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut keyframes = Vec::new();
                while let Some(key) = seq.next_element::<Keyframe<T>>()? {
                    keyframes.push(key);
                }
                Ok(keyframes)
            }

            fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut keyframes = None;
                while let Some(key) = access.next_key::<String>()? {
                    if key == "keyframes" {
                        if keyframes.is_some() {
                            return Err(de::Error::duplicate_field("keyframes"));
                        }
                        keyframes = Some(access.next_value::<Vec<Keyframe<T>>>()?);
                    } else {
                        return Err(de::Error::unknown_field(&key, &["keyframes"]));
                    }
                }
                keyframes.ok_or_else(|| de::Error::missing_field("keyframes"))
            }
        }

        let keyframes = deserializer.deserialize_any(TrackVisitor(std::marker::PhantomData))?;
        Track::new(keyframes).map_err(de::Error::custom)
    }
}

/// Types interpolated by [`Track::sample`].
pub trait Lerp: Clone {
    /// Linearly interpolates `self -> other` at clamped progress `u`.
    fn lerp(&self, other: &Self, u: f64) -> Self;
}

impl Lerp for f64 {
    fn lerp(&self, other: &Self, u: f64) -> Self {
        self + (other - self) * u
    }
}

impl Lerp for [f64; 3] {
    fn lerp(&self, other: &Self, u: f64) -> Self {
        [
            self[0] + (other[0] - self[0]) * u,
            self[1] + (other[1] - self[1]) * u,
            self[2] + (other[2] - self[2]) * u,
        ]
    }
}

impl Lerp for [f64; 2] {
    fn lerp(&self, other: &Self, u: f64) -> Self {
        [
            self[0] + (other[0] - self[0]) * u,
            self[1] + (other[1] - self[1]) * u,
        ]
    }
}

impl<T: Lerp> Track<T> {
    /// Creates a validated track from keyframes.
    ///
    /// Returns `Err` if the keyframe list is empty or frames are not strictly
    /// increasing.
    pub fn new(keyframes: Vec<Keyframe<T>>) -> Result<Self, String> {
        if keyframes.is_empty() {
            return Err("track must contain at least one keyframe".to_string());
        }
        for pair in keyframes.windows(2) {
            if pair[0].frame >= pair[1].frame {
                return Err(format!(
                    "track keyframes must be strictly increasing by frame: {} then {}",
                    pair[0].frame, pair[1].frame
                ));
            }
        }
        Ok(Self { keyframes })
    }

    /// Returns the first keyframe frame.
    pub fn first_frame(&self) -> u64 {
        self.keyframes[0].frame
    }

    /// Returns the last keyframe frame.
    pub fn last_frame(&self) -> u64 {
        self.keyframes[self.keyframes.len() - 1].frame
    }

    /// Samples the track at integer frame `frame`.
    ///
    /// Holds the first value before the first key and the last value after the
    /// last key; never extrapolates.
    pub fn sample(&self, frame: u64) -> T {
        self.sample_f64(frame as f64)
    }

    /// Samples the track at a (possibly fractional) frame time.
    ///
    /// Used for sub-frame motion blur. Holds boundary values outside the key
    /// range and never extrapolates.
    pub fn sample_f64(&self, frame: f64) -> T {
        let first = &self.keyframes[0];
        if frame <= first.frame as f64 {
            return first.value.clone();
        }
        let last = &self.keyframes[self.keyframes.len() - 1];
        if frame >= last.frame as f64 {
            return last.value.clone();
        }
        for pair in self.keyframes.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            let a_frame = a.frame as f64;
            let b_frame = b.frame as f64;
            if frame >= a_frame && frame < b_frame {
                let u = (frame - a_frame) / (b_frame - a_frame);
                let e = a.ease_out.apply(u);
                return a.value.lerp(&b.value, e);
            }
        }
        last.value.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(values: &[(u64, f64, Curve)]) -> Result<Track<f64>, String> {
        Track::new(
            values
                .iter()
                .map(|(frame, value, ease_out)| Keyframe {
                    frame: *frame,
                    value: *value,
                    ease_out: *ease_out,
                })
                .collect(),
        )
    }

    #[test]
    fn cubic_bezier_hits_endpoints_and_linear_identity() {
        let curve = Curve::CubicBezier(0.25, 0.1, 0.25, 1.0);
        assert!((curve.apply(0.0) - 0.0).abs() < 1e-9);
        assert!((curve.apply(1.0) - 1.0).abs() < 1e-9);
        let linear = Curve::CubicBezier(0.0, 0.0, 1.0, 1.0);
        assert!((linear.apply(0.37) - 0.37).abs() < 1e-9);
    }

    #[test]
    fn cubic_bezier_midpoint_is_deterministic_and_monotone() {
        let curve = Curve::CubicBezier(0.42, 0.0, 0.58, 1.0);
        let mid = curve.apply(0.5);
        assert!(
            (mid - 0.5).abs() < 1e-6,
            "symmetric bezier midpoint = {mid}"
        );
        let mut previous = 0.0;
        for step in 1..=20 {
            let u = step as f64 / 20.0;
            let value = curve.apply(u);
            assert!(value >= previous - 1e-9, "must be monotone at u={u}");
            previous = value;
        }
        assert_eq!(curve.apply(0.3).to_bits(), curve.apply(0.3).to_bits());
    }

    #[test]
    fn cubic_bezier_overshoot_is_allowed_in_y() {
        let curve = Curve::CubicBezier(0.2, 1.6, 0.4, 1.0);
        let max = (1..100)
            .map(|step| curve.apply(step as f64 / 100.0))
            .fold(0.0_f64, f64::max);
        assert!(max > 1.0, "expected y overshoot, max was {max}");
        assert_eq!(curve.apply(0.0), 0.0);
        assert_eq!(curve.apply(1.0), 1.0);
    }

    #[test]
    fn spring_is_deterministic_and_endpoint_exact() {
        let curve = Curve::Spring {
            stiffness: 180.0,
            damping: 12.0,
            mass: 1.0,
        };
        assert_eq!(curve.apply(0.0), 0.0);
        assert_eq!(curve.apply(1.0), 1.0);
        let a = curve.apply(0.37);
        let b = curve.apply(0.37);
        assert_eq!(a.to_bits(), b.to_bits());
        assert!(a.is_finite());
    }

    #[test]
    fn spring_under_critically_and_over_damped_are_finite() {
        for (k, c, m) in [
            (100.0, 5.0, 1.0),
            (100.0, 20.0, 1.0),
            (100.0, 50.0, 2.0),
            (300.0, 0.0, 0.5),
        ] {
            let curve = Curve::Spring {
                stiffness: k,
                damping: c,
                mass: m,
            };
            for step in 0..=10 {
                let v = curve.apply(step as f64 / 10.0);
                assert!(v.is_finite(), "spring{k}/{c}/{m} at {step} = {v}");
            }
            assert_eq!(curve.apply(0.0), 0.0);
            assert_eq!(curve.apply(1.0), 1.0);
        }
    }

    #[test]
    fn hold_curve_steps_only_at_next_key() -> Result<(), String> {
        let t = track(&[(0, 10.0, Curve::Hold), (10, 20.0, Curve::Linear)])?;
        assert_eq!(t.sample(0), 10.0);
        assert_eq!(t.sample(9), 10.0);
        assert_eq!(t.sample(10), 20.0);
        Ok(())
    }

    #[test]
    fn track_between_keys_uses_ease_out_and_holds_outside() -> Result<(), Box<dyn std::error::Error>>
    {
        let t = track(&[(10, 0.0, Curve::Linear), (20, 100.0, Curve::Linear)])?;
        assert_eq!(t.sample(0), 0.0);
        assert_eq!(t.sample(9), 0.0);
        assert_eq!(t.sample(10), 0.0);
        assert_eq!(t.sample(15), 50.0);
        assert_eq!(t.sample(20), 100.0);
        assert_eq!(t.sample(99), 100.0);
        Ok(())
    }

    #[test]
    fn track_rejects_empty_or_duplicate_frames() {
        assert!(Track::<f64>::new(vec![]).is_err());
        let duplicate = Track::new(vec![
            Keyframe {
                frame: 5,
                value: 1.0,
                ease_out: Curve::Linear,
            },
            Keyframe {
                frame: 5,
                value: 2.0,
                ease_out: Curve::Linear,
            },
        ]);
        assert!(duplicate.is_err());
    }

    #[test]
    fn vector_track_lerps_both_components() -> Result<(), String> {
        let t = Track::new(vec![
            Keyframe {
                frame: 0,
                value: [0.0, 10.0],
                ease_out: Curve::Linear,
            },
            Keyframe {
                frame: 4,
                value: [8.0, 2.0],
                ease_out: Curve::Linear,
            },
        ])?;
        assert_eq!(t.sample(2), [4.0, 6.0]);
        Ok(())
    }
}

#[cfg(test)]
mod motion_curve_tests {
    use super::*;

    #[test]
    fn bounce_elastic_cyclic_are_deterministic_and_bounded() {
        let curves = [Curve::Bounce, Curve::Elastic, Curve::Cyclic { period: 3 }];
        for curve in curves {
            for step in 0..=20 {
                let u = step as f64 / 20.0;
                let a = curve.apply(u);
                let b = curve.apply(u);
                assert_eq!(a.to_bits(), b.to_bits());
                assert!(a.is_finite());
            }
        }
        assert_eq!(Curve::Bounce.apply(0.0), 0.0);
        assert_eq!(Curve::Bounce.apply(1.0), 1.0);
        assert_eq!(Curve::Elastic.apply(0.0), 0.0);
        assert_eq!(Curve::Elastic.apply(1.0), 1.0);
        let cyclic = Curve::Cyclic { period: 4 };
        assert!((cyclic.apply(0.25) - 0.0).abs() < 1e-12);
        assert!((cyclic.apply(0.375) - 0.5).abs() < 1e-12);
    }
}
