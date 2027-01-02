//! Strict serde deserializers and YAML value parsers.

use super::error::CompileError;
use super::schema::{
    AnimScalar, AnimVec2, Ease, OverrideFieldsSpec, ParamOverrides, PhysicsSpec, RepeatMode,
};
use crate::keyframes::{Curve, Keyframe, Track};
use rastr_ir::{Rational, Rgb};
use serde::Deserialize;
use serde::de::{self, Deserializer, SeqAccess, Visitor};
use std::collections::BTreeMap;
use std::fmt;

pub(super) fn parse_pair_value(
    value: &serde_yaml_ng::Value,
    what: &str,
) -> Result<[f64; 2], String> {
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("`{what}` must be a 2-number array"))?;
    if items.len() != 2 {
        return Err(format!("`{what}` must have exactly 2 numbers"));
    }
    Ok([
        items[0]
            .as_f64()
            .ok_or_else(|| format!("`{what}[0]` must be a number"))?,
        items[1]
            .as_f64()
            .ok_or_else(|| format!("`{what}[1]` must be a number"))?,
    ])
}

pub(super) fn parse_repeat_mode(value: &serde_yaml_ng::Value) -> Result<RepeatMode, String> {
    if let Some(name) = value.as_str() {
        if name.eq_ignore_ascii_case("linear") {
            return Ok(RepeatMode::Linear);
        }
        return Err(format!(
            "repeat mode `{name}` requires parameters; use a mapping `{name}: {{...}}`"
        ));
    }
    let map = value
        .as_mapping()
        .ok_or_else(|| "repeat `mode` must be a string or mapping".to_string())?;
    let (kind, fields) = if let Some(kind) = map
        .get(serde_yaml_ng::Value::String("type".to_string()))
        .and_then(serde_yaml_ng::Value::as_str)
    {
        let mut copy = map.clone();
        copy.remove(serde_yaml_ng::Value::String("type".to_string()));
        (kind.to_string(), copy)
    } else if map.len() == 1 {
        let (key, inner) = map
            .iter()
            .next()
            .ok_or_else(|| "empty repeat mode".to_string())?;
        let kind = key
            .as_str()
            .ok_or_else(|| "repeat mode keys must be strings".to_string())?
            .to_string();
        let inner_map = inner
            .as_mapping()
            .ok_or_else(|| "repeat mode value must be a mapping".to_string())?
            .clone();
        (kind, inner_map)
    } else {
        return Err("repeat mode requires `type` or a single mode key".to_string());
    };
    let lower = kind.to_ascii_lowercase();
    match lower.as_str() {
        "linear" => {
            if !fields.is_empty() {
                return Err("linear repeat mode accepts no fields".to_string());
            }
            Ok(RepeatMode::Linear)
        }
        "radial" => {
            for key in fields.keys() {
                let name = key.as_str().unwrap_or("");
                if !matches!(name, "radius" | "start_deg" | "sweep_deg") {
                    return Err(format!(
                        "unknown radial repeat field `{name}`; expected radius, start_deg, sweep_deg"
                    ));
                }
            }
            let get_num = |key: &str, default: f64| -> Result<f64, String> {
                match fields.get(serde_yaml_ng::Value::String(key.to_string())) {
                    None => Ok(default),
                    Some(v) => v
                        .as_f64()
                        .ok_or_else(|| format!("radial `{key}` must be a number")),
                }
            };
            Ok(RepeatMode::Radial {
                radius: get_num("radius", 0.0)?,
                start_deg: get_num("start_deg", 0.0)?,
                sweep_deg: get_num("sweep_deg", 360.0)?,
            })
        }
        "grid" => {
            for key in fields.keys() {
                let name = key.as_str().unwrap_or("");
                if !matches!(name, "cols" | "spacing") {
                    return Err(format!(
                        "unknown grid repeat field `{name}`; expected cols, spacing"
                    ));
                }
            }
            let cols = fields
                .get(serde_yaml_ng::Value::String("cols".to_string()))
                .ok_or_else(|| "grid repeat requires `cols`".to_string())?
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| "grid repeat `cols` must be a u32".to_string())?;
            let spacing = match fields.get(serde_yaml_ng::Value::String("spacing".to_string())) {
                Some(value) => parse_pair_value(value, "spacing")?,
                None => [0.0, 0.0],
            };
            Ok(RepeatMode::Grid { cols, spacing })
        }
        other => Err(format!(
            "unknown repeat mode `{other}`; expected linear, radial, or grid"
        )),
    }
}

const OVERRIDE_FIELD_NAMES: &[&str] = &[
    "pos",
    "dim",
    "anchor",
    "scale",
    "rotation",
    "skew",
    "opacity",
    "fill",
    "blend",
    "shape",
    "corner_radius",
    "sampling",
    "effects",
];

pub(super) fn parse_param_overrides(
    value: &serde_yaml_ng::Value,
) -> Result<ParamOverrides, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "param_overrides must be a mapping".to_string())?;
    if map.is_empty() {
        return Ok(ParamOverrides::default());
    }
    let first_key = map
        .keys()
        .next()
        .and_then(serde_yaml_ng::Value::as_str)
        .ok_or_else(|| "param_overrides keys must be strings".to_string())?;
    let is_direct = OVERRIDE_FIELD_NAMES.contains(&first_key);
    if is_direct {
        for key in map.keys() {
            let name = key.as_str().unwrap_or("");
            if !OVERRIDE_FIELD_NAMES.contains(&name) {
                return Err(format!(
                    "param_overrides mixes override fields and element ids (`{name}`)"
                ));
            }
        }
        let global: OverrideFieldsSpec =
            serde_yaml_ng::from_value(value.clone()).map_err(|error| error.to_string())?;
        Ok(ParamOverrides {
            global,
            per_element: BTreeMap::new(),
        })
    } else {
        let mut per_element = BTreeMap::new();
        for (key, inner) in map {
            let id = key
                .as_str()
                .ok_or_else(|| "param_overrides element ids must be strings".to_string())?;
            if !inner.is_mapping() {
                return Err(format!(
                    "param_overrides for element `{id}` must be a mapping of override fields"
                ));
            }
            let fields: OverrideFieldsSpec =
                serde_yaml_ng::from_value(inner.clone()).map_err(|error| error.to_string())?;
            per_element.insert(id.to_string(), fields);
        }
        Ok(ParamOverrides {
            global: OverrideFieldsSpec::default(),
            per_element,
        })
    }
}

pub(super) fn parse_fps(value: &str) -> Result<Rational, CompileError> {
    let invalid = || CompileError::InvalidFpsFormat {
        value: value.to_string(),
    };
    let Some((num_str, den_str)) = value.split_once('/') else {
        return Err(invalid());
    };
    if den_str.contains('/') {
        return Err(invalid());
    }
    let num = parse_decimal_u32(num_str).ok_or_else(invalid)?;
    let den = parse_decimal_u32(den_str).ok_or_else(invalid)?;
    if den == 0 {
        return Err(CompileError::ZeroFpsDenominator {
            value: value.to_string(),
        });
    }
    if num == 0 {
        return Err(CompileError::ZeroFpsNumerator {
            value: value.to_string(),
        });
    }
    Ok(Rational { num, den })
}

/// Parses a strict unsigned decimal integer (ASCII digits only, no signs).
pub(crate) fn parse_decimal_u32(text: &str) -> Option<u32> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<u32>().ok()
}

pub(crate) fn parse_color(context: &str, value: &str) -> Result<Rgb, CompileError> {
    let invalid = || CompileError::InvalidColor {
        context: context.to_string(),
        value: value.to_string(),
    };
    let Some(hex) = value.strip_prefix('#') else {
        return Err(invalid());
    };
    if hex.len() != 6 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid());
    }
    let mut rgb = [0_u8; 3];
    for (component, byte) in rgb.iter_mut().enumerate() {
        let start = component * 2;
        *byte = u8::from_str_radix(&hex[start..start + 2], 16).map_err(|_| invalid())?;
    }
    Ok(Rgb(rgb))
}

fn de_exact_two_u64<'de, D>(deserializer: D) -> Result<[u64; 2], D::Error>
where
    D: Deserializer<'de>,
{
    struct TwoU64Visitor;
    impl<'de> Visitor<'de> for TwoU64Visitor {
        type Value = [u64; 2];
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an array of exactly two unsigned integers `[a, b]`")
        }
        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let first = seq
                .next_element::<u64>()?
                .ok_or_else(|| de::Error::invalid_length(0, &self))?;
            let second = seq
                .next_element::<u64>()?
                .ok_or_else(|| de::Error::invalid_length(1, &self))?;
            if seq.next_element::<de::IgnoredAny>()?.is_some() {
                return Err(de::Error::invalid_length(3, &self));
            }
            Ok([first, second])
        }
    }
    deserializer.deserialize_seq(TwoU64Visitor)
}

pub(super) fn de_exact_two_f64<'de, D>(deserializer: D) -> Result<[f64; 2], D::Error>
where
    D: Deserializer<'de>,
{
    struct TwoF64Visitor;
    impl<'de> Visitor<'de> for TwoF64Visitor {
        type Value = [f64; 2];
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an array of exactly two numbers `[x, y]`")
        }
        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let first = seq
                .next_element::<f64>()?
                .ok_or_else(|| de::Error::invalid_length(0, &self))?;
            let second = seq
                .next_element::<f64>()?
                .ok_or_else(|| de::Error::invalid_length(1, &self))?;
            if seq.next_element::<de::IgnoredAny>()?.is_some() {
                return Err(de::Error::invalid_length(3, &self));
            }
            Ok([first, second])
        }
    }
    deserializer.deserialize_seq(TwoF64Visitor)
}

pub(super) fn de_opt_exact_two_u64<'de, D>(deserializer: D) -> Result<Option<[u64; 2]>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Some(de_exact_two_u64(deserializer)?))
}

pub(super) fn de_opt_exact_two_f64<'de, D>(deserializer: D) -> Result<Option<[f64; 2]>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Some(de_exact_two_f64(deserializer)?))
}

impl<'de> Deserialize<'de> for AnimVec2 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_anim_vec2(&value).map_err(serde::de::Error::custom)
    }
}

pub(super) fn parse_anim_vec2(value: &serde_yaml_ng::Value) -> Result<AnimVec2, String> {
    if let Some(items) = value.as_sequence() {
        if items.len() != 2 {
            return Err(format!(
                "expected a 2-element vector `[x, y]`, found {} elements",
                items.len()
            ));
        }
        return Ok(AnimVec2::Static([
            number_at(items, 0, "vector[0]")?,
            number_at(items, 1, "vector[1]")?,
        ]));
    }
    let map = value
        .as_mapping()
        .ok_or_else(|| "expected a 2-element vector or a mapping".to_string())?;
    if map.contains_key(serde_yaml_ng::Value::String("keyframes".to_string())) {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct TrackFields {
            keyframes: Vec<Keyframe<[f64; 2]>>,
        }
        let fields: TrackFields =
            serde_yaml_ng::from_value(value.clone()).map_err(|e| e.to_string())?;
        let track = Track::new(fields.keyframes)?;
        return Ok(AnimVec2::Track(track));
    }
    let from = map_get_seq2(map, "from")?;
    let to = map_get_seq2(map, "to")?;
    let curve_value = map
        .get(serde_yaml_ng::Value::String("ease".to_string()))
        .or_else(|| map.get(serde_yaml_ng::Value::String("curve".to_string())));
    let (legacy_ease, curve) = match curve_value {
        Some(value) => parse_ease_or_curve(value)?,
        None => (Some(Ease::Linear), None),
    };
    let physics = map
        .get(serde_yaml_ng::Value::String("physics".to_string()))
        .map(|v| serde_yaml_ng::from_value::<PhysicsSpec>(v.clone()))
        .transpose()
        .map_err(|e| e.to_string())?;
    reject_unknown_keys(map, &["from", "to", "ease", "curve", "physics"])?;
    if let Some(ease) = legacy_ease {
        Ok(AnimVec2::Tween {
            from,
            to,
            ease,
            physics,
        })
    } else {
        Ok(AnimVec2::CurveTween {
            from,
            to,
            curve: curve.unwrap_or(Curve::Linear),
            physics,
        })
    }
}

pub(crate) fn parse_anim_scalar(value: &serde_yaml_ng::Value) -> Result<AnimScalar, String> {
    if let Some(number) = value.as_f64() {
        return Ok(AnimScalar::Static(number));
    }
    let map = value
        .as_mapping()
        .ok_or_else(|| "expected a number or a mapping".to_string())?;
    let expr_value = map
        .get(serde_yaml_ng::Value::String("expr".to_string()))
        .or_else(|| map.get(serde_yaml_ng::Value::String("expression".to_string())));
    if let Some(expr_value) = expr_value {
        let has_expr = map.contains_key(serde_yaml_ng::Value::String("expr".to_string()));
        let has_expression =
            map.contains_key(serde_yaml_ng::Value::String("expression".to_string()));
        if has_expr && has_expression {
            return Err(
                "scalar expression cannot specify both `expr` and `expression`".to_string(),
            );
        }
        reject_unknown_keys(map, &["expr", "expression"])?;
        let source = expr_value
            .as_str()
            .ok_or_else(|| "scalar `expr` must be a string".to_string())?
            .to_string();
        let program = crate::expr::ExprProgram::parse(&source)?;
        return Ok(AnimScalar::Expr { source, program });
    }
    if map.contains_key(serde_yaml_ng::Value::String("keyframes".to_string())) {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct TrackFields {
            keyframes: Vec<Keyframe<f64>>,
        }
        let fields: TrackFields =
            serde_yaml_ng::from_value(value.clone()).map_err(|e| e.to_string())?;
        return Ok(AnimScalar::Track(Track::new(fields.keyframes)?));
    }
    let from = map_get_number(map, "from")?;
    let to = map_get_number(map, "to")?;
    let curve_value = map
        .get(serde_yaml_ng::Value::String("ease".to_string()))
        .or_else(|| map.get(serde_yaml_ng::Value::String("curve".to_string())));
    let (_, curve) = match curve_value {
        Some(value) => parse_ease_or_curve(value)?,
        None => (None, Some(Curve::Linear)),
    };
    reject_unknown_keys(map, &["from", "to", "ease", "curve"])?;
    Ok(AnimScalar::Tween {
        from,
        to,
        curve: curve.unwrap_or(Curve::Linear),
    })
}

fn parse_ease_or_curve(
    value: &serde_yaml_ng::Value,
) -> Result<(Option<Ease>, Option<Curve>), String> {
    if let Some(name) = value.as_str() {
        match name {
            "hold" => return Ok((None, Some(Curve::Hold))),
            "linear" => return Ok((Some(Ease::Linear), None)),
            "ease_in" => return Ok((Some(Ease::EaseIn), None)),
            "ease_out" => return Ok((Some(Ease::EaseOut), None)),
            "ease_in_out" => return Ok((Some(Ease::EaseInOut), None)),
            "step" => return Ok((Some(Ease::Step), None)),
            "cubic_bezier" | "spring" => {
                return Err(format!(
                    "curve `{name}` requires parameters; use a mapping `{}` or a 4-number sequence for cubic_bezier",
                    if name == "cubic_bezier" {
                        "{ cubic_bezier: [x1, y1, x2, y2] }"
                    } else {
                        "{ spring: { stiffness, damping, mass } }"
                    }
                ));
            }
            other => {
                return Err(format!(
                    "unknown curve `{other}`; expected hold, linear, ease_in, ease_out, ease_in_out, cubic_bezier, or spring"
                ));
            }
        }
    }
    // Reuse the generic Curve deserializer for sequences/mappings.
    let curve: Curve = serde_yaml_ng::from_value(value.clone()).map_err(|e| e.to_string())?;
    Ok((None, Some(curve)))
}

fn map_get_seq2(map: &serde_yaml_ng::Mapping, key: &str) -> Result<[f64; 2], String> {
    let value = map
        .get(serde_yaml_ng::Value::String(key.to_string()))
        .ok_or_else(|| format!("missing required field `{key}`"))?;
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("field `{key}` must be a 2-element vector"))?;
    if items.len() != 2 {
        return Err(format!(
            "field `{key}` must have exactly 2 numbers, found {}",
            items.len()
        ));
    }
    Ok([
        number_at(items, 0, &format!("{key}[0]"))?,
        number_at(items, 1, &format!("{key}[1]"))?,
    ])
}

fn map_get_number(map: &serde_yaml_ng::Mapping, key: &str) -> Result<f64, String> {
    let value = map
        .get(serde_yaml_ng::Value::String(key.to_string()))
        .ok_or_else(|| format!("missing required field `{key}`"))?;
    value
        .as_f64()
        .ok_or_else(|| format!("field `{key}` must be a number"))
}

fn number_at(items: &[serde_yaml_ng::Value], index: usize, what: &str) -> Result<f64, String> {
    items[index]
        .as_f64()
        .ok_or_else(|| format!("{what} must be a number"))
}

fn reject_unknown_keys(map: &serde_yaml_ng::Mapping, allowed: &[&str]) -> Result<(), String> {
    for key in map.keys() {
        let Some(name) = key.as_str() else {
            return Err("mapping keys must be strings".to_string());
        };
        if !allowed.contains(&name) {
            return Err(format!(
                "unknown field `{name}`; expected one of: {}",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}
