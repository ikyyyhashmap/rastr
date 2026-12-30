//! Declarative scene specification AST and validation pass.
//!
//! The AST mirrors the YAML authoring schema: a canvas (dimensions, rational
//! frame rate, frame count, background color) plus an ordered list of elements
//! (position, dimension, fill, optional repeat). Parsing is strict: unknown
//! keys, wrong types, and malformed sequences fail loudly.
//!
//! [`SceneSpec::validate`] performs all semantic checks and returns a
//! [`NormalizedScene`] with parsed colors and rational rates, so later passes
//! never re-parse strings or guess defaults.

use crate::composite::{MaskSpec, SamplingMode, ShapeSpec};
use crate::effects::{BlendMode, EffectSpec};
use crate::keyframes::{Curve, Keyframe, Track};
use crate::scene3d::{
    Camera3dSpec, FogSpec, LightSpec, NormalizedCamera3d, NormalizedFog, NormalizedLight,
    NormalizedTransform3d, Transform3dSpec,
};
use crate::sim::{MoveEffect, NormalizedSimulation, SimulationSpec};
use crate::transform::validate_parent_graph;
use rastr_audio::{AudioClip, AudioClipSpec, AudioFormat, validate_clips, validate_fx_chain};
use rastr_ir::{FrameHeader, IrError, Rational, Rgb};
use serde::Deserialize;
use serde::de::{self, Deserializer, SeqAccess, Visitor};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use thiserror::Error;

/// Root YAML document describing one scene.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneSpec {
    /// Canvas geometry, timing, and background.
    pub canvas: CanvasSpec,
    /// Elements in painter's order (bottom to top).
    pub elements: Vec<ElementSpec>,
    /// Global post-processing effect stack applied to the full frame.
    #[serde(default)]
    pub post_effects: Vec<EffectSpec>,
    /// Reusable composition definitions (pre-comps).
    #[serde(default)]
    pub compositions: BTreeMap<String, CompSpec>,
    /// Optional declarative 3D camera.
    #[serde(default)]
    pub camera3d: Option<Camera3dSpec>,
    /// Optional declarative 3D lights.
    #[serde(default)]
    pub lights: Vec<LightSpec>,
    /// Optional deterministic depth fog.
    #[serde(default)]
    pub fog: Option<FogSpec>,
    /// Optional audio track clips.
    #[serde(default)]
    pub audio: Vec<AudioClipSpec>,
    /// Optional master audio effect chain (aliases: `audio_fx`, `master_fx`).
    #[serde(default, alias = "audio_fx", alias = "master_fx")]
    pub fx: Vec<rastr_audio::AudioFx>,
}

/// A reusable composition definition (pre-comp).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompSpec {
    /// Elements contained in the composition, in painter's order.
    pub elements: Vec<ElementSpec>,
}

/// Canvas configuration.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanvasSpec {
    /// Canvas width in pixels (must be non-zero).
    pub width: u32,
    /// Canvas height in pixels (must be non-zero).
    pub height: u32,
    /// Rational frame rate string `num/den`.
    pub fps: String,
    /// Number of frames to compile (must be non-zero).
    pub frames: u64,
    /// Background fill color `#rrggbb`.
    pub background: String,
}

/// A declarative element in the scene.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElementSpec {
    /// Non-empty identifier, unique across the scene.
    pub id: String,
    /// Optional parent element id for hierarchical transforms.
    #[serde(default)]
    pub parent: Option<String>,
    /// Active frame range `[start, end)`, half-open, within `canvas.frames`.
    #[serde(default, deserialize_with = "de_opt_exact_two_u64")]
    pub range: Option<[u64; 2]>,
    /// Invokes a reusable composition (`compositions.<name>`) instead of a
    /// drawable primitive.
    #[serde(default)]
    pub use_comp: Option<String>,
    /// Time offset in frames applied to an invoked composition.
    #[serde(default)]
    pub time_offset: Option<i64>,
    /// Time remapping speed rational (e.g. `2/1`); defaults to `1/1`.
    #[serde(default)]
    pub speed: Option<serde_yaml_ng::Value>,
    /// Param overrides applied to a composition instance.
    #[serde(default)]
    pub param_overrides: Option<ParamOverrides>,
    /// Position: v0.1 static/tween, `track`, or `transform.position`.
    #[serde(default)]
    pub pos: Option<AnimVec2>,
    /// Dimension: v0.1 static/tween, `track`, or `transform.dim`.
    #[serde(default)]
    pub dim: Option<AnimVec2>,
    /// Keyframe tracks for position, dimension, and transform channels.
    #[serde(default)]
    pub track: Option<ElementTrackSpec>,
    /// Full 2D affine transform channels (nested `transform:` block).
    #[serde(default)]
    pub transform: Option<TransformSpec>,
    /// 3D model transform channels (for `shape: {type: model3d}`).
    #[serde(default)]
    pub transform3d: Option<Transform3dSpec>,
    /// Anchor point shorthand (equivalent to `transform.anchor`).
    #[serde(default)]
    pub anchor: Option<AnimVec2>,
    /// Scale shorthand (equivalent to `transform.scale`).
    #[serde(default)]
    pub scale: Option<AnimVec2>,
    /// Rotation shorthand in degrees (equivalent to `transform.rotation`).
    #[serde(default)]
    pub rotation: Option<AnimScalar>,
    /// Skew shorthand in degrees (equivalent to `transform.skew`).
    #[serde(default)]
    pub skew: Option<AnimScalar>,
    /// Opacity shorthand in `0.0..=1.0` (equivalent to `transform.opacity`).
    #[serde(default)]
    pub opacity: Option<AnimScalar>,
    /// Fill color `#rrggbb`.
    #[serde(default)]
    pub fill: Option<String>,
    /// Procedural movement effects composited with animated transforms.
    #[serde(default)]
    pub move_effects: Vec<MoveEffect>,
    /// Optional deterministic simulation behavior (gravity or particles).
    #[serde(default)]
    pub simulation: Option<SimulationSpec>,
    /// Vector shape primitive (defaults to an unrounded rect).
    #[serde(default)]
    pub shape: Option<ShapeSpec>,
    /// Shorthand corner radius for a rect shape.
    #[serde(default)]
    pub corner_radius: Option<f64>,
    /// Blend mode (defaults to normal source-over).
    #[serde(default)]
    pub blend: Option<BlendMode>,
    /// Optional mask / track matte.
    #[serde(default)]
    pub mask: Option<MaskSpec>,
    /// Per-element post effects (alias: post_effects).
    #[serde(default, alias = "post_effects")]
    pub effects: Vec<EffectSpec>,
    /// Rasterizer sampling mode (defaults to bilinear).
    #[serde(default)]
    pub sampling: Option<SamplingMode>,
    /// Optional procedural repetition of this element.
    #[serde(default)]
    pub repeat: Option<RepeatSpec>,
}

/// Keyframe tracks for an element (YAML `track:` mapping).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElementTrackSpec {
    /// Position track.
    #[serde(default)]
    pub pos: Option<Track<[f64; 2]>>,
    /// Dimension track.
    #[serde(default)]
    pub dim: Option<Track<[f64; 2]>>,
    /// Anchor track.
    #[serde(default)]
    pub anchor: Option<Track<[f64; 2]>>,
    /// Scale track.
    #[serde(default)]
    pub scale: Option<Track<[f64; 2]>>,
    /// Rotation track (degrees).
    #[serde(default)]
    pub rotation: Option<Track<f64>>,
    /// Skew track (degrees).
    #[serde(default)]
    pub skew: Option<Track<f64>>,
    /// Opacity track (`0.0..=1.0`).
    #[serde(default)]
    pub opacity: Option<Track<f64>>,
}

/// Inline transform channel spec (YAML `transform:` mapping).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransformSpec {
    /// Position channel.
    #[serde(default)]
    pub position: Option<AnimVec2>,
    /// Anchor channel.
    #[serde(default)]
    pub anchor: Option<AnimVec2>,
    /// Scale channel.
    #[serde(default)]
    pub scale: Option<AnimVec2>,
    /// Rotation channel in degrees.
    #[serde(default)]
    pub rotation: Option<AnimScalar>,
    /// Skew channel in degrees.
    #[serde(default)]
    pub skew: Option<AnimScalar>,
    /// Opacity channel in `0.0..=1.0`.
    #[serde(default)]
    pub opacity: Option<AnimScalar>,
}

/// Static value, two-point tween, or keyframe track for a scalar channel.
#[derive(Debug, Clone, PartialEq)]
pub enum AnimScalar {
    /// Constant value.
    Static(f64),
    /// Two-point tween.
    Tween {
        /// Start value at `u = 0`.
        from: f64,
        /// End value at `u = 1`.
        to: f64,
        /// Easing curve.
        curve: Curve,
    },
    /// Full keyframe track.
    Track(Track<f64>),
}

impl AnimScalar {
    /// Returns a copy with `offset` added to every constant/endpoint.
    pub fn shifted(&self, offset: f64) -> Self {
        match self {
            Self::Static(value) => Self::Static(value + offset),
            Self::Tween { from, to, curve } => Self::Tween {
                from: from + offset,
                to: to + offset,
                curve: *curve,
            },
            Self::Track(track) => Self::Track(Track {
                keyframes: track
                    .keyframes
                    .iter()
                    .map(|key| Keyframe {
                        frame: key.frame,
                        value: key.value + offset,
                        ease_out: key.ease_out,
                    })
                    .collect(),
            }),
        }
    }
}

impl<'de> Deserialize<'de> for AnimScalar {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_anim_scalar(&value).map_err(serde::de::Error::custom)
    }
}

/// Layout mode for procedural `repeat` copies.
#[derive(Debug, Clone, PartialEq)]
pub enum RepeatMode {
    /// Linear copies offset by `step_pos` per copy (default, v0.1 compatible).
    Linear,
    /// Copies placed on a circle of `radius` from `start_deg` spanning `sweep_deg`.
    Radial {
        /// Ring radius in pixels.
        radius: f64,
        /// Starting angle in degrees.
        start_deg: f64,
        /// Angular span covered by the copies in degrees.
        sweep_deg: f64,
    },
    /// Copies placed on a grid of `cols` columns with `spacing` in pixels.
    Grid {
        /// Number of columns (`> 0`).
        cols: u32,
        /// Per-column and per-row spacing `[sx, sy]`.
        spacing: [f64; 2],
    },
}

/// Procedural repeat expansion settings.
#[derive(Debug, Clone, PartialEq)]
pub struct RepeatSpec {
    /// Number of copies to emit (`>= 1`).
    pub count: usize,
    /// Per-copy position offset for linear mode.
    pub step_pos: [f64; 2],
    /// Per-copy frame range shift.
    pub step_delay: u64,
    /// Repeat layout mode.
    pub mode: RepeatMode,
}

impl RepeatSpec {
    /// Computes the position offset for copy `index` of `count`.
    pub fn offset(&self, index: usize) -> Result<[f64; 2], CompileError> {
        match &self.mode {
            RepeatMode::Linear => Ok([
                index as f64 * self.step_pos[0],
                index as f64 * self.step_pos[1],
            ]),
            RepeatMode::Radial {
                radius,
                start_deg,
                sweep_deg,
            } => {
                let count = self.count.max(1) as f64;
                let angle = if self.count <= 1 {
                    *start_deg
                } else {
                    *start_deg + *sweep_deg * (index as f64 / count)
                };
                let (s, c) = crate::math::sin_cos_deg(angle);
                Ok([*radius * c, *radius * s])
            }
            RepeatMode::Grid { cols, spacing } => {
                let cols = (*cols).max(1) as usize;
                let col = index % cols;
                let row = index / cols;
                Ok([col as f64 * spacing[0], row as f64 * spacing[1]])
            }
        }
    }
}

impl<'de> Deserialize<'de> for RepeatSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        let map = value
            .as_mapping()
            .ok_or_else(|| de::Error::custom("repeat must be a mapping"))?;
        for key in map.keys() {
            let Some(name) = key.as_str() else {
                return Err(de::Error::custom("repeat keys must be strings"));
            };
            if !matches!(name, "count" | "step_pos" | "step_delay" | "mode") {
                return Err(de::Error::custom(format!(
                    "unknown repeat field `{name}`; expected count, step_pos, step_delay, mode"
                )));
            }
        }
        let count = map
            .get(serde_yaml_ng::Value::String("count".to_string()))
            .ok_or_else(|| de::Error::custom("repeat requires `count`"))?
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| de::Error::custom("repeat `count` must be a non-negative integer"))?;
        let step_pos = match map.get(serde_yaml_ng::Value::String("step_pos".to_string())) {
            None => [0.0, 0.0],
            Some(value) => parse_pair_value(value, "step_pos").map_err(de::Error::custom)?,
        };
        let step_delay = match map.get(serde_yaml_ng::Value::String("step_delay".to_string())) {
            None => 0,
            Some(value) => value
                .as_u64()
                .ok_or_else(|| de::Error::custom("repeat `step_delay` must be a u64"))?,
        };
        let mode = match map.get(serde_yaml_ng::Value::String("mode".to_string())) {
            None => RepeatMode::Linear,
            Some(value) => parse_repeat_mode(value).map_err(de::Error::custom)?,
        };
        Ok(RepeatSpec {
            count,
            step_pos,
            step_delay,
            mode,
        })
    }
}

fn parse_pair_value(value: &serde_yaml_ng::Value, what: &str) -> Result<[f64; 2], String> {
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

fn parse_repeat_mode(value: &serde_yaml_ng::Value) -> Result<RepeatMode, String> {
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

/// Deterministic physics offset applied to a tweened position.
///
/// Exactly one of `gravity` or `velocity` must be set. `gravity` adds
/// `0.5 * acceleration * dt^2` to the y coordinate; `velocity` adds
/// `velocity * dt` to both coordinates, where `dt = t - range.start` in
/// integer frames.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsSpec {
    /// Downward acceleration in pixels per frame squared.
    #[serde(default)]
    pub gravity: Option<f64>,
    /// Constant velocity in pixels per frame.
    #[serde(default, deserialize_with = "de_opt_exact_two_f64")]
    pub velocity: Option<[f64; 2]>,
}

/// Easing curve applied to normalized tween progress `u` in `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ease {
    /// Identity: `u`.
    Linear,
    /// Quadratic ease-in: `u * u`.
    EaseIn,
    /// Quadratic ease-out: `1 - (1 - u)^2`.
    EaseOut,
    /// Smooth cubic ease-in-out.
    EaseInOut,
    /// Step: `0` until `u == 1`, then `1`.
    Step,
}

/// Either a static `[x, y]` vector or a tween between two vectors.
#[derive(Debug, Clone, PartialEq)]
pub enum AnimVec2 {
    /// Constant vector.
    Static([f64; 2]),
    /// Tween from one vector to another using a v0.1 easing enum.
    Tween {
        /// Start vector at `u = 0`.
        from: [f64; 2],
        /// End vector at `u = 1`.
        to: [f64; 2],
        /// Easing curve applied to normalized progress.
        ease: Ease,
        /// Optional deterministic physics offset (allowed on `pos` only).
        physics: Option<PhysicsSpec>,
    },
    /// Tween from one vector to another using a full [`Curve`] (including
    /// cubic Bézier and spring) and optional physics offset.
    CurveTween {
        /// Start vector at `u = 0`.
        from: [f64; 2],
        /// End vector at `u = 1`.
        to: [f64; 2],
        /// Easing curve.
        curve: Curve,
        /// Optional deterministic physics offset (allowed on `pos` only).
        physics: Option<PhysicsSpec>,
    },
    /// Keyframe track over vectors.
    Track(Track<[f64; 2]>),
}

impl AnimVec2 {
    /// Returns a copy with `offset` added to every vector component.
    ///
    /// Static vectors are shifted directly; tween `from`/`to` endpoints are
    /// shifted while easing and physics settings are preserved.
    pub fn shifted(&self, offset: [f64; 2]) -> Self {
        match self {
            Self::Static(value) => Self::Static([value[0] + offset[0], value[1] + offset[1]]),
            Self::Tween {
                from,
                to,
                ease,
                physics,
            } => Self::Tween {
                from: [from[0] + offset[0], from[1] + offset[1]],
                to: [to[0] + offset[0], to[1] + offset[1]],
                ease: *ease,
                physics: physics.clone(),
            },
            Self::CurveTween {
                from,
                to,
                curve,
                physics,
            } => Self::CurveTween {
                from: [from[0] + offset[0], from[1] + offset[1]],
                to: [to[0] + offset[0], to[1] + offset[1]],
                curve: *curve,
                physics: physics.clone(),
            },
            Self::Track(track) => Self::Track(Track {
                keyframes: track
                    .keyframes
                    .iter()
                    .map(|key| Keyframe {
                        frame: key.frame,
                        value: [key.value[0] + offset[0], key.value[1] + offset[1]],
                        ease_out: key.ease_out,
                    })
                    .collect(),
            }),
        }
    }
}

/// Param override fields for a composition instance.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverrideFieldsSpec {
    /// Position override.
    #[serde(default)]
    pub pos: Option<AnimVec2>,
    /// Dimension override.
    #[serde(default)]
    pub dim: Option<AnimVec2>,
    /// Anchor override.
    #[serde(default)]
    pub anchor: Option<AnimVec2>,
    /// Scale override.
    #[serde(default)]
    pub scale: Option<AnimVec2>,
    /// Rotation override.
    #[serde(default)]
    pub rotation: Option<AnimScalar>,
    /// Skew override.
    #[serde(default)]
    pub skew: Option<AnimScalar>,
    /// Opacity override.
    #[serde(default)]
    pub opacity: Option<AnimScalar>,
    /// Fill color override.
    #[serde(default)]
    pub fill: Option<String>,
    /// Blend override.
    #[serde(default)]
    pub blend: Option<BlendMode>,
    /// Shape override.
    #[serde(default)]
    pub shape: Option<ShapeSpec>,
    /// Corner radius override (rect shapes).
    #[serde(default)]
    pub corner_radius: Option<f64>,
    /// Sampling override.
    #[serde(default)]
    pub sampling: Option<SamplingMode>,
    /// Effects override.
    #[serde(default)]
    pub effects: Option<Vec<EffectSpec>>,
}

/// Raw `param_overrides` value: either direct override fields (applied to all
/// elements of the invoked composition) or a mapping of inner element id ->
/// override fields.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParamOverrides {
    /// Overrides applied to every element in the invoked composition.
    pub global: OverrideFieldsSpec,
    /// Overrides applied to specific inner element ids.
    pub per_element: BTreeMap<String, OverrideFieldsSpec>,
}

impl<'de> Deserialize<'de> for ParamOverrides {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_param_overrides(&value).map_err(serde::de::Error::custom)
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

fn parse_param_overrides(value: &serde_yaml_ng::Value) -> Result<ParamOverrides, String> {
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

/// Validated override values with parsed colors.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NormalizedOverrides {
    /// Position override.
    pub pos: Option<AnimVec2>,
    /// Dimension override.
    pub dim: Option<AnimVec2>,
    /// Anchor override.
    pub anchor: Option<AnimVec2>,
    /// Scale override.
    pub scale: Option<AnimVec2>,
    /// Rotation override.
    pub rotation: Option<AnimScalar>,
    /// Skew override.
    pub skew: Option<AnimScalar>,
    /// Opacity override.
    pub opacity: Option<AnimScalar>,
    /// Fill override.
    pub rgb: Option<Rgb>,
    /// Blend override.
    pub blend: Option<BlendMode>,
    /// Shape override.
    pub shape: Option<ShapeSpec>,
    /// Sampling override.
    pub sampling: Option<SamplingMode>,
    /// Effects override.
    pub effects: Option<Vec<EffectSpec>>,
}

impl NormalizedOverrides {
    /// Overlays any set fields of `other` over `self`.
    pub fn merge(&mut self, other: &Self) {
        if other.pos.is_some() {
            self.pos = other.pos.clone();
        }
        if other.dim.is_some() {
            self.dim = other.dim.clone();
        }
        if other.anchor.is_some() {
            self.anchor = other.anchor.clone();
        }
        if other.scale.is_some() {
            self.scale = other.scale.clone();
        }
        if other.rotation.is_some() {
            self.rotation = other.rotation.clone();
        }
        if other.skew.is_some() {
            self.skew = other.skew.clone();
        }
        if other.opacity.is_some() {
            self.opacity = other.opacity.clone();
        }
        if other.rgb.is_some() {
            self.rgb = other.rgb;
        }
        if other.blend.is_some() {
            self.blend = other.blend;
        }
        if other.shape.is_some() {
            self.shape = other.shape.clone();
        }
        if other.sampling.is_some() {
            self.sampling = other.sampling;
        }
        if other.effects.is_some() {
            self.effects = other.effects.clone();
        }
    }
}

/// Validated param overrides for a composition instance.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NormalizedParamOverrides {
    /// Overrides applied to all inner elements.
    pub global: NormalizedOverrides,
    /// Per-inner-element overrides.
    pub per_element: BTreeMap<String, NormalizedOverrides>,
}

/// A composition instance referenced by a normalized element.
#[derive(Debug, Clone, PartialEq)]
pub struct CompInstance {
    /// Composition name.
    pub name: String,
    /// Frame offset added to the local comp timeline.
    pub time_offset: i64,
    /// Rational time remap speed (`num/den`, positive).
    pub speed: Rational,
    /// Overrides applied to inner elements.
    pub overrides: NormalizedParamOverrides,
}

/// Exact rational affine time remap: `local = offset + outer * speed`.
///
/// Composition nesting composes these remaps exactly in rational arithmetic;
/// conversion to `f64` happens only at the leaf animation sampling step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeRemap {
    /// Offset numerator.
    pub offset_num: i128,
    /// Offset denominator (positive).
    pub offset_den: i128,
    /// Speed numerator.
    pub speed_num: i128,
    /// Speed denominator (positive).
    pub speed_den: i128,
}

impl Default for TimeRemap {
    fn default() -> Self {
        Self::identity()
    }
}

impl TimeRemap {
    /// Identity mapping (`local = outer`).
    #[must_use]
    pub fn identity() -> Self {
        Self {
            offset_num: 0,
            offset_den: 1,
            speed_num: 1,
            speed_den: 1,
        }
    }

    /// Mapping for a composition instance (`local = offset + outer * speed`).
    #[must_use]
    pub fn from_instance(offset: i64, speed: Rational) -> Self {
        Self {
            offset_num: i128::from(offset),
            offset_den: 1,
            speed_num: i128::from(speed.num),
            speed_den: i128::from(speed.den.max(1)),
        }
    }

    /// Composes two remaps: `inner.apply(outer.apply(t))`.
    #[must_use]
    pub fn compose(outer: Self, inner: Self) -> Self {
        // inner.local = off_i + speed_i * (off_o + speed_o * t)
        let offset_num = inner.offset_num * outer.offset_den * inner.speed_den
            + outer.offset_num * inner.speed_num * inner.offset_den;
        let offset_den = inner.offset_den * outer.offset_den * inner.speed_den;
        Self {
            offset_num,
            offset_den,
            speed_num: outer.speed_num * inner.speed_num,
            speed_den: outer.speed_den * inner.speed_den,
        }
    }

    /// Converts a (possibly fractional) outer frame time to local time.
    #[must_use]
    pub fn local_time_f64(&self, outer: f64) -> f64 {
        self.offset_num as f64 / self.offset_den as f64
            + outer * (self.speed_num as f64 / self.speed_den as f64)
    }

    /// Returns true when the mapping is the identity.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.offset_num == 0 && self.offset_den == 1 && self.speed_num == 1 && self.speed_den == 1
    }
}

/// Validated composition definition.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedComp {
    /// Normalized elements of this composition.
    pub elements: Vec<NormalizedElement>,
}

/// Validated, normalized scene consumed by the expansion, evaluation, and
/// lowering passes.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedScene {
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
    /// Total number of frames.
    pub frames: u64,
    /// Parsed rational frame rate.
    pub fps: Rational,
    /// Parsed background color.
    pub background: Rgb,
    /// Validated elements in declaration (painter's) order.
    pub elements: Vec<NormalizedElement>,
    /// Validated global post-processing effect stack.
    pub post_effects: Vec<EffectSpec>,
    /// Validated reusable compositions by name.
    pub compositions: BTreeMap<String, NormalizedComp>,
    /// Validated 3D camera (None means default camera).
    pub camera3d: Option<NormalizedCamera3d>,
    /// Validated 3D lights.
    pub lights: Vec<NormalizedLight>,
    /// Validated optional depth fog.
    pub fog: Option<NormalizedFog>,
    /// Validated audio clips in declaration order.
    pub audio: Vec<AudioClip>,
    /// Validated master audio effect chain.
    pub audio_fx: Vec<rastr_audio::AudioFx>,
    /// Directory used to resolve relative asset paths (scene YAML directory).
    pub base_dir: std::path::PathBuf,
}

/// Validated element with parsed color and rational-ready fields.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedElement {
    /// Element identifier.
    pub id: String,
    /// Optional parent element id.
    pub parent: Option<String>,
    /// Active frame range `[start, end)`.
    pub range: [u64; 2],
    /// Validated position animation.
    pub pos: AnimVec2,
    /// Validated dimension animation.
    pub dim: AnimVec2,
    /// Validated anchor channel.
    pub anchor: AnimVec2,
    /// Validated scale channel.
    pub scale: AnimVec2,
    /// Validated rotation channel (degrees).
    pub rotation: AnimScalar,
    /// Validated skew channel (degrees).
    pub skew: AnimScalar,
    /// Validated opacity channel.
    pub opacity: AnimScalar,
    /// Parsed fill color.
    pub rgb: Rgb,
    /// Validated procedural move effects.
    pub move_effects: Vec<MoveEffect>,
    /// Optional validated simulation behavior.
    pub simulation: Option<NormalizedSimulation>,
    /// Validated vector shape.
    pub shape: ShapeSpec,
    /// Validated blend mode.
    pub blend: BlendMode,
    /// Validated optional mask.
    pub mask: Option<MaskSpec>,
    /// Validated per-element effect stack.
    pub effects: Vec<EffectSpec>,
    /// Validated sampling mode.
    pub sampling: SamplingMode,
    /// Optional repeat specification.
    pub repeat: Option<RepeatSpec>,
    /// Optional composition instance (when this element is a pre-comp use).
    pub use_comp: Option<CompInstance>,
    /// Validated 3D transform channels.
    pub transform3d: NormalizedTransform3d,
    /// Time remap from global outer frames to this element's local timeline.
    pub time_remap: TimeRemap,
    /// Local active range in the element's native timeline (used for tween
    /// progress); equals `range` for non-remapped elements.
    pub local_range: [u64; 2],
}

/// Errors produced by validation, expansion, evaluation, and lowering.
#[derive(Debug, Error)]
pub enum CompileError {
    /// YAML syntax, type, or unknown-key error.
    #[error("yaml error: {0}")]
    Yaml(#[from] serde_yaml_ng::Error),
    /// Canvas width or height is zero.
    #[error("canvas: width and height must be non-zero, found {width}x{height}")]
    ZeroCanvasDimensions {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// Canvas frame count is zero.
    #[error("canvas: frame count must be non-zero")]
    ZeroFrameCount,
    /// Frame rate string is not `num/den`.
    #[error("canvas.fps `{value}`: expected `<num>/<den>`")]
    InvalidFpsFormat {
        /// The rejected frame rate string.
        value: String,
    },
    /// Frame rate denominator is zero.
    #[error("canvas.fps `{value}`: denominator must be non-zero")]
    ZeroFpsDenominator {
        /// The rejected frame rate string.
        value: String,
    },
    /// Frame rate numerator is zero.
    #[error("canvas.fps `{value}`: numerator must be non-zero")]
    ZeroFpsNumerator {
        /// The rejected frame rate string.
        value: String,
    },
    /// A color string is not `#rrggbb`.
    #[error("{context}: invalid color `{value}`; expected `#rrggbb`")]
    InvalidColor {
        /// Where the color appeared (canvas or element field).
        context: String,
        /// The rejected color string.
        value: String,
    },
    /// Element id is empty.
    #[error("element at index {index}: `id` must not be empty")]
    EmptyElementId {
        /// Position in the `elements` array.
        index: usize,
    },
    /// Duplicate element id in the scene.
    #[error("element `{id}`: duplicate element id")]
    DuplicateElementId {
        /// The duplicated id.
        id: String,
    },
    /// Expansion produced a duplicate id (for example `<id>_0` colliding with
    /// another element's literal id).
    #[error("element `{expanded_id}`: duplicate expanded element id")]
    DuplicateExpandedId {
        /// The colliding expanded id.
        expanded_id: String,
    },
    /// Element range has `start >= end`.
    #[error("element `{id}`: invalid frame range [{start}, {end}): start must be less than end")]
    InvalidRangeStartNotBeforeEnd {
        /// Element id.
        id: String,
        /// Range start.
        start: u64,
        /// Range end.
        end: u64,
    },
    /// Element range end exceeds the canvas frame count.
    #[error("element `{id}`: frame range end {end} exceeds canvas frames {frames}")]
    RangeEndOutOfBounds {
        /// Element id.
        id: String,
        /// Range end.
        end: u64,
        /// Canvas frame count.
        frames: u64,
    },
    /// A repeated element's shifted range exceeds the canvas frame count.
    #[error(
        "element `{id}`: repeat expansion frame range [{start}, {end}) exceeds canvas frames {frames}"
    )]
    RepeatRangeOutOfBounds {
        /// Expanded element id.
        id: String,
        /// Shifted range start.
        start: u64,
        /// Shifted range end.
        end: u64,
        /// Canvas frame count.
        frames: u64,
    },
    /// A repeated element's shifted frame index overflows `u64`.
    #[error("element `{id}`: repeat expansion frame index overflows u64")]
    RepeatRangeOverflow {
        /// Expanded element id.
        id: String,
    },
    /// Repeat count is zero.
    #[error("element `{id}`: repeat count must be non-zero")]
    ZeroRepeatCount {
        /// Element id.
        id: String,
    },
    /// A number is NaN or infinite.
    #[error("element `{id}`: `{field}` must be finite, found {value}")]
    NonFiniteNumber {
        /// Element id.
        id: String,
        /// Field path within the element.
        field: String,
        /// The offending value.
        value: f64,
    },
    /// A dimension component is negative.
    #[error("element `{id}`: `{field}` must be non-negative, found {value}")]
    NegativeDimension {
        /// Element id.
        id: String,
        /// Field path within the element.
        field: String,
        /// The offending value.
        value: f64,
    },
    /// `physics` was attached to `dim`.
    #[error("element `{id}`: `physics` is only supported on `pos`, not `dim`")]
    PhysicsOnDim {
        /// Element id.
        id: String,
    },
    /// Physics must specify exactly one of gravity or velocity.
    #[error("element `{id}`: `physics` must specify exactly one of `gravity` or `velocity`")]
    InvalidPhysics {
        /// Element id.
        id: String,
    },
    /// A lowered coordinate cannot be represented as an `i64`.
    #[error(
        "element `{id}`: coordinate `{field}` value {value} cannot be rounded to an i64 pixel coordinate"
    )]
    CoordinateOutOfRange {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
        /// The offending value.
        value: f64,
    },
    /// Clipped geometry unexpectedly did not fit `u32` canvas coordinates.
    #[error("element `{id}`: clipped rectangle does not fit in u32 canvas coordinates")]
    ClipGeometry {
        /// Element id.
        id: String,
    },
    /// Layer 0 IR validation failed.
    #[error(transparent)]
    Ir(#[from] IrError),
    /// Element is missing `pos` (and no track/transform position).
    #[error("element `{id}`: `pos` is required (or provide `track.pos` or `transform.position`)")]
    MissingPos {
        /// Element id.
        id: String,
    },
    /// Element is missing `dim`.
    #[error("element `{id}`: `dim` is required (or provide `track.dim`)")]
    MissingDim {
        /// Element id.
        id: String,
    },
    /// Element is missing `fill`.
    #[error("element `{id}`: `fill` is required")]
    MissingFill {
        /// Element id.
        id: String,
    },
    /// A channel was specified in more than one place.
    #[error("element `{id}`: `{field}` is specified more than once ({sources})")]
    ConflictingChannel {
        /// Element id.
        id: String,
        /// Channel name.
        field: String,
        /// The conflicting sources.
        sources: String,
    },
    /// Element references an unknown parent.
    #[error("element `{id}`: unknown parent `{parent}`")]
    UnknownParent {
        /// Element id.
        id: String,
        /// Parent id that was not found.
        parent: String,
    },
    /// Parent graph contains a cycle.
    #[error("parent cycle detected: {}", format_cycle(path))]
    ParentCycle {
        /// Cycle path with the repeated node at both ends.
        path: Vec<String>,
    },
    /// Invalid keyframe track.
    #[error("element `{id}`: invalid track `{field}`: {message}")]
    InvalidTrack {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
        /// Validation message.
        message: String,
    },
    /// Invalid easing curve.
    #[error("element `{id}`: invalid curve `{field}`: {message}")]
    InvalidCurve {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
        /// Validation message.
        message: String,
    },
    /// Opacity outside `[0, 1]`.
    #[error("element `{id}`: `{field}` opacity {value} must be within [0, 1]")]
    InvalidOpacity {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
        /// Offending value.
        value: f64,
    },
    /// Trivial / degenerate scale.
    #[error("element `{id}`: `scale` components must be finite")]
    InvalidScale {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
    },
    /// A resolved world matrix was missing from the map (internal invariant).
    #[error("element `{id}`: world matrix was not resolved")]
    WorldMatrixMissing {
        /// Element id.
        id: String,
    },
    /// Invalid simulation configuration.
    #[error("element `{id}`: invalid simulation: {message}")]
    InvalidSimulation {
        /// Element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Invalid effect configuration or buffer.
    #[error("element `{id}`: invalid effect: {message}")]
    InvalidEffect {
        /// Element id (or `<scene>` / `<buffer>` for global buffers).
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Invalid shape configuration.
    #[error("element `{id}`: invalid shape: {message}")]
    InvalidShape {
        /// Element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Invalid geometry while rasterizing.
    #[error("element `{id}`: invalid geometry: {message}")]
    InvalidGeometry {
        /// Element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// A mask references an unknown target element.
    #[error("element `{id}`: mask target `{target}` does not exist")]
    UnknownMaskTarget {
        /// Element id owning the mask.
        id: String,
        /// Missing target id.
        target: String,
    },
    /// Invalid mask configuration.
    #[error("element `{id}`: invalid mask: {message}")]
    InvalidMask {
        /// Element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Element is missing a required frame range.
    #[error("element `{id}`: `range` is required")]
    MissingRange {
        /// Element id.
        id: String,
    },
    /// Invalid composition instance configuration.
    #[error("element `{id}`: invalid composition instance: {message}")]
    InvalidCompositionInstance {
        /// Instance element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Composition reference does not exist.
    #[error("element `{id}`: unknown composition `{composition}`")]
    UnknownComposition {
        /// Instance element id.
        id: String,
        /// Composition name.
        composition: String,
    },
    /// Recursive composition reference.
    #[error("composition cycle detected: {}", .stack.join(" -> "))]
    CompositionCycle {
        /// Expansion stack with the repeated composition at both ends.
        stack: Vec<String>,
    },
    /// Invalid composition definition.
    #[error("composition `{name}`: {message}")]
    InvalidComposition {
        /// Composition name.
        name: String,
        /// Actionable message.
        message: String,
    },
    /// Audio compilation/validation failure.
    #[error(transparent)]
    Audio(#[from] rastr_audio::AudioError),
    /// Frame index does not fit `usize` on this target.
    #[error("frame index {frame} does not fit in usize on this target")]
    FrameIndexOverflow {
        /// Frame index.
        frame: u64,
    },
    /// A feature requires the software compositor (interim guard).
    #[error("element `{id}` at frame {frame}: `{feature}` requires the software compositor")]
    UnsupportedFeature {
        /// Element id.
        id: String,
        /// Frame index.
        frame: u64,
        /// Feature description.
        feature: &'static str,
    },
}

fn format_cycle(path: &[String]) -> String {
    path.join(" -> ")
}

impl SceneSpec {
    /// Validates all fields and returns a normalized scene.
    ///
    /// Checks canvas dimensions and frame count, rational FPS parsing, colors,
    /// unique ids, frame ranges, finite coordinates, non-negative dimensions,
    /// channel conflicts, curve definitions, opacity/scale ranges, parent
    /// acyclicity, mask targets, composition cycles, and repeat/physics
    /// settings. Every element-level error names the offending element id.
    pub fn validate(&self) -> Result<NormalizedScene, CompileError> {
        if self.canvas.width == 0 || self.canvas.height == 0 {
            return Err(CompileError::ZeroCanvasDimensions {
                width: self.canvas.width,
                height: self.canvas.height,
            });
        }
        if self.canvas.frames == 0 {
            return Err(CompileError::ZeroFrameCount);
        }
        let fps = parse_fps(&self.canvas.fps)?;
        let background = parse_color("canvas.background", &self.canvas.background)?;
        validate_effect_stack("<scene>", &self.post_effects)?;

        FrameHeader {
            width: self.canvas.width,
            height: self.canvas.height,
            frame_index: 0,
            rate: fps,
        }
        .validate()?;

        // Validate composition definitions first; composition cycles are
        // detected with the full expansion stack trace.
        let mut compositions: BTreeMap<String, NormalizedComp> = BTreeMap::new();
        for (name, comp) in &self.compositions {
            if name.is_empty() {
                return Err(CompileError::InvalidComposition {
                    name: name.clone(),
                    message: "composition name must not be empty".to_string(),
                });
            }
            let elements = normalize_element_list(
                &comp.elements,
                self.canvas.frames,
                &format!("comp:{name}"),
            )?;
            compositions.insert(name.clone(), NormalizedComp { elements });
        }
        validate_composition_cycles(&compositions, &self.elements)?;

        let elements = normalize_element_list(&self.elements, self.canvas.frames, "scene")?;

        for comp in compositions.values() {
            validate_scope_invariants(&comp.elements, self.canvas.frames)?;
        }
        validate_scope_invariants(&elements, self.canvas.frames)?;
        let audio = self
            .audio
            .iter()
            .enumerate()
            .map(|(index, spec)| spec.normalize(index))
            .collect::<Result<Vec<_>, _>>()?;
        validate_clips(&audio, self.canvas.frames, AudioFormat::default())?;
        validate_fx_chain(&self.fx).map_err(|message| {
            CompileError::Audio(rastr_audio::AudioError::InvalidFx { message })
        })?;
        let camera3d = match &self.camera3d {
            Some(spec) => Some(spec.normalize()?),
            None => None,
        };
        let lights = self
            .lights
            .iter()
            .map(LightSpec::normalize)
            .collect::<Result<Vec<_>, _>>()?;
        let fog = match &self.fog {
            Some(spec) => Some(spec.normalize()?),
            None => None,
        };

        let scene = NormalizedScene {
            width: self.canvas.width,
            height: self.canvas.height,
            frames: self.canvas.frames,
            fps,
            background,
            elements,
            post_effects: self.post_effects.clone(),
            compositions,
            camera3d,
            lights,
            fog,
            audio,
            audio_fx: self.fx.clone(),
            base_dir: std::path::PathBuf::from("."),
        };
        Ok(scene)
    }
}

/// Normalizes and validates a declaration list (scene root or composition body).
fn normalize_element_list(
    raw_elements: &[ElementSpec],
    canvas_frames: u64,
    scope: &str,
) -> Result<Vec<NormalizedElement>, CompileError> {
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut elements = Vec::with_capacity(raw_elements.len());
    for (index, element) in raw_elements.iter().enumerate() {
        if element.id.is_empty() {
            return Err(CompileError::EmptyElementId { index });
        }
        if !seen_ids.insert(element.id.clone()) {
            return Err(CompileError::DuplicateElementId {
                id: element.id.clone(),
            });
        }
        let id = &element.id;

        let is_comp_instance = element.use_comp.is_some();
        if is_comp_instance {
            if element.simulation.is_some()
                || element.mask.is_some()
                || element.repeat.is_some()
                || element.track.is_some()
            {
                return Err(CompileError::InvalidCompositionInstance {
                    id: id.clone(),
                    message: "a `use_comp` instance cannot declare simulation, mask, repeat, or track; use param_overrides for channel overrides".to_string(),
                });
            }
            let range = match element.range {
                Some([start, end]) => {
                    if start >= end {
                        return Err(CompileError::InvalidRangeStartNotBeforeEnd {
                            id: id.clone(),
                            start,
                            end,
                        });
                    }
                    if end > canvas_frames {
                        return Err(CompileError::RangeEndOutOfBounds {
                            id: id.clone(),
                            end,
                            frames: canvas_frames,
                        });
                    }
                    [start, end]
                }
                None => [0, canvas_frames],
            };
            let comp_name = element.use_comp.clone().unwrap_or_default();
            if comp_name.is_empty() {
                return Err(CompileError::InvalidCompositionInstance {
                    id: id.clone(),
                    message: "`use_comp` must name a composition".to_string(),
                });
            }
            let time_offset = element.time_offset.unwrap_or(0);
            let speed = match &element.speed {
                None => Rational { num: 1, den: 1 },
                Some(value) => {
                    let text =
                        value
                            .as_str()
                            .ok_or_else(|| CompileError::InvalidCompositionInstance {
                                id: id.clone(),
                                message: "`speed` must be a rational string like `2/1`".to_string(),
                            })?;
                    parse_speed(id, text)?
                }
            };
            let mut overrides = match &element.param_overrides {
                None => NormalizedParamOverrides::default(),
                Some(raw) => normalize_param_overrides(id, raw)?,
            };
            // Top-level `pos` (or `transform.position`) on a `use_comp`
            // instance is the group origin / parent translation for the whole
            // composition instance, not a per-element override. Explicit
            // per-element position overrides still go through
            // `param_overrides`.
            let transform = element.transform.as_ref();
            let group_pos = resolve_vec_channel(
                id,
                "pos",
                element.pos.as_ref(),
                None,
                transform.and_then(|t| t.position.as_ref()),
            )?
            .unwrap_or(AnimVec2::Static([0.0, 0.0]));
            validate_vec_channel(id, "pos", &group_pos, VecValidation::Any)?;
            let base_fields = OverrideFieldsSpec {
                pos: None,
                dim: element.dim.clone(),
                anchor: element.anchor.clone(),
                scale: element.scale.clone(),
                rotation: element.rotation.clone(),
                skew: element.skew.clone(),
                opacity: element.opacity.clone(),
                fill: element.fill.clone(),
                blend: element.blend,
                shape: element.shape.clone(),
                corner_radius: element.corner_radius,
                sampling: element.sampling,
                effects: if element.effects.is_empty() {
                    None
                } else {
                    Some(element.effects.clone())
                },
            };
            if base_fields != OverrideFieldsSpec::default() {
                let base_overrides = normalize_override_fields(id, &base_fields, "instance")?;
                let param_global = overrides.global.clone();
                let mut merged = base_overrides;
                merged.merge(&param_global);
                overrides.global = merged;
            }
            let parent = element.parent.clone();
            let remap = TimeRemap::from_instance(time_offset, speed);
            elements.push(NormalizedElement {
                id: id.clone(),
                parent,
                range,
                pos: group_pos,
                dim: AnimVec2::Static([0.0, 0.0]),
                anchor: AnimVec2::Static([0.0, 0.0]),
                scale: AnimVec2::Static([1.0, 1.0]),
                rotation: AnimScalar::Static(0.0),
                skew: AnimScalar::Static(0.0),
                opacity: AnimScalar::Static(1.0),
                rgb: Rgb([0, 0, 0]),
                move_effects: Vec::new(),
                simulation: None,
                shape: ShapeSpec::default(),
                blend: BlendMode::Normal,
                mask: None,
                effects: Vec::new(),
                sampling: SamplingMode::default(),
                repeat: None,
                use_comp: Some(CompInstance {
                    name: comp_name,
                    time_offset,
                    speed,
                    overrides,
                }),
                transform3d: NormalizedTransform3d::default(),
                time_remap: remap,
                local_range: range,
            });
            continue;
        }

        let Some(range) = element.range else {
            return Err(CompileError::MissingRange { id: id.clone() });
        };
        let [start, end] = range;
        if start >= end {
            return Err(CompileError::InvalidRangeStartNotBeforeEnd {
                id: id.clone(),
                start,
                end,
            });
        }
        if end > canvas_frames {
            return Err(CompileError::RangeEndOutOfBounds {
                id: id.clone(),
                end,
                frames: canvas_frames,
            });
        }
        if element.speed.is_some()
            || element.time_offset.is_some()
            || element.param_overrides.is_some()
        {
            return Err(CompileError::InvalidCompositionInstance {
                id: id.clone(),
                message: "`speed`, `time_offset`, and `param_overrides` are only valid on a                           `use_comp` instance"
                    .to_string(),
            });
        }

        let transform = element.transform.as_ref();
        // Resolve shorthand vs nested `transform.*` here, but keep the result
        // optional: defaults are applied only after checking `track.*` too, so
        // a default value never masquerades as an explicit inline channel.
        let anchor_spec = match_channel(
            id,
            "anchor",
            element.anchor.as_ref(),
            transform.and_then(|t| t.anchor.as_ref()),
        )?;
        let scale_spec = match_channel(
            id,
            "scale",
            element.scale.as_ref(),
            transform.and_then(|t| t.scale.as_ref()),
        )?;
        let rotation_spec = match_channel(
            id,
            "rotation",
            element.rotation.as_ref(),
            transform.and_then(|t| t.rotation.as_ref()),
        )?;
        let skew_spec = match_channel(
            id,
            "skew",
            element.skew.as_ref(),
            transform.and_then(|t| t.skew.as_ref()),
        )?;
        let opacity_spec = match_channel(
            id,
            "opacity",
            element.opacity.as_ref(),
            transform.and_then(|t| t.opacity.as_ref()),
        )?;

        let track = element.track.as_ref();
        let emitter_fallback = match &element.simulation {
            Some(SimulationSpec::ParticleEmitter(emitter)) => Some(emitter),
            _ => None,
        };
        let pos_inline = resolve_vec_channel(
            id,
            "pos",
            element.pos.as_ref(),
            track.and_then(|t| t.pos.as_ref()),
            transform.and_then(|t| t.position.as_ref()),
        )?;
        let pos = match pos_inline {
            Some(pos) => pos,
            None => match emitter_fallback.and_then(|emitter| emitter.pos) {
                Some(pos) => AnimVec2::Static(pos),
                None => return Err(CompileError::MissingPos { id: id.clone() }),
            },
        };
        let dim_inline = resolve_vec_channel(
            id,
            "dim",
            element.dim.as_ref(),
            track.and_then(|t| t.dim.as_ref()),
            None,
        )?;
        let dim = match dim_inline {
            Some(dim) => dim,
            None => match emitter_fallback.and_then(|emitter| emitter.dim) {
                Some(dim) => AnimVec2::Static(dim),
                None => return Err(CompileError::MissingDim { id: id.clone() }),
            },
        };
        let anchor = resolve_vec_channel(
            id,
            "anchor",
            anchor_spec.as_ref(),
            track.and_then(|t| t.anchor.as_ref()),
            None,
        )?
        .unwrap_or(AnimVec2::Static([0.0, 0.0]));
        let scale = resolve_vec_channel(
            id,
            "scale",
            scale_spec.as_ref(),
            track.and_then(|t| t.scale.as_ref()),
            None,
        )?
        .unwrap_or(AnimVec2::Static([1.0, 1.0]));
        let rotation = resolve_scalar_channel(
            id,
            "rotation",
            rotation_spec.as_ref(),
            track.and_then(|t| t.rotation.as_ref()),
        )?
        .unwrap_or(AnimScalar::Static(0.0));
        let skew = resolve_scalar_channel(
            id,
            "skew",
            skew_spec.as_ref(),
            track.and_then(|t| t.skew.as_ref()),
        )?
        .unwrap_or(AnimScalar::Static(0.0));
        let opacity = resolve_scalar_channel(
            id,
            "opacity",
            opacity_spec.as_ref(),
            track.and_then(|t| t.opacity.as_ref()),
        )?
        .unwrap_or(AnimScalar::Static(1.0));

        let shape_color = match &element.shape {
            Some(ShapeSpec::Text { color, .. }) => Some(*color),
            Some(ShapeSpec::SvgPath { fill, stroke, .. }) => {
                fill.or_else(|| stroke.map(|stroke| stroke.color))
            }
            Some(ShapeSpec::Model3d { material, .. }) => Some(material.base_color),
            Some(ShapeSpec::Image { .. }) | Some(ShapeSpec::Video { .. }) => {
                Some(Rgb([255, 255, 255]))
            }
            _ => None,
        };
        let rgb = match (&element.fill, emitter_fallback, shape_color) {
            (Some(fill), _, _) => parse_color(&format!("element `{id}`.fill"), fill)?,
            (None, Some(emitter), _) => match emitter
                .fill_over_life
                .as_ref()
                .and_then(|stops| stops.first())
            {
                Some(fill) => parse_color(
                    &format!("element `{id}`.simulation.fill_over_life[0]"),
                    fill,
                )?,
                None => return Err(CompileError::MissingFill { id: id.clone() }),
            },
            (None, None, Some(color)) => color,
            (None, None, None) => return Err(CompileError::MissingFill { id: id.clone() }),
        };

        validate_vec_channel(id, "pos", &pos, VecValidation::Any)?;
        validate_vec_channel(id, "dim", &dim, VecValidation::Dimension)?;
        validate_vec_channel(id, "anchor", &anchor, VecValidation::Any)?;
        validate_vec_channel(id, "scale", &scale, VecValidation::Scale)?;
        validate_scalar_channel(id, "rotation", &rotation)?;
        validate_scalar_channel(id, "skew", &skew)?;
        validate_scalar_channel(id, "opacity", &opacity)?;
        validate_opacity_channel(id, &opacity)?;

        let simulation = match &element.simulation {
            None => None,
            Some(raw_simulation) => {
                let fallback_pos = crate::eval::sample_vec2_time(&pos, start as f64, [start, end]);
                let fallback_dim = crate::eval::sample_vec2_time(&dim, start as f64, [start, end]);
                Some(crate::sim::normalize_simulation(
                    id,
                    raw_simulation,
                    fallback_pos,
                    fallback_dim,
                    rgb,
                )?)
            }
        };

        let mut shape = element.shape.clone().unwrap_or_default();
        if let ShapeSpec::SvgPath { fill, .. } = &mut shape {
            if fill.is_none() {
                if let Some(element_fill) = &element.fill {
                    *fill = Some(parse_color(&format!("element `{id}`.fill"), element_fill)?);
                }
            }
        }
        if let Some(radius) = element.corner_radius {
            match &mut shape {
                ShapeSpec::Rect { corner_radius } => *corner_radius = radius,
                _ => {
                    return Err(CompileError::InvalidShape {
                        id: id.clone(),
                        message: "corner_radius is only valid for rect shapes".to_string(),
                    });
                }
            }
        }
        shape.validate(id)?;
        let blend = element.blend.unwrap_or(BlendMode::Normal);
        let mask = element.mask.clone();
        if let Some(mask) = &mask {
            if mask.target.is_empty() {
                return Err(CompileError::InvalidMask {
                    id: id.clone(),
                    message: "mask target must not be empty".to_string(),
                });
            }
        }
        validate_effect_stack(id, &element.effects)?;
        let sampling = element.sampling.unwrap_or_default();

        if let Some(repeat) = &element.repeat {
            if repeat.count == 0 {
                return Err(CompileError::ZeroRepeatCount { id: id.clone() });
            }
            for (component, value) in repeat.step_pos.iter().enumerate() {
                check_finite(id, &format!("repeat.step_pos[{component}]"), *value)?;
            }
            match &repeat.mode {
                RepeatMode::Linear => {}
                RepeatMode::Radial {
                    radius,
                    start_deg,
                    sweep_deg,
                } => {
                    check_finite(id, "repeat.mode.radial.radius", *radius)?;
                    check_finite(id, "repeat.mode.radial.start_deg", *start_deg)?;
                    check_finite(id, "repeat.mode.radial.sweep_deg", *sweep_deg)?;
                }
                RepeatMode::Grid { cols, spacing } => {
                    if *cols == 0 {
                        return Err(CompileError::InvalidShape {
                            id: id.to_string(),
                            message: "repeat grid cols must be > 0".to_string(),
                        });
                    }
                    check_finite(id, "repeat.mode.grid.spacing[0]", spacing[0])?;
                    check_finite(id, "repeat.mode.grid.spacing[1]", spacing[1])?;
                }
            }
        }
        for effect in &element.move_effects {
            effect.validate(id)?;
        }
        let transform3d = match &element.transform3d {
            Some(spec) => spec.normalize(id)?,
            None => NormalizedTransform3d::default(),
        };
        let _ = scope;
        elements.push(NormalizedElement {
            id: id.clone(),
            parent: element.parent.clone(),
            range,
            pos,
            dim,
            anchor,
            scale,
            rotation,
            skew,
            opacity,
            rgb,
            move_effects: element.move_effects.clone(),
            simulation,
            shape,
            blend,
            mask,
            effects: element.effects.clone(),
            sampling,
            repeat: element.repeat.clone(),
            use_comp: None,
            transform3d,
            time_remap: TimeRemap::identity(),
            local_range: range,
        });
    }
    Ok(elements)
}

fn parse_speed(id: &str, value: &str) -> Result<Rational, CompileError> {
    let error = |message: String| CompileError::InvalidCompositionInstance {
        id: id.to_string(),
        message,
    };
    let Some((num_str, den_str)) = value.split_once('/') else {
        return Err(error(format!(
            "speed `{value}` must be a rational string `<num>/<den>`"
        )));
    };
    let num = parse_decimal_u32(num_str)
        .ok_or_else(|| error(format!("speed numerator `{num_str}` is not a u32")))?;
    let den = parse_decimal_u32(den_str)
        .ok_or_else(|| error(format!("speed denominator `{den_str}` is not a u32")))?;
    if num == 0 || den == 0 {
        return Err(error(format!(
            "speed `{value}` numerator and denominator must be non-zero"
        )));
    }
    Ok(Rational { num, den })
}

fn normalize_param_overrides(
    id: &str,
    raw: &ParamOverrides,
) -> Result<NormalizedParamOverrides, CompileError> {
    let err = |message: String| CompileError::InvalidCompositionInstance {
        id: id.to_string(),
        message,
    };
    let global = normalize_override_fields(id, &raw.global, "param_overrides")?;
    let mut per_element = BTreeMap::new();
    for (inner_id, fields) in &raw.per_element {
        let normalized =
            normalize_override_fields(id, fields, &format!("param_overrides.{inner_id}"))?;
        per_element.insert(inner_id.clone(), normalized);
    }
    let _ = err;
    Ok(NormalizedParamOverrides {
        global,
        per_element,
    })
}

fn normalize_override_fields(
    id: &str,
    fields: &OverrideFieldsSpec,
    context: &str,
) -> Result<NormalizedOverrides, CompileError> {
    let err = |message: String| CompileError::InvalidCompositionInstance {
        id: id.to_string(),
        message,
    };
    if let Some(pos) = &fields.pos {
        validate_vec_channel(id, "pos", pos, VecValidation::Any)?;
    }
    if let Some(dim) = &fields.dim {
        validate_vec_channel(id, "dim", dim, VecValidation::Dimension)?;
    }
    if let Some(anchor) = &fields.anchor {
        validate_vec_channel(id, "anchor", anchor, VecValidation::Any)?;
    }
    if let Some(scale) = &fields.scale {
        validate_vec_channel(id, "scale", scale, VecValidation::Scale)?;
    }
    if let Some(rotation) = &fields.rotation {
        validate_scalar_channel(id, "rotation", rotation)?;
    }
    if let Some(skew) = &fields.skew {
        validate_scalar_channel(id, "skew", skew)?;
    }
    if let Some(opacity) = &fields.opacity {
        validate_scalar_channel(id, "opacity", opacity)?;
        validate_opacity_channel(id, opacity)?;
    }
    let rgb = match &fields.fill {
        None => None,
        Some(fill) => Some(parse_color(
            &format!("element `{id}`.{context}.fill"),
            fill,
        )?),
    };
    let mut shape = fields.shape.clone();
    if let Some(radius) = fields.corner_radius {
        match &mut shape {
            Some(ShapeSpec::Rect { corner_radius }) => *corner_radius = radius,
            Some(_) => {
                return Err(err(format!(
                    "{context}.corner_radius is only valid when overriding a rect shape"
                )));
            }
            None => {
                shape = Some(ShapeSpec::Rect {
                    corner_radius: radius,
                })
            }
        }
    }
    if let Some(shape) = &shape {
        shape.validate(id)?;
    }
    if let Some(effects) = &fields.effects {
        validate_effect_stack(id, effects)?;
    }
    Ok(NormalizedOverrides {
        pos: fields.pos.clone(),
        dim: fields.dim.clone(),
        anchor: fields.anchor.clone(),
        scale: fields.scale.clone(),
        rotation: fields.rotation.clone(),
        skew: fields.skew.clone(),
        opacity: fields.opacity.clone(),
        rgb,
        blend: fields.blend,
        shape,
        sampling: fields.sampling,
        effects: fields.effects.clone(),
    })
}

/// Validates that no composition reference graph contains a cycle, reporting
/// the expansion stack trace.
fn validate_composition_cycles(
    compositions: &BTreeMap<String, NormalizedComp>,
    root_elements: &[ElementSpec],
) -> Result<(), CompileError> {
    for name in compositions.keys() {
        let mut stack = vec![name.clone()];
        walk_comp_cycles(name, compositions, &mut stack)?;
    }
    // Also validate root references exist (cycles reachable from root are
    // covered by the per-composition walk).
    let mut stack = vec!["<scene>".to_string()];
    for element in root_elements {
        if let Some(comp) = &element.use_comp {
            if !compositions.contains_key(comp) {
                return Err(CompileError::UnknownComposition {
                    id: element.id.clone(),
                    composition: comp.clone(),
                });
            }
        }
    }
    let _ = &mut stack;
    Ok(())
}

fn walk_comp_cycles(
    name: &str,
    compositions: &BTreeMap<String, NormalizedComp>,
    stack: &mut Vec<String>,
) -> Result<(), CompileError> {
    let Some(comp) = compositions.get(name) else {
        return Ok(());
    };
    for element in &comp.elements {
        let Some(instance) = &element.use_comp else {
            continue;
        };
        let child = &instance.name;
        if !compositions.contains_key(child) {
            return Err(CompileError::UnknownComposition {
                id: element.id.clone(),
                composition: child.clone(),
            });
        }
        if stack.iter().any(|entry| entry == child) {
            let mut cycle = stack.clone();
            cycle.push(child.clone());
            return Err(CompileError::CompositionCycle { stack: cycle });
        }
        stack.push(child.clone());
        walk_comp_cycles(child, compositions, stack)?;
        stack.pop();
    }
    Ok(())
}

fn match_channel<T: Clone>(
    id: &str,
    field: &str,
    shorthand: Option<&T>,
    nested: Option<&T>,
) -> Result<Option<T>, CompileError> {
    match (shorthand, nested) {
        (Some(_), Some(_)) => Err(CompileError::ConflictingChannel {
            id: id.to_string(),
            field: field.to_string(),
            sources: format!("top-level `{field}` and `transform.{field}`"),
        }),
        (Some(value), None) | (None, Some(value)) => Ok(Some(value.clone())),
        (None, None) => Ok(None),
    }
}

fn resolve_vec_channel(
    id: &str,
    field: &str,
    direct: Option<&AnimVec2>,
    track: Option<&Track<[f64; 2]>>,
    transform: Option<&AnimVec2>,
) -> Result<Option<AnimVec2>, CompileError> {
    let inline = match (direct, transform) {
        (Some(_), Some(_)) => {
            return Err(CompileError::ConflictingChannel {
                id: id.to_string(),
                field: field.to_string(),
                sources: format!(
                    "element `{field}` and `transform.{}`",
                    if field == "pos" { "position" } else { field }
                ),
            });
        }
        (Some(value), None) | (None, Some(value)) => Some(value.clone()),
        (None, None) => None,
    };
    match (inline, track) {
        (Some(_), Some(_)) => Err(CompileError::ConflictingChannel {
            id: id.to_string(),
            field: field.to_string(),
            sources: format!("`{field}` and `track.{field}`"),
        }),
        (Some(value), None) => Ok(Some(value)),
        (None, Some(track)) => Ok(Some(AnimVec2::Track(track.clone()))),
        (None, None) => Ok(None),
    }
}

fn resolve_scalar_channel(
    id: &str,
    field: &str,
    inline: Option<&AnimScalar>,
    track: Option<&Track<f64>>,
) -> Result<Option<AnimScalar>, CompileError> {
    match (inline, track) {
        (Some(_), Some(_)) => Err(CompileError::ConflictingChannel {
            id: id.to_string(),
            field: field.to_string(),
            sources: format!("`{field}` and `track.{field}`"),
        }),
        (Some(value), None) => Ok(Some(value.clone())),
        (None, Some(track)) => Ok(Some(AnimScalar::Track(track.clone()))),
        (None, None) => Ok(None),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VecValidation {
    Any,
    Dimension,
    Scale,
}

fn validate_vec_channel(
    id: &str,
    field: &str,
    anim: &AnimVec2,
    mode: VecValidation,
) -> Result<(), CompileError> {
    match anim {
        AnimVec2::Static(value) => validate_pair(id, field, value, mode, false),
        AnimVec2::Tween {
            from,
            to,
            ease: _,
            physics,
        } => {
            validate_pair(id, field, from, mode, false)?;
            validate_pair(id, field, to, mode, false)?;
            if let Some(physics) = physics {
                validate_physics(id, field, physics)?;
            }
            Ok(())
        }
        AnimVec2::CurveTween {
            from,
            to,
            curve,
            physics,
        } => {
            validate_pair(id, field, from, mode, false)?;
            validate_pair(id, field, to, mode, false)?;
            curve
                .validate()
                .map_err(|message| CompileError::InvalidCurve {
                    id: id.to_string(),
                    field: field.to_string(),
                    message,
                })?;
            if let Some(physics) = physics {
                validate_physics(id, field, physics)?;
            }
            Ok(())
        }
        AnimVec2::Track(track) => {
            for key in &track.keyframes {
                validate_pair(id, field, &key.value, mode, false)?;
                key.ease_out
                    .validate()
                    .map_err(|message| CompileError::InvalidCurve {
                        id: id.to_string(),
                        field: field.to_string(),
                        message,
                    })?;
            }
            Ok(())
        }
    }
}

fn validate_pair(
    id: &str,
    field: &str,
    value: &[f64; 2],
    mode: VecValidation,
    _allow_negative: bool,
) -> Result<(), CompileError> {
    for (component, component_value) in value.iter().enumerate() {
        let field_name = format!("{field}[{component}]");
        check_finite(id, &field_name, *component_value)?;
        match mode {
            VecValidation::Dimension if *component_value < 0.0 => {
                return Err(CompileError::NegativeDimension {
                    id: id.to_string(),
                    field: field_name,
                    value: *component_value,
                });
            }
            VecValidation::Any | VecValidation::Scale | VecValidation::Dimension => {}
        }
    }
    Ok(())
}

fn validate_physics(id: &str, field: &str, physics: &PhysicsSpec) -> Result<(), CompileError> {
    if field != "pos" {
        return Err(CompileError::PhysicsOnDim { id: id.to_string() });
    }
    match (physics.gravity, physics.velocity) {
        (Some(gravity), None) => check_finite(id, "pos.physics.gravity", gravity),
        (None, Some([vx, vy])) => {
            check_finite(id, "pos.physics.velocity[0]", vx)?;
            check_finite(id, "pos.physics.velocity[1]", vy)
        }
        (Some(_), Some(_)) | (None, None) => {
            Err(CompileError::InvalidPhysics { id: id.to_string() })
        }
    }
}

fn validate_scalar_channel(id: &str, field: &str, anim: &AnimScalar) -> Result<(), CompileError> {
    match anim {
        AnimScalar::Static(value) => check_finite(id, field, *value),
        AnimScalar::Tween { from, to, curve } => {
            check_finite(id, &format!("{field}.from"), *from)?;
            check_finite(id, &format!("{field}.to"), *to)?;
            curve
                .validate()
                .map_err(|message| CompileError::InvalidCurve {
                    id: id.to_string(),
                    field: field.to_string(),
                    message,
                })?;
            Ok(())
        }
        AnimScalar::Track(track) => {
            for key in &track.keyframes {
                check_finite(id, field, key.value)?;
                key.ease_out
                    .validate()
                    .map_err(|message| CompileError::InvalidCurve {
                        id: id.to_string(),
                        field: field.to_string(),
                        message,
                    })?;
            }
            Ok(())
        }
    }
}

fn validate_opacity_channel(id: &str, anim: &AnimScalar) -> Result<(), CompileError> {
    let check = |value: f64| -> Result<(), CompileError> {
        if !(0.0..=1.0).contains(&value) {
            return Err(CompileError::InvalidOpacity {
                id: id.to_string(),
                field: "opacity".to_string(),
                value,
            });
        }
        Ok(())
    };
    match anim {
        AnimScalar::Static(value) => check(*value),
        AnimScalar::Tween { from, to, .. } => {
            check(*from)?;
            check(*to)
        }
        AnimScalar::Track(track) => {
            for key in &track.keyframes {
                check(key.value)?;
            }
            Ok(())
        }
    }
}

fn validate_effect_stack(id: &str, effects: &[EffectSpec]) -> Result<(), CompileError> {
    let mut motion_blur_count = 0_usize;
    for effect in effects {
        effect.validate(id)?;
        if matches!(effect, EffectSpec::MotionBlur { .. }) {
            motion_blur_count += 1;
        }
    }
    if motion_blur_count > 1 {
        return Err(CompileError::InvalidEffect {
            id: id.to_string(),
            message: "at most one motion_blur effect is allowed per stack".to_string(),
        });
    }
    Ok(())
}

fn validate_scope_invariants(
    elements: &[NormalizedElement],
    frames: u64,
) -> Result<(), CompileError> {
    let base_ids: HashSet<String> = elements.iter().map(|element| element.id.clone()).collect();
    let mut base_parents: BTreeMap<String, Option<String>> = BTreeMap::new();
    for element in elements {
        if let Some(parent) = &element.parent {
            if !base_ids.contains(parent) {
                return Err(CompileError::UnknownParent {
                    id: element.id.clone(),
                    parent: parent.clone(),
                });
            }
        }
        base_parents.insert(element.id.clone(), element.parent.clone());
    }
    validate_parent_graph(&base_parents)?;
    for element in elements {
        if let Some(mask) = &element.mask {
            if !base_ids.contains(&mask.target) {
                return Err(CompileError::UnknownMaskTarget {
                    id: element.id.clone(),
                    target: mask.target.clone(),
                });
            }
        }
    }

    let mut expanded_ids = HashSet::new();
    let mut expanded_parents: Vec<(String, Option<String>)> = Vec::new();
    let mut expanded_masks: Vec<(String, Option<String>)> = Vec::new();
    for element in elements {
        match &element.repeat {
            None => {
                if !expanded_ids.insert(element.id.clone()) {
                    return Err(CompileError::DuplicateExpandedId {
                        expanded_id: element.id.clone(),
                    });
                }
                expanded_parents.push((element.id.clone(), element.parent.clone()));
                expanded_masks.push((
                    element.id.clone(),
                    element.mask.as_ref().map(|mask| mask.target.clone()),
                ));
            }
            Some(repeat) => {
                for index in 0..repeat.count {
                    let expanded_id = format!("{}_{index}", element.id);
                    if !expanded_ids.insert(expanded_id.clone()) {
                        return Err(CompileError::DuplicateExpandedId { expanded_id });
                    }
                    let index_u64 =
                        u64::try_from(index).map_err(|_| CompileError::RepeatRangeOverflow {
                            id: expanded_id.clone(),
                        })?;
                    let shift = index_u64.checked_mul(repeat.step_delay).ok_or_else(|| {
                        CompileError::RepeatRangeOverflow {
                            id: expanded_id.clone(),
                        }
                    })?;
                    let start = element.range[0].checked_add(shift).ok_or_else(|| {
                        CompileError::RepeatRangeOverflow {
                            id: expanded_id.clone(),
                        }
                    })?;
                    let end = element.range[1].checked_add(shift).ok_or_else(|| {
                        CompileError::RepeatRangeOverflow {
                            id: expanded_id.clone(),
                        }
                    })?;
                    if end > frames {
                        return Err(CompileError::RepeatRangeOutOfBounds {
                            id: expanded_id,
                            start,
                            end,
                            frames,
                        });
                    }
                    expanded_parents.push((expanded_id.clone(), element.parent.clone()));
                    expanded_masks.push((
                        expanded_id,
                        element.mask.as_ref().map(|mask| mask.target.clone()),
                    ));
                }
            }
        }
    }
    let mut parents: BTreeMap<String, Option<String>> = BTreeMap::new();
    for (id, parent) in expanded_parents {
        parents.insert(id, parent);
    }
    validate_parent_graph(&parents)?;
    for (id, target) in expanded_masks {
        if let Some(target) = target {
            if !expanded_ids.contains(&target) {
                return Err(CompileError::UnknownMaskTarget { id, target });
            }
        }
    }
    Ok(())
}

fn check_finite(id: &str, field: &str, value: f64) -> Result<(), CompileError> {
    if !value.is_finite() {
        return Err(CompileError::NonFiniteNumber {
            id: id.to_string(),
            field: field.to_string(),
            value,
        });
    }
    Ok(())
}

fn parse_fps(value: &str) -> Result<Rational, CompileError> {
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

fn de_exact_two_f64<'de, D>(deserializer: D) -> Result<[f64; 2], D::Error>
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

fn de_opt_exact_two_u64<'de, D>(deserializer: D) -> Result<Option<[u64; 2]>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Some(de_exact_two_u64(deserializer)?))
}

fn de_opt_exact_two_f64<'de, D>(deserializer: D) -> Result<Option<[f64; 2]>, D::Error>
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

fn parse_anim_vec2(value: &serde_yaml_ng::Value) -> Result<AnimVec2, String> {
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

fn parse_anim_scalar(value: &serde_yaml_ng::Value) -> Result<AnimScalar, String> {
    if let Some(number) = value.as_f64() {
        return Ok(AnimScalar::Static(number));
    }
    let map = value
        .as_mapping()
        .ok_or_else(|| "expected a number or a mapping".to_string())?;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(yaml: &str) -> Result<SceneSpec, Box<dyn std::error::Error>> {
        Ok(serde_yaml_ng::from_str::<SceneSpec>(yaml)?)
    }

    fn valid_static_yaml() -> &'static str {
        "\
canvas:
  width: 64
  height: 32
  fps: 30/1
  frames: 10
  background: \"#101820\"
elements:
  - id: box
    range: [0, 10]
    pos: [1, 2]
    dim: [8, 4]
    fill: \"#ff8800\"
"
    }

    fn valid_tween_repeat_yaml() -> &'static str {
        "\
canvas:
  width: 64
  height: 32
  fps: 30/1
  frames: 20
  background: \"#101820\"
elements:
  - id: box
    range: [0, 15]
    pos:
      from: [0, 4]
      to: [40, 4]
      ease: ease_in_out
    dim: [8, 4]
    fill: \"#AABBCC\"
    repeat:
      count: 3
      step_pos: [0, 6]
      step_delay: 2
"
    }

    #[test]
    fn validates_static_scene() -> Result<(), Box<dyn std::error::Error>> {
        let spec = parse(valid_static_yaml())?;
        let scene = spec.validate()?;
        assert_eq!(scene.width, 64);
        assert_eq!(scene.height, 32);
        assert_eq!(scene.frames, 10);
        assert_eq!(scene.fps, Rational { num: 30, den: 1 });
        assert_eq!(scene.background, Rgb([0x10, 0x18, 0x20]));
        assert_eq!(scene.elements.len(), 1);
        assert_eq!(scene.elements[0].id, "box");
        assert_eq!(scene.elements[0].rgb, Rgb([0xff, 0x88, 0x00]));
        Ok(())
    }

    #[test]
    fn validates_tween_and_repeat_scene() -> Result<(), Box<dyn std::error::Error>> {
        let spec = parse(valid_tween_repeat_yaml())?;
        let scene = spec.validate()?;
        assert_eq!(scene.elements[0].rgb, Rgb([0xaa, 0xbb, 0xcc]));
        let repeat = scene.elements[0]
            .repeat
            .as_ref()
            .ok_or("repeat must be present")?;
        assert_eq!(repeat.count, 3);
        assert_eq!(repeat.step_delay, 2);
        Ok(())
    }

    #[test]
    fn rejects_duplicate_ids() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = valids_with_extra_element();
        let spec = parse(&yaml)?;
        let error = match spec.validate() {
            Ok(_) => return Err("expected duplicate id error".into()),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            CompileError::DuplicateElementId { ref id } if id == "box"
        ));
        Ok(())
    }

    fn valids_with_extra_element() -> String {
        let mut yaml = valid_static_yaml().to_string();
        yaml.push_str(
            "  - id: box\n    range: [0, 2]\n    pos: [0, 0]\n    dim: [1, 1]\n    fill: \"#000000\"\n",
        );
        yaml
    }

    #[test]
    fn rejects_start_not_before_end() -> Result<(), Box<dyn std::error::Error>> {
        for range in ["[5, 5]", "[6, 5]"] {
            let yaml = valid_static_yaml().replace("range: [0, 10]", &format!("range: {range}"));
            let spec = parse(&yaml)?;
            let error = match spec.validate() {
                Ok(_) => return Err(format!("expected range error for {range}").into()),
                Err(error) => error,
            };
            assert!(matches!(
                error,
                CompileError::InvalidRangeStartNotBeforeEnd { ref id, .. } if id == "box"
            ));
        }
        Ok(())
    }

    #[test]
    fn rejects_range_end_beyond_canvas_frames() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = valid_static_yaml().replace("range: [0, 10]", "range: [0, 11]");
        let spec = parse(&yaml)?;
        let error = match spec.validate() {
            Ok(_) => return Err("expected range end error".into()),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            CompileError::RangeEndOutOfBounds {
                ref id,
                end: 11,
                frames: 10
            } if id == "box"
        ));
        Ok(())
    }

    #[test]
    fn rejects_bad_hex_colors() -> Result<(), Box<dyn std::error::Error>> {
        for (needle, replacement) in [
            ("background: \"#101820\"", "background: \"101820\""),
            ("background: \"#101820\"", "background: \"#10182\""),
            ("background: \"#101820\"", "background: \"#gg1820\""),
            ("fill: \"#ff8800\"", "fill: \"#ff880\""),
            ("fill: \"#ff8800\"", "fill: \"red\""),
        ] {
            let yaml = valid_static_yaml().replace(needle, replacement);
            let spec = parse(&yaml)?;
            let error = match spec.validate() {
                Ok(_) => return Err(format!("expected color error for {replacement}").into()),
                Err(error) => error,
            };
            assert!(
                matches!(error, CompileError::InvalidColor { .. }),
                "expected InvalidColor, got {error}"
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_zero_fps_denominator_and_bad_fps() -> Result<(), Box<dyn std::error::Error>> {
        let zero_den = parse(&valid_static_yaml().replace("fps: 30/1", "fps: 30/0"))?;
        let error = match zero_den.validate() {
            Ok(_) => return Err("expected zero denominator error".into()),
            Err(error) => error,
        };
        assert!(matches!(error, CompileError::ZeroFpsDenominator { .. }));
        assert!(error.to_string().contains("30/0"));

        for bad in ["30", "30/1/1", "abc/1", "30/-1", "+30/1", "30/0"] {
            let yaml = valid_static_yaml().replace("fps: 30/1", &format!("fps: \"{bad}\""));
            let spec = parse(&yaml)?;
            assert!(spec.validate().is_err(), "fps `{bad}` must be rejected");
        }
        let zero_num = parse(&valid_static_yaml().replace("fps: 30/1", "fps: 0/1"))?;
        assert!(matches!(
            zero_num.validate(),
            Err(CompileError::ZeroFpsNumerator { .. })
        ));
        Ok(())
    }

    #[test]
    fn rejects_negative_dimensions_with_element_id() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = valid_static_yaml().replace("dim: [8, 4]", "dim: [8, -0.5]");
        let spec = parse(&yaml)?;
        let error = match spec.validate() {
            Ok(_) => return Err("expected negative dimension error".into()),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            CompileError::NegativeDimension { ref id, .. } if id == "box"
        ));
        assert!(error.to_string().contains("box"));
        assert!(error.to_string().contains("-0.5"));
        Ok(())
    }

    #[test]
    fn rejects_negative_tween_dimension() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = valid_tween_repeat_yaml().replace(
            "dim: [8, 4]",
            "dim:\n      from: [8, 4]\n      to: [-1, 4]\n      ease: linear",
        );
        let spec = parse(&yaml)?;
        let error = match spec.validate() {
            Ok(_) => return Err("expected negative dimension error".into()),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            CompileError::NegativeDimension { ref id, .. } if id == "box"
        ));
        Ok(())
    }

    #[test]
    fn rejects_non_finite_numbers_with_element_id() -> Result<(), Box<dyn std::error::Error>> {
        for (needle, replacement) in [
            ("pos: [1, 2]", "pos: [.nan, 2]"),
            ("pos: [1, 2]", "pos: [1, .inf]"),
            ("pos: [1, 2]", "pos: [1, -.inf]"),
            ("dim: [8, 4]", "dim: [.nan, 4]"),
        ] {
            let yaml = valid_static_yaml().replace(needle, replacement);
            let spec = parse(&yaml)?;
            let error = match spec.validate() {
                Ok(_) => return Err(format!("expected non-finite error for {replacement}").into()),
                Err(error) => error,
            };
            assert!(matches!(
                error,
                CompileError::NonFiniteNumber { ref id, .. } if id == "box"
            ));
        }
        Ok(())
    }

    #[test]
    fn rejects_unknown_keys_and_extra_sequence_items() -> Result<(), Box<dyn std::error::Error>> {
        let unknown_key = valid_static_yaml().replace("fill: \"#ff8800\"", "colour: \"#ff8800\"");
        assert!(parse(&unknown_key).is_err(), "unknown keys must fail");

        let extra_range = valid_static_yaml().replace("range: [0, 10]", "range: [0, 10, 1]");
        assert!(parse(&extra_range).is_err(), "extra range items must fail");

        let extra_pos = valid_static_yaml().replace("pos: [1, 2]", "pos: [1, 2, 3]");
        assert!(parse(&extra_pos).is_err(), "extra position items must fail");

        let short_dim = valid_static_yaml().replace("dim: [8, 4]", "dim: [8]");
        assert!(parse(&short_dim).is_err(), "short dimension must fail");
        Ok(())
    }

    #[test]
    fn rejects_empty_id_zero_canvas_and_zero_frames() -> Result<(), Box<dyn std::error::Error>> {
        let empty_id = parse(&valid_static_yaml().replace("id: box", "id: \"\""))?;
        assert!(matches!(
            empty_id.validate(),
            Err(CompileError::EmptyElementId { index: 0 })
        ));

        let zero_canvas = parse(&valid_static_yaml().replace("width: 64", "width: 0"))?;
        assert!(matches!(
            zero_canvas.validate(),
            Err(CompileError::ZeroCanvasDimensions { .. })
        ));

        let zero_frames = parse(&valid_static_yaml().replace("frames: 10", "frames: 0"))?;
        assert!(matches!(
            zero_frames.validate(),
            Err(CompileError::ZeroFrameCount)
        ));
        Ok(())
    }

    #[test]
    fn validates_physics_and_rejects_invalid_physics() -> Result<(), Box<dyn std::error::Error>> {
        let valid_gravity = valid_tween_repeat_yaml().replace(
            "      ease: ease_in_out\n",
            "      ease: linear\n      physics:\n        gravity: 0.5\n",
        );
        let scene = parse(&valid_gravity)?.validate()?;
        assert!(matches!(
            scene.elements[0].pos,
            AnimVec2::Tween {
                physics: Some(_),
                ..
            }
        ));

        let valid_velocity = valid_tween_repeat_yaml().replace(
            "      ease: ease_in_out\n",
            "      ease: linear\n      physics:\n        velocity: [1.5, 0]\n",
        );
        parse(&valid_velocity)?.validate()?;

        let both = valid_tween_repeat_yaml().replace(
            "      ease: ease_in_out\n",
            "      ease: linear\n      physics:\n        gravity: 1\n        velocity: [1, 0]\n",
        );
        assert!(matches!(
            parse(&both)?.validate(),
            Err(CompileError::InvalidPhysics { .. })
        ));

        let neither = valid_tween_repeat_yaml().replace(
            "      ease: ease_in_out\n",
            "      ease: linear\n      physics: {}\n",
        );
        assert!(matches!(
            parse(&neither)?.validate(),
            Err(CompileError::InvalidPhysics { .. })
        ));

        let on_dim = valid_tween_repeat_yaml().replace(
            "dim: [8, 4]",
            "dim:\n      from: [8, 4]\n      to: [16, 4]\n      ease: linear\n      physics:\n        gravity: 1",
        );
        assert!(matches!(
            parse(&on_dim)?.validate(),
            Err(CompileError::PhysicsOnDim { .. })
        ));
        Ok(())
    }

    #[test]
    fn rejects_duplicate_expanded_ids_and_zero_repeat_count()
    -> Result<(), Box<dyn std::error::Error>> {
        let collision = format!(
            "{}  - id: box_0\n    range: [0, 2]\n    pos: [0, 0]\n    dim: [1, 1]\n    fill: \"#000000\"\n",
            valid_tween_repeat_yaml()
        );
        let spec = parse(&collision)?;
        assert!(matches!(
            spec.validate(),
            Err(CompileError::DuplicateExpandedId { .. })
        ));

        let zero_repeat = parse(&valid_tween_repeat_yaml().replace("count: 3", "count: 0"))?;
        assert!(matches!(
            zero_repeat.validate(),
            Err(CompileError::ZeroRepeatCount { .. })
        ));
        Ok(())
    }

    fn track_keyframe(channel: &str) -> &'static str {
        match channel {
            "pos" => {
                "        keyframes:\n          - {frame: 0, value: [1, 2], ease_out: linear}\n          - {frame: 9, value: [20, 12], ease_out: linear}\n"
            }
            "dim" => {
                "        keyframes:\n          - {frame: 0, value: [4, 4], ease_out: linear}\n          - {frame: 9, value: [8, 6], ease_out: linear}\n"
            }
            "anchor" => {
                "        keyframes:\n          - {frame: 0, value: [0, 0], ease_out: linear}\n          - {frame: 9, value: [2, 2], ease_out: linear}\n"
            }
            "scale" => {
                "        keyframes:\n          - {frame: 0, value: [0.5, 0.5], ease_out: linear}\n          - {frame: 9, value: [1.5, 1.5], ease_out: linear}\n"
            }
            "rotation" => {
                "        keyframes:\n          - {frame: 0, value: 0, ease_out: linear}\n          - {frame: 9, value: 90, ease_out: linear}\n"
            }
            "skew" => {
                "        keyframes:\n          - {frame: 0, value: 0, ease_out: linear}\n          - {frame: 9, value: 15, ease_out: linear}\n"
            }
            "opacity" => {
                "        keyframes:\n          - {frame: 0, value: 0.5, ease_out: linear}\n          - {frame: 9, value: 1.0, ease_out: linear}\n"
            }
            other => unreachable!("unexpected channel {other}"),
        }
    }

    fn track_scene(channel: &str, inline_extra: &str) -> String {
        format!(
            "canvas:\n  width: 64\n  height: 32\n  fps: 30/1\n  frames: 10\n  background: \"#101820\"\nelements:\n  - id: box\n    range: [0, 10]\n{inline_extra}    fill: \"#ff8800\"\n    track:\n      {channel}:\n{}",
            track_keyframe(channel)
        )
    }

    fn assert_channel_is_track(scene: &NormalizedScene, channel: &str) {
        let element = &scene.elements[0];
        match channel {
            "pos" => assert!(matches!(element.pos, AnimVec2::Track(_))),
            "dim" => assert!(matches!(element.dim, AnimVec2::Track(_))),
            "anchor" => assert!(matches!(element.anchor, AnimVec2::Track(_))),
            "scale" => assert!(matches!(element.scale, AnimVec2::Track(_))),
            "rotation" => assert!(matches!(element.rotation, AnimScalar::Track(_))),
            "skew" => assert!(matches!(element.skew, AnimScalar::Track(_))),
            "opacity" => assert!(matches!(element.opacity, AnimScalar::Track(_))),
            other => panic!("unexpected channel {other}"),
        }
    }

    #[test]
    fn all_track_channels_validate_without_false_inline_conflicts()
    -> Result<(), Box<dyn std::error::Error>> {
        for channel in [
            "pos", "dim", "anchor", "scale", "rotation", "skew", "opacity",
        ] {
            let inline = match channel {
                "pos" => "    dim: [8, 4]\n",
                "dim" => "    pos: [1, 2]\n",
                _ => "    pos: [1, 2]\n    dim: [8, 4]\n",
            };
            let spec = parse(&track_scene(channel, inline))?;
            let scene = spec.validate().map_err(|error| {
                format!("track.{channel} should validate without inline conflict: {error}")
            })?;
            assert_channel_is_track(&scene, channel);
        }
        Ok(())
    }

    #[test]
    fn inline_and_track_same_channel_still_conflicts_explicitly()
    -> Result<(), Box<dyn std::error::Error>> {
        for channel in [
            "pos", "dim", "anchor", "scale", "rotation", "skew", "opacity",
        ] {
            let inline = match channel {
                "pos" => "    pos: [1, 2]\n    dim: [8, 4]\n",
                "dim" => "    pos: [1, 2]\n    dim: [8, 4]\n",
                "anchor" => "    pos: [1, 2]\n    dim: [8, 4]\n    anchor: [0, 0]\n",
                "scale" => "    pos: [1, 2]\n    dim: [8, 4]\n    scale: [1, 1]\n",
                "rotation" => "    pos: [1, 2]\n    dim: [8, 4]\n    rotation: 0\n",
                "skew" => "    pos: [1, 2]\n    dim: [8, 4]\n    skew: 0\n",
                "opacity" => "    pos: [1, 2]\n    dim: [8, 4]\n    opacity: 1\n",
                other => panic!("unexpected channel {other}"),
            };
            let spec = parse(&track_scene(channel, inline))?;
            match spec.validate() {
                Err(CompileError::ConflictingChannel { field, sources, .. }) => {
                    assert_eq!(field, channel);
                    assert!(
                        sources.contains(&format!("track.{channel}")),
                        "conflict sources should mention track.{channel}, got `{sources}`"
                    );
                }
                Ok(_) => {
                    return Err(format!(
                        "expected explicit conflict for inline `{channel}` and `track.{channel}`"
                    )
                    .into());
                }
                Err(other) => {
                    return Err(format!("unexpected error for {channel}: {other}").into());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_repeat_range_beyond_canvas() -> Result<(), Box<dyn std::error::Error>> {
        // range [0, 19) shifted by 2*2 = 4 => end 23 > 20 frames.
        let yaml = valid_tween_repeat_yaml().replace("range: [0, 15]", "range: [0, 19]");
        let spec = parse(&yaml)?;
        assert!(matches!(
            spec.validate(),
            Err(CompileError::RepeatRangeOutOfBounds { .. })
        ));
        Ok(())
    }
}
