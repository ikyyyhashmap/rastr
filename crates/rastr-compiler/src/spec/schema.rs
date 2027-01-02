//! YAML schema AST and normalized scene types.

use super::error::CompileError;
use super::parse::{
    de_opt_exact_two_f64, de_opt_exact_two_u64, parse_anim_scalar, parse_pair_value,
    parse_param_overrides, parse_repeat_mode,
};
use crate::composite::{MaskSpec, SamplingMode, ShapeSpec};
use crate::effects::{BlendMode, EffectSpec};
use crate::keyframes::{Curve, Keyframe, Track};
use crate::scene3d::{
    Camera3dSpec, FogSpec, LightSpec, NormalizedCamera3d, NormalizedEnvironment, NormalizedFog,
    NormalizedLight, NormalizedTransform3d, Transform3dSpec,
};
use crate::sim::{MoveEffect, NormalizedSimulation, SimulationSpec};
use rastr_audio::{AudioClip, AudioClipSpec};
use rastr_ir::color::WorkingSpace;
use rastr_ir::{Rational, Rgb};
use serde::Deserialize;
use serde::de::{self, Deserializer};
use std::collections::BTreeMap;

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
    /// Opt-in linear working space (`linear_rec709` default or `acescg`).
    #[serde(default)]
    pub working_space: Option<String>,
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

fn default_depth_test() -> bool {
    true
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
    /// 3D model transform channels (for `shape: {type: model3d}` and 3D layers).
    #[serde(default)]
    pub transform3d: Option<Transform3dSpec>,
    /// Marks a 2D layer as participating in the unified 3D world.
    #[serde(default, alias = "is3D")]
    pub is_3d: Option<bool>,
    /// 3D depth offset in pixels (positive toward the camera).
    #[serde(default)]
    pub z: Option<AnimScalar>,
    /// 3D X-axis rotation in degrees.
    #[serde(default, alias = "rotateX")]
    pub rotate_x: Option<AnimScalar>,
    /// 3D Y-axis rotation in degrees.
    #[serde(default, alias = "rotateY")]
    pub rotate_y: Option<AnimScalar>,
    /// 3D Z-axis rotation in degrees (added to 2D rotation).
    #[serde(default, alias = "rotateZ")]
    pub rotate_z: Option<AnimScalar>,
    /// Whether this quad depth-tests against the shared 3D Z-buffer
    /// (defaults to `true`). When `false`, the quad composites in painter's
    /// order without Z-buffer rejection or writes.
    #[serde(default = "default_depth_test")]
    pub depth_test: bool,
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
    /// Render this element only as a matte source (hidden from direct output).
    #[serde(default, alias = "is_matte")]
    pub matte_only: bool,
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
    /// 3D depth track.
    #[serde(default)]
    pub z: Option<Track<f64>>,
    /// 3D X rotation track (degrees).
    #[serde(default, alias = "rotateX")]
    pub rotate_x: Option<Track<f64>>,
    /// 3D Y rotation track (degrees).
    #[serde(default, alias = "rotateY")]
    pub rotate_y: Option<Track<f64>>,
    /// 3D Z rotation track (degrees).
    #[serde(default, alias = "rotateZ")]
    pub rotate_z: Option<Track<f64>>,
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
    /// Sandboxed deterministic expression evaluated at `(frame, fps, t)`.
    Expr {
        /// Original expression source text.
        source: String,
        /// Parsed expression AST.
        program: crate::expr::ExprProgram,
    },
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
            Self::Expr { source, program } => Self::Expr {
                source: source.clone(),
                program: program.clone(),
            },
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
    /// Validated optional HDR environment map (`camera3d.environment` or
    /// `lights: [{type: environment}]`).
    pub environment: Option<NormalizedEnvironment>,
    /// Validated optional depth fog.
    pub fog: Option<NormalizedFog>,
    /// Validated audio clips in declaration order.
    pub audio: Vec<AudioClip>,
    /// Validated master audio effect chain.
    pub audio_fx: Vec<rastr_audio::AudioFx>,
    /// Opt-in linear working space (`LinearRec709` default, `AcesCg` opt-in).
    pub working_space: WorkingSpace,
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
    /// True when this layer only feeds masks and is not directly visible.
    pub matte_only: bool,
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
    /// True when this element participates in the unified 3D world.
    pub is_3d: bool,
    /// 3D depth animation channel.
    pub z: AnimScalar,
    /// 3D X rotation animation channel.
    pub rotate_x: AnimScalar,
    /// 3D Y rotation animation channel.
    pub rotate_y: AnimScalar,
    /// 3D Z rotation animation channel.
    pub rotate_z: AnimScalar,
    /// Whether this quad depth-tests against the shared 3D Z-buffer.
    pub depth_test: bool,
    /// Time remap from global outer frames to this element's local timeline.
    pub time_remap: TimeRemap,
    /// Local active range in the element's native timeline (used for tween
    /// progress); equals `range` for non-remapped elements.
    pub local_range: [u64; 2],
}
