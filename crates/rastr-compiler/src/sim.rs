//! Deterministic physics and procedural particle simulation pass.
//!
//! Simulations are baked across `0..frames` before compositing. The integrator
//! is a fixed-substep semi-implicit Euler scheme whose substep count is derived
//! from the rational frame rate:
//!
//! ```text
//! substeps_per_frame = max(1, ceil(fps.num / fps.den))
//! dt_frame           = fps.den / fps.num seconds
//! dt_substep         = dt_frame / substeps_per_frame
//! ```
//!
//! Particle randomness uses [`SplitMix64`] seeded only from the YAML `seed`, so
//! the same scene always produces byte-identical particle clouds. All angles
//! use the crate's deterministic trig helpers instead of platform libm.

use crate::eval::evaluate_element_local;
use crate::expand::ExpandedElement;
use crate::math::{sin_cos_deg, sin_deg};
use crate::spec::{CompileError, NormalizedScene, parse_color};
use rastr_ir::{Rational, Rgb};
use serde::Deserialize;
use serde::de::Deserializer;
use std::collections::BTreeMap;

/// Raw simulation declaration as parsed from YAML.
#[derive(Debug, Clone, PartialEq)]
pub enum SimulationSpec {
    /// Gravity + velocity + bounce against canvas bounds.
    Gravity(GravitySpec),
    /// Seeded deterministic particle emitter.
    ParticleEmitter(ParticleEmitterSpec),
}

/// Raw gravity behavior parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct GravitySpec {
    /// Acceleration `[gx, gy]` in pixels/second^2.
    pub g: [f64; 2],
    /// Initial velocity in pixels/second.
    pub velocity: [f64; 2],
    /// Coefficient of restitution for bounds bounces in `[0, 1]`.
    pub restitution: f64,
    /// Velocity drag (per second).
    pub drag: f64,
}

/// Raw particle emitter parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ParticleEmitterSpec {
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Particles spawned per frame (fractional accumulation allowed).
    pub spawn_rate: f64,
    /// Particle lifetime in integer frames.
    pub lifetime: u64,
    /// Optional emitter origin; falls back to `element.pos` at range start.
    pub pos: Option<[f64; 2]>,
    /// Emission cone spread in degrees around upward (-90°).
    pub spread: f64,
    /// Base emission speed in pixels/second.
    pub speed: f64,
    /// Gravity acceleration `[gx, gy]` in pixels/second^2.
    pub gravity: [f64; 2],
    /// Optional particle dimensions; falls back to `element.dim` at start.
    pub dim: Option<[f64; 2]>,
    /// Optional color stops over lifetime (`#rrggbb`); falls back to fill.
    pub fill_over_life: Option<Vec<String>>,
    /// Optional restitution for bouncing off canvas bounds in `[0, 1]`.
    pub restitution: Option<f64>,
    /// Optional number of frames to simulate before the element's active range.
    pub pre_roll: u64,
    /// Render particles as soft radial falloff sprites instead of hard rects.
    pub soft: bool,
}

/// Validated simulation with colors parsed.
#[derive(Debug, Clone, PartialEq)]
pub enum NormalizedSimulation {
    /// Validated gravity behavior.
    Gravity(NormalizedGravity),
    /// Validated particle emitter.
    ParticleEmitter(NormalizedParticleEmitter),
}

/// Validated gravity behavior.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedGravity {
    /// Acceleration `[gx, gy]` in pixels/second^2.
    pub g: [f64; 2],
    /// Initial velocity in pixels/second.
    pub velocity: [f64; 2],
    /// Restitution in `[0, 1]`.
    pub restitution: f64,
    /// Drag coefficient per second.
    pub drag: f64,
}

/// Validated particle emitter.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedParticleEmitter {
    /// PRNG seed.
    pub seed: u64,
    /// Spawn rate per frame.
    pub spawn_rate: f64,
    /// Lifetime in frames.
    pub lifetime: u64,
    /// Origin.
    pub pos: [f64; 2],
    /// Cone spread in degrees.
    pub spread: f64,
    /// Base speed in pixels/second.
    pub speed: f64,
    /// Gravity `[gx, gy]` in pixels/second^2.
    pub gravity: [f64; 2],
    /// Particle size.
    pub dim: [f64; 2],
    /// Color stops over lifetime (at least one).
    pub fill_over_life: Vec<Rgb>,
    /// Restitution in `[0, 1]`.
    pub restitution: f64,
    /// Frames simulated before the element's active range.
    pub pre_roll: u64,
    /// Render particles as soft radial falloff sprites instead of hard rects.
    pub soft: bool,
}

/// Deterministic SplitMix64 PRNG (no OS entropy, no external crates).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a generator with the given seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns the next `f64` in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        let value = self.next_u64() >> 11;
        value as f64 * (1.0 / ((1_u64 << 53) as f64))
    }
}

/// One baked particle at a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedParticle {
    /// World/canvas position of the particle's top-left.
    pub pos: [f64; 2],
    /// Particle size `[w, h]`.
    pub dim: [f64; 2],
    /// Interpolated fill color at the particle's age.
    pub rgb: Rgb,
}

/// Baked per-element simulation state at one frame.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BakedElementState {
    /// Position override for gravity-driven elements.
    pub position: Option<[f64; 2]>,
    /// Particle cloud for emitter elements.
    pub particles: Option<Vec<BakedParticle>>,
}

/// Baked simulation output for all frames.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedSimulation {
    /// Fixed substeps per frame derived from the rational FPS.
    pub substeps_per_frame: usize,
    /// Per-frame map from expanded element id to baked state.
    pub frames: Vec<BTreeMap<String, BakedElementState>>,
}

impl BakedSimulation {
    /// Returns the baked state for `element_id` at `frame`, if any.
    #[must_use]
    pub fn state(&self, frame: usize, element_id: &str) -> Option<&BakedElementState> {
        self.frames.get(frame).and_then(|map| map.get(element_id))
    }

    /// Collects gravity position overrides for `frame`.
    #[must_use]
    pub fn position_overrides(&self, frame: usize) -> BTreeMap<String, [f64; 2]> {
        let mut out = BTreeMap::new();
        if let Some(map) = self.frames.get(frame) {
            for (id, state) in map {
                if let Some(position) = state.position {
                    out.insert(id.clone(), position);
                }
            }
        }
        out
    }
}

/// Computes the deterministic substep count per frame from the rational FPS.
#[must_use]
pub fn substeps_per_frame(fps: Rational) -> usize {
    let den = u64::from(fps.den.max(1));
    let num = u64::from(fps.num.max(1));
    let ceil = num.div_ceil(den);
    usize::try_from(ceil.max(1)).unwrap_or(1)
}

/// Validates and normalizes a raw simulation declaration.
pub fn normalize_simulation(
    id: &str,
    spec: &SimulationSpec,
    fallback_pos: [f64; 2],
    fallback_dim: [f64; 2],
    fallback_rgb: Rgb,
) -> Result<NormalizedSimulation, CompileError> {
    let sim_err = |message: String| CompileError::InvalidSimulation {
        id: id.to_string(),
        message,
    };
    match spec {
        SimulationSpec::Gravity(gravity) => {
            validate_vec2(id, &gravity.g, "simulation.g")?;
            validate_vec2(id, &gravity.velocity, "simulation.velocity")?;
            if !gravity.restitution.is_finite() || !(0.0..=1.0).contains(&gravity.restitution) {
                return Err(sim_err(format!(
                    "restitution must be within [0, 1], found {}",
                    gravity.restitution
                )));
            }
            if !gravity.drag.is_finite() || gravity.drag < 0.0 {
                return Err(sim_err(format!(
                    "drag must be finite and >= 0, found {}",
                    gravity.drag
                )));
            }
            Ok(NormalizedSimulation::Gravity(NormalizedGravity {
                g: gravity.g,
                velocity: gravity.velocity,
                restitution: gravity.restitution,
                drag: gravity.drag,
            }))
        }
        SimulationSpec::ParticleEmitter(emitter) => {
            if !emitter.spawn_rate.is_finite() || emitter.spawn_rate < 0.0 {
                return Err(sim_err(format!(
                    "spawn_rate must be finite and >= 0, found {}",
                    emitter.spawn_rate
                )));
            }
            if emitter.lifetime == 0 {
                return Err(sim_err("lifetime must be > 0 frames".to_string()));
            }
            let pos = emitter.pos.unwrap_or(fallback_pos);
            let dim = emitter.dim.unwrap_or(fallback_dim);
            validate_vec2(id, &pos, "simulation.pos")?;
            validate_vec2(id, &emitter.gravity, "simulation.gravity")?;
            for (component, value) in dim.iter().enumerate() {
                if !value.is_finite() {
                    return Err(sim_err(format!(
                        "simulation.dim[{component}] must be finite, found {value}"
                    )));
                }
                if *value < 0.0 {
                    return Err(CompileError::NegativeDimension {
                        id: id.to_string(),
                        field: format!("simulation.dim[{component}]"),
                        value: *value,
                    });
                }
            }
            if !emitter.spread.is_finite() || emitter.spread < 0.0 {
                return Err(sim_err(format!(
                    "spread must be finite and >= 0, found {}",
                    emitter.spread
                )));
            }
            if !emitter.speed.is_finite() || emitter.speed < 0.0 {
                return Err(sim_err(format!(
                    "speed must be finite and >= 0, found {}",
                    emitter.speed
                )));
            }
            let restitution = emitter.restitution.unwrap_or(0.6);
            if !restitution.is_finite() || !(0.0..=1.0).contains(&restitution) {
                return Err(sim_err(format!(
                    "restitution must be within [0, 1], found {restitution}"
                )));
            }
            let fill_over_life = match &emitter.fill_over_life {
                None => vec![fallback_rgb],
                Some(stops) => {
                    if stops.is_empty() {
                        return Err(sim_err(
                            "fill_over_life must contain at least one color".to_string(),
                        ));
                    }
                    let mut colors = Vec::with_capacity(stops.len());
                    for (index, color) in stops.iter().enumerate() {
                        let context = format!("element `{id}`.simulation.fill_over_life[{index}]");
                        colors.push(parse_color(&context, color)?);
                    }
                    colors
                }
            };
            Ok(NormalizedSimulation::ParticleEmitter(
                NormalizedParticleEmitter {
                    seed: emitter.seed,
                    spawn_rate: emitter.spawn_rate,
                    lifetime: emitter.lifetime,
                    pos,
                    spread: emitter.spread,
                    speed: emitter.speed,
                    gravity: emitter.gravity,
                    dim,
                    fill_over_life,
                    restitution,
                    pre_roll: emitter.pre_roll,
                    soft: emitter.soft,
                },
            ))
        }
    }
}

fn validate_vec2(id: &str, value: &[f64; 2], field: &str) -> Result<(), CompileError> {
    for (index, component) in value.iter().enumerate() {
        if !component.is_finite() {
            return Err(CompileError::InvalidSimulation {
                id: id.to_string(),
                message: format!("{field}[{index}] must be finite, found {component}"),
            });
        }
    }
    Ok(())
}

impl<'de> Deserialize<'de> for SimulationSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_simulation_value(&value).map_err(serde::de::Error::custom)
    }
}

fn parse_simulation_value(value: &serde_yaml_ng::Value) -> Result<SimulationSpec, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "simulation must be a mapping with a `type` field".to_string())?;
    let type_name = map
        .get(serde_yaml_ng::Value::String("type".to_string()))
        .and_then(serde_yaml_ng::Value::as_str)
        .ok_or_else(|| "simulation requires a string `type` field".to_string())?;
    match type_name {
        "gravity" => {
            reject_unknown_keys(map, &["type", "g", "velocity", "restitution", "drag"])?;
            let g = required_vec2(map, "g")?;
            let velocity = optional_vec2(map, "velocity")?.unwrap_or([0.0, 0.0]);
            let restitution = optional_f64(map, "restitution")?.unwrap_or(0.0);
            let drag = optional_f64(map, "drag")?.unwrap_or(0.0);
            Ok(SimulationSpec::Gravity(GravitySpec {
                g,
                velocity,
                restitution,
                drag,
            }))
        }
        "particle_emitter" => {
            reject_unknown_keys(
                map,
                &[
                    "type",
                    "seed",
                    "spawn_rate",
                    "lifetime",
                    "pos",
                    "spread",
                    "speed",
                    "gravity",
                    "dim",
                    "fill_over_life",
                    "restitution",
                    "pre_roll",
                    "soft",
                ],
            )?;
            let seed = required_u64(map, "seed")?;
            let spawn_rate = required_f64(map, "spawn_rate")?;
            let lifetime = required_u64(map, "lifetime")?;
            let pos = optional_vec2(map, "pos")?;
            let spread = required_f64(map, "spread")?;
            let speed = required_f64(map, "speed")?;
            let gravity = required_vec2(map, "gravity")?;
            let dim = optional_vec2(map, "dim")?;
            let fill_over_life = optional_color_list(map, "fill_over_life")?;
            let restitution = optional_f64(map, "restitution")?;
            let pre_roll = optional_u64(map, "pre_roll")?.unwrap_or(0);
            let soft = match map.get(serde_yaml_ng::Value::String("soft".to_string())) {
                None => false,
                Some(value) => value
                    .as_bool()
                    .ok_or_else(|| "particle_emitter `soft` must be a boolean".to_string())?,
            };
            Ok(SimulationSpec::ParticleEmitter(ParticleEmitterSpec {
                seed,
                spawn_rate,
                lifetime,
                pos,
                spread,
                speed,
                gravity,
                dim,
                fill_over_life,
                restitution,
                pre_roll,
                soft,
            }))
        }
        other => Err(format!(
            "unknown simulation type `{other}`; expected `gravity` or `particle_emitter`"
        )),
    }
}

fn reject_unknown_keys(map: &serde_yaml_ng::Mapping, allowed: &[&str]) -> Result<(), String> {
    for key in map.keys() {
        let Some(name) = key.as_str() else {
            return Err("simulation mapping keys must be strings".to_string());
        };
        if !allowed.contains(&name) {
            return Err(format!(
                "unknown simulation field `{name}`; expected one of: {}",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

fn get_value<'a>(map: &'a serde_yaml_ng::Mapping, key: &str) -> Option<&'a serde_yaml_ng::Value> {
    map.get(serde_yaml_ng::Value::String(key.to_string()))
}

fn required_vec2(map: &serde_yaml_ng::Mapping, key: &str) -> Result<[f64; 2], String> {
    let value = get_value(map, key).ok_or_else(|| format!("missing required field `{key}`"))?;
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("field `{key}` must be a 2-number array"))?;
    if items.len() != 2 {
        return Err(format!("field `{key}` must have exactly 2 numbers"));
    }
    Ok([
        items[0]
            .as_f64()
            .ok_or_else(|| format!("{key}[0] must be a number"))?,
        items[1]
            .as_f64()
            .ok_or_else(|| format!("{key}[1] must be a number"))?,
    ])
}

fn optional_vec2(map: &serde_yaml_ng::Mapping, key: &str) -> Result<Option<[f64; 2]>, String> {
    match get_value(map, key) {
        None => Ok(None),
        Some(_) => Ok(Some(required_vec2(map, key)?)),
    }
}

fn required_f64(map: &serde_yaml_ng::Mapping, key: &str) -> Result<f64, String> {
    get_value(map, key)
        .ok_or_else(|| format!("missing required field `{key}`"))?
        .as_f64()
        .ok_or_else(|| format!("field `{key}` must be a number"))
}

fn optional_f64(map: &serde_yaml_ng::Mapping, key: &str) -> Result<Option<f64>, String> {
    match get_value(map, key) {
        None => Ok(None),
        Some(value) => {
            Ok(Some(value.as_f64().ok_or_else(|| {
                format!("field `{key}` must be a number")
            })?))
        }
    }
}

fn required_u64(map: &serde_yaml_ng::Mapping, key: &str) -> Result<u64, String> {
    get_value(map, key)
        .ok_or_else(|| format!("missing required field `{key}`"))?
        .as_u64()
        .ok_or_else(|| format!("field `{key}` must be a non-negative integer"))
}

fn optional_u64(map: &serde_yaml_ng::Mapping, key: &str) -> Result<Option<u64>, String> {
    match get_value(map, key) {
        None => Ok(None),
        Some(value) => {
            Ok(Some(value.as_u64().ok_or_else(|| {
                format!("field `{key}` must be a non-negative integer")
            })?))
        }
    }
}

fn optional_color_list(
    map: &serde_yaml_ng::Mapping,
    key: &str,
) -> Result<Option<Vec<String>>, String> {
    let Some(value) = get_value(map, key) else {
        return Ok(None);
    };
    if let Some(color) = value.as_str() {
        return Ok(Some(vec![color.to_string()]));
    }
    let items = value.as_sequence().ok_or_else(|| {
        format!("field `{key}` must be a color string or a list of color strings")
    })?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let color = item
            .as_str()
            .ok_or_else(|| format!("field `{key}` entries must be color strings"))?;
        out.push(color.to_string());
    }
    Ok(Some(out))
}

/// Procedural element motion effect composited with animated 2D transforms.
#[derive(Debug, Clone, PartialEq)]
pub enum MoveEffect {
    /// Sinusoidal position oscillation (`amp` in pixels, `phase` in degrees).
    Oscillate {
        /// Per-axis amplitude in pixels.
        amp: [f64; 2],
        /// Oscillation frequency in Hz.
        freq_hz: f64,
        /// Phase offset in degrees.
        phase: f64,
    },
    /// Sinusoidal rotation swing around the element anchor.
    Swing {
        /// Peak swing angle in degrees.
        angle_deg: f64,
        /// Swing frequency in Hz.
        freq_hz: f64,
        /// Phase offset in degrees.
        phase: f64,
    },
    /// Deterministic seeded shake noise on position.
    AutoShake {
        /// SplitMix64 seed.
        seed: u64,
        /// Peak per-axis displacement in pixels.
        amp: [f64; 2],
        /// Noise frequency in Hz.
        freq_hz: f64,
    },
    /// Sinusoidal scale pulse between min and max multipliers.
    Pulse {
        /// Minimum scale factor.
        min_scale: f64,
        /// Maximum scale factor.
        max_scale: f64,
        /// Pulse frequency in Hz.
        freq_hz: f64,
    },
    /// Trailing time-offset copies with opacity decay.
    Echo {
        /// Number of additional ghost copies.
        copies: u32,
        /// Frame delay between copies.
        frame_step: u64,
        /// Opacity multiplier for each successive copy.
        opacity_decay: f64,
    },
}

impl MoveEffect {
    /// Validates effect parameters.
    pub fn validate(&self, id: &str) -> Result<(), CompileError> {
        let err = |message: String| CompileError::InvalidEffect {
            id: id.to_string(),
            message,
        };
        match self {
            Self::Oscillate {
                amp,
                freq_hz,
                phase,
            } => {
                finite_pair(id, "move_effects.oscillate.amp", *amp)?;
                finite_f64(id, "move_effects.oscillate.freq_hz", *freq_hz)?;
                finite_f64(id, "move_effects.oscillate.phase", *phase)?;
                if *freq_hz < 0.0 {
                    return Err(err(format!(
                        "oscillate freq_hz must be >= 0, found {freq_hz}"
                    )));
                }
                Ok(())
            }
            Self::Swing {
                angle_deg,
                freq_hz,
                phase,
            } => {
                finite_f64(id, "move_effects.swing.angle_deg", *angle_deg)?;
                finite_f64(id, "move_effects.swing.freq_hz", *freq_hz)?;
                finite_f64(id, "move_effects.swing.phase", *phase)?;
                if *freq_hz < 0.0 {
                    return Err(err(format!("swing freq_hz must be >= 0, found {freq_hz}")));
                }
                Ok(())
            }
            Self::AutoShake {
                seed: _,
                amp,
                freq_hz,
            } => {
                finite_pair(id, "move_effects.auto_shake.amp", *amp)?;
                finite_f64(id, "move_effects.auto_shake.freq_hz", *freq_hz)?;
                if *freq_hz < 0.0 {
                    return Err(err(format!(
                        "auto_shake freq_hz must be >= 0, found {freq_hz}"
                    )));
                }
                Ok(())
            }
            Self::Pulse {
                min_scale,
                max_scale,
                freq_hz,
            } => {
                finite_f64(id, "move_effects.pulse.min_scale", *min_scale)?;
                finite_f64(id, "move_effects.pulse.max_scale", *max_scale)?;
                finite_f64(id, "move_effects.pulse.freq_hz", *freq_hz)?;
                if *min_scale < 0.0 || *max_scale < *min_scale {
                    return Err(err(format!(
                        "pulse requires 0 <= min_scale <= max_scale, found {min_scale}..{max_scale}"
                    )));
                }
                if *freq_hz < 0.0 {
                    return Err(err(format!("pulse freq_hz must be >= 0, found {freq_hz}")));
                }
                Ok(())
            }
            Self::Echo {
                copies,
                frame_step: _,
                opacity_decay,
            } => {
                if *copies > 64 {
                    return Err(err(format!("echo copies {copies} exceeds maximum 64")));
                }
                if !opacity_decay.is_finite() || !(0.0..=1.0).contains(opacity_decay) {
                    return Err(err(format!(
                        "echo opacity_decay must be within [0, 1], found {opacity_decay}"
                    )));
                }
                Ok(())
            }
        }
    }
}

fn finite_f64(id: &str, field: &str, value: f64) -> Result<(), CompileError> {
    if !value.is_finite() {
        return Err(CompileError::NonFiniteNumber {
            id: id.to_string(),
            field: field.to_string(),
            value,
        });
    }
    Ok(())
}

fn finite_pair(id: &str, field: &str, value: [f64; 2]) -> Result<(), CompileError> {
    finite_f64(id, &format!("{field}[0]"), value[0])?;
    finite_f64(id, &format!("{field}[1]"), value[1])
}

impl<'de> Deserialize<'de> for MoveEffect {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_move_effect(&value).map_err(serde::de::Error::custom)
    }
}

fn parse_move_effect(value: &serde_yaml_ng::Value) -> Result<MoveEffect, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "move_effects entry must be a mapping".to_string())?;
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
            .ok_or_else(|| "empty move_effect".to_string())?;
        let kind = key
            .as_str()
            .ok_or_else(|| "move_effect keys must be strings".to_string())?
            .to_string();
        let inner_map = inner
            .as_mapping()
            .ok_or_else(|| "move_effect value must be a mapping".to_string())?
            .clone();
        (kind, inner_map)
    } else {
        return Err("move_effect requires a `type` field or a single effect key".to_string());
    };
    let normalized = kind.to_ascii_lowercase();
    match normalized.as_str() {
        "oscillate" => {
            reject_move_fields(&fields, &["amp", "freq_hz", "phase"])?;
            let amp = required_pair(&fields, "amp")?;
            let freq_hz = required_number(&fields, "freq_hz")?;
            let phase = optional_number(&fields, "phase")?.unwrap_or(0.0);
            Ok(MoveEffect::Oscillate {
                amp,
                freq_hz,
                phase,
            })
        }
        "swing" => {
            reject_move_fields(&fields, &["angle_deg", "freq_hz", "phase"])?;
            let angle_deg = required_number(&fields, "angle_deg")?;
            let freq_hz = required_number(&fields, "freq_hz")?;
            let phase = optional_number(&fields, "phase")?.unwrap_or(0.0);
            Ok(MoveEffect::Swing {
                angle_deg,
                freq_hz,
                phase,
            })
        }
        "auto_shake" | "autoshake" => {
            reject_move_fields(&fields, &["seed", "amp", "freq_hz"])?;
            let seed = fields
                .get(serde_yaml_ng::Value::String("seed".to_string()))
                .ok_or_else(|| "auto_shake requires `seed`".to_string())?
                .as_u64()
                .ok_or_else(|| "auto_shake `seed` must be a u64".to_string())?;
            let amp = required_pair(&fields, "amp")?;
            let freq_hz = required_number(&fields, "freq_hz")?;
            Ok(MoveEffect::AutoShake { seed, amp, freq_hz })
        }
        "pulse" => {
            reject_move_fields(&fields, &["min_scale", "max_scale", "freq_hz"])?;
            let min_scale = required_number(&fields, "min_scale")?;
            let max_scale = required_number(&fields, "max_scale")?;
            let freq_hz = required_number(&fields, "freq_hz")?;
            Ok(MoveEffect::Pulse {
                min_scale,
                max_scale,
                freq_hz,
            })
        }
        "echo" => {
            reject_move_fields(&fields, &["copies", "frame_step", "opacity_decay"])?;
            let copies = fields
                .get(serde_yaml_ng::Value::String("copies".to_string()))
                .ok_or_else(|| "echo requires `copies`".to_string())?
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| "echo `copies` must be a u32".to_string())?;
            let frame_step = fields
                .get(serde_yaml_ng::Value::String("frame_step".to_string()))
                .ok_or_else(|| "echo requires `frame_step`".to_string())?
                .as_u64()
                .ok_or_else(|| "echo `frame_step` must be a u64".to_string())?;
            let opacity_decay = required_number(&fields, "opacity_decay")?;
            Ok(MoveEffect::Echo {
                copies,
                frame_step,
                opacity_decay,
            })
        }
        other => Err(format!(
            "unknown move_effect `{other}`; expected oscillate, swing, auto_shake, pulse, or echo"
        )),
    }
}

fn reject_move_fields(map: &serde_yaml_ng::Mapping, allowed: &[&str]) -> Result<(), String> {
    for key in map.keys() {
        let Some(name) = key.as_str() else {
            return Err("move_effect keys must be strings".to_string());
        };
        if !allowed.contains(&name) {
            return Err(format!(
                "unknown move_effect field `{name}`; expected one of: {}",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

fn required_number(map: &serde_yaml_ng::Mapping, key: &str) -> Result<f64, String> {
    map.get(serde_yaml_ng::Value::String(key.to_string()))
        .ok_or_else(|| format!("missing required field `{key}`"))?
        .as_f64()
        .ok_or_else(|| format!("field `{key}` must be a number"))
}

fn optional_number(map: &serde_yaml_ng::Mapping, key: &str) -> Result<Option<f64>, String> {
    match map.get(serde_yaml_ng::Value::String(key.to_string())) {
        None => Ok(None),
        Some(value) => {
            Ok(Some(value.as_f64().ok_or_else(|| {
                format!("field `{key}` must be a number")
            })?))
        }
    }
}

fn required_pair(map: &serde_yaml_ng::Mapping, key: &str) -> Result<[f64; 2], String> {
    let value = map
        .get(serde_yaml_ng::Value::String(key.to_string()))
        .ok_or_else(|| format!("missing required field `{key}`"))?;
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("field `{key}` must be a 2-number array"))?;
    if items.len() != 2 {
        return Err(format!("field `{key}` must have exactly 2 numbers"));
    }
    Ok([
        items[0]
            .as_f64()
            .ok_or_else(|| format!("{key}[0] must be a number"))?,
        items[1]
            .as_f64()
            .ok_or_else(|| format!("{key}[1] must be a number"))?,
    ])
}

/// Applies procedural movement effects to sampled local transform channels.
pub fn apply_move_effects(
    effects: &[MoveEffect],
    fps: Rational,
    time: f64,
    position: &mut [f64; 2],
    rotation: &mut f64,
    scale: &mut [f64; 2],
) {
    let seconds = time * f64::from(fps.den.max(1)) / f64::from(fps.num.max(1));
    for effect in effects {
        match effect {
            MoveEffect::Oscillate {
                amp,
                freq_hz,
                phase,
            } => {
                let angle = 360.0 * freq_hz * seconds + phase;
                let (s, c) = sin_cos_deg(angle);
                position[0] += amp[0] * s;
                position[1] += amp[1] * c;
            }
            MoveEffect::Swing {
                angle_deg,
                freq_hz,
                phase,
            } => {
                let angle = 360.0 * freq_hz * seconds + phase;
                *rotation += angle_deg * sin_deg(angle);
            }
            MoveEffect::AutoShake { seed, amp, freq_hz } => {
                let tick_f = seconds * freq_hz;
                let tick = tick_f.floor();
                let frac = tick_f - tick;
                let tick_i = tick as i64;
                let nx0 = shake_value(*seed, tick_i, 0);
                let nx1 = shake_value(*seed, tick_i + 1, 0);
                let ny0 = shake_value(*seed, tick_i, 1);
                let ny1 = shake_value(*seed, tick_i + 1, 1);
                position[0] += amp[0] * (nx0 + (nx1 - nx0) * frac);
                position[1] += amp[1] * (ny0 + (ny1 - ny0) * frac);
            }
            MoveEffect::Pulse {
                min_scale,
                max_scale,
                freq_hz,
            } => {
                let angle = 360.0 * freq_hz * seconds;
                let (s, _) = sin_cos_deg(angle);
                let factor = min_scale + (max_scale - min_scale) * (0.5 + 0.5 * s);
                scale[0] *= factor;
                scale[1] *= factor;
            }
            MoveEffect::Echo { .. } => {}
        }
    }
}

fn shake_value(seed: u64, tick: i64, axis: u64) -> f64 {
    let mixed = seed
        ^ (tick as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ axis.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let mut rng = SplitMix64::new(mixed);
    rng.next_f64() * 2.0 - 1.0
}

#[derive(Debug, Clone)]
struct ParticleState {
    pos: [f64; 2],
    vel: [f64; 2],
    age: u64,
}

/// Bakes every simulation in `elements` across `0..scene.frames`.
pub fn bake_simulations(
    scene: &NormalizedScene,
    elements: &[ExpandedElement],
) -> Result<BakedSimulation, CompileError> {
    let substeps = substeps_per_frame(scene.fps);
    let frame_count =
        usize::try_from(scene.frames).map_err(|_| CompileError::FrameIndexOverflow {
            frame: scene.frames,
        })?;
    let mut per_frame: Vec<BTreeMap<String, BakedElementState>> =
        vec![BTreeMap::new(); frame_count];

    for element in elements {
        let Some(simulation) = &element.simulation else {
            continue;
        };
        match simulation {
            NormalizedSimulation::Gravity(gravity) => {
                bake_gravity(scene, element, gravity, substeps, &mut per_frame)?;
            }
            NormalizedSimulation::ParticleEmitter(emitter) => {
                bake_emitter(scene, element, emitter, substeps, &mut per_frame)?;
            }
        }
    }

    Ok(BakedSimulation {
        substeps_per_frame: substeps,
        frames: per_frame,
    })
}

fn frame_duration_seconds(scene: &NormalizedScene) -> f64 {
    f64::from(scene.fps.den.max(1)) / f64::from(scene.fps.num.max(1))
}

fn bounds_max(canvas: u32, size: f64) -> f64 {
    (f64::from(canvas) - size).max(0.0)
}

fn integrate_with_bounce(
    pos: &mut [f64; 2],
    vel: &mut [f64; 2],
    next_pos: [f64; 2],
    bounds: [f64; 2],
    restitution: f64,
) {
    pos[0] = next_pos[0];
    pos[1] = next_pos[1];
    for axis in 0..2 {
        if pos[axis] < 0.0 {
            pos[axis] = 0.0;
            if vel[axis] < 0.0 {
                vel[axis] = -vel[axis] * restitution;
            }
        } else if pos[axis] > bounds[axis] {
            pos[axis] = bounds[axis];
            if vel[axis] > 0.0 {
                vel[axis] = -vel[axis] * restitution;
            }
        }
    }
}

fn bake_gravity(
    scene: &NormalizedScene,
    element: &ExpandedElement,
    gravity: &NormalizedGravity,
    substeps: usize,
    per_frame: &mut [BTreeMap<String, BakedElementState>],
) -> Result<(), CompileError> {
    let start_frame = element.range[0];
    let start_index = usize::try_from(start_frame)
        .map_err(|_| CompileError::FrameIndexOverflow { frame: start_frame })?;
    if start_index >= per_frame.len() {
        return Ok(());
    }
    let (_, local_start) = evaluate_element_local(element, start_frame as f64)?;
    let mut pos = local_start.position;
    let mut vel = gravity.velocity;
    let dt_frame = frame_duration_seconds(scene);
    let dt = dt_frame / substeps as f64;

    for frame in start_frame..scene.frames {
        let frame_index =
            usize::try_from(frame).map_err(|_| CompileError::FrameIndexOverflow { frame })?;
        let (dim, _) = evaluate_element_local(element, frame as f64)?;
        per_frame[frame_index].insert(
            element.id.clone(),
            BakedElementState {
                position: Some(pos),
                particles: None,
            },
        );
        let bounds = [
            bounds_max(scene.width, dim[0]),
            bounds_max(scene.height, dim[1]),
        ];
        for _ in 0..substeps {
            vel[0] += gravity.g[0] * dt;
            vel[1] += gravity.g[1] * dt;
            let next = [pos[0] + vel[0] * dt, pos[1] + vel[1] * dt];
            integrate_with_bounce(&mut pos, &mut vel, next, bounds, gravity.restitution);
            let drag_factor = 1.0 / (1.0 + gravity.drag * dt);
            vel[0] *= drag_factor;
            vel[1] *= drag_factor;
        }
    }
    Ok(())
}

fn advance_particles(
    particles: &mut Vec<ParticleState>,
    emitter: &NormalizedParticleEmitter,
    substeps: usize,
    dt: f64,
    bounds: [f64; 2],
) {
    for particle in particles.iter_mut() {
        for _ in 0..substeps {
            particle.vel[0] += emitter.gravity[0] * dt;
            particle.vel[1] += emitter.gravity[1] * dt;
            let next = [
                particle.pos[0] + particle.vel[0] * dt,
                particle.pos[1] + particle.vel[1] * dt,
            ];
            integrate_with_bounce(
                &mut particle.pos,
                &mut particle.vel,
                next,
                bounds,
                emitter.restitution,
            );
        }
        particle.age += 1;
    }
    particles.retain(|particle| particle.age < emitter.lifetime);
}

fn spawn_particles(
    particles: &mut Vec<ParticleState>,
    emitter: &NormalizedParticleEmitter,
    rng: &mut SplitMix64,
    spawn_accumulator: &mut f64,
) {
    *spawn_accumulator += emitter.spawn_rate;
    while *spawn_accumulator >= 1.0 {
        *spawn_accumulator -= 1.0;
        let r_angle = rng.next_f64();
        let r_speed = rng.next_f64();
        let angle = -90.0 + (r_angle * 2.0 - 1.0) * (emitter.spread * 0.5);
        let speed = emitter.speed * (0.5 + 0.5 * r_speed);
        let (sin, cos) = sin_cos_deg(angle);
        let vel = [cos * speed, sin * speed];
        particles.push(ParticleState {
            pos: emitter.pos,
            vel,
            age: 0,
        });
    }
}

fn bake_emitter(
    scene: &NormalizedScene,
    element: &ExpandedElement,
    emitter: &NormalizedParticleEmitter,
    substeps: usize,
    per_frame: &mut [BTreeMap<String, BakedElementState>],
) -> Result<(), CompileError> {
    let start_frame = element.range[0];
    let end_frame = element.range[1].min(scene.frames);
    let dt_frame = frame_duration_seconds(scene);
    let dt = dt_frame / substeps as f64;
    let bounds = [
        bounds_max(scene.width, emitter.dim[0]),
        bounds_max(scene.height, emitter.dim[1]),
    ];
    let mut rng = SplitMix64::new(emitter.seed);
    let mut spawn_accumulator = 0.0_f64;
    let mut particles: Vec<ParticleState> = Vec::new();

    // Warm up exactly as if the element's active range started `pre_roll`
    // frames earlier: the first simulated frame only spawns, later frames
    // integrate and age existing particles before spawning. Warm-up states are
    // never recorded into the returned per-frame maps.
    for pre_frame in 0..emitter.pre_roll {
        if pre_frame > 0 {
            advance_particles(&mut particles, emitter, substeps, dt, bounds);
        }
        spawn_particles(&mut particles, emitter, &mut rng, &mut spawn_accumulator);
    }

    for frame in start_frame..end_frame {
        let frame_index =
            usize::try_from(frame).map_err(|_| CompileError::FrameIndexOverflow { frame })?;

        if frame > start_frame || emitter.pre_roll > 0 {
            advance_particles(&mut particles, emitter, substeps, dt, bounds);
        }
        spawn_particles(&mut particles, emitter, &mut rng, &mut spawn_accumulator);

        let baked: Vec<BakedParticle> = particles
            .iter()
            .map(|particle| BakedParticle {
                pos: particle.pos,
                dim: emitter.dim,
                rgb: color_at_life(&emitter.fill_over_life, particle.age, emitter.lifetime),
            })
            .collect();
        per_frame[frame_index].insert(
            element.id.clone(),
            BakedElementState {
                position: None,
                particles: Some(baked),
            },
        );
    }
    Ok(())
}

fn color_at_life(stops: &[Rgb], age: u64, lifetime: u64) -> Rgb {
    if stops.len() == 1 {
        return stops[0];
    }
    let progress = if lifetime <= 1 {
        0.0
    } else {
        (age as f64 / (lifetime - 1) as f64).clamp(0.0, 1.0)
    };
    let scaled = progress * (stops.len() - 1) as f64;
    let index = (scaled.floor() as usize).min(stops.len() - 2);
    let frac = scaled - index as f64;
    let a = stops[index];
    let b = stops[index + 1];
    let mut out = [0_u8; 3];
    for channel in 0..3 {
        let value =
            f64::from(a.0[channel]) + (f64::from(b.0[channel]) - f64::from(a.0[channel])) * frac;
        out[channel] = (value.round() as i64).clamp(0, 255) as u8;
    }
    Rgb(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::SceneSpec;

    fn parse_scene(yaml: &str) -> Result<NormalizedScene, Box<dyn std::error::Error>> {
        Ok(serde_yaml_ng::from_str::<SceneSpec>(yaml)?.validate()?)
    }

    fn gravity_yaml() -> &'static str {
        "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 60
  background: \"#000000\"
elements:
  - id: ball
    range: [0, 60]
    pos: [10, 2]
    dim: [4, 4]
    fill: \"#ffffff\"
    simulation:
      type: gravity
      g: [0, 400]
      velocity: [50, 100]
      restitution: 0.8
      drag: 0.2
"
    }

    fn emitter_yaml(seed: u64) -> String {
        emitter_yaml_with_pre_roll(seed, None)
    }

    fn emitter_yaml_with_pre_roll(seed: u64, pre_roll: Option<u64>) -> String {
        let pre_roll = pre_roll
            .map(|frames| format!("      pre_roll: {frames}\n"))
            .unwrap_or_default();
        format!(
            "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 12
  background: \"#000000\"
elements:
  - id: sparks
    range: [0, 12]
    pos: [32, 40]
    dim: [2, 2]
    fill: \"#ffaa00\"
    simulation:
      type: particle_emitter
      seed: {seed}
{pre_roll}      spawn_rate: 2
      lifetime: 5
      pos: [32, 40]
      spread: 70
      speed: 120
      gravity: [0, 180]
      dim: [2, 2]
      fill_over_life: [\"#ffdd66\", \"#ff3355\"]
"
        )
    }

    fn bake(yaml: &str) -> Result<BakedSimulation, Box<dyn std::error::Error>> {
        let scene = parse_scene(yaml)?;
        let expanded = crate::expand::expand(&scene)?;
        Ok(bake_simulations(&scene, &expanded)?)
    }

    #[test]
    fn same_seed_produces_byte_identical_trajectories() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = emitter_yaml(42);
        let first = bake(&yaml)?;
        let second = bake(&yaml)?;
        assert_eq!(first, second, "same seed + YAML must be identical");
        // Frames must actually contain particles.
        let particles = first
            .state(0, "sparks")
            .and_then(|state| state.particles.as_ref())
            .ok_or("frame 0 should have particles")?;
        assert!(!particles.is_empty());
        Ok(())
    }

    #[test]
    fn different_seed_produces_different_trajectories() -> Result<(), Box<dyn std::error::Error>> {
        let first = bake(&emitter_yaml(7))?;
        let second = bake(&emitter_yaml(8))?;
        assert_ne!(first, second);
        let first_positions: Vec<[f64; 2]> = first
            .frames
            .iter()
            .flat_map(|frame| {
                frame
                    .get("sparks")
                    .and_then(|state| state.particles.as_ref())
                    .into_iter()
                    .flatten()
                    .map(|particle| particle.pos)
            })
            .collect();
        let second_positions: Vec<[f64; 2]> = second
            .frames
            .iter()
            .flat_map(|frame| {
                frame
                    .get("sparks")
                    .and_then(|state| state.particles.as_ref())
                    .into_iter()
                    .flatten()
                    .map(|particle| particle.pos)
            })
            .collect();
        assert_ne!(first_positions, second_positions);
        Ok(())
    }

    #[test]
    fn gravity_bounces_stay_within_canvas_bounds() -> Result<(), Box<dyn std::error::Error>> {
        let baked = bake(gravity_yaml())?;
        // canvas 64x64, dim 4x4 => max position 60.
        let mut max_y: f64 = 0.0;
        let mut saw_bounce_up = false;
        let mut previous_y: Option<f64> = None;
        for frame in 0..60 {
            let pos = baked
                .state(frame, "ball")
                .and_then(|state| state.position)
                .ok_or("missing gravity position")?;
            assert!(
                (0.0..=60.0).contains(&pos[0]),
                "frame {frame}: x {} out of bounds",
                pos[0]
            );
            assert!(
                (0.0..=60.0).contains(&pos[1]),
                "frame {frame}: y {} out of bounds",
                pos[1]
            );
            max_y = max_y.max(pos[1]);
            if let Some(prev) = previous_y {
                if prev > pos[1] && prev > 40.0 {
                    saw_bounce_up = true;
                }
            }
            previous_y = Some(pos[1]);
        }
        assert!(
            max_y >= 50.0,
            "expected element to travel deep toward the floor, max y = {max_y}"
        );
        assert!(
            saw_bounce_up,
            "expected bouncing to reverse vertical motion"
        );
        Ok(())
    }

    #[test]
    fn gravity_velocity_initial_conditions_at_frame_zero() -> Result<(), Box<dyn std::error::Error>>
    {
        let baked = bake(gravity_yaml())?;
        let first = baked
            .state(0, "ball")
            .and_then(|state| state.position)
            .ok_or("missing frame 0")?;
        assert!((first[0] - 10.0).abs() < 1e-9);
        assert!((first[1] - 2.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn substeps_derived_from_rational_fps() {
        assert_eq!(substeps_per_frame(Rational { num: 30, den: 1 }), 30);
        assert_eq!(substeps_per_frame(Rational { num: 24, den: 1 }), 24);
        assert_eq!(
            substeps_per_frame(Rational {
                num: 30000,
                den: 1001
            }),
            30
        );
        assert_eq!(substeps_per_frame(Rational { num: 1, den: 2 }), 1);
    }

    #[test]
    fn splitmix64_is_deterministic() {
        let mut a = SplitMix64::new(123);
        let mut b = SplitMix64::new(123);
        for _ in 0..16 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut c = SplitMix64::new(124);
        assert_ne!(a.next_u64(), c.next_u64());
    }

    #[test]
    fn gravity_rejects_invalid_parameters() -> Result<(), Box<dyn std::error::Error>> {
        let bad_restitution = gravity_yaml().replace("restitution: 0.8", "restitution: 1.5");
        assert!(parse_scene(&bad_restitution).is_err());

        let bad_drag = gravity_yaml().replace("drag: 0.2", "drag: -1");
        assert!(parse_scene(&bad_drag).is_err());
        Ok(())
    }

    #[test]
    fn emitter_rejects_zero_lifetime() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = emitter_yaml(1).replace("lifetime: 5", "lifetime: 0");
        assert!(parse_scene(&yaml).is_err());
        Ok(())
    }

    #[test]
    fn emitter_rejects_invalid_pre_roll() -> Result<(), Box<dyn std::error::Error>> {
        let negative = emitter_yaml_with_pre_roll(1, None)
            .replace("spawn_rate: 2", "pre_roll: -1\n      spawn_rate: 2");
        let negative_err = parse_scene(&negative).err().ok_or("negative pre_roll")?;
        assert!(
            negative_err.to_string().contains("pre_roll"),
            "unexpected error: {negative_err}"
        );

        let float = emitter_yaml_with_pre_roll(1, None)
            .replace("spawn_rate: 2", "pre_roll: 1.5\n      spawn_rate: 2");
        let float_err = parse_scene(&float).err().ok_or("fractional pre_roll")?;
        assert!(
            float_err.to_string().contains("pre_roll"),
            "unexpected error: {float_err}"
        );

        let string = emitter_yaml_with_pre_roll(1, None)
            .replace("spawn_rate: 2", "pre_roll: \"3\"\n      spawn_rate: 2");
        let string_err = parse_scene(&string).err().ok_or("string pre_roll")?;
        assert!(
            string_err.to_string().contains("pre_roll"),
            "unexpected error: {string_err}"
        );
        Ok(())
    }

    #[test]
    fn emitter_pre_roll_warms_up_frame_zero_and_matches_shifted_simulation()
    -> Result<(), Box<dyn std::error::Error>> {
        const PRE_ROLL: u64 = 3;
        let warmed = bake(&emitter_yaml_with_pre_roll(42, Some(PRE_ROLL)))?;
        let plain = bake(&emitter_yaml(42))?;

        let frame_zero = warmed
            .state(0, "sparks")
            .and_then(|state| state.particles.as_ref())
            .ok_or("pre_roll frame 0 should have particles")?;
        assert!(!frame_zero.is_empty(), "pre_roll must warm up frame 0");
        assert!(
            frame_zero
                .iter()
                .any(|particle| particle.pos != [32.0, 40.0]),
            "pre_roll particles should have moved and aged by frame 0"
        );
        let plain_zero = plain
            .state(0, "sparks")
            .and_then(|state| state.particles.as_ref())
            .ok_or("plain frame 0 should have particles")?;
        assert_ne!(
            frame_zero, plain_zero,
            "pre_roll frame 0 must differ from an un-warmed frame 0"
        );

        let warm_frames = usize::try_from(12 - PRE_ROLL)?;
        for frame in 0..warm_frames {
            let warmed_state = warmed
                .state(frame, "sparks")
                .and_then(|state| state.particles.as_ref())
                .ok_or("missing warmed state")?;
            let shifted_state = plain
                .state(frame + usize::try_from(PRE_ROLL)?, "sparks")
                .and_then(|state| state.particles.as_ref())
                .ok_or("missing shifted state")?;
            assert_eq!(
                warmed_state,
                shifted_state,
                "pre_roll frame {frame} must match plain frame {}",
                frame + usize::try_from(PRE_ROLL)?
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod move_effect_tests {
    use super::*;

    #[test]
    fn auto_shake_is_seed_reproducible_and_time_deterministic() {
        let effects_a = vec![MoveEffect::AutoShake {
            seed: 42,
            amp: [10.0, 6.0],
            freq_hz: 4.0,
        }];
        let effects_b = vec![MoveEffect::AutoShake {
            seed: 43,
            amp: [10.0, 6.0],
            freq_hz: 4.0,
        }];
        let fps = Rational { num: 30, den: 1 };
        let mut p1 = [0.0, 0.0];
        let mut r1 = 0.0;
        let mut s1 = [1.0, 1.0];
        apply_move_effects(&effects_a, fps, 7.0, &mut p1, &mut r1, &mut s1);
        let mut p2 = [0.0, 0.0];
        let mut r2 = 0.0;
        let mut s2 = [1.0, 1.0];
        apply_move_effects(&effects_a, fps, 7.0, &mut p2, &mut r2, &mut s2);
        assert_eq!(p1[0].to_bits(), p2[0].to_bits());
        assert_eq!(p1[1].to_bits(), p2[1].to_bits());
        let mut p3 = [0.0, 0.0];
        apply_move_effects(&effects_b, fps, 7.0, &mut p3, &mut r1, &mut s1);
        assert_ne!(p1[0].to_bits(), p3[0].to_bits());
    }
}
