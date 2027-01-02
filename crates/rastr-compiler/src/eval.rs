//! Pass 2: deterministic per-frame motion, transform, and hierarchy evaluation.
//!
//! Evaluates each [`ExpandedElement`] active at integer frame index `t`
//! (`start <= t < end`) into concrete transform/dimension values. Progress is
//! normalized so `t == start` maps to the start value and `t == end - 1` maps
//! to the end value. Keyframe tracks are sampled at absolute frame positions
//! and support fractional times for motion blur. Parent transforms are
//! resolved topologically into world-space 3x3 affine matrices.

use crate::expand::ExpandedElement;
use crate::keyframes::Curve;
use crate::sim::BakedSimulation;
use crate::spec::{AnimScalar, AnimVec2, CompileError, Ease, PhysicsSpec};
use crate::transform::{Affine2D, SceneNode, Transform2D, resolve_world_matrices};
use rastr_ir::Rgb;
use std::collections::BTreeMap;

/// Result of evaluating one element at a single instant (axis-aligned legacy
/// view plus local transform channels).
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluatedRect {
    /// Expanded element identifier.
    pub id: String,
    /// Optional parent element id.
    pub parent: Option<String>,
    /// Left edge x coordinate in pixels (may be fractional).
    pub x: f64,
    /// Top edge y coordinate in pixels (may be fractional).
    pub y: f64,
    /// Rectangle width in pixels (may be fractional).
    pub w: f64,
    /// Rectangle height in pixels (may be fractional).
    pub h: f64,
    /// Fill color.
    pub rgb: Rgb,
    /// Local transform channels evaluated at this instant.
    pub transform: Transform2D,
}

/// Fully resolved per-frame element state including world matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedElement {
    /// Expanded element identifier.
    pub id: String,
    /// Optional parent element id.
    pub parent: Option<String>,
    /// Active frame range `[start, end)`.
    pub range: [u64; 2],
    /// Whether the element is active at the evaluated time.
    pub active: bool,
    /// Local transform channels.
    pub local: Transform2D,
    /// World-space 3x3 affine matrix (parent chain applied).
    pub world: Affine2D,
    /// Evaluated dimension `[w, h]`.
    pub dim: [f64; 2],
    /// Fill color.
    pub rgb: Rgb,
}

/// Resolved per-frame element state with baked simulation output applied.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulatedElement {
    /// Resolved element state (transform, world matrix, dimension, color).
    pub element: ResolvedElement,
    /// Baked particle cloud for emitter elements active at this frame.
    pub particles: Option<Vec<crate::sim::BakedParticle>>,
}

impl Ease {
    /// Applies the v0.1 easing curve to normalized progress `u`.
    pub fn apply(self, u: f64) -> f64 {
        match self {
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
            Self::Step => {
                if u < 1.0 {
                    0.0
                } else {
                    1.0
                }
            }
        }
    }
}

fn ease_to_curve(ease: Ease) -> Curve {
    match ease {
        Ease::Linear => Curve::Linear,
        Ease::EaseIn => Curve::EaseIn,
        Ease::EaseOut => Curve::EaseOut,
        Ease::EaseInOut => Curve::EaseInOut,
        Ease::Step => Curve::Hold,
    }
}

/// Evaluates every element active at integer frame index `t`.
///
/// Elements with `t < start` or `t >= end` are excluded. The returned vector
/// preserves expanded element order (painter's order, bottom to top). This is
/// the v0.1 compatibility view; use [`evaluate_scene_hierarchy`] for full
/// transform and parent resolution.
pub fn evaluate_frame(
    elements: &[ExpandedElement],
    t: u64,
) -> Result<Vec<EvaluatedRect>, CompileError> {
    evaluate_frame_time(elements, t as f64)
}

/// Evaluates every element active at fractional frame time `time`.
pub fn evaluate_frame_time(
    elements: &[ExpandedElement],
    time: f64,
) -> Result<Vec<EvaluatedRect>, CompileError> {
    let mut out = Vec::new();
    for element in elements {
        if !is_active(element.range, time) {
            continue;
        }
        let sampled = sample_element_channels(element, time)?;
        out.push(EvaluatedRect {
            id: element.id.clone(),
            parent: element.parent.clone(),
            x: sampled.transform.position[0],
            y: sampled.transform.position[1],
            w: sampled.dim[0],
            h: sampled.dim[1],
            rgb: element.rgb,
            transform: sampled.transform,
        });
    }
    Ok(out)
}

/// Evaluates all elements (including inactive ones, which may still parent
/// active children), resolves world matrices in topological order, and checks
/// per-frame invariants (finite values, non-negative dimensions, opacity in
/// `[0, 1]`).
pub fn evaluate_scene_hierarchy(
    elements: &[ExpandedElement],
    time: f64,
) -> Result<Vec<ResolvedElement>, CompileError> {
    evaluate_scene_hierarchy_with_overrides(elements, time, &BTreeMap::new())
}

/// Like [`evaluate_scene_hierarchy`] but replaces local positions for the
/// supplied element ids (used for baked gravity trajectories).
pub fn evaluate_scene_hierarchy_with_overrides(
    elements: &[ExpandedElement],
    time: f64,
    position_overrides: &BTreeMap<String, [f64; 2]>,
) -> Result<Vec<ResolvedElement>, CompileError> {
    let mut sampled: Vec<([f64; 2], Transform2D)> = Vec::with_capacity(elements.len());
    for element in elements {
        let mut sampled_element = sample_element_channels(element, time)?;
        if let Some(position) = position_overrides.get(&element.id) {
            sampled_element.transform.position = *position;
        }
        validate_sampled(
            element,
            time,
            sampled_element.dim,
            sampled_element.transform.opacity,
        )?;
        sampled.push((sampled_element.dim, sampled_element.transform));
    }

    let nodes: Vec<SceneNode> = elements
        .iter()
        .zip(sampled.iter())
        .map(|(element, (_, transform))| SceneNode {
            id: element.id.clone(),
            parent: element.parent.clone(),
            transform: *transform,
        })
        .collect();
    let mut world_map = resolve_world_matrices(&nodes)?;
    if let Some(missing) = elements
        .iter()
        .find(|element| !world_map.contains_key(&element.id))
    {
        return Err(CompileError::WorldMatrixMissing {
            id: missing.id.clone(),
        });
    }
    let mut resolved = Vec::with_capacity(elements.len());
    for (element, (dim, transform)) in elements.iter().zip(sampled) {
        let world =
            world_map
                .remove(&element.id)
                .ok_or_else(|| CompileError::WorldMatrixMissing {
                    id: element.id.clone(),
                })?;
        resolved.push(ResolvedElement {
            id: element.id.clone(),
            parent: element.parent.clone(),
            range: element.range,
            active: is_active(element.range, time),
            local: transform,
            world,
            dim,
            rgb: element.rgb,
        });
    }
    Ok(resolved)
}

/// Evaluates all elements at `time`, applies baked simulation state (gravity
/// position overrides and particle clouds), and resolves world matrices in
/// topological order.
pub fn evaluate_scene_simulated(
    elements: &[ExpandedElement],
    time: f64,
    simulation: &BakedSimulation,
) -> Result<Vec<SimulatedElement>, CompileError> {
    let frame = time.floor().max(0.0) as usize;
    let overrides = simulation.position_overrides(frame);
    let mut particle_map: BTreeMap<String, Vec<crate::sim::BakedParticle>> = BTreeMap::new();
    for element in elements {
        if let Some(state) = simulation.state(frame, &element.id) {
            if let Some(particles) = &state.particles {
                particle_map.insert(element.id.clone(), particles.clone());
            }
        }
    }
    let resolved = evaluate_scene_hierarchy_with_overrides(elements, time, &overrides)?;
    let mut out = Vec::with_capacity(resolved.len());
    for element in resolved {
        let particles = particle_map.get(&element.id).cloned();
        out.push(SimulatedElement { element, particles });
    }
    Ok(out)
}

/// Evaluates a single element's local transform and dimension at `time`
/// without hierarchy resolution.
pub fn evaluate_element_local(
    element: &ExpandedElement,
    time: f64,
) -> Result<([f64; 2], Transform2D), CompileError> {
    let sampled = sample_element_channels(element, time)?;
    validate_sampled(element, time, sampled.dim, sampled.transform.opacity)?;
    Ok((sampled.dim, sampled.transform))
}

struct SampledChannels {
    dim: [f64; 2],
    transform: Transform2D,
}

fn sample_element_channels(
    element: &ExpandedElement,
    time: f64,
) -> Result<SampledChannels, CompileError> {
    let local_time = element.time_remap.local_time_f64(time);
    let range = element.local_range;
    let fps = element.fps;
    let map_err = |field: &str, message: String| CompileError::InvalidExpression {
        id: element.id.clone(),
        field: field.to_string(),
        message,
    };
    let mut position = sample_vec2_time(&element.pos, local_time, range);
    let dim = sample_vec2_time(&element.dim, local_time, range);
    let anchor = sample_vec2_time(&element.anchor, local_time, range);
    let mut scale = sample_vec2_time(&element.scale, local_time, range);
    let mut rotation = sample_scalar_time(&element.rotation, local_time, range, fps)
        .map_err(|m| map_err("rotation", m))?;
    let skew = sample_scalar_time(&element.skew, local_time, range, fps)
        .map_err(|m| map_err("skew", m))?;
    let opacity = sample_scalar_time(&element.opacity, local_time, range, fps)
        .map_err(|m| map_err("opacity", m))?;
    crate::sim::apply_move_effects(
        &element.move_effects,
        element.fps,
        local_time,
        &mut position,
        &mut rotation,
        &mut scale,
    );
    Ok(SampledChannels {
        dim,
        transform: Transform2D {
            position,
            anchor,
            scale,
            rotation,
            skew,
            opacity,
        },
    })
}

fn validate_sampled(
    element: &ExpandedElement,
    time: f64,
    dim: [f64; 2],
    opacity: f64,
) -> Result<(), CompileError> {
    for (index, component) in dim.iter().enumerate() {
        if !component.is_finite() {
            return Err(CompileError::NonFiniteNumber {
                id: element.id.clone(),
                field: format!("dim.at({time})[{index}]"),
                value: *component,
            });
        }
        if *component < 0.0 {
            return Err(CompileError::NegativeDimension {
                id: element.id.clone(),
                field: format!("dim.at({time})[{index}]"),
                value: *component,
            });
        }
    }
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(CompileError::InvalidOpacity {
            id: element.id.clone(),
            field: format!("opacity.at({time})"),
            value: opacity,
        });
    }
    Ok(())
}

/// Returns true when fractional frame `time` is within `[start, end)`.
pub fn is_active(range: [u64; 2], time: f64) -> bool {
    time >= range[0] as f64 && time < range[1] as f64
}

/// Normalized tween progress for integer frame `t` within `[start, end)`.
pub fn normalized_progress(t: u64, start: u64, end: u64) -> f64 {
    normalized_progress_time(t as f64, start, end)
}

/// Normalized tween progress for fractional `time` within `[start, end)`.
pub fn normalized_progress_time(time: f64, start: u64, end: u64) -> f64 {
    if end.saturating_sub(start) <= 1 {
        0.0
    } else {
        let span = (end - 1 - start) as f64;
        ((time - start as f64) / span).clamp(0.0, 1.0)
    }
}

pub(crate) fn sample_vec2_time(anim: &AnimVec2, time: f64, range: [u64; 2]) -> [f64; 2] {
    let u = normalized_progress_time(time, range[0], range[1]);
    let dt = time - range[0] as f64;
    match anim {
        AnimVec2::Static(value) => *value,
        AnimVec2::Tween {
            from,
            to,
            ease,
            physics,
        } => {
            let e = ease_to_curve(*ease).apply(u);
            let mut x = lerp(from[0], to[0], e);
            let mut y = lerp(from[1], to[1], e);
            if let Some(physics) = physics {
                apply_physics(physics, dt, &mut x, &mut y);
            }
            [x, y]
        }
        AnimVec2::CurveTween {
            from,
            to,
            curve,
            physics,
        } => {
            let e = curve.apply(u);
            let mut x = lerp(from[0], to[0], e);
            let mut y = lerp(from[1], to[1], e);
            if let Some(physics) = physics {
                apply_physics(physics, dt, &mut x, &mut y);
            }
            [x, y]
        }
        AnimVec2::Track(track) => track.sample_f64(time),
    }
}

fn sample_scalar_time(
    anim: &AnimScalar,
    time: f64,
    range: [u64; 2],
    fps: rastr_ir::Rational,
) -> Result<f64, String> {
    let u = normalized_progress_time(time, range[0], range[1]);
    match anim {
        AnimScalar::Static(value) => Ok(*value),
        AnimScalar::Tween { from, to, curve } => {
            let e = curve.apply(u);
            Ok(lerp(*from, *to, e))
        }
        AnimScalar::Track(track) => Ok(track.sample_f64(time)),
        AnimScalar::Expr { source, program } => {
            let fps_value = f64::from(fps.num) / f64::from(fps.den.max(1));
            program
                .eval(time, fps_value)
                .map_err(|message| format!("`{source}`: {message}"))
        }
    }
}

/// Samples a scalar animation channel at `time` for `fps`, evaluating
/// deterministic expressions when present.
pub(crate) fn sample_anim_scalar(
    anim: &AnimScalar,
    time: f64,
    range: [u64; 2],
    fps: rastr_ir::Rational,
) -> Result<f64, String> {
    sample_scalar_time(anim, time, range, fps)
}

fn lerp(from: f64, to: f64, e: f64) -> f64 {
    from + (to - from) * e
}

/// Deterministic physics offset: `gravity` adds `0.5 * g * dt^2` to `y`;
/// `velocity` adds `v * dt` to `x` and `y`.
fn apply_physics(physics: &PhysicsSpec, dt: f64, x: &mut f64, y: &mut f64) {
    if let Some(gravity) = physics.gravity {
        *y += 0.5 * gravity * dt * dt;
    }
    if let Some(velocity) = physics.velocity {
        *x += velocity[0] * dt;
        *y += velocity[1] * dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{NormalizedScene, SceneSpec};

    fn expand_yaml(yaml: &str) -> Result<Vec<ExpandedElement>, Box<dyn std::error::Error>> {
        let scene: NormalizedScene = serde_yaml_ng::from_str::<SceneSpec>(yaml)?.validate()?;
        Ok(crate::expand::expand(&scene)?)
    }

    fn tween_yaml(ease: &str, range: &str) -> String {
        format!(
            "\
canvas:
  width: 200
  height: 200
  fps: 30/1
  frames: 40
  background: \"#000000\"
elements:
  - id: box
    range: {range}
    pos:
      from: [0, 10]
      to: [100, 110]
      ease: {ease}
    dim:
      from: [10, 20]
      to: [30, 60]
      ease: linear
    fill: \"#112233\"
"
        )
    }

    fn ease_by_name(ease: &str) -> Ease {
        match ease {
            "linear" => Ease::Linear,
            "ease_in" => Ease::EaseIn,
            "ease_out" => Ease::EaseOut,
            "ease_in_out" => Ease::EaseInOut,
            "step" => Ease::Step,
            other => panic!("unknown ease {other}"),
        }
    }

    #[test]
    fn ease_formulas_match_spec_exactly() {
        let cases = [
            (Ease::Linear, 0.0, 0.0),
            (Ease::Linear, 0.5, 0.5),
            (Ease::Linear, 1.0, 1.0),
            (Ease::EaseIn, 0.5, 0.25),
            (Ease::EaseIn, 1.0, 1.0),
            (Ease::EaseOut, 0.5, 0.75),
            (Ease::EaseOut, 1.0, 1.0),
            (Ease::EaseInOut, 0.0, 0.0),
            (Ease::EaseInOut, 0.25, 4.0 * 0.25_f64.powi(3)),
            (Ease::EaseInOut, 0.5, 0.5),
            (
                Ease::EaseInOut,
                0.75,
                1.0 - (-2.0 * 0.75_f64 + 2.0).powi(3) / 2.0,
            ),
            (Ease::EaseInOut, 1.0, 1.0),
            (Ease::Step, 0.0, 0.0),
            (Ease::Step, 0.5, 0.0),
            (Ease::Step, 0.999, 0.0),
            (Ease::Step, 1.0, 1.0),
        ];
        for (ease, u, expected) in cases {
            let actual = ease.apply(u);
            assert!(
                (actual - expected).abs() < 1e-12,
                "{ease:?}.apply({u}) = {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn boundary_values_hit_from_and_to_for_every_ease() -> Result<(), Box<dyn std::error::Error>> {
        for (name, _) in [
            ("linear", Ease::Linear),
            ("ease_in", Ease::EaseIn),
            ("ease_out", Ease::EaseOut),
            ("ease_in_out", Ease::EaseInOut),
            ("step", Ease::Step),
        ] {
            let elements = expand_yaml(&tween_yaml(name, "[10, 15]"))?;

            let at_start = evaluate_frame(&elements, 10)?;
            assert_eq!(at_start.len(), 1);
            assert_eq!(at_start[0].id, "box");
            assert_eq!((at_start[0].x, at_start[0].y), (0.0, 10.0));
            assert_eq!((at_start[0].w, at_start[0].h), (10.0, 20.0));
            assert_eq!(at_start[0].rgb, Rgb([0x11, 0x22, 0x33]));

            let at_end = evaluate_frame(&elements, 14)?;
            assert_eq!(at_end.len(), 1);
            assert_eq!((at_end[0].x, at_end[0].y), (100.0, 110.0));
            assert_eq!((at_end[0].w, at_end[0].h), (30.0, 60.0));

            let mid = evaluate_frame(&elements, 12)?;
            assert_eq!(mid.len(), 1);
            let expected_e = ease_by_name(name).apply(0.5);
            let expected_x = 0.0 + (100.0 - 0.0) * expected_e;
            let expected_y = 10.0 + (110.0 - 10.0) * expected_e;
            assert!(
                (mid[0].x - expected_x).abs() < 1e-12,
                "{name}: x {} != {expected_x}",
                mid[0].x
            );
            assert!(
                (mid[0].y - expected_y).abs() < 1e-12,
                "{name}: y {} != {expected_y}",
                mid[0].y
            );
        }
        Ok(())
    }

    #[test]
    fn inactive_frames_are_excluded() -> Result<(), Box<dyn std::error::Error>> {
        let elements = expand_yaml(&tween_yaml("linear", "[10, 15]"))?;
        for t in [0, 9, 15, 16, 39] {
            assert!(
                evaluate_frame(&elements, t)?.is_empty(),
                "frame {t} must be inactive for range [10, 15)"
            );
        }
        for t in 10..15 {
            assert_eq!(evaluate_frame(&elements, t)?.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn single_frame_range_uses_zero_progress() -> Result<(), Box<dyn std::error::Error>> {
        let elements = expand_yaml(&tween_yaml("linear", "[3, 4]"))?;
        let rects = evaluate_frame(&elements, 3)?;
        assert_eq!(rects.len(), 1);
        assert_eq!((rects[0].x, rects[0].y), (0.0, 10.0));
        assert!(evaluate_frame(&elements, 4)?.is_empty());
        Ok(())
    }

    #[test]
    fn static_elements_return_constant_values() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 32
  height: 32
  fps: 24/1
  frames: 5
  background: \"#000000\"
elements:
  - id: fixed
    range: [1, 4]
    pos: [5.5, 6.25]
    dim: [7.0, 8.0]
    fill: \"#ffffff\"
";
        let elements = expand_yaml(yaml)?;
        for t in [1, 2, 3] {
            let rects = evaluate_frame(&elements, t)?;
            assert_eq!(rects.len(), 1);
            assert_eq!((rects[0].x, rects[0].y), (5.5, 6.25));
            assert_eq!((rects[0].w, rects[0].h), (7.0, 8.0));
        }
        Ok(())
    }

    #[test]
    fn gravity_adds_deterministic_vertical_offset() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 64
  height: 200
  fps: 30/1
  frames: 10
  background: \"#000000\"
elements:
  - id: falling
    range: [0, 5]
    pos:
      from: [10, 20]
      to: [10, 20]
      ease: linear
      physics:
        gravity: 2
    dim: [4, 4]
    fill: \"#ffffff\"
";
        let elements = expand_yaml(yaml)?;
        for t in 0..5_u64 {
            let rects = evaluate_frame(&elements, t)?;
            assert_eq!(rects.len(), 1);
            assert_eq!(rects[0].x, 10.0);
            let expected_y = 20.0 + (t as f64).powi(2);
            assert!((rects[0].y - expected_y).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn velocity_adds_deterministic_linear_offset() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 10
  background: \"#000000\"
elements:
  - id: drifting
    range: [2, 6]
    pos:
      from: [0, 0]
      to: [0, 0]
      ease: linear
      physics:
        velocity: [3, -2]
    dim: [2, 2]
    fill: \"#ffffff\"
";
        let elements = expand_yaml(yaml)?;
        for t in 2..6_u64 {
            let rects = evaluate_frame(&elements, t)?;
            assert_eq!(rects.len(), 1);
            let dt = (t - 2) as f64;
            assert!((rects[0].x - 3.0 * dt).abs() < 1e-12);
            assert!((rects[0].y - (-2.0 * dt)).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn evaluation_preserves_element_order() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 3
  background: \"#000000\"
elements:
  - id: first
    range: [0, 3]
    pos: [0, 0]
    dim: [1, 1]
    fill: \"#010101\"
  - id: second
    range: [0, 3]
    pos: [0, 0]
    dim: [1, 1]
    fill: \"#020202\"
  - id: third
    range: [0, 3]
    pos: [0, 0]
    dim: [1, 1]
    fill: \"#030303\"
";
        let elements = expand_yaml(yaml)?;
        let ids: Vec<String> = evaluate_frame(&elements, 1)?
            .into_iter()
            .map(|rect| rect.id)
            .collect();
        assert_eq!(ids, vec!["first", "second", "third"]);
        Ok(())
    }

    #[test]
    fn keyframe_tracks_and_parent_hierarchy_resolve_at_time()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 200
  height: 200
  fps: 30/1
  frames: 21
  background: \"#000000\"
elements:
  - id: parent
    range: [0, 21]
    pos: [10, 0]
    rotation: 90
    dim: [10, 10]
    fill: \"#ffffff\"
  - id: child
    parent: parent
    range: [0, 21]
    pos:
      keyframes:
        - frame: 0
          value: [0, 0]
          ease_out: linear
        - frame: 20
          value: [10, 0]
          ease_out: linear
    dim: [2, 2]
    fill: \"#ff0000\"
";
        let elements = expand_yaml(yaml)?;
        let resolved = evaluate_scene_hierarchy(&elements, 10.0)?;
        let parent = &resolved[0];
        let child = &resolved[1];
        assert_eq!(child.local.position, [5.0, 0.0]);
        // Parent translates (10,0) and rotates 90 deg: child origin (5,0)
        // maps to (10, 5).
        let world = child.world.apply_point([0.0, 0.0]);
        assert!((world[0] - 10.0).abs() < 1e-9, "{world:?}");
        assert!((world[1] - 5.0).abs() < 1e-9, "{world:?}");
        assert!(parent.active && child.active);
        Ok(())
    }
}
