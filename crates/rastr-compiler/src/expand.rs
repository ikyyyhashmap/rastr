//! Pass 1: procedural `repeat` expansion and composition flattening entry.
//!
//! [`expand`] first lowers reusable compositions (`use_comp`) into flat
//! concrete elements via [`crate::precomp::flatten_compositions`], then expands
//! procedural `repeat` declarations. Declaration order is preserved
//! (painter's order, bottom to top); repeated elements emit copies in ascending
//! index order (`<id>_0`, `<id>_1`, ...).

use crate::composite::{MaskSpec, SamplingMode, ShapeSpec};
use crate::effects::{BlendMode, EffectSpec};
use crate::sim::NormalizedSimulation;
use crate::spec::{
    AnimScalar, AnimVec2, CompileError, NormalizedElement, NormalizedScene, TimeRemap,
};
use rastr_ir::Rgb;

/// A fully expanded concrete element, ready for per-frame evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpandedElement {
    /// Concrete expanded identifier (`<id>` or `<id>_<i>` and comp prefixes).
    pub id: String,
    /// Optional parent element id.
    pub parent: Option<String>,
    /// Active outer frame range `[start, end)`.
    pub range: [u64; 2],
    /// Native/local active range used for tween progress.
    pub local_range: [u64; 2],
    /// Time remap from outer global frames to this element's local timeline.
    pub time_remap: TimeRemap,
    /// Position animation after any repeat/override transformation.
    pub pos: AnimVec2,
    /// Dimension animation.
    pub dim: AnimVec2,
    /// Anchor channel.
    pub anchor: AnimVec2,
    /// Scale channel.
    pub scale: AnimVec2,
    /// Rotation channel (degrees).
    pub rotation: AnimScalar,
    /// Skew channel (degrees).
    pub skew: AnimScalar,
    /// Opacity channel.
    pub opacity: AnimScalar,
    /// Fill color.
    pub rgb: Rgb,
    /// Scene FPS used by procedural move effects.
    pub fps: rastr_ir::Rational,
    /// Validated procedural move effects.
    pub move_effects: Vec<crate::sim::MoveEffect>,
    /// Optional validated simulation behavior.
    pub simulation: Option<NormalizedSimulation>,
    /// Validated 3D transform channels (identity for 2D elements).
    pub transform3d: crate::scene3d::NormalizedTransform3d,
    /// True when this element participates in the unified 3D world.
    pub is_3d: bool,
    /// 3D depth animation channel.
    pub z: AnimScalar,
    /// 3D X rotation channel.
    pub rotate_x: AnimScalar,
    /// 3D Y rotation channel.
    pub rotate_y: AnimScalar,
    /// 3D Z rotation channel.
    pub rotate_z: AnimScalar,
    /// Whether this quad depth-tests against the shared 3D Z-buffer.
    pub depth_test: bool,
    /// Vector shape primitive.
    pub shape: ShapeSpec,
    /// Blend mode.
    pub blend: BlendMode,
    /// Optional mask / track matte.
    pub mask: Option<MaskSpec>,
    /// True when this layer only feeds masks and is not directly visible.
    pub matte_only: bool,
    /// Per-element effect stack.
    pub effects: Vec<EffectSpec>,
    /// Rasterizer sampling mode.
    pub sampling: SamplingMode,
}

/// Expands a scene into concrete elements: pre-comps are flattened first, then
/// procedural repeats are expanded.
pub fn expand(scene: &NormalizedScene) -> Result<Vec<ExpandedElement>, CompileError> {
    crate::precomp::flatten_compositions(scene)
}

/// Expands one drawable normalized element's `repeat` declaration into concrete
/// copies in its native (local) frame timeline.
pub(crate) fn expand_single_drawable(
    element: &NormalizedElement,
    frames: u64,
    fps: rastr_ir::Rational,
) -> Result<Vec<ExpandedElement>, CompileError> {
    let mut expanded = Vec::new();
    match &element.repeat {
        None => {
            expanded.push(make_expanded(
                element,
                element.id.clone(),
                element.range,
                element.local_range,
                element.pos.clone(),
                fps,
            ));
        }
        Some(repeat) => {
            for index in 0..repeat.count {
                let expanded_id = format!("{}_{index}", element.id);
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
                let local_start = element.local_range[0].saturating_add(shift);
                let local_end = element.local_range[1].saturating_add(shift);
                let offset = repeat.offset(index)?;
                expanded.push(make_expanded(
                    element,
                    expanded_id,
                    [start, end],
                    [local_start, local_end],
                    element.pos.shifted(offset),
                    fps,
                ));
            }
        }
    }
    Ok(expanded)
}

fn make_expanded(
    element: &NormalizedElement,
    id: String,
    range: [u64; 2],
    local_range: [u64; 2],
    pos: AnimVec2,
    fps: rastr_ir::Rational,
) -> ExpandedElement {
    ExpandedElement {
        id,
        parent: element.parent.clone(),
        range,
        local_range,
        time_remap: element.time_remap,
        pos,
        dim: element.dim.clone(),
        anchor: element.anchor.clone(),
        scale: element.scale.clone(),
        rotation: element.rotation.clone(),
        skew: element.skew.clone(),
        opacity: element.opacity.clone(),
        rgb: element.rgb,
        fps,
        move_effects: element.move_effects.clone(),
        simulation: element.simulation.clone(),
        transform3d: element.transform3d.clone(),
        is_3d: element.is_3d,
        z: element.z.clone(),
        rotate_x: element.rotate_x.clone(),
        rotate_y: element.rotate_y.clone(),
        rotate_z: element.rotate_z.clone(),
        depth_test: element.depth_test,
        shape: element.shape.clone(),
        blend: element.blend,
        mask: element.mask.clone(),
        matte_only: element.matte_only,
        effects: element.effects.clone(),
        sampling: element.sampling,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{Ease, SceneSpec};
    use rastr_ir::Rational;

    fn parse_scene(yaml: &str) -> Result<NormalizedScene, Box<dyn std::error::Error>> {
        Ok(serde_yaml_ng::from_str::<SceneSpec>(yaml)?.validate()?)
    }

    #[test]
    fn repeat_expands_to_ordered_shifted_elements() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 100
  height: 100
  fps: 30/1
  frames: 40
  background: \"#000000\"
elements:
  - id: box
    range: [2, 10]
    pos:
      from: [1, 20]
      to: [11, 20]
      ease: linear
    dim: [4, 4]
    fill: \"#ff0000\"
    repeat:
      count: 4
      step_pos: [5, 2]
      step_delay: 3
";
        let scene = parse_scene(yaml)?;
        assert_eq!(scene.fps, Rational { num: 30, den: 1 });
        let expanded = expand(&scene)?;
        assert_eq!(expanded.len(), 4);
        let ids: Vec<&str> = expanded.iter().map(|item| item.id.as_str()).collect();
        assert_eq!(ids, vec!["box_0", "box_1", "box_2", "box_3"]);

        for (index, item) in expanded.iter().enumerate() {
            assert_eq!(item.rgb, Rgb([255, 0, 0]));
            let shift = (index as u64) * 3;
            assert_eq!(item.range, [2 + shift, 10 + shift]);
            let dx = (index as f64) * 5.0;
            let dy = (index as f64) * 2.0;
            match &item.pos {
                AnimVec2::Tween { from, to, ease, .. } => {
                    assert_eq!(*ease, Ease::Linear);
                    assert_eq!(*from, [1.0 + dx, 20.0 + dy]);
                    assert_eq!(*to, [11.0 + dx, 20.0 + dy]);
                }
                other => return Err(format!("expected tween, got {other:?}").into()),
            }
            assert_eq!(item.dim, AnimVec2::Static([4.0, 4.0]));
        }
        Ok(())
    }

    #[test]
    fn repeat_preserves_declaration_order() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 24/1
  frames: 20
  background: \"#000000\"
elements:
  - id: first
    range: [0, 5]
    pos: [0, 0]
    dim: [1, 1]
    fill: \"#010101\"
  - id: multi
    range: [0, 5]
    pos: [0, 0]
    dim: [2, 2]
    fill: \"#020202\"
    repeat:
      count: 2
      step_pos: [1, 0]
      step_delay: 1
  - id: last
    range: [0, 5]
    pos: [0, 0]
    dim: [3, 3]
    fill: \"#030303\"
";
        let scene = parse_scene(yaml)?;
        let expanded = expand(&scene)?;
        let ids: Vec<&str> = expanded.iter().map(|item| item.id.as_str()).collect();
        assert_eq!(ids, vec!["first", "multi_0", "multi_1", "last"]);
        Ok(())
    }

    #[test]
    fn repeat_static_pos_is_shifted() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 24/1
  frames: 10
  background: \"#000000\"
elements:
  - id: dot
    range: [0, 4]
    pos: [10, 10]
    dim: [1, 1]
    fill: \"#ffffff\"
    repeat:
      count: 3
      step_pos: [2.5, -1.5]
      step_delay: 1
";
        let scene = parse_scene(yaml)?;
        let expanded = expand(&scene)?;
        assert_eq!(expanded[0].pos, AnimVec2::Static([10.0, 10.0]));
        assert_eq!(expanded[1].pos, AnimVec2::Static([12.5, 8.5]));
        assert_eq!(expanded[2].pos, AnimVec2::Static([15.0, 7.0]));
        assert_eq!(expanded[2].range, [2, 6]);
        Ok(())
    }

    #[test]
    fn repeat_radial_and_grid_modes_place_copies_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 120
  height: 120
  fps: 30/1
  frames: 2
  background: \"#000000\"
elements:
  - id: ring
    range: [0, 2]
    pos: [60, 60]
    dim: [4, 4]
    fill: \"#ffffff\"
    repeat:
      count: 4
      mode:
        radial: {radius: 20, start_deg: 0, sweep_deg: 360}
  - id: tiles
    range: [0, 2]
    pos: [10, 10]
    dim: [2, 2]
    fill: \"#ff0000\"
    repeat:
      count: 6
      mode:
        grid: {cols: 3, spacing: [10, 8]}
";
        let scene = crate::lower::compile_scene(yaml)?;
        let elements = expand(&scene)?;
        let ring: Vec<[f64; 2]> = elements
            .iter()
            .filter(|e| e.id.starts_with("ring_"))
            .map(|e| {
                if let AnimVec2::Static(pos) = &e.pos {
                    *pos
                } else {
                    [f64::NAN, f64::NAN]
                }
            })
            .collect();
        assert_eq!(ring.len(), 4);
        // Angles 0, 90, 180, 270 degrees around (60, 60) with radius 20.
        let expected_ring = [[80.0, 60.0], [60.0, 80.0], [40.0, 60.0], [60.0, 40.0]];
        for (actual, want) in ring.iter().zip(expected_ring) {
            assert!((actual[0] - want[0]).abs() < 1e-9, "got {actual:?}");
            assert!((actual[1] - want[1]).abs() < 1e-9, "got {actual:?}");
        }

        let tiles: Vec<[f64; 2]> = elements
            .iter()
            .filter(|e| e.id.starts_with("tiles_"))
            .map(|e| {
                if let AnimVec2::Static(pos) = &e.pos {
                    *pos
                } else {
                    [f64::NAN, f64::NAN]
                }
            })
            .collect();
        assert_eq!(tiles.len(), 6);
        // 3 columns spacing 10, 2 rows spacing 8 from origin (10, 10).
        let expected = [
            [10.0, 10.0],
            [20.0, 10.0],
            [30.0, 10.0],
            [10.0, 18.0],
            [20.0, 18.0],
            [30.0, 18.0],
        ];
        for (actual, want) in tiles.iter().zip(expected) {
            assert!((actual[0] - want[0]).abs() < 1e-9);
            assert!((actual[1] - want[1]).abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn echo_move_effect_produces_trailing_ghosts_with_decay()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 80
  height: 20
  fps: 30/1
  frames: 8
  background: \"#000000\"
elements:
  - id: comet
    range: [0, 8]
    pos:
      from: [0, 5]
      to: [70, 5]
      ease: linear
    dim: [10, 10]
    fill: \"#ffffff\"
    move_effects:
      - echo: {copies: 2, frame_step: 1, opacity_decay: 0.5}
";
        let frames = crate::lower::compile_yaml(yaml)?;
        let pixels = rastr_backend::execute_frame(&frames[4])?;
        let mut lit: Vec<(usize, [u8; 3])> = Vec::new();
        for x in 0..80_usize {
            let idx = (5 * 80 + x) * 3;
            let rgb = [pixels[idx], pixels[idx + 1], pixels[idx + 2]];
            if rgb != [0, 0, 0] {
                lit.push((x, rgb));
            }
        }
        assert!(
            lit.len() >= 24,
            "expected live + 2 ghost spans, got {}",
            lit.len()
        );
        let max_brightness = lit.iter().map(|(_, rgb)| rgb[0]).max().unwrap_or(0);
        assert!(max_brightness >= 250);
        // Ghost pixels must be dimmer than the live element.
        let unique_levels: std::collections::BTreeSet<u8> =
            lit.iter().map(|(_, rgb)| rgb[0]).collect();
        assert!(
            unique_levels.len() >= 3,
            "expected 3 opacity levels, got {unique_levels:?}"
        );
        Ok(())
    }
}
