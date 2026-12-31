//! Pass 1.5: reusable composition (pre-comp) flattening.
//!
//! Composition instances (`use_comp`) are lowered into the flat expanded
//! element list before simulation and compositing:
//! - ids are namespaced `<instance>__<inner>` (recursively),
//! - time remapping composes exactly in rational arithmetic:
//!   `local = offset + outer * speed`,
//! - `param_overrides` (global and per-inner-id) override channels such as
//!   `pos`, `dim`, `fill`, `blend`, `shape`, and `effects`,
//! - recursive composition references are rejected with the expansion stack
//!   trace.

use crate::composite::{MaskSpec, SamplingMode, ShapeSpec};
use crate::effects::{BlendMode, EffectSpec};
use crate::expand::{ExpandedElement, expand_single_drawable};
use crate::spec::{
    AnimScalar, AnimVec2, CompInstance, CompileError, NormalizedElement, NormalizedScene, TimeRemap,
};
use rastr_ir::Rgb;

/// Flattens all `use_comp` instances in `scene` (recursively), expands
/// procedural repeats, and returns concrete elements in declaration order.
pub fn flatten_compositions(scene: &NormalizedScene) -> Result<Vec<ExpandedElement>, CompileError> {
    let mut out = Vec::new();
    let mut stack: Vec<String> = Vec::new();
    flatten_scope(
        &scene.elements,
        scene,
        TimeRemap::identity(),
        "",
        None,
        [0, scene.frames],
        &mut stack,
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn flatten_scope(
    elements: &[NormalizedElement],
    scene: &NormalizedScene,
    outer_remap: TimeRemap,
    prefix: &str,
    inherited_parent: Option<&str>,
    active_window: [u64; 2],
    stack: &mut Vec<String>,
    out: &mut Vec<ExpandedElement>,
) -> Result<(), CompileError> {
    for source in elements {
        if let Some(instance) = &source.use_comp {
            let comp = scene.compositions.get(&instance.name).ok_or_else(|| {
                CompileError::UnknownComposition {
                    id: format!("{prefix}{}", source.id),
                    composition: instance.name.clone(),
                }
            })?;
            if stack.iter().any(|entry| entry == &instance.name) {
                let mut cycle = stack.clone();
                cycle.push(instance.name.clone());
                return Err(CompileError::CompositionCycle { stack: cycle });
            }
            // Simulations inside composition bodies are rejected explicitly.
            for inner in &comp.elements {
                if inner.simulation.is_some() {
                    return Err(CompileError::InvalidComposition {
                        name: instance.name.clone(),
                        message: format!(
                            "element `{}` inside composition `{}`: simulations inside \
                             compositions are not supported; place emitters in the root scene",
                            inner.id, instance.name
                        ),
                    });
                }
            }
            // Restrict this instance to its declared outer active range.
            let Some(instance_local_range) = remap_range(outer_remap, source.range, scene.frames)
            else {
                continue;
            };
            let Some(instance_window) = intersect_ranges(active_window, instance_local_range)
            else {
                continue;
            };
            let inner_prefix = format!("{prefix}{}__", source.id);
            let child_remap = TimeRemap::compose(outer_remap, source.time_remap);
            let group_id = format!("{prefix}{}", source.id);
            let group_parent = match &source.parent {
                Some(parent) => Some(format!("{prefix}{parent}")),
                None => inherited_parent.map(str::to_string),
            };
            // Emit an implicit transform-only parent node carrying the
            // instance's group `pos`. Inner roots attach to it, so the group
            // position translates every inner element relative to the
            // instance origin instead of clobbering their relative positions.
            out.push(ExpandedElement {
                id: group_id.clone(),
                parent: group_parent.clone(),
                range: instance_window,
                local_range: source.local_range,
                time_remap: outer_remap,
                pos: source.pos.clone(),
                dim: AnimVec2::Static([0.0, 0.0]),
                anchor: AnimVec2::Static([0.0, 0.0]),
                scale: AnimVec2::Static([1.0, 1.0]),
                rotation: AnimScalar::Static(0.0),
                skew: AnimScalar::Static(0.0),
                opacity: AnimScalar::Static(1.0),
                rgb: Rgb([0, 0, 0]),
                fps: scene.fps,
                move_effects: Vec::new(),
                simulation: None,
                transform3d: crate::scene3d::NormalizedTransform3d::default(),
                is_3d: false,
                z: AnimScalar::Static(0.0),
                rotate_x: AnimScalar::Static(0.0),
                rotate_y: AnimScalar::Static(0.0),
                rotate_z: AnimScalar::Static(0.0),
                depth_test: source.depth_test,
                shape: ShapeSpec::default(),
                blend: BlendMode::Normal,
                mask: None,
                matte_only: false,
                effects: Vec::new(),
                sampling: SamplingMode::default(),
            });
            let body = apply_overrides(&comp.elements, instance)?;
            stack.push(instance.name.clone());
            flatten_scope(
                &body,
                scene,
                child_remap,
                &inner_prefix,
                Some(group_id.as_str()),
                instance_window,
                stack,
                out,
            )?;
            stack.pop();
            continue;
        }

        let copies = expand_single_drawable(source, scene.frames, scene.fps)?;
        for copy in copies {
            let Some(mapped_range) = remap_range(outer_remap, copy.range, scene.frames) else {
                continue;
            };
            let Some(outer_range) = intersect_ranges(active_window, mapped_range) else {
                continue;
            };
            let new_id = format!("{prefix}{}", copy.id);
            let new_parent = match &copy.parent {
                Some(parent) => Some(format!("{prefix}{parent}")),
                None => inherited_parent.map(str::to_string),
            };
            let new_mask = copy.mask.as_ref().map(|mask| {
                let mut renamed: MaskSpec = mask.clone();
                renamed.target = format!("{prefix}{}", mask.target);
                renamed
            });
            out.push(ExpandedElement {
                id: new_id,
                parent: new_parent,
                range: outer_range,
                local_range: copy.local_range,
                time_remap: outer_remap,
                pos: copy.pos,
                dim: copy.dim,
                anchor: copy.anchor,
                scale: copy.scale,
                rotation: copy.rotation,
                skew: copy.skew,
                opacity: copy.opacity,
                rgb: copy.rgb,
                fps: copy.fps,
                move_effects: copy.move_effects,
                simulation: copy.simulation,
                transform3d: copy.transform3d,
                is_3d: copy.is_3d,
                z: copy.z,
                rotate_x: copy.rotate_x,
                rotate_y: copy.rotate_y,
                rotate_z: copy.rotate_z,
                depth_test: copy.depth_test,
                shape: copy.shape,
                blend: copy.blend,
                mask: new_mask,
                matte_only: copy.matte_only,
                effects: copy.effects,
                sampling: copy.sampling,
            });
        }
    }
    Ok(())
}

fn apply_overrides(
    body: &[NormalizedElement],
    instance: &CompInstance,
) -> Result<Vec<NormalizedElement>, CompileError> {
    for inner_id in instance.overrides.per_element.keys() {
        if !body.iter().any(|element| &element.id == inner_id) {
            return Err(CompileError::InvalidCompositionInstance {
                id: instance.name.clone(),
                message: format!(
                    "param_overrides references unknown inner element `{inner_id}` in \
                     composition instance"
                ),
            });
        }
    }
    let mut out = Vec::with_capacity(body.len());
    for element in body {
        let mut overridden = element.clone();
        let mut combined = instance.overrides.global.clone();
        if let Some(per_element) = instance.overrides.per_element.get(&element.id) {
            combined.merge(per_element);
        }
        if let Some(pos) = combined.pos.clone() {
            overridden.pos = pos;
        }
        if let Some(dim) = combined.dim.clone() {
            overridden.dim = dim;
        }
        if let Some(anchor) = combined.anchor.clone() {
            overridden.anchor = anchor;
        }
        if let Some(scale) = combined.scale.clone() {
            overridden.scale = scale;
        }
        if let Some(rotation) = combined.rotation.clone() {
            overridden.rotation = rotation;
        }
        if let Some(skew) = combined.skew.clone() {
            overridden.skew = skew;
        }
        if let Some(opacity) = combined.opacity.clone() {
            overridden.opacity = opacity;
        }
        if let Some(rgb) = combined.rgb {
            overridden.rgb = rgb;
        }
        if let Some(blend) = combined.blend {
            overridden.blend = blend;
        }
        if let Some(shape) = combined.shape.clone() {
            overridden.shape = shape;
        }
        if let Some(sampling) = combined.sampling {
            overridden.sampling = sampling;
        }
        if let Some(effects) = combined.effects.clone() {
            overridden.effects = effects;
        }
        out.push(overridden);
    }
    Ok(out)
}

/// Maps a local active range through `remap` into outer integer frames.
fn remap_range(remap: TimeRemap, local_range: [u64; 2], frames: u64) -> Option<[u64; 2]> {
    if remap.is_identity() {
        let range = [local_range[0], local_range[1].min(frames)];
        return (range[0] < range[1]).then_some(range);
    }
    if remap.speed_num <= 0 || remap.speed_den <= 0 || remap.offset_den <= 0 {
        return None;
    }
    let start_outer = ceil_ratio(
        (i128::from(local_range[0]) * remap.offset_den - remap.offset_num) * remap.speed_den,
        remap.offset_den * remap.speed_num,
    );
    let end_outer = ceil_ratio(
        (i128::from(local_range[1]) * remap.offset_den - remap.offset_num) * remap.speed_den,
        remap.offset_den * remap.speed_num,
    );
    let lo = start_outer.clamp(0, i128::from(frames));
    let hi = end_outer.clamp(0, i128::from(frames));
    if lo < hi {
        Some([lo as u64, hi as u64])
    } else {
        None
    }
}

fn ceil_ratio(num: i128, den: i128) -> i128 {
    debug_assert!(den > 0);
    if num >= 0 {
        (num + den - 1) / den
    } else {
        num / den
    }
}

fn intersect_ranges(a: [u64; 2], b: [u64; 2]) -> Option<[u64; 2]> {
    let start = a[0].max(b[0]);
    let end = a[1].min(b[1]);
    (start < end).then_some([start, end])
}

// Re-exported shape/effect/blend/rgb types are used by overrides and tests.
#[allow(dead_code)]
fn type_anchors(_: Option<(ShapeSpec, SamplingMode, BlendMode, EffectSpec, Rgb)>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::compile_yaml;
    use rastr_ir::Op;
    use rastr_ir::Rational;

    fn precomp_yaml() -> &'static str {
        "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 10
  background: \"#000000\"
compositions:
  dot:
    elements:
      - id: ball
        range: [0, 10]
        pos: [0, 0]
        dim:
          keyframes:
            - frame: 0
              value: [2, 2]
              ease_out: linear
            - frame: 9
              value: [8, 2]
              ease_out: linear
        fill: \"#ffffff\"
elements:
  - id: left
    use_comp: dot
    pos: [2, 2]
    time_offset: 0
  - id: right
    use_comp: dot
    pos: [2, 20]
    time_offset: -5
"
    }

    fn rect_positions(program: &rastr_ir::FrameProgram) -> Vec<(u32, u32)> {
        program
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::BlitRect { x, y, .. } => Some((*x, *y)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn precomp_instances_evaluate_independently() -> Result<(), Box<dyn std::error::Error>> {
        let scene = crate::lower::compile_scene(precomp_yaml())?;
        let elements = flatten_compositions(&scene)?;
        assert_eq!(elements.len(), 4);
        assert_eq!(elements[0].id, "left");
        assert_eq!(elements[1].id, "left__ball");
        assert_eq!(elements[2].id, "right");
        assert_eq!(elements[3].id, "right__ball");
        assert_eq!(elements[1].parent.as_deref(), Some("left"));
        assert_eq!(elements[3].parent.as_deref(), Some("right"));
        assert_eq!(
            elements[1].time_remap,
            TimeRemap::from_instance(0, Rational { num: 1, den: 1 })
        );
        assert_eq!(
            elements[3].time_remap,
            TimeRemap::from_instance(-5, Rational { num: 1, den: 1 })
        );

        let frames = compile_yaml(precomp_yaml())?;
        let rect_sizes = |frame: usize| -> Vec<(u32, u32, u32, u32)> {
            frames[frame]
                .ops
                .iter()
                .filter_map(|op| match op {
                    Op::BlitRect { x, y, w, h, .. } => Some((*x, *y, *w, *h)),
                    _ => None,
                })
                .collect()
        };
        let frame5 = rect_sizes(5);
        assert_eq!(frame5.len(), 2);
        let left5 = frame5
            .iter()
            .find(|(_, y, _, _)| *y < 16)
            .ok_or("missing left rect")?;
        let right5 = frame5
            .iter()
            .find(|(_, y, _, _)| *y >= 16)
            .ok_or("missing right rect")?;
        // Left local time 5 => width = 2 + 6*5/9 = 5.33 rounds to 5.
        assert_eq!(left5.2, 5, "left width at frame 5: {left5:?}");
        // Right local time = 5 - 5 = 0 => width 2.
        assert_eq!(right5.2, 2, "right width at frame 5: {right5:?}");

        let frame9 = rect_sizes(9);
        let right9 = frame9
            .iter()
            .find(|(_, y, _, _)| *y >= 16)
            .ok_or("missing right rect at frame 9")?;
        // Right local time = 9 - 5 = 4 => width = 2 + 6*4/9 = 4.67 rounds to 5.
        assert_eq!(right9.2, 5, "right width at frame 9: {right9:?}");
        Ok(())
    }

    #[test]
    fn param_overrides_apply_global_and_per_element() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 20
  height: 20
  fps: 30/1
  frames: 6
  background: \"#000000\"
compositions:
  square:
    elements:
      - id: s
        range: [0, 6]
        pos: [0, 0]
        dim: [2, 2]
        fill: \"#ffffff\"
elements:
  - id: a
    use_comp: square
    pos: [4, 4]
  - id: b
    use_comp: square
    pos: [10, 10]
    param_overrides:
      s:
        fill: \"#ff0000\"
";
        let frames = compile_yaml(yaml)?;
        let rects: Vec<(u32, u32, Rgb)> = frames[0]
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::BlitRect { x, y, rgb, .. } => Some((*x, *y, *rgb)),
                _ => None,
            })
            .collect();
        assert!(rects.contains(&(4, 4, Rgb([255, 255, 255]))));
        assert!(rects.contains(&(10, 10, Rgb([255, 0, 0]))));
        Ok(())
    }

    #[test]
    fn recursive_precomp_cycle_is_rejected_with_stack() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 16
  height: 16
  fps: 30/1
  frames: 5
  background: \"#000000\"
compositions:
  a:
    elements:
      - id: call_b
        use_comp: b
  b:
    elements:
      - id: call_a
        use_comp: a
elements:
  - id: top
    use_comp: a
";
        let error = match compile_yaml(yaml) {
            Ok(_) => return Err("recursive precomp must fail".into()),
            Err(error) => error,
        };
        match error {
            CompileError::CompositionCycle { stack } => {
                assert!(stack.len() >= 3, "expected stack trace, got {stack:?}");
                assert_eq!(stack.first(), stack.last());
                assert!(stack.contains(&"a".to_string()));
                assert!(stack.contains(&"b".to_string()));
            }
            other => return Err(format!("expected CompositionCycle, got {other}").into()),
        }
        Ok(())
    }

    #[test]
    fn unknown_composition_is_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 16
  height: 16
  fps: 30/1
  frames: 5
  background: \"#000000\"
elements:
  - id: top
    use_comp: missing
";
        assert!(matches!(
            compile_yaml(yaml),
            Err(CompileError::UnknownComposition { .. })
        ));
        Ok(())
    }

    #[test]
    fn rational_speed_time_remap() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 40
  height: 10
  fps: 30/1
  frames: 10
  background: \"#000000\"
compositions:
  mover:
    elements:
      - id: dot
        range: [0, 10]
        pos:
          from: [0, 2]
          to: [9, 2]
          ease: linear
        dim: [1, 1]
        fill: \"#ffffff\"
elements:
  - id: fast
    use_comp: mover
    speed: 2/1
";
        let frames = compile_yaml(yaml)?;
        let positions = rect_positions(&frames[2]);
        assert_eq!(positions.len(), 1);
        // speed 2/1 => outer frame 2 maps to local frame 4: x = round(4) = 4.
        assert_eq!(positions[0].0, 4);
        Ok(())
    }

    #[test]
    fn nested_precomps_compose_time_remaps() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 60
  height: 10
  fps: 30/1
  frames: 12
  background: \"#000000\"
compositions:
  inner:
    elements:
      - id: dot
        range: [0, 12]
        pos:
          from: [0, 2]
          to: [11, 2]
          ease: linear
        dim: [1, 1]
        fill: \"#ffffff\"
  outer:
    elements:
      - id: child
        use_comp: inner
        speed: 2/1
elements:
  - id: top
    use_comp: outer
    speed: 1/2
";
        // Compose speeds: outer 1/2 then inner 2/1 => net 1.
        let frames = compile_yaml(yaml)?;
        let positions = rect_positions(&frames[4]);
        assert_eq!(positions.len(), 1);
        // Net speed 1 => local frame 4 => x=round(4)=4.
        assert_eq!(positions[0].0, 4);
        Ok(())
    }

    #[test]
    fn group_pos_translates_all_inner_elements_relative_to_instance_origin()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 60
  height: 60
  fps: 30/1
  frames: 4
  background: \"#000000\"
compositions:
  pair:
    elements:
      - id: a
        range: [0, 4]
        pos: [5, 7]
        dim: [2, 2]
        fill: \"#ffffff\"
      - id: b
        range: [0, 4]
        pos: [15, 2]
        dim: [3, 3]
        fill: \"#ff0000\"
elements:
  - id: left
    use_comp: pair
    pos: [0, 0]
  - id: right
    use_comp: pair
    pos: [20, 30]
";
        let frames = compile_yaml(yaml)?;
        let rects: Vec<(u32, u32, u32, u32, Rgb)> = frames[0]
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::BlitRect { x, y, w, h, rgb } => Some((*x, *y, *w, *h, *rgb)),
                _ => None,
            })
            .collect();
        assert_eq!(rects.len(), 4, "got {rects:?}");
        assert!(rects.contains(&(5, 7, 2, 2, Rgb([255, 255, 255]))));
        assert!(rects.contains(&(15, 2, 3, 3, Rgb([255, 0, 0]))));
        assert!(rects.contains(&(25, 37, 2, 2, Rgb([255, 255, 255]))));
        assert!(rects.contains(&(35, 32, 3, 3, Rgb([255, 0, 0]))));
        Ok(())
    }

    #[test]
    fn animated_group_pos_keyframes_translate_inner_elements()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 60
  height: 20
  fps: 30/1
  frames: 4
  background: \"#000000\"
compositions:
  dot:
    elements:
      - id: d
        range: [0, 4]
        pos: [4, 5]
        dim: [2, 2]
        fill: \"#ffffff\"
elements:
  - id: moving
    use_comp: dot
    pos:
      keyframes:
        - {frame: 0, value: [0, 0], ease_out: linear}
        - {frame: 3, value: [30, 0], ease_out: linear}
";
        let frames = compile_yaml(yaml)?;
        let rects: Vec<(u32, u32)> = frames[2]
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::BlitRect { x, y, .. } => Some((*x, *y)),
                _ => None,
            })
            .collect();
        assert_eq!(rects, vec![(24, 5)]);
        Ok(())
    }

    #[test]
    fn param_overrides_pos_is_applied_relative_to_group_origin()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 60
  height: 60
  fps: 30/1
  frames: 4
  background: \"#000000\"
compositions:
  pair:
    elements:
      - id: a
        range: [0, 4]
        pos: [5, 7]
        dim: [2, 2]
        fill: \"#ffffff\"
      - id: b
        range: [0, 4]
        pos: [15, 2]
        dim: [3, 3]
        fill: \"#ff0000\"
elements:
  - id: right
    use_comp: pair
    pos: [20, 30]
    param_overrides:
      a:
        pos: [1, 1]
";
        let frames = compile_yaml(yaml)?;
        let rects: Vec<(u32, u32)> = frames[0]
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::BlitRect { x, y, .. } => Some((*x, *y)),
                _ => None,
            })
            .collect();
        assert!(rects.contains(&(21, 31)), "got {rects:?}");
        assert!(rects.contains(&(35, 32)), "got {rects:?}");
        Ok(())
    }
}
