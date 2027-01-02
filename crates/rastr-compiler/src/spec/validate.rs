//! Semantic validation and normalization passes for [`SceneSpec`].

use super::error::CompileError;
use super::parse::{parse_color, parse_decimal_u32, parse_fps};
use super::schema::*;
use crate::composite::{SamplingMode, ShapeSpec};
use crate::effects::{BlendMode, EffectSpec};
use crate::keyframes::Track;
use crate::scene3d::{LightSpec, NormalizedTransform3d};
use crate::sim::SimulationSpec;
use crate::transform::validate_parent_graph;
use rastr_audio::{AudioFormat, validate_clips, validate_fx_chain};
use rastr_ir::color::WorkingSpace;
use rastr_ir::{FrameHeader, Rational, Rgb};
use std::collections::{BTreeMap, HashSet};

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
        validate_effect_stack("<scene>", &self.post_effects, true)?;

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
                self.canvas.width,
                self.canvas.height,
                &format!("comp:{name}"),
            )?;
            compositions.insert(name.clone(), NormalizedComp { elements });
        }
        validate_composition_cycles(&compositions, &self.elements)?;

        let elements = normalize_element_list(
            &self.elements,
            self.canvas.frames,
            self.canvas.width,
            self.canvas.height,
            "scene",
        )?;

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
            Some(spec) => Some(spec.normalize(fps)?),
            None => None,
        };
        if let Some(camera) = &camera3d {
            if camera
                .shutter
                .as_ref()
                .is_some_and(|shutter| shutter.samples > 1)
                && self.post_effects.iter().any(|effect| {
                    matches!(
                        effect,
                        EffectSpec::MotionBlur { samples, .. } if *samples > 1
                    )
                })
            {
                return Err(CompileError::InvalidEffect {
                    id: "<scene>".to_string(),
                    message: "global motion_blur post effect cannot be combined with physical camera3d.shutter (both perform temporal integration)".to_string(),
                });
            }
        }
        let mut environment = match self
            .camera3d
            .as_ref()
            .and_then(|camera| camera.environment.as_ref())
        {
            Some(spec) => Some(spec.normalize()?),
            None => None,
        };
        let raw_lights = self
            .lights
            .iter()
            .map(LightSpec::normalize)
            .collect::<Result<Vec<_>, _>>()?;
        let mut lights = Vec::with_capacity(raw_lights.len());
        for light in raw_lights {
            match light {
                crate::scene3d::NormalizedLight::Environment(env) => {
                    if environment.is_some() {
                        return Err(CompileError::InvalidGeometry {
                            id: "<lights>".to_string(),
                            message: "environment specified more than once (camera3d.environment and lights environment cannot both be set; only one environment is supported)".to_string(),
                        });
                    }
                    environment = Some(env);
                }
                other => lights.push(other),
            }
        }
        let fog = match &self.fog {
            Some(spec) => Some(spec.normalize()?),
            None => None,
        };

        let working_space = match &self.working_space {
            None => WorkingSpace::LinearRec709,
            Some(token) => {
                WorkingSpace::parse_token(token).ok_or_else(|| CompileError::InvalidGeometry {
                    id: "<scene>".to_string(),
                    message: format!(
                        "unknown working_space `{token}`; expected `linear_rec709` or `acescg`"
                    ),
                })?
            }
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
            environment,
            fog,
            audio,
            audio_fx: self.fx.clone(),
            working_space,
            base_dir: std::path::PathBuf::from("."),
        };
        Ok(scene)
    }
}

/// Normalizes and validates a declaration list (scene root or composition body).
fn normalize_element_list(
    raw_elements: &[ElementSpec],
    canvas_frames: u64,
    canvas_width: u32,
    canvas_height: u32,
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
                matte_only: false,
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
                is_3d: false,
                z: AnimScalar::Static(0.0),
                rotate_x: AnimScalar::Static(0.0),
                rotate_y: AnimScalar::Static(0.0),
                rotate_z: AnimScalar::Static(0.0),
                depth_test: element.depth_test,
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
        let is_3d_shape = matches!(
            element.shape,
            Some(ShapeSpec::Model3d { .. })
                | Some(ShapeSpec::Text3d { .. })
                | Some(ShapeSpec::CustomShader3d { .. })
        );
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
                None if is_3d_shape => AnimVec2::Static([0.0, 0.0]),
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
                None if is_3d_shape => {
                    AnimVec2::Static([f64::from(canvas_width), f64::from(canvas_height)])
                }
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
        let z = resolve_scalar_channel(
            id,
            "z",
            element.z.as_ref(),
            track.and_then(|t| t.z.as_ref()),
        )?
        .unwrap_or(AnimScalar::Static(0.0));
        let rotate_x = resolve_scalar_channel(
            id,
            "rotate_x",
            element.rotate_x.as_ref(),
            track.and_then(|t| t.rotate_x.as_ref()),
        )?
        .unwrap_or(AnimScalar::Static(0.0));
        let rotate_y = resolve_scalar_channel(
            id,
            "rotate_y",
            element.rotate_y.as_ref(),
            track.and_then(|t| t.rotate_y.as_ref()),
        )?
        .unwrap_or(AnimScalar::Static(0.0));
        let rotate_z = resolve_scalar_channel(
            id,
            "rotate_z",
            element.rotate_z.as_ref(),
            track.and_then(|t| t.rotate_z.as_ref()),
        )?
        .unwrap_or(AnimScalar::Static(0.0));

        let shape_color = match &element.shape {
            Some(ShapeSpec::Text { color, .. }) => Some(*color),
            Some(ShapeSpec::SvgPath { fill, stroke, .. }) => {
                fill.or_else(|| stroke.map(|stroke| stroke.color))
            }
            Some(ShapeSpec::LinearGradient { start, .. })
            | Some(ShapeSpec::GradientEllipse { start, .. }) => Some(*start),
            Some(ShapeSpec::Model3d {
                material: Some(material),
                ..
            })
            | Some(ShapeSpec::Text3d { material, .. }) => Some(material.base_color),
            Some(ShapeSpec::Model3d { material: None, .. })
            | Some(ShapeSpec::CustomShader3d { .. })
            | Some(ShapeSpec::Image { .. })
            | Some(ShapeSpec::Video { .. }) => Some(Rgb([255, 255, 255])),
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
        validate_scalar_channel(id, "z", &z)?;
        validate_scalar_channel(id, "rotate_x", &rotate_x)?;
        validate_scalar_channel(id, "rotate_y", &rotate_y)?;
        validate_scalar_channel(id, "rotate_z", &rotate_z)?;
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
        validate_effect_stack(id, &element.effects, false)?;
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
            matte_only: element.matte_only,
            effects: element.effects.clone(),
            sampling,
            repeat: element.repeat.clone(),
            use_comp: None,
            transform3d,
            is_3d: element.is_3d.unwrap_or(false),
            z,
            rotate_x,
            rotate_y,
            rotate_z,
            depth_test: element.depth_test,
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
        validate_effect_stack(id, effects, false)?;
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
        AnimScalar::Expr { .. } => Ok(()),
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
        AnimScalar::Expr { .. } => Ok(()),
    }
}

fn validate_effect_stack(
    id: &str,
    effects: &[EffectSpec],
    allow_linear_hdr: bool,
) -> Result<(), CompileError> {
    let mut motion_blur_count = 0_usize;
    for effect in effects {
        effect.validate(id)?;
        if !allow_linear_hdr
            && matches!(
                effect,
                EffectSpec::PrimaryGrade { .. }
                    | EffectSpec::Lut3D { .. }
                    | EffectSpec::Curves { .. }
                    | EffectSpec::HslQualifier { .. }
                    | EffectSpec::CustomShader { .. }
            )
        {
            return Err(CompileError::InvalidEffect {
                id: id.to_string(),
                message: format!(
                    "effect `{effect:?}` is a linear-HDR grading effect and is only supported in global `post_effects`"
                ),
            });
        }
        if !allow_linear_hdr
            && matches!(
                effect,
                EffectSpec::FilmGrain { .. }
                    | EffectSpec::ChromaticAberration { .. }
                    | EffectSpec::TurbulentDisplace { .. }
            )
        {
            return Err(CompileError::InvalidEffect {
                id: id.to_string(),
                message: format!(
                    "effect `{effect:?}` is a frame-seeded display post effect and is only supported in global `post_effects`"
                ),
            });
        }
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

    #[test]
    fn three_d_shapes_default_omitted_pos_and_dim_while_two_d_stays_strict()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 320
  height: 180
  fps: 30/1
  frames: 2
  background: \"#000000\"
elements:
  - id: model_default
    range: [0, 2]
    shape:
      type: model3d
      path: assets/cube.obj
      material:
        base_color: \"#ffffff\"
  - id: model_explicit
    range: [0, 2]
    pos: [12, 34]
    dim: [90, 80]
    shape:
      type: model3d
      path: assets/cube.obj
      material:
        base_color: \"#ffffff\"
  - id: shader_default
    range: [0, 2]
    shape:
      type: custom_shader_3d
      stage: scene_3d
      path: shaders/particles.wgsl
      instances: 4
      seed: 7
      bounds_min: [-1, -1, -1]
      bounds_max: [1, 1, 1]
      size_world: 0.1
      speed: 0.2
      depth_test: true
      params:
        - [1, 1, 1, 1]
        - [0, 0, 0, 0]
        - [0, 0, 0, 0]
        - [0, 0, 0, 0]
  - id: shader_explicit
    range: [0, 2]
    pos: [7, 8]
    dim: [64, 48]
    shape:
      type: custom_shader_3d
      stage: scene_3d
      path: shaders/particles.wgsl
      instances: 4
      seed: 7
      bounds_min: [-1, -1, -1]
      bounds_max: [1, 1, 1]
      size_world: 0.1
      speed: 0.2
      depth_test: true
      params:
        - [1, 1, 1, 1]
        - [0, 0, 0, 0]
        - [0, 0, 0, 0]
        - [0, 0, 0, 0]
";
        let scene = parse(yaml)?.validate()?;
        let by_id = |id: &str| {
            scene
                .elements
                .iter()
                .find(|element| element.id == id)
                .ok_or_else(|| format!("missing element {id}"))
        };
        let model_default = by_id("model_default")?;
        assert_eq!(model_default.pos, AnimVec2::Static([0.0, 0.0]));
        assert_eq!(model_default.dim, AnimVec2::Static([320.0, 180.0]));
        let model_explicit = by_id("model_explicit")?;
        assert_eq!(model_explicit.pos, AnimVec2::Static([12.0, 34.0]));
        assert_eq!(model_explicit.dim, AnimVec2::Static([90.0, 80.0]));
        let shader_default = by_id("shader_default")?;
        assert_eq!(shader_default.pos, AnimVec2::Static([0.0, 0.0]));
        assert_eq!(shader_default.dim, AnimVec2::Static([320.0, 180.0]));
        let shader_explicit = by_id("shader_explicit")?;
        assert_eq!(shader_explicit.pos, AnimVec2::Static([7.0, 8.0]));
        assert_eq!(shader_explicit.dim, AnimVec2::Static([64.0, 48.0]));

        // 2D elements still fail loudly when pos or dim is omitted.
        let missing_pos = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: box
    range: [0, 1]
    dim: [10, 10]
    fill: \"#ffffff\"
";
        assert!(matches!(
            parse(missing_pos)?.validate(),
            Err(CompileError::MissingPos { .. })
        ));
        let missing_dim = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: box
    range: [0, 1]
    pos: [0, 0]
    fill: \"#ffffff\"
";
        assert!(matches!(
            parse(missing_dim)?.validate(),
            Err(CompileError::MissingDim { .. })
        ));
        Ok(())
    }
}
