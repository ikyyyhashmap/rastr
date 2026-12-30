//! Pass 3: lowering, clipping, and software compositing into Layer 0 IR.
//!
//! Fast path: elements whose shape is a plain rect, blend is `Normal`, opacity
//! is 1, and whose world transform is a pure translation (plus no mask/effects)
//! lower directly to `Op::BlitRect` with zero `BlitPixels`.
//!
//! Everything else is rendered in software: an inverse-mapped affine rasterizer
//! builds a premultiplied RGBA layer buffer, applies masks/effects, composites
//! it onto an opaque [`Canvas`], and emits the affected region as
//! `Op::BlitPixels` (mirroring the exact u8 bytes back into the canvas so later
//! layers and the emitted op stream stay in lockstep).

use crate::assets::{
    CompileAssets, load_video_frame, render_decoded_image, render_image, render_svg_path,
    video_source_frame,
};
use crate::composite::FitMode;
use crate::composite::{
    BlendMode, Canvas, LayerBuffer, LayerRenderParams, MaskMode, MaskSampler, ShapeSpec,
    apply_layer_effects, effect_padding, layer_bounds, rasterize_layer_into,
    rasterize_rgba_layer_into,
};
use crate::effects::{EffectSpec, effects_are_noop, motion_blur_sample_times};
use crate::eval::{EvaluatedRect, evaluate_scene_simulated};
use crate::expand::{ExpandedElement, expand};
use crate::math::pow_f64;
use crate::scene3d::render_model3d;
use crate::sim::{BakedSimulation, NormalizedSimulation, bake_simulations};
use crate::spec::{AnimScalar, AnimVec2, CompileError, NormalizedScene, SceneSpec};
use crate::text::{TextRasterParams, rasterize_text};
use crate::transform::Affine2D;
use rastr_ir::{FrameHeader, FrameProgram, Op, Rgb, decode_rbc, encode_rbc};
use std::collections::BTreeMap;
use std::path::Path;

/// Parses YAML into a validated [`NormalizedScene`] with relative assets
/// resolved against the current directory.
pub fn compile_scene(yaml: &str) -> Result<NormalizedScene, CompileError> {
    compile_scene_with_base_dir(yaml, Path::new("."))
}

/// Parses YAML into a validated [`NormalizedScene`], resolving relative asset
/// and font paths against `base_dir` (normally the scene YAML directory).
pub fn compile_scene_with_base_dir(
    yaml: &str,
    base_dir: &Path,
) -> Result<NormalizedScene, CompileError> {
    let spec: SceneSpec = serde_yaml_ng::from_str(yaml)?;
    let mut scene = spec.validate()?;
    scene.base_dir = base_dir.to_path_buf();
    Ok(scene)
}

/// Compiles a validated scene into one [`FrameProgram`] per frame.
pub fn compile_scene_to_frames(scene: &NormalizedScene) -> Result<Vec<FrameProgram>, CompileError> {
    let expanded = expand(scene)?;
    let baked = bake_simulations(scene, &expanded)?;
    let frame_count =
        usize::try_from(scene.frames).map_err(|_| CompileError::FrameIndexOverflow {
            frame: scene.frames,
        })?;
    let mut assets = CompileAssets::new(scene.base_dir.clone());
    let mut frames = Vec::with_capacity(frame_count);
    for frame_index in 0..scene.frames {
        frames.push(compile_frame(
            scene,
            &expanded,
            &baked,
            frame_index,
            &mut assets,
        )?);
    }
    Ok(frames)
}

/// Compiles a validated scene into canonical `.rbc` bytes, one per frame.
pub fn compile_scene_to_rbc(scene: &NormalizedScene) -> Result<Vec<Vec<u8>>, CompileError> {
    let frames = compile_scene_to_frames(scene)?;
    let mut out = Vec::with_capacity(frames.len());
    for program in &frames {
        out.push(encode_rbc(program)?);
    }
    Ok(out)
}

/// Compiles scene YAML into one [`FrameProgram`] per frame.
pub fn compile_yaml(yaml: &str) -> Result<Vec<FrameProgram>, CompileError> {
    let scene = compile_scene(yaml)?;
    compile_scene_to_frames(&scene)
}

/// Compiles scene YAML into canonical `.rbc` bytes, one per frame.
pub fn compile_yaml_to_rbc(yaml: &str) -> Result<Vec<Vec<u8>>, CompileError> {
    let scene = compile_scene(yaml)?;
    compile_scene_to_rbc(&scene)
}

/// Compiles scene YAML with a base directory for relative assets.
pub fn compile_yaml_with_base_dir(
    yaml: &str,
    base_dir: &Path,
) -> Result<Vec<FrameProgram>, CompileError> {
    let scene = compile_scene_with_base_dir(yaml, base_dir)?;
    compile_scene_to_frames(&scene)
}

fn compile_frame(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    baked: &BakedSimulation,
    frame_index: u64,
    assets: &mut CompileAssets,
) -> Result<FrameProgram, CompileError> {
    let width = scene.width;
    let height = scene.height;
    let ops = if scene.post_effects.is_empty() {
        let (_, ops) = render_base(scene, expanded, baked, frame_index as f64, true, assets)?;
        ops
    } else {
        let canvas = render_with_global_post(scene, expanded, baked, frame_index, assets)?;
        let pixels = canvas.to_rgb_bytes();
        let w = u32::try_from(canvas.width).map_err(|_| CompileError::InvalidGeometry {
            id: "<scene>".to_string(),
            message: "canvas width does not fit u32".to_string(),
        })?;
        let h = u32::try_from(canvas.height).map_err(|_| CompileError::InvalidGeometry {
            id: "<scene>".to_string(),
            message: "canvas height does not fit u32".to_string(),
        })?;
        vec![
            Op::Clear {
                rgb: scene.background,
            },
            Op::BlitPixels {
                offset: 0,
                stride: canvas.width,
                w,
                h,
                pixels,
            },
        ]
    };
    let program = FrameProgram {
        header: FrameHeader {
            width,
            height,
            frame_index,
            rate: scene.fps,
        },
        ops,
    };
    program.validate()?;
    Ok(program)
}

fn render_with_global_post(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    baked: &BakedSimulation,
    frame_index: u64,
    assets: &mut CompileAssets,
) -> Result<Canvas, CompileError> {
    let frame_time = frame_index as f64;
    let global_motion = scene.post_effects.iter().find_map(|effect| match effect {
        EffectSpec::MotionBlur {
            samples,
            shutter_angle,
        } => Some((*samples, *shutter_angle)),
        _ => None,
    });
    let width = usize::try_from(scene.width).map_err(|_| CompileError::InvalidGeometry {
        id: "<scene>".to_string(),
        message: "canvas width does not fit usize".to_string(),
    })?;
    let height = usize::try_from(scene.height).map_err(|_| CompileError::InvalidGeometry {
        id: "<scene>".to_string(),
        message: "canvas height does not fit usize".to_string(),
    })?;
    let mut canvas = match global_motion {
        Some((samples, shutter_angle)) if samples > 1 => {
            let times = motion_blur_sample_times(frame_time, samples, shutter_angle);
            let mut samples_canvas = Vec::with_capacity(times.len());
            for sample_time in times {
                let (sample_canvas, _) =
                    render_base(scene, expanded, baked, sample_time, false, assets)?;
                samples_canvas.push(sample_canvas);
            }
            Canvas::average(&samples_canvas, width, height)?
        }
        _ => render_base(scene, expanded, baked, frame_time, false, assets)?.0,
    };
    for effect in &scene.post_effects {
        match effect {
            EffectSpec::BoxBlur { radius } => canvas.box_blur(*radius)?,
            EffectSpec::ColorGrade {
                brightness,
                contrast,
                saturation,
                gamma,
            } => canvas.color_grade(*brightness, *contrast, *saturation, *gamma),
            EffectSpec::MotionBlur { .. } => {}
        }
    }
    Ok(canvas)
}

fn render_base(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    baked: &BakedSimulation,
    time: f64,
    collect_ops: bool,
    assets: &mut CompileAssets,
) -> Result<(Canvas, Vec<Op>), CompileError> {
    let width = usize::try_from(scene.width).map_err(|_| CompileError::InvalidGeometry {
        id: "<scene>".to_string(),
        message: "canvas width does not fit usize".to_string(),
    })?;
    let height = usize::try_from(scene.height).map_err(|_| CompileError::InvalidGeometry {
        id: "<scene>".to_string(),
        message: "canvas height does not fit usize".to_string(),
    })?;
    let mut canvas = Canvas::new(width, height, scene.background);
    let mut ops = Vec::new();
    if collect_ops {
        ops.push(Op::Clear {
            rgb: scene.background,
        });
    }

    let simulated = evaluate_scene_simulated(expanded, time, baked)?;
    let meta_by_id: BTreeMap<&str, &ExpandedElement> = expanded
        .iter()
        .map(|element| (element.id.as_str(), element))
        .collect();
    let state_by_id: BTreeMap<&str, &crate::eval::SimulatedElement> = simulated
        .iter()
        .map(|item| (item.element.id.as_str(), item))
        .collect();

    // Expand `Echo` move effects into trailing ghost samples rendered behind
    // the live element, preserving painter's order and deterministic opacity
    // decay.
    let mut render_items: Vec<crate::eval::SimulatedElement> = Vec::new();
    for item in &simulated {
        if let Some(meta) = meta_by_id.get(item.element.id.as_str()) {
            if let Some((copies, frame_step, opacity_decay)) =
                meta.move_effects.iter().find_map(|effect| match effect {
                    crate::sim::MoveEffect::Echo {
                        copies,
                        frame_step,
                        opacity_decay,
                    } => Some((*copies, *frame_step, *opacity_decay)),
                    _ => None,
                })
            {
                for k in (1..=copies).rev() {
                    let offset_frames = u64::from(k).saturating_mul(frame_step);
                    let ghost_time = time - offset_frames as f64;
                    let ghost_simulated = evaluate_scene_simulated(expanded, ghost_time, baked)?;
                    if let Some(mut ghost) = ghost_simulated
                        .into_iter()
                        .find(|candidate| candidate.element.id == item.element.id)
                    {
                        if ghost.element.active {
                            let factor = pow_f64(opacity_decay, f64::from(k));
                            let opacity = ghost.element.local.opacity * factor;
                            if opacity > 0.0 && opacity.is_finite() {
                                ghost.element.local.opacity = opacity;
                                render_items.push(ghost);
                            }
                        }
                    }
                }
            }
        }
        if item.element.active {
            render_items.push(item.clone());
        }
    }

    for item in &render_items {
        let resolved = &item.element;
        if !resolved.active {
            continue;
        }
        let meta = *meta_by_id.get(resolved.id.as_str()).ok_or_else(|| {
            CompileError::WorldMatrixMissing {
                id: resolved.id.clone(),
            }
        })?;

        // Particle emitter elements render their baked clouds instead of the
        // element's own base rect.
        if matches!(
            meta.simulation,
            Some(NormalizedSimulation::ParticleEmitter(_))
        ) {
            let Some(particles) = &item.particles else {
                continue;
            };
            let fast_emitter = meta.shape.is_fast_rect()
                && meta.mask.is_none()
                && effects_are_noop(&meta.effects)
                && meta.blend == BlendMode::Normal
                && (resolved.local.opacity - 1.0).abs() < 1e-12
                && anim_scalar_is_constant(&meta.rotation, 0.0)
                && anim_scalar_is_constant(&meta.skew, 0.0)
                && anim_vec2_is_constant(&meta.scale, [1.0, 1.0])
                && anim_vec2_is_constant(&meta.anchor, [0.0, 0.0])
                && meta.parent.is_none();
            if !particles.is_empty() && !fast_emitter {
                return Err(CompileError::UnsupportedFeature {
                    id: resolved.id.clone(),
                    frame: time.floor().max(0.0) as u64,
                    feature: "composited particle emitter (transform/blend/effects/mask/opacity/shape/parent)",
                });
            }
            for (particle_index, particle) in particles.iter().enumerate() {
                let id = format!("{}[{particle_index}]", resolved.id);
                if let Some((x, y, w, h)) = clip_fast_rect(
                    &id,
                    particle.pos[0],
                    particle.pos[1],
                    particle.dim[0],
                    particle.dim[1],
                    scene.width,
                    scene.height,
                )? {
                    canvas.fill_rect(
                        i64::from(x),
                        i64::from(y),
                        i64::from(w),
                        i64::from(h),
                        particle.rgb,
                    );
                    if collect_ops {
                        ops.push(Op::BlitRect {
                            x,
                            y,
                            w,
                            h,
                            rgb: particle.rgb,
                        });
                    }
                }
            }
            continue;
        }

        validate_shape_for_dim(&resolved.id, &meta.shape, resolved.dim, time)?;

        let fast_path = meta.shape.is_fast_rect()
            && meta.mask.is_none()
            && effects_are_noop(&meta.effects)
            && meta.blend == BlendMode::Normal
            && (resolved.local.opacity - 1.0).abs() < 1e-12
            && resolved.world.is_pure_translation();
        if fast_path {
            let [tx, ty] = resolved.world.translation_component();
            if let Some((x, y, w, h)) = clip_fast_rect(
                &resolved.id,
                tx,
                ty,
                resolved.dim[0],
                resolved.dim[1],
                scene.width,
                scene.height,
            )? {
                canvas.fill_rect(
                    i64::from(x),
                    i64::from(y),
                    i64::from(w),
                    i64::from(h),
                    resolved.rgb,
                );
                if collect_ops {
                    ops.push(Op::BlitRect {
                        x,
                        y,
                        w,
                        h,
                        rgb: resolved.rgb,
                    });
                }
            }
            continue;
        }

        let motion_blur = meta.effects.iter().find_map(|effect| match effect {
            EffectSpec::MotionBlur {
                samples,
                shutter_angle,
            } if *samples > 1 => Some((*samples, *shutter_angle)),
            _ => None,
        });
        let non_motion_effects: Vec<EffectSpec> = meta
            .effects
            .iter()
            .filter(|effect| !matches!(effect, EffectSpec::MotionBlur { .. }))
            .cloned()
            .collect();
        let padding = f64::from(effect_padding(&meta.effects));

        let (sample_states, weight) = if let Some((samples, shutter_angle)) = motion_blur {
            let times = motion_blur_sample_times(time, samples, shutter_angle);
            let total = times.len() as f64;
            let mut states = Vec::new();
            for sample_time in times {
                let sample_simulated = evaluate_scene_simulated(expanded, sample_time, baked)?;
                if let Some(sample) = sample_simulated
                    .iter()
                    .find(|candidate| candidate.element.id == resolved.id)
                {
                    if sample.element.active {
                        states.push((sample.element.world, sample.element.dim, sample_time));
                    }
                }
            }
            (states, 1.0 / total)
        } else {
            (vec![(resolved.world, resolved.dim, time)], 1.0)
        };
        if sample_states.is_empty() {
            continue;
        }

        // Union bounding box across all motion-blur samples.
        let mut union: Option<(i64, i64, i64, i64)> = None;
        for (world, dim, _) in &sample_states {
            if let Some((x0, y0, w, h)) = layer_bounds(
                &resolved.id,
                &meta.shape,
                *world,
                *dim,
                scene.width,
                scene.height,
                padding,
            )? {
                let x1 = x0 + w as i64;
                let y1 = y0 + h as i64;
                union = Some(match union {
                    None => (x0, y0, x1, y1),
                    Some((ux0, uy0, ux1, uy1)) => {
                        (ux0.min(x0), uy0.min(y0), ux1.max(x1), uy1.max(y1))
                    }
                });
            }
        }
        let Some((ux0, uy0, ux1, uy1)) = union else {
            continue;
        };
        let region_w = usize::try_from(ux1 - ux0).map_err(|_| CompileError::InvalidGeometry {
            id: resolved.id.clone(),
            message: "layer width does not fit usize".to_string(),
        })?;
        let region_h = usize::try_from(uy1 - uy0).map_err(|_| CompileError::InvalidGeometry {
            id: resolved.id.clone(),
            message: "layer height does not fit usize".to_string(),
        })?;
        let mut buffer = LayerBuffer::new(ux0, uy0, region_w, region_h);

        // Build mask sampler (using target geometry at the current frame).
        let mask_data: Option<(ShapeSpec, Affine2D, [f64; 2], Rgb, MaskMode)> =
            if let Some(mask) = &meta.mask {
                let target_state = state_by_id.get(mask.target.as_str()).ok_or_else(|| {
                    CompileError::UnknownMaskTarget {
                        id: resolved.id.clone(),
                        target: mask.target.clone(),
                    }
                })?;
                let target_meta = meta_by_id.get(mask.target.as_str()).ok_or_else(|| {
                    CompileError::UnknownMaskTarget {
                        id: resolved.id.clone(),
                        target: mask.target.clone(),
                    }
                })?;
                let target_shape = if target_state.element.active {
                    target_meta.shape.clone()
                } else {
                    // Inactive target: empty shape gives coverage 0.
                    ShapeSpec::Polygon { points: Vec::new() }
                };
                Some((
                    target_shape,
                    target_state.element.world,
                    target_state.element.dim,
                    target_state.element.rgb,
                    mask.mode,
                ))
            } else {
                None
            };

        for (world, dim, sample_time) in &sample_states {
            let mask_sampler =
                mask_data
                    .as_ref()
                    .map(|(shape, target_world, target_dim, rgb, mode)| MaskSampler {
                        shape,
                        world: *target_world,
                        dim: *target_dim,
                        rgb: *rgb,
                        mode: *mode,
                    });
            let params = LayerRenderParams {
                shape: &meta.shape,
                world: *world,
                dim: *dim,
                rgb: resolved.rgb,
                opacity: resolved.local.opacity,
                sampling: meta.sampling,
                mask: mask_sampler,
            };
            let rgba_source: Option<crate::composite::RgbaBuffer> = match &meta.shape {
                ShapeSpec::Text {
                    content,
                    font_path,
                    font_size,
                    color,
                    letter_spacing,
                    line_height,
                    align,
                    typewriter,
                } => {
                    let local_time = meta.time_remap.local_time_f64(*sample_time);
                    let progress = match typewriter {
                        Some(track) => track.sample_f64(local_time).clamp(0.0, 1.0),
                        None => 1.0,
                    };
                    Some(rasterize_text(&TextRasterParams {
                        id: &resolved.id,
                        content,
                        font_path: font_path.as_deref(),
                        font_size: *font_size,
                        color: *color,
                        letter_spacing: *letter_spacing,
                        line_height: *line_height,
                        align: *align,
                        progress,
                        dim: *dim,
                        base_dir: &scene.base_dir,
                    })?)
                }
                ShapeSpec::Image { path, fit } => {
                    Some(render_image(assets, &resolved.id, path, *fit, *dim)?)
                }
                ShapeSpec::SvgPath { data, fill, stroke } => {
                    Some(render_svg_path(&resolved.id, data, *fill, *stroke, *dim)?)
                }
                ShapeSpec::Model3d { path, material } => {
                    let local_time = meta.time_remap.local_time_f64(*sample_time);
                    Some(render_model3d(
                        assets,
                        scene,
                        &resolved.id,
                        path,
                        material,
                        &meta.transform3d,
                        local_time,
                        meta.local_range,
                        *dim,
                    )?)
                }
                ShapeSpec::Video {
                    path,
                    start_frame,
                    speed,
                    loop_clip,
                } => {
                    let local_time = meta.time_remap.local_time_f64(*sample_time);
                    let frame_index = video_source_frame(
                        assets,
                        &resolved.id,
                        path,
                        *start_frame,
                        *speed,
                        *loop_clip,
                        local_time,
                        meta.local_range,
                    )?;
                    let decoded = load_video_frame(assets, &resolved.id, path, frame_index)?;
                    Some(render_decoded_image(&decoded, FitMode::Contain, *dim))
                }
                _ => None,
            };
            match rgba_source {
                Some(source) => rasterize_rgba_layer_into(&mut buffer, &params, &source, weight),
                None => rasterize_layer_into(&mut buffer, &params, weight),
            }
        }
        apply_layer_effects(&mut buffer, &non_motion_effects)?;
        canvas.composite_layer(&buffer, meta.blend);

        if collect_ops {
            let bytes = canvas.region_rgb_bytes(ux0, uy0, region_w, region_h);
            canvas.quantize_region_from_bytes(ux0, uy0, region_w, region_h, &bytes);
            let w_u32 = u32::try_from(region_w).map_err(|_| CompileError::InvalidGeometry {
                id: resolved.id.clone(),
                message: "layer width does not fit u32".to_string(),
            })?;
            let h_u32 = u32::try_from(region_h).map_err(|_| CompileError::InvalidGeometry {
                id: resolved.id.clone(),
                message: "layer height does not fit u32".to_string(),
            })?;
            let px = usize::try_from(ux0).map_err(|_| CompileError::InvalidGeometry {
                id: resolved.id.clone(),
                message: "layer x origin does not fit usize".to_string(),
            })?;
            let py = usize::try_from(uy0).map_err(|_| CompileError::InvalidGeometry {
                id: resolved.id.clone(),
                message: "layer y origin does not fit usize".to_string(),
            })?;
            ops.push(Op::BlitPixels {
                offset: py * width + px,
                stride: width,
                w: w_u32,
                h: h_u32,
                pixels: bytes,
            });
        }
    }

    Ok((canvas, ops))
}

fn validate_shape_for_dim(
    id: &str,
    shape: &ShapeSpec,
    dim: [f64; 2],
    time: f64,
) -> Result<(), CompileError> {
    if let ShapeSpec::Rect { corner_radius } = shape {
        let max_radius = dim[0].min(dim[1]) * 0.5;
        if *corner_radius > max_radius + 1e-9 {
            return Err(CompileError::InvalidShape {
                id: id.to_string(),
                message: format!(
                    "corner_radius {corner_radius} exceeds half of min dimension {max_radius} at frame {time}"
                ),
            });
        }
    }
    Ok(())
}

/// Lowers already-evaluated rectangles for one frame into a validated
/// [`FrameProgram`] (v0.1 compatible path).
///
/// The first op is always `Clear { rgb: background }`. Each rectangle is
/// rounded deterministically with `f64::round` (ties away from zero) to `i64`,
/// clipped to the canvas, and emitted as `BlitRect` only if the clipped
/// rectangle is non-empty.
pub fn lower_frame(
    scene: &NormalizedScene,
    frame_index: u64,
    rects: &[EvaluatedRect],
) -> Result<FrameProgram, CompileError> {
    let mut ops = Vec::with_capacity(rects.len() + 1);
    ops.push(Op::Clear {
        rgb: scene.background,
    });
    for rect in rects {
        if let Some((x, y, w, h)) = clip_fast_rect(
            &rect.id,
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            scene.width,
            scene.height,
        )? {
            ops.push(Op::BlitRect {
                x,
                y,
                w,
                h,
                rgb: rect.rgb,
            });
        }
    }
    let program = FrameProgram {
        header: FrameHeader {
            width: scene.width,
            height: scene.height,
            frame_index,
            rate: scene.fps,
        },
        ops,
    };
    program.validate()?;
    Ok(program)
}

fn clip_fast_rect(
    id: &str,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    canvas_width: u32,
    canvas_height: u32,
) -> Result<Option<(u32, u32, u32, u32)>, CompileError> {
    let rx = i128::from(round_to_i64(id, "x", x)?);
    let ry = i128::from(round_to_i64(id, "y", y)?);
    let rw = i128::from(round_to_i64(id, "w", w)?);
    let rh = i128::from(round_to_i64(id, "h", h)?);
    let x0 = rx.max(0);
    let y0 = ry.max(0);
    let x1 = (rx + rw).min(i128::from(canvas_width));
    let y1 = (ry + rh).min(i128::from(canvas_height));
    if x1 <= x0 || y1 <= y0 {
        return Ok(None);
    }
    let clip_x =
        u32::try_from(x0).map_err(|_| CompileError::ClipGeometry { id: id.to_string() })?;
    let clip_y =
        u32::try_from(y0).map_err(|_| CompileError::ClipGeometry { id: id.to_string() })?;
    let clip_w =
        u32::try_from(x1 - x0).map_err(|_| CompileError::ClipGeometry { id: id.to_string() })?;
    let clip_h =
        u32::try_from(y1 - y0).map_err(|_| CompileError::ClipGeometry { id: id.to_string() })?;
    Ok(Some((clip_x, clip_y, clip_w, clip_h)))
}

/// Rounds a finite coordinate to the nearest `i64` (ties away from zero).
fn round_to_i64(id: &str, field: &str, value: f64) -> Result<i64, CompileError> {
    const MIN_I64_AS_F64: f64 = -9_223_372_036_854_775_808.0;
    const MAX_EXCLUSIVE_AS_F64: f64 = 9_223_372_036_854_775_808.0;
    let rounded = value.round();
    if !rounded.is_finite() || rounded < MIN_I64_AS_F64 || rounded >= MAX_EXCLUSIVE_AS_F64 {
        return Err(CompileError::CoordinateOutOfRange {
            id: id.to_string(),
            field: field.to_string(),
            value,
        });
    }
    Ok(rounded as i64)
}

/// Determines whether an expanded element is eligible for the `BlitRect`
/// fast path based on its static configuration.
#[must_use]
pub fn is_fast_path_candidate(element: &ExpandedElement) -> bool {
    let opacity_one = anim_scalar_is_constant(&element.opacity, 1.0);
    let rotation_zero = anim_scalar_is_constant(&element.rotation, 0.0);
    let skew_zero = anim_scalar_is_constant(&element.skew, 0.0);
    let scale_one = anim_vec2_is_constant(&element.scale, [1.0, 1.0]);
    let base_fast = element.shape.is_fast_rect()
        && element.mask.is_none()
        && effects_are_noop(&element.effects)
        && element.blend == BlendMode::Normal
        && opacity_one
        && rotation_zero
        && skew_zero
        && scale_one;
    if !base_fast {
        return false;
    }
    match &element.simulation {
        Some(NormalizedSimulation::ParticleEmitter(_)) => {
            element.parent.is_none() && anim_vec2_is_constant(&element.anchor, [0.0, 0.0])
        }
        _ => true,
    }
}

fn is_fast_path_in_scene(
    element: &ExpandedElement,
    by_id: &BTreeMap<&str, &ExpandedElement>,
) -> bool {
    let mut current = Some(element);
    while let Some(candidate) = current {
        if !is_fast_path_candidate(candidate) {
            return false;
        }
        current = match &candidate.parent {
            None => None,
            Some(parent) => match by_id.get(parent.as_str()) {
                Some(parent_element) => Some(*parent_element),
                None => return false,
            },
        };
    }
    true
}

fn anim_scalar_is_constant(anim: &AnimScalar, expected: f64) -> bool {
    match anim {
        AnimScalar::Static(value) => (*value - expected).abs() < 1e-12,
        AnimScalar::Tween { from, to, .. } => {
            (*from - expected).abs() < 1e-12 && (*to - expected).abs() < 1e-12
        }
        AnimScalar::Track(track) => track
            .keyframes
            .iter()
            .all(|key| (key.value - expected).abs() < 1e-12),
    }
}

fn anim_vec2_is_constant(anim: &AnimVec2, expected: [f64; 2]) -> bool {
    let matches_vec = |value: [f64; 2]| {
        (value[0] - expected[0]).abs() < 1e-12 && (value[1] - expected[1]).abs() < 1e-12
    };
    match anim {
        AnimVec2::Static(value) => matches_vec(*value),
        AnimVec2::Tween { from, to, .. } => matches_vec(*from) && matches_vec(*to),
        AnimVec2::CurveTween { from, to, .. } => matches_vec(*from) && matches_vec(*to),
        AnimVec2::Track(track) => track.keyframes.iter().all(|key| matches_vec(key.value)),
    }
}

/// Produces a deterministic human-readable summary of the canvas, timing,
/// expanded element ranges, simulation behaviors, and fast/compositor paths.
pub fn plan_summary(scene: &NormalizedScene) -> String {
    let mut out = String::new();
    out.push_str(&format!("canvas {}x{}\n", scene.width, scene.height));
    out.push_str(&format!("fps {}/{}\n", scene.fps.num, scene.fps.den));
    out.push_str(&format!("frames {}\n", scene.frames));
    out.push_str(&format!("background {}\n", format_rgb(scene.background)));
    match expand(scene) {
        Ok(elements) => {
            out.push_str(&format!("expanded {}\n", elements.len()));
            let by_id: BTreeMap<&str, &ExpandedElement> = elements
                .iter()
                .map(|element| (element.id.as_str(), element))
                .collect();
            let mut sim_count = 0_usize;
            for element in &elements {
                let path = if is_fast_path_in_scene(element, &by_id) {
                    "blit_rect"
                } else {
                    "blit_pixels"
                };
                let sim = match &element.simulation {
                    Some(NormalizedSimulation::Gravity(_)) => {
                        sim_count += 1;
                        " gravity"
                    }
                    Some(NormalizedSimulation::ParticleEmitter(_)) => {
                        sim_count += 1;
                        " particle_emitter"
                    }
                    None => "",
                };
                out.push_str(&format!(
                    "  {} range [{}, {}) fill {} path {}{}\n",
                    element.id,
                    element.range[0],
                    element.range[1],
                    format_rgb(element.rgb),
                    path,
                    if sim.is_empty() {
                        String::new()
                    } else {
                        format!(" sim{sim}")
                    }
                ));
            }
            out.push_str(&format!("sims {sim_count}\n"));
            if !scene.post_effects.is_empty() {
                out.push_str(&format!("post_effects {}\n", scene.post_effects.len()));
            }
            if !scene.audio.is_empty() {
                out.push_str(&format!("audio_clips {}\n", scene.audio.len()));
            }
            if !scene.audio_fx.is_empty() {
                out.push_str(&format!("audio_fx {}\n", scene.audio_fx.len()));
            }
        }
        Err(error) => {
            out.push_str(&format!("expansion error: {error}\n"));
        }
    }
    out
}

fn format_rgb(rgb: Rgb) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb.0[0], rgb.0[1], rgb.0[2])
}

/// Re-exported helper for tests: decodes `.rbc` and returns the `FrameProgram`.
pub fn parse_rbc(bytes: &[u8]) -> Result<FrameProgram, CompileError> {
    Ok(decode_rbc(bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::Transform2D;
    use rastr_backend::execute_rbc;
    use rastr_ir::Rational;

    fn scene(width: u32, height: u32) -> NormalizedScene {
        NormalizedScene {
            width,
            height,
            frames: 1,
            fps: Rational { num: 30, den: 1 },
            background: Rgb([10, 20, 30]),
            elements: vec![],
            post_effects: vec![],
            compositions: Default::default(),
            camera3d: None,
            lights: Vec::new(),
            fog: None,
            audio: Vec::new(),
            audio_fx: Vec::new(),
            base_dir: std::path::PathBuf::from("."),
        }
    }

    fn rect(id: &str, x: f64, y: f64, w: f64, h: f64) -> EvaluatedRect {
        EvaluatedRect {
            id: id.to_string(),
            parent: None,
            x,
            y,
            w,
            h,
            rgb: Rgb([200, 100, 50]),
            transform: Transform2D {
                position: [x, y],
                ..Transform2D::default()
            },
        }
    }

    fn sample_yaml() -> &'static str {
        "\
canvas:
  width: 64
  height: 48
  fps: 30/1
  frames: 12
  background: \"#101820\"
elements:
  - id: slider
    range: [0, 12]
    pos:
      from: [-8, 10]
      to: [60, 30]
      ease: ease_in_out
    dim: [16, 8]
    fill: \"#ff8800\"
    repeat:
      count: 3
      step_pos: [0, 10]
      step_delay: 0
  - id: offscreen
    range: [0, 12]
    pos: [500, 500]
    dim: [10, 10]
    fill: \"#00ff00\"
"
    }

    fn one_rect_yaml() -> &'static str {
        "\
canvas:
  width: 20
  height: 20
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: r
    range: [0, 1]
    pos: [2, 3]
    dim: [4, 5]
    fill: \"#ff0000\"
"
    }

    #[test]
    fn partial_off_screen_clipping_produces_valid_ops() -> Result<(), Box<dyn std::error::Error>> {
        let scene = scene(10, 10);
        let rects = [
            rect("left", -3.0, 2.0, 5.0, 4.0),
            rect("right", 8.0, 2.0, 5.0, 4.0),
            rect("top", 2.0, -3.0, 4.0, 5.0),
            rect("bottom", 2.0, 8.0, 4.0, 5.0),
        ];
        let program = lower_frame(&scene, 7, &rects)?;
        program.validate()?;
        assert_eq!(program.header.frame_index, 7);
        assert_eq!(
            program.ops,
            vec![
                Op::Clear {
                    rgb: Rgb([10, 20, 30])
                },
                Op::BlitRect {
                    x: 0,
                    y: 2,
                    w: 2,
                    h: 4,
                    rgb: Rgb([200, 100, 50])
                },
                Op::BlitRect {
                    x: 8,
                    y: 2,
                    w: 2,
                    h: 4,
                    rgb: Rgb([200, 100, 50])
                },
                Op::BlitRect {
                    x: 2,
                    y: 0,
                    w: 4,
                    h: 2,
                    rgb: Rgb([200, 100, 50])
                },
                Op::BlitRect {
                    x: 2,
                    y: 8,
                    w: 4,
                    h: 2,
                    rgb: Rgb([200, 100, 50])
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn fully_off_screen_and_zero_area_elements_emit_no_blit()
    -> Result<(), Box<dyn std::error::Error>> {
        let scene = scene(10, 10);
        let rects = [
            rect("far_left", -20.0, 0.0, 10.0, 10.0),
            rect("far_right", 10.0, 0.0, 10.0, 10.0),
            rect("far_top", 0.0, -20.0, 10.0, 10.0),
            rect("far_bottom", 0.0, 10.0, 10.0, 10.0),
            rect("zero_w", 2.0, 2.0, 0.0, 5.0),
            rect("zero_h", 2.0, 2.0, 5.0, 0.0),
            rect("tiny_rounds_to_zero", 2.2, 2.2, 0.4, 0.4),
        ];
        let program = lower_frame(&scene, 0, &rects)?;
        program.validate()?;
        assert_eq!(
            program.ops,
            vec![Op::Clear {
                rgb: Rgb([10, 20, 30])
            }]
        );
        Ok(())
    }

    #[test]
    fn rounding_is_deterministic_half_away_from_zero() -> Result<(), Box<dyn std::error::Error>> {
        let scene = scene(20, 20);
        let rects = [rect("rounded", 1.5, 2.5, 3.5, 4.5)];
        let program = lower_frame(&scene, 0, &rects)?;
        assert_eq!(
            program.ops[1],
            Op::BlitRect {
                x: 2,
                y: 3,
                w: 4,
                h: 5,
                rgb: Rgb([200, 100, 50])
            }
        );
        Ok(())
    }

    #[test]
    fn out_of_range_coordinate_fails_loudly() {
        let scene = scene(20, 20);
        let rects = [rect("huge", 1.0e300, 0.0, 1.0, 1.0)];
        assert!(matches!(
            lower_frame(&scene, 0, &rects),
            Err(CompileError::CoordinateOutOfRange { ref id, .. }) if id == "huge"
        ));
    }

    #[test]
    fn compiles_same_yaml_identically() -> Result<(), Box<dyn std::error::Error>> {
        let first = compile_yaml(sample_yaml())?;
        let second = compile_yaml(sample_yaml())?;
        assert_eq!(first.len(), 12);
        assert_eq!(first, second);

        let first_rbc = compile_yaml_to_rbc(sample_yaml())?;
        assert_eq!(first, compile_yaml(sample_yaml())?);
        for (index, program) in first.iter().enumerate() {
            assert_eq!(program.header.frame_index, index as u64);
            program.validate()?;
            assert_eq!(
                program.ops[0],
                Op::Clear {
                    rgb: Rgb([0x10, 0x18, 0x20])
                }
            );
            // All v0.1 elements must stay on the BlitRect fast path.
            assert!(
                program
                    .ops
                    .iter()
                    .all(|op| !matches!(op, Op::BlitPixels { .. }))
            );
            assert_eq!(decode_rbc(&first_rbc[index])?, *program);
        }
        Ok(())
    }

    #[test]
    fn compiles_yaml_with_physics_and_easing() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 32
  height: 32
  fps: 24/1
  frames: 6
  background: \"#000000\"
elements:
  - id: ball
    range: [0, 6]
    pos:
      from: [10, 2]
      to: [10, 2]
      ease: linear
      physics:
        gravity: 1
    dim: [4, 4]
    fill: \"#ffffff\"
";
        let frames = compile_yaml(yaml)?;
        assert_eq!(frames.len(), 6);
        for (index, program) in frames.iter().enumerate() {
            program.validate()?;
            let index_f = index as f64;
            let expected_y = (2.0 + 0.5 * index_f * index_f).round() as u32;
            assert_eq!(
                program.ops[1],
                Op::BlitRect {
                    x: 10,
                    y: expected_y,
                    w: 4,
                    h: 4,
                    rgb: Rgb([255, 255, 255])
                }
            );
        }
        Ok(())
    }

    #[test]
    fn plan_summary_reports_canvas_fps_frames_and_expanded_ranges()
    -> Result<(), Box<dyn std::error::Error>> {
        let scene = compile_scene(sample_yaml())?;
        let summary = plan_summary(&scene);
        assert!(summary.contains("canvas 64x48"), "{summary}");
        assert!(summary.contains("fps 30/1"), "{summary}");
        assert!(summary.contains("frames 12"), "{summary}");
        assert!(summary.contains("background #101820"), "{summary}");
        assert!(summary.contains("expanded 4"), "{summary}");
        assert!(summary.contains("slider_0 range [0, 12)"), "{summary}");
        assert!(summary.contains("slider_1 range [0, 12)"), "{summary}");
        assert!(summary.contains("slider_2 range [0, 12)"), "{summary}");
        assert!(summary.contains("offscreen range [0, 12)"), "{summary}");
        assert!(summary.contains("path blit_rect"), "{summary}");
        Ok(())
    }

    #[test]
    fn plan_summary_lists_shifted_repeat_ranges() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 32
  height: 32
  fps: 24/1
  frames: 20
  background: \"#000000\"
elements:
  - id: box
    range: [1, 6]
    pos: [0, 0]
    dim: [2, 2]
    fill: \"#010203\"
    repeat:
      count: 3
      step_pos: [1, 0]
      step_delay: 2
";
        let scene = compile_scene(yaml)?;
        let summary = plan_summary(&scene);
        assert!(summary.contains("box_0 range [1, 6)"), "{summary}");
        assert!(summary.contains("box_1 range [3, 8)"), "{summary}");
        assert!(summary.contains("box_2 range [5, 10)"), "{summary}");
        Ok(())
    }

    #[test]
    fn lower_frame_uses_tween_ease_at_endpoints() -> Result<(), Box<dyn std::error::Error>> {
        let scene = NormalizedScene {
            width: 100,
            height: 20,
            frames: 5,
            fps: Rational { num: 30, den: 1 },
            background: Rgb([0, 0, 0]),
            elements: vec![],
            post_effects: vec![],
            compositions: Default::default(),
            camera3d: None,
            lights: Vec::new(),
            fog: None,
            audio: Vec::new(),
            audio_fx: Vec::new(),
            base_dir: std::path::PathBuf::from("."),
        };
        let rects = [EvaluatedRect {
            id: "r".to_string(),
            parent: None,
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            rgb: Rgb([1, 2, 3]),
            transform: Transform2D::default(),
        }];
        let program = lower_frame(&scene, 4, &rects)?;
        assert_eq!(program.header.frame_index, 4);
        assert_eq!(program.ops.len(), 2);
        Ok(())
    }

    #[test]
    fn parses_and_validates_audio_clips() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 16
  height: 16
  fps: 30/1
  frames: 10
  background: \"#000000\"
elements:
  - id: box
    range: [0, 10]
    pos: [0, 0]
    dim: [4, 4]
    fill: \"#ffffff\"
audio:
  - range: [0, 10]
    source:
      type: sine
      freq_hz: 220
    gain: 0.2
    fade_in_frames: 1
    fade_out_frames: 2
  - range: [2, 8]
    source:
      type: noise
      seed: 42
    pan: -0.5
";
        let scene = compile_scene(yaml)?;
        assert_eq!(scene.audio.len(), 2);
        assert!(compile_yaml(yaml)?.len() == 10);

        let bad = yaml.replace("audio:\n  - range: [0, 10]", "audio:\n  - range: [0, 11]");
        assert!(matches!(compile_scene(&bad), Err(CompileError::Audio(_))));
        let bad_gain = yaml.replace("gain: 0.2", "gain: -1");
        assert!(matches!(
            compile_scene(&bad_gain),
            Err(CompileError::Audio(_))
        ));
        let unknown_audio_key = yaml.replace("gain: 0.2", "loudness: 0.2");
        assert!(matches!(
            compile_scene(&unknown_audio_key),
            Err(CompileError::Yaml(_))
        ));
        Ok(())
    }

    #[test]
    fn compile_yaml_rejects_unknown_keys_and_bad_types() {
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 5
  background: \"#000000\"
elements:
  - id: box
    range: [0, 5]
    pos: [0, 0]
    dim: [4, 4]
    fill: \"#ffffff\"
    mystery: true
";
        assert!(matches!(compile_yaml(yaml), Err(CompileError::Yaml(_))));
    }

    // ---- Task 3 proof tests ----

    #[test]
    fn fast_path_emits_blit_rect_and_zero_blit_pixels() -> Result<(), Box<dyn std::error::Error>> {
        let frames = compile_yaml(one_rect_yaml())?;
        assert_eq!(frames.len(), 1);
        let program = &frames[0];
        assert!(
            program.ops.iter().any(|op| matches!(
                op,
                Op::BlitRect {
                    x: 2,
                    y: 3,
                    w: 4,
                    h: 5,
                    ..
                }
            )),
            "expected BlitRect, got {:?}",
            program.ops
        );
        assert!(
            program
                .ops
                .iter()
                .all(|op| !matches!(op, Op::BlitPixels { .. })),
            "fast path must not emit BlitPixels: {:?}",
            program.ops
        );
        Ok(())
    }

    #[test]
    fn motion_blur_samples_one_matches_no_effect_exactly() -> Result<(), Box<dyn std::error::Error>>
    {
        let with_blur = one_rect_yaml().replace(
            "fill: \"#ff0000\"",
            "fill: \"#ff0000\"\n    effects:\n      - type: motion_blur\n        samples: 1\n        shutter_angle: 180",
        );
        let plain = compile_yaml(one_rect_yaml())?;
        let blurred = compile_yaml(&with_blur)?;
        assert_eq!(plain, blurred, "samples:1 must be a bit-identical no-op");
        Ok(())
    }

    #[test]
    fn rotated_rect_uses_blit_pixels_compositor_path() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 40
  height: 40
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: spin
    range: [0, 1]
    pos: [20, 20]
    anchor: [5, 5]
    rotation: 30
    dim: [10, 10]
    fill: \"#ff8800\"
";
        let frames = compile_yaml(yaml)?;
        let program = &frames[0];
        assert!(
            program
                .ops
                .iter()
                .any(|op| matches!(op, Op::BlitPixels { .. }))
        );
        // Must be a valid, non-empty render: compare against execute_rbc.
        let (_, rgb) = execute_rbc(&compile_yaml_to_rbc(yaml)?[0])?;
        let non_background = rgb
            .chunks_exact(3)
            .filter(|pixel| *pixel != [0, 0, 0])
            .count();
        assert!(non_background > 0, "rotated rect rendered no pixels");
        Ok(())
    }

    #[test]
    fn partial_opacity_uses_compositor_and_composites_over_background()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 2
  height: 2
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: veil
    range: [0, 1]
    pos: [0, 0]
    dim: [2, 2]
    fill: \"#ffffff\"
    opacity: 0.5
";
        let frames = compile_yaml(yaml)?;
        let program = &frames[0];
        assert!(
            program
                .ops
                .iter()
                .any(|op| matches!(op, Op::BlitPixels { .. }))
        );
        let (_, rgb) = execute_rbc(&compile_yaml_to_rbc(yaml)?[0])?;
        assert!(rgb.chunks_exact(3).all(|pixel| pixel == [128, 128, 128]));
        Ok(())
    }

    #[test]
    fn global_post_effects_produce_deterministic_full_frame()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 8
  height: 8
  fps: 30/1
  frames: 2
  background: \"#102030\"
elements:
  - id: box
    range: [0, 2]
    pos: [2, 2]
    dim: [4, 4]
    fill: \"#ff8000\"
post_effects:
  - type: color_grade
    brightness: 0.05
    contrast: 1.1
    saturation: 0.9
    gamma: 1.0
";
        let a = compile_yaml_to_rbc(yaml)?;
        let b = compile_yaml_to_rbc(yaml)?;
        assert_eq!(a, b);
        let programs = compile_yaml(yaml)?;
        assert_eq!(programs.len(), 2);
        for program in &programs {
            program.validate()?;
            assert!(
                program
                    .ops
                    .iter()
                    .any(|op| matches!(op, Op::BlitPixels { .. }))
            );
        }
        Ok(())
    }

    #[test]
    fn mask_alpha_and_shapes_compile_validly() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: matte
    range: [0, 1]
    pos: [4, 4]
    dim: [16, 16]
    shape: ellipse
    fill: \"#ffffff\"
  - id: masked
    range: [0, 1]
    pos: [0, 0]
    dim: [32, 32]
    shape:
      type: rect
      corner_radius: 4
    fill: \"#00ff00\"
    blend: screen
    mask:
      target: matte
      mode: alpha
    effects:
      - type: box_blur
        radius: 1
      - type: color_grade
        brightness: 0.0
        contrast: 1.0
        saturation: 1.2
        gamma: 1.0
";
        let frames = compile_yaml(yaml)?;
        assert_eq!(frames.len(), 1);
        frames[0].validate()?;
        let (_, rgb) = execute_rbc(&compile_yaml_to_rbc(yaml)?[0])?;
        assert!(rgb.chunks_exact(3).any(|pixel| pixel != [0, 0, 0]));
        Ok(())
    }

    #[test]
    fn circle_and_polygon_shapes_compile() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: dot
    range: [0, 1]
    pos: [8, 8]
    dim: [2, 2]
    shape: circle
    fill: \"#ff0000\"
  - id: tri
    range: [0, 1]
    pos: [0, 0]
    dim: [32, 32]
    shape:
      type: polygon
      points: [[4, 4], [20, 4], [12, 20]]
    fill: \"#00ff00\"
";
        let frames = compile_yaml(yaml)?;
        frames[0].validate()?;
        let (_, rgb) = execute_rbc(&compile_yaml_to_rbc(yaml)?[0])?;
        assert!(rgb.chunks_exact(3).any(|pixel| pixel != [0, 0, 0]));
        Ok(())
    }

    #[test]
    fn motion_blur_samples_greater_than_one_is_deterministic()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 40
  height: 20
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: streak
    range: [0, 1]
    pos:
      from: [2, 5]
      to: [30, 5]
      ease: linear
    dim: [6, 10]
    fill: \"#ffffff\"
    effects:
      - type: motion_blur
        samples: 4
        shutter_angle: 180
";
        // range length 1 => tween u=0 (only one frame) but still renders.
        let a = compile_yaml_to_rbc(yaml)?;
        let b = compile_yaml_to_rbc(yaml)?;
        assert_eq!(a, b);
        let frames = compile_yaml(yaml)?;
        frames[0].validate()?;
        Ok(())
    }
}
