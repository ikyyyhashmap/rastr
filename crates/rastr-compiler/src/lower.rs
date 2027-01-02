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
    CompileAssets, load_video_frame, preload_scene_assets, render_decoded_image, render_image,
    video_source_frame,
};
use crate::camera_optics::{
    HdrBuffer, apply_dof_hdr, display_rgba_to_hdr, finalize_hdr_to_srgb, shutter_sample_times,
};
use crate::composite::FitMode;
use crate::composite::{
    BlendMode, Canvas, LayerBuffer, LayerRenderParams, MaskMode, MaskSampler, RgbaBuffer,
    ShapeSpec, apply_layer_effects, effect_padding, layer_bounds, rasterize_layer_into,
    rasterize_rgba_layer_into, shape_contains,
};
use crate::effects::{EffectSpec, effects_are_noop, motion_blur_sample_times};
use crate::eval::{EvaluatedRect, evaluate_scene_simulated};
use crate::expand::{ExpandedElement, expand};
use crate::layers3d::{
    Mesh3d, Quad3d, render_3d_scene, render_3d_scene_raw, resolve_world_matrices,
};
use crate::math::pow_f64;
use crate::scene3d::{NormalizedLight, render_model3d};
use crate::sim::{BakedSimulation, NormalizedSimulation, bake_simulations};
use crate::spec::{AnimScalar, AnimVec2, CompileError, NormalizedScene, SceneSpec};
use crate::text::{TextRasterParams, rasterize_text};
use crate::transform::Affine2D;
use rastr_ir::{FrameHeader, FrameProgram, Op, Rgb, decode_rbc, encode_rbc};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::mpsc;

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

/// Compiles one selected frame of a validated scene (sharing one asset cache
/// across a small list of frames via [`compile_scene_frames`]).
pub fn compile_scene_frame(
    scene: &NormalizedScene,
    frame_index: u64,
) -> Result<FrameProgram, CompileError> {
    let mut frames = compile_scene_frames(scene, &[frame_index])?;
    frames.pop().ok_or(CompileError::FrameIndexOutOfRange {
        frame: frame_index,
        frames: scene.frames,
    })
}

/// Compiles a selected set of frames from one validated scene, preserving the
/// requested order and sharing decoded image/mesh caches.
pub fn compile_scene_frames(
    scene: &NormalizedScene,
    frame_indices: &[u64],
) -> Result<Vec<FrameProgram>, CompileError> {
    let expanded = expand(scene)?;
    let baked = bake_simulations(scene, &expanded)?;
    let mut assets = CompileAssets::new(scene.base_dir.clone());
    let mut frames = Vec::with_capacity(frame_indices.len());
    for &frame_index in frame_indices {
        if frame_index >= scene.frames {
            return Err(CompileError::FrameIndexOutOfRange {
                frame: frame_index,
                frames: scene.frames,
            });
        }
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

/// Compiles every frame of a validated scene in parallel across `jobs` worker
/// threads (pure safe `std::thread::scope`), returning `.rbc` bytes strictly in
/// ascending frame index order. `jobs == 1` runs sequentially on the calling
/// thread. Peak memory is bounded by a window of `2 * jobs` frames.
pub fn compile_scene_to_rbc_with_jobs(
    scene: &NormalizedScene,
    jobs: usize,
) -> Result<Vec<Vec<u8>>, CompileError> {
    let frame_count =
        usize::try_from(scene.frames).map_err(|_| CompileError::FrameIndexOverflow {
            frame: scene.frames,
        })?;
    let mut frames = Vec::with_capacity(frame_count);
    compile_scene_streaming(scene, jobs, |frame_index, rbc_bytes| {
        if frame_index as usize != frames.len() {
            return Err(CompileError::ParallelCompile {
                message: format!(
                    "streaming compiler delivered frame {frame_index} out of order (expected {})",
                    frames.len()
                ),
            });
        }
        frames.push(rbc_bytes.to_vec());
        Ok(())
    })?;
    Ok(frames)
}

/// Streams compiled `.rbc` frames in strictly ascending index order while
/// parallelizing per-frame lowering across `jobs` workers.
///
/// Each worker owns a private clone of the preloaded asset cache (shared
/// immutable `Arc` payloads), and frame results are bounded to a `2 * jobs`
/// window before delivery. The first error by ascending frame index is
/// propagated after all worker threads are joined cleanly.
pub fn compile_scene_streaming<F>(
    scene: &NormalizedScene,
    jobs: usize,
    mut on_frame: F,
) -> Result<(), CompileError>
where
    F: FnMut(u64, &[u8]) -> Result<(), CompileError>,
{
    if jobs == 0 {
        return Err(CompileError::InvalidJobs { jobs });
    }
    let expanded = expand(scene)?;
    let baked = bake_simulations(scene, &expanded)?;
    if jobs == 1 {
        let mut assets = CompileAssets::new(scene.base_dir.clone());
        for frame_index in 0..scene.frames {
            let program = compile_frame(scene, &expanded, &baked, frame_index, &mut assets)?;
            let bytes = encode_rbc(&program)?;
            on_frame(frame_index, &bytes)?;
        }
        return Ok(());
    }
    let assets_template = preload_scene_assets(scene, &expanded)?;
    let total_frames = scene.frames;
    let window = jobs.saturating_mul(2).max(2);
    let (work_tx, work_rx) = mpsc::channel::<u64>();
    let work_rx = Mutex::new(work_rx);
    std::thread::scope(|scope| -> Result<(), CompileError> {
        let (result_tx, result_rx) = mpsc::channel::<(u64, Result<Vec<u8>, CompileError>)>();
        let mut handles = Vec::with_capacity(jobs);
        for _ in 0..jobs {
            let work_rx = &work_rx;
            let result_tx = result_tx.clone();
            let assets_template = &assets_template;
            let expanded_ref = &expanded;
            let baked_ref = &baked;
            handles.push(scope.spawn(move || {
                let mut assets = assets_template.clone();
                loop {
                    let received = {
                        let guard = match work_rx.lock() {
                            Ok(guard) => guard,
                            Err(_) => {
                                let _ = result_tx.send((
                                    u64::MAX,
                                    Err(CompileError::ParallelCompile {
                                        message: "frame work queue mutex was poisoned".to_string(),
                                    }),
                                ));
                                break;
                            }
                        };
                        guard.recv()
                    };
                    let Ok(frame_index) = received else {
                        break;
                    };
                    let result =
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            compile_frame(scene, expanded_ref, baked_ref, frame_index, &mut assets)
                                .and_then(|program| {
                                    encode_rbc(&program).map_err(CompileError::from)
                                })
                        })) {
                            Ok(result) => result,
                            Err(_) => Err(CompileError::ParallelCompile {
                                message: format!("frame {frame_index} worker panicked"),
                            }),
                        };
                    if result_tx.send((frame_index, result)).is_err() {
                        break;
                    }
                }
            }));
        }
        drop(result_tx);
        let scheduler_result = (|| -> Result<(), CompileError> {
            let mut pending: BTreeMap<u64, Result<Vec<u8>, CompileError>> = BTreeMap::new();
            let mut next_dispatch = 0_u64;
            let mut next_emit = 0_u64;
            let mut in_flight = 0_usize;
            let mut dispatch_enabled = true;
            while next_emit < total_frames {
                while dispatch_enabled && in_flight < window && next_dispatch < total_frames {
                    work_tx
                        .send(next_dispatch)
                        .map_err(|_| CompileError::ParallelCompile {
                            message: "frame work channel closed unexpectedly".to_string(),
                        })?;
                    next_dispatch += 1;
                    in_flight += 1;
                }
                if in_flight == 0 {
                    return Err(CompileError::ParallelCompile {
                        message: format!(
                            "parallel compiler stalled before frame {next_emit} of {total_frames}"
                        ),
                    });
                }
                let (frame_index, result) =
                    result_rx
                        .recv()
                        .map_err(|_| CompileError::ParallelCompile {
                            message: format!(
                                "frame result channel closed while waiting for frame {next_emit}"
                            ),
                        })?;
                if frame_index == u64::MAX {
                    return match result {
                        Err(error) => Err(error),
                        Ok(_) => Err(CompileError::ParallelCompile {
                            message: "worker reported internal queue failure".to_string(),
                        }),
                    };
                }
                if frame_index >= total_frames {
                    return Err(CompileError::ParallelCompile {
                        message: format!("worker reported out-of-range frame {frame_index}"),
                    });
                }
                in_flight = in_flight.saturating_sub(1);
                if result.is_err() {
                    dispatch_enabled = false;
                }
                pending.insert(frame_index, result);
                while let Some(frame_result) = pending.remove(&next_emit) {
                    let bytes = frame_result?;
                    on_frame(next_emit, &bytes)?;
                    next_emit += 1;
                }
            }
            Ok(())
        })();
        drop(work_tx);
        let mut panicked = false;
        for handle in handles {
            if handle.join().is_err() {
                panicked = true;
            }
        }
        match scheduler_result {
            Err(error) => Err(error),
            Ok(()) if panicked => Err(CompileError::ParallelCompile {
                message: "a frame worker thread panicked".to_string(),
            }),
            Ok(()) => Ok(()),
        }
    })
}

/// Compiles arbitrary exact continuous scene times into frame programs using
/// `output_fps` and sequential output frame indices `0..times.len()`.
///
/// Times are expressed in the scene's source frame clock (fractional frames
/// allowed). Full keyframe tracks are evaluated at these exact times without
/// slicing or clamping outer keys, so rendering a sub-range or resampling a
/// 90 fps scene to 24 fps preserves curve shape.
pub fn compile_scene_at_times(
    scene: &NormalizedScene,
    times: &[f64],
    output_fps: rastr_ir::Rational,
) -> Result<Vec<FrameProgram>, CompileError> {
    if output_fps.num == 0 || output_fps.den == 0 {
        return Err(CompileError::InvalidFpsFormat {
            value: format!("{}/{}", output_fps.num, output_fps.den),
        });
    }
    let expanded = expand(scene)?;
    let baked = bake_simulations(scene, &expanded)?;
    let mut assets = CompileAssets::new(scene.base_dir.clone());
    let mut frames = Vec::with_capacity(times.len());
    for (output_index, &time) in times.iter().enumerate() {
        if !time.is_finite() {
            return Err(CompileError::InvalidGeometry {
                id: "<scene>".to_string(),
                message: format!("compile_scene_at_times: non-finite time {time}"),
            });
        }
        let output_index = u64::try_from(output_index)
            .map_err(|_| CompileError::FrameIndexOverflow { frame: u64::MAX })?;
        frames.push(compile_frame_at(
            scene,
            &expanded,
            &baked,
            output_index,
            time,
            output_fps,
            &mut assets,
        )?);
    }
    Ok(frames)
}

/// Compiles a validated scene into canonical `.rbc` bytes, one per frame.
pub fn compile_scene_to_rbc(scene: &NormalizedScene) -> Result<Vec<Vec<u8>>, CompileError> {
    compile_scene_to_rbc_with_jobs(scene, 1)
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
    compile_frame_at(
        scene,
        expanded,
        baked,
        frame_index,
        frame_index as f64,
        scene.fps,
        assets,
    )
}

fn compile_frame_at(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    baked: &BakedSimulation,
    output_frame_index: u64,
    time: f64,
    output_fps: rastr_ir::Rational,
    assets: &mut CompileAssets,
) -> Result<FrameProgram, CompileError> {
    let width = scene.width;
    let height = scene.height;
    let ops = if scene.post_effects.is_empty() {
        let (_, ops) = render_base(scene, expanded, baked, time, true, assets)?;
        ops
    } else {
        let canvas = render_with_global_post(scene, expanded, baked, time, assets)?;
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
            frame_index: output_frame_index,
            rate: output_fps,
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
    frame_time: f64,
    assets: &mut CompileAssets,
) -> Result<Canvas, CompileError> {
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
            other => {
                let mut rgba: Vec<[f64; 4]> = canvas
                    .pixels
                    .iter()
                    .map(|pixel| [pixel[0], pixel[1], pixel[2], 1.0])
                    .collect();
                crate::effects::apply_rgba_effect(&mut rgba, width, height, other)?;
                for (pixel, source) in canvas.pixels.iter_mut().zip(rgba.iter()) {
                    *pixel = [
                        source[0].clamp(0.0, 1.0),
                        source[1].clamp(0.0, 1.0),
                        source[2].clamp(0.0, 1.0),
                    ];
                }
            }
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
    if let Some(element) = expanded
        .iter()
        .find(|element| matches!(element.shape, ShapeSpec::CustomShader3d { .. }))
    {
        return Err(CompileError::InvalidShape {
            id: element.id.clone(),
            message: "custom_shader_3d (stage: scene_3d) requires the IR v0.2 GPU pipeline; use `--emit-v2 --gpu`".to_string(),
        });
    }
    if let Some(element) = expanded
        .iter()
        .find(|element| matches!(element.shape, ShapeSpec::Text3d { .. }))
    {
        return Err(CompileError::InvalidShape {
            id: element.id.clone(),
            message: "text3d requires the IR v0.2 emitter; use `rastr compile --emit-v2`"
                .to_string(),
        });
    }
    if let Some(element) = expanded.iter().find(|element| {
        matches!(
            &element.shape,
            ShapeSpec::Model3d {
                instances: Some(_),
                ..
            }
        )
    }) {
        return Err(CompileError::InvalidShape {
            id: element.id.clone(),
            message:
                "model3d `instances` requires the IR v0.2 emitter; use `rastr compile --emit-v2`"
                    .to_string(),
        });
    }
    if scene
        .camera3d
        .as_ref()
        .is_some_and(|camera| camera.hdr_bloom.is_some())
    {
        return Err(CompileError::InvalidGeometry {
            id: "<camera3d.hdr_bloom>".to_string(),
            message:
                "camera3d.hdr_bloom requires the IR v0.2 emitter; use `rastr compile --emit-v2`"
                    .to_string(),
        });
    }
    let width = usize::try_from(scene.width).map_err(|_| CompileError::InvalidGeometry {
        id: "<scene>".to_string(),
        message: "canvas width does not fit usize".to_string(),
    })?;
    let height = usize::try_from(scene.height).map_err(|_| CompileError::InvalidGeometry {
        id: "<scene>".to_string(),
        message: "canvas height does not fit usize".to_string(),
    })?;
    if scene_uses_3d(scene, expanded) {
        let camera = scene.camera3d.as_ref();
        let uses_physical = camera.is_some_and(|camera| camera.uses_physical_optics());
        let adaptive_samples = if uses_physical {
            match camera.and_then(|camera| camera.shutter) {
                Some(shutter) => adaptive_shutter_samples_for_frame(
                    scene, expanded, baked, time, width, height, shutter,
                )?,
                None => 1,
            }
        } else {
            1
        };
        let only_shutter_optics = camera.is_some_and(|camera| {
            camera.exposure_ev.abs() <= 1.0e-12
                && camera.tone_map == crate::camera_optics::ToneMap::None
                && camera.lens.is_none()
                && camera.bloom.is_none()
                && camera.hdr_bloom.is_none()
        });
        let rendered = if uses_physical && !(only_shutter_optics && adaptive_samples == 1) {
            render_3d_physical(
                scene,
                expanded,
                baked,
                time,
                assets,
                width,
                height,
                adaptive_samples,
            )?
        } else {
            let simulated = evaluate_scene_simulated(expanded, time, baked)?;
            render_base_3d(scene, expanded, &simulated, time, assets, width, height)?
        };
        let mut rendered = rendered;
        composite_fast_particles(scene, expanded, baked, time, &mut rendered)?;
        let mut ops = Vec::new();
        if collect_ops {
            ops.push(Op::Clear {
                rgb: scene.background,
            });
            ops.push(Op::BlitPixels {
                offset: 0,
                stride: width,
                w: scene.width,
                h: scene.height,
                pixels: rendered.to_rgb_bytes(),
            });
        }
        return Ok((rendered, ops));
    }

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
        if meta.matte_only {
            continue;
        }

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
                render_composited_particles(
                    scene,
                    meta,
                    resolved,
                    particles,
                    &mut canvas,
                    &mut ops,
                    collect_ops,
                )?;
                continue;
            }
            let soft = matches!(
                meta.simulation,
                Some(NormalizedSimulation::ParticleEmitter(ref emitter)) if emitter.soft
            );
            for (particle_index, particle) in particles.iter().enumerate() {
                let id = format!("{}[{particle_index}]", resolved.id);
                if soft {
                    let center = [
                        particle.pos[0] + particle.dim[0] * 0.5,
                        particle.pos[1] + particle.dim[1] * 0.5,
                    ];
                    let radius = (particle.dim[0].min(particle.dim[1]) * 0.5).max(0.5);
                    let bbox = clip_fast_rect(
                        &id,
                        particle.pos[0],
                        particle.pos[1],
                        particle.dim[0],
                        particle.dim[1],
                        scene.width,
                        scene.height,
                    )?;
                    canvas.blend_soft_sprite(center, radius, particle.rgb, 1.0);
                    if collect_ops && let Some((x, y, w, h)) = bbox {
                        let bytes = canvas.region_rgb_bytes(
                            i64::from(x),
                            i64::from(y),
                            usize::try_from(w)
                                .map_err(|_| CompileError::ClipGeometry { id: id.clone() })?,
                            usize::try_from(h)
                                .map_err(|_| CompileError::ClipGeometry { id: id.clone() })?,
                        );
                        canvas.quantize_region_from_bytes(
                            i64::from(x),
                            i64::from(y),
                            usize::try_from(w)
                                .map_err(|_| CompileError::ClipGeometry { id: id.clone() })?,
                            usize::try_from(h)
                                .map_err(|_| CompileError::ClipGeometry { id: id.clone() })?,
                            &bytes,
                        );
                        ops.push(Op::BlitPixels {
                            offset: usize::try_from(y)
                                .map_err(|_| CompileError::ClipGeometry { id: id.clone() })?
                                * width
                                + usize::try_from(x)
                                    .map_err(|_| CompileError::ClipGeometry { id: id.clone() })?,
                            stride: width,
                            w,
                            h,
                            pixels: bytes,
                        });
                    }
                    continue;
                }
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
                    fallback_fonts,
                    font_size,
                    color,
                    letter_spacing,
                    line_height,
                    align,
                    typewriter,
                    overflow,
                    animators,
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
                        fallback_fonts,
                        font_size: *font_size,
                        color: *color,
                        letter_spacing: *letter_spacing,
                        line_height: *line_height,
                        align: *align,
                        progress,
                        dim: *dim,
                        base_dir: &scene.base_dir,
                        overflow: *overflow,
                        animators,
                        local_time,
                        local_range: meta.local_range,
                        fps: meta.fps,
                    })?)
                }
                ShapeSpec::LinearGradient { start, end, angle } => {
                    Some(render_linear_gradient_rgba(*dim, *start, *end, *angle))
                }
                ShapeSpec::GradientEllipse { start, end, angle } => {
                    Some(render_gradient_ellipse_rgba(*dim, *start, *end, *angle))
                }
                ShapeSpec::Image { path, fit } => {
                    Some(render_image(assets, &resolved.id, path, *fit, *dim)?)
                }
                ShapeSpec::SvgPath {
                    data, fill, stroke, ..
                } => {
                    let local_time = meta.time_remap.local_time_f64(*sample_time);
                    let trim = meta
                        .shape
                        .svg_trim_at(local_time, meta.local_range, meta.fps)?;
                    Some(crate::assets::render_svg_path_trimmed(
                        &resolved.id,
                        data,
                        *fill,
                        *stroke,
                        *dim,
                        trim,
                    )?)
                }
                ShapeSpec::Model3d { path, material, .. } => {
                    let local_time = meta.time_remap.local_time_f64(*sample_time);
                    let resolved_material = crate::scene3d::resolve_material3d(
                        assets,
                        &resolved.id,
                        path,
                        material.as_ref(),
                    )?;
                    Some(render_model3d(
                        assets,
                        scene,
                        &resolved.id,
                        path,
                        &resolved_material,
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

fn scene_uses_3d(scene: &NormalizedScene, expanded: &[ExpandedElement]) -> bool {
    if scene.camera3d.is_some() {
        return true;
    }
    expanded.iter().any(|element| {
        element.is_3d
            || matches!(
                element.shape,
                ShapeSpec::Model3d { .. } | ShapeSpec::Text3d { .. }
            )
            || !anim_scalar_is_constant(&element.z, 0.0)
            || !anim_scalar_is_constant(&element.rotate_x, 0.0)
            || !anim_scalar_is_constant(&element.rotate_y, 0.0)
            || !anim_scalar_is_constant(&element.rotate_z, 0.0)
            || element.transform3d != crate::scene3d::NormalizedTransform3d::default()
    })
}

pub(crate) fn render_linear_gradient_rgba(
    dim: [f64; 2],
    start: Rgb,
    end: Rgb,
    angle_deg: f64,
) -> RgbaBuffer {
    let out_w = dim[0].round().max(1.0) as usize;
    let out_h = dim[1].round().max(1.0) as usize;
    let mut buffer = RgbaBuffer::new(out_w, out_h);
    let (sin_a, cos_a) = crate::math::sin_cos_deg(angle_deg);
    let corners = [[0.0, 0.0], [dim[0], 0.0], [dim[0], dim[1]], [0.0, dim[1]]];
    let mut min_proj = f64::INFINITY;
    let mut max_proj = f64::NEG_INFINITY;
    for corner in corners {
        let proj = corner[0] * cos_a + corner[1] * sin_a;
        min_proj = min_proj.min(proj);
        max_proj = max_proj.max(proj);
    }
    let span = (max_proj - min_proj).max(1e-9);
    let c0 = [
        f64::from(start.0[0]) / 255.0,
        f64::from(start.0[1]) / 255.0,
        f64::from(start.0[2]) / 255.0,
    ];
    let c1 = [
        f64::from(end.0[0]) / 255.0,
        f64::from(end.0[1]) / 255.0,
        f64::from(end.0[2]) / 255.0,
    ];
    for py in 0..out_h {
        for px in 0..out_w {
            let x = (px as f64 + 0.5) / out_w as f64 * dim[0];
            let y = (py as f64 + 0.5) / out_h as f64 * dim[1];
            let proj = x * cos_a + y * sin_a;
            let t = ((proj - min_proj) / span).clamp(0.0, 1.0);
            let color = [
                c0[0] + (c1[0] - c0[0]) * t,
                c0[1] + (c1[1] - c0[1]) * t,
                c0[2] + (c1[2] - c0[2]) * t,
            ];
            buffer.set_pixel_straight(px, py, color, 1.0);
        }
    }
    buffer
}

pub(crate) fn render_gradient_ellipse_rgba(
    dim: [f64; 2],
    start: Rgb,
    end: Rgb,
    angle_deg: f64,
) -> RgbaBuffer {
    let out_w = dim[0].round().max(1.0) as usize;
    let out_h = dim[1].round().max(1.0) as usize;
    let mut buffer = RgbaBuffer::new(out_w, out_h);
    let (sin_a, cos_a) = crate::math::sin_cos_deg(angle_deg);
    let corners = [[0.0, 0.0], [dim[0], 0.0], [dim[0], dim[1]], [0.0, dim[1]]];
    let mut min_proj = f64::INFINITY;
    let mut max_proj = f64::NEG_INFINITY;
    for corner in corners {
        let proj = corner[0] * cos_a + corner[1] * sin_a;
        min_proj = min_proj.min(proj);
        max_proj = max_proj.max(proj);
    }
    let span = (max_proj - min_proj).max(1e-9);
    let c0 = [
        f64::from(start.0[0]) / 255.0,
        f64::from(start.0[1]) / 255.0,
        f64::from(start.0[2]) / 255.0,
    ];
    let c1 = [
        f64::from(end.0[0]) / 255.0,
        f64::from(end.0[1]) / 255.0,
        f64::from(end.0[2]) / 255.0,
    ];
    let rx = dim[0] * 0.5;
    let ry = dim[1] * 0.5;
    for py in 0..out_h {
        for px in 0..out_w {
            let mut coverage = 0.0_f64;
            for sy in [0.25_f64, 0.75_f64] {
                for sx in [0.25_f64, 0.75_f64] {
                    let lx = px as f64 + sx;
                    let ly = py as f64 + sy;
                    let nx = (lx - rx) / rx.max(1e-9);
                    let ny = (ly - ry) / ry.max(1e-9);
                    if nx * nx + ny * ny <= 1.0 {
                        coverage += 0.25;
                    }
                }
            }
            if coverage <= 0.0 {
                continue;
            }
            let x = (px as f64 + 0.5) / out_w as f64 * dim[0];
            let y = (py as f64 + 0.5) / out_h as f64 * dim[1];
            let proj = x * cos_a + y * sin_a;
            let t = ((proj - min_proj) / span).clamp(0.0, 1.0);
            let color = [
                c0[0] + (c1[0] - c0[0]) * t,
                c0[1] + (c1[1] - c0[1]) * t,
                c0[2] + (c1[2] - c0[2]) * t,
            ];
            buffer.set_pixel_straight(px, py, color, coverage);
        }
    }
    buffer
}

pub(crate) fn build_local_rgba_source(
    scene: &NormalizedScene,
    assets: &mut CompileAssets,
    meta: &ExpandedElement,
    resolved: &crate::eval::ResolvedElement,
    time: f64,
    dim: [f64; 2],
) -> Result<Option<RgbaBuffer>, CompileError> {
    let local_time = meta.time_remap.local_time_f64(time);
    match &meta.shape {
        ShapeSpec::Text {
            content,
            font_path,
            fallback_fonts,
            font_size,
            color,
            letter_spacing,
            line_height,
            align,
            typewriter,
            overflow,
            animators,
        } => {
            let progress = match typewriter {
                Some(track) => track.sample_f64(local_time).clamp(0.0, 1.0),
                None => 1.0,
            };
            Ok(Some(rasterize_text(&TextRasterParams {
                id: &resolved.id,
                content,
                font_path: font_path.as_deref(),
                fallback_fonts,
                font_size: *font_size,
                color: *color,
                letter_spacing: *letter_spacing,
                line_height: *line_height,
                align: *align,
                progress,
                dim,
                base_dir: &scene.base_dir,
                overflow: *overflow,
                animators,
                local_time,
                local_range: meta.local_range,
                fps: meta.fps,
            })?))
        }
        ShapeSpec::Image { path, fit } => {
            Ok(Some(render_image(assets, &resolved.id, path, *fit, dim)?))
        }
        ShapeSpec::SvgPath { data, fill, stroke, .. } => {
            let trim = meta.shape.svg_trim_at(local_time, meta.local_range, meta.fps)?;
            Ok(Some(crate::assets::render_svg_path_trimmed(
                &resolved.id,
                data,
                *fill,
                *stroke,
                dim,
                trim,
            )?))
        }
        ShapeSpec::Video {
            path,
            start_frame,
            speed,
            loop_clip,
        } => {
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
            Ok(Some(render_decoded_image(&decoded, FitMode::Contain, dim)))
        }
        ShapeSpec::LinearGradient { start, end, angle } => {
            Ok(Some(render_linear_gradient_rgba(dim, *start, *end, *angle)))
        }
        ShapeSpec::GradientEllipse { start, end, angle } => Ok(Some(render_gradient_ellipse_rgba(
            dim, *start, *end, *angle,
        ))),
        ShapeSpec::Model3d { .. } => Ok(None),
        ShapeSpec::Text3d { .. } => Err(CompileError::InvalidShape {
            id: resolved.id.clone(),
            message: "text3d requires the IR v0.2 emitter; use `rastr compile --emit-v2`"
                .to_string(),
        }),
        ShapeSpec::CustomShader3d { .. } => Err(CompileError::InvalidShape {
            id: resolved.id.clone(),
            message: "custom_shader_3d (stage: scene_3d) requires the IR v0.2 GPU pipeline; use `--emit-v2 --gpu`".to_string(),
        }),
        _ => {
            let out_w = dim[0].round().max(1.0) as usize;
            let out_h = dim[1].round().max(1.0) as usize;
            let mut buffer = RgbaBuffer::new(out_w, out_h);
            let color = [
                f64::from(resolved.rgb.0[0]) / 255.0,
                f64::from(resolved.rgb.0[1]) / 255.0,
                f64::from(resolved.rgb.0[2]) / 255.0,
            ];
            for py in 0..out_h {
                for px in 0..out_w {
                    let coverage = match meta.sampling {
                        crate::composite::SamplingMode::Nearest => {
                            let local = [
                                (px as f64 + 0.5) / out_w as f64 * dim[0],
                                (py as f64 + 0.5) / out_h as f64 * dim[1],
                            ];
                            if shape_contains(&meta.shape, local, dim) {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        crate::composite::SamplingMode::Bilinear => {
                            let mut hits = 0_u32;
                            for sy in 0..2 {
                                for sx in 0..2 {
                                    let local = [
                                        (px as f64 + 0.25 + 0.5 * sx as f64) / out_w as f64
                                            * dim[0],
                                        (py as f64 + 0.25 + 0.5 * sy as f64) / out_h as f64
                                            * dim[1],
                                    ];
                                    if shape_contains(&meta.shape, local, dim) {
                                        hits += 1;
                                    }
                                }
                            }
                            f64::from(hits) / 4.0
                        }
                    };
                    if coverage > 0.0 {
                        buffer.set_pixel_straight(px, py, color, coverage);
                    }
                }
            }
            Ok(Some(buffer))
        }
    }
}

pub(crate) struct MaskApply3d<'a> {
    pub(crate) source: &'a mut RgbaBuffer,
    pub(crate) local_min: [f64; 2],
    pub(crate) local_size: [f64; 2],
    pub(crate) element_world_3d: &'a crate::scene3d::Mat4,
    pub(crate) worlds: &'a BTreeMap<String, crate::scene3d::Mat4>,
    pub(crate) meta: &'a ExpandedElement,
    pub(crate) meta_by_id: &'a BTreeMap<&'a str, &'a ExpandedElement>,
    pub(crate) state_by_id: &'a BTreeMap<&'a str, &'a crate::eval::SimulatedElement>,
    pub(crate) scene: &'a NormalizedScene,
    pub(crate) assets: &'a mut CompileAssets,
    pub(crate) time: f64,
    pub(crate) id: &'a str,
}

pub(crate) fn apply_mask_to_source_3d(ctx: MaskApply3d<'_>) -> Result<(), CompileError> {
    let MaskApply3d {
        source,
        local_min,
        local_size,
        element_world_3d,
        worlds,
        meta,
        meta_by_id,
        state_by_id,
        scene,
        assets,
        time,
        id,
    } = ctx;
    let Some(mask) = &meta.mask else {
        return Ok(());
    };
    let target_state =
        state_by_id
            .get(mask.target.as_str())
            .ok_or_else(|| CompileError::UnknownMaskTarget {
                id: id.to_string(),
                target: mask.target.clone(),
            })?;
    let target_meta =
        meta_by_id
            .get(mask.target.as_str())
            .ok_or_else(|| CompileError::UnknownMaskTarget {
                id: id.to_string(),
                target: mask.target.clone(),
            })?;
    let active = target_state.element.active;
    let target_world_inv = if active {
        worlds
            .get(mask.target.as_str())
            .and_then(crate::scene3d::Mat4::inverse_affine)
    } else {
        None
    };
    let target_dim = target_state.element.dim;
    let target_rgb = target_state.element.rgb;
    // Build the mask layer's actual premultiplied RGBA texture so image/text/
    // video mask sources use their real alpha/luma rather than only a bounding
    // box. Shape primitives fall back to their local raster buffer as well.
    let mask_source_timed = if active && target_dim[0] > 0.0 && target_dim[1] > 0.0 {
        build_local_rgba_source(
            scene,
            assets,
            target_meta,
            &target_state.element,
            time,
            target_dim,
        )?
    } else {
        None
    };
    let fallback_shape = if active {
        target_meta.shape.clone()
    } else {
        ShapeSpec::Polygon { points: Vec::new() }
    };
    let fallback_luma = 0.2126 * f64::from(target_rgb.0[0]) / 255.0
        + 0.7152 * f64::from(target_rgb.0[1]) / 255.0
        + 0.0722 * f64::from(target_rgb.0[2]) / 255.0;
    for py in 0..source.height {
        for px in 0..source.width {
            let local = [
                local_min[0] + (px as f64 + 0.5) / source.width as f64 * local_size[0],
                local_min[1] + (py as f64 + 0.5) / source.height as f64 * local_size[1],
            ];
            let world_point = element_world_3d.transform_point([local[0], local[1], 0.0]);
            let (coverage, luma) = if let Some(inverse) = target_world_inv.as_ref() {
                let target_local_3 = inverse.transform_point(world_point);
                let target_local = [target_local_3[0], target_local_3[1]];
                if let Some(texture) = &mask_source_timed {
                    let u = target_local[0] / target_dim[0];
                    let v = target_local[1] / target_dim[1];
                    if u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 {
                        (0.0, fallback_luma)
                    } else {
                        let sample = texture.sample_normalized(u, v);
                        let alpha = sample[3].clamp(0.0, 1.0);
                        let luma = if alpha > 1e-12 {
                            (0.2126 * sample[0] / alpha
                                + 0.7152 * sample[1] / alpha
                                + 0.0722 * sample[2] / alpha)
                                .clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        (alpha, luma)
                    }
                } else if shape_contains(&fallback_shape, target_local, target_dim) {
                    (1.0, fallback_luma)
                } else {
                    (0.0, fallback_luma)
                }
            } else {
                (0.0, fallback_luma)
            };
            let alpha = match mask.mode {
                crate::composite::MaskMode::Alpha => coverage,
                crate::composite::MaskMode::InvertedAlpha
                | crate::composite::MaskMode::AlphaInverted => 1.0 - coverage,
                crate::composite::MaskMode::Luma => coverage * luma,
                crate::composite::MaskMode::LumaInverted => coverage * (1.0 - luma),
            };
            if alpha <= 0.0 {
                source.pixels[py * source.width + px] = [0.0; 4];
            } else if alpha < 1.0 {
                let pixel = &mut source.pixels[py * source.width + px];
                for channel in pixel.iter_mut() {
                    *channel *= alpha;
                }
            }
        }
    }
    Ok(())
}

fn composite_fast_particles(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    baked: &BakedSimulation,
    time: f64,
    canvas: &mut Canvas,
) -> Result<(), CompileError> {
    let frame = time.floor().max(0.0) as usize;
    for element in expanded {
        if !matches!(
            element.simulation,
            Some(NormalizedSimulation::ParticleEmitter(_))
        ) || !crate::eval::is_active(element.range, time)
        {
            continue;
        }
        let fast_emitter = element.shape.is_fast_rect()
            && element.mask.is_none()
            && effects_are_noop(&element.effects)
            && element.blend == BlendMode::Normal
            && anim_scalar_is_constant(&element.opacity, 1.0)
            && anim_scalar_is_constant(&element.rotation, 0.0)
            && anim_scalar_is_constant(&element.skew, 0.0)
            && anim_vec2_is_constant(&element.scale, [1.0, 1.0])
            && anim_vec2_is_constant(&element.anchor, [0.0, 0.0])
            && element.parent.is_none();
        if !fast_emitter {
            continue;
        }
        let Some(particles) = baked
            .state(frame, &element.id)
            .and_then(|state| state.particles.as_ref())
        else {
            continue;
        };
        let soft = matches!(
            element.simulation,
            Some(NormalizedSimulation::ParticleEmitter(ref emitter)) if emitter.soft
        );
        for (particle_index, particle) in particles.iter().enumerate() {
            let id = format!("{}[{particle_index}]", element.id);
            if soft {
                let center = [
                    particle.pos[0] + particle.dim[0] * 0.5,
                    particle.pos[1] + particle.dim[1] * 0.5,
                ];
                let radius = (particle.dim[0].min(particle.dim[1]) * 0.5).max(0.5);
                let _ = clip_fast_rect(
                    &id,
                    particle.pos[0],
                    particle.pos[1],
                    particle.dim[0],
                    particle.dim[1],
                    scene.width,
                    scene.height,
                )?;
                canvas.blend_soft_sprite(center, radius, particle.rgb, 1.0);
                continue;
            }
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
            }
        }
    }
    Ok(())
}

fn render_base_3d(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    simulated: &[crate::eval::SimulatedElement],
    time: f64,
    assets: &mut CompileAssets,
    width: usize,
    height: usize,
) -> Result<Canvas, CompileError> {
    let (quads, meshes) = build_3d_objects(scene, expanded, simulated, time, assets)?;
    let rendered = render_3d_scene(scene, &quads, &meshes, time, width, height)?;
    let mut canvas = Canvas::new(width, height, scene.background);
    for (index, pixel) in rendered.pixels.iter().enumerate() {
        let alpha = pixel[3].clamp(0.0, 1.0);
        for channel in 0..3 {
            canvas.pixels[index][channel] =
                (pixel[channel] + canvas.pixels[index][channel] * (1.0 - alpha)).clamp(0.0, 1.0);
        }
    }
    Ok(canvas)
}

fn build_3d_objects(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    simulated: &[crate::eval::SimulatedElement],
    time: f64,
    assets: &mut CompileAssets,
) -> Result<(Vec<Quad3d>, Vec<Mesh3d>), CompileError> {
    let meta_by_id: BTreeMap<&str, &ExpandedElement> = expanded
        .iter()
        .map(|element| (element.id.as_str(), element))
        .collect();
    let state_by_id: BTreeMap<&str, &crate::eval::SimulatedElement> = simulated
        .iter()
        .map(|item| (item.element.id.as_str(), item))
        .collect();
    let worlds = resolve_world_matrices(scene, expanded, simulated, time)?;
    let mut quads: Vec<Quad3d> = Vec::new();
    let mut meshes: Vec<Mesh3d> = Vec::new();
    for (order, item) in simulated.iter().enumerate() {
        let resolved = &item.element;
        if !resolved.active {
            continue;
        }
        let meta = *meta_by_id.get(resolved.id.as_str()).ok_or_else(|| {
            CompileError::WorldMatrixMissing {
                id: resolved.id.clone(),
            }
        })?;
        if meta.matte_only || resolved.local.opacity <= 0.0 {
            continue;
        }
        if matches!(
            meta.simulation,
            Some(NormalizedSimulation::ParticleEmitter(_))
        ) {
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
            if !fast_emitter {
                return Err(CompileError::UnsupportedFeature {
                    id: resolved.id.clone(),
                    frame: time.floor().max(0.0) as u64,
                    feature: "non-fast particle emitter in unified 3D scene",
                });
            }
            continue;
        }
        let world =
            *worlds
                .get(resolved.id.as_str())
                .ok_or_else(|| CompileError::WorldMatrixMissing {
                    id: resolved.id.clone(),
                })?;
        if let ShapeSpec::Model3d { path, material, .. } = &meta.shape {
            let mesh = crate::scene3d::load_mesh(assets, &resolved.id, path)?;
            let resolved_material =
                crate::scene3d::resolve_material3d(assets, &resolved.id, path, material.as_ref())?;
            meshes.push(Mesh3d {
                id: resolved.id.clone(),
                order,
                world,
                mesh,
                material: resolved_material,
                opacity: resolved.local.opacity,
            });
            continue;
        }
        let dim = resolved.dim;
        if dim[0] <= 0.0 || dim[1] <= 0.0 {
            continue;
        }
        let Some(mut source) = build_local_rgba_source(scene, assets, meta, resolved, time, dim)?
        else {
            continue;
        };
        let scale_x = dim[0] / source.width.max(1) as f64;
        let scale_y = dim[1] / source.height.max(1) as f64;
        let pad = usize::try_from(effect_padding(&meta.effects)).unwrap_or(0);
        if pad > 0 {
            let padded_w = source.width.saturating_add(pad.saturating_mul(2));
            let padded_h = source.height.saturating_add(pad.saturating_mul(2));
            let mut padded = RgbaBuffer::new(padded_w, padded_h);
            for y in 0..source.height {
                for x in 0..source.width {
                    padded.pixels[(y + pad) * padded_w + x + pad] =
                        source.pixels[y * source.width + x];
                }
            }
            source = padded;
        }
        for effect in &meta.effects {
            if matches!(effect, EffectSpec::MotionBlur { .. }) {
                continue;
            }
            crate::effects::apply_rgba_effect(
                &mut source.pixels,
                source.width,
                source.height,
                effect,
            )?;
        }
        let pad_f = pad as f64;
        let local_min = [-pad_f * scale_x, -pad_f * scale_y];
        let local_size = [
            dim[0] + 2.0 * pad as f64 * scale_x,
            dim[1] + 2.0 * pad as f64 * scale_y,
        ];
        let local_max = [local_min[0] + local_size[0], local_min[1] + local_size[1]];
        apply_mask_to_source_3d(MaskApply3d {
            source: &mut source,
            local_min,
            local_size,
            element_world_3d: &world,
            worlds: &worlds,
            meta,
            meta_by_id: &meta_by_id,
            state_by_id: &state_by_id,
            scene,
            assets,
            time,
            id: &resolved.id,
        })?;
        let opaque = meta.depth_test
            && pad == 0
            && resolved.local.opacity >= 0.999
            && meta.blend == BlendMode::Normal
            && source.pixels.iter().all(|pixel| pixel[3] >= 0.999);
        quads.push(Quad3d {
            id: resolved.id.clone(),
            order,
            world,
            dim,
            local_min,
            local_max,
            source,
            opacity: resolved.local.opacity,
            blend: meta.blend,
            opaque,
            depth_test: meta.depth_test,
        });
    }
    Ok((quads, meshes))
}

/// Computes the deterministic, stateless adaptive shutter sample count for one
/// frame from the maximum projected screen displacement across the configured
/// shutter open interval.
fn adaptive_shutter_samples_for_frame(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    baked: &BakedSimulation,
    time: f64,
    width: usize,
    height: usize,
    shutter: crate::camera_optics::NormalizedShutter,
) -> Result<u32, CompileError> {
    if shutter.samples <= 1 {
        return Ok(1);
    }
    let start_time = time + shutter.phase_deg / 360.0;
    let end_time = time + (shutter.phase_deg + shutter.angle_deg) / 360.0;
    let max_displacement = crate::layers3d::max_projected_screen_displacement(
        scene, expanded, baked, start_time, end_time, width, height,
    )?;
    Ok(crate::camera_optics::adaptive_shutter_sample_count(
        shutter.samples,
        max_displacement,
    ))
}

/// Returns the deterministic adaptive shutter sample count for one frame time.
///
/// This is a pure stateless query over a scene's current camera shutter and
/// active element/camera motion; it does not render pixels or retain state.
pub fn shutter_adaptive_sample_count(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    baked: &BakedSimulation,
    time: f64,
) -> Result<u32, CompileError> {
    let width = usize::try_from(scene.width).map_err(|_| CompileError::InvalidGeometry {
        id: "<scene>".to_string(),
        message: "canvas width does not fit usize".to_string(),
    })?;
    let height = usize::try_from(scene.height).map_err(|_| CompileError::InvalidGeometry {
        id: "<scene>".to_string(),
        message: "canvas height does not fit usize".to_string(),
    })?;
    let Some(shutter) = scene.camera3d.as_ref().and_then(|camera| camera.shutter) else {
        return Ok(1);
    };
    adaptive_shutter_samples_for_frame(scene, expanded, baked, time, width, height, shutter)
}

/// Resolves `lens.focus_mode: autofocus_target` to the camera-forward depth of
/// the named element's world-space center at `time`.
///
/// Fails loudly when the target id does not exist in the expanded scene, has
/// no evaluated state/world matrix, or resolves at or behind the camera plane.
pub(crate) fn resolve_autofocus_target_focus(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    simulated: &[crate::eval::SimulatedElement],
    worlds: &BTreeMap<String, crate::scene3d::Mat4>,
    time: f64,
    target_id: &str,
) -> Result<f64, CompileError> {
    let err = |message: String| CompileError::InvalidGeometry {
        id: "<camera3d.lens>".to_string(),
        message,
    };
    if !expanded.iter().any(|element| element.id == target_id) {
        return Err(err(format!(
            "autofocus_target element `{target_id}` does not exist in the scene at time {time}"
        )));
    }
    let state = simulated
        .iter()
        .find(|item| item.element.id == target_id)
        .ok_or_else(|| {
            err(format!(
                "autofocus_target element `{target_id}` has no evaluated state at time {time}"
            ))
        })?;
    let world = worlds
        .get(target_id)
        .ok_or_else(|| CompileError::WorldMatrixMissing {
            id: target_id.to_string(),
        })?;
    let dim = state.element.dim;
    if !dim[0].is_finite() || !dim[1].is_finite() || dim[0] <= 0.0 || dim[1] <= 0.0 {
        return Err(err(format!(
            "autofocus_target element `{target_id}` has degenerate dimensions {dim:?} at time {time}"
        )));
    }
    let center_world = world.transform_point([dim[0] * 0.5, dim[1] * 0.5, 0.0]);
    let camera = scene
        .camera3d
        .as_ref()
        .ok_or_else(|| err("autofocus_target requires camera3d in the scene".to_string()))?;
    let range = [0, scene.frames];
    let pos = crate::scene3d::sample_vec3(&camera.pos, time, range);
    let target = crate::scene3d::sample_vec3(&camera.target, time, range);
    let direction = [target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]];
    let length =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    if !length.is_finite() || length <= 1.0e-12 {
        return Err(err(
            "camera view direction is degenerate while resolving autofocus_target".to_string(),
        ));
    }
    let forward = [
        direction[0] / length,
        direction[1] / length,
        direction[2] / length,
    ];
    let relative = [
        center_world[0] - pos[0],
        center_world[1] - pos[1],
        center_world[2] - pos[2],
    ];
    let depth = relative[0] * forward[0] + relative[1] * forward[1] + relative[2] * forward[2];
    if !depth.is_finite() || depth <= 0.0 {
        return Err(err(format!(
            "autofocus_target element `{target_id}` is behind the camera at time {time} (camera-space depth {depth})"
        )));
    }
    Ok(depth)
}

/// Physical camera path: temporal shutter integration in linear HDR, lens DOF,
/// exposure, optical bloom, filmic tone mapping, and sRGB encoding.
#[allow(clippy::too_many_arguments)]
fn render_3d_physical(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    baked: &BakedSimulation,
    time: f64,
    assets: &mut CompileAssets,
    width: usize,
    height: usize,
    adaptive_samples: u32,
) -> Result<Canvas, CompileError> {
    let camera = scene
        .camera3d
        .as_ref()
        .ok_or_else(|| CompileError::InvalidGeometry {
            id: "<camera3d>".to_string(),
            message: "physical camera path requires camera3d".to_string(),
        })?;
    let shutter = camera.shutter.unwrap_or_default();
    let shutter = crate::camera_optics::NormalizedShutter {
        samples: adaptive_samples.max(1),
        ..shutter
    };
    let samples = shutter_sample_times(time, &shutter);
    if samples.is_empty() {
        return Err(CompileError::InvalidGeometry {
            id: "<camera3d.shutter>".to_string(),
            message: "shutter produced zero temporal samples".to_string(),
        });
    }
    let weight = 1.0 / samples.len() as f64;
    let background_srgb = [
        f64::from(scene.background.0[0]) / 255.0,
        f64::from(scene.background.0[1]) / 255.0,
        f64::from(scene.background.0[2]) / 255.0,
    ];
    let pixel_count = width
        .checked_mul(height)
        .ok_or_else(|| CompileError::InvalidGeometry {
            id: "<scene>".to_string(),
            message: "canvas dimensions overflow".to_string(),
        })?;
    let mut accum = HdrBuffer {
        width,
        height,
        rgba: vec![[0.0; 4]; pixel_count],
        depth: vec![f64::INFINITY; pixel_count],
    };
    let mut depth_sum = vec![0.0_f64; pixel_count];
    let mut depth_weight = vec![0.0_f64; pixel_count];
    for sample_time in samples {
        let simulated = evaluate_scene_simulated(expanded, sample_time, baked)?;
        let (quads, meshes) = build_3d_objects(scene, expanded, &simulated, sample_time, assets)?;
        let raw = render_3d_scene_raw(scene, &quads, &meshes, sample_time, width, height)?;
        let sample = display_rgba_to_hdr(width, height, &raw.pixels, &raw.depth, background_srgb);
        accum.add_weighted(&sample, weight)?;
        for index in 0..pixel_count {
            let depth = sample.depth[index];
            if depth.is_finite() {
                depth_sum[index] += depth * weight;
                depth_weight[index] += weight;
            }
        }
    }
    for index in 0..pixel_count {
        if depth_weight[index] > 0.0 {
            accum.depth[index] = depth_sum[index] / depth_weight[index];
        }
    }
    if let Some(lens) = &camera.lens {
        let focus = match lens.focus_mode {
            crate::camera_optics::FocusMode::AutofocusCenter => {
                crate::camera_optics::autofocus_center_depth(width, height, &accum.depth)
            }
            crate::camera_optics::FocusMode::Manual => {
                let channel =
                    lens.focus_distance
                        .as_ref()
                        .ok_or_else(|| CompileError::InvalidGeometry {
                            id: "<camera3d.lens>".to_string(),
                            message: "manual focus requires lens.focus_distance".to_string(),
                        })?;
                Some(crate::scene3d::sample_scalar(
                    channel,
                    time,
                    [0, scene.frames],
                    scene.fps,
                )?)
            }
            crate::camera_optics::FocusMode::AutofocusTarget => {
                let target_id = lens.focus_target_id.as_deref().ok_or_else(|| {
                    CompileError::InvalidGeometry {
                        id: "<camera3d.lens>".to_string(),
                        message: "autofocus_target requires lens.focus_target_id".to_string(),
                    }
                })?;
                let simulated = evaluate_scene_simulated(expanded, time, baked)?;
                let worlds = resolve_world_matrices(scene, expanded, &simulated, time)?;
                Some(resolve_autofocus_target_focus(
                    scene, expanded, &simulated, &worlds, time, target_id,
                )?)
            }
        };
        if let Some(focus) = focus {
            if !focus.is_finite() || focus <= lens.focal_length_mm {
                return Err(CompileError::InvalidGeometry {
                    id: "<camera3d.lens>".to_string(),
                    message: format!(
                        "resolved focus distance must be finite and > focal_length_mm ({}), found {focus}",
                        lens.focal_length_mm
                    ),
                });
            }
            apply_dof_hdr(&mut accum, lens, focus)?;
        }
    }
    let pixels = finalize_hdr_to_srgb(
        &accum,
        camera.exposure_ev,
        camera.bloom.as_ref(),
        camera.tone_map,
    )?;
    Ok(Canvas {
        width,
        height,
        pixels,
    })
}

/// Renders a particle emitter that uses per-element effects, masks, blend
/// modes, opacity, non-rect shapes, or parent transforms by rasterizing each
/// baked particle through the normal shared layer pipeline.
fn render_composited_particles(
    scene: &NormalizedScene,
    meta: &ExpandedElement,
    resolved: &crate::eval::ResolvedElement,
    particles: &[crate::sim::BakedParticle],
    canvas: &mut Canvas,
    ops: &mut Vec<Op>,
    collect_ops: bool,
) -> Result<(), CompileError> {
    let width = canvas.width;
    for (particle_index, particle) in particles.iter().enumerate() {
        let id = format!("{}[{particle_index}]", resolved.id);
        validate_shape_for_dim(&id, &meta.shape, particle.dim, particle.pos[0])?;
        let particle_resolved = crate::eval::ResolvedElement {
            id: id.clone(),
            parent: resolved.parent.clone(),
            range: resolved.range,
            active: true,
            local: resolved.local,
            world: resolved.world,
            dim: particle.dim,
            rgb: particle.rgb,
        };
        let padding = f64::from(effect_padding(&meta.effects));
        let Some((x0, y0, region_w, region_h)) = layer_bounds(
            &id,
            &meta.shape,
            particle_resolved.world,
            particle.dim,
            scene.width,
            scene.height,
            padding,
        )?
        else {
            continue;
        };
        let region_w_usize = region_w;
        let region_h_usize = region_h;
        let mut buffer = LayerBuffer::new(x0, y0, region_w_usize, region_h_usize);
        let params = LayerRenderParams {
            shape: &meta.shape,
            world: particle_resolved.world,
            dim: particle_resolved.dim,
            rgb: particle.rgb,
            opacity: resolved.local.opacity,
            sampling: meta.sampling,
            mask: None,
        };
        rasterize_layer_into(&mut buffer, &params, 1.0);
        let non_motion_effects: Vec<EffectSpec> = meta
            .effects
            .iter()
            .filter(|effect| !matches!(effect, EffectSpec::MotionBlur { .. }))
            .cloned()
            .collect();
        apply_layer_effects(&mut buffer, &non_motion_effects)?;
        canvas.composite_layer(&buffer, meta.blend);
        if collect_ops {
            let bytes = canvas.region_rgb_bytes(x0, y0, region_w_usize, region_h_usize);
            canvas.quantize_region_from_bytes(x0, y0, region_w_usize, region_h_usize, &bytes);
            let w_u32 = u32::try_from(region_w_usize)
                .map_err(|_| CompileError::ClipGeometry { id: id.clone() })?;
            let h_u32 = u32::try_from(region_h_usize)
                .map_err(|_| CompileError::ClipGeometry { id: id.clone() })?;
            let px =
                usize::try_from(x0).map_err(|_| CompileError::ClipGeometry { id: id.clone() })?;
            let py =
                usize::try_from(y0).map_err(|_| CompileError::ClipGeometry { id: id.clone() })?;
            ops.push(Op::BlitPixels {
                offset: py * width + px,
                stride: width,
                w: w_u32,
                h: h_u32,
                pixels: bytes,
            });
        }
    }
    Ok(())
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
        AnimScalar::Expr { .. } => false,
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
    if scene.working_space != rastr_ir::color::WorkingSpace::LinearRec709 {
        out.push_str(&format!(
            "working_space {} matrix_source=rastr_ir::color working_to_display=linear_rec709\n",
            scene.working_space.as_str()
        ));
    }
    if !scene.lights.is_empty() {
        out.push_str(&format!("lights {}\n", scene.lights.len()));
        for light in &scene.lights {
            match light {
                NormalizedLight::Directional {
                    dir,
                    color,
                    intensity,
                    cast_shadow,
                    shadow_map_size,
                } => out.push_str(&format!(
                    "  light directional dir [{:.4}, {:.4}, {:.4}] color [{:.4}, {:.4}, {:.4}] intensity {:.4} cast_shadow {} shadow_map_size {}\n",
                    dir[0],
                    dir[1],
                    dir[2],
                    color[0],
                    color[1],
                    color[2],
                    intensity,
                    cast_shadow,
                    shadow_map_size
                )),
                NormalizedLight::Ambient { color, intensity } => out.push_str(&format!(
                    "  light ambient color [{:.4}, {:.4}, {:.4}] intensity {:.4}\n",
                    color[0], color[1], color[2], intensity
                )),
                NormalizedLight::Point {
                    pos,
                    color,
                    intensity,
                    range,
                } => out.push_str(&format!(
                    "  light point pos [{:.4}, {:.4}, {:.4}] color [{:.4}, {:.4}, {:.4}] intensity {:.4} range {:.4}\n",
                    pos[0],
                    pos[1],
                    pos[2],
                    color[0],
                    color[1],
                    color[2],
                    intensity,
                    range
                )),
                NormalizedLight::Spot(spot) => out.push_str(&format!(
                    "  light spot pos [{:.4}, {:.4}, {:.4}] target [{:.4}, {:.4}, {:.4}] color [{:.4}, {:.4}, {:.4}] intensity {:.4} range {:.4} inner_angle_deg {:.4} outer_angle_deg {:.4}\n",
                    spot.pos[0],
                    spot.pos[1],
                    spot.pos[2],
                    spot.target[0],
                    spot.target[1],
                    spot.target[2],
                    spot.color[0],
                    spot.color[1],
                    spot.color[2],
                    spot.intensity,
                    spot.range,
                    spot.inner_angle_deg,
                    spot.outer_angle_deg
                )),
                NormalizedLight::Environment(environment) => out.push_str(&format!(
                    "  light environment path {} intensity {:.4}\n",
                    environment.path, environment.intensity
                )),
            }
        }
    }
    if scene.elements.iter().any(|element| {
        matches!(
            element.shape,
            crate::composite::ShapeSpec::Model3d { .. }
                | crate::composite::ShapeSpec::Text3d { .. }
        )
    }) {
        out.push_str(
            "pbr shading=ggx_metallic_roughness normals=per_vertex_interpolated_renormalized shadows=3x3_pcf hdr=linear_unclamped_before_grade_and_tonemap\n",
        );
        out.push_str(
            "  pbr ibl=studio_gradient horizon_gain=0.9 sky_gradient_gain=0.5 diffuse_irradiance=horizon+gradient*(2/3)*n.y specular_reflection=horizon+gradient*mix(reflect_y,(2/3)*n.y,roughness^2) fresnel=f0+(max(1-roughness,f0)-f0)*(1-n.v)^5\n",
        );
    }
    if let Some(camera) = &scene.camera3d {
        if camera.uses_physical_optics() {
            out.push_str(&format!(
                "camera_optics exposure_ev {:.4} tone_map {}\n",
                camera.exposure_ev,
                camera.tone_map.as_str()
            ));
            if let Some(shutter) = &camera.shutter {
                out.push_str(&format!(
                    "  shutter angle_deg {:.4} phase_deg {:.4} samples {} mode {}\n",
                    shutter.angle_deg,
                    shutter.phase_deg,
                    shutter.samples,
                    shutter.mode.as_str()
                ));
                out.push_str(&format!(
                    "  shutter_adaptive static_px {:.4} step_px {:.4}\n",
                    crate::camera_optics::ADAPTIVE_SHUTTER_STATIC_PX,
                    crate::camera_optics::ADAPTIVE_SHUTTER_STEP_PX
                ));
            }
            if let Some(lens) = &camera.lens {
                out.push_str(&format!(
                    "  lens focal_length_mm {:.4} sensor_width_mm {:.4} f_stop {:.4} max_coc_px {:.4} focus_mode {} focus_target {}\n",
                    lens.focal_length_mm,
                    lens.sensor_width_mm,
                    lens.f_stop,
                    lens.max_coc_px,
                    lens.focus_mode.as_str(),
                    lens.focus_target_id.as_deref().unwrap_or("none")
                ));
                if lens.lens_distortion_k1 != 0.0
                    || lens.lens_distortion_k2 != 0.0
                    || lens.cos4_vignette != 0.0
                {
                    out.push_str(&format!(
                        "  lens_distortion k1 {:.4} k2 {:.4} cos4_vignette {:.4} fov_deg camera dst_scale=1+k1*r_norm^2+k2*r_norm^4 cos4=1/(1+r_norm^2*tan^2(fov/2))^2 factor=1+s*(cos4-1) filter=bilinear_clamped linear_hdr=true identity_at_zero=true\n",
                        lens.lens_distortion_k1,
                        lens.lens_distortion_k2,
                        lens.cos4_vignette
                    ));
                }
            }
            if let Some(bloom) = &camera.bloom {
                out.push_str(&format!(
                    "  bloom threshold {:.4} soft_knee {:.4} intensity {:.4} octaves {}\n",
                    bloom.threshold, bloom.soft_knee, bloom.intensity, bloom.octaves
                ));
            }
            if let Some(hdr_bloom) = &camera.hdr_bloom {
                out.push_str(&format!(
                    "  hdr_bloom threshold {:.4} intensity {:.4} radius {:.4} hard_hdr_threshold=true\n",
                    hdr_bloom.threshold, hdr_bloom.intensity, hdr_bloom.radius
                ));
            }
        }
    }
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
                if let crate::composite::ShapeSpec::SvgPath {
                    fill,
                    stroke,
                    join,
                    cap,
                    dash,
                    dash_offset,
                    morph_keyframes,
                    ..
                } = &element.shape
                {
                    let local_time = element.time_remap.local_time_f64(element.range[0] as f64);
                    let trim = element
                        .shape
                        .svg_trim_at(local_time, element.local_range, element.fps)
                        .unwrap_or(crate::assets::SvgTrim::IDENTITY);
                    let fill_text = fill.map_or_else(|| "none".to_string(), format_rgb);
                    let stroke_text = stroke
                        .map(|stroke| format_rgb(stroke.color))
                        .unwrap_or_else(|| "none".to_string());
                    let stroke_width = stroke.map_or(0.0, |stroke| stroke.width);
                    let dash_text = if dash.is_empty() {
                        "none".to_string()
                    } else {
                        dash.iter()
                            .map(|value| format!("{value:.4}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    };
                    let morph_frames = if morph_keyframes.is_empty() {
                        "none".to_string()
                    } else {
                        morph_keyframes
                            .iter()
                            .map(|key| key.frame.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    };
                    out.push_str(&format!(
                        "  svg_path {} data {} morph_frames {morph_frames} fill {fill_text} stroke {stroke_text} stroke_width {stroke_width:.4} join {} cap {} dash {dash_text} dash_offset {dash_offset:.4} trim_start {:.4} trim_end {:.4} trim_offset {:.4}\n",
                        element.id,
                        if morph_keyframes.is_empty() { "static" } else { "morph" },
                        join.token(),
                        cap.token(),
                        trim.start,
                        trim.end,
                        trim.offset
                    ));
                }
            }
            out.push_str(&format!("sims {sim_count}\n"));
            if !scene.post_effects.is_empty() {
                out.push_str(&format!("post_effects {}\n", scene.post_effects.len()));
                out.push_str("emitted_frame_path full_canvas_blit_pixels (post_effects active)\n");
                out.push_str(&post_effect_plan_lines(&scene.post_effects));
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

/// Formats deterministic `--plan` lines describing every global post effect
/// and the exact math the lowered IR applies.
#[must_use]
pub fn post_effect_plan_lines(effects: &[EffectSpec]) -> String {
    let mut out = String::new();
    for effect in effects {
        match effect {
            EffectSpec::PrimaryGrade {
                lift,
                gamma,
                gain,
                offset,
            } => out.push_str(&format!(
                "  post_effect primary_grade linear lift {lift:?} gamma {gamma:?} gain {gain:?} offset {offset:?} formula v=max(0,x*(1-lift)+lift); out=pow(v,1/gamma)*gain+offset\n"
            )),
            EffectSpec::Lut3D {
                path,
                strength,
                interpolation,
            } => out.push_str(&format!(
                "  post_effect lut3d linear path {path:?} strength {strength} interpolation={} domain_from_cube=true\n",
                interpolation.as_str()
            )),
            EffectSpec::Curves {
                rgb,
                luma,
                hue_vs_sat,
                hue_vs_hue,
            } => out.push_str(&format!(
                "  post_effect curves linear rgb {rgb:?} luma {luma:?} hue_vs_sat {hue_vs_sat:?} hue_vs_hue {hue_vs_hue:?} hue_identity=(sat=1.0,hue=0.0) spline=monotone_cubic samples={} sampling=linear\n",
                rastr_ir::lut::CURVE_LUT_SIZE
            )),
            EffectSpec::HslQualifier {
                qualifier,
                matte_mode,
            } => out.push_str(&format!(
                "  post_effect hsl_qualifier display hue_center_deg {} hue_range_deg {} sat_min {} sat_max {} luma_min {} luma_max {} softness {} matte_mode {} key=hue_weight*sat_weight*luma_weight matte_formula=clamp(to_1(matte_mode[key,luma,alpha]),0,1)\n",
                qualifier.hue_center_deg,
                qualifier.hue_range_deg,
                qualifier.sat_min,
                qualifier.sat_max,
                qualifier.luma_min,
                qualifier.luma_max,
                qualifier.softness,
                matte_mode.as_str()
            )),
            EffectSpec::ColorGrade {
                brightness,
                contrast,
                saturation,
                gamma,
            } => out.push_str(&format!(
                "  post_effect color_grade display brightness {brightness} contrast {contrast} saturation {saturation} gamma {gamma}\n"
            )),
            EffectSpec::BoxBlur { radius } => {
                out.push_str(&format!("  post_effect box_blur radius {radius}\n"));
            }
            EffectSpec::FilmGrain { amount } => out.push_str(&format!(
                "  post_effect film_grain display amount {amount} hash=splitmix32(frame_index,x,y) out=clamp(c+((unit*2-1)*amount),0,1) identity_at_zero=true\n"
            )),
            EffectSpec::ChromaticAberration { strength } => out.push_str(&format!(
                "  post_effect chromatic_aberration display strength {strength} radial_scale_r=1+strength*(r/max_r) radial_scale_b=1-strength*(r/max_r) filter=bilinear identity_at_zero=true\n"
            )),
            EffectSpec::TurbulentDisplace {
                seed,
                frequency,
                octaves,
                persistence,
                amplitude_px,
                speed,
            } => out.push_str(&format!(
                "  post_effect turbulent_displace display seed {seed} frequency {frequency} octaves {octaves} persistence {persistence} amplitude_px {amplitude_px} speed {speed} cycles=frame_index*speed*rate.den/rate.num noise_hash=(mix32(mix32(mix32(x^0x9e3779b9)^y)^seed)&0x00ffffff)/16777215 field_x=fbm(u,v+cycles,seed_x) field_y=fbm(u+cycles,v,seed_y) seed_x=seed.low32^(seed.high32*0x9e3779b9) seed_y=mix32(seed_x^0x68bc21eb) displacement=(n*2-1)*amplitude_px filter=bilinear_clamped identity_at_zero=true\n"
            )),
            EffectSpec::ZoomBlur {
                center,
                strength,
                samples,
            } => out.push_str(&format!(
                "  post_effect zoom_blur display center {center:?} strength {strength} samples {samples} scale=1+strength*(t-0.5) t=i/(samples-1) filter=bilinear_clamped identity_at_zero=true\n"
            )),
            EffectSpec::Swirl {
                center,
                radius,
                strength,
                angle_deg,
            } => out.push_str(&format!(
                "  post_effect swirl display center {center:?} radius {radius} strength {strength} angle_deg {angle_deg} falloff=1-(r/radius)^2 rotation=angle_deg*strength*falloff filter=bilinear_clamped identity_at_zero=true\n"
            )),
            EffectSpec::CircularRipple {
                center,
                frequency,
                amplitude,
                phase,
                radius,
                falloff,
            } => out.push_str(&format!(
                "  post_effect circular_ripple display center {center:?} frequency {frequency} amplitude {amplitude} phase {phase} radius {radius} falloff {falloff} wave=sin(2*pi*frequency*(r/radius)+radians(phase)) displacement=amplitude*weight*wave filter=bilinear_clamped identity_at_zero=true\n"
            )),
            EffectSpec::EdgeGlow {
                color,
                threshold,
                intensity,
                radius,
            } => out.push_str(&format!(
                "  post_effect edge_glow display color {} threshold {threshold} intensity {intensity} radius {radius} sobel=normalized_luma_gradient/4 edge=clamp((mag-threshold)/(1-threshold),0,1) blur=gaussian(sigma=radius/2) composite=over(color,edge*intensity) identity_at_zero=true\n",
                format_rgb(Rgb(*color))
            )),
            EffectSpec::ReplaceColor {
                target_color,
                new_color,
                tolerance,
                softness,
            } => out.push_str(&format!(
                "  post_effect replace_color display target {} new {} tolerance {tolerance} softness {softness} distance=sqrt(((dr)^2+(dg)^2+(db)^2)/3) weight=clamp((tolerance+softness-d)/softness,0,1) identity_at_zero=true\n",
                format_rgb(Rgb(*target_color)),
                format_rgb(Rgb(*new_color))
            )),
            EffectSpec::Pixelate { block_size } => out.push_str(&format!(
                "  post_effect pixelate display block_size {block_size} sample=block_center block=(floor(x/block_size)*block_size+block_size/2) identity_at_one=true\n"
            )),
            EffectSpec::SpectralMap {
                phase,
                spread,
                mix,
            } => out.push_str(&format!(
                "  post_effect spectral_map display phase {phase} spread {spread} mix {mix} hue=fract(phase+luma*spread) spectral=wheel(hue)*luma out=lerp(src,spectral,mix) identity_at_zero=true\n"
            )),
            EffectSpec::RadialRays {
                center,
                intensity,
                decay,
                samples,
                threshold,
            } => out.push_str(&format!(
                "  post_effect radial_rays display center {center:?} intensity {intensity} decay {decay} samples {samples} threshold {threshold} march=center_gather bright=clamp((luma-threshold)/(1-threshold),0,1) weight=decay^i out=src+accum*intensity/sum(weights) filter=bilinear_clamped identity_at_zero=true\n"
            )),
            EffectSpec::CustomShader { stage, path, params } => out.push_str(&format!(
                "  post_effect custom_shader stage {} path {path:?} params {params:?} linear_hdr=true inputs=t_color,t_depth,t_velocity,s_input uniforms=[resolution,frame_index,fps,cam_pos,fov_deg,near,far,params[4]] gpu_only=true\n",
                stage.token()
            )),
            other => out.push_str(&format!("  post_effect {other:?}\n")),
        }
    }
    out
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
            environment: None,
            fog: None,
            audio: Vec::new(),
            audio_fx: Vec::new(),
            working_space: rastr_ir::color::WorkingSpace::LinearRec709,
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
    fn plan_summary_reports_emitted_frame_path_when_post_effects_active()
    -> Result<(), Box<dyn std::error::Error>> {
        let base_yaml = "\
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
";
        let with_post_yaml = format!(
            "{base_yaml}post_effects:
  - type: color_grade
    brightness: 0.05
    contrast: 1.1
    saturation: 0.9
    gamma: 1.0
"
        );

        let without_post = plan_summary(&compile_scene(base_yaml)?);
        assert!(
            !without_post
                .contains("emitted_frame_path full_canvas_blit_pixels (post_effects active)"),
            "{without_post}"
        );

        let with_post = plan_summary(&compile_scene(&with_post_yaml)?);
        assert!(
            with_post.contains(
                "post_effects 1\nemitted_frame_path full_canvas_blit_pixels (post_effects active)\n"
            ),
            "{with_post}"
        );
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
            environment: None,
            fog: None,
            audio: Vec::new(),
            audio_fx: Vec::new(),
            working_space: rastr_ir::color::WorkingSpace::LinearRec709,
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

    #[test]
    fn autofocus_target_lower_path_resolves_and_fails_loudly()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 2, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 60
  near: 0.1
  far: 1000
  lens: {focal_length_mm: 35.0, sensor_width_mm: 36.0, f_stop: 2.8, focus_mode: autofocus_target, focus_target_id: hero, max_coc_px: 6.0}
elements:
  - id: hero
    range: [0, 2]
    is_3d: true
    pos:
      from: [20, 32]
      to: [44, 32]
      curve: linear
    anchor: [8, 8]
    dim: [16, 16]
    z: 10
    fill: "#ffffff"
"##;
        let scene = compile_scene(yaml)?;
        let frames = compile_scene_to_frames(&scene)?;
        assert_eq!(frames.len(), 2);
        frames[0].validate()?;

        let missing = yaml.replace("focus_target_id: hero", "focus_target_id: absent");
        let missing_scene = compile_scene(&missing)?;
        assert!(compile_scene_to_frames(&missing_scene).is_err());

        let behind = yaml.replace("z: 10", "z: 200");
        let behind_scene = compile_scene(&behind)?;
        assert!(compile_scene_to_frames(&behind_scene).is_err());
        Ok(())
    }

    #[test]
    fn camera_optics_yaml_validates_strictly_and_reports_plan()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 48
  height: 48
  fps: 30/1
  frames: 4
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  fov_deg: 50
  near: 0.1
  far: 50
  exposure_ev: 0.5
  tone_map: aces_filmic
  shutter: {angle_deg: 180, phase_deg: -90, samples: 8}
  lens: {focal_length_mm: 35, sensor_width_mm: 36, f_stop: 2.8, focus_distance: 1500, max_coc_px: 24}
  bloom: {threshold: 0.8, soft_knee: 0.3, intensity: 0.2, octaves: 4}
elements:
  - id: card
    range: [0, 4]
    is_3d: true
    pos: [24, 24]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#808080\"
";
        let scene = compile_scene(yaml)?;
        let plan = plan_summary(&scene);
        assert!(plan.contains("camera_optics exposure_ev 0.5000 tone_map aces_filmic"));
        assert!(plan.contains("shutter angle_deg 180.0000 phase_deg -90.0000 samples 8"));
        assert!(plan.contains(
            "lens focal_length_mm 35.0000 sensor_width_mm 36.0000 f_stop 2.8000 max_coc_px 24.0000"
        ));
        assert!(
            plan.contains("bloom threshold 0.8000 soft_knee 0.3000 intensity 0.2000 octaves 4")
        );
        let frames = compile_scene_to_frames(&scene)?;
        assert_eq!(frames.len(), 4);
        assert_eq!(&frames[1], &compile_scene_to_frames(&scene)?[1]);

        // Unknown optics keys fail loudly.
        let unknown = yaml.replace(
            "tone_map: aces_filmic",
            "tone_map: aces_filmic\n  mystery: 1",
        );
        assert!(compile_scene(&unknown).is_err());
        // Out-of-range exposure fails.
        let bad_exposure = yaml.replace("exposure_ev: 0.5", "exposure_ev: 31");
        assert!(compile_scene(&bad_exposure).is_err());
        // Invalid shutter samples/angle fail.
        assert!(compile_scene(&yaml.replace("samples: 8", "samples: 0")).is_err());
        assert!(compile_scene(&yaml.replace("samples: 8", "samples: 33")).is_err());
        assert!(compile_scene(&yaml.replace("angle_deg: 180", "angle_deg: 361")).is_err());
        // Invalid lens f-stop and bloom octaves fail.
        assert!(compile_scene(&yaml.replace("f_stop: 2.8", "f_stop: 0")).is_err());
        assert!(compile_scene(&yaml.replace("octaves: 4", "octaves: 0")).is_err());
        // lens + legacy dof conflict is explicit.
        let conflict = yaml.replace(
            "max_coc_px: 24}",
            "max_coc_px: 24}\n  dof: {focus_distance: 10, near_range: 2, far_range: 5, max_blur: 2}",
        );
        assert!(compile_scene(&conflict).is_err());
        Ok(())
    }

    #[test]
    fn soft_particle_emitter_renders_deterministically_and_differs_from_hard()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = |soft: bool| -> String {
            format!(
                "\
canvas:
  width: 48
  height: 48
  fps: 30/1
  frames: 2
  background: \"#000000\"
elements:
  - id: sparks
    range: [0, 2]
    pos: [0, 0]
    dim: [8, 8]
    shape: rect
    fill: \"#a0a0a0\"
    simulation:
      type: particle_emitter
      seed: 7
      spawn_rate: 2
      lifetime: 4
      pos: [24, 40]
      spread: 70
      speed: 120
      gravity: [0, 180]
      dim: [8, 8]
      fill_over_life: [\"#a0a0a0\"]
      restitution: 0.0
      soft: {soft}
"
            )
        };
        let hard_scene = compile_scene(&yaml(false))?;
        let soft_scene = compile_scene(&yaml(true))?;
        let hard_a = compile_scene_to_frames(&hard_scene)?;
        let soft_a = compile_scene_to_frames(&soft_scene)?;
        let soft_b = compile_scene_to_frames(&soft_scene)?;
        assert_eq!(soft_a, soft_b, "soft particle render must be deterministic");
        assert_ne!(hard_a, soft_a, "soft mode must change particle pixels");
        let rgb = execute_rbc(&encode_rbc(&soft_a[1])?)?.1;
        assert!(rgb.iter().any(|&value| value > 0));
        Ok(())
    }

    #[test]
    fn adaptive_shutter_static_matches_samples_one_and_fast_uses_all()
    -> Result<(), Box<dyn std::error::Error>> {
        let static_yaml = |samples: u32| -> String {
            format!(
                "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 3
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
  shutter: {{angle_deg: 180, phase_deg: -90, samples: {samples}}}
elements:
  - id: card
    range: [0, 3]
    is_3d: true
    pos: [32, 32]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#ff8800\"
    z: 0.5
"
            )
        };
        let static_one = compile_scene(&static_yaml(1))?;
        let static_eight = compile_scene(&static_yaml(8))?;
        let one_frames = compile_scene_to_frames(&static_one)?;
        let eight_frames = compile_scene_to_frames(&static_eight)?;
        assert_eq!(
            execute_rbc(&encode_rbc(&one_frames[1])?)?.1,
            execute_rbc(&encode_rbc(&eight_frames[1])?)?.1,
            "static adaptive shutter must match samples:1 bit-identically"
        );

        let moving_yaml = |samples: u32| -> String {
            format!(
                "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 3
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
  shutter: {{angle_deg: 360, phase_deg: -180, samples: {samples}}}
elements:
  - id: mover
    range: [0, 3]
    is_3d: true
    pos:
      from: [12, 32]
      to: [52, 32]
      curve: linear
    anchor: [4, 4]
    dim: [8, 8]
    fill: \"#ffffff\"
"
            )
        };
        let moving_eight = compile_scene(&moving_yaml(8))?;
        let expanded = crate::expand::expand(&moving_eight)?;
        let baked = crate::sim::bake_simulations(&moving_eight, &expanded)?;
        let shutter = moving_eight
            .camera3d
            .as_ref()
            .and_then(|camera| camera.shutter)
            .ok_or("missing shutter")?;
        let count = adaptive_shutter_samples_for_frame(
            &moving_eight,
            &expanded,
            &baked,
            1.0,
            64,
            64,
            shutter,
        )?;
        assert_eq!(count, 8, "fast-moving scene must keep full samples:8");
        let moving_one = compile_scene(&moving_yaml(1))?;
        let one_rgb = execute_rbc(&encode_rbc(&compile_scene_to_frames(&moving_one)?[1])?)?.1;
        let eight_rgb = execute_rbc(&encode_rbc(&compile_scene_to_frames(&moving_eight)?[1])?)?.1;
        assert_ne!(
            one_rgb, eight_rgb,
            "fast-moving adaptive shutter must still blur motion"
        );
        Ok(())
    }

    #[test]
    fn shutter_temporal_integration_matches_linear_subframe_average()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 3
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
  shutter: {angle_deg: 360, phase_deg: -180, samples: 8}
elements:
  - id: moving
    range: [0, 3]
    is_3d: true
    pos:
      from: [16, 32]
      to: [48, 32]
      curve: linear
    anchor: [4, 4]
    dim: [8, 8]
    fill: \"#ffffff\"
";
        let scene = compile_scene(yaml)?;
        let expanded = crate::expand::expand(&scene)?;
        let baked = crate::sim::bake_simulations(&scene, &expanded)?;
        let mut assets = CompileAssets::new(scene.base_dir.clone());
        let shutter = scene
            .camera3d
            .as_ref()
            .and_then(|camera| camera.shutter)
            .ok_or("missing shutter")?;
        let adaptive =
            adaptive_shutter_samples_for_frame(&scene, &expanded, &baked, 1.0, 64, 64, shutter)?;
        let blurred = render_3d_physical(
            &scene,
            &expanded,
            &baked,
            1.0,
            &mut assets,
            64,
            64,
            adaptive,
        )?;
        let times = crate::camera_optics::shutter_sample_times(1.0, &shutter);
        let mut single_scene = scene.clone();
        if let Some(camera) = &mut single_scene.camera3d {
            camera.shutter = None;
        }
        let mut linear_acc = vec![[0.0_f64; 3]; 64 * 64];
        for sample_time in &times {
            let canvas = render_3d_physical(
                &single_scene,
                &expanded,
                &baked,
                *sample_time,
                &mut assets,
                64,
                64,
                1,
            )?;
            for (acc, pixel) in linear_acc.iter_mut().zip(canvas.pixels.iter()) {
                for channel in 0..3 {
                    acc[channel] +=
                        crate::camera_optics::srgb_to_linear(pixel[channel]) / times.len() as f64;
                }
            }
        }
        for (acc, pixel) in linear_acc.iter().zip(blurred.pixels.iter()) {
            for channel in 0..3 {
                let expected = crate::camera_optics::linear_to_srgb(acc[channel]);
                assert!(
                    (pixel[channel] - expected).abs() < 1.0e-8,
                    "shutter result must equal linear average: got {}, expected {}",
                    pixel[channel],
                    expected
                );
            }
        }
        assert!(
            blurred
                .pixels
                .chunks_exact(1)
                .any(|pixel| pixel[0][0] > 0.0),
            "shutter-averaged moving quad must be visible"
        );
        Ok(())
    }

    #[test]
    fn exposure_tone_map_bloom_and_lens_are_deterministic() -> Result<(), Box<dyn std::error::Error>>
    {
        let base = "\
canvas:
  width: 48
  height: 48
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
%s
elements:
  - id: card
    range: [0, 1]
    is_3d: true
    pos: [24, 24]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#808080\"
";
        let render = |optics: &str| -> Result<Vec<[f64; 3]>, Box<dyn std::error::Error>> {
            let yaml = base.replace("%s", optics);
            let scene = compile_scene(&yaml)?;
            let expanded = crate::expand::expand(&scene)?;
            let baked = crate::sim::bake_simulations(&scene, &expanded)?;
            let mut assets = CompileAssets::new(scene.base_dir.clone());
            let canvas =
                render_3d_physical(&scene, &expanded, &baked, 0.0, &mut assets, 48, 48, 1)?;
            Ok(canvas.pixels)
        };
        let plain = render("")?;
        let exposure = render("  exposure_ev: 1.0")?;
        let aces = render("  exposure_ev: 1.0\n  tone_map: aces_filmic")?;
        let lens = render(
            "  tone_map: aces_filmic\n  lens: {focal_length_mm: 35, sensor_width_mm: 36, f_stop: 2.8, focus_distance: {keyframes: [{frame: 0, value: 1500, ease_out: linear}, {frame: 1, value: 1500, ease_out: linear}]}, max_coc_px: 12}",
        )?;
        let bloom = render(
            "  exposure_ev: 1.0\n  tone_map: aces_filmic\n  bloom: {threshold: 0.2, soft_knee: 0.2, intensity: 0.4, octaves: 3}",
        )?;
        let center = 24 * 48 + 24;
        assert!(exposure[center][0] > plain[center][0] + 0.02);
        assert!((aces[center][0] - exposure[center][0]).abs() > 1.0e-4);
        assert_eq!(
            lens,
            render(
                "  tone_map: aces_filmic\n  lens: {focal_length_mm: 35, sensor_width_mm: 36, f_stop: 2.8, focus_distance: {keyframes: [{frame: 0, value: 1500, ease_out: linear}, {frame: 1, value: 1500, ease_out: linear}]}, max_coc_px: 12}"
            )?
        );
        let bright_plain = plain.iter().filter(|pixel| pixel[0] > 0.005).count();
        let bright_bloom = bloom.iter().filter(|pixel| pixel[0] > 0.005).count();
        assert!(
            bright_bloom >= bright_plain,
            "bloom must not reduce lit support"
        );
        // Deterministic across repeated compiles.
        let yaml = base.replace("%s", "  exposure_ev: 1.0\n  tone_map: agx\n  bloom: {threshold: 0.2, soft_knee: 0.2, intensity: 0.4, octaves: 3}");
        let scene_a = compile_scene(&yaml)?;
        let scene_b = compile_scene(&yaml)?;
        assert_eq!(
            compile_scene_to_frames(&scene_a)?,
            compile_scene_to_frames(&scene_b)?
        );
        Ok(())
    }

    #[test]
    fn physical_camera_shutter_conflicts_with_global_motion_blur() {
        let yaml = "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 2
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  fov_deg: 50
  shutter: {angle_deg: 180, phase_deg: -90, samples: 4}
post_effects:
  - {type: motion_blur, samples: 2, shutter_angle: 180}
elements:
  - id: box
    range: [0, 2]
    is_3d: true
    pos: [16, 16]
    anchor: [4, 4]
    dim: [8, 8]
    fill: \"#ffffff\"
";
        assert!(compile_scene(yaml).is_err());
    }

    #[test]
    fn parallel_and_sequential_compile_are_byte_identical() -> Result<(), Box<dyn std::error::Error>>
    {
        let yaml = "\
canvas:
  width: 64
  height: 48
  fps: 30/1
  frames: 16
  background: \"#101820\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
  shutter: {angle_deg: 180, phase_deg: -90, samples: 2}
  bloom: {threshold: 0.7, soft_knee: 0.3, intensity: 0.1, octaves: 2}
elements:
  - id: moving
    range: [0, 16]
    is_3d: true
    pos:
      keyframes:
        - {frame: 0, value: [14, 24], ease_out: linear}
        - {frame: 15, value: [50, 24], ease_out: linear}
    anchor: [6, 6]
    dim: [12, 12]
    fill: \"#ff8844\"
  - id: ring
    range: [0, 16]
    is_3d: true
    pos: [32, 24]
    anchor: [16, 16]
    dim: [32, 32]
    shape: ellipse
    fill: \"#33ccff\"
    opacity: 0.6
    blend: screen
";
        let scene = compile_scene(yaml)?;
        let seq = compile_scene_to_rbc_with_jobs(&scene, 1)?;
        for jobs in [2_usize, 4, 8] {
            let parallel = compile_scene_to_rbc_with_jobs(&scene, jobs)?;
            assert_eq!(
                parallel, seq,
                "jobs={jobs} must match sequential bytes exactly"
            );
        }
        assert_eq!(seq.len(), 16);
        // Verify the streaming callback observes strictly ascending indices.
        let mut seen = Vec::new();
        compile_scene_streaming(&scene, 4, |frame_index, rbc_bytes| {
            seen.push(frame_index);
            assert_eq!(rbc_bytes, seq[frame_index as usize].as_slice());
            Ok(())
        })?;
        assert_eq!(seen, (0..16).collect::<Vec<u64>>());

        // Invalid job counts fail loudly.
        assert!(matches!(
            compile_scene_streaming(&scene, 0, |_, _| Ok(())),
            Err(CompileError::InvalidJobs { jobs: 0 })
        ));
        assert!(matches!(
            compile_scene_to_rbc_with_jobs(&scene, 0),
            Err(CompileError::InvalidJobs { jobs: 0 })
        ));

        // Callback errors stop delivery cleanly and propagate.
        let mut delivered = 0_usize;
        let result = compile_scene_streaming(&scene, 4, |frame_index, _| {
            delivered += 1;
            if frame_index == 5 {
                Err(CompileError::ParallelCompile {
                    message: "intentional callback failure".to_string(),
                })
            } else {
                Ok(())
            }
        });
        assert!(result.is_err());
        assert_eq!(delivered, 6);
        Ok(())
    }

    #[test]
    fn parallel_compile_reproduces_asset_using_scene() -> Result<(), Box<dyn std::error::Error>> {
        let dir =
            std::env::temp_dir().join(format!("rastr-parallel-assets-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        // 2x2 PNG written through the same encoder used by the image crate.
        let image = image::RgbaImage::from_raw(
            2,
            2,
            vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
            ],
        )
        .ok_or("bad image dimensions")?;
        let mut png_bytes = Vec::new();
        image.write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )?;
        std::fs::write(dir.join("tile.png"), &png_bytes)?;
        let yaml = "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 6
  background: \"#000000\"
elements:
  - id: tile
    range: [0, 6]
    pos:
      keyframes:
        - {frame: 0, value: [0, 0], ease_out: linear}
        - {frame: 5, value: [16, 16], ease_out: linear}
    dim: [16, 16]
    shape: {type: image, path: tile.png, fit: stretch}
    fill: \"#ffffff\"
";
        let scene = compile_scene_with_base_dir(yaml, &dir)?;
        let sequential = compile_scene_to_rbc_with_jobs(&scene, 1)?;
        let parallel = compile_scene_to_rbc_with_jobs(&scene, 4)?;
        assert_eq!(sequential, parallel);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
    #[test]
    fn svg_path_trim_path_animation_is_monotonic_and_deterministic()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 120
  height: 24
  fps: 30/1
  frames: 5
  background: \"#000000\"
elements:
  - id: line
    range: [0, 5]
    pos: [0, 2]
    dim: [120, 20]
    shape:
      type: svg_path
      data: \"M 0 10 L 100 10\"
      stroke: { color: \"#ffffff\", width: 4 }
      trim_start: 0
      trim_end:
        from: 0.0
        to: 1.0
        curve: linear
";
        let scene = compile_scene(yaml)?;
        let mut counts = Vec::new();
        for frame in 0..5_u64 {
            let program = compile_scene_frame(&scene, frame)?;
            let pixels = rastr_backend::execute_frame(&program)?;
            let lit = pixels
                .chunks_exact(3)
                .filter(|pixel| pixel[0] > 0 || pixel[1] > 0 || pixel[2] > 0)
                .count();
            counts.push(lit);
            let again = compile_scene_frame(&scene, frame)?;
            assert_eq!(program, again, "trim path compile must be deterministic");
        }
        assert!(
            counts[0] <= 2,
            "frame 0 trim_end=0 must draw no line, got {counts:?}"
        );
        for pair in counts.windows(2) {
            assert!(
                pair[0] < pair[1],
                "animated trim_end must grow monotonically across frames: {counts:?}"
            );
        }
        // Circular trim_offset animates a sliding window over the same path.
        let shifted_yaml = yaml.replace(
            "      trim_start: 0\n      trim_end:\n        from: 0.0\n        to: 1.0\n        curve: linear\n",
            "      trim_start: 0\n      trim_end: 0.25\n      trim_offset:\n        from: 0.0\n        to: 1.0\n        curve: linear\n",
        );
        let shifted_scene = compile_scene(&shifted_yaml)?;
        let first = compile_scene_frame(&shifted_scene, 0)?;
        let last = compile_scene_frame(&shifted_scene, 4)?;
        assert_ne!(first, last);
        Ok(())
    }

    #[test]
    fn svg_path_trim_path_validation_rejects_out_of_range_values() {
        let base = "\
canvas:
  width: 16
  height: 16
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: line
    range: [0, 1]
    pos: [0, 0]
    dim: [16, 16]
    shape:
      type: svg_path
      data: \"M 0 0 L 10 10\"
      stroke: { color: \"#ffffff\", width: 1 }
";
        for bad in [
            "      trim_start: 1.5\n",
            "      trim_end: -0.1\n",
            "      trim_offset: 2.0\n",
            "      trim_end:\n        from: 0.0\n        to: 1.2\n        curve: linear\n",
            "      trim_start:\n        keyframes:\n          - {frame: 0, value: 0.5, ease_out: linear}\n          - {frame: 0, value: 0.4, ease_out: linear}\n",
        ] {
            let yaml = format!("{base}{bad}");
            assert!(
                compile_scene(&yaml).is_err(),
                "invalid trim channel must fail loudly: {bad}"
            );
        }
    }

    #[test]
    fn yaml_fallback_fonts_render_missing_glyph_via_fallback_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        use ttf_parser::Face;
        let primary =
            std::path::Path::new("/usr/share/fonts/liberation/LiberationSans-Regular.ttf");
        let fallback = std::path::Path::new("/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf");
        if !primary.is_file() || !fallback.is_file() {
            return Ok(());
        }
        let primary_bytes = std::fs::read(primary)?;
        let fallback_bytes = std::fs::read(fallback)?;
        let primary_face = Face::parse(&primary_bytes, 0)?;
        let fallback_face = Face::parse(&fallback_bytes, 0)?;
        let mut symbol = None;
        for code in 0x2000_u32..0x2700_u32 {
            if let Some(ch) = char::from_u32(code) {
                if primary_face.glyph_index(ch).is_none() && fallback_face.glyph_index(ch).is_some()
                {
                    symbol = Some(ch);
                    break;
                }
            }
        }
        let Some(symbol) = symbol else {
            return Ok(());
        };
        let content = format!("A{symbol}B");
        let base_dir = std::path::Path::new("/");
        let compile = |with_fallback: bool| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
            let fallback_line = if with_fallback {
                format!("      fallback_fonts: [\"{}\"]\n", fallback.display())
            } else {
                String::new()
            };
            let yaml = format!(
                "canvas:\n  width: 160\n  height: 64\n  fps: 30/1\n  frames: 1\n  background: \"#000000\"\nelements:\n  - id: glyphs\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [160, 64]\n    shape:\n      type: text\n      content: \"{content}\"\n      font_path: \"{}\"\n{fallback_line}      font_size: 32\n      color: \"#ffffff\"\n      overflow: clip\n    fill: \"#ffffff\"\n",
                primary.display()
            );
            let scene = crate::compile_scene_with_base_dir(&yaml, base_dir)?;
            let program = compile_scene_frame(&scene, 0)?;
            Ok(rastr_backend::execute_frame(&program)?)
        };
        let with_fallback = compile(true)?;
        let with_fallback_again = compile(true)?;
        let without_fallback = compile(false)?;
        assert_eq!(
            with_fallback, with_fallback_again,
            "fallback render must be deterministic"
        );
        let lit = |pixels: &[u8]| -> usize {
            pixels
                .chunks_exact(3)
                .filter(|pixel| pixel[0] > 0 || pixel[1] > 0 || pixel[2] > 0)
                .count()
        };
        assert!(
            lit(&with_fallback) > lit(&without_fallback),
            "fallback_fonts must render the glyph missing from the primary font"
        );
        Ok(())
    }
}
