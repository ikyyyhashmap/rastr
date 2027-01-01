//! IR v0.2 emitter: compiles a [`NormalizedScene`] into undrawn draw
//! instructions ([`ProgramV2`]) and a shared content-addressed
//! [`ResourcePoolV2`].
//!
//! All element-local rasterization (shapes, text, images, video frames, SVG
//! paths, gradients, per-element effects, masks) is compiled into
//! content-addressed RGBA8 textures; geometry, camera projection, Z-buffering,
//! blending, shutter accumulation, physical camera optics, and global post
//! effects are emitted as undrawn IR v0.2 instructions executed by the CPU
//! golden executor or the optional `wgpu` backend.

use rastr_ir::FrameHeader;
use rastr_ir::v2::{
    BlendMode as BlendModeV2, CameraV2, ColorSpace, DrawQuad3DV2, MaskMode as MaskModeV2,
    MatteMode, OpV2, PixelFormat, PostOpV2, ProgramV2, ResourcePoolV2, TextureV2, ToneMapMode,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

use crate::assets::{
    CompileAssets, load_video_frame, render_decoded_image, render_image, render_svg_path,
    video_source_frame,
};
use crate::camera_optics::{FocusMode, ToneMap};
use crate::composite::{
    FitMode, RgbaBuffer, SamplingMode, ShapeSpec, effect_padding, shape_contains,
};
use crate::effects::{BlendMode, EffectSpec, apply_rgba_effect, effects_are_noop};
use crate::eval::{ResolvedElement, SimulatedElement, evaluate_scene_simulated, is_active};
use crate::expand::{ExpandedElement, expand};
use crate::layers3d::resolve_world_matrices;
use crate::lower::{
    MaskApply3d, apply_mask_to_source_3d, render_gradient_ellipse_rgba,
    render_linear_gradient_rgba, shutter_adaptive_sample_count,
};
use crate::math::sin_cos_deg;
use crate::scene3d::{sample_scalar, sample_vec3};
use crate::sim::{BakedSimulation, NormalizedSimulation, bake_simulations};
use crate::spec::{CompileError, NormalizedScene};
use crate::text::{TextRasterParams, rasterize_text};

#[derive(Clone)]
struct CachedQuad {
    texture_id: u32,
    local_min: [f64; 2],
    local_max: [f64; 2],
    center_dim: [f64; 2],
}

/// Stateful streaming compiler for IR v0.2 programs sharing one
/// content-addressed [`ResourcePoolV2`] and asset/source caches across frames.
pub struct V2SceneCompiler {
    scene: NormalizedScene,
    expanded: Vec<ExpandedElement>,
    baked: BakedSimulation,
    assets: CompileAssets,
    pool: ResourcePoolV2,
    tex_by_hash: BTreeMap<[u8; 32], u32>,
    source_cache: BTreeMap<[u8; 32], CachedQuad>,
}

impl V2SceneCompiler {
    /// Creates a streaming compiler for `scene`, resolving relative assets
    /// against `scene.base_dir`.
    pub fn new(scene: &NormalizedScene) -> Result<Self, CompileError> {
        let expanded = expand(scene)?;
        let baked = bake_simulations(scene, &expanded)?;
        let assets = CompileAssets::new(scene.base_dir.clone());
        Ok(Self {
            scene: scene.clone(),
            expanded,
            baked,
            assets,
            pool: ResourcePoolV2::new(),
            tex_by_hash: BTreeMap::new(),
            source_cache: BTreeMap::new(),
        })
    }

    /// Returns the shared content-addressed resource pool compiled so far.
    #[must_use]
    pub fn pool(&self) -> &ResourcePoolV2 {
        &self.pool
    }

    /// Consumes the compiler, returning the shared resource pool.
    #[must_use]
    pub fn into_pool(self) -> ResourcePoolV2 {
        self.pool
    }

    /// Compiles one frame of the scene into an undrawn [`ProgramV2`].
    pub fn compile_frame(&mut self, frame: u64) -> Result<ProgramV2, CompileError> {
        if frame >= self.scene.frames {
            return Err(CompileError::InvalidGeometry {
                id: "<frame>".to_string(),
                message: format!(
                    "frame index {frame} is out of range for scene with {} frames",
                    self.scene.frames
                ),
            });
        }
        let frame_time = frame as f64;
        let header = FrameHeader {
            width: self.scene.width,
            height: self.scene.height,
            frame_index: frame,
            rate: self.scene.fps,
        };
        let simulated_center = evaluate_scene_simulated(&self.expanded, frame_time, &self.baked)?;
        let worlds_center =
            resolve_world_matrices(&self.scene, &self.expanded, &simulated_center, frame_time)?;
        let meta_by_id: BTreeMap<&str, &ExpandedElement> = self
            .expanded
            .iter()
            .map(|element| (element.id.as_str(), element))
            .collect();
        let state_by_id: BTreeMap<&str, &SimulatedElement> = simulated_center
            .iter()
            .map(|item| (item.element.id.as_str(), item))
            .collect();

        // Resolve/cache one element-local source texture per visible element.
        let mut cached: Vec<Option<CachedQuad>> = vec![None; self.expanded.len()];
        for (index, (meta, item)) in self
            .expanded
            .iter()
            .zip(simulated_center.iter())
            .enumerate()
        {
            let resolved = &item.element;
            if !resolved.active || meta.matte_only || resolved.local.opacity <= 0.0 {
                continue;
            }
            if matches!(
                meta.simulation,
                Some(NormalizedSimulation::ParticleEmitter(_))
            ) {
                continue;
            }
            let dim = resolved.dim;
            if dim[0] <= 0.0 || dim[1] <= 0.0 {
                continue;
            }
            let Some(world) = worlds_center.get(resolved.id.as_str()).copied() else {
                continue;
            };
            let key = source_cache_key(
                &self.scene,
                &self.expanded,
                source_max_dim_for_shape(&meta.shape),
                &mut self.assets,
                meta,
                resolved,
                frame_time,
                dim,
                &worlds_center,
            )?;
            if let Some(entry) = self.source_cache.get(&key) {
                cached[index] = Some(CachedQuad {
                    texture_id: entry.texture_id,
                    local_min: entry.local_min,
                    local_max: entry.local_max,
                    center_dim: entry.center_dim,
                });
                continue;
            }
            let built = build_element_texture(
                &self.scene,
                &self.expanded,
                &mut self.assets,
                source_max_dim_for_shape(&meta.shape),
                meta,
                resolved,
                frame_time,
                dim,
                &world,
                &worlds_center,
                &meta_by_id,
                &state_by_id,
            )?;
            let texture_id =
                intern_rgba_buffer(&mut self.pool, &mut self.tex_by_hash, &built.padded)?;
            let entry = CachedQuad {
                texture_id,
                local_min: built.local_min,
                local_max: built.local_max,
                center_dim: dim,
            };
            self.source_cache.insert(key, entry);
            cached[index] = Some(CachedQuad {
                texture_id,
                local_min: built.local_min,
                local_max: built.local_max,
                center_dim: dim,
            });
        }

        let mut ops = Vec::new();
        let camera = self.scene.camera3d.as_ref();
        let uses_physical = camera.is_some_and(|camera| camera.uses_physical_optics());
        let adaptive_samples = if uses_physical {
            match camera.and_then(|camera| camera.shutter) {
                Some(_) => shutter_adaptive_sample_count(
                    &self.scene,
                    &self.expanded,
                    &self.baked,
                    frame_time,
                )?,
                None => 1,
            }
        } else {
            1
        };
        let only_shutter_optics = camera.is_some_and(|camera| {
            camera.exposure_ev.abs() <= 1.0e-12
                && camera.tone_map == ToneMap::None
                && camera.lens.is_none()
                && camera.bloom.is_none()
        });
        let use_physical = uses_physical && !(only_shutter_optics && adaptive_samples == 1);

        if use_physical {
            let camera_optics = camera.ok_or_else(|| CompileError::InvalidGeometry {
                id: "<camera3d>".to_string(),
                message: "physical camera path requires camera3d".to_string(),
            })?;
            let mut shutter = camera_optics.shutter.unwrap_or_default();
            shutter.samples = adaptive_samples.max(1);
            let sample_times = crate::camera_optics::shutter_sample_times(frame_time, &shutter);
            let sample_count =
                u32::try_from(sample_times.len()).map_err(|_| CompileError::InvalidGeometry {
                    id: "<camera3d.shutter>".to_string(),
                    message: "shutter sample count does not fit u32".to_string(),
                })?;
            ops.push(OpV2::BeginShutter {
                samples: sample_count,
                background: self.scene.background.0,
            });
            for sample_time in sample_times {
                let simulated = evaluate_scene_simulated(&self.expanded, sample_time, &self.baked)?;
                let worlds =
                    resolve_world_matrices(&self.scene, &self.expanded, &simulated, sample_time)?;
                let sample_camera = resolve_camera_v2(&self.scene, sample_time)?;
                ops.push(OpV2::SetCamera(sample_camera));
                for (index, ((meta, item), cached_quad)) in self
                    .expanded
                    .iter()
                    .zip(simulated.iter())
                    .zip(cached.iter())
                    .enumerate()
                {
                    let _ = index;
                    let Some(quad) = cached_quad else {
                        continue;
                    };
                    let resolved = &item.element;
                    if !resolved.active || meta.matte_only || resolved.local.opacity <= 0.0 {
                        continue;
                    }
                    let Some(world_s) = worlds.get(resolved.id.as_str()).copied() else {
                        continue;
                    };
                    emit_draw_quad(
                        &mut ops,
                        meta,
                        resolved,
                        quad,
                        world_s,
                        &sample_camera,
                        self.scene.height,
                    )?;
                }
                ops.push(OpV2::EndShutterSample);
            }
            if let Some(lens) = &camera_optics.lens {
                let manual_focus = match lens.focus_mode {
                    FocusMode::AutofocusCenter => None,
                    FocusMode::Manual | FocusMode::AutofocusTarget => lens
                        .focus_distance
                        .as_ref()
                        .map(|channel| sample_scalar(channel, frame_time, [0, self.scene.frames])),
                };
                let emit_dof = lens.focus_mode == FocusMode::AutofocusCenter
                    || manual_focus
                        .is_some_and(|focus| focus.is_finite() && focus > lens.focal_length_mm);
                if emit_dof {
                    ops.push(OpV2::PostOp(PostOpV2::Dof {
                        focal_length_mm: lens.focal_length_mm,
                        sensor_width_mm: lens.sensor_width_mm,
                        f_stop: lens.f_stop,
                        max_coc_px: lens.max_coc_px,
                        focus_distance: manual_focus.filter(|focus| *focus > lens.focal_length_mm),
                    }));
                }
            }
            ops.push(OpV2::PostOp(PostOpV2::Exposure {
                ev: camera_optics.exposure_ev,
            }));
            if let Some(bloom) = &camera_optics.bloom {
                ops.push(OpV2::PostOp(PostOpV2::Bloom {
                    threshold: bloom.threshold,
                    soft_knee: bloom.soft_knee,
                    intensity: bloom.intensity,
                    octaves: bloom.octaves,
                }));
            }
            ops.push(OpV2::PostOp(PostOpV2::ToneMap {
                mode: map_tone_map(camera_optics.tone_map),
            }));
        } else {
            ops.push(OpV2::Clear {
                rgb: self.scene.background.0,
            });
            let frame_camera = resolve_camera_v2(&self.scene, frame_time)?;
            ops.push(OpV2::SetCamera(frame_camera));
            for ((meta, item), cached_quad) in self
                .expanded
                .iter()
                .zip(simulated_center.iter())
                .zip(cached.iter())
            {
                let Some(quad) = cached_quad else {
                    continue;
                };
                let resolved = &item.element;
                let Some(world) = worlds_center.get(resolved.id.as_str()).copied() else {
                    continue;
                };
                emit_draw_quad(
                    &mut ops,
                    meta,
                    resolved,
                    quad,
                    world,
                    &frame_camera,
                    self.scene.height,
                )?;
            }
        }

        // Fast particle emitters composite in display space after the camera
        // optical chain and before global post effects.
        self.emit_particles(frame, &mut ops)?;

        // Global post-processing stack.
        for effect in &self.scene.post_effects {
            ops.push(OpV2::PostOp(map_post_effect(effect)?));
        }

        let program = ProgramV2 { header, ops };
        program.validate_references(&self.pool)?;
        Ok(program)
    }

    fn emit_particles(&mut self, frame: u64, ops: &mut Vec<OpV2>) -> Result<(), CompileError> {
        let time = frame as f64;
        let mut emitted_camera = false;
        let needs_soft_sprite = self.expanded.iter().any(|element| {
            matches!(
                element.simulation,
                Some(NormalizedSimulation::ParticleEmitter(ref emitter)) if emitter.soft
            ) && is_active(element.range, time)
        });
        let soft_sprite_id = if needs_soft_sprite {
            Some(self.intern_soft_sprite()?)
        } else {
            None
        };
        for element in &self.expanded {
            if !matches!(
                element.simulation,
                Some(NormalizedSimulation::ParticleEmitter(_))
            ) || !is_active(element.range, time)
            {
                continue;
            }
            let fast = element.shape.is_fast_rect()
                && element.mask.is_none()
                && effects_are_noop(&element.effects)
                && element.blend == BlendMode::Normal
                && element.parent.is_none();
            if !fast {
                return Err(CompileError::UnsupportedFeature {
                    id: element.id.clone(),
                    frame,
                    feature: "non-fast particle emitter in IR v0.2",
                });
            }
            let Some(particles) = self
                .baked
                .state(frame as usize, &element.id)
                .and_then(|state| state.particles.as_ref())
            else {
                continue;
            };
            if particles.is_empty() {
                continue;
            }
            if !emitted_camera {
                ops.push(OpV2::SetCamera(screen_space_camera(
                    self.scene.width,
                    self.scene.height,
                )?));
                emitted_camera = true;
            }
            let soft = matches!(
                element.simulation,
                Some(NormalizedSimulation::ParticleEmitter(ref emitter)) if emitter.soft
            );
            let sprite_id = if soft { soft_sprite_id } else { None };
            for particle in particles {
                let (x0, y0, x1, y1) = if soft {
                    let center = [
                        particle.pos[0] + particle.dim[0] * 0.5,
                        particle.pos[1] + particle.dim[1] * 0.5,
                    ];
                    let radius = (particle.dim[0].min(particle.dim[1]) * 0.5).max(0.5);
                    (
                        center[0] - radius,
                        center[1] - radius,
                        center[0] + radius,
                        center[1] + radius,
                    )
                } else {
                    (
                        particle.pos[0],
                        particle.pos[1],
                        particle.pos[0] + particle.dim[0],
                        particle.pos[1] + particle.dim[1],
                    )
                };
                let corners =
                    screen_rect_corners(self.scene.width, self.scene.height, x0, y0, x1, y1);
                let texture = if soft { sprite_id } else { None };
                let tint = [particle.rgb.0[0], particle.rgb.0[1], particle.rgb.0[2], 255];
                ops.push(OpV2::DrawQuad3D(DrawQuad3DV2 {
                    corners,
                    texture,
                    tint,
                    opacity: 255,
                    blend: BlendModeV2::SrcOver,
                    mask: None,
                    mask_mode: MaskModeV2::Alpha,
                    depth_test: false,
                }));
            }
        }
        Ok(())
    }

    fn intern_soft_sprite(&mut self) -> Result<u32, CompileError> {
        const SIZE: usize = 64;
        let mut pixels = Vec::with_capacity(SIZE * SIZE * 4);
        for py in 0..SIZE {
            for px in 0..SIZE {
                let dx = (px as f64 + 0.5) / SIZE as f64 * 2.0 - 1.0;
                let dy = (py as f64 + 0.5) / SIZE as f64 * 2.0 - 1.0;
                let dist_sq = dx * dx + dy * dy;
                let alpha = if dist_sq >= 1.0 {
                    0.0
                } else {
                    let t = 1.0 - dist_sq;
                    (t * t).clamp(0.0, 1.0)
                };
                pixels.push(255);
                pixels.push(255);
                pixels.push(255);
                pixels.push((alpha * 255.0).round() as u8);
            }
        }
        let digest: [u8; 32] = Sha256::digest(&pixels).into();
        if let Some(&existing) = self.tex_by_hash.get(&digest) {
            return Ok(existing);
        }
        let id =
            u32::try_from(self.pool.textures.len()).map_err(|_| CompileError::InvalidGeometry {
                id: "<pool>".to_string(),
                message: "IR v0.2 texture pool exceeds u32 capacity".to_string(),
            })?;
        let tex = TextureV2::new(
            id,
            SIZE as u32,
            SIZE as u32,
            PixelFormat::Rgba8Unorm,
            ColorSpace::Srgb,
            pixels,
        )?;
        self.pool.textures.push(tex);
        self.tex_by_hash.insert(digest, id);
        Ok(id)
    }
}

#[allow(clippy::too_many_arguments)]
fn source_max_dim_for_shape(shape: &ShapeSpec) -> usize {
    match shape {
        ShapeSpec::Text { .. } | ShapeSpec::SvgPath { .. } => 1024,
        ShapeSpec::Image { .. } => 1536,
        ShapeSpec::Video { .. } => 1024,
        _ => 2048,
    }
}

#[allow(clippy::too_many_arguments)]
fn source_cache_key(
    _scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    max_source_dim: usize,
    assets: &mut CompileAssets,
    meta: &ExpandedElement,
    resolved: &ResolvedElement,
    time: f64,
    dim: [f64; 2],
    worlds: &BTreeMap<String, crate::scene3d::Mat4>,
) -> Result<[u8; 32], CompileError> {
    let mut hasher = Sha256::new();
    hasher.update(meta.id.as_bytes());
    hasher.update(shape_fingerprint(&meta.shape, meta, time, assets)?);
    hasher.update((dim[0].to_bits()).to_le_bytes());
    hasher.update((dim[1].to_bits()).to_le_bytes());
    hasher.update(resolved.rgb.0);
    hasher.update(format!("{:?}", baked_effects(meta)).as_bytes());
    hasher.update(format!("{:?}", meta.sampling).as_bytes());
    hasher.update(max_source_dim.to_le_bytes());
    if let Some(mask) = &meta.mask {
        hasher.update(mask.mode_token().as_bytes());
        hasher.update(mask.target.as_bytes());
        if let Some(entry) = expanded.iter().find(|e| e.id == mask.target) {
            hasher.update(shape_fingerprint(&entry.shape, entry, time, assets)?);
        }
        if let Some(world) = worlds.get(mask.target.as_str()) {
            for row in &world.m {
                for value in row {
                    hasher.update(value.to_bits().to_le_bytes());
                }
            }
        }
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Ok(digest)
}

#[allow(clippy::too_many_arguments)]
fn build_element_texture(
    scene: &NormalizedScene,
    _expanded: &[ExpandedElement],
    assets: &mut CompileAssets,
    max_source_dim: usize,
    meta: &ExpandedElement,
    resolved: &ResolvedElement,
    time: f64,
    dim: [f64; 2],
    world: &crate::scene3d::Mat4,
    worlds: &BTreeMap<String, crate::scene3d::Mat4>,
    meta_by_id: &BTreeMap<&str, &ExpandedElement>,
    state_by_id: &BTreeMap<&str, &SimulatedElement>,
) -> Result<BuiltTexture, CompileError> {
    let original_dims = [
        dim[0].round().max(1.0) as usize,
        dim[1].round().max(1.0) as usize,
    ];
    let max_original = original_dims[0].max(original_dims[1]);
    let factor = if max_original > max_source_dim {
        max_source_dim as f64 / max_original as f64
    } else {
        1.0
    };
    let scaled_dim = [
        (dim[0] * factor).round().max(1.0),
        (dim[1] * factor).round().max(1.0),
    ];
    let local_time = meta.time_remap.local_time_f64(time);
    let base = build_unpadded_source(scene, assets, meta, resolved, time, dim, scaled_dim, factor)?;
    let scaled_effects: Vec<EffectSpec> = baked_effects(meta)
        .iter()
        .map(|effect| scale_effect(effect, factor))
        .collect();
    let mut source = base;
    let base_width = source.width;
    let base_height = source.height;
    let pad = usize::try_from(effect_padding(&scaled_effects)).unwrap_or(0);
    if pad > 0 {
        let padded_w = base_width.saturating_add(pad.saturating_mul(2));
        let padded_h = base_height.saturating_add(pad.saturating_mul(2));
        let mut padded = RgbaBuffer::new(padded_w, padded_h);
        for y in 0..base_height {
            for x in 0..base_width {
                padded.pixels[(y + pad) * padded_w + x + pad] = source.pixels[y * base_width + x];
            }
        }
        source = padded;
    }
    for effect in &scaled_effects {
        apply_rgba_effect(&mut source.pixels, source.width, source.height, effect)?;
    }
    let scale_x = if base_width > 0 {
        dim[0] / base_width as f64
    } else {
        1.0
    };
    let scale_y = if base_height > 0 {
        dim[1] / base_height as f64
    } else {
        1.0
    };
    let pad_f = pad as f64;
    let local_min = [-pad_f * scale_x, -pad_f * scale_y];
    let local_size = [
        dim[0] + 2.0 * pad_f * scale_x,
        dim[1] + 2.0 * pad_f * scale_y,
    ];
    if meta.mask.is_some() {
        apply_mask_to_source_3d(MaskApply3d {
            source: &mut source,
            local_min,
            local_size,
            element_world_3d: world,
            worlds,
            meta,
            meta_by_id,
            state_by_id,
            scene,
            assets,
            time,
            id: &resolved.id,
        })?;
    }
    let _ = local_time;
    Ok(BuiltTexture {
        padded: source,
        local_min,
        local_max: [local_min[0] + local_size[0], local_min[1] + local_size[1]],
    })
}

struct BuiltTexture {
    padded: RgbaBuffer,
    local_min: [f64; 2],
    local_max: [f64; 2],
}

/// Emits one frame of `scene` as an undrawn [`ProgramV2`] paired with a
/// deduplicated [`ResourcePoolV2`].
pub fn compile_frame_to_v2(
    scene: &NormalizedScene,
    frame: u64,
) -> Result<(ProgramV2, ResourcePoolV2), CompileError> {
    let mut compiler = V2SceneCompiler::new(scene)?;
    let program = compiler.compile_frame(frame)?;
    let pool = compiler.into_pool();
    Ok((program, pool))
}

/// Emits every frame of `scene` as undrawn [`ProgramV2`] programs sharing one
/// content-addressed [`ResourcePoolV2`] (identical textures are stored once).
pub fn compile_scene_to_v2(
    scene: &NormalizedScene,
) -> Result<(Vec<ProgramV2>, ResourcePoolV2), CompileError> {
    let mut compiler = V2SceneCompiler::new(scene)?;
    let mut programs = Vec::with_capacity(usize::try_from(scene.frames).unwrap_or(0));
    for frame in 0..scene.frames {
        programs.push(compiler.compile_frame(frame)?);
    }
    let pool = compiler.into_pool();
    Ok((programs, pool))
}

fn emit_draw_quad(
    ops: &mut Vec<OpV2>,
    meta: &ExpandedElement,
    resolved: &ResolvedElement,
    quad: &CachedQuad,
    world: crate::scene3d::Mat4,
    camera: &CameraV2,
    frame_height: u32,
) -> Result<(), CompileError> {
    let dim = resolved.dim;
    let rx = if quad.center_dim[0] > 0.0 {
        dim[0] / quad.center_dim[0]
    } else {
        1.0
    };
    let ry = if quad.center_dim[1] > 0.0 {
        dim[1] / quad.center_dim[1]
    } else {
        1.0
    };
    let local_min = [quad.local_min[0] * rx, quad.local_min[1] * ry];
    let local_max = [quad.local_max[0] * rx, quad.local_max[1] * ry];
    let corners = [
        world.transform_point([local_min[0], local_min[1], 0.0]),
        world.transform_point([local_max[0], local_min[1], 0.0]),
        world.transform_point([local_max[0], local_max[1], 0.0]),
        world.transform_point([local_min[0], local_max[1], 0.0]),
    ];
    let opacity = (resolved.local.opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    if opacity == 0 {
        return Ok(());
    }
    let blend = map_blend(&resolved.id, meta.blend)?;
    if let Some(deferred) = deferred_effects(meta) {
        let local_width = local_max[0] - local_min[0];
        let local_height = local_max[1] - local_min[1];
        let screen_scale = deferred_screen_scale(
            &corners,
            local_width,
            local_height,
            camera,
            frame_height,
            &resolved.id,
        )?;
        let mut post_ops = Vec::with_capacity(deferred.len());
        for effect in deferred {
            post_ops.push(scaled_deferred_post_op(effect, screen_scale, &resolved.id)?);
        }
        ops.push(OpV2::PushTarget);
        ops.push(OpV2::DrawQuad3D(DrawQuad3DV2 {
            corners,
            texture: Some(quad.texture_id),
            tint: [255, 255, 255, 255],
            opacity: 255,
            blend: BlendModeV2::SrcOver,
            mask: None,
            mask_mode: MaskModeV2::Alpha,
            depth_test: false,
        }));
        for post_op in post_ops {
            ops.push(OpV2::PostOp(post_op));
        }
        ops.push(OpV2::PopTarget);
        ops.push(OpV2::CompositeTarget {
            source: 1,
            blend,
            opacity,
            matte: MatteMode::Alpha,
        });
        return Ok(());
    }
    ops.push(OpV2::DrawQuad3D(DrawQuad3DV2 {
        corners,
        texture: Some(quad.texture_id),
        tint: [255, 255, 255, 255],
        opacity,
        blend,
        mask: None,
        mask_mode: MaskModeV2::Alpha,
        depth_test: meta.depth_test,
    }));
    Ok(())
}

fn is_deferred_effect(effect: &EffectSpec) -> bool {
    matches!(
        effect,
        EffectSpec::Glow { .. } | EffectSpec::GaussianBlur { .. }
    )
}

fn deferred_effects(meta: &ExpandedElement) -> Option<Vec<&EffectSpec>> {
    let mut deferred = Vec::new();
    for effect in &meta.effects {
        if matches!(effect, EffectSpec::MotionBlur { .. }) {
            continue;
        }
        if is_deferred_effect(effect) {
            deferred.push(effect);
        } else {
            return None;
        }
    }
    if deferred.is_empty() {
        None
    } else {
        Some(deferred)
    }
}

fn baked_effects(meta: &ExpandedElement) -> Vec<EffectSpec> {
    let defer = deferred_effects(meta).is_some();
    meta.effects
        .iter()
        .filter(|effect| !matches!(effect, EffectSpec::MotionBlur { .. }))
        .filter(|effect| !(defer && is_deferred_effect(effect)))
        .cloned()
        .collect()
}

fn deferred_screen_scale(
    corners: &[[f64; 3]; 4],
    local_width: f64,
    local_height: f64,
    camera: &CameraV2,
    frame_height: u32,
    id: &str,
) -> Result<f64, CompileError> {
    let err = |message: String| CompileError::InvalidGeometry {
        id: id.to_string(),
        message,
    };
    if !local_width.is_finite()
        || !local_height.is_finite()
        || local_width <= 0.0
        || local_height <= 0.0
    {
        return Err(err(format!(
            "deferred effect quad has degenerate local extent {local_width}x{local_height}"
        )));
    }
    for (index, corner) in corners.iter().enumerate() {
        if corner.iter().any(|value| !value.is_finite()) {
            return Err(err(format!(
                "deferred effect quad corner {index} has a non-finite coordinate"
            )));
        }
    }
    let edge_width = distance3(corners[0], corners[1]);
    let edge_height = distance3(corners[0], corners[3]);
    if !edge_width.is_finite() || !edge_height.is_finite() {
        return Err(err(
            "deferred effect quad edge length is not finite".to_string()
        ));
    }
    let world_scale = ((edge_width / local_width) * (edge_height / local_height)).sqrt();
    if !world_scale.is_finite() {
        return Err(err("deferred effect world scale is not finite".to_string()));
    }
    let direction = [
        camera.target[0] - camera.pos[0],
        camera.target[1] - camera.pos[1],
        camera.target[2] - camera.pos[2],
    ];
    let direction_len = dot3(direction, direction).sqrt();
    if !direction_len.is_finite() || direction_len <= 1.0e-12 {
        return Err(err("camera view direction is degenerate".to_string()));
    }
    let forward = [
        direction[0] / direction_len,
        direction[1] / direction_len,
        direction[2] / direction_len,
    ];
    let center = [
        (corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]) * 0.25,
        (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]) * 0.25,
        (corners[0][2] + corners[1][2] + corners[2][2] + corners[3][2]) * 0.25,
    ];
    let relative = [
        center[0] - camera.pos[0],
        center[1] - camera.pos[1],
        center[2] - camera.pos[2],
    ];
    let cam_z = dot3(relative, forward);
    if !cam_z.is_finite() || cam_z <= 0.0 {
        return Err(err(format!(
            "deferred effect camera depth must be finite and positive, found {cam_z}"
        )));
    }
    let (sin_half, cos_half) = sin_cos_deg(camera.fov_deg * 0.5);
    if sin_half.abs() <= 1.0e-12 {
        return Err(err(format!(
            "camera fov_deg {} is degenerate",
            camera.fov_deg
        )));
    }
    let focal = cos_half / sin_half;
    if !focal.is_finite() || focal <= 0.0 {
        return Err(err(format!(
            "camera fov_deg {} yields a degenerate focal length",
            camera.fov_deg
        )));
    }
    let px_per_world = focal * f64::from(frame_height) * 0.5 / cam_z;
    if !px_per_world.is_finite() || px_per_world <= 0.0 {
        return Err(err(format!(
            "deferred effect perspective scale must be finite and positive, found {px_per_world}"
        )));
    }
    let screen_scale = world_scale * px_per_world;
    if !screen_scale.is_finite() {
        return Err(err(
            "deferred effect local-to-pixel scale is not finite".to_string()
        ));
    }
    Ok(screen_scale.max(0.0))
}

fn scaled_deferred_post_op(
    effect: &EffectSpec,
    screen_scale: f64,
    id: &str,
) -> Result<PostOpV2, CompileError> {
    let scaled = match effect {
        EffectSpec::GaussianBlur { radius } => EffectSpec::GaussianBlur {
            radius: scaled_effect_radius(*radius, screen_scale, id)?,
        },
        EffectSpec::Glow {
            threshold,
            softness,
            radius,
            intensity,
            color,
        } => EffectSpec::Glow {
            threshold: *threshold,
            softness: *softness,
            radius: scaled_effect_radius(*radius, screen_scale, id)?,
            intensity: *intensity,
            color: *color,
        },
        other => {
            return Err(CompileError::InvalidEffect {
                id: id.to_string(),
                message: format!(
                    "deferred element effect `{other:?}` is not glow or gaussian_blur"
                ),
            });
        }
    };
    map_post_effect(&scaled)
}

fn scaled_effect_radius(radius: f64, screen_scale: f64, id: &str) -> Result<f64, CompileError> {
    let effective = radius * screen_scale;
    if !effective.is_finite() {
        return Err(CompileError::InvalidEffect {
            id: id.to_string(),
            message: format!(
                "deferred effect radius {radius} scaled by {screen_scale} is not finite"
            ),
        });
    }
    Ok(effective.max(0.0))
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn distance3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn resolve_camera_v2(scene: &NormalizedScene, time: f64) -> Result<CameraV2, CompileError> {
    let range = [0, scene.frames];
    let cam = match &scene.camera3d {
        Some(c) => CameraV2 {
            pos: sample_vec3(&c.pos, time, range),
            target: sample_vec3(&c.target, time, range),
            up: sample_vec3(&c.up, time, range),
            fov_deg: sample_scalar(&c.fov_deg, time, range),
            near: sample_scalar(&c.near, time, range),
            far: sample_scalar(&c.far, time, range),
        },
        None => {
            let fov = 45.0_f64;
            let (sin_half, cos_half) = sin_cos_deg(fov * 0.5);
            let focal = cos_half / sin_half;
            let distance = focal * scene.height as f64 * 0.5;
            CameraV2 {
                pos: [0.0, 0.0, distance],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: fov,
                near: 0.1,
                far: (distance * 4.0).max(1000.0),
            }
        }
    };
    cam.validate()?;
    Ok(cam)
}

fn screen_space_camera(width: u32, height: u32) -> Result<CameraV2, CompileError> {
    let fov = 45.0_f64;
    let (sin_half, cos_half) = sin_cos_deg(fov * 0.5);
    let focal = cos_half / sin_half;
    let aspect = f64::from(width.max(1)) / f64::from(height.max(1));
    // Choose distance so 1 world unit maps to 1 vertical pixel and the
    // horizontal scale matches the vertical scale.
    let distance = focal * f64::from(height.max(1)) * 0.5;
    let cam = CameraV2 {
        pos: [0.0, 0.0, distance],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: fov,
        near: 0.1,
        far: (distance * 4.0).max(1000.0),
    };
    cam.validate()?;
    let _ = aspect;
    Ok(cam)
}

fn screen_rect_corners(
    width: u32,
    height: u32,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> [[f64; 3]; 4] {
    let half_w = f64::from(width) * 0.5;
    let half_h = f64::from(height) * 0.5;
    [
        [x0 - half_w, half_h - y0, 0.0],
        [x1 - half_w, half_h - y0, 0.0],
        [x1 - half_w, half_h - y1, 0.0],
        [x0 - half_w, half_h - y1, 0.0],
    ]
}

fn map_blend(id: &str, mode: BlendMode) -> Result<BlendModeV2, CompileError> {
    match mode {
        BlendMode::Normal => Ok(BlendModeV2::SrcOver),
        BlendMode::Multiply => Ok(BlendModeV2::Multiply),
        BlendMode::Screen => Ok(BlendModeV2::Screen),
        BlendMode::Add => Ok(BlendModeV2::Add),
        BlendMode::Overlay => Ok(BlendModeV2::Overlay),
        BlendMode::Difference => Ok(BlendModeV2::Difference),
        #[allow(unreachable_patterns)]
        other => Err(CompileError::InvalidGeometry {
            id: id.to_string(),
            message: format!("IR v0.2 emitter does not support blend mode `{other:?}`"),
        }),
    }
}

fn map_tone_map(mode: ToneMap) -> ToneMapMode {
    match mode {
        ToneMap::None => ToneMapMode::None,
        ToneMap::Reinhard => ToneMapMode::Reinhard,
        ToneMap::AcesFilmic => ToneMapMode::AcesFilmic,
        ToneMap::Agx => ToneMapMode::Agx,
    }
}

fn map_post_effect(effect: &EffectSpec) -> Result<PostOpV2, CompileError> {
    match effect {
        EffectSpec::Invert { amount } => Ok(PostOpV2::Invert { amount: *amount }),
        EffectSpec::GaussianBlur { radius } => Ok(PostOpV2::GaussianBlur { radius: *radius }),
        EffectSpec::Glow {
            threshold,
            softness,
            radius,
            intensity,
            color,
        } => Ok(PostOpV2::Glow {
            threshold: *threshold,
            softness: *softness,
            radius: *radius,
            intensity: *intensity,
            tint: color.map(|rgb| rgb.0),
        }),
        EffectSpec::HazeFlare {
            strength,
            reflection,
            tint_r,
            tint_g,
            tint_b,
            spillage,
            softness,
            reach,
            exposure,
            reflection_exposure,
        } => Ok(PostOpV2::HazeFlare {
            strength: *strength,
            reflection: *reflection,
            tint_r: *tint_r,
            tint_g: *tint_g,
            tint_b: *tint_b,
            spillage: *spillage,
            softness: *softness,
            reach: *reach,
            exposure: *exposure,
            reflection_exposure: *reflection_exposure,
        }),
        EffectSpec::HueSaturation {
            hue,
            saturation,
            lightness,
        } => Ok(PostOpV2::HueSaturation {
            hue: *hue,
            saturation: *saturation,
            lightness: *lightness,
        }),
        EffectSpec::Sharpen { amount } => Ok(PostOpV2::Sharpen { amount: *amount }),
        EffectSpec::UnsharpMask {
            amount,
            radius,
            threshold,
        } => Ok(PostOpV2::UnsharpMask {
            amount: *amount,
            radius: *radius,
            threshold: *threshold,
        }),
        other => Err(CompileError::InvalidEffect {
            id: "<post_effects>".to_string(),
            message: format!("IR v0.2 post-op emitter does not support effect `{other:?}`"),
        }),
    }
}

fn scale_effect(effect: &EffectSpec, factor: f64) -> EffectSpec {
    if (factor - 1.0).abs() <= 1e-12 {
        return effect.clone();
    }
    match effect {
        EffectSpec::BoxBlur { radius } => EffectSpec::BoxBlur {
            radius: ((*radius as f64) * factor).round().max(1.0) as u32,
        },
        EffectSpec::GaussianBlur { radius } => EffectSpec::GaussianBlur {
            radius: radius * factor,
        },
        EffectSpec::Glow {
            threshold,
            softness,
            radius,
            intensity,
            color,
        } => EffectSpec::Glow {
            threshold: *threshold,
            softness: *softness,
            radius: radius * factor,
            intensity: *intensity,
            color: *color,
        },
        EffectSpec::UnsharpMask {
            amount,
            radius,
            threshold,
        } => EffectSpec::UnsharpMask {
            amount: *amount,
            radius: radius * factor,
            threshold: *threshold,
        },
        EffectSpec::DropShadow {
            offset,
            radius,
            color,
            opacity,
        } => EffectSpec::DropShadow {
            offset: [offset[0] * factor, offset[1] * factor],
            radius: radius * factor,
            color: *color,
            opacity: *opacity,
        },
        EffectSpec::Stroke {
            width,
            color,
            opacity,
        } => EffectSpec::Stroke {
            width: width * factor,
            color: *color,
            opacity: *opacity,
        },
        other => other.clone(),
    }
}

fn shape_fingerprint(
    shape: &ShapeSpec,
    meta: &ExpandedElement,
    time: f64,
    assets: &mut CompileAssets,
) -> Result<Vec<u8>, CompileError> {
    let local_time = meta.time_remap.local_time_f64(time);
    let text = match shape {
        ShapeSpec::Text {
            content,
            font_path,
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
            let time_bits = if animators.is_empty() && typewriter.is_none() {
                0.0_f64
            } else {
                local_time
            };
            format!(
                "text|{content:?}|{font_path:?}|{font_size:?}|{color:?}|{letter_spacing:?}|{line_height:?}|{align:?}|{progress:?}|{overflow:?}|{animators:?}|{:?}",
                time_bits.to_bits()
            )
        }
        ShapeSpec::Image { path, fit } => format!("image|{path:?}|{fit:?}"),
        ShapeSpec::Video {
            path,
            start_frame,
            speed,
            loop_clip,
        } => {
            let frame_index = video_source_frame(
                assets,
                &meta.id,
                path,
                *start_frame,
                *speed,
                *loop_clip,
                local_time,
                meta.local_range,
            )?;
            format!("video|{path:?}|{start_frame}|{speed:?}|{loop_clip}|{frame_index}")
        }
        ShapeSpec::SvgPath { data, fill, stroke } => {
            format!("svg|{data:?}|{fill:?}|{stroke:?}")
        }
        ShapeSpec::LinearGradient { start, end, angle } => {
            format!("lingrad|{start:?}|{end:?}|{angle:?}")
        }
        ShapeSpec::GradientEllipse { start, end, angle } => {
            format!("gradellipse|{start:?}|{end:?}|{angle:?}")
        }
        other => format!("shape|{other:?}"),
    };
    Ok(text.into_bytes())
}

#[allow(clippy::too_many_arguments)]
fn build_unpadded_source(
    scene: &NormalizedScene,
    assets: &mut CompileAssets,
    meta: &ExpandedElement,
    resolved: &ResolvedElement,
    time: f64,
    dim: [f64; 2],
    scaled_dim: [f64; 2],
    factor: f64,
) -> Result<RgbaBuffer, CompileError> {
    let local_time = meta.time_remap.local_time_f64(time);
    let original_w = dim[0].round().max(1.0) as usize;
    let original_h = dim[1].round().max(1.0) as usize;
    let scaled_w = scaled_dim[0].round().max(1.0) as usize;
    let scaled_h = scaled_dim[1].round().max(1.0) as usize;
    match &meta.shape {
        ShapeSpec::Text {
            content,
            font_path,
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
            let source = rasterize_text(&TextRasterParams {
                id: &resolved.id,
                content,
                font_path: font_path.as_deref(),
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
            })?;
            Ok(resample_if_needed(source, scaled_w, scaled_h))
        }
        ShapeSpec::Image { path, fit } => {
            render_image(assets, &resolved.id, path, *fit, scaled_dim)
        }
        ShapeSpec::SvgPath { data, fill, stroke } => {
            let source = render_svg_path(&resolved.id, data, *fill, *stroke, dim)?;
            Ok(resample_if_needed(source, scaled_w, scaled_h))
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
            Ok(render_decoded_image(&decoded, FitMode::Contain, scaled_dim))
        }
        ShapeSpec::LinearGradient { start, end, angle } => Ok(render_linear_gradient_rgba(
            scaled_dim, *start, *end, *angle,
        )),
        ShapeSpec::GradientEllipse { start, end, angle } => Ok(render_gradient_ellipse_rgba(
            scaled_dim, *start, *end, *angle,
        )),
        ShapeSpec::Model3d { .. } => Err(CompileError::InvalidShape {
            id: resolved.id.clone(),
            message: "IR v0.2 emitter does not support model3d shapes".to_string(),
        }),
        _ => {
            let mut buffer = RgbaBuffer::new(original_w, original_h);
            let color = [
                f64::from(resolved.rgb.0[0]) / 255.0,
                f64::from(resolved.rgb.0[1]) / 255.0,
                f64::from(resolved.rgb.0[2]) / 255.0,
            ];
            for py in 0..original_h {
                for px in 0..original_w {
                    let coverage = match meta.sampling {
                        SamplingMode::Nearest => {
                            let local = [
                                (px as f64 + 0.5) / original_w as f64 * dim[0],
                                (py as f64 + 0.5) / original_h as f64 * dim[1],
                            ];
                            if shape_contains(&meta.shape, local, dim) {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        SamplingMode::Bilinear => {
                            let mut hits = 0_u32;
                            for sy in 0..2 {
                                for sx in 0..2 {
                                    let local = [
                                        (px as f64 + 0.25 + 0.5 * sx as f64) / original_w as f64
                                            * dim[0],
                                        (py as f64 + 0.25 + 0.5 * sy as f64) / original_h as f64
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
            let _ = (factor, scaled_dim);
            Ok(resample_if_needed(buffer, scaled_w, scaled_h))
        }
    }
}

fn resample_if_needed(buffer: RgbaBuffer, out_w: usize, out_h: usize) -> RgbaBuffer {
    if buffer.width == out_w && buffer.height == out_h {
        return buffer;
    }
    let mut out = RgbaBuffer::new(out_w.max(1), out_h.max(1));
    for py in 0..out.height {
        for px in 0..out.width {
            let u = (px as f64 + 0.5) / out.width as f64;
            let v = (py as f64 + 0.5) / out.height as f64;
            out.pixels[py * out.width + px] = buffer.sample_normalized(u, v);
        }
    }
    out
}

fn intern_rgba_buffer(
    pool: &mut ResourcePoolV2,
    tex_by_hash: &mut BTreeMap<[u8; 32], u32>,
    buf: &RgbaBuffer,
) -> Result<u32, CompileError> {
    let mut pixels = Vec::with_capacity(buf.pixels.len().saturating_mul(4));
    for p in &buf.pixels {
        let a = p[3].clamp(0.0, 1.0);
        // Convert premultiplied float RGBA -> straight RGBA8 expected by IR v0.2.
        let (r, g, b) = if a > 1e-12 {
            (
                (p[0] / a).clamp(0.0, 1.0),
                (p[1] / a).clamp(0.0, 1.0),
                (p[2] / a).clamp(0.0, 1.0),
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        pixels.push((r * 255.0).round() as u8);
        pixels.push((g * 255.0).round() as u8);
        pixels.push((b * 255.0).round() as u8);
        pixels.push((a * 255.0).round() as u8);
    }
    let digest: [u8; 32] = Sha256::digest(&pixels).into();
    if let Some(&existing) = tex_by_hash.get(&digest) {
        return Ok(existing);
    }
    let id = u32::try_from(pool.textures.len()).map_err(|_| CompileError::InvalidGeometry {
        id: "<pool>".to_string(),
        message: "IR v0.2 texture pool exceeds u32 capacity".to_string(),
    })?;
    let tex = TextureV2::new(
        id,
        u32::try_from(buf.width).map_err(|_| CompileError::InvalidGeometry {
            id: "<texture>".to_string(),
            message: "texture width exceeds u32".to_string(),
        })?,
        u32::try_from(buf.height).map_err(|_| CompileError::InvalidGeometry {
            id: "<texture>".to_string(),
            message: "texture height exceeds u32".to_string(),
        })?,
        PixelFormat::Rgba8Unorm,
        ColorSpace::Srgb,
        pixels,
    )?;
    pool.textures.push(tex);
    tex_by_hash.insert(digest, id);
    Ok(id)
}

/// Helper used by the mask cache key to map a composite mask mode to a stable
/// token.
trait MaskModeToken {
    fn mode_token(&self) -> &'static str;
}

impl MaskModeToken for crate::composite::MaskSpec {
    fn mode_token(&self) -> &'static str {
        match self.mode {
            crate::composite::MaskMode::Alpha => "alpha",
            crate::composite::MaskMode::InvertedAlpha
            | crate::composite::MaskMode::AlphaInverted => "alpha_inverted",
            crate::composite::MaskMode::Luma => "luma",
            crate::composite::MaskMode::LumaInverted => "luma_inverted",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::compile_scene;
    use rastr_backend::execute_frame_v2;
    use rastr_ir::v2::{decode_rbc_v2, encode_rbc_v2};

    #[test]
    fn emits_undrawn_v2_program_and_executes_on_cpu_backend()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 2, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 35.489
  near: 1
  far: 1000
elements:
  - id: red_card
    range: [0, 2]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: "#ff0000"
  - id: svg_badge
    range: [0, 2]
    is_3d: true
    pos: [32, 32]
    anchor: [8, 8]
    dim: [16, 16]
    z: 10
    shape:
      type: svg_path
      data: "M 0 0 L 16 0 L 16 16 L 0 16 Z"
      fill: "#0000ff"
"##;
        let scene = compile_scene(yaml)?;
        let (programs, pool) = compile_scene_to_v2(&scene)?;
        assert_eq!(programs.len(), 2);
        // Content-addressed dedup: identical textures are stored once across both frames.
        assert!(!pool.textures.is_empty());

        let bytes = encode_rbc_v2(&programs[0])?;
        let decoded = decode_rbc_v2(&bytes)?;
        assert_eq!(decoded, programs[0]);

        let rgba = execute_frame_v2(&decoded, &pool)?;
        assert_eq!(rgba.len(), 64 * 64 * 4);
        let center = (32 * 64 + 32) * 4;
        assert_eq!(&rgba[center..center + 4], &[0, 0, 255, 255]);
        let red_px = (32 * 64 + 20) * 4;
        assert_eq!(&rgba[red_px..red_px + 4], &[255, 0, 0, 255]);
        Ok(())
    }

    #[test]
    fn supports_global_post_effects_and_shutter() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 32, height: 32, fps: 30/1, frames: 1, background: "#102030"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 35.489
  near: 1
  far: 1000
  shutter: {angle_deg: 180.0, phase_deg: -90.0, samples: 2}
  lens: {focal_length_mm: 35.0, sensor_width_mm: 36.0, f_stop: 5.6, focus_mode: autofocus_center, max_coc_px: 4.0}
  bloom: {threshold: 0.65, soft_knee: 0.3, intensity: 0.035, octaves: 4}
  tone_map: none
elements:
  - id: card
    range: [0, 1]
    is_3d: true
    pos: [16, 16]
    anchor: [8, 8]
    dim: [16, 16]
    fill: "#ffffff"
post_effects:
  - type: glow
    threshold: 0.5
    radius: 2.0
    intensity: 0.5
"##;
        let scene = compile_scene(yaml)?;
        let (program, pool) = compile_frame_to_v2(&scene, 0)?;
        let rgba = execute_frame_v2(&program, &pool)?;
        assert_eq!(rgba.len(), 32 * 32 * 4);
        Ok(())
    }

    fn require_op(program: &ProgramV2, name: &str, predicate: impl Fn(&OpV2) -> bool) -> usize {
        match program.ops.iter().position(predicate) {
            Some(index) => index,
            None => panic!("expected {name} in frame program: {:#?}", program.ops),
        }
    }

    #[test]
    fn glow_element_emits_deferred_target_chain() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 1, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 35.489
  near: 1
  far: 1000
elements:
  - id: glow_card
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: "#ffffff"
    effects:
      - type: glow
        threshold: 0.5
        softness: 0.2
        radius: 3.0
        intensity: 1.0
        color: "#ffcc00"
"##;
        let scene = compile_scene(yaml)?;
        let (program, _pool) = compile_frame_to_v2(&scene, 0)?;
        let push = require_op(&program, "PushTarget", |op| matches!(op, OpV2::PushTarget));
        let draw = require_op(&program, "DrawQuad3D", |op| {
            matches!(op, OpV2::DrawQuad3D(_))
        });
        let post = require_op(&program, "PostOp(Glow)", |op| {
            matches!(op, OpV2::PostOp(PostOpV2::Glow { .. }))
        });
        let pop = require_op(&program, "PopTarget", |op| matches!(op, OpV2::PopTarget));
        let composite = require_op(&program, "CompositeTarget", |op| {
            matches!(
                op,
                OpV2::CompositeTarget {
                    source: 1,
                    blend: BlendModeV2::SrcOver,
                    opacity: 255,
                    matte: MatteMode::Alpha,
                }
            )
        });
        assert!(
            push < draw && draw < post && post < pop && pop < composite,
            "unexpected glow op order: {:#?}",
            program.ops
        );
        if let OpV2::DrawQuad3D(quad) = &program.ops[draw] {
            assert_eq!(quad.opacity, 255);
            assert_eq!(quad.tint, [255, 255, 255, 255]);
            assert_eq!(quad.blend, BlendModeV2::SrcOver);
            assert!(!quad.depth_test);
        }
        Ok(())
    }

    #[test]
    fn gaussian_blur_element_emits_deferred_target_chain() -> Result<(), Box<dyn std::error::Error>>
    {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 1, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 35.489
  near: 1
  far: 1000
elements:
  - id: blurred_card
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: "#ffffff"
    effects:
      - type: gaussian_blur
        radius: 4.0
"##;
        let scene = compile_scene(yaml)?;
        let (program, _pool) = compile_frame_to_v2(&scene, 0)?;
        let push = require_op(&program, "PushTarget", |op| matches!(op, OpV2::PushTarget));
        let draw = require_op(&program, "DrawQuad3D", |op| {
            matches!(op, OpV2::DrawQuad3D(_))
        });
        let post = require_op(&program, "PostOp(GaussianBlur)", |op| {
            matches!(op, OpV2::PostOp(PostOpV2::GaussianBlur { .. }))
        });
        let pop = require_op(&program, "PopTarget", |op| matches!(op, OpV2::PopTarget));
        let composite = require_op(&program, "CompositeTarget", |op| {
            matches!(
                op,
                OpV2::CompositeTarget {
                    source: 1,
                    blend: BlendModeV2::SrcOver,
                    opacity: 255,
                    matte: MatteMode::Alpha,
                }
            )
        });
        assert!(
            push < draw && draw < post && post < pop && pop < composite,
            "unexpected gaussian_blur op order: {:#?}",
            program.ops
        );
        Ok(())
    }

    #[test]
    fn plain_element_emits_only_draw_quad3d() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 1, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 35.489
  near: 1
  far: 1000
elements:
  - id: plain_card
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: "#ffffff"
"##;
        let scene = compile_scene(yaml)?;
        let (program, _pool) = compile_frame_to_v2(&scene, 0)?;
        assert_eq!(
            program
                .ops
                .iter()
                .filter(|op| matches!(op, OpV2::DrawQuad3D(_)))
                .count(),
            1
        );
        assert!(!program.ops.iter().any(|op| matches!(
            op,
            OpV2::PushTarget | OpV2::PopTarget | OpV2::CompositeTarget { .. } | OpV2::PostOp(_)
        )));
        Ok(())
    }
}
