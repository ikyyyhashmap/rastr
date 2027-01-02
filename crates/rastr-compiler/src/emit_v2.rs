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
use rastr_ir::color::WorkingSpace;
use rastr_ir::path::{DrawPathV2, PathSubpathV2, PathV2};
use rastr_ir::post::srgb_rgb_to_linear;
use rastr_ir::shader::{ShaderStageV2, ShaderV2};
use rastr_ir::v2::{
    AmbientLightV2, BlendMode as BlendModeV2, CameraV2, ColorSpace, CurveLutV2,
    DEFAULT_SHADOW_MAP_SIZE, DirectionalLightV2, DrawCustom3DV2, DrawMesh3DInstancedV2,
    DrawMesh3DV2, DrawQuad3DV2, EnvironmentRefV2, EnvironmentV2, HueCurveLutV2, InstanceBufferV2,
    LightingV2, Lut3DV2, MAX_POINT_LIGHTS_V2, MAX_SPOT_LIGHTS_V2, MaskMode as MaskModeV2,
    MatteMode, MeshInstanceV2, MeshV2, OpV2, PbrMaterialV2, PixelFormat, PointLightV2, PostOpV2,
    ProgramV2, ResourcePoolV2, SpotLightV2, TextureV2, ToneMapMode,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

use crate::assets::{
    CompileAssets, load_video_frame, render_decoded_image, render_image, video_source_frame,
};
use crate::camera_optics::{FocusMode, ShutterMode, ToneMap};
use crate::composite::{
    FitMode, ModelInstanceSpec, RgbaBuffer, SamplingMode, ShapeSpec, effect_padding, shape_contains,
};
use crate::effects::{
    BlendMode, CustomShaderStage, EffectSpec, apply_rgba_effect, effects_are_noop,
};
use crate::eval::{ResolvedElement, SimulatedElement, evaluate_scene_simulated, is_active};
use crate::expand::{ExpandedElement, expand};
use crate::layers3d::resolve_world_matrices;
use crate::lower::{
    MaskApply3d, apply_mask_to_source_3d, render_gradient_ellipse_rgba,
    render_linear_gradient_rgba, resolve_autofocus_target_focus, shutter_adaptive_sample_count,
};
use crate::math::sin_cos_deg;
use crate::scene3d::{Mat4, NormalizedLight, sample_scalar, sample_vec3};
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
    lut3d_by_hash: BTreeMap<[u8; 32], u32>,
    curve_by_hash: BTreeMap<[u8; 32], u32>,
    hue_curve_by_hash: BTreeMap<[u8; 32], u32>,
    path_by_hash: BTreeMap<[u8; 32], u32>,
    mesh_by_hash: BTreeMap<[u8; 32], u32>,
    instance_by_hash: BTreeMap<[u8; 32], u32>,
    shader_by_hash: BTreeMap<[u8; 32], u32>,
    environment_by_hash: BTreeMap<[u8; 32], u32>,
    environment_by_path: BTreeMap<String, u32>,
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
            lut3d_by_hash: BTreeMap::new(),
            curve_by_hash: BTreeMap::new(),
            hue_curve_by_hash: BTreeMap::new(),
            path_by_hash: BTreeMap::new(),
            mesh_by_hash: BTreeMap::new(),
            instance_by_hash: BTreeMap::new(),
            shader_by_hash: BTreeMap::new(),
            environment_by_hash: BTreeMap::new(),
            environment_by_path: BTreeMap::new(),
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

        let camera_owned = self.scene.camera3d.clone();
        let camera = camera_owned.as_ref();
        let has_linear_grade = self.scene.post_effects.iter().any(is_linear_hdr_grade);
        let has_custom3d = self
            .expanded
            .iter()
            .any(|element| matches!(element.shape, ShapeSpec::CustomShader3d { .. }));
        let needs_linear_path = has_linear_grade
            || has_custom3d
            || self.scene.working_space != WorkingSpace::LinearRec709;
        let camera_physical = camera.is_some_and(|camera| camera.uses_physical_optics());
        let uses_physical = camera_physical || (camera.is_some() && needs_linear_path);
        for element in &self.expanded {
            if matches!(element.shape, ShapeSpec::CustomShader3d { .. })
                && (!effects_are_noop(&element.effects)
                    || element.mask.is_some()
                    || element.blend != BlendMode::Normal)
            {
                return Err(CompileError::InvalidEffect {
                    id: element.id.clone(),
                    message: "custom_shader_3d does not support element effects, masks, or non-normal blend modes".to_string(),
                });
            }
        }
        let shutter_mode = camera
            .and_then(|camera| camera.shutter)
            .map_or(ShutterMode::Velocity, |shutter| shutter.mode);
        let adaptive_samples = if uses_physical && shutter_mode == ShutterMode::Samples {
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
                && camera.hdr_bloom.is_none()
        }) && !needs_linear_path;
        let velocity_shutter = camera
            .and_then(|camera| camera.shutter)
            .filter(|shutter| shutter.mode == ShutterMode::Velocity && shutter.samples > 1);
        let has_velocity_shutter = uses_physical && velocity_shutter.is_some();
        let use_physical = uses_physical
            && !(only_shutter_optics && adaptive_samples == 1 && !has_velocity_shutter);
        // When multi-sample shutter is explicitly requested, per-element
        // glow/blur effects are baked once into the cached source texture
        // (1x per frame) instead of re-running the full-canvas target chain on
        // every shutter sub-sample.
        let bake_deferred =
            use_physical && shutter_mode == ShutterMode::Samples && adaptive_samples > 1;
        let defer_allowed = !bake_deferred;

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
                meta.shape,
                ShapeSpec::Model3d { .. }
                    | ShapeSpec::Text3d { .. }
                    | ShapeSpec::CustomShader3d { .. }
            ) {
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
            if matches!(meta.shape, ShapeSpec::SvgPath { .. })
                && svg_draw_path_eligible(meta, &self.scene, resolved, world)
            {
                continue;
            }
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
                defer_allowed,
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
                defer_allowed,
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

        let linear_effects: Vec<EffectSpec> = self
            .scene
            .post_effects
            .iter()
            .filter(|effect| is_linear_hdr_grade(effect))
            .cloned()
            .collect();
        let mut linear_grade_ops = Vec::with_capacity(linear_effects.len());
        for effect in &linear_effects {
            linear_grade_ops.extend(self.map_global_post_effect(effect)?);
        }

        // Intern PBR meshes and material textures for Model3d elements
        // (content-addressed in the shared resource pool) before emitting any
        // pass.
        let mut mesh_ids: Vec<Option<u32>> = vec![None; self.expanded.len()];
        let mut mesh_materials: Vec<Option<PbrMaterialV2>> = vec![None; self.expanded.len()];
        let mut mesh_centroids: Vec<Option<[f64; 3]>> = vec![None; self.expanded.len()];
        let mut mesh_instances: Vec<Option<Vec<ModelInstanceSpec>>> =
            vec![None; self.expanded.len()];
        struct ModelAssetEntry {
            index: usize,
            id: String,
            path: String,
            material: Option<crate::scene3d::Material3d>,
            instances: Option<Vec<ModelInstanceSpec>>,
        }
        let model_assets: Vec<ModelAssetEntry> = self
            .expanded
            .iter()
            .enumerate()
            .filter_map(|(index, meta)| match &meta.shape {
                ShapeSpec::Model3d {
                    path,
                    material,
                    instances,
                } => Some(ModelAssetEntry {
                    index,
                    id: meta.id.clone(),
                    path: path.clone(),
                    material: material.clone(),
                    instances: instances.clone(),
                }),
                _ => None,
            })
            .collect();
        for ModelAssetEntry {
            index,
            id,
            path,
            material,
            instances,
        } in model_assets
        {
            let (mesh_id, centroid) = self.intern_mesh3d(&id, &path, frame)?;
            let prepared = self.prepare_mesh_material(&id, &path, material.as_ref())?;
            mesh_ids[index] = Some(mesh_id);
            mesh_materials[index] = Some(prepared);
            mesh_centroids[index] = Some(centroid);
            mesh_instances[index] = instances;
        }
        let text3d_assets: Vec<(
            usize,
            String,
            crate::text3d::Text3dSpec,
            crate::scene3d::Material3d,
        )> = self
            .expanded
            .iter()
            .enumerate()
            .filter_map(|(index, meta)| match &meta.shape {
                ShapeSpec::Text3d {
                    text,
                    extrude,
                    letter_spacing,
                    material,
                } => Some((
                    index,
                    meta.id.clone(),
                    crate::text3d::Text3dSpec {
                        text: text.clone(),
                        extrude: *extrude,
                        letter_spacing: *letter_spacing,
                    },
                    material.clone(),
                )),
                _ => None,
            })
            .collect();
        for (index, id, spec, material) in text3d_assets {
            let generated = spec
                .build_mesh()
                .map_err(|message| CompileError::InvalidShape {
                    id: id.clone(),
                    message,
                })?;
            let (mesh_id, centroid) = self.intern_text3d_mesh(&id, &generated)?;
            let prepared = self.prepare_material_direct(&id, &material)?;
            mesh_ids[index] = Some(mesh_id);
            mesh_materials[index] = Some(prepared);
            mesh_centroids[index] = Some(centroid);
        }

        // Resolve and intern user WGSL shaders referenced by global post
        // effects (stage: camera) and `custom_shader_3d` element shapes
        // (stage: scene_3d).
        let mut camera_shader_ops: Vec<OpV2> = Vec::new();
        let camera_shader_specs: Vec<(CustomShaderStage, String, [[f64; 4]; 4])> = self
            .scene
            .post_effects
            .iter()
            .filter_map(|effect| match effect {
                EffectSpec::CustomShader {
                    stage,
                    path,
                    params,
                } => Some((*stage, path.clone(), *params)),
                _ => None,
            })
            .collect();
        for (stage, path, params) in camera_shader_specs {
            let shader_id = self.intern_shader(&stage, &path)?;
            camera_shader_ops.push(OpV2::PostOp(PostOpV2::CustomShader { shader_id, params }));
        }
        let custom3d_specs: Vec<(String, String, DrawCustom3DV2)> = self
            .expanded
            .iter()
            .filter_map(|meta| match &meta.shape {
                ShapeSpec::CustomShader3d {
                    path,
                    instances,
                    seed,
                    bounds_min,
                    bounds_max,
                    size_world,
                    speed,
                    params,
                    depth_test,
                } => Some((
                    meta.id.clone(),
                    path.clone(),
                    DrawCustom3DV2 {
                        shader: 0,
                        instances: *instances,
                        seed: *seed,
                        bounds_min: *bounds_min,
                        bounds_max: *bounds_max,
                        size_world: *size_world,
                        speed: *speed,
                        params: *params,
                        depth_test: *depth_test,
                    },
                )),
                _ => None,
            })
            .collect();
        let mut custom3d_elements: Vec<(String, DrawCustom3DV2)> = Vec::new();
        for (id, path, mut draw) in custom3d_specs {
            draw.shader = self.intern_shader(&CustomShaderStage::Scene3D, &path)?;
            custom3d_elements.push((id, draw));
        }

        let environment_spec = self
            .scene
            .environment
            .as_ref()
            .map(|environment| (environment.path.clone(), environment.intensity));
        let environment = match environment_spec {
            Some((path, intensity)) => Some((self.intern_environment(&path)?, intensity)),
            None => None,
        };
        let mut ops = Vec::new();
        emit_lighting(&self.scene, &self.expanded, environment, &mut ops)?;

        if use_physical {
            let camera_optics = camera.ok_or_else(|| CompileError::InvalidGeometry {
                id: "<camera3d>".to_string(),
                message: "physical camera path requires camera3d".to_string(),
            })?;
            let mut shutter = camera_optics.shutter.unwrap_or_default();
            if shutter_mode == ShutterMode::Samples {
                shutter.samples = adaptive_samples.max(1);
            } else {
                shutter.samples = 1;
            }
            let sample_times = crate::camera_optics::shutter_sample_times(frame_time, &shutter);
            let sample_count =
                u32::try_from(sample_times.len()).map_err(|_| CompileError::InvalidGeometry {
                    id: "<camera3d.shutter>".to_string(),
                    message: "shutter sample count does not fit u32".to_string(),
                })?;
            let emit_velocity = shutter_mode == ShutterMode::Velocity
                && camera_optics
                    .shutter
                    .is_some_and(|shutter| shutter.samples > 1);
            let prev_time = frame_time - 0.5;
            let next_time = frame_time + 0.5;
            let simulated_prev = if emit_velocity {
                Some(evaluate_scene_simulated(
                    &self.expanded,
                    prev_time,
                    &self.baked,
                )?)
            } else {
                None
            };
            let simulated_next = if emit_velocity {
                Some(evaluate_scene_simulated(
                    &self.expanded,
                    next_time,
                    &self.baked,
                )?)
            } else {
                None
            };
            let worlds_prev = match &simulated_prev {
                Some(simulated) => Some(resolve_world_matrices(
                    &self.scene,
                    &self.expanded,
                    simulated,
                    prev_time,
                )?),
                None => None,
            };
            let worlds_next = match &simulated_next {
                Some(simulated) => Some(resolve_world_matrices(
                    &self.scene,
                    &self.expanded,
                    simulated,
                    next_time,
                )?),
                None => None,
            };
            let camera_prev = if emit_velocity {
                Some(resolve_camera_v2(&self.scene, prev_time)?)
            } else {
                None
            };
            let camera_next = if emit_velocity {
                Some(resolve_camera_v2(&self.scene, next_time)?)
            } else {
                None
            };
            ops.push(OpV2::BeginShutter {
                samples: sample_count,
                background: self.scene.background.0,
            });
            let mut any_velocity = false;
            for sample_time in sample_times {
                let simulated = evaluate_scene_simulated(&self.expanded, sample_time, &self.baked)?;
                let worlds =
                    resolve_world_matrices(&self.scene, &self.expanded, &simulated, sample_time)?;
                let sample_camera = resolve_camera_v2(&self.scene, sample_time)?;
                ops.push(OpV2::SetCamera(sample_camera));
                let sample_instance_ids =
                    self.precompute_instance_buffers(&worlds, &mesh_instances)?;
                for (element_index, ((meta, item), cached_quad)) in self
                    .expanded
                    .iter()
                    .zip(simulated.iter())
                    .zip(cached.iter())
                    .enumerate()
                {
                    let resolved = &item.element;
                    if !resolved.active || meta.matte_only || resolved.local.opacity <= 0.0 {
                        continue;
                    }
                    let Some(world_s) = worlds.get(resolved.id.as_str()).copied() else {
                        continue;
                    };
                    if matches!(meta.shape, ShapeSpec::SvgPath { .. })
                        && svg_draw_path_eligible(meta, &self.scene, resolved, world_s)
                    {
                        if resolved.active && !meta.matte_only && resolved.local.opacity > 0.0 {
                            let mut path_ops = emit_svg_path_draw_ops(
                                meta,
                                resolved,
                                world_s,
                                sample_time,
                                self.scene.width,
                                self.scene.height,
                                &mut self.pool,
                                &mut self.path_by_hash,
                            )?;
                            ops.append(&mut path_ops);
                        }
                        continue;
                    }
                    if matches!(
                        &meta.shape,
                        ShapeSpec::Model3d { .. } | ShapeSpec::Text3d { .. }
                    ) {
                        if let (Some(mesh_id), Some(material)) = (
                            mesh_ids.get(element_index).copied().flatten(),
                            mesh_materials.get(element_index).cloned().flatten(),
                        ) {
                            let mesh_velocity = if emit_velocity {
                                if let (Some(w_prev), Some(w_next), Some(c_prev), Some(c_next)) = (
                                    worlds_prev.as_ref(),
                                    worlds_next.as_ref(),
                                    camera_prev.as_ref(),
                                    camera_next.as_ref(),
                                ) {
                                    if let (Some(wp), Some(wn)) = (
                                        w_prev.get(resolved.id.as_str()).copied(),
                                        w_next.get(resolved.id.as_str()).copied(),
                                    ) {
                                        let local_center = mesh_centroids
                                            .get(element_index)
                                            .copied()
                                            .flatten()
                                            .unwrap_or([0.0, 0.0, 0.0]);
                                        let world_prev = wp.transform_point(local_center);
                                        let world_next = wn.transform_point(local_center);
                                        let p0 = project_world_to_screen(
                                            c_prev,
                                            world_prev,
                                            self.scene.width,
                                            self.scene.height,
                                            &resolved.id,
                                        )?;
                                        let p1 = project_world_to_screen(
                                            c_next,
                                            world_next,
                                            self.scene.width,
                                            self.scene.height,
                                            &resolved.id,
                                        )?;
                                        match (p0, p1) {
                                            (Some(a), Some(b)) => Some([b[0] - a[0], b[1] - a[1]]),
                                            _ => Some([0.0, 0.0]),
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if mesh_velocity.is_some_and(|v| v[0] != 0.0 || v[1] != 0.0) {
                                any_velocity = true;
                            }
                            if let Some(buffer_id) =
                                sample_instance_ids.get(element_index).copied().flatten()
                            {
                                ops.push(OpV2::DrawMesh3DInstanced(build_instanced_draw(
                                    mesh_id,
                                    buffer_id,
                                    &material,
                                    resolved.local.opacity,
                                    meta.depth_test,
                                    mesh_velocity,
                                )));
                            } else {
                                ops.push(OpV2::DrawMesh3D(build_mesh_draw(
                                    mesh_id,
                                    world_s,
                                    &material,
                                    resolved.local.opacity,
                                    meta.depth_test,
                                    mesh_velocity,
                                )?));
                            }
                        }
                        continue;
                    }
                    let Some(quad) = cached_quad else {
                        continue;
                    };
                    let velocity = if emit_velocity {
                        if let (
                            Some(sim_prev),
                            Some(sim_next),
                            Some(w_prev),
                            Some(w_next),
                            Some(c_prev),
                            Some(c_next),
                        ) = (
                            simulated_prev.as_ref(),
                            simulated_next.as_ref(),
                            worlds_prev.as_ref(),
                            worlds_next.as_ref(),
                            camera_prev.as_ref(),
                            camera_next.as_ref(),
                        ) {
                            let state_prev = sim_prev
                                .iter()
                                .find(|entry| entry.element.id == resolved.id);
                            let state_next = sim_next
                                .iter()
                                .find(|entry| entry.element.id == resolved.id);
                            if let (
                                Some(state_prev),
                                Some(state_next),
                                Some(world_prev),
                                Some(world_next),
                            ) = (
                                state_prev,
                                state_next,
                                w_prev.get(resolved.id.as_str()).copied(),
                                w_next.get(resolved.id.as_str()).copied(),
                            ) {
                                if state_prev.element.active && state_next.element.active {
                                    Some(quad_screen_velocity(
                                        quad,
                                        state_prev.element.dim,
                                        state_next.element.dim,
                                        world_prev,
                                        world_next,
                                        c_prev,
                                        c_next,
                                        &resolved.id,
                                        self.scene.width,
                                        self.scene.height,
                                    )?)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if velocity
                        .is_some_and(|corners| corners.iter().any(|c| c[0] != 0.0 || c[1] != 0.0))
                    {
                        any_velocity = true;
                    }
                    emit_draw_quad(
                        &mut ops,
                        meta,
                        resolved,
                        quad,
                        world_s,
                        &sample_camera,
                        self.scene.height,
                        defer_allowed,
                        velocity,
                    )?;
                }
                for (id, draw) in &custom3d_elements {
                    let meta = self.expanded.iter().find(|meta| meta.id == *id);
                    if let Some(meta) = meta {
                        if is_active(meta.range, sample_time) {
                            if let Some(state_item) =
                                simulated.iter().find(|item| item.element.id == *id)
                            {
                                if (state_item.element.local.opacity - 1.0).abs() > 1.0e-9 {
                                    return Err(CompileError::InvalidEffect {
                                        id: id.clone(),
                                        message: "custom_shader_3d requires element opacity 1.0 (fold opacity into shader params)".to_string(),
                                    });
                                }
                            }
                            ops.push(OpV2::DrawCustom3D(draw.clone()));
                        }
                    }
                }
                ops.push(OpV2::EndShutterSample);
            }
            if emit_velocity && any_velocity {
                ops.push(OpV2::PostOp(PostOpV2::VelocityMotionBlur {
                    shutter_angle_deg: shutter.angle_deg,
                    phase_deg: shutter.phase_deg,
                }));
            }
            if let Some(lens) = &camera_optics.lens {
                let resolved_focus = match lens.focus_mode {
                    FocusMode::AutofocusCenter => None,
                    FocusMode::Manual => lens
                        .focus_distance
                        .as_ref()
                        .map(|channel| {
                            sample_scalar(
                                channel,
                                frame_time,
                                [0, self.scene.frames],
                                self.scene.fps,
                            )
                        })
                        .transpose()?,
                    FocusMode::AutofocusTarget => {
                        let target_id = lens.focus_target_id.as_deref().ok_or_else(|| {
                            CompileError::InvalidGeometry {
                                id: "<camera3d.lens>".to_string(),
                                message: "autofocus_target requires lens.focus_target_id"
                                    .to_string(),
                            }
                        })?;
                        Some(resolve_autofocus_target_focus(
                            &self.scene,
                            &self.expanded,
                            &simulated_center,
                            &worlds_center,
                            frame_time,
                            target_id,
                        )?)
                    }
                };
                let emit_dof = lens.focus_mode == FocusMode::AutofocusCenter
                    || resolved_focus
                        .is_some_and(|focus| focus.is_finite() && focus > lens.focal_length_mm);
                if emit_dof {
                    ops.push(OpV2::PostOp(PostOpV2::Dof {
                        focal_length_mm: lens.focal_length_mm,
                        sensor_width_mm: lens.sensor_width_mm,
                        f_stop: lens.f_stop,
                        max_coc_px: lens.max_coc_px,
                        focus_distance: resolved_focus
                            .filter(|focus| *focus > lens.focal_length_mm),
                    }));
                }
                if lens.lens_distortion_k1 != 0.0
                    || lens.lens_distortion_k2 != 0.0
                    || lens.cos4_vignette != 0.0
                {
                    let fov_deg = sample_scalar(
                        &camera_optics.fov_deg,
                        frame_time,
                        [0, self.scene.frames],
                        self.scene.fps,
                    )?;
                    ops.push(OpV2::PostOp(PostOpV2::LensDistortion {
                        k1: lens.lens_distortion_k1,
                        k2: lens.lens_distortion_k2,
                        cos4_vignette: lens.cos4_vignette,
                        fov_deg,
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
            if let Some(hdr_bloom) = &camera_optics.hdr_bloom {
                ops.push(OpV2::PostOp(PostOpV2::HdrBloom {
                    threshold: hdr_bloom.threshold,
                    intensity: hdr_bloom.intensity,
                    radius: hdr_bloom.radius,
                }));
            }
            if self.scene.working_space != WorkingSpace::LinearRec709 {
                ops.push(OpV2::SetWorkingSpace {
                    space: self.scene.working_space,
                });
            }
            ops.extend(linear_grade_ops.iter().cloned());
            ops.extend(camera_shader_ops.iter().cloned());
            if self.scene.working_space != WorkingSpace::LinearRec709 {
                ops.push(OpV2::SetWorkingSpace {
                    space: WorkingSpace::LinearRec709,
                });
            }
            ops.push(OpV2::PostOp(PostOpV2::ToneMap {
                mode: map_tone_map(camera_optics.tone_map),
            }));
        } else if needs_linear_path {
            ops.push(OpV2::BeginShutter {
                samples: 1,
                background: self.scene.background.0,
            });
            let frame_camera = resolve_camera_v2(&self.scene, frame_time)?;
            ops.push(OpV2::SetCamera(frame_camera));
            let instance_buffer_ids =
                self.precompute_instance_buffers(&worlds_center, &mesh_instances)?;
            for (element_index, ((meta, item), cached_quad)) in self
                .expanded
                .iter()
                .zip(simulated_center.iter())
                .zip(cached.iter())
                .enumerate()
            {
                let resolved = &item.element;
                let Some(world) = worlds_center.get(resolved.id.as_str()).copied() else {
                    continue;
                };
                if matches!(meta.shape, ShapeSpec::SvgPath { .. })
                    && svg_draw_path_eligible(meta, &self.scene, resolved, world)
                {
                    if resolved.active && !meta.matte_only && resolved.local.opacity > 0.0 {
                        let mut path_ops = emit_svg_path_draw_ops(
                            meta,
                            resolved,
                            world,
                            frame_time,
                            self.scene.width,
                            self.scene.height,
                            &mut self.pool,
                            &mut self.path_by_hash,
                        )?;
                        ops.append(&mut path_ops);
                    }
                    continue;
                }
                if matches!(
                    &meta.shape,
                    ShapeSpec::Model3d { .. } | ShapeSpec::Text3d { .. }
                ) {
                    if resolved.active && !meta.matte_only && resolved.local.opacity > 0.0 {
                        if let (Some(mesh_id), Some(material)) = (
                            mesh_ids.get(element_index).copied().flatten(),
                            mesh_materials.get(element_index).cloned().flatten(),
                        ) {
                            if let Some(buffer_id) =
                                instance_buffer_ids.get(element_index).copied().flatten()
                            {
                                ops.push(OpV2::DrawMesh3DInstanced(build_instanced_draw(
                                    mesh_id,
                                    buffer_id,
                                    &material,
                                    resolved.local.opacity,
                                    meta.depth_test,
                                    None,
                                )));
                            } else {
                                ops.push(OpV2::DrawMesh3D(build_mesh_draw(
                                    mesh_id,
                                    world,
                                    &material,
                                    resolved.local.opacity,
                                    meta.depth_test,
                                    None,
                                )?));
                            }
                        }
                    }
                    continue;
                }
                let Some(quad) = cached_quad else {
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
                    defer_allowed,
                    None,
                )?;
            }
            for (id, draw) in &custom3d_elements {
                let meta = self.expanded.iter().find(|meta| meta.id == *id);
                if let Some(meta) = meta {
                    if is_active(meta.range, frame_time) {
                        if let Some(item) =
                            simulated_center.iter().find(|item| item.element.id == *id)
                        {
                            if (item.element.local.opacity - 1.0).abs() > 1.0e-9 {
                                return Err(CompileError::InvalidEffect {
                                    id: id.clone(),
                                    message: "custom_shader_3d requires element opacity 1.0 (fold opacity into shader params)".to_string(),
                                });
                            }
                        }
                        ops.push(OpV2::DrawCustom3D(draw.clone()));
                    }
                }
            }
            ops.push(OpV2::EndShutterSample);
            if self.scene.working_space != WorkingSpace::LinearRec709 {
                ops.push(OpV2::SetWorkingSpace {
                    space: self.scene.working_space,
                });
            }
            ops.extend(linear_grade_ops.iter().cloned());
            ops.extend(camera_shader_ops.iter().cloned());
            if self.scene.working_space != WorkingSpace::LinearRec709 {
                ops.push(OpV2::SetWorkingSpace {
                    space: WorkingSpace::LinearRec709,
                });
            }
            ops.push(OpV2::PostOp(PostOpV2::ToneMap {
                mode: ToneMapMode::None,
            }));
        } else {
            ops.push(OpV2::Clear {
                rgb: self.scene.background.0,
            });
            let frame_camera = resolve_camera_v2(&self.scene, frame_time)?;
            ops.push(OpV2::SetCamera(frame_camera));
            let instance_buffer_ids =
                self.precompute_instance_buffers(&worlds_center, &mesh_instances)?;
            for (element_index, ((meta, item), cached_quad)) in self
                .expanded
                .iter()
                .zip(simulated_center.iter())
                .zip(cached.iter())
                .enumerate()
            {
                let resolved = &item.element;
                let Some(world) = worlds_center.get(resolved.id.as_str()).copied() else {
                    continue;
                };
                if matches!(meta.shape, ShapeSpec::SvgPath { .. })
                    && svg_draw_path_eligible(meta, &self.scene, resolved, world)
                {
                    if resolved.active && !meta.matte_only && resolved.local.opacity > 0.0 {
                        let mut path_ops = emit_svg_path_draw_ops(
                            meta,
                            resolved,
                            world,
                            frame_time,
                            self.scene.width,
                            self.scene.height,
                            &mut self.pool,
                            &mut self.path_by_hash,
                        )?;
                        ops.append(&mut path_ops);
                    }
                    continue;
                }
                if matches!(
                    &meta.shape,
                    ShapeSpec::Model3d { .. } | ShapeSpec::Text3d { .. }
                ) {
                    if resolved.active && !meta.matte_only && resolved.local.opacity > 0.0 {
                        if let (Some(mesh_id), Some(material)) = (
                            mesh_ids.get(element_index).copied().flatten(),
                            mesh_materials.get(element_index).cloned().flatten(),
                        ) {
                            if let Some(buffer_id) =
                                instance_buffer_ids.get(element_index).copied().flatten()
                            {
                                ops.push(OpV2::DrawMesh3DInstanced(build_instanced_draw(
                                    mesh_id,
                                    buffer_id,
                                    &material,
                                    resolved.local.opacity,
                                    meta.depth_test,
                                    None,
                                )));
                            } else {
                                ops.push(OpV2::DrawMesh3D(build_mesh_draw(
                                    mesh_id,
                                    world,
                                    &material,
                                    resolved.local.opacity,
                                    meta.depth_test,
                                    None,
                                )?));
                            }
                        }
                    }
                    continue;
                }
                let Some(quad) = cached_quad else {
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
                    defer_allowed,
                    None,
                )?;
            }
            if !custom3d_elements.is_empty() || !camera_shader_ops.is_empty() {
                return Err(CompileError::InvalidEffect {
                    id: "<scene>".to_string(),
                    message: "custom WGSL shader ops require the linear-HDR physical camera pipeline (add camera3d with tone_map/exposure/lens/bloom or a linear grade)".to_string(),
                });
            }
        }

        // Fast particle emitters composite in display space after the camera
        // optical chain and before global post effects.
        self.emit_particles(frame, &mut ops)?;

        // Global display post-processing stack (linear-HDR grading ops were
        // emitted before ToneMap above).
        for effect in &self.scene.post_effects {
            if is_linear_hdr_grade(effect) || matches!(effect, EffectSpec::CustomShader { .. }) {
                continue;
            }
            ops.push(OpV2::PostOp(map_post_effect(effect)?));
        }

        let program = ProgramV2 { header, ops };
        program.validate_references(&self.pool)?;
        Ok(program)
    }

    fn intern_mesh3d(
        &mut self,
        id: &str,
        path: &str,
        frame: u64,
    ) -> Result<(u32, [f64; 3]), CompileError> {
        let object = if crate::assets::is_gltf_path(path) {
            crate::assets::evaluate_gltf_mesh(&mut self.assets, id, path, frame, self.scene.fps)?
        } else {
            crate::scene3d::load_mesh(&mut self.assets, id, path)?
        };
        let mut centroid = [0.0_f64; 3];
        let mut vertex_total = 0_usize;
        for triangle in &object.triangles {
            for position in triangle.positions {
                centroid[0] += position[0];
                centroid[1] += position[1];
                centroid[2] += position[2];
                vertex_total += 1;
            }
        }
        if vertex_total > 0 {
            let inv = 1.0 / vertex_total as f64;
            centroid = [centroid[0] * inv, centroid[1] * inv, centroid[2] * inv];
        }
        let mut vertices = Vec::with_capacity(object.triangles.len() * 3);
        let mut normals = Vec::with_capacity(object.triangles.len() * 3);
        let mut texcoords = if object.has_texcoords {
            Vec::with_capacity(object.triangles.len() * 3)
        } else {
            Vec::new()
        };
        let mut indices = Vec::with_capacity(object.triangles.len() * 3);
        for (triangle_index, triangle) in object.triangles.iter().enumerate() {
            for corner in 0..3 {
                vertices.push(triangle.positions[corner]);
                normals.push(triangle.normals[corner]);
                if object.has_texcoords {
                    texcoords.push(triangle.texcoords[corner]);
                }
                indices.push(u32::try_from(triangle_index * 3 + corner).map_err(|_| {
                    CompileError::InvalidShape {
                        id: id.to_string(),
                        message: "mesh vertex count exceeds u32 capacity".to_string(),
                    }
                })?);
            }
        }
        let candidate = MeshV2::new(
            0,
            vertices.clone(),
            indices.clone(),
            normals.clone(),
            texcoords.clone(),
        )
        .map_err(|error| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!("failed to build IR v0.2 mesh `{path}`: {error}"),
        })?;
        if let Some(existing) = self.mesh_by_hash.get(&candidate.sha256) {
            return Ok((*existing, centroid));
        }
        let pool_id =
            u32::try_from(self.pool.meshes.len()).map_err(|_| CompileError::InvalidShape {
                id: id.to_string(),
                message: "IR v0.2 mesh pool exceeds u32 capacity".to_string(),
            })?;
        let mesh =
            MeshV2::new(pool_id, vertices, indices, normals, texcoords).map_err(|error| {
                CompileError::InvalidShape {
                    id: id.to_string(),
                    message: format!("failed to intern IR v0.2 mesh `{path}`: {error}"),
                }
            })?;
        let hash = mesh.sha256;
        self.pool.meshes.push(mesh);
        self.mesh_by_hash.insert(hash, pool_id);
        Ok((pool_id, centroid))
    }

    fn intern_text3d_mesh(
        &mut self,
        id: &str,
        generated: &crate::text3d::Text3dMesh,
    ) -> Result<(u32, [f64; 3]), CompileError> {
        let mut centroid = [0.0_f64; 3];
        let count = generated.vertices.len();
        if count == 0 {
            return Err(CompileError::InvalidShape {
                id: id.to_string(),
                message: "text3d generated an empty mesh".to_string(),
            });
        }
        for vertex in &generated.vertices {
            centroid[0] += vertex[0];
            centroid[1] += vertex[1];
            centroid[2] += vertex[2];
        }
        let inv = 1.0 / count as f64;
        centroid = [centroid[0] * inv, centroid[1] * inv, centroid[2] * inv];
        let candidate = MeshV2::new(
            0,
            generated.vertices.clone(),
            generated.indices.clone(),
            generated.normals.clone(),
            generated.texcoords.clone(),
        )
        .map_err(|error| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!("failed to build text3d mesh: {error}"),
        })?;
        if let Some(existing) = self.mesh_by_hash.get(&candidate.sha256) {
            return Ok((*existing, centroid));
        }
        let pool_id =
            u32::try_from(self.pool.meshes.len()).map_err(|_| CompileError::InvalidShape {
                id: id.to_string(),
                message: "IR v0.2 mesh pool exceeds u32 capacity".to_string(),
            })?;
        let mesh = MeshV2::new(
            pool_id,
            generated.vertices.clone(),
            generated.indices.clone(),
            generated.normals.clone(),
            generated.texcoords.clone(),
        )
        .map_err(|error| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!("failed to intern text3d mesh: {error}"),
        })?;
        let hash = mesh.sha256;
        self.pool.meshes.push(mesh);
        self.mesh_by_hash.insert(hash, pool_id);
        Ok((pool_id, centroid))
    }

    fn intern_instance_buffer(
        &mut self,
        id: &str,
        instances: Vec<MeshInstanceV2>,
    ) -> Result<u32, CompileError> {
        let candidate = InstanceBufferV2::new(0, instances.clone()).map_err(|error| {
            CompileError::InvalidShape {
                id: id.to_string(),
                message: format!("failed to build model3d instance buffer: {error}"),
            }
        })?;
        if let Some(existing) = self.instance_by_hash.get(&candidate.sha256) {
            return Ok(*existing);
        }
        let pool_id =
            u32::try_from(self.pool.instances.len()).map_err(|_| CompileError::InvalidShape {
                id: id.to_string(),
                message: "IR v0.2 instance buffer pool exceeds u32 capacity".to_string(),
            })?;
        let buffer = InstanceBufferV2::new(pool_id, instances).map_err(|error| {
            CompileError::InvalidShape {
                id: id.to_string(),
                message: format!("failed to intern model3d instance buffer: {error}"),
            }
        })?;
        let hash = buffer.sha256;
        self.pool.instances.push(buffer);
        self.instance_by_hash.insert(hash, pool_id);
        Ok(pool_id)
    }

    fn precompute_instance_buffers(
        &mut self,
        worlds: &BTreeMap<String, Mat4>,
        mesh_instances: &[Option<Vec<ModelInstanceSpec>>],
    ) -> Result<Vec<Option<u32>>, CompileError> {
        let mut ids = vec![None; self.expanded.len()];
        for index in 0..self.expanded.len() {
            let Some(instances) = mesh_instances.get(index).and_then(|value| value.as_ref()) else {
                continue;
            };
            let id = self.expanded[index].id.clone();
            let Some(world) = worlds.get(id.as_str()).copied() else {
                continue;
            };
            let records = build_instance_records(world, instances);
            ids[index] = Some(self.intern_instance_buffer(&id, records)?);
        }
        Ok(ids)
    }

    fn prepare_material_direct(
        &mut self,
        id: &str,
        material: &crate::scene3d::Material3d,
    ) -> Result<PbrMaterialV2, CompileError> {
        let base_color = srgb_rgb_to_linear([
            f64::from(material.base_color.0[0]) / 255.0,
            f64::from(material.base_color.0[1]) / 255.0,
            f64::from(material.base_color.0[2]) / 255.0,
        ]);
        let emissive = srgb_rgb_to_linear([
            f64::from(material.emissive.0[0]) / 255.0,
            f64::from(material.emissive.0[1]) / 255.0,
            f64::from(material.emissive.0[2]) / 255.0,
        ]);
        let base_color_texture = match &material.base_color_texture {
            Some(path) => Some(self.intern_image_file(id, path, ColorSpace::Srgb, true)?),
            None => None,
        };
        let metallic_roughness_texture = match &material.metallic_roughness_texture {
            Some(path) => Some(self.intern_image_file(id, path, ColorSpace::LinearHdr, false)?),
            None => None,
        };
        let normal_map = match &material.normal_map {
            Some(path) => Some(self.intern_image_file(id, path, ColorSpace::LinearHdr, false)?),
            None => None,
        };
        Ok(PbrMaterialV2 {
            base_color,
            metallic: material.metallic,
            roughness: material.roughness,
            emissive,
            base_color_texture,
            metallic_roughness_texture,
            normal_map,
            normal_scale: material.normal_scale,
        })
    }

    fn intern_texture_pixels(
        &mut self,
        width: u32,
        height: u32,
        color_space: ColorSpace,
        pixels: Vec<u8>,
    ) -> Result<u32, CompileError> {
        let mut hasher = Sha256::new();
        hasher.update(width.to_le_bytes());
        hasher.update(height.to_le_bytes());
        hasher.update([match color_space {
            ColorSpace::Srgb => 0_u8,
            ColorSpace::LinearHdr => 1_u8,
        }]);
        hasher.update(&pixels);
        let key: [u8; 32] = hasher.finalize().into();
        if let Some(&existing) = self.tex_by_hash.get(&key) {
            return Ok(existing);
        }
        let id =
            u32::try_from(self.pool.textures.len()).map_err(|_| CompileError::InvalidGeometry {
                id: "<pool>".to_string(),
                message: "IR v0.2 texture pool exceeds u32 capacity".to_string(),
            })?;
        let tex = TextureV2::new(
            id,
            width,
            height,
            PixelFormat::Rgba8Unorm,
            color_space,
            pixels,
        )
        .map_err(|error| CompileError::InvalidShape {
            id: "<texture>".to_string(),
            message: format!("failed to build IR v0.2 texture: {error}"),
        })?;
        self.pool.textures.push(tex);
        self.tex_by_hash.insert(key, id);
        Ok(id)
    }

    fn intern_image_file(
        &mut self,
        id: &str,
        path: &str,
        color_space: ColorSpace,
        require_opaque: bool,
    ) -> Result<u32, CompileError> {
        let image = crate::assets::load_image(&mut self.assets, id, path)?;
        let mut pixels = Vec::with_capacity(image.rgba.len() * 4);
        for pixel in &image.rgba {
            if require_opaque && pixel[3] != 255 {
                return Err(CompileError::InvalidShape {
                    id: id.to_string(),
                    message: format!(
                        "texture `{path}` has non-opaque alpha {}; per-pixel alpha is unsupported for PBR material textures",
                        pixel[3]
                    ),
                });
            }
            pixels.extend_from_slice(pixel);
        }
        self.intern_texture_pixels(
            u32::try_from(image.width).map_err(|_| CompileError::InvalidShape {
                id: id.to_string(),
                message: "texture width exceeds u32".to_string(),
            })?,
            u32::try_from(image.height).map_err(|_| CompileError::InvalidShape {
                id: id.to_string(),
                message: "texture height exceeds u32".to_string(),
            })?,
            color_space,
            pixels,
        )
    }

    fn intern_gltf_image(
        &mut self,
        id: &str,
        role: &str,
        image: crate::gltf::GltfImage,
        color_space: ColorSpace,
        require_opaque: bool,
    ) -> Result<u32, CompileError> {
        if require_opaque && image.rgba.chunks_exact(4).any(|pixel| pixel[3] != 255) {
            return Err(CompileError::InvalidShape {
                id: id.to_string(),
                message: format!(
                    "glTF {role} image has non-opaque alpha; per-pixel alpha is unsupported for PBR material textures"
                ),
            });
        }
        self.intern_texture_pixels(image.width, image.height, color_space, image.rgba)
    }

    fn intern_environment(&mut self, path: &str) -> Result<u32, CompileError> {
        if let Some(&existing) = self.environment_by_path.get(path) {
            return Ok(existing);
        }
        let resolved = self.assets.resolve(path);
        let bytes = std::fs::read(&resolved).map_err(|error| CompileError::InvalidShape {
            id: "<environment>".to_string(),
            message: format!(
                "failed to read HDR environment `{}`: {error}",
                resolved.display()
            ),
        })?;
        let hdr = rastr_ir::parse_hdr(&bytes).map_err(|error| CompileError::InvalidShape {
            id: "<environment>".to_string(),
            message: format!(
                "invalid Radiance .hdr environment `{}`: {error}",
                resolved.display()
            ),
        })?;
        let candidate =
            EnvironmentV2::new(0, hdr.width, hdr.height, hdr.pixels).map_err(|error| {
                CompileError::InvalidShape {
                    id: "<environment>".to_string(),
                    message: format!("failed to build HDR environment: {error}"),
                }
            })?;
        if let Some(&existing) = self.environment_by_hash.get(&candidate.sha256) {
            self.environment_by_path.insert(path.to_string(), existing);
            return Ok(existing);
        }
        let id = u32::try_from(self.pool.environments.len()).map_err(|_| {
            CompileError::InvalidShape {
                id: "<environment>".to_string(),
                message: "IR v0.2 environment pool exceeds u32 capacity".to_string(),
            }
        })?;
        let environment =
            EnvironmentV2::new(id, candidate.width, candidate.height, candidate.source).map_err(
                |error| CompileError::InvalidShape {
                    id: "<environment>".to_string(),
                    message: format!("failed to intern HDR environment: {error}"),
                },
            )?;
        let hash = environment.sha256;
        self.pool.environments.push(environment);
        self.environment_by_hash.insert(hash, id);
        self.environment_by_path.insert(path.to_string(), id);
        Ok(id)
    }

    fn prepare_mesh_material(
        &mut self,
        id: &str,
        path: &str,
        yaml_material: Option<&crate::scene3d::Material3d>,
    ) -> Result<PbrMaterialV2, CompileError> {
        enum TextureSource {
            File(String),
            Embedded(crate::gltf::GltfImage),
        }
        let is_gltf = crate::assets::is_gltf_path(path);
        let (
            base_color,
            metallic,
            roughness,
            emissive,
            normal_scale,
            base_source,
            mr_source,
            normal_source,
        ) = if is_gltf {
            let model = crate::assets::load_gltf_model(&mut self.assets, id, path)?;
            let gltf_material = &model.material;
            if let Some(material) = yaml_material {
                let base_color = srgb_rgb_to_linear([
                    f64::from(material.base_color.0[0]) / 255.0,
                    f64::from(material.base_color.0[1]) / 255.0,
                    f64::from(material.base_color.0[2]) / 255.0,
                ]);
                let emissive = srgb_rgb_to_linear([
                    f64::from(material.emissive.0[0]) / 255.0,
                    f64::from(material.emissive.0[1]) / 255.0,
                    f64::from(material.emissive.0[2]) / 255.0,
                ]);
                (
                    base_color,
                    material.metallic,
                    material.roughness,
                    emissive,
                    material.normal_scale,
                    material
                        .base_color_texture
                        .clone()
                        .map(TextureSource::File)
                        .or_else(|| {
                            gltf_material
                                .base_color_texture
                                .clone()
                                .map(TextureSource::Embedded)
                        }),
                    material
                        .metallic_roughness_texture
                        .clone()
                        .map(TextureSource::File)
                        .or_else(|| {
                            gltf_material
                                .metallic_roughness_texture
                                .clone()
                                .map(TextureSource::Embedded)
                        }),
                    material
                        .normal_map
                        .clone()
                        .map(TextureSource::File)
                        .or_else(|| {
                            gltf_material
                                .normal_texture
                                .clone()
                                .map(TextureSource::Embedded)
                        }),
                )
            } else {
                (
                    gltf_material.base_color_factor,
                    gltf_material.metallic_factor,
                    gltf_material.roughness_factor.clamp(0.02, 1.0),
                    [0.0_f64; 3],
                    gltf_material.normal_scale,
                    gltf_material
                        .base_color_texture
                        .clone()
                        .map(TextureSource::Embedded),
                    gltf_material
                        .metallic_roughness_texture
                        .clone()
                        .map(TextureSource::Embedded),
                    gltf_material
                        .normal_texture
                        .clone()
                        .map(TextureSource::Embedded),
                )
            }
        } else {
            let material = yaml_material.ok_or_else(|| CompileError::InvalidShape {
                id: id.to_string(),
                message: "model3d material is required for non-glTF models".to_string(),
            })?;
            let base_color = srgb_rgb_to_linear([
                f64::from(material.base_color.0[0]) / 255.0,
                f64::from(material.base_color.0[1]) / 255.0,
                f64::from(material.base_color.0[2]) / 255.0,
            ]);
            let emissive = srgb_rgb_to_linear([
                f64::from(material.emissive.0[0]) / 255.0,
                f64::from(material.emissive.0[1]) / 255.0,
                f64::from(material.emissive.0[2]) / 255.0,
            ]);
            (
                base_color,
                material.metallic,
                material.roughness,
                emissive,
                material.normal_scale,
                material.base_color_texture.clone().map(TextureSource::File),
                material
                    .metallic_roughness_texture
                    .clone()
                    .map(TextureSource::File),
                material.normal_map.clone().map(TextureSource::File),
            )
        };
        let base_color_texture = match base_source {
            Some(TextureSource::File(path)) => {
                Some(self.intern_image_file(id, &path, ColorSpace::Srgb, true)?)
            }
            Some(TextureSource::Embedded(image)) => Some(self.intern_gltf_image(
                id,
                "baseColorTexture",
                image,
                ColorSpace::Srgb,
                true,
            )?),
            None => None,
        };
        let metallic_roughness_texture = match mr_source {
            Some(TextureSource::File(path)) => {
                Some(self.intern_image_file(id, &path, ColorSpace::LinearHdr, false)?)
            }
            Some(TextureSource::Embedded(image)) => Some(self.intern_gltf_image(
                id,
                "metallicRoughnessTexture",
                image,
                ColorSpace::LinearHdr,
                false,
            )?),
            None => None,
        };
        let normal_map = match normal_source {
            Some(TextureSource::File(path)) => {
                Some(self.intern_image_file(id, &path, ColorSpace::LinearHdr, false)?)
            }
            Some(TextureSource::Embedded(image)) => Some(self.intern_gltf_image(
                id,
                "normalTexture",
                image,
                ColorSpace::LinearHdr,
                false,
            )?),
            None => None,
        };
        Ok(PbrMaterialV2 {
            base_color,
            metallic,
            roughness,
            emissive,
            base_color_texture,
            metallic_roughness_texture,
            normal_map,
            normal_scale,
        })
    }

    fn intern_shader(
        &mut self,
        stage: &CustomShaderStage,
        path: &str,
    ) -> Result<u32, CompileError> {
        let full_path = self.scene.base_dir.join(path);
        let source =
            std::fs::read_to_string(&full_path).map_err(|error| CompileError::InvalidEffect {
                id: "<custom_shader>".to_string(),
                message: format!(
                    "failed to read WGSL shader `{}`: {error}",
                    full_path.display()
                ),
            })?;
        let stage = match stage {
            CustomShaderStage::Camera => ShaderStageV2::Camera,
            CustomShaderStage::Scene3D => ShaderStageV2::Scene3D,
        };
        let candidate =
            ShaderV2::new(0, stage, source).map_err(|error| CompileError::InvalidEffect {
                id: "<custom_shader>".to_string(),
                message: format!("invalid WGSL shader `{}`: {error}", full_path.display()),
            })?;
        if let Some(existing) = self.shader_by_hash.get(&candidate.sha256) {
            return Ok(*existing);
        }
        let pool_id =
            u32::try_from(self.pool.shaders.len()).map_err(|_| CompileError::InvalidEffect {
                id: "<custom_shader>".to_string(),
                message: "IR v0.2 shader pool exceeds u32 capacity".to_string(),
            })?;
        let shader = ShaderV2::new(pool_id, stage, candidate.source).map_err(|error| {
            CompileError::InvalidEffect {
                id: "<custom_shader>".to_string(),
                message: format!(
                    "failed to intern WGSL shader `{}`: {error}",
                    full_path.display()
                ),
            }
        })?;
        let hash = shader.sha256;
        self.pool.shaders.push(shader);
        self.shader_by_hash.insert(hash, pool_id);
        Ok(pool_id)
    }

    fn intern_lut3d(&mut self, cube: &rastr_ir::CubeLut) -> Result<u32, CompileError> {
        let candidate = Lut3DV2::new(
            0,
            cube.size,
            cube.domain_min,
            cube.domain_max,
            cube.values.clone(),
        )
        .map_err(|error| CompileError::InvalidEffect {
            id: "<post_effects>".to_string(),
            message: format!("failed to intern lut3d resource: {error}"),
        })?;
        if let Some(existing) = self.lut3d_by_hash.get(&candidate.sha256) {
            return Ok(*existing);
        }
        let id = u32::try_from(self.pool.luts.len()).map_err(|_| CompileError::InvalidEffect {
            id: "<post_effects>".to_string(),
            message: "IR v0.2 LUT pool exceeds u32 capacity".to_string(),
        })?;
        let lut = Lut3DV2::new(
            id,
            cube.size,
            cube.domain_min,
            cube.domain_max,
            cube.values.clone(),
        )
        .map_err(|error| CompileError::InvalidEffect {
            id: "<post_effects>".to_string(),
            message: format!("failed to build lut3d resource: {error}"),
        })?;
        let hash = lut.sha256;
        self.pool.luts.push(lut);
        self.lut3d_by_hash.insert(hash, id);
        Ok(id)
    }

    fn intern_curve_lut(
        &mut self,
        rgb: &[[f64; 2]],
        luma: &[[f64; 2]],
    ) -> Result<u32, CompileError> {
        let size = rastr_ir::lut::CURVE_LUT_SIZE;
        let identity: Vec<f64> = (0..size)
            .map(|sample| f64::from(sample) / f64::from(size - 1))
            .collect();
        let rgb_table = if rgb.is_empty() {
            identity.clone()
        } else {
            rastr_ir::bake_monotone_curve(rgb, size).map_err(|error| {
                CompileError::InvalidEffect {
                    id: "<post_effects>".to_string(),
                    message: format!("failed to bake curves rgb: {}", error.message),
                }
            })?
        };
        let luma_table = if luma.is_empty() {
            identity
        } else {
            rastr_ir::bake_monotone_curve(luma, size).map_err(|error| {
                CompileError::InvalidEffect {
                    id: "<post_effects>".to_string(),
                    message: format!("failed to bake curves luma: {}", error.message),
                }
            })?
        };
        let values: Vec<[f64; 4]> = rgb_table
            .iter()
            .zip(luma_table.iter())
            .map(|(value, luma_value)| [*value, *value, *value, *luma_value])
            .collect();
        let candidate = CurveLutV2::new(0, size, values.clone()).map_err(|error| {
            CompileError::InvalidEffect {
                id: "<post_effects>".to_string(),
                message: format!("failed to intern curve LUT resource: {error}"),
            }
        })?;
        if let Some(existing) = self.curve_by_hash.get(&candidate.sha256) {
            return Ok(*existing);
        }
        let id =
            u32::try_from(self.pool.curves.len()).map_err(|_| CompileError::InvalidEffect {
                id: "<post_effects>".to_string(),
                message: "IR v0.2 curve LUT pool exceeds u32 capacity".to_string(),
            })?;
        let curve =
            CurveLutV2::new(id, size, values).map_err(|error| CompileError::InvalidEffect {
                id: "<post_effects>".to_string(),
                message: format!("failed to build curve LUT resource: {error}"),
            })?;
        let hash = curve.sha256;
        self.pool.curves.push(curve);
        self.curve_by_hash.insert(hash, id);
        Ok(id)
    }

    fn intern_hue_curve_lut(
        &mut self,
        hue_vs_sat: &[[f64; 2]],
        hue_vs_hue: &[[f64; 2]],
    ) -> Result<u32, CompileError> {
        let size = rastr_ir::lut::CURVE_LUT_SIZE;
        let identity_sat = vec![1.0_f64; size as usize];
        let identity_hue = vec![0.0_f64; size as usize];
        let sat_table = if hue_vs_sat.is_empty() {
            identity_sat
        } else {
            rastr_ir::bake_hue_vs_sat(hue_vs_sat, size).map_err(|error| {
                CompileError::InvalidEffect {
                    id: "<post_effects>".to_string(),
                    message: format!("failed to bake hue_vs_sat curve: {}", error.message),
                }
            })?
        };
        let hue_table = if hue_vs_hue.is_empty() {
            identity_hue
        } else {
            rastr_ir::bake_hue_vs_hue(hue_vs_hue, size).map_err(|error| {
                CompileError::InvalidEffect {
                    id: "<post_effects>".to_string(),
                    message: format!("failed to bake hue_vs_hue curve: {}", error.message),
                }
            })?
        };
        let values: Vec<[f64; 2]> = sat_table
            .iter()
            .zip(hue_table.iter())
            .map(|(sat, hue)| [*sat, *hue])
            .collect();
        let candidate = HueCurveLutV2::new(0, size, values.clone()).map_err(|error| {
            CompileError::InvalidEffect {
                id: "<post_effects>".to_string(),
                message: format!("failed to intern hue curve LUT resource: {error}"),
            }
        })?;
        if let Some(existing) = self.hue_curve_by_hash.get(&candidate.sha256) {
            return Ok(*existing);
        }
        let id =
            u32::try_from(self.pool.hue_curves.len()).map_err(|_| CompileError::InvalidEffect {
                id: "<post_effects>".to_string(),
                message: "IR v0.2 hue curve LUT pool exceeds u32 capacity".to_string(),
            })?;
        let curve =
            HueCurveLutV2::new(id, size, values).map_err(|error| CompileError::InvalidEffect {
                id: "<post_effects>".to_string(),
                message: format!("failed to build hue curve LUT resource: {error}"),
            })?;
        let hash = curve.sha256;
        self.pool.hue_curves.push(curve);
        self.hue_curve_by_hash.insert(hash, id);
        Ok(id)
    }

    fn map_global_post_effect(&mut self, effect: &EffectSpec) -> Result<Vec<OpV2>, CompileError> {
        match effect {
            EffectSpec::PrimaryGrade {
                lift,
                gamma,
                gain,
                offset,
            } => Ok(vec![OpV2::PostOp(PostOpV2::ColorGrade {
                lift: *lift,
                gamma: *gamma,
                gain: *gain,
                offset: *offset,
            })]),
            EffectSpec::Lut3D {
                path,
                strength,
                interpolation,
            } => {
                let full_path = self.scene.base_dir.join(path);
                let text = std::fs::read_to_string(&full_path).map_err(|error| {
                    CompileError::InvalidEffect {
                        id: "<post_effects>".to_string(),
                        message: format!(
                            "failed to read lut3d `.cube` file `{}`: {error}",
                            full_path.display()
                        ),
                    }
                })?;
                let cube =
                    rastr_ir::parse_cube(&text).map_err(|error| CompileError::InvalidEffect {
                        id: "<post_effects>".to_string(),
                        message: format!(
                            "invalid `.cube` LUT `{}`: {}",
                            full_path.display(),
                            error.message
                        ),
                    })?;
                let lut_id = self.intern_lut3d(&cube)?;
                Ok(vec![OpV2::PostOp(PostOpV2::Lut3D {
                    lut_id,
                    strength: *strength,
                    interpolation: *interpolation,
                })])
            }
            EffectSpec::Curves {
                rgb,
                luma,
                hue_vs_sat,
                hue_vs_hue,
            } => {
                let mut ops = Vec::new();
                if !rgb.is_empty() || !luma.is_empty() {
                    let lut_id = self.intern_curve_lut(rgb, luma)?;
                    ops.push(OpV2::PostOp(PostOpV2::Curves {
                        lut_id,
                        luma: !luma.is_empty(),
                    }));
                }
                if !hue_vs_sat.is_empty() || !hue_vs_hue.is_empty() {
                    let lut_id = self.intern_hue_curve_lut(hue_vs_sat, hue_vs_hue)?;
                    ops.push(OpV2::PostOp(PostOpV2::HueCurves { lut_id }));
                }
                Ok(ops)
            }
            EffectSpec::CustomShader { .. } => Err(CompileError::InvalidEffect {
                id: "<post_effects>".to_string(),
                message: "custom_shader post effect is emitted via the GPU linear-HDR shader stage before ToneMap".to_string(),
            }),
            other => Ok(vec![OpV2::PostOp(map_post_effect(other)?)]),
        }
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
        const SIZE: usize = 128;
        let mut pixels = Vec::with_capacity(SIZE * SIZE * 4);
        for py in 0..SIZE {
            for px in 0..SIZE {
                let dx = (px as f64 + 0.5) / SIZE as f64 * 2.0 - 1.0;
                let dy = (py as f64 + 0.5) / SIZE as f64 * 2.0 - 1.0;
                let alpha = crate::composite::soft_sprite_alpha(dx * dx + dy * dy);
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

fn svg_draw_path_eligible(
    meta: &ExpandedElement,
    scene: &NormalizedScene,
    resolved: &ResolvedElement,
    world: Mat4,
) -> bool {
    if !matches!(meta.shape, ShapeSpec::SvgPath { .. }) {
        return false;
    }
    if meta.is_3d
        || meta.parent.is_some()
        || meta.mask.is_some()
        || meta.blend != BlendMode::Normal
        || !effects_are_noop(&meta.effects)
        || meta.simulation.is_some()
        || scene.camera3d.is_some()
    {
        return false;
    }
    let _ = resolved;
    // Require a pure 2D xy affine matrix (no z shear / z offset).
    (world.m[2][0]).abs() <= 1e-9
        && (world.m[2][1]).abs() <= 1e-9
        && (world.m[2][2] - 1.0).abs() <= 1e-9
        && world.m[2][3].abs() <= 1e-9
        && (world.m[3][0]).abs() <= 1e-9
        && (world.m[3][1]).abs() <= 1e-9
        && (world.m[3][2]).abs() <= 1e-9
        && (world.m[3][3] - 1.0).abs() <= 1e-9
}

#[allow(clippy::too_many_arguments)]
fn emit_svg_path_draw_ops(
    meta: &ExpandedElement,
    resolved: &ResolvedElement,
    world: Mat4,
    time: f64,
    canvas_width: u32,
    canvas_height: u32,
    pool: &mut ResourcePoolV2,
    path_by_hash: &mut BTreeMap<[u8; 32], u32>,
) -> Result<Vec<OpV2>, CompileError> {
    let ShapeSpec::SvgPath {
        fill,
        stroke,
        join,
        cap,
        dash,
        dash_offset,
        ..
    } = &meta.shape
    else {
        return Ok(Vec::new());
    };
    let local_time = meta.time_remap.local_time_f64(time);
    let flattened = meta
        .shape
        .svg_path_at(local_time, meta.local_range, meta.fps)?;
    if flattened.is_empty() {
        return Ok(Vec::new());
    }
    let fitted = crate::assets::fit_path_subpaths(&flattened, resolved.dim);
    if fitted.is_empty() {
        return Ok(Vec::new());
    }
    let half_w = f64::from(canvas_width) * 0.5;
    let half_h = f64::from(canvas_height) * 0.5;
    let mut screen_subpaths: Vec<PathSubpathV2> = Vec::with_capacity(fitted.len());
    for sub in &fitted {
        let mut points = Vec::with_capacity(sub.points.len());
        for point in &sub.points {
            let wp = world.transform_point([point[0], point[1], 0.0]);
            points.push([wp[0] + half_w, half_h - wp[1]]);
        }
        screen_subpaths.push(PathSubpathV2 {
            points,
            closed: sub.closed,
        });
    }
    let candidate =
        PathV2::new(0, screen_subpaths.clone()).map_err(|error| CompileError::InvalidShape {
            id: resolved.id.clone(),
            message: format!("invalid svg_path geometry: {}", error.message),
        })?;
    let path_id = if let Some(existing) = path_by_hash.get(&candidate.sha256) {
        *existing
    } else {
        let slot = u32::try_from(pool.paths.len()).map_err(|_| CompileError::InvalidShape {
            id: resolved.id.clone(),
            message: "IR v0.2 path pool exceeds u32 capacity".to_string(),
        })?;
        let path =
            PathV2::new(slot, screen_subpaths).map_err(|error| CompileError::InvalidShape {
                id: resolved.id.clone(),
                message: format!("invalid svg_path geometry: {}", error.message),
            })?;
        let hash = path.sha256;
        pool.paths.push(path);
        path_by_hash.insert(hash, slot);
        slot
    };
    let trim = meta
        .shape
        .svg_trim_at(local_time, meta.local_range, meta.fps)?;
    let span = (trim.end - trim.start).clamp(0.0, 1.0);
    if span <= 1.0e-12 {
        return Ok(Vec::new());
    }
    let opacity = (resolved.local.opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    if opacity == 0 {
        return Ok(Vec::new());
    }
    let det = world.m[0][0] * world.m[1][1] - world.m[0][1] * world.m[1][0];
    let scale = det.abs().sqrt();
    let stroke_width = stroke.map(|s| s.width * scale).unwrap_or(0.0);
    let scaled_dash: Vec<f64> = dash.iter().map(|value| value * scale).collect();
    let scaled_dash_offset = dash_offset * scale;
    let base = (trim.start + trim.offset).rem_euclid(1.0);
    let top = base + span;
    let windows: Vec<[f64; 2]> = if top <= 1.0 {
        vec![[base, top]]
    } else {
        vec![[base, 1.0], [0.0, top - 1.0]]
    };
    let fill_rgba = fill.map(|rgb| [rgb.0[0], rgb.0[1], rgb.0[2], 255]);
    let stroke_rgba = stroke.map(|s| [s.color.0[0], s.color.0[1], s.color.0[2], 255]);
    let mut ops = Vec::with_capacity(windows.len());
    for window in windows {
        if window[1] <= window[0] + 1.0e-15 {
            continue;
        }
        ops.push(OpV2::DrawPath(DrawPathV2 {
            path: path_id,
            fill: fill_rgba,
            stroke: stroke_rgba,
            stroke_width,
            join: *join,
            cap: *cap,
            dash: scaled_dash.clone(),
            dash_offset: scaled_dash_offset,
            trim_start: window[0],
            trim_end: window[1],
            opacity,
        }));
    }
    Ok(ops)
}

fn build_instance_records(world: Mat4, instances: &[ModelInstanceSpec]) -> Vec<MeshInstanceV2> {
    let mut records = Vec::with_capacity(instances.len());
    for instance in instances {
        let local = Mat4::translation(instance.pos)
            .mul(&Mat4::rotation_x(instance.rot_x_deg))
            .mul(&Mat4::rotation_y(instance.rot_y_deg))
            .mul(&Mat4::rotation_z(instance.rot_z_deg))
            .mul(&Mat4::scale(instance.scale));
        let composed = world.mul(&local);
        records.push(MeshInstanceV2 {
            transform: composed.m,
            tint: instance.tint,
        });
    }
    records
}

fn build_instanced_draw(
    mesh_id: u32,
    buffer_id: u32,
    material: &PbrMaterialV2,
    opacity: f64,
    depth_test: bool,
    velocity: Option<[f64; 2]>,
) -> DrawMesh3DInstancedV2 {
    DrawMesh3DInstancedV2 {
        mesh: mesh_id,
        instances: buffer_id,
        material: material.clone(),
        opacity: (opacity.clamp(0.0, 1.0) * 255.0).round() as u8,
        depth_test,
        velocity,
    }
}

fn build_mesh_draw(
    mesh_id: u32,
    world: Mat4,
    material: &PbrMaterialV2,
    opacity: f64,
    depth_test: bool,
    velocity: Option<[f64; 2]>,
) -> Result<DrawMesh3DV2, CompileError> {
    Ok(DrawMesh3DV2 {
        mesh: mesh_id,
        transform: world.m,
        material: material.clone(),
        opacity: (opacity.clamp(0.0, 1.0) * 255.0).round() as u8,
        depth_test,
        velocity,
    })
}

fn emit_lighting(
    scene: &NormalizedScene,
    expanded: &[ExpandedElement],
    environment: Option<(u32, f64)>,
    ops: &mut Vec<OpV2>,
) -> Result<(), CompileError> {
    if !expanded.iter().any(|element| {
        matches!(
            element.shape,
            ShapeSpec::Model3d { .. } | ShapeSpec::Text3d { .. } | ShapeSpec::CustomShader3d { .. }
        )
    }) {
        return Ok(());
    }
    let mut directional: Option<DirectionalLightV2> = None;
    let mut ambient_color = [0.0_f64; 3];
    let mut ambient_intensity = 0.0_f64;
    let mut has_ambient = false;
    let mut shadow_map_size = DEFAULT_SHADOW_MAP_SIZE;
    let mut point_lights: Vec<PointLightV2> = Vec::new();
    let mut spot_lights: Vec<SpotLightV2> = Vec::new();
    for light in &scene.lights {
        match light {
            NormalizedLight::Directional {
                dir,
                color,
                intensity,
                cast_shadow,
                shadow_map_size: size,
            } => {
                if directional.is_some() {
                    return Err(CompileError::InvalidGeometry {
                        id: "<lights>".to_string(),
                        message: "IR v0.2 PBR supports exactly one directional light".to_string(),
                    });
                }
                let linear = srgb_rgb_to_linear(*color);
                shadow_map_size = *size;
                directional = Some(DirectionalLightV2 {
                    dir: *dir,
                    color: linear,
                    intensity: *intensity,
                    cast_shadow: *cast_shadow,
                });
            }
            NormalizedLight::Ambient { color, intensity } => {
                let linear = srgb_rgb_to_linear(*color);
                has_ambient = true;
                for channel in 0..3 {
                    ambient_color[channel] += linear[channel] * intensity;
                }
                ambient_intensity = 1.0;
            }
            NormalizedLight::Point {
                pos,
                color,
                intensity,
                range,
            } => {
                if point_lights.len() >= MAX_POINT_LIGHTS_V2 {
                    return Err(CompileError::InvalidGeometry {
                        id: "<lights>".to_string(),
                        message: format!(
                            "IR v0.2 PBR supports at most {MAX_POINT_LIGHTS_V2} point lights"
                        ),
                    });
                }
                point_lights.push(PointLightV2 {
                    pos: *pos,
                    color: srgb_rgb_to_linear(*color),
                    intensity: *intensity,
                    range: *range,
                });
            }
            NormalizedLight::Spot(spot) => {
                if spot_lights.len() >= MAX_SPOT_LIGHTS_V2 {
                    return Err(CompileError::InvalidGeometry {
                        id: "<lights>".to_string(),
                        message: format!(
                            "IR v0.2 PBR supports at most {MAX_SPOT_LIGHTS_V2} spot lights"
                        ),
                    });
                }
                spot_lights.push(SpotLightV2 {
                    pos: spot.pos,
                    target: spot.target,
                    color: srgb_rgb_to_linear(spot.color),
                    intensity: spot.intensity,
                    range: spot.range,
                    inner_angle_deg: spot.inner_angle_deg,
                    outer_angle_deg: spot.outer_angle_deg,
                });
            }
            NormalizedLight::Environment(_) => {
                return Err(CompileError::InvalidGeometry {
                    id: "<lights>".to_string(),
                    message: "environment light must be normalized into scene.environment"
                        .to_string(),
                });
            }
        }
    }
    if directional.is_none()
        && !has_ambient
        && environment.is_none()
        && point_lights.is_empty()
        && spot_lights.is_empty()
    {
        return Err(CompileError::InvalidGeometry {
            id: "<lights>".to_string(),
            message: "IR v0.2 PBR mesh elements require at least one directional, point, spot, ambient, or environment light"
                .to_string(),
        });
    }
    ops.push(OpV2::SetLighting(LightingV2 {
        directional,
        ambient: AmbientLightV2 {
            color: ambient_color,
            intensity: ambient_intensity,
        },
        environment: environment.map(|(map, intensity)| EnvironmentRefV2 { map, intensity }),
        shadow_map_size,
        point_lights,
        spot_lights,
    }));
    Ok(())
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
    defer_allowed: bool,
) -> Result<[u8; 32], CompileError> {
    let mut hasher = Sha256::new();
    hasher.update(meta.id.as_bytes());
    hasher.update(shape_fingerprint(&meta.shape, meta, time, assets)?);
    hasher.update((dim[0].to_bits()).to_le_bytes());
    hasher.update((dim[1].to_bits()).to_le_bytes());
    hasher.update(resolved.rgb.0);
    hasher.update(format!("{:?}", baked_effects(meta, defer_allowed)).as_bytes());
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
    defer_allowed: bool,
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
    let scaled_effects: Vec<EffectSpec> = baked_effects(meta, defer_allowed)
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

#[allow(clippy::too_many_arguments)]
fn quad_screen_velocity(
    quad: &CachedQuad,
    dim_prev: [f64; 2],
    dim_next: [f64; 2],
    world_prev: crate::scene3d::Mat4,
    world_next: crate::scene3d::Mat4,
    camera_prev: &CameraV2,
    camera_next: &CameraV2,
    id: &str,
    frame_width: u32,
    frame_height: u32,
) -> Result<[[f64; 2]; 4], CompileError> {
    let corners_for = |world: crate::scene3d::Mat4, dim: [f64; 2]| -> [[f64; 3]; 4] {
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
        [
            world.transform_point([local_min[0], local_min[1], 0.0]),
            world.transform_point([local_max[0], local_min[1], 0.0]),
            world.transform_point([local_max[0], local_max[1], 0.0]),
            world.transform_point([local_min[0], local_max[1], 0.0]),
        ]
    };
    let prev = corners_for(world_prev, dim_prev);
    let next = corners_for(world_next, dim_next);
    let center_prev = [
        (prev[0][0] + prev[1][0] + prev[2][0] + prev[3][0]) * 0.25,
        (prev[0][1] + prev[1][1] + prev[2][1] + prev[3][1]) * 0.25,
        (prev[0][2] + prev[1][2] + prev[2][2] + prev[3][2]) * 0.25,
    ];
    let center_next = [
        (next[0][0] + next[1][0] + next[2][0] + next[3][0]) * 0.25,
        (next[0][1] + next[1][1] + next[2][1] + next[3][1]) * 0.25,
        (next[0][2] + next[1][2] + next[2][2] + next[3][2]) * 0.25,
    ];
    let center_velocity = match (
        project_world_to_screen(camera_prev, center_prev, frame_width, frame_height, id)?,
        project_world_to_screen(camera_next, center_next, frame_width, frame_height, id)?,
    ) {
        (Some(a), Some(b)) => [b[0] - a[0], b[1] - a[1]],
        _ => [0.0, 0.0],
    };
    let mut out = [[0.0_f64; 2]; 4];
    for index in 0..4 {
        let projected_prev =
            project_world_to_screen(camera_prev, prev[index], frame_width, frame_height, id)?;
        let projected_next =
            project_world_to_screen(camera_next, next[index], frame_width, frame_height, id)?;
        if let (Some(a), Some(b)) = (projected_prev, projected_next) {
            out[index] = [b[0] - a[0], b[1] - a[1]];
        } else {
            // A corner crossing behind the near plane has no well-defined
            // screen-space velocity; fall back to the quad-center velocity for
            // every corner so the interpolated field stays bounded and
            // coherent for partially clipped quads.
            return Ok([center_velocity; 4]);
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn project_world_to_screen(
    camera: &CameraV2,
    world: [f64; 3],
    frame_width: u32,
    frame_height: u32,
    id: &str,
) -> Result<Option<[f64; 2]>, CompileError> {
    let err = |message: String| CompileError::InvalidGeometry {
        id: id.to_string(),
        message,
    };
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
    let right_raw = [
        forward[1] * camera.up[2] - forward[2] * camera.up[1],
        forward[2] * camera.up[0] - forward[0] * camera.up[2],
        forward[0] * camera.up[1] - forward[1] * camera.up[0],
    ];
    let right_len = dot3(right_raw, right_raw).sqrt();
    if !right_len.is_finite() || right_len <= 1.0e-12 {
        return Err(err("camera right vector is degenerate".to_string()));
    }
    let right = [
        right_raw[0] / right_len,
        right_raw[1] / right_len,
        right_raw[2] / right_len,
    ];
    let true_up = [
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    ];
    let relative = [
        world[0] - camera.pos[0],
        world[1] - camera.pos[1],
        world[2] - camera.pos[2],
    ];
    let cam = [
        dot3(relative, right),
        dot3(relative, true_up),
        dot3(relative, forward),
    ];
    if !cam[2].is_finite() || cam[2] <= camera.near {
        return Ok(None);
    }
    let (sin_half, cos_half) = sin_cos_deg(camera.fov_deg * 0.5);
    if sin_half.abs() <= 1.0e-12 {
        return Err(err(format!(
            "camera fov_deg {} is degenerate",
            camera.fov_deg
        )));
    }
    let focal = cos_half / sin_half;
    let aspect = f64::from(frame_width.max(1)) / f64::from(frame_height.max(1));
    let ndc_x = (cam[0] * focal / aspect) / cam[2];
    let ndc_y = (cam[1] * focal) / cam[2];
    let screen_x = (ndc_x * 0.5 + 0.5) * f64::from(frame_width);
    let screen_y = (1.0 - (ndc_y * 0.5 + 0.5)) * f64::from(frame_height);
    if !screen_x.is_finite() || !screen_y.is_finite() {
        return Ok(None);
    }
    Ok(Some([screen_x, screen_y]))
}

#[allow(clippy::too_many_arguments)]
fn emit_draw_quad(
    ops: &mut Vec<OpV2>,
    meta: &ExpandedElement,
    resolved: &ResolvedElement,
    quad: &CachedQuad,
    world: crate::scene3d::Mat4,
    camera: &CameraV2,
    frame_height: u32,
    defer_allowed: bool,
    velocity: Option<[[f64; 2]; 4]>,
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
    if let Some(deferred) = deferred_effects(meta, defer_allowed) {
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
        if let Some(corners) = velocity
            && corners
                .iter()
                .any(|corner| corner[0] != 0.0 || corner[1] != 0.0)
        {
            ops.push(OpV2::SetVelocity { corners });
        }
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
    if let Some(corners) = velocity
        && corners
            .iter()
            .any(|corner| corner[0] != 0.0 || corner[1] != 0.0)
    {
        ops.push(OpV2::SetVelocity { corners });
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

fn is_linear_hdr_grade(effect: &EffectSpec) -> bool {
    matches!(
        effect,
        EffectSpec::PrimaryGrade { .. } | EffectSpec::Lut3D { .. } | EffectSpec::Curves { .. }
    )
}

fn deferred_effects(meta: &ExpandedElement, defer_allowed: bool) -> Option<Vec<&EffectSpec>> {
    if !defer_allowed {
        return None;
    }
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

fn baked_effects(meta: &ExpandedElement, defer_allowed: bool) -> Vec<EffectSpec> {
    let defer = deferred_effects(meta, defer_allowed).is_some();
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
            fov_deg: sample_scalar(&c.fov_deg, time, range, scene.fps)?,
            near: sample_scalar(&c.near, time, range, scene.fps)?,
            far: sample_scalar(&c.far, time, range, scene.fps)?,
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
        EffectSpec::FilmGrain { amount } => Ok(PostOpV2::FilmGrain { amount: *amount }),
        EffectSpec::ChromaticAberration { strength } => {
            Ok(PostOpV2::ChromaticAberration {
                strength: *strength,
            })
        }
        EffectSpec::TurbulentDisplace {
            seed,
            frequency,
            octaves,
            persistence,
            amplitude_px,
            speed,
        } => Ok(PostOpV2::TurbulentDisplace {
            seed: *seed,
            frequency: *frequency,
            octaves: *octaves,
            persistence: *persistence,
            amplitude_px: *amplitude_px,
            speed: *speed,
        }),
        EffectSpec::ZoomBlur {
            center,
            strength,
            samples,
        } => Ok(PostOpV2::ZoomBlur {
            center: *center,
            strength: *strength,
            samples: *samples,
        }),
        EffectSpec::Swirl {
            center,
            radius,
            strength,
            angle_deg,
        } => Ok(PostOpV2::Swirl {
            center: *center,
            radius: *radius,
            strength: *strength,
            angle_deg: *angle_deg,
        }),
        EffectSpec::CircularRipple {
            center,
            frequency,
            amplitude,
            phase,
            radius,
            falloff,
        } => Ok(PostOpV2::CircularRipple {
            center: *center,
            frequency: *frequency,
            amplitude: *amplitude,
            phase: *phase,
            radius: *radius,
            falloff: *falloff,
        }),
        EffectSpec::EdgeGlow {
            color,
            threshold,
            intensity,
            radius,
        } => Ok(PostOpV2::EdgeGlow {
            color: *color,
            threshold: *threshold,
            intensity: *intensity,
            radius: *radius,
        }),
        EffectSpec::ReplaceColor {
            target_color,
            new_color,
            tolerance,
            softness,
        } => Ok(PostOpV2::ReplaceColor {
            target_color: *target_color,
            new_color: *new_color,
            tolerance: *tolerance,
            softness: *softness,
        }),
        EffectSpec::Pixelate { block_size } => Ok(PostOpV2::Pixelate {
            block_size: *block_size,
        }),
        EffectSpec::SpectralMap {
            phase,
            spread,
            mix,
        } => Ok(PostOpV2::SpectralMap {
            phase: *phase,
            spread: *spread,
            mix: *mix,
        }),
        EffectSpec::RadialRays {
            center,
            intensity,
            decay,
            samples,
            threshold,
        } => Ok(PostOpV2::RadialRays {
            center: *center,
            intensity: *intensity,
            decay: *decay,
            samples: *samples,
            threshold: *threshold,
        }),
        EffectSpec::HslQualifier {
            qualifier,
            matte_mode,
        } => Ok(PostOpV2::HslQualifier {
            hue_center_deg: qualifier.hue_center_deg,
            hue_range_deg: qualifier.hue_range_deg,
            sat_min: qualifier.sat_min,
            sat_max: qualifier.sat_max,
            luma_min: qualifier.luma_min,
            luma_max: qualifier.luma_max,
            softness: qualifier.softness,
            matte_mode: *matte_mode,
        }),
        EffectSpec::PrimaryGrade { .. }
        | EffectSpec::Lut3D { .. }
        | EffectSpec::Curves { .. } => Err(CompileError::InvalidEffect {
            id: "<post_effects>".to_string(),
            message: "linear-light grading effects are only supported as global post_effects in the v0.2 linear-HDR pipeline".to_string(),
        }),
        EffectSpec::CustomShader { .. } => Err(CompileError::InvalidEffect {
            id: "<post_effects>".to_string(),
            message: "custom_shader post effect must be emitted in the linear-HDR stage before tone_map".to_string(),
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
        EffectSpec::Swirl {
            center,
            radius,
            strength,
            angle_deg,
        } => EffectSpec::Swirl {
            center: *center,
            radius: radius * factor,
            strength: *strength,
            angle_deg: *angle_deg,
        },
        EffectSpec::CircularRipple {
            center,
            frequency,
            amplitude,
            phase,
            radius,
            falloff,
        } => EffectSpec::CircularRipple {
            center: *center,
            frequency: *frequency,
            amplitude: amplitude * factor,
            phase: *phase,
            radius: radius * factor,
            falloff: *falloff,
        },
        EffectSpec::EdgeGlow {
            color,
            threshold,
            intensity,
            radius,
        } => EffectSpec::EdgeGlow {
            color: *color,
            threshold: *threshold,
            intensity: *intensity,
            radius: radius * factor,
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
            let time_bits = if animators.is_empty() && typewriter.is_none() {
                0.0_f64
            } else {
                local_time
            };
            format!(
                "text|{content:?}|{font_path:?}|{fallback_fonts:?}|{font_size:?}|{color:?}|{letter_spacing:?}|{line_height:?}|{align:?}|{progress:?}|{overflow:?}|{animators:?}|{:?}",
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
        ShapeSpec::SvgPath {
            data,
            fill,
            stroke,
            join,
            cap,
            dash,
            dash_offset,
            morph_keyframes,
            ..
        } => {
            let trim = shape.svg_trim_at(local_time, meta.local_range, meta.fps)?;
            let evaluated = shape.svg_path_at(local_time, meta.local_range, meta.fps)?;
            format!(
                "svg|{data:?}|{fill:?}|{stroke:?}|{join:?}|{cap:?}|{dash:?}|{:?}|{morph_keyframes:?}|{evaluated:?}|{:?}|{:?}|{:?}",
                dash_offset.to_bits(),
                trim.start.to_bits(),
                trim.end.to_bits(),
                trim.offset.to_bits()
            )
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
            let source = rasterize_text(&TextRasterParams {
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
            })?;
            Ok(resample_if_needed(source, scaled_w, scaled_h))
        }
        ShapeSpec::Image { path, fit } => {
            render_image(assets, &resolved.id, path, *fit, scaled_dim)
        }
        ShapeSpec::SvgPath {
            data, fill, stroke, ..
        } => {
            let trim = meta
                .shape
                .svg_trim_at(local_time, meta.local_range, meta.fps)?;
            let source = crate::assets::render_svg_path_trimmed(
                &resolved.id,
                data,
                *fill,
                *stroke,
                dim,
                trim,
            )?;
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
        ShapeSpec::Text3d { .. } => Err(CompileError::InvalidShape {
            id: resolved.id.clone(),
            message: "text3d elements do not rasterize a 2D source texture".to_string(),
        }),
        ShapeSpec::CustomShader3d { .. } => Err(CompileError::InvalidShape {
            id: resolved.id.clone(),
            message: "custom_shader_3d elements do not rasterize a 2D source texture".to_string(),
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

/// Maps a validated display-space [`EffectSpec`] into its undrawn
/// [`PostOpV2`] instruction for project-level linking (`main.yaml`
/// `post_effects`, applied after the composited group targets outside shutter
/// accumulation).
///
/// Linearly-HDR-only effects (`primary_grade`, `lut3d`, `curves`,
/// `custom_shader`) are rejected with an explicit [`CompileError::InvalidEffect`]
/// because they cannot run as display-space post ops.
pub fn effect_to_linked_post_op(effect: &EffectSpec) -> Result<PostOpV2, CompileError> {
    map_post_effect(effect)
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

    #[test]
    fn velocity_shutter_emits_single_sample_velocity_buffer_path()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 3, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 60
  near: 0.1
  far: 1000
  shutter: {angle_deg: 180, phase_deg: -90, samples: 8}
elements:
  - id: mover
    range: [0, 3]
    is_3d: true
    pos:
      from: [16, 32]
      to: [48, 32]
      curve: linear
    anchor: [8, 8]
    dim: [16, 16]
    fill: "#ffffff"
"##;
        let scene = compile_scene(yaml)?;
        let (program, pool) = compile_frame_to_v2(&scene, 1)?;
        let shutter = require_op(&program, "BeginShutter", |op| {
            matches!(op, OpV2::BeginShutter { samples: 1, .. })
        });
        let velocity = require_op(&program, "SetVelocity", |op| {
            matches!(op, OpV2::SetVelocity { .. })
        });
        let post = require_op(&program, "VelocityMotionBlur", |op| {
            matches!(
                op,
                OpV2::PostOp(PostOpV2::VelocityMotionBlur {
                    shutter_angle_deg,
                    phase_deg,
                }) if (*shutter_angle_deg - 180.0).abs() < 1e-12
                    && (*phase_deg + 90.0).abs() < 1e-12
            )
        });
        assert!(shutter < velocity && velocity < post);
        assert_eq!(
            program
                .ops
                .iter()
                .filter(|op| matches!(op, OpV2::EndShutterSample))
                .count(),
            1,
            "velocity shutter must render exactly one sub-frame sample"
        );
        if let OpV2::SetVelocity { corners } = &program.ops[velocity] {
            assert!(
                corners[0][0] > 0.0,
                "moving card must have +x screen velocity"
            );
            for corner in corners {
                assert!(
                    corner[1].abs() < 1e-9,
                    "horizontal motion must have zero vertical velocity, got {corner:?}"
                );
            }
        }
        let rgba = execute_frame_v2(&program, &pool)?;
        assert_eq!(rgba.len(), 64 * 64 * 4);
        Ok(())
    }

    #[test]
    fn sample_shutter_mode_keeps_multi_sample_reference_path()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 3, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 60
  near: 0.1
  far: 1000
  shutter: {angle_deg: 360, phase_deg: -180, samples: 8, mode: samples}
elements:
  - id: mover
    range: [0, 3]
    is_3d: true
    pos:
      from: [16, 32]
      to: [48, 32]
      curve: linear
    anchor: [8, 8]
    dim: [16, 16]
    fill: "#ffffff"
"##;
        let scene = compile_scene(yaml)?;
        let (program, _pool) = compile_frame_to_v2(&scene, 1)?;
        let samples = match &program.ops[0] {
            OpV2::BeginShutter { samples, .. } => *samples,
            other => panic!("expected begin_shutter, got {other:?}"),
        };
        assert!(
            samples > 1,
            "mode: samples must keep multi-sample accumulation"
        );
        assert!(
            !program
                .ops
                .iter()
                .any(|op| matches!(op, OpV2::PostOp(PostOpV2::VelocityMotionBlur { .. })))
        );
        Ok(())
    }

    #[test]
    fn per_element_deferred_effects_run_once_per_frame_under_multisample_shutter()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 3, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 60
  near: 0.1
  far: 1000
  shutter: {angle_deg: 360, phase_deg: -180, samples: 8, mode: samples}
elements:
  - id: mover
    range: [0, 3]
    is_3d: true
    pos:
      from: [16, 32]
      to: [48, 32]
      curve: linear
    anchor: [8, 8]
    dim: [16, 16]
    fill: "#ffffff"
    effects:
      - type: glow
        threshold: 0.5
        softness: 0.2
        radius: 3.0
        intensity: 0.8
"##;
        let scene = compile_scene(yaml)?;
        let (program, pool) = compile_frame_to_v2(&scene, 1)?;
        let glow_count = program
            .ops
            .iter()
            .filter(|op| matches!(op, OpV2::PostOp(PostOpV2::Glow { .. })))
            .count();
        assert_eq!(
            glow_count, 0,
            "per-element glow is baked once into the cached source texture, not re-emitted per shutter sample"
        );
        assert_eq!(
            program
                .ops
                .iter()
                .filter(|op| matches!(op, OpV2::PushTarget))
                .count(),
            0,
            "multi-sample shutter must not re-run the per-element target stack per sample"
        );
        let samples = match &program.ops[0] {
            OpV2::BeginShutter { samples, .. } => *samples,
            other => panic!("expected begin_shutter, got {other:?}"),
        };
        assert!(samples > 1);
        assert_eq!(
            program
                .ops
                .iter()
                .filter(|op| matches!(op, OpV2::DrawQuad3D(_)))
                .count(),
            samples as usize,
            "one plain quad draw per shutter sample"
        );
        // The baked effect must still be applied to the element texture.
        let scene_no_glow = compile_scene(&yaml.replace(
            "    effects:\n      - type: glow\n        threshold: 0.5\n        softness: 0.2\n        radius: 3.0\n        intensity: 0.8\n",
            "",
        ))?;
        let (plain_program, plain_pool) = compile_frame_to_v2(&scene_no_glow, 1)?;
        let with_glow = execute_frame_v2(&program, &pool)?;
        let without_glow = execute_frame_v2(&plain_program, &plain_pool)?;
        assert_ne!(with_glow, without_glow, "baked glow must affect pixels");
        Ok(())
    }

    #[test]
    fn autofocus_target_emits_exact_world_center_focus_distance()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 3, background: "#000000"}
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
    range: [0, 3]
    is_3d: true
    pos:
      from: [20, 32]
      to: [44, 32]
      curve: linear
    anchor: [8, 8]
    dim: [16, 16]
    z: 40
    fill: "#ffffff"
"##;
        let scene = compile_scene(yaml)?;
        let (program, _pool) = compile_frame_to_v2(&scene, 1)?;
        let focus = program
            .ops
            .iter()
            .find_map(|op| match op {
                OpV2::PostOp(PostOpV2::Dof { focus_distance, .. }) => *focus_distance,
                _ => None,
            })
            .ok_or("expected a dof post op")?;
        // z = +40 moves the card toward the camera at z = 100 -> camera-space depth 60.
        assert!(
            (focus - 60.0).abs() < 1e-9,
            "expected focus distance 60.0, got {focus}"
        );
        Ok(())
    }

    #[test]
    fn autofocus_target_fails_loudly_for_missing_or_behind_camera_targets() {
        let missing = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 1, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 60
  near: 0.1
  far: 1000
  lens: {focal_length_mm: 35.0, sensor_width_mm: 36.0, f_stop: 2.8, focus_mode: autofocus_target, focus_target_id: nope, max_coc_px: 6.0}
elements:
  - id: hero
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [8, 8]
    dim: [16, 16]
    fill: "#ffffff"
"##;
        let scene = compile_scene(missing);
        let result = scene.and_then(|scene| compile_frame_to_v2(&scene, 0).map(|_| ()));
        assert!(result.is_err(), "missing autofocus target must fail loudly");

        let behind = missing
            .replace("focus_target_id: nope", "focus_target_id: hero")
            .replace(
                "pos: [32, 32]",
                "pos: [32, 32]
    z: 200",
            );
        let scene = compile_scene(&behind);
        let result = scene.and_then(|scene| compile_frame_to_v2(&scene, 0).map(|_| ()));
        assert!(
            result.is_err(),
            "behind-camera autofocus target must fail loudly"
        );
    }

    #[test]
    fn autofocus_target_keeps_moving_card_sharp_while_static_card_blurs_monotonically()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 4, background: "#000000"}
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 60
  near: 0.1
  far: 1000
  lens: {focal_length_mm: 35.0, sensor_width_mm: 36.0, f_stop: 1.4, focus_mode: autofocus_target, focus_target_id: hero, max_coc_px: 10.0}
elements:
  - id: hero
    range: [0, 4]
    is_3d: true
    pos:
      from: [26, 32]
      to: [48, 32]
      curve: linear
    anchor: [8, 8]
    dim: [16, 16]
    z:
      from: 20
      to: -20
      curve: linear
    fill: "#ffffff"
  - id: static_card
    range: [0, 4]
    is_3d: true
    pos: [6, 60]
    anchor: [2, 2]
    dim: [4, 4]
    z: 20
    fill: "#ffffff"
"##;
        let scene = compile_scene(yaml)?;
        let mut hero_edge = Vec::new();
        let mut static_spread = Vec::new();
        for frame in 0..4_u64 {
            let (program, pool) = compile_frame_to_v2(&scene, frame)?;
            let rgba = execute_frame_v2(&program, &pool)?;
            // Hero is razor sharp: in-focus pixels keep full saturated white.
            let mut hero_white = 0_usize;
            for y in 0..45 {
                for x in 16..64 {
                    if rgba[(y * 64 + x) * 4] == 255 {
                        hero_white += 1;
                    }
                }
            }
            hero_edge.push(hero_white);
            // Stationary card at fixed depth 80 starts in focus and defocuses
            // as autofocus tracks the hero from depth 80 to 120.
            let mut peak = 0_u8;
            for y in 46..58 {
                for x in 8..22 {
                    peak = peak.max(rgba[(y * 64 + x) * 4]);
                }
            }
            static_spread.push(peak);
        }
        assert!(
            hero_edge.iter().all(|white| *white >= 25),
            "autofocus_target hero must stay razor sharp on every frame: saturated pixels={hero_edge:?}"
        );
        assert_eq!(static_spread[0], 255, "stationary card starts in focus");
        assert!(
            static_spread[1] < static_spread[0]
                && static_spread[2] <= static_spread[1]
                && static_spread[3] <= static_spread[2],
            "stationary card must lose peak sharpness as focus diverges: {static_spread:?}"
        );
        Ok(())
    }

    fn grading_temp_dir(name: &str) -> Result<std::path::PathBuf, std::io::Error> {
        let dir = std::env::temp_dir().join(format!(
            "rastr-emit-v2-grading-{}-{name}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn write_cube_file(
        dir: &std::path::Path,
        name: &str,
        warm: bool,
    ) -> Result<(), std::io::Error> {
        let mut text = String::from("TITLE \"test\"\nLUT_3D_SIZE 2\n");
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    let r_f = r as f64;
                    let g_f = g as f64;
                    let b_f = b as f64;
                    if warm {
                        text.push_str(&format!(
                            "{:.6} {:.6} {:.6}\n",
                            (r_f * 1.2 + 0.05).min(1.0),
                            g_f,
                            (b_f * 0.8).max(0.0)
                        ));
                    } else {
                        text.push_str(&format!("{r_f:.6} {g_f:.6} {b_f:.6}\n"));
                    }
                }
            }
        }
        std::fs::write(dir.join(name), text)
    }

    #[test]
    fn primary_grade_lut3d_and_curves_emit_linear_hdr_ops_and_pool_resources()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = grading_temp_dir("emit")?;
        write_cube_file(&dir, "warm.cube", true)?;
        let yaml = r##"
canvas: {width: 64, height: 64, fps: 30/1, frames: 1, background: "#204060"}
elements:
  - id: card
    range: [0, 1]
    pos: [12, 12]
    dim: [40, 40]
    fill: "#d08040"
post_effects:
  - type: primary_grade
    lift: [0.02, 0.01, 0.0]
    gamma: [0.95, 1.0, 1.05]
    gain: [1.1, 1.0, 0.9]
    offset: [0.0, 0.01, -0.01]
  - type: lut3d
    path: warm.cube
    strength: 0.8
  - type: curves
    rgb: [[0.0, 0.0], [0.25, 0.22], [0.75, 0.82], [1.0, 1.0]]
    luma: [[0.0, 0.0], [0.5, 0.52], [1.0, 1.0]]
"##;
        let scene = crate::lower::compile_scene_with_base_dir(yaml, &dir)?;
        let (program, pool) = compile_frame_to_v2(&scene, 0)?;
        program.validate_with_pool(&pool)?;
        assert_eq!(pool.luts.len(), 1);
        assert_eq!(pool.curves.len(), 1);
        assert_eq!(pool.luts[0].sha256.len(), 32);

        let index_of = |predicate: &dyn Fn(&OpV2) -> bool, name: &str| -> Result<usize, String> {
            program
                .ops
                .iter()
                .position(predicate)
                .ok_or_else(|| format!("missing {name} op"))
        };
        let begin = index_of(
            &|op| matches!(op, OpV2::BeginShutter { .. }),
            "begin_shutter",
        )?;
        let end = index_of(
            &|op| matches!(op, OpV2::EndShutterSample),
            "end_shutter_sample",
        )?;
        let grade = index_of(
            &|op| matches!(op, OpV2::PostOp(PostOpV2::ColorGrade { .. })),
            "color_grade",
        )?;
        let lut = index_of(
            &|op| matches!(op, OpV2::PostOp(PostOpV2::Lut3D { .. })),
            "lut3d",
        )?;
        let curves = index_of(
            &|op| matches!(op, OpV2::PostOp(PostOpV2::Curves { .. })),
            "curves",
        )?;
        let tone = index_of(
            &|op| matches!(op, OpV2::PostOp(PostOpV2::ToneMap { .. })),
            "tone_map",
        )?;
        assert!(begin < end && end < grade && grade < lut && lut < curves && curves < tone);

        let first = execute_frame_v2(&program, &pool)?;
        let second = execute_frame_v2(&program, &pool)?;
        assert_eq!(first, second, "graded frame must be deterministic");

        // Identical LUT effects in the same scene are deduplicated by SHA-256.
        let dedup_yaml = yaml.replace(
            "  - type: curves",
            "  - type: lut3d\n    path: warm.cube\n  - type: curves",
        );
        let scene = crate::lower::compile_scene_with_base_dir(&dedup_yaml, &dir)?;
        let (_, pool) = compile_frame_to_v2(&scene, 0)?;
        assert_eq!(
            pool.luts.len(),
            1,
            "identical .cube LUT content must deduplicate"
        );
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn grading_yaml_validation_and_cube_errors_fail_loudly()
    -> Result<(), Box<dyn std::error::Error>> {
        let base = "canvas: {width: 16, height: 16, fps: 30/1, frames: 1, background: \"#000000\"}\nelements:\n  - id: box\n    range: [0, 1]\n    pos: [2, 2]\n    dim: [8, 8]\n    fill: \"#ffffff\"\n";
        let invalid_cases = [
            "post_effects:\n  - type: primary_grade\n    gain: -0.1\n",
            "post_effects:\n  - type: primary_grade\n    gamma: 0\n",
            "post_effects:\n  - type: primary_grade\n    lift: .nan\n",
            "post_effects:\n  - type: primary_grade\n    bogus: 1\n",
            "post_effects:\n  - type: curves\n    rgb: [[0.5, 0.1], [0.25, 0.2]]\n",
            "post_effects:\n  - type: curves\n    rgb: [[0.0, 0.1]]\n",
            "post_effects:\n  - type: curves\n",
            "post_effects:\n  - type: curves\n    luma: [[0.0, -0.1], [1.0, 1.0]]\n",
            "post_effects:\n  - type: lut3d\n    path: foo.cube\n    strength: 1.5\n",
            "post_effects:\n  - type: lut3d\n    path: foo.cube\n    extra: 1\n",
            "post_effects:\n  - type: lut3d\n    strength: 1.0\n",
        ];
        for (index, suffix) in invalid_cases.iter().enumerate() {
            let yaml = format!("{base}{suffix}");
            let result = compile_scene(&yaml);
            assert!(
                result.is_err(),
                "invalid grading case {index} must fail loudly"
            );
        }
        let element_effect_yaml = "canvas: {width: 16, height: 16, fps: 30/1, frames: 1, background: \"#000000\"}\nelements:\n  - id: box\n    range: [0, 1]\n    pos: [2, 2]\n    dim: [8, 8]\n    fill: \"#ffffff\"\n    effects:\n      - type: primary_grade\n        gain: [1, 1, 1]\n";
        assert!(
            compile_scene(element_effect_yaml).is_err(),
            "linear-HDR grading effects must be rejected in per-element effects"
        );

        let dir = grading_temp_dir("errors")?;
        std::fs::write(dir.join("bad.cube"), "LUT_3D_SIZE 2\n0 0 0\n")?;
        let yaml = format!("{base}post_effects:\n  - type: lut3d\n    path: bad.cube\n");
        let scene = crate::lower::compile_scene_with_base_dir(&yaml, &dir)?;
        let result = compile_frame_to_v2(&scene, 0);
        assert!(result.is_err(), "malformed .cube LUT must fail loudly");
        let missing = yaml.replace("bad.cube", "missing.cube");
        let scene = crate::lower::compile_scene_with_base_dir(&missing, &dir)?;
        assert!(
            compile_frame_to_v2(&scene, 0).is_err(),
            "missing .cube LUT must fail loudly"
        );
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn plan_summary_reports_linear_grading_math() -> Result<(), Box<dyn std::error::Error>> {
        let dir = grading_temp_dir("plan")?;
        write_cube_file(&dir, "warm.cube", true)?;
        let yaml = r##"
canvas: {width: 16, height: 16, fps: 30/1, frames: 1, background: "#000000"}
elements:
  - id: box
    range: [0, 1]
    pos: [2, 2]
    dim: [8, 8]
    fill: "#ffffff"
post_effects:
  - type: primary_grade
    lift: [0.01, 0.02, 0.03]
    gamma: [0.9, 1.0, 1.1]
    gain: [1.05, 1.0, 0.95]
    offset: [0.0, 0.0, 0.0]
  - type: lut3d
    path: warm.cube
    strength: 0.5
  - type: curves
    rgb: [[0.0, 0.0], [1.0, 1.0]]
"##;
        let scene = crate::lower::compile_scene_with_base_dir(yaml, &dir)?;
        let plan = crate::lower::plan_summary(&scene);
        assert!(plan.contains("post_effect primary_grade linear"), "{plan}");
        assert!(plan.contains("out=pow(v,1/gamma)*gain+offset"), "{plan}");
        assert!(
            plan.contains("post_effect lut3d linear path \"warm.cube\" strength 0.5"),
            "{plan}"
        );
        assert!(plan.contains("post_effect curves linear"), "{plan}");
        assert!(
            plan.contains("spline=monotone_cubic samples=1024"),
            "{plan}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn color_grade_alias_parses_linear_wheels_and_rejects_mixed_legacy()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 8, height: 8, fps: 30/1, frames: 1, background: "#000000"}
elements: []
post_effects:
  - type: color_grade
    lift: [0.01, 0.02, 0.03]
    gamma: [0.9, 1.0, 1.1]
    gain: [1.05, 1.0, 0.95]
    offset: [0.0, 0.0, 0.0]
"##;
        let scene = compile_scene(yaml)?;
        match scene.post_effects.first() {
            Some(EffectSpec::PrimaryGrade {
                lift,
                gamma,
                gain,
                offset,
            }) => {
                assert_eq!(*lift, [0.01, 0.02, 0.03]);
                assert_eq!(*gamma, [0.9, 1.0, 1.1]);
                assert_eq!(*gain, [1.05, 1.0, 0.95]);
                assert_eq!(*offset, [0.0, 0.0, 0.0]);
            }
            other => return Err(format!("expected PrimaryGrade, got {other:?}").into()),
        }
        let mixed = yaml.replace("lift:", "brightness: 0.1\n    lift:");
        assert!(
            compile_scene(&mixed).is_err(),
            "mixing legacy brightness with linear wheels must fail loudly"
        );
        Ok(())
    }
    #[test]
    fn pbr_showcase_compiles_to_mesh_and_lighting_ir_round_trip()
    -> Result<(), Box<dyn std::error::Error>> {
        let examples_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        let yaml_path = examples_dir.join("pbr_showcase.yaml");
        let yaml = std::fs::read_to_string(&yaml_path)?;
        let scene = crate::lower::compile_scene_with_base_dir(&yaml, &examples_dir)?;
        let mut compiler = V2SceneCompiler::new(&scene)?;
        let program = compiler.compile_frame(0)?;
        let pool = compiler.pool();
        pool.validate()?;
        program.validate_with_pool(pool)?;
        assert_eq!(pool.meshes.len(), 3, "plane + shared sphere + cube");
        let lighting_ops = program
            .ops
            .iter()
            .filter(|op| matches!(op, OpV2::SetLighting(_)))
            .count();
        let mesh_ops = program
            .ops
            .iter()
            .filter(|op| matches!(op, OpV2::DrawMesh3D(_)))
            .count();
        assert_eq!(lighting_ops, 1);
        assert_eq!(mesh_ops, 4);
        let bytes = rastr_ir::v2::encode_rbc_v2(&program)?;
        let decoded = rastr_ir::v2::decode_rbc_v2(&bytes)?;
        assert_eq!(decoded, program);
        let text = rastr_ir::v2::disasm_v2(&program);
        assert!(text.contains("set_lighting 1 "));
        assert_eq!(rastr_ir::v2::asm_v2(&text)?, program);
        // Sphere meshes must carry smooth per-vertex normals, cube stays flat.
        let sphere_smooth = pool.meshes.iter().any(|mesh| {
            mesh.normals.len() == mesh.vertices.len()
                && mesh.indices.chunks_exact(3).any(|tri| {
                    let n0 = mesh.normals[tri[0] as usize];
                    let n1 = mesh.normals[tri[1] as usize];
                    (n0[0] - n1[0]).abs() + (n0[1] - n1[1]).abs() + (n0[2] - n1[2]).abs() > 1.0e-4
                })
        });
        assert!(
            sphere_smooth,
            "sphere mesh must have smooth per-vertex normals"
        );
        let cube_flat = pool.meshes.iter().any(|mesh| {
            mesh.normals.len() == mesh.vertices.len()
                && mesh.indices.chunks_exact(3).all(|tri| {
                    let n0 = mesh.normals[tri[0] as usize];
                    let n1 = mesh.normals[tri[1] as usize];
                    let n2 = mesh.normals[tri[2] as usize];
                    n0 == n1 && n1 == n2
                })
        });
        assert!(cube_flat, "cube mesh must stay flat-shaded per face");
        // Deterministic compilation across repeated runs.
        let mut compiler2 = V2SceneCompiler::new(&scene)?;
        let program2 = compiler2.compile_frame(0)?;
        assert_eq!(program2, program);
        assert_eq!(compiler2.pool(), pool);
        Ok(())
    }

    #[test]
    fn soft_particle_emitter_renders_radial_bokeh_orbs_not_hard_dots()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: orbs
    range: [0, 1]
    pos: [0, 0]
    dim: [64, 64]
    fill: \"#ffffff\"
    simulation:
      type: particle_emitter
      seed: 7
      spawn_rate: 1
      lifetime: 1
      pos: [28, 28]
      spread: 0
      speed: 0
      gravity: [0, 0]
      dim: [20, 20]
      soft: true
";
        let scene = crate::compile_scene(yaml)?;
        let (program, pool) = compile_frame_to_v2(&scene, 0)?;
        assert!(
            !pool.textures.is_empty(),
            "soft particle mode must intern a radial sprite texture"
        );
        let frame = rastr_backend::execute_frame_v2(&program, &pool)?;
        let lum = |x: usize, y: usize| -> f64 {
            let base = (y * 64 + x) * 4;
            0.2126 * f64::from(frame[base])
                + 0.7152 * f64::from(frame[base + 1])
                + 0.0722 * f64::from(frame[base + 2])
        };
        // The particle center sits at (28 + 10, 28 + 10) = (38, 38).
        let center = lum(38, 38);
        assert!(center > 180.0, "soft orb center must be bright: {center}");
        // Smooth radial gradient: bright core, dimmer mid radius, near-zero rim.
        let mid = lum(45, 38);
        let rim = lum(47, 38);
        assert!(
            center > mid && mid > rim,
            "soft orb must fall off smoothly: center={center} mid={mid} rim={rim}"
        );
        assert!(
            rim < 60.0,
            "outer rim must fade softly instead of forming a hard dot: {rim}"
        );
        // Pixels outside the orb stay black: the sprite never paints a hard box.
        assert_eq!(lum(24, 38), 0.0);
        assert_eq!(lum(52, 38), 0.0);
        // Deterministic across repeated compilation and execution.
        let (program_again, pool_again) = compile_frame_to_v2(&scene, 0)?;
        assert_eq!(program_again, program);
        assert_eq!(pool_again.textures, pool.textures);
        assert_eq!(
            rastr_backend::execute_frame_v2(&program_again, &pool_again)?,
            frame
        );
        Ok(())
    }

    #[test]
    fn film_grain_and_chromatic_aberration_emit_display_post_ops_and_plan_lines()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 1
  background: \"#000000\"
post_effects:
  - type: film_grain
    amount: 0.12
  - type: chromatic_aberration
    strength: 0.03
elements:
  - id: box
    range: [0, 1]
    pos: [0, 0]
    dim: [32, 32]
    fill: \"#ff8000\"
";
        let scene = crate::compile_scene(yaml)?;
        let plan = crate::plan_summary(&scene);
        assert!(
            plan.contains("post_effect film_grain display amount 0.12"),
            "{plan}"
        );
        assert!(
            plan.contains("post_effect chromatic_aberration display strength 0.03"),
            "{plan}"
        );
        let (program, pool) = compile_frame_to_v2(&scene, 0)?;
        let grain = program
            .ops
            .iter()
            .filter(|op| matches!(op, OpV2::PostOp(PostOpV2::FilmGrain { .. })))
            .count();
        let chroma = program
            .ops
            .iter()
            .filter(|op| matches!(op, OpV2::PostOp(PostOpV2::ChromaticAberration { .. })))
            .count();
        assert_eq!(grain, 1);
        assert_eq!(chroma, 1);
        let bytes = rastr_ir::v2::encode_rbc_v2(&program)?;
        assert_eq!(rastr_ir::v2::decode_rbc_v2(&bytes)?, program);
        let text = rastr_ir::v2::disasm_v2(&program);
        assert!(text.contains("postop film_grain 0.12"), "{text}");
        assert!(text.contains("postop chromatic_aberration 0.03"), "{text}");
        assert_eq!(rastr_ir::v2::asm_v2(&text)?, program);
        let frame = rastr_backend::execute_frame_v2(&program, &pool)?;
        assert!(frame.chunks_exact(4).any(|px| px[0] > 0));
        Ok(())
    }

    #[test]
    fn lens_distortion_and_vignette_emit_post_ops_and_plan_lines()
    -> Result<(), Box<dyn std::error::Error>> {
        let base = "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 100]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 60
  near: 0.1
  far: 1000
  lens: {focal_length_mm: 35.0, sensor_width_mm: 36.0, f_stop: 2.8, focus_mode: autofocus_center, max_coc_px: 4.0}
elements:
  - id: card
    range: [0, 1]
    is_3d: true
    pos: [16, 16]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#ffffff\"
";
        // Defaults (absent lens_distortion / cos4_vignette) emit no new op.
        let default_scene = compile_scene(base)?;
        let (default_program, _) = compile_frame_to_v2(&default_scene, 0)?;
        assert!(
            !default_program
                .ops
                .iter()
                .any(|op| matches!(op, OpV2::PostOp(PostOpV2::LensDistortion { .. }))),
            "default lens must not emit lens_distortion: {:#?}",
            default_program.ops
        );
        let default_plan = crate::plan_summary(&default_scene);
        assert!(
            !default_plan.contains("lens_distortion"),
            "default plan must not mention lens_distortion:\n{default_plan}"
        );
        assert_eq!(
            default_program,
            compile_frame_to_v2(&default_scene, 0)?.0,
            "default lens compilation must be deterministic"
        );

        // Distortion plus boolean vignette.
        let with_bool = base.replace(
            "max_coc_px: 4.0}",
            "max_coc_px: 4.0, lens_distortion: {k1: 0.12, k2: -0.03}, cos4_vignette: true}",
        );
        let scene = compile_scene(&with_bool)?;
        let plan = crate::plan_summary(&scene);
        assert!(
            plan.contains(
                "lens_distortion k1 0.1200 k2 -0.0300 cos4_vignette 1.0000 fov_deg camera"
            ),
            "{plan}"
        );
        assert!(
            plan.contains(
                "dst_scale=1+k1*r_norm^2+k2*r_norm^4 cos4=1/(1+r_norm^2*tan^2(fov/2))^2 factor=1+s*(cos4-1)"
            ),
            "{plan}"
        );
        let (program, pool) = compile_frame_to_v2(&scene, 0)?;
        let lens_ops: Vec<&PostOpV2> = program
            .ops
            .iter()
            .filter_map(|op| match op {
                OpV2::PostOp(post @ PostOpV2::LensDistortion { .. }) => Some(post),
                _ => None,
            })
            .collect();
        assert_eq!(lens_ops.len(), 1);
        match lens_ops[0] {
            PostOpV2::LensDistortion {
                k1,
                k2,
                cos4_vignette,
                fov_deg,
            } => {
                assert_eq!(*k1, 0.12);
                assert_eq!(*k2, -0.03);
                assert_eq!(*cos4_vignette, 1.0);
                assert_eq!(*fov_deg, 60.0);
            }
            other => return Err(format!("unexpected op {other:?}").into()),
        }
        // Emitted after Dof and before Exposure/ToneMap in the linear-HDR chain.
        let dof_index = program
            .ops
            .iter()
            .position(|op| matches!(op, OpV2::PostOp(PostOpV2::Dof { .. })))
            .ok_or("expected a dof post op")?;
        let lens_index = program
            .ops
            .iter()
            .position(|op| matches!(op, OpV2::PostOp(PostOpV2::LensDistortion { .. })))
            .ok_or("expected a lens_distortion post op")?;
        let exposure_index = program
            .ops
            .iter()
            .position(|op| matches!(op, OpV2::PostOp(PostOpV2::Exposure { .. })))
            .ok_or("expected an exposure post op")?;
        let tonemap_index = program
            .ops
            .iter()
            .position(|op| matches!(op, OpV2::PostOp(PostOpV2::ToneMap { .. })))
            .ok_or("expected a tone_map post op")?;
        assert!(
            dof_index < lens_index && lens_index < exposure_index && exposure_index < tonemap_index,
            "unexpected lens op order: {:#?}",
            program.ops
        );
        let bytes = rastr_ir::v2::encode_rbc_v2(&program)?;
        assert_eq!(rastr_ir::v2::decode_rbc_v2(&bytes)?, program);
        let text = rastr_ir::v2::disasm_v2(&program);
        assert!(
            text.contains("postop lens_distortion 0.12 -0.03 1.0 60.0"),
            "{text}"
        );
        assert_eq!(rastr_ir::v2::asm_v2(&text)?, program);
        let frame = rastr_backend::execute_frame_v2(&program, &pool)?;
        assert!(frame.chunks_exact(4).any(|px| px[0] > 0));

        // Numeric vignette strength in [0, 1].
        let with_number = base.replace("max_coc_px: 4.0}", "max_coc_px: 4.0, cos4_vignette: 0.6}");
        let scene = compile_scene(&with_number)?;
        let (program, _) = compile_frame_to_v2(&scene, 0)?;
        assert!(program.ops.iter().any(|op| matches!(
            op,
            OpV2::PostOp(PostOpV2::LensDistortion {
                k1: 0.0,
                k2: 0.0,
                cos4_vignette: 0.6,
                fov_deg: 60.0,
            })
        )));
        let zero_vignette = base.replace(
            "max_coc_px: 4.0}",
            "max_coc_px: 4.0, cos4_vignette: false, lens_distortion: {k1: 0.0, k2: 0.0}}",
        );
        let scene = compile_scene(&zero_vignette)?;
        let (program, _) = compile_frame_to_v2(&scene, 0)?;
        assert!(
            !program
                .ops
                .iter()
                .any(|op| matches!(op, OpV2::PostOp(PostOpV2::LensDistortion { .. }))),
            "explicit zero distortion/vignette must emit no op"
        );

        // Invalid lens YAML fails loudly.
        for (needle, replacement) in [
            (
                "lens_distortion: {k1: 0.12, k2: -0.03}",
                "lens_distortion: {k1: 0.12, k2: -0.03, mystery: 1}",
            ),
            (
                "lens_distortion: {k1: 0.12, k2: -0.03}",
                "lens_distortion: {k1: 2.0, k2: 0.0}",
            ),
            (
                "lens_distortion: {k1: 0.12, k2: -0.03}",
                "lens_distortion: {k1: .nan, k2: 0.0}",
            ),
            ("cos4_vignette: true", "cos4_vignette: 1.5"),
            ("cos4_vignette: true", "cos4_vignette: .inf"),
            ("cos4_vignette: true", "cos4_vignette: \"yes\""),
            ("max_coc_px: 4.0,", "mystery: 1, max_coc_px: 4.0,"),
        ] {
            let bad = with_bool.replace(needle, replacement);
            assert_ne!(bad, with_bool, "replacement must change YAML");
            assert!(
                compile_scene(&bad).is_err(),
                "invalid lens YAML must be rejected: {replacement}"
            );
        }
        Ok(())
    }

    #[test]
    fn turbulent_displace_emits_display_post_op_and_plan_line()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 2
  background: \"#000000\"
post_effects:
  - type: turbulent_displace
    seed: 20261227
    frequency: 2.5
    octaves: 3
    persistence: 0.4
    amplitude_px: 8.0
    speed: 0.5
elements:
  - id: box
    range: [0, 2]
    pos: [0, 0]
    dim: [32, 32]
    fill: \"#ff8000\"
";
        let scene = compile_scene(yaml)?;
        let plan = crate::plan_summary(&scene);
        assert!(
            plan.contains(
                "post_effect turbulent_displace display seed 20261227 frequency 2.5 octaves 3 persistence 0.4 amplitude_px 8 speed 0.5"
            ),
            "{plan}"
        );
        assert!(
            plan.contains(
                "cycles=frame_index*speed*rate.den/rate.num noise_hash=(mix32(mix32(mix32(x^0x9e3779b9)^y)^seed)&0x00ffffff)/16777215"
            ),
            "{plan}"
        );
        let (program, pool) = compile_frame_to_v2(&scene, 0)?;
        let turbulent: Vec<&PostOpV2> = program
            .ops
            .iter()
            .filter_map(|op| match op {
                OpV2::PostOp(post @ PostOpV2::TurbulentDisplace { .. }) => Some(post),
                _ => None,
            })
            .collect();
        assert_eq!(turbulent.len(), 1);
        assert_eq!(
            *turbulent[0],
            PostOpV2::TurbulentDisplace {
                seed: 20_261_227,
                frequency: 2.5,
                octaves: 3,
                persistence: 0.4,
                amplitude_px: 8.0,
                speed: 0.5,
            }
        );
        let bytes = rastr_ir::v2::encode_rbc_v2(&program)?;
        assert_eq!(rastr_ir::v2::decode_rbc_v2(&bytes)?, program);
        let text = rastr_ir::v2::disasm_v2(&program);
        assert!(
            text.contains("postop turbulent_displace 20261227 2.5 3 0.4 8.0 0.5"),
            "{text}"
        );
        assert_eq!(rastr_ir::v2::asm_v2(&text)?, program);
        let frame = rastr_backend::execute_frame_v2(&program, &pool)?;
        assert!(frame.chunks_exact(4).any(|px| px[0] > 0));

        // Amplitude 0 is a no-op identity.
        let zero_amp = yaml.replace("amplitude_px: 8.0", "amplitude_px: 0.0");
        let zero_scene = compile_scene(&zero_amp)?;
        assert!(
            crate::effects::effects_are_noop(&zero_scene.post_effects),
            "amplitude 0 must be a no-op"
        );
        let no_effect_scene = compile_scene(&yaml.replace(
            "post_effects:\n  - type: turbulent_displace\n    seed: 20261227\n    frequency: 2.5\n    octaves: 3\n    persistence: 0.4\n    amplitude_px: 8.0\n    speed: 0.5\n",
            "",
        ))?;
        let (no_effect_program, no_effect_pool) = compile_frame_to_v2(&no_effect_scene, 0)?;
        let (zero_program, zero_pool) = compile_frame_to_v2(&zero_scene, 0)?;
        assert_eq!(
            rastr_backend::execute_frame_v2(&zero_program, &zero_pool)?,
            rastr_backend::execute_frame_v2(&no_effect_program, &no_effect_pool)?,
            "amplitude 0 must render bit-identical to no effect"
        );

        // Strict parsing rejects unknown keys and bad values loudly.
        for (needle, replacement) in [
            ("octaves: 3", "octaves: 3\n    mystery: 1"),
            ("frequency: 2.5", "frequency: -2.5"),
            ("frequency: 2.5", "frequency: 0.0"),
            ("frequency: 2.5", "frequency: .nan"),
            ("octaves: 3", "octaves: 0"),
            ("octaves: 3", "octaves: -1"),
            ("octaves: 3", "octaves: 9"),
            ("seed: 20261227", "seed: -1"),
            ("persistence: 0.4", "persistence: 1.5"),
            ("amplitude_px: 8.0", "amplitude_px: -1.0"),
            ("speed: 0.5", "speed: .inf"),
        ] {
            let bad = yaml.replace(needle, replacement);
            assert_ne!(bad, yaml, "replacement must change YAML");
            assert!(
                compile_scene(&bad).is_err(),
                "invalid turbulent_displace YAML must be rejected: {replacement}"
            );
        }
        // Unknown effect name is rejected.
        assert!(compile_scene(&yaml.replace("turbulent_displace", "turbulent_unknown")).is_err());
        Ok(())
    }

    #[test]
    fn soft_sprite_alpha_profile_is_peak_centered_and_smooth() {
        let center = crate::composite::soft_sprite_alpha(0.0);
        assert!((center - 1.0).abs() < 1e-12);
        assert_eq!(crate::composite::soft_sprite_alpha(1.0), 0.0);
        let mid = crate::composite::soft_sprite_alpha(0.25);
        let rim = crate::composite::soft_sprite_alpha(0.81);
        assert!(center > mid && mid > rim && rim > 0.0);
    }
    const TEST_CAMERA_WGSL: &str = r#"
struct CameraUniforms {
    resolution: vec2<f32>,
    frame_index: u32,
    fps: f32,
    cam_pos: vec3<f32>,
    fov_deg: f32,
    near: f32,
    far: f32,
    params: array<vec4<f32>, 4>,
};
@group(0) @binding(0) var<uniform> uniforms: CameraUniforms;
@group(0) @binding(1) var t_color: texture_2d<f32>;
@group(0) @binding(2) var t_depth: texture_2d<f32>;
@group(0) @binding(3) var t_velocity: texture_2d<f32>;
@group(0) @binding(4) var s_input: sampler;
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = clamp(vec2<i32>(floor(pos.xy)), vec2<i32>(0), vec2<i32>(uniforms.resolution) - vec2<i32>(1));
    let c = textureLoad(t_color, px, 0);
    return vec4<f32>(c.rgb * uniforms.params[0].x, c.a);
}
"#;

    const TEST_SCENE3D_WGSL: &str = r#"
struct Scene3DUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    resolution: vec4<f32>,
    planes: vec4<f32>,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    seed: vec4<u32>,
    ambient: vec4<f32>,
    dir_dir: vec4<f32>,
    dir_color: vec4<f32>,
    basis_right: vec4<f32>,
    basis_up: vec4<f32>,
    basis_fwd: vec4<f32>,
    shadow_bounds: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    params: array<vec4<f32>, 4>,
};
@group(0) @binding(0) var<uniform> uniforms: Scene3DUniforms;
@group(0) @binding(1) var t_shadow: texture_depth_2d;
@group(0) @binding(2) var s_shadow: sampler_comparison;
@fragment
fn fs_main(
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) view_z: f32,
    @location(3) seed: f32,
) -> @location(0) vec4<f32> {
    return vec4<f32>(uniforms.params[0].rgb, length(uv) + world_pos.x * 0.0 + view_z * 0.0 + seed * 0.0);
}
"#;

    fn shader_scene_yaml(base_dir: &std::path::Path) -> String {
        format!(
            "canvas:\n  width: 64\n  height: 64\n  fps: 30/1\n  frames: 2\n  background: \"#0a0d14\"\ncamera3d:\n  pos: [0.0, 1.55, 5.2]\n  target: [0.0, 0.15, 0.0]\n  up: [0.0, 1.0, 0.0]\n  fov_deg: 40.0\n  near: 0.1\n  far: 100.0\n  tone_map: aces_filmic\nlights:\n  - type: directional\n    dir: [0.45, 1.0, 0.35]\n    color: \"#fff4e0\"\n    intensity: 2.6\n    cast_shadow: true\n    shadow_map_size: 128\n  - type: ambient\n    color: \"#8fa8d8\"\n    intensity: 0.28\npost_effects:\n  - type: custom_shader\n    stage: camera\n    path: shaders/camera.wgsl\n    params:\n      - [0.75, 0.0, 0.0, 0.0]\nelements:\n  - id: sphere\n    range: [0, 2]\n    pos: [0, 0]\n    dim: [64, 64]\n    shape:\n      type: model3d\n      path: \"{}\"\n      material:\n        base_color: \"#ffc76b\"\n        metallic: 1.0\n        roughness: 0.16\n    transform3d:\n      pos: [0.0, -0.2, 0.0]\n      scale: [0.8, 0.8, 0.8]\n  - id: particles\n    range: [0, 2]\n    pos: [0, 0]\n    dim: [64, 64]\n    shape:\n      type: custom_shader_3d\n      stage: scene_3d\n      path: shaders/particles.wgsl\n      instances: 24\n      seed: 20261227\n      bounds_min: [-1.5, -1.0, -1.0]\n      bounds_max: [1.5, 1.5, 1.5]\n      size_world: 0.1\n      speed: 0.25\n      depth_test: true\n      params:\n        - [1.0, 0.82, 0.55, 1.6]\n",
            base_dir.join("sphere.obj").display()
        )
    }

    #[test]
    fn custom_shader_emits_pool_shaders_camera_post_and_scene3d_draw()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = grading_temp_dir("custom-shader")?;
        std::fs::create_dir_all(dir.join("shaders"))?;
        std::fs::write(dir.join("shaders/camera.wgsl"), TEST_CAMERA_WGSL)?;
        std::fs::write(dir.join("shaders/particles.wgsl"), TEST_SCENE3D_WGSL)?;
        let sphere = std::fs::read_to_string("../../examples/assets/sphere.obj")?;
        std::fs::write(dir.join("sphere.obj"), sphere)?;
        let yaml = shader_scene_yaml(&dir);
        let scene = crate::compile_scene_with_base_dir(&yaml, &dir)?;
        let mut compiler = V2SceneCompiler::new(&scene)?;
        let program0 = compiler.compile_frame(0)?;
        let program1 = compiler.compile_frame(1)?;
        let pool = compiler.pool();
        assert_eq!(pool.shaders.len(), 2, "camera + scene_3d shaders interned");
        assert_eq!(pool.shaders[0].stage.token(), "camera");
        assert_eq!(pool.shaders[1].stage.token(), "scene_3d");
        let mut draw_custom = 0;
        let mut camera_post = 0;
        for op in &program0.ops {
            match op {
                OpV2::DrawCustom3D(draw) => {
                    draw_custom += 1;
                    assert_eq!(draw.shader, 1);
                    assert_eq!(draw.instances, 24);
                    assert!(draw.depth_test);
                }
                OpV2::PostOp(PostOpV2::CustomShader { shader_id, params }) => {
                    camera_post += 1;
                    assert_eq!(*shader_id, 0);
                    assert_eq!(params[0][0], 0.75);
                }
                _ => {}
            }
        }
        assert_eq!(draw_custom, 1, "scene_3d particle draw emitted once");
        assert_eq!(camera_post, 1, "camera custom shader post emitted once");
        // Camera shader runs after grading ops and before ToneMap.
        let tone_index = program0
            .ops
            .iter()
            .position(|op| matches!(op, OpV2::PostOp(PostOpV2::ToneMap { .. })))
            .ok_or("missing ToneMap")?;
        let custom_index = program0
            .ops
            .iter()
            .position(|op| matches!(op, OpV2::PostOp(PostOpV2::CustomShader { .. })))
            .ok_or("missing CustomShader")?;
        assert!(
            custom_index < tone_index,
            "camera shader must run before ToneMap"
        );
        // Frame index changes only the header, not the shader pool.
        assert_eq!(program1.header.frame_index, 1);
        // Round trip through RBC and RIR.
        let bytes = rastr_ir::v2::encode_rbc_v2(&program0)?;
        assert_eq!(rastr_ir::v2::decode_rbc_v2(&bytes)?, program0);
        let text = rastr_ir::v2::disasm_v2(&program0);
        assert!(text.contains("draw_custom3d 1 24 20261227 "), "{text}");
        assert!(text.contains("postop custom_shader 0 "), "{text}");
        assert_eq!(rastr_ir::v2::asm_v2(&text)?, program0);
        // Pool validates (naga shader contracts) and program references resolve.
        pool.validate()?;
        program0.validate_references(pool)?;
        // Plan output names both custom shader stages and math contract.
        let plan = crate::lower::post_effect_plan_lines(&scene.post_effects);
        assert!(plan.contains("custom_shader stage camera"), "{plan}");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn custom_shader_failures_are_loud_and_actionable() -> Result<(), Box<dyn std::error::Error>> {
        let dir = grading_temp_dir("custom-shader-fail")?;
        std::fs::create_dir_all(dir.join("shaders"))?;
        let sphere = std::fs::read_to_string("../../examples/assets/sphere.obj")?;
        std::fs::write(dir.join("sphere.obj"), sphere)?;
        let base_yaml = shader_scene_yaml(&dir);

        // 1. Syntax error in WGSL.
        std::fs::write(dir.join("shaders/camera.wgsl"), "fn broken( {")?;
        std::fs::write(dir.join("shaders/particles.wgsl"), TEST_SCENE3D_WGSL)?;
        let scene = crate::compile_scene_with_base_dir(&base_yaml, &dir)?;
        let mut compiler = V2SceneCompiler::new(&scene)?;
        let err = match compiler.compile_frame(0) {
            Ok(_) => return Err("WGSL syntax error must fail loudly".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            err.contains("invalid WGSL shader"),
            "unexpected error: {err}"
        );

        // 2. Missing fs_main entry point.
        let missing_entry = TEST_CAMERA_WGSL.replace("fn fs_main", "fn other_entry");
        std::fs::write(dir.join("shaders/camera.wgsl"), missing_entry)?;
        let mut compiler = V2SceneCompiler::new(&scene)?;
        let err = match compiler.compile_frame(0) {
            Ok(_) => return Err("missing fs_main must fail loudly".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            err.contains("missing required fragment entry point `fs_main`"),
            "unexpected error: {err}"
        );

        // 3. Wrong binding count.
        let wrong_bindings = r#"
@group(0) @binding(0) var<uniform> uniforms: vec4<f32>;
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return uniforms;
}
"#;
        std::fs::write(dir.join("shaders/camera.wgsl"), wrong_bindings)?;
        let mut compiler = V2SceneCompiler::new(&scene)?;
        let err = match compiler.compile_frame(0) {
            Ok(_) => return Err("wrong binding count must fail loudly".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            err.contains("wrong binding count"),
            "unexpected error: {err}"
        );

        // 4. Oversized shader source.
        let oversized =
            "//".to_string() + &"x".repeat(rastr_ir::shader::MAX_SHADER_SOURCE_BYTES + 16);
        std::fs::write(dir.join("shaders/camera.wgsl"), oversized)?;
        let mut compiler = V2SceneCompiler::new(&scene)?;
        let err = match compiler.compile_frame(0) {
            Ok(_) => return Err("oversized shader must fail loudly".into()),
            Err(error) => error.to_string(),
        };
        assert!(err.contains("exceeding the"), "unexpected error: {err}");

        // 5. stage: scene_3d declared in post_effects is rejected by validation.
        std::fs::write(dir.join("shaders/camera.wgsl"), TEST_CAMERA_WGSL)?;
        let wrong_stage = base_yaml.replace("stage: camera", "stage: scene_3d");
        let err = match crate::compile_scene_with_base_dir(&wrong_stage, &dir) {
            Ok(_) => return Err("scene_3d stage in post_effects must fail loudly".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            err.contains("not valid in post_effects") || err.contains("stage"),
            "unexpected error: {err}"
        );

        // 6. CPU-only execution of custom shader ops fails loudly with UnsupportedV2Op.
        let scene = crate::compile_scene_with_base_dir(&base_yaml, &dir)?;
        let mut compiler = V2SceneCompiler::new(&scene)?;
        let program = compiler.compile_frame(0)?;
        let err = match rastr_backend::execute_frame_v2(&program, compiler.pool()) {
            Ok(_) => return Err("CPU-only custom shader execution must fail loudly".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            err.contains("not supported by the CPU executor"),
            "unexpected error: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
    #[test]
    fn shipped_example_wgsl_shaders_validate_against_their_stage_contracts()
    -> Result<(), Box<dyn std::error::Error>> {
        for (path, stage) in [
            (
                "../../examples/shaders/crt_scanlines.wgsl",
                rastr_ir::shader::ShaderStageV2::Camera,
            ),
            (
                "../../examples/shaders/depth_fog.wgsl",
                rastr_ir::shader::ShaderStageV2::Camera,
            ),
            (
                "../../examples/shaders/bokeh_particles.wgsl",
                rastr_ir::shader::ShaderStageV2::Scene3D,
            ),
        ] {
            let source = std::fs::read_to_string(path)?;
            let shader = rastr_ir::shader::ShaderV2::new(0, stage, source)
                .map_err(|error| format!("{path}: {error}"))?;
            shader.validate()?;
        }
        Ok(())
    }
}
