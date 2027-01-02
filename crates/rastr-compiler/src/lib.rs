//! YAML frontend compiler for `rastr` Layer 0 frame programs.
//!
//! Pipeline (each pass is pure, safe, and deterministic):
//! 1. [`spec`]: strict YAML parsing and semantic validation into a
//!    [`NormalizedScene`].
//! 2. [`keyframes`] / [`transform`]: keyframe tracks, easing curves, 2D affine
//!    transforms, and parent hierarchy resolution.
//! 3. [`expand`]: procedural `repeat` expansion into flat concrete elements.
//! 4. [`eval`]: integer-frame evaluation of position/dimension easing.
//! 5. [`lower`]: deterministic rounding, canvas clipping, and lowering into
//!    validated [`rastr_ir::FrameProgram`] values.
//!
//! This crate must remain pure, safe, and deterministic: no FFI, no hidden
//! mutable state.
//!
//! Stable API surface and versioning notes are documented in
//! `docs/library-api.md`. In short: pipeline entry points
//! (`compile_scene*`, `compile_yaml*`, `expand`, `plan_summary`) keep their
//! existing behavior; new features are additive. YAML schema is published by
//! `rastr schema --kind scene`; plan line grammar by
//! `rastr schema --kind plan`.

#![warn(missing_docs)]

#[allow(dead_code)]
pub(crate) mod math;

pub mod assets;
pub mod camera_optics;
pub mod composite;
pub mod effects;
pub mod emit_v2;
pub mod eval;
pub mod expand;
pub mod expr;
pub mod gltf;
pub mod keyframes;
pub mod layers3d;
pub mod lower;
pub mod path_morph;
pub mod precomp;
pub mod project;
pub mod scene3d;
pub mod sim;
pub mod skeletal;
pub mod spec;
pub mod text;
pub mod text3d;
pub mod transform;

pub use assets::{
    CompileAssets, DecodedImage, SvgSubpath, fit_transform, load_image, load_video_frame,
    parse_svg_path, preload_scene_assets, probe_video_frame_count, render_decoded_image,
    render_image, render_svg_path, video_source_frame,
};
pub use camera_optics::{
    ADAPTIVE_SHUTTER_STATIC_PX, ADAPTIVE_SHUTTER_STEP_PX, BloomSpec, FocusMode, HdrBuffer,
    LensSpec, NormalizedBloom, NormalizedLens, NormalizedShutter, ShutterMode, ShutterSpec,
    ToneMap, aces_filmic_channel, adaptive_shutter_sample_count, agx_rgb, apply_bloom_hdr,
    apply_dof_hdr, autofocus_center_depth, coc_mm_to_pixels, display_rgba_to_hdr,
    exposure_multiplier, finalize_hdr_to_srgb, linear_rgb_to_srgb, linear_to_srgb,
    reinhard_channel, shutter_sample_times, srgb_rgb_to_linear, srgb_to_linear, thin_lens_coc_mm,
    thin_lens_coc_px, tone_map_channel, tone_map_rgb,
};
pub use composite::{
    Canvas, FitMode, LayerBuffer, MaskMode, MaskSampler, MaskSpec, RgbaBuffer, SamplingMode,
    ShapeSpec, SvgStroke, TextAlign, layer_bounds,
};
pub use effects::{BlendMode, EffectSpec};
pub use eval::{
    EvaluatedRect, ResolvedElement, SimulatedElement, evaluate_frame, evaluate_scene_hierarchy,
    evaluate_scene_simulated, normalized_progress,
};
pub use expand::{ExpandedElement, expand};
pub use keyframes::{Curve, Keyframe, Lerp, Track};
pub use lower::{
    compile_scene, compile_scene_at_times, compile_scene_frame, compile_scene_frames,
    compile_scene_streaming, compile_scene_to_frames, compile_scene_to_rbc,
    compile_scene_to_rbc_with_jobs, compile_scene_with_base_dir, compile_yaml, compile_yaml_to_rbc,
    compile_yaml_with_base_dir, lower_frame, plan_summary, post_effect_plan_lines,
    shutter_adaptive_sample_count,
};
pub use precomp::flatten_compositions;
pub use project::{
    BuildReport, DEFAULT_GROUP_CACHE_DIR, GroupBuildStatus, GroupCacheKey, LinkedProject,
    ProjectBuild, ProjectError, build_project, compute_group_cache_key,
};
pub use scene3d::{
    AnimVec3, Camera3dSpec, FogSpec, LightSpec, Mat4, Material3d, NormalizedCamera3d,
    NormalizedFog, NormalizedLight, NormalizedTransform3d, ObjMesh, ObjTriangle, Shading,
    Transform3dSpec, Vec3, parse_obj, render_model3d,
};
pub use sim::{
    BakedElementState, BakedParticle, BakedSimulation, ParticleEmitterSpec, SimulationSpec,
    SplitMix64, bake_simulations,
};
pub use spec::{
    AnimScalar, AnimVec2, CanvasSpec, CompileError, Ease, ElementSpec, NormalizedElement,
    NormalizedScene, PhysicsSpec, RepeatSpec, SceneSpec,
};
pub use text3d::{Text3dMesh, Text3dSpec};
pub use transform::{
    Affine2D, SceneNode, Transform2D, resolve_world_matrices, validate_parent_graph,
};
