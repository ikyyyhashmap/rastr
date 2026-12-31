//! IR v0.2 emitter: compiles a [`NormalizedScene`] into undrawn draw
//! instructions ([`ProgramV2`]) and a shared content-addressed
//! [`ResourcePoolV2`].
//!
//! This is the vertical slice connecting `rastr-compiler` to the dumb
//! `rastr-backend` v0.2 executors (CPU golden [`rastr_backend::execute_frame_v2`]
//! and optional safe-`wgpu` [`rastr_backend::execute_frame_v2_gpu`]).
//!
//! Unsupported vertical-slice features fail loudly with an explicit
//! [`CompileError`] rather than silently dropping effects or geometry.

use std::collections::BTreeMap;

use rastr_ir::v2::{
    BlendMode as BlendModeV2, CameraV2, ColorSpace, DrawQuad3DV2, MaskMode as MaskModeV2, OpV2,
    PixelFormat, ProgramV2, ResourcePoolV2, TextureV2,
};
use rastr_ir::{FrameHeader, Rgb};
use sha2::{Digest, Sha256};

use crate::assets::{CompileAssets, render_image, render_svg_path};
use crate::composite::{RgbaBuffer, ShapeSpec};
use crate::effects::BlendMode;
use crate::eval::evaluate_scene_hierarchy;
use crate::expand::expand;
use crate::layers3d::resolve_world_matrices;
use crate::math::sin_cos_deg;
use crate::scene3d::{sample_scalar, sample_vec3};
use crate::spec::{CompileError, NormalizedScene};

/// Emits one frame of `scene` as an undrawn [`ProgramV2`] paired with a
/// deduplicated [`ResourcePoolV2`].
pub fn compile_frame_to_v2(
    scene: &NormalizedScene,
    frame: u64,
) -> Result<(ProgramV2, ResourcePoolV2), CompileError> {
    if frame >= scene.frames {
        return Err(CompileError::InvalidGeometry {
            id: "<frame>".to_string(),
            message: format!(
                "frame index {frame} is out of range for scene with {} frames",
                scene.frames
            ),
        });
    }
    let mut pool = ResourcePoolV2::new();
    let mut tex_by_hash: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut assets = CompileAssets::new(std::path::PathBuf::from("."));
    let program = emit_frame(scene, frame, &mut assets, &mut pool, &mut tex_by_hash)?;
    program.validate_with_pool(&pool)?;
    Ok((program, pool))
}

/// Emits every frame of `scene` as undrawn [`ProgramV2`] programs sharing one
/// content-addressed [`ResourcePoolV2`] (identical textures are stored once).
pub fn compile_scene_to_v2(
    scene: &NormalizedScene,
) -> Result<(Vec<ProgramV2>, ResourcePoolV2), CompileError> {
    let mut pool = ResourcePoolV2::new();
    let mut tex_by_hash: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut assets = CompileAssets::new(std::path::PathBuf::from("."));
    let mut programs = Vec::with_capacity(usize::try_from(scene.frames).unwrap_or(0));
    for frame in 0..scene.frames {
        let program = emit_frame(scene, frame, &mut assets, &mut pool, &mut tex_by_hash)?;
        program.validate_with_pool(&pool)?;
        programs.push(program);
    }
    Ok((programs, pool))
}

fn emit_frame(
    scene: &NormalizedScene,
    frame: u64,
    assets: &mut CompileAssets,
    pool: &mut ResourcePoolV2,
    tex_by_hash: &mut BTreeMap<[u8; 32], u32>,
) -> Result<ProgramV2, CompileError> {
    let header = FrameHeader {
        width: scene.width,
        height: scene.height,
        frame_index: frame,
        rate: scene.fps,
    };
    let mut ops = Vec::new();
    ops.push(OpV2::Clear {
        rgb: scene.background.0,
    });

    let camera = resolve_camera_v2(scene, frame as f64)?;
    ops.push(OpV2::SetCamera(camera));

    let expanded = expand(scene)?;
    let resolved = evaluate_scene_hierarchy(&expanded, frame as f64)?;
    let simulated: Vec<crate::eval::SimulatedElement> = resolved
        .iter()
        .cloned()
        .map(|element| crate::eval::SimulatedElement {
            element,
            particles: None,
        })
        .collect();
    let worlds = resolve_world_matrices(scene, &expanded, &simulated, frame as f64)?;

    for (meta, elem) in expanded.iter().zip(resolved.iter()) {
        if !elem.active || meta.matte_only || elem.local.opacity <= 0.0 {
            continue;
        }
        if !meta.effects.is_empty() {
            return Err(CompileError::InvalidGeometry {
                id: elem.id.clone(),
                message: "IR v0.2 emitter does not yet support per-element effects".to_string(),
            });
        }
        if meta.mask.is_some() {
            return Err(CompileError::InvalidGeometry {
                id: elem.id.clone(),
                message: "IR v0.2 emitter does not yet support masks".to_string(),
            });
        }
        let dim = elem.dim;
        if dim[0] <= 0.0 || dim[1] <= 0.0 {
            continue;
        }
        let blend = map_blend(&elem.id, meta.blend)?;
        let Some(world) = worlds.get(&elem.id) else {
            continue;
        };
        let corners = [
            world.transform_point([0.0, 0.0, 0.0]),
            world.transform_point([dim[0], 0.0, 0.0]),
            world.transform_point([dim[0], dim[1], 0.0]),
            world.transform_point([0.0, dim[1], 0.0]),
        ];
        let opacity = (elem.local.opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
        let (texture, tint) = match &meta.shape {
            ShapeSpec::Rect { corner_radius } if *corner_radius <= 0.0 => {
                (None, rgba_from_rgb(elem.rgb, 255))
            }
            ShapeSpec::Image { path, fit } => {
                let decoded = render_image(assets, &elem.id, path, *fit, dim)?;
                let id = intern_rgba_buffer(pool, tex_by_hash, &decoded)?;
                (Some(id), [255, 255, 255, 255])
            }
            ShapeSpec::SvgPath { data, fill, stroke } => {
                let rendered = render_svg_path(&elem.id, data, *fill, *stroke, dim)?;
                let id = intern_rgba_buffer(pool, tex_by_hash, &rendered)?;
                (Some(id), [255, 255, 255, 255])
            }
            other => {
                return Err(CompileError::InvalidGeometry {
                    id: elem.id.clone(),
                    message: format!(
                        "IR v0.2 vertical slice does not yet support shape `{other:?}`"
                    ),
                });
            }
        };
        ops.push(OpV2::DrawQuad3D(DrawQuad3DV2 {
            corners,
            texture,
            tint,
            opacity,
            blend,
            mask: None,
            mask_mode: MaskModeV2::Alpha,
        }));
    }

    Ok(ProgramV2 { header, ops })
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

fn map_blend(id: &str, mode: BlendMode) -> Result<BlendModeV2, CompileError> {
    match mode {
        BlendMode::Normal => Ok(BlendModeV2::SrcOver),
        BlendMode::Multiply => Ok(BlendModeV2::Multiply),
        BlendMode::Screen => Ok(BlendModeV2::Screen),
        BlendMode::Overlay => Ok(BlendModeV2::Overlay),
        other => Err(CompileError::InvalidGeometry {
            id: id.to_string(),
            message: format!("IR v0.2 vertical slice does not yet support blend mode `{other:?}`"),
        }),
    }
}

fn rgba_from_rgb(color: Rgb, alpha: u8) -> [u8; 4] {
    [color.0[0], color.0[1], color.0[2], alpha]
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
        // Content-addressed dedup: identical SVG texture is stored only once across both frames.
        assert_eq!(pool.textures.len(), 1);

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
    fn rejects_unsupported_effects_loudly() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = r##"
canvas: {width: 32, height: 32, fps: 30/1, frames: 1, background: "#000000"}
elements:
  - id: blurred
    range: [0, 1]
    pos: [0, 0]
    dim: [16, 16]
    fill: "#ffffff"
    effects:
      - type: gaussian_blur
        radius: 2.0
"##;
        let scene = compile_scene(yaml)?;
        assert!(compile_frame_to_v2(&scene, 0).is_err());
        Ok(())
    }
}
