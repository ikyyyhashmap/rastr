//! Pure safe Rust CPU executor for IR v0.2 frame programs.
//!
//! The executor is dumb and stateless across frames: it receives one
//! self-contained [`ProgramV2`] plus its [`ResourcePoolV2`], validates both, and
//! applies undrawn instructions in order to a freshly allocated RGBA8
//! framebuffer with a `f64` depth buffer.
//!
//! Supported instructions:
//! - `Clear`, `FillSpan`, `BlitRect`, `BlitPixels`
//! - `SetCamera` (true pinhole `focal = cos_half / sin_half`)
//! - `DrawQuad3D` (perspective-correct solid/textured quad, optional Z-buffer
//!   participation, Porter-Duff and separable blend modes, mask sampling)
//! - `PostOp` display effects and linear-HDR physical camera operations
//! - `BeginShutter` / `EndShutterSample` temporal accumulation

use crate::BackendError;
use crate::aov::{AovBuffersV2, AovPassV2};
use crate::pbr::{self, SHADOW_BIAS, SHADOW_NORMAL_OFFSET, ShadowFrame};
use rastr_ir::color::WorkingSpace;
use rastr_ir::post::{
    HdrBuffer, apply_bloom_hdr, apply_color_grade_hdr, apply_curves_hdr, apply_display_post_op,
    apply_dof_hdr, apply_exposure, apply_hdr_bloom_hdr, apply_hue_curves_hdr,
    apply_lens_distortion_hdr, apply_lut3d_hdr_with_interpolation, apply_velocity_motion_blur_hdr,
    display_rgba_to_hdr, linear_to_srgb, srgb_rgb_to_linear, srgb_to_linear, tonemap_hdr_to_srgb,
};
use rastr_ir::v2::{
    BlendMode, CameraV2, DrawMesh3DInstancedV2, DrawMesh3DV2, DrawQuad3DV2, LightingV2,
    MAX_TARGET_DEPTH, MaskMode, MatteMode, MeshInstanceV2, MeshV2, OpV2, PixelFormat, PostOpV2,
    ProgramV2, ResourcePoolV2, TextureV2,
};
use rastr_ir::{FrameHeader, IrError};
use std::collections::BTreeMap;
use std::collections::BTreeSet;

const QUAD_UVS: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

/// Executes a validated v0.2 frame program into a packed RGBA8 framebuffer.
///
/// The returned buffer is `width * height * 4` bytes in row-major order
/// (`R, G, B, A` per pixel). All pixels start transparent black
/// `[0, 0, 0, 0]`; depth starts at `+infinity`.
pub fn execute_frame_v2(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
) -> Result<Vec<u8>, BackendError> {
    program.validate_with_pool(pool)?;
    execute_frame_v2_inner(program, pool)
}

/// Executes a v0.2 program whose pool has already been content-validated once.
///
/// Performs structural validation plus texture/mask reference checks without
/// re-hashing the entire shared resource pool on every frame.
pub fn execute_frame_v2_with_validated_pool(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
) -> Result<Vec<u8>, BackendError> {
    program.validate_references(pool)?;
    execute_frame_v2_inner(program, pool)
}

/// Executes a validated v0.2 frame program and renders the requested AOV
/// breakdown passes from a deterministic linear pass over the same geometry.
///
/// The beauty framebuffer is bit-identical to [`execute_frame_v2`] (`MAE == 0`
/// impact); AOV data is collected in a separate deterministic pass.
pub fn execute_frame_v2_aov(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
    passes: &[AovPassV2],
) -> Result<(Vec<u8>, AovBuffersV2), BackendError> {
    program.validate_with_pool(pool)?;
    let beauty = execute_frame_v2_inner(program, pool)?;
    let aov = render_aov_cpu(program, pool, passes)?;
    Ok((beauty, aov))
}

/// Executes a v0.2 program whose pool has already been content-validated once
/// and renders the requested AOV breakdown passes.
pub fn execute_frame_v2_with_validated_pool_aov(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
    passes: &[AovPassV2],
) -> Result<(Vec<u8>, AovBuffersV2), BackendError> {
    program.validate_references(pool)?;
    let beauty = execute_frame_v2_inner(program, pool)?;
    let aov = render_aov_cpu(program, pool, passes)?;
    Ok((beauty, aov))
}

fn execute_frame_v2_inner(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
) -> Result<Vec<u8>, BackendError> {
    let header = &program.header;
    let width = usize::try_from(header.width).map_err(|_| BackendError::FramebufferOverflow {
        width: header.width,
        height: header.height,
    })?;
    let height = usize::try_from(header.height).map_err(|_| BackendError::FramebufferOverflow {
        width: header.width,
        height: header.height,
    })?;
    let pixels = header.pixel_count()?;
    let total_bytes = pixels
        .checked_mul(4)
        .ok_or(BackendError::FramebufferOverflow {
            width: header.width,
            height: header.height,
        })?;

    let mut canvas = Canvas::new(width, height, total_bytes, pixels);
    let mut suspended: Vec<Canvas> = Vec::new();
    let mut retained: Vec<Option<Canvas>> = (0..=MAX_TARGET_DEPTH).map(|_| None).collect();
    let mut max_created_target: usize = 0;
    let mut camera: Option<CameraFrame> = None;
    let mut accum: Option<Accum> = None;
    let mut texture_opaque: BTreeMap<u32, bool> = BTreeMap::new();
    let mut pending_velocity: Option<[[f64; 2]; 4]> = None;
    let mut lighting: Option<LightingV2> = None;
    let mut shadow_frame: Option<ShadowFrame> = None;
    let mut working_space = WorkingSpace::LinearRec709;

    for (op_index, op) in program.ops.iter().enumerate() {
        match op {
            OpV2::Clear { rgb } => {
                for pixel in canvas.framebuffer.chunks_exact_mut(4) {
                    pixel.copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
                canvas.clear_linear_hdr();
                canvas.velocity.fill([0.0; 2]);
            }
            OpV2::FillSpan { offset, count, rgb } => {
                let start = offset
                    .checked_mul(4)
                    .ok_or(BackendError::FramebufferTooShort {
                        op_index,
                        op: "fill_span",
                    })?;
                let len = count
                    .checked_mul(4)
                    .ok_or(BackendError::FramebufferTooShort {
                        op_index,
                        op: "fill_span",
                    })?;
                let end = start
                    .checked_add(len)
                    .ok_or(BackendError::FramebufferTooShort {
                        op_index,
                        op: "fill_span",
                    })?;
                let slice = canvas.framebuffer.get_mut(start..end).ok_or(
                    BackendError::FramebufferTooShort {
                        op_index,
                        op: "fill_span",
                    },
                )?;
                for pixel in slice.chunks_exact_mut(4) {
                    pixel.copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
                canvas.clear_linear_hdr_span(*offset, *count);
            }
            OpV2::BlitRect { x, y, w, h, rgb } => {
                let rect_x = *x as usize;
                let rect_y = *y as usize;
                let rect_w = *w as usize;
                let rect_h = *h as usize;
                for row in 0..rect_h {
                    let row_start_pixel = (rect_y + row) * canvas.width + rect_x;
                    let start_byte = row_start_pixel * 4;
                    let row_byte_len = rect_w * 4;
                    let end_byte = start_byte + row_byte_len;
                    let slice = canvas.framebuffer.get_mut(start_byte..end_byte).ok_or(
                        BackendError::FramebufferTooShort {
                            op_index,
                            op: "blit_rect",
                        },
                    )?;
                    for pixel in slice.chunks_exact_mut(4) {
                        pixel.copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                    }
                    canvas.clear_linear_hdr_span(row_start_pixel, rect_w);
                }
            }
            OpV2::BlitPixels {
                offset,
                stride,
                w,
                h,
                pixels,
            } => {
                let block_w = *w as usize;
                let block_h = *h as usize;
                for row in 0..block_h {
                    for col in 0..block_w {
                        let src_index = (row * block_w + col) * 3;
                        let src = pixels.get(src_index..src_index + 3).ok_or(
                            BackendError::FramebufferTooShort {
                                op_index,
                                op: "blit_pixels source",
                            },
                        )?;
                        let dst_pixel = offset + row * stride + col;
                        let dst_index = dst_pixel * 4;
                        let dst = canvas.framebuffer.get_mut(dst_index..dst_index + 4).ok_or(
                            BackendError::FramebufferTooShort {
                                op_index,
                                op: "blit_pixels destination",
                            },
                        )?;
                        dst.copy_from_slice(&[src[0], src[1], src[2], 255]);
                        canvas.clear_linear_hdr_pixel(dst_pixel);
                    }
                }
            }
            OpV2::SetCamera(cam) => {
                camera = Some(CameraFrame::from_camera(cam, width, height)?);
            }
            OpV2::SetVelocity { corners } => {
                pending_velocity = Some(*corners);
            }
            OpV2::DrawQuad3D(quad) => {
                let Some(active_camera) = camera.as_ref() else {
                    return Err(BackendError::MissingCamera { op_index });
                };
                let texture = resolve_texture(op_index, pool, quad.texture)?;
                let mask = resolve_texture(op_index, pool, quad.mask)?;
                let texture_is_opaque = match texture {
                    Some(tex) => *texture_opaque
                        .entry(tex.id)
                        .or_insert_with(|| tex.pixels.chunks_exact(4).all(|pixel| pixel[3] == 255)),
                    None => true,
                };
                let opaque = quad.depth_test
                    && quad.opacity == 255
                    && quad.tint[3] == 255
                    && quad.blend == BlendMode::SrcOver
                    && quad.mask.is_none()
                    && texture_is_opaque;
                let velocity = pending_velocity.take();
                draw_quad(
                    op_index,
                    active_camera,
                    quad,
                    texture,
                    mask,
                    opaque,
                    op_index,
                    velocity,
                    &mut canvas,
                )?;
            }
            OpV2::SetLighting(next) => {
                shadow_frame = pbr::build_shadow_map(program, pool, next)?;
                lighting = Some(next.clone());
            }
            OpV2::DrawMesh3D(draw) => {
                let Some(active_camera) = camera.as_ref() else {
                    return Err(BackendError::MissingCamera { op_index });
                };
                let Some(active_lighting) = lighting.as_ref() else {
                    return Err(BackendError::V2State {
                        op_index,
                        message: "draw_mesh3d requires a preceding set_lighting instruction"
                            .to_string(),
                    });
                };
                let mesh = pool.mesh(draw.mesh).ok_or_else(|| BackendError::V2State {
                    op_index,
                    message: format!("draw_mesh3d references missing mesh slot {}", draw.mesh),
                })?;
                if mesh.indices.is_empty() || mesh.indices.len() % 3 != 0 {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!(
                            "mesh {} indices length {} must be a non-empty multiple of 3",
                            mesh.id,
                            mesh.indices.len()
                        ),
                    });
                }
                if !mesh.normals.is_empty() && mesh.normals.len() != mesh.vertices.len() {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!("mesh {} normal count must match vertex count", mesh.id),
                    });
                }
                draw_mesh(
                    op_index,
                    active_camera,
                    draw,
                    mesh,
                    active_lighting,
                    shadow_frame.as_ref(),
                    accum.is_some(),
                    f64::from(draw.opacity) / 255.0,
                    pool,
                    &mut canvas,
                )?;
            }
            OpV2::DrawMesh3DInstanced(draw) => {
                let Some(active_camera) = camera.as_ref() else {
                    return Err(BackendError::MissingCamera { op_index });
                };
                let Some(active_lighting) = lighting.as_ref() else {
                    return Err(BackendError::V2State {
                        op_index,
                        message:
                            "draw_mesh3d_instanced requires a preceding set_lighting instruction"
                                .to_string(),
                    });
                };
                let mesh = pool.mesh(draw.mesh).ok_or_else(|| BackendError::V2State {
                    op_index,
                    message: format!(
                        "draw_mesh3d_instanced references missing mesh slot {}",
                        draw.mesh
                    ),
                })?;
                if mesh.indices.is_empty() || mesh.indices.len() % 3 != 0 {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!(
                            "mesh {} indices length {} must be a non-empty multiple of 3",
                            mesh.id,
                            mesh.indices.len()
                        ),
                    });
                }
                if !mesh.normals.is_empty() && mesh.normals.len() != mesh.vertices.len() {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!("mesh {} normal count must match vertex count", mesh.id),
                    });
                }
                let buffer =
                    pool.instance_buffer(draw.instances)
                        .ok_or_else(|| BackendError::V2State {
                            op_index,
                            message: format!(
                                "draw_mesh3d_instanced references missing instance buffer slot {}",
                                draw.instances
                            ),
                        })?;
                draw_mesh_instanced(
                    op_index,
                    active_camera,
                    draw,
                    buffer.instances.as_slice(),
                    mesh,
                    active_lighting,
                    shadow_frame.as_ref(),
                    accum.is_some(),
                    pool,
                    &mut canvas,
                )?;
            }
            OpV2::DrawCustom3D(_) => {
                return Err(BackendError::UnsupportedV2Op {
                    op_index,
                    op: "draw_custom3d (scene_3d custom WGSL shader, requires --features gpu)",
                });
            }
            OpV2::DrawPath(draw) => {
                let path = pool.path(draw.path).ok_or(BackendError::UnknownPath {
                    op_index,
                    path_id: draw.path,
                })?;
                crate::path::composite_draw_path(
                    &mut canvas.framebuffer,
                    canvas.width,
                    canvas.height,
                    path,
                    draw,
                )
                .map_err(|message| BackendError::V2State { op_index, message })?;
                canvas.clear_linear_hdr();
            }
            OpV2::SetWorkingSpace { space } => {
                let Some(state) = accum.as_mut() else {
                    return Err(BackendError::V2State {
                        op_index,
                        message: "working_space requires an active shutter accumulation"
                            .to_string(),
                    });
                };
                if working_space != *space {
                    rastr_ir::color::convert_buffer_hdr(&mut state.hdr, working_space, *space);
                    working_space = *space;
                }
            }
            OpV2::PostOp(post) => match post {
                PostOpV2::VelocityMotionBlur {
                    shutter_angle_deg,
                    phase_deg,
                } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "velocity_motion_blur requires an active shutter accumulation"
                                .to_string(),
                        });
                    };
                    if state.count == 0 {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "velocity_motion_blur requires at least one shutter sample"
                                .to_string(),
                        });
                    }
                    apply_velocity_motion_blur_hdr(
                        &mut state.hdr,
                        &state.velocity,
                        *shutter_angle_deg,
                        *phase_deg,
                    )
                    .map_err(|message| BackendError::V2State { op_index, message })?;
                }
                PostOpV2::Dof {
                    focal_length_mm,
                    sensor_width_mm,
                    f_stop,
                    max_coc_px,
                    focus_distance,
                } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "dof requires an active shutter accumulation".to_string(),
                        });
                    };
                    if state.count == 0 {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "dof requires at least one shutter sample".to_string(),
                        });
                    }
                    apply_dof_hdr(
                        &mut state.hdr,
                        *focal_length_mm,
                        *sensor_width_mm,
                        *f_stop,
                        *max_coc_px,
                        *focus_distance,
                    )
                    .map_err(|message| BackendError::V2State { op_index, message })?;
                }
                PostOpV2::Bloom {
                    threshold,
                    soft_knee,
                    intensity,
                    octaves,
                } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "bloom requires an active shutter accumulation".to_string(),
                        });
                    };
                    if state.count == 0 {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "bloom requires at least one shutter sample".to_string(),
                        });
                    }
                    apply_bloom_hdr(&mut state.hdr, *threshold, *soft_knee, *intensity, *octaves);
                }
                PostOpV2::HdrBloom {
                    threshold,
                    intensity,
                    radius,
                } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "hdr_bloom requires an active shutter accumulation"
                                .to_string(),
                        });
                    };
                    if state.count == 0 {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "hdr_bloom requires at least one shutter sample".to_string(),
                        });
                    }
                    apply_hdr_bloom_hdr(&mut state.hdr, *threshold, *intensity, *radius);
                }
                PostOpV2::LensDistortion {
                    k1,
                    k2,
                    cos4_vignette,
                    fov_deg,
                } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "lens_distortion requires an active shutter accumulation"
                                .to_string(),
                        });
                    };
                    if state.count == 0 {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "lens_distortion requires at least one shutter sample"
                                .to_string(),
                        });
                    }
                    apply_lens_distortion_hdr(&mut state.hdr, *k1, *k2, *cos4_vignette, *fov_deg)
                        .map_err(|message| BackendError::V2State { op_index, message })?;
                }
                PostOpV2::Exposure { ev } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "exposure requires an active shutter accumulation".to_string(),
                        });
                    };
                    apply_exposure(&mut state.hdr, *ev);
                }
                PostOpV2::ColorGrade {
                    lift,
                    gamma,
                    gain,
                    offset,
                } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "color_grade requires an active shutter accumulation"
                                .to_string(),
                        });
                    };
                    apply_color_grade_hdr(&mut state.hdr, *lift, *gamma, *gain, *offset);
                }
                PostOpV2::HueCurves { lut_id } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "hue_curves requires an active shutter accumulation"
                                .to_string(),
                        });
                    };
                    let curve =
                        pool.hue_curve_lut(*lut_id)
                            .ok_or_else(|| BackendError::V2State {
                                op_index,
                                message: format!(
                                    "hue_curves references missing curve lut pool slot {lut_id}"
                                ),
                            })?;
                    apply_hue_curves_hdr(&mut state.hdr, curve)
                        .map_err(|message| BackendError::V2State { op_index, message })?;
                }
                PostOpV2::Lut3D {
                    lut_id,
                    strength,
                    interpolation,
                } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "lut3d requires an active shutter accumulation".to_string(),
                        });
                    };
                    let lut = pool.lut3d(*lut_id).ok_or_else(|| BackendError::V2State {
                        op_index,
                        message: format!("lut3d references missing lut pool slot {lut_id}"),
                    })?;
                    apply_lut3d_hdr_with_interpolation(
                        &mut state.hdr,
                        lut,
                        *strength,
                        *interpolation,
                    )
                    .map_err(|message| BackendError::V2State { op_index, message })?;
                }
                PostOpV2::Curves { lut_id, luma } => {
                    let Some(state) = accum.as_mut() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "curves requires an active shutter accumulation".to_string(),
                        });
                    };
                    let curve = pool
                        .curve_lut(*lut_id)
                        .ok_or_else(|| BackendError::V2State {
                            op_index,
                            message: format!(
                                "curves references missing curve lut pool slot {lut_id}"
                            ),
                        })?;
                    apply_curves_hdr(&mut state.hdr, curve, *luma)
                        .map_err(|message| BackendError::V2State { op_index, message })?;
                }
                PostOpV2::CustomShader { .. } => {
                    return Err(BackendError::UnsupportedV2Op {
                        op_index,
                        op: "custom_shader (camera stage custom WGSL shader, requires --features gpu)",
                    });
                }
                PostOpV2::ToneMap { mode } => {
                    let Some(state) = accum.take() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "tone_map requires an active shutter accumulation".to_string(),
                        });
                    };
                    if state.count < state.samples {
                        return Err(BackendError::V2State {
                            op_index,
                            message: format!(
                                "tone_map received {} of {} shutter samples",
                                state.count, state.samples
                            ),
                        });
                    }
                    let srgb = tonemap_hdr_to_srgb(&state.hdr, *mode);
                    for (dst, pixel) in canvas.framebuffer.chunks_exact_mut(4).zip(srgb.iter()) {
                        dst.copy_from_slice(&[
                            to_u8(pixel[0]),
                            to_u8(pixel[1]),
                            to_u8(pixel[2]),
                            255,
                        ]);
                    }
                    canvas.clear_linear_hdr();
                    canvas.reset_depth();
                }
                _ => {
                    if accum.is_some() && suspended.is_empty() {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "display post op on the root canvas cannot run inside shutter accumulation"
                                .to_string(),
                        });
                    }
                    let mut rgba = canvas_to_premultiplied(&canvas);
                    apply_display_post_op(
                        &mut rgba,
                        width,
                        height,
                        post,
                        program.header.frame_index,
                        program.header.rate,
                    )
                    .map_err(|message| BackendError::V2State { op_index, message })?;
                    write_premultiplied_to_canvas(&mut canvas, &rgba);
                    canvas.clear_linear_hdr();
                }
            },
            OpV2::BeginShutter {
                samples,
                background,
            } => {
                if accum.is_some() {
                    return Err(BackendError::V2State {
                        op_index,
                        message: "nested begin_shutter is not allowed".to_string(),
                    });
                }
                canvas.clear_transparent();
                accum = Some(Accum {
                    samples: *samples,
                    count: 0,
                    background_srgb: [
                        f64::from(background[0]) / 255.0,
                        f64::from(background[1]) / 255.0,
                        f64::from(background[2]) / 255.0,
                    ],
                    hdr: HdrBuffer::new(width, height),
                    depth_sum: vec![0.0; pixels],
                    depth_weight: vec![0.0; pixels],
                    velocity: vec![[0.0; 2]; pixels],
                });
            }
            OpV2::EndShutterSample => {
                let Some(state) = accum.as_mut() else {
                    return Err(BackendError::V2State {
                        op_index,
                        message: "end_shutter_sample without begin_shutter".to_string(),
                    });
                };
                if state.count >= state.samples {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!(
                            "end_shutter_sample exceeds configured {} samples",
                            state.samples
                        ),
                    });
                }
                let premul = canvas_to_premultiplied(&canvas);
                let mut sample = display_rgba_to_hdr(
                    width,
                    height,
                    &premul,
                    &canvas.depth_out,
                    state.background_srgb,
                );
                if let Some(linear) = &canvas.linear_hdr {
                    let background = srgb_rgb_to_linear(state.background_srgb);
                    for (index, lin) in linear.iter().enumerate() {
                        let coverage = lin[3].clamp(0.0, 1.0);
                        if coverage > 0.0 {
                            let inv = 1.0 - coverage;
                            sample.rgba[index] = [
                                lin[0] + background[0] * inv,
                                lin[1] + background[1] * inv,
                                lin[2] + background[2] * inv,
                                1.0,
                            ];
                        }
                    }
                }
                let weight = 1.0 / f64::from(state.samples);
                for (index, src) in sample.rgba.iter().enumerate() {
                    for channel in 0..4 {
                        state.hdr.rgba[index][channel] += src[channel] * weight;
                    }
                    let depth = canvas.depth_out[index];
                    if depth.is_finite() {
                        state.depth_sum[index] += depth * weight;
                        state.depth_weight[index] += weight;
                    }
                    state.hdr.depth[index] = if state.depth_weight[index] > 0.0 {
                        state.depth_sum[index] / state.depth_weight[index]
                    } else {
                        f64::INFINITY
                    };
                    state.velocity[index][0] += canvas.velocity[index][0] * weight;
                    state.velocity[index][1] += canvas.velocity[index][1] * weight;
                }
                state.count += 1;
                canvas.clear_transparent();
            }
            OpV2::CompositeTarget {
                source,
                blend,
                opacity,
                matte,
            } => {
                let active_id = suspended.len();
                let source_id = *source as usize;
                if source_id == 0 || source_id > MAX_TARGET_DEPTH {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!("composite_target references unknown target id {source}"),
                    });
                }
                if source_id <= active_id {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!(
                            "composite_target source {source} is an active target on the stack"
                        ),
                    });
                }
                if source_id > max_created_target {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!(
                            "composite_target references never-pushed target id {source}"
                        ),
                    });
                }
                let Some(source_canvas) = retained[source_id].as_ref() else {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!(
                            "composite_target source target {source} is no longer retained"
                        ),
                    });
                };
                composite_target_canvas(&mut canvas, source_canvas, *blend, *opacity, *matte);
            }
            OpV2::PushTarget => {
                let depth = suspended.len();
                if depth >= MAX_TARGET_DEPTH {
                    return Err(BackendError::V2State {
                        op_index,
                        message: format!(
                            "push_target exceeds maximum render-target depth {MAX_TARGET_DEPTH}"
                        ),
                    });
                }
                let new_id = depth + 1;
                let mut new_canvas = match retained[new_id].take() {
                    Some(mut existing) => {
                        existing.clear_transparent();
                        existing
                    }
                    None => Canvas::new(width, height, total_bytes, pixels),
                };
                std::mem::swap(&mut canvas, &mut new_canvas);
                suspended.push(new_canvas);
                max_created_target = max_created_target.max(new_id);
            }
            OpV2::PopTarget => {
                let Some(mut previous) = suspended.pop() else {
                    return Err(BackendError::V2State {
                        op_index,
                        message: "pop_target underflows the render-target stack".to_string(),
                    });
                };
                let finished_id = suspended.len() + 1;
                std::mem::swap(&mut canvas, &mut previous);
                retained[finished_id] = Some(previous);
            }
        }
    }

    Ok(canvas.framebuffer)
}

struct AovTargets {
    camera_pos: [f64; 3],
    width: usize,
    height: usize,
    depth: Vec<f64>,
    requested: BTreeSet<AovPassV2>,
    out: AovBuffersV2,
}

impl AovTargets {
    fn new(width: usize, height: usize, passes: &[AovPassV2], camera_pos: [f64; 3]) -> Self {
        let pixels = width.saturating_mul(height);
        let mut requested = BTreeSet::new();
        for pass in passes {
            requested.insert(*pass);
        }
        let mut out = AovBuffersV2::new(width as u32, height as u32);
        for pass in &requested {
            out.passes.insert(*pass, vec![0.0_f32; pixels * 4]);
        }
        Self {
            camera_pos,
            width,
            height,
            depth: vec![f64::INFINITY; pixels],
            requested,
            out,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_pixel(
        &mut self,
        index: usize,
        z: f64,
        world: [f64; 3],
        normal: [f64; 3],
        albedo: [f64; 3],
        emission: [f64; 3],
        alpha: f64,
        velocity: [f64; 2],
    ) {
        let Some(existing) = self.depth.get(index).copied() else {
            return;
        };
        if z > existing + 1.0e-9 {
            return;
        }
        if let Some(slot) = self.depth.get_mut(index) {
            *slot = if z < existing { z } else { existing };
        }
        let base = index * 4;
        let mut flipped = normal;
        let to_camera = sub3(self.camera_pos, world);
        if dot3(flipped, to_camera) < 0.0 {
            flipped = [-flipped[0], -flipped[1], -flipped[2]];
        }
        if self.requested.contains(&AovPassV2::Depth) {
            if let Some(plane) = self.out.passes.get_mut(&AovPassV2::Depth) {
                if let Some(slot) = plane.get_mut(base..base + 4) {
                    slot.copy_from_slice(&[z as f32, 0.0, 0.0, 1.0]);
                }
            }
        }
        if self.requested.contains(&AovPassV2::Normal) {
            if let Some(plane) = self.out.passes.get_mut(&AovPassV2::Normal) {
                if let Some(slot) = plane.get_mut(base..base + 4) {
                    slot.copy_from_slice(&[
                        flipped[0] as f32,
                        flipped[1] as f32,
                        flipped[2] as f32,
                        1.0,
                    ]);
                }
            }
        }
        if self.requested.contains(&AovPassV2::Albedo) {
            if let Some(plane) = self.out.passes.get_mut(&AovPassV2::Albedo) {
                if let Some(slot) = plane.get_mut(base..base + 4) {
                    slot.copy_from_slice(&[
                        albedo[0] as f32,
                        albedo[1] as f32,
                        albedo[2] as f32,
                        alpha as f32,
                    ]);
                }
            }
        }
        if self.requested.contains(&AovPassV2::Emission) {
            if let Some(plane) = self.out.passes.get_mut(&AovPassV2::Emission) {
                if let Some(slot) = plane.get_mut(base..base + 4) {
                    slot.copy_from_slice(&[
                        emission[0] as f32,
                        emission[1] as f32,
                        emission[2] as f32,
                        1.0,
                    ]);
                }
            }
        }
        if self.requested.contains(&AovPassV2::Velocity) {
            if let Some(plane) = self.out.passes.get_mut(&AovPassV2::Velocity) {
                if let Some(slot) = plane.get_mut(base..base + 4) {
                    slot.copy_from_slice(&[velocity[0] as f32, velocity[1] as f32, 0.0, 1.0]);
                }
            }
        }
    }

    fn resolve_albedo(
        material: &rastr_ir::v2::PbrMaterialV2,
        uv: Option<[f64; 2]>,
        pool: &ResourcePoolV2,
        tint: [f64; 4],
    ) -> [f64; 3] {
        let mut albedo = [
            material.base_color[0] * tint[0],
            material.base_color[1] * tint[1],
            material.base_color[2] * tint[2],
        ];
        if let (Some(texture_id), Some(uv)) = (material.base_color_texture, uv) {
            if let Some(texture) = pool.texture(texture_id) {
                let texel = pbr::sample_texture(texture, uv);
                let rgb = if texture.color_space == rastr_ir::v2::ColorSpace::Srgb {
                    [
                        srgb_to_linear(texel[0]),
                        srgb_to_linear(texel[1]),
                        srgb_to_linear(texel[2]),
                    ]
                } else {
                    [texel[0], texel[1], texel[2]]
                };
                for channel in 0..3 {
                    albedo[channel] *= rgb[channel];
                }
            }
        }
        albedo
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_aov_mesh(
    op_index: usize,
    camera: &CameraFrame,
    mesh: &MeshV2,
    transform: &[[f64; 4]; 4],
    material: &rastr_ir::v2::PbrMaterialV2,
    tint: [f64; 4],
    opacity: f64,
    velocity: [f64; 2],
    pool: &ResourcePoolV2,
    targets: &mut AovTargets,
) -> Result<(), BackendError> {
    if opacity <= 0.0 {
        return Ok(());
    }
    let normal_matrix = pbr::normal_matrix(transform).ok_or_else(|| BackendError::V2State {
        op_index,
        message: format!("aov mesh transform is singular for mesh {}", mesh.id),
    })?;
    let albedo_base = AovTargets::resolve_albedo(material, None, pool, tint);
    let emission = [
        material.emissive[0] * tint[0],
        material.emissive[1] * tint[1],
        material.emissive[2] * tint[2],
    ];
    for triangle in mesh.indices.chunks_exact(3) {
        let mut polygon: Vec<MeshVertex> = Vec::with_capacity(3);
        for &index in triangle {
            let vertex_index = index as usize;
            let vertex =
                mesh.vertices
                    .get(vertex_index)
                    .copied()
                    .ok_or_else(|| BackendError::V2State {
                        op_index,
                        message: format!("mesh {} index {index} out of range", mesh.id),
                    })?;
            let world = pbr::transform_point(transform, vertex);
            let normal = if mesh.normals.is_empty() {
                [0.0, 0.0, 0.0]
            } else {
                let raw = mesh.normals.get(vertex_index).copied().ok_or_else(|| {
                    BackendError::V2State {
                        op_index,
                        message: format!("mesh {} normal index {index} out of range", mesh.id),
                    }
                })?;
                pbr::transform_normal(&normal_matrix, raw).unwrap_or([0.0, 0.0, 1.0])
            };
            let uv = mesh.texcoords.get(vertex_index).copied();
            polygon.push(MeshVertex {
                cam: camera.to_camera(world),
                world,
                normal,
                uv,
                tangent: None,
            });
        }
        if mesh.normals.is_empty() {
            let [a, b, c] = [polygon[0].world, polygon[1].world, polygon[2].world];
            let face = normalize3(cross3(sub3(b, a), sub3(c, a))).unwrap_or([0.0, 0.0, 1.0]);
            for vertex in &mut polygon {
                vertex.normal = face;
            }
        }
        polygon = clip_mesh_polygon(&polygon, camera.near, true);
        if polygon.len() < 3 {
            continue;
        }
        polygon = clip_mesh_polygon(&polygon, camera.far, false);
        if polygon.len() < 3 {
            continue;
        }
        let mut screen: Vec<MeshScreenVertex> = Vec::with_capacity(polygon.len());
        for vertex in &polygon {
            let Some((pos, z)) = camera.project(vertex.cam) else {
                return Err(BackendError::Ir(IrError::InvalidOpV2 {
                    op_index,
                    message: "aov mesh projected a non-finite screen position".to_string(),
                }));
            };
            screen.push(MeshScreenVertex {
                pos,
                inv_z: 1.0 / z,
                world: vertex.world,
                normal: vertex.normal,
                uv: vertex.uv,
                tangent: None,
            });
        }
        for index in 1..screen.len() - 1 {
            rasterize_aov_triangle(
                screen[0],
                screen[index],
                screen[index + 1],
                material,
                &albedo_base,
                emission,
                opacity,
                velocity,
                pool,
                targets,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn rasterize_aov_triangle(
    v0: MeshScreenVertex,
    v1: MeshScreenVertex,
    v2: MeshScreenVertex,
    material: &rastr_ir::v2::PbrMaterialV2,
    albedo_base: &[f64; 3],
    emission: [f64; 3],
    opacity: f64,
    velocity: [f64; 2],
    pool: &ResourcePoolV2,
    targets: &mut AovTargets,
) {
    let a = v0;
    let mut b = v1;
    let mut c = v2;
    let mut area = edge(a.pos, b.pos, c.pos);
    if !area.is_finite() || area == 0.0 {
        return;
    }
    if area < 0.0 {
        std::mem::swap(&mut b, &mut c);
        area = -area;
    }
    let min_x = a.pos[0].min(b.pos[0]).min(c.pos[0]);
    let max_x = a.pos[0].max(b.pos[0]).max(c.pos[0]);
    let min_y = a.pos[1].min(b.pos[1]).min(c.pos[1]);
    let max_y = a.pos[1].max(b.pos[1]).max(c.pos[1]);
    let width_f = targets.width as f64;
    let height_f = targets.height as f64;
    let x_begin = min_x.floor().max(0.0).min(width_f) as usize;
    let x_end = max_x.ceil().max(0.0).min(width_f) as usize;
    let y_begin = min_y.floor().max(0.0).min(height_f) as usize;
    let y_end = max_y.ceil().max(0.0).min(height_f) as usize;
    for y in y_begin..y_end {
        let py = y as f64 + 0.5;
        for x in x_begin..x_end {
            let p = [x as f64 + 0.5, py];
            let e0 = edge(b.pos, c.pos, p);
            let e1 = edge(c.pos, a.pos, p);
            let e2 = edge(a.pos, b.pos, p);
            if !edge_inside(e0, b.pos, c.pos)
                || !edge_inside(e1, c.pos, a.pos)
                || !edge_inside(e2, a.pos, b.pos)
            {
                continue;
            }
            let w0 = e0 / area;
            let w1 = e1 / area;
            let w2 = e2 / area;
            let denom = w0 * a.inv_z + w1 * b.inv_z + w2 * c.inv_z;
            if !denom.is_finite() || denom <= 0.0 {
                continue;
            }
            let z = 1.0 / denom;
            let world = [
                (w0 * a.inv_z * a.world[0] + w1 * b.inv_z * b.world[0] + w2 * c.inv_z * c.world[0])
                    / denom,
                (w0 * a.inv_z * a.world[1] + w1 * b.inv_z * b.world[1] + w2 * c.inv_z * c.world[1])
                    / denom,
                (w0 * a.inv_z * a.world[2] + w1 * b.inv_z * b.world[2] + w2 * c.inv_z * c.world[2])
                    / denom,
            ];
            let normal = [
                (w0 * a.inv_z * a.normal[0]
                    + w1 * b.inv_z * b.normal[0]
                    + w2 * c.inv_z * c.normal[0])
                    / denom,
                (w0 * a.inv_z * a.normal[1]
                    + w1 * b.inv_z * b.normal[1]
                    + w2 * c.inv_z * c.normal[1])
                    / denom,
                (w0 * a.inv_z * a.normal[2]
                    + w1 * b.inv_z * b.normal[2]
                    + w2 * c.inv_z * c.normal[2])
                    / denom,
            ];
            let normal = normalize3(normal).unwrap_or([0.0, 0.0, 1.0]);
            let uv = match (a.uv, b.uv, c.uv) {
                (Some(ua), Some(ub), Some(uc)) => Some([
                    (w0 * a.inv_z * ua[0] + w1 * b.inv_z * ub[0] + w2 * c.inv_z * uc[0]) / denom,
                    (w0 * a.inv_z * ua[1] + w1 * b.inv_z * ub[1] + w2 * c.inv_z * uc[1]) / denom,
                ]),
                _ => None,
            };
            let mut albedo = *albedo_base;
            if let (Some(texture_id), Some(uv)) = (material.base_color_texture, uv) {
                if let Some(texture) = pool.texture(texture_id) {
                    let texel = pbr::sample_texture(texture, uv);
                    let rgb = if texture.color_space == rastr_ir::v2::ColorSpace::Srgb {
                        [
                            srgb_to_linear(texel[0]),
                            srgb_to_linear(texel[1]),
                            srgb_to_linear(texel[2]),
                        ]
                    } else {
                        [texel[0], texel[1], texel[2]]
                    };
                    for channel in 0..3 {
                        albedo[channel] *= rgb[channel];
                    }
                }
            }
            targets.write_pixel(
                y * targets.width + x,
                z,
                world,
                normal,
                albedo,
                emission,
                opacity,
                velocity,
            );
        }
    }
}

fn render_aov_cpu(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
    passes: &[AovPassV2],
) -> Result<AovBuffersV2, BackendError> {
    let width = program.header.width as usize;
    let height = program.header.height as usize;
    if width == 0 || height == 0 {
        return Err(BackendError::FramebufferOverflow {
            width: program.header.width,
            height: program.header.height,
        });
    }
    let mut camera: Option<CameraFrame> = None;
    let mut targets = AovTargets::new(width, height, passes, [0.0; 3]);
    for (op_index, op) in program.ops.iter().enumerate() {
        match op {
            OpV2::SetCamera(cam) => {
                camera = Some(CameraFrame::from_camera(cam, width, height)?);
                if let Some(active) = &camera {
                    targets.camera_pos = active.pos;
                }
            }
            OpV2::DrawMesh3D(draw) => {
                let Some(active_camera) = camera.as_ref() else {
                    return Err(BackendError::MissingCamera { op_index });
                };
                let mesh = pool.mesh(draw.mesh).ok_or_else(|| BackendError::V2State {
                    op_index,
                    message: format!("draw_mesh3d references missing mesh slot {}", draw.mesh),
                })?;
                rasterize_aov_mesh(
                    op_index,
                    active_camera,
                    mesh,
                    &draw.transform,
                    &draw.material,
                    [1.0, 1.0, 1.0, 1.0],
                    f64::from(draw.opacity) / 255.0,
                    draw.velocity.unwrap_or([0.0, 0.0]),
                    pool,
                    &mut targets,
                )?;
            }
            OpV2::DrawMesh3DInstanced(draw) => {
                let Some(active_camera) = camera.as_ref() else {
                    return Err(BackendError::MissingCamera { op_index });
                };
                let mesh = pool.mesh(draw.mesh).ok_or_else(|| BackendError::V2State {
                    op_index,
                    message: format!(
                        "draw_mesh3d_instanced references missing mesh slot {}",
                        draw.mesh
                    ),
                })?;
                let buffer =
                    pool.instance_buffer(draw.instances)
                        .ok_or_else(|| BackendError::V2State {
                            op_index,
                            message: format!(
                                "draw_mesh3d_instanced references missing instance buffer slot {}",
                                draw.instances
                            ),
                        })?;
                let base_opacity = f64::from(draw.opacity) / 255.0;
                for instance in &buffer.instances {
                    rasterize_aov_mesh(
                        op_index,
                        active_camera,
                        mesh,
                        &instance.transform,
                        &draw.material,
                        instance.tint,
                        base_opacity * instance.tint[3],
                        draw.velocity.unwrap_or([0.0, 0.0]),
                        pool,
                        &mut targets,
                    )?;
                }
            }
            _ => {}
        }
    }
    Ok(targets.out)
}

/// Decodes canonical `.rbc` v0.2 bytes and executes the program.
///
/// Returns the decoded frame header together with the packed RGBA8
/// framebuffer.
pub fn execute_rbc_v2(
    bytes: &[u8],
    pool: &ResourcePoolV2,
) -> Result<(FrameHeader, Vec<u8>), BackendError> {
    let program = rastr_ir::v2::decode_rbc_v2(bytes)?;
    let framebuffer = execute_frame_v2(&program, pool)?;
    Ok((program.header, framebuffer))
}

struct Accum {
    samples: u32,
    count: u32,
    background_srgb: [f64; 3],
    hdr: HdrBuffer,
    depth_sum: Vec<f64>,
    depth_weight: Vec<f64>,
    velocity: Vec<[f64; 2]>,
}

struct Canvas {
    framebuffer: Vec<u8>,
    z_buffer: Vec<f64>,
    depth_out: Vec<f64>,
    velocity: Vec<[f64; 2]>,
    order_out: Vec<usize>,
    /// Optional scene-linear HDR radiance layer (`Rgba` premultiplied linear,
    /// alpha = coverage) authored by PBR `DrawMesh3D` inside a shutter
    /// accumulation. `None` until the first HDR mesh write; display-space
    /// canvas writes clear coverage at the touched pixels.
    linear_hdr: Option<Vec<[f64; 4]>>,
    width: usize,
    height: usize,
}

impl Canvas {
    fn new(width: usize, height: usize, total_bytes: usize, pixels: usize) -> Self {
        Self {
            framebuffer: vec![0_u8; total_bytes],
            z_buffer: vec![f64::INFINITY; pixels],
            depth_out: vec![f64::INFINITY; pixels],
            velocity: vec![[0.0; 2]; pixels],
            order_out: vec![0; pixels],
            linear_hdr: None,
            width,
            height,
        }
    }

    fn clear_transparent(&mut self) {
        self.framebuffer.fill(0);
        self.clear_linear_hdr();
        self.reset_depth();
    }

    fn reset_depth(&mut self) {
        self.z_buffer.fill(f64::INFINITY);
        self.depth_out.fill(f64::INFINITY);
        self.velocity.fill([0.0; 2]);
        self.order_out.fill(0);
    }

    fn ensure_linear_hdr(&mut self) -> &mut Vec<[f64; 4]> {
        let pixels = self.width.saturating_mul(self.height);
        self.linear_hdr
            .get_or_insert_with(|| vec![[0.0; 4]; pixels])
    }

    fn clear_linear_hdr(&mut self) {
        if let Some(layer) = &mut self.linear_hdr {
            layer.fill([0.0; 4]);
        }
    }

    fn clear_linear_hdr_pixel(&mut self, index: usize) {
        if let Some(layer) = &mut self.linear_hdr {
            if let Some(slot) = layer.get_mut(index) {
                *slot = [0.0; 4];
            }
        }
    }

    fn clear_linear_hdr_span(&mut self, start_pixel: usize, count: usize) {
        if let Some(layer) = &mut self.linear_hdr {
            let end = start_pixel.saturating_add(count).min(layer.len());
            if let Some(slice) = layer.get_mut(start_pixel.min(end)..end) {
                slice.fill([0.0; 4]);
            }
        }
    }
}

fn resolve_texture(
    op_index: usize,
    pool: &ResourcePoolV2,
    texture_id: Option<u32>,
) -> Result<Option<&TextureV2>, BackendError> {
    match texture_id {
        Some(id) => {
            let texture = pool.texture(id).ok_or(BackendError::UnknownTexture {
                op_index,
                texture_id: id,
            })?;
            if texture.format != PixelFormat::Rgba8Unorm {
                return Err(BackendError::UnsupportedTextureFormat {
                    op_index,
                    texture_id: id,
                });
            }
            Ok(Some(texture))
        }
        None => Ok(None),
    }
}

fn canvas_to_premultiplied(canvas: &Canvas) -> Vec<[f64; 4]> {
    canvas
        .framebuffer
        .chunks_exact(4)
        .map(|pixel| {
            let alpha = f64::from(pixel[3]) / 255.0;
            [
                f64::from(pixel[0]) / 255.0 * alpha,
                f64::from(pixel[1]) / 255.0 * alpha,
                f64::from(pixel[2]) / 255.0 * alpha,
                alpha,
            ]
        })
        .collect()
}

fn write_premultiplied_to_canvas(canvas: &mut Canvas, pixels: &[[f64; 4]]) {
    for (dst, src) in canvas.framebuffer.chunks_exact_mut(4).zip(pixels.iter()) {
        let alpha = src[3].clamp(0.0, 1.0);
        if alpha <= 1e-12 {
            dst.fill(0);
            continue;
        }
        let inv = 1.0 / alpha;
        dst[0] = to_u8(src[0] * inv);
        dst[1] = to_u8(src[1] * inv);
        dst[2] = to_u8(src[2] * inv);
        dst[3] = to_u8(alpha);
    }
}

pub(crate) struct CameraFrame {
    pub(crate) pos: [f64; 3],
    pub(crate) right: [f64; 3],
    pub(crate) true_up: [f64; 3],
    pub(crate) forward: [f64; 3],
    pub(crate) focal: f64,
    pub(crate) near: f64,
    pub(crate) far: f64,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) aspect: f64,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fov_deg: f64,
}

impl CameraFrame {
    pub(crate) fn from_camera(
        camera: &CameraV2,
        width: usize,
        height: usize,
    ) -> Result<Self, BackendError> {
        camera.validate()?;
        let forward = normalize3(sub3(camera.target, camera.pos)).ok_or_else(|| {
            BackendError::Ir(IrError::InvalidCameraV2 {
                message: "camera forward is degenerate".to_string(),
            })
        })?;
        let right = normalize3(cross3(forward, camera.up)).ok_or_else(|| {
            BackendError::Ir(IrError::InvalidCameraV2 {
                message: "camera right is degenerate".to_string(),
            })
        })?;
        let true_up = normalize3(cross3(right, forward)).ok_or_else(|| {
            BackendError::Ir(IrError::InvalidCameraV2 {
                message: "camera up is degenerate".to_string(),
            })
        })?;
        let half = camera.fov_deg.to_radians() * 0.5;
        let sin_half = half.sin();
        let cos_half = half.cos();
        if sin_half.abs() <= 1.0e-12 {
            return Err(BackendError::Ir(IrError::InvalidCameraV2 {
                message: format!("fov_deg {} is degenerate", camera.fov_deg),
            }));
        }
        let focal = cos_half / sin_half;
        if !focal.is_finite() || focal <= 0.0 {
            return Err(BackendError::Ir(IrError::InvalidCameraV2 {
                message: format!(
                    "fov_deg {} yields a degenerate focal length",
                    camera.fov_deg
                ),
            }));
        }
        let aspect = width as f64 / height as f64;
        Ok(Self {
            pos: camera.pos,
            right,
            true_up,
            forward,
            focal,
            near: camera.near,
            far: camera.far,
            width,
            height,
            aspect,
            fov_deg: camera.fov_deg,
        })
    }

    /// Projects a quad's clipped polygon into GPU clip-space triangles.
    ///
    /// Clip coordinates use `w = camera_z`, `x = ndc_x * w`, `y = ndc_y * w`,
    /// and `z = far / (far - near) * (camera_z - near)`, which maps `near`
    /// to depth 0 and `far` to depth 1 while preserving the CPU perspective
    /// depth ordering and near/far polygon clipping.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_triangles(
        &self,
        corners: [[f64; 3]; 4],
        velocity: Option<[[f64; 2]; 4]>,
        op_index: usize,
    ) -> Result<Vec<[GpuVertex; 3]>, BackendError> {
        let mut polygon: Vec<QuadVertex> = corners
            .iter()
            .enumerate()
            .map(|(index, &corner)| QuadVertex {
                cam: self.to_camera(corner),
                uv: QUAD_UVS[index],
                vel: velocity.map_or([0.0; 2], |corners| corners[index]),
            })
            .collect();
        polygon = clip_polygon(&polygon, self.near, true);
        if polygon.len() < 3 {
            return Ok(Vec::new());
        }
        polygon = clip_polygon(&polygon, self.far, false);
        if polygon.len() < 3 {
            return Ok(Vec::new());
        }
        let mut vertices = Vec::with_capacity(polygon.len());
        for vertex in &polygon {
            let z = vertex.cam[2];
            if !z.is_finite() || z <= 0.0 {
                return Err(BackendError::Ir(IrError::InvalidOpV2 {
                    op_index,
                    message:
                        "draw_quad3d projected a GPU vertex with non-positive or non-finite depth"
                            .to_string(),
                }));
            }
            let w = z;
            let ndc_x = (vertex.cam[0] * self.focal / self.aspect) / z;
            let ndc_y = (vertex.cam[1] * self.focal) / z;
            let clip_z = self.far * (z - self.near) / (self.far - self.near);
            if !ndc_x.is_finite() || !ndc_y.is_finite() || !clip_z.is_finite() {
                return Err(BackendError::Ir(IrError::InvalidOpV2 {
                    op_index,
                    message: "draw_quad3d projected a non-finite GPU clip coordinate".to_string(),
                }));
            }
            vertices.push(GpuVertex {
                clip: [
                    (ndc_x * w) as f32,
                    (ndc_y * w) as f32,
                    clip_z as f32,
                    w as f32,
                ],
                uv: [vertex.uv[0] as f32, vertex.uv[1] as f32],
                velocity: [vertex.vel[0] as f32, vertex.vel[1] as f32],
            });
        }
        let mut triangles = Vec::with_capacity(vertices.len() - 2);
        for index in 1..vertices.len() - 1 {
            triangles.push([vertices[0], vertices[index], vertices[index + 1]]);
        }
        Ok(triangles)
    }

    /// Projects a PBR mesh's clipped triangles into GPU clip-space vertices.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_mesh_triangles(
        &self,
        draw: &DrawMesh3DV2,
        mesh: &MeshV2,
        op_index: usize,
    ) -> Result<Vec<[GpuMeshVertex; 3]>, BackendError> {
        let normal_matrix =
            pbr::normal_matrix(&draw.transform).ok_or_else(|| BackendError::V2State {
                op_index,
                message: format!(
                    "draw_mesh3d transform upper-left 3x3 block is singular for mesh {}",
                    mesh.id
                ),
            })?;
        if draw.material.normal_map.is_some()
            && (mesh.texcoords.is_empty() || mesh.normals.is_empty())
        {
            return Err(BackendError::V2State {
                op_index,
                message: format!(
                    "draw_mesh3d normal_map requires mesh {} to have normals and texcoords",
                    mesh.id
                ),
            });
        }
        let tangents = if draw.material.normal_map.is_some() {
            Some(pbr::compute_mesh_tangents(mesh))
        } else {
            None
        };
        let mut out = Vec::new();
        for triangle in mesh.indices.chunks_exact(3) {
            let mut polygon: Vec<MeshVertex> = Vec::with_capacity(3);
            for &index in triangle {
                let vertex_index = index as usize;
                let vertex = mesh.vertices.get(vertex_index).copied().ok_or_else(|| {
                    BackendError::V2State {
                        op_index,
                        message: format!("mesh {} index {index} out of range", mesh.id),
                    }
                })?;
                let world = pbr::transform_point(&draw.transform, vertex);
                let normal = if mesh.normals.is_empty() {
                    [0.0, 0.0, 0.0]
                } else {
                    let raw = mesh.normals.get(vertex_index).copied().ok_or_else(|| {
                        BackendError::V2State {
                            op_index,
                            message: format!("mesh {} normal index {index} out of range", mesh.id),
                        }
                    })?;
                    pbr::transform_normal(&normal_matrix, raw).unwrap_or([0.0, 0.0, 1.0])
                };
                let uv = mesh.texcoords.get(vertex_index).copied();
                let tangent_world = tangents.as_ref().and_then(|frames| {
                    let frame = frames.get(vertex_index).copied()?;
                    let xyz =
                        pbr::transform_direction(&draw.transform, [frame[0], frame[1], frame[2]])?;
                    Some([xyz[0], xyz[1], xyz[2], frame[3]])
                });
                polygon.push(MeshVertex {
                    cam: self.to_camera(world),
                    world,
                    normal,
                    uv,
                    tangent: tangent_world,
                });
            }
            if mesh.normals.is_empty() {
                let [a, b, c] = [polygon[0].world, polygon[1].world, polygon[2].world];
                let face = normalize3(cross3(sub3(b, a), sub3(c, a))).unwrap_or([0.0, 0.0, 1.0]);
                for vertex in &mut polygon {
                    vertex.normal = face;
                }
            }
            polygon = clip_mesh_polygon(&polygon, self.near, true);
            if polygon.len() < 3 {
                continue;
            }
            polygon = clip_mesh_polygon(&polygon, self.far, false);
            if polygon.len() < 3 {
                continue;
            }
            let mut vertices: Vec<GpuMeshVertex> = Vec::with_capacity(polygon.len());
            for vertex in &polygon {
                let z = vertex.cam[2];
                if !z.is_finite() || z <= 0.0 {
                    return Err(BackendError::Ir(IrError::InvalidOpV2 {
                        op_index,
                        message: "draw_mesh3d projected a GPU vertex with non-positive or non-finite depth".to_string(),
                    }));
                }
                let w = z;
                let ndc_x = (vertex.cam[0] * self.focal / self.aspect) / z;
                let ndc_y = (vertex.cam[1] * self.focal) / z;
                let clip_z = self.far * (z - self.near) / (self.far - self.near);
                if !ndc_x.is_finite() || !ndc_y.is_finite() || !clip_z.is_finite() {
                    return Err(BackendError::Ir(IrError::InvalidOpV2 {
                        op_index,
                        message: "draw_mesh3d projected a non-finite GPU clip coordinate"
                            .to_string(),
                    }));
                }
                let uv = vertex.uv.unwrap_or([0.0, 0.0]);
                let tangent = vertex.tangent.unwrap_or([1.0, 0.0, 0.0, 1.0]);
                vertices.push(GpuMeshVertex {
                    clip: [
                        (ndc_x * w) as f32,
                        (ndc_y * w) as f32,
                        clip_z as f32,
                        w as f32,
                    ],
                    world: [
                        vertex.world[0] as f32,
                        vertex.world[1] as f32,
                        vertex.world[2] as f32,
                    ],
                    normal: [
                        vertex.normal[0] as f32,
                        vertex.normal[1] as f32,
                        vertex.normal[2] as f32,
                    ],
                    uv: [uv[0] as f32, uv[1] as f32],
                    tangent: [
                        tangent[0] as f32,
                        tangent[1] as f32,
                        tangent[2] as f32,
                        tangent[3] as f32,
                    ],
                });
            }
            for index in 1..vertices.len() - 1 {
                out.push([vertices[0], vertices[index], vertices[index + 1]]);
            }
        }
        Ok(out)
    }

    fn to_camera(&self, world: [f64; 3]) -> [f64; 3] {
        let relative = sub3(world, self.pos);
        [
            dot3(relative, self.right),
            dot3(relative, self.true_up),
            dot3(relative, self.forward),
        ]
    }

    fn project(&self, cam: [f64; 3]) -> Option<([f64; 2], f64)> {
        if !cam[2].is_finite() || cam[2] <= 0.0 {
            return None;
        }
        let ndc_x = (cam[0] * self.focal / self.aspect) / cam[2];
        let ndc_y = (cam[1] * self.focal) / cam[2];
        if !ndc_x.is_finite() || !ndc_y.is_finite() {
            return None;
        }
        let screen_x = (ndc_x * 0.5 + 0.5) * self.width as f64;
        let screen_y = (1.0 - (ndc_y * 0.5 + 0.5)) * self.height as f64;
        Some(([screen_x, screen_y], cam[2]))
    }
}

/// A clipped quad vertex in GPU clip space plus source UV.
#[cfg(feature = "gpu")]
#[derive(Clone, Copy)]
pub(crate) struct GpuVertex {
    #[allow(missing_docs)]
    pub clip: [f32; 4],
    #[allow(missing_docs)]
    pub uv: [f32; 2],
    #[allow(missing_docs)]
    pub velocity: [f32; 2],
}

#[cfg(feature = "gpu")]
#[derive(Clone, Copy)]
pub(crate) struct GpuMeshVertex {
    #[allow(missing_docs)]
    pub clip: [f32; 4],
    #[allow(missing_docs)]
    pub world: [f32; 3],
    #[allow(missing_docs)]
    pub normal: [f32; 3],
    #[allow(missing_docs)]
    pub uv: [f32; 2],
    #[allow(missing_docs)]
    pub tangent: [f32; 4],
}

#[derive(Clone, Copy)]
struct QuadVertex {
    cam: [f64; 3],
    uv: [f64; 2],
    vel: [f64; 2],
}

#[derive(Clone, Copy)]
struct ScreenVertex {
    pos: [f64; 2],
    inv_z: f64,
    uv: [f64; 2],
    vel: [f64; 2],
}

struct QuadDraw<'a> {
    quad: &'a DrawQuad3DV2,
    texture: Option<&'a TextureV2>,
    mask: Option<&'a TextureV2>,
}

#[allow(clippy::too_many_arguments)]
fn draw_quad(
    op_index: usize,
    camera: &CameraFrame,
    quad: &DrawQuad3DV2,
    texture: Option<&TextureV2>,
    mask: Option<&TextureV2>,
    opaque: bool,
    order: usize,
    velocity: Option<[[f64; 2]; 4]>,
    canvas: &mut Canvas,
) -> Result<(), BackendError> {
    let mut polygon: Vec<QuadVertex> = quad
        .corners
        .iter()
        .enumerate()
        .map(|(index, &corner)| QuadVertex {
            cam: camera.to_camera(corner),
            uv: QUAD_UVS[index],
            vel: velocity.map_or([0.0; 2], |corners| corners[index]),
        })
        .collect();
    polygon = clip_polygon(&polygon, camera.near, true);
    if polygon.len() < 3 {
        return Ok(());
    }
    polygon = clip_polygon(&polygon, camera.far, false);
    if polygon.len() < 3 {
        return Ok(());
    }
    let mut screen: Vec<ScreenVertex> = Vec::with_capacity(polygon.len());
    for vertex in &polygon {
        let Some((pos, z)) = camera.project(vertex.cam) else {
            return Err(BackendError::Ir(IrError::InvalidOpV2 {
                op_index,
                message: "draw_quad3d projected a vertex to a non-finite screen position"
                    .to_string(),
            }));
        };
        screen.push(ScreenVertex {
            pos,
            inv_z: 1.0 / z,
            uv: vertex.uv,
            vel: vertex.vel,
        });
    }
    let draw = QuadDraw {
        quad,
        texture,
        mask,
    };
    for index in 1..screen.len() - 1 {
        rasterize_triangle(
            screen[0],
            screen[index],
            screen[index + 1],
            &draw,
            opaque,
            order,
            canvas,
        );
    }
    Ok(())
}

fn clip_polygon(poly: &[QuadVertex], plane_z: f64, keep_greater: bool) -> Vec<QuadVertex> {
    let mut out = Vec::new();
    let Some(&last) = poly.last() else {
        return out;
    };
    let mut previous = last;
    let mut previous_inside = if keep_greater {
        previous.cam[2] >= plane_z
    } else {
        previous.cam[2] <= plane_z
    };
    for &current in poly {
        let current_inside = if keep_greater {
            current.cam[2] >= plane_z
        } else {
            current.cam[2] <= plane_z
        };
        if current_inside != previous_inside {
            let dz = current.cam[2] - previous.cam[2];
            if dz.abs() > 0.0 {
                let t = (plane_z - previous.cam[2]) / dz;
                out.push(interpolate_vertex(previous, current, t));
            }
        }
        if current_inside {
            out.push(current);
        }
        previous = current;
        previous_inside = current_inside;
    }
    out
}

fn interpolate_vertex(a: QuadVertex, b: QuadVertex, t: f64) -> QuadVertex {
    QuadVertex {
        cam: [
            a.cam[0] + (b.cam[0] - a.cam[0]) * t,
            a.cam[1] + (b.cam[1] - a.cam[1]) * t,
            a.cam[2] + (b.cam[2] - a.cam[2]) * t,
        ],
        uv: [
            a.uv[0] + (b.uv[0] - a.uv[0]) * t,
            a.uv[1] + (b.uv[1] - a.uv[1]) * t,
        ],
        vel: [
            a.vel[0] + (b.vel[0] - a.vel[0]) * t,
            a.vel[1] + (b.vel[1] - a.vel[1]) * t,
        ],
    }
}

fn rasterize_triangle(
    v0: ScreenVertex,
    v1: ScreenVertex,
    v2: ScreenVertex,
    draw: &QuadDraw<'_>,
    opaque: bool,
    order: usize,
    canvas: &mut Canvas,
) {
    let a = v0;
    let mut b = v1;
    let mut c = v2;
    let mut area = edge(a.pos, b.pos, c.pos);
    if !area.is_finite() || area == 0.0 {
        return;
    }
    if area < 0.0 {
        std::mem::swap(&mut b, &mut c);
        area = -area;
    }
    let min_x = a.pos[0].min(b.pos[0]).min(c.pos[0]);
    let max_x = a.pos[0].max(b.pos[0]).max(c.pos[0]);
    let min_y = a.pos[1].min(b.pos[1]).min(c.pos[1]);
    let max_y = a.pos[1].max(b.pos[1]).max(c.pos[1]);
    let width_f = canvas.width as f64;
    let height_f = canvas.height as f64;
    let x_begin = min_x.floor().max(0.0).min(width_f) as usize;
    let x_end = max_x.ceil().max(0.0).min(width_f) as usize;
    let y_begin = min_y.floor().max(0.0).min(height_f) as usize;
    let y_end = max_y.ceil().max(0.0).min(height_f) as usize;

    for y in y_begin..y_end {
        let py = y as f64 + 0.5;
        for x in x_begin..x_end {
            let p = [x as f64 + 0.5, py];
            let e0 = edge(b.pos, c.pos, p);
            let e1 = edge(c.pos, a.pos, p);
            let e2 = edge(a.pos, b.pos, p);
            if !edge_inside(e0, b.pos, c.pos)
                || !edge_inside(e1, c.pos, a.pos)
                || !edge_inside(e2, a.pos, b.pos)
            {
                continue;
            }
            let w0 = e0 / area;
            let w1 = e1 / area;
            let w2 = e2 / area;
            let denom = w0 * a.inv_z + w1 * b.inv_z + w2 * c.inv_z;
            if !denom.is_finite() || denom <= 0.0 {
                continue;
            }
            let z = 1.0 / denom;
            let u =
                (w0 * a.inv_z * a.uv[0] + w1 * b.inv_z * b.uv[0] + w2 * c.inv_z * c.uv[0]) / denom;
            let v =
                (w0 * a.inv_z * a.uv[1] + w1 * b.inv_z * b.uv[1] + w2 * c.inv_z * c.uv[1]) / denom;
            let vel = [
                w0 * a.vel[0] + w1 * b.vel[0] + w2 * c.vel[0],
                w0 * a.vel[1] + w1 * b.vel[1] + w2 * c.vel[1],
            ];
            let index = y * canvas.width + x;
            let Some(existing_depth) = canvas.z_buffer.get(index).copied() else {
                continue;
            };
            if draw.quad.depth_test && z > existing_depth + 1e-9 {
                continue;
            }
            let color = shade(draw, [u, v]);
            let source_alpha = color[3];
            if source_alpha <= 0.0 {
                continue;
            }
            let base = index * 4;
            if let Some(slot) = canvas.velocity.get_mut(index) {
                *slot = vel;
            }
            canvas.clear_linear_hdr_pixel(index);
            if opaque {
                if let Some(slot) = canvas.framebuffer.get_mut(base..base + 4) {
                    slot.copy_from_slice(&[
                        to_u8(color[0]),
                        to_u8(color[1]),
                        to_u8(color[2]),
                        to_u8(source_alpha),
                    ]);
                }
                if let Some(slot) = canvas.z_buffer.get_mut(index) {
                    *slot = z;
                }
                if let Some(slot) = canvas.depth_out.get_mut(index) {
                    *slot = z;
                }
                if let Some(slot) = canvas.order_out.get_mut(index) {
                    *slot = order;
                }
                continue;
            }
            let Some(dst) = canvas.framebuffer.get(base..base + 4) else {
                continue;
            };
            let dst_a = f64::from(dst[3]) / 255.0;
            let dst_straight = [
                f64::from(dst[0]) / 255.0,
                f64::from(dst[1]) / 255.0,
                f64::from(dst[2]) / 255.0,
            ];
            let (out_premul, out_a) = if opaque_like(draw.quad.blend) {
                let mut out = [0.0_f64; 3];
                for channel in 0..3 {
                    let blended =
                        blend_channel(draw.quad.blend, color[channel], dst_straight[channel]);
                    let dst_premul = dst_straight[channel] * dst_a;
                    out[channel] = source_alpha * (1.0 - dst_a) * color[channel]
                        + source_alpha * dst_a * blended
                        + (1.0 - source_alpha) * dst_premul;
                }
                let out_a = (source_alpha + dst_a * (1.0 - source_alpha)).clamp(0.0, 1.0);
                (out, out_a)
            } else {
                coalesce_porter_duff(
                    draw.quad.blend,
                    [
                        color[0] * source_alpha,
                        color[1] * source_alpha,
                        color[2] * source_alpha,
                    ],
                    source_alpha,
                    [
                        dst_straight[0] * dst_a,
                        dst_straight[1] * dst_a,
                        dst_straight[2] * dst_a,
                    ],
                    dst_a,
                )
            };
            let (out_r, out_g, out_b, out_a) = if out_a <= 0.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let inv = 1.0 / out_a;
                (
                    (out_premul[0] * inv).clamp(0.0, 1.0),
                    (out_premul[1] * inv).clamp(0.0, 1.0),
                    (out_premul[2] * inv).clamp(0.0, 1.0),
                    out_a,
                )
            };
            let pixel = [to_u8(out_r), to_u8(out_g), to_u8(out_b), to_u8(out_a)];
            if let Some(slot) = canvas.framebuffer.get_mut(base..base + 4) {
                slot.copy_from_slice(&pixel);
            }
            let current_depth_out = canvas
                .depth_out
                .get(index)
                .copied()
                .unwrap_or(f64::INFINITY);
            let current_order = canvas.order_out.get(index).copied().unwrap_or(0);
            if current_depth_out.is_infinite()
                || z < current_depth_out - 1e-6
                || ((z - current_depth_out).abs() <= 1e-6 && order >= current_order)
            {
                if let Some(slot) = canvas.depth_out.get_mut(index) {
                    *slot = z;
                }
                if let Some(slot) = canvas.order_out.get_mut(index) {
                    *slot = order;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct MeshVertex {
    cam: [f64; 3],
    world: [f64; 3],
    normal: [f64; 3],
    uv: Option<[f64; 2]>,
    tangent: Option<[f64; 4]>,
}

#[derive(Clone, Copy)]
struct MeshScreenVertex {
    pos: [f64; 2],
    inv_z: f64,
    world: [f64; 3],
    normal: [f64; 3],
    uv: Option<[f64; 2]>,
    tangent: Option<[f64; 4]>,
}

fn clip_mesh_polygon(poly: &[MeshVertex], plane_z: f64, keep_greater: bool) -> Vec<MeshVertex> {
    let mut out = Vec::new();
    let Some(&last) = poly.last() else {
        return out;
    };
    let mut previous = last;
    let mut previous_inside = if keep_greater {
        previous.cam[2] >= plane_z
    } else {
        previous.cam[2] <= plane_z
    };
    for &current in poly {
        let current_inside = if keep_greater {
            current.cam[2] >= plane_z
        } else {
            current.cam[2] <= plane_z
        };
        if current_inside != previous_inside {
            let dz = current.cam[2] - previous.cam[2];
            if dz.abs() > 0.0 {
                let t = (plane_z - previous.cam[2]) / dz;
                out.push(MeshVertex {
                    cam: [
                        previous.cam[0] + (current.cam[0] - previous.cam[0]) * t,
                        previous.cam[1] + (current.cam[1] - previous.cam[1]) * t,
                        plane_z,
                    ],
                    world: [
                        previous.world[0] + (current.world[0] - previous.world[0]) * t,
                        previous.world[1] + (current.world[1] - previous.world[1]) * t,
                        previous.world[2] + (current.world[2] - previous.world[2]) * t,
                    ],
                    normal: [
                        previous.normal[0] + (current.normal[0] - previous.normal[0]) * t,
                        previous.normal[1] + (current.normal[1] - previous.normal[1]) * t,
                        previous.normal[2] + (current.normal[2] - previous.normal[2]) * t,
                    ],
                    uv: match (previous.uv, current.uv) {
                        (Some(a), Some(b)) => {
                            Some([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])
                        }
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    },
                    tangent: match (previous.tangent, current.tangent) {
                        (Some(a), Some(b)) => Some([
                            a[0] + (b[0] - a[0]) * t,
                            a[1] + (b[1] - a[1]) * t,
                            a[2] + (b[2] - a[2]) * t,
                            if t < 0.5 { a[3] } else { b[3] },
                        ]),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    },
                });
            }
        }
        if current_inside {
            out.push(current);
        }
        previous = current;
        previous_inside = current_inside;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn draw_mesh_instanced(
    op_index: usize,
    camera: &CameraFrame,
    draw: &DrawMesh3DInstancedV2,
    instances: &[MeshInstanceV2],
    mesh: &MeshV2,
    lighting: &LightingV2,
    shadow_frame: Option<&ShadowFrame>,
    hdr_active: bool,
    pool: &ResourcePoolV2,
    canvas: &mut Canvas,
) -> Result<(), BackendError> {
    let base_opacity = f64::from(draw.opacity) / 255.0;
    for instance in instances {
        let tint = instance.tint;
        let mut material = draw.material.clone();
        for channel in 0..3 {
            material.base_color[channel] *= tint[channel];
            material.emissive[channel] *= tint[channel];
        }
        let opacity = (base_opacity * tint[3]).clamp(0.0, 1.0);
        if opacity <= 0.0 {
            continue;
        }
        let per_instance = DrawMesh3DV2 {
            mesh: draw.mesh,
            transform: instance.transform,
            material,
            opacity: draw.opacity,
            depth_test: draw.depth_test,
            velocity: draw.velocity,
        };
        draw_mesh(
            op_index,
            camera,
            &per_instance,
            mesh,
            lighting,
            shadow_frame,
            hdr_active,
            opacity,
            pool,
            canvas,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn draw_mesh(
    op_index: usize,
    camera: &CameraFrame,
    draw: &DrawMesh3DV2,
    mesh: &MeshV2,
    lighting: &LightingV2,
    shadow_frame: Option<&ShadowFrame>,
    hdr_active: bool,
    opacity: f64,
    pool: &ResourcePoolV2,
    canvas: &mut Canvas,
) -> Result<(), BackendError> {
    let normal_matrix =
        pbr::normal_matrix(&draw.transform).ok_or_else(|| BackendError::V2State {
            op_index,
            message: format!(
                "draw_mesh3d transform upper-left 3x3 block is singular for mesh {}",
                mesh.id
            ),
        })?;
    if draw.material.normal_map.is_some() && (mesh.texcoords.is_empty() || mesh.normals.is_empty())
    {
        return Err(BackendError::V2State {
            op_index,
            message: format!(
                "draw_mesh3d normal_map requires mesh {} to have normals and texcoords",
                mesh.id
            ),
        });
    }
    let tangents = if draw.material.normal_map.is_some() {
        Some(pbr::compute_mesh_tangents(mesh))
    } else {
        None
    };
    if opacity <= 0.0 {
        return Ok(());
    }
    let opaque = opacity >= 1.0 && draw.depth_test;
    let point_lights: Vec<pbr::PointLightPbr> = lighting
        .point_lights
        .iter()
        .map(|point| pbr::PointLightPbr {
            pos: point.pos,
            color: point.color,
            intensity: point.intensity,
            range: point.range,
        })
        .collect();
    let spot_lights: Vec<pbr::SpotLightPbr> = lighting
        .spot_lights
        .iter()
        .map(|spot| pbr::SpotLightPbr {
            pos: spot.pos,
            target: spot.target,
            color: spot.color,
            intensity: spot.intensity,
            range: spot.range,
            inner_angle_deg: spot.inner_angle_deg,
            outer_angle_deg: spot.outer_angle_deg,
        })
        .collect();
    let velocity = draw.velocity.unwrap_or([0.0, 0.0]);
    for triangle in mesh.indices.chunks_exact(3) {
        let mut polygon: Vec<MeshVertex> = Vec::with_capacity(3);
        for &index in triangle {
            let vertex_index = index as usize;
            let vertex =
                mesh.vertices
                    .get(vertex_index)
                    .copied()
                    .ok_or_else(|| BackendError::V2State {
                        op_index,
                        message: format!("mesh {} index {index} out of range", mesh.id),
                    })?;
            let world = pbr::transform_point(&draw.transform, vertex);
            let normal = if mesh.normals.is_empty() {
                [0.0, 0.0, 0.0]
            } else {
                let raw = mesh.normals.get(vertex_index).copied().ok_or_else(|| {
                    BackendError::V2State {
                        op_index,
                        message: format!("mesh {} normal index {index} out of range", mesh.id),
                    }
                })?;
                pbr::transform_normal(&normal_matrix, raw).unwrap_or([0.0, 0.0, 1.0])
            };
            let uv = mesh.texcoords.get(vertex_index).copied();
            let tangent_world = tangents.as_ref().and_then(|frames| {
                let frame = frames.get(vertex_index).copied()?;
                let xyz =
                    pbr::transform_direction(&draw.transform, [frame[0], frame[1], frame[2]])?;
                Some([xyz[0], xyz[1], xyz[2], frame[3]])
            });
            polygon.push(MeshVertex {
                cam: camera.to_camera(world),
                world,
                normal,
                uv,
                tangent: tangent_world,
            });
        }
        if mesh.normals.is_empty() {
            let [a, b, c] = [polygon[0].world, polygon[1].world, polygon[2].world];
            let face = normalize3(cross3(sub3(b, a), sub3(c, a))).unwrap_or([0.0, 0.0, 1.0]);
            for vertex in &mut polygon {
                vertex.normal = face;
            }
        }
        polygon = clip_mesh_polygon(&polygon, camera.near, true);
        if polygon.len() < 3 {
            continue;
        }
        polygon = clip_mesh_polygon(&polygon, camera.far, false);
        if polygon.len() < 3 {
            continue;
        }
        let mut screen: Vec<MeshScreenVertex> = Vec::with_capacity(polygon.len());
        for vertex in &polygon {
            let Some((pos, z)) = camera.project(vertex.cam) else {
                return Err(BackendError::Ir(IrError::InvalidOpV2 {
                    op_index,
                    message: "draw_mesh3d projected a vertex to a non-finite screen position"
                        .to_string(),
                }));
            };
            screen.push(MeshScreenVertex {
                pos,
                inv_z: 1.0 / z,
                world: vertex.world,
                normal: vertex.normal,
                uv: vertex.uv,
                tangent: vertex.tangent,
            });
        }
        for index in 1..screen.len() - 1 {
            rasterize_mesh_triangle(
                screen[0],
                screen[index],
                screen[index + 1],
                camera,
                draw,
                lighting,
                shadow_frame,
                opacity,
                opaque,
                hdr_active,
                pool,
                &point_lights,
                &spot_lights,
                velocity,
                canvas,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn rasterize_mesh_triangle(
    v0: MeshScreenVertex,
    v1: MeshScreenVertex,
    v2: MeshScreenVertex,
    camera: &CameraFrame,
    draw: &DrawMesh3DV2,
    lighting: &LightingV2,
    shadow_frame: Option<&ShadowFrame>,
    opacity: f64,
    opaque: bool,
    hdr_active: bool,
    pool: &ResourcePoolV2,
    point_lights: &[pbr::PointLightPbr],
    spot_lights: &[pbr::SpotLightPbr],
    velocity: [f64; 2],
    canvas: &mut Canvas,
) {
    let a = v0;
    let mut b = v1;
    let mut c = v2;
    let mut area = edge(a.pos, b.pos, c.pos);
    if !area.is_finite() || area == 0.0 {
        return;
    }
    if area < 0.0 {
        std::mem::swap(&mut b, &mut c);
        area = -area;
    }
    let min_x = a.pos[0].min(b.pos[0]).min(c.pos[0]);
    let max_x = a.pos[0].max(b.pos[0]).max(c.pos[0]);
    let min_y = a.pos[1].min(b.pos[1]).min(c.pos[1]);
    let max_y = a.pos[1].max(b.pos[1]).max(c.pos[1]);
    let width_f = canvas.width as f64;
    let height_f = canvas.height as f64;
    let x_begin = min_x.floor().max(0.0).min(width_f) as usize;
    let x_end = max_x.ceil().max(0.0).min(width_f) as usize;
    let y_begin = min_y.floor().max(0.0).min(height_f) as usize;
    let y_end = max_y.ceil().max(0.0).min(height_f) as usize;

    for y in y_begin..y_end {
        let py = y as f64 + 0.5;
        for x in x_begin..x_end {
            let p = [x as f64 + 0.5, py];
            let e0 = edge(b.pos, c.pos, p);
            let e1 = edge(c.pos, a.pos, p);
            let e2 = edge(a.pos, b.pos, p);
            if !edge_inside(e0, b.pos, c.pos)
                || !edge_inside(e1, c.pos, a.pos)
                || !edge_inside(e2, a.pos, b.pos)
            {
                continue;
            }
            let w0 = e0 / area;
            let w1 = e1 / area;
            let w2 = e2 / area;
            let denom = w0 * a.inv_z + w1 * b.inv_z + w2 * c.inv_z;
            if !denom.is_finite() || denom <= 0.0 {
                continue;
            }
            let z = 1.0 / denom;
            let world = [
                (w0 * a.inv_z * a.world[0] + w1 * b.inv_z * b.world[0] + w2 * c.inv_z * c.world[0])
                    / denom,
                (w0 * a.inv_z * a.world[1] + w1 * b.inv_z * b.world[1] + w2 * c.inv_z * c.world[1])
                    / denom,
                (w0 * a.inv_z * a.world[2] + w1 * b.inv_z * b.world[2] + w2 * c.inv_z * c.world[2])
                    / denom,
            ];
            let normal = [
                (w0 * a.inv_z * a.normal[0]
                    + w1 * b.inv_z * b.normal[0]
                    + w2 * c.inv_z * c.normal[0])
                    / denom,
                (w0 * a.inv_z * a.normal[1]
                    + w1 * b.inv_z * b.normal[1]
                    + w2 * c.inv_z * c.normal[1])
                    / denom,
                (w0 * a.inv_z * a.normal[2]
                    + w1 * b.inv_z * b.normal[2]
                    + w2 * c.inv_z * c.normal[2])
                    / denom,
            ];
            let uv = match (a.uv, b.uv, c.uv) {
                (Some(ua), Some(ub), Some(uc)) => Some([
                    (w0 * a.inv_z * ua[0] + w1 * b.inv_z * ub[0] + w2 * c.inv_z * uc[0]) / denom,
                    (w0 * a.inv_z * ua[1] + w1 * b.inv_z * ub[1] + w2 * c.inv_z * uc[1]) / denom,
                ]),
                _ => None,
            };
            let tangent = match (a.tangent, b.tangent, c.tangent) {
                (Some(ta), Some(tb), Some(tc)) => Some([
                    (w0 * a.inv_z * ta[0] + w1 * b.inv_z * tb[0] + w2 * c.inv_z * tc[0]) / denom,
                    (w0 * a.inv_z * ta[1] + w1 * b.inv_z * tb[1] + w2 * c.inv_z * tc[1]) / denom,
                    (w0 * a.inv_z * ta[2] + w1 * b.inv_z * tb[2] + w2 * c.inv_z * tc[2]) / denom,
                    if w0 >= w1 && w0 >= w2 {
                        ta[3]
                    } else if w1 >= w2 {
                        tb[3]
                    } else {
                        tc[3]
                    },
                ]),
                _ => None,
            };
            let index = y * canvas.width + x;
            let Some(existing_depth) = canvas.z_buffer.get(index).copied() else {
                continue;
            };
            if draw.depth_test && z > existing_depth + 1e-9 {
                continue;
            }
            let mut shadow_normal = normalize3(normal).unwrap_or([0.0, 1.0, 0.0]);
            let to_camera = sub3(camera.pos, world);
            if dot3(shadow_normal, to_camera) < 0.0 {
                shadow_normal = [-shadow_normal[0], -shadow_normal[1], -shadow_normal[2]];
            }
            let shadow_pos = [
                world[0] + shadow_normal[0] * SHADOW_NORMAL_OFFSET,
                world[1] + shadow_normal[1] * SHADOW_NORMAL_OFFSET,
                world[2] + shadow_normal[2] * SHADOW_NORMAL_OFFSET,
            ];
            let shadow_factor = shadow_frame
                .map(|frame| frame.sample_pcf(shadow_pos, SHADOW_BIAS))
                .unwrap_or(1.0);
            let linear = pbr::shade_pbr_textured_with_local_lights(
                world,
                normal,
                tangent,
                uv,
                camera.pos,
                &draw.material,
                lighting,
                pool,
                shadow_factor,
                point_lights,
                spot_lights,
            );
            let src_linear = [linear[0].max(0.0), linear[1].max(0.0), linear[2].max(0.0)];
            let srgb = [
                linear_to_srgb(src_linear[0]),
                linear_to_srgb(src_linear[1]),
                linear_to_srgb(src_linear[2]),
            ];
            let base = index * 4;
            if let Some(slot) = canvas.velocity.get_mut(index) {
                *slot = velocity;
            }
            if opaque {
                if let Some(slot) = canvas.framebuffer.get_mut(base..base + 4) {
                    slot.copy_from_slice(&[to_u8(srgb[0]), to_u8(srgb[1]), to_u8(srgb[2]), 255]);
                }
                if hdr_active {
                    let layer = canvas.ensure_linear_hdr();
                    if let Some(slot) = layer.get_mut(index) {
                        *slot = [src_linear[0], src_linear[1], src_linear[2], 1.0];
                    }
                }
                if let Some(slot) = canvas.z_buffer.get_mut(index) {
                    *slot = z;
                }
                if let Some(slot) = canvas.depth_out.get_mut(index) {
                    *slot = z;
                }
                continue;
            }
            let Some(dst) = canvas.framebuffer.get(base..base + 4) else {
                continue;
            };
            let dst_a = f64::from(dst[3]) / 255.0;
            let dst_straight = [
                f64::from(dst[0]) / 255.0,
                f64::from(dst[1]) / 255.0,
                f64::from(dst[2]) / 255.0,
            ];
            let out_a = (opacity + dst_a * (1.0 - opacity)).clamp(0.0, 1.0);
            let (out_r, out_g, out_b) = if out_a <= 0.0 {
                (0.0, 0.0, 0.0)
            } else {
                let inv = 1.0 / out_a;
                (
                    ((srgb[0] * opacity + dst_straight[0] * dst_a * (1.0 - opacity)) * inv)
                        .clamp(0.0, 1.0),
                    ((srgb[1] * opacity + dst_straight[1] * dst_a * (1.0 - opacity)) * inv)
                        .clamp(0.0, 1.0),
                    ((srgb[2] * opacity + dst_straight[2] * dst_a * (1.0 - opacity)) * inv)
                        .clamp(0.0, 1.0),
                )
            };
            let pixel = [to_u8(out_r), to_u8(out_g), to_u8(out_b), to_u8(out_a)];
            if let Some(slot) = canvas.framebuffer.get_mut(base..base + 4) {
                slot.copy_from_slice(&pixel);
            }
            if hdr_active {
                let layer = canvas.ensure_linear_hdr();
                if let Some(slot) = layer.get_mut(index) {
                    let dst_hdr = *slot;
                    let inv = 1.0 - opacity;
                    *slot = [
                        src_linear[0] * opacity + dst_hdr[0] * inv,
                        src_linear[1] * opacity + dst_hdr[1] * inv,
                        src_linear[2] * opacity + dst_hdr[2] * inv,
                        (opacity + dst_hdr[3] * inv).clamp(0.0, 1.0),
                    ];
                }
            }
            let current_depth_out = canvas
                .depth_out
                .get(index)
                .copied()
                .unwrap_or(f64::INFINITY);
            if current_depth_out.is_infinite() || z < current_depth_out - 1e-6 {
                if let Some(slot) = canvas.depth_out.get_mut(index) {
                    *slot = z;
                }
            }
        }
    }
}

fn matte_value(matte: MatteMode, straight: [f64; 3], alpha: f64) -> f64 {
    let luma = 0.2126 * straight[0] + 0.7152 * straight[1] + 0.0722 * straight[2];
    match matte {
        MatteMode::Alpha => alpha,
        MatteMode::Luminance => luma * alpha,
        MatteMode::AlphaInverted => 1.0 - alpha,
        MatteMode::LuminanceInverted => (1.0 - luma) * alpha,
    }
}

fn composite_target_canvas(
    dst_canvas: &mut Canvas,
    src_canvas: &Canvas,
    blend: BlendMode,
    opacity: u8,
    matte: MatteMode,
) {
    let opacity_f = f64::from(opacity) / 255.0;
    dst_canvas.clear_linear_hdr();
    for (index, (dst_pixel, src_pixel)) in dst_canvas
        .framebuffer
        .chunks_exact_mut(4)
        .zip(src_canvas.framebuffer.chunks_exact(4))
        .enumerate()
    {
        let src_a = f64::from(src_pixel[3]) / 255.0;
        let src_straight = [
            f64::from(src_pixel[0]) / 255.0,
            f64::from(src_pixel[1]) / 255.0,
            f64::from(src_pixel[2]) / 255.0,
        ];
        let matte_factor = matte_value(matte, src_straight, src_a);
        let src_eff_a = (opacity_f * matte_factor).clamp(0.0, 1.0);
        if src_eff_a <= 0.0 {
            continue;
        }
        let dst_a = f64::from(dst_pixel[3]) / 255.0;
        let dst_straight = [
            f64::from(dst_pixel[0]) / 255.0,
            f64::from(dst_pixel[1]) / 255.0,
            f64::from(dst_pixel[2]) / 255.0,
        ];
        let dst_premul = [
            dst_straight[0] * dst_a,
            dst_straight[1] * dst_a,
            dst_straight[2] * dst_a,
        ];
        let (out_premul, out_a) = if opaque_like(blend) {
            let mut out = [0.0_f64; 3];
            for channel in 0..3 {
                let blended = blend_channel(blend, src_straight[channel], dst_straight[channel]);
                out[channel] = src_eff_a * (1.0 - dst_a) * src_straight[channel]
                    + src_eff_a * dst_a * blended
                    + (1.0 - src_eff_a) * dst_premul[channel];
            }
            let out_a = (src_eff_a + dst_a * (1.0 - src_eff_a)).clamp(0.0, 1.0);
            (out, out_a)
        } else {
            coalesce_porter_duff(
                blend,
                [
                    src_straight[0] * src_eff_a,
                    src_straight[1] * src_eff_a,
                    src_straight[2] * src_eff_a,
                ],
                src_eff_a,
                dst_premul,
                dst_a,
            )
        };
        let (out_r, out_g, out_b) = if out_a <= 0.0 {
            (0.0, 0.0, 0.0)
        } else {
            let inv = 1.0 / out_a;
            (
                (out_premul[0] * inv).clamp(0.0, 1.0),
                (out_premul[1] * inv).clamp(0.0, 1.0),
                (out_premul[2] * inv).clamp(0.0, 1.0),
            )
        };
        dst_pixel.copy_from_slice(&[
            to_u8(out_r),
            to_u8(out_g),
            to_u8(out_b),
            to_u8(out_a.clamp(0.0, 1.0)),
        ]);
        let dst_vel = dst_canvas.velocity[index];
        let src_vel = src_canvas.velocity[index];
        dst_canvas.velocity[index] = [
            dst_vel[0] * (1.0 - src_eff_a) + src_vel[0] * src_eff_a,
            dst_vel[1] * (1.0 - src_eff_a) + src_vel[1] * src_eff_a,
        ];
    }
}

fn opaque_like(blend: BlendMode) -> bool {
    matches!(
        blend,
        BlendMode::SrcOver
            | BlendMode::Multiply
            | BlendMode::Screen
            | BlendMode::Overlay
            | BlendMode::Difference
            | BlendMode::Add
    )
}

fn blend_channel(mode: BlendMode, src: f64, dst: f64) -> f64 {
    match mode {
        BlendMode::SrcOver => src,
        BlendMode::Multiply => src * dst,
        BlendMode::Screen => 1.0 - (1.0 - src) * (1.0 - dst),
        BlendMode::Add => (src + dst).min(1.0),
        BlendMode::Overlay => {
            if dst < 0.5 {
                2.0 * src * dst
            } else {
                1.0 - 2.0 * (1.0 - src) * (1.0 - dst)
            }
        }
        BlendMode::Difference => (src - dst).abs(),
        BlendMode::SrcIn | BlendMode::SrcOut | BlendMode::DstIn => src,
    }
}

fn coalesce_porter_duff(
    mode: BlendMode,
    src_premul: [f64; 3],
    src_a: f64,
    dst_premul: [f64; 3],
    dst_a: f64,
) -> ([f64; 3], f64) {
    match mode {
        BlendMode::SrcIn => (
            [
                src_premul[0] * dst_a,
                src_premul[1] * dst_a,
                src_premul[2] * dst_a,
            ],
            src_a * dst_a,
        ),
        BlendMode::SrcOut => (
            [
                src_premul[0] * (1.0 - dst_a),
                src_premul[1] * (1.0 - dst_a),
                src_premul[2] * (1.0 - dst_a),
            ],
            src_a * (1.0 - dst_a),
        ),
        BlendMode::DstIn => (
            [
                dst_premul[0] * src_a,
                dst_premul[1] * src_a,
                dst_premul[2] * src_a,
            ],
            dst_a * src_a,
        ),
        _ => (src_premul, src_a),
    }
}

fn edge(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn edge_inside(value: f64, from: [f64; 2], to: [f64; 2]) -> bool {
    value > 0.0 || (value == 0.0 && is_top_left(from, to))
}

fn is_top_left(from: [f64; 2], to: [f64; 2]) -> bool {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    dy < 0.0 || (dy == 0.0 && dx > 0.0)
}

fn shade(draw: &QuadDraw<'_>, uv: [f64; 2]) -> [f64; 4] {
    let quad = draw.quad;
    let tint_r = f64::from(quad.tint[0]) / 255.0;
    let tint_g = f64::from(quad.tint[1]) / 255.0;
    let tint_b = f64::from(quad.tint[2]) / 255.0;
    let tint_a = f64::from(quad.tint[3]) / 255.0;
    let opacity = f64::from(quad.opacity) / 255.0;
    let (r, g, b, alpha) = match draw.texture {
        Some(texture) => {
            let sample = sample_texture(texture, uv);
            (
                sample[0] * tint_r,
                sample[1] * tint_g,
                sample[2] * tint_b,
                sample[3] * tint_a * opacity,
            )
        }
        None => (tint_r, tint_g, tint_b, tint_a * opacity),
    };
    let masked_alpha = match draw.mask {
        Some(mask_texture) => {
            let sample = sample_texture(mask_texture, uv);
            let luma = 0.2126 * sample[0] + 0.7152 * sample[1] + 0.0722 * sample[2];
            let factor = match quad.mask_mode {
                MaskMode::Alpha => sample[3],
                MaskMode::Luminance => luma,
                MaskMode::AlphaInverted => 1.0 - sample[3],
                MaskMode::LuminanceInverted => 1.0 - luma,
            };
            alpha * factor
        }
        None => alpha,
    };
    [r, g, b, masked_alpha]
}

fn sample_texture(texture: &TextureV2, uv: [f64; 2]) -> [f64; 4] {
    let width = texture.width as usize;
    let height = texture.height as usize;
    if width == 0 || height == 0 {
        return [0.0; 4];
    }
    let x = uv[0] * width as f64 - 0.5;
    let y = uv[1] * height as f64 - 0.5;
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let x0_i = x0 as i64;
    let y0_i = y0 as i64;
    let max_x = i64::from(texture.width) - 1;
    let max_y = i64::from(texture.height) - 1;
    let fetch = |ix: i64, iy: i64| -> [f64; 4] {
        let cx = ix.clamp(0, max_x) as usize;
        let cy = iy.clamp(0, max_y) as usize;
        let base = (cy * width + cx) * 4;
        match texture.pixels.get(base..base + 4) {
            Some(pixel) => [
                f64::from(pixel[0]) / 255.0,
                f64::from(pixel[1]) / 255.0,
                f64::from(pixel[2]) / 255.0,
                f64::from(pixel[3]) / 255.0,
            ],
            None => [0.0; 4],
        }
    };
    let c00 = fetch(x0_i, y0_i);
    let c10 = fetch(x0_i + 1, y0_i);
    let c01 = fetch(x0_i, y0_i + 1);
    let c11 = fetch(x0_i + 1, y0_i + 1);
    let mut out = [0.0; 4];
    for channel in 0..4 {
        let top = c00[channel] + (c10[channel] - c00[channel]) * fx;
        let bottom = c01[channel] + (c11[channel] - c01[channel]) * fx;
        out[channel] = top + (bottom - top) * fy;
    }
    out
}

fn to_u8(value: f64) -> u8 {
    let clamped = value.clamp(0.0, 1.0);
    (clamped * 255.0).round() as u8
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let length = dot3(a, a).sqrt();
    if !length.is_finite() || length <= 1.0e-12 {
        return None;
    }
    Some([a[0] / length, a[1] / length, a[2] / length])
}
