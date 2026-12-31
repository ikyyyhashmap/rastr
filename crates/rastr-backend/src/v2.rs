//! Pure safe Rust CPU executor for IR v0.2 frame programs.
//!
//! The executor is dumb and stateless across frames: it receives one
//! self-contained [`ProgramV2`] plus its [`ResourcePoolV2`], validates both, and
//! applies undrawn instructions in order to a freshly allocated RGBA8
//! framebuffer with a `f64` depth buffer.
//!
//! Supported instructions in the v0.2 vertical slice:
//! - `Clear`, `FillSpan`, `BlitRect`, `BlitPixels`
//! - `SetCamera` (true pinhole `focal = cos_half / sin_half`)
//! - `DrawQuad3D` (perspective-correct solid/textured quad, depth test,
//!   Porter-Duff source-over blending)
//!
//! Composite/target instructions return an explicit
//! [`BackendError::UnsupportedV2Op`] error instead of silently doing nothing.

use crate::BackendError;
use rastr_ir::v2::{
    CameraV2, DrawQuad3DV2, MaskMode, OpV2, PixelFormat, ProgramV2, ResourcePoolV2, TextureV2,
};
use rastr_ir::{FrameHeader, IrError};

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

    let mut canvas = Canvas {
        framebuffer: vec![0_u8; total_bytes],
        depth: vec![f64::INFINITY; pixels],
        width,
        height,
    };
    let mut camera: Option<CameraFrame> = None;

    for (op_index, op) in program.ops.iter().enumerate() {
        match op {
            OpV2::Clear { rgb } => {
                for pixel in canvas.framebuffer.chunks_exact_mut(4) {
                    pixel.copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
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
                    }
                }
            }
            OpV2::SetCamera(cam) => {
                camera = Some(CameraFrame::from_camera(cam, width, height)?);
            }
            OpV2::DrawQuad3D(quad) => {
                let Some(active_camera) = camera.as_ref() else {
                    return Err(BackendError::MissingCamera { op_index });
                };
                if quad.blend != rastr_ir::v2::BlendMode::SrcOver {
                    return Err(BackendError::UnsupportedBlendMode {
                        op_index,
                        mode: quad.blend.token(),
                    });
                }
                let texture = match quad.texture {
                    Some(texture_id) => {
                        let texture =
                            pool.texture(texture_id)
                                .ok_or(BackendError::UnknownTexture {
                                    op_index,
                                    texture_id,
                                })?;
                        if texture.format != PixelFormat::Rgba8Unorm {
                            return Err(BackendError::UnsupportedTextureFormat {
                                op_index,
                                texture_id,
                            });
                        }
                        Some(texture)
                    }
                    None => None,
                };
                let mask = match quad.mask {
                    Some(mask_id) => {
                        let mask = pool.texture(mask_id).ok_or(BackendError::UnknownTexture {
                            op_index,
                            texture_id: mask_id,
                        })?;
                        if mask.format != PixelFormat::Rgba8Unorm {
                            return Err(BackendError::UnsupportedTextureFormat {
                                op_index,
                                texture_id: mask_id,
                            });
                        }
                        Some(mask)
                    }
                    None => None,
                };
                draw_quad(op_index, active_camera, quad, texture, mask, &mut canvas)?;
            }
            OpV2::CompositeTarget { .. } => {
                return Err(BackendError::UnsupportedV2Op {
                    op_index,
                    op: "composite_target",
                });
            }
            OpV2::PushTarget => {
                return Err(BackendError::UnsupportedV2Op {
                    op_index,
                    op: "push_target",
                });
            }
            OpV2::PopTarget => {
                return Err(BackendError::UnsupportedV2Op {
                    op_index,
                    op: "pop_target",
                });
            }
        }
    }

    Ok(canvas.framebuffer)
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

struct Canvas {
    framebuffer: Vec<u8>,
    depth: Vec<f64>,
    width: usize,
    height: usize,
}

pub(crate) struct CameraFrame {
    pos: [f64; 3],
    right: [f64; 3],
    true_up: [f64; 3],
    forward: [f64; 3],
    focal: f64,
    near: f64,
    far: f64,
    width: usize,
    height: usize,
    aspect: f64,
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
        op_index: usize,
    ) -> Result<Vec<[GpuVertex; 3]>, BackendError> {
        let mut polygon: Vec<QuadVertex> = corners
            .iter()
            .enumerate()
            .map(|(index, &corner)| QuadVertex {
                cam: self.to_camera(corner),
                uv: QUAD_UVS[index],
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
            });
        }
        let mut triangles = Vec::with_capacity(vertices.len() - 2);
        for index in 1..vertices.len() - 1 {
            triangles.push([vertices[0], vertices[index], vertices[index + 1]]);
        }
        Ok(triangles)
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
}

#[derive(Clone, Copy)]
struct QuadVertex {
    cam: [f64; 3],
    uv: [f64; 2],
}

#[derive(Clone, Copy)]
struct ScreenVertex {
    pos: [f64; 2],
    inv_z: f64,
    uv: [f64; 2],
}

struct QuadDraw<'a> {
    quad: &'a DrawQuad3DV2,
    texture: Option<&'a TextureV2>,
    mask: Option<&'a TextureV2>,
}

fn draw_quad(
    op_index: usize,
    camera: &CameraFrame,
    quad: &DrawQuad3DV2,
    texture: Option<&TextureV2>,
    mask: Option<&TextureV2>,
    canvas: &mut Canvas,
) -> Result<(), BackendError> {
    let mut polygon: Vec<QuadVertex> = quad
        .corners
        .iter()
        .enumerate()
        .map(|(index, &corner)| QuadVertex {
            cam: camera.to_camera(corner),
            uv: QUAD_UVS[index],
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
        });
    }
    let draw = QuadDraw {
        quad,
        texture,
        mask,
    };
    for index in 1..screen.len() - 1 {
        rasterize_triangle(screen[0], screen[index], screen[index + 1], &draw, canvas);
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
    }
}

fn rasterize_triangle(
    v0: ScreenVertex,
    v1: ScreenVertex,
    v2: ScreenVertex,
    draw: &QuadDraw<'_>,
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
            let index = y * canvas.width + x;
            let Some(existing_depth) = canvas.depth.get(index).copied() else {
                continue;
            };
            if z > existing_depth {
                continue;
            }
            let color = shade(draw, [u, v]);
            let source_alpha = color[3];
            if source_alpha <= 0.0 {
                continue;
            }
            let base = index * 4;
            let Some(dst) = canvas.framebuffer.get(base..base + 4) else {
                continue;
            };
            let dst_r = f64::from(dst[0]) / 255.0;
            let dst_g = f64::from(dst[1]) / 255.0;
            let dst_b = f64::from(dst[2]) / 255.0;
            let dst_a = f64::from(dst[3]) / 255.0;
            let out_a = source_alpha + dst_a * (1.0 - source_alpha);
            let (out_r, out_g, out_b, out_a) = if out_a <= 0.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let inv_out_a = 1.0 / out_a;
                (
                    (color[0] * source_alpha + dst_r * dst_a * (1.0 - source_alpha)) * inv_out_a,
                    (color[1] * source_alpha + dst_g * dst_a * (1.0 - source_alpha)) * inv_out_a,
                    (color[2] * source_alpha + dst_b * dst_a * (1.0 - source_alpha)) * inv_out_a,
                    out_a,
                )
            };
            let pixel = [to_u8(out_r), to_u8(out_g), to_u8(out_b), to_u8(out_a)];
            if let Some(slot) = canvas.framebuffer.get_mut(base..base + 4) {
                slot.copy_from_slice(&pixel);
            }
            if let Some(depth_slot) = canvas.depth.get_mut(index) {
                *depth_slot = z;
            }
        }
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
            let factor = match quad.mask_mode {
                MaskMode::Alpha => sample[3],
                MaskMode::Luminance => 0.2126 * sample[0] + 0.7152 * sample[1] + 0.0722 * sample[2],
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
