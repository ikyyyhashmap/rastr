//! Optional safe-`wgpu` GPU executor for IR v0.2 frame programs.
//!
//! This backend is feature-gated behind `--features gpu` (off by default),
//! contains zero `unsafe` code, and leaves the CPU [`execute_frame_v2`]
//! executor as the bit-exact golden reference. It executes the v0.2 vertical
//! slice instructions `Clear`, `SetCamera`, and `DrawQuad3D` on the host GPU
//! (headless offscreen render target); other instructions fail loudly with
//! [`BackendError::UnsupportedV2Op`] rather than silently succeeding.
//!
//! Rendering uses a premultiplied `Rgba8Unorm` target with `One` /
//! `OneMinusSrcAlpha` blending and a `Depth32Float` depth buffer, then
//! un-premultiplies the readback to match the CPU executor's straight-alpha
//! RGBA8 output.

use crate::BackendError;
use crate::v2::CameraFrame;
use rastr_ir::v2::{MaskMode, OpV2, PixelFormat, ProgramV2, ResourcePoolV2, TextureV2};
use std::collections::BTreeMap;

const SHADER: &str = r#"
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) params: vec4<f32>,
};

@vertex
fn vs_main(
    @location(0) clip: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) params: vec4<f32>,
) -> VsOut {
    var out: VsOut;
    out.position = clip;
    out.uv = uv;
    out.tint = tint;
    out.params = params;
    return out;
}

@group(0) @binding(0) var t_tex: texture_2d<f32>;
@group(0) @binding(1) var t_mask: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_tex, tex_sampler, in.uv);
    let tint = in.tint;
    let opacity = in.params.x;
    let has_mask = in.params.z;
    let mask_mode = in.params.w;
    var alpha = tex.a * tint.a * opacity;
    if (has_mask > 0.5) {
        let mask_sample = textureSample(t_mask, tex_sampler, in.uv);
        let luminance = 0.2126 * mask_sample.r + 0.7152 * mask_sample.g + 0.0722 * mask_sample.b;
        let factor = select(mask_sample.a, luminance, mask_mode > 0.5);
        alpha = alpha * factor;
    }
    let straight_rgb = tex.rgb * tint.rgb;
    return vec4<f32>(straight_rgb * alpha, alpha);
}
"#;

/// Reports the wgpu adapters visible to this host as deterministic text.
///
/// Returns an explicit [`BackendError::Gpu`] error when no adapter is
/// available (for example when the Vulkan/EGL driver stack or ICD is not
/// installed).
pub fn probe_gpu_adapter() -> Result<String, BackendError> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapters = instance.enumerate_adapters(wgpu::Backends::all());
    if adapters.is_empty() {
        return Err(BackendError::Gpu(
            "wgpu enumerated zero adapters (check Vulkan ICD / Mesa/EGL/GLES driver packages)"
                .to_string(),
        ));
    }
    let mut out = String::new();
    for adapter in adapters {
        let info = adapter.get_info();
        out.push_str(&format!(
            "backend={:?} name={} vendor=0x{:04x} device=0x{:04x} device_type={:?} driver={} driver_info={}\n",
            info.backend,
            info.name,
            info.vendor,
            info.device,
            info.device_type,
            info.driver,
            info.driver_info
        ));
    }
    Ok(out)
}

fn create_device() -> Result<(wgpu::Device, wgpu::Queue), BackendError> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| {
        BackendError::Gpu(
            "no wgpu adapter available (Vulkan ICD / EGL/GLES driver package may be missing)"
                .to_string(),
        )
    })?;
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("rastr-backend-v2-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            memory_hints: wgpu::MemoryHints::default(),
        },
        None,
    ))
    .map_err(|error| BackendError::Gpu(format!("request_device failed: {error}")))?;
    Ok((device, queue))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuVertex {
    clip: [f32; 4],
    uv: [f32; 2],
    tint: [f32; 4],
    params: [f32; 4],
}

fn push_vertex_bytes(out: &mut Vec<u8>, vertex: GpuVertex) {
    for value in vertex.clip {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.uv {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.tint {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.params {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

/// Executes a validated v0.2 frame program on the host GPU via `wgpu`.
///
/// Returns a packed straight-alpha RGBA8 framebuffer (`width * height * 4`
/// bytes) matching the CPU executor's layout. Only `Clear`, `SetCamera`, and
/// `DrawQuad3D` (source-over, `Rgba8Unorm` textures) are implemented; any
/// other instruction returns an explicit [`BackendError::UnsupportedV2Op`].
pub fn execute_frame_v2_gpu(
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
    if width == 0 || height == 0 {
        return Err(BackendError::FramebufferOverflow {
            width: header.width,
            height: header.height,
        });
    }
    let pixels = header.pixel_count()?;
    let total_bytes = pixels
        .checked_mul(4)
        .ok_or(BackendError::FramebufferOverflow {
            width: header.width,
            height: header.height,
        })?;

    // Validate all operations that the GPU path cannot execute before doing any
    // GPU setup, preserving the CPU path's explicit-error behavior.
    for (op_index, op) in program.ops.iter().enumerate() {
        match op {
            OpV2::Clear { .. } | OpV2::SetCamera(_) | OpV2::DrawQuad3D(_) => {}
            OpV2::FillSpan { .. } => {
                return Err(BackendError::UnsupportedV2Op {
                    op_index,
                    op: "fill_span (gpu backend)",
                });
            }
            OpV2::BlitRect { .. } => {
                return Err(BackendError::UnsupportedV2Op {
                    op_index,
                    op: "blit_rect (gpu backend)",
                });
            }
            OpV2::BlitPixels { .. } => {
                return Err(BackendError::UnsupportedV2Op {
                    op_index,
                    op: "blit_pixels (gpu backend)",
                });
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

    let (device, queue) = create_device()?;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rastr-v2-gpu-shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("rastr-v2-gpu-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("rastr-v2-gpu-layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let vertex_attributes = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 16,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 24,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 40,
            shader_location: 3,
        },
    ];
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: 56,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attributes,
    };
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("rastr-v2-gpu-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[vertex_layout],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    });

    let color_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rastr-v2-gpu-color"),
        size: wgpu::Extent3d {
            width: header.width,
            height: header.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rastr-v2-gpu-depth"),
        size: wgpu::Extent3d {
            width: header.width,
            height: header.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("rastr-v2-gpu-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        lod_min_clamp: 0.0,
        lod_max_clamp: 0.0,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None,
    });

    let mut texture_views: BTreeMap<u32, wgpu::TextureView> = BTreeMap::new();
    for texture in &pool.textures {
        texture_views.insert(
            texture.id,
            create_pool_texture_view(&device, &queue, texture)?,
        );
    }
    // 1x1 opaque white fallback used when a quad has no texture or mask.
    let white_view = create_white_view(&device, &queue);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("rastr-v2-gpu-encoder"),
    });
    let mut camera: Option<CameraFrame> = None;
    let mut first_draw = true;

    for (op_index, op) in program.ops.iter().enumerate() {
        match op {
            OpV2::Clear { rgb } => {
                let color = wgpu::Color {
                    r: f64::from(rgb[0]) / 255.0,
                    g: f64::from(rgb[1]) / 255.0,
                    b: f64::from(rgb[2]) / 255.0,
                    a: 1.0,
                };
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("rastr-v2-gpu-clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(color),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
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
                let texture_view = match quad.texture {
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
                        texture_views
                            .get(&texture_id)
                            .ok_or(BackendError::UnknownTexture {
                                op_index,
                                texture_id,
                            })?
                    }
                    None => &white_view,
                };
                let mask_view = match quad.mask {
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
                        texture_views
                            .get(&mask_id)
                            .ok_or(BackendError::UnknownTexture {
                                op_index,
                                texture_id: mask_id,
                            })?
                    }
                    None => &white_view,
                };
                let triangles = active_camera.gpu_triangles(quad.corners, op_index)?;
                if triangles.is_empty() {
                    continue;
                }
                let tint = [
                    f32::from(quad.tint[0]) / 255.0,
                    f32::from(quad.tint[1]) / 255.0,
                    f32::from(quad.tint[2]) / 255.0,
                    f32::from(quad.tint[3]) / 255.0,
                ];
                let params = [
                    f32::from(quad.opacity) / 255.0,
                    if quad.texture.is_some() { 1.0 } else { 0.0 },
                    if quad.mask.is_some() { 1.0 } else { 0.0 },
                    if quad.mask_mode == MaskMode::Luminance {
                        1.0
                    } else {
                        0.0
                    },
                ];
                let mut vertex_bytes = Vec::with_capacity(triangles.len() * 3 * 56);
                for triangle in &triangles {
                    for vertex in triangle {
                        push_vertex_bytes(
                            &mut vertex_bytes,
                            GpuVertex {
                                clip: vertex.clip,
                                uv: vertex.uv,
                                tint,
                                params,
                            },
                        );
                    }
                }
                let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rastr-v2-gpu-vertices"),
                    size: vertex_bytes.len() as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&vertex_buffer, 0, &vertex_bytes);
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rastr-v2-gpu-bind-group"),
                    layout: &bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(texture_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(mask_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                });
                let depth_load = if first_draw {
                    first_draw = false;
                    wgpu::LoadOp::Clear(1.0)
                } else {
                    wgpu::LoadOp::Load
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("rastr-v2-gpu-draw"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: depth_load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                let vertex_count = u32::try_from(triangles.len() * 3).map_err(|_| {
                    BackendError::Gpu(format!("op {op_index}: vertex count overflow"))
                })?;
                pass.draw(0..vertex_count, 0..1);
            }
            OpV2::FillSpan { .. }
            | OpV2::BlitRect { .. }
            | OpV2::BlitPixels { .. }
            | OpV2::CompositeTarget { .. }
            | OpV2::PushTarget
            | OpV2::PopTarget => {
                return Err(BackendError::UnsupportedV2Op {
                    op_index,
                    op: "unsupported_operation",
                });
            }
        }
    }

    let unpadded_bytes_per_row = width
        .checked_mul(4)
        .ok_or(BackendError::FramebufferOverflow {
            width: header.width,
            height: header.height,
        })?;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(256) * 256;
    let readback_size =
        padded_bytes_per_row
            .checked_mul(height)
            .ok_or(BackendError::FramebufferOverflow {
                width: header.width,
                height: header.height,
            })?;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rastr-v2-gpu-readback"),
        size: readback_size as wgpu::BufferAddress,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row as u32),
                rows_per_image: Some(header.height),
            },
        },
        wgpu::Extent3d {
            width: header.width,
            height: header.height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device.poll(wgpu::Maintain::Wait);
    let map_result = receiver
        .recv()
        .map_err(|_| BackendError::Gpu("readback map callback was dropped".to_string()))?;
    map_result.map_err(|error| BackendError::Gpu(format!("readback map failed: {error}")))?;
    let mapped = slice.get_mapped_range();
    let mut framebuffer = vec![0_u8; total_bytes];
    for y in 0..height {
        let src_row =
            &mapped[y * padded_bytes_per_row..y * padded_bytes_per_row + unpadded_bytes_per_row];
        let dst_row =
            &mut framebuffer[y * unpadded_bytes_per_row..(y + 1) * unpadded_bytes_per_row];
        for (src_pixel, dst_pixel) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
            let alpha = src_pixel[3];
            if alpha == 0 {
                dst_pixel.fill(0);
            } else if alpha == 255 {
                dst_pixel.copy_from_slice(src_pixel);
            } else {
                let alpha_f = f64::from(alpha) / 255.0;
                for channel in 0..3 {
                    let premultiplied = f64::from(src_pixel[channel]) / 255.0;
                    let straight = (premultiplied / alpha_f).clamp(0.0, 1.0);
                    dst_pixel[channel] = (straight * 255.0).round() as u8;
                }
                dst_pixel[3] = alpha;
            }
        }
    }
    drop(mapped);
    readback.unmap();
    Ok(framebuffer)
}

fn create_pool_texture_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &TextureV2,
) -> Result<wgpu::TextureView, BackendError> {
    let width = usize::try_from(texture.width).map_err(|_| {
        BackendError::Gpu(format!("texture {} width does not fit usize", texture.id))
    })?;
    let height = usize::try_from(texture.height).map_err(|_| {
        BackendError::Gpu(format!("texture {} height does not fit usize", texture.id))
    })?;
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| BackendError::Gpu(format!("texture {} byte size overflow", texture.id)))?;
    if width == 0 || height == 0 || texture.pixels.len() != expected {
        return Err(BackendError::Gpu(format!(
            "texture {} has {} bytes, expected {expected} for {width}x{height} RGBA8",
            texture.id,
            texture.pixels.len()
        )));
    }
    let gpu_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rastr-v2-gpu-pool-texture"),
        size: wgpu::Extent3d {
            width: texture.width,
            height: texture.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &gpu_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &texture.pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some((width * 4) as u32),
            rows_per_image: Some(height as u32),
        },
        wgpu::Extent3d {
            width: texture.width,
            height: texture.height,
            depth_or_array_layers: 1,
        },
    );
    Ok(gpu_texture.create_view(&wgpu::TextureViewDescriptor::default()))
}

fn create_white_view(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let gpu_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rastr-v2-gpu-white"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let white = [255_u8; 4];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &gpu_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &white,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    gpu_texture.create_view(&wgpu::TextureViewDescriptor::default())
}
