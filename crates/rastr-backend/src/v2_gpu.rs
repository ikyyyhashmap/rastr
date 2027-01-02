//! Optional safe-`wgpu` GPU executor for IR v0.2 frame programs.
//!
//! This backend is feature-gated behind `--features gpu` (off by default),
//! contains zero `unsafe` code, and leaves the CPU [`crate::execute_frame_v2`]
//! executor as the bit-exact golden reference.
//!
//! [`GpuExecutorV2`] is persistent: it owns one `wgpu` device/queue, caches
//! pipelines, render-target scratch textures, the vertex/uniform arenas, and
//! uploaded content-addressed textures by SHA-256 across frames.

use crate::BackendError;
use crate::aov::{AovBuffersV2, AovPassV2};
use crate::pbr;
use crate::v2::{CameraFrame, GpuMeshVertex};
use crate::v2_gpu_wgsl as wgsl;
use rastr_ir::FrameHeader;
use rastr_ir::color::WorkingSpace;
use rastr_ir::lut::LutInterpolation;
use rastr_ir::post::srgb_rgb_to_linear;
use rastr_ir::v2::{
    BlendMode, CurveLutV2, DrawCustom3DV2, DrawMesh3DInstancedV2, HueCurveLutV2, LightingV2,
    Lut3DV2, MAX_TARGET_DEPTH, MaskMode, MeshV2, OpV2, PbrMaterialV2, PostOpV2, ProgramV2,
    ResourcePoolV2, ShaderV2, TextureV2, ToneMapMode,
};
use std::collections::HashMap;

const DEPTH_BACKGROUND_F16: f64 = 65504.0;
const UNIFORM_ALIGNMENT: u64 = 256;

#[derive(Clone)]
struct CachedTex {
    view: wgpu::TextureView,
    opaque: bool,
}

#[derive(Clone)]
struct ScratchTex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum DepthMode {
    Off,
    TestNoWrite,
    TestWrite,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum QuadKind {
    SrcOver,
    CustomBlend,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GradingKind {
    ColorGrade,
    Lut3D,
    Curves,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct QuadPipelineKey {
    kind: QuadKind,
    depth: DepthMode,
}

struct QuadJob {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    first_vertex: u32,
    vertex_count: u32,
}

fn push_mesh_vertex_bytes(out: &mut Vec<u8>, vertex: GpuMeshVertex) {
    for value in vertex.clip {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.world {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.normal {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.uv {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.tangent {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MeshInstVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tangent: [f32; 4],
}

fn push_mesh_inst_vertex_bytes(out: &mut Vec<u8>, vertex: MeshInstVertex) {
    for value in vertex.pos {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.normal {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.uv {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in vertex.tangent {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn build_instanced_mesh_vertex_bytes(
    mesh: &MeshV2,
    op_index: usize,
) -> Result<(Vec<u8>, u32), BackendError> {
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
    let tangents = pbr::compute_mesh_tangents(mesh);
    let mut out = Vec::with_capacity(mesh.indices.len() * 48);
    let mut vertex_count: u32 = 0;
    for triangle in mesh.indices.chunks_exact(3) {
        let mut positions = [[0.0_f64; 3]; 3];
        let mut normals = [[0.0_f64; 3]; 3];
        for (corner, &index) in triangle.iter().enumerate() {
            let vertex_index = index as usize;
            let vertex =
                mesh.vertices
                    .get(vertex_index)
                    .copied()
                    .ok_or_else(|| BackendError::V2State {
                        op_index,
                        message: format!("mesh {} index {index} out of range", mesh.id),
                    })?;
            positions[corner] = vertex;
            normals[corner] = if mesh.normals.is_empty() {
                [0.0, 0.0, 0.0]
            } else {
                mesh.normals
                    .get(vertex_index)
                    .copied()
                    .ok_or_else(|| BackendError::V2State {
                        op_index,
                        message: format!("mesh {} normal index {index} out of range", mesh.id),
                    })?
            };
        }
        if mesh.normals.is_empty() {
            let e1 = [
                positions[1][0] - positions[0][0],
                positions[1][1] - positions[0][1],
                positions[1][2] - positions[0][2],
            ];
            let e2 = [
                positions[2][0] - positions[0][0],
                positions[2][1] - positions[0][1],
                positions[2][2] - positions[0][2],
            ];
            let cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let len_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
            let face = if len_sq > 1.0e-24 && len_sq.is_finite() {
                let inv = 1.0 / len_sq.sqrt();
                [cross[0] * inv, cross[1] * inv, cross[2] * inv]
            } else {
                [0.0, 0.0, 1.0]
            };
            normals = [face, face, face];
        }
        for (corner, &index) in triangle.iter().enumerate() {
            let vertex_index = index as usize;
            let uv = mesh
                .texcoords
                .get(vertex_index)
                .copied()
                .unwrap_or([0.0, 0.0]);
            let tangent = tangents
                .get(vertex_index)
                .copied()
                .unwrap_or([1.0, 0.0, 0.0, 1.0]);
            push_mesh_inst_vertex_bytes(
                &mut out,
                MeshInstVertex {
                    pos: [
                        positions[corner][0] as f32,
                        positions[corner][1] as f32,
                        positions[corner][2] as f32,
                    ],
                    normal: [
                        normals[corner][0] as f32,
                        normals[corner][1] as f32,
                        normals[corner][2] as f32,
                    ],
                    uv: [uv[0] as f32, uv[1] as f32],
                    tangent: [
                        tangent[0] as f32,
                        tangent[1] as f32,
                        tangent[2] as f32,
                        tangent[3] as f32,
                    ],
                },
            );
            vertex_count = vertex_count.saturating_add(1);
        }
    }
    Ok((out, vertex_count))
}

fn push_instance_record_bytes(
    out: &mut Vec<u8>,
    transform: &[[f64; 4]; 4],
    tint: [f64; 4],
    op_index: usize,
) -> Result<(), BackendError> {
    let normal_matrix = pbr::normal_matrix(transform).ok_or_else(|| BackendError::V2State {
        op_index,
        message: "draw_mesh3d_instanced transform upper-left 3x3 block is singular".to_string(),
    })?;
    // Column-major world matrix (m0..m3).
    for col in 0..4_usize {
        for row in transform.iter() {
            out.extend_from_slice(&(row[col] as f32).to_le_bytes());
        }
    }
    // Rows of the inverse-transpose normal matrix (w padded 0).
    for row in &normal_matrix {
        for value in row {
            out.extend_from_slice(&(*value as f32).to_le_bytes());
        }
        out.extend_from_slice(&0.0_f32.to_le_bytes());
    }
    for value in tint {
        out.extend_from_slice(&(value as f32).to_le_bytes());
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MeshUniforms {
    base_color: [f32; 4],
    emissive: [f32; 4],
    camera_pos: [f32; 4],
    ambient: [f32; 4],
    dir_dir: [f32; 4],
    dir_color: [f32; 4],
    basis_right: [f32; 4],
    basis_up: [f32; 4],
    basis_fwd: [f32; 4],
    bounds: [f32; 4],
    tex_flags: [f32; 4],
    env_params: [f32; 4],
    light_counts: [f32; 4],
    mesh_velocity: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    cam_params: [f32; 4],
    point_lights: [[f32; 4]; 64],
    spot_lights: [[f32; 4]; 128],
}

#[derive(Clone)]
struct CachedEnv {
    irradiance: wgpu::TextureView,
    prefilter: wgpu::TextureView,
    brdf: wgpu::TextureView,
}

struct AccumState {
    samples: u32,
    count: u32,
    background_linear: [f32; 3],
    hdr_front: usize,
    depth_front: usize,
    velocity_front: usize,
}

struct UniformArena {
    buffer: wgpu::Buffer,
    capacity: u64,
    used: u64,
    retired: Vec<wgpu::Buffer>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuVertex {
    clip: [f32; 4],
    uv: [f32; 2],
    tint: [f32; 4],
    params: [f32; 4],
    velocity: [f32; 2],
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
    for value in vertex.velocity {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

/// Persistent GPU executor for IR v0.2 frame programs.
pub struct GpuExecutorV2 {
    device: wgpu::Device,
    queue: wgpu::Queue,
    sampler: wgpu::Sampler,
    shadow_sampler: wgpu::Sampler,
    white_view: wgpu::TextureView,
    normal_view: wgpu::TextureView,
    env_dummy_view: wgpu::TextureView,
    white_depth_view: wgpu::TextureView,
    env_cache: HashMap<[u8; 32], CachedEnv>,
    quad_bgl: wgpu::BindGroupLayout,
    quad_blend_bgl: wgpu::BindGroupLayout,
    quad_pipelines: HashMap<QuadPipelineKey, wgpu::RenderPipeline>,
    fs_bgls: HashMap<usize, wgpu::BindGroupLayout>,
    fs_pipelines: HashMap<String, wgpu::RenderPipeline>,
    texture_cache: HashMap<[u8; 32], CachedTex>,
    lut3d_cache: HashMap<[u8; 32], wgpu::TextureView>,
    curve_cache: HashMap<[u8; 32], wgpu::TextureView>,
    hue_curve_cache: HashMap<[u8; 32], wgpu::TextureView>,
    path_bgl: wgpu::BindGroupLayout,
    path_pipeline: wgpu::RenderPipeline,
    grading_bgls: HashMap<GradingKind, wgpu::BindGroupLayout>,
    mesh_bgl: wgpu::BindGroupLayout,
    scene3d_bgl: wgpu::BindGroupLayout,
    mesh_pipelines: HashMap<u8, wgpu::RenderPipeline>,
    mesh_instanced_pipelines: HashMap<u8, wgpu::RenderPipeline>,
    aov_bgl: wgpu::BindGroupLayout,
    aov_pipeline_a: wgpu::RenderPipeline,
    aov_pipeline_b: wgpu::RenderPipeline,
    aov_instanced_pipeline_a: wgpu::RenderPipeline,
    aov_instanced_pipeline_b: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    camera_custom_bgl: wgpu::BindGroupLayout,
    camera_custom_pipelines: HashMap<[u8; 32], wgpu::RenderPipeline>,
    scene3d_custom_pipelines: HashMap<([u8; 32], bool), wgpu::RenderPipeline>,
    particle_vertex_shader: wgpu::ShaderModule,
    fullscreen_vertex_shader: wgpu::ShaderModule,
    scratch: HashMap<String, ScratchTex>,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: u64,
    vertex_used: u64,
    vertex_retired: Vec<wgpu::Buffer>,
    arena: UniformArena,
    readback_buffer: Option<(wgpu::Buffer, u64)>,
}

impl GpuExecutorV2 {
    /// Creates a persistent executor with one `wgpu` device, queue, shader
    /// pipeline cache, and texture cache.
    pub fn new() -> Result<Self, BackendError> {
        let (device, queue) = create_device()?;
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
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rastr-v2-gpu-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            compare: Some(wgpu::CompareFunction::LessEqual),
            anisotropy_clamp: 1,
            border_color: None,
        });
        let quad_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rastr-v2-gpu-quad-bgl"),
            entries: &[
                texture_binding(0),
                texture_binding(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let quad_blend_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rastr-v2-gpu-quad-blend-bgl"),
            entries: &[
                texture_binding(0),
                texture_binding(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture_binding(3),
            ],
        });
        let white_view = create_white_view(&device, &queue);
        let normal_view = create_solid_view(&device, &queue, [128, 128, 255, 255]);
        let env_dummy_view = create_float_dummy_view(&device, &queue);
        let white_depth_view = create_white_depth_view(&device);
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rastr-v2-gpu-vertex-arena"),
            size: 1024 * 1024,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let arena_capacity = 1024 * 1024;
        let arena_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rastr-v2-gpu-uniform-arena"),
            size: arena_capacity,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rastr-v2-gpu-mesh-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let mesh_pipelines = create_mesh_pipelines(&device, &mesh_bgl);
        let mesh_instanced_pipelines = create_mesh_instanced_pipelines(&device, &mesh_bgl);
        let aov_bgl = create_aov_bgl(&device);
        let aov_pipeline_a = create_aov_pipeline(&device, &aov_bgl, false, 0);
        let aov_pipeline_b = create_aov_pipeline(&device, &aov_bgl, false, 1);
        let aov_instanced_pipeline_a = create_aov_pipeline(&device, &aov_bgl, true, 0);
        let aov_instanced_pipeline_b = create_aov_pipeline(&device, &aov_bgl, true, 1);
        let scene3d_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rastr-v2-gpu-scene3d-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let shadow_pipeline = create_shadow_pipeline(&device);
        let camera_custom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rastr-v2-gpu-camera-custom-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_binding(1),
                texture_binding(2),
                texture_binding(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let particle_vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rastr-v2-gpu-particle-vertex"),
            source: wgpu::ShaderSource::Wgsl(wgsl::PARTICLE_VERTEX_SHADER.into()),
        });
        let fullscreen_vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rastr-v2-gpu-fullscreen-vertex"),
            source: wgpu::ShaderSource::Wgsl(wgsl::FS_HEADER.into()),
        });
        let path_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rastr-v2-gpu-path-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let path_source = format!("{}{}", wgsl::FS_HEADER, wgsl::PATH_SHADER);
        let path_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rastr-v2-gpu-path-shader"),
            source: wgpu::ShaderSource::Wgsl(path_source.into()),
        });
        let path_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rastr-v2-gpu-path-layout"),
            bind_group_layouts: &[&path_bgl],
            push_constant_ranges: &[],
        });
        let path_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rastr-v2-gpu-path-pipeline"),
            layout: Some(&path_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &path_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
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
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &path_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            sampler,
            shadow_sampler,
            white_view,
            normal_view,
            env_dummy_view,
            white_depth_view,
            env_cache: HashMap::new(),
            quad_bgl,
            quad_blend_bgl,
            quad_pipelines: HashMap::new(),
            fs_bgls: HashMap::new(),
            fs_pipelines: HashMap::new(),
            texture_cache: HashMap::new(),
            lut3d_cache: HashMap::new(),
            curve_cache: HashMap::new(),
            hue_curve_cache: HashMap::new(),
            path_bgl,
            path_pipeline,
            grading_bgls: HashMap::new(),
            mesh_bgl,
            scene3d_bgl,
            mesh_pipelines,
            mesh_instanced_pipelines,
            aov_bgl,
            aov_pipeline_a,
            aov_pipeline_b,
            aov_instanced_pipeline_a,
            aov_instanced_pipeline_b,
            shadow_pipeline,
            camera_custom_bgl,
            camera_custom_pipelines: HashMap::new(),
            scene3d_custom_pipelines: HashMap::new(),
            particle_vertex_shader,
            fullscreen_vertex_shader,
            scratch: HashMap::new(),
            vertex_buffer,
            vertex_capacity: 1024 * 1024,
            vertex_used: 0,
            vertex_retired: Vec::new(),
            arena: UniformArena {
                buffer: arena_buffer,
                capacity: arena_capacity,
                used: 0,
                retired: Vec::new(),
            },
            readback_buffer: None,
        })
    }

    /// Executes one validated v0.2 frame program on the GPU.
    pub fn execute(
        &mut self,
        program: &ProgramV2,
        pool: &ResourcePoolV2,
    ) -> Result<Vec<u8>, BackendError> {
        program.validate_with_pool(pool)?;
        self.execute_inner(program, pool)
    }

    /// Executes one v0.2 frame program sharing an already-validated pool.
    ///
    /// Validates the program structure and texture references without
    /// re-hashing the whole shared pool on every frame.
    pub fn execute_with_validated_pool(
        &mut self,
        program: &ProgramV2,
        pool: &ResourcePoolV2,
    ) -> Result<Vec<u8>, BackendError> {
        program.validate_references(pool)?;
        self.execute_inner(program, pool)
    }

    /// Executes one validated v0.2 frame program on the GPU and renders the
    /// requested deterministic AOV breakdown passes from a dedicated linear
    /// pass over the same geometry. The beauty framebuffer is bit-identical to
    /// [`Self::execute`] (`MAE == 0` impact).
    pub fn execute_aov(
        &mut self,
        program: &ProgramV2,
        pool: &ResourcePoolV2,
        passes: &[AovPassV2],
    ) -> Result<(Vec<u8>, AovBuffersV2), BackendError> {
        program.validate_with_pool(pool)?;
        let beauty = self.execute_inner(program, pool)?;
        let aov = self.render_aov_gpu(program, pool, passes)?;
        Ok((beauty, aov))
    }

    /// Executes a v0.2 program sharing an already-validated pool on the GPU
    /// and renders the requested AOV breakdown passes.
    pub fn execute_with_validated_pool_aov(
        &mut self,
        program: &ProgramV2,
        pool: &ResourcePoolV2,
        passes: &[AovPassV2],
    ) -> Result<(Vec<u8>, AovBuffersV2), BackendError> {
        program.validate_references(pool)?;
        let beauty = self.execute_inner(program, pool)?;
        let aov = self.render_aov_gpu(program, pool, passes)?;
        Ok((beauty, aov))
    }

    fn execute_inner(
        &mut self,
        program: &ProgramV2,
        pool: &ResourcePoolV2,
    ) -> Result<Vec<u8>, BackendError> {
        let header = &program.header;
        let width =
            usize::try_from(header.width).map_err(|_| BackendError::FramebufferOverflow {
                width: header.width,
                height: header.height,
            })?;
        let height =
            usize::try_from(header.height).map_err(|_| BackendError::FramebufferOverflow {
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
        self.arena.used = 0;
        self.vertex_used = 0;
        let w = header.width;
        let h = header.height;
        let mut color = self.scratch_tex(w, h, wgpu::TextureFormat::Rgba8Unorm, 100);
        let mut depth_z = self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 102);
        let mut depth_tex = self.scratch_tex(w, h, wgpu::TextureFormat::Depth32Float, 101);
        let dst_copy = self.scratch_tex(w, h, wgpu::TextureFormat::Rgba8Unorm, 103);
        let mut velocity = self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 98);
        let mut linear_hdr = self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 99);
        let mut suspended: Vec<(ScratchTex, ScratchTex, ScratchTex, ScratchTex, ScratchTex)> =
            Vec::new();
        let mut retained = [false; MAX_TARGET_DEPTH + 1];
        let mut max_created_target: usize = 0;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rastr-v2-gpu-encoder"),
            });
        self.clear_surface(
            &mut encoder,
            &color.view,
            &depth_z.view,
            &depth_tex.view,
            &velocity.view,
            &linear_hdr.view,
            wgpu::Color::TRANSPARENT,
            wgpu::Color {
                r: DEPTH_BACKGROUND_F16,
                g: DEPTH_BACKGROUND_F16,
                b: DEPTH_BACKGROUND_F16,
                a: 1.0,
            },
            true,
        );

        let mut camera: Option<CameraFrame> = None;
        let mut accum: Option<AccumState> = None;
        let mut pending_velocity: Option<[[f64; 2]; 4]> = None;
        let mut lighting: Option<LightingV2> = None;
        let mut working_space = WorkingSpace::LinearRec709;
        let mut shadow_view: Option<wgpu::TextureView> = None;
        let mut shadow_volume: Option<pbr::ShadowVolume> = None;
        let mut batch_vertices: Vec<u8> = Vec::new();
        let mut batch_counts: Vec<u64> = Vec::new();
        let _ = &mut batch_counts;
        let mut batch_jobs: Vec<QuadJob> = Vec::new();
        let mut batch_vertex_count: u32 = 0;

        for (op_index, op) in program.ops.iter().enumerate() {
            match op {
                OpV2::Clear { rgb } => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    let clear_color = wgpu::Color {
                        r: f64::from(rgb[0]) / 255.0,
                        g: f64::from(rgb[1]) / 255.0,
                        b: f64::from(rgb[2]) / 255.0,
                        a: 1.0,
                    };
                    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rastr-v2-gpu-clear"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: &color.view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(clear_color),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: &depth_z.view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: &velocity.view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: &linear_hdr.view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &depth_tex.view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    drop(pass);
                }
                OpV2::FillSpan { .. } | OpV2::BlitRect { .. } | OpV2::BlitPixels { .. } => {
                    return Err(BackendError::UnsupportedV2Op {
                        op_index,
                        op: "pixel blit (gpu backend)",
                    });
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
                    let tex = match quad.texture {
                        Some(texture_id) => {
                            let texture =
                                pool.texture(texture_id)
                                    .ok_or(BackendError::UnknownTexture {
                                        op_index,
                                        texture_id,
                                    })?;
                            self.cache_texture(texture)?
                        }
                        None => CachedTex {
                            view: self.white_view.clone(),
                            opaque: true,
                        },
                    };
                    let (mask_view, has_mask) = match quad.mask {
                        Some(mask_id) => {
                            let mask =
                                pool.texture(mask_id).ok_or(BackendError::UnknownTexture {
                                    op_index,
                                    texture_id: mask_id,
                                })?;
                            (self.cache_texture(mask)?.view, true)
                        }
                        None => (self.white_view.clone(), false),
                    };
                    let opaque = quad.depth_test
                        && quad.opacity == 255
                        && quad.tint[3] == 255
                        && quad.blend == BlendMode::SrcOver
                        && quad.mask.is_none()
                        && tex.opaque;
                    let depth_mode = if !quad.depth_test {
                        DepthMode::Off
                    } else if opaque {
                        DepthMode::TestWrite
                    } else {
                        DepthMode::TestNoWrite
                    };
                    let velocity_corners = pending_velocity.take();
                    let triangles =
                        active_camera.gpu_triangles(quad.corners, velocity_corners, op_index)?;
                    if triangles.is_empty() {
                        continue;
                    }
                    let tint = [
                        f32::from(quad.tint[0]) / 255.0,
                        f32::from(quad.tint[1]) / 255.0,
                        f32::from(quad.tint[2]) / 255.0,
                        f32::from(quad.tint[3]) / 255.0,
                    ];
                    let mask_mode = match quad.mask_mode {
                        MaskMode::Alpha => 0.0,
                        MaskMode::Luminance => 1.0,
                        MaskMode::AlphaInverted => 2.0,
                        MaskMode::LuminanceInverted => 3.0,
                    };
                    let params = [
                        f32::from(quad.opacity) / 255.0,
                        mask_mode,
                        if has_mask { 1.0 } else { 0.0 },
                        f32::from(quad.blend.to_u8()),
                    ];
                    if quad.blend == BlendMode::SrcOver {
                        let pipeline = self.quad_pipeline(QuadKind::SrcOver, depth_mode)?;
                        let bind_group =
                            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("rastr-v2-gpu-quad-bind-group"),
                                layout: &self.quad_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(&tex.view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::TextureView(&mask_view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                                    },
                                ],
                            });
                        let start = batch_vertex_count;
                        for triangle in &triangles {
                            for vertex in triangle {
                                push_vertex_bytes(
                                    &mut batch_vertices,
                                    GpuVertex {
                                        clip: vertex.clip,
                                        uv: vertex.uv,
                                        tint,
                                        params,
                                        velocity: vertex.velocity,
                                    },
                                );
                            }
                        }
                        let count = u32::try_from(triangles.len() * 3).map_err(|_| {
                            BackendError::Gpu(format!("op {op_index}: vertex count overflow"))
                        })?;
                        batch_vertex_count = batch_vertex_count.saturating_add(count);
                        batch_jobs.push(QuadJob {
                            pipeline,
                            bind_group,
                            first_vertex: start,
                            vertex_count: count,
                        });
                    } else {
                        self.flush_batch(
                            &mut encoder,
                            &color.view,
                            &depth_z.view,
                            &depth_tex.view,
                            &velocity.view,
                            &linear_hdr.view,
                            &mut batch_jobs,
                            &mut batch_vertices,
                            &mut batch_vertex_count,
                        );
                        encoder.copy_texture_to_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &color.texture,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            wgpu::TexelCopyTextureInfo {
                                texture: &dst_copy.texture,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            wgpu::Extent3d {
                                width: w,
                                height: h,
                                depth_or_array_layers: 1,
                            },
                        );
                        let pipeline = self.quad_pipeline(QuadKind::CustomBlend, depth_mode)?;
                        let bind_group =
                            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("rastr-v2-gpu-quad-blend-bind-group"),
                                layout: &self.quad_blend_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(&tex.view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::TextureView(&mask_view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: wgpu::BindingResource::TextureView(
                                            &dst_copy.view,
                                        ),
                                    },
                                ],
                            });
                        let start = batch_vertex_count;
                        for triangle in &triangles {
                            for vertex in triangle {
                                push_vertex_bytes(
                                    &mut batch_vertices,
                                    GpuVertex {
                                        clip: vertex.clip,
                                        uv: vertex.uv,
                                        tint,
                                        params,
                                        velocity: vertex.velocity,
                                    },
                                );
                            }
                        }
                        let count = u32::try_from(triangles.len() * 3).map_err(|_| {
                            BackendError::Gpu(format!("op {op_index}: vertex count overflow"))
                        })?;
                        batch_vertex_count = batch_vertex_count.saturating_add(count);
                        batch_jobs.push(QuadJob {
                            pipeline,
                            bind_group,
                            first_vertex: start,
                            vertex_count: count,
                        });
                        self.flush_batch(
                            &mut encoder,
                            &color.view,
                            &depth_z.view,
                            &depth_tex.view,
                            &velocity.view,
                            &linear_hdr.view,
                            &mut batch_jobs,
                            &mut batch_vertices,
                            &mut batch_vertex_count,
                        );
                    }
                }
                OpV2::SetLighting(next) => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    let volume = pbr::compute_shadow_volume(program, pool, next)?;
                    shadow_view = match &volume {
                        Some(volume) => {
                            Some(self.render_shadow_map(&mut encoder, program, pool, volume)?)
                        }
                        None => None,
                    };
                    shadow_volume = volume;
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
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    let triangles = active_camera.gpu_mesh_triangles(draw, mesh, op_index)?;
                    if triangles.is_empty() {
                        continue;
                    }
                    let opaque = draw.opacity == 255 && draw.depth_test;
                    let depth_mode = if !draw.depth_test {
                        DepthMode::Off
                    } else if opaque {
                        DepthMode::TestWrite
                    } else {
                        DepthMode::TestNoWrite
                    };
                    let pipeline = self.mesh_pipeline(depth_mode)?;
                    let base_view = match draw.material.base_color_texture {
                        Some(texture_id) => {
                            let texture =
                                pool.texture(texture_id)
                                    .ok_or(BackendError::UnknownTexture {
                                        op_index,
                                        texture_id,
                                    })?;
                            self.cache_texture(texture)?.view
                        }
                        None => self.white_view.clone(),
                    };
                    let mr_view = match draw.material.metallic_roughness_texture {
                        Some(texture_id) => {
                            let texture =
                                pool.texture(texture_id)
                                    .ok_or(BackendError::UnknownTexture {
                                        op_index,
                                        texture_id,
                                    })?;
                            self.cache_texture(texture)?.view
                        }
                        None => self.white_view.clone(),
                    };
                    let normal_map_view = match draw.material.normal_map {
                        Some(texture_id) => {
                            let texture =
                                pool.texture(texture_id)
                                    .ok_or(BackendError::UnknownTexture {
                                        op_index,
                                        texture_id,
                                    })?;
                            self.cache_texture(texture)?.view
                        }
                        None => self.normal_view.clone(),
                    };
                    let base_is_srgb = draw
                        .material
                        .base_color_texture
                        .and_then(|id| pool.texture(id))
                        .is_some_and(|texture| {
                            texture.color_space == rastr_ir::v2::ColorSpace::Srgb
                        });
                    let env_ref = active_lighting.environment.as_ref().and_then(|reference| {
                        pool.environment(reference.map)
                            .map(|environment| (environment, reference.intensity))
                    });
                    let env_views = match env_ref {
                        Some((environment, _)) => Some(self.cache_environment(environment)?),
                        None => None,
                    };
                    let uniforms = build_mesh_uniforms(
                        &draw.material,
                        active_lighting,
                        shadow_volume.as_ref(),
                        active_camera,
                        draw.opacity,
                        draw.velocity,
                        [
                            f32::from(u8::from(draw.material.base_color_texture.is_some())),
                            f32::from(u8::from(draw.material.metallic_roughness_texture.is_some())),
                            f32::from(u8::from(draw.material.normal_map.is_some())),
                            f32::from(u8::from(env_ref.is_some())),
                        ],
                        [
                            env_ref.map_or(0.0, |(_, intensity)| intensity as f32),
                            draw.material.normal_scale as f32,
                            f32::from(u8::from(base_is_srgb)),
                            0.0,
                        ],
                    );
                    let uniform_bytes = mesh_uniform_bytes(&uniforms);
                    let (offset, size) = self.alloc_uniform(&uniform_bytes);
                    let buffer = self.arena.buffer.clone();
                    let size_nz = match std::num::NonZeroU64::new(size.max(4)) {
                        Some(value) => value,
                        None => std::num::NonZeroU64::MIN,
                    };
                    let shadow_binding = shadow_view.as_ref().unwrap_or(&self.white_depth_view);
                    let env_irradiance = match &env_views {
                        Some(views) => &views.irradiance,
                        None => &self.env_dummy_view,
                    };
                    let env_prefilter = match &env_views {
                        Some(views) => &views.prefilter,
                        None => &self.env_dummy_view,
                    };
                    let env_brdf = match &env_views {
                        Some(views) => &views.brdf,
                        None => &self.env_dummy_view,
                    };
                    let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("rastr-v2-gpu-mesh-bind-group"),
                        layout: &self.mesh_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &buffer,
                                    offset,
                                    size: Some(size_nz),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(shadow_binding),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&base_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(&mr_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(&normal_map_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: wgpu::BindingResource::Sampler(&self.sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: wgpu::BindingResource::TextureView(env_irradiance),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: wgpu::BindingResource::TextureView(env_prefilter),
                            },
                            wgpu::BindGroupEntry {
                                binding: 9,
                                resource: wgpu::BindingResource::TextureView(env_brdf),
                            },
                        ],
                    });
                    let start = batch_vertex_count;
                    for triangle in &triangles {
                        for vertex in triangle {
                            push_mesh_vertex_bytes(&mut batch_vertices, *vertex);
                        }
                    }
                    let count = u32::try_from(triangles.len() * 3).map_err(|_| {
                        BackendError::Gpu(format!("op {op_index}: mesh vertex count overflow"))
                    })?;
                    batch_vertex_count = batch_vertex_count.saturating_add(count);
                    let mesh_pipeline = pipeline.clone();
                    // Meshes use a distinct vertex stride, so flush existing quad jobs
                    // and draw immediately via a dedicated helper.
                    self.draw_mesh_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mesh_pipeline,
                        &bind_group,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    )?;
                    let _ = start;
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
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    self.draw_mesh_instanced_op(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        active_camera,
                        draw,
                        mesh,
                        active_lighting,
                        shadow_view.as_ref(),
                        shadow_volume.as_ref(),
                        pool,
                        op_index,
                    )?;
                }
                OpV2::DrawCustom3D(draw) => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    let Some(active_camera) = camera.as_ref() else {
                        return Err(BackendError::MissingCamera { op_index });
                    };
                    let Some(active_lighting) = lighting.as_ref() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "draw_custom3d requires a preceding set_lighting instruction"
                                .to_string(),
                        });
                    };
                    if accum.is_none() {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "draw_custom3d requires an active begin_shutter accumulation (scene-linear HDR pass)".to_string(),
                        });
                    }
                    let shader = pool
                        .shader(draw.shader)
                        .ok_or_else(|| BackendError::V2State {
                            op_index,
                            message: format!(
                                "draw_custom3d references missing shader pool slot {}",
                                draw.shader
                            ),
                        })?;
                    let uniforms = build_scene3d_custom_uniforms(
                        header,
                        active_camera,
                        active_lighting,
                        shadow_volume.as_ref(),
                        draw,
                        w,
                        h,
                    );
                    let (offset, size) = self.alloc_uniform(&uniforms);
                    let buffer = self.arena.buffer.clone();
                    let size_nz = match std::num::NonZeroU64::new(size.max(4)) {
                        Some(value) => value,
                        None => std::num::NonZeroU64::MIN,
                    };
                    let shadow_binding = shadow_view.as_ref().unwrap_or(&self.white_depth_view);
                    let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("rastr-v2-gpu-scene3d-custom-bind-group"),
                        layout: &self.scene3d_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &buffer,
                                    offset,
                                    size: Some(size_nz),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(shadow_binding),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                            },
                        ],
                    });
                    let pipeline = self.scene3d_custom_pipeline(shader, draw.depth_test)?;
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rastr-v2-gpu-scene3d-custom-pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &linear_hdr.view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: &depth_tex.view,
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        pass.set_pipeline(&pipeline);
                        pass.set_bind_group(0, &bind_group, &[]);
                        pass.draw(0..6, 0..draw.instances);
                    }
                }
                OpV2::DrawPath(draw) => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    let path = pool.path(draw.path).ok_or(BackendError::UnknownPath {
                        op_index,
                        path_id: draw.path,
                    })?;
                    let prepared = rastr_ir::path::prepare_path(path, draw)
                        .map_err(|message| BackendError::V2State { op_index, message })?;
                    encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &color.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &dst_copy.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                    self.gpu_draw_path(
                        &mut encoder,
                        &dst_copy.view,
                        &color.view,
                        &prepared,
                        draw,
                        w as f32,
                        h as f32,
                    )?;
                    self.clear_color_only(&mut encoder, &linear_hdr.view, wgpu::Color::TRANSPARENT);
                }
                OpV2::SetWorkingSpace { space } => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    let Some(state) = accum.as_ref() else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "working_space requires an active shutter accumulation"
                                .to_string(),
                        });
                    };
                    if working_space != *space {
                        let hdr_slot = state.hdr_front;
                        let hdr =
                            self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_slot);
                        let next_slot = if hdr_slot == 5 { 6 } else { 5 };
                        let out =
                            self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, next_slot);
                        let matrix = match (*space, working_space) {
                            (WorkingSpace::AcesCg, WorkingSpace::LinearRec709) => {
                                rastr_ir::color::LINEAR_REC709_TO_ACESCG
                            }
                            (WorkingSpace::LinearRec709, WorkingSpace::AcesCg) => {
                                rastr_ir::color::ACESCG_TO_LINEAR_REC709
                            }
                            _ => rastr_ir::color::ACESCG_TO_LINEAR_REC709,
                        };
                        let mut params = Vec::with_capacity(48);
                        for row in matrix {
                            for value in row {
                                params.extend_from_slice(&(value as f32).to_le_bytes());
                            }
                            params.extend_from_slice(&0.0_f32.to_le_bytes());
                        }
                        let out_view = out.view.clone();
                        self.run_fs(
                            &mut encoder,
                            "working_space",
                            wgsl::WORKING_SPACE_HDR_SHADER,
                            1,
                            &params,
                            &[&hdr.view],
                            &out_view,
                            wgpu::TextureFormat::Rgba16Float,
                            false,
                        )?;
                        let Some(state) = accum.as_mut() else {
                            return Err(BackendError::V2State {
                                op_index,
                                message: "working_space lost accumulation state".to_string(),
                            });
                        };
                        state.hdr_front = next_slot;
                        working_space = *space;
                    }
                }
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
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    self.clear_surface(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        wgpu::Color::TRANSPARENT,
                        wgpu::Color {
                            r: DEPTH_BACKGROUND_F16,
                            g: DEPTH_BACKGROUND_F16,
                            b: DEPTH_BACKGROUND_F16,
                            a: 1.0,
                        },
                        true,
                    );
                    let background_srgb = [
                        f64::from(background[0]) / 255.0,
                        f64::from(background[1]) / 255.0,
                        f64::from(background[2]) / 255.0,
                    ];
                    let linear = srgb_rgb_to_linear(background_srgb);
                    // Clear accumulation buffers (slots 0 and 2).
                    let hdr0 = self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 0);
                    let depth0 = self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 2);
                    let vel0 = self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 16);
                    self.clear_color_only(&mut encoder, &hdr0.view, wgpu::Color::TRANSPARENT);
                    self.clear_color_only(&mut encoder, &depth0.view, wgpu::Color::TRANSPARENT);
                    self.clear_color_only(&mut encoder, &vel0.view, wgpu::Color::TRANSPARENT);
                    accum = Some(AccumState {
                        samples: *samples,
                        count: 0,
                        background_linear: [linear[0] as f32, linear[1] as f32, linear[2] as f32],
                        hdr_front: 0,
                        depth_front: 2,
                        velocity_front: 16,
                    });
                }
                OpV2::EndShutterSample => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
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
                    let weight = 1.0 / state.samples as f32;
                    let hdr_prev_slot = state.hdr_front;
                    let hdr_next_slot = if hdr_prev_slot == 0 { 1 } else { 0 };
                    let depth_prev_slot = state.depth_front;
                    let depth_next_slot = if depth_prev_slot == 2 { 3 } else { 2 };
                    let hdr_prev =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_prev_slot);
                    let hdr_next =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_next_slot);
                    let depth_prev =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, depth_prev_slot);
                    let depth_next =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, depth_next_slot);
                    let bg = state.background_linear;
                    let params = [bg[0], bg[1], bg[2], weight];
                    let params_bytes: Vec<u8> =
                        params.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let hdr_view = hdr_next.view.clone();
                    self.run_fs(
                        &mut encoder,
                        "accum_hdr",
                        wgsl::ACCUM_HDR_SHADER,
                        3,
                        &params_bytes,
                        &[&hdr_prev.view, &color.view, &linear_hdr.view],
                        &hdr_view,
                        wgpu::TextureFormat::Rgba16Float,
                        false,
                    )?;
                    let depth_params: Vec<u8> = weight.to_le_bytes().to_vec();
                    let depth_view = depth_next.view.clone();
                    self.run_fs(
                        &mut encoder,
                        "accum_depth",
                        wgsl::ACCUM_DEPTH_SHADER,
                        2,
                        &depth_params,
                        &[&depth_prev.view, &depth_z.view],
                        &depth_view,
                        wgpu::TextureFormat::Rgba16Float,
                        false,
                    )?;
                    let vel_prev_slot = state.velocity_front;
                    let vel_next_slot = if vel_prev_slot == 16 { 17 } else { 16 };
                    let vel_prev =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, vel_prev_slot);
                    let vel_next =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, vel_next_slot);
                    let vel_view = vel_next.view.clone();
                    self.run_fs(
                        &mut encoder,
                        "accum_velocity",
                        wgsl::ACCUM_VELOCITY_SHADER,
                        2,
                        &depth_params,
                        &[&vel_prev.view, &velocity.view],
                        &vel_view,
                        wgpu::TextureFormat::Rgba16Float,
                        false,
                    )?;
                    state.hdr_front = hdr_next_slot;
                    state.depth_front = depth_next_slot;
                    state.velocity_front = vel_next_slot;
                    state.count += 1;
                    self.clear_surface(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        wgpu::Color::TRANSPARENT,
                        wgpu::Color {
                            r: DEPTH_BACKGROUND_F16,
                            g: DEPTH_BACKGROUND_F16,
                            b: DEPTH_BACKGROUND_F16,
                            a: 1.0,
                        },
                        true,
                    );
                }
                OpV2::PostOp(post) => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    match post {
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
                                    message:
                                        "velocity_motion_blur requires at least one shutter sample"
                                            .to_string(),
                                });
                            }
                            let hdr_slot = state.hdr_front;
                            let vel_slot = state.velocity_front;
                            let hdr =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_slot);
                            let vel =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, vel_slot);
                            let mut params = Vec::with_capacity(16);
                            for value in [*shutter_angle_deg as f32, *phase_deg as f32, 0.0, 0.0] {
                                params.extend_from_slice(&value.to_le_bytes());
                            }
                            let out_slot = if hdr_slot == 44 { 45 } else { 44 };
                            let out =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, out_slot);
                            let out_view = out.view.clone();
                            self.run_fs(
                                &mut encoder,
                                "velocity_motion_blur",
                                wgsl::VELOCITY_MOTION_BLUR_SHADER,
                                2,
                                &params,
                                &[&hdr.view, &vel.view],
                                &out_view,
                                wgpu::TextureFormat::Rgba16Float,
                                false,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "velocity_motion_blur lost accumulation state"
                                        .to_string(),
                                });
                            };
                            state.hdr_front = out_slot;
                        }
                        PostOpV2::Dof {
                            focal_length_mm,
                            sensor_width_mm,
                            f_stop,
                            max_coc_px,
                            focus_distance,
                        } => {
                            let Some(state) = accum.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "dof requires an active shutter accumulation"
                                        .to_string(),
                                });
                            };
                            if state.count == 0 {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "dof requires at least one shutter sample".to_string(),
                                });
                            }
                            let hdr_slot = state.hdr_front;
                            let depth_slot = state.depth_front;
                            let hdr =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_slot);
                            let depth = self.scratch_tex(
                                w,
                                h,
                                wgpu::TextureFormat::Rgba16Float,
                                depth_slot,
                            );
                            let focus_tex = if focus_distance.is_none() {
                                let focus =
                                    self.scratch_tex(1, 1, wgpu::TextureFormat::Rgba16Float, 40);
                                self.run_fs(
                                    &mut encoder,
                                    "autofocus",
                                    wgsl::AUTOFOCUS_SHADER,
                                    1,
                                    &[0.0_f32.to_le_bytes()].concat(),
                                    &[&depth.view],
                                    &focus.view,
                                    wgpu::TextureFormat::Rgba16Float,
                                    false,
                                )?;
                                focus
                            } else {
                                self.scratch_tex(1, 1, wgpu::TextureFormat::Rgba16Float, 40)
                            };
                            let manual = focus_distance.is_some();
                            let focus_val = focus_distance.unwrap_or(0.0) as f32;
                            let mut coc_params = Vec::with_capacity(32);
                            for value in [
                                *focal_length_mm as f32,
                                *sensor_width_mm as f32,
                                *f_stop as f32,
                                *max_coc_px as f32,
                                if manual { 1.0 } else { 0.0 },
                                focus_val,
                                0.0,
                                0.0,
                            ] {
                                coc_params.extend_from_slice(&value.to_le_bytes());
                            }
                            let packed =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 41);
                            self.run_fs(
                                &mut encoder,
                                "dof_coc",
                                wgsl::DOF_COC_SHADER,
                                2,
                                &coc_params,
                                &[&depth.view, &focus_tex.view],
                                &packed.view,
                                wgpu::TextureFormat::Rgba16Float,
                                false,
                            )?;
                            let half =
                                (*max_coc_px).ceil().max(0.0).min(f64::from(w.max(h))) as f32;
                            let max_h =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 42);
                            let reach =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 43);
                            let mut max_h_params = Vec::with_capacity(16);
                            for value in [half, 1.0, 0.0, 0.0] {
                                max_h_params.extend_from_slice(&value.to_le_bytes());
                            }
                            self.run_fs(
                                &mut encoder,
                                "dof_max",
                                wgsl::DOF_MAX_SHADER,
                                1,
                                &max_h_params,
                                &[&packed.view],
                                &max_h.view,
                                wgpu::TextureFormat::Rgba16Float,
                                false,
                            )?;
                            let mut max_v_params = Vec::with_capacity(16);
                            for value in [half, 0.0, 0.0, 0.0] {
                                max_v_params.extend_from_slice(&value.to_le_bytes());
                            }
                            self.run_fs(
                                &mut encoder,
                                "dof_max",
                                wgsl::DOF_MAX_SHADER,
                                1,
                                &max_v_params,
                                &[&max_h.view],
                                &reach.view,
                                wgpu::TextureFormat::Rgba16Float,
                                false,
                            )?;
                            let dof_out_slot = if hdr_slot == 44 { 45 } else { 44 };
                            let out = self.scratch_tex(
                                w,
                                h,
                                wgpu::TextureFormat::Rgba16Float,
                                dof_out_slot,
                            );
                            let out_view = out.view.clone();
                            self.run_fs(
                                &mut encoder,
                                "dof_gather",
                                wgsl::DOF_GATHER_SHADER,
                                3,
                                &[0.0_f32.to_le_bytes()].concat(),
                                &[&hdr.view, &packed.view, &reach.view],
                                &out_view,
                                wgpu::TextureFormat::Rgba16Float,
                                false,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "dof lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = dof_out_slot;
                        }
                        PostOpV2::Bloom {
                            threshold,
                            soft_knee,
                            intensity,
                            octaves,
                        } => {
                            let Some(state) = accum.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "bloom requires an active shutter accumulation"
                                        .to_string(),
                                });
                            };
                            if state.count == 0 {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "bloom requires at least one shutter sample"
                                        .to_string(),
                                });
                            }
                            let hdr_front = state.hdr_front;
                            let new_front = self.gpu_bloom(
                                &mut encoder,
                                w,
                                h,
                                hdr_front,
                                *threshold as f32,
                                *soft_knee as f32,
                                *intensity as f32,
                                *octaves,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "bloom lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = new_front;
                        }
                        PostOpV2::HdrBloom {
                            threshold,
                            intensity,
                            radius,
                        } => {
                            let Some(state) = accum.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "hdr_bloom requires an active shutter accumulation"
                                        .to_string(),
                                });
                            };
                            if state.count == 0 {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "hdr_bloom requires at least one shutter sample"
                                        .to_string(),
                                });
                            }
                            let hdr_front = state.hdr_front;
                            let new_front = self.gpu_hdr_bloom(
                                &mut encoder,
                                w,
                                h,
                                hdr_front,
                                *threshold as f32,
                                *intensity as f32,
                                *radius as f32,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "hdr_bloom lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = new_front;
                        }
                        PostOpV2::LensDistortion {
                            k1,
                            k2,
                            cos4_vignette,
                            fov_deg,
                        } => {
                            let Some(state) = accum.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message:
                                        "lens_distortion requires an active shutter accumulation"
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
                            let hdr = self.scratch_tex(
                                w,
                                h,
                                wgpu::TextureFormat::Rgba16Float,
                                state.hdr_front,
                            );
                            let next_slot = if state.hdr_front == 5 { 6 } else { 5 };
                            // Pick a scratch slot distinct from live accum depth slots 2/3.
                            let out =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, next_slot);
                            let mut params = Vec::with_capacity(16);
                            for value in [
                                *k1 as f32,
                                *k2 as f32,
                                *cos4_vignette as f32,
                                *fov_deg as f32,
                            ] {
                                params.extend_from_slice(&value.to_le_bytes());
                            }
                            let out_view = out.view.clone();
                            self.run_fs(
                                &mut encoder,
                                "lens_distortion",
                                wgsl::LENS_DISTORTION_SHADER,
                                1,
                                &params,
                                &[&hdr.view],
                                &out_view,
                                wgpu::TextureFormat::Rgba16Float,
                                false,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "lens_distortion lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = next_slot;
                        }
                        PostOpV2::Exposure { ev } => {
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "exposure requires an active shutter accumulation"
                                        .to_string(),
                                });
                            };
                            let hdr = self.scratch_tex(
                                w,
                                h,
                                wgpu::TextureFormat::Rgba16Float,
                                state.hdr_front,
                            );
                            let next_slot = if state.hdr_front == 5 { 6 } else { 5 };
                            // Pick a scratch slot distinct from live accum depth slots 2/3.
                            let out =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, next_slot);
                            let params = (*ev as f32).to_le_bytes().to_vec();
                            let out_view = out.view.clone();
                            self.run_fs(
                                &mut encoder,
                                "exposure",
                                wgsl::EXPOSURE_SHADER,
                                1,
                                &params,
                                &[&hdr.view],
                                &out_view,
                                wgpu::TextureFormat::Rgba16Float,
                                false,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "exposure lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = next_slot;
                        }
                        PostOpV2::ColorGrade {
                            lift,
                            gamma,
                            gain,
                            offset,
                        } => {
                            let Some(state) = accum.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "color_grade requires an active shutter accumulation"
                                        .to_string(),
                                });
                            };
                            let hdr_slot = state.hdr_front;
                            let hdr =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_slot);
                            let next_slot = if hdr_slot == 5 { 6 } else { 5 };
                            let out =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, next_slot);
                            let mut params = Vec::with_capacity(64);
                            for group in [lift, gamma, gain, offset] {
                                for value in group.iter() {
                                    params.extend_from_slice(&(*value as f32).to_le_bytes());
                                }
                                params.extend_from_slice(&0.0_f32.to_le_bytes());
                            }
                            let out_view = out.view.clone();
                            self.run_grading_fs(
                                &mut encoder,
                                "color_grade",
                                wgsl::COLOR_GRADE_HDR_SHADER,
                                GradingKind::ColorGrade,
                                &params,
                                &[&hdr.view],
                                &out_view,
                                wgpu::TextureFormat::Rgba16Float,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "color_grade lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = next_slot;
                        }
                        PostOpV2::Lut3D {
                            lut_id,
                            strength,
                            interpolation,
                        } => {
                            let Some(state) = accum.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "lut3d requires an active shutter accumulation"
                                        .to_string(),
                                });
                            };
                            let lut = pool.lut3d(*lut_id).ok_or_else(|| BackendError::V2State {
                                op_index,
                                message: format!("lut3d references missing lut pool slot {lut_id}"),
                            })?;
                            let lut_view = self.cache_lut3d(lut)?;
                            let hdr_slot = state.hdr_front;
                            let hdr =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_slot);
                            let next_slot = if hdr_slot == 5 { 6 } else { 5 };
                            let out =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, next_slot);
                            let mut params = Vec::with_capacity(32);
                            for value in [
                                lut.domain_min[0] as f32,
                                lut.domain_min[1] as f32,
                                lut.domain_min[2] as f32,
                                *strength as f32,
                                lut.domain_max[0] as f32,
                                lut.domain_max[1] as f32,
                                lut.domain_max[2] as f32,
                                if *interpolation == LutInterpolation::Tetrahedral {
                                    1.0
                                } else {
                                    0.0
                                },
                            ] {
                                params.extend_from_slice(&value.to_le_bytes());
                            }
                            let out_view = out.view.clone();
                            self.run_grading_fs(
                                &mut encoder,
                                "lut3d",
                                wgsl::LUT3D_HDR_SHADER,
                                GradingKind::Lut3D,
                                &params,
                                &[&hdr.view, &lut_view],
                                &out_view,
                                wgpu::TextureFormat::Rgba16Float,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "lut3d lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = next_slot;
                        }
                        PostOpV2::Curves { lut_id, luma } => {
                            let Some(state) = accum.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "curves requires an active shutter accumulation"
                                        .to_string(),
                                });
                            };
                            let curve =
                                pool.curve_lut(*lut_id)
                                    .ok_or_else(|| BackendError::V2State {
                                        op_index,
                                        message: format!(
                                            "curves references missing curve lut pool slot {lut_id}"
                                        ),
                                    })?;
                            let curve_view = self.cache_curve_lut(curve)?;
                            let hdr_slot = state.hdr_front;
                            let hdr =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_slot);
                            let next_slot = if hdr_slot == 5 { 6 } else { 5 };
                            let out =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, next_slot);
                            let mut params = [0_u8; 16];
                            params[0..4].copy_from_slice(
                                &(if *luma { 1.0_f32 } else { 0.0_f32 }).to_le_bytes(),
                            );
                            let out_view = out.view.clone();
                            self.run_grading_fs(
                                &mut encoder,
                                "curves",
                                wgsl::CURVES_HDR_SHADER,
                                GradingKind::Curves,
                                &params,
                                &[&hdr.view, &curve_view],
                                &out_view,
                                wgpu::TextureFormat::Rgba16Float,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "curves lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = next_slot;
                        }
                        PostOpV2::HueCurves { lut_id } => {
                            let Some(state) = accum.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "hue_curves requires an active shutter accumulation"
                                        .to_string(),
                                });
                            };
                            let curve = pool.hue_curve_lut(*lut_id).ok_or_else(|| {
                                BackendError::V2State {
                                    op_index,
                                    message: format!(
                                        "hue_curves references missing curve lut pool slot {lut_id}"
                                    ),
                                }
                            })?;
                            let curve_view = self.cache_hue_curve_lut(curve)?;
                            let hdr_slot = state.hdr_front;
                            let hdr =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_slot);
                            let next_slot = if hdr_slot == 5 { 6 } else { 5 };
                            let out =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, next_slot);
                            let params = [0_u8; 16];
                            let out_view = out.view.clone();
                            self.run_grading_fs(
                                &mut encoder,
                                "hue_curves",
                                wgsl::HUE_CURVES_HDR_SHADER,
                                GradingKind::Curves,
                                &params,
                                &[&hdr.view, &curve_view],
                                &out_view,
                                wgpu::TextureFormat::Rgba16Float,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "hue_curves lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = next_slot;
                        }
                        PostOpV2::CustomShader { shader_id, params } => {
                            let Some(state) = accum.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message:
                                        "custom_shader requires an active shutter accumulation"
                                            .to_string(),
                                });
                            };
                            if state.count == 0 {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "custom_shader requires at least one shutter sample"
                                        .to_string(),
                                });
                            }
                            let Some(active_camera) = camera.as_ref() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "custom_shader requires a preceding set_camera"
                                        .to_string(),
                                });
                            };
                            let shader =
                                pool.shader(*shader_id).ok_or_else(|| BackendError::V2State {
                                    op_index,
                                    message: format!(
                                        "custom_shader references missing shader pool slot {shader_id}"
                                    ),
                                })?;
                            let hdr_slot = state.hdr_front;
                            let depth_slot = state.depth_front;
                            let vel_slot = state.velocity_front;
                            let hdr =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, hdr_slot);
                            let depth = self.scratch_tex(
                                w,
                                h,
                                wgpu::TextureFormat::Rgba16Float,
                                depth_slot,
                            );
                            let velocity =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, vel_slot);
                            let next_slot = if hdr_slot == 5 { 6 } else { 5 };
                            let out =
                                self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, next_slot);
                            let uniforms =
                                build_camera_custom_uniforms(header, active_camera, params);
                            self.run_camera_custom_fs(
                                &mut encoder,
                                shader,
                                &uniforms,
                                [&hdr.view, &depth.view, &velocity.view],
                                &out.view,
                            )?;
                            let Some(state) = accum.as_mut() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "custom_shader lost accumulation state".to_string(),
                                });
                            };
                            state.hdr_front = next_slot;
                        }
                        PostOpV2::ToneMap { mode } => {
                            let Some(state) = accum.take() else {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message: "tone_map requires an active shutter accumulation"
                                        .to_string(),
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
                            let hdr = self.scratch_tex(
                                w,
                                h,
                                wgpu::TextureFormat::Rgba16Float,
                                state.hdr_front,
                            );
                            let mode_code = match mode {
                                ToneMapMode::None => 0.0_f32,
                                ToneMapMode::Reinhard => 1.0,
                                ToneMapMode::AcesFilmic => 2.0,
                                ToneMapMode::Agx => 3.0,
                            };
                            let params = mode_code.to_le_bytes().to_vec();
                            self.run_fs(
                                &mut encoder,
                                "tonemap",
                                wgsl::TONEMAP_SHADER,
                                1,
                                &params,
                                &[&hdr.view],
                                &color.view,
                                wgpu::TextureFormat::Rgba8Unorm,
                                false,
                            )?;
                            self.clear_color_only(
                                &mut encoder,
                                &linear_hdr.view,
                                wgpu::Color::TRANSPARENT,
                            );
                        }
                        _ => {
                            if accum.is_some() && suspended.is_empty() {
                                return Err(BackendError::V2State {
                                    op_index,
                                    message:
                                        "display post op on the root canvas cannot run inside shutter accumulation"
                                            .to_string(),
                                });
                            }
                            let scratch_base = if accum.is_some() { 10 } else { 0 };
                            self.gpu_display_post_op(
                                &mut encoder,
                                w,
                                h,
                                &color,
                                post,
                                scratch_base,
                                header.frame_index,
                                header.rate,
                            )?;
                            self.clear_color_only(
                                &mut encoder,
                                &linear_hdr.view,
                                wgpu::Color::TRANSPARENT,
                            );
                        }
                    }
                }
                OpV2::CompositeTarget {
                    source,
                    blend,
                    opacity,
                    matte,
                } => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    let active_id = suspended.len();
                    let source_id = *source as usize;
                    if source_id == 0 || source_id > MAX_TARGET_DEPTH {
                        return Err(BackendError::V2State {
                            op_index,
                            message: format!(
                                "composite_target references unknown target id {source}"
                            ),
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
                    if !retained[source_id] {
                        return Err(BackendError::V2State {
                            op_index,
                            message: format!(
                                "composite_target source target {source} is no longer retained"
                            ),
                        });
                    }
                    let source_base = 100 + source_id * 5;
                    let source_color =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba8Unorm, source_base);
                    encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &color.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &dst_copy.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                    let mut params = Vec::with_capacity(16);
                    for value in [
                        f32::from(*opacity) / 255.0,
                        f32::from(matte.to_u8()),
                        f32::from(blend.to_u8()),
                        0.0,
                    ] {
                        params.extend_from_slice(&value.to_le_bytes());
                    }
                    self.run_fs(
                        &mut encoder,
                        "composite_target",
                        wgsl::COMPOSITE_TARGET_SHADER,
                        2,
                        &params,
                        &[&source_color.view, &dst_copy.view],
                        &color.view,
                        wgpu::TextureFormat::Rgba8Unorm,
                        false,
                    )?;
                    self.clear_color_only(&mut encoder, &linear_hdr.view, wgpu::Color::TRANSPARENT);
                    let source_velocity =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, source_base + 3);
                    let dst_velocity_copy =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, 97);
                    encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &velocity.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &dst_velocity_copy.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                    let mut vel_params = Vec::with_capacity(32);
                    for value in [
                        f32::from(*opacity) / 255.0,
                        f32::from(matte.to_u8()),
                        0.0,
                        0.0,
                    ] {
                        vel_params.extend_from_slice(&value.to_le_bytes());
                    }
                    self.run_fs(
                        &mut encoder,
                        "composite_velocity",
                        wgsl::COMPOSITE_VELOCITY_SHADER,
                        3,
                        &vel_params,
                        &[
                            &source_color.view,
                            &source_velocity.view,
                            &dst_velocity_copy.view,
                        ],
                        &velocity.view,
                        wgpu::TextureFormat::Rgba16Float,
                        false,
                    )?;
                }
                OpV2::PushTarget => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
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
                    let base = 100 + new_id * 5;
                    let new_color = self.scratch_tex(w, h, wgpu::TextureFormat::Rgba8Unorm, base);
                    let new_depth_tex =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Depth32Float, base + 1);
                    let new_depth_z =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, base + 2);
                    let new_velocity =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, base + 3);
                    let new_linear =
                        self.scratch_tex(w, h, wgpu::TextureFormat::Rgba16Float, base + 4);
                    self.clear_surface(
                        &mut encoder,
                        &new_color.view,
                        &new_depth_z.view,
                        &new_depth_tex.view,
                        &new_velocity.view,
                        &new_linear.view,
                        wgpu::Color::TRANSPARENT,
                        wgpu::Color {
                            r: DEPTH_BACKGROUND_F16,
                            g: DEPTH_BACKGROUND_F16,
                            b: DEPTH_BACKGROUND_F16,
                            a: 1.0,
                        },
                        true,
                    );
                    let prev_color = std::mem::replace(&mut color, new_color);
                    let prev_depth_z = std::mem::replace(&mut depth_z, new_depth_z);
                    let prev_depth_tex = std::mem::replace(&mut depth_tex, new_depth_tex);
                    let prev_velocity = std::mem::replace(&mut velocity, new_velocity);
                    let prev_linear = std::mem::replace(&mut linear_hdr, new_linear);
                    suspended.push((
                        prev_color,
                        prev_depth_z,
                        prev_depth_tex,
                        prev_velocity,
                        prev_linear,
                    ));
                    retained[new_id] = false;
                    max_created_target = max_created_target.max(new_id);
                }
                OpV2::PopTarget => {
                    self.flush_batch(
                        &mut encoder,
                        &color.view,
                        &depth_z.view,
                        &depth_tex.view,
                        &velocity.view,
                        &linear_hdr.view,
                        &mut batch_jobs,
                        &mut batch_vertices,
                        &mut batch_vertex_count,
                    );
                    let Some((
                        prev_color,
                        prev_depth_z,
                        prev_depth_tex,
                        prev_velocity,
                        prev_linear,
                    )) = suspended.pop()
                    else {
                        return Err(BackendError::V2State {
                            op_index,
                            message: "pop_target underflows the render-target stack".to_string(),
                        });
                    };
                    let finished_id = suspended.len() + 1;
                    color = prev_color;
                    depth_z = prev_depth_z;
                    depth_tex = prev_depth_tex;
                    velocity = prev_velocity;
                    linear_hdr = prev_linear;
                    retained[finished_id] = true;
                }
            }
        }
        self.flush_batch(
            &mut encoder,
            &color.view,
            &depth_z.view,
            &depth_tex.view,
            &velocity.view,
            &linear_hdr.view,
            &mut batch_jobs,
            &mut batch_vertices,
            &mut batch_vertex_count,
        );

        let unpadded_bytes_per_row =
            width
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
        let readback = match &self.readback_buffer {
            Some((buffer, size)) if *size >= readback_size as u64 => buffer.clone(),
            _ => {
                let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rastr-v2-gpu-readback"),
                    size: readback_size as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.readback_buffer = Some((buffer.clone(), readback_size as u64));
                buffer
            }
        };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color.texture,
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
        self.queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let map_result = receiver
            .recv()
            .map_err(|_| BackendError::Gpu("readback map callback was dropped".to_string()))?;
        map_result.map_err(|error| BackendError::Gpu(format!("readback map failed: {error}")))?;
        let mapped = slice.get_mapped_range();
        let mut framebuffer = vec![0_u8; total_bytes];
        for y in 0..height {
            let src_row = &mapped
                [y * padded_bytes_per_row..y * padded_bytes_per_row + unpadded_bytes_per_row];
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

    fn ensure_vertex_capacity(&mut self, extra: u64) -> Result<(), BackendError> {
        let needed = self
            .vertex_used
            .checked_add(extra)
            .ok_or_else(|| BackendError::Gpu("vertex arena overflow".to_string()))?;
        if needed <= self.vertex_capacity {
            return Ok(());
        }
        let new_capacity = (self.vertex_capacity * 2).max(needed);
        let new_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rastr-v2-gpu-vertex-arena"),
            size: new_capacity,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let old = std::mem::replace(&mut self.vertex_buffer, new_buffer);
        self.vertex_retired.push(old);
        self.vertex_capacity = new_capacity;
        Ok(())
    }

    fn create_aov_bind_group(
        &mut self,
        offset: u64,
        size: u64,
        base_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let buffer = self.arena.buffer.clone();
        let size_nz = match std::num::NonZeroU64::new(size.max(4)) {
            Some(value) => value,
            None => std::num::NonZeroU64::MIN,
        };
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rastr-v2-gpu-aov-bind-group"),
            layout: &self.aov_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset,
                        size: Some(size_nz),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    fn render_aov_gpu(
        &mut self,
        program: &ProgramV2,
        pool: &ResourcePoolV2,
        passes: &[AovPassV2],
    ) -> Result<AovBuffersV2, BackendError> {
        let width = program.header.width;
        let height = program.header.height;
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or(BackendError::FramebufferOverflow { width, height })?;
        let mut out = AovBuffersV2::new(width, height);
        let mut requested: Vec<AovPassV2> = Vec::new();
        for pass in passes {
            if !requested.contains(pass) {
                requested.push(*pass);
            }
        }
        if requested.is_empty() || width == 0 || height == 0 {
            return Ok(out);
        }
        for pass in &requested {
            out.passes.insert(*pass, vec![0.0_f32; pixels * 4]);
        }
        let has_mesh_draws = program
            .ops
            .iter()
            .any(|op| matches!(op, OpV2::DrawMesh3D(_) | OpV2::DrawMesh3DInstanced(_)));
        if !has_mesh_draws {
            return Ok(out);
        }
        self.arena.used = 0;
        self.vertex_used = 0;
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let depth_target = self.scratch_tex(width, height, f16, 210);
        let normal_target = self.scratch_tex(width, height, f16, 211);
        let albedo_target = self.scratch_tex(width, height, f16, 212);
        let emission_target = self.scratch_tex(width, height, f16, 213);
        let velocity_target = self.scratch_tex(width, height, f16, 214);
        let depth_tex = self.scratch_tex(width, height, wgpu::TextureFormat::Depth32Float, 220);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rastr-v2-gpu-aov-encoder"),
            });
        {
            let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rastr-v2-gpu-aov-clear"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &depth_target.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &normal_target.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &albedo_target.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &emission_target.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &velocity_target.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_tex.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }
        let mut camera: Option<CameraFrame> = None;
        for (op_index, op) in program.ops.iter().enumerate() {
            match op {
                OpV2::SetCamera(cam) => {
                    camera = Some(CameraFrame::from_camera(
                        cam,
                        width as usize,
                        height as usize,
                    )?);
                }
                OpV2::DrawMesh3D(draw) => {
                    let Some(active_camera) = camera.as_ref() else {
                        return Err(BackendError::MissingCamera { op_index });
                    };
                    if draw.opacity == 0 {
                        continue;
                    }
                    let mesh = pool.mesh(draw.mesh).ok_or_else(|| BackendError::V2State {
                        op_index,
                        message: format!("draw_mesh3d references missing mesh slot {}", draw.mesh),
                    })?;
                    let triangles = active_camera.gpu_mesh_triangles(draw, mesh, op_index)?;
                    if triangles.is_empty() {
                        continue;
                    }
                    let mut vertex_bytes = Vec::with_capacity(triangles.len() * 3 * 48);
                    let mut vertex_count: u32 = 0;
                    for triangle in &triangles {
                        for vertex in triangle {
                            for value in vertex.clip {
                                vertex_bytes.extend_from_slice(&value.to_le_bytes());
                            }
                            for value in vertex.world {
                                vertex_bytes.extend_from_slice(&value.to_le_bytes());
                            }
                            for value in vertex.normal {
                                vertex_bytes.extend_from_slice(&value.to_le_bytes());
                            }
                            for value in vertex.uv {
                                vertex_bytes.extend_from_slice(&value.to_le_bytes());
                            }
                            vertex_count = vertex_count.saturating_add(1);
                        }
                    }
                    let (base_view, base_is_srgb) = match draw.material.base_color_texture {
                        Some(texture_id) => {
                            let texture =
                                pool.texture(texture_id)
                                    .ok_or(BackendError::UnknownTexture {
                                        op_index,
                                        texture_id,
                                    })?;
                            let is_srgb = texture.color_space == rastr_ir::v2::ColorSpace::Srgb;
                            (self.cache_texture(texture)?.view, is_srgb)
                        }
                        None => (self.white_view.clone(), false),
                    };
                    let uniform_bytes = aov_uniform_bytes(
                        &draw.material,
                        f64::from(draw.opacity) / 255.0,
                        draw.velocity.unwrap_or([0.0, 0.0]),
                        active_camera,
                        [
                            f32::from(u8::from(draw.material.base_color_texture.is_some())),
                            f32::from(u8::from(base_is_srgb)),
                            0.0,
                            0.0,
                        ],
                    );
                    let (offset, size) = self.alloc_uniform(&uniform_bytes);
                    let bind_group = self.create_aov_bind_group(offset, size, &base_view);
                    let byte_len = vertex_bytes.len() as u64;
                    self.ensure_vertex_capacity(byte_len)?;
                    let base_offset = self.vertex_used;
                    self.queue
                        .write_buffer(&self.vertex_buffer, base_offset, &vertex_bytes);
                    self.vertex_used = base_offset + byte_len;
                    record_aov_noninst_passes(
                        &mut encoder,
                        &depth_target.view,
                        &normal_target.view,
                        &albedo_target.view,
                        &emission_target.view,
                        &velocity_target.view,
                        &depth_tex.view,
                        &self.aov_pipeline_a,
                        &self.aov_pipeline_b,
                        &bind_group,
                        &self.vertex_buffer,
                        base_offset,
                        byte_len,
                        vertex_count,
                    );
                }
                OpV2::DrawMesh3DInstanced(draw) => {
                    let Some(active_camera) = camera.as_ref() else {
                        return Err(BackendError::MissingCamera { op_index });
                    };
                    if draw.opacity == 0 {
                        continue;
                    }
                    let mesh = pool.mesh(draw.mesh).ok_or_else(|| BackendError::V2State {
                        op_index,
                        message: format!(
                            "draw_mesh3d_instanced references missing mesh slot {}",
                            draw.mesh
                        ),
                    })?;
                    let buffer = pool.instance_buffer(draw.instances).ok_or_else(|| {
                        BackendError::V2State {
                            op_index,
                            message: format!(
                                "draw_mesh3d_instanced references missing instance buffer slot {}",
                                draw.instances
                            ),
                        }
                    })?;
                    if buffer.instances.is_empty() {
                        continue;
                    }
                    let (mesh_bytes, vertex_count) =
                        build_aov_instanced_mesh_vertex_bytes(mesh, op_index)?;
                    if vertex_count == 0 {
                        continue;
                    }
                    let mut instance_bytes = Vec::with_capacity(buffer.instances.len() * 128);
                    for instance in &buffer.instances {
                        push_instance_record_bytes(
                            &mut instance_bytes,
                            &instance.transform,
                            instance.tint,
                            op_index,
                        )?;
                    }
                    let (base_view, base_is_srgb) = match draw.material.base_color_texture {
                        Some(texture_id) => {
                            let texture =
                                pool.texture(texture_id)
                                    .ok_or(BackendError::UnknownTexture {
                                        op_index,
                                        texture_id,
                                    })?;
                            let is_srgb = texture.color_space == rastr_ir::v2::ColorSpace::Srgb;
                            (self.cache_texture(texture)?.view, is_srgb)
                        }
                        None => (self.white_view.clone(), false),
                    };
                    let uniform_bytes = aov_uniform_bytes(
                        &draw.material,
                        f64::from(draw.opacity) / 255.0,
                        draw.velocity.unwrap_or([0.0, 0.0]),
                        active_camera,
                        [
                            f32::from(u8::from(draw.material.base_color_texture.is_some())),
                            f32::from(u8::from(base_is_srgb)),
                            0.0,
                            0.0,
                        ],
                    );
                    let (offset, size) = self.alloc_uniform(&uniform_bytes);
                    let bind_group = self.create_aov_bind_group(offset, size, &base_view);
                    let mesh_len = mesh_bytes.len() as u64;
                    let inst_len = instance_bytes.len() as u64;
                    self.ensure_vertex_capacity(mesh_len + inst_len)?;
                    let mesh_offset = self.vertex_used;
                    self.queue
                        .write_buffer(&self.vertex_buffer, mesh_offset, &mesh_bytes);
                    let instance_offset = mesh_offset + mesh_len;
                    self.queue
                        .write_buffer(&self.vertex_buffer, instance_offset, &instance_bytes);
                    self.vertex_used = instance_offset + inst_len;
                    let instance_count = u32::try_from(buffer.instances.len()).map_err(|_| {
                        BackendError::Gpu("instance count overflows u32".to_string())
                    })?;
                    record_aov_inst_passes(
                        &mut encoder,
                        &depth_target.view,
                        &normal_target.view,
                        &albedo_target.view,
                        &emission_target.view,
                        &velocity_target.view,
                        &depth_tex.view,
                        &self.aov_instanced_pipeline_a,
                        &self.aov_instanced_pipeline_b,
                        &bind_group,
                        &self.vertex_buffer,
                        mesh_offset,
                        mesh_len,
                        instance_offset,
                        inst_len,
                        vertex_count,
                        instance_count,
                    );
                }
                _ => {}
            }
        }
        let target_for = |pass: AovPassV2| -> &ScratchTex {
            match pass {
                AovPassV2::Depth => &depth_target,
                AovPassV2::Normal => &normal_target,
                AovPassV2::Albedo => &albedo_target,
                AovPassV2::Emission => &emission_target,
                AovPassV2::Velocity => &velocity_target,
            }
        };
        let unpadded_bytes_per_row = width as usize * 8;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(256) * 256;
        let readback_size = padded_bytes_per_row
            .checked_mul(height as usize)
            .ok_or(BackendError::FramebufferOverflow { width, height })?;
        let mut readback_buffers: Vec<(AovPassV2, wgpu::Buffer)> = Vec::new();
        for pass in &requested {
            let target = target_for(*pass);
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rastr-v2-gpu-aov-readback"),
                size: readback_size as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &target.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bytes_per_row as u32),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            readback_buffers.push((*pass, buffer));
        }
        self.queue.submit(Some(encoder.finish()));
        for (pass, buffer) in readback_buffers {
            let slice = buffer.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            self.device.poll(wgpu::Maintain::Wait);
            let map_result = receiver.recv().map_err(|_| {
                BackendError::Gpu("AOV readback map callback was dropped".to_string())
            })?;
            map_result
                .map_err(|error| BackendError::Gpu(format!("AOV readback map failed: {error}")))?;
            let mapped = slice.get_mapped_range();
            let plane = out
                .passes
                .entry(pass)
                .or_insert_with(|| vec![0.0; pixels * 4]);
            for y in 0..height as usize {
                let src_row = &mapped
                    [y * padded_bytes_per_row..y * padded_bytes_per_row + unpadded_bytes_per_row];
                for (x, chunk) in src_row.chunks_exact(8).enumerate() {
                    let dst = (y * width as usize + x) * 4;
                    for channel in 0..4 {
                        let offset = channel * 2;
                        let bits = u16::from_le_bytes([chunk[offset], chunk[offset + 1]]);
                        plane[dst + channel] = f16_to_f32(bits);
                    }
                }
            }
            drop(mapped);
            buffer.unmap();
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_mesh_instanced_op(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_z_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        velocity_view: &wgpu::TextureView,
        linear_hdr_view: &wgpu::TextureView,
        active_camera: &CameraFrame,
        draw: &DrawMesh3DInstancedV2,
        mesh: &MeshV2,
        active_lighting: &LightingV2,
        shadow_view: Option<&wgpu::TextureView>,
        shadow_volume: Option<&pbr::ShadowVolume>,
        pool: &ResourcePoolV2,
        op_index: usize,
    ) -> Result<(), BackendError> {
        let buffer = pool
            .instance_buffer(draw.instances)
            .ok_or_else(|| BackendError::V2State {
                op_index,
                message: format!(
                    "draw_mesh3d_instanced references missing instance buffer slot {}",
                    draw.instances
                ),
            })?;
        if buffer.instances.is_empty() {
            return Ok(());
        }
        let (mesh_bytes, vertex_count) = build_instanced_mesh_vertex_bytes(mesh, op_index)?;
        if vertex_count == 0 {
            return Ok(());
        }
        let mut instance_bytes = Vec::with_capacity(buffer.instances.len() * 128);
        let mut run_modes: Vec<u8> = Vec::with_capacity(buffer.instances.len());
        for instance in &buffer.instances {
            push_instance_record_bytes(
                &mut instance_bytes,
                &instance.transform,
                instance.tint,
                op_index,
            )?;
            let effective_opacity =
                f64::from(draw.opacity) / 255.0 * instance.tint[3].clamp(0.0, 1.0);
            let mode = if !draw.depth_test {
                0_u8
            } else if effective_opacity >= 1.0 - 1.0e-12 {
                2_u8
            } else {
                1_u8
            };
            run_modes.push(mode);
        }
        let base_view = match draw.material.base_color_texture {
            Some(texture_id) => {
                let texture = pool
                    .texture(texture_id)
                    .ok_or(BackendError::UnknownTexture {
                        op_index,
                        texture_id,
                    })?;
                self.cache_texture(texture)?.view
            }
            None => self.white_view.clone(),
        };
        let mr_view = match draw.material.metallic_roughness_texture {
            Some(texture_id) => {
                let texture = pool
                    .texture(texture_id)
                    .ok_or(BackendError::UnknownTexture {
                        op_index,
                        texture_id,
                    })?;
                self.cache_texture(texture)?.view
            }
            None => self.white_view.clone(),
        };
        let normal_map_view = match draw.material.normal_map {
            Some(texture_id) => {
                let texture = pool
                    .texture(texture_id)
                    .ok_or(BackendError::UnknownTexture {
                        op_index,
                        texture_id,
                    })?;
                self.cache_texture(texture)?.view
            }
            None => self.normal_view.clone(),
        };
        let base_is_srgb = draw
            .material
            .base_color_texture
            .and_then(|id| pool.texture(id))
            .is_some_and(|texture| texture.color_space == rastr_ir::v2::ColorSpace::Srgb);
        let env_ref = active_lighting.environment.as_ref().and_then(|reference| {
            pool.environment(reference.map)
                .map(|environment| (environment, reference.intensity))
        });
        let env_views = match env_ref {
            Some((environment, _)) => Some(self.cache_environment(environment)?),
            None => None,
        };
        let uniforms = build_mesh_uniforms(
            &draw.material,
            active_lighting,
            shadow_volume,
            active_camera,
            draw.opacity,
            draw.velocity,
            [
                f32::from(u8::from(draw.material.base_color_texture.is_some())),
                f32::from(u8::from(draw.material.metallic_roughness_texture.is_some())),
                f32::from(u8::from(draw.material.normal_map.is_some())),
                f32::from(u8::from(env_ref.is_some())),
            ],
            [
                env_ref.map_or(0.0, |(_, intensity)| intensity as f32),
                draw.material.normal_scale as f32,
                f32::from(u8::from(base_is_srgb)),
                0.0,
            ],
        );
        let uniform_bytes = mesh_uniform_bytes(&uniforms);
        let (offset, size) = self.alloc_uniform(&uniform_bytes);
        let arena_buffer = self.arena.buffer.clone();
        let size_nz = match std::num::NonZeroU64::new(size.max(4)) {
            Some(value) => value,
            None => std::num::NonZeroU64::MIN,
        };
        let shadow_binding = shadow_view.unwrap_or(&self.white_depth_view);
        let env_irradiance = match &env_views {
            Some(views) => &views.irradiance,
            None => &self.env_dummy_view,
        };
        let env_prefilter = match &env_views {
            Some(views) => &views.prefilter,
            None => &self.env_dummy_view,
        };
        let env_brdf = match &env_views {
            Some(views) => &views.brdf,
            None => &self.env_dummy_view,
        };
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rastr-v2-gpu-mesh-instanced-bind-group"),
            layout: &self.mesh_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &arena_buffer,
                        offset,
                        size: Some(size_nz),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(shadow_binding),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&mr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&normal_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(env_irradiance),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(env_prefilter),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(env_brdf),
                },
            ],
        });
        let mesh_len = mesh_bytes.len() as u64;
        let inst_len = instance_bytes.len() as u64;
        self.ensure_vertex_capacity(mesh_len + inst_len)?;
        let mesh_offset = self.vertex_used;
        self.queue
            .write_buffer(&self.vertex_buffer, mesh_offset, &mesh_bytes);
        let instance_offset = mesh_offset + mesh_len;
        self.queue
            .write_buffer(&self.vertex_buffer, instance_offset, &instance_bytes);
        self.vertex_used = instance_offset + inst_len;
        let mut runs: Vec<(usize, usize, u8)> = Vec::new();
        let mut run_start = 0_usize;
        for index in 1..=run_modes.len() {
            if index == run_modes.len() || run_modes[index] != run_modes[run_start] {
                runs.push((run_start, index - run_start, run_modes[run_start]));
                run_start = index;
            }
        }
        let mut pipelines: [Option<wgpu::RenderPipeline>; 3] = [None, None, None];
        for (mode, pipeline_slot) in pipelines.iter_mut().enumerate() {
            let key = mode as u8;
            if let Some(existing) = self.mesh_instanced_pipelines.get(&key) {
                *pipeline_slot = Some(existing.clone());
            } else {
                let pipeline = create_mesh_instanced_pipeline(
                    &self.device,
                    &self.mesh_bgl,
                    match key {
                        0 => DepthMode::Off,
                        1 => DepthMode::TestNoWrite,
                        _ => DepthMode::TestWrite,
                    },
                );
                self.mesh_instanced_pipelines.insert(key, pipeline.clone());
                *pipeline_slot = Some(pipeline);
            }
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-mesh-instanced-pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: depth_z_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: velocity_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: linear_hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_bind_group(0, &bind_group, &[]);
        for (start, count, mode) in runs {
            let Some(pipeline) = pipelines[mode as usize].as_ref() else {
                continue;
            };
            let run_offset = instance_offset + (start as u64) * 128;
            let run_len = (count as u64) * 128;
            pass.set_pipeline(pipeline);
            pass.set_vertex_buffer(
                0,
                self.vertex_buffer
                    .slice(mesh_offset..mesh_offset + mesh_len),
            );
            pass.set_vertex_buffer(
                1,
                self.vertex_buffer.slice(run_offset..run_offset + run_len),
            );
            pass.draw(0..vertex_count, 0..count as u32);
        }
        Ok(())
    }

    fn render_shadow_map(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        program: &ProgramV2,
        pool: &ResourcePoolV2,
        volume: &pbr::ShadowVolume,
    ) -> Result<wgpu::TextureView, BackendError> {
        let size = volume.size;
        let shadow_tex = self.scratch_tex(size, size, wgpu::TextureFormat::Depth32Float, 500);
        let mut vertices: Vec<u8> = Vec::new();
        let mut vertex_count: u32 = 0;
        let push_mesh_shadow = |mesh: &MeshV2,
                                transform: &[[f64; 4]; 4],
                                vertices: &mut Vec<u8>,
                                vertex_count: &mut u32|
         -> Result<(), BackendError> {
            if mesh.indices.is_empty() || mesh.indices.len() % 3 != 0 {
                return Err(BackendError::V2State {
                    op_index: 0,
                    message: format!(
                        "mesh {} indices length {} must be a non-empty multiple of 3",
                        mesh.id,
                        mesh.indices.len()
                    ),
                });
            }
            for triangle in mesh.indices.chunks_exact(3) {
                for &index in triangle {
                    let vertex = mesh.vertices.get(index as usize).copied().ok_or_else(|| {
                        BackendError::V2State {
                            op_index: 0,
                            message: format!("mesh {} index {index} out of range", mesh.id),
                        }
                    })?;
                    let world = pbr::transform_point(transform, vertex);
                    let clip = volume.clip_position(world);
                    for value in clip {
                        vertices.extend_from_slice(&value.to_le_bytes());
                    }
                    *vertex_count = vertex_count.saturating_add(1);
                }
            }
            Ok(())
        };
        for op in &program.ops {
            match op {
                OpV2::DrawMesh3D(draw) => {
                    let mesh = pool.mesh(draw.mesh).ok_or_else(|| BackendError::V2State {
                        op_index: 0,
                        message: format!("draw_mesh3d references missing mesh slot {}", draw.mesh),
                    })?;
                    push_mesh_shadow(mesh, &draw.transform, &mut vertices, &mut vertex_count)?;
                }
                OpV2::DrawMesh3DInstanced(draw) => {
                    let mesh = pool.mesh(draw.mesh).ok_or_else(|| BackendError::V2State {
                        op_index: 0,
                        message: format!(
                            "draw_mesh3d_instanced references missing mesh slot {}",
                            draw.mesh
                        ),
                    })?;
                    let buffer = pool.instance_buffer(draw.instances).ok_or_else(|| {
                        BackendError::V2State {
                            op_index: 0,
                            message: format!(
                                "draw_mesh3d_instanced references missing instance buffer slot {}",
                                draw.instances
                            ),
                        }
                    })?;
                    for instance in &buffer.instances {
                        push_mesh_shadow(
                            mesh,
                            &instance.transform,
                            &mut vertices,
                            &mut vertex_count,
                        )?;
                    }
                }
                _ => {}
            }
        }
        let byte_len = vertices.len() as u64;
        if byte_len == 0 {
            // No shadow casters: clear depth to 1.0 (everything lit).
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rastr-v2-gpu-shadow-clear"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_tex.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            return Ok(shadow_tex.view);
        }
        if self.vertex_used + byte_len > self.vertex_capacity {
            let new_capacity = (self.vertex_capacity * 2).max(self.vertex_used + byte_len);
            let new_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rastr-v2-gpu-vertex-arena"),
                size: new_capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let old = std::mem::replace(&mut self.vertex_buffer, new_buffer);
            self.vertex_retired.push(old);
            self.vertex_capacity = new_capacity;
        }
        let base_offset = self.vertex_used;
        self.queue
            .write_buffer(&self.vertex_buffer, base_offset, &vertices);
        self.vertex_used = base_offset + byte_len;
        let pipeline = self.shadow_pipeline.clone();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rastr-v2-gpu-shadow-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_tex.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(
                0,
                self.vertex_buffer
                    .slice(base_offset..base_offset + byte_len),
            );
            pass.draw(0..vertex_count, 0..1);
        }
        Ok(shadow_tex.view)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_mesh_batch(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_z_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        velocity_view: &wgpu::TextureView,
        linear_hdr_view: &wgpu::TextureView,
        pipeline: &wgpu::RenderPipeline,
        bind_group: &wgpu::BindGroup,
        vertices: &mut Vec<u8>,
        vertex_count: &mut u32,
    ) -> Result<(), BackendError> {
        if vertices.is_empty() || *vertex_count == 0 {
            return Ok(());
        }
        let byte_len = vertices.len() as u64;
        if self.vertex_used + byte_len > self.vertex_capacity {
            let new_capacity = (self.vertex_capacity * 2).max(self.vertex_used + byte_len);
            let new_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rastr-v2-gpu-vertex-arena"),
                size: new_capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let old = std::mem::replace(&mut self.vertex_buffer, new_buffer);
            self.vertex_retired.push(old);
            self.vertex_capacity = new_capacity;
        }
        let base_offset = self.vertex_used;
        self.queue
            .write_buffer(&self.vertex_buffer, base_offset, vertices);
        self.vertex_used = base_offset + byte_len;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rastr-v2-gpu-mesh-batch"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: depth_z_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: velocity_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: linear_hdr_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_vertex_buffer(
                0,
                self.vertex_buffer
                    .slice(base_offset..base_offset + byte_len),
            );
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..*vertex_count, 0..1);
        }
        vertices.clear();
        *vertex_count = 0;
        Ok(())
    }

    fn mesh_pipeline(&mut self, depth: DepthMode) -> Result<wgpu::RenderPipeline, BackendError> {
        let key = match depth {
            DepthMode::Off => 0_u8,
            DepthMode::TestNoWrite => 1_u8,
            DepthMode::TestWrite => 2_u8,
        };
        if let Some(pipeline) = self.mesh_pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        let pipeline = create_mesh_pipeline(&self.device, &self.mesh_bgl, depth);
        self.mesh_pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    /// Uploads and caches a texture by SHA-256 content address.
    fn cache_texture(&mut self, texture: &TextureV2) -> Result<CachedTex, BackendError> {
        if let Some(existing) = self.texture_cache.get(&texture.sha256) {
            return Ok(existing.clone());
        }
        let width = usize::try_from(texture.width).map_err(|_| {
            BackendError::Gpu(format!("texture {} width does not fit usize", texture.id))
        })?;
        let height = usize::try_from(texture.height).map_err(|_| {
            BackendError::Gpu(format!("texture {} height does not fit usize", texture.id))
        })?;
        let expected = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| {
                BackendError::Gpu(format!("texture {} byte size overflow", texture.id))
            })?;
        if width == 0 || height == 0 || texture.pixels.len() != expected {
            return Err(BackendError::Gpu(format!(
                "texture {} has {} bytes, expected {expected} for {width}x{height} RGBA8",
                texture.id,
                texture.pixels.len()
            )));
        }
        let gpu_texture = self.device.create_texture(&wgpu::TextureDescriptor {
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
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.queue.write_texture(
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
        let view = gpu_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let opaque = texture.pixels.chunks_exact(4).all(|p| p[3] == 255);
        let cached = CachedTex { view, opaque };
        self.texture_cache.insert(texture.sha256, cached.clone());
        Ok(cached)
    }

    /// Uploads and caches a precomputed HDR environment's lookup tables by
    /// content address.
    fn cache_environment(
        &mut self,
        environment: &rastr_ir::v2::EnvironmentV2,
    ) -> Result<CachedEnv, BackendError> {
        if let Some(existing) = self.env_cache.get(&environment.sha256) {
            return Ok(existing.clone());
        }
        let irr_size = rastr_ir::v2::ENV_IRRADIANCE_SIZE;
        let pre_size = rastr_ir::v2::ENV_PREFILTER_SIZE;
        let levels = rastr_ir::v2::ENV_PREFILTER_LEVELS;
        let brdf_size = rastr_ir::v2::ENV_BRDF_SIZE;
        let irradiance = create_rgba32f_view(
            &self.device,
            &self.queue,
            irr_size,
            irr_size * rastr_ir::v2::ENV_CUBE_FACES as u32,
            &environment.irradiance,
        );
        let prefilter = create_rgba32f_view(
            &self.device,
            &self.queue,
            pre_size,
            pre_size * rastr_ir::v2::ENV_CUBE_FACES as u32 * levels,
            &environment.prefilter,
        );
        let brdf_rgba: Vec<[f32; 4]> = environment
            .brdf_lut
            .iter()
            .map(|pair| [pair[0], pair[1], 0.0, 1.0])
            .collect();
        let brdf = create_rgba32f_view(&self.device, &self.queue, brdf_size, brdf_size, &brdf_rgba);
        let cached = CachedEnv {
            irradiance,
            prefilter,
            brdf,
        };
        self.env_cache.insert(environment.sha256, cached.clone());
        Ok(cached)
    }

    fn scratch_tex(
        &mut self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        slot: usize,
    ) -> ScratchTex {
        let key = format!("{width}x{height}:{slot}:{format:?}");
        if let Some(existing) = self.scratch.get(&key) {
            return existing.clone();
        }
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rastr-v2-gpu-scratch"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let entry = ScratchTex { texture, view };
        self.scratch.insert(key, entry.clone());
        entry
    }

    fn alloc_uniform(&mut self, data: &[u8]) -> (u64, u64) {
        let padded_len = data.len().div_ceil(16) * 16;
        let size = (padded_len as u64).max(16);
        let offset = self.arena.used.div_ceil(UNIFORM_ALIGNMENT) * UNIFORM_ALIGNMENT;
        if offset + size > self.arena.capacity {
            let new_capacity = (self.arena.capacity * 2).max(offset + size);
            let new_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rastr-v2-gpu-uniform-arena"),
                size: new_capacity,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let old = std::mem::replace(&mut self.arena.buffer, new_buffer);
            self.arena.retired.push(old);
            self.arena.capacity = new_capacity;
            return self.alloc_uniform(data);
        }
        let mut padded = vec![0_u8; padded_len];
        padded[..data.len()].copy_from_slice(data);
        self.queue.write_buffer(&self.arena.buffer, offset, &padded);
        self.arena.used = offset + size;
        (offset, size)
    }

    fn cache_lut3d(&mut self, lut: &Lut3DV2) -> Result<wgpu::TextureView, BackendError> {
        if let Some(view) = self.lut3d_cache.get(&lut.sha256) {
            return Ok(view.clone());
        }
        let n = lut.size;
        let row_floats = usize::try_from(n)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| BackendError::Gpu("lut3d row size overflow".to_string()))?;
        let row_bytes = row_floats
            .checked_mul(4)
            .ok_or_else(|| BackendError::Gpu("lut3d row byte size overflow".to_string()))?;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let n_usize = usize::try_from(n)
            .map_err(|_| BackendError::Gpu("lut3d size does not fit usize".to_string()))?;
        let expected = n_usize
            .checked_mul(n_usize)
            .and_then(|v| v.checked_mul(n_usize))
            .ok_or_else(|| BackendError::Gpu("lut3d entry count overflow".to_string()))?;
        if lut.values.len() != expected || n < 2 {
            return Err(BackendError::Gpu(format!(
                "lut3d {} has {} values, expected {expected} for size {n}",
                lut.id,
                lut.values.len()
            )));
        }
        let mut data = vec![0_u8; padded_row * n_usize * n_usize];
        for (index, entry) in lut.values.iter().enumerate() {
            let r = index % n_usize;
            let g = (index / n_usize) % n_usize;
            let b = index / (n_usize * n_usize);
            let offset = (b * n_usize + g) * padded_row + r * 16;
            for channel in 0..3 {
                data[offset + channel * 4..offset + channel * 4 + 4]
                    .copy_from_slice(&(entry[channel] as f32).to_le_bytes());
            }
            data[offset + 12..offset + 16].copy_from_slice(&1.0_f32.to_le_bytes());
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rastr-v2-gpu-lut3d"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row as u32),
                rows_per_image: Some(n),
            },
            wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("rastr-v2-gpu-lut3d-view"),
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        self.lut3d_cache.insert(lut.sha256, view.clone());
        Ok(view)
    }

    fn cache_curve_lut(&mut self, curve: &CurveLutV2) -> Result<wgpu::TextureView, BackendError> {
        if let Some(view) = self.curve_cache.get(&curve.sha256) {
            return Ok(view.clone());
        }
        let width = curve.size;
        if width < 2 || curve.values.len() != width as usize {
            return Err(BackendError::Gpu(format!(
                "curve lut {} size {width} does not match {} samples",
                curve.id,
                curve.values.len()
            )));
        }
        let row_bytes = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(16))
            .ok_or_else(|| BackendError::Gpu("curve lut row size overflow".to_string()))?;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let mut data = vec![0_u8; padded_row];
        for (index, entry) in curve.values.iter().enumerate() {
            let offset = index * 16;
            for channel in 0..4 {
                data[offset + channel * 4..offset + channel * 4 + 4]
                    .copy_from_slice(&(entry[channel] as f32).to_le_bytes());
            }
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rastr-v2-gpu-curve-lut"),
            size: wgpu::Extent3d {
                width,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row as u32),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.curve_cache.insert(curve.sha256, view.clone());
        Ok(view)
    }

    fn cache_hue_curve_lut(
        &mut self,
        curve: &HueCurveLutV2,
    ) -> Result<wgpu::TextureView, BackendError> {
        if let Some(view) = self.hue_curve_cache.get(&curve.sha256) {
            return Ok(view.clone());
        }
        let width = curve.size;
        if width < 2 || curve.values.len() != width as usize {
            return Err(BackendError::Gpu(format!(
                "hue curve lut {} size {width} does not match {} samples",
                curve.id,
                curve.values.len()
            )));
        }
        let row_bytes = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(16))
            .ok_or_else(|| BackendError::Gpu("hue curve lut row size overflow".to_string()))?;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let mut data = vec![0_u8; padded_row];
        for (index, entry) in curve.values.iter().enumerate() {
            let offset = index * 16;
            data[offset..offset + 4].copy_from_slice(&(entry[0] as f32).to_le_bytes());
            data[offset + 4..offset + 8].copy_from_slice(&(entry[1] as f32).to_le_bytes());
            data[offset + 8..offset + 12].copy_from_slice(&0.0_f32.to_le_bytes());
            data[offset + 12..offset + 16].copy_from_slice(&1.0_f32.to_le_bytes());
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rastr-v2-gpu-hue-curve-lut"),
            size: wgpu::Extent3d {
                width,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row as u32),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.hue_curve_cache.insert(curve.sha256, view.clone());
        Ok(view)
    }

    #[allow(clippy::too_many_arguments)]
    fn gpu_draw_path(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        target_view: &wgpu::TextureView,
        prepared: &rastr_ir::path::PreparedPath,
        draw: &rastr_ir::path::DrawPathV2,
        width: f32,
        height: f32,
    ) -> Result<(), BackendError> {
        let mut fill_bytes = Vec::with_capacity(prepared.fill_segments.len().max(1) * 16);
        for segment in &prepared.fill_segments {
            for value in [segment.a[0], segment.a[1], segment.b[0], segment.b[1]] {
                fill_bytes.extend_from_slice(&(value as f32).to_le_bytes());
            }
        }
        if fill_bytes.is_empty() {
            fill_bytes = vec![0_u8; 16];
        }
        let mut stroke_bytes = Vec::with_capacity(prepared.stroke_segments.len().max(1) * 16);
        for segment in &prepared.stroke_segments {
            for value in [segment.a[0], segment.a[1], segment.b[0], segment.b[1]] {
                stroke_bytes.extend_from_slice(&(value as f32).to_le_bytes());
            }
        }
        if stroke_bytes.is_empty() {
            stroke_bytes = vec![0_u8; 16];
        }
        let fill_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rastr-v2-gpu-path-fill"),
            size: fill_bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&fill_buffer, 0, &fill_bytes);
        let stroke_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rastr-v2-gpu-path-stroke"),
            size: stroke_bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&stroke_buffer, 0, &stroke_bytes);
        let fill_color = draw.fill.unwrap_or([0, 0, 0, 0]);
        let stroke_color = draw.stroke.unwrap_or([0, 0, 0, 0]);
        let mut uniform = Vec::with_capacity(96);
        for value in [
            width,
            height,
            0.0,
            0.0,
            prepared.bounds[0] as f32,
            prepared.bounds[1] as f32,
            prepared.bounds[2] as f32,
            prepared.bounds[3] as f32,
            f32::from(fill_color[0]) / 255.0,
            f32::from(fill_color[1]) / 255.0,
            f32::from(fill_color[2]) / 255.0,
            f32::from(fill_color[3]) / 255.0,
            f32::from(stroke_color[0]) / 255.0,
            f32::from(stroke_color[1]) / 255.0,
            f32::from(stroke_color[2]) / 255.0,
            f32::from(stroke_color[3]) / 255.0,
        ] {
            uniform.extend_from_slice(&value.to_le_bytes());
        }
        let fill_enabled = u32::from(draw.fill.is_some() && !prepared.fill_segments.is_empty());
        let stroke_enabled =
            u32::from(draw.stroke.is_some() && !prepared.stroke_segments.is_empty());
        for value in [
            prepared.fill_segments.len() as u32,
            prepared.stroke_segments.len() as u32,
            fill_enabled,
            stroke_enabled,
        ] {
            uniform.extend_from_slice(&value.to_le_bytes());
        }
        for value in [f32::from(draw.opacity) / 255.0, 0.0, 0.0, 0.0] {
            uniform.extend_from_slice(&value.to_le_bytes());
        }
        let (offset, size) = self.alloc_uniform(&uniform);
        let buffer = self.arena.buffer.clone();
        let size_nz = match std::num::NonZeroU64::new(size.max(4)) {
            Some(value) => value,
            None => std::num::NonZeroU64::MIN,
        };
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rastr-v2-gpu-path-bind-group"),
            layout: &self.path_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: fill_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stroke_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset,
                        size: Some(size_nz),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(dst_view),
                },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rastr-v2-gpu-path-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.path_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }

    fn grading_layout(&mut self, kind: GradingKind) -> wgpu::BindGroupLayout {
        if let Some(layout) = self.grading_bgls.get(&kind) {
            return layout.clone();
        }
        let mut entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ];
        match kind {
            GradingKind::ColorGrade => {}
            GradingKind::Lut3D => entries.push(wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            }),
            GradingKind::Curves => entries.push(wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }),
        }
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rastr-v2-gpu-grading-bgl"),
                entries: &entries,
            });
        self.grading_bgls.insert(kind, layout.clone());
        layout
    }

    fn grading_pipeline(
        &mut self,
        kind: GradingKind,
        cache_key: &str,
        wgsl_body: &str,
        target_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let key = format!("grading-{cache_key}|{target_format:?}");
        if let Some(pipeline) = self.fs_pipelines.get(&key) {
            return pipeline.clone();
        }
        let source = format!("{}{}", wgsl::FS_HEADER, wgsl_body);
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rastr-v2-gpu-grading-shader"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let layout = self.grading_layout(kind);
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rastr-v2-gpu-grading-layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("rastr-v2-gpu-grading-pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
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
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            });
        self.fs_pipelines.insert(key, pipeline.clone());
        pipeline
    }

    #[allow(clippy::too_many_arguments)]
    fn run_grading_fs(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        key: &str,
        wgsl_body: &str,
        kind: GradingKind,
        params: &[u8],
        textures: &[&wgpu::TextureView],
        target: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
    ) -> Result<(), BackendError> {
        let (offset, size) = self.alloc_uniform(params);
        let layout = self.grading_layout(kind);
        let buffer = self.arena.buffer.clone();
        let size_nz = match std::num::NonZeroU64::new(size.max(4)) {
            Some(value) => value,
            None => std::num::NonZeroU64::MIN,
        };
        let mut entries = Vec::with_capacity(textures.len() + 1);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset,
                size: Some(size_nz),
            }),
        });
        for (index, view) in textures.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: index as u32 + 1,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rastr-v2-gpu-grading-bind-group"),
            layout: &layout,
            entries: &entries,
        });
        let pipeline = self.grading_pipeline(kind, key, wgsl_body, target_format);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-grading-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    fn camera_custom_pipeline(
        &mut self,
        shader: &ShaderV2,
    ) -> Result<wgpu::RenderPipeline, BackendError> {
        if let Some(pipeline) = self.camera_custom_pipelines.get(&shader.sha256) {
            return Ok(pipeline.clone());
        }
        let device = self.device.clone();
        let fragment_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rastr-v2-gpu-camera-custom-fragment"),
            source: wgpu::ShaderSource::Wgsl(shader.source.clone().into()),
        });
        let layout = self.camera_custom_bgl.clone();
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rastr-v2-gpu-camera-custom-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rastr-v2-gpu-camera-custom-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.fullscreen_vertex_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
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
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &fragment_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        self.camera_custom_pipelines
            .insert(shader.sha256, pipeline.clone());
        Ok(pipeline)
    }

    fn scene3d_custom_pipeline(
        &mut self,
        shader: &ShaderV2,
        depth_test: bool,
    ) -> Result<wgpu::RenderPipeline, BackendError> {
        let key = (shader.sha256, depth_test);
        if let Some(pipeline) = self.scene3d_custom_pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        let device = self.device.clone();
        let fragment_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rastr-v2-gpu-scene3d-custom-fragment"),
            source: wgpu::ShaderSource::Wgsl(shader.source.clone().into()),
        });
        let layout = self.scene3d_bgl.clone();
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rastr-v2-gpu-scene3d-custom-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let depth_compare = if depth_test {
            wgpu::CompareFunction::LessEqual
        } else {
            wgpu::CompareFunction::Always
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rastr-v2-gpu-scene3d-custom-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.particle_vertex_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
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
                depth_write_enabled: false,
                depth_compare,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &fragment_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        self.scene3d_custom_pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_camera_custom_fs(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        shader: &ShaderV2,
        uniforms: &[u8],
        textures: [&wgpu::TextureView; 3],
        target: &wgpu::TextureView,
    ) -> Result<(), BackendError> {
        let (offset, size) = self.alloc_uniform(uniforms);
        let layout = self.camera_custom_bgl.clone();
        let buffer = self.arena.buffer.clone();
        let size_nz = match std::num::NonZeroU64::new(size.max(4)) {
            Some(value) => value,
            None => std::num::NonZeroU64::MIN,
        };
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rastr-v2-gpu-camera-custom-bind-group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset,
                        size: Some(size_nz),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(textures[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(textures[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(textures[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let pipeline = self.camera_custom_pipeline(shader)?;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-camera-custom-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    fn fs_layout(&mut self, tex_count: usize) -> wgpu::BindGroupLayout {
        if let Some(layout) = self.fs_bgls.get(&tex_count) {
            return layout.clone();
        }
        let mut entries = Vec::with_capacity(tex_count + 1);
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        for index in 0..tex_count {
            entries.push(texture_binding(index as u32 + 1));
        }
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: tex_count as u32 + 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rastr-v2-gpu-fs-bgl"),
                entries: &entries,
            });
        self.fs_bgls.insert(tex_count, layout.clone());
        layout
    }

    fn fs_bind_group(
        &mut self,
        tex_count: usize,
        offset: u64,
        size: u64,
        textures: &[&wgpu::TextureView],
    ) -> wgpu::BindGroup {
        let layout = self.fs_layout(tex_count);
        let buffer = self.arena.buffer.clone();
        let size_nz = match std::num::NonZeroU64::new(size.max(4)) {
            Some(value) => value,
            None => std::num::NonZeroU64::MIN,
        };
        let mut entries = Vec::with_capacity(textures.len() + 1);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset,
                size: Some(size_nz),
            }),
        });
        for (index, view) in textures.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: index as u32 + 1,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: tex_count as u32 + 1,
            resource: wgpu::BindingResource::Sampler(&self.sampler),
        });
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rastr-v2-gpu-fs-bind-group"),
            layout: &layout,
            entries: &entries,
        })
    }

    fn fs_pipeline(
        &mut self,
        cache_key: &str,
        wgsl_body: &str,
        tex_count: usize,
        target_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let key = format!("{cache_key}|{target_format:?}");
        if let Some(pipeline) = self.fs_pipelines.get(&key) {
            return pipeline.clone();
        }
        let source = format!("{}{}", wgsl::FS_HEADER, wgsl_body);
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rastr-v2-gpu-fs-shader"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let layout = self.fs_layout(tex_count);
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rastr-v2-gpu-fs-layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("rastr-v2-gpu-fs-pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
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
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            });
        self.fs_pipelines.insert(key, pipeline.clone());
        pipeline
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fs(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        key: &str,
        wgsl_body: &str,
        tex_count: usize,
        params: &[u8],
        textures: &[&wgpu::TextureView],
        target: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        clear: bool,
    ) -> Result<(), BackendError> {
        let (offset, size) = self.alloc_uniform(params);
        let bind_group = self.fs_bind_group(tex_count, offset, size, textures);
        let pipeline = self.fs_pipeline(key, wgsl_body, tex_count, target_format);
        let load = if clear {
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
        } else {
            wgpu::LoadOp::Load
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-fs-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn clear_surface(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_z_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        velocity_view: &wgpu::TextureView,
        linear_hdr_view: &wgpu::TextureView,
        color: wgpu::Color,
        depth_z_color: wgpu::Color,
        clear_depth: bool,
    ) {
        let depth_load = if clear_depth {
            wgpu::LoadOp::Clear(1.0)
        } else {
            wgpu::LoadOp::Load
        };
        let depth_z_load = if clear_depth {
            wgpu::LoadOp::Clear(depth_z_color)
        } else {
            wgpu::LoadOp::Load
        };
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-surface-clear"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(color),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: depth_z_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: depth_z_load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: velocity_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: linear_hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
    }

    fn clear_color_only(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        color: wgpu::Color,
    ) {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-color-clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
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

    fn quad_pipeline(
        &mut self,
        kind: QuadKind,
        depth: DepthMode,
    ) -> Result<wgpu::RenderPipeline, BackendError> {
        let key = QuadPipelineKey { kind, depth };
        if let Some(pipeline) = self.quad_pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        let (source, layout) = match kind {
            QuadKind::SrcOver => (wgsl::QUAD_SHADER, &self.quad_bgl),
            QuadKind::CustomBlend => (wgsl::QUAD_BLEND_SHADER, &self.quad_blend_bgl),
        };
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rastr-v2-gpu-quad-shader"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rastr-v2-gpu-quad-layout"),
                bind_group_layouts: &[layout],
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
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 56,
                shader_location: 4,
            },
        ];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: 64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &vertex_attributes,
        };
        let (depth_write_enabled, depth_compare) = match depth {
            DepthMode::Off => (false, wgpu::CompareFunction::Always),
            DepthMode::TestNoWrite => (false, wgpu::CompareFunction::LessEqual),
            DepthMode::TestWrite => (true, wgpu::CompareFunction::LessEqual),
        };
        let color_blend = match kind {
            QuadKind::SrcOver => Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            QuadKind::CustomBlend => None,
        };
        let depth_z_blend = Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Min,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Min,
            },
        });
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("rastr-v2-gpu-quad-pipeline"),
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
                    depth_write_enabled,
                    depth_compare,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            blend: color_blend,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: depth_z_blend,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(wgpu::BlendState::REPLACE),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(wgpu::BlendState::REPLACE),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                multiview: None,
                cache: None,
            });
        self.quad_pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_batch(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_z_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        velocity_view: &wgpu::TextureView,
        linear_hdr_view: &wgpu::TextureView,
        jobs: &mut Vec<QuadJob>,
        vertices: &mut Vec<u8>,
        vertex_count: &mut u32,
    ) {
        if jobs.is_empty() {
            return;
        }
        let byte_len = vertices.len() as u64;
        if self.vertex_used + byte_len > self.vertex_capacity {
            let new_capacity = (self.vertex_capacity * 2).max(self.vertex_used + byte_len);
            let new_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rastr-v2-gpu-vertex-arena"),
                size: new_capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let old = std::mem::replace(&mut self.vertex_buffer, new_buffer);
            self.vertex_retired.push(old);
            self.vertex_capacity = new_capacity;
        }
        let base_offset = self.vertex_used;
        self.queue
            .write_buffer(&self.vertex_buffer, base_offset, vertices);
        self.vertex_used = base_offset + byte_len;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rastr-v2-gpu-draw-batch"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: depth_z_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: velocity_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: linear_hdr_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_vertex_buffer(
                0,
                self.vertex_buffer
                    .slice(base_offset..base_offset + byte_len),
            );
            for job in jobs.iter() {
                pass.set_pipeline(&job.pipeline);
                pass.set_bind_group(0, &job.bind_group, &[]);
                pass.draw(job.first_vertex..job.first_vertex + job.vertex_count, 0..1);
            }
        }
        jobs.clear();
        vertices.clear();
        *vertex_count = 0;
    }

    fn pack_f32_params(values: &[f32]) -> Vec<u8> {
        let mut params = Vec::with_capacity(values.len() * 4);
        for value in values {
            params.extend_from_slice(&value.to_le_bytes());
        }
        params
    }

    #[allow(clippy::too_many_arguments)]
    fn gpu_display_post_op(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        canvas: &ScratchTex,
        post: &PostOpV2,
        scratch_base: usize,
        frame_index: u64,
        rate: rastr_ir::Rational,
    ) -> Result<(), BackendError> {
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let a = self.scratch_tex(w, h, f16, scratch_base);
        // Convert canvas (Rgba8Unorm premultiplied) into f16 working texture A.
        let zero = [0u8; 16];
        self.run_fs(
            encoder,
            "copy",
            wgsl::COPY_SHADER,
            1,
            &zero,
            &[&canvas.view],
            &a.view,
            f16,
            false,
        )?;
        let result_slot = match post {
            PostOpV2::Invert { amount } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params = (*amount as f32).to_le_bytes().to_vec();
                self.run_fs(
                    encoder,
                    "invert",
                    wgsl::INVERT_SHADER,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::FilmGrain { amount } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let seed = rastr_ir::post::film_grain_frame_seed(frame_index);
                let mut params = Vec::with_capacity(16);
                params.extend_from_slice(&(*amount as f32).to_le_bytes());
                params.extend_from_slice(&f32::from_bits(seed).to_le_bytes());
                params.extend_from_slice(&0.0_f32.to_le_bytes());
                params.extend_from_slice(&0.0_f32.to_le_bytes());
                self.run_fs(
                    encoder,
                    "film_grain",
                    wgsl::FILM_GRAIN_SHADER,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::ChromaticAberration { strength } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params = (*strength as f32).to_le_bytes().to_vec();
                self.run_fs(
                    encoder,
                    "chromatic_aberration",
                    wgsl::CHROMATIC_ABERRATION_SHADER,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::TurbulentDisplace {
                seed,
                frequency,
                octaves,
                persistence,
                amplitude_px,
                speed,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let cycles = rastr_ir::post::turbulent_frame_phase(frame_index, rate, *speed)
                    .map_err(BackendError::Gpu)?;
                let (seed_x, seed_y) = rastr_ir::post::turbulent_field_seeds(*seed);
                let mut params = Vec::with_capacity(32);
                for value in [
                    *frequency as f32,
                    *octaves as f32,
                    *persistence as f32,
                    *amplitude_px as f32,
                    cycles as f32,
                    f32::from_bits(seed_x),
                    f32::from_bits(seed_y),
                    0.0_f32,
                ] {
                    params.extend_from_slice(&value.to_le_bytes());
                }
                self.run_fs(
                    encoder,
                    "turbulent_displace",
                    wgsl::TURBULENT_DISPLACE_SHADER,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::ZoomBlur {
                center,
                strength,
                samples,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params = Self::pack_f32_params(&[
                    center[0] as f32,
                    center[1] as f32,
                    *strength as f32,
                    *samples as f32,
                ]);
                let shader = format!("{}{}", wgsl::VFX_BILINEAR_FN, wgsl::ZOOM_BLUR_SHADER);
                self.run_fs(
                    encoder,
                    "zoom_blur",
                    &shader,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::Swirl {
                center,
                radius,
                strength,
                angle_deg,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params = Self::pack_f32_params(&[
                    center[0] as f32,
                    center[1] as f32,
                    *radius as f32,
                    *strength as f32,
                    *angle_deg as f32,
                    0.0,
                    0.0,
                    0.0,
                ]);
                let shader = format!("{}{}", wgsl::VFX_BILINEAR_FN, wgsl::SWIRL_SHADER);
                self.run_fs(
                    encoder,
                    "swirl",
                    &shader,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::CircularRipple {
                center,
                frequency,
                amplitude,
                phase,
                radius,
                falloff,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params = Self::pack_f32_params(&[
                    center[0] as f32,
                    center[1] as f32,
                    *frequency as f32,
                    *amplitude as f32,
                    *phase as f32,
                    *radius as f32,
                    *falloff as f32,
                    0.0,
                ]);
                let shader = format!("{}{}", wgsl::VFX_BILINEAR_FN, wgsl::CIRCULAR_RIPPLE_SHADER);
                self.run_fs(
                    encoder,
                    "circular_ripple",
                    &shader,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::EdgeGlow {
                color,
                threshold,
                intensity,
                radius,
            } => {
                let mask = self.scratch_tex(w, h, f16, scratch_base + 1);
                let blurred_h = self.scratch_tex(w, h, f16, scratch_base + 2);
                let blurred = self.scratch_tex(w, h, f16, scratch_base + 3);
                let out = self.scratch_tex(w, h, f16, scratch_base + 4);
                let mask_params = Self::pack_f32_params(&[*threshold as f32, 0.0, 0.0, 0.0]);
                let mask_shader =
                    format!("{}{}", wgsl::VFX_BILINEAR_FN, wgsl::EDGE_GLOW_MASK_SHADER);
                self.run_fs(
                    encoder,
                    "edge_glow_mask",
                    &mask_shader,
                    1,
                    &mask_params,
                    &[&a.view],
                    &mask.view,
                    f16,
                    false,
                )?;
                self.gpu_gaussian_1d(encoder, &mask.view, &blurred_h.view, *radius as f32, true)?;
                self.gpu_gaussian_1d(
                    encoder,
                    &blurred_h.view,
                    &blurred.view,
                    *radius as f32,
                    false,
                )?;
                let combine_params = Self::pack_f32_params(&[
                    f32::from(color[0]) / 255.0,
                    f32::from(color[1]) / 255.0,
                    f32::from(color[2]) / 255.0,
                    *intensity as f32,
                ]);
                self.run_fs(
                    encoder,
                    "edge_glow_combine",
                    wgsl::EDGE_GLOW_COMBINE_SHADER,
                    2,
                    &combine_params,
                    &[&a.view, &blurred.view],
                    &out.view,
                    f16,
                    false,
                )?;
                out
            }
            PostOpV2::ReplaceColor {
                target_color,
                new_color,
                tolerance,
                softness,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params = Self::pack_f32_params(&[
                    f32::from(target_color[0]) / 255.0,
                    f32::from(target_color[1]) / 255.0,
                    f32::from(target_color[2]) / 255.0,
                    *tolerance as f32,
                    f32::from(new_color[0]) / 255.0,
                    f32::from(new_color[1]) / 255.0,
                    f32::from(new_color[2]) / 255.0,
                    *softness as f32,
                ]);
                let shader = format!("{}{}", wgsl::VFX_BILINEAR_FN, wgsl::REPLACE_COLOR_SHADER);
                self.run_fs(
                    encoder,
                    "replace_color",
                    &shader,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::Pixelate { block_size } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params = Self::pack_f32_params(&[*block_size as f32, 0.0, 0.0, 0.0]);
                let shader = format!("{}{}", wgsl::VFX_BILINEAR_FN, wgsl::PIXELATE_SHADER);
                self.run_fs(
                    encoder,
                    "pixelate",
                    &shader,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::SpectralMap { phase, spread, mix } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params =
                    Self::pack_f32_params(&[*phase as f32, *spread as f32, *mix as f32, 0.0]);
                let shader = format!("{}{}", wgsl::VFX_BILINEAR_FN, wgsl::SPECTRAL_MAP_SHADER);
                self.run_fs(
                    encoder,
                    "spectral_map",
                    &shader,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::RadialRays {
                center,
                intensity,
                decay,
                samples,
                threshold,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params = Self::pack_f32_params(&[
                    center[0] as f32,
                    center[1] as f32,
                    *intensity as f32,
                    *decay as f32,
                    *samples as f32,
                    *threshold as f32,
                    0.0,
                    0.0,
                ]);
                let shader = format!("{}{}", wgsl::VFX_BILINEAR_FN, wgsl::RADIAL_RAYS_SHADER);
                self.run_fs(
                    encoder,
                    "radial_rays",
                    &shader,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::HueSaturation {
                hue,
                saturation,
                lightness,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let mut params = Vec::new();
                for value in [*hue as f32, *saturation as f32, *lightness as f32, 0.0] {
                    params.extend_from_slice(&value.to_le_bytes());
                }
                self.run_fs(
                    encoder,
                    "hue_sat",
                    wgsl::HUE_SAT_SHADER,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::Sharpen { amount } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let params = (*amount as f32).to_le_bytes().to_vec();
                self.run_fs(
                    encoder,
                    "sharpen",
                    wgsl::SHARPEN_SHADER,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::GaussianBlur { radius } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let c = self.scratch_tex(w, h, f16, scratch_base + 2);
                self.gpu_gaussian_1d(encoder, &a.view, &b.view, *radius as f32, true)?;
                self.gpu_gaussian_1d(encoder, &b.view, &c.view, *radius as f32, false)?;
                c
            }
            PostOpV2::UnsharpMask {
                amount,
                radius,
                threshold,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let c = self.scratch_tex(w, h, f16, scratch_base + 2);
                let d = self.scratch_tex(w, h, f16, scratch_base + 3);
                self.gpu_gaussian_1d(encoder, &a.view, &b.view, *radius as f32, true)?;
                self.gpu_gaussian_1d(encoder, &b.view, &c.view, *radius as f32, false)?;
                let mut params = Vec::new();
                for value in [*amount as f32, *threshold as f32, 0.0, 0.0] {
                    params.extend_from_slice(&value.to_le_bytes());
                }
                self.run_fs(
                    encoder,
                    "unsharp",
                    wgsl::UNSHARP_SHADER,
                    2,
                    &params,
                    &[&a.view, &c.view],
                    &d.view,
                    f16,
                    false,
                )?;
                d
            }
            PostOpV2::Glow {
                threshold,
                softness,
                radius,
                intensity,
                tint,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1); // working glow
                let c = self.scratch_tex(w, h, f16, scratch_base + 2); // temp
                let d = self.scratch_tex(w, h, f16, scratch_base + 3); // scan1
                let e = self.scratch_tex(w, h, f16, scratch_base + 4); // scan2
                let mut bright_params = Vec::new();
                let (tr, tg, tb, has_tint) = match tint {
                    Some(rgb) => (
                        f32::from(rgb[0]) / 255.0,
                        f32::from(rgb[1]) / 255.0,
                        f32::from(rgb[2]) / 255.0,
                        1.0_f32,
                    ),
                    None => (0.0, 0.0, 0.0, 0.0),
                };
                for value in [
                    *threshold as f32,
                    *softness as f32,
                    0.0,
                    0.0,
                    tr,
                    tg,
                    tb,
                    has_tint,
                ] {
                    bright_params.extend_from_slice(&value.to_le_bytes());
                }
                self.run_fs(
                    encoder,
                    "glow_bright",
                    wgsl::GLOW_BRIGHT_SHADER,
                    1,
                    &bright_params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                let half = ((*radius * 0.5).round() as i64).max(1) as i32;
                for _ in 0..3 {
                    // horizontal box
                    self.gpu_box_blur_1d(
                        encoder,
                        w,
                        h,
                        &b.view,
                        wgpu::TextureFormat::Rgba16Float,
                        &c,
                        &d,
                        &e,
                        half,
                        true,
                    )?;
                    self.gpu_box_blur_1d(
                        encoder,
                        w,
                        h,
                        &c.view,
                        wgpu::TextureFormat::Rgba16Float,
                        &b,
                        &d,
                        &e,
                        half,
                        false,
                    )?;
                }
                let cur = b.clone();
                let combine_params = (*intensity as f32).to_le_bytes().to_vec();
                let f = self.scratch_tex(w, h, f16, scratch_base + 5);
                self.run_fs(
                    encoder,
                    "glow_combine",
                    wgsl::GLOW_COMBINE_SHADER,
                    2,
                    &combine_params,
                    &[&a.view, &cur.view],
                    &f.view,
                    f16,
                    false,
                )?;
                f
            }
            PostOpV2::HazeFlare {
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
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1); // emission
                let c = self.scratch_tex(w, h, f16, scratch_base + 2);
                let d = self.scratch_tex(w, h, f16, scratch_base + 3);
                let e = self.scratch_tex(w, h, f16, scratch_base + 4);
                let f = self.scratch_tex(w, h, f16, scratch_base + 5);
                let emission_params = (*spillage as f32).to_le_bytes().to_vec();
                self.run_fs(
                    encoder,
                    "haze_emission",
                    wgsl::HAZE_EMISSION_SHADER,
                    1,
                    &emission_params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                let soft = softness.clamp(0.0, 1.0);
                let soft_sq = soft * soft;
                let combined_axis = 0.408_248_29 * 1.030_776_56;
                let axis_x = 0.5 * reach + 0.12 * soft_sq;
                let axis_y = 0.24 * soft_sq;
                let sigma_x = axis_x * f64::from(w) * combined_axis;
                let sigma_y = axis_y * f64::from(h) * combined_axis;
                let half_x = ((sigma_x + 0.5).round().max(1.0)) as i32;
                let half_y = ((sigma_y + 0.5).round().max(1.0)) as i32;
                let mut cur = b.clone();
                let mut other = c.clone();
                for _ in 0..3 {
                    if sigma_x > 0.25 {
                        self.gpu_box_blur_1d(
                            encoder, w, h, &cur.view, f16, &other, &d, &e, half_x, true,
                        )?;
                        std::mem::swap(&mut cur, &mut other);
                    }
                    if sigma_y > 0.25 {
                        self.gpu_box_blur_1d(
                            encoder, w, h, &cur.view, f16, &other, &d, &e, half_y, false,
                        )?;
                        std::mem::swap(&mut cur, &mut other);
                    }
                }
                let direct_gain = rastr_ir::post::pow_f64(2.0, *exposure) as f32;
                let reflected_gain = rastr_ir::post::pow_f64(2.0, *reflection_exposure) as f32;
                let mut params = Vec::new();
                for value in [
                    *strength as f32,
                    if *reflection { 1.0_f32 } else { 0.0 },
                    direct_gain,
                    reflected_gain,
                    *tint_r as f32,
                    *tint_g as f32,
                    *tint_b as f32,
                    0.0,
                ] {
                    params.extend_from_slice(&value.to_le_bytes());
                }
                self.run_fs(
                    encoder,
                    "haze_apply",
                    wgsl::HAZE_APPLY_SHADER,
                    2,
                    &params,
                    &[&a.view, &cur.view],
                    &f.view,
                    f16,
                    false,
                )?;
                f
            }
            PostOpV2::HslQualifier {
                hue_center_deg,
                hue_range_deg,
                sat_min,
                sat_max,
                luma_min,
                luma_max,
                softness,
                matte_mode,
            } => {
                let b = self.scratch_tex(w, h, f16, scratch_base + 1);
                let mut params = Vec::with_capacity(32);
                for value in [
                    *hue_center_deg as f32,
                    *hue_range_deg as f32,
                    *sat_min as f32,
                    *sat_max as f32,
                    *luma_min as f32,
                    *luma_max as f32,
                    *softness as f32,
                    f32::from(matte_mode.to_u8()),
                ] {
                    params.extend_from_slice(&value.to_le_bytes());
                }
                self.run_fs(
                    encoder,
                    "hsl_qualifier",
                    wgsl::HSL_QUALIFIER_SHADER,
                    1,
                    &params,
                    &[&a.view],
                    &b.view,
                    f16,
                    false,
                )?;
                b
            }
            PostOpV2::VelocityMotionBlur { .. }
            | PostOpV2::Dof { .. }
            | PostOpV2::Bloom { .. }
            | PostOpV2::HdrBloom { .. }
            | PostOpV2::LensDistortion { .. }
            | PostOpV2::Exposure { .. }
            | PostOpV2::ToneMap { .. }
            | PostOpV2::ColorGrade { .. }
            | PostOpV2::Lut3D { .. }
            | PostOpV2::Curves { .. }
            | PostOpV2::HueCurves { .. }
            | PostOpV2::CustomShader { .. } => {
                return Err(BackendError::Gpu(
                    "HDR post op reached display stage".to_string(),
                ));
            }
        };
        // Convert resulting f16 texture back into the Rgba8Unorm canvas.
        self.run_fs(
            encoder,
            "copy",
            wgsl::COPY_SHADER,
            1,
            &zero,
            &[&result_slot.view],
            &canvas.view,
            wgpu::TextureFormat::Rgba8Unorm,
            false,
        )?;
        Ok(())
    }

    fn gpu_gaussian_1d(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        output: &wgpu::TextureView,
        radius: f32,
        horizontal: bool,
    ) -> Result<(), BackendError> {
        let mut params = Vec::new();
        for value in [radius, if horizontal { 0.0 } else { 1.0 }, 0.0, 0.0] {
            params.extend_from_slice(&value.to_le_bytes());
        }
        self.run_fs(
            encoder,
            "gaussian_1d",
            wgsl::GAUSSIAN_1D_SHADER,
            1,
            &params,
            &[input],
            output,
            wgpu::TextureFormat::Rgba16Float,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gpu_box_blur_1d(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        _w: u32,
        _h: u32,
        input: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        output: &ScratchTex,
        scan1: &ScratchTex,
        scan2: &ScratchTex,
        half: i32,
        horizontal: bool,
    ) -> Result<(), BackendError> {
        let dims = if horizontal { _w } else { _h } as i32;
        let mut offset = 1_i32;
        let mut use_scan1 = true;
        let mut prev = input.clone();
        while offset < dims {
            let target = if use_scan1 { &scan1.view } else { &scan2.view };
            let mut params = Vec::new();
            for value in [offset as f32, if horizontal { 0.0 } else { 1.0 }, 0.0, 0.0] {
                params.extend_from_slice(&value.to_le_bytes());
            }
            self.run_fs(
                encoder,
                "box_scan",
                wgsl::BOX_SCAN_SHADER,
                1,
                &params,
                &[&prev],
                target,
                format,
                false,
            )?;
            prev = target.clone();
            use_scan1 = !use_scan1;
            offset *= 2;
        }
        let mut params = Vec::new();
        for value in [half as f32, if horizontal { 0.0 } else { 1.0 }, 0.0, 0.0] {
            params.extend_from_slice(&value.to_le_bytes());
        }
        self.run_fs(
            encoder,
            "box_finish",
            wgsl::BOX_FINISH_SHADER,
            2,
            &params,
            &[&prev, input],
            &output.view,
            format,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gpu_hdr_bloom(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        hdr_front: usize,
        threshold: f32,
        intensity: f32,
        radius: f32,
    ) -> Result<usize, BackendError> {
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let hdr = self.scratch_tex(w, h, f16, hdr_front);
        let bright = self.scratch_tex(w, h, f16, 90);
        let temp = self.scratch_tex(w, h, f16, 91);
        let out = self.scratch_tex(w, h, f16, 92);
        let bright_params = [threshold, 0.0_f32, 0.0, 0.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>();
        self.run_fs(
            encoder,
            "hdr_bloom_bright",
            wgsl::HDR_BLOOM_BRIGHT_SHADER,
            1,
            &bright_params,
            &[&hdr.view],
            &bright.view,
            f16,
            false,
        )?;
        let h_params = [radius, 0.0_f32, 0.0, 0.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>();
        self.run_fs(
            encoder,
            "hdr_bloom_blur_h",
            wgsl::HDR_BLOOM_BLUR_SHADER,
            1,
            &h_params,
            &[&bright.view],
            &temp.view,
            f16,
            false,
        )?;
        let v_params = [radius, 1.0_f32, 0.0, 0.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>();
        self.run_fs(
            encoder,
            "hdr_bloom_blur_v",
            wgsl::HDR_BLOOM_BLUR_SHADER,
            1,
            &v_params,
            &[&temp.view],
            &bright.view,
            f16,
            false,
        )?;
        let combine_params = [intensity, 0.0_f32, 0.0, 0.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>();
        self.run_fs(
            encoder,
            "hdr_bloom_combine",
            wgsl::HDR_BLOOM_COMBINE_SHADER,
            2,
            &combine_params,
            &[&hdr.view, &bright.view],
            &out.view,
            f16,
            false,
        )?;
        Ok(92)
    }

    #[allow(clippy::too_many_arguments)]
    fn gpu_bloom(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        hdr_front: usize,
        threshold: f32,
        soft_knee: f32,
        intensity: f32,
        octaves: u32,
    ) -> Result<usize, BackendError> {
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let hdr = self.scratch_tex(w, h, f16, hdr_front);
        let candidates = [5_usize, 6, 7, 8, 9, 0, 1];
        let mut slots = candidates.iter().copied().filter(|slot| *slot != hdr_front);
        let work_slot = slots
            .next()
            .ok_or_else(|| BackendError::Gpu("bloom scratch exhausted".to_string()))?;
        let temp_slot = slots
            .next()
            .ok_or_else(|| BackendError::Gpu("bloom scratch exhausted".to_string()))?;
        let sum_a_slot = slots
            .next()
            .ok_or_else(|| BackendError::Gpu("bloom scratch exhausted".to_string()))?;
        let sum_b_slot = slots
            .next()
            .ok_or_else(|| BackendError::Gpu("bloom scratch exhausted".to_string()))?;
        let out_slot = slots
            .next()
            .ok_or_else(|| BackendError::Gpu("bloom scratch exhausted".to_string()))?;
        let work = self.scratch_tex(w, h, f16, work_slot);
        let temp = self.scratch_tex(w, h, f16, temp_slot);
        let mut params = Vec::new();
        for value in [threshold, soft_knee, 0.0, 0.0] {
            params.extend_from_slice(&value.to_le_bytes());
        }
        self.run_fs(
            encoder,
            "bloom_bright",
            wgsl::BLOOM_BRIGHT_SHADER,
            1,
            &params,
            &[&hdr.view],
            &work.view,
            f16,
            false,
        )?;
        // level0 = blur_sigma1(bright) -> work (via temp)
        self.gpu_gaussian_1d(encoder, &work.view, &temp.view, 2.0, true)?;
        self.gpu_gaussian_1d(encoder, &temp.view, &work.view, 2.0, false)?;
        let mut levels: Vec<(ScratchTex, u32, u32)> = vec![(work.clone(), w, h)];
        let mut prev_w = w;
        let mut prev_h = h;
        for level_index in 0..octaves {
            let new_w = prev_w.div_ceil(2).max(1);
            let new_h = prev_h.div_ceil(2).max(1);
            let ds_h = self.scratch_tex(new_w, prev_h, f16, 21);
            let ds_v = self.scratch_tex(new_w, new_h, f16, 22);
            let blur_h = self.scratch_tex(new_w, new_h, f16, 23);
            let level_tex = self.scratch_tex(new_w, new_h, f16, 30 + level_index as usize);
            let prev_view = levels.last().map(|l| l.0.view.clone()).ok_or_else(|| {
                BackendError::Gpu("bloom level stack unexpectedly empty".to_string())
            })?;
            let mut params_h = Vec::new();
            for value in [prev_w as f32, new_w as f32, 0.0, 0.0] {
                params_h.extend_from_slice(&value.to_le_bytes());
            }
            self.run_fs(
                encoder,
                "bloom_downsample",
                wgsl::BLOOM_DOWNSAMPLE_SHADER,
                1,
                &params_h,
                &[&prev_view],
                &ds_h.view,
                f16,
                false,
            )?;
            let mut params_v = Vec::new();
            for value in [prev_h as f32, new_h as f32, 1.0, 0.0] {
                params_v.extend_from_slice(&value.to_le_bytes());
            }
            self.run_fs(
                encoder,
                "bloom_downsample",
                wgsl::BLOOM_DOWNSAMPLE_SHADER,
                1,
                &params_v,
                &[&ds_h.view],
                &ds_v.view,
                f16,
                false,
            )?;
            self.gpu_gaussian_1d(encoder, &ds_v.view, &blur_h.view, 2.0, true)?;
            self.gpu_gaussian_1d(encoder, &blur_h.view, &level_tex.view, 2.0, false)?;
            levels.push((level_tex, new_w, new_h));
            prev_w = new_w;
            prev_h = new_h;
        }
        let mut weights = Vec::with_capacity(levels.len());
        let mut weight = 1.0_f64;
        let mut total = 0.0_f64;
        for _ in 0..levels.len() {
            weights.push(weight);
            total += weight;
            weight *= 0.5;
        }
        let normalized: Vec<f32> = weights.iter().map(|w| (w / total) as f32).collect();
        let sum_a = self.scratch_tex(w, h, f16, sum_a_slot);
        let sum_b = self.scratch_tex(w, h, f16, sum_b_slot);
        let mut params = Vec::new();
        for value in [normalized[0], 0.0, 0.0, 0.0] {
            params.extend_from_slice(&value.to_le_bytes());
        }
        self.run_fs(
            encoder,
            "scale_tex",
            wgsl::SCALE_TEX_SHADER,
            1,
            &params,
            &[&levels[0].0.view],
            &sum_a.view,
            f16,
            false,
        )?;
        let mut front = sum_a.clone();
        let mut back = sum_b.clone();
        for index in 1..levels.len() {
            let (level, src_w, src_h) = &levels[index];
            let mut params = Vec::new();
            for value in [
                *src_w as f32,
                *src_h as f32,
                normalized[index],
                0.0,
                w as f32,
                h as f32,
                0.0,
                0.0,
            ] {
                params.extend_from_slice(&value.to_le_bytes());
            }
            self.run_fs(
                encoder,
                "bloom_upsample_add",
                wgsl::BLOOM_UPSAMPLE_ADD_SHADER,
                2,
                &params,
                &[&front.view, &level.view],
                &back.view,
                f16,
                false,
            )?;
            std::mem::swap(&mut front, &mut back);
        }
        let out = self.scratch_tex(w, h, f16, out_slot);
        let params = intensity.to_le_bytes().to_vec();
        self.run_fs(
            encoder,
            "bloom_combine",
            wgsl::BLOOM_COMBINE_SHADER,
            2,
            &params,
            &[&hdr.view, &front.view],
            &out.view,
            f16,
            false,
        )?;
        Ok(out_slot)
    }
}

fn write_uniform_f32(buf: &mut [u8], offset: usize, value: f32) {
    if let Some(slot) = buf.get_mut(offset..offset + 4) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

fn write_uniform_u32(buf: &mut [u8], offset: usize, value: u32) {
    if let Some(slot) = buf.get_mut(offset..offset + 4) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

fn view_proj_columns(camera: &CameraFrame) -> [f32; 16] {
    let r = camera.right;
    let u = camera.true_up;
    let f = camera.forward;
    let p = camera.pos;
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let a = camera.focal / camera.aspect;
    let b = camera.focal;
    let c = camera.far / (camera.far - camera.near);
    let d = -(camera.far * camera.near) / (camera.far - camera.near);
    let row0 = [a * r[0], a * r[1], a * r[2], -a * dot(r, p)];
    let row1 = [b * u[0], b * u[1], b * u[2], -b * dot(u, p)];
    let row2 = [c * f[0], c * f[1], c * f[2], d - c * dot(f, p)];
    let row3 = [f[0], f[1], f[2], -dot(f, p)];
    [
        row0[0] as f32,
        row1[0] as f32,
        row2[0] as f32,
        row3[0] as f32,
        row0[1] as f32,
        row1[1] as f32,
        row2[1] as f32,
        row3[1] as f32,
        row0[2] as f32,
        row1[2] as f32,
        row2[2] as f32,
        row3[2] as f32,
        row0[3] as f32,
        row1[3] as f32,
        row2[3] as f32,
        row3[3] as f32,
    ]
}

fn build_camera_custom_uniforms(
    header: &FrameHeader,
    camera: &CameraFrame,
    params: &[[f64; 4]; 4],
) -> Vec<u8> {
    let mut buf = vec![0_u8; 112];
    write_uniform_f32(&mut buf, 0, header.width as f32);
    write_uniform_f32(&mut buf, 4, header.height as f32);
    write_uniform_u32(&mut buf, 8, (header.frame_index & 0xFFFF_FFFF) as u32);
    let fps = f64::from(header.rate.num) / f64::from(header.rate.den.max(1));
    write_uniform_f32(&mut buf, 12, fps as f32);
    write_uniform_f32(&mut buf, 16, camera.pos[0] as f32);
    write_uniform_f32(&mut buf, 20, camera.pos[1] as f32);
    write_uniform_f32(&mut buf, 24, camera.pos[2] as f32);
    write_uniform_f32(&mut buf, 28, camera.fov_deg as f32);
    write_uniform_f32(&mut buf, 32, camera.near as f32);
    write_uniform_f32(&mut buf, 36, camera.far as f32);
    for (group, slot) in params.iter().enumerate() {
        for (channel, value) in slot.iter().enumerate() {
            write_uniform_f32(&mut buf, 48 + group * 16 + channel * 4, *value as f32);
        }
    }
    buf
}

fn build_scene3d_custom_uniforms(
    header: &FrameHeader,
    camera: &CameraFrame,
    lighting: &LightingV2,
    shadow: Option<&pbr::ShadowVolume>,
    draw: &DrawCustom3DV2,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let mut buf = vec![0_u8; 368];
    let view_proj = view_proj_columns(camera);
    for (index, value) in view_proj.iter().enumerate() {
        write_uniform_f32(&mut buf, index * 4, *value);
    }
    write_uniform_f32(&mut buf, 64, camera.pos[0] as f32);
    write_uniform_f32(&mut buf, 68, camera.pos[1] as f32);
    write_uniform_f32(&mut buf, 72, camera.pos[2] as f32);
    write_uniform_f32(&mut buf, 76, 1.0);
    write_uniform_f32(&mut buf, 80, width as f32);
    write_uniform_f32(&mut buf, 84, height as f32);
    write_uniform_f32(&mut buf, 88, (header.frame_index & 0xFFFF_FFFF) as f32);
    let fps = f64::from(header.rate.num) / f64::from(header.rate.den.max(1));
    write_uniform_f32(&mut buf, 92, fps as f32);
    write_uniform_f32(&mut buf, 96, camera.near as f32);
    write_uniform_f32(&mut buf, 100, camera.far as f32);
    write_uniform_f32(&mut buf, 104, draw.size_world as f32);
    write_uniform_f32(&mut buf, 108, camera.far as f32);
    for (axis, value) in draw.bounds_min.iter().enumerate() {
        write_uniform_f32(&mut buf, 112 + axis * 4, *value as f32);
    }
    write_uniform_f32(&mut buf, 124, draw.instances as f32);
    for (axis, value) in draw.bounds_max.iter().enumerate() {
        write_uniform_f32(&mut buf, 128 + axis * 4, *value as f32);
    }
    write_uniform_f32(&mut buf, 140, draw.speed as f32);
    write_uniform_u32(&mut buf, 144, (draw.seed & 0xFFFF_FFFF) as u32);
    write_uniform_u32(&mut buf, 148, (draw.seed >> 32) as u32);
    let ambient = pbr::environment_radiance(&lighting.ambient);
    write_uniform_f32(&mut buf, 160, ambient[0] as f32);
    write_uniform_f32(&mut buf, 164, ambient[1] as f32);
    write_uniform_f32(&mut buf, 168, ambient[2] as f32);
    write_uniform_f32(&mut buf, 172, if shadow.is_some() { 1.0 } else { 0.0 });
    let (dir_dir, dir_color) = match &lighting.directional {
        Some(dir) => (
            [
                dir.dir[0] as f32,
                dir.dir[1] as f32,
                dir.dir[2] as f32,
                dir.intensity as f32,
            ],
            [
                dir.color[0] as f32,
                dir.color[1] as f32,
                dir.color[2] as f32,
                if dir.cast_shadow { 1.0 } else { 0.0 },
            ],
        ),
        None => ([0.0; 4], [0.0; 4]),
    };
    for (index, value) in dir_dir.iter().enumerate() {
        write_uniform_f32(&mut buf, 176 + index * 4, *value);
    }
    for (index, value) in dir_color.iter().enumerate() {
        write_uniform_f32(&mut buf, 192 + index * 4, *value);
    }
    let (basis_right, basis_up, basis_fwd, bounds) = match shadow {
        Some(frame) => (
            [
                frame.basis.right[0] as f32,
                frame.basis.right[1] as f32,
                frame.basis.right[2] as f32,
                frame.min_x as f32,
            ],
            [
                frame.basis.up[0] as f32,
                frame.basis.up[1] as f32,
                frame.basis.up[2] as f32,
                frame.max_x as f32,
            ],
            [
                frame.basis.forward[0] as f32,
                frame.basis.forward[1] as f32,
                frame.basis.forward[2] as f32,
                frame.min_y as f32,
            ],
            [
                frame.max_y as f32,
                frame.min_z as f32,
                frame.max_z as f32,
                frame.size as f32,
            ],
        ),
        None => ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]),
    };
    for (index, value) in basis_right.iter().enumerate() {
        write_uniform_f32(&mut buf, 208 + index * 4, *value);
    }
    for (index, value) in basis_up.iter().enumerate() {
        write_uniform_f32(&mut buf, 224 + index * 4, *value);
    }
    for (index, value) in basis_fwd.iter().enumerate() {
        write_uniform_f32(&mut buf, 240 + index * 4, *value);
    }
    for (index, value) in bounds.iter().enumerate() {
        write_uniform_f32(&mut buf, 256 + index * 4, *value);
    }
    for (axis, value) in camera.right.iter().enumerate() {
        write_uniform_f32(&mut buf, 272 + axis * 4, *value as f32);
    }
    write_uniform_f32(&mut buf, 284, camera.aspect as f32);
    for (axis, value) in camera.true_up.iter().enumerate() {
        write_uniform_f32(&mut buf, 288 + axis * 4, *value as f32);
    }
    write_uniform_f32(&mut buf, 300, camera.focal as f32);
    for (group, slot) in draw.params.iter().enumerate() {
        for (channel, value) in slot.iter().enumerate() {
            write_uniform_f32(&mut buf, 304 + group * 16 + channel * 4, *value as f32);
        }
    }
    buf
}

fn texture_binding(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// Reports the wgpu adapters visible to this host as deterministic text.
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
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
        },
        None,
    ))
    .map_err(|error| BackendError::Gpu(format!("request_device failed: {error}")))?;
    Ok((device, queue))
}

fn create_white_depth_view(device: &wgpu::Device) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rastr-v2-gpu-white-depth"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_mesh_pipeline(
    device: &wgpu::Device,
    mesh_bgl: &wgpu::BindGroupLayout,
    depth: DepthMode,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rastr-v2-gpu-mesh-shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl::MESH_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("rastr-v2-gpu-mesh-layout"),
        bind_group_layouts: &[mesh_bgl],
        push_constant_ranges: &[],
    });
    let vertex_attributes = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 16,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 28,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 40,
            shader_location: 3,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 48,
            shader_location: 4,
        },
    ];
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: 64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attributes,
    };
    let (depth_write_enabled, depth_compare) = match depth {
        DepthMode::Off => (false, wgpu::CompareFunction::Always),
        DepthMode::TestNoWrite => (false, wgpu::CompareFunction::LessEqual),
        DepthMode::TestWrite => (true, wgpu::CompareFunction::LessEqual),
    };
    let color_blend = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
    let depth_z_blend = Some(wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Min,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Min,
        },
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("rastr-v2-gpu-mesh-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_mesh"),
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
            depth_write_enabled,
            depth_compare,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: color_blend,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: depth_z_blend,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        }),
        multiview: None,
        cache: None,
    })
}

fn create_mesh_pipelines(
    device: &wgpu::Device,
    mesh_bgl: &wgpu::BindGroupLayout,
) -> HashMap<u8, wgpu::RenderPipeline> {
    let mut map = HashMap::new();
    for (key, depth) in [
        (0_u8, DepthMode::Off),
        (1_u8, DepthMode::TestNoWrite),
        (2_u8, DepthMode::TestWrite),
    ] {
        map.insert(key, create_mesh_pipeline(device, mesh_bgl, depth));
    }
    map
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mantissa;
        let mut e: i32 = -14;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        let frac = (m & 0x3ff) << 13;
        let exp_bits = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | exp_bits | frac);
    }
    if exponent == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13));
    }
    f32::from_bits(sign | (((exponent + 112) << 23) | (mantissa << 13)))
}

#[allow(clippy::too_many_arguments)]
fn record_aov_noninst_passes(
    encoder: &mut wgpu::CommandEncoder,
    depth_out: &wgpu::TextureView,
    normal_out: &wgpu::TextureView,
    albedo_out: &wgpu::TextureView,
    emission_out: &wgpu::TextureView,
    velocity_out: &wgpu::TextureView,
    depth_stencil: &wgpu::TextureView,
    pipeline_a: &wgpu::RenderPipeline,
    pipeline_b: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    vertex_buffer: &wgpu::Buffer,
    vertex_offset: u64,
    vertex_len: u64,
    vertex_count: u32,
) {
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-aov-mesh-a"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: depth_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: normal_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: albedo_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_stencil,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline_a);
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_vertex_buffer(
            0,
            vertex_buffer.slice(vertex_offset..vertex_offset + vertex_len),
        );
        pass.draw(0..vertex_count, 0..1);
    }
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-aov-mesh-b"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: emission_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: velocity_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_stencil,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline_b);
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_vertex_buffer(
            0,
            vertex_buffer.slice(vertex_offset..vertex_offset + vertex_len),
        );
        pass.draw(0..vertex_count, 0..1);
    }
}

#[allow(clippy::too_many_arguments)]
fn record_aov_inst_passes(
    encoder: &mut wgpu::CommandEncoder,
    depth_out: &wgpu::TextureView,
    normal_out: &wgpu::TextureView,
    albedo_out: &wgpu::TextureView,
    emission_out: &wgpu::TextureView,
    velocity_out: &wgpu::TextureView,
    depth_stencil: &wgpu::TextureView,
    pipeline_a: &wgpu::RenderPipeline,
    pipeline_b: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    vertex_buffer: &wgpu::Buffer,
    mesh_offset: u64,
    mesh_len: u64,
    instance_offset: u64,
    instance_len: u64,
    vertex_count: u32,
    instance_count: u32,
) {
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-aov-inst-a"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: depth_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: normal_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: albedo_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_stencil,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline_a);
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_vertex_buffer(0, vertex_buffer.slice(mesh_offset..mesh_offset + mesh_len));
        pass.set_vertex_buffer(
            1,
            vertex_buffer.slice(instance_offset..instance_offset + instance_len),
        );
        pass.draw(0..vertex_count, 0..instance_count);
    }
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rastr-v2-gpu-aov-inst-b"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: emission_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: velocity_out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_stencil,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline_b);
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_vertex_buffer(0, vertex_buffer.slice(mesh_offset..mesh_offset + mesh_len));
        pass.set_vertex_buffer(
            1,
            vertex_buffer.slice(instance_offset..instance_offset + instance_len),
        );
        pass.draw(0..vertex_count, 0..instance_count);
    }
}

fn aov_uniform_bytes(
    material: &PbrMaterialV2,
    opacity: f64,
    velocity: [f64; 2],
    camera: &CameraFrame,
    flags: [f32; 4],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 * 16);
    let fields: [[f32; 4]; 9] = [
        [
            material.base_color[0] as f32,
            material.base_color[1] as f32,
            material.base_color[2] as f32,
            opacity as f32,
        ],
        [
            material.emissive[0] as f32,
            material.emissive[1] as f32,
            material.emissive[2] as f32,
            0.0,
        ],
        [velocity[0] as f32, velocity[1] as f32, 0.0, 0.0],
        [
            camera.pos[0] as f32,
            camera.pos[1] as f32,
            camera.pos[2] as f32,
            0.0,
        ],
        [
            camera.right[0] as f32,
            camera.right[1] as f32,
            camera.right[2] as f32,
            0.0,
        ],
        [
            camera.true_up[0] as f32,
            camera.true_up[1] as f32,
            camera.true_up[2] as f32,
            0.0,
        ],
        [
            camera.forward[0] as f32,
            camera.forward[1] as f32,
            camera.forward[2] as f32,
            0.0,
        ],
        [
            camera.focal as f32,
            camera.aspect as f32,
            camera.near as f32,
            camera.far as f32,
        ],
        flags,
    ];
    for field in fields {
        for value in field {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out
}

fn build_aov_instanced_mesh_vertex_bytes(
    mesh: &MeshV2,
    op_index: usize,
) -> Result<(Vec<u8>, u32), BackendError> {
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
    let mut out = Vec::with_capacity(mesh.indices.len() * 32);
    let mut vertex_count: u32 = 0;
    for triangle in mesh.indices.chunks_exact(3) {
        let mut positions = [[0.0_f64; 3]; 3];
        let mut normals = [[0.0_f64; 3]; 3];
        for (corner, &index) in triangle.iter().enumerate() {
            let vertex_index = index as usize;
            let vertex =
                mesh.vertices
                    .get(vertex_index)
                    .copied()
                    .ok_or_else(|| BackendError::V2State {
                        op_index,
                        message: format!("mesh {} index {index} out of range", mesh.id),
                    })?;
            positions[corner] = vertex;
            normals[corner] = if mesh.normals.is_empty() {
                [0.0, 0.0, 0.0]
            } else {
                mesh.normals
                    .get(vertex_index)
                    .copied()
                    .ok_or_else(|| BackendError::V2State {
                        op_index,
                        message: format!("mesh {} normal index {index} out of range", mesh.id),
                    })?
            };
        }
        if mesh.normals.is_empty() {
            let e1 = [
                positions[1][0] - positions[0][0],
                positions[1][1] - positions[0][1],
                positions[1][2] - positions[0][2],
            ];
            let e2 = [
                positions[2][0] - positions[0][0],
                positions[2][1] - positions[0][1],
                positions[2][2] - positions[0][2],
            ];
            let cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let len_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
            let face = if len_sq > 1.0e-24 && len_sq.is_finite() {
                let inv = 1.0 / len_sq.sqrt();
                [cross[0] * inv, cross[1] * inv, cross[2] * inv]
            } else {
                [0.0, 0.0, 1.0]
            };
            normals = [face, face, face];
        }
        for (corner, &index) in triangle.iter().enumerate() {
            let uv = mesh
                .texcoords
                .get(index as usize)
                .copied()
                .unwrap_or([0.0, 0.0]);
            for value in positions[corner] {
                out.extend_from_slice(&(value as f32).to_le_bytes());
            }
            for value in normals[corner] {
                out.extend_from_slice(&(value as f32).to_le_bytes());
            }
            for value in uv {
                out.extend_from_slice(&(value as f32).to_le_bytes());
            }
            vertex_count = vertex_count.saturating_add(1);
        }
    }
    Ok((out, vertex_count))
}

fn create_mesh_instanced_pipeline(
    device: &wgpu::Device,
    mesh_bgl: &wgpu::BindGroupLayout,
    depth: DepthMode,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rastr-v2-gpu-mesh-instanced-shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl::MESH_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("rastr-v2-gpu-mesh-instanced-layout"),
        bind_group_layouts: &[mesh_bgl],
        push_constant_ranges: &[],
    });
    let mesh_attributes = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 12,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 24,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 32,
            shader_location: 3,
        },
    ];
    let mesh_layout = wgpu::VertexBufferLayout {
        array_stride: 48,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &mesh_attributes,
    };
    let instance_attributes: Vec<wgpu::VertexAttribute> = (0..8)
        .map(|index| wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: index * 16,
            shader_location: 4 + index as u32,
        })
        .collect();
    let instance_layout = wgpu::VertexBufferLayout {
        array_stride: 128,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &instance_attributes,
    };
    let (depth_write_enabled, depth_compare) = match depth {
        DepthMode::Off => (false, wgpu::CompareFunction::Always),
        DepthMode::TestNoWrite => (false, wgpu::CompareFunction::LessEqual),
        DepthMode::TestWrite => (true, wgpu::CompareFunction::LessEqual),
    };
    let color_blend = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
    let depth_z_blend = Some(wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Min,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Min,
        },
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("rastr-v2-gpu-mesh-instanced-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_mesh_inst"),
            compilation_options: Default::default(),
            buffers: &[mesh_layout, instance_layout],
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
            depth_write_enabled,
            depth_compare,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: color_blend,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: depth_z_blend,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        }),
        multiview: None,
        cache: None,
    })
}

fn create_mesh_instanced_pipelines(
    device: &wgpu::Device,
    mesh_bgl: &wgpu::BindGroupLayout,
) -> HashMap<u8, wgpu::RenderPipeline> {
    let mut map = HashMap::new();
    for (key, depth) in [
        (0_u8, DepthMode::Off),
        (1_u8, DepthMode::TestNoWrite),
        (2_u8, DepthMode::TestWrite),
    ] {
        map.insert(key, create_mesh_instanced_pipeline(device, mesh_bgl, depth));
    }
    map
}

fn create_aov_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("rastr-v2-gpu-aov-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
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
    })
}

fn create_aov_pipeline(
    device: &wgpu::Device,
    aov_bgl: &wgpu::BindGroupLayout,
    instanced: bool,
    stage: u8,
) -> wgpu::RenderPipeline {
    const AOV_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 16,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 28,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 40,
            shader_location: 3,
        },
    ];
    const AOV_MESH_ATTRIBUTES: [wgpu::VertexAttribute; 3] = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 12,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 24,
            shader_location: 2,
        },
    ];
    const AOV_INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 8] = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 0,
            shader_location: 3,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 16,
            shader_location: 4,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 32,
            shader_location: 5,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 48,
            shader_location: 6,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 64,
            shader_location: 7,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 80,
            shader_location: 8,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 96,
            shader_location: 9,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 112,
            shader_location: 10,
        },
    ];
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rastr-v2-gpu-aov-shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl::AOV_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("rastr-v2-gpu-aov-layout"),
        bind_group_layouts: &[aov_bgl],
        push_constant_ranges: &[],
    });
    let layouts: Vec<wgpu::VertexBufferLayout<'_>> = if instanced {
        vec![
            wgpu::VertexBufferLayout {
                array_stride: 32,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &AOV_MESH_ATTRIBUTES,
            },
            wgpu::VertexBufferLayout {
                array_stride: 128,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &AOV_INSTANCE_ATTRIBUTES,
            },
        ]
    } else {
        vec![wgpu::VertexBufferLayout {
            array_stride: 48,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &AOV_VERTEX_ATTRIBUTES,
        }]
    };
    let target_count = if stage == 0 { 3 } else { 2 };
    let targets: Vec<Option<wgpu::ColorTargetState>> = (0..target_count)
        .map(|_| {
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        })
        .collect();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("rastr-v2-gpu-aov-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some(if instanced { "vs_aov_inst" } else { "vs_aov" }),
            compilation_options: Default::default(),
            buffers: &layouts,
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
            entry_point: Some(if stage == 0 { "fs_aov_a" } else { "fs_aov_b" }),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview: None,
        cache: None,
    })
}

fn create_shadow_pipeline(device: &wgpu::Device) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rastr-v2-gpu-shadow-shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl::SHADOW_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("rastr-v2-gpu-shadow-layout"),
        bind_group_layouts: &[],
        push_constant_ranges: &[],
    });
    let vertex_attributes = [wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 0,
        shader_location: 0,
    }];
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: 16,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attributes,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("rastr-v2-gpu-shadow-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_shadow"),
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
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: None,
        multiview: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_mesh_uniforms(
    material: &PbrMaterialV2,
    lighting: &LightingV2,
    shadow: Option<&pbr::ShadowVolume>,
    camera: &CameraFrame,
    opacity: u8,
    draw_velocity: Option<[f64; 2]>,
    tex_flags: [f32; 4],
    env_params: [f32; 4],
) -> MeshUniforms {
    let ambient_radiance = pbr::environment_radiance(&lighting.ambient);
    let (dir_dir, dir_color) = match &lighting.directional {
        Some(dir) => (
            [
                dir.dir[0] as f32,
                dir.dir[1] as f32,
                dir.dir[2] as f32,
                dir.intensity as f32,
            ],
            [
                dir.color[0] as f32,
                dir.color[1] as f32,
                dir.color[2] as f32,
                if dir.cast_shadow { 1.0 } else { 0.0 },
            ],
        ),
        None => ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
    };
    let (basis_right, basis_up, basis_fwd, bounds) = match shadow {
        Some(frame) => (
            [
                frame.basis.right[0] as f32,
                frame.basis.right[1] as f32,
                frame.basis.right[2] as f32,
                frame.min_x as f32,
            ],
            [
                frame.basis.up[0] as f32,
                frame.basis.up[1] as f32,
                frame.basis.up[2] as f32,
                frame.max_x as f32,
            ],
            [
                frame.basis.forward[0] as f32,
                frame.basis.forward[1] as f32,
                frame.basis.forward[2] as f32,
                frame.min_y as f32,
            ],
            [
                frame.max_y as f32,
                frame.min_z as f32,
                frame.max_z as f32,
                frame.size as f32,
            ],
        ),
        None => (
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ),
    };
    let mut point_lights = [[0.0_f32; 4]; 64];
    for (index, light) in lighting
        .point_lights
        .iter()
        .take(rastr_ir::v2::MAX_POINT_LIGHTS_V2)
        .enumerate()
    {
        point_lights[index * 2] = [
            light.pos[0] as f32,
            light.pos[1] as f32,
            light.pos[2] as f32,
            light.range as f32,
        ];
        point_lights[index * 2 + 1] = [
            light.color[0] as f32,
            light.color[1] as f32,
            light.color[2] as f32,
            light.intensity as f32,
        ];
    }
    let mut spot_lights = [[0.0_f32; 4]; 128];
    for (index, light) in lighting
        .spot_lights
        .iter()
        .take(rastr_ir::v2::MAX_SPOT_LIGHTS_V2)
        .enumerate()
    {
        spot_lights[index * 4] = [
            light.pos[0] as f32,
            light.pos[1] as f32,
            light.pos[2] as f32,
            light.range as f32,
        ];
        spot_lights[index * 4 + 1] = [
            light.target[0] as f32,
            light.target[1] as f32,
            light.target[2] as f32,
            light.inner_angle_deg as f32,
        ];
        spot_lights[index * 4 + 2] = [
            light.color[0] as f32,
            light.color[1] as f32,
            light.color[2] as f32,
            light.intensity as f32,
        ];
        spot_lights[index * 4 + 3] = [light.outer_angle_deg as f32, 0.0, 0.0, 0.0];
    }
    let velocity = draw_velocity.unwrap_or([0.0, 0.0]);
    MeshUniforms {
        base_color: [
            material.base_color[0] as f32,
            material.base_color[1] as f32,
            material.base_color[2] as f32,
            material.metallic as f32,
        ],
        emissive: [
            material.emissive[0] as f32,
            material.emissive[1] as f32,
            material.emissive[2] as f32,
            material.roughness as f32,
        ],
        camera_pos: [
            camera.pos[0] as f32,
            camera.pos[1] as f32,
            camera.pos[2] as f32,
            f64::from(opacity) as f32 / 255.0,
        ],
        ambient: [
            ambient_radiance[0] as f32,
            ambient_radiance[1] as f32,
            ambient_radiance[2] as f32,
            if shadow.is_some() { 1.0 } else { 0.0 },
        ],
        dir_dir,
        dir_color,
        basis_right,
        basis_up,
        basis_fwd,
        bounds,
        tex_flags,
        env_params,
        light_counts: [
            lighting.point_lights.len() as f32,
            lighting.spot_lights.len() as f32,
            0.0,
            0.0,
        ],
        mesh_velocity: [velocity[0] as f32, velocity[1] as f32, 0.0, 0.0],
        cam_right: [
            camera.right[0] as f32,
            camera.right[1] as f32,
            camera.right[2] as f32,
            0.0,
        ],
        cam_up: [
            camera.true_up[0] as f32,
            camera.true_up[1] as f32,
            camera.true_up[2] as f32,
            0.0,
        ],
        cam_fwd: [
            camera.forward[0] as f32,
            camera.forward[1] as f32,
            camera.forward[2] as f32,
            0.0,
        ],
        cam_params: [
            camera.focal as f32,
            camera.aspect as f32,
            camera.near as f32,
            camera.far as f32,
        ],
        point_lights,
        spot_lights,
    }
}

fn mesh_uniform_bytes(uniforms: &MeshUniforms) -> Vec<u8> {
    uniforms
        .base_color
        .iter()
        .chain(uniforms.emissive.iter())
        .chain(uniforms.camera_pos.iter())
        .chain(uniforms.ambient.iter())
        .chain(uniforms.dir_dir.iter())
        .chain(uniforms.dir_color.iter())
        .chain(uniforms.basis_right.iter())
        .chain(uniforms.basis_up.iter())
        .chain(uniforms.basis_fwd.iter())
        .chain(uniforms.bounds.iter())
        .chain(uniforms.tex_flags.iter())
        .chain(uniforms.env_params.iter())
        .chain(uniforms.light_counts.iter())
        .chain(uniforms.mesh_velocity.iter())
        .chain(uniforms.cam_right.iter())
        .chain(uniforms.cam_up.iter())
        .chain(uniforms.cam_fwd.iter())
        .chain(uniforms.cam_params.iter())
        .chain(uniforms.point_lights.iter().flatten())
        .chain(uniforms.spot_lights.iter().flatten())
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn create_solid_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pixel: [u8; 4],
) -> wgpu::TextureView {
    let gpu_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rastr-v2-gpu-solid"),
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
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &gpu_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixel,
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

fn create_white_view(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    create_solid_view(device, queue, [255_u8; 4])
}

fn create_float_dummy_view(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let data = [[1.0_f32, 1.0, 1.0, 1.0]];
    create_rgba32f_view(device, queue, 1, 1, &data)
}

fn create_rgba32f_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    pixels: &[[f32; 4]],
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rastr-v2-gpu-env-table"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut bytes = Vec::with_capacity(pixels.len() * 16);
    for pixel in pixels {
        for value in pixel {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 16),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

/// Executes a validated v0.2 frame program on the host GPU via `wgpu`.
///
/// This convenience wrapper creates a fresh executor per call; use
/// [`GpuExecutorV2`] to reuse one device/pipeline/texture cache across frames.
pub fn execute_frame_v2_gpu(
    program: &ProgramV2,
    pool: &ResourcePoolV2,
) -> Result<Vec<u8>, BackendError> {
    let mut executor = GpuExecutorV2::new()?;
    executor.execute(program, pool)
}
