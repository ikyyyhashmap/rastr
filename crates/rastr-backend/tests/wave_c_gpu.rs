//! Wave C GPU-vs-CPU parity tests: hardware-instanced `DrawMesh3DInstanced`,
//! opt-in linear-HDR `hdr_bloom`, and AOV breakdown pass export.
#![cfg(feature = "gpu")]

use rastr_backend::{
    AovPassV2, execute_frame_v2, execute_frame_v2_aov, execute_frame_v2_gpu, probe_gpu_adapter,
    visualize_aov,
};
use rastr_ir::v2::{
    AmbientLightV2, CameraV2, DirectionalLightV2, DrawMesh3DInstancedV2, DrawMesh3DV2,
    InstanceBufferV2, LightingV2, MeshInstanceV2, MeshV2, OpV2, PbrMaterialV2, PointLightV2,
    PostOpV2, ProgramV2, ResourcePoolV2, SpotLightV2, ToneMapMode,
};
use rastr_ir::{FrameHeader, Rational};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn header(width: u32, height: u32) -> FrameHeader {
    FrameHeader {
        width,
        height,
        frame_index: 0,
        rate: Rational { num: 24, den: 1 },
    }
}

fn camera() -> CameraV2 {
    CameraV2 {
        pos: [0.0, 0.4, 6.5],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 45.0,
        near: 0.1,
        far: 100.0,
    }
}

fn lighting() -> LightingV2 {
    LightingV2 {
        directional: Some(DirectionalLightV2 {
            dir: [0.5, 1.0, 0.4],
            color: [1.0, 0.96, 0.9],
            intensity: 2.2,
            cast_shadow: true,
        }),
        ambient: AmbientLightV2 {
            color: [0.4, 0.5, 0.7],
            intensity: 0.35,
        },
        environment: None,
        shadow_map_size: 128,
        point_lights: vec![PointLightV2 {
            pos: [2.0, 1.5, 2.0],
            color: [0.4, 0.6, 1.0],
            intensity: 5.0,
            range: 8.0,
        }],
        spot_lights: vec![SpotLightV2 {
            pos: [-2.0, 2.0, 2.5],
            target: [0.0, 0.0, 0.0],
            color: [1.0, 0.5, 0.8],
            intensity: 6.0,
            range: 9.0,
            inner_angle_deg: 18.0,
            outer_angle_deg: 34.0,
        }],
    }
}

fn material(emissive: [f64; 3]) -> PbrMaterialV2 {
    PbrMaterialV2 {
        base_color: [0.75, 0.45, 0.25],
        metallic: 0.15,
        roughness: 0.38,
        emissive,
        base_color_texture: None,
        metallic_roughness_texture: None,
        normal_map: None,
        normal_scale: 1.0,
    }
}

fn cube_mesh() -> Result<MeshV2, Box<dyn std::error::Error>> {
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    let faces: [([f64; 3], [[f64; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [1.0, -1.0, 1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-1.0, -1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [-1.0, 1.0, -1.0],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
                [-1.0, -1.0, 1.0],
            ],
        ),
    ];
    for (normal, corners) in faces {
        let base = u32::try_from(vertices.len())?;
        for corner in corners {
            vertices.push(corner);
            normals.push(normal);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Ok(MeshV2::new(0, vertices, indices, normals, Vec::new())?)
}

fn translation_matrix(x: f64, y: f64, z: f64, scale: f64) -> [[f64; 4]; 4] {
    [
        [scale, 0.0, 0.0, x],
        [0.0, scale, 0.0, y],
        [0.0, 0.0, scale, z],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn scene() -> Result<(ProgramV2, ResourcePoolV2), Box<dyn std::error::Error>> {
    let mesh = cube_mesh()?;
    let instances = InstanceBufferV2::new(
        0,
        vec![
            MeshInstanceV2 {
                transform: translation_matrix(-1.6, 0.0, 0.0, 0.45),
                tint: [1.0, 0.9, 0.8, 1.0],
            },
            MeshInstanceV2 {
                transform: translation_matrix(0.0, 0.35, 0.2, 0.55),
                tint: [0.6, 0.9, 1.4, 1.0],
            },
            MeshInstanceV2 {
                transform: translation_matrix(1.7, -0.2, -0.3, 0.4),
                tint: [1.2, 0.5, 0.7, 1.0],
            },
        ],
    )?;
    let pool = ResourcePoolV2 {
        meshes: vec![mesh],
        instances: vec![instances],
        ..ResourcePoolV2::default()
    };
    let ops = vec![
        OpV2::BeginShutter {
            samples: 1,
            background: [5, 7, 10],
        },
        OpV2::SetCamera(camera()),
        OpV2::SetLighting(lighting()),
        OpV2::DrawMesh3D(DrawMesh3DV2 {
            mesh: 0,
            transform: translation_matrix(0.0, -0.4, 1.2, 0.35),
            material: material([0.0, 0.0, 0.0]),
            opacity: 255,
            depth_test: true,
            velocity: None,
        }),
        OpV2::DrawMesh3DInstanced(DrawMesh3DInstancedV2 {
            mesh: 0,
            instances: 0,
            material: material([4.0, 0.8, 3.0]),
            opacity: 255,
            depth_test: true,
            velocity: Some([5.0, -3.0]),
        }),
        OpV2::EndShutterSample,
        OpV2::PostOp(PostOpV2::HdrBloom {
            threshold: 1.2,
            intensity: 0.8,
            radius: 4.0,
        }),
        OpV2::PostOp(PostOpV2::ToneMap {
            mode: ToneMapMode::AcesFilmic,
        }),
    ];
    Ok((
        ProgramV2 {
            header: header(96, 64),
            ops,
        },
        pool,
    ))
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return f64::INFINITY;
    }
    let total: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum();
    total as f64 / a.len() as f64
}

#[test]
fn instanced_hdr_bloom_and_aov_gpu_parity() -> TestResult {
    match probe_gpu_adapter() {
        Ok(info) => println!("wgpu adapter probe:\n{info}"),
        Err(error) => {
            println!("GPU parity test skipped: {error}");
            return Ok(());
        }
    }
    let (program, pool) = scene()?;
    let cpu_beauty = execute_frame_v2(&program, &pool)?;
    let gpu_beauty_plain = execute_frame_v2_gpu(&program, &pool)?;
    let beauty_mae = mean_abs_diff(&cpu_beauty, &gpu_beauty_plain);
    println!("Wave C instanced + hdr_bloom GPU parity MAE={beauty_mae:.6}");
    assert!(
        beauty_mae <= 1.0,
        "GPU instanced + hdr_bloom parity MAE must be <= 1.0, got {beauty_mae:.6}"
    );
    let mut executor = rastr_backend::GpuExecutorV2::new()?;
    let passes = AovPassV2::all();
    let (gpu_beauty_aov, gpu_aov) = executor.execute_aov(&program, &pool, &passes)?;
    assert_eq!(
        gpu_beauty_plain, gpu_beauty_aov,
        "AOV export must leave the GPU beauty framebuffer bit-identical"
    );
    let (_, cpu_aov) = execute_frame_v2_aov(&program, &pool, &passes)?;
    for pass in passes {
        let cpu_plane = cpu_aov
            .get(pass)
            .ok_or_else(|| format!("CPU AOV missing {}", pass.token()))?;
        let gpu_plane = gpu_aov
            .get(pass)
            .ok_or_else(|| format!("GPU AOV missing {}", pass.token()))?;
        assert_eq!(cpu_plane.len(), 96 * 64 * 4);
        assert_eq!(gpu_plane.len(), 96 * 64 * 4);
        let cpu_img = visualize_aov(pass, 96, 64, cpu_plane);
        let gpu_img = visualize_aov(pass, 96, 64, gpu_plane);
        let mae = mean_abs_diff(&cpu_img, &gpu_img);
        println!("AOV {} GPU-vs-CPU MAE={mae:.6}", pass.token());
        assert!(
            mae <= 1.0,
            "AOV pass {} GPU-vs-CPU MAE must be <= 1.0, got {mae:.6}",
            pass.token()
        );
        let min = gpu_img.iter().copied().min().unwrap_or(0);
        let max = gpu_img.iter().copied().max().unwrap_or(0);
        assert!(
            max.saturating_sub(min) > 8,
            "GPU AOV pass {} must be non-trivial",
            pass.token()
        );
    }
    Ok(())
}
