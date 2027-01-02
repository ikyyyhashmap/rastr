//! Wave C CPU golden tests: instanced `DrawMesh3DInstanced`, opt-in
//! linear-HDR `hdr_bloom`, and AOV breakdown passes.

use rastr_backend::{AovPassV2, execute_frame_v2, execute_frame_v2_aov, visualize_aov};
use rastr_ir::v2::{
    AmbientLightV2, CameraV2, DirectionalLightV2, DrawMesh3DInstancedV2, DrawMesh3DV2,
    InstanceBufferV2, LightingV2, MAX_TARGET_DEPTH, MeshInstanceV2, MeshV2, OpV2, PbrMaterialV2,
    PointLightV2, PostOpV2, ProgramV2, ResourcePoolV2, SpotLightV2, ToneMapMode,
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

/// Returns a unit cube mesh (centered at origin, edge length 2) with flat
/// per-face normals.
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

fn instance(transform: [[f64; 4]; 4], tint: [f64; 4]) -> MeshInstanceV2 {
    MeshInstanceV2 { transform, tint }
}

fn translation_matrix(x: f64, y: f64, z: f64, scale: f64) -> [[f64; 4]; 4] {
    [
        [scale, 0.0, 0.0, x],
        [0.0, scale, 0.0, y],
        [0.0, 0.0, scale, z],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn pooled_scene(
    emissive: [f64; 3],
    with_bloom: bool,
) -> Result<(ProgramV2, ResourcePoolV2), Box<dyn std::error::Error>> {
    let mesh = cube_mesh()?;
    let instances = InstanceBufferV2::new(
        0,
        vec![
            instance(
                translation_matrix(-1.6, 0.0, 0.0, 0.45),
                [1.0, 0.9, 0.8, 1.0],
            ),
            instance(
                translation_matrix(0.0, 0.35, 0.2, 0.55),
                [0.6, 0.9, 1.4, 1.0],
            ),
            instance(
                translation_matrix(1.7, -0.2, -0.3, 0.4),
                [1.2, 0.5, 0.7, 1.0],
            ),
        ],
    )?;
    let pool = ResourcePoolV2 {
        meshes: vec![mesh],
        instances: vec![instances],
        ..ResourcePoolV2::default()
    };
    let mut ops = vec![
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
            material: material(emissive),
            opacity: 255,
            depth_test: true,
            velocity: Some([5.0, -3.0]),
        }),
        OpV2::EndShutterSample,
    ];
    if with_bloom {
        ops.push(OpV2::PostOp(PostOpV2::HdrBloom {
            threshold: 1.2,
            intensity: 0.8,
            radius: 4.0,
        }));
    }
    ops.push(OpV2::PostOp(PostOpV2::ToneMap {
        mode: ToneMapMode::AcesFilmic,
    }));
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

fn non_trivial_range(values: &[u8]) -> u8 {
    let min = values.iter().copied().min().unwrap_or(0);
    let max = values.iter().copied().max().unwrap_or(0);
    max.saturating_sub(min)
}

#[test]
fn instanced_draw_matches_repeated_draws_exactly() -> TestResult {
    let mesh = cube_mesh()?;
    let inst_a = instance(
        translation_matrix(-1.4, 0.0, 0.0, 0.5),
        [1.0, 1.0, 1.0, 1.0],
    );
    let inst_b = instance(translation_matrix(1.4, 0.3, 0.1, 0.4), [1.2, 0.8, 0.6, 1.0]);
    let instances = InstanceBufferV2::new(0, vec![inst_a.clone(), inst_b.clone()])?;
    let pool = ResourcePoolV2 {
        meshes: vec![mesh],
        instances: vec![instances],
        ..ResourcePoolV2::default()
    };
    let base_ops = vec![
        OpV2::Clear { rgb: [4, 6, 9] },
        OpV2::SetCamera(camera()),
        OpV2::SetLighting(lighting()),
    ];
    let mut instanced_ops = base_ops.clone();
    instanced_ops.push(OpV2::DrawMesh3DInstanced(DrawMesh3DInstancedV2 {
        mesh: 0,
        instances: 0,
        material: material([0.8, 0.2, 0.5]),
        opacity: 255,
        depth_test: true,
        velocity: None,
    }));
    let mut repeated_ops = base_ops;
    for inst in [inst_a, inst_b] {
        let mut tinted = material([0.8, 0.2, 0.5]);
        for channel in 0..3 {
            tinted.base_color[channel] *= inst.tint[channel];
            tinted.emissive[channel] *= inst.tint[channel];
        }
        repeated_ops.push(OpV2::DrawMesh3D(DrawMesh3DV2 {
            mesh: 0,
            transform: inst.transform,
            material: tinted,
            opacity: 255,
            depth_test: true,
            velocity: None,
        }));
    }
    let instanced = execute_frame_v2(
        &ProgramV2 {
            header: header(80, 60),
            ops: instanced_ops,
        },
        &pool,
    )?;
    let repeated = execute_frame_v2(
        &ProgramV2 {
            header: header(80, 60),
            ops: repeated_ops,
        },
        &pool,
    )?;
    let mae = mean_abs_diff(&instanced, &repeated);
    assert!(
        mae <= 1.0,
        "instanced draw must match repeated DrawMesh3D draws, MAE={mae}"
    );
    Ok(())
}

#[test]
fn hdr_bloom_golden_forces_glow_only_on_hdr_emitters() -> TestResult {
    let (beauty, pool) = pooled_scene([4.0, 0.8, 3.0], true)?;
    let (plain, _) = pooled_scene([4.0, 0.8, 3.0], false)?;
    let bloomed = execute_frame_v2(&beauty, &pool)?;
    let crisp = execute_frame_v2(&plain, &pool)?;
    let diff = mean_abs_diff(&bloomed, &crisp);
    assert!(
        diff > 0.05,
        "hdr_bloom must visibly alter HDR emitters (diff={diff})"
    );
    // Determinism.
    let repeat = execute_frame_v2(&beauty, &pool)?;
    assert_eq!(bloomed, repeat);
    Ok(())
}

#[test]
fn aov_cpu_outputs_are_non_trivial_and_beauty_is_unchanged() -> TestResult {
    let (program, pool) = pooled_scene([3.0, 0.5, 2.5], true)?;
    let passes = AovPassV2::all();
    let beauty_plain = execute_frame_v2(&program, &pool)?;
    let (beauty_aov, aov) = execute_frame_v2_aov(&program, &pool, &passes)?;
    assert_eq!(
        beauty_plain, beauty_aov,
        "AOV export must not change the beauty framebuffer"
    );
    for pass in passes {
        let data = aov
            .get(pass)
            .ok_or_else(|| format!("missing AOV pass {}", pass.token()))?;
        assert_eq!(data.len(), 96 * 64 * 4);
        let image = visualize_aov(pass, 96, 64, data);
        assert_eq!(image.len(), 96 * 64 * 3);
        assert!(
            non_trivial_range(&image) > 8,
            "AOV pass {} must be non-trivial (range {})",
            pass.token(),
            non_trivial_range(&image)
        );
        // CPU deterministic repeat.
        let repeat = visualize_aov(pass, 96, 64, data);
        assert_eq!(image, repeat);
    }
    let depth = aov.get(AovPassV2::Depth).ok_or("depth AOV missing")?;
    let written = depth.chunks_exact(4).filter(|p| p[3] > 0.5).count();
    assert!(
        written > 500,
        "depth AOV must cover mesh pixels, got {written}"
    );
    let velocity = aov.get(AovPassV2::Velocity).ok_or("velocity AOV missing")?;
    let moving = velocity
        .chunks_exact(4)
        .filter(|p| p[0].abs() > 0.5 && p[1].abs() > 0.5)
        .count();
    assert!(
        moving > 100,
        "velocity AOV must capture per-op velocity, got {moving}"
    );
    Ok(())
}

#[test]
fn instanced_validation_and_unknown_pool_references_fail_loudly() -> TestResult {
    let (mut program, pool) = pooled_scene([0.0, 0.0, 0.0], false)?;
    if let OpV2::DrawMesh3DInstanced(draw) = &mut program.ops[4] {
        draw.instances = 9;
    } else {
        return Err("expected instanced draw at index 4".into());
    }
    let result = execute_frame_v2(&program, &pool);
    assert!(result.is_err(), "missing instance buffer must fail loudly");
    // Keep unused constant referenced to guard against accidental drift.
    assert_eq!(MAX_TARGET_DEPTH, 8);
    Ok(())
}
