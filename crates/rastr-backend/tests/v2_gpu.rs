//! Optional GPU parity test for the feature-gated wgpu v0.2 executor.
#![cfg(feature = "gpu")]

use rastr_backend::{execute_frame_v2, execute_frame_v2_gpu, probe_gpu_adapter};
use rastr_ir::v2::{
    BlendMode, CameraV2, DrawCustom3DV2, DrawQuad3DV2, MaskMode, MatteMode, OpV2, PixelFormat,
    PostOpV2, ProgramV2, ResourcePoolV2, TextureV2,
};
use rastr_ir::{FrameHeader, Rational};

fn test_program() -> Result<(ProgramV2, ResourcePoolV2), Box<dyn std::error::Error>> {
    let texture = TextureV2::new(
        0,
        2,
        2,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        vec![
            255, 0, 0, 255, 0, 255, 0, 255, // row 0
            0, 0, 255, 255, 255, 255, 255, 255, // row 1
        ],
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![texture],
        ..ResourcePoolV2::default()
    };
    let program = ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: vec![
            OpV2::Clear { rgb: [10, 20, 30] },
            OpV2::SetCamera(CameraV2 {
                pos: [0.0, 0.0, 10.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 60.0,
                near: 0.1,
                far: 100.0,
            }),
            OpV2::DrawQuad3D(DrawQuad3DV2 {
                corners: [
                    [-8.0, 8.0, 0.0],
                    [8.0, 8.0, 0.0],
                    [8.0, -8.0, 0.0],
                    [-8.0, -8.0, 0.0],
                ],
                texture: Some(0),
                tint: [255, 255, 255, 255],
                opacity: 255,
                blend: BlendMode::SrcOver,
                mask: None,
                mask_mode: MaskMode::Alpha,
                depth_test: true,
            }),
        ],
    };
    Ok((program, pool))
}

#[test]
fn gpu_v2_parity_matches_cpu_within_one_code_value() -> Result<(), Box<dyn std::error::Error>> {
    match probe_gpu_adapter() {
        Ok(info) => println!("wgpu adapter probe:\n{info}"),
        Err(error) => {
            println!("GPU parity test skipped: {error}");
            return Ok(());
        }
    }
    let (program, pool) = test_program()?;
    let cpu = execute_frame_v2(&program, &pool)?;
    let gpu = execute_frame_v2_gpu(&program, &pool)?;
    assert_eq!(cpu.len(), gpu.len());
    let mut total_diff = 0_u64;
    let mut max_diff = 0_u64;
    for (cpu_pixel, gpu_pixel) in cpu.chunks_exact(4).zip(gpu.chunks_exact(4)) {
        for (cpu_channel, gpu_channel) in cpu_pixel.iter().zip(gpu_pixel.iter()) {
            let diff = u64::from(cpu_channel.abs_diff(*gpu_channel));
            total_diff += diff;
            max_diff = max_diff.max(diff);
        }
    }
    let mae = total_diff as f64 / cpu.len() as f64;
    println!("GPU parity MAE={mae:.6} max_diff={max_diff}");
    assert!(
        mae <= 1.0,
        "GPU parity MAE must be <= 1 code value (1/255), got {mae:.6} (max_diff={max_diff})"
    );
    Ok(())
}

#[test]
fn gpu_v2_1080p_speed_and_parity_benchmark() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;

    let mut ops = Vec::with_capacity(32);
    ops.push(OpV2::Clear { rgb: [12, 16, 22] });
    ops.push(OpV2::SetCamera(CameraV2 {
        pos: [0.0, 0.0, 1483.5],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 40.0034,
        near: 1.0,
        far: 10000.0,
    }));
    let tex = TextureV2::new(
        0,
        64,
        64,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        (0..64 * 64)
            .flat_map(|i| {
                let x = (i % 64) as u8;
                let y = (i / 64) as u8;
                [x.wrapping_mul(4), y.wrapping_mul(4), 180, 220]
            })
            .collect(),
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![tex],
        ..ResourcePoolV2::default()
    };
    for i in 0..30 {
        let z = (i as f64) * 5.0;
        let offset = (i as f64 - 15.0) * 18.0;
        ops.push(OpV2::DrawQuad3D(DrawQuad3DV2 {
            corners: [
                [-320.0 + offset, 320.0 - offset * 0.5, z],
                [320.0 + offset, 320.0 - offset * 0.5, z],
                [320.0 + offset, -320.0 - offset * 0.5, z],
                [-320.0 + offset, -320.0 - offset * 0.5, z],
            ],
            texture: Some(0),
            tint: [255, 255, 255, 255],
            opacity: 200,
            blend: BlendMode::SrcOver,
            mask: None,
            mask_mode: MaskMode::Alpha,
            depth_test: true,
        }));
    }
    let program = ProgramV2 {
        header: FrameHeader {
            width: 1080,
            height: 1080,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops,
    };

    let t_cpu = Instant::now();
    let cpu = execute_frame_v2(&program, &pool)?;
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

    let t_gpu = Instant::now();
    let gpu = execute_frame_v2_gpu(&program, &pool)?;
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

    let mae: f64 = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / cpu.len() as f64;
    println!(
        "1080x1080 (30 3D quads): CPU={cpu_ms:.1}ms | GPU={gpu_ms:.1}ms | speedup={:.2}x | MAE={mae:.4}",
        cpu_ms / gpu_ms.max(0.001)
    );
    assert!(
        mae <= 1.0,
        "expected 1080p GPU parity MAE <= 1.0, got {mae}"
    );
    Ok(())
}

#[test]
fn gpu_v2_physical_and_post_ops_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    use rastr_ir::v2::{PostOpV2, ToneMapMode};
    let texture = TextureV2::new(
        0,
        8,
        8,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        (0..8 * 8)
            .flat_map(|i| {
                let x = (i % 8) as u8;
                let y = (i / 8) as u8;
                [x * 30, y * 30, 200 - x * 10, 255]
            })
            .collect(),
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![texture],
        ..ResourcePoolV2::default()
    };
    let quad = |z: f64, x: f64| DrawQuad3DV2 {
        corners: [
            [x - 4.0, 4.0, z],
            [x + 4.0, 4.0, z],
            [x + 4.0, -4.0, z],
            [x - 4.0, -4.0, z],
        ],
        texture: Some(0),
        tint: [255, 255, 255, 255],
        opacity: 255,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: true,
    };
    let camera = CameraV2 {
        pos: [0.0, 0.0, 100.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 60.0,
        near: 0.1,
        far: 1000.0,
    };
    let make_program = |post: Vec<PostOpV2>| ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: {
            let mut ops = vec![
                OpV2::BeginShutter {
                    samples: 2,
                    background: [20, 30, 40],
                },
                OpV2::SetCamera(camera),
                OpV2::DrawQuad3D(quad(0.0, 0.0)),
                OpV2::EndShutterSample,
                OpV2::SetCamera(camera),
                OpV2::DrawQuad3D(quad(0.0, 1.5)),
                OpV2::EndShutterSample,
                OpV2::PostOp(PostOpV2::Dof {
                    focal_length_mm: 35.0,
                    sensor_width_mm: 36.0,
                    f_stop: 5.6,
                    max_coc_px: 4.0,
                    focus_distance: None,
                }),
                OpV2::PostOp(PostOpV2::Exposure { ev: 0.0 }),
                OpV2::PostOp(PostOpV2::Bloom {
                    threshold: 0.65,
                    soft_knee: 0.3,
                    intensity: 0.035,
                    octaves: 4,
                }),
                OpV2::PostOp(PostOpV2::ToneMap {
                    mode: ToneMapMode::None,
                }),
            ];
            ops.extend(post.into_iter().map(OpV2::PostOp));
            ops
        },
    };
    let post_sets = [
        vec![],
        vec![PostOpV2::Invert { amount: 0.5 }],
        vec![PostOpV2::HueSaturation {
            hue: 13.0,
            saturation: 1.15,
            lightness: 0.0,
        }],
        vec![PostOpV2::Sharpen { amount: 50.0 }],
        vec![PostOpV2::UnsharpMask {
            amount: 100.0,
            radius: 3.0,
            threshold: 0.0,
        }],
        vec![PostOpV2::Glow {
            threshold: 0.5,
            softness: 0.5,
            radius: 4.0,
            intensity: 0.5,
            tint: None,
        }],
        vec![PostOpV2::HazeFlare {
            strength: 0.8,
            reflection: true,
            tint_r: 0.98,
            tint_g: 0.98,
            tint_b: 0.98,
            spillage: 0.95,
            softness: 0.65,
            reach: 0.5,
            exposure: -0.2,
            reflection_exposure: -0.2,
        }],
        vec![PostOpV2::GaussianBlur { radius: 3.0 }],
    ];
    for (index, post) in post_sets.iter().enumerate() {
        let program = make_program(post.clone());
        let cpu = execute_frame_v2(&program, &pool)?;
        let gpu = execute_frame_v2_gpu(&program, &pool)?;
        let mae = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| f64::from(a.abs_diff(*b)))
            .sum::<f64>()
            / cpu.len() as f64;
        let maxd = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        let mut max_idx = 0usize;
        let mut max_seen = 0u8;
        for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
            let d = a.abs_diff(*b);
            if d > max_seen {
                max_seen = d;
                max_idx = i;
            }
        }
        println!(
            "post case {index}: MAE={mae:.4} max={maxd} at px ({},{}) ch {} cpu={} gpu={}",
            max_idx / 4 % 64,
            max_idx / 4 / 64,
            max_idx % 4,
            cpu[max_idx],
            gpu[max_idx]
        );
        assert!(mae <= 1.0, "post case {index} MAE {mae} > 1.0");
    }
    Ok(())
}

#[test]
fn gpu_v2_blend_mask_depth_and_persistent_cache_match_cpu() -> Result<(), Box<dyn std::error::Error>>
{
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    use rastr_backend::GpuExecutorV2;
    let color = TextureV2::new(
        0,
        4,
        4,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        [200, 100, 50, 255].repeat(16),
    )?;
    let mask = TextureV2::new(
        1,
        4,
        4,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        (0..16)
            .flat_map(|i| {
                let v = (i * 16) as u8;
                [v, v, v, if i % 2 == 0 { 255 } else { 64 }]
            })
            .collect(),
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![color, mask],
        ..ResourcePoolV2::default()
    };
    let camera = CameraV2 {
        pos: [0.0, 0.0, 20.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 60.0,
        near: 0.1,
        far: 100.0,
    };
    let corner = [
        [-2.0, 2.0, 0.0],
        [2.0, 2.0, 0.0],
        [2.0, -2.0, 0.0],
        [-2.0, -2.0, 0.0],
    ];
    let mut ops = vec![OpV2::Clear { rgb: [40, 60, 80] }, OpV2::SetCamera(camera)];
    for blend in [
        BlendMode::SrcOver,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Difference,
        BlendMode::Add,
    ] {
        ops.push(OpV2::DrawQuad3D(DrawQuad3DV2 {
            corners: corner,
            texture: Some(0),
            tint: [255, 255, 255, 255],
            opacity: 200,
            blend,
            mask: Some(1),
            mask_mode: MaskMode::Alpha,
            depth_test: false,
        }));
    }
    for mask_mode in [
        MaskMode::Alpha,
        MaskMode::AlphaInverted,
        MaskMode::Luminance,
        MaskMode::LuminanceInverted,
    ] {
        ops.push(OpV2::DrawQuad3D(DrawQuad3DV2 {
            corners: corner,
            texture: Some(0),
            tint: [200, 220, 255, 255],
            opacity: 180,
            blend: BlendMode::SrcOver,
            mask: Some(1),
            mask_mode,
            depth_test: false,
        }));
    }
    ops.push(OpV2::DrawQuad3D(DrawQuad3DV2 {
        corners: corner,
        texture: Some(0),
        tint: [255, 255, 255, 255],
        opacity: 255,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: true,
    }));
    let header = FrameHeader {
        width: 32,
        height: 32,
        frame_index: 0,
        rate: Rational { num: 24, den: 1 },
    };
    let program_a = ProgramV2 {
        header,
        ops: ops.clone(),
    };
    let mut program_b = program_a.clone();
    program_b.header.frame_index = 1;
    program_b.ops.insert(0, OpV2::Clear { rgb: [90, 10, 30] });
    let mut executor = GpuExecutorV2::new()?;
    for program in [&program_a, &program_b, &program_a] {
        let cpu = execute_frame_v2(program, &pool)?;
        let gpu = executor.execute(program, &pool)?;
        let mae = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| f64::from(a.abs_diff(*b)))
            .sum::<f64>()
            / cpu.len() as f64;
        assert!(mae <= 1.0, "MAE {mae} > 1.0");
    }
    Ok(())
}

fn assert_gpu_parity(
    label: &str,
    program: &ProgramV2,
    pool: &ResourcePoolV2,
) -> Result<(), Box<dyn std::error::Error>> {
    let cpu = execute_frame_v2(program, pool)?;
    let gpu = execute_frame_v2_gpu(program, pool)?;
    assert_eq!(cpu.len(), gpu.len(), "{label}: buffer length mismatch");
    let mut total_diff = 0_u64;
    let mut max_diff = 0_u64;
    for (cpu_channel, gpu_channel) in cpu.iter().zip(gpu.iter()) {
        let diff = u64::from(cpu_channel.abs_diff(*gpu_channel));
        total_diff += diff;
        max_diff = max_diff.max(diff);
    }
    let mae = total_diff as f64 / cpu.len() as f64;
    println!("target-stack parity `{label}`: MAE={mae:.6} max_diff={max_diff}");
    assert!(
        mae <= 1.0,
        "{label}: target-stack GPU parity MAE must be <= 1.0 code value, got {mae:.6} (max_diff={max_diff})"
    );
    Ok(())
}

#[test]
fn gpu_v2_target_stack_nested_targets_blends_opacity_and_matte_parity()
-> Result<(), Box<dyn std::error::Error>> {
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let texture = TextureV2::new(
        0,
        4,
        4,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        (0..16)
            .flat_map(|i| {
                let x = (i % 4) as u8;
                let y = (i / 4) as u8;
                [
                    40 + x * 55,
                    30 + y * 60,
                    200 - x * 35 - y * 15,
                    if (x + y) % 2 == 0 { 235 } else { 140 },
                ]
            })
            .collect(),
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![texture],
        ..ResourcePoolV2::default()
    };
    let camera = CameraV2 {
        pos: [0.0, 0.0, 20.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 60.0,
        near: 0.1,
        far: 100.0,
    };
    let header = FrameHeader {
        width: 40,
        height: 40,
        frame_index: 0,
        rate: Rational { num: 24, den: 1 },
    };
    let quad = |cx: f64, cy: f64, half: f64, tint: [u8; 4], opacity: u8| DrawQuad3DV2 {
        corners: [
            [cx - half, cy + half, 0.0],
            [cx + half, cy + half, 0.0],
            [cx + half, cy - half, 0.0],
            [cx - half, cy - half, 0.0],
        ],
        texture: None,
        tint,
        opacity,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: false,
    };
    let textured_quad = |cx: f64, cy: f64, half: f64, opacity: u8| DrawQuad3DV2 {
        corners: [
            [cx - half, cy + half, 0.0],
            [cx + half, cy + half, 0.0],
            [cx + half, cy - half, 0.0],
            [cx - half, cy - half, 0.0],
        ],
        texture: Some(0),
        tint: [255, 255, 255, 255],
        opacity,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: false,
    };

    // Nested targets: target 2 composites into target 1, then target 1 onto root.
    let nested = ProgramV2 {
        header,
        ops: vec![
            OpV2::Clear { rgb: [30, 45, 60] },
            OpV2::SetCamera(camera),
            OpV2::PushTarget,
            OpV2::DrawQuad3D(quad(-1.5, 1.5, 4.0, [220, 80, 50, 200], 230)),
            OpV2::PushTarget,
            OpV2::DrawQuad3D(textured_quad(2.0, -1.0, 4.5, 210)),
            OpV2::PopTarget,
            OpV2::CompositeTarget {
                source: 2,
                blend: BlendMode::Multiply,
                opacity: 180,
                matte: MatteMode::Luminance,
            },
            OpV2::PopTarget,
            OpV2::CompositeTarget {
                source: 1,
                blend: BlendMode::Screen,
                opacity: 220,
                matte: MatteMode::LuminanceInverted,
            },
        ],
    };
    assert_gpu_parity("nested-targets", &nested, &pool)?;

    for blend in [
        BlendMode::SrcOver,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::SrcIn,
        BlendMode::SrcOut,
        BlendMode::DstIn,
        BlendMode::Difference,
        BlendMode::Add,
    ] {
        let program = ProgramV2 {
            header,
            ops: vec![
                OpV2::Clear {
                    rgb: [70, 110, 150],
                },
                OpV2::SetCamera(camera),
                OpV2::PushTarget,
                OpV2::DrawQuad3D(textured_quad(0.5, 0.5, 5.0, 205)),
                OpV2::PopTarget,
                OpV2::CompositeTarget {
                    source: 1,
                    blend,
                    opacity: 170,
                    matte: MatteMode::Alpha,
                },
            ],
        };
        assert_gpu_parity(&format!("blend-{}", blend.token()), &program, &pool)?;
    }

    for matte in [
        MatteMode::Alpha,
        MatteMode::Luminance,
        MatteMode::AlphaInverted,
        MatteMode::LuminanceInverted,
    ] {
        let program = ProgramV2 {
            header,
            ops: vec![
                OpV2::Clear { rgb: [20, 90, 40] },
                OpV2::SetCamera(camera),
                OpV2::PushTarget,
                OpV2::DrawQuad3D(textured_quad(1.0, -0.5, 5.5, 220)),
                OpV2::PopTarget,
                OpV2::CompositeTarget {
                    source: 1,
                    blend: BlendMode::SrcOver,
                    opacity: 190,
                    matte,
                },
            ],
        };
        assert_gpu_parity(&format!("matte-{}", matte.token()), &program, &pool)?;
    }
    Ok(())
}

#[test]
fn gpu_v2_velocity_motion_blur_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    use rastr_ir::v2::{PostOpV2, ToneMapMode};
    let texture = TextureV2::new(
        0,
        8,
        8,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        (0..8 * 8)
            .flat_map(|i| {
                let x = (i % 8) as u8;
                let y = (i / 8) as u8;
                [x * 30, y * 30, 200 - x * 10, 255]
            })
            .collect(),
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![texture],
        ..ResourcePoolV2::default()
    };
    let camera = CameraV2 {
        pos: [0.0, 0.0, 100.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 60.0,
        near: 0.1,
        far: 1000.0,
    };
    let quad = DrawQuad3DV2 {
        corners: [
            [-17.3, 18.7, 0.0],
            [18.6, 18.2, 0.0],
            [18.1, -17.4, 0.0],
            [-18.4, -17.9, 0.0],
        ],
        texture: Some(0),
        tint: [255, 255, 255, 255],
        opacity: 255,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: true,
    };
    let make_program = |velocity: Option<[[f64; 2]; 4]>, angle: f64, phase: f64| ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: {
            let mut ops = vec![
                OpV2::BeginShutter {
                    samples: 1,
                    background: [15, 30, 45],
                },
                OpV2::SetCamera(camera),
            ];
            if let Some(corners) = velocity {
                ops.push(OpV2::SetVelocity { corners });
            }
            ops.push(OpV2::DrawQuad3D(quad.clone()));
            ops.push(OpV2::EndShutterSample);
            ops.push(OpV2::PostOp(PostOpV2::VelocityMotionBlur {
                shutter_angle_deg: angle,
                phase_deg: phase,
            }));
            ops.push(OpV2::PostOp(PostOpV2::ToneMap {
                mode: ToneMapMode::None,
            }));
            ops
        },
    };
    assert_gpu_parity(
        "velocity-motion-blur-moving",
        &make_program(Some([[9.0, -3.0]; 4]), 180.0, -90.0),
        &pool,
    )?;
    assert_gpu_parity(
        "velocity-motion-blur-stationary",
        &make_program(None, 180.0, -90.0),
        &pool,
    )?;
    Ok(())
}

#[test]
fn gpu_v2_dof_foreground_bleed_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    use rastr_ir::v2::{PostOpV2, ToneMapMode};
    let pool = ResourcePoolV2::default();
    let camera = CameraV2 {
        pos: [0.0, 0.0, 100.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 60.0,
        near: 0.1,
        far: 2000.0,
    };
    let solid_quad = |corners: [[f64; 3]; 4], tint: [u8; 4]| DrawQuad3DV2 {
        corners,
        texture: None,
        tint,
        opacity: 255,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: true,
    };
    let program = ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: vec![
            OpV2::BeginShutter {
                samples: 1,
                background: [0, 0, 0],
            },
            OpV2::SetCamera(camera),
            OpV2::DrawQuad3D(solid_quad(
                [
                    [-200.0, 200.0, -200.0],
                    [200.0, 200.0, -200.0],
                    [200.0, -200.0, -200.0],
                    [-200.0, -200.0, -200.0],
                ],
                [0, 0, 255, 255],
            )),
            OpV2::DrawQuad3D(solid_quad(
                [
                    [-300.0, 300.0, 80.0],
                    [0.0, 300.0, 80.0],
                    [0.0, -300.0, 80.0],
                    [-300.0, -300.0, 80.0],
                ],
                [255, 0, 0, 255],
            )),
            OpV2::EndShutterSample,
            OpV2::PostOp(PostOpV2::Dof {
                focal_length_mm: 85.0,
                sensor_width_mm: 36.0,
                f_stop: 1.4,
                max_coc_px: 8.0,
                focus_distance: Some(300.0),
            }),
            OpV2::PostOp(PostOpV2::ToneMap {
                mode: ToneMapMode::None,
            }),
        ],
    };
    let cpu = execute_frame_v2(&program, &pool)?;
    let gpu = execute_frame_v2_gpu(&program, &pool)?;
    // Background pixel just past the foreground silhouette must receive red bleed.
    let row = 32 * 64;
    let bleed = |buffer: &[u8], x: usize| buffer[(row + x) * 4];
    assert!(
        bleed(&cpu, 32) > 0,
        "CPU foreground bleed missing at background edge: {}",
        bleed(&cpu, 32)
    );
    assert!(
        bleed(&gpu, 32) > 0,
        "GPU foreground bleed missing at background edge: {}",
        bleed(&gpu, 32)
    );
    assert_gpu_parity("dof-foreground-bleed", &program, &pool)?;
    Ok(())
}

#[test]
fn gpu_v2_linear_color_grading_lut3d_and_curves_match_cpu() -> Result<(), Box<dyn std::error::Error>>
{
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    use rastr_ir::v2::{CurveLutV2, Lut3DV2, PostOpV2, ToneMapMode};

    let texture = TextureV2::new(
        0,
        8,
        8,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        (0..8 * 8)
            .flat_map(|index| {
                let x = (index % 8) as u8;
                let y = (index / 8) as u8;
                [x * 36, y * 36, 220 - x * 20, 255]
            })
            .collect(),
    )?;
    let identity_values: Vec<[f64; 3]> = (0..8)
        .map(|index| {
            let r = (index % 2) as f64;
            let g = ((index / 2) % 2) as f64;
            let b = (index / 4) as f64;
            [r, g, b]
        })
        .collect();
    let identity = Lut3DV2::new(0, 2, [0.0; 3], [1.0; 3], identity_values)?;
    let warm_values: Vec<[f64; 3]> = identity
        .values
        .iter()
        .map(|value| [(value[0] * 1.2).min(1.0), value[1], value[2] * 0.8])
        .collect();
    let warm = Lut3DV2::new(1, 2, [0.0; 3], [1.0; 3], warm_values)?;
    let size = rastr_ir::lut::CURVE_LUT_SIZE;
    let rgb_table =
        rastr_ir::bake_monotone_curve(&[[0.0, 0.0], [0.25, 0.2], [0.75, 0.8], [1.0, 1.0]], size)
            .map_err(|error| error.message)?;
    let luma_table = rastr_ir::bake_monotone_curve(&[[0.0, 0.0], [0.5, 0.55], [1.0, 1.0]], size)
        .map_err(|error| error.message)?;
    let curve_values: Vec<[f64; 4]> = rgb_table
        .iter()
        .zip(luma_table.iter())
        .map(|(rgb, luma)| [*rgb, *rgb, *rgb, *luma])
        .collect();
    let curve = CurveLutV2::new(0, size, curve_values)?;
    let pool = ResourcePoolV2 {
        textures: vec![texture],
        luts: vec![identity, warm],
        curves: vec![curve],
        ..ResourcePoolV2::default()
    };
    let camera = CameraV2 {
        pos: [0.0, 0.0, 100.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 60.0,
        near: 0.1,
        far: 1000.0,
    };
    let quad = DrawQuad3DV2 {
        corners: [
            [-17.3, 18.7, 0.0],
            [18.6, 18.2, 0.0],
            [18.1, -17.4, 0.0],
            [-18.4, -17.9, 0.0],
        ],
        texture: Some(0),
        tint: [255, 255, 255, 255],
        opacity: 255,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: true,
    };
    let make_program = |grade: Vec<PostOpV2>| -> ProgramV2 {
        let mut ops = vec![
            OpV2::BeginShutter {
                samples: 1,
                background: [18, 24, 30],
            },
            OpV2::SetCamera(camera),
            OpV2::DrawQuad3D(quad.clone()),
            OpV2::EndShutterSample,
        ];
        ops.extend(grade.into_iter().map(OpV2::PostOp));
        ops.push(OpV2::PostOp(PostOpV2::ToneMap {
            mode: ToneMapMode::None,
        }));
        ProgramV2 {
            header: FrameHeader {
                width: 64,
                height: 64,
                frame_index: 0,
                rate: Rational { num: 24, den: 1 },
            },
            ops,
        }
    };

    let identity_program = make_program(vec![PostOpV2::Lut3D {
        lut_id: 0,
        strength: 1.0,

        interpolation: rastr_ir::lut::LutInterpolation::Trilinear,
    }]);
    let plain_program = make_program(vec![]);
    let identity_cpu = execute_frame_v2(&identity_program, &pool)?;
    let plain_cpu = execute_frame_v2(&plain_program, &pool)?;
    let identity_mae = identity_cpu
        .iter()
        .zip(plain_cpu.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / identity_cpu.len() as f64;
    println!("identity .cube LUT CPU MAE vs ungraded = {identity_mae:.6}");
    assert!(
        identity_mae <= 1.0,
        "identity .cube LUT must be within MAE <= 1.0 of ungraded, got {identity_mae}"
    );
    assert_gpu_parity("lut3d-identity", &identity_program, &pool)?;

    let grade_sets = [
        (
            "color-grade",
            vec![PostOpV2::ColorGrade {
                lift: [0.02, 0.01, 0.0],
                gamma: [0.95, 1.0, 1.05],
                gain: [1.1, 1.0, 0.9],
                offset: [0.0, 0.01, -0.01],
            }],
        ),
        (
            "lut3d-warm",
            vec![PostOpV2::Lut3D {
                lut_id: 1,
                strength: 0.8,

                interpolation: rastr_ir::lut::LutInterpolation::Trilinear,
            }],
        ),
        (
            "curves-rgb-luma",
            vec![PostOpV2::Curves {
                lut_id: 0,
                luma: true,
            }],
        ),
        (
            "curves-rgb-only",
            vec![PostOpV2::Curves {
                lut_id: 0,
                luma: false,
            }],
        ),
        (
            "combined-resolve-stack",
            vec![
                PostOpV2::ColorGrade {
                    lift: [0.02, 0.01, 0.0],
                    gamma: [0.95, 1.0, 1.05],
                    gain: [1.1, 1.0, 0.9],
                    offset: [0.0, 0.01, -0.01],
                },
                PostOpV2::Lut3D {
                    lut_id: 1,
                    strength: 0.8,

                    interpolation: rastr_ir::lut::LutInterpolation::Trilinear,
                },
                PostOpV2::Curves {
                    lut_id: 0,
                    luma: true,
                },
            ],
        ),
    ];
    for (label, grade) in grade_sets {
        let program = make_program(grade);
        let cpu = execute_frame_v2(&program, &pool)?;
        let plain = &plain_cpu;
        let changed = cpu.iter().zip(plain.iter()).any(|(a, b)| a != b);
        assert!(changed, "{label}: grading must alter the frame");
        assert_gpu_parity(label, &program, &pool)?;
    }
    Ok(())
}

#[test]
fn gpu_v2_pbr_mesh_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{
        AmbientLightV2, DirectionalLightV2, DrawMesh3DV2, LightingV2, MeshV2, PbrMaterialV2,
    };
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    // Simple camera-facing quad mesh made of two triangles.
    let mesh = MeshV2::new(
        0,
        vec![
            [-1.5, -1.5, 0.0],
            [1.5, -1.5, 0.0],
            [1.5, 1.5, 0.0],
            [-1.5, 1.5, 0.0],
        ],
        vec![0, 1, 2, 0, 2, 3],
        vec![[0.0, 0.0, 1.0]; 4],
        Vec::new(),
    )?;
    let pool = ResourcePoolV2 {
        meshes: vec![mesh],
        ..ResourcePoolV2::default()
    };
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let program = ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: vec![
            OpV2::Clear { rgb: [10, 20, 30] },
            OpV2::SetCamera(CameraV2 {
                pos: [0.0, 0.0, 5.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 60.0,
                near: 0.1,
                far: 100.0,
            }),
            OpV2::SetLighting(LightingV2 {
                directional: Some(DirectionalLightV2 {
                    dir: [0.4, 0.7, 0.6],
                    color: [1.0, 0.95, 0.9],
                    intensity: 1.0,
                    cast_shadow: false,
                }),
                ambient: AmbientLightV2 {
                    color: [0.2, 0.25, 0.3],
                    intensity: 0.5,
                },
                shadow_map_size: 256,
                environment: None,

                point_lights: Vec::new(),
                spot_lights: Vec::new(),
            }),
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh: 0,
                transform: identity,
                material: PbrMaterialV2 {
                    base_color: [0.8, 0.2, 0.1],
                    metallic: 0.0,
                    roughness: 0.4,
                    emissive: [0.0, 0.0, 0.0],
                    base_color_texture: None,
                    metallic_roughness_texture: None,
                    normal_map: None,
                    normal_scale: 1.0,
                },
                opacity: 255,
                depth_test: true,

                velocity: None,
            }),
        ],
    };
    let cpu = execute_frame_v2(&program, &pool)?;
    let gpu = execute_frame_v2_gpu(&program, &pool)?;
    let mae = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / cpu.len() as f64;
    let max_diff = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    println!("PBR mesh GPU parity MAE={mae:.6} max_diff={max_diff}");
    assert!(
        mae <= 1.0,
        "PBR mesh GPU parity MAE must be <= 1.0, got {mae:.6} (max_diff={max_diff})"
    );
    Ok(())
}

#[test]
fn gpu_v2_pbr_shadow_map_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{
        AmbientLightV2, DirectionalLightV2, DrawMesh3DV2, LightingV2, MeshV2, PbrMaterialV2,
    };
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let ground = MeshV2::new(
        0,
        vec![
            [-4.0, 0.0, 4.0],
            [4.0, 0.0, 4.0],
            [4.0, 0.0, -4.0],
            [-4.0, 0.0, -4.0],
        ],
        vec![0, 1, 2, 0, 2, 3],
        vec![[0.0, 1.0, 0.0]; 4],
        Vec::new(),
    )?;
    let occluder = MeshV2::new(
        1,
        vec![
            [-0.8, 1.2, 0.8],
            [0.8, 1.2, 0.8],
            [0.8, 1.2, -0.8],
            [-0.8, 1.2, -0.8],
        ],
        vec![0, 1, 2, 0, 2, 3],
        vec![[0.0, 1.0, 0.0]; 4],
        Vec::new(),
    )?;
    let pool = ResourcePoolV2 {
        meshes: vec![ground, occluder],
        ..ResourcePoolV2::default()
    };
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let program = ProgramV2 {
        header: FrameHeader {
            width: 96,
            height: 96,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: vec![
            OpV2::Clear { rgb: [10, 12, 16] },
            OpV2::SetCamera(CameraV2 {
                pos: [0.0, 5.0, 5.0],
                target: [0.0, 0.3, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 55.0,
                near: 0.1,
                far: 100.0,
            }),
            OpV2::SetLighting(LightingV2 {
                directional: Some(DirectionalLightV2 {
                    dir: [0.35, 1.0, 0.25],
                    color: [1.0, 1.0, 1.0],
                    intensity: 1.2,
                    cast_shadow: true,
                }),
                ambient: AmbientLightV2 {
                    color: [0.25, 0.3, 0.4],
                    intensity: 0.4,
                },
                shadow_map_size: 256,
                environment: None,

                point_lights: Vec::new(),
                spot_lights: Vec::new(),
            }),
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh: 0,
                transform: identity,
                material: PbrMaterialV2 {
                    base_color: [0.7, 0.7, 0.7],
                    metallic: 0.0,
                    roughness: 0.7,
                    emissive: [0.0, 0.0, 0.0],
                    base_color_texture: None,
                    metallic_roughness_texture: None,
                    normal_map: None,
                    normal_scale: 1.0,
                },
                opacity: 255,
                depth_test: true,

                velocity: None,
            }),
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh: 1,
                transform: identity,
                material: PbrMaterialV2 {
                    base_color: [0.8, 0.3, 0.1],
                    metallic: 0.0,
                    roughness: 0.5,
                    emissive: [0.0, 0.0, 0.0],
                    base_color_texture: None,
                    metallic_roughness_texture: None,
                    normal_map: None,
                    normal_scale: 1.0,
                },
                opacity: 255,
                depth_test: true,

                velocity: None,
            }),
        ],
    };
    let cpu = execute_frame_v2(&program, &pool)?;
    let gpu = execute_frame_v2_gpu(&program, &pool)?;
    // A shadow-disabled render must be visibly brighter where the shadow lands.
    let mut unshadowed_program = program.clone();
    if let Some(OpV2::SetLighting(lighting)) = unshadowed_program
        .ops
        .iter_mut()
        .find(|op| matches!(op, OpV2::SetLighting(_)))
    {
        if let Some(dir) = lighting.directional.as_mut() {
            dir.cast_shadow = false;
        }
    }
    let lit_cpu = execute_frame_v2(&unshadowed_program, &pool)?;
    let darkened = cpu
        .chunks_exact(4)
        .zip(lit_cpu.chunks_exact(4))
        .filter(|(a, b)| a[0] + 20 < b[0])
        .count();
    assert!(
        darkened > 20,
        "directional PCF shadow must darken receiver pixels, darkened={darkened}"
    );
    let mae = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / cpu.len() as f64;
    let max_diff = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    println!("PBR shadow GPU parity MAE={mae:.6} max_diff={max_diff}");
    assert!(
        mae <= 1.0,
        "PBR shadow GPU parity MAE must be <= 1.0, got {mae:.6} (max_diff={max_diff})"
    );
    Ok(())
}

#[test]
fn gpu_v2_hdr_mesh_ibl_tonemap_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{
        AmbientLightV2, DirectionalLightV2, DrawMesh3DV2, LightingV2, MeshV2, PbrMaterialV2,
        PostOpV2, ToneMapMode,
    };
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let mesh = MeshV2::new(
        0,
        vec![
            [-2.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
            [2.0, 2.0, 0.0],
            [-2.0, 2.0, 0.0],
        ],
        vec![0, 1, 2, 0, 2, 3],
        vec![[0.0, 0.0, 1.0]; 4],
        Vec::new(),
    )?;
    let pool = ResourcePoolV2 {
        meshes: vec![mesh],
        ..ResourcePoolV2::default()
    };
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let program = ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: vec![
            OpV2::BeginShutter {
                samples: 1,
                background: [10, 12, 18],
            },
            OpV2::SetCamera(CameraV2 {
                pos: [0.0, 0.5, 4.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 60.0,
                near: 0.1,
                far: 100.0,
            }),
            OpV2::SetLighting(LightingV2 {
                directional: Some(DirectionalLightV2 {
                    dir: [0.4, 0.8, 0.6],
                    color: [1.0, 0.95, 0.88],
                    intensity: 2.6,
                    cast_shadow: false,
                }),
                ambient: AmbientLightV2 {
                    color: [0.56, 0.66, 0.85],
                    intensity: 0.3,
                },
                shadow_map_size: 256,
                environment: None,

                point_lights: Vec::new(),
                spot_lights: Vec::new(),
            }),
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh: 0,
                transform: identity,
                material: PbrMaterialV2 {
                    base_color: [0.9, 0.72, 0.3],
                    metallic: 1.0,
                    roughness: 0.2,
                    emissive: [0.0, 0.0, 0.0],
                    base_color_texture: None,
                    metallic_roughness_texture: None,
                    normal_map: None,
                    normal_scale: 1.0,
                },
                opacity: 255,
                depth_test: true,

                velocity: None,
            }),
            OpV2::EndShutterSample,
            OpV2::PostOp(PostOpV2::ColorGrade {
                lift: [0.01, 0.01, 0.02],
                gamma: [1.04, 1.0, 0.98],
                gain: [1.06, 1.02, 0.96],
                offset: [0.0, 0.0, 0.0],
            }),
            OpV2::PostOp(PostOpV2::ToneMap {
                mode: ToneMapMode::AcesFilmic,
            }),
        ],
    };
    let cpu = execute_frame_v2(&program, &pool)?;
    let gpu = execute_frame_v2_gpu(&program, &pool)?;
    let mae = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / cpu.len() as f64;
    let max_diff = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    println!("HDR mesh IBL+grade+ACES GPU parity MAE={mae:.6} max_diff={max_diff}");
    assert!(
        mae <= 1.0,
        "HDR mesh IBL GPU parity MAE must be <= 1.0, got {mae:.6} (max_diff={max_diff})"
    );
    Ok(())
}

#[test]
fn gpu_v2_film_grain_and_chromatic_aberration_match_cpu() -> Result<(), Box<dyn std::error::Error>>
{
    use rastr_ir::v2::PostOpV2;
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let texture = TextureV2::new(
        0,
        4,
        4,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        vec![
            255, 32, 64, 255, 64, 255, 32, 255, 32, 64, 255, 255, 255, 255, 255, 255, //
            96, 128, 160, 255, 20, 40, 60, 255, 200, 100, 50, 255, 10, 200, 10, 255, //
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255, //
            64, 64, 64, 255, 192, 192, 192, 255, 33, 66, 99, 255, 128, 128, 255, 255,
        ],
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![texture],
        ..ResourcePoolV2::default()
    };
    let camera = CameraV2 {
        pos: [0.0, 0.0, 10.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 60.0,
        near: 0.1,
        far: 100.0,
    };
    let build = |posts: Vec<PostOpV2>, frame_index: u64| ProgramV2 {
        header: FrameHeader {
            width: 48,
            height: 48,
            frame_index,
            rate: Rational { num: 24, den: 1 },
        },
        ops: {
            let mut ops = vec![
                OpV2::Clear { rgb: [20, 30, 40] },
                OpV2::SetCamera(camera),
                OpV2::DrawQuad3D(DrawQuad3DV2 {
                    corners: [
                        [-8.0, 8.0, 0.0],
                        [8.0, 8.0, 0.0],
                        [8.0, -8.0, 0.0],
                        [-8.0, -8.0, 0.0],
                    ],
                    texture: Some(0),
                    tint: [255, 255, 255, 255],
                    opacity: 255,
                    blend: BlendMode::SrcOver,
                    mask: None,
                    mask_mode: MaskMode::Alpha,
                    depth_test: true,
                }),
            ];
            ops.extend(posts.into_iter().map(OpV2::PostOp));
            ops
        },
    };
    let check = |posts: Vec<PostOpV2>,
                 frame_index: u64,
                 label: &str|
     -> Result<(), Box<dyn std::error::Error>> {
        let program = build(posts, frame_index);
        let cpu = execute_frame_v2(&program, &pool)?;
        let gpu = execute_frame_v2_gpu(&program, &pool)?;
        let mae = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| f64::from(a.abs_diff(*b)))
            .sum::<f64>()
            / cpu.len() as f64;
        let max_diff = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        println!("{label} GPU parity MAE={mae:.6} max_diff={max_diff}");
        assert!(
            mae <= 1.0,
            "{label} GPU parity MAE must be <= 1.0, got {mae:.6} (max_diff={max_diff})"
        );
        Ok(())
    };
    check(
        vec![PostOpV2::FilmGrain { amount: 0.2 }],
        0,
        "film_grain frame 0",
    )?;
    check(
        vec![PostOpV2::FilmGrain { amount: 0.2 }],
        5,
        "film_grain frame 5",
    )?;
    check(
        vec![PostOpV2::ChromaticAberration { strength: 0.05 }],
        0,
        "chromatic_aberration",
    )?;
    check(
        vec![
            PostOpV2::ChromaticAberration { strength: 0.03 },
            PostOpV2::FilmGrain { amount: 0.12 },
        ],
        3,
        "chromatic_aberration + film_grain",
    )?;
    Ok(())
}

const CAMERA_STAGE_TEST_SHADER: &str = r#"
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
    let dims = vec2<i32>(uniforms.resolution);
    let px = clamp(vec2<i32>(floor(pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let color = textureLoad(t_color, px, 0);
    let depth_sample = textureLoad(t_depth, px, 0);
    let linear_depth = select(0.0, depth_sample.r / max(depth_sample.g, 1.0e-6), depth_sample.g > 0.0);
    let vel = textureLoad(t_velocity, px, 0).xy;
    let background = depth_sample.g <= 0.0 || linear_depth > 1000.0;
    let scale = select(uniforms.params[0].x, uniforms.params[0].y, background);
    let uniform_term = uniforms.cam_pos.x * 0.0
        + uniforms.fov_deg * 0.0
        + uniforms.near * 0.0
        + uniforms.far * 0.0
        + uniforms.fps * 0.0
        + f32(uniforms.frame_index) * 0.0
        + vel.x * 0.0;
    return vec4<f32>(color.rgb * scale + uniform_term, 1.0);
}
"#;

const SCENE3D_TEST_SHADER: &str = r#"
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
    if (length(uv) > 0.85) {
        discard;
    }
    let p = uniforms.view_proj * vec4<f32>(world_pos, 1.0);
    let alpha = uniforms.params[0].x;
    return vec4<f32>(alpha, alpha, alpha, alpha) * (p.w * 0.0 + view_z * 0.0 + seed * 0.0 + uniforms.camera_pos.w * 0.0 + 1.0);
}
"#;

#[test]
fn gpu_v2_camera_stage_custom_shader_uses_gbuffer_and_is_deterministic()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::shader::{ShaderStageV2, ShaderV2};
    use rastr_ir::v2::{AmbientLightV2, LightingV2};

    if let Err(error) = probe_gpu_adapter() {
        println!("GPU custom shader test skipped: {error}");
        return Ok(());
    }
    let shader = ShaderV2::new(
        0,
        ShaderStageV2::Camera,
        CAMERA_STAGE_TEST_SHADER.to_string(),
    )?;
    let pool = ResourcePoolV2 {
        shaders: vec![shader],
        ..ResourcePoolV2::default()
    };
    let build = |with_shader: bool| -> Result<ProgramV2, Box<dyn std::error::Error>> {
        let mut ops = vec![
            OpV2::BeginShutter {
                samples: 1,
                background: [200, 200, 200],
            },
            OpV2::SetCamera(CameraV2 {
                pos: [0.0, 0.0, 10.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 60.0,
                near: 0.1,
                far: 100.0,
            }),
            OpV2::DrawQuad3D(DrawQuad3DV2 {
                corners: [
                    [-2.0, 2.0, 0.0],
                    [2.0, 2.0, 0.0],
                    [2.0, -2.0, 0.0],
                    [-2.0, -2.0, 0.0],
                ],
                texture: None,
                tint: [255, 255, 255, 255],
                opacity: 255,
                blend: BlendMode::SrcOver,
                mask: None,
                mask_mode: MaskMode::Alpha,
                depth_test: true,
            }),
            OpV2::EndShutterSample,
        ];
        if with_shader {
            ops.push(OpV2::PostOp(PostOpV2::CustomShader {
                shader_id: 0,
                params: [[0.5, 0.25, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]],
            }));
        }
        ops.push(OpV2::PostOp(PostOpV2::ToneMap {
            mode: rastr_ir::v2::ToneMapMode::None,
        }));
        Ok(ProgramV2 {
            header: FrameHeader {
                width: 32,
                height: 32,
                frame_index: 0,
                rate: Rational { num: 30, den: 1 },
            },
            ops,
        })
    };
    let base = execute_frame_v2_gpu(&build(false)?, &pool)?;
    let custom = execute_frame_v2_gpu(&build(true)?, &pool)?;
    let custom_again = execute_frame_v2_gpu(&build(true)?, &pool)?;
    assert_eq!(
        custom, custom_again,
        "camera custom shader must be deterministic"
    );
    let center = (16 * 32 + 16) * 4;
    let corner = (32 + 1) * 4;
    println!(
        "camera custom shader: base center={:?} custom center={:?} | base corner={:?} custom corner={:?}",
        &base[center..center + 3],
        &custom[center..center + 3],
        &base[corner..corner + 3],
        &custom[corner..corner + 3],
    );
    // Center (quad at depth ~10): linear color 1.0 * 0.5 -> sRGB ~188.
    assert!(
        (180..=196).contains(&custom[center]),
        "expected center scaled by depth-selected param 0.5 (sRGB ~188), got {}",
        custom[center]
    );
    // Corner (background, depth 65504): linear 0.578 * 0.25 -> sRGB ~106.
    assert!(
        (100..=112).contains(&custom[corner]),
        "expected corner scaled by depth-selected param 0.25 (sRGB ~106), got {}",
        custom[corner]
    );
    assert_ne!(base, custom);
    let _ = (
        AmbientLightV2 {
            color: [0.0; 3],
            intensity: 0.0,
        },
        LightingV2 {
            directional: None,
            ambient: AmbientLightV2 {
                color: [0.0; 3],
                intensity: 0.0,
            },
            shadow_map_size: 64,
            environment: None,

            point_lights: Vec::new(),
            spot_lights: Vec::new(),
        },
    );
    Ok(())
}

#[test]
fn gpu_v2_scene3d_bokeh_particles_are_depth_tested_against_meshes()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::shader::{ShaderStageV2, ShaderV2};
    use rastr_ir::v2::{AmbientLightV2, LightingV2};

    if let Err(error) = probe_gpu_adapter() {
        println!("GPU scene_3d particle test skipped: {error}");
        return Ok(());
    }
    let shader = ShaderV2::new(0, ShaderStageV2::Scene3D, SCENE3D_TEST_SHADER.to_string())?;
    let pool = ResourcePoolV2 {
        shaders: vec![shader],
        ..ResourcePoolV2::default()
    };
    let lighting = LightingV2 {
        directional: None,
        ambient: AmbientLightV2 {
            color: [0.2, 0.2, 0.2],
            intensity: 1.0,
        },
        shadow_map_size: 64,
        environment: None,

        point_lights: Vec::new(),
        spot_lights: Vec::new(),
    };
    let build = |depth_test: bool| -> ProgramV2 {
        ProgramV2 {
            header: FrameHeader {
                width: 48,
                height: 48,
                frame_index: 0,
                rate: Rational { num: 30, den: 1 },
            },
            ops: vec![
                OpV2::BeginShutter {
                    samples: 1,
                    background: [0, 0, 0],
                },
                OpV2::SetCamera(CameraV2 {
                    pos: [0.0, 0.0, 5.0],
                    target: [0.0, 0.0, 0.0],
                    up: [0.0, 1.0, 0.0],
                    fov_deg: 45.0,
                    near: 0.1,
                    far: 100.0,
                }),
                OpV2::SetLighting(lighting.clone()),
                OpV2::DrawQuad3D(DrawQuad3DV2 {
                    corners: [
                        [-1.2, 1.2, 0.0],
                        [1.2, 1.2, 0.0],
                        [1.2, -1.2, 0.0],
                        [-1.2, -1.2, 0.0],
                    ],
                    texture: None,
                    tint: [0, 255, 0, 255],
                    opacity: 255,
                    blend: BlendMode::SrcOver,
                    mask: None,
                    mask_mode: MaskMode::Alpha,
                    depth_test: true,
                }),
                OpV2::DrawCustom3D(DrawCustom3DV2 {
                    shader: 0,
                    instances: 96,
                    seed: 0x2026_1227,
                    bounds_min: [-1.5, -1.5, -1.0],
                    bounds_max: [1.5, 1.5, 1.5],
                    size_world: 0.22,
                    speed: 0.0,
                    params: [[0.85, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]],
                    depth_test,
                }),
                OpV2::EndShutterSample,
                OpV2::PostOp(PostOpV2::ToneMap {
                    mode: rastr_ir::v2::ToneMapMode::None,
                }),
            ],
        }
    };
    let depth_tested = execute_frame_v2_gpu(&build(true), &pool)?;
    let depth_tested_again = execute_frame_v2_gpu(&build(true), &pool)?;
    assert_eq!(
        depth_tested, depth_tested_again,
        "scene_3d particle pass must be deterministic"
    );
    let no_depth = execute_frame_v2_gpu(&build(false), &pool)?;
    let bright = |buffer: &[u8]| -> usize {
        buffer
            .chunks_exact(4)
            .filter(|pixel| pixel[0] > 40 && pixel[1] > 40 && pixel[2] > 40)
            .count()
    };
    let bright_depth = bright(&depth_tested);
    let bright_nodepth = bright(&no_depth);
    println!(
        "scene_3d particles: bright pixels depth_tested={bright_depth} no_depth={bright_nodepth}"
    );
    assert!(
        bright_depth > 0,
        "particles must be visible in front of/around the quad"
    );
    assert!(
        bright_nodepth > bright_depth,
        "depth testing must occlude particles behind the quad ({bright_nodepth} vs {bright_depth})"
    );
    Ok(())
}

fn textured_ibl_gpu_scene() -> Result<(ProgramV2, ResourcePoolV2), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{
        AmbientLightV2, ColorSpace, DirectionalLightV2, DrawMesh3DV2, EnvironmentRefV2,
        EnvironmentV2, LightingV2, MeshV2, PbrMaterialV2,
    };
    let mesh = MeshV2::new(
        0,
        vec![
            [-2.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
            [2.0, 2.0, 0.0],
            [-2.0, 2.0, 0.0],
        ],
        vec![0, 1, 2, 0, 2, 3],
        vec![[0.0, 0.0, 1.0]; 4],
        vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
    )?;
    let base = TextureV2::new(
        0,
        16,
        16,
        PixelFormat::Rgba8Unorm,
        ColorSpace::Srgb,
        (0..16 * 16)
            .flat_map(|i| {
                let x = (i % 16) as u8;
                let y = (i / 16) as u8;
                let v = if ((x / 4) + (y / 4)) % 2 == 0 {
                    220
                } else {
                    70
                };
                [v, 255 - v, 150, 255]
            })
            .collect(),
    )?;
    let mr = TextureV2::new(
        1,
        16,
        16,
        PixelFormat::Rgba8Unorm,
        ColorSpace::LinearHdr,
        (0..16 * 16)
            .flat_map(|i| {
                let x = (i % 16) as u8;
                [0, 120 + x * 6, 220, 255]
            })
            .collect(),
    )?;
    let normal = TextureV2::new(
        2,
        16,
        16,
        PixelFormat::Rgba8Unorm,
        ColorSpace::LinearHdr,
        (0..16 * 16)
            .flat_map(|i| {
                let x = (i % 16) as f64 / 15.0;
                let y = (i / 16) as f64 / 15.0;
                [
                    ((0.5 + 0.35 * (x - 0.5)) * 255.0) as u8,
                    ((0.5 + 0.35 * (y - 0.5)) * 255.0) as u8,
                    250,
                    255,
                ]
            })
            .collect(),
    )?;
    let mut source = Vec::new();
    for y in 0..16_u32 {
        for x in 0..32_u32 {
            let u = (x as f32 + 0.5) / 32.0;
            let v = (y as f32 + 0.5) / 16.0;
            if (u - 0.75).abs() < 0.09 && (v - 0.5).abs() < 0.15 {
                source.push([4.0, 0.12, 0.04]);
            } else {
                source.push([0.05, 0.08, 0.20]);
            }
        }
    }
    let environment = EnvironmentV2::new(0, 32, 16, source)?;
    let pool = ResourcePoolV2 {
        textures: vec![base, mr, normal],
        meshes: vec![mesh],
        environments: vec![environment],
        ..ResourcePoolV2::default()
    };
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let program = ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: vec![
            OpV2::Clear { rgb: [5, 8, 14] },
            OpV2::SetCamera(CameraV2 {
                pos: [0.0, 0.0, 4.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 60.0,
                near: 0.1,
                far: 100.0,
            }),
            OpV2::SetLighting(LightingV2 {
                directional: Some(DirectionalLightV2 {
                    dir: [0.35, 0.55, 1.0],
                    color: [1.0, 0.95, 0.9],
                    intensity: 1.5,
                    cast_shadow: false,
                }),
                ambient: AmbientLightV2 {
                    color: [0.05, 0.06, 0.08],
                    intensity: 0.5,
                },
                environment: Some(EnvironmentRefV2 {
                    map: 0,
                    intensity: 1.0,
                }),
                shadow_map_size: 64,

                point_lights: Vec::new(),
                spot_lights: Vec::new(),
            }),
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh: 0,
                transform: identity,
                material: PbrMaterialV2 {
                    base_color: [1.0, 1.0, 1.0],
                    metallic: 0.8,
                    roughness: 1.0,
                    emissive: [0.0; 3],
                    base_color_texture: Some(0),
                    metallic_roughness_texture: Some(1),
                    normal_map: Some(2),
                    normal_scale: 1.4,
                },
                opacity: 255,
                depth_test: true,

                velocity: None,
            }),
        ],
    };
    Ok((program, pool))
}

#[test]
fn gpu_v2_textured_pbr_and_hdr_environment_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let (program, pool) = textured_ibl_gpu_scene()?;
    let cpu = execute_frame_v2(&program, &pool)?;
    let gpu = execute_frame_v2_gpu(&program, &pool)?;
    let mae = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / cpu.len() as f64;
    let max_diff = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    println!("textured PBR + HDR env GPU parity MAE={mae:.6} max_diff={max_diff}");
    assert!(
        mae <= 1.0,
        "textured PBR + HDR env GPU parity MAE must be <= 1.0, got {mae:.6} (max_diff={max_diff})"
    );
    // The environment map must visibly change the output vs studio-only lighting.
    let mut studio_program = program.clone();
    for op in &mut studio_program.ops {
        if let OpV2::SetLighting(lighting) = op {
            lighting.environment = None;
        }
    }
    let studio = execute_frame_v2(&studio_program, &pool)?;
    assert_ne!(
        studio, cpu,
        "HDR environment must alter shading compared with studio gradient IBL"
    );
    Ok(())
}

#[test]
fn gpu_v2_hdr_environment_mirror_roughness_005_matches_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{AmbientLightV2, PbrMaterialV2};
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let (mut program, pool) = textured_ibl_gpu_scene()?;
    for op in &mut program.ops {
        match op {
            OpV2::SetLighting(lighting) => {
                lighting.directional = None;
                lighting.ambient = AmbientLightV2 {
                    color: [0.0; 3],
                    intensity: 0.0,
                };
            }
            OpV2::DrawMesh3D(draw) => {
                draw.material = PbrMaterialV2 {
                    base_color: [1.0, 1.0, 1.0],
                    metallic: 1.0,
                    roughness: 0.05,
                    emissive: [0.0; 3],
                    base_color_texture: None,
                    metallic_roughness_texture: None,
                    normal_map: None,
                    normal_scale: 1.0,
                };
            }
            _ => {}
        }
    }
    let cpu = execute_frame_v2(&program, &pool)?;
    let gpu = execute_frame_v2_gpu(&program, &pool)?;
    let mae = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / cpu.len() as f64;
    let max_diff = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    let center_cpu = (32 * 64 + 32) * 4;
    let mirror = [cpu[center_cpu], cpu[center_cpu + 1], cpu[center_cpu + 2]];
    println!(
        "HDR env mirror roughness=0.05 GPU parity MAE={mae:.6} max_diff={max_diff} center={mirror:?}"
    );
    assert!(
        mae <= 1.0,
        "HDR env mirror GPU parity MAE must be <= 1.0, got {mae:.6} (max_diff={max_diff})"
    );
    assert!(
        mirror[0] > mirror[2],
        "roughness 0.05 metal must visibly reflect the bright red environment lobe: {mirror:?}"
    );
    Ok(())
}

#[test]
fn gpu_v2_wave_a_pbr_skinned_mesh_local_lights_and_velocity_blur_match_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{
        AmbientLightV2, DrawMesh3DV2, LightingV2, MeshV2, PbrMaterialV2, PointLightV2, SpotLightV2,
        ToneMapMode,
    };
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    // Exact frame-6 (fps 12/1) posed geometry produced by the glTF loader for
    // `examples/assets/wave_a_rig.gltf` (joint translation + morph target;
    // asserted by `crates/rastr-compiler/tests/wave_a.rs`), rendered with
    // identity draw transform.
    let mesh = MeshV2::new(
        0,
        vec![
            [0.5, 0.0, 0.25],
            [2.5, 0.0, 0.0],
            [2.5, 2.0, 0.1],
            [0.5, 2.0, 0.0],
        ],
        vec![0, 1, 2, 0, 2, 3],
        vec![[0.0, 0.0, 1.0]; 4],
        Vec::new(),
    )?;
    let pool = ResourcePoolV2 {
        meshes: vec![mesh],
        ..ResourcePoolV2::default()
    };
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let program = ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 6,
            rate: Rational { num: 24, den: 1 },
        },
        ops: vec![
            OpV2::BeginShutter {
                samples: 1,
                background: [8, 12, 18],
            },
            OpV2::SetCamera(CameraV2 {
                pos: [0.0, 0.0, 5.5],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 55.0,
                near: 0.1,
                far: 100.0,
            }),
            OpV2::SetLighting(LightingV2 {
                directional: None,
                ambient: AmbientLightV2 {
                    color: [0.1, 0.12, 0.15],
                    intensity: 0.25,
                },
                shadow_map_size: 128,
                environment: None,
                point_lights: vec![PointLightV2 {
                    pos: [2.4, 1.8, 3.2],
                    color: [1.0, 0.55, 0.2],
                    intensity: 9.0,
                    range: 14.0,
                }],
                spot_lights: vec![SpotLightV2 {
                    pos: [-2.6, 2.0, 3.5],
                    target: [0.0, 0.0, 0.0],
                    color: [0.25, 0.55, 1.0],
                    intensity: 12.0,
                    range: 16.0,
                    inner_angle_deg: 18.0,
                    outer_angle_deg: 42.0,
                }],
            }),
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh: 0,
                transform: identity,
                material: PbrMaterialV2 {
                    base_color: [0.82, 0.78, 0.72],
                    metallic: 0.15,
                    roughness: 0.38,
                    emissive: [0.0, 0.0, 0.0],
                    base_color_texture: None,
                    metallic_roughness_texture: None,
                    normal_map: None,
                    normal_scale: 1.0,
                },
                opacity: 255,
                depth_test: true,
                velocity: Some([3.5, -1.75]),
            }),
            OpV2::EndShutterSample,
            OpV2::PostOp(PostOpV2::VelocityMotionBlur {
                shutter_angle_deg: 180.0,
                phase_deg: -90.0,
            }),
            OpV2::PostOp(PostOpV2::ToneMap {
                mode: ToneMapMode::None,
            }),
        ],
    };
    let cpu = execute_frame_v2(&program, &pool)?;
    let mut unblurred = program.clone();
    unblurred
        .ops
        .retain(|op| !matches!(op, OpV2::PostOp(PostOpV2::VelocityMotionBlur { .. })));
    let cpu_unblurred = execute_frame_v2(&unblurred, &pool)?;
    assert_ne!(
        cpu, cpu_unblurred,
        "mesh velocity blur must visibly alter a moving point/spot-lit mesh"
    );
    assert_gpu_parity("wave-a-pbr-skinned-local-lights-velocity", &program, &pool)?;
    Ok(())
}

#[test]
fn gpu_v2_wave_a_color_pipeline_tetrahedral_hue_curves_workspace_and_qualifier_match_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::color::{QualifierMatteMode, WorkingSpace};
    use rastr_ir::lut::LutInterpolation;
    use rastr_ir::v2::{DrawQuad3DV2, HueCurveLutV2, Lut3DV2, MaskMode, PostOpV2, ToneMapMode};
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let texture = TextureV2::new(
        0,
        8,
        8,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        (0..64)
            .flat_map(|i| {
                let x = (i % 8) as u8;
                let y = (i / 8) as u8;
                [30 + x * 28, 20 + y * 27, 220 - x * 18 - y * 9, 255]
            })
            .collect(),
    )?;
    // Strongly nonlinear 3x3x3 LUT (checkerboard corners) so trilinear and
    // tetrahedral kernels differ visibly after 8-bit quantization.
    let mut values = Vec::with_capacity(27);
    for b in 0..3 {
        for g in 0..3 {
            for r in 0..3 {
                let parity = (r + g + b) % 2;
                let rf = r as f64 / 2.0;
                let gf = g as f64 / 2.0;
                let bf = b as f64 / 2.0;
                if parity == 0 {
                    values.push([0.9 * rf.max(0.1), 0.1 * gf + 0.8 * bf, 0.2 + 0.6 * rf]);
                } else {
                    values.push([0.1 + 0.2 * gf, 0.9 * bf.max(0.1), 0.85 * gf]);
                }
            }
        }
    }
    let lut = Lut3DV2::new(0, 3, [0.0; 3], [1.0; 3], values)?;
    let hue_values: Vec<[f64; 2]> = (0..1024)
        .map(|i| {
            let t = i as f64 / 1023.0;
            [
                0.75 + 0.5 * (t * std::f64::consts::TAU).sin().abs(),
                (t - 0.5) * 0.25,
            ]
        })
        .collect();
    let hue_curve = HueCurveLutV2::new(0, 1024, hue_values)?;
    let pool = ResourcePoolV2 {
        textures: vec![texture],
        luts: vec![lut],
        hue_curves: vec![hue_curve],
        ..ResourcePoolV2::default()
    };
    let camera = CameraV2 {
        pos: [0.0, 0.0, 100.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: 60.0,
        near: 0.1,
        far: 1000.0,
    };
    let quad = DrawQuad3DV2 {
        corners: [
            [-16.0, 16.0, 0.0],
            [16.0, 16.0, 0.0],
            [16.0, -16.0, 0.0],
            [-16.0, -16.0, 0.0],
        ],
        texture: Some(0),
        tint: [255, 255, 255, 255],
        opacity: 255,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: true,
    };
    let make_program = |interpolation: LutInterpolation, qualifier: bool| ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 3,
            rate: Rational { num: 24, den: 1 },
        },
        ops: {
            let mut ops = vec![
                OpV2::BeginShutter {
                    samples: 1,
                    background: [18, 24, 30],
                },
                OpV2::SetCamera(camera),
                OpV2::DrawQuad3D(quad.clone()),
                OpV2::EndShutterSample,
                OpV2::SetWorkingSpace {
                    space: WorkingSpace::AcesCg,
                },
                OpV2::PostOp(PostOpV2::Lut3D {
                    lut_id: 0,
                    strength: 0.9,
                    interpolation,
                }),
                OpV2::PostOp(PostOpV2::HueCurves { lut_id: 0 }),
                OpV2::PostOp(PostOpV2::ColorGrade {
                    lift: [0.01, 0.0, 0.0],
                    gamma: [0.95, 1.0, 1.05],
                    gain: [1.05, 1.0, 0.95],
                    offset: [0.0, 0.0, 0.01],
                }),
                OpV2::SetWorkingSpace {
                    space: WorkingSpace::LinearRec709,
                },
                OpV2::PostOp(PostOpV2::ToneMap {
                    mode: ToneMapMode::None,
                }),
            ];
            if qualifier {
                ops.push(OpV2::PostOp(PostOpV2::HslQualifier {
                    hue_center_deg: 210.0,
                    hue_range_deg: 70.0,
                    sat_min: 0.1,
                    sat_max: 1.0,
                    luma_min: 0.0,
                    luma_max: 1.0,
                    softness: 0.35,
                    matte_mode: QualifierMatteMode::Alpha,
                }));
            }
            ops
        },
    };
    let tetra = make_program(LutInterpolation::Tetrahedral, true);
    let tri = make_program(LutInterpolation::Trilinear, true);
    let cpu_tetra = execute_frame_v2(&tetra, &pool)?;
    let cpu_tri = execute_frame_v2(&tri, &pool)?;
    assert_ne!(
        cpu_tetra, cpu_tri,
        "tetrahedral and trilinear LUT kernels must differ on nonlinear data"
    );
    assert_gpu_parity(
        "wave-a-color-tetrahedral-hue-workspace-qualifier",
        &tetra,
        &pool,
    )?;
    assert_gpu_parity(
        "wave-a-color-trilinear-hue-workspace-qualifier",
        &tri,
        &pool,
    )?;
    Ok(())
}

#[test]
fn gpu_v2_wave_a_draw_path_fill_stroke_dash_trim_matches_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::path::{DrawPathV2, LineCap, LineJoin, PathSubpathV2, PathV2};
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let polygon = PathV2::new(
        0,
        vec![
            PathSubpathV2 {
                points: vec![
                    [8.25, 6.5],
                    [42.75, 9.25],
                    [38.5, 36.25],
                    [14.75, 42.5],
                    [6.5, 28.25],
                ],
                closed: true,
            },
            PathSubpathV2 {
                points: vec![[18.5, 16.25], [31.75, 17.5], [27.25, 30.75]],
                closed: true,
            },
        ],
    )
    .map_err(|error| error.message)?;
    let line = PathV2::new(
        1,
        vec![PathSubpathV2 {
            points: vec![[6.0, 49.5], [26.0, 43.25], [44.0, 48.0], [57.5, 38.5]],
            closed: false,
        }],
    )
    .map_err(|error| error.message)?;
    let pool = ResourcePoolV2 {
        paths: vec![polygon, line],
        ..ResourcePoolV2::default()
    };
    let program = ProgramV2 {
        header: FrameHeader {
            width: 64,
            height: 64,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: vec![
            OpV2::Clear { rgb: [12, 16, 22] },
            OpV2::DrawPath(DrawPathV2 {
                path: 0,
                fill: Some([230, 90, 40, 255]),
                stroke: Some([255, 240, 220, 255]),
                stroke_width: 2.5,
                join: LineJoin::Round,
                cap: LineCap::Butt,
                dash: Vec::new(),
                dash_offset: 0.0,
                trim_start: 0.0,
                trim_end: 1.0,
                opacity: 230,
            }),
            OpV2::DrawPath(DrawPathV2 {
                path: 1,
                fill: None,
                stroke: Some([60, 180, 255, 255]),
                stroke_width: 3.0,
                join: LineJoin::Bevel,
                cap: LineCap::Round,
                dash: vec![4.0, 2.5],
                dash_offset: 1.25,
                trim_start: 0.05,
                trim_end: 0.95,
                opacity: 255,
            }),
        ],
    };
    assert_gpu_parity("wave-a-draw-path-fill-stroke-dash-trim", &program, &pool)?;
    Ok(())
}

fn gpu_gradient_pool() -> Result<ResourcePoolV2, Box<dyn std::error::Error>> {
    let gradient = TextureV2::new(
        0,
        8,
        8,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        (0..64)
            .flat_map(|i| {
                let x = i % 8;
                let y = i / 8;
                [
                    20 + (x as u8) * 30,
                    30 + (y as u8) * 28,
                    240 - (x as u8) * 18 - (y as u8) * 12,
                    255,
                ]
            })
            .collect(),
    )?;
    Ok(ResourcePoolV2 {
        textures: vec![gradient],
        ..ResourcePoolV2::default()
    })
}

fn gpu_gradient_quad(corners: [[f64; 3]; 4]) -> OpV2 {
    OpV2::DrawQuad3D(DrawQuad3DV2 {
        corners,
        texture: Some(0),
        tint: [255, 255, 255, 255],
        opacity: 255,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: true,
    })
}

fn lens_parity_fixture(
    posts: Vec<PostOpV2>,
    frame_index: u64,
) -> Result<(ProgramV2, ResourcePoolV2), Box<dyn std::error::Error>> {
    let pool = gpu_gradient_pool()?;
    let mut ops = vec![
        OpV2::BeginShutter {
            samples: 1,
            background: [8, 12, 18],
        },
        OpV2::SetCamera(CameraV2 {
            pos: [0.0, 0.0, 10.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: 60.0,
            near: 0.1,
            far: 100.0,
        }),
        gpu_gradient_quad([
            [-9.0, 9.0, 0.0],
            [9.0, 9.0, 0.0],
            [9.0, -9.0, 0.0],
            [-9.0, -9.0, 0.0],
        ]),
        OpV2::EndShutterSample,
        // Exposure pushes the linear-HDR scene above 1.0 before lens optics.
        OpV2::PostOp(PostOpV2::Exposure { ev: 1.5 }),
    ];
    ops.extend(posts.into_iter().map(OpV2::PostOp));
    ops.push(OpV2::PostOp(PostOpV2::ToneMap {
        mode: rastr_ir::v2::ToneMapMode::Reinhard,
    }));
    let program = ProgramV2 {
        header: FrameHeader {
            width: 48,
            height: 48,
            frame_index,
            rate: Rational { num: 24, den: 1 },
        },
        ops,
    };
    Ok((program, pool))
}

fn display_parity_fixture(
    post: PostOpV2,
    frame_index: u64,
    rate: Rational,
) -> Result<(ProgramV2, ResourcePoolV2), Box<dyn std::error::Error>> {
    let pool = gpu_gradient_pool()?;
    let program = ProgramV2 {
        header: FrameHeader {
            width: 48,
            height: 48,
            frame_index,
            rate,
        },
        ops: vec![
            OpV2::Clear { rgb: [12, 16, 22] },
            OpV2::SetCamera(CameraV2 {
                pos: [0.0, 0.0, 10.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 60.0,
                near: 0.1,
                far: 100.0,
            }),
            gpu_gradient_quad([
                [-9.0, 9.0, 0.0],
                [9.0, 9.0, 0.0],
                [9.0, -9.0, 0.0],
                [-9.0, -9.0, 0.0],
            ]),
            OpV2::PostOp(post),
        ],
    };
    Ok((program, pool))
}

#[test]
fn gpu_v2_lens_distortion_and_vignette_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    for (label, posts) in [
        (
            "lens distortion + vignette",
            vec![PostOpV2::LensDistortion {
                k1: 0.18,
                k2: -0.04,
                cos4_vignette: 0.8,
                fov_deg: 60.0,
            }],
        ),
        (
            "lens vignette only",
            vec![PostOpV2::LensDistortion {
                k1: 0.0,
                k2: 0.0,
                cos4_vignette: 0.6,
                fov_deg: 40.0,
            }],
        ),
    ] {
        let (program, pool) = lens_parity_fixture(posts, 0)?;
        assert_gpu_parity(label, &program, &pool)?;
    }
    Ok(())
}

#[test]
fn gpu_v2_turbulent_displace_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let rate = Rational { num: 24, den: 1 };
    for (label, seed, frame_index, speed) in [
        (
            "turbulent_displace frame 0 seed 4096",
            4096_u64,
            0_u64,
            4.0_f64,
        ),
        ("turbulent_displace frame 5 seed 4096", 4096, 5, 4.0),
        ("turbulent_displace reverse frame 5", 4096, 5, -4.0),
        ("turbulent_displace frame 3 seed 99", 99, 3, 2.5),
        ("turbulent_displace static seed 1234", 1234, 7, 0.0),
    ] {
        let (program, pool) = display_parity_fixture(
            PostOpV2::TurbulentDisplace {
                seed,
                frequency: 2.5,
                octaves: 4,
                persistence: 0.5,
                amplitude_px: 7.0,
                speed,
            },
            frame_index,
            rate,
        )?;
        assert_gpu_parity(label, &program, &pool)?;
    }
    Ok(())
}

#[test]
fn gpu_v2_wave_d_vfx_post_effects_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
    if let Err(error) = probe_gpu_adapter() {
        println!("GPU test skipped: {error}");
        return Ok(());
    }
    let rate = Rational { num: 24, den: 1 };
    let cases: Vec<(&str, PostOpV2)> = vec![
        (
            "zoom_blur",
            PostOpV2::ZoomBlur {
                center: [0.5, 0.5],
                strength: 0.35,
                samples: 16,
            },
        ),
        (
            "zoom_blur off-center",
            PostOpV2::ZoomBlur {
                center: [0.35, 0.62],
                strength: 0.8,
                samples: 24,
            },
        ),
        (
            "swirl",
            PostOpV2::Swirl {
                center: [0.5, 0.5],
                radius: 22.0,
                strength: 0.8,
                angle_deg: 180.0,
            },
        ),
        (
            "circular_ripple",
            PostOpV2::CircularRipple {
                center: [0.5, 0.5],
                frequency: 3.0,
                amplitude: 4.0,
                phase: 35.0,
                radius: 24.0,
                falloff: 0.4,
            },
        ),
        (
            "edge_glow",
            PostOpV2::EdgeGlow {
                color: [255, 128, 32],
                threshold: 0.08,
                intensity: 1.6,
                radius: 2.5,
            },
        ),
        (
            "edge_glow hard",
            PostOpV2::EdgeGlow {
                color: [32, 200, 255],
                threshold: 0.2,
                intensity: 2.4,
                radius: 0.0,
            },
        ),
        (
            "replace_color",
            PostOpV2::ReplaceColor {
                target_color: [230, 40, 60],
                new_color: [240, 40, 200],
                tolerance: 0.15,
                softness: 0.2,
            },
        ),
        ("pixelate", PostOpV2::Pixelate { block_size: 5 }),
        (
            "spectral_map",
            PostOpV2::SpectralMap {
                phase: 0.15,
                spread: 2.0,
                mix: 0.85,
            },
        ),
        (
            "radial_rays",
            PostOpV2::RadialRays {
                center: [0.5, 0.5],
                intensity: 1.5,
                decay: 0.85,
                samples: 24,
                threshold: 0.25,
            },
        ),
        (
            "radial_rays off-center",
            PostOpV2::RadialRays {
                center: [0.2, 0.25],
                intensity: 2.0,
                decay: 0.6,
                samples: 32,
                threshold: 0.1,
            },
        ),
    ];
    let checker = TextureV2::new(
        0,
        8,
        8,
        PixelFormat::Rgba8Unorm,
        rastr_ir::v2::ColorSpace::Srgb,
        (0..64)
            .flat_map(|i| {
                let x = (i % 8) as u8;
                let y = (i / 8) as u8;
                if ((x / 2) + (y / 2)) % 2 == 0 {
                    [230, 40, 60, 255]
                } else {
                    [30, 200, 240, 255]
                }
            })
            .collect(),
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![checker],
        ..ResourcePoolV2::default()
    };
    for (label, post) in cases {
        let program = ProgramV2 {
            header: FrameHeader {
                width: 48,
                height: 48,
                frame_index: 0,
                rate,
            },
            ops: vec![
                OpV2::Clear { rgb: [20, 30, 40] },
                OpV2::SetCamera(CameraV2 {
                    pos: [0.0, 0.0, 10.0],
                    target: [0.0, 0.0, 0.0],
                    up: [0.0, 1.0, 0.0],
                    fov_deg: 60.0,
                    near: 0.1,
                    far: 100.0,
                }),
                OpV2::DrawQuad3D(DrawQuad3DV2 {
                    corners: [
                        [-5.0, 5.0, 0.0],
                        [5.0, 5.0, 0.0],
                        [5.0, -5.0, 0.0],
                        [-5.0, -5.0, 0.0],
                    ],
                    texture: Some(0),
                    tint: [255, 255, 255, 255],
                    opacity: 255,
                    blend: BlendMode::SrcOver,
                    mask: None,
                    mask_mode: MaskMode::Alpha,
                    depth_test: true,
                }),
                OpV2::PostOp(post),
            ],
        };
        assert_gpu_parity(label, &program, &pool)?;
    }
    Ok(())
}
