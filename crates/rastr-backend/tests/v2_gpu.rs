//! Optional GPU parity test for the feature-gated wgpu v0.2 executor.
#![cfg(feature = "gpu")]

use rastr_backend::{execute_frame_v2, execute_frame_v2_gpu, probe_gpu_adapter};
use rastr_ir::v2::{
    BlendMode, CameraV2, DrawQuad3DV2, MaskMode, OpV2, PixelFormat, ProgramV2, ResourcePoolV2,
    TextureV2,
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
