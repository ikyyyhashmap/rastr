//! Deterministic tests for the v0.2 CPU executor and minimal IR v0.2 vertical
//! slice: pinhole projection, quad rasterization, depth tie-break, Porter-Duff
//! alpha blending, and strict error behavior.

use rastr_backend::{BackendError, execute_frame_v2, execute_rbc_v2};
use rastr_ir::v2::{
    BlendMode, CameraV2, ColorSpace, DrawQuad3DV2, MaskMode, OpV2, PixelFormat, PostOpV2,
    ProgramV2, ResourcePoolV2, TextureV2, ToneMapMode, encode_rbc_v2,
};
use rastr_ir::{FrameHeader, IrError, Rational};

fn header(width: u32, height: u32) -> FrameHeader {
    FrameHeader {
        width,
        height,
        frame_index: 0,
        rate: Rational { num: 30, den: 1 },
    }
}

fn camera(pos_z: f64, fov_deg: f64) -> CameraV2 {
    CameraV2 {
        pos: [0.0, 0.0, pos_z],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg,
        near: 0.1,
        far: 100.0,
    }
}

fn quad_at_z(corners_xy: [[f64; 2]; 4], z: f64) -> [[f64; 3]; 4] {
    [
        [corners_xy[0][0], corners_xy[0][1], z],
        [corners_xy[1][0], corners_xy[1][1], z],
        [corners_xy[2][0], corners_xy[2][1], z],
        [corners_xy[3][0], corners_xy[3][1], z],
    ]
}

fn solid_quad(corners: [[f64; 3]; 4], tint: [u8; 4], opacity: u8) -> DrawQuad3DV2 {
    DrawQuad3DV2 {
        corners,
        texture: None,
        tint,
        opacity,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: true,
    }
}

fn rgba_at(buffer: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let index = (y * width + x) * 4;
    [
        buffer[index],
        buffer[index + 1],
        buffer[index + 2],
        buffer[index + 3],
    ]
}

fn non_black_count(buffer: &[u8]) -> usize {
    buffer
        .chunks_exact(4)
        .filter(|pixel| pixel[0] != 0 || pixel[1] != 0 || pixel[2] != 0)
        .count()
}

#[test]
fn clear_and_solid_quad3d_render_expected_pixels() -> Result<(), Box<dyn std::error::Error>> {
    let program = ProgramV2 {
        header: header(8, 8),
        ops: vec![
            OpV2::Clear { rgb: [0, 0, 0] },
            OpV2::SetCamera(camera(10.0, 60.0)),
            OpV2::DrawQuad3D(solid_quad(
                quad_at_z([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], 0.0),
                [255, 255, 255, 255],
                255,
            )),
        ],
    };
    let pool = ResourcePoolV2::default();
    let buffer = execute_frame_v2(&program, &pool)?;
    assert_eq!(buffer.len(), 8 * 8 * 4);
    for (x, y) in [(3_usize, 3_usize), (4, 3), (3, 4), (4, 4)] {
        assert_eq!(rgba_at(&buffer, 8, x, y), [255, 255, 255, 255]);
    }
    assert_eq!(rgba_at(&buffer, 8, 0, 0), [0, 0, 0, 255]);
    assert_eq!(rgba_at(&buffer, 8, 7, 7), [0, 0, 0, 255]);
    assert_eq!(non_black_count(&buffer), 4);
    Ok(())
}

#[test]
fn smaller_fov_zooms_in() -> Result<(), Box<dyn std::error::Error>> {
    let corners = quad_at_z([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], 0.0);
    let make_program = |fov_deg: f64| ProgramV2 {
        header: header(64, 64),
        ops: vec![
            OpV2::Clear { rgb: [0, 0, 0] },
            OpV2::SetCamera(camera(10.0, fov_deg)),
            OpV2::DrawQuad3D(solid_quad(corners, [255, 255, 255, 255], 255)),
        ],
    };
    let pool = ResourcePoolV2::default();
    let wide = execute_frame_v2(&make_program(60.0), &pool)?;
    let narrow = execute_frame_v2(&make_program(30.0), &pool)?;
    let wide_count = non_black_count(&wide);
    let narrow_count = non_black_count(&narrow);
    assert!(wide_count > 0, "60-degree quad must cover pixels");
    assert!(
        narrow_count > wide_count,
        "30-degree fov must project strictly larger than 60-degree fov ({narrow_count} vs {wide_count})"
    );
    Ok(())
}

#[test]
fn pinhole_one_to_one_mapping_at_plane_z_zero() -> Result<(), Box<dyn std::error::Error>> {
    let width = 8_u32;
    let height = 8_u32;
    let distance = 10.0_f64;
    let fov_deg = 2.0 * (f64::from(height) / 2.0).atan2(distance).to_degrees();
    // Plane z = 0 is exactly `distance` units in front of the camera at z = d.
    // fov = 2 * atan2(H/2, d) makes the plane map 1:1 to pixels at z = 0.
    let corners = quad_at_z([[1.0, 3.0], [3.0, 3.0], [3.0, 1.0], [1.0, 1.0]], 0.0);
    let program = ProgramV2 {
        header: header(width, height),
        ops: vec![
            OpV2::Clear { rgb: [0, 0, 0] },
            OpV2::SetCamera(camera(distance, fov_deg)),
            OpV2::DrawQuad3D(solid_quad(corners, [255, 255, 255, 255], 255)),
        ],
    };
    let pool = ResourcePoolV2::default();
    let buffer = execute_frame_v2(&program, &pool)?;
    // World x in [1, 3] and y in [1, 3] on the z=0 plane map exactly to
    // screen x in [5, 7] and screen y in [1, 3], i.e. four pixels.
    for (x, y) in [(5_usize, 1_usize), (6, 1), (5, 2), (6, 2)] {
        assert_eq!(rgba_at(&buffer, width as usize, x, y), [255, 255, 255, 255]);
    }
    assert_eq!(non_black_count(&buffer), 4);
    Ok(())
}

#[test]
fn coplanar_equal_z_tie_break_and_porter_duff_alpha() -> Result<(), Box<dyn std::error::Error>> {
    let width = 8_u32;
    let corners = quad_at_z([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], 0.0);
    let pool = ResourcePoolV2::default();

    // Later opaque draw wins at equal z.
    let tie_program = ProgramV2 {
        header: header(width, width),
        ops: vec![
            OpV2::Clear { rgb: [0, 0, 0] },
            OpV2::SetCamera(camera(10.0, 60.0)),
            OpV2::DrawQuad3D(solid_quad(corners, [255, 0, 0, 255], 255)),
            OpV2::DrawQuad3D(solid_quad(corners, [0, 0, 255, 255], 255)),
        ],
    };
    let tie_buffer = execute_frame_v2(&tie_program, &pool)?;
    assert_eq!(rgba_at(&tie_buffer, 8, 3, 3), [0, 0, 255, 255]);

    // Porter-Duff source-over: 50% white over opaque black => [128, 128, 128, 255].
    let alpha_program = ProgramV2 {
        header: header(width, width),
        ops: vec![
            OpV2::Clear { rgb: [0, 0, 0] },
            OpV2::SetCamera(camera(10.0, 60.0)),
            OpV2::DrawQuad3D(solid_quad(corners, [255, 255, 255, 255], 128)),
        ],
    };
    let alpha_buffer = execute_frame_v2(&alpha_program, &pool)?;
    assert_eq!(rgba_at(&alpha_buffer, 8, 3, 3), [128, 128, 128, 255]);

    // A farther quad drawn later must fail the depth test and not overwrite.
    let far_corners = quad_at_z([[-2.0, 2.0], [2.0, 2.0], [2.0, -2.0], [-2.0, -2.0]], -5.0);
    let depth_program = ProgramV2 {
        header: header(width, width),
        ops: vec![
            OpV2::Clear { rgb: [0, 0, 0] },
            OpV2::SetCamera(camera(10.0, 60.0)),
            OpV2::DrawQuad3D(solid_quad(corners, [255, 255, 255, 255], 255)),
            OpV2::DrawQuad3D(solid_quad(far_corners, [255, 0, 0, 255], 255)),
        ],
    };
    let depth_buffer = execute_frame_v2(&depth_program, &pool)?;
    assert_eq!(rgba_at(&depth_buffer, 8, 3, 3), [255, 255, 255, 255]);
    Ok(())
}

#[test]
fn textured_quad_uses_uv_orientation_and_sampling() -> Result<(), Box<dyn std::error::Error>> {
    let width = 8_u32;
    let height = 8_u32;
    let distance = 10.0_f64;
    let fov_deg = 2.0 * (f64::from(height) / 2.0).atan2(distance).to_degrees();
    // 2x1 texture: left pixel red, right pixel blue.
    let texture = TextureV2::new(
        0,
        2,
        1,
        PixelFormat::Rgba8Unorm,
        ColorSpace::Srgb,
        vec![255, 0, 0, 255, 0, 0, 255, 255],
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![texture],
        ..ResourcePoolV2::default()
    };
    let corners = quad_at_z([[-2.0, 2.0], [2.0, 2.0], [2.0, -2.0], [-2.0, -2.0]], 0.0);
    let program = ProgramV2 {
        header: header(width, height),
        ops: vec![
            OpV2::Clear { rgb: [0, 0, 0] },
            OpV2::SetCamera(camera(distance, fov_deg)),
            OpV2::DrawQuad3D(DrawQuad3DV2 {
                corners,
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
    let buffer = execute_frame_v2(&program, &pool)?;
    let left = rgba_at(&buffer, width as usize, 2, 3);
    let right = rgba_at(&buffer, width as usize, 5, 3);
    assert!(
        left[0] > left[2],
        "left side of textured quad should sample the red texel, got {left:?}"
    );
    assert!(
        right[2] > right[0],
        "right side of textured quad should sample the blue texel, got {right:?}"
    );
    assert_eq!(left[3], 255);
    assert_eq!(right[3], 255);
    Ok(())
}

#[test]
fn executor_reports_explicit_errors_for_invalid_use() -> Result<(), Box<dyn std::error::Error>> {
    let corners = quad_at_z([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], 0.0);
    let pool = ResourcePoolV2::default();

    let missing_camera = ProgramV2 {
        header: header(8, 8),
        ops: vec![OpV2::DrawQuad3D(solid_quad(
            corners,
            [255, 255, 255, 255],
            255,
        ))],
    };
    assert_eq!(
        execute_frame_v2(&missing_camera, &pool),
        Err(BackendError::MissingCamera { op_index: 0 })
    );

    let unbalanced_push = ProgramV2 {
        header: header(8, 8),
        ops: vec![OpV2::PushTarget],
    };
    assert!(matches!(
        execute_frame_v2(&unbalanced_push, &pool),
        Err(BackendError::Ir(IrError::InvalidOpV2 { op_index: 0, .. }))
    ));

    let underflow_pop = ProgramV2 {
        header: header(8, 8),
        ops: vec![OpV2::PopTarget],
    };
    assert!(matches!(
        execute_frame_v2(&underflow_pop, &pool),
        Err(BackendError::Ir(IrError::InvalidOpV2 { op_index: 0, .. }))
    ));

    let difference = ProgramV2 {
        header: header(8, 8),
        ops: vec![
            OpV2::Clear { rgb: [10, 20, 30] },
            OpV2::SetCamera(camera(10.0, 60.0)),
            OpV2::DrawQuad3D(DrawQuad3DV2 {
                blend: BlendMode::Difference,
                ..solid_quad(corners, [10, 20, 30, 255], 255)
            }),
        ],
    };
    let difference_buffer = execute_frame_v2(&difference, &pool)?;
    assert_eq!(rgba_at(&difference_buffer, 8, 3, 3), [0, 0, 0, 255]);

    let missing_texture = ProgramV2 {
        header: header(8, 8),
        ops: vec![
            OpV2::SetCamera(camera(10.0, 60.0)),
            OpV2::DrawQuad3D(DrawQuad3DV2 {
                texture: Some(5),
                ..solid_quad(corners, [255, 255, 255, 255], 255)
            }),
        ],
    };
    assert!(matches!(
        execute_frame_v2(&missing_texture, &pool),
        Err(BackendError::Ir(IrError::InvalidOpV2 { op_index: 1, .. }))
    ));
    Ok(())
}

#[test]
fn rbc_v2_round_trip_matches_direct_execution() -> Result<(), Box<dyn std::error::Error>> {
    let program = ProgramV2 {
        header: header(8, 8),
        ops: vec![
            OpV2::Clear { rgb: [1, 2, 3] },
            OpV2::SetCamera(camera(10.0, 60.0)),
            OpV2::DrawQuad3D(solid_quad(
                quad_at_z([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], 0.0),
                [200, 100, 50, 255],
                255,
            )),
        ],
    };
    let pool = ResourcePoolV2::default();
    let direct = execute_frame_v2(&program, &pool)?;
    let bytes = encode_rbc_v2(&program)?;
    let (decoded_header, via_rbc) = execute_rbc_v2(&bytes, &pool)?;
    assert_eq!(decoded_header, program.header);
    assert_eq!(via_rbc, direct);
    Ok(())
}

fn motion_blur_program(
    velocity: Option<[[f64; 2]; 4]>,
    angle_deg: f64,
    phase_deg: f64,
) -> ProgramV2 {
    let corners = [
        [-18.0, 18.0, 0.0],
        [18.0, 18.0, 0.0],
        [18.0, -18.0, 0.0],
        [-18.0, -18.0, 0.0],
    ];
    let mut ops = vec![
        OpV2::BeginShutter {
            samples: 1,
            background: [0, 0, 0],
        },
        OpV2::SetCamera(camera(100.0, 60.0)),
    ];
    if let Some(corners) = velocity {
        ops.push(OpV2::SetVelocity { corners });
    }
    ops.push(OpV2::DrawQuad3D(DrawQuad3DV2 {
        corners,
        texture: None,
        tint: [255, 255, 255, 255],
        opacity: 255,
        blend: BlendMode::SrcOver,
        mask: None,
        mask_mode: MaskMode::Alpha,
        depth_test: true,
    }));
    ops.push(OpV2::EndShutterSample);
    ops.push(OpV2::PostOp(PostOpV2::VelocityMotionBlur {
        shutter_angle_deg: angle_deg,
        phase_deg,
    }));
    ops.push(OpV2::PostOp(PostOpV2::ToneMap {
        mode: ToneMapMode::None,
    }));
    ProgramV2 {
        header: header(64, 64),
        ops,
    }
}

fn lit_bounds(buffer: &[u8], width: usize, height: usize) -> (usize, usize, usize, usize, u64) {
    let mut min_x = usize::MAX;
    let mut max_x = 0_usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0_usize;
    let mut sum = 0_u64;
    for y in 0..height {
        for x in 0..width {
            let value = u64::from(buffer[(y * width + x) * 4]);
            if value > 0 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                sum += value;
            }
        }
    }
    (min_x, max_x, min_y, max_y, sum)
}

#[test]
fn velocity_motion_blur_zero_velocity_is_bit_identical_to_unblurred()
-> Result<(), Box<dyn std::error::Error>> {
    let pool = ResourcePoolV2::default();
    let stationary = motion_blur_program(None, 180.0, -90.0);
    let zero_explicit = motion_blur_program(Some([[0.0; 2]; 4]), 180.0, -90.0);
    let mut unblurred = stationary.clone();
    unblurred
        .ops
        .retain(|op| !matches!(op, OpV2::PostOp(PostOpV2::VelocityMotionBlur { .. })));
    let base = execute_frame_v2(&unblurred, &pool)?;
    assert_eq!(execute_frame_v2(&stationary, &pool)?, base);
    assert_eq!(execute_frame_v2(&zero_explicit, &pool)?, base);
    // A stationary scene must leave every pixel exactly as rendered.
    assert!(base.chunks_exact(4).any(|pixel| pixel[0] > 0));
    Ok(())
}

#[test]
fn velocity_motion_blur_blurs_symmetrically_along_motion_axis_proportional_to_angle()
-> Result<(), Box<dyn std::error::Error>> {
    let pool = ResourcePoolV2::default();
    let velocity = Some([[8.0, 0.0]; 4]);
    let angle_90 = execute_frame_v2(&motion_blur_program(velocity, 90.0, -45.0), &pool)?;
    let angle_180 = execute_frame_v2(&motion_blur_program(velocity, 180.0, -90.0), &pool)?;
    let angle_360 = execute_frame_v2(&motion_blur_program(velocity, 360.0, -180.0), &pool)?;
    let unblurred = execute_frame_v2(&motion_blur_program(None, 180.0, -90.0), &pool)?;
    let row = |buffer: &[u8], y: usize| -> Vec<u8> {
        (0..64).map(|x| buffer[(y * 64 + x) * 4]).collect()
    };
    let base_row = row(&unblurred, 32);
    let row_90 = row(&angle_90, 32);
    let row_180 = row(&angle_180, 32);
    let row_360 = row(&angle_360, 32);
    let ramp_pixels = |values: &[u8]| -> usize {
        values
            .iter()
            .filter(|value| **value > 0 && **value < 255)
            .count()
    };
    // Horizontal blur ramps grow monotonically with the shutter angle.
    let ramp_90 = ramp_pixels(&row_90);
    let ramp_180 = ramp_pixels(&row_180);
    let ramp_360 = ramp_pixels(&row_360);
    assert_eq!(
        ramp_pixels(&base_row),
        0,
        "unblurred card row is hard-edged"
    );
    assert!(
        ramp_90 > 0 && ramp_180 > ramp_90 && ramp_360 > ramp_180,
        "blur support must grow with shutter angle: 90={ramp_90} 180={ramp_180} 360={ramp_360}"
    );
    // Symmetric around the card's center column (min+max column = 63).
    for values in [&row_90, &row_180, &row_360] {
        let min_x = values.iter().position(|v| *v > 0).unwrap_or(0);
        let max_x = values.iter().rposition(|v| *v > 0).unwrap_or(0);
        assert_eq!(
            min_x + max_x,
            63,
            "blur must remain centered on the motion axis"
        );
        for x in 0..32 {
            assert_eq!(
                values[x],
                values[63 - x],
                "row {x} must mirror column {}",
                63 - x
            );
        }
    }
    // Motion is strictly along +x: rows far from the card stay black, and the
    // card's vertical support is identical to the unblurred frame.
    let (_, _, ymin_base, ymax_base, _) = lit_bounds(&unblurred, 64, 64);
    let (_, _, ymin_360, ymax_360, _) = lit_bounds(&angle_360, 64, 64);
    assert_eq!((ymin_base, ymax_base), (ymin_360, ymax_360));
    assert_eq!(angle_360[10 * 64 * 4], 0);
    // 360 degrees is twice the shutter displacement of 180 degrees: the
    // half-maximum blur profile widens accordingly.
    let half_max_width = |values: &[u8]| -> usize {
        let peak = values.iter().copied().max().unwrap_or(0);
        let threshold = peak / 2;
        values
            .iter()
            .filter(|value| **value >= threshold && **value < peak)
            .count()
    };
    assert!(
        half_max_width(&row_360) > half_max_width(&row_180),
        "360-degree shutter must blur wider than 180-degree: 180={} 360={}",
        half_max_width(&row_180),
        half_max_width(&row_360)
    );
    Ok(())
}

#[test]
fn color_grade_lut3d_and_curves_execute_in_linear_hdr_on_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{CurveLutV2, Lut3DV2};

    // Build a 4x4 source texture spanning the tonal range.
    let tex = TextureV2::new(
        0,
        4,
        4,
        PixelFormat::Rgba8Unorm,
        ColorSpace::Srgb,
        (0..16)
            .flat_map(|index| {
                let x = (index % 4) as u8;
                let y = (index / 4) as u8;
                [x * 85, y * 85, 128, 255]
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
        .map(|value| [value[0] * 1.2, value[1], value[2] * 0.8])
        .collect();
    let warm = Lut3DV2::new(1, 2, [0.0; 3], [1.0; 3], warm_values)?;
    let size = rastr_ir::lut::CURVE_LUT_SIZE;
    let rgb_table = rastr_ir::bake_monotone_curve(&[[0.0, 0.0], [0.5, 0.55], [1.0, 1.0]], size)
        .map_err(|error| error.message)?;
    let luma_table = rastr_ir::bake_monotone_curve(&[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]], size)
        .map_err(|error| error.message)?;
    let curve_values: Vec<[f64; 4]> = rgb_table
        .iter()
        .zip(luma_table.iter())
        .map(|(rgb, luma)| [*rgb, *rgb, *rgb, *luma])
        .collect();
    let curve = CurveLutV2::new(0, size, curve_values)?;
    let pool = ResourcePoolV2 {
        textures: vec![tex],
        luts: vec![identity.clone(), warm.clone()],
        curves: vec![curve],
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
    let base_ops = |grade: Vec<PostOpV2>| -> Vec<OpV2> {
        let mut ops = vec![
            OpV2::BeginShutter {
                samples: 1,
                background: [30, 40, 50],
            },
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
            OpV2::EndShutterSample,
        ];
        ops.extend(grade.into_iter().map(OpV2::PostOp));
        ops.push(OpV2::PostOp(PostOpV2::ToneMap {
            mode: ToneMapMode::None,
        }));
        ops
    };
    let identity_program = ProgramV2 {
        header: header(32, 32),
        ops: base_ops(vec![PostOpV2::Lut3D {
            lut_id: 0,
            strength: 1.0,
        }]),
    };
    let plain_program = ProgramV2 {
        header: header(32, 32),
        ops: base_ops(vec![]),
    };
    let identity_rgba = execute_frame_v2(&identity_program, &pool)?;
    let plain_rgba = execute_frame_v2(&plain_program, &pool)?;
    let identity_mae = identity_rgba
        .iter()
        .zip(plain_rgba.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / identity_rgba.len() as f64;
    assert!(
        identity_mae <= 1.0,
        "identity .cube LUT must match the ungraded frame, MAE={identity_mae}"
    );

    let graded_program = ProgramV2 {
        header: header(32, 32),
        ops: base_ops(vec![
            PostOpV2::ColorGrade {
                lift: [0.02, 0.01, 0.0],
                gamma: [0.95, 1.0, 1.05],
                gain: [1.1, 1.0, 0.9],
                offset: [0.0, 0.01, -0.01],
            },
            PostOpV2::Lut3D {
                lut_id: 1,
                strength: 0.8,
            },
            PostOpV2::Curves {
                lut_id: 0,
                luma: true,
            },
        ]),
    };
    let first = execute_frame_v2(&graded_program, &pool)?;
    let second = execute_frame_v2(&graded_program, &pool)?;
    assert_eq!(first, second, "linear grading must be deterministic");
    assert_ne!(first, plain_rgba, "grading must alter the frame");
    Ok(())
}

#[test]
fn linear_grading_post_ops_require_shutter_accumulation() {
    let program = ProgramV2 {
        header: header(8, 8),
        ops: vec![
            OpV2::Clear { rgb: [10, 20, 30] },
            OpV2::PostOp(PostOpV2::ColorGrade {
                lift: [0.0; 3],
                gamma: [1.0; 3],
                gain: [1.1; 3],
                offset: [0.0; 3],
            }),
        ],
    };
    let result = execute_frame_v2(&program, &ResourcePoolV2::default());
    assert!(matches!(
        result,
        Err(BackendError::V2State { op_index: 1, .. })
    ));
}
