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

            interpolation: rastr_ir::lut::LutInterpolation::Trilinear,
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

                interpolation: rastr_ir::lut::LutInterpolation::Trilinear,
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

fn pbr_quad_mesh(
    id: u32,
    half_extent: f64,
) -> Result<rastr_ir::v2::MeshV2, Box<dyn std::error::Error>> {
    use rastr_ir::v2::MeshV2;
    Ok(MeshV2::new(
        id,
        vec![
            [-half_extent, -half_extent, 0.0],
            [half_extent, -half_extent, 0.0],
            [half_extent, half_extent, 0.0],
            [-half_extent, half_extent, 0.0],
        ],
        vec![0, 1, 2, 0, 2, 3],
        vec![[0.0, 0.0, 1.0]; 4],
        Vec::new(),
    )?)
}

#[test]
fn pbr_executor_roughness_and_metallic_response() -> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{
        AmbientLightV2, DirectionalLightV2, DrawMesh3DV2, LightingV2, PbrMaterialV2, ResourcePoolV2,
    };
    let pool = ResourcePoolV2 {
        meshes: vec![pbr_quad_mesh(0, 2.0)?],
        ..ResourcePoolV2::default()
    };
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let render = |base_color: [f64; 3], metallic: f64, roughness: f64| {
        let program = ProgramV2 {
            header: header(48, 48),
            ops: vec![
                OpV2::Clear { rgb: [0, 0, 0] },
                OpV2::SetCamera(camera(4.0, 60.0)),
                OpV2::SetLighting(LightingV2 {
                    directional: Some(DirectionalLightV2 {
                        dir: [0.25, 0.25, 1.0],
                        color: [1.0, 1.0, 1.0],
                        intensity: 1.0,
                        cast_shadow: false,
                    }),
                    ambient: AmbientLightV2 {
                        color: [0.0, 0.0, 0.0],
                        intensity: 0.0,
                    },
                    shadow_map_size: 64,
                    environment: None,

                    point_lights: Vec::new(),
                    spot_lights: Vec::new(),
                }),
                OpV2::DrawMesh3D(DrawMesh3DV2 {
                    mesh: 0,
                    transform: identity,
                    material: PbrMaterialV2 {
                        base_color,
                        metallic,
                        roughness,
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
        execute_frame_v2(&program, &pool)
    };
    let smooth = render([0.8, 0.8, 0.8], 0.0, 0.12)?;
    let rough = render([0.8, 0.8, 0.8], 0.0, 0.8)?;
    let lum = |buf: &[u8], x: usize, y: usize| -> f64 {
        let p = rgba_at(buf, 48, x, y);
        0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
    };
    // Peak highlight is softened (strictly dimmer) at high roughness.
    let max_lum = |buf: &[u8]| -> f64 {
        let mut best = 0.0_f64;
        for y in 0..48 {
            for x in 0..48 {
                best = best.max(lum(buf, x, y));
            }
        }
        best
    };
    let smooth_peak = max_lum(&smooth);
    let rough_peak = max_lum(&rough);
    assert!(
        smooth_peak > rough_peak,
        "higher roughness must soften the highlight peak ({smooth_peak} vs {rough_peak})"
    );
    // Count pixels above mid-bright threshold: rough highlight is wider.
    let bright_count = |buf: &[u8], threshold: f64| -> usize {
        let mut count = 0_usize;
        for y in 0..48 {
            for x in 0..48 {
                if lum(buf, x, y) > threshold {
                    count += 1;
                }
            }
        }
        count
    };
    let smooth_threshold = smooth_peak * 0.55;
    let rough_count = bright_count(&rough, rough_peak * 0.9);
    let smooth_count = bright_count(&smooth, smooth_peak * 0.9);
    assert!(
        rough_count > smooth_count,
        "higher roughness must widen the highlight core ({rough_count} vs {smooth_count})"
    );
    let _ = smooth_threshold;

    // Metallic tints specular reflection with base_color.
    let red_metal = render([0.9, 0.08, 0.08], 1.0, 0.2)?;
    let blue_metal = render([0.08, 0.08, 0.9], 1.0, 0.2)?;
    let center_red = rgba_at(&red_metal, 48, 24, 24);
    let center_blue = rgba_at(&blue_metal, 48, 24, 24);
    assert!(
        center_red[0] > center_red[2] * 2,
        "red metal must reflect warm specular: {center_red:?}"
    );
    assert!(
        center_blue[2] > center_blue[0] * 2,
        "blue metal must reflect cool specular: {center_blue:?}"
    );
    // Determinism: identical inputs give byte-identical output.
    assert_eq!(smooth, render([0.8, 0.8, 0.8], 0.0, 0.12)?);
    Ok(())
}

#[test]
fn directional_pcf_shadow_casts_soft_shadow_on_receiver() -> Result<(), Box<dyn std::error::Error>>
{
    use rastr_ir::v2::{
        AmbientLightV2, DirectionalLightV2, DrawMesh3DV2, LightingV2, MeshV2, PbrMaterialV2,
        ResourcePoolV2,
    };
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
    let render = |cast_shadow: bool| {
        let program = ProgramV2 {
            header: header(96, 96),
            ops: vec![
                OpV2::Clear { rgb: [0, 0, 0] },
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
                        cast_shadow,
                    }),
                    ambient: AmbientLightV2 {
                        color: [0.0, 0.0, 0.0],
                        intensity: 0.0,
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
                        base_color: [0.0, 0.0, 0.0],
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
        execute_frame_v2(&program, &pool)
    };
    let lit = render(false)?;
    let shadowed = render(true)?;
    // Ground pixels must darken where the occluder's shadow lands.
    let mut darkened = 0_usize;
    let mut partial = 0_usize;
    for (lit_px, shadow_px) in lit.chunks_exact(4).zip(shadowed.chunks_exact(4)) {
        let lit_l = f64::from(lit_px[0]) + f64::from(lit_px[1]) + f64::from(lit_px[2]);
        let sh_l = f64::from(shadow_px[0]) + f64::from(shadow_px[1]) + f64::from(shadow_px[2]);
        if sh_l + 12.0 < lit_l {
            darkened += 1;
            if sh_l > lit_l * 0.45 {
                partial += 1;
            }
        }
    }
    assert!(
        darkened > 30,
        "occluder must cast a shadow onto the receiver plane, darkened={darkened}"
    );
    assert!(
        partial > 4,
        "3x3 PCF must produce soft penumbra pixels, partial={partial}"
    );
    // Determinism: repeated render is byte-identical.
    assert_eq!(shadowed, render(true)?);
    Ok(())
}

#[test]
fn hdr_mesh_radiance_rolls_off_through_tonemap_without_display_clipping()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{
        AmbientLightV2, DirectionalLightV2, DrawMesh3DV2, LightingV2, MeshV2, PbrMaterialV2,
        ResourcePoolV2, ToneMapMode,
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
    let scene_ops = |grade: bool, tone_map: ToneMapMode| -> Vec<OpV2> {
        let mut ops = vec![
            OpV2::BeginShutter {
                samples: 1,
                background: [0, 0, 0],
            },
            OpV2::SetCamera(camera(4.0, 60.0)),
            OpV2::SetLighting(LightingV2 {
                directional: Some(DirectionalLightV2 {
                    dir: [0.0, 0.0, 1.0],
                    color: [1.0, 1.0, 1.0],
                    intensity: 0.6,
                    cast_shadow: false,
                }),
                ambient: AmbientLightV2 {
                    color: [0.0, 0.0, 0.0],
                    intensity: 0.0,
                },
                shadow_map_size: 64,
                environment: None,

                point_lights: Vec::new(),
                spot_lights: Vec::new(),
            }),
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh: 0,
                transform: identity,
                material: PbrMaterialV2 {
                    base_color: [0.9, 0.8, 0.5],
                    metallic: 1.0,
                    roughness: 0.35,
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
        ];
        if grade {
            ops.push(OpV2::PostOp(PostOpV2::ColorGrade {
                lift: [0.0; 3],
                gamma: [1.0; 3],
                gain: [0.5; 3],
                offset: [0.0; 3],
            }));
        }
        ops.push(OpV2::PostOp(PostOpV2::ToneMap { mode: tone_map }));
        ops
    };
    let render =
        |grade: bool, tone_map: ToneMapMode| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
            let program = ProgramV2 {
                header: header(32, 32),
                ops: scene_ops(grade, tone_map),
            };
            Ok(execute_frame_v2(&program, &pool)?)
        };
    let center = |buffer: &[u8]| -> [u8; 3] {
        let base = (16 * 32 + 16) * 4;
        [buffer[base], buffer[base + 1], buffer[base + 2]]
    };
    let clamped = render(false, ToneMapMode::None)?;
    let aces = render(false, ToneMapMode::AcesFilmic)?;
    let reinhard = render(false, ToneMapMode::Reinhard)?;
    let graded = render(true, ToneMapMode::AcesFilmic)?;
    let none_px = center(&clamped);
    let aces_px = center(&aces);
    let reinhard_px = center(&reinhard);
    assert!(
        none_px.contains(&255),
        "unclamped HDR radiance must clip at display white without a tone mapper: {none_px:?}"
    );
    assert!(
        aces_px.iter().all(|value| *value < 255),
        "ACES must roll off HDR highlights instead of clipping: {aces_px:?}"
    );
    assert!(
        aces_px.iter().any(|value| *value > 20),
        "ACES highlight must stay visible: {aces_px:?}"
    );
    assert!(reinhard_px.iter().all(|value| *value < 255));
    assert_ne!(
        aces_px,
        center(&graded),
        "linear grade must act on HDR radiance before tone mapping"
    );
    assert_eq!(
        execute_frame_v2(
            &ProgramV2 {
                header: header(32, 32),
                ops: scene_ops(false, ToneMapMode::AcesFilmic),
            },
            &pool
        )?,
        aces
    );
    Ok(())
}

#[test]
fn film_grain_and_chromatic_aberration_display_post_ops() -> Result<(), Box<dyn std::error::Error>>
{
    let texture = TextureV2::new(
        0,
        4,
        4,
        PixelFormat::Rgba8Unorm,
        ColorSpace::Srgb,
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

    // Zero amount is a bit-identical identity.
    let base = execute_frame_v2(&build(vec![], 0), &pool)?;
    for (frame_index, post) in [
        (0, PostOpV2::FilmGrain { amount: 0.0 }),
        (7, PostOpV2::FilmGrain { amount: 0.0 }),
        (0, PostOpV2::ChromaticAberration { strength: 0.0 }),
        (5, PostOpV2::ChromaticAberration { strength: 0.0 }),
    ] {
        let out = execute_frame_v2(&build(vec![post], frame_index), &pool)?;
        assert_eq!(
            out, base,
            "zero-amount post op must be bit-identical identity"
        );
    }

    // Film grain changes pixels, is monochrome-additive, deterministic and
    // frame-seeded (different frames produce different grain patterns).
    let grain_frame0 =
        execute_frame_v2(&build(vec![PostOpV2::FilmGrain { amount: 0.2 }], 0), &pool)?;
    let grain_frame0_again =
        execute_frame_v2(&build(vec![PostOpV2::FilmGrain { amount: 0.2 }], 0), &pool)?;
    assert_eq!(grain_frame0, grain_frame0_again);
    assert_ne!(grain_frame0, base);
    let grain_frame1 =
        execute_frame_v2(&build(vec![PostOpV2::FilmGrain { amount: 0.2 }], 1), &pool)?;
    assert_ne!(
        grain_frame0, grain_frame1,
        "grain must be seeded by frame_index"
    );
    // Monochrome additive grain: each channel delta equals the same signed value.
    let mut compared = 0_usize;
    for (before, after) in base.chunks_exact(4).zip(grain_frame0.chunks_exact(4)) {
        if after[..3].iter().all(|v| *v > 0 && *v < 255) {
            let d0 = i32::from(after[0]) - i32::from(before[0]);
            let d1 = i32::from(after[1]) - i32::from(before[1]);
            let d2 = i32::from(after[2]) - i32::from(before[2]);
            assert_eq!(
                d0, d1,
                "monochrome grain delta at before={before:?} after={after:?}"
            );
            assert_eq!(
                d0, d2,
                "monochrome grain delta at before={before:?} after={after:?}"
            );
            compared += 1;
        }
    }
    assert!(
        compared > 100,
        "expected interior pixels to compare: {compared}"
    );
    // Grain amplitude is bounded by amount * 255.
    for (before, after) in base.chunks_exact(4).zip(grain_frame0.chunks_exact(4)) {
        for channel in 0..3 {
            let delta = (f64::from(after[channel]) - f64::from(before[channel])).abs();
            assert!(
                delta <= 0.2 * 255.0 + 1.0,
                "grain delta out of bounds: {delta}"
            );
        }
    }

    // Radial chromatic aberration: center pixels stay identical, edge pixels
    // separate red/blue, and it is deterministic.
    let chroma = execute_frame_v2(
        &build(vec![PostOpV2::ChromaticAberration { strength: 0.05 }], 0),
        &pool,
    )?;
    let chroma_again = execute_frame_v2(
        &build(vec![PostOpV2::ChromaticAberration { strength: 0.05 }], 0),
        &pool,
    )?;
    assert_eq!(chroma, chroma_again);
    assert_ne!(chroma, base);
    // Center of the canvas (24,24) sits at radius 0 => bit-identical at center.
    let center_base = &base[(24 * 48 + 24) * 4..(24 * 48 + 24) * 4 + 4];
    let center_chroma = &chroma[(24 * 48 + 24) * 4..(24 * 48 + 24) * 4 + 4];
    assert_eq!(
        center_base, center_chroma,
        "chromatic aberration must be radial (zero at center)"
    );
    Ok(())
}

#[test]
fn custom_shader_and_scene3d_ops_fail_loudly_on_cpu_only_executor()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::shader::{ShaderStageV2, ShaderV2};
    use rastr_ir::v2::{AmbientLightV2, DrawCustom3DV2, LightingV2};

    let camera_source = r#"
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
    let px = clamp(vec2<i32>(floor(pos.xy)), vec2<i32>(0), vec2<i32>(uniforms.resolution) - vec2<i32>(1));
    return textureLoad(t_color, px, 0);
}
"#;
    let scene_source = r#"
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
    return vec4<f32>(uniforms.params[0].rgb, length(uv) + view_z * 0.0 + seed * 0.0 + world_pos.x * 0.0);
}
"#;
    let camera_shader = ShaderV2::new(0, ShaderStageV2::Camera, camera_source.to_string())?;
    let scene_shader = ShaderV2::new(1, ShaderStageV2::Scene3D, scene_source.to_string())?;
    let pool = ResourcePoolV2 {
        shaders: vec![camera_shader, scene_shader],
        ..ResourcePoolV2::default()
    };
    let lighting = LightingV2 {
        directional: None,
        ambient: AmbientLightV2 {
            color: [0.1, 0.1, 0.1],
            intensity: 1.0,
        },
        shadow_map_size: 64,
        environment: None,

        point_lights: Vec::new(),
        spot_lights: Vec::new(),
    };
    let camera_post = ProgramV2 {
        header: header(8, 8),
        ops: vec![
            OpV2::BeginShutter {
                samples: 1,
                background: [0, 0, 0],
            },
            OpV2::SetCamera(camera(5.0, 45.0)),
            OpV2::EndShutterSample,
            OpV2::PostOp(PostOpV2::CustomShader {
                shader_id: 0,
                params: [[0.0; 4]; 4],
            }),
        ],
    };
    let err = match execute_frame_v2(&camera_post, &pool) {
        Ok(_) => return Err("CPU executor must reject camera custom_shader".into()),
        Err(error) => error,
    };
    assert!(
        matches!(err, BackendError::UnsupportedV2Op { op_index: 3, op } if op.contains("custom_shader")),
        "unexpected error: {err}"
    );
    let scene3d = ProgramV2 {
        header: header(8, 8),
        ops: vec![
            OpV2::BeginShutter {
                samples: 1,
                background: [0, 0, 0],
            },
            OpV2::SetCamera(camera(5.0, 45.0)),
            OpV2::SetLighting(lighting),
            OpV2::DrawCustom3D(DrawCustom3DV2 {
                shader: 1,
                instances: 4,
                seed: 7,
                bounds_min: [-1.0, -1.0, -1.0],
                bounds_max: [1.0, 1.0, 1.0],
                size_world: 0.1,
                speed: 0.1,
                params: [[0.0; 4]; 4],
                depth_test: true,
            }),
            OpV2::EndShutterSample,
        ],
    };
    let err = match execute_frame_v2(&scene3d, &pool) {
        Ok(_) => return Err("CPU executor must reject scene_3d draw_custom3d".into()),
        Err(error) => error,
    };
    assert!(
        matches!(err, BackendError::UnsupportedV2Op { op_index: 3, op } if op.contains("draw_custom3d")),
        "unexpected error: {err}"
    );
    Ok(())
}

fn textured_scene_parts() -> Result<
    (
        rastr_ir::v2::MeshV2,
        Vec<TextureV2>,
        rastr_ir::v2::EnvironmentV2,
    ),
    Box<dyn std::error::Error>,
> {
    use rastr_ir::v2::{EnvironmentV2, MeshV2};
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
    let base_pixels: Vec<u8> = (0..16 * 16)
        .flat_map(|i| {
            let x = (i % 16) as u8;
            let y = (i / 16) as u8;
            let checker = if ((x / 4) + (y / 4)) % 2 == 0 {
                220
            } else {
                60
            };
            [checker, 255 - checker, 140, 255]
        })
        .collect();
    let base = TextureV2::new(
        0,
        16,
        16,
        PixelFormat::Rgba8Unorm,
        ColorSpace::Srgb,
        base_pixels,
    )?;
    let mr_pixels: Vec<u8> = (0..16 * 16)
        .flat_map(|i| {
            let x = (i % 16) as u8;
            [0, 128 + x * 4, 230, 255]
        })
        .collect();
    let mr = TextureV2::new(
        1,
        16,
        16,
        PixelFormat::Rgba8Unorm,
        ColorSpace::LinearHdr,
        mr_pixels,
    )?;
    let normal_pixels: Vec<u8> = (0..16 * 16)
        .flat_map(|i| {
            let x = (i % 16) as f64 / 15.0;
            let y = (i / 16) as f64 / 15.0;
            let nx = (0.5 + 0.35 * (x - 0.5)).clamp(0.0, 1.0);
            let ny = (0.5 + 0.35 * (y - 0.5)).clamp(0.0, 1.0);
            [(nx * 255.0) as u8, (ny * 255.0) as u8, 250, 255]
        })
        .collect();
    let normal = TextureV2::new(
        2,
        16,
        16,
        PixelFormat::Rgba8Unorm,
        ColorSpace::LinearHdr,
        normal_pixels,
    )?;
    // Equirect environment with a bright red lobe at +Z and dim blue elsewhere.
    let width = 32_u32;
    let height = 16_u32;
    let mut source = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let v = (y as f32 + 0.5) / height as f32;
            let du = (u - 0.75).abs();
            let dv = (v - 0.5).abs();
            if du < 0.08 && dv < 0.14 {
                source.push([4.0, 0.12, 0.04]);
            } else {
                source.push([0.05, 0.08, 0.20]);
            }
        }
    }
    let environment = EnvironmentV2::new(0, width, height, source)?;
    Ok((mesh, vec![base, mr, normal], environment))
}

#[test]
fn textured_pbr_normal_map_and_validation_fail_loudly() -> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{
        AmbientLightV2, DirectionalLightV2, DrawMesh3DV2, LightingV2, MeshV2, PbrMaterialV2,
    };
    let (mesh, textures, _environment) = textured_scene_parts()?;
    let pool = ResourcePoolV2 {
        meshes: vec![mesh],
        textures,
        ..ResourcePoolV2::default()
    };
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let render = |material: PbrMaterialV2| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let program = ProgramV2 {
            header: header(64, 64),
            ops: vec![
                OpV2::Clear { rgb: [0, 0, 0] },
                OpV2::SetCamera(camera(4.0, 60.0)),
                OpV2::SetLighting(LightingV2 {
                    directional: Some(DirectionalLightV2 {
                        dir: [0.3, 0.4, 1.0],
                        color: [1.0, 1.0, 1.0],
                        intensity: 2.0,
                        cast_shadow: false,
                    }),
                    ambient: AmbientLightV2 {
                        color: [0.2, 0.2, 0.25],
                        intensity: 0.4,
                    },
                    environment: None,
                    shadow_map_size: 64,

                    point_lights: Vec::new(),
                    spot_lights: Vec::new(),
                }),
                OpV2::DrawMesh3D(DrawMesh3DV2 {
                    mesh: 0,
                    transform: identity,
                    material,
                    opacity: 255,
                    depth_test: true,

                    velocity: None,
                }),
            ],
        };
        Ok(execute_frame_v2(&program, &pool)?)
    };
    let plain = PbrMaterialV2 {
        base_color: [0.8, 0.8, 0.8],
        metallic: 0.0,
        roughness: 0.5,
        emissive: [0.0; 3],
        base_color_texture: None,
        metallic_roughness_texture: None,
        normal_map: None,
        normal_scale: 1.0,
    };
    let textured = PbrMaterialV2 {
        base_color: [1.0, 1.0, 1.0],
        metallic: 0.8,
        roughness: 1.0,
        emissive: [0.0; 3],
        base_color_texture: Some(0),
        metallic_roughness_texture: Some(1),
        normal_map: Some(2),
        normal_scale: 1.5,
    };
    let plain_pixels = render(plain)?;
    let textured_pixels = render(textured.clone())?;
    let textured_again = render(textured)?;
    assert_eq!(
        textured_pixels, textured_again,
        "textured PBR must be deterministic"
    );
    assert_ne!(plain_pixels, textured_pixels);
    // Checker base-color texture must create distinct colors across the quad.
    let left = rgba_at(&textured_pixels, 64, 20, 32);
    let right = rgba_at(&textured_pixels, 64, 44, 32);
    assert!(
        left[..3] != right[..3],
        "baseColorTexture must modulate surface color spatially: {left:?} vs {right:?}"
    );
    // Normal map without UVs/normals fails loudly, both at validation and execution.
    let no_uv = MeshV2::new(
        0,
        vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
        vec![0, 1, 2],
        Vec::new(),
        Vec::new(),
    )?;
    let bad_pool = ResourcePoolV2 {
        meshes: vec![no_uv],
        textures: textured_scene_parts()?.1,
        ..ResourcePoolV2::default()
    };
    let mut bad_material = textured_scene_material();
    bad_material.normal_map = Some(2);
    let bad_program = ProgramV2 {
        header: header(32, 32),
        ops: vec![
            OpV2::SetCamera(camera(4.0, 60.0)),
            OpV2::SetLighting(LightingV2 {
                directional: None,
                ambient: AmbientLightV2 {
                    color: [0.2, 0.2, 0.2],
                    intensity: 1.0,
                },
                environment: None,
                shadow_map_size: 64,

                point_lights: Vec::new(),
                spot_lights: Vec::new(),
            }),
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh: 0,
                transform: identity,
                material: bad_material,
                opacity: 255,
                depth_test: true,

                velocity: None,
            }),
        ],
    };
    let validation = bad_program.validate_references(&bad_pool);
    assert!(
        matches!(validation, Err(IrError::InvalidOpV2 { .. })),
        "normal map without UVs/normals must fail validation: {validation:?}"
    );
    let execution = execute_frame_v2(&bad_program, &bad_pool);
    assert!(
        execution.is_err(),
        "normal map without UVs/normals must fail execution: {execution:?}"
    );
    // Missing texture slot fails loudly.
    let mut missing = textured_scene_material();
    missing.base_color_texture = Some(99);
    let missing_program = ProgramV2 {
        header: header(32, 32),
        ops: vec![
            OpV2::SetCamera(camera(4.0, 60.0)),
            OpV2::SetLighting(LightingV2 {
                directional: None,
                ambient: AmbientLightV2 {
                    color: [0.2, 0.2, 0.2],
                    intensity: 1.0,
                },
                environment: None,
                shadow_map_size: 64,

                point_lights: Vec::new(),
                spot_lights: Vec::new(),
            }),
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh: 0,
                transform: identity,
                material: missing,
                opacity: 255,
                depth_test: true,

                velocity: None,
            }),
        ],
    };
    assert!(missing_program.validate_references(&pool).is_err());
    Ok(())
}

fn textured_scene_material() -> rastr_ir::v2::PbrMaterialV2 {
    rastr_ir::v2::PbrMaterialV2 {
        base_color: [1.0, 1.0, 1.0],
        metallic: 0.8,
        roughness: 1.0,
        emissive: [0.0; 3],
        base_color_texture: Some(0),
        metallic_roughness_texture: Some(1),
        normal_map: Some(2),
        normal_scale: 1.5,
    }
}

#[test]
fn hdr_environment_ibl_metallic_mirror_reflects_and_is_deterministic()
-> Result<(), Box<dyn std::error::Error>> {
    use rastr_ir::v2::{DrawMesh3DV2, EnvironmentRefV2, LightingV2, PbrMaterialV2};
    let (mesh, _textures, environment) = textured_scene_parts()?;
    let pool = ResourcePoolV2 {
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
    let render = |roughness: f64, environment_ref: Option<EnvironmentRefV2>| {
        let program = ProgramV2 {
            header: header(48, 48),
            ops: vec![
                OpV2::Clear { rgb: [0, 0, 0] },
                OpV2::SetCamera(camera(4.0, 60.0)),
                OpV2::SetLighting(LightingV2 {
                    directional: None,
                    ambient: rastr_ir::v2::AmbientLightV2 {
                        color: [0.0; 3],
                        intensity: 0.0,
                    },
                    environment: environment_ref,
                    shadow_map_size: 64,

                    point_lights: Vec::new(),
                    spot_lights: Vec::new(),
                }),
                OpV2::DrawMesh3D(DrawMesh3DV2 {
                    mesh: 0,
                    transform: identity,
                    material: PbrMaterialV2 {
                        base_color: [1.0, 1.0, 1.0],
                        metallic: 1.0,
                        roughness,
                        emissive: [0.0; 3],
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
        execute_frame_v2(&program, &pool)
    };
    let env_ref = Some(EnvironmentRefV2 {
        map: 0,
        intensity: 1.0,
    });
    let mirror = render(0.05, env_ref.clone())?;
    let mirror_again = render(0.05, env_ref.clone())?;
    assert_eq!(mirror, mirror_again, "HDR IBL must be deterministic");
    let rough = render(0.9, env_ref)?;
    let studio = render(0.05, None)?;
    let center = |buffer: &[u8]| rgba_at(buffer, 48, 24, 24);
    let mirror_px = center(&mirror);
    let rough_px = center(&rough);
    let studio_px = center(&studio);
    assert_ne!(mirror, studio, "HDR environment must replace studio IBL");
    assert!(
        f64::from(mirror_px[0]) > f64::from(mirror_px[2]) * 2.0,
        "roughness 0.05 metal must reflect the bright red +Z environment lobe: {mirror_px:?}"
    );
    assert!(
        mirror_px[0] > rough_px[0],
        "mirror reflection must be brighter in red than rough reflection: {mirror_px:?} vs {rough_px:?}"
    );
    assert!(
        mirror_px[0] > studio_px[0] || mirror_px[2] != studio_px[2],
        "environment reflection must differ from studio gradient: {mirror_px:?} vs {studio_px:?}"
    );
    Ok(())
}

fn lens_test_program(texture_id: u32, post: Option<PostOpV2>) -> ProgramV2 {
    let mut ops = vec![
        OpV2::BeginShutter {
            samples: 1,
            background: [0, 0, 0],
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
                [-8.0, 8.0, 0.0],
                [8.0, 8.0, 0.0],
                [8.0, -8.0, 0.0],
                [-8.0, -8.0, 0.0],
            ],
            texture: Some(texture_id),
            tint: [255, 255, 255, 255],
            opacity: 255,
            blend: BlendMode::SrcOver,
            mask: None,
            mask_mode: MaskMode::Alpha,
            depth_test: true,
        }),
        OpV2::EndShutterSample,
    ];
    if let Some(post) = post {
        ops.push(OpV2::PostOp(post));
    }
    ops.push(OpV2::PostOp(PostOpV2::ToneMap {
        mode: ToneMapMode::None,
    }));
    ProgramV2 {
        header: FrameHeader {
            width: 48,
            height: 48,
            frame_index: 0,
            rate: Rational { num: 30, den: 1 },
        },
        ops,
    }
}

#[test]
fn lens_distortion_and_vignette_cpu_golden() -> Result<(), Box<dyn std::error::Error>> {
    let gradient = TextureV2::new(
        0,
        4,
        4,
        PixelFormat::Rgba8Unorm,
        ColorSpace::Srgb,
        vec![
            255, 32, 64, 255, 64, 255, 32, 255, 32, 64, 255, 255, 255, 255, 255, 255, //
            96, 128, 160, 255, 20, 40, 60, 255, 200, 100, 50, 255, 10, 200, 10, 255, //
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255, //
            64, 64, 64, 255, 192, 192, 192, 255, 33, 66, 99, 255, 128, 128, 255, 255,
        ],
    )?;
    let white = TextureV2::new(
        1,
        1,
        1,
        PixelFormat::Rgba8Unorm,
        ColorSpace::Srgb,
        vec![255, 255, 255, 255],
    )?;
    let pool = ResourcePoolV2 {
        textures: vec![gradient, white],
        ..ResourcePoolV2::default()
    };

    // Zero parameters are a bit-identical identity.
    let base = execute_frame_v2(&lens_test_program(0, None), &pool)?;
    for post in [
        PostOpV2::LensDistortion {
            k1: 0.0,
            k2: 0.0,
            cos4_vignette: 0.0,
            fov_deg: 60.0,
        },
        PostOpV2::LensDistortion {
            k1: 0.0,
            k2: 0.0,
            cos4_vignette: 0.0,
            fov_deg: 45.0,
        },
    ] {
        let out = execute_frame_v2(&lens_test_program(0, Some(post)), &pool)?;
        assert_eq!(out, base, "zero lens distortion must be bit-identical");
    }

    // Nonzero radial distortion changes pixels deterministically.
    let distort = PostOpV2::LensDistortion {
        k1: 0.2,
        k2: -0.05,
        cos4_vignette: 0.0,
        fov_deg: 60.0,
    };
    let distorted = execute_frame_v2(&lens_test_program(0, Some(distort.clone())), &pool)?;
    let distorted_again = execute_frame_v2(&lens_test_program(0, Some(distort)), &pool)?;
    assert_eq!(
        distorted, distorted_again,
        "lens distortion must be deterministic"
    );
    assert_ne!(
        distorted, base,
        "nonzero lens distortion must change pixels"
    );

    // Natural cos^4 vignette falls off radially from the center.
    let vignette = execute_frame_v2(
        &lens_test_program(
            1,
            Some(PostOpV2::LensDistortion {
                k1: 0.0,
                k2: 0.0,
                cos4_vignette: 1.0,
                fov_deg: 60.0,
            }),
        ),
        &pool,
    )?;
    let center = rgba_at(&vignette, 48, 24, 24);
    let mid = rgba_at(&vignette, 48, 36, 24);
    let corner = rgba_at(&vignette, 48, 0, 0);
    assert_eq!(center[3], 255);
    assert_eq!(corner[3], 255, "vignette must preserve alpha");
    assert!(
        center[0] >= mid[0] && mid[0] > corner[0] && corner[0] > 0,
        "vignette must fall off radially: center={center:?} mid={mid:?} corner={corner:?}"
    );

    // Lens distortion requires an active shutter accumulation.
    let display_only = ProgramV2 {
        header: header(8, 8),
        ops: vec![
            OpV2::Clear { rgb: [0, 0, 0] },
            OpV2::PostOp(PostOpV2::LensDistortion {
                k1: 0.1,
                k2: 0.0,
                cos4_vignette: 0.0,
                fov_deg: 45.0,
            }),
        ],
    };
    assert!(
        execute_frame_v2(&display_only, &pool).is_err(),
        "lens_distortion on the display canvas must fail loudly"
    );
    Ok(())
}

#[test]
fn turbulent_displace_cpu_golden() -> Result<(), Box<dyn std::error::Error>> {
    let texture = TextureV2::new(
        0,
        4,
        4,
        PixelFormat::Rgba8Unorm,
        ColorSpace::Srgb,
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
    let build = |posts: Vec<PostOpV2>, frame_index: u64, rate: Rational| ProgramV2 {
        header: FrameHeader {
            width: 48,
            height: 48,
            frame_index,
            rate,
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
    let rate = Rational { num: 24, den: 1 };
    let base = execute_frame_v2(&build(vec![], 0, rate), &pool)?;
    assert_eq!(execute_frame_v2(&build(vec![], 5, rate), &pool)?, base);

    // Amplitude 0 is a bit-identical identity.
    for frame_index in [0_u64, 5] {
        let out = execute_frame_v2(
            &build(
                vec![PostOpV2::TurbulentDisplace {
                    seed: 4096,
                    frequency: 2.0,
                    octaves: 3,
                    persistence: 0.5,
                    amplitude_px: 0.0,
                    speed: 4.0,
                }],
                frame_index,
                rate,
            ),
            &pool,
        )?;
        assert_eq!(out, base, "amplitude 0 must be a bit-identical identity");
    }

    let turbulent = |seed: u64, speed: f64| PostOpV2::TurbulentDisplace {
        seed,
        frequency: 2.0,
        octaves: 3,
        persistence: 0.5,
        amplitude_px: 6.0,
        speed,
    };
    // Deterministic repeated calls and seed sensitivity.
    let frame0 = execute_frame_v2(&build(vec![turbulent(4096, 4.0)], 0, rate), &pool)?;
    let frame0_again = execute_frame_v2(&build(vec![turbulent(4096, 4.0)], 0, rate), &pool)?;
    assert_eq!(
        frame0, frame0_again,
        "turbulent displacement must be deterministic"
    );
    assert_ne!(frame0, base, "nonzero amplitude must change pixels");
    let other_seed = execute_frame_v2(&build(vec![turbulent(4097, 4.0)], 0, rate), &pool)?;
    assert_ne!(
        frame0, other_seed,
        "different seeds must change noise fields"
    );
    // Animated evolution differs across frame indices only when speed > 0.
    let frame5 = execute_frame_v2(&build(vec![turbulent(4096, 4.0)], 5, rate), &pool)?;
    assert_ne!(frame0, frame5, "speed > 0 must animate across frames");
    let static_frame0 = execute_frame_v2(&build(vec![turbulent(4096, 0.0)], 0, rate), &pool)?;
    let static_frame5 = execute_frame_v2(&build(vec![turbulent(4096, 0.0)], 5, rate), &pool)?;
    assert_eq!(
        static_frame0, static_frame5,
        "speed 0 must not depend on frame_index"
    );

    // Invalid parameters fail loudly at program validation.
    for bad in [
        PostOpV2::TurbulentDisplace {
            seed: 1,
            frequency: 0.0,
            octaves: 2,
            persistence: 0.5,
            amplitude_px: 4.0,
            speed: 0.0,
        },
        PostOpV2::TurbulentDisplace {
            seed: 1,
            frequency: 2.0,
            octaves: 0,
            persistence: 0.5,
            amplitude_px: 4.0,
            speed: 0.0,
        },
        PostOpV2::TurbulentDisplace {
            seed: 1,
            frequency: 2.0,
            octaves: 2,
            persistence: 1.5,
            amplitude_px: 4.0,
            speed: 0.0,
        },
        PostOpV2::TurbulentDisplace {
            seed: 1,
            frequency: 2.0,
            octaves: 2,
            persistence: 0.5,
            amplitude_px: -1.0,
            speed: 0.0,
        },
        PostOpV2::TurbulentDisplace {
            seed: 1,
            frequency: 2.0,
            octaves: 2,
            persistence: 0.5,
            amplitude_px: 4.0,
            speed: f64::NAN,
        },
    ] {
        assert!(
            execute_frame_v2(&build(vec![bad], 0, rate), &pool).is_err(),
            "invalid turbulent_displace parameters must be rejected"
        );
    }
    // Non-zero speed with a zero frame-rate numerator fails loudly at execution.
    let zero_fps = build(vec![turbulent(4096, 1.0)], 0, Rational { num: 0, den: 1 });
    assert!(execute_frame_v2(&zero_fps, &pool).is_err());
    Ok(())
}

#[test]
fn wave_d_vfx_display_post_ops_cpu_golden() -> Result<(), Box<dyn std::error::Error>> {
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
                if ((x / 2) + (y / 2)) % 2 == 0 {
                    [230, 40, 60, 255]
                } else {
                    [30, 200, 240, 255]
                }
            })
            .collect(),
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
    let build = |post: Option<PostOpV2>| ProgramV2 {
        header: FrameHeader {
            width: 48,
            height: 48,
            frame_index: 0,
            rate: Rational { num: 24, den: 1 },
        },
        ops: {
            let mut ops = vec![
                OpV2::Clear { rgb: [20, 30, 40] },
                OpV2::SetCamera(camera),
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
            ];
            if let Some(post) = post {
                ops.push(OpV2::PostOp(post));
            }
            ops
        },
    };
    let base = execute_frame_v2(&build(None), &pool)?;

    let cases: Vec<(&str, PostOpV2, PostOpV2)> = vec![
        (
            "zoom_blur",
            PostOpV2::ZoomBlur {
                center: [0.5, 0.5],
                strength: 0.35,
                samples: 16,
            },
            PostOpV2::ZoomBlur {
                center: [0.5, 0.5],
                strength: 0.0,
                samples: 16,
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
            PostOpV2::Swirl {
                center: [0.5, 0.5],
                radius: 22.0,
                strength: 0.0,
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
            PostOpV2::CircularRipple {
                center: [0.5, 0.5],
                frequency: 3.0,
                amplitude: 0.0,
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
            PostOpV2::EdgeGlow {
                color: [255, 128, 32],
                threshold: 0.08,
                intensity: 0.0,
                radius: 2.5,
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
            PostOpV2::ReplaceColor {
                target_color: [0, 0, 0],
                new_color: [240, 40, 200],
                tolerance: 0.0,
                softness: 0.0,
            },
        ),
        (
            "pixelate",
            PostOpV2::Pixelate { block_size: 5 },
            PostOpV2::Pixelate { block_size: 1 },
        ),
        (
            "spectral_map",
            PostOpV2::SpectralMap {
                phase: 0.15,
                spread: 2.0,
                mix: 0.85,
            },
            PostOpV2::SpectralMap {
                phase: 0.15,
                spread: 2.0,
                mix: 0.0,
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
            PostOpV2::RadialRays {
                center: [0.5, 0.5],
                intensity: 0.0,
                decay: 0.85,
                samples: 24,
                threshold: 0.25,
            },
        ),
    ];
    for (label, active, identity) in cases {
        let frame = execute_frame_v2(&build(Some(active.clone())), &pool)?;
        let frame_again = execute_frame_v2(&build(Some(active)), &pool)?;
        assert_eq!(frame, frame_again, "{label} must be deterministic");
        assert_ne!(frame, base, "{label} must alter the frame");
        let neutral = execute_frame_v2(&build(Some(identity)), &pool)?;
        assert_eq!(
            neutral, base,
            "{label} identity parameters must be bit-identical to no op"
        );
    }

    // Invalid parameters fail loudly at program validation.
    for bad in [
        PostOpV2::ZoomBlur {
            center: [0.5, 0.5],
            strength: -0.1,
            samples: 8,
        },
        PostOpV2::ZoomBlur {
            center: [0.5, 0.5],
            strength: 0.5,
            samples: 1,
        },
        PostOpV2::ZoomBlur {
            center: [0.5, 0.5],
            strength: 0.5,
            samples: 65,
        },
        PostOpV2::ZoomBlur {
            center: [1.5, 0.5],
            strength: 0.5,
            samples: 8,
        },
        PostOpV2::Swirl {
            center: [0.5, 0.5],
            radius: -1.0,
            strength: 1.0,
            angle_deg: 90.0,
        },
        PostOpV2::Swirl {
            center: [0.5, 0.5],
            radius: 10.0,
            strength: 5.0,
            angle_deg: 90.0,
        },
        PostOpV2::CircularRipple {
            center: [0.5, 0.5],
            frequency: -1.0,
            amplitude: 4.0,
            phase: 0.0,
            radius: 20.0,
            falloff: 0.2,
        },
        PostOpV2::CircularRipple {
            center: [0.5, 0.5],
            frequency: 2.0,
            amplitude: 4.0,
            phase: 0.0,
            radius: 20.0,
            falloff: 1.5,
        },
        PostOpV2::EdgeGlow {
            color: [255, 255, 255],
            threshold: 1.5,
            intensity: 1.0,
            radius: 2.0,
        },
        PostOpV2::EdgeGlow {
            color: [255, 255, 255],
            threshold: 0.1,
            intensity: 1.0,
            radius: 100.0,
        },
        PostOpV2::ReplaceColor {
            target_color: [0, 0, 0],
            new_color: [255, 255, 255],
            tolerance: 1.5,
            softness: 0.1,
        },
        PostOpV2::Pixelate { block_size: 0 },
        PostOpV2::Pixelate { block_size: 4096 },
        PostOpV2::SpectralMap {
            phase: 0.0,
            spread: 8.0,
            mix: 1.0,
        },
        PostOpV2::SpectralMap {
            phase: 0.0,
            spread: 1.0,
            mix: f64::NAN,
        },
        PostOpV2::RadialRays {
            center: [0.5, 0.5],
            intensity: 1.0,
            decay: 1.5,
            samples: 8,
            threshold: 0.5,
        },
        PostOpV2::RadialRays {
            center: [0.5, 0.5],
            intensity: 1.0,
            decay: 0.5,
            samples: 0,
            threshold: 0.5,
        },
        PostOpV2::RadialRays {
            center: [0.5, 0.5],
            intensity: 1.0,
            decay: 0.5,
            samples: 8,
            threshold: -0.1,
        },
    ] {
        assert!(
            execute_frame_v2(&build(Some(bad)), &pool).is_err(),
            "invalid wave D post-op parameters must be rejected"
        );
    }
    Ok(())
}
