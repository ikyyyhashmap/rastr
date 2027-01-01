//! Deterministic tests for the v0.2 CPU executor and minimal IR v0.2 vertical
//! slice: pinhole projection, quad rasterization, depth tie-break, Porter-Duff
//! alpha blending, and strict error behavior.

use rastr_backend::{BackendError, execute_frame_v2, execute_rbc_v2};
use rastr_ir::v2::{
    BlendMode, CameraV2, ColorSpace, DrawQuad3DV2, MaskMode, OpV2, PixelFormat, ProgramV2,
    ResourcePoolV2, TextureV2, encode_rbc_v2,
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
