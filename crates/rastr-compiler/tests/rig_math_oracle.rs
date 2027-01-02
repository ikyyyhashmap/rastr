//! Tier A deterministic oracle matrix for rig math, 3D compositing, physical
//! camera optics, and continuous-time evaluation.
//!
//! Every rendered frame is exercised through the public compiler API and hashed
//! with SHA-256. Pure math oracles assert exact/analytic expectations in
//! addition to canonical SHA-256 digests so regressions fail deterministically.

use rastr_backend::execute_frame;
use rastr_compiler::layers3d::resolve_world_matrices;
use rastr_compiler::{
    AnimScalar, CompileAssets, Curve, FocusMode, HdrBuffer, Mat4, NormalizedBloom, NormalizedLens,
    NormalizedShutter, ShutterMode, Transform2D, apply_bloom_hdr, apply_dof_hdr, bake_simulations,
    compile_scene, compile_scene_at_times, compile_scene_to_frames, evaluate_scene_hierarchy,
    evaluate_scene_simulated, expand, shutter_sample_times, thin_lens_coc_mm, thin_lens_coc_px,
    video_source_frame,
};
use rastr_ir::{FrameProgram, Rational};
use sha2::{Digest, Sha256};
use std::path::Path;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

fn canonical_f64(value: f64) -> String {
    let normalized = if value == 0.0 { 0.0 } else { value };
    format!("{normalized:.9}")
}

fn push_f64(out: &mut String, value: f64) {
    out.push_str(&canonical_f64(value));
    out.push(',');
}

fn check_digest(label: &str, actual: String, expected: &str) {
    assert_eq!(actual, expected, "SHA-256 digest mismatch for {label}");
}

fn render_scene(yaml: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let scene = compile_scene(yaml)?;
    let frames = compile_scene_to_frames(&scene)?;
    let frame = frames.first().ok_or("compiled scene produced no frames")?;
    Ok(execute_frame(frame)?)
}

fn render_programs(programs: &[FrameProgram]) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let mut out = Vec::with_capacity(programs.len());
    for program in programs {
        out.push(execute_frame(program)?);
    }
    Ok(out)
}

fn pixel_at(rgb: &[u8], width: usize, x: usize, y: usize) -> [u8; 3] {
    let index = (y * width + x) * 3;
    [rgb[index], rgb[index + 1], rgb[index + 2]]
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= 1e-9,
        "{label}: actual {actual} expected {expected}"
    );
}

// ---------------------------------------------------------------------------
// 1. NULL depth 1..4 and multi-level chain propagation
// ---------------------------------------------------------------------------

fn null_chain_yaml(depth: usize, is_3d: bool) -> String {
    let mut yaml = String::from(
        "canvas:\n  width: 20\n  height: 12\n  fps: 30/1\n  frames: 1\n  background: \"#000000\"\nelements:\n",
    );
    for level in 0..depth {
        let (pos, extra) = match level {
            0 => ("[15, 0]", "    rotation: 90\n"),
            1 => ("[0, 3]", "    scale: [2, 2]\n"),
            2 => ("[1, 0]", ""),
            _ => ("[0, 1]", ""),
        };
        yaml.push_str(&format!(
            "  - id: n{level}\n    range: [0, 1]\n    pos: {pos}\n    dim: [0, 0]\n    fill: \"#000000\"\n    opacity: 0.0\n{extra}"
        ));
        if level > 0 {
            yaml.push_str(&format!("    parent: n{}\n", level - 1));
        }
        if is_3d {
            yaml.push_str("    is_3d: true\n");
        }
    }
    yaml.push_str(&format!(
        "  - id: leaf\n    range: [0, 1]\n    parent: n{}\n    pos: [0, 0]\n    anchor: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n",
        depth - 1
    ));
    if is_3d {
        yaml.push_str("    is_3d: true\n");
    }
    yaml
}

#[test]
fn null_depth_1_to_4_and_chain_propagation() -> TestResult {
    let expected_origins = [[15.0, 0.0], [12.0, 0.0], [12.0, 2.0], [10.0, 2.0]];
    let expected_corners = [
        [[15.0, 0.0], [15.0, 2.0], [13.0, 2.0], [13.0, 0.0]],
        [[12.0, 0.0], [12.0, 4.0], [8.0, 4.0], [8.0, 0.0]],
        [[12.0, 2.0], [12.0, 6.0], [8.0, 6.0], [8.0, 2.0]],
        [[10.0, 2.0], [10.0, 6.0], [6.0, 6.0], [6.0, 2.0]],
    ];
    let digests = [
        "3feb82071ae3919cb19a0aafa67e1a98075b50974ea7eb6ef0e7fbd874f9c992",
        "8b9efacd3645c1cfffcceb87ff16c7abe0ea6c66517008a91b5fc4421c4d414c",
        "7c686508be1ba59c6ea2288e6b670e5ceec76fcc2c6d1392a6ca916c7ab351ae",
        "bf58ae44f16c30f5503ea76670ef6b555b74b9bafa904c3089d1969e107c9531",
    ];
    let mut matrix_text = String::new();
    for depth in 1..=4_usize {
        let yaml = null_chain_yaml(depth, false);
        let scene = compile_scene(&yaml)?;
        let elements = expand(&scene)?;
        assert_eq!(elements.len(), depth + 1);
        for parent in &elements[..depth] {
            assert_eq!(parent.dim, rastr_compiler::AnimVec2::Static([0.0, 0.0]));
        }
        let resolved = evaluate_scene_hierarchy(&elements, 0.0)?;
        let leaf = resolved
            .iter()
            .find(|item| item.id == "leaf")
            .ok_or("missing leaf")?;
        let origin = leaf.world.apply_point([0.0, 0.0]);
        assert_close(origin[0], expected_origins[depth - 1][0], "null origin x");
        assert_close(origin[1], expected_origins[depth - 1][1], "null origin y");
        let local_corners = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        for (corner, expected) in local_corners.iter().zip(expected_corners[depth - 1].iter()) {
            let world = leaf.world.apply_point(*corner);
            assert_close(world[0], expected[0], "null corner x");
            assert_close(world[1], expected[1], "null corner y");
            push_f64(&mut matrix_text, world[0]);
            push_f64(&mut matrix_text, world[1]);
        }
        let rgb = render_scene(&yaml)?;
        let lit = rgb.chunks_exact(3).filter(|p| *p != [0, 0, 0]).count();
        assert!(lit > 0, "depth {depth} leaf must render");
        check_digest(
            &format!("null_depth_{depth}_frame"),
            sha256_hex(&rgb),
            digests[depth - 1],
        );

        // 3D world resolution applies the canvas center + Y flip once at the
        // root, so the 2D coordinates map linearly to 3D world coordinates.
        let scene_3d = compile_scene(&null_chain_yaml(depth, true))?;
        let expanded_3d = expand(&scene_3d)?;
        let simulated_3d = evaluate_scene_simulated(
            &expanded_3d,
            0.0,
            &bake_simulations(&scene_3d, &expanded_3d)?,
        )?;
        let worlds = resolve_world_matrices(&scene_3d, &expanded_3d, &simulated_3d, 0.0)?;
        let world_3d = worlds.get("leaf").ok_or("missing 3D leaf matrix")?;
        let point_3d = world_3d.transform_point([0.0, 0.0, 0.0]);
        assert_close(
            point_3d[0],
            expected_origins[depth - 1][0] - 10.0,
            "3D null x",
        );
        assert_close(
            point_3d[1],
            6.0 - expected_origins[depth - 1][1],
            "3D null y",
        );
        assert_close(point_3d[2], 0.0, "3D null z");
    }
    check_digest(
        "null_chain_matrix",
        sha256_hex(matrix_text.as_bytes()),
        "2b8bb82cfd3db8ee37d8f63e6104490cc6e77f1d05c9295bba22a7226d8217de",
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Collapsed nested GROUP with non-zero anchor
// ---------------------------------------------------------------------------

const NESTED_GROUP_YAML: &str = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: grp_outer
    range: [0, 1]
    pos: [30, 20]
    anchor: [5, 5]
    scale: [2, 2]
    dim: [0, 0]
    fill: \"#000000\"
    opacity: 0.0
  - id: grp_inner
    range: [0, 1]
    parent: grp_outer
    pos: [3, 4]
    anchor: [2, 1]
    rotation: 90
    dim: [0, 0]
    fill: \"#000000\"
    opacity: 0.0
  - id: leaf
    range: [0, 1]
    parent: grp_inner
    pos: [1, 2]
    anchor: [0.5, 0.5]
    dim: [4, 2]
    fill: \"#ffffff\"
";

const NESTED_GROUP_YAML_3D: &str = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: grp_outer
    range: [0, 1]
    is_3d: true
    pos: [30, 20]
    anchor: [5, 5]
    scale: [2, 2]
    dim: [0, 0]
    fill: \"#000000\"
    opacity: 0.0
  - id: grp_inner
    range: [0, 1]
    parent: grp_outer
    is_3d: true
    pos: [3, 4]
    anchor: [2, 1]
    rotation: 90
    dim: [0, 0]
    fill: \"#000000\"
    opacity: 0.0
  - id: leaf
    range: [0, 1]
    parent: grp_inner
    is_3d: true
    pos: [1, 2]
    anchor: [0.5, 0.5]
    dim: [4, 2]
    fill: \"#ffffff\"
";

#[test]
fn collapsed_nested_group_with_nonzero_anchor() -> TestResult {
    let scene = compile_scene(NESTED_GROUP_YAML)?;
    let elements = expand(&scene)?;
    let resolved = evaluate_scene_hierarchy(&elements, 0.0)?;
    for id in ["grp_outer", "grp_inner"] {
        let group = resolved
            .iter()
            .find(|item| item.id == id)
            .ok_or("missing group")?;
        assert_close(group.dim[0], 0.0, "group dim width");
        assert_close(group.dim[1], 0.0, "group dim height");
        assert_close(group.local.opacity, 0.0, "group opacity");
    }
    let leaf = resolved
        .iter()
        .find(|item| item.id == "leaf")
        .ok_or("missing leaf")?;
    let expected = [[25.0, 15.0], [25.0, 23.0], [21.0, 23.0], [21.0, 15.0]];
    let local_corners = [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]];
    let mut text = String::new();
    for (corner, expected_corner) in local_corners.iter().zip(expected.iter()) {
        let world = leaf.world.apply_point(*corner);
        assert_close(world[0], expected_corner[0], "group leaf corner x");
        assert_close(world[1], expected_corner[1], "group leaf corner y");
        push_f64(&mut text, world[0]);
        push_f64(&mut text, world[1]);
    }
    let rgb = render_scene(NESTED_GROUP_YAML)?;
    assert_eq!(pixel_at(&rgb, 64, 22, 16), [255, 255, 255]);
    assert_eq!(pixel_at(&rgb, 64, 20, 16), [0, 0, 0]);
    assert_eq!(pixel_at(&rgb, 64, 25, 16), [0, 0, 0]);
    assert_eq!(rgb.chunks_exact(3).filter(|p| *p != [0, 0, 0]).count(), 32);
    check_digest(
        "nested_group_2d_frame",
        sha256_hex(&rgb),
        "041e8ef43dfe77f587a559e3e01c3adb4fda389139193a5f50c5d9e0fcd3cd0c",
    );
    check_digest(
        "nested_group_2d_matrix",
        sha256_hex(text.as_bytes()),
        "f066adb6fc8ccbd6229eddcfa88637ebf3c121b419af8a44579a4e80cb886fde",
    );

    let scene_3d = compile_scene(NESTED_GROUP_YAML_3D)?;
    let expanded_3d = expand(&scene_3d)?;
    let simulated_3d = evaluate_scene_simulated(
        &expanded_3d,
        0.0,
        &bake_simulations(&scene_3d, &expanded_3d)?,
    )?;
    let worlds = resolve_world_matrices(&scene_3d, &expanded_3d, &simulated_3d, 0.0)?;
    let leaf_world = worlds.get("leaf").ok_or("missing 3D leaf world")?;
    let world_origin = leaf_world.transform_point([0.0, 0.0, 0.0]);
    assert_close(world_origin[0], -7.0, "3D nested origin x");
    assert_close(world_origin[1], 17.0, "3D nested origin y");
    assert_close(world_origin[2], 0.0, "3D nested origin z");
    let rgb_3d = render_scene(NESTED_GROUP_YAML_3D)?;
    assert_eq!(pixel_at(&rgb_3d, 64, 22, 16), [255, 255, 255]);
    check_digest(
        "nested_group_3d_frame",
        sha256_hex(&rgb_3d),
        "041e8ef43dfe77f587a559e3e01c3adb4fda389139193a5f50c5d9e0fcd3cd0c",
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Non-commutative Euler R_x / R_y / R_z
// ---------------------------------------------------------------------------

#[test]
fn euler_rx_ry_rz_is_non_commutative_and_rzyx_ordered() -> TestResult {
    let rx = Mat4::rotation_x(90.0);
    let ry = Mat4::rotation_y(90.0);
    let rz = Mat4::rotation_z(90.0);
    let ordered = Mat4::identity().mul(&rz).mul(&ry).mul(&rx);
    let point = ordered.transform_point([1.0, 2.0, 3.0]);
    assert_close(point[0], 3.0, "Euler ordered x");
    assert_close(point[1], 2.0, "Euler ordered y");
    assert_close(point[2], -1.0, "Euler ordered z");

    let permuted_a = Mat4::identity().mul(&rx).mul(&ry).mul(&rz);
    let point_a = permuted_a.transform_point([1.0, 2.0, 3.0]);
    assert_close(point_a[0], 3.0, "Euler permuted x");
    assert_close(point_a[1], -2.0, "Euler permuted y");
    assert_close(point_a[2], 1.0, "Euler permuted z");
    assert!(
        (point[1] - point_a[1]).abs() > 1.0 || (point[2] - point_a[2]).abs() > 1.0,
        "R_x/R_y/R_z must not commute"
    );

    let mut matrix_text = String::new();
    for row in ordered.m {
        for value in row {
            push_f64(&mut matrix_text, value);
        }
    }
    check_digest(
        "euler_ordered_matrix",
        sha256_hex(matrix_text.as_bytes()),
        "766c3fdc6c8ff7b721bdd9295a766b6bc30cc8c8f941920aa8aca6ecf86038c1",
    );

    let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: euler
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [0, 0]
    dim: [4, 4]
    fill: \"#ffffff\"
    rotate_x: 90
    rotate_y: 90
    rotate_z: 90
";
    let scene = compile_scene(yaml)?;
    let elements = expand(&scene)?;
    let simulated =
        evaluate_scene_simulated(&elements, 0.0, &bake_simulations(&scene, &elements)?)?;
    let worlds = resolve_world_matrices(&scene, &elements, &simulated, 0.0)?;
    let world = worlds.get("euler").ok_or("missing euler matrix")?;
    let mapped = world.transform_point([1.0, 2.0, 3.0]);
    assert_close(mapped[0], 3.0, "scene euler x");
    assert_close(mapped[1], -2.0, "scene euler y");
    assert_close(mapped[2], -1.0, "scene euler z");
    // The root canvas transform maps the rotated translation exactly.
    let origin = world.transform_point([0.0, 0.0, 0.0]);
    assert_close(origin[0], 0.0, "scene euler origin x");
    assert_close(origin[1], 0.0, "scene euler origin y");
    assert_close(origin[2], 0.0, "scene euler origin z");

    let rendered_yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: tilted
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#ff4020\"
    rotate_x: 25
    rotate_y: 40
    rotate_z: 55
";
    let rgb = render_scene(rendered_yaml)?;
    assert!(
        rgb.chunks_exact(3).any(|pixel| pixel != [0, 0, 0]),
        "tilted Euler quad must render"
    );
    check_digest(
        "euler_tilted_frame",
        sha256_hex(&rgb),
        "cb1613ee540b875a7c13de21ee729214e5971f3ea360fa92e756d1948c3094f0",
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Non-center anchors 0.0 / 0.25 / 0.5 / 1.0
// ---------------------------------------------------------------------------

#[test]
fn non_center_anchors_quarter_fractions() -> TestResult {
    let fractions = [0.0, 0.25, 0.5, 1.0];
    let digests = [
        "42cc6f418bebc1c33e92cccce30f4d075b8ed4019f3dd123ab763e1b933ac68f",
        "26faf5044f5d3e04373ae56476f9619332fa018aac2047c12b5f4da2e6d784de",
        "f33b25691651ec40be96b41f3e4f7ec075ac2375eaafc22987177d3cef4e46db",
        "61ab32c09543972bac5c33d66b51430645ad9fca1e79f77ebf98d4c7083cea9f",
    ];
    let mut text = String::new();
    for (index, fraction) in fractions.iter().enumerate() {
        let transform = Transform2D {
            position: [20.0, 20.0],
            anchor: [8.0 * fraction, 4.0 * fraction],
            scale: [2.0, 1.0],
            rotation: 90.0,
            skew: 0.0,
            opacity: 1.0,
        };
        let matrix = transform.matrix();
        let mapped_anchor = matrix.apply_point(transform.anchor);
        assert_close(mapped_anchor[0], 20.0, "anchor maps to position x");
        assert_close(mapped_anchor[1], 20.0, "anchor maps to position y");
        let expected_corners = [
            [20.0 + 4.0 * fraction, 20.0 - 16.0 * fraction],
            [20.0 + 4.0 * fraction, 36.0 - 16.0 * fraction],
            [16.0 + 4.0 * fraction, 36.0 - 16.0 * fraction],
            [16.0 + 4.0 * fraction, 20.0 - 16.0 * fraction],
        ];
        let local_corners = [[0.0, 0.0], [8.0, 0.0], [8.0, 4.0], [0.0, 4.0]];
        for (corner, expected) in local_corners.iter().zip(expected_corners.iter()) {
            let world = matrix.apply_point(*corner);
            assert_close(world[0], expected[0], "anchor corner x");
            assert_close(world[1], expected[1], "anchor corner y");
            push_f64(&mut text, world[0]);
            push_f64(&mut text, world[1]);
        }

        let yaml = format!(
            "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: anchored
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [{}, {}]
    scale: [2, 1]
    rotation: 90
    dim: [8, 4]
    fill: \"#40ff80\"
",
            8.0 * fraction,
            4.0 * fraction
        );
        let scene = compile_scene(&yaml)?;
        let elements = expand(&scene)?;
        let simulated =
            evaluate_scene_simulated(&elements, 0.0, &bake_simulations(&scene, &elements)?)?;
        let worlds = resolve_world_matrices(&scene, &elements, &simulated, 0.0)?;
        let world = worlds.get("anchored").ok_or("missing anchored world")?;
        let anchor_world = world.transform_point([8.0 * fraction, 4.0 * fraction, 0.0]);
        assert_close(anchor_world[0], 0.0, "3D anchor world x");
        assert_close(anchor_world[1], 0.0, "3D anchor world y");
        assert_close(anchor_world[2], 0.0, "3D anchor world z");
        let expected_3d = [
            [4.0 * fraction, 16.0 * fraction],
            [4.0 * fraction, 16.0 * fraction - 16.0],
            [-4.0 + 4.0 * fraction, 16.0 * fraction - 16.0],
            [-4.0 + 4.0 * fraction, 16.0 * fraction],
        ];
        for (corner, expected) in local_corners.iter().zip(expected_3d.iter()) {
            let world_point = world.transform_point([corner[0], corner[1], 0.0]);
            assert_close(world_point[0], expected[0], "3D anchor corner x");
            assert_close(world_point[1], expected[1], "3D anchor corner y");
        }
        let rgb = render_scene(&yaml)?;
        assert!(
            rgb.chunks_exact(3).any(|pixel| pixel != [0, 0, 0]),
            "anchor fraction {fraction} must render"
        );
        check_digest(
            &format!("anchor_{index}_frame"),
            sha256_hex(&rgb),
            digests[index],
        );
    }
    check_digest(
        "anchor_corners_matrix",
        sha256_hex(text.as_bytes()),
        "52fa46364447468c9a1a373dadcd45efec4b35fc35084940548329a6421b9314",
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. Coplanar equal-Z tie-break + intersecting tilted quads
// ---------------------------------------------------------------------------

fn coplanar_yaml(first: &str, second: &str, opacity: f64) -> String {
    format!(
        "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: under
    range: [0, 1]
    is_3d: true
    pos: [16, 16]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"{first}\"
    opacity: {opacity}
    z: 0
  - id: over
    range: [0, 1]
    is_3d: true
    pos: [16, 16]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"{second}\"
    opacity: {opacity}
    z: 0
"
    )
}

#[test]
fn coplanar_equal_z_tiebreak_and_intersecting_tilted_quads() -> TestResult {
    let opaque_a = render_scene(&coplanar_yaml("#ff0000", "#0000ff", 1.0))?;
    assert_eq!(pixel_at(&opaque_a, 32, 16, 16), [0, 0, 255]);
    assert_eq!(pixel_at(&opaque_a, 32, 9, 9), [0, 0, 255]);
    check_digest(
        "coplanar_opaque_blue_wins",
        sha256_hex(&opaque_a),
        "2d9d29ae66c6317ce43ab651805ba10d708b6b5383f1fff16c9170e48a1ec0a7",
    );

    let opaque_b = render_scene(&coplanar_yaml("#0000ff", "#ff0000", 1.0))?;
    assert_eq!(pixel_at(&opaque_b, 32, 16, 16), [255, 0, 0]);
    assert_eq!(pixel_at(&opaque_b, 32, 9, 9), [255, 0, 0]);
    check_digest(
        "coplanar_opaque_red_wins",
        sha256_hex(&opaque_b),
        "d3554fea2c202669d0738232035263299bf28156923b2b8e6b93365e08d310d2",
    );

    let transparent = render_scene(&coplanar_yaml("#ff0000", "#0000ff", 0.5))?;
    assert_eq!(pixel_at(&transparent, 32, 12, 16), [64, 0, 128]);
    assert_eq!(pixel_at(&transparent, 32, 16, 12), [64, 0, 128]);
    check_digest(
        "coplanar_transparent_blue_tie",
        sha256_hex(&transparent),
        "09e13da667feaffac2b459dc4dfab99c23a3133ead7ec244ce29038e23784870",
    );

    let transparent_swapped = render_scene(&coplanar_yaml("#0000ff", "#ff0000", 0.5))?;
    assert_eq!(pixel_at(&transparent_swapped, 32, 12, 16), [128, 0, 64]);
    check_digest(
        "coplanar_transparent_red_tie",
        sha256_hex(&transparent_swapped),
        "262f2c819f0885c0489c6396c155bad324dddde1d390d44a86fbf9630a94c842",
    );

    let intersecting_yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 12]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
elements:
  - id: red_plane
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: \"#ff0000\"
    rotate_y: 30
  - id: blue_plane
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [16, 16]
    dim: [32, 32]
    fill: \"#0000ff\"
    rotate_y: -30
";
    let intersecting = render_scene(intersecting_yaml)?;
    assert_eq!(pixel_at(&intersecting, 64, 24, 32), [255, 0, 0]);
    assert_eq!(pixel_at(&intersecting, 64, 40, 32), [0, 0, 255]);
    assert_eq!(pixel_at(&intersecting, 64, 31, 32), [255, 0, 0]);
    assert_eq!(pixel_at(&intersecting, 64, 32, 32), [0, 0, 255]);
    let lit = intersecting
        .chunks_exact(3)
        .filter(|pixel| *pixel != [0, 0, 0])
        .count();
    assert!(
        lit > 100,
        "intersecting planes must cover a substantial area"
    );
    check_digest(
        "intersecting_tilted_quads",
        sha256_hex(&intersecting),
        "eb207edc3a5a3d26905e38f4265f6a0b23b52b00f080c1846182432ef04857a9",
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 6. All four mask modes in 3D
// ---------------------------------------------------------------------------

fn mask_scene_yaml(mode: &str) -> String {
    format!(
        "\
canvas:
  width: 32
  height: 32
  fps: 30/1
  frames: 1
  background: \"#000000\"
elements:
  - id: matte
    range: [0, 1]
    is_3d: true
    pos: [0, 0]
    anchor: [0, 0]
    dim: [16, 32]
    fill: \"#808080\"
    matte_only: true
  - id: subject
    range: [0, 1]
    is_3d: true
    pos: [0, 0]
    anchor: [0, 0]
    dim: [32, 32]
    fill: \"#00ff00\"
    mask:
      target: matte
      mode: {mode}
"
    )
}

#[test]
fn all_four_mask_modes_in_3d() -> TestResult {
    let alpha = render_scene(&mask_scene_yaml("alpha"))?;
    assert_eq!(pixel_at(&alpha, 32, 4, 16), [0, 255, 0]);
    assert_eq!(pixel_at(&alpha, 32, 24, 16), [0, 0, 0]);
    check_digest(
        "mask_3d_alpha",
        sha256_hex(&alpha),
        "1ee81d77b553083a22c5999cf57789e107ca7d348606741ec46d193738d08b8f",
    );

    let alpha_inverted = render_scene(&mask_scene_yaml("alpha_inverted"))?;
    assert_eq!(pixel_at(&alpha_inverted, 32, 4, 16), [0, 0, 0]);
    assert_eq!(pixel_at(&alpha_inverted, 32, 24, 16), [0, 255, 0]);
    check_digest(
        "mask_3d_alpha_inverted",
        sha256_hex(&alpha_inverted),
        "f04a0a9e7b59126290dd3abe1fbec2d7212020ec46c3890cdbd45cf3ef1d01fc",
    );

    let alias = render_scene(&mask_scene_yaml("inverted_alpha"))?;
    assert_eq!(
        alias, alpha_inverted,
        "inverted_alpha aliases alpha_inverted"
    );

    let luma = render_scene(&mask_scene_yaml("luma"))?;
    let luma_left = pixel_at(&luma, 32, 4, 16);
    assert_eq!(luma_left, [0, 128, 0]);
    assert_eq!(pixel_at(&luma, 32, 24, 16), [0, 0, 0]);
    check_digest(
        "mask_3d_luma",
        sha256_hex(&luma),
        "ac65839e8ae2cdae1f3c1c77df288eddcf8b81c9274b16bf55c973ec967000d0",
    );

    let luma_inverted = render_scene(&mask_scene_yaml("luma_inverted"))?;
    let luma_inv_left = pixel_at(&luma_inverted, 32, 4, 16);
    assert_eq!(luma_inv_left, [0, 127, 0]);
    assert_eq!(pixel_at(&luma_inverted, 32, 24, 16), [0, 0, 0]);
    check_digest(
        "mask_3d_luma_inverted",
        sha256_hex(&luma_inverted),
        "a2c52906a387c5c64fa3078d5d68b4de4e16fe36a524b4c8d769b79cefc4c4c7",
    );

    assert!(
        luma_left[1] > luma_inv_left[1] && luma_inv_left[1] > 0,
        "luma and luma_inverted must split the mask luminance"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 7. cubic_bezier overshoot + fractional continuous-time evaluation
// ---------------------------------------------------------------------------

#[test]
fn cubic_bezier_overshoot_and_fractional_continuous_time() -> TestResult {
    let overshoot = Curve::CubicBezier(0.2, 1.6, 0.4, 1.0);
    overshoot
        .validate()
        .map_err(|message| format!("curve invalid: {message}"))?;
    assert_eq!(overshoot.apply(0.0), 0.0);
    assert_eq!(overshoot.apply(1.0), 1.0);
    let expected_samples = [
        (0.1_f64, 0.621_292_800_221_462_7_f64),
        (0.25, 1.024_667_593_914_855_5),
        (0.5, 1.100_418_681_254_937),
        (0.75, 1.032_413_366_342_043_8),
        (0.9, 1.005_461_136_672_057_4),
    ];
    for (u, expected) in expected_samples {
        assert_close(
            overshoot.apply(u),
            expected,
            "cubic_bezier overshoot sample",
        );
    }
    let mut peak = 0.0_f64;
    for step in 0..=100 {
        peak = peak.max(overshoot.apply(f64::from(step) / 100.0));
    }
    assert!(peak > 1.1, "expected >1 overshoot, peak was {peak}");

    let undershoot = Curve::CubicBezier(0.2, -1.5, 0.4, 1.0);
    assert_close(
        undershoot.apply(0.1),
        -0.443_635_539_283_709_8,
        "undershoot",
    );
    assert!(undershoot.apply(0.2) < 0.0);

    let mut curve_text = String::new();
    for step in 0..=40 {
        let u = f64::from(step) / 40.0;
        push_f64(&mut curve_text, overshoot.apply(u));
        push_f64(&mut curve_text, undershoot.apply(u));
    }
    check_digest(
        "cubic_bezier_samples",
        sha256_hex(curve_text.as_bytes()),
        "ab09147d6ed9ad575982387177993d42ec30d5c4188cecac4baa41ce23df7aa1",
    );

    let yaml = "\
canvas:
  width: 160
  height: 16
  fps: 90/1
  frames: 12
  background: \"#000000\"
elements:
  - id: mover
    range: [0, 12]
    pos:
      keyframes:
        - frame: 2
          value: [10, 8]
          ease_out:
            cubic_bezier: [0.2, 1.6, 0.4, 1.0]
        - frame: 10
          value: [110, 8]
          ease_out: linear
    dim: [4, 4]
    fill: \"#ffffff\"
";
    let scene = compile_scene(yaml)?;
    let elements = expand(&scene)?;
    let times = [0.0_f64, 2.0, 2.5, 3.25, 5.5, 6.25, 7.75, 10.0, 11.0];
    let expected_x = [
        10.0,
        10.0,
        52.895_348_582_654_634,
        93.125_000_001_752_95,
        120.951_366_188_379_38,
        119.320_382_162_707_56,
        114.034_424_645_535_96,
        110.0,
        110.0,
    ];
    let mut res_text = String::new();
    for (time, expected) in times.iter().zip(expected_x.iter()) {
        let resolved = evaluate_scene_hierarchy(&elements, *time)?;
        let mover = resolved
            .iter()
            .find(|item| item.id == "mover")
            .ok_or("missing mover")?;
        assert_close(mover.local.position[0], *expected, "fractional track x");
        assert_close(mover.local.position[1], 8.0, "fractional track y");
        push_f64(&mut res_text, mover.local.position[0]);
    }
    check_digest(
        "fractional_positions",
        sha256_hex(res_text.as_bytes()),
        "cc1f856adad74c585f615506a422bfbd761c3e3e20094193266b388038e3738c",
    );

    let output_fps = Rational { num: 24, den: 1 };
    let programs = compile_scene_at_times(&scene, &times, output_fps)?;
    assert_eq!(programs.len(), times.len());
    let rendered = render_programs(&programs)?;
    let frame_digests = [
        "6e508049fd1d5d58a2bcf2bc55c9a45caf39f626f2b5ab168063924e350dce69",
        "6e508049fd1d5d58a2bcf2bc55c9a45caf39f626f2b5ab168063924e350dce69",
        "1b958465ca5e06d9248e8628233e1c9669c864396256b37fce297da22c97037d",
        "71b6b6a9b5249851302bd5b937bcdcff803a1ee4be9beeac8d10f1af27552d98",
        "09b9fdcb4a909a815a8930b1bc8c6c99ec120b2d2b70883cac89a51019a20018",
        "a87288f49fddfc6640ed78be07648aa499e57b8a25a962a19af5fb4de049aa70",
        "75eba677f3bb70091b1af6d7b3b907c09c12115011ed4cd3516101dc89af6c6d",
        "a0cc03c397788e78a4b78c75fdd6d4b1fefe93b355d5126e24e84a440c1bb321",
        "a0cc03c397788e78a4b78c75fdd6d4b1fefe93b355d5126e24e84a440c1bb321",
    ];
    for (index, program) in programs.iter().enumerate() {
        assert_eq!(program.header.frame_index, index as u64);
        assert_eq!(program.header.rate, output_fps);
        let rect_x = program
            .ops
            .iter()
            .find_map(|op| match op {
                rastr_ir::Op::BlitRect { x, .. } => Some(*x),
                _ => None,
            })
            .ok_or("fractional scene must take BlitRect fast path")?;
        let rounded = expected_x[index].round() as u32;
        assert_eq!(
            rect_x, rounded,
            "compiled fractional rect x at t={}",
            times[index]
        );
        assert!(
            rendered[index]
                .chunks_exact(3)
                .any(|pixel| pixel != [0, 0, 0]),
            "fractional rendered frame {index} must be non-empty"
        );
        check_digest(
            &format!("fractional_frame_{index}"),
            sha256_hex(&rendered[index]),
            frame_digests[index],
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 8. Near-plane clipping (w <= 0 guard)
// ---------------------------------------------------------------------------

#[test]
fn near_plane_clipping_guards_behind_camera_quads() -> TestResult {
    let behind_yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 1.0
  far: 50
elements:
  - id: behind
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [8, 8]
    dim: [16, 16]
    fill: \"#00ff00\"
    z: 10
";
    let behind = render_scene(behind_yaml)?;
    assert!(
        behind.chunks_exact(3).all(|pixel| pixel == [0, 0, 0]),
        "quad entirely behind the camera must be clipped away"
    );
    check_digest(
        "near_plane_behind_empty",
        sha256_hex(&behind),
        "f3cc103136423a57975750907ebc1d367e2985ac6338976d4d5a439f50323f4a",
    );

    let crossing_yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 45]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 25.0
  far: 200
elements:
  - id: crossing
    range: [0, 1]
    is_3d: true
    pos: [32, 32]
    anchor: [32, 32]
    dim: [64, 64]
    fill: \"#ff0000\"
    rotate_x: 60
";
    let crossing = render_scene(crossing_yaml)?;
    let lit = crossing
        .chunks_exact(3)
        .filter(|pixel| *pixel != [0, 0, 0])
        .count();
    assert!(
        lit > 0,
        "quad crossing the near plane must keep its front part"
    );
    assert!(
        lit < 64 * 64,
        "near-plane clipped quad must not cover whole canvas"
    );
    assert_eq!(pixel_at(&crossing, 64, 32, 2), [0, 0, 0]);
    assert_eq!(pixel_at(&crossing, 64, 32, 32), [255, 0, 0]);
    assert_eq!(pixel_at(&crossing, 64, 32, 60), [255, 0, 0]);
    let max_y = (0..64)
        .rev()
        .find(|y| (0..64).any(|x| pixel_at(&crossing, 64, x, *y) != [0, 0, 0]))
        .ok_or("missing lit rows")?;
    let min_y = (0..64)
        .find(|y| (0..64).any(|x| pixel_at(&crossing, 64, x, *y) != [0, 0, 0]))
        .ok_or("missing lit rows")?;
    assert!(
        min_y > 0,
        "near-clipped quad top edge must start below row 0"
    );
    assert_eq!(max_y, 63, "near-clipped quad reaches the bottom edge");
    check_digest(
        "near_plane_crossing",
        sha256_hex(&crossing),
        "2832fb191de02af7b9b415247532f8edc6cb4b4d7a6a836c7476421f7f7fe7e4",
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 9. Shutter blur monotonicity with samples 1 / 4 / 8
// ---------------------------------------------------------------------------

fn shutter_scene_yaml(samples: Option<u32>) -> String {
    let shutter = match samples {
        Some(count) => {
            format!("  shutter: {{angle_deg: 360, phase_deg: -180, samples: {count}}}\n")
        }
        None => String::new(),
    };
    format!(
        "\
canvas:
  width: 64
  height: 32
  fps: 30/1
  frames: 3
  background: \"#000000\"
camera3d:
  pos: [0, 0, 16]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 90
  near: 0.1
  far: 50
{shutter}elements:
  - id: mover
    range: [0, 3]
    is_3d: true
    pos:
      from: [16, 16]
      to: [40, 16]
      curve: linear
    anchor: [4, 4]
    dim: [8, 8]
    fill: \"#ffffff\"
"
    )
}

#[test]
fn shutter_blur_monotonicity_samples_1_4_8() -> TestResult {
    let shutter_1 = NormalizedShutter {
        angle_deg: 360.0,
        phase_deg: -180.0,
        samples: 1,
        mode: ShutterMode::Samples,
    };
    let shutter_4 = NormalizedShutter {
        angle_deg: 360.0,
        phase_deg: -180.0,
        samples: 4,
        mode: ShutterMode::Samples,
    };
    let shutter_8 = NormalizedShutter {
        angle_deg: 360.0,
        phase_deg: -180.0,
        samples: 8,
        mode: ShutterMode::Samples,
    };
    let mut times_text = String::new();
    let cases: [(&NormalizedShutter, &[f64]); 3] = [
        (&shutter_1, &[0.0]),
        (&shutter_4, &[-0.375, -0.125, 0.125, 0.375]),
        (
            &shutter_8,
            &[
                -0.4375, -0.3125, -0.1875, -0.0625, 0.0625, 0.1875, 0.3125, 0.4375,
            ],
        ),
    ];
    for (shutter, expected_offsets) in cases {
        let times = shutter_sample_times(1.0, shutter);
        assert_eq!(times.len(), expected_offsets.len());
        for (sample, expected) in times.iter().zip(expected_offsets.iter()) {
            assert_close(*sample - 1.0, *expected, "shutter sample offset");
            push_f64(&mut times_text, *sample);
        }
        let sum: f64 = times.iter().sum();
        assert_close(sum / times.len() as f64, 1.0, "shutter sample mean");
        for pair in times.windows(2) {
            assert!(pair[0] < pair[1], "shutter sample times must be ascending");
        }
    }
    check_digest(
        "shutter_sample_times",
        sha256_hex(times_text.as_bytes()),
        "3d63595247e98aed656064b20c333687c0743c9936b23672a1db7741235bf927",
    );

    let no_shutter = compile_scene(&shutter_scene_yaml(None))?;
    let no_shutter_frame = compile_scene_to_frames(&no_shutter)?;
    let no_shutter_rgb = execute_frame(&no_shutter_frame[1])?;
    let one = compile_scene(&shutter_scene_yaml(Some(1)))?;
    let one_rgb = execute_frame(&compile_scene_to_frames(&one)?[1])?;
    assert_eq!(
        one_rgb, no_shutter_rgb,
        "samples:1 must match no shutter exactly"
    );

    let mut rgb_frames = Vec::new();
    let mut spans = Vec::new();
    let mut counts = Vec::new();
    let mut peaks = Vec::new();
    let digests = [
        "67c2d8f13612ff33ddd8ac7e3b1aee7007bdad3b6ca34f13a3009530956acfbe",
        "de56ae7a014062d2f55fe7131302be3b9a72a39f4d67457efa85ea73d32d38a6",
        "c16df622700b7a7c74781d4befa569c3d8d123625f391622620b55f2b1789da6",
    ];
    for (index, samples) in [1_u32, 4, 8].iter().enumerate() {
        let scene = compile_scene(&shutter_scene_yaml(Some(*samples)))?;
        let frames = compile_scene_to_frames(&scene)?;
        let rgb = execute_frame(&frames[1])?;
        let lit_positions: Vec<usize> = rgb
            .chunks_exact(3)
            .enumerate()
            .filter(|(_, pixel)| *pixel != [0, 0, 0])
            .map(|(position, _)| position)
            .collect();
        assert!(!lit_positions.is_empty(), "samples={samples} must render");
        let mut min_x = usize::MAX;
        let mut max_x = 0_usize;
        let mut max_value = 0_u8;
        for position in &lit_positions {
            let x = position % 64;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
        }
        for pixel in rgb.chunks_exact(3) {
            max_value = max_value.max(pixel[0]);
        }
        spans.push(max_x - min_x + 1);
        counts.push(lit_positions.len());
        peaks.push(max_value);
        check_digest(
            &format!("shutter_frame_samples_{samples}"),
            sha256_hex(&rgb),
            digests[index],
        );
        rgb_frames.push(rgb);
    }
    assert!(
        spans[0] <= spans[1] && spans[1] <= spans[2] && spans[0] < spans[2],
        "motion blur support must widen with samples: {spans:?}"
    );
    assert!(
        counts[0] <= counts[1] && counts[1] <= counts[2],
        "lit pixel coverage must grow with samples: {counts:?}"
    );
    assert!(
        peaks[0] >= peaks[1] && peaks[1] >= peaks[2],
        "peak intensity must not increase with more temporal samples: {peaks:?}"
    );
    assert_eq!(peaks[0], 255);
    assert!(peaks[2] > 0 && peaks[2] < 255);
    Ok(())
}

// ---------------------------------------------------------------------------
// 10. Thin-lens CoC and DOF monotonicity
// ---------------------------------------------------------------------------

fn normalized_lens(f_stop: f64) -> NormalizedLens {
    NormalizedLens {
        focal_length_mm: 35.0,
        sensor_width_mm: 36.0,
        f_stop,
        focus_distance: Some(AnimScalar::Static(1000.0)),
        max_coc_px: 128.0,
        focus_mode: FocusMode::Manual,
        focus_target_id: None,
        af_smoothing: 0.0,
        lens_distortion_k1: 0.0,
        lens_distortion_k2: 0.0,
        cos4_vignette: 0.0,
    }
}

fn single_pixel_hdr(depth: f64) -> HdrBuffer {
    let width = 256_usize;
    let height = 16_usize;
    let mut hdr = HdrBuffer::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            hdr.depth[index] = depth;
            hdr.rgba[index] = if x == 128 && y == 8 {
                [4.0, 4.0, 4.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            };
        }
    }
    hdr
}

fn blur_support_and_peak(buffer: &HdrBuffer) -> (usize, f64) {
    let mut min_x = usize::MAX;
    let mut max_x = 0_usize;
    let mut peak = 0.0_f64;
    for y in 0..buffer.height {
        for x in 0..buffer.width {
            let value = buffer.rgba[y * buffer.width + x][0];
            peak = peak.max(value);
            if value > 1e-12 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
        }
    }
    if min_x == usize::MAX {
        (0, peak)
    } else {
        (max_x - min_x + 1, peak)
    }
}

#[test]
fn thin_lens_coc_sharp_at_focus_and_monotonic_away_from_focus() -> TestResult {
    let lens_28 = normalized_lens(2.8);
    let focus = 1000.0_f64;
    assert_eq!(thin_lens_coc_mm(35.0, 2.8, focus, focus), 0.0);
    assert_eq!(thin_lens_coc_px(&lens_28, focus, 512, focus), 0.0);

    let near_distances = [100.0_f64, 250.0, 500.0, 750.0, 900.0];
    let mut left = Vec::new();
    for z in near_distances {
        left.push(thin_lens_coc_px(&lens_28, focus, 512, z));
    }
    for pair in left.windows(2) {
        assert!(
            pair[0] > pair[1] && pair[1] > 0.0,
            "CoC must shrink monotonically toward focus from near: {left:?}"
        );
    }
    let far_distances = [1100.0_f64, 1500.0, 2000.0, 4000.0];
    let mut right = Vec::new();
    for z in far_distances {
        right.push(thin_lens_coc_px(&lens_28, focus, 512, z));
    }
    for pair in right.windows(2) {
        assert!(
            pair[1] > pair[0] && pair[0] > 0.0,
            "CoC must grow monotonically away from focus into the far field: {right:?}"
        );
    }
    let f_stops = [1.4_f64, 2.8, 5.6, 11.0];
    let mut by_fstop = Vec::new();
    for f_stop in f_stops {
        by_fstop.push(thin_lens_coc_px(
            &normalized_lens(f_stop),
            focus,
            512,
            1500.0,
        ));
    }
    for pair in by_fstop.windows(2) {
        assert!(
            pair[0] > pair[1],
            "lower f_stop must give larger CoC: {by_fstop:?}"
        );
    }
    let mut coc_text = String::new();
    for value in left.iter().chain(right.iter()).chain(by_fstop.iter()) {
        push_f64(&mut coc_text, *value);
    }
    check_digest(
        "thin_lens_coc",
        sha256_hex(coc_text.as_bytes()),
        "2fc140a68068e226b27bebfd0d127f1588add460fd74daea0c00196f2698ba61",
    );

    // z == focus_distance: CoC is below the gather threshold, so DOF is an
    // exact no-op (the focused image stays bit-identical and sharp).
    let mut focused = single_pixel_hdr(focus);
    let sharp_original = focused.clone();
    apply_dof_hdr(&mut focused, &lens_28, focus)?;
    assert_eq!(
        focused, sharp_original,
        "z == focus_distance must stay sharp"
    );
    assert_eq!(focused.rgba[8 * 256 + 129], [0.0, 0.0, 0.0, 1.0]);
    let (sharp_support, sharp_peak) = blur_support_and_peak(&focused);
    assert_eq!(sharp_support, 1);
    assert_close(sharp_peak, 4.0, "focused peak");

    let mut z_1500 = single_pixel_hdr(1500.0);
    apply_dof_hdr(&mut z_1500, &lens_28, focus)?;
    let (support_1500, peak_1500) = blur_support_and_peak(&z_1500);
    let mut z_3000 = single_pixel_hdr(3000.0);
    apply_dof_hdr(&mut z_3000, &lens_28, focus)?;
    let (support_3000, peak_3000) = blur_support_and_peak(&z_3000);
    let mut wide = single_pixel_hdr(1500.0);
    apply_dof_hdr(&mut wide, &normalized_lens(1.4), focus)?;
    let (support_wide, peak_wide) = blur_support_and_peak(&wide);

    assert!(support_1500 > 1, "out-of-focus highlight must spread");
    assert!(
        support_3000 >= support_1500 && support_wide >= support_1500,
        "farther depth and lower f_stop must not shrink blur support: {support_1500}, {support_3000}, {support_wide}"
    );
    assert!(
        peak_1500 < sharp_peak && peak_3000 <= peak_1500 && peak_wide <= peak_1500,
        "more defocus must not increase peak sharpness: sharp={sharp_peak}, z1500={peak_1500}, z3000={peak_3000}, f1.4={peak_wide}"
    );
    assert!(
        support_1500 > 1 && peak_1500 > 0.0 && peak_3000 > 0.0 && peak_wide > 0.0,
        "blurred buffers must preserve positive energy"
    );

    let mut dof_text = String::new();
    for buffer in [&z_1500, &z_3000, &wide] {
        for pixel in &buffer.rgba {
            push_f64(&mut dof_text, pixel[0]);
        }
    }
    check_digest(
        "dof_buffers",
        sha256_hex(dof_text.as_bytes()),
        "1a94a1fab13c0126a4cebc61364e0bb8daefb02e74e759b396f8934a31e1e1ab",
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 11. HDR bloom symmetry and energy bounds
// ---------------------------------------------------------------------------

#[test]
fn hdr_bloom_symmetry_and_energy_bounds() -> TestResult {
    let mut uniform = HdrBuffer::new(16, 16);
    uniform.rgba.fill([0.25, 0.5, 0.75, 1.0]);
    let original = uniform.clone();
    for intensity in [0.25_f64, 0.5, 1.0] {
        let mut buffer = original.clone();
        let bloom = NormalizedBloom {
            threshold: 0.0,
            soft_knee: 0.0,
            intensity,
            octaves: 3,
        };
        apply_bloom_hdr(&mut buffer, &bloom)?;
        let mut total_out = 0.0_f64;
        let mut total_in = 0.0_f64;
        for (out_pixel, in_pixel) in buffer.rgba.iter().zip(original.rgba.iter()) {
            for channel in 0..3 {
                assert!(
                    (out_pixel[channel] - in_pixel[channel] * (1.0 + intensity)).abs() <= 1e-9,
                    "uniform HDR bloom energy must scale by (1+intensity)"
                );
                total_out += out_pixel[channel];
                total_in += in_pixel[channel];
            }
            assert_eq!(out_pixel[3], 1.0);
        }
        assert!(
            (total_out - total_in * (1.0 + intensity)).abs() <= 1e-6,
            "uniform total energy bound must be exact"
        );
        assert!(total_out >= total_in, "additive bloom cannot reduce energy");
    }
    check_digest(
        "bloom_uniform",
        sha256_hex(
            {
                let mut buffer = original.clone();
                apply_bloom_hdr(
                    &mut buffer,
                    &NormalizedBloom {
                        threshold: 0.0,
                        soft_knee: 0.0,
                        intensity: 0.5,
                        octaves: 3,
                    },
                )?;
                let mut text = String::new();
                for pixel in &buffer.rgba {
                    for channel in pixel {
                        push_f64(&mut text, *channel);
                    }
                }
                text.into_bytes()
            }
            .as_slice(),
        ),
        "82a6e04df87e72f7bd089373c6d4543f46719f900393d43751b6326ad511c29e",
    );

    let mut impulse = HdrBuffer::new(33, 33);
    impulse.rgba.fill([0.0, 0.0, 0.0, 1.0]);
    impulse.rgba[16 * 33 + 16] = [8.0, 4.0, 2.0, 1.0];
    let impulse_before = impulse.clone();
    let bloom = NormalizedBloom {
        threshold: 0.0,
        soft_knee: 0.0,
        intensity: 0.5,
        octaves: 3,
    };
    apply_bloom_hdr(&mut impulse, &bloom)?;
    let mut total_halo = 0.0_f64;
    let mut max_input = 0.0_f64;
    for pixel in &impulse_before.rgba {
        for channel in &pixel[..3] {
            max_input = max_input.max(*channel);
        }
    }
    for y in 0..33 {
        for x in 0..33 {
            let pixel = impulse.rgba[y * 33 + x];
            let mirror_x = impulse.rgba[y * 33 + (32 - x)];
            let mirror_y = impulse.rgba[(32 - y) * 33 + x];
            let mirror_xy = impulse.rgba[(32 - y) * 33 + (32 - x)];
            let transpose = impulse.rgba[x * 33 + y];
            for channel in 0..3 {
                assert!(
                    (pixel[channel] - mirror_x[channel]).abs() <= 1e-12,
                    "bloom must be X-symmetric"
                );
                assert!(
                    (pixel[channel] - mirror_y[channel]).abs() <= 1e-12,
                    "bloom must be Y-symmetric"
                );
                assert!(
                    (pixel[channel] - mirror_xy[channel]).abs() <= 1e-12,
                    "bloom must be point-symmetric"
                );
                assert!(
                    (pixel[channel] - transpose[channel]).abs() <= 1e-12,
                    "bloom must be transpose-symmetric"
                );
                let base = impulse_before.rgba[y * 33 + x][channel];
                let value = pixel[channel];
                assert!(value >= base, "bloom output must be >= input per pixel");
                assert!(
                    value <= base + bloom.intensity * max_input + 1e-9,
                    "bloom halo pixel cannot exceed intensity * max input"
                );
                total_halo += value - base;
            }
            assert_eq!(pixel[3], 1.0);
        }
    }
    let input_energy: f64 = impulse_before
        .rgba
        .iter()
        .map(|pixel| pixel[0] + pixel[1] + pixel[2])
        .sum();
    assert!(total_halo > 0.0, "bright impulse must create halo energy");
    assert!(
        total_halo <= bloom.intensity * input_energy * 1.000_001,
        "total halo energy must stay bounded by bright-pass input energy: halo={total_halo}, input={input_energy}"
    );
    let center = impulse.rgba[16 * 33 + 16][0];
    let neighbor = impulse.rgba[16 * 33 + 18][0];
    assert!(
        center > neighbor && neighbor > 0.0,
        "bloom must spread from impulse"
    );

    // Below-threshold and zero-intensity bloom leave the buffer bit-identical.
    let mut below = impulse_before.clone();
    apply_bloom_hdr(
        &mut below,
        &NormalizedBloom {
            threshold: 10.0,
            soft_knee: 0.0,
            intensity: 1.0,
            octaves: 3,
        },
    )?;
    assert_eq!(
        below, impulse_before,
        "below-threshold bloom must be a no-op"
    );
    let mut zero_intensity = impulse_before.clone();
    apply_bloom_hdr(
        &mut zero_intensity,
        &NormalizedBloom {
            threshold: 0.0,
            soft_knee: 0.0,
            intensity: 0.0,
            octaves: 3,
        },
    )?;
    assert_eq!(
        zero_intensity, impulse_before,
        "zero-intensity bloom is a no-op"
    );

    let mut impulse_text = String::new();
    for pixel in &impulse.rgba {
        for channel in pixel {
            push_f64(&mut impulse_text, *channel);
        }
    }
    check_digest(
        "bloom_impulse",
        sha256_hex(impulse_text.as_bytes()),
        "217c2951b81b5fdeb584fa10cf669aa4fe884c276432cd5822298b5e262874ea",
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// 12. VIDEO offset and fps-mismatch handling
// ---------------------------------------------------------------------------

#[test]
fn video_offset_and_fps_mismatch_frame_mapping() -> TestResult {
    let mut assets = CompileAssets::new(Path::new(".").to_path_buf());
    let speed_30_24 = Rational { num: 30, den: 24 };
    let range = [10_u64, 20];
    let samples = [
        (10.0_f64, 7_u64),
        (10.5, 7),
        (11.0, 8),
        (11.5, 8),
        (12.0, 9),
        (13.0, 10),
        (14.0, 12),
        (15.0, 13),
    ];
    let mut mapping_text = String::new();
    for (time, expected) in samples {
        let mapped = video_source_frame(
            &mut assets,
            "clip",
            "clip.mp4",
            7,
            speed_30_24,
            false,
            time,
            range,
        )?;
        assert_eq!(mapped, expected, "video frame mapping at time {time}");
        mapping_text.push_str(&format!("{time}->{mapped};"));
    }

    let speed_24_30 = Rational { num: 24, den: 30 };
    let range_b = [100_u64, 110];
    let samples_b = [
        (100.0_f64, 2_u64),
        (101.0, 2),
        (102.0, 3),
        (103.0, 4),
        (104.0, 5),
        (104.5, 5),
    ];
    for (time, expected) in samples_b {
        let mapped = video_source_frame(
            &mut assets,
            "clip_b",
            "clip_b.mp4",
            2,
            speed_24_30,
            false,
            time,
            range_b,
        )?;
        assert_eq!(mapped, expected, "24/30 video frame mapping at time {time}");
    }
    check_digest(
        "video_mapping",
        sha256_hex(mapping_text.as_bytes()),
        "09771951fd2e315b00cc05e111496eac271ec6c9f5dae0e796874ce8b62a4834",
    );

    let error = video_source_frame(
        &mut assets,
        "clip",
        "clip.mp4",
        0,
        speed_30_24,
        false,
        -1.0,
        [0, 5],
    );
    match error {
        Ok(value) => return Err(format!("negative source frame must fail, got {value}").into()),
        Err(error) => {
            let message = error.to_string();
            assert!(
                message.contains("negative source frame") && message.contains("clip.mp4"),
                "negative frame error must be explicit: {message}"
            );
        }
    }

    let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 20
  background: \"#000000\"
elements:
  - id: clip
    range: [5, 15]
    pos: [0, 0]
    dim: [32, 32]
    fill: \"#ffffff\"
    shape:
      type: video
      path: clip.mp4
      start_frame: 7
      speed: \"30/24\"
      loop_clip: false
";
    let scene = compile_scene(yaml)?;
    let elements = expand(&scene)?;
    let clip = elements.first().ok_or("missing expanded video element")?;
    match &clip.shape {
        rastr_compiler::ShapeSpec::Video {
            path,
            start_frame,
            speed,
            loop_clip,
        } => {
            assert_eq!(path, "clip.mp4");
            assert_eq!(*start_frame, 7);
            assert_eq!(*speed, Rational { num: 30, den: 24 });
            assert!(!loop_clip);
        }
        other => return Err(format!("expected video shape, got {other:?}").into()),
    }
    assert_eq!(clip.range, [5, 15]);
    let local_range = clip.local_range;
    for (scene_time, expected) in [(5.0_f64, 7_u64), (6.0, 8), (9.0, 12), (14.0, 18)] {
        let mapped = video_source_frame(
            &mut assets,
            &clip.id,
            "clip.mp4",
            7,
            Rational { num: 30, den: 24 },
            false,
            scene_time,
            local_range,
        )?;
        assert_eq!(mapped, expected, "expanded video mapping at {scene_time}");
    }

    let bad_zero = yaml.replace("speed: \"30/24\"", "speed: \"0/24\"");
    assert!(
        compile_scene(&bad_zero).is_err(),
        "zero speed numerator must fail"
    );
    let bad_den = yaml.replace("speed: \"30/24\"", "speed: \"30/0\"");
    assert!(
        compile_scene(&bad_den).is_err(),
        "zero speed denominator must fail"
    );
    let bad_format = yaml.replace("speed: \"30/24\"", "speed: \"30\"");
    assert!(
        compile_scene(&bad_format).is_err(),
        "non-rational speed must fail"
    );
    Ok(())
}
