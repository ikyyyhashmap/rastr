//! Deterministic integration tests for glTF 2.0 textured PBR loading, HDR
//! environment IBL wiring, scalar expression channels, and audio DSP YAML
//! validation.

use rastr_compiler::compile_scene_with_base_dir;
use rastr_compiler::emit_v2::V2SceneCompiler;
use rastr_compiler::gltf::parse_gltf;
use rastr_ir::v2::{OpV2, ResourcePoolV2};
use std::path::{Path, PathBuf};

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("examples")
}

fn read_fixture(relative: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    Ok(std::fs::read(examples_dir().join(relative))?)
}

fn compile_v2_scene(
    yaml: &str,
    base_dir: &Path,
    frames: u64,
) -> Result<(Vec<rastr_ir::v2::ProgramV2>, ResourcePoolV2), Box<dyn std::error::Error>> {
    let scene = compile_scene_with_base_dir(yaml, base_dir)?;
    let mut compiler = V2SceneCompiler::new(&scene)?;
    let mut programs = Vec::new();
    for frame in 0..frames {
        programs.push(compiler.compile_frame(frame)?);
    }
    Ok((programs, compiler.into_pool()))
}

#[test]
fn gltf_and_glb_load_geometry_uvs_normals_and_pbr_textures()
-> Result<(), Box<dyn std::error::Error>> {
    let assets = examples_dir().join("assets");
    let gltf_bytes = read_fixture("assets/pbr_gltf_sphere.gltf")?;
    let sphere = parse_gltf(&gltf_bytes, &assets)?;
    assert!(!sphere.mesh.triangles.is_empty());
    assert!(sphere.mesh.has_texcoords);
    for triangle in &sphere.mesh.triangles {
        for corner in 0..3 {
            assert!(triangle.positions[corner].iter().all(|v| v.is_finite()));
            let n = triangle.normals[corner];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-9);
            assert!(triangle.texcoords[corner][0].is_finite());
        }
    }
    assert!((sphere.material.roughness_factor - 0.05).abs() < 1e-12);
    assert!((sphere.material.metallic_factor - 1.0).abs() < 1e-12);
    assert_eq!(
        sphere
            .material
            .base_color_texture
            .as_ref()
            .map(|image| (image.width, image.height)),
        Some((64, 64))
    );
    assert!(sphere.material.metallic_roughness_texture.is_some());
    assert!(sphere.material.normal_texture.is_some());

    let glb_bytes = read_fixture("assets/pbr_gltf_cube.glb")?;
    let cube = parse_gltf(&glb_bytes, &assets)?;
    assert_eq!(cube.mesh.triangles.len(), 12);
    assert!(cube.mesh.has_texcoords);
    assert!((cube.material.normal_scale - 0.8).abs() < 1e-12);
    assert!(cube.material.base_color_texture.is_some());
    assert!(cube.material.metallic_roughness_texture.is_some());
    assert!(cube.material.normal_texture.is_some());
    Ok(())
}

#[test]
fn gltf_loader_rejects_malformed_and_unsupported_input() {
    let assets = examples_dir().join("assets");
    assert!(parse_gltf(b"not json", &assets).is_err());
    assert!(parse_gltf(b"glTF\x02\x00\x00\x00", &assets).is_err());
    let bad_version =
        r#"{"asset":{"version":"1.0"},"buffers":[],"bufferViews":[],"accessors":[],"meshes":[]}"#;
    assert!(parse_gltf(bad_version.as_bytes(), &assets).is_err());
    let sparse = r#"{
      "asset":{"version":"2.0"},
      "buffers":[{"uri":"data:application/octet-stream;base64,AAAAAA==","byteLength":4}],
      "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":4}],
      "accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"VEC3","sparse":{"count":1,"indices":{"bufferView":0,"componentType":5123},"values":{"bufferView":0}}}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]
    }"#;
    assert!(parse_gltf(sparse.as_bytes(), &assets).is_err());
}

#[test]
fn showcase_scene_compiles_textured_pbr_with_hdr_ibl() -> Result<(), Box<dyn std::error::Error>> {
    let examples = examples_dir();
    let yaml = std::fs::read_to_string(examples.join("textured_ibl_showcase.yaml"))?;
    let (programs, pool) = compile_v2_scene(&yaml, &examples, 1)?;
    assert_eq!(pool.environments.len(), 1);
    assert_eq!(pool.environments[0].width, 64);
    assert_eq!(pool.environments[0].height, 32);
    assert!(pool.textures.len() >= 3);
    assert_eq!(pool.meshes.len(), 3);
    let program = &programs[0];
    let mut lighting_environment = None;
    let mut textured_meshes = 0;
    for op in &program.ops {
        match op {
            OpV2::SetLighting(lighting) => {
                lighting_environment = lighting.environment.as_ref().map(|env| env.map);
            }
            OpV2::DrawMesh3D(draw)
                if draw.material.base_color_texture.is_some()
                    && draw.material.metallic_roughness_texture.is_some()
                    && draw.material.normal_map.is_some() =>
            {
                textured_meshes += 1;
            }
            _ => {}
        }
    }
    assert_eq!(lighting_environment, Some(0));
    assert_eq!(textured_meshes, 2, "sphere.gltf and cube.glb are textured");
    let cpu_a = rastr_backend::execute_frame_v2(program, &pool)?;
    let cpu_b = rastr_backend::execute_frame_v2(program, &pool)?;
    assert_eq!(cpu_a, cpu_b, "showcase frame must be deterministic");
    assert!(
        cpu_a
            .chunks_exact(4)
            .filter(|pixel| pixel[0] > 30 || pixel[1] > 30 || pixel[2] > 30)
            .count()
            > 20_000
    );
    let scene = compile_scene_with_base_dir(&yaml, &examples)?;
    assert_eq!(
        scene.environment.as_ref().map(|env| env.path.as_str()),
        Some("assets/studio_ibl.hdr")
    );
    Ok(())
}

#[test]
fn environment_can_be_declared_as_light_and_conflicts_fail_loudly()
-> Result<(), Box<dyn std::error::Error>> {
    let examples = examples_dir();
    let base = std::fs::read_to_string(examples.join("textured_ibl_showcase.yaml"))?.replace(
        "  environment:\n    path: assets/studio_ibl.hdr\n    intensity: 1.15\n",
        "",
    );
    let with_light = format!(
        "{base}  - type: environment\n    path: assets/studio_ibl.hdr\n    intensity: 1.15\n"
    );
    // Insert the environment light under `lights:` (append is not valid YAML at
    // root, so construct explicitly from the base showcase header).
    let yaml = std::fs::read_to_string(examples.join("textured_ibl_showcase.yaml"))?;
    let without_camera_env = yaml.replace(
        "  environment:\n    path: assets/studio_ibl.hdr\n    intensity: 1.15\n",
        "",
    );
    let light_scene = without_camera_env.replace(
        "lights:\n",
        "lights:\n  - type: environment\n    path: assets/studio_ibl.hdr\n    intensity: 1.15\n",
    );
    let (programs, pool) = compile_v2_scene(&light_scene, &examples, 1)?;
    assert_eq!(pool.environments.len(), 1);
    assert!(programs[0].ops.iter().any(|op| matches!(
        op,
        OpV2::SetLighting(lighting) if lighting.environment.is_some()
    )));
    let _ = with_light;
    // Both camera3d.environment and a lights environment conflict explicitly.
    let conflicting = light_scene.replace(
        "  tone_map: aces_filmic\n",
        "  tone_map: aces_filmic\n  environment: assets/studio_ibl.hdr\n",
    );
    let error = compile_scene_with_base_dir(&conflicting, &examples)
        .err()
        .ok_or("conflicting environment declarations must fail")?
        .to_string();
    assert!(
        error.contains("environment specified more than once"),
        "{error}"
    );
    // Missing HDR asset fails loudly.
    let missing = light_scene.replace("assets/studio_ibl.hdr", "assets/missing.hdr");
    let scene = compile_scene_with_base_dir(&missing, &examples)?;
    let mut compiler = V2SceneCompiler::new(&scene)?;
    let error = compiler
        .compile_frame(0)
        .err()
        .ok_or("missing HDR must fail")?
        .to_string();
    assert!(error.contains("missing.hdr"), "{error}");
    Ok(())
}

#[test]
fn scalar_expression_channels_evaluate_deterministically_and_fail_loudly()
-> Result<(), Box<dyn std::error::Error>> {
    let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 24/1
  frames: 25
  background: \"#000000\"
elements:
  - id: box
    range: [0, 25]
    pos: [0, 0]
    dim: [64, 64]
    shape:
      type: model3d
      path: assets/plane.obj
      material:
        base_color: \"#ffffff\"
        metallic: 0.0
        roughness: 0.5
    transform3d:
      pos: [0, 0, 0]
      rot_y:
        expr: \"sin(t * 6.283185307179586) * 30 + frame * 2\"
lights:
  - type: ambient
    color: \"#ffffff\"
    intensity: 1.0
";
    let examples = examples_dir();
    let (a, pool_a) = compile_v2_scene(yaml, &examples, 13)?;
    let (b, pool_b) = compile_v2_scene(yaml, &examples, 13)?;
    assert_eq!(pool_a, pool_b);
    assert_eq!(a, b, "expression compilation must be deterministic");
    let transform = |program: &rastr_ir::v2::ProgramV2| -> Result<[[f64; 4]; 4], String> {
        program
            .ops
            .iter()
            .find_map(|op| match op {
                OpV2::DrawMesh3D(draw) => Some(draw.transform),
                _ => None,
            })
            .ok_or_else(|| "missing draw_mesh3d".to_string())
    };
    let m0 = transform(&a[0])?;
    let m12 = transform(&a[12])?;
    assert!((m0[0][2] - 0.0).abs() < 1e-9, "frame 0 rot_y=0: {m0:?}");
    // frame 12: t = 0.5s -> sin(pi) ~ 0 + 24 degrees.
    assert!(
        (m12[0][2] - 24.0_f64.to_radians().sin()).abs() < 1e-9,
        "{m12:?}"
    );

    // Strict syntax errors.
    let bad_syntax = yaml.replace(
        "expr: \"sin(t * 6.283185307179586) * 30 + frame * 2\"",
        "expr: \"sin(t *\"",
    );
    assert!(compile_scene_with_base_dir(&bad_syntax, &examples).is_err());
    let unknown_var = yaml.replace(
        "expr: \"sin(t * 6.283185307179586) * 30 + frame * 2\"",
        "expr: \"bogus + 1\"",
    );
    assert!(compile_scene_with_base_dir(&unknown_var, &examples).is_err());
    // Runtime division by zero fails loudly at frame 0.
    let div_zero = yaml.replace(
        "expr: \"sin(t * 6.283185307179586) * 30 + frame * 2\"",
        "expr: \"1 / frame\"",
    );
    let scene = compile_scene_with_base_dir(&div_zero, &examples)?;
    let mut compiler = V2SceneCompiler::new(&scene)?;
    let error = compiler
        .compile_frame(0)
        .err()
        .ok_or("division by zero must fail")?
        .to_string();
    assert!(error.contains("division by zero"), "{error}");
    Ok(())
}

#[test]
fn yaml_audio_effects_wire_dsp_and_validate_ranges() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 8
  background: \"#000000\"
elements:
  - id: box
    range: [0, 8]
    pos: [0, 0]
    dim: [64, 64]
    fill: \"#ffffff\"
audio:
  - range: [0, 8]
    source: { type: sine, freq_hz: 220 }
    gain: 0.2
    effects:
      - type: eq
        kind: peaking
        freq_hz: 440
        gain_db: 4.0
        q: 1.0
      - type: compressor
        threshold_db: -18
        ratio: 4
        attack_ms: 5
        release_ms: 80
        knee_db: 6
        makeup_db: 1
      - type: limiter
        threshold_db: -3
        release_ms: 50
      - type: reverb
        room_size: 0.5
        damping: 0.4
        wet_mix: 0.2
";
    let scene = compile_scene_with_base_dir(yaml, Path::new("."))?;
    assert_eq!(scene.audio.len(), 1);
    assert_eq!(scene.audio[0].fx.len(), 4);
    // Invalid range fails during YAML parsing/validation.
    let bad_range = yaml.replace("ratio: 4", "ratio: 0.5");
    assert!(compile_scene_with_base_dir(&bad_range, Path::new(".")).is_err());
    // Unknown field fails loudly.
    let unknown = yaml.replace("ratio: 4", "ratio: 4\n        bogus: 1");
    assert!(compile_scene_with_base_dir(&unknown, Path::new(".")).is_err());
    Ok(())
}
