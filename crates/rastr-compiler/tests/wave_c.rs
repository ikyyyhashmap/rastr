//! Wave C compiler tests: instanced `model3d`, `text3d`, and `camera3d.hdr_bloom`.

use rastr_compiler::compile_scene_with_base_dir;
use rastr_compiler::emit_v2::V2SceneCompiler;
use rastr_ir::v2::{OpV2, PostOpV2};
use std::path::PathBuf;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

const BASE_HEADER: &str = r##"canvas:
  width: 64
  height: 36
  fps: 24/1
  frames: 1
  background: "#05070a"
camera3d:
  pos: [0.0, 1.0, 7.0]
  target: [0.0, 0.0, 0.0]
  fov_deg: 50.0
  tone_map: aces_filmic
lights:
  - type: directional
    dir: [0.5, 1.0, 0.4]
    color: "#ffffff"
    intensity: 2.0
    cast_shadow: true
    shadow_map_size: 128
  - type: ambient
    color: "#8090a0"
    intensity: 0.3
"##;

#[test]
fn model3d_instances_grid_and_list_lower_to_single_instanced_op() -> TestResult {
    let yaml = format!(
        r##"{BASE_HEADER}elements:
  - id: blocks
    range: [0, 1]
    shape:
      type: model3d
      path: "assets/cube.obj"
      material:
        base_color: "#b0c4de"
        metallic: 0.1
        roughness: 0.5
      instances:
        grid:
          count: [4, 3, 2]
          spacing: [1.2, 1.2, 1.2]
          origin: [-1.8, -1.2, -1.2]
          seed: 42
          jitter: 0.05
          tint: "#ddeeff"
  - id: listed
    range: [0, 1]
    shape:
      type: model3d
      path: "assets/cube.obj"
      material:
        base_color: "#ffc76b"
        metallic: 0.0
        roughness: 0.6
      instances:
        list:
          - pos: [1.0, 0.0, 0.0]
            scale: 0.5
            rot_y: 30.0
            tint: [1.5, 0.8, 0.4, 1.0]
          - pos: [-1.0, 0.2, 0.0]
            tint: "#804020"
"##
    );
    let scene = compile_scene_with_base_dir(&yaml, &examples_dir())?;
    let mut compiler = V2SceneCompiler::new(&scene)?;
    let program = compiler.compile_frame(0)?;
    let instanced: Vec<_> = program
        .ops
        .iter()
        .filter_map(|op| match op {
            OpV2::DrawMesh3DInstanced(draw) => Some(draw),
            _ => None,
        })
        .collect();
    assert_eq!(
        instanced.len(),
        2,
        "each instanced element lowers to one op"
    );
    assert_eq!(compiler.pool().instances.len(), 2);
    let first = compiler
        .pool()
        .instance_buffer(instanced[0].instances)
        .ok_or("first instance buffer missing")?;
    assert_eq!(first.instances.len(), 24);
    let second = compiler
        .pool()
        .instance_buffer(instanced[1].instances)
        .ok_or("second instance buffer missing")?;
    assert_eq!(second.instances.len(), 2);
    assert!(second.instances[0].tint[0] > 1.0);
    assert!(
        program
            .ops
            .iter()
            .all(|op| !matches!(op, OpV2::DrawMesh3D(_)))
    );
    Ok(())
}

#[test]
fn model3d_instances_reject_invalid_shapes_loudly() -> TestResult {
    let bad_instances = [
        "instances: {grid: {count: [0, 2, 1], spacing: [1.0, 1.0, 1.0]}}",
        "instances: {grid: {count: [2, -1, 1], spacing: [1.0, 1.0, 1.0]}}",
        "instances: {grid: {count: [2, 2, 1]}}",
        "instances: {list: []}",
        "instances: {list: [{scale: 1.0}]}",
        "instances: {list: [{pos: [0, 0, 0], scale: 0.0}]}",
        "instances: {list: [{pos: [0, 0, 0], tint: [1.0, -1.0, 0.0]}]}",
        "instances: {list: [{pos: [0, 0, 0]}], grid: {count: [1, 1, 1], spacing: [1, 1, 1]}}",
        "instances: {}",
        "instances: {grid: {count: [2, 2, 2], spacing: [1, 1, 1], bogus: 1}}",
    ];
    for snippet in bad_instances {
        let yaml = format!(
            r##"{BASE_HEADER}elements:
  - id: blocks
    range: [0, 1]
    shape:
      type: model3d
      path: "assets/cube.obj"
      material:
        base_color: "#ffffff"
        metallic: 0.0
        roughness: 0.5
      {snippet}
"##
        );
        let result = compile_scene_with_base_dir(&yaml, &examples_dir());
        assert!(
            result.is_err(),
            "invalid instances must be rejected: {snippet}"
        );
    }
    Ok(())
}

#[test]
fn text3d_lowers_to_generated_mesh_with_emissive_material() -> TestResult {
    let yaml = format!(
        r##"{BASE_HEADER}elements:
  - id: title
    range: [0, 1]
    transform3d:
      pos: [0.0, 1.5, 0.0]
      scale: [0.25, 0.25, 0.5]
    shape:
      type: text3d
      text: "WAVE"
      extrude: 2
      letter_spacing: 1
      material:
        base_color: "#f0f0ff"
        metallic: 0.0
        roughness: 0.4
        emissive: "#b070ff"
"##
    );
    let scene = compile_scene_with_base_dir(&yaml, &examples_dir())?;
    let mut compiler = V2SceneCompiler::new(&scene)?;
    let program = compiler.compile_frame(0)?;
    let mesh_draw = program
        .ops
        .iter()
        .find_map(|op| match op {
            OpV2::DrawMesh3D(draw) => Some(draw),
            _ => None,
        })
        .ok_or("text3d must lower to DrawMesh3D")?;
    let mesh = compiler
        .pool()
        .mesh(mesh_draw.mesh)
        .ok_or("text3d mesh missing from pool")?;
    assert!(!mesh.vertices.is_empty());
    assert_eq!(mesh.vertices.len(), mesh.normals.len());
    assert_eq!(mesh.indices.len() % 3, 0);
    assert!(mesh_draw.material.emissive[0] > 0.0);
    assert!(mesh_draw.material.emissive[2] > mesh_draw.material.emissive[0]);
    // The generated mesh must fit within the voxel bounds (local extents).
    let min_z = mesh
        .vertices
        .iter()
        .map(|v| v[2])
        .fold(f64::INFINITY, f64::min);
    let max_z = mesh
        .vertices
        .iter()
        .map(|v| v[2])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!((min_z + 1.0).abs() < 1.0e-9);
    assert!((max_z - 1.0).abs() < 1.0e-9);
    Ok(())
}

#[test]
fn text3d_and_hdr_bloom_reject_invalid_inputs_loudly() -> TestResult {
    let bad_text = [
        "text: \"\"\n      extrude: 1\n      material: {base_color: \"#ffffff\"}",
        "text: \"A\"\n      extrude: 0\n      material: {base_color: \"#ffffff\"}",
        "text: \"A\"\n      extrude: 99\n      material: {base_color: \"#ffffff\"}",
        "text: \"A\"\n      extrude: 1",
        "text: \"A\\nB\"\n      extrude: 1\n      material: {base_color: \"#ffffff\"}",
    ];
    for snippet in bad_text {
        let yaml = format!(
            r##"{BASE_HEADER}elements:
  - id: title
    range: [0, 1]
    shape:
      type: text3d
      {snippet}
"##
        );
        assert!(
            compile_scene_with_base_dir(&yaml, &examples_dir()).is_err(),
            "invalid text3d must be rejected: {snippet}"
        );
    }
    let yaml = BASE_HEADER.replace(
        "  tone_map: aces_filmic\n",
        "  tone_map: aces_filmic\n  hdr_bloom: {threshold: 0.8, intensity: 0.5, radius: 6.0}\n",
    ) + "elements: []\n";
    assert!(
        compile_scene_with_base_dir(&yaml, &examples_dir()).is_err(),
        "hdr_bloom threshold <= 1.0 must be rejected"
    );
    Ok(())
}

#[test]
fn camera_hdr_bloom_emits_post_op_and_defaults_off() -> TestResult {
    let yaml_off = format!("{BASE_HEADER}elements: []\n");
    let scene_off = compile_scene_with_base_dir(&yaml_off, &examples_dir())?;
    let mut compiler_off = V2SceneCompiler::new(&scene_off)?;
    let program_off = compiler_off.compile_frame(0)?;
    assert!(
        program_off
            .ops
            .iter()
            .all(|op| !matches!(op, OpV2::PostOp(PostOpV2::HdrBloom { .. })))
    );
    let yaml_on = BASE_HEADER.replace(
        "  tone_map: aces_filmic\n",
        "  tone_map: aces_filmic\n  hdr_bloom: {threshold: 1.5, intensity: 0.7, radius: 6.0}\n",
    ) + "elements: []\n";
    let scene_on = compile_scene_with_base_dir(&yaml_on, &examples_dir())?;
    let mut compiler_on = V2SceneCompiler::new(&scene_on)?;
    let program_on = compiler_on.compile_frame(0)?;
    let bloom = program_on
        .ops
        .iter()
        .find_map(|op| match op {
            OpV2::PostOp(PostOpV2::HdrBloom {
                threshold,
                intensity,
                radius,
            }) => Some((*threshold, *intensity, *radius)),
            _ => None,
        })
        .ok_or("hdr_bloom must emit a PostOpV2::HdrBloom op")?;
    assert!((bloom.0 - 1.5).abs() < 1.0e-12);
    assert!((bloom.1 - 0.7).abs() < 1.0e-12);
    assert!((bloom.2 - 6.0).abs() < 1.0e-12);
    // HdrBloom appears before ToneMap in the linear-HDR chain.
    let bloom_index = program_on
        .ops
        .iter()
        .position(|op| matches!(op, OpV2::PostOp(PostOpV2::HdrBloom { .. })))
        .ok_or("missing hdr_bloom")?;
    let tonemap_index = program_on
        .ops
        .iter()
        .position(|op| matches!(op, OpV2::PostOp(PostOpV2::ToneMap { .. })))
        .ok_or("missing tonemap")?;
    assert!(bloom_index < tonemap_index);
    Ok(())
}
