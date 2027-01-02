//! Wave C CLI integration tests: AOV export flags and `--plan` reporting for
//! instanced `model3d`, `text3d`, and opt-in `hdr_bloom`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn unique_dir(tag: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("rastr-wave-c-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    path
}

fn examples_cube() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/voxel_fpv_showcase/assets/cube.obj")
        .to_string_lossy()
        .into_owned()
}

fn scene_yaml(cube_path: &str) -> String {
    format!(
        r##"canvas:
  width: 64
  height: 36
  fps: 24/1
  frames: 1
  background: "#05070a"
camera3d:
  pos: [0.0, 1.0, 7.0]
  target: [0.0, 0.0, 0.0]
  fov_deg: 50.0
  near: 0.1
  far: 100.0
  exposure_ev: 0.8
  tone_map: aces_filmic
  hdr_bloom:
    threshold: 1.4
    intensity: 0.8
    radius: 4.0
lights:
  - type: directional
    dir: [0.5, 1.0, 0.4]
    color: "#fff2dc"
    intensity: 2.4
    cast_shadow: true
    shadow_map_size: 128
  - type: ambient
    color: "#8098c8"
    intensity: 0.24
elements:
  - id: blocks
    range: [0, 1]
    shape:
      type: model3d
      path: "{cube_path}"
      material:
        base_color: "#b0c4de"
        metallic: 0.1
        roughness: 0.5
      instances:
        grid:
          count: [4, 2, 2]
          spacing: [1.4, 1.4, 1.4]
          origin: [-2.1, -0.7, 0.0]
          seed: 7
          jitter: 0.05
          tint: "#ddeeff"
  - id: title
    range: [0, 1]
    transform3d:
      pos: [0.2, 0.9, 2.8]
      scale: [0.22, 0.22, 0.5]
    shape:
      type: text3d
      text: "AOV"
      extrude: 2
      letter_spacing: 1
      material:
        base_color: "#f0e6ff"
        metallic: 0.0
        roughness: 0.35
        emissive: "#c080ff"
"##
    )
}

#[test]
fn plan_reports_instanced_mesh_hdr_bloom_and_instances_pool() -> TestResult {
    let dir = unique_dir("plan");
    fs::create_dir_all(&dir)?;
    let scene = dir.join("scene.yaml");
    fs::write(&scene, scene_yaml(&examples_cube()))?;
    let output = Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args([
            "compile",
            scene.to_str().unwrap_or_default(),
            "--emit-v2",
            "--plan",
        ])
        .output()?;
    assert!(
        output.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout)?;
    for expected in [
        "frame0_instances 1",
        "pbr_mesh_instanced slot=0 instance_buffer=0 instances=16",
        "transform=world*T(pos)*Rx(rot_x)*Ry(rot_y)*Rz(rot_z)*S(scale)",
        "tint=per_instance_linear_rgba",
        "hdr_bloom threshold=1.4 intensity=0.8 radius=4.0",
        "bright_pass=max(r,g,b)>(threshold>1.0)",
        "pbr_mesh slot=1",
    ] {
        assert!(
            stdout.contains(expected),
            "plan must contain `{expected}`; got:\n{stdout}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn compile_v2_aov_export_writes_all_passes_and_rejects_bad_flags() -> TestResult {
    let dir = unique_dir("aov");
    fs::create_dir_all(&dir)?;
    let scene = dir.join("scene.yaml");
    fs::write(&scene, scene_yaml(&examples_cube()))?;
    let out_dir = dir.join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args([
            "compile",
            scene.to_str().unwrap_or_default(),
            "--emit-v2",
            "--render",
            "--out-dir",
            out_dir.to_str().unwrap_or_default(),
            "--aov",
            "depth,normal,albedo,emission,velocity",
        ])
        .output()?;
    assert!(
        output.status.success(),
        "aov render failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let beauty = out_dir.join("frame_000000.ppm");
    let beauty_bytes = fs::read(&beauty)?;
    assert_eq!(&beauty_bytes[..2], b"P6");
    for pass in ["depth", "normal", "albedo", "emission", "velocity"] {
        let path = out_dir.join("aov").join(pass).join("frame_000000.ppm");
        let bytes = fs::read(&path)?;
        assert_eq!(&bytes[..2], b"P6", "pass {pass} must be a PPM");
        let plane = bytes.splitn(4, |byte| *byte == b'\n').nth(3).unwrap_or(&[]);
        let has_nonzero = plane.iter().any(|byte| *byte != 0);
        assert!(has_nonzero, "pass {pass} must be non-trivial");
    }
    let emission = fs::read(out_dir.join("aov/emission/frame_000000.ppm"))?;
    let plane = emission
        .splitn(4, |byte| *byte == b'\n')
        .nth(3)
        .unwrap_or(&[]);
    let range = plane.iter().copied().max().unwrap_or(0) - plane.iter().copied().min().unwrap_or(0);
    assert!(range > 8, "emission AOV must show the emissive title");
    // Invalid pass name fails loudly.
    let bad = Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args([
            "compile",
            scene.to_str().unwrap_or_default(),
            "--emit-v2",
            "--render",
            "--out-dir",
            out_dir.to_str().unwrap_or_default(),
            "--aov",
            "depth,bogus",
        ])
        .output()?;
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("unknown `--aov` pass `bogus`"));
    // --aov without --render fails loudly.
    let no_render = Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args([
            "compile",
            scene.to_str().unwrap_or_default(),
            "--emit-v2",
            "--out-dir",
            out_dir.to_str().unwrap_or_default(),
            "--aov",
            "depth",
        ])
        .output()?;
    assert!(!no_render.status.success());
    assert!(String::from_utf8_lossy(&no_render.stderr).contains("`--aov` requires `--render`"));
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
