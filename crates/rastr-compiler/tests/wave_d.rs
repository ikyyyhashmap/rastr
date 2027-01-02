//! Wave D compiler tests: YAML schema, validation, `--plan` lines, emit_v2
//! post ops, binary/text round-trips, and per-element VFX effects.

use rastr_backend::execute_frame_v2;
use rastr_compiler::emit_v2::V2SceneCompiler;
use rastr_compiler::{compile_scene, compile_scene_with_base_dir, plan_summary};
use rastr_ir::v2::{OpV2, PostOpV2};
use std::path::PathBuf;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn base_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

fn scene_with_post_effects(post_effects: &str) -> String {
    format!(
        "canvas:\n  width: 64\n  height: 48\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\npost_effects:\n{post_effects}elements:\n  - id: box\n    range: [0, 1]\n    pos: [8, 8]\n    dim: [32, 24]\n    fill: \"#ff8000\"\n"
    )
}

#[test]
fn wave_d_post_effects_emit_plan_roundtrip_and_render() -> TestResult {
    let yaml = scene_with_post_effects(
        "  - type: zoom_blur\n    center: [0.5, 0.5]\n    strength: 0.4\n    samples: 16\n  - type: swirl\n    center: [0.5, 0.5]\n    radius: 24.0\n    strength: 0.75\n    angle_deg: 90\n  - type: circular_ripple\n    center: [0.5, 0.5]\n    frequency: 2.5\n    amplitude: 3.0\n    phase: 30.0\n    radius: 20.0\n    falloff: 0.25\n  - type: edge_glow\n    color: \"#ff8020\"\n    threshold: 0.05\n    intensity: 1.5\n    radius: 2.0\n  - type: replace_color\n    target_color: \"#ff8000\"\n    new_color: \"#20c0ff\"\n    tolerance: 0.15\n    softness: 0.1\n  - type: pixelate\n    block_size: 4\n  - type: spectral_map\n    phase: 0.2\n    spread: 1.5\n    mix: 0.6\n  - type: radial_rays\n    center: [0.5, 0.5]\n    intensity: 1.2\n    decay: 0.85\n    samples: 16\n    threshold: 0.3\n",
    );
    let scene = compile_scene_with_base_dir(&yaml, &base_dir())?;
    let plan = plan_summary(&scene);
    for needle in [
        "post_effect zoom_blur display center [0.5, 0.5] strength 0.4 samples 16",
        "post_effect swirl display center [0.5, 0.5] radius 24 strength 0.75 angle_deg 90",
        "post_effect circular_ripple display center [0.5, 0.5] frequency 2.5 amplitude 3 phase 30 radius 20 falloff 0.25",
        "post_effect edge_glow display color #ff8020 threshold 0.05 intensity 1.5 radius 2",
        "post_effect replace_color display target #ff8000 new #20c0ff tolerance 0.15 softness 0.1",
        "post_effect pixelate display block_size 4",
        "post_effect spectral_map display phase 0.2 spread 1.5 mix 0.6",
        "post_effect radial_rays display center [0.5, 0.5] intensity 1.2 decay 0.85 samples 16 threshold 0.3",
    ] {
        assert!(
            plan.contains(needle),
            "missing plan line `{needle}`:\n{plan}"
        );
    }
    let mut compiler = V2SceneCompiler::new(&scene)?;
    let program = compiler.compile_frame(0)?;
    let posts: Vec<&PostOpV2> = program
        .ops
        .iter()
        .filter_map(|op| match op {
            OpV2::PostOp(post) => Some(post),
            _ => None,
        })
        .collect();
    assert_eq!(posts.len(), 8, "all eight post ops must be emitted");
    assert_eq!(
        *posts[0],
        PostOpV2::ZoomBlur {
            center: [0.5, 0.5],
            strength: 0.4,
            samples: 16,
        }
    );
    assert_eq!(
        *posts[7],
        PostOpV2::RadialRays {
            center: [0.5, 0.5],
            intensity: 1.2,
            decay: 0.85,
            samples: 16,
            threshold: 0.3,
        }
    );
    // Binary and text round-trips preserve every op bit-exactly.
    let bytes = rastr_ir::v2::encode_rbc_v2(&program)?;
    let decoded = rastr_ir::v2::decode_rbc_v2(&bytes)?;
    assert_eq!(decoded, program);
    let text = rastr_ir::v2::disasm_v2(&program);
    for needle in [
        "postop zoom_blur 0.5 0.5 0.4 16",
        "postop swirl 0.5 0.5 24.0 0.75 90.0",
        "postop circular_ripple 0.5 0.5 2.5 3.0 30.0 20.0 0.25",
        "postop edge_glow #ff8020 0.05 1.5 2.0",
        "postop replace_color #ff8000 #20c0ff 0.15 0.1",
        "postop pixelate 4",
        "postop spectral_map 0.2 1.5 0.6",
        "postop radial_rays 0.5 0.5 1.2 0.85 16 0.3",
    ] {
        assert!(text.contains(needle), "missing disasm `{needle}`:\n{text}");
    }
    let reassembled = rastr_ir::v2::asm_v2(&text)?;
    assert_eq!(reassembled, program);
    // The CPU golden executor renders the full stack deterministically.
    let frame = execute_frame_v2(&program, compiler.pool())?;
    let frame_again = execute_frame_v2(&program, compiler.pool())?;
    assert_eq!(frame, frame_again);
    assert!(
        frame
            .chunks_exact(4)
            .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
    );
    Ok(())
}

#[test]
fn wave_d_yaml_validation_rejects_bad_values_loudly() -> TestResult {
    let base = scene_with_post_effects(
        "  - type: zoom_blur\n    center: [0.5, 0.5]\n    strength: 0.4\n    samples: 16\n",
    );
    assert!(
        compile_scene(&base.replace("    strength: 0.4", "    strength: 0.4\n    bogus: 1"))
            .is_err()
    );
    for replacement in [
        ("strength: 0.4", "strength: -0.1"),
        ("strength: 0.4", "strength: 5.0"),
        ("samples: 16", "samples: 1"),
        ("samples: 16", "samples: 65"),
        ("center: [0.5, 0.5]", "center: [1.5, 0.5]"),
        ("strength: 0.4", "strength: .nan"),
    ] {
        let yaml = base.replace(replacement.0, replacement.1);
        assert_ne!(yaml, base, "replacement must change YAML");
        assert!(compile_scene(&yaml).is_err(), "must reject {replacement:?}");
    }
    let pixelate = scene_with_post_effects("  - type: pixelate\n    block_size: 4\n");
    assert!(compile_scene(&pixelate.replace("block_size: 4", "block_size: 0")).is_err());
    assert!(compile_scene(&pixelate.replace("block_size: 4", "block_size: -2")).is_err());
    assert!(
        compile_scene(&pixelate.replace("block_size: 4", "block_size: 4\n    extra: true"))
            .is_err()
    );
    let swirl = scene_with_post_effects(
        "  - type: swirl\n    center: [0.5, 0.5]\n    radius: -4\n    strength: 1.0\n    angle_deg: 90\n",
    );
    assert!(
        compile_scene(&swirl).is_err(),
        "negative swirl radius must fail"
    );
    let ripple = scene_with_post_effects(
        "  - type: circular_ripple\n    frequency: -1\n    amplitude: 2\n    radius: 10\n",
    );
    assert!(
        compile_scene(&ripple).is_err(),
        "negative ripple frequency must fail"
    );
    let rays = scene_with_post_effects(
        "  - type: radial_rays\n    intensity: 1\n    decay: 0.9\n    samples: 128\n    threshold: 0.2\n",
    );
    assert!(
        compile_scene(&rays).is_err(),
        "out-of-range samples must fail"
    );
    assert!(compile_scene(&base.replace("zoom_blur", "zoom_unknown")).is_err());
    // Zero-identity aliases still parse and mark the chain a no-op.
    for yaml in [
        "  - type: zoom_blur\n    strength: 0\n  - type: pixelate\n    block_size: 1\n",
        "  - type: spectral_map\n    mix: 0\n  - type: radial_rays\n    intensity: 0\n",
    ] {
        let scene = compile_scene(&scene_with_post_effects(yaml))?;
        assert!(rastr_compiler::effects::effects_are_noop(
            &scene.post_effects
        ));
    }
    Ok(())
}

#[test]
fn wave_d_compact_aliases_and_per_element_effects_render() -> TestResult {
    let yaml = "canvas:\n  width: 64\n  height: 48\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\npost_effects:\n  - zoomblur: {center: [0.5, 0.5], strength: 0.2, samples: 8}\n  - pixelate: {block_size: 3}\nelements:\n  - id: box\n    range: [0, 1]\n    pos: [8, 8]\n    dim: [32, 24]\n    fill: \"#ff8000\"\n    effects:\n      - type: swirl\n        center: [0.5, 0.5]\n        radius: 12.0\n        strength: 0.5\n        angle_deg: 120\n      - type: edge_glow\n        color: \"#ffffff\"\n        threshold: 0.1\n        intensity: 1.0\n        radius: 1.5\n      - type: replace_color\n        target_color: \"#ff8000\"\n        new_color: \"#00ff80\"\n        tolerance: 0.1\n        softness: 0.1\n";
    let scene = compile_scene(yaml)?;
    assert_eq!(scene.post_effects.len(), 2);
    assert_eq!(scene.elements[0].effects.len(), 3);
    let mut compiler = V2SceneCompiler::new(&scene)?;
    let program = compiler.compile_frame(0)?;
    let frame = execute_frame_v2(&program, compiler.pool())?;
    // The per-element replace_color changes the orange box into green.
    let greenish = frame
        .chunks_exact(4)
        .filter(|px| px[1] > px[0] + 40)
        .count();
    assert!(
        greenish > 50,
        "expected green-replaced pixels, got {greenish}"
    );
    Ok(())
}
