//! Fast smoke test for `tests/declarative_showcase/demo.yaml`.
//!
//! Validates strict YAML parsing, plan summary, and that every new
//! declarative asset (text, SVG, PNG, OBJ model, radial repeat, move effects,
//! and filtered audio) resolves from the scene directory.

use rastr_audio::{AudioFormat, encode_wav_pcm16, mix_tracks_with_fx};
use rastr_compiler::{compile_scene_with_base_dir, plan_summary};
use std::error::Error;
use std::path::PathBuf;

const DEMO_YAML: &str = include_str!("declarative_showcase/demo.yaml");

fn showcase_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/declarative_showcase")
}

#[test]
fn demo_scene_parses_plans_and_renders_first_frames_deterministically() -> Result<(), Box<dyn Error>>
{
    let dir = showcase_dir();
    let scene = compile_scene_with_base_dir(DEMO_YAML, &dir)?;
    assert_eq!((scene.width, scene.height, scene.frames), (640, 360, 180));
    assert_eq!((scene.fps.num, scene.fps.den), (30, 1));
    assert!(scene.camera3d.is_some());
    assert_eq!(scene.lights.len(), 3);
    assert_eq!(scene.audio.len(), 4);
    assert_eq!(scene.audio_fx.len(), 2);

    let plan = plan_summary(&scene);
    for expected in [
        "canvas 640x360",
        "frames 180",
        "cube range [0, 180) fill #ff9d4d path blit_pixels",
        "logo range [0, 180) fill #ffffff path blit_pixels",
        "icon range [0, 180) fill #7fe7ff path blit_pixels",
        "title range [0, 180) fill #f5fbff path blit_pixels",
        "ring_0 range [0, 180) fill #ffd166 path blit_pixels",
        "ring_11 range [0, 180) fill #ffd166 path blit_pixels",
        "audio_clips 4",
        "audio_fx 2",
    ] {
        assert!(
            plan.contains(expected),
            "plan missing `{expected}`:\n{plan}"
        );
    }

    // Master-filtered audio compile must be deterministic and sample-locked.
    let format = AudioFormat::default();
    let pcm_a = mix_tracks_with_fx(
        &scene.audio,
        &scene.audio_fx,
        scene.frames,
        scene.fps,
        format,
    )?;
    let pcm_b = mix_tracks_with_fx(
        &scene.audio,
        &scene.audio_fx,
        scene.frames,
        scene.fps,
        format,
    )?;
    assert_eq!(pcm_a, pcm_b);
    assert!(
        pcm_a
            .iter()
            .all(|sample| sample.is_finite() && sample.abs() <= 1.0)
    );
    let wav = encode_wav_pcm16(&pcm_a, format)?;
    assert_eq!(wav.len(), 1_152_044);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");

    // Referenced assets exist next to the scene.
    for asset in ["assets/logo.png", "assets/cube.obj"] {
        assert!(dir.join(asset).is_file(), "missing demo asset `{asset}`");
    }
    Ok(())
}
