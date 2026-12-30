//! Real-world sample verification for `tests/real_world/launch_intro.yaml`.
//!
//! - Fast check: strict YAML parse/validation, plan summary, and exact WAV size
//!   from the sample-locked rational frame clock.
//! - Heavy check (ignored by default): full 150-frame scene compile twice,
//!   byte-identical `.rbc` frames/audio/`.rseq` container. Run with:
//!   `cargo test --release --test real_world_smoke -- --ignored`
//!
//! The full CLI pipeline (plan, emit-rseq, inspect, render/cache, stitch and
//! ffprobe verification) is documented in `tests/real_world/README.md`.

use rastr_audio::{AudioFormat, encode_wav_pcm16, mix_tracks, try_total_samples};
use rastr_compiler::{compile_scene, compile_scene_to_rbc, plan_summary};
use rastr_ir::{decode_rseq, encode_rseq};
use std::error::Error;

const LAUNCH_INTRO_YAML: &str = include_str!("real_world/launch_intro.yaml");
const EXPECTED_FRAMES: u64 = 150;
const EXPECTED_AUDIO_BYTES: usize = 960_044;

#[test]
fn launch_intro_parses_and_plan_matches_expectations() -> Result<(), Box<dyn Error>> {
    let scene = compile_scene(LAUNCH_INTRO_YAML)?;
    assert_eq!(scene.width, 512);
    assert_eq!(scene.height, 288);
    assert_eq!(scene.frames, EXPECTED_FRAMES);
    assert_eq!((scene.fps.num, scene.fps.den), (30, 1));
    assert_eq!(scene.post_effects.len(), 2);
    assert_eq!(scene.audio.len(), 18);
    assert_eq!(scene.compositions.len(), 1);

    let plan = plan_summary(&scene);
    assert_eq!(plan.lines().next(), Some("canvas 512x288"));
    for expected in [
        "fps 30/1",
        "frames 150",
        "background #060b16",
        "expanded 25",
        "sims 2",
        "post_effects 2",
        "audio_clips 18",
        "bg_top range [0, 150) fill #08101f path blit_rect",
        "panel_left range [0, 150) fill #102245 path blit_pixels",
        "glass_multiply range [0, 150) fill #3a5be0 path blit_pixels",
        "light_wash range [0, 150) fill #58d6ff path blit_pixels",
        "beacon_l__core range [12, 150) fill #7fe7ff path blit_pixels",
        "beacon_r__core range [0, 150) fill #ff5e9c path blit_pixels",
        "sparks range [0, 150) fill #ffd166 path blit_rect sim particle_emitter",
        "confetti range [0, 150) fill #7fe7ff path blit_rect sim particle_emitter",
    ] {
        assert!(
            plan.contains(expected),
            "plan missing `{expected}`:\n{plan}"
        );
    }
    Ok(())
}

#[test]
fn launch_intro_audio_wav_size_is_locked_to_frame_clock() -> Result<(), Box<dyn Error>> {
    let scene = compile_scene(LAUNCH_INTRO_YAML)?;
    let format = AudioFormat::default();
    let samples = try_total_samples(
        scene.frames,
        u64::from(scene.fps.num),
        u64::from(scene.fps.den),
        u64::from(format.sample_rate),
    )?;
    assert_eq!(samples, 240_000);
    let expected_bytes = 44 + usize::try_from(samples)? * usize::from(format.channels) * 2;
    assert_eq!(expected_bytes, EXPECTED_AUDIO_BYTES);

    let pcm = mix_tracks(&scene.audio, scene.frames, scene.fps, format)?;
    let wav = encode_wav_pcm16(&pcm, format)?;
    assert_eq!(wav.len(), EXPECTED_AUDIO_BYTES);
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    Ok(())
}

#[test]
#[ignore = "heavy: compiles all 150 frames of the real-world scene; run with `cargo test --release --test real_world_smoke -- --ignored`"]
fn launch_intro_compiles_to_deterministic_rseq() -> Result<(), Box<dyn Error>> {
    let scene = compile_scene(LAUNCH_INTRO_YAML)?;
    let format = AudioFormat::default();

    let frames_a = compile_scene_to_rbc(&scene)?;
    let frames_b = compile_scene_to_rbc(&scene)?;
    assert_eq!(frames_a.len(), usize::try_from(EXPECTED_FRAMES)?);
    assert_eq!(frames_a, frames_b);

    let pcm_a = mix_tracks(&scene.audio, scene.frames, scene.fps, format)?;
    let pcm_b = mix_tracks(&scene.audio, scene.frames, scene.fps, format)?;
    let wav_a = encode_wav_pcm16(&pcm_a, format)?;
    let wav_b = encode_wav_pcm16(&pcm_b, format)?;
    assert_eq!(wav_a.len(), EXPECTED_AUDIO_BYTES);
    assert_eq!(wav_a, wav_b);

    let rseq_a = encode_rseq(&frames_a, Some(&wav_a))?;
    let rseq_b = encode_rseq(&frames_b, Some(&wav_b))?;
    assert_eq!(rseq_a, rseq_b);

    let container = decode_rseq(&rseq_a)?;
    assert_eq!(container.width, 512);
    assert_eq!(container.height, 288);
    assert_eq!(container.fps_num, 30);
    assert_eq!(container.fps_den, 1);
    assert_eq!(container.frame_count, EXPECTED_FRAMES);
    assert_eq!(
        container.frame_chunks.len(),
        usize::try_from(EXPECTED_FRAMES)?
    );
    assert_eq!(container.chunks.len(), usize::try_from(EXPECTED_FRAMES)?);
    assert_eq!(
        container.audio_bytes().map(<[u8]>::len),
        Some(EXPECTED_AUDIO_BYTES)
    );
    Ok(())
}
