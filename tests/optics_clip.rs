//! Heavy verification test: renders a 4-second 1080x1080 @ 24fps clip from the
//! converted Keyflow scene at exact continuous times t=34.2s..38.2s, using the
//! physical camera pipeline (shutter, thin-lens DOF, bloom, tone mapping) and
//! encodes an H.264 MP4 with ffmpeg.
//!
//! Run with:
//! `OPTICS_CLIP_OUT=/tmp/kf_compare/ni_cr_optics_34s_38s.mp4 cargo test --release --test optics_clip -- --ignored --nocapture`

use rastr_backend::execute_frame;
use rastr_compiler::{compile_scene_at_times, compile_scene_with_base_dir};
use rastr_ir::Rational;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[test]
#[ignore = "heavy: renders a 4-second 1080x1080 24fps clip with physical camera optics"]
fn render_optics_clip_34s_38s() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let scene_dir = root.join("projects/ni_cr_siapa_jir_lupa");
    let yaml = fs::read_to_string(scene_dir.join("scene.yaml"))?;
    let scene = compile_scene_with_base_dir(&yaml, &scene_dir)?;
    let output_fps = Rational { num: 24, den: 1 };
    let start_seconds = 34.2_f64;
    let end_seconds = 38.2_f64;
    let frame_count = 96_usize;
    let source_fps = scene.fps.num as f64 / scene.fps.den as f64;
    let times: Vec<f64> = (0..frame_count)
        .map(|index| {
            let seconds =
                start_seconds + (end_seconds - start_seconds) * index as f64 / frame_count as f64;
            seconds * source_fps
        })
        .collect();
    let programs = compile_scene_at_times(&scene, &times, output_fps)?;
    let out_path = std::env::var("OPTICS_CLIP_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/kf_compare/ni_cr_optics_34s_38s.mp4"));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temp_dir = std::env::temp_dir().join(format!("rastr-optics-clip-{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir)?;
    for (index, program) in programs.iter().enumerate() {
        let rgb = execute_frame(program)?;
        let mut ppm = format!(
            "P6\n{} {}\n255\n",
            program.header.width, program.header.height
        )
        .into_bytes();
        ppm.extend_from_slice(&rgb);
        fs::write(temp_dir.join(format!("frame_{index:06}.ppm")), ppm)?;
    }
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-framerate",
            "24/1",
            "-pattern_type",
            "glob",
            "-i",
            &format!("{}/frame_*.ppm", temp_dir.display()),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            &out_path.to_string_lossy(),
        ])
        .status()?;
    if !status.success() {
        return Err(format!("ffmpeg failed with status {status}").into());
    }
    let _ = fs::remove_dir_all(&temp_dir);
    println!("wrote {}", out_path.display());
    Ok(())
}
