//! Heavy verification test: renders selected frames of the converted Keyflow
//! project to PPM for side-by-side comparison against the reference video.
//! Run with:
//! `KEYFLOW_OUT=/tmp/out cargo test --release --test keyflow_render -- --ignored`

use rastr_backend::execute_frame;
use rastr_compiler::{compile_scene_at_times, compile_scene_frames, compile_scene_with_base_dir};
use rastr_ir::Rational;
use rastr_ir::decode_rbc;
use rastr_ir::encode_rbc;
use std::fs;
use std::path::PathBuf;

#[test]
#[ignore = "heavy: renders full 1080x1080 converted Keyflow frames"]
fn render_keyflow_keyframes() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let scene_dir = match std::env::var("KEYFLOW_SCENE_DIR") {
        Ok(dir) => PathBuf::from(dir),
        Err(_) => root.join("projects/ni_cr_siapa_jir_lupa"),
    };
    let yaml = fs::read_to_string(scene_dir.join("scene.yaml"))?;
    let scene = compile_scene_with_base_dir(&yaml, &scene_dir)?;
    let frames = match std::env::var("KEYFLOW_FRAMES") {
        Ok(raw) => raw
            .split(',')
            .filter(|part| !part.trim().is_empty())
            .map(|part| part.trim().parse::<u64>())
            .collect::<Result<Vec<_>, _>>()?,
        Err(_) => vec![1260_u64, 1980, 3078, 3200],
    };
    let exact_times: Option<Vec<f64>> = match std::env::var("KEYFLOW_SOURCE_TIMES") {
        Ok(raw) => Some(
            raw.split(',')
                .filter(|part| !part.trim().is_empty())
                .map(|part| part.trim().parse::<f64>())
                .collect::<Result<Vec<_>, _>>()?,
        ),
        Err(_) => None,
    };
    let labels: Vec<String> = match &exact_times {
        Some(times) => (0..times.len())
            .map(|index| format!("t{index:04}"))
            .collect(),
        None => frames.iter().map(|frame| format!("{frame:06}")).collect(),
    };
    let programs = match &exact_times {
        Some(times) => compile_scene_at_times(&scene, times, Rational { num: 90, den: 1 })?,
        None => compile_scene_frames(&scene, &frames)?,
    };
    let out_dir = std::env::var("KEYFLOW_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("target/keyflow_render"));
    fs::create_dir_all(&out_dir)?;
    for (label, program) in labels.iter().zip(programs.iter()) {
        let rbc = encode_rbc(program)?;
        let decoded = decode_rbc(&rbc)?;
        assert_eq!(&decoded, program);
        let rgb = execute_frame(program)?;
        let mut ppm = format!(
            "P6\n{} {}\n255\n",
            program.header.width, program.header.height
        )
        .into_bytes();
        ppm.extend_from_slice(&rgb);
        let path = out_dir.join(format!("scene_{label}.ppm"));
        fs::write(&path, ppm)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}
