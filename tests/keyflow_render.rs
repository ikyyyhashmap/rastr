//! Heavy verification test: renders selected frames of the converted Keyflow
//! project to PPM for side-by-side comparison against the reference video.
//! Run with:
//! `KEYFLOW_OUT=/tmp/out cargo test --release --test keyflow_render -- --ignored`

use rastr_backend::execute_frame;
use rastr_compiler::{compile_scene_frames, compile_scene_with_base_dir};
use rastr_ir::decode_rbc;
use rastr_ir::encode_rbc;
use std::fs;
use std::path::PathBuf;

#[test]
#[ignore = "heavy: renders full 1080x1080 converted Keyflow frames"]
fn render_keyflow_keyframes() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let scene_dir = root.join("projects/ni_cr_siapa_jir_lupa");
    let yaml = fs::read_to_string(scene_dir.join("scene.yaml"))?;
    let scene = compile_scene_with_base_dir(&yaml, &scene_dir)?;
    let frames = [1260_u64, 1980, 3200];
    let programs = compile_scene_frames(&scene, &frames)?;
    let out_dir = std::env::var("KEYFLOW_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("target/keyflow_render"));
    fs::create_dir_all(&out_dir)?;
    for (frame, program) in frames.iter().zip(programs.iter()) {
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
        let path = out_dir.join(format!("scene_{frame:06}.ppm"));
        fs::write(&path, ppm)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}
