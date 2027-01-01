//! Deterministic before/after visual-proof test for the Phase 2 color
//! pipeline: linear primary grade + `.cube` 3D LUT + RGB/Luma curves + ACES.

use rastr_backend::{compute_scopes_rgba, execute_frame_v2};
use rastr_compiler::emit_v2::compile_frame_to_v2;
use rastr_compiler::{ToneMap, compile_scene_with_base_dir};
use std::fs;
use std::path::PathBuf;

#[test]
fn color_pipeline_example_renders_before_after_strip_with_objective_scopes()
-> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let examples = root.join("examples");
    let yaml = fs::read_to_string(examples.join("color_pipeline.yaml"))?;
    let graded_scene = compile_scene_with_base_dir(&yaml, &examples)?;

    let (graded_program, graded_pool) = compile_frame_to_v2(&graded_scene, 0)?;
    assert_eq!(
        graded_pool.luts.len(),
        1,
        "example must intern one .cube LUT"
    );
    assert_eq!(
        graded_pool.curves.len(),
        1,
        "example must intern one baked 1D curve LUT"
    );
    let graded = execute_frame_v2(&graded_program, &graded_pool)?;

    let mut raw_scene = graded_scene.clone();
    raw_scene.post_effects.clear();
    if let Some(camera) = raw_scene.camera3d.as_mut() {
        camera.tone_map = ToneMap::None;
    }
    let (raw_program, raw_pool) = compile_frame_to_v2(&raw_scene, 0)?;
    let raw = execute_frame_v2(&raw_program, &raw_pool)?;

    assert_ne!(raw, graded, "graded frame must differ from raw frame");
    let raw_scopes = compute_scopes_rgba(&raw, 256, 256)?;
    let graded_scopes = compute_scopes_rgba(&graded, 256, 256)?;
    assert!(
        graded_scopes.luma.avg > raw_scopes.luma.avg,
        "graded frame should lift overall luma (raw={:.3}, graded={:.3})",
        raw_scopes.luma.avg,
        graded_scopes.luma.avg
    );
    assert!(
        graded_scopes.rgb[0].avg / graded_scopes.rgb[2].avg
            > raw_scopes.rgb[0].avg / raw_scopes.rgb[2].avg,
        "warm LUT + gain should increase red/blue ratio"
    );
    assert_eq!(raw_scopes.histogram.luma.iter().sum::<u64>(), 256 * 256);
    assert_eq!(graded_scopes.histogram.luma.iter().sum::<u64>(), 256 * 256);
    assert!(
        raw_scopes.to_json()?.contains("\"rgb_parade\""),
        "scopes JSON must include RGB parade"
    );

    // Compose a clean side-by-side strip (raw | graded) with an 8 px gutter.
    let width = 256_usize;
    let height = 256_usize;
    let strip_w = width * 2 + 8;
    let mut rgb = vec![12_u8; strip_w * height * 3];
    for y in 0..height {
        for x in 0..width {
            for (source, offset_x) in [(&raw, 0_usize), (&graded, width + 8)] {
                let src = (y * width + x) * 4;
                let dst = (y * strip_w + x + offset_x) * 3;
                rgb[dst..dst + 3].copy_from_slice(&source[src..src + 3]);
            }
        }
    }
    let png = rastr_cache::encode_image(
        &rgb,
        u32::try_from(strip_w)?,
        u32::try_from(height)?,
        rastr_cache::ImageFormat::Png,
    )?;
    let out_dir = root.join("output");
    fs::create_dir_all(&out_dir)?;
    fs::write(out_dir.join("color_pipeline_before_after.png"), png)?;
    Ok(())
}
