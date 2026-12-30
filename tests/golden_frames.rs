//! Golden-frame determinism tests backed by checked-in P6 PPM fixtures.
//!
//! Compiles `examples/hello.yaml`, renders representative frames twice through
//! `rastr_backend::execute_rbc`, encodes them as P6 PPM, and asserts
//! byte-identical output across repeated runs and against `tests/golden/`.

use std::fs;
use std::path::PathBuf;

use rastr_backend::execute_rbc;
use rastr_compiler::compile_yaml_to_rbc;
use rastr_ir::FrameHeader;

const GOLDEN_FRAMES: &[(usize, &str)] = &[
    (0, "hello_frame_000000.ppm"),
    (30, "hello_frame_000030.ppm"),
];

fn encode_ppm_p6(header: &FrameHeader, rgb: &[u8]) -> Result<Vec<u8>, String> {
    let expected_len = usize::try_from(header.width)
        .ok()
        .and_then(|w| {
            usize::try_from(header.height)
                .ok()
                .and_then(|h| w.checked_mul(h))
        })
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "framebuffer dimensions overflow usize".to_string())?;
    if rgb.len() != expected_len {
        return Err(format!(
            "RGB buffer length mismatch: expected {expected_len}, got {}",
            rgb.len()
        ));
    }
    let prefix = format!("P6\n{} {}\n255\n", header.width, header.height);
    let mut out = Vec::with_capacity(prefix.len() + rgb.len());
    out.extend_from_slice(prefix.as_bytes());
    out.extend_from_slice(rgb);
    Ok(out)
}

#[test]
fn golden_frames_are_byte_deterministic() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let scene_path = root.join("examples/hello.yaml");
    let golden_dir = root.join("tests/golden");
    let yaml = fs::read_to_string(&scene_path)?;

    let rbc_first = compile_yaml_to_rbc(&yaml)?;
    let rbc_second = compile_yaml_to_rbc(&yaml)?;
    assert_eq!(
        rbc_first, rbc_second,
        "compiling examples/hello.yaml twice must yield identical .rbc bytes"
    );

    for &(frame_index, fixture_name) in GOLDEN_FRAMES {
        let rbc = rbc_first
            .get(frame_index)
            .ok_or_else(|| format!("frame index {frame_index} out of bounds"))?;

        let (header_a, rgb_a) = execute_rbc(rbc)?;
        let (header_b, rgb_b) = execute_rbc(rbc)?;
        assert_eq!(header_a, header_b, "frame {frame_index} headers must match");

        let ppm_a = encode_ppm_p6(&header_a, &rgb_a)?;
        let ppm_b = encode_ppm_p6(&header_b, &rgb_b)?;
        assert_eq!(
            ppm_a, ppm_b,
            "rendering frame {frame_index} twice must produce identical PPM bytes"
        );

        let fixture_path = golden_dir.join(fixture_name);
        let expected = fs::read(&fixture_path)
            .map_err(|err| format!("missing golden fixture {}: {err}", fixture_path.display()))?;
        assert_eq!(
            ppm_a,
            expected,
            "rendered frame {frame_index} diverged from golden fixture {}",
            fixture_path.display()
        );
    }

    Ok(())
}
