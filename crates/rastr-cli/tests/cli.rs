//! CLI contract tests for the frozen v0.1 core commands and reserved YAML stubs.

use rastr_cache::{ImageFormat, encode_image};
use rastr_ir::{FrameHeader, FrameProgram, Op, Rational, Rgb, asm, disasm, encode_rbc};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn temp_path(name: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rastr-cli-cli-test-{}-{}-{}",
        std::process::id(),
        id,
        name
    ))
}

fn path_str(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn rastr(args: &[&str]) -> Result<std::process::Output, Box<dyn std::error::Error>> {
    Ok(Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args(args)
        .output()?)
}

fn sample_program() -> FrameProgram {
    FrameProgram {
        header: FrameHeader {
            width: 3,
            height: 2,
            frame_index: 9,
            rate: Rational { num: 30, den: 1 },
        },
        ops: vec![
            Op::Clear {
                rgb: Rgb([10, 20, 30]),
            },
            Op::FillSpan {
                offset: 0,
                count: 2,
                rgb: Rgb([200, 100, 50]),
            },
            Op::BlitRect {
                x: 1,
                y: 1,
                w: 2,
                h: 1,
                rgb: Rgb([1, 2, 3]),
            },
            Op::BlitPixels {
                offset: 0,
                stride: 3,
                w: 1,
                h: 1,
                pixels: vec![9, 8, 7],
            },
        ],
    }
}

#[test]
fn help_lists_core_subcommands() -> Result<(), Box<dyn std::error::Error>> {
    let output = rastr(&["--help"])?;
    assert!(
        output.status.success(),
        "`rastr --help` must exit successfully"
    );
    let stdout = String::from_utf8(output.stdout)?;
    for expected in [
        "disasm", "asm", "inspect", "render", "stitch", "pack", "validate", "plan", "build",
    ] {
        assert!(
            stdout.contains(expected),
            "`rastr --help` should list `{expected}`; got:\n{stdout}"
        );
    }
    Ok(())
}

#[test]
fn reserved_yaml_subcommands_fail_loudly() -> Result<(), Box<dyn std::error::Error>> {
    for subcommand in ["validate", "plan", "build"] {
        let output = rastr(&[subcommand, "specs/examples/minimal.yaml"])?;
        assert!(
            !output.status.success(),
            "stubbed `{subcommand}` must not silently succeed"
        );
        let stderr = String::from_utf8(output.stderr)?;
        assert!(
            stderr.contains("not implemented yet"),
            "stubbed `{subcommand}` should emit an explicit error; got:\n{stderr}"
        );
    }
    Ok(())
}

#[test]
fn disasm_prints_canonical_rir_from_rbc() -> Result<(), Box<dyn std::error::Error>> {
    let rir = "rastr-ir 0\nframe 2\nrate 30/1\nsize 2x1\nclear #000000\nfill_span 0 1 #ffffff\n";
    let rir_path = temp_path("disasm.rir");
    let rbc_path = temp_path("disasm.rbc");
    let rir_path_str = path_str(&rir_path);
    let rbc_path_str = path_str(&rbc_path);

    fs::write(&rir_path, rir)?;
    let asm_out = rastr(&["asm", &rir_path_str, "-o", &rbc_path_str])?;
    assert!(
        asm_out.status.success(),
        "asm failed: {}",
        String::from_utf8_lossy(&asm_out.stderr)
    );

    let disasm_out = rastr(&["disasm", &rbc_path_str])?;
    assert!(
        disasm_out.status.success(),
        "disasm failed: {}",
        String::from_utf8_lossy(&disasm_out.stderr)
    );
    assert_eq!(
        String::from_utf8(disasm_out.stdout)?,
        rir,
        "disasm must print the canonical .rir text"
    );

    let _ = fs::remove_file(&rir_path);
    let _ = fs::remove_file(&rbc_path);
    Ok(())
}

#[test]
fn asm_rejects_malformed_rir_with_line_number() -> Result<(), Box<dyn std::error::Error>> {
    let rir_path = temp_path("bad.rir");
    let rbc_path = temp_path("bad.rbc");
    let rir_path_str = path_str(&rir_path);
    let rbc_path_str = path_str(&rbc_path);
    fs::write(
        &rir_path,
        "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nbogus 1\n",
    )?;
    let output = rastr(&["asm", &rir_path_str, "-o", &rbc_path_str])?;
    assert!(!output.status.success(), "malformed .rir must fail");
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("line 5"),
        "error should include the offending line number; got:\n{stderr}"
    );
    assert!(
        !rbc_path.exists(),
        "no output .rbc should be written on failure"
    );
    let _ = fs::remove_file(&rir_path);
    Ok(())
}

#[test]
fn inspect_rejects_invalid_rbc() -> Result<(), Box<dyn std::error::Error>> {
    let path = temp_path("bad.rbc");
    let path_string = path_str(&path);
    fs::write(&path, b"not rbc")?;
    let output = rastr(&["inspect", &path_string])?;
    assert!(!output.status.success(), "invalid .rbc must fail");
    let _ = fs::remove_file(&path);
    Ok(())
}

#[test]
fn inspect_prints_header_summary() -> Result<(), Box<dyn std::error::Error>> {
    let rir = "rastr-ir 0\nframe 9\nrate 25/1\nsize 8x6\nclear #010203\n";
    let rir_path = temp_path("inspect.rir");
    let rbc_path = temp_path("inspect.rbc");
    let rir_path_str = path_str(&rir_path);
    let rbc_path_str = path_str(&rbc_path);
    fs::write(&rir_path, rir)?;
    let asm_out = rastr(&["asm", &rir_path_str, "-o", &rbc_path_str])?;
    assert!(
        asm_out.status.success(),
        "asm failed: {}",
        String::from_utf8_lossy(&asm_out.stderr)
    );

    let inspect_out = rastr(&["inspect", &rbc_path_str])?;
    assert!(
        inspect_out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let stdout = String::from_utf8(inspect_out.stdout)?;
    for expected in [
        "width 8",
        "height 6",
        "frame 9",
        "rate 25/1",
        "ops 1",
        "bytes ",
    ] {
        assert!(
            stdout.contains(expected),
            "inspect output should contain `{expected}`; got:\n{stdout}"
        );
    }

    let _ = fs::remove_file(&rir_path);
    let _ = fs::remove_file(&rbc_path);
    Ok(())
}

#[test]
fn render_rbc_writes_ppm_matching_executed_framebuffer() -> Result<(), Box<dyn std::error::Error>> {
    let program = sample_program();
    let rbc = encode_rbc(&program)?;
    let rbc_path = temp_path("render.rbc");
    let out_path = temp_path("render.ppm");
    let rbc_path_str = path_str(&rbc_path);
    let out_path_str = path_str(&out_path);
    fs::write(&rbc_path, &rbc)?;

    let output = rastr(&["render", &rbc_path_str, "-o", &out_path_str])?;
    assert!(
        output.status.success(),
        "render failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let rendered = fs::read(&out_path)?;
    let (header, rgb) = rastr_backend::execute_rbc(&rbc)?;
    let expected = encode_image(&rgb, header.width, header.height, ImageFormat::Ppm)?;
    assert!(rendered.starts_with(b"P6\n"));
    assert_eq!(rendered, expected);

    let _ = fs::remove_file(&rbc_path);
    let _ = fs::remove_file(&out_path);
    Ok(())
}

#[test]
fn render_rir_matches_rbc_output_byte_for_byte() -> Result<(), Box<dyn std::error::Error>> {
    let program = sample_program();
    let rbc = encode_rbc(&program)?;
    let rir = disasm(&program);
    assert_eq!(asm(&rir)?, program);

    let rbc_path = temp_path("equiv.rbc");
    let rir_path = temp_path("equiv.rir");
    let out_rbc_path = temp_path("equiv_rbc.ppm");
    let out_rir_path = temp_path("equiv_rir.ppm");
    let rbc_path_str = path_str(&rbc_path);
    let rir_path_str = path_str(&rir_path);
    let out_rbc_str = path_str(&out_rbc_path);
    let out_rir_str = path_str(&out_rir_path);

    fs::write(&rbc_path, &rbc)?;
    fs::write(&rir_path, &rir)?;

    let rbc_render = rastr(&["render", &rbc_path_str, "-o", &out_rbc_str])?;
    assert!(
        rbc_render.status.success(),
        "render .rbc failed: {}",
        String::from_utf8_lossy(&rbc_render.stderr)
    );
    let rir_render = rastr(&["render", &rir_path_str, "-o", &out_rir_str])?;
    assert!(
        rir_render.status.success(),
        "render .rir failed: {}",
        String::from_utf8_lossy(&rir_render.stderr)
    );

    assert_eq!(fs::read(&out_rbc_path)?, fs::read(&out_rir_path)?);

    let _ = fs::remove_file(&rbc_path);
    let _ = fs::remove_file(&rir_path);
    let _ = fs::remove_file(&out_rbc_path);
    let _ = fs::remove_file(&out_rir_path);
    Ok(())
}

#[test]
fn render_cache_reports_miss_then_hit_with_identical_output()
-> Result<(), Box<dyn std::error::Error>> {
    let program = sample_program();
    let rbc = encode_rbc(&program)?;
    let rbc_path = temp_path("cache.rbc");
    let out_path_1 = temp_path("cache_1.ppm");
    let out_path_2 = temp_path("cache_2.ppm");
    let cache_dir = temp_path("cache-dir");
    let _ = fs::remove_dir_all(&cache_dir);
    let rbc_path_str = path_str(&rbc_path);
    let out_1_str = path_str(&out_path_1);
    let out_2_str = path_str(&out_path_2);
    let cache_dir_str = path_str(&cache_dir);
    fs::write(&rbc_path, &rbc)?;

    let first = rastr(&[
        "render",
        &rbc_path_str,
        "-o",
        &out_1_str,
        "--cache-dir",
        &cache_dir_str,
    ])?;
    assert!(
        first.status.success(),
        "first cached render failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let first_stdout = String::from_utf8(first.stdout)?;
    assert!(
        first_stdout.contains("cache: miss"),
        "first run should report `cache: miss`; got:\n{first_stdout}"
    );

    let second = rastr(&[
        "render",
        &rbc_path_str,
        "-o",
        &out_2_str,
        "--cache-dir",
        &cache_dir_str,
    ])?;
    assert!(
        second.status.success(),
        "second cached render failed: {}",
        String::from_utf8_lossy(&second.stderr)
    );
    let second_stdout = String::from_utf8(second.stdout)?;
    assert!(
        second_stdout.contains("cache: hit"),
        "second run should report `cache: hit`; got:\n{second_stdout}"
    );

    let first_bytes = fs::read(&out_path_1)?;
    let second_bytes = fs::read(&out_path_2)?;
    assert_eq!(first_bytes, second_bytes);
    let (header, rgb) = rastr_backend::execute_rbc(&rbc)?;
    let expected = encode_image(&rgb, header.width, header.height, ImageFormat::Ppm)?;
    assert_eq!(first_bytes, expected);

    let _ = fs::remove_file(&rbc_path);
    let _ = fs::remove_file(&out_path_1);
    let _ = fs::remove_file(&out_path_2);
    let _ = fs::remove_dir_all(&cache_dir);
    Ok(())
}

#[test]
fn stitch_reports_actionable_error_when_ffmpeg_is_unavailable()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = temp_path("stitch-no-ffmpeg");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("frame_0000.ppm"), b"P6\n1 1\n255\n\x00\x00\x00")?;
    let output_path = temp_path("out.mp4");
    let dir_str = path_str(&dir);
    let out_str = path_str(&output_path);

    let output = Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args([
            "stitch",
            "--input-dir",
            &dir_str,
            "--fps",
            "30/1",
            "-o",
            &out_str,
        ])
        .env("PATH", "")
        .output()?;
    assert!(!output.status.success(), "missing ffmpeg must fail");
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("ffmpeg") && stderr.contains("Install ffmpeg"),
        "error should explain that ffmpeg is required; got:\n{stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn stitch_rejects_empty_input_directory_without_invoking_ffmpeg()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = temp_path("stitch-empty");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let output_path = temp_path("empty.mp4");
    let dir_str = path_str(&dir);
    let out_str = path_str(&output_path);

    let output = rastr(&[
        "stitch",
        "--input-dir",
        &dir_str,
        "--fps",
        "30/1",
        "-o",
        &out_str,
    ])?;
    assert!(!output.status.success(), "empty frame dir must fail");
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("no frame images"),
        "error should mention missing frames; got:\n{stderr}"
    );
    assert!(!output_path.exists());

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

fn hello_yaml() -> String {
    repo_root()
        .join("examples/hello.yaml")
        .to_string_lossy()
        .into_owned()
}

#[test]
fn compile_plan_prints_canvas_fps_and_frames_summary() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = hello_yaml();
    let output = rastr(&["compile", &yaml, "--plan"])?;
    assert!(
        output.status.success(),
        "compile --plan failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout)?;
    assert!(stdout.contains("canvas 128x128"), "got:\n{stdout}");
    assert!(stdout.contains("fps 30/1"), "got:\n{stdout}");
    assert!(stdout.contains("frames 60"), "got:\n{stdout}");
    assert!(stdout.contains("background #101820"), "got:\n{stdout}");
    assert!(stdout.contains("expanded 4"), "got:\n{stdout}");
    assert!(stdout.contains("box_0 range [0, 60)"), "got:\n{stdout}");
    assert!(stdout.contains("box_1 range [0, 60)"), "got:\n{stdout}");
    assert!(stdout.contains("box_2 range [0, 60)"), "got:\n{stdout}");
    assert!(stdout.contains("dot range [10, 50)"), "got:\n{stdout}");
    Ok(())
}

#[test]
fn compile_emits_sixty_rbc_frames_that_pass_inspect() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = hello_yaml();
    let out_dir = temp_path("compile-out");
    let _ = fs::remove_dir_all(&out_dir);

    let output = rastr(&["compile", &yaml, "--out-dir", &path_str(&out_dir)])?;
    assert!(
        output.status.success(),
        "compile failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let rbc_files: Vec<PathBuf> = (0..60)
        .map(|index| out_dir.join(format!("frame_{index:06}.rbc")))
        .collect();
    for path in &rbc_files {
        assert!(path.is_file(), "expected frame file {}", path.display());
        let inspect = rastr(&["inspect", &path_str(path)])?;
        assert!(
            inspect.status.success(),
            "inspect failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&inspect.stderr)
        );
        let stdout = String::from_utf8(inspect.stdout)?;
        assert!(stdout.contains("width 128"), "got:\n{stdout}");
        assert!(stdout.contains("height 128"), "got:\n{stdout}");
        assert!(stdout.contains("rate 30/1"), "got:\n{stdout}");
    }

    // Exactly the 60 `.rbc` frames must be present without `--render`.
    let entries: Vec<String> = fs::read_dir(&out_dir)?
        .map(|entry| -> Result<String, Box<dyn std::error::Error>> {
            Ok(entry?.file_name().to_string_lossy().into_owned())
        })
        .collect::<Result<_, _>>()?;
    assert_eq!(entries.len(), 60, "unexpected entries: {entries:?}");
    assert!(entries.iter().all(|name| name.ends_with(".rbc")));

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn compile_render_emits_sixty_deterministic_ppm_frames() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = hello_yaml();
    let out_dir = temp_path("compile-render");
    let _ = fs::remove_dir_all(&out_dir);

    let output = rastr(&[
        "compile",
        &yaml,
        "--out-dir",
        &path_str(&out_dir),
        "--render",
    ])?;
    assert!(
        output.status.success(),
        "compile --render failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout)?;
    assert!(
        stdout.contains("0 cache hits, 60 cache misses"),
        "first render should miss all 60 frames; got:\n{stdout}"
    );

    let mut first_pass: Vec<Vec<u8>> = Vec::with_capacity(60);
    for index in 0..60_u64 {
        let rbc_path = out_dir.join(format!("frame_{index:06}.rbc"));
        let ppm_path = out_dir.join(format!("frame_{index:06}.ppm"));
        assert!(ppm_path.is_file(), "expected PPM {}", ppm_path.display());
        let ppm = fs::read(&ppm_path)?;
        let rbc = fs::read(&rbc_path)?;
        let (header, rgb) = rastr_backend::execute_rbc(&rbc)?;
        let expected = encode_image(&rgb, header.width, header.height, ImageFormat::Ppm)?;
        assert_eq!(ppm, expected, "PPM frame {index} must match executed IR");
        assert_eq!(header.frame_index, index);
        first_pass.push(ppm);
    }

    // Second run over the same out-dir + default cache must be byte-identical
    // and hit the cache for every frame.
    let second = rastr(&[
        "compile",
        &yaml,
        "--out-dir",
        &path_str(&out_dir),
        "--render",
    ])?;
    assert!(
        second.status.success(),
        "second compile --render failed: {}",
        String::from_utf8_lossy(&second.stderr)
    );
    let second_stdout = String::from_utf8(second.stdout)?;
    assert!(
        second_stdout.contains("60 cache hits, 0 cache misses"),
        "second render should hit all 60 frames; got:\n{second_stdout}"
    );
    for (index, expected) in first_pass.iter().enumerate() {
        let ppm = fs::read(out_dir.join(format!("frame_{index:06}.ppm")))?;
        assert_eq!(
            &ppm, expected,
            "frame {index} must be byte-identical across runs"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn compile_plan_rejects_conflicting_output_flags() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = hello_yaml();
    let out_dir = temp_path("compile-conflict");
    let output = rastr(&["compile", &yaml, "--plan", "--out-dir", &path_str(&out_dir)])?;
    assert!(!output.status.success(), "--plan with --out-dir must fail");
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("--plan"),
        "error should explain the conflict; got:\n{stderr}"
    );
    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn compile_stitch_requires_render() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = hello_yaml();
    let out_dir = temp_path("compile-stitch");
    let video = temp_path("compile-stitch.mp4");
    let output = rastr(&[
        "compile",
        &yaml,
        "--out-dir",
        &path_str(&out_dir),
        "--stitch",
        &path_str(&video),
    ])?;
    assert!(
        !output.status.success(),
        "--stitch without --render must fail"
    );
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("--render"),
        "error should explain that --stitch needs --render; got:\n{stderr}"
    );
    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

fn showcase_yaml() -> String {
    repo_root()
        .join("examples/showcase.yaml")
        .to_string_lossy()
        .into_owned()
}

#[test]
fn showcase_plan_reports_paths_sims_and_post_effects() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = showcase_yaml();
    let output = rastr(&["compile", &yaml, "--plan"])?;
    assert!(
        output.status.success(),
        "showcase --plan failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout)?;
    for expected in [
        "canvas 256x256",
        "fps 30/1",
        "frames 90",
        "expanded 6",
        "sims 1",
        "sim particle_emitter",
        "path blit_rect",
        "path blit_pixels",
        "post_effects 2",
        "audio_clips 2",
    ] {
        assert!(
            stdout.contains(expected),
            "showcase plan should contain `{expected}`; got:\n{stdout}"
        );
    }
    Ok(())
}

#[test]
fn showcase_compile_render_and_stitch_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = showcase_yaml();
    let out_dir = temp_path("showcase-out");
    let video = temp_path("showcase.mp4");
    let _ = fs::remove_dir_all(&out_dir);
    let _ = fs::remove_file(&video);

    let output = rastr(&[
        "compile",
        &yaml,
        "--out-dir",
        &path_str(&out_dir),
        "--render",
        "--stitch",
        &path_str(&video),
    ])?;
    assert!(
        output.status.success(),
        "showcase compile/render/stitch failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        video.is_file(),
        "expected stitched mp4 at {}",
        video.display()
    );
    let ppm_count = (0..90)
        .filter(|index| out_dir.join(format!("frame_{index:06}.ppm")).is_file())
        .count();
    assert_eq!(ppm_count, 90, "expected 90 rendered PPM frames");

    let audio_path = out_dir.join("audio.wav");
    assert!(
        audio_path.is_file(),
        "expected audio.wav at {}",
        audio_path.display()
    );
    // Canonical 44-byte header + 90 frames * 1600 samples/frame * 2 channels * 2 bytes.
    let wav_bytes = fs::read(&audio_path)?;
    assert_eq!(wav_bytes.len(), 44 + 90 * 1600 * 2 * 2);
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate",
            "-of",
            "default=nw=1",
            &path_str(&video),
        ])
        .output()?;
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let stdout = String::from_utf8(probe.stdout)?;
    for expected in [
        "width=256",
        "height=256",
        "nb_frames=90",
        "r_frame_rate=30/1",
    ] {
        assert!(
            stdout.contains(expected),
            "ffprobe output should contain `{expected}`; got:\n{stdout}"
        );
    }

    let audio_probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "default=nw=1",
            &path_str(&video),
        ])
        .output()?;
    assert!(
        audio_probe.status.success(),
        "ffprobe audio stream check failed: {}",
        String::from_utf8_lossy(&audio_probe.stderr)
    );
    let audio_stdout = String::from_utf8(audio_probe.stdout)?;
    for expected in ["codec_name=aac", "sample_rate=48000", "channels=2"] {
        assert!(
            audio_stdout.contains(expected),
            "audio stream should contain `{expected}`; got:\n{audio_stdout}"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
    let _ = fs::remove_file(&video);
    Ok(())
}

#[test]
fn showcase_audio_wav_is_only_written_with_render() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = showcase_yaml();
    let out_dir = temp_path("showcase-no-audio-wav");
    let _ = fs::remove_dir_all(&out_dir);
    let output = rastr(&["compile", &yaml, "--out-dir", &path_str(&out_dir)])?;
    assert!(
        output.status.success(),
        "showcase compile (no render) failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !out_dir.join("audio.wav").exists(),
        "audio.wav must only be written when --render is set"
    );
    let _ = fs::remove_dir_all(&out_dir);
    Ok(())
}

#[test]
fn showcase_emit_rseq_inspect_and_frame_render_match_standalone_rbc()
-> Result<(), Box<dyn std::error::Error>> {
    let yaml = showcase_yaml();
    let dir = temp_path("rseq-showcase");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let rseq_path = dir.join("showcase.rseq");
    let frames_dir = dir.join("frames");

    let compile = rastr(&[
        "compile",
        &yaml,
        "--out-dir",
        &path_str(&frames_dir),
        "--emit-rseq",
        &path_str(&rseq_path),
    ])?;
    assert!(
        compile.status.success(),
        "showcase --emit-rseq failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    assert!(rseq_path.is_file(), "expected {}", rseq_path.display());

    let inspect = rastr(&["inspect", &path_str(&rseq_path)])?;
    assert!(
        inspect.status.success(),
        "inspect rseq failed: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let inspect_stdout = String::from_utf8(inspect.stdout)?;
    assert!(
        inspect_stdout.contains("width 256"),
        "got:\n{inspect_stdout}"
    );
    assert!(
        inspect_stdout.contains("height 256"),
        "got:\n{inspect_stdout}"
    );
    assert!(
        inspect_stdout.contains("rate 30/1"),
        "got:\n{inspect_stdout}"
    );
    assert!(
        inspect_stdout.contains("frames 90"),
        "got:\n{inspect_stdout}"
    );
    assert!(
        inspect_stdout.contains("unique_chunks 90"),
        "got:\n{inspect_stdout}"
    );
    assert!(
        inspect_stdout.contains("chunk_pool_raw "),
        "got:\n{inspect_stdout}"
    );
    assert!(
        inspect_stdout.contains("chunk_pool_compressed "),
        "got:\n{inspect_stdout}"
    );
    assert!(
        inspect_stdout.contains("compression_ratio "),
        "got:\n{inspect_stdout}"
    );
    // Audio bytes must be non-zero (576044 = 44 + 144000 * 2ch * 2 bytes).
    assert!(
        inspect_stdout.contains("audio_bytes 576044"),
        "got:\n{inspect_stdout}"
    );

    let rseq_frame = dir.join("f0_rseq.ppm");
    let rbc_frame = dir.join("f0_rbc.ppm");
    let render_rseq = rastr(&[
        "render",
        &path_str(&rseq_path),
        "--frame",
        "0",
        "-o",
        &path_str(&rseq_frame),
    ])?;
    assert!(
        render_rseq.status.success(),
        "render rseq frame 0 failed: {}",
        String::from_utf8_lossy(&render_rseq.stderr)
    );
    let standalone_rbc = frames_dir.join("frame_000000.rbc");
    let render_rbc = rastr(&[
        "render",
        &path_str(&standalone_rbc),
        "-o",
        &path_str(&rbc_frame),
    ])?;
    assert!(
        render_rbc.status.success(),
        "render standalone rbc failed: {}",
        String::from_utf8_lossy(&render_rbc.stderr)
    );
    assert_eq!(
        fs::read(&rseq_frame)?,
        fs::read(&rbc_frame)?,
        ".rseq frame render must match standalone .rbc render byte-for-byte"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn hello_emit_rseq_round_trips_through_pack() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = hello_yaml();
    let dir = temp_path("rseq-hello");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let rseq_path = dir.join("hello.rseq");
    let frames_dir = dir.join("frames");
    let repacked_path = dir.join("repacked.rseq");

    let compile = rastr(&[
        "compile",
        &yaml,
        "--out-dir",
        &path_str(&frames_dir),
        "--emit-rseq",
        &path_str(&rseq_path),
    ])?;
    assert!(
        compile.status.success(),
        "hello --emit-rseq failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let inspect = rastr(&["inspect", &path_str(&rseq_path)])?;
    assert!(inspect.status.success());
    let stdout = String::from_utf8(inspect.stdout)?;
    assert!(stdout.contains("width 128"), "got:\n{stdout}");
    assert!(stdout.contains("height 128"), "got:\n{stdout}");
    assert!(stdout.contains("rate 30/1"), "got:\n{stdout}");
    assert!(stdout.contains("frames 60"), "got:\n{stdout}");
    assert!(stdout.contains("unique_chunks 60"), "got:\n{stdout}");
    assert!(stdout.contains("audio_bytes 0"), "got:\n{stdout}");

    let pack = rastr(&[
        "pack",
        "--input-dir",
        &path_str(&frames_dir),
        "-o",
        &path_str(&repacked_path),
    ])?;
    assert!(
        pack.status.success(),
        "pack failed: {}",
        String::from_utf8_lossy(&pack.stderr)
    );
    assert_eq!(
        fs::read(&rseq_path)?,
        fs::read(&repacked_path)?,
        "packing the compiled frame_*.rbc files must reproduce hello.rseq byte-for-byte"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn pack_deduplicates_identical_rbc_frames() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = hello_yaml();
    let dir = temp_path("rseq-dedup");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let frames_dir = dir.join("frames");
    let compile = rastr(&["compile", &yaml, "--out-dir", &path_str(&frames_dir)])?;
    assert!(compile.status.success());

    // Build a 10-file frame directory: 0,1,2,3 unique with 2..=8 sharing one payload.
    let pack_dir = dir.join("pack-frames");
    fs::create_dir_all(&pack_dir)?;
    let src = |index: usize| frames_dir.join(format!("frame_{index:06}.rbc"));
    let dst = |index: usize| pack_dir.join(format!("frame_{index:06}.rbc"));
    fs::copy(src(0), dst(0))?;
    fs::copy(src(1), dst(1))?;
    for index in 2..=8 {
        fs::copy(src(2), dst(index))?;
    }
    fs::copy(src(3), dst(9))?;

    let rseq_path = dir.join("dedup.rseq");
    let pack = rastr(&[
        "pack",
        "--input-dir",
        &path_str(&pack_dir),
        "-o",
        &path_str(&rseq_path),
    ])?;
    assert!(
        pack.status.success(),
        "pack failed: {}",
        String::from_utf8_lossy(&pack.stderr)
    );
    let inspect = rastr(&["inspect", &path_str(&rseq_path)])?;
    assert!(inspect.status.success());
    let stdout = String::from_utf8(inspect.stdout)?;
    assert!(stdout.contains("frames 10"), "got:\n{stdout}");
    assert!(stdout.contains("unique_chunks 4"), "got:\n{stdout}");
    assert!(stdout.contains("dedup_ratio 0.4000"), "got:\n{stdout}");

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn rseq_stitch_renders_frames_through_cache_and_muxes_audio()
-> Result<(), Box<dyn std::error::Error>> {
    let yaml = showcase_yaml();
    let dir = temp_path("rseq-stitch");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let rseq_path = dir.join("showcase.rseq");
    let video = dir.join("stitched.mp4");

    let compile = rastr(&["compile", &yaml, "--emit-rseq", &path_str(&rseq_path)])?;
    assert!(
        compile.status.success(),
        "showcase --emit-rseq failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let stitch = rastr(&["stitch", &path_str(&rseq_path), "-o", &path_str(&video)])?;
    assert!(
        stitch.status.success(),
        "stitch .rseq failed: {}",
        String::from_utf8_lossy(&stitch.stderr)
    );
    assert!(video.is_file());

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels",
            "-of",
            "default=nw=1",
            &path_str(&video),
        ])
        .output()?;
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let stdout = String::from_utf8(probe.stdout)?;
    for expected in [
        "codec_type=video",
        "codec_name=h264",
        "width=256",
        "height=256",
        "codec_type=audio",
        "codec_name=aac",
        "sample_rate=48000",
        "channels=2",
    ] {
        assert!(
            stdout.contains(expected),
            "stitched .rseq MP4 should contain `{expected}`; got:\n{stdout}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn stitch_rejects_out_of_range_crf() -> Result<(), Box<dyn std::error::Error>> {
    let dir = temp_path("stitch-bad-crf");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("frame_0000.ppm"), b"P6\n1 1\n255\n\x00\x00\x00")?;
    let output_path = temp_path("bad-crf.mp4");
    let output = rastr(&[
        "stitch",
        "--input-dir",
        &path_str(&dir),
        "--fps",
        "30/1",
        "--crf",
        "52",
        "-o",
        &path_str(&output_path),
    ])?;
    assert!(!output.status.success(), "--crf 52 must fail");
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("--crf") && stderr.contains("0..=51"),
        "error should explain valid --crf range; got:\n{stderr}"
    );
    assert!(!output_path.exists());
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn stitch_rejects_invalid_preset() -> Result<(), Box<dyn std::error::Error>> {
    let dir = temp_path("stitch-bad-preset");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("frame_0000.ppm"), b"P6\n1 1\n255\n\x00\x00\x00")?;
    let output_path = temp_path("bad-preset.mp4");
    let output = rastr(&[
        "stitch",
        "--input-dir",
        &path_str(&dir),
        "--fps",
        "30/1",
        "--preset",
        "bogus",
        "-o",
        &path_str(&output_path),
    ])?;
    assert!(!output.status.success(), "--preset bogus must fail");
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("--preset") && stderr.contains("bogus") && stderr.contains("medium"),
        "error should explain valid --preset values; got:\n{stderr}"
    );
    assert!(!output_path.exists());
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn compile_rejects_zero_jobs() -> Result<(), Box<dyn std::error::Error>> {
    let yaml = hello_yaml();
    let dir = temp_path("jobs-zero");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let rseq_path = dir.join("out.rseq");
    let output = rastr(&[
        "compile",
        &yaml,
        "--emit-rseq",
        &path_str(&rseq_path),
        "--jobs",
        "0",
    ])?;
    assert!(!output.status.success(), "`--jobs 0` must fail loudly");
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("--jobs") && stderr.contains(">= 1"),
        "error should explain valid --jobs range; got:\n{stderr}"
    );
    assert!(
        !rseq_path.exists(),
        "no container should be written on error"
    );
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn compile_jobs_one_and_four_produce_identical_rseq_digest()
-> Result<(), Box<dyn std::error::Error>> {
    let yaml = showcase_yaml();
    let dir = temp_path("jobs-parity");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let rseq_j1 = dir.join("j1.rseq");
    let rseq_j4 = dir.join("j4.rseq");
    let rseq_default = dir.join("default.rseq");
    for (args, output_path) in [
        (vec!["--jobs", "1"], &rseq_j1),
        (vec!["--jobs", "4"], &rseq_j4),
        (vec![], &rseq_default),
    ] {
        let output_str = path_str(output_path);
        let mut command = vec!["compile", &yaml, "--emit-rseq", &output_str];
        command.extend(args);
        let output = rastr(&command)?;
        assert!(
            output.status.success(),
            "compile {command:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output_path.is_file());
    }
    let a = fs::read(&rseq_j1)?;
    let b = fs::read(&rseq_j4)?;
    let c = fs::read(&rseq_default)?;
    assert_eq!(a, b, "--jobs 1 and --jobs 4 must be byte-identical");
    assert_eq!(a, c, "default jobs must match --jobs 1");
    let inspect = rastr(&["inspect", &path_str(&rseq_j1)])?;
    assert!(inspect.status.success());
    let inspect_stdout = String::from_utf8(inspect.stdout)?;
    assert!(
        inspect_stdout.contains("frames 90"),
        "got:\n{inspect_stdout}"
    );
    assert!(
        inspect_stdout.contains("audio_bytes 576044"),
        "got:\n{inspect_stdout}"
    );
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn scopes_command_prints_deterministic_json_for_images_and_rbc()
-> Result<(), Box<dyn std::error::Error>> {
    let ppm_path = temp_path("scopes.ppm");
    let _ = fs::remove_file(&ppm_path);
    // 2x1 image: black then white.
    let image = encode_image(&[0, 0, 0, 255, 255, 255], 2, 1, ImageFormat::Ppm)?;
    fs::write(&ppm_path, &image)?;
    let output = rastr(&["scopes", &path_str(&ppm_path)])?;
    assert!(
        output.status.success(),
        "scopes failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout)?;
    for expected in [
        "\"width\": 2",
        "\"height\": 1",
        "\"pixel_count\": 2",
        "\"luma\"",
        "\"min\": 0",
        "\"max\": 255",
        "\"avg\": 127.5",
        "\"histogram\"",
        "\"waveform\"",
        "\"rgb_parade\"",
        "\"vectorscope\"",
    ] {
        assert!(
            stdout.contains(expected),
            "scopes JSON missing `{expected}`:\n{stdout}"
        );
    }
    let compact = rastr(&["scopes", &path_str(&ppm_path), "--compact"])?;
    assert!(compact.status.success());
    let compact_stdout = String::from_utf8(compact.stdout)?;
    assert_eq!(
        compact_stdout.lines().count(),
        1,
        "compact JSON must be one line"
    );

    // A v0.1 .rbc frame can also be scoped directly.
    let rbc_path = temp_path("scopes.rbc");
    let program = FrameProgram {
        header: FrameHeader {
            width: 2,
            height: 1,
            frame_index: 0,
            rate: Rational { num: 30, den: 1 },
        },
        ops: vec![Op::Clear {
            rgb: Rgb([10, 20, 30]),
        }],
    };
    fs::write(&rbc_path, encode_rbc(&program)?)?;
    let rbc_output = rastr(&["scopes", &path_str(&rbc_path)])?;
    assert!(
        rbc_output.status.success(),
        "scopes on rbc failed: {}",
        String::from_utf8_lossy(&rbc_output.stderr)
    );
    let rbc_stdout = String::from_utf8(rbc_output.stdout)?;
    assert!(rbc_stdout.contains("\"pixel_count\": 2"));
    let _ = fs::remove_file(&ppm_path);
    let _ = fs::remove_file(&rbc_path);
    Ok(())
}

#[test]
fn pbr_showcase_v2_plan_reports_pbr_and_ibl_formula() -> Result<(), Box<dyn std::error::Error>> {
    let examples = repo_root().join("examples");
    let yaml = examples.join("pbr_showcase.yaml");
    let output = rastr(&["compile", &yaml.to_string_lossy(), "--emit-v2", "--plan"])?;
    assert!(
        output.status.success(),
        "pbr showcase v2 --plan failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout)?;
    for expected in [
        "ir v0.2",
        "frame0_meshes 3",
        "lighting directional=(",
        "pbr_mesh slot=0",
        "pbr shading=ggx_metallic_roughness",
        "normals=per_vertex_interpolated_renormalized",
        "hdr=linear_unclamped_before_grade_and_tonemap",
        "pbr ibl=studio_gradient horizon_gain=0.9 sky_gradient_gain=0.5",
        "diffuse_irradiance=horizon+gradient*(2/3)*n.y",
        "post_effect primary_grade linear",
    ] {
        assert!(
            stdout.contains(expected),
            "pbr showcase v2 plan should contain `{expected}`; got:\n{stdout}"
        );
    }
    Ok(())
}

#[cfg(feature = "gpu")]
#[test]
fn pbr_showcase_v2_gpu_matches_cpu_and_meets_parity() -> Result<(), Box<dyn std::error::Error>> {
    use rastr_backend::{execute_frame_v2, execute_frame_v2_gpu};
    use rastr_compiler::{compile_scene_with_base_dir, emit_v2::compile_frame_to_v2};
    use std::time::Instant;

    let examples = repo_root().join("examples");
    let yaml = fs::read_to_string(examples.join("pbr_showcase.yaml"))?;
    let scene = compile_scene_with_base_dir(&yaml, &examples)?;
    let (program, pool) = compile_frame_to_v2(&scene, 0)?;

    let t0 = Instant::now();
    let cpu = execute_frame_v2(&program, &pool)?;
    let cpu_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let gpu = execute_frame_v2_gpu(&program, &pool)?;
    let gpu_s = t1.elapsed().as_secs_f64();

    let mae = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / cpu.len() as f64;
    let max_diff = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    println!(
        "pbr_showcase 512x512: CPU={cpu_s:.2}s GPU={gpu_s:.2}s MAE={mae:.6} max_diff={max_diff}"
    );
    assert!(
        mae <= 1.0,
        "pbr_showcase GPU parity MAE must be <= 1.0, got {mae:.6} (max_diff={max_diff})"
    );
    Ok(())
}
