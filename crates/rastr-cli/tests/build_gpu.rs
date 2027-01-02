//! GPU parity test for linked multi-file project output.
//!
//! Runs only with the `gpu` cargo feature (`cargo test -p rastr-cli --features
//! gpu --test build_gpu`). When no wgpu adapter is available in the
//! environment the test reports the probe error explicitly and skips, mirroring
//! the existing `rastr-backend` GPU parity test.

#![cfg(feature = "gpu")]

use rastr_backend::{GpuExecutorV2, execute_frame_v2_with_validated_pool, probe_gpu_adapter};
use rastr_compiler::build_project;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn demo_dir() -> Result<PathBuf, Box<dyn std::error::Error>> {
    Ok(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("examples")
        .join("project_demo"))
}

fn copy_dir(from: &Path, to: &Path) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        if entry.file_name() == ".rastr-cache" {
            continue;
        }
        let path = entry.path();
        let target = to.join(entry.file_name());
        if path.is_dir() {
            copy_dir(&path, &target)?;
        } else {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}

struct TempProject {
    root: PathBuf,
    main_yaml: PathBuf,
}

impl TempProject {
    fn new(name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rastr-cli-build-gpu-{}-{}-{}",
            std::process::id(),
            id,
            name
        ));
        if root.exists() {
            fs::remove_dir_all(&root)?;
        }
        copy_dir(&demo_dir()?, &root)?;
        let main_yaml = root.join("main.yaml");
        Ok(Self { root, main_yaml })
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn adapter_available() -> bool {
    match probe_gpu_adapter() {
        Ok(info) => {
            println!("wgpu adapter probe:\n{info}");
            true
        }
        Err(error) => {
            println!("GPU parity test skipped: {error}");
            false
        }
    }
}

fn rgb_mae(cpu_rgba: &[u8], gpu_rgba: &[u8]) -> f64 {
    let pixels = cpu_rgba.len() / 4;
    let mut total = 0_u64;
    for (cpu_pixel, gpu_pixel) in cpu_rgba.chunks_exact(4).zip(gpu_rgba.chunks_exact(4)) {
        for channel in 0..3 {
            total += u64::from(cpu_pixel[channel].abs_diff(gpu_pixel[channel]));
        }
    }
    total as f64 / (pixels * 3) as f64
}

fn ppm_rgb(ppm: &[u8]) -> Result<(usize, usize, &[u8]), Box<dyn std::error::Error>> {
    let marker = ppm
        .windows(5)
        .position(|window| window == b"\n255\n")
        .ok_or("PPM header is missing the 255 maxval line")?;
    let header = std::str::from_utf8(&ppm[..marker + 5])?;
    let mut parts = header.split_whitespace();
    if parts.next() != Some("P6") {
        return Err("PPM magic is not P6".into());
    }
    let width: usize = parts.next().ok_or("missing PPM width")?.parse()?;
    let height: usize = parts.next().ok_or("missing PPM height")?.parse()?;
    if parts.next() != Some("255") {
        return Err("PPM maxval is not 255".into());
    }
    let body = &ppm[marker + 5..];
    if body.len() != width * height * 3 {
        return Err(format!(
            "PPM body {} bytes does not match {width}x{height}x3",
            body.len()
        )
        .into());
    }
    Ok((width, height, body))
}

fn mae_rgb(cpu: &[u8], gpu: &[u8]) -> Result<f64, Box<dyn std::error::Error>> {
    if cpu.len() != gpu.len() || cpu.len() % 3 != 0 {
        return Err("RGB buffers differ in length or are not 3-channel".into());
    }
    let mut total = 0_u64;
    for (a, b) in cpu.iter().zip(gpu.iter()) {
        total += u64::from(a.abs_diff(*b));
    }
    Ok(total as f64 / cpu.len() as f64)
}

#[test]
fn linked_project_cpu_and_gpu_frames_match_within_one_code_value()
-> Result<(), Box<dyn std::error::Error>> {
    if !adapter_available() {
        return Ok(());
    }
    let project = TempProject::new("api")?;
    let build = build_project(&project.main_yaml, None)?;
    let linked = &build.linked;
    let mut executor = GpuExecutorV2::new()?;
    let mut worst_mae = 0.0_f64;
    for (frame_index, program) in linked.frames.iter().enumerate() {
        let cpu = execute_frame_v2_with_validated_pool(program, &linked.pool)?;
        let gpu = executor.execute_with_validated_pool(program, &linked.pool)?;
        assert_eq!(cpu.len(), 160 * 90 * 4, "frame {frame_index} length");
        assert_eq!(gpu.len(), cpu.len(), "frame {frame_index} GPU length");
        let mae = rgb_mae(&cpu, &gpu);
        worst_mae = worst_mae.max(mae);
        assert!(
            mae <= 1.0,
            "frame {frame_index}: CPU/GPU MAE {mae} exceeds 1.0"
        );
    }
    println!("linked project worst per-frame CPU/GPU MAE: {worst_mae:.6}");
    Ok(())
}

#[test]
fn build_cli_gpu_render_matches_cpu_render() -> Result<(), Box<dyn std::error::Error>> {
    if !adapter_available() {
        return Ok(());
    }
    let project = TempProject::new("cli")?;
    let main = project.main_yaml.to_string_lossy().into_owned();
    let cpu_out = project.root.join("cpu-out");
    let gpu_out = project.root.join("gpu-out");
    let cpu = Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args([
            "build",
            &main,
            "--out-dir",
            &cpu_out.to_string_lossy(),
            "--render",
        ])
        .output()?;
    assert!(
        cpu.status.success(),
        "CPU build failed: {}",
        String::from_utf8_lossy(&cpu.stderr)
    );
    let gpu = Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args([
            "build",
            &main,
            "--out-dir",
            &gpu_out.to_string_lossy(),
            "--render",
            "--gpu",
        ])
        .output()?;
    assert!(
        gpu.status.success(),
        "GPU build failed: {}",
        String::from_utf8_lossy(&gpu.stderr)
    );
    let gpu_stdout = String::from_utf8(gpu.stdout)?;
    assert!(gpu_stdout.contains("backend wgpu-gpu"), "{gpu_stdout}");
    let mut worst_mae = 0.0_f64;
    for frame_index in 0..16_u64 {
        let name = format!("frame_{frame_index:06}.ppm");
        let cpu_bytes = fs::read(cpu_out.join(&name))?;
        let gpu_bytes = fs::read(gpu_out.join(&name))?;
        let (_, _, cpu_rgb) = ppm_rgb(&cpu_bytes)?;
        let (_, _, gpu_rgb) = ppm_rgb(&gpu_bytes)?;
        let mae = mae_rgb(cpu_rgb, gpu_rgb)?;
        worst_mae = worst_mae.max(mae);
        assert!(
            mae <= 1.0,
            "frame {frame_index}: CPU/GPU PPM MAE {mae} exceeds 1.0"
        );
    }
    println!("CLI rendered worst per-frame CPU/GPU PPM MAE: {worst_mae:.6}");
    Ok(())
}
