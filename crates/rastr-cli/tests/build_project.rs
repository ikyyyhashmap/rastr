//! CLI contract tests for `rastr build` on multi-file projects: deterministic
//! cache reporting (cold / warm / single-touch), linked frame output, CPU
//! rendering, master audio, and stitched MP4 output.

use rastr_cache::cache_key;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn temp_root(name: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rastr-cli-build-test-{}-{}-{}",
        std::process::id(),
        id,
        name
    ))
}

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
        let root = temp_root(name);
        if root.exists() {
            fs::remove_dir_all(&root)?;
        }
        copy_dir(&demo_dir()?, &root)?;
        let main_yaml = root.join("main.yaml");
        Ok(Self { root, main_yaml })
    }

    fn group_yaml(&self, group: &str) -> PathBuf {
        self.root.join("groups").join(group).join("group.yaml")
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn path_str(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn rastr(args: &[&str]) -> Result<Output, Box<dyn std::error::Error>> {
    Ok(Command::new(env!("CARGO_BIN_EXE_rastr"))
        .args(args)
        .output()?)
}

fn run_ok(args: &[&str]) -> Result<String, Box<dyn std::error::Error>> {
    let output = rastr(args)?;
    if !output.status.success() {
        return Err(format!(
            "`rastr {}` failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(String::from_utf8(output.stdout)?)
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// One parsed `group <name> cache_key <sha> <status>` line: `(name, key, status)`.
type GroupLine = (String, String, String);

/// Parses one `group <name> cache_key <sha> <status>` line.
fn parse_group_line(line: &str) -> Result<GroupLine, Box<dyn std::error::Error>> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 6 || tokens[0] != "group" || tokens[2] != "cache_key" {
        return Err(format!("unexpected group line: `{line}`").into());
    }
    let status = tokens[4..].join(" ");
    if !is_sha256_hex(tokens[3]) {
        return Err(format!("cache key `{}` is not lowercase SHA-256 hex", tokens[3]).into());
    }
    Ok((tokens[1].to_string(), tokens[3].to_string(), status))
}

fn group_lines(stdout: &str) -> Result<Vec<GroupLine>, Box<dyn std::error::Error>> {
    stdout
        .lines()
        .filter(|line| line.starts_with("group "))
        .map(parse_group_line)
        .collect()
}

#[test]
fn build_cli_reports_cold_warm_and_single_touch_cache_states()
-> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("cache-states")?;
    let main = path_str(&project.main_yaml);

    // Cold build: both groups compiled from scratch.
    let cold = run_ok(&["build", &main])?;
    let cold_groups = group_lines(&cold)?;
    assert_eq!(cold_groups.len(), 2);
    assert_eq!(cold_groups[0].0, "group_a");
    assert_eq!(cold_groups[1].0, "group_b");
    assert_eq!(cold_groups[0].2, "cache miss (compiled)");
    assert_eq!(cold_groups[1].2, "cache miss (compiled)");
    let key_a = cold_groups[0].1.clone();
    let key_b = cold_groups[1].1.clone();
    assert!(
        cold.contains("summary groups 2 compiled 2 cached 0 linked_frames 16 frames_compiled 32"),
        "{cold}"
    );
    assert!(cold.ends_with('\n'));

    let cache_dir = project.root.join(".rastr-cache");
    let file_a = cache_dir.join(format!("{key_a}.rseq"));
    let file_b = cache_dir.join(format!("{key_b}.rseq"));
    assert!(file_a.is_file());
    assert!(file_b.is_file());
    let mut entries: Vec<String> = fs::read_dir(&cache_dir)?
        .map(|entry| -> Result<String, Box<dyn std::error::Error>> {
            Ok(entry?.file_name().to_string_lossy().into_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    entries.sort();
    let mut expected_entries = vec![format!("{key_a}.rseq"), format!("{key_b}.rseq")];
    expected_entries.sort();
    assert_eq!(entries, expected_entries);
    let hash_a_before = cache_key(&fs::read(&file_a)?);
    let hash_b_before = cache_key(&fs::read(&file_b)?);

    // Warm rebuild: exact cache hits, cache object bytes unchanged.
    let warm = run_ok(&["build", &main])?;
    let warm_groups = group_lines(&warm)?;
    assert_eq!(warm_groups[0].1, key_a);
    assert_eq!(warm_groups[1].1, key_b);
    assert_eq!(warm_groups[0].2, "cache hit");
    assert_eq!(warm_groups[1].2, "cache hit");
    assert!(
        warm.contains("summary groups 2 compiled 0 cached 2 linked_frames 16 frames_compiled 0"),
        "{warm}"
    );
    assert_eq!(cache_key(&fs::read(&file_a)?), hash_a_before);
    assert_eq!(cache_key(&fs::read(&file_b)?), hash_b_before);

    // Single-touch: edit group_a's YAML, only group_a recompiles.
    let group_a_yaml = project.group_yaml("group_a");
    let text = fs::read_to_string(&group_a_yaml)?;
    fs::write(&group_a_yaml, text.replace("#2a6fdb", "#2a6fd0"))?;
    let touched = run_ok(&["build", &main])?;
    let touched_groups = group_lines(&touched)?;
    assert_eq!(touched_groups[0].0, "group_a");
    assert_eq!(touched_groups[0].2, "cache miss (compiled)");
    assert_ne!(touched_groups[0].1, key_a);
    assert_eq!(touched_groups[1].0, "group_b");
    assert_eq!(touched_groups[1].1, key_b);
    assert_eq!(touched_groups[1].2, "cache hit");
    assert!(
        touched
            .contains("summary groups 2 compiled 1 cached 1 linked_frames 16 frames_compiled 16"),
        "{touched}"
    );
    assert_eq!(cache_key(&fs::read(&file_b)?), hash_b_before);

    // Warm output is byte-deterministic across runs.
    let warm_again = run_ok(&["build", &main])?;
    let warm_again_second = run_ok(&["build", &main])?;
    assert!(warm_again.contains("summary groups 2 compiled 0 cached 2"));
    assert_eq!(warm_again, warm_again_second);
    Ok(())
}

#[test]
fn build_cli_writes_linked_frames_ppm_and_audio() -> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("render")?;
    let main = path_str(&project.main_yaml);
    let out_dir = project.root.join("out");
    let cache_dir = project.root.join("custom-cache");
    let out = run_ok(&[
        "build",
        &main,
        "--out-dir",
        &path_str(&out_dir),
        "--cache-dir",
        &path_str(&cache_dir),
        "--render",
    ])?;
    assert!(out.contains("backend cpu-v2"), "{out}");
    assert!(out.contains("compiled 2 cached 0"), "{out}");

    // Custom cache directory was used; the default project cache was not created.
    assert_eq!(fs::read_dir(&cache_dir)?.count(), 2);
    assert!(!project.root.join(".rastr-cache").exists());

    for frame_index in 0..16_u64 {
        let rbc_path = out_dir.join(format!("frame_{frame_index:06}.rbc"));
        let bytes = fs::read(&rbc_path)?;
        let program = rastr_ir::v2::decode_rbc_v2(&bytes)?;
        assert_eq!(program.header.width, 160);
        assert_eq!(program.header.height, 90);
        assert_eq!(program.header.frame_index, frame_index);
        assert_eq!(program.header.rate.num, 24);
        assert_eq!(program.header.rate.den, 1);
        program.validate()?;
        assert!(matches!(
            program.ops.first(),
            Some(rastr_ir::v2::OpV2::Clear { .. })
        ));

        let ppm_path = out_dir.join(format!("frame_{frame_index:06}.ppm"));
        let ppm = fs::read(&ppm_path)?;
        let prefix = b"P6\n160 90\n255\n";
        assert!(ppm.starts_with(prefix));
        assert_eq!(ppm.len(), prefix.len() + 160 * 90 * 3);
    }
    let audio = fs::read(out_dir.join("audio.wav"))?;
    assert!(audio.starts_with(b"RIFF"));
    assert!(audio.len() > 44);
    assert!(audio[44..].iter().any(|byte| *byte != 0));
    Ok(())
}

#[test]
fn build_cli_stitches_rendered_frames() -> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("stitch")?;
    let main = path_str(&project.main_yaml);
    let out_dir = project.root.join("out");
    let out = run_ok(&[
        "build",
        &main,
        "--out-dir",
        &path_str(&out_dir),
        "--render",
        "--stitch",
    ])?;
    assert!(out.contains("stitched "), "{out}");
    let default_mp4 = out_dir.join("output.mp4");
    assert!(default_mp4.is_file(), "default stitch output must exist");
    let bytes = fs::read(&default_mp4)?;
    assert!(bytes.len() > 1024);
    assert_eq!(&bytes[4..8], b"ftyp");

    // Explicit stitch path form also works.
    let explicit = project.root.join("explicit.mp4");
    let out = run_ok(&[
        "build",
        &main,
        "--out-dir",
        &path_str(&out_dir),
        "--render",
        "--stitch",
        &path_str(&explicit),
    ])?;
    assert!(out.contains(&path_str(&explicit)), "{out}");
    assert!(explicit.is_file());
    Ok(())
}

#[test]
fn build_cli_rejects_invalid_flag_combinations_and_manifests()
-> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("errors")?;
    let main = path_str(&project.main_yaml);

    let output = rastr(&["build", &main, "--render"])?;
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("`--render` requires `--out-dir <dir>`"),
        "{stderr}"
    );

    let output = rastr(&["build", &main, "--stitch"])?;
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("`--stitch` requires `--render`"),
        "{stderr}"
    );

    let out_dir = project.root.join("gpu-out");
    let output = rastr(&["build", &main, "--out-dir", &path_str(&out_dir), "--gpu"])?;
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr)?;
    if cfg!(feature = "gpu") {
        assert!(stderr.contains("`--gpu` requires `--render`"), "{stderr}");
    } else {
        assert!(stderr.contains("gpu` Cargo feature"), "{stderr}");
    }

    // Invalid manifest (unknown root key) fails loudly with an actionable error.
    let base = fs::read_to_string(&project.main_yaml)?;
    fs::write(&project.main_yaml, format!("{base}\nbogus_key: 1\n"))?;
    let output = rastr(&["build", &main])?;
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("rastr: error:"), "{stderr}");
    assert!(stderr.contains("bogus_key"), "{stderr}");

    // Missing manifest path fails loudly.
    let missing = project.root.join("missing.yaml");
    let output = rastr(&["build", &path_str(&missing)])?;
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("missing.yaml"), "{stderr}");
    Ok(())
}
