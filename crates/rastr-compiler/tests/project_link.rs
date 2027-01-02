//! Deterministic integration tests for the TRACK 1 project linker and
//! per-group content-addressed `.rseq` cache.
//!
//! Every test operates on a temporary copy of `examples/project_demo`; the
//! checked-in example is never mutated.

use rastr_compiler::project::{DEFAULT_GROUP_CACHE_DIR, build_project, compute_group_cache_key};
use rastr_ir::v2::{OpV2, PostOpV2, ProgramV2};
use rastr_ir::{Rational, decode_rseq_v2};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempProject {
    root: PathBuf,
    main_yaml: PathBuf,
}

impl TempProject {
    fn new(name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rastr-project-link-{}-{}-{}",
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

    fn group_yaml(&self, group: &str) -> PathBuf {
        self.root.join("groups").join(group).join("group.yaml")
    }

    fn group_asset(&self, group: &str, relative: &str) -> PathBuf {
        self.root.join("groups").join(group).join(relative)
    }

    fn shared_asset(&self) -> PathBuf {
        self.root.join("assets").join("shared_badge.png")
    }

    fn read_main(&self) -> Result<String, Box<dyn std::error::Error>> {
        Ok(fs::read_to_string(&self.main_yaml)?)
    }

    fn write_main(&self, text: &str) -> Result<(), Box<dyn std::error::Error>> {
        fs::write(&self.main_yaml, text)?;
        Ok(())
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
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

fn sha256_file_hex(path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    Ok(out)
}

fn is_lower_hex_sha256(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Independent reference for the expected group timeline placement.
fn expected_local_frame(
    global: u64,
    start_frame: u64,
    range: Option<[u64; 2]>,
    frames: usize,
) -> Option<usize> {
    if let Some([range_start, range_end]) = range {
        if global < range_start || global >= range_end {
            return None;
        }
    }
    let local = global.checked_sub(start_frame)?;
    let index = usize::try_from(local).ok()?;
    if index >= frames {
        return None;
    }
    Some(index)
}

#[test]
fn cold_build_compiles_both_groups_and_writes_cache() -> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("cold")?;
    let build = build_project(&project.main_yaml, None)?;
    let report = &build.report;
    assert_eq!(report.cache_dir, project.root.join(DEFAULT_GROUP_CACHE_DIR));
    assert_eq!(report.groups.len(), 2);
    assert_eq!(report.compiled_groups, 2);
    assert_eq!(report.cached_groups, 0);
    assert_eq!(report.frames_compiled, 32);
    assert_eq!(report.linked_frames, 16);
    let names: Vec<&str> = report
        .groups
        .iter()
        .map(|group| group.name.as_str())
        .collect();
    assert_eq!(names, vec!["group_a", "group_b"]);
    for group in &report.groups {
        assert!(!group.hit);
        assert!(
            is_lower_hex_sha256(&group.cache_key),
            "key `{}`",
            group.cache_key
        );
        assert_eq!(group.frames_compiled, 16);
        assert_eq!(
            group.cache_file,
            report.cache_dir.join(format!("{}.rseq", group.cache_key))
        );
        assert!(group.cache_file.is_file());
        let bytes = fs::read(&group.cache_file)?;
        let container = decode_rseq_v2(&bytes)?;
        assert_eq!(container.frames.len(), 16);
        assert_eq!(container.width, 160);
        assert_eq!(container.height, 90);
        assert_eq!((container.fps_num, container.fps_den), (24, 1));
    }
    // group_a references its own stripe asset plus the shared badge; group_b
    // references only the shared badge.
    assert_eq!(report.groups[0].asset_files, 2);
    assert_eq!(report.groups[1].asset_files, 1);
    // group_a spans all 16 frames; group_b starts at 4 with range [4, 14).
    assert_eq!(report.groups[0].frames_linked, 16);
    assert_eq!(report.groups[1].frames_linked, 10);

    let linked = &build.linked;
    assert_eq!(linked.width, 160);
    assert_eq!(linked.height, 90);
    assert_eq!(linked.fps, Rational { num: 24, den: 1 });
    assert_eq!(linked.frames.len(), 16);
    for (index, program) in linked.frames.iter().enumerate() {
        assert_eq!(program.header.width, 160);
        assert_eq!(program.header.height, 90);
        assert_eq!(program.header.frame_index, index as u64);
        assert_eq!(program.header.rate, linked.fps);
        program.validate_with_pool(&linked.pool)?;
    }
    let wav = linked
        .audio_wav
        .as_ref()
        .ok_or("demo manifest must mix master audio")?;
    assert!(wav.starts_with(b"RIFF"));
    let expected_samples = 16_u64 * 48_000 / 24;
    assert_eq!(wav.len() as u64, 44 + expected_samples * 2 * 2);
    assert!(wav[44..].iter().any(|byte| *byte != 0));
    assert_eq!(
        report
            .cache_dir
            .parent()
            .ok_or("cache dir must live inside the temp project")?,
        project.root
    );
    Ok(())
}

#[test]
fn warm_rebuild_hits_cache_without_recompiling_or_rewriting_objects()
-> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("warm")?;
    let first = build_project(&project.main_yaml, None)?;
    let mut frozen: Vec<(PathBuf, String)> = Vec::new();
    for group in &first.report.groups {
        frozen.push((
            group.cache_file.clone(),
            sha256_file_hex(&group.cache_file)?,
        ));
    }
    let second = build_project(&project.main_yaml, None)?;
    assert_eq!(second.report.compiled_groups, 0);
    assert_eq!(second.report.cached_groups, 2);
    assert_eq!(second.report.frames_compiled, 0);
    assert_eq!(second.report.linked_frames, 16);
    for group in &second.report.groups {
        assert!(group.hit);
        assert_eq!(group.frames_compiled, 0);
        assert_eq!(
            group.frames_linked,
            first
                .report
                .groups
                .iter()
                .find(|previous| previous.name == group.name)
                .map(|previous| previous.frames_linked)
                .ok_or("group missing from first report")?
        );
    }
    for (previous, current) in first.report.groups.iter().zip(second.report.groups.iter()) {
        assert_eq!(previous.name, current.name);
        assert_eq!(previous.cache_key, current.cache_key);
        assert_eq!(previous.cache_file, current.cache_file);
    }
    for (path, before) in &frozen {
        assert_eq!(&sha256_file_hex(path)?, before);
    }
    // Linking is pure: warm and cold builds produce identical IR and pool.
    assert_eq!(first.linked, second.linked);
    Ok(())
}

#[test]
fn editing_group_a_yaml_recompiles_only_group_a() -> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("touch-yaml")?;
    let first = build_project(&project.main_yaml, None)?;
    let group_a_key = first.report.groups[0].cache_key.clone();
    let group_b_key = first.report.groups[1].cache_key.clone();
    let group_b_file = first.report.groups[1].cache_file.clone();
    let group_b_sha = sha256_file_hex(&group_b_file)?;

    let group_a_yaml = project.group_yaml("group_a");
    let text = fs::read_to_string(&group_a_yaml)?;
    assert!(text.contains("#2a6fdb"));
    fs::write(&group_a_yaml, text.replace("#2a6fdb", "#2a6fd0"))?;

    let second = build_project(&project.main_yaml, None)?;
    assert_eq!(second.report.compiled_groups, 1);
    assert_eq!(second.report.cached_groups, 1);
    assert_eq!(second.report.frames_compiled, 16);
    assert!(!second.report.groups[0].hit);
    assert!(second.report.groups[1].hit);
    assert_ne!(second.report.groups[0].cache_key, group_a_key);
    assert_eq!(second.report.groups[1].cache_key, group_b_key);
    assert_eq!(second.report.groups[0].frames_compiled, 16);
    assert_eq!(second.report.groups[1].frames_compiled, 0);
    assert_eq!(second.report.groups[1].frames_linked, 10);
    // group_b's cache object bytes are untouched.
    assert_eq!(sha256_file_hex(&group_b_file)?, group_b_sha);
    assert!(second.report.groups[0].cache_file.is_file());
    assert_ne!(
        second.report.groups[0].cache_file,
        first.report.groups[0].cache_file
    );
    assert_eq!(
        second.report.groups[0].cache_file,
        second
            .report
            .cache_dir
            .join(format!("{}.rseq", second.report.groups[0].cache_key))
    );
    // Content-addressed: the previous group_a object remains addressable.
    assert!(first.report.groups[0].cache_file.is_file());
    Ok(())
}

#[test]
fn editing_group_a_asset_recompiles_only_group_a() -> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("touch-asset")?;
    let first = build_project(&project.main_yaml, None)?;
    let group_b_file = first.report.groups[1].cache_file.clone();
    let group_b_sha = sha256_file_hex(&group_b_file)?;

    // Replace group_a's local stripe.png with different valid PNG bytes
    // (the shared badge image).
    let replacement = fs::read(project.shared_asset())?;
    let stripe = project.group_asset("group_a", "assets/stripe.png");
    assert_ne!(fs::read(&stripe)?, replacement);
    fs::write(&stripe, &replacement)?;

    let second = build_project(&project.main_yaml, None)?;
    assert_eq!(second.report.compiled_groups, 1);
    assert_eq!(second.report.cached_groups, 1);
    assert!(!second.report.groups[0].hit);
    assert!(second.report.groups[1].hit);
    assert_ne!(
        second.report.groups[0].cache_key,
        first.report.groups[0].cache_key
    );
    assert_eq!(
        second.report.groups[1].cache_key,
        first.report.groups[1].cache_key
    );
    assert_eq!(sha256_file_hex(&group_b_file)?, group_b_sha);
    Ok(())
}

#[test]
fn editing_shared_asset_recompiles_both_groups() -> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("touch-shared")?;
    let first = build_project(&project.main_yaml, None)?;
    let stripe = project.group_asset("group_a", "assets/stripe.png");
    fs::copy(&stripe, project.shared_asset())?;

    let second = build_project(&project.main_yaml, None)?;
    assert_eq!(second.report.compiled_groups, 2);
    assert_eq!(second.report.cached_groups, 0);
    assert_ne!(
        second.report.groups[0].cache_key,
        first.report.groups[0].cache_key
    );
    assert_ne!(
        second.report.groups[1].cache_key,
        first.report.groups[1].cache_key
    );
    Ok(())
}

#[test]
fn shared_asset_is_deduplicated_in_linked_pool_and_ops_are_remapped()
-> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("dedup")?;
    let build = build_project(&project.main_yaml, None)?;
    let linked = &build.linked;
    linked.pool.validate()?;

    // Decode each group's cached container and compute the expected unique
    // texture SHAs across both groups.
    let mut containers = Vec::new();
    for group in &build.report.groups {
        let bytes = fs::read(&group.cache_file)?;
        containers.push(decode_rseq_v2(&bytes)?);
    }
    let mut group_a_shas: Vec<[u8; 32]> = containers[0]
        .pool
        .textures
        .iter()
        .map(|texture| texture.sha256)
        .collect();
    let group_b_shas: Vec<[u8; 32]> = containers[1]
        .pool
        .textures
        .iter()
        .map(|texture| texture.sha256)
        .collect();
    // Both groups interned the shared badge asset with identical texture bytes.
    let shared: Vec<[u8; 32]> = group_a_shas
        .iter()
        .copied()
        .filter(|sha| group_b_shas.contains(sha))
        .collect();
    assert_eq!(
        shared.len(),
        1,
        "shared badge texture must be identical across groups"
    );
    let mut expected_union = group_a_shas.clone();
    for sha in &group_b_shas {
        if !expected_union.contains(sha) {
            expected_union.push(*sha);
        }
    }
    assert_eq!(group_a_shas.len(), 3);
    assert_eq!(group_b_shas.len(), 2);
    assert_eq!(expected_union.len(), 4);
    assert_eq!(linked.pool.textures.len(), expected_union.len());
    group_a_shas.sort_unstable();
    let mut linked_shas: Vec<[u8; 32]> = linked
        .pool
        .textures
        .iter()
        .map(|texture| texture.sha256)
        .collect();
    linked_shas.sort_unstable();
    let mut union_sorted = expected_union;
    union_sorted.sort_unstable();
    assert_eq!(linked_shas, union_sorted);
    // The shared content occupies exactly one linked slot.
    assert_eq!(
        linked
            .pool
            .textures
            .iter()
            .filter(|texture| texture.sha256 == shared[0])
            .count(),
        1
    );

    // Remap proof: for every global frame, the linked op stream is
    // [Clear] + per active group [PushTarget, remapped group ops, PopTarget,
    // CompositeTarget{source:1}] + project post ops, and every remapped
    // resource slot carries the same content as the group-local slot.
    let groups = [
        (0_u64, None, 255_u8),
        (4_u64, Some([4_u64, 14_u64]), 191_u8),
    ];
    for (global_frame, program) in linked.frames.iter().enumerate() {
        let global = global_frame as u64;
        let mut cursor = 0_usize;
        let Some(OpV2::Clear { rgb }) = program.ops.get(cursor) else {
            return Err(format!("frame {global}: expected leading Clear").into());
        };
        assert_eq!(*rgb, [0x05, 0x07, 0x0a]);
        cursor += 1;
        let mut active_groups = 0_usize;
        for (group_index, (start_frame, range, opacity)) in groups.iter().enumerate() {
            let container = &containers[group_index];
            let Some(local) =
                expected_local_frame(global, *start_frame, *range, container.frames.len())
            else {
                continue;
            };
            active_groups += 1;
            assert!(matches!(program.ops.get(cursor), Some(OpV2::PushTarget)));
            cursor += 1;
            let group_ops = &container.frames[local].ops;
            for group_op in group_ops {
                let linked_op = program.ops.get(cursor).ok_or(format!(
                    "frame {global}: linked program ran out of ops inside group {group_index}"
                ))?;
                compare_op_content(group_op, linked_op, &containers[group_index], linked)?;
                cursor += 1;
            }
            assert!(matches!(program.ops.get(cursor), Some(OpV2::PopTarget)));
            cursor += 1;
            match program.ops.get(cursor) {
                Some(OpV2::CompositeTarget {
                    source,
                    opacity: linked_opacity,
                    ..
                }) => {
                    assert_eq!(*source, 1);
                    assert_eq!(*linked_opacity, *opacity);
                }
                other => {
                    return Err(format!(
                        "frame {global}: expected CompositeTarget, found {other:?}"
                    )
                    .into());
                }
            }
            cursor += 1;
        }
        if !(4..14).contains(&global) {
            // Frames 0..4 and 14..16 have only group_a active.
            assert_eq!(active_groups, if global < 16 { 1 } else { 0 });
        } else {
            assert_eq!(active_groups, 2);
        }
        // The remaining ops are exactly the project-level display post effects.
        let post_ops = &program.ops[cursor..];
        assert_eq!(post_ops.len(), 1);
        match &post_ops[0] {
            OpV2::PostOp(PostOpV2::HueSaturation {
                hue,
                saturation,
                lightness,
            }) => {
                assert_eq!(*hue, 0.0);
                assert_eq!(*saturation, 1.05);
                assert_eq!(*lightness, 0.0);
            }
            other => {
                return Err(format!("frame {global}: unexpected project post op {other:?}").into());
            }
        }
    }
    Ok(())
}

fn compare_op_content(
    group_op: &OpV2,
    linked_op: &OpV2,
    container: &rastr_ir::SequenceContainerV2,
    linked: &rastr_compiler::LinkedProject,
) -> Result<(), Box<dyn std::error::Error>> {
    match (group_op, linked_op) {
        (OpV2::DrawQuad3D(group_quad), OpV2::DrawQuad3D(linked_quad)) => {
            compare_texture_slot(group_quad.texture, linked_quad.texture, container, linked)?;
            compare_texture_slot(group_quad.mask, linked_quad.mask, container, linked)?;
            let mut expected = group_quad.clone();
            expected.texture = None;
            expected.mask = None;
            let mut actual = linked_quad.clone();
            actual.texture = None;
            actual.mask = None;
            assert_eq!(expected, actual);
            Ok(())
        }
        (group_op, linked_op) => {
            assert_eq!(group_op, linked_op);
            Ok(())
        }
    }
}

fn compare_texture_slot(
    group_slot: Option<u32>,
    linked_slot: Option<u32>,
    container: &rastr_ir::SequenceContainerV2,
    linked: &rastr_compiler::LinkedProject,
) -> Result<(), Box<dyn std::error::Error>> {
    match (group_slot, linked_slot) {
        (None, None) => Ok(()),
        (Some(group_id), Some(linked_id)) => {
            let group_texture = container
                .pool
                .texture(group_id)
                .ok_or(format!("missing group texture slot {group_id}"))?;
            let linked_texture = linked
                .pool
                .texture(linked_id)
                .ok_or(format!("missing linked texture slot {linked_id}"))?;
            assert_eq!(group_texture.sha256, linked_texture.sha256);
            assert_eq!(group_texture.width, linked_texture.width);
            assert_eq!(group_texture.height, linked_texture.height);
            assert_eq!(group_texture.pixels, linked_texture.pixels);
            Ok(())
        }
        other => Err(format!("texture slot remap mismatch: {other:?}").into()),
    }
}

#[test]
fn group_internal_target_stack_is_remapped_by_the_wrapper_target()
-> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("internal-target")?;
    let group_a_yaml = project.group_yaml("group_a");
    let text = fs::read_to_string(&group_a_yaml)?;
    let marker = "    fill: \"#2a6fdb\"\n    corner_radius: 6\n";
    assert!(text.contains(marker));
    // A deferred element effect emits a group-internal target chain:
    // `push_target ... pop_target composite_target{source: 1}`.
    fs::write(
        &group_a_yaml,
        text.replace(
            marker,
            "    fill: \"#2a6fdb\"\n    corner_radius: 6\n    effects:\n      - type: glow\n        threshold: 0.5\n        softness: 0.2\n        radius: 3.0\n        intensity: 0.5\n",
        ),
    )?;
    let build = build_project(&project.main_yaml, None)?;
    let linked = &build.linked;
    let group_a_bytes = fs::read(&build.report.groups[0].cache_file)?;
    let group_a = decode_rseq_v2(&group_a_bytes)?;
    let group_sources: Vec<u32> = group_a.frames[0]
        .ops
        .iter()
        .filter_map(|op| match op {
            OpV2::CompositeTarget { source, .. } => Some(*source),
            _ => None,
        })
        .collect();
    assert_eq!(
        group_sources,
        vec![1],
        "group-local composite must target id 1"
    );
    assert!(
        group_a.frames[0]
            .ops
            .iter()
            .any(|op| matches!(op, OpV2::PushTarget))
    );
    let linked_sources: Vec<u32> = linked.frames[0]
        .ops
        .iter()
        .filter_map(|op| match op {
            OpV2::CompositeTarget { source, .. } => Some(*source),
            _ => None,
        })
        .collect();
    // Group-internal target ids are shifted by the wrapper target id (1); the
    // wrapper's own composite targets id 1.
    assert_eq!(linked_sources, vec![2, 1]);
    let op_count = linked.frames[0].ops.len();
    assert!(matches!(
        linked.frames[0].ops.get(op_count - 2),
        Some(OpV2::CompositeTarget { source: 1, .. })
    ));
    linked.frames[0].validate_with_pool(&linked.pool)?;
    for program in &linked.frames {
        let rgba = rastr_backend::execute_frame_v2_with_validated_pool(program, &linked.pool)?;
        assert_eq!(rgba.len(), 160 * 90 * 4);
        assert!(rgba.chunks_exact(4).all(|pixel| pixel[3] == 255));
    }
    Ok(())
}

#[test]
fn gltf_transitive_assets_are_hashed_into_group_cache_key() -> Result<(), Box<dyn std::error::Error>>
{
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "rastr-project-link-{}-{}-gltf",
        std::process::id(),
        id
    ));
    if root.exists() {
        fs::remove_dir_all(&root)?;
    }
    let assets = root.join("assets");
    fs::create_dir_all(&assets)?;
    let group_yaml = root.join("group.yaml");
    fs::write(
        &group_yaml,
        "canvas: {width: 4, height: 4, fps: 24/1, frames: 1, background: \"#000000\"}\nelements:\n  - id: model\n    shape:\n      type: model3d\n      path: assets/mini.gltf\n",
    )?;
    let gltf = r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"assets/mini.bin","byteLength":4}],"images":[{"uri":"assets/tex.png"}]}"#;
    fs::write(assets.join("mini.gltf"), gltf)?;
    fs::write(assets.join("mini.bin"), [1_u8, 2, 3, 4])?;
    fs::write(assets.join("tex.png"), [9_u8, 8, 7])?;

    let key = compute_group_cache_key(&root, &group_yaml)?;
    assert_eq!(
        key.assets,
        vec![
            "assets/mini.bin".to_string(),
            "assets/mini.gltf".to_string(),
            "assets/tex.png".to_string(),
        ]
    );
    assert!(is_lower_hex_sha256(&key.key));

    // Editing the transitively referenced buffer changes the key.
    fs::write(assets.join("mini.bin"), [1_u8, 2, 3, 5])?;
    let changed_bin = compute_group_cache_key(&root, &group_yaml)?;
    assert_ne!(changed_bin.key, key.key);
    assert_eq!(changed_bin.assets, key.assets);

    // Editing the transitively referenced image changes the key.
    fs::write(assets.join("tex.png"), [9_u8, 8, 6])?;
    let changed_png = compute_group_cache_key(&root, &group_yaml)?;
    assert_ne!(changed_png.key, changed_bin.key);

    // Editing only the raw YAML bytes also changes the key.
    let yaml = fs::read_to_string(&group_yaml)?;
    fs::write(&group_yaml, format!("{yaml}# comment change\n"))?;
    let changed_yaml = compute_group_cache_key(&root, &group_yaml)?;
    assert_ne!(changed_yaml.key, changed_png.key);
    let _ = fs::remove_dir_all(&root);
    Ok(())
}

#[test]
fn corrupt_cache_entry_fails_loudly() -> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("corrupt")?;
    let first = build_project(&project.main_yaml, None)?;
    let cache_file = first.report.groups[0].cache_file.clone();
    fs::write(&cache_file, b"not an rseq container")?;
    let error = build_project(&project.main_yaml, None)
        .err()
        .ok_or("corrupt cache entry must fail loudly")?;
    let message = error.to_string();
    assert!(message.contains("could not be decoded"), "{message}");
    assert!(message.contains("group_a"), "{message}");
    Ok(())
}

#[test]
fn invalid_manifest_yaml_fails_loudly() -> Result<(), Box<dyn std::error::Error>> {
    // Unknown root key.
    let project = TempProject::new("invalid-unknown")?;
    let base = project.read_main()?;
    project.write_main(&format!("{base}\nbogus_key: 1\n"))?;
    let error = build_project(&project.main_yaml, None)
        .err()
        .ok_or("unknown root key must fail")?;
    let message = error.to_string();
    assert!(message.contains("manifest"), "{message}");
    assert!(message.contains("bogus_key"), "{message}");
    Ok(())
}

#[test]
fn invalid_manifest_values_fail_loudly() -> Result<(), Box<dyn std::error::Error>> {
    let cases: Vec<(&str, &str, &str, &str)> = vec![
        ("opacity-high", "opacity: 0.75", "opacity: 1.5", "opacity"),
        (
            "opacity-negative",
            "opacity: 0.75",
            "opacity: -0.1",
            "opacity",
        ),
        (
            "range-inverted",
            "range: [4, 14]",
            "range: [14, 4]",
            "range",
        ),
        (
            "range-out-of-bounds",
            "range: [4, 14]",
            "range: [4, 40]",
            "exceeds",
        ),
        (
            "start-frame-out-of-range",
            "start_frame: 4",
            "start_frame: 16",
            "start_frame",
        ),
        (
            "duplicate-group-name",
            "name: group_b",
            "name: group_a",
            "duplicate group name",
        ),
        (
            "missing-group-path",
            "path: groups/group_b/group.yaml",
            "path: groups/missing",
            "does not exist",
        ),
        ("invalid-blend", "blend: normal", "blend: bogus", "blend"),
        ("invalid-fps", "fps: 24/1", "fps: 24/0", "denominator"),
        (
            "invalid-background",
            "background: \"#05070a\"",
            "background: \"blue\"",
            "invalid color",
        ),
    ];
    for (label, from, to, expected) in cases {
        let project = TempProject::new(label)?;
        let base = project.read_main()?;
        assert!(base.contains(from), "{label}: fixture missing `{from}`");
        project.write_main(&base.replacen(from, to, 1))?;
        let error = build_project(&project.main_yaml, None)
            .err()
            .ok_or_else(|| format!("{label}: invalid manifest must fail"))?;
        let message = error.to_string();
        assert!(
            message.contains(expected),
            "{label}: expected `{expected}` in error, got: {message}"
        );
    }
    Ok(())
}

#[test]
fn inconsistent_group_scenes_and_linear_post_effects_fail_loudly()
-> Result<(), Box<dyn std::error::Error>> {
    // Group canvas width mismatch.
    let project = TempProject::new("group-width")?;
    let group_b = project.group_yaml("group_b");
    let text = fs::read_to_string(&group_b)?;
    fs::write(&group_b, text.replace("width: 160", "width: 161"))?;
    let error = build_project(&project.main_yaml, None)
        .err()
        .ok_or("group canvas mismatch must fail")?;
    let message = error.to_string();
    assert!(message.contains("group_b"), "{message}");
    assert!(
        message.contains("does not match manifest canvas"),
        "{message}"
    );

    // Group fps mismatch.
    let project = TempProject::new("group-fps")?;
    let group_b = project.group_yaml("group_b");
    let text = fs::read_to_string(&group_b)?;
    fs::write(&group_b, text.replace("fps: 24/1", "fps: 30/1"))?;
    let error = build_project(&project.main_yaml, None)
        .err()
        .ok_or("group fps mismatch must fail")?;
    let message = error.to_string();
    assert!(message.contains("group_b"), "{message}");
    assert!(
        message.contains("fps 30/1 does not match manifest fps 24/1"),
        "{message}"
    );

    // Group-level audio is rejected explicitly.
    let project = TempProject::new("group-audio")?;
    let group_b = project.group_yaml("group_b");
    let text = fs::read_to_string(&group_b)?;
    fs::write(
        &group_b,
        format!(
            "{text}audio:\n  - range: [0, 16]\n    source:\n      type: sine\n      freq_hz: 220.0\n"
        ),
    )?;
    let error = build_project(&project.main_yaml, None)
        .err()
        .ok_or("group audio must be rejected")?;
    let message = error.to_string();
    assert!(message.contains("group_b"), "{message}");
    assert!(message.contains("audio"), "{message}");

    // Linearly-HDR-only project post effect is rejected with an explicit error.
    let project = TempProject::new("linear-post")?;
    let base = project.read_main()?;
    let replaced = base.replace(
        "  - type: hue_saturation\n    hue: 0.0\n    saturation: 1.05\n    lightness: 0.0",
        "  - type: primary_grade\n    lift: [0.0, 0.0, 0.0]\n    gamma: [1.0, 1.0, 1.0]\n    gain: [1.0, 1.0, 1.0]\n    offset: [0.0, 0.0, 0.0]",
    );
    assert_ne!(replaced, base);
    project.write_main(&replaced)?;
    let error = build_project(&project.main_yaml, None)
        .err()
        .ok_or("linear-HDR post effect must be rejected")?;
    let message = error.to_string();
    assert!(message.contains("post_effects[0]"), "{message}");
    assert!(message.contains("linearly-HDR-only"), "{message}");
    Ok(())
}

#[test]
fn linked_frames_render_and_differ_when_groups_enter_and_leave()
-> Result<(), Box<dyn std::error::Error>> {
    let project = TempProject::new("render-diff")?;
    let build = build_project(&project.main_yaml, None)?;
    let linked = &build.linked;
    let mut rendered: Vec<Vec<u8>> = Vec::new();
    for program in &linked.frames {
        rendered.push(rastr_backend::execute_frame_v2_with_validated_pool(
            program,
            &linked.pool,
        )?);
    }
    assert_eq!(rendered.len(), 16);
    // Frame 0 has only group_a; frame 8 has group_a + group_b; frame 14 only
    // group_a again (group_b range ends at 14).
    assert_ne!(rendered[0], rendered[8]);
    assert_ne!(rendered[4], rendered[8]);
    // Frame 0 and frame 15 differ because the group contents animate.
    assert_ne!(rendered[0], rendered[15]);
    for frame in &rendered {
        assert_eq!(frame.len(), 160 * 90 * 4);
        // Every frame is opaque after compositing.
        assert!(frame.chunks_exact(4).all(|pixel| pixel[3] == 255));
    }
    // Program headers survive frame-level round trip.
    for (index, program) in linked.frames.iter().enumerate() {
        let bytes = rastr_ir::v2::encode_rbc_v2(program)?;
        let decoded = rastr_ir::v2::decode_rbc_v2(&bytes)?;
        assert_eq!(&decoded, program);
        assert_eq!(decoded.header.frame_index, index as u64);
        validate_program_shape(&decoded)?;
    }
    Ok(())
}

fn validate_program_shape(program: &ProgramV2) -> Result<(), Box<dyn std::error::Error>> {
    program.validate()?;
    assert!(matches!(program.ops.first(), Some(OpV2::Clear { .. })));
    Ok(())
}
