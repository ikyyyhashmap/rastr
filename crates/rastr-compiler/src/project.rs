//! Multi-file project linker: strict `main.yaml` manifest parsing, per-group
//! content-addressed `.rseq` cache invalidation, and IR v0.2 linking.
//!
//! A project is a root `main.yaml` manifest plus an ordered list of groups.
//! Each group is a normal self-contained scene (`group.yaml`) compiled at
//! local frames `0..N` into a canonical `.rseq` v2 container stored as
//! `<cache_dir>/<sha256>.rseq`.
//!
//! The cache key is the SHA-256 of a versioned domain separator, the raw
//! `group.yaml` bytes, and every referenced external asset file (YAML string
//! scalars resolving to existing regular files, plus transitive `.gltf`
//! `buffers[].uri` / `images[].uri` references), hashed over sorted
//! group-relative paths and file bytes. Editing a group's YAML or any asset it
//! references changes only that group's key.
//!
//! Linking is pure and lives entirely in this crate: each group's cached
//! container is loaded (or compiled on a miss), every group resource pool is
//! merged into one deduplicated [`ResourcePoolV2`], all local resource ids in
//! every [`OpV2`] are remapped, and each active group frame is wrapped in a
//! fresh render target (`PushTarget` / group ops / `PopTarget` /
//! `CompositeTarget`) at its declared timeline placement. The backend remains
//! a dumb executor with zero knowledge of project folders, groups, or
//! `main.yaml`.
//!
//! # `main.yaml` manifest schema
//!
//! All keys are strict (`deny_unknown_fields`); unknown keys, wrong types,
//! out-of-range values, and inconsistent group scenes fail loudly.
//!
//! ```yaml
//! canvas:            # required; group canvases must match width/height/fps
//!   width: 160       # > 0
//!   height: 90       # > 0
//!   fps: 24/1        # strict `num/den`
//!   frames: 16       # > 0 global timeline frame count
//!   background: "#05070a"
//! groups:            # required, non-empty; composited in declaration order
//!   - name: group_a  # optional; defaults to directory or YAML file stem
//!     path: groups/group_a      # directory containing `group.yaml`, or a YAML file
//!     start_frame: 0            # global frame at which local frame 0 plays (< frames)
//!     range: [4, 14]            # optional global [start, end) active window (start < end <= frames)
//!     blend: normal             # optional: normal|multiply|screen|add|overlay|difference
//!     opacity: 0.75             # optional finite value within [0, 1]
//! post_effects: [...]           # optional display-space EffectSpec list (no linear-HDR ops)
//! audio: [...]                  # optional master rastr_audio AudioClipSpec list
//! fx: [...]                     # optional master AudioFx chain (aliases: audio_fx, master_fx)
//! ```
//!
//! Each group plays at local frame `global - start_frame` while
//! `0 <= global - start_frame < group_frames` and, when `range` is present,
//! while `range[0] <= global < range[1]`; outside that window the group is
//! skipped for that global frame. Group scenes declaring their own `audio` or
//! `fx` are rejected: master audio is declared only in `main.yaml`.

use crate::effects::{BlendMode, EffectSpec};
use crate::emit_v2::{V2SceneCompiler, effect_to_linked_post_op};
use crate::lower::compile_scene_with_base_dir;
use crate::spec::{CompileError, NormalizedScene};
use rastr_audio::{AudioClip, AudioClipSpec, AudioFormat, AudioFx};
use rastr_ir::v2::{
    BlendMode as BlendModeV2, MatteMode, OpV2, PostOpV2, ProgramV2, ResourcePoolV2,
};
use rastr_ir::{
    FrameHeader, IrError, Rational, SequenceContainerV2, decode_rseq_v2, encode_rseq_v2,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use thiserror::Error;

/// Default per-project group cache directory name, relative to the directory
/// containing `main.yaml`.
pub const DEFAULT_GROUP_CACHE_DIR: &str = ".rastr-cache";

/// Versioned domain separator mixed into every group cache key.
const CACHE_KEY_DOMAIN: &str = "rastr-project-group-cache-v1";

/// Render-target id of the wrapper pushed around each group frame.
///
/// Groups are wrapped at stack depth 0, so the wrapper target is always id 1
/// and every group-internal target id is shifted by this offset.
const LINKED_WRAPPER_TARGET_ID: u32 = 1;

/// Errors produced by manifest parsing, group caching, and project linking.
#[derive(Debug, Error)]
pub enum ProjectError {
    /// A filesystem operation failed.
    #[error("i/o error for `{path}`: {source}")]
    Io {
        /// Path involved in the failed operation.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// `main.yaml` could not be parsed as a project manifest.
    #[error("manifest `{path}`: {message}")]
    Manifest {
        /// Manifest path.
        path: PathBuf,
        /// Parser error description.
        message: String,
    },
    /// `main.yaml` parsed but violates a semantic manifest rule.
    #[error("manifest `{path}`: {message}")]
    InvalidManifest {
        /// Manifest path.
        path: PathBuf,
        /// Actionable description.
        message: String,
    },
    /// A group YAML document could not be parsed as YAML for cache key
    /// extraction.
    #[error("group yaml `{path}`: {message}")]
    GroupYaml {
        /// Group YAML path.
        path: PathBuf,
        /// Parser error description.
        message: String,
    },
    /// A referenced asset file could not be read or parsed.
    #[error("asset `{path}`: {message}")]
    Asset {
        /// Asset path.
        path: PathBuf,
        /// Actionable description.
        message: String,
    },
    /// Cache key hashing failed (for example a length that does not fit u64).
    #[error("cache key hashing failed: {message}")]
    Hash {
        /// Actionable description.
        message: String,
    },
    /// A group scene violates a project consistency rule.
    #[error("group `{name}` ({path}): {message}")]
    InvalidGroup {
        /// Group name.
        name: String,
        /// Group YAML path.
        path: PathBuf,
        /// Actionable description.
        message: String,
    },
    /// A group scene failed to compile.
    #[error("group `{name}` ({path}) failed to compile: {source}")]
    Compile {
        /// Group name.
        name: String,
        /// Group YAML path.
        path: PathBuf,
        /// Underlying compiler error.
        #[source]
        source: Box<CompileError>,
    },
    /// A compiled group failed to encode into `.rseq` v2.
    #[error("group `{name}` ({path}) failed to encode `.rseq` v2: {source}")]
    Encode {
        /// Group name.
        name: String,
        /// Group YAML path.
        path: PathBuf,
        /// Underlying IR error.
        #[source]
        source: IrError,
    },
    /// A cached group `.rseq` file failed to decode.
    #[error("group `{name}` cache entry `{path}` could not be decoded: {source}")]
    Decode {
        /// Group name.
        name: String,
        /// Cache entry path.
        path: PathBuf,
        /// Underlying IR error.
        #[source]
        source: IrError,
    },
    /// A `main.yaml` `post_effects` entry is invalid or unsupported at project
    /// level.
    #[error("manifest `{path}` post_effects[{index}]: {message}")]
    PostEffect {
        /// Manifest path.
        path: PathBuf,
        /// Zero-based index in `post_effects`.
        index: usize,
        /// Actionable description.
        message: String,
    },
    /// Master audio declared in `main.yaml` failed validation or mixing.
    #[error("manifest `{path}` audio: {message}")]
    Audio {
        /// Manifest path.
        path: PathBuf,
        /// Actionable description.
        message: String,
    },
    /// Merging group resource pools failed.
    #[error("resource pool link error: {message}")]
    Pool {
        /// Actionable description.
        message: String,
    },
    /// Linking a group frame into a project frame failed.
    #[error("group `{name}` link error: {message}")]
    LinkGroup {
        /// Group name.
        name: String,
        /// Actionable description.
        message: String,
    },
    /// The linked frame program failed IR validation.
    #[error("linked frame {frame}: {source}")]
    LinkFrame {
        /// Global frame index.
        frame: u64,
        /// Underlying IR error.
        #[source]
        source: IrError,
    },
}

/// Content-addressed cache key for one group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupCacheKey {
    /// Lowercase hex SHA-256 cache key (also the `.rseq` file stem).
    pub key: String,
    /// Sorted referenced asset paths relative to the group directory.
    pub assets: Vec<String>,
}

/// Per-group build status reported by [`build_project`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupBuildStatus {
    /// Group name (manifest `name` or derived from the group path).
    pub name: String,
    /// Absolute path of the group YAML file.
    pub group_yaml: PathBuf,
    /// Content-addressed SHA-256 cache key (lowercase hex).
    pub cache_key: String,
    /// Cache object file (`<cache_dir>/<cache_key>.rseq`).
    pub cache_file: PathBuf,
    /// True when the cached `.rseq` existed and was reused without
    /// recompiling the group.
    pub hit: bool,
    /// Number of group frames compiled during this build.
    pub frames_compiled: u64,
    /// Number of global linked frames this group contributed to.
    pub frames_linked: u64,
    /// Number of external asset files hashed into the cache key.
    pub asset_files: usize,
}

/// Deterministic build report returned alongside the linked project.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildReport {
    /// Absolute cache directory in effect for this build.
    pub cache_dir: PathBuf,
    /// Per-group status in manifest declaration order.
    pub groups: Vec<GroupBuildStatus>,
    /// Number of groups compiled from scratch (cache misses).
    pub compiled_groups: usize,
    /// Number of groups served from the cache (cache hits).
    pub cached_groups: usize,
    /// Total group frames compiled across all misses.
    pub frames_compiled: u64,
    /// Number of global linked frames produced.
    pub linked_frames: usize,
}

/// Linked project output: per-frame IR v0.2 programs sharing one resource pool.
#[derive(Debug, Clone, PartialEq)]
pub struct LinkedProject {
    /// Canvas width from `main.yaml`.
    pub width: u32,
    /// Canvas height from `main.yaml`.
    pub height: u32,
    /// Rational frame rate from `main.yaml`.
    pub fps: Rational,
    /// Linked per-frame programs in global frame order.
    pub frames: Vec<ProgramV2>,
    /// Deduplicated shared resource pool referenced by every linked frame.
    pub pool: ResourcePoolV2,
    /// Optional master audio WAV bytes mixed from `main.yaml` `audio`/`fx`.
    pub audio_wav: Option<Vec<u8>>,
}

/// Result of [`build_project`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectBuild {
    /// Linked project frames, shared pool, and optional master audio.
    pub linked: LinkedProject,
    /// Deterministic per-group build status and compile counts.
    pub report: BuildReport,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectManifest {
    canvas: ManifestCanvas,
    groups: Vec<ManifestGroupSpec>,
    #[serde(default)]
    post_effects: Vec<EffectSpec>,
    #[serde(default)]
    audio: Vec<AudioClipSpec>,
    #[serde(default, alias = "audio_fx", alias = "master_fx")]
    fx: Vec<AudioFx>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestCanvas {
    width: u32,
    height: u32,
    fps: String,
    frames: u64,
    background: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestGroupSpec {
    #[serde(default)]
    name: Option<String>,
    path: String,
    #[serde(default)]
    start_frame: u64,
    #[serde(default)]
    range: Option<[u64; 2]>,
    #[serde(default)]
    blend: Option<BlendMode>,
    #[serde(default)]
    opacity: Option<f64>,
}

struct NormalizedGroup {
    name: String,
    yaml_path: PathBuf,
    dir: PathBuf,
    start_frame: u64,
    range: Option<[u64; 2]>,
    blend: BlendModeV2,
    opacity: u8,
}

struct NormalizedManifest {
    width: u32,
    height: u32,
    fps: Rational,
    frames: u64,
    background: [u8; 3],
    groups: Vec<NormalizedGroup>,
    post_ops: Vec<PostOpV2>,
    audio_wav: Option<Vec<u8>>,
}

/// Per-category local-to-linked slot remaps for one group resource pool.
#[derive(Default)]
struct CategoryRemaps {
    textures: Vec<u32>,
    environments: Vec<u32>,
    meshes: Vec<u32>,
    luts: Vec<u32>,
    curves: Vec<u32>,
    shaders: Vec<u32>,
    paths: Vec<u32>,
    hue_curves: Vec<u32>,
    instances: Vec<u32>,
}

/// Computes the strict content-addressed cache key for one group.
///
/// Hashes the cache-key domain separator, the raw `group_yaml_path` bytes, and
/// every referenced external asset (sorted group-relative path and file bytes).
pub fn compute_group_cache_key(
    group_dir: &Path,
    group_yaml_path: &Path,
) -> Result<GroupCacheKey, ProjectError> {
    let group_dir_abs = absolute_normalized(group_dir)?;
    let yaml_bytes = fs::read(group_yaml_path).map_err(|source| ProjectError::Io {
        path: group_yaml_path.to_path_buf(),
        source,
    })?;
    let yaml_text = std::str::from_utf8(&yaml_bytes).map_err(|error| ProjectError::GroupYaml {
        path: group_yaml_path.to_path_buf(),
        message: format!("group yaml is not valid UTF-8: {error}"),
    })?;
    let value: serde_yaml_ng::Value =
        serde_yaml_ng::from_str(yaml_text).map_err(|error| ProjectError::GroupYaml {
            path: group_yaml_path.to_path_buf(),
            message: format!("invalid YAML: {error}"),
        })?;

    let mut strings = Vec::new();
    collect_yaml_strings(&value, &mut strings);
    let mut seen: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut queue: VecDeque<PathBuf> = VecDeque::new();
    for raw in &strings {
        consider_asset_candidate(raw, &group_dir_abs, &mut seen, &mut queue)?;
    }
    // Follow `.gltf` JSON `buffers[].uri` and `images[].uri` references
    // transitively (resolved against the group base directory, matching the
    // compiler's glTF loader).
    while let Some(asset_path) = queue.pop_front() {
        let is_gltf = asset_path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("gltf"));
        if !is_gltf {
            continue;
        }
        let bytes = fs::read(&asset_path).map_err(|source| ProjectError::Io {
            path: asset_path.clone(),
            source,
        })?;
        let json: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|error| ProjectError::Asset {
                path: asset_path.clone(),
                message: format!("invalid glTF JSON: {error}"),
            })?;
        for section in ["buffers", "images"] {
            let Some(entries) = json.get(section).and_then(serde_json::Value::as_array) else {
                continue;
            };
            for entry in entries {
                let Some(uri) = entry.get("uri").and_then(serde_json::Value::as_str) else {
                    continue;
                };
                if uri.starts_with("data:") || uri.contains("://") {
                    continue;
                }
                consider_asset_candidate(uri, &group_dir_abs, &mut seen, &mut queue)?;
            }
        }
    }

    let mut hasher = Sha256::new();
    hasher.update(CACHE_KEY_DOMAIN.as_bytes());
    hasher.update([0_u8]);
    hasher.update(length_prefix(yaml_bytes.len(), "group yaml length")?);
    hasher.update(&yaml_bytes);
    hasher.update(length_prefix(seen.len(), "asset count")?);
    let mut assets = Vec::with_capacity(seen.len());
    for (relative, absolute) in &seen {
        let bytes = fs::read(absolute).map_err(|source| ProjectError::Io {
            path: absolute.clone(),
            source,
        })?;
        hasher.update(length_prefix(relative.len(), "asset path length")?);
        hasher.update(relative.as_bytes());
        hasher.update(length_prefix(bytes.len(), "asset byte length")?);
        hasher.update(&bytes);
        assets.push(relative.clone());
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Ok(GroupCacheKey {
        key: hex_lower(&digest),
        assets,
    })
}

/// Builds a multi-file project: compiles or reuses each group's cached `.rseq`
/// object, merges and remaps resource pools, and links every global frame.
///
/// `cache_dir` defaults to `<manifest_dir>/.rastr-cache` when `None`.
pub fn build_project(
    manifest_path: &Path,
    cache_dir: Option<&Path>,
) -> Result<ProjectBuild, ProjectError> {
    let manifest_abs = absolute_normalized(manifest_path)?;
    let manifest_dir = manifest_abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let manifest_text = fs::read_to_string(&manifest_abs).map_err(|source| ProjectError::Io {
        path: manifest_abs.clone(),
        source,
    })?;
    let manifest: ProjectManifest =
        serde_yaml_ng::from_str(&manifest_text).map_err(|error| ProjectError::Manifest {
            path: manifest_abs.clone(),
            message: error.to_string(),
        })?;
    let normalized = normalize_manifest(&manifest, &manifest_abs, &manifest_dir)?;

    let cache_root = match cache_dir {
        Some(path) => absolute_normalized(path)?,
        None => manifest_dir.join(DEFAULT_GROUP_CACHE_DIR),
    };
    fs::create_dir_all(&cache_root).map_err(|source| ProjectError::Io {
        path: cache_root.clone(),
        source,
    })?;

    let mut statuses: Vec<GroupBuildStatus> = Vec::with_capacity(normalized.groups.len());
    let mut containers: Vec<SequenceContainerV2> = Vec::with_capacity(normalized.groups.len());
    for group in &normalized.groups {
        let cache_key = compute_group_cache_key(&group.dir, &group.yaml_path)?;
        let cache_file = cache_root.join(format!("{}.rseq", cache_key.key));
        let (container, hit, frames_compiled) =
            load_or_compile_group(group, &normalized, &cache_file)?;
        statuses.push(GroupBuildStatus {
            name: group.name.clone(),
            group_yaml: group.yaml_path.clone(),
            cache_file,
            cache_key: cache_key.key,
            hit,
            frames_compiled,
            frames_linked: 0,
            asset_files: cache_key.assets.len(),
        });
        containers.push(container);
    }

    let (pool, remaps) = merge_pools(&normalized.groups, &containers)?;
    let frame_capacity = usize::try_from(normalized.frames).unwrap_or(0);
    let mut frames: Vec<ProgramV2> = Vec::with_capacity(frame_capacity);
    let mut linked_counts: Vec<u64> = vec![0; normalized.groups.len()];
    for global_frame in 0..normalized.frames {
        let mut ops: Vec<OpV2> = vec![OpV2::Clear {
            rgb: normalized.background,
        }];
        for (group_index, ((group, container), maps)) in normalized
            .groups
            .iter()
            .zip(containers.iter())
            .zip(remaps.iter())
            .enumerate()
        {
            let Some(local_index) = local_frame_index(global_frame, group, container.frames.len())
            else {
                continue;
            };
            ops.push(OpV2::PushTarget);
            for op in &container.frames[local_index].ops {
                ops.push(remap_op(op, maps, &group.name)?);
            }
            ops.push(OpV2::PopTarget);
            ops.push(OpV2::CompositeTarget {
                source: LINKED_WRAPPER_TARGET_ID,
                blend: group.blend,
                opacity: group.opacity,
                matte: MatteMode::Alpha,
            });
            linked_counts[group_index] += 1;
        }
        for post_op in &normalized.post_ops {
            ops.push(OpV2::PostOp(post_op.clone()));
        }
        let program = ProgramV2 {
            header: FrameHeader {
                width: normalized.width,
                height: normalized.height,
                frame_index: global_frame,
                rate: normalized.fps,
            },
            ops,
        };
        program
            .validate_with_pool(&pool)
            .map_err(|source| ProjectError::LinkFrame {
                frame: global_frame,
                source,
            })?;
        frames.push(program);
    }
    for (status, linked) in statuses.iter_mut().zip(linked_counts) {
        status.frames_linked = linked;
    }

    let compiled_groups = statuses.iter().filter(|status| !status.hit).count();
    let cached_groups = statuses.iter().filter(|status| status.hit).count();
    let frames_compiled = statuses
        .iter()
        .try_fold(0_u64, |total, status| {
            total.checked_add(status.frames_compiled)
        })
        .ok_or_else(|| ProjectError::Hash {
            message: "compiled frame count overflowed u64".to_string(),
        })?;
    let linked_frames = frames.len();
    let report = BuildReport {
        cache_dir: cache_root,
        groups: statuses,
        compiled_groups,
        cached_groups,
        frames_compiled,
        linked_frames,
    };
    Ok(ProjectBuild {
        linked: LinkedProject {
            width: normalized.width,
            height: normalized.height,
            fps: normalized.fps,
            frames,
            pool,
            audio_wav: normalized.audio_wav,
        },
        report,
    })
}

fn normalize_manifest(
    manifest: &ProjectManifest,
    manifest_abs: &Path,
    manifest_dir: &Path,
) -> Result<NormalizedManifest, ProjectError> {
    let invalid = |message: String| ProjectError::InvalidManifest {
        path: manifest_abs.to_path_buf(),
        message,
    };
    if manifest.canvas.width == 0 || manifest.canvas.height == 0 {
        return Err(invalid(format!(
            "canvas width and height must be non-zero, found {}x{}",
            manifest.canvas.width, manifest.canvas.height
        )));
    }
    if manifest.canvas.frames == 0 {
        return Err(invalid("canvas `frames` must be > 0".to_string()));
    }
    let fps = parse_rational_fps(&manifest.canvas.fps).map_err(&invalid)?;
    let background = crate::spec::parse_color("canvas.background", &manifest.canvas.background)
        .map_err(|error| invalid(error.to_string()))?;
    if manifest.groups.is_empty() {
        return Err(invalid(
            "`groups` must declare at least one group".to_string(),
        ));
    }
    let mut names = BTreeSet::new();
    let mut groups = Vec::with_capacity(manifest.groups.len());
    for (index, spec) in manifest.groups.iter().enumerate() {
        let group = normalize_group_spec(
            index,
            spec,
            manifest_abs,
            manifest_dir,
            manifest.canvas.frames,
        )?;
        if !names.insert(group.name.clone()) {
            return Err(invalid(format!(
                "groups[{index}]: duplicate group name `{}`",
                group.name
            )));
        }
        groups.push(group);
    }
    let post_ops = normalize_project_post_effects(&manifest.post_effects, manifest_abs)?;
    let audio_wav = mix_master_audio(manifest, manifest_abs, manifest_dir, fps)?;
    Ok(NormalizedManifest {
        width: manifest.canvas.width,
        height: manifest.canvas.height,
        fps,
        frames: manifest.canvas.frames,
        background: background.0,
        groups,
        post_ops,
        audio_wav,
    })
}

fn normalize_group_spec(
    index: usize,
    spec: &ManifestGroupSpec,
    manifest_abs: &Path,
    manifest_dir: &Path,
    manifest_frames: u64,
) -> Result<NormalizedGroup, ProjectError> {
    let invalid = |message: String| ProjectError::InvalidManifest {
        path: manifest_abs.to_path_buf(),
        message: format!("groups[{index}]: {message}"),
    };
    if spec.path.trim().is_empty() {
        return Err(invalid(
            "`path` must be a non-empty group directory or group YAML path".to_string(),
        ));
    }
    let requested = Path::new(&spec.path);
    let resolved = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        manifest_dir.join(requested)
    };
    let resolved_abs = absolute_normalized(&resolved)?;
    let (yaml_path, dir, default_stem) = if resolved_abs.is_dir() {
        let yaml = resolved_abs.join("group.yaml");
        if !yaml.is_file() {
            return Err(invalid(format!(
                "group directory `{}` has no `group.yaml`",
                resolved_abs.display()
            )));
        }
        let stem = resolved_abs
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_string);
        (yaml, resolved_abs.clone(), stem)
    } else if resolved_abs.is_file() {
        let dir = resolved_abs
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = resolved_abs
            .file_stem()
            .and_then(|name| name.to_str())
            .map(str::to_string);
        (resolved_abs.clone(), dir, stem)
    } else {
        return Err(invalid(format!(
            "group path `{}` does not exist (resolved to `{}`)",
            spec.path,
            resolved_abs.display()
        )));
    };
    let name = match &spec.name {
        Some(name) if !name.trim().is_empty() => name.clone(),
        Some(_) => return Err(invalid("`name` must not be empty".to_string())),
        None => default_stem
            .filter(|stem| !stem.is_empty())
            .ok_or_else(|| {
                invalid(format!(
                    "cannot derive a group name from `{}`; set `name` explicitly",
                    spec.path
                ))
            })?,
    };
    if spec.start_frame >= manifest_frames {
        return Err(invalid(format!(
            "`start_frame` {} must be less than manifest canvas frames {manifest_frames}",
            spec.start_frame
        )));
    }
    if let Some([start, end]) = spec.range {
        if start >= end {
            return Err(invalid(format!(
                "`range` [{start}, {end}) must have start < end"
            )));
        }
        if end > manifest_frames {
            return Err(invalid(format!(
                "`range` end {end} exceeds manifest canvas frames {manifest_frames}"
            )));
        }
    }
    let opacity = match spec.opacity {
        None => 255,
        Some(value) => {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(invalid(format!(
                    "`opacity` must be a finite number within [0, 1], found {value}"
                )));
            }
            (value * 255.0).round() as u8
        }
    };
    let blend = match spec.blend.unwrap_or(BlendMode::Normal) {
        BlendMode::Normal => BlendModeV2::SrcOver,
        BlendMode::Multiply => BlendModeV2::Multiply,
        BlendMode::Screen => BlendModeV2::Screen,
        BlendMode::Add => BlendModeV2::Add,
        BlendMode::Overlay => BlendModeV2::Overlay,
        BlendMode::Difference => BlendModeV2::Difference,
    };
    Ok(NormalizedGroup {
        name,
        yaml_path,
        dir,
        start_frame: spec.start_frame,
        range: spec.range,
        blend,
        opacity,
    })
}

fn normalize_project_post_effects(
    effects: &[EffectSpec],
    manifest_abs: &Path,
) -> Result<Vec<PostOpV2>, ProjectError> {
    let mut ops = Vec::with_capacity(effects.len());
    for (index, effect) in effects.iter().enumerate() {
        let map_err = |message: String| ProjectError::PostEffect {
            path: manifest_abs.to_path_buf(),
            index,
            message,
        };
        effect
            .validate("<post_effects>")
            .map_err(|error| map_err(error.to_string()))?;
        ops.push(linked_display_post_op(effect).map_err(map_err)?);
    }
    Ok(ops)
}

fn linked_display_post_op(effect: &EffectSpec) -> Result<PostOpV2, String> {
    match effect {
        EffectSpec::PrimaryGrade { .. } | EffectSpec::Lut3D { .. } | EffectSpec::Curves { .. } => {
            Err(format!(
                "linearly-HDR-only effect `{}` is rejected in project `post_effects`; declare only display-space effects here and apply linear grading inside a group scene",
                effect_kind_token(effect)
            ))
        }
        EffectSpec::CustomShader { .. } => Err(
            "`custom_shader` requires the linear-HDR camera pipeline and is not supported in project `post_effects`".to_string(),
        ),
        other => effect_to_linked_post_op(other).map_err(|error| error.to_string()),
    }
}

fn effect_kind_token(effect: &EffectSpec) -> &'static str {
    match effect {
        EffectSpec::PrimaryGrade { .. } => "primary_grade",
        EffectSpec::Lut3D { .. } => "lut3d",
        EffectSpec::Curves { .. } => "curves",
        _ => "unknown",
    }
}

fn mix_master_audio(
    manifest: &ProjectManifest,
    manifest_abs: &Path,
    manifest_dir: &Path,
    fps: Rational,
) -> Result<Option<Vec<u8>>, ProjectError> {
    let format = AudioFormat::default();
    let audio_error = |message: String| ProjectError::Audio {
        path: manifest_abs.to_path_buf(),
        message,
    };
    if manifest.audio.is_empty() {
        if !manifest.fx.is_empty() {
            rastr_audio::validate_fx_chain(&manifest.fx).map_err(&audio_error)?;
        }
        return Ok(None);
    }
    let clips = manifest
        .audio
        .iter()
        .enumerate()
        .map(|(index, spec)| {
            let mut clip = spec
                .normalize(index)
                .map_err(|error| audio_error(error.to_string()))?;
            if let rastr_audio::AudioSource::WavFile { path } = &mut clip.source {
                if path.is_relative() {
                    *path = manifest_dir.join(&*path);
                }
            }
            Ok(clip)
        })
        .collect::<Result<Vec<AudioClip>, ProjectError>>()?;
    rastr_audio::validate_clips(&clips, manifest.canvas.frames, format)
        .map_err(|error| audio_error(error.to_string()))?;
    rastr_audio::validate_fx_chain(&manifest.fx).map_err(&audio_error)?;
    let pcm =
        rastr_audio::mix_tracks_with_fx(&clips, &manifest.fx, manifest.canvas.frames, fps, format)
            .map_err(|error| audio_error(error.to_string()))?;
    let wav = rastr_audio::encode_wav_pcm16(&pcm, format)
        .map_err(|error| audio_error(error.to_string()))?;
    Ok(Some(wav))
}

fn load_or_compile_group(
    group: &NormalizedGroup,
    manifest: &NormalizedManifest,
    cache_file: &Path,
) -> Result<(SequenceContainerV2, bool, u64), ProjectError> {
    if cache_file.is_file() {
        let bytes = fs::read(cache_file).map_err(|source| ProjectError::Io {
            path: cache_file.to_path_buf(),
            source,
        })?;
        let container = decode_rseq_v2(&bytes).map_err(|source| ProjectError::Decode {
            name: group.name.clone(),
            path: cache_file.to_path_buf(),
            source,
        })?;
        if container.frames.is_empty() {
            return Err(ProjectError::InvalidGroup {
                name: group.name.clone(),
                path: group.yaml_path.clone(),
                message: format!(
                    "cached `.rseq` `{}` contains zero frames",
                    cache_file.display()
                ),
            });
        }
        if container.width != manifest.width
            || container.height != manifest.height
            || container.fps_num != manifest.fps.num
            || container.fps_den != manifest.fps.den
        {
            return Err(ProjectError::InvalidGroup {
                name: group.name.clone(),
                path: group.yaml_path.clone(),
                message: format!(
                    "cached `.rseq` canvas {}x{} @ {}/{} does not match manifest canvas {}x{} @ {}/{} (delete the cache entry `{}` if the group was compiled against a different manifest)",
                    container.width,
                    container.height,
                    container.fps_num,
                    container.fps_den,
                    manifest.width,
                    manifest.height,
                    manifest.fps.num,
                    manifest.fps.den,
                    cache_file.display()
                ),
            });
        }
        return Ok((container, true, 0));
    }

    let yaml_text = fs::read_to_string(&group.yaml_path).map_err(|source| ProjectError::Io {
        path: group.yaml_path.clone(),
        source,
    })?;
    let scene = compile_scene_with_base_dir(&yaml_text, &group.dir).map_err(|source| {
        ProjectError::Compile {
            name: group.name.clone(),
            path: group.yaml_path.clone(),
            source: Box::new(source),
        }
    })?;
    check_group_scene(&group.name, &group.yaml_path, &scene, manifest)?;
    let mut compiler = V2SceneCompiler::new(&scene).map_err(|source| ProjectError::Compile {
        name: group.name.clone(),
        path: group.yaml_path.clone(),
        source: Box::new(source),
    })?;
    let mut frames = Vec::with_capacity(usize::try_from(scene.frames).unwrap_or(0));
    for frame in 0..scene.frames {
        let program = compiler
            .compile_frame(frame)
            .map_err(|source| ProjectError::Compile {
                name: group.name.clone(),
                path: group.yaml_path.clone(),
                source: Box::new(source),
            })?;
        frames.push(program);
    }
    let pool = compiler.into_pool();
    let bytes = encode_rseq_v2(&frames, &pool, None).map_err(|source| ProjectError::Encode {
        name: group.name.clone(),
        path: group.yaml_path.clone(),
        source,
    })?;
    write_atomic(cache_file, &bytes)?;
    let container = SequenceContainerV2 {
        width: scene.width,
        height: scene.height,
        fps_num: scene.fps.num,
        fps_den: scene.fps.den,
        pool,
        frames,
        audio_wav: None,
    };
    Ok((container, false, scene.frames))
}

fn check_group_scene(
    name: &str,
    yaml_path: &Path,
    scene: &NormalizedScene,
    manifest: &NormalizedManifest,
) -> Result<(), ProjectError> {
    if scene.width != manifest.width || scene.height != manifest.height {
        return Err(ProjectError::InvalidGroup {
            name: name.to_string(),
            path: yaml_path.to_path_buf(),
            message: format!(
                "group canvas {}x{} does not match manifest canvas {}x{}",
                scene.width, scene.height, manifest.width, manifest.height
            ),
        });
    }
    if scene.fps != manifest.fps {
        return Err(ProjectError::InvalidGroup {
            name: name.to_string(),
            path: yaml_path.to_path_buf(),
            message: format!(
                "group fps {}/{} does not match manifest fps {}/{}",
                scene.fps.num, scene.fps.den, manifest.fps.num, manifest.fps.den
            ),
        });
    }
    if !scene.audio.is_empty() || !scene.audio_fx.is_empty() {
        return Err(ProjectError::InvalidGroup {
            name: name.to_string(),
            path: yaml_path.to_path_buf(),
            message:
                "group declares `audio`/`fx`; master audio belongs in `main.yaml` `audio`/`fx`"
                    .to_string(),
        });
    }
    Ok(())
}

fn merge_pools(
    groups: &[NormalizedGroup],
    containers: &[SequenceContainerV2],
) -> Result<(ResourcePoolV2, Vec<CategoryRemaps>), ProjectError> {
    let mut pool = ResourcePoolV2::new();
    let mut texture_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut environment_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut glyph_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut mesh_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut audio_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut lut_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut curve_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut shader_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut path_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut hue_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut instance_index: BTreeMap<[u8; 32], u32> = BTreeMap::new();
    let mut remaps = Vec::with_capacity(containers.len());
    for (group, container) in groups.iter().zip(containers.iter()) {
        let source = &container.pool;
        // Glyph atlases and audio tracks are merged and deduplicated in the
        // linked pool even though no `OpV2` variant references them by slot.
        let _ = merge_category(
            &mut pool.glyph_atlases,
            &mut glyph_index,
            &source.glyph_atlases,
            "glyph_atlas",
            &group.name,
            |resource| resource.sha256,
            |resource, id| resource.id = id,
        )?;
        let _ = merge_category(
            &mut pool.audio,
            &mut audio_index,
            &source.audio,
            "audio",
            &group.name,
            |resource| resource.sha256,
            |resource, id| resource.id = id,
        )?;
        let remap = CategoryRemaps {
            textures: merge_category(
                &mut pool.textures,
                &mut texture_index,
                &source.textures,
                "texture",
                &group.name,
                |resource| resource.sha256,
                |resource, id| resource.id = id,
            )?,
            environments: merge_category(
                &mut pool.environments,
                &mut environment_index,
                &source.environments,
                "environment",
                &group.name,
                |resource| resource.sha256,
                |resource, id| resource.id = id,
            )?,
            meshes: merge_category(
                &mut pool.meshes,
                &mut mesh_index,
                &source.meshes,
                "mesh",
                &group.name,
                |resource| resource.sha256,
                |resource, id| resource.id = id,
            )?,
            luts: merge_category(
                &mut pool.luts,
                &mut lut_index,
                &source.luts,
                "lut3d",
                &group.name,
                |resource| resource.sha256,
                |resource, id| resource.id = id,
            )?,
            curves: merge_category(
                &mut pool.curves,
                &mut curve_index,
                &source.curves,
                "curve_lut",
                &group.name,
                |resource| resource.sha256,
                |resource, id| resource.id = id,
            )?,
            shaders: merge_category(
                &mut pool.shaders,
                &mut shader_index,
                &source.shaders,
                "shader",
                &group.name,
                |resource| resource.sha256,
                |resource, id| resource.id = id,
            )?,
            paths: merge_category(
                &mut pool.paths,
                &mut path_index,
                &source.paths,
                "path",
                &group.name,
                |resource| resource.sha256,
                |resource, id| resource.id = id,
            )?,
            hue_curves: merge_category(
                &mut pool.hue_curves,
                &mut hue_index,
                &source.hue_curves,
                "hue_curve_lut",
                &group.name,
                |resource| resource.sha256,
                |resource, id| resource.id = id,
            )?,
            instances: merge_category(
                &mut pool.instances,
                &mut instance_index,
                &source.instances,
                "instance_buffer",
                &group.name,
                |resource| resource.sha256,
                |resource, id| resource.id = id,
            )?,
        };
        remaps.push(remap);
    }
    pool.validate().map_err(|source| ProjectError::Pool {
        message: format!("linked resource pool failed validation: {source}"),
    })?;
    Ok((pool, remaps))
}

fn merge_category<T: Clone + PartialEq>(
    dest: &mut Vec<T>,
    indices: &mut BTreeMap<[u8; 32], u32>,
    source: &[T],
    category: &str,
    group: &str,
    sha256: impl Fn(&T) -> [u8; 32],
    set_id: impl Fn(&mut T, u32),
) -> Result<Vec<u32>, ProjectError> {
    let mut remap = Vec::with_capacity(source.len());
    for (local_slot, item) in source.iter().enumerate() {
        let hash = sha256(item);
        let global_slot = match indices.get(&hash).copied() {
            Some(slot) => {
                let slot_index = usize::try_from(slot).map_err(|_| ProjectError::Pool {
                    message: format!("linked {category} slot {slot} does not fit usize"),
                })?;
                let existing = dest.get(slot_index).ok_or_else(|| ProjectError::Pool {
                    message: format!("linked {category} slot {slot} is missing"),
                })?;
                let mut incoming = item.clone();
                set_id(&mut incoming, slot);
                if *existing != incoming {
                    return Err(ProjectError::Pool {
                        message: format!(
                            "group `{group}` {category} slot {local_slot}: SHA-256 content hash collides with linked slot {slot} but resource payloads differ"
                        ),
                    });
                }
                slot
            }
            None => {
                let global_slot = u32::try_from(dest.len()).map_err(|_| ProjectError::Pool {
                    message: format!("linked {category} pool exceeds u32 slot capacity"),
                })?;
                let mut resource = item.clone();
                set_id(&mut resource, global_slot);
                dest.push(resource);
                indices.insert(hash, global_slot);
                global_slot
            }
        };
        remap.push(global_slot);
    }
    Ok(remap)
}

fn local_frame_index(global: u64, group: &NormalizedGroup, group_frames: usize) -> Option<usize> {
    if let Some([range_start, range_end]) = group.range {
        if global < range_start || global >= range_end {
            return None;
        }
    }
    let local = global.checked_sub(group.start_frame)?;
    let local_index = usize::try_from(local).ok()?;
    if local_index >= group_frames {
        return None;
    }
    Some(local_index)
}

fn remap_op(op: &OpV2, maps: &CategoryRemaps, group: &str) -> Result<OpV2, ProjectError> {
    let mut out = op.clone();
    match &mut out {
        OpV2::DrawQuad3D(quad) => {
            quad.texture = remap_optional(quad.texture, &maps.textures, "texture", group)?;
            quad.mask = remap_optional(quad.mask, &maps.textures, "texture", group)?;
        }
        OpV2::SetLighting(lighting) => {
            if let Some(environment) = &mut lighting.environment {
                environment.map =
                    remap_slot(environment.map, &maps.environments, "environment", group)?;
            }
        }
        OpV2::DrawMesh3D(mesh) => {
            mesh.mesh = remap_slot(mesh.mesh, &maps.meshes, "mesh", group)?;
            mesh.material.base_color_texture = remap_optional(
                mesh.material.base_color_texture,
                &maps.textures,
                "texture",
                group,
            )?;
            mesh.material.metallic_roughness_texture = remap_optional(
                mesh.material.metallic_roughness_texture,
                &maps.textures,
                "texture",
                group,
            )?;
            mesh.material.normal_map =
                remap_optional(mesh.material.normal_map, &maps.textures, "texture", group)?;
        }
        OpV2::DrawMesh3DInstanced(mesh) => {
            mesh.mesh = remap_slot(mesh.mesh, &maps.meshes, "mesh", group)?;
            mesh.instances = remap_slot(mesh.instances, &maps.instances, "instance_buffer", group)?;
            mesh.material.base_color_texture = remap_optional(
                mesh.material.base_color_texture,
                &maps.textures,
                "texture",
                group,
            )?;
            mesh.material.metallic_roughness_texture = remap_optional(
                mesh.material.metallic_roughness_texture,
                &maps.textures,
                "texture",
                group,
            )?;
            mesh.material.normal_map =
                remap_optional(mesh.material.normal_map, &maps.textures, "texture", group)?;
        }
        OpV2::DrawCustom3D(draw) => {
            draw.shader = remap_slot(draw.shader, &maps.shaders, "shader", group)?;
        }
        OpV2::DrawPath(draw) => {
            draw.path = remap_slot(draw.path, &maps.paths, "path", group)?;
        }
        OpV2::PostOp(post_op) => match post_op {
            PostOpV2::Lut3D { lut_id, .. } => {
                *lut_id = remap_slot(*lut_id, &maps.luts, "lut3d", group)?;
            }
            PostOpV2::Curves { lut_id, .. } => {
                *lut_id = remap_slot(*lut_id, &maps.curves, "curve_lut", group)?;
            }
            PostOpV2::HueCurves { lut_id } => {
                *lut_id = remap_slot(*lut_id, &maps.hue_curves, "hue_curve_lut", group)?;
            }
            PostOpV2::CustomShader { shader_id, .. } => {
                *shader_id = remap_slot(*shader_id, &maps.shaders, "shader", group)?;
            }
            PostOpV2::Invert { .. }
            | PostOpV2::GaussianBlur { .. }
            | PostOpV2::Glow { .. }
            | PostOpV2::HazeFlare { .. }
            | PostOpV2::HueSaturation { .. }
            | PostOpV2::Sharpen { .. }
            | PostOpV2::UnsharpMask { .. }
            | PostOpV2::VelocityMotionBlur { .. }
            | PostOpV2::Dof { .. }
            | PostOpV2::Bloom { .. }
            | PostOpV2::Exposure { .. }
            | PostOpV2::ToneMap { .. }
            | PostOpV2::ColorGrade { .. }
            | PostOpV2::HslQualifier { .. }
            | PostOpV2::FilmGrain { .. }
            | PostOpV2::ChromaticAberration { .. }
            | PostOpV2::LensDistortion { .. }
            | PostOpV2::TurbulentDisplace { .. }
            | PostOpV2::HdrBloom { .. }
            | PostOpV2::ZoomBlur { .. }
            | PostOpV2::Swirl { .. }
            | PostOpV2::CircularRipple { .. }
            | PostOpV2::EdgeGlow { .. }
            | PostOpV2::ReplaceColor { .. }
            | PostOpV2::Pixelate { .. }
            | PostOpV2::SpectralMap { .. }
            | PostOpV2::RadialRays { .. } => {}
        },
        OpV2::CompositeTarget { source, .. } => {
            *source = source
                .checked_add(LINKED_WRAPPER_TARGET_ID)
                .ok_or_else(|| ProjectError::LinkGroup {
                    name: group.to_string(),
                    message: format!(
                        "composite_target source id {source} overflows after wrapper target remap"
                    ),
                })?;
        }
        OpV2::Clear { .. }
        | OpV2::FillSpan { .. }
        | OpV2::BlitRect { .. }
        | OpV2::BlitPixels { .. }
        | OpV2::SetCamera(_)
        | OpV2::SetVelocity { .. }
        | OpV2::SetWorkingSpace { .. }
        | OpV2::PushTarget
        | OpV2::PopTarget
        | OpV2::BeginShutter { .. }
        | OpV2::EndShutterSample => {}
    }
    Ok(out)
}

fn remap_slot(local: u32, map: &[u32], category: &str, group: &str) -> Result<u32, ProjectError> {
    let index = usize::try_from(local).map_err(|_| ProjectError::LinkGroup {
        name: group.to_string(),
        message: format!("{category} slot {local} does not fit usize"),
    })?;
    map.get(index)
        .copied()
        .ok_or_else(|| ProjectError::LinkGroup {
            name: group.to_string(),
            message: format!("references missing {category} pool slot {local}"),
        })
}

fn remap_optional(
    local: Option<u32>,
    map: &[u32],
    category: &str,
    group: &str,
) -> Result<Option<u32>, ProjectError> {
    match local {
        Some(slot) => Ok(Some(remap_slot(slot, map, category, group)?)),
        None => Ok(None),
    }
}

fn collect_yaml_strings(value: &serde_yaml_ng::Value, out: &mut Vec<String>) {
    match value {
        serde_yaml_ng::Value::String(text) => out.push(text.clone()),
        serde_yaml_ng::Value::Sequence(items) => {
            for item in items {
                collect_yaml_strings(item, out);
            }
        }
        serde_yaml_ng::Value::Mapping(map) => {
            for (_key, item) in map {
                collect_yaml_strings(item, out);
            }
        }
        serde_yaml_ng::Value::Tagged(tagged) => collect_yaml_strings(&tagged.value, out),
        serde_yaml_ng::Value::Null
        | serde_yaml_ng::Value::Bool(_)
        | serde_yaml_ng::Value::Number(_) => {}
    }
}

fn consider_asset_candidate(
    raw: &str,
    group_dir: &Path,
    seen: &mut BTreeMap<String, PathBuf>,
    queue: &mut VecDeque<PathBuf>,
) -> Result<(), ProjectError> {
    if raw.is_empty() || raw.contains('\0') {
        return Ok(());
    }
    let requested = Path::new(raw);
    let candidate = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        group_dir.join(requested)
    };
    if !candidate.is_file() {
        return Ok(());
    }
    let absolute = absolute_normalized(&candidate)?;
    let relative = relative_path(group_dir, &absolute)
        .to_string_lossy()
        .into_owned();
    if seen.contains_key(&relative) {
        return Ok(());
    }
    seen.insert(relative, absolute.clone());
    queue.push_back(absolute);
    Ok(())
}

fn parse_rational_fps(value: &str) -> Result<Rational, String> {
    let Some((num_str, den_str)) = value.split_once('/') else {
        return Err(format!("canvas.fps `{value}`: expected `<num>/<den>`"));
    };
    if den_str.contains('/') {
        return Err(format!("canvas.fps `{value}`: expected exactly one `/`"));
    }
    let num = parse_decimal_u32(num_str)
        .ok_or_else(|| format!("canvas.fps `{value}`: numerator must be ASCII digits"))?;
    let den = parse_decimal_u32(den_str)
        .ok_or_else(|| format!("canvas.fps `{value}`: denominator must be ASCII digits"))?;
    if den == 0 {
        return Err(format!(
            "canvas.fps `{value}`: denominator must be non-zero"
        ));
    }
    if num == 0 {
        return Err(format!("canvas.fps `{value}`: numerator must be non-zero"));
    }
    Ok(Rational { num, den })
}

fn parse_decimal_u32(text: &str) -> Option<u32> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<u32>().ok()
}

fn length_prefix(len: usize, what: &str) -> Result<[u8; 8], ProjectError> {
    let value = u64::try_from(len).map_err(|_| ProjectError::Hash {
        message: format!("{what} {len} does not fit u64"),
    })?;
    Ok(value.to_le_bytes())
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), ProjectError> {
    let parent = path.parent().ok_or_else(|| ProjectError::Io {
        path: path.to_path_buf(),
        source: io::Error::new(
            io::ErrorKind::InvalidInput,
            "cache file path has no parent directory",
        ),
    })?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| ProjectError::Io {
            path: path.to_path_buf(),
            source: io::Error::new(
                io::ErrorKind::InvalidInput,
                "cache file name is not valid UTF-8",
            ),
        })?;
    let temp_path = parent.join(format!(".{file_name}.tmp.{}", std::process::id()));
    fs::write(&temp_path, bytes).map_err(|source| ProjectError::Io {
        path: temp_path.clone(),
        source,
    })?;
    if let Err(source) = fs::rename(&temp_path, path) {
        let _ = fs::remove_file(&temp_path);
        return Err(ProjectError::Io {
            path: path.to_path_buf(),
            source,
        });
    }
    Ok(())
}

fn absolute_normalized(path: &Path) -> Result<PathBuf, ProjectError> {
    let absolute = std::path::absolute(path).map_err(|source| ProjectError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(lexically_normalize(&absolute))
}

fn lexically_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir) | Some(Component::Prefix(_)) => {}
                _ => out.push(".."),
            },
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn relative_path(from: &Path, to: &Path) -> PathBuf {
    let from_components: Vec<Component> = from.components().collect();
    let to_components: Vec<Component> = to.components().collect();
    let mut common = 0;
    while common < from_components.len()
        && common < to_components.len()
        && from_components[common] == to_components[common]
    {
        common += 1;
    }
    if common == 0 {
        return to.to_path_buf();
    }
    let mut out = PathBuf::new();
    for component in &from_components[common..] {
        if matches!(component, Component::Normal(_)) {
            out.push("..");
        }
    }
    for component in &to_components[common..] {
        out.push(component.as_os_str());
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}
