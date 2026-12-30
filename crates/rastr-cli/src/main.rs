//! The `rastr` command-line binary.
//!
//! Frozen v0.1 core commands:
//! - `disasm <input.rbc>` — decode canonical bitcode and print `.rir` text.
//! - `asm <input.rir> -o <output.rbc>` — assemble `.rir` to canonical `.rbc`.
//! - `inspect <input.rbc>` — validate `.rbc` and print a header summary.
//! - `render <input.rbc|input.rir> -o <output> [--cache-dir <dir>]` — render
//!   one frame to PPM or PNG, optionally through the content-addressed cache.
//! - `stitch --input-dir <dir> --fps <num/den> -o <output.mp4>` — stitch
//!   ordered frame images into an MP4 via `ffmpeg`.
//!
//! The high-level YAML commands (`validate`, `plan`, `build`) remain stubs that
//! fail loudly with an explicit not-implemented error.

#![warn(missing_docs)]

use clap::{Parser, Subcommand};
use rastr_cache::{FrameCache, ImageFormat, encode_image};
use rastr_compiler::{compile_scene_to_rbc, compile_scene_with_base_dir, plan_summary};
use rastr_ir::{asm, decode_rbc, decode_rseq, disasm, encode_rbc, encode_rseq, read_rseq_file};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, ExitCode};

/// rastr: declarative 3D video compiler.
#[derive(Debug, Parser)]
#[command(
    name = "rastr",
    version,
    about = "Declarative Infrastructure-as-Code compiler for 3D video"
)]
struct Cli {
    /// Subcommand to run.
    #[command(subcommand)]
    command: Command,
}

/// Available subcommands.
#[derive(Debug, Subcommand)]
enum Command {
    /// Disassemble a `.rbc` frame program to canonical `.rir` text.
    Disasm {
        /// Path to the input `.rbc` file.
        input: PathBuf,
    },
    /// Assemble `.rir` text into canonical `.rbc` bitcode.
    Asm {
        /// Path to the input `.rir` file.
        input: PathBuf,
        /// Path to the output `.rbc` file.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Validate a `.rbc` frame program or `.rseq` container and print a summary.
    Inspect {
        /// Path to the input `.rbc` or `.rseq` file.
        input: PathBuf,
    },
    /// Render one frame program (or one frame of a `.rseq`) to PPM or PNG.
    Render {
        /// Path to the input `.rbc`, `.rir`, or `.rseq` file.
        input: PathBuf,
        /// Path to the output image (`.ppm` or `.png`).
        #[arg(short, long)]
        output: PathBuf,
        /// Frame index for `.rseq` input (defaults to 0).
        #[arg(long)]
        frame: Option<u64>,
        /// Optional directory for the content-addressed frame cache.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },
    /// Stitch frame images (or a `.rseq` container) into an MP4 using `ffmpeg`.
    Stitch {
        /// Positional input: a `.rseq` container file or a frame directory.
        input: Option<PathBuf>,
        /// Directory containing ordered frame images (`.ppm` or `.png`).
        #[arg(long)]
        input_dir: Option<PathBuf>,
        /// Frame rate as `<num>/<den>` (inferred from `.rseq` when omitted).
        #[arg(long)]
        fps: Option<String>,
        /// Path to the output `.mp4` file.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Compile a YAML scene into Layer 0 `.rbc` frames (optionally render/stitch).
    Compile {
        /// Path to the scene YAML file.
        input: PathBuf,
        /// Directory to write `.rbc` frames (and `.ppm` frames with `--render`).
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Print the deterministic plan summary and exit without writing frames.
        #[arg(long)]
        plan: bool,
        /// Render each frame to PPM via the content-addressed frame cache.
        #[arg(long)]
        render: bool,
        /// Directory for the content-addressed cache (defaults to `<out-dir>/cache`).
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Stitch rendered frames into this `.mp4` using `ffmpeg` (requires `--render`).
        #[arg(long)]
        stitch: Option<PathBuf>,
        /// Pack compiled frames (and audio if present) into a single `.rseq` container.
        #[arg(long)]
        emit_rseq: Option<PathBuf>,
    },
    /// Pack ordered `frame_*.rbc` files (and optional WAV audio) into a `.rseq` container.
    Pack {
        /// Directory containing ordered `frame_*.rbc` files.
        #[arg(long)]
        input_dir: PathBuf,
        /// Optional WAV file to embed.
        #[arg(long)]
        audio: Option<PathBuf>,
        /// Path to the output `.rseq` file.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Validate an input YAML document (not implemented yet).
    Validate {
        /// Path to the YAML source file.
        input: PathBuf,
    },
    /// Lower to Layer 0 IR and print the deterministic plain-text plan (not implemented yet).
    Plan {
        /// Path to the YAML source file.
        input: PathBuf,
    },
    /// Render and encode video output (not implemented yet).
    Build {
        /// Path to the YAML source file.
        input: PathBuf,
        /// Optional output path.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli.command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rastr: error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(command: Command) -> Result<(), String> {
    match command {
        Command::Disasm { input } => cmd_disasm(&input),
        Command::Asm { input, output } => cmd_asm(&input, &output),
        Command::Inspect { input } => cmd_inspect(&input),
        Command::Render {
            input,
            output,
            frame,
            cache_dir,
        } => cmd_render(&input, &output, frame, cache_dir.as_deref()),
        Command::Stitch {
            input,
            input_dir,
            fps,
            output,
        } => cmd_stitch(
            input.as_deref(),
            input_dir.as_deref(),
            fps.as_deref(),
            &output,
        ),
        Command::Compile {
            input,
            out_dir,
            plan,
            render,
            cache_dir,
            stitch,
            emit_rseq,
        } => cmd_compile(
            &input,
            out_dir.as_deref(),
            plan,
            render,
            cache_dir.as_deref(),
            stitch.as_deref(),
            emit_rseq.as_deref(),
        ),
        Command::Pack {
            input_dir,
            audio,
            output,
        } => cmd_pack(&input_dir, audio.as_deref(), &output),
        Command::Validate { input } => Err(format!(
            "`validate` is not implemented yet (input: {})",
            input.display()
        )),
        Command::Plan { input } => Err(format!(
            "`plan` is not implemented yet (input: {})",
            input.display()
        )),
        Command::Build { input, output } => match output {
            Some(path) => Err(format!(
                "`build` is not implemented yet (input: {}, output: {})",
                input.display(),
                path.display()
            )),
            None => Err(format!(
                "`build` is not implemented yet (input: {})",
                input.display()
            )),
        },
    }
}

fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|error| format!("failed to read `{}`: {error}", path.display()))
}

fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path)
        .map_err(|error| format!("failed to read `{}`: {error}", path.display()))
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|error| format!("failed to write `{}`: {error}", path.display()))
}

fn cmd_disasm(input: &Path) -> Result<(), String> {
    let bytes = read_bytes(input)?;
    let program = decode_rbc(&bytes)
        .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
    let text = disasm(&program);
    write_stdout(&text)
}

fn cmd_asm(input: &Path, output: &Path) -> Result<(), String> {
    let text = read_text(input)?;
    let program =
        asm(&text).map_err(|error| format!("failed to assemble `{}`: {error}", input.display()))?;
    let bytes = encode_rbc(&program)
        .map_err(|error| format!("failed to encode `{}`: {error}", input.display()))?;
    write_file(output, &bytes)
}

fn is_rseq_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.eq_ignore_ascii_case("rseq"))
        .unwrap_or(false)
}

fn cmd_inspect(input: &Path) -> Result<(), String> {
    let bytes = read_bytes(input)?;
    if is_rseq_path(input) || bytes.starts_with(b"RSEQ") {
        let container = decode_rseq(&bytes)
            .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
        let unique = container.chunks.len();
        let frames = container.frame_count;
        let ratio = if frames == 0 {
            0.0
        } else {
            unique as f64 / frames as f64
        };
        let raw_pool = container.chunk_pool_raw_bytes();
        let compressed_pool = container.chunk_pool_compressed_bytes();
        let compression_ratio = if compressed_pool == 0 {
            1.0
        } else {
            raw_pool as f64 / compressed_pool as f64
        };
        let audio_bytes = container.audio_wav.as_ref().map(Vec::len).unwrap_or(0);
        let summary = format!(
            "width {}\nheight {}\nrate {}/{}\nframes {}\nunique_chunks {}\ndedup_ratio {:.4}\nchunk_pool_raw {}\nchunk_pool_compressed {}\ncompression_ratio {:.4}\naudio_bytes {}\nbytes {}\n",
            container.width,
            container.height,
            container.fps_num,
            container.fps_den,
            frames,
            unique,
            ratio,
            raw_pool,
            compressed_pool,
            compression_ratio,
            audio_bytes,
            bytes.len()
        );
        return write_stdout(&summary);
    }
    let program = decode_rbc(&bytes)
        .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
    let summary = format!(
        "width {}\nheight {}\nframe {}\nrate {}/{}\nops {}\nbytes {}\n",
        program.header.width,
        program.header.height,
        program.header.frame_index,
        program.header.rate.num,
        program.header.rate.den,
        program.ops.len(),
        bytes.len()
    );
    write_stdout(&summary)
}

fn cmd_render(
    input: &Path,
    output: &Path,
    frame: Option<u64>,
    cache_dir: Option<&Path>,
) -> Result<(), String> {
    let extension = output
        .extension()
        .and_then(|extension| extension.to_str())
        .ok_or_else(|| {
            format!(
                "output `{}` has no file extension; expected `.ppm` or `.png`",
                output.display()
            )
        })?;
    let format = ImageFormat::from_extension(extension)
        .map_err(|error| format!("output `{}`: {error}", output.display()))?;

    let rbc_bytes = if is_rseq_path(input) {
        let container = read_rseq_file(input)
            .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
        let frame_index = frame.unwrap_or(0);
        container
            .frame_rbc(frame_index)
            .map_err(|error| {
                format!(
                    "failed to read frame {frame_index} from `{}`: {error}",
                    input.display()
                )
            })?
            .to_vec()
    } else {
        if let Some(requested) = frame {
            if requested != 0 {
                return Err(format!(
                    "`--frame {requested}` is only valid for `.rseq` input; `{}` is a single frame",
                    input.display()
                ));
            }
        }
        load_or_assemble_to_rbc(input)?
    };

    let image_bytes = match cache_dir {
        Some(dir) => {
            let cache = FrameCache::open(dir)
                .map_err(|error| format!("failed to open cache `{}`: {error}", dir.display()))?;
            let result = cache
                .get_or_render_rbc(&rbc_bytes, format)
                .map_err(|error| format!("failed to render `{}`: {error}", input.display()))?;
            write_stdout(&format!(
                "cache: {} {}\n",
                if result.hit { "hit" } else { "miss" },
                key_prefix(&result.key)
            ))?;
            result.bytes
        }
        None => {
            let (header, rgb) = rastr_backend::execute_rbc(&rbc_bytes)
                .map_err(|error| format!("failed to render `{}`: {error}", input.display()))?;
            encode_image(&rgb, header.width, header.height, format)
                .map_err(|error| format!("failed to encode `{}`: {error}", output.display()))?
        }
    };

    write_file(output, &image_bytes)
}

fn key_prefix(key: &str) -> &str {
    key.get(..12).unwrap_or(key)
}

fn load_or_assemble_to_rbc(input: &Path) -> Result<Vec<u8>, String> {
    let extension = input
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| {
            format!(
                "input `{}` has no file extension; expected `.rbc` or `.rir`",
                input.display()
            )
        })?;
    match extension.as_str() {
        "rbc" => read_bytes(input),
        "rir" => {
            let text = read_text(input)?;
            let program = asm(&text)
                .map_err(|error| format!("failed to assemble `{}`: {error}", input.display()))?;
            encode_rbc(&program)
                .map_err(|error| format!("failed to encode `{}`: {error}", input.display()))
        }
        other => Err(format!(
            "unsupported input extension `.{other}` for `{}`; expected `.rbc` or `.rir`",
            input.display()
        )),
    }
}

fn cmd_compile(
    input: &Path,
    out_dir: Option<&Path>,
    plan: bool,
    render: bool,
    cache_dir: Option<&Path>,
    stitch: Option<&Path>,
    emit_rseq: Option<&Path>,
) -> Result<(), String> {
    let yaml = read_text(input)?;
    let scene_dir = input
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let scene = compile_scene_with_base_dir(&yaml, scene_dir)
        .map_err(|error| format!("failed to compile `{}`: {error}", input.display()))?;

    if plan {
        if render
            || stitch.is_some()
            || out_dir.is_some()
            || cache_dir.is_some()
            || emit_rseq.is_some()
        {
            return Err(
                "`--plan` prints the plan summary and exits; do not combine it with `--out-dir`, \
                 --render, --cache-dir, --stitch, or --emit-rseq`"
                    .to_string(),
            );
        }
        return write_stdout(&plan_summary(&scene));
    }

    if out_dir.is_none() && emit_rseq.is_none() {
        return Err(
            "`rastr compile` requires `--out-dir <dir>` or `--emit-rseq <file>` unless `--plan` is given"
                .to_string(),
        );
    }
    if stitch.is_some() && !render {
        return Err(
            "`--stitch` requires `--render` so that PPM frames exist to stitch".to_string(),
        );
    }

    let rbc_frames = compile_scene_to_rbc(&scene)
        .map_err(|error| format!("failed to compile `{}`: {error}", input.display()))?;

    let needs_audio = (render && !scene.audio.is_empty()) || emit_rseq.is_some();
    let audio_wav = if needs_audio && !scene.audio.is_empty() {
        let format = rastr_audio::AudioFormat::default();
        let clips = resolve_audio_clips(&scene.audio, input);
        let pcm = rastr_audio::mix_tracks_with_fx(
            &clips,
            &scene.audio_fx,
            scene.frames,
            scene.fps,
            format,
        )
        .map_err(|error| format!("failed to compile audio for `{}`: {error}", input.display()))?;
        Some(
            rastr_audio::encode_wav_pcm16(&pcm, format).map_err(|error| {
                format!("failed to encode audio for `{}`: {error}", input.display())
            })?,
        )
    } else {
        None
    };

    if let Some(out_dir) = out_dir {
        fs::create_dir_all(out_dir)
            .map_err(|error| format!("failed to create `{}`: {error}", out_dir.display()))?;

        let width = frame_number_width(scene.frames);
        for (frame_index, rbc) in rbc_frames.iter().enumerate() {
            let frame_index = frame_index as u64;
            let rbc_path = out_dir.join(format!("frame_{frame_index:0width$}.rbc"));
            write_file(&rbc_path, rbc)?;
        }

        if render {
            let default_cache = out_dir.join("cache");
            let cache_path = cache_dir.unwrap_or(&default_cache);
            let cache = FrameCache::open(cache_path).map_err(|error| {
                format!("failed to open cache `{}`: {error}", cache_path.display())
            })?;
            let mut hits = 0_usize;
            let mut misses = 0_usize;
            for (frame_index, rbc) in rbc_frames.iter().enumerate() {
                let frame_index = frame_index as u64;
                let result = cache
                    .get_or_render_rbc(rbc, ImageFormat::Ppm)
                    .map_err(|error| format!("failed to render frame {frame_index}: {error}"))?;
                if result.hit {
                    hits += 1;
                } else {
                    misses += 1;
                }
                let ppm_path = out_dir.join(format!("frame_{frame_index:0width$}.ppm"));
                write_file(&ppm_path, &result.bytes)?;
            }
            write_stdout(&format!(
                "rendered {hits} cache hits, {misses} cache misses\n"
            ))?;
        }

        if render {
            if let Some(wav) = &audio_wav {
                let audio_path = out_dir.join("audio.wav");
                write_file(&audio_path, wav)?;
            }
        }

        if let Some(output) = stitch {
            let fps = format!("{}/{}", scene.fps.num, scene.fps.den);
            cmd_stitch(None, Some(out_dir), Some(&fps), output)?;
        }
    } else if render {
        return Err("`--render` requires `--out-dir <dir>`".to_string());
    }

    if let Some(rseq_path) = emit_rseq {
        let encoded = encode_rseq(&rbc_frames, audio_wav.as_deref())
            .map_err(|error| format!("failed to pack `{}`: {error}", rseq_path.display()))?;
        write_file(rseq_path, &encoded)?;
    }

    Ok(())
}

fn cmd_pack(input_dir: &Path, audio: Option<&Path>, output: &Path) -> Result<(), String> {
    let mut frames: Vec<PathBuf> = fs::read_dir(input_dir)
        .map_err(|error| {
            format!(
                "failed to read frame directory `{}`: {error}",
                input_dir.display()
            )
        })?
        .map(|entry| -> Result<PathBuf, String> {
            let entry = entry.map_err(|error| {
                format!("failed to read entry in `{}`: {error}", input_dir.display())
            })?;
            Ok(entry.path())
        })
        .collect::<Result<Vec<_>, _>>()?;
    frames.retain(|path| {
        path.is_file()
            && path
                .extension()
                .and_then(|extension| extension.to_str())
                .map(|extension| extension.eq_ignore_ascii_case("rbc"))
                .unwrap_or(false)
    });
    frames.sort();
    if frames.is_empty() {
        return Err(format!(
            "no `.rbc` frame files found in `{}`",
            input_dir.display()
        ));
    }
    let mut rbc_frames = Vec::with_capacity(frames.len());
    for path in &frames {
        rbc_frames.push(read_bytes(path)?);
    }
    let audio_wav = match audio {
        None => None,
        Some(path) => Some(read_bytes(path)?),
    };
    let encoded = encode_rseq(&rbc_frames, audio_wav.as_deref())
        .map_err(|error| format!("failed to pack `{}`: {error}", output.display()))?;
    write_file(output, &encoded)
}

fn resolve_audio_clips(
    clips: &[rastr_audio::AudioClip],
    input: &Path,
) -> Vec<rastr_audio::AudioClip> {
    let base_dir = input
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    clips
        .iter()
        .map(|clip| {
            let mut resolved = clip.clone();
            if let rastr_audio::AudioSource::WavFile { path } = &mut resolved.source {
                if path.is_relative() {
                    *path = base_dir.join(&*path);
                }
            }
            resolved
        })
        .collect()
}

/// Number of digits needed to zero-pad frame indices for `frames`, with a
/// minimum of 6 digits so canonical names look like `frame_000000.rbc`.
fn frame_number_width(frames: u64) -> usize {
    let max_index = frames.saturating_sub(1);
    let mut width = 1_usize;
    let mut remaining = max_index;
    while remaining >= 10 {
        remaining /= 10;
        width += 1;
    }
    width.max(6)
}

fn cmd_stitch(
    input_file: Option<&Path>,
    input_dir: Option<&Path>,
    fps: Option<&str>,
    output: &Path,
) -> Result<(), String> {
    match (input_file, input_dir) {
        (Some(file), None) => {
            if is_rseq_path(file)
                || fs::read(file)
                    .map(|b| b.starts_with(b"RSEQ"))
                    .unwrap_or(false)
            {
                return cmd_stitch_rseq(file, output);
            }
            cmd_stitch_dir(
                file,
                fps.ok_or("`rastr stitch` on a frame directory requires `--fps <num>/<den>`")?,
                output,
            )
        }
        (None, Some(dir)) => cmd_stitch_dir(
            dir,
            fps.ok_or("`rastr stitch` requires `--fps <num>/<den>` for a frame directory")?,
            output,
        ),
        (Some(_), Some(_)) => {
            Err("pass either a positional input or `--input-dir`, not both".to_string())
        }
        (None, None) => Err(
            "`rastr stitch` requires an input: a `.rseq` file or `--input-dir <dir>`".to_string(),
        ),
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, String> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rastr-stitch-{}-{}-{}",
            std::process::id(),
            id,
            prefix
        ));
        if path.exists() {
            fs::remove_dir_all(&path)
                .map_err(|error| format!("failed to clean `{}`: {error}", path.display()))?;
        }
        fs::create_dir_all(&path)
            .map_err(|error| format!("failed to create `{}`: {error}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn cmd_stitch_rseq(input: &Path, output: &Path) -> Result<(), String> {
    let container = read_rseq_file(input)
        .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
    let guard = TempDirGuard::new("rseq")?;
    let frames_dir = guard.path.clone();
    let cache_dir = frames_dir.join("cache");
    let cache = FrameCache::open(&cache_dir)
        .map_err(|error| format!("failed to open cache `{}`: {error}", cache_dir.display()))?;
    let width = frame_number_width(container.frame_count);
    for frame_index in 0..container.frame_count {
        let rbc = container.frame_rbc(frame_index).map_err(|error| {
            format!(
                "failed to read frame {frame_index} from `{}`: {error}",
                input.display()
            )
        })?;
        let result = cache
            .get_or_render_rbc(rbc, ImageFormat::Ppm)
            .map_err(|error| format!("failed to render frame {frame_index}: {error}"))?;
        let ppm_path = frames_dir.join(format!("frame_{frame_index:0width$}.ppm"));
        write_file(&ppm_path, &result.bytes)?;
    }
    if let Some(audio) = container.audio_bytes() {
        let audio_path = frames_dir.join("audio.wav");
        write_file(&audio_path, audio)?;
    }
    let fps = format!("{}/{}", container.fps_num, container.fps_den);
    cmd_stitch_dir(&frames_dir, &fps, output)
}

fn cmd_stitch_dir(input_dir: &Path, fps: &str, output: &Path) -> Result<(), String> {
    let extension = output
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| {
            format!(
                "output `{}` has no file extension; expected `.mp4`",
                output.display()
            )
        })?;
    if extension != "mp4" {
        return Err(format!(
            "unsupported stitch output extension `.{extension}` for `{}`; only `.mp4` is supported",
            output.display()
        ));
    }

    let (fps_num, fps_den) = parse_fps(fps)?;
    let frames = collect_frame_paths(input_dir)?;
    if frames.is_empty() {
        return Err(format!(
            "no frame images (`.ppm` or `.png`) found in `{}`",
            input_dir.display()
        ));
    }

    ensure_ffmpeg_available()?;

    // ffmpeg's `-pattern_type glob` reads all matching files in lexicographic
    // order. Point it at a single extension, requiring every frame to share it
    // so ordering is exact and no frame is silently skipped.
    let frame_extension = frame_extension_of(&frames)?;
    let pattern = input_dir
        .join(format!("*.{frame_extension}"))
        .to_string_lossy()
        .into_owned();

    let audio_path = input_dir.join("audio.wav");
    let mut command = ProcessCommand::new("ffmpeg");
    command
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-framerate", &format!("{fps_num}/{fps_den}")])
        .args(["-pattern_type", "glob", "-i", &pattern]);
    if audio_path.is_file() {
        let audio_arg = audio_path.to_string_lossy().into_owned();
        command.args(["-i", &audio_arg, "-c:a", "aac", "-shortest"]);
    }
    let output_status = command
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(output)
        .status()
        .map_err(|error| format!("failed to run `ffmpeg`: {error}"))?;

    if !output_status.success() {
        return Err(format!(
            "ffmpeg failed with status {output_status} while stitching `{}`",
            input_dir.display()
        ));
    }

    Ok(())
}

fn parse_fps(fps: &str) -> Result<(u32, u32), String> {
    let Some((num_str, den_str)) = fps.split_once('/') else {
        return Err(format!("invalid --fps `{fps}`: expected <num>/<den>"));
    };
    if den_str.contains('/') {
        return Err(format!("invalid --fps `{fps}`: expected exactly one `/`"));
    }
    let num: u32 = num_str
        .parse()
        .map_err(|_| format!("invalid --fps `{fps}`: numerator is not a u32"))?;
    let den: u32 = den_str
        .parse()
        .map_err(|_| format!("invalid --fps `{fps}`: denominator is not a u32"))?;
    if num == 0 || den == 0 {
        return Err(format!(
            "invalid --fps `{fps}`: numerator and denominator must be non-zero"
        ));
    }
    Ok((num, den))
}

fn collect_frame_paths(input_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut frames: Vec<PathBuf> = fs::read_dir(input_dir)
        .map_err(|error| {
            format!(
                "failed to read frame directory `{}`: {error}",
                input_dir.display()
            )
        })?
        .map(|entry| -> Result<PathBuf, String> {
            let entry = entry.map_err(|error| {
                format!("failed to read entry in `{}`: {error}", input_dir.display())
            })?;
            Ok(entry.path())
        })
        .collect::<Result<Vec<_>, _>>()?;
    frames.retain(|path| {
        path.extension()
            .and_then(|extension| extension.to_str())
            .map(|extension| {
                extension.eq_ignore_ascii_case("ppm") || extension.eq_ignore_ascii_case("png")
            })
            .unwrap_or(false)
    });
    frames.sort();
    Ok(frames)
}

fn frame_extension_of(frames: &[PathBuf]) -> Result<String, String> {
    let first = frames
        .first()
        .and_then(|path| path.extension())
        .and_then(|extension| extension.to_str())
        .ok_or_else(|| "frame image has no extension".to_string())?
        .to_string();
    for path in frames {
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("");
        if extension != first {
            return Err(format!(
                "mixed frame image formats in input directory: found `.{first}` and `.{extension}` ({}); \
                 use a single frame format",
                path.display()
            ));
        }
    }
    Ok(first)
}

fn ensure_ffmpeg_available() -> Result<(), String> {
    match ProcessCommand::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
    {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!(
            "`ffmpeg` is not usable in this environment (version check exited with {status})"
        )),
        Err(error) => Err(format!(
            "`ffmpeg` is required for `rastr stitch` but could not be started: {error}. \
             Install ffmpeg and ensure it is on PATH."
        )),
    }
}

fn write_stdout(text: &str) -> Result<(), String> {
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(text.as_bytes())
        .and_then(|()| stdout.flush())
        .map_err(|error| format!("failed to write to stdout: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_path(name: &str) -> PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "rastr-cli-test-{}-{}-{}",
            std::process::id(),
            id,
            name
        ))
    }

    #[test]
    fn asm_then_disasm_round_trips_via_files() -> Result<(), String> {
        let rir =
            "rastr-ir 0\nframe 5\nrate 24/1\nsize 2x2\nclear #102030\nblit_rect 0 0 1 1 #abcdef\n";
        let rir_path = temp_path("in.rir");
        let rbc_path = temp_path("out.rbc");
        let _ = fs::remove_file(&rir_path);
        let _ = fs::remove_file(&rbc_path);

        fs::write(&rir_path, rir).map_err(|e| e.to_string())?;
        cmd_asm(&rir_path, &rbc_path)?;
        let bytes = read_bytes(&rbc_path)?;
        let program = decode_rbc(&bytes).map_err(|e| e.to_string())?;
        assert_eq!(disasm(&program), rir);

        let _ = fs::remove_file(&rir_path);
        let _ = fs::remove_file(&rbc_path);
        Ok(())
    }

    #[test]
    fn inspect_rejects_invalid_rbc() -> Result<(), String> {
        let path = temp_path("bad.rbc");
        let _ = fs::remove_file(&path);
        fs::write(&path, b"not rbc").map_err(|e| e.to_string())?;
        assert!(cmd_inspect(&path).is_err());
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn inspect_summarizes_valid_rbc() -> Result<(), String> {
        let program = rastr_ir::FrameProgram {
            header: rastr_ir::FrameHeader {
                width: 8,
                height: 6,
                frame_index: 3,
                rate: rastr_ir::Rational { num: 25, den: 1 },
            },
            ops: vec![rastr_ir::Op::Clear {
                rgb: rastr_ir::Rgb([1, 2, 3]),
            }],
        };
        let bytes = encode_rbc(&program).map_err(|e| e.to_string())?;
        let path = temp_path("inspect.rbc");
        let _ = fs::remove_file(&path);
        fs::write(&path, &bytes).map_err(|e| e.to_string())?;
        assert!(cmd_inspect(&path).is_ok());
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn parse_fps_accepts_rationals_and_rejects_bad_input() {
        assert_eq!(parse_fps("30/1"), Ok((30, 1)));
        assert_eq!(parse_fps("30000/1001"), Ok((30000, 1001)));
        assert!(parse_fps("30").is_err());
        assert!(parse_fps("0/1").is_err());
        assert!(parse_fps("30/0").is_err());
        assert!(parse_fps("30/1/1").is_err());
        assert!(parse_fps("abc/1").is_err());
    }

    #[test]
    fn frame_number_width_zero_pads_with_six_digit_minimum() {
        assert_eq!(frame_number_width(1), 6);
        assert_eq!(frame_number_width(9), 6);
        assert_eq!(frame_number_width(10), 6);
        assert_eq!(frame_number_width(60), 6);
        assert_eq!(frame_number_width(100), 6);
        assert_eq!(frame_number_width(101), 6);
        assert_eq!(frame_number_width(1_000_001), 7);
        assert_eq!(frame_number_width(u64::MAX), 20);
    }

    #[test]
    fn render_ppm_output_matches_execute_rbc() -> Result<(), String> {
        let program = rastr_ir::FrameProgram {
            header: rastr_ir::FrameHeader {
                width: 2,
                height: 2,
                frame_index: 0,
                rate: rastr_ir::Rational { num: 30, den: 1 },
            },
            ops: vec![rastr_ir::Op::Clear {
                rgb: rastr_ir::Rgb([10, 20, 30]),
            }],
        };
        let rbc = encode_rbc(&program).map_err(|e| e.to_string())?;
        let rbc_path = temp_path("render.rbc");
        let out_path = temp_path("render.ppm");
        let _ = fs::remove_file(&rbc_path);
        let _ = fs::remove_file(&out_path);
        fs::write(&rbc_path, &rbc).map_err(|e| e.to_string())?;

        cmd_render(&rbc_path, &out_path, None, None)?;
        let rendered = read_bytes(&out_path)?;
        let (header, rgb) = rastr_backend::execute_rbc(&rbc).map_err(|e| e.to_string())?;
        let expected = encode_image(&rgb, header.width, header.height, ImageFormat::Ppm)
            .map_err(|e| e.to_string())?;
        assert_eq!(rendered, expected);

        let _ = fs::remove_file(&rbc_path);
        let _ = fs::remove_file(&out_path);
        Ok(())
    }
}
