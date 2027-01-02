//! The `rastr` command-line binary.
//!
//! Frozen v0.1 core commands:
//! - `disasm <input.rbc>` — decode canonical bitcode and print `.rir` text.
//! - `asm <input.rir> -o <output.rbc>` — assemble `.rir` to canonical `.rbc`.
//! - `inspect <input.rbc|input.rseq>` — validate `.rbc` or `.rseq` and print a summary.
//! - `render <input.rbc|input.rir|input.rseq> -o <output> [--frame <N>] [--cache-dir <dir>]`
//!   — render one frame (or one `.rseq` frame) to PPM or PNG, optionally
//!   through the content-addressed cache.
//! - `stitch --input-dir <dir> --fps <num/den> -o <output.mp4> [--crf <0..=51>] [--preset <name>]`
//!   — stitch ordered frame images into an MP4 via `ffmpeg`.
//! - `stitch <input.rseq> -o <output.mp4>` — render `.rseq` frames through the
//!   content-addressed cache and mux embedded audio when present.
//! - `pack --input-dir <dir> [--audio <audio.wav>] -o <output.rseq>` — pack
//!   ordered `frame_*.rbc` files into a canonical `.rseq` container.
//! - `compile <scene.yaml> --out-dir <dir> [--emit-rseq <out.rseq>] ...` —
//!   compile YAML into Layer 0 `.rbc` frames (and optional render/audio/stitch).
//! - `schema [--kind scene|plan|scopes|all]` — print deterministic JSON Schema
//!   documents for scene YAML, `--plan` line records, and the scopes report.
//! - `build <main.yaml> [--render] [--out-dir <dir>] [--cache-dir <dir>] [--gpu] [--stitch]`
//!   — build a multi-file project: compile/load each group's content-addressed
//!   `.rseq` cache object, link the groups into one IR v0.2 resource pool, and
//!   optionally write linked `frame_*.rbc`, rendered `.ppm`, and stitched `.mp4`
//!   output.
//!
//! The high-level YAML commands (`validate`, `plan`) remain stubs that fail
//! loudly with an explicit not-implemented error.

#![warn(missing_docs)]

mod schema;

use clap::{Parser, Subcommand, ValueEnum};
use rastr_backend::{AovBuffersV2, AovPassV2, visualize_aov};
use rastr_cache::{FrameCache, ImageFormat, encode_image};
use rastr_compiler::emit_v2::V2SceneCompiler;
use rastr_compiler::{
    CompileError, ProjectBuild, compile_scene_streaming, compile_scene_with_base_dir, plan_summary,
};
use rastr_ir::v2::{OpV2, PostOpV2, ResourcePoolV2, decode_rbc_v2, encode_rbc_v2};
use rastr_ir::{RseqWriter, asm, decode_rbc, decode_rseq, disasm, encode_rbc, read_rseq_file};
use rastr_ir::{decode_rseq_v2, encode_rseq_v2};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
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
        /// Optional H.264 Constant Rate Factor (`0..=51`) passed to `ffmpeg`.
        #[arg(long)]
        crf: Option<u8>,
        /// Optional H.264 encoding preset passed to `ffmpeg`.
        #[arg(long)]
        preset: Option<String>,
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
        /// GOP checkpoint interval in frames for `.rseq` v2 delta encoding
        /// (default 24; `1` disables deltas).
        #[arg(long)]
        gop_size: Option<u32>,
        /// Worker threads for parallel frame compilation (default: available parallelism; >= 1).
        #[arg(long)]
        jobs: Option<usize>,
        /// Compile the scene through the undrawn IR v0.2 emitter.
        #[arg(long)]
        emit_v2: bool,
        /// Execute IR v0.2 frames on the optional `wgpu` GPU backend (requires the `gpu` feature).
        #[arg(long)]
        gpu: bool,
        /// Comma-separated AOV passes to export (`depth,normal,albedo,emission,velocity`;
        /// requires `--emit-v2 --render`; writes `<out-dir>/aov/<pass>/frame_*.ppm`).
        #[arg(long)]
        aov: Option<String>,
    },
    /// Render a `.rseq` v2 container to an MP4 using the CPU golden or GPU executor.
    StitchV2 {
        /// Path to the input `.rseq` v2 container.
        input: PathBuf,
        /// Path to the output `.mp4` file.
        #[arg(short, long)]
        output: PathBuf,
        /// Execute frames on the optional `wgpu` GPU backend (requires the `gpu` feature).
        #[arg(long)]
        gpu: bool,
        /// Optional H.264 Constant Rate Factor (`0..=51`) passed to `ffmpeg`.
        #[arg(long)]
        crf: Option<u8>,
        /// Optional H.264 encoding preset passed to `ffmpeg`.
        #[arg(long)]
        preset: Option<String>,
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
    /// Compute headless color scopes and print deterministic JSON.
    Scopes {
        /// Input image (`.ppm` / `.png`) or IR frame (`.rbc`, `.rir`, `.rseq`).
        input: PathBuf,
        /// Zero-based frame index for `.rseq` v2 containers (defaults to 0).
        #[arg(long)]
        frame: Option<u64>,
        /// Emit compact single-line JSON instead of pretty JSON.
        #[arg(long)]
        compact: bool,
    },
    /// Print deterministic JSON Schema documents for scene YAML, plan lines, and scopes.
    Schema {
        /// Schema document to print: `scene`, `plan`, `scopes`, or `all`.
        #[arg(long, value_enum, default_value_t = SchemaKind::All)]
        kind: SchemaKind,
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
    /// Build a multi-file project (`main.yaml`): compile/link cached group
    /// `.rseq` objects, and optionally emit frames and rendered images.
    Build {
        /// Path to the project `main.yaml` manifest.
        input: PathBuf,
        /// Directory for linked `frame_*.rbc` (and rendered `frame_*.ppm`) output.
        /// Required with `--render`; when omitted no frames are written.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Directory for per-group `.rseq` cache objects (defaults to
        /// `<manifest-dir>/.rastr-cache`).
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Execute linked IR v0.2 frames on the optional `wgpu` GPU backend
        /// (requires the `gpu` feature and `--render`).
        #[arg(long)]
        gpu: bool,
        /// Render each linked frame to PPM in `--out-dir` (requires `--out-dir`).
        #[arg(long)]
        render: bool,
        /// Stitch rendered PPM frames into an `.mp4` using `ffmpeg` (requires
        /// `--render`). With no path, writes `<out-dir>/output.mp4`.
        #[arg(long, num_args = 0..=1, default_missing_value = "", value_name = "MP4")]
        stitch: Option<String>,
        /// Comma-separated AOV passes to export (`depth,normal,albedo,emission,velocity`;
        /// requires `--render`; writes `<out-dir>/aov/<pass>/frame_*.ppm`).
        #[arg(long)]
        aov: Option<String>,
    },
}

/// Which schema document `rastr schema` prints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SchemaKind {
    /// Scene YAML JSON Schema.
    Scene,
    /// Deterministic `--plan` line grammar JSON Schema.
    Plan,
    /// Color scopes report JSON Schema.
    Scopes,
    /// Combined object containing `scene`, `plan`, and `scopes` schemas.
    All,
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
            crf,
            preset,
        } => cmd_stitch(
            input.as_deref(),
            input_dir.as_deref(),
            fps.as_deref(),
            &output,
            crf,
            preset.as_deref(),
        ),
        Command::Compile {
            input,
            out_dir,
            plan,
            render,
            cache_dir,
            stitch,
            emit_rseq,
            gop_size,
            jobs,
            emit_v2,
            gpu,
            aov,
        } => cmd_compile(CompileOptions {
            input: &input,
            out_dir: out_dir.as_deref(),
            plan,
            render,
            cache_dir: cache_dir.as_deref(),
            stitch: stitch.as_deref(),
            emit_rseq: emit_rseq.as_deref(),
            gop_size,
            jobs,
            emit_v2,
            gpu,
            aov: aov.as_deref(),
        }),
        Command::StitchV2 {
            input,
            output,
            gpu,
            crf,
            preset,
        } => cmd_stitch_v2(&input, &output, gpu, crf, preset.as_deref()),
        Command::Pack {
            input_dir,
            audio,
            output,
        } => cmd_pack(&input_dir, audio.as_deref(), &output),
        Command::Scopes {
            input,
            frame,
            compact,
        } => cmd_scopes(&input, frame, compact),
        Command::Schema { kind } => cmd_schema(kind),
        Command::Validate { input } => Err(format!(
            "`validate` is not implemented yet (input: {})",
            input.display()
        )),
        Command::Plan { input } => Err(format!(
            "`plan` is not implemented yet (input: {})",
            input.display()
        )),
        Command::Build {
            input,
            out_dir,
            cache_dir,
            gpu,
            render,
            stitch,
            aov,
        } => cmd_build(BuildOptions {
            input: &input,
            out_dir: out_dir.as_deref(),
            cache_dir: cache_dir.as_deref(),
            gpu,
            render,
            stitch: stitch.as_deref(),
            aov: aov.as_deref(),
        }),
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

fn cmd_scopes(input: &Path, frame: Option<u64>, compact: bool) -> Result<(), String> {
    let bytes = read_bytes(input)?;
    let extension = input
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let scopes = if extension == "ppm" || extension == "png" {
        let decoded = rastr_cache::decode_image(&bytes)
            .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
        rastr_backend::compute_scopes_rgb(&decoded.rgb, decoded.width, decoded.height)
            .map_err(|error| format!("failed to compute scopes: {error}"))?
    } else if bytes.starts_with(b"RSV2") {
        let container = decode_rseq_v2(&bytes)
            .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
        let frame_index = usize::try_from(frame.unwrap_or(0))
            .map_err(|_| "frame index does not fit usize".to_string())?;
        let program = container.frames.get(frame_index).ok_or_else(|| {
            format!(
                "frame {frame_index} is out of range for `{}` ({} frames)",
                input.display(),
                container.frames.len()
            )
        })?;
        let rgba = rastr_backend::execute_frame_v2_with_validated_pool(program, &container.pool)
            .map_err(|error| format!("failed to render frame {frame_index}: {error}"))?;
        rastr_backend::compute_scopes_rgba(&rgba, container.width, container.height)
            .map_err(|error| format!("failed to compute scopes: {error}"))?
    } else if bytes.starts_with(b"RBV2") {
        let program = decode_rbc_v2(&bytes)
            .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
        let rgba = rastr_backend::execute_frame_v2(&program, &ResourcePoolV2::new())
            .map_err(|error| format!("failed to render `{}`: {error}", input.display()))?;
        rastr_backend::compute_scopes_rgba(&rgba, program.header.width, program.header.height)
            .map_err(|error| format!("failed to compute scopes: {error}"))?
    } else if extension == "rir" {
        let text = read_text(input)?;
        let program = rastr_ir::asm(&text)
            .map_err(|error| format!("failed to assemble `{}`: {error}", input.display()))?;
        let rgb = rastr_backend::execute_frame(&program)
            .map_err(|error| format!("failed to render `{}`: {error}", input.display()))?;
        rastr_backend::compute_scopes_rgb(&rgb, program.header.width, program.header.height)
            .map_err(|error| format!("failed to compute scopes: {error}"))?
    } else {
        let program = rastr_ir::decode_rbc(&bytes)
            .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
        let rgb = rastr_backend::execute_frame(&program)
            .map_err(|error| format!("failed to render `{}`: {error}", input.display()))?;
        rastr_backend::compute_scopes_rgb(&rgb, program.header.width, program.header.height)
            .map_err(|error| format!("failed to compute scopes: {error}"))?
    };
    let json = if compact {
        scopes.to_json_compact()
    } else {
        scopes.to_json()
    }
    .map_err(|error| format!("failed to serialize scopes: {error}"))?;
    write_stdout(&format!("{json}\n"))
}

fn cmd_schema(kind: SchemaKind) -> Result<(), String> {
    let value = match kind {
        SchemaKind::Scene => schema::scene_schema(),
        SchemaKind::Plan => schema::plan_schema(),
        SchemaKind::Scopes => schema::scopes_schema(),
        SchemaKind::All => schema::all_schemas(),
    };
    let text = serde_json::to_string_pretty(&value)
        .map_err(|error| format!("failed to serialize schema: {error}"))?;
    write_stdout(&format!("{text}\n"))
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

fn resolve_jobs(jobs: Option<usize>) -> Result<usize, String> {
    match jobs {
        Some(0) => Err("invalid `--jobs 0`: expected an integer >= 1".to_string()),
        Some(count) => Ok(count),
        None => std::thread::available_parallelism()
            .map(|count| count.get())
            .map_err(|error| {
                format!(
                    "could not determine available parallelism ({error}); pass `--jobs <N>` explicitly"
                )
            }),
    }
}

struct CompileOptions<'a> {
    input: &'a Path,
    out_dir: Option<&'a Path>,
    plan: bool,
    render: bool,
    cache_dir: Option<&'a Path>,
    stitch: Option<&'a Path>,
    emit_rseq: Option<&'a Path>,
    gop_size: Option<u32>,
    jobs: Option<usize>,
    emit_v2: bool,
    gpu: bool,
    aov: Option<&'a str>,
}

fn cmd_compile(options: CompileOptions<'_>) -> Result<(), String> {
    if options.emit_v2 {
        return cmd_compile_v2(options);
    }
    if options.gpu {
        return Err("`--gpu` requires `--emit-v2`".to_string());
    }
    if options.gop_size.is_some() {
        return Err("`--gop-size` requires `--emit-v2 --emit-rseq`".to_string());
    }
    if options.aov.is_some() {
        return Err("`--aov` requires `--emit-v2 --render`".to_string());
    }
    let CompileOptions {
        input,
        out_dir,
        plan,
        render,
        cache_dir,
        stitch,
        emit_rseq,
        gop_size: _,
        jobs,
        emit_v2: _,
        gpu: _,
        aov: _,
    } = options;
    let jobs = resolve_jobs(jobs)?;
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
                 --render, --cache-dir, --stitch, or `--emit-rseq`"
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
    if render && out_dir.is_none() {
        return Err("`--render` requires `--out-dir <dir>`".to_string());
    }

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

    let temp_rseq_path = emit_rseq.map(|path| {
        let extension = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("rseq");
        path.with_extension(format!("{extension}.tmp.{}", std::process::id()))
    });
    let mut hits = 0_usize;
    let mut misses = 0_usize;
    let stream_result: Result<(), String> = (|| {
        let mut rseq_writer: Option<RseqWriter<BufWriter<File>>> = match &temp_rseq_path {
            Some(temp_path) => {
                let file = File::create(temp_path).map_err(|error| {
                    format!("failed to create `{}`: {error}", temp_path.display())
                })?;
                Some(RseqWriter::new(BufWriter::new(file)).map_err(|error| {
                    format!("failed to start `{}`: {error}", temp_path.display())
                })?)
            }
            None => None,
        };
        if let Some(out_dir) = out_dir {
            fs::create_dir_all(out_dir)
                .map_err(|error| format!("failed to create `{}`: {error}", out_dir.display()))?;
        }
        let cache = if render {
            let default_cache = out_dir
                .map(|dir| dir.join("cache"))
                .unwrap_or_else(|| PathBuf::from("cache"));
            let cache_path = cache_dir.unwrap_or(&default_cache);
            Some(FrameCache::open(cache_path).map_err(|error| {
                format!("failed to open cache `{}`: {error}", cache_path.display())
            })?)
        } else {
            None
        };
        let width = frame_number_width(scene.frames);
        compile_scene_streaming(&scene, jobs, |frame_index, rbc_bytes| {
            if let Some(out_dir) = out_dir {
                let rbc_path = out_dir.join(format!("frame_{frame_index:0width$}.rbc"));
                write_file(&rbc_path, rbc_bytes)
                    .map_err(|error| CompileError::ParallelCompile { message: error })?;
                if let Some(cache) = &cache {
                    let result = cache
                        .get_or_render_rbc(rbc_bytes, ImageFormat::Ppm)
                        .map_err(|error| CompileError::ParallelCompile {
                            message: format!("failed to render frame {frame_index}: {error}"),
                        })?;
                    if result.hit {
                        hits += 1;
                    } else {
                        misses += 1;
                    }
                    let ppm_path = out_dir.join(format!("frame_{frame_index:0width$}.ppm"));
                    write_file(&ppm_path, &result.bytes)
                        .map_err(|error| CompileError::ParallelCompile { message: error })?;
                }
            }
            if let Some(writer) = rseq_writer.as_mut() {
                writer.push_frame(rbc_bytes)?;
            }
            Ok(())
        })
        .map_err(|error| format!("failed to compile `{}`: {error}", input.display()))?;

        if let Some(writer) = rseq_writer.take() {
            let (mut buffered, _stats) = writer
                .finish(audio_wav.as_deref())
                .map_err(|error| format!("failed to pack `.rseq`: {error}"))?;
            buffered
                .flush()
                .map_err(|error| format!("failed to flush `.rseq`: {error}"))?;
            drop(buffered);
            if let (Some(temp_path), Some(output_path)) = (&temp_rseq_path, emit_rseq) {
                fs::rename(temp_path, output_path).map_err(|error| {
                    format!(
                        "failed to finalize `{}` from `{}`: {error}",
                        output_path.display(),
                        temp_path.display()
                    )
                })?;
            }
        }
        Ok(())
    })();
    if stream_result.is_err() {
        if let Some(temp_path) = &temp_rseq_path {
            let _ = fs::remove_file(temp_path);
        }
    }
    stream_result?;

    if render {
        write_stdout(&format!(
            "rendered {hits} cache hits, {misses} cache misses\n"
        ))?;
    }

    if let Some(out_dir) = out_dir {
        if render {
            if let Some(wav) = &audio_wav {
                let audio_path = out_dir.join("audio.wav");
                write_file(&audio_path, wav)?;
            }
        }
        if let Some(output) = stitch {
            let fps = format!("{}/{}", scene.fps.num, scene.fps.den);
            cmd_stitch(None, Some(out_dir), Some(&fps), output, None, None)?;
        }
    }

    Ok(())
}

struct BuildOptions<'a> {
    input: &'a Path,
    out_dir: Option<&'a Path>,
    cache_dir: Option<&'a Path>,
    gpu: bool,
    render: bool,
    stitch: Option<&'a str>,
    aov: Option<&'a str>,
}

fn parse_aov_passes(raw: &str) -> Result<Vec<AovPassV2>, String> {
    if raw.trim().is_empty() {
        return Err(
            "`--aov` requires a comma-separated list of passes: depth, normal, albedo, emission, velocity"
                .to_string(),
        );
    }
    let mut passes = Vec::new();
    for token in raw.split(',') {
        let token = token.trim();
        if token.is_empty() {
            return Err(format!("`--aov` contains an empty pass name in `{raw}`"));
        }
        let Some(pass) = AovPassV2::parse_token(token) else {
            return Err(format!(
                "unknown `--aov` pass `{token}`; expected depth, normal, albedo, emission, or velocity"
            ));
        };
        if passes.contains(&pass) {
            return Err(format!("duplicate `--aov` pass `{token}`"));
        }
        passes.push(pass);
    }
    Ok(passes)
}

fn write_aov_outputs(
    out_dir: &Path,
    frame_index: u64,
    width_digits: usize,
    buffers: &AovBuffersV2,
) -> Result<(), String> {
    for pass in AovPassV2::all() {
        let Some(data) = buffers.get(pass) else {
            continue;
        };
        let rgb = visualize_aov(pass, buffers.width, buffers.height, data);
        let expected = (buffers.width as usize)
            .checked_mul(buffers.height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| "AOV buffer dimensions overflow".to_string())?;
        if rgb.len() != expected {
            return Err(format!(
                "AOV pass `{}` plane length {} does not match {}x{}",
                pass.token(),
                data.len(),
                buffers.width,
                buffers.height
            ));
        }
        let pass_dir = out_dir.join("aov").join(pass.token());
        fs::create_dir_all(&pass_dir)
            .map_err(|error| format!("failed to create `{}`: {error}", pass_dir.display()))?;
        let mut ppm = format!("P6\n{} {}\n255\n", buffers.width, buffers.height).into_bytes();
        ppm.extend_from_slice(&rgb);
        let path = pass_dir.join(format!("frame_{frame_index:0width_digits$}.ppm"));
        write_file(&path, &ppm)?;
    }
    Ok(())
}

/// Builds a multi-file project manifest, printing deterministic per-group
/// cache lines and linking all group frames into one IR v0.2 resource pool.
fn cmd_build(options: BuildOptions<'_>) -> Result<(), String> {
    let BuildOptions {
        input,
        out_dir,
        cache_dir,
        gpu,
        render,
        stitch,
        aov,
    } = options;
    ensure_v2_backend(gpu)?;
    let aov_passes = match aov {
        Some(raw) => {
            if !render {
                return Err("`--aov` requires `--render`".to_string());
            }
            parse_aov_passes(raw)?
        }
        None => Vec::new(),
    };
    if gpu && !render {
        return Err("`--gpu` requires `--render`".to_string());
    }
    if render && out_dir.is_none() {
        return Err("`--render` requires `--out-dir <dir>`".to_string());
    }
    if stitch.is_some() && !render {
        return Err(
            "`--stitch` requires `--render` so that PPM frames exist to stitch".to_string(),
        );
    }
    let stitch_output: Option<PathBuf> = match (stitch, out_dir) {
        (None, _) => None,
        (Some(""), Some(dir)) => Some(dir.join("output.mp4")),
        (Some(path), _) => Some(PathBuf::from(path)),
    };
    let build = rastr_compiler::build_project(input, cache_dir)
        .map_err(|error| format!("failed to build `{}`: {error}", input.display()))?;
    let ProjectBuild { linked, report } = build;
    for group in &report.groups {
        write_stdout(&format!(
            "group {} cache_key {} {}\n",
            group.name,
            group.cache_key,
            if group.hit {
                "cache hit"
            } else {
                "cache miss (compiled)"
            }
        ))?;
    }
    let width_digits = frame_number_width(u64::try_from(linked.frames.len()).unwrap_or(0));
    if let Some(out_dir) = out_dir {
        fs::create_dir_all(out_dir)
            .map_err(|error| format!("failed to create `{}`: {error}", out_dir.display()))?;
    }
    #[cfg(feature = "gpu")]
    let mut gpu_executor = if gpu {
        Some(
            rastr_backend::GpuExecutorV2::new()
                .map_err(|error| format!("failed to initialize GPU backend: {error}"))?,
        )
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    let mut gpu_executor = ();
    if let Some(out_dir) = out_dir {
        for (frame_index, program) in linked.frames.iter().enumerate() {
            let rbc = encode_rbc_v2(program)
                .map_err(|error| format!("failed to encode linked frame {frame_index}: {error}"))?;
            let rbc_path = out_dir.join(format!("frame_{frame_index:0width_digits$}.rbc"));
            write_file(&rbc_path, &rbc)?;
            if render {
                #[cfg(feature = "gpu")]
                let (rgba, aov_buffers) = match gpu_executor.as_mut() {
                    Some(executor) => {
                        if aov_passes.is_empty() {
                            (
                                executor
                                    .execute_with_validated_pool(program, &linked.pool)
                                    .map_err(|error| {
                                        format!(
                                            "failed to render linked frame {frame_index}: {error}"
                                        )
                                    })?,
                                None,
                            )
                        } else {
                            let (beauty, buffers) = executor
                                .execute_with_validated_pool_aov(program, &linked.pool, &aov_passes)
                                .map_err(|error| {
                                    format!("failed to render linked frame {frame_index}: {error}")
                                })?;
                            (beauty, Some(buffers))
                        }
                    }
                    None => {
                        if aov_passes.is_empty() {
                            (
                                rastr_backend::execute_frame_v2_with_validated_pool(
                                    program,
                                    &linked.pool,
                                )
                                .map_err(|error| {
                                    format!("failed to render linked frame {frame_index}: {error}")
                                })?,
                                None,
                            )
                        } else {
                            let (beauty, buffers) =
                                rastr_backend::execute_frame_v2_with_validated_pool_aov(
                                    program,
                                    &linked.pool,
                                    &aov_passes,
                                )
                                .map_err(|error| {
                                    format!("failed to render linked frame {frame_index}: {error}")
                                })?;
                            (beauty, Some(buffers))
                        }
                    }
                };
                #[cfg(not(feature = "gpu"))]
                let (rgba, aov_buffers) = {
                    let _ = &mut gpu_executor;
                    if aov_passes.is_empty() {
                        (
                            rastr_backend::execute_frame_v2_with_validated_pool(
                                program,
                                &linked.pool,
                            )
                            .map_err(|error| {
                                format!("failed to render linked frame {frame_index}: {error}")
                            })?,
                            None,
                        )
                    } else {
                        let (beauty, buffers) =
                            rastr_backend::execute_frame_v2_with_validated_pool_aov(
                                program,
                                &linked.pool,
                                &aov_passes,
                            )
                            .map_err(|error| {
                                format!("failed to render linked frame {frame_index}: {error}")
                            })?;
                        (beauty, Some(buffers))
                    }
                };
                let mut ppm = format!("P6\n{} {}\n255\n", linked.width, linked.height).into_bytes();
                for pixel in rgba.chunks_exact(4) {
                    ppm.extend_from_slice(&pixel[..3]);
                }
                let ppm_path = out_dir.join(format!("frame_{frame_index:0width_digits$}.ppm"));
                write_file(&ppm_path, &ppm)?;
                if let Some(buffers) = aov_buffers {
                    let frame_index_u64 = u64::try_from(frame_index)
                        .map_err(|_| "linked frame index does not fit u64".to_string())?;
                    write_aov_outputs(out_dir, frame_index_u64, width_digits, &buffers)?;
                }
            }
        }
        if render {
            if let Some(wav) = &linked.audio_wav {
                write_file(&out_dir.join("audio.wav"), wav)?;
            }
            if let Some(output) = &stitch_output {
                let fps = format!("{}/{}", linked.fps.num, linked.fps.den);
                cmd_stitch(None, Some(out_dir), Some(&fps), output, None, None)?;
                write_stdout(&format!("stitched {}\n", output.display()))?;
            }
        }
    }
    let backend_name = if render {
        if gpu { "wgpu-gpu" } else { "cpu-v2" }
    } else {
        "none"
    };
    if let Some(out_dir) = out_dir {
        if render && !aov_passes.is_empty() {
            let tokens: Vec<&str> = aov_passes.iter().map(|pass| pass.token()).collect();
            write_stdout(&format!(
                "aov passes {} dir {}\n",
                tokens.join(","),
                out_dir.join("aov").display()
            ))?;
        }
    }
    write_stdout(&format!(
        "summary groups {} compiled {} cached {} linked_frames {} frames_compiled {} pool_textures {} backend {}\n",
        report.groups.len(),
        report.compiled_groups,
        report.cached_groups,
        report.linked_frames,
        report.frames_compiled,
        linked.pool.textures.len(),
        backend_name
    ))
}

fn ensure_v2_backend(gpu: bool) -> Result<(), String> {
    if gpu && !cfg!(feature = "gpu") {
        return Err(
            "`--gpu` requires the `gpu` Cargo feature; rebuild with `cargo build --features gpu`"
                .to_string(),
        );
    }
    Ok(())
}

fn cmd_compile_v2(options: CompileOptions<'_>) -> Result<(), String> {
    let CompileOptions {
        input,
        out_dir,
        plan,
        render,
        cache_dir,
        stitch,
        emit_rseq,
        gop_size,
        jobs,
        emit_v2: _,
        gpu,
        aov,
    } = options;
    ensure_v2_backend(gpu)?;
    let aov_passes = match aov {
        Some(raw) => {
            if plan {
                return Err("`--plan` cannot be combined with `--aov`".to_string());
            }
            if !render {
                return Err("`--aov` requires `--render`".to_string());
            }
            parse_aov_passes(raw)?
        }
        None => Vec::new(),
    };
    if gop_size == Some(0) {
        return Err("`--gop-size` must be > 0".to_string());
    }
    if let Some(jobs) = jobs {
        if jobs != 1 {
            return Err(format!(
                "`--emit-v2` compiles frames sequentially; pass `--jobs 1` or omit `--jobs` (got {jobs})"
            ));
        }
    }
    if cache_dir.is_some() {
        return Err(
            "`--cache-dir` is only supported for the v0.1 frame cache; omit it with `--emit-v2`"
                .to_string(),
        );
    }
    let yaml = read_text(input)?;
    let scene_dir = input
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let scene = compile_scene_with_base_dir(&yaml, scene_dir)
        .map_err(|error| format!("failed to compile `{}`: {error}", input.display()))?;

    if plan {
        if render || stitch.is_some() || out_dir.is_some() || emit_rseq.is_some() || gpu {
            return Err(
                "`--plan` prints the plan summary and exits; do not combine it with `--out-dir`, \
                 --render, --cache-dir, --stitch, `--emit-rseq`, or `--gpu`"
                    .to_string(),
            );
        }
        let mut compiler = V2SceneCompiler::new(&scene)
            .map_err(|error| format!("failed to compile `{}`: {error}", input.display()))?;
        let program = compiler
            .compile_frame(0)
            .map_err(|error| format!("failed to compile `{}`: {error}", input.display()))?;
        let mut summary = format!(
            "ir v0.2\ncanvas {}x{}\nfps {}/{}\nframes {}\nbackground #{:02x}{:02x}{:02x}\nexpanded {}\nframe0_ops {}\nframe0_textures {}\nframe0_environment {}\nframe0_meshes {}\nframe0_instances {}\nframe0_luts {}\nframe0_curves {}\nframe0_shaders {}\npost_effects {}\n",
            scene.width,
            scene.height,
            scene.fps.num,
            scene.fps.den,
            scene.frames,
            scene.background.0[0],
            scene.background.0[1],
            scene.background.0[2],
            rastr_compiler::expand(&scene)
                .map_err(|error| format!("failed to expand `{}`: {error}", input.display()))?
                .len(),
            program.ops.len(),
            compiler.pool().textures.len(),
            compiler.pool().environments.len(),
            compiler.pool().meshes.len(),
            compiler.pool().instances.len(),
            compiler.pool().luts.len(),
            compiler.pool().curves.len(),
            compiler.pool().shaders.len(),
            scene.post_effects.len()
        );
        summary.push_str(&rastr_compiler::post_effect_plan_lines(&scene.post_effects));
        let has_pbr_mesh = program
            .ops
            .iter()
            .any(|op| matches!(op, OpV2::DrawMesh3D(_) | OpV2::DrawMesh3DInstanced(_)));
        for op in &program.ops {
            match op {
                OpV2::SetLighting(lighting) => {
                    let dir = match &lighting.directional {
                        Some(dir) => format!(
                            "dir={:?} color={:?} intensity={:?} cast_shadow={}",
                            dir.dir, dir.color, dir.intensity, dir.cast_shadow
                        ),
                        None => "none".to_string(),
                    };
                    let environment = match &lighting.environment {
                        Some(reference) => {
                            format!("slot={} intensity={:?}", reference.map, reference.intensity)
                        }
                        None => "none".to_string(),
                    };
                    summary.push_str(&format!(
                        "lighting directional=({dir}) ambient_color={:?} ambient_intensity={:?} environment=({environment}) shadow_map_size={}\n",
                        lighting.ambient.color, lighting.ambient.intensity, lighting.shadow_map_size
                    ));
                }
                OpV2::DrawMesh3D(mesh) => {
                    summary.push_str(&format!(
                        "pbr_mesh slot={} base_color={:?} metallic={:?} roughness={:?} emissive={:?} base_color_texture={:?} metallic_roughness_texture={:?} normal_map={:?} normal_scale={:?} opacity={} depth_test={}\n",
                        mesh.mesh,
                        mesh.material.base_color,
                        mesh.material.metallic,
                        mesh.material.roughness,
                        mesh.material.emissive,
                        mesh.material.base_color_texture,
                        mesh.material.metallic_roughness_texture,
                        mesh.material.normal_map,
                        mesh.material.normal_scale,
                        mesh.opacity,
                        mesh.depth_test
                    ));
                }
                OpV2::DrawMesh3DInstanced(mesh) => {
                    let instance_count = compiler
                        .pool()
                        .instance_buffer(mesh.instances)
                        .map(|buffer| buffer.instances.len())
                        .unwrap_or(0);
                    summary.push_str(&format!(
                        "pbr_mesh_instanced slot={} instance_buffer={} instances={} base_color={:?} metallic={:?} roughness={:?} emissive={:?} base_color_texture={:?} metallic_roughness_texture={:?} normal_map={:?} normal_scale={:?} opacity={} depth_test={} transform=world*T(pos)*Rx(rot_x)*Ry(rot_y)*Rz(rot_z)*S(scale) tint=per_instance_linear_rgba(base_color,emissive,opacity)\n",
                        mesh.mesh,
                        mesh.instances,
                        instance_count,
                        mesh.material.base_color,
                        mesh.material.metallic,
                        mesh.material.roughness,
                        mesh.material.emissive,
                        mesh.material.base_color_texture,
                        mesh.material.metallic_roughness_texture,
                        mesh.material.normal_map,
                        mesh.material.normal_scale,
                        mesh.opacity,
                        mesh.depth_test
                    ));
                }
                _ => {}
            }
        }
        for op in &program.ops {
            match op {
                OpV2::DrawCustom3D(draw) => {
                    let shader_stage = compiler
                        .pool()
                        .shader(draw.shader)
                        .map(|shader| shader.stage.token())
                        .unwrap_or("missing");
                    summary.push_str(&format!(
                        "custom_shader_3d slot={} stage={shader_stage} instances={} seed={} bounds_min={:?} bounds_max={:?} size_world={:?} speed={:?} params={:?} depth_test={}\n",
                        draw.shader,
                        draw.instances,
                        draw.seed,
                        draw.bounds_min,
                        draw.bounds_max,
                        draw.size_world,
                        draw.speed,
                        draw.params,
                        draw.depth_test
                    ));
                }
                OpV2::PostOp(PostOpV2::HdrBloom {
                    threshold,
                    intensity,
                    radius,
                }) => {
                    summary.push_str(&format!(
                        "hdr_bloom threshold={threshold:?} intensity={intensity:?} radius={radius:?} bright_pass=max(r,g,b)>(threshold>1.0) kernel=separable_gaussian(sigma=radius/2,half=ceil(3*sigma),clamped) combine=linear_rgb+bloom*intensity\n"
                    ));
                }
                OpV2::PostOp(PostOpV2::CustomShader { shader_id, params }) => {
                    let shader_stage = compiler
                        .pool()
                        .shader(*shader_id)
                        .map(|shader| shader.stage.token())
                        .unwrap_or("missing");
                    summary.push_str(&format!(
                        "custom_shader_post slot={} stage={shader_stage} params={:?} inputs=t_color,t_depth,t_velocity,s_input uniforms=[resolution,frame_index,fps,cam_pos,fov_deg,near,far,params[4]] gpu_only=true\n",
                        shader_id, params
                    ));
                }
                _ => {}
            }
        }
        if has_pbr_mesh {
            summary.push_str(
                "pbr shading=ggx_metallic_roughness normals=per_vertex_interpolated_renormalized shadows=3x3_pcf hdr=linear_unclamped_before_grade_and_tonemap\n",
            );
            let environment_slot = program.ops.iter().find_map(|op| match op {
                OpV2::SetLighting(lighting) => lighting.environment.as_ref().map(|e| e.map),
                _ => None,
            });
            if let Some(slot) = environment_slot {
                let (w, h) = compiler
                    .pool()
                    .environment(slot)
                    .map(|env| (env.width, env.height))
                    .unwrap_or((0, 0));
                summary.push_str(&format!(
                    "  pbr ibl=environment_hdr slot={slot} source={w}x{h} irradiance=cosine_hemisphere_64spp cube16x6 prefilter=ggx_importance_64spp cube16x6x5 brdf=split_sum_lut16x16 diffuse=base*(1-metallic)*irradiance specular=prefiltered*(f0*lut.x+lut.y) texture=base_srgb*base metallic_roughness=rgba.g_roughness*b_metallic normal_map=tangent_space_rgb2xyz*normal_scale\n",
                ));
            } else {
                summary.push_str(
                    "  pbr ibl=studio_gradient horizon_gain=0.9 sky_gradient_gain=0.5 diffuse_irradiance=horizon+gradient*(2/3)*n.y specular_reflection=horizon+gradient*mix(reflect_y,(2/3)*n.y,roughness^2) fresnel=f0+(max(1-roughness,f0)-f0)*(1-n.v)^5\n",
                );
            }
        }
        return write_stdout(&summary);
    }

    if out_dir.is_none() && emit_rseq.is_none() {
        return Err(
            "`rastr compile --emit-v2` requires `--out-dir <dir>` or `--emit-rseq <file>` unless `--plan` is given"
                .to_string(),
        );
    }
    if stitch.is_some() && !render {
        return Err(
            "`--stitch` requires `--render` so that PPM frames exist to stitch".to_string(),
        );
    }
    if render && out_dir.is_none() {
        return Err("`--render` requires `--out-dir <dir>`".to_string());
    }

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
    }
    let mut compiler = V2SceneCompiler::new(&scene)
        .map_err(|error| format!("failed to compile `{}`: {error}", input.display()))?;
    #[cfg(feature = "gpu")]
    let mut gpu_executor = if gpu {
        Some(
            rastr_backend::GpuExecutorV2::new()
                .map_err(|error| format!("failed to initialize GPU backend: {error}"))?,
        )
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    let mut gpu_executor = ();
    let width_digits = frame_number_width(scene.frames);
    let mut programs_for_rseq: Option<Vec<rastr_ir::v2::ProgramV2>> = if emit_rseq.is_some() {
        Some(Vec::with_capacity(
            usize::try_from(scene.frames).unwrap_or(0),
        ))
    } else {
        None
    };
    let started = std::time::Instant::now();
    for frame_index in 0..scene.frames {
        let program = compiler
            .compile_frame(frame_index)
            .map_err(|error| format!("failed to compile frame {frame_index}: {error}"))?;
        if let Some(out_dir) = out_dir {
            let rbc = encode_rbc_v2(&program)
                .map_err(|error| format!("failed to encode frame {frame_index}: {error}"))?;
            let rbc_path = out_dir.join(format!("frame_{frame_index:0width_digits$}.rbc"));
            write_file(&rbc_path, &rbc)?;
            if render {
                #[cfg(feature = "gpu")]
                let (rgba, aov_buffers) = match gpu_executor.as_mut() {
                    Some(executor) => {
                        if aov_passes.is_empty() {
                            (
                                executor
                                    .execute(&program, compiler.pool())
                                    .map_err(|error| {
                                        format!("failed to render frame {frame_index}: {error}")
                                    })?,
                                None,
                            )
                        } else {
                            let (beauty, buffers) = executor
                                .execute_aov(&program, compiler.pool(), &aov_passes)
                                .map_err(|error| {
                                    format!("failed to render frame {frame_index}: {error}")
                                })?;
                            (beauty, Some(buffers))
                        }
                    }
                    None => {
                        if aov_passes.is_empty() {
                            (
                                rastr_backend::execute_frame_v2(&program, compiler.pool())
                                    .map_err(|error| {
                                        format!("failed to render frame {frame_index}: {error}")
                                    })?,
                                None,
                            )
                        } else {
                            let (beauty, buffers) = rastr_backend::execute_frame_v2_aov(
                                &program,
                                compiler.pool(),
                                &aov_passes,
                            )
                            .map_err(|error| {
                                format!("failed to render frame {frame_index}: {error}")
                            })?;
                            (beauty, Some(buffers))
                        }
                    }
                };
                #[cfg(not(feature = "gpu"))]
                let (rgba, aov_buffers) = {
                    let _ = &mut gpu_executor;
                    if aov_passes.is_empty() {
                        (
                            rastr_backend::execute_frame_v2_with_validated_pool(
                                &program,
                                compiler.pool(),
                            )
                            .map_err(|error| {
                                format!("failed to render frame {frame_index}: {error}")
                            })?,
                            None,
                        )
                    } else {
                        let (beauty, buffers) = rastr_backend::execute_frame_v2_aov(
                            &program,
                            compiler.pool(),
                            &aov_passes,
                        )
                        .map_err(|error| {
                            format!("failed to render frame {frame_index}: {error}")
                        })?;
                        (beauty, Some(buffers))
                    }
                };
                let mut ppm = format!("P6\n{} {}\n255\n", scene.width, scene.height).into_bytes();
                for pixel in rgba.chunks_exact(4) {
                    ppm.extend_from_slice(&pixel[..3]);
                }
                let ppm_path = out_dir.join(format!("frame_{frame_index:0width_digits$}.ppm"));
                write_file(&ppm_path, &ppm)?;
                if let Some(buffers) = aov_buffers {
                    write_aov_outputs(out_dir, frame_index, width_digits, &buffers)?;
                }
            }
        }
        if let Some(list) = programs_for_rseq.as_mut() {
            list.push(program);
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    let backend_name = if gpu { "wgpu-gpu" } else { "cpu-v2" };
    println!(
        "compiled {} IR v0.2 frames via {} in {:.2}s ({} textures)",
        scene.frames,
        backend_name,
        elapsed,
        compiler.pool().textures.len()
    );

    if let Some(rseq_path) = emit_rseq {
        let programs = programs_for_rseq.as_deref().unwrap_or(&[]);
        let t_pack = std::time::Instant::now();
        let bytes = match gop_size {
            Some(gop_size) => rastr_ir::encode_rseq_v2_with_gop_size(
                programs,
                compiler.pool(),
                audio_wav.as_deref(),
                gop_size,
            ),
            None => encode_rseq_v2(programs, compiler.pool(), audio_wav.as_deref()),
        }
        .map_err(|error| format!("failed to pack `{}`: {error}", rseq_path.display()))?;
        write_file(rseq_path, &bytes)?;
        println!(
            "packed {} ({} bytes) in {:.2}s",
            rseq_path.display(),
            bytes.len(),
            t_pack.elapsed().as_secs_f64()
        );
    }
    if let Some(out_dir) = out_dir {
        if render {
            if let Some(wav) = &audio_wav {
                write_file(&out_dir.join("audio.wav"), wav)?;
            }
            if let Some(output) = stitch {
                let fps = format!("{}/{}", scene.fps.num, scene.fps.den);
                cmd_stitch(None, Some(out_dir), Some(&fps), output, None, None)?;
            }
            if !aov_passes.is_empty() {
                let tokens: Vec<&str> = aov_passes.iter().map(|pass| pass.token()).collect();
                write_stdout(&format!(
                    "aov passes {} dir {}\n",
                    tokens.join(","),
                    out_dir.join("aov").display()
                ))?;
            }
        }
    }
    Ok(())
}

fn cmd_stitch_v2(
    input: &Path,
    output: &Path,
    gpu: bool,
    crf: Option<u8>,
    preset: Option<&str>,
) -> Result<(), String> {
    ensure_v2_backend(gpu)?;
    let crf = crf.map(validate_crf).transpose()?;
    let preset = preset.map(validate_preset).transpose()?;
    let bytes = read_bytes(input)?;
    let container = decode_rseq_v2(&bytes)
        .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
    let guard = TempDirGuard::new("rseqv2")?;
    let frames_dir = guard.path.join("frames");
    fs::create_dir_all(&frames_dir)
        .map_err(|error| format!("failed to create `{}`: {error}", frames_dir.display()))?;
    #[cfg(feature = "gpu")]
    let mut gpu_executor = if gpu {
        Some(
            rastr_backend::GpuExecutorV2::new()
                .map_err(|error| format!("failed to initialize GPU backend: {error}"))?,
        )
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    let mut gpu_executor = ();
    let width = frame_number_width(u64::try_from(container.frames.len()).unwrap_or(0));
    for (frame_index, program) in container.frames.iter().enumerate() {
        #[cfg(feature = "gpu")]
        let rgba = match gpu_executor.as_mut() {
            Some(executor) => executor
                .execute_with_validated_pool(program, &container.pool)
                .map_err(|error| format!("failed to render frame {frame_index}: {error}"))?,
            None => rastr_backend::execute_frame_v2_with_validated_pool(program, &container.pool)
                .map_err(|error| format!("failed to render frame {frame_index}: {error}"))?,
        };
        #[cfg(not(feature = "gpu"))]
        let rgba = {
            let _ = &mut gpu_executor;
            rastr_backend::execute_frame_v2_with_validated_pool(program, &container.pool)
                .map_err(|error| format!("failed to render frame {frame_index}: {error}"))?
        };
        let mut ppm = format!("P6\n{} {}\n255\n", container.width, container.height).into_bytes();
        for pixel in rgba.chunks_exact(4) {
            ppm.extend_from_slice(&pixel[..3]);
        }
        let ppm_path = frames_dir.join(format!("frame_{frame_index:0width$}.ppm"));
        write_file(&ppm_path, &ppm)?;
    }
    if let Some(audio) = container.audio_wav.as_deref() {
        write_file(&frames_dir.join("audio.wav"), audio)?;
    }
    let fps = format!("{}/{}", container.fps_num, container.fps_den);
    cmd_stitch_dir(&frames_dir, &fps, output, crf, preset)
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
    let audio_wav = match audio {
        None => None,
        Some(path) => Some(read_bytes(path)?),
    };
    let file = File::create(output)
        .map_err(|error| format!("failed to create `{}`: {error}", output.display()))?;
    let mut writer = RseqWriter::new(BufWriter::new(file))
        .map_err(|error| format!("failed to start `{}`: {error}", output.display()))?;
    for path in &frames {
        let bytes = read_bytes(path)?;
        writer
            .push_frame(&bytes)
            .map_err(|error| format!("failed to pack `{}`: {error}", output.display()))?;
    }
    let (mut buffered, _stats) = writer
        .finish(audio_wav.as_deref())
        .map_err(|error| format!("failed to pack `{}`: {error}", output.display()))?;
    buffered
        .flush()
        .map_err(|error| format!("failed to write `{}`: {error}", output.display()))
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

const VALID_PRESETS: &[&str] = &[
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
];

fn validate_crf(crf: u8) -> Result<u8, String> {
    if crf > 51 {
        return Err(format!(
            "invalid --crf `{crf}`: expected an integer in 0..=51"
        ));
    }
    Ok(crf)
}

fn validate_preset(preset: &str) -> Result<&str, String> {
    if VALID_PRESETS.contains(&preset) {
        Ok(preset)
    } else {
        Err(format!(
            "invalid --preset `{preset}`: expected one of {}",
            VALID_PRESETS.join(", ")
        ))
    }
}

fn cmd_stitch(
    input_file: Option<&Path>,
    input_dir: Option<&Path>,
    fps: Option<&str>,
    output: &Path,
    crf: Option<u8>,
    preset: Option<&str>,
) -> Result<(), String> {
    let crf = crf.map(validate_crf).transpose()?;
    let preset = preset.map(validate_preset).transpose()?;
    match (input_file, input_dir) {
        (Some(file), None) => {
            if is_rseq_path(file)
                || fs::read(file)
                    .map(|b| b.starts_with(b"RSEQ"))
                    .unwrap_or(false)
            {
                return cmd_stitch_rseq(file, output, crf, preset);
            }
            cmd_stitch_dir(
                file,
                fps.ok_or("`rastr stitch` on a frame directory requires `--fps <num>/<den>`")?,
                output,
                crf,
                preset,
            )
        }
        (None, Some(dir)) => cmd_stitch_dir(
            dir,
            fps.ok_or("`rastr stitch` requires `--fps <num>/<den>` for a frame directory")?,
            output,
            crf,
            preset,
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

fn cmd_stitch_rseq(
    input: &Path,
    output: &Path,
    crf: Option<u8>,
    preset: Option<&str>,
) -> Result<(), String> {
    let container = read_rseq_file(input)
        .map_err(|error| format!("failed to decode `{}`: {error}", input.display()))?;
    let guard = TempDirGuard::new("rseq")?;
    let frames_dir = guard.path.join("frames");
    let cache_dir = guard.path.join("cache");
    fs::create_dir_all(&frames_dir)
        .map_err(|error| format!("failed to create `{}`: {error}", frames_dir.display()))?;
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
    cmd_stitch_dir(&frames_dir, &fps, output, crf, preset)
}

fn cmd_stitch_dir(
    input_dir: &Path,
    fps: &str,
    output: &Path,
    crf: Option<u8>,
    preset: Option<&str>,
) -> Result<(), String> {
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
    command.args(["-c:v", "libx264"]);
    if let Some(crf) = crf {
        command.args(["-crf", &crf.to_string()]);
    }
    if let Some(preset) = preset {
        command.args(["-preset", preset]);
    }
    let output_status = command
        .args(["-pix_fmt", "yuv420p"])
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
    #[test]
    fn gpu_flag_requires_feature() {
        assert!(ensure_v2_backend(false).is_ok());
        if cfg!(feature = "gpu") {
            assert!(ensure_v2_backend(true).is_ok());
        } else {
            assert!(ensure_v2_backend(true).is_err());
        }
    }

    #[test]
    fn v2_compile_emits_frames_and_rseq_v2() -> Result<(), String> {
        let dir = temp_path("v2compile");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
        let scene_path = dir.join("scene.yaml");
        let yaml = r##"canvas: {width: 8, height: 8, fps: 24/1, frames: 2, background: "#000000"}
elements:
  - id: box
    range: [0, 2]
    pos: [0, 0]
    dim: [8, 8]
    fill: "#ff0000"
"##;
        fs::write(&scene_path, yaml).map_err(|error| error.to_string())?;
        let out_dir = dir.join("out");
        let rseq_path = dir.join("out.rseq");
        cmd_compile(CompileOptions {
            input: &scene_path,
            out_dir: Some(&out_dir),
            plan: false,
            render: true,
            cache_dir: None,
            stitch: None,
            emit_rseq: Some(&rseq_path),
            gop_size: None,
            jobs: Some(1),
            emit_v2: true,
            gpu: false,
            aov: None,
        })?;
        assert!(out_dir.join("frame_000000.ppm").is_file());
        assert!(out_dir.join("frame_000001.rbc").is_file());
        let bytes = fs::read(&rseq_path).map_err(|error| error.to_string())?;
        let container = decode_rseq_v2(&bytes).map_err(|error| error.to_string())?;
        assert_eq!(container.frames.len(), 2);
        assert_eq!(container.width, 8);
        assert_eq!(container.height, 8);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
