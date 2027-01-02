# Library API Reference

`rastr` is split into layered crates. The frontend crates are pure, safe, and
deterministic; only `rastr-backend` (behind the optional `gpu` feature) may
contain FFI/GPU code, and no crate in the workspace permits `unsafe` in its
Rust sources (`unsafe_code = "forbid"`).

This page documents the stable library entry points, their stability policy,
and how external tools (Python, TypeScript, GUI editors) bind to the CLI.

## Stability policy

| Surface | Stability | Notes |
| --- | --- | --- |
| `rastr-ir` types, `.rbc` / `.rir` / `.rseq` / `.rseq` v2 formats | **Locked** | Changes require a schema version bump (`LAYER0_SCHEMA_VERSION`), deterministic golden tests, and a `specs/` update. |
| `rastr-ir` helpers (`encode_rbc`, `decode_rbc`, `asm`, `disasm`, `encode_rseq_v2`, ...) | **Stable** | Signatures are additive; existing arguments/return shapes are not changed in place. |
| `rastr-backend` executors (`execute_frame`, `execute_rbc`, `execute_frame_v2`, scopes) | **Stable** | Stateless per-frame functions; error types are part of the contract (`BackendError`). |
| `rastr-compiler` pipeline (`compile_scene*`, `compile_yaml*`, `expand`, `plan_summary`, `compile_scene_streaming`) | **Stable** | Existing entry points keep their behavior; new features are additive. `NormalizedScene` fields may grow. |
| `rastr-compiler` internal passes (`emit_v2`, `lower`, `composite`, `scene3d`, ...) | **Evolving** | Public for crate users and tests, but types/fields can change when a feature lands. |
| CLI `rastr schema` output | **Stable** | Schema `$id` values and document structure are versioned by `$id`; output is byte-deterministic. |
| CLI text output for `--plan` / `inspect` / `scopes` | **Stable** | `--plan` lines are a structured grammar documented by `rastr schema --kind plan`. |

Versioning: all crates share the workspace version (`0.1.0` today). A breaking
change to a locked IR/format surface bumps `LAYER0_SCHEMA_VERSION` and is
recorded in `specs/`. Additive fields and new enum variants that do not change
existing serialized bytes are not considered breaking for the CLI surface.

## `rastr-compiler` — YAML frontend

The compiler turns strict scene YAML into self-contained Layer 0 frame
programs (or IR v0.2 programs through `emit_v2`).

### Pipeline entry points

| Function | Purpose |
| --- | --- |
| `compile_scene(yaml: &str) -> Result<NormalizedScene, CompileError>` | Parse + validate YAML with relative assets resolved against the current directory. |
| `compile_scene_with_base_dir(yaml, base_dir)` | Same, resolving relative asset/font/audio paths against `base_dir`. |
| `compile_yaml(yaml) -> Result<Vec<FrameProgram>, CompileError>` | Parse, validate, and lower every frame to Layer 0 programs. |
| `compile_yaml_to_rbc(yaml) -> Result<Vec<Vec<u8>>, CompileError>` | Lower to canonical `.rbc` bytes per frame. |
| `compile_yaml_with_base_dir(yaml, base_dir)` | YAML + base dir to per-frame programs. |
| `compile_scene_to_frames(&scene)` / `compile_scene_frame(&scene, frame_index)` / `compile_scene_frames(&scene, &[u64])` | Lower one, a subset, or all frames from a validated scene (shared asset cache). |
| `compile_scene_to_rbc(&scene)` / `compile_scene_to_rbc_with_jobs(&scene, jobs)` | Lower to `.rbc` bytes, optionally across worker threads. |
| `compile_scene_streaming(&scene, jobs, on_frame)` | Bounded-memory streaming lowering in strictly ascending frame order. |
| `compile_scene_at_times(&scene, times)` | Evaluate a scene at explicit fractional frame times. |
| `expand(&scene) -> Result<Vec<ExpandedElement>, CompileError>` | Flatten `repeat`/pre-comp expansion into concrete elements. |
| `plan_summary(&scene) -> String` | Deterministic plain-text plan summary matching the lowered IR math. |
| `post_effect_plan_lines(&effects) -> String` | Plan lines for global post effects (used by `--emit-v2 --plan`). |

### Spec and scene types

`rastr_compiler::spec` exposes the YAML AST and normalized types:
`SceneSpec`, `CanvasSpec`, `ElementSpec`, `CompileError`, `AnimScalar`,
`AnimVec2`, `Ease`, `PhysicsSpec`, `RepeatSpec`, `NormalizedScene`, and
`NormalizedElement`. Scene parsing is strict: unknown YAML keys, invalid frame
ranges, missing assets, and invalid types are explicit errors.

Other re-exported compiler modules: `keyframes` (`Curve`, `Keyframe`, `Track`),
`transform` (`Affine2D`, `Transform2D`, `SceneNode`, `resolve_world_matrices`),
`composite` (`Canvas`, `ShapeSpec`, `SvgStroke`, `MaskSpec`, `MaskMode`,
`SamplingMode`, `FitMode`, `TextAlign`), `effects` (`EffectSpec`, `BlendMode`),
`scene3d` (`Camera3dSpec`, `LightSpec`, `NormalizedLight`, `Material3d`,
`render_model3d`, `parse_obj`), `sim` (`SimulationSpec`, `SplitMix64`,
`bake_simulations`), `assets`, `camera_optics`, `emit_v2`
(`V2SceneCompiler`), `eval`, `expr`, `gltf`, `layers3d`, `path_morph`,
`precomp`, `skeletal`, and `text`.

```rust
use rastr_compiler::{compile_scene_with_base_dir, plan_summary, compile_scene_to_rbc_with_jobs};

let yaml = std::fs::read_to_string("examples/hello.yaml")?;
let scene = compile_scene_with_base_dir(&yaml, std::path::Path::new("examples"))?;
println!("{}", plan_summary(&scene));
let frames = compile_scene_to_rbc_with_jobs(&scene, 2)?;
```

## `rastr-ir` — Layer 0 IR and containers

`rastr-ir` is the single source of truth for the integer frame clock, rational
frame rate, self-contained frame programs, and canonical encodings.

### Core types

| Item | Description |
| --- | --- |
| `Rational { num, den }` | Frame rate as a rational; `den == 0` is rejected. |
| `FrameHeader { width, height, frame_index, rate }` | Self-contained header; `validate()`, `pixel_count()`, `framebuffer_len()`. |
| `Rgb([u8; 3])` | sRGB output color. |
| `Op` | Layer 0 drawing operations (`Clear`, `FillSpan`, `BlitRect`, `BlitPixels`). |
| `FrameProgram { header, ops }` | One self-contained frame; `validate()`. |
| `IrError` | Explicit validation/format errors. |
| `LAYER0_SCHEMA_VERSION` | Version of the Layer 0 document format (`0`). |

### Encoding and container helpers

| Function | Purpose |
| --- | --- |
| `encode_rbc(&FrameProgram)` / `decode_rbc(&[u8])` | Canonical `.rbc` binary bitcode. |
| `asm(&str)` / `disasm(&FrameProgram)` | Canonical `.rir` text round-trip. |
| `encode_rseq(frames, audio_wav)` / `decode_rseq(&[u8])` / `read_rseq_file(path)` | `.rseq` container (SHA-256 chunk dedup + optional embedded WAV). |
| `RseqWriter` / `write_rseq_streaming` | Streaming `.rseq` writer with bounded memory. |
| `encode_rseq_v2`, `encode_rseq_v2_with_gop_size`, `decode_rseq_v2`, `decode_rseq_v2_frame` | IR v0.2 `.rseq` container (delta GOP encoding). |
| `encode_rbc_v2`, `decode_rbc_v2` (from `rastr_ir::v2`) | IR v0.2 per-frame bitcode. |
| `rastr_ir::lut` | `.cube` parsing/sampling, curve point validation and monotone cubic baking (`parse_cube`, `trilinear_sample`, `validate_curve_points`, `bake_monotone_curve`, `CubeLut`). |
| `rastr_ir::hdr` | Radiance `.hdr` decoding (`HdrImage`, `parse_hdr`). |

The IR types derive `serde` + `schemars::JsonSchema`, so Rust consumers can
generate their own JSON Schema for `.rbc` structures if needed.

## `rastr-backend` — deterministic executors and scopes

`rastr-backend` executes one validated frame program at a time. It has no
knowledge of YAML, time, or previous frames.

### Layer 0 execution

| Function | Purpose |
| --- | --- |
| `execute_frame(&FrameProgram) -> Result<Vec<u8>, BackendError>` | Execute to packed RGB8 (`width * height * 3`). |
| `execute_rbc(&[u8]) -> Result<(FrameHeader, Vec<u8>), BackendError>` | Decode + validate + execute `.rbc`. |
| `BackendError` | Explicit error enum (validation, geometry, missing camera, unsupported ops, scopes, GPU). |

### IR v0.2 execution

| Function | Purpose |
| --- | --- |
| `execute_frame_v2(&ProgramV2, &ResourcePoolV2) -> Result<Vec<u8>, BackendError>` | Execute to packed RGBA8 (`width * height * 4`). |
| `execute_frame_v2_with_validated_pool(&ProgramV2, &ResourcePoolV2)` | Same, skipping re-hashing of an already-validated pool. |
| `execute_rbc_v2(&[u8]) -> Result<(FrameHeaderV2, Vec<u8>), BackendError>` | Decode + execute IR v0.2 bitcode. |
| `rastr_backend::pbr` | Deterministic GGX PBR shading, soft shadow maps, point/spot lights, environment IBL, tangent-space normal mapping. |
| `rastr_backend::path` | Deterministic CPU path rasterizer for `PathV2` + `DrawPathV2`. |

With the optional `gpu` feature, `GpuExecutorV2`, `execute_frame_v2_gpu`, and
`probe_gpu_adapter` provide the `wgpu` executor.

### Color scopes

| Item | Description |
| --- | --- |
| `compute_scopes_rgb(&[u8], width, height) -> Result<ColorScopes, BackendError>` | Compute scopes from packed RGB8. |
| `compute_scopes_rgba(&[u8], width, height) -> Result<ColorScopes, BackendError>` | Compute scopes from packed RGBA8. |
| `ColorScopes` | Report struct with `width`, `height`, `pixel_count`, `luma`, `rgb`, `histogram`, `waveform`, `rgb_parade`, `vectorscope`. |
| `ColorScopes::to_json()` / `to_json_compact()` | Deterministic pretty/compact JSON. |
| `SCOPE_HISTOGRAM_BINS`, `SCOPE_WAVEFORM_MAX_COLUMNS`, `SCOPE_VECTORSCOPE_BINS` | Fixed geometry constants (`256`, `64`, `32`). |

The exact JSON field set is published as a JSON Schema by
`rastr schema --kind scopes`.

## CLI bindings for GUI and tooling

GUI editors and scripts should treat the CLI as the stable boundary:

- `rastr schema [--kind scene|plan|scopes|all]` prints deterministic JSON
  Schema documents (draft 2020-12, pretty-printed, sorted keys). `all` prints
  an object with keys `scene`, `plan`, `scopes`; a single kind prints the
  schema directly.
- `rastr scopes <input> [--frame N] [--compact]` prints the `ColorScopes` JSON
  report.
- `rastr compile <scene.yaml> --plan` prints the deterministic plain-text plan
  described by `rastr schema --kind plan`.

Schema documents are byte-identical across runs, so GUIs can cache them by
`$id` (`https://rastr.dev/schema/scene.json`, `plan.json`, `scopes.json`).

### Python (`bindings/python/rastr_client.py`)

Stdlib-only Python 3 wrapper:

```python
from rastr_client import RastrClient

client = RastrClient(rastr_bin="rastr", timeout=120.0)
schema = client.schema("scene")          # dict (JSON Schema)
report = client.scopes("out/frame_000000.ppm", frame=None, compact=False)
plan = client.plan("examples/hello.yaml")  # str
```

- `RastrClient(rastr_bin='rastr', timeout=120.0)`
- `schema(kind='all') -> dict`
- `scopes(input_path, frame=None, compact=False) -> dict`
- `plan(scene_yaml_path) -> str`
- `run_json(args) -> dict`

Every non-zero CLI exit, invalid JSON payload, or missing binary raises
`RuntimeError` with the command, exit code, and stderr. Running the module
directly provides a CLI:

```sh
python3 bindings/python/rastr_client.py schema --kind plan
python3 bindings/python/rastr_client.py scopes out/frame_000000.ppm --compact
python3 bindings/python/rastr_client.py plan examples/hello.yaml
```

### TypeScript (`bindings/ts/rastrClient.ts`)

Zero-dependency TypeScript wrapper with no `@types/node` requirement:

```ts
import { RastrClient } from './bindings/ts/rastrClient';

const client = new RastrClient({ rastrBin: 'rastr', timeoutMs: 120000 });
const schema = client.schema('scopes');
const report = client.scopes('out/frame_000000.ppm', 0);
const plan = client.plan('examples/hello.yaml');
```

- `new RastrClient({ rastrBin?, timeoutMs?, maxBuffer?, cwd?, env? })`
- `schema(kind: 'scene' | 'plan' | 'scopes' | 'all' = 'all')`
- `scopes(inputPath: string, frame?: number)`
- `plan(sceneYamlPath: string): string`
- `runJson(args: string[])`

A non-zero status, spawn failure, or invalid JSON throws an `Error` carrying
the command and stderr. Type-check with:

```sh
tsc --noEmit --skipLibCheck --target es2020 --module commonjs bindings/ts/rastrClient.ts
```

## Compatibility checklist for binding authors

1. Pin the schema `$id` you were built against and re-fetch with
   `rastr schema --kind all` when the binary changes.
2. Validate scene YAML against `scene` schema before compiling; the compiler
   also enforces semantic rules (ranges, curves, asset existence) that JSON
   Schema cannot express.
3. Treat `rastr scopes` JSON as the stable diagnostic contract; field names and
   lengths are fixed by `scopes` schema.
4. Do not scrape `--plan` with ad-hoc regexes without consulting the `plan`
   schema; each line record has a documented `kind` and fields.


## Wave A additions (integrated)

- **`rastr-ir`**: `path::{PathV2, PathSubpathV2, DrawPathV2, LineJoin, LineCap, PathSegment, PreparedPath, prepare_path}`,
  `color::{WorkingSpace, HslQualifier, QualifierMatteMode, convert_rgb, convert_buffer_hdr, hsl_qualifier_key, apply_qualifier_matte}`,
  `lut::{LutInterpolation, tetrahedral_sample, bake_hue_vs_hue, bake_hue_vs_sat, sample_curve_table}`,
  `v2::{PointLightV2, SpotLightV2, HueCurveLutV2, OpV2::DrawPath, OpV2::SetWorkingSpace}`,
  `v2::{PostOpV2::HueCurves, PostOpV2::HslQualifier}` and `PostOpV2::Lut3D { interpolation }`.
  `ResourcePoolV2` gains `paths` and `hue_curves`; `.rseq` v2 format version is 7.
- **`rastr-compiler`**: `gltf::{GltfModel, parse_gltf, GltfModel::evaluate_mesh}`,
  `skeletal::{frame_time_seconds, blend_skin_matrix, lbs_position, lbs_normal, apply_morph_weights, quat_slerp}`,
  `path_morph::{parse_svg_commands, flatten_svg_path, morph_svg_paths}`,
  `scene3d::{SpotLightSpec, NormalizedSpotLight}`, `assets::{evaluate_gltf_mesh, fit_path_subpaths}`,
  and `composite::ShapeSpec::SvgPath` fields (`join`, `cap`, `dash`, `dash_offset`, `morph_keyframes`)
  with `ShapeSpec::svg_path_at`. `NormalizedScene::working_space` defaults to
  `WorkingSpace::LinearRec709`.
- **`rastr-backend`**: `pbr::{PointLightPbr, SpotLightPbr, shade_pbr_with_local_lights, shade_pbr_textured_with_local_lights, point_light_attenuation, spot_cone_falloff, screen_velocity_px, screen_velocities_px}`,
  `path::composite_draw_path`, and `GpuExecutorV2` parity for all new passes
  (`MAE <= 1.0`). All new GPU passes are feature-gated behind `--features gpu`;
  CPU `execute_frame_v2` remains the deterministic golden reference.
- **Bindings**: `bindings/python/rastr_client.py` (`RastrClient.schema/scopes/plan`, stdlib only)
  and `bindings/ts/rastrClient.ts` (`RastrClient`, zero npm dependencies) wrap
  `rastr` CLI JSON/text outputs (`rastr schema`, `rastr scopes --compact`,
  `rastr compile --plan`).
