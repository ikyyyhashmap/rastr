# Track 4 integration contract — Ecosystem & GUI Readiness

This note is the integration contract for the Track 4 deliverables. It records
the exact CLI behavior, schema outputs, binding APIs, doc additions to paste
into crate `lib.rs` files, and the remaining changes owned by other tracks or
docs.

## 1. Implemented files

| File | Change |
| --- | --- |
| `crates/rastr-cli/src/schema.rs` (new) | Hand-authored `serde_json::json!` draft 2020-12 schemas for `scene`, `plan`, and `scopes`; `all_schemas()` wrapper. |
| `crates/rastr-cli/src/main.rs` | Added `mod schema;`, `SchemaKind` `ValueEnum`, `Command::Schema`, and `cmd_schema`; added `schema` to the module doc. No existing subcommand or argument changed. |
| `crates/rastr-cli/Cargo.toml` | Added `serde_json = { workspace = true }`. |
| `crates/rastr-cli/tests/schema_cli.rs` (new) | CLI contract tests (7 tests). |
| `bindings/python/rastr_client.py` (new) | Stdlib-only Python 3 `RastrClient` + `schema|scopes|plan` CLI. |
| `bindings/python/test_rastr_client.py` (new) | `unittest` suite (19 tests) using a fake `rastr` executable. |
| `bindings/ts/rastrClient.ts` (new) | Zero-dependency TypeScript `RastrClient` (no `@types/node`). |
| `docs/library-api.md` (new) | Stable library entry points, stability policy, and CLI binding usage. |
| `specs/wave-a/track4.md` (new) | This integration contract. |

## 2. CLI subcommand behavior

```text
rastr schema [--kind scene|plan|scopes|all]
```

- Default `--kind` is `all`.
- Output is pretty-printed JSON (`serde_json::to_string_pretty`), 2-space
  indent, LF terminated, object keys sorted lexicographically by
  `serde_json`'s `BTreeMap` map backend. Repeated runs are byte-identical.
- `--kind all` prints a JSON object with keys `plan`, `scene`, `scopes` (sorted
  order) whose values are the three schema documents.
- `--kind scene|plan|scopes` prints that schema document directly.
- Unknown `--kind` values are rejected by `clap` (non-zero exit).
- Serialization errors (should be unreachable for pure `Value` trees) return
  `Err(String)` and exit 1 with `rastr: error: ...` like every other command.

### Schema envelopes

Every schema document has:

- `$schema`: `https://json-schema.org/draft/2020-12/schema`
- `$id`: `https://rastr.dev/schema/<name>.json`
- `title`, `description`, `type: "object"`
- `properties`, `required`, `additionalProperties: false`
- `$defs`

### `scene` schema (`scene.json`)

Models strict scene YAML. Root properties: `canvas`, `elements`,
`post_effects`, `compositions`, `camera3d`, `lights`, `fog`, `audio`, `fx`,
`audio_fx`, `master_fx`; root required: `canvas`, `elements`.

Definition highlights (`$defs`):

- `canvas`, `element`, `composition`, `paramOverrides` / `overrideFields`,
  `repeat` / `repeatMode`.
- `animScalar`, `animVec2`, `animVec3`, `transform`, `elementTrack`,
  `transform3d` / `transform3dTrack`, `keyframe*`, `track*`, `curve`,
  `physics`.
- `shape` (string shorthand + typed mappings):
  `rectShape`, `ellipseShape`, `circleShape`, `polygonShape`,
  `linearGradientShape`, `gradientEllipseShape`, `textShape` +
  `textAnimator`, `imageShape`, `videoShape`, `svgPathShape`, `svgStroke`,
  `svgPathKeyframe`, `model3dShape` + `material3d`, `customShader3dShape`.
  `svgPathShape` includes `data` (string or morph keyframes), `stroke` with
  `join` (`miter|round|bevel`) and `cap` (`butt|round|square`), `dash`,
  `dash_offset`, `fill`, and `trim_start|trim_end|trim_offset`.
- `effect`: tagged (`type:`) and single-key compact variants for all effect
  types including `box_blur`, `gaussian_blur`, `color_grade`,
  `primary_grade`, `lut3d`, `curves`, `custom_shader`, `motion_blur`,
  `glow`, `haze_flare`, `hue_saturation`, `invert`, `film_grain`,
  `chromatic_aberration`, `sharpen`, `unsharp_mask`, `drop_shadow`, `stroke`.
- `moveEffect`: `oscillate`, `swing`, `auto_shake`, `pulse`, `echo`.
- `simulation`: `gravity`, `particle_emitter`.
- `light`: `directional`, `point` (optional `range`), `spot`
  (`pos`, `target`, `color`, `intensity`, `range`, `inner_angle_deg`,
  `outer_angle_deg`), `ambient`, `environment`.
- `camera3d`, `dof`, `shutter`, `lens`, `bloom`, `environment`, `fog`.
- `audioClip`, `audioSource` (`sine`, `noise`, `wav_file`),
  `audioFx` (`low_pass`, `high_pass`, `soft_limiter`, `echo`, `eq`,
  `compressor`, `limiter`, `reverb`; tagged and compact forms).

**Cross-track note:** the `light.point.range` / `light.spot` and
`svg_path` dash/join/cap/morph fields are included in the schema per the wave-a
Track 1 / Track 3 contracts. If those tracks land with different YAML tokens
or field names in `scene3d.rs` / `composite.rs`, update the corresponding
`$defs` entry in `crates/rastr-cli/src/schema.rs` and the assertions in
`crates/rastr-cli/tests/schema_cli.rs`. No shared compiler files were edited
by Track 4.

### `plan` schema (`plan.json`)

Structured line grammar document for `rastr compile <scene.yaml> --plan`
(Layer 0 v0.1) and `rastr compile --emit-v2 --plan` (IR v0.2).

- Root instance: `{ "format": "text/lines", "schema_version": 1, "lines": [...] }`.
- `$defs.line` is a `oneOf` over parsed line record schemas, each with
  `kind` (const), `indent` (const), `line` (exact regex pattern), and typed
  fields.
- Line definitions cover both plan modes: `canvas`, `fps`, `frames`,
  `background`, `lights`, `light` (directional/ambient/point/spot/environment),
  `pbr`, `camera_optics`, `shutter`, `shutter_adaptive`, `lens`, `bloom`,
  `expanded`, `element`, `sims`, `post_effects`, `emitted_frame_path`,
  `post_effect`, `audio_clips`, `audio_fx`, `expansion_error`, `ir`,
  `frame0_ops`, `frame0_textures`, `frame0_environment`, `frame0_meshes`,
  `frame0_luts`, `frame0_curves`, `frame0_shaders`, `lighting`, `pbr_mesh`,
  `custom_shader_3d`, `custom_shader_post`, `pbr_ibl`.

### `scopes` schema (`scopes.json`)

Matches `crates/rastr-backend/src/scopes.rs` `ColorScopes` serialization
exactly:

- Required root fields: `width`, `height`, `pixel_count`, `luma`, `rgb`
  (array of 3 stats), `histogram`, `waveform`, `rgb_parade`, `vectorscope`.
- `$defs`: `u8`, `u64`, `u8Vector`, `u64Vector`, `numberVector`,
  `channelStats` (`min`, `max`, `avg`), `histogram` (`luma`, `r`, `g`, `b`
  arrays of 256 u64 bins), `waveform` (`columns`, `luma_min`, `luma_max`,
  `luma_avg`), `rgbParade` (`columns`, `r_min|r_max|r_avg`,
  `g_min|g_max|g_avg`, `b_min|b_max|b_avg`), `vectorscope` (`bins`, `counts`
  array of 1024 u64 bins).

## 3. Bindings usage

### Python

```python
from rastr_client import RastrClient

client = RastrClient(rastr_bin="rastr", timeout=120.0)
schema = client.schema("all")            # dict
report = client.scopes("frame.ppm")      # dict
plan = client.plan("scene.yaml")         # str
```

Methods: `schema(kind='all') -> dict`, `scopes(input_path, frame=None,
compact=False) -> dict`, `plan(scene_yaml_path) -> str`,
`run_json(args) -> dict`. Non-zero exit, spawn failure, timeout, invalid JSON,
or non-object JSON raises `RuntimeError` containing command, exit code, and
stderr. CLI: `python3 bindings/python/rastr_client.py [--rastr-bin BIN]
[--timeout SECONDS] schema|scopes|plan ...`.

### TypeScript

```ts
import { RastrClient } from './bindings/ts/rastrClient';

const client = new RastrClient({ rastrBin: 'rastr', timeoutMs: 120000 });
const schema = client.schema('scene');
const report = client.scopes('frame.ppm', 0);
const plan = client.plan('scene.yaml');
```

Uses `declare function require(name: string): any; declare const process: any;`
and `require('node:child_process')`, so no `@types/node` or npm dependencies
are needed. Non-zero status, spawn error, or invalid JSON throws `Error`.

## 4. Doc additions to paste into crate `lib.rs`

Track 4 does not own `crates/rastr-*/src/lib.rs`. The following paragraphs can
be pasted at the end of each crate's module docs (or linked to
`docs/library-api.md`) when the owning changes are integrated; no code changes
are required.

### `crates/rastr-compiler/src/lib.rs`

```rust
//! Stable API surface and versioning notes are documented in
//! `docs/library-api.md`. In short: pipeline entry points
//! (`compile_scene*`, `compile_yaml*`, `expand`, `plan_summary`) keep their
//! existing behavior; new features are additive. YAML schema is published by
//! `rastr schema --kind scene`; plan line grammar by
//! `rastr schema --kind plan`.
```

### `crates/rastr-ir/src/lib.rs`

```rust
//! The Layer 0 IR types, `.rbc`/`.rir` encodings, and `.rseq` containers are
//! locked behind `LAYER0_SCHEMA_VERSION`; see `docs/library-api.md`. Machine
//! readable CLI schemas: `rastr schema --kind scopes|plan|scene`.
```

### `crates/rastr-backend/src/lib.rs`

```rust
//! Stateless executor entry points (`execute_frame`, `execute_rbc`,
//! `execute_frame_v2*`, `compute_scopes_rgb`/`compute_scopes_rgba`) and the
//! `ColorScopes` JSON report are documented in `docs/library-api.md`. The
//! scopes report schema is `rastr schema --kind scopes`.
```

## 5. Changes needed outside Track 4 ownership

1. `docs/cli.md`: add a `schema` row to the subcommand table and a short
   section describing `rastr schema [--kind scene|plan|scopes|all]` and the
   schema `$id`s. (CLI behavior is implemented and tested; docs file is not
   owned by Track 4.)
2. `docs/README.md`: add `library-api.md` to the documentation map.
3. If Track 1 changes `scene3d.rs` point/spot light YAML field names or plan
   lines, update `light` in `scene` schema and `light` in `plan` schema plus
   `schema_cli.rs` assertions.
4. If Track 3 changes `svg_path` YAML field names (dash/join/cap/morph) or
   `plan` lines, update `svgPathShape` / `svgStroke` / `svgPathKeyframe` in
   `scene` schema plus `schema_cli.rs` assertions.
5. If `crates/rastr-backend/src/scopes.rs` changes any serialized field, update
   `scopes_schema()` in `crates/rastr-cli/src/schema.rs` and the scopes
   assertions in `crates/rastr-cli/tests/schema_cli.rs`.

## 6. Verification commands

```sh
cargo test -p rastr-cli
cargo clippy -p rastr-cli --all-targets --all-features
python3 -m py_compile bindings/python/rastr_client.py
python3 -m unittest discover -s bindings/python -p 'test_*.py' -v
tsc --noEmit --skipLibCheck --target es2020 --module commonjs bindings/ts/rastrClient.ts
```
