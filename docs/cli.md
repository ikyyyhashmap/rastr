# `rastr` CLI Reference

The `rastr` binary is implemented in `crates/rastr-cli`. It wires the compiler,
IR, cache, backend, and audio crates together and does not re-implement their
logic.

## Global behavior

```text
rastr <COMMAND>
```

- `rastr --help` / `rastr <command> --help` prints usage.
- `rastr --version` prints `rastr 0.1.0`.
- Application errors print `rastr: error: <message>` to stderr and exit with
  status 1. Argument parsing errors are reported by `clap` with a non-zero exit
  code.
- Only `stitch` requires external tools: `ffmpeg` (and `ffprobe` if you want to
  inspect the result). All other commands are pure Rust.

### Subcommands at a glance

| Command | Purpose |
| --- | --- |
| `compile` | Compile YAML to per-frame `.rbc` / `.ppm`, plan summary, `.rseq`, MP4. |
| `build` | Build a multi-file `main.yaml` project with per-group incremental `.rseq` cache, linking, optional render/stitch. |
| `pack` | Pack ordered `.rbc` frames (+ optional WAV) into `.rseq`. |
| `inspect` | Validate and summarize `.rbc` or `.rseq`. |
| `render` | Render one `.rbc`, `.rir`, or a `.rseq` frame to PPM/PNG. |
| `stitch` | Encode frames or a `.rseq` into an MP4 via `ffmpeg`. |
| `stitch-v2` | Render a `.rseq` v2 container (CPU golden or `--gpu`) to MP4 via `ffmpeg`. |
| `asm` | Assemble `.rir` text into canonical `.rbc` bitcode. |
| `disasm` | Disassemble `.rbc` into canonical `.rir` text. |
| `scopes` | Compute deterministic headless color scopes JSON from images or IR frames. |
| `schema` | Export deterministic JSON Schema documents (`scene`, `plan`, `scopes`, or `all`). |
| `validate`, `plan` | Reserved stubs; they fail loudly with `not implemented yet`. |

---

## `rastr compile`

```text
rastr compile [OPTIONS] <INPUT>
```

Compiles a YAML scene into Layer 0 `.rbc` frames and/or a `.rseq` container,
optionally rendering PPM frames and stitching an MP4.

| Argument / flag | Required | Description |
| --- | --- | --- |
| `<INPUT>` | yes | Path to the scene YAML file. |
| `--plan` | no | Print the deterministic plan summary and exit. Cannot be combined with `--out-dir`, `--render`, `--cache-dir`, `--stitch`, `--emit-rseq`, or `--aov`. |
| `--out-dir <DIR>` | conditional | Directory for `frame_*.rbc` and (with `--render`) `frame_*.ppm`; created if missing. Required unless `--plan` or `--emit-rseq` is given. |
| `--render` | no | Render every frame to PPM through the content-addressed frame cache. Requires `--out-dir`. Prints `rendered <hits> cache hits, <misses> cache misses`. |
| `--cache-dir <DIR>` | no | Cache root for `--render`; defaults to `<out-dir>/cache`. Only used when `--render` is active. |
| `--stitch <OUT.mp4>` | no | Stitch the rendered frames into an MP4. Requires `--render` and `--out-dir`; runs `ffmpeg`. |
| `--emit-rseq <OUT.rseq>` | no | Stream all compiled frames (and compiled audio when the scene has audio) into one `.rseq`. Works with or without `--out-dir`. |
| `--gop-size <N>` | no | With `--emit-v2 --emit-rseq`: GOP checkpoint interval in frames for `.rseq` v2 delta encoding (default `24`; `1` writes every frame as a keyframe). Must be `> 0`. |
| `--jobs <N>` | no | Worker threads for parallel frame compilation and `.rseq` streaming (default: available parallelism). Must be `>= 1`; `--jobs 0` fails loudly. Output is byte-identical for every `N`. With `--emit-v2`, only `--jobs 1` is accepted. |
| `--emit-v2` | no | Compile through the undrawn IR v0.2 emitter (`frame_*.rbc` with `RBV2` magic, `RSV2` `.rseq` v2 container, content-addressed `ResourcePoolV2`). |
| `--gpu` | no | Execute IR v0.2 frames with the persistent `wgpu` GPU backend. Requires rebuilding the CLI with `--features gpu`; explicit error otherwise. |
| `--aov <passes>` | no | Comma-separated AOV breakdown passes (`depth,normal,albedo,emission,velocity`) exported alongside the beauty frame. Requires `--emit-v2 --render`; writes `<out-dir>/aov/<pass>/frame_*.ppm` from the executor's linear buffers without changing the beauty framebuffer (`MAE == 0`). Unknown/empty/duplicate pass names fail loudly. |

### Frame naming

Files are zero-padded to `max(6, digits(frames - 1))` digits, so a 90-frame
scene writes `frame_000000.rbc` … `frame_000089.rbc` and matching `.ppm` files.

### Outputs and stdout

- With `--out-dir`: writes `frame_*.rbc` for every frame into the directory.
- With `--render`: writes `frame_*.ppm` into `--out-dir` through `FrameCache`
  and prints `rendered <hits> cache hits, <misses> cache misses`.
- When `--render` is active and the scene has `audio:` clips: mixes audio at the
  fixed default format (48,000 Hz, stereo), applies each clip's `fx` chain and
  the scene master `fx` chain, and writes `<out-dir>/audio.wav`. Without
  `--render`, `audio.wav` is not written, even if `--emit-rseq` is set.
- Relative asset paths (`shape: image`/`svg_path`/`video`/`model3d`, text
  `font_path`, and audio `wav_file`) resolve against the scene YAML file's
  directory. Video shapes require `ffmpeg` (and `ffprobe` when `loop_clip` is
  enabled).
- With `--emit-rseq`: streams canonical `.rseq` bytes through the bounded-memory
  `RseqWriter` (SHA-256 chunk dedup, deterministic first-seen chunk pool order,
  compressed unique chunks written directly to disk, final header/frame
  index/audio patched on finish; the file is atomically replaced from a temp
  path on success and never left partial on error). When the scene has
  `audio:`, the same compiled WAV is embedded even if `--render` was not passed.
- With `--stitch`: detects `<out-dir>/audio.wav` and muxes it as AAC.
- `--out-dir`, `--render`, and `--emit-rseq` do not print anything except the
  render summary above.

### `--plan` output

`--plan` prints, in order:

```text
canvas <W>x<H>
fps <num>/<den>
frames <N>
background #rrggbb
expanded <count>
  <id> range [<start>, <end>) fill #rrggbb path blit_rect|blit_pixels[ sim gravity|particle_emitter]
...
sims <count>
post_effects <count>      # only when global post_effects is non-empty
audio_clips <count>       # only when scene audio is non-empty
audio_fx <count>          # only when the scene master audio fx chain is non-empty
```

Example (`examples/hello.yaml`):

```sh
rastr compile examples/hello.yaml --plan
```

```text
canvas 128x128
fps 30/1
frames 60
background #101820
expanded 4
  box_0 range [0, 60) fill #ff8800 path blit_rect
  box_1 range [0, 60) fill #ff8800 path blit_rect
  box_2 range [0, 60) fill #ff8800 path blit_rect
  dot range [10, 50) fill #00d4ff path blit_rect
sims 0
```

The path is `blit_rect` only when the element and its ancestor chain satisfy
the axis-aligned fast-path rules; otherwise it is `blit_pixels`. See
[yaml-reference.md](yaml-reference.md#blitrect-fast-path-vs-blitpixels-compositor-path).

### Examples

Full compile, render, pack, and stitch:

```sh
rastr compile examples/showcase.yaml \
  --out-dir out/showcase \
  --render \
  --emit-rseq out/showcase.rseq \
  --stitch out/showcase.mp4
```

Container only (no `.rbc`/`.ppm` files written):

```sh
rastr compile examples/hello.yaml --emit-rseq out/hello.rseq
```

### Explicit errors

- `--plan` combined with any output/render/container flag:

  ```text
  rastr: error: `--plan` prints the plan summary and exits; do not combine it with `--out-dir`, --render, --cache-dir, --stitch, or --emit-rseq`
  ```

- Neither `--out-dir` nor `--emit-rseq` (and not `--plan`):

  ```text
  rastr: error: `rastr compile` requires `--out-dir <dir>` or `--emit-rseq <file>` unless `--plan` is given
  ```

- `--stitch` without `--render`:

  ```text
  rastr: error: `--stitch` requires `--render` so that PPM frames exist to stitch
  ```

- `--render` without `--out-dir`:

  ```text
  rastr: error: `--render` requires `--out-dir <dir>`
  ```

- `--jobs 0`:

  ```text
  rastr: error: invalid `--jobs 0`: expected an integer >= 1
  ```

- Invalid YAML, unknown YAML keys, invalid ranges/colors/curves, missing WAV
  assets, etc. return `failed to compile `<path>`: <detail>` (with element id
  and field context) and exit 1. No partial output is written before validation
  succeeds.

---

## `rastr build`

```text
rastr build <MAIN.yaml> [--out-dir <DIR>] [--cache-dir <DIR>] [--render] [--gpu] [--stitch [MP4]]
```

Builds a multi-file project manifest (`main.yaml`) through the compiler+linker:
each declared group (`groups/<name>/group.yaml`) is compiled at local frames
`0..N` into a content-addressed `.rseq` cache object, then all active group
frames are linked into one canvas/fps timeline sharing a deduplicated
`ResourcePoolV2`. The backend stays a dumb executor; linking is pure
`rastr-compiler`/`rastr-ir` (`PushTarget` / `PopTarget` / `CompositeTarget`).

| Argument / flag | Required | Description |
| --- | --- | --- |
| `<MAIN.yaml>` | yes | Path to the project manifest (`canvas`, `groups`, optional `post_effects`/`audio`/`fx`). |
| `--cache-dir <DIR>` | no | Per-group `.rseq` cache directory; defaults to `<manifest-dir>/.rastr-cache`. |
| `--out-dir <DIR>` | no | Writes linked `frame_*.rbc` files (and `frame_*.ppm` with `--render`); when omitted, only cache/link happens. |
| `--render` | no | Render each linked frame to PPM in `--out-dir`. Requires `--out-dir`. |
| `--gpu` | no | Execute linked frames on the `wgpu` GPU backend (requires the `gpu` Cargo feature and `--render`, explicit error otherwise). |
| `--stitch [MP4]` | no | Stitch rendered frames into an MP4 via `ffmpeg`; requires `--render`. With no path, writes `<out-dir>/output.mp4`. |
| `--aov <passes>` | no | Comma-separated AOV breakdown passes (`depth,normal,albedo,emission,velocity`) exported alongside linked beauty frames. Requires `--render`; writes `<out-dir>/aov/<pass>/frame_*.ppm`. |

For each group, stdout prints one deterministic cache line (name, SHA-256 key,
and `cache hit` vs `cache miss (compiled)`), followed by a deterministic summary:

```text
group group_a cache_key <sha256> cache miss (compiled)
group group_b cache_key <sha256> cache hit
summary groups 2 compiled 1 cached 1 linked_frames 16 frames_compiled 16 pool_textures 4 backend cpu-v2
```

The cache key hashes the raw `group.yaml` bytes plus every referenced external
asset (including transitive `.gltf` buffer/image URIs), so editing one group's
YAML or asset recompiles only that group while untouched groups remain exact
cache hits with unchanged `.rseq` bytes.

```sh
rastr build examples/project_demo/main.yaml --out-dir out/project_demo --render --stitch
rastr build examples/project_demo/main.yaml --out-dir out/project_demo_gpu --render --gpu
```

### AOV breakdown export (`--aov`)

`--aov` is opt-in and defaults to off, so normal renders stay zero-overhead.
When enabled on `rastr compile --emit-v2 --render` or `rastr build --render`,
each requested pass is written to `<out-dir>/aov/<pass>/frame_<index>.ppm`
(same zero-padded frame naming as the beauty PPM files). Accepted pass tokens:

| Pass | Linear buffer content | Deterministic visualization |
| --- | --- | --- |
| `depth` | linear camera-space view depth in the red channel (`alpha = 1` for written pixels) | normalized between the frame's written min/max depth and inverted (nearer = brighter), background black |
| `normal` | world-space shading normal in RGB (`[-1, 1]`) | `n * 0.5 + 0.5` |
| `albedo` | linear material base color × texture (sRGB-decoded) × per-instance tint | linear RGB encoded to display sRGB |
| `emission` | linear emissive radiance × per-instance tint | `c / (1 + c)` then sRGB (HDR emitters stay readable) |
| `velocity` | per-op/per-pixel screen-space velocity `(vx, vy)` px/frame | `(0.5 + vx/32, 0.5 + vy/32, 0.5)` clamped |

AOV captures the depth-tested PBR mesh draws (`DrawMesh3D` and
`DrawMesh3DInstanced`) in a dedicated deterministic pass over the same program
and resource pool; the beauty framebuffer is bit-identical with or without
AOV export (`MAE == 0`). CPU golden and `wgpu` GPU AOV visualizations assert
`MAE <= 1.0`.

---

## `rastr pack`

```text
rastr pack --input-dir <DIR> [--audio <AUDIO.wav>] -o <OUTPUT.rseq>
```

Packs existing frames into a canonical `.rseq` container.

| Argument / flag | Required | Description |
| --- | --- | --- |
| `--input-dir <DIR>` | yes | Directory containing `.rbc` frame files. |
| `--audio <AUDIO>` | no | Optional WAV file to embed (must start with RIFF/WAVE). |
| `-o`, `--output <OUTPUT>` | yes | Output `.rseq` path. Parent directory must already exist. |

Behavior:

- Collects every regular file in `--input-dir` whose extension is `.rbc`
  (case-insensitive), sorts them lexicographically by path, and packs them in
  that order. Canonical zero-padded names (`frame_000000.rbc`, …) sort in
  numeric frame order; non-padded names sort lexicographically.
- Validates every `.rbc` via `decode_rbc` and requires consistent width, height,
  and rational FPS across all frames.
- Deduplicates identical `.rbc` byte payloads in deterministic first-seen order.
- Emits v2 chunks: each unique chunk is deterministically Zstd-compressed at a
  fixed level, storing raw bytes when compression does not shrink the chunk.
- The embedded audio bytes are preserved verbatim after validating RIFF/WAVE
  magic.
- Byte-identical to `compile --emit-rseq` when given the same `.rbc` frames and
  the same WAV bytes.

Example:

```sh
rastr compile examples/hello.yaml --out-dir out/hello
rastr pack --input-dir out/hello -o out/hello.rseq
```

With audio:

```sh
rastr compile examples/showcase.yaml --out-dir out/showcase --render
rastr pack --input-dir out/showcase --audio out/showcase/audio.wav -o out/showcase.rseq
```

Errors include missing/unreadable directory, no `.rbc` files found
(`no `.rbc` frame files found in ...`), corrupt/mismatched `.rbc` payloads,
invalid audio magic, and write failures.

---

## `rastr inspect`

```text
rastr inspect <INPUT>
```

Validates a `.rbc` or `.rseq` file and prints a plain-text summary to stdout.
Detection: if the input path ends in `.rseq` (case-insensitive) **or** the file
starts with `RSEQ`, it is decoded as `.rseq`; otherwise it is decoded as
`.rbc`. `.rir` text is not accepted by `inspect`.

### `.rbc` summary

Example:

```sh
rastr inspect out/hello/frame_000000.rbc
```

```text
width 128
height 128
frame 0
rate 30/1
ops 2
bytes 35
```

(`bytes` is the exact file size.)

### `.rseq` summary

Example:

```sh
rastr inspect out/hello.rseq
```

```text
width 128
height 128
rate 30/1
frames 60
unique_chunks 60
dedup_ratio 1.0000
chunk_pool_raw 5960
chunk_pool_compressed 4220
compression_ratio 1.4123
audio_bytes 0
bytes 5462
```

Fields:

- `width` / `height`: canvas dimensions.
- `rate`: rational FPS as `<num>/<den>`.
- `frames`: frame count in the index table.
- `unique_chunks`: number of distinct `.rbc` payloads stored in the chunk pool.
- `dedup_ratio`: `unique_chunks / frames`, printed with 4 decimals.
- `chunk_pool_raw`: total decoded raw `.rbc` bytes across unique chunks.
- `chunk_pool_compressed`: total stored bytes across unique chunks (raw chunks
  count at their raw length; Zstd-compressed chunks count at their compressed
  length).
- `compression_ratio`: `chunk_pool_raw / chunk_pool_compressed`, printed with 4
  decimals (`1.0000` for uncompressed pools/legacy v1 files).
- `audio_bytes`: embedded WAV size in bytes (`0` when silent).
- `bytes`: exact `.rseq` file size.

Invalid magic, unsupported versions, truncation, trailing bytes, corrupt chunks,
canvas/FPS mismatches, out-of-range chunk indices, and invalid embedded audio
fail with `failed to decode `<path>`: <detail>` and exit 1.

---

## `rastr render`

```text
rastr render [OPTIONS] --output <OUTPUT> <INPUT>
```

Renders one frame to a lossless image (`.ppm` or `.png`) and optionally reports
content-addressed cache hits/misses.

| Argument / flag | Required | Description |
| --- | --- | --- |
| `<INPUT>` | yes | `.rbc`, `.rir`, or `.rseq` file. Extension match is case-insensitive for `.rbc`/`.rir`; `.rseq` is detected by extension. |
| `-o`, `--output <IMAGE>` | yes | Output image path; extension determines format: `.ppm` or `.png` (case-insensitive). |
| `--frame <N>` | no | Frame index for `.rseq` input. Defaults to 0 for `.rseq`. For `.rbc`/`.rir`, only `0` (or omission) is allowed; a non-zero value is an explicit error. |
| `--cache-dir <DIR>` | no | Use `FrameCache` rooted at this directory. First render prints `cache: miss <12-hex-prefix>`; subsequent identical frames print `cache: hit <12-hex-prefix>`. |

Formats:

- `.ppm`: binary P6 header `P6\n<w> <h>\n255\n` followed by tightly packed
  8-bit RGB bytes.
- `.png`: lossless 8-bit RGB PNG.
- `.rseq`: frame `N` is fetched in O(1) from the container's frame index table,
  then rendered exactly like the equivalent standalone `.rbc`.

Examples:

```sh
# Standalone frame program
rastr render out/hello/frame_000000.rbc -o out/f0.ppm

# Lossless text IR (assembled then rendered)
rastr render out/frame.rir -o out/f0.png

# One frame from a sequence container, cached
rastr render out/hello.rseq --frame 0 -o out/f0.ppm --cache-dir out/cache
```

Expected cached stdout on consecutive runs:

```text
cache: miss e77bd34b08cf
cache: hit e77bd34b08cf
```

Without `--cache-dir`, `render` prints nothing on success.

Explicit errors:

- Missing/unsupported output extension (`expected `.ppm` or `.png``).
- Missing/unsupported input extension for `.rbc`/`.rir`
  (`expected `.rbc` or `.rir``).
- `--frame <N>` on a single-frame `.rbc`/`.rir` where `N != 0`.
- `--frame <N>` on `.rseq` where `N >= frame_count`.
- Invalid/corrupt input or mismatched cached image format.
- Output parent directory must already exist; write failures are reported as
  `failed to write `<path>`: ...`.

---

## `rastr stitch`

```text
rastr stitch [OPTIONS] --output <OUTPUT.mp4> [INPUT]
```

Encodes ordered frames into an H.264 MP4; when WAV audio is present it is muxed
as AAC. Two input modes are supported:

### Mode A — `.rseq` container

```sh
rastr stitch <file.rseq> -o <out.mp4>
```

- Reads and strictly validates the `.rseq` container.
- Infers rational FPS from the container header (`--fps` is not needed; if
  supplied it is ignored in `.rseq` mode).
- Creates a temporary directory (`rastr-stitch-<pid>-<id>-rseq`), renders every
  frame directly via `rastr_backend::execute_rbc` and
  `rastr_cache::encode_image` (`ImageFormat::Ppm`) into
  `frame_<index:0width>.ppm` (without duplicating frames into a temporary
  `FrameCache`), and writes embedded audio to `audio.wav` when present.
- Invokes the directory stitch path and removes the temporary directory on drop
  (success or failure).

### Mode B — frame directory

```sh
rastr stitch --input-dir <dir> --fps <num>/<den> -o <out.mp4>
```

A positional directory is also accepted: `rastr stitch <dir> --fps <num>/<den> -o <out.mp4>`.

| Argument / flag | Required | Description |
| --- | --- | --- |
| `[INPUT]` | one input source | Positional `.rseq` file or frame directory. |
| `--input-dir <DIR>` | one input source | Directory with `.ppm` or `.png` frames. Cannot be combined with positional input. |
| `--fps <num>/<den>` | required for directory input | Rational frame rate. Strict format: exactly one `/`, both sides non-zero `u32`. |
| `-o`, `--output <OUT.mp4>` | yes | Output file; extension must be `.mp4` (case-insensitive). |
| `--crf <0..=51>` | no | Optional H.264 Constant Rate Factor passed to `ffmpeg` as `-crf <val>`. Values outside `0..=51` fail loudly. |
| `--preset <NAME>` | no | Optional H.264 encoding preset passed to `ffmpeg` as `-preset <val>`. Valid values: `ultrafast`, `superfast`, `veryfast`, `faster`, `fast`, `medium`, `slow`, `slower`, `veryslow`. |

Directory behavior:

- Collects all `.ppm` and `.png` files in the directory, sorts lexicographically,
  and requires at least one frame.
- Rejects mixed frame extensions (`found `.<a>` and `.<b>``).
- Requires `ffmpeg` on `PATH`; checks it before running and reports an actionable
  error if it cannot be started.
- Automatically muxes `<dir>/audio.wav` when that file exists (there is no
  separate audio flag for `stitch`).
- Runs:

  ```text
  ffmpeg -hide_banner -loglevel error -y \
    -framerate <num>/<den> -pattern_type glob -i '<dir>/*.<ext>' \
    [-i '<dir>/audio.wav' -c:a aac -shortest] \
    -c:v libx264 [-crf <0..=51>] [-preset <name>] -pix_fmt yuv420p <out.mp4>
  ```

- Fails if `ffmpeg` exits non-zero.

Examples:

```sh
# From a single-file sequence
rastr stitch out/showcase.rseq -o out/showcase.mp4

# From rendered PPM frames
rastr stitch --input-dir out/hello --fps 30/1 -o out/hello.mp4

# Audio is auto-detected when out/showcase/audio.wav exists
rastr stitch --input-dir out/showcase --fps 30/1 -o out/showcase.mp4
```

Explicit errors:

- Both positional input and `--input-dir`, or neither:
  `pass either a positional input or `--input-dir`, not both` /
  `rastr stitch` requires an input: a `.rseq` file or `--input-dir <dir>``.
- Directory input without `--fps`:
  `rastr stitch` on a frame directory requires `--fps <num>/<den>`` (or
  `rastr stitch` requires `--fps <num>/<den>` for a frame directory`).
- Invalid FPS (`invalid --fps `<value>`: expected <num>/<den>`, non-u32 parts, or
  zero numerator/denominator).
- Non-`.mp4` output extension:
  `unsupported stitch output extension `.<ext>` for `<path>`; only `.mp4` is supported`.
- Empty directory: `no frame images (`.ppm` or `.png`) found in `<dir>``.
- Invalid `--crf`: `invalid --crf `<val>`: expected an integer in 0..=51`.
- Invalid `--preset`: `invalid --preset `<val>`: expected one of ultrafast, superfast, veryfast, faster, fast, medium, slow, slower, veryslow`.
- Missing ffmpeg: error mentions `ffmpeg` is required for `rastr stitch` and
  `Install ffmpeg and ensure it is on PATH.`

---

## `rastr asm`

```text
rastr asm <INPUT.rir> -o <OUTPUT.rbc>
```

Assembles canonical `.rir` text into canonical `.rbc` bitcode.

- Reads the input, parses it with `rastr_ir::asm`, validates the resulting
  `FrameProgram`, then encodes with `encode_rbc`.
- Writes `<OUTPUT.rbc>` only after successful parse/validation/encode.
- Parse errors include the 1-based line number, e.g.:

  ```text
  rastr: error: failed to assemble `bad.rir`: line 5: unknown operation `bogus`
  ```

`.rir` syntax:

```text
rastr-ir 0
frame <u64>
rate <num>/<den>
size <width>x<height>
clear #rrggbb
fill_span <offset> <count> #rrggbb
blit_rect <x> <y> <w> <h> #rrggbb
blit_pixels <offset> <stride> <w> <h> <lowercase-hex-bytes>
```

- Line 1 must be `rastr-ir 0`; `frame`, `rate`, and `size` must appear in that
  order, once each, before any operation.
- Blank lines and lines starting with `#` are ignored. `#` inside an operation
  line starts a color token, not a comment.
- Colors are exact lowercase `#rrggbb`. `BlitPixels` payload is lowercase hex,
  two digits per byte. Unknown directives, extra/missing tokens, uppercase or
  malformed hex, signs, and out-of-range values are rejected with a line number.

Example:

```sh
cat > /tmp/frame.rir <<'RIR'
rastr-ir 0
frame 0
rate 30/1
size 4x4
clear #101820
blit_rect 1 1 2 2 #ff8800
RIR
rastr asm /tmp/frame.rir -o /tmp/frame.rbc
```

---

## `rastr disasm`

```text
rastr disasm <INPUT.rbc>
```

Decodes canonical `.rbc` bitcode (validating magic, version, opcount bounds,
truncation, trailing bytes, and IR geometry) and prints the canonical `.rir`
projection to stdout, ending with exactly one newline.

```sh
rastr disasm /tmp/frame.rbc
```

```text
rastr-ir 0
frame 0
rate 30/1
size 4x4
clear #101820
blit_rect 1 1 2 2 #ff8800
```

`asm` and `disasm` are lossless inverses: `asm(disasm(program)) == program`.

---

## Reserved subcommands

These commands exist in the CLI but are explicit stubs; each fails with exit 1
and an error containing `not implemented yet`:

- `rastr validate <INPUT.yaml>`
- `rastr plan <INPUT.yaml>`

Use `rastr compile <INPUT.yaml> --plan` for the implemented plan summary and
`rastr compile` for render/build behavior.


---

## `rastr schema`

```text
rastr schema [--kind scene|plan|scopes|all]
```

Exports deterministic JSON Schema (draft 2020-12) documents:

- `--kind scene` (default included in `all`): strict scene YAML schema
  (`$id: https://rastr.dev/schema/scene.json`) covering canvas, elements,
  shapes (including `svg_path` morph/dash/join/cap, `model3d`, `custom_shader_3d`),
  effects (including `lut3d` interpolation, `curves` hue curves, `hsl_qualifier`),
  lights (directional/point/spot/ambient/environment), `camera3d`,
  `post_effects`, `compositions`, `audio`, and `working_space`.
- `--kind plan`: structured line-grammar schema for `rastr compile --plan`
  (both v0.1 and `--emit-v2`), including `working_space`, `svg_path`, lights,
  grading, and IR plan lines.
- `--kind scopes`: JSON schema matching `rastr scopes` output (`ColorScopes`).
- `--kind all` (default): object with keys `plan`, `scene`, `scopes`.

Output is pretty-printed deterministic JSON with sorted object keys; repeated
runs are byte-identical. Unknown `--kind` values fail via `clap`.

```sh
rastr schema --kind scopes
rastr schema --kind all > rastr-schemas.json
```

### Wave B CLI notes

- `rastr build <main.yaml>` is implemented (see above); `main.yaml` project
  manifests use strict `deny_unknown_fields` with `canvas`, `groups`
  (`path`, `start_frame`, optional `range`/`blend`/`opacity`), optional global
  `post_effects`, and master `audio`/`fx`.
- `camera3d.lens` accepts opt-in `lens_distortion: {k1, k2}` and
  `cos4_vignette` (boolean or strength in `[0, 1]`), both default off.
- Global `post_effects` accepts `turbulent_displace` (`seed`, `frequency`,
  `octaves`, optional `persistence`/`amplitude_px`/`speed`), emitted as IR v0.2
  display post-op tag 21. `lens_distortion` is linear-HDR post-op tag 20.

### Wave D CLI notes

- IR v0.2 adds post-op tags `23..30` for the reusable display-space VFX ops:
  `zoom_blur`, `swirl`, `circular_ripple`, `edge_glow`, `replace_color`,
  `pixelate`, `spectral_map`, and `radial_rays`. They are available in global
  `post_effects` and per-element `effects` (`--emit-v2`), with CPU golden and
  Vulkan GPU parity (`MAE <= 1.0`, `cargo test --features gpu --test v2_gpu`).
- `rastr compile --emit-v2 --plan` prints one
  `post_effect <name> display ...` line per VFX op with its exact lowered math
  (scale/rotation/wheel formulas, Sobel normalization, bilinear filtering, and
  identity-at-zero behavior).
- `rastr schema --kind scene` includes all eight effect schemas with strict
  bounds and `additionalProperties: false`.

### Wave A CLI notes

- IR v0.2 `.rbc` format version is `3` (adds `draw_path`, `working_space`,
  `set_lighting` point/spot lights, `draw_mesh3d` velocity, `lut3d`
  interpolation, `hue_curves`, `hsl_qualifier`); `.rseq` v2 format version is
  `7` (adds `paths` and `hue_curves` pools). `.rseq` v2 containers written by
  earlier versions fail loudly with a version error.
- `rastr compile --emit-v2 --plan` includes accurate lines for point/spot
  light range/cone fields, `working_space`, `svg_path` morph/dash/stroke fields,
  and the exact linear/display grading math.

### Wave C CLI notes

- IR v0.2 adds opcode `0x13` `draw_mesh3d_instanced`, post-op tag `22`
  `hdr_bloom`, and the content-addressed `ResourcePoolV2.instances` pool;
  `.rseq` v2 format version is now `8` (adds the `instances` pool). `.rbc` v0.1
  and the `.rseq` v0.1 formats remain frozen.
- `--aov <passes>` exports Deterministic AOV visualization PPM files under
  `<out-dir>/aov/<pass>/` for `depth`, `normal`, `albedo`, `emission`, and
  `velocity`. It requires `--render` (and `--emit-v2` on `compile`) and is
  rejected with `--plan`.
- `rastr compile --emit-v2 --plan` now reports `frame0_instances <count>`,
  `pbr_mesh_instanced slot=<mesh> instance_buffer=<id> instances=<n> ...`
  with the exact transform/tint composition math, and
  `hdr_bloom threshold=... intensity=... radius=... bright_pass=max(r,g,b)>(threshold>1.0) ...`.
