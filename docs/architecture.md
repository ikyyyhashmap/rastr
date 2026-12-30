# Architecture, Formats, and Design Principles

Normative specifications live in [`specs/`](../specs/):

- [../specs/architecture.md](../specs/architecture.md) — layer boundaries and
  determinism contract.
- [../specs/layer0-ir.md](../specs/layer0-ir.md) — frozen Layer 0 invariants,
  `.rbc` / `.rir` encodings, and `.rseq` container layout.
- [../specs/compiler.md](../specs/compiler.md) — compiler passes, animation,
  transforms, simulation, compositing, and pre-comps.
- [../specs/audio.md](../specs/audio.md) — audio clock, clip synthesis/mixing,
  and WAV rules.

This page summarizes the implemented codebase and links to those documents
rather than redefining their requirements.

## Crate map

| Crate | Responsibility | Safety / determinism boundary |
| --- | --- | --- |
| `rastr-ir` | Frozen Layer 0 types (`Rational`, `FrameHeader`, `Rgb`, `Op`, `FrameProgram`), `.rbc` binary codec, `.rir` text codec, `.rseq` container (deduplicated Zstd-compressed chunk pool) plus streaming `RseqWriter` (SHA-256 dedup, bounded memory, byte-identical to `encode_rseq`), validation errors. | Pure, safe Rust (`zstd-rs` is `no_std` + `#![forbid(unsafe_code)]`). No clocks, no hidden state; file I/O only in `read_rseq_file` / CLI streaming paths. |
| `rastr-compiler` | Strict YAML parse/validate (`spec`), pre-comp flattening (`precomp`), repeat expansion (`expand`), deterministic simulation bake (`sim`, plus procedural `move_effects`), per-frame evaluation (`eval`), affine transforms/parenting (`transform`), curves/keyframes (`keyframes`), software compositor (`composite`), effects/blends (`effects`), typography (`text`), media assets (`assets`: PNG/JPEG images, SVG paths, ffmpeg-backed video frame cache; immutable `Arc` payloads), physical camera/optics (`camera_optics`), software 3D pipeline (`scene3d`: OBJ meshes, camera/lights/fog, Z-buffer shading), lowering, bounded-window parallel streaming compilation (`compile_scene_streaming` via `std::thread::scope`), and `plan_summary` (`lower`). | Safe Rust; no FFI. Shells out to `ffmpeg` and reads file `mtime`/size in `assets.rs` for video frame extraction caching. Emits validated `FrameProgram`s in deterministic ascending frame order regardless of `--jobs`. |
| `rastr-audio` | Exact rational sample clock, deterministic sine/noise synthesis, WAV-file decode, linear fades/pan/mix/clamp, deterministic biquad filters / soft limiter / echo (`fx`), zero-dependency PCM16 WAV encode/decode. | Pure Rust + file reads; no OS entropy; no floating-point cumulative time. |
| `rastr-backend` | Stateless CPU executor for the four Layer 0 ops returning packed RGB bytes. | Safe Rust; the only crate that *may* contain FFI/`unsafe` in the future, but contains none today. |
| `rastr-cache` | SHA-256 content-addressed disk cache (`SHA-256(canonical .rbc bytes) -> PPM/PNG`), atomic writes, image encoding. | Pure safe Rust; keys strictly on `.rbc` content hash. |
| `rastr-cli` | `rastr` binary wiring `disasm`/`asm`/`inspect`/`render`/`stitch`/`compile`/`pack` and reserved `validate`/`plan`/`build` stubs. | Pure safe Rust; calls external `ffmpeg` only for `stitch` (video frame extraction also calls `ffmpeg` from `rastr-compiler/src/assets.rs`). |

Workspace-level lints in the root `Cargo.toml` set
`unsafe_code = "forbid"`, `missing_docs = "warn"`,
`unreachable_pub = "warn"`, and `unused_must_use = "warn"`. There are zero
`unsafe` blocks/items and zero `allow(unsafe_code)` attributes in the
workspace; `tests/scaffold_integrity.rs` asserts the `unsafe_code` lint and
checks the main crate entry points for `unsafe` blocks/items/allowances.

## Compiler pipeline and formats

```text
YAML scene
  -> spec: strict parse/validate -> NormalizedScene
  -> precomp: flatten use_comp (rational time remap, overrides, cycles)
  -> expand: procedural repeat -> ExpandedElement list
  -> sim: deterministic gravity/particle bake over 0..frames
  -> eval: per-frame transforms, keyframes/curves, parent matrices
  -> lower/composite: fast-path BlitRect or software BlitPixels
  -> rastr-ir: canonical .rbc per frame / .rir text / .rseq container
  -> rastr-backend / rastr-cache: RGB -> PPM/PNG
  -> rastr-audio: PCM16 WAV -> ffmpeg AAC mux in MP4
```

`lower::plan_summary` is a pure projection of the normalized/expanded scene:
it reports canvas, FPS, frames, background, expanded element count, each
element's range/fill/path (`blit_rect` or `blit_pixels`) and simulation type,
the simulation count, and (when present) `post_effects` and `audio_clips`
counts. It does not execute rendering or mutate state.

## Frozen Layer 0 IR

Time at Layer 0 is strictly an integer zero-based `frame_index: u64` paired with
a rational rate `Rational { num: u32, den: u32 }` (`den != 0`). Seconds are never
stored as floating-point values. Every `FrameProgram` is a self-contained
snapshot: header `{width, height, frame_index, rate}` plus an ordered list of
pixel ops applied in painter's order (last write wins). `FrameProgram::validate()`
checks non-zero dimensions, a non-zero rate denominator, framebuffer size
overflow (`width * height * 3` must fit `usize`), and every operation's bounds
and payload length.

The four frozen opcodes:

| Opcode | IR op | Fields | Semantics |
| --- | --- | --- | --- |
| `0x01` | `Clear` | `rgb: [u8; 3]` | Fill the entire framebuffer. |
| `0x02` | `FillSpan` | `offset: usize`, `count: usize`, `rgb` | Fill `count` contiguous flat pixels starting at `offset`. |
| `0x03` | `BlitRect` | `x, y, w, h: u32`, `rgb` | Fill an axis-aligned rectangle. |
| `0x04` | `BlitPixels` | `offset: usize`, `stride: usize`, `w, h: u32`, `pixels: Vec<u8>` (`w*h*3` bytes) | Copy tightly packed RGB rows into strided framebuffer rows. |

`.rbc` canonical binary (all integers little-endian, fixed-width portable):

```text
offset  size  field
0       4     magic = b"RBIR"
4       2     format version = 1 (u16)
6       4     width (u32)
10      4     height (u32)
14      8     frame_index (u64)
22      4     rate_num (u32)
26      4     rate_den (u32)
30      4     op_count (u32)
34      ...   ops, each: 1-byte opcode tag + little-endian fields
```

Op payloads:

- `0x01 clear`: `r, g, b: u8`
- `0x02 fill_span`: `offset: u64, count: u64, r, g, b: u8`
- `0x03 blit_rect`: `x, y, w, h: u32, r, g, b: u8`
- `0x04 blit_pixels`: `offset: u64, stride: u64, w: u32, h: u32, byte_len: u64, pixels: [u8; byte_len]`

`encode_rbc` validates before writing. `decode_rbc` rejects bad magic,
unsupported versions, unknown opcodes, truncated input, trailing bytes, and
op counts larger than the remaining bytes can hold (guarding allocation), then
re-validates the decoded program.

`.rir` is a strict lossless text projection (line 1 `rastr-ir 0`, then `frame`,
`rate`, `size` in order, then one op per line):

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

Blank lines and `#`-prefixed comments are ignored; `#` in an operation line is
a color token. Colors are exact lowercase `#rrggbb`, `blit_pixels` bytes are
lowercase hex, and errors report 1-based line numbers. See
[../specs/layer0-ir.md](../specs/layer0-ir.md) for the full grammar and error
policy.

## `.rseq` single-file sequence container

`.rseq` is layered strictly above `.rbc`; it does not change `.rbc` or any
Layer 0 opcode. Version 2 (current canonical output) is all little-endian:

```text
offset  size  field
0       4     magic = b"RSEQ"
4       2     format version = 2 (u16)
6       4     width (u32)
10      4     height (u32)
14      4     fps_num (u32)
18      4     fps_den (u32)
22      8     frame_count (u64)
30      4     chunk_count (u32)
34      ...   chunk pool, per unique chunk:
                raw_len: u64          (decoded .rbc byte length)
                compressed_len: u64   (stored byte length)
                stored bytes: [u8; compressed_len]
...     ...   frame index table: frame_count * u32 chunk_index
...     8     audio_len (u64; 0 = silent)
...     ...   raw RIFF/WAVE bytes (audio_len bytes)
```

- If `compressed_len == raw_len`, the stored chunk bytes are the raw canonical
  `.rbc` payload (compression did not shrink it).
- If `compressed_len < raw_len`, the stored bytes are a single standard Zstd
  frame. Compression uses `zstd-rs` (pure safe Rust, `no_std`, zero
  dependencies, `#![forbid(unsafe_code)]`) with a fixed configuration
  (`CompressionConfig::DEFAULT`, level 3, no dictionary, no checksum, no
  timestamps) and fresh single-threaded compressor state per chunk — output is
  deterministic across runs.
- Version 1 files (uncompressed: each chunk is `u64 byte_len` + raw `.rbc`)
  remain decodable; v1 chunks report `compressed_len == raw_len`. Invalid
  versions are rejected explicitly.

Implementation (`crates/rastr-ir/src/seq.rs`):

- **Chunk pool deduplication:** `encode_rseq` validates every frame with
  `decode_rbc`, requires identical canvas width/height and rational FPS across
  all frames, and stores identical `.rbc` payloads once in deterministic
  first-seen order. The frame index table maps each frame to its pool entry, so
  repeated/static frames cost no duplicate bytes. Each unique chunk is then
  compressed independently.
- **O(1) access:** `SequenceContainer::frame_rbc(frame_index)` indexes the frame
  table directly and returns the corresponding decoded `.rbc` slice;
  out-of-range frames and chunk indices return explicit errors. Container
  metadata stores per-chunk `chunk_raw_lens` / `chunk_compressed_lens` and
  exposes `chunk_pool_raw_bytes()` / `chunk_pool_compressed_bytes()` for
  inspection.
- **Embedded audio:** `audio_wav: Option<Vec<u8>>`; non-empty audio must start
  with `RIFF`/`WAVE` magic (the encoder checks bytes 0..4 and 8..12) and is
  preserved byte-for-byte. `audio_len == 0` decodes to `None`.
- **Strict decoding:** `decode_rseq` checks magic, version, header invariants
  (`FrameHeader` validation before allocation), chunk-count bounds, per-chunk
  `compressed_len`/`raw_len` invariants, truncation, Zstd decompression status
  and consumed length, decoded length matching `raw_len`, each chunk's `.rbc`
  validity and canvas/FPS consistency, frame table bounds and chunk index
  range, audio magic, and rejects trailing bytes. Errors carry actionable
  context (frame/chunk index, byte offset).
- **Canonical determinism:** identical frame payloads and audio bytes always
  produce byte-identical `.rseq` output. `rastr pack` and
  `rastr compile --emit-rseq` produce the same bytes for the same inputs.

CLI operations over `.rseq` (`inspect`, `render --frame`, `stitch`, `pack`,
`compile --emit-rseq`) are documented in [cli.md](cli.md).

## Backend, cache, and image encoding

`rastr-backend::execute_frame(&FrameProgram)` validates the program, allocates a
zeroed packed RGB buffer (`width * height * 3`), and applies ops in order using
safe slice operations (`chunks_exact_mut(3)`, `copy_from_slice`).
`execute_rbc(&[u8])` decodes, executes, and returns `(FrameHeader, Vec<u8>)`.
There is no state shared across frames, no time awareness, and no renderer
heuristics.

`rastr-cache` keys entries by the SHA-256 of the exact canonical `.rbc` bytes.
On a hit it returns stored image bytes only if they match the requested format
(PPM signature `P6\n` or PNG signature); a format mismatch is an explicit error.
On a miss it executes one frame through `rastr-backend`, encodes it, and stores
it atomically by writing a unique temporary file in the cache directory, calling
`flush`/`sync_all`, and renaming into place; temporary files are removed on
failure. Entries are stored under their full lowercase hex digest.

Image encoding (`rastr-cache::encode`):

- **PPM:** `P6\n<width> <height>\n255\n` header followed by raw packed RGB.
- **PNG:** lossless 8-bit RGB, encoded via the `png` crate.

## Determinism guarantees

1. **Integer frame clock + rational FPS.** Layer 0 stores `frame_index: u64` and
   `Rational { num, den }`; no floating-point seconds are persisted. Compiler
   animation evaluates at integer frame indices (and fractional *frame* times
   only inside deterministic motion-blur sampling); audio derives sample
   offsets with exact `u128` integer truncating division and never accumulates
   floating-point time.
2. **Pure-arithmetic math.** `rastr-compiler/src/math.rs` provides deterministic
   `sin`/`cos` (degree/radian), `exp`, `ln`, `pow`, and `sqrt` using fixed-iteration
   algorithms rather than platform `libm`; `rastr-audio` uses
   its own deterministic Taylor sin/cos and integer/absolute-sample phase
   derivation. Curve solvers (`CubicBezier`, `Spring`, `Bounce`, `Elastic`,
   `Cyclic`) have fixed iteration/closed-form formulas. 3D math (`scene3d.rs`)
   uses the same deterministic helpers. Results are byte-identical across
   platforms for the same inputs.
3. **Seeded randomness only.** Particle emitters and noise audio clips both use
   `SplitMix64` seeded strictly from the YAML `seed`/`seed` field. There is no
   OS entropy or hidden mutable state in frame evaluation; the only filesystem
   timestamp read is in `rastr-compiler/src/assets.rs`, which reads source
   video file `mtime` (and byte size) solely to key its on-disk `ffmpeg` frame
   extraction cache.
4. **Deterministic ordering.** Elements remain in declaration painter's order;
   parent matrices resolve in topological order; `BTreeMap`/`HashMap` usage for
   lookups does not affect output ordering; canonical binary/text/container
   encoders write fixed layouts; the cache key is a content hash.
5. **Explicit errors over fallbacks.** Unknown YAML keys, duplicate ids, invalid
   ranges/colors/fps/curves/shapes/effects, unknown parents/mask targets,
   parent/composition cycles, malformed or truncated `.rbc`/`.rir`/`.rseq`,
   invalid WAV files, and out-of-range frames all fail loudly with contextual
   messages; no silent clamping or default guessing.
6. **No `unsafe`.** `unsafe_code = "forbid"` is set workspace-wide and no crate
   contains `unsafe` code or allowances. External crates are vetted: `zstd-rs`
   (`#![forbid(unsafe_code)]`), `ttf-parser` (`#![forbid(unsafe_code)]`),
   `font8x8` (pure data/rust), `image` with only `png`/`jpeg` pure-Rust
   features, and `sha2`. `ab_glyph`/`fontdue` were rejected because their
   dependency trees contain `unsafe`. `vendor/` is a placeholder for future
   third-party renderer cores; any future FFI must stay confined to
   `rastr-backend`.

The `.rseq` container extends the same guarantees to the audio payload: the
audio section is raw canonical PCM16 WAV bytes and is embedded without
re-interpretation.

## Declarative media, typography, and 3D passes

- **Typography (`text.rs`)** rasterizes text into a premultiplied RGBA buffer
  sized to the element `dim`. With `font_path: None` it uses deterministic
  `font8x8` bitmap glyphs scaled to `font_size`; with a font path it parses the
  font with pure-safe `ttf-parser`, flattens cubic/quadratic outlines with
  fixed tolerance, and fills contours with a nonzero-winding rasterizer.
  `typewriter` reveals `floor(progress * chars)` characters deterministically.
- **Assets (`assets.rs`)** decode PNG/JPEG once per compilation with the
  pure-Rust `image` crate (`png` + `jpeg` features only) into immutable RGBA
  buffers and fit them with deterministic bilinear scaling (`contain`, `cover`,
  `stretch`). SVG paths (`M/L/H/V/C/Q/Z` absolute/relative) flatten Béziers at
  tolerance 0.25 / depth <= 8 and rasterize fill + optional stroke. Video clips
  are sampled one frame at a time via `ffmpeg` into a temp cache keyed by
  SHA-256 of `(resolved path, frame index, mtime nanos, byte size)`, with
  explicit errors when `ffmpeg` is missing or the frame is out of bounds.
- **Unified 3D (`layers3d.rs`, `scene3d.rs`)** renders `.obj` meshes and any
  `is_3d` 2D layer (text/image/video/shape/SVG/gradient) into one shared
  deterministic `f64` Z-buffer: perspective-correct textured quads with near/far
  clipping, full 3D parent hierarchies, opaque-first + depth-sorted transparent
  compositing, camera rigs, and optional depth-of-field blur. Pure 2D scenes
  keep the existing affine path so golden frames stay byte-identical.
- **Effects (`effects.rs`)** implement `box_blur`, `gaussian_blur`, `glow`,
  `color_grade`, `hue_saturation`, `invert`, `sharpen`, `unsharp_mask`,
  `drop_shadow`, `stroke`, and `motion_blur` deterministically on premultiplied
  RGBA layers and full-frame post stacks, with pure-arithmetic sRGB/linear
  conversion helpers (`srgb_to_linear`, `linear_to_srgb`).
- **Masks (`composite.rs`)** support `alpha`, `alpha_inverted`/`inverted_alpha`,
  `luma`, and `luma_inverted`, plus `matte_only` sources hidden from direct output.
- **Typography (`text.rs`)** adds `overflow: visible|clip` fitting and
  per-character/per-word animators (`progress`, `stagger`, `opacity`, `scale`,
  `y_offset`).
- **3D (`scene3d.rs`)** implements deterministic `Vec3`/`Mat4` math, a strict
  `.obj` parser (quads fan-triangulated, missing `vn` computes face normals,
  malformed/zero/out-of-range indices error), backface culling, near/far clip
  plane polygon clipping, perspective projection, barycentric triangle
  rasterization with a deterministic `f64` Z-buffer, `Flat`/`Lambert`/
  `BlinnPhong` shading against scene lights, and optional linear depth fog.
  It writes a premultiplied RGBA buffer that composites through the existing
  2D pipeline.
- **Procedural motion (`keyframes.rs`, `sim.rs`)** adds `Bounce`, `Elastic`,
  and `Cyclic { period }` curves, `move_effects` (`Oscillate`, `Swing`,
  `AutoShake` via seeded `SplitMix64`, `Pulse`, and `Echo` ghosts in lowering),
  and `repeat` modes `linear`, `radial`, and `grid`. All are pure functions of
  the integer frame clock and rational FPS.
- **Audio mastering (`rastr-audio::fx`)** adds per-clip and master effect
  chains: pure-Rust biquad `LowPass`/`HighPass`, rational soft-knee
  `SoftLimiter`, and sample-exact rational-delay `Echo`.

## Testing map

- `crates/rastr-ir` — IR validation, `.rbc`/`.rir` round-trips and rejection
  cases, `.rseq` dedup/compression/v1-compat/truncation/corruption tests (50 tests).
- `tests/declarative_showcase/` — full-feature showcase scene (`demo.yaml`,
  `assets/logo.png`, `assets/cube.obj`) with a fast smoke test and a full
  compile/render/stitch proof documented in `tests/declarative_showcase/README.md`.
- `crates/rastr-compiler` — strict YAML, animation/curves/repeat modes,
  transforms/parenting, simulation/move-effects, compositing/effects/pre-comps,
  text rasterization, SVG/image/video assets, and 3D pipeline tests (109 tests).
- `crates/rastr-backend` — per-op execution and validation (9 tests).
- `crates/rastr-cache` — content addressing, atomic writes, image encoding, and
  a 60-frame miss-then-hit pipeline proof (14 unit + 1 integration).
- `crates/rastr-audio` — clock drift, synthesis, envelopes, mixing, audio fx
  (biquad filters, soft limiter, echo), WAV encode/decode (28 tests).
- `crates/rastr-cli` — CLI contract/integration tests, including `.rseq`
  round-trips, frame parity with standalone `.rbc`, dedup, and stitched MP4
  audio/video probing (6 unit + 23 integration).
- `tests/scaffold_integrity.rs` — foundational files, YAML example parsing, and
  no-`unsafe` checks; `tests/golden_frames.rs` — deterministic golden-frame
  rendering tests backed by checked-in P6 PPM fixtures under `tests/golden/`.
