# Layer 0 IR Specification (v0.1 frozen core)

> Status: v0.1 core is implemented in `crates/rastr-ir`. This document locks
> the invariants and exact encodings; changes require deterministic tests and
> golden checks per `AGENTS.md`.

## Invariants

1. **Time is discrete.** The clock is an integer `frame_index: u64` (zero-based).
   Frame rate is a rational number `Rational { num: u32, den: u32 }` with
   `den != 0`. Seconds are derived for display only and never stored as floats
   in IR or used for frame math.
2. **Frame programs are self-contained.** A `FrameProgram` includes everything
   needed to execute that frame: frame index, rational rate, dimensions, and a
   painter's-order list of 2D pixel operations. It must not reference prior
   frames, cache state, wall-clock time, or mutable global state.
3. **Referential transparency.** Executing a `FrameProgram` is a pure function
   of its content. The same program always produces the same packed RGB bytes.
4. **No silent clamping or defaults.** Validation, binary decoding, and text
   parsing reject invalid dimensions, zero denominators, out-of-bounds writes,
   buffer length mismatches, unknown opcodes/directives, and trailing bytes.
5. **Integer frame math only.** No floating-point seconds, no implicit frame
   ranges, no guessed defaults.

## Canonical types (`rastr-ir`)

- `Rational { num: u32, den: u32 }` — `den == 0` is rejected.
- `FrameHeader { width: u32, height: u32, frame_index: u64, rate: Rational }`
  — zero width/height rejected; `width * height * 3` must fit in `usize`.
- `Rgb([u8; 3])` — sRGB bytes ready for framebuffer output.
- `Op` — strictly painter's order (last write wins):
  - `Clear { rgb }` — fill the entire framebuffer.
  - `FillSpan { offset, count, rgb }` — contiguous flat pixel offset run.
  - `BlitRect { x, y, w, h, rgb }` — axis-aligned flat rectangle.
  - `BlitPixels { offset, stride, w, h, pixels }` — tightly packed `w * h * 3`
    RGB bytes copied into strided framebuffer rows.
- `FrameProgram { header, ops }` — `validate(&self) -> Result<(), IrError>`
  validates the header and every operation's bounds and buffer length.

## Canonical binary bitcode (`.rbc`, `rastr-ir::binary`)

Fixed little-endian layout, portable across 32-bit and 64-bit targets:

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
34      ...   ops
```

Each op is a 1-byte opcode tag + explicit little-endian fields:

- `0x01 clear`: `r: u8, g: u8, b: u8`
- `0x02 fill_span`: `offset: u64, count: u64, r: u8, g: u8, b: u8`
- `0x03 blit_rect`: `x: u32, y: u32, w: u32, h: u32, r: u8, g: u8, b: u8`
- `0x04 blit_pixels`: `offset: u64, stride: u64, w: u32, h: u32, byte_len: u64, pixels`

`encode_rbc` validates before encoding. `decode_rbc` rejects bad magic,
unsupported versions, unknown opcodes, truncated inputs, trailing bytes, and
op counts larger than the remaining input can hold, then calls `validate()`.

## Lossless text format (`.rir`, `rastr-ir::text`)

Strict 1-to-1 projection of the IR, with no implicit defaults, floats, or
syntactic sugar:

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

- Colors use exact lowercase `#rrggbb`.
- `BlitPixels` payload is lowercase hex with two digits per byte.
- Blank lines and `#`-prefixed comment lines are ignored; `#` within an op
  line is a color token.
- The parser rejects unknown directives, extra/missing tokens, uppercase or
  malformed hex, sign prefixes, and invalid numbers with 1-based line numbers.

## Executor (`rastr-backend`)

`execute_frame(&FrameProgram)` validates first, allocates a zeroed packed RGB
buffer (`width * height * 3`), and applies each op in order using safe slice
operations (`chunks_exact_mut(3)`, `copy_from_slice`). `execute_rbc(&[u8])`
decodes, executes, and returns `(FrameHeader, Vec<u8>)`. The executor knows
nothing about 3D math, time, or global state, and contains no `unsafe` code.

## Later layers (not in v0.1)

Camera, geometry, materials, lighting, animation tracks, and YAML lowering are
future work. They must preserve the self-contained snapshot and integer-frame
invariants above when introduced.

## YAML compiler (`rastr-compiler`, v0.1)

> Full upgraded frontend specification (keyframes, transforms/parenting,
> simulation, compositing/masks/effects, pre-comps, fast-path rules) lives in
> [`compiler.md`](compiler.md). The v0.1 authoring schema below remains fully
> supported for backward compatibility.

The YAML authoring schema is a strict, typed scene description:

```yaml
canvas:
  width: 128
  height: 128
  fps: 30/1
  frames: 60
  background: "#101820"
elements:
  - id: box
    range: [0, 60]            # half-open [start, end), 0 <= start < end <= frames
    pos: [0, 0]               # static, or { from, to, ease, physics? }
    dim: [16, 16]             # static, or { from, to, ease } (non-negative)
    fill: "#ff8800"
    repeat:                   # optional procedural expansion
      count: 3
      step_pos: [0, 24]
      step_delay: 0
```

- `ease` is one of `linear`, `ease_in`, `ease_out`, `ease_in_out`, `step`.
- `physics` (tweened `pos` only) specifies exactly one of `gravity` (adds
  `0.5 * g * dt^2` to `y`) or `velocity: [vx, vy]` (adds `v * dt`), with
  `dt = t - range.start` in integer frames.
- Validation rejects unknown keys, duplicate ids (including expanded ids),
  `start >= end`, `end > frames`, bad hex colors, `fps` with zero numerator or
  denominator, negative dimensions, and NaN/infinite numbers.
- Compilation passes: `spec` (parse + validate) -> `expand` (`<id>_<i>` copies
  shifting `pos` and `range`) -> `eval` (per-frame normalized progress with
  `u = (t - start) / (end - 1 - start)`) -> `lower` (deterministic `f64::round`,
  clip to `[0, width) x [0, height)`, emit `Clear` + `BlitRect` ops only for
  non-empty clipped rectangles, then `FrameProgram::validate()`).
- Compiled frames are deterministic: identical YAML produces byte-identical
  `.rbc` output for every frame.

## Sequence container (`.rseq`, `rastr-ir::seq`)

A canonical single-file multi-frame container layered *above* the frozen `.rbc`
bitcode (Layer 0 opcodes unchanged). Current format version is **2** (v1
uncompressed files remain decodable). All integers little-endian:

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
                raw_len (u64)
                compressed_len (u64)
                stored bytes (compressed_len bytes)
...     ...   frame index table: frame_count * u32 chunk_index
...     8     audio_len (u64; 0 = silent)
...     ...   raw RIFF/WAVE bytes (audio_len bytes)
```

- **Deduplication:** identical `.rbc` payloads are stored once in deterministic
  first-seen order; the O(1) frame index table points into the pool so repeated
  frames cost zero extra bytes on disk.
- **Compression:** each unique chunk is compressed deterministically with Zstd
  using pure safe Rust (`zstd-rs`, fixed level 3 / standard frame, no
  dictionary, no checksum, no timestamps, single-threaded). `raw_len` is the
  decoded `.rbc` byte length and `compressed_len` is the stored length; if
  compression does not strictly shrink the chunk, the raw bytes are stored and
  `compressed_len == raw_len`.
- **Version 1 compatibility:** version 1 stored each chunk as `u64 byte_len` +
  raw canonical `.rbc` bytes; decoding maps these to
  `compressed_len == raw_len`.
- **Validation:** `encode_rseq` validates every frame via `decode_rbc` and
  requires consistent width/height/rational FPS; `decode_rseq` checks magic,
  version, header invariants, truncation at every point, per-chunk length
  invariants (`1 <= compressed_len <= raw_len`), Zstd frame consumption and
  decoded length, chunk payload `.rbc` validity, canvas consistency, chunk
  index range, audio magic, and trailing garbage.
- **Determinism:** identical inputs always produce byte-identical `.rseq`.
- `SequenceContainer::frame_rbc(frame_index)` returns decoded frame bytes in
  O(1); `chunk_raw_lens` / `chunk_compressed_lens` and
  `chunk_pool_raw_bytes()` / `chunk_pool_compressed_bytes()` expose pool stats.

CLI usage:
- `rastr compile <scene.yaml> --emit-rseq <out.rseq>` packs compiled frames
  plus the compiled `audio.wav` (when the scene has audio).
- `rastr pack --input-dir <dir> [--audio <audio.wav>] -o <out.rseq>` packs
  ordered `frame_*.rbc` files (byte-identical to `--emit-rseq` for the same
  inputs).
- `rastr inspect <file.rseq>` prints canvas, rational FPS, frame count, unique
  chunk count, dedup ratio, raw vs. compressed chunk-pool bytes, compression
  ratio, and audio byte size.
- `rastr render <file.rseq> --frame <N> -o <out.ppm|png> [--cache-dir <dir>]`
  extracts frame N in O(1) and renders it.
- `rastr stitch <file.rseq> -o <out.mp4>` renders frames through `FrameCache`
  into a temporary directory, muxes embedded audio when present, and encodes an
  MP4 with ffmpeg.

### Streaming `.rseq` writer (`RseqWriter`)

`rastr_ir::RseqWriter<W: Write + Seek>` emits the identical v2 byte stream as
`encode_rseq` without holding all `.rbc` payloads in memory:

- reserves the 34-byte header, streams each new unique chunk (raw or
  deterministic Zstd) immediately after it, and tracks first-seen pool order;
- deduplicates frames by SHA-256 digest (`SequenceWriteStats` reports frame,
  chunk, and deduplicated counts);
- validates every pushed frame as canonical `.rbc` with consistent canvas/FPS
  and validates embedded WAV magic on finish;
- appends the frame index table + `audio_len` + audio bytes, then seeks back to
  patch the final `frame_count`/`chunk_count` header fields.

`write_rseq_streaming` is a convenience wrapper for slice inputs. Unit tests
assert byte-for-byte parity with `encode_rseq` for duplicate/dedup scenes,
all-unique frames, incompressible/compressible chunks, and with/without audio.
