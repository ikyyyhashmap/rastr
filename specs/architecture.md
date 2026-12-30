# rastr Architecture

> Status: v0.1 YAML compiler implemented. `rastr-compiler` parses/normalizes YAML
> into Layer 0 `FrameProgram`s; `rastr-ir`, `rastr-backend`, `rastr-cache`, and
> `rastr-cli` implement the frozen v0.1 pipeline. See `layer0-ir.md` for the
> frozen Layer 0 semantics.

## Pipeline

```text
YAML scene
  -> rastr-compiler spec: strict parse + validate -> NormalizedScene
  -> rastr-compiler precomp: flatten use_comp instances (group parent pos, rational time remap, overrides)
  -> rastr-compiler expand: procedural `repeat` -> ExpandedElement list
  -> rastr-compiler sim: deterministic gravity/particle bake across 0..frames
  -> rastr-compiler eval: transforms, keyframes/curves, parent hierarchy resolution
  -> rastr-compiler lower/composite: fast-path BlitRect or software compositor BlitPixels
  -> rastr-compiler plan_summary: deterministic plain-text plan (paths, sims, post effects)
  -> rastr-ir: canonical .rbc / .rir encodings; .rseq v2 sequence container
     (deduplicated Zstd-compressed chunk pool + O(1) frame index + optional WAV)
  -> rastr-backend: stateless CPU 2D pixel/span executor, one frame at a time
  -> rastr-cache: SHA-256 content address -> PPM/PNG frame
  -> rastr-audio: exact rational sample clock -> deterministic f32 PCM mix -> PCM16 WAV
  -> rastr-cli compile/render/stitch (ffmpeg + optional audio.wav -> AAC) -> MP4
```

## Layer boundaries

| Layer / crate | Owns | Must never |
| --- | --- | --- |
| Frontend (`rastr-compiler`) | YAML parsing, validation, recursive decomposition, lowering, `--plan` | Render, touch native code, depend on prior frames |
| Layer 0 IR (`rastr-ir`) | Integer frame clock, rational frame rate, self-contained frame snapshots, schema | Use floating-point seconds, carry mutable state, hide cross-frame dependencies |
| Backend (`rastr-backend`) | Stateless CPU executor for Layer 0 ops; future FFI to the embedded renderer | Leak native handles, make rendering decisions not present in the snapshot |
| Cache (`rastr-cache`) | Content-addressed frame lookup/store, image encoding (PPM/PNG) | Key frames on anything but the canonical `.rbc` content hash |
| Audio (`rastr-audio`) | Exact rational frame clock -> sample boundaries, deterministic synthesis/mixing, PCM16 WAV encode/decode | Use floating-point cumulative time, OS entropy, or silent format fallbacks |
| CLI (`rastr-cli`) | Argument parsing and wiring (`disasm`, `asm`, `inspect`, `render`, `stitch`, `compile`; reserved `validate`, `plan`, `build`) | Re-implement compiler or renderer logic |

## Determinism contract

1. A frame is fully identified by its self-contained Layer 0 snapshot and the
   content hash of that snapshot. Rendering frame N never reads state from frame
   N-1.
2. Time is represented only as integer frame indices plus a rational frame rate
   (`fps = num / den`). No floating-point seconds are stored at Layer 0.
3. `--plan` is a pure projection of the lowered IR. If the plan and the IR
   disagree, the build is wrong.
4. The cache maps `SHA-256(canonical .rbc bytes) -> encoded frame image (PPM or PNG)`.
   A cache miss renders exactly one frame, encodes it, and writes it atomically
   (temp file in the same directory, then rename). A cached entry whose format
   does not match the requested format is an explicit error, never re-decoded or
   guessed.
5. Unknown keys, out-of-range frames, invalid types, and missing assets are hard
   errors with actionable locations.

## Embedded renderer boundary

`vendor/` holds third-party renderer cores (for example, standalone Cycles) as
vendored sources or git submodules. No `unsafe` code exists today:
`unsafe_code = "forbid"` is set workspace-wide, and the v0.1 executor is pure
safe Rust. Any future FFI must remain confined to `rastr-backend`.

## Golden-frame and determinism testing

- `tests/golden_frames.rs` remains reserved for byte-exact golden fixtures once
  a non-trivial renderer exists; it is currently ignored and fails loudly if
  un-ignored without fixtures.
- `crates/rastr-cache/tests/sixty_frame_pipeline.rs` is the v0.1 end-to-end
  proof: 60 self-contained frames (128x128, 30/1, moving rectangle) must all
  miss on pass 1, all hit on pass 2, and produce byte-identical PPM output that
  matches direct backend execution, with exactly 60 cache entries and no temp
  files left behind.
