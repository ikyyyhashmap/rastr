# rastr Documentation

`rastr` is a declarative video compiler built around a strict split:

- **Smart compiler (`rastr-compiler`, `rastr-audio`, `rastr-cache`)** — parses
  and validates YAML, resolves animation/transforms/simulations/pre-comps,
  composites and applies effects, lowers everything to self-contained per-frame
  Layer 0 programs, renders deterministic audio, and encodes/caches frames.
- **Dumb, stateless, `unsafe`-free engine (`rastr-ir`, `rastr-backend`)** — owns
  the frozen `.rbc` / `.rir` formats and executes one self-contained 2D frame
  program with four pixel operations. It knows nothing about time, YAML,
  cameras, or previous frames.

The current implementation compiles YAML scenes into self-contained Layer 0
pixel frames (`Clear` / `FillSpan` / `BlitRect` / `BlitPixels`), optional WAV
audio, canonical `.rbc` / `.rseq` files, PPM/PNG renders, and MP4 output via
`ffmpeg`. `crates/rastr-compiler/src/scene3d.rs` implements a software 3D
pipeline (OBJ meshes, camera/lights/fog, Z-buffer shading) that renders to RGBA
and composites into the 2D Layer 0 pipeline.

## Documentation map

| Document | What it covers |
| --- | --- |
| [cli.md](cli.md) | Every `rastr` subcommand and flag, outputs, and error behavior. |
| [yaml-reference.md](yaml-reference.md) | Complete scene schema, animation, transforms, simulation, shapes, effects, pre-comps, and audio. |
| [architecture.md](architecture.md) | Frozen Layer 0 IR, `.rbc` / `.rir` / `.rseq` layouts, determinism, and crate boundaries. |
| [library-api.md](library-api.md) | Stable library entry points and Python/TypeScript CLI bindings. |
| [../specs/layer0-ir.md](../specs/layer0-ir.md) | Normative Layer 0 invariants and encodings. |
| [../specs/compiler.md](../specs/compiler.md) | Normative compiler pass and feature semantics. |
| [../specs/audio.md](../specs/audio.md) | Normative audio clock, synthesis, mixing, and WAV rules. |
| [../specs/architecture.md](../specs/architecture.md) | Original layer-boundary architecture specification. |
| [../examples/hello.yaml](../examples/hello.yaml) | Minimal working scene (box repeat + tweened dot). |
| [../examples/showcase.yaml](../examples/showcase.yaml) | Full feature demo (parenting, curves, particles, shapes, effects, audio). |
| [../examples/wave_a_pbr_showcase.yaml](../examples/wave_a_pbr_showcase.yaml) | Wave A animated glTF PBR + point/spot lights + mesh velocity blur + ACEScg/LUT/hue curves. |
| [../examples/wave_a_vector_showcase.yaml](../examples/wave_a_vector_showcase.yaml) | Wave A `DrawPath` morph/dash/stroke + LUT + HSL qualifier. |
| [../projects/ni_cr_siapa_jir_lupa/scene.yaml](../projects/ni_cr_siapa_jir_lupa/scene.yaml) | Converted real-world Keyflow project (3D NULL rigs, inverted masks, glow/blur/grading, text animators, gradients). |

> The files under `specs/examples/` are early scaffold placeholders for a
> future 3D schema. The scenes that compile today are in `examples/`.

## 5-minute quickstart

Build the CLI (Rust 1.85+, edition 2024). `ffmpeg` is only needed for `stitch`.

```sh
cargo build --release
RASTR=./target/release/rastr
```

### 1. Inspect the plan without writing frames

```sh
$RASTR compile examples/hello.yaml --plan
```

Expected output:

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

`--plan` is a pure projection of the lowered IR and exits without writing any
files.

### 2. Compile, render, and pack a single-file `.rseq`

```sh
$RASTR compile examples/hello.yaml \
  --out-dir out/hello \
  --render \
  --emit-rseq out/hello.rseq
```

What this creates:

- `out/hello/frame_000000.rbc` … `frame_000059.rbc` — canonical Layer 0 frames.
- `out/hello/frame_000000.ppm` … `frame_000059.ppm` — rendered through the
  content-addressed cache in `out/hello/cache` (override with `--cache-dir`).
- `out/hello.rseq` — a canonical v2 container with deduplicated, deterministically
  Zstd-compressed `.rbc` chunks, an O(1) frame index table, and embedded
  `audio.wav` if the scene has audio.
- stdout: `rendered 0 cache hits, 60 cache misses`.

### 3. Inspect the container

```sh
$RASTR inspect out/hello.rseq
```

Expected output:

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

### 4. Render one frame (with optional cache reporting)

```sh
$RASTR render out/hello.rseq --frame 0 -o out/hello_f0.ppm
```

Frames are extracted from the container's frame table in O(1) and rendered
byte-identically to rendering `out/hello/frame_000000.rbc` directly. Add
`--cache-dir out/cache` to print `cache: miss <12-hex-prefix>` on the first run
and `cache: hit <12-hex-prefix>` on the second.

### 5. Stitch to MP4

```sh
$RASTR stitch out/hello.rseq -o out/hello.mp4
```

`stitch` renders every container frame through `FrameCache` into a temporary
directory, writes the embedded `audio.wav` when present, and invokes `ffmpeg`
(`libx264` video, `yuv420p`, AAC audio for embedded WAV). Requires `ffmpeg` on
`PATH`.

### Showcase: one-command video with audio

```sh
$RASTR compile examples/showcase.yaml --plan
$RASTR compile examples/showcase.yaml \
  --out-dir out/showcase \
  --render \
  --emit-rseq out/showcase.rseq \
  --stitch out/showcase.mp4
```

`examples/showcase.yaml` is 256x256 at 30/1 for 90 frames, with a three-level
parent rig, keyframes/curves, rounded shapes with `multiply` / `screen` blends,
a seeded `particle_emitter`, global `box_blur` + `color_grade`, and a two-clip
sine + seeded-noise audio track. Expected plan summary:

```text
canvas 256x256
fps 30/1
frames 90
background #0b1020
expanded 6
  rig range [0, 90) fill #000000 path blit_pixels
  arm range [0, 90) fill #ffb347 path blit_pixels
  moon range [0, 90) fill #7fe7ff path blit_pixels
  glass_multiply range [0, 90) fill #3b6cff path blit_pixels
  glass_screen range [0, 90) fill #ff4f9a path blit_pixels
  sparks range [0, 90) fill #ffd166 path blit_rect sim particle_emitter
sims 1
post_effects 2
audio_clips 2
```

`out/showcase.mp4` contains 90 h264 frames plus AAC stereo audio, and
`rastr inspect out/showcase.rseq` reports 90 unique chunks, 576,044 audio bytes
(48 kHz stereo PCM16 WAV), and roughly 39x chunk-pool compression
(17,701,110 raw bytes to 454,665 stored bytes).

## Architecture at a glance

```text
                    +---------------------------+
                    |     Scene YAML (.yaml)    |
                    +-------------+-------------+
                                  |
                                  v
          +-----------------------+-----------------------+
          |             rastr-compiler                    |
          |  spec -> precomp -> expand -> sim -> eval     |
          |       -> lower / composite -> effects         |
          |                                               |
          |  rastr-audio (rational sample clock,          |
          |    synthesis/mix, PCM16 WAV encode)           |
          +-----------------------+-----------------------+
                                  |
                     canonical Layer 0 frames
                                  |
                    +-------------+-------------+
                    |                           |
                    v                           v
          +-------------------+       +---------------------+
          | .rbc per frame    |       | .rseq container     |
          | (.rir text equiv) |       | dedup chunk pool +  |
          +---------+---------+       | O(1) frame index +  |
                    |                 | embedded WAV        |
                    |                 +----------+----------+
                    +-------------+--------------+
                                  |
                                  v
          +-----------------------+-----------------------+
          |                rastr-cache                     |
          |  SHA-256(.rbc) -> PPM / PNG, atomic writes     |
          +-----------------------+-----------------------+
                                  |
                                  v
          +-----------------------+-----------------------+
          |               rastr-backend                    |
          |  stateless executor for Clear/FillSpan/        |
          |  BlitRect/BlitPixels -> packed RGB frames      |
          +-----------------------+-----------------------+
                                  |
                           PPM / PNG frames
                         (+ audio.wav when present)
                                  |
                                  v
          +-----------------------+-----------------------+
          |          ffmpeg (external, stitch only)        |
          |  libx264 + yuv420p, AAC audio when present     |
          +-----------------------+-----------------------+
                                  |
                                  v
                              MP4 video
```

- **Formats:** `.rbc` (canonical binary bitcode), `.rir` (lossless text),
  `.rseq` (multi-frame container). See [architecture.md](architecture.md).
- **Determinism:** integer frame indices + rational FPS, fixed-order pure
  arithmetic math, `SplitMix64` seeding, SHA-256 content addressing, canonical
  encoders, and workspace-wide `unsafe_code = "forbid"` with zero `unsafe`
  blocks today.
