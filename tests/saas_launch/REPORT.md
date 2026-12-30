# `rastr` SaaS-Grade Production Stress Test — `tests/saas_launch/`

**Status: PASS.** No crate source files were modified. All measurements below were taken on the final
`tests/saas_launch/rastr_launch.yaml` using the release binary:

```sh
cargo build --release -p rastr-cli
BIN=./target/release/rastr
SCENE=tests/saas_launch/rastr_launch.yaml
OUT=/tmp/rastr_saas_bench
```

Host: 12 logical cores, 15 GiB RAM, Linux; `rastr 0.1.0`, `ffmpeg`/`ffprobe` on `PATH`.
All output artifacts were written under `/tmp`; no generated media or temporary files are
committed in the repository.

### Reproduce the benchmark

```sh
cargo build --release -p rastr-cli
BIN=./target/release/rastr
SCENE=tests/saas_launch/rastr_launch.yaml
OUT=/tmp/rastr_saas_bench
rm -rf "$OUT" && mkdir -p "$OUT"

"$BIN" compile "$SCENE" --plan
time "$BIN" compile "$SCENE" --emit-rseq "$OUT/launch_1.rseq"
time "$BIN" compile "$SCENE" --emit-rseq "$OUT/launch_2.rseq"
cmp "$OUT/launch_1.rseq" "$OUT/launch_2.rseq" && sha256sum "$OUT"/launch_*.rseq
"$BIN" inspect "$OUT/launch_1.rseq"
for f in 0 150 299 449; do
  "$BIN" render "$OUT/launch_1.rseq" --frame "$f" -o "$OUT/frame_$f.ppm" --cache-dir "$OUT/cache"
done
"$BIN" render "$OUT/launch_1.rseq" --frame 150 -o "$OUT/frame_150.ppm" --cache-dir "$OUT/cache"  # hit
time "$BIN" stitch "$OUT/launch_1.rseq" -o "$OUT/rastr_launch.mp4"
ffprobe -v error -count_frames -show_entries format=duration,size,bit_rate \
  -show_entries stream=index,codec_name,codec_type,width,height,pix_fmt,r_frame_rate,nb_frames,nb_read_frames,sample_rate,channels,channel_layout,duration \
  -of json "$OUT/rastr_launch.mp4"
```

---

## Task 1 — Flagship 15-second launch film

`rastr_launch.yaml` is a 1280x720, `30/1` fps, 450-frame (15.000 s) three-act geometric motion
design film ("PRISM // RASTR") with 113 expanded elements, 2 reusable compositions, 2 particle
systems, 2 global `post_effects`, and 63 sample-locked stereo audio clips.

### Feature inventory verified in the final YAML

| Requirement | Implemented evidence |
| --- | --- |
| Canvas / timing | `1280x720`, `fps: 30/1`, `frames: 450`, `background: "#050912"` |
| Act I architectural panels | `arch_panel_l`, `arch_panel_r`, `arch_panel_c`, `arch_slab_top/bottom` (`rect` + `corner_radius`), plus 16 repeat-expanded fast-path grid lines (`grid_v_*`, `grid_h_*`) and 10 persistent HUD/timeline rects |
| Staggered `repeat:` bars | `bar_wave_back` x12 (`step_pos: [92, 0]`, `step_delay: 4`) and `bar_wave_front` x8 (`step_pos: [138, 0]`, `step_delay: 5`), rising via `pos`/`dim` CubicBezier tweens |
| All 7 `track.*` channels on hero | `hero_core` has `track.pos`, `track.dim`, `track.rotation`, `track.scale`, `track.opacity`, `track.anchor`, `track.skew` — all seven present in one element (proves the `spec.rs` track-channel fix in production) |
| CubicBezier + Spring settles | Hero/panel/lens lockup keyframes use `cubic_bezier` and `spring` curves throughout; no linear-only hero slide motion |
| Reusable compositions | `orbit_module` (3 inner elements) and `signal_tile` (3 inner elements) |
| 3+ instantiations with group positioning | `orbit_module` instantiated as `module_west`, `module_east`, `module_south` using instance top-level `pos` (no parent/anchor workaround); `signal_tile` instantiated as `tile_left`, `tile_right` |
| Different `time_offset` and rational `speed` | modules: `0 + 1/2`, `-150 + 2/1`, `-75 + 3/2`; tiles: `30 + 1/2`, `-20 + 1/1` |
| 4-level parent chain | `rig_root -> rig_arm -> rig_pod -> rig_gem` with compound rotation, counter-rotation, spring scale |
| 2 seeded `particle_emitter` systems | `sparks_burst` (seed `20260150`, spawn_rate 2.2, lifetime 42, spread 150, speed 380, gravity `[0, 560]`, restitution 0.62, 4-stop gradient) and `embers_rise` (seed `88776655`, spawn_rate 0.75, lifetime 120, spread 130, speed 110, gravity `[0, -30]`, restitution 0.35, 4-stop gradient) |
| All 5 non-normal blend modes | `lens_multiply` (multiply), `lens_screen` (screen), `lens_add` (add), `lens_overlay` (overlay), `lens_difference` (difference) |
| 2 masks | `mask_alpha_beam` on `mask_aperture` (`alpha`); `mask_luma_sweep` on `mask_iris` (`luma`) |
| Act III converging lockup | `emblem_ring`, `emblem_square_a/b`, `emblem_glow`, `emblem_delta`, `emblem_core`, `lockup_bar_top/bottom`, 3 orbiting lockup dots all converge to `(640, 360)`; lockup bars grow symmetrically from the center |
| Per-element/global post effects | Global: `box_blur radius 1` + `color_grade` (`0.015 / 1.06 / 1.12 / 1.0`). Per-element: `emblem_glow` has `box_blur radius 4` + `color_grade`; `accent_streak` has `motion_blur samples 10, shutter_angle 180` |
| Fade-to-dark outro | `outro_fade` full-canvas black rect over frames `[425, 450)` with opacity 0.0 → 1.0; frame 449 is pure `#000000` |
| Audio arrangement | 12 chord pad sines, 30 arpeggio note clips on the 15-frame (120 BPM) beat with left↔right pan sweeps, 15 low pulse clips, 4 seeded noise risers/impacts timed to frames 150 and 300, plus 2 low impact sines; every clip has explicit non-zero `fade_in_frames` and `fade_out_frames`, all 63 clips fade both ends |

Audio verification (decoded from `.rseq` PCM16): 720,000 stereo samples / 48 kHz = **15.000000 s**;
peak **0.5802** (−4.73 dBFS), RMS **0.1217**, **0 clipped samples**, first and last samples exactly
`[0.0, 0.0]`.

---

## Task 2 — Performance, Determinism & Container Benchmark

### 2.1 `--plan` verification (exact output summary)

```text
canvas 1280x720
fps 30/1
frames 450
background #050912
expanded 113
...
sims 2
post_effects 2
audio_clips 63
```

Act-level expansion and lowering-path split (from the 113 expanded elements):

| Segment | Expanded | `path blit_rect` | `path blit_pixels` |
| --- | ---: | ---: | ---: |
| Persistent HUD + timeline `[0,450)` | 10 | 10 | 0 |
| Act I `[0,150)` | 46 | 38 | 8 |
| Act II `[150,300)` | 38 | 8 | 30 |
| Act III `[300,450)` | 19 | 4 | 15 |
| **Total** | **113** | **60** | **53** |

`sims 2` = `sparks_burst` + `embers_rise`, both reported as
`path blit_rect sim particle_emitter`.
`post_effects 2` = global `box_blur` + `color_grade`.
`audio_clips 63`.

### 2.2 Compile + Zstd `.rseq` v2 (run 1 and run 2)

| Metric | Run 1 | Run 2 |
| --- | ---: | ---: |
| Wall clock | **34.2202 s** | **34.9602 s** |
| User CPU | 31.5246 s | 32.2862 s |
| Sys CPU | 2.5863 s | 2.5757 s |
| Peak RSS (maxrss) | **2,492,216 KiB (2.38 GiB)** | **2,492,528 KiB (2.38 GiB)** |
| Output | `launch_1.rseq` (18,813,228 bytes) | `launch_2.rseq` (18,813,228 bytes) |

Per-frame wall throughput: **34.2202 s / 450 = 0.07604 s/frame (76.0 ms/frame)**; user CPU
**70.0 ms/frame**. The compiler performs all 450 frames sequentially on one thread.

Determinism check:

```text
a1b282e12bcaa43d73124853cddbff8f69bf35e30d73c4dc17c9a84575abd675  /tmp/rastr_saas_bench/launch_1.rseq
a1b282e12bcaa43d73124853cddbff8f69bf35e30d73c4dc17c9a84575abd675  /tmp/rastr_saas_bench/launch_2.rseq
cmp: byte-identical
```

### 2.3 `rastr inspect /tmp/rastr_saas_bench/launch_1.rseq`

```text
width 1280
height 720
rate 30/1
frames 450
unique_chunks 450
dedup_ratio 1.0000
chunk_pool_raw 1244191950
chunk_pool_compressed 15924142
compression_ratio 78.1324
audio_bytes 2880044
bytes 18813228
```

- **Chunk pool raw:** 1,244,191,950 bytes (~1.159 GiB) = 450 unique full-canvas 1280x720 `.rbc`
  chunks (`Clear` + `BlitPixels` from the global `post_effects`).
- **Chunk pool compressed:** 15,924,142 bytes (~15.19 MiB) via per-chunk deterministic Zstd v2.
- **Compression ratio:** 78.1324x; **dedup ratio:** 1.0000 (all 450 frames are unique because every
  frame has continuous motion, so no chunk is reused).
- **Embedded audio:** 2,880,044 bytes (uncompressed 48 kHz stereo PCM16 WAV).
- **Final `.rseq` size:** **18,813,228 bytes (17.94 MiB)**.

### 2.4 Random-access + content-addressed cache proof

Rendered frames `0`, `150`, `299`, `449` from `launch_1.rseq` with `--cache-dir .../cache`:

```text
frame 0:   cache: miss 18c4f2ac4b61  -> fd741e44105c7c0dd1be7f4d1b195e03ba56ff76764d396fe4f42b85a30b628b
frame 150: cache: miss d1a1a20c55d9  -> 546a48221ebc903ac50da2c88ec83ff7faba234ab8b21864af968f6773ab94f1
frame 299: cache: miss 3891300380d0  -> db57cb83e3ae797eb4936f8c3bbedcb37deee522d661a6ae7da5062dd95bb0f8
frame 449: cache: miss e8b73370cdef  -> 847b7f79e03d5c6627ebab623434be40bbabe552c8a3566755c717d621598486
```

Re-run frame 150:

```text
cache: hit d1a1a20c55d9
546a48221ebc903ac50da2c88ec83ff7faba234ab8b21864af968f6773ab94f1  frame_150.ppm
546a48221ebc903ac50da2c88ec83ff7faba234ab8b21864af968f6773ab94f1  frame_150_first.ppm
byte-identical
```

Cache footprint for 4 rendered frames: 4 files, ~11 MiB (each uncached output is a 2,764,817-byte
raw P6 PPM).

### 2.5 Full stitch + `ffprobe -count_frames`

Command: `rastr stitch /tmp/rastr_saas_bench/launch_1.rseq -o /tmp/rastr_saas_bench/rastr_launch.mp4`

| Metric | Value |
| --- | ---: |
| Wall clock | **5.0224 s** |
| User CPU | 11.8254 s (ffmpeg/libx264 uses multiple threads) |
| Sys CPU | 1.8580 s |
| Peak RSS | 1,703,152 KiB (1.62 GiB) |
| Peak temp disk (`/tmp/rastr-stitch-*`) | **2,491,214,444 bytes (2.32 GiB), 901 files** |
| Output MP4 | **1,021,920 bytes (0.975 MiB)** |

Peak temp disk breakdown: 450 PPM frames + 450 cached PPM copies (the `FrameCache` inside the
stitch temp dir) + `audio.wav`. The temp directory was removed on exit.

`ffprobe -v error -count_frames ...` verbatim (JSON):

```json
{
    "streams": [
        {
            "index": 0,
            "codec_name": "h264",
            "codec_type": "video",
            "width": 1280,
            "height": 720,
            "pix_fmt": "yuv420p",
            "r_frame_rate": "30/1",
            "avg_frame_rate": "30/1",
            "duration": "15.000000",
            "bit_rate": "407288",
            "nb_frames": "450",
            "nb_read_frames": "450"
        },
        {
            "index": 1,
            "codec_name": "aac",
            "codec_type": "audio",
            "sample_rate": "48000",
            "channels": 2,
            "channel_layout": "stereo",
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "duration": "15.000000",
            "bit_rate": "128018",
            "nb_frames": "705",
            "nb_read_frames": "704"
        }
    ],
    "format": {
        "duration": "15.000000",
        "size": "1021920",
        "bit_rate": "545024"
    }
}
```

Video proof: **h264, 1280x720, yuv420p, 30/1 fps, exactly 450 counted frames, 15.000000 s**.
Audio proof: **aac, 48000 Hz, stereo, 15.000000 s**. **AAC framing delta: 0.000 ms reported** in
stream/container duration; ffprobe reports 705 AAC packets (`nb_frames`) / 704 read frames
(`nb_read_frames`, 1024 samples each = 720,896 decoded samples vs 720,000 program samples), with
MP4 edit-list/priming trimming keeping the reported duration exactly 15.000000 s.

---

## Task 3 — Adversarial & Failure-Mode Tests

All fixtures are checked into `tests/saas_launch/adversarial/` (small YAML files). Corrupted `.rseq`
files were generated in `/tmp` from `launch_1.rseq` (not committed): a half-length truncation and a
single-byte XOR `0xFF` flip inside the stored Zstd payload of chunk 100 (raw_len 2,764,871,
comp_len 19,613, stored offset 1,792,973, flipped at byte offset 1,802,779: `0x7e` → `0x81`).

| # | Test | Exit code | Result | Exact stderr |
| --- | --- | ---: | --- | --- |
| 1a | Truncated `.rseq` (`inspect`) | 1 | **PASS** (clean failure, no panic) | ``rastr: error: failed to decode `/tmp/rastr_saas_bench/adversarial/truncated.rseq`: unexpected end of .rseq input while reading chunk payload at byte offset 9364134`` |
| 1b | Truncated `.rseq` (`render --frame 200`) | 1 | **PASS** | ``rastr: error: failed to decode `/tmp/rastr_saas_bench/adversarial/truncated.rseq`: unexpected end of .rseq input while reading chunk payload at byte offset 9364134`` |
| 1c | Flipped Zstd chunk byte (`inspect`) | 1 | **PASS** | ``rastr: error: failed to decode `/tmp/rastr_saas_bench/adversarial/flipped_chunk.rseq`: sequence chunk 100: decompression failed: corrupt data: sequence uses more literals than decoded`` |
| 1d | Flipped Zstd chunk byte (`render --frame 200`) | 1 | **PASS** | ``rastr: error: failed to decode `/tmp/rastr_saas_bench/adversarial/flipped_chunk.rseq`: sequence chunk 100: decompression failed: corrupt data: sequence uses more literals than decoded`` |
| 2 | Duplicate `rotation` + `track.rotation` (`compile --plan duplicate_channel.yaml`) | 1 | **PASS** | ``rastr: error: failed to compile `tests/saas_launch/adversarial/duplicate_channel.yaml`: element `dup`: `rotation` is specified more than once (`rotation` and `track.rotation`)`` |
| 3a | Composition cycle `a -> b -> a` | 1 | **PASS** | ``rastr: error: failed to compile `tests/saas_launch/adversarial/comp_cycle.yaml`: composition cycle detected: a -> b -> a`` |
| 3b | Parent cycle `p1 -> p2 -> p1` | 1 | **PASS** | ``rastr: error: failed to compile `tests/saas_launch/adversarial/parent_cycle.yaml`: parent cycle detected: p1 -> p2 -> p1`` |
| 4a | Bad rational FPS `"30/0"` | 1 | **PASS** | ``rastr: error: failed to compile `tests/saas_launch/adversarial/bad_fps.yaml`: canvas.fps `30/0`: denominator must be non-zero`` |
| 4b | Out-of-range frame index (`render launch_1.rseq --frame 450`) | 1 | **PASS** | ``rastr: error: failed to read frame 450 from `/tmp/rastr_saas_bench/launch_1.rseq`: frame index 450 out of range for sequence with 450 frames`` |

No panics, no silent corruption, no partial outputs; all errors are explicit, contextual, and exit 1.

---

## Task 4 — Brutally Candid Bottleneck & Ergonomics Report

### Performance

1. **Single-threaded compile is the primary latency bottleneck.** 450 frames at 1280x720 took
   **34.22 s wall / 31.52 s user CPU** = **76.0 ms per frame wall, 70.0 ms/frame CPU**. That is
   ~2.28x realtime for a 15 s film. There is zero frame-level parallelism in `compile_scene_to_rbc`
   and Zstd chunk compression is also sequential; on this 12-core host CPU is underutilized.
2. **Peak compile memory is 2.49 GiB for a 18.8 MiB container.** The pipeline materializes all 450
   full-canvas `.rbc` byte vectors (`450 × 2,764,871 ≈ 1.244 GB`) and then a second encoded copy
   while building the container. This is inherent to `compile_scene_to_rbc` returning
   `Vec<Vec<u8>>`; streaming frame-by-frame into `.rseq` would cut peak RSS roughly in half.
3. **Global `post_effects` force every frame to a full-canvas `BlitPixels`.** That makes the raw
   chunk pool 1.244 GB and makes `chunk_pool_raw`/compile cost much higher than an ops-only stream.
   It still compressed 78.13x (pure-Rust Zstd level 3) because the content is dark flat-color
   geometry; photographic/noisy content would blow up `.rseq` size substantially. Note the
   ergonomic trap: `--plan` reports **60 `blit_rect` / 53 `blit_pixels`** by per-element eligibility,
   but with global `post_effects` the actual emitted frames are `Clear` + one full-canvas
   `BlitPixels`. The plan path is therefore an element classification, not a literal opcode count
   for the final frame program. Without global post effects the split matches emitted ops directly.
4. **Software compositor cost is concentrated in masked/rotated/rounded layers.** 53 of 113 elements
   are composited with 2x2 supersampled f64 inverse rasterization; masks, blur, and skewed/rounded
   shapes are the hot path. Global `box_blur radius 1` + `color_grade` over 921,600 f64 pixels every
   frame is a large fixed tax; at 1080p this would grow ~2.25x and become painful without threading.
5. **Stitch is fast in wall time (5.02 s, 11.2 ms/frame) but dramatically disk-amplified.**
   150 ms of output per frame is trivial, yet stitching writes **2.49 GB of temporary PPMs**
   (450 frames + 450 duplicate cache copies + audio) for a **1.02 MB MP4** — ~2,438x temporary disk
   amplification. The single temp `FrameCache` duplicates every frame it renders as a `.ppm` file.

### Container / Output

6. **Audio is stored uncompressed in `.rseq`.** 2,880,044 bytes of PCM16 WAV is **15.3%** of the
   final 18,813,228-byte container (2.88 MB vs 15.92 MB of compressed chunks). It is the largest
   non-chunk payload: a 15 s stereo 48 kHz trailer is locked to ~2.88 MB, and `.rseq` embeds WAV
   bytes verbatim (deliberate for fidelity, but costly for long films).
7. **MP4 encoding quality is not controllable from the CLI.** `rastr stitch` hardcodes
   `ffmpeg -c:v libx264 -pix_fmt yuv420p` with no CRF/bitrate/preset flags, yielding **407 kbps
   video / 1,021,920-byte MP4** with default CRF 23. It looks fine for flat geometric motion but
   there is no way to request a higher-bitrate master for a public launch without re-encoding
   externally.
8. **Dedup ratio is 1.0000.** Every frame is unique because the timeline progress bar and global
   post grade change every frame, so chunk deduplication buys nothing here; it is only useful for
   holds/static frames. `unique_chunks` equals `frames`.
9. **`--plan` is opaque about per-act splits and element types other than fill/path/sim.** The
   report had to parse ranges manually to state Act I/II/III expanded counts; `--plan` has no
   per-act or post-effect summary detail (only counts). Helpful for humans, awkward for automated
   benchmark assertions.

### Visual / Authoring Ergonomics

10. **No text or stroke/outline primitives.** A public "product launch video" cannot render the
    product name or tagline as text; the title lockup is purely an abstract geometric emblem plus
    kinetic bars/dots. Similarly there is no stroke/ring shape (only filled circles/ellipses/
    polygons/rects), so outlines must be faked with layered filled shapes or `difference` blends.
11. **No gradient fills or per-element multi-color gradients** (only `fill_over_life` on particle
    emitters). Rich lighting/lens depth relies on translucent overlapping flat-color layers and
    `blend` modes, which forces most hero elements onto the slower `BlitPixels` path.
12. **All 7 `track.*` channels work together on one element** (`hero_core`), confirming the
    `spec.rs` fix; however the authoring syntax is unforgiving: any duplicated channel (for example
    a top-level `opacity` plus `track.opacity`) fails validation, and my first draft hit that
    repeatedly (caught loudly by the compiler, which is good, but there is no shorthand to say
    "only override a track at keyframes"). Also, track keyframe frame numbers are absolute local
    timeline frames, which is easy to confuse with shifted `range`/`repeat` timelines.
13. **Audio has no continuous pan/keyframe envelope.** `pan` is a constant per clip, so the stereo
    left↔right sweeps had to be built as 30 separate short arpeggio clips with stepped pans, and
    rhythmic patterns are hand-expanded into individual clips via scripting. There is no tempo/beat
    or note-pattern feature, and every clip must carry explicit fades. The result is sample-accurate
    and click-free, but the YAML is verbose (63 clips).
14. **Particle emitters are heavily restricted on the fast path.** They require plain rect
    (`corner_radius == 0`), normal blend, opacity 1, no parent/mask/effects/rotation/scale; any
    deviation returns `UnsupportedFeature: composited particle emitter`. That forced both particle
    systems into raw fast-path blits, so they cannot receive a soft glow, screen blend, or fade-out
    without a compiler error; their abrupt disappearance at frame 300 is an act cut.
15. **Visual verification is not first-class.** There is no thumbnail/contact-sheet/preview command;
    checking that a 15 s, 450-frame scene is not blank required rendering individual PNGs and
    computing pixel statistics (all 450 chunks are unique and non-empty, but this is manual).
16. **Compile determinism is rock solid.** Two independent runs produced identical SHA-256
    (`a1b282e1...d675`) and `cmp` clean; audio peak 0.5802 with 0 clipped samples; ffprobe confirms
    exact 450 frames and 15.000000 s audio/video.
