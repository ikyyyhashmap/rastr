# `rastr` real-world sample: launch intro

`launch_intro.yaml` is a 5-second (`150` frames at `30/1` fps, `512x288`)
geometric title-card scene that exercises the documented feature set:

- dark layered background bands + moving horizon line on the `BlitRect` fast path
- rounded depth panels, overlapping `multiply`/`screen` glass shapes, and a
  `luma`-masked moving light sweep
- 3-level parent -> child -> grandchild rig (`core_rig` -> `arm` -> `gem`) with
  `CubicBezier` and `Spring` keyframes
- reusable `beacon` composition instantiated twice (`beacon_l` / `beacon_r`)
  with group `pos` animation (implicit group parent translation), distinct
  `time_offset`, `speed`, and `param_overrides`
- `track.rotation`, `track.scale`, and `track.opacity` keyframe channels
- deterministic seeded `particle_emitter` sparks and confetti with gravity,
  bouncing, and `fill_over_life` color stops
- global `post_effects`: `box_blur` radius 1 + `color_grade`
- sample-locked audio: sine pad chord, arpeggio notes, beat chord, fades, pan,
  and a seeded noise riser/whoosh timed around the visual beat at frame 75

## Reproduce `launch_intro.mp4` from scratch

Requires `cargo`/`rustc` and `ffmpeg` + `ffprobe` on `PATH`.

```sh
# From the repository root
cargo build --release -p rastr-cli
BIN=./target/release/rastr
SCENE=tests/real_world/launch_intro.yaml
OUT=/tmp/rastr_real_world_out
rm -rf "$OUT" && mkdir -p "$OUT"

# 1. Deterministic plan summary
"$BIN" compile "$SCENE" --plan

# 2. Emit single-file .rseq container
"$BIN" compile "$SCENE" --emit-rseq "$OUT/launch_intro.rseq"

# 3. Repeat and verify byte-for-byte determinism
"$BIN" compile "$SCENE" --emit-rseq "$OUT/launch_intro_run2.rseq"
cmp "$OUT/launch_intro.rseq" "$OUT/launch_intro_run2.rseq"
sha256sum "$OUT/launch_intro.rseq" "$OUT/launch_intro_run2.rseq"

# 4. Inspect the container
"$BIN" inspect "$OUT/launch_intro.rseq"

# 5. Render individual frames through the frame cache (second frame 75 = hit)
"$BIN" render "$OUT/launch_intro.rseq" --frame 0 -o "$OUT/f0.ppm" --cache-dir "$OUT/cache"
"$BIN" render "$OUT/launch_intro.rseq" --frame 75 -o "$OUT/f75.ppm" --cache-dir "$OUT/cache"
"$BIN" render "$OUT/launch_intro.rseq" --frame 75 -o "$OUT/f75.ppm" --cache-dir "$OUT/cache"

# 6. Stitch frames + embedded audio into MP4 (H.264 + AAC)
"$BIN" stitch "$OUT/launch_intro.rseq" -o "$OUT/launch_intro.mp4"

# 7. Verify with ffprobe
ffprobe -v error \
  -show_entries stream=index,codec_name,codec_type,width,height,r_frame_rate,nb_frames,sample_rate,channels,channel_layout,duration \
  -of default=noprint_wrappers=0 "$OUT/launch_intro.mp4"
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=nb_read_frames -of default=nokey=1:noprint_wrappers=1 \
  "$OUT/launch_intro.mp4"
```

Expected container/frame facts:

| Check | Expected |
| --- | --- |
| `inspect` dimensions / rate | `width 512`, `height 288`, `rate 30/1` |
| `inspect` frames | `frames 150` |
| `inspect` chunks | `unique_chunks 150`, `dedup_ratio 1.0000` |
| `inspect` audio | `audio_bytes 960044` (44-byte WAV header + 240,000 stereo PCM16 samples) |
| `inspect` chunk pool | `chunk_pool_raw 66365850`, `chunk_pool_compressed 4137948`, `compression_ratio 16.0383` |
| `inspect` file size | `bytes 5101034` for this scene (v2 Zstd-compressed chunks; ~13x smaller than the old ~67 MB v1 container) |
| determinism | `cmp` exits 0; both files SHA-256 `eb89d8271c5950139d5bcf20c585ed5408184275bf93d084d7d82f346642ccd3` |
| render cache | frame 75 first run `cache: miss`, second run `cache: hit` |
| MP4 video | `h264`, `512x288`, `30/1` fps, `150` frames, `5.000000s` |
| MP4 audio | `aac`, `48000` Hz, stereo, `5.000000s` |

## Automated checks

Fast default tests (parse/validate, plan summary, exact WAV size):

```sh
cargo test --test real_world_smoke
```

Heavy deterministic full-scene compile (150 frames twice + audio + `.rseq`):

```sh
cargo test --release --test real_world_smoke -- --ignored
```

The heavy test is `#[ignore]`d by default because it compiles the full 150-frame
512x288 scene twice (about 5 seconds even in release); the default smoke tests
finish in well under a second.
