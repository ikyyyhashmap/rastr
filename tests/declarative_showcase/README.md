# Declarative showcase v2

`demo.yaml` is a 6-second (`180` frames, `640x360`, `30/1`) scene exercising the
new declarative features:

- crisp built-in-font `text` title with keyframed `typewriter` reveal
- embedded `svg_path` icon with fill + stroke and `oscillate` motion
- loaded `assets/logo.png` (`image`, `fit: contain`)
- rotating `assets/cube.obj` (`model3d`, `BlinnPhong`) with animated `camera3d`
  and ambient/directional/point `lights`
- 12-copy `radial` repeat ring with seeded `auto_shake`
- `badge` dropping in on a `bounce` curve with `pulse` scale
- four sine/noise `audio` clips with per-clip `high_pass`, then master `fx`
  (`low_pass` + `soft_limiter`)

## Reproduce

```sh
cargo build --release -p rastr-cli
BIN=./target/release/rastr
OUT=/tmp/rastr_showcase_v2
rm -rf "$OUT" && mkdir -p "$OUT"

$BIN compile tests/declarative_showcase/demo.yaml --plan
$BIN compile tests/declarative_showcase/demo.yaml --emit-rseq "$OUT/demo.rseq"
$BIN compile tests/declarative_showcase/demo.yaml --emit-rseq "$OUT/demo_run2.rseq"
cmp "$OUT/demo.rseq" "$OUT/demo_run2.rseq"
$BIN inspect "$OUT/demo.rseq"
$BIN stitch "$OUT/demo.rseq" -o "$OUT/demo.mp4"
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration \
  -of default=nw=1 "$OUT/demo.mp4"
ffprobe -v error -select_streams a:0 \
  -show_entries stream=codec_name,sample_rate,channels,duration \
  -of default=nw=1 "$OUT/demo.mp4"
```

Verified facts:

| Check | Result |
| --- | --- |
| Determinism | byte-identical `.rseq` across runs; SHA-256 `03ac645255d8a59fb30f6413e9b1a95205e3cabd98ec9ca3e8adb82c42dd6781` |
| `.rseq` inspect | `width 640`, `height 360`, `rate 30/1`, `frames 180`, `unique_chunks 180`, `chunk_pool_raw 161542272`, `chunk_pool_compressed 1793769`, `compression_ratio 90.0575`, `audio_bytes 1152044`, `bytes 2949455` |
| MP4 video | `h264`, `640x360`, `30/1`, `180` frames, `6.000000s` |
| MP4 audio | `aac`, `48000 Hz`, stereo, `6.000000s` |

Fast smoke test (`cargo test --test declarative_showcase_smoke`) validates
strict parsing, plan summary, deterministic master-filtered audio, and asset
presence without rendering all 180 frames.
