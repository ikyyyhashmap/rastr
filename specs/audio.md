# rastr Audio Specification (v0.1)

`rastr-audio` is a deterministic, sample-accurate audio track compiler locked to
rastr's rational integer frame clock. The audio executor is dumb; all
synthesis, envelopes, gain, pan, mixing, and clamping happen in the compiler.

## Drift-free sample clock

- `AudioFormat { sample_rate: u32 (default 48_000), channels: u16 (default 2) }`.
- Boundary formula with `u128` intermediates and truncating integer division:
  - `start = (frame_index * fps_den * sample_rate) / fps_num`
  - `end   = ((frame_index + 1) * fps_den * sample_rate) / fps_num`
- `total_samples(frame_count, fps_num, fps_den, sample_rate)` uses the same
  boundary at `frame_count`; adjacent frame boundaries are identical so summed
  per-frame lengths equal `total_samples` exactly (zero cumulative drift, e.g.
  `30000/1001 @ 48000` over 10,000 frames = 16,016,000 samples).

## Declarative clips (`AudioClip` / YAML `AudioClipSpec`)

```yaml
audio:
  - range: [0, 90]              # half-open video frame range
    source:
      type: sine                # sine | noise | wav_file
      freq_hz: 220
    gain: 0.08                  # >= 0, default 1.0
    pan: 0.0                    # -1..1, default 0.0
    fade_in_frames: 8
    fade_out_frames: 18
  - range: [6, 84]
    source:
      type: noise
      seed: 20261227
    gain: 0.04
    pan: -0.25
    fade_in_frames: 12
    fade_out_frames: 20
```

- `sine`: deterministic phase from the absolute integer sample index
  `s / sample_rate` using pure-arithmetic Taylor sin/cos (no platform libm, no
  cumulative phase drift).
- `noise`: `SplitMix64` seeded strictly from YAML `seed` (zero OS entropy).
- `wav_file`: minimal RIFF/WAVE parser accepting PCM16 (tag 1) and IEEE F32
  (tag 3) only; other formats, malformed chunks, non-finite F32 samples, and
  format mismatches against the output `AudioFormat` are explicit errors.
- Fades are linear and sample-accurate on exact clock boundaries: first sample
  of a fade-in is exactly `0.0`, last sample of a fade-out is exactly `0.0`.
- Mono sources use constant-power stereo pan; stereo WAV sources use linear
  balance.
- `mix_tracks` sums active clips in declaration order into a flat interleaved
  buffer, clamps every sample to `[-1.0, 1.0]`, and rejects any non-finite
  mixed sample.

## WAV writer

`encode_wav_pcm16(samples, format)` validates `samples.len() % channels == 0`,
clamps to `[-1.0, 1.0]`, maps symmetrically via `round(sample * 32767)` to
little-endian `i16`, and writes the canonical 44-byte RIFF/WAVE header plus
PCM16 data (`44 + samples.len() * 2` bytes).

## CLI integration

- `SceneSpec.audio: Vec<AudioClipSpec>` is optional and backward compatible.
- `rastr compile <scene.yaml> --out-dir <dir> --render` writes
  `<out-dir>/audio.wav` when `scene.audio` is non-empty.
- `--stitch <output.mp4>` detects `<out-dir>/audio.wav` and invokes ffmpeg with
  `-i <out-dir>/audio.wav -c:a aac -shortest`, producing an MP4 with both video
  and sample-locked AAC audio.


## Audio effects (`rastr-audio::fx`)

Per-clip `fx:` chains (alias `effects:`) and the scene master `fx:` chain
(aliases `audio_fx`, `master_fx`) apply deterministic effects in declaration
order. All effects are validated strictly (unknown keys, out-of-range values,
and invalid frequencies fail loudly at parse/validation time):

- `LowPass { cutoff_hz, q }` / `HighPass { cutoff_hz, q }`: pure-Rust RBJ biquad
  filters using deterministic sin/cos, validated against Nyquist.
- `SoftLimiter { threshold, ceiling }`: smooth rational soft-knee limiter;
  signals within `threshold` pass unchanged, output is bounded by `ceiling`.
- `Echo { delay_frames, feedback, mix }`: delay converted to samples with the
  exact rational clock; impulse peaks appear at exact multiples of the delay
  with amplitude `mix * feedback^(k-1)`.
- `Eq { kind, freq_hz, gain_db, q }`: single RBJ biquad band wired to
  `dsp::apply_biquad_eq` (`kind`: `peaking` default, `low_shelf`, `high_shelf`;
  `gain_db` in `[-24, 24]`; `q > 0`; `freq_hz` within `(0, Nyquist)`).
- `Compressor { threshold_db, ratio, attack_ms, release_ms, knee_db, makeup_db }`:
  wired to `dsp::apply_compressor` (`threshold_db` in `[-120, 24]`, `ratio >= 1`,
  attack/release `> 0` ms, `knee_db >= 0`, `makeup_db` in `[-24, 24]`).
- `Limiter { threshold_db, release_ms }` (aliases `brickwall_limiter`,
  `brickwall`): wired to `dsp::apply_brickwall_limiter` (`threshold_db` in
  `[-120, 24]`, `release_ms > 0`).
- `Reverb { room_size, damping, wet_mix }` (alias `schroeder_reverb`): wired to
  `dsp::apply_schroeder_reverb` (all parameters in `[0, 1]`).

New-effect defaults when omitted: `eq` kind=peaking, gain_db=0, q=0.70710678;
`compressor` attack_ms=10, release_ms=100, knee_db=6, makeup_db=0; `limiter`
release_ms=50; `reverb` room_size=0.5, damping=0.5, wet_mix=0.25.

## Deterministic DSP processors (`rastr-audio::dsp`)

Pure safe-Rust, stateless-across-calls processors operating on interleaved `f32` PCM with
per-call fresh `f64` filter state and fixed-order channel/frame loops:

- `BiquadEq { kind: LowShelf | HighShelf | Peaking, freq_hz, gain_db, q }` via
  `apply_biquad_eq`: RBJ Audio EQ Cookbook biquad coefficients (deterministic
  `sin`/`cos`/`exp`), validated against Nyquist and `gain_db` in `[-24, 24]`.
- `Compressor { threshold_db, ratio, attack_ms, release_ms, knee_db, makeup_db }` via
  `apply_compressor`: peak detector with deterministic attack/release envelope and soft knee.
- `BrickwallLimiter { threshold_db, release_ms }` via `apply_brickwall_limiter`:
  zero-lookahead instant attack, deterministic release, exact peak ceiling
  `|sample| <= 10^(threshold_db/20)`.
- `SchroederReverb { room_size, damping, wet_mix }` via `apply_schroeder_reverb`:
  4 parallel feedback comb filters + 2 series allpass filters per channel, delay lengths
  derived deterministically from sample rate and `room_size`, low-pass damping in the comb
  feedback path, dry/wet mix; impulse tails decay smoothly and never contain NaN/Inf.

All processors reject invalid parameters and malformed buffers with `AudioError::InvalidFx` /
`AudioError::BufferLength` / `AudioError::InvalidFormat`. Identical input buffers produce
byte-identical output and SHA-256 digests across runs.
