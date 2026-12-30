# rastr

`rastr` is a declarative, Ansible-like Infrastructure-as-Code compiler for video.
The current v0.1 implementation compiles strict YAML scenes into self-contained
2D Layer 0 frame programs (`.rbc`), optional deterministic audio (`.wav`), and
canonical compressed `.rseq` containers, then renders/caches PPM/PNG frames and
stitches MP4 output with `ffmpeg`.

```text
YAML source -> strict validation + compilation -> Layer 0 IR (.rbc / .rseq)
            -> deterministic plain-text `--plan`
            -> stateless safe-Rust pixel executor -> PPM/PNG frames
            -> SHA-256 content-addressed per-frame cache
            -> deterministic PCM16 WAV audio
            -> ffmpeg encode/mux -> MP4 output
```

## Documentation

- [docs/README.md](docs/README.md) — documentation index and 5-minute quickstart.
- [docs/cli.md](docs/cli.md) — complete CLI reference (`compile`, `pack`,
  `inspect`, `render`, `stitch`, `asm`, `disasm`).
- [docs/yaml-reference.md](docs/yaml-reference.md) — scene schema, animation,
  transforms, simulation, shapes/effects, pre-comps, and audio.
- [docs/architecture.md](docs/architecture.md) — formats (`.rbc`, `.rir`,
  `.rseq`), determinism guarantees, and design principles.
- [specs/](specs/) — normative Layer 0, compiler, audio, and architecture
  specifications.

## Workspace layout

| Path | Responsibility |
| --- | --- |
| `crates/rastr-ir` | Frozen Layer 0 IR: integer frame clock, rational frame rate, self-contained frame snapshots, `.rbc` / `.rir` codecs, `.rseq` container, schema generation (`serde`/`schemars`). |
| `crates/rastr-compiler` | Strict YAML frontend, pre-comps/repeat expansion, deterministic simulation, animation/curves/transforms, software compositor/effects, software 3D pipeline (`scene3d`), lowering, and `--plan`. |
| `crates/rastr-backend` | Stateless CPU executor for the frozen Layer 0 ops (the only crate permitted to host future FFI/`unsafe`; currently pure safe Rust). |
| `crates/rastr-cache` | SHA-256 content-addressed per-frame cache (hash -> PPM/PNG), atomic writes, and image encoding. |
| `crates/rastr-audio` | Drift-free rational sample clock, deterministic synthesis/mixing, and zero-dependency PCM16 WAV encode/decode. |
| `crates/rastr-cli` | The `rastr` binary: `compile`, `pack`, `inspect`, `render`, `stitch`, `asm`, `disasm` (plus reserved stubs). |
| `specs/` | Architecture docs, Layer 0 primitive spec, and YAML examples (`specs/examples/`). |
| `vendor/` | Placeholder for embedded third-party renderer cores (e.g. standalone Cycles). |
| `tests/` | Repository-level integration and golden-frame determinism tests. |

`crates/rastr-compiler/src/scene3d.rs` implements a software 3D pipeline (OBJ
meshes, camera/lights/fog, Z-buffer shading) that renders to RGBA and composites
into the 2D Layer 0 pipeline. Reserved CLI stubs (`validate`, `plan`, `build`)
fail loudly instead of guessing behavior.

## Quick checks

```sh
cargo check
cargo test --workspace
cargo clippy --workspace --all-targets --all-features
```

See [docs/README.md](docs/README.md) for the 5-minute quickstart.

## License

Apache-2.0. See `LICENSE`. The license matches Cycles compatibility and keeps linking clean.
