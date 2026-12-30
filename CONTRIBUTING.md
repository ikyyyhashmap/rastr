# Contributing to rastr

Thanks for helping build rastr. Read `AGENTS.md` first; its rules apply to humans and AI agents alike.

## Workspace layout

- `crates/rastr-ir` — locked Layer 0 IR (frame clock, rational frame rate, self-contained snapshots, schema).
- `crates/rastr-compiler` — YAML frontend, validation, decomposition contract, lowering, deterministic `--plan`.
- `crates/rastr-backend` — isolated FFI boundary to the embedded native renderer; the only crate allowed to use `unsafe`.
- `crates/rastr-cache` — content-addressed frame cache and sequence assembly/encoding.
- `crates/rastr-cli` — the `rastr` binary (`validate`, `plan`, `build`).
- `specs/` — architecture, Layer 0 spec, and YAML examples.
- `vendor/` — embedded third-party renderer cores (e.g. standalone Cycles) or git submodules.
- `tests/` — integration and golden-frame determinism tests.

## Running checks

```sh
cargo check
cargo test
cargo clippy --all-targets --all-features
cargo fmt --all -- --check
```

## Pull request requirements

- **Proof/tests are mandatory for any PR touching IR or renderer code.** Include deterministic tests (schema snapshots, `--plan` goldens, or golden-frame checks) and state exactly what was verified.
- IR semantics, frame timing, lowering, and `--plan` output must stay in lockstep. If behavior changes, update the plan output and the relevant `specs/` document in the same PR.
- Keep `unsafe` confined to `rastr-backend`. Do not add headless browsers, glue scripts, or hidden mutable state as workarounds.
- Prefer explicit errors over silent defaults; unknown keys and invalid types must fail loudly.
- Keep commits focused and explain the verification performed in the PR description.
