# Track 4 brief — Ecosystem & GUI Readiness

Read /home/work/rastr/AGENTS.md FIRST. Zero unsafe, zero `.unwrap()` / `.expect()` / `TODO` / `todo!` / `unimplemented!` outside tests. Deterministic outputs, explicit errors.

## Strict file ownership (only create/edit)
- `crates/rastr-cli/src/schema.rs` (new)
- `crates/rastr-cli/src/main.rs` (add `rastr schema` subcommand; do not break existing subcommands/tests)
- `crates/rastr-cli/Cargo.toml` (add `serde_json = { workspace = true }` if needed)
- `crates/rastr-cli/tests/schema_cli.rs` (new)
- `bindings/python/rastr_client.py` (new)
- `bindings/python/test_rastr_client.py` (new)
- `bindings/ts/rastrClient.ts` (new)
- `docs/library-api.md` (new)
- `specs/wave-a/track4.md` (integration contract note)

Do NOT edit crates/rastr-ir/src/lib.rs, rastr-compiler/src/lib.rs, rastr-backend/src/lib.rs or other shared files. Other agents edit other files in parallel.

## Deliverables
1. `rastr schema` subcommand:
   - Deterministic JSON Schema documents for: `scene` (scene YAML: canvas, elements, shapes incl. svg_path dash/join/cap/morph, effects, lights directional/point(range)/spot/ambient/environment, camera3d, post_effects, compositions, audio), `plan` (structured deterministic `--plan` line grammar document), `scopes` (JSON report matching `crates/rastr-backend/src/scopes.rs` exact fields).
   - CLI `rastr schema [--kind scene|plan|scopes|all]`; pretty deterministic JSON (sorted keys); default `all` prints object with keys scene/plan/scopes, single kind prints schema directly.
   - Hand-authored serde_json::json! schemas (draft 2020-12, `$schema`, `$id`, `title`, `type`, `properties`, `required`, `additionalProperties:false`, `$defs`) in schema.rs. Stable across repeated runs.
2. `crates/rastr-cli/tests/schema_cli.rs`: invoke `env!("CARGO_BIN_EXE_rastr")` with schema args; assert success; parse stdout via serde_json; repeated runs byte-identical; schemas contain `$schema`/`$id`/`title`/`type` and required definitions for scene/plan/scopes.
3. `bindings/python/rastr_client.py`: stdlib-only Python 3 wrapper: `RastrClient(rastr_bin='rastr', timeout=...)` with `schema(kind='all') -> dict`, `scopes(input_path, frame=None, compact=False) -> dict`, `plan(scene_yaml_path) -> str`, `run_json(args) -> dict`; explicit `RuntimeError` on non-zero exit; `if __name__ == '__main__'` CLI accepting schema|scopes|plan. Add `bindings/python/test_rastr_client.py` (unittest stdlib) using a fake `rastr` script in temp dir to test JSON/error handling; run it.
4. `bindings/ts/rastrClient.ts`: TS wrapper with ZERO npm deps and no @types/node: `declare function require(name: string): any; declare const process: any; const { spawnSync } = require('node:child_process');`; export class `RastrClient` with `schema(kind='all')`, `scopes(inputPath, frame?)`, `plan(sceneYamlPath)`; explicit Error on non-zero status. Must pass `tsc --noEmit --skipLibCheck --target es2020 --module commonjs bindings/ts/rastrClient.ts`.
5. `docs/library-api.md`: document stable library entry points in rastr-compiler, rastr-ir, rastr-backend, with versioning/stability notes and CLI binding usage. No speculative rewrites.
6. `specs/wave-a/track4.md`: integration contract — CLI subcommand behavior/output, doc additions to paste into crate lib.rs, bindings usage, changes needed.
7. Run `cargo test -p rastr-cli`, `python3 -m py_compile bindings/python/rastr_client.py`, python unittest, tsc command. Report.
