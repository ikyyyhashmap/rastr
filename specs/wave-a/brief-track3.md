# Track 3 brief — Motion Graphics & Vector DrawPath

Read /home/work/rastr/AGENTS.md FIRST. Zero unsafe, zero `.unwrap()` / `.expect()` / `TODO` / `todo!` / `unimplemented!` outside tests. Deterministic math, loud explicit errors, no silent segment dropping.

## Strict file ownership (only edit)
- `crates/rastr-ir/src/path.rs` (new; declared in lib.rs as `pub mod path;`, currently stub)
- `crates/rastr-compiler/src/path_morph.rs` (new; declared in lib.rs as `pub mod path_morph;`, currently stub)
- `crates/rastr-compiler/src/composite.rs`
- `crates/rastr-compiler/src/assets.rs`
- `crates/rastr-backend/src/path.rs` (new; declared in lib.rs as `pub mod path;`, currently stub)
- `specs/wave-a/track3.md` (integration contract note)

Do NOT edit v2.rs, emit_v2.rs, v2_gpu.rs, v2_gpu_wgsl.rs, lib.rs, Cargo.toml or other files. Keep `cargo check -p rastr-compiler` passing. If adding `ShapeSpec::SvgPath` fields would break matches in files you do not own, use `..` compatibility carefully and report exact needed changes in the contract note.

## Deliverables
1. `rastr-ir/src/path.rs`:
   - `LineJoin { Miter, Round, Bevel }`, `LineCap { Butt, Round, Square }` with `to_u8`/`from_u8`/`token`/`parse_token`.
   - `PathSubpathV2 { points: Vec<[f64;2]>, closed: bool }`.
   - `PathV2 { id: u32, subpaths: Vec<PathSubpathV2>, sha256: [u8;32] }` with `PathV2::new(id, subpaths) -> Result<Self, PathError>` validating non-empty subpaths, finite coords, ≥2 points per subpath; content-addressed SHA-256 over canonical bytes; `validate()`; `PathError` (thiserror or struct like LutError). Free `morph_paths(from, to, t) -> Result<PathV2, PathError>` requiring identical topology (subpath count, point counts, closed flags) with explicit error otherwise.
   - `DrawPathV2 { path: u32, fill: Option<[u8;4]>, stroke: Option<[u8;4]>, stroke_width: f64, join: LineJoin, cap: LineCap, dash: Vec<f64>, dash_offset: f64, trim_start: f64, trim_end: f64, opacity: u8 }` with `validate()` (finite, stroke_width >= 0, dash all finite > 0 and even count, trim in [0,1]).
   - Deterministic tessellation/preparation helpers usable by CPU + GPU: `PreparedPath` with fill segments + stroke segments (after trim, dash + dash offset, joins/caps expansion with deterministic polyline approximation for round joins/caps) + bounds; `prepare_path(path, draw) -> Result<PreparedPath, String>`. Document exact math for WGSL mirror.
2. `rastr-compiler/src/path_morph.rs`:
   - Strict SVG path parser preserving command topology (M/L/H/V/C/Q/Z absolute/relative, implicit repeated commands) with topology signature and explicit errors for malformed/unsupported commands.
   - `morph_svg_paths(from: &str, to: &str, t: f64) -> Result<Vec<PathSubpathV2>, String>` interpolating flattened compatible paths deterministically; explicit actionable error on incompatible command topology (never silently drop segments).
   - Flatten static SVG path to `Vec<PathSubpathV2>`.
   - Tests: compatible midpoint morph, incompatible topology error, determinism, malformed input.
3. `rastr-compiler/src/composite.rs`:
   - Extend YAML `svg_path` parse strictly with optional fields: `stroke.join` (miter|round|bevel), `stroke.cap` (butt|round|square) inside stroke mapping; `dash` array of positive numbers; `dash_offset` number; path morph keyframes: accept `data` as string OR list of keyframe mappings `[{frame, data}]` (keep existing `SvgPath { data: String, ... }` field shape compatible with existing code; add fields join/cap/dash/dash_offset/morph_keyframes: Vec<SvgPathKeyframe>; for keyframe list set `data` to first keyframe).
   - Strictly reject unknown keys, non-increasing frames, empty data, incompatible topology between keyframes (validate via path_morph).
   - Expose `svg_path_at(&self, time, range, fps) -> Result<Vec<rastr_ir::path::PathSubpathV2>, CompileError>` returning morphed/evaluated flattened path at integer frame/rational fps (static parse when no keyframes).
   - Keep existing trim helper/tests passing.
4. `rastr-compiler/src/assets.rs`: keep existing `parse_svg_path`/`render` functions unchanged/bit-identical; add helper to fit flattened subpaths into a `dim` box with same contain-fit transform as `render_svg_path_trimmed`.
5. `rastr-backend/src/path.rs`:
   - Deterministic CPU golden anti-aliased rasterizer for `PathV2` + `DrawPathV2`: fill nonzero winding, stroke with join/cap/dash/trim, 4x4 supersampled coverage per pixel, straight-alpha source-over into RGBA8 framebuffer slice: `pub fn composite_draw_path(framebuffer: &mut [u8], width: usize, height: usize, path: &PathV2, draw: &DrawPathV2) -> Result<(), String>`.
   - Add `pub(crate) const PATH_WGSL_SHADER: &str` prototype OR detailed shader contract in track3.md for GPU execution with storage buffer of prepared segments and identical 4x4 supersampling coverage so MAE <= 1.0 parity is achievable.
   - Tests: fill interior/edge AA coverage, stroke width/caps/joins, dash/offset, trim, determinism, invalid errors.
6. `specs/wave-a/track3.md`: integration contract — `PathV2` in ResourcePoolV2, `OpV2::DrawPath` codec tag 0x11 binary layout, disasm/asm tokens, validation, CPU executor wiring, GPU WGSL shader + storage buffer layout/parity, emitter wiring for `svg_path` (morph/dash/join/cap), plan lines, exact APIs.
7. Run targeted tests (`cargo test -p rastr-ir path`, `cargo test -p rastr-compiler path_morph`, `cargo test -p rastr-backend path`) and report.
