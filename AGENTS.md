# Agent Rules for rastr

These rules are non-negotiable for every AI agent (and human contributor) working in this repository. If a rule conflicts with a request or a shortcut, stop and ask; do not negotiate it away silently.

1. **Absolute, proven correctness is the top priority.** Never assume, approximate, or hand-wave behavior. If something is unverified, state it explicitly and verify it before claiming it works. Do not report a task complete on the strength of a plausible-looking diff.

2. **No hacks or "tricks on top of tricks."** Never introduce headless browsers, ad-hoc glue scripts, hidden mutable state, environment-specific workarounds, or fragile patches to bypass an architectural flaw. Fix the root layer, or stop and ask.

3. **Proof before progress.** Every change to IR semantics, frame timing, lowering passes, or `--plan` output must be backed by deterministic tests. Before submitting, run and pass:
   - `cargo test`
   - `cargo clippy --all-targets --all-features`
   - schema and golden-frame checks where the change touches IR or rendering

4. **Zero hidden drift.** Time at Layer 0 is strictly integer frame indices paired with a rational frame rate—never floating-point seconds. Every frame snapshot is self-contained (referentially transparent) and has zero dependency on prior frames.

5. **Strict layer boundaries.** Only `rastr-backend` may contain `unsafe` FFI code. The frontend, IR, cache, and `--plan` pass must remain pure, safe, and deterministic.

6. **Syntax ≠ Intent.** Changes that alter rendered output must keep the plain-text `--plan` output accurate and verifiable against the actual lowered IR math. A plan that disagrees with the IR is a bug.

7. **Explicit errors over silent fallbacks.** Unknown YAML keys, invalid frame ranges, missing assets, or invalid types must fail loudly with actionable error messages—never silently drop, coerce, or guess defaults.

## Definition of done

- `cargo check` and `cargo test` pass from the workspace root.
- New behavior is covered by deterministic tests (or an explicit, documented reason why a test is impossible yet, with the gap tracked).
- Any IR or renderer change includes the required proof and updates `specs/` when semantics change.
- No new `unsafe`, no new glue script, and no hidden state were added outside the allowed boundary.
