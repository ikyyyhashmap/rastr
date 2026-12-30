//! Golden-frame determinism tests (placeholder until the renderer core lands).
//!
//! A golden-frame test must render the same lowered Layer 0 frame snapshot(s)
//! through the embedded backend twice (and across clean/warm caches) and assert
//! byte-identical JPEG/PNG frames and an identical final sequence digest.
//!
//! This test is intentionally ignored while `rastr-backend` is a stub. It must
//! be enabled and backed by checked-in golden fixtures once rendering exists;
//! do not replace it with an approximation or a skipped "pass".

use std::path::PathBuf;

#[test]
#[ignore = "requires embedded native renderer core; enable with golden fixtures once rastr-backend is implemented"]
fn golden_frames_are_byte_deterministic() {
    // Placeholder body: fail loudly if accidentally un-ignored without fixtures.
    let golden_dir: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    assert!(
        golden_dir.is_dir(),
        "golden frame fixture directory missing: {}",
        golden_dir.display()
    );
    panic!("golden-frame determinism harness not implemented yet; see specs/architecture.md");
}
