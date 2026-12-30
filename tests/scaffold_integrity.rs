//! Repository scaffold integrity checks (no engine implementation required).
//!
//! These tests guard the non-negotiable workspace invariants from `AGENTS.md`
//! while the implementation crates are still stubs.

use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn assert_exists(root: &Path, relative: &str) {
    let path = root.join(relative);
    assert!(
        path.exists(),
        "expected repository file to exist: {}",
        path.display()
    );
}

#[test]
fn foundational_files_exist() {
    let root = repo_root();
    for relative in [
        "Cargo.toml",
        ".gitignore",
        "README.md",
        "LICENSE",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "AGENTS.md",
        "vendor/README.md",
        "specs/architecture.md",
        "specs/layer0-ir.md",
        "specs/examples/minimal.yaml",
        "specs/examples/animation.yaml",
        "crates/rastr-ir/Cargo.toml",
        "crates/rastr-ir/src/lib.rs",
        "crates/rastr-compiler/Cargo.toml",
        "crates/rastr-compiler/src/lib.rs",
        "crates/rastr-backend/Cargo.toml",
        "crates/rastr-backend/src/lib.rs",
        "crates/rastr-cache/Cargo.toml",
        "crates/rastr-cache/src/lib.rs",
        "crates/rastr-cli/Cargo.toml",
        "crates/rastr-cli/src/main.rs",
    ] {
        assert_exists(&root, relative);
    }
}

#[test]
fn layer0_docs_and_examples_parse() -> Result<(), Box<dyn std::error::Error>> {
    let root = repo_root();
    let examples_dir = root.join("specs/examples");
    let mut checked = 0_usize;

    for entry in fs::read_dir(&examples_dir)? {
        let entry = entry?;
        let path = entry.path();
        let extension = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or_default();
        if extension != "yaml" && extension != "yml" {
            continue;
        }

        let source = fs::read_to_string(&path)?;
        let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(&source)?;
        assert!(
            value.as_mapping().is_some(),
            "example {} must be a YAML mapping",
            path.display()
        );
        checked += 1;
    }

    assert!(
        checked >= 2,
        "expected at least two YAML examples, found {checked}"
    );
    Ok(())
}

#[test]
fn no_unsafe_code_anywhere_in_workspace() -> Result<(), Box<dyn std::error::Error>> {
    let root = repo_root();

    let workspace_manifest = fs::read_to_string(root.join("Cargo.toml"))?;
    assert!(
        workspace_manifest.contains("unsafe_code = \"forbid\"")
            || workspace_manifest.contains("unsafe_code = \"deny\""),
        "workspace lints must forbid (or deny) unsafe_code"
    );

    let crate_sources = [
        "crates/rastr-ir/src/lib.rs",
        "crates/rastr-compiler/src/lib.rs",
        "crates/rastr-backend/src/lib.rs",
        "crates/rastr-cache/src/lib.rs",
        "crates/rastr-audio/src/lib.rs",
        "crates/rastr-cli/src/main.rs",
    ];
    for relative in crate_sources {
        let src = fs::read_to_string(root.join(relative))?;
        assert!(
            !src.contains("allow(unsafe_code"),
            "{relative} must not allow unsafe code"
        );
        for forbidden in ["unsafe {", "unsafe fn", "unsafe impl", "unsafe extern"] {
            assert!(
                !src.contains(forbidden),
                "{relative} must not contain `{forbidden}`"
            );
        }
    }
    Ok(())
}
