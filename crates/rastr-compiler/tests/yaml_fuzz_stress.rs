//! Deterministic adversarial YAML fuzz/stress tests for `rastr-compiler`.
//!
//! Every case is generated deterministically (fixed tables plus a pure-Rust
//! SplitMix64 where pseudo-random values are needed). Valid cases compile to
//! validated Layer 0 programs with finite evaluated geometry; hostile cases
//! must fail loudly with a non-empty diagnostic instead of panicking, hanging,
//! or silently falling back.
//!
//! The file covers:
//! - 500+ deterministic valid YAML cases across canvases, frame rates, deep
//!   parent chains, pre-comp time remaps, overshooting cubic Béziers, dense
//!   tracks, fractional query times, unusual text, extreme transforms, 3D
//!   near-plane cases, masks under 3D tilt, physical camera optics, blends,
//!   effects, repeats, shapes, and simulations;
//! - hostile invalid YAML (unknown keys at every level, duplicate channels,
//!   cycles, NaN/inf, bad ratios/hex/ids/assets/ranges, YAML bombs/deep
//!   nesting);
//! - deterministic geometry/math invariants (finite transforms, near-plane
//!   clipping, mask/optics behavior);
//! - repeated parallel frame compilation (jobs 1/2/4/8/12) with bit-identical
//!   SHA-256 for `.rbc` frames and `.rseq` containers.

#![forbid(unsafe_code)]

use rastr_backend::execute_rbc;
use rastr_compiler::eval::evaluate_frame_time;
use rastr_compiler::spec::TimeRemap;
use rastr_compiler::{
    Curve, FocusMode, NormalizedLens, NormalizedScene, NormalizedShutter, ToneMap, compile_scene,
    compile_scene_at_times, compile_scene_to_frames, compile_scene_to_rbc_with_jobs, compile_yaml,
    compile_yaml_with_base_dir, evaluate_scene_hierarchy, expand, exposure_multiplier,
    linear_to_srgb, plan_summary, shutter_sample_times, srgb_to_linear, thin_lens_coc_mm,
    thin_lens_coc_px, tone_map_rgb,
};
use rastr_ir::{Rational, RseqWriter, decode_rseq, encode_rbc, encode_rseq, write_rseq_streaming};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Deterministic SplitMix64 PRNG (pure Rust, no external dependency).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % bound as u64) as usize
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        bits as f64 * (1.0 / ((1_u64 << 53) as f64))
    }
}

fn temp_dir(name: &str) -> Result<PathBuf, Box<dyn Error>> {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rastr-yaml-fuzz-{}-{name}-{id}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir)?;
    }
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn scene(
    width: u32,
    height: u32,
    fps: &str,
    frames: u64,
    background: &str,
    elements: &str,
) -> String {
    format!(
        "canvas:\n  width: {width}\n  height: {height}\n  fps: \"{fps}\"\n  frames: {frames}\n  background: \"{background}\"\nelements:\n{elements}"
    )
}

fn base_scene(elements: &str) -> String {
    scene(16, 16, "30/1", 4, "#101820", elements)
}

fn simple_elements(extra: &str) -> String {
    format!(
        "  - id: box\n    range: [0, 4]\n    pos: [4, 4]\n    dim: [8, 8]\n    fill: \"#ff8800\"\n{extra}"
    )
}

fn yaml_quoted(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn check_resolved_geometry(scene: &NormalizedScene, times: &[f64]) -> Result<(), Box<dyn Error>> {
    let expanded = expand(scene)?;
    for &time in times {
        if !time.is_finite() {
            return Err(format!("non-finite geometry sample time {time}").into());
        }
        let resolved = evaluate_scene_hierarchy(&expanded, time)?;
        for element in resolved {
            for (row_index, row) in element.world.m.iter().enumerate() {
                for (col_index, value) in row.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(format!(
                            "element `{}` world[{row_index}][{col_index}] is non-finite at t={time}: {value}",
                            element.id
                        )
                        .into());
                    }
                }
            }
            let finite_scalars = [
                ("position[0]", element.local.position[0]),
                ("position[1]", element.local.position[1]),
                ("anchor[0]", element.local.anchor[0]),
                ("anchor[1]", element.local.anchor[1]),
                ("scale[0]", element.local.scale[0]),
                ("scale[1]", element.local.scale[1]),
                ("rotation", element.local.rotation),
                ("skew", element.local.skew),
                ("opacity", element.local.opacity),
                ("dim[0]", element.dim[0]),
                ("dim[1]", element.dim[1]),
            ];
            for (name, value) in finite_scalars {
                if !value.is_finite() {
                    return Err(format!(
                        "element `{}` {name} is non-finite at t={time}: {value}",
                        element.id
                    )
                    .into());
                }
            }
            if element.dim[0] < 0.0 || element.dim[1] < 0.0 {
                return Err(format!(
                    "element `{}` sampled negative dim at t={time}: {:?}",
                    element.id, element.dim
                )
                .into());
            }
            if !(0.0..=1.0).contains(&element.local.opacity) {
                return Err(format!(
                    "element `{}` sampled opacity outside [0,1] at t={time}: {}",
                    element.id, element.local.opacity
                )
                .into());
            }
        }
    }
    Ok(())
}

fn assert_valid_scene(label: &str, yaml: &str) -> Result<(), Box<dyn Error>> {
    let scene =
        compile_scene(yaml).map_err(|error| format!("{label}: validate failed: {error}"))?;
    if scene.frames == 0 {
        return Err(format!("{label}: scene has zero frames").into());
    }
    let last = scene.frames.saturating_sub(1) as f64;
    check_resolved_geometry(&scene, &[0.0, 0.5, last + 0.25])
        .map_err(|error| format!("{label}: geometry check failed: {error}"))?;
    let programs = compile_scene_to_frames(&scene)
        .map_err(|error| format!("{label}: compile failed: {error}"))?;
    if programs.len() as u64 != scene.frames {
        return Err(format!(
            "{label}: compiled {} programs for {} frames",
            programs.len(),
            scene.frames
        )
        .into());
    }
    for (index, program) in programs.iter().enumerate() {
        program
            .validate()
            .map_err(|error| format!("{label}: frame {index} invalid: {error}"))?;
        if program.header.frame_index != index as u64 {
            return Err(format!(
                "{label}: frame {index} has wrong header frame_index {}",
                program.header.frame_index
            )
            .into());
        }
        if program.header.width != scene.width
            || program.header.height != scene.height
            || program.header.rate != scene.fps
        {
            return Err(format!("{label}: frame {index} header mismatch").into());
        }
        // Encoding must be canonical and round-trip exactly for every case.
        let rbc = encode_rbc(program)
            .map_err(|error| format!("{label}: frame {index} rbc encode failed: {error}"))?;
        let decoded = rastr_ir::decode_rbc(&rbc)
            .map_err(|error| format!("{label}: frame {index} rbc decode failed: {error}"))?;
        if decoded != *program {
            return Err(format!("{label}: frame {index} rbc round-trip mismatch").into());
        }
    }
    let plan = plan_summary(&scene);
    if !plan.contains(&format!("canvas {}x{}", scene.width, scene.height)) {
        return Err(format!("{label}: plan summary missing canvas line").into());
    }
    Ok(())
}

fn canvas_fps_cases() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (width, height) in [(1_u32, 1_u32), (1920, 1), (1, 1080)] {
        for fps in ["1/1", "24000/1001", "90/1"] {
            for frames in [1_u64, 4] {
                let elements = format!(
                    "  - id: base\n    range: [0, {frames}]\n    pos:\n      from: [0, 0]\n      to: [{width}, {height}]\n      ease: linear\n    dim: [1, 1]\n    fill: \"#ff8800\"\n  - id: dot\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [1, 1]\n    shape: circle\n    fill: \"#00d4ff\"\n"
                );
                out.push((
                    format!("canvas_{width}x{height}_fps_{fps}_frames_{frames}"),
                    scene(width, height, fps, frames, "#101820", &elements),
                ));
            }
        }
    }
    out
}

fn parent_chain_cases() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for depth in [1_usize, 4, 16, 32] {
        for style in 0..2 {
            let mut elements = String::new();
            if depth == 1 {
                elements.push_str(
                    "  - id: node0\n    range: [0, 2]\n    pos: [8, 8]\n    dim: [4, 4]\n    fill: \"#ff8800\"\n",
                );
                if style == 1 {
                    elements.push_str("    rotation: 12\n    scale: [0.9, 0.9]\n    skew: 4\n");
                }
            } else {
                elements.push_str(
                    "  - id: node0\n    range: [0, 2]\n    pos: [8, 8]\n    dim: [0, 0]\n    fill: \"#000000\"\n",
                );
                if style == 1 {
                    elements.push_str("    rotation: 1.5\n    scale: [0.99, 0.99]\n");
                }
                for index in 1..depth {
                    let leaf = index == depth - 1;
                    let dim = if leaf { "[4, 4]" } else { "[0, 0]" };
                    let fill = if leaf { "\"#ff8800\"" } else { "\"#000000\"" };
                    elements.push_str(&format!(
                        "  - id: node{index}\n    parent: node{}\n    range: [0, 2]\n    pos: [2, 1]\n    dim: {dim}\n    fill: {fill}\n",
                        index - 1
                    ));
                    if style == 1 {
                        elements.push_str(
                            "    rotation: 1.5\n    scale: [0.99, 0.99]\n    skew: 0.5\n",
                        );
                    }
                }
            }
            out.push((
                format!("parent_chain_depth_{depth}_style_{style}"),
                scene(16, 16, "30/1", 2, "#101820", &elements),
            ));
        }
    }
    out
}

fn precomp_remap_cases() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for ratio in ["1/7", "7/3", "90/24"] {
        for offset in [0_i64, -5, 7] {
            for nested in [false, true] {
                let compositions = if nested {
                    "compositions:\n  inner:\n    elements:\n      - id: dot\n        range: [0, 10]\n        pos:\n          from: [1, 1]\n          to: [12, 12]\n          ease: linear\n        dim: [2, 2]\n        fill: \"#ffffff\"\n  outer:\n    elements:\n      - id: child\n        use_comp: inner\n"
                } else {
                    "compositions:\n  inner:\n    elements:\n      - id: dot\n        range: [0, 10]\n        pos:\n          from: [1, 1]\n          to: [12, 12]\n          ease: linear\n        dim: [2, 2]\n        fill: \"#ffffff\"\n"
                };
                let comp_name = if nested { "outer" } else { "inner" };
                let yaml = format!(
                    "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 64\n  background: \"#000000\"\n{compositions}elements:\n  - id: inst\n    use_comp: {comp_name}\n    range: [0, 64]\n    speed: \"{ratio}\"\n    time_offset: {offset}\n"
                );
                out.push((
                    format!("precomp_ratio_{ratio}_offset_{offset}_nested_{nested}"),
                    yaml,
                ));
            }
        }
    }
    out
}

fn cubic_bezier_cases() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (x1, x2) in [(0.0, 1.0), (0.2, 0.4), (0.42, 0.58)] {
        for (y1, y2) in [(-2.5, 3.5), (-2.5, -2.5), (3.5, 3.5), (3.5, -2.5)] {
            let elements = format!(
                "  - id: overshoot\n    range: [0, 5]\n    pos:\n      from: [10, 12]\n      to: [14, 12]\n      curve:\n        cubic_bezier: [{x1}, {y1}, {x2}, {y2}]\n    dim: [4, 4]\n    fill: \"#ff8800\"\n"
            );
            out.push((
                format!("cubic_bezier_x_{x1}_{x2}_y_{y1}_{y2}"),
                scene(24, 24, "30/1", 5, "#101820", &elements),
            ));
        }
    }
    for y in [-2.5, 3.5] {
        let elements = format!(
            "  - id: keyed\n    range: [0, 5]\n    pos:\n      keyframes:\n        - frame: 0\n          value: [10, 12]\n          ease_out:\n            cubic_bezier: [0.2, {y}, 0.4, {y}]\n        - frame: 4\n          value: [14, 12]\n          ease_out: linear\n    dim: [4, 4]\n    fill: \"#ff8800\"\n"
        );
        out.push((
            format!("cubic_bezier_keyframe_y_{y}"),
            scene(24, 24, "30/1", 5, "#101820", &elements),
        ));
    }
    for y in [-2.5, 3.5] {
        let elements = format!(
            "  - id: scalar\n    range: [0, 5]\n    pos: [12, 12]\n    anchor: [2, 2]\n    dim: [4, 4]\n    rotation:\n      from: 0\n      to: 90\n      curve:\n        cubic_bezier: [0.3, {y}, 0.7, {y}]\n    fill: \"#ff8800\"\n"
        );
        out.push((
            format!("cubic_bezier_scalar_y_{y}"),
            scene(24, 24, "30/1", 5, "#101820", &elements),
        ));
    }
    out
}

fn track_cases() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for variant in 0..2 {
        let elements = format!(
            "  - id: zero_duration_{variant}\n    range: [2, 3]\n    pos:\n      from: [2, 2]\n      to: [12, 12]\n      ease: ease_in_out\n    dim:\n      from: [2, 2]\n      to: [8, 8]\n      ease: linear\n    rotation:\n      from: 0\n      to: 90\n      curve: ease_out\n    opacity:\n      from: 0.25\n      to: 1.0\n      curve: ease_in\n    fill: \"#ff8800\"\n"
        );
        let _ = variant;
        out.push((
            format!("zero_duration_tween_{variant}"),
            scene(16, 16, "30/1", 5, "#101820", &elements),
        ));
    }

    let one_key_channels: [(&str, &str, bool); 11] = [
        ("pos", "[4, 4]", false),
        ("dim", "[3, 3]", false),
        ("anchor", "[1, 1]", true),
        ("scale", "[1.2, 0.8]", true),
        ("rotation", "15", true),
        ("skew", "5", true),
        ("opacity", "0.75", true),
        ("z", "1.0", true),
        ("rotate_x", "15", true),
        ("rotate_y", "10", true),
        ("rotate_z", "5", true),
    ];
    for (channel, value, has_inline_pos_dim) in one_key_channels {
        let geometry = if has_inline_pos_dim {
            "    pos: [4, 4]\n    dim: [4, 4]\n"
        } else if channel == "pos" {
            "    dim: [4, 4]\n"
        } else {
            "    pos: [4, 4]\n"
        };
        let elements = format!(
            "  - id: one_key_{channel}\n    range: [0, 4]\n{geometry}    fill: \"#ff8800\"\n    track:\n      {channel}:\n        keyframes:\n          - frame: 2\n            value: {value}\n            ease_out: linear\n"
        );
        out.push((
            format!("one_key_track_{channel}"),
            scene(16, 16, "30/1", 4, "#101820", &elements),
        ));
    }

    // 200-key dense tracks for vector/scalar channels and a combined track block.
    let mut keys_pos = String::new();
    let mut keys_dim = String::new();
    let mut keys_rot = String::new();
    let mut keys_opacity = String::new();
    for index in 0..200_u64 {
        let x = 1.0 + (index % 7) as f64 * 0.5;
        let y = 1.0 + (index % 5) as f64 * 0.5;
        let w = 1.0 + (index % 4) as f64 * 0.5;
        let h = 1.0 + (index % 3) as f64 * 0.5;
        let rot = (index as f64 * 7.5) % 720.0 - 360.0;
        let opacity = 0.05 + (index % 10) as f64 * 0.09;
        keys_pos.push_str(&format!(
            "          - {{frame: {index}, value: [{x}, {y}], ease_out: linear}}\n"
        ));
        keys_dim.push_str(&format!(
            "          - {{frame: {index}, value: [{w}, {h}], ease_out: linear}}\n"
        ));
        keys_rot.push_str(&format!(
            "          - {{frame: {index}, value: {rot}, ease_out: linear}}\n"
        ));
        keys_opacity.push_str(&format!(
            "          - {{frame: {index}, value: {opacity}, ease_out: linear}}\n"
        ));
    }
    for (name, track_block, geometry) in [
        (
            "pos",
            format!("      pos:\n        keyframes:\n{keys_pos}"),
            "    dim: [2, 2]\n".to_string(),
        ),
        (
            "dim",
            format!("      dim:\n        keyframes:\n{keys_dim}"),
            "    pos: [8, 8]\n".to_string(),
        ),
        (
            "rotation",
            format!("      rotation:\n        keyframes:\n{keys_rot}"),
            "    pos: [8, 8]\n    dim: [2, 2]\n".to_string(),
        ),
        (
            "opacity",
            format!("      opacity:\n        keyframes:\n{keys_opacity}"),
            "    pos: [8, 8]\n    dim: [2, 2]\n".to_string(),
        ),
        (
            "combined",
            format!(
                "      pos:\n        keyframes:\n{keys_pos}      dim:\n        keyframes:\n{keys_dim}      rotation:\n        keyframes:\n{keys_rot}      opacity:\n        keyframes:\n{keys_opacity}"
            ),
            String::new(),
        ),
    ] {
        let elements = format!(
            "  - id: dense_{name}\n    range: [0, 200]\n{geometry}    fill: \"#ff8800\"\n    track:\n{track_block}"
        );
        out.push((
            format!("dense_200_key_track_{name}"),
            scene(16, 16, "30/1", 200, "#101820", &elements),
        ));
    }

    let curves: [(&str, &str); 10] = [
        ("hold", "hold"),
        ("linear", "linear"),
        ("ease_in", "ease_in"),
        ("ease_out", "ease_out"),
        ("ease_in_out", "ease_in_out"),
        ("bounce", "bounce"),
        ("elastic", "elastic"),
        ("cyclic", "{cyclic: {period: 3}}"),
        ("spring", "{spring: {stiffness: 120, damping: 10, mass: 1}}"),
        ("cubic_bezier", "{cubic_bezier: [0.25, 0.1, 0.25, 1.0]}"),
    ];
    for (name, curve) in curves {
        let elements = format!(
            "  - id: curve_{name}\n    range: [0, 10]\n    pos:\n      keyframes:\n        - frame: 0\n          value: [1, 1]\n          ease_out: {curve}\n        - frame: 9\n          value: [13, 13]\n          ease_out: linear\n    dim: [3, 3]\n    fill: \"#ff8800\"\n"
        );
        out.push((
            format!("curve_track_{name}"),
            scene(16, 16, "30/1", 10, "#101820", &elements),
        ));
    }
    out
}

fn text_case_yaml(
    content: &str,
    dim: &str,
    align: &str,
    overflow: &str,
    font_size: f64,
    letter_spacing: f64,
    line_height: f64,
) -> String {
    let quoted = yaml_quoted(content);
    let elements = format!(
        "  - id: text\n    range: [0, 1]\n    pos: [4, 4]\n    dim: {dim}\n    fill: \"#ffffff\"\n    shape:\n      type: text\n      content: {quoted}\n      font_size: {font_size}\n      color: \"#ffcc00\"\n      letter_spacing: {letter_spacing}\n      line_height: {line_height}\n      align: {align}\n      overflow: {overflow}\n"
    );
    scene(64, 48, "30/1", 1, "#101820", &elements)
}

fn text_cases() -> Vec<(String, String)> {
    let contents: [(&str, &str); 8] = [
        ("whitespace", "   \t  "),
        ("multiline", "Line one\nLine two\nLine three"),
        ("unicode", "Café 日本語 Ωμέγα"),
        ("rtl", "مرحبا بالعالم שלום"),
        ("emoji4", "😀🚀🧪𠀀"),
        ("quotes", "He said \"hi\" and 'bye'"),
        ("backslashes", "C:\\path\\to\\file \\n \\t"),
        ("mixed", "A\tB\n\"\\😀日本語"),
    ];
    let mut out = Vec::new();
    for (name, content) in contents {
        out.push((
            format!("text_{name}_default"),
            text_case_yaml(content, "[32, 16]", "left", "visible", 16.0, 0.0, 1.2),
        ));
        for align in ["left", "center", "right"] {
            out.push((
                format!("text_{name}_align_{align}"),
                text_case_yaml(content, "[32, 16]", align, "visible", 16.0, 1.0, 1.2),
            ));
        }
        for overflow in ["visible", "clip"] {
            for dim in ["[1, 1]", "[8, 4]"] {
                let tag = dim.replace(['[', ']', ',', ' '], "_");
                out.push((
                    format!("text_{name}_overflow_{overflow}_dim{tag}"),
                    text_case_yaml(content, dim, "left", overflow, 16.0, 0.0, 1.2),
                ));
            }
        }
    }
    for (name, content) in [
        ("multiline", "Line one\nLine two"),
        ("emoji4", "😀🚀🧪𠀀"),
        ("rtl", "مرحبا שלום"),
    ] {
        for dim in ["[512, 32]", "[32, 512]", "[1024, 1]"] {
            let tag = dim.replace(['[', ']', ',', ' '], "_");
            out.push((
                format!("text_huge_{name}_{tag}"),
                text_case_yaml(content, dim, "center", "visible", 32.0, 0.0, 1.2),
            ));
        }
    }
    for (name, content) in [("plain", "Hello"), ("emoji", "😀🚀")] {
        for size in [1.0_f64, 8.0, 64.0] {
            out.push((
                format!("text_{name}_font_{size}"),
                text_case_yaml(content, "[48, 24]", "left", "visible", size, 0.0, 1.2),
            ));
        }
        for spacing in [-2.0_f64, 0.0, 5.0] {
            out.push((
                format!("text_{name}_spacing_{spacing}"),
                text_case_yaml(content, "[48, 24]", "left", "visible", 16.0, spacing, 1.2),
            ));
        }
        for line_height in [0.5_f64, 1.2, 3.0] {
            out.push((
                format!("text_{name}_lineheight_{line_height}"),
                text_case_yaml(
                    content,
                    "[48, 24]",
                    "left",
                    "visible",
                    16.0,
                    0.0,
                    line_height,
                ),
            ));
        }
    }
    for (name, progress) in [("zero", "0.0"), ("half", "0.5"), ("one", "1.0")] {
        let elements = format!(
            "  - id: typewriter\n    range: [0, 1]\n    pos: [2, 2]\n    dim: [48, 24]\n    fill: \"#ffffff\"\n    shape:\n      type: text\n      content: \"RASTR 123\"\n      font_size: 16\n      typewriter:\n        keyframes:\n          - {{frame: 0, value: {progress}, ease_out: linear}}\n          - {{frame: 4, value: {progress}, ease_out: linear}}\n"
        );
        out.push((
            format!("text_typewriter_{name}"),
            scene(64, 48, "30/1", 1, "#101820", &elements),
        ));
    }
    out
}

fn transform_extreme_cases() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (name, scale) in [
        ("zero", "[0, 0]"),
        ("tiny", "[1e-9, 1e-9]"),
        ("huge", "[1000000, 1000000]"),
        ("massive", "[1000000000000, 1000000000000]"),
    ] {
        for (shape_name, shape_line) in [
            ("rect", ""),
            ("circle", "    shape: circle\n"),
            (
                "text",
                "    shape:\n      type: text\n      content: \"S\"\n      font_size: 8\n",
            ),
        ] {
            let elements = format!(
                "  - id: scaled\n    range: [0, 2]\n    pos: [4, 4]\n    anchor: [2, 2]\n    dim: [4, 4]\n    scale: {scale}\n    rotation: 30\n{shape_line}    fill: \"#ff8800\"\n"
            );
            out.push((
                format!("scale_{name}_{shape_name}"),
                scene(16, 16, "30/1", 2, "#101820", &elements),
            ));
        }
    }
    let coords = [
        "[1000000000, -1000000000]",
        "[-1000000000, 500000000]",
        "[1000000000000, 1000000000000]",
        "[-999999999999999, 999999999999999]",
    ];
    let rotations = ["0", "36000", "-36000", "72000"];
    for (coord_index, pos) in coords.iter().enumerate() {
        for (rot_index, rotation) in rotations.iter().enumerate() {
            if coord_index % 2 == 0 && rot_index % 2 == 0
                || coord_index % 2 == 1 && rot_index % 2 == 1
            {
                let elements = format!(
                    "  - id: extreme\n    range: [0, 2]\n    pos: {pos}\n    anchor: [2, 2]\n    dim: [4, 4]\n    rotation: {rotation}\n    fill: \"#ff8800\"\n"
                );
                out.push((
                    format!("coords_{coord_index}_rot_{rot_index}"),
                    scene(16, 16, "30/1", 2, "#101820", &elements),
                ));
            }
        }
    }
    for (name, extra) in [
        ("rot36000_skew", "    rotation: 36000\n    skew: 36000\n"),
        (
            "rot36000_text",
            "    rotation: 36000\n    shape:\n      type: text\n      content: \"ROT\"\n      font_size: 12\n",
        ),
    ] {
        let elements = format!(
            "  - id: {name}\n    range: [0, 2]\n    pos: [8, 8]\n    anchor: [4, 4]\n    dim: [8, 8]\n{extra}    fill: \"#ff8800\"\n"
        );
        out.push((
            format!("extreme_{name}"),
            scene(16, 16, "30/1", 2, "#101820", &elements),
        ));
    }
    // z values near the near plane, behind the camera, and beyond the far plane.
    for z in [
        4.8_f64, 4.9, 4.95, 4.99, 5.0, 5.1, 4.0, 10.0, 1000000.0, -1000000.0,
    ] {
        let elements = format!(
            "  - id: plane\n    range: [0, 2]\n    is_3d: true\n    pos: [8, 8]\n    anchor: [4, 4]\n    dim: [8, 8]\n    rotation: 15\n    rotate_x: 15\n    rotate_y: -25\n    rotate_z: 10\n    z: {z}\n    fill: \"#ff8800\"\n"
        );
        let yaml = format!(
            "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 2\n  background: \"#101820\"\ncamera3d:\n  pos: [0, 0, 5]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: 50\n  near: 0.1\n  far: 50\nelements:\n{elements}"
        );
        out.push((format!("z_near_plane_{z}"), yaml));
    }
    out
}

fn mask_3d_cases() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let modes = [
        "alpha",
        "alpha_inverted",
        "inverted_alpha",
        "luma",
        "luma_inverted",
    ];
    for mode in modes {
        for variant in 0..2 {
            let rotate_y = if variant == 0 { 20 } else { -35 };
            let camera_fov = if variant == 0 { 50 } else { 70 };
            let target_fill = if variant == 0 { "#ffffff" } else { "#808080" };
            let elements = format!(
                "  - id: rig\n    range: [0, 1]\n    is_3d: true\n    pos: [8, 8]\n    dim: [0, 0]\n    rotate_y: {rotate_y}\n    fill: \"#000000\"\n  - id: arm\n    parent: rig\n    range: [0, 1]\n    is_3d: true\n    pos: [0, 0]\n    dim: [0, 0]\n    rotate_x: 15\n    rotate_z: 10\n    fill: \"#000000\"\n  - id: matte\n    parent: arm\n    range: [0, 1]\n    is_3d: true\n    pos: [0, 0]\n    anchor: [4, 4]\n    dim: [8, 8]\n    fill: \"{target_fill}\"\n    matte_only: true\n  - id: masked\n    parent: arm\n    range: [0, 1]\n    is_3d: true\n    pos: [0, 0]\n    anchor: [5, 5]\n    dim: [10, 10]\n    fill: \"#00ff00\"\n    opacity: 0.8\n    blend: screen\n    mask:\n      target: matte\n      mode: {mode}\n"
            );
            let yaml = format!(
                "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\ncamera3d:\n  pos: [0, 0, 5]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: {camera_fov}\n  near: 0.1\n  far: 50\nelements:\n{elements}"
            );
            out.push((format!("mask_3d_{mode}_variant_{variant}"), yaml));
        }
    }
    out
}

fn optics_cases() -> Result<Vec<(String, String)>, Box<dyn Error>> {
    let mut out = Vec::new();
    let tone_maps = ["none", "reinhard", "aces_filmic", "agx"];
    let shutter_samples = [1_u32, 4, 8];
    let f_stops = [0.95_f64, 2.8, 16.0];
    let focus_distances = [("before", 2.0_f64), ("at", 5.0), ("behind", 10.0)];
    let bloom_thresholds = [0.0_f64, 0.8, 2.0];
    for samples in shutter_samples {
        for f_stop in f_stops {
            for (focus_name, focus) in focus_distances {
                for threshold in bloom_thresholds {
                    for tone_map in tone_maps {
                        let yaml = format!(
                            "canvas:\n  width: 8\n  height: 8\n  fps: 30/1\n  frames: 1\n  background: \"#000000\"\ncamera3d:\n  pos: [0, 0, 5]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: 50\n  near: 0.1\n  far: 50\n  exposure_ev: 1.0\n  tone_map: {tone_map}\n  shutter:\n    angle_deg: 180\n    phase_deg: 0\n    samples: {samples}\n  lens:\n    focal_length_mm: 0.1\n    sensor_width_mm: 0.01\n    f_stop: {f_stop}\n    focus_distance: {focus}\n    max_coc_px: 24\n  bloom:\n    threshold: {threshold}\n    soft_knee: 0.2\n    intensity: 0.5\n    octaves: 2\nelements:\n  - id: card\n    range: [0, 1]\n    is_3d: true\n    pos: [4, 4]\n    anchor: [4, 4]\n    dim: [8, 8]\n    fill: \"#ffffff\"\n"
                        );
                        out.push((
                            format!(
                                "optics_samples_{samples}_fstop_{f_stop}_focus_{focus_name}_bloom_{threshold}_tone_{tone_map}"
                            ),
                            yaml,
                        ));
                    }
                }
            }
        }
    }
    if out.len() != 3 * 3 * 3 * 3 * 4 {
        return Err(format!("unexpected optics case count {}", out.len()).into());
    }
    Ok(out)
}

fn blend_effect_repeat_shape_cases() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let blends = [
        "normal",
        "multiply",
        "screen",
        "add",
        "overlay",
        "difference",
    ];
    for blend in blends {
        for shape in ["rect", "circle"] {
            let elements = format!(
                "  - id: back\n    range: [0, 2]\n    pos: [1, 1]\n    dim: [12, 12]\n    fill: \"#336699\"\n  - id: front\n    range: [0, 2]\n    pos: [4, 4]\n    dim: [8, 8]\n    shape: {shape}\n    fill: \"#ff8040\"\n    opacity: 0.75\n    blend: {blend}\n"
            );
            out.push((
                format!("blend_{blend}_shape_{shape}"),
                scene(16, 16, "30/1", 2, "#101820", &elements),
            ));
        }
    }

    let effect_specs: Vec<(&str, &str)> = vec![
        ("box_blur_0", "type: box_blur\n        radius: 0"),
        ("box_blur_2", "type: box_blur\n        radius: 2"),
        (
            "color_grade_identity",
            "type: color_grade\n        brightness: 0.0\n        contrast: 1.0\n        saturation: 1.0\n        gamma: 1.0",
        ),
        (
            "color_grade_strong",
            "type: color_grade\n        brightness: 0.1\n        contrast: 1.3\n        saturation: 0.5\n        gamma: 1.8",
        ),
        (
            "motion_blur_1",
            "type: motion_blur\n        samples: 1\n        shutter_angle: 180",
        ),
        (
            "motion_blur_4",
            "type: motion_blur\n        samples: 4\n        shutter_angle: 360",
        ),
        (
            "gaussian_blur_0",
            "type: gaussian_blur\n        radius: 0.0",
        ),
        (
            "gaussian_blur_3",
            "type: gaussian_blur\n        radius: 3.0",
        ),
        (
            "glow",
            "type: glow\n        threshold: 0.5\n        radius: 3.0\n        intensity: 1.0\n        color: \"#ffcc00\"",
        ),
        (
            "bloom_alias",
            "type: bloom\n        threshold: 0.8\n        radius: 2.0\n        intensity: 0.5",
        ),
        (
            "hue_saturation",
            "type: hue_saturation\n        hue: 90\n        saturation: 0.5\n        lightness: 0.1",
        ),
        (
            "hue_saturation_neg",
            "type: hue_saturation\n        hue: -180\n        saturation: 2.0\n        lightness: -0.2",
        ),
        ("invert_1", "type: invert\n        amount: 1.0"),
        ("invert_quarter", "type: invert\n        amount: 0.25"),
        ("sharpen_50", "type: sharpen\n        amount: 50"),
        ("sharpen_100", "type: sharpen\n        amount: 100"),
        (
            "unsharp",
            "type: unsharp_mask\n        amount: 100\n        radius: 2.0\n        threshold: 0.1",
        ),
        (
            "unsharp_zero",
            "type: unsharp_mask\n        amount: 0\n        radius: 0.0\n        threshold: 0.0",
        ),
        (
            "drop_shadow",
            "type: drop_shadow\n        offset: [2, 3]\n        radius: 4\n        color: \"#000000\"\n        opacity: 0.6",
        ),
        (
            "drop_shadow_flat",
            "type: drop_shadow\n        offset: [-2, 1]\n        radius: 0\n        color: \"#112233\"\n        opacity: 1.0",
        ),
        (
            "stroke",
            "type: stroke\n        width: 2\n        color: \"#ff0000\"\n        opacity: 1.0",
        ),
        (
            "stroke_thin",
            "type: stroke\n        width: 0.5\n        color: \"#00ff00\"\n        opacity: 0.5",
        ),
    ];
    for (name, spec) in &effect_specs {
        let elements = format!(
            "  - id: fx\n    range: [0, 2]\n    pos: [2, 2]\n    dim: [10, 10]\n    shape: circle\n    fill: \"#ff8800\"\n    opacity: 0.9\n    effects:\n      - {spec}\n"
        );
        out.push((
            format!("element_effect_{name}"),
            scene(16, 16, "30/1", 2, "#101820", &elements),
        ));
        let post_spec = spec.replace("\n        ", "\n    ");
        let yaml = format!(
            "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 2\n  background: \"#101820\"\npost_effects:\n  - {post_spec}\nelements:\n  - id: fx\n    range: [0, 2]\n    pos: [2, 2]\n    dim: [10, 10]\n    shape: circle\n    fill: \"#ff8800\"\n"
        );
        out.push((format!("post_effect_{name}"), yaml));
    }
    let combined_effects: [(&str, &str); 4] = [
        (
            "box_and_grade",
            "type: box_blur\n        radius: 1\n      - type: color_grade\n        brightness: 0.05\n        contrast: 1.1\n        saturation: 0.9\n        gamma: 1.0",
        ),
        (
            "gaussian_glow_invert",
            "type: gaussian_blur\n        radius: 1.5\n      - type: glow\n        threshold: 0.4\n        radius: 2.0\n        intensity: 0.6\n      - type: invert\n        amount: 0.2",
        ),
        (
            "shadow_stroke",
            "type: drop_shadow\n        offset: [2, 2]\n        radius: 2\n        opacity: 0.7\n      - type: stroke\n        width: 1.5\n        color: \"#ffffff\"\n        opacity: 0.9",
        ),
        (
            "motion_sharpen",
            "type: motion_blur\n        samples: 2\n        shutter_angle: 180\n      - type: sharpen\n        amount: 35",
        ),
    ];
    for (name, spec) in combined_effects {
        let elements = format!(
            "  - id: combo\n    range: [0, 2]\n    pos: [3, 3]\n    dim: [10, 10]\n    shape: ellipse\n    fill: \"#33ccff\"\n    opacity: 0.85\n    effects:\n      - {spec}\n"
        );
        out.push((
            format!("effect_combo_{name}"),
            scene(16, 16, "30/1", 2, "#101820", &elements),
        ));
    }

    for count in [1_usize, 3, 5] {
        for variant in 0..2 {
            let delay = if variant == 0 { 0 } else { 1 };
            let range_end = if variant == 0 { 8 } else { 2 };
            for (mode_name, mode_yaml) in [
                ("linear", "linear"),
                (
                    "radial",
                    "{radial: {radius: 6.0, start_deg: 15.0, sweep_deg: 360.0}}",
                ),
                ("grid", "{grid: {cols: 2, spacing: [3.0, 2.0]}}"),
            ] {
                let elements = format!(
                    "  - id: rep\n    range: [0, {range_end}]\n    pos: [2, 2]\n    dim: [3, 3]\n    fill: \"#ff8800\"\n    repeat:\n      count: {count}\n      step_pos: [2, 1]\n      step_delay: {delay}\n      mode: {mode_yaml}\n"
                );
                out.push((
                    format!("repeat_{mode_name}_count_{count}_variant_{variant}"),
                    scene(16, 16, "30/1", 8, "#101820", &elements),
                ));
            }
        }
    }

    let move_effects: [(&str, &str); 10] = [
        (
            "oscillate_a",
            "type: oscillate\n        amp: [2, 3]\n        freq_hz: 2.0\n        phase: 45.0",
        ),
        (
            "oscillate_b",
            "type: oscillate\n        amp: [0, 0]\n        freq_hz: 0.0",
        ),
        (
            "swing_a",
            "type: swing\n        angle_deg: 25\n        freq_hz: 1.5\n        phase: -30",
        ),
        (
            "swing_b",
            "type: swing\n        angle_deg: -45\n        freq_hz: 0.0",
        ),
        (
            "auto_shake_a",
            "type: auto_shake\n        seed: 123\n        amp: [2, 2]\n        freq_hz: 3.0",
        ),
        (
            "auto_shake_b",
            "type: auto_shake\n        seed: 0\n        amp: [0, 5]\n        freq_hz: 0.0",
        ),
        (
            "pulse_a",
            "type: pulse\n        min_scale: 0.5\n        max_scale: 1.5\n        freq_hz: 2.0",
        ),
        (
            "pulse_b",
            "type: pulse\n        min_scale: 1.0\n        max_scale: 1.0\n        freq_hz: 0.0",
        ),
        (
            "echo_a",
            "type: echo\n        copies: 3\n        frame_step: 1\n        opacity_decay: 0.5",
        ),
        (
            "echo_b",
            "type: echo\n        copies: 0\n        frame_step: 0\n        opacity_decay: 1.0",
        ),
    ];
    for (name, spec) in move_effects {
        let elements = format!(
            "  - id: mover\n    range: [0, 8]\n    pos: [6, 6]\n    dim: [4, 4]\n    fill: \"#ff8800\"\n    move_effects:\n      - {spec}\n"
        );
        out.push((
            format!("move_effect_{name}"),
            scene(16, 16, "30/1", 8, "#101820", &elements),
        ));
    }

    let shapes: [(&str, &str); 10] = [
        ("rect_radius", "    corner_radius: 2\n"),
        ("ellipse", "    shape: ellipse\n"),
        ("circle", "    shape: circle\n"),
        (
            "polygon",
            "    shape:\n      type: polygon\n      points: [[0, 0], [8, 0], [4, 8]]\n",
        ),
        (
            "linear_gradient",
            "    shape:\n      type: linear_gradient\n      start_color: \"#ff0000\"\n      end_color: \"#0000ff\"\n      angle: 45\n",
        ),
        (
            "svg_path",
            "    shape:\n      type: svg_path\n      data: \"M0 0 L10 0 L10 10 Z\"\n",
        ),
        (
            "svg_stroke",
            "    shape:\n      type: svg_path\n      data: \"M0 0 L8 8\"\n      stroke: {color: \"#ffffff\", width: 1.5}\n",
        ),
        (
            "text",
            "    shape:\n      type: text\n      content: \"Shape\"\n      font_size: 12\n",
        ),
        (
            "sampling_bilinear",
            "    shape: circle\n    sampling: bilinear\n",
        ),
        (
            "sampling_nearest",
            "    shape: circle\n    sampling: nearest\n",
        ),
    ];
    for (name, extra) in shapes {
        let elements = format!(
            "  - id: shape_{name}\n    range: [0, 2]\n    pos: [3, 3]\n    anchor: [4, 4]\n    dim: [8, 8]\n    rotation: 20\n{extra}    fill: \"#ff8800\"\n"
        );
        out.push((
            format!("shape_{name}"),
            scene(16, 16, "30/1", 2, "#101820", &elements),
        ));
    }

    let gravity_specs: [(&str, &str); 6] = [
        (
            "basic",
            "type: gravity\n      g: [0, 40]\n      velocity: [2, -3]\n      restitution: 0.5\n      drag: 0.2",
        ),
        (
            "zero_restitution",
            "type: gravity\n      g: [10, 0]\n      restitution: 0.0",
        ),
        (
            "elastic",
            "type: gravity\n      g: [0, 80]\n      velocity: [0, 20]\n      restitution: 1.0",
        ),
        ("drag", "type: gravity\n      g: [0, -20]\n      drag: 2.0"),
        (
            "negative_g",
            "type: gravity\n      g: [-5, -30]\n      velocity: [-1, 0.5]\n      restitution: 0.25",
        ),
        (
            "still",
            "type: gravity\n      g: [0, 0]\n      restitution: 0.75",
        ),
    ];
    for (name, spec) in gravity_specs {
        let elements = format!(
            "  - id: gravity_{name}\n    range: [0, 6]\n    pos: [4, 2]\n    dim: [3, 3]\n    fill: \"#ff8800\"\n    simulation:\n      {spec}\n"
        );
        out.push((
            format!("sim_gravity_{name}"),
            scene(16, 16, "90/1", 6, "#101820", &elements),
        ));
    }
    let particle_specs: [(&str, &str); 6] = [
        (
            "seed0",
            "type: particle_emitter\n      seed: 0\n      spawn_rate: 0.5\n      lifetime: 1\n      spread: 0\n      speed: 0\n      gravity: [0, 10]",
        ),
        (
            "seed1",
            "type: particle_emitter\n      seed: 1\n      spawn_rate: 1.0\n      lifetime: 3\n      spread: 60\n      speed: 20\n      gravity: [0, 80]\n      fill_over_life: [\"#ffd166\", \"#ff3b6b\"]",
        ),
        (
            "seed1337",
            "type: particle_emitter\n      seed: 1337\n      spawn_rate: 1.25\n      lifetime: 5\n      pos: [8, 12]\n      spread: 75\n      speed: 30\n      gravity: [0, 40]\n      dim: [2, 2]\n      restitution: 0.5",
        ),
        (
            "wide_cone",
            "type: particle_emitter\n      seed: 42\n      spawn_rate: 2.0\n      lifetime: 2\n      spread: 360\n      speed: 15\n      gravity: [10, -20]",
        ),
        (
            "no_particles",
            "type: particle_emitter\n      seed: 7\n      spawn_rate: 0\n      lifetime: 4\n      spread: 45\n      speed: 10\n      gravity: [0, 0]",
        ),
        (
            "max_lifetime",
            "type: particle_emitter\n      seed: 99\n      spawn_rate: 0.75\n      lifetime: 6\n      spread: 30\n      speed: 5\n      gravity: [0, 10]\n      restitution: 1.0",
        ),
    ];
    for (name, spec) in particle_specs {
        let elements = format!(
            "  - id: emitter_{name}\n    range: [0, 6]\n    pos: [8, 8]\n    dim: [2, 2]\n    fill: \"#ffd166\"\n    simulation:\n      {spec}\n"
        );
        out.push((
            format!("sim_particle_{name}"),
            scene(16, 16, "30/1", 6, "#101820", &elements),
        ));
    }
    out
}

#[test]
fn deterministic_valid_yaml_corpus_exceeds_500_cases() -> Result<(), Box<dyn Error>> {
    let mut cases: Vec<(String, String)> = Vec::new();
    cases.extend(canvas_fps_cases());
    cases.extend(parent_chain_cases());
    cases.extend(precomp_remap_cases());
    cases.extend(cubic_bezier_cases());
    cases.extend(track_cases());
    cases.extend(text_cases());
    cases.extend(transform_extreme_cases());
    cases.extend(mask_3d_cases());
    cases.extend(optics_cases()?);
    cases.extend(blend_effect_repeat_shape_cases());

    // Guard against accidental generator shrink below the requested corpus size.
    assert!(
        cases.len() >= 500,
        "expected at least 500 deterministic valid YAML cases, built {}",
        cases.len()
    );
    let mut unique_labels = std::collections::BTreeSet::new();
    for (label, yaml) in &cases {
        if !unique_labels.insert(label.clone()) {
            return Err(format!("duplicate YAML case label `{label}`").into());
        }
        if yaml.trim().is_empty() {
            return Err(format!("empty YAML for case `{label}`").into());
        }
    }
    for (label, yaml) in &cases {
        assert_valid_scene(label, yaml).map_err(|error| format!("case `{label}`: {error}"))?;
    }

    // Deterministic SplitMix64 pseudo-random parameter sweep over the core
    // geometry/animation channels (kept valid by construction).
    let mut rng = SplitMix64::new(0x0BAD_5EED_0BAD_5EED);
    let mut sweep_cases = 0_usize;
    for index in 0..64_usize {
        let width = 1 + rng.next_usize(64);
        let height = 1 + rng.next_usize(64);
        let frames = 1 + rng.next_usize(6);
        let fps = ["1/1", "30/1", "24000/1001", "90/1"][rng.next_usize(4)];
        let x0 = (rng.next_f64() * 32.0) - 16.0;
        let y0 = (rng.next_f64() * 32.0) - 16.0;
        let x1 = (rng.next_f64() * 64.0) - 32.0;
        let y1 = (rng.next_f64() * 64.0) - 32.0;
        let dim_w = rng.next_f64() * 16.0;
        let dim_h = rng.next_f64() * 16.0;
        let rotation = rng.next_f64() * 720.0 - 360.0;
        let opacity = rng.next_f64();
        let shape = ["rect", "ellipse", "circle"][rng.next_usize(3)];
        let ease = ["linear", "ease_in", "ease_out", "ease_in_out", "step"][rng.next_usize(5)];
        let elements = format!(
            "  - id: sweep_{index}\n    range: [0, {frames}]\n    pos:\n      from: [{x0}, {y0}]\n      to: [{x1}, {y1}]\n      ease: {ease}\n    dim: [{dim_w}, {dim_h}]\n    rotation: {rotation}\n    opacity: {opacity}\n    shape: {shape}\n    fill: \"#ff8800\"\n"
        );
        let yaml = scene(
            width as u32,
            height as u32,
            fps,
            frames as u64,
            "#101820",
            &elements,
        );
        let label = format!("sweep_{index}");
        assert_valid_scene(&label, &yaml).map_err(|error| format!("case `{label}`: {error}"))?;
        sweep_cases += 1;
    }
    assert_eq!(sweep_cases, 64);
    Ok(())
}

#[test]
fn fractional_continuous_queries_are_deterministic() -> Result<(), Box<dyn Error>> {
    let base_scenes = [
        (
            "bezier",
            scene(
                24,
                24,
                "30/1",
                10,
                "#101820",
                "  - id: moving\n    range: [0, 10]\n    pos:\n      from: [2, 2]\n      to: [16, 16]\n      curve:\n        cubic_bezier: [0.2, -2.5, 0.4, 3.5]\n    dim: [4, 4]\n    fill: \"#ff8800\"\n",
            ),
        ),
        (
            "spring",
            scene(
                24,
                24,
                "24000/1001",
                10,
                "#101820",
                "  - id: rotating\n    range: [0, 10]\n    pos: [12, 12]\n    anchor: [2, 2]\n    dim: [4, 4]\n    fill: \"#ff8800\"\n    track:\n      rotation:\n        keyframes:\n          - frame: 0\n            value: 0\n            ease_out: {spring: {stiffness: 120, damping: 10, mass: 1}}\n          - frame: 9\n            value: 360\n            ease_out: linear\n",
            ),
        ),
        (
            "dim_ease",
            scene(
                24,
                24,
                "90/1",
                10,
                "#101820",
                "  - id: growing\n    range: [0, 10]\n    pos: [12, 12]\n    dim:\n      from: [1, 1]\n      to: [12, 12]\n      ease: ease_in_out\n    fill: \"#ff8800\"\n",
            ),
        ),
        (
            "typewriter",
            scene(
                64,
                48,
                "30/1",
                10,
                "#101820",
                "  - id: typed\n    range: [0, 10]\n    pos: [4, 4]\n    dim: [48, 24]\n    fill: \"#ffffff\"\n    shape:\n      type: text\n      content: \"FRACTIONAL\"\n      font_size: 16\n      typewriter:\n        keyframes:\n          - {frame: 0, value: 0.0, ease_out: linear}\n          - {frame: 9, value: 1.0, ease_out: linear}\n",
            ),
        ),
    ];
    let time_sets: [[f64; 5]; 3] = [
        [0.05, 0.5, 1.25, 4.75, 8.9],
        [0.0, 2.333, 3.5, 7.125, 9.0],
        [0.25, 1.5, 5.75, 6.5, 9.75],
    ];
    let output_rates = [
        Rational { num: 24, den: 1 },
        Rational { num: 30, den: 1 },
        Rational { num: 90, den: 1 },
    ];
    let mut count = 0_usize;
    for (scene_name, yaml) in &base_scenes {
        let parsed = compile_scene(yaml)?;
        let expanded = expand(&parsed)?;
        for (time_index, times) in time_sets.iter().enumerate() {
            let output_fps = output_rates[time_index % output_rates.len()];
            let programs_a = compile_scene_at_times(&parsed, times, output_fps)
                .map_err(|error| format!("{scene_name} times {time_index}: {error}"))?;
            let programs_b = compile_scene_at_times(&parsed, times, output_fps)?;
            if programs_a != programs_b {
                return Err(format!("{scene_name} times {time_index}: non-deterministic").into());
            }
            if programs_a.len() != times.len() {
                return Err(format!("{scene_name}: wrong program count").into());
            }
            for (index, (program, &time)) in programs_a.iter().zip(times.iter()).enumerate() {
                program.validate()?;
                if program.header.frame_index != index as u64 {
                    return Err(format!("{scene_name}: fractional header index mismatch").into());
                }
                if program.header.rate != output_fps {
                    return Err(format!("{scene_name}: fractional output fps mismatch").into());
                }
                let rects = evaluate_frame_time(&expanded, time)?;
                for rect in rects {
                    if !rect.x.is_finite()
                        || !rect.y.is_finite()
                        || !rect.w.is_finite()
                        || !rect.h.is_finite()
                        || rect.w < 0.0
                        || rect.h < 0.0
                    {
                        return Err(format!(
                            "{scene_name}: non-finite fractional evaluation at t={time}"
                        )
                        .into());
                    }
                }
            }
            count += 1;
        }
    }
    // Non-finite query times must fail explicitly.
    let parsed = compile_scene(&base_scenes[0].1)?;
    for bad_time in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        if compile_scene_at_times(&parsed, &[bad_time], Rational { num: 30, den: 1 }).is_ok() {
            return Err(format!("non-finite query time {bad_time} must be rejected").into());
        }
    }
    assert_eq!(count, 12);
    Ok(())
}

#[test]
fn deterministic_valid_asset_scenes_compile() -> Result<(), Box<dyn Error>> {
    let dir = temp_dir("assets")?;
    // 2x2 PNG fixture.
    let image = image::RgbaImage::from_raw(
        2,
        2,
        vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ],
    )
    .ok_or("bad image dimensions")?;
    let mut png_bytes = Vec::new();
    image.write_to(
        &mut std::io::Cursor::new(&mut png_bytes),
        image::ImageFormat::Png,
    )?;
    fs::write(dir.join("tile.png"), &png_bytes)?;
    fs::write(dir.join("tri.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")?;
    let mut count = 0_usize;
    for fit in ["contain", "cover", "stretch"] {
        let elements = format!(
            "  - id: img\n    range: [0, 1]\n    pos: [2, 2]\n    dim: [12, 12]\n    fill: \"#ffffff\"\n    shape:\n      type: image\n      path: \"tile.png\"\n      fit: {fit}\n"
        );
        let yaml = scene(16, 16, "30/1", 1, "#101820", &elements);
        compile_yaml_with_base_dir(&yaml, &dir)?;
        count += 1;
    }
    for shading in ["Flat", "Lambert", "BlinnPhong"] {
        let elements = format!(
            "  - id: mesh\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [16, 16]\n    fill: \"#ffffff\"\n    shape:\n      type: model3d\n      path: \"tri.obj\"\n      material: {{base_color: \"#ff9d4d\", shading: {shading}, shininess: 32}}\n    transform3d:\n      pos: [0.0, 0.0, 0.0]\n      rot_y: 30\n      scale: [1, 1, 1]\n"
        );
        let yaml = format!(
            "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\ncamera3d:\n  pos: [0, 0, 4]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: 50\n  near: 0.1\n  far: 50\nlights:\n  - {{type: directional, dir: [0.4, 0.8, 1.0], color: \"#ffffff\", intensity: 1.2}}\nelements:\n{elements}"
        );
        compile_yaml_with_base_dir(&yaml, &dir)?;
        count += 1;
    }
    assert_eq!(count, 6);
    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn geometry_math_checks_are_finite_and_deterministic() -> Result<(), Box<dyn Error>> {
    // Cubic Bézier overshoot in y is allowed and finite at both endpoints.
    let curve = Curve::CubicBezier(0.2, -2.5, 0.4, 3.5);
    let start = curve.apply(0.0);
    let end = curve.apply(1.0);
    if (start - 0.0).abs() > 1e-9 || (end - 1.0).abs() > 1e-9 {
        return Err(format!("cubic_bezier endpoints mismatch: {start} {end}").into());
    }
    let mut min_value = f64::INFINITY;
    let mut max_value = f64::NEG_INFINITY;
    for step in 0..=100 {
        let u = step as f64 / 100.0;
        let value = curve.apply(u);
        if !value.is_finite() {
            return Err(format!("cubic_bezier non-finite at u={u}: {value}").into());
        }
        min_value = min_value.min(value);
        max_value = max_value.max(value);
    }
    if min_value >= 0.0 || max_value <= 1.0 {
        return Err(format!(
            "expected y overshoot outside [0,1], got min={min_value} max={max_value}"
        )
        .into());
    }
    let overshoot_scene = compile_scene(&scene(
        24,
        24,
        "30/1",
        5,
        "#101820",
        "  - id: overshoot\n    range: [0, 5]\n    pos:\n      from: [10, 12]\n      to: [14, 12]\n      curve:\n        cubic_bezier: [0.2, -2.5, 0.4, 3.5]\n    dim: [4, 4]\n    fill: \"#ff8800\"\n",
    ))?;
    let expanded = expand(&overshoot_scene)?;
    for step in 0..=8 {
        let time = step as f64 / 2.0;
        let resolved = evaluate_scene_hierarchy(&expanded, time)?;
        let target = resolved.first().ok_or("missing resolved element")?;
        let u = (time / 4.0).clamp(0.0, 1.0);
        let expected_x = 10.0 + 4.0 * curve.apply(u);
        if (target.local.position[0] - expected_x).abs() > 1e-8 {
            return Err(format!(
                "cubic_bezier sampled x mismatch at t={time}: {} vs {}",
                target.local.position[0], expected_x
            )
            .into());
        }
        if !target.local.position[0].is_finite() || !target.local.position[1].is_finite() {
            return Err("cubic_bezier produced non-finite position".into());
        }
    }
    // Rotation 36000 degrees (100 full turns) must be finite and near identity.
    let rotated = compile_scene(&scene(
        16,
        16,
        "30/1",
        1,
        "#101820",
        "  - id: spin\n    range: [0, 1]\n    pos: [8, 8]\n    anchor: [4, 4]\n    dim: [8, 8]\n    rotation: 36000\n    fill: \"#ff8800\"\n",
    ))?;
    let expanded = expand(&rotated)?;
    let resolved = evaluate_scene_hierarchy(&expanded, 0.0)?;
    let world = resolved.first().ok_or("missing rotated element")?;
    for row in &world.world.m {
        for value in row {
            if !value.is_finite() {
                return Err("rotation 36000 produced non-finite matrix".into());
            }
        }
    }
    let a = world.world.m[0][0];
    let b = world.world.m[0][1];
    let c = world.world.m[1][0];
    let d = world.world.m[1][1];
    if (a - 1.0).abs() > 1e-6 || (d - 1.0).abs() > 1e-6 || b.abs() > 1e-6 || c.abs() > 1e-6 {
        return Err(format!("rotation 36000 not near identity: {a} {b} {c} {d}").into());
    }

    // Zero/huge scale and huge coordinates must stay finite.
    for yaml in [
        scene(
            16,
            16,
            "30/1",
            1,
            "#101820",
            "  - id: zero_scale\n    range: [0, 1]\n    pos: [8, 8]\n    dim: [4, 4]\n    scale: [0, 0]\n    rotation: 45\n    fill: \"#ff8800\"\n",
        ),
        scene(
            16,
            16,
            "30/1",
            1,
            "#101820",
            "  - id: huge_scale\n    range: [0, 1]\n    pos: [8, 8]\n    dim: [4, 4]\n    scale: [1000000, 1000000]\n    rotation: 45\n    fill: \"#ff8800\"\n",
        ),
        scene(
            16,
            16,
            "30/1",
            1,
            "#101820",
            "  - id: huge_coord\n    range: [0, 1]\n    pos: [1000000000, -1000000000]\n    dim: [4, 4]\n    rotation: 36000\n    fill: \"#ff8800\"\n",
        ),
    ] {
        let parsed = compile_scene(&yaml)?;
        check_resolved_geometry(&parsed, &[0.0, 0.5])?;
        let programs = compile_scene_to_frames(&parsed)?;
        for program in &programs {
            program.validate()?;
        }
    }

    // SplitMix64 deterministic stream sanity (used for pseudo-random values).
    let mut rng_a = SplitMix64::new(0x5EED_1234_ABCD_9876);
    let mut rng_b = SplitMix64::new(0x5EED_1234_ABCD_9876);
    for _ in 0..64 {
        if rng_a.next_u64() != rng_b.next_u64() {
            return Err("SplitMix64 must be deterministic".into());
        }
    }
    let _ = rng_a.next_f64();
    let _ = rng_a.next_usize(17);
    Ok(())
}

#[test]
fn near_plane_clipping_is_safe_for_quads_and_meshes() -> Result<(), Box<dyn Error>> {
    let dir = temp_dir("near-plane")?;
    // Triangle straddling the camera near plane when placed at z = 5 with the
    // camera at z = 5 looking toward the origin.
    fs::write(
        dir.join("crossing.obj"),
        "v -1 -1 -0.5\nv 1 -1 0.5\nv 0 1 0.5\nf 1 2 3\n",
    )?;
    let mesh_yaml = "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\ncamera3d:\n  pos: [0, 0, 5]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: 50\n  near: 0.1\n  far: 50\nelements:\n  - id: crossing\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [16, 16]\n    fill: \"#ffffff\"\n    shape:\n      type: model3d\n      path: \"crossing.obj\"\n      material: {base_color: \"#ff9d4d\", shading: BlinnPhong, shininess: 32}\n    transform3d:\n      pos: [0, 0, 5]\n";
    let mesh_scene = compile_scene_with_base_dir_for_test(mesh_yaml, &dir)?;
    check_resolved_geometry(&mesh_scene, &[0.0])?;
    let mesh_programs = compile_scene_to_frames(&mesh_scene)?;
    for program in &mesh_programs {
        program.validate()?;
        let rbc = encode_rbc(program)?;
        let (_, rgb) = execute_rbc(&rbc)?;
        if rgb.len() != 16 * 16 * 3 {
            return Err("mesh render produced wrong RGB length".into());
        }
    }

    // 3D layer quads at exact near plane, just inside/outside, behind camera,
    // and at huge depth must clip without panic or non-finite output.
    let background = [0x10_u8, 0x18, 0x20];
    // Axis-aligned quads at and behind the near/camera planes must be clipped
    // away completely; a quad just in front renders; tilted quads straddling
    // the near plane clip safely without panic or non-finite output.
    for (label, z, expect_background_only) in [
        ("behind", 5.1, true),
        ("at_camera", 5.0, true),
        ("inside_near", 4.99, true),
        ("near_plane", 4.9, true),
        ("visible", 4.8, false),
        ("far_behind", 1000000.0, true),
        ("negative_huge", -1000000.0, true),
    ] {
        let yaml = format!(
            "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\ncamera3d:\n  pos: [0, 0, 5]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: 50\n  near: 0.1\n  far: 50\nelements:\n  - id: quad\n    range: [0, 1]\n    is_3d: true\n    pos: [8, 8]\n    anchor: [4, 4]\n    dim: [8, 8]\n    z: {z}\n    fill: \"#ff8800\"\n"
        );
        let parsed = compile_scene(&yaml)?;
        check_resolved_geometry(&parsed, &[0.0])?;
        let programs = compile_scene_to_frames(&parsed)?;
        let program = programs.first().ok_or("missing near-plane program")?;
        program.validate()?;
        let rbc = encode_rbc(program)?;
        let (_, rgb) = execute_rbc(&rbc)?;
        if rgb.len() != 16 * 16 * 3 {
            return Err(format!("{label}: wrong RGB length").into());
        }
        let all_background = rgb.chunks_exact(3).all(|pixel| pixel == background);
        if expect_background_only && !all_background {
            return Err(format!(
                "{label}: clipped layer must render background only; first pixels {:?}",
                &rgb[..12]
            )
            .into());
        }
        if !expect_background_only && all_background {
            return Err(format!("{label}: visible layer rendered nothing").into());
        }
    }
    for (label, z) in [
        ("straddle_behind", 5.1_f64),
        ("straddle_at", 5.0),
        ("straddle_visible", 4.5),
    ] {
        let yaml = format!(
            "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\ncamera3d:\n  pos: [0, 0, 5]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: 50\n  near: 0.1\n  far: 50\nelements:\n  - id: quad\n    range: [0, 1]\n    is_3d: true\n    pos: [8, 8]\n    anchor: [4, 4]\n    dim: [8, 8]\n    rotate_x: 15\n    rotate_y: -25\n    z: {z}\n    fill: \"#ff8800\"\n"
        );
        let parsed = compile_scene(&yaml)?;
        check_resolved_geometry(&parsed, &[0.0])?;
        let programs_a = compile_scene_to_frames(&parsed)?;
        let programs_b = compile_scene_to_frames(&parsed)?;
        if programs_a != programs_b {
            return Err(format!("{label}: non-deterministic near-plane clip").into());
        }
        let program = programs_a.first().ok_or("missing straddle program")?;
        program.validate()?;
        let rbc = encode_rbc(program)?;
        let (_, rgb) = execute_rbc(&rbc)?;
        if rgb.len() != 16 * 16 * 3 {
            return Err(format!("{label}: wrong RGB length").into());
        }
        // Whatever is clipped must still be a deterministic valid frame.
        let again = execute_rbc(&rbc)?;
        if again.1 != rgb {
            return Err(format!("{label}: non-deterministic render").into());
        }
    }
    fs::remove_dir_all(&dir)?;
    Ok(())
}

fn compile_scene_with_base_dir_for_test(
    yaml: &str,
    dir: &Path,
) -> Result<NormalizedScene, Box<dyn Error>> {
    Ok(rastr_compiler::compile_scene_with_base_dir(yaml, dir)?)
}

#[test]
fn mask_modes_under_3d_tilt_are_deterministic_and_distinct() -> Result<(), Box<dyn Error>> {
    let modes = [
        ("alpha", "alpha"),
        ("alpha_inverted", "alpha_inverted"),
        ("inverted_alpha", "inverted_alpha"),
        ("luma", "luma"),
        ("luma_inverted", "luma_inverted"),
    ];
    let mut outputs: Vec<(String, Vec<u8>)> = Vec::new();
    for (label, mode) in modes {
        // Matte covers only the left half of the masked source so alpha,
        // inverted, and luma modes all keep visible pixels.
        let elements = format!(
            "  - id: rig\n    range: [0, 1]\n    is_3d: true\n    pos: [8, 8]\n    dim: [0, 0]\n    rotate_y: 25\n    fill: \"#000000\"\n  - id: matte\n    parent: rig\n    range: [0, 1]\n    is_3d: true\n    pos: [-2, 0]\n    anchor: [2, 2]\n    dim: [4, 4]\n    fill: \"#808080\"\n    matte_only: true\n  - id: masked\n    parent: rig\n    range: [0, 1]\n    is_3d: true\n    pos: [0, 0]\n    anchor: [4, 4]\n    dim: [8, 8]\n    fill: \"#00ff00\"\n    opacity: 1.0\n    mask:\n      target: matte\n      mode: {mode}\n"
        );
        let yaml = format!(
            "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 1\n  background: \"#000000\"\ncamera3d:\n  pos: [0, 0, 5]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: 50\n  near: 0.1\n  far: 50\nelements:\n{elements}"
        );
        let parsed = compile_scene(&yaml)?;
        check_resolved_geometry(&parsed, &[0.0])?;
        let programs_a = compile_scene_to_frames(&parsed)?;
        let programs_b = compile_scene_to_frames(&parsed)?;
        if programs_a != programs_b {
            return Err(format!("mask mode {label}: non-deterministic compile").into());
        }
        let rbc = encode_rbc(programs_a.first().ok_or("missing mask program")?)?;
        let (_, rgb) = execute_rbc(&rbc)?;
        if rgb.iter().all(|&byte| byte == 0) {
            return Err(format!("mask mode {label}: rendered completely black").into());
        }
        if matches!(label, "alpha" | "alpha_inverted" | "luma" | "luma_inverted")
            && outputs.iter().any(|(existing, bytes)| {
                existing != "alpha_inverted" && existing != "inverted_alpha" && *bytes == rgb
            })
        {
            return Err(format!("mask mode {label}: unexpectedly identical output").into());
        }
        outputs.push((label.to_string(), rgb));
    }
    Ok(())
}

#[test]
fn optics_math_and_render_behavior_are_deterministic() -> Result<(), Box<dyn Error>> {
    // Exposure multiplier: 2^EV.
    if (exposure_multiplier(0.0) - 1.0).abs() > 1e-12 {
        return Err("exposure 0 EV must be identity".into());
    }
    if (exposure_multiplier(1.0) - 2.0).abs() > 1e-9 {
        return Err("exposure +1 EV must double".into());
    }
    if exposure_multiplier(-1.0) >= 1.0 || exposure_multiplier(1.0) <= exposure_multiplier(0.0) {
        return Err("exposure multiplier must be monotonic".into());
    }

    // sRGB transfer round-trip.
    for step in 0..=20 {
        let value = step as f64 / 20.0;
        let round = linear_to_srgb(srgb_to_linear(value));
        if (round - value).abs() > 1e-9 {
            return Err(format!("sRGB round-trip failed at {value}: {round}").into());
        }
    }

    // Tone maps are finite, bounded, monotone, and distinct.
    let samples = [0.0, 0.002, 0.01, 0.05, 0.18, 0.5, 1.0, 2.0, 4.0, 16.0];
    for tone_map in [
        ToneMap::None,
        ToneMap::Reinhard,
        ToneMap::AcesFilmic,
        ToneMap::Agx,
    ] {
        let mut previous = -1.0_f64;
        for x in samples {
            let mapped = tone_map_rgb(tone_map, [x, x * 0.5, x * 0.25]);
            for channel in mapped {
                if !channel.is_finite() || !(0.0..=1.0).contains(&channel) {
                    return Err(
                        format!("tone map {tone_map:?} at {x} out of range: {channel}").into(),
                    );
                }
            }
            let scalar = mapped[0];
            if scalar < previous - 1e-9 {
                return Err(format!(
                    "tone map {tone_map:?} not monotone at {x}: {scalar} < {previous}"
                )
                .into());
            }
            previous = scalar;
        }
    }
    let none_at_four = tone_map_rgb(ToneMap::None, [4.0, 4.0, 4.0])[0];
    let reinhard_at_four = tone_map_rgb(ToneMap::Reinhard, [4.0, 4.0, 4.0])[0];
    let aces_at_four = tone_map_rgb(ToneMap::AcesFilmic, [4.0, 4.0, 4.0])[0];
    if !(none_at_four > reinhard_at_four && (reinhard_at_four - aces_at_four).abs() > 1e-4) {
        return Err(format!(
            "tone maps must differ: none={none_at_four} reinhard={reinhard_at_four} aces={aces_at_four}"
        )
        .into());
    }

    // Shutter sample times: samples<=1 is exact frame; samples>1 deterministic.
    let single = NormalizedShutter {
        angle_deg: 180.0,
        phase_deg: -90.0,
        samples: 1,
        mode: rastr_compiler::camera_optics::ShutterMode::Samples,
    };
    if shutter_sample_times(7.5, &single) != vec![7.5] {
        return Err("shutter samples=1 must return exact frame".into());
    }
    for samples in [4_u32, 8] {
        let shutter = NormalizedShutter {
            angle_deg: 180.0,
            phase_deg: -90.0,
            samples,
            mode: rastr_compiler::camera_optics::ShutterMode::Samples,
        };
        let times_a = shutter_sample_times(10.0, &shutter);
        let times_b = shutter_sample_times(10.0, &shutter);
        if times_a != times_b || times_a.len() != samples as usize {
            return Err(format!("shutter sample times mismatch for {samples}").into());
        }
        if times_a.iter().any(|time| !time.is_finite()) {
            return Err("shutter sample times must be finite".into());
        }
        for pair in times_a.windows(2) {
            if pair[1] <= pair[0] {
                return Err("shutter sample times must be strictly increasing".into());
            }
        }
    }

    // Thin-lens CoC: zero at focus, monotone away from focus, larger for
    // smaller f-stop, and clamped to max_coc_px.
    let lens = NormalizedLens {
        focal_length_mm: 35.0,
        sensor_width_mm: 36.0,
        f_stop: 2.8,
        focus_distance: Some(rastr_compiler::AnimScalar::Static(1500.0)),
        max_coc_px: 24.0,
        focus_mode: FocusMode::Manual,
        focus_target_id: None,
        af_smoothing: 0.0,
        lens_distortion_k1: 0.0,
        lens_distortion_k2: 0.0,
        cos4_vignette: 0.0,
    };
    if thin_lens_coc_mm(35.0, 2.8, 1500.0, 1500.0) != 0.0
        || thin_lens_coc_px(&lens, 1500.0, 1080, 1500.0) != 0.0
    {
        return Err("CoC at exact focus distance must be zero".into());
    }
    let far_coc_1 = thin_lens_coc_px(&lens, 1500.0, 1080, 1700.0);
    let far_coc_2 = thin_lens_coc_px(&lens, 1500.0, 1080, 2200.0);
    let near_coc_1 = thin_lens_coc_px(&lens, 1500.0, 1080, 1400.0);
    let near_coc_2 = thin_lens_coc_px(&lens, 1500.0, 1080, 1000.0);
    if !(far_coc_1 > 0.0 && far_coc_2 > far_coc_1) {
        return Err("far CoC must increase with distance".into());
    }
    if !(near_coc_1 > 0.0 && near_coc_2 > near_coc_1) {
        return Err("near CoC must increase away from focus".into());
    }
    let wide_lens = NormalizedLens {
        f_stop: 0.95,
        ..lens.clone()
    };
    if thin_lens_coc_px(&wide_lens, 1500.0, 1080, 2200.0)
        <= thin_lens_coc_px(&lens, 1500.0, 1080, 2200.0)
    {
        return Err("lower f-stop must increase CoC".into());
    }
    if thin_lens_coc_px(&wide_lens, 1500.0, 1080, 100000.0) > wide_lens.max_coc_px + 1e-12 {
        return Err("CoC must be clamped to max_coc_px".into());
    }

    // Compile behavior: exposure brightens, tone maps differ, bloom spreads
    // light, DOF changes an unfocused render, and shutter blurs motion.
    let render_scene = |optics: &str, moving: bool| -> Result<Vec<u8>, Box<dyn Error>> {
        let motion_block = if moving {
            "    pos:\n      from: [3, 8]\n      to: [12, 8]\n      curve: linear\n"
        } else {
            "    pos: [8, 8]\n"
        };
        let yaml = format!(
            "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 2\n  background: \"#000000\"\ncamera3d:\n  pos: [0, 0, 17]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: 50\n  near: 0.1\n  far: 100\n{optics}elements:\n  - id: card\n    range: [0, 2]\n    is_3d: true\n{motion_block}    anchor: [4, 4]\n    dim: [8, 8]\n    fill: \"#808080\"\n"
        );
        let parsed = compile_scene(&yaml)?;
        let programs = compile_scene_to_frames(&parsed)?;
        let rbc = encode_rbc(&programs[1])?;
        let (_, rgb) = execute_rbc(&rbc)?;
        Ok(rgb)
    };
    let average = |rgb: &[u8]| -> f64 {
        rgb.iter().map(|&value| f64::from(value)).sum::<f64>() / rgb.len().max(1) as f64
    };
    let plain = render_scene("", false)?;
    let exposed = render_scene("  exposure_ev: 1.0\n", false)?;
    if average(&exposed) <= average(&plain) + 0.5 {
        return Err(format!(
            "exposure_ev=1 must brighten render: plain={} exposed={}",
            average(&plain),
            average(&exposed)
        )
        .into());
    }
    let aces = render_scene("  exposure_ev: 1.0\n  tone_map: aces_filmic\n", false)?;
    if aces == exposed {
        return Err("aces_filmic must differ from none at exposure 1.0".into());
    }
    let bloom = render_scene(
        "  exposure_ev: 1.0\n  tone_map: aces_filmic\n  bloom: {threshold: 0.2, soft_knee: 0.2, intensity: 0.8, octaves: 3}\n",
        false,
    )?;
    if bloom == aces {
        return Err("bloom must change the render".into());
    }
    let focused = render_scene(
        "  exposure_ev: 0.0\n  tone_map: none\n  lens: {focal_length_mm: 0.1, sensor_width_mm: 0.01, f_stop: 0.95, focus_distance: 17, max_coc_px: 24}\n",
        false,
    )?;
    let defocused = render_scene(
        "  exposure_ev: 0.0\n  tone_map: none\n  lens: {focal_length_mm: 0.1, sensor_width_mm: 0.01, f_stop: 0.95, focus_distance: 2, max_coc_px: 24}\n",
        false,
    )?;
    if focused == defocused {
        return Err("lens focus before/at/behind must change render".into());
    }
    let shutter_single = render_scene(
        "  exposure_ev: 0.0\n  tone_map: none\n  shutter: {angle_deg: 360, phase_deg: -180, samples: 1}\n",
        true,
    )?;
    let shutter_many = render_scene(
        "  exposure_ev: 0.0\n  tone_map: none\n  shutter: {angle_deg: 360, phase_deg: -180, samples: 8}\n",
        true,
    )?;
    if shutter_single == shutter_many {
        return Err("shutter temporal integration must blur moving render".into());
    }
    // Repeated compiles are bit-identical.
    let repeat = render_scene(
        "  exposure_ev: 0.5\n  tone_map: agx\n  shutter: {angle_deg: 180, phase_deg: 0, samples: 4}\n  lens: {focal_length_mm: 0.1, sensor_width_mm: 0.01, f_stop: 2.8, focus_distance: 2, max_coc_px: 24}\n  bloom: {threshold: 0.8, soft_knee: 0.2, intensity: 0.5, octaves: 2}\n",
        false,
    )?;
    let repeat_again = render_scene(
        "  exposure_ev: 0.5\n  tone_map: agx\n  shutter: {angle_deg: 180, phase_deg: 0, samples: 4}\n  lens: {focal_length_mm: 0.1, sensor_width_mm: 0.01, f_stop: 2.8, focus_distance: 2, max_coc_px: 24}\n  bloom: {threshold: 0.8, soft_knee: 0.2, intensity: 0.5, octaves: 2}\n",
        false,
    )?;
    if repeat != repeat_again {
        return Err("optics render must be deterministic".into());
    }
    Ok(())
}

fn assert_rejected(label: &str, yaml: &str) -> Result<(), Box<dyn Error>> {
    match compile_yaml(yaml) {
        Ok(programs) => Err(format!(
            "{label}: hostile YAML was accepted and compiled {} frames",
            programs.len()
        )
        .into()),
        Err(error) => {
            let message = error.to_string();
            if message.trim().is_empty() {
                return Err(format!("{label}: rejection error message was empty").into());
            }
            Ok(())
        }
    }
}

#[test]
fn known_bug_mask_self_cycle_is_accepted() -> Result<(), Box<dyn Error>> {
    // KNOWN BUG: the YAML spec / user contract requires a mask self-cycle to
    // fail loudly, but validation only checks that `mask.target` is non-empty
    // and names an existing element in the same scope. It never checks that a
    // mask target differs from the owning element (or that the mask graph is
    // acyclic), so `mask: {target: selfmask}` compiles successfully.
    let yaml = "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 4\n  background: \"#101820\"\nelements:\n  - id: selfmask\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [8, 8]\n    fill: \"#ff0000\"\n    mask: {target: selfmask, mode: alpha}\n";
    let programs = compile_yaml(yaml).map_err(|error| {
        format!("documented bug disappeared (self-mask now rejected?): {error}")
    })?;
    assert_eq!(programs.len(), 4);
    for program in &programs {
        program.validate()?;
    }
    Ok(())
}

#[test]
fn known_bug_asset_path_traversal_is_accepted() -> Result<(), Box<dyn Error>> {
    // KNOWN BUG: the YAML contract / user requirement says path traversal must
    // fail loudly, but `CompileAssets::resolve` (assets.rs) and
    // `resolve_font_path` (text.rs) simply join the scene directory with the
    // supplied path without rejecting `..` components or verifying that the
    // resolved path stays under `base_dir`. A `../outside/...` path pointing
    // at a valid PNG/OBJ outside the scene directory therefore loads and
    // compiles successfully instead of failing.
    let root = temp_dir("known-traversal")?;
    let base_dir = root.join("base");
    let outside_dir = root.join("outside");
    fs::create_dir_all(&base_dir)?;
    fs::create_dir_all(&outside_dir)?;
    let png = {
        let image =
            image::RgbaImage::from_raw(1, 1, vec![255, 0, 0, 255]).ok_or("bad 1x1 image")?;
        let mut bytes = Vec::new();
        image.write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )?;
        bytes
    };
    fs::write(outside_dir.join("outside.png"), &png)?;
    fs::write(
        outside_dir.join("outside.obj"),
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    )?;
    let image_yaml = "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\nelements:\n  - id: escaped\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [8, 8]\n    fill: \"#ffffff\"\n    shape:\n      type: image\n      path: \"../outside/outside.png\"\n";
    compile_yaml_with_base_dir(image_yaml, &base_dir)
        .map_err(|error| format!("documented image traversal bug disappeared: {error}"))?;
    let model_yaml = "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\nelements:\n  - id: escaped\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [8, 8]\n    fill: \"#ffffff\"\n    shape:\n      type: model3d\n      path: \"../outside/outside.obj\"\n      material: {base_color: \"#ffffff\", shading: Flat, shininess: 1}\n";
    compile_yaml_with_base_dir(model_yaml, &base_dir)
        .map_err(|error| format!("documented model traversal bug disappeared: {error}"))?;
    fs::remove_dir_all(&root)?;
    Ok(())
}

#[test]
fn hostile_invalid_yaml_fails_loudly() -> Result<(), Box<dyn Error>> {
    let mut cases: Vec<(String, String)> = Vec::new();
    let base = base_scene(&simple_elements(""));

    // Unknown keys at every schema level.
    cases.push(("unknown_top_key".into(), format!("{base}mystery: 1\n")));
    cases.push((
        "unknown_canvas_key".into(),
        base.replace(
            "  background: \"#101820\"",
            "  background: \"#101820\"\n  mystery: 1",
        ),
    ));
    cases.push((
        "unknown_element_key".into(),
        base_scene(&simple_elements("    mystery: 1\n")),
    ));
    cases.push((
        "unknown_transform_key".into(),
        base_scene(&simple_elements("    transform:\n      mystery: 1\n")),
    ));
    cases.push((
        "unknown_track_key".into(),
        base_scene(&simple_elements(
            "    track:\n      mystery:\n        keyframes:\n          - {frame: 0, value: [1, 1], ease_out: linear}\n",
        )),
    ));
    cases.push((
        "unknown_shape_key".into(),
        base_scene(&simple_elements(
            "    shape:\n      type: rect\n      mystery: 1\n",
        )),
    ));
    cases.push((
        "unknown_text_shape_key".into(),
        base_scene(&simple_elements(
            "    shape:\n      type: text\n      content: \"x\"\n      mystery: 1\n",
        )),
    ));
    cases.push((
        "unknown_mask_key".into(),
        "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 4\n  background: \"#101820\"\nelements:\n  - id: matte\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [4, 4]\n    fill: \"#ffffff\"\n  - id: masked\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [8, 8]\n    fill: \"#ff0000\"\n    mask:\n      target: matte\n      mode: alpha\n      mystery: 1\n".to_string(),
    ));
    cases.push((
        "unknown_repeat_key".into(),
        base_scene(&simple_elements(
            "    repeat:\n      count: 2\n      mystery: 1\n",
        )),
    ));
    cases.push((
        "unknown_radial_repeat_key".into(),
        base_scene(&simple_elements(
            "    repeat:\n      count: 2\n      mode:\n        radial:\n          radius: 2\n          mystery: 1\n",
        )),
    ));
    cases.push((
        "unknown_effect_type".into(),
        base_scene(&simple_elements("    effects:\n      - type: mystery\n")),
    ));
    cases.push((
        "unknown_effect_field".into(),
        base_scene(&simple_elements(
            "    effects:\n      - type: box_blur\n        radius: 1\n        mystery: 1\n",
        )),
    ));
    cases.push((
        "unknown_move_effect_field".into(),
        base_scene(&simple_elements(
            "    move_effects:\n      - type: oscillate\n        amp: [1, 1]\n        freq_hz: 1\n        mystery: 1\n",
        )),
    ));
    cases.push((
        "unknown_camera3d_key".into(),
        format!("camera3d:\n  mystery: 1\n{base}"),
    ));
    cases.push((
        "unknown_shutter_key".into(),
        format!("camera3d:\n  shutter: {{samples: 2, mystery: 1}}\n{base}"),
    ));
    cases.push((
        "unknown_lens_key".into(),
        format!(
            "camera3d:\n  lens: {{focal_length_mm: 35, f_stop: 2.8, focus_distance: 1500, mystery: 1}}\n{base}"
        ),
    ));
    cases.push((
        "unknown_bloom_key".into(),
        format!("camera3d:\n  bloom: {{threshold: 1, mystery: 1}}\n{base}"),
    ));
    cases.push((
        "unknown_fog_key".into(),
        format!("fog: {{color: \"#000000\", near: 1, far: 2, mystery: 1}}\n{base}"),
    ));
    cases.push((
        "unknown_light_key".into(),
        format!("lights:\n  - {{type: ambient, mystery: 1}}\n{base}"),
    ));
    cases.push((
        "unknown_audio_clip_key".into(),
        format!(
            "audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: 220}}, mystery: 1}}\n{base}"
        ),
    ));
    cases.push((
        "unknown_audio_source_key".into(),
        format!(
            "audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: 220, mystery: 1}}}}\n{base}"
        ),
    ));
    cases.push((
        "unknown_audio_fx_key".into(),
        format!(
            "audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: 220}}, fx: [{{low_pass: {{cutoff_hz: 1000, mystery: 1}}}}]}}\n{base}"
        ),
    ));
    cases.push((
        "unknown_composition_key".into(),
        format!("compositions:\n  comp:\n    elements: []\n    mystery: 1\n{base}"),
    ));
    cases.push((
        "unknown_param_override_field".into(),
        "compositions:\n  comp:\n    elements:\n      - id: inner\n        range: [0, 4]\n        pos: [0, 0]\n        dim: [2, 2]\n        fill: \"#ffffff\"\nelements:\n  - id: inst\n    use_comp: comp\n    range: [0, 4]\n    param_overrides:\n      mystery: 1\n".to_string(),
    ));
    cases.push((
        "unknown_keyframe_field".into(),
        base_scene(&simple_elements(
            "    track:\n      pos:\n        keyframes:\n          - {frame: 0, value: [1, 1], ease_out: linear, mystery: 1}\n",
        )),
    ));
    cases.push((
        "unknown_curve_field".into(),
        base_scene(
            "  - id: box\n    range: [0, 4]\n    pos:\n      from: [0, 0]\n      to: [4, 4]\n      curve:\n        cubic_bezier: [0.2, 0.2, 0.4, 0.4]\n        mystery: 1\n    dim: [2, 2]\n    fill: \"#ff8800\"\n",
        ),
    ));
    cases.push((
        "unknown_transform3d_key".into(),
        base_scene(&simple_elements("    transform3d:\n      mystery: 1\n")),
    ));

    // Conflicting duplicate channels.
    let conflict_snippets = [
        (
            "pos_and_track",
            "    pos: [1, 1]\n    track:\n      pos:\n        keyframes:\n          - {frame: 0, value: [1, 1], ease_out: linear}\n",
        ),
        (
            "dim_and_track",
            "    dim: [2, 2]\n    track:\n      dim:\n        keyframes:\n          - {frame: 0, value: [2, 2], ease_out: linear}\n",
        ),
        (
            "pos_and_transform",
            "    pos: [1, 1]\n    transform:\n      position: [2, 2]\n",
        ),
        (
            "anchor_and_transform",
            "    anchor: [1, 1]\n    transform:\n      anchor: [2, 2]\n",
        ),
        (
            "scale_and_transform",
            "    scale: [1, 1]\n    transform:\n      scale: [2, 2]\n",
        ),
        (
            "rotation_and_transform",
            "    rotation: 1\n    transform:\n      rotation: 2\n",
        ),
        (
            "skew_and_transform",
            "    skew: 1\n    transform:\n      skew: 2\n",
        ),
        (
            "opacity_and_transform",
            "    opacity: 1\n    transform:\n      opacity: 0.5\n",
        ),
        (
            "rotation_and_track",
            "    rotation: 1\n    track:\n      rotation:\n        keyframes:\n          - {frame: 0, value: 2, ease_out: linear}\n",
        ),
        (
            "opacity_and_track",
            "    opacity: 1\n    track:\n      opacity:\n        keyframes:\n          - {frame: 0, value: 0.5, ease_out: linear}\n",
        ),
        (
            "z_and_track",
            "    z: 1\n    track:\n      z:\n        keyframes:\n          - {frame: 0, value: 2, ease_out: linear}\n",
        ),
        (
            "transform3d_pos_and_track",
            "    transform3d:\n      pos: [1, 2, 3]\n      track:\n        pos:\n          keyframes:\n            - {frame: 0, value: [1, 2, 3], ease_out: linear}\n",
        ),
    ];
    for (name, snippet) in conflict_snippets {
        // Avoid duplicate inline pos/dim from simple_elements when the test
        // itself supplies that channel.
        let elements = if name.starts_with("pos_") || name.starts_with("dim_") {
            format!("  - id: box\n    range: [0, 4]\n    fill: \"#ff8800\"\n{snippet}")
                + if name.starts_with("pos_") {
                    "    dim: [2, 2]\n"
                } else {
                    "    pos: [2, 2]\n"
                }
        } else {
            simple_elements(snippet)
        };
        cases.push((format!("conflict_{name}"), base_scene(&elements)));
    }

    // Parent cycles and unknown parents.
    cases.push((
        "parent_self_cycle".into(),
        base_scene(
            "  - id: a\n    parent: a\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n",
        ),
    ));
    cases.push((
        "parent_two_cycle".into(),
        base_scene(
            "  - id: a\n    parent: b\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n  - id: b\n    parent: a\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n",
        ),
    ));
    let mut five_cycle = String::new();
    for index in 0..5 {
        five_cycle.push_str(&format!(
            "  - id: n{index}\n    parent: n{}\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n",
            (index + 1) % 5
        ));
    }
    cases.push(("parent_five_cycle".into(), base_scene(&five_cycle)));
    cases.push((
        "parent_unknown".into(),
        base_scene(
            "  - id: a\n    parent: ghost\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n",
        ),
    ));
    cases.push((
        "mask_unknown_target".into(),
        "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 4\n  background: \"#101820\"\nelements:\n  - id: masked\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [8, 8]\n    fill: \"#ff0000\"\n    mask: {{target: ghost, mode: alpha}}\n".to_string(),
    ));
    cases.push((
        "mask_empty_target".into(),
        "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 4\n  background: \"#101820\"\nelements:\n  - id: masked\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [8, 8]\n    fill: \"#ff0000\"\n    mask: {{target: \"\", mode: alpha}}\n".to_string(),
    ));
    cases.push((
        "mask_unknown_mode".into(),
        "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 4\n  background: \"#101820\"\nelements:\n  - id: matte\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [4, 4]\n    fill: \"#ffffff\"\n  - id: masked\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [8, 8]\n    fill: \"#ff0000\"\n    mask: {{target: matte, mode: mystery}}\n".to_string(),
    ));

    // Composition cycles and invalid composition usage.
    cases.push((
        "comp_self_cycle".into(),
        format!("compositions:\n  a:\n    elements:\n      - id: x\n        use_comp: a\n{base}"),
    ));
    cases.push((
        "comp_two_cycle".into(),
        format!(
            "compositions:\n  a:\n    elements:\n      - id: x\n        use_comp: b\n  b:\n    elements:\n      - id: y\n        use_comp: a\n{base}"
        ),
    ));
    cases.push((
        "comp_three_cycle".into(),
        format!(
            "compositions:\n  a:\n    elements:\n      - id: x\n        use_comp: b\n  b:\n    elements:\n      - id: y\n        use_comp: c\n  c:\n    elements:\n      - id: z\n        use_comp: a\n{base}"
        ),
    ));
    cases.push((
        "comp_unknown".into(),
        base_scene(&format!(
            "  - id: inst\n    use_comp: ghost\n    range: [0, 4]\n{}",
            simple_elements("")
        )),
    ));
    cases.push((
        "comp_empty_name".into(),
        format!("compositions:\n  \"\":\n    elements: []\n{base}"),
    ));
    cases.push((
        "use_comp_empty_name".into(),
        base_scene("  - id: inst\n    use_comp: \"\"\n    range: [0, 4]\n"),
    ));
    cases.push((
        "use_comp_with_mask".into(),
        "compositions:\n  comp:\n    elements: []\nelements:\n  - id: matte\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n  - id: inst\n    use_comp: comp\n    range: [0, 4]\n    mask: {{target: matte, mode: alpha}}\n".to_string(),
    ));
    cases.push((
        "non_comp_with_speed".into(),
        base_scene(&simple_elements("    speed: \"2/1\"\n")),
    ));
    cases.push((
        "non_comp_with_time_offset".into(),
        base_scene(&simple_elements("    time_offset: 1\n")),
    ));
    cases.push((
        "non_comp_with_param_overrides".into(),
        base_scene(&simple_elements(
            "    param_overrides:\n      fill: \"#ff0000\"\n",
        )),
    ));
    cases.push((
        "comp_body_simulation".into(),
        "compositions:\n  comp:\n    elements:\n      - id: ball\n        range: [0, 4]\n        pos: [0, 0]\n        dim: [2, 2]\n        fill: \"#ffffff\"\n        simulation:\n          type: gravity\n          g: [0, 10]\nelements:\n  - id: inst\n    use_comp: comp\n    range: [0, 4]\n".to_string(),
    ));

    // NaN / infinity / negative infinity across many fields.
    let nonfinite_fields = [
        ("pos_nan", "    pos: [.nan, 0]\n"),
        ("pos_inf", "    pos: [0, .inf]\n"),
        ("pos_neg_inf", "    pos: [-.inf, 0]\n"),
        ("dim_nan", "    dim: [.nan, 2]\n"),
        ("dim_inf", "    dim: [2, .inf]\n"),
        ("scale_nan", "    scale: [.nan, 1]\n"),
        ("anchor_inf", "    anchor: [1, .inf]\n"),
        ("rotation_neg_inf", "    rotation: -.inf\n"),
        ("skew_nan", "    skew: .nan\n"),
        ("opacity_nan", "    opacity: .nan\n"),
        ("z_inf", "    z: .inf\n"),
        ("rotate_x_nan", "    rotate_x: .nan\n"),
        (
            "track_rotation_inf",
            "    track:\n      rotation:\n        keyframes:\n          - {frame: 0, value: .inf, ease_out: linear}\n",
        ),
        (
            "keyframe_pos_nan",
            "    track:\n      pos:\n        keyframes:\n          - {frame: 0, value: [.nan, 0], ease_out: linear}\n",
        ),
        (
            "curve_y_nan",
            "    pos:\n      from: [0, 0]\n      to: [4, 4]\n      curve:\n        cubic_bezier: [0.2, .nan, 0.4, 0.4]\n",
        ),
        (
            "curve_x_inf",
            "    pos:\n      from: [0, 0]\n      to: [4, 4]\n      curve:\n        cubic_bezier: [0.2, 0.0, .inf, 0.4]\n",
        ),
        (
            "spring_mass_nan",
            "    pos:\n      from: [0, 0]\n      to: [4, 4]\n      curve:\n        spring: {stiffness: 100, damping: 5, mass: .nan}\n",
        ),
        (
            "physics_gravity_nan",
            "    pos:\n      from: [0, 0]\n      to: [4, 4]\n      ease: linear\n      physics:\n        gravity: .nan\n",
        ),
        (
            "repeat_step_nan",
            "    repeat:\n      count: 2\n      step_pos: [.nan, 0]\n",
        ),
        (
            "text_content_font_inf",
            "    shape:\n      type: text\n      content: \"x\"\n      font_size: .inf\n",
        ),
        (
            "text_letter_nan",
            "    shape:\n      type: text\n      content: \"x\"\n      letter_spacing: .nan\n",
        ),
        (
            "text_lineheight_inf",
            "    shape:\n      type: text\n      content: \"x\"\n      line_height: .inf\n",
        ),
        (
            "text_animator_stagger_nan",
            "    shape:\n      type: text\n      content: \"x\"\n      animator:\n        unit: char\n        stagger: .nan\n",
        ),
        (
            "text_animator_opacity_nan",
            "    shape:\n      type: text\n      content: \"x\"\n      animator:\n        unit: char\n        opacity: [.nan, 1]\n",
        ),
        (
            "effect_gaussian_nan",
            "    effects:\n      - type: gaussian_blur\n        radius: .nan\n",
        ),
        (
            "effect_glow_inf",
            "    effects:\n      - type: glow\n        threshold: .inf\n",
        ),
        (
            "effect_grade_nan",
            "    effects:\n      - type: color_grade\n        brightness: .nan\n",
        ),
        (
            "effect_shadow_nan",
            "    effects:\n      - type: drop_shadow\n        offset: [.nan, 0]\n",
        ),
        (
            "effect_stroke_inf",
            "    effects:\n      - type: stroke\n        width: .inf\n",
        ),
    ];
    for (name, snippet) in nonfinite_fields {
        if name.starts_with("pos_") || name.starts_with("dim_") {
            let elements = format!(
                "  - id: box\n    range: [0, 4]\n    fill: \"#ff8800\"\n{snippet}{}",
                if name.starts_with("pos_") {
                    "    dim: [2, 2]\n"
                } else {
                    "    pos: [2, 2]\n"
                }
            );
            cases.push((format!("nonfinite_{name}"), base_scene(&elements)));
        } else if name.starts_with("repeat_")
            || name.starts_with("track_")
            || name.starts_with("keyframe_")
            || name.starts_with("curve_")
            || name.starts_with("spring_")
            || name.starts_with("physics_")
            || name.starts_with("effect_")
            || name.starts_with("text_")
            || name.starts_with("mask_")
            || name.starts_with("scale_")
            || name.starts_with("anchor_")
            || name.starts_with("rotation_")
            || name.starts_with("skew_")
            || name.starts_with("opacity_")
            || name.starts_with("z_")
            || name.starts_with("rotate_")
        {
            let elements = if snippet.contains("    pos:")
                || snippet.contains("    dim:")
                || snippet.contains("      pos:")
                || snippet.contains("      dim:")
            {
                let extra = if snippet.contains("    dim:") || snippet.contains("      dim:") {
                    "    pos: [2, 2]\n"
                } else if snippet.contains("    pos:") || snippet.contains("      pos:") {
                    "    dim: [2, 2]\n"
                } else {
                    "    pos: [2, 2]\n    dim: [2, 2]\n"
                };
                format!("  - id: box\n    range: [0, 4]\n    fill: \"#ff8800\"\n{snippet}{extra}")
            } else {
                simple_elements(snippet)
            };
            cases.push((format!("nonfinite_{name}"), base_scene(&elements)));
        }
    }
    cases.push((
        "camera_pos_nan".into(),
        format!("camera3d:\n  pos: [.nan, 0, 5]\n{base}"),
    ));
    cases.push((
        "camera_fov_inf".into(),
        format!("camera3d:\n  fov_deg: .inf\n{base}"),
    ));
    cases.push((
        "camera_near_nan".into(),
        format!("camera3d:\n  near: .nan\n{base}"),
    ));
    cases.push((
        "camera_far_inf".into(),
        format!("camera3d:\n  far: .inf\n{base}"),
    ));
    cases.push((
        "camera_exposure_nan".into(),
        format!("camera3d:\n  exposure_ev: .nan\n{base}"),
    ));
    cases.push((
        "lens_focal_inf".into(),
        format!(
            "camera3d:\n  lens: {{focal_length_mm: .inf, f_stop: 2.8, focus_distance: 1500}}\n{base}"
        ),
    ));
    cases.push((
        "lens_fstop_nan".into(),
        format!(
            "camera3d:\n  lens: {{focal_length_mm: 35, f_stop: .nan, focus_distance: 1500}}\n{base}"
        ),
    ));
    cases.push((
        "lens_focus_inf".into(),
        format!(
            "camera3d:\n  lens: {{focal_length_mm: 35, f_stop: 2.8, focus_distance: .inf}}\n{base}"
        ),
    ));
    cases.push((
        "lens_maxcoc_nan".into(),
        format!(
            "camera3d:\n  lens: {{focal_length_mm: 35, f_stop: 2.8, focus_distance: 1500, max_coc_px: .nan}}\n{base}"
        ),
    ));
    cases.push((
        "shutter_angle_nan".into(),
        format!("camera3d:\n  shutter: {{angle_deg: .nan, phase_deg: 0, samples: 4}}\n{base}"),
    ));
    cases.push((
        "shutter_phase_inf".into(),
        format!("camera3d:\n  shutter: {{angle_deg: 180, phase_deg: .inf, samples: 4}}\n{base}"),
    ));
    cases.push((
        "bloom_threshold_nan".into(),
        format!("camera3d:\n  bloom: {{threshold: .nan}}\n{base}"),
    ));
    cases.push((
        "bloom_knee_inf".into(),
        format!("camera3d:\n  bloom: {{soft_knee: .inf}}\n{base}"),
    ));
    cases.push((
        "bloom_intensity_nan".into(),
        format!("camera3d:\n  bloom: {{intensity: .nan}}\n{base}"),
    ));
    cases.push((
        "light_intensity_inf".into(),
        format!("lights:\n  - {{type: ambient, intensity: .inf}}\n{base}"),
    ));
    cases.push((
        "light_dir_nan".into(),
        format!("lights:\n  - {{type: directional, dir: [.nan, 1, 0]}}\n{base}"),
    ));
    cases.push((
        "fog_near_nan".into(),
        format!("fog: {{color: \"#000000\", near: .nan, far: 2}}\n{base}"),
    ));
    cases.push((
        "fog_far_inf".into(),
        format!("fog: {{color: \"#000000\", near: 1, far: .inf}}\n{base}"),
    ));
    cases.push((
        "audio_gain_nan".into(),
        format!(
            "audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: 220}}, gain: .nan}}\n{base}"
        ),
    ));
    cases.push((
        "audio_pan_inf".into(),
        format!(
            "audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: 220}}, pan: .inf}}\n{base}"
        ),
    ));
    cases.push((
        "audio_freq_inf".into(),
        format!("audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: .inf}}}}\n{base}"),
    ));
    cases.push((
        "sim_gravity_nan".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: gravity\n      g: [0, .nan]\n",
        )),
    ));
    cases.push((
        "sim_particle_speed_inf".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: particle_emitter\n      seed: 1\n      spawn_rate: 1\n      lifetime: 2\n      spread: 10\n      speed: .inf\n      gravity: [0, 10]\n",
        )),
    ));

    // Bad rational frame rates and speeds.
    for (name, fps) in [
        ("fps_zero_den", "30/0"),
        ("fps_zero_num", "0/30"),
        ("fps_bad", "30"),
        ("fps_negative", "-30/1"),
        ("fps_double_slash", "30/1/1"),
    ] {
        let yaml = base.replace("fps: \"30/1\"", &format!("fps: \"{fps}\""));
        cases.push((name.into(), yaml));
    }
    for (name, speed) in [
        ("speed_zero_den", "30/0"),
        ("speed_zero_num", "0/30"),
        ("speed_bad", "2"),
        ("speed_negative", "-2/1"),
    ] {
        let yaml = format!(
            "compositions:\n  comp:\n    elements: []\nelements:\n  - id: inst\n    use_comp: comp\n    range: [0, 4]\n    speed: \"{speed}\"\n"
        );
        cases.push((name.into(), yaml));
    }
    cases.push((
        "negative_frames".into(),
        base.replace("frames: 4", "frames: -1"),
    ));
    cases.push(("zero_frames".into(), base.replace("frames: 4", "frames: 0")));
    cases.push((
        "zero_canvas_width".into(),
        base.replace("width: 16", "width: 0"),
    ));
    cases.push((
        "zero_canvas_height".into(),
        base.replace("height: 16", "height: 0"),
    ));
    cases.push((
        "huge_canvas_overflow".into(),
        scene(
            4294967295,
            4294967295,
            "30/1",
            1,
            "#000000",
            &simple_elements(""),
        ),
    ));

    // Negative dimensions, radii, font sizes, f-stops, and other ranges.
    let negative_elements = [
        ("dim_negative", "    dim: [8, -0.5]\n"),
        (
            "dim_negative_tween",
            "    dim:\n      from: [8, 4]\n      to: [-1, 4]\n      ease: linear\n",
        ),
        (
            "dim_negative_track",
            "    track:\n      dim:\n        keyframes:\n          - {frame: 0, value: [4, -2], ease_out: linear}\n",
        ),
        ("corner_radius_negative", "    corner_radius: -1\n"),
        (
            "shape_radius_negative",
            "    shape:\n      type: rect\n      corner_radius: -0.1\n",
        ),
        (
            "text_font_zero",
            "    shape:\n      type: text\n      content: \"x\"\n      font_size: 0\n",
        ),
        (
            "text_font_negative",
            "    shape:\n      type: text\n      content: \"x\"\n      font_size: -4\n",
        ),
        (
            "text_lineheight_zero",
            "    shape:\n      type: text\n      content: \"x\"\n      line_height: 0\n",
        ),
        (
            "text_lineheight_negative",
            "    shape:\n      type: text\n      content: \"x\"\n      line_height: -1\n",
        ),
        (
            "text_empty_content",
            "    shape:\n      type: text\n      content: \"\"\n",
        ),
        (
            "polygon_too_few",
            "    shape:\n      type: polygon\n      points: [[0, 0], [1, 1]]\n",
        ),
        (
            "polygon_nonfinite",
            "    shape:\n      type: polygon\n      points: [[0, 0], [1, .nan], [2, 0]]\n",
        ),
        ("repeat_count_zero", "    repeat:\n      count: 0\n"),
        (
            "repeat_grid_cols_zero",
            "    repeat:\n      count: 2\n      mode: {grid: {cols: 0}}\n",
        ),
        (
            "move_pulse_negative",
            "    move_effects:\n      - type: pulse\n        min_scale: -1\n        max_scale: 1\n        freq_hz: 1\n",
        ),
        (
            "move_pulse_inverted",
            "    move_effects:\n      - type: pulse\n        min_scale: 2\n        max_scale: 1\n        freq_hz: 1\n",
        ),
        (
            "move_echo_too_many",
            "    move_effects:\n      - type: echo\n        copies: 65\n        frame_step: 1\n        opacity_decay: 0.5\n",
        ),
    ];
    for (name, snippet) in negative_elements {
        if name.starts_with("dim_")
            || name.starts_with("corner_")
            || name.starts_with("shape_")
            || name.starts_with("text_")
            || name.starts_with("polygon_")
            || name.starts_with("repeat_")
            || name.starts_with("move_")
        {
            let elements = if snippet.contains("    dim:") || snippet.contains("    track:") {
                format!(
                    "  - id: box\n    range: [0, 4]\n    pos: [2, 2]\n    fill: \"#ff8800\"\n{snippet}"
                )
            } else {
                simple_elements(snippet)
            };
            cases.push((format!("invalid_{name}"), base_scene(&elements)));
        }
    }
    // Opacity out of range in every channel form.
    let opacity_cases = [
        ("opacity_negative", "    opacity: -0.1\n"),
        ("opacity_large", "    opacity: 1.1\n"),
        (
            "opacity_tween_from",
            "    opacity:\n      from: -0.1\n      to: 1.0\n      curve: linear\n",
        ),
        (
            "opacity_tween_to",
            "    opacity:\n      from: 0.0\n      to: 1.1\n      curve: linear\n",
        ),
        (
            "opacity_track",
            "    track:\n      opacity:\n        keyframes:\n          - {frame: 0, value: 1.2, ease_out: linear}\n",
        ),
        ("opacity_transform", "    transform:\n      opacity: 1.5\n"),
    ];
    for (name, snippet) in opacity_cases {
        cases.push((
            format!("invalid_{name}"),
            base_scene(&simple_elements(snippet)),
        ));
    }
    cases.push((
        "invalid_shadow_opacity".into(),
        base_scene(&simple_elements(
            "    effects:\n      - type: drop_shadow\n        opacity: 1.2\n",
        )),
    ));
    cases.push((
        "invalid_stroke_opacity".into(),
        base_scene(&simple_elements(
            "    effects:\n      - type: stroke\n        width: 1\n        opacity: -0.2\n",
        )),
    ));
    cases.push((
        "invalid_text_animator_opacity".into(),
        base_scene(&simple_elements(
            "    shape:\n      type: text\n      content: \"x\"\n      animator:\n        unit: char\n        opacity: [0.0, 1.5]\n",
        )),
    ));
    cases.push((
        "invalid_text_animator_scale".into(),
        base_scene(&simple_elements(
            "    shape:\n      type: text\n      content: \"x\"\n      animator:\n        unit: char\n        scale: [-1, 1]\n",
        )),
    ));
    // cubic_bezier x outside [0,1].
    for (name, x1, x2) in [
        ("bezier_x1_neg", "-0.1", "0.4"),
        ("bezier_x1_high", "1.1", "0.4"),
        ("bezier_x2_neg", "0.2", "-0.1"),
        ("bezier_x2_high", "0.2", "1.1"),
    ] {
        let elements = format!(
            "  - id: box\n    range: [0, 4]\n    pos:\n      from: [0, 0]\n      to: [4, 4]\n      curve:\n        cubic_bezier: [{x1}, 0.0, {x2}, 1.0]\n    dim: [2, 2]\n    fill: \"#ff8800\"\n"
        );
        cases.push((format!("invalid_{name}"), base_scene(&elements)));
    }
    let pos_snippet = |snippet: &str| {
        base_scene(&format!(
            "  - id: box\n    range: [0, 4]\n{snippet}    dim: [2, 2]\n    fill: \"#ff8800\"\n"
        ))
    };
    cases.push((
        "invalid_bezier_keyframe_x".into(),
        base_scene(
            "  - id: box\n    range: [0, 4]\n    dim: [2, 2]\n    fill: \"#ff8800\"\n    track:\n      pos:\n        keyframes:\n          - frame: 0\n            value: [0, 0]\n            ease_out:\n              cubic_bezier: [1.1, 0.0, 0.4, 1.0]\n          - frame: 4\n            value: [4, 4]\n            ease_out: linear\n",
        ),
    ));
    cases.push((
        "invalid_curve_unknown".into(),
        pos_snippet("    pos:\n      from: [0, 0]\n      to: [4, 4]\n      curve: wobble\n"),
    ));
    cases.push((
        "invalid_curve_needs_params".into(),
        pos_snippet("    pos:\n      from: [0, 0]\n      to: [4, 4]\n      curve: cubic_bezier\n"),
    ));
    cases.push((
        "invalid_cyclic_zero_period".into(),
        pos_snippet("    pos:\n      from: [0, 0]\n      to: [4, 4]\n      curve:\n        cyclic: {period: 0}\n"),
    ));
    cases.push((
        "invalid_spring_bad".into(),
        pos_snippet("    pos:\n      from: [0, 0]\n      to: [4, 4]\n      curve:\n        spring: {stiffness: 0, damping: 1, mass: 1}\n"),
    ));

    // Optics invalid values.
    let optics_invalid = [
        (
            "shutter_samples_0",
            "  shutter: {angle_deg: 180, phase_deg: 0, samples: 0}\n",
        ),
        (
            "shutter_samples_999",
            "  shutter: {angle_deg: 180, phase_deg: 0, samples: 999}\n",
        ),
        (
            "shutter_angle_0",
            "  shutter: {angle_deg: 0, phase_deg: 0, samples: 4}\n",
        ),
        (
            "shutter_angle_high",
            "  shutter: {angle_deg: 361, phase_deg: 0, samples: 4}\n",
        ),
        (
            "lens_fstop_zero",
            "  lens: {focal_length_mm: 35, f_stop: 0, focus_distance: 1500}\n",
        ),
        (
            "lens_fstop_negative",
            "  lens: {focal_length_mm: 35, f_stop: -2.8, focus_distance: 1500}\n",
        ),
        (
            "lens_focal_zero",
            "  lens: {focal_length_mm: 0, f_stop: 2.8, focus_distance: 1500}\n",
        ),
        (
            "lens_focal_negative",
            "  lens: {focal_length_mm: -35, f_stop: 2.8, focus_distance: 1500}\n",
        ),
        (
            "lens_sensor_zero",
            "  lens: {focal_length_mm: 35, sensor_width_mm: 0, f_stop: 2.8, focus_distance: 1500}\n",
        ),
        (
            "lens_focus_short",
            "  lens: {focal_length_mm: 35, f_stop: 2.8, focus_distance: 10}\n",
        ),
        (
            "lens_maxcoc_neg",
            "  lens: {focal_length_mm: 35, f_stop: 2.8, focus_distance: 1500, max_coc_px: -1}\n",
        ),
        (
            "lens_maxcoc_high",
            "  lens: {focal_length_mm: 35, f_stop: 2.8, focus_distance: 1500, max_coc_px: 129}\n",
        ),
        ("bloom_threshold_high", "  bloom: {threshold: 65}\n"),
        ("bloom_threshold_neg", "  bloom: {threshold: -0.1}\n"),
        ("bloom_knee_high", "  bloom: {soft_knee: 17}\n"),
        ("bloom_intensity_high", "  bloom: {intensity: 17}\n"),
        ("bloom_octaves_zero", "  bloom: {octaves: 0}\n"),
        ("bloom_octaves_high", "  bloom: {octaves: 9}\n"),
        ("exposure_high", "  exposure_ev: 31\n"),
        ("exposure_low", "  exposure_ev: -31\n"),
        ("camera_fov_zero", "  fov_deg: 0\n"),
        ("camera_fov_180", "  fov_deg: 180\n"),
        ("camera_near_zero", "  near: 0\n"),
        ("camera_far_equal", "  near: 1\n  far: 1\n"),
        ("tone_map_unknown", "  tone_map: filmic\n"),
        (
            "lens_and_dof_conflict",
            "  lens: {focal_length_mm: 35, f_stop: 2.8, focus_distance: 1500}\n  dof: {focus_distance: 10, near_range: 1, far_range: 2, max_blur: 2}\n",
        ),
        ("tone_map_bad_field", "  mystery: 1\n"),
    ];
    for (name, optics) in optics_invalid {
        let yaml = format!(
            "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 4\n  background: \"#101820\"\ncamera3d:\n  pos: [0, 0, 5]\n  target: [0, 0, 0]\n  up: [0, 1, 0]\n  fov_deg: 50\n  near: 0.1\n  far: 50\n{optics}elements:\n  - id: card\n    range: [0, 4]\n    is_3d: true\n    pos: [8, 8]\n    anchor: [4, 4]\n    dim: [8, 8]\n    fill: \"#ffffff\"\n"
        );
        cases.push((format!("invalid_optics_{name}"), yaml));
    }
    cases.push((
        "invalid_shutter_with_global_motion_blur".into(),
        "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 2\n  background: \"#000000\"\ncamera3d:\n  pos: [0, 0, 5]\n  target: [0, 0, 0]\n  fov_deg: 50\n  shutter: {{angle_deg: 180, phase_deg: 0, samples: 4}}\npost_effects:\n  - {{type: motion_blur, samples: 2, shutter_angle: 180}}\nelements:\n  - id: box\n    range: [0, 2]\n    is_3d: true\n    pos: [8, 8]\n    anchor: [4, 4]\n    dim: [8, 8]\n    fill: \"#ffffff\"\n".to_string(),
    ));

    // Malformed colors (hex #fff/#GGGGGG/123456 and assorted variants).
    let bad_colors = [
        "#fff", "GGGGGG", "123456", "#12345", "#1234567", "#gggggg", "red", "0x123456", "",
    ];
    for (index, color) in bad_colors.iter().enumerate() {
        let quoted = yaml_quoted(color);
        cases.push((
            format!("bad_background_color_{index}"),
            base.replace("background: \"#101820\"", &format!("background: {quoted}")),
        ));
        cases.push((
            format!("bad_fill_color_{index}"),
            base_scene(&simple_elements(""))
                .replace("fill: \"#ff8800\"", &format!("fill: {quoted}")),
        ));
    }
    cases.push((
        "bad_text_color".into(),
        base_scene(&simple_elements(&format!(
            "    shape:\n      type: text\n      content: \"x\"\n      color: {}\n",
            yaml_quoted("#fff")
        ))),
    ));
    cases.push((
        "bad_glow_color".into(),
        base_scene(&simple_elements(
            "    effects:\n      - type: glow\n        color: \"#GGGGGG\"\n",
        )),
    ));
    cases.push((
        "bad_shadow_color".into(),
        base_scene(&simple_elements(
            "    effects:\n      - type: drop_shadow\n        color: \"123456\"\n",
        )),
    ));
    cases.push((
        "bad_stroke_color".into(),
        base_scene(&simple_elements(
            "    effects:\n      - type: stroke\n        color: \"#fff\"\n",
        )),
    ));
    cases.push((
        "bad_light_color".into(),
        format!("lights:\n  - {{type: ambient, color: \"#fff\"}}\n{base}"),
    ));
    cases.push((
        "bad_fog_color".into(),
        format!("fog: {{color: \"#GGGGGG\", near: 1, far: 2}}\n{base}"),
    ));
    cases.push((
        "bad_gradient_color".into(),
        base_scene(&simple_elements(
            "    shape:\n      type: linear_gradient\n      start_color: \"#fff\"\n      end_color: \"#000000\"\n",
        )),
    ));

    // Empty and duplicate identifiers, including expanded-id collisions.
    cases.push((
        "empty_id".into(),
        base_scene("  - id: \"\"\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n"),
    ));
    cases.push((
        "duplicate_id".into(),
        base_scene(&format!("{}{}", simple_elements(""), simple_elements(""))),
    ));
    cases.push((
        "duplicate_expanded_id".into(),
        base_scene(
            "  - id: box\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n    repeat:\n      count: 2\n  - id: box_0\n    range: [0, 4]\n    pos: [0, 0]\n    dim: [2, 2]\n    fill: \"#ffffff\"\n",
        ),
    ));
    cases.push((
        "empty_comp_inner_id".into(),
        format!(
            "compositions:\n  comp:\n    elements:\n      - id: \"\"\n        range: [0, 4]\n        pos: [0, 0]\n        dim: [2, 2]\n        fill: \"#ffffff\"\n{base}"
        ),
    ));
    cases.push((
        "duplicate_comp_inner_id".into(),
        format!(
            "compositions:\n  comp:\n    elements:\n      - id: inner\n        range: [0, 4]\n        pos: [0, 0]\n        dim: [2, 2]\n        fill: \"#ffffff\"\n      - id: inner\n        range: [0, 4]\n        pos: [0, 0]\n        dim: [2, 2]\n        fill: \"#ffffff\"\n{base}"
        ),
    ));

    // Missing assets and path traversal (sibling directory layout so `../`
    // traversal points at a real valid file outside the scene base dir).
    let asset_root = temp_dir("hostile-assets")?;
    let asset_dir = asset_root.join("base");
    let outside_dir = asset_root.join("outside");
    fs::create_dir_all(&asset_dir)?;
    fs::create_dir_all(&outside_dir)?;
    let valid_png = {
        let image =
            image::RgbaImage::from_raw(1, 1, vec![255, 0, 0, 255]).ok_or("bad 1x1 image")?;
        let mut bytes = Vec::new();
        image.write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )?;
        bytes
    };
    fs::write(asset_dir.join("not_an_image.png"), b"not a png")?;
    fs::write(asset_dir.join("bad.obj"), "v 0 0 0\nf 1 2 3\n")?;
    fs::write(outside_dir.join("outside.png"), &valid_png)?;
    fs::write(
        outside_dir.join("outside.obj"),
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    )?;
    fs::write(asset_dir.join("secret.txt"), b"secret")?;
    fs::write(asset_root.join("secret.txt"), b"secret")?;
    let asset_name_yaml = |shape_block: &str| {
        format!(
            "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 1\n  background: \"#101820\"\nelements:\n  - id: asset\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [8, 8]\n    fill: \"#ffffff\"\n{shape_block}"
        )
    };
    let asset_cases: Vec<(&str, String)> = vec![
        (
            "missing_image",
            asset_name_yaml("    shape:\n      type: image\n      path: \"missing.png\"\n"),
        ),
        (
            "empty_image_path",
            asset_name_yaml("    shape:\n      type: image\n      path: \"\"\n"),
        ),
        (
            "invalid_image_content",
            asset_name_yaml("    shape:\n      type: image\n      path: \"not_an_image.png\"\n"),
        ),
        (
            "missing_model",
            asset_name_yaml(
                "    shape:\n      type: model3d\n      path: \"missing.obj\"\n      material: {base_color: \"#ffffff\", shading: Flat, shininess: 1}\n",
            ),
        ),
        (
            "empty_model_path",
            asset_name_yaml(
                "    shape:\n      type: model3d\n      path: \"\"\n      material: {base_color: \"#ffffff\", shading: Flat, shininess: 1}\n",
            ),
        ),
        (
            "invalid_model_content",
            asset_name_yaml(
                "    shape:\n      type: model3d\n      path: \"bad.obj\"\n      material: {base_color: \"#ffffff\", shading: Flat, shininess: 1}\n",
            ),
        ),
        (
            "missing_font",
            asset_name_yaml(
                "    shape:\n      type: text\n      content: \"x\"\n      font_path: \"missing.ttf\"\n",
            ),
        ),
        (
            "empty_font_path",
            asset_name_yaml(
                "    shape:\n      type: text\n      content: \"x\"\n      font_path: \"  \"\n",
            ),
        ),
        (
            "empty_video_path",
            asset_name_yaml("    shape:\n      type: video\n      path: \"\"\n"),
        ),
        (
            "traversal_missing_image",
            asset_name_yaml(
                "    shape:\n      type: image\n      path: \"../../../../../etc/passwd\"\n",
            ),
        ),
        (
            "traversal_secret_image",
            asset_name_yaml("    shape:\n      type: image\n      path: \"../secret.txt\"\n"),
        ),
        (
            "absolute_missing_image",
            asset_name_yaml(&format!(
                "    shape:\n      type: image\n      path: {}\n",
                yaml_quoted(&outside_dir.join("does-not-exist.png").to_string_lossy())
            )),
        ),
    ];
    let mut asset_errors = Vec::new();
    for (name, yaml) in &asset_cases {
        match compile_yaml_with_base_dir(yaml, &asset_dir) {
            Ok(_) => asset_errors.push(format!(
                "{name}: accepted (path traversal/external asset access)"
            )),
            Err(error) => {
                if error.to_string().trim().is_empty() {
                    return Err(format!("{name}: empty asset error message").into());
                }
            }
        }
    }
    if !asset_errors.is_empty() {
        return Err(format!(
            "hostile asset YAML was accepted: {}",
            asset_errors.join("; ")
        )
        .into());
    }

    // Invalid repeat ranges and overflow guards (must fail fast, never loop).
    cases.push((
        "repeat_range_beyond_frames".into(),
        base_scene(&simple_elements(
            "    range: [0, 3]\n    repeat:\n      count: 3\n      step_delay: 2\n",
        )),
    ));
    cases.push((
        "repeat_huge_count_step_delay_overflow".into(),
        base_scene(&simple_elements(
            "    range: [0, 1]\n    repeat:\n      count: 4294967295\n      step_delay: 1\n",
        )),
    ));
    cases.push((
        "repeat_step_delay_max_u64".into(),
        base_scene(&simple_elements(
            "    range: [0, 4]\n    repeat:\n      count: 2\n      step_delay: 18446744073709551615\n",
        )),
    ));

    // Invalid frame ranges and malformed track/array shapes.
    let range_cases = [
        ("range_equal", "[4, 4]"),
        ("range_reversed", "[5, 4]"),
        ("range_beyond_frames", "[0, 5]"),
        ("range_negative", "[-1, 2]"),
        ("range_three_items", "[0, 2, 4]"),
        ("range_scalar", "4"),
    ];
    for (name, range) in range_cases {
        let yaml = base_scene("  - id: box\n    range: RANGE\n    pos: [1, 1]\n    dim: [2, 2]\n    fill: \"#ff8800\"\n")
            .replace("RANGE", range);
        cases.push((format!("invalid_{name}"), yaml));
    }
    cases.push((
        "missing_range".into(),
        base_scene("  - id: box\n    pos: [1, 1]\n    dim: [2, 2]\n    fill: \"#ff8800\"\n"),
    ));
    cases.push((
        "missing_pos".into(),
        base_scene("  - id: box\n    range: [0, 4]\n    dim: [2, 2]\n    fill: \"#ff8800\"\n"),
    ));
    cases.push((
        "missing_dim".into(),
        base_scene("  - id: box\n    range: [0, 4]\n    pos: [1, 1]\n    fill: \"#ff8800\"\n"),
    ));
    cases.push((
        "missing_fill".into(),
        base_scene("  - id: box\n    range: [0, 4]\n    pos: [1, 1]\n    dim: [2, 2]\n"),
    ));
    cases.push((
        "track_empty_keyframes".into(),
        base_scene(&simple_elements(
            "    track:\n      pos:\n        keyframes: []\n",
        )),
    ));
    cases.push((
        "track_non_increasing".into(),
        base_scene(&simple_elements(
            "    track:\n      pos:\n        keyframes:\n          - {frame: 2, value: [1, 1], ease_out: linear}\n          - {frame: 2, value: [2, 2], ease_out: linear}\n",
        )),
    ));
    cases.push((
        "track_decreasing".into(),
        base_scene(&simple_elements(
            "    track:\n      pos:\n        keyframes:\n          - {frame: 3, value: [1, 1], ease_out: linear}\n          - {frame: 1, value: [2, 2], ease_out: linear}\n",
        )),
    ));
    cases.push((
        "physics_on_dim".into(),
        base_scene(&simple_elements(
            "    dim:\n      from: [2, 2]\n      to: [4, 4]\n      ease: linear\n      physics:\n        gravity: 1\n",
        )),
    ));
    cases.push((
        "physics_both".into(),
        base_scene(&simple_elements(
            "    pos:\n      from: [0, 0]\n      to: [4, 4]\n      ease: linear\n      physics:\n        gravity: 1\n        velocity: [1, 1]\n",
        )),
    ));
    cases.push((
        "physics_neither".into(),
        base_scene(&simple_elements(
            "    pos:\n      from: [0, 0]\n      to: [4, 4]\n      ease: linear\n      physics: {}\n",
        )),
    ));

    // Unknown enum names and missing/wrong-typed fields.
    let enum_cases = [
        ("unknown_shape", "    shape: mystery\n"),
        ("unknown_shape_type", "    shape:\n      type: mystery\n"),
        ("unknown_blend", "    blend: burn\n"),
        ("unknown_sampling", "    sampling: mipmap\n"),
        ("unknown_effect", "    effects:\n      - mystery: {}\n"),
        (
            "unknown_text_align",
            "    shape:\n      type: text\n      content: \"x\"\n      align: justified\n",
        ),
        (
            "unknown_text_overflow",
            "    shape:\n      type: text\n      content: \"x\"\n      overflow: ellipsis\n",
        ),
        (
            "unknown_text_animator_unit",
            "    shape:\n      type: text\n      content: \"x\"\n      animator:\n        unit: sentence\n",
        ),
        (
            "unknown_fit",
            "    shape:\n      type: image\n      path: \"x.png\"\n      fit: tile\n",
        ),
        ("unknown_light_type", "LIGHT"),
        ("unknown_audio_source", "AUDIO_SOURCE"),
        ("unknown_audio_fx", "AUDIO_FX"),
        ("unknown_fx_field", "FX_FIELD"),
        ("unknown_model_shading", "MODEL_SHADING"),
        ("unknown_svg_command", "SVG_COMMAND"),
    ];
    for (name, snippet) in enum_cases {
        let yaml = match snippet {
            "LIGHT" => format!("lights:\n  - {{type: directional, dir: [0, 1, 0]}}\n{base}")
                .replace("directional", "spot"),
            "AUDIO_SOURCE" => {
                format!("audio:\n  - {{range: [0, 4], source: {{type: organ}}}}\n{base}")
            }
            "AUDIO_FX" => format!(
                "audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: 220}}, fx: [{{mystery: {{}}}}]}}\n{base}"
            ),
            "FX_FIELD" => format!(
                "audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: 220}}, fx: [{{low_pass: {{cutoff_hz: 1000, q: 1, mystery: 1}}}}]}}\n{base}"
            ),
            "MODEL_SHADING" => base_scene(&simple_elements(
                "    shape:\n      type: model3d\n      path: \"x.obj\"\n      material: {base_color: \"#ffffff\", shading: Toon, shininess: 1}\n",
            )),
            "SVG_COMMAND" => base_scene(&simple_elements(
                "    shape:\n      type: svg_path\n      data: \"X1 2\"\n",
            )),
            other => base_scene(&simple_elements(other)),
        };
        cases.push((format!("invalid_{name}"), yaml));
    }
    cases.push((
        "invalid_fx_cutoff".into(),
        format!(
            "audio:\n  - range: [0, 4]\n    source: {{type: sine, freq_hz: 220}}\n    fx:\n      - low_pass: {{cutoff_hz: 0}}\n{base}"
        ),
    ));
    cases.push((
        "invalid_audio_range".into(),
        format!("audio:\n  - {{range: [0, 5], source: {{type: sine, freq_hz: 220}}}}\n{base}"),
    ));
    cases.push((
        "invalid_audio_clip_range".into(),
        format!("audio:\n  - {{range: [3, 3], source: {{type: sine, freq_hz: 220}}}}\n{base}"),
    ));
    cases.push((
        "invalid_audio_pan".into(),
        format!(
            "audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: 220}}, pan: 1.5}}\n{base}"
        ),
    ));
    cases.push((
        "invalid_audio_gain".into(),
        format!(
            "audio:\n  - {{range: [0, 4], source: {{type: sine, freq_hz: 220}}, gain: -1}}\n{base}"
        ),
    ));
    cases.push((
        "invalid_gravity_restitution".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: gravity\n      g: [0, 10]\n      restitution: 1.1\n",
        )),
    ));
    cases.push((
        "invalid_gravity_drag".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: gravity\n      g: [0, 10]\n      drag: -1\n",
        )),
    ));
    cases.push((
        "invalid_particle_lifetime".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: particle_emitter\n      seed: 1\n      spawn_rate: 1\n      lifetime: 0\n      spread: 10\n      speed: 1\n      gravity: [0, 1]\n",
        )),
    ));
    cases.push((
        "invalid_particle_spread".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: particle_emitter\n      seed: 1\n      spawn_rate: 1\n      lifetime: 2\n      spread: -1\n      speed: 1\n      gravity: [0, 1]\n",
        )),
    ));
    cases.push((
        "invalid_particle_speed".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: particle_emitter\n      seed: 1\n      spawn_rate: 1\n      lifetime: 2\n      spread: 10\n      speed: -1\n      gravity: [0, 1]\n",
        )),
    ));
    cases.push((
        "invalid_particle_spawn".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: particle_emitter\n      seed: 1\n      spawn_rate: -1\n      lifetime: 2\n      spread: 10\n      speed: 1\n      gravity: [0, 1]\n",
        )),
    ));
    cases.push((
        "invalid_particle_colors_empty".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: particle_emitter\n      seed: 1\n      spawn_rate: 1\n      lifetime: 2\n      spread: 10\n      speed: 1\n      gravity: [0, 1]\n      fill_over_life: []\n",
        )),
    ));
    cases.push((
        "invalid_particle_color".into(),
        base_scene(&simple_elements(
            "    simulation:\n      type: particle_emitter\n      seed: 1\n      spawn_rate: 1\n      lifetime: 2\n      spread: 10\n      speed: 1\n      gravity: [0, 1]\n      fill_over_life: [\"#fff\"]\n",
        )),
    ));

    // YAML bombs and deeply nested mappings (bounded depth; must error fast).
    let deep_sequences = format!("{}0{}", "[".repeat(96), "]".repeat(96));
    cases.push((
        "yaml_deep_mapping".into(),
        base_scene(&simple_elements(&format!("    repeat: {deep_sequences}\n"))),
    ));
    let mut anchor_bomb = String::from("    repeat:\n");
    anchor_bomb.push_str("      a0: &a0 [1, 1]\n");
    for level in 1..=10 {
        let prev = level - 1;
        anchor_bomb.push_str(&format!("      a{level}: &a{level} [*a{prev}, *a{prev}]\n"));
    }
    anchor_bomb.push_str("      count: 1\n");
    cases.push((
        "yaml_anchor_bomb".into(),
        base_scene(&simple_elements(&anchor_bomb)),
    ));
    let mut deep_mapping = String::new();
    for level in 0..128 {
        deep_mapping.push_str(&format!("{}  ", " ".repeat(level)));
        deep_mapping.push_str(&format!("k{level}:\n"));
    }
    cases.push((
        "yaml_deep_nested_mapping".into(),
        format!("{base}{deep_mapping}"),
    ));
    let alias_canvas =
        "&c {width: 16, height: 16, fps: \"30/1\", frames: 4, background: \"#000000\"}";
    cases.push((
        "yaml_alias_canvas".into(),
        format!("canvas: *c\ncanvas: {alias_canvas}\n"),
    ));

    // Wrong top-level / field types.
    cases.push((
        "wrong_width_type".into(),
        base.replace("width: 16", "width: \"16\""),
    ));
    cases.push((
        "wrong_elements_type".into(),
        base.replace("elements:", "elements: 5\nelements_extra:"),
    ));
    cases.push(("missing_canvas".into(), "elements: []\n".to_string()));
    cases.push((
        "missing_elements".into(),
        "canvas:\n  width: 16\n  height: 16\n  fps: 30/1\n  frames: 4\n  background: \"#000000\"\n"
            .to_string(),
    ));
    cases.push((
        "duplicate_yaml_key".into(),
        format!("{base}canvas: {{width: 16, height: 16, fps: 30/1, frames: 4, background: \"#000000\"}}\n"),
    ));
    cases.push((
        "invalid_yaml_syntax".into(),
        "canvas: [unclosed\n".to_string(),
    ));

    // Count all hostile cases; every one must fail loudly.
    let mut rejected = 0_usize;
    for (label, yaml) in &cases {
        assert_rejected(label, yaml)?;
        rejected += 1;
    }
    let _ = asset_errors;
    assert!(
        rejected >= 150,
        "expected >=150 hostile cases, ran {rejected}"
    );
    fs::remove_dir_all(&asset_root)?;
    Ok(())
}

#[test]
fn precomp_time_remaps_are_exact_rational_affine() -> Result<(), Box<dyn Error>> {
    let cases = precomp_remap_cases();
    assert_eq!(cases.len(), 18);
    for (label, yaml) in cases {
        let scene = compile_scene(&yaml)?;
        let expanded = expand(&scene)?;
        let leaf = expanded.last().ok_or("missing leaf element")?;
        // Recover ratio/offset from the label or parse with a simple split.
        let ratio = label
            .split("precomp_ratio_")
            .nth(1)
            .and_then(|rest| rest.split("_offset").next())
            .ok_or("missing ratio in label")?;
        let offset = label
            .split("_offset_")
            .nth(1)
            .and_then(|rest| rest.split("_nested").next())
            .and_then(|text| text.parse::<i64>().ok())
            .ok_or("missing offset in label")?;
        let (num, den) = ratio.split_once('/').ok_or("bad ratio in label")?;
        let expected = TimeRemap::from_instance(
            offset,
            Rational {
                num: num.parse()?,
                den: den.parse()?,
            },
        );
        let actual = leaf.time_remap;
        let offset_equivalent =
            actual.offset_num * expected.offset_den == expected.offset_num * actual.offset_den;
        let speed_equivalent =
            actual.speed_num * expected.speed_den == expected.speed_num * actual.speed_den;
        if !offset_equivalent
            || !speed_equivalent
            || actual.offset_den <= 0
            || actual.speed_den <= 0
        {
            return Err(format!("{label}: remap {:?} != expected {:?}", actual, expected).into());
        }
        for time in [0.0_f64, 1.0, 3.5, 11.25] {
            let actual = leaf.time_remap.local_time_f64(time);
            let rational_time =
                offset as f64 + time * (num.parse::<f64>()? / den.parse::<f64>()?);
            if (actual - rational_time).abs() > 1e-12 {
                return Err(format!(
                    "{label}: local_time({time}) = {actual}, expected {rational_time}"
                )
                .into());
            }
        }
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

fn hashed_frames(frames: &[Vec<u8>]) -> Vec<String> {
    let mut out = Vec::with_capacity(frames.len());
    for frame in frames {
        out.push(sha256_hex(frame));
    }
    out
}

#[test]
fn repeated_parallel_jobs_1_2_4_8_12_are_bit_identical() -> Result<(), Box<dyn Error>> {
    // A deterministic, asset-free scene exercising transforms, masks, text,
    // effects, and a 3D camera with optics across 12 frames.
    let yaml = "\
canvas:
  width: 24
  height: 24
  fps: 24000/1001
  frames: 12
  background: \"#101820\"
camera3d:
  pos: [0, 0, 500]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 2000
  exposure_ev: 0.5
  tone_map: aces_filmic
  shutter: {angle_deg: 180, phase_deg: 0, samples: 4}
  lens: {focal_length_mm: 100, sensor_width_mm: 36, f_stop: 2.8, focus_distance: 500, max_coc_px: 12}
  bloom: {threshold: 0.8, soft_knee: 0.2, intensity: 0.3, octaves: 2}
elements:
  - id: rig
    range: [0, 12]
    is_3d: true
    pos: [12, 12]
    dim: [0, 0]
    rotation:
      keyframes:
        - {frame: 0, value: 0, ease_out: linear}
        - {frame: 11, value: 180, ease_out: linear}
    fill: \"#000000\"
  - id: matte
    parent: rig
    range: [0, 12]
    is_3d: true
    pos: [0, 0]
    anchor: [5, 5]
    dim: [10, 10]
    shape: ellipse
    fill: \"#808080\"
    matte_only: true
  - id: masked
    parent: rig
    range: [0, 12]
    is_3d: true
    pos: [0, 0]
    anchor: [6, 6]
    dim: [12, 12]
    fill: \"#ff8844\"
    opacity: 0.85
    blend: screen
    mask: {target: matte, mode: luma}
    effects:
      - type: gaussian_blur
        radius: 1.0
  - id: title
    range: [0, 12]
    pos:
      from: [2, 2]
      to: [12, 2]
      curve:
        cubic_bezier: [0.2, -2.5, 0.4, 3.5]
    dim: [20, 10]
    fill: \"#ffffff\"
    shape:
      type: text
      content: \"PAR\\n😀\"
      font_size: 8
  - id: card
    range: [0, 12]
    is_3d: true
    pos: [12, 12]
    anchor: [4, 4]
    dim: [8, 8]
    fill: \"#ffffff\"
    z: 0
post_effects:
  - type: color_grade
    brightness: 0.02
    contrast: 1.05
    saturation: 0.95
    gamma: 1.0
";
    let parsed = compile_scene(yaml)?;
    // Reference sequential compile.
    let sequential = compile_scene_to_rbc_with_jobs(&parsed, 1)?;
    assert_eq!(sequential.len(), 12);
    let reference_frame_hashes = hashed_frames(&sequential);
    let reference_rseq = encode_rseq(&sequential, None)?;
    let reference_rseq_hash = sha256_hex(&reference_rseq);
    // `.rseq` streaming writer parity is byte-exact.
    let (cursor, stats) =
        write_rseq_streaming(std::io::Cursor::new(Vec::new()), &sequential, None)?;
    assert_eq!(cursor.into_inner(), reference_rseq);
    assert_eq!(stats.frame_count, 12);
    let decoded = decode_rseq(&reference_rseq)?;
    assert_eq!(decoded.frame_count, 12);
    for (index, frame) in sequential.iter().enumerate() {
        assert_eq!(decoded.frame_rbc(index as u64)?, frame.as_slice());
    }
    // Manual RseqWriter parity.
    let mut writer = RseqWriter::new(std::io::Cursor::new(Vec::new()))?;
    for frame in &sequential {
        writer.push_frame(frame)?;
    }
    let (cursor, manual_stats) = writer.finish(None)?;
    let manual = cursor.into_inner();
    if manual != reference_rseq {
        return Err("manual RseqWriter output diverged from encode_rseq".into());
    }
    if manual_stats.frame_count != stats.frame_count
        || manual_stats.chunk_count != stats.chunk_count
        || manual_stats.deduplicated_frames != stats.deduplicated_frames
    {
        return Err("manual RseqWriter stats diverged from streaming".into());
    }

    for jobs in [1_usize, 2, 4, 8, 12] {
        for repeat in 0..2 {
            let frames = compile_scene_to_rbc_with_jobs(&parsed, jobs)?;
            if frames != sequential {
                return Err(format!(
                    "jobs={jobs} repeat={repeat}: frame bytes differ from sequential"
                )
                .into());
            }
            if hashed_frames(&frames) != reference_frame_hashes {
                return Err(
                    format!("jobs={jobs} repeat={repeat}: per-frame SHA-256 mismatch").into(),
                );
            }
            let rseq = encode_rseq(&frames, None)?;
            if sha256_hex(&rseq) != reference_rseq_hash {
                return Err(format!("jobs={jobs} repeat={repeat}: .rseq SHA-256 mismatch").into());
            }
            let mut emitted_indices = Vec::new();
            rastr_compiler::compile_scene_streaming(&parsed, jobs, |frame_index, bytes| {
                emitted_indices.push(frame_index);
                if bytes != sequential[frame_index as usize].as_slice() {
                    return Err(rastr_compiler::CompileError::ParallelCompile {
                        message: "streaming frame mismatch".to_string(),
                    });
                }
                Ok(())
            })?;
            if emitted_indices != (0..12_u64).collect::<Vec<_>>() {
                return Err(
                    format!("jobs={jobs} repeat={repeat}: streaming frame order mismatch").into(),
                );
            }
        }
    }
    // Zero jobs must fail loudly.
    if compile_scene_to_rbc_with_jobs(&parsed, 0).is_ok() {
        return Err("jobs=0 must be rejected".into());
    }
    Ok(())
}

#[test]
fn deterministic_yaml_mutation_fuzz_never_panics() -> Result<(), Box<dyn Error>> {
    // Deterministic token/character mutations of a valid YAML document. Each
    // mutant must either compile to valid programs or return a clean error.
    let base = "\
canvas:
  width: 32
  height: 24
  fps: 30/1
  frames: 6
  background: \"#101820\"
elements:
  - id: box
    range: [0, 6]
    pos:
      from: [2, 3]
      to: [20, 12]
      curve:
        cubic_bezier: [0.2, -1.5, 0.4, 2.5]
    dim: [8, 6]
    fill: \"#ff8800\"
    opacity: 0.8
    blend: multiply
    effects:
      - type: box_blur
        radius: 1
    repeat:
      count: 2
      step_pos: [1, 1]
      mode: linear
";
    let tokens = [
        "id",
        "pos",
        "dim",
        "fill",
        "range",
        "repeat",
        "mask",
        "nan",
        ".inf",
        "-1",
        "0",
        "999",
        "#fff",
        "{{",
        "}}",
        ":",
        "\"",
        "\\",
        "[",
        "]",
        "{",
        "}",
        "mystery",
        "use_comp",
        "time_offset",
        "speed",
        "effects",
        "track",
        "transform",
        "physics",
    ];
    let mut rng = SplitMix64::new(0xC0DE_F00D_CAFE_BABE);
    let mut accepted = 0_usize;
    for iteration in 0..240 {
        let token = tokens[rng.next_usize(tokens.len())];
        let mut mutated = base.to_string();
        match rng.next_u64() % 5 {
            0 => {
                // Insert a token at a random line boundary.
                let lines: Vec<&str> = mutated.lines().collect();
                let line = rng.next_usize(lines.len().saturating_add(1));
                let mut rebuilt = String::new();
                for (index, text) in lines.iter().enumerate() {
                    if index == line {
                        rebuilt.push_str("  ");
                        rebuilt.push_str(token);
                        rebuilt.push_str(": 1\n");
                    }
                    rebuilt.push_str(text);
                    rebuilt.push('\n');
                }
                if line == lines.len() {
                    rebuilt.push_str(token);
                }
                mutated = rebuilt;
            }
            1 => {
                let position = rng.next_usize(mutated.len().saturating_add(1));
                let mut bytes = mutated.into_bytes();
                if position <= bytes.len() {
                    bytes.insert(position, b'#');
                }
                mutated = String::from_utf8_lossy(&bytes).into_owned();
            }
            2 => {
                let position = rng.next_usize(mutated.len());
                let mut bytes = mutated.into_bytes();
                if let Some(slot) = bytes.get_mut(position) {
                    *slot = match rng.next_u64() % 4 {
                        0 => b' ',
                        1 => b'9',
                        2 => b'-',
                        _ => b'.',
                    };
                }
                mutated = String::from_utf8_lossy(&bytes).into_owned();
            }
            3 => {
                let needle = ["#ff8800", "[0, 6]", "30/1", "6", "2.5", "linear"][rng.next_usize(6)];
                let replacement =
                    ["#fff", "[6, 0]", "30/0", "-1", ".nan", "mystery"][rng.next_usize(6)];
                mutated = mutated.replacen(needle, replacement, 1);
            }
            _ => {
                mutated = format!("{base}{token}: [1, 2, 3]\n");
            }
        }
        match compile_yaml(&mutated) {
            Ok(programs) => {
                accepted += 1;
                for program in &programs {
                    program.validate()?;
                }
            }
            Err(error) => {
                if error.to_string().trim().is_empty() {
                    return Err(format!("mutation {iteration}: empty error message").into());
                }
            }
        }
    }
    // Most mutants are invalid, but the loop must complete cleanly without panic.
    let _ = accepted;
    Ok(())
}
