//! 60-frame proof-of-life test for the v0.1 render + cache pipeline.
//!
//! Builds 60 self-contained `FrameProgram`s (a colored rectangle moving across
//! a solid background at 30/1 fps, 128x128), encodes each to canonical `.rbc`,
//! and runs each through the content-addressed disk cache twice.
//!
//! Asserts:
//! - pass 1: all 60 frames are cache misses,
//! - pass 2: all 60 frames are cache hits,
//! - every frame's rendered PPM bytes are identical across both passes and
//!   match a direct backend execution,
//! - frame bytes are distinct for distinct frame indices, proving the cache key
//!   actually varies with the program content.

use rastr_backend::execute_rbc;
use rastr_cache::{FrameCache, ImageFormat, cache_key, encode_image};
use rastr_ir::{FrameHeader, FrameProgram, Op, Rational, Rgb, encode_rbc};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(name: &str) -> std::path::PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("rastr-e2e-60-{}-{name}-{id}", std::process::id()))
}

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;
const FRAME_COUNT: u64 = 60;
const RECT_W: u32 = 16;
const RECT_H: u32 = 16;

/// Builds a frame with a 16x16 colored rectangle whose top-left corner moves
/// linearly across the 128px width over 60 frames:
/// `x(frame) = frame * (WIDTH - RECT_W) / (FRAME_COUNT - 1)`.
///
/// The background color also varies with frame index so every frame is
/// guaranteed to have distinct `.rbc` content and distinct rendered pixels.
fn frame_program(frame_index: u64) -> FrameProgram {
    let x = (frame_index * u64::from(WIDTH - RECT_W)) / (FRAME_COUNT - 1);
    let y = (frame_index * u64::from(HEIGHT - RECT_H)) / (FRAME_COUNT - 1);
    let bg_r = (frame_index % 4) as u8;
    let bg_g = ((frame_index * 3) % 16) as u8;
    let bg_b = ((frame_index * 7) % 32) as u8;
    FrameProgram {
        header: FrameHeader {
            width: WIDTH,
            height: HEIGHT,
            frame_index,
            rate: Rational { num: 30, den: 1 },
        },
        ops: vec![
            Op::Clear {
                rgb: Rgb([16 + bg_r, 32 + bg_g, 64 + bg_b]),
            },
            Op::BlitRect {
                x: x as u32,
                y: y as u32,
                w: RECT_W,
                h: RECT_H,
                rgb: Rgb([255, (frame_index * 4) as u8, 0]),
            },
        ],
    }
}

#[test]
fn sixty_frames_miss_then_hit_with_identical_bytes() -> Result<(), Box<dyn std::error::Error>> {
    let cache_dir = temp_dir("frames");
    if cache_dir.exists() {
        fs::remove_dir_all(&cache_dir)?;
    }
    let cache = FrameCache::open(&cache_dir)?;

    let programs: Vec<FrameProgram> = (0..FRAME_COUNT).map(frame_program).collect();
    let rbc_bytes: Vec<Vec<u8>> = programs
        .iter()
        .map(encode_rbc)
        .collect::<Result<Vec<_>, _>>()?;

    // Keys must be distinct across all frames.
    let mut keys: Vec<String> = rbc_bytes.iter().map(|bytes| cache_key(bytes)).collect();
    keys.sort();
    keys.dedup();
    assert_eq!(
        keys.len(),
        FRAME_COUNT as usize,
        "each frame program must have a distinct cache key"
    );

    // Pass 1: every frame misses.
    let mut pass1_bytes: Vec<Vec<u8>> = Vec::with_capacity(programs.len());
    let mut pass1_keys: Vec<String> = Vec::with_capacity(programs.len());
    for (index, rbc) in rbc_bytes.iter().enumerate() {
        let result = cache.get_or_render_rbc(rbc, ImageFormat::Ppm)?;
        assert!(
            !result.hit,
            "frame {index} must miss on the first pass, got key {}",
            result.key
        );
        assert_eq!(result.key, cache_key(rbc));
        assert!(result.bytes.starts_with(b"P6\n"));
        pass1_keys.push(result.key);
        pass1_bytes.push(result.bytes);
    }

    // Pass 2: every frame hits, in the same order, with identical bytes.
    let mut pass2_bytes: Vec<Vec<u8>> = Vec::with_capacity(programs.len());
    for (index, rbc) in rbc_bytes.iter().enumerate() {
        let result = cache.get_or_render_rbc(rbc, ImageFormat::Ppm)?;
        assert!(
            result.hit,
            "frame {index} must hit on the second pass, got key {}",
            result.key
        );
        assert_eq!(result.key, pass1_keys[index]);
        pass2_bytes.push(result.bytes);
    }
    assert_eq!(
        pass1_bytes, pass2_bytes,
        "bytes must be identical across passes"
    );

    // Every frame's cached bytes must equal direct backend execution + PPM.
    for (index, (program, rbc)) in programs.iter().zip(rbc_bytes.iter()).enumerate() {
        let (header, rgb) = execute_rbc(rbc)?;
        let encoded = encode_image(&rgb, header.width, header.height, ImageFormat::Ppm)?;
        assert_eq!(
            pass1_bytes[index], encoded,
            "frame {index} cached bytes must match direct execution"
        );
        assert_eq!(header, program.header);
    }

    // Sanity: distinct frame indices must produce distinct rendered outputs.
    for index in 1..pass1_bytes.len() {
        assert_ne!(
            pass1_bytes[index - 1],
            pass1_bytes[index],
            "adjacent frames must have distinct rendered output"
        );
    }

    // Sanity: the cache directory holds exactly the 60 final entries, with no
    // temp files left behind.
    let mut entries: Vec<String> = fs::read_dir(&cache_dir)?
        .map(|entry| -> Result<String, Box<dyn std::error::Error>> {
            Ok(entry?.file_name().to_string_lossy().into_owned())
        })
        .collect::<Result<_, _>>()?;
    entries.sort();
    let mut expected_keys = pass1_keys.clone();
    expected_keys.sort();
    assert_eq!(entries, expected_keys);
    assert!(entries.iter().all(|name| !name.starts_with(".tmp-")));

    fs::remove_dir_all(&cache_dir)?;
    Ok(())
}
