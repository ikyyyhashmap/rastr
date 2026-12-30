//! Deterministic fuzz and mutation stress tests for the Layer 0 codecs:
//! `.rbc` bitcode, `.rir` text assembly, and `.rseq` sequence containers.
//!
//! Every mutation is seeded and deterministic. Malformed inputs must return a
//! clean `IrError` (no panics, no hangs, no trusting attacker-declared counts
//! or lengths during allocation), while every valid payload must round-trip
//! and re-encode byte-identically.

use rastr_ir::{
    FrameHeader, FrameProgram, IrError, Op, Rational, Rgb, RseqWriter, SequenceContainer, asm,
    decode_rbc, decode_rseq, disasm, encode_rbc, encode_rseq, write_rseq_streaming,
};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io::Cursor;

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
        let bound_u64 = bound as u64;
        (self.next_u64() % bound_u64) as usize
    }
}

fn set_u16(bytes: &mut [u8], offset: usize, value: u16) -> Result<(), Box<dyn Error>> {
    let end = offset.checked_add(2).ok_or("u16 offset overflow")?;
    let slice = bytes.get_mut(offset..end).ok_or("u16 slice out of range")?;
    slice.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn set_u32(bytes: &mut [u8], offset: usize, value: u32) -> Result<(), Box<dyn Error>> {
    let end = offset.checked_add(4).ok_or("u32 offset overflow")?;
    let slice = bytes.get_mut(offset..end).ok_or("u32 slice out of range")?;
    slice.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn set_u64(bytes: &mut [u8], offset: usize, value: u64) -> Result<(), Box<dyn Error>> {
    let end = offset.checked_add(8).ok_or("u64 offset overflow")?;
    let slice = bytes.get_mut(offset..end).ok_or("u64 slice out of range")?;
    slice.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn header(width: u32, height: u32, frame_index: u64, num: u32, den: u32) -> FrameHeader {
    FrameHeader {
        width,
        height,
        frame_index,
        rate: Rational { num, den },
    }
}

fn program_all_ops() -> FrameProgram {
    FrameProgram {
        header: header(4, 3, 42, 30000, 1001),
        ops: vec![
            Op::Clear {
                rgb: Rgb([10, 20, 30]),
            },
            Op::FillSpan {
                offset: 0,
                count: 12,
                rgb: Rgb([1, 2, 3]),
            },
            Op::BlitRect {
                x: 1,
                y: 1,
                w: 2,
                h: 2,
                rgb: Rgb([255, 128, 0]),
            },
            Op::BlitPixels {
                offset: 0,
                stride: 4,
                w: 2,
                h: 1,
                pixels: vec![0, 1, 2, 3, 4, 5],
            },
        ],
    }
}

fn program_empty_ops() -> FrameProgram {
    FrameProgram {
        header: header(1, 1, 0, 1, 1),
        ops: vec![],
    }
}

fn program_empty_blit_pixels() -> FrameProgram {
    FrameProgram {
        header: header(2, 2, 0, 30, 1),
        ops: vec![Op::BlitPixels {
            offset: 0,
            stride: 0,
            w: 0,
            h: 0,
            pixels: vec![],
        }],
    }
}

fn program_zero_width_blit_pixels() -> FrameProgram {
    FrameProgram {
        header: header(2, 2, 0, 30, 1),
        ops: vec![Op::BlitPixels {
            offset: 0,
            stride: 2,
            w: 0,
            h: 2,
            pixels: vec![],
        }],
    }
}

fn program_only_blit_pixels() -> FrameProgram {
    FrameProgram {
        header: header(4, 3, 0, 30, 1),
        ops: vec![Op::BlitPixels {
            offset: 0,
            stride: 4,
            w: 2,
            h: 1,
            pixels: vec![0, 1, 2, 3, 4, 5],
        }],
    }
}

fn program_only_fill_span() -> FrameProgram {
    FrameProgram {
        header: header(4, 4, 0, 30, 1),
        ops: vec![Op::FillSpan {
            offset: 0,
            count: 16,
            rgb: Rgb([9, 8, 7]),
        }],
    }
}

fn program_only_blit_rect() -> FrameProgram {
    FrameProgram {
        header: header(4, 4, 0, 30, 1),
        ops: vec![Op::BlitRect {
            x: 1,
            y: 1,
            w: 2,
            h: 2,
            rgb: Rgb([3, 4, 5]),
        }],
    }
}

fn encode_program(program: &FrameProgram) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(encode_rbc(program)?)
}

fn colored_frame(index: u64, rgb: Rgb) -> Result<Vec<u8>, Box<dyn Error>> {
    encode_program(&FrameProgram {
        header: header(24, 24, index, 30, 1),
        ops: vec![Op::Clear { rgb }],
    })
}

fn compressible_frame(index: u64) -> Result<Vec<u8>, Box<dyn Error>> {
    let w = 24_u32;
    let h = 24_u32;
    let pixels = vec![42_u8; usize::try_from(w * h * 3)?];
    encode_program(&FrameProgram {
        header: header(w, h, index, 30, 1),
        ops: vec![
            Op::Clear {
                rgb: Rgb([10, 20, 30]),
            },
            Op::BlitPixels {
                offset: 0,
                stride: usize::try_from(w)?,
                w,
                h,
                pixels,
            },
        ],
    })
}

fn incompressible_frame(index: u64) -> Result<Vec<u8>, Box<dyn Error>> {
    let w = 24_u32;
    let h = 24_u32;
    let mut rng = SplitMix64::new(0x1234_5678_9abc_def0 ^ index);
    let mut pixels = Vec::with_capacity(usize::try_from(w * h * 3)?);
    for _ in 0..(w * h * 3) {
        pixels.push((rng.next_u64() >> 24) as u8);
    }
    encode_program(&FrameProgram {
        header: header(w, h, index, 30, 1),
        ops: vec![Op::BlitPixels {
            offset: 0,
            stride: usize::try_from(w)?,
            w,
            h,
            pixels,
        }],
    })
}

fn valid_rbc_programs() -> Vec<(&'static str, FrameProgram)> {
    vec![
        ("empty", program_empty_ops()),
        ("all_ops", program_all_ops()),
        ("only_blit_pixels", program_only_blit_pixels()),
        ("only_fill_span", program_only_fill_span()),
        ("only_blit_rect", program_only_blit_rect()),
    ]
}

#[test]
fn rbc_round_trip_is_canonical_and_rejects_invalid_programs() -> Result<(), Box<dyn Error>> {
    for (name, program) in valid_rbc_programs() {
        program
            .validate()
            .map_err(|error| format!("{name}: valid program failed validate: {error}"))?;
        let bytes_a = encode_program(&program)?;
        let bytes_b = encode_program(&program)?;
        assert_eq!(bytes_a, bytes_b, "{name}: encoding must be deterministic");
        let decoded =
            decode_rbc(&bytes_a).map_err(|error| format!("{name}: decode failed: {error}"))?;
        assert_eq!(decoded, program, "{name}: round-trip mismatch");
        assert_eq!(
            encode_program(&decoded)?,
            bytes_a,
            "{name}: re-encoding must be byte exact"
        );
    }

    // Invalid programs must be rejected before encoding.
    let zero_den = FrameProgram {
        header: header(1, 1, 0, 30, 0),
        ops: vec![],
    };
    assert!(matches!(
        encode_rbc(&zero_den),
        Err(IrError::ZeroRateDenominator)
    ));
    let zero_width = FrameProgram {
        header: header(0, 1, 0, 30, 1),
        ops: vec![],
    };
    assert!(matches!(encode_rbc(&zero_width), Err(IrError::ZeroWidth)));
    let zero_height = FrameProgram {
        header: header(1, 0, 0, 30, 1),
        ops: vec![],
    };
    assert!(matches!(encode_rbc(&zero_height), Err(IrError::ZeroHeight)));
    let overflow = FrameProgram {
        header: header(u32::MAX, u32::MAX, 0, 30, 1),
        ops: vec![],
    };
    assert!(matches!(
        encode_rbc(&overflow),
        Err(IrError::FramebufferSizeOverflow { .. })
    ));
    let bad_span = FrameProgram {
        header: header(2, 2, 0, 30, 1),
        ops: vec![Op::FillSpan {
            offset: usize::MAX,
            count: 1,
            rgb: Rgb([0, 0, 0]),
        }],
    };
    assert!(matches!(
        encode_rbc(&bad_span),
        Err(IrError::SpanArithmeticOverflow { .. })
    ));
    let bad_rect = FrameProgram {
        header: header(2, 2, 0, 30, 1),
        ops: vec![Op::BlitRect {
            x: 2,
            y: 0,
            w: 1,
            h: 1,
            rgb: Rgb([0, 0, 0]),
        }],
    };
    assert!(matches!(
        encode_rbc(&bad_rect),
        Err(IrError::BlitRectOutOfBounds { .. })
    ));
    let bad_pixels = FrameProgram {
        header: header(2, 2, 0, 30, 1),
        ops: vec![Op::BlitPixels {
            offset: 0,
            stride: 2,
            w: 2,
            h: 2,
            pixels: vec![0; 11],
        }],
    };
    assert!(matches!(
        encode_rbc(&bad_pixels),
        Err(IrError::BlitPixelsLengthMismatch { .. })
    ));
    Ok(())
}

#[test]
fn rbc_truncation_and_trailing_garbage_are_rejected() -> Result<(), Box<dyn Error>> {
    for (name, program) in valid_rbc_programs() {
        let bytes = encode_program(&program)?;
        for cut in 0..bytes.len() {
            let err = match decode_rbc(&bytes[..cut]) {
                Ok(_) => {
                    return Err(format!("{name}: truncation at {cut} decoded successfully").into());
                }
                Err(error) => error,
            };
            assert!(
                !err.to_string().is_empty(),
                "{name}: truncation at {cut} produced empty error message"
            );
        }
        for extra in 1..=4_usize {
            let mut with_garbage = bytes.clone();
            with_garbage.extend(std::iter::repeat_n(0xAA_u8, extra));
            match decode_rbc(&with_garbage) {
                Err(IrError::TrailingBytes { offset, count }) => {
                    assert_eq!(offset, bytes.len(), "{name}: trailing offset");
                    assert_eq!(count, extra, "{name}: trailing count");
                }
                other => {
                    return Err(
                        format!("{name}: trailing bytes must be rejected, got {other:?}").into(),
                    );
                }
            }
        }
        // Exact full input decodes.
        assert_eq!(decode_rbc(&bytes)?, program, "{name}: exact decode");
    }
    Ok(())
}

#[test]
fn rbc_header_opcode_count_and_length_mutations_are_guarded() -> Result<(), Box<dyn Error>> {
    let all_ops = encode_program(&program_all_ops())?;

    // Magic mutations.
    for position in 0..4 {
        let mut mutated = all_ops.clone();
        let byte = mutated
            .get_mut(position)
            .ok_or("magic position out of range")?;
        *byte ^= 0xFF;
        assert!(
            matches!(decode_rbc(&mutated), Err(IrError::BadMagic { .. })),
            "magic flip at {position} must be rejected"
        );
    }

    // Version mutations.
    for bad_version in [0_u16, 2, 0x7FFF, 0xFFFF] {
        let mut mutated = all_ops.clone();
        set_u16(&mut mutated, 4, bad_version)?;
        match decode_rbc(&mutated) {
            Err(IrError::UnsupportedVersion { found }) => assert_eq!(found, bad_version),
            other => {
                return Err(
                    format!("version {bad_version} must be rejected, got {other:?}").into(),
                );
            }
        }
    }

    // Header dimension/rate mutations.
    let mut zero_width = all_ops.clone();
    set_u32(&mut zero_width, 6, 0)?;
    assert!(matches!(decode_rbc(&zero_width), Err(IrError::ZeroWidth)));
    let mut zero_height = all_ops.clone();
    set_u32(&mut zero_height, 10, 0)?;
    assert!(matches!(decode_rbc(&zero_height), Err(IrError::ZeroHeight)));
    let mut zero_rate_den = all_ops.clone();
    set_u32(&mut zero_rate_den, 26, 0)?;
    assert!(matches!(
        decode_rbc(&zero_rate_den),
        Err(IrError::ZeroRateDenominator)
    ));

    // Lying op_count must be rejected before allocating.
    let mut huge_count = all_ops.clone();
    set_u32(&mut huge_count, 30, u32::MAX)?;
    match decode_rbc(&huge_count) {
        Err(IrError::UnexpectedEof { context, .. }) => {
            assert!(
                context.contains("op_count"),
                "expected op_count context, got `{context}`"
            );
        }
        other => {
            return Err(format!("lying op_count must be guarded, got {other:?}").into());
        }
    }
    let actual_ops = u32::try_from(program_all_ops().ops.len())?;
    for (count, label) in [
        (actual_ops - 1, "op_count - 1"),
        (actual_ops + 1, "op_count + 1"),
        (0, "op_count 0"),
    ] {
        let mut mutated = all_ops.clone();
        set_u32(&mut mutated, 30, count)?;
        assert!(decode_rbc(&mutated).is_err(), "{label} must fail cleanly");
    }

    // Unknown opcode tags at the first op position.
    for tag in [0x00_u8, 0x05, 0x7f, 0xff] {
        let mut mutated = all_ops.clone();
        let slot = mutated
            .get_mut(34)
            .ok_or("opcode tag offset out of range")?;
        *slot = tag;
        match decode_rbc(&mutated) {
            Err(IrError::UnknownOpcode { tag: found, offset }) => {
                assert_eq!(found, tag);
                assert_eq!(offset, 34);
            }
            other => {
                return Err(format!("unknown opcode {tag} must be rejected, got {other:?}").into());
            }
        }
    }

    // BlitPixels byte_len mutations: guard against huge lies and truncation.
    let pixels_bytes = encode_program(&program_only_blit_pixels())?;
    let actual_byte_len = 6_u64;
    for (bad_len, label) in [
        (u64::MAX, "byte_len u64::MAX"),
        (u64::try_from(usize::MAX)?, "byte_len usize::MAX"),
        (actual_byte_len + 1, "byte_len + 1"),
        (actual_byte_len - 1, "byte_len - 1"),
        (0, "byte_len 0"),
    ] {
        let mut mutated = pixels_bytes.clone();
        set_u64(&mut mutated, 59, bad_len)?;
        let error = match decode_rbc(&mutated) {
            Ok(_) => {
                return Err(format!("{label} must be rejected").into());
            }
            Err(error) => error,
        };
        assert!(
            !error.to_string().is_empty(),
            "{label} returned empty message"
        );
    }
    let mut huge_byte_len = pixels_bytes.clone();
    set_u64(&mut huge_byte_len, 59, u64::MAX)?;
    match decode_rbc(&huge_byte_len) {
        Err(IrError::UnexpectedEof { context, .. }) => {
            assert!(
                context.contains("pixel data"),
                "expected pixel data context, got `{context}`"
            );
        }
        other => {
            return Err(format!("lying byte_len must be guarded, got {other:?}").into());
        }
    }
    let mut huge_offset = pixels_bytes.clone();
    set_u64(&mut huge_offset, 35, u64::MAX)?;
    assert!(matches!(
        decode_rbc(&huge_offset),
        Err(IrError::BlitPixelsOutOfBounds { .. })
            | Err(IrError::BlitPixelsArithmeticOverflow { .. })
    ));
    let mut huge_stride = pixels_bytes.clone();
    set_u64(&mut huge_stride, 43, u64::MAX)?;
    // w=1,h=2 keeps the same 6-byte pixel buffer while making stride apply to
    // the second row, which overflows `usize`.
    set_u32(&mut huge_stride, 51, 1)?;
    set_u32(&mut huge_stride, 55, 2)?;
    assert!(matches!(
        decode_rbc(&huge_stride),
        Err(IrError::BlitPixelsArithmeticOverflow { .. })
    ));

    // FillSpan offset/count mutations.
    let span_bytes = encode_program(&program_only_fill_span())?;
    for (offset, value, label) in [
        (35_usize, u64::MAX, "fill_span offset"),
        (43_usize, u64::MAX, "fill_span count"),
    ] {
        let mut mutated = span_bytes.clone();
        set_u64(&mut mutated, offset, value)?;
        assert!(
            decode_rbc(&mutated).is_err(),
            "{label} overflow must be rejected"
        );
    }

    // BlitRect bounds mutations.
    let rect_bytes = encode_program(&program_only_blit_rect())?;
    for (offset, value, label) in [
        (35_usize, u32::MAX, "blit_rect x"),
        (39_usize, u32::MAX, "blit_rect y"),
        (43_usize, u32::MAX, "blit_rect w"),
        (47_usize, u32::MAX, "blit_rect h"),
    ] {
        let mut mutated = rect_bytes.clone();
        set_u32(&mut mutated, offset, value)?;
        assert!(
            decode_rbc(&mutated).is_err(),
            "{label} out of bounds must be rejected"
        );
    }
    Ok(())
}

#[test]
fn rbc_deterministic_byte_mutations_never_panic_and_stay_canonical() -> Result<(), Box<dyn Error>> {
    let base = encode_program(&program_all_ops())?;
    // Flip every byte position one at a time.
    for position in 0..base.len() {
        let mut mutated = base.clone();
        let slot = mutated.get_mut(position).ok_or("position out of range")?;
        *slot ^= 0x01;
        check_rbc_mutation(&base, &mutated)?;
    }
    // Deterministic random multi-byte flips.
    let mut rng = SplitMix64::new(0xC0DE_F00D_1234_5678);
    for iteration in 0..200 {
        let mut mutated = base.clone();
        let flips = 1 + rng.next_usize(3);
        for _ in 0..flips {
            let position = rng.next_usize(mutated.len());
            let mask = (rng.next_u64() as u8) | 0x01;
            let slot = mutated.get_mut(position).ok_or("position out of range")?;
            *slot ^= mask;
        }
        check_rbc_mutation(&base, &mutated)
            .map_err(|error| format!("iteration {iteration}: {error}"))?;
    }
    Ok(())
}

fn check_rbc_mutation(_base: &[u8], mutated: &[u8]) -> Result<(), Box<dyn Error>> {
    match decode_rbc(mutated) {
        Ok(program) => {
            program.validate()?;
            let reencoded = encode_rbc(&program)?;
            assert_eq!(
                reencoded, mutated,
                "any accepted .rbc mutation must already be canonical"
            );
        }
        Err(error) => {
            assert!(
                !error.to_string().is_empty(),
                "rejected .rbc mutation had an empty error message"
            );
        }
    }
    Ok(())
}

#[test]
fn rir_round_trip_and_text_mutations_are_clean() -> Result<(), Box<dyn Error>> {
    // Canonical ASCII text round-trip for all representative op layouts.
    for (name, program) in valid_rbc_programs() {
        let text = disasm(&program);
        assert!(text.ends_with('\n'), "{name}: disasm must end with newline");
        let parsed = asm(&text).map_err(|error| format!("{name}: asm failed: {error}"))?;
        assert_eq!(parsed, program, "{name}: text round-trip mismatch");
        assert_eq!(disasm(&parsed), text, "{name}: disasm/asm not stable");
        // Binary -> text -> binary stays byte exact.
        let bytes = encode_program(&program)?;
        let reparsed = asm(&text)?;
        assert_eq!(encode_program(&reparsed)?, bytes, "{name}: rbc->rir->rbc");
    }

    // Byte-boundary truncations must never panic; mid-token cuts are syntax
    // errors, complete-line prefixes are valid programs.
    let text = disasm(&program_all_ops());
    for cut in 0..text.len() {
        let prefix = text.get(..cut).ok_or("text prefix out of range")?;
        match asm(prefix) {
            Ok(program) => {
                program.validate()?;
            }
            Err(error) => {
                assert!(
                    !error.to_string().is_empty(),
                    "cut {cut} returned empty error"
                );
            }
        }
    }

    // Targeted text mutations with line contexts.
    let base = "\
rastr-ir 0
frame 0
rate 30/1
size 2x2
clear #000000
fill_span 0 4 #ffffff
blit_rect 0 0 2 2 #010203
blit_pixels 0 2 2 1 000102030405
";
    let valid = asm(base)?;
    assert_eq!(valid.header.frame_index, 0);
    let mutations = [
        (
            "bad magic",
            base.replace("rastr-ir 0", "rastr-ir 1"),
            1_usize,
        ),
        ("missing frame", base.replace("frame 0\n", ""), 2),
        (
            "duplicate frame",
            format!(
                "rastr-ir 0\nframe 0\nframe 1\n{}",
                &base["rastr-ir 0\nframe 0\n".len()..]
            ),
            3,
        ),
        (
            "rate before frame",
            base.replace("frame 0\nrate 30/1", "rate 30/1\nframe 0"),
            2,
        ),
        ("zero den", base.replace("rate 30/1", "rate 30/0"), 3),
        ("bad size zero", base.replace("size 2x2", "size 0x2"), 4),
        ("uppercase size X", base.replace("size 2x2", "size 2X2"), 4),
        (
            "unknown op",
            base.replace("clear #000000", "bogus #000000"),
            5,
        ),
        (
            "upper hex",
            base.replace("clear #000000", "clear #FFFFFF"),
            5,
        ),
        ("short hex", base.replace("clear #000000", "clear #fff"), 5),
        ("non hex", base.replace("clear #000000", "clear #zzzzzz"), 5),
        ("negative frame", base.replace("frame 0", "frame -1"), 2),
        ("plus frame", base.replace("frame 0", "frame +1"), 2),
        (
            "extra token",
            base.replace("clear #000000", "clear #000000 extra"),
            5,
        ),
        (
            "missing token",
            base.replace("fill_span 0 4 #ffffff", "fill_span 0 4"),
            6,
        ),
        (
            "odd hex pixels",
            base.replace("000102030405", "00010203040"),
            8,
        ),
        (
            "uppercase pixels",
            base.replace("000102030405", "00010203040F"),
            8,
        ),
        (
            "negative span",
            base.replace("fill_span 0 4", "fill_span -1 4"),
            6,
        ),
        ("trailing scalar", format!("{base}junk\n"), 9),
    ];
    for (label, mutated, expected_line) in mutations {
        match asm(&mutated) {
            Err(IrError::TextSyntax { line, message }) => {
                assert_eq!(line, expected_line, "{label}: wrong line number");
                assert!(!message.is_empty(), "{label}: empty message");
            }
            other => {
                return Err(format!(
                    "{label}: expected TextSyntax on line {expected_line}, got {other:?}"
                )
                .into());
            }
        }
    }
    let pixel_len_mismatch = base.replace("000102030405", "0001");
    assert!(matches!(
        asm(&pixel_len_mismatch),
        Err(IrError::BlitPixelsLengthMismatch { .. })
    ));
    let out_of_bounds_rect = base.replace("blit_rect 0 0 2 2", "blit_rect 1 1 2 2");
    assert!(matches!(
        asm(&out_of_bounds_rect),
        Err(IrError::BlitRectOutOfBounds { .. })
    ));

    // Lying huge dimensions are rejected by validation, not allocation.
    let huge_size = "rastr-ir 0\nframe 0\nrate 30/1\nsize 4294967295x4294967295\n";
    assert!(asm(huge_size).is_err());

    // Deterministic random ASCII mutations must never panic or hang.
    let mut rng = SplitMix64::new(0x0BAD_5EED_0BAD_5EED);
    let raw = text.as_bytes();
    for iteration in 0..200 {
        let mut mutated = raw.to_vec();
        let ops = 1 + rng.next_usize(3);
        for _ in 0..ops {
            let position = rng.next_usize(mutated.len());
            let choice = rng.next_u64() % 3;
            let slot = mutated.get_mut(position).ok_or("rir position")?;
            match choice {
                0 => *slot = b' ',
                1 => *slot = b'9',
                _ => *slot ^= 0x20,
            }
        }
        let candidate = String::from_utf8(mutated)?;
        match asm(&candidate) {
            Ok(program) => {
                program.validate()?;
                let canonical = disasm(&program);
                let reparsed = asm(&canonical).map_err(|error| {
                    format!(
                        "iteration {iteration}: accepted mutated .rir was not re-parseable: {error}\n{candidate}"
                    )
                })?;
                assert_eq!(
                    reparsed, program,
                    "iteration {iteration}: canonical mismatch"
                );
            }
            Err(error) => {
                assert!(!error.to_string().is_empty());
            }
        }
    }
    Ok(())
}

#[test]
fn rir_valid_empty_blit_pixels_round_trips() -> Result<(), Box<dyn Error>> {
    for (name, program) in [
        ("empty_pixels", program_empty_blit_pixels()),
        ("zero_width_pixels", program_zero_width_blit_pixels()),
    ] {
        program.validate()?;
        let text = disasm(&program);
        // KNOWN BUG: disasm() emits a trailing space for empty pixel payloads
        // (`blit_pixels 0 0 0 0 `), which asm() rejects as a 5-token line. Valid
        // programs with zero-size BlitPixels are therefore not losslessly
        // representable in `.rir`, contradicting the lossless `.rir` contract.
        assert!(
            text.contains("blit_pixels"),
            "{name}: expected blit_pixels line"
        );
        let parsed = asm(&text);
        assert!(
            matches!(parsed, Err(IrError::TextSyntax { line: 5, .. })),
            "{name}: documented `.rir` empty-blit_pixels lossiness: {parsed:?}"
        );
        // The binary codec itself still round-trips empty BlitPixels exactly.
        let bytes = encode_rbc(&program)?;
        assert_eq!(decode_rbc(&bytes)?, program, "{name}: .rbc round-trip");
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct RseqLayout {
    chunk_offsets: [usize; 2],
    table_offset: usize,
    audio_len_offset: usize,
    audio_offset: usize,
}

fn rseq_layout(container: &SequenceContainer) -> Result<RseqLayout, Box<dyn Error>> {
    assert_eq!(container.chunks.len(), 2, "test layout expects two chunks");
    assert_eq!(container.frame_chunks.first(), Some(&0));
    let first_stored = usize::try_from(container.chunk_compressed_lens[0])?;
    let second_stored = usize::try_from(container.chunk_compressed_lens[1])?;
    let first_offset = 34_usize;
    let second_offset = first_offset
        .checked_add(16)
        .and_then(|v| v.checked_add(first_stored))
        .ok_or("layout overflow")?;
    let table_offset = second_offset
        .checked_add(16)
        .and_then(|v| v.checked_add(second_stored))
        .ok_or("layout overflow")?;
    let frame_count = usize::try_from(container.frame_count)?;
    let table_bytes = frame_count.checked_mul(4).ok_or("table overflow")?;
    let audio_len_offset = table_offset
        .checked_add(table_bytes)
        .ok_or("layout overflow")?;
    let audio_offset = audio_len_offset.checked_add(8).ok_or("layout overflow")?;
    Ok(RseqLayout {
        chunk_offsets: [first_offset, second_offset],
        table_offset,
        audio_len_offset,
        audio_offset,
    })
}

fn mixed_sequence_frames() -> Result<Vec<Vec<u8>>, Box<dyn Error>> {
    let a = compressible_frame(0)?;
    let b = incompressible_frame(4)?;
    // Two unique chunks: A (compressible/compressed) and B (incompressible/raw).
    Ok(vec![
        a.clone(),
        b.clone(),
        a.clone(),
        a.clone(),
        b.clone(),
        b,
    ])
}

#[test]
fn rseq_round_trip_and_streaming_writer_parity() -> Result<(), Box<dyn Error>> {
    let audio = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00test-audio-payload";
    let frame_a = colored_frame(0, Rgb([10, 20, 30]))?;
    let frame_b = colored_frame(1, Rgb([40, 50, 60]))?;
    let frame_c = colored_frame(2, Rgb([70, 80, 90]))?;

    let all_same = vec![
        frame_a.clone(),
        frame_a.clone(),
        frame_a.clone(),
        frame_a.clone(),
    ];
    let dedup_one = vec![frame_a.clone(), frame_b.clone(), frame_a.clone()];
    let dedup_many = vec![
        frame_a.clone(),
        frame_b.clone(),
        frame_c.clone(),
        frame_a.clone(),
        frame_b.clone(),
        frame_a.clone(),
    ];
    let mixed = mixed_sequence_frames()?;
    let compressed_base = compressible_frame(100)?;
    let incompressible_base = incompressible_frame(101)?;
    let mut many = Vec::new();
    for index in 0..60_u64 {
        let choice = index % 5;
        match choice {
            0 => many.push(frame_a.clone()),
            1 => many.push(frame_b.clone()),
            2 => many.push(frame_c.clone()),
            3 => many.push(compressed_base.clone()),
            _ => many.push(incompressible_base.clone()),
        }
    }

    let cases: Vec<(&str, Vec<Vec<u8>>, u32, u64)> = vec![
        ("all_same", all_same, 1, 3),
        ("dedup_one", dedup_one, 2, 1),
        ("dedup_many", dedup_many, 3, 3),
        ("mixed_compressible_raw", mixed, 2, 4),
        ("sixty_frames", many, 5, 55),
    ];

    for (name, frames, expected_chunks, expected_dedup) in cases {
        for (audio_name, audio_opt) in [("silent", None), ("with_audio", Some(audio.as_slice()))] {
            let encoded_a = encode_rseq(&frames, audio_opt)?;
            let encoded_b = encode_rseq(&frames, audio_opt)?;
            assert_eq!(
                encoded_a, encoded_b,
                "{name}/{audio_name}: encode deterministic"
            );

            let container = decode_rseq(&encoded_a)?;
            assert_eq!(container.frame_count, frames.len() as u64, "{name}");
            assert_eq!(container.chunks.len(), expected_chunks as usize, "{name}");
            assert_eq!(
                container.audio_wav.as_deref(),
                audio_opt,
                "{name}/{audio_name}: audio round-trip"
            );
            assert_eq!(
                container.frame_chunks.len(),
                frames.len(),
                "{name}: table length"
            );
            for (index, frame) in frames.iter().enumerate() {
                assert_eq!(
                    container.frame_rbc(index as u64)?,
                    frame.as_slice(),
                    "{name}/{audio_name}: frame {index} mismatch"
                );
            }
            assert!(matches!(
                container.frame_rbc(frames.len() as u64),
                Err(IrError::FrameIndexOutOfRange { .. })
            ));
            assert_eq!(
                container.chunk_pool_raw_bytes(),
                container
                    .chunk_raw_lens
                    .iter()
                    .copied()
                    .fold(0_u64, u64::saturating_add)
            );
            assert_eq!(
                container.chunk_pool_compressed_bytes(),
                container
                    .chunk_compressed_lens
                    .iter()
                    .copied()
                    .fold(0_u64, u64::saturating_add)
            );

            // Streaming writer must be byte-identical with exact stats.
            let cursor = Cursor::new(Vec::new());
            let (cursor, stats) = write_rseq_streaming(cursor, &frames, audio_opt)?;
            assert_eq!(
                cursor.into_inner(),
                encoded_a,
                "{name}/{audio_name}: streaming byte mismatch"
            );
            assert_eq!(stats.frame_count, frames.len() as u64, "{name}");
            assert_eq!(stats.chunk_count, expected_chunks, "{name}");
            assert_eq!(stats.deduplicated_frames, expected_dedup, "{name}");

            // Manual RseqWriter push/finish must match as well.
            let mut writer = RseqWriter::new(Cursor::new(Vec::new()))?;
            for frame in &frames {
                writer.push_frame(frame)?;
            }
            let (cursor, manual_stats) = writer.finish(audio_opt)?;
            assert_eq!(
                cursor.into_inner(),
                encoded_a,
                "{name}/{audio_name}: manual writer mismatch"
            );
            assert_eq!(manual_stats, stats, "{name}/{audio_name}: stats mismatch");
        }
        // Empty audio slice is equivalent to silent.
        let silent = encode_rseq(&frames, None)?;
        let empty_audio = encode_rseq(&frames, Some(&[]))?;
        assert_eq!(silent, empty_audio, "{name}: empty audio must equal silent");
    }

    // Streaming writer error paths.
    let writer = RseqWriter::new(Cursor::new(Vec::new()))?;
    assert!(matches!(writer.finish(None), Err(IrError::EmptySequence)));

    let mut writer = RseqWriter::new(Cursor::new(Vec::new()))?;
    writer.push_frame(&frame_a)?;
    let mut bad_frame = frame_b.clone();
    let first = bad_frame.get_mut(0).ok_or("frame empty")?;
    *first = b'X';
    match writer.push_frame(&bad_frame) {
        Err(IrError::InvalidSequenceFrameRbc { frame_index, .. }) => assert_eq!(frame_index, 1),
        other => return Err(format!("expected invalid frame error, got {other:?}").into()),
    }

    let mut writer = RseqWriter::new(Cursor::new(Vec::new()))?;
    writer.push_frame(&frame_a)?;
    let mismatched = encode_program(&FrameProgram {
        header: header(9, 9, 1, 30, 1),
        ops: vec![],
    })?;
    assert!(matches!(
        writer.push_frame(&mismatched),
        Err(IrError::InconsistentSequenceFrame { frame_index: 1, .. })
    ));

    let mut writer = RseqWriter::new(Cursor::new(Vec::new()))?;
    writer.push_frame(&frame_a)?;
    assert!(matches!(
        writer.finish(Some(b"not-wave")),
        Err(IrError::SequenceFormat { .. })
    ));
    Ok(())
}

#[test]
fn rseq_writer_finish_leaves_writer_at_end_of_stream() -> Result<(), Box<dyn Error>> {
    let frames = vec![
        colored_frame(0, Rgb([10, 20, 30]))?,
        colored_frame(1, Rgb([40, 50, 60]))?,
        colored_frame(0, Rgb([10, 20, 30]))?,
    ];
    let audio = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00end-pos-audio";
    let mut writer = RseqWriter::new(Cursor::new(Vec::new()))?;
    for frame in &frames {
        writer.push_frame(frame)?;
    }
    let (cursor, stats) = writer.finish(Some(audio))?;
    let stream_len = cursor.get_ref().len();
    assert_eq!(stats.frame_count, 3);
    // KNOWN BUG: RseqWriter::finish seeks back to offset 0 to patch the header
    // and returns that writer without seeking back to the end, contradicting
    // its documented "positioned at the end of the stream" contract.
    assert_eq!(
        cursor.position() as usize,
        34,
        "documented bug: finish leaves position at 34"
    );
    assert!(stream_len > 34);
    Ok(())
}

#[test]
fn rseq_invalid_audio_and_empty_sequence_are_rejected() -> Result<(), Box<dyn Error>> {
    let frames = vec![colored_frame(0, Rgb([1, 2, 3]))?];
    assert!(matches!(
        encode_rseq(&[], None),
        Err(IrError::EmptySequence)
    ));
    for (label, bad_audio) in [
        ("short", &b"RIFF"[..]),
        ("wrong riff magic", &b"XIFF\x00\x00\x00\x00WAVEdata"[..]),
        ("wrong wave magic", &b"RIFF\x00\x00\x00\x00XXXXdata"[..]),
        ("zero length-ish", &b"RIFF\x00\x00\x00\x00WAV"[..]),
    ] {
        match encode_rseq(&frames, Some(bad_audio)) {
            Err(IrError::SequenceFormat { .. }) => {}
            other => {
                return Err(
                    format!("{label}: invalid audio must be rejected, got {other:?}").into(),
                );
            }
        }
        let mut writer = RseqWriter::new(Cursor::new(Vec::new()))?;
        writer.push_frame(&frames[0])?;
        assert!(
            writer.finish(Some(bad_audio)).is_err(),
            "{label}: streaming writer must reject invalid audio"
        );
    }
    Ok(())
}

#[test]
fn rseq_structural_mutations_are_guarded() -> Result<(), Box<dyn Error>> {
    let frames = mixed_sequence_frames()?;
    let audio = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00mutation-audio";
    let encoded = encode_rseq(&frames, Some(audio))?;
    let container = decode_rseq(&encoded)?;
    let layout = rseq_layout(&container)?;

    // Truncation at every byte boundary must fail cleanly.
    for cut in 0..encoded.len() {
        let error = match decode_rseq(&encoded[..cut]) {
            Ok(_) => return Err(format!("rseq truncation at {cut} decoded successfully").into()),
            Err(error) => error,
        };
        assert!(
            !error.to_string().is_empty(),
            "truncation at {cut} returned empty message"
        );
    }

    // Trailing garbage.
    for extra in 1..=8_usize {
        let mut trailing = encoded.clone();
        trailing.extend(std::iter::repeat_n(0xBB_u8, extra));
        match decode_rseq(&trailing) {
            Err(IrError::TrailingSequenceBytes { offset, count }) => {
                assert_eq!(offset, encoded.len());
                assert_eq!(count, extra);
            }
            other => return Err(format!("trailing bytes must fail, got {other:?}").into()),
        }
    }

    // Magic/version/header mutations.
    for position in 0..4 {
        let mut mutated = encoded.clone();
        let slot = mutated.get_mut(position).ok_or("magic slot")?;
        *slot ^= 0xFF;
        assert!(matches!(
            decode_rseq(&mutated),
            Err(IrError::BadSequenceMagic { .. })
        ));
    }
    for bad_version in [0_u16, 3, 0xFFFF] {
        let mut mutated = encoded.clone();
        set_u16(&mut mutated, 4, bad_version)?;
        match decode_rseq(&mutated) {
            Err(IrError::UnsupportedSequenceVersion { found }) => assert_eq!(found, bad_version),
            other => {
                return Err(format!("bad version must fail, got {other:?}").into());
            }
        }
    }
    for (offset, value, label) in [
        (6_usize, 0_u32, "width 0"),
        (10_usize, 0_u32, "height 0"),
        (18_usize, 0_u32, "fps_den 0"),
    ] {
        let mut mutated = encoded.clone();
        set_u32(&mut mutated, offset, value)?;
        assert!(
            matches!(
                decode_rseq(&mutated),
                Err(IrError::InvalidSequenceHeader { .. })
            ),
            "{label} must be rejected as invalid header"
        );
    }

    // Lying chunk_count / frame_count must be rejected before allocating.
    let mut huge_chunks = encoded.clone();
    set_u32(&mut huge_chunks, 30, u32::MAX)?;
    match decode_rseq(&huge_chunks) {
        Err(IrError::UnexpectedSequenceEof { context, .. }) => {
            assert!(
                context.contains("chunk pool"),
                "expected chunk pool context, got `{context}`"
            );
        }
        other => return Err(format!("lying chunk_count must be guarded, got {other:?}").into()),
    }
    for bad_chunks in [0_u32, 3_u32, u32::MAX - 1] {
        let mut mutated = encoded.clone();
        set_u32(&mut mutated, 30, bad_chunks)?;
        assert!(
            decode_rseq(&mutated).is_err(),
            "chunk_count {bad_chunks} must fail"
        );
    }
    for bad_frames in [
        u64::MAX,
        1_u64 << 40,
        container.frame_count - 1,
        container.frame_count + 1,
    ] {
        let mut mutated = encoded.clone();
        set_u64(&mut mutated, 22, bad_frames)?;
        assert!(
            decode_rseq(&mutated).is_err(),
            "frame_count {bad_frames} must fail cleanly"
        );
    }
    let mut huge_frames = encoded.clone();
    set_u64(&mut huge_frames, 22, u64::MAX)?;
    match decode_rseq(&huge_frames) {
        Err(IrError::SequenceSizeOverflow { context }) => {
            assert!(
                context.contains("frame index table"),
                "expected frame index table overflow, got `{context}`"
            );
        }
        Err(IrError::UnexpectedSequenceEof { .. }) => {}
        other => return Err(format!("lying frame_count must be guarded, got {other:?}").into()),
    }

    // Chunk metadata lies.
    let first_chunk = layout.chunk_offsets[0];
    let second_chunk = layout.chunk_offsets[1];

    // compressed_len > raw_len.
    let mut too_big = encoded.clone();
    set_u64(&mut too_big, first_chunk + 8, 1_u64 << 20)?;
    assert!(matches!(
        decode_rseq(&too_big),
        Err(IrError::SequenceFormat { .. })
    ));
    // compressed_len == 0.
    let mut zero_compressed = encoded.clone();
    set_u64(&mut zero_compressed, first_chunk + 8, 0)?;
    assert!(matches!(
        decode_rseq(&zero_compressed),
        Err(IrError::SequenceFormat { .. })
    ));
    // compressed_len huge with raw_len also huge -> EOF guard, no allocation.
    let mut both_huge = encoded.clone();
    set_u64(&mut both_huge, first_chunk, u64::MAX)?;
    set_u64(&mut both_huge, first_chunk + 8, u64::MAX)?;
    match decode_rseq(&both_huge) {
        Err(IrError::UnexpectedSequenceEof { context, .. }) => {
            assert!(
                context.contains("chunk payload"),
                "expected chunk payload context, got `{context}`"
            );
        }
        other => return Err(format!("huge chunk lengths must be guarded, got {other:?}").into()),
    }
    // raw_len lying huge with a small stored Zstd frame: mismatch is detected
    // after bounded decompression, never by allocating raw_len bytes.
    let mut lying_raw = encoded.clone();
    set_u64(&mut lying_raw, first_chunk, u64::MAX)?;
    match decode_rseq(&lying_raw) {
        Err(IrError::SequenceChunkDecompression { .. }) => {}
        other => {
            return Err(format!(
                "lying raw_len must fail decompression length check, got {other:?}"
            )
            .into());
        }
    }
    // Second chunk is stored raw; pretending raw_len is huge forces it down the
    // compressed path, which must fail cleanly on invalid Zstd magic.
    let mut raw_lying_compressed = encoded.clone();
    set_u64(&mut raw_lying_compressed, second_chunk, u64::MAX)?;
    match decode_rseq(&raw_lying_compressed) {
        Err(IrError::SequenceChunkDecompression { chunk_index, .. }) => assert_eq!(chunk_index, 1),
        other => {
            return Err(
                format!("raw chunk with lying raw_len must fail cleanly, got {other:?}").into(),
            );
        }
    }

    // Corrupt Zstd payload of first chunk and raw payload of second chunk.
    let first_compressed_len = usize::try_from(container.chunk_compressed_lens[0])?;
    let first_payload = first_chunk + 16;
    for delta in [
        0_usize,
        first_compressed_len / 2,
        first_compressed_len.saturating_sub(1),
    ] {
        let mut corrupt = encoded.clone();
        let position = first_payload + delta;
        let slot = corrupt.get_mut(position).ok_or("zstd payload slot")?;
        *slot ^= 0xFF;
        assert!(
            decode_rseq(&corrupt).is_err(),
            "corrupt zstd byte at {delta} must fail"
        );
    }
    let second_payload = second_chunk + 16;
    let mut corrupt_raw = encoded.clone();
    let slot = corrupt_raw
        .get_mut(second_payload)
        .ok_or("raw payload slot")?;
    *slot ^= 0x55;
    assert!(matches!(
        decode_rseq(&corrupt_raw),
        Err(IrError::SequenceChunkCorrupt { chunk_index: 1, .. })
            | Err(IrError::SequenceChunkCanvasMismatch { chunk_index: 1, .. })
    ));
    assert_eq!(
        container.chunk_compressed_lens[1], container.chunk_raw_lens[1],
        "incompressible chunk must be stored raw"
    );

    // Out-of-range frame table entry.
    let mut bad_table = encoded.clone();
    set_u32(&mut bad_table, layout.table_offset, 999)?;
    assert!(matches!(
        decode_rseq(&bad_table),
        Err(IrError::ChunkIndexOutOfRange {
            frame_index: 0,
            chunk_index: 999,
            chunk_count: 2
        })
    ));

    // Audio mutations.
    let audio_bytes_len = u64::try_from(audio.len())?;
    let mut bad_riff = encoded.clone();
    let slot = bad_riff.get_mut(layout.audio_offset).ok_or("audio byte")?;
    *slot = b'X';
    assert!(matches!(
        decode_rseq(&bad_riff),
        Err(IrError::SequenceFormat { .. })
    ));
    let mut bad_wave = encoded.clone();
    let slot = bad_wave
        .get_mut(layout.audio_offset + 8)
        .ok_or("audio wave byte")?;
    *slot = b'X';
    assert!(matches!(
        decode_rseq(&bad_wave),
        Err(IrError::SequenceFormat { .. })
    ));
    let mut huge_audio = encoded.clone();
    set_u64(&mut huge_audio, layout.audio_len_offset, u64::MAX)?;
    match decode_rseq(&huge_audio) {
        Err(IrError::UnexpectedSequenceEof { context, .. }) => {
            assert!(
                context.contains("audio payload"),
                "expected audio payload context, got `{context}`"
            );
        }
        other => return Err(format!("lying audio_len must be guarded, got {other:?}").into()),
    }
    let mut short_audio = encoded.clone();
    set_u64(&mut short_audio, layout.audio_len_offset, 11)?;
    assert!(decode_rseq(&short_audio).is_err());
    let mut short_valid_audio = encoded.clone();
    set_u64(&mut short_valid_audio, layout.audio_len_offset, 12)?;
    assert!(matches!(
        decode_rseq(&short_valid_audio),
        Err(IrError::TrailingSequenceBytes { .. })
    ));
    let mut zero_audio = encoded.clone();
    set_u64(&mut zero_audio, layout.audio_len_offset, 0)?;
    assert!(matches!(
        decode_rseq(&zero_audio),
        Err(IrError::TrailingSequenceBytes { .. })
    ));
    assert!(audio_bytes_len >= 12);
    Ok(())
}

fn encode_v1_uncompressed(frames: &[Vec<u8>]) -> Result<Vec<u8>, Box<dyn Error>> {
    let first = decode_rbc(&frames[0])?;
    let frame_count = u64::try_from(frames.len())?;
    let chunk_count = u32::try_from(frames.len())?;
    let mut out = Vec::new();
    out.extend_from_slice(b"RSEQ");
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&first.header.width.to_le_bytes());
    out.extend_from_slice(&first.header.height.to_le_bytes());
    out.extend_from_slice(&first.header.rate.num.to_le_bytes());
    out.extend_from_slice(&first.header.rate.den.to_le_bytes());
    out.extend_from_slice(&frame_count.to_le_bytes());
    out.extend_from_slice(&chunk_count.to_le_bytes());
    for frame in frames {
        let len = u64::try_from(frame.len())?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(frame);
    }
    for index in 0..chunk_count {
        out.extend_from_slice(&index.to_le_bytes());
    }
    out.extend_from_slice(&0_u64.to_le_bytes());
    Ok(out)
}

#[test]
fn rseq_legacy_v1_container_mutations_are_guarded() -> Result<(), Box<dyn Error>> {
    let frames = vec![
        colored_frame(0, Rgb([10, 20, 30]))?,
        colored_frame(1, Rgb([40, 50, 60]))?,
    ];
    let v1 = encode_v1_uncompressed(&frames)?;
    let container = decode_rseq(&v1)?;
    assert_eq!(container.frame_count, 2);
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!(container.frame_rbc(index as u64)?, frame.as_slice());
    }
    for cut in 0..v1.len() {
        assert!(decode_rseq(&v1[..cut]).is_err(), "v1 cut {cut}");
    }
    // Lying v1 chunk byte_len guard.
    let mut lying_len = v1.clone();
    set_u64(&mut lying_len, 34, u64::MAX)?;
    match decode_rseq(&lying_len) {
        Err(IrError::UnexpectedSequenceEof { context, .. }) => {
            assert!(context.contains("chunk payload"));
        }
        other => return Err(format!("v1 lying byte_len must be guarded, got {other:?}").into()),
    }
    // Lying v1 chunk_count guard.
    let mut lying_count = v1.clone();
    set_u32(&mut lying_count, 30, u32::MAX)?;
    match decode_rseq(&lying_count) {
        Err(IrError::UnexpectedSequenceEof { context, .. }) => {
            assert!(context.contains("chunk pool"));
        }
        other => return Err(format!("v1 lying chunk_count must be guarded, got {other:?}").into()),
    }
    // Corrupt v1 chunk payload.
    let mut corrupt = v1.clone();
    let slot = corrupt.get_mut(34 + 8).ok_or("v1 payload slot")?;
    *slot = b'X';
    assert!(matches!(
        decode_rseq(&corrupt),
        Err(IrError::SequenceChunkCorrupt { chunk_index: 0, .. })
    ));
    Ok(())
}

#[test]
fn rseq_deterministic_byte_mutations_never_panic() -> Result<(), Box<dyn Error>> {
    let frames = vec![
        compressible_frame(0)?,
        incompressible_frame(1)?,
        compressible_frame(0)?,
    ];
    let audio = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00fuzz-audio";
    let base = encode_rseq(&frames, Some(audio))?;
    // Single-byte flips across every position.
    for position in 0..base.len() {
        let mut mutated = base.clone();
        let slot = mutated.get_mut(position).ok_or("rseq slot")?;
        *slot ^= 0x01;
        check_rseq_mutation(&mutated)?;
    }
    let mut rng = SplitMix64::new(0x5EED_5EED_5EED_5EED);
    for iteration in 0..200 {
        let mut mutated = base.clone();
        let position = rng.next_usize(mutated.len());
        let mask = (rng.next_u64() as u8) | 0x01;
        let slot = mutated.get_mut(position).ok_or("rseq slot")?;
        *slot ^= mask;
        check_rseq_mutation(&mutated).map_err(|error| format!("iteration {iteration}: {error}"))?;
    }
    Ok(())
}

fn check_rseq_mutation(mutated: &[u8]) -> Result<(), Box<dyn Error>> {
    match decode_rseq(mutated) {
        Ok(container) => {
            // Anything accepted must expose all declared frames cleanly.
            for index in 0..container.frame_count {
                let _ = container.frame_rbc(index)?;
            }
            assert!(container.frame_rbc(container.frame_count).is_err());
            let _ = container.audio_bytes();
            let _ = container.chunk_pool_raw_bytes();
            let _ = container.chunk_pool_compressed_bytes();
        }
        Err(error) => {
            assert!(
                !error.to_string().is_empty(),
                "rejected .rseq mutation had empty error message"
            );
        }
    }
    Ok(())
}

#[test]
fn sequence_container_frame_rbc_bounds_are_checked() -> Result<(), Box<dyn Error>> {
    let container = SequenceContainer {
        width: 2,
        height: 2,
        fps_num: 30,
        fps_den: 1,
        frame_count: 2,
        chunks: vec![vec![1, 2, 3]],
        chunk_raw_lens: vec![3],
        chunk_compressed_lens: vec![3],
        frame_chunks: vec![0, 7],
        audio_wav: None,
    };
    assert!(matches!(
        container.frame_rbc(2),
        Err(IrError::FrameIndexOutOfRange { .. })
    ));
    assert_eq!(container.frame_rbc(0)?, &[1_u8, 2, 3][..]);
    assert!(matches!(
        container.frame_rbc(1),
        Err(IrError::ChunkIndexOutOfRange {
            frame_index: 1,
            chunk_index: 7,
            chunk_count: 1
        })
    ));
    assert_eq!(container.chunk_pool_raw_bytes(), 3);
    assert_eq!(container.chunk_pool_compressed_bytes(), 3);
    Ok(())
}

#[test]
fn rseq_many_unique_frames_round_trip_is_deterministic() -> Result<(), Box<dyn Error>> {
    // 55 unique frames exercise the multi-chunk table and streaming writer.
    let mut frames = Vec::new();
    for index in 0..55_u64 {
        let rgb = Rgb([
            (index as u8).wrapping_mul(17),
            (index as u8).wrapping_mul(29),
            (index as u8).wrapping_mul(43),
        ]);
        frames.push(colored_frame(index, rgb)?);
    }
    let encoded_a = encode_rseq(&frames, None)?;
    let encoded_b = encode_rseq(&frames, None)?;
    assert_eq!(encoded_a, encoded_b);
    let container = decode_rseq(&encoded_a)?;
    assert_eq!(container.frame_count, 55);
    assert_eq!(container.chunks.len(), 55);
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!(container.frame_rbc(index as u64)?, frame.as_slice());
    }
    let (cursor, stats) = write_rseq_streaming(Cursor::new(Vec::new()), &frames, None)?;
    assert_eq!(cursor.into_inner(), encoded_a);
    assert_eq!(stats.frame_count, 55);
    assert_eq!(stats.chunk_count, 55);
    assert_eq!(stats.deduplicated_frames, 0);
    Ok(())
}

fn codec_fingerprint(programs: &[FrameProgram], frames: &[Vec<u8>]) -> Result<String, String> {
    let mut digest = Sha256::new();
    for (index, (program, frame_rbc)) in programs.iter().zip(frames.iter()).enumerate() {
        let encoded =
            encode_rbc(program).map_err(|error| format!("frame {index} encode: {error}"))?;
        if &encoded != frame_rbc {
            return Err(format!("frame {index}: encoded bytes mismatch fixture"));
        }
        let decoded =
            decode_rbc(&encoded).map_err(|error| format!("frame {index} decode: {error}"))?;
        if &decoded != program {
            return Err(format!("frame {index}: decode round-trip mismatch"));
        }
        let text = disasm(program);
        let assembled = asm(&text).map_err(|error| format!("frame {index} asm: {error}"))?;
        if &assembled != program {
            return Err(format!("frame {index}: rir round-trip mismatch"));
        }
        digest.update(b"rbc");
        digest.update(&encoded);
        digest.update(b"rir");
        digest.update(text.as_bytes());
    }
    let audio = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00race-audio";
    let rseq = encode_rseq(frames, Some(audio)).map_err(|error| format!("rseq encode: {error}"))?;
    let container = decode_rseq(&rseq).map_err(|error| format!("rseq decode: {error}"))?;
    if container.frame_count != frames.len() as u64 {
        return Err("rseq frame count mismatch".to_string());
    }
    for (index, frame) in frames.iter().enumerate() {
        let decoded = container
            .frame_rbc(index as u64)
            .map_err(|error| format!("rseq frame {index}: {error}"))?;
        if decoded != frame.as_slice() {
            return Err(format!("rseq frame {index}: payload mismatch"));
        }
        digest.update(b"rseq-frame");
        digest.update(decoded);
    }
    let (cursor, stats) = write_rseq_streaming(Cursor::new(Vec::new()), frames, Some(audio))
        .map_err(|error| format!("rseq streaming: {error}"))?;
    if cursor.into_inner() != rseq {
        return Err("rseq streaming bytes mismatch".to_string());
    }
    digest.update(b"rseq");
    digest.update(&rseq);
    digest.update(stats.frame_count.to_le_bytes());
    digest.update(stats.chunk_count.to_le_bytes());
    digest.update(stats.deduplicated_frames.to_le_bytes());
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in digest.finalize() {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    Ok(out)
}

#[test]
fn codec_concurrent_jobs_1_2_4_8_12_match_single_thread_sha256() -> Result<(), Box<dyn Error>> {
    // Deterministic mixed corpus: unique and duplicate frames, compressible and
    // incompressible chunks, exercising .rbc/.rir/.rseq concurrently.
    let mut programs = Vec::new();
    let mut frames = Vec::new();
    for index in 0..18_u64 {
        let rgb = Rgb([
            (index as u8).wrapping_mul(13),
            (index as u8).wrapping_mul(29),
            (index as u8).wrapping_mul(47),
        ]);
        let frame = match index % 6 {
            0 => {
                let program = FrameProgram {
                    header: header(24, 24, index, 30000, 1001),
                    ops: vec![Op::Clear { rgb }],
                };
                let bytes = encode_rbc(&program)?;
                (program, bytes)
            }
            1 => {
                let mut pixels = Vec::with_capacity(24 * 24 * 3);
                for offset in 0..(24 * 24 * 3) {
                    pixels.push((offset as u8).wrapping_mul(37));
                }
                let program = FrameProgram {
                    header: header(24, 24, index, 30000, 1001),
                    ops: vec![
                        Op::Clear { rgb },
                        Op::BlitPixels {
                            offset: 0,
                            stride: 24,
                            w: 24,
                            h: 24,
                            pixels,
                        },
                    ],
                };
                let bytes = encode_rbc(&program)?;
                (program, bytes)
            }
            2 => (
                FrameProgram {
                    header: header(24, 24, index, 30000, 1001),
                    ops: vec![Op::FillSpan {
                        offset: 0,
                        count: 24 * 24,
                        rgb,
                    }],
                },
                Vec::new(),
            ),
            3 => (
                FrameProgram {
                    header: header(24, 24, index, 30000, 1001),
                    ops: vec![Op::BlitRect {
                        x: 1,
                        y: 1,
                        w: 22,
                        h: 22,
                        rgb,
                    }],
                },
                Vec::new(),
            ),
            4 => (
                FrameProgram {
                    header: header(24, 24, 0, 30000, 1001),
                    ops: vec![],
                },
                Vec::new(),
            ),
            _ => (
                FrameProgram {
                    header: header(24, 24, 0, 30000, 1001),
                    ops: vec![],
                },
                Vec::new(),
            ),
        };
        let (program, bytes) = frame;
        let bytes = if bytes.is_empty() {
            encode_rbc(&program)?
        } else {
            bytes
        };
        programs.push(program);
        frames.push(bytes);
    }
    // Also add every 4th frame twice to create non-trivial dedup.
    let mut dedup_programs = Vec::new();
    let mut dedup_frames = Vec::new();
    for (index, (program, frame)) in programs.iter().zip(frames.iter()).enumerate() {
        dedup_programs.push(program.clone());
        dedup_frames.push(frame.clone());
        if index % 4 == 0 {
            dedup_programs.push(program.clone());
            dedup_frames.push(frame.clone());
        }
    }
    let reference = codec_fingerprint(&dedup_programs, &dedup_frames)
        .map_err(|error| format!("reference fingerprint: {error}"))?;
    for jobs in [1_usize, 2, 4, 8, 12] {
        for repeat in 0..2 {
            let outcomes: Vec<Result<String, String>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(jobs);
                for worker in 0..jobs {
                    let programs_ref = &dedup_programs;
                    let frames_ref = &dedup_frames;
                    let reference_ref = &reference;
                    handles.push(scope.spawn(move || -> Result<String, String> {
                        let digest = codec_fingerprint(programs_ref, frames_ref)?;
                        if &digest != reference_ref {
                            return Err(format!(
                                "worker {worker}: fingerprint {digest} != {reference_ref}"
                            ));
                        }
                        Ok(digest)
                    }));
                }
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .map_err(|_| format!("worker panicked for jobs={jobs}"))
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|joined| joined.flatten())
                    .collect()
            });
            let mut ok_count = 0_usize;
            for outcome in outcomes {
                match outcome {
                    Ok(digest) => {
                        assert_eq!(digest, reference, "jobs={jobs} repeat={repeat}");
                        ok_count += 1;
                    }
                    Err(error) => {
                        return Err(format!("jobs={jobs} repeat={repeat}: {error}").into());
                    }
                }
            }
            assert_eq!(ok_count, jobs);
        }
    }
    Ok(())
}

#[test]
fn rseq_decode_rejects_malformed_riff_wave_audio_lengths_and_magics() -> Result<(), Box<dyn Error>>
{
    let frames = vec![
        colored_frame(0, Rgb([1, 2, 3]))?,
        colored_frame(0, Rgb([1, 2, 3]))?,
        colored_frame(1, Rgb([4, 5, 6]))?,
    ];
    // Exact 12-byte minimal valid RIFF/WAVE payload is accepted.
    let minimal_audio = b"RIFF\x00\x00\x00\x00WAVE";
    let accepted = encode_rseq(&frames, Some(minimal_audio))?;
    let container = decode_rseq(&accepted)?;
    assert_eq!(container.audio_bytes(), Some(minimal_audio.as_slice()));

    // All short non-zero audio lengths 1..=11 must be rejected on decode.
    let encoded = encode_rseq(
        &frames,
        Some(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00audio"),
    )?;
    // Locate audio_len by decoding the container and walking its layout.
    let decoded = decode_rseq(&encoded)?;
    let audio = decoded
        .audio_bytes()
        .ok_or("encoded sequence missing audio")?;
    let audio_offset = encoded
        .windows(audio.len())
        .position(|window| window == audio)
        .ok_or("audio payload offset not found")?;
    let audio_len_offset = audio_offset
        .checked_sub(8)
        .ok_or("audio_len offset underflow")?;
    for short_len in 1_u64..12 {
        let mut mutated = encoded.clone();
        set_u64(&mut mutated, audio_len_offset, short_len)?;
        assert!(
            matches!(decode_rseq(&mutated), Err(IrError::SequenceFormat { .. })),
            "audio_len {short_len} must fail SequenceFormat"
        );
    }
    let audio_bytes = audio;
    let invalid_audio_cases = vec![
        b"XIFF\x00\x00\x00\x00WAVE".to_vec(),
        b"RIFF\x00\x00\x00\x00XXXX".to_vec(),
        b"riff\x00\x00\x00\x00WAVE".to_vec(),
        b"RIFF\x00\x00\x00\x00wave".to_vec(),
        b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00".to_vec(),
    ];
    for bad_audio in invalid_audio_cases {
        let mut mutated = encoded.clone();
        let end = audio_offset
            .checked_add(bad_audio.len())
            .ok_or("audio mutation end overflow")?;
        if end > mutated.len() || bad_audio.len() > audio_bytes.len() {
            return Err("bad audio fixture longer than encoded audio".into());
        }
        mutated
            .get_mut(audio_offset..end)
            .ok_or("audio mutation range")?
            .copy_from_slice(&bad_audio);
        assert!(
            matches!(decode_rseq(&mutated), Err(IrError::SequenceFormat { .. })),
            "malformed RIFF/WAVE payload must be rejected"
        );
    }
    Ok(())
}
