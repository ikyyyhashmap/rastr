//! Lossless human-readable text format (`.rir`) for [`FrameProgram`].
//!
//! The format is a strict 1-to-1 projection of the Layer 0 IR: no implicit
//! defaults, no floats, no syntactic sugar, and every value decimal or explicit
//! lowercase `#rrggbb` hex.
//!
//! Canonical layout:
//!
//! ```text
//! rastr-ir 0
//! frame 7
//! rate 24/1
//! size 3x3
//! clear #0a141e
//! fill_span 0 9 #010203
//! blit_rect 1 1 2 2 #c86432
//! blit_pixels 0 3 2 2 000102030405060708090a0b
//! ```
//!
//! Rules:
//! - Line 1 must be `rastr-ir 0` (format identifier and schema version).
//! - The next three lines must be `frame <u64>`, `rate <num>/<den>`, and
//!   `size <w>x<h>`, in that order, with no duplicates or omissions.
//! - Each remaining non-empty line is exactly one operation.
//! - Blank lines and `#`-prefixed comment lines are ignored. `#` inside an op
//!   line is a color token, never a comment.
//! - `disasm` emits the canonical layout with a single trailing newline and no
//!   comments or blank lines.

use crate::{FrameHeader, FrameProgram, IrError, Op, Rational, Rgb};

/// First line of every `.rir` document.
pub const RIR_MAGIC: &str = "rastr-ir 0";

const RIR_MAGIC_TOKENS: [&str; 2] = ["rastr-ir", "0"];

/// Renders `program` as canonical `.rir` text.
///
/// The output is deterministic and ends with exactly one trailing newline.
pub fn disasm(program: &FrameProgram) -> String {
    let mut out = String::new();
    out.push_str(RIR_MAGIC);
    out.push('\n');
    out.push_str(&format!("frame {}\n", program.header.frame_index));
    out.push_str(&format!(
        "rate {}/{}\n",
        program.header.rate.num, program.header.rate.den
    ));
    out.push_str(&format!(
        "size {}x{}\n",
        program.header.width, program.header.height
    ));
    for op in &program.ops {
        match op {
            Op::Clear { rgb } => {
                out.push_str(&format!("clear {}\n", format_rgb(*rgb)));
            }
            Op::FillSpan { offset, count, rgb } => {
                out.push_str(&format!(
                    "fill_span {} {} {}\n",
                    offset,
                    count,
                    format_rgb(*rgb)
                ));
            }
            Op::BlitRect { x, y, w, h, rgb } => {
                out.push_str(&format!(
                    "blit_rect {} {} {} {} {}\n",
                    x,
                    y,
                    w,
                    h,
                    format_rgb(*rgb)
                ));
            }
            Op::BlitPixels {
                offset,
                stride,
                w,
                h,
                pixels,
            } => {
                out.push_str(&format!(
                    "blit_pixels {} {} {} {} {}\n",
                    offset,
                    stride,
                    w,
                    h,
                    format_hex_bytes(pixels)
                ));
            }
        }
    }
    out
}

/// Parses `.rir` text into a validated [`FrameProgram`].
///
/// Errors include the 1-based line number and an actionable message.
pub fn asm(text: &str) -> Result<FrameProgram, IrError> {
    let mut frame: Option<u64> = None;
    let mut rate: Option<Rational> = None;
    let mut size: Option<(u32, u32)> = None;
    let mut magic_seen = false;
    let mut ops: Vec<Op> = Vec::new();

    for (line_index, raw_line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();

        if !magic_seen {
            if tokens.as_slice() != RIR_MAGIC_TOKENS {
                return Err(IrError::TextSyntax {
                    line: line_number,
                    message: format!("expected first directive `{RIR_MAGIC}`, found `{line}`"),
                });
            }
            magic_seen = true;
            continue;
        }

        // Once operations begin, header directives are no longer accepted.
        match tokens[0] {
            "frame" => {
                if frame.is_some() {
                    return Err(text_error(line_number, "duplicate `frame` directive"));
                }
                if !ops.is_empty() {
                    return Err(text_error(
                        line_number,
                        "`frame` directive must precede all operations",
                    ));
                }
                expect_token_count(&tokens, 2, line_number, "frame <index>")?;
                frame = Some(parse_u64(tokens[1], line_number, "frame index")?);
            }
            "rate" => {
                if rate.is_some() {
                    return Err(text_error(line_number, "duplicate `rate` directive"));
                }
                if frame.is_none() {
                    return Err(text_error(line_number, "`rate` must follow `frame`"));
                }
                if !ops.is_empty() {
                    return Err(text_error(
                        line_number,
                        "`rate` directive must precede all operations",
                    ));
                }
                expect_token_count(&tokens, 2, line_number, "rate <num>/<den>")?;
                rate = Some(parse_rate(tokens[1], line_number)?);
            }
            "size" => {
                if size.is_some() {
                    return Err(text_error(line_number, "duplicate `size` directive"));
                }
                if rate.is_none() {
                    return Err(text_error(line_number, "`size` must follow `rate`"));
                }
                if !ops.is_empty() {
                    return Err(text_error(
                        line_number,
                        "`size` directive must precede all operations",
                    ));
                }
                expect_token_count(&tokens, 2, line_number, "size <width>x<height>")?;
                let (width, height) = parse_size(tokens[1], line_number)?;
                // Validate the dimensions eagerly so ops are checked against
                // a non-zero, overflow-free framebuffer.
                if width == 0 {
                    return Err(text_error(line_number, "frame width must be non-zero"));
                }
                if height == 0 {
                    return Err(text_error(line_number, "frame height must be non-zero"));
                }
                size = Some((width, height));
            }
            _ => {
                if frame.is_none() || rate.is_none() || size.is_none() {
                    return Err(text_error(
                        line_number,
                        format!(
                            "unexpected directive `{}` before complete header \
                             (`frame`, `rate`, `size` required in order)",
                            tokens[0]
                        ),
                    ));
                }
                ops.push(parse_op(&tokens, line_number)?);
            }
        }
    }

    if !magic_seen {
        return Err(text_error(1, format!("missing `{RIR_MAGIC}` header")));
    }
    let frame_index = frame.ok_or_else(|| text_error(1, "missing `frame` directive"))?;
    let rate = rate.ok_or_else(|| text_error(1, "missing `rate` directive"))?;
    let (width, height) = size.ok_or_else(|| text_error(1, "missing `size` directive"))?;

    let program = FrameProgram {
        header: FrameHeader {
            width,
            height,
            frame_index,
            rate,
        },
        ops,
    };
    program.validate()?;
    Ok(program)
}

fn text_error(line: usize, message: impl Into<String>) -> IrError {
    IrError::TextSyntax {
        line,
        message: message.into(),
    }
}

fn expect_token_count(
    tokens: &[&str],
    expected: usize,
    line: usize,
    usage: &str,
) -> Result<(), IrError> {
    if tokens.len() != expected {
        return Err(text_error(
            line,
            format!(
                "expected {} token(s) for `{usage}`, found {}",
                expected,
                tokens.len()
            ),
        ));
    }
    Ok(())
}

fn parse_u64(token: &str, line: usize, what: &str) -> Result<u64, IrError> {
    if token.starts_with('+') || token.starts_with('-') {
        return Err(text_error(
            line,
            format!("invalid {what} `{token}`: sign prefix is not allowed"),
        ));
    }
    token.parse::<u64>().map_err(|_| {
        text_error(
            line,
            format!("invalid {what} `{token}`: expected decimal u64"),
        )
    })
}

fn parse_u32(token: &str, line: usize, what: &str) -> Result<u32, IrError> {
    if token.starts_with('+') || token.starts_with('-') {
        return Err(text_error(
            line,
            format!("invalid {what} `{token}`: sign prefix is not allowed"),
        ));
    }
    token.parse::<u32>().map_err(|_| {
        text_error(
            line,
            format!("invalid {what} `{token}`: expected decimal u32"),
        )
    })
}

fn parse_usize(token: &str, line: usize, what: &str) -> Result<usize, IrError> {
    if token.starts_with('+') || token.starts_with('-') {
        return Err(text_error(
            line,
            format!("invalid {what} `{token}`: sign prefix is not allowed"),
        ));
    }
    token.parse::<usize>().map_err(|_| {
        text_error(
            line,
            format!("invalid {what} `{token}`: expected decimal usize"),
        )
    })
}

fn parse_rate(token: &str, line: usize) -> Result<Rational, IrError> {
    let Some((num_str, den_str)) = token.split_once('/') else {
        return Err(text_error(
            line,
            format!("invalid rate `{token}`: expected <num>/<den>"),
        ));
    };
    if den_str.contains('/') {
        return Err(text_error(
            line,
            format!("invalid rate `{token}`: expected exactly one `/`"),
        ));
    }
    let num = parse_u32(num_str, line, "rate numerator")?;
    let den = parse_u32(den_str, line, "rate denominator")?;
    let rate = Rational { num, den };
    rate.validate().map_err(|_| {
        text_error(
            line,
            format!("invalid rate `{token}`: denominator must be non-zero"),
        )
    })?;
    Ok(rate)
}

fn parse_size(token: &str, line: usize) -> Result<(u32, u32), IrError> {
    let Some((width_str, height_str)) = token.split_once('x') else {
        return Err(text_error(
            line,
            format!("invalid size `{token}`: expected <width>x<height>"),
        ));
    };
    if height_str.contains('x') || width_str.contains('X') || height_str.contains('X') {
        return Err(text_error(
            line,
            format!("invalid size `{token}`: expected lowercase `<width>x<height>`"),
        ));
    }
    let width = parse_u32(width_str, line, "width")?;
    let height = parse_u32(height_str, line, "height")?;
    Ok((width, height))
}

fn parse_op(tokens: &[&str], line: usize) -> Result<Op, IrError> {
    match tokens[0] {
        "clear" => {
            expect_token_count(tokens, 2, line, "clear <#rrggbb>")?;
            Ok(Op::Clear {
                rgb: parse_rgb(tokens[1], line)?,
            })
        }
        "fill_span" => {
            expect_token_count(tokens, 4, line, "fill_span <offset> <count> <#rrggbb>")?;
            Ok(Op::FillSpan {
                offset: parse_usize(tokens[1], line, "fill_span offset")?,
                count: parse_usize(tokens[2], line, "fill_span count")?,
                rgb: parse_rgb(tokens[3], line)?,
            })
        }
        "blit_rect" => {
            expect_token_count(tokens, 6, line, "blit_rect <x> <y> <w> <h> <#rrggbb>")?;
            Ok(Op::BlitRect {
                x: parse_u32(tokens[1], line, "blit_rect x")?,
                y: parse_u32(tokens[2], line, "blit_rect y")?,
                w: parse_u32(tokens[3], line, "blit_rect w")?,
                h: parse_u32(tokens[4], line, "blit_rect h")?,
                rgb: parse_rgb(tokens[5], line)?,
            })
        }
        "blit_pixels" => {
            expect_token_count(
                tokens,
                6,
                line,
                "blit_pixels <offset> <stride> <w> <h> <hex>",
            )?;
            Ok(Op::BlitPixels {
                offset: parse_usize(tokens[1], line, "blit_pixels offset")?,
                stride: parse_usize(tokens[2], line, "blit_pixels stride")?,
                w: parse_u32(tokens[3], line, "blit_pixels w")?,
                h: parse_u32(tokens[4], line, "blit_pixels h")?,
                pixels: parse_hex_bytes(tokens[5], line)?,
            })
        }
        other => Err(text_error(line, format!("unknown operation `{other}`"))),
    }
}

fn parse_rgb(token: &str, line: usize) -> Result<Rgb, IrError> {
    let Some(hex) = token.strip_prefix('#') else {
        return Err(text_error(
            line,
            format!("invalid color `{token}`: expected `#rrggbb`"),
        ));
    };
    if hex.len() != 6 {
        return Err(text_error(
            line,
            format!("invalid color `{token}`: expected exactly 6 hex digits"),
        ));
    }
    if !hex
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(text_error(
            line,
            format!("invalid color `{token}`: only lowercase hex digits are allowed"),
        ));
    }
    let mut rgb = [0_u8; 3];
    for (index, byte) in rgb.iter_mut().enumerate() {
        let start = index * 2;
        *byte = u8::from_str_radix(&hex[start..start + 2], 16)
            .map_err(|_| text_error(line, format!("invalid color `{token}`: malformed hex")))?;
    }
    Ok(Rgb(rgb))
}

fn parse_hex_bytes(token: &str, line: usize) -> Result<Vec<u8>, IrError> {
    if token.len() % 2 != 0 {
        return Err(text_error(
            line,
            format!(
                "invalid hex byte string: expected an even number of digits, found {}",
                token.len()
            ),
        ));
    }
    if !token
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(text_error(
            line,
            "invalid hex byte string: only lowercase hex digits are allowed",
        ));
    }
    let mut bytes = Vec::with_capacity(token.len() / 2);
    for pair in token.as_bytes().chunks_exact(2) {
        let pair_str =
            std::str::from_utf8(pair).map_err(|_| text_error(line, "invalid hex byte string"))?;
        let byte = u8::from_str_radix(pair_str, 16)
            .map_err(|_| text_error(line, format!("invalid hex byte `{pair_str}`")))?;
        bytes.push(byte);
    }
    Ok(bytes)
}

fn format_rgb(rgb: Rgb) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb.0[0], rgb.0[1], rgb.0[2])
}

fn format_hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_program() -> FrameProgram {
        FrameProgram {
            header: FrameHeader {
                width: 4,
                height: 3,
                frame_index: 42,
                rate: Rational {
                    num: 30000,
                    den: 1001,
                },
            },
            ops: vec![
                Op::Clear {
                    rgb: Rgb([0, 0, 0]),
                },
                Op::FillSpan {
                    offset: 0,
                    count: 12,
                    rgb: Rgb([10, 20, 30]),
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
                    pixels: vec![0x00, 0x0f, 0xff, 0x10, 0x20, 0x30],
                },
            ],
        }
    }

    #[test]
    fn disasm_emits_canonical_text() {
        let text = disasm(&sample_program());
        let expected = "\
rastr-ir 0
frame 42
rate 30000/1001
size 4x3
clear #000000
fill_span 0 12 #0a141e
blit_rect 1 1 2 2 #ff8000
blit_pixels 0 4 2 1 000fff102030
";
        assert_eq!(text, expected);
    }

    #[test]
    fn round_trip_program() -> Result<(), IrError> {
        let program = sample_program();
        let text = disasm(&program);
        let parsed = asm(&text)?;
        assert_eq!(parsed, program);
        Ok(())
    }

    #[test]
    fn binary_text_binary_round_trip_is_byte_exact() -> Result<(), IrError> {
        let program = sample_program();
        let bytes = crate::encode_rbc(&program)?;
        let decoded = crate::decode_rbc(&bytes)?;
        let text = disasm(&decoded);
        let assembled = asm(&text)?;
        let reencoded = crate::encode_rbc(&assembled)?;
        assert_eq!(reencoded, bytes);
        assert_eq!(assembled, program);
        Ok(())
    }

    #[test]
    fn round_trip_empty_ops() -> Result<(), IrError> {
        let program = FrameProgram {
            header: FrameHeader {
                width: 1,
                height: 1,
                frame_index: 0,
                rate: Rational { num: 1, den: 1 },
            },
            ops: vec![],
        };
        assert_eq!(asm(&disasm(&program))?, program);
        Ok(())
    }

    #[test]
    fn disasm_asm_disasm_is_stable() -> Result<(), IrError> {
        let program = sample_program();
        let once = disasm(&program);
        let twice = disasm(&asm(&once)?);
        assert_eq!(once, twice);
        Ok(())
    }

    #[test]
    fn asm_rejects_unknown_directive() {
        let text = "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nbogus 1 2 3\n";
        assert!(matches!(
            asm(text),
            Err(IrError::TextSyntax { line: 5, .. })
        ));
    }

    #[test]
    fn asm_rejects_missing_magic() {
        let text = "frame 0\nrate 1/1\nsize 1x1\n";
        assert!(matches!(
            asm(text),
            Err(IrError::TextSyntax { line: 1, .. })
        ));
    }

    #[test]
    fn asm_rejects_extra_tokens() {
        for (text, line) in [
            ("rastr-ir 0\nframe 0 1\nrate 1/1\nsize 1x1\n", 2),
            ("rastr-ir 0\nframe 0\nrate 1/1 extra\nsize 1x1\n", 3),
            (
                "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nclear #000000 extra\n",
                5,
            ),
            (
                "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nfill_span 0 1 #000000 extra\n",
                5,
            ),
        ] {
            assert!(
                matches!(asm(text), Err(IrError::TextSyntax { line: l, .. }) if l == line),
                "expected syntax error on line {line} for:\n{text}"
            );
        }
    }

    #[test]
    fn asm_rejects_malformed_hex_and_numbers() {
        for (text, line) in [
            ("rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nclear #12345\n", 5),
            (
                "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nclear #gggggg\n",
                5,
            ),
            ("rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nclear 000000\n", 5),
            (
                "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nblit_pixels 0 1 1 1 abc\n",
                5,
            ),
            (
                "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nblit_pixels 0 1 1 1 0g\n",
                5,
            ),
            ("rastr-ir 0\nframe -1\nrate 1/1\nsize 1x1\n", 2),
            ("rastr-ir 0\nframe 0\nrate 1/0\nsize 1x1\n", 3),
            (
                "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nfill_span -1 1 #000000\n",
                5,
            ),
        ] {
            assert!(
                matches!(asm(text), Err(IrError::TextSyntax { line: l, .. }) if l == line),
                "expected syntax error on line {line} for:\n{text}"
            );
        }
    }

    #[test]
    fn asm_rejects_invalid_bounds() {
        let text = "rastr-ir 0\nframe 0\nrate 1/1\nsize 2x2\nfill_span 3 2 #000000\n";
        assert_eq!(
            asm(text),
            Err(IrError::FillSpanOutOfBounds {
                op_index: 0,
                offset: 3,
                count: 2,
                total_pixels: 4
            })
        );
    }

    #[test]
    fn asm_rejects_missing_header_fields() {
        assert!(matches!(
            asm("rastr-ir 0\nrate 1/1\nsize 1x1\n"),
            Err(IrError::TextSyntax { line: 2, .. })
        ));
        assert!(matches!(
            asm("rastr-ir 0\nframe 0\nsize 1x1\n"),
            Err(IrError::TextSyntax { line: 3, .. })
        ));
        assert!(matches!(
            asm("rastr-ir 0\nframe 0\nrate 1/1\n"),
            Err(IrError::TextSyntax { .. })
        ));
    }

    #[test]
    fn asm_allows_comments_and_blank_lines() -> Result<(), IrError> {
        let text = "\
rastr-ir 0

# header
frame 0
rate 24/1
size 1x1

# ops
clear #ffffff
";
        let program = asm(text)?;
        assert_eq!(
            program.ops,
            vec![Op::Clear {
                rgb: Rgb([255, 255, 255])
            }]
        );
        Ok(())
    }

    #[test]
    fn asm_rejects_uppercase_hex() {
        // Uppercase hex is not canonical; asm must reject instead of coercing.
        let text = "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\nclear #FFFFFF\n";
        assert!(matches!(
            asm(text),
            Err(IrError::TextSyntax { line: 5, .. })
        ));
    }
}
