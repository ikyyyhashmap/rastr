//! Canonical binary bitcode format (`.rbc`) for [`FrameProgram`].
//!
//! Layout (all integers little-endian, fixed-width, portable across 32-bit and
//! 64-bit targets):
//!
//! ```text
//! offset  size  field
//! 0       4     magic = b"RBIR"
//! 4       2     format version = 1 (u16)
//! 6       4     width (u32)
//! 10      4     height (u32)
//! 14      8     frame_index (u64)
//! 22      4     rate_num (u32)
//! 26      4     rate_den (u32)
//! 30      4     op_count (u32)
//! 34      ...   ops, each: 1-byte opcode tag + little-endian fields
//! ```
//!
//! Op encodings:
//! - `0x01 clear`:        `r: u8, g: u8, b: u8`
//! - `0x02 fill_span`:    `offset: u64, count: u64, r: u8, g: u8, b: u8`
//! - `0x03 blit_rect`:    `x: u32, y: u32, w: u32, h: u32, r: u8, g: u8, b: u8`
//! - `0x04 blit_pixels`:  `offset: u64, stride: u64, w: u32, h: u32,
//!                         byte_len: u64, pixels: [u8; byte_len]`
//!
//! Decoding rejects bad magic, unsupported versions, unknown opcodes, truncated
//! inputs, trailing bytes, op counts larger than the remaining input can hold,
//! and finally re-validates the decoded program.

use crate::{FrameHeader, FrameProgram, IrError, Op, Rational, Rgb};

/// Four-byte magic prefix of every `.rbc` file.
pub const RBC_MAGIC: [u8; 4] = *b"RBIR";

/// Current `.rbc` format version.
pub const RBC_FORMAT_VERSION: u16 = 1;

/// Fixed size of the `.rbc` header in bytes.
pub const RBC_HEADER_LEN: usize = 34;

/// Opcode tag for [`Op::Clear`].
pub const OPCODE_CLEAR: u8 = 0x01;
/// Opcode tag for [`Op::FillSpan`].
pub const OPCODE_FILL_SPAN: u8 = 0x02;
/// Opcode tag for [`Op::BlitRect`].
pub const OPCODE_BLIT_RECT: u8 = 0x03;
/// Opcode tag for [`Op::BlitPixels`].
pub const OPCODE_BLIT_PIXELS: u8 = 0x04;

const MIN_OP_LEN: usize = 1;

/// Encodes `program` into canonical `.rbc` bytes.
///
/// Validates the program first; invalid programs are never encoded.
pub fn encode_rbc(program: &FrameProgram) -> Result<Vec<u8>, IrError> {
    program.validate()?;

    let op_count = u32::try_from(program.ops.len()).map_err(|_| IrError::TooManyOps {
        count: program.ops.len(),
    })?;

    let mut out = Vec::new();
    out.extend_from_slice(&RBC_MAGIC);
    write_u16(&mut out, RBC_FORMAT_VERSION);
    write_u32(&mut out, program.header.width);
    write_u32(&mut out, program.header.height);
    write_u64(&mut out, program.header.frame_index);
    write_u32(&mut out, program.header.rate.num);
    write_u32(&mut out, program.header.rate.den);
    write_u32(&mut out, op_count);

    for op in &program.ops {
        match op {
            Op::Clear { rgb } => {
                out.push(OPCODE_CLEAR);
                out.extend_from_slice(&rgb.0);
            }
            Op::FillSpan { offset, count, rgb } => {
                out.push(OPCODE_FILL_SPAN);
                write_u64(&mut out, usize_to_u64(*offset, "fill_span offset")?);
                write_u64(&mut out, usize_to_u64(*count, "fill_span count")?);
                out.extend_from_slice(&rgb.0);
            }
            Op::BlitRect { x, y, w, h, rgb } => {
                out.push(OPCODE_BLIT_RECT);
                write_u32(&mut out, *x);
                write_u32(&mut out, *y);
                write_u32(&mut out, *w);
                write_u32(&mut out, *h);
                out.extend_from_slice(&rgb.0);
            }
            Op::BlitPixels {
                offset,
                stride,
                w,
                h,
                pixels,
            } => {
                out.push(OPCODE_BLIT_PIXELS);
                write_u64(&mut out, usize_to_u64(*offset, "blit_pixels offset")?);
                write_u64(&mut out, usize_to_u64(*stride, "blit_pixels stride")?);
                write_u32(&mut out, *w);
                write_u32(&mut out, *h);
                write_u64(
                    &mut out,
                    usize_to_u64(pixels.len(), "blit_pixels byte_len")?,
                );
                out.extend_from_slice(pixels);
            }
        }
    }

    Ok(out)
}

/// Decodes canonical `.rbc` bytes into a validated [`FrameProgram`].
pub fn decode_rbc(bytes: &[u8]) -> Result<FrameProgram, IrError> {
    let mut cursor = Cursor::new(bytes);

    let magic = cursor.read_array::<4>("magic")?;
    if magic != RBC_MAGIC {
        return Err(IrError::BadMagic { found: magic });
    }

    let version = cursor.read_u16("format version")?;
    if version != RBC_FORMAT_VERSION {
        return Err(IrError::UnsupportedVersion { found: version });
    }

    let width = cursor.read_u32("width")?;
    let height = cursor.read_u32("height")?;
    let frame_index = cursor.read_u64("frame_index")?;
    let rate_num = cursor.read_u32("rate_num")?;
    let rate_den = cursor.read_u32("rate_den")?;
    let op_count = cursor.read_u32("op_count")?;

    // Guard against absurd op counts before allocating: each op takes at least
    // one byte (its opcode tag), so the remaining input bounds the count.
    let remaining = cursor.remaining();
    let op_count_usize = usize::try_from(op_count).map_err(|_| IrError::IntegerOutOfRange {
        value: u64::from(op_count),
        context: "op_count",
    })?;
    if op_count_usize > remaining / MIN_OP_LEN {
        return Err(IrError::UnexpectedEof {
            context: "op_count exceeds remaining input",
            offset: cursor.position(),
        });
    }

    let mut ops = Vec::with_capacity(op_count_usize);
    for _ in 0..op_count_usize {
        let tag_offset = cursor.position();
        let tag = cursor.read_u8("opcode tag")?;
        let op = match tag {
            OPCODE_CLEAR => {
                let rgb = Rgb(cursor.read_array::<3>("clear rgb")?);
                Op::Clear { rgb }
            }
            OPCODE_FILL_SPAN => {
                let offset = cursor.read_usize("fill_span offset")?;
                let count = cursor.read_usize("fill_span count")?;
                let rgb = Rgb(cursor.read_array::<3>("fill_span rgb")?);
                Op::FillSpan { offset, count, rgb }
            }
            OPCODE_BLIT_RECT => {
                let x = cursor.read_u32("blit_rect x")?;
                let y = cursor.read_u32("blit_rect y")?;
                let w = cursor.read_u32("blit_rect w")?;
                let h = cursor.read_u32("blit_rect h")?;
                let rgb = Rgb(cursor.read_array::<3>("blit_rect rgb")?);
                Op::BlitRect { x, y, w, h, rgb }
            }
            OPCODE_BLIT_PIXELS => {
                let offset = cursor.read_usize("blit_pixels offset")?;
                let stride = cursor.read_usize("blit_pixels stride")?;
                let w = cursor.read_u32("blit_pixels w")?;
                let h = cursor.read_u32("blit_pixels h")?;
                let byte_len_u64 = cursor.read_u64("blit_pixels byte_len")?;
                let byte_len =
                    usize::try_from(byte_len_u64).map_err(|_| IrError::IntegerOutOfRange {
                        value: byte_len_u64,
                        context: "blit_pixels byte_len",
                    })?;
                if byte_len > cursor.remaining() {
                    return Err(IrError::UnexpectedEof {
                        context: "blit_pixels pixel data",
                        offset: cursor.position(),
                    });
                }
                let pixels = cursor.read_bytes(byte_len)?.to_vec();
                Op::BlitPixels {
                    offset,
                    stride,
                    w,
                    h,
                    pixels,
                }
            }
            other => {
                return Err(IrError::UnknownOpcode {
                    tag: other,
                    offset: tag_offset,
                });
            }
        };
        ops.push(op);
    }

    if cursor.remaining() != 0 {
        return Err(IrError::TrailingBytes {
            offset: cursor.position(),
            count: cursor.remaining(),
        });
    }

    let program = FrameProgram {
        header: FrameHeader {
            width,
            height,
            frame_index,
            rate: Rational {
                num: rate_num,
                den: rate_den,
            },
        },
        ops,
    };
    program.validate()?;
    Ok(program)
}

fn usize_to_u64(value: usize, context: &'static str) -> Result<u64, IrError> {
    u64::try_from(value).map_err(|_| IrError::UsizeTooLarge { context })
}

fn write_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], IrError> {
        let end = self.pos.checked_add(len).ok_or(IrError::UnexpectedEof {
            context: "field length",
            offset: self.pos,
        })?;
        if end > self.bytes.len() {
            return Err(IrError::UnexpectedEof {
                context: "field",
                offset: self.pos,
            });
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self, context: &'static str) -> Result<[u8; N], IrError> {
        let start = self.pos;
        let slice = self.read_bytes(N).map_err(|_| IrError::UnexpectedEof {
            context,
            offset: start,
        })?;
        let mut array = [0_u8; N];
        array.copy_from_slice(slice);
        Ok(array)
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8, IrError> {
        Ok(self.read_array::<1>(context)?[0])
    }

    fn read_u16(&mut self, context: &'static str) -> Result<u16, IrError> {
        Ok(u16::from_le_bytes(self.read_array::<2>(context)?))
    }

    fn read_u32(&mut self, context: &'static str) -> Result<u32, IrError> {
        Ok(u32::from_le_bytes(self.read_array::<4>(context)?))
    }

    fn read_u64(&mut self, context: &'static str) -> Result<u64, IrError> {
        Ok(u64::from_le_bytes(self.read_array::<8>(context)?))
    }

    fn read_usize(&mut self, context: &'static str) -> Result<usize, IrError> {
        let value = self.read_u64(context)?;
        usize::try_from(value).map_err(|_| IrError::IntegerOutOfRange { value, context })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_program() -> FrameProgram {
        FrameProgram {
            header: FrameHeader {
                width: 3,
                height: 3,
                frame_index: 7,
                rate: Rational { num: 24, den: 1 },
            },
            ops: vec![
                Op::Clear {
                    rgb: Rgb([10, 20, 30]),
                },
                Op::FillSpan {
                    offset: 0,
                    count: 9,
                    rgb: Rgb([1, 2, 3]),
                },
                Op::BlitRect {
                    x: 1,
                    y: 1,
                    w: 2,
                    h: 2,
                    rgb: Rgb([200, 100, 50]),
                },
                Op::BlitPixels {
                    offset: 0,
                    stride: 3,
                    w: 2,
                    h: 2,
                    pixels: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                },
            ],
        }
    }

    #[test]
    fn round_trip_preserves_program() -> Result<(), IrError> {
        let program = sample_program();
        let bytes = encode_rbc(&program)?;
        assert_eq!(decode_rbc(&bytes)?, program);
        Ok(())
    }

    #[test]
    fn round_trip_preserves_empty_program() -> Result<(), IrError> {
        let program = FrameProgram {
            header: FrameHeader {
                width: 1,
                height: 1,
                frame_index: u64::MAX,
                rate: Rational {
                    num: 30000,
                    den: 1001,
                },
            },
            ops: vec![],
        };
        let bytes = encode_rbc(&program)?;
        assert_eq!(bytes.len(), RBC_HEADER_LEN);
        assert_eq!(decode_rbc(&bytes)?, program);
        Ok(())
    }

    #[test]
    fn encoding_is_deterministic() -> Result<(), IrError> {
        let program = sample_program();
        assert_eq!(encode_rbc(&program)?, encode_rbc(&program)?);
        Ok(())
    }

    #[test]
    fn header_layout_is_fixed_little_endian() -> Result<(), IrError> {
        let program = FrameProgram {
            header: FrameHeader {
                width: 0x0403_0201,
                height: 0x0807_0605,
                frame_index: 0x100f_0e0d_0c0b_0a09,
                rate: Rational {
                    num: 0x1413_1211,
                    den: 0x1817_1615,
                },
            },
            ops: vec![],
        };
        let bytes = encode_rbc(&program)?;
        assert_eq!(&bytes[0..4], b"RBIR");
        assert_eq!(&bytes[4..6], &1_u16.to_le_bytes());
        assert_eq!(&bytes[6..10], &0x0403_0201_u32.to_le_bytes());
        assert_eq!(&bytes[10..14], &0x0807_0605_u32.to_le_bytes());
        assert_eq!(&bytes[14..22], &0x100f_0e0d_0c0b_0a09_u64.to_le_bytes());
        assert_eq!(&bytes[22..26], &0x1413_1211_u32.to_le_bytes());
        assert_eq!(&bytes[26..30], &0x1817_1615_u32.to_le_bytes());
        assert_eq!(&bytes[30..34], &0_u32.to_le_bytes());
        Ok(())
    }

    #[test]
    fn encode_rejects_invalid_program() {
        let program = FrameProgram {
            header: FrameHeader {
                width: 2,
                height: 2,
                frame_index: 0,
                rate: Rational { num: 30, den: 0 },
            },
            ops: vec![],
        };
        assert_eq!(encode_rbc(&program), Err(IrError::ZeroRateDenominator));
    }

    #[test]
    fn decode_rejects_bad_magic() -> Result<(), IrError> {
        let mut bytes = encode_rbc(&sample_program())?;
        bytes[0] = b'X';
        assert_eq!(
            decode_rbc(&bytes),
            Err(IrError::BadMagic { found: *b"XBIR" })
        );
        Ok(())
    }

    #[test]
    fn decode_rejects_unsupported_version() -> Result<(), IrError> {
        let mut bytes = encode_rbc(&sample_program())?;
        bytes[4..6].copy_from_slice(&2_u16.to_le_bytes());
        assert_eq!(
            decode_rbc(&bytes),
            Err(IrError::UnsupportedVersion { found: 2 })
        );
        Ok(())
    }

    #[test]
    fn decode_rejects_unknown_opcode() -> Result<(), IrError> {
        let mut bytes = encode_rbc(&FrameProgram {
            header: FrameHeader {
                width: 1,
                height: 1,
                frame_index: 0,
                rate: Rational { num: 1, den: 1 },
            },
            ops: vec![Op::Clear {
                rgb: Rgb([0, 0, 0]),
            }],
        })?;
        bytes[RBC_HEADER_LEN] = 0x7f;
        assert_eq!(
            decode_rbc(&bytes),
            Err(IrError::UnknownOpcode {
                tag: 0x7f,
                offset: RBC_HEADER_LEN
            })
        );
        Ok(())
    }

    #[test]
    fn decode_rejects_truncated_header() -> Result<(), IrError> {
        let bytes = encode_rbc(&sample_program())?;
        for len in 0..RBC_HEADER_LEN {
            let result = decode_rbc(&bytes[..len]);
            assert!(
                result.is_err(),
                "truncation at {len} bytes must be rejected"
            );
        }
        assert_eq!(
            decode_rbc(&bytes[..0]),
            Err(IrError::UnexpectedEof {
                context: "magic",
                offset: 0
            })
        );
        Ok(())
    }

    #[test]
    fn decode_rejects_truncated_ops() -> Result<(), IrError> {
        let bytes = encode_rbc(&sample_program())?;
        let full_len = bytes.len();
        for len in RBC_HEADER_LEN..full_len {
            let result = decode_rbc(&bytes[..len]);
            assert!(
                result.is_err(),
                "truncation at {len} bytes must be rejected"
            );
        }
        Ok(())
    }

    #[test]
    fn decode_rejects_trailing_bytes() -> Result<(), IrError> {
        let mut bytes = encode_rbc(&sample_program())?;
        let full_len = bytes.len();
        bytes.push(0);
        assert_eq!(
            decode_rbc(&bytes),
            Err(IrError::TrailingBytes {
                offset: full_len,
                count: 1
            })
        );
        Ok(())
    }

    #[test]
    fn decode_rejects_invalid_program() -> Result<(), IrError> {
        // Build bytes with rate_den = 0 directly (invalid header).
        let mut bytes = encode_rbc(&sample_program())?;
        bytes[26..30].copy_from_slice(&0_u32.to_le_bytes());
        assert_eq!(decode_rbc(&bytes), Err(IrError::ZeroRateDenominator));
        Ok(())
    }

    #[test]
    fn decode_rejects_op_count_exceeding_input() -> Result<(), IrError> {
        let mut bytes = encode_rbc(&sample_program())?;
        bytes[30..34].copy_from_slice(&1_000_000_u32.to_le_bytes());
        assert!(matches!(
            decode_rbc(&bytes),
            Err(IrError::UnexpectedEof {
                context: "op_count exceeds remaining input",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn decode_rejects_oversized_blit_pixels_len() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&RBC_MAGIC);
        bytes.extend_from_slice(&RBC_FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.push(OPCODE_BLIT_PIXELS);
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(
            decode_rbc(&bytes),
            Err(IrError::UnexpectedEof {
                context: "blit_pixels pixel data",
                offset: 34 + 1 + 8 + 8 + 4 + 4 + 8
            })
        );
    }
}
