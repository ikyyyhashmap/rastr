//! Locked Layer 0 intermediate representation (v0.1 frozen core).
//!
//! This crate is the single source of truth for:
//! - the integer frame clock (`frame_index`, never floating-point seconds),
//! - the rational frame rate,
//! - self-contained, referentially transparent frame programs,
//! - lossless binary (`.rbc`) and text (`.rir`) encodings,
//! - schema generation (`serde` + `schemars`).
//!
//! All public types and their semantics are locked once introduced; changes
//! require deterministic tests and schema/golden checks per `AGENTS.md`.
//!
//! The Layer 0 IR types, `.rbc`/`.rir` encodings, and `.rseq` containers are
//! locked behind `LAYER0_SCHEMA_VERSION`; see `docs/library-api.md`. Machine
//! readable CLI schemas: `rastr schema --kind scene|plan|scopes`.

#![warn(missing_docs)]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod binary;
pub mod color;
pub mod hdr;
pub mod ibl;
pub mod lut;
pub mod path;
pub mod post;
pub mod seq;
pub mod seq_v2;
pub mod shader;
pub mod text;
pub mod v2;

pub use binary::{decode_rbc, encode_rbc};
pub use color::{
    ACESCG_TO_LINEAR_REC709, HslQualifier, LINEAR_REC709_TO_ACESCG, QualifierMatteMode,
    WorkingSpace, apply_qualifier_matte, convert_buffer_hdr, convert_rgb, hsl_qualifier_key,
};
pub use hdr::{HdrImage, parse_hdr};
pub use lut::{
    CubeLut, LutInterpolation, MAX_LUT3D_SIZE, MIN_LUT3D_SIZE, bake_hue_vs_hue, bake_hue_vs_sat,
    bake_monotone_curve, parse_cube, sample_curve_table, tetrahedral_sample, trilinear_sample,
    validate_curve_points, validate_hue_vs_hue_points, validate_hue_vs_sat_points,
};
pub use seq::{
    RseqWriter, SequenceContainer, SequenceWriteStats, decode_rseq, encode_rseq, read_rseq_file,
    write_rseq_streaming,
};
pub use seq_v2::{
    DEFAULT_RSEQ_V2_GOP_SIZE, RSEQ_V2_MAGIC, RSEQ_V2_VERSION, SequenceContainerV2, decode_rseq_v2,
    decode_rseq_v2_frame, encode_rseq_v2, encode_rseq_v2_with_gop_size,
};
pub use text::{asm, disasm};

/// Schema version of the Layer 0 IR document format.
///
/// Bump only alongside a documented breaking change in `specs/`.
pub const LAYER0_SCHEMA_VERSION: u32 = 0;

/// Rational frame rate expressed as `num / den`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Rational {
    /// Numerator of the frame rate.
    pub num: u32,
    /// Denominator of the frame rate; must be non-zero.
    pub den: u32,
}

impl Rational {
    /// Validates the rational frame rate.
    ///
    /// Returns [`IrError::ZeroRateDenominator`] when `den == 0`.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.den == 0 {
            return Err(IrError::ZeroRateDenominator);
        }
        Ok(())
    }
}

/// Self-contained header for a single Layer 0 frame program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FrameHeader {
    /// Frame width in pixels; must be non-zero.
    pub width: u32,
    /// Frame height in pixels; must be non-zero.
    pub height: u32,
    /// Zero-based integer frame index.
    pub frame_index: u64,
    /// Rational frame rate of the sequence containing this frame.
    pub rate: Rational,
}

impl FrameHeader {
    /// Validates header invariants: non-zero dimensions, non-zero rate
    /// denominator, and a framebuffer byte length that fits in `usize`.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.width == 0 {
            return Err(IrError::ZeroWidth);
        }
        if self.height == 0 {
            return Err(IrError::ZeroHeight);
        }
        self.rate.validate()?;
        self.framebuffer_len()?;
        Ok(())
    }

    /// Returns the total number of pixels (`width * height`) in the framebuffer.
    pub fn pixel_count(&self) -> Result<usize, IrError> {
        let width = usize::try_from(self.width).map_err(|_| IrError::FramebufferSizeOverflow {
            width: self.width,
            height: self.height,
        })?;
        let height =
            usize::try_from(self.height).map_err(|_| IrError::FramebufferSizeOverflow {
                width: self.width,
                height: self.height,
            })?;
        width
            .checked_mul(height)
            .ok_or(IrError::FramebufferSizeOverflow {
                width: self.width,
                height: self.height,
            })
    }

    /// Returns the packed RGB framebuffer length in bytes (`width * height * 3`).
    pub fn framebuffer_len(&self) -> Result<usize, IrError> {
        self.pixel_count()?
            .checked_mul(3)
            .ok_or(IrError::FramebufferSizeOverflow {
                width: self.width,
                height: self.height,
            })
    }
}

/// An sRGB color ready for framebuffer output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Rgb(pub [u8; 3]);

/// A single drawing operation, executed strictly in painter's order (last
/// write wins).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Op {
    /// Fills the entire framebuffer with a single color.
    Clear {
        /// Fill color.
        rgb: Rgb,
    },
    /// Fills a contiguous run of flat pixel offsets with a single color.
    FillSpan {
        /// Starting pixel offset into the framebuffer (row-major flat index).
        offset: usize,
        /// Number of contiguous pixels to fill.
        count: usize,
        /// Fill color.
        rgb: Rgb,
    },
    /// Fills an axis-aligned rectangle with a single color.
    BlitRect {
        /// Left edge in pixels.
        x: u32,
        /// Top edge in pixels.
        y: u32,
        /// Rectangle width in pixels.
        w: u32,
        /// Rectangle height in pixels.
        h: u32,
        /// Fill color.
        rgb: Rgb,
    },
    /// Copies a tightly packed RGB pixel block into strided framebuffer rows.
    BlitPixels {
        /// Starting pixel offset of the first row (row-major flat index).
        offset: usize,
        /// Distance in pixels between consecutive framebuffer row starts.
        stride: usize,
        /// Block width in pixels.
        w: u32,
        /// Block height in pixels.
        h: u32,
        /// Tightly packed RGB bytes (`w * h * 3` bytes).
        pixels: Vec<u8>,
    },
}

impl Op {
    /// Validates this operation against the framebuffer geometry.
    pub(crate) fn validate_at(
        &self,
        op_index: usize,
        header: &FrameHeader,
        total_pixels: usize,
    ) -> Result<(), IrError> {
        match self {
            Op::Clear { .. } => Ok(()),
            Op::FillSpan { offset, count, .. } => match offset.checked_add(*count) {
                Some(end) if *offset <= total_pixels && end <= total_pixels => Ok(()),
                Some(_) => Err(IrError::FillSpanOutOfBounds {
                    op_index,
                    offset: *offset,
                    count: *count,
                    total_pixels,
                }),
                None => Err(IrError::SpanArithmeticOverflow {
                    op_index,
                    offset: *offset,
                    count: *count,
                }),
            },
            Op::BlitRect { x, y, w, h, .. } => {
                let right = u64::from(*x) + u64::from(*w);
                let bottom = u64::from(*y) + u64::from(*h);
                if right > u64::from(header.width) || bottom > u64::from(header.height) {
                    return Err(IrError::BlitRectOutOfBounds {
                        op_index,
                        x: *x,
                        y: *y,
                        w: *w,
                        h: *h,
                        frame_width: header.width,
                        frame_height: header.height,
                    });
                }
                Ok(())
            }
            Op::BlitPixels {
                offset,
                stride,
                w,
                h,
                pixels,
            } => {
                let w_usize = usize::try_from(*w)
                    .map_err(|_| IrError::BlitPixelsArithmeticOverflow { op_index })?;
                let h_usize = usize::try_from(*h)
                    .map_err(|_| IrError::BlitPixelsArithmeticOverflow { op_index })?;
                let expected = w_usize
                    .checked_mul(h_usize)
                    .and_then(|px| px.checked_mul(3))
                    .ok_or(IrError::BlitPixelsArithmeticOverflow { op_index })?;
                if pixels.len() != expected {
                    return Err(IrError::BlitPixelsLengthMismatch {
                        op_index,
                        w: *w,
                        h: *h,
                        expected,
                        actual: pixels.len(),
                    });
                }
                if *offset > total_pixels {
                    return Err(IrError::BlitPixelsOutOfBounds {
                        op_index,
                        offset: *offset,
                        stride: *stride,
                        w: *w,
                        h: *h,
                        total_pixels,
                    });
                }
                if h_usize > 0 {
                    let last_row_start = (h_usize - 1)
                        .checked_mul(*stride)
                        .and_then(|delta| offset.checked_add(delta))
                        .ok_or(IrError::BlitPixelsArithmeticOverflow { op_index })?;
                    let last_row_end = last_row_start
                        .checked_add(w_usize)
                        .ok_or(IrError::BlitPixelsArithmeticOverflow { op_index })?;
                    if last_row_end > total_pixels {
                        return Err(IrError::BlitPixelsOutOfBounds {
                            op_index,
                            offset: *offset,
                            stride: *stride,
                            w: *w,
                            h: *h,
                            total_pixels,
                        });
                    }
                }
                Ok(())
            }
        }
    }
}

/// A complete, self-contained Layer 0 frame program.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FrameProgram {
    /// Frame header and geometry constraints.
    pub header: FrameHeader,
    /// Operations in painter's order (last write wins).
    pub ops: Vec<Op>,
}

impl FrameProgram {
    /// Validates the header and every operation's bounds against it.
    pub fn validate(&self) -> Result<(), IrError> {
        self.header.validate()?;
        let total_pixels = self.header.pixel_count()?;
        for (op_index, op) in self.ops.iter().enumerate() {
            op.validate_at(op_index, &self.header, total_pixels)?;
        }
        Ok(())
    }
}

/// Errors produced by Layer 0 IR validation, encoding, decoding, and parsing.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum IrError {
    /// The rational frame rate denominator is zero.
    #[error("frame rate denominator must be non-zero")]
    ZeroRateDenominator,
    /// The frame width is zero.
    #[error("frame width must be non-zero")]
    ZeroWidth,
    /// The frame height is zero.
    #[error("frame height must be non-zero")]
    ZeroHeight,
    /// `width * height * 3` does not fit in `usize`.
    #[error("framebuffer size overflow for {width}x{height} RGB frame")]
    FramebufferSizeOverflow {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// A `FillSpan` range extends beyond the framebuffer.
    #[error(
        "op {op_index}: fill_span offset {offset} count {count} exceeds framebuffer of {total_pixels} pixels"
    )]
    FillSpanOutOfBounds {
        /// Index of the offending operation.
        op_index: usize,
        /// Starting pixel offset.
        offset: usize,
        /// Requested pixel count.
        count: usize,
        /// Total pixels in the framebuffer.
        total_pixels: usize,
    },
    /// A `FillSpan` offset/count calculation overflowed `usize`.
    #[error("op {op_index}: fill_span offset {offset} count {count} overflows usize")]
    SpanArithmeticOverflow {
        /// Index of the offending operation.
        op_index: usize,
        /// Starting pixel offset.
        offset: usize,
        /// Requested pixel count.
        count: usize,
    },
    /// A `BlitRect` rectangle extends beyond the framebuffer.
    #[error(
        "op {op_index}: blit_rect x={x} y={y} w={w} h={h} exceeds frame {frame_width}x{frame_height}"
    )]
    BlitRectOutOfBounds {
        /// Index of the offending operation.
        op_index: usize,
        /// Rectangle left edge.
        x: u32,
        /// Rectangle top edge.
        y: u32,
        /// Rectangle width.
        w: u32,
        /// Rectangle height.
        h: u32,
        /// Frame width.
        frame_width: u32,
        /// Frame height.
        frame_height: u32,
    },
    /// A `BlitPixels` buffer length does not match `w * h * 3`.
    #[error(
        "op {op_index}: blit_pixels buffer length {actual} does not match {w}x{h}x3 = {expected}"
    )]
    BlitPixelsLengthMismatch {
        /// Index of the offending operation.
        op_index: usize,
        /// Block width.
        w: u32,
        /// Block height.
        h: u32,
        /// Expected byte length.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// `BlitPixels` geometry arithmetic overflowed `usize`.
    #[error("op {op_index}: blit_pixels geometry or row offset overflows usize")]
    BlitPixelsArithmeticOverflow {
        /// Index of the offending operation.
        op_index: usize,
    },
    /// `BlitPixels` rows extend beyond the framebuffer.
    #[error(
        "op {op_index}: blit_pixels offset {offset} stride {stride} w={w} h={h} exceeds framebuffer of {total_pixels} pixels"
    )]
    BlitPixelsOutOfBounds {
        /// Index of the offending operation.
        op_index: usize,
        /// Starting pixel offset.
        offset: usize,
        /// Row stride in pixels.
        stride: usize,
        /// Block width.
        w: u32,
        /// Block height.
        h: u32,
        /// Total pixels in the framebuffer.
        total_pixels: usize,
    },
    /// Binary input does not start with the `RBIR` magic bytes.
    #[error("invalid binary magic {found:?}; expected \"RBIR\"")]
    BadMagic {
        /// The four bytes found at the start of the input.
        found: [u8; 4],
    },
    /// Binary input uses an unsupported format version.
    #[error("unsupported binary format version {found}; expected 1")]
    UnsupportedVersion {
        /// The format version found in the input header.
        found: u16,
    },
    /// Binary input contains an unknown operation opcode tag.
    #[error("unknown opcode tag {tag} at byte offset {offset}")]
    UnknownOpcode {
        /// The unrecognized opcode tag.
        tag: u8,
        /// Byte offset of the tag in the input.
        offset: usize,
    },
    /// Binary input ended before a required field could be read.
    #[error("unexpected end of input while reading {context} at byte offset {offset}")]
    UnexpectedEof {
        /// Human-readable description of the field being read.
        context: &'static str,
        /// Byte offset where the read was attempted.
        offset: usize,
    },
    /// Binary input has bytes remaining after the declared program.
    #[error("trailing bytes after program: {count} byte(s) starting at byte offset {offset}")]
    TrailingBytes {
        /// Byte offset where the trailing data starts.
        offset: usize,
        /// Number of trailing bytes.
        count: usize,
    },
    /// A program has more operations than the `u32` op count can represent.
    #[error("program has {count} ops, which does not fit in a u32 op count")]
    TooManyOps {
        /// Number of operations in the program.
        count: usize,
    },
    /// A `usize` value cannot be represented as `u64` (only possible on
    /// targets wider than 64 bits).
    #[error("usize value for {context} does not fit in u64")]
    UsizeTooLarge {
        /// Description of the field being encoded.
        context: &'static str,
    },
    /// A decoded `u64` value does not fit in `usize` on this target.
    #[error("value {value} for {context} does not fit in usize on this target")]
    IntegerOutOfRange {
        /// The value that could not be represented.
        value: u64,
        /// Description of the field being decoded.
        context: &'static str,
    },
    /// `.rir` text syntax error with a 1-based line number.
    #[error("line {line}: {message}")]
    TextSyntax {
        /// 1-based line number of the offending line.
        line: usize,
        /// Actionable description of the syntax error.
        message: String,
    },
    /// Binary `.rbc` v0.2 input does not start with the `RBV2` magic bytes.
    #[error("invalid v0.2 binary magic {found:?}; expected \"RBV2\"")]
    BadV2Magic {
        /// The four bytes found at the start of the input.
        found: [u8; 4],
    },
    /// Binary `.rbc` v0.2 input uses an unsupported format version.
    #[error("unsupported v0.2 binary format version {found}; expected 2")]
    UnsupportedV2Version {
        /// The format version found in the input header.
        found: u16,
    },
    /// A v0.2 camera setup failed validation.
    #[error("invalid v0.2 camera: {message}")]
    InvalidCameraV2 {
        /// Actionable description of the camera validation failure.
        message: String,
    },
    /// A v0.2 operation failed validation.
    #[error("op {op_index}: invalid v0.2 operation: {message}")]
    InvalidOpV2 {
        /// Index of the offending operation.
        op_index: usize,
        /// Actionable description of the validation failure.
        message: String,
    },
    /// A v0.2 program exceeds the maximum encoded size bound.
    #[error("v0.2 program is {bytes} bytes, exceeding the {max}-byte limit")]
    V2ProgramTooLarge {
        /// Actual program size in bytes.
        bytes: usize,
        /// Enforced maximum size in bytes.
        max: usize,
    },
    /// A v0.2 resource failed validation.
    #[error("invalid v0.2 resource: {message}")]
    InvalidResourceV2 {
        /// Actionable description of the resource validation failure.
        message: String,
    },
    /// `.rseq` encoding was given an empty frame list.
    #[error("cannot encode an empty .rseq sequence")]
    EmptySequence,
    /// `.rseq` frame payload failed `.rbc` decoding/validation.
    #[error("sequence frame {frame_index}: invalid .rbc payload: {source}")]
    InvalidSequenceFrameRbc {
        /// Frame index of the invalid payload.
        frame_index: u64,
        /// Underlying `.rbc` error.
        source: Box<IrError>,
    },
    /// `.rseq` frames disagree on canvas dimensions or frame rate.
    #[error("sequence frame {frame_index}: {message}")]
    InconsistentSequenceFrame {
        /// Frame index that disagreed.
        frame_index: u64,
        /// Actionable mismatch description.
        message: String,
    },
    /// More unique chunks than the `u32` chunk table can hold.
    #[error("too many unique sequence chunks: {count}")]
    TooManySequenceChunks {
        /// Number of chunks.
        count: usize,
    },
    /// `.rseq` input does not start with the `RSEQ` magic bytes.
    #[error("invalid .rseq magic {found:?}; expected \"RSEQ\"")]
    BadSequenceMagic {
        /// Four bytes found at the start of input.
        found: [u8; 4],
    },
    /// `.rseq` input uses an unsupported format version.
    #[error("unsupported .rseq format version {found}; expected 1")]
    UnsupportedSequenceVersion {
        /// Version found in the input header.
        found: u16,
    },
    /// `.rseq` input ended before a required field could be read.
    #[error("unexpected end of .rseq input while reading {context} at byte offset {offset}")]
    UnexpectedSequenceEof {
        /// Field/region being read.
        context: &'static str,
        /// Byte offset where the read was attempted.
        offset: usize,
    },
    /// `.rseq` input has bytes remaining after the declared container.
    #[error("trailing bytes after .rseq container: {count} byte(s) at byte offset {offset}")]
    TrailingSequenceBytes {
        /// Byte offset where trailing data starts.
        offset: usize,
        /// Number of trailing bytes.
        count: usize,
    },
    /// `.rseq` frame index table references a nonexistent chunk.
    #[error(
        "sequence frame {frame_index}: chunk_index {chunk_index} out of range for {chunk_count} chunks"
    )]
    ChunkIndexOutOfRange {
        /// Frame index in the table.
        frame_index: u64,
        /// Invalid chunk index.
        chunk_index: u32,
        /// Number of chunks present.
        chunk_count: u32,
    },
    /// Requested frame index does not exist in the container.
    #[error("frame index {frame_index} out of range for sequence with {frame_count} frames")]
    FrameIndexOutOfRange {
        /// Requested frame index.
        frame_index: u64,
        /// Number of frames in the container.
        frame_count: u64,
    },
    /// `.rseq` header metadata is malformed.
    #[error("invalid .rseq header: {message}")]
    InvalidSequenceHeader {
        /// Actionable description.
        message: String,
    },
    /// A container value could not be represented in the encoded field width.
    #[error("sequence value for {context} overflows the canonical encoding")]
    SequenceSizeOverflow {
        /// Field being encoded.
        context: &'static str,
    },
    /// `.rseq` structural/format constraint failed.
    #[error("malformed .rseq container: {message}")]
    SequenceFormat {
        /// Actionable description.
        message: String,
    },
    /// A stored chunk fails `.rbc` validation.
    #[error("sequence chunk {chunk_index}: corrupt .rbc payload: {source}")]
    SequenceChunkCorrupt {
        /// Chunk pool index.
        chunk_index: u32,
        /// Underlying `.rbc` error.
        source: Box<IrError>,
    },
    /// A chunk could not be compressed during `.rseq` encoding.
    #[error("failed to compress sequence chunk: {message}")]
    SequenceCompression {
        /// Actionable Zstd error message.
        message: String,
    },
    /// A compressed chunk could not be decompressed or had an unexpected length.
    #[error("sequence chunk {chunk_index}: decompression failed: {message}")]
    SequenceChunkDecompression {
        /// Chunk pool index.
        chunk_index: u32,
        /// Actionable Zstd/length error message.
        message: String,
    },
    /// A stored chunk's canvas/FPS metadata disagrees with the container.
    #[error("sequence chunk {chunk_index}: {message}")]
    SequenceChunkCanvasMismatch {
        /// Chunk pool index.
        chunk_index: u32,
        /// Actionable mismatch description.
        message: String,
    },
    /// Filesystem error reading an `.rseq` file.
    #[error("i/o error reading `{path}`: {message}")]
    SequenceIo {
        /// Path involved.
        path: std::path::PathBuf,
        /// Error description.
        message: String,
    },
    /// Seek/write error while streaming an `.rseq` container.
    #[error("i/o error writing `.rseq` stream: {message}")]
    SequenceWrite {
        /// Error description.
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(width: u32, height: u32) -> FrameHeader {
        FrameHeader {
            width,
            height,
            frame_index: 0,
            rate: Rational { num: 30, den: 1 },
        }
    }

    fn valid_program() -> FrameProgram {
        FrameProgram {
            header: header(4, 4),
            ops: vec![
                Op::Clear {
                    rgb: Rgb([0, 0, 0]),
                },
                Op::FillSpan {
                    offset: 0,
                    count: 16,
                    rgb: Rgb([1, 2, 3]),
                },
                Op::BlitRect {
                    x: 1,
                    y: 1,
                    w: 2,
                    h: 2,
                    rgb: Rgb([4, 5, 6]),
                },
                Op::BlitPixels {
                    offset: 0,
                    stride: 4,
                    w: 2,
                    h: 2,
                    pixels: vec![0; 2 * 2 * 3],
                },
            ],
        }
    }

    #[test]
    fn validates_valid_program() -> Result<(), IrError> {
        valid_program().validate()?;
        assert_eq!(header(4, 4).pixel_count()?, 16);
        assert_eq!(header(4, 4).framebuffer_len()?, 48);
        Ok(())
    }

    #[test]
    fn rejects_zero_rate_denominator() {
        let program = FrameProgram {
            header: FrameHeader {
                width: 2,
                height: 2,
                frame_index: 0,
                rate: Rational { num: 30, den: 0 },
            },
            ops: vec![],
        };
        assert_eq!(program.validate(), Err(IrError::ZeroRateDenominator));
    }

    #[test]
    fn rejects_zero_dimensions() {
        let zero_width = FrameProgram {
            header: header(0, 4),
            ops: vec![],
        };
        assert_eq!(zero_width.validate(), Err(IrError::ZeroWidth));

        let zero_height = FrameProgram {
            header: header(4, 0),
            ops: vec![],
        };
        assert_eq!(zero_height.validate(), Err(IrError::ZeroHeight));
    }

    #[test]
    fn rejects_framebuffer_size_overflow() {
        let program = FrameProgram {
            header: header(u32::MAX, u32::MAX),
            ops: vec![],
        };
        assert_eq!(
            program.validate(),
            Err(IrError::FramebufferSizeOverflow {
                width: u32::MAX,
                height: u32::MAX
            })
        );
    }

    #[test]
    fn rejects_fill_span_out_of_bounds() {
        let program = FrameProgram {
            header: header(4, 4),
            ops: vec![Op::FillSpan {
                offset: 10,
                count: 10,
                rgb: Rgb([1, 2, 3]),
            }],
        };
        assert_eq!(
            program.validate(),
            Err(IrError::FillSpanOutOfBounds {
                op_index: 0,
                offset: 10,
                count: 10,
                total_pixels: 16
            })
        );
    }

    #[test]
    fn rejects_fill_span_arithmetic_overflow() {
        let program = FrameProgram {
            header: header(4, 4),
            ops: vec![Op::FillSpan {
                offset: usize::MAX,
                count: 1,
                rgb: Rgb([1, 2, 3]),
            }],
        };
        assert_eq!(
            program.validate(),
            Err(IrError::SpanArithmeticOverflow {
                op_index: 0,
                offset: usize::MAX,
                count: 1
            })
        );
    }

    #[test]
    fn rejects_blit_rect_out_of_bounds() {
        let program = FrameProgram {
            header: header(4, 4),
            ops: vec![Op::BlitRect {
                x: 3,
                y: 0,
                w: 2,
                h: 1,
                rgb: Rgb([1, 2, 3]),
            }],
        };
        assert_eq!(
            program.validate(),
            Err(IrError::BlitRectOutOfBounds {
                op_index: 0,
                x: 3,
                y: 0,
                w: 2,
                h: 1,
                frame_width: 4,
                frame_height: 4
            })
        );
    }

    #[test]
    fn rejects_blit_pixels_length_mismatch() {
        let program = FrameProgram {
            header: header(4, 4),
            ops: vec![Op::BlitPixels {
                offset: 0,
                stride: 4,
                w: 2,
                h: 2,
                pixels: vec![0; 11],
            }],
        };
        assert_eq!(
            program.validate(),
            Err(IrError::BlitPixelsLengthMismatch {
                op_index: 0,
                w: 2,
                h: 2,
                expected: 12,
                actual: 11
            })
        );
    }

    #[test]
    fn rejects_blit_pixels_rows_out_of_bounds() {
        let program = FrameProgram {
            header: header(4, 4),
            ops: vec![Op::BlitPixels {
                offset: 14,
                stride: 1,
                w: 2,
                h: 2,
                pixels: vec![0; 12],
            }],
        };
        assert_eq!(
            program.validate(),
            Err(IrError::BlitPixelsOutOfBounds {
                op_index: 0,
                offset: 14,
                stride: 1,
                w: 2,
                h: 2,
                total_pixels: 16
            })
        );
    }

    #[test]
    fn rejects_blit_pixels_arithmetic_overflow() {
        let program = FrameProgram {
            header: header(4, 4),
            ops: vec![Op::BlitPixels {
                offset: 0,
                stride: usize::MAX,
                w: 1,
                h: 2,
                pixels: vec![0; 6],
            }],
        };
        assert_eq!(
            program.validate(),
            Err(IrError::BlitPixelsArithmeticOverflow { op_index: 0 })
        );
    }

    #[test]
    fn accepts_empty_blit_pixels_within_bounds() -> Result<(), IrError> {
        let program = FrameProgram {
            header: header(4, 4),
            ops: vec![Op::BlitPixels {
                offset: 16,
                stride: 0,
                w: 0,
                h: 0,
                pixels: vec![],
            }],
        };
        program.validate()
    }
}
