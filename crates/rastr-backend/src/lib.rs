//! Dumb, stateless CPU executor for the frozen v0.1 Layer 0 IR.
//!
//! The executor has zero awareness of 3D math, time, or global state. It takes
//! one self-contained [`FrameProgram`], validates it, and applies its operations
//! strictly in painter's order (last write wins) to a freshly allocated packed
//! RGB framebuffer.
//!
//! All slice manipulation is safe Rust. No `unsafe` code is permitted anywhere
//! in the workspace; the workspace-level `unsafe_code = "forbid"` lint enforces
//! this at build time.
//!
//! Stateless executor entry points (`execute_frame`, `execute_rbc`,
//! `execute_frame_v2*`, `compute_scopes_rgb`/`compute_scopes_rgba`) and the
//! `ColorScopes` JSON report are documented in `docs/library-api.md`. The
//! scopes report schema is `rastr schema --kind scopes`.

#![warn(missing_docs)]

use rastr_ir::{FrameHeader, FrameProgram, IrError, Op, decode_rbc};
use thiserror::Error;

pub mod aov;
pub mod path;
pub mod pbr;
pub mod scopes;
mod v2;
#[cfg(feature = "gpu")]
mod v2_gpu;
#[cfg(feature = "gpu")]
mod v2_gpu_wgsl;

pub use aov::{AovBuffersV2, AovPassV2, visualize_aov};
pub use scopes::{ColorScopes, compute_scopes_rgb, compute_scopes_rgba};
pub use v2::{
    execute_frame_v2, execute_frame_v2_aov, execute_frame_v2_with_validated_pool,
    execute_frame_v2_with_validated_pool_aov, execute_rbc_v2,
};
#[cfg(feature = "gpu")]
pub use v2_gpu::{GpuExecutorV2, execute_frame_v2_gpu, probe_gpu_adapter};

/// Errors produced by the pixel executor.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum BackendError {
    /// The input frame program failed IR validation.
    #[error(transparent)]
    Ir(#[from] IrError),
    /// A write target was shorter than the validated IR geometry promised.
    ///
    /// This is an internal invariant violation: the program was validated
    /// before execution, so hitting it indicates a bug in the executor.
    #[error(
        "op {op_index}: framebuffer slice too short for {op}; validated IR geometry guarantees it fits"
    )]
    FramebufferTooShort {
        /// Index of the operation that could not be applied.
        op_index: usize,
        /// Human-readable operation description.
        op: &'static str,
    },
    /// The v0.2 framebuffer byte size overflowed `usize`.
    #[error("framebuffer size overflow for {width}x{height} RGBA frame")]
    FramebufferOverflow {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// A `DrawQuad3D` instruction appeared before any `SetCamera`.
    #[error("op {op_index}: draw_quad3d requires a prior set_camera")]
    MissingCamera {
        /// Index of the offending operation.
        op_index: usize,
    },
    /// A v0.2 instruction is not implemented by the CPU slice executor.
    #[error("op {op_index}: v0.2 operation `{op}` is not supported by the CPU executor")]
    UnsupportedV2Op {
        /// Index of the offending operation.
        op_index: usize,
        /// Human-readable operation name.
        op: &'static str,
    },
    /// A v0.2 instruction is invalid in the current execution state.
    #[error("op {op_index}: invalid v0.2 execution state: {message}")]
    V2State {
        /// Index of the offending operation.
        op_index: usize,
        /// Actionable description of the state violation.
        message: String,
    },
    /// A v0.2 draw references a texture id absent from the resource pool.
    #[error("op {op_index}: unknown texture id {texture_id}")]
    UnknownTexture {
        /// Index of the offending operation.
        op_index: usize,
        /// Missing texture slot id.
        texture_id: u32,
    },
    /// A v0.2 draw references a path id absent from the resource pool.
    #[error("op {op_index}: unknown path id {path_id}")]
    UnknownPath {
        /// Index of the offending operation.
        op_index: usize,
        /// Missing path slot id.
        path_id: u32,
    },
    /// A v0.2 draw uses a blend mode not implemented by the CPU slice.
    #[error("op {op_index}: blend mode `{mode}` is not supported by the CPU executor")]
    UnsupportedBlendMode {
        /// Index of the offending operation.
        op_index: usize,
        /// Blend mode token.
        mode: &'static str,
    },
    /// A v0.2 draw references a texture format the CPU slice cannot sample.
    #[error("op {op_index}: texture {texture_id} uses an unsupported pixel format")]
    UnsupportedTextureFormat {
        /// Index of the offending operation.
        op_index: usize,
        /// Texture slot id.
        texture_id: u32,
    },
    /// The optional wgpu GPU backend could not be initialized or executed.
    #[cfg(feature = "gpu")]
    #[error("gpu backend error: {0}")]
    Gpu(String),
    /// Headless color-scope computation or serialization failed.
    #[error("color scopes: {0}")]
    Scopes(String),
}

/// Executes a validated [`FrameProgram`] into a packed RGB framebuffer.
///
/// The returned buffer is `width * height * 3` bytes in row-major order, with
/// three channel bytes per pixel (`R`, `G`, `B`). All pixels start as
/// `[0, 0, 0]` and operations are applied strictly in order.
pub fn execute_frame(program: &FrameProgram) -> Result<Vec<u8>, BackendError> {
    program.validate()?;
    let total_bytes = program
        .header
        .framebuffer_len()
        .map_err(BackendError::from)?;
    let mut framebuffer = vec![0_u8; total_bytes];

    for (op_index, op) in program.ops.iter().enumerate() {
        match op {
            Op::Clear { rgb } => {
                for pixel in framebuffer.chunks_exact_mut(3) {
                    pixel.copy_from_slice(&rgb.0);
                }
            }
            Op::FillSpan { offset, count, rgb } => {
                let start = offset
                    .checked_mul(3)
                    .ok_or(BackendError::FramebufferTooShort {
                        op_index,
                        op: "fill_span",
                    })?;
                let end =
                    start
                        .checked_add(count.checked_mul(3).ok_or(
                            BackendError::FramebufferTooShort {
                                op_index,
                                op: "fill_span",
                            },
                        )?)
                        .ok_or(BackendError::FramebufferTooShort {
                            op_index,
                            op: "fill_span",
                        })?;
                let slice =
                    framebuffer
                        .get_mut(start..end)
                        .ok_or(BackendError::FramebufferTooShort {
                            op_index,
                            op: "fill_span",
                        })?;
                for pixel in slice.chunks_exact_mut(3) {
                    pixel.copy_from_slice(&rgb.0);
                }
            }
            Op::BlitRect { x, y, w, h, rgb } => {
                let width = program.header.width as usize;
                let rect_x = *x as usize;
                let rect_y = *y as usize;
                let rect_w = *w as usize;
                let rect_h = *h as usize;
                for row in 0..rect_h {
                    let row_start_pixel = (rect_y + row) * width + rect_x;
                    let start_byte = row_start_pixel * 3;
                    let row_byte_len = rect_w * 3;
                    let end_byte = start_byte + row_byte_len;
                    let slice = framebuffer.get_mut(start_byte..end_byte).ok_or(
                        BackendError::FramebufferTooShort {
                            op_index,
                            op: "blit_rect",
                        },
                    )?;
                    for pixel in slice.chunks_exact_mut(3) {
                        pixel.copy_from_slice(&rgb.0);
                    }
                }
            }
            Op::BlitPixels {
                offset,
                stride,
                w,
                h,
                pixels,
            } => {
                let block_w = *w as usize;
                let block_h = *h as usize;
                for row in 0..block_h {
                    let src_start = row * block_w * 3;
                    let src_end = src_start + block_w * 3;
                    let src = pixels.get(src_start..src_end).ok_or(
                        BackendError::FramebufferTooShort {
                            op_index,
                            op: "blit_pixels source",
                        },
                    )?;
                    let dst_pixel = offset + row * stride;
                    let dst_start = dst_pixel * 3;
                    let dst_end = dst_start + block_w * 3;
                    let dst = framebuffer.get_mut(dst_start..dst_end).ok_or(
                        BackendError::FramebufferTooShort {
                            op_index,
                            op: "blit_pixels destination",
                        },
                    )?;
                    dst.copy_from_slice(src);
                }
            }
        }
    }

    Ok(framebuffer)
}

/// Decodes canonical `.rbc` bytes and executes the frame program.
///
/// Returns the decoded header together with the packed RGB framebuffer.
pub fn execute_rbc(bytes: &[u8]) -> Result<(FrameHeader, Vec<u8>), BackendError> {
    let program = decode_rbc(bytes)?;
    let framebuffer = execute_frame(&program)?;
    Ok((program.header, framebuffer))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rastr_ir::{FrameHeader, Op, Rational, Rgb, asm, decode_rbc, disasm, encode_rbc};

    fn header(width: u32, height: u32) -> FrameHeader {
        FrameHeader {
            width,
            height,
            frame_index: 0,
            rate: Rational { num: 30, den: 1 },
        }
    }

    fn rgb_at(buffer: &[u8], width: usize, x: usize, y: usize) -> [u8; 3] {
        let index = (y * width + x) * 3;
        [buffer[index], buffer[index + 1], buffer[index + 2]]
    }

    #[test]
    fn empty_program_yields_zeroed_black_buffer() -> Result<(), BackendError> {
        let program = FrameProgram {
            header: header(2, 2),
            ops: vec![],
        };
        let buffer = execute_frame(&program)?;
        assert_eq!(buffer, vec![0_u8; 2 * 2 * 3]);
        Ok(())
    }

    #[test]
    fn clear_fills_every_pixel() -> Result<(), BackendError> {
        let program = FrameProgram {
            header: header(2, 2),
            ops: vec![Op::Clear {
                rgb: Rgb([1, 2, 3]),
            }],
        };
        let buffer = execute_frame(&program)?;
        assert_eq!(buffer, vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]);
        Ok(())
    }

    #[test]
    fn fill_span_writes_exact_range() -> Result<(), BackendError> {
        let program = FrameProgram {
            header: header(3, 2),
            ops: vec![Op::FillSpan {
                offset: 2,
                count: 3,
                rgb: Rgb([10, 20, 30]),
            }],
        };
        let buffer = execute_frame(&program)?;
        let mut expected = vec![0_u8; 6 * 3];
        for pixel in 2..5 {
            expected[pixel * 3..pixel * 3 + 3].copy_from_slice(&[10, 20, 30]);
        }
        assert_eq!(buffer, expected);
        Ok(())
    }

    #[test]
    fn blit_rect_writes_exact_rectangle() -> Result<(), BackendError> {
        let program = FrameProgram {
            header: header(4, 4),
            ops: vec![Op::BlitRect {
                x: 1,
                y: 1,
                w: 2,
                h: 2,
                rgb: Rgb([7, 8, 9]),
            }],
        };
        let buffer = execute_frame(&program)?;
        let mut expected = vec![0_u8; 16 * 3];
        for y in 1..3 {
            for x in 1..3 {
                let index = (y * 4 + x) * 3;
                expected[index..index + 3].copy_from_slice(&[7, 8, 9]);
            }
        }
        assert_eq!(buffer, expected);
        Ok(())
    }

    #[test]
    fn blit_pixels_respects_stride() -> Result<(), BackendError> {
        let source = vec![
            1, 2, 3, 4, 5, 6, // row 0 (2 pixels)
            7, 8, 9, 10, 11, 12, // row 1 (2 pixels)
        ];
        let program = FrameProgram {
            header: header(3, 3),
            ops: vec![Op::BlitPixels {
                offset: 1,
                stride: 3,
                w: 2,
                h: 2,
                pixels: source,
            }],
        };
        let buffer = execute_frame(&program)?;
        assert_eq!(rgb_at(&buffer, 3, 0, 0), [0, 0, 0]);
        assert_eq!(rgb_at(&buffer, 3, 1, 0), [1, 2, 3]);
        assert_eq!(rgb_at(&buffer, 3, 2, 0), [4, 5, 6]);
        assert_eq!(rgb_at(&buffer, 3, 0, 1), [0, 0, 0]);
        assert_eq!(rgb_at(&buffer, 3, 1, 1), [7, 8, 9]);
        assert_eq!(rgb_at(&buffer, 3, 2, 1), [10, 11, 12]);
        assert_eq!(rgb_at(&buffer, 3, 1, 2), [0, 0, 0]);
        Ok(())
    }

    #[test]
    fn later_ops_overwrite_earlier_ops_in_painters_order() -> Result<(), BackendError> {
        let program = FrameProgram {
            header: header(2, 2),
            ops: vec![
                Op::Clear {
                    rgb: Rgb([100, 100, 100]),
                },
                Op::FillSpan {
                    offset: 0,
                    count: 2,
                    rgb: Rgb([1, 1, 1]),
                },
                Op::BlitRect {
                    x: 1,
                    y: 0,
                    w: 1,
                    h: 1,
                    rgb: Rgb([2, 2, 2]),
                },
                Op::BlitPixels {
                    offset: 3,
                    stride: 2,
                    w: 1,
                    h: 1,
                    pixels: vec![3, 3, 3],
                },
            ],
        };
        let buffer = execute_frame(&program)?;
        assert_eq!(rgb_at(&buffer, 2, 0, 0), [1, 1, 1]);
        assert_eq!(rgb_at(&buffer, 2, 1, 0), [2, 2, 2]);
        assert_eq!(rgb_at(&buffer, 2, 0, 1), [100, 100, 100]);
        assert_eq!(rgb_at(&buffer, 2, 1, 1), [3, 3, 3]);
        Ok(())
    }

    #[test]
    fn execution_is_identical_after_binary_and_text_round_trips() -> Result<(), BackendError> {
        let program = FrameProgram {
            header: header(3, 2),
            ops: vec![
                Op::Clear {
                    rgb: Rgb([9, 8, 7]),
                },
                Op::BlitRect {
                    x: 1,
                    y: 0,
                    w: 2,
                    h: 2,
                    rgb: Rgb([200, 100, 50]),
                },
                Op::BlitPixels {
                    offset: 0,
                    stride: 3,
                    w: 1,
                    h: 2,
                    pixels: vec![11, 22, 33, 44, 55, 66],
                },
            ],
        };
        let direct = execute_frame(&program)?;
        let bytes = encode_rbc(&program)?;
        let decoded = decode_rbc(&bytes)?;
        let text = disasm(&decoded);
        let assembled = asm(&text)?;
        let round_tripped = execute_frame(&assembled)?;
        assert_eq!(direct, round_tripped);

        let (header, via_rbc) = execute_rbc(&bytes)?;
        assert_eq!(header, program.header);
        assert_eq!(via_rbc, direct);
        Ok(())
    }

    #[test]
    fn execute_frame_rejects_invalid_program() {
        let program = FrameProgram {
            header: header(2, 2),
            ops: vec![Op::FillSpan {
                offset: 3,
                count: 2,
                rgb: Rgb([0, 0, 0]),
            }],
        };
        assert_eq!(
            execute_frame(&program),
            Err(BackendError::Ir(rastr_ir::IrError::FillSpanOutOfBounds {
                op_index: 0,
                offset: 3,
                count: 2,
                total_pixels: 4
            }))
        );
    }

    #[test]
    fn execute_rbc_rejects_bad_binary() {
        assert!(matches!(
            execute_rbc(b"not a valid rbc file"),
            Err(BackendError::Ir(rastr_ir::IrError::BadMagic { .. }))
        ));
    }
}
