//! Canonical `.rseq` single-file multi-frame sequence container.
//!
//! Layered strictly above the frozen canonical `.rbc` frame bitcode without
//! changing the `.rbc` layout or Layer 0 opcodes:
//!
//! Version 2 (current, canonical output):
//!
//! ```text
//! offset  size  field
//! 0       4     magic = b"RSEQ"
//! 4       2     format version = 2 (u16 LE)
//! 6       4     canvas width (u32 LE)
//! 10      4     canvas height (u32 LE)
//! 14      4     fps numerator (u32 LE)
//! 18      4     fps denominator (u32 LE)
//! 22      8     frame_count (u64 LE)
//! 30      4     chunk_count (u32 LE)
//! 34      ...   chunk pool, per unique chunk:
//!                 raw_len: u64 LE          (decoded .rbc byte length)
//!                 compressed_len: u64 LE   (stored byte length)
//!                 stored bytes: [u8; compressed_len]
//! ...     ...   frame index table: frame_count * u32 LE chunk_index
//! ...     8     audio_len (u64 LE; 0 = silent)
//! ...     ...   raw WAV bytes (audio_len bytes)
//! ```
//!
//! When `compressed_len == raw_len` the stored bytes are the raw canonical
//! `.rbc` payload (compression did not shrink it). When
//! `compressed_len < raw_len` the stored bytes are a single standard Zstd frame
//! produced deterministically at a fixed level. Version 1 files (raw chunks
//! prefixed only by `byte_len: u64`) remain decodable for backwards
//! compatibility.
//!
//! Duplicate frame payloads are stored exactly once in deterministic first-seen
//! order; the frame index table references pool entries so repeated/static
//! frames cost zero duplicate bytes on disk.

use crate::{FrameHeader, IrError, Rational, decode_rbc};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use zstd_rs::{CompressionConfig, Compressor, Decompressor};

/// Four-byte magic prefix of every `.rseq` file.
pub const RSEQ_MAGIC: [u8; 4] = *b"RSEQ";

/// Current `.rseq` format version (chunk pool with deterministic Zstd compression).
pub const RSEQ_FORMAT_VERSION: u16 = 2;

/// Legacy `.rseq` format version (uncompressed raw chunk pool), still decoded.
pub const RSEQ_FORMAT_VERSION_V1: u16 = 1;

/// Fixed header size in bytes (magic through chunk_count).
pub const RSEQ_HEADER_LEN: usize = 34;

/// Decoded `.rseq` sequence container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceContainer {
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
    /// Rational frame rate numerator.
    pub fps_num: u32,
    /// Rational frame rate denominator.
    pub fps_den: u32,
    /// Number of frames in the sequence.
    pub frame_count: u64,
    /// Unique canonical `.rbc` chunks in deterministic first-seen order
    /// (decoded raw bytes).
    pub chunks: Vec<Vec<u8>>,
    /// Raw byte length of each chunk in the pool (as stored in the container
    /// metadata, before decompression).
    pub chunk_raw_lens: Vec<u64>,
    /// Stored byte length of each chunk in the pool. Equal to the corresponding
    /// `chunk_raw_lens` entry when stored raw; smaller when Zstd-compressed.
    pub chunk_compressed_lens: Vec<u64>,
    /// Frame index table mapping each frame to a chunk index.
    pub frame_chunks: Vec<u32>,
    /// Optional embedded WAV audio bytes (`None` when `audio_len == 0`).
    pub audio_wav: Option<Vec<u8>>,
}

impl SequenceContainer {
    /// Returns the rational frame rate.
    #[must_use]
    pub fn rate(&self) -> Rational {
        Rational {
            num: self.fps_num,
            den: self.fps_den,
        }
    }

    /// Returns the canonical `.rbc` bytes for `frame_index` in O(1).
    pub fn frame_rbc(&self, frame_index: u64) -> Result<&[u8], IrError> {
        if frame_index >= self.frame_count {
            return Err(IrError::FrameIndexOutOfRange {
                frame_index,
                frame_count: self.frame_count,
            });
        }
        let table_index =
            usize::try_from(frame_index).map_err(|_| IrError::SequenceSizeOverflow {
                context: "frame index",
            })?;
        let chunk_index =
            *self
                .frame_chunks
                .get(table_index)
                .ok_or(IrError::FrameIndexOutOfRange {
                    frame_index,
                    frame_count: self.frame_count,
                })?;
        let chunk_slot =
            usize::try_from(chunk_index).map_err(|_| IrError::SequenceSizeOverflow {
                context: "chunk index",
            })?;
        self.chunks
            .get(chunk_slot)
            .map(Vec::as_slice)
            .ok_or_else(|| IrError::ChunkIndexOutOfRange {
                frame_index,
                chunk_index,
                chunk_count: u32::try_from(self.chunks.len()).unwrap_or(u32::MAX),
            })
    }

    /// Returns the embedded audio bytes if present.
    #[must_use]
    pub fn audio_bytes(&self) -> Option<&[u8]> {
        self.audio_wav.as_deref()
    }

    /// Total raw (decoded) bytes represented by the chunk pool.
    #[must_use]
    pub fn chunk_pool_raw_bytes(&self) -> u64 {
        self.chunk_raw_lens
            .iter()
            .copied()
            .fold(0, u64::saturating_add)
    }

    /// Total stored (encoded) bytes in the chunk pool.
    #[must_use]
    pub fn chunk_pool_compressed_bytes(&self) -> u64 {
        self.chunk_compressed_lens
            .iter()
            .copied()
            .fold(0, u64::saturating_add)
    }
}

/// Encodes `.rbc` frame payloads and optional WAV bytes into canonical `.rseq`.
///
/// - validates every frame payload as canonical `.rbc`,
/// - requires consistent canvas width/height/rational FPS across frames,
/// - deduplicates identical frame bytes in deterministic first-seen order,
/// - validates audio bytes as RIFF/WAVE magic when non-empty (the full audio
///   payload is preserved byte-for-byte).
pub fn encode_rseq(frames: &[Vec<u8>], audio_wav: Option<&[u8]>) -> Result<Vec<u8>, IrError> {
    if frames.is_empty() {
        return Err(IrError::EmptySequence);
    }
    let first = decode_rbc(&frames[0]).map_err(|error| IrError::InvalidSequenceFrameRbc {
        frame_index: 0,
        source: Box::new(error),
    })?;
    let width = first.header.width;
    let height = first.header.height;
    let fps_num = first.header.rate.num;
    let fps_den = first.header.rate.den;

    let frame_count = u64::try_from(frames.len()).map_err(|_| IrError::SequenceSizeOverflow {
        context: "frame_count",
    })?;

    let mut chunks: Vec<Vec<u8>> = Vec::new();
    let mut seen: HashMap<&[u8], u32> = HashMap::new();
    let mut frame_chunks: Vec<u32> = Vec::with_capacity(frames.len());

    for (index, frame) in frames.iter().enumerate() {
        let frame_index = u64::try_from(index).map_err(|_| IrError::SequenceSizeOverflow {
            context: "frame index",
        })?;
        let program = decode_rbc(frame).map_err(|error| IrError::InvalidSequenceFrameRbc {
            frame_index,
            source: Box::new(error),
        })?;
        if program.header.width != width
            || program.header.height != height
            || program.header.rate
                != (Rational {
                    num: fps_num,
                    den: fps_den,
                })
        {
            return Err(IrError::InconsistentSequenceFrame {
                frame_index,
                message: format!(
                    "frame canvas {}x{} @ {}/{} does not match sequence canvas {width}x{height} @ {fps_num}/{fps_den}",
                    program.header.width,
                    program.header.height,
                    program.header.rate.num,
                    program.header.rate.den
                ),
            });
        }
        let chunk_index = if let Some(&existing) = seen.get(frame.as_slice()) {
            existing
        } else {
            let new_index =
                u32::try_from(chunks.len()).map_err(|_| IrError::TooManySequenceChunks {
                    count: chunks.len() + 1,
                })?;
            chunks.push(frame.clone());
            seen.insert(frame.as_slice(), new_index);
            new_index
        };
        frame_chunks.push(chunk_index);
    }

    let chunk_count = u32::try_from(chunks.len()).map_err(|_| IrError::TooManySequenceChunks {
        count: chunks.len(),
    })?;
    let audio = audio_wav.filter(|bytes| !bytes.is_empty());
    if let Some(bytes) = audio {
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(IrError::SequenceFormat {
                message: "embedded audio is not a RIFF/WAVE payload".to_string(),
            });
        }
    }
    let audio_len = match audio {
        None => 0_u64,
        Some(bytes) => u64::try_from(bytes.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "audio_len",
        })?,
    };

    let mut out = Vec::new();
    out.extend_from_slice(&RSEQ_MAGIC);
    out.extend_from_slice(&RSEQ_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&fps_num.to_le_bytes());
    out.extend_from_slice(&fps_den.to_le_bytes());
    out.extend_from_slice(&frame_count.to_le_bytes());
    out.extend_from_slice(&chunk_count.to_le_bytes());
    for chunk in &chunks {
        let raw_len = u64::try_from(chunk.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "chunk raw_len",
        })?;
        let compressed = compress_chunk(chunk)?;
        let (stored, compressed_len) = if compressed.len() < chunk.len() {
            let compressed_len =
                u64::try_from(compressed.len()).map_err(|_| IrError::SequenceSizeOverflow {
                    context: "chunk compressed_len",
                })?;
            (compressed.as_slice(), compressed_len)
        } else {
            (chunk.as_slice(), raw_len)
        };
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&compressed_len.to_le_bytes());
        out.extend_from_slice(stored);
    }
    for &chunk_index in &frame_chunks {
        out.extend_from_slice(&chunk_index.to_le_bytes());
    }
    out.extend_from_slice(&audio_len.to_le_bytes());
    if let Some(bytes) = audio {
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

/// Summary returned after a streaming `.rseq` write finishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceWriteStats {
    /// Number of frames written.
    pub frame_count: u64,
    /// Number of unique chunks written to the pool.
    pub chunk_count: u32,
    /// Number of frames that reused an already-written chunk.
    pub deduplicated_frames: u64,
}

/// Streaming canonical `.rseq` v2 writer with bounded memory.
///
/// Chunks are deduplicated by SHA-256 in strict first-seen order and written
/// (raw or deterministically Zstd-compressed) directly to the output stream,
/// so unique `.rbc` payloads are never all held in memory at once. The writer
/// reserves a 34-byte header, streams chunks after it, then appends the frame
/// index table and audio payload and seeks back to patch the final header with
/// `frame_count` and `chunk_count`.
pub struct RseqWriter<W: Write + Seek> {
    writer: W,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    frame_count: u64,
    chunk_count: u32,
    deduplicated_frames: u64,
    seen: HashMap<[u8; 32], u32>,
    frame_chunks: Vec<u32>,
    finished: bool,
}

fn stream_write_error(error: std::io::Error) -> IrError {
    IrError::SequenceWrite {
        message: error.to_string(),
    }
}

impl<W: Write + Seek> RseqWriter<W> {
    /// Creates a streaming writer positioned after a reserved `.rseq` header.
    ///
    /// The supplied writer should be empty/truncated at position zero; bytes
    /// from offset 0 are overwritten with the canonical v2 stream.
    pub fn new(mut writer: W) -> Result<Self, IrError> {
        writer
            .seek(SeekFrom::Start(0))
            .map_err(stream_write_error)?;
        writer
            .write_all(&[0_u8; RSEQ_HEADER_LEN])
            .map_err(stream_write_error)?;
        Ok(Self {
            writer,
            width: 0,
            height: 0,
            fps_num: 0,
            fps_den: 0,
            frame_count: 0,
            chunk_count: 0,
            deduplicated_frames: 0,
            seen: HashMap::new(),
            frame_chunks: Vec::new(),
            finished: false,
        })
    }

    /// Pushes the next canonical `.rbc` frame in strictly ascending order.
    ///
    /// Validates the frame and its canvas/FPS consistency, deduplicates exact
    /// payloads by SHA-256, and streams any new unique chunk immediately.
    pub fn push_frame(&mut self, frame: &[u8]) -> Result<(), IrError> {
        if self.finished {
            return Err(IrError::SequenceWrite {
                message: "cannot push frames after finish".to_string(),
            });
        }
        let frame_index = self.frame_count;
        let program = decode_rbc(frame).map_err(|error| IrError::InvalidSequenceFrameRbc {
            frame_index,
            source: Box::new(error),
        })?;
        if self.frame_count == 0 {
            self.width = program.header.width;
            self.height = program.header.height;
            self.fps_num = program.header.rate.num;
            self.fps_den = program.header.rate.den;
        } else if program.header.width != self.width
            || program.header.height != self.height
            || program.header.rate
                != (Rational {
                    num: self.fps_num,
                    den: self.fps_den,
                })
        {
            return Err(IrError::InconsistentSequenceFrame {
                frame_index,
                message: format!(
                    "frame canvas {}x{} @ {}/{} does not match sequence canvas {}x{} @ {}/{}",
                    program.header.width,
                    program.header.height,
                    program.header.rate.num,
                    program.header.rate.den,
                    self.width,
                    self.height,
                    self.fps_num,
                    self.fps_den
                ),
            });
        }

        let digest: [u8; 32] = Sha256::digest(frame).into();
        let chunk_index = if let Some(&existing) = self.seen.get(&digest) {
            self.deduplicated_frames =
                self.deduplicated_frames
                    .checked_add(1)
                    .ok_or(IrError::SequenceSizeOverflow {
                        context: "deduplicated_frames",
                    })?;
            existing
        } else {
            let next_count =
                usize::try_from(self.chunk_count).map_err(|_| IrError::SequenceSizeOverflow {
                    context: "chunk_count",
                })? + 1;
            let new_index = self.chunk_count;
            let raw_len =
                u64::try_from(frame.len()).map_err(|_| IrError::SequenceSizeOverflow {
                    context: "chunk raw_len",
                })?;
            let compressed = compress_chunk(frame)?;
            let (stored, compressed_len) = if compressed.len() < frame.len() {
                let compressed_len =
                    u64::try_from(compressed.len()).map_err(|_| IrError::SequenceSizeOverflow {
                        context: "chunk compressed_len",
                    })?;
                (compressed.as_slice(), compressed_len)
            } else {
                (frame, raw_len)
            };
            self.writer
                .write_all(&raw_len.to_le_bytes())
                .map_err(stream_write_error)?;
            self.writer
                .write_all(&compressed_len.to_le_bytes())
                .map_err(stream_write_error)?;
            self.writer.write_all(stored).map_err(stream_write_error)?;
            self.seen.insert(digest, new_index);
            self.chunk_count = self
                .chunk_count
                .checked_add(1)
                .ok_or(IrError::TooManySequenceChunks { count: next_count })?;
            new_index
        };
        self.frame_chunks.push(chunk_index);
        self.frame_count =
            self.frame_count
                .checked_add(1)
                .ok_or(IrError::SequenceSizeOverflow {
                    context: "frame_count",
                })?;
        Ok(())
    }

    /// Finalizes the container with optional RIFF/WAVE audio and returns the
    /// underlying writer positioned at the end of the stream.
    pub fn finish(mut self, audio_wav: Option<&[u8]>) -> Result<(W, SequenceWriteStats), IrError> {
        if self.frame_count == 0 {
            return Err(IrError::EmptySequence);
        }
        let frame_count =
            u64::try_from(self.frame_chunks.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "frame_count",
            })?;
        if frame_count != self.frame_count {
            return Err(IrError::SequenceWrite {
                message: "internal frame count mismatch during finish".to_string(),
            });
        }
        let chunk_count = self.chunk_count;
        let audio = audio_wav.filter(|bytes| !bytes.is_empty());
        if let Some(bytes) = audio {
            if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
                return Err(IrError::SequenceFormat {
                    message: "embedded audio is not a RIFF/WAVE payload".to_string(),
                });
            }
        }
        let audio_len = match audio {
            None => 0_u64,
            Some(bytes) => {
                u64::try_from(bytes.len()).map_err(|_| IrError::SequenceSizeOverflow {
                    context: "audio_len",
                })?
            }
        };
        // Ensure we are positioned at the end of the chunk pool before the
        // trailing frame table and audio bytes.
        self.writer.flush().map_err(stream_write_error)?;
        self.writer
            .seek(SeekFrom::End(0))
            .map_err(stream_write_error)?;
        for &chunk_index in &self.frame_chunks {
            self.writer
                .write_all(&chunk_index.to_le_bytes())
                .map_err(stream_write_error)?;
        }
        self.writer
            .write_all(&audio_len.to_le_bytes())
            .map_err(stream_write_error)?;
        if let Some(bytes) = audio {
            self.writer.write_all(bytes).map_err(stream_write_error)?;
        }
        // Patch the reserved header with final frame/chunk counts.
        self.writer.flush().map_err(stream_write_error)?;
        self.writer
            .seek(SeekFrom::Start(0))
            .map_err(stream_write_error)?;
        self.writer
            .write_all(&RSEQ_MAGIC)
            .map_err(stream_write_error)?;
        self.writer
            .write_all(&RSEQ_FORMAT_VERSION.to_le_bytes())
            .map_err(stream_write_error)?;
        self.writer
            .write_all(&self.width.to_le_bytes())
            .map_err(stream_write_error)?;
        self.writer
            .write_all(&self.height.to_le_bytes())
            .map_err(stream_write_error)?;
        self.writer
            .write_all(&self.fps_num.to_le_bytes())
            .map_err(stream_write_error)?;
        self.writer
            .write_all(&self.fps_den.to_le_bytes())
            .map_err(stream_write_error)?;
        self.writer
            .write_all(&frame_count.to_le_bytes())
            .map_err(stream_write_error)?;
        self.writer
            .write_all(&chunk_count.to_le_bytes())
            .map_err(stream_write_error)?;
        self.writer.flush().map_err(stream_write_error)?;
        self.finished = true;
        let stats = SequenceWriteStats {
            frame_count,
            chunk_count,
            deduplicated_frames: self.deduplicated_frames,
        };
        Ok((self.writer, stats))
    }
}

/// Convenience helper that streams a slice of `.rbc` frames through
/// [`RseqWriter`], producing bytes identical to [`encode_rseq`].
pub fn write_rseq_streaming<W: Write + Seek>(
    writer: W,
    frames: &[impl AsRef<[u8]>],
    audio_wav: Option<&[u8]>,
) -> Result<(W, SequenceWriteStats), IrError> {
    let mut rseq = RseqWriter::new(writer)?;
    for frame in frames {
        rseq.push_frame(frame.as_ref())?;
    }
    rseq.finish(audio_wav)
}

/// Decodes and strictly validates canonical `.rseq` bytes.
pub fn decode_rseq(bytes: &[u8]) -> Result<SequenceContainer, IrError> {
    let mut cursor = SequenceCursor::new(bytes);

    let magic = cursor.read_array::<4>("magic")?;
    if magic != RSEQ_MAGIC {
        return Err(IrError::BadSequenceMagic { found: magic });
    }
    let version = cursor.read_u16("version")?;
    if version != RSEQ_FORMAT_VERSION && version != RSEQ_FORMAT_VERSION_V1 {
        return Err(IrError::UnsupportedSequenceVersion { found: version });
    }
    let is_v2 = version == RSEQ_FORMAT_VERSION;
    let width = cursor.read_u32("width")?;
    let height = cursor.read_u32("height")?;
    let fps_num = cursor.read_u32("fps_num")?;
    let fps_den = cursor.read_u32("fps_den")?;
    let frame_count = cursor.read_u64("frame_count")?;
    let chunk_count = cursor.read_u32("chunk_count")?;

    // Validate canvas metadata invariants before allocating.
    FrameHeader {
        width,
        height,
        frame_index: 0,
        rate: Rational {
            num: fps_num,
            den: fps_den,
        },
    }
    .validate()
    .map_err(|error| IrError::InvalidSequenceHeader {
        message: error.to_string(),
    })?;

    let remaining = cursor.remaining();
    let chunk_count_usize =
        usize::try_from(chunk_count).map_err(|_| IrError::SequenceSizeOverflow {
            context: "chunk_count",
        })?;
    // Every v1 chunk consumes at least its 8-byte length prefix; every v2 chunk
    // consumes at least its 16-byte (raw_len, compressed_len) header.
    let min_chunk_header = if is_v2 { 16 } else { 8 };
    if chunk_count_usize > remaining / min_chunk_header {
        return Err(IrError::UnexpectedSequenceEof {
            context: "chunk pool",
            offset: cursor.position(),
        });
    }
    let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(chunk_count_usize);
    let mut chunk_raw_lens: Vec<u64> = Vec::with_capacity(chunk_count_usize);
    let mut chunk_compressed_lens: Vec<u64> = Vec::with_capacity(chunk_count_usize);
    for chunk_index in 0..chunk_count {
        let (chunk_bytes, raw_len, compressed_len) = if is_v2 {
            let raw_len_u64 = cursor.read_u64("chunk raw_len")?;
            let compressed_len_u64 = cursor.read_u64("chunk compressed_len")?;
            let raw_len =
                usize::try_from(raw_len_u64).map_err(|_| IrError::SequenceSizeOverflow {
                    context: "chunk raw_len",
                })?;
            let compressed_len =
                usize::try_from(compressed_len_u64).map_err(|_| IrError::SequenceSizeOverflow {
                    context: "chunk compressed_len",
                })?;
            if compressed_len == 0 || compressed_len > raw_len {
                return Err(IrError::SequenceFormat {
                    message: format!(
                        "chunk {chunk_index}: compressed_len {compressed_len_u64} must be in 1..=raw_len {raw_len_u64}"
                    ),
                });
            }
            if compressed_len > cursor.remaining() {
                return Err(IrError::UnexpectedSequenceEof {
                    context: "chunk payload",
                    offset: cursor.position(),
                });
            }
            let stored = cursor.read_bytes(compressed_len, "chunk payload")?;
            let decoded = if compressed_len == raw_len {
                stored.to_vec()
            } else {
                decompress_chunk(stored, raw_len, chunk_index)?
            };
            (decoded, raw_len_u64, compressed_len_u64)
        } else {
            let chunk_len_u64 = cursor.read_u64("chunk byte_len")?;
            let chunk_len =
                usize::try_from(chunk_len_u64).map_err(|_| IrError::SequenceSizeOverflow {
                    context: "chunk byte_len",
                })?;
            if chunk_len > cursor.remaining() {
                return Err(IrError::UnexpectedSequenceEof {
                    context: "chunk payload",
                    offset: cursor.position(),
                });
            }
            let chunk_bytes = cursor.read_bytes(chunk_len, "chunk payload")?.to_vec();
            (chunk_bytes, chunk_len_u64, chunk_len_u64)
        };
        let program = decode_rbc(&chunk_bytes).map_err(|error| IrError::SequenceChunkCorrupt {
            chunk_index,
            source: Box::new(error),
        })?;
        if program.header.width != width
            || program.header.height != height
            || program.header.rate
                != (Rational {
                    num: fps_num,
                    den: fps_den,
                })
        {
            return Err(IrError::SequenceChunkCanvasMismatch {
                chunk_index,
                message: format!(
                    "chunk canvas {}x{} @ {}/{} does not match container canvas {width}x{height} @ {fps_num}/{fps_den}",
                    program.header.width,
                    program.header.height,
                    program.header.rate.num,
                    program.header.rate.den
                ),
            });
        }
        chunks.push(chunk_bytes);
        chunk_raw_lens.push(raw_len);
        chunk_compressed_lens.push(compressed_len);
    }

    let frame_count_usize =
        usize::try_from(frame_count).map_err(|_| IrError::SequenceSizeOverflow {
            context: "frame_count",
        })?;
    let table_bytes = frame_count_usize
        .checked_mul(4)
        .ok_or(IrError::SequenceSizeOverflow {
            context: "frame index table",
        })?;
    if table_bytes > cursor.remaining() {
        return Err(IrError::UnexpectedSequenceEof {
            context: "frame index table",
            offset: cursor.position(),
        });
    }
    let mut frame_chunks: Vec<u32> = Vec::with_capacity(frame_count_usize);
    for frame_index_u64 in 0..frame_count {
        let chunk_index = cursor.read_u32("frame chunk_index")?;
        if u64::from(chunk_index) >= u64::from(chunk_count) {
            return Err(IrError::ChunkIndexOutOfRange {
                frame_index: frame_index_u64,
                chunk_index,
                chunk_count,
            });
        }
        frame_chunks.push(chunk_index);
    }

    let audio_len_u64 = cursor.read_u64("audio_len")?;
    let audio_len = usize::try_from(audio_len_u64).map_err(|_| IrError::SequenceSizeOverflow {
        context: "audio_len",
    })?;
    if audio_len > cursor.remaining() {
        return Err(IrError::UnexpectedSequenceEof {
            context: "audio payload",
            offset: cursor.position(),
        });
    }
    let audio_bytes = cursor.read_bytes(audio_len, "audio payload")?;
    let audio_wav = if audio_len == 0 {
        None
    } else {
        if audio_len < 12 || &audio_bytes[0..4] != b"RIFF" || &audio_bytes[8..12] != b"WAVE" {
            return Err(IrError::SequenceFormat {
                message: "embedded audio is not a RIFF/WAVE payload".to_string(),
            });
        }
        Some(audio_bytes.to_vec())
    };

    if cursor.remaining() != 0 {
        return Err(IrError::TrailingSequenceBytes {
            offset: cursor.position(),
            count: cursor.remaining(),
        });
    }

    Ok(SequenceContainer {
        width,
        height,
        fps_num,
        fps_den,
        frame_count,
        chunks,
        chunk_raw_lens,
        chunk_compressed_lens,
        frame_chunks,
        audio_wav,
    })
}

/// Compresses one raw `.rbc` chunk deterministically with Zstd.
///
/// Uses a fresh single-threaded compressor at the fixed level from
/// [`CompressionConfig::DEFAULT`] (level 3, standard frame, content size
/// recorded, no checksum, no dictionary). No timestamps or threading are
/// involved, so the output is a pure function of the chunk bytes.
fn compress_chunk(raw: &[u8]) -> Result<Vec<u8>, IrError> {
    let mut compressor = Compressor::new(CompressionConfig::DEFAULT).map_err(|error| {
        IrError::SequenceCompression {
            message: error.to_string(),
        }
    })?;
    let mut compressed = Vec::new();
    compressor
        .compress(raw, None, &mut compressed)
        .map_err(|error| IrError::SequenceCompression {
            message: error.to_string(),
        })?;
    Ok(compressed)
}

/// Decompresses one Zstd-compressed `.rbc` chunk with strict length checks.
fn decompress_chunk(
    stored: &[u8],
    expected_raw_len: usize,
    chunk_index: u32,
) -> Result<Vec<u8>, IrError> {
    let mut decompressor = Decompressor::new();
    let mut out = Vec::new();
    let consumed = decompressor
        .decompress_frame(stored, None, expected_raw_len, &mut out)
        .map_err(|error| IrError::SequenceChunkDecompression {
            chunk_index,
            message: error.to_string(),
        })?;
    if consumed != stored.len() {
        return Err(IrError::SequenceChunkDecompression {
            chunk_index,
            message: format!(
                "compressed payload has {} trailing bytes after the Zstd frame",
                stored.len() - consumed
            ),
        });
    }
    if out.len() != expected_raw_len {
        return Err(IrError::SequenceChunkDecompression {
            chunk_index,
            message: format!(
                "decoded {} bytes, expected raw_len {expected_raw_len}",
                out.len()
            ),
        });
    }
    Ok(out)
}

/// Reads and decodes an `.rseq` file from disk.
pub fn read_rseq_file(path: &Path) -> Result<SequenceContainer, IrError> {
    let bytes = fs::read(path).map_err(|source| IrError::SequenceIo {
        path: path.to_path_buf(),
        message: source.to_string(),
    })?;
    decode_rseq(&bytes)
}

struct SequenceCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SequenceCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn read_bytes(&mut self, len: usize, context: &'static str) -> Result<&'a [u8], IrError> {
        let start = self.pos;
        let end = start
            .checked_add(len)
            .ok_or(IrError::UnexpectedSequenceEof {
                context,
                offset: start,
            })?;
        let slice = self
            .bytes
            .get(start..end)
            .ok_or(IrError::UnexpectedSequenceEof {
                context,
                offset: start,
            })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self, context: &'static str) -> Result<[u8; N], IrError> {
        let slice = self.read_bytes(N, context)?;
        let mut array = [0_u8; N];
        array.copy_from_slice(slice);
        Ok(array)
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FrameProgram, Op, Rgb, encode_rbc};

    fn frame_program(index: u64, width: u32, height: u32, rgb: Rgb) -> FrameProgram {
        FrameProgram {
            header: FrameHeader {
                width,
                height,
                frame_index: index,
                rate: Rational { num: 30, den: 1 },
            },
            ops: vec![Op::Clear { rgb }],
        }
    }

    fn sample_frames() -> Result<Vec<Vec<u8>>, IrError> {
        let shared = encode_rbc(&frame_program(2, 8, 8, Rgb([30, 0, 0])))?;
        let mut frames = Vec::new();
        for index in 0..10_u64 {
            let bytes = match index {
                0 => encode_rbc(&frame_program(0, 8, 8, Rgb([10, 0, 0])))?,
                1 => encode_rbc(&frame_program(1, 8, 8, Rgb([20, 0, 0])))?,
                2..=8 => shared.clone(), // 7 byte-identical payloads
                _ => encode_rbc(&frame_program(9, 8, 8, Rgb([40, 0, 0])))?,
            };
            frames.push(bytes);
        }
        Ok(frames)
    }

    fn compressible_frame() -> Result<Vec<u8>, IrError> {
        let w = 128_u32;
        let h = 64_u32;
        let pixels = vec![42_u8; usize::try_from(w * h * 3).unwrap_or(0)];
        let program = FrameProgram {
            header: FrameHeader {
                width: w,
                height: h,
                frame_index: 0,
                rate: Rational { num: 30, den: 1 },
            },
            ops: vec![
                Op::Clear {
                    rgb: Rgb([10, 20, 30]),
                },
                Op::BlitPixels {
                    offset: 0,
                    stride: usize::try_from(w).unwrap_or(0),
                    w,
                    h,
                    pixels,
                },
            ],
        };
        encode_rbc(&program)
    }

    fn incompressible_frame() -> Result<Vec<u8>, IrError> {
        let w = 64_u32;
        let h = 64_u32;
        let mut state = 0x1234_5678_u32;
        let mut pixels = Vec::new();
        for _ in 0..(w * h * 3) {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            pixels.push((state >> 24) as u8);
        }
        let program = FrameProgram {
            header: FrameHeader {
                width: w,
                height: h,
                frame_index: 0,
                rate: Rational { num: 30, den: 1 },
            },
            ops: vec![Op::BlitPixels {
                offset: 0,
                stride: usize::try_from(w).unwrap_or(0),
                w,
                h,
                pixels,
            }],
        };
        encode_rbc(&program)
    }

    fn encode_v1_uncompressed(frames: &[Vec<u8>]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let first = decode_rbc(&frames[0])?;
        let frame_count = u64::try_from(frames.len())?;
        let chunk_count = u32::try_from(frames.len())?;
        let mut out = Vec::new();
        out.extend_from_slice(&RSEQ_MAGIC);
        out.extend_from_slice(&RSEQ_FORMAT_VERSION_V1.to_le_bytes());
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
    fn deduplicates_identical_frames_in_first_seen_order() -> Result<(), Box<dyn std::error::Error>>
    {
        let frames = sample_frames()?;
        let encoded = encode_rseq(&frames, None)?;
        let container = decode_rseq(&encoded)?;
        assert_eq!(container.frame_count, 10);
        assert_eq!(
            container.chunks.len(),
            4,
            "frames 0, 1, 2..=8 (shared), 9 => 4 unique chunks"
        );
        assert_eq!(container.frame_chunks.len(), 10);
        // Shared frames 2..=8 map to the same chunk index.
        let shared = container.frame_chunks[2];
        assert!(
            container.frame_chunks[2..=8]
                .iter()
                .all(|&idx| idx == shared)
        );
        // Chunk pool deterministic first-seen order matches frames 0,1,2,9.
        assert_eq!(container.chunks[0], frames[0]);
        assert_eq!(container.chunks[1], frames[1]);
        assert_eq!(container.chunks[2], frames[2]);
        assert_eq!(container.chunks[3], frames[9]);
        // No duplicate chunk bytes exist in the pool.
        let mut unique = container.chunks.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), container.chunks.len());
        Ok(())
    }

    #[test]
    fn round_trip_recovers_frames_and_audio_bytes() -> Result<(), Box<dyn std::error::Error>> {
        let frames = sample_frames()?;
        let audio = b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00audio-payload";
        let encoded = encode_rseq(&frames, Some(audio))?;
        let container = decode_rseq(&encoded)?;
        assert_eq!(container.width, 8);
        assert_eq!(container.height, 8);
        assert_eq!(container.fps_num, 30);
        assert_eq!(container.fps_den, 1);
        assert_eq!(container.frame_count, 10);
        for (index, frame) in frames.iter().enumerate() {
            assert_eq!(container.frame_rbc(index as u64)?, frame.as_slice());
        }
        assert_eq!(container.audio_wav.as_deref(), Some(audio.as_slice()));
        Ok(())
    }

    #[test]
    fn reencoding_identical_inputs_is_byte_identical() -> Result<(), Box<dyn std::error::Error>> {
        let frames = sample_frames()?;
        let audio = b"RIFF\x00\x00\x00\x00WAVEdata";
        let a = encode_rseq(&frames, Some(audio))?;
        let b = encode_rseq(&frames, Some(audio))?;
        assert_eq!(a, b);
        // Silent (None) and empty audio encode identically.
        let silent_a = encode_rseq(&frames, None)?;
        let silent_b = encode_rseq(&frames, Some(&[]))?;
        assert_eq!(silent_a, silent_b);
        Ok(())
    }

    #[test]
    fn rejects_invalid_and_inconsistent_frames() -> Result<(), Box<dyn std::error::Error>> {
        // Empty sequence.
        assert!(matches!(
            encode_rseq(&[], None),
            Err(IrError::EmptySequence)
        ));

        // Invalid `.rbc` payload names the frame index.
        let mut frames = sample_frames()?;
        frames[3][0] = b'X';
        match encode_rseq(&frames, None) {
            Err(IrError::InvalidSequenceFrameRbc { frame_index, .. }) => {
                assert_eq!(frame_index, 3);
            }
            other => return Err(format!("expected InvalidSequenceFrameRbc, got {other:?}").into()),
        }

        // Mismatched canvas dimensions between frames.
        let mut mismatched = vec![
            encode_rbc(&frame_program(0, 8, 8, Rgb([1, 2, 3])))?,
            encode_rbc(&frame_program(1, 9, 8, Rgb([4, 5, 6])))?,
        ];
        assert!(matches!(
            encode_rseq(&mismatched, None),
            Err(IrError::InconsistentSequenceFrame { frame_index: 1, .. })
        ));
        // Mismatched FPS between frames.
        let mut fps_program = frame_program(1, 8, 8, Rgb([4, 5, 6]));
        fps_program.header.rate = Rational { num: 24, den: 1 };
        mismatched = vec![
            encode_rbc(&frame_program(0, 8, 8, Rgb([1, 2, 3])))?,
            encode_rbc(&fps_program)?,
        ];
        assert!(matches!(
            encode_rseq(&mismatched, None),
            Err(IrError::InconsistentSequenceFrame { frame_index: 1, .. })
        ));
        Ok(())
    }

    #[test]
    fn rejects_bad_magic_version_and_truncated_header() -> Result<(), Box<dyn std::error::Error>> {
        let frames = sample_frames()?;
        let good = encode_rseq(&frames, None)?;

        // Bad magic.
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            decode_rseq(&bad_magic),
            Err(IrError::BadSequenceMagic { .. })
        ));

        // Wrong version (v1 is legacy-compatible, v2 is current; 3 is unsupported).
        let mut bad_version = good.clone();
        bad_version[4..6].copy_from_slice(&3_u16.to_le_bytes());
        assert!(matches!(
            decode_rseq(&bad_version),
            Err(IrError::UnsupportedSequenceVersion { found: 3 })
        ));
        assert_eq!(&good[4..6], &RSEQ_FORMAT_VERSION.to_le_bytes());

        // Truncated header at every length below header end.
        for len in 0..RSEQ_HEADER_LEN {
            assert!(
                matches!(
                    decode_rseq(&good[..len]),
                    Err(IrError::UnexpectedSequenceEof { .. })
                ),
                "len {len} must report truncated header"
            );
        }
        // Truncated body at every byte offset.
        for len in RSEQ_HEADER_LEN..good.len() {
            assert!(decode_rseq(&good[..len]).is_err(), "len {len} must fail");
        }
        Ok(())
    }

    #[test]
    fn rejects_out_of_range_chunk_index_and_trailing_bytes()
    -> Result<(), Box<dyn std::error::Error>> {
        let frames = sample_frames()?;
        let good = encode_rseq(&frames, None)?;
        let container = decode_rseq(&good)?;
        // Compute frame table offset: 34 + sum(16 + stored_len) for v2 chunks.
        let chunk_pool_len_u64: u64 = container
            .chunk_compressed_lens
            .iter()
            .map(|len| 16 + *len)
            .sum();
        let chunk_pool_len = usize::try_from(chunk_pool_len_u64)?;
        let table_offset = RSEQ_HEADER_LEN + chunk_pool_len;
        let audio_offset = table_offset + usize::try_from(container.frame_count)? * 4;

        // Out-of-range chunk index for frame 1.
        let mut bad_index = good.clone();
        let entry = table_offset + 4;
        bad_index[entry..entry + 4].copy_from_slice(&999_u32.to_le_bytes());
        assert!(matches!(
            decode_rseq(&bad_index),
            Err(IrError::ChunkIndexOutOfRange {
                frame_index: 1,
                chunk_index: 999,
                chunk_count: 4
            })
        ));

        // Trailing garbage after audio_len section.
        let mut trailing = good.clone();
        trailing.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        assert_eq!(
            decode_rseq(&trailing),
            Err(IrError::TrailingSequenceBytes {
                offset: audio_offset + 8,
                count: 3,
            })
        );
        Ok(())
    }

    #[test]
    fn frame_rbc_rejects_out_of_range_frame_index() -> Result<(), Box<dyn std::error::Error>> {
        let frames = sample_frames()?;
        let encoded = encode_rseq(&frames, None)?;
        let container = decode_rseq(&encoded)?;
        assert!(matches!(
            container.frame_rbc(10),
            Err(IrError::FrameIndexOutOfRange {
                frame_index: 10,
                frame_count: 10
            })
        ));
        Ok(())
    }

    #[test]
    fn rejects_corrupt_chunk_payload_with_context() -> Result<(), Box<dyn std::error::Error>> {
        let frames = vec![incompressible_frame()?];
        let good = encode_rseq(&frames, None)?;
        let container = decode_rseq(&good)?;
        assert_eq!(container.chunk_compressed_lens, container.chunk_raw_lens);
        // Corrupt inside first raw chunk payload (after 16-byte v2 chunk header).
        let mut corrupt = good.clone();
        corrupt[RSEQ_HEADER_LEN + 16] = b'X';
        assert!(matches!(
            decode_rseq(&corrupt),
            Err(IrError::SequenceChunkCorrupt { chunk_index: 0, .. })
        ));

        // Corrupt compressed chunk payload.
        let compressed_frames = vec![compressible_frame()?];
        let good_compressed = encode_rseq(&compressed_frames, None)?;
        let compressed_container = decode_rseq(&good_compressed)?;
        assert!(
            compressed_container.chunk_compressed_lens[0] < compressed_container.chunk_raw_lens[0]
        );
        let mut corrupt_compressed = good_compressed.clone();
        corrupt_compressed[RSEQ_HEADER_LEN + 16] ^= 0xFF;
        assert!(matches!(
            decode_rseq(&corrupt_compressed),
            Err(IrError::SequenceChunkDecompression { chunk_index: 0, .. })
        ));

        // Corrupt audio payload magic.
        let frames = sample_frames()?;
        let audio = b"RIFF\x00\x00\x00\x00WAVEdata";
        let mut with_audio = encode_rseq(&frames, Some(audio))?;
        let last = with_audio.len() - audio.len();
        with_audio[last] = b'X';
        assert!(matches!(
            decode_rseq(&with_audio),
            Err(IrError::SequenceFormat { .. })
        ));
        Ok(())
    }

    #[test]
    fn compresses_chunks_deterministically_and_reports_pool_stats()
    -> Result<(), Box<dyn std::error::Error>> {
        let frame = compressible_frame()?;
        let frames = vec![frame.clone(), frame.clone()];
        let first = encode_rseq(&frames, None)?;
        let second = encode_rseq(&frames, None)?;
        assert_eq!(first, second, "compressed .rseq must be deterministic");
        let container = decode_rseq(&first)?;
        assert_eq!(container.chunks.len(), 1);
        assert_eq!(container.frame_chunks, vec![0, 0]);
        assert_eq!(container.chunk_raw_lens[0], u64::try_from(frame.len())?);
        assert!(
            container.chunk_compressed_lens[0] < container.chunk_raw_lens[0],
            "repetitive BlitPixels frame should shrink under Zstd"
        );
        assert_eq!(
            container.chunk_pool_raw_bytes(),
            container.chunk_raw_lens[0]
        );
        assert_eq!(
            container.chunk_pool_compressed_bytes(),
            container.chunk_compressed_lens[0]
        );
        assert_eq!(container.frame_rbc(1)?, frame.as_slice());
        Ok(())
    }

    #[test]
    fn stores_incompressible_chunks_raw() -> Result<(), Box<dyn std::error::Error>> {
        let frame = incompressible_frame()?;
        let encoded = encode_rseq(std::slice::from_ref(&frame), None)?;
        let container = decode_rseq(&encoded)?;
        assert_eq!(container.chunk_raw_lens, vec![u64::try_from(frame.len())?]);
        assert_eq!(container.chunk_compressed_lens, container.chunk_raw_lens);
        assert_eq!(
            container.chunk_pool_raw_bytes(),
            container.chunk_pool_compressed_bytes()
        );
        assert_eq!(container.frame_rbc(0)?, frame.as_slice());
        Ok(())
    }

    #[test]
    fn decodes_version_1_uncompressed_containers() -> Result<(), Box<dyn std::error::Error>> {
        let frames = sample_frames()?;
        let v1 = encode_v1_uncompressed(&frames)?;
        let container = decode_rseq(&v1)?;
        assert_eq!(container.width, 8);
        assert_eq!(container.height, 8);
        assert_eq!((container.fps_num, container.fps_den), (30, 1));
        assert_eq!(container.frame_count, 10);
        assert_eq!(container.chunks.len(), 10);
        for (index, frame) in frames.iter().enumerate() {
            assert_eq!(container.frame_rbc(index as u64)?, frame.as_slice());
            assert_eq!(container.chunk_raw_lens[index], u64::try_from(frame.len())?);
            assert_eq!(
                container.chunk_compressed_lens[index],
                container.chunk_raw_lens[index]
            );
        }
        assert_eq!(
            container.chunk_pool_raw_bytes(),
            container.chunk_pool_compressed_bytes()
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_compressed_chunk_metadata() -> Result<(), Box<dyn std::error::Error>> {
        let frames = vec![compressible_frame()?];
        let good = encode_rseq(&frames, None)?;
        let container = decode_rseq(&good)?;
        let raw_len = container.chunk_raw_lens[0];
        let compressed_len = container.chunk_compressed_lens[0];
        assert!(compressed_len < raw_len);

        // compressed_len > raw_len.
        let mut too_big = good.clone();
        too_big[RSEQ_HEADER_LEN + 8..RSEQ_HEADER_LEN + 16]
            .copy_from_slice(&(raw_len + 1).to_le_bytes());
        assert!(matches!(
            decode_rseq(&too_big),
            Err(IrError::SequenceFormat { .. })
        ));

        // compressed_len == 0.
        let mut zero_len = good.clone();
        zero_len[RSEQ_HEADER_LEN + 8..RSEQ_HEADER_LEN + 16].copy_from_slice(&0_u64.to_le_bytes());
        assert!(matches!(
            decode_rseq(&zero_len),
            Err(IrError::SequenceFormat { .. })
        ));

        // raw_len mismatch (compressed payload decodes to a different length).
        let mut wrong_raw = good.clone();
        wrong_raw[RSEQ_HEADER_LEN..RSEQ_HEADER_LEN + 8]
            .copy_from_slice(&(raw_len + 5).to_le_bytes());
        assert!(matches!(
            decode_rseq(&wrong_raw),
            Err(IrError::SequenceChunkDecompression { chunk_index: 0, .. })
        ));
        Ok(())
    }

    #[test]
    fn streaming_writer_matches_encode_rseq_with_dedup_and_audio()
    -> Result<(), Box<dyn std::error::Error>> {
        let frames = sample_frames()?;
        let audio = b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00stream-audio";
        for audio_opt in [None, Some(audio.as_slice())] {
            let expected = encode_rseq(&frames, audio_opt)?;
            let cursor = std::io::Cursor::new(Vec::new());
            let (cursor, stats) = write_rseq_streaming(cursor, &frames, audio_opt)?;
            let streamed = cursor.into_inner();
            assert_eq!(
                streamed, expected,
                "streaming writer must be byte-identical to encode_rseq"
            );
            assert_eq!(stats.frame_count, 10);
            assert_eq!(stats.chunk_count, 4);
            assert_eq!(stats.deduplicated_frames, 6);
            let container = decode_rseq(&streamed)?;
            assert_eq!(container.frame_count, 10);
            assert_eq!(container.chunks.len(), 4);
            assert_eq!(container.audio_wav.as_deref(), audio_opt);
        }
        Ok(())
    }

    #[test]
    fn streaming_writer_matches_encode_rseq_for_unique_and_incompressible_frames()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut unique = Vec::new();
        for index in 0..6_u64 {
            unique.push(encode_rbc(&frame_program(
                index,
                16,
                16,
                Rgb([
                    (index as u8).wrapping_mul(31),
                    (index as u8).wrapping_mul(17),
                    index as u8,
                ]),
            ))?);
        }
        let expected = encode_rseq(&unique, None)?;
        let (cursor, stats) =
            write_rseq_streaming(std::io::Cursor::new(Vec::new()), &unique, None)?;
        assert_eq!(cursor.into_inner(), expected);
        assert_eq!(stats.chunk_count, 6);
        assert_eq!(stats.deduplicated_frames, 0);

        let raw = vec![incompressible_frame()?];
        let expected_raw = encode_rseq(&raw, None)?;
        let (cursor, stats) = write_rseq_streaming(std::io::Cursor::new(Vec::new()), &raw, None)?;
        assert_eq!(cursor.into_inner(), expected_raw);
        assert_eq!(stats.chunk_count, 1);

        let compressed = vec![compressible_frame()?];
        let expected_compressed = encode_rseq(&compressed, None)?;
        let (cursor, stats) =
            write_rseq_streaming(std::io::Cursor::new(Vec::new()), &compressed, None)?;
        assert_eq!(cursor.into_inner(), expected_compressed);
        assert_eq!(stats.chunk_count, 1);
        Ok(())
    }

    #[test]
    fn streaming_writer_propagates_errors_like_encode_rseq()
    -> Result<(), Box<dyn std::error::Error>> {
        // Empty sequence.
        let writer = RseqWriter::new(std::io::Cursor::new(Vec::new()))?;
        assert!(matches!(writer.finish(None), Err(IrError::EmptySequence)));

        // Invalid `.rbc` frame reports its index.
        let mut writer = RseqWriter::new(std::io::Cursor::new(Vec::new()))?;
        let frames = sample_frames()?;
        writer.push_frame(&frames[0])?;
        let mut bad = frames[1].clone();
        bad[0] = b'X';
        match writer.push_frame(&bad) {
            Err(IrError::InvalidSequenceFrameRbc { frame_index, .. }) => {
                assert_eq!(frame_index, 1);
            }
            other => return Err(format!("expected frame error, got {other:?}").into()),
        }

        // Inconsistent canvas.
        let mut writer = RseqWriter::new(std::io::Cursor::new(Vec::new()))?;
        writer.push_frame(&frames[0])?;
        let mismatched = encode_rbc(&frame_program(1, 9, 8, Rgb([1, 2, 3])))?;
        assert!(matches!(
            writer.push_frame(&mismatched),
            Err(IrError::InconsistentSequenceFrame { frame_index: 1, .. })
        ));

        // Invalid audio is rejected on finish.
        let mut writer = RseqWriter::new(std::io::Cursor::new(Vec::new()))?;
        writer.push_frame(&frames[0])?;
        assert!(matches!(
            writer.finish(Some(b"not-wave-audio")),
            Err(IrError::SequenceFormat { .. })
        ));
        Ok(())
    }
}
