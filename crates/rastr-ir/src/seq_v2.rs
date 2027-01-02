//! Canonical `.rseq` v2 multi-frame container for IR v0.2 programs and their
//! shared deduplicated [`ResourcePoolV2`].
//!
//! Layout (all integers little-endian):
//!
//! ```text
//! 0      4   magic = b"RSV2"
//! 4      2   version = 8
//! 6      4   width
//! 10     4   height
//! 14     4   fps numerator
//! 18     4   fps denominator
//! 22     8   frame_count
//! 30     4   gop_size
//! 34     4   gop_count
//! 38     4   texture_count
//! ...        textures: id u32, width u32, height u32, format u8, color_space u8,
//!            raw_len u64, stored_len u64, stored bytes (Zstd if smaller, else raw)
//! ...    4   environment_count
//! ...        environments: id u32, width u32, height u32, 4 lengths u64,
//!            raw_len u64, stored_len u64, stored f32 table bytes (Zstd if smaller)
//! ...    4   lut3d_count / curves / hue_curves / meshes (with tangents) / shaders / paths pools
//! ...        frame table: frame_count x {kind u8, data_offset u64, raw_len u64,
//!            stored_len u64} (25 bytes each)
//! ...        gop table: gop_count x {start_frame u64, frame_count u32,
//!            key_offset u64, key_raw_len u64, key_stored_len u64} (36 bytes each)
//! ...        frame payloads: canonical `.rbc` v2 keyframes and lossless op deltas
//!            relative to their GOP keyframe (Zstd if smaller)
//! ...        audio_len u64, raw WAV bytes
//! ```
//! ```

use crate::path::{PathSubpathV2, PathV2};
use crate::shader::{ShaderStageV2, ShaderV2};
use crate::v2::{
    ColorSpace, CurveLutV2, EnvironmentV2, HueCurveLutV2, InstanceBufferV2, Lut3DV2,
    MeshInstanceV2, MeshV2, PixelFormat, ProgramV2, ResourcePoolV2, TextureV2, decode_op_v2,
    decode_rbc_v2, encode_op_v2, encode_rbc_v2,
};
use crate::{FrameHeader, IrError, Rational};
use zstd_rs::{CompressionConfig, Compressor, Decompressor};

/// Magic prefix of every `.rseq` v2 container.
pub const RSEQ_V2_MAGIC: [u8; 4] = *b"RSV2";
/// Current `.rseq` v2 format version.
pub const RSEQ_V2_VERSION: u16 = 8;
/// Default GOP checkpoint interval in frames for `.rseq` v2 delta encoding.
pub const DEFAULT_RSEQ_V2_GOP_SIZE: u32 = 24;
const FRAME_ENTRY_LEN: usize = 25;
const GOP_ENTRY_LEN: usize = 36;

/// Decoded `.rseq` v2 container.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceContainerV2 {
    /// Canvas width.
    pub width: u32,
    /// Canvas height.
    pub height: u32,
    /// Frame rate numerator.
    pub fps_num: u32,
    /// Frame rate denominator.
    pub fps_den: u32,
    /// Shared content-addressed texture pool.
    pub pool: ResourcePoolV2,
    /// Frame programs in ascending index order.
    pub frames: Vec<ProgramV2>,
    /// Optional embedded WAV audio.
    pub audio_wav: Option<Vec<u8>>,
}

impl SequenceContainerV2 {
    /// Returns the parsed rational frame rate.
    #[must_use]
    pub fn rate(&self) -> Rational {
        Rational {
            num: self.fps_num,
            den: self.fps_den,
        }
    }
}

/// Encodes frame programs plus their shared texture pool into `.rseq` v2.
pub fn encode_rseq_v2(
    programs: &[ProgramV2],
    pool: &ResourcePoolV2,
    audio_wav: Option<&[u8]>,
) -> Result<Vec<u8>, IrError> {
    encode_rseq_v2_with_gop_size(programs, pool, audio_wav, DEFAULT_RSEQ_V2_GOP_SIZE)
}

/// Encodes frame programs with an explicit GOP checkpoint interval (`gop_size`
/// frames per full keyframe; intervening frames use lossless instruction-stream
/// deltas).
pub fn encode_rseq_v2_with_gop_size(
    programs: &[ProgramV2],
    pool: &ResourcePoolV2,
    audio_wav: Option<&[u8]>,
    gop_size: u32,
) -> Result<Vec<u8>, IrError> {
    if programs.is_empty() {
        return Err(IrError::EmptySequence);
    }
    if gop_size == 0 {
        return Err(IrError::SequenceFormat {
            message: "gop_size must be > 0".to_string(),
        });
    }
    pool.validate()?;
    let first = &programs[0];
    let width = first.header.width;
    let height = first.header.height;
    let rate = first.header.rate;
    for (index, program) in programs.iter().enumerate() {
        program.validate_references(pool)?;
        if program.header.width != width
            || program.header.height != height
            || program.header.rate != rate
        {
            return Err(IrError::InconsistentSequenceFrame {
                frame_index: index as u64,
                message: format!(
                    "frame {index} header {}x{} @ {}/{} does not match sequence {width}x{height} @ {}/{}",
                    program.header.width,
                    program.header.height,
                    program.header.rate.num,
                    program.header.rate.den,
                    rate.num,
                    rate.den
                ),
            });
        }
    }
    let frame_count = u64::try_from(programs.len()).map_err(|_| IrError::SequenceSizeOverflow {
        context: "frame_count",
    })?;
    let gop_size_u64 = u64::from(gop_size);
    let gop_count_u64 =
        frame_count
            .checked_add(gop_size_u64 - 1)
            .ok_or(IrError::SequenceSizeOverflow {
                context: "gop_count",
            })?
            / gop_size_u64;
    let gop_count = u32::try_from(gop_count_u64).map_err(|_| IrError::SequenceSizeOverflow {
        context: "gop_count",
    })?;
    let mut out = Vec::new();
    out.extend_from_slice(&RSEQ_V2_MAGIC);
    out.extend_from_slice(&RSEQ_V2_VERSION.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&rate.num.to_le_bytes());
    out.extend_from_slice(&rate.den.to_le_bytes());
    out.extend_from_slice(&frame_count.to_le_bytes());
    out.extend_from_slice(&gop_size.to_le_bytes());
    out.extend_from_slice(&gop_count.to_le_bytes());
    let texture_count =
        u32::try_from(pool.textures.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "texture_count",
        })?;
    out.extend_from_slice(&texture_count.to_le_bytes());
    let texture_inputs: Vec<&[u8]> = pool
        .textures
        .iter()
        .map(|texture| texture.pixels.as_slice())
        .collect();
    let compressed_textures = compress_many_parallel(&texture_inputs)?;
    for (texture, compressed) in pool.textures.iter().zip(compressed_textures.iter()) {
        texture.validate()?;
        out.extend_from_slice(&texture.id.to_le_bytes());
        out.extend_from_slice(&texture.width.to_le_bytes());
        out.extend_from_slice(&texture.height.to_le_bytes());
        out.push(texture.format.to_u8());
        out.push(texture.color_space.to_u8());
        let raw_len =
            u64::try_from(texture.pixels.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "texture raw_len",
            })?;
        out.extend_from_slice(&raw_len.to_le_bytes());
        let stored = if compressed.len() < texture.pixels.len() {
            compressed.as_slice()
        } else {
            texture.pixels.as_slice()
        };
        let stored_len =
            u64::try_from(stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "texture stored_len",
            })?;
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(stored);
    }
    let environment_count =
        u32::try_from(pool.environments.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "environment_count",
        })?;
    out.extend_from_slice(&environment_count.to_le_bytes());
    for environment in &pool.environments {
        environment.validate()?;
        out.extend_from_slice(&environment.id.to_le_bytes());
        out.extend_from_slice(&environment.width.to_le_bytes());
        out.extend_from_slice(&environment.height.to_le_bytes());
        let source_len =
            u64::try_from(environment.source.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "environment source_len",
            })?;
        let irradiance_len = u64::try_from(environment.irradiance.len()).map_err(|_| {
            IrError::SequenceSizeOverflow {
                context: "environment irradiance_len",
            }
        })?;
        let prefilter_len = u64::try_from(environment.prefilter.len()).map_err(|_| {
            IrError::SequenceSizeOverflow {
                context: "environment prefilter_len",
            }
        })?;
        let brdf_len = u64::try_from(environment.brdf_lut.len()).map_err(|_| {
            IrError::SequenceSizeOverflow {
                context: "environment brdf_len",
            }
        })?;
        for value in [source_len, irradiance_len, prefilter_len, brdf_len] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        let mut raw = Vec::new();
        for pixel in &environment.source {
            for value in pixel {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        for pixel in &environment.irradiance {
            for value in pixel {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        for pixel in &environment.prefilter {
            for value in pixel {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        for pair in &environment.brdf_lut {
            for value in pair {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let compressed = compress_bytes(&raw)?;
        let stored: &[u8] = if compressed.len() < raw.len() {
            compressed.as_slice()
        } else {
            raw.as_slice()
        };
        let raw_len = u64::try_from(raw.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "environment raw_len",
        })?;
        let stored_len =
            u64::try_from(stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "environment stored_len",
            })?;
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(stored);
    }
    let lut_count = u32::try_from(pool.luts.len()).map_err(|_| IrError::SequenceSizeOverflow {
        context: "lut3d_count",
    })?;
    out.extend_from_slice(&lut_count.to_le_bytes());
    for lut in &pool.luts {
        lut.validate()?;
        out.extend_from_slice(&lut.id.to_le_bytes());
        out.extend_from_slice(&lut.size.to_le_bytes());
        for value in lut.domain_min.iter().chain(lut.domain_max.iter()) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        let mut raw = Vec::with_capacity(lut.values.len().saturating_mul(24));
        for entry in &lut.values {
            for value in entry {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let compressed = compress_bytes(&raw)?;
        let stored: &[u8] = if compressed.len() < raw.len() {
            compressed.as_slice()
        } else {
            raw.as_slice()
        };
        let raw_len = u64::try_from(raw.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "lut3d raw_len",
        })?;
        let stored_len =
            u64::try_from(stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "lut3d stored_len",
            })?;
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(stored);
    }
    let curve_count =
        u32::try_from(pool.curves.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "curve_lut_count",
        })?;
    out.extend_from_slice(&curve_count.to_le_bytes());
    for curve in &pool.curves {
        curve.validate()?;
        out.extend_from_slice(&curve.id.to_le_bytes());
        out.extend_from_slice(&curve.size.to_le_bytes());
        let mut raw = Vec::with_capacity(curve.values.len().saturating_mul(32));
        for entry in &curve.values {
            for value in entry {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let compressed = compress_bytes(&raw)?;
        let stored: &[u8] = if compressed.len() < raw.len() {
            compressed.as_slice()
        } else {
            raw.as_slice()
        };
        let raw_len = u64::try_from(raw.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "curve raw_len",
        })?;
        let stored_len =
            u64::try_from(stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "curve stored_len",
            })?;
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(stored);
    }
    let mesh_count =
        u32::try_from(pool.meshes.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "mesh_count",
        })?;
    out.extend_from_slice(&mesh_count.to_le_bytes());
    for mesh in &pool.meshes {
        mesh.validate()?;
        out.extend_from_slice(&mesh.id.to_le_bytes());
        let mut raw = Vec::new();
        let vertex_count =
            u32::try_from(mesh.vertices.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "mesh vertex_count",
            })?;
        raw.extend_from_slice(&vertex_count.to_le_bytes());
        for vertex in &mesh.vertices {
            for value in vertex {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let index_count =
            u32::try_from(mesh.indices.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "mesh index_count",
            })?;
        raw.extend_from_slice(&index_count.to_le_bytes());
        for index in &mesh.indices {
            raw.extend_from_slice(&index.to_le_bytes());
        }
        let normal_count =
            u32::try_from(mesh.normals.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "mesh normal_count",
            })?;
        raw.extend_from_slice(&normal_count.to_le_bytes());
        for normal in &mesh.normals {
            for value in normal {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let texcoord_count =
            u32::try_from(mesh.texcoords.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "mesh texcoord_count",
            })?;
        raw.extend_from_slice(&texcoord_count.to_le_bytes());
        for texcoord in &mesh.texcoords {
            for value in texcoord {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let tangent_count =
            u32::try_from(mesh.tangents.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "mesh tangent_count",
            })?;
        raw.extend_from_slice(&tangent_count.to_le_bytes());
        for tangent in &mesh.tangents {
            for value in tangent {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let compressed = compress_bytes(&raw)?;
        let stored: &[u8] = if compressed.len() < raw.len() {
            compressed.as_slice()
        } else {
            raw.as_slice()
        };
        let raw_len = u64::try_from(raw.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "mesh raw_len",
        })?;
        let stored_len =
            u64::try_from(stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "mesh stored_len",
            })?;
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(stored);
    }
    let shader_count =
        u32::try_from(pool.shaders.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "shader_count",
        })?;
    out.extend_from_slice(&shader_count.to_le_bytes());
    for shader in &pool.shaders {
        shader.validate()?;
        out.extend_from_slice(&shader.id.to_le_bytes());
        out.push(shader.stage.to_u8());
        let raw = shader.source.as_bytes();
        let compressed = compress_bytes(raw)?;
        let stored: &[u8] = if compressed.len() < raw.len() {
            compressed.as_slice()
        } else {
            raw
        };
        let raw_len = u64::try_from(raw.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "shader raw_len",
        })?;
        let stored_len =
            u64::try_from(stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "shader stored_len",
            })?;
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(stored);
    }

    let hue_curve_count =
        u32::try_from(pool.hue_curves.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "hue_curve_count",
        })?;
    out.extend_from_slice(&hue_curve_count.to_le_bytes());
    for curve in &pool.hue_curves {
        curve.validate()?;
        out.extend_from_slice(&curve.id.to_le_bytes());
        out.extend_from_slice(&curve.size.to_le_bytes());
        let mut raw = Vec::with_capacity(curve.values.len().saturating_mul(16));
        for entry in &curve.values {
            for value in entry {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let compressed = compress_bytes(&raw)?;
        let stored: &[u8] = if compressed.len() < raw.len() {
            compressed.as_slice()
        } else {
            raw.as_slice()
        };
        let raw_len = u64::try_from(raw.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "hue_curve raw_len",
        })?;
        let stored_len =
            u64::try_from(stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "hue_curve stored_len",
            })?;
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(stored);
    }
    let path_count =
        u32::try_from(pool.paths.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "path_count",
        })?;
    out.extend_from_slice(&path_count.to_le_bytes());
    for path in &pool.paths {
        path.validate().map_err(|error| IrError::SequenceFormat {
            message: format!("path {}: {}", path.id, error.message),
        })?;
        out.extend_from_slice(&path.id.to_le_bytes());
        let subpath_count =
            u32::try_from(path.subpaths.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "path subpath_count",
            })?;
        out.extend_from_slice(&subpath_count.to_le_bytes());
        for subpath in &path.subpaths {
            out.push(u8::from(subpath.closed));
            let point_count =
                u32::try_from(subpath.points.len()).map_err(|_| IrError::SequenceSizeOverflow {
                    context: "path point_count",
                })?;
            out.extend_from_slice(&point_count.to_le_bytes());
            for point in &subpath.points {
                out.extend_from_slice(&point[0].to_le_bytes());
                out.extend_from_slice(&point[1].to_le_bytes());
            }
        }
        out.extend_from_slice(&path.sha256);
    }

    let instance_buffer_count =
        u32::try_from(pool.instances.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "instance_buffer_count",
        })?;
    out.extend_from_slice(&instance_buffer_count.to_le_bytes());
    for buffer in &pool.instances {
        buffer.validate()?;
        out.extend_from_slice(&buffer.id.to_le_bytes());
        let mut raw = Vec::with_capacity(buffer.instances.len().saturating_mul(160));
        let count =
            u32::try_from(buffer.instances.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "instance buffer count",
            })?;
        raw.extend_from_slice(&count.to_le_bytes());
        for instance in &buffer.instances {
            for row in instance.transform {
                for value in row {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
            }
            for value in instance.tint {
                raw.extend_from_slice(&value.to_le_bytes());
            }
        }
        let compressed = compress_bytes(&raw)?;
        let stored: &[u8] = if compressed.len() < raw.len() {
            compressed.as_slice()
        } else {
            raw.as_slice()
        };
        let raw_len = u64::try_from(raw.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "instance buffer raw_len",
        })?;
        let stored_len =
            u64::try_from(stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "instance buffer stored_len",
            })?;
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(stored);
    }

    // Build GOP keyframe + lossless delta payloads.
    let gop_size_usize = gop_size as usize;
    let mut payload_kinds = Vec::with_capacity(programs.len());
    let mut raw_payloads: Vec<Vec<u8>> = Vec::with_capacity(programs.len());
    for (index, program) in programs.iter().enumerate() {
        if index % gop_size_usize == 0 {
            payload_kinds.push(0_u8);
            raw_payloads.push(encode_rbc_v2(program)?);
        } else {
            let gop_start = index - (index % gop_size_usize);
            let base = &programs[gop_start];
            payload_kinds.push(1_u8);
            raw_payloads.push(encode_delta_v2(program, base)?);
        }
    }
    let raw_refs: Vec<&[u8]> = raw_payloads.iter().map(Vec::as_slice).collect();
    let compressed_frames = compress_many_parallel(&raw_refs)?;
    struct EncodedFrame {
        kind: u8,
        raw_len: u64,
        stored: Vec<u8>,
    }
    let mut encoded_frames = Vec::with_capacity(programs.len());
    for (index, ((kind, raw), compressed)) in payload_kinds
        .iter()
        .zip(raw_payloads.iter())
        .zip(compressed_frames.iter())
        .enumerate()
    {
        let _ = index;
        let stored = if compressed.len() < raw.len() {
            compressed.clone()
        } else {
            raw.clone()
        };
        encoded_frames.push(EncodedFrame {
            kind: *kind,
            raw_len: u64::try_from(raw.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "frame raw_len",
            })?,
            stored,
        });
    }
    let frame_table_offset = out.len();
    let frame_table_len =
        encoded_frames
            .len()
            .checked_mul(FRAME_ENTRY_LEN)
            .ok_or(IrError::SequenceSizeOverflow {
                context: "frame table length",
            })?;
    let gop_table_len =
        (gop_count as usize)
            .checked_mul(GOP_ENTRY_LEN)
            .ok_or(IrError::SequenceSizeOverflow {
                context: "gop table length",
            })?;
    let data_start = frame_table_offset
        .checked_add(frame_table_len)
        .and_then(|v| v.checked_add(gop_table_len))
        .ok_or(IrError::SequenceSizeOverflow {
            context: "sequence data offset",
        })?;
    let mut offsets = Vec::with_capacity(encoded_frames.len());
    let mut cursor_offset = data_start;
    for frame in &encoded_frames {
        offsets.push(cursor_offset);
        cursor_offset =
            cursor_offset
                .checked_add(frame.stored.len())
                .ok_or(IrError::SequenceSizeOverflow {
                    context: "sequence frame offset",
                })?;
    }
    let stored_lens: Vec<u64> = encoded_frames
        .iter()
        .map(|frame| {
            u64::try_from(frame.stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "frame stored_len",
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (index, frame) in encoded_frames.iter().enumerate() {
        out.push(frame.kind);
        out.extend_from_slice(
            &u64::try_from(offsets[index])
                .map_err(|_| IrError::SequenceSizeOverflow {
                    context: "frame offset",
                })?
                .to_le_bytes(),
        );
        out.extend_from_slice(&frame.raw_len.to_le_bytes());
        out.extend_from_slice(&stored_lens[index].to_le_bytes());
    }
    for gop_index in 0..gop_count as usize {
        let start = gop_index * gop_size_usize;
        let count = (programs.len() - start).min(gop_size_usize);
        let key = &encoded_frames[start];
        out.extend_from_slice(
            &u64::try_from(start)
                .map_err(|_| IrError::SequenceSizeOverflow {
                    context: "gop start_frame",
                })?
                .to_le_bytes(),
        );
        out.extend_from_slice(
            &u32::try_from(count)
                .map_err(|_| IrError::SequenceSizeOverflow {
                    context: "gop frame_count",
                })?
                .to_le_bytes(),
        );
        out.extend_from_slice(
            &u64::try_from(offsets[start])
                .map_err(|_| IrError::SequenceSizeOverflow {
                    context: "gop key_offset",
                })?
                .to_le_bytes(),
        );
        out.extend_from_slice(&key.raw_len.to_le_bytes());
        out.extend_from_slice(&stored_lens[start].to_le_bytes());
    }
    for frame in &encoded_frames {
        out.extend_from_slice(&frame.stored);
    }
    match audio_wav {
        Some(audio) if !audio.is_empty() => {
            let len = u64::try_from(audio.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "audio_len",
            })?;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(audio);
        }
        _ => out.extend_from_slice(&0_u64.to_le_bytes()),
    }
    Ok(out)
}

fn encode_delta_v2(program: &ProgramV2, base: &ProgramV2) -> Result<Vec<u8>, IrError> {
    let mut out = Vec::new();
    out.extend_from_slice(&program.header.frame_index.to_le_bytes());
    let op_count = u32::try_from(program.ops.len()).map_err(|_| IrError::TooManyOps {
        count: program.ops.len(),
    })?;
    out.extend_from_slice(&op_count.to_le_bytes());
    for (index, op) in program.ops.iter().enumerate() {
        if base.ops.get(index) == Some(op) {
            out.push(0);
            continue;
        }
        out.push(1);
        let op_bytes = encode_op_v2(op)?;
        let len = u32::try_from(op_bytes.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "delta op_len",
        })?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&op_bytes);
    }
    Ok(out)
}

fn decode_delta_v2(
    raw: &[u8],
    base: &ProgramV2,
    width: u32,
    height: u32,
    rate: Rational,
) -> Result<ProgramV2, IrError> {
    let mut cursor = SeqCursor::new(raw);
    let frame_index = cursor.read_u64("delta frame_index")?;
    let op_count = cursor.read_u32("delta op_count")? as usize;
    let mut ops = Vec::with_capacity(op_count);
    for op_index in 0..op_count {
        let tag = cursor.read_u8("delta op tag")?;
        match tag {
            0 => {
                let op = base.ops.get(op_index).cloned().ok_or_else(|| {
                    IrError::SequenceFormat {
                        message: format!(
                            "delta op {op_index} copies missing keyframe op (keyframe has {} ops)",
                            base.ops.len()
                        ),
                    }
                })?;
                ops.push(op);
            }
            1 => {
                let len = cursor.read_u32("delta op_len")? as usize;
                let bytes = cursor.read_bytes(len, "delta op payload")?;
                ops.push(decode_op_v2(bytes)?);
            }
            other => {
                return Err(IrError::SequenceFormat {
                    message: format!("delta op {op_index} has unknown record tag {other}"),
                });
            }
        }
    }
    if cursor.remaining() != 0 {
        return Err(IrError::SequenceFormat {
            message: format!("delta payload has {} trailing byte(s)", cursor.remaining()),
        });
    }
    let program = ProgramV2 {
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

struct PrefixInfo {
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    frame_count: u64,
    gop_size: u32,
    gop_count: u32,
}

fn decode_prefix(bytes: &[u8]) -> Result<(PrefixInfo, ResourcePoolV2, usize), IrError> {
    let mut cursor = SeqCursor::new(bytes);
    let magic = cursor.read_array::<4>("magic")?;
    if magic != RSEQ_V2_MAGIC {
        return Err(IrError::SequenceFormat {
            message: format!("invalid .rseq v2 magic {magic:?}; expected RSV2"),
        });
    }
    let version = cursor.read_u16("version")?;
    if version != RSEQ_V2_VERSION {
        return Err(IrError::SequenceFormat {
            message: format!("unsupported .rseq v2 version {version}"),
        });
    }
    let width = cursor.read_u32("width")?;
    let height = cursor.read_u32("height")?;
    let fps_num = cursor.read_u32("fps_num")?;
    let fps_den = cursor.read_u32("fps_den")?;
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
    let frame_count = cursor.read_u64("frame_count")?;
    let gop_size = cursor.read_u32("gop_size")?;
    let gop_count = cursor.read_u32("gop_count")?;
    if gop_size == 0 {
        return Err(IrError::SequenceFormat {
            message: "gop_size must be > 0".to_string(),
        });
    }
    let expected_gop_count = frame_count
        .checked_add(u64::from(gop_size) - 1)
        .ok_or_else(|| IrError::SequenceFormat {
            message: "gop_count overflow".to_string(),
        })?
        / u64::from(gop_size);
    if u64::from(gop_count) != expected_gop_count {
        return Err(IrError::SequenceFormat {
            message: format!(
                "gop_count {gop_count} does not match expected {expected_gop_count} for {frame_count} frames at gop_size {gop_size}"
            ),
        });
    }
    let texture_count = cursor.read_u32("texture_count")?;
    let mut textures = Vec::with_capacity(texture_count as usize);
    for slot in 0..texture_count {
        let id = cursor.read_u32("texture id")?;
        let tex_w = cursor.read_u32("texture width")?;
        let tex_h = cursor.read_u32("texture height")?;
        let format = PixelFormat::from_u8(cursor.read_u8("texture format")?).ok_or_else(|| {
            IrError::SequenceFormat {
                message: format!("texture slot {slot} has unknown pixel format"),
            }
        })?;
        let color_space =
            ColorSpace::from_u8(cursor.read_u8("texture color_space")?).ok_or_else(|| {
                IrError::SequenceFormat {
                    message: format!("texture slot {slot} has unknown color space"),
                }
            })?;
        let raw_len = cursor.read_u64("texture raw_len")? as usize;
        let stored_len = cursor.read_u64("texture stored_len")? as usize;
        if stored_len == 0 || stored_len > raw_len {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "texture slot {slot}: stored_len {stored_len} outside 1..={raw_len}"
                ),
            });
        }
        let stored = cursor.read_bytes(stored_len, "texture payload")?;
        let pixels = if stored_len == raw_len {
            stored.to_vec()
        } else {
            decompress_bytes(stored, raw_len, slot)?
        };
        textures.push(TextureV2::new(
            id,
            tex_w,
            tex_h,
            format,
            color_space,
            pixels,
        )?);
    }
    let environment_count = cursor.read_u32("environment_count")?;
    let mut environments = Vec::with_capacity(environment_count as usize);
    for slot in 0..environment_count {
        let id = cursor.read_u32("environment id")?;
        let env_w = cursor.read_u32("environment width")?;
        let env_h = cursor.read_u32("environment height")?;
        let source_len = cursor.read_u64("environment source_len")? as usize;
        let irradiance_len = cursor.read_u64("environment irradiance_len")? as usize;
        let prefilter_len = cursor.read_u64("environment prefilter_len")? as usize;
        let brdf_len = cursor.read_u64("environment brdf_len")? as usize;
        let raw_len = cursor.read_u64("environment raw_len")? as usize;
        let stored_len = cursor.read_u64("environment stored_len")? as usize;
        if stored_len == 0 || stored_len > raw_len {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "environment slot {slot}: stored_len {stored_len} outside 1..={raw_len}"
                ),
            });
        }
        let expected_source = usize::try_from(env_w)
            .ok()
            .and_then(|w| usize::try_from(env_h).ok().and_then(|h| w.checked_mul(h)))
            .ok_or_else(|| IrError::SequenceFormat {
                message: format!("environment slot {slot}: dimension overflow"),
            })?;
        let expected_irradiance = crate::v2::ENV_CUBE_FACES
            * (crate::v2::ENV_IRRADIANCE_SIZE as usize)
            * (crate::v2::ENV_IRRADIANCE_SIZE as usize);
        let expected_prefilter = crate::v2::ENV_PREFILTER_LEVELS as usize
            * crate::v2::ENV_CUBE_FACES
            * (crate::v2::ENV_PREFILTER_SIZE as usize)
            * (crate::v2::ENV_PREFILTER_SIZE as usize);
        let expected_brdf =
            (crate::v2::ENV_BRDF_SIZE as usize) * (crate::v2::ENV_BRDF_SIZE as usize);
        if source_len != expected_source
            || irradiance_len != expected_irradiance
            || prefilter_len != expected_prefilter
            || brdf_len != expected_brdf
        {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "environment slot {slot}: table lengths ({source_len}, {irradiance_len}, {prefilter_len}, {brdf_len}) do not match expected ({expected_source}, {expected_irradiance}, {expected_prefilter}, {expected_brdf})"
                ),
            });
        }
        let expected_raw = source_len
            .checked_mul(12)
            .and_then(|v| v.checked_add(irradiance_len.checked_mul(16)?))
            .and_then(|v| v.checked_add(prefilter_len.checked_mul(16)?))
            .and_then(|v| v.checked_add(brdf_len.checked_mul(8)?))
            .ok_or_else(|| IrError::SequenceFormat {
                message: format!("environment slot {slot}: raw byte length overflow"),
            })?;
        if raw_len != expected_raw {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "environment slot {slot}: raw_len {raw_len} does not match expected {expected_raw}"
                ),
            });
        }
        let stored = cursor.read_bytes(stored_len, "environment payload")?;
        let raw = if stored_len == raw_len {
            stored.to_vec()
        } else {
            decompress_bytes(stored, raw_len, slot)?
        };
        let mut pos = 0_usize;
        let mut read_f32 = || -> Result<f32, IrError> {
            if pos + 4 > raw.len() {
                return Err(IrError::SequenceFormat {
                    message: format!("environment slot {slot}: truncated f32 table"),
                });
            }
            let value = f32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]);
            pos += 4;
            Ok(value)
        };
        let mut source = Vec::with_capacity(source_len);
        for _ in 0..source_len {
            source.push([read_f32()?, read_f32()?, read_f32()?]);
        }
        let mut irradiance = Vec::with_capacity(irradiance_len);
        for _ in 0..irradiance_len {
            irradiance.push([read_f32()?, read_f32()?, read_f32()?, read_f32()?]);
        }
        let mut prefilter = Vec::with_capacity(prefilter_len);
        for _ in 0..prefilter_len {
            prefilter.push([read_f32()?, read_f32()?, read_f32()?, read_f32()?]);
        }
        let mut brdf_lut = Vec::with_capacity(brdf_len);
        for _ in 0..brdf_len {
            brdf_lut.push([read_f32()?, read_f32()?]);
        }
        if pos != raw.len() {
            return Err(IrError::SequenceFormat {
                message: format!("environment slot {slot}: trailing raw bytes"),
            });
        }
        environments.push(EnvironmentV2::from_parts(
            id, env_w, env_h, source, irradiance, prefilter, brdf_lut,
        )?);
    }
    let lut_count = cursor.read_u32("lut3d_count")?;
    let mut luts = Vec::with_capacity(lut_count as usize);
    for slot in 0..lut_count {
        let id = cursor.read_u32("lut3d id")?;
        let size = cursor.read_u32("lut3d size")?;
        let mut domain_min = [0.0_f64; 3];
        let mut domain_max = [0.0_f64; 3];
        for value in domain_min.iter_mut().chain(domain_max.iter_mut()) {
            *value = f64::from_le_bytes(cursor.read_array::<8>("lut3d domain")?);
        }
        let raw_len = cursor.read_u64("lut3d raw_len")? as usize;
        let stored_len = cursor.read_u64("lut3d stored_len")? as usize;
        if stored_len == 0 || stored_len > raw_len {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "lut3d slot {slot}: stored_len {stored_len} outside 1..={raw_len}"
                ),
            });
        }
        let stored = cursor.read_bytes(stored_len, "lut3d payload")?;
        let raw = if stored_len == raw_len {
            stored.to_vec()
        } else {
            decompress_bytes(stored, raw_len, slot)?
        };
        if raw.len() % 24 != 0 {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "lut3d slot {slot}: raw byte length {} is not a multiple of 24",
                    raw.len()
                ),
            });
        }
        let mut values = Vec::with_capacity(raw.len() / 24);
        for chunk in raw.chunks_exact(24) {
            let mut entry = [0.0_f64; 3];
            for (channel, slot_bytes) in chunk.chunks_exact(8).enumerate() {
                let mut bytes = [0_u8; 8];
                bytes.copy_from_slice(slot_bytes);
                entry[channel] = f64::from_le_bytes(bytes);
            }
            values.push(entry);
        }
        luts.push(Lut3DV2::new(id, size, domain_min, domain_max, values)?);
    }
    let curve_count = cursor.read_u32("curve_lut_count")?;
    let mut curves = Vec::with_capacity(curve_count as usize);
    for slot in 0..curve_count {
        let id = cursor.read_u32("curve id")?;
        let size = cursor.read_u32("curve size")?;
        let raw_len = cursor.read_u64("curve raw_len")? as usize;
        let stored_len = cursor.read_u64("curve stored_len")? as usize;
        if stored_len == 0 || stored_len > raw_len {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "curve slot {slot}: stored_len {stored_len} outside 1..={raw_len}"
                ),
            });
        }
        let stored = cursor.read_bytes(stored_len, "curve payload")?;
        let raw = if stored_len == raw_len {
            stored.to_vec()
        } else {
            decompress_bytes(stored, raw_len, slot)?
        };
        if raw.len() % 32 != 0 {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "curve slot {slot}: raw byte length {} is not a multiple of 32",
                    raw.len()
                ),
            });
        }
        let mut values = Vec::with_capacity(raw.len() / 32);
        for chunk in raw.chunks_exact(32) {
            let mut entry = [0.0_f64; 4];
            for (channel, slot_bytes) in chunk.chunks_exact(8).enumerate() {
                let mut bytes = [0_u8; 8];
                bytes.copy_from_slice(slot_bytes);
                entry[channel] = f64::from_le_bytes(bytes);
            }
            values.push(entry);
        }
        curves.push(CurveLutV2::new(id, size, values)?);
    }
    let mesh_count = cursor.read_u32("mesh_count")?;
    let mut meshes = Vec::with_capacity(mesh_count as usize);
    for slot in 0..mesh_count {
        let id = cursor.read_u32("mesh id")?;
        let raw_len = cursor.read_u64("mesh raw_len")? as usize;
        let stored_len = cursor.read_u64("mesh stored_len")? as usize;
        if stored_len == 0 || stored_len > raw_len {
            return Err(IrError::SequenceFormat {
                message: format!("mesh slot {slot}: stored_len {stored_len} outside 1..={raw_len}"),
            });
        }
        let stored = cursor.read_bytes(stored_len, "mesh payload")?;
        let raw = if stored_len == raw_len {
            stored.to_vec()
        } else {
            decompress_bytes(stored, raw_len, slot)?
        };
        let mesh = decode_mesh_bytes(id, &raw)?;
        meshes.push(mesh);
    }
    let shader_count = cursor.read_u32("shader_count")?;
    let mut shaders = Vec::with_capacity(shader_count as usize);
    for slot in 0..shader_count {
        let id = cursor.read_u32("shader id")?;
        let stage = ShaderStageV2::from_u8(cursor.read_u8("shader stage")?).ok_or_else(|| {
            IrError::SequenceFormat {
                message: format!("shader slot {slot} has unknown stage byte"),
            }
        })?;
        let raw_len = cursor.read_u64("shader raw_len")? as usize;
        let stored_len = cursor.read_u64("shader stored_len")? as usize;
        if stored_len == 0 || stored_len > raw_len {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "shader slot {slot}: stored_len {stored_len} outside 1..={raw_len}"
                ),
            });
        }
        let stored = cursor.read_bytes(stored_len, "shader payload")?;
        let raw = if stored_len == raw_len {
            stored.to_vec()
        } else {
            decompress_bytes(stored, raw_len, slot)?
        };
        let source = String::from_utf8(raw).map_err(|_| IrError::SequenceFormat {
            message: format!("shader slot {slot} source is not valid UTF-8"),
        })?;
        shaders.push(ShaderV2::new(id, stage, source)?);
    }
    let hue_curve_count = cursor.read_u32("hue_curve_count")?;
    let mut hue_curves = Vec::with_capacity(hue_curve_count as usize);
    for slot in 0..hue_curve_count {
        let id = cursor.read_u32("hue_curve id")?;
        let size = cursor.read_u32("hue_curve size")?;
        let raw_len = cursor.read_u64("hue_curve raw_len")? as usize;
        let stored_len = cursor.read_u64("hue_curve stored_len")? as usize;
        if stored_len == 0 || stored_len > raw_len {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "hue_curve slot {slot}: stored_len {stored_len} outside 1..={raw_len}"
                ),
            });
        }
        let stored = cursor.read_bytes(stored_len, "hue_curve payload")?;
        let raw = if stored_len == raw_len {
            stored.to_vec()
        } else {
            decompress_bytes(stored, raw_len, slot)?
        };
        if raw.len() % 16 != 0 {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "hue_curve slot {slot}: raw byte length {} is not a multiple of 16",
                    raw.len()
                ),
            });
        }
        let mut values = Vec::with_capacity(raw.len() / 16);
        for chunk in raw.chunks_exact(16) {
            let mut entry = [0.0_f64; 2];
            for (channel, slot_bytes) in chunk.chunks_exact(8).enumerate() {
                let mut bytes = [0_u8; 8];
                bytes.copy_from_slice(slot_bytes);
                entry[channel] = f64::from_le_bytes(bytes);
            }
            values.push(entry);
        }
        hue_curves.push(HueCurveLutV2::new(id, size, values)?);
    }
    let path_count = cursor.read_u32("path_count")?;
    let mut paths = Vec::with_capacity(path_count as usize);
    for slot in 0..path_count {
        let id = cursor.read_u32("path id")?;
        let subpath_count = cursor.read_u32("path subpath_count")?;
        if subpath_count as usize > 1_000_000 {
            return Err(IrError::SequenceFormat {
                message: format!("path slot {slot}: subpath_count {subpath_count} exceeds limit"),
            });
        }
        let mut subpaths = Vec::with_capacity(subpath_count as usize);
        for subpath_index in 0..subpath_count {
            let closed = match cursor.read_u8("path closed")? {
                0 => false,
                1 => true,
                other => {
                    return Err(IrError::SequenceFormat {
                        message: format!(
                            "path slot {slot} subpath {subpath_index}: closed byte {other} must be 0 or 1"
                        ),
                    });
                }
            };
            let point_count = cursor.read_u32("path point_count")?;
            if point_count as usize > 10_000_000 {
                return Err(IrError::SequenceFormat {
                    message: format!(
                        "path slot {slot} subpath {subpath_index}: point_count {point_count} exceeds limit"
                    ),
                });
            }
            let mut points = Vec::with_capacity(point_count as usize);
            for _ in 0..point_count {
                let x = f64::from_le_bytes(cursor.read_array::<8>("path point x")?);
                let y = f64::from_le_bytes(cursor.read_array::<8>("path point y")?);
                points.push([x, y]);
            }
            subpaths.push(PathSubpathV2 { points, closed });
        }
        let sha256 = cursor.read_array::<32>("path sha256")?;
        let path = PathV2 {
            id,
            subpaths,
            sha256,
        };
        path.validate().map_err(|error| IrError::SequenceFormat {
            message: format!("path slot {slot}: {}", error.message),
        })?;
        paths.push(path);
    }
    let instance_buffer_count = cursor.read_u32("instance_buffer_count")?;
    let mut instances = Vec::with_capacity(instance_buffer_count as usize);
    for slot in 0..instance_buffer_count {
        let id = cursor.read_u32("instance buffer id")?;
        let raw_len = cursor.read_u64("instance buffer raw_len")? as usize;
        let stored_len = cursor.read_u64("instance buffer stored_len")? as usize;
        if stored_len == 0 || stored_len > raw_len {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "instance buffer slot {slot}: stored_len {stored_len} outside 1..={raw_len}"
                ),
            });
        }
        let stored = cursor.read_bytes(stored_len, "instance buffer payload")?;
        let raw = if stored_len == raw_len {
            stored.to_vec()
        } else {
            decompress_bytes(stored, raw_len, slot)?
        };
        if raw.len() < 4 {
            return Err(IrError::SequenceFormat {
                message: format!("instance buffer slot {slot}: truncated record count"),
            });
        }
        let count = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if count > crate::v2::MAX_MESH_INSTANCES_V2 {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "instance buffer slot {slot}: count {count} exceeds maximum {}",
                    crate::v2::MAX_MESH_INSTANCES_V2
                ),
            });
        }
        let expected_len = 4 + count
            .checked_mul(160)
            .ok_or_else(|| IrError::SequenceFormat {
                message: format!("instance buffer slot {slot}: byte length overflow"),
            })?;
        if raw.len() != expected_len {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "instance buffer slot {slot}: raw byte length {} does not match expected {expected_len}",
                    raw.len()
                ),
            });
        }
        let mut pos = 4_usize;
        let mut records = Vec::with_capacity(count);
        for _ in 0..count {
            let mut transform = [[0.0_f64; 4]; 4];
            for row in &mut transform {
                for value in row.iter_mut() {
                    let mut bytes = [0_u8; 8];
                    bytes.copy_from_slice(&raw[pos..pos + 8]);
                    *value = f64::from_le_bytes(bytes);
                    pos += 8;
                }
            }
            let mut tint = [0.0_f64; 4];
            for value in &mut tint {
                let mut bytes = [0_u8; 8];
                bytes.copy_from_slice(&raw[pos..pos + 8]);
                *value = f64::from_le_bytes(bytes);
                pos += 8;
            }
            records.push(MeshInstanceV2 { transform, tint });
        }
        instances.push(InstanceBufferV2::new(id, records)?);
    }
    let pool = ResourcePoolV2 {
        textures,
        environments,
        meshes,
        luts,
        curves,
        shaders,
        paths,
        hue_curves,
        instances,
        ..ResourcePoolV2::default()
    };
    pool.validate()?;
    Ok((
        PrefixInfo {
            width,
            height,
            fps_num,
            fps_den,
            frame_count,
            gop_size,
            gop_count,
        },
        pool,
        cursor.position(),
    ))
}

#[derive(Clone, Copy)]
struct FrameEntry {
    kind: u8,
    offset: usize,
    raw_len: usize,
    stored_len: usize,
}

fn read_frame_entry(cursor: &mut SeqCursor<'_>, bytes_len: usize) -> Result<FrameEntry, IrError> {
    let kind = cursor.read_u8("frame kind")?;
    if kind > 1 {
        return Err(IrError::SequenceFormat {
            message: format!("unknown frame payload kind {kind}; expected 0 (key) or 1 (delta)"),
        });
    }
    let offset = cursor.read_u64("frame data_offset")? as usize;
    let raw_len = cursor.read_u64("frame raw_len")? as usize;
    let stored_len = cursor.read_u64("frame stored_len")? as usize;
    if stored_len == 0 || stored_len > raw_len {
        return Err(IrError::SequenceFormat {
            message: format!("frame stored_len {stored_len} outside 1..={raw_len}"),
        });
    }
    if offset
        .checked_add(stored_len)
        .is_none_or(|end| end > bytes_len)
    {
        return Err(IrError::SequenceFormat {
            message: format!(
                "frame payload range {offset}..{} exceeds input length {bytes_len}",
                offset.saturating_add(stored_len)
            ),
        });
    }
    Ok(FrameEntry {
        kind,
        offset,
        raw_len,
        stored_len,
    })
}

#[derive(Clone, Copy)]
struct GopEntry {
    start_frame: u64,
    frame_count: u32,
    key_offset: usize,
    key_raw_len: usize,
    key_stored_len: usize,
}

fn read_gop_entry(cursor: &mut SeqCursor<'_>, bytes_len: usize) -> Result<GopEntry, IrError> {
    let start_frame = cursor.read_u64("gop start_frame")?;
    let frame_count = cursor.read_u32("gop frame_count")?;
    let key_offset = cursor.read_u64("gop key_offset")? as usize;
    let key_raw_len = cursor.read_u64("gop key_raw_len")? as usize;
    let key_stored_len = cursor.read_u64("gop key_stored_len")? as usize;
    if key_stored_len == 0 || key_stored_len > key_raw_len {
        return Err(IrError::SequenceFormat {
            message: format!("gop key stored_len {key_stored_len} outside 1..={key_raw_len}"),
        });
    }
    if key_offset
        .checked_add(key_stored_len)
        .is_none_or(|end| end > bytes_len)
    {
        return Err(IrError::SequenceFormat {
            message: format!(
                "gop key payload range {key_offset}..{} exceeds input length {bytes_len}",
                key_offset.saturating_add(key_stored_len)
            ),
        });
    }
    Ok(GopEntry {
        start_frame,
        frame_count,
        key_offset,
        key_raw_len,
        key_stored_len,
    })
}

fn decode_stored_payload(
    bytes: &[u8],
    offset: usize,
    raw_len: usize,
    stored_len: usize,
    index: u32,
) -> Result<Vec<u8>, IrError> {
    let end = offset
        .checked_add(stored_len)
        .ok_or_else(|| IrError::SequenceFormat {
            message: "frame payload offset overflow".to_string(),
        })?;
    if end > bytes.len() {
        return Err(IrError::SequenceFormat {
            message: format!("frame payload range {offset}..{end} exceeds input"),
        });
    }
    let stored = &bytes[offset..end];
    if stored_len == raw_len {
        Ok(stored.to_vec())
    } else {
        decompress_bytes(stored, raw_len, index)
    }
}

/// Decodes `.rseq` v2 bytes into a [`SequenceContainerV2`].
pub fn decode_rseq_v2(bytes: &[u8]) -> Result<SequenceContainerV2, IrError> {
    let (info, pool, table_start) = decode_prefix(bytes)?;
    let frame_count = usize::try_from(info.frame_count).map_err(|_| IrError::SequenceFormat {
        message: "frame_count does not fit usize".to_string(),
    })?;
    let gop_count = info.gop_count as usize;
    let frame_table_len =
        frame_count
            .checked_mul(FRAME_ENTRY_LEN)
            .ok_or_else(|| IrError::SequenceFormat {
                message: "frame table length overflow".to_string(),
            })?;
    let gop_table_len =
        gop_count
            .checked_mul(GOP_ENTRY_LEN)
            .ok_or_else(|| IrError::SequenceFormat {
                message: "gop table length overflow".to_string(),
            })?;
    let data_start = table_start
        .checked_add(frame_table_len)
        .and_then(|v| v.checked_add(gop_table_len))
        .ok_or_else(|| IrError::SequenceFormat {
            message: "table offset overflow".to_string(),
        })?;
    if data_start > bytes.len() {
        return Err(IrError::SequenceFormat {
            message: "frame/GOP tables extend past end of input".to_string(),
        });
    }
    let mut cursor = SeqCursor::at(bytes, table_start);
    let mut entries = Vec::with_capacity(frame_count);
    for index in 0..frame_count {
        let entry = read_frame_entry(&mut cursor, bytes.len()).map_err(|error| match error {
            IrError::SequenceFormat { message } => IrError::SequenceFormat {
                message: format!("frame {index}: {message}"),
            },
            other => other,
        })?;
        entries.push(entry);
    }
    let mut gops = Vec::with_capacity(gop_count);
    for gop_index in 0..gop_count {
        let gop = read_gop_entry(&mut cursor, bytes.len()).map_err(|error| match error {
            IrError::SequenceFormat { message } => IrError::SequenceFormat {
                message: format!("gop {gop_index}: {message}"),
            },
            other => other,
        })?;
        gops.push(gop);
    }
    if cursor.position() != data_start {
        return Err(IrError::SequenceFormat {
            message: format!(
                "tables ended at {} but expected data start {data_start}",
                cursor.position()
            ),
        });
    }
    let mut expected_offset = data_start;
    for (index, entry) in entries.iter().enumerate() {
        if entry.offset != expected_offset {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "frame {index}: data offset {} does not match contiguous expected {expected_offset}",
                    entry.offset
                ),
            });
        }
        expected_offset = expected_offset
            .checked_add(entry.stored_len)
            .ok_or_else(|| IrError::SequenceFormat {
                message: "frame data offset overflow".to_string(),
            })?;
    }
    if expected_offset > bytes.len() {
        return Err(IrError::SequenceFormat {
            message: "frame payloads extend past end of input".to_string(),
        });
    }
    for (gop_index, gop) in gops.iter().enumerate() {
        let expected_start = (gop_index as u64) * u64::from(info.gop_size);
        let remaining = info.frame_count.saturating_sub(expected_start);
        let expected_count = remaining.min(u64::from(info.gop_size)) as u32;
        if gop.start_frame != expected_start || gop.frame_count != expected_count {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "gop {gop_index}: start/count {}/{} does not match expected {expected_start}/{expected_count}",
                    gop.start_frame, gop.frame_count
                ),
            });
        }
        let key_entry =
            entries
                .get(expected_start as usize)
                .ok_or_else(|| IrError::SequenceFormat {
                    message: format!("gop {gop_index}: key frame index out of range"),
                })?;
        if gop.key_offset != key_entry.offset
            || gop.key_raw_len != key_entry.raw_len
            || gop.key_stored_len != key_entry.stored_len
            || key_entry.kind != 0
        {
            return Err(IrError::SequenceFormat {
                message: format!("gop {gop_index}: keyframe table entry mismatch"),
            });
        }
    }
    let rate = Rational {
        num: info.fps_num,
        den: info.fps_den,
    };
    let mut frames = Vec::with_capacity(frame_count);
    let mut current_key: Option<ProgramV2> = None;
    for (index, entry) in entries.iter().enumerate() {
        let raw = decode_stored_payload(
            bytes,
            entry.offset,
            entry.raw_len,
            entry.stored_len,
            index as u32,
        )?;
        let program = match entry.kind {
            0 => {
                let program = decode_rbc_v2(&raw)?;
                current_key = Some(program.clone());
                program
            }
            1 => {
                let base = current_key
                    .as_ref()
                    .ok_or_else(|| IrError::SequenceFormat {
                        message: format!("frame {index}: delta frame without preceding keyframe"),
                    })?;
                decode_delta_v2(&raw, base, info.width, info.height, rate)?
            }
            _ => unreachable!(),
        };
        program.validate_references(&pool)?;
        frames.push(program);
    }
    let mut audio_cursor = SeqCursor::at(bytes, expected_offset);
    let audio_len = audio_cursor.read_u64("audio_len")? as usize;
    let audio_wav = if audio_len == 0 {
        None
    } else {
        Some(
            audio_cursor
                .read_bytes(audio_len, "audio payload")?
                .to_vec(),
        )
    };
    if audio_cursor.remaining() != 0 {
        return Err(IrError::TrailingBytes {
            offset: audio_cursor.position(),
            count: audio_cursor.remaining(),
        });
    }
    Ok(SequenceContainerV2 {
        width: info.width,
        height: info.height,
        fps_num: info.fps_num,
        fps_den: info.fps_den,
        pool,
        frames,
        audio_wav,
    })
}

/// Decodes one frame from `.rseq` v2 bytes in O(1) table lookups plus decoding
/// only its GOP keyframe (and delta when the frame is not a keyframe).
pub fn decode_rseq_v2_frame(bytes: &[u8], frame_index: u64) -> Result<ProgramV2, IrError> {
    let (info, pool, table_start) = decode_prefix(bytes)?;
    if frame_index >= info.frame_count {
        return Err(IrError::SequenceFormat {
            message: format!(
                "frame index {frame_index} out of range for sequence with {} frames",
                info.frame_count
            ),
        });
    }
    let frame_count = usize::try_from(info.frame_count).map_err(|_| IrError::SequenceFormat {
        message: "frame_count does not fit usize".to_string(),
    })?;
    let gop_count = info.gop_count as usize;
    let frame_table_len =
        frame_count
            .checked_mul(FRAME_ENTRY_LEN)
            .ok_or_else(|| IrError::SequenceFormat {
                message: "frame table length overflow".to_string(),
            })?;
    let gop_table_offset =
        table_start
            .checked_add(frame_table_len)
            .ok_or_else(|| IrError::SequenceFormat {
                message: "gop table offset overflow".to_string(),
            })?;
    let gop_table_len =
        gop_count
            .checked_mul(GOP_ENTRY_LEN)
            .ok_or_else(|| IrError::SequenceFormat {
                message: "gop table length overflow".to_string(),
            })?;
    let data_start =
        gop_table_offset
            .checked_add(gop_table_len)
            .ok_or_else(|| IrError::SequenceFormat {
                message: "data offset overflow".to_string(),
            })?;
    if data_start > bytes.len() {
        return Err(IrError::SequenceFormat {
            message: "tables extend past end of input".to_string(),
        });
    }
    let frame_entry_offset = table_start
        .checked_add((frame_index as usize) * FRAME_ENTRY_LEN)
        .ok_or_else(|| IrError::SequenceFormat {
            message: "frame entry offset overflow".to_string(),
        })?;
    let mut frame_cursor = SeqCursor::at(bytes, frame_entry_offset);
    let entry = read_frame_entry(&mut frame_cursor, bytes.len())?;
    if entry.offset < data_start {
        return Err(IrError::SequenceFormat {
            message: format!(
                "frame {frame_index}: data offset {} is inside tables (data starts at {data_start})",
                entry.offset
            ),
        });
    }
    let gop_index = (frame_index / u64::from(info.gop_size)) as usize;
    if gop_index >= gop_count {
        return Err(IrError::SequenceFormat {
            message: format!("gop index {gop_index} out of range for frame {frame_index}"),
        });
    }
    let gop_entry_offset = gop_table_offset
        .checked_add(gop_index * GOP_ENTRY_LEN)
        .ok_or_else(|| IrError::SequenceFormat {
            message: "gop entry offset overflow".to_string(),
        })?;
    let mut gop_cursor = SeqCursor::at(bytes, gop_entry_offset);
    let gop = read_gop_entry(&mut gop_cursor, bytes.len())?;
    if gop.start_frame != (gop_index as u64) * u64::from(info.gop_size)
        || frame_index >= gop.start_frame + u64::from(gop.frame_count)
    {
        return Err(IrError::SequenceFormat {
            message: format!(
                "gop {gop_index}: frame {frame_index} is outside declared gop range {}..{}",
                gop.start_frame,
                gop.start_frame + u64::from(gop.frame_count)
            ),
        });
    }
    let rate = Rational {
        num: info.fps_num,
        den: info.fps_den,
    };
    let key_raw = decode_stored_payload(
        bytes,
        gop.key_offset,
        gop.key_raw_len,
        gop.key_stored_len,
        gop_index as u32,
    )?;
    let key_program = decode_rbc_v2(&key_raw)?;
    key_program.validate_references(&pool)?;
    if frame_index == gop.start_frame {
        return Ok(key_program);
    }
    if entry.kind != 1 {
        return Err(IrError::SequenceFormat {
            message: format!("frame {frame_index}: non-keyframe frame must be delta encoded"),
        });
    }
    let raw = decode_stored_payload(
        bytes,
        entry.offset,
        entry.raw_len,
        entry.stored_len,
        frame_index as u32,
    )?;
    let program = decode_delta_v2(&raw, &key_program, info.width, info.height, rate)?;
    program.validate_references(&pool)?;
    Ok(program)
}

fn compress_many_parallel(inputs: &[&[u8]]) -> Result<Vec<Vec<u8>>, IrError> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let count = inputs.len();
    let threads = std::thread::available_parallelism()
        .map_or(1, |value| value.get())
        .min(count)
        .max(1);
    let (sender, receiver) = std::sync::mpsc::channel::<(usize, Result<Vec<u8>, IrError>)>();
    std::thread::scope(|scope| {
        for worker in 0..threads {
            let sender = sender.clone();
            scope.spawn(move || {
                let mut index = worker;
                while index < count {
                    let result = compress_bytes(inputs[index]);
                    if sender.send((index, result)).is_err() {
                        break;
                    }
                    index += threads;
                }
            });
        }
        drop(sender);
    });
    let mut slots: Vec<Option<Result<Vec<u8>, IrError>>> = (0..count).map(|_| None).collect();
    for _ in 0..count {
        let (index, result) = receiver.recv().map_err(|_| IrError::SequenceCompression {
            message: "compression worker channel closed early".to_string(),
        })?;
        if let Some(slot) = slots.get_mut(index) {
            *slot = Some(result);
        }
    }
    let mut out = Vec::with_capacity(count);
    for slot in slots {
        match slot {
            Some(Ok(bytes)) => out.push(bytes),
            Some(Err(error)) => return Err(error),
            None => {
                return Err(IrError::SequenceCompression {
                    message: "compression worker produced no result".to_string(),
                });
            }
        }
    }
    Ok(out)
}

fn compress_bytes(raw: &[u8]) -> Result<Vec<u8>, IrError> {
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

fn decompress_bytes(stored: &[u8], expected: usize, index: u32) -> Result<Vec<u8>, IrError> {
    let mut decompressor = Decompressor::new();
    let mut out = Vec::new();
    let consumed = decompressor
        .decompress_frame(stored, None, expected, &mut out)
        .map_err(|error| IrError::SequenceChunkDecompression {
            chunk_index: index,
            message: error.to_string(),
        })?;
    if consumed != stored.len() || out.len() != expected {
        return Err(IrError::SequenceChunkDecompression {
            chunk_index: index,
            message: format!(
                "decoded {} bytes (expected {expected}) consuming {consumed} of {} stored bytes",
                out.len(),
                stored.len()
            ),
        });
    }
    Ok(out)
}

fn decode_mesh_bytes(id: u32, raw: &[u8]) -> Result<MeshV2, IrError> {
    let mut pos = 0_usize;
    let read_u32 = |pos: &mut usize, context: &'static str| -> Result<u32, IrError> {
        let end = pos.checked_add(4).ok_or(IrError::SequenceFormat {
            message: format!("{context}: length overflow"),
        })?;
        if end > raw.len() {
            return Err(IrError::SequenceFormat {
                message: format!("{context}: unexpected end of mesh payload"),
            });
        }
        let value = u32::from_le_bytes([raw[*pos], raw[*pos + 1], raw[*pos + 2], raw[*pos + 3]]);
        *pos = end;
        Ok(value)
    };
    let read_f64 = |pos: &mut usize, context: &'static str| -> Result<f64, IrError> {
        let end = pos.checked_add(8).ok_or(IrError::SequenceFormat {
            message: format!("{context}: length overflow"),
        })?;
        if end > raw.len() {
            return Err(IrError::SequenceFormat {
                message: format!("{context}: unexpected end of mesh payload"),
            });
        }
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(&raw[*pos..end]);
        *pos = end;
        Ok(f64::from_le_bytes(bytes))
    };
    let vertex_count = read_u32(&mut pos, "mesh vertex_count")? as usize;
    let mut vertices = Vec::with_capacity(vertex_count);
    for _ in 0..vertex_count {
        let x = read_f64(&mut pos, "mesh vertex")?;
        let y = read_f64(&mut pos, "mesh vertex")?;
        let z = read_f64(&mut pos, "mesh vertex")?;
        vertices.push([x, y, z]);
    }
    let index_count = read_u32(&mut pos, "mesh index_count")? as usize;
    let mut indices = Vec::with_capacity(index_count);
    for _ in 0..index_count {
        indices.push(read_u32(&mut pos, "mesh index")?);
    }
    let normal_count = read_u32(&mut pos, "mesh normal_count")? as usize;
    let mut normals = Vec::with_capacity(normal_count);
    for _ in 0..normal_count {
        let x = read_f64(&mut pos, "mesh normal")?;
        let y = read_f64(&mut pos, "mesh normal")?;
        let z = read_f64(&mut pos, "mesh normal")?;
        normals.push([x, y, z]);
    }
    let texcoord_count = read_u32(&mut pos, "mesh texcoord_count")? as usize;
    let mut texcoords = Vec::with_capacity(texcoord_count);
    for _ in 0..texcoord_count {
        let u = read_f64(&mut pos, "mesh texcoord")?;
        let v = read_f64(&mut pos, "mesh texcoord")?;
        texcoords.push([u, v]);
    }
    let tangent_count = read_u32(&mut pos, "mesh tangent_count")? as usize;
    let mut tangents = Vec::with_capacity(tangent_count);
    for _ in 0..tangent_count {
        let x = read_f64(&mut pos, "mesh tangent")?;
        let y = read_f64(&mut pos, "mesh tangent")?;
        let z = read_f64(&mut pos, "mesh tangent")?;
        let w = read_f64(&mut pos, "mesh tangent")?;
        tangents.push([x, y, z, w]);
    }
    if pos != raw.len() {
        return Err(IrError::SequenceFormat {
            message: format!(
                "mesh {id}: {} trailing byte(s) after mesh streams",
                raw.len() - pos
            ),
        });
    }
    MeshV2::with_tangents(id, vertices, indices, normals, texcoords, tangents)
}

struct SeqCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SeqCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn at(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, len: usize, context: &'static str) -> Result<&'a [u8], IrError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| IrError::SequenceFormat {
                message: format!("{context}: length overflow"),
            })?;
        if end > self.bytes.len() {
            return Err(IrError::SequenceFormat {
                message: format!("{context}: unexpected end of input"),
            });
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self, context: &'static str) -> Result<[u8; N], IrError> {
        let slice = self.read_bytes(N, context)?;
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::{OpV2, ToneMapMode};

    #[test]
    fn rseq_v2_round_trips_program_and_pool() -> Result<(), IrError> {
        let tex = TextureV2::new(
            0,
            2,
            1,
            PixelFormat::Rgba8Unorm,
            ColorSpace::Srgb,
            vec![255, 255, 255, 255, 0, 0, 0, 255],
        )?;
        let pool = ResourcePoolV2 {
            textures: vec![tex],
            ..ResourcePoolV2::default()
        };
        let program = ProgramV2 {
            header: FrameHeader {
                width: 4,
                height: 4,
                frame_index: 0,
                rate: Rational { num: 24, den: 1 },
            },
            ops: vec![
                OpV2::Clear { rgb: [1, 2, 3] },
                OpV2::PostOp(crate::v2::PostOpV2::ToneMap {
                    mode: ToneMapMode::None,
                }),
            ],
        };
        let bytes = encode_rseq_v2(std::slice::from_ref(&program), &pool, None)?;
        let decoded = decode_rseq_v2(&bytes)?;
        assert_eq!(decoded.frames, vec![program]);
        assert_eq!(decoded.pool, pool);
        Ok(())
    }

    #[test]
    fn rseq_v2_round_trips_lut_and_curve_resources() -> Result<(), IrError> {
        let values = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let lut = crate::v2::Lut3DV2::new(0, 2, [-0.5, -0.5, -0.5], [1.5, 1.5, 1.5], values)?;
        let curve_values: Vec<[f64; 4]> = (0..8)
            .map(|index| {
                let x = f64::from(index) / 7.0;
                [x, x, x, x]
            })
            .collect();
        let curve = crate::v2::CurveLutV2::new(0, 8, curve_values)?;
        let pool = ResourcePoolV2 {
            luts: vec![lut],
            curves: vec![curve],
            ..ResourcePoolV2::default()
        };
        let program = ProgramV2 {
            header: FrameHeader {
                width: 4,
                height: 4,
                frame_index: 0,
                rate: Rational { num: 24, den: 1 },
            },
            ops: vec![
                OpV2::BeginShutter {
                    samples: 1,
                    background: [0, 0, 0],
                },
                OpV2::EndShutterSample,
                OpV2::PostOp(crate::v2::PostOpV2::Lut3D {
                    lut_id: 0,
                    strength: 0.5,

                    interpolation: crate::lut::LutInterpolation::Trilinear,
                }),
                OpV2::PostOp(crate::v2::PostOpV2::Curves {
                    lut_id: 0,
                    luma: true,
                }),
                OpV2::PostOp(crate::v2::PostOpV2::ToneMap {
                    mode: ToneMapMode::None,
                }),
            ],
        };
        let bytes = encode_rseq_v2(std::slice::from_ref(&program), &pool, None)?;
        let decoded = decode_rseq_v2(&bytes)?;
        assert_eq!(decoded.pool, pool);
        assert_eq!(decoded.frames, vec![program]);
        Ok(())
    }
    #[test]
    fn rseq_v2_round_trips_mesh_resources() -> Result<(), IrError> {
        let mesh = crate::v2::MeshV2::new(
            0,
            vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
            vec![0, 1, 2],
            vec![[0.0, 0.0, 1.0]; 3],
            Vec::new(),
        )?;
        let pool = ResourcePoolV2 {
            meshes: vec![mesh],
            ..ResourcePoolV2::default()
        };
        let program = ProgramV2 {
            header: FrameHeader {
                width: 4,
                height: 4,
                frame_index: 0,
                rate: Rational { num: 24, den: 1 },
            },
            ops: vec![
                OpV2::SetLighting(crate::v2::LightingV2 {
                    directional: None,
                    ambient: crate::v2::AmbientLightV2 {
                        color: [0.5, 0.5, 0.5],
                        intensity: 1.0,
                    },
                    shadow_map_size: 64,
                    environment: None,

                    point_lights: Vec::new(),

                    spot_lights: Vec::new(),
                }),
                OpV2::DrawMesh3D(crate::v2::DrawMesh3DV2 {
                    mesh: 0,
                    transform: [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    material: crate::v2::PbrMaterialV2 {
                        base_color: [0.5, 0.5, 0.5],
                        metallic: 0.0,
                        roughness: 0.5,
                        emissive: [0.0, 0.0, 0.0],
                        base_color_texture: None,
                        metallic_roughness_texture: None,
                        normal_map: None,
                        normal_scale: 1.0,
                    },
                    opacity: 255,
                    depth_test: true,

                    velocity: None,
                }),
            ],
        };
        let bytes = encode_rseq_v2(std::slice::from_ref(&program), &pool, None)?;
        let decoded = decode_rseq_v2(&bytes)?;
        assert_eq!(decoded.pool, pool);
        assert_eq!(decoded.frames, vec![program]);
        Ok(())
    }
    #[test]
    fn rseq_v2_round_trips_shader_pool_and_custom_shader_ops() -> Result<(), IrError> {
        use crate::shader::{ShaderStageV2, ShaderV2};
        let camera_source = r#"
struct CameraUniforms {
    resolution: vec2<f32>,
    frame_index: u32,
    fps: f32,
    cam_pos: vec3<f32>,
    fov_deg: f32,
    near: f32,
    far: f32,
    params: array<vec4<f32>, 4>,
};
@group(0) @binding(0) var<uniform> uniforms: CameraUniforms;
@group(0) @binding(1) var t_color: texture_2d<f32>;
@group(0) @binding(2) var t_depth: texture_2d<f32>;
@group(0) @binding(3) var t_velocity: texture_2d<f32>;
@group(0) @binding(4) var s_input: sampler;
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = clamp(vec2<i32>(floor(pos.xy)), vec2<i32>(0), vec2<i32>(uniforms.resolution) - vec2<i32>(1));
    return textureLoad(t_color, px, 0);
}
"#;
        let scene_source = r#"
struct Scene3DUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    resolution: vec4<f32>,
    planes: vec4<f32>,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    seed: vec4<u32>,
    ambient: vec4<f32>,
    dir_dir: vec4<f32>,
    dir_color: vec4<f32>,
    basis_right: vec4<f32>,
    basis_up: vec4<f32>,
    basis_fwd: vec4<f32>,
    shadow_bounds: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    params: array<vec4<f32>, 4>,
};
@group(0) @binding(0) var<uniform> uniforms: Scene3DUniforms;
@group(0) @binding(1) var t_shadow: texture_depth_2d;
@group(0) @binding(2) var s_shadow: sampler_comparison;
@fragment
fn fs_main(
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) view_z: f32,
    @location(3) seed: f32,
) -> @location(0) vec4<f32> {
    return vec4<f32>(uniforms.params[0].rgb, length(uv) + world_pos.x * 0.0 + view_z * 0.0 + seed * 0.0);
}
"#;
        let camera = ShaderV2::new(0, ShaderStageV2::Camera, camera_source.to_string())?;
        let scene = ShaderV2::new(1, ShaderStageV2::Scene3D, scene_source.to_string())?;
        let pool = ResourcePoolV2 {
            shaders: vec![camera, scene],
            ..ResourcePoolV2::default()
        };
        let program = ProgramV2 {
            header: FrameHeader {
                width: 4,
                height: 4,
                frame_index: 0,
                rate: Rational { num: 30, den: 1 },
            },
            ops: vec![
                OpV2::BeginShutter {
                    samples: 1,
                    background: [0, 0, 0],
                },
                OpV2::SetLighting(crate::v2::LightingV2 {
                    directional: None,
                    ambient: crate::v2::AmbientLightV2 {
                        color: [0.5, 0.5, 0.5],
                        intensity: 1.0,
                    },
                    shadow_map_size: 64,
                    environment: None,

                    point_lights: Vec::new(),

                    spot_lights: Vec::new(),
                }),
                OpV2::DrawCustom3D(crate::v2::DrawCustom3DV2 {
                    shader: 1,
                    instances: 16,
                    seed: 42,
                    bounds_min: [-1.0, -1.0, -1.0],
                    bounds_max: [1.0, 1.0, 1.0],
                    size_world: 0.2,
                    speed: 0.3,
                    params: [[0.5, 0.25, 0.75, 1.0], [0.0; 4], [0.0; 4], [0.0; 4]],
                    depth_test: true,
                }),
                OpV2::EndShutterSample,
                OpV2::PostOp(crate::v2::PostOpV2::CustomShader {
                    shader_id: 0,
                    params: [[1.0; 4]; 4],
                }),
            ],
        };
        let bytes = encode_rseq_v2(std::slice::from_ref(&program), &pool, None)?;
        let decoded = decode_rseq_v2(&bytes)?;
        assert_eq!(decoded.pool, pool);
        assert_eq!(decoded.frames, vec![program]);
        Ok(())
    }

    #[test]
    fn rseq_v2_round_trips_environment_and_mesh_tangents() -> Result<(), IrError> {
        let source: Vec<[f32; 3]> = (0..4 * 2)
            .map(|i| {
                let x = (i % 4) as f32 / 3.0;
                let y = (i / 4) as f32;
                [0.2 + x, 0.3 + y * 0.1, 0.5]
            })
            .collect();
        let environment = crate::v2::EnvironmentV2::new(0, 4, 2, source)?;
        let mesh = MeshV2::with_tangents(
            0,
            vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
            vec![0, 1, 2],
            vec![[0.0, 0.0, 1.0]; 3],
            vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            vec![[1.0, 0.0, 0.0, 1.0]; 3],
        )?;
        let pool = ResourcePoolV2 {
            environments: vec![environment],
            meshes: vec![mesh],
            ..ResourcePoolV2::default()
        };
        let program = ProgramV2 {
            header: FrameHeader {
                width: 8,
                height: 8,
                frame_index: 0,
                rate: Rational { num: 24, den: 1 },
            },
            ops: vec![
                OpV2::SetCamera(crate::v2::CameraV2 {
                    pos: [0.0, 0.0, 5.0],
                    target: [0.0, 0.0, 0.0],
                    up: [0.0, 1.0, 0.0],
                    fov_deg: 45.0,
                    near: 0.1,
                    far: 100.0,
                }),
                OpV2::SetLighting(crate::v2::LightingV2 {
                    directional: None,
                    ambient: crate::v2::AmbientLightV2 {
                        color: [0.0; 3],
                        intensity: 0.0,
                    },
                    environment: Some(crate::v2::EnvironmentRefV2 {
                        map: 0,
                        intensity: 1.25,
                    }),
                    shadow_map_size: 64,

                    point_lights: Vec::new(),
                    spot_lights: Vec::new(),
                }),
                OpV2::DrawMesh3D(crate::v2::DrawMesh3DV2 {
                    mesh: 0,
                    transform: [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    material: crate::v2::PbrMaterialV2 {
                        base_color: [0.8, 0.7, 0.6],
                        metallic: 0.5,
                        roughness: 0.4,
                        emissive: [0.0; 3],
                        base_color_texture: None,
                        metallic_roughness_texture: None,
                        normal_map: None,
                        normal_scale: 1.0,
                    },
                    opacity: 255,
                    depth_test: true,

                    velocity: None,
                }),
            ],
        };
        let bytes = encode_rseq_v2(std::slice::from_ref(&program), &pool, None)?;
        let decoded = decode_rseq_v2(&bytes)?;
        assert_eq!(decoded.pool, pool);
        assert_eq!(decoded.frames, vec![program]);
        Ok(())
    }

    #[test]
    fn rseq_v2_gop_delta_parity_o1_seek_and_byte_savings() -> Result<(), IrError> {
        let mut programs = Vec::new();
        for frame_index in 0..12_u64 {
            programs.push(ProgramV2 {
                header: FrameHeader {
                    width: 16,
                    height: 16,
                    frame_index,
                    rate: Rational { num: 24, den: 1 },
                },
                ops: vec![
                    OpV2::Clear {
                        rgb: [frame_index as u8, 40, 80],
                    },
                    OpV2::SetCamera(crate::v2::CameraV2 {
                        pos: [frame_index as f64 * 0.1, 0.0, 5.0],
                        target: [0.0, 0.0, 0.0],
                        up: [0.0, 1.0, 0.0],
                        fov_deg: 45.0,
                        near: 0.1,
                        far: 100.0,
                    }),
                ],
            });
        }
        let pool = ResourcePoolV2::default();
        let delta_bytes = encode_rseq_v2_with_gop_size(&programs, &pool, None, 4)?;
        let plain_bytes = encode_rseq_v2_with_gop_size(&programs, &pool, None, 1)?;
        let decoded = decode_rseq_v2(&delta_bytes)?;
        assert_eq!(decoded.frames, programs, "GOP delta decode parity");
        for (index, expected) in programs.iter().enumerate() {
            let seeked = decode_rseq_v2_frame(&delta_bytes, index as u64)?;
            assert_eq!(&seeked, expected, "O(1) seek parity at frame {index}");
            assert_eq!(
                encode_rbc_v2(&seeked)?,
                encode_rbc_v2(expected)?,
                "canonical .rbc parity at frame {index}"
            );
        }
        println!(
            "gop delta size={} plain size={} savings={:.1}%",
            delta_bytes.len(),
            plain_bytes.len(),
            (1.0 - delta_bytes.len() as f64 / plain_bytes.len() as f64) * 100.0
        );
        assert!(
            delta_bytes.len() < plain_bytes.len(),
            "GOP delta must be smaller than non-delta encoding: {} vs {}",
            delta_bytes.len(),
            plain_bytes.len()
        );
        assert!(decode_rseq_v2_frame(&delta_bytes, 12).is_err());
        assert!(encode_rseq_v2_with_gop_size(&programs, &pool, None, 0).is_err());
        Ok(())
    }

    #[test]
    fn rseq_v2_round_trips_path_and_hue_curve_pools() -> Result<(), IrError> {
        let path = crate::path::PathV2::new(
            0,
            vec![crate::path::PathSubpathV2 {
                points: vec![[0.0, 0.0], [4.0, 1.0], [2.0, 5.0]],
                closed: true,
            }],
        )
        .map_err(|error| IrError::InvalidResourceV2 {
            message: error.message,
        })?;
        let hue_values: Vec<[f64; 2]> = (0..16)
            .map(|i| {
                let t = i as f64 / 15.0;
                [0.5 + t, -0.5 + t]
            })
            .collect();
        let hue = HueCurveLutV2::new(0, 16, hue_values)?;
        let pool = ResourcePoolV2 {
            paths: vec![path],
            hue_curves: vec![hue],
            ..ResourcePoolV2::default()
        };
        let programs = vec![ProgramV2 {
            header: FrameHeader {
                width: 16,
                height: 16,
                frame_index: 0,
                rate: Rational { num: 24, den: 1 },
            },
            ops: vec![
                OpV2::DrawPath(crate::path::DrawPathV2 {
                    path: 0,
                    fill: Some([10, 20, 30, 255]),
                    stroke: None,
                    stroke_width: 0.0,
                    join: crate::path::LineJoin::Miter,
                    cap: crate::path::LineCap::Butt,
                    dash: Vec::new(),
                    dash_offset: 0.0,
                    trim_start: 0.0,
                    trim_end: 1.0,
                    opacity: 255,
                }),
                OpV2::PostOp(crate::v2::PostOpV2::HueCurves { lut_id: 0 }),
            ],
        }];
        let bytes = encode_rseq_v2(&programs, &pool, None)?;
        let decoded = decode_rseq_v2(&bytes)?;
        assert_eq!(decoded.pool.paths, pool.paths);
        assert_eq!(decoded.pool.hue_curves, pool.hue_curves);
        assert_eq!(decoded.frames, programs);
        Ok(())
    }

    #[test]
    fn rseq_v2_round_trips_instance_buffers() -> Result<(), IrError> {
        let buffer = InstanceBufferV2::new(
            0,
            vec![
                MeshInstanceV2 {
                    transform: [
                        [1.0, 0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0, 2.0],
                        [0.0, 0.0, 1.0, 3.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    tint: [1.0, 2.0, 0.5, 1.0],
                },
                MeshInstanceV2 {
                    transform: [
                        [2.0, 0.0, 0.0, -4.0],
                        [0.0, 2.0, 0.0, 0.0],
                        [0.0, 0.0, 2.0, 5.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    tint: [0.25, 0.5, 0.75, 0.5],
                },
            ],
        )?;
        let pool = ResourcePoolV2 {
            instances: vec![buffer],
            ..ResourcePoolV2::default()
        };
        let program = ProgramV2 {
            header: FrameHeader {
                width: 4,
                height: 4,
                frame_index: 0,
                rate: Rational { num: 24, den: 1 },
            },
            ops: vec![OpV2::Clear { rgb: [1, 2, 3] }],
        };
        let bytes = encode_rseq_v2(std::slice::from_ref(&program), &pool, None)?;
        let decoded = decode_rseq_v2(&bytes)?;
        assert_eq!(decoded.pool, pool);
        assert_eq!(decoded.frames, vec![program]);
        Ok(())
    }
}
