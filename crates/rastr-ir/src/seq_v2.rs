//! Canonical `.rseq` v2 multi-frame container for IR v0.2 programs and their
//! shared deduplicated [`ResourcePoolV2`].
//!
//! Layout (all integers little-endian):
//!
//! ```text
//! 0      4   magic = b"RSV2"
//! 4      2   version = 5
//! 6      4   width
//! 10     4   height
//! 14     4   fps numerator
//! 18     4   fps denominator
//! 22     8   frame_count
//! 30     4   texture_count
//! ...        textures: id u32, width u32, height u32, format u8, color_space u8,
//!            raw_len u64, stored_len u64, stored bytes (Zstd if smaller, else raw)
//! ...    4   lut3d_count
//! ...        luts: id u32, size u32, domain_min [f64;3] LE, domain_max [f64;3] LE,
//!            raw_len u64, stored_len u64, stored f64 RGB triple bytes (Zstd if smaller)
//! ...    4   curve_lut_count
//! ...        curves: id u32, size u32, raw_len u64, stored_len u64,
//!            stored f64 RGBA curve sample bytes (Zstd if smaller)
//! ...    4   shader_count
//! ...        shaders: id u32, stage u8, raw_len u64, stored_len u64,
//!            stored UTF-8 WGSL source bytes (Zstd if smaller)
//! ...        frames: raw_len u64, stored_len u64, stored canonical `.rbc` v2 bytes
//! ...        audio_len u64, raw WAV bytes
//! ```

use crate::shader::{ShaderStageV2, ShaderV2};
use crate::v2::{
    ColorSpace, CurveLutV2, Lut3DV2, MeshV2, PixelFormat, ProgramV2, ResourcePoolV2, TextureV2,
    decode_rbc_v2, encode_rbc_v2,
};
use crate::{FrameHeader, IrError, Rational};
use zstd_rs::{CompressionConfig, Compressor, Decompressor};

/// Magic prefix of every `.rseq` v2 container.
pub const RSEQ_V2_MAGIC: [u8; 4] = *b"RSV2";
/// Current `.rseq` v2 format version.
pub const RSEQ_V2_VERSION: u16 = 5;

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
    if programs.is_empty() {
        return Err(IrError::EmptySequence);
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
    let mut out = Vec::new();
    out.extend_from_slice(&RSEQ_V2_MAGIC);
    out.extend_from_slice(&RSEQ_V2_VERSION.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&rate.num.to_le_bytes());
    out.extend_from_slice(&rate.den.to_le_bytes());
    let frame_count = u64::try_from(programs.len()).map_err(|_| IrError::SequenceSizeOverflow {
        context: "frame_count",
    })?;
    out.extend_from_slice(&frame_count.to_le_bytes());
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
    let mut encoded_frames = Vec::with_capacity(programs.len());
    for program in programs {
        encoded_frames.push(encode_rbc_v2(program)?);
    }
    let frame_inputs: Vec<&[u8]> = encoded_frames.iter().map(Vec::as_slice).collect();
    let compressed_frames = compress_many_parallel(&frame_inputs)?;
    for (encoded, compressed) in encoded_frames.iter().zip(compressed_frames.iter()) {
        let raw_len = u64::try_from(encoded.len()).map_err(|_| IrError::SequenceSizeOverflow {
            context: "frame raw_len",
        })?;
        out.extend_from_slice(&raw_len.to_le_bytes());
        let stored = if compressed.len() < encoded.len() {
            compressed.as_slice()
        } else {
            encoded.as_slice()
        };
        let stored_len =
            u64::try_from(stored.len()).map_err(|_| IrError::SequenceSizeOverflow {
                context: "frame stored_len",
            })?;
        out.extend_from_slice(&stored_len.to_le_bytes());
        out.extend_from_slice(stored);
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

/// Decodes `.rseq` v2 bytes into a [`SequenceContainerV2`].
pub fn decode_rseq_v2(bytes: &[u8]) -> Result<SequenceContainerV2, IrError> {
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
    let pool = ResourcePoolV2 {
        textures,
        meshes,
        luts,
        curves,
        shaders,
        ..ResourcePoolV2::default()
    };
    pool.validate()?;
    let mut frames = Vec::with_capacity(frame_count as usize);
    for frame_index in 0..frame_count {
        let raw_len = cursor.read_u64("frame raw_len")? as usize;
        let stored_len = cursor.read_u64("frame stored_len")? as usize;
        if stored_len == 0 || stored_len > raw_len {
            return Err(IrError::SequenceFormat {
                message: format!(
                    "frame {frame_index}: stored_len {stored_len} outside 1..={raw_len}"
                ),
            });
        }
        let stored = cursor.read_bytes(stored_len, "frame payload")?;
        let raw = if stored_len == raw_len {
            stored.to_vec()
        } else {
            decompress_bytes(stored, raw_len, frame_index as u32)?
        };
        let program = decode_rbc_v2(&raw)?;
        program.validate_references(&pool)?;
        frames.push(program);
    }
    let audio_len = cursor.read_u64("audio_len")? as usize;
    let audio_wav = if audio_len == 0 {
        None
    } else {
        Some(cursor.read_bytes(audio_len, "audio payload")?.to_vec())
    };
    if cursor.remaining() != 0 {
        return Err(IrError::TrailingBytes {
            offset: cursor.position(),
            count: cursor.remaining(),
        });
    }
    Ok(SequenceContainerV2 {
        width,
        height,
        fps_num,
        fps_den,
        pool,
        frames,
        audio_wav,
    })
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
    if pos != raw.len() {
        return Err(IrError::SequenceFormat {
            message: format!(
                "mesh {id}: {} trailing byte(s) after mesh streams",
                raw.len() - pos
            ),
        });
    }
    MeshV2::new(id, vertices, indices, normals, texcoords)
}

struct SeqCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SeqCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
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
                    },
                    opacity: 255,
                    depth_test: true,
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
}
