//! Strict, pure-safe glTF 2.0 (`.gltf` JSON and `.glb` binary) loader.
//!
//! Supports triangle primitives with POSITION / NORMAL / TEXCOORD_0 attributes,
//! indexed or non-indexed geometry, node transforms, and PBR materials with
//! embedded or external `baseColorTexture`, `metallicRoughnessTexture`, and
//! `normalTexture` images. Also supports glTF 2.0 skeletal skinning
//! (`skins`, `node.skin`, `JOINTS_0`/`WEIGHTS_0` including normalized unsigned
//! byte/short weights), POSITION/NORMAL morph targets with mesh/node/animation
//! weights, and translation/rotation/scale/weights animation channels with
//! LINEAR and STEP interpolation; [`GltfModel::evaluate_mesh`] samples posed
//! world-space geometry deterministically from integer frames and rational fps.
//! Unsupported features (sparse accessors, non-triangle primitives, multiple
//! materials, normalized integer geometry attributes, alpha-mapped base color,
//! CUBICSPLINE animation, unsupported morph target attributes) fail loudly with
//! actionable messages.

use crate::scene3d::{ObjMesh, ObjTriangle, Vec3};
use crate::skeletal::{
    apply_morph_weights, frame_time_seconds, lbs_normal, lbs_position, quat_normalize, quat_slerp,
};
use rastr_ir::Rational;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

const MAX_GLTF_JSON_BYTES: usize = 64 * 1024 * 1024;
const MAX_GLTF_BUFFER_BYTES: usize = 256 * 1024 * 1024;
const MAX_GLTF_VERTICES: usize = 2_000_000;
const MAX_GLTF_IMAGE_DIMENSION: u32 = 4096;

/// Decoded RGBA8 image extracted from a glTF image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GltfImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Tightly packed RGBA8 bytes (`width * height * 4`).
    pub rgba: Vec<u8>,
}

/// Parsed glTF PBR material factors and decoded textures.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfMaterial {
    /// Linear base-color factor (RGB, `[0, 1]`).
    pub base_color_factor: [f64; 3],
    /// Metallic factor (`[0, 1]`).
    pub metallic_factor: f64,
    /// Roughness factor (`[0, 1]`).
    pub roughness_factor: f64,
    /// Optional `baseColorTexture` image (sRGB).
    pub base_color_texture: Option<GltfImage>,
    /// Optional `metallicRoughnessTexture` image (linear).
    pub metallic_roughness_texture: Option<GltfImage>,
    /// Optional `normalTexture` image (linear tangent-space).
    pub normal_texture: Option<GltfImage>,
    /// Normal-map scale factor (`>= 0`).
    pub normal_scale: f64,
}

/// Loaded glTF model geometry plus its first-material PBR description.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfModel {
    /// Triangle mesh with positions, normals, and optional texcoords.
    pub mesh: Arc<ObjMesh>,
    /// Parsed PBR material.
    pub material: GltfMaterial,
    /// Parsed skinning/morph/animation scene data; `None` when the document
    /// has no animation, skin, or morph targets.
    scene: Option<Arc<SceneData>>,
}

impl GltfModel {
    /// Evaluates the posed world-space mesh at integer `frame` and rational
    /// frame rate `fps`.
    ///
    /// Animation keyframe times are sampled at deterministic time
    /// `frame * fps.den / fps.num` seconds. When the document has no
    /// animation, skins, or morph targets this returns a clone of `mesh`
    /// bit-for-bit. Skin joints use glTF linear blend skinning
    /// (`joint_global * inverseBindMatrix`), morph target position/normal
    /// deltas are applied before skinning, and skinned mesh nodes ignore their
    /// own node transform per the glTF 2.0 specification.
    pub fn evaluate_mesh(&self, frame: u64, fps: Rational) -> Result<ObjMesh, String> {
        let Some(scene) = self.scene.as_ref() else {
            return Ok((*self.mesh).clone());
        };
        let time = frame_time_seconds(frame, fps)?;
        scene.evaluate(time)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct SceneData {
    nodes: Vec<NodeData>,
    roots: Vec<usize>,
    meshes: Vec<ParsedMesh>,
    skins: Vec<SkinData>,
    channels: Vec<AnimationChannel>,
    instances: Vec<InstanceRef>,
}

#[derive(Debug, Clone, PartialEq)]
struct NodeData {
    base_matrix: [[f64; 4]; 4],
    translation: [f64; 3],
    rotation: [f64; 4],
    scale: [f64; 3],
    has_matrix: bool,
    mesh: Option<usize>,
    skin: Option<usize>,
    children: Vec<usize>,
    weights: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
struct InstanceRef {
    node: Option<usize>,
    mesh: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct ParsedMesh {
    primitives: Vec<ParsedPrimitive>,
    weights: Vec<f64>,
    target_count: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct ParsedPrimitive {
    positions: Vec<[f64; 3]>,
    normals: Option<Vec<[f64; 3]>>,
    texcoords: Option<Vec<[f64; 2]>>,
    joints: Option<Vec<[u32; 4]>>,
    weights: Option<Vec<[f64; 4]>>,
    targets: Vec<MorphTarget>,
    indices: Vec<u32>,
    material: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
struct MorphTarget {
    positions: Option<Vec<[f64; 3]>>,
    normals: Option<Vec<[f64; 3]>>,
}

#[derive(Debug, Clone, PartialEq)]
struct SkinData {
    joints: Vec<usize>,
    inverse_bind: Vec<[[f64; 4]; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnimatedPath {
    Translation,
    Rotation,
    Scale,
    Weights,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Interpolation {
    Linear,
    Step,
}

#[derive(Debug, Clone, PartialEq)]
struct KeyframeChannel {
    times: Vec<f64>,
    values: Vec<Vec<f64>>,
    interpolation: Interpolation,
}

#[derive(Debug, Clone, PartialEq)]
struct AnimationChannel {
    node: usize,
    path: AnimatedPath,
    keyframes: KeyframeChannel,
}

#[derive(Clone)]
struct BufferView {
    buffer: usize,
    offset: usize,
    len: usize,
    stride: Option<usize>,
}

#[derive(Clone)]
struct Accessor {
    component_type: u32,
    count: usize,
    kind: String,
    buffer_view: usize,
    byte_offset: usize,
    normalized: bool,
}

fn err(message: impl Into<String>) -> String {
    message.into()
}

fn object<'a>(value: &'a Value, what: &str) -> Result<&'a serde_json::Map<String, Value>, String> {
    value
        .as_object()
        .ok_or_else(|| err(format!("glTF {what} must be a JSON object")))
}

fn array<'a>(value: &'a Value, what: &str) -> Result<&'a Vec<Value>, String> {
    value
        .as_array()
        .ok_or_else(|| err(format!("glTF {what} must be a JSON array")))
}

fn required<'a>(
    map: &'a serde_json::Map<String, Value>,
    key: &str,
    what: &str,
) -> Result<&'a Value, String> {
    map.get(key)
        .ok_or_else(|| err(format!("glTF {what} is missing required field `{key}`")))
}

fn as_u64(value: &Value, what: &str) -> Result<u64, String> {
    value
        .as_u64()
        .ok_or_else(|| err(format!("glTF {what} must be a non-negative integer")))
}

fn as_f64(value: &Value, what: &str) -> Result<f64, String> {
    let number = value
        .as_f64()
        .ok_or_else(|| err(format!("glTF {what} must be a number")))?;
    if !number.is_finite() {
        return Err(err(format!("glTF {what} must be finite")));
    }
    Ok(number)
}

fn as_usize(value: &Value, what: &str) -> Result<usize, String> {
    usize::try_from(as_u64(value, what)?)
        .map_err(|_| err(format!("glTF {what} does not fit usize")))
}

fn decode_base64(text: &str) -> Result<Vec<u8>, String> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(err("base64 data URI length must be a multiple of 4"));
    }
    let value = |c: u8| -> Result<u8, String> {
        match c {
            b'A'..=b'Z' => Ok(c - b'A'),
            b'a'..=b'z' => Ok(c - b'a' + 26),
            b'0'..=b'9' => Ok(c - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            other => Err(err(format!("invalid base64 character 0x{other:02x}"))),
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let mut chunks = bytes.chunks_exact(4);
    for (chunk_index, chunk) in chunks.by_ref().enumerate() {
        let last = chunk_index + 1 == bytes.len() / 4;
        let pad = chunk.iter().filter(|&&c| c == b'=').count();
        if pad > 2 || (!last && pad > 0) {
            return Err(err("invalid base64 padding"));
        }
        let a = value(chunk[0])?;
        let b = value(chunk[1])?;
        let c = if chunk[2] == b'=' {
            0
        } else {
            value(chunk[2])?
        };
        let d = if chunk[3] == b'=' {
            0
        } else {
            value(chunk[3])?
        };
        if chunk[2] == b'=' && chunk[3] != b'=' {
            return Err(err("invalid base64 padding"));
        }
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            out.push((b << 4) | (c >> 2));
        }
        if chunk[3] != b'=' {
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

fn load_uri(uri: &str, base_dir: &Path, max_bytes: usize, what: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let (meta, payload) = rest
            .split_once(',')
            .ok_or_else(|| err(format!("glTF {what} data URI is missing `,`")))?;
        if !meta.ends_with(";base64") {
            return Err(err(format!("glTF {what} data URI must be base64-encoded")));
        }
        let bytes = decode_base64(payload)?;
        if bytes.len() > max_bytes {
            return Err(err(format!(
                "glTF {what} data URI has {} bytes, exceeding limit {max_bytes}",
                bytes.len()
            )));
        }
        return Ok(bytes);
    }
    if uri.contains("://") {
        return Err(err(format!(
            "glTF {what} URI `{uri}` uses an unsupported remote scheme"
        )));
    }
    let path = base_dir.join(uri);
    let bytes = std::fs::read(&path).map_err(|error| {
        err(format!(
            "failed to read glTF {what} `{}`: {error}",
            path.display()
        ))
    })?;
    if bytes.len() > max_bytes {
        return Err(err(format!(
            "glTF {what} `{}` has {} bytes, exceeding limit {max_bytes}",
            path.display(),
            bytes.len()
        )));
    }
    Ok(bytes)
}

fn parse_json_and_bin(bytes: &[u8], base_dir: &Path) -> Result<(Value, Option<Vec<u8>>), String> {
    if bytes.len() >= 4 && &bytes[0..4] == b"glTF" {
        if bytes.len() < 20 {
            return Err(err("GLB header is truncated"));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != 2 {
            return Err(err(format!(
                "unsupported GLB version {version}; expected 2"
            )));
        }
        let length = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if length != bytes.len() {
            return Err(err(format!(
                "GLB length {length} does not match file size {}",
                bytes.len()
            )));
        }
        let mut pos = 12_usize;
        let mut json_bytes: Option<&[u8]> = None;
        let mut bin: Option<Vec<u8>> = None;
        while pos < bytes.len() {
            if pos + 8 > bytes.len() {
                return Err(err("GLB chunk header is truncated"));
            }
            let chunk_len =
                u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                    as usize;
            let chunk_type = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            pos += 8;
            let end = pos
                .checked_add(chunk_len)
                .ok_or_else(|| err("GLB chunk length overflow"))?;
            if end > bytes.len() {
                return Err(err("GLB chunk extends past end of file"));
            }
            let data = &bytes[pos..end];
            match chunk_type {
                0x4E4F_534A => {
                    if json_bytes.is_some() {
                        return Err(err("GLB contains multiple JSON chunks"));
                    }
                    json_bytes = Some(data);
                }
                0x004E_4942 => {
                    if bin.is_some() {
                        return Err(err("GLB contains multiple BIN chunks"));
                    }
                    bin = Some(data.to_vec());
                }
                other => {
                    return Err(err(format!("unsupported GLB chunk type 0x{other:08x}")));
                }
            }
            pos = end;
        }
        let json_bytes = json_bytes.ok_or_else(|| err("GLB is missing its JSON chunk"))?;
        if json_bytes.len() > MAX_GLTF_JSON_BYTES {
            return Err(err("GLB JSON chunk exceeds size limit"));
        }
        let value: Value = serde_json::from_slice(json_bytes)
            .map_err(|error| err(format!("invalid glTF JSON: {error}")))?;
        Ok((value, bin))
    } else {
        if bytes.len() > MAX_GLTF_JSON_BYTES {
            return Err(err("glTF JSON exceeds size limit"));
        }
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|error| err(format!("invalid glTF JSON: {error}")))?;
        let _ = base_dir;
        Ok((value, None))
    }
}

struct Loader<'a> {
    root: &'a serde_json::Map<String, Value>,
    base_dir: &'a Path,
    buffers: Vec<Vec<u8>>,
    views: Vec<BufferView>,
    accessors: Vec<Accessor>,
    images: Vec<Option<GltfImage>>,
    textures: Vec<usize>,
}

impl<'a> Loader<'a> {
    fn parse(root: &'a Value, base_dir: &'a Path, bin: Option<Vec<u8>>) -> Result<Self, String> {
        let map = object(root, "document")?;
        let asset = object(required(map, "asset", "document")?, "asset")?;
        let version = required(asset, "version", "asset")?
            .as_str()
            .ok_or_else(|| err("glTF asset.version must be a string"))?;
        if !version.starts_with("2.") {
            return Err(err(format!(
                "unsupported glTF asset.version `{version}`; expected 2.x"
            )));
        }
        let buffer_values = match map.get("buffers") {
            Some(value) => array(value, "buffers")?,
            None => return Err(err("glTF document is missing `buffers`")),
        };
        let mut buffers = Vec::with_capacity(buffer_values.len());
        for (index, value) in buffer_values.iter().enumerate() {
            let buffer = object(value, &format!("buffers[{index}]"))?;
            let byte_length = as_usize(
                required(buffer, "byteLength", &format!("buffers[{index}]"))?,
                &format!("buffers[{index}].byteLength"),
            )?;
            if byte_length > MAX_GLTF_BUFFER_BYTES {
                return Err(err(format!(
                    "glTF buffers[{index}] byteLength {byte_length} exceeds limit {MAX_GLTF_BUFFER_BYTES}"
                )));
            }
            let data = match buffer.get("uri") {
                Some(Value::String(uri)) => load_uri(
                    uri,
                    base_dir,
                    MAX_GLTF_BUFFER_BYTES,
                    &format!("buffers[{index}]"),
                )?,
                Some(Value::Null) | None => {
                    if index == 0 {
                        bin.clone().ok_or_else(|| {
                            err("glTF buffers[0] has no uri and no GLB BIN chunk is present")
                        })?
                    } else {
                        return Err(err(format!(
                            "glTF buffers[{index}] has no uri and only buffers[0] may use the GLB BIN chunk"
                        )));
                    }
                }
                Some(_) => return Err(err(format!("glTF buffers[{index}].uri must be a string"))),
            };
            if data.len() < byte_length {
                return Err(err(format!(
                    "glTF buffers[{index}] has {} bytes, expected at least {byte_length}",
                    data.len()
                )));
            }
            buffers.push(data[..byte_length].to_vec());
        }
        let view_values = match map.get("bufferViews") {
            Some(value) => array(value, "bufferViews")?,
            None => return Err(err("glTF document is missing `bufferViews`")),
        };
        let mut views = Vec::with_capacity(view_values.len());
        for (index, value) in view_values.iter().enumerate() {
            let view = object(value, &format!("bufferViews[{index}]"))?;
            let buffer = as_usize(
                required(view, "buffer", &format!("bufferViews[{index}]"))?,
                &format!("bufferViews[{index}].buffer"),
            )?;
            if buffer >= buffers.len() {
                return Err(err(format!(
                    "glTF bufferViews[{index}].buffer {buffer} out of range"
                )));
            }
            let byte_offset = match view.get("byteOffset") {
                Some(value) => as_usize(value, &format!("bufferViews[{index}].byteOffset"))?,
                None => 0,
            };
            let byte_length = as_usize(
                required(view, "byteLength", &format!("bufferViews[{index}]"))?,
                &format!("bufferViews[{index}].byteLength"),
            )?;
            let stride = match view.get("byteStride") {
                Some(value) => Some(as_usize(
                    value,
                    &format!("bufferViews[{index}].byteStride"),
                )?),
                None => None,
            };
            let end = byte_offset
                .checked_add(byte_length)
                .ok_or_else(|| err("bufferView byte range overflow"))?;
            if end > buffers[buffer].len() {
                return Err(err(format!(
                    "glTF bufferViews[{index}] range {byte_offset}..{end} exceeds buffer length {}",
                    buffers[buffer].len()
                )));
            }
            if stride == Some(0) {
                return Err(err(format!(
                    "glTF bufferViews[{index}].byteStride must be > 0"
                )));
            }
            views.push(BufferView {
                buffer,
                offset: byte_offset,
                len: byte_length,
                stride,
            });
        }
        let accessor_values = match map.get("accessors") {
            Some(value) => array(value, "accessors")?,
            None => return Err(err("glTF document is missing `accessors`")),
        };
        let mut accessors = Vec::with_capacity(accessor_values.len());
        for (index, value) in accessor_values.iter().enumerate() {
            let accessor = object(value, &format!("accessors[{index}]"))?;
            if accessor.get("sparse").is_some() {
                return Err(err(format!(
                    "glTF accessors[{index}] uses sparse storage which is unsupported"
                )));
            }
            let component_type = u32::try_from(as_u64(
                required(accessor, "componentType", &format!("accessors[{index}]"))?,
                &format!("accessors[{index}].componentType"),
            )?)
            .map_err(|_| err("glTF accessor componentType out of range"))?;
            let count = as_usize(
                required(accessor, "count", &format!("accessors[{index}]"))?,
                &format!("accessors[{index}].count"),
            )?;
            if count == 0 || count > MAX_GLTF_VERTICES {
                return Err(err(format!(
                    "glTF accessors[{index}].count {count} must be within 1..={MAX_GLTF_VERTICES}"
                )));
            }
            let kind = required(accessor, "type", &format!("accessors[{index}]"))?
                .as_str()
                .ok_or_else(|| err(format!("glTF accessors[{index}].type must be a string")))?
                .to_string();
            let buffer_view = as_usize(
                required(accessor, "bufferView", &format!("accessors[{index}]"))?,
                &format!("accessors[{index}].bufferView"),
            )?;
            if buffer_view >= views.len() {
                return Err(err(format!(
                    "glTF accessors[{index}].bufferView {buffer_view} out of range"
                )));
            }
            let byte_offset = match accessor.get("byteOffset") {
                Some(value) => as_usize(value, &format!("accessors[{index}].byteOffset"))?,
                None => 0,
            };
            let normalized = match accessor.get("normalized") {
                Some(Value::Bool(value)) => *value,
                Some(_) => return Err(err("glTF accessor normalized must be boolean")),
                None => false,
            };
            accessors.push(Accessor {
                component_type,
                count,
                kind,
                buffer_view,
                byte_offset,
                normalized,
            });
        }
        let mut loader = Self {
            root: map,
            base_dir,
            buffers,
            views,
            accessors,
            images: Vec::new(),
            textures: Vec::new(),
        };
        loader.parse_images_and_textures()?;
        Ok(loader)
    }

    fn parse_images_and_textures(&mut self) -> Result<(), String> {
        if let Some(value) = self.root.get("images") {
            let values = array(value, "images")?;
            for (index, value) in values.iter().enumerate() {
                let image = object(value, &format!("images[{index}]"))?;
                let bytes = match image.get("uri") {
                    Some(Value::String(uri)) => load_uri(
                        uri,
                        self.base_dir,
                        64 * 1024 * 1024,
                        &format!("images[{index}]"),
                    )?,
                    Some(Value::Null) | None => {
                        let view_index = as_usize(
                            required(image, "bufferView", &format!("images[{index}]"))?,
                            &format!("images[{index}].bufferView"),
                        )?;
                        let view = self.views.get(view_index).ok_or_else(|| {
                            err(format!("glTF images[{index}].bufferView out of range"))
                        })?;
                        if view.stride.is_some() {
                            return Err(err(format!(
                                "glTF images[{index}] bufferView must not define byteStride"
                            )));
                        }
                        let buffer = &self.buffers[view.buffer];
                        buffer[view.offset..view.offset + view.len].to_vec()
                    }
                    Some(_) => {
                        return Err(err(format!("glTF images[{index}].uri must be a string")));
                    }
                };
                let decoded = image::load_from_memory(&bytes)
                    .map_err(|error| {
                        err(format!("failed to decode glTF images[{index}]: {error}"))
                    })?
                    .to_rgba8();
                let (width, height) = decoded.dimensions();
                if width == 0
                    || height == 0
                    || width > MAX_GLTF_IMAGE_DIMENSION
                    || height > MAX_GLTF_IMAGE_DIMENSION
                {
                    return Err(err(format!(
                        "glTF images[{index}] dimensions {width}x{height} are outside 1..={MAX_GLTF_IMAGE_DIMENSION}"
                    )));
                }
                self.images.push(Some(GltfImage {
                    width,
                    height,
                    rgba: decoded.into_raw(),
                }));
            }
        }
        if let Some(value) = self.root.get("textures") {
            let values = array(value, "textures")?;
            for (index, value) in values.iter().enumerate() {
                let texture = object(value, &format!("textures[{index}]"))?;
                let source = as_usize(
                    required(texture, "source", &format!("textures[{index}]"))?,
                    &format!("textures[{index}].source"),
                )?;
                if source >= self.images.len() || self.images[source].is_none() {
                    return Err(err(format!(
                        "glTF textures[{index}].source {source} out of range"
                    )));
                }
                self.textures.push(source);
            }
        }
        Ok(())
    }

    fn accessor_layout(
        &self,
        accessor_index: usize,
    ) -> Result<(usize, usize, usize, &Accessor), String> {
        let accessor = self
            .accessors
            .get(accessor_index)
            .ok_or_else(|| err(format!("glTF accessor {accessor_index} out of range")))?;
        let components = match accessor.kind.as_str() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            other => {
                return Err(err(format!(
                    "glTF accessor {accessor_index} has unsupported type `{other}`"
                )));
            }
        };
        let component_size = match accessor.component_type {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => {
                return Err(err(format!(
                    "glTF accessor {accessor_index} has unknown componentType {other}"
                )));
            }
        };
        let element_size = components * component_size;
        let view = self.views.get(accessor.buffer_view).ok_or_else(|| {
            err(format!(
                "glTF accessor {accessor_index} bufferView out of range"
            ))
        })?;
        let stride = view.stride.unwrap_or(element_size);
        if stride < element_size {
            return Err(err(format!(
                "glTF accessor {accessor_index} stride {stride} is smaller than element size {element_size}"
            )));
        }
        let start = accessor.byte_offset;
        let last_end = start
            .checked_add(
                (accessor.count - 1)
                    .checked_mul(stride)
                    .and_then(|v| v.checked_add(element_size))
                    .ok_or_else(|| err("glTF accessor range overflow"))?,
            )
            .ok_or_else(|| err("glTF accessor range overflow"))?;
        if last_end > view.len {
            return Err(err(format!(
                "glTF accessor {accessor_index} range exceeds bufferView length {}",
                view.len
            )));
        }
        Ok((components, component_size, stride, accessor))
    }

    fn read_float_accessor(
        &self,
        accessor_index: usize,
        expected_kind: &str,
    ) -> Result<Vec<Vec<f64>>, String> {
        let (components, component_size, stride, accessor) =
            self.accessor_layout(accessor_index)?;
        if accessor.normalized {
            return Err(err(format!(
                "glTF accessor {accessor_index} uses normalized integers which are unsupported"
            )));
        }
        if accessor.component_type != 5126 {
            return Err(err(format!(
                "glTF accessor {accessor_index} must use FLOAT (5126) components"
            )));
        }
        if accessor.kind != expected_kind {
            return Err(err(format!(
                "glTF accessor {accessor_index} has type {}, expected {expected_kind}",
                accessor.kind
            )));
        }
        let view = &self.views[accessor.buffer_view];
        let buffer = &self.buffers[view.buffer];
        let base = view.offset + accessor.byte_offset;
        let mut out = Vec::with_capacity(accessor.count);
        for element in 0..accessor.count {
            let start = base + element * stride;
            let mut values = Vec::with_capacity(components);
            for component in 0..components {
                let offset = start + component * component_size;
                let bytes = [
                    buffer[offset],
                    buffer[offset + 1],
                    buffer[offset + 2],
                    buffer[offset + 3],
                ];
                let value = f64::from(f32::from_le_bytes(bytes));
                if !value.is_finite() {
                    return Err(err(format!(
                        "glTF accessor {accessor_index} contains non-finite value"
                    )));
                }
                values.push(value);
            }
            out.push(values);
        }
        Ok(out)
    }

    fn read_vec3_f32(&self, accessor_index: usize) -> Result<Vec<[f64; 3]>, String> {
        let raw = self.read_float_accessor(accessor_index, "VEC3")?;
        let mut out = Vec::with_capacity(raw.len());
        for values in raw {
            out.push([values[0], values[1], values[2]]);
        }
        Ok(out)
    }

    fn read_vec2_f32(&self, accessor_index: usize) -> Result<Vec<[f64; 2]>, String> {
        let raw = self.read_float_accessor(accessor_index, "VEC2")?;
        let mut out = Vec::with_capacity(raw.len());
        for values in raw {
            out.push([values[0], values[1]]);
        }
        Ok(out)
    }

    fn read_mat4_accessor(&self, accessor_index: usize) -> Result<Vec<[[f64; 4]; 4]>, String> {
        let raw = self.read_float_accessor(accessor_index, "MAT4")?;
        let mut out = Vec::with_capacity(raw.len());
        for values in raw {
            let mut matrix = [[0.0_f64; 4]; 4];
            for (index, value) in values.iter().enumerate() {
                // glTF MAT4 payloads are column-major.
                let col = index / 4;
                let row = index % 4;
                matrix[row][col] = *value;
            }
            out.push(matrix);
        }
        Ok(out)
    }

    fn read_joints_accessor(&self, accessor_index: usize) -> Result<Vec<[u32; 4]>, String> {
        let (_, component_size, stride, accessor) = self.accessor_layout(accessor_index)?;
        if accessor.kind != "VEC4" {
            return Err(err(format!(
                "glTF JOINTS_0 accessor {accessor_index} has type {}, expected VEC4",
                accessor.kind
            )));
        }
        if accessor.normalized {
            return Err(err(format!(
                "glTF JOINTS_0 accessor {accessor_index} must not be normalized"
            )));
        }
        if accessor.component_type != 5121 && accessor.component_type != 5123 {
            return Err(err(format!(
                "glTF JOINTS_0 accessor {accessor_index} must use UNSIGNED_BYTE (5121) or UNSIGNED_SHORT (5123), found componentType {}",
                accessor.component_type
            )));
        }
        let view = &self.views[accessor.buffer_view];
        let buffer = &self.buffers[view.buffer];
        let base = view.offset + accessor.byte_offset;
        let mut out = Vec::with_capacity(accessor.count);
        for element in 0..accessor.count {
            let start = base + element * stride;
            let mut joints = [0_u32; 4];
            for (slot, joint) in joints.iter_mut().enumerate() {
                let offset = start + slot * component_size;
                *joint = match accessor.component_type {
                    5121 => u32::from(buffer[offset]),
                    5123 => u32::from(u16::from_le_bytes([buffer[offset], buffer[offset + 1]])),
                    _ => 0,
                };
            }
            out.push(joints);
        }
        Ok(out)
    }

    fn read_weights_accessor(&self, accessor_index: usize) -> Result<Vec<[f64; 4]>, String> {
        let (_, component_size, stride, accessor) = self.accessor_layout(accessor_index)?;
        if accessor.kind != "VEC4" {
            return Err(err(format!(
                "glTF WEIGHTS_0 accessor {accessor_index} has type {}, expected VEC4",
                accessor.kind
            )));
        }
        let normalize_kind = match (accessor.component_type, accessor.normalized) {
            (5126, false) => None,
            (5121, true) => Some(255.0_f64),
            (5123, true) => Some(65_535.0_f64),
            (5126, true) => {
                return Err(err(format!(
                    "glTF WEIGHTS_0 accessor {accessor_index} must not set normalized for FLOAT components"
                )));
            }
            (5121 | 5123, false) => {
                return Err(err(format!(
                    "glTF WEIGHTS_0 accessor {accessor_index} integer weights must set normalized=true"
                )));
            }
            (other, _) => {
                return Err(err(format!(
                    "glTF WEIGHTS_0 accessor {accessor_index} has unsupported componentType {other}; expected FLOAT normalized UNSIGNED_BYTE or UNSIGNED_SHORT"
                )));
            }
        };
        let view = &self.views[accessor.buffer_view];
        let buffer = &self.buffers[view.buffer];
        let base = view.offset + accessor.byte_offset;
        let mut out = Vec::with_capacity(accessor.count);
        for element in 0..accessor.count {
            let start = base + element * stride;
            let mut weights = [0.0_f64; 4];
            for (slot, weight) in weights.iter_mut().enumerate() {
                let offset = start + slot * component_size;
                let value = match accessor.component_type {
                    5126 => {
                        let bytes = [
                            buffer[offset],
                            buffer[offset + 1],
                            buffer[offset + 2],
                            buffer[offset + 3],
                        ];
                        f64::from(f32::from_le_bytes(bytes))
                    }
                    5121 => {
                        let raw = f64::from(buffer[offset]);
                        match normalize_kind {
                            Some(scale) => raw / scale,
                            None => raw,
                        }
                    }
                    5123 => {
                        let raw =
                            f64::from(u16::from_le_bytes([buffer[offset], buffer[offset + 1]]));
                        match normalize_kind {
                            Some(scale) => raw / scale,
                            None => raw,
                        }
                    }
                    _ => 0.0,
                };
                if !value.is_finite() || value < -1.0e-9 || value > 1.0 + 1.0e-9 {
                    return Err(err(format!(
                        "glTF WEIGHTS_0 accessor {accessor_index} weight must be finite and within [0, 1], found {value}"
                    )));
                }
                *weight = value;
            }
            out.push(weights);
        }
        Ok(out)
    }

    fn read_indices(&self, accessor_index: usize) -> Result<Vec<u32>, String> {
        let (_, component_size, stride, accessor) = self.accessor_layout(accessor_index)?;
        if accessor.normalized {
            return Err(err(format!(
                "glTF index accessor {accessor_index} must not be normalized"
            )));
        }
        if accessor.kind != "SCALAR" {
            return Err(err(format!(
                "glTF index accessor {accessor_index} must be SCALAR"
            )));
        }
        let view = &self.views[accessor.buffer_view];
        let buffer = &self.buffers[view.buffer];
        let base = view.offset + accessor.byte_offset;
        let mut out = Vec::with_capacity(accessor.count);
        for element in 0..accessor.count {
            let offset = base + element * stride;
            let value = match accessor.component_type {
                5121 => u32::from(buffer[offset]),
                5123 => u32::from(u16::from_le_bytes([buffer[offset], buffer[offset + 1]])),
                5125 => u32::from_le_bytes([
                    buffer[offset],
                    buffer[offset + 1],
                    buffer[offset + 2],
                    buffer[offset + 3],
                ]),
                other => {
                    return Err(err(format!(
                        "glTF index accessor {accessor_index} has unsupported componentType {other}"
                    )));
                }
            };
            out.push(value);
        }
        let _ = component_size;
        Ok(out)
    }

    fn load_image_for_texture(
        &self,
        texture_info: &Value,
        what: &str,
    ) -> Result<GltfImage, String> {
        let info = object(texture_info, what)?;
        if let Some(tex_coord) = info.get("texCoord") {
            if as_usize(tex_coord, &format!("{what}.texCoord"))? != 0 {
                return Err(err(format!(
                    "{what}.texCoord must be 0 (only TEXCOORD_0 is supported)"
                )));
            }
        }
        let index = as_usize(required(info, "index", what)?, &format!("{what}.index"))?;
        let source = *self
            .textures
            .get(index)
            .ok_or_else(|| err(format!("{what}.index {index} out of range")))?;
        self.images
            .get(source)
            .and_then(Clone::clone)
            .ok_or_else(|| err(format!("{what} image {source} is missing")))
    }

    fn parse_material(&mut self, index: Option<usize>) -> Result<GltfMaterial, String> {
        let mut material = GltfMaterial {
            base_color_factor: [1.0, 1.0, 1.0],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
        };
        let Some(index) = index else {
            return Ok(material);
        };
        let materials_value = self
            .root
            .get("materials")
            .ok_or_else(|| err("glTF mesh references material but `materials` is missing"))?;
        let materials = array(materials_value, "materials")?;
        let material_value = materials
            .get(index)
            .ok_or_else(|| err(format!("glTF material index {index} out of range")))?;
        let material_map = object(material_value, &format!("materials[{index}]"))?;
        if let Some(pbr) = material_map.get("pbrMetallicRoughness") {
            let pbr = object(pbr, "pbrMetallicRoughness")?;
            if let Some(factor) = pbr.get("baseColorFactor") {
                let values = array(factor, "baseColorFactor")?;
                if values.len() != 4 {
                    return Err(err("glTF baseColorFactor must have 4 components"));
                }
                let mut rgba = [0.0_f64; 4];
                for (slot, value) in rgba.iter_mut().enumerate() {
                    *value = as_f64(&values[slot], "baseColorFactor")?;
                    if !(0.0..=1.0).contains(value) {
                        return Err(err("glTF baseColorFactor components must be within [0, 1]"));
                    }
                }
                if (rgba[3] - 1.0).abs() > 1.0e-12 {
                    return Err(err(format!(
                        "glTF baseColorFactor alpha {} is unsupported (opaque materials only)",
                        rgba[3]
                    )));
                }
                material.base_color_factor = [rgba[0], rgba[1], rgba[2]];
            }
            if let Some(value) = pbr.get("metallicFactor") {
                material.metallic_factor = as_f64(value, "metallicFactor")?;
                if !(0.0..=1.0).contains(&material.metallic_factor) {
                    return Err(err("glTF metallicFactor must be within [0, 1]"));
                }
            }
            if let Some(value) = pbr.get("roughnessFactor") {
                material.roughness_factor = as_f64(value, "roughnessFactor")?;
                if !(0.0..=1.0).contains(&material.roughness_factor) {
                    return Err(err("glTF roughnessFactor must be within [0, 1]"));
                }
            }
            if let Some(value) = pbr.get("baseColorTexture") {
                material.base_color_texture =
                    Some(self.load_image_for_texture(value, "baseColorTexture")?);
            }
            if let Some(value) = pbr.get("metallicRoughnessTexture") {
                material.metallic_roughness_texture =
                    Some(self.load_image_for_texture(value, "metallicRoughnessTexture")?);
            }
        }
        if let Some(value) = material_map.get("normalTexture") {
            let info = object(value, "normalTexture")?;
            if let Some(scale) = info.get("scale") {
                material.normal_scale = as_f64(scale, "normalTexture.scale")?;
                if material.normal_scale < 0.0 {
                    return Err(err("glTF normalTexture.scale must be >= 0"));
                }
            }
            material.normal_texture = Some(self.load_image_for_texture(value, "normalTexture")?);
        }
        Ok(material)
    }

    fn load_model(&mut self) -> Result<GltfModel, String> {
        let meshes_value = self
            .root
            .get("meshes")
            .ok_or_else(|| err("glTF document is missing `meshes`"))?;
        let meshes_json = array(meshes_value, "meshes")?;
        if meshes_json.is_empty() {
            return Err(err("glTF document has no meshes"));
        }
        let parsed_meshes = self.parse_meshes(meshes_json)?;
        let (nodes, roots) = self.parse_nodes()?;
        for (index, node) in nodes.iter().enumerate() {
            if let Some(mesh_index) = node.mesh {
                let mesh = parsed_meshes.get(mesh_index).ok_or_else(|| {
                    err(format!(
                        "glTF nodes[{index}].mesh references out-of-range mesh {mesh_index}"
                    ))
                })?;
                if let Some(weights) = &node.weights {
                    if weights.len() != mesh.target_count {
                        return Err(err(format!(
                            "glTF nodes[{index}].weights has {} entries but mesh {mesh_index} has {} morph targets",
                            weights.len(),
                            mesh.target_count
                        )));
                    }
                }
            } else if node.weights.is_some() {
                return Err(err(format!(
                    "glTF nodes[{index}] defines `weights` without a mesh"
                )));
            }
        }
        let skins = self.parse_skins(nodes.len())?;
        for (index, node) in nodes.iter().enumerate() {
            if let Some(skin_index) = node.skin {
                if skin_index >= skins.len() {
                    return Err(err(format!(
                        "glTF nodes[{index}].skin references out-of-range skin {skin_index}"
                    )));
                }
                if node.mesh.is_none() {
                    return Err(err(format!(
                        "glTF nodes[{index}] defines `skin` without a mesh"
                    )));
                }
            }
        }
        let channels = self.parse_animations(&nodes, &parsed_meshes)?;
        let skin_nodes: Vec<usize> = nodes.iter().filter_map(|node| node.skin).collect();
        let mut rest_instances = collect_instances(&nodes, &roots)?;
        if rest_instances.is_empty() {
            rest_instances.push((
                InstanceRef {
                    node: None,
                    mesh: 0,
                },
                identity_matrix(),
            ));
        }
        validate_instances(&nodes, &skins, &parsed_meshes, &rest_instances)?;
        if !skins.is_empty() {
            let base_locals: Vec<[[f64; 4]; 4]> =
                nodes.iter().map(|node| node.base_matrix).collect();
            let base_worlds = compute_worlds(&nodes, &roots, &base_locals)?;
            for (skin_index, skin) in skins.iter().enumerate() {
                for &joint in &skin.joints {
                    if base_worlds.get(joint).and_then(|world| *world).is_none() {
                        return Err(err(format!(
                            "glTF skins[{skin_index}] joint node {joint} is not reachable from scene roots"
                        )));
                    }
                }
            }
        }
        let has_skin = !skins.is_empty()
            || !skin_nodes.is_empty()
            || parsed_meshes.iter().any(|mesh| {
                mesh.primitives
                    .iter()
                    .any(|primitive| primitive.joints.is_some())
            });
        let has_morph = parsed_meshes.iter().any(|mesh| mesh.target_count > 0)
            || nodes.iter().any(|node| node.weights.is_some());
        let has_animation = !channels.is_empty();
        let has_features = has_skin || has_morph || has_animation;

        let mut material_index: Option<Option<usize>> = None;
        let mut raw_triangles: Vec<(ObjTriangle, bool)> = Vec::new();
        let mut has_any_texcoords = true;
        for (instance, world) in &rest_instances {
            let mesh = parsed_meshes
                .get(instance.mesh)
                .ok_or_else(|| err(format!("glTF mesh index {} out of range", instance.mesh)))?;
            for (primitive_index, primitive) in mesh.primitives.iter().enumerate() {
                match material_index {
                    None => material_index = Some(primitive.material),
                    Some(existing) if existing == primitive.material => {}
                    Some(_) => {
                        return Err(err(
                            "glTF model uses multiple materials; only a single material is supported",
                        ));
                    }
                }
                let normal_matrix = inverse_transpose_3x3(world)
                    .ok_or_else(|| err("glTF node transform upper-left 3x3 block is singular"))?;
                let primitive_has_texcoords = primitive.texcoords.is_some();
                if !primitive_has_texcoords {
                    has_any_texcoords = false;
                }
                for tri in primitive.indices.chunks_exact(3) {
                    let mut positions_world = [[0.0_f64; 3]; 3];
                    let mut normals_world = [[0.0_f64; 3]; 3];
                    let mut uvs = [[0.0_f64; 2]; 3];
                    for (corner, &index) in tri.iter().enumerate() {
                        let index = index as usize;
                        let p = primitive.positions.get(index).copied().ok_or_else(|| {
                            err(format!(
                                "glTF index {index} out of range for {} vertices (primitive {primitive_index})",
                                primitive.positions.len()
                            ))
                        })?;
                        positions_world[corner] = transform_point(world, p);
                        let n = match &primitive.normals {
                            Some(normals) => {
                                let raw = normals.get(index).copied().ok_or_else(|| {
                                    err(format!(
                                        "glTF index {index} out of range for {} normals",
                                        normals.len()
                                    ))
                                })?;
                                transform_normal(&normal_matrix, raw)
                            }
                            None => [0.0, 0.0, 0.0],
                        };
                        normals_world[corner] = n;
                        if let Some(texcoords) = &primitive.texcoords {
                            if let Some(uv) = texcoords.get(index) {
                                uvs[corner] = *uv;
                            }
                        }
                    }
                    raw_triangles.push((
                        ObjTriangle {
                            positions: positions_world,
                            normals: normals_world,
                            texcoords: uvs,
                        },
                        primitive.normals.is_some(),
                    ));
                }
            }
        }
        if raw_triangles.is_empty() {
            return Err(err("glTF model contains no triangles"));
        }
        let triangles = finalize_triangles(raw_triangles)?;
        let material = self.parse_material(material_index.flatten())?;
        let instances: Vec<InstanceRef> = rest_instances
            .into_iter()
            .map(|(instance, _)| instance)
            .collect();
        let scene = if has_features {
            Some(Arc::new(SceneData {
                nodes,
                roots,
                meshes: parsed_meshes,
                skins,
                channels,
                instances,
            }))
        } else {
            None
        };
        Ok(GltfModel {
            mesh: Arc::new(ObjMesh {
                triangles,
                has_texcoords: has_any_texcoords,
            }),
            material,
            scene,
        })
    }

    fn parse_meshes(&self, meshes_json: &[Value]) -> Result<Vec<ParsedMesh>, String> {
        let mut out = Vec::with_capacity(meshes_json.len());
        for (mesh_index, mesh_value) in meshes_json.iter().enumerate() {
            let mesh_map = object(mesh_value, &format!("meshes[{mesh_index}]"))?;
            let primitives = array(
                required(mesh_map, "primitives", &format!("meshes[{mesh_index}]"))?,
                "mesh.primitives",
            )?;
            if primitives.is_empty() {
                return Err(err(format!("glTF meshes[{mesh_index}] has no primitives")));
            }
            let mut parsed = Vec::with_capacity(primitives.len());
            for (primitive_index, primitive_value) in primitives.iter().enumerate() {
                let what = format!("meshes[{mesh_index}].primitives[{primitive_index}]");
                parsed.push(self.parse_primitive(primitive_value, &what)?);
            }
            let target_count = parsed[0].targets.len();
            for (primitive_index, primitive) in parsed.iter().enumerate() {
                if primitive.targets.len() != target_count {
                    return Err(err(format!(
                        "glTF meshes[{mesh_index}].primitives[{primitive_index}] has {} morph targets, expected {target_count}",
                        primitive.targets.len()
                    )));
                }
            }
            let weights = match mesh_map.get("weights") {
                Some(Value::Null) | None => Vec::new(),
                Some(value) => {
                    let list = array(value, "mesh.weights")?;
                    let mut weights = Vec::with_capacity(list.len());
                    for entry in list {
                        weights.push(as_f64(entry, "mesh.weights")?);
                    }
                    if weights.len() != target_count {
                        return Err(err(format!(
                            "glTF meshes[{mesh_index}].weights has {} entries but the mesh has {target_count} morph targets",
                            weights.len()
                        )));
                    }
                    weights
                }
            };
            out.push(ParsedMesh {
                primitives: parsed,
                weights,
                target_count,
            });
        }
        Ok(out)
    }

    fn parse_primitive(
        &self,
        primitive_value: &Value,
        what: &str,
    ) -> Result<ParsedPrimitive, String> {
        let primitive = object(primitive_value, what)?;
        if let Some(mode) = primitive.get("mode") {
            let mode = as_usize(mode, &format!("{what}.mode"))?;
            if mode != 4 {
                return Err(err(format!(
                    "glTF {what}.mode {mode} is unsupported (only TRIANGLES = 4)"
                )));
            }
        }
        let material = match primitive.get("material") {
            Some(value) => Some(as_usize(value, &format!("{what}.material"))?),
            None => None,
        };
        let attributes = object(
            required(primitive, "attributes", what)?,
            &format!("{what}.attributes"),
        )?;
        let position_index = as_usize(
            required(attributes, "POSITION", &format!("{what}.attributes"))?,
            &format!("{what}.attributes.POSITION"),
        )?;
        let positions = self.read_vec3_f32(position_index)?;
        let normals = match attributes.get("NORMAL") {
            Some(value) => {
                Some(self.read_vec3_f32(as_usize(value, &format!("{what}.attributes.NORMAL"))?)?)
            }
            None => None,
        };
        let texcoords = match attributes.get("TEXCOORD_0") {
            Some(value) => Some(
                self.read_vec2_f32(as_usize(value, &format!("{what}.attributes.TEXCOORD_0"))?)?,
            ),
            None => None,
        };
        if let Some(normals) = &normals {
            if normals.len() != positions.len() {
                return Err(err(format!(
                    "glTF {what} NORMAL count does not match POSITION count"
                )));
            }
        }
        if let Some(texcoords) = &texcoords {
            if texcoords.len() != positions.len() {
                return Err(err(format!(
                    "glTF {what} TEXCOORD_0 count does not match POSITION count"
                )));
            }
        }
        let (joints, skin_weights) = match (attributes.get("JOINTS_0"), attributes.get("WEIGHTS_0"))
        {
            (Some(joints_value), Some(weights_value)) => {
                let joints_index = as_usize(joints_value, &format!("{what}.attributes.JOINTS_0"))?;
                let weights_index =
                    as_usize(weights_value, &format!("{what}.attributes.WEIGHTS_0"))?;
                let joints = self.read_joints_accessor(joints_index)?;
                let weights = self.read_weights_accessor(weights_index)?;
                if joints.len() != positions.len() || weights.len() != positions.len() {
                    return Err(err(format!(
                        "glTF {what} JOINTS_0/WEIGHTS_0 counts must match POSITION count {}",
                        positions.len()
                    )));
                }
                (Some(joints), Some(weights))
            }
            (Some(_), None) => {
                return Err(err(format!(
                    "glTF {what} defines JOINTS_0 without WEIGHTS_0"
                )));
            }
            (None, Some(_)) => {
                return Err(err(format!(
                    "glTF {what} defines WEIGHTS_0 without JOINTS_0"
                )));
            }
            (None, None) => (None, None),
        };
        let mut targets = Vec::new();
        if let Some(targets_value) = primitive.get("targets") {
            let list = array(targets_value, &format!("{what}.targets"))?;
            for (target_index, target_value) in list.iter().enumerate() {
                let target = object(target_value, &format!("{what}.targets[{target_index}]"))?;
                let mut position_delta: Option<Vec<[f64; 3]>> = None;
                let mut normal_delta: Option<Vec<[f64; 3]>> = None;
                for (key, value) in target {
                    match key.as_str() {
                        "POSITION" => {
                            let index = as_usize(
                                value,
                                &format!("{what}.targets[{target_index}].POSITION"),
                            )?;
                            let deltas = self.read_vec3_f32(index)?;
                            if deltas.len() != positions.len() {
                                return Err(err(format!(
                                    "glTF {what}.targets[{target_index}].POSITION count {} does not match POSITION count {}",
                                    deltas.len(),
                                    positions.len()
                                )));
                            }
                            position_delta = Some(deltas);
                        }
                        "NORMAL" => {
                            let index =
                                as_usize(value, &format!("{what}.targets[{target_index}].NORMAL"))?;
                            let deltas = self.read_vec3_f32(index)?;
                            if deltas.len() != positions.len() {
                                return Err(err(format!(
                                    "glTF {what}.targets[{target_index}].NORMAL count {} does not match POSITION count {}",
                                    deltas.len(),
                                    positions.len()
                                )));
                            }
                            if normals.is_none() {
                                return Err(err(format!(
                                    "glTF {what}.targets[{target_index}] defines a NORMAL delta without a base NORMAL attribute"
                                )));
                            }
                            normal_delta = Some(deltas);
                        }
                        other => {
                            return Err(err(format!(
                                "glTF {what}.targets[{target_index}] uses unsupported morph target attribute `{other}` (supported: POSITION, NORMAL)"
                            )));
                        }
                    }
                }
                if position_delta.is_none() && normal_delta.is_none() {
                    return Err(err(format!(
                        "glTF {what}.targets[{target_index}] must define POSITION and/or NORMAL"
                    )));
                }
                targets.push(MorphTarget {
                    positions: position_delta,
                    normals: normal_delta,
                });
            }
        }
        let indices = match primitive.get("indices") {
            Some(value) => {
                let index_accessor = as_usize(value, &format!("{what}.indices"))?;
                self.read_indices(index_accessor)?
            }
            None => {
                if positions.len() % 3 != 0 {
                    return Err(err(format!(
                        "glTF {what} non-indexed vertex count must be a multiple of 3"
                    )));
                }
                (0..positions.len() as u32).collect()
            }
        };
        if indices.len() % 3 != 0 {
            return Err(err(format!(
                "glTF {what} index count must be a multiple of 3"
            )));
        }
        for &index in &indices {
            if index as usize >= positions.len() {
                return Err(err(format!(
                    "glTF index {index} out of range for {} vertices",
                    positions.len()
                )));
            }
        }
        Ok(ParsedPrimitive {
            positions,
            normals,
            texcoords,
            joints,
            weights: skin_weights,
            targets,
            indices,
            material,
        })
    }

    fn parse_nodes(&self) -> Result<(Vec<NodeData>, Vec<usize>), String> {
        let Some(nodes_value) = self.root.get("nodes") else {
            return Ok((Vec::new(), Vec::new()));
        };
        let nodes_json = array(nodes_value, "nodes")?;
        let mut nodes = Vec::with_capacity(nodes_json.len());
        for (index, node_value) in nodes_json.iter().enumerate() {
            let node = object(node_value, &format!("nodes[{index}]"))?;
            let has_matrix = node.get("matrix").is_some();
            let base_matrix = parse_node_transform(node)?;
            let (translation, rotation, scale) = if has_matrix {
                ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
            } else {
                parse_node_trs_fields(node)?
            };
            let children = match node.get("children") {
                Some(value) => {
                    let list = array(value, "node.children")?;
                    let mut children = Vec::with_capacity(list.len());
                    for child in list {
                        let child_index = as_usize(child, "node.children")?;
                        if child_index >= nodes_json.len() {
                            return Err(err(format!(
                                "glTF nodes[{index}].children references out-of-range node {child_index}"
                            )));
                        }
                        children.push(child_index);
                    }
                    children
                }
                None => Vec::new(),
            };
            let mesh = match node.get("mesh") {
                Some(value) => Some(as_usize(value, "node.mesh")?),
                None => None,
            };
            let skin = match node.get("skin") {
                Some(value) => Some(as_usize(value, "node.skin")?),
                None => None,
            };
            let weights = match node.get("weights") {
                Some(Value::Null) | None => None,
                Some(value) => {
                    let list = array(value, "node.weights")?;
                    let mut weights = Vec::with_capacity(list.len());
                    for entry in list {
                        weights.push(as_f64(entry, "node.weights")?);
                    }
                    Some(weights)
                }
            };
            nodes.push(NodeData {
                base_matrix,
                translation,
                rotation,
                scale,
                has_matrix,
                mesh,
                skin,
                children,
                weights,
            });
        }
        let mut children_set = BTreeSet::new();
        for node in &nodes {
            for child in &node.children {
                children_set.insert(*child);
            }
        }
        let mut roots = Vec::new();
        if let Some(scenes_value) = self.root.get("scenes") {
            let scenes = array(scenes_value, "scenes")?;
            let scene_index = match self.root.get("scene") {
                Some(value) => as_usize(value, "scene")?,
                None => 0,
            };
            let scene = scenes
                .get(scene_index)
                .ok_or_else(|| err(format!("glTF scene index {scene_index} out of range")))?;
            let scene = object(scene, "scene")?;
            if let Some(list) = scene.get("nodes") {
                for root in array(list, "scene.nodes")? {
                    roots.push(as_usize(root, "scene.nodes")?);
                }
            }
        } else {
            for index in 0..nodes.len() {
                if !children_set.contains(&index) {
                    roots.push(index);
                }
            }
        }
        Ok((nodes, roots))
    }

    fn parse_skins(&self, node_count: usize) -> Result<Vec<SkinData>, String> {
        let Some(skins_value) = self.root.get("skins") else {
            return Ok(Vec::new());
        };
        let skins_json = array(skins_value, "skins")?;
        let mut out = Vec::with_capacity(skins_json.len());
        for (index, skin_value) in skins_json.iter().enumerate() {
            let skin = object(skin_value, &format!("skins[{index}]"))?;
            let joints_value = array(
                required(skin, "joints", &format!("skins[{index}]"))?,
                "skin.joints",
            )?;
            if joints_value.is_empty() {
                return Err(err(format!(
                    "glTF skins[{index}] must contain at least one joint"
                )));
            }
            let mut joints = Vec::with_capacity(joints_value.len());
            for joint in joints_value {
                let joint_node = as_usize(joint, "skin.joints")?;
                if joint_node >= node_count {
                    return Err(err(format!(
                        "glTF skins[{index}].joints references out-of-range node {joint_node}"
                    )));
                }
                joints.push(joint_node);
            }
            if let Some(skeleton) = skin.get("skeleton") {
                let skeleton_node = as_usize(skeleton, &format!("skins[{index}].skeleton"))?;
                if skeleton_node >= node_count {
                    return Err(err(format!(
                        "glTF skins[{index}].skeleton references out-of-range node {skeleton_node}"
                    )));
                }
            }
            let inverse_bind = match skin.get("inverseBindMatrices") {
                Some(Value::Null) | None => vec![identity_matrix(); joints.len()],
                Some(value) => {
                    let accessor_index =
                        as_usize(value, &format!("skins[{index}].inverseBindMatrices"))?;
                    let matrices = self.read_mat4_accessor(accessor_index)?;
                    if matrices.len() != joints.len() {
                        return Err(err(format!(
                            "glTF skins[{index}].inverseBindMatrices count {} does not match joint count {}",
                            matrices.len(),
                            joints.len()
                        )));
                    }
                    matrices
                }
            };
            out.push(SkinData {
                joints,
                inverse_bind,
            });
        }
        Ok(out)
    }

    fn parse_animations(
        &self,
        nodes: &[NodeData],
        meshes: &[ParsedMesh],
    ) -> Result<Vec<AnimationChannel>, String> {
        let Some(animations_value) = self.root.get("animations") else {
            return Ok(Vec::new());
        };
        let animations = array(animations_value, "animations")?;
        let mut out = Vec::new();
        let mut seen_targets = BTreeSet::new();
        for (animation_index, animation_value) in animations.iter().enumerate() {
            let animation = object(animation_value, &format!("animations[{animation_index}]"))?;
            let samplers_json = array(
                required(
                    animation,
                    "samplers",
                    &format!("animations[{animation_index}]"),
                )?,
                "animation.samplers",
            )?;
            let mut samplers = Vec::with_capacity(samplers_json.len());
            for (sampler_index, sampler_value) in samplers_json.iter().enumerate() {
                let what = format!("animations[{animation_index}].samplers[{sampler_index}]");
                let sampler = object(sampler_value, &what)?;
                let input = as_usize(required(sampler, "input", &what)?, &format!("{what}.input"))?;
                let output = as_usize(
                    required(sampler, "output", &what)?,
                    &format!("{what}.output"),
                )?;
                let interpolation = match sampler.get("interpolation") {
                    Some(Value::Null) | None => Interpolation::Linear,
                    Some(Value::String(text)) if text == "LINEAR" => Interpolation::Linear,
                    Some(Value::String(text)) if text == "STEP" => Interpolation::Step,
                    Some(Value::String(text)) => {
                        return Err(err(format!(
                            "glTF {what} uses unsupported interpolation `{text}`; supported interpolations are LINEAR and STEP"
                        )));
                    }
                    Some(_) => {
                        return Err(err(format!("glTF {what}.interpolation must be a string")));
                    }
                };
                samplers.push((input, output, interpolation));
            }
            let channels_json = array(
                required(
                    animation,
                    "channels",
                    &format!("animations[{animation_index}]"),
                )?,
                "animation.channels",
            )?;
            for (channel_index, channel_value) in channels_json.iter().enumerate() {
                let what = format!("animations[{animation_index}].channels[{channel_index}]");
                let channel = object(channel_value, &what)?;
                let sampler_index = as_usize(
                    required(channel, "sampler", &what)?,
                    &format!("{what}.sampler"),
                )?;
                let (input_index, output_index, interpolation) =
                    samplers.get(sampler_index).copied().ok_or_else(|| {
                        err(format!("glTF {what}.sampler {sampler_index} out of range"))
                    })?;
                let target = object(
                    required(channel, "target", &what)?,
                    &format!("{what}.target"),
                )?;
                let node_value = target.get("node").ok_or_else(|| {
                    err(format!(
                        "glTF {what}.target is missing `node` (KHR_animation_pointer is unsupported)"
                    ))
                })?;
                let node = as_usize(node_value, &format!("{what}.target.node"))?;
                if node >= nodes.len() {
                    return Err(err(format!("glTF {what}.target.node {node} out of range")));
                }
                let path_text = required(target, "path", &format!("{what}.target"))?
                    .as_str()
                    .ok_or_else(|| err(format!("glTF {what}.target.path must be a string")))?;
                let path = match path_text {
                    "translation" => AnimatedPath::Translation,
                    "rotation" => AnimatedPath::Rotation,
                    "scale" => AnimatedPath::Scale,
                    "weights" => AnimatedPath::Weights,
                    other => {
                        return Err(err(format!(
                            "glTF {what}.target.path `{other}` is unsupported; supported paths are translation, rotation, scale, weights"
                        )));
                    }
                };
                let path_code = match path {
                    AnimatedPath::Translation => 0_u8,
                    AnimatedPath::Rotation => 1_u8,
                    AnimatedPath::Scale => 2_u8,
                    AnimatedPath::Weights => 3_u8,
                };
                if !seen_targets.insert((node, path_code)) {
                    return Err(err(format!(
                        "multiple glTF animation channels target node {node} path `{path_text}`"
                    )));
                }
                if path != AnimatedPath::Weights && nodes[node].has_matrix {
                    return Err(err(format!(
                        "glTF {what} animates node {node} ({path_text}) which uses `matrix`; animate TRS nodes instead"
                    )));
                }
                let time_rows = self.read_float_accessor(input_index, "SCALAR")?;
                let mut times = Vec::with_capacity(time_rows.len());
                for (key_index, row) in time_rows.iter().enumerate() {
                    let time = row[0];
                    if time < 0.0 {
                        return Err(err(format!(
                            "glTF {what} input time {time} at key {key_index} must be >= 0"
                        )));
                    }
                    if let Some(previous) = times.last() {
                        if time <= *previous {
                            return Err(err(format!(
                                "glTF {what} input times must be strictly increasing (key {key_index}: {time} <= {previous})"
                            )));
                        }
                    }
                    times.push(time);
                }
                let values = match path {
                    AnimatedPath::Translation | AnimatedPath::Scale => {
                        let rows = self.read_float_accessor(output_index, "VEC3")?;
                        if rows.len() != times.len() {
                            return Err(err(format!(
                                "glTF {what} output count {} does not match input count {}",
                                rows.len(),
                                times.len()
                            )));
                        }
                        rows
                    }
                    AnimatedPath::Rotation => {
                        let rows = self.read_float_accessor(output_index, "VEC4")?;
                        if rows.len() != times.len() {
                            return Err(err(format!(
                                "glTF {what} rotation output count {} does not match input count {}",
                                rows.len(),
                                times.len()
                            )));
                        }
                        for (key_index, row) in rows.iter().enumerate() {
                            if quat_normalize([row[0], row[1], row[2], row[3]]).is_none() {
                                return Err(err(format!(
                                    "glTF {what} rotation key {key_index} is a degenerate quaternion"
                                )));
                            }
                        }
                        rows
                    }
                    AnimatedPath::Weights => {
                        let mesh_index = nodes[node].mesh.ok_or_else(|| {
                            err(format!(
                                "glTF {what} weights animation targets node {node} which has no mesh"
                            ))
                        })?;
                        let target_count = meshes
                            .get(mesh_index)
                            .ok_or_else(|| {
                                err(format!(
                                    "glTF node {node} mesh index {mesh_index} out of range"
                                ))
                            })?
                            .target_count;
                        if target_count == 0 {
                            return Err(err(format!(
                                "glTF {what} weights animation targets node {node} whose mesh has no morph targets"
                            )));
                        }
                        let rows = self.read_float_accessor(output_index, "SCALAR")?;
                        let expected = times
                            .len()
                            .checked_mul(target_count)
                            .ok_or_else(|| err("glTF weights animation output count overflow"))?;
                        if rows.len() != expected {
                            return Err(err(format!(
                                "glTF {what} weights output count {} does not equal keys ({}) * morph targets ({target_count}) = {expected}",
                                rows.len(),
                                times.len()
                            )));
                        }
                        let mut grouped = Vec::with_capacity(times.len());
                        for chunk in rows.chunks_exact(target_count) {
                            let mut weights = Vec::with_capacity(target_count);
                            for row in chunk {
                                weights.push(row[0]);
                            }
                            grouped.push(weights);
                        }
                        grouped
                    }
                };
                out.push(AnimationChannel {
                    node,
                    path,
                    keyframes: KeyframeChannel {
                        times,
                        values,
                        interpolation,
                    },
                });
            }
        }
        Ok(out)
    }
}

impl KeyframeChannel {
    fn endpoint(&self, index: usize, path: AnimatedPath) -> Result<Vec<f64>, String> {
        let values = self
            .values
            .get(index)
            .ok_or_else(|| err(format!("glTF animation key {index} is missing values")))?;
        if path == AnimatedPath::Rotation {
            if values.len() != 4 {
                return Err(err(format!(
                    "glTF rotation animation values must have 4 components, found {}",
                    values.len()
                )));
            }
            let q =
                quat_normalize([values[0], values[1], values[2], values[3]]).ok_or_else(|| {
                    err(format!(
                        "glTF animation rotation key {index} is a degenerate quaternion"
                    ))
                })?;
            return Ok(vec![q[0], q[1], q[2], q[3]]);
        }
        Ok(values.clone())
    }

    fn sample(&self, time: f64, path: AnimatedPath) -> Result<Vec<f64>, String> {
        if self.times.is_empty() {
            return Err(err("glTF animation sampler has no keyframes"));
        }
        let last = self.times.len() - 1;
        if time <= self.times[0] {
            return self.endpoint(0, path);
        }
        if time >= self.times[last] {
            return self.endpoint(last, path);
        }
        let mut lo = 0_usize;
        while lo + 1 < self.times.len() && self.times[lo + 1] <= time {
            lo += 1;
        }
        if lo >= last {
            return self.endpoint(last, path);
        }
        let lo_time = self.times[lo];
        let hi_time = self.times[lo + 1];
        let span = hi_time - lo_time;
        if !span.is_finite() || span <= 0.0 {
            return Err(err(format!(
                "glTF animation key interval must be strictly increasing, found {lo_time}..{hi_time}"
            )));
        }
        let t = (time - lo_time) / span;
        match self.interpolation {
            Interpolation::Step => self.endpoint(lo, path),
            Interpolation::Linear => {
                if path == AnimatedPath::Rotation {
                    let a = self
                        .values
                        .get(lo)
                        .ok_or_else(|| err(format!("glTF rotation key {lo} is missing values")))?;
                    let b = self.values.get(lo + 1).ok_or_else(|| {
                        err(format!("glTF rotation key {} is missing values", lo + 1))
                    })?;
                    if a.len() != 4 || b.len() != 4 {
                        return Err(err("glTF rotation animation values must have 4 components"));
                    }
                    let q = quat_slerp([a[0], a[1], a[2], a[3]], [b[0], b[1], b[2], b[3]], t)?;
                    Ok(vec![q[0], q[1], q[2], q[3]])
                } else {
                    let a = self
                        .values
                        .get(lo)
                        .ok_or_else(|| err(format!("glTF animation key {lo} is missing values")))?;
                    let b = self.values.get(lo + 1).ok_or_else(|| {
                        err(format!("glTF animation key {} is missing values", lo + 1))
                    })?;
                    if a.len() != b.len() {
                        return Err(err(
                            "glTF animation key outputs have inconsistent component counts",
                        ));
                    }
                    let mut out = Vec::with_capacity(a.len());
                    for component in 0..a.len() {
                        out.push(a[component] + (b[component] - a[component]) * t);
                    }
                    Ok(out)
                }
            }
        }
    }
}

impl SceneData {
    fn evaluate(&self, time: f64) -> Result<ObjMesh, String> {
        let node_count = self.nodes.len();
        let mut translations: Vec<Option<[f64; 3]>> = vec![None; node_count];
        let mut rotations: Vec<Option<[f64; 4]>> = vec![None; node_count];
        let mut scales: Vec<Option<[f64; 3]>> = vec![None; node_count];
        let mut weight_overrides: Vec<Option<Vec<f64>>> = vec![None; node_count];
        for channel in &self.channels {
            let values = channel.keyframes.sample(time, channel.path)?;
            match channel.path {
                AnimatedPath::Translation => {
                    if values.len() != 3 {
                        return Err(err(format!(
                            "glTF translation animation produced {} components, expected 3",
                            values.len()
                        )));
                    }
                    translations[channel.node] = Some([values[0], values[1], values[2]]);
                }
                AnimatedPath::Rotation => {
                    if values.len() != 4 {
                        return Err(err(format!(
                            "glTF rotation animation produced {} components, expected 4",
                            values.len()
                        )));
                    }
                    let q = quat_normalize([values[0], values[1], values[2], values[3]])
                        .ok_or_else(|| {
                            err(format!(
                                "glTF rotation animation for node {} produced a degenerate quaternion",
                                channel.node
                            ))
                        })?;
                    rotations[channel.node] = Some(q);
                }
                AnimatedPath::Scale => {
                    if values.len() != 3 {
                        return Err(err(format!(
                            "glTF scale animation produced {} components, expected 3",
                            values.len()
                        )));
                    }
                    scales[channel.node] = Some([values[0], values[1], values[2]]);
                }
                AnimatedPath::Weights => {
                    weight_overrides[channel.node] = Some(values);
                }
            }
        }
        let mut locals = Vec::with_capacity(node_count);
        for (index, node) in self.nodes.iter().enumerate() {
            if node.has_matrix {
                locals.push(node.base_matrix);
            } else {
                let translation = translations[index].unwrap_or(node.translation);
                let rotation = rotations[index].unwrap_or(node.rotation);
                let scale = scales[index].unwrap_or(node.scale);
                locals.push(compose_trs(translation, rotation, scale)?);
            }
        }
        let worlds = compute_worlds(&self.nodes, &self.roots, &locals)?;

        let mut raw_triangles: Vec<(ObjTriangle, bool)> = Vec::new();
        let mut has_any_texcoords = true;
        for instance in &self.instances {
            let mesh = self
                .meshes
                .get(instance.mesh)
                .ok_or_else(|| err(format!("glTF mesh index {} out of range", instance.mesh)))?;
            let node_data =
                match instance.node {
                    Some(node_index) => Some(self.nodes.get(node_index).ok_or_else(|| {
                        err(format!("glTF node index {node_index} out of range"))
                    })?),
                    None => None,
                };
            let skin_index = node_data.and_then(|node| node.skin);
            let node_world =
                match instance.node {
                    Some(node_index) => worlds
                        .get(node_index)
                        .and_then(|world| *world)
                        .ok_or_else(|| {
                            err(format!(
                                "glTF mesh node {node_index} is not reachable from scene roots"
                            ))
                        })?,
                    None => identity_matrix(),
                };
            let base_weights: Vec<f64> = if mesh.target_count == 0 {
                Vec::new()
            } else if let Some(node_index) = instance.node {
                if let Some(weights) = &weight_overrides[node_index] {
                    weights.clone()
                } else if let Some(node) = node_data {
                    if let Some(weights) = &node.weights {
                        weights.clone()
                    } else if !mesh.weights.is_empty() {
                        mesh.weights.clone()
                    } else {
                        vec![0.0; mesh.target_count]
                    }
                } else {
                    vec![0.0; mesh.target_count]
                }
            } else if !mesh.weights.is_empty() {
                mesh.weights.clone()
            } else {
                vec![0.0; mesh.target_count]
            };
            if base_weights.len() != mesh.target_count {
                return Err(err(format!(
                    "glTF morph weights count {} does not match {} morph targets",
                    base_weights.len(),
                    mesh.target_count
                )));
            }
            let joint_matrices: Option<Vec<[[f64; 4]; 4]>> = match skin_index {
                Some(skin_idx) => {
                    let skin = self
                        .skins
                        .get(skin_idx)
                        .ok_or_else(|| err(format!("glTF skin index {skin_idx} out of range")))?;
                    let mut matrices = Vec::with_capacity(skin.joints.len());
                    for (joint_slot, &joint_node) in skin.joints.iter().enumerate() {
                        let joint_world = worlds
                            .get(joint_node)
                            .and_then(|world| *world)
                            .ok_or_else(|| {
                                err(format!(
                                    "glTF skin joint node {joint_node} is not reachable from scene roots"
                                ))
                            })?;
                        let inverse_bind = skin.inverse_bind.get(joint_slot).copied().ok_or_else(
                            || {
                                err(format!(
                                    "glTF skin {skin_idx} is missing inverse bind matrix {joint_slot}"
                                ))
                            },
                        )?;
                        matrices.push(mat4_mul(joint_world, inverse_bind));
                    }
                    Some(matrices)
                }
                None => None,
            };
            let normal_matrix = inverse_transpose_3x3(&node_world)
                .ok_or_else(|| err("glTF node transform upper-left 3x3 block is singular"))?;
            for primitive in &mesh.primitives {
                let primitive_has_texcoords = primitive.texcoords.is_some();
                if !primitive_has_texcoords {
                    has_any_texcoords = false;
                }
                let has_normals = primitive.normals.is_some();
                let vertex_count = primitive.positions.len();
                let mut morphed_positions = Vec::with_capacity(vertex_count);
                for vertex in 0..vertex_count {
                    let base = primitive.positions[vertex];
                    let position = if base_weights.is_empty() {
                        base
                    } else {
                        let mut deltas = Vec::with_capacity(primitive.targets.len());
                        for target in &primitive.targets {
                            let delta = match &target.positions {
                                Some(values) => values.get(vertex).copied().ok_or_else(|| {
                                    err(format!(
                                        "glTF morph target POSITION delta missing vertex {vertex}"
                                    ))
                                })?,
                                None => [0.0, 0.0, 0.0],
                            };
                            deltas.push(delta);
                        }
                        apply_morph_weights(base, &deltas, &base_weights)?
                    };
                    morphed_positions.push(position);
                }
                let morphed_normals: Option<Vec<[f64; 3]>> = match &primitive.normals {
                    Some(normals) => {
                        let mut out = Vec::with_capacity(normals.len());
                        for (vertex, &base) in normals.iter().enumerate() {
                            let normal = if base_weights.is_empty()
                                || primitive
                                    .targets
                                    .iter()
                                    .all(|target| target.normals.is_none())
                            {
                                base
                            } else {
                                let mut deltas = Vec::with_capacity(primitive.targets.len());
                                for target in &primitive.targets {
                                    let delta = match &target.normals {
                                        Some(values) => {
                                            values.get(vertex).copied().ok_or_else(|| {
                                                err(format!(
                                                    "glTF morph target NORMAL delta missing vertex {vertex}"
                                                ))
                                            })?
                                        }
                                        None => [0.0, 0.0, 0.0],
                                    };
                                    deltas.push(delta);
                                }
                                apply_morph_weights(base, &deltas, &base_weights)?
                            };
                            out.push(normal);
                        }
                        Some(out)
                    }
                    None => None,
                };
                let mut world_positions = Vec::with_capacity(vertex_count);
                let mut world_normals: Option<Vec<[f64; 3]>> = morphed_normals
                    .as_ref()
                    .map(|normals| Vec::with_capacity(normals.len()));
                match (
                    &joint_matrices,
                    primitive.joints.as_ref(),
                    primitive.weights.as_ref(),
                ) {
                    (Some(matrices), Some(joints), Some(weights)) => {
                        for vertex in 0..vertex_count {
                            let joint = joints.get(vertex).copied().ok_or_else(|| {
                                err(format!(
                                    "glTF JOINTS_0 missing vertex {vertex} of {vertex_count}"
                                ))
                            })?;
                            let weight = weights.get(vertex).copied().ok_or_else(|| {
                                err(format!(
                                    "glTF WEIGHTS_0 missing vertex {vertex} of {vertex_count}"
                                ))
                            })?;
                            let position =
                                lbs_position(morphed_positions[vertex], joint, weight, matrices)?;
                            world_positions.push(position);
                            if let (Some(source), Some(target)) =
                                (morphed_normals.as_ref(), world_normals.as_mut())
                            {
                                let normal = lbs_normal(source[vertex], joint, weight, matrices)?;
                                target.push(normal);
                            }
                        }
                    }
                    (None, None, None) => {
                        for vertex in 0..vertex_count {
                            world_positions
                                .push(transform_point(&node_world, morphed_positions[vertex]));
                            if let (Some(source), Some(target)) =
                                (morphed_normals.as_ref(), world_normals.as_mut())
                            {
                                target.push(transform_normal(&normal_matrix, source[vertex]));
                            }
                        }
                    }
                    _ => {
                        return Err(err(
                            "glTF skinning attributes are inconsistent with the node skin",
                        ));
                    }
                }
                for tri in primitive.indices.chunks_exact(3) {
                    let mut positions_world = [[0.0_f64; 3]; 3];
                    let mut normals_world = [[0.0_f64; 3]; 3];
                    let mut uvs = [[0.0_f64; 2]; 3];
                    for (corner, &index) in tri.iter().enumerate() {
                        let index = index as usize;
                        positions_world[corner] =
                            world_positions.get(index).copied().ok_or_else(|| {
                                err(format!(
                                    "glTF index {index} out of range for {vertex_count} vertices"
                                ))
                            })?;
                        if let Some(normals) = &world_normals {
                            normals_world[corner] =
                                normals.get(index).copied().ok_or_else(|| {
                                    err(format!(
                                        "glTF index {index} out of range for {} normals",
                                        normals.len()
                                    ))
                                })?;
                        }
                        if let Some(texcoords) = &primitive.texcoords {
                            uvs[corner] = texcoords.get(index).copied().ok_or_else(|| {
                                err(format!(
                                    "glTF index {index} out of range for {} texcoords",
                                    texcoords.len()
                                ))
                            })?;
                        }
                    }
                    raw_triangles.push((
                        ObjTriangle {
                            positions: positions_world,
                            normals: normals_world,
                            texcoords: uvs,
                        },
                        has_normals,
                    ));
                }
            }
        }
        if raw_triangles.is_empty() {
            return Err(err("glTF model contains no triangles"));
        }
        let triangles = finalize_triangles(raw_triangles)?;
        Ok(ObjMesh {
            triangles,
            has_texcoords: has_any_texcoords,
        })
    }
}

fn identity_matrix() -> [[f64; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn validate_instances(
    nodes: &[NodeData],
    skins: &[SkinData],
    meshes: &[ParsedMesh],
    instances: &[(InstanceRef, [[f64; 4]; 4])],
) -> Result<(), String> {
    for (instance, _) in instances {
        let mesh = meshes
            .get(instance.mesh)
            .ok_or_else(|| err(format!("glTF mesh index {} out of range", instance.mesh)))?;
        let skin_index = match instance.node {
            Some(node_index) => {
                nodes
                    .get(node_index)
                    .ok_or_else(|| err(format!("glTF node index {node_index} out of range")))?
                    .skin
            }
            None => None,
        };
        for (primitive_index, primitive) in mesh.primitives.iter().enumerate() {
            match (
                skin_index,
                primitive.joints.is_some(),
                primitive.weights.is_some(),
            ) {
                (Some(skin_idx), true, true) => {
                    let skin = skins
                        .get(skin_idx)
                        .ok_or_else(|| err(format!("glTF skin index {skin_idx} out of range")))?;
                    let joints = primitive.joints.as_ref().ok_or_else(|| {
                        err("glTF primitive JOINTS_0 accessor missing".to_string())
                    })?;
                    let weights = primitive.weights.as_ref().ok_or_else(|| {
                        err("glTF primitive WEIGHTS_0 accessor missing".to_string())
                    })?;
                    for (vertex, joint_row) in joints.iter().enumerate() {
                        let weight_row = weights.get(vertex).copied().ok_or_else(|| {
                            err(format!(
                                "glTF WEIGHTS_0 missing vertex {vertex} of primitive {primitive_index}"
                            ))
                        })?;
                        let total: f64 = weight_row.iter().sum();
                        if !total.is_finite() || total <= 1.0e-12 {
                            return Err(err(format!(
                                "glTF primitive {primitive_index} vertex {vertex} skin weights must sum to > 0, found {total}"
                            )));
                        }
                        for &joint in joint_row {
                            if joint as usize >= skin.joints.len() {
                                return Err(err(format!(
                                    "glTF JOINTS_0 index {joint} out of range for skin with {} joints",
                                    skin.joints.len()
                                )));
                            }
                        }
                    }
                }
                (Some(_), _, _) => {
                    return Err(err(format!(
                        "glTF skinned node has primitive {primitive_index} without JOINTS_0/WEIGHTS_0"
                    )));
                }
                (None, true, _) | (None, _, true) => {
                    return Err(err(format!(
                        "glTF primitive {primitive_index} defines JOINTS_0/WEIGHTS_0 but its node has no skin"
                    )));
                }
                (None, false, false) => {}
            }
        }
    }
    Ok(())
}

type InstanceTransform = (InstanceRef, [[f64; 4]; 4]);

fn collect_instances(
    nodes: &[NodeData],
    roots: &[usize],
) -> Result<Vec<InstanceTransform>, String> {
    fn visit(
        nodes: &[NodeData],
        index: usize,
        parent: [[f64; 4]; 4],
        depth: usize,
        out: &mut Vec<InstanceTransform>,
    ) -> Result<(), String> {
        if depth > 64 {
            return Err(err("glTF node hierarchy exceeds maximum depth 64"));
        }
        let node = nodes
            .get(index)
            .ok_or_else(|| err(format!("glTF node index {index} out of range")))?;
        let world = mat4_mul(parent, node.base_matrix);
        if let Some(mesh) = node.mesh {
            out.push((
                InstanceRef {
                    node: Some(index),
                    mesh,
                },
                world,
            ));
        }
        for &child in &node.children {
            visit(nodes, child, world, depth + 1, out)?;
        }
        Ok(())
    }
    let mut out = Vec::new();
    for &root in roots {
        visit(nodes, root, identity_matrix(), 0, &mut out)?;
    }
    Ok(out)
}

fn compute_worlds(
    nodes: &[NodeData],
    roots: &[usize],
    locals: &[[[f64; 4]; 4]],
) -> Result<Vec<Option<[[f64; 4]; 4]>>, String> {
    fn visit(
        nodes: &[NodeData],
        locals: &[[[f64; 4]; 4]],
        index: usize,
        parent: [[f64; 4]; 4],
        depth: usize,
        out: &mut Vec<Option<[[f64; 4]; 4]>>,
    ) -> Result<(), String> {
        if depth > 64 {
            return Err(err("glTF node hierarchy exceeds maximum depth 64"));
        }
        let node = nodes
            .get(index)
            .ok_or_else(|| err(format!("glTF node index {index} out of range")))?;
        let local = *locals
            .get(index)
            .ok_or_else(|| err(format!("glTF node {index} local transform missing")))?;
        let world = mat4_mul(parent, local);
        out[index] = Some(world);
        for &child in &node.children {
            visit(nodes, locals, child, world, depth + 1, out)?;
        }
        Ok(())
    }
    let mut worlds = vec![None; nodes.len()];
    for &root in roots {
        visit(nodes, locals, root, identity_matrix(), 0, &mut worlds)?;
    }
    Ok(worlds)
}

fn finalize_triangles(
    mut raw_triangles: Vec<(ObjTriangle, bool)>,
) -> Result<Vec<ObjTriangle>, String> {
    let need_smooth = raw_triangles.iter().any(|(_, has_normals)| !*has_normals);
    if need_smooth {
        let mut smooth: BTreeMap<[u64; 3], Vec3> = BTreeMap::new();
        for (triangle, _) in &raw_triangles {
            let a = triangle.positions[0];
            let b = triangle.positions[1];
            let c = triangle.positions[2];
            let face = cross3(sub3(b, a), sub3(c, a));
            for position in triangle.positions {
                let key = [
                    position[0].to_bits(),
                    position[1].to_bits(),
                    position[2].to_bits(),
                ];
                let entry = smooth.entry(key).or_insert([0.0, 0.0, 0.0]);
                for axis in 0..3 {
                    entry[axis] += face[axis];
                }
            }
        }
        for (triangle, has_normals) in &mut raw_triangles {
            if *has_normals {
                continue;
            }
            for corner in 0..3 {
                let position = triangle.positions[corner];
                let key = [
                    position[0].to_bits(),
                    position[1].to_bits(),
                    position[2].to_bits(),
                ];
                let summed = smooth.get(&key).copied().unwrap_or([0.0, 0.0, 0.0]);
                triangle.normals[corner] = normalize3(summed).unwrap_or([0.0, 0.0, 1.0]);
            }
        }
    }
    for (triangle, _) in &raw_triangles {
        for normal in triangle.normals {
            if normalize3(normal).is_none() {
                return Err(err("glTF model has a degenerate zero-length normal"));
            }
        }
    }
    let triangles: Vec<ObjTriangle> = raw_triangles
        .into_iter()
        .map(|(triangle, _)| ObjTriangle {
            positions: triangle.positions,
            normals: [
                normalize3(triangle.normals[0]).unwrap_or([0.0, 0.0, 1.0]),
                normalize3(triangle.normals[1]).unwrap_or([0.0, 0.0, 1.0]),
                normalize3(triangle.normals[2]).unwrap_or([0.0, 0.0, 1.0]),
            ],
            texcoords: triangle.texcoords,
        })
        .collect();
    Ok(triangles)
}

fn parse_node_matrix_field(
    node: &serde_json::Map<String, Value>,
) -> Result<Option<[[f64; 4]; 4]>, String> {
    let Some(matrix) = node.get("matrix") else {
        return Ok(None);
    };
    let values = array(matrix, "node.matrix")?;
    if values.len() != 16 {
        return Err(err("glTF node.matrix must have 16 numbers"));
    }
    let mut m = [[0.0_f64; 4]; 4];
    for (index, value) in values.iter().enumerate() {
        let number = as_f64(value, "node.matrix")?;
        // glTF matrices are column-major.
        let col = index / 4;
        let row = index % 4;
        m[row][col] = number;
    }
    Ok(Some(m))
}

type NodeTrs = ([f64; 3], [f64; 4], [f64; 3]);

fn parse_node_trs_fields(node: &serde_json::Map<String, Value>) -> Result<NodeTrs, String> {
    let translation = match node.get("translation") {
        Some(value) => {
            let values = array(value, "node.translation")?;
            if values.len() != 3 {
                return Err(err("glTF node.translation must have 3 numbers"));
            }
            [
                as_f64(&values[0], "node.translation")?,
                as_f64(&values[1], "node.translation")?,
                as_f64(&values[2], "node.translation")?,
            ]
        }
        None => [0.0, 0.0, 0.0],
    };
    let rotation = match node.get("rotation") {
        Some(value) => {
            let values = array(value, "node.rotation")?;
            if values.len() != 4 {
                return Err(err("glTF node.rotation must have 4 numbers"));
            }
            [
                as_f64(&values[0], "node.rotation")?,
                as_f64(&values[1], "node.rotation")?,
                as_f64(&values[2], "node.rotation")?,
                as_f64(&values[3], "node.rotation")?,
            ]
        }
        None => [0.0, 0.0, 0.0, 1.0],
    };
    let scale = match node.get("scale") {
        Some(value) => {
            let values = array(value, "node.scale")?;
            if values.len() != 3 {
                return Err(err("glTF node.scale must have 3 numbers"));
            }
            [
                as_f64(&values[0], "node.scale")?,
                as_f64(&values[1], "node.scale")?,
                as_f64(&values[2], "node.scale")?,
            ]
        }
        None => [1.0, 1.0, 1.0],
    };
    Ok((translation, rotation, scale))
}

fn compose_trs(
    translation: [f64; 3],
    rotation: [f64; 4],
    scale: [f64; 3],
) -> Result<[[f64; 4]; 4], String> {
    let [x, y, z, w] = rotation;
    let len = (x * x + y * y + z * z + w * w).sqrt();
    if !len.is_finite() || len <= 1.0e-12 {
        return Err(err("glTF node.rotation quaternion is degenerate"));
    }
    let (x, y, z, w) = (x / len, y / len, z / len, w / len);
    let r = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            0.0,
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            0.0,
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
            0.0,
        ],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let s = [
        [scale[0], 0.0, 0.0, 0.0],
        [0.0, scale[1], 0.0, 0.0],
        [0.0, 0.0, scale[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let t = [
        [1.0, 0.0, 0.0, translation[0]],
        [0.0, 1.0, 0.0, translation[1]],
        [0.0, 0.0, 1.0, translation[2]],
        [0.0, 0.0, 0.0, 1.0],
    ];
    Ok(mat4_mul(t, mat4_mul(r, s)))
}

fn parse_node_transform(node: &serde_json::Map<String, Value>) -> Result<[[f64; 4]; 4], String> {
    if let Some(matrix) = parse_node_matrix_field(node)? {
        return Ok(matrix);
    }
    let (translation, rotation, scale) = parse_node_trs_fields(node)?;
    compose_trs(translation, rotation, scale)
}

fn mat4_mul(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0_f64; 4]; 4];
    for row in 0..4 {
        for col in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[row][k] * b[k][col];
            }
            out[row][col] = sum;
        }
    }
    out
}

fn transform_point(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

fn inverse_transpose_3x3(m: &[[f64; 4]; 4]) -> Option<[[f64; 3]; 3]> {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][0];
    let e = m[1][1];
    let f = m[1][2];
    let g = m[2][0];
    let h = m[2][1];
    let i = m[2][2];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() <= 1.0e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            (e * i - f * h) * inv,
            -(d * i - f * g) * inv,
            (d * h - e * g) * inv,
        ],
        [
            -(b * i - c * h) * inv,
            (a * i - c * g) * inv,
            -(a * h - b * g) * inv,
        ],
        [
            (b * f - c * e) * inv,
            -(a * f - c * d) * inv,
            (a * e - b * d) * inv,
        ],
    ])
}

fn transform_normal(m: &[[f64; 3]; 3], n: [f64; 3]) -> [f64; 3] {
    normalize3([
        m[0][0] * n[0] + m[0][1] * n[1] + m[0][2] * n[2],
        m[1][0] * n[0] + m[1][1] * n[1] + m[1][2] * n[2],
        m[2][0] * n[0] + m[2][1] * n[1] + m[2][2] * n[2],
    ])
    .unwrap_or([0.0, 0.0, 1.0])
}

fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: Vec3) -> Option<Vec3> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !len.is_finite() || len <= 1.0e-12 {
        None
    } else {
        Some([v[0] / len, v[1] / len, v[2] / len])
    }
}

/// Loads a glTF 2.0 `.gltf` or `.glb` model from bytes.
pub fn parse_gltf(bytes: &[u8], base_dir: &Path) -> Result<GltfModel, String> {
    let (root, bin) = parse_json_and_bin(bytes, base_dir)?;
    let mut loader = Loader::parse(&root, base_dir, bin)?;
    loader.load_model()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rastr_ir::Rational;
    use serde_json::json;

    fn base64_encode(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = u32::from(chunk[0]);
            let b1 = chunk.get(1).copied().map(u32::from);
            let b2 = chunk.get(2).copied().map(u32::from);
            let triple = (b0 << 16) | (b1.unwrap_or(0) << 8) | b2.unwrap_or(0);
            let indexes = [
                (triple >> 18) & 0x3f,
                (triple >> 12) & 0x3f,
                (triple >> 6) & 0x3f,
                triple & 0x3f,
            ];
            for (slot, index) in indexes.iter().enumerate() {
                let is_pad = (slot == 2 && b1.is_none()) || (slot == 3 && b2.is_none());
                if is_pad {
                    out.push('=');
                } else if let Some(ch) = TABLE.get(*index as usize) {
                    out.push(char::from(*ch));
                }
            }
        }
        out
    }

    #[derive(Default)]
    struct GltfBuilder {
        bytes: Vec<u8>,
        views: Vec<Value>,
        accessors: Vec<Value>,
    }

    impl GltfBuilder {
        fn new() -> Self {
            Self::default()
        }

        fn view(&mut self, bytes: &[u8]) -> usize {
            while self.bytes.len() % 4 != 0 {
                self.bytes.push(0);
            }
            let offset = self.bytes.len();
            self.bytes.extend_from_slice(bytes);
            self.views.push(json!({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": bytes.len(),
            }));
            self.views.len() - 1
        }

        fn accessor(
            &mut self,
            view: usize,
            component_type: u32,
            count: usize,
            kind: &str,
            normalized: bool,
        ) -> usize {
            let mut entry = serde_json::Map::new();
            entry.insert("bufferView".to_string(), json!(view));
            entry.insert("componentType".to_string(), json!(component_type));
            entry.insert("count".to_string(), json!(count));
            entry.insert("type".to_string(), json!(kind));
            if normalized {
                entry.insert("normalized".to_string(), json!(true));
            }
            self.accessors.push(Value::Object(entry));
            self.accessors.len() - 1
        }

        fn float_accessor(&mut self, data: &[f32], kind: &str) -> usize {
            let components = match kind {
                "SCALAR" => 1,
                "VEC2" => 2,
                "VEC3" => 3,
                "VEC4" => 4,
                "MAT4" => 16,
                _ => 0,
            };
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for value in data {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            let view = self.view(&bytes);
            self.accessor(view, 5126, data.len() / components, kind, false)
        }

        fn u16_accessor(&mut self, data: &[u16], kind: &str, normalized: bool) -> usize {
            let components = match kind {
                "SCALAR" => 1,
                "VEC2" => 2,
                "VEC3" => 3,
                "VEC4" => 4,
                _ => 0,
            };
            let mut bytes = Vec::with_capacity(data.len() * 2);
            for value in data {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            let view = self.view(&bytes);
            self.accessor(view, 5123, data.len() / components, kind, normalized)
        }

        fn u8_accessor(&mut self, data: &[u8], kind: &str, normalized: bool) -> usize {
            let components = match kind {
                "SCALAR" => 1,
                "VEC2" => 2,
                "VEC3" => 3,
                "VEC4" => 4,
                _ => 0,
            };
            let view = self.view(data);
            self.accessor(view, 5121, data.len() / components, kind, normalized)
        }

        fn buffer_json(&self) -> Value {
            json!([{
                "uri": format!("data:application/octet-stream;base64,{}", base64_encode(&self.bytes)),
                "byteLength": self.bytes.len(),
            }])
        }
    }

    fn document(
        builder: &GltfBuilder,
        meshes: Value,
        nodes: Value,
        scenes: Value,
        skins: Value,
        animations: Value,
    ) -> Result<String, String> {
        let mut root = serde_json::Map::new();
        root.insert("asset".to_string(), json!({ "version": "2.0" }));
        root.insert("buffers".to_string(), builder.buffer_json());
        root.insert("bufferViews".to_string(), json!(builder.views));
        root.insert("accessors".to_string(), json!(builder.accessors));
        root.insert("meshes".to_string(), meshes);
        if !nodes.is_null() {
            root.insert("nodes".to_string(), nodes);
        }
        if !scenes.is_null() {
            root.insert("scenes".to_string(), scenes);
        }
        if !skins.is_null() {
            root.insert("skins".to_string(), skins);
        }
        if !animations.is_null() {
            root.insert("animations".to_string(), animations);
        }
        serde_json::to_string(&Value::Object(root))
            .map_err(|error| format!("failed to serialize test glTF: {error}"))
    }

    fn skinned_morph_doc(weight_mode: &str, interpolation: &str) -> Result<String, String> {
        let mut builder = GltfBuilder::new();
        let positions =
            builder.float_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3");
        let normals =
            builder.float_accessor(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], "VEC3");
        let morph_positions =
            builder.float_accessor(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "VEC3");
        let joints = builder.u16_accessor(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "VEC4", false);
        let weights = match weight_mode {
            "u8" => builder.u8_accessor(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0], "VEC4", true),
            "u16" => builder.u16_accessor(
                &[65_535, 0, 0, 0, 65_535, 0, 0, 0, 65_535, 0, 0, 0],
                "VEC4",
                true,
            ),
            "f32" => builder.float_accessor(
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                "VEC4",
            ),
            "u8_raw" => {
                builder.u8_accessor(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0], "VEC4", false)
            }
            "u8_vec3" => builder.u8_accessor(&[255, 0, 0, 255, 0, 0, 255, 0, 0], "VEC3", true),
            "f32_norm" => {
                let mut bytes = Vec::new();
                for value in [
                    1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                ] {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                let view = builder.view(&bytes);
                builder.accessor(view, 5126, 3, "VEC4", true)
            }
            other => return Err(format!("unsupported test weight mode `{other}`")),
        };
        let inverse_bind = builder.float_accessor(
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -2.0, 0.0, 0.0, 1.0,
            ],
            "MAT4",
        );
        let times = builder.float_accessor(&[0.0, 1.0], "SCALAR");
        let translations = builder.float_accessor(&[2.0, 0.0, 0.0, 4.0, 0.0, 0.0], "VEC3");
        let morph_weights = builder.float_accessor(&[0.0, 1.0], "SCALAR");
        document(
            &builder,
            json!([{
                "weights": [0.0],
                "primitives": [{
                    "attributes": {
                        "POSITION": positions,
                        "NORMAL": normals,
                        "JOINTS_0": joints,
                        "WEIGHTS_0": weights,
                    },
                    "targets": [{ "POSITION": morph_positions }],
                }],
            }]),
            json!([
                { "mesh": 0, "skin": 0, "translation": [100.0, 0.0, 0.0] },
                { "translation": [2.0, 0.0, 0.0] },
            ]),
            json!([{ "nodes": [0, 1] }]),
            json!([{ "joints": [1], "inverseBindMatrices": inverse_bind }]),
            json!([{
                "samplers": [
                    { "input": times, "output": translations, "interpolation": interpolation },
                    { "input": times, "output": morph_weights, "interpolation": interpolation },
                ],
                "channels": [
                    { "sampler": 0, "target": { "node": 1, "path": "translation" } },
                    { "sampler": 1, "target": { "node": 0, "path": "weights" } },
                ],
            }]),
        )
    }

    #[test]
    fn evaluate_mesh_without_features_is_bit_identical_to_mesh() -> Result<(), String> {
        let mut builder = GltfBuilder::new();
        let positions =
            builder.float_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3");
        let normals =
            builder.float_accessor(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], "VEC3");
        let gltf = document(
            &builder,
            json!([{"primitives": [{"attributes": {"POSITION": positions, "NORMAL": normals}}]}]),
            Value::Null,
            Value::Null,
            Value::Null,
            Value::Null,
        )?;
        let model = parse_gltf(gltf.as_bytes(), Path::new("."))?;
        let frame_7 = model.evaluate_mesh(7, Rational { num: 24, den: 1 })?;
        assert_eq!(frame_7, *model.mesh);
        let ntsc = model.evaluate_mesh(
            99,
            Rational {
                num: 30_000,
                den: 1001,
            },
        )?;
        assert_eq!(ntsc, *model.mesh);
        Ok(())
    }

    #[test]
    fn skinned_morph_animation_evaluates_deterministically_at_frames_0_and_12() -> Result<(), String>
    {
        let gltf = skinned_morph_doc("u8", "LINEAR")?;
        let model = parse_gltf(gltf.as_bytes(), Path::new("."))?;
        let fps = Rational { num: 12, den: 1 };
        let frame_0_a = model.evaluate_mesh(0, fps)?;
        let frame_0_b = model.evaluate_mesh(0, fps)?;
        assert_eq!(frame_0_a, frame_0_b, "frame 0 must be deterministic");
        let frame_12_a = model.evaluate_mesh(12, fps)?;
        let frame_12_b = model.evaluate_mesh(12, fps)?;
        assert_eq!(frame_12_a, frame_12_b, "frame 12 must be deterministic");
        assert_eq!(frame_0_a.triangles.len(), 1);
        assert_eq!(frame_12_a.triangles.len(), 1);
        assert_eq!(
            frame_0_a.triangles[0].positions,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "skinned mesh node transform must be ignored at frame 0"
        );
        assert_eq!(
            frame_12_a.triangles[0].positions,
            [[2.0, 0.0, 1.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
            "frame 12 must apply joint translation + morph weight 1"
        );
        for frame in [&frame_0_a, &frame_12_a] {
            assert_eq!(
                frame.triangles[0].normals,
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
            );
        }
        Ok(())
    }

    #[test]
    fn normalized_unsigned_short_and_float_weights_match_byte_weights() -> Result<(), String> {
        let fps = Rational { num: 12, den: 1 };
        let baseline = parse_gltf(
            skinned_morph_doc("u8", "LINEAR")?.as_bytes(),
            Path::new("."),
        )?
        .evaluate_mesh(12, fps)?;
        for mode in ["u16", "f32"] {
            let gltf = skinned_morph_doc(mode, "LINEAR")?;
            let model = parse_gltf(gltf.as_bytes(), Path::new("."))?;
            let posed = model.evaluate_mesh(12, fps)?;
            assert_eq!(posed, baseline, "weight encoding {mode} must match");
        }
        Ok(())
    }

    #[test]
    fn gltf_loader_rejects_unsupported_skin_morph_and_animation_accessors() -> Result<(), String> {
        let expect_error = |gltf: &str, needle: &str| -> Result<(), String> {
            let error = parse_gltf(gltf.as_bytes(), Path::new("."))
                .err()
                .ok_or_else(|| format!("expected error containing `{needle}`"))?;
            if !error.contains(needle) {
                return Err(format!("error `{error}` does not contain `{needle}`"));
            }
            Ok(())
        };

        // Unsupported animation interpolation.
        expect_error(&skinned_morph_doc("u8", "CUBICSPLINE")?, "interpolation")?;
        // Unnormalized integer weights.
        expect_error(&skinned_morph_doc("u8_raw", "LINEAR")?, "normalized")?;
        // Weights accessor with wrong type.
        expect_error(&skinned_morph_doc("u8_vec3", "LINEAR")?, "WEIGHTS_0")?;
        // FLOAT weights with normalized flag set.
        expect_error(&skinned_morph_doc("f32_norm", "LINEAR")?, "normalized")?;

        // JOINTS_0 with a FLOAT accessor.
        let mut builder = GltfBuilder::new();
        let positions =
            builder.float_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3");
        let joints = builder.float_accessor(
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "VEC4",
        );
        let weights =
            builder.u8_accessor(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0], "VEC4", true);
        let gltf = document(
            &builder,
            json!([{"primitives": [{"attributes": {
                "POSITION": positions,
                "JOINTS_0": joints,
                "WEIGHTS_0": weights,
            }}]}]),
            Value::Null,
            Value::Null,
            Value::Null,
            Value::Null,
        )?;
        expect_error(&gltf, "JOINTS_0")?;

        // inverseBindMatrices with a VEC3 accessor.
        let mut builder = GltfBuilder::new();
        let positions =
            builder.float_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3");
        let joints = builder.u16_accessor(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "VEC4", false);
        let weights =
            builder.u8_accessor(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0], "VEC4", true);
        let bad_ibm = builder.float_accessor(&[0.0, 0.0, 0.0], "VEC3");
        let gltf = document(
            &builder,
            json!([{"primitives": [{"attributes": {
                "POSITION": positions,
                "JOINTS_0": joints,
                "WEIGHTS_0": weights,
            }}]}]),
            json!([{ "mesh": 0, "skin": 0 }, { "translation": [0.0, 0.0, 0.0] }]),
            json!([{ "nodes": [0, 1] }]),
            json!([{ "joints": [1], "inverseBindMatrices": bad_ibm }]),
            Value::Null,
        )?;
        expect_error(&gltf, "MAT4")?;

        // Unsupported morph target attribute.
        let mut builder = GltfBuilder::new();
        let positions =
            builder.float_accessor(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3");
        let tangent_delta =
            builder.float_accessor(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], "VEC3");
        let gltf = document(
            &builder,
            json!([{"primitives": [{
                "attributes": { "POSITION": positions },
                "targets": [{ "TANGENT": tangent_delta }],
            }]}]),
            Value::Null,
            Value::Null,
            Value::Null,
            Value::Null,
        )?;
        expect_error(&gltf, "unsupported morph target attribute")?;
        Ok(())
    }
}
