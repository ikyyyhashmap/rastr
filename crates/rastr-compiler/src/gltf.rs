//! Strict, pure-safe glTF 2.0 (`.gltf` JSON and `.glb` binary) loader.
//!
//! Supports triangle primitives with POSITION / NORMAL / TEXCOORD_0 attributes,
//! indexed or non-indexed geometry, node transforms, and PBR materials with
//! embedded or external `baseColorTexture`, `metallicRoughnessTexture`, and
//! `normalTexture` images. Unsupported features (sparse accessors, non-triangle
//! primitives, multiple materials, normalized integer attributes, alpha-mapped
//! base color) fail loudly with actionable messages.

use crate::scene3d::{ObjMesh, ObjTriangle, Vec3};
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
        if accessor.normalized {
            return Err(err(format!(
                "glTF accessor {accessor_index} uses normalized integers which are unsupported"
            )));
        }
        let components = match accessor.kind.as_str() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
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

    fn read_f32_accessor(
        &self,
        accessor_index: usize,
        expected_kind: &str,
    ) -> Result<Vec<Vec<f64>>, String> {
        let (components, component_size, stride, accessor) =
            self.accessor_layout(accessor_index)?;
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

    fn read_indices(&self, accessor_index: usize) -> Result<Vec<u32>, String> {
        let (_, component_size, stride, accessor) = self.accessor_layout(accessor_index)?;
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
        let meshes = array(meshes_value, "meshes")?;
        if meshes.is_empty() {
            return Err(err("glTF document has no meshes"));
        }
        let mut instances: Vec<(usize, [[f64; 4]; 4])> = Vec::new();
        if let Some(nodes_value) = self.root.get("nodes") {
            let nodes = array(nodes_value, "nodes")?;
            let mut children = BTreeSet::new();
            for node in nodes {
                if let Some(list) = object(node, "node")?.get("children") {
                    for child in array(list, "node.children")? {
                        children.insert(as_usize(child, "node.children")?);
                    }
                }
            }
            let mut roots: Vec<usize> = Vec::new();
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
                    for node in array(list, "scene.nodes")? {
                        roots.push(as_usize(node, "scene.nodes")?);
                    }
                }
            } else {
                for index in 0..nodes.len() {
                    if !children.contains(&index) {
                        roots.push(index);
                    }
                }
            }
            let identity = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            for root in roots {
                self.traverse_node(root, identity, 0, &mut instances)?;
            }
        }
        if instances.is_empty() {
            instances.push((
                0,
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            ));
        }
        let mut material_index: Option<Option<usize>> = None;
        let mut raw_triangles: Vec<(ObjTriangle, bool)> = Vec::new();
        let mut has_any_texcoords = true;
        for (mesh_index, world) in &instances {
            let mesh_value = meshes
                .get(*mesh_index)
                .ok_or_else(|| err(format!("glTF mesh index {mesh_index} out of range")))?;
            let mesh_map = object(mesh_value, &format!("meshes[{mesh_index}]"))?;
            let primitives = array(
                required(mesh_map, "primitives", &format!("meshes[{mesh_index}]"))?,
                "mesh.primitives",
            )?;
            if primitives.is_empty() {
                return Err(err(format!("glTF meshes[{mesh_index}] has no primitives")));
            }
            for (primitive_index, primitive_value) in primitives.iter().enumerate() {
                let primitive = object(primitive_value, &format!("primitives[{primitive_index}]"))?;
                if let Some(mode) = primitive.get("mode") {
                    if as_usize(mode, "primitive.mode")? != 4 {
                        return Err(err(format!(
                            "glTF primitive mode {} is unsupported (only TRIANGLES = 4)",
                            as_usize(mode, "primitive.mode")?
                        )));
                    }
                }
                let primitive_material = match primitive.get("material") {
                    Some(value) => Some(as_usize(value, "primitive.material")?),
                    None => None,
                };
                match material_index {
                    None => material_index = Some(primitive_material),
                    Some(existing) if existing == primitive_material => {}
                    Some(_) => {
                        return Err(err(
                            "glTF model uses multiple materials; only a single material is supported",
                        ));
                    }
                }
                let attributes = object(
                    required(primitive, "attributes", "primitive")?,
                    "primitive.attributes",
                )?;
                let position_index = as_usize(
                    required(attributes, "POSITION", "primitive.attributes")?,
                    "POSITION",
                )?;
                let positions = self.read_f32_accessor(position_index, "VEC3")?;
                let normals = match attributes.get("NORMAL") {
                    Some(value) => {
                        Some(self.read_f32_accessor(as_usize(value, "NORMAL")?, "VEC3")?)
                    }
                    None => None,
                };
                let texcoords = match attributes.get("TEXCOORD_0") {
                    Some(value) => {
                        Some(self.read_f32_accessor(as_usize(value, "TEXCOORD_0")?, "VEC2")?)
                    }
                    None => None,
                };
                if let Some(normals) = &normals {
                    if normals.len() != positions.len() {
                        return Err(err("glTF NORMAL count does not match POSITION count"));
                    }
                }
                if let Some(texcoords) = &texcoords {
                    if texcoords.len() != positions.len() {
                        return Err(err("glTF TEXCOORD_0 count does not match POSITION count"));
                    }
                }
                let indices = match primitive.get("indices") {
                    Some(value) => self.read_indices(as_usize(value, "indices")?)?,
                    None => {
                        if positions.len() % 3 != 0 {
                            return Err(err(
                                "non-indexed glTF primitive vertex count must be a multiple of 3",
                            ));
                        }
                        (0..positions.len() as u32).collect()
                    }
                };
                if indices.len() % 3 != 0 {
                    return Err(err("glTF primitive index count must be a multiple of 3"));
                }
                let normal_matrix = inverse_transpose_3x3(world)
                    .ok_or_else(|| err("glTF node transform upper-left 3x3 block is singular"))?;
                let primitive_has_texcoords = texcoords.is_some();
                if !primitive_has_texcoords {
                    has_any_texcoords = false;
                }
                for tri in indices.chunks_exact(3) {
                    let mut positions_world = [[0.0_f64; 3]; 3];
                    let mut normals_world = [[0.0_f64; 3]; 3];
                    let mut uvs = [[0.0_f64; 2]; 3];
                    for (corner, &index) in tri.iter().enumerate() {
                        let index = index as usize;
                        if index >= positions.len() {
                            return Err(err(format!(
                                "glTF index {index} out of range for {} vertices",
                                positions.len()
                            )));
                        }
                        let p = &positions[index];
                        positions_world[corner] = transform_point(world, [p[0], p[1], p[2]]);
                        let n = match &normals {
                            Some(normals) => {
                                let raw = &normals[index];
                                transform_normal(&normal_matrix, [raw[0], raw[1], raw[2]])
                            }
                            None => [0.0, 0.0, 0.0],
                        };
                        normals_world[corner] = n;
                        if let Some(texcoords) = &texcoords {
                            let uv = &texcoords[index];
                            uvs[corner] = [uv[0], uv[1]];
                        }
                    }
                    raw_triangles.push((
                        ObjTriangle {
                            positions: positions_world,
                            normals: normals_world,
                            texcoords: uvs,
                        },
                        normals.is_some(),
                    ));
                }
            }
        }
        if raw_triangles.is_empty() {
            return Err(err("glTF model contains no triangles"));
        }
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
        let material = self.parse_material(material_index.flatten())?;
        Ok(GltfModel {
            mesh: Arc::new(ObjMesh {
                triangles,
                has_texcoords: has_any_texcoords,
            }),
            material,
        })
    }

    fn traverse_node(
        &self,
        index: usize,
        parent: [[f64; 4]; 4],
        depth: usize,
        out: &mut Vec<(usize, [[f64; 4]; 4])>,
    ) -> Result<(), String> {
        if depth > 64 {
            return Err(err("glTF node hierarchy exceeds maximum depth 64"));
        }
        let nodes_value = self
            .root
            .get("nodes")
            .ok_or_else(|| err("glTF node traversal requires `nodes`"))?;
        let nodes = array(nodes_value, "nodes")?;
        let node_value = nodes
            .get(index)
            .ok_or_else(|| err(format!("glTF node index {index} out of range")))?;
        let node = object(node_value, &format!("nodes[{index}]"))?;
        let local = parse_node_transform(node)?;
        let world = mat4_mul(parent, local);
        if let Some(mesh) = node.get("mesh") {
            out.push((as_usize(mesh, "node.mesh")?, world));
        }
        if let Some(children) = node.get("children") {
            for child in array(children, "node.children")? {
                self.traverse_node(as_usize(child, "node.children")?, world, depth + 1, out)?;
            }
        }
        Ok(())
    }
}

fn parse_node_transform(node: &serde_json::Map<String, Value>) -> Result<[[f64; 4]; 4], String> {
    if let Some(matrix) = node.get("matrix") {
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
        return Ok(m);
    }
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
