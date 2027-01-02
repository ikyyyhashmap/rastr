//! Software compositor: blend modes, premultiplied alpha, affine rasterization,
//! vector shapes, masks, and deterministic layer/Canvas operations.
//!
//! Layers are rendered into a premultiplied RGBA buffer over their clipped
//! destination bounding box using inverse mapping. Blending onto the opaque
//! [`Canvas`] uses premultiplied source-over math and un-premultiplies/clamps
//! only when final u8 bytes are produced.

pub use crate::effects::BlendMode;
use crate::effects::{
    EffectSpec, box_blur_premultiplied, grade_rgb_f64, parse_custom_shader_params,
};
use crate::keyframes::Track;
use crate::spec::{AnimScalar, CompileError, parse_anim_scalar, parse_color};
use crate::transform::Affine2D;
use rastr_ir::path::{LineCap, LineJoin};
use rastr_ir::{Rational, Rgb};
use serde::Deserialize;
use serde::de::Deserializer;

/// How an image is fitted into the element's `dim` box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FitMode {
    /// Preserve aspect ratio, fit fully inside the box (letterboxed).
    #[default]
    Contain,
    /// Preserve aspect ratio, fill the box (cropped).
    Cover,
    /// Stretch to fill the box, possibly changing aspect ratio.
    Stretch,
}

/// Optional stroke for SVG paths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgStroke {
    /// Stroke color.
    pub color: Rgb,
    /// Stroke width in element pixels.
    pub width: f64,
}

/// One keyframe of an `svg_path` command morph sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SvgPathKeyframe {
    /// Integer frame index (strictly increasing across keyframes).
    pub frame: u64,
    /// SVG path command string held at this frame.
    pub data: String,
}

/// How text handles content that would exceed its `dim` box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextOverflow {
    /// Fit/scale text with padding so glyphs are never clipped (default).
    #[default]
    Visible,
    /// Keep nominal font size and clip at the `dim` box edge.
    Clip,
}

/// Unit used by text animators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextAnimatorUnit {
    /// Animate per character.
    #[default]
    Char,
    /// Animate per word.
    Word,
}

/// Progress-driven per-character/per-word text animator.
#[derive(Debug, Clone, PartialEq)]
pub struct TextAnimator {
    /// Character or word granularity.
    pub unit: TextAnimatorUnit,
    /// Global progress channel (clamped to `[0, 1]` per sample).
    pub progress: AnimScalar,
    /// Per-unit stagger as a fraction of progress (0 = all units together).
    pub stagger: f64,
    /// Opacity range `[from, to]`.
    pub opacity: [f64; 2],
    /// Scale range `[from, to]`.
    pub scale: [f64; 2],
    /// Vertical offset range `[from, to]` in pixels.
    pub y_offset: [f64; 2],
    /// Optional replacement fill color applied to selected characters
    /// (Keyflow AE text animator color sweep).
    pub selector_color: Option<Rgb>,
    /// Optional selector start in `[0, 1]`: characters at or after this
    /// normalized position receive `selector_color`.
    pub selector_start: Option<AnimScalar>,
}

/// Horizontal alignment for text layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextAlign {
    /// Align text to the left edge of the element box.
    #[default]
    Left,
    /// Center text horizontally within the element box.
    Center,
    /// Align text to the right edge of the element box.
    Right,
}

/// One resolved `model3d` instance placement (explicit list entry or
/// deterministic procedural grid cell). The local matrix is
/// `T(pos) * Rx(rot_x) * Ry(rot_y) * Rz(rot_z) * S(scale)`, multiplied by the
/// element's resolved 3D world transform before emission.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInstanceSpec {
    /// Local translation in world units.
    pub pos: [f64; 3],
    /// Rotation around X in degrees.
    pub rot_x_deg: f64,
    /// Rotation around Y in degrees.
    pub rot_y_deg: f64,
    /// Rotation around Z in degrees.
    pub rot_z_deg: f64,
    /// Per-axis scale (all components finite and non-zero).
    pub scale: [f64; 3],
    /// Linear RGBA multiplier: RGB scales `base_color` and `emissive`, alpha
    /// scales the op-level opacity.
    pub tint: [f64; 4],
}

/// Vector shape primitive (plus first-class text, image, SVG, video, and 3D shapes).
#[derive(Debug, Clone, PartialEq)]
pub enum ShapeSpec {
    /// Axis-aligned rectangle with optional rounded corners.
    Rect {
        /// Corner radius in pixels (`>= 0`).
        corner_radius: f64,
    },
    /// Ellipse inscribed in the element's `dim` box.
    Ellipse,
    /// Ellipse filled with a linear gradient across the element box.
    GradientEllipse {
        /// Color at gradient start.
        start: Rgb,
        /// Color at gradient end.
        end: Rgb,
        /// Gradient direction in degrees (0 = +X, 90 = down).
        angle: f64,
    },
    /// Circle with diameter `min(dim[0], dim[1])`, centered in the box.
    Circle,
    /// Polygon with explicit local-space points (origin at element top-left).
    Polygon {
        /// Polygon vertices; at least 3.
        points: Vec<[f64; 2]>,
    },
    /// Declarative text layer rasterized into premultiplied RGBA.
    Text {
        /// UTF-8 text content (newlines start new lines).
        content: String,
        /// Optional path to a TrueType/OpenType font; `None` uses the
        /// deterministic built-in bitmap font.
        font_path: Option<String>,
        /// Optional ordered fallback font paths tried (in declaration order)
        /// when the primary font has no glyph for a character.
        fallback_fonts: Vec<String>,
        /// Font size in pixels (`> 0`).
        font_size: f64,
        /// Text fill color.
        color: Rgb,
        /// Extra spacing between glyphs in pixels.
        letter_spacing: f64,
        /// Line spacing multiplier applied to `font_size` (`> 0`).
        line_height: f64,
        /// Horizontal alignment within the element `dim` box.
        align: TextAlign,
        /// Optional keyframed typewriter reveal progress in `[0, 1]`.
        typewriter: Option<Track<f64>>,
        /// Overflow handling for tight boxes.
        overflow: TextOverflow,
        /// Per-character/per-word animators.
        animators: Vec<TextAnimator>,
    },
    /// Linear gradient fill across the element box.
    LinearGradient {
        /// Color at gradient start.
        start: Rgb,
        /// Color at gradient end.
        end: Rgb,
        /// Gradient direction in degrees (0 = +X, 90 = down).
        angle: f64,
    },
    /// Raster image asset (PNG/JPEG) decoded and fitted into the element box.
    Image {
        /// Path to the image asset (relative paths resolve from scene dir).
        path: String,
        /// How the image is fitted into `dim`.
        fit: FitMode,
    },
    /// SVG path vector data with optional fill/stroke and trim-path window.
    SvgPath {
        /// SVG path command string (`M/L/H/V/C/Q/Z`, absolute/relative).
        /// When `morph_keyframes` is non-empty this equals the first keyframe's
        /// `data` for compatibility with static callers.
        data: String,
        /// Optional fill color (nonzero winding).
        fill: Option<Rgb>,
        /// Optional stroke color/width in element pixels.
        stroke: Option<SvgStroke>,
        /// Animatable trim-path start fraction in `[0, 1]` (default 0).
        trim_start: Option<AnimScalar>,
        /// Animatable trim-path end fraction in `[0, 1]` (default 1).
        trim_end: Option<AnimScalar>,
        /// Animatable circular trim-path offset in `[0, 1]` (default 0).
        trim_offset: Option<AnimScalar>,
        /// Stroke join style (YAML `stroke.join`, default `miter`).
        join: LineJoin,
        /// Stroke cap style (YAML `stroke.cap`, default `butt`).
        cap: LineCap,
        /// Stroke dash pattern in element pixels (YAML `dash`, alternating
        /// on/off, even count, all entries `> 0`).
        dash: Vec<f64>,
        /// Distance into the dash pattern at path position zero in pixels
        /// (YAML `dash_offset`, default 0).
        dash_offset: f64,
        /// Optional SVG path morph keyframes (YAML `data` list; empty when
        /// `data` is a static string).
        morph_keyframes: Vec<SvgPathKeyframe>,
    },
    /// Depth-tested instanced 3D custom WGSL shader pass (`stage: scene_3d`),
    /// sharing the 3D camera, `Depth32Float` Z-buffer, lights, and shadow map.
    CustomShader3d {
        /// Path to the WGSL shader source (relative to the scene base dir).
        path: String,
        /// Number of instanced billboards (`1..=4096`).
        instances: u32,
        /// Deterministic hashing seed.
        seed: u64,
        /// World-space particle bounds minimum.
        bounds_min: [f64; 3],
        /// World-space particle bounds maximum.
        bounds_max: [f64; 3],
        /// Billboard half-size in world units.
        size_world: f64,
        /// Closed-form drift speed in world units per second.
        speed: f64,
        /// Four `vec4<f32>` uniform parameter slots.
        params: [[f64; 4]; 4],
        /// When true, depth-test against the shared `Depth32Float` Z-buffer.
        depth_test: bool,
    },
    /// Declarative 3D `.obj` / glTF 2.0 model rendered through the 3D pipeline.
    Model3d {
        /// Path to the `.obj`, `.gltf`, or `.glb` model (relative to scene dir).
        path: String,
        /// Optional material override; required for `.obj`, optional for glTF
        /// models (which use their embedded PBR material when omitted).
        material: Option<crate::scene3d::Material3d>,
        /// Optional resolved per-instance placements (explicit `list` or
        /// deterministic procedural `grid`). When present the IR v0.2 emitter
        /// lowers to a single `DrawMesh3DInstanced` op backed by a
        /// content-addressed instance buffer instead of one op per copy.
        instances: Option<Vec<ModelInstanceSpec>>,
    },
    /// Deterministic procedural 3D extruded block text (`text3d`).
    ///
    /// The built-in bitmap font is voxelized and extruded into a watertight
    /// mesh with outward normals (see `crate::text3d`). Requires IR v0.2.
    Text3d {
        /// Single-line text content.
        text: String,
        /// Extrusion depth in voxel layers (`1..=16`).
        extrude: u32,
        /// Blank voxel columns inserted between glyphs (`0..=8`).
        letter_spacing: u32,
        /// PBR material (required; supplies base color and emissive radiance).
        material: crate::scene3d::Material3d,
    },
    /// External video clip sampled by `ffmpeg` at the matching source frame.
    Video {
        /// Path to the video asset (relative paths resolve from scene dir).
        path: String,
        /// Source frame offset at the element's local range start.
        start_frame: u64,
        /// Rational playback speed multiplier (`num/den`).
        speed: Rational,
        /// Wrap frame indices modulo the clip frame count when true.
        loop_clip: bool,
    },
}

impl Default for ShapeSpec {
    fn default() -> Self {
        Self::Rect { corner_radius: 0.0 }
    }
}

impl ShapeSpec {
    /// Validates shape parameters.
    pub fn validate(&self, id: &str) -> Result<(), CompileError> {
        let err = |message: String| CompileError::InvalidShape {
            id: id.to_string(),
            message,
        };
        match self {
            Self::Rect { corner_radius } => {
                if !corner_radius.is_finite() || *corner_radius < 0.0 {
                    return Err(err(format!(
                        "corner_radius must be finite and >= 0, found {corner_radius}"
                    )));
                }
                Ok(())
            }
            Self::Ellipse | Self::Circle => Ok(()),
            Self::GradientEllipse { angle, .. } => {
                if !angle.is_finite() {
                    return Err(err(format!(
                        "gradient_ellipse angle must be finite, found {angle}"
                    )));
                }
                Ok(())
            }
            Self::Polygon { points } => {
                if points.len() < 3 {
                    return Err(err(format!(
                        "polygon requires at least 3 points, found {}",
                        points.len()
                    )));
                }
                for (index, point) in points.iter().enumerate() {
                    if !point[0].is_finite() || !point[1].is_finite() {
                        return Err(err(format!(
                            "polygon point {index} must be finite, found {point:?}"
                        )));
                    }
                }
                Ok(())
            }
            Self::Text {
                content,
                font_path,
                fallback_fonts,
                font_size,
                color: _,
                letter_spacing,
                line_height,
                align: _,
                typewriter,
                overflow: _,
                animators,
            } => {
                if content.is_empty() {
                    return Err(err("text content must not be empty".to_string()));
                }
                if let Some(path) = font_path {
                    if path.trim().is_empty() {
                        return Err(err("text font_path must not be empty".to_string()));
                    }
                }
                for (index, path) in fallback_fonts.iter().enumerate() {
                    if path.trim().is_empty() {
                        return Err(err(format!(
                            "text fallback_fonts[{index}] must not be empty"
                        )));
                    }
                }
                if font_path.is_none() && !fallback_fonts.is_empty() {
                    return Err(err(
                        "text fallback_fonts requires a primary `font_path`".to_string()
                    ));
                }
                if !font_size.is_finite() || *font_size <= 0.0 {
                    return Err(err(format!(
                        "text font_size must be finite and > 0, found {font_size}"
                    )));
                }
                if !letter_spacing.is_finite() {
                    return Err(err(format!(
                        "text letter_spacing must be finite, found {letter_spacing}"
                    )));
                }
                if !line_height.is_finite() || *line_height <= 0.0 {
                    return Err(err(format!(
                        "text line_height must be finite and > 0, found {line_height}"
                    )));
                }
                if let Some(track) = typewriter {
                    for key in &track.keyframes {
                        if !key.value.is_finite() || !(0.0..=1.0).contains(&key.value) {
                            return Err(err(format!(
                                "text typewriter progress must be within [0, 1], found {}",
                                key.value
                            )));
                        }
                    }
                }
                for (index, animator) in animators.iter().enumerate() {
                    if !animator.stagger.is_finite() || animator.stagger < 0.0 {
                        return Err(err(format!(
                            "text animator[{index}] stagger must be finite and >= 0, found {}",
                            animator.stagger
                        )));
                    }
                    for (name, range) in [
                        ("opacity", animator.opacity),
                        ("scale", animator.scale),
                        ("y_offset", animator.y_offset),
                    ] {
                        if !range[0].is_finite() || !range[1].is_finite() {
                            return Err(err(format!(
                                "text animator[{index}] {name} range must be finite"
                            )));
                        }
                    }
                    if !(0.0..=1.0).contains(&animator.opacity[0])
                        || !(0.0..=1.0).contains(&animator.opacity[1])
                    {
                        return Err(err(format!(
                            "text animator[{index}] opacity range must be within [0, 1]"
                        )));
                    }
                    if animator.scale[0] < 0.0 || animator.scale[1] < 0.0 {
                        return Err(err(format!(
                            "text animator[{index}] scale range must be >= 0"
                        )));
                    }
                    match &animator.progress {
                        AnimScalar::Static(v) if !v.is_finite() => {
                            return Err(err(format!(
                                "text animator[{index}] progress must be finite"
                            )));
                        }
                        AnimScalar::Tween { from, to, curve } => {
                            if !from.is_finite() || !to.is_finite() {
                                return Err(err(format!(
                                    "text animator[{index}] progress must be finite"
                                )));
                            }
                            curve.validate().map_err(|m| {
                                err(format!("text animator[{index}] progress curve: {m}"))
                            })?;
                        }
                        AnimScalar::Track(track) => {
                            for key in &track.keyframes {
                                if !key.value.is_finite() {
                                    return Err(err(format!(
                                        "text animator[{index}] progress keyframe must be finite"
                                    )));
                                }
                                key.ease_out.validate().map_err(|m| {
                                    err(format!("text animator[{index}] progress curve: {m}"))
                                })?;
                            }
                        }
                        AnimScalar::Static(_) | AnimScalar::Expr { .. } => {}
                    }
                    if animator.selector_color.is_some() != animator.selector_start.is_some() {
                        return Err(err(format!(
                            "text animator[{index}] must specify both color and selector_start"
                        )));
                    }
                    if let Some(selector) = &animator.selector_start {
                        match selector {
                            AnimScalar::Static(v) if !v.is_finite() => {
                                return Err(err(format!(
                                    "text animator[{index}] selector_start must be finite"
                                )));
                            }
                            AnimScalar::Tween { from, to, curve } => {
                                if !from.is_finite() || !to.is_finite() {
                                    return Err(err(format!(
                                        "text animator[{index}] selector_start must be finite"
                                    )));
                                }
                                curve.validate().map_err(|m| {
                                    err(format!("text animator[{index}] selector_start curve: {m}"))
                                })?;
                            }
                            AnimScalar::Track(track) => {
                                for key in &track.keyframes {
                                    if !key.value.is_finite() {
                                        return Err(err(format!(
                                            "text animator[{index}] selector_start keyframe must be finite"
                                        )));
                                    }
                                    key.ease_out.validate().map_err(|m| {
                                        err(format!(
                                            "text animator[{index}] selector_start curve: {m}"
                                        ))
                                    })?;
                                }
                            }
                            AnimScalar::Static(_) | AnimScalar::Expr { .. } => {}
                        }
                    }
                }
                Ok(())
            }
            Self::LinearGradient { angle, .. } => {
                if !angle.is_finite() {
                    return Err(err(format!(
                        "linear_gradient angle must be finite, found {angle}"
                    )));
                }
                Ok(())
            }
            Self::Image { path, fit: _ } => {
                if path.trim().is_empty() {
                    return Err(err("image path must not be empty".to_string()));
                }
                Ok(())
            }
            Self::SvgPath {
                data,
                fill,
                stroke,
                trim_start,
                trim_end,
                trim_offset,
                join: _,
                cap: _,
                dash,
                dash_offset,
                morph_keyframes,
            } => {
                if data.trim().is_empty() {
                    return Err(err("svg_path data must not be empty".to_string()));
                }
                if fill.is_none() && stroke.is_none() {
                    return Err(err(
                        "svg_path requires at least one of `fill` or `stroke`".to_string()
                    ));
                }
                if let Some(stroke) = stroke {
                    if !stroke.width.is_finite() || stroke.width < 0.0 {
                        return Err(err(format!(
                            "svg_path stroke width must be finite and >= 0, found {}",
                            stroke.width
                        )));
                    }
                }
                for (name, channel) in [
                    ("trim_start", trim_start),
                    ("trim_end", trim_end),
                    ("trim_offset", trim_offset),
                ] {
                    if let Some(channel) = channel {
                        validate_trim_channel(name, channel)
                            .map_err(|message| err(format!("svg_path {message}")))?;
                    }
                }
                if !dash_offset.is_finite() {
                    return Err(err(format!(
                        "svg_path dash_offset must be finite, found {dash_offset}"
                    )));
                }
                if dash.len() % 2 != 0 {
                    return Err(err(format!(
                        "svg_path dash must have an even number of entries, found {}",
                        dash.len()
                    )));
                }
                for (index, entry) in dash.iter().enumerate() {
                    if !entry.is_finite() || *entry <= 0.0 {
                        return Err(err(format!(
                            "svg_path dash[{index}] must be finite and > 0, found {entry}"
                        )));
                    }
                }
                if morph_keyframes.is_empty() {
                    crate::path_morph::flatten_svg_path(data)
                        .map_err(|message| err(format!("invalid SVG path: {message}")))?;
                } else {
                    if morph_keyframes[0].data != *data {
                        return Err(err(
                            "svg_path `data` must equal the first morph keyframe `data`"
                                .to_string(),
                        ));
                    }
                    let mut previous_frame: Option<u64> = None;
                    let mut previous_data: Option<&str> = None;
                    for (index, keyframe) in morph_keyframes.iter().enumerate() {
                        if keyframe.data.trim().is_empty() {
                            return Err(err(format!(
                                "svg_path morph keyframe[{index}] data must not be empty"
                            )));
                        }
                        if let Some(previous) = previous_frame {
                            if keyframe.frame <= previous {
                                return Err(err(format!(
                                    "svg_path morph keyframes must have strictly increasing frames: {previous} then {}",
                                    keyframe.frame
                                )));
                            }
                        }
                        if let Some(previous) = previous_data {
                            crate::path_morph::morph_svg_paths(previous, &keyframe.data, 0.0)
                                .map_err(|message| {
                                    err(format!(
                                        "svg_path morph topology mismatch at keyframe {index}: {message}"
                                    ))
                                })?;
                        } else {
                            crate::path_morph::flatten_svg_path(&keyframe.data).map_err(
                                |message| {
                                    err(format!(
                                        "invalid SVG path morph keyframe {index}: {message}"
                                    ))
                                },
                            )?;
                        }
                        previous_frame = Some(keyframe.frame);
                        previous_data = Some(&keyframe.data);
                    }
                }
                Ok(())
            }
            Self::CustomShader3d {
                path,
                instances,
                seed: _,
                bounds_min,
                bounds_max,
                size_world,
                speed,
                params,
                depth_test: _,
            } => {
                if path.trim().is_empty() || path.contains('\0') {
                    return Err(err(
                        "custom_shader_3d path must be a non-empty path without NUL bytes"
                            .to_string(),
                    ));
                }
                if *instances == 0 || *instances > 4096 {
                    return Err(err(format!(
                        "custom_shader_3d instances must be within 1..=4096, found {instances}"
                    )));
                }
                for axis in 0..3 {
                    if !bounds_min[axis].is_finite() || !bounds_max[axis].is_finite() {
                        return Err(err(format!(
                            "custom_shader_3d bounds axis {axis} must be finite"
                        )));
                    }
                    if bounds_min[axis] >= bounds_max[axis] {
                        return Err(err(format!(
                            "custom_shader_3d bounds_min[{axis}]={} must be < bounds_max[{axis}]={}",
                            bounds_min[axis], bounds_max[axis]
                        )));
                    }
                }
                if !size_world.is_finite() || *size_world <= 0.0 {
                    return Err(err(format!(
                        "custom_shader_3d size_world must be finite and > 0, found {size_world}"
                    )));
                }
                if !speed.is_finite() || *speed < 0.0 {
                    return Err(err(format!(
                        "custom_shader_3d speed must be finite and >= 0, found {speed}"
                    )));
                }
                for (group, slot) in params.iter().enumerate() {
                    for (channel, value) in slot.iter().enumerate() {
                        if !value.is_finite() {
                            return Err(err(format!(
                                "custom_shader_3d params[{group}][{channel}] must be finite, found {value}"
                            )));
                        }
                    }
                }
                Ok(())
            }
            Self::Model3d {
                path,
                material,
                instances,
            } => {
                if path.trim().is_empty() {
                    return Err(err("model3d path must not be empty".to_string()));
                }
                if let Some(material) = material {
                    if !material.shininess.is_finite() || material.shininess <= 0.0 {
                        return Err(err(format!(
                            "model3d shininess must be finite and > 0, found {}",
                            material.shininess
                        )));
                    }
                    if !material.normal_scale.is_finite() || material.normal_scale < 0.0 {
                        return Err(err(format!(
                            "model3d normal_scale must be finite and >= 0, found {}",
                            material.normal_scale
                        )));
                    }
                } else {
                    let lower = path.to_ascii_lowercase();
                    if !(lower.ends_with(".gltf") || lower.ends_with(".glb")) {
                        return Err(err(
                            "model3d `material` is required for non-glTF models".to_string()
                        ));
                    }
                }
                if let Some(instances) = instances {
                    if instances.is_empty() {
                        return Err(err(
                            "model3d `instances` must contain at least one instance".to_string(),
                        ));
                    }
                    if instances.len() > rastr_ir::v2::MAX_MESH_INSTANCES_V2 {
                        return Err(err(format!(
                            "model3d `instances` count {} exceeds maximum {}",
                            instances.len(),
                            rastr_ir::v2::MAX_MESH_INSTANCES_V2
                        )));
                    }
                    for (index, instance) in instances.iter().enumerate() {
                        if instance.pos.iter().any(|value| !value.is_finite()) {
                            return Err(err(format!(
                                "model3d instances[{index}] pos must be finite, found {:?}",
                                instance.pos
                            )));
                        }
                        for angle in [instance.rot_x_deg, instance.rot_y_deg, instance.rot_z_deg] {
                            if !angle.is_finite() {
                                return Err(err(format!(
                                    "model3d instances[{index}] rotation must be finite, found {angle}"
                                )));
                            }
                        }
                        if instance
                            .scale
                            .iter()
                            .any(|value| !value.is_finite() || *value == 0.0)
                        {
                            return Err(err(format!(
                                "model3d instances[{index}] scale must be finite and non-zero, found {:?}",
                                instance.scale
                            )));
                        }
                        for (channel, value) in instance.tint.iter().enumerate() {
                            if !value.is_finite()
                                || (channel < 3 && *value < 0.0)
                                || (channel == 3 && !(0.0..=1.0).contains(value))
                            {
                                return Err(err(format!(
                                    "model3d instances[{index}] tint is invalid: {:?}",
                                    instance.tint
                                )));
                            }
                        }
                    }
                }
                Ok(())
            }
            Self::Text3d {
                text,
                extrude,
                letter_spacing,
                material,
            } => {
                crate::text3d::Text3dSpec {
                    text: text.clone(),
                    extrude: *extrude,
                    letter_spacing: *letter_spacing,
                }
                .validate()
                .map_err(&err)?;
                if !material.shininess.is_finite() || material.shininess <= 0.0 {
                    return Err(err(format!(
                        "text3d shininess must be finite and > 0, found {}",
                        material.shininess
                    )));
                }
                if !material.normal_scale.is_finite() || material.normal_scale < 0.0 {
                    return Err(err(format!(
                        "text3d normal_scale must be finite and >= 0, found {}",
                        material.normal_scale
                    )));
                }
                Ok(())
            }
            Self::Video {
                path,
                start_frame: _,
                speed,
                loop_clip: _,
            } => {
                if path.trim().is_empty() {
                    return Err(err("video path must not be empty".to_string()));
                }
                if speed.num == 0 || speed.den == 0 {
                    return Err(err(format!(
                        "video speed must be a non-zero rational, found {}/{}",
                        speed.num, speed.den
                    )));
                }
                Ok(())
            }
        }
    }

    /// Samples the `svg_path` trim window at `time` (identity for non-SVG
    /// shapes or when no trim channels are declared).
    pub(crate) fn svg_trim_at(
        &self,
        time: f64,
        range: [u64; 2],
        fps: rastr_ir::Rational,
    ) -> Result<crate::assets::SvgTrim, CompileError> {
        Ok(match self {
            Self::SvgPath {
                trim_start,
                trim_end,
                trim_offset,
                ..
            } => {
                let sample =
                    |channel: &Option<AnimScalar>, default: f64| -> Result<f64, CompileError> {
                        match channel {
                            Some(anim) => {
                                Ok(crate::scene3d::sample_scalar(anim, time, range, fps)?
                                    .clamp(0.0, 1.0))
                            }
                            None => Ok(default),
                        }
                    };
                crate::assets::SvgTrim::new(
                    sample(trim_start, 0.0)?,
                    sample(trim_end, 1.0)?,
                    sample(trim_offset, 0.0)?,
                )
            }
            _ => crate::assets::SvgTrim::IDENTITY,
        })
    }

    /// Evaluates the `svg_path` geometry at fractional frame `time` and
    /// rational `fps`, returning flattened subpaths in SVG coordinates.
    ///
    /// When no morph keyframes are declared this is a static strict parse of
    /// `data`. When keyframes are declared, `time` is sampled in local integer
    /// frames (linear interpolation between the surrounding keyframes; held at
    /// the first/last key) and the compatible paths are morphed via
    /// [`crate::path_morph::morph_svg_paths`]. Non-`svg_path` shapes return an
    /// empty vector.
    ///
    /// # Errors
    ///
    /// Returns [`CompileError::InvalidShape`] when the path is malformed or
    /// morph topology is incompatible, and [`CompileError::ZeroFpsDenominator`]
    /// when `fps.den == 0`.
    pub fn svg_path_at(
        &self,
        time: f64,
        range: [u64; 2],
        fps: Rational,
    ) -> Result<Vec<rastr_ir::path::PathSubpathV2>, CompileError> {
        let _ = range;
        if fps.den == 0 {
            return Err(CompileError::ZeroFpsDenominator {
                value: format!("{}/{}", fps.num, fps.den),
            });
        }
        let Self::SvgPath {
            data,
            morph_keyframes,
            ..
        } = self
        else {
            return Ok(Vec::new());
        };
        let err = |message: String| CompileError::InvalidShape {
            id: "<svg_path>".to_string(),
            message,
        };
        if !time.is_finite() {
            return Err(err(format!("svg_path time must be finite, found {time}")));
        }
        let flatten = |source: &str| {
            crate::path_morph::flatten_svg_path(source)
                .map_err(|message| err(format!("invalid SVG path: {message}")))
        };
        if morph_keyframes.is_empty() {
            return flatten(data);
        }
        let first = &morph_keyframes[0];
        let last = &morph_keyframes[morph_keyframes.len() - 1];
        if time <= first.frame as f64 {
            return flatten(&first.data);
        }
        if time >= last.frame as f64 {
            return flatten(&last.data);
        }
        for pair in morph_keyframes.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            if b.frame <= a.frame {
                return Err(err(format!(
                    "svg_path morph keyframes must have strictly increasing frames: {} then {}",
                    a.frame, b.frame
                )));
            }
            let a_frame = a.frame as f64;
            let b_frame = b.frame as f64;
            if time >= a_frame && time < b_frame {
                let t = (time - a_frame) / (b_frame - a_frame);
                return crate::path_morph::morph_svg_paths(&a.data, &b.data, t)
                    .map_err(|message| err(format!("svg_path morph: {message}")));
            }
        }
        flatten(&last.data)
    }

    /// Returns true when the shape can use the axis-aligned `BlitRect` fast
    /// path (plain rectangle, no rounded corners).
    #[must_use]
    pub fn is_fast_rect(&self) -> bool {
        matches!(self, Self::Rect { corner_radius } if corner_radius.abs() < 1e-12)
    }

    /// Returns true when this shape is a rectangle (possibly rounded).
    #[must_use]
    pub fn is_rect(&self) -> bool {
        matches!(self, Self::Rect { .. })
    }
}

impl<'de> Deserialize<'de> for ShapeSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_shape(&value).map_err(serde::de::Error::custom)
    }
}

fn parse_shape(value: &serde_yaml_ng::Value) -> Result<ShapeSpec, String> {
    if let Some(name) = value.as_str() {
        return match name {
            "rect" => Ok(ShapeSpec::Rect { corner_radius: 0.0 }),
            "ellipse" => Ok(ShapeSpec::Ellipse),
            "circle" => Ok(ShapeSpec::Circle),
            other => Err(format!(
                "unknown shape `{other}`; expected rect, ellipse, circle, or polygon"
            )),
        };
    }
    let map = value
        .as_mapping()
        .ok_or_else(|| "shape must be a string or mapping".to_string())?;
    let type_name = map
        .get(serde_yaml_ng::Value::String("type".to_string()))
        .and_then(serde_yaml_ng::Value::as_str);
    if let Some(type_name) = type_name {
        match type_name {
            "rect" => {
                reject_unknown_keys(map, &["type", "corner_radius"])?;
                let corner_radius = map
                    .get(serde_yaml_ng::Value::String("corner_radius".to_string()))
                    .and_then(serde_yaml_ng::Value::as_f64)
                    .unwrap_or(0.0);
                Ok(ShapeSpec::Rect { corner_radius })
            }
            "ellipse" => {
                reject_unknown_keys(map, &["type"])?;
                Ok(ShapeSpec::Ellipse)
            }
            "gradient_ellipse" => parse_gradient_ellipse_shape(map),
            "circle" => {
                reject_unknown_keys(map, &["type"])?;
                Ok(ShapeSpec::Circle)
            }
            "polygon" => {
                reject_unknown_keys(map, &["type", "points"])?;
                let points_value = map
                    .get(serde_yaml_ng::Value::String("points".to_string()))
                    .ok_or_else(|| "polygon requires `points`".to_string())?;
                let points = parse_points(points_value)?;
                Ok(ShapeSpec::Polygon { points })
            }
            "text" => parse_text_shape(map),
            "linear_gradient" => parse_linear_gradient_shape(map),
            "image" => parse_image_shape(map),
            "svg_path" => parse_svg_path_shape(map),
            "video" => parse_video_shape(map),
            "model3d" => parse_model3d_shape(map),
            "text3d" => parse_text3d_shape(map),
            "custom_shader_3d" | "custom_shader3d" | "particles3d" => {
                parse_custom_shader_3d_shape(map)
            }
            other => Err(format!(
                "unknown shape type `{other}`; expected rect, ellipse, circle, polygon, text, image, svg_path, video, model3d, text3d, or custom_shader_3d"
            )),
        }
    } else {
        reject_unknown_keys(map, &["corner_radius"])?;
        let corner_radius = map
            .get(serde_yaml_ng::Value::String("corner_radius".to_string()))
            .and_then(serde_yaml_ng::Value::as_f64)
            .unwrap_or(0.0);
        Ok(ShapeSpec::Rect { corner_radius })
    }
}

fn parse_text_shape(map: &serde_yaml_ng::Mapping) -> Result<ShapeSpec, String> {
    reject_unknown_keys(
        map,
        &[
            "type",
            "content",
            "font_path",
            "fallback_fonts",
            "font_size",
            "color",
            "letter_spacing",
            "line_height",
            "align",
            "typewriter",
            "overflow",
            "animator",
            "animators",
        ],
    )?;
    let content = map
        .get(serde_yaml_ng::Value::String("content".to_string()))
        .ok_or_else(|| "text shape requires `content`".to_string())?
        .as_str()
        .ok_or_else(|| "text `content` must be a string".to_string())?
        .to_string();
    let font_path = match map.get(serde_yaml_ng::Value::String("font_path".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| "text `font_path` must be a string or null".to_string())?
                .to_string(),
        ),
    };
    let fallback_fonts = match map.get(serde_yaml_ng::Value::String("fallback_fonts".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => Vec::new(),
        Some(value) => {
            let items = value.as_sequence().ok_or_else(|| {
                "text `fallback_fonts` must be a sequence of font paths".to_string()
            })?;
            let mut fonts = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                let path = item.as_str().ok_or_else(|| {
                    format!("text `fallback_fonts[{index}]` must be a font path string")
                })?;
                fonts.push(path.to_string());
            }
            fonts
        }
    };
    let parse_optional_number = |key: &str, default: f64| -> Result<f64, String> {
        match map.get(serde_yaml_ng::Value::String(key.to_string())) {
            None => Ok(default),
            Some(value) => value
                .as_f64()
                .ok_or_else(|| format!("text `{key}` must be a number")),
        }
    };
    let font_size = parse_optional_number("font_size", 32.0)?;
    let letter_spacing = parse_optional_number("letter_spacing", 0.0)?;
    let line_height = parse_optional_number("line_height", 1.2)?;
    let color = match map.get(serde_yaml_ng::Value::String("color".to_string())) {
        None => Rgb([255, 255, 255]),
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| "text `color` must be a `#rrggbb` string".to_string())?;
            parse_color("text.color", text).map_err(|error| error.to_string())?
        }
    };
    let align = match map.get(serde_yaml_ng::Value::String("align".to_string())) {
        None => TextAlign::Left,
        Some(value) => {
            let name = value
                .as_str()
                .ok_or_else(|| "text `align` must be a string".to_string())?
                .trim()
                .to_ascii_lowercase();
            match name.as_str() {
                "left" => TextAlign::Left,
                "center" => TextAlign::Center,
                "right" => TextAlign::Right,
                other => {
                    return Err(format!(
                        "unknown text align `{other}`; expected left, center, or right"
                    ));
                }
            }
        }
    };
    let typewriter = match map.get(serde_yaml_ng::Value::String("typewriter".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => Some(
            serde_yaml_ng::from_value::<Track<f64>>(value.clone())
                .map_err(|error| format!("invalid text `typewriter` track: {error}"))?,
        ),
    };
    let overflow = match map.get(serde_yaml_ng::Value::String("overflow".to_string())) {
        None => TextOverflow::Visible,
        Some(value) => match value
            .as_str()
            .ok_or_else(|| "text `overflow` must be a string".to_string())?
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "visible" => TextOverflow::Visible,
            "clip" | "hidden" => TextOverflow::Clip,
            other => {
                return Err(format!(
                    "unknown text overflow `{other}`; expected visible or clip"
                ));
            }
        },
    };
    let mut animator_values: Vec<serde_yaml_ng::Value> = Vec::new();
    if let Some(value) = map.get(serde_yaml_ng::Value::String("animators".to_string())) {
        let items = value
            .as_sequence()
            .ok_or_else(|| "text `animators` must be a sequence".to_string())?;
        animator_values.extend(items.iter().cloned());
    }
    if let Some(value) = map.get(serde_yaml_ng::Value::String("animator".to_string())) {
        if !value.is_null() {
            animator_values.push(value.clone());
        }
    }
    let mut animators = Vec::with_capacity(animator_values.len());
    for value in &animator_values {
        animators.push(parse_text_animator(value)?);
    }
    Ok(ShapeSpec::Text {
        content,
        font_path,
        fallback_fonts,
        font_size,
        color,
        letter_spacing,
        line_height,
        align,
        typewriter,
        overflow,
        animators,
    })
}

/// Normalized deterministic Gaussian-bokeh alpha profile for soft particle
/// sprites (`r_sq` is the squared distance normalized to the bounding radius).
///
/// Returns `1.0` at the center, decays smoothly like a Gaussian core, and is
/// exactly `0.0` at or beyond the bounding circle (`r_sq >= 1`). The profile is
/// shared by the v0.1 compositor ([`Canvas::blend_soft_sprite`]) and the IR
/// v0.2 soft sprite texture generator so both execution paths agree.
#[must_use]
pub fn soft_sprite_alpha(r_sq: f64) -> f64 {
    const CORE: f64 = 4.5;
    if !r_sq.is_finite() || r_sq >= 1.0 {
        return 0.0;
    }
    if r_sq <= 0.0 {
        return 1.0;
    }
    let edge = crate::math::exp_f64(-CORE);
    let gaussian = (crate::math::exp_f64(-CORE * r_sq) - edge) / (1.0 - edge);
    // Soft bokeh rim: fade to zero with a smooth second-order shoulder so the
    // sprite never shows a hard circular cutout.
    let rim = 1.0 - r_sq;
    (gaussian * rim * rim * (3.0 - 2.0 * rim)).clamp(0.0, 1.0)
}

fn parse_fit_mode(name: &str) -> Result<FitMode, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "contain" => Ok(FitMode::Contain),
        "cover" => Ok(FitMode::Cover),
        "stretch" => Ok(FitMode::Stretch),
        other => Err(format!(
            "unknown image fit `{other}`; expected contain, cover, or stretch"
        )),
    }
}

fn parse_linear_gradient_shape(map: &serde_yaml_ng::Mapping) -> Result<ShapeSpec, String> {
    reject_unknown_keys(map, &["type", "start_color", "end_color", "angle"])?;
    let parse_col = |key: &str| -> Result<Rgb, String> {
        let value = map
            .get(serde_yaml_ng::Value::String(key.to_string()))
            .ok_or_else(|| format!("linear_gradient requires `{key}`"))?
            .as_str()
            .ok_or_else(|| format!("linear_gradient `{key}` must be a `#rrggbb` string"))?;
        parse_color(&format!("shape.linear_gradient.{key}"), value)
            .map_err(|error| error.to_string())
    };
    let start = parse_col("start_color")?;
    let end = parse_col("end_color")?;
    let angle = match map.get(serde_yaml_ng::Value::String("angle".to_string())) {
        None => 90.0,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "linear_gradient `angle` must be a number".to_string())?,
    };
    Ok(ShapeSpec::LinearGradient { start, end, angle })
}

fn parse_gradient_ellipse_shape(map: &serde_yaml_ng::Mapping) -> Result<ShapeSpec, String> {
    reject_unknown_keys(map, &["type", "start_color", "end_color", "angle"])?;
    let parse_col = |key: &str| -> Result<Rgb, String> {
        let value = map
            .get(serde_yaml_ng::Value::String(key.to_string()))
            .ok_or_else(|| format!("gradient_ellipse requires `{key}`"))?
            .as_str()
            .ok_or_else(|| format!("gradient_ellipse `{key}` must be a `#rrggbb` string"))?;
        parse_color(&format!("shape.gradient_ellipse.{key}"), value)
            .map_err(|error| error.to_string())
    };
    let start = parse_col("start_color")?;
    let end = parse_col("end_color")?;
    let angle = match map.get(serde_yaml_ng::Value::String("angle".to_string())) {
        None => 90.0,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "gradient_ellipse `angle` must be a number".to_string())?,
    };
    Ok(ShapeSpec::GradientEllipse { start, end, angle })
}

fn parse_image_shape(map: &serde_yaml_ng::Mapping) -> Result<ShapeSpec, String> {
    reject_unknown_keys(map, &["type", "path", "fit"])?;
    let path = map
        .get(serde_yaml_ng::Value::String("path".to_string()))
        .ok_or_else(|| "image shape requires `path`".to_string())?
        .as_str()
        .ok_or_else(|| "image `path` must be a string".to_string())?
        .to_string();
    let fit = match map.get(serde_yaml_ng::Value::String("fit".to_string())) {
        None => FitMode::Contain,
        Some(value) => parse_fit_mode(
            value
                .as_str()
                .ok_or_else(|| "image `fit` must be a string".to_string())?,
        )?,
    };
    Ok(ShapeSpec::Image { path, fit })
}

fn validate_trim_channel(name: &str, channel: &AnimScalar) -> Result<(), String> {
    let check = |value: f64| -> Result<(), String> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(format!(
                "{name} must be finite and within [0, 1], found {value}"
            ));
        }
        Ok(())
    };
    match channel {
        AnimScalar::Static(value) => check(*value),
        AnimScalar::Tween { from, to, curve } => {
            check(*from)?;
            check(*to)?;
            curve
                .validate()
                .map_err(|message| format!("{name} curve: {message}"))?;
            Ok(())
        }
        AnimScalar::Track(track) => {
            for key in &track.keyframes {
                check(key.value)?;
                key.ease_out
                    .validate()
                    .map_err(|message| format!("{name} keyframe curve: {message}"))?;
            }
            Ok(())
        }
        AnimScalar::Expr { .. } => Ok(()),
    }
}

fn parse_svg_path_data(
    value: &serde_yaml_ng::Value,
) -> Result<(String, Vec<SvgPathKeyframe>), String> {
    if let Some(text) = value.as_str() {
        if text.trim().is_empty() {
            return Err("svg_path `data` must not be empty".to_string());
        }
        crate::path_morph::flatten_svg_path(text)
            .map_err(|message| format!("invalid SVG path: {message}"))?;
        return Ok((text.to_string(), Vec::new()));
    }
    let items = value.as_sequence().ok_or_else(|| {
        "svg_path `data` must be a string or a list of {frame, data} keyframes".to_string()
    })?;
    if items.is_empty() {
        return Err("svg_path `data` keyframe list must not be empty".to_string());
    }
    let mut keyframes: Vec<SvgPathKeyframe> = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let keyframe_map = item.as_mapping().ok_or_else(|| {
            format!("svg_path `data[{index}]` must be a mapping with `frame` and `data`")
        })?;
        reject_unknown_keys_in("svg_path keyframe", keyframe_map, &["frame", "data"])?;
        let frame_value = keyframe_map
            .get(serde_yaml_ng::Value::String("frame".to_string()))
            .ok_or_else(|| format!("svg_path keyframe[{index}] requires `frame`"))?;
        let frame = frame_value.as_u64().ok_or_else(|| {
            format!("svg_path keyframe[{index}] `frame` must be a non-negative integer")
        })?;
        let data_text = keyframe_map
            .get(serde_yaml_ng::Value::String("data".to_string()))
            .ok_or_else(|| format!("svg_path keyframe[{index}] requires `data`"))?
            .as_str()
            .ok_or_else(|| format!("svg_path keyframe[{index}] `data` must be a string"))?;
        if data_text.trim().is_empty() {
            return Err(format!(
                "svg_path keyframe[{index}] `data` must not be empty"
            ));
        }
        if let Some(previous) = keyframes.last() {
            if frame <= previous.frame {
                return Err(format!(
                    "svg_path morph keyframes must have strictly increasing frames: {} then {frame}",
                    previous.frame
                ));
            }
            crate::path_morph::morph_svg_paths(&previous.data, data_text, 0.0).map_err(
                |message| {
                    format!("svg_path morph topology mismatch at keyframe {index}: {message}")
                },
            )?;
        } else {
            crate::path_morph::flatten_svg_path(data_text)
                .map_err(|message| format!("invalid SVG path keyframe {index}: {message}"))?;
        }
        keyframes.push(SvgPathKeyframe {
            frame,
            data: data_text.to_string(),
        });
    }
    let data = keyframes
        .first()
        .map(|keyframe| keyframe.data.clone())
        .unwrap_or_default();
    Ok((data, keyframes))
}

fn parse_svg_path_join(value: &serde_yaml_ng::Value) -> Result<LineJoin, String> {
    if value.is_null() {
        return Ok(LineJoin::default());
    }
    let token = value.as_str().ok_or_else(|| {
        "svg_path stroke `join` must be a string (miter, round, or bevel)".to_string()
    })?;
    LineJoin::parse_token(token).ok_or_else(|| {
        format!("svg_path stroke `join` must be miter, round, or bevel; found `{token}`")
    })
}

fn parse_svg_path_cap(value: &serde_yaml_ng::Value) -> Result<LineCap, String> {
    if value.is_null() {
        return Ok(LineCap::default());
    }
    let token = value.as_str().ok_or_else(|| {
        "svg_path stroke `cap` must be a string (butt, round, or square)".to_string()
    })?;
    LineCap::parse_token(token).ok_or_else(|| {
        format!("svg_path stroke `cap` must be butt, round, or square; found `{token}`")
    })
}

fn parse_svg_path_shape(map: &serde_yaml_ng::Mapping) -> Result<ShapeSpec, String> {
    reject_unknown_keys(
        map,
        &[
            "type",
            "data",
            "fill",
            "stroke",
            "trim_start",
            "trim_end",
            "trim_offset",
            "dash",
            "dash_offset",
        ],
    )?;
    let data_value = map
        .get(serde_yaml_ng::Value::String("data".to_string()))
        .ok_or_else(|| "svg_path shape requires `data`".to_string())?;
    let (data, morph_keyframes) = parse_svg_path_data(data_value)?;
    let fill = match map.get(serde_yaml_ng::Value::String("fill".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| "svg_path `fill` must be a `#rrggbb` string".to_string())?;
            Some(parse_color("shape.svg_path.fill", text).map_err(|e| e.to_string())?)
        }
    };
    let mut join = LineJoin::default();
    let mut cap = LineCap::default();
    let stroke = match map.get(serde_yaml_ng::Value::String("stroke".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => {
            let stroke_map = value
                .as_mapping()
                .ok_or_else(|| "svg_path `stroke` must be a mapping".to_string())?;
            reject_unknown_keys(stroke_map, &["color", "width", "join", "cap"])?;
            let color_text = stroke_map
                .get(serde_yaml_ng::Value::String("color".to_string()))
                .and_then(serde_yaml_ng::Value::as_str)
                .ok_or_else(|| "svg_path stroke requires string `color`".to_string())?;
            let color = parse_color("shape.svg_path.stroke.color", color_text)
                .map_err(|e| e.to_string())?;
            let width = match stroke_map.get(serde_yaml_ng::Value::String("width".to_string())) {
                None => 1.0,
                Some(value) => value
                    .as_f64()
                    .ok_or_else(|| "svg_path stroke `width` must be a number".to_string())?,
            };
            if let Some(join_value) =
                stroke_map.get(serde_yaml_ng::Value::String("join".to_string()))
            {
                join = parse_svg_path_join(join_value)?;
            }
            if let Some(cap_value) = stroke_map.get(serde_yaml_ng::Value::String("cap".to_string()))
            {
                cap = parse_svg_path_cap(cap_value)?;
            }
            Some(SvgStroke { color, width })
        }
    };
    let trim_start = match map.get(serde_yaml_ng::Value::String("trim_start".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => Some(parse_anim_scalar(value).map_err(|error| {
            format!(
                "svg_path `trim_start` must be a [0, 1] number, tween, or keyframe track: {error}"
            )
        })?),
    };
    let trim_end = match map.get(serde_yaml_ng::Value::String("trim_end".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => Some(parse_anim_scalar(value).map_err(|error| {
            format!(
                "svg_path `trim_end` must be a [0, 1] number, tween, or keyframe track: {error}"
            )
        })?),
    };
    let trim_offset = match map.get(serde_yaml_ng::Value::String("trim_offset".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => Some(parse_anim_scalar(value).map_err(|error| {
            format!(
                "svg_path `trim_offset` must be a [0, 1] number, tween, or keyframe track: {error}"
            )
        })?),
    };
    let dash = match map.get(serde_yaml_ng::Value::String("dash".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => Vec::new(),
        Some(value) => {
            let items = value
                .as_sequence()
                .ok_or_else(|| "svg_path `dash` must be a list of positive numbers".to_string())?;
            let mut entries = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                let entry = item
                    .as_f64()
                    .ok_or_else(|| format!("svg_path `dash[{index}]` must be a number"))?;
                if !entry.is_finite() || entry <= 0.0 {
                    return Err(format!(
                        "svg_path `dash[{index}]` must be finite and > 0, found {entry}"
                    ));
                }
                entries.push(entry);
            }
            if entries.len() % 2 != 0 {
                return Err(format!(
                    "svg_path `dash` must have an even number of entries, found {}",
                    entries.len()
                ));
            }
            entries
        }
    };
    let dash_offset = match map.get(serde_yaml_ng::Value::String("dash_offset".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => 0.0,
        Some(value) => {
            let offset = value
                .as_f64()
                .ok_or_else(|| "svg_path `dash_offset` must be a number".to_string())?;
            if !offset.is_finite() {
                return Err(format!(
                    "svg_path `dash_offset` must be finite, found {offset}"
                ));
            }
            offset
        }
    };
    Ok(ShapeSpec::SvgPath {
        data,
        fill,
        stroke,
        trim_start,
        trim_end,
        trim_offset,
        join,
        cap,
        dash,
        dash_offset,
        morph_keyframes,
    })
}

fn parse_vec3_of(
    map: &serde_yaml_ng::Mapping,
    key: &str,
    default: [f64; 3],
) -> Result<[f64; 3], String> {
    let Some(value) = map.get(serde_yaml_ng::Value::String(key.to_string())) else {
        return Ok(default);
    };
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("custom_shader_3d `{key}` must be a 3-number list"))?;
    if items.len() != 3 {
        return Err(format!(
            "custom_shader_3d `{key}` must have exactly 3 numbers, found {}",
            items.len()
        ));
    }
    let mut out = [0.0_f64; 3];
    for (index, item) in items.iter().enumerate() {
        out[index] = item
            .as_f64()
            .ok_or_else(|| format!("custom_shader_3d `{key}[{index}]` must be a number"))?;
    }
    Ok(out)
}

fn parse_custom_shader_3d_shape(map: &serde_yaml_ng::Mapping) -> Result<ShapeSpec, String> {
    reject_unknown_keys(
        map,
        &[
            "type",
            "stage",
            "path",
            "instances",
            "seed",
            "bounds_min",
            "bounds_max",
            "size_world",
            "speed",
            "params",
            "depth_test",
        ],
    )?;
    let stage = map
        .get(serde_yaml_ng::Value::String("stage".to_string()))
        .ok_or_else(|| "custom_shader_3d requires `stage: scene_3d`".to_string())?
        .as_str()
        .ok_or_else(|| "custom_shader_3d `stage` must be a string".to_string())?;
    if stage != "scene_3d" {
        return Err(format!(
            "custom_shader_3d requires `stage: scene_3d`, found `{stage}`"
        ));
    }
    let path = map
        .get(serde_yaml_ng::Value::String("path".to_string()))
        .ok_or_else(|| "custom_shader_3d requires a `path` field".to_string())?
        .as_str()
        .ok_or_else(|| "custom_shader_3d `path` must be a string".to_string())?
        .to_string();
    let instances = match map.get(serde_yaml_ng::Value::String("instances".to_string())) {
        None => 64_u32,
        Some(value) => {
            let raw = value.as_u64().ok_or_else(|| {
                "custom_shader_3d `instances` must be a positive integer".to_string()
            })?;
            u32::try_from(raw)
                .map_err(|_| "custom_shader_3d `instances` exceeds u32 capacity".to_string())?
        }
    };
    let seed = match map.get(serde_yaml_ng::Value::String("seed".to_string())) {
        None => 0_u64,
        Some(value) => value
            .as_u64()
            .ok_or_else(|| "custom_shader_3d `seed` must be an unsigned integer".to_string())?,
    };
    let bounds_min = parse_vec3_of(map, "bounds_min", [-1.0, -1.0, -1.0])?;
    let bounds_max = parse_vec3_of(map, "bounds_max", [1.0, 1.0, 1.0])?;
    let size_world = match map.get(serde_yaml_ng::Value::String("size_world".to_string())) {
        None => 0.1,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "custom_shader_3d `size_world` must be a number".to_string())?,
    };
    let speed = match map.get(serde_yaml_ng::Value::String("speed".to_string())) {
        None => 0.25,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "custom_shader_3d `speed` must be a number".to_string())?,
    };
    let depth_test = match map.get(serde_yaml_ng::Value::String("depth_test".to_string())) {
        None => true,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "custom_shader_3d `depth_test` must be a boolean".to_string())?,
    };
    let params = parse_custom_shader_params(map)?;
    Ok(ShapeSpec::CustomShader3d {
        path,
        instances,
        seed,
        bounds_min,
        bounds_max,
        size_world,
        speed,
        params,
        depth_test,
    })
}

fn parse_model3d_shape(map: &serde_yaml_ng::Mapping) -> Result<ShapeSpec, String> {
    reject_unknown_keys(map, &["type", "path", "material", "instances"])?;
    let path = map
        .get(serde_yaml_ng::Value::String("path".to_string()))
        .ok_or_else(|| "model3d shape requires `path`".to_string())?
        .as_str()
        .ok_or_else(|| "model3d `path` must be a string".to_string())?
        .to_string();
    let lower = path.to_ascii_lowercase();
    let is_gltf = lower.ends_with(".gltf") || lower.ends_with(".glb");
    let material = match map.get(serde_yaml_ng::Value::String("material".to_string())) {
        Some(serde_yaml_ng::Value::Null) | None => {
            if is_gltf {
                None
            } else {
                return Err("model3d shape requires `material` for non-glTF models".to_string());
            }
        }
        Some(value) => Some(crate::scene3d::parse_material3d(value)?),
    };
    let instances = match map.get(serde_yaml_ng::Value::String("instances".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => Some(parse_model_instances(value)?),
    };
    Ok(ShapeSpec::Model3d {
        path,
        material,
        instances,
    })
}

fn parse_text3d_shape(map: &serde_yaml_ng::Mapping) -> Result<ShapeSpec, String> {
    reject_unknown_keys(
        map,
        &["type", "text", "extrude", "letter_spacing", "material"],
    )?;
    let text = map
        .get(serde_yaml_ng::Value::String("text".to_string()))
        .ok_or_else(|| "text3d shape requires `text`".to_string())?
        .as_str()
        .ok_or_else(|| "text3d `text` must be a string".to_string())?
        .to_string();
    let extrude = match map.get(serde_yaml_ng::Value::String("extrude".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => 1,
        Some(value) => value
            .as_u64()
            .ok_or_else(|| "text3d `extrude` must be a non-negative integer".to_string())?
            .try_into()
            .map_err(|_| "text3d `extrude` does not fit u32".to_string())?,
    };
    let letter_spacing = match map.get(serde_yaml_ng::Value::String("letter_spacing".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => 1,
        Some(value) => value
            .as_u64()
            .ok_or_else(|| "text3d `letter_spacing` must be a non-negative integer".to_string())?
            .try_into()
            .map_err(|_| "text3d `letter_spacing` does not fit u32".to_string())?,
    };
    let material_value = map
        .get(serde_yaml_ng::Value::String("material".to_string()))
        .ok_or_else(|| "text3d shape requires `material`".to_string())?;
    let material = crate::scene3d::parse_material3d(material_value)?;
    Ok(ShapeSpec::Text3d {
        text,
        extrude,
        letter_spacing,
        material,
    })
}

fn parse_instance_f64(value: &serde_yaml_ng::Value, what: &str) -> Result<f64, String> {
    let number = value
        .as_f64()
        .ok_or_else(|| format!("{what} must be a number"))?;
    if !number.is_finite() {
        return Err(format!("{what} must be finite, found {number}"));
    }
    Ok(number)
}

fn parse_instance_vec3(value: &serde_yaml_ng::Value, what: &str) -> Result<[f64; 3], String> {
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("{what} must be a [x, y, z] sequence"))?;
    if items.len() != 3 {
        return Err(format!("{what} must have exactly 3 numbers"));
    }
    Ok([
        parse_instance_f64(&items[0], what)?,
        parse_instance_f64(&items[1], what)?,
        parse_instance_f64(&items[2], what)?,
    ])
}

fn parse_instance_scale(value: &serde_yaml_ng::Value, what: &str) -> Result<[f64; 3], String> {
    if value.is_sequence() {
        let scale = parse_instance_vec3(value, what)?;
        if scale.contains(&0.0) {
            return Err(format!("{what} components must be non-zero"));
        }
        return Ok(scale);
    }
    let uniform = parse_instance_f64(value, what)?;
    if uniform == 0.0 {
        return Err(format!("{what} must be non-zero"));
    }
    Ok([uniform, uniform, uniform])
}

fn parse_instance_tint(value: &serde_yaml_ng::Value, what: &str) -> Result<[f64; 4], String> {
    if let Some(text) = value.as_str() {
        let rgb = parse_color(what, text).map_err(|error| format!("{what}: {error}"))?;
        let linear = crate::camera_optics::srgb_rgb_to_linear([
            f64::from(rgb.0[0]) / 255.0,
            f64::from(rgb.0[1]) / 255.0,
            f64::from(rgb.0[2]) / 255.0,
        ]);
        return Ok([linear[0], linear[1], linear[2], 1.0]);
    }
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("{what} must be a `#rrggbb` string or [r, g, b] / [r, g, b, a]"))?;
    if items.len() != 3 && items.len() != 4 {
        return Err(format!("{what} must have 3 or 4 numbers"));
    }
    let r = parse_instance_f64(&items[0], what)?;
    let g = parse_instance_f64(&items[1], what)?;
    let b = parse_instance_f64(&items[2], what)?;
    if r < 0.0 || g < 0.0 || b < 0.0 {
        return Err(format!("{what} RGB components must be >= 0"));
    }
    let a = if items.len() == 4 {
        let alpha = parse_instance_f64(&items[3], what)?;
        if !(0.0..=1.0).contains(&alpha) {
            return Err(format!("{what} alpha must be within [0, 1], found {alpha}"));
        }
        alpha
    } else {
        1.0
    };
    Ok([r, g, b, a])
}

fn parse_model_instance_item(
    value: &serde_yaml_ng::Value,
    index: usize,
) -> Result<ModelInstanceSpec, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| format!("instances.list[{index}] must be a mapping"))?;
    reject_unknown_keys_in(
        "instances.list item",
        map,
        &["pos", "scale", "rot_x", "rot_y", "rot_z", "tint"],
    )?;
    let key = |name: &str| map.get(serde_yaml_ng::Value::String(name.to_string()));
    let pos = parse_instance_vec3(
        key("pos").ok_or_else(|| format!("instances.list[{index}] requires `pos`"))?,
        &format!("instances.list[{index}].pos"),
    )?;
    let scale = match key("scale") {
        None | Some(serde_yaml_ng::Value::Null) => [1.0, 1.0, 1.0],
        Some(value) => parse_instance_scale(value, &format!("instances.list[{index}].scale"))?,
    };
    let angle = |name: &str| -> Result<f64, String> {
        match key(name) {
            None | Some(serde_yaml_ng::Value::Null) => Ok(0.0),
            Some(value) => parse_instance_f64(value, &format!("instances.list[{index}].{name}")),
        }
    };
    let tint = match key("tint") {
        None | Some(serde_yaml_ng::Value::Null) => [1.0, 1.0, 1.0, 1.0],
        Some(value) => parse_instance_tint(value, &format!("instances.list[{index}].tint"))?,
    };
    Ok(ModelInstanceSpec {
        pos,
        rot_x_deg: angle("rot_x")?,
        rot_y_deg: angle("rot_y")?,
        rot_z_deg: angle("rot_z")?,
        scale,
        tint,
    })
}

fn parse_model_instances(value: &serde_yaml_ng::Value) -> Result<Vec<ModelInstanceSpec>, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "model3d `instances` must be a mapping with `list` or `grid`".to_string())?;
    reject_unknown_keys_in("instances", map, &["list", "grid"])?;
    let list = map.get(serde_yaml_ng::Value::String("list".to_string()));
    let grid = map.get(serde_yaml_ng::Value::String("grid".to_string()));
    match (list, grid) {
        (Some(_), Some(_)) => {
            Err("model3d `instances` must specify exactly one of `list` or `grid`".to_string())
        }
        (Some(list), None) => {
            let items = list
                .as_sequence()
                .ok_or_else(|| "instances.list must be a sequence".to_string())?;
            if items.is_empty() {
                return Err("instances.list must contain at least one instance".to_string());
            }
            if items.len() > rastr_ir::v2::MAX_MESH_INSTANCES_V2 {
                return Err(format!(
                    "instances.list count {} exceeds maximum {}",
                    items.len(),
                    rastr_ir::v2::MAX_MESH_INSTANCES_V2
                ));
            }
            items
                .iter()
                .enumerate()
                .map(|(index, item)| parse_model_instance_item(item, index))
                .collect()
        }
        (None, Some(grid)) => parse_model_instance_grid(grid),
        (None, None) => {
            Err("model3d `instances` must specify exactly one of `list` or `grid`".to_string())
        }
    }
}

fn parse_model_instance_grid(
    value: &serde_yaml_ng::Value,
) -> Result<Vec<ModelInstanceSpec>, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "instances.grid must be a mapping".to_string())?;
    reject_unknown_keys_in(
        "instances.grid",
        map,
        &[
            "count", "spacing", "origin", "seed", "jitter", "scale", "tint",
        ],
    )?;
    let key = |name: &str| map.get(serde_yaml_ng::Value::String(name.to_string()));
    let count_value = key("count").ok_or_else(|| "instances.grid requires `count`".to_string())?;
    let count_items = count_value
        .as_sequence()
        .ok_or_else(|| "instances.grid `count` must be a [nx, ny, nz] sequence".to_string())?;
    if count_items.len() != 3 {
        return Err("instances.grid `count` must have exactly 3 integers".to_string());
    }
    let mut count = [0_u64; 3];
    for (axis, item) in count_items.iter().enumerate() {
        let n = item.as_u64().ok_or_else(|| {
            format!("instances.grid `count`[{axis}] must be a non-negative integer")
        })?;
        if n == 0 {
            return Err(format!(
                "instances.grid `count`[{axis}] must be >= 1, found 0"
            ));
        }
        count[axis] = n;
    }
    let total = count[0]
        .checked_mul(count[1])
        .and_then(|v| v.checked_mul(count[2]))
        .ok_or_else(|| "instances.grid `count` product overflows".to_string())?;
    let total_usize = usize::try_from(total)
        .map_err(|_| "instances.grid `count` product does not fit usize".to_string())?;
    if total_usize > rastr_ir::v2::MAX_MESH_INSTANCES_V2 {
        return Err(format!(
            "instances.grid count product {total_usize} exceeds maximum {}",
            rastr_ir::v2::MAX_MESH_INSTANCES_V2
        ));
    }
    let spacing = parse_instance_vec3(
        key("spacing").ok_or_else(|| "instances.grid requires `spacing`".to_string())?,
        "instances.grid.spacing",
    )?;
    let origin = match key("origin") {
        None | Some(serde_yaml_ng::Value::Null) => [0.0, 0.0, 0.0],
        Some(value) => parse_instance_vec3(value, "instances.grid.origin")?,
    };
    let seed = match key("seed") {
        None | Some(serde_yaml_ng::Value::Null) => 0_u64,
        Some(value) => value
            .as_u64()
            .ok_or_else(|| "instances.grid `seed` must be a non-negative integer".to_string())?,
    };
    let jitter = match key("jitter") {
        None | Some(serde_yaml_ng::Value::Null) => 0.0,
        Some(value) => {
            let amount = parse_instance_f64(value, "instances.grid.jitter")?;
            if amount < 0.0 {
                return Err(format!(
                    "instances.grid `jitter` must be >= 0, found {amount}"
                ));
            }
            amount
        }
    };
    let scale = match key("scale") {
        None | Some(serde_yaml_ng::Value::Null) => [1.0, 1.0, 1.0],
        Some(value) => parse_instance_scale(value, "instances.grid.scale")?,
    };
    let tint = match key("tint") {
        None | Some(serde_yaml_ng::Value::Null) => [1.0, 1.0, 1.0, 1.0],
        Some(value) => parse_instance_tint(value, "instances.grid.tint")?,
    };
    let mut rng = crate::sim::SplitMix64::new(seed);
    let mut instances = Vec::with_capacity(total_usize);
    for iz in 0..count[2] {
        for iy in 0..count[1] {
            for ix in 0..count[0] {
                let rx = rng.next_f64();
                let ry = rng.next_f64();
                let rz = rng.next_f64();
                let jitter_axis = |draw: f64, base: f64, step: f64, index: u64| -> f64 {
                    let jitter_offset = if jitter > 0.0 {
                        (draw * 2.0 - 1.0) * jitter
                    } else {
                        0.0
                    };
                    base + index as f64 * step + jitter_offset
                };
                instances.push(ModelInstanceSpec {
                    pos: [
                        jitter_axis(rx, origin[0], spacing[0], ix),
                        jitter_axis(ry, origin[1], spacing[1], iy),
                        jitter_axis(rz, origin[2], spacing[2], iz),
                    ],
                    rot_x_deg: 0.0,
                    rot_y_deg: 0.0,
                    rot_z_deg: 0.0,
                    scale,
                    tint,
                });
            }
        }
    }
    Ok(instances)
}

fn parse_video_shape(map: &serde_yaml_ng::Mapping) -> Result<ShapeSpec, String> {
    reject_unknown_keys(map, &["type", "path", "start_frame", "speed", "loop_clip"])?;
    let path = map
        .get(serde_yaml_ng::Value::String("path".to_string()))
        .ok_or_else(|| "video shape requires `path`".to_string())?
        .as_str()
        .ok_or_else(|| "video `path` must be a string".to_string())?
        .to_string();
    let start_frame = match map.get(serde_yaml_ng::Value::String("start_frame".to_string())) {
        None => 0,
        Some(value) => value
            .as_u64()
            .ok_or_else(|| "video `start_frame` must be a non-negative integer".to_string())?,
    };
    let speed = match map.get(serde_yaml_ng::Value::String("speed".to_string())) {
        None => Rational { num: 1, den: 1 },
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| "video `speed` must be a rational string like `1/1`".to_string())?;
            let Some((num_text, den_text)) = text.split_once('/') else {
                return Err(format!("video speed `{text}` must be `<num>/<den>`"));
            };
            let num: u32 = num_text
                .parse()
                .map_err(|_| format!("video speed numerator `{num_text}` is not a u32"))?;
            let den: u32 = den_text
                .parse()
                .map_err(|_| format!("video speed denominator `{den_text}` is not a u32"))?;
            if num == 0 || den == 0 {
                return Err("video speed numerator and denominator must be non-zero".to_string());
            }
            Rational { num, den }
        }
    };
    let loop_clip = match map.get(serde_yaml_ng::Value::String("loop_clip".to_string())) {
        None => false,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| "video `loop_clip` must be a boolean".to_string())?,
    };
    Ok(ShapeSpec::Video {
        path,
        start_frame,
        speed,
        loop_clip,
    })
}

fn parse_text_animator(value: &serde_yaml_ng::Value) -> Result<TextAnimator, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "text animator must be a mapping".to_string())?;
    for key in map.keys() {
        let Some(name) = key.as_str() else {
            return Err("text animator keys must be strings".to_string());
        };
        if !matches!(
            name,
            "unit"
                | "progress"
                | "stagger"
                | "opacity"
                | "scale"
                | "y_offset"
                | "color"
                | "selector_start"
        ) {
            return Err(format!(
                "unknown text animator field `{name}`; expected unit, progress, stagger, opacity, scale, y_offset, color, selector_start"
            ));
        }
    }
    let unit = match map.get(serde_yaml_ng::Value::String("unit".to_string())) {
        None => TextAnimatorUnit::Char,
        Some(value) => match value
            .as_str()
            .ok_or_else(|| "text animator `unit` must be a string".to_string())?
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "char" | "character" => TextAnimatorUnit::Char,
            "word" => TextAnimatorUnit::Word,
            other => {
                return Err(format!(
                    "unknown text animator unit `{other}`; expected char or word"
                ));
            }
        },
    };
    let progress = match map.get(serde_yaml_ng::Value::String("progress".to_string())) {
        None => AnimScalar::Static(1.0),
        Some(value) => serde_yaml_ng::from_value::<AnimScalar>(value.clone())
            .map_err(|error| format!("invalid text animator `progress`: {error}"))?,
    };
    let stagger = match map.get(serde_yaml_ng::Value::String("stagger".to_string())) {
        None => 0.0,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "text animator `stagger` must be a number".to_string())?,
    };
    let parse_range = |key: &str, default: [f64; 2]| -> Result<[f64; 2], String> {
        match map.get(serde_yaml_ng::Value::String(key.to_string())) {
            None | Some(serde_yaml_ng::Value::Null) => Ok(default),
            Some(value) => {
                let items = value
                    .as_sequence()
                    .ok_or_else(|| format!("text animator `{key}` must be [from, to]"))?;
                if items.len() != 2 {
                    return Err(format!("text animator `{key}` must have 2 numbers"));
                }
                Ok([
                    items[0]
                        .as_f64()
                        .ok_or_else(|| format!("text animator {key}[0] must be a number"))?,
                    items[1]
                        .as_f64()
                        .ok_or_else(|| format!("text animator {key}[1] must be a number"))?,
                ])
            }
        }
    };
    let selector_color = match map.get(serde_yaml_ng::Value::String("color".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| "text animator `color` must be a `#rrggbb` string".to_string())?;
            Some(parse_color("text animator.color", text).map_err(|error| error.to_string())?)
        }
    };
    let selector_start = match map.get(serde_yaml_ng::Value::String("selector_start".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => None,
        Some(value) => Some(
            serde_yaml_ng::from_value::<AnimScalar>(value.clone())
                .map_err(|error| format!("invalid text animator `selector_start`: {error}"))?,
        ),
    };
    Ok(TextAnimator {
        unit,
        progress,
        stagger,
        opacity: parse_range("opacity", [1.0, 1.0])?,
        scale: parse_range("scale", [1.0, 1.0])?,
        y_offset: parse_range("y_offset", [0.0, 0.0])?,
        selector_color,
        selector_start,
    })
}

fn parse_points(value: &serde_yaml_ng::Value) -> Result<Vec<[f64; 2]>, String> {
    let items = value
        .as_sequence()
        .ok_or_else(|| "polygon `points` must be a sequence of [x, y] pairs".to_string())?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let pair = item
            .as_sequence()
            .ok_or_else(|| "polygon point must be a [x, y] pair".to_string())?;
        if pair.len() != 2 {
            return Err("polygon point must have exactly 2 coordinates".to_string());
        }
        let x = pair[0]
            .as_f64()
            .ok_or_else(|| "polygon x must be a number".to_string())?;
        let y = pair[1]
            .as_f64()
            .ok_or_else(|| "polygon y must be a number".to_string())?;
        out.push([x, y]);
    }
    Ok(out)
}

fn reject_unknown_keys(map: &serde_yaml_ng::Mapping, allowed: &[&str]) -> Result<(), String> {
    reject_unknown_keys_in("shape", map, allowed)
}

fn reject_unknown_keys_in(
    context: &str,
    map: &serde_yaml_ng::Mapping,
    allowed: &[&str],
) -> Result<(), String> {
    for key in map.keys() {
        let Some(name) = key.as_str() else {
            return Err(format!("{context} keys must be strings"));
        };
        if !allowed.contains(&name) {
            return Err(format!(
                "unknown {context} field `{name}`; expected one of: {}",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

/// Mask / track-matte mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskMode {
    /// Use target shape coverage as alpha.
    Alpha,
    /// Legacy alias for inverted alpha (`inverted_alpha` in YAML).
    InvertedAlpha,
    /// Use inverted target shape coverage as alpha (`alpha_inverted` in YAML).
    AlphaInverted,
    /// Multiply coverage by target luminance.
    Luma,
    /// Multiply coverage by inverted target luminance (`luma_inverted` in YAML).
    LumaInverted,
}

/// Mask / track-matte declaration.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskSpec {
    /// Target element id whose shape/color drives the mask.
    pub target: String,
    /// Mask mode.
    pub mode: MaskMode,
}

/// Rasterizer sampling mode for transformed shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplingMode {
    /// 2x2 subpixel coverage sampling (anti-aliased).
    #[default]
    Bilinear,
    /// Single center-sample per pixel (nearest neighbor).
    Nearest,
}

/// A sampling target for a mask at a single pixel.
#[derive(Debug, Clone, Copy)]
pub struct MaskSampler<'a> {
    /// Target shape.
    pub shape: &'a ShapeSpec,
    /// Target world transform.
    pub world: Affine2D,
    /// Target dimension.
    pub dim: [f64; 2],
    /// Target fill color (used for Luma masks).
    pub rgb: Rgb,
    /// Mask mode.
    pub mode: MaskMode,
}

impl MaskSampler<'_> {
    /// Computes mask alpha at destination pixel center `(px, py)`.
    #[must_use]
    pub fn alpha_at(&self, px: f64, py: f64) -> f64 {
        let coverage = self
            .world
            .inverse()
            .map(|inverse| {
                let local = inverse.apply_point([px, py]);
                if shape_contains(self.shape, local, self.dim) {
                    1.0
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        let luma = || {
            let [r, g, b] = self.rgb.0;
            0.2126 * f64::from(r) / 255.0
                + 0.7152 * f64::from(g) / 255.0
                + 0.0722 * f64::from(b) / 255.0
        };
        match self.mode {
            MaskMode::Alpha => coverage,
            MaskMode::InvertedAlpha | MaskMode::AlphaInverted => 1.0 - coverage,
            MaskMode::Luma => coverage * luma(),
            MaskMode::LumaInverted => coverage * (1.0 - luma()),
        }
    }
}

/// Parameters for rasterizing one shape layer.
#[derive(Debug, Clone, Copy)]
pub struct LayerRenderParams<'a> {
    /// Shape primitive.
    pub shape: &'a ShapeSpec,
    /// World-space transform.
    pub world: Affine2D,
    /// Dimension `[w, h]` in local space.
    pub dim: [f64; 2],
    /// Fill color.
    pub rgb: Rgb,
    /// Layer opacity in `[0, 1]`.
    pub opacity: f64,
    /// Rasterizer sampling mode.
    pub sampling: SamplingMode,
    /// Optional mask.
    pub mask: Option<MaskSampler<'a>>,
}

/// Premultiplied RGBA image buffer in normalized `[0, 1]` channels.
///
/// Shapes with their own color/alpha content (text, images, SVG paths, video
/// frames, software 3D renders) produce this buffer locally, then the standard
/// affine layer rasterizer samples and composites it so transforms, opacity,
/// masks, blend modes, and effects apply uniformly.
#[derive(Debug, Clone, PartialEq)]
pub struct RgbaBuffer {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Row-major premultiplied RGBA pixels.
    pub pixels: Vec<[f64; 4]>,
}

impl RgbaBuffer {
    /// Allocates a transparent black RGBA buffer.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![[0.0; 4]; width.saturating_mul(height)],
        }
    }

    /// Returns true when the buffer has zero pixels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Sets a straight-alpha RGBA pixel (premultiplies internally), replacing
    /// any previous value.
    pub fn set_pixel_straight(&mut self, x: usize, y: usize, rgb: [f64; 3], alpha: f64) {
        if x >= self.width || y >= self.height {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        self.pixels[y * self.width + x] = [rgb[0] * a, rgb[1] * a, rgb[2] * a, a];
    }

    /// Blends a straight-alpha RGBA pixel over the existing premultiplied pixel.
    pub fn blend_pixel_straight(&mut self, x: usize, y: usize, rgb: [f64; 3], alpha: f64) {
        if x >= self.width || y >= self.height {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        if a <= 0.0 {
            return;
        }
        let dst = &mut self.pixels[y * self.width + x];
        let inv = 1.0 - a;
        dst[0] = rgb[0] * a + dst[0] * inv;
        dst[1] = rgb[1] * a + dst[1] * inv;
        dst[2] = rgb[2] * a + dst[2] * inv;
        dst[3] = a + dst[3] * inv;
    }

    /// Samples a premultiplied pixel by pixel coordinates (clamped nearest).
    #[must_use]
    pub fn pixel_nearest(&self, x: i64, y: i64) -> [f64; 4] {
        let cx = x.clamp(0, self.width.saturating_sub(1) as i64) as usize;
        let cy = y.clamp(0, self.height.saturating_sub(1) as i64) as usize;
        self.pixels[cy * self.width + cx]
    }

    /// Samples premultiplied RGBA at normalized local coordinates `(u, v)` in
    /// `[0, 1]` using bilinear interpolation with clamped edges.
    #[must_use]
    pub fn sample_normalized(&self, u: f64, v: f64) -> [f64; 4] {
        if self.is_empty() {
            return [0.0; 4];
        }
        let fx = (u.clamp(0.0, 1.0) * self.width as f64 - 0.5)
            .clamp(0.0, self.width.saturating_sub(1) as f64);
        let fy = (v.clamp(0.0, 1.0) * self.height as f64 - 0.5)
            .clamp(0.0, self.height.saturating_sub(1) as f64);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let p00 = self.pixels[y0 * self.width + x0];
        let p10 = self.pixels[y0 * self.width + x1];
        let p01 = self.pixels[y1 * self.width + x0];
        let p11 = self.pixels[y1 * self.width + x1];
        let mut out = [0.0; 4];
        for channel in 0..4 {
            let top = p00[channel] * (1.0 - tx) + p10[channel] * tx;
            let bottom = p01[channel] * (1.0 - tx) + p11[channel] * tx;
            out[channel] = top * (1.0 - ty) + bottom * ty;
        }
        out
    }
}

/// Rasterizes a premultiplied RGBA source buffer through a layer transform,
/// sampling with the requested mode and applying mask/opacity/weight.
pub fn rasterize_rgba_layer_into(
    buffer: &mut LayerBuffer,
    params: &LayerRenderParams<'_>,
    source: &RgbaBuffer,
    weight: f64,
) {
    let Some(inverse) = params.world.inverse() else {
        return;
    };
    let opacity = params.opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 || source.is_empty() || params.dim[0] <= 0.0 || params.dim[1] <= 0.0 {
        return;
    }
    for ly in 0..buffer.height {
        let py = (buffer.y0 + ly as i64) as f64 + 0.5;
        for lx in 0..buffer.width {
            let px = (buffer.x0 + lx as i64) as f64 + 0.5;
            let source_pixel = match params.sampling {
                SamplingMode::Nearest => {
                    let local = inverse.apply_point([px, py]);
                    fetch_rgba(source, local, params.dim)
                }
                SamplingMode::Bilinear => {
                    let offsets = [-0.25_f64, 0.25_f64];
                    let mut acc = [0.0_f64; 4];
                    for oy in offsets {
                        for ox in offsets {
                            let local = inverse.apply_point([px + ox, py + oy]);
                            let sample = fetch_rgba(source, local, params.dim);
                            for channel in 0..4 {
                                acc[channel] += sample[channel] * 0.25;
                            }
                        }
                    }
                    acc
                }
            };
            let mask_alpha = params
                .mask
                .as_ref()
                .map(|mask| mask.alpha_at(px, py))
                .unwrap_or(1.0);
            let scale = opacity * mask_alpha * weight;
            if scale <= 0.0 {
                continue;
            }
            let destination = &mut buffer.pixels[ly * buffer.width + lx];
            for channel in 0..4 {
                destination[channel] += source_pixel[channel] * scale;
            }
        }
    }
}

fn fetch_rgba(source: &RgbaBuffer, local: [f64; 2], dim: [f64; 2]) -> [f64; 4] {
    if local[0] < 0.0
        || local[1] < 0.0
        || local[0] > dim[0]
        || local[1] > dim[1]
        || dim[0] <= 0.0
        || dim[1] <= 0.0
    {
        return [0.0; 4];
    }
    let u = local[0] / dim[0];
    let v = local[1] / dim[1];
    source.sample_normalized(u, v)
}

/// Premultiplied RGBA layer buffer covering a clipped destination region.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerBuffer {
    /// Destination x origin (>= 0).
    pub x0: i64,
    /// Destination y origin (>= 0).
    pub y0: i64,
    /// Region width in pixels.
    pub width: usize,
    /// Region height in pixels.
    pub height: usize,
    /// Row-major premultiplied RGBA pixels.
    pub pixels: Vec<[f64; 4]>,
}

impl LayerBuffer {
    /// Allocates a zeroed layer buffer.
    #[must_use]
    pub fn new(x0: i64, y0: i64, width: usize, height: usize) -> Self {
        Self {
            x0,
            y0,
            width,
            height,
            pixels: vec![[0.0; 4]; width * height],
        }
    }

    /// Returns `(x0, y0, width, height)`.
    #[must_use]
    pub fn bounds(&self) -> (i64, i64, usize, usize) {
        (self.x0, self.y0, self.width, self.height)
    }
}

/// Opaque software canvas holding normalized RGB pixels (`[0, 1]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Canvas {
    /// Canvas width in pixels.
    pub width: usize,
    /// Canvas height in pixels.
    pub height: usize,
    /// Row-major normalized RGB pixels.
    pub pixels: Vec<[f64; 3]>,
}

impl Canvas {
    /// Creates a canvas filled with `background`.
    #[must_use]
    pub fn new(width: usize, height: usize, background: Rgb) -> Self {
        let bg = [
            f64::from(background.0[0]) / 255.0,
            f64::from(background.0[1]) / 255.0,
            f64::from(background.0[2]) / 255.0,
        ];
        Self {
            width,
            height,
            pixels: vec![bg; width * height],
        }
    }

    /// Fills a clipped integer rectangle with an opaque color.
    pub fn fill_rect(&mut self, x: i64, y: i64, w: i64, h: i64, rgb: Rgb) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x.saturating_add(w)).min(self.width as i64);
        let y1 = (y.saturating_add(h)).min(self.height as i64);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let color = [
            f64::from(rgb.0[0]) / 255.0,
            f64::from(rgb.0[1]) / 255.0,
            f64::from(rgb.0[2]) / 255.0,
        ];
        for py in y0..y1 {
            for px in x0..x1 {
                self.pixels[py as usize * self.width + px as usize] = color;
            }
        }
    }

    /// Blends a deterministic radial-falloff soft sprite (bokeh orb) centered
    /// at `center` with `radius` pixels, using source-over normal blending.
    ///
    /// The alpha profile is a smooth Gaussian-bokeh falloff
    /// [`soft_sprite_alpha`] of the normalized squared radius, exactly `0` at
    /// the bounding circle edge and peak `opacity` at the center. Pixels are
    /// processed in deterministic row-major order with the crate's `f64` math.
    pub fn blend_soft_sprite(&mut self, center: [f64; 2], radius: f64, rgb: Rgb, opacity: f64) {
        if !radius.is_finite() || radius <= 0.0 || !opacity.is_finite() || opacity <= 0.0 {
            return;
        }
        let x0 = (center[0] - radius).floor().max(0.0) as i64;
        let y0 = (center[1] - radius).floor().max(0.0) as i64;
        let x1 = (center[0] + radius).ceil().min(self.width as f64) as i64;
        let y1 = (center[1] + radius).ceil().min(self.height as f64) as i64;
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let color = [
            f64::from(rgb.0[0]) / 255.0,
            f64::from(rgb.0[1]) / 255.0,
            f64::from(rgb.0[2]) / 255.0,
        ];
        let radius_sq = radius * radius;
        for py in y0..y1 {
            for px in x0..x1 {
                let dx = px as f64 + 0.5 - center[0];
                let dy = py as f64 + 0.5 - center[1];
                let dist_sq = dx * dx + dy * dy;
                if dist_sq >= radius_sq {
                    continue;
                }
                let alpha = (opacity * soft_sprite_alpha(dist_sq / radius_sq)).clamp(0.0, 1.0);
                if alpha <= 1e-12 {
                    continue;
                }
                let index = py as usize * self.width + px as usize;
                for channel in 0..3 {
                    self.pixels[index][channel] = (self.pixels[index][channel] * (1.0 - alpha)
                        + color[channel] * alpha)
                        .clamp(0.0, 1.0);
                }
            }
        }
    }

    /// Composites a premultiplied RGBA layer over this canvas.
    pub fn composite_layer(&mut self, layer: &LayerBuffer, blend: BlendMode) {
        let canvas_w = self.width as i64;
        let canvas_h = self.height as i64;
        for ly in 0..layer.height {
            let py = layer.y0 + ly as i64;
            if py < 0 || py >= canvas_h {
                continue;
            }
            for lx in 0..layer.width {
                let px = layer.x0 + lx as i64;
                if px < 0 || px >= canvas_w {
                    continue;
                }
                let src = layer.pixels[ly * layer.width + lx];
                let alpha = src[3].clamp(0.0, 1.0);
                if alpha <= 1e-12 {
                    continue;
                }
                let dst_index = py as usize * self.width + px as usize;
                let dst = self.pixels[dst_index];
                let src_color = [
                    (src[0] / alpha).clamp(0.0, 1.0),
                    (src[1] / alpha).clamp(0.0, 1.0),
                    (src[2] / alpha).clamp(0.0, 1.0),
                ];
                let mut out = [0.0_f64; 3];
                for channel in 0..3 {
                    let blended = blend.blend_channel(src_color[channel], dst[channel]);
                    out[channel] = (dst[channel] * (1.0 - alpha) + blended * alpha).clamp(0.0, 1.0);
                }
                self.pixels[dst_index] = out;
            }
        }
    }

    /// Returns tightly packed u8 RGB bytes for a clipped region.
    #[must_use]
    pub fn region_rgb_bytes(&self, x0: i64, y0: i64, w: usize, h: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 3);
        for row in 0..h {
            let py = y0 + row as i64;
            for col in 0..w {
                let px = x0 + col as i64;
                let pixel = self.pixels[py as usize * self.width + px as usize];
                for channel in pixel {
                    out.push(quantize_channel(channel));
                }
            }
        }
        out
    }

    /// Mirrors already-emitted u8 bytes back into the f64 canvas so later
    /// compositing sees exactly the values an executor will see.
    pub fn quantize_region_from_bytes(
        &mut self,
        x0: i64,
        y0: i64,
        w: usize,
        h: usize,
        bytes: &[u8],
    ) {
        let mut index = 0_usize;
        for row in 0..h {
            let py = y0 + row as i64;
            for col in 0..w {
                let px = x0 + col as i64;
                let pixel = [
                    f64::from(bytes[index]) / 255.0,
                    f64::from(bytes[index + 1]) / 255.0,
                    f64::from(bytes[index + 2]) / 255.0,
                ];
                self.pixels[py as usize * self.width + px as usize] = pixel;
                index += 3;
            }
        }
    }

    /// Converts the full canvas to tightly packed u8 RGB bytes.
    #[must_use]
    pub fn to_rgb_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len() * 3);
        for pixel in &self.pixels {
            for channel in pixel {
                out.push(quantize_channel(*channel));
            }
        }
        out
    }

    /// Applies a full-canvas box blur (no-op for radius 0).
    pub fn box_blur(&mut self, radius: u32) -> Result<(), CompileError> {
        if radius == 0 {
            return Ok(());
        }
        let mut rgba: Vec<[f64; 4]> = self
            .pixels
            .iter()
            .map(|pixel| [pixel[0], pixel[1], pixel[2], 1.0])
            .collect();
        box_blur_premultiplied(&mut rgba, self.width, self.height, radius)?;
        for (index, pixel) in rgba.iter().enumerate() {
            self.pixels[index] = [
                pixel[0].clamp(0.0, 1.0),
                pixel[1].clamp(0.0, 1.0),
                pixel[2].clamp(0.0, 1.0),
            ];
        }
        Ok(())
    }

    /// Applies a full-canvas color grade.
    pub fn color_grade(&mut self, brightness: f64, contrast: f64, saturation: f64, gamma: f64) {
        for pixel in &mut self.pixels {
            let graded = grade_rgb_f64(*pixel, brightness, contrast, saturation, gamma);
            *pixel = graded;
        }
    }

    /// Returns a new canvas containing the element-wise average of `canvases`.
    pub fn average(
        canvases: &[Canvas],
        width: usize,
        height: usize,
    ) -> Result<Canvas, CompileError> {
        if canvases.is_empty() {
            return Err(CompileError::InvalidEffect {
                id: "<scene>".to_string(),
                message: "canvas average requires at least one sample".to_string(),
            });
        }
        let mut out = Canvas {
            width,
            height,
            pixels: vec![[0.0; 3]; width * height],
        };
        let weight = 1.0 / canvases.len() as f64;
        for canvas in canvases {
            if canvas.width != width || canvas.height != height {
                return Err(CompileError::InvalidEffect {
                    id: "<scene>".to_string(),
                    message: "canvas average sample dimensions mismatch".to_string(),
                });
            }
            for (target, sample) in out.pixels.iter_mut().zip(canvas.pixels.iter()) {
                for channel in 0..3 {
                    target[channel] += sample[channel] * weight;
                }
            }
        }
        Ok(out)
    }
}

fn quantize_channel(value: f64) -> u8 {
    if !value.is_finite() {
        return 0;
    }
    let scaled = (value.clamp(0.0, 1.0) * 255.0).round();
    scaled.clamp(0.0, 255.0) as u8
}

/// Total destination-pixel padding required by effects in a chain.
#[must_use]
pub fn effect_padding(effects: &[EffectSpec]) -> u32 {
    effects.iter().fold(0_u32, |acc, effect| {
        let extra = match effect {
            EffectSpec::BoxBlur { radius } => f64::from(*radius),
            EffectSpec::GaussianBlur { radius } => (radius * 1.5).ceil(),
            EffectSpec::Glow { radius, .. } => (radius * 1.5).ceil(),
            EffectSpec::UnsharpMask { radius, .. } => (radius * 1.5).ceil(),
            EffectSpec::DropShadow { offset, radius, .. } => {
                (radius * 1.5).ceil() + offset[0].abs().max(offset[1].abs())
            }
            EffectSpec::Stroke { width, .. } => width.ceil(),
            _ => 0.0,
        };
        let extra = if extra.is_finite() && extra > 0.0 {
            extra.min(512.0).ceil() as u32
        } else {
            0
        };
        acc.saturating_add(extra)
    })
}

/// Returns local-space axis-aligned bounds for a shape given element dims.
#[must_use]
pub fn shape_local_bounds(shape: &ShapeSpec, dim: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    let [w, h] = dim;
    match shape {
        ShapeSpec::Rect { .. }
        | ShapeSpec::Ellipse
        | ShapeSpec::GradientEllipse { .. }
        | ShapeSpec::Text { .. }
        | ShapeSpec::LinearGradient { .. }
        | ShapeSpec::Image { .. }
        | ShapeSpec::SvgPath { .. }
        | ShapeSpec::CustomShader3d { .. }
        | ShapeSpec::Model3d { .. }
        | ShapeSpec::Text3d { .. }
        | ShapeSpec::Video { .. } => ([0.0, 0.0], [w, h]),
        ShapeSpec::Circle => {
            let diameter = w.min(h);
            let cx = w * 0.5;
            let cy = h * 0.5;
            let radius = diameter * 0.5;
            ([cx - radius, cy - radius], [cx + radius, cy + radius])
        }
        ShapeSpec::Polygon { points } => {
            let mut min = [f64::INFINITY, f64::INFINITY];
            let mut max = [f64::NEG_INFINITY, f64::NEG_INFINITY];
            for point in points {
                min[0] = min[0].min(point[0]);
                min[1] = min[1].min(point[1]);
                max[0] = max[0].max(point[0]);
                max[1] = max[1].max(point[1]);
            }
            if !min[0].is_finite() || !max[0].is_finite() {
                ([0.0, 0.0], [0.0, 0.0])
            } else {
                (min, max)
            }
        }
    }
}

/// Tests whether local point lies inside the shape.
#[must_use]
pub fn shape_contains(shape: &ShapeSpec, local: [f64; 2], dim: [f64; 2]) -> bool {
    let [w, h] = dim;
    if w <= 0.0 || h <= 0.0 {
        return false;
    }
    let [x, y] = local;
    match shape {
        ShapeSpec::Rect { corner_radius } => {
            if x < 0.0 || y < 0.0 || x > w || y > h {
                return false;
            }
            let r = corner_radius.max(0.0).min(w * 0.5).min(h * 0.5);
            if r <= 0.0 {
                return true;
            }
            let (cx, cy) = if x < r && y < r {
                (r, r)
            } else if x > w - r && y < r {
                (w - r, r)
            } else if x < r && y > h - r {
                (r, h - r)
            } else if x > w - r && y > h - r {
                (w - r, h - r)
            } else {
                return true;
            };
            let dx = x - cx;
            let dy = y - cy;
            dx * dx + dy * dy <= r * r
        }
        ShapeSpec::Ellipse | ShapeSpec::GradientEllipse { .. } => {
            let rx = w * 0.5;
            let ry = h * 0.5;
            if rx <= 0.0 || ry <= 0.0 {
                return false;
            }
            let nx = (x - rx) / rx;
            let ny = (y - ry) / ry;
            nx * nx + ny * ny <= 1.0
        }
        ShapeSpec::Circle => {
            let radius = w.min(h) * 0.5;
            if radius <= 0.0 {
                return false;
            }
            let dx = x - w * 0.5;
            let dy = y - h * 0.5;
            dx * dx + dy * dy <= radius * radius
        }
        ShapeSpec::Polygon { points } => {
            if points.len() < 3 {
                return false;
            }
            let mut inside = false;
            let mut j = points.len() - 1;
            for i in 0..points.len() {
                let xi = points[i][0];
                let yi = points[i][1];
                let xj = points[j][0];
                let yj = points[j][1];
                if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
                    inside = !inside;
                }
                j = i;
            }
            inside
        }
        ShapeSpec::Text { .. }
        | ShapeSpec::LinearGradient { .. }
        | ShapeSpec::Image { .. }
        | ShapeSpec::SvgPath { .. }
        | ShapeSpec::CustomShader3d { .. }
        | ShapeSpec::Model3d { .. }
        | ShapeSpec::Text3d { .. }
        | ShapeSpec::Video { .. } => x >= 0.0 && y >= 0.0 && x <= w && y <= h,
    }
}

fn sample_coverage(
    inverse: &Affine2D,
    shape: &ShapeSpec,
    dim: [f64; 2],
    px: f64,
    py: f64,
    sampling: SamplingMode,
) -> f64 {
    match sampling {
        SamplingMode::Nearest => {
            let local = inverse.apply_point([px, py]);
            if shape_contains(shape, local, dim) {
                1.0
            } else {
                0.0
            }
        }
        SamplingMode::Bilinear => {
            let offsets = [-0.25_f64, 0.25_f64];
            let mut hits = 0_u32;
            for oy in offsets {
                for ox in offsets {
                    let local = inverse.apply_point([px + ox, py + oy]);
                    if shape_contains(shape, local, dim) {
                        hits += 1;
                    }
                }
            }
            f64::from(hits) / 4.0
        }
    }
}

/// Computes the clipped destination bounding box for a layer, expanded by
/// `padding` destination pixels.
pub fn layer_bounds(
    id: &str,
    shape: &ShapeSpec,
    world: Affine2D,
    dim: [f64; 2],
    canvas_width: u32,
    canvas_height: u32,
    padding: f64,
) -> Result<Option<(i64, i64, usize, usize)>, CompileError> {
    for row in &world.m {
        for value in row {
            if !value.is_finite() {
                return Err(CompileError::InvalidGeometry {
                    id: id.to_string(),
                    message: "world transform matrix contains non-finite values".to_string(),
                });
            }
        }
    }
    if dim[0] <= 0.0 || dim[1] <= 0.0 || world.inverse().is_none() {
        return Ok(None);
    }
    let (local_min, local_max) = shape_local_bounds(shape, dim);
    let corners = [
        world.apply_point(local_min),
        world.apply_point([local_max[0], local_min[1]]),
        world.apply_point(local_max),
        world.apply_point([local_min[0], local_max[1]]),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for corner in corners {
        if !corner[0].is_finite() || !corner[1].is_finite() {
            return Err(CompileError::InvalidGeometry {
                id: id.to_string(),
                message: "transformed shape bounds are non-finite".to_string(),
            });
        }
        min_x = min_x.min(corner[0]);
        min_y = min_y.min(corner[1]);
        max_x = max_x.max(corner[0]);
        max_y = max_y.max(corner[1]);
    }
    let cw = f64::from(canvas_width);
    let ch = f64::from(canvas_height);
    let pad = padding.max(0.0);
    let x0f = (min_x - pad).floor().clamp(0.0, cw);
    let y0f = (min_y - pad).floor().clamp(0.0, ch);
    let x1f = (max_x + pad).ceil().clamp(0.0, cw);
    let y1f = (max_y + pad).ceil().clamp(0.0, ch);
    if x1f <= x0f || y1f <= y0f {
        return Ok(None);
    }
    let x0 = x0f as i64;
    let y0 = y0f as i64;
    let width = (x1f - x0f) as usize;
    let height = (y1f - y0f) as usize;
    Ok(Some((x0, y0, width.max(1), height.max(1))))
}

/// Rasterizes one sample of a layer into `buffer`, accumulating with `weight`.
pub fn rasterize_layer_into(buffer: &mut LayerBuffer, params: &LayerRenderParams<'_>, weight: f64) {
    let Some(inverse) = params.world.inverse() else {
        return;
    };
    let opacity = params.opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 {
        return;
    }
    let color = [
        f64::from(params.rgb.0[0]) / 255.0,
        f64::from(params.rgb.0[1]) / 255.0,
        f64::from(params.rgb.0[2]) / 255.0,
    ];
    for ly in 0..buffer.height {
        let py = (buffer.y0 + ly as i64) as f64 + 0.5;
        for lx in 0..buffer.width {
            let px = (buffer.x0 + lx as i64) as f64 + 0.5;
            let coverage =
                sample_coverage(&inverse, params.shape, params.dim, px, py, params.sampling);
            if coverage <= 0.0 {
                continue;
            }
            let mask_alpha = params
                .mask
                .as_ref()
                .map(|mask| mask.alpha_at(px, py))
                .unwrap_or(1.0);
            let alpha = coverage * opacity * mask_alpha;
            if alpha <= 1e-12 {
                continue;
            }
            let destination = &mut buffer.pixels[ly * buffer.width + lx];
            destination[0] += color[0] * alpha * weight;
            destination[1] += color[1] * alpha * weight;
            destination[2] += color[2] * alpha * weight;
            destination[3] += alpha * weight;
        }
    }
}

/// Applies non-motion-blur effects to a premultiplied layer buffer in order.
pub fn apply_layer_effects(
    buffer: &mut LayerBuffer,
    effects: &[EffectSpec],
) -> Result<(), CompileError> {
    for effect in effects {
        match effect {
            EffectSpec::MotionBlur { .. } => {}
            _ => crate::effects::apply_rgba_effect(
                &mut buffer.pixels,
                buffer.width,
                buffer.height,
                effect,
            )?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_contains_rect_with_rounded_corners() {
        let shape = ShapeSpec::Rect { corner_radius: 2.0 };
        let dim = [10.0, 10.0];
        assert!(shape_contains(&shape, [5.0, 5.0], dim));
        assert!(!shape_contains(&shape, [0.2, 0.2], dim));
        assert!(shape_contains(&shape, [1.5, 1.5], dim));
        assert!(!shape_contains(&shape, [10.5, 5.0], dim));
    }

    #[test]
    fn shape_contains_ellipse_and_circle_and_polygon() {
        assert!(shape_contains(
            &ShapeSpec::Ellipse,
            [5.0, 5.0],
            [10.0, 10.0]
        ));
        assert!(!shape_contains(
            &ShapeSpec::Ellipse,
            [0.1, 0.1],
            [10.0, 10.0]
        ));
        assert!(shape_contains(&ShapeSpec::Circle, [5.0, 5.0], [10.0, 10.0]));
        let polygon = ShapeSpec::Polygon {
            points: vec![[0.0, 0.0], [10.0, 0.0], [5.0, 10.0]],
        };
        assert!(shape_contains(&polygon, [5.0, 3.0], [10.0, 10.0]));
        assert!(!shape_contains(&polygon, [0.5, 9.0], [10.0, 10.0]));
    }

    #[test]
    fn canvas_blends_premultiplied_layers() {
        let mut canvas = Canvas::new(1, 1, Rgb([0, 0, 0]));
        let mut layer = LayerBuffer::new(0, 0, 1, 1);
        // Half-alpha white source.
        layer.pixels[0] = [0.5, 0.5, 0.5, 0.5];
        canvas.composite_layer(&layer, BlendMode::Normal);
        assert_eq!(canvas.region_rgb_bytes(0, 0, 1, 1), vec![128, 128, 128]);
    }

    #[test]
    fn layer_bounds_clips_to_canvas_and_excludes_singular_transform() -> Result<(), CompileError> {
        let shape = ShapeSpec::Rect { corner_radius: 0.0 };
        let world = Affine2D::translation(-5.0, -5.0);
        let bounds =
            layer_bounds("x", &shape, world, [10.0, 10.0], 20, 20, 0.0)?.ok_or_else(|| {
                CompileError::InvalidGeometry {
                    id: "test".to_string(),
                    message: "expected bounds".to_string(),
                }
            })?;
        assert_eq!(bounds, (0, 0, 5, 5));

        let singular = Affine2D::scale(0.0, 1.0);
        assert!(layer_bounds("x", &shape, singular, [10.0, 10.0], 20, 20, 0.0)?.is_none());
        Ok(())
    }

    #[test]
    fn mask_modes_produce_exact_alpha_luma_and_inverted_pixels() {
        let shape = ShapeSpec::Rect { corner_radius: 0.0 };
        let world = Affine2D::identity();
        let dim = [10.0, 10.0];
        let rgb = Rgb([128, 64, 32]);
        let luma = 0.2126 * 128.0 / 255.0 + 0.7152 * 64.0 / 255.0 + 0.0722 * 32.0 / 255.0;
        let inside = [5.0, 5.0];
        let outside = [15.0, 5.0];
        for (mode, want_inside, want_outside) in [
            (MaskMode::Alpha, 1.0, 0.0),
            (MaskMode::AlphaInverted, 0.0, 1.0),
            (MaskMode::InvertedAlpha, 0.0, 1.0),
            (MaskMode::Luma, luma, 0.0),
            (MaskMode::LumaInverted, 1.0 - luma, 0.0),
        ] {
            let sampler = MaskSampler {
                shape: &shape,
                world,
                dim,
                rgb,
                mode,
            };
            assert!((sampler.alpha_at(inside[0], inside[1]) - want_inside).abs() < 1e-12);
            assert!((sampler.alpha_at(outside[0], outside[1]) - want_outside).abs() < 1e-12);
        }
    }

    #[test]
    fn soft_sprite_alpha_is_peak_centered_smooth_and_zero_at_radius() {
        let center = soft_sprite_alpha(0.0);
        assert!((center - 1.0).abs() < 1e-12, "center={center}");
        assert_eq!(soft_sprite_alpha(1.0), 0.0);
        assert_eq!(soft_sprite_alpha(1.5), 0.0);
        // Monotonically decreasing from center to edge.
        let mut previous = center;
        for step in 1..=40 {
            let r = step as f64 / 40.0;
            let value = soft_sprite_alpha(r * r);
            assert!(
                value <= previous + 1e-12,
                "profile must decay monotonically at r={r}: {value} > {previous}"
            );
            assert!((0.0..=1.0).contains(&value));
            previous = value;
        }
        // Smooth Gaussian core: the half-maximum sits well inside the disc and
        // the outer rim is soft rather than a hard step.
        let half_radius = (0..=400)
            .map(|i| i as f64 / 400.0)
            .find(|r| soft_sprite_alpha(r * r) <= 0.5)
            .unwrap_or(1.0);
        assert!(
            (0.2..0.75).contains(&half_radius),
            "half-max radius {half_radius} must look like a soft orb"
        );
        assert!(
            soft_sprite_alpha(0.95 * 0.95) < 0.05,
            "edge must fade smoothly to zero"
        );
    }

    #[test]
    fn blend_soft_sprite_matches_the_shared_profile_and_is_deterministic() {
        let mut canvas = Canvas::new(64, 64, Rgb([0, 0, 0]));
        canvas.blend_soft_sprite([32.5, 32.5], 20.0, Rgb([255, 128, 64]), 1.0);
        let center = canvas.pixels[32 * 64 + 32];
        assert!((center[0] - 1.0).abs() < 1e-12, "center={center:?}");
        assert!((center[1] - 128.0 / 255.0).abs() < 1e-9);
        // At the bounding circle the sprite contributes nothing.
        assert_eq!(
            canvas.pixels[32 * 64 + 53],
            [0.0, 0.0, 0.0],
            "pixel outside the bounding circle stays background"
        );
        // Monotonic radial falloff along the center row.
        let row: Vec<f64> = (32..=52).map(|x| canvas.pixels[32 * 64 + x][0]).collect();
        for pair in row.windows(2) {
            assert!(pair[1] <= pair[0] + 1e-12);
        }
        let mut again = Canvas::new(64, 64, Rgb([0, 0, 0]));
        again.blend_soft_sprite([32.5, 32.5], 20.0, Rgb([255, 128, 64]), 1.0);
        assert_eq!(canvas.pixels, again.pixels);
    }

    fn parse_shape_yaml(yaml: &str) -> Result<ShapeSpec, String> {
        serde_yaml_ng::from_str::<ShapeSpec>(yaml).map_err(|error| error.to_string())
    }

    fn svg_shape(data: &str) -> ShapeSpec {
        ShapeSpec::SvgPath {
            data: data.to_string(),
            fill: Some(Rgb([255, 255, 255])),
            stroke: Some(SvgStroke {
                color: Rgb([0, 0, 0]),
                width: 1.0,
            }),
            trim_start: None,
            trim_end: None,
            trim_offset: None,
            join: LineJoin::Miter,
            cap: LineCap::Butt,
            dash: Vec::new(),
            dash_offset: 0.0,
            morph_keyframes: Vec::new(),
        }
    }

    #[test]
    fn svg_path_yaml_parses_join_cap_dash_and_stroke_styles() -> Result<(), String> {
        let shape = parse_shape_yaml(
            "type: svg_path\ndata: \"M 0 0 L 10 0\"\nstroke:\n  color: \"#ffffff\"\n  width: 2\n  join: round\n  cap: square\ndash: [4, 2]\ndash_offset: 1.5\n",
        )?;
        shape.validate("line").map_err(|error| error.to_string())?;
        match &shape {
            ShapeSpec::SvgPath {
                data,
                join,
                cap,
                dash,
                dash_offset,
                morph_keyframes,
                ..
            } => {
                assert_eq!(data, "M 0 0 L 10 0");
                assert_eq!(*join, LineJoin::Round);
                assert_eq!(*cap, LineCap::Square);
                assert_eq!(dash, &vec![4.0, 2.0]);
                assert_eq!(*dash_offset, 1.5);
                assert!(morph_keyframes.is_empty());
            }
            other => return Err(format!("expected svg_path shape, got {other:?}")),
        }

        let keyframed = parse_shape_yaml(
            "type: svg_path\ndata:\n  - {frame: 0, data: \"M 0 0 L 10 0\"}\n  - {frame: 10, data: \"M 0 0 L 20 0\"}\nfill: \"#ffffff\"\n",
        )?;
        keyframed
            .validate("line")
            .map_err(|error| error.to_string())?;
        match &keyframed {
            ShapeSpec::SvgPath {
                data,
                morph_keyframes,
                join,
                cap,
                ..
            } => {
                assert_eq!(data, "M 0 0 L 10 0");
                assert_eq!(morph_keyframes.len(), 2);
                assert_eq!(morph_keyframes[0].frame, 0);
                assert_eq!(morph_keyframes[1].frame, 10);
                assert_eq!(morph_keyframes[1].data, "M 0 0 L 20 0");
                assert_eq!(*join, LineJoin::Miter);
                assert_eq!(*cap, LineCap::Butt);
            }
            other => return Err(format!("expected svg_path shape, got {other:?}")),
        }
        Ok(())
    }

    #[test]
    fn svg_path_yaml_rejects_unknown_keys_and_bad_parameters() {
        let invalid = [
            "type: svg_path\ndata: \"M 0 0 L 10 0\"\nfill: \"#ffffff\"\nglow: 2\n",
            "type: svg_path\ndata: \"M 0 0 L 10 0\"\nstroke:\n  color: \"#ffffff\"\n  glow: 1\n",
            "type: svg_path\ndata: \"M 0 0 L 10 0\"\nstroke:\n  color: \"#ffffff\"\n  join: pointy\n",
            "type: svg_path\ndata: \"M 0 0 L 10 0\"\nstroke:\n  color: \"#ffffff\"\n  cap: flat\n",
            "type: svg_path\ndata: \"M 0 0 L 10 0\"\nfill: \"#ffffff\"\ndash: [4, 2, 1]\n",
            "type: svg_path\ndata: \"M 0 0 L 10 0\"\nfill: \"#ffffff\"\ndash: [4, 0]\n",
            "type: svg_path\ndata: \"M 0 0 L 10 0\"\nfill: \"#ffffff\"\ndash_offset: .inf\n",
            "type: svg_path\ndata:\n  - {frame: 5, data: \"M 0 0 L 10 0\"}\n  - {frame: 5, data: \"M 0 0 L 20 0\"}\nfill: \"#ffffff\"\n",
            "type: svg_path\ndata:\n  - {frame: -1, data: \"M 0 0 L 10 0\"}\nfill: \"#ffffff\"\n",
            "type: svg_path\ndata:\n  - {frame: 0, data: \"M 0 0 L 10 0\"}\n  - {frame: 5, data: \"\"}\nfill: \"#ffffff\"\n",
            "type: svg_path\ndata: []\nfill: \"#ffffff\"\n",
            "type: svg_path\ndata:\n  - {frame: 0, data: \"M 0 0 L 10 0\", ease: linear}\nfill: \"#ffffff\"\n",
            "type: svg_path\ndata:\n  - {frame: 0, data: \"M 0 0 L 10 0\"}\n  - {frame: 5, data: \"M 0 0 C 0 0 10 0 10 10\"}\nfill: \"#ffffff\"\n",
            "type: svg_path\ndata: \"M 0\"\nfill: \"#ffffff\"\n",
        ];
        for yaml in invalid {
            assert!(
                parse_shape_yaml(yaml).is_err(),
                "invalid svg_path must fail loudly: {yaml}"
            );
        }
    }

    #[test]
    fn svg_path_at_morphs_keyframes_and_static_data_deterministically() -> Result<(), String> {
        let morphing = parse_shape_yaml(
            "type: svg_path\ndata:\n  - {frame: 0, data: \"M 0 0 L 10 0\"}\n  - {frame: 10, data: \"M 0 0 L 20 0\"}\nfill: \"#ffffff\"\n",
        )?;
        morphing
            .validate("line")
            .map_err(|error| error.to_string())?;
        let fps = Rational { num: 30, den: 1 };
        let at0 = morphing
            .svg_path_at(0.0, [0, 11], fps)
            .map_err(|error| error.to_string())?;
        assert_eq!(at0[0].points, vec![[0.0, 0.0], [10.0, 0.0]]);
        let at5 = morphing
            .svg_path_at(5.0, [0, 11], fps)
            .map_err(|error| error.to_string())?;
        assert_eq!(at5[0].points, vec![[0.0, 0.0], [15.0, 0.0]]);
        let at10 = morphing
            .svg_path_at(10.0, [0, 11], fps)
            .map_err(|error| error.to_string())?;
        assert_eq!(at10[0].points, vec![[0.0, 0.0], [20.0, 0.0]]);
        let at20 = morphing
            .svg_path_at(20.0, [0, 11], fps)
            .map_err(|error| error.to_string())?;
        assert_eq!(at20[0].points, vec![[0.0, 0.0], [20.0, 0.0]]);
        assert_eq!(
            morphing
                .svg_path_at(5.0, [0, 11], fps)
                .map_err(|error| error.to_string())?,
            at5
        );

        let static_shape = parse_shape_yaml(
            "type: svg_path\ndata: \"M 0 0 L 8 8\"\nstroke: {color: \"#ffffff\", width: 1}\n",
        )?;
        let flat = static_shape
            .svg_path_at(3.0, [0, 5], fps)
            .map_err(|error| error.to_string())?;
        assert_eq!(flat[0].points, vec![[0.0, 0.0], [8.0, 8.0]]);
        let rect = ShapeSpec::Rect { corner_radius: 0.0 };
        assert!(
            rect.svg_path_at(0.0, [0, 5], fps)
                .map_err(|error| error.to_string())?
                .is_empty()
        );
        assert!(matches!(
            static_shape.svg_path_at(0.0, [0, 5], Rational { num: 30, den: 0 }),
            Err(CompileError::ZeroFpsDenominator { .. })
        ));
        Ok(())
    }

    #[test]
    fn svg_path_direct_validation_rejects_bad_dash_and_morph_invariants() {
        let mut shape = svg_shape("M 0 0 L 10 0");
        assert!(shape.validate("x").is_ok());
        if let ShapeSpec::SvgPath { dash, .. } = &mut shape {
            *dash = vec![3.0];
        }
        assert!(shape.validate("x").is_err());

        let mut shape = svg_shape("M 0 0 L 10 0");
        if let ShapeSpec::SvgPath {
            morph_keyframes, ..
        } = &mut shape
        {
            morph_keyframes.push(SvgPathKeyframe {
                frame: 0,
                data: "M 0 0 L 5 0".to_string(),
            });
        }
        assert!(shape.validate("x").is_err());

        let mut shape = svg_shape("M 0 0 L 10 0");
        if let ShapeSpec::SvgPath {
            morph_keyframes, ..
        } = &mut shape
        {
            morph_keyframes.push(SvgPathKeyframe {
                frame: 0,
                data: "M 0 0 L 10 0".to_string(),
            });
        }
        assert!(shape.validate("x").is_ok());
        if let ShapeSpec::SvgPath {
            morph_keyframes, ..
        } = &mut shape
        {
            morph_keyframes.push(SvgPathKeyframe {
                frame: 0,
                data: "M 0 0 L 10 0".to_string(),
            });
        }
        assert!(shape.validate("x").is_err());
    }
}
