//! Declarative software 3D pipeline (camera, lights, OBJ models, shading).
//!
//! Everything here is pure safe Rust and deterministic: vector/matrix math uses
//! deterministic `sqrt_f64`/`sin_cos_deg` helpers from [`crate::math`], the OBJ
//! parser rejects malformed indices explicitly, and rasterization uses a
//! deterministic `f64` Z-buffer before writing a premultiplied RGBA buffer back
//! into the existing 2D compositor.

use crate::assets::{CompileAssets, load_obj_model};
use crate::camera_optics::{
    BloomSpec, HdrBloomSpec, LensSpec, NormalizedBloom, NormalizedHdrBloom, NormalizedLens,
    NormalizedShutter, ShutterSpec, ToneMap,
};
use crate::composite::{RgbaBuffer, ShapeSpec};
use crate::keyframes::{Curve, Keyframe, Track};
use crate::math::{pow_f64, sin_cos_deg, sqrt_f64};
use crate::spec::{AnimScalar, CompileError, NormalizedScene, parse_color};
use rastr_ir::{Rational, Rgb};
use serde::Deserialize;
use serde::de::{self, Deserializer};

/// 3D vector helper.
pub type Vec3 = [f64; 3];

/// Deterministic 3D vector addition.
#[must_use]
pub fn v_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Deterministic 3D vector subtraction.
#[must_use]
pub fn v_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Deterministic 3D vector scale.
#[must_use]
pub fn v_scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Deterministic 3D dot product.
#[must_use]
pub fn v_dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Deterministic 3D cross product.
#[must_use]
pub fn v_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Deterministic 3D vector normalization.
#[must_use]
pub fn v_normalize(a: Vec3) -> Vec3 {
    let len = sqrt_f64(v_dot(a, a));
    if len <= 1e-18 {
        [0.0, 0.0, 0.0]
    } else {
        [a[0] / len, a[1] / len, a[2] / len]
    }
}

/// 4x4 matrix in row-major order (column-vector convention).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    /// Row-major matrix entries.
    pub m: [[f64; 4]; 4],
}

impl Mat4 {
    /// Identity matrix.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Translation matrix.
    #[must_use]
    pub fn translation(t: Vec3) -> Self {
        let mut m = Self::identity();
        m.m[0][3] = t[0];
        m.m[1][3] = t[1];
        m.m[2][3] = t[2];
        m
    }

    /// Non-uniform scale matrix.
    #[must_use]
    pub fn scale(s: Vec3) -> Self {
        let mut m = Self::identity();
        m.m[0][0] = s[0];
        m.m[1][1] = s[1];
        m.m[2][2] = s[2];
        m
    }

    /// Rotation around X by degrees.
    #[must_use]
    pub fn rotation_x(degrees: f64) -> Self {
        let (s, c) = sin_cos_deg(degrees);
        Self {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, c, -s, 0.0],
                [0.0, s, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Rotation around Y by degrees.
    #[must_use]
    pub fn rotation_y(degrees: f64) -> Self {
        let (s, c) = sin_cos_deg(degrees);
        Self {
            m: [
                [c, 0.0, s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-s, 0.0, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Rotation around Z by degrees.
    #[must_use]
    pub fn rotation_z(degrees: f64) -> Self {
        let (s, c) = sin_cos_deg(degrees);
        Self {
            m: [
                [c, -s, 0.0, 0.0],
                [s, c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Matrix product `self * rhs`.
    #[must_use]
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [[0.0_f64; 4]; 4];
        for row in 0..4 {
            for col in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.m[row][k] * rhs.m[k][col];
                }
                out[row][col] = sum;
            }
        }
        Self { m: out }
    }

    /// Transforms a point (with translation).
    #[must_use]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        [
            self.m[0][0] * p[0] + self.m[0][1] * p[1] + self.m[0][2] * p[2] + self.m[0][3],
            self.m[1][0] * p[0] + self.m[1][1] * p[1] + self.m[1][2] * p[2] + self.m[1][3],
            self.m[2][0] * p[0] + self.m[2][1] * p[1] + self.m[2][2] * p[2] + self.m[2][3],
        ]
    }

    /// Transforms a direction (ignores translation).
    #[must_use]
    pub fn transform_direction(&self, p: Vec3) -> Vec3 {
        [
            self.m[0][0] * p[0] + self.m[0][1] * p[1] + self.m[0][2] * p[2],
            self.m[1][0] * p[0] + self.m[1][1] * p[1] + self.m[1][2] * p[2],
            self.m[2][0] * p[0] + self.m[2][1] * p[1] + self.m[2][2] * p[2],
        ]
    }

    /// Inverse of an affine 4x4 transform (bottom row `[0, 0, 0, 1]`).
    /// Returns `None` when the linear part is singular or non-finite.
    #[must_use]
    pub fn inverse_affine(&self) -> Option<Self> {
        if (self.m[3][0]).abs() > 1e-12
            || (self.m[3][1]).abs() > 1e-12
            || (self.m[3][2]).abs() > 1e-12
            || (self.m[3][3] - 1.0).abs() > 1e-12
        {
            return None;
        }
        let a = self.m[0][0];
        let b = self.m[0][1];
        let c = self.m[0][2];
        let d = self.m[1][0];
        let e = self.m[1][1];
        let f = self.m[1][2];
        let g = self.m[2][0];
        let h = self.m[2][1];
        let i = self.m[2][2];
        let c00 = e * i - f * h;
        let c01 = -(d * i - f * g);
        let c02 = d * h - e * g;
        let det = a * c00 + b * c01 + c * c02;
        if !det.is_finite() || det.abs() < 1e-18 {
            return None;
        }
        let inv_det = 1.0 / det;
        let r00 = c00 * inv_det;
        let r01 = -(b * i - c * h) * inv_det;
        let r02 = (b * f - c * e) * inv_det;
        let r10 = c01 * inv_det;
        let r11 = (a * i - c * g) * inv_det;
        let r12 = -(a * f - c * d) * inv_det;
        let r20 = c02 * inv_det;
        let r21 = -(a * h - b * g) * inv_det;
        let r22 = (a * e - b * d) * inv_det;
        let tx = -(r00 * self.m[0][3] + r01 * self.m[1][3] + r02 * self.m[2][3]);
        let ty = -(r10 * self.m[0][3] + r11 * self.m[1][3] + r12 * self.m[2][3]);
        let tz = -(r20 * self.m[0][3] + r21 * self.m[1][3] + r22 * self.m[2][3]);
        Some(Self {
            m: [
                [r00, r01, r02, tx],
                [r10, r11, r12, ty],
                [r20, r21, r22, tz],
                [0.0, 0.0, 0.0, 1.0],
            ],
        })
    }
}

/// 3D vector animation channel (static, tween, or keyframe track).
#[derive(Debug, Clone, PartialEq)]
pub enum AnimVec3 {
    /// Constant vector.
    Static(Vec3),
    /// Two-point tween with an explicit curve.
    CurveTween {
        /// Start vector at normalized progress 0.
        from: Vec3,
        /// End vector at normalized progress 1.
        to: Vec3,
        /// Easing curve.
        curve: Curve,
    },
    /// Full keyframe track.
    Track(Track<Vec3>),
}

impl AnimVec3 {
    /// Validates finite values and curves.
    pub fn validate(&self, id: &str, field: &str) -> Result<(), CompileError> {
        let check = |value: Vec3, label: &str| -> Result<(), CompileError> {
            for (i, component) in value.iter().enumerate() {
                if !component.is_finite() {
                    return Err(CompileError::NonFiniteNumber {
                        id: id.to_string(),
                        field: format!("{label}[{i}]"),
                        value: *component,
                    });
                }
            }
            Ok(())
        };
        match self {
            Self::Static(value) => check(*value, field),
            Self::CurveTween { from, to, curve } => {
                check(*from, &format!("{field}.from"))?;
                check(*to, &format!("{field}.to"))?;
                curve
                    .validate()
                    .map_err(|message| CompileError::InvalidCurve {
                        id: id.to_string(),
                        field: field.to_string(),
                        message,
                    })
            }
            Self::Track(track) => {
                for key in &track.keyframes {
                    check(key.value, field)?;
                    key.ease_out
                        .validate()
                        .map_err(|message| CompileError::InvalidCurve {
                            id: id.to_string(),
                            field: field.to_string(),
                            message,
                        })?;
                }
                Ok(())
            }
        }
    }
}

impl<'de> Deserialize<'de> for AnimVec3 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        parse_anim_vec3(&value).map_err(de::Error::custom)
    }
}

fn parse_anim_vec3(value: &serde_yaml_ng::Value) -> Result<AnimVec3, String> {
    if let Some(items) = value.as_sequence() {
        if items.len() != 3 {
            return Err(format!(
                "expected a 3-element vector `[x, y, z]`, found {} elements",
                items.len()
            ));
        }
        return Ok(AnimVec3::Static([
            vec3_number(&items[0], "vector[0]")?,
            vec3_number(&items[1], "vector[1]")?,
            vec3_number(&items[2], "vector[2]")?,
        ]));
    }
    if let Some(number) = value.as_f64() {
        return Ok(AnimVec3::Static([number, number, number]));
    }
    let map = value
        .as_mapping()
        .ok_or_else(|| "expected a 3-element vector, number, or mapping".to_string())?;
    if map.contains_key(serde_yaml_ng::Value::String("keyframes".to_string())) {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct TrackFields {
            keyframes: Vec<Keyframe<Vec3>>,
        }
        let fields: TrackFields =
            serde_yaml_ng::from_value(value.clone()).map_err(|e| e.to_string())?;
        let track = Track::new(fields.keyframes)?;
        return Ok(AnimVec3::Track(track));
    }
    let from_value = map
        .get(serde_yaml_ng::Value::String("from".to_string()))
        .ok_or_else(|| "missing required field `from`".to_string())?;
    let to_value = map
        .get(serde_yaml_ng::Value::String("to".to_string()))
        .ok_or_else(|| "missing required field `to`".to_string())?;
    let from = parse_vec3_value(from_value, "from")?;
    let to = parse_vec3_value(to_value, "to")?;
    let curve_value = map
        .get(serde_yaml_ng::Value::String("curve".to_string()))
        .or_else(|| map.get(serde_yaml_ng::Value::String("ease".to_string())));
    let curve = match curve_value {
        Some(value) => serde_yaml_ng::from_value::<Curve>(value.clone())
            .map_err(|e| format!("invalid curve: {e}"))?,
        None => Curve::Linear,
    };
    for key in map.keys() {
        let Some(name) = key.as_str() else {
            return Err("mapping keys must be strings".to_string());
        };
        if !matches!(name, "from" | "to" | "curve" | "ease") {
            return Err(format!(
                "unknown field `{name}`; expected from, to, curve, ease"
            ));
        }
    }
    Ok(AnimVec3::CurveTween { from, to, curve })
}

fn parse_vec3_value(value: &serde_yaml_ng::Value, what: &str) -> Result<Vec3, String> {
    let items = value
        .as_sequence()
        .ok_or_else(|| format!("field `{what}` must be a 3-element vector"))?;
    if items.len() != 3 {
        return Err(format!(
            "field `{what}` must have exactly 3 numbers, found {}",
            items.len()
        ));
    }
    Ok([
        vec3_number(&items[0], &format!("{what}[0]"))?,
        vec3_number(&items[1], &format!("{what}[1]"))?,
        vec3_number(&items[2], &format!("{what}[2]"))?,
    ])
}

fn vec3_number(value: &serde_yaml_ng::Value, what: &str) -> Result<f64, String> {
    value
        .as_f64()
        .ok_or_else(|| format!("{what} must be a number"))
}

pub(crate) fn sample_vec3(anim: &AnimVec3, time: f64, range: [u64; 2]) -> Vec3 {
    let u = crate::eval::normalized_progress_time(time, range[0], range[1]);
    match anim {
        AnimVec3::Static(value) => *value,
        AnimVec3::CurveTween { from, to, curve } => {
            let e = curve.apply(u);
            [
                from[0] + (to[0] - from[0]) * e,
                from[1] + (to[1] - from[1]) * e,
                from[2] + (to[2] - from[2]) * e,
            ]
        }
        AnimVec3::Track(track) => track.sample_f64(time),
    }
}

pub(crate) fn sample_scalar(
    anim: &AnimScalar,
    time: f64,
    range: [u64; 2],
    fps: Rational,
) -> Result<f64, CompileError> {
    crate::eval::sample_anim_scalar(anim, time, range, fps).map_err(|message| {
        CompileError::InvalidExpression {
            id: "<scalar>".to_string(),
            field: "expr".to_string(),
            message,
        }
    })
}

/// Camera declaration in YAML (`camera3d:`).
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera3dSpec {
    /// Camera position (default `[0, 0, 5]`).
    #[serde(default)]
    pub pos: Option<AnimVec3>,
    /// Look-at target (default `[0, 0, 0]`).
    #[serde(default)]
    pub target: Option<AnimVec3>,
    /// Up vector (default `[0, 1, 0]`).
    #[serde(default)]
    pub up: Option<AnimVec3>,
    /// Vertical field of view in degrees (default 45).
    #[serde(default)]
    pub fov_deg: Option<AnimScalar>,
    /// Near clip plane distance (default 0.1).
    #[serde(default)]
    pub near: Option<AnimScalar>,
    /// Far clip plane distance (default 100).
    #[serde(default)]
    pub far: Option<AnimScalar>,
    /// Optional depth-of-field blur settings (legacy screen-space model).
    #[serde(default)]
    pub dof: Option<DofSpec>,
    /// Camera exposure in EV stops (`2^ev`, default 0).
    #[serde(default)]
    pub exposure_ev: Option<f64>,
    /// Filmic tone-mapping curve (default `none`).
    #[serde(default)]
    pub tone_map: Option<ToneMap>,
    /// Optional physical shutter motion-blur settings.
    #[serde(default)]
    pub shutter: Option<ShutterSpec>,
    /// Optional physical thin-lens depth-of-field settings.
    #[serde(default)]
    pub lens: Option<LensSpec>,
    /// Optional linear HDR optical bloom settings.
    #[serde(default)]
    pub bloom: Option<BloomSpec>,
    /// Optional opt-in linear-HDR `hdr_bloom` settings (hard HDR threshold).
    #[serde(default)]
    pub hdr_bloom: Option<HdrBloomSpec>,
    /// Optional HDR environment map (Radiance `.hdr`) replacing studio IBL.
    #[serde(default)]
    pub environment: Option<EnvironmentSpec>,
}

/// Depth-of-field blur declaration on `camera3d`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DofSpec {
    /// Focus distance in camera depth units (default 10).
    #[serde(default = "default_dof_focus")]
    pub focus_distance: f64,
    /// Near blur range before focus (default 5).
    #[serde(default = "default_dof_near")]
    pub near_range: f64,
    /// Far blur range beyond focus (default 20).
    #[serde(default = "default_dof_far")]
    pub far_range: f64,
    /// Maximum blur radius in pixels (default 4).
    #[serde(default = "default_dof_blur")]
    pub max_blur: f64,
}

fn default_dof_focus() -> f64 {
    10.0
}
fn default_dof_near() -> f64 {
    5.0
}
fn default_dof_far() -> f64 {
    20.0
}
fn default_dof_blur() -> f64 {
    4.0
}

/// Validated depth-of-field settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedDof {
    /// Focus distance.
    pub focus_distance: f64,
    /// Near blur range.
    pub near_range: f64,
    /// Far blur range.
    pub far_range: f64,
    /// Maximum blur radius.
    pub max_blur: f64,
}

impl DofSpec {
    /// Validates depth-of-field settings.
    pub fn normalize(&self) -> Result<NormalizedDof, CompileError> {
        if !self.focus_distance.is_finite()
            || self.focus_distance <= 0.0
            || !self.near_range.is_finite()
            || self.near_range < 0.0
            || !self.far_range.is_finite()
            || self.far_range < 0.0
            || !self.max_blur.is_finite()
            || self.max_blur < 0.0
            || self.max_blur > 64.0
        {
            return Err(CompileError::InvalidGeometry {
                id: "<camera3d.dof>".to_string(),
                message: "dof requires focus_distance > 0, near_range >= 0, far_range >= 0, and 0 <= max_blur <= 64".to_string(),
            });
        }
        Ok(NormalizedDof {
            focus_distance: self.focus_distance,
            near_range: self.near_range,
            far_range: self.far_range,
            max_blur: self.max_blur,
        })
    }
}

/// Validated camera channels.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedCamera3d {
    /// Camera position channel.
    pub pos: AnimVec3,
    /// Look-at target channel.
    pub target: AnimVec3,
    /// Up vector channel.
    pub up: AnimVec3,
    /// Vertical field of view channel (degrees).
    pub fov_deg: AnimScalar,
    /// Near plane channel.
    pub near: AnimScalar,
    /// Far plane channel.
    pub far: AnimScalar,
    /// Optional depth-of-field settings (legacy).
    pub dof: Option<NormalizedDof>,
    /// Camera exposure in EV stops.
    pub exposure_ev: f64,
    /// Filmic tone-mapping curve.
    pub tone_map: ToneMap,
    /// Optional physical shutter settings.
    pub shutter: Option<NormalizedShutter>,
    /// Optional physical thin-lens settings.
    pub lens: Option<NormalizedLens>,
    /// Optional linear HDR optical bloom settings.
    pub bloom: Option<NormalizedBloom>,
    /// Optional opt-in linear-HDR `hdr_bloom` settings.
    pub hdr_bloom: Option<NormalizedHdrBloom>,
}

impl Default for NormalizedCamera3d {
    fn default() -> Self {
        Self {
            pos: AnimVec3::Static([0.0, 0.0, 5.0]),
            target: AnimVec3::Static([0.0, 0.0, 0.0]),
            up: AnimVec3::Static([0.0, 1.0, 0.0]),
            fov_deg: AnimScalar::Static(45.0),
            near: AnimScalar::Static(0.1),
            far: AnimScalar::Static(100.0),
            dof: None,
            exposure_ev: 0.0,
            tone_map: ToneMap::None,
            shutter: None,
            lens: None,
            bloom: None,
            hdr_bloom: None,
        }
    }
}

impl NormalizedCamera3d {
    /// Returns true when any physical camera/optics feature is active and the
    /// linear HDR camera pipeline must run instead of the legacy direct path.
    #[must_use]
    pub fn uses_physical_optics(&self) -> bool {
        self.exposure_ev.abs() > 1.0e-12
            || self.tone_map != ToneMap::None
            || self
                .shutter
                .as_ref()
                .is_some_and(|shutter| shutter.samples > 1)
            || self.lens.is_some()
            || self.bloom.is_some()
            || self.hdr_bloom.is_some()
    }
}

impl Camera3dSpec {
    /// Normalizes and validates camera channels at rational frame rate `fps`.
    pub fn normalize(&self, fps: Rational) -> Result<NormalizedCamera3d, CompileError> {
        let default = NormalizedCamera3d::default();
        if self.dof.is_some() && self.lens.is_some() {
            return Err(CompileError::InvalidGeometry {
                id: "<camera3d>".to_string(),
                message: "camera3d.dof and camera3d.lens cannot be combined; use lens for physical thin-lens depth of field".to_string(),
            });
        }
        let exposure_ev = self.exposure_ev.unwrap_or(0.0);
        if !exposure_ev.is_finite() || !(-30.0..=30.0).contains(&exposure_ev) {
            return Err(CompileError::InvalidGeometry {
                id: "<camera3d>".to_string(),
                message: format!(
                    "camera3d.exposure_ev must be finite and within [-30, 30], found {exposure_ev}"
                ),
            });
        }
        let camera = NormalizedCamera3d {
            pos: self.pos.clone().unwrap_or(default.pos),
            target: self.target.clone().unwrap_or(default.target),
            up: self.up.clone().unwrap_or(default.up),
            fov_deg: self.fov_deg.clone().unwrap_or(default.fov_deg),
            near: self.near.clone().unwrap_or(default.near),
            far: self.far.clone().unwrap_or(default.far),
            dof: match &self.dof {
                Some(dof) => Some(dof.normalize()?),
                None => None,
            },
            exposure_ev,
            tone_map: self.tone_map.unwrap_or_default(),
            shutter: match &self.shutter {
                Some(shutter) => Some(shutter.normalize()?),
                None => None,
            },
            lens: match &self.lens {
                Some(lens) => Some(lens.normalize()?),
                None => None,
            },
            bloom: match &self.bloom {
                Some(bloom) => Some(bloom.normalize()?),
                None => None,
            },
            hdr_bloom: match &self.hdr_bloom {
                Some(hdr_bloom) => Some(hdr_bloom.normalize()?),
                None => None,
            },
        };
        validate_camera(&camera, 0.0, [0, 1], fps)?;
        Ok(camera)
    }
}

pub(crate) fn validate_camera(
    camera: &NormalizedCamera3d,
    time: f64,
    range: [u64; 2],
    fps: Rational,
) -> Result<(), CompileError> {
    let id = "<camera3d>";
    camera.pos.validate(id, "camera3d.pos")?;
    camera.target.validate(id, "camera3d.target")?;
    camera.up.validate(id, "camera3d.up")?;
    let fov = sample_scalar(&camera.fov_deg, time, range, fps)?;
    if !fov.is_finite() || fov <= 0.0 || fov >= 180.0 {
        return Err(CompileError::InvalidGeometry {
            id: id.to_string(),
            message: format!("camera3d fov_deg must be within (0, 180), found {fov}"),
        });
    }
    let near = sample_scalar(&camera.near, time, range, fps)?;
    let far = sample_scalar(&camera.far, time, range, fps)?;
    if !near.is_finite() || near <= 0.0 {
        return Err(CompileError::InvalidGeometry {
            id: id.to_string(),
            message: format!("camera3d near must be finite and > 0, found {near}"),
        });
    }
    if !far.is_finite() || far <= near {
        return Err(CompileError::InvalidGeometry {
            id: id.to_string(),
            message: format!("camera3d far {far} must be finite and greater than near {near}"),
        });
    }
    if let Some(lens) = &camera.lens {
        if let Some(channel) = &lens.focus_distance {
            let focus = sample_scalar(channel, time, range, fps)?;
            if !focus.is_finite() || focus <= lens.focal_length_mm {
                return Err(CompileError::InvalidGeometry {
                    id: "<camera3d.lens>".to_string(),
                    message: format!(
                        "lens.focus_distance at time {time} must be finite and > focal_length_mm ({}), found {focus}",
                        lens.focal_length_mm
                    ),
                });
            }
        }
        // If focus_distance is None the lens uses autofocus (center or target);
        // that field is validated elsewhere (compile_3d_physical or spec validate).
    }
    Ok(())
}

/// Directional light declaration.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectionalLightSpec {
    /// Direction pointing toward the light.
    pub dir: Vec3,
    /// Light color `#rrggbb`.
    #[serde(default = "default_light_color")]
    pub color: String,
    /// Light intensity multiplier.
    #[serde(default = "default_intensity")]
    pub intensity: f64,
    /// Whether IR v0.2 PBR shading casts a deterministic soft shadow map.
    #[serde(default)]
    pub cast_shadow: Option<bool>,
    /// Directional shadow-map edge length in texels (`32..=2048`).
    #[serde(default)]
    pub shadow_map_size: Option<u32>,
}

/// Default range for point lights declared without an explicit `range`.
pub const DEFAULT_POINT_LIGHT_RANGE: f64 = 10.0;
/// Default range for spot lights declared without an explicit `range`.
pub const DEFAULT_SPOT_LIGHT_RANGE: f64 = 10.0;
/// Default inner cone half-angle (degrees) for spot lights.
pub const DEFAULT_SPOT_INNER_ANGLE_DEG: f64 = 20.0;
/// Default outer cone half-angle (degrees) for spot lights.
pub const DEFAULT_SPOT_OUTER_ANGLE_DEG: f64 = 35.0;

/// Point light declaration.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointLightSpec {
    /// Light position in world space.
    pub pos: Vec3,
    /// Light color `#rrggbb`.
    #[serde(default = "default_light_color")]
    pub color: String,
    /// Light intensity multiplier.
    #[serde(default = "default_intensity")]
    pub intensity: f64,
    /// Optional finite range cutoff (`> 0`); defaults to
    /// [`DEFAULT_POINT_LIGHT_RANGE`] when omitted by PBR helpers.
    #[serde(default)]
    pub range: Option<f64>,
}

/// Spot light declaration.
///
/// The light is positioned at `pos`, points at `target`, and emits within a
/// cone defined by `inner_angle_deg` (full intensity inside) and
/// `outer_angle_deg` (zero outside) half-angles in degrees.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpotLightSpec {
    /// Light position in world space.
    pub pos: Vec3,
    /// World-space look-at target (must differ from `pos`).
    pub target: Vec3,
    /// Light color `#rrggbb`.
    #[serde(default = "default_light_color")]
    pub color: String,
    /// Light intensity multiplier.
    #[serde(default = "default_intensity")]
    pub intensity: f64,
    /// Range cutoff (`> 0`).
    #[serde(default = "default_spot_range")]
    pub range: f64,
    /// Inner cone half-angle in degrees (`0 < inner <= outer`).
    #[serde(default = "default_spot_inner_angle_deg")]
    pub inner_angle_deg: f64,
    /// Outer cone half-angle in degrees (`inner <= outer <= 180`).
    #[serde(default = "default_spot_outer_angle_deg")]
    pub outer_angle_deg: f64,
}

fn default_spot_range() -> f64 {
    DEFAULT_SPOT_LIGHT_RANGE
}

fn default_spot_inner_angle_deg() -> f64 {
    DEFAULT_SPOT_INNER_ANGLE_DEG
}

fn default_spot_outer_angle_deg() -> f64 {
    DEFAULT_SPOT_OUTER_ANGLE_DEG
}

/// Validated spot light with parsed RGB color and validated cone geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedSpotLight {
    /// World position.
    pub pos: Vec3,
    /// World-space look-at target.
    pub target: Vec3,
    /// RGB color in `[0, 1]`.
    pub color: [f64; 3],
    /// Intensity multiplier.
    pub intensity: f64,
    /// Finite range cutoff (`> 0`).
    pub range: f64,
    /// Inner cone half-angle in degrees.
    pub inner_angle_deg: f64,
    /// Outer cone half-angle in degrees.
    pub outer_angle_deg: f64,
}

/// Backend-mirror point light parameters for `rastr_backend::pbr::PointLightPbr`.
///
/// `rastr-compiler` cannot depend on `rastr-backend`; these fields match the
/// PBR point light struct field-for-field so the lowering/emitter layer can map
/// them directly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointLightPbrParams {
    /// World position.
    pub pos: Vec3,
    /// Linear RGB color in `[0, 1]`.
    pub color: [f64; 3],
    /// Intensity multiplier.
    pub intensity: f64,
    /// Finite range cutoff (`> 0`).
    pub range: f64,
}

/// Backend-mirror spot light parameters for `rastr_backend::pbr::SpotLightPbr`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotLightPbrParams {
    /// World position.
    pub pos: Vec3,
    /// World-space look-at target.
    pub target: Vec3,
    /// Linear RGB color in `[0, 1]`.
    pub color: [f64; 3],
    /// Intensity multiplier.
    pub intensity: f64,
    /// Finite range cutoff (`> 0`).
    pub range: f64,
    /// Inner cone half-angle in degrees.
    pub inner_angle_deg: f64,
    /// Outer cone half-angle in degrees.
    pub outer_angle_deg: f64,
}

impl PointLightSpec {
    /// Validates the point light and returns backend-mirror PBR parameters.
    pub fn pbr_params(&self) -> Result<PointLightPbrParams, CompileError> {
        let normalized = LightSpec::Point(self.clone()).normalize()?;
        let (pos, color, intensity, range) = match normalized {
            NormalizedLight::Point {
                pos,
                color,
                intensity,
                range,
            } => (pos, color, intensity, range),
            other => {
                return Err(CompileError::InvalidGeometry {
                    id: "<lights>".to_string(),
                    message: format!("expected normalized point light, got {other:?}"),
                });
            }
        };
        Ok(PointLightPbrParams {
            pos,
            color,
            intensity,
            range,
        })
    }
}

impl SpotLightSpec {
    /// Validates and normalizes the spot light declaration.
    pub fn normalize(&self) -> Result<NormalizedSpotLight, CompileError> {
        let err = |message: String| CompileError::InvalidGeometry {
            id: "<lights>".to_string(),
            message,
        };
        for (i, component) in self.pos.iter().enumerate() {
            if !component.is_finite() {
                return Err(err(format!("spot light pos[{i}] must be finite")));
            }
        }
        for (i, component) in self.target.iter().enumerate() {
            if !component.is_finite() {
                return Err(err(format!("spot light target[{i}] must be finite")));
            }
        }
        let dir = v_normalize(v_sub(self.target, self.pos));
        if v_dot(dir, dir) <= 1e-12 {
            return Err(err(
                "spot light target must differ from pos (zero cone direction)".to_string(),
            ));
        }
        let color = parse_color("lights.color", &self.color).map(rgb_to_f64)?;
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(err(format!(
                "light intensity must be finite and >= 0, found {}",
                self.intensity
            )));
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err(err(format!(
                "spot light range must be finite and > 0, found {}",
                self.range
            )));
        }
        if !self.inner_angle_deg.is_finite()
            || !self.outer_angle_deg.is_finite()
            || self.inner_angle_deg <= 0.0
            || self.inner_angle_deg > self.outer_angle_deg
            || self.outer_angle_deg > 180.0
        {
            return Err(err(format!(
                "spot light angles must satisfy 0 < inner_angle_deg <= outer_angle_deg <= 180, found inner={} outer={}",
                self.inner_angle_deg, self.outer_angle_deg
            )));
        }
        Ok(NormalizedSpotLight {
            pos: self.pos,
            target: self.target,
            color,
            intensity: self.intensity,
            range: self.range,
            inner_angle_deg: self.inner_angle_deg,
            outer_angle_deg: self.outer_angle_deg,
        })
    }

    /// Validates the spot light and returns backend-mirror PBR parameters.
    pub fn pbr_params(&self) -> Result<SpotLightPbrParams, CompileError> {
        let normalized = self.normalize()?;
        Ok(SpotLightPbrParams {
            pos: normalized.pos,
            target: normalized.target,
            color: normalized.color,
            intensity: normalized.intensity,
            range: normalized.range,
            inner_angle_deg: normalized.inner_angle_deg,
            outer_angle_deg: normalized.outer_angle_deg,
        })
    }
}

impl NormalizedSpotLight {
    /// Returns backend-mirror PBR parameters for this normalized spot light.
    #[must_use]
    pub fn pbr_params(&self) -> SpotLightPbrParams {
        SpotLightPbrParams {
            pos: self.pos,
            target: self.target,
            color: self.color,
            intensity: self.intensity,
            range: self.range,
            inner_angle_deg: self.inner_angle_deg,
            outer_angle_deg: self.outer_angle_deg,
        }
    }
}

/// Free-function helper deriving PBR point light parameters from a spec.
pub fn point_light_pbr_params(spec: &PointLightSpec) -> Result<PointLightPbrParams, CompileError> {
    spec.pbr_params()
}

/// Free-function helper deriving PBR spot light parameters from a spec.
pub fn spot_light_pbr_params(spec: &SpotLightSpec) -> Result<SpotLightPbrParams, CompileError> {
    spec.pbr_params()
}

/// Ambient light declaration.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmbientLightSpec {
    /// Light color `#rrggbb`.
    #[serde(default = "default_light_color")]
    pub color: String,
    /// Light intensity multiplier.
    #[serde(default = "default_intensity")]
    pub intensity: f64,
}

fn default_light_color() -> String {
    "#ffffff".to_string()
}

fn default_intensity() -> f64 {
    1.0
}

/// Scene light declaration.
#[derive(Debug, Clone, PartialEq)]
pub enum LightSpec {
    /// Infinite directional light.
    Directional(DirectionalLightSpec),
    /// Positional point light.
    Point(PointLightSpec),
    /// Positional spot light.
    Spot(SpotLightSpec),
    /// Uniform ambient light.
    Ambient(AmbientLightSpec),
    /// HDR environment map light (`path` + optional `intensity`).
    Environment(EnvironmentSpec),
}

impl<'de> Deserialize<'de> for LightSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        let map = value
            .as_mapping()
            .ok_or_else(|| de::Error::custom("light must be a mapping with `type`"))?;
        let kind = map
            .get(serde_yaml_ng::Value::String("type".to_string()))
            .and_then(serde_yaml_ng::Value::as_str)
            .ok_or_else(|| de::Error::custom("light requires a string `type` field"))?;
        let mut fields = map.clone();
        fields.remove(serde_yaml_ng::Value::String("type".to_string()));
        let payload = serde_yaml_ng::Value::Mapping(fields);
        let parsed = match kind {
            "directional" => serde_yaml_ng::from_value::<DirectionalLightSpec>(payload)
                .map(LightSpec::Directional),
            "point" => serde_yaml_ng::from_value::<PointLightSpec>(payload).map(LightSpec::Point),
            "spot" => serde_yaml_ng::from_value::<SpotLightSpec>(payload).map(LightSpec::Spot),
            "ambient" => {
                serde_yaml_ng::from_value::<AmbientLightSpec>(payload).map(LightSpec::Ambient)
            }
            "environment" => {
                serde_yaml_ng::from_value::<EnvironmentSpec>(payload).map(LightSpec::Environment)
            }
            other => Err(de::Error::custom(format!(
                "unknown light type `{other}`; expected directional, point, spot, ambient, or environment"
            ))),
        };
        parsed.map_err(de::Error::custom)
    }
}

/// Validated light with parsed RGB color.
#[derive(Debug, Clone, PartialEq)]
pub enum NormalizedLight {
    /// Directional light: unit direction toward light, color, intensity.
    Directional {
        /// Normalized direction toward the light.
        dir: Vec3,
        /// RGB color in `[0, 1]`.
        color: [f64; 3],
        /// Intensity multiplier.
        intensity: f64,
        /// Whether IR v0.2 PBR shading casts a deterministic soft shadow map.
        cast_shadow: bool,
        /// Directional shadow-map edge length in texels.
        shadow_map_size: u32,
    },
    /// Point light: world position, color, intensity, and range cutoff.
    Point {
        /// World position.
        pos: Vec3,
        /// RGB color in `[0, 1]`.
        color: [f64; 3],
        /// Intensity multiplier.
        intensity: f64,
        /// Finite range cutoff (`> 0`).
        range: f64,
    },
    /// Spot light: world position, target, color, intensity, range, cone angles.
    Spot(NormalizedSpotLight),
    /// Ambient light: color, intensity.
    Ambient {
        /// RGB color in `[0, 1]`.
        color: [f64; 3],
        /// Intensity multiplier.
        intensity: f64,
    },
    /// HDR environment light.
    Environment(NormalizedEnvironment),
}

pub(crate) fn rgb_to_f64(rgb: Rgb) -> [f64; 3] {
    [
        f64::from(rgb.0[0]) / 255.0,
        f64::from(rgb.0[1]) / 255.0,
        f64::from(rgb.0[2]) / 255.0,
    ]
}

impl LightSpec {
    /// Validates and normalizes a light declaration.
    pub fn normalize(&self) -> Result<NormalizedLight, CompileError> {
        let err = |message: String| CompileError::InvalidGeometry {
            id: "<lights>".to_string(),
            message,
        };
        let check_color = |text: &str| -> Result<[f64; 3], CompileError> {
            parse_color("lights.color", text).map(rgb_to_f64)
        };
        let check_intensity = |intensity: f64| -> Result<f64, CompileError> {
            if !intensity.is_finite() || intensity < 0.0 {
                return Err(err(format!(
                    "light intensity must be finite and >= 0, found {intensity}"
                )));
            }
            Ok(intensity)
        };
        match self {
            Self::Directional(spec) => {
                for (i, component) in spec.dir.iter().enumerate() {
                    if !component.is_finite() {
                        return Err(err(format!("light dir[{i}] must be finite")));
                    }
                }
                let dir = v_normalize(spec.dir);
                if v_dot(dir, dir) <= 1e-12 {
                    return Err(err("directional light dir must be non-zero".to_string()));
                }
                let shadow_map_size = spec.shadow_map_size.unwrap_or(512);
                if !(32..=2048).contains(&shadow_map_size) {
                    return Err(err(format!(
                        "directional light shadow_map_size {shadow_map_size} must be within 32..=2048"
                    )));
                }
                Ok(NormalizedLight::Directional {
                    dir,
                    color: check_color(&spec.color)?,
                    intensity: check_intensity(spec.intensity)?,
                    cast_shadow: spec.cast_shadow.unwrap_or(false),
                    shadow_map_size,
                })
            }
            Self::Point(spec) => {
                for (i, component) in spec.pos.iter().enumerate() {
                    if !component.is_finite() {
                        return Err(err(format!("light pos[{i}] must be finite")));
                    }
                }
                if let Some(range) = spec.range {
                    if !range.is_finite() || range <= 0.0 {
                        return Err(err(format!(
                            "point light range must be finite and > 0, found {range}"
                        )));
                    }
                }
                let range = spec.range.unwrap_or(DEFAULT_POINT_LIGHT_RANGE);
                if !range.is_finite() || range <= 0.0 {
                    return Err(err(format!(
                        "point light range must be finite and > 0, found {range}"
                    )));
                }
                Ok(NormalizedLight::Point {
                    pos: spec.pos,
                    color: check_color(&spec.color)?,
                    intensity: check_intensity(spec.intensity)?,
                    range,
                })
            }
            Self::Spot(spec) => Ok(NormalizedLight::Spot(spec.normalize()?)),
            Self::Ambient(spec) => Ok(NormalizedLight::Ambient {
                color: check_color(&spec.color)?,
                intensity: check_intensity(spec.intensity)?,
            }),
            Self::Environment(spec) => Ok(NormalizedLight::Environment(spec.normalize()?)),
        }
    }
}

/// Optional scene depth fog declaration.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FogSpec {
    /// Fog color `#rrggbb`.
    pub color: String,
    /// Distance where fog starts.
    pub near: f64,
    /// Distance where fog is fully opaque.
    pub far: f64,
}

/// Validated fog state.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedFog {
    /// RGB fog color.
    pub color: [f64; 3],
    /// Near distance.
    pub near: f64,
    /// Far distance.
    pub far: f64,
}

impl FogSpec {
    /// Validates and normalizes fog settings.
    pub fn normalize(&self) -> Result<NormalizedFog, CompileError> {
        let err = |message: String| CompileError::InvalidGeometry {
            id: "<fog>".to_string(),
            message,
        };
        if !self.near.is_finite()
            || !self.far.is_finite()
            || self.far <= self.near
            || self.near < 0.0
        {
            return Err(err(format!(
                "fog near/far must be finite with 0 <= near < far, found near={} far={}",
                self.near, self.far
            )));
        }
        let color = parse_color("fog.color", &self.color).map(rgb_to_f64)?;
        Ok(NormalizedFog {
            color,
            near: self.near,
            far: self.far,
        })
    }
}

/// 3D transform channels for an element (`transform3d:`).
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transform3dSpec {
    /// Model translation.
    #[serde(default)]
    pub pos: Option<AnimVec3>,
    /// X rotation in degrees.
    #[serde(default)]
    pub rot_x: Option<AnimScalar>,
    /// Y rotation in degrees.
    #[serde(default)]
    pub rot_y: Option<AnimScalar>,
    /// Z rotation in degrees.
    #[serde(default)]
    pub rot_z: Option<AnimScalar>,
    /// Non-uniform scale vector.
    #[serde(default)]
    pub scale: Option<AnimVec3>,
    /// Optional keyframe track block.
    #[serde(default)]
    pub track: Option<Transform3dTrackSpec>,
}

/// Keyframe tracks for 3D transform channels.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transform3dTrackSpec {
    /// Position track.
    #[serde(default)]
    pub pos: Option<Track<Vec3>>,
    /// X rotation track.
    #[serde(default)]
    pub rot_x: Option<Track<f64>>,
    /// Y rotation track.
    #[serde(default)]
    pub rot_y: Option<Track<f64>>,
    /// Z rotation track.
    #[serde(default)]
    pub rot_z: Option<Track<f64>>,
    /// Scale track.
    #[serde(default)]
    pub scale: Option<Track<Vec3>>,
}

/// Validated 3D transform channels.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedTransform3d {
    /// Translation channel.
    pub pos: AnimVec3,
    /// X rotation channel.
    pub rot_x: AnimScalar,
    /// Y rotation channel.
    pub rot_y: AnimScalar,
    /// Z rotation channel.
    pub rot_z: AnimScalar,
    /// Scale channel.
    pub scale: AnimVec3,
}

impl Default for NormalizedTransform3d {
    fn default() -> Self {
        Self {
            pos: AnimVec3::Static([0.0, 0.0, 0.0]),
            rot_x: AnimScalar::Static(0.0),
            rot_y: AnimScalar::Static(0.0),
            rot_z: AnimScalar::Static(0.0),
            scale: AnimVec3::Static([1.0, 1.0, 1.0]),
        }
    }
}

fn resolve_vec3_channel(
    id: &str,
    field: &str,
    inline: Option<&AnimVec3>,
    track: Option<&Track<Vec3>>,
) -> Result<Option<AnimVec3>, CompileError> {
    match (inline, track) {
        (Some(_), Some(_)) => Err(CompileError::ConflictingChannel {
            id: id.to_string(),
            field: field.to_string(),
            sources: format!("`transform3d.{field}` and `transform3d.track.{field}`"),
        }),
        (Some(value), None) => Ok(Some(value.clone())),
        (None, Some(track)) => Ok(Some(AnimVec3::Track(track.clone()))),
        (None, None) => Ok(None),
    }
}

fn resolve_scalar3d_channel(
    id: &str,
    field: &str,
    inline: Option<&AnimScalar>,
    track: Option<&Track<f64>>,
) -> Result<Option<AnimScalar>, CompileError> {
    match (inline, track) {
        (Some(_), Some(_)) => Err(CompileError::ConflictingChannel {
            id: id.to_string(),
            field: field.to_string(),
            sources: format!("`transform3d.{field}` and `transform3d.track.{field}`"),
        }),
        (Some(value), None) => Ok(Some(value.clone())),
        (None, Some(track)) => Ok(Some(AnimScalar::Track(track.clone()))),
        (None, None) => Ok(None),
    }
}

impl Transform3dSpec {
    /// Resolves and validates 3D transform channels.
    pub fn normalize(&self, id: &str) -> Result<NormalizedTransform3d, CompileError> {
        let default = NormalizedTransform3d::default();
        let track = self.track.as_ref();
        let pos = resolve_vec3_channel(
            id,
            "pos",
            self.pos.as_ref(),
            track.and_then(|t| t.pos.as_ref()),
        )?
        .unwrap_or(default.pos);
        let rot_x = resolve_scalar3d_channel(
            id,
            "rot_x",
            self.rot_x.as_ref(),
            track.and_then(|t| t.rot_x.as_ref()),
        )?
        .unwrap_or(default.rot_x);
        let rot_y = resolve_scalar3d_channel(
            id,
            "rot_y",
            self.rot_y.as_ref(),
            track.and_then(|t| t.rot_y.as_ref()),
        )?
        .unwrap_or(default.rot_y);
        let rot_z = resolve_scalar3d_channel(
            id,
            "rot_z",
            self.rot_z.as_ref(),
            track.and_then(|t| t.rot_z.as_ref()),
        )?
        .unwrap_or(default.rot_z);
        let scale = resolve_vec3_channel(
            id,
            "scale",
            self.scale.as_ref(),
            track.and_then(|t| t.scale.as_ref()),
        )?
        .unwrap_or(default.scale);
        let normalized = NormalizedTransform3d {
            pos,
            rot_x,
            rot_y,
            rot_z,
            scale,
        };
        normalized.pos.validate(id, "transform3d.pos")?;
        normalized.scale.validate(id, "transform3d.scale")?;
        // Validate scalar channels (rotation finite / curves valid).
        validate_scalar_3d(id, "transform3d.rot_x", &normalized.rot_x)?;
        validate_scalar_3d(id, "transform3d.rot_y", &normalized.rot_y)?;
        validate_scalar_3d(id, "transform3d.rot_z", &normalized.rot_z)?;
        Ok(normalized)
    }
}

fn validate_scalar_3d(id: &str, field: &str, anim: &AnimScalar) -> Result<(), CompileError> {
    match anim {
        AnimScalar::Static(value) => {
            if !value.is_finite() {
                return Err(CompileError::NonFiniteNumber {
                    id: id.to_string(),
                    field: field.to_string(),
                    value: *value,
                });
            }
            Ok(())
        }
        AnimScalar::Tween { from, to, curve } => {
            for value in [*from, *to] {
                if !value.is_finite() {
                    return Err(CompileError::NonFiniteNumber {
                        id: id.to_string(),
                        field: field.to_string(),
                        value,
                    });
                }
            }
            curve
                .validate()
                .map_err(|message| CompileError::InvalidCurve {
                    id: id.to_string(),
                    field: field.to_string(),
                    message,
                })
        }
        AnimScalar::Track(track) => {
            for key in &track.keyframes {
                if !key.value.is_finite() {
                    return Err(CompileError::NonFiniteNumber {
                        id: id.to_string(),
                        field: field.to_string(),
                        value: key.value,
                    });
                }
                key.ease_out
                    .validate()
                    .map_err(|message| CompileError::InvalidCurve {
                        id: id.to_string(),
                        field: field.to_string(),
                        message,
                    })?;
            }
            Ok(())
        }
        AnimScalar::Expr { .. } => Ok(()),
    }
}

/// Shading model for 3D materials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shading {
    /// Face-normal diffuse shading (hard faceted look).
    Flat,
    /// Smooth interpolated-normal Lambert diffuse shading.
    Lambert,
    /// Lambert diffuse plus Blinn-Phong specular highlights.
    BlinnPhong,
}

/// 3D material declaration (legacy Blinn-Phong and IR v0.2 PBR fields).
#[derive(Debug, Clone, PartialEq)]
pub struct Material3d {
    /// Base color.
    pub base_color: Rgb,
    /// Shading model (legacy v0.1 software renderer).
    pub shading: Shading,
    /// Specular exponent (`> 0`) used by BlinnPhong (legacy v0.1 path).
    pub shininess: f64,
    /// Metallic factor in `[0, 1]` for IR v0.2 GGX PBR shading.
    pub metallic: f64,
    /// Perceptual roughness in `[0.02, 1]` for IR v0.2 GGX PBR shading.
    pub roughness: f64,
    /// Linear emissive color emitted by IR v0.2 PBR shading.
    pub emissive: Rgb,
    /// Optional base-color texture path (sRGB, relative to scene dir).
    pub base_color_texture: Option<String>,
    /// Optional metallic-roughness texture path (linear: G roughness, B metallic).
    pub metallic_roughness_texture: Option<String>,
    /// Optional tangent-space normal map path (linear RGB).
    pub normal_map: Option<String>,
    /// Normal-map strength multiplier (`>= 0`).
    pub normal_scale: f64,
}

/// Resolves a YAML material override or derives a legacy material from a
/// glTF model's embedded PBR factors when the override is omitted.
pub(crate) fn resolve_material3d(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
    material: Option<&Material3d>,
) -> Result<Material3d, CompileError> {
    if let Some(material) = material {
        return Ok(material.clone());
    }
    let model = crate::assets::load_gltf_model(assets, id, path)?;
    let gltf = &model.material;
    let base = [
        crate::camera_optics::linear_to_srgb(gltf.base_color_factor[0]),
        crate::camera_optics::linear_to_srgb(gltf.base_color_factor[1]),
        crate::camera_optics::linear_to_srgb(gltf.base_color_factor[2]),
    ];
    Ok(Material3d {
        base_color: Rgb([
            (base[0] * 255.0).round().clamp(0.0, 255.0) as u8,
            (base[1] * 255.0).round().clamp(0.0, 255.0) as u8,
            (base[2] * 255.0).round().clamp(0.0, 255.0) as u8,
        ]),
        shading: Shading::BlinnPhong,
        shininess: 32.0,
        metallic: gltf.metallic_factor,
        roughness: gltf.roughness_factor.clamp(0.02, 1.0),
        emissive: Rgb([0, 0, 0]),
        base_color_texture: None,
        metallic_roughness_texture: None,
        normal_map: None,
        normal_scale: gltf.normal_scale,
    })
}

/// Parses a 3D material mapping strictly.
pub fn parse_material3d(value: &serde_yaml_ng::Value) -> Result<Material3d, String> {
    let map = value
        .as_mapping()
        .ok_or_else(|| "model3d `material` must be a mapping".to_string())?;
    for key in map.keys() {
        let Some(name) = key.as_str() else {
            return Err("model3d material keys must be strings".to_string());
        };
        if !matches!(
            name,
            "base_color"
                | "shading"
                | "shininess"
                | "metallic"
                | "roughness"
                | "emissive"
                | "base_color_texture"
                | "metallic_roughness_texture"
                | "normal_map"
                | "normal_scale"
        ) {
            return Err(format!(
                "unknown model3d material field `{name}`; expected base_color, shading, shininess, metallic, roughness, emissive, base_color_texture, metallic_roughness_texture, normal_map, normal_scale"
            ));
        }
    }
    let base_text = map
        .get(serde_yaml_ng::Value::String("base_color".to_string()))
        .ok_or_else(|| "model3d material requires `base_color`".to_string())?
        .as_str()
        .ok_or_else(|| "model3d material `base_color` must be a `#rrggbb` string".to_string())?;
    let base_color = parse_color("shape.model3d.material.base_color", base_text)
        .map_err(|error| error.to_string())?;
    let shading = match map.get(serde_yaml_ng::Value::String("shading".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => Shading::BlinnPhong,
        Some(value) => parse_shading(
            value
                .as_str()
                .ok_or_else(|| "model3d material `shading` must be a string".to_string())?,
        )?,
    };
    let shininess = match map.get(serde_yaml_ng::Value::String("shininess".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => 32.0,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "model3d material `shininess` must be a number".to_string())?,
    };
    if !shininess.is_finite() || shininess <= 0.0 {
        return Err(format!(
            "model3d material `shininess` must be finite and > 0, found {shininess}"
        ));
    }
    let metallic = match map.get(serde_yaml_ng::Value::String("metallic".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => 0.0,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "model3d material `metallic` must be a number".to_string())?,
    };
    if !metallic.is_finite() || !(0.0..=1.0).contains(&metallic) {
        return Err(format!(
            "model3d material `metallic` must be finite and within [0, 1], found {metallic}"
        ));
    }
    let roughness = match map.get(serde_yaml_ng::Value::String("roughness".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => 0.5,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "model3d material `roughness` must be a number".to_string())?,
    };
    if !roughness.is_finite() || !(0.02..=1.0).contains(&roughness) {
        return Err(format!(
            "model3d material `roughness` must be finite and within [0.02, 1], found {roughness}"
        ));
    }
    let emissive = match map.get(serde_yaml_ng::Value::String("emissive".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => Rgb([0, 0, 0]),
        Some(value) => {
            let text = value.as_str().ok_or_else(|| {
                "model3d material `emissive` must be a `#rrggbb` string".to_string()
            })?;
            parse_color("shape.model3d.material.emissive", text)
                .map_err(|error| error.to_string())?
        }
    };
    let parse_optional_texture = |key: &str| -> Result<Option<String>, String> {
        match map.get(serde_yaml_ng::Value::String(key.to_string())) {
            None | Some(serde_yaml_ng::Value::Null) => Ok(None),
            Some(value) => {
                let text = value
                    .as_str()
                    .ok_or_else(|| format!("model3d material `{key}` must be a path string"))?;
                if text.trim().is_empty() || text.contains('\0') {
                    return Err(format!(
                        "model3d material `{key}` must be a non-empty path without NUL bytes"
                    ));
                }
                Ok(Some(text.to_string()))
            }
        }
    };
    let base_color_texture = parse_optional_texture("base_color_texture")?;
    let metallic_roughness_texture = parse_optional_texture("metallic_roughness_texture")?;
    let normal_map = parse_optional_texture("normal_map")?;
    let normal_scale = match map.get(serde_yaml_ng::Value::String("normal_scale".to_string())) {
        None | Some(serde_yaml_ng::Value::Null) => 1.0,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "model3d material `normal_scale` must be a number".to_string())?,
    };
    if !normal_scale.is_finite() || normal_scale < 0.0 {
        return Err(format!(
            "model3d material `normal_scale` must be finite and >= 0, found {normal_scale}"
        ));
    }
    Ok(Material3d {
        base_color,
        shading,
        shininess,
        metallic,
        roughness,
        emissive,
        base_color_texture,
        metallic_roughness_texture,
        normal_map,
        normal_scale,
    })
}

/// Validated HDR environment declaration (`camera3d.environment` or a
/// `lights: [{type: environment}]` entry).
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedEnvironment {
    /// Path to a Radiance `.hdr` file relative to the scene directory.
    pub path: String,
    /// Non-negative radiance intensity multiplier.
    pub intensity: f64,
}

/// Raw HDR environment declaration accepted as a string path or mapping.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentSpec {
    /// Path to a Radiance `.hdr` file relative to the scene directory.
    pub path: String,
    /// Non-negative radiance intensity multiplier (default 1.0).
    pub intensity: f64,
}

impl EnvironmentSpec {
    /// Validates and normalizes the environment declaration.
    pub fn normalize(&self) -> Result<NormalizedEnvironment, CompileError> {
        if self.path.trim().is_empty() || self.path.contains('\0') {
            return Err(CompileError::InvalidGeometry {
                id: "<environment>".to_string(),
                message: "environment path must be a non-empty path without NUL bytes".to_string(),
            });
        }
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(CompileError::InvalidGeometry {
                id: "<environment>".to_string(),
                message: format!(
                    "environment intensity must be finite and >= 0, found {}",
                    self.intensity
                ),
            });
        }
        Ok(NormalizedEnvironment {
            path: self.path.clone(),
            intensity: self.intensity,
        })
    }
}

impl<'de> Deserialize<'de> for EnvironmentSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_yaml_ng::Value::deserialize(deserializer)?;
        if let Some(path) = value.as_str() {
            return Ok(Self {
                path: path.to_string(),
                intensity: 1.0,
            });
        }
        let map = value.as_mapping().ok_or_else(|| {
            serde::de::Error::custom(
                "environment must be a path string or mapping `{ path, intensity }`",
            )
        })?;
        for key in map.keys() {
            let name = key
                .as_str()
                .ok_or_else(|| serde::de::Error::custom("environment keys must be strings"))?;
            if !matches!(name, "path" | "intensity") {
                return Err(serde::de::Error::custom(format!(
                    "unknown environment field `{name}`; expected path, intensity"
                )));
            }
        }
        let path = map
            .get(serde_yaml_ng::Value::String("path".to_string()))
            .ok_or_else(|| serde::de::Error::custom("environment requires `path`"))?
            .as_str()
            .ok_or_else(|| serde::de::Error::custom("environment `path` must be a string"))?
            .to_string();
        let intensity = match map.get(serde_yaml_ng::Value::String("intensity".to_string())) {
            None | Some(serde_yaml_ng::Value::Null) => 1.0,
            Some(value) => value.as_f64().ok_or_else(|| {
                serde::de::Error::custom("environment `intensity` must be a number")
            })?,
        };
        Ok(Self { path, intensity })
    }
}

fn parse_shading(name: &str) -> Result<Shading, String> {
    match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "flat" => Ok(Shading::Flat),
        "lambert" => Ok(Shading::Lambert),
        "blinn_phong" | "blinnphong" => Ok(Shading::BlinnPhong),
        other => Err(format!(
            "unknown model3d shading `{other}`; expected Flat, Lambert, or BlinnPhong"
        )),
    }
}

/// One triangulated OBJ face vertex.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjTriangle {
    /// World/local positions of the three corners.
    pub positions: [Vec3; 3],
    /// Normals for the three corners (computed face normal if `vn` absent).
    pub normals: [Vec3; 3],
    /// Texture coordinates for the three corners (`[0, 0]` when absent).
    pub texcoords: [[f64; 2]; 3],
}

/// Parsed immutable triangle mesh (`.obj` or glTF 2.0).
#[derive(Debug, Clone, PartialEq)]
pub struct ObjMesh {
    /// Triangles with computed/provided normals.
    pub triangles: Vec<ObjTriangle>,
    /// True when every triangle carries valid per-corner texture coordinates.
    pub has_texcoords: bool,
}

/// Loads (and caches) an `.obj` asset via the compilation asset cache.
pub fn load_mesh(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
) -> Result<std::sync::Arc<ObjMesh>, CompileError> {
    load_obj_model(assets, id, path)
}

/// Parses `.obj` bytes into triangles (`v`, `vn`, `f`; polygons fan-triangulated).
///
/// Faces referencing explicit `vn` indices (`f v//vn` or `f v/vt/vn`) use those
/// per-corner normals (so per-face `vn` entries stay flat-shaded). Corners
/// without an explicit normal use deterministic area-weighted smooth normals
/// accumulated over faces that share the same vertex position.
pub fn parse_obj(source: &str) -> Result<ObjMesh, String> {
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut faces: Vec<Vec<(usize, Option<usize>)>> = Vec::new();
    for (line_index, raw_line) in source.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        match tokens.first().copied().unwrap_or("") {
            "v" => {
                if tokens.len() < 4 {
                    return Err(format!("line {line_number}: `v` requires 3 coordinates"));
                }
                vertices.push([
                    parse_obj_f64(tokens[1], line_number, "vertex x")?,
                    parse_obj_f64(tokens[2], line_number, "vertex y")?,
                    parse_obj_f64(tokens[3], line_number, "vertex z")?,
                ]);
            }
            "vn" => {
                if tokens.len() < 4 {
                    return Err(format!("line {line_number}: `vn` requires 3 components"));
                }
                normals.push([
                    parse_obj_f64(tokens[1], line_number, "normal x")?,
                    parse_obj_f64(tokens[2], line_number, "normal y")?,
                    parse_obj_f64(tokens[3], line_number, "normal z")?,
                ]);
            }
            "vt" | "o" | "g" | "s" | "usemtl" | "mtllib" => {}
            "f" => {
                if tokens.len() < 4 {
                    return Err(format!(
                        "line {line_number}: face requires at least 3 vertices"
                    ));
                }
                let mut corners = Vec::with_capacity(tokens.len() - 1);
                for token in &tokens[1..] {
                    corners.push(parse_obj_face_corner(
                        token,
                        line_number,
                        vertices.len(),
                        normals.len(),
                    )?);
                }
                faces.push(corners);
            }
            other => {
                return Err(format!(
                    "line {line_number}: unsupported OBJ directive `{other}`"
                ));
            }
        }
    }
    if vertices.is_empty() || faces.is_empty() {
        return Err("OBJ file must contain at least one `v` and one `f`".to_string());
    }
    // Triangulate every face up front so smooth normal accumulation can see the
    // whole mesh deterministically.
    let mut raw_triangles: Vec<([usize; 3], Option<[usize; 3]>, Vec3)> = Vec::new();
    for corners in &faces {
        for i in 1..corners.len() - 1 {
            let tri = [corners[0], corners[i], corners[i + 1]];
            let positions = [vertices[tri[0].0], vertices[tri[1].0], vertices[tri[2].0]];
            let geometric = v_cross(
                v_sub(positions[1], positions[0]),
                v_sub(positions[2], positions[0]),
            );
            if v_dot(geometric, geometric) <= 1e-18 {
                return Err("OBJ face is degenerate (zero area)".to_string());
            }
            let normal_indices = if tri.iter().all(|(_, normal)| normal.is_some()) {
                Some([
                    tri[0].1.unwrap_or(0),
                    tri[1].1.unwrap_or(0),
                    tri[2].1.unwrap_or(0),
                ])
            } else {
                None
            };
            raw_triangles.push(([tri[0].0, tri[1].0, tri[2].0], normal_indices, geometric));
        }
    }
    if raw_triangles.is_empty() {
        return Err("OBJ file produced no triangles".to_string());
    }
    // Area-weighted smooth vertex normals per welded position, accumulated with
    // an ordered map keyed by exact position bits for determinism.
    let mut smooth: std::collections::BTreeMap<[u64; 3], Vec3> = std::collections::BTreeMap::new();
    for (vertex_ids, _, geometric) in &raw_triangles {
        for &vertex_id in vertex_ids {
            let key = position_key(vertices[vertex_id]);
            let entry = smooth.entry(key).or_insert([0.0, 0.0, 0.0]);
            entry[0] += geometric[0];
            entry[1] += geometric[1];
            entry[2] += geometric[2];
        }
    }
    let mut triangles = Vec::with_capacity(raw_triangles.len());
    for (vertex_ids, normal_indices, geometric) in raw_triangles {
        let positions = [
            vertices[vertex_ids[0]],
            vertices[vertex_ids[1]],
            vertices[vertex_ids[2]],
        ];
        let face_normal = v_normalize(geometric);
        let normals_for_tri = match normal_indices {
            Some(indices) => {
                let mut explicit = [[0.0_f64; 3]; 3];
                for (corner, &index) in indices.iter().enumerate() {
                    let raw = normals[index];
                    let normalized = v_normalize(raw);
                    if v_dot(normalized, normalized) <= 1e-18 {
                        return Err(format!("OBJ normal `vn` index {} is degenerate", index + 1));
                    }
                    explicit[corner] = normalized;
                }
                explicit
            }
            None => {
                let mut generated = [[0.0_f64; 3]; 3];
                for (corner, &vertex_id) in vertex_ids.iter().enumerate() {
                    let key = position_key(vertices[vertex_id]);
                    let summed = smooth.get(&key).copied().unwrap_or([0.0, 0.0, 0.0]);
                    let normalized = v_normalize(summed);
                    generated[corner] = if v_dot(normalized, normalized) > 1e-18 {
                        normalized
                    } else {
                        face_normal
                    };
                }
                generated
            }
        };
        triangles.push(ObjTriangle {
            positions,
            normals: normals_for_tri,
            texcoords: [[0.0, 0.0]; 3],
        });
    }
    Ok(ObjMesh {
        triangles,
        has_texcoords: false,
    })
}

fn position_key(position: Vec3) -> [u64; 3] {
    let canonical = |value: f64| if value == 0.0 { 0.0_f64 } else { value };
    [
        canonical(position[0]).to_bits(),
        canonical(position[1]).to_bits(),
        canonical(position[2]).to_bits(),
    ]
}

fn parse_obj_f64(token: &str, line: usize, what: &str) -> Result<f64, String> {
    let value: f64 = token
        .parse()
        .map_err(|_| format!("line {line}: invalid {what} `{token}`"))?;
    if !value.is_finite() {
        return Err(format!("line {line}: non-finite {what} `{token}`"));
    }
    Ok(value)
}

fn parse_obj_face_corner(
    token: &str,
    line: usize,
    vertex_count: usize,
    normal_count: usize,
) -> Result<(usize, Option<usize>), String> {
    let parts: Vec<&str> = token.split('/').collect();
    if parts.is_empty() || parts.len() > 3 {
        return Err(format!("line {line}: malformed face corner `{token}`"));
    }
    let vertex_index = parse_obj_index(parts[0], vertex_count, line, "vertex")?;
    let normal_index = if parts.len() == 3 && !parts[2].is_empty() {
        Some(parse_obj_index(parts[2], normal_count, line, "normal")?)
    } else {
        None
    };
    Ok((vertex_index, normal_index))
}

fn parse_obj_index(token: &str, count: usize, line: usize, kind: &str) -> Result<usize, String> {
    let raw: i64 = token
        .parse()
        .map_err(|_| format!("line {line}: invalid {kind} index `{token}`"))?;
    if raw == 0 {
        return Err(format!(
            "line {line}: {kind} index 0 is invalid (OBJ indices are 1-based)"
        ));
    }
    let index = if raw > 0 {
        raw - 1
    } else {
        i64::try_from(count).map_err(|_| format!("line {line}: {kind} count overflow"))? + raw
    };
    if index < 0 || index as usize >= count {
        return Err(format!(
            "line {line}: {kind} index {raw} is out of range (count {count})"
        ));
    }
    Ok(index as usize)
}

#[derive(Clone, Copy)]
struct ClipVertex {
    cam: Vec3,
    world: Vec3,
    normal: Vec3,
}

fn clip_vertices(vertices: &[ClipVertex], keep_greater: bool, bound: f64) -> Vec<ClipVertex> {
    let mut out = Vec::new();
    let count = vertices.len();
    if count == 0 {
        return out;
    }
    let inside = |v: &ClipVertex| -> bool {
        if keep_greater {
            v.cam[2] >= bound
        } else {
            v.cam[2] <= bound
        }
    };
    for i in 0..count {
        let a = vertices[i];
        let b = vertices[(i + 1) % count];
        let a_in = inside(&a);
        let b_in = inside(&b);
        if a_in {
            out.push(a);
        }
        if a_in != b_in {
            let denom = b.cam[2] - a.cam[2];
            let t = if denom.abs() <= 1e-18 {
                0.0
            } else {
                ((bound - a.cam[2]) / denom).clamp(0.0, 1.0)
            };
            out.push(ClipVertex {
                cam: [
                    a.cam[0] + (b.cam[0] - a.cam[0]) * t,
                    a.cam[1] + (b.cam[1] - a.cam[1]) * t,
                    bound,
                ],
                world: [
                    a.world[0] + (b.world[0] - a.world[0]) * t,
                    a.world[1] + (b.world[1] - a.world[1]) * t,
                    a.world[2] + (b.world[2] - a.world[2]) * t,
                ],
                normal: [
                    a.normal[0] + (b.normal[0] - a.normal[0]) * t,
                    a.normal[1] + (b.normal[1] - a.normal[1]) * t,
                    a.normal[2] + (b.normal[2] - a.normal[2]) * t,
                ],
            });
        }
    }
    out
}

fn edge_function(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

/// Renders a declarative `model3d` element into a premultiplied RGBA buffer of
/// viewport dimensions `dim` using the scene camera, lights, fog, and element
/// `transform3d` sampled at the element's local time.
#[allow(clippy::too_many_arguments)]
pub fn render_model3d(
    assets: &mut CompileAssets,
    scene: &NormalizedScene,
    id: &str,
    path: &str,
    material: &Material3d,
    transform: &NormalizedTransform3d,
    local_time: f64,
    local_range: [u64; 2],
    dim: [f64; 2],
) -> Result<RgbaBuffer, CompileError> {
    if scene.environment.is_some() {
        return Err(CompileError::InvalidShape {
            id: id.to_string(),
            message: "HDR environment IBL requires `--emit-v2` (legacy v0.1 model3d renderer does not support environment maps)".to_string(),
        });
    }
    let mesh = load_mesh(assets, id, path)?;
    let width = dim[0].round().max(1.0) as usize;
    let height = dim[1].round().max(1.0) as usize;
    let mut buffer = RgbaBuffer::new(width, height);
    if width == 0 || height == 0 {
        return Ok(buffer);
    }
    let camera = scene.camera3d.clone().unwrap_or_default();
    let scene_range = [0, scene.frames];
    validate_camera(&camera, local_time, scene_range, scene.fps)?;
    let cam_pos = sample_vec3(&camera.pos, local_time, scene_range);
    let cam_target = sample_vec3(&camera.target, local_time, scene_range);
    let cam_up = sample_vec3(&camera.up, local_time, scene_range);
    let fov = sample_scalar(&camera.fov_deg, local_time, scene_range, scene.fps)?;
    let near = sample_scalar(&camera.near, local_time, scene_range, scene.fps)?;
    let far = sample_scalar(&camera.far, local_time, scene_range, scene.fps)?;
    let forward = v_normalize(v_sub(cam_target, cam_pos));
    let right = v_normalize(v_cross(forward, cam_up));
    if v_dot(forward, forward) <= 1e-12 || v_dot(right, right) <= 1e-12 {
        return Err(CompileError::InvalidGeometry {
            id: "<camera3d>".to_string(),
            message: "camera3d position/target/up are degenerate".to_string(),
        });
    }
    let true_up = v_normalize(v_cross(right, forward));
    let aspect = width as f64 / height as f64;
    let (sin_half, cos_half) = sin_cos_deg(fov * 0.5);
    if sin_half.abs() <= 1e-12 {
        return Err(CompileError::InvalidGeometry {
            id: "<camera3d>".to_string(),
            message: "camera3d fov is degenerate".to_string(),
        });
    }
    let focal = cos_half / sin_half;

    let pos = sample_vec3(&transform.pos, local_time, local_range);
    let rot_x = sample_scalar(&transform.rot_x, local_time, local_range, scene.fps)?;
    let rot_y = sample_scalar(&transform.rot_y, local_time, local_range, scene.fps)?;
    let rot_z = sample_scalar(&transform.rot_z, local_time, local_range, scene.fps)?;
    let scale = sample_vec3(&transform.scale, local_time, local_range);
    let model = Mat4::translation(pos)
        .mul(&Mat4::rotation_z(rot_z))
        .mul(&Mat4::rotation_y(rot_y))
        .mul(&Mat4::rotation_x(rot_x))
        .mul(&Mat4::scale(scale));

    let base = rgb_to_f64(material.base_color);
    let mut zbuffer = vec![f64::INFINITY; width * height];
    let project = |cam: Vec3| -> ([f64; 2], f64) {
        let ndc_x = (cam[0] * focal / aspect) / cam[2];
        let ndc_y = (cam[1] * focal) / cam[2];
        (
            [
                (ndc_x * 0.5 + 0.5) * width as f64,
                (1.0 - (ndc_y * 0.5 + 0.5)) * height as f64,
            ],
            cam[2],
        )
    };

    for tri in &mesh.triangles {
        let world_positions = [
            model.transform_point(tri.positions[0]),
            model.transform_point(tri.positions[1]),
            model.transform_point(tri.positions[2]),
        ];
        let world_normals = [
            model.transform_direction(tri.normals[0]),
            model.transform_direction(tri.normals[1]),
            model.transform_direction(tri.normals[2]),
        ];
        let geometric = v_cross(
            v_sub(world_positions[1], world_positions[0]),
            v_sub(world_positions[2], world_positions[0]),
        );
        if v_dot(geometric, geometric) <= 1e-18 {
            continue;
        }
        let face_normal = v_normalize(geometric);
        let centroid = [
            (world_positions[0][0] + world_positions[1][0] + world_positions[2][0]) / 3.0,
            (world_positions[0][1] + world_positions[1][1] + world_positions[2][1]) / 3.0,
            (world_positions[0][2] + world_positions[1][2] + world_positions[2][2]) / 3.0,
        ];
        let to_camera = v_sub(cam_pos, centroid);
        if v_dot(face_normal, to_camera) <= 0.0 {
            continue; // backface culled
        }
        let mut polygon = Vec::with_capacity(3);
        for i in 0..3 {
            let relative = v_sub(world_positions[i], cam_pos);
            let cam = [
                v_dot(relative, right),
                v_dot(relative, true_up),
                v_dot(relative, forward),
            ];
            polygon.push(ClipVertex {
                cam,
                world: world_positions[i],
                normal: if material.shading == Shading::Flat {
                    face_normal
                } else {
                    v_normalize(world_normals[i])
                },
            });
        }
        let polygon = clip_vertices(&polygon, true, near);
        if polygon.len() < 3 {
            continue;
        }
        let polygon = clip_vertices(&polygon, false, far);
        if polygon.len() < 3 {
            continue;
        }
        for i in 1..polygon.len() - 1 {
            let a = polygon[0];
            let b = polygon[i];
            let c = polygon[i + 1];
            let (s0, z0) = project(a.cam);
            let (s1, z1) = project(b.cam);
            let (s2, z2) = project(c.cam);
            let area = edge_function(s0, s1, s2);
            if area.abs() <= 1e-12 {
                continue;
            }
            let min_x = s0[0].min(s1[0]).min(s2[0]).floor().max(0.0) as i64;
            let max_x = s0[0].max(s1[0]).max(s2[0]).ceil().min(width as f64 - 1.0) as i64;
            let min_y = s0[1].min(s1[1]).min(s2[1]).floor().max(0.0) as i64;
            let max_y = s0[1].max(s1[1]).max(s2[1]).ceil().min(height as f64 - 1.0) as i64;
            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let p = [px as f64 + 0.5, py as f64 + 0.5];
                    let w0 = edge_function(s1, s2, p) / area;
                    let w1 = edge_function(s2, s0, p) / area;
                    let w2 = edge_function(s0, s1, p) / area;
                    if w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9 {
                        continue;
                    }
                    let inv_z = w0 / z0 + w1 / z1 + w2 / z2;
                    if inv_z <= 0.0 || !inv_z.is_finite() {
                        continue;
                    }
                    let depth = 1.0 / inv_z;
                    let index = py as usize * width + px as usize;
                    if depth >= zbuffer[index] {
                        continue;
                    }
                    let p0 = (w0 / z0) / inv_z;
                    let p1 = (w1 / z1) / inv_z;
                    let p2 = (w2 / z2) / inv_z;
                    let world = [
                        a.world[0] * p0 + b.world[0] * p1 + c.world[0] * p2,
                        a.world[1] * p0 + b.world[1] * p1 + c.world[1] * p2,
                        a.world[2] * p0 + b.world[2] * p1 + c.world[2] * p2,
                    ];
                    let interpolated_normal = [
                        a.normal[0] * p0 + b.normal[0] * p1 + c.normal[0] * p2,
                        a.normal[1] * p0 + b.normal[1] * p1 + c.normal[1] * p2,
                        a.normal[2] * p0 + b.normal[2] * p1 + c.normal[2] * p2,
                    ];
                    let normal = if material.shading == Shading::Flat {
                        face_normal
                    } else {
                        let n = v_normalize(interpolated_normal);
                        if v_dot(n, n) <= 1e-12 { face_normal } else { n }
                    };
                    let rgb = shade_pixel(
                        material,
                        base,
                        normal,
                        face_normal,
                        world,
                        cam_pos,
                        &scene.lights,
                    );
                    let rgb = if let Some(fog) = &scene.fog {
                        let factor = ((depth - fog.near) / (fog.far - fog.near)).clamp(0.0, 1.0);
                        [
                            rgb[0] * (1.0 - factor) + fog.color[0] * factor,
                            rgb[1] * (1.0 - factor) + fog.color[1] * factor,
                            rgb[2] * (1.0 - factor) + fog.color[2] * factor,
                        ]
                    } else {
                        rgb
                    };
                    zbuffer[index] = depth;
                    buffer.pixels[index] = [rgb[0], rgb[1], rgb[2], 1.0];
                }
            }
        }
    }
    Ok(buffer)
}

fn point_light_window_attenuation(distance: f64, range: f64) -> f64 {
    if !distance.is_finite() || distance < 0.0 || !range.is_finite() || range <= 0.0 {
        return 0.0;
    }
    let ratio = distance / range;
    if ratio >= 1.0 {
        return 0.0;
    }
    let ratio2 = ratio * ratio;
    let ratio4 = ratio2 * ratio2;
    let window = (1.0 - ratio4).clamp(0.0, 1.0);
    let d2 = (distance * distance).max(1.0e-6);
    (window * window) / d2
}

pub(crate) fn shade_pixel(
    material: &Material3d,
    base: [f64; 3],
    normal: Vec3,
    _face_normal: Vec3,
    world: Vec3,
    cam_pos: Vec3,
    lights: &[NormalizedLight],
) -> [f64; 3] {
    let view = v_normalize(v_sub(cam_pos, world));
    let mut ambient = [0.0_f64; 3];
    let mut diffuse = [0.0_f64; 3];
    let mut specular = [0.0_f64; 3];
    if lights.is_empty() {
        ambient = [1.0, 1.0, 1.0];
    }
    for light in lights {
        match light {
            NormalizedLight::Ambient { color, intensity } => {
                for c in 0..3 {
                    ambient[c] += color[c] * intensity;
                }
            }
            NormalizedLight::Directional {
                dir,
                color,
                intensity,
                ..
            } => {
                let ndl = v_dot(normal, *dir).max(0.0);
                for c in 0..3 {
                    diffuse[c] += color[c] * intensity * ndl;
                }
                if material.shading == Shading::BlinnPhong && ndl > 0.0 {
                    let half = v_normalize(v_add(*dir, view));
                    let spec = pow_f64(v_dot(normal, half).max(0.0), material.shininess);
                    for c in 0..3 {
                        specular[c] += color[c] * intensity * spec;
                    }
                }
            }
            NormalizedLight::Point {
                pos,
                color,
                intensity,
                range,
            } => {
                let to_light = v_sub(*pos, world);
                let dist2 = v_dot(to_light, to_light);
                let dist = sqrt_f64(dist2.max(0.0));
                let l = v_normalize(to_light);
                let attenuation = point_light_window_attenuation(dist, *range);
                let ndl = v_dot(normal, l).max(0.0);
                for c in 0..3 {
                    diffuse[c] += color[c] * intensity * ndl * attenuation;
                }
                if material.shading == Shading::BlinnPhong && ndl > 0.0 {
                    let half = v_normalize(v_add(l, view));
                    let spec = pow_f64(v_dot(normal, half).max(0.0), material.shininess);
                    for c in 0..3 {
                        specular[c] += color[c] * intensity * spec * attenuation;
                    }
                }
            }
            NormalizedLight::Spot(spot) => {
                let to_light = v_sub(spot.pos, world);
                let dist2 = v_dot(to_light, to_light);
                let dist = sqrt_f64(dist2.max(0.0));
                let l = v_normalize(to_light);
                let axis = v_normalize(v_sub(spot.target, spot.pos));
                let cos_angle = v_dot(axis, [-l[0], -l[1], -l[2]]);
                let (sin_i, cos_i) = crate::math::sin_cos_deg(spot.inner_angle_deg);
                let (sin_o, cos_o) = crate::math::sin_cos_deg(spot.outer_angle_deg);
                let _ = (sin_i, sin_o);
                let cone = if (cos_i - cos_o).abs() <= 1e-12 {
                    if cos_angle >= cos_o { 1.0 } else { 0.0 }
                } else {
                    let t = ((cos_angle - cos_o) / (cos_i - cos_o)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                let attenuation = point_light_window_attenuation(dist, spot.range) * cone;
                let ndl = v_dot(normal, l).max(0.0);
                for c in 0..3 {
                    diffuse[c] += spot.color[c] * spot.intensity * ndl * attenuation;
                }
                if material.shading == Shading::BlinnPhong && ndl > 0.0 {
                    let half = v_normalize(v_add(l, view));
                    let spec = pow_f64(v_dot(normal, half).max(0.0), material.shininess);
                    for c in 0..3 {
                        specular[c] += spot.color[c] * spot.intensity * spec * attenuation;
                    }
                }
            }
            NormalizedLight::Environment(_) => {}
        }
    }
    let mut out = [0.0_f64; 3];
    for c in 0..3 {
        let lit = if material.shading == Shading::Flat {
            base[c] * (0.25 + ambient[c] + diffuse[c] * 0.75)
        } else {
            base[c] * (ambient[c] + diffuse[c]) + specular[c]
        };
        out[c] = lit.clamp(0.0, 1.0);
    }
    out
}

/// Returns true if a shape needs the 3D renderer.
#[must_use]
pub fn is_model3d(shape: &ShapeSpec) -> bool {
    matches!(shape, ShapeSpec::Model3d { .. })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::{compile_scene_to_frames, compile_scene_with_base_dir};
    use std::fs;
    use std::path::PathBuf;

    const CUBE_OBJ: &str = "\
v -1 -1 -1
v 1 -1 -1
v 1 1 -1
v -1 1 -1
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
f 5 6 7 8
f 1 4 3 2
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
";

    fn temp_dir(name: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        let dir =
            std::env::temp_dir().join(format!("rastr-scene3d-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn cube_scene_yaml() -> String {
        "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 4
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
lights:
  - {type: ambient, color: \"#404040\", intensity: 1.0}
  - {type: directional, dir: [0.3, 0.5, 1.0], color: \"#ffffff\", intensity: 1.2}
fog:
  color: \"#000000\"
  near: 8.0
  far: 20.0
elements:
  - id: cube
    range: [0, 4]
    pos: [0, 0]
    dim: [64, 64]
    shape:
      type: model3d
      path: cube.obj
      material:
        base_color: \"#ff8040\"
        shading: BlinnPhong
        shininess: 32
    transform3d:
      track:
        rot_y:
          keyframes:
            - {frame: 0, value: 0, ease_out: linear}
            - {frame: 3, value: 25, ease_out: linear}
"
        .to_string()
    }

    #[test]
    fn parses_obj_and_rejects_malformed_indices() -> Result<(), Box<dyn std::error::Error>> {
        let mesh = parse_obj(CUBE_OBJ)?;
        assert_eq!(mesh.triangles.len(), 12);
        assert!(parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n").is_err());
        assert!(parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n").is_err());
        assert!(parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n").is_err());
        assert!(parse_obj("v 0 0\n").is_err());
        Ok(())
    }

    #[test]
    fn parse_obj_uses_explicit_vn_and_generates_area_weighted_smooth_normals()
    -> Result<(), Box<dyn std::error::Error>> {
        // Explicit per-face vn stays flat even when vertices are shared.
        let flat = parse_obj(
            "\
v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1\n",
        )?;
        assert_eq!(flat.triangles.len(), 1);
        assert_eq!(flat.triangles[0].normals[0], [0.0, 0.0, 1.0]);

        // No vn: two faces meeting at 90 degrees produce a 45-degree shared normal.
        let smooth = parse_obj(
            "\
v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 4 2\n",
        )?;
        assert_eq!(smooth.triangles.len(), 2);
        let n0 = smooth.triangles[0].normals[0];
        let n1 = smooth.triangles[1].normals[0];
        assert_eq!(n0, n1, "welded vertices must share the smoothed normal");
        let len = (n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]).sqrt();
        assert!(
            (len - 1.0).abs() < 1e-9,
            "normal must be unit length, got {len}"
        );
        // Both faces contribute equally, so the shared normal is diagonal.
        assert!((n0[2].abs() - n0[1].abs()).abs() < 1e-9, "got {n0:?}");
        assert!(n0[1].abs() > 0.5 && n0[2].abs() > 0.5, "got {n0:?}");
        // Vertices unique to one face keep that face's normal.
        let tip = smooth.triangles[0].normals[2];
        assert!((tip[2] - 1.0).abs() < 1e-9, "got {tip:?}");
        let other_tip = smooth.triangles[1].normals[1];
        assert!((other_tip[1] - 1.0).abs() < 1e-9, "got {other_tip:?}");
        Ok(())
    }

    #[test]
    fn rotating_cube_renders_nonempty_shaded_pixels_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_dir("cube")?;
        fs::write(dir.join("cube.obj"), CUBE_OBJ)?;
        let yaml = cube_scene_yaml();
        let scene = compile_scene_with_base_dir(&yaml, &dir)?;
        let frames_a = compile_scene_to_frames(&scene)?;
        let frames_b = compile_scene_to_frames(&scene)?;
        assert_eq!(
            frames_a, frames_b,
            "3D output must be byte-identical across runs"
        );
        let pixels = rastr_backend::execute_frame(&frames_a[1])?;
        let shaded = pixels.chunks_exact(3).any(|pixel| pixel != [0, 0, 0]);
        assert!(shaded, "rotating 3D cube must render shaded pixels");
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn zbuffer_occludes_back_triangle_behind_front_triangle()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_dir("zorder")?;
        // Near front triangle (white facing light), then far back triangle
        // (normal perpendicular to light -> black). Back triangle is listed
        // last so a broken painter's-order draw would overwrite the center.
        let obj = "\
v -2 -2 1
v 2 -2 1
v 0 2 1
v -2 -2 -1
v 2 -2 -1
v 0 2 -1
vn 0 0 1
vn 0 1 0
f 1//1 2//1 3//1
f 4//2 5//2 6//2
";
        fs::write(dir.join("planes.obj"), obj)?;
        let yaml = "\
canvas:
  width: 64
  height: 64
  fps: 30/1
  frames: 1
  background: \"#000000\"
camera3d:
  pos: [0, 0, 5]
  target: [0, 0, 0]
  up: [0, 1, 0]
  fov_deg: 50
  near: 0.1
  far: 50
lights:
  - {type: directional, dir: [0, 0, 1], color: \"#ffffff\", intensity: 1.0}
elements:
  - id: planes
    range: [0, 1]
    pos: [0, 0]
    dim: [64, 64]
    shape:
      type: model3d
      path: planes.obj
      material:
        base_color: \"#ffffff\"
        shading: Lambert
        shininess: 1
";
        let scene = compile_scene_with_base_dir(yaml, &dir)?;
        let frames = compile_scene_to_frames(&scene)?;
        let pixels = rastr_backend::execute_frame(&frames[0])?;
        let center = (32 * 64 + 32) * 3;
        assert_eq!(&pixels[center..center + 3], &[255, 255, 255]);
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn spot_and_point_specs_normalize_to_pbr_params() -> Result<(), Box<dyn std::error::Error>> {
        let point: PointLightSpec = serde_yaml_ng::from_str("pos: [1, 2, 3]\nrange: 5")?;
        let point_params = point.pbr_params()?;
        assert_eq!(point_params.pos, [1.0, 2.0, 3.0]);
        assert_eq!(point_params.color, [1.0, 1.0, 1.0]);
        assert_eq!(point_params.range, 5.0);
        let default_point: PointLightSpec = serde_yaml_ng::from_str("pos: [1, 2, 3]")?;
        assert_eq!(default_point.pbr_params()?.range, DEFAULT_POINT_LIGHT_RANGE);
        let bad_range: PointLightSpec = serde_yaml_ng::from_str("pos: [0, 0, 0]\nrange: 0")?;
        assert!(bad_range.pbr_params().is_err());

        let spot: SpotLightSpec = serde_yaml_ng::from_str(
            "pos: [0, 0, 5]\ntarget: [0, 0, 0]\nrange: 8\ninner_angle_deg: 10\nouter_angle_deg: 25",
        )?;
        let normalized = spot.normalize()?;
        assert_eq!(normalized.color, [1.0, 1.0, 1.0]);
        assert_eq!(normalized.intensity, 1.0);
        let spot_params = spot_light_pbr_params(&spot)?;
        assert_eq!(spot_params.target, [0.0, 0.0, 0.0]);
        assert_eq!(spot_params.range, 8.0);
        assert_eq!(spot_params.inner_angle_deg, 10.0);
        assert_eq!(spot_params.outer_angle_deg, 25.0);
        assert_eq!(normalized.pbr_params(), spot_params);
        // Unknown YAML fields fail loudly.
        let unknown: Result<SpotLightSpec, _> =
            serde_yaml_ng::from_str("pos: [0, 0, 5]\ntarget: [0, 0, 0]\nbogus: 1");
        assert!(unknown.is_err());
        // Invalid cone geometry and degenerate direction fail loudly.
        let mut invalid = spot.clone();
        invalid.inner_angle_deg = 30.0;
        assert!(invalid.normalize().is_err());
        let mut degenerate = spot;
        degenerate.target = degenerate.pos;
        assert!(degenerate.normalize().is_err());
        Ok(())
    }
}
