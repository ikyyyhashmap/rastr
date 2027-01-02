//! rastr IR v0.2: undrawn draw-instruction bytecode.
//!
//! This module is additive: it does not modify the frozen v0.1 types,
//! `.rbc` layout, `.rir` text format, or `.rseq` container. v0.2 programs use
//! an independent magic (`RBV2`) and version (`2`) so v0.1 and v0.2 files can
//! never be confused.
//!
//! The v0.2 frame program contains only undrawn instructions. Content-addressed
//! resources (textures, glyph atlases, meshes, audio) live in a
//! [`ResourcePoolV2`] shared across frames; instruction operands reference pool
//! slots by index and the pool stores each resource's SHA-256 content ID.
//!
//! See `specs/ir-v0.2.md` for the normative specification.

use crate::color::{HslQualifier, QualifierMatteMode, WorkingSpace};
use crate::lut::LutInterpolation;
use crate::path::{DrawPathV2, LineCap, LineJoin, PathV2};
pub use crate::shader::{MAX_SHADER_SOURCE_BYTES, ShaderStageV2, ShaderV2};
use crate::{FrameHeader, IrError, Rational};
use sha2::{Digest, Sha256};

/// Four-byte magic prefix of every `.rbc` v0.2 file.
pub const V2_MAGIC: [u8; 4] = *b"RBV2";

/// Current `.rbc` v0.2 format version.
pub const V2_FORMAT_VERSION: u16 = 3;

/// Fixed size of the `.rbc` v0.2 header in bytes.
pub const V2_HEADER_LEN: usize = 34;

/// Maximum number of operations allowed in a v0.2 program.
pub const MAX_V2_OPS: usize = 4_194_304;

/// Maximum nesting depth of the `push_target` / `pop_target` offscreen stack.
pub const MAX_TARGET_DEPTH: usize = 8;

/// Maximum encoded size of a v0.2 program in bytes (1 GiB).
pub const MAX_V2_PROGRAM_BYTES: usize = 1_073_741_824;

/// Opcode tag for [`OpV2::Clear`].
pub const OPCODE_V2_CLEAR: u8 = 0x01;
/// Opcode tag for [`OpV2::FillSpan`].
pub const OPCODE_V2_FILL_SPAN: u8 = 0x02;
/// Opcode tag for [`OpV2::BlitRect`].
pub const OPCODE_V2_BLIT_RECT: u8 = 0x03;
/// Opcode tag for [`OpV2::BlitPixels`].
pub const OPCODE_V2_BLIT_PIXELS: u8 = 0x04;
/// Opcode tag for [`OpV2::SetCamera`].
pub const OPCODE_V2_SET_CAMERA: u8 = 0x05;
/// Opcode tag for [`OpV2::DrawQuad3D`].
pub const OPCODE_V2_DRAW_QUAD3D: u8 = 0x06;
/// Opcode tag for [`OpV2::CompositeTarget`].
pub const OPCODE_V2_COMPOSITE_TARGET: u8 = 0x07;
/// Opcode tag for [`OpV2::PushTarget`].
pub const OPCODE_V2_PUSH_TARGET: u8 = 0x08;
/// Opcode tag for [`OpV2::PopTarget`].
pub const OPCODE_V2_POP_TARGET: u8 = 0x09;
/// Opcode tag for [`OpV2::PostOp`].
pub const OPCODE_V2_POST_OP: u8 = 0x0A;
/// Opcode tag for [`OpV2::BeginShutter`].
pub const OPCODE_V2_BEGIN_SHUTTER: u8 = 0x0B;
/// Opcode tag for [`OpV2::EndShutterSample`].
pub const OPCODE_V2_END_SHUTTER_SAMPLE: u8 = 0x0C;
/// Opcode tag for [`OpV2::SetVelocity`].
pub const OPCODE_V2_SET_VELOCITY: u8 = 0x0D;
/// Opcode tag for [`OpV2::SetLighting`].
pub const OPCODE_V2_SET_LIGHTING: u8 = 0x0E;
/// Opcode tag for [`OpV2::DrawMesh3D`].
pub const OPCODE_V2_DRAW_MESH3D: u8 = 0x0F;
/// Opcode tag for [`OpV2::DrawCustom3D`].
pub const OPCODE_V2_DRAW_CUSTOM3D: u8 = 0x10;
/// Opcode tag for [`OpV2::DrawPath`].
pub const OPCODE_V2_DRAW_PATH: u8 = 0x11;
/// Opcode tag for [`OpV2::SetWorkingSpace`].
pub const OPCODE_V2_SET_WORKING_SPACE: u8 = 0x12;
/// Opcode tag for [`OpV2::DrawMesh3DInstanced`].
pub const OPCODE_V2_DRAW_MESH3D_INSTANCED: u8 = 0x13;

/// Maximum number of point lights accepted by [`LightingV2`].
pub const MAX_POINT_LIGHTS_V2: usize = 32;
/// Maximum number of spot lights accepted by [`LightingV2`].
pub const MAX_SPOT_LIGHTS_V2: usize = 32;

/// Maximum number of instances allowed in one [`OpV2::DrawCustom3D`].
pub const MAX_CUSTOM3D_INSTANCES: u32 = 4096;
/// Maximum number of records allowed in one content-addressed
/// [`InstanceBufferV2`].
pub const MAX_MESH_INSTANCES_V2: usize = 100_000;
/// Maximum number of glyph characters accepted by a `text3d` shape.
pub const MAX_TEXT3D_CHARS: usize = 64;
/// Maximum vertex count allowed in one [`OpV2::DrawCustom3D`].
pub const MAX_CUSTOM3D_VERTICES: u32 = 4096;
/// Number of `vec4<f32>` parameter slots exposed to custom shaders.
pub const SHADER_PARAM_SLOTS: usize = 4;

/// Minimum supported directional shadow-map edge length in texels.
pub const MIN_SHADOW_MAP_SIZE: u32 = 32;
/// Maximum supported directional shadow-map edge length in texels.
pub const MAX_SHADOW_MAP_SIZE: u32 = 2048;
/// Default directional shadow-map edge length in texels.
pub const DEFAULT_SHADOW_MAP_SIZE: u32 = 512;
/// Minimum physically-clamped GGX roughness accepted by PBR validation.
pub const MIN_PBR_ROUGHNESS: f64 = 0.02;

/// Number of cube-map faces stored per environment irradiance/prefilter level.
pub const ENV_CUBE_FACES: usize = 6;
/// Edge length in texels of a precomputed environment diffuse irradiance face.
pub const ENV_IRRADIANCE_SIZE: u32 = 16;
/// Edge length in texels of a precomputed GGX prefiltered environment face.
pub const ENV_PREFILTER_SIZE: u32 = 16;
/// Number of GGX roughness levels stored in a prefiltered environment map.
pub const ENV_PREFILTER_LEVELS: u32 = 5;
/// Edge length in texels of the split-sum BRDF lookup table.
pub const ENV_BRDF_SIZE: u32 = 16;

const MIN_OP_LEN: usize = 1;

/// Compositing / blending mode for a v0.2 draw or composite instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendMode {
    /// Porter-Duff source-over (default).
    SrcOver,
    /// Multiply blend.
    Multiply,
    /// Screen blend.
    Screen,
    /// Overlay blend.
    Overlay,
    /// Porter-Duff source-in.
    SrcIn,
    /// Porter-Duff source-out.
    SrcOut,
    /// Porter-Duff destination-in.
    DstIn,
    /// Absolute difference `|src - dst|`.
    Difference,
    /// Additive blend `min(1, src + dst)`.
    Add,
}

impl BlendMode {
    /// Encodes the blend mode as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::SrcOver => 0,
            Self::Multiply => 1,
            Self::Screen => 2,
            Self::Overlay => 3,
            Self::SrcIn => 4,
            Self::SrcOut => 5,
            Self::DstIn => 6,
            Self::Difference => 7,
            Self::Add => 8,
        }
    }

    /// Decodes a canonical byte value into a blend mode.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::SrcOver),
            1 => Some(Self::Multiply),
            2 => Some(Self::Screen),
            3 => Some(Self::Overlay),
            4 => Some(Self::SrcIn),
            5 => Some(Self::SrcOut),
            6 => Some(Self::DstIn),
            7 => Some(Self::Difference),
            8 => Some(Self::Add),
            _ => None,
        }
    }

    /// Returns the canonical `.rir` token for this blend mode.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::SrcOver => "src_over",
            Self::Multiply => "multiply",
            Self::Screen => "screen",
            Self::Overlay => "overlay",
            Self::SrcIn => "src_in",
            Self::SrcOut => "src_out",
            Self::DstIn => "dst_in",
            Self::Difference => "difference",
            Self::Add => "add",
        }
    }

    /// Parses a canonical `.rir` token into a blend mode.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "src_over" => Some(Self::SrcOver),
            "multiply" => Some(Self::Multiply),
            "screen" => Some(Self::Screen),
            "overlay" => Some(Self::Overlay),
            "src_in" => Some(Self::SrcIn),
            "src_out" => Some(Self::SrcOut),
            "dst_in" => Some(Self::DstIn),
            "difference" => Some(Self::Difference),
            "add" => Some(Self::Add),
            _ => None,
        }
    }
}

/// Mask application mode for a textured mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskMode {
    /// Use the mask texture's alpha channel.
    Alpha,
    /// Use the mask texture's luminance.
    Luminance,
    /// Use one minus the mask texture's alpha channel.
    AlphaInverted,
    /// Use one minus the mask texture's luminance.
    LuminanceInverted,
}

impl MaskMode {
    /// Encodes the mask mode as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Alpha => 0,
            Self::Luminance => 1,
            Self::AlphaInverted => 2,
            Self::LuminanceInverted => 3,
        }
    }

    /// Decodes a canonical byte value into a mask mode.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Alpha),
            1 => Some(Self::Luminance),
            2 => Some(Self::AlphaInverted),
            3 => Some(Self::LuminanceInverted),
            _ => None,
        }
    }

    /// Returns the canonical `.rir` token for this mask mode.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Luminance => "luminance",
            Self::AlphaInverted => "alpha_inverted",
            Self::LuminanceInverted => "luminance_inverted",
        }
    }

    /// Parses a canonical `.rir` token into a mask mode.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "alpha" => Some(Self::Alpha),
            "luminance" | "luma" => Some(Self::Luminance),
            "alpha_inverted" => Some(Self::AlphaInverted),
            "luminance_inverted" | "luma_inverted" => Some(Self::LuminanceInverted),
            _ => None,
        }
    }
}

/// Matte application mode for [`OpV2::CompositeTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatteMode {
    /// Use the source alpha as the matte.
    Alpha,
    /// Use the source luminance as the matte.
    Luminance,
    /// Use one minus the source alpha as the matte.
    AlphaInverted,
    /// Use one minus the source luminance as the matte.
    LuminanceInverted,
}

impl MatteMode {
    /// Encodes the matte mode as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Alpha => 0,
            Self::Luminance => 1,
            Self::AlphaInverted => 2,
            Self::LuminanceInverted => 3,
        }
    }

    /// Decodes a canonical byte value into a matte mode.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Alpha),
            1 => Some(Self::Luminance),
            2 => Some(Self::AlphaInverted),
            3 => Some(Self::LuminanceInverted),
            _ => None,
        }
    }

    /// Returns the canonical `.rir` token for this matte mode.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Luminance => "luminance",
            Self::AlphaInverted => "alpha_inverted",
            Self::LuminanceInverted => "luminance_inverted",
        }
    }

    /// Parses a canonical `.rir` token into a matte mode.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "alpha" => Some(Self::Alpha),
            "luminance" => Some(Self::Luminance),
            "luma" => Some(Self::Luminance),
            "alpha_inverted" => Some(Self::AlphaInverted),
            "luminance_inverted" | "luma_inverted" => Some(Self::LuminanceInverted),
            _ => None,
        }
    }
}

/// Pixel storage format of a v0.2 texture resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// 8-bit unsigned normalized RGBA (`4` bytes per pixel).
    Rgba8Unorm,
    /// 16-bit float RGBA (`8` bytes per pixel).
    Rgba16Float,
}

impl PixelFormat {
    /// Returns the number of bytes per pixel for this format.
    #[must_use]
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8Unorm => 4,
            Self::Rgba16Float => 8,
        }
    }

    /// Encodes the format as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Rgba8Unorm => 0,
            Self::Rgba16Float => 1,
        }
    }

    /// Decodes a canonical byte value into a pixel format.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Rgba8Unorm),
            1 => Some(Self::Rgba16Float),
            _ => None,
        }
    }
}

/// Color space metadata attached to a v0.2 texture resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorSpace {
    /// sRGB-encoded bytes.
    Srgb,
    /// Linear high-dynamic-range values.
    LinearHdr,
}

impl ColorSpace {
    /// Encodes the color space as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Srgb => 0,
            Self::LinearHdr => 1,
        }
    }

    /// Decodes a canonical byte value into a color space.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Srgb),
            1 => Some(Self::LinearHdr),
            _ => None,
        }
    }
}

/// World-space camera setup used by subsequent `DrawQuad3D` operations.
///
/// The projection is a true pinhole: `focal = cot(fov_deg / 2)`, computed as
/// `cos_half / sin_half`. Degenerate FOVs and degenerate camera bases are
/// rejected during validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraV2 {
    /// Camera position in world space.
    pub pos: [f64; 3],
    /// Look-at target in world space.
    pub target: [f64; 3],
    /// Up vector hint in world space.
    pub up: [f64; 3],
    /// Vertical field of view in degrees, strictly between 0 and 180.
    pub fov_deg: f64,
    /// Near clip plane distance along the camera forward axis.
    pub near: f64,
    /// Far clip plane distance along the camera forward axis.
    pub far: f64,
}

impl CameraV2 {
    /// Validates finiteness, FOV degeneracy, near/far ordering, and basis.
    pub fn validate(&self) -> Result<(), IrError> {
        let values = [
            self.pos[0],
            self.pos[1],
            self.pos[2],
            self.target[0],
            self.target[1],
            self.target[2],
            self.up[0],
            self.up[1],
            self.up[2],
            self.fov_deg,
            self.near,
            self.far,
        ];
        if values.iter().any(|value| !value.is_finite()) {
            return Err(IrError::InvalidCameraV2 {
                message: "camera fields must all be finite".to_string(),
            });
        }
        if self.fov_deg <= 0.0 || self.fov_deg >= 180.0 {
            return Err(IrError::InvalidCameraV2 {
                message: format!(
                    "fov_deg must be strictly between 0 and 180, found {}",
                    self.fov_deg
                ),
            });
        }
        let half = self.fov_deg.to_radians() * 0.5;
        let sin_half = half.sin();
        if sin_half.abs() <= 1.0e-12 {
            return Err(IrError::InvalidCameraV2 {
                message: format!("fov_deg {} is degenerate (sin_half ~ 0)", self.fov_deg),
            });
        }
        if self.near <= 0.0 {
            return Err(IrError::InvalidCameraV2 {
                message: format!("near must be > 0, found {}", self.near),
            });
        }
        if self.far <= self.near {
            return Err(IrError::InvalidCameraV2 {
                message: format!("far {} must be > near {}", self.far, self.near),
            });
        }
        let forward = sub3(self.target, self.pos);
        if len3(forward) <= 1.0e-12 {
            return Err(IrError::InvalidCameraV2 {
                message: "camera target coincides with position".to_string(),
            });
        }
        let right = cross3(forward, self.up);
        if len3(right) <= 1.0e-12 {
            return Err(IrError::InvalidCameraV2 {
                message: "camera up vector is parallel to the view direction".to_string(),
            });
        }
        Ok(())
    }

    /// Returns the pinhole focal length `cos_half / sin_half` (`cot(fov/2)`).
    pub fn focal(&self) -> Result<f64, IrError> {
        self.validate()?;
        let half = self.fov_deg.to_radians() * 0.5;
        let sin_half = half.sin();
        let cos_half = half.cos();
        let focal = cos_half / sin_half;
        if !focal.is_finite() || focal <= 0.0 {
            return Err(IrError::InvalidCameraV2 {
                message: format!("fov_deg {} yields a degenerate focal length", self.fov_deg),
            });
        }
        Ok(focal)
    }
}

/// Tone-mapping curve used by [`PostOpV2::ToneMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToneMapMode {
    /// No filmic curve (clamp linear then encode sRGB).
    None,
    /// Extended Reinhard `x / (1 + x)`.
    Reinhard,
    /// ACES Filmic fitted curve.
    AcesFilmic,
    /// AgX log-encoded curve.
    Agx,
}

impl ToneMapMode {
    /// Encodes the tone map as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Reinhard => 1,
            Self::AcesFilmic => 2,
            Self::Agx => 3,
        }
    }

    /// Decodes a canonical byte value into a tone-map mode.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::Reinhard),
            2 => Some(Self::AcesFilmic),
            3 => Some(Self::Agx),
            _ => None,
        }
    }

    /// Returns the canonical `.rir` token.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Reinhard => "reinhard",
            Self::AcesFilmic => "aces_filmic",
            Self::Agx => "agx",
        }
    }

    /// Parses a canonical `.rir` token.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "none" => Some(Self::None),
            "reinhard" => Some(Self::Reinhard),
            "aces_filmic" => Some(Self::AcesFilmic),
            "agx" => Some(Self::Agx),
            _ => None,
        }
    }
}

/// A GPU-friendly post-processing operation in the v0.2 instruction stream.
///
/// `Dof`, `Bloom`, `Exposure`, and `ToneMap` operate on the linear-HDR
/// shutter accumulation buffer created by [`OpV2::BeginShutter`] and
/// [`OpV2::EndShutterSample`]; `ToneMap` resolves the accumulation buffer to
/// the display canvas. All remaining operations operate in place on the
/// active display canvas.
#[derive(Debug, Clone, PartialEq)]
pub enum PostOpV2 {
    /// Mix `amount` of the inverted channel value.
    Invert {
        /// Invert mix `0..=1`.
        amount: f64,
    },
    /// Separable Gaussian blur (premultiplied RGBA, clamped edges).
    GaussianBlur {
        /// Blur radius (sigma = radius / 2).
        radius: f64,
    },
    /// Threshold bright pass blurred and added back to the canvas.
    Glow {
        /// Luminance threshold `0..=1`.
        threshold: f64,
        /// Threshold softness `0..=1`.
        softness: f64,
        /// Blur radius in pixels.
        radius: f64,
        /// Additive intensity.
        intensity: f64,
        /// Optional RGB tint (`None` preserves source hue).
        tint: Option<[u8; 3]>,
    },
    /// Deterministic haze/flare glow with optional mirrored reflection.
    HazeFlare {
        /// Overall strength.
        strength: f64,
        /// Mirror bright pass across the horizontal axis.
        reflection: bool,
        /// Reflection red tint.
        tint_r: f64,
        /// Reflection green tint.
        tint_g: f64,
        /// Reflection blue tint.
        tint_b: f64,
        /// Edge spill admission `0..=1`.
        spillage: f64,
        /// Softness `0..=1`.
        softness: f64,
        /// Normalized horizontal reach `0..=2`.
        reach: f64,
        /// Log2 direct exposure.
        exposure: f64,
        /// Log2 reflection exposure.
        reflection_exposure: f64,
    },
    /// Hue rotation, saturation multiplier, and lightness shift.
    HueSaturation {
        /// Hue rotation in degrees.
        hue: f64,
        /// Saturation multiplier.
        saturation: f64,
        /// Lightness shift in `[-1, 1]`.
        lightness: f64,
    },
    /// 4-neighbor Laplacian sharpening.
    Sharpen {
        /// Sharpen strength `0..=100`.
        amount: f64,
    },
    /// Gaussian unsharp mask.
    UnsharpMask {
        /// Strength `0..=500`.
        amount: f64,
        /// Gaussian radius.
        radius: f64,
        /// Difference threshold `0..=1`.
        threshold: f64,
    },
    /// Single-pass velocity-buffer motion blur on the linear-HDR accumulation
    /// buffer. The local per-pixel velocity (pixels per frame) is scaled by
    /// `shutter_angle_deg / 360.0` and gathered symmetrically around the
    /// shutter interval center offset by `phase_deg`.
    VelocityMotionBlur {
        /// Shutter open angle in degrees, within `(0, 360]`.
        shutter_angle_deg: f64,
        /// Shutter phase offset in degrees relative to frame center.
        phase_deg: f64,
    },
    /// Linear-HDR depth of field gather on the shutter accumulation buffer.
    Dof {
        /// Focal length in millimetres.
        focal_length_mm: f64,
        /// Sensor width in millimetres.
        sensor_width_mm: f64,
        /// Aperture f-stop.
        f_stop: f64,
        /// Maximum circle-of-confusion radius in pixels.
        max_coc_px: f64,
        /// Manual focus distance in world units (`None` = center autofocus).
        focus_distance: Option<f64>,
    },
    /// Linear-HDR optical bloom on the shutter accumulation buffer.
    Bloom {
        /// Luminance threshold `0..=1`.
        threshold: f64,
        /// Soft knee `0..=1`.
        soft_knee: f64,
        /// Bloom intensity.
        intensity: f64,
        /// Pyramid octave count.
        octaves: u32,
    },
    /// Linear-HDR exposure multiplier (`2^ev`).
    Exposure {
        /// Exposure value in stops.
        ev: f64,
    },
    /// Tone-map the linear-HDR accumulation buffer into display sRGB.
    ToneMap {
        /// Tone-mapping curve.
        mode: ToneMapMode,
    },
    /// Primary Lift / Gamma / Gain / Offset color wheels evaluated in linear
    /// light on the shutter accumulation buffer. Per channel:
    /// `v = max(0, x * (1 - lift) + lift)`, `v = v^(1 / gamma)`,
    /// `out = v * gain + offset`.
    ColorGrade {
        /// Per-channel lift `[r, g, b]` (black-point shift; `0` = identity).
        lift: [f64; 3],
        /// Per-channel gamma `[r, g, b]` (`> 0`; `1` = identity).
        gamma: [f64; 3],
        /// Per-channel gain `[r, g, b]` (`>= 0`; `1` = identity).
        gain: [f64; 3],
        /// Per-channel additive offset `[r, g, b]` (`0` = identity).
        offset: [f64; 3],
    },
    /// Linear-light 3D LUT lookup from [`ResourcePoolV2::luts`].
    Lut3D {
        /// Pool slot index of the 3D LUT resource.
        lut_id: u32,
        /// Linear mix strength `0..=1` between input (`0`) and LUT output (`1`).
        strength: f64,
        /// LUT interpolation kernel (`trilinear` default or `tetrahedral`).
        interpolation: LutInterpolation,
    },
    /// Linear-light 1D RGB / Luma curve lookup from
    /// [`ResourcePoolV2::curves`].
    Curves {
        /// Pool slot index of the baked 1D curve LUT resource.
        lut_id: u32,
        /// When true, the luma curve is applied after the RGB curves.
        luma: bool,
    },
    /// Linear-light Hue-vs-Sat and Hue-vs-Hue parametric curves from
    /// [`ResourcePoolV2::hue_curves`].
    HueCurves {
        /// Pool slot index of the baked hue curve LUT resource.
        lut_id: u32,
    },
    /// Display-space HSL qualifier / chroma-key matte generator integrated
    /// with the four existing matte modes.
    HslQualifier {
        /// Hue selection center in degrees (`[0, 360]`).
        hue_center_deg: f64,
        /// Hue selection half-width in degrees (`(0, 180]`).
        hue_range_deg: f64,
        /// Lower saturation bound (`[0, 1]`).
        sat_min: f64,
        /// Upper saturation bound (`[0, 1]`, `> sat_min`).
        sat_max: f64,
        /// Lower Rec.709 luminance bound (`[0, 1]`).
        luma_min: f64,
        /// Upper Rec.709 luminance bound (`[0, 1]`, `> luma_min`).
        luma_max: f64,
        /// Soft-edge falloff width (`[0, 1]`).
        softness: f64,
        /// Matte extraction mode.
        matte_mode: QualifierMatteMode,
    },
    /// Deterministic display-space film grain.
    ///
    /// Each pixel adds a stateless hash-derived signed luminance offset
    /// seeded by `(frame_index, x, y)` scaled by `amount`. `amount == 0` is a
    /// bit-identical identity.
    FilmGrain {
        /// Grain strength in `[0, 1]` (0 = identity, 1 = +/- 0.5 full-scale).
        amount: f64,
    },
    /// Deterministic radial (lateral) chromatic aberration.
    ///
    /// Red and blue channels are radially resampled by
    /// `1 + strength` and `1 - strength` respectively around the image
    /// center with bilinear filtering; green and alpha stay untouched.
    /// `strength == 0` is a bit-identical identity.
    ChromaticAberration {
        /// Lateral aberration strength in `[0, 1]` (0 = identity).
        strength: f64,
    },
    /// Opt-in physical Brown-Conrady radial lens distortion with natural
    /// `cos^4 theta` vignette evaluated on the linear-HDR accumulation
    /// buffer.
    ///
    /// For each destination pixel center offset `(dx, dy)` from the buffer
    /// center with normalized radius
    /// `r_norm = clamp(|(dx, dy)| / half_diagonal, 0, 1)`:
    /// - radial distortion resamples premultiplied linear RGBA at
    ///   `center + (dx, dy) * (1 + k1 * r_norm^2 + k2 * r_norm^4)` with
    ///   clamped bilinear filtering;
    /// - natural vignette defines `theta = atan(r_norm * tan(fov_deg / 2))`,
    ///   `cos4 = 1 / (1 + r_norm^2 * tan^2(fov_deg / 2))^2`, and multiplies
    ///   premultiplied linear RGB by `1 + cos4_vignette * (cos4 - 1)`,
    ///   preserving alpha.
    ///
    /// Zero `k1`, `k2`, and `cos4_vignette` is a bit-identical identity.
    /// Binary post-op tag `20`.
    LensDistortion {
        /// Brown-Conrady radial coefficient `k1` in `[-1, 1]`.
        k1: f64,
        /// Brown-Conrady radial coefficient `k2` in `[-1, 1]`.
        k2: f64,
        /// Natural `cos^4` vignette strength in `[0, 1]` (`0` = off).
        cos4_vignette: f64,
        /// Vertical field of view in degrees `(0, 180)` used to define
        /// `theta = atan(r_norm * tan(fov/2))`.
        fov_deg: f64,
    },
    /// Deterministic display-space turbulent displacement VFX.
    ///
    /// Two decorrelated integer-hash value-noise FBM fields produce
    /// `(dx, dy)` displacement in pixels, resampling premultiplied RGBA with
    /// clamped bilinear filtering. Evolution is stateless:
    /// `cycles = frame_index * speed / (rate.num / rate.den)`. `amplitude_px
    /// == 0` is a bit-identical identity. Binary post-op tag `21`.
    TurbulentDisplace {
        /// Integer seed (`u64`).
        seed: u64,
        /// Noise frequency within `(0, 1024]`.
        frequency: f64,
        /// FBM octave count within `[1, 8]`.
        octaves: u32,
        /// FBM persistence within `[0, 1]`.
        persistence: f64,
        /// Peak displacement amplitude in pixels (`>= 0`).
        amplitude_px: f64,
        /// Evolution speed in noise cycles per second (finite).
        speed: f64,
    },
    /// Opt-in linear-HDR bloom that only fires strictly above an HDR
    /// luminance threshold (`threshold > 1.0`). A hard bright pass keeps
    /// `max(r, g, b) * (1 - threshold / max)` above `threshold`, followed by a
    /// separable Gaussian blur (`sigma = radius / 2`, kernel half-width
    /// `ceil(3 * sigma)`, clamped edges) added back to the linear HDR buffer
    /// scaled by `intensity`. SDR content at or below `1.0` never produces
    /// glare. Binary post-op tag `22`.
    HdrBloom {
        /// HDR luminance threshold in `(1.0, 64.0]`.
        threshold: f64,
        /// Additive bloom intensity in `[0, 16]`.
        intensity: f64,
        /// Gaussian blur radius in pixels in `(0, 64]`.
        radius: f64,
    },
    /// User WGSL shader in the `camera` stage operating on the linear-HDR
    /// accumulation buffer with 3D-aware G-buffer inputs (`t_color`,
    /// `t_depth`, `t_velocity`, `s_input`, `uniforms`).
    ///
    /// Requires an active shutter accumulation and an available `wgpu` GPU
    /// backend; CPU-only execution fails loudly with
    /// `BackendError::UnsupportedV2Op`.
    CustomShader {
        /// Pool slot in [`ResourcePoolV2::shaders`] (must be stage `camera`).
        shader_id: u32,
        /// Up to four `vec4<f32>` uniform parameter slots exposed to the
        /// shader.
        params: [[f64; 4]; 4],
    },
    /// Radial zoom/streaks blur.
    ///
    /// Each pixel gathers `samples` premultiplied RGBA taps along the radial
    /// line to `center` at scales `1 + strength * (t - 0.5)` for
    /// `t = i / (samples - 1)`, `i in 0..samples`, with clamped bilinear
    /// filtering, and averages them. `strength == 0` is a bit-identical
    /// identity. Binary post-op tag `23`.
    ZoomBlur {
        /// Normalized center `[x, y]` within `[0, 1]^2`.
        center: [f64; 2],
        /// Radial blur strength within `[0, 2]`.
        strength: f64,
        /// Number of radial taps within `[2, 64]`.
        samples: u32,
    },
    /// Radial UV swirl distortion around `center`.
    ///
    /// For a pixel at offset `(dx, dy)` from `center` with radius `r`:
    /// `falloff = 1 - (r / radius)^2` for `r < radius` (zero outside), the
    /// sample offset is rotated by `angle_deg * strength * falloff` degrees
    /// and resampled with clamped bilinear filtering. Binary post-op tag `24`.
    Swirl {
        /// Normalized center `[x, y]` within `[0, 1]^2`.
        center: [f64; 2],
        /// Influence radius in pixels (`>= 0`; `0` is identity).
        radius: f64,
        /// Signed strength multiplier within `[-4, 4]`.
        strength: f64,
        /// Rotation angle in degrees within `[-360, 360]`.
        angle_deg: f64,
    },
    /// Concentric circular ripple displacement around `center`.
    ///
    /// For radius `r` in pixels from `center`, the radial displacement is
    /// `amplitude * weight(r) * sin(2*pi*frequency*(r/radius) + radians(phase))`
    /// where `weight` is `1` inside `radius * (1 - falloff)` and ramps
    /// linearly to `0` at `radius`. Binary post-op tag `25`.
    CircularRipple {
        /// Normalized center `[x, y]` within `[0, 1]^2`.
        center: [f64; 2],
        /// Wave frequency in cycles across `radius`, within `(0, 1024]`.
        frequency: f64,
        /// Peak radial displacement in pixels (`>= 0`).
        amplitude: f64,
        /// Phase offset in degrees (finite).
        phase: f64,
        /// Outer influence radius in pixels (`>= 0`; `0` is identity).
        radius: f64,
        /// Outer falloff fraction within `[0, 1]`.
        falloff: f64,
    },
    /// Sobel edge-detect glow / outline.
    ///
    /// A normalized 3x3 Sobel gradient magnitude over straight-color Rec.709
    /// luma is thresholded to `[0, 1]`, blurred by a separable Gaussian with
    /// `sigma = radius / 2`, scaled by `intensity`, and composited over the
    /// source as an opaque `color` overlay. Binary post-op tag `26`.
    EdgeGlow {
        /// Overlay glow color `[r, g, b]`.
        color: [u8; 3],
        /// Gradient threshold within `[0, 1]`.
        threshold: f64,
        /// Additive overlay strength within `[0, 16]`.
        intensity: f64,
        /// Gaussian blur radius in pixels within `[0, 64]`.
        radius: f64,
    },
    /// Smooth RGB color replacement.
    ///
    /// The straight-color RGB distance
    /// `d = sqrt(((r-tr)^2 + (g-tg)^2 + (b-tb)^2) / 3)` selects a linear blend
    /// weight toward `new_color`: `1` for `d <= tolerance`, linearly fading to
    /// `0` at `d = tolerance + softness`. Binary post-op tag `27`.
    ReplaceColor {
        /// Source color `[r, g, b]` to replace.
        target_color: [u8; 3],
        /// Replacement color `[r, g, b]`.
        new_color: [u8; 3],
        /// Full-replacement distance radius within `[0, 1]`.
        tolerance: f64,
        /// Soft-edge width within `[0, 1]`.
        softness: f64,
    },
    /// Deterministic crisp block quantization.
    ///
    /// Each `block_size x block_size` block samples the pixel at its integer
    /// center `(bx + block_size / 2, by + block_size / 2)` (clamped) and
    /// replicates it. `block_size == 1` is a bit-identical identity. Binary
    /// post-op tag `28`.
    Pixelate {
        /// Block size in pixels within `[1, 1024]`.
        block_size: u32,
    },
    /// Chromatic / spectral gradient mapping.
    ///
    /// Straight-color Rec.709 luma `L` maps to hue
    /// `h = fract(phase + L * spread)`; the pure spectral RGB at `h` is scaled
    /// by `L` and blended with the source by `mix`. Binary post-op tag `29`.
    SpectralMap {
        /// Hue cycle offset within `[0, 1]`.
        phase: f64,
        /// Luminance-to-hue spread within `[0, 4]`.
        spread: f64,
        /// Blend mix within `[0, 1]` (`0` is identity).
        mix: f64,
    },
    /// Volumetric radial light rays.
    ///
    /// Each pixel gathers `samples` premultiplied taps along the line from the
    /// pixel toward `center`; each tap contributes its bright-pass residual
    /// above `threshold` weighted by a geometric `decay` per sample, scaled by
    /// `intensity` and added back to the source. Binary post-op tag `30`.
    RadialRays {
        /// Normalized center `[x, y]` within `[0, 1]^2`.
        center: [f64; 2],
        /// Additive ray intensity within `[0, 16]`.
        intensity: f64,
        /// Per-sample decay multiplier within `[0, 1]`.
        decay: f64,
        /// Number of radial taps within `[2, 64]`.
        samples: u32,
        /// Bright-pass luminance threshold within `[0, 1]`.
        threshold: f64,
    },
}

/// A perspective-projected textured or solid quad in world space.
///
/// Corners are ordered `TL, TR, BR, BL` (top-left, top-right, bottom-right,
/// bottom-left) when viewed from the front. The implicit UVs are
/// `(0,0), (1,0), (1,1), (0,1)`.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawQuad3DV2 {
    /// Four world-space corner positions.
    pub corners: [[f64; 3]; 4],
    /// Optional texture pool slot; `None` renders the solid tint color.
    pub texture: Option<u32>,
    /// Straight-alpha RGBA tint multiplied into the sampled color.
    pub tint: [u8; 4],
    /// Global opacity multiplier `0..=255`.
    pub opacity: u8,
    /// Blend mode.
    pub blend: BlendMode,
    /// Optional mask texture pool slot.
    pub mask: Option<u32>,
    /// How the mask texture modulates the source alpha.
    pub mask_mode: MaskMode,
    /// When true, participate in the shared Z-buffer. When false, the quad
    /// composites strictly in painter's order without depth test or depth write.
    pub depth_test: bool,
}

/// Directional light declaration for physically-based mesh shading.
///
/// `dir` points from the surface toward the light (the vector used in
/// `N·L`). It is normalized by the executor after validation requires a
/// non-degenerate vector. `color` is linear RGB in `[0, 1]` and `intensity`
/// is a non-negative scalar radiance multiplier.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectionalLightV2 {
    /// Direction pointing toward the light (non-zero, finite).
    pub dir: [f64; 3],
    /// Linear RGB light color (each channel finite and `>= 0`).
    pub color: [f64; 3],
    /// Non-negative radiance multiplier (finite).
    pub intensity: f64,
    /// When true, the executor renders a deterministic orthographic depth
    /// shadow map and applies 3x3 PCF soft shadow sampling.
    pub cast_shadow: bool,
}

/// Uniform ambient / HDR environment irradiance for PBR mesh shading.
///
/// The environment is modeled as a constant linear radiance field of
/// `color * intensity`; diffuse and specular responses are computed from it
/// analytically without a cubemap.
#[derive(Debug, Clone, PartialEq)]
pub struct AmbientLightV2 {
    /// Linear RGB ambient color (each channel finite and `>= 0`).
    pub color: [f64; 3],
    /// Non-negative radiance multiplier (finite).
    pub intensity: f64,
}

/// Reference to a content-addressed HDR environment map in
/// [`ResourcePoolV2::environments`].
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentRefV2 {
    /// Pool slot index.
    pub map: u32,
    /// Non-negative scalar radiance multiplier.
    pub intensity: f64,
}

/// Complete deterministic lighting state established by [`OpV2::SetLighting`].
#[derive(Debug, Clone, PartialEq)]
pub struct LightingV2 {
    /// Optional directional light (also the shadow-casting light).
    pub directional: Option<DirectionalLightV2>,
    /// Uniform ambient / environment irradiance (studio gradient fallback when
    /// `environment` is `None`).
    pub ambient: AmbientLightV2,
    /// Optional HDR environment map reference replacing the analytic studio
    /// gradient IBL.
    pub environment: Option<EnvironmentRefV2>,
    /// Square shadow-map resolution in texels.
    pub shadow_map_size: u32,
    /// Deterministic point lights with inverse-square + smooth range cutoff.
    pub point_lights: Vec<PointLightV2>,
    /// Deterministic spot lights with range attenuation + smooth cone falloff.
    pub spot_lights: Vec<SpotLightV2>,
}

/// Positional point light for physically-based mesh shading.
#[derive(Debug, Clone, PartialEq)]
pub struct PointLightV2 {
    /// World-space light position.
    pub pos: [f64; 3],
    /// Linear RGB light color (each channel finite and `>= 0`).
    pub color: [f64; 3],
    /// Non-negative radiance multiplier.
    pub intensity: f64,
    /// Finite positive range cutoff.
    pub range: f64,
}

/// Positional spot light for physically-based mesh shading.
#[derive(Debug, Clone, PartialEq)]
pub struct SpotLightV2 {
    /// World-space light position.
    pub pos: [f64; 3],
    /// World-space cone target (must differ from `pos`).
    pub target: [f64; 3],
    /// Linear RGB light color (each channel finite and `>= 0`).
    pub color: [f64; 3],
    /// Non-negative radiance multiplier.
    pub intensity: f64,
    /// Finite positive range cutoff.
    pub range: f64,
    /// Inner cone half-angle in degrees (`0 < inner <= outer`).
    pub inner_angle_deg: f64,
    /// Outer cone half-angle in degrees (`inner <= outer <= 180`).
    pub outer_angle_deg: f64,
}

/// Metallic/roughness PBR material parameters for [`DrawMesh3DV2`].
#[derive(Debug, Clone, PartialEq)]
pub struct PbrMaterialV2 {
    /// Linear base color (albedo) in `[0, 1]` per channel.
    pub base_color: [f64; 3],
    /// Metalness in `[0, 1]` (`0` = dielectric, `1` = metal).
    pub metallic: f64,
    /// Perceptual roughness in `[MIN_PBR_ROUGHNESS, 1]`.
    pub roughness: f64,
    /// Linear emissive radiance (`>= 0` per channel).
    pub emissive: [f64; 3],
    /// Optional `baseColorTexture` pool slot (sRGB, multiplied by `base_color`).
    pub base_color_texture: Option<u32>,
    /// Optional `metallicRoughnessTexture` pool slot (linear: G = roughness,
    /// B = metallic; multiplied by `roughness` / `metallic`).
    pub metallic_roughness_texture: Option<u32>,
    /// Optional tangent-space normal map pool slot (linear RGB).
    pub normal_map: Option<u32>,
    /// Non-negative normal-map strength multiplier (`1.0` = unmodified).
    pub normal_scale: f64,
}

/// Instanced custom-shaded 3D billboard geometry using a `scene_3d` WGSL
/// shader from [`ResourcePoolV2::shaders`].
///
/// The backend draws `instances` instanced quads (two triangles each) through
/// the shared 3D camera projection, `Depth32Float` Z-buffer, lighting state,
/// and shadow map used by [`DrawMesh3DV2`]. The vertex stage deterministically
/// hashes each instance index with the op seed and `t = frame_index / fps` to
/// produce camera-facing world-space billboards.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawCustom3DV2 {
    /// Shader pool slot in [`ResourcePoolV2::shaders`] (stage `scene_3d`).
    pub shader: u32,
    /// Total instance count (`1..=MAX_CUSTOM3D_INSTANCES`).
    pub instances: u32,
    /// Deterministic hashing seed.
    pub seed: u64,
    /// World-space particle bounds minimum (`min < max` per axis).
    pub bounds_min: [f64; 3],
    /// World-space particle bounds maximum (`min < max` per axis).
    pub bounds_max: [f64; 3],
    /// Billboard half-size in world units (`> 0`).
    pub size_world: f64,
    /// Closed-form drift speed in world units per second (`>= 0`).
    pub speed: f64,
    /// Up to four `vec4<f32>` uniform parameter slots exposed to the shader.
    pub params: [[f64; 4]; 4],
    /// When true, depth-test against the shared `Depth32Float` Z-buffer.
    pub depth_test: bool,
}

/// Rasterizes a content-addressed triangle mesh with a GGX metallic/roughness
/// PBR material.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawMesh3DV2 {
    /// Mesh pool slot in [`ResourcePoolV2::meshes`].
    pub mesh: u32,
    /// Row-major affine world transform matrix (`p_world = M * [p, 1]^T`).
    /// The bottom row must be exactly `[0, 0, 0, 1]` and the upper-left 3x3
    /// block must be invertible.
    pub transform: [[f64; 4]; 4],
    /// Metallic/roughness PBR material.
    pub material: PbrMaterialV2,
    /// Global opacity multiplier `0..=255`.
    pub opacity: u8,
    /// When true, participate in the shared Z-buffer.
    pub depth_test: bool,
    /// Optional per-object screen-space velocity in pixels per frame
    /// (written to the velocity buffer for `VelocityMotionBlur`).
    pub velocity: Option<[f64; 2]>,
}

/// One per-instance record in a content-addressed [`InstanceBufferV2`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeshInstanceV2 {
    /// Row-major affine world transform (`p_world = M * [p, 1]^T`). The bottom
    /// row must be exactly `[0, 0, 0, 1]` and the upper-left 3x3 invertible.
    pub transform: [[f64; 4]; 4],
    /// Linear RGBA multiplier: RGB scales both `base_color` and `emissive`
    /// (values `>= 0`, unbounded above for HDR emitters), alpha scales the
    /// op-level opacity.
    pub tint: [f64; 4],
}

/// Content-addressed instance buffer for [`OpV2::DrawMesh3DInstanced`].
///
/// A single mesh resource plus one compact `InstanceBufferV2` can describe
/// thousands of identical blocks/props while keeping `.rseq` small.
#[derive(Debug, Clone, PartialEq)]
pub struct InstanceBufferV2 {
    /// Pool slot index (must equal the position in
    /// [`ResourcePoolV2::instances`]).
    pub id: u32,
    /// Per-instance transforms and linear RGBA tints.
    pub instances: Vec<MeshInstanceV2>,
    /// SHA-256 content address over the instance stream.
    pub sha256: [u8; 32],
}

impl InstanceBufferV2 {
    /// Constructs a validated instance buffer and computes its SHA-256 content
    /// address.
    pub fn new(id: u32, instances: Vec<MeshInstanceV2>) -> Result<Self, IrError> {
        let buffer = Self {
            id,
            sha256: instance_hash(&instances),
            instances,
        };
        buffer.validate()?;
        Ok(buffer)
    }

    /// Validates non-empty bounded count, finite transforms with affine bottom
    /// rows and invertible upper-left 3x3 blocks, finite non-negative RGB tint,
    /// alpha within `[0, 1]`, and SHA-256 content address.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.instances.is_empty() {
            return Err(IrError::InvalidResourceV2 {
                message: format!("instance buffer {} has no instances", self.id),
            });
        }
        if self.instances.len() > MAX_MESH_INSTANCES_V2 {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "instance buffer {} has {} instances, maximum is {MAX_MESH_INSTANCES_V2}",
                    self.id,
                    self.instances.len()
                ),
            });
        }
        for (index, instance) in self.instances.iter().enumerate() {
            validate_instance_transform(index, &instance.transform).map_err(|message| {
                IrError::InvalidResourceV2 {
                    message: format!("instance buffer {} record {index}: {message}", self.id),
                }
            })?;
            for (channel, value) in instance.tint.iter().enumerate() {
                if !value.is_finite() {
                    return Err(IrError::InvalidResourceV2 {
                        message: format!(
                            "instance buffer {} record {index} tint channel {channel} must be finite, found {value}",
                            self.id
                        ),
                    });
                }
                if channel < 3 && *value < 0.0 {
                    return Err(IrError::InvalidResourceV2 {
                        message: format!(
                            "instance buffer {} record {index} tint channel {channel} must be >= 0, found {value}",
                            self.id
                        ),
                    });
                }
                if channel == 3 && !(0.0..=1.0).contains(value) {
                    return Err(IrError::InvalidResourceV2 {
                        message: format!(
                            "instance buffer {} record {index} tint alpha must be within [0, 1], found {value}",
                            self.id
                        ),
                    });
                }
            }
        }
        let digest = instance_hash(&self.instances);
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "instance buffer {} SHA-256 content address mismatch",
                    self.id
                ),
            });
        }
        Ok(())
    }
}

/// Rasterizes one content-addressed triangle mesh across every record of a
/// content-addressed [`InstanceBufferV2`] with a GGX metallic/roughness PBR
/// material.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawMesh3DInstancedV2 {
    /// Mesh pool slot in [`ResourcePoolV2::meshes`].
    pub mesh: u32,
    /// Instance buffer pool slot in [`ResourcePoolV2::instances`].
    pub instances: u32,
    /// Metallic/roughness PBR material (multiplied by each record's linear
    /// RGBA tint).
    pub material: PbrMaterialV2,
    /// Global opacity multiplier `0..=255`.
    pub opacity: u8,
    /// When true, participate in the shared Z-buffer.
    pub depth_test: bool,
    /// Optional per-instance screen-space velocity in pixels per frame
    /// (written to the velocity buffer for `VelocityMotionBlur`).
    pub velocity: Option<[f64; 2]>,
}

/// A single undrawn instruction in a v0.2 frame program.
#[derive(Debug, Clone, PartialEq)]
pub enum OpV2 {
    /// Fills the entire framebuffer with an opaque RGB color (alpha 255).
    Clear {
        /// Fill color.
        rgb: [u8; 3],
    },
    /// Fills a contiguous run of flat pixel offsets with an opaque RGB color.
    FillSpan {
        /// Starting pixel offset into the framebuffer (row-major flat index).
        offset: usize,
        /// Number of contiguous pixels to fill.
        count: usize,
        /// Fill color.
        rgb: [u8; 3],
    },
    /// Fills an axis-aligned rectangle with an opaque RGB color.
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
        rgb: [u8; 3],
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
    /// Establishes the camera used by subsequent 3D draw instructions.
    SetCamera(CameraV2),
    /// Attaches per-corner screen-space velocity in pixels per frame to the
    /// immediately following `DrawQuad3D`, which writes it into the velocity
    /// buffer used by [`PostOpV2::VelocityMotionBlur`].
    SetVelocity {
        /// Screen-space velocity `(dx, dy)` in pixels per frame for
        /// `TL, TR, BR, BL` corners in the same order as `DrawQuad3D`.
        corners: [[f64; 2]; 4],
    },
    /// Rasterizes a textured or solid quad with depth test and blending.
    DrawQuad3D(DrawQuad3DV2),
    /// Establishes deterministic lighting (directional + ambient environment)
    /// for subsequent `DrawMesh3D` instructions.
    SetLighting(LightingV2),
    /// Rasterizes a triangle mesh with metallic/roughness PBR shading.
    DrawMesh3D(DrawMesh3DV2),
    /// Rasterizes a triangle mesh once per record in a content-addressed
    /// instance buffer with per-instance transform and linear RGBA tint.
    DrawMesh3DInstanced(DrawMesh3DInstancedV2),
    /// Renders instanced depth-tested 3D billboards with a `scene_3d` custom
    /// WGSL shader.
    DrawCustom3D(DrawCustom3DV2),
    /// Rasterizes an anti-aliased vector path in canvas pixel coordinates.
    DrawPath(DrawPathV2),
    /// Declares the linear working space for subsequent linear-HDR ops.
    SetWorkingSpace {
        /// Requested linear working space.
        space: WorkingSpace,
    },
    /// Composites another render target onto the active canvas.
    CompositeTarget {
        /// Source target identifier.
        source: u32,
        /// Blend mode applied during compositing.
        blend: BlendMode,
        /// Compositing opacity `0..=255`.
        opacity: u8,
        /// Matte mode applied during compositing.
        matte: MatteMode,
    },
    /// Pushes an offscreen render target and makes it active.
    PushTarget,
    /// Pops the active render target and restores the previous one.
    PopTarget,
    /// Applies a post-processing operation to the active display canvas or
    /// linear-HDR accumulation buffer.
    PostOp(PostOpV2),
    /// Begins temporal shutter accumulation with `samples` sub-frame passes
    /// over the given opaque background color.
    BeginShutter {
        /// Total sub-frame sample count (`>= 1`).
        samples: u32,
        /// Opaque background color composited behind each sample.
        background: [u8; 3],
    },
    /// Finalizes one shutter sub-frame sample into the linear-HDR
    /// accumulation buffer and clears the sample canvas for the next pass.
    EndShutterSample,
}

/// A validated, self-contained v0.2 frame program.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgramV2 {
    /// Frame header and geometry constraints.
    pub header: FrameHeader,
    /// Undrawn instructions in execution order.
    pub ops: Vec<OpV2>,
}

impl ProgramV2 {
    /// Validates the header and every v0.2 operation's structure.
    ///
    /// Resource references are validated separately by
    /// [`ProgramV2::validate_with_pool`] because the resource pool is external
    /// to the frame program.
    pub fn validate(&self) -> Result<(), IrError> {
        self.header.validate()?;
        if self.ops.len() > MAX_V2_OPS {
            return Err(IrError::TooManyOps {
                count: self.ops.len(),
            });
        }
        let total_pixels = self.header.pixel_count()?;
        let mut target_depth: usize = 0;
        let mut max_target_id: usize = 0;
        let mut lighting_set = false;
        let mut working_space_seen = false;
        for (op_index, op) in self.ops.iter().enumerate() {
            match op {
                OpV2::Clear { .. } => {}
                OpV2::FillSpan { offset, count, .. } => {
                    validate_fill_span(op_index, *offset, *count, total_pixels)?;
                }
                OpV2::BlitRect { x, y, w, h, .. } => {
                    validate_blit_rect(
                        op_index,
                        *x,
                        *y,
                        *w,
                        *h,
                        self.header.width,
                        self.header.height,
                    )?;
                }
                OpV2::BlitPixels {
                    offset,
                    stride,
                    w,
                    h,
                    pixels,
                } => {
                    validate_blit_pixels(op_index, *offset, *stride, *w, *h, pixels, total_pixels)?;
                }
                OpV2::SetCamera(camera) => {
                    camera.validate()?;
                }
                OpV2::SetVelocity { corners } => {
                    for (corner_index, corner) in corners.iter().enumerate() {
                        if corner.iter().any(|value| !value.is_finite()) {
                            return Err(IrError::InvalidOpV2 {
                                op_index,
                                message: format!(
                                    "set_velocity corner {corner_index} has a non-finite component"
                                ),
                            });
                        }
                    }
                    if !matches!(self.ops.get(op_index + 1), Some(OpV2::DrawQuad3D(_))) {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: "set_velocity must be immediately followed by draw_quad3d"
                                .to_string(),
                        });
                    }
                }
                OpV2::DrawQuad3D(quad) => {
                    validate_quad(op_index, quad)?;
                }
                OpV2::SetLighting(lighting) => {
                    validate_lighting(op_index, lighting)?;
                    lighting_set = true;
                }
                OpV2::DrawMesh3D(mesh) => {
                    if !lighting_set {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: "draw_mesh3d requires a preceding set_lighting instruction"
                                .to_string(),
                        });
                    }
                    validate_mesh_draw(op_index, mesh)?;
                }
                OpV2::DrawMesh3DInstanced(mesh) => {
                    if !lighting_set {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: "draw_mesh3d_instanced requires a preceding set_lighting instruction"
                                .to_string(),
                        });
                    }
                    validate_mesh_instanced_draw(op_index, mesh)?;
                }
                OpV2::DrawCustom3D(draw) => {
                    if !lighting_set {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: "draw_custom3d requires a preceding set_lighting instruction"
                                .to_string(),
                        });
                    }
                    validate_custom3d_draw(op_index, draw)?;
                }
                OpV2::DrawPath(draw) => {
                    draw.validate().map_err(|error| IrError::InvalidOpV2 {
                        op_index,
                        message: format!("draw_path: {}", error.message),
                    })?;
                }
                OpV2::SetWorkingSpace { space } => {
                    let _ = space;
                    working_space_seen = true;
                }
                OpV2::PushTarget => {
                    if target_depth >= MAX_TARGET_DEPTH {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "push_target exceeds maximum render-target depth {MAX_TARGET_DEPTH}"
                            ),
                        });
                    }
                    target_depth += 1;
                    max_target_id = max_target_id.max(target_depth);
                }
                OpV2::PopTarget => {
                    if target_depth == 0 {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: "pop_target underflows the render-target stack".to_string(),
                        });
                    }
                    target_depth -= 1;
                }
                OpV2::CompositeTarget { source, .. } => {
                    if *source == 0 || *source > max_target_id as u32 {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "composite_target references unknown or not-yet-pushed source target {source}"
                            ),
                        });
                    }
                    if *source <= target_depth as u32 {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "composite_target source {source} is an active target on the stack"
                            ),
                        });
                    }
                }
                OpV2::PostOp(post_op) => {
                    validate_post_op(op_index, post_op)?;
                }
                OpV2::BeginShutter { samples, .. } => {
                    if *samples == 0 {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: "begin_shutter samples must be >= 1".to_string(),
                        });
                    }
                }
                OpV2::EndShutterSample => {}
            }
        }
        let _ = working_space_seen;
        if target_depth != 0 {
            return Err(IrError::InvalidOpV2 {
                op_index: self.ops.len().saturating_sub(1),
                message: format!("program ends with {target_depth} unclosed push_target target(s)"),
            });
        }
        Ok(())
    }

    /// Validates the program and all referenced resource pool slots.
    ///
    /// This strict entry point also re-validates every texture content hash via
    /// [`ResourcePoolV2::validate`]. Callers that already validated a shared pool
    /// once (for example streaming compilers or sequence decoders) may use
    /// [`ProgramV2::validate_references`] to avoid re-hashing every texture on
    /// every frame.
    pub fn validate_with_pool(&self, pool: &ResourcePoolV2) -> Result<(), IrError> {
        self.validate_references(pool)?;
        pool.validate()?;
        Ok(())
    }

    /// Validates the program structure and that every referenced texture or
    /// mask slot exists in `pool`, without re-validating pool texture hashes.
    ///
    /// Callers are responsible for having validated the pool itself (all
    /// [`TextureV2::new`] constructions are self-validating, and sequence
    /// decoders call [`ResourcePoolV2::validate`] once after decoding).
    pub fn validate_references(&self, pool: &ResourcePoolV2) -> Result<(), IrError> {
        self.validate()?;
        for (op_index, op) in self.ops.iter().enumerate() {
            if let OpV2::DrawQuad3D(quad) = op {
                if let Some(texture_id) = quad.texture {
                    if pool.texture(texture_id).is_none() {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "draw_quad3d references missing texture slot {texture_id}"
                            ),
                        });
                    }
                }
                if let Some(mask_id) = quad.mask {
                    if pool.texture(mask_id).is_none() {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!("draw_quad3d references missing mask slot {mask_id}"),
                        });
                    }
                }
            }
            if let OpV2::PostOp(PostOpV2::Lut3D { lut_id, .. }) = op {
                if pool.lut3d(*lut_id).is_none() {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("lut3d references missing lut pool slot {lut_id}"),
                    });
                }
            }
            if let OpV2::PostOp(PostOpV2::Curves { lut_id, .. }) = op {
                if pool.curve_lut(*lut_id).is_none() {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("curves references missing curve lut pool slot {lut_id}"),
                    });
                }
            }
            if let OpV2::PostOp(PostOpV2::HueCurves { lut_id }) = op {
                if pool.hue_curve_lut(*lut_id).is_none() {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "hue_curves references missing curve lut pool slot {lut_id}"
                        ),
                    });
                }
            }
            if let OpV2::DrawPath(draw) = op {
                if pool.path(draw.path).is_none() {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "draw_path references missing path pool slot {}",
                            draw.path
                        ),
                    });
                }
            }
            if let OpV2::SetLighting(lighting) = op {
                if let Some(environment) = &lighting.environment {
                    if pool.environment(environment.map).is_none() {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "set_lighting references missing environment pool slot {}",
                                environment.map
                            ),
                        });
                    }
                }
            }
            if let OpV2::DrawMesh3DInstanced(mesh) = op {
                if pool.instance_buffer(mesh.instances).is_none() {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "draw_mesh3d_instanced references missing instance buffer pool slot {}",
                            mesh.instances
                        ),
                    });
                }
                let Some(mesh_resource) = pool.mesh(mesh.mesh) else {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "draw_mesh3d_instanced references missing mesh pool slot {}",
                            mesh.mesh
                        ),
                    });
                };
                for (label, texture_id) in [
                    ("base_color_texture", mesh.material.base_color_texture),
                    (
                        "metallic_roughness_texture",
                        mesh.material.metallic_roughness_texture,
                    ),
                    ("normal_map", mesh.material.normal_map),
                ] {
                    if let Some(texture_id) = texture_id {
                        if pool.texture(texture_id).is_none() {
                            return Err(IrError::InvalidOpV2 {
                                op_index,
                                message: format!(
                                    "draw_mesh3d_instanced {label} references missing texture pool slot {texture_id}"
                                ),
                            });
                        }
                    }
                }
                if mesh.material.normal_map.is_some() {
                    if mesh_resource.texcoords.is_empty() {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "draw_mesh3d_instanced normal_map requires mesh {} to have per-vertex texcoords",
                                mesh.mesh
                            ),
                        });
                    }
                    if mesh_resource.normals.is_empty() {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "draw_mesh3d_instanced normal_map requires mesh {} to have per-vertex normals",
                                mesh.mesh
                            ),
                        });
                    }
                }
            }
            if let OpV2::DrawMesh3D(mesh) = op {
                let Some(mesh_resource) = pool.mesh(mesh.mesh) else {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "draw_mesh3d references missing mesh pool slot {}",
                            mesh.mesh
                        ),
                    });
                };
                for (label, texture_id) in [
                    ("base_color_texture", mesh.material.base_color_texture),
                    (
                        "metallic_roughness_texture",
                        mesh.material.metallic_roughness_texture,
                    ),
                    ("normal_map", mesh.material.normal_map),
                ] {
                    if let Some(texture_id) = texture_id {
                        if pool.texture(texture_id).is_none() {
                            return Err(IrError::InvalidOpV2 {
                                op_index,
                                message: format!(
                                    "draw_mesh3d {label} references missing texture pool slot {texture_id}"
                                ),
                            });
                        }
                    }
                }
                if mesh.material.normal_map.is_some() {
                    if mesh_resource.texcoords.is_empty() {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "draw_mesh3d normal_map requires mesh {} to have per-vertex texcoords",
                                mesh.mesh
                            ),
                        });
                    }
                    if mesh_resource.normals.is_empty() {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "draw_mesh3d normal_map requires mesh {} to have per-vertex normals",
                                mesh.mesh
                            ),
                        });
                    }
                }
            }
            if let OpV2::DrawCustom3D(draw) = op {
                let Some(shader) = pool.shader(draw.shader) else {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "draw_custom3d references missing shader pool slot {}",
                            draw.shader
                        ),
                    });
                };
                if shader.stage != crate::shader::ShaderStageV2::Scene3D {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "draw_custom3d shader slot {} has stage `{}`, expected `scene_3d`",
                            draw.shader,
                            shader.stage.token()
                        ),
                    });
                }
            }
            if let OpV2::PostOp(PostOpV2::CustomShader { shader_id, .. }) = op {
                let Some(shader) = pool.shader(*shader_id) else {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "custom_shader references missing shader pool slot {shader_id}"
                        ),
                    });
                };
                if shader.stage != crate::shader::ShaderStageV2::Camera {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "custom_shader shader slot {shader_id} has stage `{}`, expected `camera`",
                            shader.stage.token()
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

fn validate_fill_span(
    op_index: usize,
    offset: usize,
    count: usize,
    total_pixels: usize,
) -> Result<(), IrError> {
    match offset.checked_add(count) {
        Some(end) if offset <= total_pixels && end <= total_pixels => Ok(()),
        Some(_) => Err(IrError::FillSpanOutOfBounds {
            op_index,
            offset,
            count,
            total_pixels,
        }),
        None => Err(IrError::SpanArithmeticOverflow {
            op_index,
            offset,
            count,
        }),
    }
}

fn validate_blit_rect(
    op_index: usize,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    frame_width: u32,
    frame_height: u32,
) -> Result<(), IrError> {
    let right = u64::from(x) + u64::from(w);
    let bottom = u64::from(y) + u64::from(h);
    if right > u64::from(frame_width) || bottom > u64::from(frame_height) {
        return Err(IrError::BlitRectOutOfBounds {
            op_index,
            x,
            y,
            w,
            h,
            frame_width,
            frame_height,
        });
    }
    Ok(())
}

fn validate_blit_pixels(
    op_index: usize,
    offset: usize,
    stride: usize,
    w: u32,
    h: u32,
    pixels: &[u8],
    total_pixels: usize,
) -> Result<(), IrError> {
    let w_usize =
        usize::try_from(w).map_err(|_| IrError::BlitPixelsArithmeticOverflow { op_index })?;
    let h_usize =
        usize::try_from(h).map_err(|_| IrError::BlitPixelsArithmeticOverflow { op_index })?;
    let expected = w_usize
        .checked_mul(h_usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or(IrError::BlitPixelsArithmeticOverflow { op_index })?;
    if pixels.len() != expected {
        return Err(IrError::BlitPixelsLengthMismatch {
            op_index,
            w,
            h,
            expected,
            actual: pixels.len(),
        });
    }
    if offset > total_pixels {
        return Err(IrError::BlitPixelsOutOfBounds {
            op_index,
            offset,
            stride,
            w,
            h,
            total_pixels,
        });
    }
    if h_usize > 0 {
        let last_row_start = (h_usize - 1)
            .checked_mul(stride)
            .and_then(|delta| offset.checked_add(delta))
            .ok_or(IrError::BlitPixelsArithmeticOverflow { op_index })?;
        let last_row_end = last_row_start
            .checked_add(w_usize)
            .ok_or(IrError::BlitPixelsArithmeticOverflow { op_index })?;
        if last_row_end > total_pixels {
            return Err(IrError::BlitPixelsOutOfBounds {
                op_index,
                offset,
                stride,
                w,
                h,
                total_pixels,
            });
        }
    }
    Ok(())
}

fn validate_quad(op_index: usize, quad: &DrawQuad3DV2) -> Result<(), IrError> {
    for (corner_index, corner) in quad.corners.iter().enumerate() {
        for &coordinate in corner {
            if !coordinate.is_finite() {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "draw_quad3d corner {corner_index} has a non-finite coordinate"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn validate_lighting(op_index: usize, lighting: &LightingV2) -> Result<(), IrError> {
    let ambient = &lighting.ambient;
    for (channel, value) in ambient.color.iter().enumerate() {
        if !value.is_finite() || *value < 0.0 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting ambient color channel {channel} must be finite and >= 0, found {value}"
                ),
            });
        }
    }
    if !ambient.intensity.is_finite() || ambient.intensity < 0.0 {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "set_lighting ambient intensity must be finite and >= 0, found {}",
                ambient.intensity
            ),
        });
    }
    if !(MIN_SHADOW_MAP_SIZE..=MAX_SHADOW_MAP_SIZE).contains(&lighting.shadow_map_size) {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "set_lighting shadow_map_size {} must be within {}..={}",
                lighting.shadow_map_size, MIN_SHADOW_MAP_SIZE, MAX_SHADOW_MAP_SIZE
            ),
        });
    }
    if let Some(environment) = &lighting.environment {
        if !environment.intensity.is_finite() || environment.intensity < 0.0 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting environment intensity must be finite and >= 0, found {}",
                    environment.intensity
                ),
            });
        }
    }
    if let Some(dir) = &lighting.directional {
        for (component, value) in dir.dir.iter().enumerate() {
            if !value.is_finite() {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "set_lighting directional dir[{component}] must be finite, found {value}"
                    ),
                });
            }
        }
        let len_sq = dir.dir[0] * dir.dir[0] + dir.dir[1] * dir.dir[1] + dir.dir[2] * dir.dir[2];
        if !len_sq.is_finite() || len_sq <= 1.0e-12 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting directional dir must be non-degenerate, length^2={len_sq}"
                ),
            });
        }
        for (channel, value) in dir.color.iter().enumerate() {
            if !value.is_finite() || *value < 0.0 {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "set_lighting directional color channel {channel} must be finite and >= 0, found {value}"
                    ),
                });
            }
        }
        if !dir.intensity.is_finite() || dir.intensity < 0.0 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting directional intensity must be finite and >= 0, found {}",
                    dir.intensity
                ),
            });
        }
    }
    if lighting.point_lights.len() > MAX_POINT_LIGHTS_V2 {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "set_lighting point_lights count {} exceeds maximum {MAX_POINT_LIGHTS_V2}",
                lighting.point_lights.len()
            ),
        });
    }
    for (index, point) in lighting.point_lights.iter().enumerate() {
        if point.pos.iter().any(|value| !value.is_finite()) {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!("set_lighting point_lights[{index}] pos must be finite"),
            });
        }
        for (channel, value) in point.color.iter().enumerate() {
            if !value.is_finite() || *value < 0.0 {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "set_lighting point_lights[{index}] color channel {channel} must be finite and >= 0, found {value}"
                    ),
                });
            }
        }
        if !point.intensity.is_finite() || point.intensity < 0.0 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting point_lights[{index}] intensity must be finite and >= 0, found {}",
                    point.intensity
                ),
            });
        }
        if !point.range.is_finite() || point.range <= 0.0 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting point_lights[{index}] range must be finite and > 0, found {}",
                    point.range
                ),
            });
        }
    }
    if lighting.spot_lights.len() > MAX_SPOT_LIGHTS_V2 {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "set_lighting spot_lights count {} exceeds maximum {MAX_SPOT_LIGHTS_V2}",
                lighting.spot_lights.len()
            ),
        });
    }
    for (index, spot) in lighting.spot_lights.iter().enumerate() {
        if spot.pos.iter().any(|value| !value.is_finite())
            || spot.target.iter().any(|value| !value.is_finite())
        {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!("set_lighting spot_lights[{index}] pos and target must be finite"),
            });
        }
        let axis = [
            spot.target[0] - spot.pos[0],
            spot.target[1] - spot.pos[1],
            spot.target[2] - spot.pos[2],
        ];
        let len_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
        if !len_sq.is_finite() || len_sq <= 1.0e-12 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting spot_lights[{index}] target must differ from pos, length^2={len_sq}"
                ),
            });
        }
        for (channel, value) in spot.color.iter().enumerate() {
            if !value.is_finite() || *value < 0.0 {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "set_lighting spot_lights[{index}] color channel {channel} must be finite and >= 0, found {value}"
                    ),
                });
            }
        }
        if !spot.intensity.is_finite() || spot.intensity < 0.0 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting spot_lights[{index}] intensity must be finite and >= 0, found {}",
                    spot.intensity
                ),
            });
        }
        if !spot.range.is_finite() || spot.range <= 0.0 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting spot_lights[{index}] range must be finite and > 0, found {}",
                    spot.range
                ),
            });
        }
        if !spot.inner_angle_deg.is_finite()
            || !spot.outer_angle_deg.is_finite()
            || spot.inner_angle_deg <= 0.0
            || spot.inner_angle_deg > spot.outer_angle_deg
            || spot.outer_angle_deg > 180.0
        {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "set_lighting spot_lights[{index}] angles must satisfy 0 < inner <= outer <= 180, found inner={} outer={}",
                    spot.inner_angle_deg, spot.outer_angle_deg
                ),
            });
        }
    }
    Ok(())
}

fn validate_mesh_draw(op_index: usize, mesh: &DrawMesh3DV2) -> Result<(), IrError> {
    for (row, values) in mesh.transform.iter().enumerate() {
        for (col, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "draw_mesh3d transform[{row}][{col}] must be finite, found {value}"
                    ),
                });
            }
        }
    }
    if mesh.transform[3] != [0.0, 0.0, 0.0, 1.0] {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "draw_mesh3d transform bottom row must be [0, 0, 0, 1], found {:?}",
                mesh.transform[3]
            ),
        });
    }
    // Determinant of the upper-left 3x3 affine block must be non-zero so
    // normals and ray directions remain well-defined.
    let m = &mesh.transform;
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
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!("draw_mesh3d transform upper-left 3x3 block is singular (det={det})"),
        });
    }
    validate_material_v2(op_index, "draw_mesh3d", &mesh.material)?;
    validate_mesh_velocity(op_index, "draw_mesh3d", mesh.velocity)?;
    Ok(())
}

fn validate_material_v2(
    op_index: usize,
    op_name: &str,
    material: &PbrMaterialV2,
) -> Result<(), IrError> {
    for (channel, value) in material.base_color.iter().enumerate() {
        if !value.is_finite() || !(0.0..=1.0).contains(value) {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "{op_name} base_color channel {channel} must be finite and within [0, 1], found {value}"
                ),
            });
        }
    }
    if !material.metallic.is_finite() || !(0.0..=1.0).contains(&material.metallic) {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "{op_name} metallic must be finite and within [0, 1], found {}",
                material.metallic
            ),
        });
    }
    if !material.roughness.is_finite()
        || material.roughness < MIN_PBR_ROUGHNESS
        || material.roughness > 1.0
    {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "{op_name} roughness must be finite and within [{MIN_PBR_ROUGHNESS}, 1], found {}",
                material.roughness
            ),
        });
    }
    for (channel, value) in material.emissive.iter().enumerate() {
        if !value.is_finite() || *value < 0.0 {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "{op_name} emissive channel {channel} must be finite and >= 0, found {value}"
                ),
            });
        }
    }
    if !material.normal_scale.is_finite() || material.normal_scale < 0.0 {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "{op_name} normal_scale must be finite and >= 0, found {}",
                material.normal_scale
            ),
        });
    }
    Ok(())
}

fn validate_mesh_velocity(
    op_index: usize,
    op_name: &str,
    velocity: Option<[f64; 2]>,
) -> Result<(), IrError> {
    if let Some(velocity) = velocity {
        if velocity.iter().any(|value| !value.is_finite()) {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!("{op_name} velocity must be finite"),
            });
        }
    }
    Ok(())
}

fn validate_mesh_instanced_draw(
    op_index: usize,
    mesh: &DrawMesh3DInstancedV2,
) -> Result<(), IrError> {
    validate_material_v2(op_index, "draw_mesh3d_instanced", &mesh.material)?;
    validate_mesh_velocity(op_index, "draw_mesh3d_instanced", mesh.velocity)?;
    Ok(())
}

fn validate_custom3d_draw(op_index: usize, draw: &DrawCustom3DV2) -> Result<(), IrError> {
    if draw.instances == 0 || draw.instances > MAX_CUSTOM3D_INSTANCES {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "draw_custom3d instances {} must be within 1..={MAX_CUSTOM3D_INSTANCES}",
                draw.instances
            ),
        });
    }
    if !draw.size_world.is_finite() || draw.size_world <= 0.0 {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "draw_custom3d size_world must be finite and > 0, found {}",
                draw.size_world
            ),
        });
    }
    if !draw.speed.is_finite() || draw.speed < 0.0 {
        return Err(IrError::InvalidOpV2 {
            op_index,
            message: format!(
                "draw_custom3d speed must be finite and >= 0, found {}",
                draw.speed
            ),
        });
    }
    for axis in 0..3 {
        if !draw.bounds_min[axis].is_finite() || !draw.bounds_max[axis].is_finite() {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!("draw_custom3d bounds axis {axis} must be finite"),
            });
        }
        if draw.bounds_min[axis] >= draw.bounds_max[axis] {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: format!(
                    "draw_custom3d bounds_min[{axis}]={} must be < bounds_max[{axis}]={}",
                    draw.bounds_min[axis], draw.bounds_max[axis]
                ),
            });
        }
    }
    for (group, slot) in draw.params.iter().enumerate() {
        for (channel, value) in slot.iter().enumerate() {
            if !value.is_finite() {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "draw_custom3d params[{group}][{channel}] must be finite, found {value}"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn validate_post_op(op_index: usize, post_op: &PostOpV2) -> Result<(), IrError> {
    let values: Vec<f64> = match post_op {
        PostOpV2::Invert { amount } => vec![*amount],
        PostOpV2::GaussianBlur { radius } => vec![*radius],
        PostOpV2::Glow {
            threshold,
            softness,
            radius,
            intensity,
            ..
        } => vec![*threshold, *softness, *radius, *intensity],
        PostOpV2::HazeFlare {
            strength,
            tint_r,
            tint_g,
            tint_b,
            spillage,
            softness,
            reach,
            exposure,
            reflection_exposure,
            ..
        } => vec![
            *strength,
            *tint_r,
            *tint_g,
            *tint_b,
            *spillage,
            *softness,
            *reach,
            *exposure,
            *reflection_exposure,
        ],
        PostOpV2::HueSaturation {
            hue,
            saturation,
            lightness,
        } => vec![*hue, *saturation, *lightness],
        PostOpV2::Sharpen { amount } => vec![*amount],
        PostOpV2::UnsharpMask {
            amount,
            radius,
            threshold,
        } => vec![*amount, *radius, *threshold],
        PostOpV2::VelocityMotionBlur {
            shutter_angle_deg,
            phase_deg,
        } => {
            if !shutter_angle_deg.is_finite()
                || *shutter_angle_deg <= 0.0
                || *shutter_angle_deg > 360.0
            {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "velocity_motion_blur shutter_angle_deg must be finite and within (0, 360], found {shutter_angle_deg}"
                    ),
                });
            }
            vec![*shutter_angle_deg, *phase_deg]
        }
        PostOpV2::Dof {
            focal_length_mm,
            sensor_width_mm,
            f_stop,
            max_coc_px,
            focus_distance,
        } => {
            let mut values = vec![*focal_length_mm, *sensor_width_mm, *f_stop, *max_coc_px];
            if let Some(focus) = focus_distance {
                values.push(*focus);
            }
            values
        }
        PostOpV2::Bloom {
            threshold,
            soft_knee,
            intensity,
            ..
        } => vec![*threshold, *soft_knee, *intensity],
        PostOpV2::Exposure { ev } => vec![*ev],
        PostOpV2::ToneMap { .. } => Vec::new(),
        PostOpV2::ColorGrade {
            lift,
            gamma,
            gain,
            offset,
        } => {
            for (name, values) in [
                ("lift", lift),
                ("gamma", gamma),
                ("gain", gain),
                ("offset", offset),
            ] {
                for (channel, value) in values.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "color_grade {name} channel {channel} must be finite, found {value}"
                            ),
                        });
                    }
                }
            }
            for channel in 0..3 {
                if gamma[channel] <= 0.0 {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "color_grade gamma channel {channel} must be > 0, found {}",
                            gamma[channel]
                        ),
                    });
                }
                if gain[channel] < 0.0 {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "color_grade gain channel {channel} must be >= 0, found {}",
                            gain[channel]
                        ),
                    });
                }
            }
            Vec::new()
        }
        PostOpV2::Lut3D { strength, .. } => {
            if !strength.is_finite() || !(0.0..=1.0).contains(strength) {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "lut3d strength must be finite and within [0, 1], found {strength}"
                    ),
                });
            }
            vec![*strength]
        }
        PostOpV2::Curves { .. } | PostOpV2::HueCurves { .. } => Vec::new(),
        PostOpV2::HslQualifier {
            hue_center_deg,
            hue_range_deg,
            sat_min,
            sat_max,
            luma_min,
            luma_max,
            softness,
            ..
        } => {
            HslQualifier {
                hue_center_deg: *hue_center_deg,
                hue_range_deg: *hue_range_deg,
                sat_min: *sat_min,
                sat_max: *sat_max,
                luma_min: *luma_min,
                luma_max: *luma_max,
                softness: *softness,
            }
            .validate()
            .map_err(|message| IrError::InvalidOpV2 {
                op_index,
                message: format!("hsl qualifier {message}"),
            })?;
            Vec::new()
        }
        PostOpV2::FilmGrain { amount } => {
            if !amount.is_finite() || !(0.0..=1.0).contains(amount) {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "film_grain amount must be finite and within [0, 1], found {amount}"
                    ),
                });
            }
            vec![*amount]
        }
        PostOpV2::ChromaticAberration { strength } => {
            if !strength.is_finite() || !(0.0..=1.0).contains(strength) {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "chromatic_aberration strength must be finite and within [0, 1], found {strength}"
                    ),
                });
            }
            vec![*strength]
        }
        PostOpV2::HdrBloom {
            threshold,
            intensity,
            radius,
        } => {
            if !threshold.is_finite() || *threshold <= 1.0 || *threshold > 64.0 {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "hdr_bloom threshold must be finite and within (1.0, 64.0], found {threshold}"
                    ),
                });
            }
            if !intensity.is_finite() || !(0.0..=16.0).contains(intensity) {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "hdr_bloom intensity must be finite and within [0, 16], found {intensity}"
                    ),
                });
            }
            if !radius.is_finite() || *radius <= 0.0 || *radius > 64.0 {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "hdr_bloom radius must be finite and within (0, 64], found {radius}"
                    ),
                });
            }
            Vec::new()
        }
        PostOpV2::CustomShader { params, .. } => {
            for (group, slot) in params.iter().enumerate() {
                for (channel, value) in slot.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(IrError::InvalidOpV2 {
                            op_index,
                            message: format!(
                                "custom_shader params[{group}][{channel}] must be finite, found {value}"
                            ),
                        });
                    }
                }
            }
            Vec::new()
        }
        PostOpV2::LensDistortion {
            k1,
            k2,
            cos4_vignette,
            fov_deg,
        } => {
            crate::post::validate_lens_distortion_params(*k1, *k2, *cos4_vignette, *fov_deg)
                .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
        PostOpV2::TurbulentDisplace {
            frequency,
            octaves,
            persistence,
            amplitude_px,
            speed,
            ..
        } => {
            crate::post::validate_turbulent_displace_params(
                *frequency,
                *octaves,
                *persistence,
                *amplitude_px,
                *speed,
            )
            .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
        PostOpV2::ZoomBlur {
            center,
            strength,
            samples,
        } => {
            crate::post::validate_zoom_blur_params(*center, *strength, *samples)
                .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
        PostOpV2::Swirl {
            center,
            radius,
            strength,
            angle_deg,
        } => {
            crate::post::validate_swirl_params(*center, *radius, *strength, *angle_deg)
                .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
        PostOpV2::CircularRipple {
            center,
            frequency,
            amplitude,
            phase,
            radius,
            falloff,
        } => {
            crate::post::validate_circular_ripple_params(
                *center, *frequency, *amplitude, *phase, *radius, *falloff,
            )
            .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
        PostOpV2::EdgeGlow {
            threshold,
            intensity,
            radius,
            ..
        } => {
            crate::post::validate_edge_glow_params(*threshold, *intensity, *radius)
                .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
        PostOpV2::ReplaceColor {
            tolerance,
            softness,
            ..
        } => {
            crate::post::validate_replace_color_params(*tolerance, *softness)
                .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
        PostOpV2::Pixelate { block_size } => {
            crate::post::validate_pixelate_params(*block_size)
                .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
        PostOpV2::SpectralMap { phase, spread, mix } => {
            crate::post::validate_spectral_map_params(*phase, *spread, *mix)
                .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
        PostOpV2::RadialRays {
            center,
            intensity,
            decay,
            samples,
            threshold,
        } => {
            crate::post::validate_radial_rays_params(
                *center, *intensity, *decay, *samples, *threshold,
            )
            .map_err(|message| IrError::InvalidOpV2 { op_index, message })?;
            Vec::new()
        }
    };
    for value in values {
        if !value.is_finite() {
            return Err(IrError::InvalidOpV2 {
                op_index,
                message: "post-op parameter must be finite".to_string(),
            });
        }
    }
    Ok(())
}

fn encode_post_op(out: &mut Vec<u8>, post_op: &PostOpV2) {
    match post_op {
        PostOpV2::Invert { amount } => {
            out.push(0);
            write_f64(out, *amount);
        }
        PostOpV2::GaussianBlur { radius } => {
            out.push(1);
            write_f64(out, *radius);
        }
        PostOpV2::Glow {
            threshold,
            softness,
            radius,
            intensity,
            tint,
        } => {
            out.push(2);
            write_f64(out, *threshold);
            write_f64(out, *softness);
            write_f64(out, *radius);
            write_f64(out, *intensity);
            match tint {
                Some(rgb) => {
                    out.push(1);
                    out.extend_from_slice(rgb);
                }
                None => out.push(0),
            }
        }
        PostOpV2::HazeFlare {
            strength,
            reflection,
            tint_r,
            tint_g,
            tint_b,
            spillage,
            softness,
            reach,
            exposure,
            reflection_exposure,
        } => {
            out.push(3);
            write_f64(out, *strength);
            out.push(u8::from(*reflection));
            for value in [
                *tint_r,
                *tint_g,
                *tint_b,
                *spillage,
                *softness,
                *reach,
                *exposure,
                *reflection_exposure,
            ] {
                write_f64(out, value);
            }
        }
        PostOpV2::HueSaturation {
            hue,
            saturation,
            lightness,
        } => {
            out.push(4);
            write_f64(out, *hue);
            write_f64(out, *saturation);
            write_f64(out, *lightness);
        }
        PostOpV2::Sharpen { amount } => {
            out.push(5);
            write_f64(out, *amount);
        }
        PostOpV2::UnsharpMask {
            amount,
            radius,
            threshold,
        } => {
            out.push(6);
            write_f64(out, *amount);
            write_f64(out, *radius);
            write_f64(out, *threshold);
        }
        PostOpV2::Dof {
            focal_length_mm,
            sensor_width_mm,
            f_stop,
            max_coc_px,
            focus_distance,
        } => {
            out.push(7);
            write_f64(out, *focal_length_mm);
            write_f64(out, *sensor_width_mm);
            write_f64(out, *f_stop);
            write_f64(out, *max_coc_px);
            match focus_distance {
                Some(focus) => {
                    out.push(1);
                    write_f64(out, *focus);
                }
                None => out.push(0),
            }
        }
        PostOpV2::Bloom {
            threshold,
            soft_knee,
            intensity,
            octaves,
        } => {
            out.push(8);
            write_f64(out, *threshold);
            write_f64(out, *soft_knee);
            write_f64(out, *intensity);
            write_u32(out, *octaves);
        }
        PostOpV2::Exposure { ev } => {
            out.push(9);
            write_f64(out, *ev);
        }
        PostOpV2::ToneMap { mode } => {
            out.push(10);
            out.push(mode.to_u8());
        }
        PostOpV2::VelocityMotionBlur {
            shutter_angle_deg,
            phase_deg,
        } => {
            out.push(11);
            write_f64(out, *shutter_angle_deg);
            write_f64(out, *phase_deg);
        }
        PostOpV2::ColorGrade {
            lift,
            gamma,
            gain,
            offset,
        } => {
            out.push(12);
            for value in lift.iter().chain(gamma).chain(gain).chain(offset) {
                write_f64(out, *value);
            }
        }
        PostOpV2::Lut3D {
            lut_id,
            strength,
            interpolation,
        } => {
            out.push(13);
            write_u32(out, *lut_id);
            write_f64(out, *strength);
            out.push(interpolation.to_u8());
        }
        PostOpV2::Curves { lut_id, luma } => {
            out.push(14);
            write_u32(out, *lut_id);
            out.push(u8::from(*luma));
        }
        PostOpV2::FilmGrain { amount } => {
            out.push(15);
            write_f64(out, *amount);
        }
        PostOpV2::ChromaticAberration { strength } => {
            out.push(16);
            write_f64(out, *strength);
        }
        PostOpV2::CustomShader { shader_id, params } => {
            out.push(17);
            write_u32(out, *shader_id);
            for slot in params {
                for value in slot {
                    write_f64(out, *value);
                }
            }
        }
        PostOpV2::HueCurves { lut_id } => {
            out.push(18);
            write_u32(out, *lut_id);
        }
        PostOpV2::HslQualifier {
            hue_center_deg,
            hue_range_deg,
            sat_min,
            sat_max,
            luma_min,
            luma_max,
            softness,
            matte_mode,
        } => {
            out.push(19);
            for value in [
                *hue_center_deg,
                *hue_range_deg,
                *sat_min,
                *sat_max,
                *luma_min,
                *luma_max,
                *softness,
            ] {
                write_f64(out, value);
            }
            out.push(matte_mode.to_u8());
        }
        PostOpV2::LensDistortion {
            k1,
            k2,
            cos4_vignette,
            fov_deg,
        } => {
            out.push(20);
            write_f64(out, *k1);
            write_f64(out, *k2);
            write_f64(out, *cos4_vignette);
            write_f64(out, *fov_deg);
        }
        PostOpV2::TurbulentDisplace {
            seed,
            frequency,
            octaves,
            persistence,
            amplitude_px,
            speed,
        } => {
            out.push(21);
            write_u64(out, *seed);
            write_f64(out, *frequency);
            write_u32(out, *octaves);
            write_f64(out, *persistence);
            write_f64(out, *amplitude_px);
            write_f64(out, *speed);
        }
        PostOpV2::HdrBloom {
            threshold,
            intensity,
            radius,
        } => {
            out.push(22);
            write_f64(out, *threshold);
            write_f64(out, *intensity);
            write_f64(out, *radius);
        }
        PostOpV2::ZoomBlur {
            center,
            strength,
            samples,
        } => {
            out.push(23);
            write_f64(out, center[0]);
            write_f64(out, center[1]);
            write_f64(out, *strength);
            write_u32(out, *samples);
        }
        PostOpV2::Swirl {
            center,
            radius,
            strength,
            angle_deg,
        } => {
            out.push(24);
            write_f64(out, center[0]);
            write_f64(out, center[1]);
            write_f64(out, *radius);
            write_f64(out, *strength);
            write_f64(out, *angle_deg);
        }
        PostOpV2::CircularRipple {
            center,
            frequency,
            amplitude,
            phase,
            radius,
            falloff,
        } => {
            out.push(25);
            write_f64(out, center[0]);
            write_f64(out, center[1]);
            write_f64(out, *frequency);
            write_f64(out, *amplitude);
            write_f64(out, *phase);
            write_f64(out, *radius);
            write_f64(out, *falloff);
        }
        PostOpV2::EdgeGlow {
            color,
            threshold,
            intensity,
            radius,
        } => {
            out.push(26);
            out.extend_from_slice(color);
            write_f64(out, *threshold);
            write_f64(out, *intensity);
            write_f64(out, *radius);
        }
        PostOpV2::ReplaceColor {
            target_color,
            new_color,
            tolerance,
            softness,
        } => {
            out.push(27);
            out.extend_from_slice(target_color);
            out.extend_from_slice(new_color);
            write_f64(out, *tolerance);
            write_f64(out, *softness);
        }
        PostOpV2::Pixelate { block_size } => {
            out.push(28);
            write_u32(out, *block_size);
        }
        PostOpV2::SpectralMap { phase, spread, mix } => {
            out.push(29);
            write_f64(out, *phase);
            write_f64(out, *spread);
            write_f64(out, *mix);
        }
        PostOpV2::RadialRays {
            center,
            intensity,
            decay,
            samples,
            threshold,
        } => {
            out.push(30);
            write_f64(out, center[0]);
            write_f64(out, center[1]);
            write_f64(out, *intensity);
            write_f64(out, *decay);
            write_u32(out, *samples);
            write_f64(out, *threshold);
        }
    }
}

fn decode_post_op(cursor: &mut Cursor<'_>, op_index: usize) -> Result<PostOpV2, IrError> {
    let tag = cursor.read_u8("post_op tag")?;
    let read_f = |cursor: &mut Cursor<'_>, context: &'static str| cursor.read_f64(context);
    let read_bool = |cursor: &mut Cursor<'_>, context: &'static str| -> Result<bool, IrError> {
        match cursor.read_u8(context)? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(IrError::InvalidOpV2 {
                op_index,
                message: format!("{context} byte {other} must be 0 or 1"),
            }),
        }
    };
    match tag {
        0 => Ok(PostOpV2::Invert {
            amount: read_f(cursor, "invert amount")?,
        }),
        1 => Ok(PostOpV2::GaussianBlur {
            radius: read_f(cursor, "gaussian_blur radius")?,
        }),
        2 => {
            let threshold = read_f(cursor, "glow threshold")?;
            let softness = read_f(cursor, "glow softness")?;
            let radius = read_f(cursor, "glow radius")?;
            let intensity = read_f(cursor, "glow intensity")?;
            let has_tint = read_bool(cursor, "glow tint presence")?;
            let tint = if has_tint {
                Some(cursor.read_array::<3>("glow tint")?)
            } else {
                None
            };
            Ok(PostOpV2::Glow {
                threshold,
                softness,
                radius,
                intensity,
                tint,
            })
        }
        3 => {
            let strength = read_f(cursor, "haze_flare strength")?;
            let reflection = read_bool(cursor, "haze_flare reflection")?;
            let tint_r = read_f(cursor, "haze_flare tint_r")?;
            let tint_g = read_f(cursor, "haze_flare tint_g")?;
            let tint_b = read_f(cursor, "haze_flare tint_b")?;
            let spillage = read_f(cursor, "haze_flare spillage")?;
            let softness = read_f(cursor, "haze_flare softness")?;
            let reach = read_f(cursor, "haze_flare reach")?;
            let exposure = read_f(cursor, "haze_flare exposure")?;
            let reflection_exposure = read_f(cursor, "haze_flare reflection_exposure")?;
            Ok(PostOpV2::HazeFlare {
                strength,
                reflection,
                tint_r,
                tint_g,
                tint_b,
                spillage,
                softness,
                reach,
                exposure,
                reflection_exposure,
            })
        }
        4 => Ok(PostOpV2::HueSaturation {
            hue: read_f(cursor, "hue_saturation hue")?,
            saturation: read_f(cursor, "hue_saturation saturation")?,
            lightness: read_f(cursor, "hue_saturation lightness")?,
        }),
        5 => Ok(PostOpV2::Sharpen {
            amount: read_f(cursor, "sharpen amount")?,
        }),
        6 => Ok(PostOpV2::UnsharpMask {
            amount: read_f(cursor, "unsharp_mask amount")?,
            radius: read_f(cursor, "unsharp_mask radius")?,
            threshold: read_f(cursor, "unsharp_mask threshold")?,
        }),
        7 => {
            let focal_length_mm = read_f(cursor, "dof focal_length_mm")?;
            let sensor_width_mm = read_f(cursor, "dof sensor_width_mm")?;
            let f_stop = read_f(cursor, "dof f_stop")?;
            let max_coc_px = read_f(cursor, "dof max_coc_px")?;
            let has_focus = read_bool(cursor, "dof focus presence")?;
            let focus_distance = if has_focus {
                Some(read_f(cursor, "dof focus_distance")?)
            } else {
                None
            };
            Ok(PostOpV2::Dof {
                focal_length_mm,
                sensor_width_mm,
                f_stop,
                max_coc_px,
                focus_distance,
            })
        }
        8 => {
            let threshold = read_f(cursor, "bloom threshold")?;
            let soft_knee = read_f(cursor, "bloom soft_knee")?;
            let intensity = read_f(cursor, "bloom intensity")?;
            let octaves = cursor.read_u32("bloom octaves")?;
            Ok(PostOpV2::Bloom {
                threshold,
                soft_knee,
                intensity,
                octaves,
            })
        }
        9 => Ok(PostOpV2::Exposure {
            ev: read_f(cursor, "exposure ev")?,
        }),
        10 => {
            let value = cursor.read_u8("tone_map mode")?;
            let mode = ToneMapMode::from_u8(value).ok_or_else(|| IrError::InvalidOpV2 {
                op_index,
                message: format!("tone_map has unknown mode byte {value}"),
            })?;
            Ok(PostOpV2::ToneMap { mode })
        }
        11 => Ok(PostOpV2::VelocityMotionBlur {
            shutter_angle_deg: read_f(cursor, "velocity_motion_blur shutter_angle_deg")?,
            phase_deg: read_f(cursor, "velocity_motion_blur phase_deg")?,
        }),
        12 => {
            let mut channels = [[0.0_f64; 3]; 4];
            for (group, name) in ["lift", "gamma", "gain", "offset"].iter().enumerate() {
                for value in &mut channels[group] {
                    *value = read_f(cursor, "color_grade channel")?;
                }
                if channels[group].iter().any(|value| !value.is_finite()) {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("color_grade {name} contains a non-finite value"),
                    });
                }
            }
            Ok(PostOpV2::ColorGrade {
                lift: channels[0],
                gamma: channels[1],
                gain: channels[2],
                offset: channels[3],
            })
        }
        13 => {
            let lut_id = cursor.read_u32("lut3d lut_id")?;
            let strength = read_f(cursor, "lut3d strength")?;
            let interp_byte = cursor.read_u8("lut3d interpolation")?;
            let interpolation =
                LutInterpolation::from_u8(interp_byte).ok_or_else(|| IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "lut3d interpolation byte {interp_byte} is not a valid interpolation"
                    ),
                })?;
            Ok(PostOpV2::Lut3D {
                lut_id,
                strength,
                interpolation,
            })
        }
        14 => Ok(PostOpV2::Curves {
            lut_id: cursor.read_u32("curves lut_id")?,
            luma: match cursor.read_u8("curves luma flag")? {
                0 => false,
                1 => true,
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("curves luma flag byte {other} must be 0 or 1"),
                    });
                }
            },
        }),
        15 => Ok(PostOpV2::FilmGrain {
            amount: read_f(cursor, "film_grain amount")?,
        }),
        16 => Ok(PostOpV2::ChromaticAberration {
            strength: read_f(cursor, "chromatic_aberration strength")?,
        }),
        17 => {
            let shader_id = cursor.read_u32("custom_shader shader_id")?;
            let mut params = [[0.0_f64; 4]; 4];
            for slot in &mut params {
                for value in slot.iter_mut() {
                    *value = read_f(cursor, "custom_shader params")?;
                }
            }
            Ok(PostOpV2::CustomShader { shader_id, params })
        }
        18 => Ok(PostOpV2::HueCurves {
            lut_id: cursor.read_u32("hue_curves lut_id")?,
        }),
        19 => {
            let hue_center_deg = read_f(cursor, "hsl_qualifier hue_center_deg")?;
            let hue_range_deg = read_f(cursor, "hsl_qualifier hue_range_deg")?;
            let sat_min = read_f(cursor, "hsl_qualifier sat_min")?;
            let sat_max = read_f(cursor, "hsl_qualifier sat_max")?;
            let luma_min = read_f(cursor, "hsl_qualifier luma_min")?;
            let luma_max = read_f(cursor, "hsl_qualifier luma_max")?;
            let softness = read_f(cursor, "hsl_qualifier softness")?;
            let matte_byte = cursor.read_u8("hsl_qualifier matte_mode")?;
            let matte_mode =
                QualifierMatteMode::from_u8(matte_byte).ok_or_else(|| IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "hsl_qualifier matte_mode byte {matte_byte} is not a valid matte mode"
                    ),
                })?;
            Ok(PostOpV2::HslQualifier {
                hue_center_deg,
                hue_range_deg,
                sat_min,
                sat_max,
                luma_min,
                luma_max,
                softness,
                matte_mode,
            })
        }
        20 => {
            let k1 = read_f(cursor, "lens_distortion k1")?;
            let k2 = read_f(cursor, "lens_distortion k2")?;
            let cos4_vignette = read_f(cursor, "lens_distortion cos4_vignette")?;
            let fov_deg = read_f(cursor, "lens_distortion fov_deg")?;
            Ok(PostOpV2::LensDistortion {
                k1,
                k2,
                cos4_vignette,
                fov_deg,
            })
        }
        21 => {
            let seed = cursor.read_u64("turbulent_displace seed")?;
            let frequency = read_f(cursor, "turbulent_displace frequency")?;
            let octaves = cursor.read_u32("turbulent_displace octaves")?;
            let persistence = read_f(cursor, "turbulent_displace persistence")?;
            let amplitude_px = read_f(cursor, "turbulent_displace amplitude_px")?;
            let speed = read_f(cursor, "turbulent_displace speed")?;
            Ok(PostOpV2::TurbulentDisplace {
                seed,
                frequency,
                octaves,
                persistence,
                amplitude_px,
                speed,
            })
        }
        22 => {
            let threshold = read_f(cursor, "hdr_bloom threshold")?;
            let intensity = read_f(cursor, "hdr_bloom intensity")?;
            let radius = read_f(cursor, "hdr_bloom radius")?;
            Ok(PostOpV2::HdrBloom {
                threshold,
                intensity,
                radius,
            })
        }
        23 => {
            let cx = read_f(cursor, "zoom_blur center x")?;
            let cy = read_f(cursor, "zoom_blur center y")?;
            let strength = read_f(cursor, "zoom_blur strength")?;
            let samples = cursor.read_u32("zoom_blur samples")?;
            Ok(PostOpV2::ZoomBlur {
                center: [cx, cy],
                strength,
                samples,
            })
        }
        24 => {
            let cx = read_f(cursor, "swirl center x")?;
            let cy = read_f(cursor, "swirl center y")?;
            let radius = read_f(cursor, "swirl radius")?;
            let strength = read_f(cursor, "swirl strength")?;
            let angle_deg = read_f(cursor, "swirl angle_deg")?;
            Ok(PostOpV2::Swirl {
                center: [cx, cy],
                radius,
                strength,
                angle_deg,
            })
        }
        25 => {
            let cx = read_f(cursor, "circular_ripple center x")?;
            let cy = read_f(cursor, "circular_ripple center y")?;
            let frequency = read_f(cursor, "circular_ripple frequency")?;
            let amplitude = read_f(cursor, "circular_ripple amplitude")?;
            let phase = read_f(cursor, "circular_ripple phase")?;
            let radius = read_f(cursor, "circular_ripple radius")?;
            let falloff = read_f(cursor, "circular_ripple falloff")?;
            Ok(PostOpV2::CircularRipple {
                center: [cx, cy],
                frequency,
                amplitude,
                phase,
                radius,
                falloff,
            })
        }
        26 => {
            let color = cursor.read_array::<3>("edge_glow color")?;
            let threshold = read_f(cursor, "edge_glow threshold")?;
            let intensity = read_f(cursor, "edge_glow intensity")?;
            let radius = read_f(cursor, "edge_glow radius")?;
            Ok(PostOpV2::EdgeGlow {
                color,
                threshold,
                intensity,
                radius,
            })
        }
        27 => {
            let target_color = cursor.read_array::<3>("replace_color target_color")?;
            let new_color = cursor.read_array::<3>("replace_color new_color")?;
            let tolerance = read_f(cursor, "replace_color tolerance")?;
            let softness = read_f(cursor, "replace_color softness")?;
            Ok(PostOpV2::ReplaceColor {
                target_color,
                new_color,
                tolerance,
                softness,
            })
        }
        28 => Ok(PostOpV2::Pixelate {
            block_size: cursor.read_u32("pixelate block_size")?,
        }),
        29 => {
            let phase = read_f(cursor, "spectral_map phase")?;
            let spread = read_f(cursor, "spectral_map spread")?;
            let mix = read_f(cursor, "spectral_map mix")?;
            Ok(PostOpV2::SpectralMap { phase, spread, mix })
        }
        30 => {
            let cx = read_f(cursor, "radial_rays center x")?;
            let cy = read_f(cursor, "radial_rays center y")?;
            let intensity = read_f(cursor, "radial_rays intensity")?;
            let decay = read_f(cursor, "radial_rays decay")?;
            let samples = cursor.read_u32("radial_rays samples")?;
            let threshold = read_f(cursor, "radial_rays threshold")?;
            Ok(PostOpV2::RadialRays {
                center: [cx, cy],
                intensity,
                decay,
                samples,
                threshold,
            })
        }
        other => Err(IrError::InvalidOpV2 {
            op_index,
            message: format!("unknown post_op tag {other}"),
        }),
    }
}

/// A texture resource: RGBA pixel bytes plus format, color space, and SHA-256
/// content address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureV2 {
    /// Pool slot index (must equal the position in [`ResourcePoolV2::textures`]).
    pub id: u32,
    /// Texture width in pixels; must be non-zero.
    pub width: u32,
    /// Texture height in pixels; must be non-zero.
    pub height: u32,
    /// Pixel storage format.
    pub format: PixelFormat,
    /// Color space metadata.
    pub color_space: ColorSpace,
    /// Tightly packed pixel bytes.
    pub pixels: Vec<u8>,
    /// SHA-256 content address of `pixels`.
    pub sha256: [u8; 32],
}

impl TextureV2 {
    /// Constructs a validated texture resource, computing its SHA-256 content ID.
    pub fn new(
        id: u32,
        width: u32,
        height: u32,
        format: PixelFormat,
        color_space: ColorSpace,
        pixels: Vec<u8>,
    ) -> Result<Self, IrError> {
        let texture = Self {
            id,
            width,
            height,
            format,
            color_space,
            sha256: sha256_bytes(&[&pixels]),
            pixels,
        };
        texture.validate()?;
        Ok(texture)
    }

    /// Validates dimensions, byte length, and SHA-256 content address.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.width == 0 || self.height == 0 {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "texture {} has zero dimension {}x{}",
                    self.id, self.width, self.height
                ),
            });
        }
        let pixels_count = usize::try_from(self.width)
            .ok()
            .and_then(|w| {
                usize::try_from(self.height)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .ok_or_else(|| IrError::InvalidResourceV2 {
                message: format!("texture {} dimensions overflow usize", self.id),
            })?;
        let expected = pixels_count
            .checked_mul(self.format.bytes_per_pixel())
            .ok_or_else(|| IrError::InvalidResourceV2 {
                message: format!("texture {} byte length overflows usize", self.id),
            })?;
        if self.pixels.len() != expected {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "texture {} pixel buffer length {} does not match {expected}",
                    self.id,
                    self.pixels.len()
                ),
            });
        }
        let digest = sha256_bytes(&[&self.pixels]);
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("texture {} SHA-256 content address mismatch", self.id),
            });
        }
        Ok(())
    }
}

/// A single glyph entry in a v0.2 glyph atlas.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphV2 {
    /// Unicode scalar code point.
    pub code: u32,
    /// Atlas UV rectangle `[u0, v0, u1, v1]`.
    pub uv: [f64; 4],
    /// Horizontal advance in pixels.
    pub advance: f64,
    /// Horizontal/vertical bearing in pixels.
    pub bearing: [f64; 2],
}

/// A glyph atlas resource: RGBA bitmap plus coverage mask and glyph UV rects.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphAtlasV2 {
    /// Pool slot index.
    pub id: u32,
    /// Atlas width in pixels; must be non-zero.
    pub width: u32,
    /// Atlas height in pixels; must be non-zero.
    pub height: u32,
    /// Tightly packed RGBA8 bitmap (`width * height * 4` bytes).
    pub bitmap: Vec<u8>,
    /// Single-channel coverage mask (`width * height` bytes).
    pub coverage: Vec<u8>,
    /// Glyph entries referencing UV rectangles inside the atlas.
    pub glyphs: Vec<GlyphV2>,
    /// SHA-256 content address over the bitmap and coverage bytes.
    pub sha256: [u8; 32],
}

impl GlyphAtlasV2 {
    /// Constructs a validated glyph atlas, computing its SHA-256 content ID.
    pub fn new(
        id: u32,
        width: u32,
        height: u32,
        bitmap: Vec<u8>,
        coverage: Vec<u8>,
        glyphs: Vec<GlyphV2>,
    ) -> Result<Self, IrError> {
        let digest = sha256_bytes(&[&bitmap, &coverage]);
        let atlas = Self {
            id,
            width,
            height,
            bitmap,
            coverage,
            glyphs,
            sha256: digest,
        };
        atlas.validate()?;
        Ok(atlas)
    }

    /// Validates dimensions, buffer lengths, glyph UV rects, and content address.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.width == 0 || self.height == 0 {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "glyph atlas {} has zero dimension {}x{}",
                    self.id, self.width, self.height
                ),
            });
        }
        let pixels = usize::try_from(self.width)
            .ok()
            .and_then(|w| {
                usize::try_from(self.height)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .ok_or_else(|| IrError::InvalidResourceV2 {
                message: format!("glyph atlas {} dimensions overflow usize", self.id),
            })?;
        let expected_bitmap = pixels
            .checked_mul(4)
            .ok_or_else(|| IrError::InvalidResourceV2 {
                message: format!("glyph atlas {} bitmap length overflows usize", self.id),
            })?;
        if self.bitmap.len() != expected_bitmap || self.coverage.len() != pixels {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "glyph atlas {} buffer lengths ({} bitmap, {} coverage) do not match {}x{}",
                    self.id,
                    self.bitmap.len(),
                    self.coverage.len(),
                    self.width,
                    self.height
                ),
            });
        }
        for glyph in &self.glyphs {
            if glyph.uv.iter().any(|value| !value.is_finite())
                || !glyph.advance.is_finite()
                || glyph.bearing.iter().any(|value| !value.is_finite())
            {
                return Err(IrError::InvalidResourceV2 {
                    message: format!("glyph atlas {} contains a non-finite glyph metric", self.id),
                });
            }
            if glyph.uv[0] < 0.0
                || glyph.uv[1] < 0.0
                || glyph.uv[2] > 1.0
                || glyph.uv[3] > 1.0
                || glyph.uv[0] > glyph.uv[2]
                || glyph.uv[1] > glyph.uv[3]
            {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "glyph atlas {} has an out-of-range UV rect for code {}",
                        self.id, glyph.code
                    ),
                });
            }
        }
        let digest = sha256_bytes(&[&self.bitmap, &self.coverage]);
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("glyph atlas {} SHA-256 content address mismatch", self.id),
            });
        }
        Ok(())
    }
}

/// A static or dynamic mesh resource: vertex/index buffers with optional
/// normals, texture coordinates, and tangent frames.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshV2 {
    /// Pool slot index.
    pub id: u32,
    /// Model-space vertex positions.
    pub vertices: Vec<[f64; 3]>,
    /// Triangle index list.
    pub indices: Vec<u32>,
    /// Optional per-vertex normals (empty or same length as `vertices`).
    pub normals: Vec<[f64; 3]>,
    /// Optional per-vertex texture coordinates (empty or same length as `vertices`).
    pub texcoords: Vec<[f64; 2]>,
    /// Optional per-vertex tangent frames `[x, y, z, sign]` (empty or same
    /// length as `vertices`). Missing tangents are computed deterministically
    /// from positions, texcoords, and normals when a normal map is attached.
    pub tangents: Vec<[f64; 4]>,
    /// SHA-256 content address over the vertex/index/normal/texcoord/tangent
    /// streams.
    pub sha256: [u8; 32],
}

impl MeshV2 {
    /// Constructs a validated mesh with no explicit tangents, computing its
    /// SHA-256 content ID.
    pub fn new(
        id: u32,
        vertices: Vec<[f64; 3]>,
        indices: Vec<u32>,
        normals: Vec<[f64; 3]>,
        texcoords: Vec<[f64; 2]>,
    ) -> Result<Self, IrError> {
        Self::with_tangents(id, vertices, indices, normals, texcoords, Vec::new())
    }

    /// Constructs a validated mesh with explicit tangent frames.
    pub fn with_tangents(
        id: u32,
        vertices: Vec<[f64; 3]>,
        indices: Vec<u32>,
        normals: Vec<[f64; 3]>,
        texcoords: Vec<[f64; 2]>,
        tangents: Vec<[f64; 4]>,
    ) -> Result<Self, IrError> {
        let mesh = Self {
            id,
            sha256: mesh_hash(&vertices, &indices, &normals, &texcoords, &tangents),
            vertices,
            indices,
            normals,
            texcoords,
            tangents,
        };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Validates finite coordinates, buffer lengths, index bounds, and content ID.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.vertices.is_empty() {
            return Err(IrError::InvalidResourceV2 {
                message: format!("mesh {} has no vertices", self.id),
            });
        }
        if !self.normals.is_empty() && self.normals.len() != self.vertices.len() {
            return Err(IrError::InvalidResourceV2 {
                message: format!("mesh {} normal count does not match vertex count", self.id),
            });
        }
        if !self.texcoords.is_empty() && self.texcoords.len() != self.vertices.len() {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "mesh {} texcoord count does not match vertex count",
                    self.id
                ),
            });
        }
        if !self.tangents.is_empty() && self.tangents.len() != self.vertices.len() {
            return Err(IrError::InvalidResourceV2 {
                message: format!("mesh {} tangent count does not match vertex count", self.id),
            });
        }
        for vertex in &self.vertices {
            if vertex.iter().any(|value| !value.is_finite()) {
                return Err(IrError::InvalidResourceV2 {
                    message: format!("mesh {} has a non-finite vertex", self.id),
                });
            }
        }
        for normal in &self.normals {
            if normal.iter().any(|value| !value.is_finite()) {
                return Err(IrError::InvalidResourceV2 {
                    message: format!("mesh {} has a non-finite normal", self.id),
                });
            }
        }
        for texcoord in &self.texcoords {
            if texcoord.iter().any(|value| !value.is_finite()) {
                return Err(IrError::InvalidResourceV2 {
                    message: format!("mesh {} has a non-finite texcoord", self.id),
                });
            }
        }
        for tangent in &self.tangents {
            if tangent.iter().any(|value| !value.is_finite())
                || (tangent[3] != 1.0 && tangent[3] != -1.0)
            {
                return Err(IrError::InvalidResourceV2 {
                    message: format!("mesh {} tangent must be finite with sign +1 or -1", self.id),
                });
            }
        }
        let vertex_count =
            u32::try_from(self.vertices.len()).map_err(|_| IrError::InvalidResourceV2 {
                message: format!("mesh {} vertex count does not fit in u32", self.id),
            })?;
        for &index in &self.indices {
            if index >= vertex_count {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "mesh {} index {index} out of range for {vertex_count} vertices",
                        self.id
                    ),
                });
            }
        }
        let digest = mesh_hash(
            &self.vertices,
            &self.indices,
            &self.normals,
            &self.texcoords,
            &self.tangents,
        );
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("mesh {} SHA-256 content address mismatch", self.id),
            });
        }
        Ok(())
    }
}

/// An audio track resource carrying a RIFF/WAVE payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioTrackV2 {
    /// Pool slot index.
    pub id: u32,
    /// Raw RIFF/WAVE bytes.
    pub wav: Vec<u8>,
    /// SHA-256 content address of the WAV bytes.
    pub sha256: [u8; 32],
}

impl AudioTrackV2 {
    /// Constructs a validated audio track, computing its SHA-256 content ID.
    pub fn new(id: u32, wav: Vec<u8>) -> Result<Self, IrError> {
        let track = Self {
            id,
            sha256: sha256_bytes(&[&wav]),
            wav,
        };
        track.validate()?;
        Ok(track)
    }

    /// Validates RIFF/WAVE framing and the SHA-256 content address.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.wav.len() < 12 || &self.wav[0..4] != b"RIFF" || &self.wav[8..12] != b"WAVE" {
            return Err(IrError::InvalidResourceV2 {
                message: format!("audio track {} is not a RIFF/WAVE payload", self.id),
            });
        }
        let digest = sha256_bytes(&[&self.wav]);
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("audio track {} SHA-256 content address mismatch", self.id),
            });
        }
        Ok(())
    }
}

/// A content-addressed 3D color lookup table resource.
#[derive(Debug, Clone, PartialEq)]
pub struct Lut3DV2 {
    /// Pool slot index (must equal the position in [`ResourcePoolV2::luts`]).
    pub id: u32,
    /// Cube edge size `N`; `values.len()` must equal `N * N * N`.
    pub size: u32,
    /// Input domain minimum per RGB channel.
    pub domain_min: [f64; 3],
    /// Input domain maximum per RGB channel.
    pub domain_max: [f64; 3],
    /// Output RGB triples ordered with red varying fastest.
    pub values: Vec<[f64; 3]>,
    /// SHA-256 content address over size, domain bounds, and table values.
    pub sha256: [u8; 32],
}

impl Lut3DV2 {
    /// Constructs a validated 3D LUT resource, computing its SHA-256 content
    /// address.
    pub fn new(
        id: u32,
        size: u32,
        domain_min: [f64; 3],
        domain_max: [f64; 3],
        values: Vec<[f64; 3]>,
    ) -> Result<Self, IrError> {
        let sha256 = lut3d_hash(size, domain_min, domain_max, &values);
        let lut = Self {
            id,
            size,
            domain_min,
            domain_max,
            values,
            sha256,
        };
        lut.validate()?;
        Ok(lut)
    }

    /// Validates cube size, domain bounds, entry count/values, and content ID.
    pub fn validate(&self) -> Result<(), IrError> {
        crate::lut::validate_lut3d(self.size, self.domain_min, self.domain_max, &self.values)
            .map_err(|error| IrError::InvalidResourceV2 {
                message: format!("lut3d {}: {error}", self.id),
            })?;
        let digest = lut3d_hash(self.size, self.domain_min, self.domain_max, &self.values);
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("lut3d {} SHA-256 content address mismatch", self.id),
            });
        }
        Ok(())
    }

    /// Samples this LUT with deterministic trilinear interpolation.
    pub fn sample(&self, rgb: [f64; 3]) -> Result<[f64; 3], crate::lut::LutError> {
        crate::lut::trilinear_sample(
            self.size,
            self.domain_min,
            self.domain_max,
            &self.values,
            rgb,
        )
    }

    /// Samples this LUT with an explicit deterministic interpolation kernel.
    pub fn sample_with(
        &self,
        interpolation: LutInterpolation,
        rgb: [f64; 3],
    ) -> Result<[f64; 3], crate::lut::LutError> {
        match interpolation {
            LutInterpolation::Trilinear => self.sample(rgb),
            LutInterpolation::Tetrahedral => crate::lut::tetrahedral_sample(
                self.size,
                self.domain_min,
                self.domain_max,
                &self.values,
                rgb,
            ),
        }
    }
}

fn lut3d_hash(
    size: u32,
    domain_min: [f64; 3],
    domain_max: [f64; 3],
    values: &[[f64; 3]],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());
    for value in domain_min
        .iter()
        .chain(domain_max.iter())
        .chain(values.iter().flat_map(|entry| entry.iter()))
    {
        hasher.update(value.to_bits().to_le_bytes());
    }
    hasher.finalize().into()
}

/// A content-addressed 1D curve lookup table resource baked from monotonic
/// cubic splines.
///
/// Each entry stores `[rgb_r, rgb_g, rgb_b, luma]` outputs for input
/// `i / (size - 1)` over `[0, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct CurveLutV2 {
    /// Pool slot index (must equal the position in [`ResourcePoolV2::curves`]).
    pub id: u32,
    /// Number of baked samples; must equal `values.len()` and lie in
    /// `2..=4096`.
    pub size: u32,
    /// Baked per-channel outputs ordered by ascending input sample.
    pub values: Vec<[f64; 4]>,
    /// SHA-256 content address over size and table values.
    pub sha256: [u8; 32],
}

impl CurveLutV2 {
    /// Constructs a validated 1D curve LUT resource, computing its SHA-256
    /// content address.
    pub fn new(id: u32, size: u32, values: Vec<[f64; 4]>) -> Result<Self, IrError> {
        let sha256 = curve_lut_hash(size, &values);
        let curve = Self {
            id,
            size,
            values,
            sha256,
        };
        curve.validate()?;
        Ok(curve)
    }

    /// Validates sample count, finite bounded values, and content ID.
    pub fn validate(&self) -> Result<(), IrError> {
        if !(2..=4096).contains(&self.size) {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "curve lut {} size {} must be within 2..=4096",
                    self.id, self.size
                ),
            });
        }
        if self.values.len() != self.size as usize {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "curve lut {} has {} samples, expected {}",
                    self.id,
                    self.values.len(),
                    self.size
                ),
            });
        }
        for (index, entry) in self.values.iter().enumerate() {
            for (channel, value) in entry.iter().enumerate() {
                if !value.is_finite() || !(0.0..=1.0).contains(value) {
                    return Err(IrError::InvalidResourceV2 {
                        message: format!(
                            "curve lut {} sample {index} channel {channel} must be finite within [0, 1], found {value}",
                            self.id
                        ),
                    });
                }
            }
        }
        let digest = curve_lut_hash(self.size, &self.values);
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("curve lut {} SHA-256 content address mismatch", self.id),
            });
        }
        Ok(())
    }

    /// Applies the baked RGB curves to linear RGB channels in ascending
    /// channel order.
    pub fn sample_rgb(&self, rgb: [f64; 3]) -> Result<[f64; 3], crate::lut::LutError> {
        if self.values.len() != self.size as usize || self.size < 2 {
            return Err(crate::lut::LutError {
                message: format!(
                    "curve lut size {} does not match {} samples",
                    self.size,
                    self.values.len()
                ),
            });
        }
        let mut out = [0.0_f64; 3];
        for channel in 0..3 {
            out[channel] = sample_curve_channel(&self.values, channel, rgb[channel]);
        }
        Ok(out)
    }

    /// Samples the baked luma curve at linear luminance `luma`.
    pub fn sample_luma(&self, luma: f64) -> Result<f64, crate::lut::LutError> {
        if self.values.len() != self.size as usize || self.size < 2 {
            return Err(crate::lut::LutError {
                message: format!(
                    "curve lut size {} does not match {} samples",
                    self.size,
                    self.values.len()
                ),
            });
        }
        Ok(sample_curve_channel(&self.values, 3, luma))
    }
}

fn sample_curve_channel(values: &[[f64; 4]], channel: usize, input: f64) -> f64 {
    let n = values.len();
    let x = input.clamp(0.0, 1.0);
    let pos = x * (n - 1) as f64;
    let base = (pos.floor() as usize).min(n - 2);
    let frac = pos - base as f64;
    let a = values[base][channel];
    let b = values[base + 1][channel];
    a + (b - a) * frac
}

fn curve_lut_hash(size: u32, values: &[[f64; 4]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());
    for entry in values {
        for value in entry {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    hasher.finalize().into()
}

/// A content-addressed Hue-vs-Sat / Hue-vs-Hue curve lookup table resource.
///
/// Each sample stores `[hue_vs_sat_multiplier, hue_vs_hue_offset_turns]` for
/// input hue fraction `i / (size - 1)`.
#[derive(Debug, Clone, PartialEq)]
pub struct HueCurveLutV2 {
    /// Pool slot index (must equal the position in [`ResourcePoolV2::hue_curves`]).
    pub id: u32,
    /// Number of baked samples (`2..=4096`).
    pub size: u32,
    /// Baked `[sat_multiplier, hue_offset_turns]` samples.
    pub values: Vec<[f64; 2]>,
    /// SHA-256 content address over size and table values.
    pub sha256: [u8; 32],
}

impl HueCurveLutV2 {
    /// Constructs a validated hue curve LUT resource.
    pub fn new(id: u32, size: u32, values: Vec<[f64; 2]>) -> Result<Self, IrError> {
        let sha256 = hue_curve_lut_hash(size, &values);
        let curve = Self {
            id,
            size,
            values,
            sha256,
        };
        curve.validate()?;
        Ok(curve)
    }

    /// Validates sample count, value bounds, and content ID.
    pub fn validate(&self) -> Result<(), IrError> {
        if !(2..=4096).contains(&self.size) {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "hue curve lut {} size {} must be within 2..=4096",
                    self.id, self.size
                ),
            });
        }
        if self.values.len() != self.size as usize {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "hue curve lut {} has {} samples, expected {}",
                    self.id,
                    self.values.len(),
                    self.size
                ),
            });
        }
        for (index, entry) in self.values.iter().enumerate() {
            if !entry[0].is_finite() || !(0.0..=2.0).contains(&entry[0]) {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "hue curve lut {} sample {index} saturation multiplier {} must be finite within [0, 2]",
                        self.id, entry[0]
                    ),
                });
            }
            if !entry[1].is_finite() || !(-1.0..=1.0).contains(&entry[1]) {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "hue curve lut {} sample {index} hue offset {} must be finite within [-1, 1]",
                        self.id, entry[1]
                    ),
                });
            }
        }
        let digest = hue_curve_lut_hash(self.size, &self.values);
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("hue curve lut {} SHA-256 content address mismatch", self.id),
            });
        }
        Ok(())
    }
}

fn hue_curve_lut_hash(size: u32, values: &[[f64; 2]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());
    for entry in values {
        for value in entry {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    hasher.finalize().into()
}

/// A content-addressed HDR environment resource: linear equirectangular source
/// radiance plus deterministic precomputed diffuse irradiance, GGX prefiltered
/// specular cube maps, and split-sum BRDF lookup table.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentV2 {
    /// Pool slot index (must equal the position in [`ResourcePoolV2::environments`]).
    pub id: u32,
    /// Source equirectangular image width in pixels.
    pub width: u32,
    /// Source equirectangular image height in pixels.
    pub height: u32,
    /// Linear equirectangular source radiance (`width * height`, row-major).
    pub source: Vec<[f32; 3]>,
    /// Diffuse irradiance cube map (`6 * ENV_IRRADIANCE_SIZE^2` RGBA texels).
    pub irradiance: Vec<[f32; 4]>,
    /// GGX prefiltered specular cube map atlas (`ENV_PREFILTER_LEVELS * 6 *
    /// ENV_PREFILTER_SIZE^2` RGBA texels).
    pub prefilter: Vec<[f32; 4]>,
    /// Split-sum BRDF integration LUT (`ENV_BRDF_SIZE^2` RG texels).
    pub brdf_lut: Vec<[f32; 2]>,
    /// SHA-256 content address over dimensions and all float tables.
    pub sha256: [u8; 32],
}

fn environment_hash(
    width: u32,
    height: u32,
    source: &[[f32; 3]],
    irradiance: &[[f32; 4]],
    prefilter: &[[f32; 4]],
    brdf_lut: &[[f32; 2]],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(width.to_le_bytes());
    hasher.update(height.to_le_bytes());
    for pixel in source {
        for value in pixel {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    for pixel in irradiance.iter().chain(prefilter.iter()) {
        for value in pixel {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    for pair in brdf_lut {
        for value in pair {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    hasher.finalize().into()
}

impl EnvironmentV2 {
    /// Builds an environment resource from linear equirectangular source
    /// radiance, precomputing deterministic irradiance/prefilter/BRDF tables.
    pub fn new(id: u32, width: u32, height: u32, source: Vec<[f32; 3]>) -> Result<Self, IrError> {
        if width == 0 || height == 0 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("environment {id} has zero dimension {width}x{height}"),
            });
        }
        let expected = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .ok_or_else(|| IrError::InvalidResourceV2 {
                message: format!("environment {id} dimensions overflow usize"),
            })?;
        if source.len() != expected {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "environment {id} has {} source pixels, expected {expected} for {width}x{height}",
                    source.len()
                ),
            });
        }
        for (index, pixel) in source.iter().enumerate() {
            if pixel.iter().any(|value| !value.is_finite() || *value < 0.0) {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "environment {id} source pixel {index} must be finite and >= 0"
                    ),
                });
            }
        }
        let (irradiance, prefilter, brdf_lut) =
            crate::ibl::precompute_environment_maps(width, height, &source);
        let sha256 = environment_hash(width, height, &source, &irradiance, &prefilter, &brdf_lut);
        let env = Self {
            id,
            width,
            height,
            source,
            irradiance,
            prefilter,
            brdf_lut,
            sha256,
        };
        env.validate()?;
        Ok(env)
    }

    /// Reconstructs an environment resource from decoded parts.
    pub fn from_parts(
        id: u32,
        width: u32,
        height: u32,
        source: Vec<[f32; 3]>,
        irradiance: Vec<[f32; 4]>,
        prefilter: Vec<[f32; 4]>,
        brdf_lut: Vec<[f32; 2]>,
    ) -> Result<Self, IrError> {
        let sha256 = environment_hash(width, height, &source, &irradiance, &prefilter, &brdf_lut);
        let env = Self {
            id,
            width,
            height,
            source,
            irradiance,
            prefilter,
            brdf_lut,
            sha256,
        };
        env.validate()?;
        Ok(env)
    }

    /// Validates dimensions, table sizes, finite non-negative radiance values,
    /// and the SHA-256 content address.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.width == 0 || self.height == 0 {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "environment {} has zero dimension {}x{}",
                    self.id, self.width, self.height
                ),
            });
        }
        let source_len = usize::try_from(self.width)
            .ok()
            .and_then(|w| {
                usize::try_from(self.height)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .ok_or_else(|| IrError::InvalidResourceV2 {
                message: format!("environment {} dimensions overflow usize", self.id),
            })?;
        if self.source.len() != source_len {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "environment {} source length {} does not match {}x{}",
                    self.id,
                    self.source.len(),
                    self.width,
                    self.height
                ),
            });
        }
        let face_texels =
            ENV_CUBE_FACES * (ENV_IRRADIANCE_SIZE as usize) * (ENV_IRRADIANCE_SIZE as usize);
        if self.irradiance.len() != face_texels {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "environment {} irradiance length {} does not match {face_texels}",
                    self.id,
                    self.irradiance.len()
                ),
            });
        }
        let prefilter_len = ENV_PREFILTER_LEVELS as usize
            * ENV_CUBE_FACES
            * (ENV_PREFILTER_SIZE as usize)
            * (ENV_PREFILTER_SIZE as usize);
        if self.prefilter.len() != prefilter_len {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "environment {} prefilter length {} does not match {prefilter_len}",
                    self.id,
                    self.prefilter.len()
                ),
            });
        }
        let brdf_len = (ENV_BRDF_SIZE as usize) * (ENV_BRDF_SIZE as usize);
        if self.brdf_lut.len() != brdf_len {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "environment {} BRDF LUT length {} does not match {brdf_len}",
                    self.id,
                    self.brdf_lut.len()
                ),
            });
        }
        for pixel in &self.source {
            if pixel.iter().any(|value| !value.is_finite() || *value < 0.0) {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "environment {} source has non-finite/negative radiance",
                        self.id
                    ),
                });
            }
        }
        for pixel in self.irradiance.iter().chain(self.prefilter.iter()) {
            if pixel.iter().any(|value| !value.is_finite() || *value < 0.0) {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "environment {} lookup table has non-finite/negative radiance",
                        self.id
                    ),
                });
            }
        }
        for pair in &self.brdf_lut {
            if pair.iter().any(|value| !value.is_finite() || *value < 0.0) {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "environment {} BRDF LUT has non-finite/negative entry",
                        self.id
                    ),
                });
            }
        }
        let digest = environment_hash(
            self.width,
            self.height,
            &self.source,
            &self.irradiance,
            &self.prefilter,
            &self.brdf_lut,
        );
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("environment {} SHA-256 content address mismatch", self.id),
            });
        }
        Ok(())
    }
}

/// Shared content-addressed resource pool for v0.2 frame programs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ResourcePoolV2 {
    /// Texture resources indexed by pool slot.
    pub textures: Vec<TextureV2>,
    /// HDR environment resources indexed by pool slot.
    pub environments: Vec<EnvironmentV2>,
    /// Glyph atlas resources indexed by pool slot.
    pub glyph_atlases: Vec<GlyphAtlasV2>,
    /// Mesh resources indexed by pool slot.
    pub meshes: Vec<MeshV2>,
    /// Audio track resources indexed by pool slot.
    pub audio: Vec<AudioTrackV2>,
    /// 3D LUT resources indexed by pool slot.
    pub luts: Vec<Lut3DV2>,
    /// 1D curve LUT resources indexed by pool slot.
    pub curves: Vec<CurveLutV2>,
    /// User WGSL shader resources indexed by pool slot.
    pub shaders: Vec<ShaderV2>,
    /// Content-addressed vector path resources indexed by pool slot.
    pub paths: Vec<PathV2>,
    /// Content-addressed hue curve LUT resources indexed by pool slot.
    pub hue_curves: Vec<HueCurveLutV2>,
    /// Content-addressed instance buffers indexed by pool slot.
    pub instances: Vec<InstanceBufferV2>,
}

impl ResourcePoolV2 {
    /// Creates an empty resource pool.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the texture at pool slot `id`, if present.
    #[must_use]
    pub fn texture(&self, id: u32) -> Option<&TextureV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.textures.get(slot))
    }

    /// Returns the HDR environment at pool slot `id`, if present.
    #[must_use]
    pub fn environment(&self, id: u32) -> Option<&EnvironmentV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.environments.get(slot))
    }

    /// Returns the glyph atlas at pool slot `id`, if present.
    #[must_use]
    pub fn glyph_atlas(&self, id: u32) -> Option<&GlyphAtlasV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.glyph_atlases.get(slot))
    }

    /// Returns the mesh at pool slot `id`, if present.
    #[must_use]
    pub fn mesh(&self, id: u32) -> Option<&MeshV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.meshes.get(slot))
    }

    /// Returns the audio track at pool slot `id`, if present.
    #[must_use]
    pub fn audio_track(&self, id: u32) -> Option<&AudioTrackV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.audio.get(slot))
    }

    /// Returns the 3D LUT at pool slot `id`, if present.
    #[must_use]
    pub fn lut3d(&self, id: u32) -> Option<&Lut3DV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.luts.get(slot))
    }

    /// Returns the 1D curve LUT at pool slot `id`, if present.
    #[must_use]
    pub fn curve_lut(&self, id: u32) -> Option<&CurveLutV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.curves.get(slot))
    }

    /// Returns the WGSL shader at pool slot `id`, if present.
    #[must_use]
    pub fn shader(&self, id: u32) -> Option<&ShaderV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.shaders.get(slot))
    }

    /// Returns the vector path at pool slot `id`, if present.
    #[must_use]
    pub fn path(&self, id: u32) -> Option<&PathV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.paths.get(slot))
    }

    /// Returns the hue curve LUT at pool slot `id`, if present.
    #[must_use]
    pub fn hue_curve_lut(&self, id: u32) -> Option<&HueCurveLutV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.hue_curves.get(slot))
    }

    /// Returns the instance buffer at pool slot `id`, if present.
    #[must_use]
    pub fn instance_buffer(&self, id: u32) -> Option<&InstanceBufferV2> {
        usize::try_from(id)
            .ok()
            .and_then(|slot| self.instances.get(slot))
    }

    /// Validates every resource and enforces `id == slot index` invariants.
    pub fn validate(&self) -> Result<(), IrError> {
        for (slot, texture) in self.textures.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "texture pool exceeds u32 slot indices".to_string(),
            })?;
            if texture.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "texture slot {slot} has id {}, expected {expected}",
                        texture.id
                    ),
                });
            }
            texture.validate()?;
        }
        for (slot, environment) in self.environments.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "environment pool exceeds u32 slot indices".to_string(),
            })?;
            if environment.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "environment slot {slot} has id {}, expected {expected}",
                        environment.id
                    ),
                });
            }
            environment.validate()?;
        }
        for (slot, atlas) in self.glyph_atlases.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "glyph atlas pool exceeds u32 slot indices".to_string(),
            })?;
            if atlas.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "glyph atlas slot {slot} has id {}, expected {expected}",
                        atlas.id
                    ),
                });
            }
            atlas.validate()?;
        }
        for (slot, mesh) in self.meshes.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "mesh pool exceeds u32 slot indices".to_string(),
            })?;
            if mesh.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!("mesh slot {slot} has id {}, expected {expected}", mesh.id),
                });
            }
            mesh.validate()?;
        }
        for (slot, track) in self.audio.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "audio pool exceeds u32 slot indices".to_string(),
            })?;
            if track.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!("audio slot {slot} has id {}, expected {expected}", track.id),
                });
            }
            track.validate()?;
        }
        for (slot, lut) in self.luts.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "lut3d pool exceeds u32 slot indices".to_string(),
            })?;
            if lut.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!("lut3d slot {slot} has id {}, expected {expected}", lut.id),
                });
            }
            lut.validate()?;
        }
        for (slot, curve) in self.curves.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "curve lut pool exceeds u32 slot indices".to_string(),
            })?;
            if curve.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "curve lut slot {slot} has id {}, expected {expected}",
                        curve.id
                    ),
                });
            }
            curve.validate()?;
        }
        for (slot, shader) in self.shaders.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "shader pool exceeds u32 slot indices".to_string(),
            })?;
            if shader.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "shader slot {slot} has id {}, expected {expected}",
                        shader.id
                    ),
                });
            }
            shader.validate()?;
        }
        for (slot, path) in self.paths.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "path pool exceeds u32 slot indices".to_string(),
            })?;
            if path.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!("path slot {slot} has id {}, expected {expected}", path.id),
                });
            }
            path.validate()
                .map_err(|error| IrError::InvalidResourceV2 {
                    message: format!("path {}: {}", path.id, error.message),
                })?;
        }
        for (slot, curve) in self.hue_curves.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "hue curve lut pool exceeds u32 slot indices".to_string(),
            })?;
            if curve.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "hue curve lut slot {slot} has id {}, expected {expected}",
                        curve.id
                    ),
                });
            }
            curve.validate()?;
        }
        for (slot, buffer) in self.instances.iter().enumerate() {
            let expected = u32::try_from(slot).map_err(|_| IrError::InvalidResourceV2 {
                message: "instance buffer pool exceeds u32 slot indices".to_string(),
            })?;
            if buffer.id != expected {
                return Err(IrError::InvalidResourceV2 {
                    message: format!(
                        "instance buffer slot {slot} has id {}, expected {expected}",
                        buffer.id
                    ),
                });
            }
            buffer.validate()?;
        }
        Ok(())
    }
}

fn sha256_bytes(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    let digest = hasher.finalize();
    digest.into()
}

fn mesh_hash(
    vertices: &[[f64; 3]],
    indices: &[u32],
    normals: &[[f64; 3]],
    texcoords: &[[f64; 2]],
    tangents: &[[f64; 4]],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((vertices.len() as u64).to_le_bytes());
    for vertex in vertices {
        for coordinate in vertex {
            hasher.update(coordinate.to_bits().to_le_bytes());
        }
    }
    hasher.update((indices.len() as u64).to_le_bytes());
    for index in indices {
        hasher.update(index.to_le_bytes());
    }
    hasher.update((normals.len() as u64).to_le_bytes());
    for normal in normals {
        for coordinate in normal {
            hasher.update(coordinate.to_bits().to_le_bytes());
        }
    }
    hasher.update((texcoords.len() as u64).to_le_bytes());
    for texcoord in texcoords {
        for coordinate in texcoord {
            hasher.update(coordinate.to_bits().to_le_bytes());
        }
    }
    hasher.update((tangents.len() as u64).to_le_bytes());
    for tangent in tangents {
        for coordinate in tangent {
            hasher.update(coordinate.to_bits().to_le_bytes());
        }
    }
    let digest = hasher.finalize();
    digest.into()
}

fn instance_hash(instances: &[MeshInstanceV2]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((instances.len() as u64).to_le_bytes());
    for instance in instances {
        for row in instance.transform {
            for value in row {
                hasher.update(value.to_bits().to_le_bytes());
            }
        }
        for value in instance.tint {
            hasher.update(value.to_bits().to_le_bytes());
        }
    }
    let digest = hasher.finalize();
    digest.into()
}

fn validate_instance_transform(index: usize, transform: &[[f64; 4]; 4]) -> Result<(), String> {
    for (row, values) in transform.iter().enumerate() {
        for (col, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(format!(
                    "instance {index} transform[{row}][{col}] must be finite, found {value}"
                ));
            }
        }
    }
    if transform[3] != [0.0, 0.0, 0.0, 1.0] {
        return Err(format!(
            "instance {index} transform bottom row must be [0, 0, 0, 1], found {:?}",
            transform[3]
        ));
    }
    let m = transform;
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !det.is_finite() || det.abs() <= 1.0e-12 {
        return Err(format!(
            "instance {index} transform upper-left 3x3 block is singular (det={det})"
        ));
    }
    Ok(())
}

/// Encodes a validated v0.2 frame program into canonical `.rbc` v0.2 bytes.
///
/// Invalid programs are never encoded.
pub fn encode_rbc_v2(program: &ProgramV2) -> Result<Vec<u8>, IrError> {
    program.validate()?;

    let op_count = u32::try_from(program.ops.len()).map_err(|_| IrError::TooManyOps {
        count: program.ops.len(),
    })?;

    let mut out = Vec::new();
    out.extend_from_slice(&V2_MAGIC);
    write_u16(&mut out, V2_FORMAT_VERSION);
    write_u32(&mut out, program.header.width);
    write_u32(&mut out, program.header.height);
    write_u64(&mut out, program.header.frame_index);
    write_u32(&mut out, program.header.rate.num);
    write_u32(&mut out, program.header.rate.den);
    write_u32(&mut out, op_count);

    for op in &program.ops {
        encode_op_v2_into(&mut out, op)?;
    }

    if out.len() > MAX_V2_PROGRAM_BYTES {
        return Err(IrError::V2ProgramTooLarge {
            bytes: out.len(),
            max: MAX_V2_PROGRAM_BYTES,
        });
    }
    Ok(out)
}

/// Encodes a single validated v0.2 instruction (including its opcode tag) into bytes.
pub fn encode_op_v2(op: &OpV2) -> Result<Vec<u8>, IrError> {
    let mut out = Vec::new();
    encode_op_v2_into(&mut out, op)?;
    Ok(out)
}

fn encode_op_v2_into(out: &mut Vec<u8>, op: &OpV2) -> Result<(), IrError> {
    match op {
        OpV2::Clear { rgb } => {
            out.push(OPCODE_V2_CLEAR);
            out.extend_from_slice(rgb);
        }
        OpV2::FillSpan { offset, count, rgb } => {
            out.push(OPCODE_V2_FILL_SPAN);
            write_u64(out, usize_to_u64(*offset, "fill_span offset")?);
            write_u64(out, usize_to_u64(*count, "fill_span count")?);
            out.extend_from_slice(rgb);
        }
        OpV2::BlitRect { x, y, w, h, rgb } => {
            out.push(OPCODE_V2_BLIT_RECT);
            write_u32(out, *x);
            write_u32(out, *y);
            write_u32(out, *w);
            write_u32(out, *h);
            out.extend_from_slice(rgb);
        }
        OpV2::BlitPixels {
            offset,
            stride,
            w,
            h,
            pixels,
        } => {
            out.push(OPCODE_V2_BLIT_PIXELS);
            write_u64(out, usize_to_u64(*offset, "blit_pixels offset")?);
            write_u64(out, usize_to_u64(*stride, "blit_pixels stride")?);
            write_u32(out, *w);
            write_u32(out, *h);
            write_u64(out, usize_to_u64(pixels.len(), "blit_pixels byte_len")?);
            out.extend_from_slice(pixels);
        }
        OpV2::SetCamera(camera) => {
            out.push(OPCODE_V2_SET_CAMERA);
            for value in camera.pos {
                write_f64(out, value);
            }
            for value in camera.target {
                write_f64(out, value);
            }
            for value in camera.up {
                write_f64(out, value);
            }
            write_f64(out, camera.fov_deg);
            write_f64(out, camera.near);
            write_f64(out, camera.far);
        }
        OpV2::SetVelocity { corners } => {
            out.push(OPCODE_V2_SET_VELOCITY);
            for corner in corners {
                write_f64(out, corner[0]);
                write_f64(out, corner[1]);
            }
        }
        OpV2::DrawQuad3D(quad) => {
            out.push(OPCODE_V2_DRAW_QUAD3D);
            for corner in quad.corners {
                for value in corner {
                    write_f64(out, value);
                }
            }
            write_opt_u32(out, quad.texture);
            out.extend_from_slice(&quad.tint);
            out.push(quad.opacity);
            out.push(quad.blend.to_u8());
            write_opt_u32(out, quad.mask);
            out.push(quad.mask_mode.to_u8());
            out.push(u8::from(quad.depth_test));
        }
        OpV2::SetLighting(lighting) => {
            out.push(OPCODE_V2_SET_LIGHTING);
            match &lighting.directional {
                Some(dir) => {
                    out.push(1);
                    for value in dir.dir {
                        write_f64(out, value);
                    }
                    for value in dir.color {
                        write_f64(out, value);
                    }
                    write_f64(out, dir.intensity);
                    out.push(u8::from(dir.cast_shadow));
                }
                None => out.push(0),
            }
            for value in lighting.ambient.color {
                write_f64(out, value);
            }
            write_f64(out, lighting.ambient.intensity);
            write_u32(out, lighting.shadow_map_size);
            match &lighting.environment {
                Some(environment) => {
                    out.push(1);
                    write_u32(out, environment.map);
                    write_f64(out, environment.intensity);
                }
                None => out.push(0),
            }
            let point_count =
                u32::try_from(lighting.point_lights.len()).map_err(|_| IrError::InvalidOpV2 {
                    op_index: 0,
                    message: "set_lighting point_lights count overflows u32".to_string(),
                })?;
            write_u32(out, point_count);
            for point in &lighting.point_lights {
                for value in point.pos {
                    write_f64(out, value);
                }
                for value in point.color {
                    write_f64(out, value);
                }
                write_f64(out, point.intensity);
                write_f64(out, point.range);
            }
            let spot_count =
                u32::try_from(lighting.spot_lights.len()).map_err(|_| IrError::InvalidOpV2 {
                    op_index: 0,
                    message: "set_lighting spot_lights count overflows u32".to_string(),
                })?;
            write_u32(out, spot_count);
            for spot in &lighting.spot_lights {
                for value in spot.pos {
                    write_f64(out, value);
                }
                for value in spot.target {
                    write_f64(out, value);
                }
                for value in spot.color {
                    write_f64(out, value);
                }
                write_f64(out, spot.intensity);
                write_f64(out, spot.range);
                write_f64(out, spot.inner_angle_deg);
                write_f64(out, spot.outer_angle_deg);
            }
        }
        OpV2::DrawMesh3D(mesh) => {
            out.push(OPCODE_V2_DRAW_MESH3D);
            write_u32(out, mesh.mesh);
            for row in mesh.transform {
                for value in row {
                    write_f64(out, value);
                }
            }
            for value in mesh.material.base_color {
                write_f64(out, value);
            }
            write_f64(out, mesh.material.metallic);
            write_f64(out, mesh.material.roughness);
            for value in mesh.material.emissive {
                write_f64(out, value);
            }
            out.push(mesh.opacity);
            out.push(u8::from(mesh.depth_test));
            write_opt_u32(out, mesh.material.base_color_texture);
            write_opt_u32(out, mesh.material.metallic_roughness_texture);
            write_opt_u32(out, mesh.material.normal_map);
            write_f64(out, mesh.material.normal_scale);
            match mesh.velocity {
                Some(velocity) => {
                    out.push(1);
                    write_f64(out, velocity[0]);
                    write_f64(out, velocity[1]);
                }
                None => out.push(0),
            }
        }
        OpV2::DrawMesh3DInstanced(mesh) => {
            out.push(OPCODE_V2_DRAW_MESH3D_INSTANCED);
            write_u32(out, mesh.mesh);
            write_u32(out, mesh.instances);
            for value in mesh.material.base_color {
                write_f64(out, value);
            }
            write_f64(out, mesh.material.metallic);
            write_f64(out, mesh.material.roughness);
            for value in mesh.material.emissive {
                write_f64(out, value);
            }
            out.push(mesh.opacity);
            out.push(u8::from(mesh.depth_test));
            write_opt_u32(out, mesh.material.base_color_texture);
            write_opt_u32(out, mesh.material.metallic_roughness_texture);
            write_opt_u32(out, mesh.material.normal_map);
            write_f64(out, mesh.material.normal_scale);
            match mesh.velocity {
                Some(velocity) => {
                    out.push(1);
                    write_f64(out, velocity[0]);
                    write_f64(out, velocity[1]);
                }
                None => out.push(0),
            }
        }
        OpV2::DrawCustom3D(draw) => {
            out.push(OPCODE_V2_DRAW_CUSTOM3D);
            write_u32(out, draw.shader);
            write_u32(out, draw.instances);
            write_u64(out, draw.seed);
            for value in draw.bounds_min {
                write_f64(out, value);
            }
            for value in draw.bounds_max {
                write_f64(out, value);
            }
            write_f64(out, draw.size_world);
            write_f64(out, draw.speed);
            for slot in &draw.params {
                for value in slot {
                    write_f64(out, *value);
                }
            }
            out.push(u8::from(draw.depth_test));
        }
        OpV2::CompositeTarget {
            source,
            blend,
            opacity,
            matte,
        } => {
            out.push(OPCODE_V2_COMPOSITE_TARGET);
            write_u32(out, *source);
            out.push(blend.to_u8());
            out.push(*opacity);
            out.push(matte.to_u8());
        }
        OpV2::DrawPath(draw) => {
            out.push(OPCODE_V2_DRAW_PATH);
            write_u32(out, draw.path);
            match draw.fill {
                Some(fill) => {
                    out.push(1);
                    out.extend_from_slice(&fill);
                }
                None => out.push(0),
            }
            match draw.stroke {
                Some(stroke) => {
                    out.push(1);
                    out.extend_from_slice(&stroke);
                }
                None => out.push(0),
            }
            write_f64(out, draw.stroke_width);
            out.push(draw.join.to_u8());
            out.push(draw.cap.to_u8());
            let dash_count = u32::try_from(draw.dash.len()).map_err(|_| IrError::InvalidOpV2 {
                op_index: 0,
                message: "draw_path dash count overflows u32".to_string(),
            })?;
            write_u32(out, dash_count);
            for value in &draw.dash {
                write_f64(out, *value);
            }
            write_f64(out, draw.dash_offset);
            write_f64(out, draw.trim_start);
            write_f64(out, draw.trim_end);
            out.push(draw.opacity);
        }
        OpV2::SetWorkingSpace { space } => {
            out.push(OPCODE_V2_SET_WORKING_SPACE);
            out.push(match space {
                WorkingSpace::LinearRec709 => 0,
                WorkingSpace::AcesCg => 1,
            });
        }
        OpV2::PushTarget => {
            out.push(OPCODE_V2_PUSH_TARGET);
        }
        OpV2::PopTarget => {
            out.push(OPCODE_V2_POP_TARGET);
        }
        OpV2::PostOp(post_op) => {
            out.push(OPCODE_V2_POST_OP);
            encode_post_op(out, post_op);
        }
        OpV2::BeginShutter {
            samples,
            background,
        } => {
            out.push(OPCODE_V2_BEGIN_SHUTTER);
            write_u32(out, *samples);
            out.extend_from_slice(background);
        }
        OpV2::EndShutterSample => {
            out.push(OPCODE_V2_END_SHUTTER_SAMPLE);
        }
    }

    Ok(())
}

/// Decodes canonical `.rbc` v0.2 bytes into a validated [`ProgramV2`].
pub fn decode_rbc_v2(bytes: &[u8]) -> Result<ProgramV2, IrError> {
    if bytes.len() > MAX_V2_PROGRAM_BYTES {
        return Err(IrError::V2ProgramTooLarge {
            bytes: bytes.len(),
            max: MAX_V2_PROGRAM_BYTES,
        });
    }
    let mut cursor = Cursor::new(bytes);

    let magic = cursor.read_array::<4>("magic")?;
    if magic != V2_MAGIC {
        return Err(IrError::BadV2Magic { found: magic });
    }

    let version = cursor.read_u16("format version")?;
    if version != V2_FORMAT_VERSION {
        return Err(IrError::UnsupportedV2Version { found: version });
    }

    let width = cursor.read_u32("width")?;
    let height = cursor.read_u32("height")?;
    let frame_index = cursor.read_u64("frame_index")?;
    let rate_num = cursor.read_u32("rate_num")?;
    let rate_den = cursor.read_u32("rate_den")?;
    let op_count = cursor.read_u32("op_count")?;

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
    if op_count_usize > MAX_V2_OPS {
        return Err(IrError::TooManyOps {
            count: op_count_usize,
        });
    }

    let mut ops = Vec::with_capacity(op_count_usize);
    for op_index in 0..op_count_usize {
        ops.push(decode_one_op(&mut cursor, op_index)?);
    }

    if cursor.remaining() != 0 {
        return Err(IrError::TrailingBytes {
            offset: cursor.position(),
            count: cursor.remaining(),
        });
    }

    let program = ProgramV2 {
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

/// Decodes a single canonical v0.2 instruction (including its opcode tag) from
/// exactly `bytes`.
pub fn decode_op_v2(bytes: &[u8]) -> Result<OpV2, IrError> {
    let mut cursor = Cursor::new(bytes);
    let op = decode_one_op(&mut cursor, 0)?;
    if cursor.remaining() != 0 {
        return Err(IrError::TrailingBytes {
            offset: cursor.position(),
            count: cursor.remaining(),
        });
    }
    Ok(op)
}

fn decode_one_op(cursor: &mut Cursor<'_>, op_index: usize) -> Result<OpV2, IrError> {
    let tag_offset = cursor.position();
    let tag = cursor.read_u8("opcode tag")?;
    let op = match tag {
        OPCODE_V2_CLEAR => {
            let rgb = cursor.read_array::<3>("clear rgb")?;
            OpV2::Clear { rgb }
        }
        OPCODE_V2_FILL_SPAN => {
            let offset = cursor.read_usize("fill_span offset")?;
            let count = cursor.read_usize("fill_span count")?;
            let rgb = cursor.read_array::<3>("fill_span rgb")?;
            OpV2::FillSpan { offset, count, rgb }
        }
        OPCODE_V2_BLIT_RECT => {
            let x = cursor.read_u32("blit_rect x")?;
            let y = cursor.read_u32("blit_rect y")?;
            let w = cursor.read_u32("blit_rect w")?;
            let h = cursor.read_u32("blit_rect h")?;
            let rgb = cursor.read_array::<3>("blit_rect rgb")?;
            OpV2::BlitRect { x, y, w, h, rgb }
        }
        OPCODE_V2_BLIT_PIXELS => {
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
            OpV2::BlitPixels {
                offset,
                stride,
                w,
                h,
                pixels,
            }
        }
        OPCODE_V2_SET_CAMERA => {
            let pos = [
                cursor.read_f64("set_camera pos.x")?,
                cursor.read_f64("set_camera pos.y")?,
                cursor.read_f64("set_camera pos.z")?,
            ];
            let target = [
                cursor.read_f64("set_camera target.x")?,
                cursor.read_f64("set_camera target.y")?,
                cursor.read_f64("set_camera target.z")?,
            ];
            let up = [
                cursor.read_f64("set_camera up.x")?,
                cursor.read_f64("set_camera up.y")?,
                cursor.read_f64("set_camera up.z")?,
            ];
            let fov_deg = cursor.read_f64("set_camera fov_deg")?;
            let near = cursor.read_f64("set_camera near")?;
            let far = cursor.read_f64("set_camera far")?;
            OpV2::SetCamera(CameraV2 {
                pos,
                target,
                up,
                fov_deg,
                near,
                far,
            })
        }
        OPCODE_V2_SET_VELOCITY => {
            let mut corners = [[0.0_f64; 2]; 4];
            for corner in &mut corners {
                corner[0] = cursor.read_f64("set_velocity corner.x")?;
                corner[1] = cursor.read_f64("set_velocity corner.y")?;
            }
            OpV2::SetVelocity { corners }
        }
        OPCODE_V2_DRAW_QUAD3D => {
            let mut corners = [[0.0_f64; 3]; 4];
            for corner in &mut corners {
                for coordinate in corner.iter_mut() {
                    *coordinate = cursor.read_f64("draw_quad3d corner")?;
                }
            }
            let texture = read_opt_u32(cursor, op_index, "draw_quad3d texture")?;
            let tint = cursor.read_array::<4>("draw_quad3d tint")?;
            let opacity = cursor.read_u8("draw_quad3d opacity")?;
            let blend_byte = cursor.read_u8("draw_quad3d blend")?;
            let blend = BlendMode::from_u8(blend_byte).ok_or_else(|| IrError::InvalidOpV2 {
                op_index,
                message: format!("draw_quad3d has unknown blend mode byte {blend_byte}"),
            })?;
            let mask = read_opt_u32(cursor, op_index, "draw_quad3d mask")?;
            let mask_byte = cursor.read_u8("draw_quad3d mask_mode")?;
            let mask_mode = MaskMode::from_u8(mask_byte).ok_or_else(|| IrError::InvalidOpV2 {
                op_index,
                message: format!("draw_quad3d has unknown mask mode byte {mask_byte}"),
            })?;
            let depth_byte = cursor.read_u8("draw_quad3d depth_test")?;
            let depth_test = match depth_byte {
                0 => false,
                1 => true,
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("draw_quad3d depth_test byte {other} must be 0 or 1"),
                    });
                }
            };
            OpV2::DrawQuad3D(DrawQuad3DV2 {
                corners,
                texture,
                tint,
                opacity,
                blend,
                mask,
                mask_mode,
                depth_test,
            })
        }
        OPCODE_V2_COMPOSITE_TARGET => {
            let source = cursor.read_u32("composite_target source")?;
            let blend_byte = cursor.read_u8("composite_target blend")?;
            let blend = BlendMode::from_u8(blend_byte).ok_or_else(|| IrError::InvalidOpV2 {
                op_index,
                message: format!("composite_target has unknown blend mode byte {blend_byte}"),
            })?;
            let opacity = cursor.read_u8("composite_target opacity")?;
            let matte_byte = cursor.read_u8("composite_target matte")?;
            let matte = MatteMode::from_u8(matte_byte).ok_or_else(|| IrError::InvalidOpV2 {
                op_index,
                message: format!("composite_target has unknown matte mode byte {matte_byte}"),
            })?;
            OpV2::CompositeTarget {
                source,
                blend,
                opacity,
                matte,
            }
        }
        OPCODE_V2_SET_LIGHTING => {
            let has_directional = cursor.read_u8("set_lighting directional presence")?;
            let directional = match has_directional {
                0 => None,
                1 => {
                    let dir = [
                        cursor.read_f64("set_lighting dir.x")?,
                        cursor.read_f64("set_lighting dir.y")?,
                        cursor.read_f64("set_lighting dir.z")?,
                    ];
                    let color = [
                        cursor.read_f64("set_lighting color.r")?,
                        cursor.read_f64("set_lighting color.g")?,
                        cursor.read_f64("set_lighting color.b")?,
                    ];
                    let intensity = cursor.read_f64("set_lighting intensity")?;
                    let cast_byte = cursor.read_u8("set_lighting cast_shadow")?;
                    let cast_shadow = match cast_byte {
                        0 => false,
                        1 => true,
                        other => {
                            return Err(IrError::InvalidOpV2 {
                                op_index,
                                message: format!(
                                    "set_lighting cast_shadow byte {other} must be 0 or 1"
                                ),
                            });
                        }
                    };
                    Some(DirectionalLightV2 {
                        dir,
                        color,
                        intensity,
                        cast_shadow,
                    })
                }
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "set_lighting directional presence byte {other} must be 0 or 1"
                        ),
                    });
                }
            };
            let ambient_color = [
                cursor.read_f64("set_lighting ambient.r")?,
                cursor.read_f64("set_lighting ambient.g")?,
                cursor.read_f64("set_lighting ambient.b")?,
            ];
            let ambient_intensity = cursor.read_f64("set_lighting ambient.intensity")?;
            let shadow_map_size = cursor.read_u32("set_lighting shadow_map_size")?;
            let env_present = cursor.read_u8("set_lighting environment presence")?;
            let environment = match env_present {
                0 => None,
                1 => Some(EnvironmentRefV2 {
                    map: cursor.read_u32("set_lighting environment map")?,
                    intensity: cursor.read_f64("set_lighting environment intensity")?,
                }),
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "set_lighting environment presence byte {other} must be 0 or 1"
                        ),
                    });
                }
            };
            let point_count = cursor.read_u32("set_lighting point_count")?;
            if point_count as usize > MAX_POINT_LIGHTS_V2 {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "set_lighting point_count {point_count} exceeds maximum {MAX_POINT_LIGHTS_V2}"
                    ),
                });
            }
            let mut point_lights = Vec::with_capacity(point_count as usize);
            for _ in 0..point_count {
                let pos = [
                    cursor.read_f64("set_lighting point pos.x")?,
                    cursor.read_f64("set_lighting point pos.y")?,
                    cursor.read_f64("set_lighting point pos.z")?,
                ];
                let color = [
                    cursor.read_f64("set_lighting point color.r")?,
                    cursor.read_f64("set_lighting point color.g")?,
                    cursor.read_f64("set_lighting point color.b")?,
                ];
                let intensity = cursor.read_f64("set_lighting point intensity")?;
                let range = cursor.read_f64("set_lighting point range")?;
                point_lights.push(PointLightV2 {
                    pos,
                    color,
                    intensity,
                    range,
                });
            }
            let spot_count = cursor.read_u32("set_lighting spot_count")?;
            if spot_count as usize > MAX_SPOT_LIGHTS_V2 {
                return Err(IrError::InvalidOpV2 {
                    op_index,
                    message: format!(
                        "set_lighting spot_count {spot_count} exceeds maximum {MAX_SPOT_LIGHTS_V2}"
                    ),
                });
            }
            let mut spot_lights = Vec::with_capacity(spot_count as usize);
            for _ in 0..spot_count {
                let pos = [
                    cursor.read_f64("set_lighting spot pos.x")?,
                    cursor.read_f64("set_lighting spot pos.y")?,
                    cursor.read_f64("set_lighting spot pos.z")?,
                ];
                let target = [
                    cursor.read_f64("set_lighting spot target.x")?,
                    cursor.read_f64("set_lighting spot target.y")?,
                    cursor.read_f64("set_lighting spot target.z")?,
                ];
                let color = [
                    cursor.read_f64("set_lighting spot color.r")?,
                    cursor.read_f64("set_lighting spot color.g")?,
                    cursor.read_f64("set_lighting spot color.b")?,
                ];
                let intensity = cursor.read_f64("set_lighting spot intensity")?;
                let range = cursor.read_f64("set_lighting spot range")?;
                let inner_angle_deg = cursor.read_f64("set_lighting spot inner_angle_deg")?;
                let outer_angle_deg = cursor.read_f64("set_lighting spot outer_angle_deg")?;
                spot_lights.push(SpotLightV2 {
                    pos,
                    target,
                    color,
                    intensity,
                    range,
                    inner_angle_deg,
                    outer_angle_deg,
                });
            }
            OpV2::SetLighting(LightingV2 {
                directional,
                ambient: AmbientLightV2 {
                    color: ambient_color,
                    intensity: ambient_intensity,
                },
                environment,
                shadow_map_size,
                point_lights,
                spot_lights,
            })
        }
        OPCODE_V2_DRAW_MESH3D => {
            let mesh = cursor.read_u32("draw_mesh3d mesh")?;
            let mut transform = [[0.0_f64; 4]; 4];
            for row in &mut transform {
                for value in row.iter_mut() {
                    *value = cursor.read_f64("draw_mesh3d transform")?;
                }
            }
            let base_color = [
                cursor.read_f64("draw_mesh3d base_color.r")?,
                cursor.read_f64("draw_mesh3d base_color.g")?,
                cursor.read_f64("draw_mesh3d base_color.b")?,
            ];
            let metallic = cursor.read_f64("draw_mesh3d metallic")?;
            let roughness = cursor.read_f64("draw_mesh3d roughness")?;
            let emissive = [
                cursor.read_f64("draw_mesh3d emissive.r")?,
                cursor.read_f64("draw_mesh3d emissive.g")?,
                cursor.read_f64("draw_mesh3d emissive.b")?,
            ];
            let opacity = cursor.read_u8("draw_mesh3d opacity")?;
            let depth_byte = cursor.read_u8("draw_mesh3d depth_test")?;
            let depth_test = match depth_byte {
                0 => false,
                1 => true,
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("draw_mesh3d depth_test byte {other} must be 0 or 1"),
                    });
                }
            };
            let base_color_texture =
                read_opt_u32(cursor, op_index, "draw_mesh3d base_color_texture")?;
            let metallic_roughness_texture =
                read_opt_u32(cursor, op_index, "draw_mesh3d metallic_roughness_texture")?;
            let normal_map = read_opt_u32(cursor, op_index, "draw_mesh3d normal_map")?;
            let normal_scale = cursor.read_f64("draw_mesh3d normal_scale")?;
            let velocity_byte = cursor.read_u8("draw_mesh3d velocity presence")?;
            let velocity = match velocity_byte {
                0 => None,
                1 => Some([
                    cursor.read_f64("draw_mesh3d velocity.x")?,
                    cursor.read_f64("draw_mesh3d velocity.y")?,
                ]),
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "draw_mesh3d velocity presence byte {other} must be 0 or 1"
                        ),
                    });
                }
            };
            OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh,
                transform,
                material: PbrMaterialV2 {
                    base_color,
                    metallic,
                    roughness,
                    emissive,
                    base_color_texture,
                    metallic_roughness_texture,
                    normal_map,
                    normal_scale,
                },
                opacity,
                depth_test,
                velocity,
            })
        }
        OPCODE_V2_DRAW_MESH3D_INSTANCED => {
            let mesh = cursor.read_u32("draw_mesh3d_instanced mesh")?;
            let instances = cursor.read_u32("draw_mesh3d_instanced instances")?;
            let base_color = [
                cursor.read_f64("draw_mesh3d_instanced base_color.r")?,
                cursor.read_f64("draw_mesh3d_instanced base_color.g")?,
                cursor.read_f64("draw_mesh3d_instanced base_color.b")?,
            ];
            let metallic = cursor.read_f64("draw_mesh3d_instanced metallic")?;
            let roughness = cursor.read_f64("draw_mesh3d_instanced roughness")?;
            let emissive = [
                cursor.read_f64("draw_mesh3d_instanced emissive.r")?,
                cursor.read_f64("draw_mesh3d_instanced emissive.g")?,
                cursor.read_f64("draw_mesh3d_instanced emissive.b")?,
            ];
            let opacity = cursor.read_u8("draw_mesh3d_instanced opacity")?;
            let depth_byte = cursor.read_u8("draw_mesh3d_instanced depth_test")?;
            let depth_test = match depth_byte {
                0 => false,
                1 => true,
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "draw_mesh3d_instanced depth_test byte {other} must be 0 or 1"
                        ),
                    });
                }
            };
            let base_color_texture =
                read_opt_u32(cursor, op_index, "draw_mesh3d_instanced base_color_texture")?;
            let metallic_roughness_texture = read_opt_u32(
                cursor,
                op_index,
                "draw_mesh3d_instanced metallic_roughness_texture",
            )?;
            let normal_map = read_opt_u32(cursor, op_index, "draw_mesh3d_instanced normal_map")?;
            let normal_scale = cursor.read_f64("draw_mesh3d_instanced normal_scale")?;
            let velocity_byte = cursor.read_u8("draw_mesh3d_instanced velocity presence")?;
            let velocity = match velocity_byte {
                0 => None,
                1 => Some([
                    cursor.read_f64("draw_mesh3d_instanced velocity.x")?,
                    cursor.read_f64("draw_mesh3d_instanced velocity.y")?,
                ]),
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!(
                            "draw_mesh3d_instanced velocity presence byte {other} must be 0 or 1"
                        ),
                    });
                }
            };
            OpV2::DrawMesh3DInstanced(DrawMesh3DInstancedV2 {
                mesh,
                instances,
                material: PbrMaterialV2 {
                    base_color,
                    metallic,
                    roughness,
                    emissive,
                    base_color_texture,
                    metallic_roughness_texture,
                    normal_map,
                    normal_scale,
                },
                opacity,
                depth_test,
                velocity,
            })
        }
        OPCODE_V2_DRAW_CUSTOM3D => {
            let shader = cursor.read_u32("draw_custom3d shader")?;
            let instances = cursor.read_u32("draw_custom3d instances")?;
            let seed = cursor.read_u64("draw_custom3d seed")?;
            let bounds_min = [
                cursor.read_f64("draw_custom3d bounds_min.x")?,
                cursor.read_f64("draw_custom3d bounds_min.y")?,
                cursor.read_f64("draw_custom3d bounds_min.z")?,
            ];
            let bounds_max = [
                cursor.read_f64("draw_custom3d bounds_max.x")?,
                cursor.read_f64("draw_custom3d bounds_max.y")?,
                cursor.read_f64("draw_custom3d bounds_max.z")?,
            ];
            let size_world = cursor.read_f64("draw_custom3d size_world")?;
            let speed = cursor.read_f64("draw_custom3d speed")?;
            let mut params = [[0.0_f64; 4]; 4];
            for slot in &mut params {
                for value in slot.iter_mut() {
                    *value = cursor.read_f64("draw_custom3d params")?;
                }
            }
            let depth_byte = cursor.read_u8("draw_custom3d depth_test")?;
            let depth_test = match depth_byte {
                0 => false,
                1 => true,
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("draw_custom3d depth_test byte {other} must be 0 or 1"),
                    });
                }
            };
            OpV2::DrawCustom3D(DrawCustom3DV2 {
                shader,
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
        OPCODE_V2_DRAW_PATH => {
            let path = cursor.read_u32("draw_path path")?;
            let has_fill = cursor.read_u8("draw_path has_fill")?;
            let fill = match has_fill {
                0 => None,
                1 => Some(cursor.read_array::<4>("draw_path fill")?),
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("draw_path has_fill byte {other} must be 0 or 1"),
                    });
                }
            };
            let has_stroke = cursor.read_u8("draw_path has_stroke")?;
            let stroke = match has_stroke {
                0 => None,
                1 => Some(cursor.read_array::<4>("draw_path stroke")?),
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("draw_path has_stroke byte {other} must be 0 or 1"),
                    });
                }
            };
            let stroke_width = cursor.read_f64("draw_path stroke_width")?;
            let join_byte = cursor.read_u8("draw_path join")?;
            let join = LineJoin::from_u8(join_byte).ok_or_else(|| IrError::InvalidOpV2 {
                op_index,
                message: format!("draw_path join byte {join_byte} is not a valid line join"),
            })?;
            let cap_byte = cursor.read_u8("draw_path cap")?;
            let cap = LineCap::from_u8(cap_byte).ok_or_else(|| IrError::InvalidOpV2 {
                op_index,
                message: format!("draw_path cap byte {cap_byte} is not a valid line cap"),
            })?;
            let dash_count_u32 = cursor.read_u32("draw_path dash_count")?;
            let dash_count =
                usize::try_from(dash_count_u32).map_err(|_| IrError::IntegerOutOfRange {
                    value: u64::from(dash_count_u32),
                    context: "draw_path dash_count",
                })?;
            let mut dash = Vec::with_capacity(dash_count);
            for _ in 0..dash_count {
                dash.push(cursor.read_f64("draw_path dash")?);
            }
            let dash_offset = cursor.read_f64("draw_path dash_offset")?;
            let trim_start = cursor.read_f64("draw_path trim_start")?;
            let trim_end = cursor.read_f64("draw_path trim_end")?;
            let opacity = cursor.read_u8("draw_path opacity")?;
            OpV2::DrawPath(DrawPathV2 {
                path,
                fill,
                stroke,
                stroke_width,
                join,
                cap,
                dash,
                dash_offset,
                trim_start,
                trim_end,
                opacity,
            })
        }
        OPCODE_V2_SET_WORKING_SPACE => {
            let space_byte = cursor.read_u8("working_space space")?;
            let space = match space_byte {
                0 => WorkingSpace::LinearRec709,
                1 => WorkingSpace::AcesCg,
                other => {
                    return Err(IrError::InvalidOpV2 {
                        op_index,
                        message: format!("working space byte {other} is not a valid working space"),
                    });
                }
            };
            OpV2::SetWorkingSpace { space }
        }
        OPCODE_V2_PUSH_TARGET => OpV2::PushTarget,
        OPCODE_V2_POP_TARGET => OpV2::PopTarget,
        OPCODE_V2_POST_OP => OpV2::PostOp(decode_post_op(cursor, op_index)?),
        OPCODE_V2_BEGIN_SHUTTER => {
            let samples = cursor.read_u32("begin_shutter samples")?;
            let background = cursor.read_array::<3>("begin_shutter background")?;
            OpV2::BeginShutter {
                samples,
                background,
            }
        }
        OPCODE_V2_END_SHUTTER_SAMPLE => OpV2::EndShutterSample,
        other => {
            return Err(IrError::UnknownOpcode {
                tag: other,
                offset: tag_offset,
            });
        }
    };
    Ok(op)
}

fn read_opt_u32(
    cursor: &mut Cursor<'_>,
    op_index: usize,
    context: &'static str,
) -> Result<Option<u32>, IrError> {
    let presence = cursor.read_u8(context)?;
    match presence {
        0 => Ok(None),
        1 => Ok(Some(cursor.read_u32(context)?)),
        other => Err(IrError::InvalidOpV2 {
            op_index,
            message: format!("{context} presence byte {other} must be 0 or 1"),
        }),
    }
}

/// Renders a validated v0.2 program as canonical `.rir` v0.2 text.
///
/// The output is deterministic, ends with exactly one trailing newline, and
/// round-trips byte-for-byte through [`asm_v2`].
#[must_use]
pub fn disasm_v2(program: &ProgramV2) -> String {
    let mut out = String::new();
    out.push_str("rastr-ir 2\n");
    out.push_str(&format!("frame {}\n", program.header.frame_index));
    out.push_str(&format!(
        "rate {}/{}\n",
        program.header.rate.num, program.header.rate.den
    ));
    out.push_str(&format!(
        "size {}x{}\n",
        program.header.width, program.header.height
    ));
    for op in &program.ops {
        match op {
            OpV2::Clear { rgb } => {
                out.push_str(&format!("clear {}\n", format_rgb(*rgb)));
            }
            OpV2::FillSpan { offset, count, rgb } => {
                out.push_str(&format!(
                    "fill_span {} {} {}\n",
                    offset,
                    count,
                    format_rgb(*rgb)
                ));
            }
            OpV2::BlitRect { x, y, w, h, rgb } => {
                out.push_str(&format!(
                    "blit_rect {} {} {} {} {}\n",
                    x,
                    y,
                    w,
                    h,
                    format_rgb(*rgb)
                ));
            }
            OpV2::BlitPixels {
                offset,
                stride,
                w,
                h,
                pixels,
            } => {
                out.push_str(&format!(
                    "blit_pixels {} {} {} {} {}\n",
                    offset,
                    stride,
                    w,
                    h,
                    format_hex_bytes(pixels)
                ));
            }
            OpV2::SetCamera(camera) => {
                out.push_str(&format!(
                    "set_camera {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}\n",
                    camera.pos[0],
                    camera.pos[1],
                    camera.pos[2],
                    camera.target[0],
                    camera.target[1],
                    camera.target[2],
                    camera.up[0],
                    camera.up[1],
                    camera.up[2],
                    camera.fov_deg,
                    camera.near,
                    camera.far
                ));
            }
            OpV2::SetVelocity { corners } => {
                out.push_str(&format!(
                    "set_velocity {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}\n",
                    corners[0][0],
                    corners[0][1],
                    corners[1][0],
                    corners[1][1],
                    corners[2][0],
                    corners[2][1],
                    corners[3][0],
                    corners[3][1]
                ));
            }
            OpV2::DrawQuad3D(quad) => {
                let texture = match quad.texture {
                    Some(id) => id.to_string(),
                    None => "none".to_string(),
                };
                let mask = match quad.mask {
                    Some(id) => id.to_string(),
                    None => "none".to_string(),
                };
                out.push_str(&format!(
                    "draw_quad3d {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {texture} {} {} {} {mask} {} {}\n",
                    quad.corners[0][0],
                    quad.corners[0][1],
                    quad.corners[0][2],
                    quad.corners[1][0],
                    quad.corners[1][1],
                    quad.corners[1][2],
                    quad.corners[2][0],
                    quad.corners[2][1],
                    quad.corners[2][2],
                    quad.corners[3][0],
                    quad.corners[3][1],
                    quad.corners[3][2],
                    format_rgba(quad.tint),
                    quad.opacity,
                    quad.blend.token(),
                    quad.mask_mode.token(),
                    if quad.depth_test { "depth_on" } else { "depth_off" },
                ));
            }
            OpV2::SetLighting(lighting) => {
                match &lighting.directional {
                    Some(dir) => {
                        out.push_str(&format!(
                            "set_lighting 1 {:?} {:?} {:?} {:?} {:?} {:?} {:?} {} ",
                            dir.dir[0],
                            dir.dir[1],
                            dir.dir[2],
                            dir.color[0],
                            dir.color[1],
                            dir.color[2],
                            dir.intensity,
                            if dir.cast_shadow { 1 } else { 0 }
                        ));
                    }
                    None => out.push_str("set_lighting 0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0 "),
                }
                let (env_token, env_intensity) = match &lighting.environment {
                    Some(environment) => (environment.map.to_string(), environment.intensity),
                    None => ("none".to_string(), 0.0),
                };
                out.push_str(&format!(
                    "{:?} {:?} {:?} {:?} {} {env_token} {:?} {}",
                    lighting.ambient.color[0],
                    lighting.ambient.color[1],
                    lighting.ambient.color[2],
                    lighting.ambient.intensity,
                    lighting.shadow_map_size,
                    env_intensity,
                    lighting.point_lights.len()
                ));
                for point in &lighting.point_lights {
                    out.push_str(&format!(
                        " {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
                        point.pos[0],
                        point.pos[1],
                        point.pos[2],
                        point.color[0],
                        point.color[1],
                        point.color[2],
                        point.intensity,
                        point.range
                    ));
                }
                out.push_str(&format!(" {}", lighting.spot_lights.len()));
                for spot in &lighting.spot_lights {
                    out.push_str(&format!(
                        " {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
                        spot.pos[0],
                        spot.pos[1],
                        spot.pos[2],
                        spot.target[0],
                        spot.target[1],
                        spot.target[2],
                        spot.color[0],
                        spot.color[1],
                        spot.color[2],
                        spot.intensity,
                        spot.range,
                        spot.inner_angle_deg,
                        spot.outer_angle_deg
                    ));
                }
                out.push('\n');
            }
            OpV2::DrawMesh3D(mesh) => {
                out.push_str(&format!("draw_mesh3d {}", mesh.mesh));
                for row in mesh.transform {
                    for value in row {
                        out.push_str(&format!(" {value:?}"));
                    }
                }
                let format_opt = |value: Option<u32>| match value {
                    Some(id) => id.to_string(),
                    None => "none".to_string(),
                };
                out.push_str(&format!(
                    " {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {} {} {} {} {} {:?}",
                    mesh.material.base_color[0],
                    mesh.material.base_color[1],
                    mesh.material.base_color[2],
                    mesh.material.metallic,
                    mesh.material.roughness,
                    mesh.material.emissive[0],
                    mesh.material.emissive[1],
                    mesh.material.emissive[2],
                    mesh.opacity,
                    if mesh.depth_test {
                        "depth_on"
                    } else {
                        "depth_off"
                    },
                    format_opt(mesh.material.base_color_texture),
                    format_opt(mesh.material.metallic_roughness_texture),
                    format_opt(mesh.material.normal_map),
                    mesh.material.normal_scale
                ));
                match mesh.velocity {
                    Some(velocity) => {
                        out.push_str(&format!(" velocity {:?} {:?}", velocity[0], velocity[1]));
                    }
                    None => out.push_str(" velocity none"),
                }
                out.push('\n');
            }
            OpV2::DrawMesh3DInstanced(mesh) => {
                out.push_str(&format!(
                    "draw_mesh3d_instanced {} {} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {} {} {} {} {} {:?}",
                    mesh.mesh,
                    mesh.instances,
                    mesh.material.base_color[0],
                    mesh.material.base_color[1],
                    mesh.material.base_color[2],
                    mesh.material.metallic,
                    mesh.material.roughness,
                    mesh.material.emissive[0],
                    mesh.material.emissive[1],
                    mesh.material.emissive[2],
                    mesh.opacity,
                    if mesh.depth_test {
                        "depth_on"
                    } else {
                        "depth_off"
                    },
                    match mesh.material.base_color_texture {
                        Some(id) => id.to_string(),
                        None => "none".to_string(),
                    },
                    match mesh.material.metallic_roughness_texture {
                        Some(id) => id.to_string(),
                        None => "none".to_string(),
                    },
                    match mesh.material.normal_map {
                        Some(id) => id.to_string(),
                        None => "none".to_string(),
                    },
                    mesh.material.normal_scale
                ));
                match mesh.velocity {
                    Some(velocity) => {
                        out.push_str(&format!(" velocity {:?} {:?}", velocity[0], velocity[1]));
                    }
                    None => out.push_str(" velocity none"),
                }
                out.push('\n');
            }
            OpV2::DrawCustom3D(draw) => {
                out.push_str(&format!(
                    "draw_custom3d {} {} {}",
                    draw.shader, draw.instances, draw.seed
                ));
                for value in draw.bounds_min {
                    out.push_str(&format!(" {value:?}"));
                }
                for value in draw.bounds_max {
                    out.push_str(&format!(" {value:?}"));
                }
                out.push_str(&format!(" {:?} {:?}", draw.size_world, draw.speed));
                for slot in &draw.params {
                    for value in slot {
                        out.push_str(&format!(" {value:?}"));
                    }
                }
                out.push_str(if draw.depth_test {
                    " depth_on\n"
                } else {
                    " depth_off\n"
                });
            }
            OpV2::DrawPath(draw) => {
                let opt_rgba = |value: Option<[u8; 4]>| match value {
                    Some(rgba) => format_rgba(rgba),
                    None => "none".to_string(),
                };
                let dash = if draw.dash.is_empty() {
                    "none".to_string()
                } else {
                    draw.dash
                        .iter()
                        .map(|value| format!("{value:?}"))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                out.push_str(&format!(
                    "draw_path {} {} {} {:?} {} {} {dash} {:?} {:?} {:?} {}\n",
                    draw.path,
                    opt_rgba(draw.fill),
                    opt_rgba(draw.stroke),
                    draw.stroke_width,
                    draw.join.token(),
                    draw.cap.token(),
                    draw.dash_offset,
                    draw.trim_start,
                    draw.trim_end,
                    draw.opacity
                ));
            }
            OpV2::SetWorkingSpace { space } => {
                out.push_str(&format!("working_space {}\n", space.as_str()));
            }
            OpV2::CompositeTarget {
                source,
                blend,
                opacity,
                matte,
            } => {
                out.push_str(&format!(
                    "composite_target {} {} {} {}\n",
                    source,
                    blend.token(),
                    opacity,
                    matte.token()
                ));
            }
            OpV2::PushTarget => out.push_str("push_target\n"),
            OpV2::PopTarget => out.push_str("pop_target\n"),
            OpV2::PostOp(post_op) => {
                out.push_str(&format_post_op(post_op));
                out.push('\n');
            }
            OpV2::BeginShutter {
                samples,
                background,
            } => {
                out.push_str(&format!(
                    "begin_shutter {} {}\n",
                    samples,
                    format_rgb(*background)
                ));
            }
            OpV2::EndShutterSample => out.push_str("end_shutter_sample\n"),
        }
    }
    out
}

fn format_post_op(post_op: &PostOpV2) -> String {
    match post_op {
        PostOpV2::Invert { amount } => format!("postop invert {amount:?}"),
        PostOpV2::GaussianBlur { radius } => format!("postop gaussian_blur {radius:?}"),
        PostOpV2::Glow {
            threshold,
            softness,
            radius,
            intensity,
            tint,
        } => {
            let tint = match tint {
                Some(rgb) => format_rgb(*rgb),
                None => "none".to_string(),
            };
            format!("postop glow {threshold:?} {softness:?} {radius:?} {intensity:?} {tint}")
        }
        PostOpV2::HazeFlare {
            strength,
            reflection,
            tint_r,
            tint_g,
            tint_b,
            spillage,
            softness,
            reach,
            exposure,
            reflection_exposure,
        } => format!(
            "postop haze_flare {strength:?} {reflection} {tint_r:?} {tint_g:?} {tint_b:?} {spillage:?} {softness:?} {reach:?} {exposure:?} {reflection_exposure:?}"
        ),
        PostOpV2::HueSaturation {
            hue,
            saturation,
            lightness,
        } => format!("postop hue_saturation {hue:?} {saturation:?} {lightness:?}"),
        PostOpV2::Sharpen { amount } => format!("postop sharpen {amount:?}"),
        PostOpV2::UnsharpMask {
            amount,
            radius,
            threshold,
        } => format!("postop unsharp_mask {amount:?} {radius:?} {threshold:?}"),
        PostOpV2::VelocityMotionBlur {
            shutter_angle_deg,
            phase_deg,
        } => format!("postop velocity_motion_blur {shutter_angle_deg:?} {phase_deg:?}"),
        PostOpV2::Dof {
            focal_length_mm,
            sensor_width_mm,
            f_stop,
            max_coc_px,
            focus_distance,
        } => {
            let focus = match focus_distance {
                Some(value) => format!("{value:?}"),
                None => "auto".to_string(),
            };
            format!(
                "postop dof {focal_length_mm:?} {sensor_width_mm:?} {f_stop:?} {max_coc_px:?} {focus}"
            )
        }
        PostOpV2::Bloom {
            threshold,
            soft_knee,
            intensity,
            octaves,
        } => format!("postop bloom {threshold:?} {soft_knee:?} {intensity:?} {octaves}"),
        PostOpV2::Exposure { ev } => format!("postop exposure {ev:?}"),
        PostOpV2::ToneMap { mode } => format!("postop tone_map {}", mode.token()),
        PostOpV2::ColorGrade {
            lift,
            gamma,
            gain,
            offset,
        } => format!(
            "postop color_grade {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
            lift[0],
            lift[1],
            lift[2],
            gamma[0],
            gamma[1],
            gamma[2],
            gain[0],
            gain[1],
            gain[2],
            offset[0],
            offset[1],
            offset[2]
        ),
        PostOpV2::Lut3D {
            lut_id,
            strength,
            interpolation,
        } => {
            format!(
                "postop lut3d {lut_id} {strength:?} {}",
                interpolation.as_str()
            )
        }
        PostOpV2::Curves { lut_id, luma } => format!("postop curves {lut_id} {luma}"),
        PostOpV2::HueCurves { lut_id } => format!("postop hue_curves {lut_id}"),
        PostOpV2::HslQualifier {
            hue_center_deg,
            hue_range_deg,
            sat_min,
            sat_max,
            luma_min,
            luma_max,
            softness,
            matte_mode,
        } => format!(
            "postop hsl_qualifier {hue_center_deg:?} {hue_range_deg:?} {sat_min:?} {sat_max:?} {luma_min:?} {luma_max:?} {softness:?} {}",
            matte_mode.as_str()
        ),
        PostOpV2::FilmGrain { amount } => format!("postop film_grain {amount:?}"),
        PostOpV2::ChromaticAberration { strength } => {
            format!("postop chromatic_aberration {strength:?}")
        }
        PostOpV2::LensDistortion {
            k1,
            k2,
            cos4_vignette,
            fov_deg,
        } => format!("postop lens_distortion {k1:?} {k2:?} {cos4_vignette:?} {fov_deg:?}"),
        PostOpV2::TurbulentDisplace {
            seed,
            frequency,
            octaves,
            persistence,
            amplitude_px,
            speed,
        } => format!(
            "postop turbulent_displace {seed} {frequency:?} {octaves} {persistence:?} {amplitude_px:?} {speed:?}"
        ),
        PostOpV2::HdrBloom {
            threshold,
            intensity,
            radius,
        } => format!("postop hdr_bloom {threshold:?} {intensity:?} {radius:?}"),
        PostOpV2::ZoomBlur {
            center,
            strength,
            samples,
        } => format!(
            "postop zoom_blur {:?} {:?} {strength:?} {samples}",
            center[0], center[1]
        ),
        PostOpV2::Swirl {
            center,
            radius,
            strength,
            angle_deg,
        } => format!(
            "postop swirl {:?} {:?} {radius:?} {strength:?} {angle_deg:?}",
            center[0], center[1]
        ),
        PostOpV2::CircularRipple {
            center,
            frequency,
            amplitude,
            phase,
            radius,
            falloff,
        } => format!(
            "postop circular_ripple {:?} {:?} {frequency:?} {amplitude:?} {phase:?} {radius:?} {falloff:?}",
            center[0], center[1]
        ),
        PostOpV2::EdgeGlow {
            color,
            threshold,
            intensity,
            radius,
        } => format!(
            "postop edge_glow {} {threshold:?} {intensity:?} {radius:?}",
            format_rgb(*color)
        ),
        PostOpV2::ReplaceColor {
            target_color,
            new_color,
            tolerance,
            softness,
        } => format!(
            "postop replace_color {} {} {tolerance:?} {softness:?}",
            format_rgb(*target_color),
            format_rgb(*new_color)
        ),
        PostOpV2::Pixelate { block_size } => format!("postop pixelate {block_size}"),
        PostOpV2::SpectralMap { phase, spread, mix } => {
            format!("postop spectral_map {phase:?} {spread:?} {mix:?}")
        }
        PostOpV2::RadialRays {
            center,
            intensity,
            decay,
            samples,
            threshold,
        } => format!(
            "postop radial_rays {:?} {:?} {intensity:?} {decay:?} {samples} {threshold:?}",
            center[0], center[1]
        ),
        PostOpV2::CustomShader { shader_id, params } => {
            let mut out = format!("postop custom_shader {shader_id}");
            for slot in params {
                for value in slot {
                    out.push_str(&format!(" {value:?}"));
                }
            }
            out
        }
    }
}

/// Parses canonical `.rir` v0.2 text into a validated [`ProgramV2`].
///
/// Errors include the 1-based line number and an actionable message.
pub fn asm_v2(text: &str) -> Result<ProgramV2, IrError> {
    let mut frame: Option<u64> = None;
    let mut rate: Option<Rational> = None;
    let mut size: Option<(u32, u32)> = None;
    let mut magic_seen = false;
    let mut ops: Vec<OpV2> = Vec::new();

    for (line_index, raw_line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();

        if !magic_seen {
            if tokens.as_slice() != ["rastr-ir", "2"] {
                return Err(text_error(
                    line_number,
                    format!("expected first directive `rastr-ir 2`, found `{line}`"),
                ));
            }
            magic_seen = true;
            continue;
        }

        match tokens[0] {
            "frame" => {
                if frame.is_some() {
                    return Err(text_error(line_number, "duplicate `frame` directive"));
                }
                if !ops.is_empty() {
                    return Err(text_error(
                        line_number,
                        "`frame` directive must precede all operations",
                    ));
                }
                expect_token_count(&tokens, 2, line_number, "frame <index>")?;
                frame = Some(parse_u64(tokens[1], line_number, "frame index")?);
            }
            "rate" => {
                if rate.is_some() {
                    return Err(text_error(line_number, "duplicate `rate` directive"));
                }
                if frame.is_none() {
                    return Err(text_error(line_number, "`rate` must follow `frame`"));
                }
                if !ops.is_empty() {
                    return Err(text_error(
                        line_number,
                        "`rate` directive must precede all operations",
                    ));
                }
                expect_token_count(&tokens, 2, line_number, "rate <num>/<den>")?;
                rate = Some(parse_rate(tokens[1], line_number)?);
            }
            "size" => {
                if size.is_some() {
                    return Err(text_error(line_number, "duplicate `size` directive"));
                }
                if rate.is_none() {
                    return Err(text_error(line_number, "`size` must follow `rate`"));
                }
                if !ops.is_empty() {
                    return Err(text_error(
                        line_number,
                        "`size` directive must precede all operations",
                    ));
                }
                expect_token_count(&tokens, 2, line_number, "size <width>x<height>")?;
                let (width, height) = parse_size(tokens[1], line_number)?;
                if width == 0 {
                    return Err(text_error(line_number, "frame width must be non-zero"));
                }
                if height == 0 {
                    return Err(text_error(line_number, "frame height must be non-zero"));
                }
                size = Some((width, height));
            }
            _ => {
                if frame.is_none() || rate.is_none() || size.is_none() {
                    return Err(text_error(
                        line_number,
                        format!(
                            "unexpected directive `{}` before complete header \
                             (`frame`, `rate`, `size` required in order)",
                            tokens[0]
                        ),
                    ));
                }
                ops.push(parse_op(&tokens, line_number)?);
            }
        }
    }

    if !magic_seen {
        return Err(text_error(1, "missing `rastr-ir 2` header"));
    }
    let frame_index = frame.ok_or_else(|| text_error(1, "missing `frame` directive"))?;
    let rate = rate.ok_or_else(|| text_error(1, "missing `rate` directive"))?;
    let (width, height) = size.ok_or_else(|| text_error(1, "missing `size` directive"))?;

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

fn text_error(line: usize, message: impl Into<String>) -> IrError {
    IrError::TextSyntax {
        line,
        message: message.into(),
    }
}

fn expect_token_count(
    tokens: &[&str],
    expected: usize,
    line: usize,
    usage: &str,
) -> Result<(), IrError> {
    if tokens.len() != expected {
        return Err(text_error(
            line,
            format!(
                "expected {} token(s) for `{usage}`, found {}",
                expected,
                tokens.len()
            ),
        ));
    }
    Ok(())
}

fn parse_u64(token: &str, line: usize, what: &str) -> Result<u64, IrError> {
    if token.starts_with('+') || token.starts_with('-') {
        return Err(text_error(
            line,
            format!("invalid {what} `{token}`: sign prefix is not allowed"),
        ));
    }
    token.parse::<u64>().map_err(|_| {
        text_error(
            line,
            format!("invalid {what} `{token}`: expected decimal u64"),
        )
    })
}

fn parse_u32(token: &str, line: usize, what: &str) -> Result<u32, IrError> {
    if token.starts_with('+') || token.starts_with('-') {
        return Err(text_error(
            line,
            format!("invalid {what} `{token}`: sign prefix is not allowed"),
        ));
    }
    token.parse::<u32>().map_err(|_| {
        text_error(
            line,
            format!("invalid {what} `{token}`: expected decimal u32"),
        )
    })
}

fn parse_usize(token: &str, line: usize, what: &str) -> Result<usize, IrError> {
    if token.starts_with('+') || token.starts_with('-') {
        return Err(text_error(
            line,
            format!("invalid {what} `{token}`: sign prefix is not allowed"),
        ));
    }
    token.parse::<usize>().map_err(|_| {
        text_error(
            line,
            format!("invalid {what} `{token}`: expected decimal usize"),
        )
    })
}

fn parse_f64(token: &str, line: usize, what: &str) -> Result<f64, IrError> {
    let value = token.parse::<f64>().map_err(|_| {
        text_error(
            line,
            format!("invalid {what} `{token}`: expected decimal f64"),
        )
    })?;
    if !value.is_finite() {
        return Err(text_error(
            line,
            format!("invalid {what} `{token}`: value must be finite"),
        ));
    }
    Ok(value)
}

fn parse_rate(token: &str, line: usize) -> Result<Rational, IrError> {
    let Some((num_str, den_str)) = token.split_once('/') else {
        return Err(text_error(
            line,
            format!("invalid rate `{token}`: expected <num>/<den>"),
        ));
    };
    if den_str.contains('/') {
        return Err(text_error(
            line,
            format!("invalid rate `{token}`: expected exactly one `/`"),
        ));
    }
    let num = parse_u32(num_str, line, "rate numerator")?;
    let den = parse_u32(den_str, line, "rate denominator")?;
    let rate = Rational { num, den };
    rate.validate().map_err(|_| {
        text_error(
            line,
            format!("invalid rate `{token}`: denominator must be non-zero"),
        )
    })?;
    Ok(rate)
}

fn parse_size(token: &str, line: usize) -> Result<(u32, u32), IrError> {
    let Some((width_str, height_str)) = token.split_once('x') else {
        return Err(text_error(
            line,
            format!("invalid size `{token}`: expected <width>x<height>"),
        ));
    };
    if height_str.contains('x') || width_str.contains('X') || height_str.contains('X') {
        return Err(text_error(
            line,
            format!("invalid size `{token}`: expected lowercase `<width>x<height>`"),
        ));
    }
    let width = parse_u32(width_str, line, "width")?;
    let height = parse_u32(height_str, line, "height")?;
    Ok((width, height))
}

fn parse_op(tokens: &[&str], line: usize) -> Result<OpV2, IrError> {
    match tokens[0] {
        "clear" => {
            expect_token_count(tokens, 2, line, "clear <#rrggbb>")?;
            Ok(OpV2::Clear {
                rgb: parse_rgb(tokens[1], line)?,
            })
        }
        "fill_span" => {
            expect_token_count(tokens, 4, line, "fill_span <offset> <count> <#rrggbb>")?;
            Ok(OpV2::FillSpan {
                offset: parse_usize(tokens[1], line, "fill_span offset")?,
                count: parse_usize(tokens[2], line, "fill_span count")?,
                rgb: parse_rgb(tokens[3], line)?,
            })
        }
        "blit_rect" => {
            expect_token_count(tokens, 6, line, "blit_rect <x> <y> <w> <h> <#rrggbb>")?;
            Ok(OpV2::BlitRect {
                x: parse_u32(tokens[1], line, "blit_rect x")?,
                y: parse_u32(tokens[2], line, "blit_rect y")?,
                w: parse_u32(tokens[3], line, "blit_rect w")?,
                h: parse_u32(tokens[4], line, "blit_rect h")?,
                rgb: parse_rgb(tokens[5], line)?,
            })
        }
        "blit_pixels" => {
            expect_token_count(
                tokens,
                6,
                line,
                "blit_pixels <offset> <stride> <w> <h> <hex>",
            )?;
            Ok(OpV2::BlitPixels {
                offset: parse_usize(tokens[1], line, "blit_pixels offset")?,
                stride: parse_usize(tokens[2], line, "blit_pixels stride")?,
                w: parse_u32(tokens[3], line, "blit_pixels w")?,
                h: parse_u32(tokens[4], line, "blit_pixels h")?,
                pixels: parse_hex_bytes(tokens[5], line)?,
            })
        }
        "set_camera" => {
            expect_token_count(
                tokens,
                13,
                line,
                "set_camera <pos xyz> <target xyz> <up xyz> <fov_deg> <near> <far>",
            )?;
            let mut values = [0.0_f64; 12];
            for (index, value) in values.iter_mut().enumerate() {
                *value = parse_f64(tokens[index + 1], line, "set_camera value")?;
            }
            Ok(OpV2::SetCamera(CameraV2 {
                pos: [values[0], values[1], values[2]],
                target: [values[3], values[4], values[5]],
                up: [values[6], values[7], values[8]],
                fov_deg: values[9],
                near: values[10],
                far: values[11],
            }))
        }
        "set_velocity" => {
            expect_token_count(tokens, 9, line, "set_velocity <8 f64 screen velocities>")?;
            let mut corners = [[0.0_f64; 2]; 4];
            for (index, corner) in corners.iter_mut().enumerate() {
                corner[0] = parse_f64(tokens[1 + index * 2], line, "set_velocity x")?;
                corner[1] = parse_f64(tokens[2 + index * 2], line, "set_velocity y")?;
            }
            Ok(OpV2::SetVelocity { corners })
        }
        "draw_quad3d" => {
            expect_token_count(
                tokens,
                20,
                line,
                "draw_quad3d <4 corners xyz> <texture|none> <#rrggbbaa> <opacity> <blend> <mask|none> <mask_mode> <depth_on|depth_off>",
            )?;
            let mut values = [0.0_f64; 12];
            for (index, value) in values.iter_mut().enumerate() {
                *value = parse_f64(tokens[index + 1], line, "draw_quad3d corner")?;
            }
            let texture = parse_opt_u32(tokens[13], line, "draw_quad3d texture")?;
            let tint = parse_rgba(tokens[14], line)?;
            let opacity = parse_u8(tokens[15], line, "draw_quad3d opacity")?;
            let blend = BlendMode::parse_token(tokens[16]).ok_or_else(|| {
                text_error(
                    line,
                    format!("unknown draw_quad3d blend mode `{}`", tokens[16]),
                )
            })?;
            let mask = parse_opt_u32(tokens[17], line, "draw_quad3d mask")?;
            let mask_mode = MaskMode::parse_token(tokens[18]).ok_or_else(|| {
                text_error(
                    line,
                    format!("unknown draw_quad3d mask mode `{}`", tokens[18]),
                )
            })?;
            let depth_test = match tokens[19] {
                "depth_on" => true,
                "depth_off" => false,
                other => {
                    return Err(text_error(
                        line,
                        format!(
                            "unknown draw_quad3d depth test token `{other}` (expected depth_on or depth_off)"
                        ),
                    ));
                }
            };
            Ok(OpV2::DrawQuad3D(DrawQuad3DV2 {
                corners: [
                    [values[0], values[1], values[2]],
                    [values[3], values[4], values[5]],
                    [values[6], values[7], values[8]],
                    [values[9], values[10], values[11]],
                ],
                texture,
                tint,
                opacity,
                blend,
                mask,
                mask_mode,
                depth_test,
            }))
        }
        "set_lighting" => {
            if tokens.len() < 19 {
                return Err(text_error(
                    line,
                    format!(
                        "expected at least 19 tokens for `set_lighting <0|1> <dir xyz> <r g b> <intensity> <cast> <amb r g b> <amb intensity> <shadow_map_size> <env|none> <env_intensity> <point_count> <points...> <spot_count> <spots...>`, found {}",
                        tokens.len()
                    ),
                ));
            }
            let has_directional = match tokens[1] {
                "0" => false,
                "1" => true,
                other => {
                    return Err(text_error(
                        line,
                        format!(
                            "invalid set_lighting directional presence `{other}`: expected 0 or 1"
                        ),
                    ));
                }
            };
            let mut values = [0.0_f64; 7];
            for (index, value) in values.iter_mut().enumerate() {
                *value = parse_f64(tokens[2 + index], line, "set_lighting value")?;
            }
            let cast = match tokens[9] {
                "0" => false,
                "1" => true,
                other => {
                    return Err(text_error(
                        line,
                        format!("invalid set_lighting cast_shadow `{other}`: expected 0 or 1"),
                    ));
                }
            };
            let directional = if has_directional {
                Some(DirectionalLightV2 {
                    dir: [values[0], values[1], values[2]],
                    color: [values[3], values[4], values[5]],
                    intensity: values[6],
                    cast_shadow: cast,
                })
            } else {
                if values.iter().any(|value| *value != 0.0) || cast {
                    return Err(text_error(
                        line,
                        "set_lighting with directional presence 0 must zero all directional fields"
                            .to_string(),
                    ));
                }
                None
            };
            let ambient_color = [
                parse_f64(tokens[10], line, "set_lighting ambient.r")?,
                parse_f64(tokens[11], line, "set_lighting ambient.g")?,
                parse_f64(tokens[12], line, "set_lighting ambient.b")?,
            ];
            let ambient_intensity = parse_f64(tokens[13], line, "set_lighting ambient intensity")?;
            let shadow_map_size = parse_u32(tokens[14], line, "set_lighting shadow_map_size")?;
            let environment = if tokens[15] == "none" {
                let intensity = parse_f64(tokens[16], line, "set_lighting environment intensity")?;
                if intensity != 0.0 {
                    return Err(text_error(
                        line,
                        "set_lighting environment token `none` requires intensity 0.0".to_string(),
                    ));
                }
                None
            } else {
                Some(EnvironmentRefV2 {
                    map: parse_u32(tokens[15], line, "set_lighting environment map")?,
                    intensity: parse_f64(tokens[16], line, "set_lighting environment intensity")?,
                })
            };
            let mut cursor = 17_usize;
            let parse_count =
                |tokens: &[&str], cursor: &mut usize, what: &str| -> Result<usize, IrError> {
                    if *cursor >= tokens.len() {
                        return Err(text_error(
                            line,
                            format!("set_lighting missing {what} count token"),
                        ));
                    }
                    let count = parse_usize(tokens[*cursor], line, what)?;
                    *cursor += 1;
                    Ok(count)
                };
            let point_count = parse_count(tokens, &mut cursor, "point_lights")?;
            if point_count > MAX_POINT_LIGHTS_V2 {
                return Err(text_error(
                    line,
                    format!(
                        "set_lighting point_lights count {point_count} exceeds maximum {MAX_POINT_LIGHTS_V2}"
                    ),
                ));
            }
            if tokens.len() < cursor + point_count * 8 + 1 {
                return Err(text_error(
                    line,
                    format!(
                        "set_lighting declares {point_count} point light(s) but line has {} token(s)",
                        tokens.len()
                    ),
                ));
            }
            let mut point_lights = Vec::with_capacity(point_count);
            for _ in 0..point_count {
                let pos = [
                    parse_f64(tokens[cursor], line, "set_lighting point pos.x")?,
                    parse_f64(tokens[cursor + 1], line, "set_lighting point pos.y")?,
                    parse_f64(tokens[cursor + 2], line, "set_lighting point pos.z")?,
                ];
                let color = [
                    parse_f64(tokens[cursor + 3], line, "set_lighting point color.r")?,
                    parse_f64(tokens[cursor + 4], line, "set_lighting point color.g")?,
                    parse_f64(tokens[cursor + 5], line, "set_lighting point color.b")?,
                ];
                let intensity =
                    parse_f64(tokens[cursor + 6], line, "set_lighting point intensity")?;
                let range = parse_f64(tokens[cursor + 7], line, "set_lighting point range")?;
                cursor += 8;
                point_lights.push(PointLightV2 {
                    pos,
                    color,
                    intensity,
                    range,
                });
            }
            let spot_count = parse_count(tokens, &mut cursor, "spot_lights")?;
            if spot_count > MAX_SPOT_LIGHTS_V2 {
                return Err(text_error(
                    line,
                    format!(
                        "set_lighting spot_lights count {spot_count} exceeds maximum {MAX_SPOT_LIGHTS_V2}"
                    ),
                ));
            }
            if tokens.len() != cursor + spot_count * 13 {
                return Err(text_error(
                    line,
                    format!(
                        "set_lighting expected {} tokens (header 17 + point token(s) + 1 + spot token(s) + {spot_count} spot(s) x 13), found {}",
                        cursor + spot_count * 13,
                        tokens.len()
                    ),
                ));
            }
            let mut spot_lights = Vec::with_capacity(spot_count);
            for _ in 0..spot_count {
                let pos = [
                    parse_f64(tokens[cursor], line, "set_lighting spot pos.x")?,
                    parse_f64(tokens[cursor + 1], line, "set_lighting spot pos.y")?,
                    parse_f64(tokens[cursor + 2], line, "set_lighting spot pos.z")?,
                ];
                let target = [
                    parse_f64(tokens[cursor + 3], line, "set_lighting spot target.x")?,
                    parse_f64(tokens[cursor + 4], line, "set_lighting spot target.y")?,
                    parse_f64(tokens[cursor + 5], line, "set_lighting spot target.z")?,
                ];
                let color = [
                    parse_f64(tokens[cursor + 6], line, "set_lighting spot color.r")?,
                    parse_f64(tokens[cursor + 7], line, "set_lighting spot color.g")?,
                    parse_f64(tokens[cursor + 8], line, "set_lighting spot color.b")?,
                ];
                let intensity = parse_f64(tokens[cursor + 9], line, "set_lighting spot intensity")?;
                let range = parse_f64(tokens[cursor + 10], line, "set_lighting spot range")?;
                let inner_angle_deg = parse_f64(
                    tokens[cursor + 11],
                    line,
                    "set_lighting spot inner_angle_deg",
                )?;
                let outer_angle_deg = parse_f64(
                    tokens[cursor + 12],
                    line,
                    "set_lighting spot outer_angle_deg",
                )?;
                cursor += 13;
                spot_lights.push(SpotLightV2 {
                    pos,
                    target,
                    color,
                    intensity,
                    range,
                    inner_angle_deg,
                    outer_angle_deg,
                });
            }
            Ok(OpV2::SetLighting(LightingV2 {
                directional,
                ambient: AmbientLightV2 {
                    color: ambient_color,
                    intensity: ambient_intensity,
                },
                environment,
                shadow_map_size,
                point_lights,
                spot_lights,
            }))
        }
        "draw_mesh3d" => {
            if tokens.len() != 32 && tokens.len() != 34 && tokens.len() != 35 {
                return Err(text_error(
                    line,
                    format!(
                        "expected 32, 34, or 35 token(s) for `draw_mesh3d <mesh_id> <16 matrix f64> <base r g b> <metallic> <roughness> <emissive r g b> <opacity> <depth_on|depth_off> <base_tex|none> <mr_tex|none> <normal_map|none> <normal_scale> [velocity none|<dx> <dy>]`, found {}",
                        tokens.len()
                    ),
                ));
            }
            let mesh = parse_u32(tokens[1], line, "draw_mesh3d mesh")?;
            let mut transform = [[0.0_f64; 4]; 4];
            for (index, row) in transform.iter_mut().enumerate() {
                for (col, value) in row.iter_mut().enumerate() {
                    *value = parse_f64(tokens[2 + index * 4 + col], line, "draw_mesh3d transform")?;
                }
            }
            let base_color = [
                parse_f64(tokens[18], line, "draw_mesh3d base_color.r")?,
                parse_f64(tokens[19], line, "draw_mesh3d base_color.g")?,
                parse_f64(tokens[20], line, "draw_mesh3d base_color.b")?,
            ];
            let metallic = parse_f64(tokens[21], line, "draw_mesh3d metallic")?;
            let roughness = parse_f64(tokens[22], line, "draw_mesh3d roughness")?;
            let emissive = [
                parse_f64(tokens[23], line, "draw_mesh3d emissive.r")?,
                parse_f64(tokens[24], line, "draw_mesh3d emissive.g")?,
                parse_f64(tokens[25], line, "draw_mesh3d emissive.b")?,
            ];
            let opacity = parse_u8(tokens[26], line, "draw_mesh3d opacity")?;
            let depth_test = match tokens[27] {
                "depth_on" => true,
                "depth_off" => false,
                other => {
                    return Err(text_error(
                        line,
                        format!(
                            "unknown draw_mesh3d depth test token `{other}` (expected depth_on or depth_off)"
                        ),
                    ));
                }
            };
            let parse_opt = |token: &str, what: &str| -> Result<Option<u32>, IrError> {
                if token == "none" {
                    Ok(None)
                } else {
                    Ok(Some(parse_u32(token, line, what)?))
                }
            };
            let base_color_texture = parse_opt(tokens[28], "draw_mesh3d base_color_texture")?;
            let metallic_roughness_texture =
                parse_opt(tokens[29], "draw_mesh3d metallic_roughness_texture")?;
            let normal_map = parse_opt(tokens[30], "draw_mesh3d normal_map")?;
            let normal_scale = parse_f64(tokens[31], line, "draw_mesh3d normal_scale")?;
            let velocity = match tokens.len() {
                32 => None,
                34 => {
                    if tokens[32] != "velocity" || tokens[33] != "none" {
                        return Err(text_error(
                            line,
                            format!(
                                "draw_mesh3d velocity tokens must be `velocity none`, found `{} {}`",
                                tokens[32], tokens[33]
                            ),
                        ));
                    }
                    None
                }
                _ => {
                    if tokens[32] != "velocity" {
                        return Err(text_error(
                            line,
                            format!(
                                "draw_mesh3d token 32 must be `velocity`, found `{}`",
                                tokens[32]
                            ),
                        ));
                    }
                    Some([
                        parse_f64(tokens[33], line, "draw_mesh3d velocity.x")?,
                        parse_f64(tokens[34], line, "draw_mesh3d velocity.y")?,
                    ])
                }
            };
            Ok(OpV2::DrawMesh3D(DrawMesh3DV2 {
                mesh,
                transform,
                material: PbrMaterialV2 {
                    base_color,
                    metallic,
                    roughness,
                    emissive,
                    base_color_texture,
                    metallic_roughness_texture,
                    normal_map,
                    normal_scale,
                },
                opacity,
                depth_test,
                velocity,
            }))
        }
        "draw_mesh3d_instanced" => {
            if tokens.len() != 17 && tokens.len() != 19 && tokens.len() != 20 {
                return Err(text_error(
                    line,
                    format!(
                        "expected 17, 19, or 20 token(s) for `draw_mesh3d_instanced <mesh_id> <instance_buffer_id> <base r g b> <metallic> <roughness> <emissive r g b> <opacity> <depth_on|depth_off> <base_tex|none> <mr_tex|none> <normal_map|none> <normal_scale> [velocity none|<dx> <dy>]`, found {}",
                        tokens.len()
                    ),
                ));
            }
            let mesh = parse_u32(tokens[1], line, "draw_mesh3d_instanced mesh")?;
            let instances = parse_u32(tokens[2], line, "draw_mesh3d_instanced instances")?;
            let base_color = [
                parse_f64(tokens[3], line, "draw_mesh3d_instanced base_color.r")?,
                parse_f64(tokens[4], line, "draw_mesh3d_instanced base_color.g")?,
                parse_f64(tokens[5], line, "draw_mesh3d_instanced base_color.b")?,
            ];
            let metallic = parse_f64(tokens[6], line, "draw_mesh3d_instanced metallic")?;
            let roughness = parse_f64(tokens[7], line, "draw_mesh3d_instanced roughness")?;
            let emissive = [
                parse_f64(tokens[8], line, "draw_mesh3d_instanced emissive.r")?,
                parse_f64(tokens[9], line, "draw_mesh3d_instanced emissive.g")?,
                parse_f64(tokens[10], line, "draw_mesh3d_instanced emissive.b")?,
            ];
            let opacity = parse_u8(tokens[11], line, "draw_mesh3d_instanced opacity")?;
            let depth_test = match tokens[12] {
                "depth_on" => true,
                "depth_off" => false,
                other => {
                    return Err(text_error(
                        line,
                        format!(
                            "unknown draw_mesh3d_instanced depth test token `{other}` (expected depth_on or depth_off)"
                        ),
                    ));
                }
            };
            let parse_opt_tex = |token: &str, what: &str| -> Result<Option<u32>, IrError> {
                if token == "none" {
                    Ok(None)
                } else {
                    Ok(Some(parse_u32(token, line, what)?))
                }
            };
            let base_color_texture =
                parse_opt_tex(tokens[13], "draw_mesh3d_instanced base_color_texture")?;
            let metallic_roughness_texture = parse_opt_tex(
                tokens[14],
                "draw_mesh3d_instanced metallic_roughness_texture",
            )?;
            let normal_map = parse_opt_tex(tokens[15], "draw_mesh3d_instanced normal_map")?;
            let normal_scale = parse_f64(tokens[16], line, "draw_mesh3d_instanced normal_scale")?;
            let velocity = match tokens.len() {
                17 => None,
                19 => {
                    if tokens[17] != "velocity" || tokens[18] != "none" {
                        return Err(text_error(
                            line,
                            format!(
                                "draw_mesh3d_instanced velocity tokens must be `velocity none`, found `{} {}`",
                                tokens[17], tokens[18]
                            ),
                        ));
                    }
                    None
                }
                _ => {
                    if tokens[17] != "velocity" {
                        return Err(text_error(
                            line,
                            format!(
                                "draw_mesh3d_instanced token 17 must be `velocity`, found `{}`",
                                tokens[17]
                            ),
                        ));
                    }
                    Some([
                        parse_f64(tokens[18], line, "draw_mesh3d_instanced velocity.x")?,
                        parse_f64(tokens[19], line, "draw_mesh3d_instanced velocity.y")?,
                    ])
                }
            };
            Ok(OpV2::DrawMesh3DInstanced(DrawMesh3DInstancedV2 {
                mesh,
                instances,
                material: PbrMaterialV2 {
                    base_color,
                    metallic,
                    roughness,
                    emissive,
                    base_color_texture,
                    metallic_roughness_texture,
                    normal_map,
                    normal_scale,
                },
                opacity,
                depth_test,
                velocity,
            }))
        }
        "draw_custom3d" => {
            expect_token_count(
                tokens,
                4 + 6 + 2 + 16 + 1,
                line,
                "draw_custom3d <shader_id> <instances> <seed> <min x y z> <max x y z> <size_world> <speed> <16 params> <depth_on|depth_off>",
            )?;
            let shader = parse_u32(tokens[1], line, "draw_custom3d shader")?;
            let instances = parse_u32(tokens[2], line, "draw_custom3d instances")?;
            let seed = parse_u64(tokens[3], line, "draw_custom3d seed")?;
            let mut bounds_min = [0.0_f64; 3];
            let mut bounds_max = [0.0_f64; 3];
            for (index, value) in bounds_min.iter_mut().enumerate() {
                *value = parse_f64(tokens[4 + index], line, "draw_custom3d bounds_min")?;
            }
            for (index, value) in bounds_max.iter_mut().enumerate() {
                *value = parse_f64(tokens[7 + index], line, "draw_custom3d bounds_max")?;
            }
            let size_world = parse_f64(tokens[10], line, "draw_custom3d size_world")?;
            let speed = parse_f64(tokens[11], line, "draw_custom3d speed")?;
            let mut params = [[0.0_f64; 4]; 4];
            for (group, slot) in params.iter_mut().enumerate() {
                for (channel, value) in slot.iter_mut().enumerate() {
                    *value = parse_f64(
                        tokens[12 + group * 4 + channel],
                        line,
                        "draw_custom3d params",
                    )?;
                }
            }
            let depth_test = match tokens[28] {
                "depth_on" => true,
                "depth_off" => false,
                other => {
                    return Err(text_error(
                        line,
                        format!(
                            "unknown draw_custom3d depth test token `{other}` (expected depth_on or depth_off)"
                        ),
                    ));
                }
            };
            Ok(OpV2::DrawCustom3D(DrawCustom3DV2 {
                shader,
                instances,
                seed,
                bounds_min,
                bounds_max,
                size_world,
                speed,
                params,
                depth_test,
            }))
        }
        "draw_path" => {
            expect_token_count(
                tokens,
                12,
                line,
                "draw_path <path_id> <fill|none> <stroke|none> <stroke_width> <join> <cap> <dash|none> <dash_offset> <trim_start> <trim_end> <opacity>",
            )?;
            let path = parse_u32(tokens[1], line, "draw_path path")?;
            let parse_color_opt = |token: &str, _what: &str| -> Result<Option<[u8; 4]>, IrError> {
                if token == "none" {
                    Ok(None)
                } else {
                    Ok(Some(parse_rgba(token, line)?))
                }
            };
            let fill = parse_color_opt(tokens[2], "draw_path fill")?;
            let stroke = parse_color_opt(tokens[3], "draw_path stroke")?;
            let stroke_width = parse_f64(tokens[4], line, "draw_path stroke_width")?;
            let join = LineJoin::parse_token(tokens[5]).ok_or_else(|| {
                text_error(line, format!("unknown draw_path join `{}`", tokens[5]))
            })?;
            let cap = LineCap::parse_token(tokens[6]).ok_or_else(|| {
                text_error(line, format!("unknown draw_path cap `{}`", tokens[6]))
            })?;
            let dash = if tokens[7] == "none" {
                Vec::new()
            } else {
                let mut values = Vec::new();
                for part in tokens[7].split(',') {
                    values.push(parse_f64(part, line, "draw_path dash")?);
                }
                values
            };
            let dash_offset = parse_f64(tokens[8], line, "draw_path dash_offset")?;
            let trim_start = parse_f64(tokens[9], line, "draw_path trim_start")?;
            let trim_end = parse_f64(tokens[10], line, "draw_path trim_end")?;
            let opacity = parse_u8(tokens[11], line, "draw_path opacity")?;
            Ok(OpV2::DrawPath(DrawPathV2 {
                path,
                fill,
                stroke,
                stroke_width,
                join,
                cap,
                dash,
                dash_offset,
                trim_start,
                trim_end,
                opacity,
            }))
        }
        "working_space" => {
            expect_token_count(tokens, 2, line, "working_space <linear_rec709|acescg>")?;
            let space = WorkingSpace::parse_token(tokens[1]).ok_or_else(|| {
                text_error(line, format!("unknown working_space token `{}`", tokens[1]))
            })?;
            Ok(OpV2::SetWorkingSpace { space })
        }
        "composite_target" => {
            expect_token_count(
                tokens,
                5,
                line,
                "composite_target <source> <blend> <opacity> <matte>",
            )?;
            let source = parse_u32(tokens[1], line, "composite_target source")?;
            let blend = BlendMode::parse_token(tokens[2]).ok_or_else(|| {
                text_error(
                    line,
                    format!("unknown composite_target blend mode `{}`", tokens[2]),
                )
            })?;
            let opacity = parse_u8(tokens[3], line, "composite_target opacity")?;
            let matte = MatteMode::parse_token(tokens[4]).ok_or_else(|| {
                text_error(
                    line,
                    format!("unknown composite_target matte mode `{}`", tokens[4]),
                )
            })?;
            Ok(OpV2::CompositeTarget {
                source,
                blend,
                opacity,
                matte,
            })
        }
        "push_target" => {
            expect_token_count(tokens, 1, line, "push_target")?;
            Ok(OpV2::PushTarget)
        }
        "pop_target" => {
            expect_token_count(tokens, 1, line, "pop_target")?;
            Ok(OpV2::PopTarget)
        }
        "postop" => parse_post_op(tokens, line).map(OpV2::PostOp),
        "begin_shutter" => {
            expect_token_count(tokens, 3, line, "begin_shutter <samples> <#rrggbb>")?;
            Ok(OpV2::BeginShutter {
                samples: parse_u32(tokens[1], line, "begin_shutter samples")?,
                background: parse_rgb(tokens[2], line)?,
            })
        }
        "end_shutter_sample" => {
            expect_token_count(tokens, 1, line, "end_shutter_sample")?;
            Ok(OpV2::EndShutterSample)
        }
        other => Err(text_error(line, format!("unknown operation `{other}`"))),
    }
}

fn parse_post_op(tokens: &[&str], line: usize) -> Result<PostOpV2, IrError> {
    let kind = tokens.get(1).copied().unwrap_or("");
    match kind {
        "invert" => {
            expect_token_count(tokens, 3, line, "postop invert <amount>")?;
            Ok(PostOpV2::Invert {
                amount: parse_f64(tokens[2], line, "invert amount")?,
            })
        }
        "gaussian_blur" => {
            expect_token_count(tokens, 3, line, "postop gaussian_blur <radius>")?;
            Ok(PostOpV2::GaussianBlur {
                radius: parse_f64(tokens[2], line, "gaussian_blur radius")?,
            })
        }
        "glow" => {
            expect_token_count(
                tokens,
                7,
                line,
                "postop glow <threshold> <softness> <radius> <intensity> <#rrggbb|none>",
            )?;
            let tint = if tokens[6] == "none" {
                None
            } else {
                Some(parse_rgb(tokens[6], line)?)
            };
            Ok(PostOpV2::Glow {
                threshold: parse_f64(tokens[2], line, "glow threshold")?,
                softness: parse_f64(tokens[3], line, "glow softness")?,
                radius: parse_f64(tokens[4], line, "glow radius")?,
                intensity: parse_f64(tokens[5], line, "glow intensity")?,
                tint,
            })
        }
        "haze_flare" => {
            expect_token_count(
                tokens,
                12,
                line,
                "postop haze_flare <strength> <true|false> <tint_r> <tint_g> <tint_b> <spillage> <softness> <reach> <exposure> <reflection_exposure>",
            )?;
            let reflection = match tokens[3] {
                "true" => true,
                "false" => false,
                other => {
                    return Err(text_error(
                        line,
                        format!("invalid haze_flare reflection `{other}`: expected true or false"),
                    ));
                }
            };
            Ok(PostOpV2::HazeFlare {
                strength: parse_f64(tokens[2], line, "haze_flare strength")?,
                reflection,
                tint_r: parse_f64(tokens[4], line, "haze_flare tint_r")?,
                tint_g: parse_f64(tokens[5], line, "haze_flare tint_g")?,
                tint_b: parse_f64(tokens[6], line, "haze_flare tint_b")?,
                spillage: parse_f64(tokens[7], line, "haze_flare spillage")?,
                softness: parse_f64(tokens[8], line, "haze_flare softness")?,
                reach: parse_f64(tokens[9], line, "haze_flare reach")?,
                exposure: parse_f64(tokens[10], line, "haze_flare exposure")?,
                reflection_exposure: parse_f64(tokens[11], line, "haze_flare reflection_exposure")?,
            })
        }
        "hue_saturation" => {
            expect_token_count(
                tokens,
                5,
                line,
                "postop hue_saturation <hue> <saturation> <lightness>",
            )?;
            Ok(PostOpV2::HueSaturation {
                hue: parse_f64(tokens[2], line, "hue_saturation hue")?,
                saturation: parse_f64(tokens[3], line, "hue_saturation saturation")?,
                lightness: parse_f64(tokens[4], line, "hue_saturation lightness")?,
            })
        }
        "sharpen" => {
            expect_token_count(tokens, 3, line, "postop sharpen <amount>")?;
            Ok(PostOpV2::Sharpen {
                amount: parse_f64(tokens[2], line, "sharpen amount")?,
            })
        }
        "unsharp_mask" => {
            expect_token_count(
                tokens,
                5,
                line,
                "postop unsharp_mask <amount> <radius> <threshold>",
            )?;
            Ok(PostOpV2::UnsharpMask {
                amount: parse_f64(tokens[2], line, "unsharp_mask amount")?,
                radius: parse_f64(tokens[3], line, "unsharp_mask radius")?,
                threshold: parse_f64(tokens[4], line, "unsharp_mask threshold")?,
            })
        }
        "color_grade" => {
            expect_token_count(
                tokens,
                14,
                line,
                "postop color_grade <lift_r> <lift_g> <lift_b> <gamma_r> <gamma_g> <gamma_b> <gain_r> <gain_g> <gain_b> <offset_r> <offset_g> <offset_b>",
            )?;
            let mut values = [0.0_f64; 12];
            for (index, value) in values.iter_mut().enumerate() {
                *value = parse_f64(tokens[index + 2], line, "color_grade channel")?;
            }
            Ok(PostOpV2::ColorGrade {
                lift: [values[0], values[1], values[2]],
                gamma: [values[3], values[4], values[5]],
                gain: [values[6], values[7], values[8]],
                offset: [values[9], values[10], values[11]],
            })
        }
        "lut3d" => {
            expect_token_count(
                tokens,
                5,
                line,
                "postop lut3d <lut_id> <strength> <trilinear|tetrahedral>",
            )?;
            let interpolation = LutInterpolation::parse_token(tokens[4]).ok_or_else(|| {
                text_error(line, format!("unknown lut3d interpolation `{}`", tokens[4]))
            })?;
            Ok(PostOpV2::Lut3D {
                lut_id: parse_u32(tokens[2], line, "lut3d lut_id")?,
                strength: parse_f64(tokens[3], line, "lut3d strength")?,
                interpolation,
            })
        }
        "hue_curves" => {
            expect_token_count(tokens, 3, line, "postop hue_curves <lut_id>")?;
            Ok(PostOpV2::HueCurves {
                lut_id: parse_u32(tokens[2], line, "hue_curves lut_id")?,
            })
        }
        "hsl_qualifier" => {
            expect_token_count(
                tokens,
                10,
                line,
                "postop hsl_qualifier <hue_center_deg> <hue_range_deg> <sat_min> <sat_max> <luma_min> <luma_max> <softness> <alpha|alpha_inverted|luma|luma_inverted>",
            )?;
            let matte_mode = QualifierMatteMode::parse_token(tokens[9]).ok_or_else(|| {
                text_error(
                    line,
                    format!("unknown hsl_qualifier matte_mode `{}`", tokens[9]),
                )
            })?;
            Ok(PostOpV2::HslQualifier {
                hue_center_deg: parse_f64(tokens[2], line, "hsl_qualifier hue_center_deg")?,
                hue_range_deg: parse_f64(tokens[3], line, "hsl_qualifier hue_range_deg")?,
                sat_min: parse_f64(tokens[4], line, "hsl_qualifier sat_min")?,
                sat_max: parse_f64(tokens[5], line, "hsl_qualifier sat_max")?,
                luma_min: parse_f64(tokens[6], line, "hsl_qualifier luma_min")?,
                luma_max: parse_f64(tokens[7], line, "hsl_qualifier luma_max")?,
                softness: parse_f64(tokens[8], line, "hsl_qualifier softness")?,
                matte_mode,
            })
        }
        "film_grain" => {
            expect_token_count(tokens, 3, line, "postop film_grain <amount>")?;
            Ok(PostOpV2::FilmGrain {
                amount: parse_f64(tokens[2], line, "film_grain amount")?,
            })
        }
        "chromatic_aberration" => {
            expect_token_count(tokens, 3, line, "postop chromatic_aberration <strength>")?;
            Ok(PostOpV2::ChromaticAberration {
                strength: parse_f64(tokens[2], line, "chromatic_aberration strength")?,
            })
        }
        "lens_distortion" => {
            expect_token_count(
                tokens,
                6,
                line,
                "postop lens_distortion <k1> <k2> <cos4_vignette> <fov_deg>",
            )?;
            Ok(PostOpV2::LensDistortion {
                k1: parse_f64(tokens[2], line, "lens_distortion k1")?,
                k2: parse_f64(tokens[3], line, "lens_distortion k2")?,
                cos4_vignette: parse_f64(tokens[4], line, "lens_distortion cos4_vignette")?,
                fov_deg: parse_f64(tokens[5], line, "lens_distortion fov_deg")?,
            })
        }
        "turbulent_displace" => {
            expect_token_count(
                tokens,
                8,
                line,
                "postop turbulent_displace <seed> <frequency> <octaves> <persistence> <amplitude_px> <speed>",
            )?;
            Ok(PostOpV2::TurbulentDisplace {
                seed: parse_u64(tokens[2], line, "turbulent_displace seed")?,
                frequency: parse_f64(tokens[3], line, "turbulent_displace frequency")?,
                octaves: parse_u32(tokens[4], line, "turbulent_displace octaves")?,
                persistence: parse_f64(tokens[5], line, "turbulent_displace persistence")?,
                amplitude_px: parse_f64(tokens[6], line, "turbulent_displace amplitude_px")?,
                speed: parse_f64(tokens[7], line, "turbulent_displace speed")?,
            })
        }
        "custom_shader" => {
            expect_token_count(
                tokens,
                19,
                line,
                "postop custom_shader <shader_id> <16 params f64>",
            )?;
            let shader_id = parse_u32(tokens[2], line, "custom_shader shader_id")?;
            let mut params = [[0.0_f64; 4]; 4];
            for (group, slot) in params.iter_mut().enumerate() {
                for (channel, value) in slot.iter_mut().enumerate() {
                    *value = parse_f64(
                        tokens[3 + group * 4 + channel],
                        line,
                        "custom_shader params",
                    )?;
                }
            }
            Ok(PostOpV2::CustomShader { shader_id, params })
        }
        "curves" => {
            expect_token_count(tokens, 4, line, "postop curves <lut_id> <true|false>")?;
            let luma = match tokens[3] {
                "true" => true,
                "false" => false,
                other => {
                    return Err(text_error(
                        line,
                        format!("invalid curves luma `{other}`: expected true or false"),
                    ));
                }
            };
            Ok(PostOpV2::Curves {
                lut_id: parse_u32(tokens[2], line, "curves lut_id")?,
                luma,
            })
        }
        "velocity_motion_blur" => {
            expect_token_count(
                tokens,
                4,
                line,
                "postop velocity_motion_blur <shutter_angle_deg> <phase_deg>",
            )?;
            Ok(PostOpV2::VelocityMotionBlur {
                shutter_angle_deg: parse_f64(tokens[2], line, "velocity_motion_blur angle")?,
                phase_deg: parse_f64(tokens[3], line, "velocity_motion_blur phase")?,
            })
        }
        "dof" => {
            expect_token_count(
                tokens,
                7,
                line,
                "postop dof <focal_length_mm> <sensor_width_mm> <f_stop> <max_coc_px> <focus_distance|auto>",
            )?;
            let focus_distance = if tokens[6] == "auto" {
                None
            } else {
                Some(parse_f64(tokens[6], line, "dof focus_distance")?)
            };
            Ok(PostOpV2::Dof {
                focal_length_mm: parse_f64(tokens[2], line, "dof focal_length_mm")?,
                sensor_width_mm: parse_f64(tokens[3], line, "dof sensor_width_mm")?,
                f_stop: parse_f64(tokens[4], line, "dof f_stop")?,
                max_coc_px: parse_f64(tokens[5], line, "dof max_coc_px")?,
                focus_distance,
            })
        }
        "bloom" => {
            expect_token_count(
                tokens,
                6,
                line,
                "postop bloom <threshold> <soft_knee> <intensity> <octaves>",
            )?;
            Ok(PostOpV2::Bloom {
                threshold: parse_f64(tokens[2], line, "bloom threshold")?,
                soft_knee: parse_f64(tokens[3], line, "bloom soft_knee")?,
                intensity: parse_f64(tokens[4], line, "bloom intensity")?,
                octaves: parse_u32(tokens[5], line, "bloom octaves")?,
            })
        }
        "hdr_bloom" => {
            expect_token_count(
                tokens,
                5,
                line,
                "postop hdr_bloom <threshold> <intensity> <radius>",
            )?;
            Ok(PostOpV2::HdrBloom {
                threshold: parse_f64(tokens[2], line, "hdr_bloom threshold")?,
                intensity: parse_f64(tokens[3], line, "hdr_bloom intensity")?,
                radius: parse_f64(tokens[4], line, "hdr_bloom radius")?,
            })
        }
        "zoom_blur" => {
            expect_token_count(
                tokens,
                6,
                line,
                "postop zoom_blur <center_x> <center_y> <strength> <samples>",
            )?;
            Ok(PostOpV2::ZoomBlur {
                center: [
                    parse_f64(tokens[2], line, "zoom_blur center x")?,
                    parse_f64(tokens[3], line, "zoom_blur center y")?,
                ],
                strength: parse_f64(tokens[4], line, "zoom_blur strength")?,
                samples: parse_u32(tokens[5], line, "zoom_blur samples")?,
            })
        }
        "swirl" => {
            expect_token_count(
                tokens,
                7,
                line,
                "postop swirl <center_x> <center_y> <radius> <strength> <angle_deg>",
            )?;
            Ok(PostOpV2::Swirl {
                center: [
                    parse_f64(tokens[2], line, "swirl center x")?,
                    parse_f64(tokens[3], line, "swirl center y")?,
                ],
                radius: parse_f64(tokens[4], line, "swirl radius")?,
                strength: parse_f64(tokens[5], line, "swirl strength")?,
                angle_deg: parse_f64(tokens[6], line, "swirl angle_deg")?,
            })
        }
        "circular_ripple" => {
            expect_token_count(
                tokens,
                9,
                line,
                "postop circular_ripple <center_x> <center_y> <frequency> <amplitude> <phase> <radius> <falloff>",
            )?;
            Ok(PostOpV2::CircularRipple {
                center: [
                    parse_f64(tokens[2], line, "circular_ripple center x")?,
                    parse_f64(tokens[3], line, "circular_ripple center y")?,
                ],
                frequency: parse_f64(tokens[4], line, "circular_ripple frequency")?,
                amplitude: parse_f64(tokens[5], line, "circular_ripple amplitude")?,
                phase: parse_f64(tokens[6], line, "circular_ripple phase")?,
                radius: parse_f64(tokens[7], line, "circular_ripple radius")?,
                falloff: parse_f64(tokens[8], line, "circular_ripple falloff")?,
            })
        }
        "edge_glow" => {
            expect_token_count(
                tokens,
                6,
                line,
                "postop edge_glow <#rrggbb> <threshold> <intensity> <radius>",
            )?;
            Ok(PostOpV2::EdgeGlow {
                color: parse_rgb(tokens[2], line)?,
                threshold: parse_f64(tokens[3], line, "edge_glow threshold")?,
                intensity: parse_f64(tokens[4], line, "edge_glow intensity")?,
                radius: parse_f64(tokens[5], line, "edge_glow radius")?,
            })
        }
        "replace_color" => {
            expect_token_count(
                tokens,
                6,
                line,
                "postop replace_color <#rrggbb> <#rrggbb> <tolerance> <softness>",
            )?;
            Ok(PostOpV2::ReplaceColor {
                target_color: parse_rgb(tokens[2], line)?,
                new_color: parse_rgb(tokens[3], line)?,
                tolerance: parse_f64(tokens[4], line, "replace_color tolerance")?,
                softness: parse_f64(tokens[5], line, "replace_color softness")?,
            })
        }
        "pixelate" => {
            expect_token_count(tokens, 3, line, "postop pixelate <block_size>")?;
            Ok(PostOpV2::Pixelate {
                block_size: parse_u32(tokens[2], line, "pixelate block_size")?,
            })
        }
        "spectral_map" => {
            expect_token_count(
                tokens,
                5,
                line,
                "postop spectral_map <phase> <spread> <mix>",
            )?;
            Ok(PostOpV2::SpectralMap {
                phase: parse_f64(tokens[2], line, "spectral_map phase")?,
                spread: parse_f64(tokens[3], line, "spectral_map spread")?,
                mix: parse_f64(tokens[4], line, "spectral_map mix")?,
            })
        }
        "radial_rays" => {
            expect_token_count(
                tokens,
                8,
                line,
                "postop radial_rays <center_x> <center_y> <intensity> <decay> <samples> <threshold>",
            )?;
            Ok(PostOpV2::RadialRays {
                center: [
                    parse_f64(tokens[2], line, "radial_rays center x")?,
                    parse_f64(tokens[3], line, "radial_rays center y")?,
                ],
                intensity: parse_f64(tokens[4], line, "radial_rays intensity")?,
                decay: parse_f64(tokens[5], line, "radial_rays decay")?,
                samples: parse_u32(tokens[6], line, "radial_rays samples")?,
                threshold: parse_f64(tokens[7], line, "radial_rays threshold")?,
            })
        }
        "exposure" => {
            expect_token_count(tokens, 3, line, "postop exposure <ev>")?;
            Ok(PostOpV2::Exposure {
                ev: parse_f64(tokens[2], line, "exposure ev")?,
            })
        }
        "tone_map" => {
            expect_token_count(
                tokens,
                3,
                line,
                "postop tone_map <none|reinhard|aces_filmic|agx>",
            )?;
            let mode = ToneMapMode::parse_token(tokens[2]).ok_or_else(|| {
                text_error(line, format!("unknown tone_map mode `{}`", tokens[2]))
            })?;
            Ok(PostOpV2::ToneMap { mode })
        }
        other => Err(text_error(line, format!("unknown postop kind `{other}`"))),
    }
}

fn parse_opt_u32(token: &str, line: usize, what: &str) -> Result<Option<u32>, IrError> {
    if token == "none" {
        Ok(None)
    } else {
        Ok(Some(parse_u32(token, line, what)?))
    }
}

fn parse_u8(token: &str, line: usize, what: &str) -> Result<u8, IrError> {
    if token.starts_with('+') || token.starts_with('-') {
        return Err(text_error(
            line,
            format!("invalid {what} `{token}`: sign prefix is not allowed"),
        ));
    }
    token.parse::<u8>().map_err(|_| {
        text_error(
            line,
            format!("invalid {what} `{token}`: expected decimal u8"),
        )
    })
}

fn parse_rgb(token: &str, line: usize) -> Result<[u8; 3], IrError> {
    let Some(hex) = token.strip_prefix('#') else {
        return Err(text_error(
            line,
            format!("invalid color `{token}`: expected `#rrggbb`"),
        ));
    };
    if hex.len() != 6 {
        return Err(text_error(
            line,
            format!("invalid color `{token}`: expected exactly 6 hex digits"),
        ));
    }
    if !hex
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(text_error(
            line,
            format!("invalid color `{token}`: only lowercase hex digits are allowed"),
        ));
    }
    let mut rgb = [0_u8; 3];
    for (index, byte) in rgb.iter_mut().enumerate() {
        let start = index * 2;
        *byte = u8::from_str_radix(&hex[start..start + 2], 16)
            .map_err(|_| text_error(line, format!("invalid color `{token}`: malformed hex")))?;
    }
    Ok(rgb)
}

fn parse_rgba(token: &str, line: usize) -> Result<[u8; 4], IrError> {
    let Some(hex) = token.strip_prefix('#') else {
        return Err(text_error(
            line,
            format!("invalid color `{token}`: expected `#rrggbbaa`"),
        ));
    };
    if hex.len() != 8 {
        return Err(text_error(
            line,
            format!("invalid color `{token}`: expected exactly 8 hex digits"),
        ));
    }
    if !hex
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(text_error(
            line,
            format!("invalid color `{token}`: only lowercase hex digits are allowed"),
        ));
    }
    let mut rgba = [0_u8; 4];
    for (index, byte) in rgba.iter_mut().enumerate() {
        let start = index * 2;
        *byte = u8::from_str_radix(&hex[start..start + 2], 16)
            .map_err(|_| text_error(line, format!("invalid color `{token}`: malformed hex")))?;
    }
    Ok(rgba)
}

fn parse_hex_bytes(token: &str, line: usize) -> Result<Vec<u8>, IrError> {
    if token.len() % 2 != 0 {
        return Err(text_error(
            line,
            format!(
                "invalid hex byte string: expected an even number of digits, found {}",
                token.len()
            ),
        ));
    }
    if !token
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(text_error(
            line,
            "invalid hex byte string: only lowercase hex digits are allowed",
        ));
    }
    let mut bytes = Vec::with_capacity(token.len() / 2);
    for pair in token.as_bytes().chunks_exact(2) {
        let pair_str =
            std::str::from_utf8(pair).map_err(|_| text_error(line, "invalid hex byte string"))?;
        let byte = u8::from_str_radix(pair_str, 16)
            .map_err(|_| text_error(line, format!("invalid hex byte `{pair_str}`")))?;
        bytes.push(byte);
    }
    Ok(bytes)
}

fn format_rgb(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

fn format_rgba(rgba: [u8; 4]) -> String {
    format!(
        "#{:02x}{:02x}{:02x}{:02x}",
        rgba[0], rgba[1], rgba[2], rgba[3]
    )
}

fn format_hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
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

fn write_f64(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(&value.to_bits().to_le_bytes());
}

fn write_opt_u32(out: &mut Vec<u8>, value: Option<u32>) {
    match value {
        Some(id) => {
            out.push(1);
            write_u32(out, id);
        }
        None => out.push(0),
    }
}

fn usize_to_u64(value: usize, context: &'static str) -> Result<u64, IrError> {
    u64::try_from(value).map_err(|_| IrError::UsizeTooLarge { context })
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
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

    fn read_f64(&mut self, context: &'static str) -> Result<f64, IrError> {
        let bits = self.read_u64(context)?;
        Ok(f64::from_bits(bits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(width: u32, height: u32) -> FrameHeader {
        FrameHeader {
            width,
            height,
            frame_index: 7,
            rate: Rational { num: 24, den: 1 },
        }
    }

    fn camera() -> CameraV2 {
        CameraV2 {
            pos: [0.0, 0.0, 10.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: 60.0,
            near: 0.1,
            far: 100.0,
        }
    }

    fn sample_program() -> ProgramV2 {
        ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::Clear { rgb: [10, 20, 30] },
                OpV2::FillSpan {
                    offset: 0,
                    count: 4,
                    rgb: [1, 2, 3],
                },
                OpV2::BlitRect {
                    x: 1,
                    y: 1,
                    w: 2,
                    h: 2,
                    rgb: [200, 100, 50],
                },
                OpV2::BlitPixels {
                    offset: 0,
                    stride: 8,
                    w: 2,
                    h: 2,
                    pixels: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                },
                OpV2::SetCamera(camera()),
                OpV2::DrawQuad3D(DrawQuad3DV2 {
                    corners: [
                        [-1.0, 1.0, 0.0],
                        [1.0, 1.0, 0.0],
                        [1.0, -1.0, 0.0],
                        [-1.0, -1.0, 0.0],
                    ],
                    texture: Some(0),
                    tint: [255, 128, 64, 200],
                    opacity: 128,
                    blend: BlendMode::SrcOver,
                    mask: None,
                    mask_mode: MaskMode::Alpha,
                    depth_test: true,
                }),
                OpV2::PushTarget,
                OpV2::PopTarget,
                OpV2::CompositeTarget {
                    source: 1,
                    blend: BlendMode::Multiply,
                    opacity: 200,
                    matte: MatteMode::Luminance,
                },
            ],
        }
    }

    #[test]
    fn round_trip_preserves_program() -> Result<(), IrError> {
        let program = sample_program();
        let bytes = encode_rbc_v2(&program)?;
        assert_eq!(decode_rbc_v2(&bytes)?, program);
        Ok(())
    }

    #[test]
    fn encoding_is_deterministic() -> Result<(), IrError> {
        let program = sample_program();
        assert_eq!(encode_rbc_v2(&program)?, encode_rbc_v2(&program)?);
        Ok(())
    }

    #[test]
    fn header_layout_is_fixed_little_endian() -> Result<(), IrError> {
        let program = ProgramV2 {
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
        let bytes = encode_rbc_v2(&program)?;
        assert_eq!(&bytes[0..4], b"RBV2");
        assert_eq!(&bytes[4..6], &V2_FORMAT_VERSION.to_le_bytes());
        assert_eq!(&bytes[6..10], &0x0403_0201_u32.to_le_bytes());
        assert_eq!(&bytes[10..14], &0x0807_0605_u32.to_le_bytes());
        assert_eq!(&bytes[14..22], &0x100f_0e0d_0c0b_0a09_u64.to_le_bytes());
        assert_eq!(&bytes[22..26], &0x1413_1211_u32.to_le_bytes());
        assert_eq!(&bytes[26..30], &0x1817_1615_u32.to_le_bytes());
        assert_eq!(&bytes[30..34], &0_u32.to_le_bytes());
        assert_eq!(bytes.len(), V2_HEADER_LEN);
        Ok(())
    }

    #[test]
    fn text_round_trip_is_byte_exact() -> Result<(), IrError> {
        let program = sample_program();
        let bytes = encode_rbc_v2(&program)?;
        let decoded = decode_rbc_v2(&bytes)?;
        let text = disasm_v2(&decoded);
        let assembled = asm_v2(&text)?;
        let reencoded = encode_rbc_v2(&assembled)?;
        assert_eq!(reencoded, bytes);
        assert_eq!(assembled, program);
        Ok(())
    }

    #[test]
    fn disasm_asm_disasm_is_stable() -> Result<(), IrError> {
        let program = sample_program();
        let once = disasm_v2(&program);
        let twice = disasm_v2(&asm_v2(&once)?);
        assert_eq!(once, twice);
        Ok(())
    }

    #[test]
    fn decode_rejects_bad_magic() -> Result<(), IrError> {
        let mut bytes = encode_rbc_v2(&sample_program())?;
        bytes[0] = b'X';
        assert_eq!(
            decode_rbc_v2(&bytes),
            Err(IrError::BadV2Magic { found: *b"XBV2" })
        );
        Ok(())
    }

    #[test]
    fn decode_rejects_unsupported_version() -> Result<(), IrError> {
        let mut bytes = encode_rbc_v2(&sample_program())?;
        bytes[4..6].copy_from_slice(&4_u16.to_le_bytes());
        assert_eq!(
            decode_rbc_v2(&bytes),
            Err(IrError::UnsupportedV2Version { found: 4 })
        );
        Ok(())
    }

    #[test]
    fn decode_rejects_truncation_at_every_byte() -> Result<(), IrError> {
        let bytes = encode_rbc_v2(&sample_program())?;
        for len in 0..bytes.len() {
            assert!(
                decode_rbc_v2(&bytes[..len]).is_err(),
                "truncation at {len} bytes must be rejected"
            );
        }
        Ok(())
    }

    #[test]
    fn decode_rejects_trailing_bytes() -> Result<(), IrError> {
        let mut bytes = encode_rbc_v2(&sample_program())?;
        let full_len = bytes.len();
        bytes.push(0);
        assert_eq!(
            decode_rbc_v2(&bytes),
            Err(IrError::TrailingBytes {
                offset: full_len,
                count: 1
            })
        );
        Ok(())
    }

    #[test]
    fn decode_rejects_unknown_opcode() -> Result<(), IrError> {
        let mut bytes = encode_rbc_v2(&sample_program())?;
        bytes[V2_HEADER_LEN] = 0x7f;
        assert_eq!(
            decode_rbc_v2(&bytes),
            Err(IrError::UnknownOpcode {
                tag: 0x7f,
                offset: V2_HEADER_LEN
            })
        );
        Ok(())
    }

    #[test]
    fn decode_rejects_op_count_exceeding_input() -> Result<(), IrError> {
        let mut bytes = encode_rbc_v2(&sample_program())?;
        bytes[30..34].copy_from_slice(&1_000_000_u32.to_le_bytes());
        assert!(matches!(
            decode_rbc_v2(&bytes),
            Err(IrError::UnexpectedEof {
                context: "op_count exceeds remaining input",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn encode_rejects_invalid_camera() {
        let mut program = sample_program();
        program.ops = vec![OpV2::SetCamera(CameraV2 {
            fov_deg: 0.0,
            ..camera()
        })];
        assert!(matches!(
            encode_rbc_v2(&program),
            Err(IrError::InvalidCameraV2 { .. })
        ));

        let mut nan_fov = sample_program();
        nan_fov.ops = vec![OpV2::SetCamera(CameraV2 {
            fov_deg: f64::NAN,
            ..camera()
        })];
        assert!(matches!(
            encode_rbc_v2(&nan_fov),
            Err(IrError::InvalidCameraV2 { .. })
        ));

        let mut bad_near = sample_program();
        bad_near.ops = vec![OpV2::SetCamera(CameraV2 {
            near: 0.0,
            ..camera()
        })];
        assert!(matches!(
            encode_rbc_v2(&bad_near),
            Err(IrError::InvalidCameraV2 { .. })
        ));

        let mut bad_far = sample_program();
        bad_far.ops = vec![OpV2::SetCamera(CameraV2 {
            far: 0.05,
            ..camera()
        })];
        assert!(matches!(
            encode_rbc_v2(&bad_far),
            Err(IrError::InvalidCameraV2 { .. })
        ));
    }

    #[test]
    fn decode_rejects_non_finite_camera_and_corner() -> Result<(), IrError> {
        let camera_program = ProgramV2 {
            header: header(8, 8),
            ops: vec![OpV2::SetCamera(camera())],
        };
        let mut bytes = encode_rbc_v2(&camera_program)?;
        assert_eq!(bytes[V2_HEADER_LEN], OPCODE_V2_SET_CAMERA);
        bytes[V2_HEADER_LEN + 1..V2_HEADER_LEN + 9]
            .copy_from_slice(&f64::NAN.to_bits().to_le_bytes());
        assert!(matches!(
            decode_rbc_v2(&bytes),
            Err(IrError::InvalidCameraV2 { .. })
        ));

        let quad_program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::SetCamera(camera()),
                OpV2::DrawQuad3D(DrawQuad3DV2 {
                    corners: [
                        [-1.0, 1.0, 0.0],
                        [1.0, 1.0, 0.0],
                        [1.0, -1.0, 0.0],
                        [-1.0, -1.0, 0.0],
                    ],
                    texture: None,
                    tint: [255, 255, 255, 255],
                    opacity: 255,
                    blend: BlendMode::SrcOver,
                    mask: None,
                    mask_mode: MaskMode::Alpha,
                    depth_test: true,
                }),
            ],
        };
        let mut bytes = encode_rbc_v2(&quad_program)?;
        let quad_offset = bytes
            .windows(1)
            .position(|window| window == [OPCODE_V2_DRAW_QUAD3D])
            .ok_or(IrError::UnknownOpcode {
                tag: OPCODE_V2_DRAW_QUAD3D,
                offset: 0,
            })?;
        bytes[quad_offset + 1..quad_offset + 9]
            .copy_from_slice(&f64::INFINITY.to_bits().to_le_bytes());
        assert!(matches!(
            decode_rbc_v2(&bytes),
            Err(IrError::InvalidOpV2 { .. })
        ));
        Ok(())
    }

    #[test]
    fn asm_rejects_malformed_text() {
        for text in [
            "rastr-ir 0\nframe 0\nrate 1/1\nsize 1x1\n",
            "rastr-ir 2\nframe 0\nrate 1/1\nsize 1x1\nbogus\n",
            "rastr-ir 2\nframe 0\nrate 1/1\nsize 1x1\nset_camera 0 0 0 0 0 0 0 0 0 nan 0.1 100\n",
            "rastr-ir 2\nframe 0\nrate 1/1\nsize 1x1\ndraw_quad3d 0 0 0 1 0 0 1 1 0 0 1 0 none #ffffffff 255 src_over none alpha extra\n",
        ] {
            assert!(asm_v2(text).is_err(), "expected error for:\n{text}");
        }
    }

    #[test]
    fn post_ops_and_shutter_round_trip_binary_and_text() -> Result<(), IrError> {
        let program = ProgramV2 {
            header: header(16, 16),
            ops: vec![
                OpV2::BeginShutter {
                    samples: 4,
                    background: [12, 34, 56],
                },
                OpV2::SetCamera(camera()),
                OpV2::SetVelocity {
                    corners: [[3.0, 0.0], [3.0, 0.0], [3.0, 0.0], [3.0, 0.0]],
                },
                OpV2::DrawQuad3D(DrawQuad3DV2 {
                    corners: [
                        [-1.0, 1.0, 0.0],
                        [1.0, 1.0, 0.0],
                        [1.0, -1.0, 0.0],
                        [-1.0, -1.0, 0.0],
                    ],
                    texture: None,
                    tint: [10, 20, 30, 255],
                    opacity: 200,
                    blend: BlendMode::Difference,
                    mask: None,
                    mask_mode: MaskMode::AlphaInverted,
                    depth_test: false,
                }),
                OpV2::EndShutterSample,
                OpV2::PostOp(PostOpV2::VelocityMotionBlur {
                    shutter_angle_deg: 180.0,
                    phase_deg: -90.0,
                }),
                OpV2::PostOp(PostOpV2::Dof {
                    focal_length_mm: 35.0,
                    sensor_width_mm: 36.0,
                    f_stop: 5.6,
                    max_coc_px: 4.0,
                    focus_distance: None,
                }),
                OpV2::PostOp(PostOpV2::Exposure { ev: -0.2 }),
                OpV2::PostOp(PostOpV2::Bloom {
                    threshold: 0.65,
                    soft_knee: 0.3,
                    intensity: 0.035,
                    octaves: 4,
                }),
                OpV2::PostOp(PostOpV2::ToneMap {
                    mode: ToneMapMode::AcesFilmic,
                }),
                OpV2::PostOp(PostOpV2::Invert { amount: 0.5 }),
                OpV2::PostOp(PostOpV2::GaussianBlur { radius: 2.0 }),
                OpV2::PostOp(PostOpV2::Glow {
                    threshold: 0.5,
                    softness: 0.4,
                    radius: 8.0,
                    intensity: 0.7,
                    tint: Some([200, 210, 220]),
                }),
                OpV2::PostOp(PostOpV2::HazeFlare {
                    strength: 0.8,
                    reflection: true,
                    tint_r: 0.98,
                    tint_g: 0.97,
                    tint_b: 0.96,
                    spillage: 0.95,
                    softness: 0.65,
                    reach: 0.5,
                    exposure: -0.2,
                    reflection_exposure: -0.2,
                }),
                OpV2::PostOp(PostOpV2::HueSaturation {
                    hue: 13.0,
                    saturation: 1.15,
                    lightness: -0.1,
                }),
                OpV2::PostOp(PostOpV2::Sharpen { amount: 50.0 }),
                OpV2::PostOp(PostOpV2::UnsharpMask {
                    amount: 100.0,
                    radius: 3.0,
                    threshold: 0.1,
                }),
                OpV2::PostOp(PostOpV2::GaussianBlur { radius: 1.5 }),
                OpV2::PostOp(PostOpV2::ColorGrade {
                    lift: [0.01, 0.02, 0.03],
                    gamma: [0.9, 1.0, 1.1],
                    gain: [1.05, 1.0, 0.95],
                    offset: [-0.01, 0.0, 0.02],
                }),
                OpV2::PostOp(PostOpV2::Lut3D {
                    lut_id: 3,
                    strength: 0.75,

                    interpolation: crate::lut::LutInterpolation::Trilinear,
                }),
                OpV2::PostOp(PostOpV2::Curves {
                    lut_id: 2,
                    luma: true,
                }),
                OpV2::PostOp(PostOpV2::FilmGrain { amount: 0.08 }),
                OpV2::PostOp(PostOpV2::ChromaticAberration { strength: 0.02 }),
            ],
        };
        let bytes = encode_rbc_v2(&program)?;
        let decoded = decode_rbc_v2(&bytes)?;
        assert_eq!(decoded, program);
        let text = disasm_v2(&decoded);
        let assembled = asm_v2(&text)?;
        assert_eq!(assembled, program);
        assert_eq!(encode_rbc_v2(&assembled)?, bytes);
        Ok(())
    }

    #[test]
    fn matte_modes_round_trip_binary_and_text() -> Result<(), IrError> {
        for matte in [
            MatteMode::Alpha,
            MatteMode::Luminance,
            MatteMode::AlphaInverted,
            MatteMode::LuminanceInverted,
        ] {
            assert_eq!(MatteMode::from_u8(matte.to_u8()), Some(matte));
            assert_eq!(MatteMode::parse_token(matte.token()), Some(matte));
            let program = ProgramV2 {
                header: header(4, 4),
                ops: vec![
                    OpV2::PushTarget,
                    OpV2::PopTarget,
                    OpV2::CompositeTarget {
                        source: 1,
                        blend: BlendMode::SrcOver,
                        opacity: 255,
                        matte,
                    },
                ],
            };
            let bytes = encode_rbc_v2(&program)?;
            let decoded = decode_rbc_v2(&bytes)?;
            assert_eq!(decoded, program);
            let text = disasm_v2(&decoded);
            assert!(text.contains(matte.token()));
            assert_eq!(asm_v2(&text)?, program);
        }
        Ok(())
    }

    #[test]
    fn target_stack_validation_rejects_underflow_overflow_and_bad_sources() {
        let header = header(4, 4);
        let underflow = ProgramV2 {
            header,
            ops: vec![OpV2::PopTarget],
        };
        assert!(matches!(
            underflow.validate(),
            Err(IrError::InvalidOpV2 { op_index: 0, .. })
        ));

        let mut overflow_ops = vec![OpV2::PushTarget; MAX_TARGET_DEPTH + 1];
        overflow_ops.extend(vec![OpV2::PopTarget; MAX_TARGET_DEPTH + 1]);
        let overflow = ProgramV2 {
            header,
            ops: overflow_ops,
        };
        assert!(matches!(
            overflow.validate(),
            Err(IrError::InvalidOpV2 { op_index, .. }) if op_index == MAX_TARGET_DEPTH
        ));

        let unknown_source = ProgramV2 {
            header,
            ops: vec![OpV2::CompositeTarget {
                source: 1,
                blend: BlendMode::SrcOver,
                opacity: 255,
                matte: MatteMode::Alpha,
            }],
        };
        assert!(unknown_source.validate().is_err());

        let active_source = ProgramV2 {
            header,
            ops: vec![
                OpV2::PushTarget,
                OpV2::CompositeTarget {
                    source: 1,
                    blend: BlendMode::SrcOver,
                    opacity: 255,
                    matte: MatteMode::Alpha,
                },
                OpV2::PopTarget,
            ],
        };
        assert!(active_source.validate().is_err());

        assert!(sample_program().validate().is_ok());
    }

    #[test]
    fn set_velocity_validation_requires_immediate_draw_and_finite_values() {
        let header = header(4, 4);
        let missing_draw = ProgramV2 {
            header,
            ops: vec![
                OpV2::SetCamera(camera()),
                OpV2::SetVelocity {
                    corners: [[1.0, 0.0]; 4],
                },
                OpV2::PushTarget,
                OpV2::PopTarget,
            ],
        };
        assert!(matches!(
            missing_draw.validate(),
            Err(IrError::InvalidOpV2 { op_index: 1, .. })
        ));
        let non_finite = ProgramV2 {
            header,
            ops: vec![
                OpV2::SetCamera(camera()),
                OpV2::SetVelocity {
                    corners: [[f64::NAN, 0.0]; 4],
                },
                OpV2::DrawQuad3D(DrawQuad3DV2 {
                    corners: [
                        [-1.0, 1.0, 0.0],
                        [1.0, 1.0, 0.0],
                        [1.0, -1.0, 0.0],
                        [-1.0, -1.0, 0.0],
                    ],
                    texture: None,
                    tint: [255, 255, 255, 255],
                    opacity: 255,
                    blend: BlendMode::SrcOver,
                    mask: None,
                    mask_mode: MaskMode::Alpha,
                    depth_test: true,
                }),
            ],
        };
        assert!(matches!(
            non_finite.validate(),
            Err(IrError::InvalidOpV2 { op_index: 1, .. })
        ));
        let bad_angle = ProgramV2 {
            header,
            ops: vec![OpV2::PostOp(PostOpV2::VelocityMotionBlur {
                shutter_angle_deg: 0.0,
                phase_deg: 0.0,
            })],
        };
        assert!(matches!(
            bad_angle.validate(),
            Err(IrError::InvalidOpV2 { op_index: 0, .. })
        ));
    }

    #[test]
    fn resource_pool_validates_and_hashes_content() -> Result<(), IrError> {
        let texture = TextureV2::new(
            0,
            1,
            1,
            PixelFormat::Rgba8Unorm,
            ColorSpace::Srgb,
            vec![1, 2, 3, 4],
        )?;
        let pool = ResourcePoolV2 {
            textures: vec![texture],
            ..ResourcePoolV2::default()
        };
        pool.validate()?;
        assert_eq!(pool.texture(0).map(|t| t.width), Some(1));
        assert_eq!(pool.texture(1), None);
        Ok(())
    }

    #[test]
    fn lut3d_and_curve_lut_resources_validate_and_hash() -> Result<(), IrError> {
        let mut values = Vec::with_capacity(8);
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    values.push([r as f64, g as f64, b as f64]);
                }
            }
        }
        let lut = Lut3DV2::new(0, 2, [0.0; 3], [1.0; 3], values)?;
        let sample = lut
            .sample([0.25, 0.5, 0.75])
            .map_err(|error| IrError::InvalidResourceV2 {
                message: error.message,
            })?;
        assert_eq!(sample, [0.25, 0.5, 0.75]);
        let curve_values: Vec<[f64; 4]> = (0..16)
            .map(|index| {
                let x = f64::from(index) / 15.0;
                [x, x, x, x]
            })
            .collect();
        let curve = CurveLutV2::new(0, 16, curve_values)?;
        let pool = ResourcePoolV2 {
            luts: vec![lut],
            curves: vec![curve],
            ..ResourcePoolV2::default()
        };
        pool.validate()?;

        let mut bad_lut = pool.clone();
        bad_lut.luts[0].values[0][0] = 0.5;
        assert!(matches!(
            bad_lut.validate(),
            Err(IrError::InvalidResourceV2 { .. })
        ));
        let mut bad_curve = pool.clone();
        bad_curve.curves[0].values[0][0] = 0.5;
        assert!(matches!(
            bad_curve.validate(),
            Err(IrError::InvalidResourceV2 { .. })
        ));
        let mut bad_slot = pool.clone();
        bad_slot.luts[0].id = 1;
        assert!(matches!(
            bad_slot.validate(),
            Err(IrError::InvalidResourceV2 { .. })
        ));
        Ok(())
    }

    #[test]
    fn post_op_validation_rejects_bad_color_grade_and_lut_strength() {
        let bad_gamma = ProgramV2 {
            header: header(4, 4),
            ops: vec![OpV2::PostOp(PostOpV2::ColorGrade {
                lift: [0.0; 3],
                gamma: [1.0, 0.0, 1.0],
                gain: [1.0; 3],
                offset: [0.0; 3],
            })],
        };
        assert!(matches!(
            bad_gamma.validate(),
            Err(IrError::InvalidOpV2 { op_index: 0, .. })
        ));
        let bad_gain = ProgramV2 {
            header: header(4, 4),
            ops: vec![OpV2::PostOp(PostOpV2::ColorGrade {
                lift: [0.0; 3],
                gamma: [1.0; 3],
                gain: [1.0, -0.1, 1.0],
                offset: [0.0; 3],
            })],
        };
        assert!(matches!(
            bad_gain.validate(),
            Err(IrError::InvalidOpV2 { op_index: 0, .. })
        ));
        let bad_strength = ProgramV2 {
            header: header(4, 4),
            ops: vec![OpV2::PostOp(PostOpV2::Lut3D {
                lut_id: 0,
                strength: 1.5,
                interpolation: crate::lut::LutInterpolation::Trilinear,
            })],
        };
        assert!(matches!(
            bad_strength.validate(),
            Err(IrError::InvalidOpV2 { op_index: 0, .. })
        ));
    }
    fn sample_lighting() -> LightingV2 {
        LightingV2 {
            directional: Some(DirectionalLightV2 {
                dir: [0.3, 0.8, 0.5],
                color: [1.0, 0.95, 0.9],
                intensity: 1.4,
                cast_shadow: true,
            }),
            ambient: AmbientLightV2 {
                color: [0.2, 0.25, 0.3],
                intensity: 0.4,
            },
            shadow_map_size: 512,
            environment: None,
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
        }
    }

    fn sample_mesh_draw() -> DrawMesh3DV2 {
        DrawMesh3DV2 {
            mesh: 0,
            transform: [
                [1.0, 0.0, 0.0, -0.5],
                [0.0, 0.9, -0.1, 0.25],
                [0.0, 0.1, 0.9, 0.75],
                [0.0, 0.0, 0.0, 1.0],
            ],
            material: PbrMaterialV2 {
                base_color: [0.8, 0.3, 0.1],
                metallic: 0.85,
                roughness: 0.25,
                emissive: [0.02, 0.0, 0.0],
                base_color_texture: None,
                metallic_roughness_texture: None,
                normal_map: None,
                normal_scale: 1.0,
            },
            opacity: 255,
            depth_test: true,
            velocity: None,
        }
    }

    #[test]
    fn mesh_and_lighting_round_trip_binary_and_rir() -> Result<(), IrError> {
        let program = ProgramV2 {
            header: header(16, 16),
            ops: vec![
                OpV2::Clear { rgb: [4, 5, 6] },
                OpV2::SetCamera(camera()),
                OpV2::SetLighting(sample_lighting()),
                OpV2::DrawMesh3D(sample_mesh_draw()),
            ],
        };
        program.validate()?;
        let bytes = encode_rbc_v2(&program)?;
        let decoded = decode_rbc_v2(&bytes)?;
        assert_eq!(decoded, program);
        let text = disasm_v2(&program);
        assert!(text.contains("set_lighting 1 "));
        assert!(text.contains("draw_mesh3d 0 "));
        let assembled = asm_v2(&text)?;
        assert_eq!(assembled, program);
        assert_eq!(disasm_v2(&assembled), text);
        // Ambient-only lighting round-trips too.
        let ambient_only = ProgramV2 {
            header: header(16, 16),
            ops: vec![
                OpV2::SetLighting(LightingV2 {
                    directional: None,
                    ambient: AmbientLightV2 {
                        color: [0.5, 0.5, 0.5],
                        intensity: 1.0,
                    },
                    shadow_map_size: 64,
                    environment: None,

                    point_lights: Vec::new(),

                    spot_lights: Vec::new(),
                }),
                OpV2::DrawMesh3D(sample_mesh_draw()),
            ],
        };
        ambient_only.validate()?;
        let bytes = encode_rbc_v2(&ambient_only)?;
        assert_eq!(decode_rbc_v2(&bytes)?, ambient_only);
        let text = disasm_v2(&ambient_only);
        assert!(text.contains("set_lighting 0 "));
        assert_eq!(asm_v2(&text)?, ambient_only);
        Ok(())
    }

    #[test]
    fn mesh_and_lighting_validation_rejects_loudly() {
        let mesh_before_light = ProgramV2 {
            header: header(8, 8),
            ops: vec![OpV2::DrawMesh3D(sample_mesh_draw())],
        };
        assert!(matches!(
            mesh_before_light.validate(),
            Err(IrError::InvalidOpV2 { op_index: 0, .. })
        ));
        let mut bad_roughness = sample_mesh_draw();
        bad_roughness.material.roughness = 0.0;
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::SetLighting(sample_lighting()),
                OpV2::DrawMesh3D(bad_roughness),
            ],
        };
        assert!(matches!(
            program.validate(),
            Err(IrError::InvalidOpV2 { op_index: 1, .. })
        ));
        let mut bad_matrix = sample_mesh_draw();
        bad_matrix.transform[3][3] = 2.0;
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::SetLighting(sample_lighting()),
                OpV2::DrawMesh3D(bad_matrix),
            ],
        };
        assert!(matches!(
            program.validate(),
            Err(IrError::InvalidOpV2 { op_index: 1, .. })
        ));
        let mut singular = sample_mesh_draw();
        singular.transform[0][0] = 0.0;
        singular.transform[1][1] = 0.0;
        singular.transform[2][2] = 0.0;
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::SetLighting(sample_lighting()),
                OpV2::DrawMesh3D(singular),
            ],
        };
        assert!(matches!(
            program.validate(),
            Err(IrError::InvalidOpV2 { op_index: 1, .. })
        ));
        let mut bad_shadow = sample_lighting();
        if let Some(dir) = bad_shadow.directional.as_mut() {
            dir.dir = [0.0, 0.0, 0.0];
        }
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![OpV2::SetLighting(bad_shadow)],
        };
        assert!(matches!(
            program.validate(),
            Err(IrError::InvalidOpV2 { op_index: 0, .. })
        ));
        let mut bad_size = sample_lighting();
        bad_size.shadow_map_size = 4;
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![OpV2::SetLighting(bad_size)],
        };
        assert!(matches!(
            program.validate(),
            Err(IrError::InvalidOpV2 { op_index: 0, .. })
        ));
        // Missing mesh reference is rejected by validate_references.
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::SetLighting(sample_lighting()),
                OpV2::DrawMesh3D(sample_mesh_draw()),
            ],
        };
        assert!(matches!(
            program.validate_references(&ResourcePoolV2::default()),
            Err(IrError::InvalidOpV2 { op_index: 1, .. })
        ));
    }
    const TEST_CAMERA_SHADER: &str = r#"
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
    let dims = vec2<i32>(uniforms.resolution);
    let px = clamp(vec2<i32>(floor(pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let base = textureLoad(t_color, px, 0);
    return vec4<f32>(base.rgb * uniforms.params[0].x, base.a);
}
"#;

    const TEST_SCENE3D_SHADER: &str = r#"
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
    let r = length(uv);
    let p = uniforms.view_proj * vec4<f32>(world_pos, 1.0);
    return vec4<f32>(uniforms.params[0].rgb, r + view_z + seed + p.w * 0.0);
}
"#;

    fn sample_custom3d(shader: u32) -> DrawCustom3DV2 {
        DrawCustom3DV2 {
            shader,
            instances: 64,
            seed: 0x1234_5678_9abc_def0,
            bounds_min: [-2.0, -1.0, -2.0],
            bounds_max: [2.0, 1.0, 2.0],
            size_world: 0.25,
            speed: 0.4,
            params: [
                [0.5, 0.5, 0.5, 1.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0; 4],
                [0.0; 4],
            ],
            depth_test: true,
        }
    }

    #[test]
    fn shader_pool_validates_camera_and_scene3d_contracts() -> Result<(), IrError> {
        let camera = ShaderV2::new(0, ShaderStageV2::Camera, TEST_CAMERA_SHADER.to_string())?;
        let scene = ShaderV2::new(1, ShaderStageV2::Scene3D, TEST_SCENE3D_SHADER.to_string())?;
        let pool = ResourcePoolV2 {
            shaders: vec![camera, scene],
            ..ResourcePoolV2::default()
        };
        pool.validate()?;
        // Content-addressed ID changes when source or stage changes.
        let same = ShaderV2::new(1, ShaderStageV2::Scene3D, TEST_SCENE3D_SHADER.to_string())?;
        assert_eq!(same.sha256, pool.shaders[1].sha256);
        let wrong_stage = ShaderV2::new(1, ShaderStageV2::Camera, TEST_SCENE3D_SHADER.to_string());
        assert!(wrong_stage.is_err());
        Ok(())
    }

    #[test]
    fn shader_pool_rejects_bad_sources_loudly() {
        // Syntax error.
        assert!(ShaderV2::new(0, ShaderStageV2::Camera, "fn broken( {".to_string()).is_err());
        // Missing fs_main.
        let missing_entry = r#"
@group(0) @binding(0) var<uniform> uniforms: vec4<f32>;
@fragment
fn other(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return pos; }
"#;
        assert!(ShaderV2::new(0, ShaderStageV2::Camera, missing_entry.to_string()).is_err());
        // Missing fs_main but valid fragment entry point name mismatch.
        let no_entry = "const X: f32 = 1.0;";
        assert!(ShaderV2::new(0, ShaderStageV2::Camera, no_entry.to_string()).is_err());
        // Wrong binding count (camera shader missing t_velocity / s_input).
        let wrong_bindings = r#"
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
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(t_color, vec2<i32>(0), 0);
}
"#;
        assert!(ShaderV2::new(0, ShaderStageV2::Camera, wrong_bindings.to_string()).is_err());
        // Oversized shader.
        let oversized = "a".repeat(MAX_SHADER_SOURCE_BYTES + 1);
        assert!(ShaderV2::new(0, ShaderStageV2::Camera, oversized).is_err());
        // Storage buffer capability is rejected.
        let storage = r#"
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(data[0]);
}
"#;
        assert!(ShaderV2::new(0, ShaderStageV2::Camera, storage.to_string()).is_err());
        // Wrong stage shader rejected at reference validation.
        let camera = match ShaderV2::new(0, ShaderStageV2::Camera, TEST_CAMERA_SHADER.to_string()) {
            Ok(shader) => shader,
            Err(_) => return,
        };
        let pool = ResourcePoolV2 {
            shaders: vec![camera],
            ..ResourcePoolV2::default()
        };
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::SetLighting(sample_lighting()),
                OpV2::DrawCustom3D(sample_custom3d(0)),
            ],
        };
        assert!(matches!(
            program.validate_references(&pool),
            Err(IrError::InvalidOpV2 { op_index: 1, .. })
        ));
        // PostOp custom_shader requires a camera-stage shader.
        let scene = match ShaderV2::new(0, ShaderStageV2::Scene3D, TEST_SCENE3D_SHADER.to_string())
        {
            Ok(shader) => shader,
            Err(_) => return,
        };
        let scene_pool = ResourcePoolV2 {
            shaders: vec![scene],
            ..ResourcePoolV2::default()
        };
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::BeginShutter {
                    samples: 1,
                    background: [0, 0, 0],
                },
                OpV2::EndShutterSample,
                OpV2::PostOp(PostOpV2::CustomShader {
                    shader_id: 0,
                    params: [[0.0; 4]; 4],
                }),
            ],
        };
        assert!(matches!(
            program.validate_references(&scene_pool),
            Err(IrError::InvalidOpV2 { op_index: 2, .. })
        ));
    }

    #[test]
    fn draw_custom3d_and_custom_shader_round_trip_rbc_and_rir() -> Result<(), IrError> {
        let camera = ShaderV2::new(0, ShaderStageV2::Camera, TEST_CAMERA_SHADER.to_string())?;
        let scene = ShaderV2::new(1, ShaderStageV2::Scene3D, TEST_SCENE3D_SHADER.to_string())?;
        let pool = ResourcePoolV2 {
            shaders: vec![camera, scene],
            ..ResourcePoolV2::default()
        };
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::BeginShutter {
                    samples: 1,
                    background: [10, 20, 30],
                },
                OpV2::SetLighting(sample_lighting()),
                OpV2::DrawCustom3D(sample_custom3d(1)),
                OpV2::EndShutterSample,
                OpV2::PostOp(PostOpV2::CustomShader {
                    shader_id: 0,
                    params: [
                        [0.25, 0.5, 0.75, 1.0],
                        [2.0, 0.0, 0.0, 0.0],
                        [0.0; 4],
                        [0.0; 4],
                    ],
                }),
            ],
        };
        program.validate_references(&pool)?;
        let bytes = encode_rbc_v2(&program)?;
        let decoded = decode_rbc_v2(&bytes)?;
        assert_eq!(decoded, program);
        let text = disasm_v2(&program);
        assert!(text.contains("draw_custom3d 1 64 "), "{text}");
        assert!(text.contains("postop custom_shader 0 "), "{text}");
        let asm = asm_v2(&text)?;
        assert_eq!(asm, program);
        // Invalid draw_custom3d params are rejected.
        let mut bad = sample_custom3d(1);
        bad.instances = 0;
        let bad_program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::SetLighting(sample_lighting()),
                OpV2::DrawCustom3D(bad),
            ],
        };
        assert!(bad_program.validate_references(&pool).is_err());
        Ok(())
    }

    #[test]
    fn wave_a_ops_round_trip_binary_and_rir() -> Result<(), IrError> {
        let path = crate::path::PathV2::new(
            0,
            vec![crate::path::PathSubpathV2 {
                points: vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]],
                closed: true,
            }],
        )
        .map_err(|error| IrError::InvalidResourceV2 {
            message: error.message,
        })?;
        let mesh = MeshV2::new(
            0,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![0, 1, 2],
            Vec::new(),
            Vec::new(),
        )?;
        let lut = Lut3DV2::new(
            0,
            2,
            [0.0; 3],
            [1.0; 3],
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
        )?;
        let hue_curve = HueCurveLutV2::new(0, 2, vec![[1.0, 0.0], [1.0, 0.0]])?;
        let pool = ResourcePoolV2 {
            paths: vec![path],
            meshes: vec![mesh],
            luts: vec![lut],
            hue_curves: vec![hue_curve],
            ..ResourcePoolV2::default()
        };
        let mut lighting = sample_lighting();
        lighting.point_lights.push(PointLightV2 {
            pos: [1.0, 2.0, 3.0],
            color: [1.0, 0.8, 0.6],
            intensity: 2.5,
            range: 12.0,
        });
        lighting.spot_lights.push(SpotLightV2 {
            pos: [-1.0, 4.0, 2.0],
            target: [0.0, 0.0, 0.0],
            color: [0.3, 0.6, 1.0],
            intensity: 3.5,
            range: 18.0,
            inner_angle_deg: 15.0,
            outer_angle_deg: 35.0,
        });
        let mut mesh = sample_mesh_draw();
        mesh.velocity = Some([2.5, -1.25]);
        let program = ProgramV2 {
            header: header(16, 16),
            ops: vec![
                OpV2::SetCamera(camera()),
                OpV2::SetLighting(lighting),
                OpV2::DrawMesh3D(mesh),
                OpV2::DrawPath(crate::path::DrawPathV2 {
                    path: 0,
                    fill: Some([200, 100, 50, 255]),
                    stroke: Some([250, 240, 230, 200]),
                    stroke_width: 1.5,
                    join: crate::path::LineJoin::Round,
                    cap: crate::path::LineCap::Square,
                    dash: vec![3.0, 1.5],
                    dash_offset: 0.75,
                    trim_start: 0.1,
                    trim_end: 0.9,
                    opacity: 220,
                }),
                OpV2::SetWorkingSpace {
                    space: WorkingSpace::AcesCg,
                },
                OpV2::PostOp(PostOpV2::Lut3D {
                    lut_id: 0,
                    strength: 0.8,
                    interpolation: LutInterpolation::Tetrahedral,
                }),
                OpV2::PostOp(PostOpV2::HueCurves { lut_id: 0 }),
                OpV2::PostOp(PostOpV2::HslQualifier {
                    hue_center_deg: 210.0,
                    hue_range_deg: 60.0,
                    sat_min: 0.2,
                    sat_max: 1.0,
                    luma_min: 0.1,
                    luma_max: 0.9,
                    softness: 0.25,
                    matte_mode: QualifierMatteMode::LumaInverted,
                }),
                OpV2::SetWorkingSpace {
                    space: WorkingSpace::LinearRec709,
                },
            ],
        };
        // Reference validation only concerns DrawPath's path slot; pool paths validates.
        let check_pool = pool.clone();
        check_pool.validate()?;
        program.validate_references(&check_pool)?;
        let bytes = encode_rbc_v2(&program)?;
        let decoded = decode_rbc_v2(&bytes)?;
        assert_eq!(decoded, program);
        let text = disasm_v2(&program);
        assert!(text.contains("draw_path 0 "), "{text}");
        assert!(text.contains("working_space acescg"));
        assert!(text.contains("postop lut3d 0 0.8 tetrahedral"));
        assert!(text.contains("postop hue_curves 0"));
        assert!(text.contains("postop hsl_qualifier "));
        assert!(text.contains("velocity 2.5 -1.25"));
        assert_eq!(asm_v2(&text)?, program);
        Ok(())
    }

    #[test]
    fn wave_a_validation_rejects_bad_local_lights_paths_and_qualifiers() {
        let mut lighting = sample_lighting();
        lighting.point_lights.push(PointLightV2 {
            pos: [0.0, 0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 0.0,
        });
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::SetLighting(lighting),
                OpV2::DrawMesh3D(sample_mesh_draw()),
            ],
        };
        assert!(matches!(
            program.validate(),
            Err(IrError::InvalidOpV2 { op_index: 0, .. })
        ));
        let mut spot_lighting = sample_lighting();
        spot_lighting.spot_lights.push(SpotLightV2 {
            pos: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 5.0,
            inner_angle_deg: 10.0,
            outer_angle_deg: 20.0,
        });
        let program = ProgramV2 {
            header: header(8, 8),
            ops: vec![
                OpV2::SetLighting(spot_lighting),
                OpV2::DrawMesh3D(sample_mesh_draw()),
            ],
        };
        assert!(program.validate().is_err());
        let bad_path = ProgramV2 {
            header: header(8, 8),
            ops: vec![OpV2::DrawPath(crate::path::DrawPathV2 {
                path: 0,
                fill: Some([255, 255, 255, 255]),
                stroke: None,
                stroke_width: 0.0,
                join: crate::path::LineJoin::Miter,
                cap: crate::path::LineCap::Butt,
                dash: vec![2.0],
                dash_offset: 0.0,
                trim_start: 0.9,
                trim_end: 0.2,
                opacity: 255,
            })],
        };
        assert!(bad_path.validate().is_err());
        let bad_qualifier = ProgramV2 {
            header: header(8, 8),
            ops: vec![OpV2::PostOp(PostOpV2::HslQualifier {
                hue_center_deg: 0.0,
                hue_range_deg: 30.0,
                sat_min: 0.8,
                sat_max: 0.2,
                luma_min: 0.0,
                luma_max: 1.0,
                softness: 0.0,
                matte_mode: QualifierMatteMode::Alpha,
            })],
        };
        assert!(bad_qualifier.validate().is_err());
    }

    #[test]
    fn lens_distortion_and_turbulent_displace_round_trip_binary_and_text() -> Result<(), IrError> {
        let lens = PostOpV2::LensDistortion {
            k1: 0.12,
            k2: -0.03,
            cos4_vignette: 0.55,
            fov_deg: 42.0,
        };
        let turbulent = PostOpV2::TurbulentDisplace {
            seed: 20_261_227,
            frequency: 3.5,
            octaves: 4,
            persistence: 0.5,
            amplitude_px: 12.0,
            speed: 0.75,
        };
        let program = ProgramV2 {
            header: header(16, 16),
            ops: vec![
                OpV2::BeginShutter {
                    samples: 1,
                    background: [0, 0, 0],
                },
                OpV2::SetCamera(camera()),
                OpV2::EndShutterSample,
                OpV2::PostOp(lens),
                OpV2::PostOp(turbulent),
            ],
        };
        program.validate()?;
        let bytes = encode_rbc_v2(&program)?;
        let decoded = decode_rbc_v2(&bytes)?;
        assert_eq!(decoded, program);
        let text = disasm_v2(&decoded);
        assert!(
            text.contains("postop lens_distortion 0.12 -0.03 0.55 42.0"),
            "{text}"
        );
        assert!(
            text.contains("postop turbulent_displace 20261227 3.5 4 0.5 12.0 0.75"),
            "{text}"
        );
        let assembled = asm_v2(&text)?;
        assert_eq!(assembled, program);
        assert_eq!(encode_rbc_v2(&assembled)?, bytes);
        Ok(())
    }

    #[test]
    fn lens_distortion_and_turbulent_displace_validation_rejects_bad_values() {
        let validate_post = |post: PostOpV2| {
            ProgramV2 {
                header: header(8, 8),
                ops: vec![OpV2::PostOp(post)],
            }
            .validate()
        };
        for post in [
            PostOpV2::LensDistortion {
                k1: 1.5,
                k2: 0.0,
                cos4_vignette: 0.0,
                fov_deg: 45.0,
            },
            PostOpV2::LensDistortion {
                k1: 0.0,
                k2: -1.01,
                cos4_vignette: 0.0,
                fov_deg: 45.0,
            },
            PostOpV2::LensDistortion {
                k1: f64::NAN,
                k2: 0.0,
                cos4_vignette: 0.0,
                fov_deg: 45.0,
            },
            PostOpV2::LensDistortion {
                k1: 0.0,
                k2: 0.0,
                cos4_vignette: -0.01,
                fov_deg: 45.0,
            },
            PostOpV2::LensDistortion {
                k1: 0.0,
                k2: 0.0,
                cos4_vignette: 1.01,
                fov_deg: 45.0,
            },
            PostOpV2::LensDistortion {
                k1: 0.0,
                k2: 0.0,
                cos4_vignette: 0.0,
                fov_deg: 0.0,
            },
            PostOpV2::LensDistortion {
                k1: 0.0,
                k2: 0.0,
                cos4_vignette: 0.0,
                fov_deg: 180.0,
            },
            PostOpV2::LensDistortion {
                k1: 0.0,
                k2: 0.0,
                cos4_vignette: f64::INFINITY,
                fov_deg: 45.0,
            },
        ] {
            assert!(
                validate_post(post.clone()).is_err(),
                "invalid lens distortion must be rejected: {post:?}"
            );
        }
        for post in [
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: 0.0,
                octaves: 3,
                persistence: 0.5,
                amplitude_px: 12.0,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: -1.0,
                octaves: 3,
                persistence: 0.5,
                amplitude_px: 12.0,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: f64::NAN,
                octaves: 3,
                persistence: 0.5,
                amplitude_px: 12.0,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: 1025.0,
                octaves: 3,
                persistence: 0.5,
                amplitude_px: 12.0,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: 2.0,
                octaves: 0,
                persistence: 0.5,
                amplitude_px: 12.0,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: 2.0,
                octaves: 9,
                persistence: 0.5,
                amplitude_px: 12.0,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: 2.0,
                octaves: 3,
                persistence: 1.1,
                amplitude_px: 12.0,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: 2.0,
                octaves: 3,
                persistence: -0.1,
                amplitude_px: 12.0,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: 2.0,
                octaves: 3,
                persistence: 0.5,
                amplitude_px: -1.0,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: 2.0,
                octaves: 3,
                persistence: 0.5,
                amplitude_px: f64::INFINITY,
                speed: 0.0,
            },
            PostOpV2::TurbulentDisplace {
                seed: 7,
                frequency: 2.0,
                octaves: 3,
                persistence: 0.5,
                amplitude_px: 12.0,
                speed: f64::INFINITY,
            },
        ] {
            assert!(
                validate_post(post.clone()).is_err(),
                "invalid turbulent displace must be rejected: {post:?}"
            );
        }
        let prefix = "rastr-ir 2\nframe 0\nrate 30/1\nsize 8x8\n";
        for bad in [
            "postop lens_distortion 0.1 0.2 0.3",
            "postop lens_distortion nan 0 0 45",
            "postop turbulent_displace -1 2.0 2 0.5 4 0",
            "postop turbulent_displace 1 2.0 0 0.5 4 0",
            "postop turbulent_displace 1 2.0 2 0.5 4",
            "postop unknown_post_op 1",
        ] {
            let text = format!("{prefix}{bad}\n");
            assert!(
                asm_v2(&text).is_err(),
                "malformed postop asm must be rejected: {bad}"
            );
        }
    }

    fn sample_instance_buffer(id: u32) -> Result<InstanceBufferV2, IrError> {
        let mut transform = [
            [1.0_f64, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        transform[0][3] = 2.0;
        InstanceBufferV2::new(
            id,
            vec![
                MeshInstanceV2 {
                    transform,
                    tint: [1.0, 0.8, 0.5, 1.0],
                },
                MeshInstanceV2 {
                    transform: [
                        [0.5, 0.0, 0.0, -1.0],
                        [0.0, 0.5, 0.0, 0.0],
                        [0.0, 0.0, 0.5, 3.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    tint: [2.0, 0.25, 1.0, 0.5],
                },
            ],
        )
    }

    fn sample_instanced_draw() -> DrawMesh3DInstancedV2 {
        DrawMesh3DInstancedV2 {
            mesh: 0,
            instances: 0,
            material: sample_mesh_draw().material,
            opacity: 255,
            depth_test: true,
            velocity: Some([1.5, -2.5]),
        }
    }

    #[test]
    fn instance_buffer_rejects_invalid_records_and_content_drift() -> Result<(), IrError> {
        let buffer = sample_instance_buffer(0)?;
        buffer.validate()?;
        let mut empty = buffer.clone();
        empty.instances.clear();
        assert!(empty.validate().is_err());
        let mut non_finite = buffer.clone();
        non_finite.instances[0].tint[1] = f64::NAN;
        assert!(non_finite.validate().is_err());
        let mut negative_tint = buffer.clone();
        negative_tint.instances[0].tint[0] = -0.1;
        assert!(negative_tint.validate().is_err());
        let mut alpha_range = buffer.clone();
        alpha_range.instances[0].tint[3] = 1.5;
        assert!(alpha_range.validate().is_err());
        let mut bad_bottom = buffer.clone();
        bad_bottom.instances[0].transform[3][0] = 1.0;
        assert!(bad_bottom.validate().is_err());
        let mut singular = buffer.clone();
        singular.instances[0].transform[0][0] = 0.0;
        assert!(singular.validate().is_err());
        let mut drifted = buffer;
        drifted.instances[0].tint[2] = 0.75;
        assert!(drifted.validate().is_err());
        Ok(())
    }

    #[test]
    fn draw_mesh3d_instanced_round_trips_binary_and_text() -> Result<(), IrError> {
        let buffer = sample_instance_buffer(0)?;
        let pool = ResourcePoolV2 {
            instances: vec![buffer],
            ..ResourcePoolV2::default()
        };
        pool.validate()?;
        let program = ProgramV2 {
            header: header(16, 16),
            ops: vec![
                OpV2::Clear { rgb: [0, 0, 0] },
                OpV2::SetLighting(LightingV2 {
                    directional: Some(DirectionalLightV2 {
                        dir: [0.4, 1.0, 0.3],
                        color: [1.0, 1.0, 1.0],
                        intensity: 2.0,
                        cast_shadow: false,
                    }),
                    ambient: AmbientLightV2 {
                        color: [0.2, 0.2, 0.2],
                        intensity: 0.5,
                    },
                    environment: None,
                    shadow_map_size: DEFAULT_SHADOW_MAP_SIZE,
                    point_lights: Vec::new(),
                    spot_lights: Vec::new(),
                }),
                OpV2::DrawMesh3DInstanced(sample_instanced_draw()),
                OpV2::PostOp(PostOpV2::HdrBloom {
                    threshold: 1.5,
                    intensity: 0.75,
                    radius: 6.0,
                }),
            ],
        };
        program.validate()?;
        let bytes = encode_rbc_v2(&program)?;
        let decoded = decode_rbc_v2(&bytes)?;
        assert_eq!(decoded, program);
        let text = disasm_v2(&program);
        let assembled = asm_v2(&text)?;
        assert_eq!(assembled, program);
        assert!(text.contains("draw_mesh3d_instanced 0 0"));
        assert!(text.contains("postop hdr_bloom 1.5 0.75 6.0"));
        // Missing references are rejected.
        let mut missing_instances = program.clone();
        missing_instances.ops[2] = OpV2::DrawMesh3DInstanced(DrawMesh3DInstancedV2 {
            instances: 9,
            ..sample_instanced_draw()
        });
        let empty_pool = ResourcePoolV2::default();
        assert!(missing_instances.validate_references(&empty_pool).is_err());
        assert!(program.validate_references(&pool).is_err());
        Ok(())
    }

    #[test]
    fn hdr_bloom_validation_rejects_sdr_threshold_and_out_of_range() {
        let mut program = ProgramV2 {
            header: header(8, 8),
            ops: vec![OpV2::PostOp(PostOpV2::HdrBloom {
                threshold: 1.2,
                intensity: 0.5,
                radius: 4.0,
            })],
        };
        assert!(program.validate().is_ok());
        for bad in [
            PostOpV2::HdrBloom {
                threshold: 1.0,
                intensity: 0.5,
                radius: 4.0,
            },
            PostOpV2::HdrBloom {
                threshold: 0.5,
                intensity: 0.5,
                radius: 4.0,
            },
            PostOpV2::HdrBloom {
                threshold: 65.0,
                intensity: 0.5,
                radius: 4.0,
            },
            PostOpV2::HdrBloom {
                threshold: 1.5,
                intensity: -0.1,
                radius: 4.0,
            },
            PostOpV2::HdrBloom {
                threshold: 1.5,
                intensity: 0.5,
                radius: 0.0,
            },
            PostOpV2::HdrBloom {
                threshold: 1.5,
                intensity: 0.5,
                radius: 65.0,
            },
            PostOpV2::HdrBloom {
                threshold: f64::NAN,
                intensity: 0.5,
                radius: 4.0,
            },
        ] {
            program.ops = vec![OpV2::PostOp(bad.clone())];
            assert!(
                program.validate().is_err(),
                "invalid hdr_bloom must be rejected: {bad:?}"
            );
        }
        let prefix = "rastr-ir 2\nframe 0\nrate 30/1\nsize 8x8\n";
        for bad in [
            "postop hdr_bloom 1.2 0.5",
            "postop hdr_bloom 0.5 0.5 4.0",
            "postop hdr_bloom 1.2 0.5 0.0",
        ] {
            let text = format!("{prefix}{bad}\n");
            assert!(asm_v2(&text).is_err(), "bad asm must fail: {bad}");
        }
    }
}
