//! Content-addressed WGSL shader resources validated with `naga`.
//!
//! Two custom shader stages are supported:
//! - [`ShaderStageV2::Camera`]: a linear-HDR screen-space post pass exposing a
//!   3D-aware G-buffer (`t_color`, `t_depth`, `t_velocity`, `s_input`,
//!   `uniforms`).
//! - [`ShaderStageV2::Scene3D`]: a depth-tested instanced 3D pass sharing the
//!   camera `view_proj`, `Depth32Float` Z-buffer, lights, and shadow map with
//!   `DrawMesh3D`.
//!
//! Sources are bounded UTF-8 WGSL text, validated for syntax, entry points,
//! disallowed capabilities, and exact binding contracts using pure-safe Rust
//! `naga` (zero `unsafe`).

use crate::IrError;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{ArraySize, Binding, Handle, ImageClass, ImageDimension, Module, ScalarKind, TypeInner};
use sha2::{Digest, Sha256};

/// Maximum accepted WGSL shader source size in bytes (64 KiB).
pub const MAX_SHADER_SOURCE_BYTES: usize = 65_536;

/// Stage contract for a user WGSL shader resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStageV2 {
    /// Linear-HDR post-process pass exposing `t_color`, `t_depth`,
    /// `t_velocity`, `s_input`, and `uniforms`.
    Camera,
    /// Depth-tested instanced 3D material pass sharing camera, lights, and
    /// shadow map with [`crate::v2::DrawMesh3DV2`].
    Scene3D,
}

impl ShaderStageV2 {
    /// Encodes the stage as its canonical byte.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Camera => 0,
            Self::Scene3D => 1,
        }
    }

    /// Decodes a canonical stage byte.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Camera),
            1 => Some(Self::Scene3D),
            _ => None,
        }
    }

    /// Returns the canonical `.rir`/YAML token.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Scene3D => "scene_3d",
        }
    }

    /// Parses the canonical token.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "camera" => Some(Self::Camera),
            "scene_3d" => Some(Self::Scene3D),
            _ => None,
        }
    }
}

/// A content-addressed WGSL shader resource in [`crate::v2::ResourcePoolV2`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderV2 {
    /// Pool slot index (must equal the position in `ResourcePoolV2.shaders`).
    pub id: u32,
    /// Shader stage contract.
    pub stage: ShaderStageV2,
    /// UTF-8 WGSL source text.
    pub source: String,
    /// SHA-256 content address over `[stage_byte] ++ source bytes`.
    pub sha256: [u8; 32],
}

impl ShaderV2 {
    /// Constructs a validated shader resource, computing its SHA-256 content
    /// address.
    pub fn new(id: u32, stage: ShaderStageV2, source: String) -> Result<Self, IrError> {
        let digest = shader_hash(stage, source.as_bytes());
        let shader = Self {
            id,
            stage,
            source,
            sha256: digest,
        };
        shader.validate()?;
        Ok(shader)
    }

    /// Validates source size, UTF-8 content, content address, and the full
    /// `naga` WGSL contract for the shader stage.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.source.is_empty() {
            return Err(IrError::InvalidResourceV2 {
                message: format!("shader {} has empty WGSL source", self.id),
            });
        }
        if self.source.len() > MAX_SHADER_SOURCE_BYTES {
            return Err(IrError::InvalidResourceV2 {
                message: format!(
                    "shader {} source is {} bytes, exceeding the {MAX_SHADER_SOURCE_BYTES}-byte limit",
                    self.id,
                    self.source.len()
                ),
            });
        }
        if self.source.contains('\0') {
            return Err(IrError::InvalidResourceV2 {
                message: format!("shader {} source contains a NUL byte", self.id),
            });
        }
        let digest = shader_hash(self.stage, self.source.as_bytes());
        if digest != self.sha256 {
            return Err(IrError::InvalidResourceV2 {
                message: format!("shader {} SHA-256 content address mismatch", self.id),
            });
        }
        validate_wgsl(self.stage, &self.source).map_err(|message| IrError::InvalidResourceV2 {
            message: format!("shader {} ({}): {message}", self.id, self.stage.token()),
        })
    }
}

fn shader_hash(stage: ShaderStageV2, source: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([stage.to_u8()]);
    hasher.update(source);
    hasher.finalize().into()
}

#[derive(Clone, Copy)]
enum FieldKind {
    F32,
    U32,
    Vec2F,
    Vec3F,
    Vec4F,
    Vec4U32,
    Mat4F,
    Array4Vec4F,
}

fn type_inner(module: &Module, ty: Handle<naga::Type>) -> Option<&TypeInner> {
    module.types.get_handle(ty).ok().map(|t| &t.inner)
}

fn is_float(scalar: naga::Scalar) -> bool {
    scalar.kind == ScalarKind::Float && scalar.width == 4
}

fn is_uint(scalar: naga::Scalar) -> bool {
    scalar.kind == ScalarKind::Uint && scalar.width == 4
}

fn field_kind_matches(module: &Module, ty: Handle<naga::Type>, expected: FieldKind) -> bool {
    let Some(inner) = type_inner(module, ty) else {
        return false;
    };
    match (expected, inner) {
        (FieldKind::F32, TypeInner::Scalar(scalar)) => is_float(*scalar),
        (FieldKind::U32, TypeInner::Scalar(scalar)) => is_uint(*scalar),
        (FieldKind::Vec2F, TypeInner::Vector { size, scalar }) => {
            *size == naga::VectorSize::Bi && is_float(*scalar)
        }
        (FieldKind::Vec3F, TypeInner::Vector { size, scalar }) => {
            *size == naga::VectorSize::Tri && is_float(*scalar)
        }
        (FieldKind::Vec4F, TypeInner::Vector { size, scalar }) => {
            *size == naga::VectorSize::Quad && is_float(*scalar)
        }
        (FieldKind::Vec4U32, TypeInner::Vector { size, scalar }) => {
            *size == naga::VectorSize::Quad && is_uint(*scalar)
        }
        (
            FieldKind::Mat4F,
            TypeInner::Matrix {
                columns,
                rows,
                scalar,
            },
        ) => {
            *columns == naga::VectorSize::Quad
                && *rows == naga::VectorSize::Quad
                && is_float(*scalar)
        }
        (
            FieldKind::Array4Vec4F,
            TypeInner::Array {
                base, size, stride, ..
            },
        ) => {
            let Some(inner) = type_inner(module, *base) else {
                return false;
            };
            let element_is_vec4 = matches!(
                inner,
                TypeInner::Vector { size, scalar }
                    if *size == naga::VectorSize::Quad && is_float(*scalar)
            );
            matches!(size, ArraySize::Constant(count) if count.get() == 4)
                && element_is_vec4
                && *stride == 16
        }
        _ => false,
    }
}

fn check_uniform_struct(
    module: &Module,
    ty: Handle<naga::Type>,
    expected: &[(&str, FieldKind)],
    stage: ShaderStageV2,
) -> Result<(), String> {
    let Some(inner) = type_inner(module, ty) else {
        return Err("uniform binding 0 type handle is missing".to_string());
    };
    let TypeInner::Struct { members, .. } = inner else {
        return Err(format!(
            "binding 0 must be a uniform struct, found non-struct type for stage {}",
            stage.token()
        ));
    };
    if members.len() != expected.len() {
        return Err(format!(
            "binding 0 uniforms struct has {} fields, expected {} ({})",
            members.len(),
            expected.len(),
            expected
                .iter()
                .map(|(name, _)| *name)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    for (index, (member, (expected_name, expected_kind))) in
        members.iter().zip(expected.iter()).enumerate()
    {
        let actual_name = member.name.as_deref().unwrap_or("<unnamed>");
        if actual_name != *expected_name {
            return Err(format!(
                "binding 0 uniforms field {index} is named `{actual_name}`, expected `{expected_name}`"
            ));
        }
        if !field_kind_matches(module, member.ty, *expected_kind) {
            return Err(format!(
                "binding 0 uniforms field `{expected_name}` has the wrong WGSL type/layout"
            ));
        }
    }
    Ok(())
}

fn check_texture(
    module: &Module,
    var: &naga::GlobalVariable,
    expected_depth: bool,
    stage: ShaderStageV2,
    binding_number: u32,
) -> Result<(), String> {
    let Some(inner) = type_inner(module, var.ty) else {
        return Err(format!(
            "binding {binding_number} type handle is missing for stage {}",
            stage.token()
        ));
    };
    let TypeInner::Image {
        dim,
        arrayed,
        class,
    } = inner
    else {
        return Err(format!(
            "binding {binding_number} must be a texture_2d for stage {}",
            stage.token()
        ));
    };
    if *dim != ImageDimension::D2 || *arrayed {
        return Err(format!(
            "binding {binding_number} must be a non-arrayed 2D texture for stage {}",
            stage.token()
        ));
    }
    if expected_depth {
        if !matches!(*class, ImageClass::Depth { multi: false }) {
            return Err(format!(
                "binding {binding_number} must be a `texture_depth_2d` (Depth32Float shadow map) for stage {}",
                stage.token()
            ));
        }
    } else if !matches!(
        *class,
        ImageClass::Sampled {
            kind: ScalarKind::Float,
            multi: false,
        }
    ) {
        return Err(format!(
            "binding {binding_number} must be a sampled `texture_2d<f32>` for stage {}",
            stage.token()
        ));
    }
    Ok(())
}

fn check_sampler(
    module: &Module,
    var: &naga::GlobalVariable,
    expected_comparison: bool,
    stage: ShaderStageV2,
    binding_number: u32,
) -> Result<(), String> {
    let Some(inner) = type_inner(module, var.ty) else {
        return Err(format!(
            "binding {binding_number} type handle is missing for stage {}",
            stage.token()
        ));
    };
    match inner {
        TypeInner::Sampler { comparison } if *comparison == expected_comparison => Ok(()),
        TypeInner::Sampler { .. } => Err(format!(
            "binding {binding_number} sampler must be {} for stage {}",
            if expected_comparison {
                "`sampler_comparison`"
            } else {
                "`sampler`"
            },
            stage.token()
        )),
        _ => Err(format!(
            "binding {binding_number} must be a sampler for stage {}",
            stage.token()
        )),
    }
}

struct BindingSpec<'a> {
    binding: u32,
    name: &'a str,
    is_uniform: bool,
    is_sampler: bool,
    comparison: bool,
    expected_depth: bool,
}

const CAMERA_FIELDS: &[(&str, FieldKind)] = &[
    ("resolution", FieldKind::Vec2F),
    ("frame_index", FieldKind::U32),
    ("fps", FieldKind::F32),
    ("cam_pos", FieldKind::Vec3F),
    ("fov_deg", FieldKind::F32),
    ("near", FieldKind::F32),
    ("far", FieldKind::F32),
    ("params", FieldKind::Array4Vec4F),
];

const CAMERA_BINDINGS: &[BindingSpec<'static>] = &[
    BindingSpec {
        binding: 0,
        name: "uniforms",
        is_uniform: true,
        is_sampler: false,
        comparison: false,
        expected_depth: false,
    },
    BindingSpec {
        binding: 1,
        name: "t_color",
        is_uniform: false,
        is_sampler: false,
        comparison: false,
        expected_depth: false,
    },
    BindingSpec {
        binding: 2,
        name: "t_depth",
        is_uniform: false,
        is_sampler: false,
        comparison: false,
        expected_depth: false,
    },
    BindingSpec {
        binding: 3,
        name: "t_velocity",
        is_uniform: false,
        is_sampler: false,
        comparison: false,
        expected_depth: false,
    },
    BindingSpec {
        binding: 4,
        name: "s_input",
        is_uniform: false,
        is_sampler: true,
        comparison: false,
        expected_depth: false,
    },
];

const SCENE3D_FIELDS: &[(&str, FieldKind)] = &[
    ("view_proj", FieldKind::Mat4F),
    ("camera_pos", FieldKind::Vec4F),
    ("resolution", FieldKind::Vec4F),
    ("planes", FieldKind::Vec4F),
    ("bounds_min", FieldKind::Vec4F),
    ("bounds_max", FieldKind::Vec4F),
    ("seed", FieldKind::Vec4U32),
    ("ambient", FieldKind::Vec4F),
    ("dir_dir", FieldKind::Vec4F),
    ("dir_color", FieldKind::Vec4F),
    ("basis_right", FieldKind::Vec4F),
    ("basis_up", FieldKind::Vec4F),
    ("basis_fwd", FieldKind::Vec4F),
    ("shadow_bounds", FieldKind::Vec4F),
    ("cam_right", FieldKind::Vec4F),
    ("cam_up", FieldKind::Vec4F),
    ("params", FieldKind::Array4Vec4F),
];

const SCENE3D_BINDINGS: &[BindingSpec<'static>] = &[
    BindingSpec {
        binding: 0,
        name: "uniforms",
        is_uniform: true,
        is_sampler: false,
        comparison: false,
        expected_depth: false,
    },
    BindingSpec {
        binding: 1,
        name: "t_shadow",
        is_uniform: false,
        is_sampler: false,
        comparison: false,
        expected_depth: true,
    },
    BindingSpec {
        binding: 2,
        name: "s_shadow",
        is_uniform: false,
        is_sampler: true,
        comparison: true,
        expected_depth: false,
    },
];

fn is_vec4_f32(module: &Module, ty: Handle<naga::Type>) -> bool {
    matches!(
        type_inner(module, ty),
        Some(TypeInner::Vector { size, scalar })
            if *size == naga::VectorSize::Quad && is_float(*scalar)
    )
}

fn is_vec3_f32(module: &Module, ty: Handle<naga::Type>) -> bool {
    matches!(
        type_inner(module, ty),
        Some(TypeInner::Vector { size, scalar })
            if *size == naga::VectorSize::Tri && is_float(*scalar)
    )
}

fn is_vec2_f32(module: &Module, ty: Handle<naga::Type>) -> bool {
    matches!(
        type_inner(module, ty),
        Some(TypeInner::Vector { size, scalar })
            if *size == naga::VectorSize::Bi && is_float(*scalar)
    )
}

fn is_f32(module: &Module, ty: Handle<naga::Type>) -> bool {
    matches!(
        type_inner(module, ty),
        Some(TypeInner::Scalar(scalar)) if is_float(*scalar)
    )
}

fn validate_fragment_output(module: &Module, ep: &naga::EntryPoint) -> Result<(), String> {
    let Some(result) = &ep.function.result else {
        return Err("`fs_main` must return `@location(0) vec4<f32>`".to_string());
    };
    match result.binding {
        Some(Binding::Location {
            location: 0,
            second_blend_source: false,
            ..
        }) if is_vec4_f32(module, result.ty) => Ok(()),
        None => {
            let TypeInner::Struct { members, .. } = &module.types[result.ty].inner else {
                return Err("`fs_main` must return `vec4<f32>` at `@location(0)`".to_string());
            };
            if members.len() != 1 {
                return Err(format!(
                    "`fs_main` return struct must have exactly 1 member at `@location(0)`, found {}",
                    members.len()
                ));
            }
            let member = &members[0];
            if !matches!(
                member.binding,
                Some(Binding::Location {
                    location: 0,
                    second_blend_source: false,
                    ..
                })
            ) || !is_vec4_f32(module, member.ty)
            {
                return Err(
                    "`fs_main` return struct member must be `@location(0) vec4<f32>`".to_string(),
                );
            }
            Ok(())
        }
        _ => Err("`fs_main` must return output at `@location(0)`".to_string()),
    }
}

fn validate_fragment_inputs(
    module: &Module,
    stage: ShaderStageV2,
    ep: &naga::EntryPoint,
) -> Result<(), String> {
    let mut locations: Vec<(u32, Handle<naga::Type>)> = Vec::new();
    let mut seen_position = false;
    for argument in &ep.function.arguments {
        match argument.binding {
            Some(Binding::BuiltIn(builtin)) => match builtin {
                naga::BuiltIn::Position { .. } => {
                    if seen_position {
                        return Err(
                            "`fs_main` declares `@builtin(position)` more than once".to_string()
                        );
                    }
                    if !is_vec4_f32(module, argument.ty) {
                        return Err(
                            "`fs_main` `@builtin(position)` must be `vec4<f32>`".to_string()
                        );
                    }
                    seen_position = true;
                }
                other => {
                    return Err(format!(
                        "`fs_main` uses unsupported builtin {other:?} for stage {}",
                        stage.token()
                    ));
                }
            },
            Some(Binding::Location { location, .. }) => {
                locations.push((location, argument.ty));
            }
            None => {
                return Err(format!(
                    "`fs_main` argument `{}` has no binding for stage {}",
                    argument.name.as_deref().unwrap_or("<unnamed>"),
                    stage.token()
                ));
            }
        }
    }
    match stage {
        ShaderStageV2::Camera => {
            if !locations.is_empty() {
                return Err(
                    "camera `fs_main` may only use `@builtin(position)` inputs (the vertex stage provides no varyings)"
                        .to_string(),
                );
            }
        }
        ShaderStageV2::Scene3D => {
            if seen_position {
                return Err(
                    "scene_3d `fs_main` must take only the 4 instanced particle `@location` inputs"
                        .to_string(),
                );
            }
            locations.sort_by_key(|(location, _)| *location);
            let expectations = [
                (
                    0_u32,
                    "vec2<f32>",
                    is_vec2_f32 as fn(&Module, Handle<naga::Type>) -> bool,
                ),
                (1, "vec3<f32>", is_vec3_f32),
                (2, "f32", is_f32),
                (3, "f32", is_f32),
            ];
            if locations.len() != expectations.len() {
                return Err(format!(
                    "scene_3d `fs_main` must declare exactly 4 `@location` inputs (0:uv vec2<f32>, 1:world_pos vec3<f32>, 2:view_z f32, 3:seed f32), found {}",
                    locations.len()
                ));
            }
            for ((location, ty), (expected_location, expected_type, predicate)) in
                locations.iter().zip(expectations.iter())
            {
                if *location != *expected_location || !predicate(module, *ty) {
                    return Err(format!(
                        "scene_3d `fs_main` `@location({location})` has wrong type; expected `@location({expected_location}) {expected_type}`"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn validate_wgsl(stage: ShaderStageV2, source: &str) -> Result<(), String> {
    if source.trim().is_empty() {
        return Err("WGSL source is empty".to_string());
    }
    let module = naga::front::wgsl::parse_str(source).map_err(|error| {
        let location = error.location(source);
        match location {
            Some(loc) => format!(
                "WGSL parse error at line {}:{}: {}",
                loc.line_number,
                loc.line_position,
                error.message()
            ),
            None => format!("WGSL parse error: {}", error.message()),
        }
    })?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator.validate_no_overrides(&module).map_err(|error| {
        let location = error.location(source);
        let inner = error.as_inner();
        match location {
            Some(loc) => format!(
                "WGSL validation error at line {}:{}: {inner}",
                loc.line_number, loc.line_position
            ),
            None => format!("WGSL validation error: {inner}"),
        }
    })?;

    if !module.overrides.is_empty() {
        return Err(
            "pipeline-overridable constants (`override`) are not allowed in custom shaders"
                .to_string(),
        );
    }

    let multiple_fs = module
        .entry_points
        .iter()
        .filter(|entry| entry.name == "fs_main" && entry.stage == naga::ShaderStage::Fragment)
        .count();
    if multiple_fs > 1 {
        return Err("shader defines `fs_main` more than once".to_string());
    }
    let fragment = module
        .entry_points
        .iter()
        .find(|entry| entry.name == "fs_main" && entry.stage == naga::ShaderStage::Fragment);
    let Some(fragment) = fragment else {
        let found = module
            .entry_points
            .iter()
            .map(|entry| format!("`{}` ({:?})", entry.name, entry.stage))
            .collect::<Vec<_>>();
        return Err(format!(
            "missing required fragment entry point `fs_main` for stage {} (found: {})",
            stage.token(),
            if found.is_empty() {
                "none".to_string()
            } else {
                found.join(", ")
            }
        ));
    };
    for entry_point in &module.entry_points {
        if entry_point.name != "fs_main" || entry_point.stage != naga::ShaderStage::Fragment {
            return Err(format!(
                "shader defines unsupported entry point `{}` ({:?}); only a fragment `fs_main` is allowed for stage {}",
                entry_point.name,
                entry_point.stage,
                stage.token()
            ));
        }
    }
    validate_fragment_output(&module, fragment)?;
    validate_fragment_inputs(&module, stage, fragment)?;

    let expected_bindings = match stage {
        ShaderStageV2::Camera => CAMERA_BINDINGS,
        ShaderStageV2::Scene3D => SCENE3D_BINDINGS,
    };
    let expected_fields = match stage {
        ShaderStageV2::Camera => CAMERA_FIELDS,
        ShaderStageV2::Scene3D => SCENE3D_FIELDS,
    };
    let mut bound: Vec<(u32, &naga::GlobalVariable, &BindingSpec<'_>)> = Vec::new();
    for (_, var) in module.global_variables.iter() {
        match &var.binding {
            Some(resource) => {
                if resource.group != 0 {
                    return Err(format!(
                        "resource `{}` uses bind group {}, but stage {} only permits group 0",
                        var.name.as_deref().unwrap_or("<unnamed>"),
                        resource.group,
                        stage.token()
                    ));
                }
                let binding_number = resource.binding;
                let Some(spec) = expected_bindings
                    .iter()
                    .find(|spec| spec.binding == binding_number)
                else {
                    return Err(format!(
                        "unexpected resource binding {} (wrong binding count); stage {} requires exactly bindings 0..={}",
                        binding_number,
                        stage.token(),
                        expected_bindings.len() - 1
                    ));
                };
                if bound
                    .iter()
                    .any(|(existing, _, _)| *existing == binding_number)
                {
                    return Err(format!(
                        "binding {binding_number} is declared more than once"
                    ));
                }
                let actual_name = var.name.as_deref().unwrap_or("<unnamed>");
                if actual_name != spec.name {
                    return Err(format!(
                        "binding {binding_number} is named `{actual_name}`, expected `{}` for stage {}",
                        spec.name,
                        stage.token()
                    ));
                }
                bound.push((binding_number, var, spec));
            }
            None => {
                let name = var.name.as_deref().unwrap_or("<unnamed>");
                match var.space {
                    naga::AddressSpace::Private => {}
                    naga::AddressSpace::Function => {}
                    naga::AddressSpace::Storage { .. } => {
                        return Err(format!(
                            "global `{name}` uses disallowed storage address space in stage {}; custom shaders may not declare storage buffers or storage textures",
                            stage.token()
                        ));
                    }
                    naga::AddressSpace::WorkGroup => {
                        return Err(format!(
                            "global `{name}` uses disallowed workgroup address space in stage {}",
                            stage.token()
                        ));
                    }
                    naga::AddressSpace::PushConstant => {
                        return Err(format!(
                            "global `{name}` uses disallowed push-constant address space in stage {}",
                            stage.token()
                        ));
                    }
                    other => {
                        return Err(format!(
                            "global `{name}` has unsupported address space {other:?} in stage {}",
                            stage.token()
                        ));
                    }
                }
            }
        }
    }
    for spec in expected_bindings {
        if !bound.iter().any(|(binding, _, _)| *binding == spec.binding) {
            return Err(format!(
                "missing required binding {} (`{}`) for stage {} (wrong binding count: found {} of {})",
                spec.binding,
                spec.name,
                stage.token(),
                bound.len(),
                expected_bindings.len()
            ));
        }
    }
    for (binding_number, var, spec) in bound {
        if spec.is_uniform {
            if var.space != naga::AddressSpace::Uniform {
                return Err(format!(
                    "binding {binding_number} must be a `var<uniform>` buffer"
                ));
            }
            check_uniform_struct(&module, var.ty, expected_fields, stage)?;
        } else if spec.is_sampler {
            if var.space != naga::AddressSpace::Handle {
                return Err(format!(
                    "binding {binding_number} must be a handle-space sampler"
                ));
            }
            check_sampler(&module, var, spec.comparison, stage, binding_number)?;
        } else {
            if var.space != naga::AddressSpace::Handle {
                return Err(format!(
                    "binding {binding_number} must be a handle-space texture"
                ));
            }
            check_texture(&module, var, spec.expected_depth, stage, binding_number)?;
        }
    }
    Ok(())
}
