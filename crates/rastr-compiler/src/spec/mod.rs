//! Declarative scene specification AST and validation pass.
//!
//! The AST mirrors the YAML authoring schema: a canvas (dimensions, rational
//! frame rate, frame count, background color) plus an ordered list of elements
//! (position, dimension, fill, optional repeat). Parsing is strict: unknown
//! keys, wrong types, and malformed sequences fail loudly.
//!
//! [`SceneSpec::validate`] performs all semantic checks and returns a
//! [`NormalizedScene`] with parsed colors and rational rates, so later passes
//! never re-parse strings or guess defaults.

mod error;
mod parse;
mod schema;
mod validate;

pub use error::CompileError;
pub(crate) use parse::{parse_anim_scalar, parse_color};
pub use schema::{
    AnimScalar, AnimVec2, CanvasSpec, CompInstance, CompSpec, Ease, ElementSpec, ElementTrackSpec,
    NormalizedComp, NormalizedElement, NormalizedOverrides, NormalizedParamOverrides,
    NormalizedScene, OverrideFieldsSpec, ParamOverrides, PhysicsSpec, RepeatMode, RepeatSpec,
    SceneSpec, TimeRemap, TransformSpec,
};
