//! Compilation and validation error types.

use rastr_ir::IrError;
use thiserror::Error;

/// Errors produced by validation, expansion, evaluation, and lowering.
#[derive(Debug, Error)]
pub enum CompileError {
    /// YAML syntax, type, or unknown-key error.
    #[error("yaml error: {0}")]
    Yaml(#[from] serde_yaml_ng::Error),
    /// Canvas width or height is zero.
    #[error("canvas: width and height must be non-zero, found {width}x{height}")]
    ZeroCanvasDimensions {
        /// Requested width.
        width: u32,
        /// Requested height.
        height: u32,
    },
    /// Canvas frame count is zero.
    #[error("canvas: frame count must be non-zero")]
    ZeroFrameCount,
    /// Frame rate string is not `num/den`.
    #[error("canvas.fps `{value}`: expected `<num>/<den>`")]
    InvalidFpsFormat {
        /// The rejected frame rate string.
        value: String,
    },
    /// Frame rate denominator is zero.
    #[error("canvas.fps `{value}`: denominator must be non-zero")]
    ZeroFpsDenominator {
        /// The rejected frame rate string.
        value: String,
    },
    /// Frame rate numerator is zero.
    #[error("canvas.fps `{value}`: numerator must be non-zero")]
    ZeroFpsNumerator {
        /// The rejected frame rate string.
        value: String,
    },
    /// A color string is not `#rrggbb`.
    #[error("{context}: invalid color `{value}`; expected `#rrggbb`")]
    InvalidColor {
        /// Where the color appeared (canvas or element field).
        context: String,
        /// The rejected color string.
        value: String,
    },
    /// Element id is empty.
    #[error("element at index {index}: `id` must not be empty")]
    EmptyElementId {
        /// Position in the `elements` array.
        index: usize,
    },
    /// Duplicate element id in the scene.
    #[error("element `{id}`: duplicate element id")]
    DuplicateElementId {
        /// The duplicated id.
        id: String,
    },
    /// Expansion produced a duplicate id (for example `<id>_0` colliding with
    /// another element's literal id).
    #[error("element `{expanded_id}`: duplicate expanded element id")]
    DuplicateExpandedId {
        /// The colliding expanded id.
        expanded_id: String,
    },
    /// Element range has `start >= end`.
    #[error("element `{id}`: invalid frame range [{start}, {end}): start must be less than end")]
    InvalidRangeStartNotBeforeEnd {
        /// Element id.
        id: String,
        /// Range start.
        start: u64,
        /// Range end.
        end: u64,
    },
    /// Element range end exceeds the canvas frame count.
    #[error("element `{id}`: frame range end {end} exceeds canvas frames {frames}")]
    RangeEndOutOfBounds {
        /// Element id.
        id: String,
        /// Range end.
        end: u64,
        /// Canvas frame count.
        frames: u64,
    },
    /// A repeated element's shifted range exceeds the canvas frame count.
    #[error(
        "element `{id}`: repeat expansion frame range [{start}, {end}) exceeds canvas frames {frames}"
    )]
    RepeatRangeOutOfBounds {
        /// Expanded element id.
        id: String,
        /// Shifted range start.
        start: u64,
        /// Shifted range end.
        end: u64,
        /// Canvas frame count.
        frames: u64,
    },
    /// A repeated element's shifted frame index overflows `u64`.
    #[error("element `{id}`: repeat expansion frame index overflows u64")]
    RepeatRangeOverflow {
        /// Expanded element id.
        id: String,
    },
    /// Repeat count is zero.
    #[error("element `{id}`: repeat count must be non-zero")]
    ZeroRepeatCount {
        /// Element id.
        id: String,
    },
    /// A number is NaN or infinite.
    #[error("element `{id}`: `{field}` must be finite, found {value}")]
    NonFiniteNumber {
        /// Element id.
        id: String,
        /// Field path within the element.
        field: String,
        /// The offending value.
        value: f64,
    },
    /// A dimension component is negative.
    #[error("element `{id}`: `{field}` must be non-negative, found {value}")]
    NegativeDimension {
        /// Element id.
        id: String,
        /// Field path within the element.
        field: String,
        /// The offending value.
        value: f64,
    },
    /// `physics` was attached to `dim`.
    #[error("element `{id}`: `physics` is only supported on `pos`, not `dim`")]
    PhysicsOnDim {
        /// Element id.
        id: String,
    },
    /// Physics must specify exactly one of gravity or velocity.
    #[error("element `{id}`: `physics` must specify exactly one of `gravity` or `velocity`")]
    InvalidPhysics {
        /// Element id.
        id: String,
    },
    /// A lowered coordinate cannot be represented as an `i64`.
    #[error(
        "element `{id}`: coordinate `{field}` value {value} cannot be rounded to an i64 pixel coordinate"
    )]
    CoordinateOutOfRange {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
        /// The offending value.
        value: f64,
    },
    /// Clipped geometry unexpectedly did not fit `u32` canvas coordinates.
    #[error("element `{id}`: clipped rectangle does not fit in u32 canvas coordinates")]
    ClipGeometry {
        /// Element id.
        id: String,
    },
    /// Layer 0 IR validation failed.
    #[error(transparent)]
    Ir(#[from] IrError),
    /// Element is missing `pos` (and no track/transform position).
    #[error("element `{id}`: `pos` is required (or provide `track.pos` or `transform.position`)")]
    MissingPos {
        /// Element id.
        id: String,
    },
    /// Element is missing `dim`.
    #[error("element `{id}`: `dim` is required (or provide `track.dim`)")]
    MissingDim {
        /// Element id.
        id: String,
    },
    /// Element is missing `fill`.
    #[error("element `{id}`: `fill` is required")]
    MissingFill {
        /// Element id.
        id: String,
    },
    /// A channel was specified in more than one place.
    #[error("element `{id}`: `{field}` is specified more than once ({sources})")]
    ConflictingChannel {
        /// Element id.
        id: String,
        /// Channel name.
        field: String,
        /// The conflicting sources.
        sources: String,
    },
    /// Element references an unknown parent.
    #[error("element `{id}`: unknown parent `{parent}`")]
    UnknownParent {
        /// Element id.
        id: String,
        /// Parent id that was not found.
        parent: String,
    },
    /// Parent graph contains a cycle.
    #[error("parent cycle detected: {}", format_cycle(path))]
    ParentCycle {
        /// Cycle path with the repeated node at both ends.
        path: Vec<String>,
    },
    /// Invalid keyframe track.
    #[error("element `{id}`: invalid track `{field}`: {message}")]
    InvalidTrack {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
        /// Validation message.
        message: String,
    },
    /// Expression evaluation or validation failed.
    #[error("element `{id}`: invalid expression `{field}`: {message}")]
    InvalidExpression {
        /// Element id or synthetic owner.
        id: String,
        /// Field name.
        field: String,
        /// Actionable message.
        message: String,
    },
    /// Invalid easing curve.
    #[error("element `{id}`: invalid curve `{field}`: {message}")]
    InvalidCurve {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
        /// Validation message.
        message: String,
    },
    /// Opacity outside `[0, 1]`.
    #[error("element `{id}`: `{field}` opacity {value} must be within [0, 1]")]
    InvalidOpacity {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
        /// Offending value.
        value: f64,
    },
    /// Trivial / degenerate scale.
    #[error("element `{id}`: `scale` components must be finite")]
    InvalidScale {
        /// Element id.
        id: String,
        /// Field name.
        field: String,
    },
    /// A resolved world matrix was missing from the map (internal invariant).
    #[error("element `{id}`: world matrix was not resolved")]
    WorldMatrixMissing {
        /// Element id.
        id: String,
    },
    /// Invalid simulation configuration.
    #[error("element `{id}`: invalid simulation: {message}")]
    InvalidSimulation {
        /// Element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Invalid effect configuration or buffer.
    #[error("element `{id}`: invalid effect: {message}")]
    InvalidEffect {
        /// Element id (or `<scene>` / `<buffer>` for global buffers).
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Invalid shape configuration.
    #[error("element `{id}`: invalid shape: {message}")]
    InvalidShape {
        /// Element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Invalid geometry while rasterizing.
    #[error("element `{id}`: invalid geometry: {message}")]
    InvalidGeometry {
        /// Element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// A mask references an unknown target element.
    #[error("element `{id}`: mask target `{target}` does not exist")]
    UnknownMaskTarget {
        /// Element id owning the mask.
        id: String,
        /// Missing target id.
        target: String,
    },
    /// `camera3d.lens.focus_target_id` references an element that does not exist.
    #[error("camera3d.lens focus_target_id `{target}` does not exist")]
    UnknownFocusTarget {
        /// Missing focus target id.
        target: String,
    },
    /// Invalid mask configuration.
    #[error("element `{id}`: invalid mask: {message}")]
    InvalidMask {
        /// Element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Element is missing a required frame range.
    #[error("element `{id}`: `range` is required")]
    MissingRange {
        /// Element id.
        id: String,
    },
    /// Invalid composition instance configuration.
    #[error("element `{id}`: invalid composition instance: {message}")]
    InvalidCompositionInstance {
        /// Instance element id.
        id: String,
        /// Actionable validation message.
        message: String,
    },
    /// Composition reference does not exist.
    #[error("element `{id}`: unknown composition `{composition}`")]
    UnknownComposition {
        /// Instance element id.
        id: String,
        /// Composition name.
        composition: String,
    },
    /// Recursive composition reference.
    #[error("composition cycle detected: {}", .stack.join(" -> "))]
    CompositionCycle {
        /// Expansion stack with the repeated composition at both ends.
        stack: Vec<String>,
    },
    /// Invalid composition definition.
    #[error("composition `{name}`: {message}")]
    InvalidComposition {
        /// Composition name.
        name: String,
        /// Actionable message.
        message: String,
    },
    /// Audio compilation/validation failure.
    #[error(transparent)]
    Audio(#[from] rastr_audio::AudioError),
    /// Frame index does not fit `usize` on this target.
    #[error("frame index {frame} does not fit in usize on this target")]
    FrameIndexOverflow {
        /// Frame index.
        frame: u64,
    },
    /// Requested frame index is outside `0..frames`.
    #[error("frame index {frame} is out of range for scene with {frames} frames")]
    FrameIndexOutOfRange {
        /// Requested frame.
        frame: u64,
        /// Scene frame count.
        frames: u64,
    },
    /// A feature requires the software compositor (interim guard).
    #[error("element `{id}` at frame {frame}: `{feature}` requires the software compositor")]
    UnsupportedFeature {
        /// Element id.
        id: String,
        /// Frame index.
        frame: u64,
        /// Feature description.
        feature: &'static str,
    },
    /// Invalid worker count for parallel frame compilation.
    #[error("invalid jobs count {jobs}: expected an integer >= 1")]
    InvalidJobs {
        /// Requested worker count.
        jobs: usize,
    },
    /// Parallel compilation infrastructure failed explicitly.
    #[error("parallel compilation error: {message}")]
    ParallelCompile {
        /// Actionable description.
        message: String,
    },
}

pub(super) fn format_cycle(path: &[String]) -> String {
    path.join(" -> ")
}
