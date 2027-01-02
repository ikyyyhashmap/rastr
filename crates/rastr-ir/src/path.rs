//! Vector path resource, trim/dash preparation, and morphing helpers.
//!
//! All geometry is deterministic IEEE-754 `f64` with fixed operation order
//! (pure arithmetic + a fixed-iteration Newton square root, no platform libm
//! calls). The prepared representation used by both the CPU rasterizer and the
//! WGSL executor is a pair of directed line-segment lists:
//!
//! - `fill_segments`: directed edges of the trimmed contours. Coverage uses the
//!   nonzero winding rule (holes cancel when the contour orientation is
//!   opposite).
//! - `stroke_segments`: directed edges of consistently positively-oriented
//!   convex polygons produced by `trim -> dash -> segment quads + joins + caps`.
//!   Every expansion polygon is oriented with positive signed area, so the
//!   nonzero winding number over the union of polygons is positive inside any
//!   covered polygon and zero outside.
//!
//! Exact pipeline order (mirrored by the WGSL storage-buffer shader):
//! 1. Trim the path by normalized arc length over the total length of all
//!    subpaths (`[trim_start, trim_end]`, same math as the compiler's trim
//!    helper). Identity trim preserves `closed` flags.
//! 2. Fill edges are emitted from the trimmed subpaths (each subpath is
//!    implicitly closed by an edge from its last point to its first point).
//! 3. If a dash pattern is present, stroke polylines are split into "on"
//!    intervals measured in path pixels. The pattern position at path distance
//!    `s` is `(dash_offset + s) mod sum(dash)`; even dash entries are "on".
//! 4. Each stroked polyline is expanded into convex polygons: one rectangle per
//!    segment, one join polygon per interior vertex (or per vertex for closed
//!    subpaths), and one cap polygon per open end. Round joins and caps are
//!    approximated by [`ROUND_ARC_STEPS`] equal-angle chords using half-angle
//!    square-root halving.

use sha2::{Digest, Sha256};
use thiserror::Error;

/// Default SVG miter limit: maximum ratio of miter length to half the stroke
/// width before a miter join falls back to a bevel join.
pub const MITER_LIMIT: f64 = 4.0;

/// Number of equal-angle chords used to approximate round joins and round
/// semicircular caps (`PI` divided into this many equal steps).
pub const ROUND_ARC_STEPS: usize = 8;

const EPS: f64 = 1.0e-12;
const TINY: f64 = 1.0e-15;
/// Maximum number of dash "on" intervals emitted for a single subpath before
/// returning an explicit error (guards against degenerate near-zero dash
/// lengths).
const MAX_DASH_INTERVALS: usize = 1_000_000;

/// An actionable path validation, preparation, or morphing error.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct PathError {
    /// Human-readable, actionable diagnostic.
    pub message: String,
}

impl PathError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Stroke line join style (`miter`, `round`, or `bevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineJoin {
    /// Extend the outer edges until they meet (clamped by [`MITER_LIMIT`]).
    #[default]
    Miter,
    /// Approximate the outer wedge with a circular arc polygon.
    Round,
    /// Connect the outer offsets with a straight bevel edge.
    Bevel,
}

impl LineJoin {
    /// Encodes the line join as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Miter => 0,
            Self::Round => 1,
            Self::Bevel => 2,
        }
    }

    /// Decodes a canonical byte value into a line join.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Miter),
            1 => Some(Self::Round),
            2 => Some(Self::Bevel),
            _ => None,
        }
    }

    /// Returns the canonical `.rir`/YAML token for this line join.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::Miter => "miter",
            Self::Round => "round",
            Self::Bevel => "bevel",
        }
    }

    /// Parses a canonical `.rir`/YAML token into a line join.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "miter" => Some(Self::Miter),
            "round" => Some(Self::Round),
            "bevel" => Some(Self::Bevel),
            _ => None,
        }
    }
}

/// Stroke line cap style (`butt`, `round`, or `square`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineCap {
    /// End the stroke exactly at the endpoint.
    #[default]
    Butt,
    /// Approximate a semicircular end cap with a polygon.
    Round,
    /// Extend the stroke by half the stroke width beyond the endpoint.
    Square,
}

impl LineCap {
    /// Encodes the line cap as its canonical byte value.
    #[must_use]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Butt => 0,
            Self::Round => 1,
            Self::Square => 2,
        }
    }

    /// Decodes a canonical byte value into a line cap.
    #[must_use]
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Butt),
            1 => Some(Self::Round),
            2 => Some(Self::Square),
            _ => None,
        }
    }

    /// Returns the canonical `.rir`/YAML token for this line cap.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::Butt => "butt",
            Self::Round => "round",
            Self::Square => "square",
        }
    }

    /// Parses a canonical `.rir`/YAML token into a line cap.
    #[must_use]
    pub fn parse_token(token: &str) -> Option<Self> {
        match token {
            "butt" => Some(Self::Butt),
            "round" => Some(Self::Round),
            "square" => Some(Self::Square),
            _ => None,
        }
    }
}

/// One flattened subpath of a vector path resource.
#[derive(Debug, Clone, PartialEq)]
pub struct PathSubpathV2 {
    /// Flattened points in path coordinates.
    pub points: Vec<[f64; 2]>,
    /// True when the subpath is closed back to its first point.
    pub closed: bool,
}

/// A content-addressed vector path resource.
#[derive(Debug, Clone, PartialEq)]
pub struct PathV2 {
    /// Pool slot index (must equal the position in the resource pool).
    pub id: u32,
    /// Flattened subpaths in path coordinates.
    pub subpaths: Vec<PathSubpathV2>,
    /// SHA-256 content address over the canonical subpath bytes.
    pub sha256: [u8; 32],
}

impl PathV2 {
    /// Constructs a validated path resource, computing its SHA-256 content
    /// address.
    ///
    /// # Errors
    ///
    /// Returns [`PathError`] when `subpaths` is empty, a subpath has fewer than
    /// two points, or any coordinate is non-finite.
    pub fn new(id: u32, subpaths: Vec<PathSubpathV2>) -> Result<Self, PathError> {
        let sha256 = path_content_hash(&subpaths);
        let path = Self {
            id,
            subpaths,
            sha256,
        };
        path.validate()?;
        Ok(path)
    }

    /// Validates subpath topology, finite coordinates, and the content address.
    ///
    /// # Errors
    ///
    /// Returns [`PathError`] when invariants are violated or the stored
    /// `sha256` does not match the canonical content bytes.
    pub fn validate(&self) -> Result<(), PathError> {
        validate_subpaths(&self.subpaths)?;
        let digest = path_content_hash(&self.subpaths);
        if digest != self.sha256 {
            return Err(PathError::new(format!(
                "path {} SHA-256 content address mismatch",
                self.id
            )));
        }
        Ok(())
    }
}

/// Canonical content bytes hashed into [`PathV2::sha256`]:
/// `u64 LE` subpath count, then for each subpath `u8` closed flag (`0`/`1`),
/// `u64 LE` point count, and each point as two `f64 LE` bit patterns (`x`, then
/// `y`).
fn path_content_hash(subpaths: &[PathSubpathV2]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((subpaths.len() as u64).to_le_bytes());
    for subpath in subpaths {
        hasher.update([u8::from(subpath.closed)]);
        hasher.update((subpath.points.len() as u64).to_le_bytes());
        for point in &subpath.points {
            hasher.update(point[0].to_bits().to_le_bytes());
            hasher.update(point[1].to_bits().to_le_bytes());
        }
    }
    hasher.finalize().into()
}

fn validate_subpaths(subpaths: &[PathSubpathV2]) -> Result<(), PathError> {
    if subpaths.is_empty() {
        return Err(PathError::new(
            "path must contain at least one subpath".to_string(),
        ));
    }
    for (subpath_index, subpath) in subpaths.iter().enumerate() {
        if subpath.points.len() < 2 {
            return Err(PathError::new(format!(
                "path subpath {subpath_index} requires at least 2 points, found {}",
                subpath.points.len()
            )));
        }
        for (point_index, point) in subpath.points.iter().enumerate() {
            if !point[0].is_finite() || !point[1].is_finite() {
                return Err(PathError::new(format!(
                    "path subpath {subpath_index} point {point_index} must be finite, found [{}, {}]",
                    point[0], point[1]
                )));
            }
        }
    }
    Ok(())
}

/// Linearly morphs two compatible paths at factor `t`.
///
/// Topology must match exactly: identical subpath count, closed flags, and
/// point counts. `t` must be finite and is clamped to `[0, 1]`. The resulting
/// path keeps `from.id` and is re-hashed.
///
/// # Errors
///
/// Returns [`PathError`] when either path is invalid, `t` is non-finite, or the
/// topologies differ.
pub fn morph_paths(from: &PathV2, to: &PathV2, t: f64) -> Result<PathV2, PathError> {
    from.validate()?;
    to.validate()?;
    if !t.is_finite() {
        return Err(PathError::new(format!("morph t must be finite, found {t}")));
    }
    if from.subpaths.len() != to.subpaths.len() {
        return Err(PathError::new(format!(
            "cannot morph paths with different subpath counts: {} vs {}",
            from.subpaths.len(),
            to.subpaths.len()
        )));
    }
    for (index, (a, b)) in from.subpaths.iter().zip(to.subpaths.iter()).enumerate() {
        if a.closed != b.closed {
            return Err(PathError::new(format!(
                "cannot morph path subpath {index}: closed flag mismatch ({} vs {})",
                a.closed, b.closed
            )));
        }
        if a.points.len() != b.points.len() {
            return Err(PathError::new(format!(
                "cannot morph path subpath {index}: point count mismatch ({} vs {})",
                a.points.len(),
                b.points.len()
            )));
        }
    }
    let factor = t.clamp(0.0, 1.0);
    let subpaths = from
        .subpaths
        .iter()
        .zip(to.subpaths.iter())
        .map(|(a, b)| {
            let points = a
                .points
                .iter()
                .zip(b.points.iter())
                .map(|(pa, pb)| {
                    if factor <= 0.0 {
                        *pa
                    } else if factor >= 1.0 {
                        *pb
                    } else {
                        [
                            pa[0] + (pb[0] - pa[0]) * factor,
                            pa[1] + (pb[1] - pa[1]) * factor,
                        ]
                    }
                })
                .collect();
            PathSubpathV2 {
                points,
                closed: a.closed,
            }
        })
        .collect();
    PathV2::new(from.id, subpaths)
}

/// Parameters for drawing a [`PathV2`] resource.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawPathV2 {
    /// Pool slot index of the path resource.
    pub path: u32,
    /// Optional straight-alpha RGBA fill color (nonzero winding).
    pub fill: Option<[u8; 4]>,
    /// Optional straight-alpha RGBA stroke color.
    pub stroke: Option<[u8; 4]>,
    /// Stroke width in pixels (`>= 0`; half is applied on each side).
    pub stroke_width: f64,
    /// Stroke join style.
    pub join: LineJoin,
    /// Stroke cap style.
    pub cap: LineCap,
    /// Stroke dash pattern in pixels (positive lengths; even count, alternating
    /// on/off starting with "on").
    pub dash: Vec<f64>,
    /// Distance into the dash pattern at path position zero, in pixels
    /// (reduced modulo the total pattern length).
    pub dash_offset: f64,
    /// Normalized trim-path start fraction in `[0, 1]`.
    pub trim_start: f64,
    /// Normalized trim-path end fraction in `[0, 1]` (`>= trim_start`).
    pub trim_end: f64,
    /// Global opacity multiplier `0..=255`.
    pub opacity: u8,
}

impl DrawPathV2 {
    /// Validates all draw parameters.
    ///
    /// # Errors
    ///
    /// Returns [`PathError`] when the stroke width or dash offset is non-finite
    /// or negative, a dash entry is non-finite or non-positive, the dash count
    /// is odd, or the trim window is non-finite, out of `[0, 1]`, or inverted.
    pub fn validate(&self) -> Result<(), PathError> {
        if !self.stroke_width.is_finite() || self.stroke_width < 0.0 {
            return Err(PathError::new(format!(
                "draw_path stroke_width must be finite and >= 0, found {}",
                self.stroke_width
            )));
        }
        if !self.dash_offset.is_finite() {
            return Err(PathError::new(format!(
                "draw_path dash_offset must be finite, found {}",
                self.dash_offset
            )));
        }
        if self.dash.len() % 2 != 0 {
            return Err(PathError::new(format!(
                "draw_path dash must have an even number of entries, found {}",
                self.dash.len()
            )));
        }
        for (index, entry) in self.dash.iter().enumerate() {
            if !entry.is_finite() || *entry <= 0.0 {
                return Err(PathError::new(format!(
                    "draw_path dash[{index}] must be finite and > 0, found {entry}"
                )));
            }
        }
        for (name, value) in [("trim_start", self.trim_start), ("trim_end", self.trim_end)] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(PathError::new(format!(
                    "draw_path {name} must be finite and within [0, 1], found {value}"
                )));
            }
        }
        if self.trim_start > self.trim_end {
            return Err(PathError::new(format!(
                "draw_path trim_start {} must be <= trim_end {}",
                self.trim_start, self.trim_end
            )));
        }
        Ok(())
    }
}

/// A directed line segment in path coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathSegment {
    /// Segment start point.
    pub a: [f64; 2],
    /// Segment end point.
    pub b: [f64; 2],
}

/// Deterministic, paint-ready path geometry shared by CPU and GPU execution.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PreparedPath {
    /// Directed fill contour edges (nonzero winding; opposite orientations
    /// create holes). Empty when the draw has no fill or the trim is empty.
    pub fill_segments: Vec<PathSegment>,
    /// Directed edges of positively-oriented stroke expansion polygons
    /// (nonzero winding over the union). Empty when the draw has no stroke,
    /// `stroke_width == 0`, or the trim/dash is empty.
    pub stroke_segments: Vec<PathSegment>,
    /// Axis-aligned geometry bounds `[min_x, min_y, max_x, max_y]` over all
    /// prepared segments; `[0, 0, 0, 0]` when there are no segments.
    pub bounds: [f64; 4],
}

/// Prepares trimmed, dashed, and stroke-expanded geometry for a path draw.
///
/// # Errors
///
/// Returns a human-readable message when the path or draw parameters fail
/// validation, the dash pattern produces too many intervals, or expansion
/// produces non-finite geometry.
pub fn prepare_path(path: &PathV2, draw: &DrawPathV2) -> Result<PreparedPath, String> {
    path.validate()
        .map_err(|error| format!("invalid path: {error}"))?;
    draw.validate()
        .map_err(|error| format!("invalid draw_path: {error}"))?;

    let trimmed = trim_subpaths(&path.subpaths, draw.trim_start, draw.trim_end);
    let fill_segments = if draw.fill.is_some() {
        fill_segments_from_subpaths(&trimmed)
    } else {
        Vec::new()
    };
    let stroke_segments = if draw.stroke.is_some() && draw.stroke_width > 0.0 && !trimmed.is_empty()
    {
        let dashed = apply_dash(&trimmed, &draw.dash, draw.dash_offset)?;
        let polygons = expand_stroke(&dashed, draw.stroke_width, draw.join, draw.cap);
        polygons_to_segments(&polygons)
    } else {
        Vec::new()
    };

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for segment in fill_segments.iter().chain(stroke_segments.iter()) {
        for point in [segment.a, segment.b] {
            if !point[0].is_finite() || !point[1].is_finite() {
                return Err(format!(
                    "path preparation produced non-finite geometry at [{}, {}]",
                    point[0], point[1]
                ));
            }
            min_x = min_x.min(point[0]);
            min_y = min_y.min(point[1]);
            max_x = max_x.max(point[0]);
            max_y = max_y.max(point[1]);
        }
    }
    let bounds = if min_x.is_finite() {
        [min_x, min_y, max_x, max_y]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    };
    Ok(PreparedPath {
        fill_segments,
        stroke_segments,
        bounds,
    })
}

/// Nonzero winding number of a directed segment list at point `(x, y)`.
///
/// Uses the standard half-open crossing rule (`a.y <= y < b.y` upwards,
/// `b.y <= y < a.y` downwards) mirrored exactly by the WGSL shader.
#[must_use]
pub fn winding_number(segments: &[PathSegment], x: f64, y: f64) -> i32 {
    let mut winding = 0_i32;
    for segment in segments {
        let a = segment.a;
        let b = segment.b;
        if a[1] <= y {
            if b[1] > y && edge_cross(a, b, x, y) > 0.0 {
                winding += 1;
            }
        } else if b[1] <= y && edge_cross(a, b, x, y) < 0.0 {
            winding -= 1;
        }
    }
    winding
}

fn edge_cross(a: [f64; 2], b: [f64; 2], x: f64, y: f64) -> f64 {
    (b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])
}

/// Deterministic square root via fixed-iteration Newton-Raphson (no libm).
fn sqrt_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let mut guess = if x > 1.0 { x } else { 1.0 };
    for _ in 0..64 {
        let next = 0.5 * (guess + x / guess);
        if next == guess {
            break;
        }
        guess = next;
    }
    guess
}

/// Semiperimeter helper for trim/arc-length math (mirrors the compiler's
/// `sqrt_f64`).
fn polyline_length(points: &[[f64; 2]], closed: bool) -> f64 {
    let mut total = 0.0_f64;
    for (a, b) in polyline_segments(points, closed) {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        total += sqrt_f64((dx * dx + dy * dy).max(0.0));
    }
    total
}

fn polyline_segments(
    points: &[[f64; 2]],
    closed: bool,
) -> impl Iterator<Item = ([f64; 2], [f64; 2])> + '_ {
    let count = points.len();
    let segments = if count < 2 {
        0
    } else if closed {
        count
    } else {
        count - 1
    };
    (0..segments).map(move |index| (points[index], points[(index + 1) % count]))
}

fn trim_subpaths(subpaths: &[PathSubpathV2], trim_start: f64, trim_end: f64) -> Vec<PathSubpathV2> {
    if trim_start <= 0.0 && trim_end >= 1.0 {
        return subpaths.to_vec();
    }
    let span = (trim_end - trim_start).clamp(0.0, 1.0);
    if span <= EPS {
        return Vec::new();
    }
    if span >= 1.0 - EPS {
        return subpaths.to_vec();
    }
    let base = trim_start.rem_euclid(1.0);
    let top = base + span;
    let windows: Vec<[f64; 2]> = if top <= 1.0 {
        vec![[base, top]]
    } else {
        vec![[base, 1.0], [0.0, top - 1.0]]
    };
    let mut total = 0.0_f64;
    for sub in subpaths {
        total += polyline_length(&sub.points, sub.closed);
    }
    if !total.is_finite() || total <= EPS {
        return Vec::new();
    }
    let mut out: Vec<PathSubpathV2> = Vec::new();
    for window in windows {
        let w0 = window[0];
        let w1 = window[1];
        if w1 <= w0 + TINY {
            continue;
        }
        let mut cursor = 0.0_f64;
        for sub in subpaths {
            let count = sub.points.len();
            if count < 2 {
                continue;
            }
            let segments = if sub.closed { count } else { count - 1 };
            let mut current: Vec<[f64; 2]> = Vec::new();
            for i in 0..segments {
                let a = sub.points[i];
                let b = sub.points[(i + 1) % count];
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len = sqrt_f64((dx * dx + dy * dy).max(0.0));
                let seg_start = cursor / total;
                let seg_end = (cursor + len) / total;
                cursor += len;
                if len <= TINY {
                    continue;
                }
                let lo = seg_start.max(w0);
                let hi = seg_end.min(w1);
                if hi <= lo + TINY {
                    continue;
                }
                let t0 = ((lo - seg_start) / (seg_end - seg_start)).clamp(0.0, 1.0);
                let t1 = ((hi - seg_start) / (seg_end - seg_start)).clamp(0.0, 1.0);
                let p0 = [a[0] + dx * t0, a[1] + dy * t0];
                let p1 = [a[0] + dx * t1, a[1] + dy * t1];
                if let Some(last) = current.last() {
                    if (last[0] - p0[0]).abs() > EPS || (last[1] - p0[1]).abs() > EPS {
                        current.push(p0);
                    }
                } else {
                    current.push(p0);
                }
                if let Some(last) = current.last() {
                    if (last[0] - p1[0]).abs() > EPS || (last[1] - p1[1]).abs() > EPS {
                        current.push(p1);
                    }
                } else {
                    current.push(p1);
                }
            }
            if current.len() >= 2 {
                out.push(PathSubpathV2 {
                    points: current,
                    closed: false,
                });
            }
        }
    }
    out
}

fn fill_segments_from_subpaths(subpaths: &[PathSubpathV2]) -> Vec<PathSegment> {
    let mut segments = Vec::new();
    for sub in subpaths {
        let count = sub.points.len();
        if count < 2 {
            continue;
        }
        for i in 0..count - 1 {
            let a = sub.points[i];
            let b = sub.points[i + 1];
            if (a[0] - b[0]).abs() <= TINY && (a[1] - b[1]).abs() <= TINY {
                continue;
            }
            segments.push(PathSegment { a, b });
        }
        let a = sub.points[count - 1];
        let b = sub.points[0];
        if (a[0] - b[0]).abs() > TINY || (a[1] - b[1]).abs() > TINY {
            segments.push(PathSegment { a, b });
        }
    }
    segments
}

fn dedupe_polyline(points: &[[f64; 2]], closed: bool) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    for point in points {
        if let Some(last) = out.last() {
            if (last[0] - point[0]).abs() <= EPS && (last[1] - point[1]).abs() <= EPS {
                continue;
            }
        }
        out.push(*point);
    }
    if closed && out.len() >= 2 {
        let first = out[0];
        if let Some(last) = out.last() {
            if (first[0] - last[0]).abs() <= EPS && (first[1] - last[1]).abs() <= EPS {
                out.pop();
            }
        }
    }
    out
}

fn sample_polyline_interval(
    points: &[[f64; 2]],
    closed: bool,
    start: f64,
    end: f64,
) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::new();
    if end <= start + TINY {
        return out;
    }
    let mut cursor = 0.0_f64;
    for (a, b) in polyline_segments(points, closed) {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = sqrt_f64((dx * dx + dy * dy).max(0.0));
        let seg_start = cursor;
        let seg_end = cursor + len;
        cursor = seg_end;
        if len <= TINY {
            continue;
        }
        let lo = seg_start.max(start);
        let hi = seg_end.min(end);
        if hi <= lo + TINY {
            continue;
        }
        let t0 = ((lo - seg_start) / len).clamp(0.0, 1.0);
        let t1 = ((hi - seg_start) / len).clamp(0.0, 1.0);
        let p0 = [a[0] + dx * t0, a[1] + dy * t0];
        let p1 = [a[0] + dx * t1, a[1] + dy * t1];
        if let Some(last) = out.last() {
            if (last[0] - p0[0]).abs() > EPS || (last[1] - p0[1]).abs() > EPS {
                out.push(p0);
            }
        } else {
            out.push(p0);
        }
        if let Some(last) = out.last() {
            if (last[0] - p1[0]).abs() > EPS || (last[1] - p1[1]).abs() > EPS {
                out.push(p1);
            }
        } else {
            out.push(p1);
        }
        if hi >= end - TINY {
            break;
        }
    }
    out
}

/// Splits stroke polylines into "on" dash intervals.
///
/// The dash pattern position at path distance `s` is
/// `(dash_offset + s) mod sum(dash)`; even dash entries are "on". The pattern
/// resets for each subpath. If a closed subpath is "on" across the start/end
/// seam, the first and last pieces are merged back into one polyline (or the
/// subpath stays closed when the entire contour is on).
fn apply_dash(
    subpaths: &[PathSubpathV2],
    dash: &[f64],
    dash_offset: f64,
) -> Result<Vec<PathSubpathV2>, String> {
    if dash.is_empty() {
        return Ok(subpaths.to_vec());
    }
    let total_pattern: f64 = dash.iter().sum();
    if !total_pattern.is_finite() || total_pattern <= TINY {
        return Err("dash pattern total length must be finite and > 0".to_string());
    }
    let mut out: Vec<PathSubpathV2> = Vec::new();
    for sub in subpaths {
        let points = dedupe_polyline(&sub.points, sub.closed);
        if points.len() < 2 {
            continue;
        }
        let closed = sub.closed;
        let total_len = polyline_length(&points, closed);
        if !total_len.is_finite() || total_len <= TINY {
            continue;
        }
        let mut off = dash_offset.rem_euclid(total_pattern);
        let mut index = 0usize;
        for _ in 0..dash.len() {
            if off < dash[index] {
                break;
            }
            off -= dash[index];
            index = (index + 1) % dash.len();
        }
        let mut remaining = dash[index] - off;
        if remaining <= TINY {
            index = (index + 1) % dash.len();
            remaining = dash[index];
        }
        let mut on = index % 2 == 0;
        let mut intervals: Vec<[f64; 2]> = Vec::new();
        let mut cursor = 0.0_f64;
        while cursor < total_len - TINY {
            if intervals.len() >= MAX_DASH_INTERVALS {
                return Err(format!(
                    "dash pattern produces more than {MAX_DASH_INTERVALS} intervals on a single subpath"
                ));
            }
            let step = remaining.min(total_len - cursor);
            if on && step > TINY {
                intervals.push([cursor, cursor + step]);
            }
            cursor += step;
            remaining -= step;
            if remaining <= TINY {
                index = (index + 1) % dash.len();
                remaining = dash[index];
                on = index % 2 == 0;
            }
        }
        if closed
            && intervals.len() == 1
            && intervals[0][0] <= EPS
            && intervals[0][1] >= total_len - EPS
        {
            out.push(PathSubpathV2 {
                points,
                closed: true,
            });
            continue;
        }
        let mut pieces: Vec<PathSubpathV2> = Vec::new();
        for interval in &intervals {
            let piece_points = sample_polyline_interval(&points, closed, interval[0], interval[1]);
            if piece_points.len() >= 2 {
                pieces.push(PathSubpathV2 {
                    points: piece_points,
                    closed: false,
                });
            }
        }
        if closed && pieces.len() >= 2 && pieces.len() == intervals.len() {
            let first_starts_at_zero = intervals.first().is_some_and(|interval| interval[0] <= EPS);
            let last_ends_at_total = intervals
                .last()
                .is_some_and(|interval| interval[1] >= total_len - EPS);
            if first_starts_at_zero && last_ends_at_total {
                if let (Some(last_piece), Some(mut first_points)) = (
                    pieces.pop(),
                    pieces.first().map(|piece| piece.points.clone()),
                ) {
                    let mut merged = last_piece.points;
                    if let (Some(seam), Some(last_pt)) =
                        (first_points.first().copied(), merged.last())
                    {
                        if (seam[0] - last_pt[0]).abs() <= 1e-9
                            && (seam[1] - last_pt[1]).abs() <= 1e-9
                        {
                            first_points.remove(0);
                        }
                    }
                    merged.extend(first_points);
                    if merged.len() >= 2 {
                        pieces.remove(0);
                        pieces.insert(
                            0,
                            PathSubpathV2 {
                                points: merged,
                                closed: false,
                            },
                        );
                    }
                }
            }
        }
        out.extend(pieces);
    }
    Ok(out)
}

/// Returns the intermediate points (excluding the start and end radii) on a
/// circular arc of [`ROUND_ARC_STEPS`] equal chords from `start_vec` to
/// `end_vec` around `center`, scaled by `radius`.
///
/// `start_vec` and `end_vec` are unit vectors whose angle is in `[0, PI]`.
/// `direction` is `+1.0` or `-1.0` selecting the rotation sign. The step angle
/// is computed by halving the arc cosine `ROUND_ARC_STEPS` times via the
/// half-angle identity `cos(theta / 2) = sqrt((1 + cos(theta)) / 2)`.
fn arc_interior_points(
    center: [f64; 2],
    start_vec: [f64; 2],
    end_vec: [f64; 2],
    radius: f64,
    direction: f64,
) -> Vec<[f64; 2]> {
    let dot = (start_vec[0] * end_vec[0] + start_vec[1] * end_vec[1]).clamp(-1.0, 1.0);
    let mut cos_step = dot;
    let mut halvings = 0usize;
    let mut steps = ROUND_ARC_STEPS;
    while steps > 1 {
        steps /= 2;
        halvings += 1;
    }
    for _ in 0..halvings {
        cos_step = sqrt_f64(((1.0 + cos_step) * 0.5).max(0.0));
    }
    let sin_step =
        sqrt_f64((1.0 - cos_step * cos_step).max(0.0)) * if direction < 0.0 { -1.0 } else { 1.0 };
    let mut vec = start_vec;
    let mut points = Vec::with_capacity(ROUND_ARC_STEPS.saturating_sub(1));
    for _ in 1..ROUND_ARC_STEPS {
        vec = [
            vec[0] * cos_step - vec[1] * sin_step,
            vec[0] * sin_step + vec[1] * cos_step,
        ];
        points.push([center[0] + vec[0] * radius, center[1] + vec[1] * radius]);
    }
    points
}

fn push_polygon(polygons: &mut Vec<Vec<[f64; 2]>>, polygon: Vec<[f64; 2]>) {
    let mut cleaned: Vec<[f64; 2]> = Vec::with_capacity(polygon.len());
    for point in polygon {
        if let Some(last) = cleaned.last() {
            if (last[0] - point[0]).abs() <= EPS && (last[1] - point[1]).abs() <= EPS {
                continue;
            }
        }
        cleaned.push(point);
    }
    if cleaned.len() >= 2 {
        let first = cleaned[0];
        if let Some(last) = cleaned.last() {
            if (first[0] - last[0]).abs() <= EPS && (first[1] - last[1]).abs() <= EPS {
                cleaned.pop();
            }
        }
    }
    if cleaned.len() < 3 {
        return;
    }
    let mut area2 = 0.0_f64;
    for i in 0..cleaned.len() {
        let j = (i + 1) % cleaned.len();
        area2 += cleaned[i][0] * cleaned[j][1] - cleaned[j][0] * cleaned[i][1];
    }
    if !area2.is_finite() || area2.abs() <= 1.0e-18 {
        return;
    }
    if area2 < 0.0 {
        cleaned.reverse();
    }
    polygons.push(cleaned);
}

fn add_join(
    polygons: &mut Vec<Vec<[f64; 2]>>,
    p: [f64; 2],
    d0: [f64; 2],
    d1: [f64; 2],
    cross: f64,
    h: f64,
    join: LineJoin,
) {
    let side = if cross > 0.0 { -1.0 } else { 1.0 };
    let o0 = [-d0[1] * side, d0[0] * side];
    let o1 = [-d1[1] * side, d1[0] * side];
    let a = [p[0] + o0[0] * h, p[1] + o0[1] * h];
    let b = [p[0] + o1[0] * h, p[1] + o1[1] * h];
    match join {
        LineJoin::Bevel => push_polygon(polygons, vec![p, a, b]),
        LineJoin::Miter => {
            let ba = [b[0] - a[0], b[1] - a[1]];
            let denom = cross;
            if denom.abs() <= TINY {
                push_polygon(polygons, vec![p, a, b]);
                return;
            }
            let t = (ba[0] * d1[1] - ba[1] * d1[0]) / denom;
            let m = [a[0] + d0[0] * t, a[1] + d0[1] * t];
            let mx = m[0] - p[0];
            let my = m[1] - p[1];
            let miter_len = sqrt_f64((mx * mx + my * my).max(0.0));
            if !m[0].is_finite() || !m[1].is_finite() || miter_len > MITER_LIMIT * h + EPS {
                push_polygon(polygons, vec![p, a, b]);
            } else {
                push_polygon(polygons, vec![p, a, m, b]);
            }
        }
        LineJoin::Round => {
            let direction = if o0[0] * o1[1] - o0[1] * o1[0] >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let mut polygon = vec![p, a];
            polygon.extend(arc_interior_points(p, o0, o1, h, direction));
            polygon.push(b);
            push_polygon(polygons, polygon);
        }
    }
}

fn add_cap(
    polygons: &mut Vec<Vec<[f64; 2]>>,
    center: [f64; 2],
    outward: [f64; 2],
    h: f64,
    cap: LineCap,
) {
    match cap {
        LineCap::Butt => {}
        LineCap::Square => {
            let n = [-outward[1] * h, outward[0] * h];
            let tip = [center[0] + outward[0] * h, center[1] + outward[1] * h];
            let polygon = vec![
                [center[0] + n[0], center[1] + n[1]],
                [tip[0] + n[0], tip[1] + n[1]],
                [tip[0] - n[0], tip[1] - n[1]],
                [center[0] - n[0], center[1] - n[1]],
            ];
            push_polygon(polygons, polygon);
        }
        LineCap::Round => {
            let n = [-outward[1], outward[0]];
            let a = [center[0] + n[0] * h, center[1] + n[1] * h];
            let b = [center[0] - n[0] * h, center[1] - n[1] * h];
            let direction = if n[0] * outward[1] - n[1] * outward[0] >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let mut polygon = vec![center, a];
            polygon.extend(arc_interior_points(center, n, [-n[0], -n[1]], h, direction));
            polygon.push(b);
            push_polygon(polygons, polygon);
        }
    }
}

fn expand_stroke(
    subpaths: &[PathSubpathV2],
    width: f64,
    join: LineJoin,
    cap: LineCap,
) -> Vec<Vec<[f64; 2]>> {
    let mut polygons: Vec<Vec<[f64; 2]>> = Vec::new();
    let h = width * 0.5;
    if h <= 0.0 || !h.is_finite() {
        return polygons;
    }
    for sub in subpaths {
        let points = dedupe_polyline(&sub.points, sub.closed);
        let count = points.len();
        if count < 2 {
            continue;
        }
        let closed = sub.closed;
        let seg_count = if closed { count } else { count - 1 };
        let mut dirs: Vec<[f64; 2]> = Vec::with_capacity(seg_count);
        for i in 0..seg_count {
            let a = points[i];
            let b = points[(i + 1) % count];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = sqrt_f64((dx * dx + dy * dy).max(0.0));
            if len <= EPS {
                dirs.push([0.0, 0.0]);
                continue;
            }
            let ux = dx / len;
            let uy = dy / len;
            dirs.push([ux, uy]);
            let nx = -uy * h;
            let ny = ux * h;
            let quad = vec![
                [a[0] + nx, a[1] + ny],
                [b[0] + nx, b[1] + ny],
                [b[0] - nx, b[1] - ny],
                [a[0] - nx, a[1] - ny],
            ];
            push_polygon(&mut polygons, quad);
        }
        let join_pairs = if closed {
            seg_count
        } else {
            seg_count.saturating_sub(1)
        };
        for i in 0..join_pairs {
            let next = (i + 1) % seg_count;
            let d0 = dirs[i];
            let d1 = dirs[next];
            if d0 == [0.0, 0.0] || d1 == [0.0, 0.0] {
                continue;
            }
            let cross = d0[0] * d1[1] - d0[1] * d1[0];
            if cross.abs() <= EPS {
                continue;
            }
            let vertex = points[(i + 1) % count];
            add_join(&mut polygons, vertex, d0, d1, cross, h, join);
        }
        if !closed && seg_count >= 1 {
            let d_first = dirs[0];
            let d_last = dirs[seg_count - 1];
            if d_first != [0.0, 0.0] {
                add_cap(&mut polygons, points[0], [-d_first[0], -d_first[1]], h, cap);
            }
            if d_last != [0.0, 0.0] {
                add_cap(&mut polygons, points[count - 1], d_last, h, cap);
            }
        }
    }
    polygons
}

fn polygons_to_segments(polygons: &[Vec<[f64; 2]>]) -> Vec<PathSegment> {
    let mut segments = Vec::new();
    for polygon in polygons {
        let count = polygon.len();
        for i in 0..count {
            let a = polygon[i];
            let b = polygon[(i + 1) % count];
            if (a[0] - b[0]).abs() <= TINY && (a[1] - b[1]).abs() <= TINY {
                continue;
            }
            segments.push(PathSegment { a, b });
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    fn subpath(points: &[[f64; 2]], closed: bool) -> PathSubpathV2 {
        PathSubpathV2 {
            points: points.to_vec(),
            closed,
        }
    }

    fn draw_default(path: u32) -> DrawPathV2 {
        DrawPathV2 {
            path,
            fill: Some([255, 255, 255, 255]),
            stroke: Some([255, 0, 0, 255]),
            stroke_width: 2.0,
            join: LineJoin::Miter,
            cap: LineCap::Butt,
            dash: Vec::new(),
            dash_offset: 0.0,
            trim_start: 0.0,
            trim_end: 1.0,
            opacity: 255,
        }
    }

    #[test]
    fn join_and_cap_tokens_and_bytes_round_trip() {
        for join in [LineJoin::Miter, LineJoin::Round, LineJoin::Bevel] {
            assert_eq!(LineJoin::from_u8(join.to_u8()), Some(join));
            assert_eq!(LineJoin::parse_token(join.token()), Some(join));
        }
        for cap in [LineCap::Butt, LineCap::Round, LineCap::Square] {
            assert_eq!(LineCap::from_u8(cap.to_u8()), Some(cap));
            assert_eq!(LineCap::parse_token(cap.token()), Some(cap));
        }
        assert_eq!(LineJoin::from_u8(9), None);
        assert_eq!(LineCap::from_u8(9), None);
        assert_eq!(LineJoin::parse_token("nope"), None);
        assert_eq!(LineCap::parse_token("nope"), None);
    }

    #[test]
    fn path_validation_rejects_bad_subpaths() {
        assert!(PathV2::new(0, Vec::new()).is_err());
        assert!(PathV2::new(0, vec![subpath(&[[0.0, 0.0]], false)]).is_err());
        assert!(PathV2::new(0, vec![subpath(&[[0.0, 0.0], [f64::NAN, 1.0]], false)]).is_err());
        let path = PathV2::new(0, vec![subpath(&[[0.0, 0.0], [4.0, 0.0]], false)]);
        assert!(path.is_ok());
        if let Ok(mut path) = path {
            path.subpaths[0].points[1][0] = 5.0;
            assert!(path.validate().is_err());
        }
    }

    #[test]
    fn path_hash_is_deterministic_and_depends_on_content() -> Result<(), PathError> {
        let a = PathV2::new(0, vec![subpath(&[[0.0, 0.0], [4.0, 0.0]], false)])?;
        let b = PathV2::new(0, vec![subpath(&[[0.0, 0.0], [4.0, 0.0]], false)])?;
        let c = PathV2::new(0, vec![subpath(&[[0.0, 0.0], [5.0, 0.0]], false)])?;
        assert_eq!(a.sha256, b.sha256);
        assert_ne!(a.sha256, c.sha256);
        assert_eq!(a.sha256.len(), 32);
        Ok(())
    }

    #[test]
    fn morph_paths_interpolates_and_validates_topology() -> Result<(), PathError> {
        let from = PathV2::new(3, vec![subpath(&[[0.0, 0.0], [10.0, 0.0]], false)])?;
        let closed = PathV2::new(3, vec![subpath(&[[0.0, 4.0], [10.0, 10.0]], true)])?;
        // Closed flag mismatch is rejected.
        assert!(morph_paths(&from, &closed, 0.5).is_err());
        let to = PathV2::new(3, vec![subpath(&[[0.0, 4.0], [10.0, 10.0]], false)])?;
        let half = morph_paths(&from, &to, 0.5)?;
        assert_eq!(half.id, 3);
        assert_eq!(half.subpaths[0].points, vec![[0.0, 2.0], [10.0, 5.0]]);
        let start = morph_paths(&from, &to, 0.0)?;
        assert_eq!(start.subpaths, from.subpaths);
        let end = morph_paths(&from, &to, 1.0)?;
        assert_eq!(end.subpaths, to.subpaths);
        assert!(morph_paths(&from, &to, f64::NAN).is_err());

        let different_points = PathV2::new(
            0,
            vec![subpath(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], false)],
        )?;
        assert!(morph_paths(&from, &different_points, 0.5).is_err());
        let different_subpath_count = PathV2::new(
            0,
            vec![
                subpath(&[[0.0, 0.0], [1.0, 0.0]], false),
                subpath(&[[2.0, 0.0], [3.0, 0.0]], false),
            ],
        )?;
        assert!(morph_paths(&from, &different_subpath_count, 0.5).is_err());
        Ok(())
    }

    #[test]
    fn draw_path_validation_rejects_bad_parameters() {
        let mut draw = draw_default(0);
        draw.stroke_width = -1.0;
        assert!(draw.validate().is_err());
        let mut draw = draw_default(0);
        draw.stroke_width = f64::INFINITY;
        assert!(draw.validate().is_err());
        let mut draw = draw_default(0);
        draw.dash = vec![4.0, 2.0, 1.0];
        assert!(draw.validate().is_err());
        let mut draw = draw_default(0);
        draw.dash = vec![4.0, 0.0];
        assert!(draw.validate().is_err());
        let mut draw = draw_default(0);
        draw.dash_offset = f64::NAN;
        assert!(draw.validate().is_err());
        let mut draw = draw_default(0);
        draw.trim_start = -0.1;
        assert!(draw.validate().is_err());
        let mut draw = draw_default(0);
        draw.trim_end = 1.2;
        assert!(draw.validate().is_err());
        let mut draw = draw_default(0);
        draw.trim_start = 0.8;
        draw.trim_end = 0.2;
        assert!(draw.validate().is_err());
        assert!(draw_default(0).validate().is_ok());
    }

    #[test]
    fn prepare_path_builds_fill_edges_and_bounds() -> Result<(), String> {
        let path = PathV2::new(
            0,
            vec![subpath(
                &[[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0]],
                true,
            )],
        )
        .map_err(|error| error.message)?;
        let mut draw = draw_default(0);
        draw.stroke = None;
        let prepared = prepare_path(&path, &draw)?;
        assert_eq!(prepared.fill_segments.len(), 4);
        assert!(prepared.stroke_segments.is_empty());
        assert_eq!(prepared.bounds, [2.0, 2.0, 8.0, 8.0]);
        assert_ne!(winding_number(&prepared.fill_segments, 5.0, 5.0), 0);
        assert_eq!(winding_number(&prepared.fill_segments, 1.0, 5.0), 0);
        Ok(())
    }

    #[test]
    fn prepare_path_expands_stroke_with_caps_and_joins() -> Result<(), String> {
        let path = PathV2::new(0, vec![subpath(&[[2.0, 5.0], [10.0, 5.0]], false)])
            .map_err(|error| error.message)?;
        let mut butt = draw_default(0);
        butt.fill = None;
        butt.stroke_width = 2.0;
        butt.cap = LineCap::Butt;
        let prepared = prepare_path(&path, &butt)?;
        // One segment quad = 4 edges.
        assert_eq!(prepared.stroke_segments.len(), 4);
        assert_eq!(prepared.bounds, [2.0, 4.0, 10.0, 6.0]);

        let mut square = butt.clone();
        square.cap = LineCap::Square;
        let prepared = prepare_path(&path, &square)?;
        assert_eq!(prepared.bounds, [1.0, 4.0, 11.0, 6.0]);

        let mut round = butt.clone();
        round.cap = LineCap::Round;
        let prepared = prepare_path(&path, &round)?;
        assert!(prepared.stroke_segments.len() > 4);
        assert!(prepared.bounds[0] < 2.0 && prepared.bounds[0] > 0.9);
        assert!(prepared.bounds[2] > 10.0 && prepared.bounds[2] < 11.1);

        // A 90-degree corner exercises join expansion variants.
        let corner = PathV2::new(
            0,
            vec![subpath(&[[2.0, 2.0], [10.0, 2.0], [10.0, 10.0]], false)],
        )
        .map_err(|error| error.message)?;
        let mut bevel = butt.clone();
        bevel.join = LineJoin::Bevel;
        let bevel_prepared = prepare_path(&corner, &bevel)?;
        let mut miter = butt.clone();
        miter.join = LineJoin::Miter;
        let miter_prepared = prepare_path(&corner, &miter)?;
        let mut round_join = butt;
        round_join.join = LineJoin::Round;
        let round_prepared = prepare_path(&corner, &round_join)?;
        // Miter reaches (11, 1); bevel cuts the corner at (11, 1)? Both have
        // distinct edge counts: bevel 3, miter 4, round larger.
        assert!(round_prepared.stroke_segments.len() > miter_prepared.stroke_segments.len());
        assert!(miter_prepared.stroke_segments.len() >= bevel_prepared.stroke_segments.len());
        assert_eq!(miter_prepared.bounds[2], 11.0);
        assert_eq!(miter_prepared.bounds[1], 1.0);
        Ok(())
    }

    #[test]
    fn prepare_path_applies_dash_offset_and_trim() -> Result<(), String> {
        let path = PathV2::new(0, vec![subpath(&[[0.0, 0.0], [10.0, 0.0]], false)])
            .map_err(|error| error.message)?;
        let mut draw = draw_default(0);
        draw.fill = None;
        draw.stroke_width = 2.0;
        draw.cap = LineCap::Butt;
        let mut dashed = draw.clone();
        dashed.dash = vec![2.0, 2.0];
        dashed.dash_offset = 1.0;
        let prepared = prepare_path(&path, &dashed)?;
        assert!(!prepared.stroke_segments.is_empty());
        assert!(prepared.bounds[0].abs() <= 1e-9);
        assert!(prepared.bounds[2] >= 9.0 - 1e-9);
        // Pattern position at path distance s is `(dash_offset + s) mod 4`, so a
        // dash offset of 1 starts 1 px into the 2-on pattern: covered [0,1],
        // [3,5], [7,9].
        let in_segment = |x: f64, segments: &[PathSegment]| winding_number(segments, x, 0.0) != 0;
        let segments = &prepared.stroke_segments;
        assert!(in_segment(0.5, segments));
        assert!(!in_segment(1.5, segments));
        assert!(in_segment(3.5, segments));
        assert!(!in_segment(5.5, segments));
        assert!(in_segment(7.5, segments));
        assert!(!in_segment(9.5, segments));

        let mut trimmed = draw;
        trimmed.trim_start = 0.0;
        trimmed.trim_end = 0.5;
        let prepared = prepare_path(&path, &trimmed)?;
        assert_eq!(prepared.bounds, [0.0, -1.0, 5.0, 1.0]);
        assert_ne!(winding_number(&prepared.stroke_segments, 2.0, 0.0), 0);
        assert_eq!(winding_number(&prepared.stroke_segments, 7.0, 0.0), 0);

        let mut zero_trim = trimmed;
        zero_trim.trim_end = 0.0;
        let prepared = prepare_path(&path, &zero_trim)?;
        assert!(prepared.fill_segments.is_empty());
        assert!(prepared.stroke_segments.is_empty());
        assert_eq!(prepared.bounds, [0.0, 0.0, 0.0, 0.0]);
        Ok(())
    }
}
