//! External media assets: raster images, SVG vector paths, and video clips.
//!
//! Images are decoded once per compilation into immutable RGBA buffers, SVG
//! path data is parsed/flattened deterministically, and video frames are
//! extracted one at a time through `ffmpeg` into a deterministic on-disk cache
//! keyed by `(resolved_path, frame_index, mtime, size)`. All compositing runs
//! through the existing affine layer rasterizer.

use crate::composite::{FitMode, RgbaBuffer, SvgStroke};
use crate::math::sqrt_f64;
use crate::spec::CompileError;
use rastr_ir::Rgb;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

/// Decoded immutable RGBA image (straight alpha, 8-bit channels).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Row-major straight-alpha RGBA bytes.
    pub rgba: Vec<[u8; 4]>,
}

/// Maximum decoded video frames retained in memory per [`CompileAssets`].
///
/// Eviction is strictly deterministic LRU over `(resolved_path, frame_index)`
/// and does not affect rendered pixels because evicted frames remain backed by
/// the deterministic on-disk PPM cache.
pub(crate) const MAX_CACHED_VIDEO_FRAMES: usize = 32;

/// Per-compilation immutable asset cache and base directory.
#[derive(Debug, Clone)]
pub struct CompileAssets {
    /// Directory used to resolve relative asset paths.
    pub base_dir: PathBuf,
    images: HashMap<PathBuf, Arc<DecodedImage>>,
    video_frames: HashMap<(PathBuf, u64), Arc<DecodedImage>>,
    video_frame_order: VecDeque<(PathBuf, u64)>,
    video_frame_counts: HashMap<PathBuf, u64>,
    obj_models: HashMap<PathBuf, Arc<crate::scene3d::ObjMesh>>,
    gltf_models: HashMap<PathBuf, Arc<crate::gltf::GltfModel>>,
}

impl CompileAssets {
    /// Creates an asset cache rooted at `base_dir`.
    #[must_use]
    pub fn new(base_dir: PathBuf) -> Self {
        Self {
            base_dir,
            images: HashMap::new(),
            video_frames: HashMap::new(),
            video_frame_order: VecDeque::new(),
            video_frame_counts: HashMap::new(),
            obj_models: HashMap::new(),
            gltf_models: HashMap::new(),
        }
    }

    fn cache_video_frame(&mut self, key: (PathBuf, u64), image: Arc<DecodedImage>) {
        if self.video_frames.contains_key(&key) {
            self.touch_video_frame(&key);
            self.video_frames.insert(key, image);
            return;
        }
        while self.video_frames.len() >= MAX_CACHED_VIDEO_FRAMES {
            if let Some(oldest) = self.video_frame_order.pop_front() {
                self.video_frames.remove(&oldest);
            } else {
                break;
            }
        }
        self.video_frame_order.push_back(key.clone());
        self.video_frames.insert(key, image);
    }

    fn touch_video_frame(&mut self, key: &(PathBuf, u64)) {
        if let Some(pos) = self.video_frame_order.iter().position(|entry| entry == key) {
            self.video_frame_order.remove(pos);
        }
        self.video_frame_order.push_back(key.clone());
    }

    /// Resolves a relative asset path against the scene directory.
    #[must_use]
    pub fn resolve(&self, path: &str) -> PathBuf {
        let candidate = Path::new(path);
        if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.base_dir.join(candidate)
        }
    }
}

/// A parsed SVG subpath: flattened polyline points plus closed flag.
#[derive(Debug, Clone, PartialEq)]
pub struct SvgSubpath {
    /// Flattened points in SVG user coordinates.
    pub points: Vec<[f64; 2]>,
    /// True when the subpath was closed with `Z`/`z`.
    pub closed: bool,
}

/// After Effects-style trim-path window over an SVG path's normalized arc
/// length. `start`/`end`/`offset` are all in `[0, 1]`; the visible arc interval
/// is `[start + offset, end + offset]` wrapped modulo 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgTrim {
    /// Trim window start fraction in `[0, 1]`.
    pub start: f64,
    /// Trim window end fraction in `[0, 1]`.
    pub end: f64,
    /// Circular arc-length offset in `[0, 1]`.
    pub offset: f64,
}

impl SvgTrim {
    /// Identity trim (full path, byte-identical to untrimmed rendering).
    pub const IDENTITY: Self = Self {
        start: 0.0,
        end: 1.0,
        offset: 0.0,
    };

    /// Creates a trim window.
    #[must_use]
    pub fn new(start: f64, end: f64, offset: f64) -> Self {
        Self { start, end, offset }
    }

    /// Returns true when this trim window covers the full path with no shift.
    #[must_use]
    pub fn is_identity(self) -> bool {
        self.start <= 0.0 && self.end >= 1.0 && self.offset.abs() <= 1.0e-12
    }
}

impl Default for SvgTrim {
    fn default() -> Self {
        Self::IDENTITY
    }
}

fn trim_polyline(subpaths: &[SvgSubpath], trim: SvgTrim) -> Vec<SvgSubpath> {
    if trim.is_identity() {
        return subpaths.to_vec();
    }
    let span = (trim.end - trim.start).clamp(0.0, 1.0);
    if span <= 1.0e-12 {
        return Vec::new();
    }
    if span >= 1.0 - 1.0e-12 {
        return subpaths.to_vec();
    }
    let base = (trim.start + trim.offset).rem_euclid(1.0);
    let top = base + span;
    let windows: Vec<[f64; 2]> = if top <= 1.0 {
        vec![[base, top]]
    } else {
        vec![[base, 1.0], [0.0, top - 1.0]]
    };
    let mut total = 0.0_f64;
    for sub in subpaths {
        let count = sub.points.len();
        if count < 2 {
            continue;
        }
        let segments = if sub.closed { count } else { count - 1 };
        for i in 0..segments {
            let a = sub.points[i];
            let b = sub.points[(i + 1) % count];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            total += sqrt_f64((dx * dx + dy * dy).max(0.0));
        }
    }
    if !total.is_finite() || total <= 1.0e-12 {
        return Vec::new();
    }
    let mut out: Vec<SvgSubpath> = Vec::new();
    for window in windows {
        let w0 = window[0];
        let w1 = window[1];
        if w1 <= w0 + 1.0e-15 {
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
                if len <= 1.0e-15 {
                    continue;
                }
                let lo = seg_start.max(w0);
                let hi = seg_end.min(w1);
                if hi <= lo + 1.0e-15 {
                    continue;
                }
                let t0 = ((lo - seg_start) / (seg_end - seg_start)).clamp(0.0, 1.0);
                let t1 = ((hi - seg_start) / (seg_end - seg_start)).clamp(0.0, 1.0);
                let p0 = [a[0] + dx * t0, a[1] + dy * t0];
                let p1 = [a[0] + dx * t1, a[1] + dy * t1];
                if let Some(last) = current.last() {
                    if (last[0] - p0[0]).abs() > 1.0e-12 || (last[1] - p0[1]).abs() > 1.0e-12 {
                        current.push(p0);
                    }
                } else {
                    current.push(p0);
                }
                if let Some(last) = current.last() {
                    if (last[0] - p1[0]).abs() > 1.0e-12 || (last[1] - p1[1]).abs() > 1.0e-12 {
                        current.push(p1);
                    }
                } else {
                    current.push(p1);
                }
            }
            if current.len() >= 2 {
                out.push(SvgSubpath {
                    points: current,
                    closed: false,
                });
            }
        }
    }
    out
}

struct PathScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PathScanner<'a> {
    fn new(data: &'a str) -> Self {
        Self {
            bytes: data.as_bytes(),
            pos: 0,
        }
    }

    fn skip_separators(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() || b == b',' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn at_end(&mut self) -> bool {
        self.skip_separators();
        self.pos >= self.bytes.len()
    }

    fn peek_command(&mut self) -> Option<char> {
        self.skip_separators();
        self.bytes
            .get(self.pos)
            .copied()
            .filter(|b| b.is_ascii_alphabetic())
            .map(char::from)
    }

    fn take_command(&mut self) -> Result<char, String> {
        self.skip_separators();
        let byte = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| "unexpected end of SVG path".to_string())?;
        self.pos += 1;
        Ok(char::from(byte))
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        self.skip_separators();
        let start = self.pos;
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
            self.pos += 1;
        }
        let mut digits = 0;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
            digits += 1;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
                digits += 1;
            }
        }
        if digits == 0 {
            return Err(format!("expected number at byte {}", start));
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            let exp_start = self.pos;
            self.pos += 1;
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let exp_digits_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_digits_start {
                self.pos = exp_start;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "SVG path is not valid UTF-8".to_string())?;
        let value: f64 = text
            .parse()
            .map_err(|_| format!("invalid number `{text}` at byte {start}"))?;
        if !value.is_finite() {
            return Err(format!("non-finite number `{text}` in SVG path"));
        }
        Ok(value)
    }
}

/// Parses standard SVG path commands (`M`, `L`, `H`, `V`, `C`, `Q`, `Z` and
/// relative lowercase forms) into flattened subpaths.
pub fn parse_svg_path(data: &str) -> Result<Vec<SvgSubpath>, String> {
    let mut scanner = PathScanner::new(data);
    let mut subpaths: Vec<SvgSubpath> = Vec::new();
    let mut current: Vec<[f64; 2]> = Vec::new();
    let mut cursor = [0.0_f64, 0.0_f64];
    let mut start = [0.0_f64, 0.0_f64];
    let mut last_command: Option<char> = None;

    let push_current = |subpaths: &mut Vec<SvgSubpath>, current: &mut Vec<[f64; 2]>| {
        if !current.is_empty() {
            subpaths.push(SvgSubpath {
                points: std::mem::take(current),
                closed: false,
            });
        }
    };

    while !scanner.at_end() {
        let command = if let Some(_cmd) = scanner.peek_command() {
            scanner.take_command()?
        } else {
            last_command.ok_or_else(|| "SVG path must begin with a command".to_string())?
        };
        let relative = command.is_ascii_lowercase();
        let upper = command.to_ascii_uppercase();
        match upper {
            'M' => {
                let x = scanner.parse_number()?;
                let y = scanner.parse_number()?;
                let point = if relative {
                    [cursor[0] + x, cursor[1] + y]
                } else {
                    [x, y]
                };
                push_current(&mut subpaths, &mut current);
                current.push(point);
                cursor = point;
                start = point;
                last_command = Some(if relative { 'l' } else { 'L' });
                // Implicit subsequent pairs are line-to commands.
                while !scanner.at_end() && scanner.peek_command().is_none() {
                    let lx = scanner.parse_number()?;
                    let ly = scanner.parse_number()?;
                    let next = if relative {
                        [cursor[0] + lx, cursor[1] + ly]
                    } else {
                        [lx, ly]
                    };
                    current.push(next);
                    cursor = next;
                }
                continue;
            }
            'L' => {
                let x = scanner.parse_number()?;
                let y = scanner.parse_number()?;
                let point = if relative {
                    [cursor[0] + x, cursor[1] + y]
                } else {
                    [x, y]
                };
                current.push(point);
                cursor = point;
            }
            'H' => {
                let x = scanner.parse_number()?;
                let point = if relative {
                    [cursor[0] + x, cursor[1]]
                } else {
                    [x, cursor[1]]
                };
                current.push(point);
                cursor = point;
            }
            'V' => {
                let y = scanner.parse_number()?;
                let point = if relative {
                    [cursor[0], cursor[1] + y]
                } else {
                    [cursor[0], y]
                };
                current.push(point);
                cursor = point;
            }
            'C' => {
                let x1 = scanner.parse_number()?;
                let y1 = scanner.parse_number()?;
                let x2 = scanner.parse_number()?;
                let y2 = scanner.parse_number()?;
                let x = scanner.parse_number()?;
                let y = scanner.parse_number()?;
                let p1 = if relative {
                    [cursor[0] + x1, cursor[1] + y1]
                } else {
                    [x1, y1]
                };
                let p2 = if relative {
                    [cursor[0] + x2, cursor[1] + y2]
                } else {
                    [x2, y2]
                };
                let p3 = if relative {
                    [cursor[0] + x, cursor[1] + y]
                } else {
                    [x, y]
                };
                flatten_cubic(cursor, p1, p2, p3, 0, &mut current);
                cursor = p3;
            }
            'Q' => {
                let x1 = scanner.parse_number()?;
                let y1 = scanner.parse_number()?;
                let x = scanner.parse_number()?;
                let y = scanner.parse_number()?;
                let p1 = if relative {
                    [cursor[0] + x1, cursor[1] + y1]
                } else {
                    [x1, y1]
                };
                let p2 = if relative {
                    [cursor[0] + x, cursor[1] + y]
                } else {
                    [x, y]
                };
                flatten_quad(cursor, p1, p2, 0, &mut current);
                cursor = p2;
            }
            'Z' => {
                if !current.is_empty() {
                    if current.first() != current.last() {
                        current.push(start);
                    }
                    let closed_points = std::mem::take(&mut current);
                    subpaths.push(SvgSubpath {
                        points: closed_points,
                        closed: true,
                    });
                }
                cursor = start;
                last_command = Some(if relative { 'z' } else { 'Z' });
                continue;
            }
            other => {
                return Err(format!(
                    "unsupported SVG path command `{other}`; supported: M, L, H, V, C, Q, Z"
                ));
            }
        }
        last_command = Some(if relative {
            upper.to_ascii_lowercase()
        } else {
            upper
        });
    }
    push_current(&mut subpaths, &mut current);
    if subpaths.is_empty() {
        return Err("SVG path contains no drawable commands".to_string());
    }
    Ok(subpaths)
}

fn midpoint(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
}

fn distance_point_line(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-18 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return (dx * dx + dy * dy).max(0.0);
    }
    let cross = (p[0] - a[0]) * vy - (p[1] - a[1]) * vx;
    (cross * cross) / len2
}

fn flatten_quad(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], depth: u32, out: &mut Vec<[f64; 2]>) {
    const TOLERANCE: f64 = 0.25;
    let mid = [
        0.25 * p0[0] + 0.5 * p1[0] + 0.25 * p2[0],
        0.25 * p0[1] + 0.5 * p1[1] + 0.25 * p2[1],
    ];
    let chord_mid = midpoint(p0, p2);
    let dx = mid[0] - chord_mid[0];
    let dy = mid[1] - chord_mid[1];
    if depth >= 8 || dx * dx + dy * dy <= TOLERANCE * TOLERANCE {
        out.push(p2);
        return;
    }
    let a = midpoint(p0, p1);
    let b = midpoint(p1, p2);
    flatten_quad(p0, a, mid, depth + 1, out);
    flatten_quad(mid, b, p2, depth + 1, out);
}

fn flatten_cubic(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    depth: u32,
    out: &mut Vec<[f64; 2]>,
) {
    const TOLERANCE: f64 = 0.25;
    let d1 = distance_point_line(p1, p0, p3);
    let d2 = distance_point_line(p2, p0, p3);
    if depth >= 8 || d1.max(d2) <= TOLERANCE {
        out.push(p3);
        return;
    }
    let p01 = midpoint(p0, p1);
    let p12 = midpoint(p1, p2);
    let p23 = midpoint(p2, p3);
    let p012 = midpoint(p01, p12);
    let p123 = midpoint(p12, p23);
    let p0123 = midpoint(p012, p123);
    flatten_cubic(p0, p01, p012, p0123, depth + 1, out);
    flatten_cubic(p0123, p123, p23, p3, depth + 1, out);
}

fn winding_number(contours: &[Vec<[f64; 2]>], x: f64, y: f64) -> i32 {
    let mut winding = 0_i32;
    for contour in contours {
        if contour.len() < 2 {
            continue;
        }
        let mut j = contour.len() - 1;
        for i in 0..contour.len() {
            let a = contour[j];
            let b = contour[i];
            if a[1] <= y {
                if b[1] > y && edge_cross(a, b, x, y) > 0.0 {
                    winding += 1;
                }
            } else if b[1] <= y && edge_cross(a, b, x, y) < 0.0 {
                winding -= 1;
            }
            j = i;
        }
    }
    winding
}

fn edge_cross(a: [f64; 2], b: [f64; 2], x: f64, y: f64) -> f64 {
    (b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])
}

/// Rasterizes SVG path data into a premultiplied RGBA buffer fitted to `dim`
/// (contain fit preserving aspect ratio; fill uses nonzero winding, optional
/// stroke uses a circular pixel-space pen of `stroke.width` element pixels).
pub fn render_svg_path(
    id: &str,
    data: &str,
    fill: Option<Rgb>,
    stroke: Option<SvgStroke>,
    dim: [f64; 2],
) -> Result<RgbaBuffer, CompileError> {
    render_svg_path_trimmed(id, data, fill, stroke, dim, SvgTrim::IDENTITY)
}

/// Rasterizes SVG path data with an After Effects-style trim-path window
/// over normalized arc length (`[start, end]` shifted by `offset`, wrapping
/// modulo 1). The identity trim is bit-identical to [`render_svg_path`].
pub fn render_svg_path_trimmed(
    id: &str,
    data: &str,
    fill: Option<Rgb>,
    stroke: Option<SvgStroke>,
    dim: [f64; 2],
    trim: SvgTrim,
) -> Result<RgbaBuffer, CompileError> {
    let parsed = parse_svg_path(data).map_err(|message| CompileError::InvalidShape {
        id: id.to_string(),
        message: format!("invalid SVG path: {message}"),
    })?;
    let subpaths = trim_polyline(&parsed, trim);
    let width = dim[0].round().max(1.0) as usize;
    let height = dim[1].round().max(1.0) as usize;
    let mut buffer = RgbaBuffer::new(width, height);
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    // Fit bounds come from the original untrimmed path so trim-path
    // animation draws in place instead of rescaling every frame.
    for sub in &parsed {
        for point in &sub.points {
            min_x = min_x.min(point[0]);
            min_y = min_y.min(point[1]);
            max_x = max_x.max(point[0]);
            max_y = max_y.max(point[1]);
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return Ok(buffer);
    }
    let svg_w = max_x - min_x;
    let svg_h = max_y - min_y;
    let scale = if svg_w > 1e-12 && svg_h > 1e-12 {
        (dim[0] / svg_w).min(dim[1] / svg_h)
    } else if svg_w > 1e-12 {
        dim[0] / svg_w
    } else if svg_h > 1e-12 {
        dim[1] / svg_h
    } else {
        1.0
    };
    let offset_x = (dim[0] - svg_w * scale) * 0.5;
    let offset_y = (dim[1] - svg_h * scale) * 0.5;
    let transformed: Vec<Vec<[f64; 2]>> = subpaths
        .iter()
        .map(|sub| {
            sub.points
                .iter()
                .map(|p| {
                    [
                        (p[0] - min_x) * scale + offset_x,
                        (p[1] - min_y) * scale + offset_y,
                    ]
                })
                .collect()
        })
        .collect();
    if let Some(fill_rgb) = fill {
        let color = [
            f64::from(fill_rgb.0[0]) / 255.0,
            f64::from(fill_rgb.0[1]) / 255.0,
            f64::from(fill_rgb.0[2]) / 255.0,
        ];
        for py in 0..height {
            let y = py as f64 + 0.5;
            for px in 0..width {
                let x = px as f64 + 0.5;
                if winding_number(&transformed, x, y) != 0 {
                    buffer.set_pixel_straight(px, py, color, 1.0);
                }
            }
        }
    }
    if let Some(stroke) = stroke {
        if stroke.width > 0.0 {
            let color = [
                f64::from(stroke.color.0[0]) / 255.0,
                f64::from(stroke.color.0[1]) / 255.0,
                f64::from(stroke.color.0[2]) / 255.0,
            ];
            let half = stroke.width * 0.5;
            for py in 0..height {
                let y = py as f64 + 0.5;
                for px in 0..width {
                    let x = px as f64 + 0.5;
                    let mut near = false;
                    for (sub, pts) in subpaths.iter().zip(transformed.iter()) {
                        let count = pts.len();
                        if count < 2 {
                            continue;
                        }
                        let segments = if sub.closed { count } else { count - 1 };
                        for i in 0..segments {
                            let a = pts[i];
                            let b = pts[(i + 1) % count];
                            if distance_to_segment([x, y], a, b) <= half {
                                near = true;
                                break;
                            }
                        }
                        if near {
                            break;
                        }
                    }
                    if near {
                        buffer.blend_pixel_straight(px, py, color, 1.0);
                    }
                }
            }
        }
    }
    Ok(buffer)
}

/// Computes the exact contain-fit transform used by
/// [`render_svg_path_trimmed`] over flattened geometry bounds: uniform scale
/// preserving aspect ratio plus centering offsets `(scale, offset_x, offset_y)`.
fn svg_contain_fit(
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    dim: [f64; 2],
) -> (f64, f64, f64) {
    let svg_w = max_x - min_x;
    let svg_h = max_y - min_y;
    let scale = if svg_w > 1e-12 && svg_h > 1e-12 {
        (dim[0] / svg_w).min(dim[1] / svg_h)
    } else if svg_w > 1e-12 {
        dim[0] / svg_w
    } else if svg_h > 1e-12 {
        dim[1] / svg_h
    } else {
        1.0
    };
    let offset_x = (dim[0] - svg_w * scale) * 0.5;
    let offset_y = (dim[1] - svg_h * scale) * 0.5;
    (scale, offset_x, offset_y)
}

/// Fits flattened SVG subpaths into the `dim` box with the exact contain-fit
/// transform (uniform scale preserving aspect ratio, centered) used by
/// [`render_svg_path_trimmed`]. Empty input returns an empty vector.
#[must_use]
pub fn fit_svg_subpaths(subpaths: &[SvgSubpath], dim: [f64; 2]) -> Vec<SvgSubpath> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for sub in subpaths {
        for point in &sub.points {
            min_x = min_x.min(point[0]);
            min_y = min_y.min(point[1]);
            max_x = max_x.max(point[0]);
            max_y = max_y.max(point[1]);
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return Vec::new();
    }
    let (scale, offset_x, offset_y) = svg_contain_fit(min_x, min_y, max_x, max_y, dim);
    subpaths
        .iter()
        .map(|sub| SvgSubpath {
            points: sub
                .points
                .iter()
                .map(|point| {
                    [
                        (point[0] - min_x) * scale + offset_x,
                        (point[1] - min_y) * scale + offset_y,
                    ]
                })
                .collect(),
            closed: sub.closed,
        })
        .collect()
}

/// Fits flattened [`rastr_ir::path::PathSubpathV2`] geometry into the `dim`
/// box with the exact contain-fit transform used by
/// [`render_svg_path_trimmed`]. Empty input returns an empty vector.
#[must_use]
pub fn fit_path_subpaths(
    subpaths: &[rastr_ir::path::PathSubpathV2],
    dim: [f64; 2],
) -> Vec<rastr_ir::path::PathSubpathV2> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for sub in subpaths {
        for point in &sub.points {
            min_x = min_x.min(point[0]);
            min_y = min_y.min(point[1]);
            max_x = max_x.max(point[0]);
            max_y = max_y.max(point[1]);
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return Vec::new();
    }
    let (scale, offset_x, offset_y) = svg_contain_fit(min_x, min_y, max_x, max_y, dim);
    subpaths
        .iter()
        .map(|sub| rastr_ir::path::PathSubpathV2 {
            points: sub
                .points
                .iter()
                .map(|point| {
                    [
                        (point[0] - min_x) * scale + offset_x,
                        (point[1] - min_y) * scale + offset_y,
                    ]
                })
                .collect(),
            closed: sub.closed,
        })
        .collect()
}

fn distance_to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-18 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return sqrt_f64((dx * dx + dy * dy).max(0.0));
    }
    let t = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2).clamp(0.0, 1.0);
    let cx = a[0] + vx * t;
    let cy = a[1] + vy * t;
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    sqrt_f64((dx * dx + dy * dy).max(0.0))
}

/// Loads (and caches) a PNG/JPEG image asset as RGBA bytes.
pub fn load_image(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
) -> Result<Arc<DecodedImage>, CompileError> {
    let resolved = assets.resolve(path);
    if let Some(image) = assets.images.get(&resolved) {
        return Ok(Arc::clone(image));
    }
    let bytes = fs::read(&resolved).map_err(|error| CompileError::InvalidShape {
        id: id.to_string(),
        message: format!("failed to read image `{}`: {error}", resolved.display()),
    })?;
    let decoded = image::load_from_memory(&bytes).map_err(|error| CompileError::InvalidShape {
        id: id.to_string(),
        message: format!("failed to decode image `{}`: {error}", resolved.display()),
    })?;
    let rgba = decoded.to_rgba8();
    let width = rgba.width() as usize;
    let height = rgba.height() as usize;
    if width == 0 || height == 0 {
        return Err(CompileError::InvalidShape {
            id: id.to_string(),
            message: format!("image `{}` has zero dimensions", resolved.display()),
        });
    }
    let pixels: Vec<[u8; 4]> = rgba.pixels().map(|p| p.0).collect();
    let image = Arc::new(DecodedImage {
        width,
        height,
        rgba: pixels,
    });
    assets.images.insert(resolved, Arc::clone(&image));
    Ok(image)
}

/// Computes the scale and offsets for fitting a source image into `dim`.
pub fn fit_transform(
    out_w: usize,
    out_h: usize,
    src_w: usize,
    src_h: usize,
    fit: FitMode,
) -> (f64, f64, f64, f64) {
    let ow = out_w.max(1) as f64;
    let oh = out_h.max(1) as f64;
    let sw = src_w.max(1) as f64;
    let sh = src_h.max(1) as f64;
    let (scale_x, scale_y) = match fit {
        FitMode::Stretch => (ow / sw, oh / sh),
        FitMode::Contain => {
            let scale = (ow / sw).min(oh / sh);
            (scale, scale)
        }
        FitMode::Cover => {
            let scale = (ow / sw).max(oh / sh);
            (scale, scale)
        }
    };
    let drawn_w = sw * scale_x;
    let drawn_h = sh * scale_y;
    let offset_x = (ow - drawn_w) * 0.5;
    let offset_y = (oh - drawn_h) * 0.5;
    (scale_x, scale_y, offset_x, offset_y)
}

/// Resizes a decoded image into a premultiplied RGBA buffer of `dim` using
/// the requested fit mode and a deterministic bilinear sampler.
pub fn render_image(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
    fit: FitMode,
    dim: [f64; 2],
) -> Result<RgbaBuffer, CompileError> {
    let decoded = load_image(assets, id, path)?;
    Ok(render_decoded_image(&decoded, fit, dim))
}

/// Renders an already-decoded image into a premultiplied RGBA buffer.
#[must_use]
pub fn render_decoded_image(decoded: &DecodedImage, fit: FitMode, dim: [f64; 2]) -> RgbaBuffer {
    let out_w = dim[0].round().max(1.0) as usize;
    let out_h = dim[1].round().max(1.0) as usize;
    let mut buffer = RgbaBuffer::new(out_w, out_h);
    let (scale_x, scale_y, offset_x, offset_y) =
        fit_transform(out_w, out_h, decoded.width, decoded.height, fit);
    for py in 0..out_h {
        let v = py as f64 + 0.5 - offset_y;
        let sy = v / scale_y;
        if sy < 0.0 || sy > decoded.height as f64 {
            continue;
        }
        for px in 0..out_w {
            let u = px as f64 + 0.5 - offset_x;
            let sx = u / scale_x;
            if sx < 0.0 || sx > decoded.width as f64 {
                continue;
            }
            let sample = sample_image_bilinear(decoded, sx, sy);
            buffer.pixels[py * out_w + px] = sample;
        }
    }
    buffer
}

fn sample_image_bilinear(decoded: &DecodedImage, sx: f64, sy: f64) -> [f64; 4] {
    let fx = (sx - 0.5).clamp(0.0, decoded.width.saturating_sub(1) as f64);
    let fy = (sy - 0.5).clamp(0.0, decoded.height.saturating_sub(1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(decoded.width - 1);
    let y1 = (y0 + 1).min(decoded.height - 1);
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;
    let p00 = decoded.rgba[y0 * decoded.width + x0];
    let p10 = decoded.rgba[y0 * decoded.width + x1];
    let p01 = decoded.rgba[y1 * decoded.width + x0];
    let p11 = decoded.rgba[y1 * decoded.width + x1];
    let mut straight = [0.0; 4];
    for channel in 0..4 {
        let top = f64::from(p00[channel]) * (1.0 - tx) + f64::from(p10[channel]) * tx;
        let bottom = f64::from(p01[channel]) * (1.0 - tx) + f64::from(p11[channel]) * tx;
        straight[channel] = (top * (1.0 - ty) + bottom * ty) / 255.0;
    }
    let alpha = straight[3].clamp(0.0, 1.0);
    [
        straight[0] * alpha,
        straight[1] * alpha,
        straight[2] * alpha,
        alpha,
    ]
}

/// Extracts one video frame through `ffmpeg` into a deterministic disk cache
/// keyed by `(resolved_path, frame_index, mtime, size)` and returns it as RGBA.
pub fn load_video_frame(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
    frame_index: u64,
) -> Result<Arc<DecodedImage>, CompileError> {
    let resolved = assets.resolve(path);
    let metadata = fs::metadata(&resolved).map_err(|error| CompileError::InvalidShape {
        id: id.to_string(),
        message: format!("failed to stat video `{}`: {error}", resolved.display()),
    })?;
    if !metadata.is_file() {
        return Err(CompileError::InvalidShape {
            id: id.to_string(),
            message: format!("video asset `{}` is not a file", resolved.display()),
        });
    }
    let key_pair = (resolved.clone(), frame_index);
    if let Some(image) = assets.video_frames.get(&key_pair).cloned() {
        assets.touch_video_frame(&key_pair);
        return Ok(image);
    }
    let modified = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let size = metadata.len();
    let cache_key = video_cache_key(&resolved, frame_index, modified, size);
    let cache_dir = std::env::temp_dir().join("rastr-video-cache");
    fs::create_dir_all(&cache_dir).map_err(|error| CompileError::InvalidShape {
        id: id.to_string(),
        message: format!(
            "failed to create video cache directory `{}`: {error}",
            cache_dir.display()
        ),
    })?;
    let cache_path = cache_dir.join(format!("{cache_key}.ppm"));
    let ppm_bytes = if cache_path.is_file() {
        fs::read(&cache_path).map_err(|error| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "failed to read video cache `{}`: {error}",
                cache_path.display()
            ),
        })?
    } else {
        let extracted = extract_video_frame_ppm(id, &resolved, frame_index)?;
        static NEXT_TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let serial = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let temp_path = cache_dir.join(format!(
            ".tmp-{cache_key}-{}-{serial}.ppm",
            std::process::id()
        ));
        fs::write(&temp_path, &extracted).map_err(|error| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "failed to write video cache `{}`: {error}",
                temp_path.display()
            ),
        })?;
        if let Err(error) = fs::rename(&temp_path, &cache_path) {
            let _ = fs::remove_file(&temp_path);
            if cache_path.is_file() {
                // Another worker stored the identical deterministic frame first.
                fs::read(&cache_path).map_err(|read_error| CompileError::InvalidShape {
                    id: id.to_string(),
                    message: format!(
                        "failed to read video cache `{}`: {read_error}",
                        cache_path.display()
                    ),
                })?
            } else {
                return Err(CompileError::InvalidShape {
                    id: id.to_string(),
                    message: format!(
                        "failed to store video cache `{}`: {error}",
                        cache_path.display()
                    ),
                });
            }
        } else {
            extracted
        }
    };
    let decoded = parse_ppm_rgb(id, &ppm_bytes, &resolved, frame_index)?;
    let image = Arc::new(decoded);
    assets.cache_video_frame(key_pair, Arc::clone(&image));
    Ok(image)
}

fn video_cache_key(path: &Path, frame_index: u64, modified_nanos: u128, size: u64) -> String {
    let mut hasher = Sha256::new();
    hasher.update(path.to_string_lossy().as_bytes());
    hasher.update(frame_index.to_le_bytes());
    hasher.update(modified_nanos.to_le_bytes());
    hasher.update(size.to_le_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{byte:02x}"));
    }
    out
}

fn extract_video_frame_ppm(
    id: &str,
    path: &Path,
    frame_index: u64,
) -> Result<Vec<u8>, CompileError> {
    let video_str = path.to_string_lossy().into_owned();
    let filter = format!("select=eq(n\\,{frame_index})");
    let output = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            &video_str,
            "-vf",
            &filter,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "ppm",
            "-",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|error| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "`ffmpeg` is required to decode video `{video_str}` but could not be started: {error}. Install ffmpeg and ensure it is on PATH."
            ),
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "failed to extract frame {frame_index} from video `{video_str}` (frame out of bounds or decode error): {}",
                stderr.trim()
            ),
        });
    }
    if output.stdout.is_empty() {
        return Err(CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "video `{video_str}` frame {frame_index} is out of bounds (ffmpeg produced no image)"
            ),
        });
    }
    Ok(output.stdout)
}

fn parse_ppm_rgb(
    id: &str,
    bytes: &[u8],
    path: &Path,
    frame_index: u64,
) -> Result<DecodedImage, CompileError> {
    let err = |message: String| CompileError::InvalidShape {
        id: id.to_string(),
        message: format!(
            "invalid PPM extracted from `{}` frame {frame_index}: {message}",
            path.display()
        ),
    };
    let mut pos = 0_usize;
    let next_token = |pos: &mut usize| -> Option<String> {
        loop {
            if *pos >= bytes.len() {
                return None;
            }
            let b = bytes[*pos];
            if b.is_ascii_whitespace() {
                *pos += 1;
                continue;
            }
            if b == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
                continue;
            }
            break;
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        Some(String::from_utf8_lossy(&bytes[start..*pos]).into_owned())
    };
    let magic = next_token(&mut pos).ok_or_else(|| err("missing magic".to_string()))?;
    if magic != "P6" {
        return Err(err(format!("expected P6 magic, found `{magic}`")));
    }
    let width: usize = next_token(&mut pos)
        .ok_or_else(|| err("missing width".to_string()))?
        .parse()
        .map_err(|_| err("invalid width".to_string()))?;
    let height: usize = next_token(&mut pos)
        .ok_or_else(|| err("missing height".to_string()))?
        .parse()
        .map_err(|_| err("invalid height".to_string()))?;
    let maxval: usize = next_token(&mut pos)
        .ok_or_else(|| err("missing maxval".to_string()))?
        .parse()
        .map_err(|_| err("invalid maxval".to_string()))?;
    if maxval != 255 {
        return Err(err(format!("unsupported maxval {maxval}; expected 255")));
    }
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err(err("missing whitespace after maxval".to_string()));
    }
    pos += 1;
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| err("image dimensions overflow".to_string()))?;
    let payload = bytes.get(pos..pos + expected).ok_or_else(|| {
        err(format!(
            "truncated pixel payload (expected {expected} bytes)"
        ))
    })?;
    let mut rgba = Vec::with_capacity(width * height);
    for chunk in payload.chunks_exact(3) {
        rgba.push([chunk[0], chunk[1], chunk[2], 255]);
    }
    Ok(DecodedImage {
        width,
        height,
        rgba,
    })
}

/// Probes the total video frame count via `ffprobe` for `loop_clip` wrapping.
pub fn probe_video_frame_count(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
) -> Result<u64, CompileError> {
    let resolved = assets.resolve(path);
    if let Some(count) = assets.video_frame_counts.get(&resolved) {
        return Ok(*count);
    }
    let video_str = resolved.to_string_lossy().into_owned();
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "default=nw=1:nk=1",
            &video_str,
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|error| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "`ffprobe` is required for looping video `{video_str}` but could not be started: {error}"
            ),
        })?;
    if !output.status.success() {
        return Err(CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "failed to probe video `{video_str}`: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        });
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let parsed = text.parse::<u64>().ok().filter(|count| *count > 0);
    if let Some(count) = parsed {
        assets.video_frame_counts.insert(resolved, count);
        return Ok(count);
    }
    // Fallback: count frames with ffprobe.
    let counted = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=nw=1:nk=1",
            &video_str,
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|error| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!("failed to count frames of `{video_str}`: {error}"),
        })?;
    let count_text = String::from_utf8_lossy(&counted.stdout).trim().to_string();
    let count = count_text
        .parse::<u64>()
        .ok()
        .filter(|count| *count > 0)
        .ok_or_else(|| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "could not determine frame count of video `{video_str}` for loop_clip"
            ),
        })?;
    assets.video_frame_counts.insert(resolved, count);
    Ok(count)
}

/// Selects the source video frame for an element local time, applying
/// `start_frame`, rational `speed`, and optional looping.
#[allow(clippy::too_many_arguments)]
pub fn video_source_frame(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
    start_frame: u64,
    speed: rastr_ir::Rational,
    loop_clip: bool,
    local_time: f64,
    local_range: [u64; 2],
) -> Result<u64, CompileError> {
    let elapsed = local_time - local_range[0] as f64;
    let ticks = (elapsed * f64::from(speed.num) / f64::from(speed.den)).floor() as i64;
    let raw = start_frame as i64 + ticks;
    if loop_clip {
        let total = probe_video_frame_count(assets, id, path)?;
        let total_i64 = i64::try_from(total).map_err(|_| CompileError::InvalidShape {
            id: id.to_string(),
            message: "video frame count does not fit i64".to_string(),
        })?;
        Ok(raw.rem_euclid(total_i64) as u64)
    } else if raw < 0 {
        Err(CompileError::InvalidShape {
            id: id.to_string(),
            message: format!("video `{path}` frame {raw} is out of bounds (negative source frame)"),
        })
    } else {
        Ok(raw as u64)
    }
}

/// Returns true when `path` names a glTF 2.0 `.gltf` or `.glb` model.
#[must_use]
pub fn is_gltf_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".gltf") || lower.ends_with(".glb")
}

/// Loads (and caches) a glTF 2.0 `.gltf` / `.glb` model relative to the scene
/// directory, including decoded PBR material textures.
pub fn load_gltf_model(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
) -> Result<Arc<crate::gltf::GltfModel>, CompileError> {
    let resolved = assets.resolve(path);
    if let Some(model) = assets.gltf_models.get(&resolved) {
        return Ok(Arc::clone(model));
    }
    let bytes = fs::read(&resolved).map_err(|error| CompileError::InvalidShape {
        id: id.to_string(),
        message: format!(
            "failed to read glTF model `{}`: {error}",
            resolved.display()
        ),
    })?;
    let base_dir = resolved.parent().unwrap_or_else(|| Path::new("."));
    let model = crate::gltf::parse_gltf(&bytes, base_dir).map_err(|message| {
        CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "failed to parse glTF model `{}`: {message}",
                resolved.display()
            ),
        }
    })?;
    let model = Arc::new(model);
    assets.gltf_models.insert(resolved, Arc::clone(&model));
    Ok(model)
}

/// Evaluates a cached glTF 2.0 model's animation/skinning/morph targets at an
/// integer frame and rational frame rate, returning the posed mesh.
///
/// Non-glTF paths are rejected explicitly; use [`load_obj_model`] for OBJ.
pub fn evaluate_gltf_mesh(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
    frame: u64,
    fps: rastr_ir::Rational,
) -> Result<Arc<crate::scene3d::ObjMesh>, CompileError> {
    if !is_gltf_path(path) {
        return Err(CompileError::InvalidShape {
            id: id.to_string(),
            message: format!("`{path}` is not a glTF .gltf/.glb asset"),
        });
    }
    let model = load_gltf_model(assets, id, path)?;
    let posed = model
        .evaluate_mesh(frame, fps)
        .map_err(|message| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!("failed to evaluate glTF model `{path}` at frame {frame}: {message}"),
        })?;
    Ok(Arc::new(posed))
}

/// Loads (and caches) an `.obj` or glTF 2.0 model mesh relative to the scene
/// directory.
pub fn load_obj_model(
    assets: &mut CompileAssets,
    id: &str,
    path: &str,
) -> Result<Arc<crate::scene3d::ObjMesh>, CompileError> {
    let resolved = assets.resolve(path);
    if let Some(model) = assets.obj_models.get(&resolved) {
        return Ok(Arc::clone(model));
    }
    if is_gltf_path(path) {
        let gltf = load_gltf_model(assets, id, path)?;
        let mesh = Arc::clone(&gltf.mesh);
        assets.obj_models.insert(resolved, Arc::clone(&mesh));
        return Ok(mesh);
    }
    let source = fs::read_to_string(&resolved).map_err(|error| CompileError::InvalidShape {
        id: id.to_string(),
        message: format!("failed to read OBJ model `{}`: {error}", resolved.display()),
    })?;
    let mesh =
        crate::scene3d::parse_obj(&source).map_err(|message| CompileError::InvalidShape {
            id: id.to_string(),
            message: format!(
                "failed to parse OBJ model `{}`: {message}",
                resolved.display()
            ),
        })?;
    let model = Arc::new(mesh);
    assets.obj_models.insert(resolved, Arc::clone(&model));
    Ok(model)
}

/// Preloads immutable images and OBJ models referenced by the expanded scene
/// and probes looped video frame counts, so parallel worker clones only read
/// cached entries without mutating shared maps.
pub fn preload_scene_assets(
    scene: &crate::spec::NormalizedScene,
    expanded: &[crate::expand::ExpandedElement],
) -> Result<CompileAssets, CompileError> {
    use crate::composite::ShapeSpec;
    let mut assets = CompileAssets::new(scene.base_dir.clone());
    for element in expanded {
        match &element.shape {
            ShapeSpec::Image { path, .. } => {
                let _ = load_image(&mut assets, &element.id, path)?;
            }
            ShapeSpec::Model3d { path, .. } => {
                if is_gltf_path(path) {
                    let _ = load_gltf_model(&mut assets, &element.id, path)?;
                } else {
                    let _ = load_obj_model(&mut assets, &element.id, path)?;
                }
            }
            ShapeSpec::Video {
                path, loop_clip, ..
            } if *loop_clip => {
                let _ = probe_video_frame_count(&mut assets, &element.id, path)?;
            }
            _ => {}
        }
    }
    Ok(assets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_svg_m_l_c_q_z_and_relative_commands() -> Result<(), String> {
        let data = "M 0 0 L 10 0 H 10 V 10 C 10 15, 5 20, 0 20 Q -5 10, 0 0 Z";
        let subpaths = parse_svg_path(data)?;
        assert_eq!(subpaths.len(), 1);
        assert!(subpaths[0].closed);
        assert!(subpaths[0].points.len() > 8);
        let first = subpaths[0].points.first().ok_or("missing first point")?;
        let last = subpaths[0].points.last().ok_or("missing last point")?;
        assert_eq!(*first, [0.0, 0.0]);
        assert_eq!(*last, [0.0, 0.0]);
        let relative = parse_svg_path("m 1 2 l 3 4 h 2 v 1 q 1 1 2 2 z")?;
        assert_eq!(relative.len(), 1);
        assert!(relative[0].closed);
        assert!(relative[0].points.contains(&[1.0, 2.0]));
        assert!(relative[0].points.contains(&[4.0, 6.0]));
        assert!(relative[0].points.contains(&[6.0, 6.0]));
        assert!(relative[0].points.contains(&[6.0, 7.0]));
        Ok(())
    }

    fn tiny_png_bytes() -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let image = image::RgbaImage::from_raw(
            2,
            2,
            vec![
                255, 0, 0, 255, // red
                0, 255, 0, 128, // half-transparent green
                0, 0, 255, 255, // blue
                255, 255, 255, 0, // transparent white
            ],
        )
        .ok_or("bad test image dimensions")?;
        let mut bytes = Vec::new();
        let mut cursor = Cursor::new(&mut bytes);
        image::DynamicImage::ImageRgba8(image).write_to(&mut cursor, image::ImageFormat::Png)?;
        Ok(bytes)
    }

    #[test]
    fn png_round_trip_load_and_fit_math() -> Result<(), Box<dyn std::error::Error>> {
        let bytes = tiny_png_bytes()?;
        let decoded = image::load_from_memory(&bytes)?.to_rgba8();
        assert_eq!(decoded.dimensions(), (2, 2));
        assert_eq!(decoded.get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert_eq!(decoded.get_pixel(1, 1).0, [255, 255, 255, 0]);

        let (sx, sy, ox, oy) = fit_transform(40, 20, 20, 20, FitMode::Contain);
        assert!((sx - 1.0).abs() < 1e-12 && (sy - 1.0).abs() < 1e-12);
        assert!((ox - 10.0).abs() < 1e-12 && oy.abs() < 1e-12);
        let (sx, sy, ox, oy) = fit_transform(40, 20, 20, 20, FitMode::Cover);
        assert!((sx - 2.0).abs() < 1e-12 && (sy - 2.0).abs() < 1e-12);
        assert!(ox.abs() < 1e-12 && (oy + 10.0).abs() < 1e-12);
        let (sx, sy, ox, oy) = fit_transform(40, 20, 20, 20, FitMode::Stretch);
        assert!((sx - 2.0).abs() < 1e-12 && (sy - 1.0).abs() < 1e-12);
        assert!(ox.abs() < 1e-12 && oy.abs() < 1e-12);

        let dir = std::env::temp_dir().join(format!("rastr-asset-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let path = dir.join("logo.png");
        fs::write(&path, &bytes)?;
        let mut assets = CompileAssets::new(dir.clone());
        let img = load_image(&mut assets, "logo", "logo.png")?;
        assert_eq!((img.width, img.height), (2, 2));
        let rendered = render_image(
            &mut assets,
            "logo",
            "logo.png",
            FitMode::Contain,
            [40.0, 20.0],
        )?;
        assert_eq!((rendered.width, rendered.height), (40, 20));
        assert!(rendered.pixels.iter().any(|p| p[3] > 0.0));
        assert!(rendered.pixels.iter().any(|p| p[3] == 0.0)); // letterboxed edges
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn missing_assets_fail_with_explicit_path_errors() -> Result<(), Box<dyn std::error::Error>> {
        let mut assets = CompileAssets::new(PathBuf::from("."));
        let image_error = match load_image(&mut assets, "logo", "definitely-missing.png") {
            Ok(_) => return Err("missing image should fail".into()),
            Err(error) => error.to_string(),
        };
        assert!(image_error.contains("definitely-missing.png"));
        let video_error = match load_video_frame(&mut assets, "clip", "missing-clip.mp4", 0) {
            Ok(_) => return Err("missing video should fail".into()),
            Err(error) => error.to_string(),
        };
        assert!(video_error.contains("missing-clip.mp4"));
        Ok(())
    }

    #[test]
    fn svg_path_rasterizes_fill_and_stroke() -> Result<(), Box<dyn std::error::Error>> {
        let buffer = render_svg_path(
            "icon",
            "M 2 2 L 20 2 L 20 20 L 2 20 Z",
            Some(Rgb([255, 0, 0])),
            Some(SvgStroke {
                color: Rgb([0, 255, 0]),
                width: 2.0,
            }),
            [24.0, 24.0],
        )?;
        assert!(buffer.pixels.iter().any(|p| p[3] > 0.0));
        Ok(())
    }
    #[test]
    fn svg_trim_path_is_deterministic_and_identity_is_bit_identical()
    -> Result<(), Box<dyn std::error::Error>> {
        let data = "M 0 10 L 100 10";
        let stroke = Some(SvgStroke {
            color: Rgb([255, 255, 255]),
            width: 4.0,
        });
        let full = render_svg_path("l", data, None, stroke, [100.0, 20.0])?;
        let identity =
            render_svg_path_trimmed("l", data, None, stroke, [100.0, 20.0], SvgTrim::IDENTITY)?;
        assert_eq!(full, identity);
        assert!(full.pixels.iter().any(|p| p[3] > 0.0));

        let half = render_svg_path_trimmed(
            "l",
            data,
            None,
            stroke,
            [100.0, 20.0],
            SvgTrim::new(0.0, 0.5, 0.0),
        )?;
        let covered =
            |buffer: &RgbaBuffer, x: usize, y: usize| buffer.pixels[y * buffer.width + x][3] > 0.0;
        assert!(covered(&half, 20, 10), "first half segment must be drawn");
        assert!(
            !covered(&half, 80, 10),
            "second half segment must be trimmed"
        );
        let half_count = half.pixels.iter().filter(|p| p[3] > 0.0).count();
        let full_count = full.pixels.iter().filter(|p| p[3] > 0.0).count();
        assert!(half_count > 0 && half_count < full_count);

        // Circular offset shifts the visible window (closed-circuit wrap).
        let shifted = render_svg_path_trimmed(
            "l",
            data,
            None,
            stroke,
            [100.0, 20.0],
            SvgTrim::new(0.0, 0.25, 0.75),
        )?;
        assert!(
            covered(&shifted, 80, 10),
            "offset must move the window to the path tail"
        );
        assert!(!covered(&shifted, 20, 10));

        // Zero-width window draws nothing.
        let empty = render_svg_path_trimmed(
            "l",
            data,
            None,
            stroke,
            [100.0, 20.0],
            SvgTrim::new(0.4, 0.4, 0.0),
        )?;
        assert!(!empty.pixels.iter().any(|p| p[3] > 0.0));

        // Identical calls are bit-identical.
        let half_again = render_svg_path_trimmed(
            "l",
            data,
            None,
            stroke,
            [100.0, 20.0],
            SvgTrim::new(0.0, 0.5, 0.0),
        )?;
        assert_eq!(half, half_again);
        Ok(())
    }

    #[test]
    fn fit_helpers_match_svg_contain_fit_transform() -> Result<(), String> {
        let subpaths = vec![SvgSubpath {
            points: vec![[0.0, 0.0], [10.0, 0.0], [0.0, 20.0]],
            closed: true,
        }];
        let expected = [[25.0, 0.0], [75.0, 0.0], [25.0, 100.0]];
        let fitted = fit_svg_subpaths(&subpaths, [100.0, 100.0]);
        assert_eq!(fitted.len(), 1);
        assert!(fitted[0].closed);
        for (got, want) in fitted[0].points.iter().zip(expected.iter()) {
            assert!(
                (got[0] - want[0]).abs() < 1e-9 && (got[1] - want[1]).abs() < 1e-9,
                "got {got:?} want {want:?}"
            );
        }
        let path_subpaths = vec![rastr_ir::path::PathSubpathV2 {
            points: vec![[0.0, 0.0], [10.0, 0.0], [0.0, 20.0]],
            closed: true,
        }];
        let fitted_path = fit_path_subpaths(&path_subpaths, [100.0, 100.0]);
        assert_eq!(fitted_path.len(), 1);
        assert!(fitted_path[0].closed);
        for (got, want) in fitted_path[0].points.iter().zip(expected.iter()) {
            assert!(
                (got[0] - want[0]).abs() < 1e-9 && (got[1] - want[1]).abs() < 1e-9,
                "got {got:?} want {want:?}"
            );
        }
        assert!(fit_svg_subpaths(&[], [10.0, 10.0]).is_empty());
        assert!(fit_path_subpaths(&[], [10.0, 10.0]).is_empty());

        // The helper matches the placement produced by `render_svg_path_trimmed`.
        let rendered = render_svg_path_trimmed(
            "tri",
            "M 0 0 L 10 0 L 0 20 Z",
            Some(Rgb([255, 255, 255])),
            None,
            [100.0, 100.0],
            SvgTrim::IDENTITY,
        )
        .map_err(|error| error.to_string())?;
        let inside = rendered.pixels[40 * 100 + 40];
        let outside = rendered.pixels[10 * 100 + 10];
        assert!(
            inside[3] > 0.99,
            "inside pixel should be filled: {inside:?}"
        );
        assert!(
            outside[3] < 0.01,
            "outside pixel should be empty: {outside:?}"
        );
        Ok(())
    }
}
