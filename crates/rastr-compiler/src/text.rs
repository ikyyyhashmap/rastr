//! Deterministic declarative typography pass.
//!
//! Text shapes rasterize into premultiplied RGBA buffers that flow through the
//! normal 2D compositor, inheriting element transforms, parenting, opacity,
//! masks, blend modes, and effects. The built-in 8x8 bitmap font
//! (`font8x8`) is used when `font_path` is `None`; when a TrueType/OpenType
//! path is supplied it is parsed with pure-safe `ttf-parser` and outlines are
//! flattened and filled by the deterministic rasterizer in this module.

use crate::composite::{RgbaBuffer, TextAlign};
use crate::spec::CompileError;
use font8x8::{BASIC_FONTS, UnicodeFonts};
use rastr_ir::Rgb;
use std::fs;
use std::path::{Path, PathBuf};
use ttf_parser::{Face, OutlineBuilder};

/// Parameters for rasterizing a text shape into a premultiplied RGBA buffer.
pub struct TextRasterParams<'a> {
    /// Element id, used in error messages.
    pub id: &'a str,
    /// Text content (newlines start new lines).
    pub content: &'a str,
    /// Optional TrueType/OpenType font path (relative paths resolve from `base_dir`).
    pub font_path: Option<&'a str>,
    /// Font size in pixels (`> 0`).
    pub font_size: f64,
    /// Text fill color.
    pub color: Rgb,
    /// Extra glyph spacing in pixels.
    pub letter_spacing: f64,
    /// Line spacing multiplier applied to `font_size`.
    pub line_height: f64,
    /// Horizontal alignment within the element box.
    pub align: TextAlign,
    /// Typewriter reveal progress in `[0, 1]`.
    pub progress: f64,
    /// Element box dimensions `[width, height]`.
    pub dim: [f64; 2],
    /// Directory used to resolve relative font paths.
    pub base_dir: &'a Path,
}

/// Rasterizes a text shape into a premultiplied RGBA buffer of approximately
/// `dim` pixels (rounded to nearest integer, minimum 1x1).
pub fn rasterize_text(params: &TextRasterParams<'_>) -> Result<RgbaBuffer, CompileError> {
    let width = params.dim[0].round().max(1.0) as usize;
    let height = params.dim[1].round().max(1.0) as usize;
    let mut buffer = RgbaBuffer::new(width, height);
    if width == 0 || height == 0 {
        return Ok(buffer);
    }
    let progress = params.progress.clamp(0.0, 1.0);
    let total_chars = params.content.chars().count();
    let visible = if progress >= 1.0 {
        total_chars
    } else if progress <= 0.0 {
        0
    } else {
        (progress * total_chars as f64).floor() as usize
    };
    if visible == 0 {
        return Ok(buffer);
    }
    let visible_text: String = params.content.chars().take(visible).collect();
    let lines: Vec<&str> = if visible_text.is_empty() {
        Vec::new()
    } else {
        visible_text.split('\n').collect()
    };
    let color = [
        f64::from(params.color.0[0]) / 255.0,
        f64::from(params.color.0[1]) / 255.0,
        f64::from(params.color.0[2]) / 255.0,
    ];
    let line_advance = (params.font_size * params.line_height).round().max(1.0);

    if let Some(font_path) = params.font_path {
        let resolved = resolve_font_path(font_path, params.base_dir);
        let bytes = fs::read(&resolved).map_err(|error| CompileError::InvalidShape {
            id: params.id.to_string(),
            message: format!("failed to read font `{}`: {error}", resolved.display()),
        })?;
        let face = Face::parse(&bytes, 0).map_err(|error| CompileError::InvalidShape {
            id: params.id.to_string(),
            message: format!("failed to parse font `{}`: {error}", resolved.display()),
        })?;
        let units_per_em = f64::from(face.units_per_em().max(1));
        let scale = params.font_size / units_per_em;
        let ascent = f64::from(face.ascender()) * scale;
        let line_widths: Vec<f64> = lines
            .iter()
            .map(|line| measure_ttf_line(&face, line, scale, params.letter_spacing))
            .collect();
        for (line_index, line) in lines.iter().enumerate() {
            let line_width = line_widths[line_index];
            let start_x = align_offset(params.align, params.dim[0], line_width);
            let baseline_y = line_index as f64 * line_advance + ascent;
            let mut pen_x = start_x;
            for ch in line.chars() {
                let glyph_id = match face.glyph_index(ch) {
                    Some(id) => id,
                    None => {
                        pen_x += params.font_size * 0.5 + params.letter_spacing;
                        continue;
                    }
                };
                let advance = f64::from(face.glyph_hor_advance(glyph_id).unwrap_or(0)) * scale;
                let mut builder = OutlineCollector::new();
                if face.outline_glyph(glyph_id, &mut builder).is_some() {
                    let contours = builder.finish();
                    for contour in &contours {
                        let transformed: Vec<[f64; 2]> = contour
                            .iter()
                            .map(|point| [pen_x + point[0] * scale, baseline_y - point[1] * scale])
                            .collect();
                        fill_contours(&mut buffer, std::slice::from_ref(&transformed), color, 1.0);
                    }
                }
                pen_x += advance + params.letter_spacing;
            }
        }
    } else {
        let scale = (params.font_size / 8.0).round().max(1.0) as usize;
        let glyph_w = 8 * scale;
        let glyph_h = 8 * scale;
        let line_widths: Vec<f64> = lines
            .iter()
            .map(|line| {
                let count = line.chars().count();
                if count == 0 {
                    0.0
                } else {
                    (count * glyph_w) as f64
                        + (count.saturating_sub(1)) as f64 * params.letter_spacing
                }
            })
            .collect();
        for (line_index, line) in lines.iter().enumerate() {
            let line_width = line_widths[line_index];
            let start_x = align_offset(params.align, params.dim[0], line_width);
            let line_top = (line_index as f64 * line_advance).round();
            let mut pen_x = start_x;
            for ch in line.chars() {
                if let Some(glyph) = BASIC_FONTS.get(ch) {
                    let gx0 = pen_x.round() as i64;
                    let gy0 = line_top as i64;
                    for (row, bits) in glyph.iter().enumerate() {
                        for col in 0..8_usize {
                            if bits & (1_u8 << col) == 0 {
                                continue;
                            }
                            for sy in 0..scale {
                                for sx in 0..scale {
                                    let px = gx0 + (col * scale + sx) as i64;
                                    let py = gy0 + (row * scale + sy) as i64;
                                    if px >= 0
                                        && py >= 0
                                        && (px as usize) < buffer.width
                                        && (py as usize) < buffer.height
                                    {
                                        buffer.set_pixel_straight(
                                            px as usize,
                                            py as usize,
                                            color,
                                            1.0,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    // Consume full cell height even if glyph shorter.
                    let _ = glyph_h;
                }
                pen_x += glyph_w as f64 + params.letter_spacing;
            }
        }
    }
    Ok(buffer)
}

fn align_offset(align: TextAlign, box_width: f64, line_width: f64) -> f64 {
    match align {
        TextAlign::Left => 0.0,
        TextAlign::Center => (box_width - line_width) * 0.5,
        TextAlign::Right => box_width - line_width,
    }
}

fn resolve_font_path(font_path: &str, base_dir: &Path) -> PathBuf {
    let path = Path::new(font_path);
    if path.is_relative() {
        base_dir.join(path)
    } else {
        path.to_path_buf()
    }
}

fn measure_ttf_line(face: &Face<'_>, line: &str, scale: f64, letter_spacing: f64) -> f64 {
    let mut width = 0.0;
    let count = line.chars().count();
    for ch in line.chars() {
        if let Some(glyph_id) = face.glyph_index(ch) {
            width += f64::from(face.glyph_hor_advance(glyph_id).unwrap_or(0)) * scale;
        }
    }
    width + count.saturating_sub(1) as f64 * letter_spacing
}

struct OutlineCollector {
    contours: Vec<Vec<[f64; 2]>>,
    current: Vec<[f64; 2]>,
    start: [f64; 2],
    cursor: [f64; 2],
}

impl OutlineCollector {
    fn new() -> Self {
        Self {
            contours: Vec::new(),
            current: Vec::new(),
            start: [0.0, 0.0],
            cursor: [0.0, 0.0],
        }
    }

    fn finish(mut self) -> Vec<Vec<[f64; 2]>> {
        self.close_contour();
        self.contours
    }

    fn close_contour(&mut self) {
        if self.current.len() >= 2 {
            if self.current.first() != self.current.last() {
                self.current.push(self.start);
            }
            self.contours.push(std::mem::take(&mut self.current));
        } else {
            self.current.clear();
        }
    }
}

impl OutlineBuilder for OutlineCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.close_contour();
        let point = [f64::from(x), f64::from(y)];
        self.start = point;
        self.cursor = point;
        self.current.push(point);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let point = [f64::from(x), f64::from(y)];
        self.current.push(point);
        self.cursor = point;
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let p0 = self.cursor;
        let p1 = [f64::from(x1), f64::from(y1)];
        let p2 = [f64::from(x), f64::from(y)];
        flatten_quad(p0, p1, p2, 0, &mut self.current);
        self.cursor = p2;
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p0 = self.cursor;
        let p1 = [f64::from(x1), f64::from(y1)];
        let p2 = [f64::from(x2), f64::from(y2)];
        let p3 = [f64::from(x), f64::from(y)];
        flatten_cubic(p0, p1, p2, p3, 0, &mut self.current);
        self.cursor = p3;
    }

    fn close(&mut self) {
        self.close_contour();
    }
}

fn flatten_quad(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], depth: u32, out: &mut Vec<[f64; 2]>) {
    const TOLERANCE: f64 = 0.25;
    let mid = [
        0.25 * p0[0] + 0.5 * p1[0] + 0.25 * p2[0],
        0.25 * p0[1] + 0.5 * p1[1] + 0.25 * p2[1],
    ];
    let chord_mid = [(p0[0] + p2[0]) * 0.5, (p0[1] + p2[1]) * 0.5];
    let dx = mid[0] - chord_mid[0];
    let dy = mid[1] - chord_mid[1];
    if depth >= 8 || dx * dx + dy * dy <= TOLERANCE * TOLERANCE {
        out.push(p2);
        return;
    }
    let a = [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5];
    let b = [(p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5];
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

/// Fills closed contours into `buffer` using the nonzero winding rule with
/// straight-alpha `color` and `alpha`.
pub(crate) fn fill_contours(
    buffer: &mut RgbaBuffer,
    contours: &[Vec<[f64; 2]>],
    color: [f64; 3],
    alpha: f64,
) {
    if contours.is_empty() || buffer.is_empty() {
        return;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for contour in contours {
        for point in contour {
            min_x = min_x.min(point[0]);
            min_y = min_y.min(point[1]);
            max_x = max_x.max(point[0]);
            max_y = max_y.max(point[1]);
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return;
    }
    let x0 = (min_x.floor() as i64).max(0);
    let y0 = (min_y.floor() as i64).max(0);
    let x1 = (max_x.ceil() as i64).min(buffer.width as i64);
    let y1 = (max_y.ceil() as i64).min(buffer.height as i64);
    for py in y0..y1 {
        let y = py as f64 + 0.5;
        for px in x0..x1 {
            let x = px as f64 + 0.5;
            let winding = winding_number(contours, x, y);
            let inside = winding != 0;
            if inside {
                buffer.blend_pixel_straight(px as usize, py as usize, color, alpha);
            }
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn params<'a>(content: &'a str, progress: f64, dim: [f64; 2]) -> TextRasterParams<'a> {
        TextRasterParams {
            id: "title",
            content,
            font_path: None,
            font_size: 32.0,
            color: Rgb([255, 255, 255]),
            letter_spacing: 1.0,
            line_height: 1.2,
            align: TextAlign::Left,
            progress,
            dim,
            base_dir: Path::new("."),
        }
    }

    #[test]
    fn text_rasterization_produces_nonempty_alpha_coverage()
    -> Result<(), Box<dyn std::error::Error>> {
        let buffer = rasterize_text(&params("HELLO", 1.0, [256.0, 64.0]))?;
        let covered = buffer.pixels.iter().filter(|p| p[3] > 0.0).count();
        assert!(covered > 50, "expected visible text pixels, got {covered}");
        Ok(())
    }

    #[test]
    fn typewriter_zero_emits_zero_pixels_and_one_matches_full()
    -> Result<(), Box<dyn std::error::Error>> {
        let zero = rasterize_text(&params("RASTR", 0.0, [256.0, 64.0]))?;
        assert!(zero.pixels.iter().all(|p| *p == [0.0; 4]));
        let full = rasterize_text(&params("RASTR", 1.0, [256.0, 64.0]))?;
        let partial = rasterize_text(&params("RASTR", 0.5, [256.0, 64.0]))?;
        let full_covered = full.pixels.iter().filter(|p| p[3] > 0.0).count();
        let partial_covered = partial.pixels.iter().filter(|p| p[3] > 0.0).count();
        assert!(full_covered > partial_covered);
        assert!(partial_covered > 0);
        let full_again = rasterize_text(&params("RASTR", 1.0, [256.0, 64.0]))?;
        assert_eq!(full, full_again);
        Ok(())
    }

    #[test]
    fn identical_text_inputs_produce_byte_identical_rgba() -> Result<(), Box<dyn std::error::Error>>
    {
        let a = rasterize_text(&params("Type\nTest!", 0.75, [200.0, 100.0]))?;
        let b = rasterize_text(&params("Type\nTest!", 0.75, [200.0, 100.0]))?;
        assert_eq!(a, b);
        Ok(())
    }
}
