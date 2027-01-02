//! Deterministic declarative typography pass.
//!
//! Text shapes rasterize into premultiplied RGBA buffers that flow through the
//! normal 2D compositor, inheriting element transforms, parenting, opacity,
//! masks, blend modes, and effects. The built-in 8x8 bitmap font
//! (`font8x8`) is used when `font_path` is `None`; when a TrueType/OpenType
//! path is supplied it is parsed with pure-safe `ttf-parser` and outlines are
//! flattened and filled by the deterministic rasterizer in this module.

use crate::composite::{RgbaBuffer, TextAlign, TextAnimator, TextAnimatorUnit, TextOverflow};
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
    /// Ordered fallback font paths tried (in declaration order) when the
    /// primary font has no glyph for a character.
    pub fallback_fonts: &'a [String],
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
    /// Overflow handling for tight boxes.
    pub overflow: TextOverflow,
    /// Per-character/per-word text animators.
    pub animators: &'a [TextAnimator],
    /// Element local time used to sample animator progress channels.
    pub local_time: f64,
    /// Element local frame range used for tween animator progress.
    pub local_range: [u64; 2],
    /// Scene rational frame rate used to evaluate expression channels.
    pub fps: rastr_ir::Rational,
}

impl TextAnimator {
    /// Samples this animator's global progress in `[0, 1]`.
    fn sample_progress(
        &self,
        time: f64,
        range: [u64; 2],
        fps: rastr_ir::Rational,
    ) -> Result<f64, CompileError> {
        crate::eval::sample_anim_scalar(&self.progress, time, range, fps)
            .map(|value| value.clamp(0.0, 1.0))
            .map_err(|message| CompileError::InvalidExpression {
                id: "<text>".to_string(),
                field: "animator.progress".to_string(),
                message,
            })
    }

    fn unit_local_progress(&self, global: f64, unit_index: usize, unit_count: usize) -> f64 {
        if unit_count <= 1 || self.stagger <= 0.0 {
            return global;
        }
        let span = 1.0 + self.stagger * (unit_count - 1) as f64;
        (global * span - unit_index as f64 * self.stagger).clamp(0.0, 1.0)
    }

    /// Samples the optional color-sweep selector channel in `[0, 1]`.
    fn sample_selector_start(
        &self,
        time: f64,
        range: [u64; 2],
        fps: rastr_ir::Rational,
    ) -> Result<Option<f64>, CompileError> {
        let Some(selector) = self.selector_start.as_ref() else {
            return Ok(None);
        };
        crate::eval::sample_anim_scalar(selector, time, range, fps)
            .map(|value| Some(value.clamp(0.0, 1.0)))
            .map_err(|message| CompileError::InvalidExpression {
                id: "<text>".to_string(),
                field: "animator.selector_start".to_string(),
                message,
            })
    }
}

fn animator_color(
    animators: &[TextAnimator],
    char_index: usize,
    total_chars: usize,
    time: f64,
    range: [u64; 2],
    fps: rastr_ir::Rational,
) -> Result<Option<[f64; 3]>, CompileError> {
    let total = total_chars.max(1) as f64;
    let position = (char_index as f64 + 0.5) / total;
    let mut selected = None;
    for animator in animators {
        let start = animator.sample_selector_start(time, range, fps)?;
        let (Some(color), Some(start)) = (animator.selector_color, start) else {
            continue;
        };
        if position >= start {
            selected = Some([
                f64::from(color.0[0]) / 255.0,
                f64::from(color.0[1]) / 255.0,
                f64::from(color.0[2]) / 255.0,
            ]);
        }
    }
    Ok(selected)
}

fn word_indices(text: &str) -> Vec<usize> {
    let mut indices = Vec::new();
    let mut word_index = 0_usize;
    let mut in_word = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            in_word = false;
            indices.push(word_index.saturating_sub(1));
        } else {
            if !in_word {
                word_index += 1;
                in_word = true;
            }
            indices.push(word_index - 1);
        }
    }
    indices
}

#[allow(clippy::too_many_arguments)]
fn animator_factors(
    animators: &[TextAnimator],
    char_indices: &[usize],
    word_ids: &[usize],
    char_index: usize,
    total_chars: usize,
    total_words: usize,
    time: f64,
    range: [u64; 2],
    fps: rastr_ir::Rational,
) -> Result<(f64, f64, f64), CompileError> {
    let mut opacity = 1.0_f64;
    let mut scale = 1.0_f64;
    let mut y_offset = 0.0_f64;
    for animator in animators {
        let global = animator.sample_progress(time, range, fps)?;
        let (unit_index, unit_count) = match animator.unit {
            TextAnimatorUnit::Char => (
                char_indices.get(char_index).copied().unwrap_or(0),
                total_chars.max(1),
            ),
            TextAnimatorUnit::Word => (
                word_ids.get(char_index).copied().unwrap_or(0),
                total_words.max(1),
            ),
        };
        let local = animator.unit_local_progress(global, unit_index, unit_count);
        opacity *= animator.opacity[0] + (animator.opacity[1] - animator.opacity[0]) * local;
        scale *= animator.scale[0] + (animator.scale[1] - animator.scale[0]) * local;
        y_offset += animator.y_offset[0] + (animator.y_offset[1] - animator.y_offset[0]) * local;
    }
    Ok((opacity.clamp(0.0, 1.0), scale.max(0.0), y_offset))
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
    let all_words = word_indices(&visible_text);
    let total_words = all_words.iter().copied().max().map_or(0, |m| m + 1);
    let color = [
        f64::from(params.color.0[0]) / 255.0,
        f64::from(params.color.0[1]) / 255.0,
        f64::from(params.color.0[2]) / 255.0,
    ];
    let overflow_visible = params.overflow == TextOverflow::Visible;
    let pad = if overflow_visible { 1.5_f64 } else { 0.0_f64 };
    // Per-character linear index offsets into visible_text, used for word/char animators.
    let line_start_indices: Vec<usize> = {
        let mut starts = Vec::with_capacity(lines.len());
        let mut cursor = 0_usize;
        for line in &lines {
            starts.push(cursor);
            cursor += line.chars().count() + 1;
        }
        starts
    };

    if let Some(font_path) = params.font_path {
        let mut font_paths: Vec<PathBuf> = Vec::with_capacity(1 + params.fallback_fonts.len());
        font_paths.push(resolve_font_path(font_path, params.base_dir));
        for fallback in params.fallback_fonts {
            font_paths.push(resolve_font_path(fallback, params.base_dir));
        }
        let mut font_data: Vec<Vec<u8>> = Vec::with_capacity(font_paths.len());
        for path in &font_paths {
            let bytes = fs::read(path).map_err(|error| CompileError::InvalidShape {
                id: params.id.to_string(),
                message: format!("failed to read font `{}`: {error}", path.display()),
            })?;
            font_data.push(bytes);
        }
        let mut faces: Vec<Face<'_>> = Vec::with_capacity(font_data.len());
        for (path, bytes) in font_paths.iter().zip(font_data.iter()) {
            let parsed = Face::parse(bytes, 0).map_err(|error| CompileError::InvalidShape {
                id: params.id.to_string(),
                message: format!("failed to parse font `{}`: {error}", path.display()),
            })?;
            faces.push(parsed);
        }
        let primary = &faces[0];
        let units_per_em = f64::from(primary.units_per_em().max(1));
        let mut font_size = params.font_size;
        let ascent_units = f64::from(primary.ascender().max(0));
        let descent_units = f64::from(primary.descender().min(0)).abs();
        let mut line_widths: Vec<f64> = lines
            .iter()
            .map(|line| measure_ttf_line(&faces, line, font_size, params.letter_spacing))
            .collect();
        let mut line_advance = (font_size * params.line_height).round().max(1.0);
        let max_line_width = line_widths.iter().copied().fold(0.0_f64, f64::max);
        let primary_scale = font_scale(primary, font_size);
        let natural_height = (lines.len().saturating_sub(1)) as f64 * line_advance
            + (ascent_units + descent_units) * primary_scale;
        let natural_width = max_line_width;
        if overflow_visible && (natural_width > 0.0 || natural_height > 0.0) {
            let avail_w = (params.dim[0] - 2.0 * pad).max(1.0);
            let avail_h = (params.dim[1] - 2.0 * pad).max(1.0);
            let fit = (avail_w / natural_width.max(1e-6))
                .min(avail_h / natural_height.max(1e-6))
                .min(1.0);
            if fit < 1.0 {
                font_size *= fit;
                line_advance = (line_advance * fit).max(1.0);
                line_widths = lines
                    .iter()
                    .map(|line| {
                        measure_ttf_line(&faces, line, font_size, params.letter_spacing * fit)
                    })
                    .collect();
            }
        }
        let primary_scale = font_scale(primary, font_size);
        let letter_spacing = if overflow_visible {
            params.letter_spacing * (primary_scale * units_per_em / params.font_size.max(1e-9))
        } else {
            params.letter_spacing
        };
        let ascent = ascent_units * primary_scale;
        let descent = descent_units * primary_scale;
        let baseline_offset = pad + ascent;
        for (line_index, line) in lines.iter().enumerate() {
            let line_width = line_widths[line_index];
            let start_x = if overflow_visible {
                let usable = (params.dim[0] - 2.0 * pad).max(0.0);
                pad + match params.align {
                    TextAlign::Left => 0.0,
                    TextAlign::Center => ((usable - line_width) * 0.5).max(0.0),
                    TextAlign::Right => (usable - line_width).max(0.0),
                }
            } else {
                align_offset(params.align, params.dim[0], line_width)
            };
            let baseline_y = baseline_offset + line_index as f64 * line_advance;
            let mut pen_x = start_x;
            let char_base_index = line_start_indices[line_index];
            for (char_offset, ch) in line.chars().enumerate() {
                let global_char_index = char_base_index + char_offset;
                let (opacity, anim_scale, y_shift) = animator_factors(
                    params.animators,
                    &[global_char_index],
                    &all_words,
                    global_char_index.min(all_words.len().saturating_sub(1)),
                    total_chars,
                    total_words,
                    params.local_time,
                    params.local_range,
                    params.fps,
                )?;
                let Some((face_index, glyph_id)) = resolve_glyph(&faces, ch) else {
                    pen_x += font_size * 0.5 + letter_spacing;
                    continue;
                };
                let face = &faces[face_index];
                let scale = font_scale(face, font_size);
                let advance = f64::from(face.glyph_hor_advance(glyph_id).unwrap_or(0)) * scale;
                let mut builder = OutlineCollector::new();
                if face.outline_glyph(glyph_id, &mut builder).is_some() && opacity > 0.0 {
                    let contours = builder.finish();
                    let center_x = pen_x + advance * 0.5;
                    let center_y = baseline_y - font_size * 0.35;
                    let mut combined: Vec<Vec<[f64; 2]>> = Vec::with_capacity(contours.len());
                    for contour in &contours {
                        let transformed: Vec<[f64; 2]> = contour
                            .iter()
                            .map(|point| {
                                let base_x = pen_x + point[0] * scale;
                                let base_y = baseline_y - point[1] * scale + y_shift;
                                [
                                    center_x + (base_x - center_x) * anim_scale,
                                    center_y + (base_y - center_y - y_shift) * anim_scale + y_shift,
                                ]
                            })
                            .collect();
                        combined.push(transformed);
                    }
                    let glyph_color = animator_color(
                        params.animators,
                        global_char_index,
                        total_chars,
                        params.local_time,
                        params.local_range,
                        params.fps,
                    )?
                    .unwrap_or(color);
                    fill_contours(&mut buffer, &combined, glyph_color, opacity);
                }
                let _ = (ascent, descent);
                pen_x += advance + letter_spacing;
            }
        }
    } else {
        let requested_scale = (params.font_size / 8.0).round().max(1.0);
        let mut scale = requested_scale.max(1.0);
        let mut line_advance = (params.font_size * params.line_height).round().max(1.0);
        let max_chars = lines
            .iter()
            .map(|line| line.chars().count())
            .max()
            .unwrap_or(0);
        let mut glyph_w = 8.0 * scale;
        let mut glyph_h = 8.0 * scale;
        let natural_w = if max_chars == 0 {
            0.0
        } else {
            max_chars as f64 * glyph_w + max_chars.saturating_sub(1) as f64 * params.letter_spacing
        };
        let natural_h = (lines.len().saturating_sub(1)) as f64 * line_advance + glyph_h;
        if overflow_visible && (natural_w > 0.0 || natural_h > 0.0) {
            let avail_w = (params.dim[0] - 2.0 * pad).max(1.0);
            let avail_h = (params.dim[1] - 2.0 * pad).max(1.0);
            let fit = (avail_w / natural_w.max(1e-6))
                .min(avail_h / natural_h.max(1e-6))
                .min(1.0);
            scale = (scale * fit).max(0.25);
            glyph_w = 8.0 * scale;
            glyph_h = 8.0 * scale;
            line_advance = (line_advance * fit).max(glyph_h * 0.5);
        }
        let letter_spacing = if overflow_visible && natural_w > 0.0 {
            params.letter_spacing
                * ((params.dim[0] - 2.0 * pad).min(params.dim[1] - 2.0 * pad)
                    / natural_w.max(params.dim[0] - 2.0 * pad))
                .clamp(0.0, 1.0)
        } else {
            params.letter_spacing
        };
        let line_widths: Vec<f64> = lines
            .iter()
            .map(|line| {
                let count = line.chars().count();
                if count == 0 {
                    0.0
                } else {
                    count as f64 * glyph_w + count.saturating_sub(1) as f64 * letter_spacing
                }
            })
            .collect();
        for (line_index, line) in lines.iter().enumerate() {
            let line_width = line_widths[line_index];
            let start_x = if overflow_visible {
                let usable = (params.dim[0] - 2.0 * pad).max(0.0);
                pad + match params.align {
                    TextAlign::Left => 0.0,
                    TextAlign::Center => ((usable - line_width) * 0.5).max(0.0),
                    TextAlign::Right => (usable - line_width).max(0.0),
                }
            } else {
                align_offset(params.align, params.dim[0], line_width)
            };
            let line_top = if overflow_visible {
                pad + line_index as f64 * line_advance
            } else {
                (line_index as f64 * line_advance).round()
            };
            let mut pen_x = start_x;
            let char_base_index = line_start_indices[line_index];
            for (char_offset, ch) in line.chars().enumerate() {
                let global_char_index = char_base_index + char_offset;
                let (opacity, anim_scale, y_shift) = animator_factors(
                    params.animators,
                    &[global_char_index],
                    &all_words,
                    global_char_index.min(all_words.len().saturating_sub(1)),
                    total_chars,
                    total_words,
                    params.local_time,
                    params.local_range,
                    params.fps,
                )?;
                if let Some(glyph) = BASIC_FONTS.get(ch) {
                    if opacity > 0.0 && anim_scale > 0.0 {
                        let gx0 = pen_x;
                        let gy0 = line_top + y_shift;
                        let center_x = gx0 + glyph_w * 0.5;
                        let center_y = gy0 + glyph_h * 0.5;
                        let half_w = glyph_w * 0.5 * anim_scale;
                        let half_h = glyph_h * 0.5 * anim_scale;
                        let out_x0 = (center_x - half_w).floor().max(0.0) as i64;
                        let out_x1 = (center_x + half_w).ceil().min(buffer.width as f64) as i64;
                        let out_y0 = (center_y - half_h).floor().max(0.0) as i64;
                        let out_y1 = (center_y + half_h).ceil().min(buffer.height as f64) as i64;
                        for py in out_y0..out_y1 {
                            for px in out_x0..out_x1 {
                                let cell_x = ((px as f64 + 0.5 - center_x) / anim_scale
                                    + glyph_w * 0.5)
                                    / scale;
                                let cell_y = ((py as f64 + 0.5 - center_y) / anim_scale
                                    + glyph_h * 0.5)
                                    / scale;
                                if cell_x < 0.0 || cell_y < 0.0 || cell_x >= 8.0 || cell_y >= 8.0 {
                                    continue;
                                }
                                let col = cell_x as usize;
                                let row = cell_y as usize;
                                if glyph[row] & (1_u8 << col) == 0 {
                                    continue;
                                }
                                let glyph_color = animator_color(
                                    params.animators,
                                    global_char_index,
                                    total_chars,
                                    params.local_time,
                                    params.local_range,
                                    params.fps,
                                )?
                                .unwrap_or(color);
                                buffer.blend_pixel_straight(
                                    px as usize,
                                    py as usize,
                                    glyph_color,
                                    opacity,
                                );
                            }
                        }
                    }
                }
                pen_x += glyph_w + letter_spacing;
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

fn measure_ttf_line(faces: &[Face<'_>], line: &str, font_size: f64, letter_spacing: f64) -> f64 {
    let mut width = 0.0;
    let count = line.chars().count();
    for ch in line.chars() {
        if let Some((face_index, glyph_id)) = resolve_glyph(faces, ch) {
            let face = &faces[face_index];
            let scale = font_scale(face, font_size);
            width += f64::from(face.glyph_hor_advance(glyph_id).unwrap_or(0)) * scale;
        }
    }
    width + count.saturating_sub(1) as f64 * letter_spacing
}

fn font_scale(face: &Face<'_>, font_size: f64) -> f64 {
    font_size / f64::from(face.units_per_em().max(1))
}

fn resolve_glyph(faces: &[Face<'_>], ch: char) -> Option<(usize, ttf_parser::GlyphId)> {
    faces
        .iter()
        .enumerate()
        .find_map(|(index, face)| face.glyph_index(ch).map(|id| (index, id)))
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
            fallback_fonts: &[],
            font_size: 32.0,
            color: Rgb([255, 255, 255]),
            letter_spacing: 1.0,
            line_height: 1.2,
            align: TextAlign::Left,
            progress,
            dim,
            base_dir: Path::new("."),
            overflow: TextOverflow::Visible,
            animators: &[],
            local_time: 0.0,
            local_range: [0, 1],
            fps: rastr_ir::Rational { num: 30, den: 1 },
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

    fn animator(unit: TextAnimatorUnit, progress: f64) -> TextAnimator {
        TextAnimator {
            unit,
            progress: crate::spec::AnimScalar::Static(progress),
            stagger: 0.5,
            opacity: [0.0, 1.0],
            scale: [0.5, 1.0],
            y_offset: [20.0, 0.0],
            selector_color: None,
            selector_start: None,
        }
    }

    #[test]
    fn color_sweep_selector_colors_trailing_characters() -> Result<(), Box<dyn std::error::Error>> {
        let sweep = TextAnimator {
            unit: TextAnimatorUnit::Char,
            progress: crate::spec::AnimScalar::Static(1.0),
            stagger: 0.0,
            opacity: [1.0, 1.0],
            scale: [1.0, 1.0],
            y_offset: [0.0, 0.0],
            selector_color: Some(Rgb([156, 156, 156])),
            selector_start: Some(crate::spec::AnimScalar::Static(0.75)),
        };
        assert_eq!(
            animator_color(
                std::slice::from_ref(&sweep),
                0,
                4,
                0.0,
                [0, 1],
                rastr_ir::Rational { num: 30, den: 1 },
            )?,
            None
        );
        let value = animator_color(
            std::slice::from_ref(&sweep),
            3,
            4,
            0.0,
            [0, 1],
            rastr_ir::Rational { num: 30, den: 1 },
        )?
        .ok_or("trailing character should be selected")?;
        assert!((value[0] - 156.0 / 255.0).abs() < 1e-12);
        assert_eq!(value[0], value[1]);
        assert_eq!(value[1], value[2]);
        Ok(())
    }

    #[test]
    fn tight_text_box_scales_without_clipping_when_overflow_visible()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut p = params("HELLO WORLD", 1.0, [90.0, 30.0]);
        p.overflow = TextOverflow::Visible;
        let visible = rasterize_text(&p)?;
        let mut clipped = params("HELLO WORLD", 1.0, [90.0, 30.0]);
        clipped.overflow = TextOverflow::Clip;
        let clipped = rasterize_text(&clipped)?;
        let visible_count = visible.pixels.iter().filter(|p| p[3] > 0.0).count();
        assert!(visible_count > 0);
        assert_ne!(
            visible, clipped,
            "overflow modes should differ on tight boxes"
        );
        let mut min_x = visible.width;
        let mut max_x = 0_usize;
        let mut min_y = visible.height;
        let mut max_y = 0_usize;
        for y in 0..visible.height {
            for x in 0..visible.width {
                if visible.pixels[y * visible.width + x][3] > 0.0 {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        assert!(
            min_x >= 1 && max_x + 1 < visible.width,
            "horizontal padding: {min_x}..{max_x}"
        );
        assert!(
            min_y >= 1 && max_y + 1 < visible.height,
            "vertical padding: {min_y}..{max_y}"
        );
        Ok(())
    }

    #[test]
    fn text_animators_apply_per_char_and_per_word_progress_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        let anim = [animator(TextAnimatorUnit::Char, 0.0)];
        let mut zero = params("RASTR", 1.0, [200.0, 64.0]);
        zero.animators = &anim;
        let zero_buf = rasterize_text(&zero)?;
        assert!(zero_buf.pixels.iter().all(|p| p[3] <= 1e-9));

        let anim_full = [animator(TextAnimatorUnit::Char, 1.0)];
        let mut full = params("RASTR", 1.0, [200.0, 64.0]);
        full.animators = &anim_full;
        let full_a = rasterize_text(&full)?;
        let full_b = rasterize_text(&full)?;
        assert_eq!(full_a, full_b);
        assert!(full_a.pixels.iter().any(|p| p[3] > 0.0));

        let word_anim = [animator(TextAnimatorUnit::Word, 0.5)];
        let mut word = params("ONE TWO THREE", 1.0, [300.0, 64.0]);
        word.animators = &word_anim;
        let word_buf = rasterize_text(&word)?;
        assert!(word_buf.pixels.iter().any(|p| p[3] > 0.0));
        assert!(word_buf.pixels.iter().all(|p| p[3].is_finite()));
        Ok(())
    }

    #[test]
    fn fallback_fonts_are_parsed_and_validated_by_the_yaml_schema() {
        let cases = [
            (
                "valid",
                "canvas:\n  width: 32\n  height: 32\n  frames: 1\n  fps: 30/1\n  background: \"#000000\"\nelements:\n  - id: t\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [32, 32]\n    shape:\n      type: text\n      content: \"hi\"\n      font_path: \"a.ttf\"\n      fallback_fonts: [\"b.ttf\", \"c.otf\"]\n",
                true,
            ),
            (
                "empty entry",
                "canvas:\n  width: 32\n  height: 32\n  frames: 1\n  fps: 30/1\n  background: \"#000000\"\nelements:\n  - id: t\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [32, 32]\n    shape:\n      type: text\n      content: \"hi\"\n      font_path: \"a.ttf\"\n      fallback_fonts: [\" \"]\n",
                false,
            ),
            (
                "non-string entry",
                "canvas:\n  width: 32\n  height: 32\n  frames: 1\n  fps: 30/1\n  background: \"#000000\"\nelements:\n  - id: t\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [32, 32]\n    shape:\n      type: text\n      content: \"hi\"\n      font_path: \"a.ttf\"\n      fallback_fonts: [42]\n",
                false,
            ),
            (
                "not a sequence",
                "canvas:\n  width: 32\n  height: 32\n  frames: 1\n  fps: 30/1\n  background: \"#000000\"\nelements:\n  - id: t\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [32, 32]\n    shape:\n      type: text\n      content: \"hi\"\n      font_path: \"a.ttf\"\n      fallback_fonts: \"b.ttf\"\n",
                false,
            ),
            (
                "fallback without primary",
                "canvas:\n  width: 32\n  height: 32\n  frames: 1\n  fps: 30/1\n  background: \"#000000\"\nelements:\n  - id: t\n    range: [0, 1]\n    pos: [0, 0]\n    dim: [32, 32]\n    shape:\n      type: text\n      content: \"hi\"\n      fallback_fonts: [\"b.ttf\"]\n",
                false,
            ),
        ];
        for (name, yaml, should_validate) in cases {
            let compiled = crate::compile_scene(yaml);
            assert_eq!(
                compiled.is_ok(),
                should_validate,
                "case `{name}` unexpected validation outcome: {compiled:?}"
            );
        }
    }

    #[test]
    fn fallback_font_chain_fills_missing_glyphs_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        // Use system fonts when present; skip cleanly on hosts without them.
        let primary = Path::new("/usr/share/fonts/liberation/LiberationSans-Regular.ttf");
        let fallback = Path::new("/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf");
        if !primary.is_file() || !fallback.is_file() {
            return Ok(());
        }
        let primary_bytes = fs::read(primary)?;
        let fallback_bytes = fs::read(fallback)?;
        let primary_face = Face::parse(&primary_bytes, 0)?;
        let fallback_face = Face::parse(&fallback_bytes, 0)?;
        // Find a character the primary font lacks but the fallback provides.
        let mut symbol = None;
        for code in 0x2000_u32..0x2700_u32 {
            if let Some(ch) = char::from_u32(code) {
                if primary_face.glyph_index(ch).is_none() && fallback_face.glyph_index(ch).is_some()
                {
                    symbol = Some(ch);
                    break;
                }
            }
        }
        let Some(symbol) = symbol else {
            return Ok(());
        };
        let content = format!("A{symbol}B");
        let base_dir = Path::new("/");
        let fallback_fonts = vec![fallback.to_string_lossy().into_owned()];
        let with_fallback = rasterize_text(&TextRasterParams {
            id: "t",
            content: &content,
            font_path: Some(primary.to_string_lossy().as_ref()),
            fallback_fonts: &fallback_fonts,
            font_size: 32.0,
            color: Rgb([255, 255, 255]),
            letter_spacing: 0.0,
            line_height: 1.2,
            align: TextAlign::Left,
            progress: 1.0,
            dim: [160.0, 64.0],
            base_dir,
            overflow: TextOverflow::Clip,
            animators: &[],
            local_time: 0.0,
            local_range: [0, 1],
            fps: rastr_ir::Rational { num: 30, den: 1 },
        })?;
        let without_fallback = rasterize_text(&TextRasterParams {
            id: "t",
            content: &content,
            font_path: Some(primary.to_string_lossy().as_ref()),
            fallback_fonts: &[],
            font_size: 32.0,
            color: Rgb([255, 255, 255]),
            letter_spacing: 0.0,
            line_height: 1.2,
            align: TextAlign::Left,
            progress: 1.0,
            dim: [160.0, 64.0],
            base_dir,
            overflow: TextOverflow::Clip,
            animators: &[],
            local_time: 0.0,
            local_range: [0, 1],
            fps: rastr_ir::Rational { num: 30, den: 1 },
        })?;
        let covered =
            |buffer: &RgbaBuffer| -> usize { buffer.pixels.iter().filter(|p| p[3] > 0.0).count() };
        assert!(
            covered(&with_fallback) > covered(&without_fallback),
            "fallback chain must render the missing glyph"
        );
        // Deterministic across repeated runs.
        let again = rasterize_text(&TextRasterParams {
            id: "t",
            content: &content,
            font_path: Some(primary.to_string_lossy().as_ref()),
            fallback_fonts: &fallback_fonts,
            font_size: 32.0,
            color: Rgb([255, 255, 255]),
            letter_spacing: 0.0,
            line_height: 1.2,
            align: TextAlign::Left,
            progress: 1.0,
            dim: [160.0, 64.0],
            base_dir,
            overflow: TextOverflow::Clip,
            animators: &[],
            local_time: 0.0,
            local_range: [0, 1],
            fps: rastr_ir::Rational { num: 30, den: 1 },
        })?;
        assert_eq!(with_fallback, again);
        Ok(())
    }

    #[test]
    fn missing_fallback_font_fails_loudly() -> Result<(), Box<dyn std::error::Error>> {
        let primary = Path::new("/usr/share/fonts/liberation/LiberationSans-Regular.ttf");
        if !primary.is_file() {
            return Ok(());
        }
        let fallback_fonts = vec!["/definitely/missing/fallback.ttf".to_string()];
        let result = rasterize_text(&TextRasterParams {
            id: "t",
            content: "A",
            font_path: Some(primary.to_string_lossy().as_ref()),
            fallback_fonts: &fallback_fonts,
            font_size: 32.0,
            color: Rgb([255, 255, 255]),
            letter_spacing: 0.0,
            line_height: 1.2,
            align: TextAlign::Left,
            progress: 1.0,
            dim: [64.0, 64.0],
            base_dir: Path::new("/"),
            overflow: TextOverflow::Clip,
            animators: &[],
            local_time: 0.0,
            local_range: [0, 1],
            fps: rastr_ir::Rational { num: 30, den: 1 },
        });
        assert!(
            result.is_err(),
            "missing fallback font must fail loudly, not silently skip"
        );
        Ok(())
    }
}
