//! CPU anti-aliased vector path rasterizer.
//!
//! Rasterizes a [`PathV2`] with [`DrawPathV2`] parameters into a straight-alpha
//! RGBA8 framebuffer using 4x4 supersampled coverage per pixel and
//! straight-alpha source-over compositing. Coverage uses the nonzero winding
//! rule over [`PreparedPath::fill_segments`] and
//! [`PreparedPath::stroke_segments`] (fill first, then stroke, each scaled by
//! the global `opacity`); the exact math is mirrored by the WGSL shader
//! contract documented in `specs/wave-a/track3.md`.

use rastr_ir::path::{DrawPathV2, PathV2, prepare_path, winding_number};

/// Supersampling grid edge length per pixel (4x4 = 16 samples).
const SUBSAMPLES: usize = 4;
/// Number of samples per pixel as `f64`.
const TOTAL_SAMPLES: f64 = (SUBSAMPLES * SUBSAMPLES) as f64;

/// Rasterizes `path` with `draw` parameters onto a straight-alpha RGBA8
/// framebuffer.
///
/// `framebuffer` must be exactly `width * height * 4` bytes in row-major order
/// with four straight-alpha channels `(r, g, b, a)` per pixel. Fill uses the
/// nonzero winding rule over the trimmed fill contour edges; stroke uses the
/// nonzero winding rule over the trim/dash/join/cap-expanded stroke polygons.
/// Fill is composited first and stroke second, both at 4x4 supersampled
/// coverage scaled by the color alpha and `draw.opacity`.
///
/// # Errors
///
/// Returns a human-readable message when the framebuffer geometry mismatches,
/// the path or draw parameters fail validation, or the dash pattern is
/// degenerate.
pub fn composite_draw_path(
    framebuffer: &mut [u8],
    width: usize,
    height: usize,
    path: &PathV2,
    draw: &DrawPathV2,
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err(format!(
            "framebuffer dimensions must be non-zero, found {width}x{height}"
        ));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| format!("framebuffer size overflows usize for {width}x{height} RGBA"))?;
    if framebuffer.len() != expected {
        return Err(format!(
            "framebuffer length {} does not match {width}x{height} RGBA = {expected}",
            framebuffer.len()
        ));
    }

    let prepared = prepare_path(path, draw)?;
    if prepared.fill_segments.is_empty() && prepared.stroke_segments.is_empty() {
        return Ok(());
    }
    let bounds = prepared.bounds;
    if !bounds.iter().all(|value| value.is_finite()) {
        return Err("prepared path bounds are non-finite".to_string());
    }
    let x0_f = bounds[0].floor().max(0.0);
    let y0_f = bounds[1].floor().max(0.0);
    let x1_f = bounds[2].ceil().min(width as f64);
    let y1_f = bounds[3].ceil().min(height as f64);
    if x1_f <= x0_f || y1_f <= y0_f {
        return Ok(());
    }
    let x_start = x0_f as usize;
    let y_start = y0_f as usize;
    let x_end = x1_f as usize;
    let y_end = y1_f as usize;

    let fill = draw.fill;
    let stroke = draw.stroke;
    let has_fill = fill.is_some() && !prepared.fill_segments.is_empty();
    let has_stroke = stroke.is_some() && !prepared.stroke_segments.is_empty();
    let opacity = f64::from(draw.opacity) / 255.0;
    let sample_step = 1.0 / SUBSAMPLES as f64;

    for py in y_start..y_end {
        for px in x_start..x_end {
            let mut fill_hits = 0u32;
            let mut stroke_hits = 0u32;
            for sy in 0..SUBSAMPLES {
                let y = py as f64 + (sy as f64 + 0.5) * sample_step;
                for sx in 0..SUBSAMPLES {
                    let x = px as f64 + (sx as f64 + 0.5) * sample_step;
                    if has_fill && winding_number(&prepared.fill_segments, x, y) != 0 {
                        fill_hits += 1;
                    }
                    if has_stroke && winding_number(&prepared.stroke_segments, x, y) != 0 {
                        stroke_hits += 1;
                    }
                }
            }
            let offset = (py * width + px) * 4;
            let Some(pixel) = framebuffer.get_mut(offset..offset + 4) else {
                return Err(format!(
                    "framebuffer pixel offset {offset} is out of bounds for {width}x{height}"
                ));
            };
            if fill_hits > 0 {
                if let Some(color) = fill {
                    let coverage = f64::from(fill_hits) / TOTAL_SAMPLES;
                    let alpha = coverage * f64::from(color[3]) / 255.0 * opacity;
                    blend_source_over(pixel, [color[0], color[1], color[2]], alpha);
                }
            }
            if stroke_hits > 0 {
                if let Some(color) = stroke {
                    let coverage = f64::from(stroke_hits) / TOTAL_SAMPLES;
                    let alpha = coverage * f64::from(color[3]) / 255.0 * opacity;
                    blend_source_over(pixel, [color[0], color[1], color[2]], alpha);
                }
            }
        }
    }
    Ok(())
}

/// Straight-alpha source-over blend of `rgb` at `src_alpha` onto one RGBA8
/// pixel, rounding to nearest with `(v.clamp(0, 1) * 255).round() as u8`.
fn blend_source_over(dst: &mut [u8], rgb: [u8; 3], src_alpha: f64) {
    if src_alpha <= 0.0 || dst.len() < 4 {
        return;
    }
    let sa = src_alpha.clamp(0.0, 1.0);
    let da = f64::from(dst[3]) / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1.0e-12 {
        dst[0] = 0;
        dst[1] = 0;
        dst[2] = 0;
        dst[3] = 0;
        return;
    }
    for channel in 0..3 {
        let sc = f64::from(rgb[channel]) / 255.0;
        let dc = f64::from(dst[channel]) / 255.0;
        let out_c = (sc * sa + dc * da * (1.0 - sa)) / out_a;
        dst[channel] = quantize_channel(out_c);
    }
    dst[3] = quantize_channel(out_a);
}

fn quantize_channel(value: f64) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use rastr_ir::path::{LineCap, LineJoin, PathSubpathV2};

    fn path(points: &[[f64; 2]], closed: bool) -> Result<PathV2, String> {
        PathV2::new(
            0,
            vec![PathSubpathV2 {
                points: points.to_vec(),
                closed,
            }],
        )
        .map_err(|error| error.message)
    }

    fn draw(path_id: u32) -> DrawPathV2 {
        DrawPathV2 {
            path: path_id,
            fill: Some([255, 255, 255, 255]),
            stroke: None,
            stroke_width: 0.0,
            join: LineJoin::Miter,
            cap: LineCap::Butt,
            dash: Vec::new(),
            dash_offset: 0.0,
            trim_start: 0.0,
            trim_end: 1.0,
            opacity: 255,
        }
    }

    fn pixel(framebuffer: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
        let offset = (y * width + x) * 4;
        [
            framebuffer[offset],
            framebuffer[offset + 1],
            framebuffer[offset + 2],
            framebuffer[offset + 3],
        ]
    }

    #[test]
    fn fills_interior_and_anti_aliases_fractional_edge() -> Result<(), String> {
        let shape = path(&[[2.0, 2.0], [6.5, 2.0], [6.5, 6.5], [2.0, 6.5]], true)?;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &shape, &draw(0))?;
        assert_eq!(pixel(&framebuffer, 8, 4, 4), [255, 255, 255, 255]);
        assert_eq!(pixel(&framebuffer, 8, 0, 0), [0, 0, 0, 0]);
        // Pixel column 6 spans x in [6, 7]; the fill ends at x = 6.5, so
        // exactly 2 of 4 sub-columns are inside -> 8/16 coverage -> 127.5
        // rounds to 128.
        assert_eq!(pixel(&framebuffer, 8, 6, 4), [255, 255, 255, 128]);
        Ok(())
    }

    #[test]
    fn source_over_blends_straight_alpha_over_existing_pixels() -> Result<(), String> {
        let shape = path(&[[2.0, 2.0], [6.5, 2.0], [6.5, 6.5], [2.0, 6.5]], true)?;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        for pixel_value in framebuffer.chunks_exact_mut(4) {
            pixel_value.copy_from_slice(&[0, 0, 0, 255]);
        }
        composite_draw_path(&mut framebuffer, 8, 8, &shape, &draw(0))?;
        assert_eq!(pixel(&framebuffer, 8, 4, 4), [255, 255, 255, 255]);
        // Half-covered white over opaque black yields mid grey.
        assert_eq!(pixel(&framebuffer, 8, 6, 4), [128, 128, 128, 255]);
        Ok(())
    }

    #[test]
    fn stroke_width_and_caps_match_expected_coverage() -> Result<(), String> {
        let line = path(&[[2.0, 4.0], [6.0, 4.0]], false)?;
        let mut base = draw(0);
        base.fill = None;
        base.stroke = Some([255, 0, 0, 255]);
        base.stroke_width = 2.0;
        base.cap = LineCap::Butt;

        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &line, &base)?;
        assert_eq!(pixel(&framebuffer, 8, 4, 3), [255, 0, 0, 255]);
        assert_eq!(pixel(&framebuffer, 8, 4, 4), [255, 0, 0, 255]);
        assert_eq!(pixel(&framebuffer, 8, 4, 2), [0, 0, 0, 0]);
        assert_eq!(pixel(&framebuffer, 8, 1, 4), [0, 0, 0, 0]);
        assert_eq!(pixel(&framebuffer, 8, 6, 4), [0, 0, 0, 0]);

        let mut square = base.clone();
        square.cap = LineCap::Square;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &line, &square)?;
        assert_eq!(pixel(&framebuffer, 8, 1, 4), [255, 0, 0, 255]);
        assert_eq!(pixel(&framebuffer, 8, 6, 4), [255, 0, 0, 255]);
        assert_eq!(pixel(&framebuffer, 8, 0, 4), [0, 0, 0, 0]);
        assert_eq!(pixel(&framebuffer, 8, 7, 4), [0, 0, 0, 0]);

        let mut round = base;
        round.cap = LineCap::Round;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &line, &round)?;
        // Round cap is partially covered at the cap pixel and absent beyond.
        let cap_alpha = pixel(&framebuffer, 8, 1, 4)[3];
        assert!(cap_alpha > 0 && cap_alpha < 255, "cap alpha={cap_alpha}");
        assert_eq!(pixel(&framebuffer, 8, 0, 4), [0, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn joins_expand_outer_corner_with_consistent_ordering() -> Result<(), String> {
        let corner = path(&[[2.0, 2.0], [6.0, 2.0], [6.0, 6.0]], false)?;
        let mut base = draw(0);
        base.fill = None;
        base.stroke = Some([255, 255, 255, 255]);
        base.stroke_width = 2.0;
        base.cap = LineCap::Butt;

        let mut miter = base.clone();
        miter.join = LineJoin::Miter;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &corner, &miter)?;
        // Miter reaches the outer corner pixel (6, 1) at full coverage.
        assert_eq!(pixel(&framebuffer, 8, 6, 1), [255, 255, 255, 255]);

        let mut bevel = base.clone();
        bevel.join = LineJoin::Bevel;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &corner, &bevel)?;
        let bevel_alpha = pixel(&framebuffer, 8, 6, 1)[3];
        assert!(
            bevel_alpha > 0 && bevel_alpha < 255,
            "bevel alpha={bevel_alpha}"
        );

        let mut round = base;
        round.join = LineJoin::Round;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &corner, &round)?;
        let round_alpha = pixel(&framebuffer, 8, 6, 1)[3];
        assert!(
            round_alpha > bevel_alpha && round_alpha < 255,
            "round alpha={round_alpha} bevel alpha={bevel_alpha}"
        );
        Ok(())
    }

    #[test]
    fn dash_offset_and_trim_control_visible_stroke_intervals() -> Result<(), String> {
        let line = path(&[[1.0, 4.0], [7.0, 4.0]], false)?;
        let mut base = draw(0);
        base.fill = None;
        base.stroke = Some([255, 255, 255, 255]);
        base.stroke_width = 2.0;
        base.cap = LineCap::Butt;

        let mut dashed = base.clone();
        dashed.dash = vec![2.0, 2.0];
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &line, &dashed)?;
        assert_eq!(pixel(&framebuffer, 8, 1, 4)[3], 255);
        assert_eq!(pixel(&framebuffer, 8, 2, 4)[3], 255);
        assert_eq!(pixel(&framebuffer, 8, 3, 4)[3], 0);
        assert_eq!(pixel(&framebuffer, 8, 4, 4)[3], 0);
        assert_eq!(pixel(&framebuffer, 8, 5, 4)[3], 255);
        assert_eq!(pixel(&framebuffer, 8, 6, 4)[3], 255);
        assert_eq!(pixel(&framebuffer, 8, 7, 4)[3], 0);

        let mut shifted = dashed;
        shifted.dash_offset = 1.0;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &line, &shifted)?;
        // Offset 1 starts 1 px into the 2-on pattern along the 6 px line
        // starting at x=1: covered x intervals [1,2] and [4,6].
        assert_eq!(pixel(&framebuffer, 8, 1, 4)[3], 255);
        assert_eq!(pixel(&framebuffer, 8, 2, 4)[3], 0);
        assert_eq!(pixel(&framebuffer, 8, 3, 4)[3], 0);
        assert_eq!(pixel(&framebuffer, 8, 4, 4)[3], 255);
        assert_eq!(pixel(&framebuffer, 8, 5, 4)[3], 255);
        assert_eq!(pixel(&framebuffer, 8, 6, 4)[3], 0);

        let mut trimmed = base;
        trimmed.trim_start = 0.0;
        trimmed.trim_end = 0.5;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &line, &trimmed)?;
        assert_eq!(pixel(&framebuffer, 8, 1, 4)[3], 255);
        assert_eq!(pixel(&framebuffer, 8, 3, 4)[3], 255);
        assert_eq!(pixel(&framebuffer, 8, 5, 4)[3], 0);
        assert_eq!(pixel(&framebuffer, 8, 6, 4)[3], 0);

        let mut empty_trim = trimmed;
        empty_trim.trim_end = 0.0;
        let mut framebuffer = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut framebuffer, 8, 8, &line, &empty_trim)?;
        assert!(framebuffer.iter().all(|byte| *byte == 0));
        Ok(())
    }

    #[test]
    fn rasterization_is_deterministic() -> Result<(), String> {
        let shape = path(&[[1.3, 1.7], [6.2, 2.1], [5.4, 6.6], [2.2, 5.9]], true)?;
        let mut settings = draw(0);
        settings.stroke = Some([10, 200, 30, 255]);
        settings.stroke_width = 1.5;
        settings.join = LineJoin::Round;
        settings.cap = LineCap::Round;
        let mut first = vec![0_u8; 8 * 8 * 4];
        let mut second = vec![0_u8; 8 * 8 * 4];
        composite_draw_path(&mut first, 8, 8, &shape, &settings)?;
        composite_draw_path(&mut second, 8, 8, &shape, &settings)?;
        assert_eq!(first, second);
        Ok(())
    }

    #[test]
    fn rejects_invalid_framebuffer_path_and_draw_parameters() -> Result<(), String> {
        let shape = path(&[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]], true)?;
        let mut short = vec![0_u8; 10];
        assert!(composite_draw_path(&mut short, 4, 4, &shape, &draw(0)).is_err());
        let mut framebuffer = vec![0_u8; 4 * 4 * 4];
        assert!(composite_draw_path(&mut framebuffer, 0, 4, &shape, &draw(0)).is_err());

        let mut bad_dash = draw(0);
        bad_dash.dash = vec![2.0, 2.0, 2.0];
        assert!(composite_draw_path(&mut framebuffer, 4, 4, &shape, &bad_dash).is_err());

        let mut bad_trim = draw(0);
        bad_trim.trim_end = 2.0;
        assert!(composite_draw_path(&mut framebuffer, 4, 4, &shape, &bad_trim).is_err());

        let mut tampered = shape.clone();
        tampered.subpaths[0].points[0][0] = 99.0;
        assert!(composite_draw_path(&mut framebuffer, 4, 4, &tampered, &draw(0)).is_err());

        let mut no_paint = draw(0);
        no_paint.fill = None;
        no_paint.stroke = None;
        let before = framebuffer.clone();
        composite_draw_path(&mut framebuffer, 4, 4, &shape, &no_paint)?;
        assert_eq!(framebuffer, before);
        Ok(())
    }
}
