//! Pure safe Radiance `.hdr` (RGBE) loader.
//!
//! Supports the standard `#?RADIANCE` / `#?RGBE` header with
//! `FORMAT=32-bit_rle_rgbe`, `-Y <height> +X <width>` resolution, flat RGBE
//! scanlines, and new-style per-channel run-length encoded scanlines.
//! Malformed headers, unsupported orientations/formats, truncated data,
//! invalid RLE packets, and oversized images fail loudly with actionable errors.

use crate::IrError;

/// Maximum accepted width or height of an `.hdr` image.
pub const MAX_HDR_DIMENSION: u32 = 8192;
/// Maximum accepted pixel count of an `.hdr` image.
pub const MAX_HDR_PIXELS: usize = 16 * 1024 * 1024;

/// Decoded linear RGB floating-point Radiance image (row-major, top to bottom).
#[derive(Debug, Clone, PartialEq)]
pub struct HdrImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Linear RGB radiance samples (`width * height`, row-major top-to-bottom).
    pub pixels: Vec<[f32; 3]>,
}

fn hdr_err(message: impl Into<String>) -> IrError {
    IrError::InvalidResourceV2 {
        message: message.into(),
    }
}

/// Decodes one RGBE quadruple into linear RGB.
#[must_use]
pub fn rgbe_to_rgb(rgbe: [u8; 4]) -> [f32; 3] {
    let exponent = rgbe[3];
    if exponent == 0 {
        return [0.0, 0.0, 0.0];
    }
    let scale = 2.0_f64.powi(i32::from(exponent) - 136) as f32;
    [
        f32::from(rgbe[0]) * scale,
        f32::from(rgbe[1]) * scale,
        f32::from(rgbe[2]) * scale,
    ]
}

/// Parses Radiance `.hdr` bytes into a validated [`HdrImage`].
pub fn parse_hdr(bytes: &[u8]) -> Result<HdrImage, IrError> {
    let mut pos = 0_usize;
    let read_line = |pos: &mut usize| -> Result<String, IrError> {
        if *pos >= bytes.len() {
            return Err(hdr_err("truncated Radiance header"));
        }
        let start = *pos;
        while *pos < bytes.len() && bytes[*pos] != b'\n' {
            if bytes[*pos] == b'\r' && *pos + 1 < bytes.len() && bytes[*pos + 1] == b'\n' {
                break;
            }
            *pos += 1;
        }
        if *pos >= bytes.len() {
            return Err(hdr_err("unterminated Radiance header line"));
        }
        let mut end = *pos;
        if end > start && bytes[end - 1] == b'\r' {
            end -= 1;
        }
        let line = String::from_utf8(bytes[start..end].to_vec())
            .map_err(|_| hdr_err("Radiance header contains non-UTF-8 bytes"))?;
        if *pos < bytes.len() && bytes[*pos] == b'\r' {
            *pos += 1;
        }
        if *pos >= bytes.len() || bytes[*pos] != b'\n' {
            return Err(hdr_err("unterminated Radiance header line"));
        }
        *pos += 1;
        Ok(line)
    };
    let magic = read_line(&mut pos)?;
    if magic != "#?RADIANCE" && magic != "#?RGBE" {
        return Err(hdr_err(format!(
            "unsupported Radiance magic `{magic}`; expected `#?RADIANCE` or `#?RGBE`"
        )));
    }
    let mut has_format = false;
    let resolution_line;
    loop {
        let line = read_line(&mut pos)?;
        if line.is_empty() {
            resolution_line = read_line(&mut pos)?;
            break;
        }
        if line.starts_with('#') {
            continue;
        }
        if line == "FORMAT=32-bit_rle_rgbe" {
            has_format = true;
            continue;
        }
        return Err(hdr_err(format!(
            "unsupported Radiance header line `{line}`; expected FORMAT=32-bit_rle_rgbe"
        )));
    }
    if !has_format {
        return Err(hdr_err(
            "Radiance header is missing `FORMAT=32-bit_rle_rgbe`",
        ));
    }
    let tokens: Vec<&str> = resolution_line.split_whitespace().collect();
    if tokens.len() != 4 || tokens[0] != "-Y" || tokens[2] != "+X" {
        return Err(hdr_err(format!(
            "unsupported Radiance resolution `{resolution_line}`; expected `-Y <height> +X <width>`"
        )));
    }
    let height: u32 = tokens[1]
        .parse()
        .map_err(|_| hdr_err(format!("invalid Radiance height `{}`", tokens[1])))?;
    let width: u32 = tokens[3]
        .parse()
        .map_err(|_| hdr_err(format!("invalid Radiance width `{}`", tokens[3])))?;
    if width == 0 || height == 0 {
        return Err(hdr_err(format!(
            "Radiance image dimensions must be non-zero, found {width}x{height}"
        )));
    }
    if width > MAX_HDR_DIMENSION || height > MAX_HDR_DIMENSION {
        return Err(hdr_err(format!(
            "Radiance dimensions {width}x{height} exceed maximum {MAX_HDR_DIMENSION}"
        )));
    }
    let pixel_count = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or_else(|| hdr_err("Radiance dimensions overflow usize"))?;
    if pixel_count > MAX_HDR_PIXELS {
        return Err(hdr_err(format!(
            "Radiance pixel count {pixel_count} exceeds maximum {MAX_HDR_PIXELS}"
        )));
    }
    let width_usize = width as usize;
    let mut pixels: Vec<[f32; 3]> = Vec::with_capacity(pixel_count);
    for scanline in 0..height as usize {
        let line_pixels =
            decode_scanline(bytes, &mut pos, width_usize).map_err(|error| match error {
                IrError::InvalidResourceV2 { message } => {
                    hdr_err(format!("Radiance scanline {scanline}: {message}"))
                }
                other => other,
            })?;
        for rgbe in line_pixels {
            pixels.push(rgbe_to_rgb(rgbe));
        }
    }
    if pos != bytes.len() {
        return Err(hdr_err(format!(
            "Radiance image has {} trailing byte(s)",
            bytes.len() - pos
        )));
    }
    Ok(HdrImage {
        width,
        height,
        pixels,
    })
}

fn decode_scanline(bytes: &[u8], pos: &mut usize, width: usize) -> Result<Vec<[u8; 4]>, IrError> {
    let read_byte = |pos: &mut usize| -> Result<u8, IrError> {
        let value = bytes
            .get(*pos)
            .copied()
            .ok_or_else(|| hdr_err("unexpected end of Radiance pixel data"))?;
        *pos += 1;
        Ok(value)
    };
    if (8..=32_767).contains(&width) && *pos + 4 <= bytes.len() {
        let b0 = bytes[*pos];
        let b1 = bytes[*pos + 1];
        let b2 = bytes[*pos + 2];
        let b3 = bytes[*pos + 3];
        if b0 == 2 && b1 == 2 && (b2 & 0x80) == 0 {
            let encoded_width = (usize::from(b2) << 8) | usize::from(b3);
            if encoded_width != width {
                return Err(hdr_err(format!(
                    "RLE scanline width {encoded_width} does not match image width {width}"
                )));
            }
            *pos += 4;
            let mut channels = vec![vec![0_u8; width]; 4];
            for channel in &mut channels {
                let mut x = 0_usize;
                while x < width {
                    let code = read_byte(pos)?;
                    if code > 128 {
                        let count = usize::from(code - 128);
                        if count == 0 {
                            return Err(hdr_err("invalid zero-length RLE run"));
                        }
                        let value = read_byte(pos)?;
                        if x + count > width {
                            return Err(hdr_err("RLE run exceeds scanline width"));
                        }
                        for slot in &mut channel[x..x + count] {
                            *slot = value;
                        }
                        x += count;
                    } else {
                        let count = usize::from(code);
                        if count == 0 {
                            return Err(hdr_err("invalid zero-length literal RLE run"));
                        }
                        if x + count > width {
                            return Err(hdr_err("RLE literal run exceeds scanline width"));
                        }
                        for slot in &mut channel[x..x + count] {
                            *slot = read_byte(pos)?;
                        }
                        x += count;
                    }
                }
            }
            let mut out = Vec::with_capacity(width);
            for x in 0..width {
                out.push([
                    channels[0][x],
                    channels[1][x],
                    channels[2][x],
                    channels[3][x],
                ]);
            }
            return Ok(out);
        }
    }
    let mut out = Vec::with_capacity(width);
    for _ in 0..width {
        let r = read_byte(pos)?;
        let g = read_byte(pos)?;
        let b = read_byte(pos)?;
        let e = read_byte(pos)?;
        out.push([r, g, b, e]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_rle_1x1(rgbe: [u8; 4]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n");
        out.extend_from_slice(&rgbe);
        out
    }

    #[test]
    fn parses_flat_1x1_and_rgbe_decoding() -> Result<(), IrError> {
        let bytes = encode_rle_1x1([128, 64, 32, 129]);
        let image = parse_hdr(&bytes)?;
        assert_eq!((image.width, image.height), (1, 1));
        assert!((image.pixels[0][0] - 1.0).abs() < 1e-6);
        assert!((image.pixels[0][1] - 0.5).abs() < 1e-6);
        assert!((image.pixels[0][2] - 0.25).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn rejects_malformed_headers_and_truncation() {
        assert!(parse_hdr(b"not an hdr").is_err());
        assert!(parse_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 0 +X 1\n").is_err());
        assert!(parse_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n\x00").is_err());
        assert!(
            parse_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n+Y 1 +X 1\n\x00\x00\x00\x00")
                .is_err()
        );
    }
}
