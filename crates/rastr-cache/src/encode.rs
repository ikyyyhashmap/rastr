//! Minimal lossless image encoding for packed RGB framebuffers.
//!
//! The buffer layout is the one produced by `rastr-backend::execute_frame`:
//! tightly packed rows of RGB bytes (`width * height * 3` total).
//!
//! Supported formats:
//! - [`ImageFormat::Ppm`]: binary PPM (`P6\n<w> <h>\n255\n` + raw RGB bytes),
//!   zero-dependency and byte-exact for deterministic tests.
//! - [`ImageFormat::Png`]: lossless PNG via the `png` crate, for compact files.

use crate::CacheError;

/// Output image encoding format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// Binary portable pixmap (`P6`).
    Ppm,
    /// Lossless PNG.
    Png,
}

impl ImageFormat {
    /// Canonical lowercase file extension for this format.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Ppm => "ppm",
            Self::Png => "png",
        }
    }

    /// Parses a format from a file extension (case-insensitive).
    pub fn from_extension(extension: &str) -> Result<Self, CacheError> {
        if extension.eq_ignore_ascii_case("ppm") {
            Ok(Self::Ppm)
        } else if extension.eq_ignore_ascii_case("png") {
            Ok(Self::Png)
        } else {
            Err(CacheError::UnsupportedImageFormat {
                format: extension.to_string(),
            })
        }
    }

    /// Returns true when `bytes` starts with this format's signature.
    pub(crate) fn matches_bytes(self, bytes: &[u8]) -> bool {
        match self {
            Self::Ppm => bytes.starts_with(b"P6\n"),
            Self::Png => bytes.starts_with(PNG_SIGNATURE),
        }
    }
}

const PNG_SIGNATURE: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Encodes a packed RGB buffer (`width * height * 3` bytes) into `format`.
///
/// Fails loudly if the dimensions are zero, the buffer length does not match
/// `width * height * 3`, or the size calculation overflows `usize`.
pub fn encode_image(
    rgb: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<Vec<u8>, CacheError> {
    if width == 0 || height == 0 {
        return Err(CacheError::InvalidImageDimensions { width, height });
    }
    let expected = expected_rgb_len(width, height)?;
    if rgb.len() != expected {
        return Err(CacheError::RgbLengthMismatch {
            width,
            height,
            expected,
            actual: rgb.len(),
        });
    }
    match format {
        ImageFormat::Ppm => Ok(encode_ppm(rgb, width, height)),
        ImageFormat::Png => encode_png(rgb, width, height),
    }
}

/// A decoded RGB8 image together with its dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Tightly packed RGB bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

/// Decodes a PPM (`P6`, maxval 255) or PNG RGB/RGBA image into packed RGB8.
///
/// Fails loudly on malformed headers, unsupported color types (e.g. grayscale
/// or indexed PNG), truncated pixel payloads, and trailing PPM bytes.
pub fn decode_image(bytes: &[u8]) -> Result<DecodedImage, CacheError> {
    if bytes.starts_with(b"P6") {
        decode_ppm(bytes)
    } else if bytes.starts_with(PNG_SIGNATURE) {
        decode_png(bytes)
    } else {
        Err(CacheError::ImageDecode(
            "unrecognized image data; expected binary PPM (P6) or PNG".to_string(),
        ))
    }
}

fn decode_ppm(bytes: &[u8]) -> Result<DecodedImage, CacheError> {
    let mut pos = 0_usize;
    let magic = next_ppm_token(bytes, &mut pos)?;
    if magic != "P6" {
        return Err(CacheError::ImageDecode(format!(
            "PPM magic `{magic}` is not P6"
        )));
    }
    let width = parse_ppm_u32(bytes, &mut pos, "width")?;
    let height = parse_ppm_u32(bytes, &mut pos, "height")?;
    let maxval = parse_ppm_u32(bytes, &mut pos, "maxval")?;
    if maxval != 255 {
        return Err(CacheError::ImageDecode(format!(
            "PPM maxval {maxval} is unsupported; expected 255"
        )));
    }
    if width == 0 || height == 0 {
        return Err(CacheError::InvalidImageDimensions { width, height });
    }
    let expected = expected_rgb_len(width, height)?;
    // Exactly one whitespace byte separates the header from raw pixel data.
    let Some(&separator) = bytes.get(pos) else {
        return Err(CacheError::ImageDecode(
            "PPM header ends before pixel data".to_string(),
        ));
    };
    if !separator.is_ascii_whitespace() {
        return Err(CacheError::ImageDecode(
            "PPM header maxval is not followed by whitespace".to_string(),
        ));
    }
    pos += 1;
    if separator == b'\r' && bytes.get(pos) == Some(&b'\n') {
        pos += 1;
    }
    let payload = bytes
        .get(pos..)
        .ok_or_else(|| CacheError::ImageDecode("PPM pixel payload missing".to_string()))?;
    if payload.len() != expected {
        return Err(CacheError::ImageDecode(format!(
            "PPM pixel payload length {} does not match {width}x{height}x3 = {expected}",
            payload.len()
        )));
    }
    Ok(DecodedImage {
        width,
        height,
        rgb: payload.to_vec(),
    })
}

fn next_ppm_token<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a str, CacheError> {
    loop {
        while bytes
            .get(*pos)
            .is_some_and(|byte| byte.is_ascii_whitespace())
        {
            *pos += 1;
        }
        if bytes.get(*pos) == Some(&b'#') {
            while bytes.get(*pos).is_some_and(|byte| *byte != b'\n') {
                *pos += 1;
            }
            continue;
        }
        break;
    }
    let start = *pos;
    while bytes
        .get(*pos)
        .is_some_and(|byte| !byte.is_ascii_whitespace() && *byte != b'#')
    {
        *pos += 1;
    }
    if *pos == start {
        return Err(CacheError::ImageDecode(
            "unexpected end of PPM header".to_string(),
        ));
    }
    std::str::from_utf8(&bytes[start..*pos])
        .map_err(|_| CacheError::ImageDecode("PPM header is not valid UTF-8".to_string()))
}

fn parse_ppm_u32(bytes: &[u8], pos: &mut usize, field: &str) -> Result<u32, CacheError> {
    let token = next_ppm_token(bytes, pos)?;
    token
        .parse::<u32>()
        .map_err(|_| CacheError::ImageDecode(format!("PPM {field} `{token}` is not a u32")))
}

fn decode_png(bytes: &[u8]) -> Result<DecodedImage, CacheError> {
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder
        .read_info()
        .map_err(|error| CacheError::ImageDecode(format!("PNG header error: {error}")))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| CacheError::ImageDecode("PNG output buffer size unavailable".to_string()))?;
    let mut buffer = vec![0_u8; size];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|error| CacheError::ImageDecode(format!("PNG decode error: {error}")))?;
    let data = &buffer[..info.buffer_size()];
    let rgb = match info.color_type {
        png::ColorType::Rgb => {
            let expected = expected_rgb_len(info.width, info.height)?;
            if data.len() != expected {
                return Err(CacheError::ImageDecode(format!(
                    "PNG RGB payload length {} does not match {}x{}x3 = {expected}",
                    data.len(),
                    info.width,
                    info.height
                )));
            }
            data.to_vec()
        }
        png::ColorType::Rgba => {
            let expected = expected_rgb_len(info.width, info.height)?;
            if data.len() != expected / 3 * 4 {
                return Err(CacheError::ImageDecode(format!(
                    "PNG RGBA payload length {} does not match {}x{}x4",
                    data.len(),
                    info.width,
                    info.height
                )));
            }
            let mut out = Vec::with_capacity(expected);
            for pixel in data.chunks_exact(4) {
                out.extend_from_slice(&pixel[..3]);
            }
            out
        }
        other => {
            return Err(CacheError::ImageDecode(format!(
                "unsupported PNG color type {other:?}; expected RGB or RGBA"
            )));
        }
    };
    Ok(DecodedImage {
        width: info.width,
        height: info.height,
        rgb,
    })
}

/// Computes and checks the expected packed RGB byte length for a frame.
fn expected_rgb_len(width: u32, height: u32) -> Result<usize, CacheError> {
    let overflow = || CacheError::ImageSizeOverflow { width, height };
    let width_usize = usize::try_from(width).map_err(|_| overflow())?;
    let height_usize = usize::try_from(height).map_err(|_| overflow())?;
    width_usize
        .checked_mul(height_usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(overflow)
}

fn encode_ppm(rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    let header = format!("P6\n{width} {height}\n255\n");
    let mut out = Vec::with_capacity(header.len() + rgb.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(rgb);
    out
}

fn encode_png(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, CacheError> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|error| CacheError::PngEncode(error.to_string()))?;
        writer
            .write_image_data(rgb)
            .map_err(|error| CacheError::PngEncode(error.to_string()))?;
        writer
            .finish()
            .map_err(|error| CacheError::PngEncode(error.to_string()))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppm_matches_exact_header_and_payload() -> Result<(), CacheError> {
        let rgb = vec![
            255, 0, 0, // pixel (0,0)
            0, 255, 0, // pixel (1,0)
            0, 0, 255, // pixel (0,1)
            10, 20, 30, // pixel (1,1)
        ];
        let encoded = encode_image(&rgb, 2, 2, ImageFormat::Ppm)?;
        let expected = b"P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\x0a\x14\x1e";
        assert_eq!(encoded, expected);
        assert!(ImageFormat::Ppm.matches_bytes(&encoded));
        Ok(())
    }

    #[test]
    fn ppm_encoding_is_deterministic() -> Result<(), CacheError> {
        let rgb = vec![1, 2, 3, 4, 5, 6];
        let first = encode_image(&rgb, 2, 1, ImageFormat::Ppm)?;
        let second = encode_image(&rgb, 2, 1, ImageFormat::Ppm)?;
        assert_eq!(first, second);
        Ok(())
    }

    #[test]
    fn rejects_rgb_length_mismatch() {
        let result = encode_image(&[0, 0, 0], 2, 1, ImageFormat::Ppm);
        assert!(matches!(
            result,
            Err(CacheError::RgbLengthMismatch {
                width: 2,
                height: 1,
                expected: 6,
                actual: 3
            })
        ));
    }

    #[test]
    fn rejects_zero_dimensions() {
        assert!(matches!(
            encode_image(&[], 0, 1, ImageFormat::Ppm),
            Err(CacheError::InvalidImageDimensions { .. })
        ));
        assert!(matches!(
            encode_image(&[], 1, 0, ImageFormat::Ppm),
            Err(CacheError::InvalidImageDimensions { .. })
        ));
    }

    #[test]
    fn png_encodes_and_decodes_losslessly() -> Result<(), Box<dyn std::error::Error>> {
        let rgb = vec![0, 0, 0, 255, 255, 255, 12, 34, 56, 78, 90, 123];
        let encoded = encode_image(&rgb, 2, 2, ImageFormat::Png)?;
        assert!(ImageFormat::Png.matches_bytes(&encoded));

        let decoder = png::Decoder::new(std::io::Cursor::new(&encoded));
        let mut reader = decoder.read_info()?;
        let size = reader
            .output_buffer_size()
            .ok_or("png output buffer size unavailable")?;
        let mut buffer = vec![0_u8; size];
        let info = reader.next_frame(&mut buffer)?;
        assert_eq!(info.width, 2);
        assert_eq!(info.height, 2);
        assert_eq!(&buffer[..info.buffer_size()], rgb.as_slice());
        Ok(())
    }

    #[test]
    fn parses_extensions() -> Result<(), CacheError> {
        assert_eq!(ImageFormat::from_extension("ppm")?, ImageFormat::Ppm);
        assert_eq!(ImageFormat::from_extension("PNG")?, ImageFormat::Png);
        assert!(matches!(
            ImageFormat::from_extension("jpg"),
            Err(CacheError::UnsupportedImageFormat { .. })
        ));
        Ok(())
    }
}
