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
