//! Content-addressed disk cache for rendered Layer 0 frames.
//!
//! Cache entries are keyed by the SHA-256 digest of the canonical `.rbc`
//! bytes. Image bytes (PPM or PNG) are stored on disk and written atomically
//! (temporary file in the same directory, then rename) so interrupted runs
//! never leave a partially written cache entry.
//!
//! The cache is stateless apart from its root directory: every lookup renders
//! nothing and every miss renders exactly one self-contained frame program.

#![warn(missing_docs)]

use rastr_backend::BackendError;
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub mod encode;

pub use encode::{DecodedImage, ImageFormat, decode_image, encode_image};

/// Default cache directory name used by tooling when no directory is given.
pub const CACHE_DIR_NAME: &str = ".rastr-cache";

/// Returns the lowercase hex SHA-256 digest of the exact `.rbc` byte slice.
pub fn cache_key(rbc_bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(rbc_bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

/// Errors returned by the frame cache and image encoder.
#[derive(Debug, Error)]
pub enum CacheError {
    /// A filesystem operation failed.
    #[error("i/o error for `{path}`: {source}")]
    Io {
        /// Path involved in the failed operation.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// Rendering a frame through the backend failed.
    #[error("backend execution failed: {0}")]
    Backend(#[from] BackendError),
    /// A cache key is empty, too long, or contains path-unsafe characters.
    #[error(
        "invalid cache key `{key}`: expected non-empty ASCII [A-Za-z0-9._-] with no `..` or path separators"
    )]
    InvalidKey {
        /// The rejected key.
        key: String,
    },
    /// No unique temporary file name could be created in the cache directory.
    #[error("could not create a unique temporary file in `{dir}` for cache key `{key}`")]
    TempFileUnavailable {
        /// Cache root directory.
        dir: PathBuf,
        /// Cache key being stored.
        key: String,
    },
    /// A cached entry exists under the key but holds a different image format.
    #[error("cached entry for key `{key}` does not match requested image format {expected:?}")]
    FormatMismatch {
        /// Cache key of the entry.
        key: String,
        /// Format requested by the caller.
        expected: ImageFormat,
    },
    /// Image dimensions are zero.
    #[error("invalid image dimensions {width}x{height}: dimensions must be non-zero")]
    InvalidImageDimensions {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },
    /// `width * height * 3` overflowed `usize`.
    #[error("image size overflow for {width}x{height} RGB buffer")]
    ImageSizeOverflow {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },
    /// The RGB buffer length does not match `width * height * 3`.
    #[error("rgb buffer length {actual} does not match {width}x{height}x3 = {expected}")]
    RgbLengthMismatch {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
        /// Expected byte length.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// The requested image format is not supported.
    #[error("unsupported image format `{format}`; expected `ppm` or `png`")]
    UnsupportedImageFormat {
        /// The rejected format or extension string.
        format: String,
    },
    /// PNG encoding failed.
    #[error("png encoding failed: {0}")]
    PngEncode(String),
    /// Image decoding failed.
    #[error("image decoding failed: {0}")]
    ImageDecode(String),
}

/// Result of [`FrameCache::get_or_render_rbc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheResult {
    /// Content address (lowercase hex SHA-256) of the input `.rbc` bytes.
    pub key: String,
    /// Encoded image bytes (PPM or PNG, per requested [`ImageFormat`]).
    pub bytes: Vec<u8>,
    /// True when the bytes came from an existing cache entry; false when the
    /// frame was rendered and stored during this call.
    pub hit: bool,
}

/// Content-addressed on-disk frame cache rooted at a directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameCache {
    root: PathBuf,
}

impl FrameCache {
    /// Opens (creating if missing) a cache rooted at `root`.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, CacheError> {
        let root = root.into();
        fs::create_dir_all(&root).map_err(|source| CacheError::Io {
            path: root.clone(),
            source,
        })?;
        Ok(Self { root })
    }

    /// Returns the cache root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Looks up raw image bytes for `key`, returning `None` on a cache miss.
    pub fn lookup(&self, key: &str) -> Result<Option<Vec<u8>>, CacheError> {
        validate_key(key)?;
        let path = self.entry_path(key);
        match fs::read(&path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(CacheError::Io { path, source }),
        }
    }

    /// Atomically stores `image_bytes` under `key` and returns the final path.
    ///
    /// Writes to a unique temporary file in the cache directory, flushes it to
    /// disk, then renames it into place. On any failure the temporary file is
    /// removed.
    pub fn store(&self, key: &str, image_bytes: &[u8]) -> Result<PathBuf, CacheError> {
        validate_key(key)?;
        fs::create_dir_all(&self.root).map_err(|source| CacheError::Io {
            path: self.root.clone(),
            source,
        })?;
        let final_path = self.entry_path(key);
        let pid = std::process::id();

        for attempt in 0..1024_u32 {
            let temp_path = self.root.join(format!(".tmp-{key}-{pid}-{attempt}"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp_path)
            {
                Ok(mut file) => {
                    if let Err(source) = write_and_sync(&mut file, image_bytes) {
                        drop(file);
                        let _ = fs::remove_file(&temp_path);
                        return Err(CacheError::Io {
                            path: temp_path,
                            source,
                        });
                    }
                    drop(file);
                    if let Err(source) = fs::rename(&temp_path, &final_path) {
                        let _ = fs::remove_file(&temp_path);
                        return Err(CacheError::Io {
                            path: final_path,
                            source,
                        });
                    }
                    return Ok(final_path);
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(source) => {
                    return Err(CacheError::Io {
                        path: temp_path,
                        source,
                    });
                }
            }
        }

        Err(CacheError::TempFileUnavailable {
            dir: self.root.clone(),
            key: key.to_string(),
        })
    }

    /// Returns cached image bytes for `rbc_bytes`, rendering and storing on a
    /// miss.
    ///
    /// On a cache miss the `.rbc` bytes are executed through `rastr-backend`,
    /// encoded to `format`, and stored atomically under [`cache_key`].
    pub fn get_or_render_rbc(
        &self,
        rbc_bytes: &[u8],
        format: ImageFormat,
    ) -> Result<CacheResult, CacheError> {
        let key = cache_key(rbc_bytes);
        if let Some(bytes) = self.lookup(&key)? {
            if !format.matches_bytes(&bytes) {
                return Err(CacheError::FormatMismatch {
                    key,
                    expected: format,
                });
            }
            return Ok(CacheResult {
                key,
                bytes,
                hit: true,
            });
        }

        let (header, rgb) = rastr_backend::execute_rbc(rbc_bytes)?;
        let bytes = encode_image(&rgb, header.width, header.height, format)?;
        self.store(&key, &bytes)?;
        Ok(CacheResult {
            key,
            bytes,
            hit: false,
        })
    }

    fn entry_path(&self, key: &str) -> PathBuf {
        self.root.join(key)
    }
}

fn validate_key(key: &str) -> Result<(), CacheError> {
    let valid = !key.is_empty()
        && key.len() <= 128
        && key != "."
        && key != ".."
        && !key.contains("..")
        && key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'));
    if valid {
        Ok(())
    } else {
        Err(CacheError::InvalidKey {
            key: key.to_string(),
        })
    }
}

fn write_and_sync(file: &mut fs::File, bytes: &[u8]) -> io::Result<()> {
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rastr_backend::execute_rbc;
    use rastr_ir::{FrameHeader, FrameProgram, Op, Rational, Rgb, encode_rbc};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rastr-cache-test-{}-{name}-{id}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        Ok(dir)
    }

    fn sample_program() -> FrameProgram {
        FrameProgram {
            header: FrameHeader {
                width: 4,
                height: 3,
                frame_index: 7,
                rate: Rational { num: 30, den: 1 },
            },
            ops: vec![
                Op::Clear {
                    rgb: Rgb([10, 20, 30]),
                },
                Op::FillSpan {
                    offset: 0,
                    count: 4,
                    rgb: Rgb([40, 50, 60]),
                },
                Op::BlitRect {
                    x: 1,
                    y: 1,
                    w: 2,
                    h: 2,
                    rgb: Rgb([70, 80, 90]),
                },
                Op::BlitPixels {
                    offset: 0,
                    stride: 4,
                    w: 2,
                    h: 1,
                    pixels: vec![1, 2, 3, 4, 5, 6],
                },
            ],
        }
    }

    #[test]
    fn cache_key_is_lowercase_sha256_hex() {
        assert_eq!(
            cache_key(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let key = cache_key(b"some rbc bytes");
        assert_eq!(key.len(), 64);
        assert!(
            key.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        );
    }

    #[test]
    fn identical_rbc_hits_cache_and_does_not_rerender() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_dir("identical")?;
        let cache = FrameCache::open(&dir)?;
        let program = sample_program();
        let rbc = encode_rbc(&program)?;
        let key = cache_key(&rbc);

        let first = cache.get_or_render_rbc(&rbc, ImageFormat::Ppm)?;
        assert!(!first.hit, "first call must be a miss");
        assert_eq!(first.key, key);
        assert!(first.bytes.starts_with(b"P6\n"));

        let second = cache.get_or_render_rbc(&rbc, ImageFormat::Ppm)?;
        assert!(second.hit, "second call must be a hit");
        assert_eq!(second.key, key);
        assert_eq!(first.bytes, second.bytes);

        // Prove a hit never calls the backend: an invalid `.rbc` whose key was
        // prepopulated with valid PPM bytes must return a hit, not an error.
        let sentinel_rbc = b"not a valid rbc program";
        let sentinel_key = cache_key(sentinel_rbc);
        let sentinel_ppm = b"P6\n1 1\n255\n\x01\x02\x03";
        cache.store(&sentinel_key, sentinel_ppm)?;
        let sentinel_result = cache.get_or_render_rbc(sentinel_rbc, ImageFormat::Ppm)?;
        assert!(sentinel_result.hit);
        assert_eq!(sentinel_result.bytes, sentinel_ppm.to_vec());

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn mutating_rbc_byte_changes_key_and_misses() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_dir("mutated")?;
        let cache = FrameCache::open(&dir)?;
        let program = sample_program();
        let rbc = encode_rbc(&program)?;
        let mut mutated = rbc.clone();
        // Flip one byte inside the clear RGB payload (header is 34 bytes, tag
        // at 34, rgb at 35..38).
        mutated[35] ^= 0x01;
        assert_ne!(rbc, mutated);

        let key_original = cache_key(&rbc);
        let key_mutated = cache_key(&mutated);
        assert_ne!(key_original, key_mutated);

        let first = cache.get_or_render_rbc(&rbc, ImageFormat::Ppm)?;
        assert!(!first.hit);
        let mutated_result = cache.get_or_render_rbc(&mutated, ImageFormat::Ppm)?;
        assert!(
            !mutated_result.hit,
            "mutated rbc must miss even after original hit"
        );
        assert_ne!(first.key, mutated_result.key);
        assert_ne!(first.bytes, mutated_result.bytes);

        assert!(cache.get_or_render_rbc(&rbc, ImageFormat::Ppm)?.hit);
        assert!(cache.get_or_render_rbc(&mutated, ImageFormat::Ppm)?.hit);

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn ppm_matches_execute_rbc_framebuffer_exactly() -> Result<(), Box<dyn std::error::Error>> {
        let program = sample_program();
        let rbc = encode_rbc(&program)?;
        let (header, rgb) = execute_rbc(&rbc)?;
        let ppm = encode_image(&rgb, header.width, header.height, ImageFormat::Ppm)?;

        let expected_prefix = format!("P6\n{} {}\n255\n", header.width, header.height);
        assert!(ppm.starts_with(expected_prefix.as_bytes()));
        assert_eq!(&ppm[expected_prefix.len()..], &rgb[..]);

        let dir = temp_dir("ppm-match")?;
        let cache = FrameCache::open(&dir)?;
        let result = cache.get_or_render_rbc(&rbc, ImageFormat::Ppm)?;
        assert_eq!(result.bytes, ppm);

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn atomic_store_leaves_no_temp_files() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_dir("atomic")?;
        let cache = FrameCache::open(&dir)?;
        let key = cache_key(b"frame-bytes");
        let payload = b"P6\n1 1\n255\n\x09\x08\x07";
        let final_path = cache.store(&key, payload)?;

        assert_eq!(final_path, dir.join(&key));
        assert_eq!(fs::read(&final_path)?, payload);
        assert_eq!(cache.lookup(&key)?, Some(payload.to_vec()));

        let entries: Vec<String> = fs::read_dir(&dir)?
            .map(|entry| -> Result<String, Box<dyn std::error::Error>> {
                Ok(entry?.file_name().to_string_lossy().into_owned())
            })
            .collect::<Result<_, _>>()?;
        assert_eq!(
            entries,
            vec![key.clone()],
            "only the final entry may remain"
        );
        assert!(entries.iter().all(|name| !name.starts_with(".tmp-")));

        // Overwrite atomically too.
        let payload2 = b"P6\n1 1\n255\n\x01\x01\x01";
        let final_path2 = cache.store(&key, payload2)?;
        assert_eq!(final_path2, final_path);
        assert_eq!(fs::read(&final_path)?, payload2);
        let entries_after: Vec<String> = fs::read_dir(&dir)?
            .map(|entry| -> Result<String, Box<dyn std::error::Error>> {
                Ok(entry?.file_name().to_string_lossy().into_owned())
            })
            .collect::<Result<_, _>>()?;
        assert_eq!(entries_after, vec![key]);

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn lookup_missing_returns_none() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_dir("missing")?;
        let cache = FrameCache::open(&dir)?;
        assert_eq!(cache.lookup("missing-key")?, None);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn rejects_path_unsafe_cache_keys() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_dir("bad-keys")?;
        let cache = FrameCache::open(&dir)?;
        for key in ["", "..", ".", "../evil", "a/b", "a\\b", "with space"] {
            assert!(
                matches!(cache.lookup(key), Err(CacheError::InvalidKey { .. })),
                "lookup must reject key `{key}`"
            );
            assert!(
                matches!(cache.store(key, b"x"), Err(CacheError::InvalidKey { .. })),
                "store must reject key `{key}`"
            );
        }
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn format_mismatch_is_an_explicit_error() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_dir("format-mismatch")?;
        let cache = FrameCache::open(&dir)?;
        let program = sample_program();
        let rbc = encode_rbc(&program)?;
        let key = cache_key(&rbc);

        let ppm = cache.get_or_render_rbc(&rbc, ImageFormat::Ppm)?;
        assert!(!ppm.hit);
        assert_eq!(ppm.key, key);

        assert!(matches!(
            cache.get_or_render_rbc(&rbc, ImageFormat::Png),
            Err(CacheError::FormatMismatch {
                expected: ImageFormat::Png,
                ..
            })
        ));

        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
