#!/usr/bin/env python3
"""Deterministic Keyflow parity harness for rastr rendered frames.

Compares rendered rastr frames (``frame_XXXXXX.png``/``.ppm`` in a frames
directory, or an optional rastr clip) against reference Keyflow MP4 frames
extracted at exact timestamps with ``ffmpeg``.

Per-timestamp metrics (computed on a canonical resized comparison grid):

- 64-bit dHash Hamming distance (9x8 luminance gradient hash).
- 4x4 tile-grid MAE and the maximum tile MAE (RGB channels, 0..255).
- Global MAE (0..255) and PSNR in dB.
- Dominant bright-blob centroid drift (normalized frame fraction).

The manifest (``tests/golden/kf_parity_manifest.json``) holds the timestamps,
metric thresholds, and expected reference frame hashes/values. The harness
exits non-zero when any threshold is exceeded or an expected reference hash
drifts. ``--update-manifest`` writes the measured metrics and reference hashes
back into the manifest.

Only the Python standard library is required. Pillow and numpy are used when
installed for faster/cleaner image decode and resampling; the script falls
back to a pure-stdlib PPM/PNG decoder and bilinear resampler otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

try:  # Optional dependency: Pillow.
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover - optional dependency
    Image = None
    ImageDraw = None
    ImageFont = None

try:  # Optional dependency: numpy (currently used only for availability checks).
    import numpy as np
except Exception:  # pragma: no cover - optional dependency
    np = None


DEFAULT_TIMESTAMPS = [
    14.0,
    22.0,
    34.2,
    34.6,
    35.0,
    35.556,
    35.8,
    36.6,
    37.4,
    38.0,
]
DEFAULT_STRIP_TIMESTAMPS = [34.2, 35.0, 35.8, 36.6, 37.4]
DEFAULT_REFERENCE = "/home/work/kf/projects/Keyflow_Project_2_1798454888559.mp4"
DEFAULT_COMPARE_SIZE = 256
DEFAULT_LUMA_THRESHOLD = 180.0
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "golden"
    / "kf_parity_manifest.json"
)


# ---------------------------------------------------------------------------
# Image decoding / encoding
# ---------------------------------------------------------------------------


class ImageData:
    """Tightly packed 8-bit RGB image."""

    __slots__ = ("width", "height", "rgb")

    def __init__(self, width: int, height: int, rgb: bytes):
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid image dimensions {width}x{height}")
        if len(rgb) != width * height * 3:
            raise ValueError(
                f"RGB byte length mismatch: expected {width * height * 3}, got {len(rgb)}"
            )
        self.width = width
        self.height = height
        self.rgb = rgb


def _read_ppm_tokens(data: bytes):
    """Yields whitespace-separated tokens, skipping # comments."""
    pos = 0
    length = len(data)
    while pos < length:
        byte = data[pos]
        if byte in b" \t\r\n":
            pos += 1
            continue
        if byte == ord("#"):
            while pos < length and data[pos] not in b"\r\n":
                pos += 1
            continue
        start = pos
        while pos < length and data[pos] not in b" \t\r\n#":
            pos += 1
        yield data[start:pos], pos


def load_ppm(data: bytes) -> ImageData:
    tokens = []
    pos = 0
    for token, end in _read_ppm_tokens(data):
        tokens.append(token)
        pos = end
        if len(tokens) == 4:
            break
    if len(tokens) < 4:
        raise ValueError("truncated PPM header")
    magic = tokens[0]
    if magic not in (b"P6", b"P3"):
        raise ValueError(f"unsupported PPM magic {magic!r}")
    width = int(tokens[1])
    height = int(tokens[2])
    maxval = int(tokens[3])
    if maxval != 255:
        raise ValueError(f"unsupported PPM maxval {maxval} (expected 255)")
    if magic == b"P3":
        values = []
        for token, _ in _read_ppm_tokens(data[pos:]):
            values.append(int(token))
            if len(values) == width * height * 3:
                break
        if len(values) != width * height * 3:
            raise ValueError("truncated ASCII PPM payload")
        return ImageData(width, height, bytes(values))
    # Binary P6: exactly one whitespace byte follows maxval.
    payload_start = pos + 1
    payload = data[payload_start:]
    expected = width * height * 3
    if len(payload) < expected:
        raise ValueError(
            f"truncated binary PPM payload: expected {expected}, got {len(payload)}"
        )
    return ImageData(width, height, payload[:expected])


def load_png_stdlib(data: bytes) -> ImageData:
    """Minimal 8-bit RGB/RGBA non-interlaced PNG decoder (stdlib fallback)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = interlace = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
        elif tag == b"IDAT":
            idat.extend(payload)
        elif tag == b"IEND":
            break
    if width is None or height is None:
        raise ValueError("PNG missing IHDR")
    if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
        raise ValueError(
            "stdlib PNG decoder supports only 8-bit non-interlaced RGB/RGBA PNGs"
        )
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    if len(raw) != (stride + 1) * height:
        raise ValueError("PNG payload length mismatch")
    rows = []
    prev = bytearray(stride)
    cursor = 0
    for _ in range(height):
        filter_type = raw[cursor]
        cursor += 1
        row = bytearray(raw[cursor : cursor + stride])
        cursor += stride
        if filter_type == 0:
            pass
        elif filter_type == 1:
            for i in range(channels, stride):
                row[i] = (row[i] + row[i - channels]) & 0xFF
        elif filter_type == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif filter_type == 3:
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                up = prev[i]
                up_left = prev[i - channels] if i >= channels else 0
                p = left + up - up_left
                pa = abs(p - left)
                pb = abs(p - up)
                pc = abs(p - up_left)
                predictor = left if (pa <= pb and pa <= pc) else (up if pb <= pc else up_left)
                row[i] = (row[i] + predictor) & 0xFF
        else:
            raise ValueError(f"unsupported PNG filter type {filter_type}")
        rows.append(row)
        prev = row
    if channels == 3:
        return ImageData(width, height, b"".join(bytes(row) for row in rows))
    out = bytearray(width * height * 3)
    dst = 0
    for row in rows:
        for x in range(width):
            src = x * 4
            out[dst] = row[src]
            out[dst + 1] = row[src + 1]
            out[dst + 2] = row[src + 2]
            dst += 3
    return ImageData(width, height, bytes(out))


def load_image_file(path: Path) -> ImageData:
    suffix = path.suffix.lower()
    data = path.read_bytes()
    if suffix in (".ppm", ".pnm"):
        return load_ppm(data)
    if suffix == ".png":
        if Image is not None:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                return ImageData(rgb.width, rgb.height, rgb.tobytes())
        return load_png_stdlib(data)
    if Image is not None:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            return ImageData(rgb.width, rgb.height, rgb.tobytes())
    raise ValueError(f"unsupported image format: {path}")


def write_ppm(path: Path, img: ImageData) -> None:
    header = f"P6\n{img.width} {img.height}\n255\n".encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + img.rgb)


def write_png_stdlib(path: Path, img: ImageData) -> None:
    stride = img.width * 3
    raw = bytearray()
    for y in range(img.height):
        raw.append(0)
        raw.extend(img.rgb[y * stride : (y + 1) * stride])

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", img.width, img.height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def save_image_file(path: Path, img: ImageData) -> None:
    suffix = path.suffix.lower()
    if suffix in (".ppm", ".pnm"):
        write_ppm(path, img)
        return
    if suffix == ".png":
        if Image is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.frombytes("RGB", (img.width, img.height), img.rgb).save(path)
        else:
            write_png_stdlib(path, img)
        return
    if Image is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes("RGB", (img.width, img.height), img.rgb).save(path)
        return
    raise ValueError(f"unsupported output image extension: {path}")


def resize_rgb_bilinear(
    width: int, height: int, rgb: bytes, out_w: int, out_h: int
) -> bytes:
    """Pure-stdlib deterministic bilinear resampler."""
    if width == out_w and height == out_h:
        return rgb
    out = bytearray(out_w * out_h * 3)
    dst = 0
    for oy in range(out_h):
        sy = (oy + 0.5) * height / out_h - 0.5
        sy = min(max(sy, 0.0), height - 1.0)
        y0 = int(math.floor(sy))
        y1 = min(y0 + 1, height - 1)
        ty = sy - y0
        for ox in range(out_w):
            sx = (ox + 0.5) * width / out_w - 0.5
            sx = min(max(sx, 0.0), width - 1.0)
            x0 = int(math.floor(sx))
            x1 = min(x0 + 1, width - 1)
            tx = sx - x0
            i00 = (y0 * width + x0) * 3
            i10 = (y0 * width + x1) * 3
            i01 = (y1 * width + x0) * 3
            i11 = (y1 * width + x1) * 3
            for channel in range(3):
                top = rgb[i00 + channel] * (1.0 - tx) + rgb[i10 + channel] * tx
                bottom = rgb[i01 + channel] * (1.0 - tx) + rgb[i11 + channel] * tx
                value = top * (1.0 - ty) + bottom * ty
                out[dst + channel] = max(0, min(255, int(round(value))))
            dst += 3
    return bytes(out)


def resize_image(img: ImageData, out_w: int, out_h: int) -> ImageData:
    if img.width == out_w and img.height == out_h:
        return img
    if Image is not None:
        with Image.frombytes("RGB", (img.width, img.height), img.rgb) as pil:
            resample = getattr(Image, "Resampling", Image).LANCZOS
            resized = pil.resize((out_w, out_h), resample)
            return ImageData(out_w, out_h, resized.tobytes())
    return ImageData(
        out_w,
        out_h,
        resize_rgb_bilinear(img.width, img.height, img.rgb, out_w, out_h),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _luma_grid(img: ImageData):
    """Returns a flat row-major float luma grid in 0..255."""
    rgb = img.rgb
    count = img.width * img.height
    luma = [0.0] * count
    src = 0
    for index in range(count):
        r = rgb[src]
        g = rgb[src + 1]
        b = rgb[src + 2]
        luma[index] = 0.2126 * r + 0.7152 * g + 0.0722 * b
        src += 3
    return luma


def _sample_luma_bilinear(luma, width, height, x, y):
    x = min(max(x, 0.0), width - 1.0)
    y = min(max(y, 0.0), height - 1.0)
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)
    tx = x - x0
    ty = y - y0
    p00 = luma[y0 * width + x0]
    p10 = luma[y0 * width + x1]
    p01 = luma[y1 * width + x0]
    p11 = luma[y1 * width + x1]
    top = p00 * (1.0 - tx) + p10 * tx
    bottom = p01 * (1.0 - tx) + p11 * tx
    return top * (1.0 - ty) + bottom * ty


def compute_dhash64(luma, width: int, height: int) -> int:
    """64-bit difference hash over a 9x8 luminance resample."""
    grid = []
    for gy in range(8):
        sy = (gy + 0.5) * height / 8.0 - 0.5
        row = []
        for gx in range(9):
            sx = (gx + 0.5) * width / 9.0 - 0.5
            row.append(_sample_luma_bilinear(luma, width, height, sx, sy))
        grid.append(row)
    bits = 0
    for gy in range(8):
        for gx in range(8):
            bit = 1 if grid[gy][gx] > grid[gy][gx + 1] else 0
            bits = (bits << 1) | bit
    return bits


def bright_blob_centroid(luma, width: int, height: int, threshold: float):
    """Luminance-weighted centroid of pixels >= threshold (normalized coords)."""
    total_weight = 0.0
    cx = 0.0
    cy = 0.0
    for y in range(height):
        base = y * width
        for x in range(width):
            value = luma[base + x]
            if value >= threshold:
                weight = value
                total_weight += weight
                cx += ((x + 0.5) / width) * weight
                cy += ((y + 0.5) / height) * weight
    if total_weight <= 0.0:
        return None
    return (cx / total_weight, cy / total_weight)


def compute_metrics(
    rastr: ImageData,
    reference: ImageData,
    luma_threshold: float = DEFAULT_LUMA_THRESHOLD,
):
    """Computes all parity metrics for two same-sized RGB images."""
    if rastr.width != reference.width or rastr.height != reference.height:
        raise ValueError("metric inputs must share dimensions")
    width = rastr.width
    height = rastr.height
    a = rastr.rgb
    b = reference.rgb
    total_abs = 0
    total_sq = 0
    total_channels = width * height * 3
    tile_abs = [[0] * 4 for _ in range(4)]
    tile_count = [[0] * 4 for _ in range(4)]
    for y in range(height):
        tile_y = min(3, (y * 4) // height)
        row = y * width * 3
        for x in range(width):
            tile_x = min(3, (x * 4) // width)
            offset = row + x * 3
            dr = a[offset] - b[offset]
            dg = a[offset + 1] - b[offset + 1]
            db = a[offset + 2] - b[offset + 2]
            abs_sum = abs(dr) + abs(dg) + abs(db)
            total_abs += abs_sum
            total_sq += dr * dr + dg * dg + db * db
            tile_abs[tile_y][tile_x] += abs_sum
            tile_count[tile_y][tile_x] += 3
    global_mae = total_abs / total_channels
    mse = total_sq / total_channels
    if mse <= 0.0:
        psnr_db = None  # Infinite PSNR (identical frames); JSON-safe null.
    else:
        psnr_db = 10.0 * math.log10((255.0 * 255.0) / mse)
    tile_maes = []
    max_tile_mae = 0.0
    for ty in range(4):
        row_values = []
        for tx in range(4):
            count = tile_count[ty][tx]
            value = (tile_abs[ty][tx] / count) if count > 0 else 0.0
            row_values.append(value)
            if value > max_tile_mae:
                max_tile_mae = value
        tile_maes.append(row_values)

    rastr_luma = _luma_grid(rastr)
    ref_luma = _luma_grid(reference)
    rastr_hash = compute_dhash64(rastr_luma, width, height)
    ref_hash = compute_dhash64(ref_luma, width, height)
    hamming = bin(rastr_hash ^ ref_hash).count("1")

    rastr_centroid = bright_blob_centroid(rastr_luma, width, height, luma_threshold)
    ref_centroid = bright_blob_centroid(ref_luma, width, height, luma_threshold)
    if rastr_centroid is None and ref_centroid is None:
        centroid_drift = 0.0
        centroid_drift_px = 0.0
        blob_present = False
    elif rastr_centroid is None or ref_centroid is None:
        centroid_drift = 1.0
        centroid_drift_px = float(max(width, height))
        blob_present = True
    else:
        dx = rastr_centroid[0] - ref_centroid[0]
        dy = rastr_centroid[1] - ref_centroid[1]
        centroid_drift = math.hypot(dx, dy)
        centroid_drift_px = math.hypot(dx * width, dy * height)
        blob_present = True

    return {
        "dhash_hamming": hamming,
        "rastr_dhash64": f"{rastr_hash:016x}",
        "reference_dhash64": f"{ref_hash:016x}",
        "max_tile_mae": max_tile_mae,
        "tile_mae_grid": tile_maes,
        "global_mae": global_mae,
        "psnr_db": psnr_db,
        "centroid_drift": centroid_drift,
        "centroid_drift_px": centroid_drift_px,
        "rastr_centroid": list(rastr_centroid) if rastr_centroid else None,
        "reference_centroid": list(ref_centroid) if ref_centroid else None,
        "blob_present": blob_present,
    }


# ---------------------------------------------------------------------------
# ffmpeg / ffprobe
# ---------------------------------------------------------------------------


def probe_video(path: Path):
    """Returns (width, height, fps_float, fps_rational) using ffprobe."""
    if shutil.which("ffprobe") is None:
        return None
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    output = subprocess.run(
        command, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if output.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {path}: {output.stderr.decode('utf-8', 'replace').strip()}"
        )
    info = json.loads(output.stdout.decode("utf-8"))
    streams = info.get("streams") or []
    if not streams:
        raise RuntimeError(f"no video stream found in {path}")
    stream = streams[0]
    width = int(stream["width"])
    height = int(stream["height"])
    rate_text = str(stream.get("r_frame_rate", "0/0"))
    if "/" in rate_text:
        num_text, den_text = rate_text.split("/", 1)
        num = int(num_text)
        den = int(den_text)
        fps = num / den if den else 0.0
    else:
        num = int(float(rate_text))
        den = 1
        fps = float(rate_text)
    return width, height, fps, [num, den]


def extract_reference_frame_by_index(
    ffmpeg: str, video: Path, frame_index: int, width: int, height: int
) -> ImageData:
    """Extracts an exact frame by decoded frame index.

    Seeking with ``-ss timestamp`` selects the first frame at/after the
    timestamp, which can silently disagree with the quantized 24fps frame
    index used for rendered frames on fast transitions. Selecting by frame
    index keeps both sides on the same deterministic frame clock.
    """
    return extract_clip_frame_by_index(ffmpeg, video, frame_index, width, height)


def extract_clip_frame_by_index(
    ffmpeg: str, video: Path, frame_index: int, width: int, height: int
) -> ImageData:
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video),
        "-vf",
        f"select=eq(n\\,{frame_index})",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    output = subprocess.run(
        command, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if output.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed extracting frame {frame_index} from {video}: "
            f"{output.stderr.decode('utf-8', 'replace').strip()}"
        )
    expected = width * height * 3
    if len(output.stdout) != expected:
        raise RuntimeError(
            f"ffmpeg extracted {len(output.stdout)} bytes for rastr frame "
            f"{frame_index} (expected {expected})"
        )
    return ImageData(width, height, output.stdout)


# ---------------------------------------------------------------------------
# Frame lookup
# ---------------------------------------------------------------------------


def index_frames_dir(frames_dir: Path):
    mapping = {}
    for path in sorted(frames_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in (".png", ".ppm", ".pnm"):
            continue
        stem = path.stem
        if not stem.startswith("frame_"):
            continue
        digits = stem[len("frame_") :]
        if not digits.isdigit():
            continue
        index = int(digits)
        if index not in mapping:
            mapping[index] = path
    return mapping


def parse_timestamps(raw):
    if raw is None:
        return None
    values = []
    for item in raw:
        for piece in str(item).split(","):
            piece = piece.strip()
            if not piece:
                continue
            values.append(float(piece))
    return values


def timestamp_key(value: float) -> str:
    return format(value, ".10g")


def resolve_frame_index(
    timestamp: float,
    ordinal: int,
    manifest: dict,
    index_mode: str,
    render_fps: float,
    start_seconds: float,
    explicit_indices,
    ignore_manifest_indices: bool = False,
):
    if explicit_indices is not None:
        if ordinal >= len(explicit_indices) or explicit_indices[ordinal] is None:
            return None
        return int(explicit_indices[ordinal])
    frame_lookup = manifest.get("frame_lookup") or {}
    frame_indices = frame_lookup.get("frame_indices") or {}
    key = timestamp_key(timestamp)
    if (
        not ignore_manifest_indices
        and key in frame_indices
        and frame_indices[key] is not None
    ):
        return int(frame_indices[key])
    mode = index_mode or frame_lookup.get("mode") or "reference_fps"
    if mode == "ordinal":
        return ordinal
    if mode == "source_fps":
        index = int(round((timestamp - start_seconds) * render_fps))
        return index if index >= 0 else None
    # Default: reference_fps (frame index at the render fps from start_seconds).
    index = int(round((timestamp - start_seconds) * render_fps))
    return index if index >= 0 else None


# ---------------------------------------------------------------------------
# Strip building
# ---------------------------------------------------------------------------


def build_strip(
    tiles, timestamps, tile_w: int, tile_h: int, out_path: Path
) -> None:
    """Builds a top rastr / bottom Keyflow compare strip."""
    columns = len(timestamps)
    label_height = 18 if Image is not None else 0
    separator = 2
    width = columns * tile_w + (columns - 1) * separator
    height = 2 * tile_h + separator + 2 * label_height
    canvas = bytearray(b"\x10\x10\x10" * (width * height))

    def blit(tile: ImageData, dst_x: int, dst_y: int) -> None:
        for y in range(tile_h):
            src_row = y * tile_w * 3
            dst_row = ((dst_y + y) * width + dst_x) * 3
            canvas[dst_row : dst_row + tile_w * 3] = tile.rgb[src_row : src_row + tile_w * 3]

    for column, timestamp in enumerate(timestamps):
        rastr_tile, ref_tile = tiles[timestamp]
        dst_x = column * (tile_w + separator)
        top_y = label_height
        bottom_y = label_height + tile_h + separator + label_height
        blit(rastr_tile, dst_x, top_y)
        blit(ref_tile, dst_x, bottom_y)
        if label_height:
            # Horizontal separator lines between the two rows.
            for y in (label_height - 1, bottom_y - 1):
                row_start = y * width * 3
                canvas[row_start : row_start + width * 3] = b"\xff\xff\xff" * width

    image = ImageData(width, height, bytes(canvas))
    if Image is not None and ImageDraw is not None:
        pil = Image.frombytes("RGB", (width, height), image.rgb)
        draw = ImageDraw.Draw(pil)
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        for column, timestamp in enumerate(timestamps):
            x = column * (tile_w + separator) + 4
            label = f"{timestamp:.3f}s"
            draw.text((x, 3), f"rastr {label}", fill=(255, 255, 255), font=font)
            draw.text(
                (x, label_height + tile_h + separator + 3),
                f"keyflow {label}",
                fill=(255, 255, 255),
                font=font,
            )
        save_image_file(out_path, ImageData(width, height, pil.tobytes()))
    else:
        save_image_file(out_path, image)


# ---------------------------------------------------------------------------
# Manifest / CLI
# ---------------------------------------------------------------------------


def load_manifest(path: Path):
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def default_manifest_data() -> dict:
    return {
        "schema_version": 1,
        "description": (
            "Keyflow reference parity manifest: timestamps, metric thresholds, "
            "and expected reference hashes/values for tools/verify_parity.py."
        ),
        "reference": {
            "path": DEFAULT_REFERENCE,
            "width": 1072,
            "height": 1072,
            "fps": [24, 1],
        },
        "rastr": {
            "canvas": [1080, 1080],
            "fps": [90, 1],
            "frames": 4056,
        },
        "timestamps_seconds": DEFAULT_TIMESTAMPS,
        "strip_timestamps_seconds": DEFAULT_STRIP_TIMESTAMPS,
        "frame_lookup": {
            "mode": "reference_fps",
            "render_fps": 24.0,
            "start_seconds": 0.0,
            "frame_indices": {},
        },
        "compare": {
            "size": [DEFAULT_COMPARE_SIZE, DEFAULT_COMPARE_SIZE],
            "resize": "lanczos",
            "dhash_grid": [9, 8],
            "tile_grid": [4, 4],
            "centroid_luma_threshold": DEFAULT_LUMA_THRESHOLD,
        },
        "thresholds": {
            "dhash_hamming_max": 24,
            "max_tile_mae_max": 28.0,
            "global_mae_max": 14.0,
            "psnr_min_db": 19.0,
            "centroid_drift_max": 0.08,
        },
        "expected": {
            "reference_frame_sha256": {
                timestamp_key(t): None for t in DEFAULT_TIMESTAMPS
            },
            "metrics": {timestamp_key(t): None for t in DEFAULT_TIMESTAMPS},
        },
    }


def check_thresholds(metrics: dict, thresholds: dict):
    failures = []
    dhash_max = thresholds.get("dhash_hamming_max")
    if dhash_max is not None and metrics["dhash_hamming"] > dhash_max:
        failures.append(
            f"dhash_hamming {metrics['dhash_hamming']} > {dhash_max}"
        )
    tile_max = thresholds.get("max_tile_mae_max")
    if tile_max is not None and metrics["max_tile_mae"] > tile_max:
        failures.append(f"max_tile_mae {metrics['max_tile_mae']:.3f} > {tile_max}")
    mae_max = thresholds.get("global_mae_max")
    if mae_max is not None and metrics["global_mae"] > mae_max:
        failures.append(f"global_mae {metrics['global_mae']:.3f} > {mae_max}")
    psnr_min = thresholds.get("psnr_min_db")
    if (
        psnr_min is not None
        and metrics["psnr_db"] is not None
        and metrics["psnr_db"] < psnr_min
    ):
        failures.append(f"psnr_db {metrics['psnr_db']:.3f} < {psnr_min}")
    drift_max = thresholds.get("centroid_drift_max")
    if drift_max is not None and metrics["centroid_drift"] > drift_max:
        failures.append(
            f"centroid_drift {metrics['centroid_drift']:.4f} > {drift_max}"
        )
    return failures


def format_float(value, spec: str) -> str:
    if value is None:
        return "inf"
    return format(value, spec)


def run(args) -> int:
    manifest_path = Path(args.manifest) if args.manifest else DEFAULT_MANIFEST
    manifest = load_manifest(manifest_path)
    if not manifest:
        manifest = default_manifest_data()

    reference_path = Path(
        args.reference
        or (manifest.get("reference") or {}).get("path")
        or DEFAULT_REFERENCE
    )
    if not reference_path.is_file():
        print(f"error: reference video not found: {reference_path}", file=sys.stderr)
        return 2
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("error: ffmpeg is required to extract reference frames", file=sys.stderr)
        return 2

    probe = probe_video(reference_path)
    reference_info = manifest.get("reference") or {}
    if probe is not None:
        ref_width, ref_height, ref_fps, ref_fps_rat = probe
    else:
        ref_width = int(reference_info.get("width", 1072))
        ref_height = int(reference_info.get("height", 1072))
        fps_value = reference_info.get("fps", [24, 1])
        ref_fps_rat = [int(fps_value[0]), int(fps_value[1])]
        ref_fps = ref_fps_rat[0] / ref_fps_rat[1] if ref_fps_rat[1] else 0.0

    compare_cfg = manifest.get("compare") or {}
    default_size = compare_cfg.get("size", [DEFAULT_COMPARE_SIZE, DEFAULT_COMPARE_SIZE])
    compare_w = int(args.compare_size or default_size[0])
    compare_h = int(args.compare_size or default_size[1])
    luma_threshold = float(
        compare_cfg.get("centroid_luma_threshold", DEFAULT_LUMA_THRESHOLD)
    )
    thresholds = manifest.get("thresholds") or {}

    timestamps = parse_timestamps(args.timestamps)
    if not timestamps:
        timestamps = list(manifest.get("timestamps_seconds") or DEFAULT_TIMESTAMPS)
    if not timestamps:
        print("error: no timestamps provided", file=sys.stderr)
        return 2

    strip_timestamps = parse_timestamps(args.strip_timestamps)
    if not strip_timestamps:
        strip_timestamps = list(
            manifest.get("strip_timestamps_seconds") or DEFAULT_STRIP_TIMESTAMPS
        )

    frame_lookup = manifest.get("frame_lookup") or {}
    index_mode = args.index_mode or frame_lookup.get("mode") or "reference_fps"
    render_fps = (
        float(args.render_fps)
        if args.render_fps is not None
        else float(frame_lookup.get("render_fps", ref_fps))
    )
    if render_fps <= 0.0:
        print("error: render fps must be > 0", file=sys.stderr)
        return 2
    start_seconds = (
        float(args.start_seconds)
        if args.start_seconds is not None
        else float(frame_lookup.get("start_seconds", 0.0))
    )
    explicit_indices = None
    if args.frame_indices is not None:
        explicit_indices = []
        for piece in str(args.frame_indices).split(","):
            piece = piece.strip()
            explicit_indices.append(int(piece) if piece else None)

    frames_map = {}
    if args.frames_dir:
        frames_dir = Path(args.frames_dir)
        if not frames_dir.is_dir():
            print(f"error: frames directory not found: {frames_dir}", file=sys.stderr)
            return 2
        frames_map = index_frames_dir(frames_dir)

    rastr_clip = Path(args.rastr_clip) if args.rastr_clip else None
    if rastr_clip is not None and not rastr_clip.is_file():
        print(f"error: rastr clip not found: {rastr_clip}", file=sys.stderr)
        return 2
    rastr_clip_info = None
    if rastr_clip is not None:
        rastr_clip_info = probe_video(rastr_clip)
        if rastr_clip_info is None:
            print(
                "error: ffprobe is required to probe --rastr-clip",
                file=sys.stderr,
            )
            return 2

    expected = manifest.get("expected") or {}
    expected_ref_hashes = expected.get("reference_frame_sha256") or {}
    expected_metrics = expected.get("metrics") or {}

    reference_cache = {}
    resized_reference_cache = {}
    results = []
    failures_total = 0

    def reference_for(timestamp: float):
        if timestamp in reference_cache:
            return reference_cache[timestamp]
        reference_frame_index = int(round(timestamp * ref_fps))
        raw = extract_reference_frame_by_index(
            ffmpeg, reference_path, reference_frame_index, ref_width, ref_height
        )
        reference_cache[timestamp] = raw
        return raw

    def resized_reference_for(timestamp: float):
        if timestamp in resized_reference_cache:
            return resized_reference_cache[timestamp]
        resized = resize_image(reference_for(timestamp), compare_w, compare_h)
        resized_reference_cache[timestamp] = resized
        return resized

    for ordinal, timestamp in enumerate(timestamps):
        key = timestamp_key(timestamp)
        frame_index = resolve_frame_index(
            timestamp,
            ordinal,
            manifest,
            index_mode,
            render_fps,
            start_seconds,
            explicit_indices,
            ignore_manifest_indices=rastr_clip is not None,
        )
        frame_path = None
        rastr_image = None
        frame_source = None
        if frame_index is not None and frame_index in frames_map:
            frame_path = frames_map[frame_index]
            rastr_image = load_image_file(frame_path)
            frame_source = str(frame_path)
        elif rastr_clip is not None and frame_index is not None:
            clip_width, clip_height = rastr_clip_info[0], rastr_clip_info[1]
            rastr_image = extract_clip_frame_by_index(
                ffmpeg, rastr_clip, frame_index, clip_width, clip_height
            )
            frame_source = f"{rastr_clip}#{frame_index}"
        else:
            searched = (
                f"frame_{frame_index:06d}.png/.ppm"
                if frame_index is not None
                else "<negative index>"
            )
            results.append(
                {
                    "timestamp": timestamp,
                    "frame_index": frame_index,
                    "frame_source": None,
                    "error": f"missing rendered frame (searched {searched})",
                    "passed": False,
                    "failures": ["missing_frame"],
                }
            )
            failures_total += 1
            continue

        reference_raw = reference_for(timestamp)
        reference_sha = hashlib.sha256(reference_raw.rgb).hexdigest()
        expected_sha = expected_ref_hashes.get(key)
        reference_hash_ok = expected_sha is None or expected_sha == reference_sha
        if not reference_hash_ok:
            failures_total += 1

        rastr_resized = resize_image(rastr_image, compare_w, compare_h)
        ref_resized = resized_reference_for(timestamp)
        metrics = compute_metrics(rastr_resized, ref_resized, luma_threshold)
        metric_failures = check_thresholds(metrics, thresholds)
        if metric_failures:
            failures_total += 1
        passed = not metric_failures and reference_hash_ok
        result = {
            "timestamp": timestamp,
            "frame_index": frame_index,
            "frame_source": frame_source,
            "rastr_size": [rastr_image.width, rastr_image.height],
            "reference_size": [ref_width, ref_height],
            "reference_frame_sha256": reference_sha,
            "expected_reference_sha256": expected_sha,
            "reference_hash_ok": reference_hash_ok,
            "metrics": metrics,
            "threshold_failures": metric_failures,
            "passed": passed,
        }
        if key in expected_metrics and expected_metrics[key] is not None:
            result["expected_metrics"] = expected_metrics[key]
        results.append(result)

    # Per-timestamp table.
    print(
        f"reference: {reference_path} ({ref_width}x{ref_height} @ {ref_fps:g} fps); "
        f"compare: {compare_w}x{compare_h}"
    )
    header = (
        f"{'timestamp':>10} {'frame':>7} {'dHash':>6} {'tileMAE':>8} "
        f"{'MAE':>8} {'PSNR':>8} {'centroid':>9} {'refHash':>8} status"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        if "error" in result:
            print(
                f"{result['timestamp']:>10.3f} {str(result['frame_index']):>7} "
                f"{'-':>6} {'-':>8} {'-':>8} {'-':>8} {'-':>9} {'-':>8} "
                f"FAIL ({result['error']})"
            )
            continue
        metrics = result["metrics"]
        status = "PASS" if result["passed"] else "FAIL"
        details = []
        if result["threshold_failures"]:
            details.append("; ".join(result["threshold_failures"]))
        if not result["reference_hash_ok"]:
            details.append("reference hash mismatch")
        print(
            f"{result['timestamp']:>10.3f} {result['frame_index']:>7} "
            f"{metrics['dhash_hamming']:>6} {metrics['max_tile_mae']:>8.3f} "
            f"{metrics['global_mae']:>8.3f} {format_float(metrics['psnr_db'], '.2f'):>8} "
            f"{metrics['centroid_drift']:>9.4f} "
            f"{'ok' if result['reference_hash_ok'] else 'MISMATCH':>8} {status}"
            + (f" ({': '.join(details)})" if details else "")
        )

    compared = [r for r in results if "metrics" in r]
    summary = {
        "timestamp_count": len(results),
        "compared_count": len(compared),
        "passed_count": sum(1 for r in results if r.get("passed")),
        "failed_count": len(results) - sum(1 for r in results if r.get("passed")),
        "worst_dhash_hamming": max(
            (r["metrics"]["dhash_hamming"] for r in compared), default=None
        ),
        "worst_max_tile_mae": max(
            (r["metrics"]["max_tile_mae"] for r in compared), default=None
        ),
        "worst_global_mae": max(
            (r["metrics"]["global_mae"] for r in compared), default=None
        ),
        "worst_psnr_db": min(
            (
                r["metrics"]["psnr_db"]
                for r in compared
                if r["metrics"]["psnr_db"] is not None
            ),
            default=None,
        ),
        "worst_centroid_drift": max(
            (r["metrics"]["centroid_drift"] for r in compared), default=None
        ),
        "thresholds": thresholds,
        "all_passed": failures_total == 0,
    }
    print()
    print(
        "summary: "
        f"{summary['passed_count']}/{summary['timestamp_count']} passed; "
        f"worst dHash={summary['worst_dhash_hamming']}, "
        f"tileMAE={format_float(summary['worst_max_tile_mae'], '.3f')}, "
        f"MAE={format_float(summary['worst_global_mae'], '.3f')}, "
        f"PSNR={format_float(summary['worst_psnr_db'], '.2f')}, "
        f"centroid={format_float(summary['worst_centroid_drift'], '.4f')}"
    )

    # Build the 5-timestamp compare strip if requested.
    strip_path = None
    strip_error = None
    if args.strip_out:
        tiles = {}
        missing_strip = []
        for timestamp in strip_timestamps:
            key = timestamp_key(timestamp)
            # Locate the result for this timestamp (or compute directly).
            match = None
            for result in results:
                if timestamp_key(result["timestamp"]) == key and "metrics" in result:
                    match = result
                    break
            if match is None:
                missing_strip.append(key)
                continue
            frame_index = match["frame_index"]
            frame_source_text = match.get("frame_source")
            frame_source_path = (
                Path(frame_source_text) if frame_source_text else None
            )
            if frame_source_path is not None and frame_source_path.is_file():
                rastr_image = load_image_file(frame_source_path)
            elif rastr_clip is not None:
                clip_width, clip_height = rastr_clip_info[0], rastr_clip_info[1]
                rastr_image = extract_clip_frame_by_index(
                    ffmpeg, rastr_clip, frame_index, clip_width, clip_height
                )
            else:
                missing_strip.append(key)
                continue
            rastr_tile = resize_image(rastr_image, compare_w, compare_h)
            ref_tile = resized_reference_for(timestamp)
            tiles[timestamp] = (rastr_tile, ref_tile)
        if missing_strip:
            strip_error = (
                "missing frames for strip timestamps: " + ", ".join(missing_strip)
            )
            print(f"error: {strip_error}", file=sys.stderr)
            failures_total += 1
        else:
            strip_path = str(Path(args.strip_out))
            build_strip(
                tiles,
                strip_timestamps,
                compare_w,
                compare_h,
                Path(args.strip_out),
            )
            print(f"wrote strip: {strip_path}")

    payload = {
        "schema_version": 1,
        "reference": {
            "path": str(reference_path),
            "width": ref_width,
            "height": ref_height,
            "fps": ref_fps_rat,
        },
        "compare": {
            "width": compare_w,
            "height": compare_h,
            "luma_threshold": luma_threshold,
        },
        "thresholds": thresholds,
        "timestamps": results,
        "summary": summary,
        "strip": {
            "path": strip_path,
            "timestamps": strip_timestamps if args.strip_out else [],
            "error": strip_error,
        },
        "passed": failures_total == 0,
    }

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        print(f"wrote json: {json_path}")

    if args.update_manifest:
        updated = dict(manifest)
        updated.setdefault("schema_version", 1)
        updated.setdefault("expected", {})
        expected_section = updated["expected"]
        ref_hashes = expected_section.setdefault("reference_frame_sha256", {})
        metric_values = expected_section.setdefault("metrics", {})
        for result in results:
            if "error" in result:
                continue
            key = timestamp_key(result["timestamp"])
            ref_hashes[key] = result["reference_frame_sha256"]
            metric_values[key] = {
                "dhash_hamming": result["metrics"]["dhash_hamming"],
                "max_tile_mae": result["metrics"]["max_tile_mae"],
                "global_mae": result["metrics"]["global_mae"],
                "psnr_db": result["metrics"]["psnr_db"],
                "centroid_drift": result["metrics"]["centroid_drift"],
            }
        # Fill placeholders for timestamps not present in this run.
        for timestamp in manifest.get("timestamps_seconds") or []:
            key = timestamp_key(timestamp)
            ref_hashes.setdefault(key, None)
            metric_values.setdefault(key, None)
        updated["expected"] = expected_section
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(updated, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        print(f"updated manifest: {manifest_path}")

    return 0 if failures_total == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministic parity harness comparing rastr rendered frames "
            "against Keyflow reference MP4 frames."
        )
    )
    parser.add_argument(
        "--frames-dir",
        help="directory containing rendered frames named frame_XXXXXX.png/.ppm",
    )
    parser.add_argument(
        "--reference",
        help="reference Keyflow MP4 path (defaults to manifest reference.path)",
    )
    parser.add_argument(
        "--rastr-clip",
        help="optional rastr-rendered clip; frames are extracted by frame index",
    )
    parser.add_argument(
        "--timestamps",
        nargs="+",
        help="comma- or space-separated timestamps in seconds",
    )
    parser.add_argument(
        "--strip-timestamps",
        nargs="+",
        help="timestamps for the top/bottom compare strip",
    )
    parser.add_argument(
        "--strip-out",
        help="output path for the 5-column top rastr / bottom Keyflow strip",
    )
    parser.add_argument("--json-out", help="output path for the JSON report")
    parser.add_argument(
        "--manifest",
        help="path to the parity manifest JSON (default tests/golden/kf_parity_manifest.json)",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="write measured metrics and reference frame hashes into the manifest",
    )
    parser.add_argument(
        "--index-mode",
        choices=["reference_fps", "source_fps", "ordinal"],
        help="how timestamps map to rendered frame indices",
    )
    parser.add_argument(
        "--render-fps",
        type=float,
        help="frame rate used to map timestamps to frame indices (default 24.0)",
    )
    parser.add_argument(
        "--start-seconds",
        type=float,
        help="clip start time in seconds subtracted before computing frame index",
    )
    parser.add_argument(
        "--frame-indices",
        help="comma-separated explicit frame indices aligned with --timestamps",
    )
    parser.add_argument(
        "--compare-size",
        type=int,
        help="square comparison size in pixels (default 256)",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.frames_dir and not args.rastr_clip:
        parser.error("one of --frames-dir or --rastr-clip is required")
    try:
        return run(args)
    except Exception as error:  # Explicit top-level error reporting.
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
