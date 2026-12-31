#!/usr/bin/env python3
"""Deterministic frame-by-frame parity audit between a rendered MP4 and a
reference Keyflow MP4.

Usage:
    python3 tools/frame_by_frame_audit.py OUR.mp4 REF.mp4 [--out DIR]
        [--start-sec S] [--end-sec E] [--save-frames]

Outputs:
  - frame_audit.json: per-frame MAE / PSNR / our_mean / ref_mean /
    max_tile_mae (4x4 grid) / dhash_dist plus summary statistics.
  - per-second summary table on stdout.
  - worst_frames.jpg: top-16 worst frames, side-by-side (our | reference).

Decoding goes through ffmpeg rawvideo in exact frame order. The reference is
resampled to the rendered frame's dimensions. No randomness is used anywhere;
outputs are byte-stable for identical inputs.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
except ImportError as error:  # pragma: no cover
    raise SystemExit(
        "frame_by_frame_audit.py requires numpy and Pillow: %s" % error
    )


def ffprobe_stream(path: Path):
    if shutil.which("ffprobe") is None:
        raise SystemExit("ffprobe not found on PATH")
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit("ffprobe failed for %s: %s" % (path, result.stderr))
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise SystemExit("no video stream found in %s" % path)
    stream = streams[0]
    rate = Fraction(stream["r_frame_rate"])
    nb_frames = stream.get("nb_frames")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": rate,
        "nb_frames": int(nb_frames) if nb_frames and str(nb_frames).isdigit() else None,
    }


def frame_count(path: Path) -> int:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "default=nw=1:nk=1",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit("ffprobe frame count failed for %s: %s" % (path, result.stderr))
    return int(result.stdout.strip())


def decode_frames(path: Path, width: int, height: int, start: int, end: int):
    """Yields RGB uint8 HxWx3 frames with indices in [start, end]."""
    filters = []
    if start > 0 or end is not None:
        filters.append("select='between(n,%d,%d)'" % (start, end))
    if filters:
        filters.append("scale=%d:%d:flags=bicubic" % (width, height))
        vf = ",".join(filters)
        vf_args = ["-vf", vf]
    else:
        vf_args = []
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        *vf_args,
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    frame_bytes = width * height * 3
    try:
        while True:
            chunk = process.stdout.read(frame_bytes)
            if not chunk:
                break
            if len(chunk) != frame_bytes:
                raise SystemExit(
                    "short frame read from %s: got %d of %d bytes"
                    % (path, len(chunk), frame_bytes)
                )
            yield np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3))
        stderr = process.stderr.read().decode("utf-8", "replace")
        code = process.wait()
        if code != 0:
            raise SystemExit("ffmpeg failed for %s: %s" % (path, stderr))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def luma_grid(image: np.ndarray) -> np.ndarray:
    return (
        0.2126 * image[:, :, 0].astype(np.float64)
        + 0.7152 * image[:, :, 1].astype(np.float64)
        + 0.0722 * image[:, :, 2].astype(np.float64)
    )


def sample_bilinear(grid: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    height, width = grid.shape
    x = np.clip(xs, 0.0, width - 1.0)
    y = np.clip(ys, 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    tx = x - x0
    ty = y - y0
    p00 = grid[y0, x0]
    p10 = grid[y0, x1]
    p01 = grid[y1, x0]
    p11 = grid[y1, x1]
    top = p00 * (1.0 - tx) + p10 * tx
    bottom = p01 * (1.0 - tx) + p11 * tx
    return top * (1.0 - ty) + bottom * ty


def dhash64(image: np.ndarray) -> int:
    grid = luma_grid(image)
    height, width = grid.shape
    xs = (np.arange(9) + 0.5) * width / 9.0 - 0.5
    ys = (np.arange(8) + 0.5) * height / 8.0 - 0.5
    gx, gy = np.meshgrid(xs, ys)
    samples = sample_bilinear(grid, gx, gy)
    bits = (samples[:, :-1] > samples[:, 1:]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def frame_metrics(our: np.ndarray, ref: np.ndarray, our_hash: int, ref_hash: int):
    diff = our.astype(np.float32) - ref.astype(np.float32)
    abs_diff = np.abs(diff)
    mae = float(abs_diff.mean(dtype=np.float64))
    mse = float(np.square(diff).mean(dtype=np.float64))
    if mse <= 0.0:
        psnr = None
    else:
        psnr = 10.0 * math.log10((255.0 * 255.0) / mse)
    height, width = our.shape[:2]
    tile_h = max(1, height // 4)
    tile_w = max(1, width // 4)
    tile_maes = []
    for ty in range(4):
        for tx in range(4):
            y0 = ty * tile_h
            y1 = height if ty == 3 else (ty + 1) * tile_h
            x0 = tx * tile_w
            x1 = width if tx == 3 else (tx + 1) * tile_w
            tile_maes.append(float(abs_diff[y0:y1, x0:x1].mean(dtype=np.float64)))
    return {
        "mae": round(mae, 6),
        "psnr": None if psnr is None else round(psnr, 6),
        "our_mean": round(float(our.mean(dtype=np.float64)), 6),
        "ref_mean": round(float(ref.mean(dtype=np.float64)), 6),
        "max_tile_mae": round(max(tile_maes), 6),
        "dhash_dist": bin(our_hash ^ ref_hash).count("1"),
    }


def make_contact_sheet(entries, our_path: Path, ref_path: Path, width: int, height: int, out_path: Path):
    if not entries:
        return
    tile = 240
    label_h = 18
    columns = 2  # two frame-pairs per row, each pair is our | ref
    rows = math.ceil(len(entries) / columns)
    sheet = Image.new(
        "RGB", (columns * 2 * tile, rows * (tile + label_h)), (16, 16, 16)
    )
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    # Decode only the worst frames through ffmpeg frame selection.
    for slot, entry in enumerate(entries):
        index = entry["frame"]
        pair = []
        for path in (our_path, ref_path):
            frames = decode_frames(path, width, height, index, index)
            pair.append(next(frames))
        row = slot // columns
        col = slot % columns
        x_base = col * 2 * tile
        y_base = row * (tile + label_h)
        for offset, image in enumerate(pair):
            resized = Image.fromarray(image).resize((tile, tile), Image.BILINEAR)
            sheet.paste(resized, (x_base + offset * tile, y_base + label_h))
        label = "f=%d t=%.2fs mae=%.1f our=%.0f ref=%.0f" % (
            index,
            entry["time_sec"],
            entry["metrics"]["mae"],
            entry["metrics"]["our_mean"],
            entry["metrics"]["ref_mean"],
        )
        draw.text((x_base + 3, y_base + 3), label, fill=(240, 240, 240), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("our_video", help="rendered rastr MP4")
    parser.add_argument("reference_video", help="reference Keyflow MP4")
    parser.add_argument(
        "--out",
        default=None,
        help="output directory (default: <our video dir>/audit)",
    )
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float, default=None)
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="save each audited frame pair as PNG under <out>/frames",
    )
    parser.add_argument("--no-sheet", action="store_true")
    args = parser.parse_args()

    our_path = Path(args.our_video)
    ref_path = Path(args.reference_video)
    for path in (our_path, ref_path):
        if not path.is_file():
            raise SystemExit("input video missing: %s" % path)
    our_stream = ffprobe_stream(our_path)
    width, height = our_stream["width"], our_stream["height"]
    fps = our_stream["fps"]
    total_frames = frame_count(our_path)
    ref_total = frame_count(ref_path)
    start_frame = max(0, int(round(args.start_sec * float(fps))))
    if args.end_sec is None:
        end_frame = total_frames - 1
    else:
        end_frame = min(total_frames - 1, int(round(args.end_sec * float(fps))))
    if end_frame < start_frame:
        raise SystemExit("empty frame range %d..%d" % (start_frame, end_frame))
    out_dir = (
        Path(args.out) if args.out is not None else our_path.parent / "audit"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames" if args.save_frames else None
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    our_iter = decode_frames(our_path, width, height, start_frame, end_frame)
    ref_iter = decode_frames(ref_path, width, height, start_frame, end_frame)
    entries = []
    saved_count = 0
    for index in range(start_frame, end_frame + 1):
        try:
            our_frame = next(our_iter)
            ref_frame = next(ref_iter)
        except StopIteration:
            raise SystemExit(
                "decoded frame stream ended early at frame %d (expected through %d)"
                % (index, end_frame)
            )
        metrics = frame_metrics(
            our_frame, ref_frame, dhash64(our_frame), dhash64(ref_frame)
        )
        entry = {
            "frame": index,
            "time_sec": round(index / float(fps), 6),
            "metrics": metrics,
        }
        entries.append(entry)
        if frames_dir is not None:
            Image.fromarray(our_frame).save(frames_dir / ("our_%06d.png" % index))
            Image.fromarray(ref_frame).save(frames_dir / ("ref_%06d.png" % index))
            saved_count += 1
    # Detect trailing decoded frames outside the requested range.
    try:
        next(our_iter)
        raise SystemExit("our video produced more frames than reported (%d)" % total_frames)
    except StopIteration:
        pass
    try:
        next(ref_iter)
        raise SystemExit(
            "reference video produced more frames than expected in range %d..%d"
            % (start_frame, end_frame)
        )
    except StopIteration:
        pass

    maes = [entry["metrics"]["mae"] for entry in entries]
    psnrs = [
        entry["metrics"]["psnr"]
        for entry in entries
        if entry["metrics"]["psnr"] is not None
    ]
    summary = {
        "our_video": str(our_path),
        "reference_video": str(ref_path),
        "width": width,
        "height": height,
        "fps": "%d/%d" % (fps.numerator, fps.denominator),
        "our_total_frames": total_frames,
        "reference_total_frames": ref_total,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "audited_frames": len(entries),
        "mae_mean": round(sum(maes) / len(maes), 6),
        "mae_p50": percentile(maes, 0.5),
        "mae_p90": percentile(maes, 0.9),
        "mae_max": max(maes),
        "psnr_mean": round(sum(psnrs) / len(psnrs), 6) if psnrs else None,
        "psnr_min": min(psnrs) if psnrs else None,
        "worst_frame": max(entries, key=lambda e: e["metrics"]["mae"])["frame"],
    }
    report = {"summary": summary, "frames": entries}
    report_path = out_dir / "frame_audit.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Per-second summary table (second index based on absolute frame / fps).
    print(
        "audited %d frames %d..%d (%dx%d %s fps)"
        % (len(entries), start_frame, end_frame, width, height, summary["fps"])
    )
    print(
        "MAE mean=%.3f p50=%.3f p90=%.3f max=%.3f | PSNR min=%s | worst frame=%d"
        % (
            summary["mae_mean"],
            summary["mae_p50"],
            summary["mae_p90"],
            summary["mae_max"],
            "n/a" if summary["psnr_min"] is None else "%.2f" % summary["psnr_min"],
            summary["worst_frame"],
        )
    )
    print()
    print(
        "%-6s %-8s %8s %8s %8s %8s %8s"
        % ("sec", "frames", "mae_mean", "mae_max", "tile_max", "our_mean", "ref_mean")
    )
    by_second = {}
    fps_value = float(fps)
    for entry in entries:
        second = int(math.floor(entry["frame"] / fps_value))
        by_second.setdefault(second, []).append(entry)
    for second in sorted(by_second):
        group = by_second[second]
        print(
            "%-6d %-8s %8.2f %8.2f %8.2f %8.2f %8.2f"
            % (
                second,
                "%d-%d" % (group[0]["frame"], group[-1]["frame"]),
                sum(e["metrics"]["mae"] for e in group) / len(group),
                max(e["metrics"]["mae"] for e in group),
                max(e["metrics"]["max_tile_mae"] for e in group),
                sum(e["metrics"]["our_mean"] for e in group) / len(group),
                sum(e["metrics"]["ref_mean"] for e in group) / len(group),
            )
        )
    print()
    print("wrote %s" % report_path)
    worst = sorted(entries, key=lambda e: e["metrics"]["mae"], reverse=True)[:16]
    if not args.no_sheet:
        sheet_path = out_dir / "worst_frames.jpg"
        make_contact_sheet(worst, our_path, ref_path, width, height, sheet_path)
        print("wrote %s" % sheet_path)
        print("top worst:")
        for entry in worst:
            print(
                "  f=%4d t=%7.3fs mae=%7.2f psnr=%s our=%6.1f ref=%6.1f tile=%7.2f dhash=%d"
                % (
                    entry["frame"],
                    entry["time_sec"],
                    entry["metrics"]["mae"],
                    "inf"
                    if entry["metrics"]["psnr"] is None
                    else "%.2f" % entry["metrics"]["psnr"],
                    entry["metrics"]["our_mean"],
                    entry["metrics"]["ref_mean"],
                    entry["metrics"]["max_tile_mae"],
                    entry["metrics"]["dhash_dist"],
                )
            )
    if saved_count:
        print("saved %d frame pairs under %s" % (saved_count, frames_dir))


if __name__ == "__main__":
    main()
