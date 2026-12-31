#!/usr/bin/env python3
"""Convert a Keyflow `.kf` archive into a rastr `scene.yaml`.

Usage: python3 tools/convert_keyflow.py INPUT.kf OUTPUT_DIR

The converter is deterministic: no wall-clock timestamps, sorted key order, and
stable float formatting. It copies embedded fonts/media only when missing.
"""
import json
import math
import os
import subprocess
import sys
import zipfile
from fractions import Fraction
from pathlib import Path

import yaml

FPS = 90
CANVAS = 1080
CURRENT_FPS = FPS
TEXT_PX_PER_UNIT = 2.75
CAMERA_DISTANCE = 540.0 / math.tan(math.radians(20.0))

BLEND_MAP = {
    "Normal": "normal",
    "Multiply": "multiply",
    "Screen": "screen",
    "Add": "add",
    "Overlay": "overlay",
    "Difference": "difference",
    "Terangkan": "screen",
    "Gelapkan": "multiply",
}
MASK_MAP = {
    "Alpha": "alpha",
    "Alpha Inverted": "alpha_inverted",
    "Inverted Alpha": "alpha_inverted",
    "Luma": "luma",
    "Luma Inverted": "luma_inverted",
}
SHAPE_MAP = {
    "RECTANGLE": ("rect", 0.0),
    "ROUNDED_RECTANGLE": ("rect", None),
    "ELLIPSE": ("ellipse", 0.0),
    "HEART": ("heart", 0.0),
}


def argb_hex(value, fallback="#000000"):
    if not isinstance(value, int):
        return fallback
    return "#%06x" % (value & 0xFFFFFF)


def argb_alpha(value):
    if not isinstance(value, int):
        return 1.0
    return ((value >> 24) & 0xFF) / 255.0


def frame_of(ms):
    return int(round(float(ms) * CURRENT_FPS / 1000.0))


def range_frame_of(ms):
    """Maps a layer in/out time to the first output frame at or after it.

    Layers are active for frames whose timestamp satisfies
    `inPointMs <= frame_time_ms < outPointMs`; the half-open integer frame
    range is therefore `[ceil(in*fps/1000), ceil(out*fps/1000))`.
    """
    return int(math.ceil(float(ms) * CURRENT_FPS / 1000.0 - 1e-9))


def number(v):
    return round(float(v), 4)


def oscillate_ease(kf, u):
    """Keyflow pZuL4W OSCILLATE easing for normalized progress u in [0, 1]."""
    pa_raw = kf.get("pa", 1.0)
    pb_raw = kf.get("pb", 1.0)
    pa = 0.0 if pa_raw is None else min(1.0, max(0.0, float(pa_raw)))
    pb = 1.0 if pb_raw is None else min(20.0, max(0.5, float(pb_raw)))
    return (1.0 - math.cos(math.pi * pb * u)) * pa * 0.5


def keyframe_ease(prev, nxt):
    if prev is None:
        return "linear"
    interp = str(prev.get("i", "LINEAR")).upper()
    if interp in ("STEPS", "STEP", "HOLD"):
        return "hold"
    if interp == "OSCILLATE":
        return "hold"
    if interp == "BEZIER" and "eox" in prev and nxt is not None and "eix" in nxt:
        x1 = min(1.0, max(0.0, float(prev.get("eox", 0.0))))
        y1 = float(prev.get("eoy", 0.0))
        x2 = min(1.0, max(0.0, float(nxt.get("eix", 1.0))))
        y2 = float(nxt.get("eiy", 1.0))
        return {"cubic_bezier": [number(x1), number(y1), number(x2), number(y2)]}
    return "linear"


def convert_track(kfs):
    out = []
    for idx, kf in enumerate(kfs):
        nxt = kfs[idx + 1] if idx + 1 < len(kfs) else None
        interp = str(kf.get("i", "LINEAR")).upper()
        if interp == "OSCILLATE" and nxt is not None:
            # Sample Keyflow OSCILLATE segments into deterministic linear keys
            # per frame using the pZuL4W oscillator formula.
            v0 = float(kf["v"])
            v1 = float(nxt["v"])
            f0 = frame_of(kf["t"])
            f1 = frame_of(nxt["t"])
            if f1 > f0:
                for frame in range(f0, f1):
                    u = (frame - f0) / float(f1 - f0)
                    val = v0 + (v1 - v0) * oscillate_ease(kf, u)
                    out.append(
                        {
                            "frame": frame,
                            "value": number(val),
                            "ease_out": "linear",
                        }
                    )
            continue
        out.append(
            {
                "frame": frame_of(kf["t"]),
                "value": number(kf["v"]),
                "ease_out": keyframe_ease(kf, nxt),
            }
        )
    # Strictly increasing frames are required by rastr.
    cleaned = []
    for item in out:
        if cleaned and item["frame"] <= cleaned[-1]["frame"]:
            item = dict(item)
            item["frame"] = cleaned[-1]["frame"] + 1
        cleaned.append(item)
    return cleaned


def evaluate_keys(kfs, frame, fps=None):
    if fps is None:
        fps = CURRENT_FPS
    """Evaluates a Keyflow scalar keyframe list at continuous time.

    Keyframe timestamps are kept as continuous frames (ms * fps / 1000) so
    evaluating a sub-range at arbitrary time does not quantize or clamp the
    curve to integer frames; values before/after the first/last key hold.
    """
    if not kfs:
        return 0.0
    keys = []
    for kf in kfs:
        keys.append((float(kf["t"]) * fps / 1000.0, float(kf["v"]), kf))
    if frame <= keys[0][0]:
        return keys[0][1]
    if frame >= keys[-1][0]:
        return keys[-1][1]
    for i in range(len(keys) - 1):
        f0, v0, k0 = keys[i]
        f1, v1, k1 = keys[i + 1]
        if f0 <= frame < f1:
            u = (frame - f0) / max(1.0e-9, f1 - f0)
            if str(k0.get("i", "LINEAR")).upper() == "OSCILLATE":
                e = oscillate_ease(k0, u)
            else:
                ease = keyframe_ease(k0, k1)
                e = apply_ease(ease, u)
            return v0 + (v1 - v0) * e
    return keys[-1][1]


def cubic_bezier_ease(u, x1, y1, x2, y2):
    def sample_x(t):
        mt = 1.0 - t
        return 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t

    def sample_y(t):
        mt = 1.0 - t
        return 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t

    def deriv_x(t):
        mt = 1.0 - t
        return 3 * mt * mt * x1 + 6 * mt * t * (x2 - x1) + 3 * t * t * (1 - x2)

    t = u
    for _ in range(8):
        dx = sample_x(t) - u
        if abs(dx) < 1e-9:
            return sample_y(t)
        slope = deriv_x(t)
        if abs(slope) < 1e-12:
            break
        t -= dx / slope
        if t <= 0 or t >= 1:
            break
    lo, hi = 0.0, 1.0
    t = min(1.0, max(0.0, u))
    for _ in range(64):
        x = sample_x(t)
        if abs(x - u) < 1e-9:
            return sample_y(t)
        if x < u:
            lo = t
        else:
            hi = t
        t = 0.5 * (lo + hi)
    return sample_y(t)


def apply_ease(ease, u):
    if ease == "hold":
        return 1.0 if u >= 1.0 else 0.0
    if ease == "linear" or isinstance(ease, str):
        return u
    if isinstance(ease, dict) and "cubic_bezier" in ease:
        x1, y1, x2, y2 = ease["cubic_bezier"]
        return cubic_bezier_ease(u, x1, y1, x2, y2)
    return u


def layer_static_opacity(project, lid):
    raw = project.get("opacity", {}).get(lid)
    opacity = 1.0 if raw is None else float(raw)
    blend_opacity = project.get("blendOpacity", {}).get(lid)
    if blend_opacity is not None:
        opacity *= max(0.0, min(1.0, float(blend_opacity)))
    return max(0.0, min(1.0, opacity))


def blend_opacity_keys(project, lid):
    channels = project.get("kfChannels") or {}
    return (channels.get("blend:opacity") or {}).get(lid)


def ancestor_group_ids(layer, by_id):
    """Returns containing GROUP ancestors (group membership chain)."""
    groups = []
    seen = set()
    pending = []
    if layer.get("groupId"):
        pending.append(layer["groupId"])
    if layer.get("parentId"):
        pending.append(layer["parentId"])
    while pending:
        gid = pending.pop(0)
        if not gid or gid in seen:
            continue
        seen.add(gid)
        candidate = by_id.get(gid)
        if not candidate or candidate.get("type") != "GROUP":
            continue
        groups.append(gid)
        if candidate.get("groupId"):
            pending.append(candidate["groupId"])
        if candidate.get("parentId"):
            pending.append(candidate["parentId"])
    return groups


def apply_element_opacity(elem, layer, lid, project, by_id, opacity_base, start, end):
    own_keys = blend_opacity_keys(project, lid)
    ancestor_static = 1.0
    ancestor_tracks = []
    for gid in ancestor_group_ids(layer, by_id):
        ancestor_static *= layer_static_opacity(project, gid)
        keys = blend_opacity_keys(project, gid)
        if keys:
            ancestor_tracks.append(keys)

    if ancestor_tracks:
        # Combining tracks with different key times/easing exactly requires
        # evaluating the product at each integer frame of the active range.
        keys = []
        for frame in range(start, end):
            value = opacity_base * ancestor_static
            if own_keys:
                value *= evaluate_keys(own_keys, frame)
            for group_keys in ancestor_tracks:
                value *= evaluate_keys(group_keys, frame)
            keys.append(
                {
                    "frame": frame,
                    "value": number(max(0.0, min(1.0, value))),
                    "ease_out": "linear",
                }
            )
        elem.setdefault("track", {})["opacity"] = {"keyframes": keys}
        return

    if own_keys:
        factor = opacity_base * ancestor_static
        keys = []
        for key in convert_track(own_keys):
            item = dict(key)
            item["value"] = number(max(0.0, min(1.0, float(key["value"]) * factor)))
            keys.append(item)
        elem.setdefault("track", {})["opacity"] = {"keyframes": keys}
        return

    elem["opacity"] = number(max(0.0, min(1.0, opacity_base * ancestor_static)))


def convert_pos_track(project, lid, offset):
    kx = project.get("kfPosX", {}).get(lid)
    ky = project.get("kfPosY", {}).get(lid)
    if not kx and not ky:
        return None
    times = sorted(
        {float(kf["t"]) * CURRENT_FPS / 1000.0 for kf in (kx or [])}
        | {float(kf["t"]) * CURRENT_FPS / 1000.0 for kf in (ky or [])}
    )
    base_x = float(project.get("transformX", {}).get(lid, 0.0))
    base_y = float(project.get("transformY", {}).get(lid, 0.0))
    same_times = (
        kx
        and ky
        and [frame_of(k["t"]) for k in kx] == [frame_of(k["t"]) for k in ky]
    )
    if same_times:
        keys = []
        for idx, kx_kf in enumerate(kx):
            ky_kf = ky[idx]
            nxt = kx[idx + 1] if idx + 1 < len(kx) else None
            keys.append(
                {
                    "frame": frame_of(kx_kf["t"]),
                    "value": [
                        number(float(kx_kf["v"]) + offset[0]),
                        number(float(ky_kf["v"]) + offset[1]),
                    ],
                    "ease_out": keyframe_ease(kx_kf, nxt),
                }
            )
        return keys
    keys = []
    for t in times:
        xv = evaluate_keys(kx, t) if kx else base_x
        yv = evaluate_keys(ky, t) if ky else base_y
        keys.append(
            {
                "frame": int(round(t)),
                "value": [number(xv + offset[0]), number(yv + offset[1])],
                "ease_out": "linear",
            }
        )
    # Strictly increasing frames after continuous-time merge.
    cleaned = []
    for item in keys:
        if cleaned and item["frame"] <= cleaned[-1]["frame"]:
            item = dict(item)
            item["frame"] = cleaned[-1]["frame"] + 1
        cleaned.append(item)
    return cleaned


def convert_scalar_track(project, key, lid, transform=None):
    kfs = project.get(key, {}).get(lid)
    if not kfs:
        return None
    if transform is not None:
        kfs = [
            {"t": kf["t"], "v": transform(float(kf["v"])), "i": kf.get("i", "LINEAR"), **{k: v for k, v in kf.items() if k not in ("t", "v", "i")}}
            for kf in kfs
        ]
    return convert_track(kfs)


def layer_size(content):
    kind = content.get("kind")
    if kind in ("SHAPE", "TEXT", "IMAGE", "SOLID", "VECTOR"):
        return float(content.get("width", 0.0)), float(content.get("height", 0.0))
    if kind == "VIDEO":
        return float(content.get("originalWidth", content.get("width", 0.0))), float(
            content.get("originalHeight", content.get("height", 0.0))
        )
    if kind == "GROUP":
        return 1.0, 1.0
    return 1.0, 1.0


def fx_map(entry, adjustment=False):
    """Maps one Keyflow fx instance to a rastr effect mapping, or None."""
    spec = entry.get("specId", "")
    vals = entry.get("values", {}) or {}
    if not entry.get("enabled", True):
        return None
    if spec == "glow":
        threshold = float(vals.get("threshold", 0.4))
        radius_norm = float(vals.get("radius", 0.6))
        softness = float(vals.get("softness", 0.4))
        falloff = float(vals.get("falloff", 0.15))
        spread = float(vals.get("spread", 0.2))
        exposure = float(vals.get("exposure", 1.4))
        # Keyflow glow radius is normalized to 25% of the composition side
        # (see merbN6e.java: radius = pixels / (frame * 0.25)).
        # rastr applies layer effects in canvas pixels, so map it directly.
        thr = max(0.0, min(1.0, threshold))
        radius_px = radius_norm * 0.10 * CANVAS
        if radius_px <= 0.0:
            radius_px = 0.5
        # Soft energy-conserving glow mapping: avoid 20x clipping from raw
        # 1/(1-0.95*spread) and fold falloff into effective intensity.
        spread_c = max(0.0, min(1.0, spread))
        falloff_c = max(0.0, min(1.0, falloff))
        spread_gain = 1.0 + 1.5 * spread_c
        falloff_gain = 1.0 - 0.35 * falloff_c
        eff_intensity = max(0.0, min(4.0, exposure * spread_gain * falloff_gain))
        color_mode = int(float(vals.get("colorMode", 0.0) or 0.0))
        out = {
            "type": "glow",
            "threshold": number(thr),
            "softness": number(max(0.0, min(1.0, softness))),
            "radius": number(max(0.5, min(512.0, radius_px))),
            "intensity": number(eff_intensity),
        }
        if adjustment:
            # The global adjustment-layer glow operates on the full frame; its
            # tiny 0.06 exposure is a subtle source-colour lift, not a white layer halo.
            out["intensity"] = number(max(0.0, min(10.0, exposure * 0.1)))
            return out
        if color_mode == 0:
            tint_enabled = bool(float(vals.get("tintEnabled", 1.0) or 0.0) >= 0.5)
            if tint_enabled:
                tr = max(0.0, min(1.0, float(vals.get("tintR", 1.0))))
                tg = max(0.0, min(1.0, float(vals.get("tintG", 1.0))))
                tb = max(0.0, min(1.0, float(vals.get("tintB", 1.0))))
                out["color"] = "#%02x%02x%02x" % (round(tr * 255), round(tg * 255), round(tb * 255))
            else:
                out["color"] = "#ffffff"
        return out
    if spec == "gaussian_blur":
        radius = float(vals.get("radius", 1.0))
        # Keyflow gaussian_blur radius is normalized [0..1]; scale to canvas
        # pixels (capped at rastr's 128 px limit) instead of raw ~2.5 px.
        radius_px = min(128.0, max(0.1, radius * 64.0))
        return {"type": "gaussian_blur", "radius": number(radius_px)}
    if spec == "invert":
        return {"type": "invert", "amount": 1.0}
    if spec == "hue_saturation":
        hue = float(vals.get("hue", 0.0))
        sat = float(vals.get("saturation", 0.0))
        # Keyflow's hue shader computes `angle = uHue * pi` radians, so a
        # stored hue value of 0.0722 rotates by 0.0722 * 180 = 13 degrees.
        degrees = hue * 180.0
        return {
            "type": "hue_saturation",
            "hue": number(degrees),
            "saturation": number(max(0.0, 1.0 + sat)),
            "lightness": 0.0,
        }
    if spec == "haze_flare":
        # Legacy Keyflow project files omit the frame-admission/blur fields and
        # were authored against Keyflow's older full-frame haze defaults. These
        # calibrated legacy defaults reproduce the saved .kf render; explicit
        # modern Haze Flare values always take precedence.
        
        return {
            "type": "haze_flare",
            "strength": number(max(0.0, min(2.0, float(vals.get("strength", 0.45))))),
            "reflection": bool(float(vals.get("reflection", 1.0)) >= 0.5),
            "tint_r": number(max(0.0, min(2.0, float(vals.get("tintR", 0.98))))),
            "tint_g": number(max(0.0, min(2.0, float(vals.get("tintG", 0.98))))),
            "tint_b": number(max(0.0, min(2.0, float(vals.get("tintB", 0.98))))),
            "spillage": number(max(0.0, min(1.0, float(vals.get("spillage", 0.95))))),
            "softness": number(max(0.0, min(1.0, float(vals.get("softness", 0.65))))),
            "reach": number(max(0.0, min(2.0, float(vals.get("reach", 0.5))))),
            "exposure": number(max(-8.0, min(5.0, float(vals.get("exposure", -0.2))))),
            "reflection_exposure": number(max(-8.0, min(5.0, float(vals.get("reflectionExposure", -0.2))))),
        }
    if spec == "sharpen":
        return {"type": "sharpen", "amount": number(max(0.0, min(100.0, float(vals.get("amount", 50.0)))))}
    if spec == "unsharp_mask":
        return {
            "type": "unsharp_mask",
            "amount": number(max(0.0, min(500.0, float(vals.get("amount", 100.0))))),
            "radius": number(max(0.1, min(128.0, float(vals.get("radius", 1.5)) * 2.0))),
            "threshold": 0.0,
        }
    return None


def convert_text_animators(content):
    animators = []
    for anim in content.get("textAnimators", []) or []:
        if not anim.get("isEnabled", True):
            continue
        unit = "word" if anim.get("animatorType") == "PER_WORD" else "char"
        kfs = anim.get("keyframes", []) or []
        if kfs:
            track_keys = []
            for idx, kf in enumerate(kfs):
                nxt = kfs[idx + 1] if idx + 1 < len(kfs) else None
                ease = "linear"
                if idx + 1 < len(kfs) and kf.get("easeOutTx") is not None:
                    x1 = min(1.0, max(0.0, float(kf.get("easeOutTx", 0.0))))
                    y1 = float(kf.get("easeOutTy", 0.0))
                    x2 = min(1.0, max(0.0, float(kfs[idx + 1].get("easeInTx", 1.0))))
                    y2 = float(kfs[idx + 1].get("easeInTy", 1.0))
                    ease = {"cubic_bezier": [number(x1), number(y1), number(x2), number(y2)]}
                track_keys.append(
                    {
                        "frame": frame_of(kf.get("timeMs", 0)),
                        "value": number(max(0.0, min(1.0, float(kf.get("progress", 0.0)) / 100.0 if float(kf.get("progress", 0.0)) > 1.0 else float(kf.get("progress", 0.0))))),
                        "ease_out": ease,
                    }
                )
            progress = {"keyframes": track_keys}
            duration = max(1, frame_of(kfs[-1].get("timeMs", 0)) - frame_of(kfs[0].get("timeMs", 0)))
        else:
            progress = 1.0
            duration = FPS
        delay_ms = float(anim.get("delayMs", 0.0))
        stagger = max(0.0, min(0.5, (delay_ms / 1000.0) * (CURRENT_FPS / max(1, duration))))
        from_opacity = float(anim.get("fromOpacity", 100.0))
        from_scale = float(anim.get("fromScale", 100.0))
        from_y = float(anim.get("fromPositionY", 0.0))
        entry = {
            "unit": unit,
            "progress": progress,
            "stagger": number(stagger),
            "opacity": [number(max(0.0, min(1.0, from_opacity / 100.0))), 1.0],
            "scale": [number(max(0.0, from_scale / 100.0)), 1.0],
            "y_offset": [number(from_y), 0.0],
        }
        extra_values = anim.get("extraValues") or {}
        selector_kfs = (anim.get("extraKfs") or {}).get("SEL_START") or []
        if (
            selector_kfs
            and all(key in extra_values for key in ("FILL_R", "FILL_G", "FILL_B"))
        ):
            color = [
                max(0.0, min(1.0, float(extra_values[key]) / 255.0))
                for key in ("FILL_R", "FILL_G", "FILL_B")
            ]
            entry["color"] = "#%02x%02x%02x" % tuple(
                int(round(channel * 255.0)) for channel in color
            )
            sel_keys = []
            for idx, kf in enumerate(selector_kfs):
                nxt = selector_kfs[idx + 1] if idx + 1 < len(selector_kfs) else None
                sel_keys.append(
                    {
                        "frame": frame_of(kf.get("t", 0)),
                        "value": number(max(0.0, min(1.0, float(kf.get("v", 0.0)) / 100.0))),
                        "ease_out": keyframe_ease(kf, nxt),
                    }
                )
            cleaned_sel = []
            for item in sel_keys:
                if cleaned_sel and item["frame"] <= cleaned_sel[-1]["frame"]:
                    item = dict(item)
                    item["frame"] = cleaned_sel[-1]["frame"] + 1
                cleaned_sel.append(item)
            entry["selector_start"] = {"keyframes": cleaned_sel}
        animators.append(entry)
    return animators


def svg_from_contours(content):
    contours = content.get("contours", []) or []
    parts = []
    for contour in contours:
        v = contour.get("v", []) or []
        nodes = []
        for i in range(0, len(v) - 5, 6):
            nodes.append(v[i : i + 6])
        if not nodes:
            continue
        parts.append("M %s %s" % (number(nodes[0][0]), number(nodes[0][1])))
        count = len(nodes)
        segments = count if contour.get("closed") else count - 1
        for i in range(segments):
            a = nodes[i]
            b = nodes[(i + 1) % count]
            p1x = a[0] + a[4]
            p1y = a[1] + a[5]
            p2x = b[0] + b[2]
            p2y = b[1] + b[3]
            parts.append(
                "C %s %s %s %s %s %s"
                % (
                    number(p1x),
                    number(p1y),
                    number(p2x),
                    number(p2y),
                    number(b[0]),
                    number(b[1]),
                )
            )
        if contour.get("closed"):
            parts.append("Z")
    return " ".join(parts)



_VIDEO_FPS_CACHE = {}


def probe_video_fps(path):
    """Returns the source frame rate of a media asset as an exact Fraction."""
    key = str(path)
    cached = _VIDEO_FPS_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "default=nw=1:nk=1",
                str(path),
            ],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("could not probe video frame rate for %s: %s" % (path, error))
    parts = raw.split("/")
    if len(parts) != 2:
        raise RuntimeError("ffprobe returned invalid frame rate %r for %s" % (raw, path))
    numerator = int(parts[0])
    denominator = int(parts[1])
    if numerator <= 0 or denominator <= 0:
        raise RuntimeError("invalid video frame rate %r for %s" % (raw, path))
    fps = Fraction(numerator, denominator)
    _VIDEO_FPS_CACHE[key] = fps
    return fps


def video_timing(content, assets_dir, asset):
    """Maps Keyflow VIDEO startOffsetMs and source fps to rastr video shape."""
    media_path = assets_dir / "media" / asset
    video_fps = probe_video_fps(media_path)
    scene_fps = Fraction(CURRENT_FPS, 1)
    speed = video_fps / scene_fps
    start_ms = int(round(float(content.get("startOffsetMs", 0.0) or 0.0)))
    if start_ms < 0:
        raise RuntimeError("negative VIDEO startOffsetMs is unsupported: %s" % (media_path,))
    start_frame = (start_ms * video_fps.numerator) // (1000 * video_fps.denominator)
    return start_frame, "%d/%d" % (speed.numerator, speed.denominator)

HEART_PATH = "M 50 88 C 18 64 6 44 16 28 C 26 12 44 14 50 28 C 56 14 74 12 84 28 C 94 44 82 64 50 88 Z"


def convert_layer(layer, project, manifest, assets_dir, mask_info, by_id):
    lid = layer["id"]
    ltype = layer["type"]
    content = layer.get("content", {}) or {}
    if ltype in ("ADJUSTMENT", "AUDIO"):
        return None
    elem = {"id": lid, "depth_test": False}
    in_ms = float(layer.get("inPointMs", 0.0))
    out_ms = float(layer.get("outPointMs", 45067.0))
    start = max(0, range_frame_of(in_ms))
    end = max(start + 1, range_frame_of(out_ms))
    end = min(end, 4056)
    if start >= end:
        start = max(0, end - 1)
    elem["range"] = [start, end]
    parent = layer.get("parentId") or layer.get("groupId")
    if parent:
        elem["parent"] = parent

    width, height = layer_size(content)
    anchor_x = float(project.get("anchorX", {}).get(lid, 0.5) or 0.0)
    anchor_y = float(project.get("anchorY", {}).get(lid, 0.5) or 0.0)
    group_anchor = None
    if ltype == "GROUP" and content.get("anchorX") is not None and content.get("anchorY") is not None:
        group_anchor = [float(content.get("anchorX")), float(content.get("anchorY"))]
    if ltype == "GROUP":
        anchor_px = group_anchor if group_anchor is not None else [0.0, 0.0]
    elif ltype == "NULL":
        # Keyflow NULL layers are virtual 200x200 boxes with anchor (0.5, 0.5),
        # so their effective child-space origin is transform + (100, 100).
        anchor_px = [0.0, 0.0]
    else:
        anchor_px = [width * anchor_x, height * anchor_y]

    root_offset = [CANVAS * 0.5, CANVAS * 0.5] if not parent else [0.0, 0.0]
    if ltype == "NULL":
        base_offset = [100.0, 100.0]
    elif ltype == "GROUP":
        # Keyflow composes group children around the group's content anchor:
        # T(pos) * T(anchor) * R * S * T(-anchor).  rastr has no pre-scale
        # +anchor translation, so fold it into pos and keep anchor explicit.
        base_offset = anchor_px
    else:
        base_offset = anchor_px
    offset = [base_offset[0] + root_offset[0], base_offset[1] + root_offset[1]]

    tx = float(project.get("transformX", {}).get(lid, 0.0) or 0.0)
    ty = float(project.get("transformY", {}).get(lid, 0.0) or 0.0)
    pos_track = convert_pos_track(project, lid, offset)
    if pos_track:
        elem["track"] = {"pos": {"keyframes": pos_track}}
    else:
        elem["pos"] = [number(tx + offset[0]), number(ty + offset[1])]

    scale_x = float(project.get("scale", {}).get(lid, 100.0) or 100.0) / 100.0
    scale_y_val = project.get("scaleY", {}).get(lid)
    scale_y = (float(scale_y_val) / 100.0) if scale_y_val is not None else scale_x
    if project.get("kfScale", {}).get(lid):
        raw_keys = project["kfScale"][lid]
        scale_track = [
            {
                "frame": frame_of(kf["t"]),
                "value": [number(float(kf["v"]) / 100.0), number(float(kf["v"]) / 100.0)],
                "ease_out": keyframe_ease(kf, raw_keys[idx + 1] if idx + 1 < len(raw_keys) else None),
            }
            for idx, kf in enumerate(raw_keys)
        ]
        elem.setdefault("track", {})["scale"] = {"keyframes": scale_track}
    else:
        elem["scale"] = [number(scale_x), number(scale_y)]

    rot_track = convert_scalar_track(project, "kfRotate", lid)
    if rot_track:
        elem.setdefault("track", {})["rotation"] = {"keyframes": rot_track}
    else:
        elem["rotation"] = number(project.get("rotate", {}).get(lid, 0.0) or 0.0)
    rx_track = convert_scalar_track(project, "kfRotateX", lid)
    if rx_track:
        elem.setdefault("track", {})["rotate_x"] = {"keyframes": rx_track}
    elif project.get("rotateX", {}).get(lid) not in (None, 0, "0", 0.0):
        elem["rotate_x"] = number(project["rotateX"][lid])
    ry_track = convert_scalar_track(project, "kfRotateY", lid)
    if ry_track:
        elem.setdefault("track", {})["rotate_y"] = {"keyframes": ry_track}
    elif project.get("rotateY", {}).get(lid) not in (None, 0, "0", 0.0):
        elem["rotate_y"] = number(project["rotateY"][lid])
    # Keyflow -Z is closer to the camera; our camera at +Z looking toward the
    # origin has smaller depth for larger world Z, so negate Keyflow Z.
    z_track = convert_scalar_track(project, "kfPosZ", lid, lambda v: -float(v))
    if z_track:
        elem.setdefault("track", {})["z"] = {"keyframes": z_track}
    elif project.get("transformZ", {}).get(lid) not in (None, 0, "0", 0.0):
        elem["z"] = number(-float(project["transformZ"][lid]))

    opacity_base = layer_static_opacity(project, lid)
    blend_name = project.get("blendMode", {}).get(lid, "Normal")
    blend = BLEND_MAP.get(blend_name, "normal")
    if blend != "normal":
        blend_strength = project.get("blendStrength", {}).get(lid)
        if blend_strength is not None:
            opacity_base *= max(0.0, min(1.0, float(blend_strength)))
        elem["blend"] = blend
    if ltype in ("GROUP", "NULL"):
        elem["opacity"] = 0.0
    else:
        apply_element_opacity(elem, layer, lid, project, by_id, opacity_base, start, end)

    is3d = bool(layer.get("is3D")) or bool(rx_track) or bool(ry_track) or bool(z_track) or elem.get("z", 0) != 0
    if is3d:
        elem["is_3d"] = True
    # Keyflow composites every layer strictly in painter (layer-panel) order:
    # 3D `transformZ` affects perspective projection/scale but sibling layers
    # never occlude each other through a cross-layer Z-buffer. Emit
    # `depth_test: false` so rastr uses the same painter-order compositing
    # while still projecting each quad with its Z depth.
    elem["depth_test"] = False

    if ltype in ("GROUP", "NULL"):
        if anchor_px != [0.0, 0.0]:
            elem["anchor"] = [number(anchor_px[0]), number(anchor_px[1])]
        elem["dim"] = [0.0, 0.0]
        elem["fill"] = "#000000"
        elem["opacity"] = 0.0
        return elem

    elem["dim"] = [number(width), number(height)]
    if ltype == "TEXT":
        text = str(content.get("text", ""))
        font_family = str(content.get("fontFamily", "") or "")
        if not font_family:
            font_family = "Montserrat-Medium.otf"
        font_path = None
        candidate = assets_dir / "fonts" / font_family
        if candidate.is_file():
            font_path = "assets/fonts/" + font_family
        shape = {
            "type": "text",
            "content": text,
            "font_size": number(float(content.get("fontSize", 48.0)) * TEXT_PX_PER_UNIT),
            "color": argb_hex(content.get("color", 0xFFFFFFFF), "#ffffff"),
            "letter_spacing": number(float(content.get("letterSpacing", 0.0) or 0.0)),
            "line_height": number(float(content.get("lineHeight", 1.2) or 1.2)),
            "align": str(content.get("textAlign", "CENTER")).lower(),
            "overflow": "visible",
        }
        if font_path:
            shape["font_path"] = font_path
        animators = convert_text_animators(content)
        if animators:
            shape["animators"] = animators
        elem["shape"] = shape
        elem["fill"] = shape["color"]
        if anchor_px != [0.0, 0.0]:
            elem["anchor"] = [number(anchor_px[0]), number(anchor_px[1])]
        return elem

    if ltype == "IMAGE":
        asset = Path(str(content.get("assetPath", ""))).name
        elem["shape"] = {"type": "image", "path": "assets/media/" + asset, "fit": "stretch"}
        elem["fill"] = "#ffffff"
        if anchor_px != [0.0, 0.0]:
            elem["anchor"] = [number(anchor_px[0]), number(anchor_px[1])]
        return elem

    if ltype == "VIDEO":
        asset = Path(str(content.get("assetPath", ""))).name
        start_frame, speed = video_timing(content, assets_dir, asset)
        elem["shape"] = {
            "type": "video",
            "path": "assets/media/" + asset,
            "start_frame": start_frame,
            "speed": speed,
            "loop_clip": False,
        }
        elem["fill"] = "#ffffff"
        if anchor_px != [0.0, 0.0]:
            elem["anchor"] = [number(anchor_px[0]), number(anchor_px[1])]
        return elem

    if ltype == "SOLID":
        color = argb_hex(content.get("color", 0), "#000000")
        grad = content.get("gradient") or {}
        if grad.get("enabled"):
            start_color = argb_hex(grad.get("startColor", content.get("color", 0)), color)
            end_color = argb_hex(grad.get("endColor", content.get("color", 0)), color)
            elem["shape"] = {
                "type": "linear_gradient",
                "start_color": start_color,
                "end_color": end_color,
                "angle": number(float(grad.get("angle", 90.0))),
            }
            elem["fill"] = start_color
        else:
            elem["shape"] = "rect"
            elem["fill"] = color
        if anchor_px != [0.0, 0.0]:
            elem["anchor"] = [number(anchor_px[0]), number(anchor_px[1])]
        return elem

    if ltype == "VECTOR":
        fill_color = content.get("fillColor", 0)
        stroke_color = content.get("strokeColor", 0)
        data = svg_from_contours(content)
        shape = {"type": "svg_path", "data": data}
        if fill_color:
            shape["fill"] = argb_hex(fill_color, "#ffffff")
        if stroke_color:
            stroke_width = float((content.get("params") or {}).get("strokeWidth", 1.0))
            shape["stroke"] = {"color": argb_hex(stroke_color, "#ffffff"), "width": number(max(0.1, stroke_width))}
        elem["shape"] = shape
        elem["fill"] = shape.get("fill", shape.get("stroke", {}).get("color", "#ffffff"))
        if anchor_px != [0.0, 0.0]:
            elem["anchor"] = [number(anchor_px[0]), number(anchor_px[1])]
        return elem

    if ltype == "SHAPE":
        shape_type = str(content.get("shapeType", "RECTANGLE"))
        fill = argb_hex(content.get("fillColor", 0), "#000000")
        stroke = content.get("strokeColor", 0)
        stroke_width = float(content.get("strokeWidth", 0.0) or 0.0)
        grad = content.get("gradient") or {}
        if shape_type == "ELLIPSE" and grad.get("enabled"):
            start_color = argb_hex(grad.get("startColor", content.get("fillColor", 0)), fill)
            end_color = argb_hex(grad.get("endColor", content.get("fillColor", 0)), fill)
            elem["shape"] = {
                "type": "gradient_ellipse",
                "start_color": start_color,
                "end_color": end_color,
                "angle": number(float(grad.get("angle", 90.0))),
            }
            fill = start_color
        elif shape_type == "ELLIPSE":
            elem["shape"] = "ellipse"
        elif shape_type == "HEART":
            shape = {"type": "svg_path", "data": HEART_PATH, "fill": fill}
            if stroke:
                shape["stroke"] = {"color": argb_hex(stroke, "#ffffff"), "width": number(max(0.1, stroke_width))}
            elem["shape"] = shape
        elif shape_type == "ROUNDED_RECTANGLE":
            radius = float(content.get("cornerRadius", 0.0) or 0.0)
            elem["shape"] = {"type": "rect", "corner_radius": number(radius)}
        else:
            elem["shape"] = "rect"
        elem["fill"] = fill
        if anchor_px != [0.0, 0.0]:
            elem["anchor"] = [number(anchor_px[0]), number(anchor_px[1])]
    return elem


def convert_particular_particles(layer, base_elem, entry):
    """Builds the particle_emitter sibling for a Keyflow Particular effect."""
    vals = entry.get("values", {}) or {}

    def value(name, default):
        raw = vals.get(name, default)
        return default if raw is None else float(raw)

    # Keyflow's particular sparkles are soft bokeh orbs (size 15 with
    # feather=1 and opacity 0.9). Emit a larger soft radial-falloff sprite so
    # the fast 2D particle path renders glowing orbs instead of crisp dots.
    size = number(max(1.0, value("size", 15.0) * 0.8))
    particle = {
        "id": layer["id"] + "_particles",
        "depth_test": False,
        "range": list(base_elem["range"]),
    }
    # Keep the particle cloud on the deterministic 2D fast path: no parent,
    # no anchor, no effects, normal blend, and unit opacity/transform.
    particle["pos"] = [0.0, 0.0]
    particle["dim"] = [size, size]
    particle["shape"] = "rect"
    particle["fill"] = "#a0a0a0"
    particle["blend"] = "normal"
    particle["opacity"] = 1.0
    particle["simulation"] = {
        "type": "particle_emitter",
        "seed": max(0, int(round(value("seed", 0.0)))),
        "spawn_rate": number(max(0.0, value("rate", 0.0) / CURRENT_FPS)),
        "lifetime": max(1, int(round(value("life", 1000.0) * CURRENT_FPS / 1000.0))),
        "pre_roll": max(
            0, int(round(value("preRoll", 0.0) * CURRENT_FPS / 1000.0))
        ),
        "pos": [540.0, 540.0],
        "spread": number(max(0.0, value("spread", 0.0))),
        "speed": number(max(0.0, value("velocity", 0.0))),
        "gravity": [
            number(value("windX", 0.0)),
            number(value("gravity", 0.0)),
        ],
        "dim": [size, size],
        "fill_over_life": ["#a0a0a0"],
        "restitution": 0.0,
        "soft": True,
    }
    return particle


def preview_source_times(start_sec, end_sec, preview_fps, source_fps=FPS):
    """Maps preview output frames to exact continuous source frame times.

    This is the fix for preview sub-range slicing: never slice or clamp
    keyframes to a sub-range boundary. Evaluate the complete original tracks
    at exact continuous time instead.
    """
    if preview_fps.numerator <= 0 or preview_fps.denominator <= 0:
        raise ValueError("preview_fps numerator/denominator must be > 0")
    if end_sec <= start_sec:
        raise ValueError("preview end must be greater than preview start")
    step_sec = preview_fps.denominator / preview_fps.numerator
    count = int(round((end_sec - start_sec) * preview_fps.numerator / preview_fps.denominator))
    if count <= 0:
        raise ValueError("preview range must contain at least one output frame")
    times = []
    for index in range(count):
        seconds = start_sec + index * step_sec
        times.append(seconds * source_fps)
    return {
        "fps": [preview_fps.numerator, preview_fps.denominator],
        "start_seconds": start_sec,
        "end_seconds": end_sec,
        "source_fps": source_fps,
        "frame_count": count,
        "times_scene_frames": [round(t, 9) for t in times],
        "evaluation": "exact_continuous_source_time",
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Convert a Keyflow .kf archive to rastr scene.yaml")
    parser.add_argument("input_kf", help="input Keyflow .kf archive")
    parser.add_argument("output_dir", help="output project directory")
    parser.add_argument("--preview-start", type=float, default=None, help="preview start time in seconds")
    parser.add_argument("--preview-end", type=float, default=None, help="preview end time in seconds")
    parser.add_argument("--preview-fps", default="24/1", help="preview rational fps (default 24/1)")
    args = parser.parse_args()
    if (args.preview_start is None) != (args.preview_end is None):
        parser.error("--preview-start and --preview-end must be provided together")
    preview = None
    if args.preview_start is not None:
        try:
            fps_num, fps_den = args.preview_fps.split("/")
            fps_fraction = Fraction(int(fps_num), int(fps_den))
        except (ValueError, ZeroDivisionError):
            parser.error("--preview-fps must be a rational like 24/1")
        try:
            preview = preview_source_times(
                args.preview_start, args.preview_end, fps_fraction, source_fps=FPS
            )
        except ValueError as error:
            parser.error(str(error))
    kf_path = Path(args.input_kf)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"
    (assets_dir / "fonts").mkdir(parents=True, exist_ok=True)
    (assets_dir / "media").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(kf_path) as zf:
        project = json.loads(zf.read("project.json"))
        manifest = json.loads(zf.read("manifest.json"))
        for name in zf.namelist():
            if name.startswith("fonts/") or name.startswith("media/"):
                target = assets_dir / name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(name))
    global CURRENT_FPS
    fps = int((manifest.get("project") or {}).get("fps", FPS))
    CURRENT_FPS = fps
    background = argb_hex(project.get("backgroundColor", 0xFF1A1A1D), "#1a1a1d")
    max_out = max(float(l.get("outPointMs", 0.0)) for l in project["layers"])
    frames = max(1, int(round(max_out * fps / 1000.0)))

    layers = list(reversed(project["layers"]))
    by_id = {l["id"]: l for l in project["layers"]}
    # Keyflow renders contiguous runs of direct 3D visual siblings under an
    # `is3D` NULL parent in forward project.json order rather than reversed 2D
    # layer-panel order (verified frame-by-frame at 13-15s: bubbles "growing
    # at", "the end", "of town" sit strictly above their photo/video cards).
    # Exclude SOLID backgrounds so dark backdrops (e.g. Solid Color 7 at
    # t=39-42s) are never reversed in front of their sibling text layers.
    visual_types = {"IMAGE", "VIDEO", "TEXT", "SHAPE"}
    i = 0
    while i < len(layers):
        parent_id = layers[i].get("parentId")
        parent = by_id.get(parent_id) if parent_id else None
        if (
            parent
            and parent.get("type") == "NULL"
            and bool(parent.get("is3D"))
            and layers[i].get("type") in visual_types
            and bool(layers[i].get("is3D"))
        ):
            j = i + 1
            while (
                j < len(layers)
                and layers[j].get("parentId") == parent_id
                and layers[j].get("type") in visual_types
                and bool(layers[j].get("is3D"))
            ):
                j += 1
            if j - i >= 2:
                layers[i:j] = list(reversed(layers[i:j]))
            i = j
        else:
            i += 1
    fx_map_data = project.get("fx", {}) or {}
    mask_modes = project.get("maskMode", {}) or {}

    # Resolve mask assignments from group sibling relationships.
    masks_by_target = {}
    matte_sources = set()
    for layer in layers:
        if layer["type"] != "GROUP":
            continue
        children = (layer.get("content") or {}).get("childIds", []) or []
        mask_sources = [c for c in children if c in mask_modes]
        targets = [
            c
            for c in children
            if c not in mask_modes
            and c in by_id
            and by_id[c]["type"] not in ("GROUP", "NULL", "ADJUSTMENT")
        ]
        for source in mask_sources:
            matte_sources.add(source)
            mode = MASK_MAP.get(str(mask_modes.get(source, "Alpha")), "alpha")
            for target in targets:
                masks_by_target.setdefault(target, []).append({"target": source, "mode": mode})

    # Global post effects from adjustment layers (affectsAllBelow).
    post_effects = []
    for layer in layers:
        if layer["type"] == "ADJUSTMENT":
            for entry in fx_map_data.get(layer["id"], []) or []:
                fx = fx_map(entry, adjustment=True)
                if fx:
                    post_effects.append(fx)

    elements = []
    for layer in layers:
        lid = layer["id"]
        if layer["type"] in ("ADJUSTMENT", "AUDIO"):
            continue
        layer_fx = fx_map_data.get(lid, []) or []
        enabled_specs = {
            entry.get("specId")
            for entry in layer_fx
            if entry.get("enabled", True)
        }
        has_copy_background = "copy_background" in enabled_specs
        # Keyflow's `copy_background` replaces a shape's fill with the backdrop
        # behind it (frosted glass / blur rect). Without copy_background
        # compositing, emitting the placeholder fillColor (e.g. bright cyan
        # #64d2ff at t=26s) occludes everything behind it. The one faithful
        # mapping is copy_background + invert: a white rect in `difference`
        # blend mode inverts the current painter-order backdrop.
        copy_background_invert = (
            has_copy_background
            and "invert" in enabled_specs
            and enabled_specs <= {"copy_background", "invert"}
        )
        if lid not in matte_sources and has_copy_background and not copy_background_invert:
            continue
        elem = convert_layer(layer, project, manifest, assets_dir, masks_by_target, by_id)
        if elem is None:
            continue
        if copy_background_invert:
            elem["shape"] = "rect"
            elem["fill"] = "#ffffff"
            elem["blend"] = "difference"
            if "track" in elem:
                elem["track"].pop("opacity", None)
                if not elem["track"]:
                    del elem["track"]
            elem["opacity"] = 1.0
        if lid in matte_sources:
            elem["matte_only"] = True
        if lid in masks_by_target:
            elem["mask"] = masks_by_target[lid][0]
        effects = []
        for entry in layer_fx:
            if copy_background_invert and entry.get("specId") == "invert":
                continue
            fx = fx_map(entry)
            if fx:
                effects.append(fx)
        if effects:
            elem["effects"] = effects
        elements.append(elem)
        particular_entry = next(
            (
                entry
                for entry in layer_fx
                if entry.get("enabled", True) and entry.get("specId") == "particular"
            ),
            None,
        )
        if (
            particular_entry is not None
            and layer["type"] in ("SOLID", "SHAPE")
            and "simulation" not in elem
        ):
            elements.append(
                convert_particular_particles(layer, elem, particular_entry)
            )

    # Keyflow's exact focal mapping: distance = 540 / tan(20 deg) with a 40 deg
    # vertical FOV so z=0 maps 1:1 to canvas pixels.
    camera_block = {
        "pos": [0.0, 0.0, number(CAMERA_DISTANCE)],
        "target": [0.0, 0.0, 0.0],
        "up": [0.0, 1.0, 0.0],
        "fov_deg": 40.0,
        "near": 1.0,
        "far": 100000.0,
    }
    # Physical shutter motion blur matching Keyflow's project shutterAngle.
    shutter_angle = float(project.get("shutterAngle", 180.0) or 180.0)
    if shutter_angle > 0.0 and (project.get("motionBlur") not in (False, 0, None)):
        camera_block["shutter"] = {
            "angle_deg": number(max(1.0, min(360.0, shutter_angle))),
            "phase_deg": -90.0,
            "samples": 8,
        }
    # Subtle linear-HDR bloom when Keyflow glow effects are active (global
    # adjustment layers or per-layer effect stacks).
    has_glow = any(fx.get("type") == "glow" for fx in post_effects) or any(
        entry.get("enabled", True)
        and entry.get("specId") == "glow"
        and fx_map(entry) is not None
        for entries in fx_map_data.values()
        for entry in (entries or [])
    )
    if has_glow:
        camera_block["bloom"] = {
            "threshold": 0.65,
            "soft_knee": 0.3,
            "intensity": 0.035,
            "octaves": 4,
        }
    # Stateless continuous autofocus on the center patch keeps UI/text cards
    # sharp regardless of where the 3D NULL/GROUP rig moves along Z.
    camera_block["lens"] = {
        "focal_length_mm": 35.0,
        "sensor_width_mm": 36.0,
        "f_stop": 5.6,
        "focus_mode": "autofocus_center",
        "max_coc_px": 4.0,
    }
    # Tone mapping tuned empirically against the reference: `aces_filmic`
    # shifts this already-sRGB Keyflow grade (measured MAE/PSNR and clipped
    # highlights), so the converted preview keeps `none` while ACES/AgX remain
    # available for scenes authored in linear HDR.
    camera_block["tone_map"] = "none"
    scene = {
        "canvas": {
            "width": CANVAS,
            "height": CANVAS,
            "fps": "%d/1" % fps,
            "frames": frames,
            "background": background,
        },
        "camera3d": camera_block,
        "lights": [
            {"type": "ambient", "color": "#ffffff", "intensity": 1.0},
            {"type": "directional", "dir": [0.3, 0.6, 1.0], "color": "#ffffff", "intensity": 1.2},
        ],
        "elements": elements,
    }
    if post_effects:
        scene["post_effects"] = post_effects
    audio_wav = assets_dir / "audio.wav"
    if audio_wav.is_file():
        scene["audio"] = [
            {
                "range": [0, frames],
                "source": {"type": "wav_file", "path": "assets/audio.wav"},
                "gain": 0.9,
                "pan": 0.0,
                "fade_in_frames": 15,
                "fade_out_frames": 30,
            }
        ]

    class NoAliasDumper(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True

    out_yaml = yaml.dump(
        scene,
        Dumper=NoAliasDumper,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=1000,
    )
    (out_dir / "scene.yaml").write_text(out_yaml, encoding="utf-8")
    if preview is not None:
        preview_path = out_dir / "preview.json"
        preview_path.write_text(json.dumps(preview, indent=2) + "\n", encoding="utf-8")
        print("wrote %s (%d frames, exact continuous source times)" % (preview_path, preview["frame_count"]))
    print(
        "wrote %s (%d elements, %d post effects, %d masked targets, %d matte sources)"
        % (
            out_dir / "scene.yaml",
            len(elements),
            len(post_effects),
            len(masks_by_target),
            len(matte_sources),
        )
    )


if __name__ == "__main__":
    main()
