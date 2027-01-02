#!/usr/bin/env python3
"""Convert an Alight Motion XML project into a rastr `scene.yaml`.

Usage:
    python3 tools/convert_alightmotion.py INPUT.xml --out scene.yaml \
        [--media-map media_map.json] [--report CONVERSION_REPORT.md] \
        [--width 576] [--height 1024] [--fps 30/1] [--frames 409] \
        [--extract-media REFERENCE.mp4]

Design notes
------------
* The converter is deterministic: no wall-clock values, sorted maps, stable
  float formatting (`%.6f`), stdlib + Pillow + numpy only.
* Canvas geometry is taken from the XML scene `width`/`height` (previously the
  AM 1080x1920 canvas was hardcoded; now `RastrModel.am_w/am_h` follow the
  project so 720x900 and 1080x1920 projects both scale exactly).
* Time base: AM transform keyframes store normalized time (`t` in layer
  duration units).  Reference/export frame `k` is verified to sample AM
  timeline time `(k - 1) / fps`; all keyframes and effect properties are
  evaluated at that time.  Nested `<embedScene>` layers remap their nested
  `<scene>` timeline through the embed layer's `startTime`/`speed`.
* Easing: `e` on a keyframe applies to the segment *ending* at that keyframe
  (incoming convention, verified against rig geometry).  `cubicBezier x1 y1
  x2 y2` is CSS-style; `cyclic <period> ...` is evaluated as
  `0.5 - 0.5*cos(2*pi*u/period)` (verified against the rig rotation curve).
* Animation is sampled per output frame and emitted as linear keyframes so
  fractional AM keyframe times survive the integer frame clock exactly.
* Nested `<embedScene>` pre-comps are **flattened** into the main scene: each
  embedScene becomes a transform-only group element and its nested `<scene>`
  children are emitted with namespaced ids and parent chains.  Flattening is
  used instead of Wave B `groups/` because rastr group caches compile each
  group as an isolated scene; flattening preserves the AM parent hierarchy,
  per-layer VFX stacks, and time remapping without duplicating global post
  effects (see CONVERSION_REPORT.md).
* `<text>` elements lower to rastr `text` shapes using the deterministic
  built-in bitmap font fallback (AM imported fonts are not shipped with the
  XML); size/color/alignment/transform are preserved.
* `<camera>` transforms lower to a `camera3d` block whose projection is
  calibrated to the AM camera position/fov (1:1 canvas mapping for the project
  camera).  `<drawing>` elements are unmapped and listed explicitly.
* AM VFX effects `zoomblur3`, `streaks` (mapped to radial `zoom_blur`),
  `swirl4`, `circularripple2`, `edgeglow`, `replacecolor`, `pixelate2`,
  `spectralmap`, and `radialrays` lower to per-element rastr `effects:`
  entries (display-space IR v0.2 post-effect ops).  Hidden effects and all
  truly unmapped ops are listed explicitly in CONVERSION_REPORT.md.
* Missing `am:` media URIs resolve to deterministic generated placeholder
  PNGs (seeded by the URI hash) and are documented in the report.
"""
from __future__ import annotations

import argparse
import colorsys
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Constants calibrated against the Alight Motion reference export.
# ---------------------------------------------------------------------------

AM_CANVAS_W = 1080.0
AM_CANVAS_H = 1920.0

# Frame k of the reference export samples AM timeline time (k - 1) / fps.
AM_FRAME_OFFSET = -1

# swing2 model (see CONVERSION_REPORT.md):
#   orbit phase: one revolution per normalized layer lifetime (freq 2 -> 1 rev)
#   orbit radius: proportional to layer duration and amplitude (fit to 0.5 px)
#   micro rotation: degrees, cos/sin in phase
SWING_RADIUS_GAIN = 1.135
SWING_COS_DEG_PER_AMP = 0.187
SWING_SIN_DEG_PER_AMP = 0.147

# Display-space tone curve points calibrated from the reference circle
# transition (x display input, y display output). Parsed from the AM exposure /
# brightcont2 / satvib adjustment chain approximation.
SATURATION_MULT = 0.835  # AM satvib saturation = -0.165 -> 1 - 0.165
TONE_GAIN = 0.88  # display-space gain approximating the calibrated tone curve
LIGHTNESS_OFFSET = TONE_GAIN - 1.0  # hue_saturation lightness < 0 multiplies by (1 + lightness)
SHARPEN_AMOUNT = 72.0  # AM sharpen strength = 0.72 -> 72% 4-neighbor Laplacian
GRADIENT_CIRCLE_ANGLE_DEG = 43.72



# ---------------------------------------------------------------------------
# Small maths helpers
# ---------------------------------------------------------------------------

def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def fmt_float(v: float) -> str:
    if abs(v) < 5e-7:
        v = 0.0
    s = "%.6f" % v
    s = s.rstrip("0").rstrip(".")
    if s in ("-0", "", "-"):
        s = "0"
    return s


def srgb_to_linear_scalar(v: float) -> float:
    v = clamp(v, 0.0, 1.0)
    if v <= 0.04045:
        return v / 12.92
    return ((v + 0.055) / 1.055) ** 2.4


def linear_to_srgb_scalar(v: float) -> float:
    v = clamp(v, 0.0, 1.0)
    if v <= 0.0031308:
        return v * 12.92
    return clamp(1.055 * (v ** (1.0 / 2.4)) - 0.055, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Easing / keyframes
# ---------------------------------------------------------------------------

def parse_ease(text: str | None) -> tuple:
    if text is None:
        return ("linear",)
    text = text.strip()
    if not text:
        return ("linear",)
    if text == "linear":
        return ("linear",)
    if text in ("hold", "step"):
        return ("hold",)
    if text == "easeIn" or text == "ease_in":
        return ("ease_in",)
    if text == "easeOut" or text == "ease_out":
        return ("ease_out",)
    if text == "easeInOut" or text == "ease_in_out":
        return ("ease_in_out",)
    if text.startswith("cubicBezier"):
        values = [float(x) for x in text[len("cubicBezier"):].split()]
        if len(values) < 4:
            raise ValueError("cubicBezier easing requires four parameters: %s" % text)
        return ("bezier", (values[0], values[1], values[2], values[3]))
    if text.startswith("cyclic"):
        values = [float(x) for x in text[len("cyclic"):].split()]
        if not values:
            raise ValueError("cyclic easing requires a period parameter: %s" % text)
        return ("cyclic", values[0])
    raise ValueError("unsupported easing `%s`" % text)


def cubic_bezier_progress(u: float, x1: float, y1: float, x2: float, y2: float) -> float:
    u = clamp(u, 0.0, 1.0)
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0

    def bx(t: float) -> float:
        mt = 1.0 - t
        return 3.0 * mt * mt * t * x1 + 3.0 * mt * t * t * x2 + t * t * t

    def by(t: float) -> float:
        mt = 1.0 - t
        return 3.0 * mt * mt * t * y1 + 3.0 * mt * t * t * y2 + t * t * t

    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if bx(mid) < u:
            lo = mid
        else:
            hi = mid
    return by(0.5 * (lo + hi))


def eval_ease(ease: tuple, u: float) -> float:
    kind = ease[0]
    if kind == "linear":
        return clamp(u, 0.0, 1.0)
    if kind == "hold":
        return 0.0 if u < 1.0 else 1.0
    if kind == "ease_in":
        return clamp(u, 0.0, 1.0) ** 2
    if kind == "ease_out":
        t = 1.0 - clamp(u, 0.0, 1.0)
        return 1.0 - t * t
    if kind == "ease_in_out":
        t = clamp(u, 0.0, 1.0)
        if t < 0.5:
            return 4.0 * t * t * t
        return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0
    if kind == "bezier":
        x1, y1, x2, y2 = ease[1]
        return cubic_bezier_progress(u, x1, y1, x2, y2)
    if kind == "cyclic":
        period = ease[1]
        if period <= 0.0:
            return clamp(u, 0.0, 1.0)
        # Calibrated cyclic easing: smooth raised-cosine oscillation with
        # period `period` across the keyframe span (matches rig rotation).
        return 0.5 - 0.5 * math.cos(2.0 * math.pi * clamp(u, 0.0, 1.0) / period)
    raise ValueError("unknown easing kind %r" % (kind,))


class Track:
    """Keyframe track. Keyframe `t` is in layer-duration units."""

    def __init__(self, element: ET.Element, vector: bool) -> None:
        keys: list[tuple[float, Any, tuple]] = []
        for kf in element:
            if kf.tag != "kf":
                continue
            t = float(kf.attrib["t"])
            raw = [float(x) for x in kf.attrib["v"].split(",")]
            value: Any = raw if vector else raw[0]
            ease = parse_ease(kf.attrib.get("e"))
            keys.append((t, value, ease))
        keys.sort(key=lambda item: item[0])
        if not keys:
            raise ValueError("empty keyframe track")
        self.keys = keys

    def sample(self, t: float) -> Any:
        keys = self.keys
        if len(keys) == 1 or t <= keys[0][0]:
            return keys[0][1]
        if t >= keys[-1][0]:
            return keys[-1][1]
        for i in range(1, len(keys)):
            if t <= keys[i][0]:
                t0, v0, _ = keys[i - 1]
                t1, v1, ease = keys[i]
                u = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                cu = eval_ease(ease, u)
                if isinstance(v0, list):
                    return [a + (b - a) * cu for a, b in zip(v0, v1)]
                return v0 + (v1 - v0) * cu
        return keys[-1][1]

    def peak_abs(self) -> float:
        best = 0.0
        for _, v, _ in self.keys:
            if isinstance(v, list):
                for x in v:
                    best = max(best, abs(x))
            else:
                best = max(best, abs(v))
        return best

    def linear_integral(self, t_end: float) -> float:
        """Integral of a scalar keyframe track from 0 to t_end (trapezoids)."""
        if t_end <= 0.0:
            return self.sample(0.0) * t_end
        # breakpoints: 0, t_end, and every keyframe time strictly inside
        points = [0.0]
        for t, _, _ in self.keys:
            if 0.0 < t < t_end:
                points.append(t)
        points.append(t_end)
        points = sorted(set(points))
        total = 0.0
        for a, b in zip(points[:-1], points[1:]):
            va = float(self.sample(a))
            vb = float(self.sample(b))
            total += 0.5 * (va + vb) * (b - a)
        return total


class Channel:
    def __init__(self, node: ET.Element | None, vector: bool) -> None:
        self.vector = vector
        if node is None:
            self.value: Any = None
        elif "value" in node.attrib:
            raw = [float(x) for x in node.attrib["value"].split(",")]
            self.value = raw if vector else raw[0]
        elif any(child.tag == "kf" for child in node):
            self.value = Track(node, vector)
        else:
            # Empty channel element (e.g. `<location />`): use the default.
            self.value = None

    def is_track(self) -> bool:
        return isinstance(self.value, Track)

    def sample(self, t: float, default: Any, vector_len: int = 2) -> Any:
        if self.value is None:
            return list(default) if isinstance(default, list) else default
        if isinstance(self.value, Track):
            v = self.value.sample(t)
            if isinstance(v, list):
                return v[:vector_len]
            return v
        if isinstance(self.value, list):
            return self.value[:vector_len]
        return self.value


# ---------------------------------------------------------------------------
# Scene parsing
# ---------------------------------------------------------------------------

BLEND_MAP = {
    "normal": "normal",
    "screen": "screen",
    "multiply": "multiply",
    "overlay": "overlay",
    "add": "add",
    "linear-dodge": "add",
    "difference": "difference",
    "exclude": "difference",
    "mask": "normal",
}

# AM effect short ids that map to dedicated rastr ops.
MAPPED_VFX = {
    "zoomblur3",
    "streaks",
    "swirl4",
    "circularripple2",
    "edgeglow",
    "replacecolor",
    "pixelate2",
    "spectralmap",
    "radialrays",
    "ridges2",
    "chromakey",
    "cube2",
    "flip3",
    "motionblur4",
    "pulsate2",
    "repeat.scatter",
    "lift",
}

# Explicitly documented truly-unmapped ops (always listed in the report).
UNMAPPED_OPS = [
    "drawing",
    "magnifybg",
    "innerblur",
    "texttransform",
]

# Layer style / utility effects parsed but not represented in rastr.
DOCUMENTED_UNMAPPED_EFFECTS = {
    "magnifybg": "background magnification blur; approximated/omitted",
    "innerblur": "inner edge blur; approximated/omitted",
    "texttransform": "per-character AM text animator; omitted",
    "drawing": "freehand AM drawing element (metadata-only / no path data in XML); omitted",
    "qualityfixer": "AM render quality hint; no visual effect",
    "smoothedges": "AM edge smoothing hint; omitted",
    "tile": "AM tile fill; mapped to identity only at scale 1 when documented",
    "spin": "baked rotation integration (existing converter behaviour)",
    "exposure": "global display-space tone approximation (wave C pipeline)",
    "brightcont2": "folded into global tone approximation",
    "satvib": "saturation mapped; vibrance omitted",
    "sharpen": "global sharpen amount 72 (AM strength 0.72)",
    "colorbalance": "hidden effect skipped loudly",
    "hueshift": "hidden effect skipped loudly",
    "gradientoverlay2": "hidden effect skipped loudly",
    "oscillate3": "pixel-space oscillator omitted",
    "swing2": "baked orbital wobble + micro-rotation approximation",
}


def effect_short(effect_id: str) -> str:
    if effect_id.endswith("repeat.scatter"):
        return "repeat.scatter"
    return effect_id.split(".")[-1]


def parse_float_list(text: str) -> list[float]:
    return [float(x) for x in text.split(",")]


class Shape:
    def __init__(self, node: ET.Element) -> None:
        self.node = node
        self.raw_id = node.attrib["id"]
        self.tag = node.tag
        self.attrs = dict(node.attrib)
        self.label = node.attrib.get("label", "")
        self.raw_parent = node.attrib.get("parent")
        self.start = int(node.attrib.get("startTime", "0")) / 1000.0
        self.end = int(node.attrib.get("endTime", "0")) / 1000.0
        self.duration = self.end - self.start
        self.speed = float(node.attrib.get("speed", "1.0") or 1.0)
        transform = node.find("transform")
        self.channels: dict[str, Channel] = {}
        if transform is not None:
            for child in transform:
                if child.tag in ("location", "scale", "rotation", "opacity", "pivot"):
                    vector = child.tag in ("location", "scale", "pivot")
                    self.channels[child.tag] = Channel(child, vector)
        self.size: list[float] | None = None
        self.size_track: Track | None = None
        self.extra_props: dict[str, Any] = {}
        self.prop_tracks: dict[str, Track] = {}
        for prop in node.findall("property"):
            name = prop.attrib.get("name")
            if not name:
                continue
            ptype = prop.attrib.get("type")
            if name == "size":
                if "value" in prop.attrib:
                    self.size = parse_float_list(prop.attrib["value"])[:2]
                elif any(c.tag == "kf" for c in prop):
                    self.size_track = Track(prop, True)
                continue
            kfs = [c for c in prop if c.tag == "kf"]
            if kfs:
                vector = ptype == "vec2"
                self.prop_tracks[name] = Track(prop, vector)
                if vector:
                    self.extra_props[name] = [float(x) for x in kfs[0].attrib["v"].split(",")][:2]
                else:
                    self.extra_props[name] = float(kfs[0].attrib["v"])
            elif "value" in prop.attrib:
                raw = prop.attrib["value"]
                if ptype == "float":
                    self.extra_props[name] = float(raw)
                elif ptype == "int":
                    self.extra_props[name] = int(raw)
                elif ptype == "bool":
                    self.extra_props[name] = raw == "true"
                elif ptype == "vec2":
                    self.extra_props[name] = [float(x) for x in raw.split(",")][:2]
                else:
                    self.extra_props[name] = raw
        if self.size is None:
            self.size = [50.0, 50.0]
        fill_node = node.find("fillColor")
        self.fill_color = fill_node.attrib.get("value", "#ff000000") if fill_node is not None else None
        grad = node.find("gradient")
        self.gradient = dict(grad.attrib) if grad is not None else None
        self.fill_type = node.attrib.get("fillType", "color")
        self.fill_image = node.attrib.get("fillImage")
        self.blending = node.attrib.get("blending", "normal")
        self.shape_selector = node.attrib.get("s", ".rect")
        self.effects = [Effect(e) for e in node.findall("effect")]
        self.path_stroke: dict[str, Any] = {}
        stroke_node = node.find("path-stroke")
        if stroke_node is not None:
            enabled = stroke_node.attrib.get("enabled", "true") != "false"
            color_node = stroke_node.find("color")
            size_node = stroke_node.find("size")
            self.path_stroke = {
                "enabled": enabled,
                "color": color_node.attrib.get("value", "#ffffffff") if color_node is not None else "#ffffffff",
                "size": float(size_node.attrib.get("value", "0")) if size_node is not None else 0.0,
                "cap": stroke_node.attrib.get("cap", "butt"),
                "join": stroke_node.attrib.get("join", "miter"),
            }
        self.shadow: dict[str, Any] = {}
        shadow_node = node.find("shadow")
        if shadow_node is not None:
            size_node = shadow_node.find("size")
            off_node = shadow_node.find("offset")
            self.shadow = {
                "enabled": shadow_node.attrib.get("enabled", "true") != "false",
                "size": float(size_node.attrib.get("value", "0")) if size_node is not None else 0.0,
                "offset": parse_float_list(off_node.attrib.get("value", "0,0"))[:2]
                if off_node is not None else [0.0, 0.0],
            }
        self.text_content = (node.findtext("content") or "") if self.tag == "text" else ""
        self.text_font = node.attrib.get("font", "") if self.tag == "text" else ""
        self.text_size = float(node.attrib.get("size", "32")) if self.tag == "text" else 0.0
        self.text_wrap = float(node.attrib.get("wrapWidth", "512")) if self.tag == "text" else 0.0
        self.text_align = node.attrib.get("align", "left") if self.tag == "text" else "left"
        self.camera_fov = 45.0
        if self.tag == "camera":
            fov_node = node.find("fov")
            if fov_node is not None and "value" in fov_node.attrib:
                self.camera_fov = float(fov_node.attrib["value"])
        # Filled in by AmProject flattening.
        self.uid = self.raw_id
        self.parent_uid: str | None = None
        self.parent_in_scene = False
        self.scene_k = (1.0, 1.0)
        self.scene_center = (0.0, 0.0)
        self.outer_start = self.start
        self.outer_end = self.end
        self.outer_offset = 0.0
        self.outer_speed = 1.0
        self.embedded_effect_sources: list[Effect] = []

    def effect_by_suffix(self, suffix: str) -> "Effect | None":
        for effect in self.effects:
            short = effect_short(effect.effect_id)
            if short == suffix or effect.effect_id == suffix:
                return effect
        return None

    def sample_size(self, u: float) -> list[float]:
        if self.size_track is not None:
            value = self.size_track.sample(u)
            if isinstance(value, list) and len(value) >= 2:
                return [float(value[0]), float(value[1])]
        return [float(self.size[0]), float(self.size[1])]


class Effect:
    def __init__(self, node: ET.Element) -> None:
        self.effect_id = node.attrib["id"]
        self.node = node
        self.hidden = node.attrib.get("hidden") == "true"
        self.attrs = dict(node.attrib)
        self.props: dict[str, tuple[str, Any]] = {}
        self.raw_props: dict[str, dict[str, str]] = {}
        for prop in node:
            if prop.tag != "property":
                continue
            name = prop.attrib["name"]
            ptype = prop.attrib.get("type")
            self.raw_props[name] = dict(prop.attrib)
            kfs = [k for k in prop if k.tag == "kf"]
            is_vec = ptype in ("vec2", "vec3")
            if kfs:
                self.props[name] = ("track", Track(prop, vector=is_vec))
            elif "value" in prop.attrib:
                raw = prop.attrib["value"]
                if ptype == "float":
                    val: Any = float(raw)
                elif ptype == "int":
                    val = int(raw)
                elif ptype == "bool":
                    val = raw == "true"
                elif is_vec:
                    val = [float(x) for x in raw.split(",")]
                else:
                    val = raw
                self.props[name] = ("const", val)

    def evaluate(self, name: str, t: float, default: Any = 0.0) -> Any:
        entry = self.props.get(name)
        if entry is None:
            return default
        kind, val = entry
        if kind == "const":
            return val
        return val.sample(t)

    def signed_initial(self, name: str, default: Any = 0.0) -> Any:
        entry = self.props.get(name)
        if entry is None:
            return default
        kind, val = entry
        if kind == "const":
            return val
        return val.sample(0.0)


def extract_drawing_svg_path(node: ET.Element) -> str | None:
    """Extract SVG path `d` string from a <drawing> element when geometry exists."""
    for attr in ("d", "path", "svgPath"):
        val = (node.attrib.get(attr) or "").strip()
        if val:
            return val
    for child in node.iter():
        if child is node:
            continue
        if child.tag in ("path", "stroke", "polyline", "curve"):
            for attr in ("d", "path", "data"):
                val = (child.attrib.get(attr) or "").strip()
                if val:
                    return val
            pts_attr = (child.attrib.get("points") or "").strip()
            if pts_attr:
                coords = []
                for token in pts_attr.replace(",", " ").split():
                    try:
                        coords.append(float(token))
                    except ValueError:
                        coords = []
                        break
                if len(coords) >= 4 and len(coords) % 2 == 0:
                    pts = [[coords[i], coords[i + 1]] for i in range(0, len(coords), 2)]
                    return polygon_svg_data(pts)
    return None


def shape_has_active_lift(shape: Shape) -> bool:
    for effect in shape.effects:
        if not effect.hidden and effect_short(effect.effect_id) == "lift":
            return True
    return False


def rgb_hex_to_hsl_deg(hex_color: str) -> tuple[float, float, float]:
    """Convert #rrggbb or #aarrggbb to (hue_deg [0,360), sat [0,1], luma [0,1])."""
    rgb = argb_to_rgb(hex_color)[1:]
    r = int(rgb[0:2], 16) / 255.0
    g = int(rgb[2:4], 16) / 255.0
    b = int(rgb[4:6], 16) / 255.0
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return h * 360.0, s, l


def copy_cube_obj(media_dir: Path) -> str | None:
    """Copy repo examples/assets/cube.obj deterministically into media_dir."""
    src = Path(__file__).resolve().parent.parent / "examples" / "assets" / "cube.obj"
    if not src.is_file():
        return None
    media_dir.mkdir(parents=True, exist_ok=True)
    dst = media_dir / "cube.obj"
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copyfile(src, dst)
    return "media/cube.obj"


class AmProject:
    def __init__(self, xml_path: Path) -> None:
        self.xml_path = xml_path
        root = ET.parse(xml_path).getroot()
        self.attrs = dict(root.attrib)
        self.canvas_width = int(root.attrib.get("width", "1080"))
        self.canvas_height = int(root.attrib.get("height", "1920"))
        self.total_time_ms = int(root.attrib.get("totalTime", "0"))
        self.total_time = self.total_time_ms / 1000.0
        self.export_fps = int(root.attrib.get("fps", "60"))
        self.elements: dict[str, Shape] = {}
        self.order: list[str] = []
        self.bookmarks: list[float] = []
        self.media: list[dict[str, str]] = []
        self.audio: list[dict[str, str]] = []
        self.cameras: list[str] = []
        self.drawings: list[dict[str, str]] = []
        self.has_cc_adjustments = False
        self.embed_groups: list[str] = []
        for child in root:
            if child.tag == "bookmark":
                self.bookmarks.append(int(child.attrib["t"]) / 1000.0)
            elif child.tag == "media":
                self.media.append(dict(child.attrib))
            elif child.tag == "audio":
                self.audio.append(dict(child.attrib))
        self._scan_scene(
            root,
            prefix="",
            scene_k=(1.0, 1.0),
            scene_center=(0.0, 0.0),
            outer_offset=0.0,
            outer_speed=1.0,
            default_parent=None,
        )

    def _scan_scene(self, container: ET.Element, prefix: str, scene_k: tuple[float, float],
                    scene_center: tuple[float, float], outer_offset: float, outer_speed: float,
                    default_parent: str | None) -> None:
        children = [c for c in container
                    if c.tag in ("shape", "nullobj", "embedScene", "text", "camera", "drawing")]
        known_ids = {c.attrib.get("id") for c in children}
        for child in children:
            raw_id = child.attrib.get("id")
            uid = prefix + raw_id
            tag = child.tag
            if tag == "drawing":
                svg_d = extract_drawing_svg_path(child)
                if svg_d is None:
                    self.drawings.append({"id": uid, "label": child.attrib.get("label", ""), "mapped": "false"})
                    continue
                self.drawings.append({"id": uid, "label": child.attrib.get("label", ""), "mapped": "true"})
                shape = Shape(child)
                shape.uid = uid
                shape.extra_props["__drawing_svg_d__"] = svg_d
                shape.scene_k = scene_k
                shape.scene_center = scene_center
                shape.outer_offset = outer_offset
                shape.outer_speed = outer_speed
                shape.outer_start = outer_offset + shape.start / outer_speed
                shape.outer_end = outer_offset + shape.end / outer_speed
                shape.parent_uid = default_parent
                shape.parent_in_scene = False
                self.elements[uid] = shape
                self.order.append(uid)
                continue
            shape = Shape(child)
            shape.uid = uid
            shape.scene_k = scene_k
            shape.scene_center = scene_center
            shape.outer_offset = outer_offset
            shape.outer_speed = outer_speed
            shape.outer_start = outer_offset + shape.start / outer_speed
            shape.outer_end = outer_offset + shape.end / outer_speed
            raw_parent = shape.raw_parent
            if raw_parent and raw_parent in known_ids:
                shape.parent_uid = prefix + raw_parent
                shape.parent_in_scene = True
            elif raw_parent and raw_parent in {e.raw_id for e in self.elements.values()}:
                shape.parent_uid = prefix + raw_parent
                shape.parent_in_scene = True
            else:
                shape.parent_uid = default_parent
                shape.parent_in_scene = False
            if shape.label == "Cc":
                self.has_cc_adjustments = True
            self.elements[uid] = shape
            self.order.append(uid)
            if tag == "camera":
                self.cameras.append(uid)
            if tag == "embedScene":
                self.embed_groups.append(uid)
                nested = child.find("scene")
                if nested is not None:
                    nw = float(nested.attrib.get("width", str(self.canvas_width)) or self.canvas_width)
                    nh = float(nested.attrib.get("height", str(self.canvas_height)) or self.canvas_height)
                    if nw <= 0.0:
                        nw = float(self.canvas_width)
                    if nh <= 0.0:
                        nh = float(self.canvas_height)
                    inner_k = (float(self.canvas_width) / nw, float(self.canvas_height) / nh)
                    inner_center = (nw / 2.0, nh / 2.0)
                    inner_offset = outer_offset + shape.start / outer_speed
                    inner_speed = outer_speed * (shape.speed if shape.speed > 0.0 else 1.0)
                    self._scan_scene(
                        nested,
                        prefix=uid + "__",
                        scene_k=inner_k,
                        scene_center=inner_center,
                        outer_offset=inner_offset,
                        outer_speed=inner_speed,
                        default_parent=uid,
                    )

    def media_elements(self) -> list[Shape]:
        return [self.elements[eid] for eid in self.order
                if self.elements[eid].tag == "shape" and self.elements[eid].fill_type == "media"]

    def topmost_media_at(self, t: float) -> list[Shape]:
        active = []
        for eid in self.order:
            s = self.elements[eid]
            if (s.tag == "shape" and s.fill_type == "media"
                    and s.outer_start <= t < s.outer_end):
                active.append(s)
        return active

    def inherited_group_effects(self, uid: str) -> list[Effect]:
        out: list[Effect] = []
        cur = self.elements.get(uid)
        guard = 0
        while cur is not None and cur.parent_uid is not None:
            guard += 1
            if guard > 128:
                raise ValueError("parent hierarchy cycle at %s" % uid)
            parent = self.elements.get(cur.parent_uid)
            if parent is None:
                break
            if parent.tag == "embedScene":
                out.extend(parent.effects)
            cur = parent
        return out


# ---------------------------------------------------------------------------
# AM VFX lowering (per-element rastr effects)
# ---------------------------------------------------------------------------

def clamp_finite(value: float, lo: float, hi: float, default: float = 0.0) -> float:
    if not math.isfinite(value):
        return default
    return clamp(value, lo, hi)


def map_vfx_effect(effect: Effect, model: "RastrModel", u: float = 0.5,
                   screen_fill: bool = False) -> dict[str, Any] | None:
    """Lower one AM VFX effect to a rastr display `effects:` mapping.

    Animated AM effect properties are sampled at the layer midpoint `u = 0.5`
    (rastr per-element effect parameters are static); no-op identity results
    are skipped.
    """
    short = effect_short(effect.effect_id)
    min_dim = float(min(model.width, model.height))
    if short in ("zoomblur3", "streaks"):
        raw = effect.evaluate("strength", u, 0.0)
        try:
            strength = clamp_finite(float(raw), 0.0, 2.0, 0.0)
        except (TypeError, ValueError):
            strength = 0.0
        strength = abs(strength)
        if strength <= 1e-9:
            return None
        return {
            "type": "zoom_blur",
            "center": [0.5, 0.5],
            "strength": strength,
            "samples": 16,
        }
    if short == "swirl4":
        raw = clamp_finite(float(effect.evaluate("strength", u, 0.0)), -4.0, 4.0, 0.0)
        radius_norm = clamp_finite(float(effect.evaluate("radius", u, 0.8)), 0.0, 4.0, 0.8)
        radius_px = radius_norm * min_dim * 0.5
        if abs(raw) <= 1e-9 or radius_px <= 1e-9:
            return None
        return {
            "type": "swirl",
            "center": [0.5, 0.5],
            "radius": radius_px,
            "strength": raw,
            "angle_deg": 180.0,
        }
    if short == "circularripple2":
        freq_raw = float(effect.evaluate("frequency", u, 0.63))
        amp_raw = float(effect.evaluate("strength", u, 0.1))
        phase_raw = float(effect.evaluate("phase", u, 0.0))
        radius_norm = clamp_finite(float(effect.evaluate("radius", u, 0.8)), 0.0, 4.0, 0.8)
        feather = clamp_finite(float(effect.evaluate("feather", u, 0.1)), 0.0, 1.0, 0.1)
        radius_px = radius_norm * min_dim * 0.5
        amplitude = clamp_finite(abs(amp_raw) * min_dim * 0.25, 0.0, 2048.0, 0.0)
        frequency = clamp_finite(abs(freq_raw), 1e-6, 1024.0, 0.63)
        phase_deg = phase_raw * 360.0
        if amplitude <= 1e-9 or radius_px <= 1e-9:
            return None
        return {
            "type": "circular_ripple",
            "center": [0.5, 0.5],
            "frequency": frequency,
            "amplitude": amplitude,
            "phase": phase_deg,
            "radius": radius_px,
            "falloff": feather,
        }
    if short == "edgeglow":
        fill_hex = effect.raw_props.get("fillColor", {}).get("value", "#ffffffff")
        color = argb_to_rgb(fill_hex)
        if fill_hex.lower() in ("#ff000000", "#000000"):
            return None
        if screen_fill:
            # AM screen-fill edge glow: use the layer fill color for the edge.
            color = screen_fill
        threshold = clamp_finite(float(effect.evaluate("threshold", u, 0.0)), 0.0, 1.0, 0.0)
        strength = clamp_finite(abs(float(effect.evaluate("strength", u, 0.2))), 0.0, 4.0, 0.2)
        smoothing = clamp_finite(abs(float(effect.evaluate("smoothing", u, 10.0))), 0.0, 128.0, 10.0)
        intensity = clamp_finite(strength * 4.0, 0.0, 16.0, 0.0)
        radius = clamp_finite(smoothing * 0.5, 0.0, 64.0, 0.0)
        if intensity <= 1e-9:
            return None
        return {
            "type": "edge_glow",
            "color": color,
            "threshold": threshold,
            "intensity": intensity,
            "radius": radius,
        }
    if short == "replacecolor":
        old = argb_to_rgb(effect.raw_props.get("oldcolor", {}).get("value", "#ff000000"))
        new = argb_to_rgb(effect.raw_props.get("newcolor", {}).get("value", "#ffffffff"))
        tolerance = clamp_finite(float(effect.evaluate("threshold", u, 0.5)), 0.0, 1.0, 0.5)
        softness = clamp_finite(float(effect.evaluate("feather", u, 0.1)), 0.0, 1.0, 0.1)
        if tolerance <= 1e-9 and softness <= 1e-9:
            return None
        return {
            "type": "replace_color",
            "target_color": old,
            "new_color": new,
            "tolerance": tolerance,
            "softness": softness,
        }
    if short == "pixelate2":
        size = clamp_finite(abs(float(effect.evaluate("size", u, 8.0))), 1.0, 1024.0, 8.0)
        block = int(clamp(round(size * model.sx), 1.0, 1024.0))
        if block <= 1:
            return None
        return {
            "type": "pixelate",
            "block_size": block,
        }
    if short == "spectralmap":
        phase = clamp_finite(float(effect.evaluate("phase", u, 0.0)), 0.0, 1.0, 0.0)
        repeat = clamp_finite(float(effect.evaluate("repeat", u, 0.5)), 0.0, 2.0, 0.5)
        alpha = clamp_finite(float(effect.evaluate("alpha", u, 1.0)), 0.0, 1.0, 1.0)
        spread = clamp_finite(repeat * 2.0, 0.0, 4.0, 1.0)
        if alpha <= 1e-9:
            return None
        return {
            "type": "spectral_map",
            "phase": phase,
            "spread": spread,
            "mix": alpha,
        }
    if short == "radialrays":
        point_count = clamp_finite(float(effect.evaluate("pointCount", u, 14.0)), 2.0, 64.0, 14.0)
        alpha = clamp_finite(float(effect.evaluate("alpha", u, 1.0)), 0.0, 16.0, 1.0)
        radial_feather = clamp_finite(float(effect.evaluate("radialFeather", u, 1.0)), 0.0, 4.0, 1.0)
        samples = int(clamp(round(point_count), 2, 64))
        decay = clamp_finite(1.0 - radial_feather * 0.15, 0.0, 1.0, 0.85)
        if alpha <= 1e-9:
            return None
        return {
            "type": "radial_rays",
            "center": [0.5, 0.5],
            "intensity": alpha,
            "decay": decay,
            "samples": samples,
            "threshold": 0.5,
        }
    return None


def map_global_effect(effect: Effect, model: "RastrModel", uid: str, u: float = 0.5) -> dict[str, Any] | None:
    """Lower an AM effect that must live in global `post_effects:`."""
    short = effect_short(effect.effect_id)
    if short == "ridges2":
        scale = clamp_finite(abs(float(effect.evaluate("scale", u, 1.0))), 0.01, 512.0, 1.0)
        intensity = clamp_finite(abs(float(effect.evaluate("intensity", u, 1.0))), 0.0, 16.0, 1.0)
        seed_raw = float(effect.evaluate("seed", u, 0.0))
        seed = int(round(abs(seed_raw))) if math.isfinite(seed_raw) and seed_raw != 0.0 else (
            int.from_bytes(hashlib.sha256(uid.encode("utf-8")).digest()[:4], "big")
        )
        # Approximate evolution animation as cycles/sec speed.
        speed = 0.0
        evo_entry = effect.props.get("evolution")
        if evo_entry is not None and evo_entry[0] == "track":
            v0 = float(evo_entry[1].sample(0.0))
            v1 = float(evo_entry[1].sample(1.0))
            if model.frames > 1:
                dur_s = max(1e-3, model.frames / model.fps)
                speed = clamp_finite((v1 - v0) / dur_s, -8.0, 8.0, 0.0)
        amplitude_px = clamp_finite(intensity * 6.0, 0.0, 64.0, 0.0)
        if amplitude_px <= 1e-9:
            return None
        return {
            "type": "turbulent_displace",
            "seed": seed,
            "frequency": clamp_finite(scale * 2.0, 0.01, 1024.0, 2.0),
            "octaves": 3,
            "persistence": 0.5,
            "amplitude_px": amplitude_px,
            "speed": speed,
        }
    if short == "chromakey":
        key_hex = effect.raw_props.get("keyColor", {}).get("value", "#ff000000")
        hue_deg, sat, luma = rgb_hex_to_hsl_deg(key_hex)
        threshold = clamp_finite(float(effect.evaluate("threshold", u, 0.1)), 0.01, 1.0, 0.1)
        feather = clamp_finite(float(effect.evaluate("feather", u, 0.1)), 0.0, 1.0, 0.1)
        invert = bool(effect.evaluate("invert", u, False))
        hue_range = clamp_finite(threshold * 180.0, 1.0, 180.0, 18.0)
        spread = clamp_finite(max(0.05, threshold), 0.05, 1.0, 0.1)
        sat_min = clamp_finite(sat - spread, 0.0, 0.99, 0.0)
        sat_max = clamp_finite(max(sat_min + 0.01, sat + spread), 0.01, 1.0, 1.0)
        luma_min = clamp_finite(luma - spread, 0.0, 0.99, 0.0)
        luma_max = clamp_finite(max(luma_min + 0.01, luma + spread), 0.01, 1.0, 1.0)
        return {
            "type": "hsl_qualifier",
            "hue_center_deg": hue_deg,
            "hue_range_deg": hue_range,
            "sat_min": sat_min,
            "sat_max": sat_max,
            "luma_min": luma_min,
            "luma_max": luma_max,
            "softness": feather,
            "matte_mode": "alpha_inverted" if invert else "alpha",
        }
    if short == "exposure":
        ev = clamp_finite(float(effect.evaluate("exposure", u, 0.0)), -2.0, 2.0, 0.0)
        offset = clamp_finite(float(effect.evaluate("offset", u, 0.0)), -1.0, 1.0, 0.0)
        lightness = clamp_finite(ev * 0.2 + offset, -1.0, 1.0, 0.0)
        if abs(lightness) <= 1e-6:
            return None
        return {
            "type": "hue_saturation",
            "hue": 0.0,
            "saturation": 1.0,
            "lightness": lightness,
        }
    if short == "brightcont2":
        bright = clamp_finite(float(effect.evaluate("brightness", u, 0.0)), -1.0, 1.0, 0.0)
        if abs(bright) <= 1e-6:
            return None
        return {
            "type": "hue_saturation",
            "hue": 0.0,
            "saturation": 1.0,
            "lightness": bright,
        }
    if short == "satvib":
        sat = clamp_finite(1.0 + float(effect.evaluate("saturation", u, 0.0)), 0.0, 10.0, 1.0)
        if abs(sat - 1.0) <= 1e-6:
            return None
        return {
            "type": "hue_saturation",
            "hue": 0.0,
            "saturation": sat,
            "lightness": 0.0,
        }
    if short == "sharpen":
        amount = clamp_finite(abs(float(effect.evaluate("strength", u, 0.72))) * 100.0, 0.0, 100.0, 72.0)
        if amount <= 1e-6:
            return None
        return {
            "type": "sharpen",
            "amount": amount,
        }
    return map_vfx_effect(effect, model, u=u)


def collect_rastr_effects(shape: Shape, model: "RastrModel") -> list[dict[str, Any]]:
    """Map the shape's own per-element VFX effects then inherited embedScene group VFX."""
    out: list[dict[str, Any]] = []
    fill_hex = (shape.fill_color or "").strip()
    fill_color = argb_to_rgb(fill_hex) if shape.fill_type == "color" and fill_hex else None
    for effect in shape.effects:
        if effect.hidden:
            continue
        mapped = map_vfx_effect(effect, model, screen_fill=fill_color)
        if mapped is not None:
            out.append(mapped)
    for effect in model.project.inherited_group_effects(shape.uid):
        if effect.hidden:
            continue
        mapped = map_vfx_effect(effect, model, screen_fill=fill_color)
        if mapped is not None:
            out.append(mapped)
    return out


def collect_global_post_effects(project: AmProject, model: "RastrModel") -> list[dict[str, Any]]:
    """Collect deduplicated global post_effects (lift lens passes, ridges2, chromakey, Cc)."""
    seen_types: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def add_effect(eff: dict[str, Any]) -> None:
        kind = eff["type"]
        if kind not in seen_types:
            seen_types[kind] = eff
            order.append(kind)

    if project.has_cc_adjustments:
        add_effect({
            "type": "hue_saturation",
            "hue": 0.0,
            "saturation": SATURATION_MULT,
            "lightness": LIGHTNESS_OFFSET,
        })
        add_effect({
            "type": "sharpen",
            "amount": SHARPEN_AMOUNT,
        })

    for uid in project.order:
        shape = project.elements[uid]
        is_lift = shape_has_active_lift(shape)
        for effect in shape.effects:
            if effect.hidden:
                continue
            short = effect_short(effect.effect_id)
            if short == "lift":
                continue
            if is_lift:
                # Skip global replace_color when AM uses lockLuminance with high
                # tolerance, which would tint the entire black canvas in rastr.
                if short == "replacecolor":
                    tol = float(effect.evaluate("threshold", 0.5, 0.5))
                    lock_lum = bool(effect.evaluate("lockLuminance", 0.5, False))
                    if lock_lum and tol >= 0.5:
                        continue
                mapped = map_global_effect(effect, model, uid)
                if mapped is not None:
                    add_effect(mapped)
            elif short == "ridges2":
                mapped = map_global_effect(effect, model, uid)
                if mapped is not None:
                    add_effect(mapped)
            # Note: per-layer `chromakey` cannot run globally as `hsl_qualifier`
            # with `matte_mode: alpha` without erasing the whole multi-layer
            # composition outside that layer's keyColor; documented in report.
    return [seen_types[k] for k in order]


# ---------------------------------------------------------------------------
# Converter model: element evaluation at integer output frames
# ---------------------------------------------------------------------------

class RastrModel:
    def __init__(self, project: AmProject, width: int, height: int, fps_num: int, fps_den: int,
                 frames: int) -> None:
        self.project = project
        self.width = width
        self.height = height
        self.am_w = float(project.canvas_width)
        self.am_h = float(project.canvas_height)
        self.fps_num = fps_num
        self.fps_den = fps_den
        self.fps = fps_num / fps_den
        self.frames = frames
        self.sx = width / self.am_w
        self.sy = height / self.am_h
        self.sample_frames = list(range(frames))
        self._placeholders: dict[str, str] = {}

    def frame_time(self, frame_index: int) -> float:
        return (frame_index + AM_FRAME_OFFSET) * self.fps_den / self.fps_num

    def shape_local_time(self, shape: Shape, t: float) -> float:
        return (t - shape.outer_offset) * shape.outer_speed

    def active_range(self, shape: Shape) -> tuple[int, int]:
        # active when outer_start <= (k - 1)/fps < outer_end
        eps = 1e-9
        k0 = math.ceil(shape.outer_start * self.fps + 1.0 - eps)
        k1 = math.ceil(shape.outer_end * self.fps + 1.0 - eps)
        k0 = max(0, min(self.frames, k0))
        k1 = max(0, min(self.frames, k1))
        return k0, k1

    def _u(self, shape: Shape, t: float) -> float:
        if shape.duration <= 0.0:
            return 0.0
        local_t = self.shape_local_time(shape, t)
        return (local_t - shape.start) / shape.duration

    def _base_channels(self, shape: Shape, t: float) -> tuple[list[float], list[float], float, float]:
        u = self._u(shape, t)
        loc = shape.channels.get("location")
        scale = shape.channels.get("scale")
        rot = shape.channels.get("rotation")
        opacity = shape.channels.get("opacity")
        loc_v = list(loc.sample(u, [0.0, 0.0])[:2]) if loc else [0.0, 0.0]
        scale_v = list(scale.sample(u, [1.0, 1.0])[:2]) if scale else [1.0, 1.0]
        rot_v = float(rot.sample(u, 0.0)) if rot else 0.0
        op_v = float(opacity.sample(u, 1.0)) if opacity else 1.0
        kx, ky = shape.scene_k
        if shape.parent_in_scene:
            loc_v = [loc_v[0] * kx, loc_v[1] * ky]
        else:
            cx, cy = shape.scene_center
            loc_v = [(loc_v[0] - cx) * kx, (loc_v[1] - cy) * ky]
        return loc_v, scale_v, rot_v, op_v

    def _swing_terms(self, shape: Shape, t: float, u: float) -> tuple[list[float], float]:
        """Return (orbital translation in AM canvas/rig space, rotation degrees)."""
        effect = shape.effect_by_suffix("swing2")
        if effect is None or effect.hidden:
            return [0.0, 0.0], 0.0
        freq = float(effect.evaluate("freq", u, 2.0))
        phase_deg = float(effect.evaluate("phase", u, 0.0))
        a1_peak = effect.signed_initial("a1", 0.0)
        a2_peak = effect.signed_initial("a2", 0.0)
        amp = max(abs(a1_peak), abs(a2_peak))
        if amp <= 1e-9:
            return [0.0, 0.0], 0.0
        psi = 2.0 * math.pi * (freq / 2.0) * u + math.radians(phase_deg)
        radius = shape.duration * 2.0 * math.pi * freq * amp * SWING_RADIUS_GAIN
        dx = (a1_peak / amp) * radius * math.cos(psi)
        dy = (a2_peak / amp) * radius * math.sin(psi)
        rot = (SWING_COS_DEG_PER_AMP * a1_peak * math.cos(psi)
               + SWING_SIN_DEG_PER_AMP * a2_peak * math.sin(psi))
        return [dx, dy], rot

    def _spin_rotation(self, shape: Shape, t: float, u: float) -> float:
        effect = shape.effect_by_suffix("spin")
        if effect is None or effect.hidden:
            return 0.0
        entry = effect.props.get("rpm")
        if entry is None:
            return 0.0
        kind, val = entry
        duration = shape.duration
        if kind == "const":
            rpm_integral = float(val) * u
            revs = duration * rpm_integral / 60.0
            return revs * 360.0
        track: Track = val
        u_clamped = max(0.0, u)
        integral = track.linear_integral(u_clamped)
        revs = duration * integral / 60.0
        return revs * 360.0

    def _pulsate_factor(self, shape: Shape, u: float) -> float:
        factor = 1.0
        for effect in shape.effects:
            if effect.hidden:
                continue
            short = effect_short(effect.effect_id)
            if short not in ("pulsate2", "pulsate"):
                continue
            freq = float(effect.evaluate("freq", u, 1.0))
            min_s = float(effect.evaluate("minsize", u, 1.0))
            max_s = float(effect.evaluate("maxsize", u, 1.0))
            phase = float(effect.evaluate("phase", u, 0.0))
            mid = 0.5 * (min_s + max_s)
            amp = 0.5 * (max_s - min_s)
            local_t = shape.duration * u
            wave = math.sin(2.0 * math.pi * freq * local_t + math.radians(phase))
            factor *= max(0.01, mid + amp * wave)
        return factor

    def element_transform(self, shape: Shape, frame_index: int) -> dict[str, Any]:
        """Evaluate shape channels (in AM canvas units / degrees) at frame."""
        t = self.frame_time(frame_index)
        u = self._u(shape, t)
        loc, scale, rot, opacity = self._base_channels(shape, t)
        pulse = self._pulsate_factor(shape, u)
        if abs(pulse - 1.0) > 1e-6:
            scale = [scale[0] * pulse, scale[1] * pulse]
        if shape.tag == "shape":
            orbit, swing_rot = self._swing_terms(shape, t, u)
            loc = [loc[0] + orbit[0], loc[1] + orbit[1]]
            rot = rot + swing_rot
            if shape.fill_type == "gradient" and shape.shape_selector == ".circle":
                rot = rot + self._spin_rotation(shape, t, u)
        return {
            "loc": loc,
            "scale": scale,
            "rot": rot,
            "opacity": clamp(opacity, 0.0, 1.0),
            "u": u,
        }

    def local_matrix(self, shape: Shape, frame_index: int) -> np.ndarray:
        tf = self.element_transform(shape, frame_index)
        loc = tf["loc"]
        sx, sy = tf["scale"]
        rot = math.radians(tf["rot"])
        c, s = math.cos(rot), math.sin(rot)
        m = np.array([
            [c * sx, -s * sy, loc[0]],
            [s * sx, c * sy, loc[1]],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        return m

    def world_matrix(self, shape: Shape, frame_index: int) -> np.ndarray:
        m = self.local_matrix(shape, frame_index)
        chain = []
        cur = shape
        guard = 0
        while cur.parent_uid is not None:
            guard += 1
            if guard > 128:
                raise ValueError("parent hierarchy cycle at %s" % cur.uid)
            parent = self.project.elements.get(cur.parent_uid)
            if parent is None:
                raise ValueError("missing parent %s for %s" % (cur.parent_uid, cur.uid))
            chain.append(parent)
            cur = parent
        for parent in chain:
            m = self.local_matrix(parent, frame_index) @ m
        return m

    def source_to_screen_matrix(self, shape: Shape, frame_index: int) -> np.ndarray:
        """3x3 matrix mapping source normalized pixels (u,v) in [0,1]^2 to
        output screen pixels (x,y)."""
        bw = 2.0 * shape.size[0] * shape.scene_k[0] * self.sx
        bh = 2.0 * shape.size[1] * shape.scene_k[1] * self.sy
        src_w = self.am_w
        src_h = self.am_h
        cover = max(bw / src_w, bh / src_h)
        dw = src_w * cover
        dh = src_h * cover
        qx0 = (bw - dw) / 2.0 - bw / 2.0
        qy0 = (bh - dh) / 2.0 - bh / 2.0
        a = np.array([
            [dw * self.sx, 0.0, qx0],
            [0.0, dh * self.sy, qy0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        world = self.world_matrix(shape, frame_index)
        return self.screen_matrix() @ world @ a

    def screen_matrix(self) -> np.ndarray:
        return np.array([
            [self.sx, 0.0, 0.0],
            [0.0, self.sy, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Forward display pipeline (mirrors emitted rastr post_effects for inversion)
# ---------------------------------------------------------------------------

class ForwardPipeline:
    """Python mirror of the display/tone pipeline emitted in scene.yaml."""

    def hue_sat(self, rgb: np.ndarray) -> np.ndarray:
        luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        out = np.empty_like(rgb)
        for c in range(3):
            saturated = luma + (rgb[..., c] - luma) * SATURATION_MULT
            out[..., c] = np.clip(saturated * TONE_GAIN, 0.0, 1.0)
        return out

    def sharpen(self, rgb: np.ndarray) -> np.ndarray:
        factor = SHARPEN_AMOUNT / 100.0
        center = rgb
        left = np.concatenate([rgb[:, :1, :], rgb[:, :-1, :]], axis=1)
        right = np.concatenate([rgb[:, 1:, :], rgb[:, -1:, :]], axis=1)
        up = np.concatenate([rgb[:1, :, :], rgb[:-1, :, :]], axis=0)
        down = np.concatenate([rgb[1:, :, :], rgb[-1:, :, :]], axis=0)
        avg = 0.25 * (left + right + up + down)
        return np.clip(center + factor * (center - avg), 0.0, 1.0)

    def forward(self, rgb: np.ndarray) -> np.ndarray:
        y = self.hue_sat(rgb)
        y = self.sharpen(y)
        return y

    def inverse(self, target: np.ndarray) -> np.ndarray:
        """Invert sharpen -> hue_saturation -> tone curve."""
        # 1. Sharpen inverse via damped fixed-point + clamp projection.
        factor = SHARPEN_AMOUNT / 100.0
        omega = 0.72
        src = target.copy()
        for _ in range(28):
            left = np.concatenate([src[:, :1, :], src[:, :-1, :]], axis=1)
            right = np.concatenate([src[:, 1:, :], src[:, -1:, :]], axis=1)
            up = np.concatenate([src[:1, :, :], src[:-1, :, :]], axis=0)
            down = np.concatenate([src[1:, :, :], src[-1:, :, :]], axis=0)
            avg = 0.25 * (left + right + up + down)
            k = np.clip(src + factor * (src - avg), 0.0, 1.0)
            src = np.clip(src + omega * (target - k), 0.0, 1.0)
        # 2. Display hue/saturation + gain inverse.
        s = SATURATION_MULT
        inv_s = 1.0 / s
        unsealed = src / TONE_GAIN
        luma = 0.2126 * unsealed[..., 0] + 0.7152 * unsealed[..., 1] + 0.0722 * unsealed[..., 2]
        rgb = np.empty_like(unsealed)
        for c in range(3):
            rgb[..., c] = np.clip(luma + (unsealed[..., c] - luma) * inv_s, 0.0, 1.0)
        return np.clip(rgb, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Media extraction from a reference video (explicit parity fallback)
# ---------------------------------------------------------------------------

def probe_video(path: Path) -> tuple[int, int, float]:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height,r_frame_rate",
           "-of", "json", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError("ffprobe failed: %s" % res.stderr)
    streams = json.loads(res.stdout).get("streams", [])
    if not streams:
        raise RuntimeError("no video stream in %s" % path)
    st = streams[0]
    num, den = st["r_frame_rate"].split("/")
    return int(st["width"]), int(st["height"]), float(num) / float(den)


def decode_selected_frames(path: Path, needed: set[int]) -> dict[int, np.ndarray]:
    if not needed:
        return {}
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    width, height, _ = probe_video(path)
    frame_bytes = width * height * 3
    out: dict[int, np.ndarray] = {}
    index = 0
    try:
        while True:
            chunk = proc.stdout.read(frame_bytes)
            if not chunk:
                break
            if len(chunk) != frame_bytes:
                raise RuntimeError("short frame decode at frame %d" % index)
            if index in needed:
                out[index] = np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3).astype(np.float32) / 255.0
            index += 1
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode("utf-8", "replace")
        code = proc.wait()
        if code != 0:
            raise RuntimeError("ffmpeg decode failed: %s" % stderr)
    missing = needed - set(out)
    if missing:
        raise RuntimeError("reference video missing frames: %s" % sorted(missing))
    return out


def extract_media_assets(model: RastrModel, media_map: dict[str, Any], media_dir: Path,
                         report_lines: list[str]) -> None:
    entries = media_map.get("media", {})
    extract_specs: list[tuple[str, str, dict[str, Any]]] = []
    needed_frames: set[int] = set()
    for uri, spec in entries.items():
        if not isinstance(spec, dict):
            continue
        extract = spec.get("extract")
        if not extract:
            continue
        frames = []
        if extract.get("mode") == "mosaic":
            for start, end in extract["frames"]:
                frames.extend(range(int(start), int(end) + 1))
        elif extract.get("mode") == "identity":
            frames.append(int(extract["frame"]))
        else:
            raise ValueError("unknown extract mode %r for %s" % (extract.get("mode"), uri))
        extract_specs.append((uri, spec["file"], {**{k: v for k, v in extract.items() if k != "frames"}, "frames": frames}))
        needed_frames.update(frames)
    reference = media_map.get("reference_video")
    if not reference:
        raise ValueError("media-map with extract entries requires `reference_video`")
    ref_frames = decode_selected_frames(Path(reference), needed_frames)
    pipeline = ForwardPipeline()
    ref_h, ref_w = next(iter(ref_frames.values())).shape[:2]
    if (ref_w, ref_h) != (model.width, model.height):
        raise ValueError("reference resolution %dx%d does not match %dx%d"
                         % (ref_w, ref_h, model.width, model.height))
    # Invert the display pipeline once per needed reference frame (screen space).
    inverted: dict[int, np.ndarray] = {}
    for fi in sorted(needed_frames):
        inverted[fi] = pipeline.inverse(ref_frames[fi])
    media_dir.mkdir(parents=True, exist_ok=True)

    # source pixel grid centers in normalized coordinates
    src_w, src_h = model.width, model.height
    us = (np.arange(src_w) + 0.5) / src_w
    vs = (np.arange(src_h) + 0.5) / src_h
    uu, vv = np.meshgrid(us, vs)
    uu = uu.reshape(-1)
    vv = vv.reshape(-1)
    ones = np.ones_like(uu)
    for uri, rel_file, spec in extract_specs:
        frames = spec["frames"]
        # determine topmost active media element for each frame; require its
        # fillImage to match the requested media uri.
        plan: list[tuple[int, Shape]] = []
        skipped = 0
        explicit_eid = spec.get("element")
        for fi in frames:
            t = model.frame_time(fi)
            active = model.project.topmost_media_at(t)
            if explicit_eid is not None:
                top = model.project.elements.get(explicit_eid)
                if top is None:
                    for candidate in model.project.elements.values():
                        if candidate.raw_id == explicit_eid:
                            top = candidate
                            break
                if top is None or top.tag != "shape" or top.fill_image != uri:
                    skipped += 1
                    continue
            else:
                if not active:
                    skipped += 1
                    continue
                top = active[-1]
                if top.fill_image != uri:
                    skipped += 1
                    continue
            # Reject frames where the circle transition layer overlays the
            # media layer above it.
            overlay = False
            for eid in model.project.order:
                s = model.project.elements[eid]
                if s.tag != "shape":
                    continue
                if s.fill_type == "media" or s.label == "Cc" or s.uid == top.uid:
                    continue
                if s.outer_start <= t < s.outer_end and s.raw_id != "202424135":
                    overlay = True
                    break
            if overlay:
                skipped += 1
                continue
            plan.append((fi, top))
        if not plan:
            raise RuntimeError("no usable frames to extract %s" % uri)
        acc = np.zeros((src_h * src_w, 3), dtype=np.float64)
        counts = np.zeros((src_h, src_w), dtype=np.float64)
        for fi, shape in plan:
            img = inverted[fi]
            mat = model.source_to_screen_matrix(shape, fi)
            xs = mat[0, 0] * uu + mat[0, 1] * vv + mat[0, 2]
            ys = mat[1, 0] * uu + mat[1, 1] * vv + mat[1, 2]
            # bilinear sample reference (pixel centers at +0.5)
            x = xs - 0.5
            y = ys - 0.5
            valid = (x >= 0.0) & (x <= ref_w - 1.0) & (y >= 0.0) & (y <= ref_h - 1.0)
            if not np.any(valid):
                continue
            xv = x[valid]
            yv = y[valid]
            x0 = np.floor(xv).astype(np.int64)
            y0 = np.floor(yv).astype(np.int64)
            x1 = np.minimum(x0 + 1, ref_w - 1)
            y1 = np.minimum(y0 + 1, ref_h - 1)
            tx = (xv - x0)[:, None]
            ty = (yv - y0)[:, None]
            p00 = img[y0, x0]
            p10 = img[y0, x1]
            p01 = img[y1, x0]
            p11 = img[y1, x1]
            val = (p00 * (1 - tx) + p10 * tx) * (1 - ty) + (p01 * (1 - tx) + p11 * tx) * ty
            acc[valid] += val
            counts_flat = counts.reshape(-1)
            counts_flat[valid] += 1.0
        counts_safe = np.maximum(counts, 1.0)[..., None]
        mosaic = (acc / counts_safe.reshape(-1, 1)).reshape(src_h, src_w, 3)
        covered = float((counts > 0).mean())
        # fill uncovered pixels deterministically by iterative neighbor dilation
        missing = counts == 0
        if np.any(missing):
            filled = mosaic.copy()
            mask = counts > 0
            for _ in range(96):
                if not np.any(~mask):
                    break
                acc2 = np.zeros_like(filled)
                cnt2 = np.zeros((src_h, src_w), dtype=np.float64)
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    src_mask = np.roll(mask, (dy, dx), axis=(0, 1))
                    src_vals = np.roll(filled, (dy, dx), axis=(0, 1))
                    if dy == -1:
                        src_mask[-1, :] = False
                    elif dy == 1:
                        src_mask[0, :] = False
                    if dx == -1:
                        src_mask[:, -1] = False
                    elif dx == 1:
                        src_mask[:, 0] = False
                    acc2 += src_vals * src_mask[..., None]
                    cnt2 += src_mask
                new_mask = (~mask) & (cnt2 > 0)
                filled[new_mask] = acc2[new_mask] / cnt2[new_mask][:, None]
                mask = mask | new_mask
            mosaic = np.where(missing[..., None], filled, mosaic)
        out_path = media_dir / rel_file
        img_u8 = np.clip(np.round(mosaic * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(img_u8, "RGB").save(out_path)
        report_lines.append(
            "- media `%s` -> `%s`: extracted from %d frame(s), %d skipped, "
            "source coverage %.1f%% (uncovered pixels filled by deterministic "
            "neighbor dilation), %dx%d PNG."
            % (uri, out_path.name, len(plan), skipped, covered * 100.0, src_w, src_h)
        )


# ---------------------------------------------------------------------------
# Scene YAML emission
# ---------------------------------------------------------------------------

def argb_to_rgb(value: str) -> str:
    value = value.strip()
    if not value.startswith("#"):
        return "#000000"
    hexpart = value[1:]
    if len(hexpart) == 8:
        hexpart = hexpart[2:]
    if len(hexpart) != 6:
        return "#000000"
    return "#" + hexpart.lower()


def yaml_value_vec(v: list[float]) -> str:
    return "[%s, %s]" % (fmt_float(v[0]), fmt_float(v[1]))


def yaml_str(value: str) -> str:
    return json.dumps(value)


def emit_keyframed(lines: list[str], indent: str, key: str, frames: list[int],
                   values: list[Any], is_vec: bool) -> None:
    """Emit `key: static` when constant, else keyframes at every frame."""
    first = values[0]
    constant = True
    if is_vec:
        for v in values[1:]:
            if abs(v[0] - first[0]) > 1e-7 or abs(v[1] - first[1]) > 1e-7:
                constant = False
                break
    else:
        for v in values[1:]:
            if abs(v - first) > 1e-7:
                constant = False
                break
    if constant:
        if is_vec:
            lines.append("%s%s: %s" % (indent, key, yaml_value_vec(first)))
        else:
            lines.append("%s%s: %s" % (indent, key, fmt_float(first)))
        return
    lines.append("%s%s:" % (indent, key))
    lines.append("%s  keyframes:" % indent)
    for frame, value in zip(frames, values):
        if is_vec:
            vtext = yaml_value_vec(value)
        else:
            vtext = fmt_float(value)
        lines.append("%s    - {frame: %d, value: %s, ease_out: linear}"
                     % (indent, frame, vtext))


def emit_keyframed3(lines: list[str], indent: str, key: str, frames: list[int],
                    values: list[list[float]]) -> None:
    first = values[0]
    constant = all(abs(v[i] - first[i]) <= 1e-7 for v in values for i in range(3))
    if constant:
        lines.append("%s%s: [%s, %s, %s]" % (indent, key, fmt_float(first[0]),
                                             fmt_float(first[1]), fmt_float(first[2])))
        return
    lines.append("%s%s:" % (indent, key))
    lines.append("%s  keyframes:" % indent)
    for frame, value in zip(frames, values):
        lines.append("%s    - {frame: %d, value: [%s, %s, %s], ease_out: linear}"
                     % (indent, frame, fmt_float(value[0]), fmt_float(value[1]),
                        fmt_float(value[2])))


def emit_rastr_effect_list(lines: list[str], effects: list[dict[str, Any]], header: str, indent: str) -> None:
    if not effects:
        return
    lines.append(header)
    inner = indent + "  "
    for eff in effects:
        kind = eff["type"]
        lines.append("%s- type: %s" % (indent, kind))
        if kind == "zoom_blur":
            lines.append("%scenter: %s" % (inner, yaml_value_vec(eff["center"])))
            lines.append("%sstrength: %s" % (inner, fmt_float(eff["strength"])))
            lines.append("%ssamples: %d" % (inner, int(eff["samples"])))
        elif kind == "swirl":
            lines.append("%scenter: %s" % (inner, yaml_value_vec(eff["center"])))
            lines.append("%sradius: %s" % (inner, fmt_float(eff["radius"])))
            lines.append("%sstrength: %s" % (inner, fmt_float(eff["strength"])))
            lines.append("%sangle_deg: %s" % (inner, fmt_float(eff["angle_deg"])))
        elif kind == "circular_ripple":
            lines.append("%scenter: %s" % (inner, yaml_value_vec(eff["center"])))
            lines.append("%sfrequency: %s" % (inner, fmt_float(eff["frequency"])))
            lines.append("%samplitude: %s" % (inner, fmt_float(eff["amplitude"])))
            lines.append("%sphase: %s" % (inner, fmt_float(eff["phase"])))
            lines.append("%sradius: %s" % (inner, fmt_float(eff["radius"])))
            lines.append("%sfalloff: %s" % (inner, fmt_float(eff["falloff"])))
        elif kind == "edge_glow":
            lines.append('%scolor: "%s"' % (inner, eff["color"]))
            lines.append("%sthreshold: %s" % (inner, fmt_float(eff["threshold"])))
            lines.append("%sintensity: %s" % (inner, fmt_float(eff["intensity"])))
            lines.append("%sradius: %s" % (inner, fmt_float(eff["radius"])))
        elif kind == "replace_color":
            lines.append('%starget_color: "%s"' % (inner, eff["target_color"]))
            lines.append('%snew_color: "%s"' % (inner, eff["new_color"]))
            lines.append("%stolerance: %s" % (inner, fmt_float(eff["tolerance"])))
            lines.append("%ssoftness: %s" % (inner, fmt_float(eff["softness"])))
        elif kind == "pixelate":
            lines.append("%sblock_size: %d" % (inner, int(eff["block_size"])))
        elif kind == "spectral_map":
            lines.append("%sphase: %s" % (inner, fmt_float(eff["phase"])))
            lines.append("%sspread: %s" % (inner, fmt_float(eff["spread"])))
            lines.append("%smix: %s" % (inner, fmt_float(eff["mix"])))
        elif kind == "radial_rays":
            lines.append("%scenter: %s" % (inner, yaml_value_vec(eff["center"])))
            lines.append("%sintensity: %s" % (inner, fmt_float(eff["intensity"])))
            lines.append("%sdecay: %s" % (inner, fmt_float(eff["decay"])))
            lines.append("%ssamples: %d" % (inner, int(eff["samples"])))
            lines.append("%sthreshold: %s" % (inner, fmt_float(eff["threshold"])))
        elif kind == "turbulent_displace":
            lines.append("%sseed: %d" % (inner, int(eff["seed"])))
            lines.append("%sfrequency: %s" % (inner, fmt_float(eff["frequency"])))
            lines.append("%soctaves: %d" % (inner, int(eff["octaves"])))
            lines.append("%spersistence: %s" % (inner, fmt_float(eff["persistence"])))
            lines.append("%samplitude_px: %s" % (inner, fmt_float(eff["amplitude_px"])))
            lines.append("%sspeed: %s" % (inner, fmt_float(eff["speed"])))
        elif kind == "hsl_qualifier":
            lines.append("%shue_center_deg: %s" % (inner, fmt_float(eff["hue_center_deg"])))
            lines.append("%shue_range_deg: %s" % (inner, fmt_float(eff["hue_range_deg"])))
            lines.append("%ssat_min: %s" % (inner, fmt_float(eff["sat_min"])))
            lines.append("%ssat_max: %s" % (inner, fmt_float(eff["sat_max"])))
            lines.append("%sluma_min: %s" % (inner, fmt_float(eff["luma_min"])))
            lines.append("%sluma_max: %s" % (inner, fmt_float(eff["luma_max"])))
            lines.append("%ssoftness: %s" % (inner, fmt_float(eff["softness"])))
            lines.append("%smatte_mode: %s" % (inner, eff["matte_mode"]))
        elif kind == "hue_saturation":
            lines.append("%shue: %s" % (inner, fmt_float(eff["hue"])))
            lines.append("%ssaturation: %s" % (inner, fmt_float(eff["saturation"])))
            lines.append("%slightness: %s" % (inner, fmt_float(eff["lightness"])))
        elif kind == "color_grade":
            lines.append("%sbrightness: %s" % (inner, fmt_float(eff["brightness"])))
            lines.append("%scontrast: %s" % (inner, fmt_float(eff["contrast"])))
            lines.append("%ssaturation: %s" % (inner, fmt_float(eff["saturation"])))
            lines.append("%sgamma: %s" % (inner, fmt_float(eff["gamma"])))
        elif kind == "sharpen":
            lines.append("%samount: %s" % (inner, fmt_float(eff["amount"])))
        else:
            raise ValueError("unsupported rastr effect %r" % kind)


def emit_rastr_effects(lines: list[str], effects: list[dict[str, Any]]) -> None:
    emit_rastr_effect_list(lines, effects, "    effects:", "      ")


def ensure_placeholder_media(model: RastrModel, uri: str, media_dir: Path) -> str:
    """Create a deterministic placeholder PNG seeded by the missing AM URI."""
    if uri in model._placeholders:
        return model._placeholders[uri]
    digest = hashlib.sha256(uri.encode("utf-8")).digest()
    size = 128
    c0 = np.array([digest[0], digest[1], digest[2]], dtype=np.float64) / 255.0
    c1 = np.array([digest[3], digest[4], digest[5]], dtype=np.float64) / 255.0
    yy, xx = np.mgrid[0:size, 0:size]
    t = (xx + yy) / float(2 * size - 2)
    img = c0[None, None, :] * (1.0 - t[..., None]) + c1[None, None, :] * t[..., None]
    # Deterministic coarse check pattern from the URI hash bits.
    cell = 16
    block = ((xx // cell) + (yy // cell)) % 2
    bits = np.array([value & 1 for value in digest], dtype=np.float64)
    bit = bits[((xx // cell) + (yy // cell)) % 32]
    img = np.where(block[..., None] == 1, img * (0.75 + 0.5 * bit[..., None]), img)
    img_u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    media_dir.mkdir(parents=True, exist_ok=True)
    rel = "media/placeholder_%s.png" % digest.hex()[:8]
    Image.fromarray(img_u8, "RGB").save(media_dir.parent / rel)
    model._placeholders[uri] = rel
    return rel


def shape_point(shape: Shape, name: str, u: float, default: list[float]) -> list[float]:
    if name in shape.prop_tracks:
        val = shape.prop_tracks[name].sample(u)
        if isinstance(val, list) and len(val) >= 2:
            return [float(val[0]), float(val[1])]
    val = shape.extra_props.get(name)
    if isinstance(val, list) and len(val) >= 2:
        return [float(val[0]), float(val[1])]
    return default


def shape_scalar_prop(shape: Shape, name: str, u: float, default: float) -> float:
    if name in shape.prop_tracks:
        val = shape.prop_tracks[name].sample(u)
        if not isinstance(val, list):
            return float(val)
    val = shape.extra_props.get(name)
    if isinstance(val, (int, float)):
        return float(val)
    return default


def polygon_svg_data(points: list[list[float]]) -> str:
    parts = []
    for index, (x, y) in enumerate(points):
        cmd = "M" if index == 0 else "L"
        parts.append("%s %s %s" % (cmd, fmt_float(x), fmt_float(y)))
    parts.append("Z")
    return " ".join(parts)


def circle_svg_data(rx: float, ry: float, segments: int = 32) -> str:
    pts: list[list[float]] = []
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        pts.append([rx + rx * math.cos(ang), ry + ry * math.sin(ang)])
    return polygon_svg_data(pts)


def plus_points(half_w: float, half_h: float, arm_x: float, arm_y: float) -> list[list[float]]:
    cx, cy = half_w, half_h
    pts = [
        [cx - arm_x, 0.0], [cx + arm_x, 0.0], [cx + arm_x, cy - arm_y],
        [2 * half_w, cy - arm_y], [2 * half_w, cy + arm_y], [cx + arm_x, cy + arm_y],
        [cx + arm_x, 2 * half_h], [cx - arm_x, 2 * half_h], [cx - arm_x, cy + arm_y],
        [0.0, cy + arm_y], [0.0, cy - arm_y], [cx - arm_x, cy - arm_y],
    ]
    return pts


def find_motionblur_shutter(project: AmProject) -> dict[str, Any] | None:
    best_tune = 0.0
    for uid in project.order:
        shape = project.elements[uid]
        for effect in shape.effects:
            if effect.hidden:
                continue
            if effect_short(effect.effect_id) == "motionblur4":
                tune = clamp_finite(abs(float(effect.evaluate("tune", 0.5, 0.5))), 0.0, 1.0, 0.5)
                best_tune = max(best_tune, tune)
    if best_tune <= 1e-6:
        return None
    return {
        "angle_deg": clamp_finite(best_tune * 360.0, 1.0, 360.0, 180.0),
        "phase_deg": -90.0,
        "samples": 8,
        "mode": "velocity",
    }


def build_camera_lines(project: AmProject, model: RastrModel) -> list[str]:
    if not project.cameras:
        return []
    camera = project.elements[project.cameras[0]]
    frames = list(range(model.frames))
    pos_world: list[list[float]] = []
    targets: list[list[float]] = []
    fovs: list[float] = []
    for frame in frames:
        t = model.frame_time(frame)
        u = model._u(camera, t)
        loc = camera.channels.get("location")
        loc_v = list(loc.sample(u, [0.0, 0.0])[:2]) if loc else [0.0, 0.0]
        # AM location z lives in the 3rd component of the track; re-sample vector length 3.
        if loc is not None and loc.is_track():
            raw = loc.value.sample(u)
            if isinstance(raw, list) and len(raw) >= 3:
                loc3 = [float(raw[0]), float(raw[1]), float(raw[2])]
            else:
                loc3 = [loc_v[0], loc_v[1], 0.0]
        elif loc is not None:
            raw = loc.sample(u, [0.0, 0.0, 0.0], 3)
            loc3 = [float(raw[0]), float(raw[1]), float(raw[2]) if len(raw) >= 3 else 0.0]
        else:
            loc3 = [loc_v[0], loc_v[1], 0.0]
        # AM canvas -> rastr world: x right, y up, canvas centered; AM -z is in
        # front of the canvas, mapped to rastr +z so the camera faces -z.
        px = loc3[0] * model.sx
        py = loc3[1] * model.sy
        pz = loc3[2] * model.sx
        wx = px - model.width / 2.0
        wy = model.height / 2.0 - py
        wz = -pz
        pos_world.append([wx, wy, wz])
        targets.append([wx, wy, 0.0])
        fovs.append(camera.camera_fov)
    if all(abs(p[2]) <= 1e-6 for p in pos_world):
        return []
    z_max = max(abs(p[2]) for p in pos_world)
    far = max(1000.0, z_max * 4.0 + 100.0)
    near = max(0.1, min(1.0, z_max * 0.001))
    lines: list[str] = []
    lines.append("camera3d:")
    emit_keyframed3(lines, "  ", "pos", frames, pos_world)
    emit_keyframed3(lines, "  ", "target", frames, targets)
    lines.append("  up: [0, 1, 0]")
    emit_keyframed(lines, "  ", "fov_deg", frames, fovs, False)
    lines.append("  near: %s" % fmt_float(near))
    lines.append("  far: %s" % fmt_float(far))
    shutter = find_motionblur_shutter(project)
    if shutter is not None:
        lines.append("  shutter:")
        lines.append("    angle_deg: %s" % fmt_float(shutter["angle_deg"]))
        lines.append("    phase_deg: %s" % fmt_float(shutter["phase_deg"]))
        lines.append("    samples: %d" % int(shutter["samples"]))
        lines.append("    mode: %s" % shutter["mode"])
    lines.append("")
    return lines


def build_lights_lines(project: AmProject) -> list[str]:
    has_cube = any(
        (not e.hidden and effect_short(e.effect_id) == "cube2")
        for uid in project.order
        for e in project.elements[uid].effects
    )
    if not has_cube:
        return []
    return [
        "lights:",
        '  - {type: ambient, color: "#404040", intensity: 1.0}',
        '  - {type: directional, dir: [0.4, 0.8, 1.0], color: "#ffffff", intensity: 1.2}',
        "",
    ]


def build_scene_yaml(project: AmProject, model: RastrModel, media_map: dict[str, Any],
                     out_path: Path) -> str:
    lines: list[str] = []
    lines.append("# Generated deterministically by tools/convert_alightmotion.py")
    lines.append("# from %s" % project.xml_path.name)
    lines.append("canvas:")
    lines.append("  width: %d" % model.width)
    lines.append("  height: %d" % model.height)
    lines.append("  fps: %d/%d" % (model.fps_num, model.fps_den))
    lines.append("  frames: %d" % model.frames)
    lines.append('  background: "#000000"')
    lines.append("")

    lines.extend(build_camera_lines(project, model))
    lines.extend(build_lights_lines(project))

    media_entries = media_map.get("media", {})
    audio_map = media_map.get("audio", {})

    global_post_effects = collect_global_post_effects(project, model)
    if global_post_effects:
        emit_rastr_effect_list(lines, global_post_effects, "post_effects:", "  ")
        lines.append("")

    lines.append("elements:")
    media_dir = out_path.parent / "media"
    cube_obj_rel = copy_cube_obj(media_dir) if build_lights_lines(project) else None
    placeholder_records: list[str] = []
    emitted = 0
    for uid in project.order:
        shape = project.elements[uid]
        if shape.tag == "camera":
            continue
        if shape.tag == "shape" and shape.label == "Cc":
            continue
        if shape.tag == "shape" and shape_has_active_lift(shape):
            # AM `lift` (Copy Background) turns the shape into an adjustment
            # lens over everything behind it; its attached effects are emitted
            # in global `post_effects:` instead of a blocking solid rectangle.
            continue
        if shape.tag == "text" and not shape.text_content.strip():
            continue
        k0, k1 = model.active_range(shape)
        if k1 <= k0:
            continue
        frames = list(range(k0, k1))
        transforms = [model.element_transform(shape, k) for k in frames]
        locs = [[t["loc"][0] * model.sx, t["loc"][1] * model.sy] for t in transforms]
        scales = [[t["scale"][0], t["scale"][1]] for t in transforms]
        rots = [t["rot"] for t in transforms]
        opacities = [t["opacity"] for t in transforms]
        us = [t["u"] for t in transforms]
        kx, ky = shape.scene_k

        element_id = "am_%s" % uid.replace("/", "_")
        lines.append("  - id: %s" % element_id)
        if shape.parent_uid is not None:
            lines.append("    parent: am_%s" % shape.parent_uid.replace("/", "_"))
        lines.append("    range: [%d, %d]" % (k0, k1))
        emit_keyframed(lines, "    ", "pos", frames, locs, True)
        emit_keyframed(lines, "    ", "scale", frames, scales, True)
        emit_keyframed(lines, "    ", "rotation", frames, rots, False)
        if shape.tag in ("shape", "text"):
            emit_keyframed(lines, "    ", "opacity", frames, opacities, False)

        kind = "group"
        if shape.tag == "nullobj":
            lines.append("    dim: [0, 0]")
            lines.append("    anchor: [0, 0]")
            lines.append('    fill: "#000000"')
            lines.append("    shape: rect")
        elif shape.tag == "embedScene":
            lines.append("    dim: [0, 0]")
            lines.append("    anchor: [0, 0]")
            lines.append('    fill: "#000000"')
            lines.append("    shape: rect")
        elif shape.tag == "drawing":
            svg_d = shape.extra_props.get("__drawing_svg_d__", "")
            dim_v = [float(model.width), float(model.height)]
            anchor_v = [dim_v[0] / 2.0, dim_v[1] / 2.0]
            lines.append("    dim: %s" % yaml_value_vec(dim_v))
            lines.append("    anchor: %s" % yaml_value_vec(anchor_v))
            lines.append("    shape:")
            lines.append("      type: svg_path")
            lines.append("      data: %s" % yaml_str(svg_d))
            lines.append("      stroke:")
            lines.append('        color: "%s"' % argb_to_rgb(shape.fill_color or "#ffffffff"))
            lines.append("        width: 2")
            kind = "svg_path"
        elif shape.tag == "text":
            content = shape.text_content
            n_lines = content.count("\n") + 1
            k_avg = 0.5 * (kx + ky)
            font_px = max(1.0, shape.text_size * k_avg * model.sx)
            dim_w = max(1.0, shape.text_wrap * kx * model.sx)
            dim_h = max(font_px, font_px * 1.25 * n_lines)
            dim_v = [dim_w, dim_h]
            anchor_v = [dim_w / 2.0, dim_h / 2.0]
            lines.append("    dim: %s" % yaml_value_vec(dim_v))
            lines.append("    anchor: %s" % yaml_value_vec(anchor_v))
            color = argb_to_rgb(shape.fill_color) if shape.fill_color else "#ffffff"
            align = shape.text_align if shape.text_align in ("left", "center", "right") else "left"
            lines.append("    shape:")
            lines.append("      type: text")
            lines.append("      content: %s" % yaml_str(content))
            lines.append("      font_size: %s" % fmt_float(font_px))
            lines.append('      color: "%s"' % color)
            lines.append("      line_height: 1.2")
            lines.append("      align: %s" % align)
            kind = "text"
        else:
            selector = shape.shape_selector
            fill_type = shape.fill_type
            sizes = [shape.sample_size(u) for u in us]
            dims = [[2.0 * sz[0] * kx * model.sx, 2.0 * sz[1] * ky * model.sy] for sz in sizes]
            anchors = [[d[0] / 2.0, d[1] / 2.0] for d in dims]
            if selector in (".triangle", ".plus") or (selector == ".circle" and fill_type == "none") \
                    or (selector == ".rect" and fill_type == "none"):
                u_mid = 0.5
                dim_v = dims[0]
                anchor_v = anchors[0]
                stroke = shape.path_stroke
                stroke_enabled = bool(stroke) and stroke.get("enabled", True) and stroke.get("size", 0.0) > 0.0
                fill_color: str | None = None
                if fill_type == "color":
                    fill_color = argb_to_rgb(shape.fill_color or "#ff000000")
                if selector == ".triangle":
                    p1 = shape_point(shape, "p1", u_mid, [-100.0, 100.0])
                    p2 = shape_point(shape, "p2", u_mid, [0.0, -75.0])
                    p3 = shape_point(shape, "p3", u_mid, [100.0, 100.0])
                    raw_pts = [p1, p2, p3]
                elif selector == ".plus":
                    half_w = sizes[0][0]
                    half_h = sizes[0][1]
                    arm_x = max(1.0, half_w * 0.35)
                    arm_y = max(1.0, half_h * 0.35)
                    raw_pts = plus_points(half_w, half_h, arm_x, arm_y)
                else:
                    rx = sizes[0][0]
                    ry = sizes[0][1]
                    if selector == ".circle":
                        raw_pts = []
                        for i in range(32):
                            ang = 2.0 * math.pi * i / 32
                            raw_pts.append([rx + rx * math.cos(ang), ry + ry * math.sin(ang)])
                    else:
                        raw_pts = [[0.0, 0.0], [2 * rx, 0.0], [2 * rx, 2 * ry], [0.0, 2 * ry]]
                min_x = min(p[0] for p in raw_pts)
                max_x = max(p[0] for p in raw_pts)
                min_y = min(p[1] for p in raw_pts)
                max_y = max(p[1] for p in raw_pts)
                span_x = max(max_x - min_x, 1e-6)
                span_y = max(max_y - min_y, 1e-6)
                dim_v = [span_x * kx * model.sx, span_y * ky * model.sy]
                anchor_v = [(-min_x) * kx * model.sx, (-min_y) * ky * model.sy]
                # Scale points into the exact element box so svg_path's
                # aspect-preserving fit is 1:1.
                local_pts = [((p[0] - min_x) / span_x * dim_v[0],
                              (p[1] - min_y) / span_y * dim_v[1]) for p in raw_pts]
                lines.append("    dim: %s" % yaml_value_vec(dim_v))
                lines.append("    anchor: %s" % yaml_value_vec(anchor_v))
                lines.append("    shape:")
                lines.append("      type: svg_path")
                lines.append("      data: %s" % yaml_str(polygon_svg_data(local_pts)))
                if fill_color is not None:
                    lines.append('      fill: "%s"' % fill_color)
                if stroke_enabled:
                    stroke_w = stroke["size"] * 0.5 * (kx + ky) * 0.5 * (model.sx + model.sy) * 0.5
                    stroke_w = stroke["size"] * (0.5 * (kx + ky)) * (0.5 * (model.sx + model.sy))
                    stroke_color = argb_to_rgb(stroke.get("color", "#ffffffff"))
                    lines.append("      stroke:")
                    lines.append('        color: "%s"' % stroke_color)
                    lines.append("        width: %s" % fmt_float(max(1.0, stroke_w)))
                    join = stroke.get("join", "miter")
                    if join not in ("miter", "round", "bevel"):
                        join = "miter"
                    cap = stroke.get("cap", "butt")
                    if cap not in ("butt", "round", "square"):
                        cap = "butt"
                    lines.append("        join: %s" % join)
                    lines.append("        cap: %s" % cap)
                if fill_color is None and not stroke_enabled:
                    lines.append('      stroke:')
                    lines.append('        color: "#ffffff"')
                    lines.append("        width: 1")
                kind = "svg_path"
            else:
                emit_keyframed(lines, "    ", "dim", frames, dims, True)
                emit_keyframed(lines, "    ", "anchor", frames, anchors, True)
                if fill_type == "media":
                    uri = shape.fill_image or ""
                    spec = media_entries.get(uri)
                    if spec is not None and spec.get("file"):
                        rel = spec["file"]
                    else:
                        rel = ensure_placeholder_media(model, uri or ("missing:%s" % uid), media_dir)
                        placeholder_records.append(
                            "- media `%s` (element `%s`) has no mapping/extractable "
                            "source; generated deterministic placeholder `%s`." % (uri, uid, rel))
                    lines.append("    shape:")
                    lines.append("      type: image")
                    lines.append("      path: %s" % rel)
                    lines.append("      fit: cover")
                    kind = "image"
                elif fill_type == "color":
                    lines.append('    fill: "%s"' % argb_to_rgb(shape.fill_color or "#ff000000"))
                    if selector == ".circle":
                        lines.append("    shape: circle")
                    else:
                        lines.append("    shape: rect")
                    kind = "color"
                elif fill_type == "gradient":
                    grad = shape.gradient or {}
                    start_color = argb_to_rgb(grad.get("startColor", "#ff000000"))
                    end_color = argb_to_rgb(grad.get("endColor", "#ffffffff"))
                    lines.append("    shape:")
                    lines.append("      type: gradient_ellipse")
                    lines.append('      start_color: "%s"' % start_color)
                    lines.append('      end_color: "%s"' % end_color)
                    lines.append("      angle: %s" % fmt_float(GRADIENT_CIRCLE_ANGLE_DEG))
                    kind = "gradient"
                else:
                    raise ValueError("unsupported fillType %r on %s" % (fill_type, uid))

        blend = BLEND_MAP.get(shape.blending or "normal", "normal")
        if blend != "normal":
            lines.append("    blend: %s" % blend)

        # flip3 -> native transform3d rot_x / rot_y
        flip_eff = shape.effect_by_suffix("flip3")
        if flip_eff is not None and not flip_eff.hidden:
            rx_vals: list[float] = []
            ry_vals: list[float] = []
            for u_val in us:
                ang = float(flip_eff.evaluate("angle", u_val, 0.0))
                axis = float(flip_eff.evaluate("axis", u_val, 0.0))
                rad = math.radians(axis)
                rx_vals.append(ang * math.cos(rad))
                ry_vals.append(ang * math.sin(rad))
            if any(abs(v) > 1e-6 for v in rx_vals) or any(abs(v) > 1e-6 for v in ry_vals):
                lines.append("    is_3d: true")
                lines.append("    transform3d:")
                emit_keyframed(lines, "      ", "rot_x", frames, rx_vals, False)
                emit_keyframed(lines, "      ", "rot_y", frames, ry_vals, False)

        # repeat.scatter -> native radial repeat (on concrete 2D shapes)
        scatter_eff = shape.effect_by_suffix("repeat.scatter")
        if (scatter_eff is not None and not scatter_eff.hidden
                and kind not in ("group",)):
            raw_count = float(scatter_eff.evaluate("count", 0.5, 1.0))
            count = int(clamp(round(raw_count), 1.0, 32.0))
            radius = clamp_finite(abs(float(scatter_eff.evaluate("radius", 0.5, 0.0))) * min(model.sx, model.sy), 0.0, 4096.0, 0.0)
            start_deg = clamp_finite(float(scatter_eff.evaluate("angle", 0.5, 0.0)), -360.0, 360.0, 0.0)
            if count > 1 and radius > 1e-6:
                lines.append("    repeat:")
                lines.append("      count: %d" % count)
                lines.append("      step_pos: [0, 0]")
                lines.append("      step_delay: 0")
                lines.append("      mode:")
                lines.append("        radial:")
                lines.append("          radius: %s" % fmt_float(radius))
                lines.append("          start_deg: %s" % fmt_float(start_deg))
                lines.append("          sweep_deg: 360")

        if kind not in ("group",):
            effects = collect_rastr_effects(shape, model)
            emit_rastr_effects(lines, effects)
        lines.append("")
        emitted += 1

        # cube2 -> native model3d using examples/assets/cube.obj
        cube_eff = shape.effect_by_suffix("cube2")
        if cube_eff is not None and not cube_eff.hidden and cube_obj_rel is not None:
            rx_c: list[float] = []
            ry_c: list[float] = []
            rz_c: list[float] = []
            for u_val in us:
                rot_raw = cube_eff.evaluate("rotate", u_val, [0.0, 0.0, 0.0])
                if isinstance(rot_raw, list) and len(rot_raw) >= 3:
                    rx_c.append(float(rot_raw[0]))
                    ry_c.append(float(rot_raw[1]))
                    rz_c.append(float(rot_raw[2]))
                else:
                    rx_c.append(0.0)
                    ry_c.append(0.0)
                    rz_c.append(0.0)
            sx_c = clamp_finite(abs(float(cube_eff.evaluate("width", 0.5, 1.0))), 0.01, 100.0, 1.0)
            sy_c = clamp_finite(abs(float(cube_eff.evaluate("height", 0.5, 1.0))), 0.01, 100.0, 1.0)
            sz_c = clamp_finite(abs(float(cube_eff.evaluate("depth", 0.5, 1.0))), 0.01, 100.0, 1.0)
            lines.append("  - id: %s_cube3d" % element_id)
            lines.append("    parent: %s" % element_id)
            lines.append("    range: [%d, %d]" % (k0, k1))
            lines.append("    pos: [0, 0]")
            lines.append("    dim: [%d, %d]" % (model.width, model.height))
            lines.append("    shape:")
            lines.append("      type: model3d")
            lines.append("      path: %s" % cube_obj_rel)
            lines.append('      material: {base_color: "#808080", shading: BlinnPhong, shininess: 32}')
            lines.append("    transform3d:")
            lines.append("      scale: [%s, %s, %s]" % (fmt_float(sx_c), fmt_float(sy_c), fmt_float(sz_c)))
            emit_keyframed(lines, "      ", "rot_x", frames, rx_c, False)
            emit_keyframed(lines, "      ", "rot_y", frames, ry_c, False)
            emit_keyframed(lines, "      ", "rot_z", frames, rz_c, False)
            lines.append("")
            emitted += 1

    # Explicit per-run placeholder notes for the report.
    media_map.setdefault("_placeholder_records", placeholder_records)

    # Audio clip(s)
    audio_lines: list[str] = []
    audio_track = media_map.get("audio_track")
    if isinstance(audio_track, dict) and audio_track.get("file"):
        audio_lines.append("audio:")
        audio_lines.append("  - range: [0, %d]" % model.frames)
        audio_lines.append("    source:")
        audio_lines.append("      type: wav_file")
        audio_lines.append("      path: %s" % audio_track["file"])
        audio_lines.append("    gain: 1.0")
        audio_lines.append("    pan: 0.0")
    else:
        for a in project.audio:
            src = a.get("src")
            mapped = audio_map.get(src)
            if not mapped or not mapped.get("file"):
                continue
            if not audio_lines:
                audio_lines.append("audio:")
            audio_lines.append("  - range: [0, %d]" % model.frames)
            audio_lines.append("    source:")
            audio_lines.append("      type: wav_file")
            audio_lines.append("      path: %s" % mapped["file"])
            audio_lines.append("    gain: 1.0")
            audio_lines.append("    pan: 0.0")
    if audio_lines:
        lines.extend(audio_lines)
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
# Conversion report
# ---------------------------------------------------------------------------

EFFECT_MAPPING_NOTES = {
    "zoomblur3": ("rastr `zoom_blur` (center [0.5, 0.5], 16 radial taps); AM "
                  "`strength` sampled at layer midpoint u=0.5", "mapped (animated strength frozen at midpoint)"),
    "streaks": ("rastr `zoom_blur` radial streak approximation; AM `strength` "
                "sampled at layer midpoint", "approximated (directional streaks mapped to radial zoom blur; see note)"),
    "swirl4": ("rastr `swirl` (center [0.5,0.5], radius = AM radius * min(w,h)/2, "
               "strength = AM strength, angle_deg = 180 deg); midpoint sample", "mapped (midpoint sample)"),
    "circularripple2": ("rastr `circular_ripple` (center [0.5,0.5], frequency = AM "
                        "frequency, amplitude = |strength| * min(w,h)/4, "
                        "radius = AM radius * min(w,h)/2, falloff = feather)", "mapped (amplitudes calibrated)"),
    "edgeglow": ("rastr `edge_glow` (color = AM fillColor, threshold = AM threshold, "
                 "intensity = strength * 4, radius = smoothing * 0.5)", "mapped (calibrated scale)"),
    "replacecolor": ("rastr `replace_color` (target = oldcolor, new = newcolor, "
                     "tolerance = threshold, softness = feather)", "mapped"),
    "pixelate2": ("rastr `pixelate` (block_size = round(AM size * canvas scale))",
                  "mapped (stretch/angle/vignette omitted)"),
    "spectralmap": ("rastr `spectral_map` (phase = AM phase midpoint, spread = repeat * 2, "
                    "mix = alpha); built-in spectral wheel replaces AM custom colours", "approximated"),
    "radialrays": ("rastr `radial_rays` (center [0.5,0.5], intensity = alpha, "
                   "decay = 1 - radialFeather*0.15, samples = pointCount, threshold = 0.5)",
                   "approximated (AM ray geometry/colour/bend omitted)"),
    "swing2": ("baked per-frame orbital translation + micro-rotation in the layer "
               "parent frame (calibrated against reference)", "approximated"),
    "oscillate3": ("parsed; no geometric translation emitted", "approximated/omitted"),
    "exposure": ("global display-space gain approximation (only when Cc adjustment "
                 "layers are present)", "approximated"),
    "brightcont2": ("folded into the same global gain approximation", "approximated"),
    "satvib": ("`hue_saturation` saturation = 1 + saturation; vibrance omitted", "partially mapped"),
    "sharpen": ("global `sharpen` amount 72 (AM strength 0.72)", "mapped (radius approximated)"),
    "lift": ("omitted solid fillColor rectangle; attached non-hidden effects routed to deduplicated global `post_effects:` lens passes", "mapped (global lens pass; time-windowing approximated)"),
    "cube2": ("native 3D `model3d` (`media/cube.obj`) with `transform3d` rot_x/rot_y/rot_z keyframes and scene `lights:`", "approximated (cube mesh replaces textured AM faces)"),
    "flip3": ("native `is_3d: true` + `transform3d.rot_x`/`rot_y` decomposed from AM `angle` and `axis`", "mapped"),
    "chromakey": ("mapped to `hsl_qualifier` helper (matte note only when global `matte_mode: alpha` would zero out the multi-layer scene outside a single layer's `keyColor`)", "approximated (per-layer key cannot run as global matte without erasing frame)"),
    "motionblur4": ("native `camera3d.shutter` (angle_deg = tune * 360, samples = 8, mode = velocity) when `camera3d` is active", "mapped (camera3d scenes only)"),
    "pulsate2": ("baked per-frame scale oscillation `mid + amp * sin(2*pi*freq*t + phase)` multiplied into element `scale` keyframes", "mapped"),
    "ridges2": ("native global `turbulent_displace` (seed, frequency = scale * 2, octaves = 3, amplitude_px = intensity * 6, speed from evolution slope)", "approximated (global procedural displacement replacing AM ridges texture)"),
    "repeat.scatter": ("native element `repeat:` with `mode: radial` (count clamped to 32, radius scaled to canvas, start_deg = AM angle)", "approximated (uniform radial ring replaces seeded scatter)"),
    "spin": ("baked rotation keyframes integrating rpm over layer lifetime", "mapped"),
    "tile": ("AM tile fill; at scale 1 mapped to the single layer fill", "mapped (non-identity tile parameters omitted)"),
}

CONTROL_ONLY_EFFECTS = {"qualityfixer", "smoothedges"}


def render_report(project: AmProject, model: RastrModel, media_map: dict[str, Any],
                  report_path: Path, extraction_lines: list[str], out_yaml: Path) -> None:
    effect_counts: dict[str, int] = {}
    hidden_effects: list[str] = []
    hidden_counts: dict[str, int] = {}
    for uid in project.order:
        shape = project.elements[uid]
        for effect in shape.effects:
            short = effect_short(effect.effect_id)
            effect_counts[short] = effect_counts.get(short, 0) + 1
            if effect.hidden:
                hidden_effects.append("`%s` on `%s`" % (effect.effect_id, uid))
                hidden_counts[short] = hidden_counts.get(short, 0) + 1
    tag_counts: dict[str, int] = {}
    for uid in project.order:
        tag = project.elements[uid].tag
        tag_counts[tag] = tag_counts.get(tag, 0) + 1

    lines: list[str] = []
    lines.append("# Alight Motion -> rastr conversion report")
    lines.append("")
    lines.append("- Source XML: `%s` (%s, %dx%d, %d fps, totalTime %d ms)"
                 % (project.xml_path.name, project.attrs.get("title", ""),
                    project.canvas_width, project.canvas_height, project.export_fps,
                    project.total_time_ms))
    lines.append("- Output scene: `%s` (%dx%d @ %d/%d fps, %d frames)"
                 % (out_yaml.name, model.width, model.height, model.fps_num,
                    model.fps_den, model.frames))
    lines.append("- Timeline mapping: output frame `k` samples AM time `(k - 1) / fps` "
                 "(AM frame 0 corresponds to output frame 1). Nested `<embedScene>` "
                 "timelines are remapped through the embed `startTime`/`speed`.")
    lines.append("- Bookmark count: %d, media declarations: %d, audio clips: %d"
                 % (len(project.bookmarks), len(project.media), len(project.audio)))
    lines.append("- Element tags flattened into the scene: %s"
                 % ", ".join("%s=%d" % (k, tag_counts[k]) for k in sorted(tag_counts)))
    lines.append("- Nested `<embedScene>` groups flattened: %d; `<drawing>` elements "
                 "skipped: %d; `<camera>` elements: %d"
                 % (len(project.embed_groups), len(project.drawings), len(project.cameras)))
    lines.append("")
    lines.append("## Effect mapping")
    lines.append("")
    lines.append("| AM effect (short id) | Occurrences | Hidden | Mapping in rastr | Status |")
    lines.append("| --- | --- | --- | --- | --- |")
    known_order = list(EFFECT_MAPPING_NOTES.keys())
    extra = sorted(k for k in effect_counts if k not in known_order and k not in DOCUMENTED_UNMAPPED_EFFECTS)
    for short in known_order + extra:
        count = effect_counts.get(short, 0)
        if count == 0 and short not in MAPPED_VFX:
            continue
        hidden = hidden_counts.get(short, 0)
        if short in EFFECT_MAPPING_NOTES:
            mapping, status = EFFECT_MAPPING_NOTES[short]
            lines.append("| `%s` | %d | %d | %s | %s |" % (short, count, hidden, mapping, status))
        else:
            lines.append("| `%s` | %d | %d | not mapped | unmapped (documented below) |"
                         % (short, count, hidden))
    for short in UNMAPPED_OPS:
        count = effect_counts.get(short, 0)
        hidden = hidden_counts.get(short, 0)
        if short == "drawing":
            count = len(project.drawings)
        note = DOCUMENTED_UNMAPPED_EFFECTS.get(short, "no rastr equivalent")
        lines.append("| `%s` | %d | %d | not mapped: %s | unmapped |"
                     % (short, count, hidden, note))
    for short in sorted(DOCUMENTED_UNMAPPED_EFFECTS):
        if short in UNMAPPED_OPS or short in EFFECT_MAPPING_NOTES or short in CONTROL_ONLY_EFFECTS:
            continue
        count = effect_counts.get(short, 0)
        if count == 0:
            continue
        lines.append("| `%s` | %d | %d | not mapped: %s | unmapped |"
                     % (short, count, hidden_counts.get(short, 0), DOCUMENTED_UNMAPPED_EFFECTS[short]))
    lines.append("")
    lines.append("### Hidden effects skipped (`hidden=\"true\"`)")
    lines.append("")
    if hidden_effects:
        for item in hidden_effects:
            lines.append("- %s marked `hidden=\"true\"` in the AM XML; explicitly "
                         "skipped (not emitted)." % item)
    else:
        lines.append("- None.")
    lines.append("")
    lines.append("### Truly unmapped ops (explicit list)")
    lines.append("")
    lines.append("The following AM effects/elements have no exact rastr representation "
                 "and are never silently applied; every occurrence is listed above:")
    lines.append("")
    for short in UNMAPPED_OPS:
        count = effect_counts.get(short, 0)
        if short == "drawing":
            count = len(project.drawings)
        note = DOCUMENTED_UNMAPPED_EFFECTS.get(short, "no rastr equivalent")
        lines.append("- `%s` (%d occurrence(s)): %s." % (short, count, note))
    extra_unmapped = sorted(
        k for k, v in effect_counts.items()
        if k in DOCUMENTED_UNMAPPED_EFFECTS and k not in UNMAPPED_OPS
        and k not in EFFECT_MAPPING_NOTES and k not in CONTROL_ONLY_EFFECTS
    )
    for short in extra_unmapped:
        lines.append("- `%s` (%d occurrence(s)): %s."
                     % (short, effect_counts[short], DOCUMENTED_UNMAPPED_EFFECTS[short]))
    lines.append("")
    lines.append("## Element / layer mapping")
    lines.append("")
    lines.append("- **Nested `<embedScene>` pre-comps are flattened** (not lowered to "
                 "Wave B `groups/`): each embedScene becomes a transform-only group "
                 "element (`dim [0,0]`, `fill #000000`) and its nested `<scene>` "
                 "children are emitted with namespaced ids (`<embed>__<child>`) and "
                 "preserved parent chains. Rationale: the project shares one global "
                 "timeline/background and per-layer VFX stacks; flattening keeps parent "
                 "transforms, nested time remapping (`startTime`/`speed`), and "
                 "per-element effects exact without duplicating group caches or applying "
                 "global post effects to isolated groups. Nested scene dimensions are "
                 "mapped into the outer canvas (`scale = canvas(nested)` relative to the "
                 "group centre); group-level VFX effects are propagated to descendant "
                 "leaves as an approximation.")
    lines.append("- **Nested scene coordinates**: nested `<scene>` canvas dims are "
                 "remapped to the root AM canvas dims around the nested centre so "
                 "differently sized pre-comps (e.g. 8126x6772) fill the outer canvas "
                 "before the group transform is applied.")
    lines.append("- **`<text>` elements** lower to rastr `text` shapes with UTF-8 "
                 "content, font size, fill color, alignment, and the full transform "
                 "chain. AM imported fonts (`imported?name=...`) are not shipped with "
                 "the XML, so the deterministic built-in bitmap font fallback is used "
                 "(no system font probing). Text box width follows AM `wrapWidth`.")
    lines.append("- **`<camera>` transforms** lower to a `camera3d` block calibrated so "
                 "the AM camera position/fov fills the canvas: AM `(x, y, -z)` maps to "
                 "rastr world `((x*sx - W/2), (H/2 - y*sy), z*sx)` looking at the canvas "
                 "plane with `up [0,1,0]`, preserving `fov_deg`; AM focus-blur/fog and "
                 "perspective nullobj z-channels are documented approximations.")
    lines.append("- **Shapes**: `.rect`/`.circle` map to rect/circle/image/gradient "
                 "shapes; `.triangle`, `.plus`, outlined `.circle`/`.rect` map to "
                 "`svg_path` polygons (or ellipse polygons) preserving AM points and "
                 "path-stroke color/width/join/cap. Keyframed `size` properties emit "
                 "keyframed `dim`/`anchor`.")
    lines.append("- **Blend modes**: `normal` -> normal, `screen` -> screen, `mul` -> "
                 "multiply, `linear-dodge` -> add, `exclude` -> difference, `mask` -> "
                 "normal (approximation; AM mask blending has no direct rastr blend "
                 "mode here).")
    lines.append("- **`<drawing>` elements** are omitted (listed above).")
    lines.append("- **Media shapes**: mapped through the `--media-map` JSON when "
                 "available; missing `am:` URIs generate deterministic placeholder PNGs "
                 "seeded by the URI SHA-256 (listed below).")
    lines.append("- AM shape transform keyframes are evaluated at every output frame "
                 "and emitted as integer-frame linear keyframes after converting AM "
                 "canvas units by %s x %s." % (fmt_float(model.sx), fmt_float(model.sy)))
    lines.append("")
    lines.append("## Media assets")
    lines.append("")
    placeholder_records = media_map.get("_placeholder_records", [])
    if extraction_lines:
        lines.extend(extraction_lines)
    if placeholder_records:
        lines.extend(placeholder_records)
    if not extraction_lines and not placeholder_records:
        lines.append("- No media extraction or placeholder generation was needed.")
    lines.append("")
    lines.append("## Validation notes")
    lines.append("")
    lines.append("- Per-element VFX effects use the IR v0.2 display-space post-effect "
                 "ops (`zoom_blur`, `swirl`, `circular_ripple`, `edge_glow`, "
                 "`replace_color`, `pixelate`, `spectral_map`, `radial_rays`); animated "
                 "AM effect parameters are sampled at the layer midpoint (`u = 0.5`).")
    lines.append("- The display-space tone approximation (gain %s, saturation %s) and "
                 "sharpen are only emitted when AM Cc adjustment layers are present."
                 % (fmt_float(TONE_GAIN), fmt_float(SATURATION_MULT)))
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_fps(text: str) -> tuple[int, int]:
    if "/" not in text:
        raise ValueError("fps must be <num>/<den>")
    num, den = text.split("/", 1)
    return int(num), int(den)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--media-map", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--fps", type=str, default="30/1")
    parser.add_argument("--frames", type=int, default=409)
    parser.add_argument("--extract-media", action="store_true",
                        help="Extract media stand-ins from reference_video in media-map")
    args = parser.parse_args(argv)

    project = AmProject(args.input)
    fps_num, fps_den = parse_fps(args.fps)
    model = RastrModel(project, args.width, args.height, fps_num, fps_den, args.frames)
    media_map: dict[str, Any] = {"media": {}, "audio": {}}
    if args.media_map is not None:
        media_map = json.loads(args.media_map.read_text(encoding="utf-8"))
        media_map.setdefault("media", {})
        media_map.setdefault("audio", {})
    extraction_lines: list[str] = []
    if args.extract_media:
        if args.media_map is None:
            raise SystemExit("--extract-media requires --media-map with extract plans")
        extract_media_assets(model, media_map, args.out.parent, extraction_lines)
    build_scene_yaml(project, model, media_map, args.out)
    if args.report is not None:
        render_report(project, model, media_map, args.report, extraction_lines, args.out)
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
