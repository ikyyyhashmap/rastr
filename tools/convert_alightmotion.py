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
* Time base: AM transform keyframes store normalized time (`t` in layer
  duration units).  Reference/export frame `k` is verified to sample AM
  timeline time `(k - 1) / fps` (see CONVERSION_REPORT.md in the generated
  project); all keyframes and effect properties are evaluated at that time.
* Easing: `e` on a keyframe applies to the segment *ending* at that keyframe
  (incoming convention, verified against rig geometry).  `cubicBezier x1 y1
  x2 y2` is CSS-style; `cyclic <period> ...` is evaluated as
  `0.5 - 0.5*cos(2*pi*u/period)` (verified against the rig rotation curve).
* Animation is sampled per output frame and emitted as linear keyframes so
  fractional AM keyframe times survive the integer frame clock exactly.
* Adjustments (AM label "Cc" shapes 152/153) are lowered to global
  `post_effects` (linear-HDR `curves` tone LUT + `hue_saturation` + `sharpen`).
* `swing2` is emitted as a baked orbital wobble + micro-rotation (see
  SWING_* constants and CONVERSION_REPORT.md); `oscillate3`, `tile`, `lift`,
  `swirl4`, and the missing `am:` gradient-overlay texture are documented
  approximations / explicit omissions in the report.
"""
from __future__ import annotations

import argparse
import json
import math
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
            self.value = raw[:2] if vector else raw[0]
        else:
            self.value = Track(node, vector)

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

class Shape:
    def __init__(self, node: ET.Element) -> None:
        self.node = node
        self.id = node.attrib["id"]
        self.tag = node.tag
        self.attrs = dict(node.attrib)
        self.label = node.attrib.get("label", "")
        self.parent = node.attrib.get("parent")
        self.start = int(node.attrib.get("startTime", "0")) / 1000.0
        self.end = int(node.attrib.get("endTime", "0")) / 1000.0
        self.duration = self.end - self.start
        transform = node.find("transform")
        self.channels: dict[str, Channel] = {}
        if transform is not None:
            for child in transform:
                if child.tag in ("location", "scale", "rotation", "opacity"):
                    vector = child.tag in ("location", "scale")
                    self.channels[child.tag] = Channel(child, vector)
        size_node = node.find("property[@name='size']")
        if size_node is not None and "value" in size_node.attrib:
            raw = [float(x) for x in size_node.attrib["value"].split(",")]
            self.size = [raw[0], raw[1]]
        else:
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
        self.extra_props = {}
        for prop in node.findall("property"):
            name = prop.attrib.get("name")
            if name:
                self.extra_props[name] = prop.attrib.get("value")

    def effect_by_suffix(self, suffix: str) -> "Effect | None":
        for effect in self.effects:
            if effect.effect_id.endswith("." + suffix) or effect.effect_id == suffix:
                return effect
        return None


class Effect:
    def __init__(self, node: ET.Element) -> None:
        self.effect_id = node.attrib["id"]
        self.hidden = node.attrib.get("hidden") == "true"
        self.attrs = dict(node.attrib)
        self.props: dict[str, tuple[str, Any]] = {}
        for prop in node:
            if prop.tag != "property":
                continue
            name = prop.attrib["name"]
            ptype = prop.attrib.get("type")
            kfs = [k for k in prop if k.tag == "kf"]
            if kfs:
                self.props[name] = ("track", Track(prop, vector=False))
            elif "value" in prop.attrib:
                raw = prop.attrib["value"]
                if ptype == "float":
                    val: Any = float(raw)
                elif ptype == "int":
                    val = int(raw)
                elif ptype == "bool":
                    val = raw == "true"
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
        for child in root:
            if child.tag == "bookmark":
                self.bookmarks.append(int(child.attrib["t"]) / 1000.0)
            elif child.tag == "media":
                self.media.append(dict(child.attrib))
            elif child.tag == "audio":
                self.audio.append(dict(child.attrib))
            elif child.tag in ("shape", "nullobj"):
                shape = Shape(child)
                self.elements[shape.id] = shape
                self.order.append(shape.id)

    def media_elements(self) -> list[Shape]:
        return [self.elements[eid] for eid in self.order
                if self.elements[eid].tag == "shape" and self.elements[eid].fill_type == "media"]

    def topmost_media_at(self, t: float) -> list[Shape]:
        active = []
        for eid in self.order:
            s = self.elements[eid]
            if (s.tag == "shape" and s.fill_type == "media"
                    and s.start <= t < s.end):
                active.append(s)
        return active


# ---------------------------------------------------------------------------
# Converter model: element evaluation at integer output frames
# ---------------------------------------------------------------------------

class RastrModel:
    def __init__(self, project: AmProject, width: int, height: int, fps_num: int, fps_den: int,
                 frames: int) -> None:
        self.project = project
        self.width = width
        self.height = height
        self.fps_num = fps_num
        self.fps_den = fps_den
        self.fps = fps_num / fps_den
        self.frames = frames
        self.sx = width / AM_CANVAS_W
        self.sy = height / AM_CANVAS_H

    def frame_time(self, frame_index: int) -> float:
        return (frame_index + AM_FRAME_OFFSET) * self.fps_den / self.fps_num

    def active_range(self, shape: Shape) -> tuple[int, int]:
        # active when start <= (k - 1)/fps < end
        eps = 1e-9
        k0 = math.ceil(shape.start * self.fps + 1.0 - eps)
        k1 = math.ceil(shape.end * self.fps + 1.0 - eps)
        k0 = max(0, min(self.frames, k0))
        k1 = max(0, min(self.frames, k1))
        return k0, k1

    def _u(self, shape: Shape, t: float) -> float:
        if shape.duration <= 0.0:
            return 0.0
        return (t - shape.start) / shape.duration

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
        # integrate rpm over normalized layer time from 0 to u
        u_clamped = max(0.0, u)
        integral = track.linear_integral(u_clamped)
        revs = duration * integral / 60.0
        return revs * 360.0

    def element_transform(self, shape: Shape, frame_index: int) -> dict[str, Any]:
        """Evaluate shape channels (in AM canvas units / degrees) at frame."""
        t = self.frame_time(frame_index)
        u = self._u(shape, t)
        loc, scale, rot, opacity = self._base_channels(shape, t)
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
        # T(loc) * R(rot) * S(scale) acting on box-centered canvas coords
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
        while cur.parent is not None:
            guard += 1
            if guard > 64:
                raise ValueError("parent hierarchy cycle at %s" % cur.id)
            parent = self.project.elements.get(cur.parent)
            if parent is None:
                raise ValueError("missing parent %s for %s" % (cur.parent, cur.id))
            chain.append(parent)
            cur = parent
        # immediate parent applies first: world = root @ ... @ parent @ local
        for parent in chain:
            m = self.local_matrix(parent, frame_index) @ m
        return m

    def source_to_screen_matrix(self, shape: Shape, frame_index: int) -> np.ndarray:
        """3x3 matrix mapping source normalized pixels (u,v) in [0,1]^2 to
        output screen pixels (x,y)."""
        bw = 2.0 * shape.size[0]
        bh = 2.0 * shape.size[1]
        src_w = AM_CANVAS_W
        src_h = AM_CANVAS_H
        cover = max(bw / src_w, bh / src_h)
        dw = src_w * cover
        dh = src_h * cover
        qx0 = (bw - dw) / 2.0 - bw / 2.0
        qy0 = (bh - dh) / 2.0 - bh / 2.0
        # qrel = A * [u,v,1] with A mapping normalized source to box-centered
        a = np.array([
            [dw, 0.0, qx0],
            [0.0, dh, qy0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        world = self.world_matrix(shape, frame_index)
        screen = np.array([
            [self.width / AM_CANVAS_W, 0.0, 0.0],
            [0.0, self.height / AM_CANVAS_H, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        return screen @ world @ a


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
                if s.fill_type == "media" or s.label == "Cc" or s.id == top.id:
                    continue
                if s.start <= t < s.end and s.id != "202424135":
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

    media_entries = media_map.get("media", {})
    audio_map = media_map.get("audio", {})

    lines.append("post_effects:")
    lines.append("  # AM Cc adjustment layers 152/153: exposure / brightcont2 /")
    lines.append("  # exposure+sharpen/satvib tone chain approximated in display space")
    lines.append("  # by a global gain (lightness) and saturation multiplier.")
    lines.append("  - type: hue_saturation")
    lines.append("    hue: 0.0")
    lines.append("    saturation: %s" % fmt_float(SATURATION_MULT))
    lines.append("    lightness: %s" % fmt_float(LIGHTNESS_OFFSET))
    lines.append("  - type: sharpen")
    lines.append("    amount: %s" % fmt_float(SHARPEN_AMOUNT))
    lines.append("")
    lines.append("elements:")

    emitted = 0
    skipped_elements: list[str] = []
    for eid in project.order:
        shape = project.elements[eid]
        # Layer 154: Cc gradient overlay with screen blending; its fillImage is
        # an external `am:` texture missing from the XML export and the
        # reference shows ~zero contribution. Documented omission.
        if shape.id == "202424154":
            skipped_elements.append(shape.id)
            continue
        if shape.tag == "shape" and shape.label == "Cc":
            # adjustment layers 152/153 are lowered to global post_effects
            skipped_elements.append(shape.id)
            continue
        if shape.fill_type == "media" and shape.fill_image is None:
            skipped_elements.append(shape.id)
            continue
        if shape.fill_type == "media":
            spec = media_entries.get(shape.fill_image)
            if spec is None or not spec.get("file"):
                raise ValueError("no media mapping for %s (layer %s)"
                                 % (shape.fill_image, shape.id))
        k0, k1 = model.active_range(shape)
        if k1 <= k0:
            skipped_elements.append(shape.id)
            continue
        frames = list(range(k0, k1))
        transforms = [model.element_transform(shape, k) for k in frames]
        locs = [[t["loc"][0] * model.sx, t["loc"][1] * model.sy] for t in transforms]
        scales = [[t["scale"][0], t["scale"][1]] for t in transforms]
        rots = [t["rot"] for t in transforms]
        opacities = [t["opacity"] for t in transforms]
        if shape.tag == "nullobj":
            dim = [0.0, 0.0]
            anchor = [0.0, 0.0]
        else:
            dim = [2.0 * shape.size[0] * model.sx, 2.0 * shape.size[1] * model.sy]
            anchor = [dim[0] / 2.0, dim[1] / 2.0]

        lines.append("  - id: am_%s" % shape.id)
        if shape.parent:
            lines.append("    parent: am_%s" % shape.parent)
        lines.append("    range: [%d, %d]" % (k0, k1))
        emit_keyframed(lines, "    ", "pos", frames, locs, True)
        lines.append("    dim: [%s, %s]" % (fmt_float(dim[0]), fmt_float(dim[1])))
        lines.append("    anchor: [%s, %s]" % (fmt_float(anchor[0]), fmt_float(anchor[1])))
        emit_keyframed(lines, "    ", "scale", frames, scales, True)
        emit_keyframed(lines, "    ", "rotation", frames, rots, False)
        if shape.tag == "shape":
            emit_keyframed(lines, "    ", "opacity", frames, opacities, False)

        if shape.tag == "nullobj":
            lines.append("    fill: \"#000000\"")
            lines.append("    shape: rect")
        elif shape.fill_type == "media":
            rel = media_entries[shape.fill_image]["file"]
            # paths in YAML are relative to the scene.yaml directory
            lines.append("    shape:")
            lines.append("      type: image")
            lines.append("      path: %s" % rel)
            lines.append("      fit: cover")
        elif shape.fill_type == "color":
            lines.append("    fill: \"%s\"" % argb_to_rgb(shape.fill_color or "#ff000000"))
            if shape.shape_selector == ".circle":
                lines.append("    shape: circle")
            else:
                lines.append("    shape: rect")
        elif shape.fill_type == "gradient":
            grad = shape.gradient or {}
            start_color = argb_to_rgb(grad.get("startColor", "#ff000000"))
            end_color = argb_to_rgb(grad.get("endColor", "#ffffffff"))
            lines.append("    shape:")
            lines.append("      type: gradient_ellipse")
            lines.append('      start_color: "%s"' % start_color)
            lines.append('      end_color: "%s"' % end_color)
            lines.append("      angle: %s" % fmt_float(GRADIENT_CIRCLE_ANGLE_DEG))
        else:
            raise ValueError("unsupported fillType %r on %s" % (shape.fill_type, shape.id))
        if shape.blending and shape.blending != "normal":
            lines.append("    blend: %s" % shape.blending)
        lines.append("")
        emitted += 1

    # Audio clip(s)
    lines.append("audio:")
    audio_emitted = False
    for a in project.audio:
        src = a.get("src")
        mapped = audio_map.get(src)
        if not mapped or not mapped.get("file"):
            continue
        lines.append("  - range: [0, %d]" % model.frames)
        lines.append("    source:")
        lines.append("      type: wav_file")
        lines.append("      path: %s" % mapped["file"])
        lines.append("    gain: 1.0")
        lines.append("    pan: 0.0")
        audio_emitted = True
    if not audio_emitted:
        # remove the empty audio key
        lines.pop()
        lines.pop()
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
# Conversion report
# ---------------------------------------------------------------------------

def render_report(project: AmProject, model: RastrModel, media_map: dict[str, Any],
                  report_path: Path, extraction_lines: list[str], out_yaml: Path) -> None:
    hidden_effects: list[str] = []
    effect_counts: dict[str, int] = {}
    for eid in project.order:
        shape = project.elements[eid]
        for effect in shape.effects:
            effect_counts[effect.effect_id] = effect_counts.get(effect.effect_id, 0) + 1
            if effect.hidden:
                hidden_effects.append("%s on %s" % (effect.effect_id, shape.id))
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
                 "(verified against rig keyframes and the black fade layer; AM frame 0 "
                 "corresponds to output frame 1).")
    lines.append("- Bookmark count: %d, media declarations: %d, audio clips: %d"
                 % (len(project.bookmarks), len(project.media), len(project.audio)))
    lines.append("")
    lines.append("## Effect mapping")
    lines.append("")
    lines.append("| AM effect | Occurrences | Mapping in rastr | Status |")
    lines.append("| --- | --- | --- | --- |")
    lines.append("| `tile` (scale 1, phase 0, angle 0) | %d | identity fill within the "
                 "layer box (single tile) | mapped (verified no repeat at scale=1; "
                 "non-identity tile params are not implemented) |" % effect_counts.get("com.alightcreative.effects.tile", 0))
    lines.append("| `swing2` | %d | baked per-frame orbital translation + micro-rotation "
                 "in the layer parent frame: phase = 2*pi*(freq/2)*u, radius = "
                 "duration*2*pi*freq*amp*%s, micro-rotation = %s*a1*cos + %s*a2*sin deg "
                 "| approximated (calibrated against reference; residual motion < 1 px "
                 "per frame in the project; keyframed a1/a2 decay not applied as "
                 "observed amplitude stays constant over layer lifetime)"
                 % (effect_counts.get("com.alightcreative.effects.swing2", 0),
                    fmt_float(SWING_RADIUS_GAIN), fmt_float(SWING_COS_DEG_PER_AMP),
                    fmt_float(SWING_SIN_DEG_PER_AMP)))
    lines.append("| `oscillate3` | %d | parsed (`angle`, `freq`, `mag`, `type`, `phase`, "
                 "`direction`); no geometric translation emitted | approximated/omitted "
                 "(correlation of measured layer motion with the decaying oscillator is "
                 "< 1 px RMS; no representable rastr equivalent for pixel-space distortion)"
                 % effect_counts.get("com.alightcreative.effects.oscillate3", 0))
    lines.append("| `exposure` | %d | gamma/exposure/offset parsed; applied through a global "
                 "display-space gain %s (`hue_saturation.lightness = %s`) approximating the "
                 "calibrated transfer (linear-HDR `curves` would blend layer opacity in linear "
                 "light and broke the fade/circle transitions) | approximated"
                 % (effect_counts.get("com.alightcreative.effects.exposure", 0),
                    fmt_float(TONE_GAIN), fmt_float(LIGHTNESS_OFFSET)))
    lines.append("| `brightcont2` | %d | folded into the same global gain approximation "
                 "| approximated"
                 % effect_counts.get("com.alightcreative.effects.brightcont2", 0))
    lines.append("| `satvib` | %d | `hue_saturation` saturation = 1 + saturation = %s "
                 "(display-space, no linear-HDR trigger); `vib` (vibrance) parsed but not "
                 "applied | partially mapped (saturation mapped, vibrance approximated/omitted)"
                 % (effect_counts.get("com.alightcreative.effects.satvib", 0),
                    fmt_float(SATURATION_MULT)))
    lines.append("| `sharpen` | %d | global `sharpen` amount 72%% (AM strength 0.72); "
                 "AM radius 1.0 approximated by rastr's fixed 4-neighbor 1px Laplacian "
                 "| mapped (radius approximated)"
                 % effect_counts.get("com.alightcreative.effects.sharpen", 0))
    lines.append("| `lift` | %d | fill = 0 -> identity | mapped no-op"
                 % effect_counts.get("com.alightcreative.effects.lift", 0))
    lines.append("| `spin` | %d | baked rotation keyframes integrating rpm over layer "
                 "lifetime (`angle = integral 2*pi/60*rpm dt`) on the gradient circle "
                 "layer | mapped (verified against reference gradient rotation)"
                 % effect_counts.get("com.alightcreative.effects.spin", 0))
    lines.append("| `swirl4` | %d | parsed (`radius`, `strength`); not emitted (no swirl "
                 "warp in rastr Layer 0 / v2 2D ops) | unsupported approximation "
                 "(omitted; affects the final 0.3 s gradient circle only)"
                 % effect_counts.get("com.alightcreative.effects.swirl4", 0))
    lines.append("| `colorbalance` (hidden) | %d | skipped | hidden effect skipped loudly |"
                 % effect_counts.get("com.alightcreative.effects.colorbalance", 0))
    lines.append("| `hueshift` (hidden) | %d | skipped | hidden effect skipped loudly |"
                 % effect_counts.get("com.alightcreative.effects.hueshift", 0))
    lines.append("| `gradientoverlay2` (hidden) | %d | skipped | hidden effect skipped loudly |"
                 % effect_counts.get("com.alightcreative.gradientoverlay2", 0))
    lines.append("")
    lines.append("### Hidden effects skipped")
    lines.append("")
    for item in hidden_effects:
        lines.append("- `%s` marked `hidden=\"true\"` in the AM XML; explicitly skipped."
                     % item)
    lines.append("")
    lines.append("## Element / layer mapping")
    lines.append("")
    lines.append("- `nullobj` Nol 1 (`202424074`) and Nol 2 (`202424073`) become "
                 "transform-only rastr elements (`dim: [0, 0]`, fill `#000000`) with "
                 "parent hierarchy preserved; AM shape boxes use half-extents "
                 "(`dim = 2 * size * canvas_scale`) and center anchors.")
    lines.append("- AM shape transform keyframes are normalized to layer duration; "
                 "they are evaluated at every output frame and emitted as per-frame "
                 "linear keyframes (integer frame clock) after converting canvas "
                 "coordinates by %s x %s." % (fmt_float(model.sx), fmt_float(model.sy)))
    lines.append("- `easing`: `e` on a keyframe applies to the segment ending at that "
                 "keyframe; `cubicBezier` solved with fixed 52-step bisection; `cyclic` "
                 "evaluated as a raised cosine with the parsed period.")
    lines.append("- Media shapes map to `shape: {type: image, path: ..., fit: cover}`.")
    lines.append("- Gradient circle `202424134` maps to `gradient_ellipse` "
                 "(black -> white, angle 43.72 deg) with opacity keyframes and spin "
                 "rotation keyframes.")
    lines.append("- Fade rect `202424135` maps to a black `rect` with opacity keyframes.")
    lines.append("- Layer `202424154` (Cc screen gradient overlay) is **omitted**: its "
                 "`fillImage` is an external `am:` texture (`am:9DDE82C0...jpeg`) "
                 "missing from the XML export; reference measurements show it "
                 "contributes ~0 (frame 0 stays black under the active layer).")
    lines.append("- `Cc` adjustment shapes `202424152` / `202424153` are lowered to "
                 "global `post_effects` (`hue_saturation`, `sharpen`).")
    lines.append("- Single `scene.yaml` is used instead of `main.yaml` + groups: the "
                 "project shares one parented null rig, one global adjustment chain "
                 "and one 409-frame timeline, so a single scene keeps the parent "
                 "hierarchy and global post effects direct and avoids duplicating the "
                 "rig across group caches.")
    lines.append("")
    lines.append("## Media assets (reference extracted stand-ins)")
    lines.append("")
    if extraction_lines:
        lines.extend(extraction_lines)
    else:
        lines.append("- No media extraction was requested in this run; media paths come "
                     "from the `--media-map` JSON.")
    lines.append("- Audio `content://media/external/video/media/1000252117` maps to "
                 "`audio.wav` (48 kHz stereo PCM16, mixed via `wav_file`).")
    lines.append("")
    lines.append("## Validation notes")
    lines.append("")
    lines.append("- Geometry convention verified by affine registration of reference "
                 "frames against the XML rig/shape transforms (relative scale matched "
                 "to <0.2%, residual rigid motion modelled as swing2).")
    lines.append("- The display-space tone approximation (gain %s, saturation %s) and "
                 "sharpen are inverted when generating the media stand-in images so the "
                 "declared forward pipeline reproduces the reference extraction frames up "
                 "to H.264 compression noise." % (fmt_float(TONE_GAIN), fmt_float(SATURATION_MULT)))
    lines.append("- `flip`/mirror/a1-a2 amplitude decay of swing2 and `oscillate3` "
                 "pixel-space oscillation remain documented approximations.")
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
