#!/usr/bin/env python3
"""
record_zed_svo.py
=================
Headless ZED 2i recorder for the spatial-calibration datasets.

Purpose
-------
Record an SVO2 file from the ZED 2i with MANUAL exposure, gain and white
balance, so that a short exposure time (little motion blur) can be forced
instead of relying on the camera's auto-exposure, which lengthens the
exposure in dim rooms. A live preview is served over HTTP so the image
can be monitored from any browser on the network while recording.

The preview carries two aids for the board-capture protocol:

  * Live ChArUco detection. The number of detected board corners, the marker
    resolution in pixels per module, the board distance and the board tilt
    are shown, so that a pose can be judged usable before it is recorded.
  * A Sony frame overlay. The outline of the Sony frame (with a 3x3 grid) is
    projected into the ZED image, so the board can be placed at the edges and
    corners of the Sony frame, which is the narrower of the two views.

Run on the Jetson (over SSH, preferably inside tmux). The ZED camera can be
opened by only one process at a time, so the NDI streamer and the LiveLink
tracker must be stopped first.

    python3 record_zed_svo.py --exposure-ms 4 --gain 30 --wb 4500 \\
        --calib spatial_calibration.json

Preview (from any machine on the same network):

    http://<jetson-ip>:8080

Exposure model
--------------
For the ZED 2i, VIDEO_SETTINGS.EXPOSURE is not a time. It is a percentage
(0-100) mapped linearly onto the range 0.17072 ms ... maximum, where the
maximum depends on the frame rate (19.97 ms at 15/30 fps, 10.84072 ms at
60 fps, 10.106624 ms at 100 fps). This script converts a requested time in
milliseconds to the nearest integer percentage and reports the exposure time
that is actually applied. One percentage step is about 0.2 ms at 30 fps, so
the achievable exposure times are quantised.

Board detection
---------------
Detection runs in a background thread on full-resolution left images (a
downscaled preview image would hide markers that are still detectable at full
resolution) at a limited rate, so the grab loop that feeds the SVO encoder is
never blocked. Board geometry defaults to the A3 board used by the pipeline
(11x8 squares, 28 mm squares, 21 mm markers, DICT_4X4_50, legacy pattern) and
is configurable for other boards. Detection is an approximation of the
pipeline's detector; the corner count is a guide, not a guarantee.

Sony frame overlay
------------------
The Sony frame boundary is back-projected onto a plane at a given depth in
front of the Sony camera and projected into the ZED image, using the Sony
intrinsics and the Sony-ZED extrinsics. The depth is the detected board
distance when a board is visible, otherwise a default depth (--overlay-depth,
`depth`).

Without a calibration file the geometry is manual: the Sony focal length
(--sony-fx), the measured position of the ZED lens relative to the Sony lens
(--sony-offset-cm) and a small rotation between the two cameras
(--sony-rot-deg). All three can be changed live (sonyfx, sonyoff, sonyrot).
A spatial_calibration.json (--calib) replaces them, but it is valid only for
the Sony zoom range, SteadyShot and lens settings it was recorded with.
The overlay ignores Sony lens distortion and is exact only on the plane at the
chosen depth; objects at other depths are displaced by parallax.

Tint (green-magenta)
--------------------
The ZED SDK offers no tint control; white balance moves the colour along the
blue-orange axis only. `tint` applies a green gain to the live preview so a
purple cast can be judged and corrected by eye. It does not change the camera
or the recorded SVO. The gain is stored in <name>_settings.json.

Console commands (typed in the SSH terminal, or sent from the web page)
-----------------------------------------------------------------------
    help                 list commands
    status               print current settings and recording state
    exp <ms>             set exposure time in milliseconds (e.g. exp 4)
    expp <percent>       set exposure as a percentage 0-100
    gain <0-100>         set gain
    wb <2800-6500>       set white-balance temperature in Kelvin
    auto                 return exposure, gain and white balance to automatic
    rec [name]           start an SVO2 recording (optional file stem)
    stop                 stop the recording
    mark [label]         write a labelled time marker to the events log
    snap                 save a full-resolution PNG of the left image
    detect on|off        enable or disable live board detection
    overlay on|off       show or hide the Sony frame overlay
    sonyfx <pixels>      set the Sony focal length (pixels) used by the overlay
    sonyoff <l> <a> <b>  ZED lens position relative to the Sony lens in cm:
                         to the left of, above, behind (negative = opposite)
    sonyrot <rx> <ry> <rz>  rotation of the ZED relative to the Sony in degrees
                         (rx > 0: ZED pitched up, ry > 0: ZED yawed right)
    sony                 print the current overlay geometry
    depth <metres>       default depth of the overlay plane (no board visible)
    tint <percent>       preview green gain, e.g. tint 30 (more green, less purple)
    tint auto            estimate the green gain from the current preview
    tint off             remove the preview tint correction
    quit                 stop everything and exit

Output files (inside --out-dir)
-------------------------------
    <name>.svo2                 the recording
    <name>_timestamps.csv       one row per recorded frame (camera + host clock)
    <name>_events.csv           markers created with the `mark` command
    <name>_board.csv            one row per board detection while recording
    <name>_settings.json        camera settings applied during the recording
    snap_<time>.png             snapshots
"""

import argparse
import csv
import json
import os
import queue
import shutil
import signal
import socket
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pyzed.sl as sl

try:
    import cv2
except ImportError:  # the preview and snapshots need OpenCV
    cv2 = None


# ---------------------------------------------------------------------------
# Exposure model (ZED 2i, from the Stereolabs VIDEO_SETTINGS documentation)
# ---------------------------------------------------------------------------

EXPOSURE_MIN_MS = 0.17072
EXPOSURE_MAX_MS_BY_FPS = {15: 19.97, 30: 19.97, 60: 10.84072, 100: 10.106624}


def exposure_max_ms(fps):
    """Maximum exposure time (ms) selectable at the given frame rate."""
    if fps in EXPOSURE_MAX_MS_BY_FPS:
        return EXPOSURE_MAX_MS_BY_FPS[fps]
    return 19.97 if fps <= 30 else 10.84072


def percent_to_ms(percent, fps):
    """Convert the 0-100 EXPOSURE setting to an exposure time in ms."""
    hi = exposure_max_ms(fps)
    return EXPOSURE_MIN_MS + (hi - EXPOSURE_MIN_MS) * percent / 100.0


def ms_to_percent(ms, fps):
    """Convert an exposure time in ms to the nearest integer 0-100 setting."""
    hi = exposure_max_ms(fps)
    pct = (ms - EXPOSURE_MIN_MS) / (hi - EXPOSURE_MIN_MS) * 100.0
    return int(round(min(100.0, max(0.0, pct))))


def attr_value(obj, name):
    """Read an SDK attribute that is exposed either as a property or a method."""
    value = getattr(obj, name)
    return value() if callable(value) else value


# ---------------------------------------------------------------------------
# Configuration tables
# ---------------------------------------------------------------------------

RESOLUTIONS = {
    "2k": sl.RESOLUTION.HD2K,
    "1080": sl.RESOLUTION.HD1080,
    "720": sl.RESOLUTION.HD720,
    "vga": sl.RESOLUTION.VGA,
}

COMPRESSIONS = {
    "h265": sl.SVO_COMPRESSION_MODE.H265,
    "h264": sl.SVO_COMPRESSION_MODE.H264,
    "h265_lossless": sl.SVO_COMPRESSION_MODE.H265_LOSSLESS,
    "lossless": sl.SVO_COMPRESSION_MODE.LOSSLESS,
}

WB_MIN_K, WB_MAX_K, WB_STEP_K = 2800, 6500, 100

# Nominal ZED 2i rectified left intrinsics at 1920x1080, used only when neither
# the SDK nor a calibration file provides them.
NOMINAL_ZED_K = {
    "fx": 1048.57,
    "fy": 1048.57,
    "cx": 978.75,
    "cy": 544.03,
    "w": 1920,
    "h": 1080,
}

# Sony image size is fixed by the HDMI capture path.
SONY_IMAGE_SIZE = (1920, 1080)

# Default Sony overlay geometry, used when no calibration file is given.
# The focal length is valid ONLY for the current Sony set-up (16 mm end of the
# PZ 16-50 lens, optical zoom only, SteadyShot off, 1080p HDMI output). It was
# estimated from the width and height of the LED wall in a Sony frame and in a
# ZED frame, and should be confirmed with the `sonyfx` command.
DEFAULT_SONY_FX = 1350.0
# Physical position of the ZED left lens relative to the Sony lens, in cm,
# viewed from behind the rig: (to the left of the Sony, above the Sony,
# behind the Sony). Measured by hand, lens centre to lens centre.
DEFAULT_SONY_OFFSET_CM = (7.4, 10.5, 5.0)
# Rotation of the ZED frame into the Sony frame as a rotation vector in degrees
# (same convention as `rotation_degrees` in spatial_calibration.json).
# rx > 0: the ZED is pitched up relative to the Sony; ry > 0: yawed to the right;
# rz: roll. Estimated from the LED wall position in both views (about +-1 deg).
DEFAULT_SONY_ROT_DEG = (4.2, 0.55, 0.0)

# Green-gain limits of the preview tint correction, in percent.
TINT_MIN_PCT, TINT_MAX_PCT = -50.0, 200.0

# Colours (BGR) used by the preview overlays.
COLOR_OK = (80, 200, 80)
COLOR_WARN = (0, 180, 255)
COLOR_BAD = (60, 60, 255)
COLOR_INFO = (255, 255, 0)
COLOR_TEXT = (255, 255, 255)
COLOR_MUTED = (170, 170, 170)


# ---------------------------------------------------------------------------
# Shared state between the camera loop and the HTTP server
# ---------------------------------------------------------------------------


class SharedState:
    """Thread-safe container for the latest preview frame and status."""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = None
        self.jpeg_id = 0
        self.status = {}

    def publish(self, jpeg_bytes, status):
        with self.cond:
            self.jpeg = jpeg_bytes
            self.jpeg_id += 1
            self.status = status
            self.cond.notify_all()

    def update_status(self, status):
        with self.cond:
            self.status = status

    def wait_frame(self, last_id, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.jpeg_id != last_id, timeout=timeout)
            return self.jpeg_id, self.jpeg

    def get_status(self):
        with self.cond:
            return dict(self.status)


# ---------------------------------------------------------------------------
# Camera control
# ---------------------------------------------------------------------------


class CameraSettings:
    """Applies and reads back manual exposure, gain and white balance."""

    def __init__(self, cam, fps):
        self.cam = cam
        self.fps = fps
        self.exposure_pct = None
        self.gain = None
        self.wb_k = None
        self.auto = True
        self._cache = None
        self._cache_time = 0.0

    def _invalidate(self):
        self._cache = None

    def _set(self, setting, value):
        err = self.cam.set_camera_settings(setting, int(value))
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"set_camera_settings({setting}, {value}) failed: {err}")
        self._invalidate()

    def _get(self, setting):
        err, value = self.cam.get_camera_settings(setting)
        if err != sl.ERROR_CODE.SUCCESS:
            return None
        return value

    def enter_manual(self):
        """Disable automatic exposure/gain and white balance."""
        self._set(sl.VIDEO_SETTINGS.AEC_AGC, 0)
        self._set(sl.VIDEO_SETTINGS.WHITEBALANCE_AUTO, 0)
        self.auto = False

    def set_exposure_pct(self, pct):
        pct = int(min(100, max(0, round(pct))))
        self._set(sl.VIDEO_SETTINGS.EXPOSURE, pct)
        self.exposure_pct = pct
        self.auto = False

    def set_exposure_ms(self, ms):
        self.set_exposure_pct(ms_to_percent(ms, self.fps))

    def set_gain(self, gain):
        gain = int(min(100, max(0, round(gain))))
        self._set(sl.VIDEO_SETTINGS.GAIN, gain)
        self.gain = gain
        self.auto = False

    def set_wb(self, kelvin):
        kelvin = int(round(kelvin / WB_STEP_K) * WB_STEP_K)
        kelvin = min(WB_MAX_K, max(WB_MIN_K, kelvin))
        self._set(sl.VIDEO_SETTINGS.WHITEBALANCE_TEMPERATURE, kelvin)
        self.wb_k = kelvin

    def restore_auto(self):
        """Return exposure, gain and white balance to automatic control."""
        self._set(sl.VIDEO_SETTINGS.AEC_AGC, 1)
        self._set(sl.VIDEO_SETTINGS.WHITEBALANCE_AUTO, 1)
        self.auto = True

    def read_back(self):
        """Values reported by the camera (may lag the request by a few frames)."""
        return {
            "exposure_pct": self._get(sl.VIDEO_SETTINGS.EXPOSURE),
            "gain": self._get(sl.VIDEO_SETTINGS.GAIN),
            "wb_k": self._get(sl.VIDEO_SETTINGS.WHITEBALANCE_TEMPERATURE),
            "aec_agc": self._get(sl.VIDEO_SETTINGS.AEC_AGC),
            "wb_auto": self._get(sl.VIDEO_SETTINGS.WHITEBALANCE_AUTO),
        }

    def describe(self, max_age_s=1.0):
        """Settings reported by the camera; cached to avoid per-frame USB reads."""
        now = time.time()
        if self._cache is not None and now - self._cache_time < max_age_s:
            return self._cache
        self._cache = self._describe_uncached()
        self._cache_time = now
        return self._cache

    def _describe_uncached(self):
        rb = self.read_back()
        pct = rb["exposure_pct"]
        ms = percent_to_ms(pct, self.fps) if pct is not None else float("nan")
        return {
            "mode": "AUTO" if rb["aec_agc"] else "MANUAL",
            "exposure_pct": pct,
            "exposure_ms": round(ms, 2),
            "shutter": f"1/{int(round(1000.0 / ms))}" if ms and ms > 0 else "n/a",
            "gain": rb["gain"],
            "wb_k": rb["wb_k"],
            "wb_auto": bool(rb["wb_auto"]),
        }


class TintCorrection:
    """Green-magenta correction applied to the PREVIEW image only.

    White balance on the ZED moves the colour along one axis only (blue to
    orange, through the single colour-temperature value). A purple or magenta
    cast is an error on the other axis (too little green relative to red and
    blue), which the SDK exposes no control for. This class multiplies the green
    channel of the preview by a gain so that the image can be judged by eye.

    It does not change the camera, the SVO file or the board detection: those
    use the uncorrected image. The gain is written to the settings file of each
    recording so that the same correction can be re-applied to extracted frames.
    """

    def __init__(self, percent=0.0):
        self.percent = 0.0
        self._lut = None
        self.set_percent(percent)

    @property
    def active(self):
        return abs(self.percent) > 1e-9

    @property
    def green_gain(self):
        return 1.0 + self.percent / 100.0

    def set_percent(self, percent):
        """Set the green gain as a percentage change (+30 means green x 1.30)."""
        self.percent = float(min(TINT_MAX_PCT, max(TINT_MIN_PCT, percent)))
        table = np.arange(256, dtype=np.float32) * self.green_gain
        self._lut = np.clip(np.rint(table), 0, 255).astype(np.uint8)

    def set_from_channel_means(self, mean_bgr):
        """Gray-world estimate of the green gain from mean (B, G, R) values.

        The gain makes the mean green equal to the mean of red and blue. Only
        the green-magenta axis is touched; the blue-orange axis stays with the
        camera's white-balance temperature.
        """
        b, g, r = (float(v) for v in mean_bgr)
        if g <= 1.0:
            raise ValueError("green channel too dark to estimate a gain")
        self.set_percent(((r + b) / 2.0 / g - 1.0) * 100.0)

    def apply(self, bgr):
        """Return the image with the green gain applied (the input is not modified)."""
        if not self.active:
            return bgr
        out = bgr.copy()
        out[:, :, 1] = cv2.LUT(np.ascontiguousarray(bgr[:, :, 1]), self._lut)
        return out


def read_zed_intrinsics(cam):
    """Rectified left-camera intrinsics reported by the SDK, or None."""
    try:
        info = cam.get_camera_information()
        cfg = attr_value(info, "camera_configuration")
        calib = attr_value(cfg, "calibration_parameters")
        left = attr_value(calib, "left_cam")
        res = attr_value(cfg, "resolution")
        return {
            "fx": float(attr_value(left, "fx")),
            "fy": float(attr_value(left, "fy")),
            "cx": float(attr_value(left, "cx")),
            "cy": float(attr_value(left, "cy")),
            "w": int(attr_value(res, "width")),
            "h": int(attr_value(res, "height")),
        }
    except Exception:  # SDK attribute layout differs between versions
        return None


# ---------------------------------------------------------------------------
# Sony frame geometry (projection of the Sony frame into the ZED image)
# ---------------------------------------------------------------------------


def rotation_from_degrees(rvec_deg):
    """Rotation matrix from a rotation vector given in degrees (Rodrigues formula)."""
    rvec = np.radians(np.asarray(rvec_deg, dtype=np.float64).reshape(3))
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return np.eye(3)
    k = rvec / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * (kx @ kx)


def rotation_to_degrees(matrix):
    """Rotation vector in degrees of a rotation matrix (inverse of the above)."""
    m = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    cos_a = np.clip((np.trace(m) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos_a))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:  # rotation by ~180 degrees; the axis is not needed for display
        return np.array([np.degrees(angle), 0.0, 0.0])
    return np.degrees(angle) * axis / norm


class SonyView:
    """Projects the Sony frame boundary and 3x3 grid into the ZED image.

    Conventions: OpenCV camera frames (x right, y down, z forward), metres.
    The extrinsics follow the pipeline file: X_sony = R @ X_zed + T, so T is the
    position of the ZED origin (its left lens) expressed in the Sony frame.
    """

    def __init__(self, sony_k, sony_size, zed_k, rotation, translation, source):
        self.fx = float(sony_k["fx"])
        self.fy = float(sony_k["fy"])
        self.cx = float(sony_k["cx"])
        self.cy = float(sony_k["cy"])
        self.w, self.h = sony_size
        self.zed = zed_k
        self.R = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        self.T = np.asarray(translation, dtype=np.float64).reshape(3)
        self.source = source

    def set_fx(self, fx):
        """Change the Sony focal length; the aspect ratio of the pixels is kept."""
        ratio = self.fy / self.fx
        self.fx = float(fx)
        self.fy = float(fx) * ratio

    def set_offset_cm(self, left, above, behind):
        """Set T from the physical offset of the ZED lens relative to the Sony lens.

        left / above / behind are positive when the ZED lens is to the left of,
        above, and behind the Sony lens, seen from behind the rig. In the Sony
        frame (x right, y down, z forward) this is T = (-left, -above, -behind).
        """
        self.T = -np.array([left, above, behind], dtype=np.float64) / 100.0

    def offset_cm(self):
        """Current (left, above, behind) offset in cm; inverse of set_offset_cm."""
        return tuple(float(v) for v in (-self.T * 100.0))

    def set_rotation_deg(self, rx, ry, rz):
        """Set R from a rotation vector in degrees (ZED frame into Sony frame)."""
        self.R = rotation_from_degrees([rx, ry, rz])

    def rotation_deg(self):
        return tuple(float(v) for v in rotation_to_degrees(self.R))

    def describe(self):
        left, above, behind = self.offset_cm()
        rx, ry, rz = self.rotation_deg()
        return (
            f"fx {self.fx:.0f} px | ZED lens {left:+.1f} cm left, {above:+.1f} cm "
            f"above, {behind:+.1f} cm behind the Sony | rotation {rx:+.2f} "
            f"{ry:+.2f} {rz:+.2f} deg (pitch-up, yaw-right, roll) | {self.source}"
        )

    def zed_point_to_sony(self, p_zed):
        """Sony pixel (u, v) and Sony-frame depth of a 3D point in the ZED frame."""
        p = self.R @ np.asarray(p_zed, dtype=np.float64) + self.T
        if p[2] <= 1e-6:
            return None
        return (
            self.fx * p[0] / p[2] + self.cx,
            self.fy * p[1] / p[2] + self.cy,
            float(p[2]),
        )

    def sony_pixels_to_zed(self, uv, depth):
        """Project Sony pixels, placed on the plane z = depth, into the ZED image."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        pts_s = np.empty((len(uv), 3))
        pts_s[:, 0] = (uv[:, 0] - self.cx) / self.fx * depth
        pts_s[:, 1] = (uv[:, 1] - self.cy) / self.fy * depth
        pts_s[:, 2] = depth
        pts_z = (pts_s - self.T) @ self.R  # R^T @ (X_s - T), applied row-wise
        if np.any(pts_z[:, 2] <= 1e-3):
            return None
        out = np.empty((len(uv), 2))
        out[:, 0] = self.zed["fx"] * pts_z[:, 0] / pts_z[:, 2] + self.zed["cx"]
        out[:, 1] = self.zed["fy"] * pts_z[:, 1] / pts_z[:, 2] + self.zed["cy"]
        return out

    def rect_outline(self, u0, v0, u1, v1, depth, samples=24):
        """Closed outline of a Sony-pixel rectangle, as ZED pixels."""
        t = np.linspace(0.0, 1.0, samples, endpoint=False)
        edges = [
            np.stack([u0 + (u1 - u0) * t, np.full_like(t, v0)], axis=1),
            np.stack([np.full_like(t, u1), v0 + (v1 - v0) * t], axis=1),
            np.stack([u1 - (u1 - u0) * t, np.full_like(t, v1)], axis=1),
            np.stack([np.full_like(t, u0), v1 - (v1 - v0) * t], axis=1),
        ]
        return self.sony_pixels_to_zed(np.concatenate(edges), depth)

    def line(self, p0, p1, depth, samples=24):
        """Open polyline between two Sony pixels, as ZED pixels."""
        t = np.linspace(0.0, 1.0, samples)[:, None]
        pts = np.asarray(p0)[None, :] * (1 - t) + np.asarray(p1)[None, :] * t
        return self.sony_pixels_to_zed(pts, depth)

    def cell_of(self, u, v):
        """Zero-based (row, column) of the 3x3 Sony grid cell, or None if outside."""
        if not (0 <= u < self.w and 0 <= v < self.h):
            return None
        return int(3 * v / self.h), int(3 * u / self.w)

    def geometry(self, depth):
        """Outline, grid lines and the cell outlines at the given depth."""
        w, h = self.w, self.h
        outline = self.rect_outline(0, 0, w, h, depth)
        grid = []
        for k in (1, 2):
            grid.append(self.line((w * k / 3.0, 0), (w * k / 3.0, h), depth))
            grid.append(self.line((0, h * k / 3.0), (w, h * k / 3.0), depth))
        return {"outline": outline, "grid": grid}

    def cell_outline(self, row, col, depth):
        w, h = self.w, self.h
        return self.rect_outline(
            col * w / 3.0,
            row * h / 3.0,
            (col + 1) * w / 3.0,
            (row + 1) * h / 3.0,
            depth,
        )


def build_sony_view(args, zed_k):
    """Create the SonyView from a calibration file, falling back to defaults."""
    sony_k = {
        "fx": DEFAULT_SONY_FX,
        "fy": DEFAULT_SONY_FX,
        "cx": SONY_IMAGE_SIZE[0] / 2.0,
        "cy": SONY_IMAGE_SIZE[1] / 2.0,
    }
    view = SonyView(sony_k, SONY_IMAGE_SIZE, zed_k, np.eye(3), np.zeros(3), "manual")
    view.set_offset_cm(*args.sony_offset_cm)
    view.set_rotation_deg(*args.sony_rot_deg)
    if args.calib:
        try:
            with open(args.calib) as f:
                calib = json.load(f)
            km = calib["sony_camera_runtime"]["camera_matrix"]
            view = SonyView(
                {"fx": km[0][0], "fy": km[1][1], "cx": km[0][2], "cy": km[1][2]},
                SONY_IMAGE_SIZE,
                zed_k,
                calib["extrinsics"]["rotation_matrix_3x3"],
                calib["extrinsics"]["translation_metres"],
                os.path.basename(args.calib),
            )
            print(
                "[WARN] A calibration file is used for the overlay. It is only valid "
                "if it was produced with the same Sony zoom range, SteadyShot and "
                "lens settings as the current ones."
            )
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f"[WARN] Calibration file not usable ({exc}); using manual geometry.")
    if args.sony_fx is not None:
        view.set_fx(args.sony_fx)
        view.source += f", fx set to {args.sony_fx:.0f}"
    return view


# ---------------------------------------------------------------------------
# Live ChArUco board detection
# ---------------------------------------------------------------------------


class BoardDetector:
    """ChArUco detection and pose estimation in a background thread.

    Frames are submitted with submit(); a frame is accepted only when the
    worker is idle, so a slow detection never queues work and never blocks the
    caller. The most recent result is available through latest().
    """

    def __init__(self, cfg, zed_k, min_corners, min_marker_rate=0.03):
        self.cfg = cfg
        self.zed_k = zed_k
        self.min_corners = min_corners
        dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, cfg["dictionary"])
        )
        self.board = cv2.aruco.CharucoBoard(
            size=(cfg["cols"], cfg["rows"]),
            squareLength=cfg["square_mm"] / 1000.0,
            markerLength=cfg["marker_mm"] / 1000.0,
            dictionary=dictionary,
        )
        if hasattr(self.board, "setLegacyPattern"):
            self.board.setLegacyPattern(cfg["legacy"])
        det_params = cv2.aruco.DetectorParameters()
        det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det_params.minMarkerPerimeterRate = min_marker_rate
        self.detector = cv2.aruco.CharucoDetector(
            self.board, cv2.aruco.CharucoParameters(), det_params
        )
        try:
            self.modules = int(dictionary.markerSize) + 2
        except AttributeError:
            self.modules = 6
        self.total_corners = (cfg["cols"] - 1) * (cfg["rows"] - 1)
        self.board_corners_3d = np.asarray(
            self.board.getChessboardCorners(), dtype=np.float64
        ).reshape(-1, 3)
        self.center_3d = np.array(
            [
                cfg["cols"] * cfg["square_mm"] / 2000.0,
                cfg["rows"] * cfg["square_mm"] / 2000.0,
                0.0,
            ]
        )
        self.K = np.array(
            [[zed_k["fx"], 0, zed_k["cx"]], [0, zed_k["fy"], zed_k["cy"]], [0, 0, 1.0]]
        )

        self._cond = threading.Condition()
        self._job = None
        self._busy = False
        self._stop = False
        self._latest = None
        self._seq = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # -- thread plumbing ----------------------------------------------------

    @property
    def idle(self):
        with self._cond:
            return not self._busy and self._job is None

    def submit(self, gray, meta):
        """Queue one grayscale frame; returns False if the worker is busy."""
        with self._cond:
            if self._busy or self._job is not None:
                return False
            self._job = (gray, meta)
            self._cond.notify()
            return True

    def latest(self):
        """(sequence number, most recent result or None)."""
        with self._cond:
            return self._seq, self._latest

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify()
        self._thread.join(timeout=2.0)

    def _run(self):
        while True:
            with self._cond:
                while self._job is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                gray, meta = self._job
                self._job = None
                self._busy = True
            try:
                result = self._detect(gray, meta)
            except cv2.error:
                result = None
            with self._cond:
                self._latest = result
                self._seq += 1
                self._busy = False

    # -- detection and pose -------------------------------------------------

    def _detect(self, gray, meta):
        corners, ids, marker_corners, marker_ids = self.detector.detectBoard(gray)
        n = 0 if corners is None else len(corners)
        result = {
            "t": time.time(),
            "meta": meta,
            "n_corners": n,
            "n_markers": 0 if marker_ids is None else len(marker_ids),
            "total_corners": self.total_corners,
            "usable": n >= self.min_corners,
            "module_px": None,
            "z_m": None,
            "tilt_deg": None,
            "corners_uv": None,
            "center_zed": None,
        }
        if n == 0:
            return result
        result["corners_uv"] = corners.reshape(-1, 2)

        if marker_corners is not None and len(marker_corners) > 0:
            sides = []
            for mc in marker_corners:
                quad = np.asarray(mc).reshape(4, 2)
                sides.append(
                    np.mean(
                        [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]
                    )
                )
            result["module_px"] = float(np.mean(sides)) / self.modules

        if n >= 6:
            obj = self.board_corners_3d[ids.flatten()]
            try:
                ok, rvec, tvec = cv2.solvePnP(
                    obj,
                    corners.reshape(-1, 2).astype(np.float64),
                    self.K,
                    None,
                    flags=cv2.SOLVEPNP_IPPE,
                )
            except cv2.error:
                ok = False
            if ok:
                rot, _ = cv2.Rodrigues(rvec)
                center = rot @ self.center_3d + tvec.reshape(3)
                normal_z = abs(
                    float(rot[2, 2])
                )  # board normal against the optical axis
                result["z_m"] = float(center[2])
                result["tilt_deg"] = float(np.degrees(np.arccos(min(1.0, normal_z))))
                result["center_zed"] = center
        return result


# ---------------------------------------------------------------------------
# Recording session
# ---------------------------------------------------------------------------


class RecordingSession:
    """Owns the SVO file plus the timestamp, event and board logs of one recording."""

    def __init__(self, cam, out_dir, name, compression, bitrate, settings, extra=None):
        self.cam = cam
        self.name = name
        self.svo_path = os.path.join(out_dir, f"{name}.svo2")
        self.ts_path = os.path.join(out_dir, f"{name}_timestamps.csv")
        self.ev_path = os.path.join(out_dir, f"{name}_events.csv")
        self.board_path = os.path.join(out_dir, f"{name}_board.csv")
        self.settings_path = os.path.join(out_dir, f"{name}_settings.json")
        self.start_wall = None
        self.frames = 0
        self.dropped_writes = 0
        self.camera_gaps = 0
        self._last_cam_ts = None
        self._files = []
        self._ts_writer = None
        self._ev_writer = None
        self._board_writer = None

        params = sl.RecordingParameters(self.svo_path, compression, 0, bitrate)
        err = cam.enable_recording(params)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"enable_recording failed: {err}")

        self.start_wall = time.time()
        self._ts_writer = self._open_csv(
            self.ts_path,
            ["frame", "camera_timestamp_ns", "host_epoch_s", "exposure_pct", "gain"],
        )
        self._ev_writer = self._open_csv(
            self.ev_path,
            ["label", "frame", "camera_timestamp_ns", "host_epoch_s", "host_iso"],
        )
        self._board_writer = self._open_csv(
            self.board_path,
            [
                "recorded_frame",
                "camera_timestamp_ns",
                "n_corners",
                "n_markers",
                "module_px",
                "z_m",
                "tilt_deg",
                "sony_row",
                "sony_col",
            ],
        )
        with open(self.settings_path, "w") as f:
            json.dump(
                {
                    "started": datetime.now().isoformat(),
                    **settings.describe(),
                    "fps": settings.fps,
                    "compression": str(compression),
                    "bitrate_kbps": bitrate,
                    **(extra or {}),
                },
                f,
                indent=2,
            )

    def _open_csv(self, path, header):
        handle = open(path, "w", newline="")
        self._files.append(handle)
        writer = csv.writer(handle)
        writer.writerow(header)
        return writer

    def on_frame(self, cam_ts_ns, frame_period_ns, exposure_pct, gain):
        """Log one grabbed frame; called once per successful grab."""
        self._ts_writer.writerow(
            [self.frames, cam_ts_ns, f"{time.time():.6f}", exposure_pct, gain]
        )
        if self._last_cam_ts is not None and frame_period_ns:
            if cam_ts_ns - self._last_cam_ts > 1.5 * frame_period_ns:
                self.camera_gaps += 1
        self._last_cam_ts = cam_ts_ns
        status = self.cam.get_recording_status()
        if not attr_value(status, "status"):
            self.dropped_writes += 1
        self.frames += 1
        if self.frames % 60 == 0:
            self._files[0].flush()

    def log_board(self, result, cell):
        """Append one board detection (taken while this session was recording)."""
        meta = result["meta"]
        fmt = lambda v, p: "" if v is None else f"{v:.{p}f}"
        self._board_writer.writerow(
            [
                meta.get("recorded_frame", ""),
                meta.get("camera_timestamp_ns", ""),
                result["n_corners"],
                result["n_markers"],
                fmt(result["module_px"], 2),
                fmt(result["z_m"], 3),
                fmt(result["tilt_deg"], 1),
                "" if cell is None else cell[0] + 1,
                "" if cell is None else cell[1] + 1,
            ]
        )
        self._files[2].flush()

    def mark(self, label, cam_ts_ns):
        now = time.time()
        self._ev_writer.writerow(
            [
                label,
                self.frames,
                cam_ts_ns,
                f"{now:.6f}",
                datetime.fromtimestamp(now).isoformat(),
            ]
        )
        self._files[1].flush()

    def close(self):
        self.cam.disable_recording()
        for f in self._files:
            f.flush()
            f.close()

    @property
    def elapsed(self):
        return time.time() - self.start_wall


# ---------------------------------------------------------------------------
# Preview rendering
# ---------------------------------------------------------------------------


def luma_statistics(bgr):
    """Return clipping fractions, histogram and a relative sharpness index."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256)
    total = float(gray.size)
    # Channel means over pixels that are neither crushed nor clipped; used for
    # the automatic tint estimate.
    mask = cv2.inRange(gray, 15, 240)
    chan_means = cv2.mean(bgr, mask=mask)[:3] if cv2.countNonZero(mask) > 0 else None
    return {
        "clip_high": float(hist[250:].sum()) / total,
        "clip_low": float(hist[:6].sum()) / total,
        "mean_luma": float(gray.mean()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "hist": hist,
        "chan_means": chan_means,
    }


def draw_overlay(bgr, lines, stats, rec_active):
    """Draw text lines and a luma histogram onto the preview frame.

    Each entry of `lines` is either a string or a (string, BGR colour) tuple.
    """
    h, w = bgr.shape[:2]
    pad = 6
    line_h = 22
    box_h = pad * 2 + line_h * len(lines)
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, bgr, 0.45, 0, bgr)
    for i, entry in enumerate(lines):
        if isinstance(entry, tuple):
            text, color = entry
        else:
            text = entry
            color = (0, 0, 255) if (i == 1 and rec_active) else COLOR_TEXT
        cv2.putText(
            bgr,
            text,
            (pad, pad + line_h * (i + 1) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )

    # Luma histogram in the lower-left corner (log-scaled so small peaks show).
    hist = stats["hist"].astype(np.float64)
    hist = np.log1p(hist)
    hist = hist / hist.max() if hist.max() > 0 else hist
    hw, hh = 256, 70
    x0, y0 = pad, h - pad - hh
    cv2.rectangle(bgr, (x0 - 2, y0 - 2), (x0 + hw + 2, y0 + hh + 2), (0, 0, 0), -1)
    for i in range(256):
        bar = int(hist[i] * hh)
        if bar > 0:
            cv2.line(
                bgr, (x0 + i, y0 + hh), (x0 + i, y0 + hh - bar), (220, 220, 220), 1
            )
    cv2.line(bgr, (x0 + 250, y0), (x0 + 250, y0 + hh), (0, 0, 255), 1)
    cv2.line(bgr, (x0 + 5, y0), (x0 + 5, y0 + hh), (255, 128, 0), 1)
    return bgr


def draw_polyline(bgr, pts, scale, color, thickness=1, closed=False):
    """Draw a polyline given in full-resolution pixels onto the scaled preview."""
    if pts is None or len(pts) < 2:
        return
    arr = np.round(np.asarray(pts) * scale).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(bgr, [arr], closed, color, thickness, cv2.LINE_AA)


def draw_sony_overlay(bgr, scale, view, depth, active_cell):
    """Sony frame outline, 3x3 grid and (optionally) the occupied grid cell."""
    geo = view.geometry(depth)
    if geo["outline"] is None:
        return False
    if active_cell is not None:
        cell = view.cell_outline(active_cell[0], active_cell[1], depth)
        if cell is not None:
            tint = bgr.copy()
            pts = np.round(cell * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(tint, [pts], COLOR_INFO)
            cv2.addWeighted(tint, 0.22, bgr, 0.78, 0, bgr)
    for line in geo["grid"]:
        draw_polyline(bgr, line, scale, COLOR_INFO, 1)
    draw_polyline(bgr, geo["outline"], scale, COLOR_INFO, 2, closed=True)
    return True


def draw_board_corners(bgr, scale, result, color):
    """Mark the detected board corners on the scaled preview."""
    if result is None or result["corners_uv"] is None:
        return
    for u, v in result["corners_uv"]:
        cv2.circle(
            bgr,
            (int(round(u * scale)), int(round(v * scale))),
            3,
            color,
            -1,
            cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# HTTP server (preview + minimal control page)
# ---------------------------------------------------------------------------

INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>ZED recorder</title>
<style>
body{margin:0;background:#111;color:#ddd;font-family:system-ui,sans-serif}
#wrap{display:flex;flex-direction:column;height:100vh}
#view{flex:1;min-height:0;text-align:center;background:#000}
#view img{max-width:100%;max-height:100%;object-fit:contain}
#bar{padding:8px 12px;background:#1b1b1b;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
button{padding:6px 12px;border:0;border-radius:4px;background:#333;color:#eee;cursor:pointer}
button.rec{background:#a22}
input{width:70px;padding:4px;background:#222;color:#eee;border:1px solid #444;border-radius:4px}
input#c{width:220px}
#st{font-family:ui-monospace,monospace;font-size:13px;white-space:pre-wrap}
#msg{color:#8c8}
</style></head><body><div id="wrap">
<div id="view"><img src="/stream"></div>
<div id="bar">
 <button class="rec" onclick="cmd('rec')">REC</button>
 <button onclick="cmd('stop')">STOP</button>
 <button onclick="cmd('mark sync')">MARK</button>
 <button onclick="cmd('snap')">SNAP</button>
 exp ms <input id="e" value="4"><button onclick="cmd('exp '+e.value)">set</button>
 gain <input id="g" value="30"><button onclick="cmd('gain '+g.value)">set</button>
 wb K <input id="w" value="4500"><button onclick="cmd('wb '+w.value)">set</button>
 <button onclick="cmd('auto')">AUTO</button>
 tint % <input id="t" value="0"><button onclick="cmd('tint '+t.value)">set</button>
 <button onclick="cmd('tint auto')">tint auto</button>
 <button onclick="cmd('tint off')">tint off</button>
</div>
<div id="bar">
 <button onclick="cmd('overlay on')">Sony frame on</button>
 <button onclick="cmd('overlay off')">off</button>
 <button onclick="cmd('detect on')">Board detect on</button>
 <button onclick="cmd('detect off')">off</button>
 command <input id="c" placeholder="e.g. sonyfx 1900"
   onkeydown="if(event.key==='Enter'){cmd(c.value)}">
 <span id="msg"></span>
</div>
<div id="bar"><div id="st"></div></div>
</div>
<script>
async function cmd(c){
  const r = await fetch('/cmd?c='+encodeURIComponent(c));
  const j = await r.json(); document.getElementById('msg').textContent = j.msg;
}
async function poll(){
  try{
    const r = await fetch('/status'); const s = await r.json();
    document.getElementById('st').textContent = s.text || '';
  }catch(e){}
  setTimeout(poll, 500);
}
poll();
</script></body></html>
"""


def make_handler(shared, command_queue):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass  # keep the SSH terminal free of per-request noise

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self._send(200, "text/html; charset=utf-8", INDEX_HTML.encode())
            elif url.path == "/status":
                self._send(
                    200, "application/json", json.dumps(shared.get_status()).encode()
                )
            elif url.path == "/cmd":
                text = parse_qs(url.query).get("c", [""])[0]
                reply = queue.Queue(maxsize=1)
                command_queue.put((text, reply))
                try:
                    msg = reply.get(timeout=3.0)
                except queue.Empty:
                    msg = "no reply (camera loop busy)"
                self._send(200, "application/json", json.dumps({"msg": msg}).encode())
            elif url.path == "/stream":
                self._stream()
            else:
                self._send(404, "text/plain", b"not found")

        def _stream(self):
            self.send_response(200)
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_id = -1
            try:
                while True:
                    last_id, jpeg = shared.wait_frame(last_id)
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

    return Handler


def local_ip():
    """Best-effort local IP address (no packet is actually sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return socket.gethostname()
    finally:
        s.close()


# ---------------------------------------------------------------------------
# Command handling
# ---------------------------------------------------------------------------

HELP_TEXT = (
    "commands: status | exp <ms> | expp <pct> | gain <0-100> | wb <2800-6500> | "
    "auto | rec [name] | stop | mark [label] | snap | detect on|off | "
    "overlay on|off | sonyfx <px> | sonyoff <left> <above> <behind> (cm) | "
    "sonyrot <rx> <ry> <rz> (deg) | sony | depth <m> | "
    "tint <percent>|auto|off | quit"
)

BOARD_RESULT_MAX_AGE_S = 1.0


class Recorder:
    """Main application: camera loop, command execution, preview publishing."""

    def __init__(self, args):
        self.args = args
        self.cam = sl.Camera()
        self.shared = SharedState()
        self.commands = queue.Queue()
        self.settings = None
        self.session = None
        self.fps = args.fps
        self.running = True
        self.grab_failures = 0
        self.cam_ts_ns = 0
        self.last_stats = None
        self.frame_counter = 0
        self.live_fps = 0.0
        self.snap_requested = False
        self.detector = None
        self.sony = None
        self.detect_enabled = not args.no_detect
        self.overlay_enabled = not args.no_overlay
        self.overlay_depth = args.overlay_depth
        self.zed_k = None
        self.tint = TintCorrection(args.tint)
        self._last_submit = 0.0
        self._last_logged_seq = 0
        os.makedirs(args.out_dir, exist_ok=True)

    # -- camera lifecycle ---------------------------------------------------

    def open_camera(self):
        init = sl.InitParameters()
        init.camera_resolution = RESOLUTIONS[self.args.resolution]
        init.camera_fps = self.args.fps
        init.depth_mode = sl.DEPTH_MODE.NONE  # depth is computed offline from the SVO
        err = self.cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            print(f"[ERROR] Camera failed to open: {err}")
            print(
                "        Another process may hold the camera "
                "(zed_ndi_streamer.py, ZED_livelink_mono, a previous recorder)."
            )
            sys.exit(1)

        self.settings = CameraSettings(self.cam, self.args.fps)
        try:
            # Automatic exposure must be disabled immediately after opening,
            # otherwise the manual value is overridden by the auto-exposure loop.
            self.settings.enter_manual()
            if self.args.exposure_pct is not None:
                self.settings.set_exposure_pct(self.args.exposure_pct)
            else:
                self.settings.set_exposure_ms(self.args.exposure_ms)
            self.settings.set_gain(self.args.gain)
            self.settings.set_wb(self.args.wb)
        except RuntimeError as exc:
            print(f"[ERROR] Could not apply manual settings: {exc}")
            self.cam.close()
            sys.exit(1)

    def close_camera(self):
        if self.session is not None:
            self.stop_recording()
        if self.detector is not None:
            self.detector.close()
        if self.settings is not None and not self.args.keep_settings:
            try:
                self.settings.restore_auto()
                print("[INFO] Exposure, gain and white balance restored to automatic.")
            except RuntimeError as exc:
                print(f"[WARN] Could not restore automatic settings: {exc}")
        self.cam.close()

    # -- geometry and detection set-up ---------------------------------------

    def init_geometry(self):
        """Create the board detector and the Sony frame projection."""
        self.zed_k = read_zed_intrinsics(self.cam)
        if self.zed_k is None:
            self.zed_k = dict(NOMINAL_ZED_K)
            print(
                "[WARN] ZED intrinsics not readable from the SDK; nominal 1080p "
                "values are used for pose and overlay."
            )
        if cv2 is None or not hasattr(cv2, "aruco"):
            self.detect_enabled = False
            print("[WARN] cv2.aruco not available: board detection disabled.")
        else:
            cfg = {
                "cols": self.args.board_cols,
                "rows": self.args.board_rows,
                "square_mm": self.args.square_mm,
                "marker_mm": self.args.marker_mm,
                "dictionary": self.args.aruco_dict,
                "legacy": self.args.legacy_pattern,
            }
            try:
                self.detector = BoardDetector(
                    cfg, self.zed_k, self.args.min_corners, self.args.min_marker_rate
                )
                print(
                    f"[INFO] Board detection: {cfg['cols']}x{cfg['rows']} squares, "
                    f"{cfg['square_mm']} mm / {cfg['marker_mm']} mm, "
                    f"{cfg['dictionary']}, {self.detector.total_corners} inner "
                    f"corners, {self.args.detect_hz} Hz, "
                    f"{'ON' if self.detect_enabled else 'OFF'}"
                )
            except (AttributeError, cv2.error) as exc:
                self.detector = None
                self.detect_enabled = False
                print(f"[WARN] Board detector could not be created ({exc}).")
        self.sony = build_sony_view(self.args, self.zed_k)
        print(
            f"[INFO] Sony frame overlay {'ON' if self.overlay_enabled else 'OFF'}: "
            f"{self.sony.describe()}"
        )

    # -- recording ----------------------------------------------------------

    def start_recording(self, name=None):
        if self.session is not None:
            return "already recording"
        free_gb = shutil.disk_usage(self.args.out_dir).free / 1e9
        if free_gb < self.args.min_free_gb:
            return (
                f"refused: only {free_gb:.1f} GB free (limit {self.args.min_free_gb})"
            )
        name = name or datetime.now().strftime("rec_%Y%m%d_%H%M%S")
        try:
            self.session = RecordingSession(
                self.cam,
                self.args.out_dir,
                name,
                COMPRESSIONS[self.args.compression],
                self.args.bitrate,
                self.settings,
                extra=self._session_metadata(),
            )
        except (RuntimeError, OSError) as exc:
            self.session = None
            return f"recording failed: {exc}"
        return f"recording -> {self.session.svo_path}"

    def _session_metadata(self):
        """Preview tint and overlay geometry, stored in the settings file."""
        meta = {
            "preview_tint_green_percent": round(self.tint.percent, 2),
            "preview_tint_note": "applied to the live preview only; the SVO is uncorrected",
        }
        if self.sony is not None:
            left, above, behind = self.sony.offset_cm()
            meta["sony_overlay"] = {
                "fx": round(self.sony.fx, 1),
                "zed_lens_left_above_behind_cm": [
                    round(left, 2),
                    round(above, 2),
                    round(behind, 2),
                ],
                "rotation_deg": [round(v, 3) for v in self.sony.rotation_deg()],
                "source": self.sony.source,
            }
        return meta

    def stop_recording(self):
        if self.session is None:
            return "not recording"
        s = self.session
        self.session = None
        s.close()
        msg = (
            f"stopped: {s.frames} frames, {s.elapsed:.1f} s, "
            f"unwritten frames {s.dropped_writes}, camera timestamp gaps {s.camera_gaps}"
        )
        return msg + f"\n  file: {s.svo_path}"

    # -- commands -----------------------------------------------------------

    def execute(self, line):
        parts = line.strip().split()
        if not parts:
            return ""
        cmd, rest = parts[0].lower(), parts[1:]
        try:
            if cmd in ("help", "?"):
                return HELP_TEXT
            if cmd == "status":
                return self.status_text()
            if cmd == "exp":
                self.settings.set_exposure_ms(float(rest[0]))
                return self._applied()
            if cmd == "expp":
                self.settings.set_exposure_pct(float(rest[0]))
                return self._applied()
            if cmd == "gain":
                self.settings.set_gain(float(rest[0]))
                return self._applied()
            if cmd == "wb":
                self.settings.set_wb(float(rest[0]))
                return self._applied()
            if cmd == "auto":
                self.settings.restore_auto()
                return "automatic exposure, gain and white balance enabled"
            if cmd == "rec":
                return self.start_recording(rest[0] if rest else None)
            if cmd == "stop":
                return self.stop_recording()
            if cmd == "mark":
                if self.session is None:
                    return "marker ignored: not recording"
                label = " ".join(rest) if rest else "mark"
                self.session.mark(label, self.cam_ts_ns)
                return f"marker '{label}' at frame {self.session.frames}"
            if cmd == "snap":
                self.snap_requested = True
                return "snapshot queued"
            if cmd == "detect":
                return self._toggle_detect(rest[0].lower())
            if cmd == "overlay":
                flag = self._parse_flag(rest[0])
                self.overlay_enabled = flag
                return f"Sony frame overlay {'on' if flag else 'off'}"
            if cmd == "sonyfx":
                value = float(rest[0])
                if not 300.0 <= value <= 6000.0:
                    return "sonyfx must be between 300 and 6000 pixels"
                self.sony.set_fx(value)
                return f"Sony focal length set to {value:.0f} px (overlay only)"
            if cmd == "sonyoff":
                left, above, behind = (float(v) for v in rest[:3])
                if max(abs(left), abs(above), abs(behind)) > 100.0:
                    return "sonyoff needs three values in cm, each within +-100"
                self.sony.set_offset_cm(left, above, behind)
                return f"overlay offset: {self.sony.describe()}"
            if cmd == "sonyrot":
                rx, ry, rz = (float(v) for v in rest[:3])
                if max(abs(rx), abs(ry), abs(rz)) > 30.0:
                    return "sonyrot needs three angles in degrees, each within +-30"
                self.sony.set_rotation_deg(rx, ry, rz)
                return f"overlay rotation: {self.sony.describe()}"
            if cmd == "sony":
                return self.sony.describe()
            if cmd == "tint":
                return self._set_tint(rest[0].lower())
            if cmd == "depth":
                value = float(rest[0])
                if not 0.2 <= value <= 10.0:
                    return "depth must be between 0.2 and 10 metres"
                self.overlay_depth = value
                return f"default overlay depth set to {value:.2f} m"
            if cmd in ("quit", "exit", "q"):
                self.running = False
                return "stopping"
        except (IndexError, ValueError):
            return f"bad arguments for '{cmd}'. {HELP_TEXT}"
        except RuntimeError as exc:
            return f"error: {exc}"
        return f"unknown command '{cmd}'. {HELP_TEXT}"

    @staticmethod
    def _parse_flag(word):
        word = word.lower()
        if word in ("on", "1", "true"):
            return True
        if word in ("off", "0", "false"):
            return False
        raise ValueError(word)

    def _set_tint(self, word):
        """Handle `tint <percent>`, `tint auto` and `tint off`."""
        if word in ("off", "reset"):
            self.tint.set_percent(0.0)
            return "preview tint correction off"
        if word == "auto":
            means = self.last_stats["chan_means"] if self.last_stats else None
            if means is None:
                return (
                    "tint auto: no usable preview frame yet (or the image is clipped)"
                )
            try:
                self.tint.set_from_channel_means(means)
            except ValueError as exc:
                return f"tint auto failed: {exc}"
            b, g, r = means
            return (
                f"tint auto: green gain {self.tint.green_gain:.2f} "
                f"({self.tint.percent:+.0f}%) from channel means "
                f"R {r:.0f} G {g:.0f} B {b:.0f}; preview only"
            )
        self.tint.set_percent(float(word))
        return (
            f"preview green gain {self.tint.green_gain:.2f} "
            f"({self.tint.percent:+.0f}%); preview only, the SVO is not changed"
        )

    def _toggle_detect(self, word):
        flag = self._parse_flag(word)
        if flag and self.detector is None:
            return (
                "board detection is unavailable (cv2.aruco missing or detector failed)"
            )
        self.detect_enabled = flag
        return f"board detection {'on' if flag else 'off'}"

    def _applied(self):
        d = self.settings.describe()
        return (
            f"requested; camera reports exposure {d['exposure_ms']} ms "
            f"({d['shutter']} s, {d['exposure_pct']}%), gain {d['gain']}, "
            f"WB {d['wb_k']} K  (readback can lag a few frames)"
        )

    # -- board and overlay summaries ----------------------------------------

    def current_board(self):
        """Latest board result if it is recent enough, else None."""
        if self.detector is None or not self.detect_enabled:
            return None
        _, result = self.detector.latest()
        if result is None or time.time() - result["t"] > BOARD_RESULT_MAX_AGE_S:
            return None
        return result

    def sony_cell_of(self, result):
        """Sony grid cell of the board centre, and the Sony-frame depth, or (None, None)."""
        if result is None or result["center_zed"] is None or self.sony is None:
            return None, None
        proj = self.sony.zed_point_to_sony(result["center_zed"])
        if proj is None:
            return None, None
        u, v, depth = proj
        return self.sony.cell_of(u, v), depth

    def board_line(self, result):
        """Text and colour of the board summary line."""
        if not self.detect_enabled or self.detector is None:
            return "BOARD detection off", COLOR_MUTED
        if result is None:
            return "BOARD not detected", COLOR_BAD
        n, total = result["n_corners"], result["total_corners"]
        parts = [f"BOARD {n}/{total} corners"]
        if result["module_px"] is not None:
            parts.append(f"module {result['module_px']:.1f}px")
        if result["z_m"] is not None:
            parts.append(f"z {result['z_m']:.2f}m")
        if result["tilt_deg"] is not None:
            parts.append(f"tilt {result['tilt_deg']:.0f}deg")
        cell, _ = self.sony_cell_of(result)
        if cell is not None:
            parts.append(f"Sony cell R{cell[0] + 1}C{cell[1] + 1}")
        elif result["center_zed"] is not None:
            parts.append("centre outside Sony frame")
        if n < self.args.min_corners:
            color = COLOR_BAD
        elif n < 0.5 * total:
            color = COLOR_WARN
        else:
            color = COLOR_OK
        return "  ".join(parts), color

    def sony_line(self, depth, from_board):
        if self.sony is None:
            return "SONY overlay unavailable", COLOR_MUTED
        if not self.overlay_enabled:
            return "SONY overlay off", COLOR_MUTED
        basis = "board" if from_board else "default"
        return (
            f"SONY frame at {depth:.2f}m ({basis})  fx {self.sony.fx:.0f}  "
            f"[{self.sony.source}]",
            COLOR_INFO,
        )

    def tint_line(self):
        if not self.tint.active:
            return "TINT off (preview shows the raw colours)", COLOR_MUTED
        return (
            f"TINT green x{self.tint.green_gain:.2f} ({self.tint.percent:+.0f}%)  "
            "preview only; SVO uncorrected",
            COLOR_MUTED,
        )

    def status_text(self):
        d = self.settings.describe()
        lines = [
            f"mode {d['mode']} | exposure {d['exposure_ms']} ms ({d['shutter']} s, "
            f"{d['exposure_pct']}%) | gain {d['gain']} | WB {d['wb_k']} K"
            + (" (auto)" if d["wb_auto"] else ""),
            f"fps {self.live_fps:.1f} (target {self.fps})",
        ]
        if self.session is not None:
            s = self.session
            lines.append(
                f"REC {s.name}  {s.elapsed:6.1f} s  frames {s.frames}  "
                f"unwritten {s.dropped_writes}  gaps {s.camera_gaps}"
            )
        else:
            lines.append("not recording")
        if self.last_stats is not None:
            st = self.last_stats
            lines.append(
                f"clip high {st['clip_high']*100:.2f}%  low {st['clip_low']*100:.2f}%  "
                f"mean luma {st['mean_luma']:.0f}  sharpness idx {st['sharpness']:.0f}"
            )
        result = self.current_board()
        lines.append(self.board_line(result)[0])
        _, depth = self.sony_cell_of(result)
        lines.append(self.sony_line(depth or self.overlay_depth, depth is not None)[0])
        if self.sony is not None:
            lines.append("sony overlay: " + self.sony.describe())
        lines.append(self.tint_line()[0])
        free_gb = shutil.disk_usage(self.args.out_dir).free / 1e9
        lines.append(f"disk free {free_gb:.1f} GB")
        return "\n".join(lines)

    # -- main loop ----------------------------------------------------------

    def drain_commands(self):
        while True:
            try:
                line, reply = self.commands.get_nowait()
            except queue.Empty:
                return
            msg = self.execute(line)
            if reply is None:
                if msg:
                    print(msg, flush=True)
            else:
                reply.put(msg)

    def _maybe_submit_detection(self, det_mat):
        """Hand a full-resolution grayscale frame to the detector at a limited rate."""
        if not self.detect_enabled or self.detector is None:
            return
        now = time.time()
        if now - self._last_submit < 1.0 / self.args.detect_hz:
            return
        if not self.detector.idle:
            return
        self.cam.retrieve_image(det_mat, sl.VIEW.LEFT)
        gray = cv2.cvtColor(det_mat.get_data(), cv2.COLOR_BGRA2GRAY)
        meta = {
            "camera_timestamp_ns": self.cam_ts_ns,
            "recorded_frame": self.session.frames if self.session else None,
        }
        if self.detector.submit(gray, meta):
            self._last_submit = now

    def _log_new_detection(self):
        """Write each new detection to the board log while a recording is active."""
        if self.detector is None or self.session is None:
            return
        seq, result = self.detector.latest()
        if seq == self._last_logged_seq or result is None:
            self._last_logged_seq = seq
            return
        self._last_logged_seq = seq
        if result["meta"].get("recorded_frame") is None:
            return  # detection was taken before the recording started
        cell, _ = self.sony_cell_of(result)
        self.session.log_board(result, cell)

    def run(self):
        self.open_camera()
        info = self.cam.get_camera_information()
        print(
            f"[INFO] ZED serial {attr_value(info, 'serial_number')}, "
            f"{self.args.resolution} @ {self.args.fps} fps, depth OFF (images only)"
        )
        print(f"[INFO] {self._applied()}")
        self.init_geometry()

        preview_ok = cv2 is not None
        if not preview_ok:
            print("[WARN] OpenCV not found: preview and snapshots are disabled.")
        server = None
        if preview_ok and not self.args.no_preview:
            server = ThreadingHTTPServer(
                (self.args.host, self.args.port),
                make_handler(self.shared, self.commands),
            )
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(
                f"[INFO] Preview and controls: http://{local_ip()}:{self.args.port}  "
                "(no authentication; trusted network only)"
            )
        threading.Thread(target=self._stdin_loop, daemon=True).start()
        print(HELP_TEXT, flush=True)

        runtime = sl.RuntimeParameters()
        prev_w = self.args.preview_width
        prev_h = int(round(prev_w * 9 / 16))
        scale = prev_w / float(self.zed_k["w"])
        prev_mat = sl.Mat()
        full_mat = sl.Mat()
        det_mat = sl.Mat()
        frame_period_ns = int(1e9 / self.fps)
        fps_t0, fps_n = time.time(), 0

        while self.running:
            self.drain_commands()
            if self.cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                self.grab_failures += 1
                if self.grab_failures > 300:
                    print("[ERROR] Camera stopped delivering frames.")
                    break
                time.sleep(0.01)
                continue
            self.grab_failures = 0
            self.cam_ts_ns = self.cam.get_timestamp(
                sl.TIME_REFERENCE.IMAGE
            ).get_nanoseconds()
            self.frame_counter += 1
            fps_n += 1
            if time.time() - fps_t0 >= 1.0:
                self.live_fps = fps_n / (time.time() - fps_t0)
                fps_t0, fps_n = time.time(), 0

            if self.session is not None:
                self.session.on_frame(
                    self.cam_ts_ns,
                    frame_period_ns,
                    self.settings.exposure_pct,
                    self.settings.gain,
                )

            if preview_ok:
                self._maybe_submit_detection(det_mat)
                self._log_new_detection()

            if preview_ok and self.frame_counter % self.args.preview_every == 0:
                self.cam.retrieve_image(
                    prev_mat, sl.VIEW.LEFT, sl.MEM.CPU, sl.Resolution(prev_w, prev_h)
                )
                bgr = cv2.cvtColor(prev_mat.get_data(), cv2.COLOR_BGRA2BGR)
                self.last_stats = luma_statistics(bgr)  # statistics use the raw colours
                bgr = self.tint.apply(bgr)
                text = self.status_text()
                self.shared.update_status({"text": text})
                if server is not None:
                    self._publish_preview(bgr, scale, text)

            if self.snap_requested:
                self.snap_requested = False
                self._save_snapshot(full_mat)

        if server is not None:
            server.shutdown()
        self.close_camera()

    def _publish_preview(self, bgr, scale, text):
        """Compose the overlays and publish one JPEG preview frame."""
        d = self.settings.describe()
        rec = self.session is not None
        st = self.last_stats
        result = self.current_board()
        cell, board_depth = self.sony_cell_of(result)
        depth = board_depth if board_depth is not None else self.overlay_depth

        if self.overlay_enabled and self.sony is not None:
            draw_sony_overlay(bgr, scale, self.sony, depth, cell)
        board_text, board_color = self.board_line(result)
        draw_board_corners(bgr, scale, result, board_color)

        lines = [
            f"EXP {d['exposure_ms']} ms ({d['shutter']} s)  GAIN {d['gain']}  "
            f"WB {d['wb_k']} K  {d['mode']}   {self.live_fps:.1f} fps",
            (
                (
                    f"REC {self.session.name}  {self.session.elapsed:6.1f} s  "
                    f"frames {self.session.frames}  gaps {self.session.camera_gaps}"
                )
                if rec
                else "not recording"
            ),
            f"clip hi {st['clip_high']*100:.2f}%  lo {st['clip_low']*100:.2f}%  "
            f"luma {st['mean_luma']:.0f}  sharp {st['sharpness']:.0f}",
            (board_text, board_color),
            self.sony_line(depth, board_depth is not None),
        ]
        if self.tint.active:
            lines.append(self.tint_line())
        bgr = draw_overlay(bgr, lines, st, rec)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            self.shared.publish(jpg.tobytes(), {"text": text})

    def _save_snapshot(self, full_mat):
        path = os.path.join(
            self.args.out_dir, datetime.now().strftime("snap_%Y%m%d_%H%M%S.png")
        )
        self.cam.retrieve_image(full_mat, sl.VIEW.LEFT)
        if cv2 is not None:
            cv2.imwrite(path, cv2.cvtColor(full_mat.get_data(), cv2.COLOR_BGRA2BGR))
        else:
            full_mat.write(path)
        print(f"[INFO] snapshot saved: {path}", flush=True)

    def _stdin_loop(self):
        while self.running:
            try:
                line = sys.stdin.readline()
            except (OSError, ValueError):
                return
            if not line:  # stdin closed (e.g. started without a terminal)
                return
            self.commands.put((line, None))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="ZED 2i SVO2 recorder with manual exposure, web preview, "
        "live board detection and a Sony frame overlay."
    )
    exp = p.add_mutually_exclusive_group()
    exp.add_argument(
        "--exposure-ms",
        type=float,
        default=4.0,
        help="exposure time in ms (default 4.0, about 1/250 s)",
    )
    exp.add_argument(
        "--exposure-pct",
        type=float,
        default=None,
        help="raw EXPOSURE setting 0-100 (overrides --exposure-ms)",
    )
    p.add_argument("--gain", type=float, default=30, help="gain 0-100 (default 30)")
    p.add_argument(
        "--wb",
        type=float,
        default=4500,
        help="white-balance temperature in K, 2800-6500 (default 4500)",
    )
    p.add_argument(
        "--tint",
        type=float,
        default=0.0,
        help="preview-only green gain in percent (e.g. 30 = green x1.30) to "
        "counter a purple/magenta cast; the SVO is not affected",
    )
    p.add_argument("--resolution", choices=RESOLUTIONS, default="1080")
    p.add_argument("--fps", type=int, default=30, choices=[15, 30, 60, 100])
    p.add_argument(
        "--compression",
        choices=COMPRESSIONS,
        default="h265",
        help="SVO compression (h265_lossless is roughly 25x larger)",
    )
    p.add_argument(
        "--bitrate",
        type=int,
        default=0,
        help="H264/H265 bitrate in kbps; 0 = SDK default for the resolution",
    )
    p.add_argument("--out-dir", default=os.path.expanduser("~/zed_recordings"))
    p.add_argument("--host", default="0.0.0.0", help="preview server bind address")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument(
        "--no-preview",
        action="store_true",
        help="disable the HTTP preview (console only)",
    )
    p.add_argument("--preview-width", type=int, default=960)
    p.add_argument(
        "--preview-every",
        type=int,
        default=3,
        help="publish one preview frame every N grabbed frames",
    )
    p.add_argument(
        "--min-free-gb",
        type=float,
        default=10.0,
        help="refuse to start a recording below this free disk space",
    )
    p.add_argument(
        "--keep-settings",
        action="store_true",
        help="do not restore automatic exposure/white balance on exit",
    )

    board = p.add_argument_group("board detection")
    board.add_argument(
        "--no-detect",
        action="store_true",
        help="start with live board detection switched off",
    )
    board.add_argument(
        "--detect-hz",
        type=float,
        default=4.0,
        help="maximum board detection rate (default 4 Hz)",
    )
    board.add_argument(
        "--min-corners",
        type=int,
        default=15,
        help="corner count below which a view is shown as unusable",
    )
    board.add_argument(
        "--min-marker-rate",
        type=float,
        default=0.03,
        help="minimum marker perimeter relative to the longer image side "
        "(OpenCV default 0.03; a marker side below about 14 px at "
        "1920 px width is ignored at that value)",
    )
    board.add_argument("--board-cols", type=int, default=11)
    board.add_argument("--board-rows", type=int, default=8)
    board.add_argument("--square-mm", type=float, default=28.0)
    board.add_argument("--marker-mm", type=float, default=21.0)
    board.add_argument("--aruco-dict", default="DICT_4X4_50")
    board.add_argument(
        "--legacy-pattern",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="legacy ChArUco layout (required for calib.io boards)",
    )

    sony = p.add_argument_group("Sony frame overlay")
    sony.add_argument(
        "--calib",
        default=None,
        help="spatial_calibration.json for Sony intrinsics and extrinsics "
        "(only valid for the Sony settings it was recorded with; "
        "overrides --sony-offset-cm and --sony-rot-deg)",
    )
    sony.add_argument(
        "--sony-fx",
        type=float,
        default=None,
        help=f"Sony focal length in pixels (default {DEFAULT_SONY_FX:.0f} "
        "when no calibration file is given)",
    )
    sony.add_argument(
        "--sony-offset-cm",
        type=float,
        nargs=3,
        default=list(DEFAULT_SONY_OFFSET_CM),
        metavar=("LEFT", "ABOVE", "BEHIND"),
        help="position of the ZED left lens relative to the Sony lens in cm: "
        "to the left of, above and behind the Sony, seen from behind "
        "the rig (default %(default)s)",
    )
    sony.add_argument(
        "--sony-rot-deg",
        type=float,

        nargs=3,
        default=list(DEFAULT_SONY_ROT_DEG),
        metavar=("RX", "RY", "RZ"),
        help="rotation vector of the ZED frame into the Sony frame in "
        "degrees; RX>0 = ZED pitched up relative to the Sony, "
        "RY>0 = yawed right, RZ = roll (default %(default)s)",
    )
    sony.add_argument(
        "--overlay-depth",
        type=float,
        default=1.0,
        help="overlay plane depth in metres when no board is visible",
    )
    sony.add_argument(
        "--no-overlay",
        action="store_true",
        help="start with the Sony frame overlay switched off",
    )
    return p.parse_args()


def main():
    args = parse_args()
    app = Recorder(args)

    def _stop(*_):
        app.running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    app.run()


if __name__ == "__main__":
    main()
