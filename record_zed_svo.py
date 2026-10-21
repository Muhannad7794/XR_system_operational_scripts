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

Run on the Jetson (over SSH, preferably inside tmux). The ZED camera can be
opened by only one process at a time, so the NDI streamer and the LiveLink
tracker must be stopped first.

    python3 record_zed_svo.py --exposure-ms 4 --gain 30 --wb 4500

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
    quit                 stop everything and exit

Output files (inside --out-dir)
-------------------------------
    <name>.svo2                 the recording
    <name>_timestamps.csv       one row per recorded frame (camera + host clock)
    <name>_events.csv           markers created with the `mark` command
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


# ---------------------------------------------------------------------------
# Recording session
# ---------------------------------------------------------------------------


class RecordingSession:
    """Owns the SVO file plus the timestamp and event logs of one recording."""

    def __init__(self, cam, out_dir, name, compression, bitrate, settings):
        self.cam = cam
        self.name = name
        self.svo_path = os.path.join(out_dir, f"{name}.svo2")
        self.ts_path = os.path.join(out_dir, f"{name}_timestamps.csv")
        self.ev_path = os.path.join(out_dir, f"{name}_events.csv")
        self.settings_path = os.path.join(out_dir, f"{name}_settings.json")
        self.start_wall = None
        self.frames = 0
        self.dropped_writes = 0
        self.camera_gaps = 0
        self._last_cam_ts = None
        self._ts_file = None
        self._ts_writer = None
        self._ev_file = None
        self._ev_writer = None

        params = sl.RecordingParameters(self.svo_path, compression, 0, bitrate)
        err = cam.enable_recording(params)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"enable_recording failed: {err}")

        self.start_wall = time.time()
        self._ts_file = open(self.ts_path, "w", newline="")
        self._ts_writer = csv.writer(self._ts_file)
        self._ts_writer.writerow(
            ["frame", "camera_timestamp_ns", "host_epoch_s", "exposure_pct", "gain"]
        )
        self._ev_file = open(self.ev_path, "w", newline="")
        self._ev_writer = csv.writer(self._ev_file)
        self._ev_writer.writerow(
            ["label", "frame", "camera_timestamp_ns", "host_epoch_s", "host_iso"]
        )
        with open(self.settings_path, "w") as f:
            json.dump(
                {
                    "started": datetime.now().isoformat(),
                    **settings.describe(),
                    "fps": settings.fps,
                    "compression": str(compression),
                    "bitrate_kbps": bitrate,
                },
                f,
                indent=2,
            )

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
            self._ts_file.flush()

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
        self._ev_file.flush()

    def close(self):
        self.cam.disable_recording()
        for f in (self._ts_file, self._ev_file):
            if f is not None:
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
    return {
        "clip_high": float(hist[250:].sum()) / total,
        "clip_low": float(hist[:6].sum()) / total,
        "mean_luma": float(gray.mean()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "hist": hist,
    }


def draw_overlay(bgr, lines, stats, rec_active):
    """Draw text lines and a luma histogram onto the preview frame."""
    h, w = bgr.shape[:2]
    pad = 6
    line_h = 22
    box_h = pad * 2 + line_h * len(lines)
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, bgr, 0.45, 0, bgr)
    for i, text in enumerate(lines):
        color = (0, 0, 255) if (i == 1 and rec_active) else (255, 255, 255)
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
    "auto | rec [name] | stop | mark [label] | snap | quit"
)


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
        if self.settings is not None and not self.args.keep_settings:
            try:
                self.settings.restore_auto()
                print("[INFO] Exposure, gain and white balance restored to automatic.")
            except RuntimeError as exc:
                print(f"[WARN] Could not restore automatic settings: {exc}")
        self.cam.close()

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
            )
        except (RuntimeError, OSError) as exc:
            self.session = None
            return f"recording failed: {exc}"
        return f"recording -> {self.session.svo_path}"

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
            if cmd in ("quit", "exit", "q"):
                self.running = False
                return "stopping"
        except (IndexError, ValueError):
            return f"bad arguments for '{cmd}'. {HELP_TEXT}"
        except RuntimeError as exc:
            return f"error: {exc}"
        return f"unknown command '{cmd}'. {HELP_TEXT}"

    def _applied(self):
        d = self.settings.describe()
        return (
            f"requested; camera reports exposure {d['exposure_ms']} ms "
            f"({d['shutter']} s, {d['exposure_pct']}%), gain {d['gain']}, "
            f"WB {d['wb_k']} K  (readback can lag a few frames)"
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

    def run(self):
        self.open_camera()
        info = self.cam.get_camera_information()
        print(
            f"[INFO] ZED serial {attr_value(info, 'serial_number')}, "
            f"{self.args.resolution} @ {self.args.fps} fps, depth OFF (images only)"
        )
        print(f"[INFO] {self._applied()}")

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
        prev_mat = sl.Mat()
        full_mat = sl.Mat()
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

            if preview_ok and self.frame_counter % self.args.preview_every == 0:
                self.cam.retrieve_image(
                    prev_mat, sl.VIEW.LEFT, sl.MEM.CPU, sl.Resolution(prev_w, prev_h)
                )
                bgr = cv2.cvtColor(prev_mat.get_data(), cv2.COLOR_BGRA2BGR)
                self.last_stats = luma_statistics(bgr)
                text = self.status_text()
                self.shared.update_status({"text": text})
                if server is not None:
                    d = self.settings.describe()
                    rec = self.session is not None
                    st = self.last_stats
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
                    ]
                    bgr = draw_overlay(bgr, lines, st, rec)
                    ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok:
                        self.shared.publish(jpg.tobytes(), {"text": text})

            if self.snap_requested:
                self.snap_requested = False
                self._save_snapshot(full_mat)

        if server is not None:
            server.shutdown()
        self.close_camera()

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
        description="ZED 2i SVO2 recorder with manual exposure and web preview."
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
