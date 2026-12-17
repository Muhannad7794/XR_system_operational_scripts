"""
zed_ndi_streamer.py

Jetson-side publisher for the distributed VP/AR pipeline. One process owns
the ZED 2i and produces every output from the same grab() call.

Responsibilities
----------------
1. Opens the ZED 2i directly (USB, or an SVO file for offline tests) and runs
   NEURAL depth, positional tracking and body tracking in a single SDK
   instance. Depth is computed once per frame and shared by all modules.
2. Sends camera pose and body packets over UDP to the Unreal Engine ZED
   LiveLink plugin. The packet format is identical to the Stereolabs
   ZED_livelink_mono sender (see "LiveLink packets"), which this script
   replaces.
3. Retrieves the per-pixel depth map, removes unreliable pixels (confidence
   gating), encodes the result as an 8-bit grayscale BGRA frame and publishes
   it over NDI as "ZED_Depth_Stream". Every NDI frame carries the ZED image
   capture time as its NDI timecode.

All outputs of one frame carry the same capture timestamp (ZED
TIME_REFERENCE.IMAGE, Jetson system clock, nanoseconds since the Unix epoch).

Configuration
-------------
Camera, tracking and UDP settings are read from ZEDLiveLinkConfig.json (same
keys as the former ZED_livelink_mono sender). Depth refinement settings are
command-line arguments (see --help).

Units and coordinate system
---------------------------
The camera runs in MILLIMETER with COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP, the
same convention as ZED_livelink_mono, so pose and body values are sent without
conversion. The depth range arguments stay in metres and are converted to
millimetres once at startup for the depth encoder. The 8-bit codes on the NDI
stream are unit-free, so the Unreal Engine materials are unaffected.

Hole filling is NOT performed here. Removed pixels are marked explicitly in
the stream (see "Encoding") and the receiving renderer fills them on the GPU.
This keeps the Jetson CPU cost and the added latency of the fill at zero.

Threaded pipeline
-----------------
Three stages run in parallel, so a new frame can enter the pipeline as soon
as the camera delivers it instead of waiting for the previous frame to be
processed and sent:

    capture (main thread) : grab, retrieve depth, copy into a pooled buffer
    process thread        : encode to 8-bit codes, pack to BGRA
    send thread           : NDI send

The stages are connected by bounded queues holding QUEUE_DEPTH frames. When a
stage falls behind, the oldest waiting frame is dropped, so latency stays
bounded and the capture thread never blocks. Frame buffers come from
preallocated pools, so no large array is allocated per frame.

The capture thread keeps the camera grab rate. It produces the outputs of each
frame in order of priority: camera pose packet, then depth map, then body
packets. Waiting for the body model therefore never delays the camera pose or
the depth of the same frame. It does delay the next grab() call, so with a
person in view the loop rate is limited by the body model.

Python threads share one interpreter lock. grab() and retrieve_measure() in
pyzed release it, and NumPy releases it during heavy array work. The
synchronous NDI send call does not release it, so the send thread can delay
the other threads for the duration of each send. The optional --async-send
flag shortens that interval by using the asynchronous send call.

LiveLink packets
----------------
Per successful grab(), in order of priority:
    one camera pose packet (role 1, Camera), sent before the depth map is
    retrieved, then one packet per tracked body, sent only when the body data
    is new (role 2, Animation), after the depth frame has been queued.
Field names, enum values and the order of the packets follow
ZED_livelink_mono, including the field name "global_root_posititon" expected
by the Unreal Engine plugin. NaN values are sent as 0.

Encoding
--------
Every output pixel is one 8-bit code, written to the B, G and R channels
(alpha is 255):

    code 0 .. CODE_MAX_VALID (235)   valid depth, linear between --depth-min
                                     (code 0) and --depth-max (code 235).
                                     Depth outside the range is clamped, and
                                     +inf (beyond the sensor range) is valid
                                     far depth, i.e. code 235.
    code CODE_INVALID (255)          no usable depth: the pixel was removed by
                                     the confidence gate or the sensor found no
                                     stereo correspondence (NaN).

Codes 236 .. 254 are never produced. They form a guard band so that small
value changes caused by video compression in the transport cannot turn a valid
code into the invalid code. The receiver treats every code above
CODE_INVALID_THRESHOLD (245) as invalid.

Valid far depth and invalid depth are deliberately different codes. A receiver
can therefore tell "something is far away" from "the sensor does not know",
which is needed for the fill to behave correctly in rooms of any size.

The renderer must use the same depth range and the same code layout. The
startup banner prints the values to enter in Unreal Engine.

Depth refinement (occlusion pipeline, stage 1)
----------------------------------------------
Confidence gating:
    The ZED SDK assigns every depth pixel a confidence value in [1, 100],
    where a lower value means a more reliable measurement. Pixels whose
    confidence exceeds RuntimeParameters.confidence_threshold are removed
    (returned as NaN). The SDK default is 95. A threshold of 50 matches the
    gate validated offline on the recorded datasets, where it removes
    silhouette edges, gaps between limbs and torso, and persistent
    unreliable regions on the body.

Console commands (type the command and press Enter in the streamer terminal)
----------------------------------------------------------------------------
    b          Toggle bypass. Bypass restores the original behaviour:
               SDK default confidence (95).
    c <0-100>  Set the confidence threshold while running.
    h          Print this list.

Timing log (every TIMING_INTERVAL_S seconds)
--------------------------------------------
    capture / sent   Frames per second leaving the camera loop and the NDI
                     sender. "sent" is the rate seen by the compositor.
    dropped a/b      Frames discarded before the process stage (a) and
                     before the send stage (b). Non-zero values mean a stage
                     is slower than the camera rate.
    grab+retrieve, process, send
                     Mean/maximum duration of each stage in milliseconds.
    latency          Mean/maximum time from the end of grab() to the end of
                     the NDI send for the same frame, in milliseconds.
    no-data          Share of pixels written as CODE_INVALID.
    camera           Camera pose packets per second, and mean/maximum time
                     from the end of grab() until the packet is sent, in ms.
    body             Body packets per second, and mean/maximum time spent
                     waiting for and sending the body data of one frame, in ms.
"""

import argparse
import collections
import json
import os
import queue
import select
import socket
import sys
import threading
import time
import traceback

import numpy as np
import pyzed.sl as sl
import NDIlib as ndi

# Default depth range in metres, changeable with --depth-min / --depth-max.
# Valid depth is mapped linearly onto codes 0 .. CODE_MAX_VALID. The same range
# must be entered in the Unreal Engine materials (metres * 100 = centimetres).
DEFAULT_DEPTH_MIN_M = 0.5
DEFAULT_DEPTH_MAX_M = 6.0

# Conversion from the metre-based depth range arguments to the camera unit.
MM_PER_M = 1000.0

# Default location of the shared camera / tracking / UDP configuration.
DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "ZEDLiveLinkConfig.json"
)

# LiveLink roles, as defined by ZED_livelink_mono and the Unreal Engine plugin.
ROLE_CAMERA = 1
ROLE_ANIMATION = 2

# 8-bit code layout (see "Encoding" in the module docstring).
CODE_MAX_VALID = 235
CODE_INVALID = 255
CODE_INVALID_THRESHOLD = 245

# Confidence threshold applied by the ZED SDK when no value is requested.
SDK_DEFAULT_CONFIDENCE = 95

# Defaults for the refinement stages.
DEFAULT_CONFIDENCE = 50

# Interval between timing log lines, in seconds.
TIMING_INTERVAL_S = 5.0

# Pipeline sizing.
# QUEUE_DEPTH frames may wait between two stages; the oldest is dropped when full.
# POOL_SIZE buffers per stage cover the queued frames, one in use by each
# neighbouring stage and one held by an asynchronous NDI send, so the capture
# thread never waits for a buffer.
QUEUE_DEPTH = 2
POOL_SIZE = QUEUE_DEPTH + 3

# Timeout used by worker threads while waiting for a frame, in seconds. Bounds
# the time a worker needs to notice a shutdown request.
WORKER_POLL_S = 0.1

# Maximum wait for a free buffer from a pool, in seconds.
POOL_WAIT_S = 0.5

# Maximum time the threads are given to finish during shutdown, in seconds.
JOIN_TIMEOUT_S = 2.0

# Number of grab attempts (10 ms apart) allowed while waiting for the first frame.
PRIME_ATTEMPTS = 500


class StreamState:
    """Mutable refinement settings, changed at runtime from the console."""

    def __init__(self, confidence, bypass, depth_min_m, depth_max_m):
        self.confidence = confidence
        self.bypass = bypass
        self.depth_min_m = depth_min_m
        self.depth_max_m = depth_max_m

    def active_confidence(self):
        return SDK_DEFAULT_CONFIDENCE if self.bypass else self.confidence

    def describe(self):
        if self.bypass:
            return f"BYPASS (SDK default confidence {SDK_DEFAULT_CONFIDENCE})"
        return f"REFINED (confidence <= {self.confidence})"


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Publish the ZED depth map over NDI with occlusion refinement."
    )
    parser.add_argument(
        "--confidence",
        type=int,
        default=DEFAULT_CONFIDENCE,
        help=(
            "ZED confidence threshold in [0, 100]. Pixels with a higher "
            "(less reliable) confidence value are removed. "
            f"Default: {DEFAULT_CONFIDENCE}."
        ),
    )
    parser.add_argument(
        "--depth-min",
        type=float,
        default=DEFAULT_DEPTH_MIN_M,
        help=(
            "Depth in metres encoded as code 0 (nearest). Must match the "
            f"renderer. Default: {DEFAULT_DEPTH_MIN_M}."
        ),
    )
    parser.add_argument(
        "--depth-max",
        type=float,
        default=DEFAULT_DEPTH_MAX_M,
        help=(
            "Depth in metres encoded as the farthest valid code. Choose the "
            "deepest distance the compositing has to resolve in the studio. "
            f"Must match the renderer. Default: {DEFAULT_DEPTH_MAX_M}."
        ),
    )
    parser.add_argument(
        "--bypass",
        action="store_true",
        help=(
            "Start in bypass mode (SDK default confidence). "
            "Bypass can be toggled at runtime with the 'b' console command."
        ),
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=(
            "Path of the camera, tracking and UDP configuration file. "
            "Default: ZEDLiveLinkConfig.json next to this script."
        ),
    )
    parser.add_argument(
        "--async-send",
        action="store_true",
        help=(
            "Use the asynchronous NDI send call. The call returns immediately "
            "and NDI reads the frame buffer in the background, which shortens "
            "the time the send thread holds the Python interpreter lock. "
            "Default: synchronous send."
        ),
    )
    args = parser.parse_args()
    if not 0 <= args.confidence <= 100:
        parser.error("--confidence must be in the range 0-100")
    if args.depth_min < 0.0 or args.depth_max <= args.depth_min:
        parser.error(
            "--depth-max must be greater than --depth-min, and --depth-min must not be negative"
        )
    return args


class DepthEncoder:
    """Encodes a float32 depth map into the 8-bit code layout and writes it
    into a BGRA buffer. Scratch buffers are allocated once.

    depth_min and depth_max are given in the unit of the depth map
    (millimetres in this script)."""

    def __init__(self, height, width, depth_min, depth_max):
        self.depth_min = float(depth_min)
        self.scale = CODE_MAX_VALID / (float(depth_max) - float(depth_min))
        self._scratch = np.empty((height, width), dtype=np.float32)
        self._codes = np.empty((height, width), dtype=np.uint8)
        self._missing = np.empty((height, width), dtype=bool)

    def encode(self, depth, bgra):
        """Writes the codes of depth into bgra[:, :, 0:3] and returns the
        number of pixels written as CODE_INVALID."""
        scratch = self._scratch
        missing = self._missing
        np.isnan(depth, out=missing)
        # Linear map to code units. +/-inf are clamped to the valid range.
        np.subtract(depth, self.depth_min, out=scratch)
        np.multiply(scratch, self.scale, out=scratch)
        np.clip(scratch, 0.0, CODE_MAX_VALID, out=scratch)
        # +0.5 turns the truncating cast below into rounding to nearest.
        np.add(scratch, 0.5, out=scratch)
        # NaN would make the float-to-integer cast undefined. fmax returns the
        # other operand when one is NaN, so removed pixels become 0 here and
        # are overwritten with CODE_INVALID afterwards.
        np.fmax(scratch, 0.0, out=scratch)
        self._codes[...] = scratch  # float32 -> uint8 (truncation)
        np.putmask(self._codes, missing, CODE_INVALID)
        bgra[:, :, 0] = self._codes
        bgra[:, :, 1] = self._codes
        bgra[:, :, 2] = self._codes
        return int(np.count_nonzero(missing))


def handle_console_command(command, state):
    """Applies one console command to the refinement state."""
    parts = command.split()
    if not parts:
        return
    name = parts[0]
    try:
        if name == "b":
            state.bypass = not state.bypass
        elif name == "c" and len(parts) == 2:
            value = int(parts[1])
            if not 0 <= value <= 100:
                raise ValueError("confidence must be in the range 0-100")
            state.confidence = value
        elif name == "h":
            print("[HELP] b = toggle bypass | c <0-100> = confidence")
            return
        else:
            print(f"[WARN] Unknown command '{command}'. Type 'h' for the list.")
            return
    except ValueError as error:
        print(f"[WARN] Invalid command '{command}': {error}")
        return
    print(f"[MODE] {state.describe()}")


def poll_console():
    """Returns one pending console line, or None when nothing is waiting.

    Disabled when stdin is not a terminal (for example under a service
    manager), in which case the startup arguments stay in effect.
    """
    if not sys.stdin.isatty():
        return None
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if ready:
        return sys.stdin.readline().strip().lower()
    return None


class Frame:
    """A buffer travelling through the pipeline together with the time at
    which its source grab() call returned (perf_counter, seconds) and the ZED
    image capture time (Jetson system clock, nanoseconds since the epoch)."""

    __slots__ = ("data", "t_grab", "capture_ns")

    def __init__(self, data, t_grab, capture_ns):
        self.data = data
        self.t_grab = t_grab
        self.capture_ns = capture_ns


class DropOldestQueue:
    """Thread-safe bounded FIFO that discards its oldest item when full.

    put() never blocks. It returns the discarded item (or None) so that the
    caller can recycle the buffer the item carried.
    """

    def __init__(self, max_items):
        self._items = collections.deque()
        self._max_items = max_items
        self._condition = threading.Condition()

    def put(self, item):
        with self._condition:
            dropped = None
            if len(self._items) >= self._max_items:
                dropped = self._items.popleft()
            self._items.append(item)
            self._condition.notify()
            return dropped

    def get(self, timeout_s):
        """Returns the oldest item, or None if nothing arrived in time."""
        with self._condition:
            if not self._items:
                self._condition.wait(timeout_s)
            if self._items:
                return self._items.popleft()
            return None


class PipelineStats:
    """Counters shared by the pipeline threads, read and reset by the
    capture thread once per timing interval."""

    def __init__(self):
        self._lock = threading.Lock()
        self._values = self._empty()

    @staticmethod
    def _empty():
        return {
            "captured": 0,
            "sent": 0,
            "dropped_capture": 0,
            "dropped_process": 0,
            "dropped_send": 0,
            "capture_ms": 0.0,
            "capture_max": 0.0,
            "process_ms": 0.0,
            "process_max": 0.0,
            "processed": 0,
            "send_ms": 0.0,
            "send_max": 0.0,
            "latency_ms": 0.0,
            "latency_max": 0.0,
            "removed": 0,
            "pixels": 0,
            "ll_packets": 0,
            "ll_body_packets": 0,
            "ll_frames": 0,
            "ll_ms": 0.0,
            "ll_max": 0.0,
            "body_ms": 0.0,
            "body_max": 0.0,
        }

    def add_capture(self, ms):
        with self._lock:
            v = self._values
            v["captured"] += 1
            v["capture_ms"] += ms
            v["capture_max"] = max(v["capture_max"], ms)

    def add_process(self, ms, removed, pixels):
        with self._lock:
            v = self._values
            v["processed"] += 1
            v["process_ms"] += ms
            v["process_max"] = max(v["process_max"], ms)
            v["removed"] += removed
            v["pixels"] += pixels

    def add_send(self, ms, latency_ms):
        with self._lock:
            v = self._values
            v["sent"] += 1
            v["send_ms"] += ms
            v["send_max"] = max(v["send_max"], ms)
            v["latency_ms"] += latency_ms
            v["latency_max"] = max(v["latency_max"], latency_ms)

    def add_livelink(self, camera_ms, body_ms, camera_packets, body_packets):
        with self._lock:
            v = self._values
            v["ll_frames"] += 1
            v["ll_packets"] += camera_packets
            v["ll_body_packets"] += body_packets
            v["ll_ms"] += camera_ms
            v["ll_max"] = max(v["ll_max"], camera_ms)
            v["body_ms"] += body_ms
            v["body_max"] = max(v["body_max"], body_ms)

    def add_drop(self, stage):
        with self._lock:
            self._values["dropped_" + stage] += 1

    def snapshot_and_reset(self):
        with self._lock:
            snapshot = self._values
            self._values = self._empty()
            return snapshot


class Pipeline:
    """Process and send stages plus the buffer pools connecting them.

    Buffer ownership: a buffer is taken from a pool, travels through a queue
    and is returned to its pool by the stage that finishes with it (or by the
    stage that drops it). POOL_SIZE exceeds the number of buffers that can be
    in flight, so a pool never runs empty in normal operation.
    """

    def __init__(self, state, height, width, ndi_sender, async_send=False):
        self.state = state
        self.encoder = DepthEncoder(
            height, width, state.depth_min_m * MM_PER_M, state.depth_max_m * MM_PER_M
        )
        self.async_send = async_send
        self.height = height
        self.width = width
        self.ndi_sender = ndi_sender
        self.stats = PipelineStats()
        self.stop_event = threading.Event()
        self.raw_queue = DropOldestQueue(QUEUE_DEPTH)
        self.send_queue = DropOldestQueue(QUEUE_DEPTH)
        self.raw_pool = queue.Queue()
        self.bgra_pool = queue.Queue()
        for _ in range(POOL_SIZE):
            self.raw_pool.put(np.empty((height, width), dtype=np.float32))
            bgra = np.empty((height, width, 4), dtype=np.uint8)
            bgra[:, :, 3] = 255  # A channel - fully opaque
            self.bgra_pool.put(bgra)
        self._threads = []
        self._shape_warning_printed = False

    # ---- lifecycle -------------------------------------------------------

    def start(self):
        for name, target in (
            ("process", self._process_loop),
            ("send", self._send_loop),
        ):
            thread = threading.Thread(
                target=self._run_guarded, args=(name, target), name=name, daemon=True
            )
            thread.start()
            self._threads.append(thread)

    def shutdown(self):
        self.stop_event.set()
        for thread in self._threads:
            thread.join(JOIN_TIMEOUT_S)

    def _run_guarded(self, name, target):
        """Runs a stage and stops the whole pipeline if it fails, so a dead
        stage is never mistaken for a healthy stream."""
        try:
            target()
        except Exception:
            print(f"[ERROR] The {name} stage failed and the streamer will stop:")
            traceback.print_exc()
            self.stop_event.set()

    @staticmethod
    def _acquire(pool):
        try:
            return pool.get(timeout=POOL_WAIT_S)
        except queue.Empty:
            return None

    # ---- capture side (called from the main thread) ---------------------

    def submit(self, depth_float, t_grab, capture_ns):
        """Copies the SDK depth buffer into a pooled buffer and queues it.

        The copy is required because the SDK overwrites its own buffer on the
        next retrieve call.
        """
        if depth_float.shape != (self.height, self.width):
            if not self._shape_warning_printed:
                print(
                    f"[WARN] Depth frame shape {depth_float.shape} differs from "
                    f"the expected {(self.height, self.width)}; frames are skipped."
                )
                self._shape_warning_printed = True
            return
        buffer = self._acquire(self.raw_pool)
        if buffer is None:
            self.stats.add_drop("capture")
            return
        np.copyto(buffer, depth_float)
        dropped = self.raw_queue.put(Frame(buffer, t_grab, capture_ns))
        if dropped is not None:
            self.raw_pool.put(dropped.data)
            self.stats.add_drop("process")

    # ---- process stage ----------------------------------------------------

    def _process_loop(self):
        while not self.stop_event.is_set():
            frame = self.raw_queue.get(WORKER_POLL_S)
            if frame is None:
                continue

            t0 = time.perf_counter()
            bgra = self._acquire(self.bgra_pool)
            if bgra is None:
                self.raw_pool.put(frame.data)
                self.stats.add_drop("send")
                continue
            removed_count = self.encoder.encode(frame.data, bgra)
            t1 = time.perf_counter()

            self.raw_pool.put(frame.data)
            dropped = self.send_queue.put(Frame(bgra, frame.t_grab, frame.capture_ns))
            if dropped is not None:
                self.bgra_pool.put(dropped.data)
                self.stats.add_drop("send")
            self.stats.add_process((t1 - t0) * 1000.0, removed_count, frame.data.size)

    # ---- send stage -------------------------------------------------------

    def _send_loop(self):
        video_frame = ndi.VideoFrameV2()
        video_frame.FourCC = ndi.FOURCC_VIDEO_TYPE_BGRA
        video_frame.xres = self.width
        video_frame.yres = self.height
        video_frame.line_stride_in_bytes = self.width * 4
        video_frame.frame_rate_N = 30
        video_frame.frame_rate_D = 1

        # Buffer handed to the previous asynchronous send. NDI keeps reading it
        # until the next send call returns, so it is recycled only then.
        pending = None

        try:
            while not self.stop_event.is_set():
                frame = self.send_queue.get(WORKER_POLL_S)
                if frame is None:
                    continue

                t0 = time.perf_counter()
                video_frame.data = frame.data
                # NDI timecode unit is 100 ns. The value is the ZED capture
                # time in the Unix epoch, matching the NDI timecode convention.
                video_frame.timecode = frame.capture_ns // 100
                if self.async_send:
                    ndi.send_send_video_async_v2(self.ndi_sender, video_frame)
                    if pending is not None:
                        self.bgra_pool.put(pending)
                    pending = frame.data
                else:
                    # Synchronous send: the buffer is free once this returns.
                    ndi.send_send_video_v2(self.ndi_sender, video_frame)
                    self.bgra_pool.put(frame.data)
                t1 = time.perf_counter()

                self.stats.add_send((t1 - t0) * 1000.0, (t1 - frame.t_grab) * 1000.0)
        finally:
            if self.async_send:
                # A null frame flushes the asynchronous send so NDI releases the buffer.
                try:
                    ndi.send_send_video_async_v2(self.ndi_sender, None)
                except Exception:
                    pass


def format_timing(snapshot, elapsed_s, state):
    """Builds one timing log line from a statistics snapshot."""
    captured = max(snapshot["captured"], 1)
    processed = max(snapshot["processed"], 1)
    sent = max(snapshot["sent"], 1)
    pixels = max(snapshot["pixels"], 1)
    return (
        f"[TIMING] {'BYPASS ' if state.bypass else 'REFINED'} "
        f"capture {snapshot['captured'] / elapsed_s:4.1f} fps | "
        f"sent {snapshot['sent'] / elapsed_s:4.1f} fps | "
        f"dropped {snapshot['dropped_process']}/{snapshot['dropped_send']} | "
        f"grab+retrieve {snapshot['capture_ms'] / captured:5.1f}/{snapshot['capture_max']:5.1f} ms | "
        f"process {snapshot['process_ms'] / processed:5.1f}/{snapshot['process_max']:5.1f} ms | "
        f"send {snapshot['send_ms'] / sent:5.1f}/{snapshot['send_max']:5.1f} ms | "
        f"latency {snapshot['latency_ms'] / sent:5.1f}/{snapshot['latency_max']:5.1f} ms | "
        f"no-data {100.0 * snapshot['removed'] / pixels:5.2f}% | "
        f"camera {snapshot['ll_packets'] / elapsed_s:4.1f}/s "
        f"{snapshot['ll_ms'] / max(snapshot['ll_frames'], 1):4.1f}/{snapshot['ll_max']:4.1f} ms | "
        f"body {snapshot['ll_body_packets'] / elapsed_s:4.1f}/s "
        f"{snapshot['body_ms'] / max(snapshot['ll_frames'], 1):4.1f}/{snapshot['body_max']:4.1f} ms"
    )


# ---------------------------------------------------------------------------
# Configuration (ZEDLiveLinkConfig.json)
# ---------------------------------------------------------------------------


class RigConfig:
    """Camera, tracking and UDP settings read from ZEDLiveLinkConfig.json.

    Keys and defaults follow the former ZED_livelink_mono sender, so the same
    file configures both."""

    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        streaming = data.get("StreamingParameters", {})
        init = data.get("InitParameters", {})
        tracking = data.get("PositionalTrackingParameters", {})
        bodies = data.get("BodyTrackingParameters", {})

        self.path = path
        self.connection_type = str(streaming.get("connection_type", "UNICAST")).upper()
        self.udp_ip = str(streaming.get("ip", "127.0.0.1"))
        self.udp_port = int(streaming.get("port", 2000))
        self.send_bodies = bool(streaming.get("send_bodies", True))
        self.send_camera_pose = bool(streaming.get("send_camera_pose", True))

        self.input = str(init.get("input", "USB_ID")).upper()
        self.input_path = init.get("input_path", 0)
        self.resolution = _enum_from_name(
            sl.RESOLUTION, init.get("resolution", "HD1080"), "resolution"
        )
        self.fps = int(init.get("fps", 30))
        self.depth_mode = _enum_from_name(
            sl.DEPTH_MODE, init.get("depth_mode", "NEURAL"), "depth_mode"
        )
        self.grab_compute_capping_fps = float(init.get("grab_compute_capping_fps", 0))

        self.set_as_static = bool(tracking.get("set_as_static", False))
        self.set_floor_as_origin = bool(tracking.get("set_floor_as_origin", False))
        self.enable_pose_smoothing = bool(tracking.get("enable_pose_smoothing", False))
        self.enable_area_memory = bool(tracking.get("enable_area_memory", True))
        self.enable_imu_fusion = bool(tracking.get("enable_imu_fusion", True))

        self.detection_model = _enum_from_name(
            sl.BODY_TRACKING_MODEL,
            bodies.get("detection_model", "HUMAN_BODY_ACCURATE"),
            "detection_model",
        )
        self.body_format = _enum_from_name(
            sl.BODY_FORMAT, bodies.get("body_format", "BODY_38"), "body_format"
        )
        self.detection_confidence = float(bodies.get("confidence", 50))
        self.max_range = float(bodies.get("max_range", -1))
        self.minimum_keypoints_threshold = int(
            bodies.get("minimum_keypoints_threshold", -1)
        )
        self.skeleton_smoothing = float(bodies.get("skeleton_smoothing", 0.0))
        self.allow_reduced_precision_inference = bool(
            bodies.get("allow_reduced_precision_inference", False)
        )


def _enum_from_name(enum_type, name, field):
    """Returns the member of a pyzed enum named by a config string."""
    try:
        return getattr(enum_type, str(name).upper())
    except AttributeError:
        raise ValueError(f"Unsupported value '{name}' for '{field}' in the config file")


def _enum_int(member):
    """Integer value of a pyzed enum member, as serialised by the C++ sender."""
    return int(getattr(member, "value", member))


def apply_input(init_params, config):
    """Selects the camera source. This process owns the camera, so a STREAM
    input (used by the former two-process setup) falls back to USB id 0."""
    source = config.input
    if source == "STREAM":
        print(
            "[WARN] Config input is STREAM. This script opens the camera itself; "
            'using USB_ID 0. Set "input": "USB_ID", "input_path": 0 in the config.'
        )
        source, config.input_path = "USB_ID", 0
    if source == "USB_ID":
        init_params.set_from_camera_id(int(config.input_path))
        return f"USB id {int(config.input_path)}"
    if source == "USB_SERIAL":
        init_params.set_from_serial_number(int(config.input_path))
        return f"USB serial {int(config.input_path)}"
    if source == "SVO":
        init_params.set_from_svo_file(str(config.input_path))
        init_params.svo_real_time_mode = True
        return f"SVO {config.input_path}"
    raise ValueError(f"Unsupported input '{config.input}' in the config file")


# ---------------------------------------------------------------------------
# LiveLink sender
# ---------------------------------------------------------------------------


def _xyz(row):
    return {"x": row[0], "y": row[1], "z": row[2]}


def _xyzw(row):
    return {"x": row[0], "y": row[1], "z": row[2], "w": row[3]}


def _clean(values):
    """Converts an array-like to nested Python lists with NaN replaced by 0."""
    return np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0).tolist()


class LiveLinkSender:
    """Builds ZED LiveLink packets and sends them over UDP.

    Packet layout, field names and enum values match ZED_livelink_mono, so the
    Unreal Engine plugin cannot tell the two senders apart."""

    def __init__(self, config, serial_number, coordinate_system, coordinate_unit):
        self.address = (config.udp_ip, config.udp_port)
        self.send_bodies = config.send_bodies
        self.send_camera_pose = config.send_camera_pose
        self.body_format = _enum_int(config.body_format)
        self.serial_number = int(serial_number)
        self.coordinate_system = _enum_int(coordinate_system)
        self.coordinate_unit = _enum_int(coordinate_unit)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if config.connection_type == "MULTICAST":
            self.socket.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
        self._translation = sl.Translation()
        self._orientation = sl.Orientation()

    def close(self):
        self.socket.close()

    def _send(self, packet):
        payload = json.dumps(packet, separators=(",", ":")).encode("utf-8")
        try:
            self.socket.sendto(payload, self.address)
            return 1
        except OSError as error:
            print(f"[WARN] LiveLink send failed: {error}")
            return 0

    def send_camera(self, frame_id, capture_ns, pose):
        """Sends the camera packet of one frame. Returns the number of
        packets sent (0 or 1)."""
        if not self.send_camera_pose or pose is None:
            return 0
        return self._send(self._camera_packet(frame_id, capture_ns, pose))

    def send_body_packets(self, frame_id, bodies):
        """Sends one packet per tracked body when the body data is new.
        Returns the number of packets sent."""
        if not self.send_bodies or bodies is None or not bodies.is_new:
            return 0
        # Body packets carry the capture time of the frame the bodies were
        # computed on, as reported by the SDK.
        body_ns = bodies.timestamp.get_nanoseconds()
        body_list = bodies.body_list
        sent = 0
        for body in body_list:
            sent += self._send(
                self._body_packet(frame_id, body_ns, body, len(body_list), True)
            )
        return sent

    def _camera_packet(self, frame_id, capture_ns, pose):
        translation = _clean(pose.get_translation(self._translation).get())
        orientation = _clean(pose.get_orientation(self._orientation).get())
        return {
            "serial_number": self.serial_number,
            "frame_id": frame_id,
            "timestamp": capture_ns,
            "role": ROLE_CAMERA,
            "coordinate_system": self.coordinate_system,
            "coordinate_unit": self.coordinate_unit,
            "camera_position": _xyz(translation),
            "camera_orientation": _xyzw(orientation),
        }

    def _body_packet(self, frame_id, capture_ns, body, body_count, is_new):
        keypoints = _clean(body.keypoint)
        return {
            "frame_id": frame_id,
            "timestamp": capture_ns,
            "role": ROLE_ANIMATION,
            "body_format": self.body_format,
            "is_new": bool(is_new),
            "coordinate_system": self.coordinate_system,
            "coordinate_unit": self.coordinate_unit,
            "nb_bodies": body_count,
            "tracking_state": _enum_int(body.tracking_state),
            "action_state": _enum_int(body.action_state),
            "id": int(body.id),
            "position": _xyz(_clean(body.position)),
            "confidence": _clean([body.confidence])[0],
            "keypoint_confidence": _clean(body.keypoint_confidence),
            "keypoint": [_xyz(row) for row in keypoints],
            "local_position_per_joint": [
                _xyz(row) for row in _clean(body.local_position_per_joint)
            ],
            "local_orientation_per_joint": [
                _xyzw(row) for row in _clean(body.local_orientation_per_joint)
            ],
            # Field name spelled as expected by the Unreal Engine plugin.
            "global_root_posititon": _xyz(keypoints[0]),
            "global_root_orientation": _xyzw(_clean(body.global_root_orientation)),
        }


# ---------------------------------------------------------------------------
# Camera setup
# ---------------------------------------------------------------------------


def read_depth_shape(zed, runtime, depth_measure):
    """Grabs frames until one succeeds and returns the depth array shape
    (height, width) together with the depth data of that frame. Returns
    (None, None) if the camera never delivers a frame."""
    for _ in range(PRIME_ATTEMPTS):
        if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            zed.retrieve_measure(depth_measure, sl.MEASURE.DEPTH)
            data = depth_measure.get_data()
            return data.shape, data
        time.sleep(0.01)
    return None, None


def check_depth_sign(depth):
    """Verifies that depth values are positive distances in the chosen
    coordinate system. Returns the median finite depth in millimetres, or
    None if the frame has no finite depth."""
    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        return None
    return float(np.median(finite))


def enable_tracking(zed, config):
    """Enables positional tracking (required by body tracking) and, when body
    packets are requested, body tracking. Returns an error string or None."""
    tracking_params = sl.PositionalTrackingParameters()
    tracking_params.set_floor_as_origin = config.set_floor_as_origin
    tracking_params.set_as_static = config.set_as_static
    tracking_params.enable_pose_smoothing = config.enable_pose_smoothing
    tracking_params.enable_area_memory = config.enable_area_memory
    tracking_params.enable_imu_fusion = config.enable_imu_fusion
    err = zed.enable_positional_tracking(tracking_params)
    if err != sl.ERROR_CODE.SUCCESS:
        return f"positional tracking: {err}"

    if config.send_bodies:
        body_params = sl.BodyTrackingParameters()
        body_params.enable_tracking = True
        body_params.enable_body_fitting = True
        body_params.body_format = config.body_format
        body_params.detection_model = config.detection_model
        body_params.max_range = config.max_range
        # Body inference is synchronous with grab() in ZED SDK 4 and later:
        # retrieve_bodies() waits for the model to finish the current frame,
        # so the model's runtime caps the rate of the whole loop. Reduced
        # precision (FP16) shortens that runtime for models that support it.
        body_params.allow_reduced_precision_inference = (
            config.allow_reduced_precision_inference
        )
        err = zed.enable_body_tracking(body_params)
        if err != sl.ERROR_CODE.SUCCESS:
            return f"body tracking: {err}"
    return None


def main():
    args = parse_arguments()
    state = StreamState(args.confidence, args.bypass, args.depth_min, args.depth_max)

    try:
        config = RigConfig(args.config)
    except (OSError, ValueError) as error:
        print(f"[ERROR] Cannot read the config file '{args.config}': {error}")
        return 1

    zed = sl.Camera()

    init_params = sl.InitParameters()
    try:
        source_text = apply_input(init_params, config)
    except ValueError as error:
        print(f"[ERROR] {error}")
        return 1
    init_params.camera_resolution = config.resolution
    init_params.camera_fps = config.fps
    init_params.depth_mode = config.depth_mode
    init_params.grab_compute_capping_fps = config.grab_compute_capping_fps

    # Same unit and coordinate system as the former ZED_livelink_mono sender,
    # so pose and body values are sent unchanged. The depth map is therefore
    # in millimetres; the encoder range is converted once (see DepthEncoder).
    coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    coordinate_unit = sl.UNIT.MILLIMETER
    init_params.coordinate_system = coordinate_system
    init_params.coordinate_units = coordinate_unit

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"[ERROR] Camera failed to open ({source_text}): {err}")
        return 1

    tracking_error = enable_tracking(zed, config)
    if tracking_error is not None:
        print(f"[ERROR] Failed to enable {tracking_error}")
        zed.close()
        return 1

    serial_number = zed.get_camera_information().serial_number
    livelink = LiveLinkSender(config, serial_number, coordinate_system, coordinate_unit)

    # Initialize the NDI environment
    if not ndi.initialize():
        print("[ERROR] Cannot run NDI. Initialization failed.")
        livelink.close()
        zed.close()
        return 1

    # Create the NDI sender
    ndi_send_create_desc = ndi.SendCreate()
    ndi_send_create_desc.ndi_name = (
        "ZED_Depth_Stream"  # Name of the NDI source discovered by UE5
    )
    ndi_sender = ndi.send_create(ndi_send_create_desc)

    print("\n=======================================================")
    print(f" [CAMERA]      {source_text} | serial {serial_number}")
    print(
        f" [LIVELINK]    UDP {config.udp_ip}:{config.udp_port} | "
        f"camera pose {'on' if config.send_camera_pose else 'off'} | "
        f"bodies {'on' if config.send_bodies else 'off'}"
    )
    print(" [NDI ACTIVE]  Depth texture broadcasting as 'ZED_Depth_Stream'")
    print("               NDI timecode = ZED capture time (100 ns units)")
    print(
        " [PIPELINE]    Threaded: capture -> process -> send "
        f"({'asynchronous' if args.async_send else 'synchronous'} NDI send)"
    )
    print(" Coordinate system: RIGHT_HANDED_Y_UP | unit: MILLIMETER")
    print(
        f" Depth range: {state.depth_min_m} m (code 0) to {state.depth_max_m} m "
        f"(code {CODE_MAX_VALID})"
    )
    print(
        f" Invalid pixels: code {CODE_INVALID} (receiver threshold > {CODE_INVALID_THRESHOLD})"
    )
    print(
        f" Unreal Engine: DepthMin = {state.depth_min_m * 100:g} cm, "
        f"DepthMax = {state.depth_max_m * 100:g} cm"
    )
    print(" Encoding: linear grayscale BGRA uint8 - R channel = depth code")
    print(f" [MODE] {state.describe()}")
    print(" Console: b = toggle bypass | c <0-100> = confidence | h = help")
    print(" Leave this window open. Press Ctrl+C to stop.")
    print("=======================================================\n")

    runtime = sl.RuntimeParameters()
    # Body keypoints and other 3D measures are expressed in the world frame,
    # as in ZED_livelink_mono. The depth map is unaffected by this setting.
    runtime.measure3D_reference_frame = sl.REFERENCE_FRAME.WORLD

    body_runtime = sl.BodyTrackingRuntimeParameters()
    body_runtime.detection_confidence_threshold = config.detection_confidence
    body_runtime.minimum_keypoints_threshold = config.minimum_keypoints_threshold
    body_runtime.skeleton_smoothing = config.skeleton_smoothing
    bodies = sl.Bodies() if config.send_bodies else None
    pose = sl.Pose() if config.send_camera_pose else None

    # sl.MEASURE.DEPTH retrieves a per-pixel float32 buffer of actual depth values.
    # With coordinate_units set to MILLIMETER, values are in millimetres.
    # Removed or invalid pixels (no stereo correspondence, or confidence above
    # the threshold) are set to NaN in this buffer.
    depth_measure = sl.Mat()

    pipeline = None
    frame_id = 0
    try:
        # The first frame fixes the buffer size used by the pipeline pools.
        shape, first_depth = read_depth_shape(zed, runtime, depth_measure)
        if shape is None:
            print("[ERROR] The camera did not deliver a frame. Stopping.")
            return 1
        height, width = shape

        # Depth must be a positive distance for the encoder. A negative median
        # would mean the coordinate system changed the sign of the depth map.
        median_depth = check_depth_sign(first_depth)
        if median_depth is not None and median_depth < 0.0:
            print(
                f"[ERROR] Depth values are negative (median {median_depth:.0f} mm). "
                "The encoder expects positive distances. Stopping."
            )
            return 1
        if median_depth is not None:
            print(f"[CHECK] First frame median depth: {median_depth / MM_PER_M:.2f} m")

        pipeline = Pipeline(state, height, width, ndi_sender, args.async_send)
        pipeline.start()

        window_start = time.perf_counter()
        while not pipeline.stop_event.is_set():
            command = poll_console()
            if command:
                handle_console_command(command, state)

            # The confidence threshold is applied by the SDK during grab, so the
            # active value is written to the runtime parameters on every frame.
            runtime.confidence_threshold = state.active_confidence()

            t0 = time.perf_counter()
            if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                time.sleep(0.002)
                continue
            t_grab = time.perf_counter()

            # Capture time of this frame, shared by the LiveLink packets and
            # the NDI depth frame.
            capture_ns = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()

            # Outputs are produced in order of priority, so that a slow stage
            # never delays a more important one:
            #   1. camera pose  - drives the virtual camera, most latency-critical
            #   2. depth map    - occlusion
            #   3. bodies       - retrieve_bodies() waits for the body model to
            #                     finish this frame, which can take longer than
            #                     one camera frame, so it runs last.
            # Packet order does not matter to the Unreal Engine plugin.
            if pose is not None:
                zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)
            camera_packets = livelink.send_camera(frame_id, capture_ns, pose)
            t_camera = time.perf_counter()

            # Retrieve the raw float depth buffer in millimetres per pixel.
            zed.retrieve_measure(depth_measure, sl.MEASURE.DEPTH)

            # get_data() returns a numpy array of shape (H, W) with dtype float32.
            depth_float = depth_measure.get_data()

            pipeline.submit(depth_float, t_grab, capture_ns)
            t_depth = time.perf_counter()

            body_packets = 0
            if bodies is not None:
                zed.retrieve_bodies(bodies, body_runtime)
                body_packets = livelink.send_body_packets(frame_id, bodies)
            frame_id += 1
            t1 = time.perf_counter()
            pipeline.stats.add_livelink(
                (t_camera - t_grab) * 1000.0,
                (t1 - t_depth) * 1000.0,
                camera_packets,
                body_packets,
            )
            pipeline.stats.add_capture((t1 - t0) * 1000.0)

            elapsed = t1 - window_start
            if elapsed >= TIMING_INTERVAL_S:
                snapshot = pipeline.stats.snapshot_and_reset()
                print(format_timing(snapshot, elapsed, state))
                window_start = time.perf_counter()

    except KeyboardInterrupt:
        pass
    finally:
        if pipeline is not None:
            pipeline.shutdown()
        ndi.send_destroy(ndi_sender)
        ndi.destroy()
        livelink.close()
        if config.send_bodies:
            zed.disable_body_tracking()
        zed.disable_positional_tracking()
        zed.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
