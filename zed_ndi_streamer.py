"""
zed_ndi_streamer.py

Jetson-side depth publisher for the distributed VP/AR pipeline.

Responsibilities
----------------
1. Opens the ZED 2i and enables the SDK loopback stream (127.0.0.1:30000)
   consumed by ZED_livelink_mono for body tracking and camera pose.
2. Retrieves the per-pixel depth map, refines it (confidence gating plus
   a hole-fill rule, see below), packs it into an 8-bit grayscale BGRA
   frame and publishes it over NDI as "ZED_Depth_Stream".

Threaded pipeline
-----------------
Three stages run in parallel, so a new frame can enter the pipeline as soon
as the camera delivers it instead of waiting for the previous frame to be
processed and sent:

    capture (main thread) : grab, retrieve depth, copy into a pooled buffer
    process thread        : hole fill (optional), normalise, pack to BGRA
    send thread           : NDI send

The stages are connected by bounded queues holding QUEUE_DEPTH frames. When a
stage falls behind, the oldest waiting frame is dropped, so latency stays
bounded and the capture thread never blocks. Frame buffers come from
preallocated pools, so no large array is allocated per frame.

The capture thread keeps the camera grab rate. That rate also sets the rate
of the loopback stream consumed by ZED_livelink_mono, because the SDK emits
one stream frame per grab() call.

Python threads share one interpreter lock. grab() and retrieve_measure() in
pyzed release it, and NumPy and OpenCV release it during heavy array work.
The synchronous NDI send call does not release it, so the send thread can
delay the other threads for the duration of each send. The optional
--async-send flag shortens that interval by using the asynchronous send call.

Depth refinement (occlusion pipeline, stage 1 and stage 1b)
-----------------------------------------------------------
Stage 1, confidence gating:
    The ZED SDK assigns every depth pixel a confidence value in [1, 100],
    where a lower value means a more reliable measurement. Pixels whose
    confidence exceeds RuntimeParameters.confidence_threshold are removed
    (returned as NaN). The SDK default is 95. A threshold of 50 matches the
    gate validated offline on the recorded datasets, where it removes
    silhouette edges, gaps between limbs and torso, and persistent
    unreliable regions on the body.

Stage 1b, hole fill:
    A removed pixel would otherwise be written as DEPTH_MAX_M (far), which
    makes the compositor show CG at that pixel. At a silhouette this
    appears as a halo of CG on the performer. Each removed (NaN) pixel is
    therefore replaced by the closest valid depth found within
    --fill-radius pixels. Pixels with no valid neighbour in range stay
    missing and are written as far. Only removed pixels are modified;
    valid pixels are never changed. Showing the plate where CG should have
    been visible is a smaller visual error than showing CG on the
    performer, which is why the closest neighbouring surface is chosen.

Console commands (type the command and press Enter in the streamer terminal)
----------------------------------------------------------------------------
    b          Toggle bypass. Bypass restores the original behaviour:
               SDK default confidence (95) and no hole fill.
    c <0-100>  Set the confidence threshold while running.
    f <0-25>   Set the hole-fill radius in pixels (0 disables the fill).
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

Dependencies
------------
OpenCV (cv2) is used for the fill when it is installed. Without it a pure
NumPy implementation is used, which produces the same result more slowly.
The per-frame timing log reports the processing cost in both cases.
"""

import argparse
import collections
import queue
import select
import sys
import threading
import time
import traceback

import numpy as np
import pyzed.sl as sl
import NDIlib as ndi

try:
    import cv2
except ImportError:
    cv2 = None

# Depth range constants in metres.
# These define the physical working range of the depth map.
# Pixels closer than DEPTH_MIN_M are clamped to 0.0 (black).
# Pixels farther than DEPTH_MAX_M are clamped to 1.0 (white).
# These values must match DepthMin_cm and DepthMax_cm in the UE5 material
# (converted: DEPTH_MIN_M * 100 = DepthMin_cm, DEPTH_MAX_M * 100 = DepthMax_cm).
DEPTH_MIN_M = 0.5
DEPTH_MAX_M = 6.0
DEPTH_RANGE_M = DEPTH_MAX_M - DEPTH_MIN_M

# Confidence threshold applied by the ZED SDK when no value is requested.
SDK_DEFAULT_CONFIDENCE = 95

# Defaults for the refinement stages.
DEFAULT_CONFIDENCE = 50
DEFAULT_FILL_RADIUS_PX = 0
MAX_FILL_RADIUS_PX = 25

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

# Stand-in value for "no valid depth" inside the neighbourhood minimum.
# Larger than any physical depth in metres, so it never wins a minimum.
NO_DATA_SENTINEL = np.float32(1.0e6)


class StreamState:
    """Mutable refinement settings, changed at runtime from the console."""

    def __init__(self, confidence, fill_radius, bypass):
        self.confidence = confidence
        self.fill_radius = fill_radius
        self.bypass = bypass

    def active_confidence(self):
        return SDK_DEFAULT_CONFIDENCE if self.bypass else self.confidence

    def active_fill_radius(self):
        return 0 if self.bypass else self.fill_radius

    def describe(self):
        if self.bypass:
            return f"BYPASS (SDK default confidence {SDK_DEFAULT_CONFIDENCE}, no fill)"
        return (
            f"REFINED (confidence <= {self.confidence}, "
            f"fill radius {self.fill_radius} px)"
        )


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
        "--fill-radius",
        type=int,
        default=DEFAULT_FILL_RADIUS_PX,
        help=(
            "Maximum distance in pixels over which a removed pixel is filled "
            "from the closest valid neighbour. 0 disables the fill. "
            f"Default: {DEFAULT_FILL_RADIUS_PX}."
        ),
    )
    parser.add_argument(
        "--bypass",
        action="store_true",
        help=(
            "Start in bypass mode (SDK default confidence, no fill). "
            "Bypass can be toggled at runtime with the 'b' console command."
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
    if not 0 <= args.fill_radius <= MAX_FILL_RADIUS_PX:
        parser.error(f"--fill-radius must be in the range 0-{MAX_FILL_RADIUS_PX}")
    return args


def min_filter(values, radius_px):
    """Minimum over a square neighbourhood of side 2 * radius_px + 1.

    Uses OpenCV when available and an equivalent separable NumPy
    implementation otherwise. Pixels outside the image never contribute.
    """
    if cv2 is not None:
        kernel_size = 2 * radius_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        return cv2.erode(
            values,
            kernel,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=float(NO_DATA_SENTINEL),
        )

    height, width = values.shape
    padded = np.pad(
        values, radius_px, mode="constant", constant_values=NO_DATA_SENTINEL
    )
    horizontal = padded[:, 0:width].copy()
    for shift in range(1, 2 * radius_px + 1):
        np.minimum(horizontal, padded[:, shift : shift + width], out=horizontal)
    result = horizontal[0:height].copy()
    for shift in range(1, 2 * radius_px + 1):
        np.minimum(result, horizontal[shift : shift + height], out=result)
    return result


def fill_removed_depth(depth_m, radius_px):
    """Replace NaN (removed or missing) pixels with the closest valid depth
    found within radius_px pixels.

    Only NaN pixels are modified. Infinite values (beyond the sensor range
    in either direction) are neither filled nor used as a source, so the
    far and near sentinels keep their meaning. Pixels with no valid
    neighbour in range remain NaN.

    Returns (filled_depth, removed_pixel_count, filled_pixel_count).
    """
    removed = np.isnan(depth_m)
    removed_count = int(np.count_nonzero(removed))
    if removed_count == 0 or radius_px <= 0:
        return depth_m, removed_count, 0

    candidates = np.where(np.isfinite(depth_m), depth_m, NO_DATA_SENTINEL).astype(
        np.float32, copy=False
    )
    nearest = min_filter(candidates, radius_px)
    fillable = removed & (nearest < NO_DATA_SENTINEL)
    filled_count = int(np.count_nonzero(fillable))
    return np.where(fillable, nearest, depth_m), removed_count, filled_count


def pack_depth_to_bgra(depth_m, bgra):
    """Normalise depth in metres to uint8 and write it into a preallocated
    BGRA buffer (R = G = B = normalised depth, A = 255).

    Invalid values are mapped to the far limit so CG composites through
    regions where depth cannot be measured instead of being blocked by
    phantom near values.
    """
    depth_m = np.nan_to_num(
        depth_m, nan=DEPTH_MAX_M, posinf=DEPTH_MAX_M, neginf=DEPTH_MIN_M
    )
    depth_norm = np.clip((depth_m - DEPTH_MIN_M) / DEPTH_RANGE_M, 0.0, 1.0)
    depth_uint8 = (depth_norm * 255.0).astype(np.uint8)
    bgra[:, :, 0:3] = depth_uint8[:, :, np.newaxis]
    return bgra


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
        elif name == "f" and len(parts) == 2:
            value = int(parts[1])
            if not 0 <= value <= MAX_FILL_RADIUS_PX:
                raise ValueError(
                    f"fill radius must be in the range 0-{MAX_FILL_RADIUS_PX}"
                )
            state.fill_radius = value
        elif name == "h":
            print(
                "[HELP] b = toggle bypass | c <0-100> = confidence | f <0-25> = fill radius"
            )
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
    which its source grab() call returned."""

    __slots__ = ("data", "t_grab")

    def __init__(self, data, t_grab):
        self.data = data
        self.t_grab = t_grab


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
            "filled": 0,
            "pixels": 0,
        }

    def add_capture(self, ms):
        with self._lock:
            v = self._values
            v["captured"] += 1
            v["capture_ms"] += ms
            v["capture_max"] = max(v["capture_max"], ms)

    def add_process(self, ms, removed, filled, pixels):
        with self._lock:
            v = self._values
            v["processed"] += 1
            v["process_ms"] += ms
            v["process_max"] = max(v["process_max"], ms)
            v["removed"] += removed
            v["filled"] += filled
            v["pixels"] += pixels

    def add_send(self, ms, latency_ms):
        with self._lock:
            v = self._values
            v["sent"] += 1
            v["send_ms"] += ms
            v["send_max"] = max(v["send_max"], ms)
            v["latency_ms"] += latency_ms
            v["latency_max"] = max(v["latency_max"], latency_ms)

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

    def submit(self, depth_float, t_grab):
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
        dropped = self.raw_queue.put(Frame(buffer, t_grab))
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
            # Stage 1b: fill removed pixels from the closest valid neighbour.
            depth, removed_count, filled_count = fill_removed_depth(
                frame.data, self.state.active_fill_radius()
            )
            bgra = self._acquire(self.bgra_pool)
            if bgra is None:
                self.raw_pool.put(frame.data)
                self.stats.add_drop("send")
                continue
            pack_depth_to_bgra(depth, bgra)
            t1 = time.perf_counter()

            # depth may alias frame.data, so the buffer is released only after
            # packing has finished.
            self.raw_pool.put(frame.data)
            dropped = self.send_queue.put(Frame(bgra, frame.t_grab))
            if dropped is not None:
                self.bgra_pool.put(dropped.data)
                self.stats.add_drop("send")
            self.stats.add_process(
                (t1 - t0) * 1000.0, removed_count, filled_count, depth.size
            )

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
        f"filled {100.0 * snapshot['filled'] / pixels:5.2f}%"
    )


def read_depth_shape(zed, runtime, depth_measure):
    """Grabs frames until one succeeds and returns the depth array shape
    (height, width). Returns None if the camera never delivers a frame."""
    for _ in range(PRIME_ATTEMPTS):
        if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            zed.retrieve_measure(depth_measure, sl.MEASURE.DEPTH)
            return depth_measure.get_data().shape
        time.sleep(0.01)
    return None


def main():
    args = parse_arguments()
    state = StreamState(args.confidence, args.fill_radius, args.bypass)

    zed = sl.Camera()

    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD1080
    init_params.camera_fps = 30
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL

    # Explicitly set the coordinate unit to METER.
    # The ZED SDK default is MILLIMETER. Without this line, sl.MEASURE.DEPTH
    # returns values in the range 300-15000 (millimetres) instead of 0.3-15.0 (metres),
    # which breaks the normalisation against DEPTH_MIN_M and DEPTH_MAX_M above.
    init_params.coordinate_units = sl.UNIT.METER

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"[ERROR] Camera failed to open: {err}")
        exit(1)

    # Enable network streaming so ZED_Livelink_mono can receive the ZED data stream.
    # The receiving process computes its own depth for body tracking, so the
    # confidence threshold set below affects only the NDI depth output.
    stream_params = sl.StreamingParameters()
    stream_params.codec = sl.STREAMING_CODEC.H265
    stream_params.port = 30000
    zed.enable_streaming(stream_params)

    # Initialize the NDI environment
    if not ndi.initialize():
        print("Cannot run NDI. Initialization failed.")
        return 0

    # Create the NDI sender
    ndi_send_create_desc = ndi.SendCreate()
    ndi_send_create_desc.ndi_name = (
        "ZED_Depth_Stream"  # Name of the NDI source discovered by UE5
    )
    ndi_sender = ndi.send_create(ndi_send_create_desc)

    print("\n=======================================================")
    print(" [STREAM ACTIVE] Live Link Broadcast on 127.0.0.1:30000")
    print(" [NDI ACTIVE]  Depth texture broadcasting as 'ZED_Depth_Stream'")
    print(
        " [PIPELINE]    Threaded: capture -> process -> send "
        f"({'asynchronous' if args.async_send else 'synchronous'} NDI send)"
    )
    print(" Coordinate unit: METER")
    print(f" Depth range: {DEPTH_MIN_M}m (black = 0.0) to {DEPTH_MAX_M}m (white = 1.0)")
    print(" Encoding: linear grayscale BGRA uint8 - R channel = normalised depth")
    print(
        f" Fill backend: {'OpenCV' if cv2 is not None else 'NumPy (slower; install OpenCV for lower cost)'}"
    )
    print(f" [MODE] {state.describe()}")
    print(
        " Console: b = toggle bypass | c <0-100> = confidence | f <0-25> = fill radius | h = help"
    )
    print(" Leave this window open. Press Ctrl+C to stop.")
    print("=======================================================\n")

    runtime = sl.RuntimeParameters()

    # sl.MEASURE.DEPTH retrieves a per-pixel float32 buffer of actual depth values.
    # With coordinate_units set to METER, values are in metres.
    # Removed or invalid pixels (no stereo correspondence, or confidence above
    # the threshold) are set to NaN in this buffer.
    depth_measure = sl.Mat()

    pipeline = None
    try:
        # The first frame fixes the buffer size used by the pipeline pools.
        shape = read_depth_shape(zed, runtime, depth_measure)
        if shape is None:
            print("[ERROR] The camera did not deliver a frame. Stopping.")
            return 1
        height, width = shape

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

            # Retrieve the raw float depth buffer in metres per pixel.
            zed.retrieve_measure(depth_measure, sl.MEASURE.DEPTH)

            # get_data() returns a numpy array of shape (H, W) with dtype float32.
            depth_float = depth_measure.get_data()
            t_grab = time.perf_counter()

            pipeline.submit(depth_float, t_grab)
            t1 = time.perf_counter()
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
        zed.close()


if __name__ == "__main__":
    sys.exit(main())
