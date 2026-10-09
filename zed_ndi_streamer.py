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

Dependencies
------------
OpenCV (cv2) is used for the fill when it is installed. Without it a pure
NumPy implementation is used, which produces the same result more slowly.
The per-frame timing log reports the processing cost in both cases.
"""

import argparse
import select
import sys
import time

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

    # Pre-allocate the NDI video frame structure
    video_frame = ndi.VideoFrameV2()

    print("\n=======================================================")
    print(" [STREAM ACTIVE] Live Link Broadcast on 127.0.0.1:30000")
    print(" [NDI ACTIVE]  Depth texture broadcasting as 'ZED_Depth_Stream'")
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

    bgra = None  # Allocated on the first frame, once the resolution is known.
    window_start = time.perf_counter()
    stats = {
        "frames": 0,
        "capture": 0.0,
        "capture_max": 0.0,
        "process": 0.0,
        "process_max": 0.0,
        "send": 0.0,
        "send_max": 0.0,
        "removed": 0,
        "filled": 0,
        "pixels": 0,
    }

    try:
        while True:
            command = poll_console()
            if command:
                handle_console_command(command, state)

            # The confidence threshold is applied by the SDK during grab, so the
            # active value is written to the runtime parameters on every frame.
            runtime.confidence_threshold = state.active_confidence()

            t0 = time.perf_counter()
            if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                continue

            # Retrieve the raw float depth buffer in metres per pixel.
            zed.retrieve_measure(depth_measure, sl.MEASURE.DEPTH)

            # get_data() returns a numpy array of shape (H, W) with dtype float32.
            depth_float = depth_measure.get_data()
            t1 = time.perf_counter()

            # Stage 1b: fill removed pixels from the closest valid neighbour.
            depth_float, removed_count, filled_count = fill_removed_depth(
                depth_float, state.active_fill_radius()
            )

            height, width = depth_float.shape
            if bgra is None or bgra.shape[0] != height or bgra.shape[1] != width:
                bgra = np.empty((height, width, 4), dtype=np.uint8)
                bgra[:, :, 3] = 255  # A channel - fully opaque
            pack_depth_to_bgra(depth_float, bgra)
            t2 = time.perf_counter()

            # --- Send the depth frame as an NDI video frame ---
            video_frame.data = bgra
            video_frame.FourCC = ndi.FOURCC_VIDEO_TYPE_BGRA
            video_frame.xres = width
            video_frame.yres = height
            video_frame.line_stride_in_bytes = width * 4
            video_frame.frame_rate_N = 30
            video_frame.frame_rate_D = 1

            # Fire the frame over the network
            ndi.send_send_video_v2(ndi_sender, video_frame)
            t3 = time.perf_counter()

            capture_ms = (t1 - t0) * 1000.0
            process_ms = (t2 - t1) * 1000.0
            send_ms = (t3 - t2) * 1000.0
            stats["frames"] += 1
            stats["capture"] += capture_ms
            stats["process"] += process_ms
            stats["send"] += send_ms
            stats["capture_max"] = max(stats["capture_max"], capture_ms)
            stats["process_max"] = max(stats["process_max"], process_ms)
            stats["send_max"] = max(stats["send_max"], send_ms)
            stats["removed"] += removed_count
            stats["filled"] += filled_count
            stats["pixels"] += height * width

            elapsed = t3 - window_start
            if elapsed >= TIMING_INTERVAL_S:
                n = stats["frames"]
                print(
                    f"[TIMING] {'BYPASS ' if state.bypass else 'REFINED'} "
                    f"fps={n / elapsed:5.1f} | "
                    f"grab+retrieve {stats['capture'] / n:5.1f}/{stats['capture_max']:5.1f} ms | "
                    f"process {stats['process'] / n:5.1f}/{stats['process_max']:5.1f} ms | "
                    f"send {stats['send'] / n:5.1f}/{stats['send_max']:5.1f} ms | "
                    f"no-data {100.0 * stats['removed'] / stats['pixels']:5.2f}% | "
                    f"filled {100.0 * stats['filled'] / stats['pixels']:5.2f}%"
                )
                window_start = time.perf_counter()
                stats = {
                    key: (0 if isinstance(value, int) else 0.0)
                    for key, value in stats.items()
                }

    except KeyboardInterrupt:
        pass
    finally:
        ndi.send_destroy(ndi_sender)
        ndi.destroy()
        zed.close()


if __name__ == "__main__":
    main()
