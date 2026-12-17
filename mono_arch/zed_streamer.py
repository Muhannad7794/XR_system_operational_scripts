import pyzed.sl as sl
import SpoutGL
import numpy as np

# Depth range constants in metres.
# These define the physical working range of the depth map.
# Pixels closer than DEPTH_MIN_M are clamped to 0.0 (black).
# Pixels farther than DEPTH_MAX_M are clamped to 1.0 (white).
# These values must match DepthMin_cm and DepthMax_cm in the UE5 material
# (converted: DEPTH_MIN_M * 100 = DepthMin_cm, DEPTH_MAX_M * 100 = DepthMax_cm).
DEPTH_MIN_M = 0.5
DEPTH_MAX_M = 6.0
DEPTH_RANGE_M = DEPTH_MAX_M - DEPTH_MIN_M


def main():
    zed = sl.Camera()

    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD1080
    init_params.camera_fps = 30
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL

    # Explicitly set the coordinate unit to METER.
    # The ZED SDK default is MILLIMETER. Without this line, sl.MEASURE.DEPTH
    # returns values in the range 300–15000 (millimetres) instead of 0.3–15.0 (metres),
    # which breaks the normalisation against DEPTH_MIN_M and DEPTH_MAX_M above.
    init_params.coordinate_units = sl.UNIT.METER

    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"[ERROR] Camera failed to open: {err}")
        exit(1)

    # Enable network streaming so ZED_Livelink_mono.exe can receive the ZED data stream.
    stream_params = sl.StreamingParameters()
    stream_params.codec = sl.STREAMING_CODEC.H265
    stream_params.port = 30000
    zed.enable_streaming(stream_params)

    # Initialise the Spout sender that broadcasts the depth texture to Unreal Engine.
    spout_sender = SpoutGL.SpoutSender()
    spout_sender.setSenderName("ZED_Depth")

    print("\n=======================================================")
    print(" [STREAM ACTIVE] Live Link Broadcast on 127.0.0.1:30000")
    print(" [SPOUT ACTIVE]  Depth Texture broadcasting as 'ZED_Depth'")
    print(f" Coordinate unit: METER")
    print(f" Depth range: {DEPTH_MIN_M}m (black = 0.0) to {DEPTH_MAX_M}m (white = 1.0)")
    print(" Encoding: linear grayscale BGRA uint8 — R channel = normalised depth")
    print(" Leave this window open. Press Ctrl+C to stop.")
    print("=======================================================\n")

    runtime = sl.RuntimeParameters()

    # sl.MEASURE.DEPTH retrieves a per-pixel float32 buffer of actual depth values.
    # With coordinate_units set to METER, values are in metres.
    # Invalid pixels (no stereo correspondence found) are set to NaN in this buffer.
    depth_measure = sl.Mat()

    try:
        while True:
            if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:

                # Retrieve the raw float depth buffer in metres per pixel.
                zed.retrieve_measure(depth_measure, sl.MEASURE.DEPTH)

                # get_data() returns a numpy array of shape (H, W) with dtype float32.
                depth_float = depth_measure.get_data()

                # Replace NaN and Inf values produced by invalid stereo pixels.
                # Invalid pixels are mapped to DEPTH_MAX_M so they appear white (far),
                # allowing CG elements to composite through regions where depth cannot
                # be measured rather than being blocked by phantom near values.
                depth_float = np.nan_to_num(
                    depth_float, nan=DEPTH_MAX_M, posinf=DEPTH_MAX_M, neginf=DEPTH_MIN_M
                )

                # Normalise depth to the [0.0, 1.0] range.
                # 0.0 = DEPTH_MIN_M (closest mapped distance).
                # 1.0 = DEPTH_MAX_M (farthest mapped distance).
                depth_norm = (depth_float - DEPTH_MIN_M) / DEPTH_RANGE_M

                # Clamp to [0, 1] to remove any values outside the configured range.
                depth_norm = np.clip(depth_norm, 0.0, 1.0)

                # Convert normalised float [0.0, 1.0] to uint8 [0, 255].
                depth_uint8 = (depth_norm * 255.0).astype(np.uint8)

                # Pack the scalar depth value into all three colour channels of a BGRA image.
                # R = G = B = normalised depth scalar.
                # In the UE5 material, sampling the R channel of this texture gives the
                # normalised depth value directly, without any further conversion.
                h, w = depth_uint8.shape
                bgra = np.zeros((h, w, 4), dtype=np.uint8)
                bgra[:, :, 0] = depth_uint8  # B channel
                bgra[:, :, 1] = depth_uint8  # G channel
                bgra[:, :, 2] = depth_uint8  # R channel — read by the UE5 material
                bgra[:, :, 3] = 255  # A channel — fully opaque

                # Transmit the BGRA frame to Spout.
                # 0x80E1 is the OpenGL constant GL_BGRA.
                spout_sender.sendImage(bgra.tobytes(), w, h, 0x80E1, False, 0)

    except KeyboardInterrupt:
        print("\n[INFO] Shutting down stream...")
        spout_sender.releaseSender()
        zed.disable_streaming()
        zed.close()


if __name__ == "__main__":
    main()
