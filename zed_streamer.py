import pyzed.sl as sl
import SpoutGL


def main():
    zed = sl.Camera()

    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD1080
    init_params.camera_fps = 30
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    # init_params.depth_minimum_distance = 0.3  # Minimum depth boundary in metres; defines the 0.0 end of the normalised depth range
    # init_params.depth_maximum_distance = 15.0  # Maximum depth boundary in metres; defines the 1.0 end of the normalised depth range

    # compute depth for Spout
    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"[ERROR] Camera failed to open: {err}")
        exit(1)

    # 1. Enable Network Streaming (For the Live Link .exe)
    stream_params = sl.StreamingParameters()
    stream_params.codec = sl.STREAMING_CODEC.H265
    stream_params.port = 30000
    zed.enable_streaming(stream_params)

    # 2. Setup Spout Sender (For Unreal Engine Depth)
    spout_sender = SpoutGL.SpoutSender()
    spout_sender.setSenderName("ZED_Depth")

    print("\n=======================================================")
    print(" [STREAM ACTIVE] Live Link Broadcast on 127.0.0.1:30000")
    print(" [SPOUT ACTIVE] Depth Texture broadcasting as 'ZED_Depth'")
    print(" Leave this window open. Press Ctrl+C to stop.")
    print("=======================================================\n")

    runtime = sl.RuntimeParameters()
    image_depth = sl.Mat()

    try:
        while True:
            if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:

                # Retrieve the normalized 8-bit depth map for AR occlusion
                zed.retrieve_image(image_depth, sl.VIEW.DEPTH)

                # Grab dimensions and raw pixel array
                width = image_depth.get_width()
                height = image_depth.get_height()
                depth_data = image_depth.get_data()

                # Send directly to Spout
                # (0x80E1 is the mathematical constant for GL_BGRA format)
                spout_sender.sendImage(depth_data, width, height, 0x80E1, False, 0)

    except KeyboardInterrupt:
        print("\n[INFO] Shutting down stream...")
        spout_sender.releaseSender()
        zed.disable_streaming()
        zed.close()


if __name__ == "__main__":
    main()
