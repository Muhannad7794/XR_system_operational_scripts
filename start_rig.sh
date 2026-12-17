#!/bin/bash
echo "Maximizing Jetson Performance..."
sudo nvpmodel -m 0
sudo jetson_clocks

echo "Cleaning up lingering background processes..."
killall Xvfb 2>/dev/null
rm -f /tmp/.X*-lock
killall -9 python3 2>/dev/null
killall -9 ZED_livelink_mono 2>/dev/null
tmux kill-session -t zed_rig 2>/dev/null

echo "Initializing Tracking Pipeline..."
tmux new-session -d -s zed_rig -c ~/VP_Sys_launcher

# Top pane: rig streamer. Owns the camera and sends LiveLink tracking (UDP)
# and the depth map (NDI) from a single ZED SDK instance.
tmux send-keys -t zed_rig:0.0 'python3 zed_ndi_streamer.py' C-m

# Bottom pane: clock responder (answers time requests from the workstation)
tmux split-window -v -t zed_rig:0 -c ~/VP_Sys_launcher
tmux send-keys -t zed_rig:0.1 'python3 zed_clock_responder.py' C-m

# Keep the window open and attached
tmux attach-session -t zed_rig