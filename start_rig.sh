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

# Top Pane: Streamer
tmux send-keys -t zed_rig:0.0 'python3 zed_ndi_streamer.py' C-m

# Bottom Pane: Tracker (Wait 15 seconds for Neural AI and IMU to initialize)
tmux split-window -v -t zed_rig:0 -c ~/VP_Sys_launcher
tmux send-keys -t zed_rig:0.1 'sleep 5 && xvfb-run -a ./ZED_livelink_mono' C-m

# Keep the window open and attached
tmux attach-session -t zed_rig
