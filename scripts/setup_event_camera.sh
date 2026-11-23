#!/usr/bin/env bash
# Fetch and build the Gazebo event camera plugin (third-party, not committed here:
# upstream has no LICENSE file yet). Pinned to a known-good commit.
#   https://github.com/Aachal-Sharma/gz_event_camera_plugin
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=https://github.com/Aachal-Sharma/gz_event_camera_plugin.git
COMMIT=2652ef36415041efdf8ea85ebc457ad9ec781cb9
DEST=src/gz_event_camera_plugin

if [ ! -d "$DEST/.git" ]; then
  git clone "$REPO" "$DEST"
fi
git -C "$DEST" fetch -q origin
git -C "$DEST" checkout -q "$COMMIT"

source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select event_camera_plugin ugv_sim ugv_nodes
echo "Done. Now: source install/setup.bash && ros2 launch ugv_sim event_sim.launch.py"
