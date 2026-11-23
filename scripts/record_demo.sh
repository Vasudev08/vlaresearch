#!/usr/bin/env bash
# Record everything the demo video needs into a rosbag (bags/demo_<time>/).
# Start it after the sim and the planning server, then start the navigator; stop with Ctrl+C.
#
# Usage:
#   scripts/record_demo.sh [NAME]
# Then make the video:
#   python3 scripts/render_demo.py bags/demo_NAME
#
# Size: roughly 25 MB per second of recording (raw camera images): ~6 GB for the 3.5 min
# trail demo. /event_camera/event_image and /event_camera/events (raw events, for offline
# processing such as ego-motion compensation; /imu gives the tilt, which /ground_truth/odom
# lacks) are only there with EVENT=1 scripts/run.sh (silent
# otherwise). Stop with ONE Ctrl+C and wait until it exits: it is still writing the file.
set -e
cd "$(dirname "$0")/.."
set +u
source /opt/ros/jazzy/setup.bash
# our workspace too: the recorder needs the event camera's message type (EventArray),
# otherwise it silently skips /event_camera/events
source install/setup.bash
set -u
NAME=${1:-$(date +%Y%m%d_%H%M%S)}
mkdir -p bags
echo "Recording to bags/demo_$NAME  (Ctrl+C to stop)"
exec ros2 bag record -o "bags/demo_$NAME" --topics \
  /chase_camera/image /overview_camera/image /camera/image_raw /vla/debug_image \
  /depth_camera/depth /lidar3d/points /ground_truth/odom /vla/status \
  /event_camera/event_image /event_camera/events /imu
