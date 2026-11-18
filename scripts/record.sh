#!/usr/bin/env bash
# Record all sensor, odometry and command topics to a rosbag while you drive.
# Run it in its own terminal while the sim is running; stop with Ctrl+C.
#
# Usage:
#   scripts/record.sh            # writes bags/<date>_<time>/
#   scripts/record.sh my_run     # writes bags/my_run/
#
# Play a bag back later (with the sim NOT running, since both publish the same topics):
#   ros2 bag info bags/<name>
#   ros2 bag play bags/<name> --clock     # --clock republishes the recorded sim time
#
# Size: roughly 15 MB per second of driving (mostly camera images and point clouds).
set -e
cd "$(dirname "$0")/.."
set +u  # ROS's setup.bash reads variables it never defines
source /opt/ros/jazzy/setup.bash
source install/setup.bash

NAME="${1:-$(date +%Y%m%d_%H%M%S)}"
mkdir -p bags

TOPICS=(
  /clock                      # simulation time, needed to replay in sync
  /cmd_vel                    # the "action": what the driver asked for
  /odom                       # where the robot is and how fast it moves
  /imu                        # angular velocity + acceleration (bumps, tilt)
  /scan                       # 2D lidar
  /lidar3d/points             # 3D lidar point cloud
  /camera/image_raw           # RGB image
  /camera/camera_info
  /depth_camera/depth         # depth image (metres, float)
  /depth_camera/camera_info
  /tf /tf_static              # sensor positions on the robot
)

echo "Recording to bags/$NAME  (Ctrl+C to stop)"
# mcap is ROS 2 Jazzy's default bag format; the depth point cloud is skipped
# because it can be rebuilt from the depth image + camera_info.
exec ros2 bag record --storage mcap -o "bags/$NAME" "${TOPICS[@]}"
