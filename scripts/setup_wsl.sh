#!/usr/bin/env bash
# One-shot setup for a fresh Ubuntu 24.04 (WSL2 or native): installs ROS 2 Jazzy,
# Gazebo Harmonic bridge packages, builds this workspace.
# Safe to re-run: steps that are already done are skipped.
#
# Usage:  scripts/setup_wsl.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if ! grep -q 'VERSION_ID="24.04"' /etc/os-release; then
  echo "This script targets Ubuntu 24.04 (ROS 2 Jazzy). Found:"; grep PRETTY_NAME /etc/os-release
  exit 1
fi

if [ ! -d /opt/ros/jazzy ]; then
  echo "==> Adding the ROS 2 apt repository"
  sudo apt update
  sudo apt install -y software-properties-common curl
  sudo add-apt-repository -y universe
  VER=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
        | grep -F '"tag_name"' | awk -F'"' '{print $4}')
  CODENAME=$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
  curl -L -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${VER}/ros2-apt-source_${VER}.${CODENAME}_all.deb"
  sudo dpkg -i /tmp/ros2-apt-source.deb
fi

echo "==> Installing packages (ROS 2 Jazzy desktop, Gazebo bridge, build tools)"
sudo apt update
sudo apt install -y \
  ros-jazzy-desktop \
  ros-jazzy-ros-gz \
  python3-colcon-common-extensions \
  mesa-utils

echo "==> Building the workspace"
# ROS's setup.bash reads variables it never defines, which `set -u` treats as fatal.
set +u
source /opt/ros/jazzy/setup.bash
set -u
colcon build --symlink-install

echo
echo "Done. Next:"
echo "  scripts/check_gpu.sh     # see whether Gazebo can use your GPU"
echo "  scripts/run.sh           # start the simulation"
