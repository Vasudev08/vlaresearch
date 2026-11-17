# UGV Project

ROS 2 Jazzy + Gazebo Harmonic simulation of a UGV (camera, IMU, lidar).

**New machine? See [SETUP.md](SETUP.md)** for the quick start (scripts in `scripts/`).

## Setup
- WSL2 Ubuntu 24.04
- ROS 2 Jazzy, `ros-jazzy-ros-gz`

## Build
    cd ~/ugv_project
    colcon build --symlink-install
    source install/setup.bash

## Run
    ros2 launch ugv_sim sim.launch.py      # sim + bridge + RViz (lidar & camera views)
    ros2 launch ugv_sim sim.launch.py rviz:=false   # without RViz
    ros2 run ugv_nodes teleop_arrows       # drive with the arrow keys (second terminal)