# UGV Project

ROS 2 Jazzy + Gazebo Harmonic simulation of a UGV (camera, IMU, lidar).

## Quick start (new Windows laptop)

1. In PowerShell (admin), once: `wsl --install -d Ubuntu-24.04`, then `wsl --update`.
   Also install the latest NVIDIA driver on the Windows side.
2. In Ubuntu:

        sudo apt update && sudo apt install -y git
        git clone https://github.com/Vasudev08/vlaresearch.git ~/ugv_project
        cd ~/ugv_project
        scripts/setup_wsl.sh     # installs ROS 2 Jazzy + Gazebo bridge, builds (asks for sudo)
        scripts/check_gpu.sh     # can Gazebo use the GPU? (needs OpenGL >= 4.3)
        scripts/run.sh           # start the sim (USE_GPU=1 scripts/run.sh to use the GPU)

3. In a second terminal (click it to focus): `scripts/teleop.sh`
   Up/Down = speed, Left/Right = turn, Space = stop, `q` = quit.

Stop the sim with Ctrl+C. Full guide and troubleshooting: [SETUP.md](SETUP.md).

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