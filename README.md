# UGV Project

ROS 2 Jazzy + Gazebo Harmonic simulation of a UGV (RGB + depth camera, IMU, 2D + 3D lidar) on
varied terrain, with tools to record rosbags and log training datasets.

## Quick start (new Windows laptop)

1. *Skip if you already have WSL2 with Ubuntu 24.04* (check in PowerShell: `wsl -l -v`; it should
   list `Ubuntu-24.04` with VERSION `2`). Otherwise, in PowerShell (admin):
   `wsl --install -d Ubuntu-24.04`. Either way, run `wsl --update` and make sure the latest
   NVIDIA driver is installed on the Windows side.
2. Open Ubuntu 24.04 and run:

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
    scripts/record.sh                      # record all topics to bags/ (third terminal)
    scripts/log_dataset.sh                 # save RGB/depth/pose/command samples to datasets/

## Vision-language-action models
Kept separate from ROS 2, in [vla/](vla/README.md): its own Python environment, ignored by colcon.

    vla/setup_vamos.sh                     # once: installs VAMOS + its model inside vla/ (~13 GB)
    vla/vamos.sh <image> --goal X Y        # draw VAMOS's predicted paths on a camera frame
    vla/serve.sh                           # live loop, terminal 2: planning server (VAMOS + path checker)
    scripts/vla_navigate.sh 9 0            # live loop, terminal 3: drive to world point (9, 0)