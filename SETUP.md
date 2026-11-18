# Quick start on a new Windows laptop (WSL2)

Goal: from a fresh Windows machine to a driving robot in about 30 minutes
(most of it is downloads).

> **Work laptop?** Check that your IT policy allows WSL2/Ubuntu. Clone this repo with your
> personal GitHub account; do not reuse work credentials.

## 1. Windows side (once)

1. Install the latest **NVIDIA driver** from nvidia.com (Windows driver only; never install a Linux
   NVIDIA driver inside WSL).
2. **Already have WSL2 with Ubuntu 24.04? Skip the install.** Check in PowerShell:
   ```
   wsl -l -v
   ```
   You want to see `Ubuntu-24.04` with VERSION `2`. (If it says VERSION 1, run
   `wsl --set-version Ubuntu-24.04 2`.) Otherwise install it, in PowerShell as administrator:
   ```
   wsl --install -d Ubuntu-24.04
   ```
   Reboot if asked, then open **Ubuntu 24.04** from the Start menu and create a user.
3. Either way, update WSL itself (PowerShell): `wsl --update`
4. Windows 11 (or Windows 10 22H2 with a recent WSL) shows Linux GUI windows automatically (WSLg).

## 2. Get the code and build (inside Ubuntu)

Work inside the Linux home folder (`~`), not `/mnt/c/...`, which is much slower.
```
sudo apt update && sudo apt install -y git
git clone https://github.com/Vasudev08/vlaresearch.git ~/ugv_project
cd ~/ugv_project
scripts/setup_wsl.sh
```
`setup_wsl.sh` installs ROS 2 Jazzy, the Gazebo bridge, RViz and builds the workspace. It asks for
your `sudo` password and is safe to re-run.

## 3. Check whether Gazebo can use the GPU

```
scripts/check_gpu.sh
```
- If it says **GPU reports OpenGL >= 4.3**: run with `USE_GPU=1 scripts/run.sh`.
- If it says **< 4.3** or **no GPU path**: use the plain `scripts/run.sh` (CPU rendering; slower
  but works). An Intel Iris Xe laptop landed here: its GPU path crashed on our terrain.

## 4. Run

Terminal 1:
```
cd ~/ugv_project
scripts/run.sh                 # or: USE_GPU=1 scripts/run.sh
```
You get a Gazebo window and an RViz window (3D lidar + 2D lidar in 3D view, camera and depth
images on the left; tick "Depth points" to also show the depth camera as 3D points).

Terminal 2, click it to give it focus:
```
cd ~/ugv_project
scripts/teleop.sh
```
Up/Down = speed, Left/Right = turn, Space = stop, `q` = quit.

Stop the simulation with **Ctrl+C in terminal 1**.

### Recording data (optional, terminal 3, while the sim runs)

```
scripts/record.sh              # everything, to a rosbag in bags/   (~15 MB/s)
scripts/log_dataset.sh         # training samples to datasets/<date>_<time>/ (2 per second)
scripts/log_dataset.sh run1 5  # ... to datasets/run1/, 5 per second
```
Stop either with Ctrl+C. A dataset folder holds `rgb/*.png`, `depth/*.npy` (metres) and
`samples.csv` (true pose, speeds, command, IMU per sample); see the top of
[dataset_logger.py](src/ugv_nodes/ugv_nodes/dataset_logger.py) for the columns.

## World

The robot starts on a flat area (z = 1 m) with a few obstacles: a rock, a post, a log you
might climb, and a wall. Around it, each direction is a different kind of terrain:

| Direction (from the start, facing +x) | Terrain |
|---|---|
| ahead (+x) | ramp up to a plateau with cliff edges |
| left (+y) | steep round hill |
| behind (-x) | boulder field |
| right (-y) | 1 m deep trench |

To change it, edit [make_heightmap.py](src/ugv_sim/tools/make_heightmap.py) and run it from
`src/ugv_sim/worlds/`.

## Topics

| Topic | Type | What |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | drive commands (in) |
| `/odom` | `nav_msgs/Odometry` | wheel odometry (2D: z/roll/pitch are always 0) |
| `/ground_truth/odom` | `nav_msgs/Odometry` | true 3D pose and velocity from the simulator |
| `/imu` | `sensor_msgs/Imu` | 100 Hz IMU |
| `/scan` | `sensor_msgs/LaserScan` | 2D lidar, 360 beams |
| `/camera/image_raw`, `/camera/camera_info` | `sensor_msgs/Image`, `CameraInfo` | RGB camera 640x480 |
| `/depth_camera/depth`, `/depth_camera/camera_info` | `sensor_msgs/Image` (32FC1), `CameraInfo` | depth in metres, 320x240, same view as the RGB camera |
| `/depth_camera/depth/points` | `sensor_msgs/PointCloud2` | depth camera as 3D points |
| `/lidar3d/points` | `sensor_msgs/PointCloud2` | 3D lidar, 16 rings x 512 beams, ±15° |

## Troubleshooting

- **Everything is slow:** check for leftover simulations with `pgrep -a "gz sim"`. Each one keeps
  using CPU. Stop old ones (Ctrl+C in their terminal, or `kill <pid>` for a specific one).
  Close RViz with `scripts/run.sh rviz:=false` to save more CPU.
- **Gazebo closes immediately with `TerraShadowGenerator failed to compile`:** the GPU renderer is
  too old for the terrain. Run without `USE_GPU=1`.
- **No GUI windows appear:** `wsl --update` in PowerShell, then `wsl --shutdown` and reopen Ubuntu.
- **Arrow keys do nothing:** the teleop terminal must be focused (click it).
- **Regenerate the terrain:** `python3 src/ugv_sim/tools/make_heightmap.py src/ugv_sim/worlds/heightmap.png 7`
  (last number = random seed), then `colcon build --symlink-install`.
