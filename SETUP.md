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
You get a Gazebo window and an RViz window (lidar points + camera image).

Terminal 2, click it to give it focus:
```
cd ~/ugv_project
scripts/teleop.sh
```
Up/Down = speed, Left/Right = turn, Space = stop, `q` = quit.

Stop the simulation with **Ctrl+C in terminal 1**.

## Topics

| Topic | Type | What |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | drive commands (in) |
| `/odom` | `nav_msgs/Odometry` | wheel odometry |
| `/imu` | `sensor_msgs/Imu` | 100 Hz IMU |
| `/scan` | `sensor_msgs/LaserScan` | 2D lidar, 360 beams |
| `/camera/image_raw`, `/camera/camera_info` | `sensor_msgs/Image`, `CameraInfo` | RGB camera 640x480 |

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
