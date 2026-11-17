# Project context
- Environment: WSL2 Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic
- Packages in src/: ugv_sim (world, launch, bridge config), ugv_nodes (Python nodes)
- Robot model in Gazebo: vehicle_blue, topics bridged to /cmd_vel and /odom
- Goal: sim of a UGV with RGB camera, IMU and lidar for traversability / VLA research
- Build: colcon build --symlink-install
- I am learning ROS 2: explain changes, and prefer small steps over big rewrites