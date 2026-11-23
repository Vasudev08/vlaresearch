import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('ugv_sim')
    ros_gz_sim_share = get_package_share_directory('ros_gz_sim')

    world = LaunchConfiguration('world')

    declare_world = DeclareLaunchArgument(
        'world',
        default_value=os.path.join(pkg_share, 'worlds', 'ugv_world.sdf'),
        description='Path to the SDF world file',
    )

    declare_gz_args = DeclareLaunchArgument(
        'gz_args',
        default_value='-r',
        description="Gazebo options. Headless (no window, e.g. for automated tests): "
                    "gz_args:='-s -r --headless-rendering'",
    )

    declare_rviz = DeclareLaunchArgument(
        'rviz',
        default_value='true',
        description='Open RViz2 with the lidar and camera views (rviz:=false to skip)',
    )

    # Start Gazebo (-r = run immediately instead of starting paused)
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_share, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': [LaunchConfiguration('gz_args'), ' ', world]}.items(),
    )

    # Bridge Gazebo <-> ROS 2 topics
    #   '@' = bidirectional, '[' = Gazebo -> ROS, ']' = ROS -> Gazebo
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ugv_bridge',
        output='screen',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/model/vehicle_blue/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/model/vehicle_blue/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            # True 3D pose from the simulator (wheel odometry above is 2D only)
            '/ground_truth/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            # Depth camera: float image (metres), its point cloud, and lens info
            '/depth_camera/depth@sensor_msgs/msg/Image[gz.msgs.Image',
            '/depth_camera/depth/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
            '/depth_camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            # 3D lidar point cloud
            '/lidar3d/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
            # Demo world only (demo_world.sdf): chase camera behind the robot and an
            # overhead camera, for videos. In other worlds these topics just stay silent.
            '/chase_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/overview_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
        ],
        # Rename the long Gazebo topic names to the short ROS names
        remappings=[
            ('/model/vehicle_blue/cmd_vel', '/cmd_vel'),
            ('/model/vehicle_blue/odometry', '/odom'),
        ],
    )

    # --- Visualisation (RViz2) -------------------------------------------
    # Gazebo doesn't publish the sensor poses to ROS, so RViz wouldn't know where
    # the lidar and camera sit on the robot. These static transforms (TF) tell it.
    # Values must match the sensor <pose> entries (relative to the chassis link)
    # in the world file.
    def static_tf(x, z, child):
        return Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['--x', str(x), '--y', '0', '--z', str(z),
                       '--frame-id', 'vehicle_blue/chassis',
                       '--child-frame-id', child],
        )

    lidar_tf = static_tf(0.5, 0.4, 'vehicle_blue/chassis/lidar')
    camera_tf = static_tf(1.07, 0.15, 'vehicle_blue/chassis/camera')
    depth_tf = static_tf(1.07, 0.15, 'vehicle_blue/chassis/depth_camera')
    lidar3d_tf = static_tf(-0.3, 0.8, 'vehicle_blue/chassis/lidar3d')

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(pkg_share, 'rviz', 'ugv.rviz')],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return LaunchDescription([
        declare_world, declare_gz_args, declare_rviz, gz_sim, bridge,
        lidar_tf, camera_tf, depth_tf, lidar3d_tf, rviz,
    ])
