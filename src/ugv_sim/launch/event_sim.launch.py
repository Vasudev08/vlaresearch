"""The normal UGV simulation plus a simulated event camera.

Reuses sim.launch.py (Gazebo, bridge, TFs) and only adds the event-camera parts:
  - tells Gazebo where to find the EventCameraPlugin shared library
  - loads ugv_event_world.sdf (ugv_world.sdf + an event camera on the robot)
  - bridges the grayscale source frames (/event_camera/image) to ROS 2
  - a static TF for the event camera frame
  - event_visualizer: turns events into an image for RViz
  - RViz with an extra "Events" image panel

The events themselves (/event_camera/events) do NOT go through ros_gz_bridge:
the bridge only knows standard message types, so the plugin publishes them
directly to ROS 2 from inside Gazebo.

Usage:
  ros2 launch ugv_sim event_sim.launch.py
  ros2 launch ugv_sim event_sim.launch.py rviz:=false gz_args:='-s -r --headless-rendering'
"""
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('ugv_sim')

    declare_world = DeclareLaunchArgument(
        'world',
        default_value=os.path.join(pkg_share, 'worlds', 'ugv_event_world.sdf'),
        description='World file; it must contain an EventCameraPlugin sensor',
    )
    declare_gz_args = DeclareLaunchArgument('gz_args', default_value='-r')
    declare_rviz = DeclareLaunchArgument('rviz', default_value='true')

    # Gazebo searches GZ_SIM_SYSTEM_PLUGIN_PATH for <plugin filename="...">.
    # "Append" keeps any paths that are already set.
    plugin_path = AppendEnvironmentVariable(
        'GZ_SIM_SYSTEM_PLUGIN_PATH',
        os.path.join(get_package_prefix('event_camera_plugin'), 'lib'),
    )

    # The normal simulation, with our world. RViz is started below instead,
    # with a config that has the extra Events panel.
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_share, 'launch', 'sim.launch.py')),
        launch_arguments={
            'world': LaunchConfiguration('world'),
            'gz_args': LaunchConfiguration('gz_args'),
            'rviz': 'false',
        }.items(),
    )

    # The grayscale frames the events are computed from (useful for comparison)
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='event_camera_bridge',
        arguments=['/event_camera/image@sensor_msgs/msg/Image[gz.msgs.Image'],
    )

    # The plugin stamps events with frame_id "event_camera" (hard-coded in the
    # plugin). Same pose as the sensor <pose> in the world file.
    event_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=['--x', '1.07', '--z', '0.15',
                   '--frame-id', 'vehicle_blue/chassis',
                   '--child-frame-id', 'event_camera'],
    )

    visualizer = Node(
        package='ugv_nodes',
        executable='event_visualizer',
        parameters=[{'window_ms': 33.0}],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(pkg_share, 'rviz', 'ugv_event.rviz')],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return LaunchDescription([
        declare_world, declare_gz_args, declare_rviz,
        plugin_path, sim, bridge, event_tf, visualizer, rviz,
    ])
