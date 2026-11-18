"""Save synchronized (image, depth, pose, command) samples to disk for training.

While you drive, this node keeps the newest message from each topic. A timer
fires `rate_hz` times per second (simulation time), and each time it writes one
sample if the RGB and depth images are recent and taken at about the same time:

    <output_dir>/
        rgb/000000.png       640x480 colour image
        depth/000000.npy     320x240 float32, metres along the camera's forward
                             axis; inf = nothing within 30 m (e.g. sky)
        samples.csv          one row per sample (columns described below)

samples.csv columns:
    index, stamp            sample number and sim time (s) of the RGB image
    x, y, z                 true 3D position (m) in world coordinates, from
                            /ground_truth/odom (the robot starts at 0, 2, 1.33)
    roll, pitch, yaw        true orientation (rad); pitch/roll show slopes
    true_v                  true forward speed (m/s)
    v, w                    wheel-odometry speed (m/s) and turn rate (rad/s).
                            v much bigger than true_v = wheels slipping
    cmd_v, cmd_w            commanded speed / turn rate: the "action" label
    acc_x, acc_y, acc_z     IMU acceleration (m/s^2); vibration = rough ground
    gyro_x, gyro_y, gyro_z  IMU angular velocity (rad/s)

Parameters (set with --ros-args -p name:=value):
    output_dir   folder to write to (default: datasets/<date>_<time>)
    rate_hz      samples per second (default 2.0)
    max_skew     max time difference between RGB and depth image (default 0.15 s)
"""
import csv
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from PIL import Image as PILImage
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu


def stamp_to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def quaternion_to_rpy(q):
    """Convert a quaternion to roll, pitch, yaw (rad)."""
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


def image_to_numpy(msg):
    """Turn a sensor_msgs/Image into a numpy array (rgb8 or 32FC1 only).

    msg.data is one flat byte buffer. Each image row takes `msg.step` bytes,
    which can be a little more than width * bytes_per_pixel (padding), so we
    reshape to rows first and then cut each row to the real width.
    """
    if msg.encoding == 'rgb8':
        rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        return rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == '32FC1':
        rows = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)
        return rows[:, :msg.width]
    raise ValueError(f'unsupported image encoding {msg.encoding}')


class DatasetLogger(Node):
    COLUMNS = ['index', 'stamp', 'x', 'y', 'z', 'roll', 'pitch', 'yaw',
               'true_v', 'v', 'w',
               'cmd_v', 'cmd_w', 'acc_x', 'acc_y', 'acc_z',
               'gyro_x', 'gyro_y', 'gyro_z']

    def __init__(self):
        super().__init__('dataset_logger')
        default_dir = os.path.join('datasets', time.strftime('%Y%m%d_%H%M%S'))
        self.out_dir = self.declare_parameter('output_dir', default_dir).value
        rate_hz = self.declare_parameter('rate_hz', 2.0).value
        self.max_skew = self.declare_parameter('max_skew', 0.15).value

        # Newest message from each topic (None until the first one arrives)
        self.rgb = self.depth = self.odom = self.truth = self.imu = None
        self.cmd = Twist()  # no command yet = standing still

        def keep(name):
            return lambda msg: setattr(self, name, msg)

        self.create_subscription(Image, '/camera/image_raw', keep('rgb'), 5)
        self.create_subscription(Image, '/depth_camera/depth', keep('depth'), 5)
        self.create_subscription(Odometry, '/odom', keep('odom'), 10)
        self.create_subscription(Odometry, '/ground_truth/odom', keep('truth'), 10)
        self.create_subscription(Imu, '/imu', keep('imu'), 10)
        self.create_subscription(Twist, '/cmd_vel', keep('cmd'), 10)

        os.makedirs(os.path.join(self.out_dir, 'rgb'), exist_ok=True)
        os.makedirs(os.path.join(self.out_dir, 'depth'), exist_ok=True)
        self.csv_file = open(os.path.join(self.out_dir, 'samples.csv'), 'w', newline='')
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(self.COLUMNS)

        self.index = 0
        self.last_rgb_stamp = None
        self.create_timer(1.0 / rate_hz, self.save_sample)
        self.get_logger().info(f'Logging to {os.path.abspath(self.out_dir)} at {rate_hz} Hz')

    def save_sample(self):
        if None in (self.rgb, self.depth, self.odom, self.truth, self.imu):
            self.get_logger().info('Waiting for camera, depth, odom, ground truth, imu...',
                                   throttle_duration_sec=5.0)
            return

        rgb_t = stamp_to_sec(self.rgb.header.stamp)
        if rgb_t == self.last_rgb_stamp:
            return  # no new image since the last sample (e.g. sim paused)
        if abs(rgb_t - stamp_to_sec(self.depth.header.stamp)) > self.max_skew:
            return  # RGB and depth not from the same moment; wait for the next pair
        self.last_rgb_stamp = rgb_t

        name = f'{self.index:06d}'
        PILImage.fromarray(image_to_numpy(self.rgb)).save(
            os.path.join(self.out_dir, 'rgb', name + '.png'))
        np.save(os.path.join(self.out_dir, 'depth', name + '.npy'),
                image_to_numpy(self.depth))

        pose = self.truth.pose.pose
        wheel = self.odom.twist.twist
        acc, gyro = self.imu.linear_acceleration, self.imu.angular_velocity
        row = [self.index, rgb_t,
               pose.position.x, pose.position.y, pose.position.z,
               *quaternion_to_rpy(pose.orientation),
               self.truth.twist.twist.linear.x,
               wheel.linear.x, wheel.angular.z,
               self.cmd.linear.x, self.cmd.angular.z,
               acc.x, acc.y, acc.z, gyro.x, gyro.y, gyro.z]
        self.csv.writerow([row[0]] + [round(v, 4) for v in row[1:]])
        self.csv_file.flush()  # so the CSV is complete even if we are killed
        self.index += 1
        if self.index % 20 == 0:
            self.get_logger().info(f'{self.index} samples saved')

    def close(self):
        self.csv_file.close()
        # print, not get_logger(): after Ctrl+C ROS logging may already be shut down
        print(f'Done: {self.index} samples in {self.out_dir}')


def main():
    rclpy.init()
    node = DatasetLogger()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl+C
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
