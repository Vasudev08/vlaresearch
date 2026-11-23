"""Turn the event camera's event stream into an image you can watch in RViz.

An event camera does not output frames. It outputs events: (x, y, time, polarity)
each time one pixel's brightness changes by more than a threshold. To look at
them, we collect all events from a short time window (default 33 ms, i.e. a
30 fps view) and paint them onto a white image:

    blue pixel = ON event  (got brighter)
    red pixel  = OFF event (got darker)

When the robot stands still in a static scene the image stays white (no
change = no events); edges light up as soon as it moves.

Subscribes:  /event_camera/events       (event_camera_plugin/msg/EventArray)
Publishes:   /event_camera/event_image  (sensor_msgs/Image, rgb8)
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from event_camera_plugin.msg import EventArray


class EventVisualizer(Node):
    def __init__(self):
        super().__init__('event_visualizer')
        # Length of the accumulation window in milliseconds
        self.declare_parameter('window_ms', 33.0)
        self.window_ns = int(self.get_parameter('window_ms').value * 1e6)

        # The plugin publishes with "sensor data" QoS (best effort), so the
        # subscriber must use a compatible QoS or it will receive nothing.
        self.sub = self.create_subscription(
            EventArray, '/event_camera/events', self.on_events,
            qos_profile_sensor_data)
        self.pub = self.create_publisher(Image, '/event_camera/event_image', 10)

        self.frame = None          # HxWx3 uint8 image being accumulated
        self.window_start = None   # sim time (ns) the current window started
        self.event_count = 0

    def on_events(self, msg: EventArray):
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

        if self.frame is None or self.frame.shape[:2] != (msg.height, msg.width):
            self.frame = np.full((msg.height, msg.width, 3), 255, np.uint8)
            self.window_start = stamp_ns

        if msg.events:
            # Copy the event fields into numpy arrays, then paint all at once
            xs = np.fromiter((e.x for e in msg.events), np.int32, len(msg.events))
            ys = np.fromiter((e.y for e in msg.events), np.int32, len(msg.events))
            on = np.fromiter((e.polarity for e in msg.events), bool, len(msg.events))
            self.frame[ys[on], xs[on]] = (0, 0, 255)     # blue = ON
            self.frame[ys[~on], xs[~on]] = (255, 0, 0)   # red = OFF
            self.event_count += len(msg.events)

        # Window full: publish the image and start a fresh one
        if stamp_ns - self.window_start >= self.window_ns:
            img = Image()
            img.header = msg.header
            img.height, img.width = self.frame.shape[:2]
            img.encoding = 'rgb8'
            img.step = img.width * 3
            img.data = self.frame.tobytes()
            self.pub.publish(img)
            self.get_logger().debug(f'{self.event_count} events in window')
            self.frame[:] = 255
            self.window_start = stamp_ns
            self.event_count = 0


def main():
    rclpy.init()
    node = EventVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
