#!/usr/bin/env python3

import base64
import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from smartclass_msgs.msg import ResultCv


class ExactViewer(Node):

    def __init__(self):
        super().__init__('exact_viewer')

        self.sub = self.create_subscription(
            ResultCv,
            '/cv/frame/result',
            self.image_callback,
            10
        )

        self.get_logger().info(
            'Viewing synchronized frames'
        )

    def image_callback(self, msg):
        data = base64.b64decode(msg.image_base64)
        frame = cv2.imdecode(
            np.frombuffer(data, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if frame is not None:
            print(f'Frame sequence: {msg.frame_sequence}')
            cv2.imshow('EXACT FRAME VIEWER', frame)
            cv2.waitKey(1)


def main():
    rclpy.init()
    node = ExactViewer()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
