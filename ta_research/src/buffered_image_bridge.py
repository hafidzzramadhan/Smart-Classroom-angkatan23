"""Ubah ResultCv keluaran Dynamic Buffer menjadi CompressedImage untuk viewer."""

import base64

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from smartclass_msgs.msg import ResultCv


class BufferedImageBridge(Node):

    def __init__(self):
        super().__init__('buffered_image_bridge')
        self.publisher = self.create_publisher(
            CompressedImage, '/cv/frame/buffered_image', 10
        )
        self.subscription = self.create_subscription(
            ResultCv, '/cv/frame/buffered', self.forward, 10
        )

    def forward(self, msg):
        image = CompressedImage()
        image.header.stamp = self.get_clock().now().to_msg()
        image.format = 'jpeg'
        image.data = base64.b64decode(msg.image_base64)
        self.publisher.publish(image)


def main():
    rclpy.init()
    node = BufferedImageBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
