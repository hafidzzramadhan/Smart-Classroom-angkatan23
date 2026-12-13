import time
import rclpy

from rclpy.node import Node
from rclpy.serialization import serialize_message
from smartclass_msgs.msg import ResultCv

from dynamic_buffer_v04 import DynamicBuffer
from performance_logger import PerformanceLogger


class DynamicBufferNode(Node):

    def __init__(self):

        super().__init__('dynamic_buffer_node_v04')

        self.declare_parameter(
            'input_topic', '/cv/frame/result'
        )

        self.declare_parameter(
            'output_topic', '/cv/frame/buffered'
        )

        input_topic = self.get_parameter(
            'input_topic'
        ).value

        output_topic = self.get_parameter(
            'output_topic'
        ).value

        if input_topic == output_topic:
            raise ValueError('Topics must be different')

        self.buffer = DynamicBuffer()
        self.logger = PerformanceLogger('dynamic_v04')

        self.next_playback = None
        self.last_arrival = None
        self.last_playback = None

        self.publisher = self.create_publisher(
            ResultCv, output_topic, 10
        )

        self.subscription = self.create_subscription(
            ResultCv, input_topic,
            self.receive_frame, 10
        )

        self.playback_timer = self.create_timer(
            0.01, self.playback
        )

        self.monitor_timer = self.create_timer(
            2.0, self.monitor
        )

        self.logger.log(
            'START', status=self.buffer.status()
        )

        self.get_logger().info(
            'DYNAMIC BUFFER V0.4 + LOGGER READY'
        )

    def receive_frame(self, msg):

        now = time.monotonic()
        sequence = int(msg.frame_sequence)

        interval = (
            (now - self.last_arrival) * 1000
            if self.last_arrival is not None
            else None
        )

        self.last_arrival = now

        message_size = len(serialize_message(msg))

        accepted = self.buffer.push(
            sequence, msg, message_size, now
        )

        self.logger.log(
            'ARRIVAL' if accepted else 'NOT_QUEUED',
            sequence=sequence,
            status=self.buffer.status(),
            arrival_ns=round(now * 1e9),
            interarrival_ms=interval
        )

    def playback(self):

        now = time.monotonic()

        if self.next_playback is None:

            if self.buffer.resource.capacity <= 0:
                return

            if len(self.buffer.queue) < self.buffer.target:
                return

            self.next_playback = now

        if now < self.next_playback:
            return

        previous_underflows = self.buffer.underflows

        result = self.buffer.pop(now)

        if result is None:

            self.next_playback = None

            if self.buffer.underflows > previous_underflows:

                self.logger.log(
                    'UNDERFLOW',
                    status=self.buffer.status()
                )

            return

        sequence, msg, arrival = result

        self.publisher.publish(msg)

        published = time.monotonic()

        interval = (
            (published - self.last_playback) * 1000
            if self.last_playback is not None
            else None
        )

        self.last_playback = published

        waiting_ms = (now - arrival) * 1000

        self.logger.log(
            'PLAYBACK',
            sequence=sequence,
            status=self.buffer.status(),
            arrival_ns=round(arrival * 1e9),
            playback_ns=round(now * 1e9),
            waiting_ms=waiting_ms,
            playback_interval_ms=interval
        )

        self.next_playback = now + (
            self.buffer.playback_interval()
        )

        self.get_logger().info(
            f'PLAY seq={sequence} '
            f'wait={waiting_ms:.2f}ms'
        )

    def monitor(self):

        self.buffer.refresh_capacity()

        self.logger.sample_resources()

        self.logger.log(
            'MONITOR',
            status=self.buffer.status()
        )

        self.logger.flush()

        self.get_logger().info(
            str(self.buffer.status())
        )


def main(args=None):

    rclpy.init(args=args)
    node = DynamicBufferNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        status = node.buffer.status()

        node.logger.log('FINAL', status=status)
        node.logger.close()

        print('FINAL:', status)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
