#!/usr/bin/env python3
import base64, cv2, numpy as np, rclpy
from rclpy.node import Node
from smartclass_msgs.msg import ResultCv

class ExactFusionViewer(Node):
    def __init__(self):
        super().__init__('merge_viewer')
        self.sub = self.create_subscription(ResultCv, '/cv/frame/result', self.cb, 10)
        self.get_logger().info('Exact Fusion Viewer aktif pada /cv/frame/result')
    def cb(self, msg: ResultCv):
        raw = base64.b64decode(msg.image_base64)
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None: return
        for b in (msg.bondingboxs or []):
            w, h = int(b.bondingbox.size_x), int(b.bondingbox.size_y)
            x, y = int(b.bondingbox.center.position.x - w / 2), int(b.bondingbox.center.position.y - h / 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, b.label or "Unknown", (max(0, x), max(22, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Seq: {msg.frame_sequence} | Faces: {len(msg.bondingboxs)}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('EXACT FUSION VIEWER - /cv/frame/result', frame)
        cv2.waitKey(1)

def main():
    rclpy.init(); node = ExactFusionViewer()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    node.destroy_node(); cv2.destroyAllWindows(); rclpy.shutdown()

if __name__ == '__main__': main()
