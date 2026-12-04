import rclpy, datetime, copy, time, cv2, base64
import numpy as np
from rclpy.node import Node
from std_msgs.msg import String, Int64
from sensor_msgs.msg import CompressedImage
from smartclass_msgs.msg import BondingBoxCv, BondingBox, FrameCv, ResultCv
from cv_bridge import CvBridge
from queue import Queue
from collections import OrderedDict

FACE_ANNOTATIONS = {'face', 'recognition', 'expression'}

def draw_box_label(cv_image, bondingboxs):
    if not bondingboxs:
        return cv_image
    colors = {"face": (0,255,200), "recognition": (0,255,0), "expression": (255,0,0), "gesture": (0,0,255), "activity": (255,255,0), "person": (255,0,255)}
    for box in bondingboxs:
        w, h = int(box.bondingbox.size_x), int(box.bondingbox.size_y)
        x, y = int(box.bondingbox.center.position.x - w/2), int(box.bondingbox.center.position.y - h/2)
        color = colors.get(box.name, (255,255,255))
        cv2.rectangle(cv_image, (x, y), (x+w, y+h), color, 2)
        pos = (x+6, y+30) if box.name in ("activity","gesture") else (max(0,x), max(22,y-10))
        cv2.putText(cv_image, box.label or "Unknown", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    return cv_image

class BondingBoxMerger(Node):
    def __init__(self):
        super().__init__("BondingBoxMerger")
        self.declare_parameter("fusion_timeout_s", 3.0)
        self.declare_parameter("no_face_grace_s", 2.5)
        self.declare_parameter("expect_recognition", False)
        self.fusion_timeout_s = float(self.get_parameter("fusion_timeout_s").value)
        self.no_face_grace_s = float(self.get_parameter("no_face_grace_s").value)
        self.expect_recognition = bool(self.get_parameter("expect_recognition").value)
        self.bridge = CvBridge()
        self.create_subscription(Int64, "/cv/stream", self.stream_callback, 10)
        self.create_subscription(FrameCv, "/cv/frame", self.frame_callback, 10)
        self.create_subscription(BondingBoxCv, "/cv/bondingbox/face", self.face_detection_callback, 10)
        self.create_subscription(BondingBoxCv, "/cv/bondingbox/face_identity", self.recognition_callback, 10)
        self.create_subscription(BondingBoxCv, "/cv/bondingbox/face_analysis", self.recognition_callback, 10)
        self.create_subscription(BondingBoxCv, "/cv/bondingbox/face_emotion", self.emotion_callback, 10)
        self.create_subscription(BondingBoxCv, "/cv/bondingbox/activity", self.activity_callback, 10)
        self.create_subscription(BondingBoxCv, "/cv/bondingbox/gesture", self.gesture_callback, 10)
        self.create_subscription(BondingBoxCv, "/cv/bondingbox/person", self.person_callback, 10)
        self.pub_foxglove = self.create_publisher(CompressedImage, "/cv/frame/image", 10)
        self.pub_result = self.create_publisher(ResultCv, "/cv/frame/result", 10)
        self.pub_web = self.create_publisher(String, "/cv/frame/web", 100)
        self.lastPublish, self.QBox, self.QStream = Int64(), {}, Queue()
        self.frame_cache, self.frame_meta = OrderedDict(), OrderedDict()
        self.last_published_seq, self.CurrentResult, self.base64 = 0, ResultCv(), String()
        self.create_timer(0.03, self._flush_fusion)
        self.get_logger().info("Siap memproses (Exact Frame-Level Sync aktif)")

    def _cache_frame(self, msg: FrameCv, cv_image):
        seq = int(msg.frame_sequence.data)
        ok, enc = cv2.imencode('.jpg', cv_image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok: return
        self.frame_cache[seq] = {"jpeg": enc.tobytes(), "camera_id": msg.camera_id, "frame_id": msg.frame_id, "frame_sampling": int(msg.frame_sampling.data)}
        self.frame_cache.move_to_end(seq)
        self.frame_meta[seq] = {"arrived": time.monotonic(), "face_tids": set(), "done_tids": set()}
        self.frame_meta.move_to_end(seq)
        while len(self.frame_cache) > 1500:
            old, _ = self.frame_cache.popitem(last=False)
            self.frame_meta.pop(old, None); self.QBox.pop(str(old), None)

    def _is_frame_ready(self, seq, now):
        meta = self.frame_meta.get(seq)
        if meta is None: return False
        age, tids = now - meta["arrived"], meta["face_tids"]
        if age >= self.fusion_timeout_s: return True
        if not tids: return age >= self.no_face_grace_s
        return (age >= 0.04) if not self.expect_recognition else tids.issubset(meta["done_tids"])

    def _publish_exact_fusion(self, seq):
        if seq <= self.last_published_seq:
            self.frame_cache.pop(seq, None); self.frame_meta.pop(seq, None); self.QBox.pop(str(seq), None)
            return False
        cached = self.frame_cache.get(seq)
        if cached is None: return False
        ann = self.QBox.get(str(seq), {})
        enriched = {k[1] for k in ann if isinstance(k, tuple) and k[0] in ('recognition', 'expression')}
        bondings = [b for k, b in ann.items() if not (isinstance(k, tuple) and k[0] == 'face' and k[1] in enriched)]
        cv_img = cv2.imdecode(np.frombuffer(cached["jpeg"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if cv_img is None: return False
        if bondings: cv_img = draw_box_label(cv_img, bondings)
        msg = ResultCv(camera_id=cached["camera_id"], frame_id=cached["frame_id"], frame_sequence=seq, frame_sampling=cached["frame_sampling"])
        msg.timestamp_pub = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        msg.bondingboxs = bondings
        ok, enc = cv2.imencode('.jpg', cv_img, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        if not ok: return False
        msg.image_base64 = base64.b64encode(enc).decode('utf-8')
        self.base64.data = msg.image_base64
        self.pub_result.publish(msg)
        self.CurrentResult = msg
        self.last_published_seq = seq
        for s in [s for s in self.frame_cache if s <= seq]:
            self.frame_cache.pop(s, None); self.frame_meta.pop(s, None); self.QBox.pop(str(s), None)
        return True

    def _flush_fusion(self):
        now = time.monotonic()
        for seq in list(self.frame_meta.keys()):
            if seq <= self.last_published_seq:
                self.frame_cache.pop(seq, None); self.frame_meta.pop(seq, None); self.QBox.pop(str(seq), None)
            elif self._is_frame_ready(seq, now):
                self._publish_exact_fusion(seq)
            else:
                break

    def stream_callback(self, msg: Int64):
        self.QStream.put(msg, block=False)
        while self.QStream.qsize() > 1: self.QStream.get()
        self.lastPublish.data = self.QStream.get().data

    def frame_callback(self, msg: FrameCv):
        cv_img = self.bridge.imgmsg_to_cv2(msg.frame_image, desired_encoding='bgr8')
        self._cache_frame(msg, cv_img)
        ok, enc = cv2.imencode('.jpg', cv_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            im = CompressedImage(format='jpeg', data=enc.tobytes())
            im.header.stamp = self.get_clock().now().to_msg()
            self.pub_foxglove.publish(im)

    def face_detection_callback(self, msg: BondingBoxCv):
        seq, tid = int(msg.frame_sequence.data), int(msg.bondingbox_id.data)
        if seq <= self.last_published_seq: return
        box = BondingBox(name="face", label=f"Face ID {tid}", confident_level=float(msg.confident_level), bondingbox=copy.deepcopy(msg.bondingbox))
        self.QBox.setdefault(str(seq), {})[("face", tid)] = box
        if seq in self.frame_meta: self.frame_meta[seq]["face_tids"].add(tid)

    def _store_ai_result(self, msg: BondingBoxCv, name: str):
        seq, tid = int(msg.frame_sequence.data), int(msg.bondingbox_id.data)
        if seq <= self.last_published_seq: return
        box = BondingBox(name=name, label=msg.label or name, confident_level=msg.confident_level, bondingbox=copy.deepcopy(msg.bondingbox))
        self.QBox.setdefault(str(seq), {})[(name, tid) if name in FACE_ANNOTATIONS else object()] = box
        if name in ('recognition', 'expression') and seq in self.frame_meta:
            self.frame_meta[seq]["done_tids"].add(tid)
            self.expect_recognition = True

    def recognition_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "recognition")
    def emotion_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "expression")
    def activity_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "activity")
    def gesture_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "gesture")
    def person_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "person")

def main():
    rclpy.init()
    node = BondingBoxMerger()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
