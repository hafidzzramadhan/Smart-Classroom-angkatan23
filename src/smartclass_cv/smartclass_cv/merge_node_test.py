import rclpy, datetime, copy, time, cv2, base64, numpy as np
from rclpy.node import Node
from std_msgs.msg import String, Int64
from sensor_msgs.msg import CompressedImage
from smartclass_msgs.msg import BondingBoxCv, BondingBox, FrameCv, ResultCv
from cv_bridge import CvBridge
from queue import Queue
from collections import OrderedDict

FACE_ANNOTATIONS = {'face', 'recognition', 'expression'}
COLORS = {"face": (0,255,200), "recognition": (0,255,0), "expression": (255,0,0), "gesture": (0,0,255), "activity": (255,255,0), "person": (255,0,255)}

def draw_box_label(img, boxes):
    for b in boxes or []:
        w, h = int(b.bondingbox.size_x), int(b.bondingbox.size_y)
        x, y = int(b.bondingbox.center.position.x - w/2), int(b.bondingbox.center.position.y - h/2)
        c = COLORS.get(b.name, (255,255,255))
        cv2.rectangle(img, (x, y), (x+w, y+h), c, 2)
        pos = (x+6, y+30) if b.name in ("activity","gesture") else (max(0,x), max(22,y-10))
        cv2.putText(img, b.label or "Unknown", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75, c, 2)
    return img

class BondingBoxMerger(Node):
    def __init__(self):
        super().__init__("BondingBoxMerger")
        self.declare_parameter("fusion_timeout_s", 18.0)
        self.declare_parameter("no_face_grace_s", 13.0)
        self.declare_parameter("expect_recognition", False)
        self.fusion_timeout_s = float(self.get_parameter("fusion_timeout_s").value)
        self.no_face_grace_s = float(self.get_parameter("no_face_grace_s").value)
        self.expect_recognition = bool(self.get_parameter("expect_recognition").value)
        self.bridge = CvBridge()
        self.create_subscription(Int64, "/cv/stream", self.stream_callback, 10)
        self.create_subscription(FrameCv, "/cv/frame", self.frame_callback, 10)
        self.create_subscription(BondingBoxCv, "/cv/bondingbox/face", self.face_detection_callback, 10)
        for topic, fn in [("face_identity", self.recognition_callback), ("face_analysis", self.recognition_callback), ("face_emotion", self.emotion_callback), ("activity", self.activity_callback), ("gesture", self.gesture_callback), ("person", self.person_callback)]:
            self.create_subscription(BondingBoxCv, f"/cv/bondingbox/{topic}", fn, 10)
        self.pub_foxglove = self.create_publisher(CompressedImage, "/cv/frame/image", 10)
        self.pub_result = self.create_publisher(ResultCv, "/cv/frame/result", 10)
        self.pub_web = self.create_publisher(String, "/cv/frame/web", 100)
        self.lastPublish, self.QBox, self.QStream = Int64(), {}, Queue()
        self.frame_cache, self.frame_meta, self.last_face_label = OrderedDict(), OrderedDict(), {}
        self.last_published_seq, self.CurrentResult, self.base64 = 0, ResultCv(), String()
        self.create_timer(0.03, self._flush_fusion)
        self.get_logger().info("Siap memproses (Exact Sync 18s + Fikri API aktif)")

    def _drop_seq(self, seq):
        self.frame_cache.pop(seq, None); self.frame_meta.pop(seq, None); self.QBox.pop(str(seq), None)

    def _cache_frame(self, msg: FrameCv, img):
        seq = int(msg.frame_sequence.data)
        ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok: return
        self.frame_cache[seq] = {"jpeg": enc.tobytes(), "camera_id": msg.camera_id, "frame_id": msg.frame_id, "frame_sampling": int(msg.frame_sampling.data)}
        self.frame_meta[seq] = {"arrived": time.monotonic(), "face_tids": set(), "done_tids": set()}
        self.frame_cache.move_to_end(seq); self.frame_meta.move_to_end(seq)
        while len(self.frame_cache) > 2000:
            self._drop_seq(self.frame_cache.popitem(last=False)[0])

    def _is_frame_ready(self, seq, now):
        meta = self.frame_meta.get(seq)
        if not meta: return False
        age, tids = now - meta["arrived"], meta["face_tids"]
        if age >= self.fusion_timeout_s: return True
        if not tids: return age >= self.no_face_grace_s
        return tids.issubset(meta["done_tids"]) if self.expect_recognition else (age >= 0.04)

    def _publish_exact_fusion(self, seq):
        if seq <= self.last_published_seq or seq not in self.frame_cache:
            self._drop_seq(seq); return False
        cached, ann = self.frame_cache[seq], self.QBox.get(str(seq), {})
        enriched = {k[1] for k in ann if isinstance(k, tuple) and k[0] in ('recognition', 'expression')}
        bondings = []
        for k, b in ann.items():
            if isinstance(k, tuple) and k[0] == 'face':
                if k[1] in enriched: continue
                if k[1] in self.last_face_label:
                    b = copy.deepcopy(b); b.name = "recognition"; b.label = self.last_face_label[k[1]]
            bondings.append(b)
        img = cv2.imdecode(np.frombuffer(cached["jpeg"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None: return False
        if bondings: img = draw_box_label(img, bondings)
        ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        if not ok: return False
        msg = ResultCv(camera_id=cached["camera_id"], frame_id=cached["frame_id"], frame_sequence=seq, frame_sampling=cached["frame_sampling"], timestamp_pub=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), bondingboxs=bondings, image_base64=base64.b64encode(enc).decode('utf-8'))
        self.base64.data = msg.image_base64
        self.pub_result.publish(msg); self.CurrentResult = msg; self.last_published_seq = seq
        for s in [s for s in self.frame_cache if s <= seq]: self._drop_seq(s)
        return True

    def _flush_fusion(self):
        now = time.monotonic()
        for seq in list(self.frame_meta.keys()):
            if seq <= self.last_published_seq: self._drop_seq(seq)
            elif self._is_frame_ready(seq, now): self._publish_exact_fusion(seq)
            else: break

    def stream_callback(self, msg: Int64):
        self.QStream.put(msg, block=False)
        while self.QStream.qsize() > 1: self.QStream.get()
        self.lastPublish.data = self.QStream.get().data

    def frame_callback(self, msg: FrameCv):
        img = self.bridge.imgmsg_to_cv2(msg.frame_image, desired_encoding='bgr8')
        self._cache_frame(msg, img)
        ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            im = CompressedImage(format='jpeg', data=enc.tobytes()); im.header.stamp = self.get_clock().now().to_msg()
            self.pub_foxglove.publish(im)

    def face_detection_callback(self, msg: BondingBoxCv):
        seq, tid = int(msg.frame_sequence.data), int(msg.bondingbox_id.data)
        if seq <= self.last_published_seq: return
        self.QBox.setdefault(str(seq), {})[("face", tid)] = BondingBox(name="face", label=f"Face ID {tid}", confident_level=float(msg.confident_level), bondingbox=copy.deepcopy(msg.bondingbox))
        if seq in self.frame_meta: self.frame_meta[seq]["face_tids"].add(tid)

    def _store_ai_result(self, msg: BondingBoxCv, name: str):
        seq, tid = int(msg.frame_sequence.data), int(msg.bondingbox_id.data)
        if name in ('recognition', 'expression') and msg.label and msg.label != "unknown":
            self.last_face_label[tid] = msg.label; self.expect_recognition = True
        if seq <= self.last_published_seq: return
        lbl = self.last_face_label.get(tid, msg.label or name) if (msg.label == "unknown" and tid in self.last_face_label) else (msg.label or name)
        self.QBox.setdefault(str(seq), {})[(name, tid) if name in FACE_ANNOTATIONS else object()] = BondingBox(name=name, label=lbl, confident_level=msg.confident_level, bondingbox=copy.deepcopy(msg.bondingbox))
        if name in ('recognition', 'expression') and seq in self.frame_meta:
            self.frame_meta[seq]["done_tids"].add(tid)

    def recognition_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "recognition")
    def emotion_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "expression")
    def activity_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "activity")
    def gesture_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "gesture")
    def person_callback(self, msg: BondingBoxCv): self._store_ai_result(msg, "person")

def main():
    rclpy.init(); node = BondingBoxMerger(); rclpy.spin(node); node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
