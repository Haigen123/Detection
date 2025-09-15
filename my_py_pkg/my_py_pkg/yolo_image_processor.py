#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String, Bool
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import threading
import queue
import time


class NetworkOptimizedYoloProcessor(Node):
    def __init__(self):
        super().__init__('yolo_image_processor')

        # ✅ Shared QoS identical to camera publisher
        camera_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Subscribe to compressed camera images
        self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self._image_callback,
            qos_profile=camera_qos
        )

        # Control topic for enabling/disabling annotated image publishing
        self.create_subscription(
            Bool,
            '/yolo/enable_image_publishing',
            self._enable_callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        )

        # Publishers
        self.object_info_pub = self.create_publisher(
            String, '/object_info', QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        )
        self.detection_summary_pub = self.create_publisher(
            String, '/detection_summary', QoSProfile(depth=3, reliability=ReliabilityPolicy.BEST_EFFORT)
        )
        self.annotated_image_pub = self.create_publisher(
            CompressedImage, '/image_annotated/compressed',
            QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        )

        self.bridge = CvBridge()

        # Hardcoded model paths
        model1_path = Path.home() / "ros2_ws" / "src" / "my_py_pkg" / "models" / "best.pt"
        model2_path = Path.home() / "ros2_ws" / "src" / "my_py_pkg" / "models" / "new_model.pt"

        if not model1_path.exists():
            raise FileNotFoundError(f"Model not found: {model1_path}")
        if not model2_path.exists():
            raise FileNotFoundError(f"Model not found: {model2_path}")

        self.models = {
            "first": YOLO(str(model1_path)),
            "second": YOLO(str(model2_path))
        }

        # Target classes
        self.target_classes = {
            'red balloon',
            'blue balloon',
            'yellow balloon',
            'pink balloon',
            'white balloon',       # ✅ New class
            'orange traffic cone',
            'tennis ball',
            'hammer'
        }

        # Class colors
        self.class_colors = {
            'red balloon': (0, 0, 255),
            'blue balloon': (255, 0, 0),
            'yellow balloon': (0, 255, 255),
            'pink balloon': (255, 105, 180),
            'white balloon': (255, 255, 255),   # ✅ White color
            'orange traffic cone': (0, 140, 255),
            'tennis ball': (0, 255, 0),
            'hammer': (128, 128, 128)
        }

        # Processing setup
        self.frame_queue = queue.Queue(maxsize=2)
        self.publish_images = True
        self.last_frame_time = None

        # Worker thread
        self.worker_thread = threading.Thread(target=self._inference_worker, daemon=True)
        self.worker_thread.start()

        # Camera status timer
        self.create_timer(5.0, self._check_camera_status)

        self.get_logger().info("YOLO Image Processor Node Started")

    # -----------------------------------------------------------
    # Camera callback (producer)
    # -----------------------------------------------------------
    def _image_callback(self, msg):
        self.last_frame_time = time.time()

        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            self.get_logger().warn("Could not decode compressed image.")
            return

        try:
            self.frame_queue.put_nowait(frame)
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
                self.frame_queue.put_nowait(frame)
            except queue.Empty:
                pass

    # -----------------------------------------------------------
    # Enable/disable publishing of annotated images
    # -----------------------------------------------------------
    def _enable_callback(self, msg: Bool):
        self.publish_images = msg.data
        self.get_logger().info(
            f"Annotated image publishing {'ENABLED' if self.publish_images else 'DISABLED'}"
        )

    # -----------------------------------------------------------
    # Worker thread: processes frames
    # -----------------------------------------------------------
    def _inference_worker(self):
        while rclpy.ok():
            try:
                frame = self.frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            self._process_frame(frame)

    # -----------------------------------------------------------
    # Frame processing
    # -----------------------------------------------------------
    def _process_frame(self, frame):
        new_w = (frame.shape[1] // 32) * 32
        new_h = (frame.shape[0] // 32) * 32
        frame_resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        start_time = time.time()
        detections, info_parts = self._detect_with_model(self.models['first'], frame_resized)
        if not detections:
            detections, info_parts = self._detect_with_model(self.models['second'], frame_resized)
        inference_time = (time.time() - start_time) * 1000.0  # ms

        # Build summary
        summary = {}
        for (_, _, _, _, cls_name, _) in detections:
            summary[cls_name] = summary.get(cls_name, 0) + 1
        summary_str = ",".join([f"{k}:{v}" for k, v in summary.items()])

        # Publish results
        if detections:
            self.object_info_pub.publish(String(data="; ".join(info_parts)))
        if summary:
            self.detection_summary_pub.publish(String(data=summary_str))

        # ✅ Terminal log (mimics YOLO output)
        if detections:
            det_strs = [f"{cls}:{conf:.2f}" for (_, _, _, _, cls, conf) in detections]
            self.get_logger().info(
                f"Detections: {', '.join(det_strs)} | Inference {inference_time:.1f}ms"
            )
        else:
            self.get_logger().info(
                f"No objects detected | Inference {inference_time:.1f}ms"
            )

        # Annotated image publishing
        if self.publish_images:
            annotated = frame.copy()
            for (x1, y1, x2, y2, cls_name, conf) in detections:
                color = self.class_colors.get(cls_name, (0, 255, 0))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated, f"{cls_name} {conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
            _, enc = cv2.imencode('.jpg', annotated, encode_param)
            if enc is not None:
                compressed_msg = CompressedImage()
                compressed_msg.header.stamp = self.get_clock().now().to_msg()
                compressed_msg.format = "jpeg"
                compressed_msg.data = enc.tobytes()
                self.annotated_image_pub.publish(compressed_msg)

    # -----------------------------------------------------------
    # Model inference
    # -----------------------------------------------------------
    def _detect_with_model(self, model, frame):
        results = model(frame, verbose=False)
        detections, info_parts = [], []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = r.names[cls_id]
                if cls_name not in self.target_classes:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                detections.append((x1, y1, x2, y2, cls_name, conf))
                info_parts.append(f"{cls_name}:{conf:.2f}")

        return detections, info_parts

    # -----------------------------------------------------------
    # Camera status check
    # -----------------------------------------------------------
    def _check_camera_status(self):
        if self.last_frame_time is None or (time.time() - self.last_frame_time) > 5:
            self.get_logger().info("Waiting for camera images on /camera/image_raw/compressed ...")


def main(args=None):
    rclpy.init(args=args)
    node = NetworkOptimizedYoloProcessor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down YOLO processor.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

