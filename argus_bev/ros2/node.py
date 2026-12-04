"""Optional ROS 2 adapter: ARGUS-BEV as a ROS 2 node (tested with a ROS 2 Humble source build + rclpy, Python 3.10).

    source ~/ros2_humble/install/setup.bash                       # puts rclpy / message packages on PYTHONPATH
    PYTHONPATH=$PYTHONPATH:$PWD .venv/bin/python -m argus_bev.ros2.node --ros-args \\
        -p checkpoint:=checkpoints/p11_rd_nll_nb/latest.pt -p calib_file:=data/kitti_native/object/training/calib/000008.txt

Subscriptions (QoS depth 1: the newest message wins when inference is slower than the sensors)
  ~/points        sensor_msgs/PointCloud2   LiDAR in the KITTI LiDAR convention (x forward, y left, z up)
  ~/image_left    sensor_msgs/Image         rectified left colour image   (optional)
  ~/image_right   sensor_msgs/Image         rectified right colour image  (optional; stereo depth needs both)
Publications
  ~/detections       visualization_msgs/MarkerArray   3D boxes (LINE_LIST) + score text, in ``output_frame``
  ~/detections_json  std_msgs/String                  boxes, scores, predicted sigma, sensors used, latency
Parameters
  checkpoint, calib_file (KITTI calib txt: static rig calibration), device (auto|cuda|cpu), min_score (0.3),
  intensity_scale (1.0; 1/255 for 8-bit intensities), max_sync_dt (0.05 s between LiDAR and image stamps),
  output_frame ("velodyne")
Inference runs on every LiDAR message with the most recent images within ``max_sync_dt``; without synchronised
images the camera modalities are reported unavailable and the model runs on LiDAR alone (presence 0), the
configuration Phase 10 evaluated as camera_drop.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from argus_bev.ros2.conversions import detection_markers, detections_json, image_to_rgb, pointcloud2_to_xyzi

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile
    from sensor_msgs.msg import Image, PointCloud2
    from std_msgs.msg import String
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray
    HAVE_ROS = True
except ImportError:                                  # pragma: no cover - exercised only without ROS
    HAVE_ROS = False
    Node = object                                    # type: ignore[assignment,misc]


def stamp_s(msg) -> float:
    return float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)


class ArgusBevNode(Node):                            # type: ignore[misc]
    def __init__(self, engine=None, **overrides) -> None:
        if not HAVE_ROS:
            raise RuntimeError("rclpy / ROS 2 message packages not importable: source your ROS 2 setup first")
        super().__init__("argus_bev")
        p = {"checkpoint": "checkpoints/p11_rd_nll_nb/latest.pt", "calib_file": "", "device": "auto", "min_score": 0.3,
             "intensity_scale": 1.0, "max_sync_dt": 0.05, "output_frame": "velodyne"}
        p.update(overrides)
        for k, v in p.items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        from argus_bev.calibration.kitti import KittiCalibration
        from argus_bev.inference.engine import InferenceEngine
        if not g("calib_file"):
            raise ValueError("parameter calib_file (KITTI-format calibration of the rig) is required")
        self.calib = KittiCalibration.from_file(g("calib_file"))
        self.engine = engine or InferenceEngine.from_checkpoint(g("checkpoint"), device=g("device"))
        self.min_score, self.scale = float(g("min_score")), float(g("intensity_scale"))
        self.max_dt, self.out_frame = float(g("max_sync_dt")), str(g("output_frame"))
        q = QoSProfile(depth=1)
        self.left = self.right = None
        self.create_subscription(Image, "~/image_left", lambda m: setattr(self, "left", m), q)
        self.create_subscription(Image, "~/image_right", lambda m: setattr(self, "right", m), q)
        self.create_subscription(PointCloud2, "~/points", self.on_points, q)
        self.pub_markers = self.create_publisher(MarkerArray, "~/detections", 10)
        self.pub_json = self.create_publisher(String, "~/detections_json", 10)
        self.count = 0
        self.get_logger().info(f"ARGUS-BEV node ready: {self.engine.name} ({', '.join(self.engine.modalities)}) on "
                               f"{self.engine.device}")

    def _image(self, msg, t: float):
        if msg is None or abs(stamp_s(msg) - t) > self.max_dt:
            return None
        return image_to_rgb(msg.encoding, msg.height, msg.width, msg.step, bytes(msg.data))

    def on_points(self, msg) -> None:
        from argus_bev.inference.engine import MemoryFrame
        t = stamp_s(msg)
        fields = [(f.name, f.offset, f.datatype) for f in msg.fields]
        pts = pointcloud2_to_xyzi(fields, msg.point_step, bytes(msg.data), msg.width * msg.height, msg.is_bigendian, self.scale)
        self.count += 1
        frame = MemoryFrame(f"ros_{self.count:08d}", pts, self.calib, self._image(self.left, t), self._image(self.right, t))
        t0 = time.perf_counter()
        res = self.engine.run_frame(frame)
        total = (time.perf_counter() - t0) * 1e3
        boxes, scores = res.boxes.numpy(), res.scores.numpy()
        arr = MarkerArray()
        clear = Marker()
        clear.header = msg.header
        clear.header.frame_id = self.out_frame
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for spec in detection_markers(boxes, scores, self.min_score):
            m = Marker()
            m.header.stamp, m.header.frame_id = msg.header.stamp, self.out_frame
            m.ns, m.id, m.type, m.action = "boxes", spec["id"], Marker.LINE_LIST, Marker.ADD
            m.scale.x = 0.06
            m.color.r, m.color.g, m.color.b, m.color.a = spec["color"]
            m.pose.orientation.w = 1.0
            m.points = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in spec["points"]]
            arr.markers.append(m)
            tx = Marker()
            tx.header = m.header
            tx.ns, tx.id, tx.type, tx.action = "scores", spec["id"], Marker.TEXT_VIEW_FACING, Marker.ADD
            tx.pose.position.x, tx.pose.position.y, tx.pose.position.z = spec["position"]
            tx.pose.orientation.w = 1.0
            tx.scale.z, tx.text = 0.6, spec["text"]
            tx.color.r = tx.color.g = tx.color.b = tx.color.a = 1.0
            arr.markers.append(tx)
        self.pub_markers.publish(arr)
        s = String()
        s.data = detections_json(frame.frame_id, t, boxes, scores, None if res.sigma is None else res.sigma.numpy(),
                                 res.sigma_components, res.used, res.latency_ms, self.engine.name)
        self.pub_json.publish(s)
        self.get_logger().info(f"{frame.frame_id}: {int((scores >= self.min_score).sum())} boxes, sensors {'+'.join(res.used)}, "
                               f"model {res.latency_ms:.0f} ms, total {total:.0f} ms")


def main(argv=None) -> int:
    if not HAVE_ROS:
        print("rclpy not importable: source your ROS 2 setup (e.g. ~/ros2_humble/install/setup.bash)", file=sys.stderr)
        return 1
    rclpy.init(args=argv)
    node = ArgusBevNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
