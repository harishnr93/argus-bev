"""ROS 2 adapter loopback test (needs a sourced ROS 2 installation; skipped otherwise).

    source ~/ros2_humble/install/setup.bash
    PYTHONPATH=$PYTHONPATH:$PWD .venv/bin/python -m pytest tests/integration/test_ros2_adapter.py -q

A KITTI val frame is published as PointCloud2 + rectified left/right Image messages; the ARGUS-BEV node must publish
the same detections (JSON + MarkerArray) as direct inference on that frame.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("visualization_msgs.msg")

REPO = Path(__file__).resolve().parents[2]
CKPT = REPO / "checkpoints/p11_rd_nll_nb/latest.pt"
ROOT = REPO / "data/kitti_native/object"
FID = "000008"
pytestmark = pytest.mark.skipif(not (CKPT.is_file() and (ROOT / "training/velodyne_fov").is_dir()),
                                reason="needs the final checkpoint and the KITTI native copy")


def test_ros2_node_matches_direct_inference():
    from sensor_msgs.msg import Image, PointCloud2, PointField
    from std_msgs.msg import String
    from visualization_msgs.msg import MarkerArray

    from argus_bev.datasets.kitti import KittiFrame
    from argus_bev.inference.engine import InferenceEngine
    from argus_bev.ros2.conversions import xyzi_to_pointcloud2
    from argus_bev.ros2.node import ArgusBevNode

    eng = InferenceEngine.from_checkpoint(CKPT)
    ref = eng.run(FID)
    rclpy.init()
    try:
        node = ArgusBevNode(engine=eng, calib_file=str(ROOT / f"training/calib/{FID}.txt"))
        io = rclpy.create_node("argus_bev_test_io")
        got: dict = {}
        io.create_subscription(String, "/argus_bev/detections_json", lambda m: got.setdefault("json", m.data), 10)
        io.create_subscription(MarkerArray, "/argus_bev/detections", lambda m: got.setdefault("markers", m), 10)
        pub_p = io.create_publisher(PointCloud2, "/argus_bev/points", 1)
        pub_l = io.create_publisher(Image, "/argus_bev/image_left", 1)
        pub_r = io.create_publisher(Image, "/argus_bev/image_right", 1)
        kf = KittiFrame(FID, ROOT)
        pts = np.load(ROOT / f"training/velodyne_fov/{FID}.npy")
        stamp = io.get_clock().now().to_msg()

        def image_msg(a):
            m = Image()
            m.header.stamp, m.header.frame_id = stamp, "camera"
            m.height, m.width, m.encoding, m.step = a.shape[0], a.shape[1], "rgb8", a.shape[1] * 3
            m.data = a.tobytes()
            return m

        fields, step, data = xyzi_to_pointcloud2(pts)
        pc = PointCloud2()
        pc.header.stamp, pc.header.frame_id = stamp, "velodyne"
        pc.height, pc.width, pc.point_step, pc.row_step = 1, len(pts), step, step * len(pts)
        pc.fields = [PointField(name=n, offset=o, datatype=d, count=1) for n, o, d in fields]
        pc.is_dense, pc.data = True, data
        ex = rclpy.executors.SingleThreadedExecutor()
        ex.add_node(node)
        ex.add_node(io)
        t_end = time.time() + 5
        while time.time() < t_end:                              # let discovery connect the topics
            ex.spin_once(timeout_sec=0.1)
            if pub_p.get_subscription_count() and pub_l.get_subscription_count():
                break
        pub_l.publish(image_msg(kf.image_left))
        pub_r.publish(image_msg(kf.image_right))
        for _ in range(5):
            ex.spin_once(timeout_sec=0.1)
        pub_p.publish(pc)
        t_end = time.time() + 120
        while time.time() < t_end and not {"json", "markers"} <= set(got):
            ex.spin_once(timeout_sec=0.2)
        assert "json" in got, "node published no detections"
        d = json.loads(got["json"])
        assert d["modalities_used"] == ["lidar", "rgb", "depth"]
        b = np.array(d["boxes"])
        assert b.shape == tuple(ref.boxes.shape)
        np.testing.assert_allclose(b, ref.boxes.numpy(), atol=2e-4)
        np.testing.assert_allclose(d["scores"], ref.scores.numpy(), atol=2e-4)
        n_vis = int((ref.scores >= 0.3).sum())
        boxes = [m for m in got["markers"].markers if m.ns == "boxes"]
        assert len(boxes) == n_vis and all(len(m.points) == 24 for m in boxes)
    finally:
        rclpy.shutdown()
