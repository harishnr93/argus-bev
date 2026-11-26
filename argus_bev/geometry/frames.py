"""Coordinate-frame conventions shared by all ARGUS-BEV modules (see docs/coordinate_frames.md).

* **LiDAR / BEV frame** (KITTI Velodyne): x forward, y left, z up, right-handed, metres.
* **Rectified camera frame** (KITTI cam0 after ``R0_rect``): x right, y down, z forward, metres.
  The four KITTI cameras share this orientation; camera *i* differs by a translation only.
* **Image frame**: u right (columns), v down (rows), pixels. Integer (u, v) is a pixel *centre*
  (OpenCV/KITTI convention), so the image covers u in [-0.5, W - 0.5) and v in [-0.5, H - 0.5).
* **Canonical 3D box** (LiDAR frame): ``(x, y, z, l, w, h, yaw)``; (x, y, z) geometric centre,
  l along the heading, w across it, h vertical, yaw about +z counter-clockwise from +x in [-pi, pi).
* **KITTI label box** (rectified camera frame): ``(x, y, z, h, w, l, ry)``; (x, y, z) the *bottom*
  centre, ry about camera +y (down), ry = 0 when the object faces camera +x.

Transforms are 4x4 homogeneous matrices named ``T_<to>_from_<from>``:
``p_to = T_to_from_from @ p_from``; they compose right-to-left.
"""

from __future__ import annotations

import torch

# Ideal axis permutation LiDAR -> camera (cam_x = -lidar_y, cam_y = -lidar_z, cam_z = lidar_x).
# Used by tests, plausibility checks and illustrations only; real data uses calibration files.
NOMINAL_R_CAM_FROM_LIDAR = torch.tensor(
    [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=torch.float64
)

KITTI_CLASSES = ("Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc")
