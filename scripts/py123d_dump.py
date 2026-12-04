#!/usr/bin/env python
"""Phase 12, stage 1 of the py123d integration: py123d Arrow logs -> neutral per-frame files (py123d environment).

    PY123D_DATA_ROOT=~/argus_data/py123d .venv-py123d/bin/python -I scripts/py123d_dump.py \\
        --data-root ~/argus_data/py123d --out ~/argus_data/av2_dump \\
        --split av2-sensor_train:2 --split av2-sensor_val:5

Reads every log of the given py123d splits through the py123d Scene API (``get_filtered_scenes``) and writes, for every
``stride``-th LiDAR sweep that has both stereo images:
  <out>/<split>/<log>/<timestamp_us>.npz   points_ego (N, 4) [x, y, z, intensity raw], boxes_ego (M, 7)
                                           [x, y, z_center, l, w, h, yaw] in the ego (IMU) frame, labels (native names),
                                           num_points, tracks, timestamps (LiDAR / left / right, us), ego pose
  <out>/<split>/<log>/<timestamp_us>_{left,right}.jpg   the two raw (distorted, unrectified) images
  <out>/<split>/<log>/rig.json                          intrinsics, distortion, camera->ego poses, image sizes,
                                                        LiDAR mounting position, dataset / location
Dataset-agnostic: any py123d dataset with one LiDAR stream, a calibrated stereo pair and 3D boxes works
(``--lidar``, ``--left``, ``--right``). Conversion to KITTI format happens in the main environment
(scripts/export_py123d_kitti.py), so this script needs only py123d + numpy + OpenCV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def quat_to_R(qw, qx, qy, qz) -> np.ndarray:
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_matrix(arr) -> np.ndarray:
    """py123d PoseSE3 array [x, y, z, qw, qx, qy, qz] -> 4x4."""
    T = np.eye(4)
    T[:3, :3] = quat_to_R(*arr[3:7])
    T[:3, 3] = arr[:3]
    return T


def boxes_in_ego(dets, T_ego_global: np.ndarray):
    """BoundingBoxSE3 arrays [x, y, z, qw, qx, qy, qz, l, w, h] (global) -> ego-frame [x, y, z, l, w, h, yaw]."""
    out, labels, npts, tracks = [], [], [], []
    for d in dets:
        a = np.asarray(d.bounding_box_se3.array, float)
        T = T_ego_global @ pose_matrix(a[:7])
        out.append([*T[:3, 3], a[7], a[8], a[9], float(np.arctan2(T[1, 0], T[0, 0]))])
        lab = d.attributes.label
        labels.append(getattr(lab, "name", str(lab)))
        n = d.attributes.num_lidar_points
        npts.append(-1 if n is None else int(n))
        tracks.append(str(d.attributes.track_token))
    return np.asarray(out, np.float64).reshape(-1, 7), labels, np.asarray(npts, np.int64), tracks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True, help="py123d data root (contains logs/, maps/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", action="append", required=True, help="<py123d split name>:<stride>, e.g. av2-sensor_val:5")
    ap.add_argument("--lidar", default="lidar_merged")
    ap.add_argument("--left", default="pcam_stereo_l")
    ap.add_argument("--right", default="pcam_stereo_r")
    ap.add_argument("--max-cam-dt-ms", type=float, default=60.0, help="max |camera - LiDAR| timestamp difference")
    args = ap.parse_args()
    from py123d.api import SceneFilter, get_filtered_scenes

    out = args.out.expanduser()
    for spec in args.split:
        split, _, stride = spec.partition(":")
        stride = int(stride or 1)
        scenes = get_filtered_scenes(SceneFilter(split_names=[split]), data_root=args.data_root.expanduser())
        seen = set()
        for sc in sorted(scenes, key=lambda s: s.log_name):
            if sc.log_name in seen:                       # one full-log scene per log (no duration filter)
                continue
            seen.add(sc.log_name)
            d = out / split / sc.log_name
            cams = {m.camera_name: m for m in sc.get_camera_metadatas().values()}
            cm = {k: v for k, v in sc.get_camera_metadatas().items()}
            ids = {str(k.name).lower(): v for k, v in cm.items()}
            if args.left not in ids or args.right not in ids:   # e.g. AV2 val 0b86f508: images present, no stereo calibration
                print(f"{split} {sc.log_name}: SKIPPED - no {args.left}/{args.right} camera metadata "
                      f"(cameras: {sorted(ids)})", flush=True)
                continue
            L, R = ids[args.left], ids[args.right]
            d.mkdir(parents=True, exist_ok=True)
            lid = sc.get_lidar_metadatas()
            top = next((m for m in lid.values() if "up" in m.lidar_name or "top" in m.lidar_name), next(iter(lid.values())))
            rig = {"dataset": sc.dataset, "split": split, "log": sc.log_name, "location": sc.location, "stride": stride,
                   "lidar_xyz_ego": [top.lidar_to_imu_se3.x, top.lidar_to_imu_se3.y, top.lidar_to_imu_se3.z],
                   "cameras": {}}
            for key, m in (("left", L), ("right", R)):
                k = m.intrinsics
                dist = m.distortion
                rig["cameras"][key] = {
                    "name": m.camera_name, "hw": [int(m.height), int(m.width)],
                    "K": [[k.fx, k.skew, k.cx], [0.0, k.fy, k.cy], [0.0, 0.0, 1.0]],
                    "D": [dist.k1, dist.k2, dist.p1, dist.p2, dist.k3] if dist is not None else [0.0] * 5,
                    "T_ego_cam": pose_matrix(np.asarray(m.camera_to_imu_se3.array, float)).tolist()}
            (d / "rig.json").write_text(json.dumps(rig, indent=1))
            n = 0
            for it in range(0, sc.number_of_iterations, stride):
                lidar = sc.get_lidar_at_iteration(it, lidar_id=args.lidar)
                cl = sc.get_camera_at_iteration(it, camera_id=args.left)
                cr = sc.get_camera_at_iteration(it, camera_id=args.right)
                if lidar is None or cl is None or cr is None:
                    continue
                tl = lidar.timestamp.time_us
                dts = [abs(c.timestamp.time_us - tl) / 1e3 for c in (cl, cr)]
                if max(dts) > args.max_cam_dt_ms:
                    continue
                ego = sc.get_ego_state_se3_at_iteration(it)
                T_ge = pose_matrix(np.asarray(ego.imu_se3.array, float))
                bx = sc.get_box_detections_se3_at_iteration(it)
                boxes, labels, npts, tracks = boxes_in_ego(bx.box_detections if bx is not None else [], np.linalg.inv(T_ge))
                inten = lidar.intensity
                pts = np.concatenate([lidar.xyz.astype(np.float32),
                                      (inten if inten is not None else np.zeros(len(lidar.xyz))).astype(np.float32)[:, None]], 1)
                np.savez(d / f"{tl}.npz", points_ego=pts, boxes_ego=boxes, labels=np.asarray(labels), num_points=npts,
                         tracks=np.asarray(tracks), t_lidar_us=tl, t_left_us=cl.timestamp.time_us, t_right_us=cr.timestamp.time_us,
                         T_global_ego=T_ge)
                for key, c in (("left", cl), ("right", cr)):
                    cv2.imwrite(str(d / f"{tl}_{key}.jpg"), np.ascontiguousarray(c.image[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 95])
                n += 1
            print(f"{split} {sc.log_name}: {n} frames (stride {stride})", flush=True)
            del cams
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
