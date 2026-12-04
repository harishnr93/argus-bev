#!/usr/bin/env python
"""Phase 12, stage 2 of the py123d integration: neutral py123d dumps -> KITTI object format (main environment).

    python -I scripts/export_py123d_kitti.py --dump ~/argus_data/av2_dump --out ~/argus_data/av2_kitti/object \\
        --split-name av2_subset --map av2-sensor_train=train --map av2-sensor_val=val

Writes <out>/training/{velodyne,image_2,image_3,calib,label_2}, <out>/devkit/mapping/{train_mapping,train_rand}.txt,
<out>/export_meta.json and configs/splits/<split-name>_{train,val}.txt (frame ids are sequential, logs never straddle
splits because they come from the dataset's own train / val splits). Geometry: argus_bev/datasets/py123d_kitti.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.datasets.py123d_kitti import (CLASS_MAP, KittiWriter, calib_text, ground_height, label_lines,  # noqa: E402
                                             rectify_image, stereo_rectification, velo_from_ego)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split-name", default="av2_subset")
    ap.add_argument("--map", action="append", default=[], help="<py123d split>=<train|val>")
    args = ap.parse_args()
    split_of = dict(m.split("=") for m in args.map)
    w = KittiWriter(args.out.expanduser())
    ids = {"train": [], "val": []}
    meta = {"source": str(args.dump), "class_map": CLASS_MAP, "logs": {}}
    k = 0
    for split_dir in sorted(p for p in args.dump.expanduser().iterdir() if p.is_dir()):
        target = split_of.get(split_dir.name)
        if target is None:
            continue
        for log_dir in sorted(p for p in split_dir.iterdir() if (p / "rig.json").is_file()):
            rig = json.loads((log_dir / "rig.json").read_text())
            L, R = rig["cameras"]["left"], rig["cameras"]["right"]
            rect = stereo_rectification(np.array(L["K"]), np.array(L["D"]), np.array(R["K"]), np.array(R["D"]),
                                        np.array(L["T_ego_cam"]), np.array(R["T_ego_cam"]), tuple(L["hw"]))
            frames = sorted(log_dir.glob("*.npz"), key=lambda p: int(p.stem))
            gz = [g for g in (ground_height(np.load(f)["points_ego"]) for f in frames[::max(1, len(frames) // 12)]) if g is not None]
            ground = float(np.median(gz)) if gz else 0.0
            T_ve = velo_from_ego(rig["lidar_xyz_ego"][:2], ground)        # ego -> virtual velodyne
            T_cl_ego = np.linalg.inv(np.array(L["T_ego_cam"]))
            Tr_velo_to_cam = T_cl_ego @ np.linalg.inv(T_ve)                 # velodyne -> left camera
            R0 = rect.R1
            T_rect_velo = np.eye(4)
            T_rect_velo[:3, :3] = R0
            T_rect_velo = T_rect_velo @ Tr_velo_to_cam
            calib = calib_text(rect.P_left, rect.P_right, R0, Tr_velo_to_cam)
            n_lab = {}
            for f in frames:
                z = np.load(f)
                pts = z["points_ego"].copy()
                pts[:, :3] = pts[:, :3] @ T_ve[:3, :3].T + T_ve[:3, 3]
                pts[:, 3] = np.clip(pts[:, 3] / 255.0, 0, 1)
                b = z["boxes_ego"].copy()
                b[:, :3] = b[:, :3] @ T_ve[:3, :3].T + T_ve[:3, 3]
                keep = [i for i, lab in enumerate(z["labels"]) if str(lab) in CLASS_MAP]
                cls = [CLASS_MAP[str(z["labels"][i])] for i in keep]
                lines = label_lines(b[keep], cls, [int(z["num_points"][i]) for i in keep], T_rect_velo, rect.P_left)
                for ln in lines:
                    n_lab[ln.split()[0]] = n_lab.get(ln.split()[0], 0) + 1
                il = cv2.imread(str(f.with_name(f.stem + "_left.jpg")))[..., ::-1]
                ir = cv2.imread(str(f.with_name(f.stem + "_right.jpg")))[..., ::-1]
                fid = f"{k:06d}"
                w.write(fid, pts, rectify_image(il, rect.map_l, rect), rectify_image(ir, rect.map_r, rect), calib, lines,
                        f"{rig['dataset']} {rig['log']} {int(z['t_lidar_us'])}")
                ids[target].append(fid)
                k += 1
            meta["logs"][rig["log"]] = {"split": target, "frames": len(frames), "ground_z_ego": ground,
                                        "baseline_m": rect.baseline, "crop_top": rect.crop_top, "crop_h": rect.crop_h,
                                        "scale": rect.scale, "labels": n_lab, "location": rig.get("location")}
            print(f"{target} {rig['log']}: {len(frames)} frames, ground z {ground:+.2f} m, baseline {rect.baseline:.3f} m, "
                  f"labels {n_lab}", flush=True)
    meta["frames"] = {s: len(v) for s, v in ids.items()}
    w.finish(meta)
    for s, v in ids.items():
        (REPO_ROOT / "configs/splits" / f"{args.split_name}_{s}.txt").write_text("".join(x + "\n" for x in v))
    print("frames:", meta["frames"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
