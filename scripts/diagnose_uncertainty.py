#!/usr/bin/env python
"""Phase 9 diagnosis: where does the detection-level over-confidence come from?

    python scripts/diagnose_uncertainty.py                       # p9_nll_xyz and p9_nll_xyz_nb
    python scripts/diagnose_uncertainty.py --runs p9_nll_xyz --step 6

Two measurements per run (every ``--step``-th frame, no augmentation, clean LiDAR):

1. ``uncertainty_train_frames.json``: the val protocol (decode -> match -> residual vs sigma) on
   *training* frames. Over-confidence here cannot be a train/val generalisation gap.
2. ``uncertainty_at_gt_cells.json``: regression and sigma read at each GT object's own centre cell,
   the only cell a radius-0 model is supervised at (teacher forcing: no decoding, no matching), on
   train and val frames, plus the fraction of objects whose GT cell is also the decoded heatmap peak.
   Calibrated here but not at decoded detections => the gap comes from decoding at unsupervised cells.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_uncertainty as AU  # noqa: E402
import evaluate_uncertainty as EU  # noqa: E402
from argus_bev.datasets.kitti_lidar import KittiLidarDetection, to_device  # noqa: E402
from argus_bev.losses.detection import gather_cells  # noqa: E402
from argus_bev.training.train_detector import frame_ids, make_loader  # noqa: E402
from argus_bev.uncertainty import evaluation as ue  # noqa: E402
from argus_bev.uncertainty.losses import component_residuals  # noqa: E402
from argus_bev.uncertainty.parameterization import UncertaintySpec  # noqa: E402
from argus_bev.utils.logging import get_logger  # noqa: E402

log = get_logger("diagnose_uncertainty")
MET = REPO_ROOT / "results/metrics/phase_09"


def train_frames(model, cfg, root: Path, step: int, dev) -> dict:
    ids = frame_ids(root, cfg, "train", None)[::step]
    r = EU.run_condition(model, cfg, root, ids, "clean", dev, 3)
    t = AU.matched(r)
    out = {"n_frames": len(ids), "n_matched": int(len(t["frame"]))}
    for c in ("x", "y", "z"):
        out[c] = ue.component_report(c, t[f"e_{c}"], t[f"s_{c}"]).as_dict() | {
            "variance_scale": ue.variance_scale(t[f"e_{c}"], t[f"s_{c}"])}
        log.info("  train frames %s: rmse %.3f mean sigma %.3f cov68 %.2f scale %.2f", c, out[c]["rmse"],
                 out[c]["mean_sigma"], out[c]["coverage_68"], out[c]["variance_scale"])
    return out


@torch.inference_mode()
def gt_cells(model, cfg, root: Path, split: str, step: int, dev) -> dict:
    spec = UncertaintySpec.from_config(cfg)
    c0 = copy.deepcopy(cfg)
    c0["detection"]["reg_radius"] = 0              # centre-cell targets only, whatever the model was trained with
    ds = KittiLidarDetection(root, frame_ids(root, cfg, split, None)[::step], c0, train=False)
    cell = float(model.head_grid.resolution)
    E, S, PK = [], [], []
    for b in make_loader(ds, False, 0, 0, 3):
        b = to_device(b, dev)
        o = model(b)
        mk = b["mask"][0]
        if not mk.any():
            continue
        idx = b["index"][:, mk]
        pred, lv = gather_cells(o["reg"], idx)[0], gather_cells(o["log_var"], idx)[0]
        E.append(component_residuals(pred, b["reg"][0, mk], spec, cell).cpu().numpy())
        S.append(torch.exp(0.5 * lv).cpu().numpy())
        heat = torch.sigmoid(o["heatmap"])
        mx = torch.nn.functional.max_pool2d(heat, 3, 1, 1)[0, 0].flatten()
        h = heat[0, 0].flatten()
        PK.append(((h[idx[0]] == mx[idx[0]]) & (h[idx[0]] > 0.1)).cpu().numpy())
    E, S, PK = np.concatenate(E), np.concatenate(S), np.concatenate(PK)
    out = {"n_objects": int(len(E)), "frac_gt_cell_is_peak": float(PK.mean())}
    for k, c in enumerate(spec.components[:3]):
        out[c] = {"all": ue.component_report(c, E[:, k], S[:, k]).as_dict() | {"variance_scale": ue.variance_scale(E[:, k], S[:, k])},
                  "peak_cells": ue.component_report(c, E[PK, k], S[PK, k]).as_dict()}
        log.info("  GT cells %-5s %s: rmse %.3f mean sigma %.3f cov68 %.2f scale %.2f (GT cell is the peak for %.2f)", split, c,
                 out[c]["all"]["rmse"], out[c]["all"]["mean_sigma"], out[c]["all"]["coverage_68"], out[c]["all"]["variance_scale"],
                 out["frac_gt_cell_is_peak"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=["p9_nll_xyz", "p9_nll_xyz_nb"])
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data/kitti_native/object")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = {"note": f"every {args.step}th training frame, no augmentation, clean; same decoding and matching as val", "runs": {}}
    gc = {"note": f"regression and sigma read at each GT object's own centre cell (teacher forcing), every {args.step}th frame, "
                  "no augmentation; all GT cars in range (no difficulty filter)", "runs": {}}
    for run in args.runs:
        model, cfg = EU.load_run(run, dev)
        log.info("== %s", run)
        tf["runs"][run] = train_frames(model, cfg, args.root, args.step, dev)
        gc["runs"][run] = {s: gt_cells(model, cfg, args.root, s, args.step, dev) for s in ("train", "val")}
        del model
        torch.cuda.empty_cache()
    MET.mkdir(parents=True, exist_ok=True)
    (MET / "uncertainty_train_frames.json").write_text(json.dumps(tf, indent=1))
    (MET / "uncertainty_at_gt_cells.json").write_text(json.dumps(gc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
