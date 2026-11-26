#!/usr/bin/env python
"""Phase 0: render the coordinate conventions *using the library code* as a visual check.

Every element (grid extent, cell indexing, box corners, heading) is computed by
``argus_bev.geometry``; if a convention is wrong in code, it is wrong in this figure.
The box and points are synthetic and labelled as such; no sensor data is involved.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from argus_bev.geometry.bev_grid import BEVGrid  # noqa: E402
from argus_bev.geometry.frames import box_corners_lidar  # noqa: E402
from argus_bev.utils.config import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/base.yaml"))
    ap.add_argument("--output", default=str(REPO_ROOT / "results/visualizations/phase_00/coordinate_conventions.png"))
    args = ap.parse_args()

    grid = BEVGrid.from_config(load_config(args.config)["bev"])
    box = torch.tensor([[22.0, 8.0, -0.9, 4.2, 1.8, 1.6, math.radians(30)]])
    corners = box_corners_lidar(box)[0]
    pts = torch.tensor([[22.1, 8.05, -1.0], [22.5, 8.4, -0.5], [21.8, 7.6, -1.2]])
    ix, iy, valid = grid.points_to_indices(pts)

    fig, (ax, az) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.5, 1]})
    # --- top view (BEV) ---
    x0, x1, y0, y1 = grid.extent()
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="0.4", ls="--", label="BEV extent"))
    ax.annotate("", xy=(8, 0), xytext=(0, 0), arrowprops=dict(color="#c0392b", width=2))
    ax.annotate("", xy=(0, 8), xytext=(0, 0), arrowprops=dict(color="#27ae60", width=2))
    ax.text(8.5, -1.5, "+x forward", color="#c0392b"); ax.text(0.5, 8.5, "+y left", color="#27ae60")
    ax.add_patch(Polygon(corners[:4, :2].numpy(), closed=True, fill=False, ec="#2c3e50", lw=2, label="box (bottom face)"))
    front = (corners[0, :2] + corners[1, :2]) / 2
    ax.annotate("", xy=front.tolist(), xytext=box[0, :2].tolist(), arrowprops=dict(color="#8e44ad", width=1.2))
    for k in range(4):
        ax.text(*corners[k, :2].tolist(), f" {k}", fontsize=8)
    for p, i, j, v in zip(pts, ix, iy, valid):
        if v:
            cx, cy = x0 + i.item() * grid.resolution, y0 + j.item() * grid.resolution
            ax.add_patch(Rectangle((cx, cy), grid.resolution, grid.resolution, color="#f39c12", alpha=0.6))
        ax.plot(p[0], p[1], "k.", ms=3)
    ax.set(xlim=(-5, x1 + 2), ylim=(y0 - 2, y1 + 2), aspect="equal", xlabel="x [m]", ylabel="y [m]",
           title=f"Top view: grid {grid.nx} (x) x {grid.ny} (y) @ {grid.resolution} m; tensor [C, iy, ix]")
    ax.text(x0 + 1, y0 + 3, "box yaw = 30 deg (CCW from +x)\ncells (orange) from points_to_indices", fontsize=8)
    ax.legend(loc="lower right", fontsize=8)
    # zoomed inset around the box so heading, corner order and cells are legible
    ins = ax.inset_axes([0.47, 0.52, 0.5, 0.42])
    ins.add_patch(Polygon(corners[:4, :2].numpy(), closed=True, fill=False, ec="#2c3e50", lw=2))
    ins.annotate("", xy=front.tolist(), xytext=box[0, :2].tolist(), arrowprops=dict(color="#8e44ad", width=1.2))
    for k in range(4):
        ins.text(*corners[k, :2].tolist(), f" {k}", fontsize=8)
    for p, i, j, v in zip(pts, ix, iy, valid):
        if v:
            cx, cy = x0 + i.item() * grid.resolution, y0 + j.item() * grid.resolution
            ins.add_patch(Rectangle((cx, cy), grid.resolution, grid.resolution, color="#f39c12", alpha=0.6))
        ins.plot(p[0], p[1], "k.", ms=5)
    ins.set(xlim=(19.5, 24.5), ylim=(5.8, 10.2), aspect="equal")
    ins.tick_params(labelsize=7)
    ins.set_title("zoom: heading (purple), corners 0-3, cells", fontsize=8)
    ax.indicate_inset_zoom(ins, edgecolor="0.5")
    # --- side view ---
    az.axhspan(*grid.z_range, color="#3b6ea8", alpha=0.12, label=f"z_range {list(grid.z_range)}")
    az.plot(corners[[0, 1, 5, 4, 0], 0], corners[[0, 1, 5, 4, 0], 2], color="#2c3e50", lw=2, label="box front face")
    az.plot(corners[[3, 2, 6, 7, 3], 0], corners[[3, 2, 6, 7, 3], 2], color="#2c3e50", lw=1, ls=":")
    az.annotate("", xy=(3, 0), xytext=(0, 0), arrowprops=dict(color="#c0392b", width=2))
    az.annotate("", xy=(0, 1.5), xytext=(0, 0), arrowprops=dict(color="#2980b9", width=2))
    az.text(3.2, -0.2, "+x", color="#c0392b"); az.text(0.2, 1.6, "+z up", color="#2980b9")
    az.set(xlim=(-1, 28), ylim=(-3.5, 2.0), xlabel="x [m]", ylabel="z [m]", title="Side view (LiDAR origin at 0)")
    az.legend(loc="lower left", fontsize=8)
    fig.suptitle("ARGUS-BEV coordinate conventions, computed by argus_bev.geometry "
                 "(synthetic box/points, not sensor data)", fontsize=10)
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
