#!/usr/bin/env python
"""Phase 12: report of the py123d / Argoverse 2 experiments (scripts/run_av2_py123d.sh, stage "report").

Reads only result files that exist - anything missing is reported as "not run":
  results/evaluation/<run>.json                 KITTI val (official devkit)
  results/evaluation/av2_zs_<run>.json          the same KITTI checkpoint, zero-shot on the AV2 val subset
  results/evaluation/av2_<model>_ft.json        fine-tuned on the AV2 train subset, AV2 val
  results/benchmark/av2/results.csv             robustness suite on AV2 val (configs/benchmark/suite_av2.yaml)
  data/av2_native/object/export_meta.json       export statistics
-> results/metrics/phase_12/av2_report.{json,md}, results/visualizations/phase_12/av2_comparison.png

AV2 Easy / Moderate / Hard use KITTI rules on a LiDAR-point-count occlusion proxy (see argus_bev/datasets/py123d_kitti.py):
they are KITTI-style numbers on AV2 data, not official AV2 metrics.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "results" / "evaluation"
OUT_M = REPO / "results" / "metrics" / "phase_12"
OUT_V = REPO / "results" / "visualizations" / "phase_12"
MODELS = [  # (label, KITTI run, fine-tuned AV2 run)
    ("LiDAR-only", "p10_lidar_only", "av2_lidar_only_ft"),
    ("Final fusion (LiDAR+RGB+stereo, NLL)", "p11_rd_nll_nb", "av2_rd_nll_nb_ft"),
    ("Phase 12 start config (32 m region, not comparable; same region: final 75.2)", "p12_start_32m", None),
]
SETTINGS = [("KITTI val", "#257de0"), ("AV2 val, zero-shot", "#f47230"), ("AV2 val, fine-tuned", "#00b894")]
DIFFS = ("easy", "moderate", "hard")


def load(name: str | None) -> dict | None:
    if not name:
        return None
    p = EVAL / f"{name}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def ap(rep: dict | None, metric: str, region: str = "native") -> dict | None:
    if rep is None or region not in rep["regions"]:
        return None
    r = rep["regions"][region]["official"].get("Car", {}).get(metric)
    return {d: r[d]["ap_r40"] for d in DIFFS} if r else None


def fmt(v: dict | None) -> str:
    return " / ".join(f"{v[d]:.2f}" for d in DIFFS) if v else "not run"


def main() -> int:
    OUT_M.mkdir(parents=True, exist_ok=True)
    OUT_V.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, kitti_run, ft_run in MODELS:
        k, zs, ft = load(kitti_run), load(f"av2_zs_{kitti_run}"), load(ft_run)
        row = {"model": label, "kitti_run": kitti_run, "ft_run": ft_run}
        for key, rep in (("kitti", k), ("av2_zs", zs), ("av2_ft", ft)):
            row[key] = {"3d": ap(rep, "3d"), "bev": ap(rep, "bev"),
                        "frames": rep["frames"] if rep else None,
                        "region": rep["regions"]["native"]["region_xy"] if rep else None,
                        "n_gt_car": rep["regions"]["native"]["n_gt_car"] if rep else None,
                        "latency_ms_median": rep["inference_during_eval"]["latency_ms_median"] if rep else None}
        rows.append(row)

    bench = REPO / "results" / "benchmark" / "av2" / "results.csv"
    robust = []
    if bench.is_file():
        with open(bench) as f:
            for r in csv.DictReader(f):
                robust.append({k: r[k] for k in ("model", "label", "condition", "ap_3d_moderate_iou0.7", "ap_bev_moderate_iou0.7",
                                                  "retention_3d", "retention_3d_ci_lo", "retention_3d_ci_hi")})
    meta_p = REPO / "data" / "av2_native" / "object" / "export_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else None

    report = {"note": "AP|R40, Car IoU 0.7, official KITTI devkit, each model in its own BEV region; AV2 levels use a "
                      "LiDAR-point-count occlusion proxy (KITTI-style, not official AV2 metrics)",
              "export": {k: (Path(meta[k]).name if k in ("source", "out", "root") and isinstance(meta[k], str) else meta[k])
                         for k in meta if k != "frames"} if meta else "not run",
              "detection": rows, "robustness_av2": robust or "not run"}
    (OUT_M / "av2_report.json").write_text(json.dumps(report, indent=1, default=float))

    md = ["# Phase 12 - Argoverse 2 (via py123d) vs KITTI", "",
          "Car, IoU 0.7, AP|R40 Easy / Moderate / Hard, official KITTI devkit; each model in its own BEV region.",
          "AV2 difficulty levels use KITTI rules with an occlusion proxy from LiDAR point counts (not official AV2 metrics).", "",
          "| model | metric | KITTI val | AV2 val zero-shot | AV2 val fine-tuned |", "|---|---|---|---|---|"]
    for r in rows:
        for m in ("3d", "bev"):
            ft = fmt(r["av2_ft"][m]) if r["ft_run"] else "not planned"
            md.append(f"| {r['model']} | {m.upper()} | {fmt(r['kitti'][m])} | {fmt(r['av2_zs'][m])} | {ft} |")
    if robust:
        conds = list(dict.fromkeys(x["condition"] for x in robust))
        labels = list(dict.fromkeys(x["label"] for x in robust))
        md += ["", "## Robustness on AV2 val (3D AP moderate, IoU 0.7)", "",
               "| model | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for lb in labels:
            vals = {x["condition"]: float(x["ap_3d_moderate_iou0.7"]) for x in robust if x["label"] == lb}
            md.append(f"| {lb} | " + " | ".join(f"{vals[c]:.2f}" if c in vals else "-" for c in conds) + " |")
    else:
        md += ["", "Robustness suite on AV2: not run."]
    (OUT_M / "av2_report.md").write_text("\n".join(md) + "\n")

    # figure: 3D moderate AP per model and setting (missing = not drawn, labelled "not run")
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=130)
    w = 0.26
    for j, (name, color) in enumerate(SETTINGS):
        key = ("kitti", "av2_zs", "av2_ft")[j]
        for i, r in enumerate(rows):
            v = r[key]["3d"]
            x = i + (j - 1) * w
            if v:
                ax.bar(x, v["moderate"], w * 0.92, color=color, label=name if i == 0 or not ax.containers else None)
                ax.text(x, v["moderate"] + 1, f"{v['moderate']:.1f}", ha="center", va="bottom", fontsize=8, color="#333333")
            else:
                ax.text(x, 1.5, "not run" if (key != "av2_ft" or r["ft_run"]) else "n/a", ha="center", va="bottom",
                        fontsize=7, color="#777777", rotation=90)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in SETTINGS]
    ax.legend(handles, [n for n, _ in SETTINGS], frameon=False, fontsize=8, loc="upper right")
    ax.set_xticks(range(len(rows)), [r["model"].replace(" (", "\n(") for r in rows], fontsize=8)
    ax.set_ylabel("3D AP|R40 moderate (Car, IoU 0.7)")
    ax.set_ylim(0, 100)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("KITTI -> Argoverse 2 (py123d export): domain gap and fine-tuning", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_V / "av2_comparison.png")
    print("\n".join(md))
    print("wrote", OUT_M / "av2_report.md", OUT_V / "av2_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
