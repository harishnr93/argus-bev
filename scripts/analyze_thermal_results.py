"""Phase 8 benchmark: LiDAR-only vs LiDAR+thermal on identical STF frames, with paired bootstrap CIs.

    python scripts/analyze_thermal_results.py
        -> results/metrics/phase_08/benchmark.json, results/visualizations/phase_08/benchmark_weather.png

Reads the predictions saved by scripts/run_thermal_experiments.sh (results/detection/stf_<variant>/
predictions_latest_<tag>.npz), rebuilds per-frame matches with the same evaluation code used during
training (prepare_frame / match_frame; STF image size and focal-length-scaled difficulty heights),
checks that the rebuilt AP equals the reported AP, and computes paired frame-bootstrap 95 % intervals of
AP differences (same resampled frames for both sides):
  * each thermal variant vs LiDAR-only, per split;
  * each thermal variant with vs without thermal (fusion.drop_thermal) on clear test and dense fog.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from argus_bev.calibration.stf import StfCalibration  # noqa: E402
from argus_bev.datasets.stf import StfKittiFrame  # noqa: E402
from argus_bev.evaluation.kitti_eval import average_precision, match_frame, prepare_frame  # noqa: E402

VARIANTS = ["lidar_only", "lidar_thermal_concat", "lidar_thermal_attention", "lidar_thermal_reliability"]
TAGS = ["val_clear", "test_clear", "light_fog", "rain", "snow", "dense_fog"]
NO_THERMAL = {"test_clear": "test_clear_no_thermal", "dense_fog": "dense_fog_no_thermal"}
METRICS = {"3d_moderate_iou0.7": ("3d", 0.7, "moderate"), "bev_moderate_iou0.7": ("bev", 0.7, "moderate"),
           "3d_moderate_iou0.5": ("3d", 0.5, "moderate")}


def load_matches(root: Path, calib: StfCalibration, run_dir: Path, tag: str, cache: dict) -> dict | None:
    p = run_dir / f"predictions_latest_{tag}.npz"
    rep = run_dir / f"eval_latest_{tag}.json"
    if not p.is_file() or not rep.is_file():
        return None
    report = json.loads(rep.read_text())
    cfg = report["config"]
    x0, y0, _, x1, y1, _ = cfg["detection"]["point_range"]
    npz = np.load(p)
    fids = sorted({k.split("/")[0] for k in npz.files})
    out = {m: [] for m in METRICS}
    for fid in fids:
        if fid not in cache:
            cache[fid] = StfKittiFrame(fid, root, calib)
        fr = cache[fid]
        fe = prepare_frame(fr, torch.from_numpy(npz[f"{fid}/boxes"]), torch.from_numpy(npz[f"{fid}/scores"]),
                           cfg["detection"]["classes"][0], (x0, y0, x1, y1), **fr.eval_kwargs)
        for m, spec in METRICS.items():
            out[m].append(match_frame(fe, *spec))
    return {"frames": fids, "matches": out, "reported": report["ap"], "n_frames": report["val_frames"]}


def ap_of(matches: list, idx: np.ndarray) -> float:
    s = np.concatenate([matches[i][0] for i in idx])
    t = np.concatenate([matches[i][1] for i in idx])
    return float(average_precision(s, t, int(sum(matches[i][2] for i in idx)))["ap"])


def bootstrap_ci(matches: list, n: int, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    N = len(matches)
    v = [ap_of(matches, rng.integers(0, N, N)) for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def paired(a: list, b: list, n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    N = len(a)
    d = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        d.append(ap_of(a, idx) - ap_of(b, idx))
    full = ap_of(a, np.arange(N)) - ap_of(b, np.arange(N))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": full, "ci95": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data/seeingthroughfog_native")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/metrics/phase_08/benchmark.json")
    args = ap.parse_args()
    calib = StfCalibration.from_dir(args.root)
    cache: dict = {}
    data: dict = {}
    for v in VARIANTS:
        run_dir = REPO_ROOT / f"results/detection/stf_{v}"
        for tag in TAGS + list(NO_THERMAL.values()):
            r = load_matches(args.root, calib, run_dir, tag, cache)
            if r is not None:
                data.setdefault(v, {})[tag] = r
        print(f"{v}: {sorted(data.get(v, {}))}", flush=True)

    rep: dict = {"metric_specs": {k: list(s) for k, s in METRICS.items()}, "n_bootstrap": args.bootstrap, "ap": {}, "vs_lidar_only": {},
                 "with_vs_without_thermal": {}, "n_frames": {}}
    for v, tags in data.items():
        for tag, r in tags.items():
            ent = {}
            for m in METRICS:
                full = ap_of(r["matches"][m], np.arange(len(r["frames"])))
                dev = abs(full - r["reported"][m])
                rep["max_rebuild_deviation_ap"] = max(rep.get("max_rebuild_deviation_ap", 0.0), dev)
                if dev > 0.01:          # predictions are stored as float32: boxes on an IoU threshold may flip
                    raise RuntimeError(f"{v}/{tag}/{m}: rebuilt AP {full} != reported {r['reported'][m]}")
                ent[m] = {"ap": full}
            ent["3d_moderate_iou0.7"]["ci95"] = bootstrap_ci(r["matches"]["3d_moderate_iou0.7"], args.bootstrap)
            rep["ap"].setdefault(v, {})[tag] = ent
            rep["n_frames"][tag] = len(r["frames"])
    base = data.get("lidar_only", {})
    for v in VARIANTS[1:]:
        for tag in TAGS:
            if tag in data.get(v, {}) and tag in base:
                assert data[v][tag]["frames"] == base[tag]["frames"], f"{v}/{tag}: frame sets differ"
                rep["vs_lidar_only"].setdefault(v, {})[tag] = {
                    m: paired(data[v][tag]["matches"][m], base[tag]["matches"][m], args.bootstrap) for m in METRICS}
        for tag, nt in NO_THERMAL.items():
            if tag in data.get(v, {}) and nt in data[v]:
                rep["with_vs_without_thermal"].setdefault(v, {})[tag] = {
                    m: paired(data[v][tag]["matches"][m], data[v][nt]["matches"][m], args.bootstrap) for m in METRICS}
        print(f"bootstrap done: {v}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1))
    print("wrote", args.out)

    # ---- figure: 3D moderate AP per split with 95 % CI, one bar per variant
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
    tags = [t for t in TAGS if any(t in rep["ap"].get(v, {}) for v in VARIANTS)]
    cols = ["#7f8c8d", "#e67e22", "#c0392b", "#8e44ad"]
    w = 0.8 / len(VARIANTS)
    for k, v in enumerate(VARIANTS):
        for j, m in enumerate(["3d_moderate_iou0.7", "bev_moderate_iou0.7"]):
            ys = [rep["ap"].get(v, {}).get(t, {}).get(m, {}).get("ap", np.nan) for t in tags]
            x = np.arange(len(tags)) + (k - (len(VARIANTS) - 1) / 2) * w
            if m == "3d_moderate_iou0.7":
                ci = [rep["ap"].get(v, {}).get(t, {}).get(m, {}).get("ci95", [np.nan, np.nan]) for t in tags]
                err = np.array([[y - c[0], c[1] - y] for y, c in zip(ys, ci)]).T
                ax[j].bar(x, ys, w, color=cols[k], label=v, yerr=err, capsize=2, error_kw={"lw": 0.8})
            else:
                ax[j].bar(x, ys, w, color=cols[k], label=v)
    for j, m in enumerate(["3D AP, moderate, IoU 0.7 (95 % frame-bootstrap CI)", "BEV AP, moderate, IoU 0.7"]):
        ax[j].set_xticks(range(len(tags)), [f"{t}\n(n={rep['n_frames'].get(t, '?')})" for t in tags], fontsize=8)
        ax[j].set(title=m, ylabel="AP (%)")
        ax[j].grid(axis="y", alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("STF cars, same frames for every model. Not comparable with KITTI AP (different annotation, "
                 "range, split and difficulty definitions)", fontsize=10)
    fig.tight_layout()
    p = REPO_ROOT / "results/visualizations/phase_08/benchmark_weather.png"
    fig.savefig(p, dpi=110, bbox_inches="tight")
    print("wrote", p.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
