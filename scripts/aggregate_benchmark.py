#!/usr/bin/env python
"""Phase 10: aggregate the raw benchmark results of a suite into CSV / JSON reports and failure-case lists.

    python scripts/aggregate_benchmark.py --suite configs/benchmark/suite_kitti.yaml

Reads results/benchmark/<suite>/manifest.json and checkpoints/p10_bench/<suite>/<model>/<condition>.pt.
Writes results/benchmark/<suite>/:
    results.csv / results.json   one row per (model, condition): AP (3D / BEV, mod / easy / hard, IoU 0.7 / 0.5),
                                 relative AP retention (AP_c / AP_clean, paired frame-bootstrap 95 % CI),
                                 Delta 3D AP vs the reference model (paired CI), localisation error of matched cars,
                                 recall at 2 m, in-run latency / peak VRAM, LiDAR points, reliability weights,
                                 uncertainty calibration (models with an uncertainty head), seen-in-training flag
    retention_3d.csv             model x condition matrix of 3D AP retention
    ablation.csv                 modality ablation (complete sensor failures)
    summary.json                 per model: clean AP, mean retention over groups of conditions (with CI)
    failure_cases.json / .csv    automatically selected failure frames (largest loss of true positives vs the
                                 same model on clean input; frames where a fusion model misses cars that
                                 LiDAR-only finds), never hand-picked
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from argus_bev.evaluation.kitti_eval import average_precision  # noqa: E402
from argus_bev.robustness import benchmark as B  # noqa: E402
from argus_bev.uncertainty import evaluation as ue  # noqa: E402
from run_benchmark import OUT, RAW, load_suite  # noqa: E402

MAX_DIST, MIN_SCORE = 2.0, 0.3
GROUPS = {"rgb": ("rgb",), "depth": ("depth", "camera"), "lidar": ("lidar",), "thermal": ("thermal",),
          "assumed_calibration": ("calibration",), "physical_motion": ("motion",)}


# ------------------------------------------------------------------------------------------ loading
def load_raw(suite: str, model: str, cond: str) -> dict | None:
    p = RAW / suite / model / f"{cond.replace(':', '_')}.pt"
    return torch.load(p, map_location="cpu", weights_only=False) if p.is_file() else None


class MatchCache:
    """Per-frame (scores, tp, n_gt) for fast bootstrap AP."""

    def __init__(self, matches: list) -> None:
        self.s = [m[0] for m in matches]
        self.t = [m[1] for m in matches]
        self.n = np.array([m[2] for m in matches])

    def ap(self, idx: np.ndarray) -> float:
        s = np.concatenate([self.s[i] for i in idx])
        t = np.concatenate([self.t[i] for i in idx])
        return float(average_precision(s, t, int(self.n[idx].sum()))["ap"])


def boot_indices(n_frames: int, n_boot: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n_frames, n_frames) for _ in range(n_boot)]


def ci(v: list[float] | np.ndarray) -> list[float]:
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]


# ------------------------------------------------------------------------------------------ per-condition metrics
def localisation(frames: list) -> dict[str, Any]:
    """Matched cars (greedy, BEV centre distance <= 2 m, score >= 0.3): RMSE / median of x, y, z, yaw errors and
    recall at 2 m (matched / in-range GT cars of the evaluated class)."""
    E: dict[str, list] = {"x": [], "y": [], "z": [], "yaw": [], "bev": []}
    n_gt = n_m = 0
    for f in frames:
        g = f.gt_boxes.numpy()[f.gt_is_class]
        n_gt += len(g)
        keep = f.det_scores >= MIN_SCORE
        db = f.det_boxes.numpy()[keep]
        for i, j in ue.match_by_center(db, f.det_scores[keep], g, MAX_DIST):
            r = ue.box_residuals(db[i:i + 1], g[j:j + 1])
            for c in ("x", "y", "z", "yaw"):
                E[c].append(float(r[c][0]))
            E["bev"].append(float(np.hypot(r["x"][0], r["y"][0])))
            n_m += 1
    out = {"n_matched": n_m, "n_gt": n_gt, "recall_2m": n_m / n_gt if n_gt else None}
    for c, v in E.items():
        a = np.asarray(v)
        out[f"rmse_{c}" if c != "bev" else "mean_bev_centre_error"] = (float(np.sqrt(np.mean(a ** 2))) if c != "bev" else float(a.mean())) if len(a) else None
        out[f"median_abs_{c}"] = float(np.median(np.abs(a))) if len(a) else None
    return out


def uncertainty_metrics(r: dict, scale: dict[str, float] | None) -> dict[str, Any] | None:
    if not r.get("sigma"):
        return None
    E: dict[str, list] = {c: [] for c in ("x", "y", "z")}
    S: dict[str, list] = {c: [] for c in ("x", "y", "z")}
    comps = r["components"]
    for f, sg in zip(r["frames"], r["sigma"]):
        g = f.gt_boxes.numpy()[f.gt_is_class]
        db = f.det_boxes.numpy()
        for i, j in ue.match_by_center(db, f.det_scores, g, MAX_DIST):
            if f.det_scores[i] < MIN_SCORE:
                continue
            res = ue.box_residuals(db[i:i + 1], g[j:j + 1])
            for c in E:
                E[c].append(float(res[c][0])); S[c].append(float(sg[i, comps.index(c)]))
    out = {}
    for c in E:
        e, s = np.asarray(E[c]), np.asarray(S[c])
        rep = ue.component_report(c, e, s).as_dict()
        d = {k: rep[k] for k in ("n", "rmse", "mean_sigma", "nll", "coverage_68", "coverage_95", "calibration_error", "spearman")}
        d["variance_scale"] = ue.variance_scale(e, s)
        if scale:
            d["coverage_68_clean_scale"] = ue.central_coverage(c, e, s * scale[c], 0.6827)
            d["coverage_95_clean_scale"] = ue.central_coverage(c, e, s * scale[c], 0.9545)
        out[c] = d
    return out


def frame_tp(matches: list) -> np.ndarray:
    """True positives with score >= 0.3 per frame (3D moderate IoU 0.7)."""
    return np.array([int(((m[0] >= MIN_SCORE) & m[1]).sum()) for m in matches])


def frame_fp(matches: list) -> np.ndarray:
    return np.array([int(((m[0] >= MIN_SCORE) & ~m[1]).sum()) for m in matches])


# ------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=None)
    ap.add_argument("--failures", type=int, default=12, help="failure frames exported per category")
    ap.add_argument("--name", default=None, help="override the suite name (smoke tests)")
    args = ap.parse_args()
    suite = load_suite(args.suite if args.suite.is_absolute() else REPO_ROOT / args.suite)
    if args.name:
        suite["name"] = args.name
    name, ref = suite["name"], suite.get("reference")
    out_dir = OUT / name
    manifest = json.loads((out_dir / "manifest.json").read_text())
    conds = suite["condition_list"]
    n_boot = args.bootstrap or int(suite.get("bootstrap", 1000))
    models = [m["name"] for m in suite["models"] if m["name"] in manifest["models"]]

    raw: dict[str, dict[str, dict]] = {}
    for m in models:
        clean = load_raw(name, m, "clean")
        if clean is None:
            continue
        raw[m] = {}
        for c in conds:
            na = c in manifest["models"][m]["not_applicable"]
            r = clean if na else load_raw(name, m, c)
            if r is not None:
                raw[m][c] = {**r, "not_applicable": na}
    models = [m for m in models if m in raw]
    n_frames = len(raw[models[0]]["clean"]["frames"])
    idxs = boot_indices(n_frames, n_boot)
    full = np.arange(n_frames)
    mc = {m: {c: MatchCache(r["matches"]["3d_moderate_iou0.7"]) for c, r in raw[m].items()} for m in models}
    # bootstrap AP table: boot[m][c] = array (n_boot,)
    boot = {m: {c: np.array([mc[m][c].ap(ix) for ix in idxs]) for c in raw[m]} for m in models}
    print(f"bootstrap done ({n_boot} x {sum(len(v) for v in boot.values())})", flush=True)

    # uncertainty: one variance scale per component fitted on the clean condition (all frames)
    unc_scale = {}
    for m in models:
        u = uncertainty_metrics(raw[m]["clean"], None)
        if u:
            unc_scale[m] = {c: v["variance_scale"] for c, v in u.items()}

    rows, js = [], {"suite": name, "n_frames": n_frames, "bootstrap": n_boot, "reference": ref, "models": {}}
    for m in models:
        mm = manifest["models"][m]
        ap_clean = raw[m]["clean"]["ap"]["3d_moderate_iou0.7"]
        js["models"][m] = {"label": mm["label"], "run": mm["run"], "conditions": {}}
        for c in conds:
            if c not in raw[m]:
                continue
            r = raw[m][c]
            cor, sev = B.parse_condition(c)
            ret = r["ap"]["3d_moderate_iou0.7"] / ap_clean if ap_clean else None
            ret_b = boot[m][c] / np.maximum(boot[m]["clean"], 1e-9)
            row: dict[str, Any] = {
                "suite": name, "model": m, "label": mm["label"], "condition": c,
                "corruption": cor.name if cor else "clean", "severity": sev, "modality": cor.modality if cor else "-",
                "group": cor.group if cor else "clean", "parameter": cor.parameter if cor else "",
                "value": (str(cor.levels[sev]) if cor else ""), "unit": cor.unit if cor else "",
                "not_applicable": r["not_applicable"], "seen_in_training": bool(mm["seen_in_training"].get(c, False)),
                **{f"ap_{k}": v for k, v in r["ap"].items()},
                "retention_3d": ret, "retention_3d_ci_lo": ci(ret_b)[0], "retention_3d_ci_hi": ci(ret_b)[1],
                "retention_bev": r["ap"]["bev_moderate_iou0.7"] / raw[m]["clean"]["ap"]["bev_moderate_iou0.7"]
                if raw[m]["clean"]["ap"]["bev_moderate_iou0.7"] else None,
            }
            if ref in raw and m != ref and c in raw[ref]:
                d = boot[m][c] - boot[ref][c]
                row["delta_3d_vs_ref"] = r["ap"]["3d_moderate_iou0.7"] - raw[ref][c]["ap"]["3d_moderate_iou0.7"]
                row["delta_3d_vs_ref_ci_lo"], row["delta_3d_vs_ref_ci_hi"] = ci(d)
            loc = localisation(r["frames"])
            row.update({k: loc[k] for k in ("n_matched", "recall_2m", "rmse_x", "rmse_y", "rmse_z", "rmse_yaw", "mean_bev_centre_error")})
            row["latency_ms_median"] = float(np.median(r["latency_ms"]))
            row["peak_vram_mb"] = r["peak_vram_mb"]
            row["lidar_points_mean"] = float(np.mean(r["points"]))
            for mod, w in (r.get("reliability_weight") or {}).items():
                row[f"w_{mod}"] = w
            u = uncertainty_metrics(r, unc_scale.get(m))
            if u:
                for comp, d in u.items():
                    for k, v in d.items():
                        row[f"unc_{comp}_{k}"] = v
            rows.append(row)
            js["models"][m]["conditions"][c] = {**row, "localisation": loc, "uncertainty": u}
    print("rows", len(rows), flush=True)

    # ---- summary: mean retention per group of conditions (paired bootstrap over frames)
    summary = {"definition": "mean over the listed conditions of AP_c / AP_clean (3D moderate IoU 0.7); conditions that "
                             "cannot reach a model's inputs count as retention 1 (the model is unaffected)", "models": {}}
    for m in models:
        ent = {"label": manifest["models"][m]["label"], "clean_3d": raw[m]["clean"]["ap"]["3d_moderate_iou0.7"],
               "clean_bev": raw[m]["clean"]["ap"]["bev_moderate_iou0.7"]}
        groups = {g: [c for c in conds if c != "clean" and B.parse_condition(c)[0].modality in mods and B.parse_condition(c)[0].group != "failure"]
                  for g, mods in GROUPS.items()}
        groups["all_graded"] = [c for c in conds if c != "clean" and B.parse_condition(c)[0].group != "failure"]
        groups["unseen_in_training"] = [c for c in groups["all_graded"] if not manifest["models"][m]["seen_in_training"].get(c, False)]
        for g, cs in groups.items():
            cs = [c for c in cs if c in raw[m]]
            if not cs:
                continue
            pt = float(np.mean([raw[m][c]["ap"]["3d_moderate_iou0.7"] / ent["clean_3d"] for c in cs]))
            bt = np.mean([boot[m][c] / np.maximum(boot[m]["clean"], 1e-9) for c in cs], axis=0)
            ent[f"mean_retention_{g}"] = {"value": pt, "ci95": ci(bt), "n_conditions": len(cs)}
        summary["models"][m] = ent
    # differences of mean retention vs the reference model
    if ref in raw:
        for m in models:
            if m == ref:
                continue
            for g in ("all_graded", "unseen_in_training", "rgb", "depth", "lidar", "thermal", "assumed_calibration", "physical_motion"):
                key = f"mean_retention_{g}"
                cs = [c for c in conds if c != "clean" and c in raw[m] and c in raw[ref] and B.parse_condition(c)[0].group != "failure"
                      and (g in ("all_graded", "unseen_in_training") or B.parse_condition(c)[0].modality in GROUPS[g])]
                if g == "unseen_in_training":
                    cs = [c for c in cs if not manifest["models"][m]["seen_in_training"].get(c, False)]
                if not cs or key not in summary["models"][m]:
                    continue
                d = np.mean([boot[m][c] / np.maximum(boot[m]["clean"], 1e-9) - boot[ref][c] / np.maximum(boot[ref]["clean"], 1e-9)
                             for c in cs], axis=0)
                summary["models"][m][f"{key}_minus_ref"] = {"value": float(np.mean(
                    [raw[m][c]["ap"]["3d_moderate_iou0.7"] / summary["models"][m]["clean_3d"] - raw[ref][c]["ap"]["3d_moderate_iou0.7"] /
                     summary["models"][ref]["clean_3d"] for c in cs])), "ci95": ci(d)}

    # ---- failure cases (automatic)
    fails: dict[str, list] = {"largest_tp_loss": [], "fusion_misses_lidar_only_finds": [], "largest_fp_gain": []}
    for m in models:
        tp0 = frame_tp(raw[m]["clean"]["matches"]["3d_moderate_iou0.7"])
        fp0 = frame_fp(raw[m]["clean"]["matches"]["3d_moderate_iou0.7"])
        for c, r in raw[m].items():
            if c == "clean" or r["not_applicable"]:
                continue
            tp = frame_tp(r["matches"]["3d_moderate_iou0.7"])
            fp = frame_fp(r["matches"]["3d_moderate_iou0.7"])
            for k in np.argsort(-(tp0 - tp))[:3]:
                if tp0[k] - tp[k] > 0:
                    fails["largest_tp_loss"].append({"model": m, "condition": c, "frame": r["frames"][k].frame_id, "tp_clean": int(tp0[k]),
                                                     "tp": int(tp[k]), "lost": int(tp0[k] - tp[k]), "info": r["corruption_info"][k]})
            for k in np.argsort(-(fp - fp0))[:2]:
                if fp[k] - fp0[k] > 0:
                    fails["largest_fp_gain"].append({"model": m, "condition": c, "frame": r["frames"][k].frame_id, "fp_clean": int(fp0[k]),
                                                     "fp": int(fp[k]), "gained": int(fp[k] - fp0[k]), "info": r["corruption_info"][k]})
        if ref in raw and m != ref:
            for c, r in raw[m].items():
                if c not in raw[ref]:
                    continue
                a, b = frame_tp(r["matches"]["3d_moderate_iou0.7"]), frame_tp(raw[ref][c]["matches"]["3d_moderate_iou0.7"])
                for k in np.argsort(-(b - a))[:2]:
                    if b[k] - a[k] > 0:
                        fails["fusion_misses_lidar_only_finds"].append({"model": m, "condition": c, "frame": r["frames"][k].frame_id,
                                                                        "tp_model": int(a[k]), "tp_reference": int(b[k]), "lost": int(b[k] - a[k])})
    for k in fails:
        key = "lost" if k != "largest_fp_gain" else "gained"
        fails[k] = sorted(fails[k], key=lambda d: -d[key])[: args.failures * 4]
    # ---- write
    cols = sorted({k for r in rows for k in r}, key=lambda k: (list(rows[0]).index(k) if k in rows[0] else 10 ** 6, k))
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "results.json").write_text(json.dumps(js, indent=1, default=float))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(out_dir / "retention_3d.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + conds)
        for m in models:
            w.writerow([m] + [f"{raw[m][c]['ap']['3d_moderate_iou0.7'] / summary['models'][m]['clean_3d']:.4f}" if c in raw[m] else "" for c in conds])
    abl = ["clean"] + [c for c in conds if c != "clean" and B.parse_condition(c)[0].group == "failure"]
    with open(out_dir / "ablation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "ap_3d_mod", "ap_bev_mod", "retention_3d", "delta_3d_vs_ref"])
        for r in rows:
            if r["condition"] in abl:
                w.writerow([r["model"], r["condition"], f"{r['ap_3d_moderate_iou0.7']:.2f}", f"{r['ap_bev_moderate_iou0.7']:.2f}",
                            f"{r['retention_3d']:.3f}", f"{r.get('delta_3d_vs_ref', 0):.2f}" if "delta_3d_vs_ref" in r else ""])
    (out_dir / "failure_cases.json").write_text(json.dumps(fails, indent=1, default=float))
    with open(out_dir / "failure_cases.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "model", "condition", "frame", "count"])
        for k, v in fails.items():
            for d in v:
                w.writerow([k, d["model"], d["condition"], d["frame"], d.get("lost", d.get("gained"))])
    print("wrote", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
