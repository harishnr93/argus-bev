#!/usr/bin/env python
"""Phase 9 analysis of the stored evaluation outputs (scripts/evaluate_uncertainty.py).

    python scripts/analyze_uncertainty.py         -> results/metrics/phase_09/*.json, results/visualizations/phase_09/*.png

Protocol
  * Detection AP: full val split (3,814 frames), paired frame-bootstrap CIs of the AP difference to the
    L1 baseline on identical frames.
  * Uncertainty metrics: matched detections (greedy one-to-one, BEV centre distance <= 2 m, score >= 0.3,
    Car GT in range). The val drives are split in two drive-disjoint halves (seeded): the CAL half is used
    only to fit the comparison baselines (constant sigma, i.e. homoscedastic; and a single post-hoc
    variance scale per component), every reported uncertainty number is on the EVAL half. CIs: frame
    bootstrap on the eval half.
  * Ranking experiment (separate): score' = score * exp(-alpha * sigma_u) with sigma_u = |(sigma_x, sigma_y,
    sigma_z)| or sigma_z; (alpha, sigma_u) chosen on the CAL half, AP reported on the EVAL half vs alpha = 0.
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

from argus_bev.datasets.kitti import make_split, read_drive_mapping  # noqa: E402
from argus_bev.evaluation.kitti_eval import average_precision, match_frame  # noqa: E402
from argus_bev.uncertainty import evaluation as ue  # noqa: E402

RAW = REPO_ROOT / "checkpoints/p9_eval"
MET = REPO_ROOT / "results/metrics/phase_09"
VIS = REPO_ROOT / "results/visualizations/phase_09"
RUNS = ["p9_l1_baseline", "p9_nll_xyz", "p9_nll_xyz_beta", "p9_nll_full", "p9_l1_nb", "p9_nll_xyz_nb", "p9_nll_full_nb"]
LABEL = {"p9_l1_baseline": "L1 baseline", "p9_nll_xyz": "NLL xyz", "p9_nll_xyz_beta": "beta-NLL xyz (0.5)",
         "p9_nll_full": "NLL full (+lwh, vM yaw)", "p9_l1_nb": "L1, 3x3 supervision", "p9_nll_xyz_nb": "NLL xyz, 3x3",
         "p9_nll_full_nb": "NLL full, 3x3"}
COLORS = {"p9_l1_baseline": "#7f8c8d", "p9_nll_xyz": "#2c7fb8", "p9_nll_xyz_beta": "#e67e22", "p9_nll_full": "#8e44ad",
          "p9_l1_nb": "#34495e", "p9_nll_xyz_nb": "#16a085", "p9_nll_full_nb": "#c0392b"}
# runs drawn in the figures (all runs are in the metric JSONs); the rest only clutter the plots
FIG_RUNS = ["p9_l1_nb", "p9_nll_xyz", "p9_nll_xyz_nb", "p9_nll_full_nb"]
# AP of every NLL model is compared with the L1 model trained with the same regression supervision
L1_OF = {"p9_nll_xyz": "p9_l1_baseline", "p9_nll_xyz_beta": "p9_l1_baseline", "p9_nll_full": "p9_l1_baseline",
         "p9_l1_nb": "p9_l1_baseline", "p9_nll_xyz_nb": "p9_l1_nb", "p9_nll_full_nb": "p9_l1_nb"}
CONDITIONS = ["clean", "lidar_dropout:1", "lidar_dropout:2", "lidar_dropout:3", "lidar_jitter:1", "lidar_jitter:2", "lidar_jitter:3"]
AP_METRICS = {"3d_moderate_iou0.7": ("3d", 0.7, "moderate"), "bev_moderate_iou0.7": ("bev", 0.7, "moderate"),
              "3d_moderate_iou0.5": ("3d", 0.5, "moderate"), "3d_easy_iou0.7": ("3d", 0.7, "easy"),
              "3d_hard_iou0.7": ("3d", 0.7, "hard")}
UNIT = {"x": "m", "y": "m", "z": "m", "l": "log", "w": "log", "h": "log", "yaw": "rad"}
MIN_SCORE, MAX_DIST = 0.3, 2.0


def load(run: str, cond: str) -> dict | None:
    p = RAW / run / f"{cond.replace(':', '_')}.pt"
    return torch.load(p, map_location="cpu", weights_only=False) if p.is_file() else None


def matched(r: dict) -> dict[str, np.ndarray]:
    """Matched-detection table: residuals, sigma per component, frame index, distance, score."""
    comps = r["components"]
    rows: dict[str, list] = {k: [] for k in ("frame", "score", "dist")}
    res: dict[str, list] = {c: [] for c in ue.box_residuals(np.zeros((0, 7)), np.zeros((0, 7)))}
    sig: dict[str, list] = {c: [] for c in comps}
    for fi, (f, s) in enumerate(zip(r["frames"], r["sigma"])):
        g = f.gt_boxes.numpy()[f.gt_is_class]
        db = f.det_boxes.numpy()
        for i, j in ue.match_by_center(db, f.det_scores, g, MAX_DIST):
            if f.det_scores[i] < MIN_SCORE:
                continue
            for c, v in ue.box_residuals(db[i:i + 1], g[j:j + 1]).items():
                res[c].append(v[0])
            for k, c in enumerate(comps):
                sig[c].append(s[i, k])
            rows["frame"].append(fi); rows["score"].append(f.det_scores[i]); rows["dist"].append(float(np.hypot(*g[j, :2])))
    out = {k: np.asarray(v) for k, v in rows.items()}
    out |= {f"e_{c}": np.asarray(v) for c, v in res.items()}
    out |= {f"s_{c}": np.asarray(v, dtype=np.float64) for c, v in sig.items()}
    out["components"] = comps
    return out


def subset(t: dict, mask: np.ndarray) -> dict:
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in t.items()}


def frame_matches(frames: list, spec: tuple) -> list:
    return [match_frame(f, *spec) for f in frames]


def ap_of(m: list, idx: np.ndarray) -> float:
    s = np.concatenate([m[i][0] for i in idx]) if len(idx) else np.zeros(0)
    t = np.concatenate([m[i][1] for i in idx]) if len(idx) else np.zeros(0, dtype=bool)
    return float(average_precision(s, t, int(sum(m[i][2] for i in idx)))["ap"])


def paired_ap(a: list, b: list, n: int, idx: np.ndarray | None = None, seed: int = 0) -> dict:
    idx = np.arange(len(a)) if idx is None else idx
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        k = idx[rng.integers(0, len(idx), len(idx))]
        d.append(ap_of(a, k) - ap_of(b, k))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": ap_of(a, idx) - ap_of(b, idx), "ci95": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}


def frame_bootstrap(t: dict, fn, n: int, seed: int = 0) -> list[float]:
    """CI of fn(table) under resampling of frames (keeps all detections of a frame together)."""
    rng = np.random.default_rng(seed)
    fr = np.unique(t["frame"])
    pos = {f: np.where(t["frame"] == f)[0] for f in fr}
    vals = []
    for _ in range(n):
        pick = np.concatenate([pos[f] for f in fr[rng.integers(0, len(fr), len(fr))]])
        vals.append(fn({k: (v[pick] if isinstance(v, np.ndarray) else v) for k, v in t.items()}))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def uncertainty_block(cal: dict, ev: dict, comps: list[str], n_boot: int) -> dict:
    out = {}
    for c in ue.box_residuals(np.zeros((0, 7)), np.zeros((0, 7))):
        e_cal, e_ev = cal[f"e_{c}"], ev[f"e_{c}"]
        const = ue.constant_sigma(c, e_cal)
        ent = {"constant_sigma_fit_on_cal": const,
               "constant": ue.component_report(c, e_ev, np.full_like(e_ev, const)).as_dict()}
        if c in comps:
            s_cal, s_ev = cal[f"s_{c}"], ev[f"s_{c}"]
            ent["predicted"] = ue.component_report(c, e_ev, s_ev).as_dict()
            if c != "yaw":
                k = ue.variance_scale(e_cal, s_cal)
                ent["scale_fit_on_cal"] = k
                ent["recalibrated"] = ue.component_report(c, e_ev, s_ev * k).as_dict()
            nll_diff = lambda t, c=c, const=const: float(np.mean(ue.nll(c, t[f"e_{c}"], t[f"s_{c}"]) -  # noqa: E731
                                                                 ue.nll(c, t[f"e_{c}"], np.full_like(t[f"e_{c}"], const))))
            ent["nll_predicted_minus_constant"] = {"value": nll_diff(ev), "ci95": frame_bootstrap(ev, nll_diff, n_boot)}
            sp = lambda t, c=c: ue.component_report(c, t[f"e_{c}"], t[f"s_{c}"]).spearman  # noqa: E731
            ent["predicted"]["spearman_ci95"] = frame_bootstrap(ev, sp, n_boot, seed=1)
        out[c] = ent
    return out


def rescore(frames: list, sig: list, comps: list[str], alpha: float, kind: str) -> list:
    ix = [comps.index(c) for c in (("x", "y", "z") if kind == "xyz" else ("z",))]
    new = []
    for f, s in zip(frames, sig):
        g = f.__class__(**{k: v for k, v in f.__dict__.items() if not k.startswith("_")})
        g.__dict__["_iou_cache"] = f.__dict__.setdefault("_iou_cache", {})            # IoU does not depend on scores
        su = np.sqrt((s[:, ix] ** 2).sum(1)) if len(s) else np.zeros(0)
        g.det_scores = f.det_scores * np.exp(-alpha * su)
        new.append(g)
    return new


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--unc-bootstrap", type=int, default=200)
    ap.add_argument("--runs", nargs="*", default=RUNS)
    ap.add_argument("--fig-runs", nargs="*", default=FIG_RUNS)
    args = ap.parse_args()
    MET.mkdir(parents=True, exist_ok=True)
    VIS.mkdir(parents=True, exist_ok=True)

    clean = {run: load(run, "clean") for run in args.runs}
    clean = {k: v for k, v in clean.items() if v is not None}
    base = clean["p9_l1_baseline"]
    fids = [f.frame_id for f in base["frames"]]
    drives = read_drive_mapping(REPO_ROOT / "data/kitti/object/devkit")
    cal_ids, ev_ids = make_split(fids, 0.5, seed=9, groups=drives)
    is_ev = np.array([f in set(ev_ids) for f in fids])
    ev_idx, cal_idx = np.where(is_ev)[0], np.where(~is_ev)[0]
    split_info = {"n_frames": len(fids), "n_cal_frames": len(cal_idx), "n_eval_frames": len(ev_idx),
                  "n_cal_drives": len({drives[f] for f in cal_ids}), "n_eval_drives": len({drives[f] for f in ev_ids}),
                  "match": f"greedy one-to-one, BEV centre distance <= {MAX_DIST} m, score >= {MIN_SCORE}"}

    # ---------------------------------------------------------------- detection AP (full val)
    det = {"split": split_info, "ap": {}, "vs_l1": {}, "pairing": L1_OF}
    fm = {run: {m: frame_matches(r["frames"], s) for m, s in AP_METRICS.items()} for run, r in clean.items()}
    for run, r in clean.items():
        assert [f.frame_id for f in r["frames"]] == fids, f"{run}: frame lists differ"
        det["ap"][run] = {m: ap_of(fm[run][m], np.arange(len(fids))) for m in AP_METRICS}
        ref = L1_OF.get(run)
        if ref in clean:
            det["vs_l1"][run] = {"reference": ref, **{m: paired_ap(fm[run][m], fm[ref][m], args.bootstrap) for m in AP_METRICS}}
        print("AP", run, {k: round(v, 2) for k, v in det["ap"][run].items()}, flush=True)
    (MET / "detection_ap.json").write_text(json.dumps(det, indent=1))

    # ---------------------------------------------------------------- uncertainty (eval half; baselines fitted on cal half)
    tables = {run: matched(r) for run, r in clean.items()}
    unc = {"split": split_info, "runs": {}}
    for run, t in tables.items():
        ev, cal = subset(t, is_ev[t["frame"]]), subset(t, ~is_ev[t["frame"]])
        unc["runs"][run] = {"components": t["components"], "n_matched_eval": int(len(ev["frame"])),
                            "n_matched_cal": int(len(cal["frame"])),
                            "per_component": uncertainty_block(cal, ev, t["components"], args.unc_bootstrap)}
        # by distance (eval half)
        bins = [0, 10, 20, 30, 47]
        unc["runs"][run]["by_distance"] = {
            f"{a}-{b} m": {"n": int(m.sum()), **{f"rmse_{c}": float(np.sqrt(np.mean(ev[f"e_{c}"][m] ** 2))) for c in ("x", "y", "z")},
                           **{f"mean_sigma_{c}": float(np.mean(ev[f"s_{c}"][m])) for c in ("x", "y", "z") if c in t["components"]}}
            for a, b in zip(bins[:-1], bins[1:]) for m in [(ev["dist"] >= a) & (ev["dist"] < b)]}
        print("unc", run, len(ev["frame"]), flush=True)
    (MET / "uncertainty_clean.json").write_text(json.dumps(unc, indent=1))

    # ---------------------------------------------------------------- ranking experiment (select on cal, report on eval)
    rank = {"protocol": "score' = score * exp(-alpha * sigma_u); (alpha, sigma_u) chosen on the CAL half by 3D AP mod 0.7; reported on the EVAL half", "runs": {}}
    alphas = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    for run, r in clean.items():
        if not {"x", "y", "z"} <= set(r["components"]):
            continue
        spec = AP_METRICS["3d_moderate_iou0.7"]
        grid = {}
        for kind in ("xyz", "z"):
            for a in alphas[1:]:
                m = frame_matches(rescore(r["frames"], r["sigma"], r["components"], a, kind), spec)
                grid[f"{kind}:{a}"] = {"cal": ap_of(m, cal_idx), "matches": m}
        base_m = fm[run]["3d_moderate_iou0.7"]
        best = max(grid, key=lambda k: grid[k]["cal"])
        ent = {"cal_ap_alpha0": ap_of(base_m, cal_idx), "cal_grid": {k: v["cal"] for k, v in grid.items()}, "selected": best}
        ent["eval_ap_alpha0"] = ap_of(base_m, ev_idx)
        ent["eval_ap_selected"] = ap_of(grid[best]["matches"], ev_idx)
        ent["eval_diff"] = paired_ap(grid[best]["matches"], base_m, args.bootstrap, ev_idx)
        ent["eval_grid"] = {k: ap_of(v["matches"], ev_idx) for k, v in grid.items()}
        rank["runs"][run] = ent
        print("rank", run, best, round(ent["eval_ap_alpha0"], 2), "->", round(ent["eval_ap_selected"], 2), flush=True)
    (MET / "uncertainty_ranking.json").write_text(json.dumps(rank, indent=1))

    # ---------------------------------------------------------------- corruption
    cor = {"conditions": CONDITIONS, "runs": {}}
    sig_dist: dict = {}
    for run in args.runs:
        for cond in CONDITIONS:
            r = clean.get(run) if cond == "clean" else load(run, cond)
            if r is None:
                continue
            t = matched(r)
            allsig = np.concatenate([s[f.det_scores >= MIN_SCORE] for f, s in zip(r["frames"], r["sigma"])]) if r["components"] else None
            ent = {"ap": {m: r["ap"][m] for m in AP_METRICS}, "n_matched": int(len(t["frame"])),
                   "rmse": {c: float(np.sqrt(np.mean(t[f"e_{c}"] ** 2))) for c in ("x", "y", "z")}}
            if r["components"]:
                ent["uncertainty"] = {c: ue.component_report(c, t[f"e_{c}"], t[f"s_{c}"]).as_dict() for c in r["components"]}
                ent["all_detections_mean_sigma"] = {c: float(allsig[:, k].mean()) for k, c in enumerate(r["components"])}
                sig_dist[(run, cond)] = {c: allsig[:, k] for k, c in enumerate(r["components"])}
            cor["runs"].setdefault(run, {})[cond] = ent
        print("corruption", run, flush=True)
    (MET / "uncertainty_corruption.json").write_text(json.dumps(cor, indent=1))

    figures(tables, is_ev, unc, cor, sig_dist, det, [r for r in args.fig_runs if r in tables])
    return 0


# ==================================================================== figures
def grid_axes(n: int, size: float):
    cols = min(n, 4)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows), squeeze=False)
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat[:n]


def figures(tables: dict, is_ev: np.ndarray, unc: dict, cor: dict, sig_dist: dict, det: dict, fig_runs: list[str]) -> None:
    runs_s = [r for r in fig_runs if tables[r]["components"]]
    # 1. error vs predicted sigma (eval half): binned RMSE vs RMV, plus a scatter sample
    comps_all = ["x", "y", "z", "l", "w", "h", "yaw"]
    show = [c for c in comps_all if any(c in tables[r]["components"] for r in runs_s)]
    fig, axes = grid_axes(len(show), 3.6)
    for ax, c in zip(axes, show):
        lim = 0
        for run in runs_s:
            t = tables[run]
            if c not in t["components"]:
                continue
            ev = subset(t, is_ev[t["frame"]])
            e, s = ev[f"e_{c}"], ev[f"s_{c}"]
            _, rmv, rmse = ue.ence(e, s, 10)
            rng = np.random.default_rng(0)
            pick = rng.choice(len(e), min(1500, len(e)), replace=False)
            ax.scatter(s[pick], np.abs(e[pick]), s=2, alpha=0.15, color=COLORS[run])
            ax.plot(rmv, rmse, "o-", color=COLORS[run], label=LABEL[run], ms=4)
            lim = max(lim, rmv.max() * 1.3, rmse.max() * 1.1)
        ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="ideal (RMSE = RMV)")
        ax.set(xlim=(0, lim), ylim=(0, lim * 1.5), xlabel=f"predicted sigma_{c} [{UNIT[c]}]", ylabel=f"|error| / RMSE [{UNIT[c]}]",
               title=f"{c}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Localisation error vs predicted std (KITTI val, eval half, matched cars; dots: |e|, lines: RMSE per sigma decile)", fontsize=10)
    fig.tight_layout()
    fig.savefig(VIS / "error_vs_sigma.png", dpi=110)
    plt.close(fig)

    # 2. calibration curves (PIT), predicted vs recalibrated vs constant
    fig, axes = grid_axes(len(show), 3.5)
    for ax, c in zip(axes, show):
        for run in runs_s:
            t = tables[run]
            if c not in t["components"]:
                continue
            ev, cal = subset(t, is_ev[t["frame"]]), subset(t, ~is_ev[t["frame"]])
            e, s = ev[f"e_{c}"], ev[f"s_{c}"]
            ax.plot(ue.PS, ue.calibration_curve(c, e, s), color=COLORS[run], label=LABEL[run])
            if c != "yaw":
                k = ue.variance_scale(cal[f"e_{c}"], cal[f"s_{c}"])
                ax.plot(ue.PS, ue.calibration_curve(c, e, s * k), ":", color=COLORS[run], label=f"{LABEL[run]} x{k:.2f}")
        t = tables["p9_l1_baseline"]
        ev, cal = subset(t, is_ev[t["frame"]]), subset(t, ~is_ev[t["frame"]])
        const = ue.constant_sigma(c, cal[f"e_{c}"])
        ax.plot(ue.PS, ue.calibration_curve(c, ev[f"e_{c}"], np.full(len(ev[f"e_{c}"]), const)), color=COLORS["p9_l1_baseline"],
                label="L1 + constant sigma")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlabel="expected quantile p", ylabel="observed fraction PIT <= p", title=c, xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    fig.suptitle("Calibration (probability integral transform); diagonal = perfectly calibrated; dotted = one scale fitted on the cal half",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(VIS / "calibration_curves.png", dpi=110)
    plt.close(fig)

    # 3. uncertainty distributions and AP / RMSE / calibration under corruption
    conds = CONDITIONS
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    for j, c in enumerate(("x", "z")):
        ax = axes[0][j]
        pos = 0
        ticks = []
        for cond in conds:
            for k, run in enumerate(runs_s):
                if (run, cond) in sig_dist and c in sig_dist[(run, cond)]:
                    v = sig_dist[(run, cond)][c]
                    parts = ax.violinplot([v], [pos + k * 0.8], widths=0.7, showmedians=True, showextrema=False)
                    for b in parts["bodies"]:
                        b.set_facecolor(COLORS[run]); b.set_alpha(0.6)
                    parts["cmedians"].set_color(COLORS[run])
            ticks.append(pos + 0.8 * (len(runs_s) - 1) / 2)
            pos += 0.8 * len(runs_s) + 1
        ax.set_xticks(ticks, [cd.replace("lidar_", "").replace(":", " s") for cd in conds], fontsize=8)
        ax.set(ylabel=f"predicted sigma_{c} [m]", title=f"Predicted sigma_{c}, all detections with score >= {MIN_SCORE}")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, axis="y")
    for k, run in enumerate(runs_s):
        axes[0][0].plot([], [], color=COLORS[run], lw=6, alpha=0.6, label=LABEL[run])
    axes[0][0].legend(fontsize=7)
    ax = axes[0][2]
    for run in fig_runs:
        cr = cor["runs"][run]
        ax.plot(range(len(conds)), [cr.get(cd, {}).get("ap", {}).get("3d_moderate_iou0.7", np.nan) for cd in conds], "o-",
                color=COLORS[run], label=LABEL[run])
    ax.set_xticks(range(len(conds)), [cd.replace("lidar_", "").replace(":", " s") for cd in conds], fontsize=8)
    ax.set(ylabel="3D AP mod. IoU 0.7 (%)", title="Detection AP under LiDAR corruption (full val)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    for j, (c, what) in enumerate((("x", "rmse"), ("z", "rmse"))):
        ax = axes[1][j]
        for run in fig_runs:
            cr = cor["runs"][run]
            ax.plot(range(len(conds)), [cr.get(cd, {}).get("rmse", {}).get(c, np.nan) for cd in conds], "o-", color=COLORS[run],
                    label=f"{LABEL[run]} RMSE")
            if c in tables[run]["components"]:
                ax.plot(range(len(conds)), [cr.get(cd, {}).get("uncertainty", {}).get(c, {}).get("mean_sigma", np.nan) for cd in conds],
                        "s--", color=COLORS[run], label=f"{LABEL[run]} mean sigma", ms=4)
        ax.set_xticks(range(len(conds)), [cd.replace("lidar_", "").replace(":", " s") for cd in conds], fontsize=8)
        ax.set(ylabel=f"{c} [m]", title=f"Matched cars: RMSE_{c} (solid) vs mean predicted sigma_{c} (dashed)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    ax = axes[1][2]
    for run in runs_s:
        cr = cor["runs"][run]
        ax.plot(range(len(conds)), [cr.get(cd, {}).get("uncertainty", {}).get("x", {}).get("coverage_68", np.nan) for cd in conds], "o-",
                color=COLORS[run], label=f"{LABEL[run]} x")
        ax.plot(range(len(conds)), [cr.get(cd, {}).get("uncertainty", {}).get("z", {}).get("coverage_68", np.nan) for cd in conds], "s--",
                color=COLORS[run], label=f"{LABEL[run]} z", ms=4)
    ax.axhline(0.6827, color="k", lw=0.8, ls=":")
    ax.set_xticks(range(len(conds)), [cd.replace("lidar_", "").replace(":", " s") for cd in conds], fontsize=8)
    ax.set(ylabel="observed coverage of the 68 % interval", title="Calibration under corruption (target 0.683)", ylim=(0, 1))
    ax.grid(alpha=0.3); ax.legend(fontsize=6)
    fig.suptitle("Phase 9: LiDAR dropout (30/60/90 % of points) and jitter (sigma 2/5/10 cm); models trained on clean data", fontsize=11)
    fig.tight_layout()
    fig.savefig(VIS / "uncertainty_under_corruption.png", dpi=105)
    plt.close(fig)

    # 4. sigma and RMSE vs distance
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, c in zip(axes, ("x", "y", "z")):
        for run in fig_runs:
            bd = unc["runs"][run]["by_distance"]
            ks = list(bd)
            ax.plot(range(len(ks)), [bd[k][f"rmse_{c}"] for k in ks], "o-", color=COLORS[run], label=f"{LABEL[run]} RMSE")
            if f"mean_sigma_{c}" in bd[ks[0]]:
                ax.plot(range(len(ks)), [bd[k][f"mean_sigma_{c}"] for k in ks], "s--", color=COLORS[run], ms=4, label=f"{LABEL[run]} mean sigma")
        ax.set_xticks(range(len(ks)), ks)
        ax.set(xlabel="distance to the car", ylabel=f"{c} [m]", title=f"{c}: RMSE (solid), mean sigma (dashed)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(VIS / "sigma_vs_distance.png", dpi=110)
    plt.close(fig)
    print("figures written to", VIS)


if __name__ == "__main__":
    sys.exit(main())
