"""ARGUS-BEV unified command line (``argus-bev`` after ``pip install -e .``, or ``python -m argus_bev.cli``).

    argus-bev check    [--checkpoint C] [--frame 000008]          environment, GPU/CPU, data and checkpoint checks
    argus-bev infer    --frames 000008 000021 [--available lidar,depth] [--condition rgb_dark:3 | --drop camera]
                       [--export kitti json] [--viz] [--out DIR]   single-frame / frame-list inference
    argus-bev sequence [--drive auto|2011_09_26_drive_0005_sync] [--n 24] [--gif]   temporally ordered KITTI drive
    argus-bev degrade  --frame 000008 [--conditions clean rgb_dark:3 depth_noise:3 camera_drop lidar_dropout:3]
                                                                   sensor degradation comparison (PNG grid + GIF)
    argus-bev demo     [--out results/visualizations/phase_12]     every demo output of the README

Defaults: the final Phase 11 model (checkpoints/p11_rd_nll_nb/latest.pt), the KITTI native copy, device auto
(CUDA if available, else CPU), FP32. Conditions are the 25 corruptions of the Phase 10 registry
(argus_bev/robustness/benchmark.py), e.g. rgb_dark:3, depth_drop, calib_rot:2, lidar_fov:1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = "checkpoints/p11_rd_nll_nb/latest.pt"
DEFAULT_THERMAL_CKPT = "checkpoints/stf_lidar_thermal_reliability/latest.pt"
DEMO_CONDITIONS = ["clean", "rgb_dark:3", "rgb_blur:3", "depth_noise:3", "depth_drop", "camera_drop", "lidar_dropout:3",
                   "calib_rot:3"]


def _engine(args, ckpt: str | None = None):
    from argus_bev.inference.engine import InferenceEngine
    return InferenceEngine.from_checkpoint(ckpt or args.checkpoint, device=args.device, root=args.root, precision=args.precision)


def _condition(args) -> str:
    from argus_bev.inference.engine import condition_for_drop
    if getattr(args, "drop", None) and args.condition != "clean":
        raise SystemExit("use either --condition or --drop")
    return condition_for_drop(args.drop) if getattr(args, "drop", None) else args.condition


def _available(args):
    return [a for a in args.available.split(",")] if getattr(args, "available", None) else None


def _manifest(out: Path, args, eng, records: list[dict[str, Any]], extra: dict | None = None) -> Path:
    from argus_bev.utils.device import describe_environment
    out.mkdir(parents=True, exist_ok=True)
    m = {"command": " ".join(sys.argv), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"},
         "model": eng.describe() if eng else None, "environment": describe_environment(),
         "created": time.strftime("%Y-%m-%d %H:%M:%S"), "frames": records, **(extra or {})}
    p = out / "manifest.json"
    p.write_text(json.dumps(m, indent=1, default=str))
    return p


def _frame_list(args, eng) -> list[str]:
    if args.frames:
        return list(args.frames)
    from argus_bev.training.train_detector import frame_ids
    return frame_ids(eng.root, eng.cfg, args.split, args.limit)


# ---------------------------------------------------------------------------------------------- commands
def cmd_check(args) -> int:
    from argus_bev.inference.compat import FAIL, run_all
    ck = Path(args.checkpoint)
    ck = ck if ck.is_absolute() else REPO_ROOT / ck
    checks = run_all(ck, Path(args.root) if args.root else None, args.frame, measure_amp=not args.no_amp_probe)
    w = max(len(c["name"]) for c in checks)
    for c in checks:
        print(f"[{c['status']:>4}] {c['name']:<{w}}  {c['detail']}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(checks, indent=1, default=str))
    return 1 if any(c["status"] == FAIL for c in checks) else 0


def cmd_infer(args) -> int:
    from argus_bev.inference.export import export
    from argus_bev.visualization.demo import demo_figure, save_png
    eng = _engine(args)
    cond = _condition(args)
    out = Path(args.out)
    records = []
    for fid in _frame_list(args, eng):
        res = eng.run(fid, cond, _available(args))
        rec = res.summary()
        rec["files"] = export(res, out, args.export, eng.name) if args.export else {}
        if args.viz:
            rec["files"]["viz"] = str(save_png(demo_figure(res.above(args.min_score)), out / "viz" / f"{fid}_{res.condition.replace(':', '-')}.png"))
        n_vis = int((res.scores >= args.min_score).sum())
        print(f"{fid}: {len(res.scores)} detections ({n_vis} >= {args.min_score}), condition {res.condition}, "
              f"sensors {'+'.join(res.used)}, {res.latency_ms:.1f} ms" + ("".join(f"\n  note: {n}" for n in res.notes)))
        records.append(rec)
    print("manifest:", _manifest(out, args, eng, records))
    return 0


def cmd_sequence(args) -> int:
    from argus_bev.inference.export import export
    from argus_bev.inference.sequence import drive_sequences, select_drive
    from argus_bev.training.train_detector import frame_ids
    from argus_bev.visualization.demo import compact_figure, save_png, write_gif
    eng = _engine(args)
    cond = _condition(args)
    devkit = Path(args.devkit) if args.devkit else eng.root / "devkit"
    ids = frame_ids(eng.root, eng.cfg, args.split, None)
    seqs = drive_sequences(devkit, ids)
    score = None
    if args.drive == "auto":                 # most annotated cars per frame inside the model region (informative GIF)
        def score(fs):
            n = 0
            for f in fs[:40]:
                lab = eng.root / "training" / "label_2" / f"{f}.txt"
                if lab.is_file():
                    for ln in lab.read_text().splitlines():
                        v = ln.split()
                        if v and v[0] == "Car" and 0 < float(v[13]) < eng.grid.x_range[1] and abs(float(v[11])) < eng.grid.y_range[1]:
                            n += 1
            return n / max(1, min(len(fs), 40))
    drive, seq = select_drive(seqs, args.drive, args.n, score)
    out = Path(args.out)
    frames, records = [], []
    for k, fid in enumerate(seq):
        res = eng.run(fid, cond, _available(args))
        rec = res.summary()
        if args.export:
            rec["files"] = export(res, out, args.export, eng.name)
        vis = res.above(args.min_score)
        arr = compact_figure(vis, f"{eng.name} | drive {drive} | {k + 1}/{len(seq)} frame {fid} | {res.condition} | "
                                  f"{len(vis.scores)} detections >= {args.min_score}")
        if args.save_frames:
            save_png(arr, out / "frames" / f"{k:03d}_{fid}.png", 1400)
        frames.append(arr)
        records.append(rec)
        print(f"[{k + 1}/{len(seq)}] {fid}: {len(vis.scores)} detections, {res.latency_ms:.1f} ms")
    extra = {"drive": drive, "sequence": seq,
             "ordering": "KITTI object frames of one raw drive sorted by raw frame index (devkit mapping); sparse, not 10 Hz"}
    if args.gif:
        g = Path(args.gif) if isinstance(args.gif, str) else out / f"sequence_{drive}.gif"
        extra["gif"] = str(write_gif(frames, g, args.gif_width, args.ms))
        print("gif:", extra["gif"])
    print("manifest:", _manifest(out, args, eng, records, extra))
    return 0


def cmd_degrade(args) -> int:
    import numpy as np
    from argus_bev.visualization.demo import compact_figure, save_png, write_gif
    eng = _engine(args)
    out = Path(args.out)
    frames, records = [], []
    for cond in args.conditions:
        res = eng.run(args.frame, cond, _available(args))
        vis = res.above(args.min_score)
        rel = ""
        if res.reliability is not None:
            r = res.reliability
            rel = ", ".join(f"w_{m} {np.nanmean(np.where(r['valid'][m], r['weights'][k], np.nan)):.2f}"
                            for k, m in enumerate(r["modalities"]) if r["valid"][m].any())
        frames.append(compact_figure(vis, f"{eng.name} | frame {args.frame} | condition: {res.condition} | "
                                          f"{len(vis.scores)} detections >= {args.min_score} | {rel}"))
        rec = res.summary() | {"mean_reliability": rel}
        records.append(rec)
        print(f"{res.condition:>18}: {len(vis.scores)} detections, sensors {'+'.join(res.used)} {rel}")
    h = min(f.shape[0] for f in frames)
    grid = np.concatenate([f[:h, :min(x.shape[1] for x in frames), :3] for f in frames], 0)
    extra = {"grid": str(save_png(grid, out / f"degradation_{args.frame}.png", 1500))}
    if args.gif:
        extra["gif"] = str(write_gif(frames, out / f"degradation_{args.frame}.gif", args.gif_width, args.ms))
        print("gif:", extra["gif"])
    print("manifest:", _manifest(out, args, eng, records, extra))
    return 0


def cmd_demo(args) -> int:
    """All README demo outputs from real data (KITTI val + STF val for thermal)."""
    from argus_bev.visualization.demo import demo_figure, save_png
    out = Path(args.out)
    base = ["--device", args.device, "--precision", args.precision]
    eng = _engine(args)
    written = {}
    for fid in args.frames:
        res = eng.run(fid)
        written[f"overview_{fid}"] = str(save_png(demo_figure(res.above(args.min_score)), out / f"demo_overview_{fid}.png", 1700))
        print("wrote", written[f"overview_{fid}"])
    del eng
    main(["degrade", "--checkpoint", args.checkpoint, "--frame", args.frames[0], "--gif", "--out", str(out),
          "--conditions", *DEMO_CONDITIONS, *base])
    main(["sequence", "--checkpoint", args.checkpoint, "--drive", args.drive, "--n", str(args.n), "--gif",
          str(out / "sequence_final_model.gif"), "--out", str(out / "sequence"), "--export", "kitti", "json", *base])
    main(["sequence", "--checkpoint", args.checkpoint, "--drive", args.drive, "--n", str(args.n), "--condition", "camera_drop",
          "--gif", str(out / "sequence_final_model_camera_drop.gif"), "--out", str(out / "sequence_camera_drop"), *base])
    th = REPO_ROOT / DEFAULT_THERMAL_CKPT
    if th.is_file() and args.thermal_frame:
        e2 = _engine(args, str(th))
        if e2.root.exists():
            r2 = e2.run(args.thermal_frame)
            written["thermal"] = str(save_png(demo_figure(r2.above(args.min_score)), out / "demo_thermal_stf.png", 1700))
            print("wrote", written["thermal"])
    (out / "demo_index.json").write_text(json.dumps(written, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="argus-bev", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, out_default: str):
        p.add_argument("--checkpoint", default=DEFAULT_CKPT)
        p.add_argument("--root", default=None, help="dataset root (default: from the checkpoint's dataset)")
        p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
        p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"],
                       help="fp16 = autocast; measured 2x SLOWER on the GTX 1650 Ti (no tensor cores)")
        p.add_argument("--out", default=out_default)
        p.add_argument("--min-score", type=float, default=0.3, help="score threshold for visualisation (exports keep all)")
        p.add_argument("--gif-width", type=int, default=1100)
        p.add_argument("--ms", type=int, default=900, help="GIF frame duration")

    def sensors(p):
        p.add_argument("--available", default=None, help="comma list of sensors present on the platform, e.g. lidar,depth")
        p.add_argument("--condition", default="clean", help="Phase 10 corruption, e.g. rgb_dark:3, depth_noise:2, calib_rot:1")
        p.add_argument("--drop", default=None, choices=["rgb", "depth", "camera", "thermal", "lidar"],
                       help="sensor dropout at inference (= condition <m>_drop)")

    p = sub.add_parser("check", help="environment / GPU / CPU / data / checkpoint checks")
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--root", default=None)
    p.add_argument("--frame", default=None, help="also run this frame on GPU and CPU and compare the detections")
    p.add_argument("--no-amp-probe", action="store_true")
    p.add_argument("--json", default=None)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("infer", help="single-frame / frame-list inference with export and visualisation")
    common(p, "results/inference/run")
    sensors(p)
    p.add_argument("--frames", nargs="*", default=None)
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--export", nargs="*", default=["kitti", "json"], choices=["kitti", "json"])
    p.add_argument("--viz", action="store_true")
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("sequence", help="inference over one drive in temporal order (+ GIF)")
    common(p, "results/inference/sequence")
    sensors(p)
    p.add_argument("--drive", default="auto")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--split", default="val")
    p.add_argument("--devkit", default=None, help="directory containing mapping/ (default <root>/devkit)")
    p.add_argument("--export", nargs="*", default=[], choices=["kitti", "json"])
    p.add_argument("--gif", nargs="?", const=True, default=False, help="write a GIF (optional path)")
    p.add_argument("--save-frames", action="store_true")
    p.set_defaults(func=cmd_sequence)

    p = sub.add_parser("degrade", help="same frame under several sensor conditions (grid PNG + GIF)")
    common(p, "results/inference/degrade")
    p.add_argument("--available", default=None)
    p.add_argument("--frame", required=True)
    p.add_argument("--conditions", nargs="+", default=DEMO_CONDITIONS)
    p.add_argument("--gif", action="store_true")
    p.set_defaults(func=cmd_degrade)

    p = sub.add_parser("demo", help="all README demo outputs")
    common(p, "results/visualizations/phase_12")
    p.add_argument("--frames", nargs="+", default=["000008"])
    p.add_argument("--drive", default="auto")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--thermal-frame", default=None, help="STF frame for the thermal overview")
    p.set_defaults(func=cmd_demo)
    return ap


def main(argv: list[str] | None = None) -> int:
    from argus_bev.inference.engine import UnsupportedModalities
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except UnsupportedModalities as e:
        print(f"argus-bev: unsupported sensor configuration: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
