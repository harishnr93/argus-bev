"""Temporal ordering of KITTI object frames ("KITTI sequence inference").

The KITTI object benchmark ships single frames in random order. The devkit mapping (``devkit/mapping/train_rand.txt``,
``train_mapping.txt``) links each training frame to its raw recording ``<date> <drive> <raw frame index>``; sorting a
drive's frames by raw index restores their temporal order. Object frames are a sparse sample of the drive (typically
several raw frames apart), so a "sequence" here is ordered, not consecutive at 10 Hz. Data exported from other datasets
(scripts/export_py123d_kitti.py) writes the same two mapping files, so the same code orders those sequences.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable


def read_mapping(devkit_dir: Path) -> dict[str, tuple[str, str, int]]:
    """frame id -> (date / dataset, drive / log, raw frame index or timestamp)."""
    d = Path(devkit_dir) / "mapping"
    rows = [ln.split() for ln in (d / "train_mapping.txt").read_text().splitlines() if ln.strip()]
    rand = [int(x) for x in (d / "train_rand.txt").read_text().replace("\n", "").split(",") if x.strip()]
    return {f"{i:06d}": (rows[r - 1][0], rows[r - 1][1], int(rows[r - 1][2])) for i, r in enumerate(rand)}


def drive_sequences(devkit_dir: Path, frame_ids: Iterable[str] | None = None) -> dict[str, list[str]]:
    """drive -> its frame ids in temporal order (restricted to ``frame_ids`` if given)."""
    mp = read_mapping(devkit_dir)
    keep = set(frame_ids) if frame_ids is not None else None
    by: dict[str, list[tuple[int, str]]] = {}
    for fid, (_, drive, raw) in mp.items():
        if keep is None or fid in keep:
            by.setdefault(drive, []).append((raw, fid))
    return {d: [f for _, f in sorted(v)] for d, v in sorted(by.items())}


def select_drive(seqs: dict[str, list[str]], drive: str | None, n: int, score=None) -> tuple[str, list[str]]:
    """The named drive, or ("auto") the drive with >= n frames maximising ``score(frames)`` (default: length).
    Returns at most n frames, evenly spread over the drive."""
    if drive and drive != "auto":
        cands = [d for d in seqs if drive in d]
        if not cands:
            raise KeyError(f"drive {drive!r} not found; e.g. {list(seqs)[:5]}")
        drive = cands[0]
    else:
        pool = [d for d in seqs if len(seqs[d]) >= n] or list(seqs)
        drive = max(pool, key=(lambda d: score(seqs[d])) if score else (lambda d: len(seqs[d])))
    seq = seqs[drive]
    step = max(1, len(seq) // max(n, 1))
    return drive, seq[::step][:n]
