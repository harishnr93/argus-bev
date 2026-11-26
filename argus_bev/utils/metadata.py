"""Run metadata (git revision, environment, resolved config) stored with every result."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from argus_bev.utils.device import describe_environment


def git_revision(repo_dir: str | Path = ".") -> dict[str, Any]:
    """Return the current commit hash and whether the working tree has uncommitted changes."""
    def _run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=repo_dir, capture_output=True, text=True, check=True, timeout=10
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = _run("status", "--porcelain")
    return {"commit": _run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def build_run_metadata(cfg: Mapping[str, Any] | None = None, repo_dir: str | Path = ".") -> dict[str, Any]:
    """Assemble metadata for a run; ``cfg`` is embedded verbatim when given."""
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_revision(repo_dir),
        "environment": describe_environment(),
    }
    if cfg is not None:
        meta["config"] = dict(cfg)
    return meta


def write_json(data: Mapping[str, Any], path: str | Path) -> Path:
    """Write JSON with stable formatting, creating parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    return out
