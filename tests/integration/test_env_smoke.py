"""End-to-end check of the Phase 0 environment script on CPU (fast, no GPU needed)."""

import json
import subprocess
import sys
from pathlib import Path


def test_check_env_cpu(repo_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "env.json"
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts/check_env.py"), "--device", "cpu",
         "--channels", "16", "--output", str(out), "--no-plot"],
        capture_output=True, text=True, timeout=300, cwd=repo_root,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text())
    assert report["device"] == "cpu"
    assert report["bev_shape_hw"] == [248, 216]
    assert report["probe"][0]["status"] == "ok"
    assert "torch" in report["metadata"]["environment"]
