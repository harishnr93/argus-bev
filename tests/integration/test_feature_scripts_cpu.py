"""cache_features.py end to end on CPU with random encoder weights on a synthetic KITTI tree."""

import json
import subprocess
import sys
from pathlib import Path

from tests.kitti_fixtures import write_frame


def test_cache_features_cpu(repo_root: Path, tmp_path: Path) -> None:
    write_frame(tmp_path / "kitti", "000000")            # 000000 belongs to the val split
    report = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, "scripts/cache_features.py", "--root", str(tmp_path / "kitti"), "--split", "val", "--limit", "1",
         "--device", "cpu", "--no-pretrained", "--cache-dir", str(tmp_path / "cache"), "--report", str(report),
         "--set", "features.image_hw=[96,320]", "stereo.sgbm.num_disparities=32"],
        capture_output=True, text=True, timeout=600, cwd=repo_root)
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(report.read_text())
    assert rep["frames_computed"] == 1 and rep["peak_gpu_allocated_mb"] is None
    assert rep["layout"]["rgb_layer3"] == [[256, 6, 20], "float16"]
    manifest = json.loads((tmp_path / "cache/manifest.json").read_text())
    assert manifest["frames"]["000000"]["split"] == "val"
