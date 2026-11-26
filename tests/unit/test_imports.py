import importlib

import pytest

MODULES = [
    "argus_bev", "argus_bev.utils.config", "argus_bev.utils.seed", "argus_bev.utils.device",
    "argus_bev.utils.profiling", "argus_bev.utils.metadata", "argus_bev.geometry.frames",
    "argus_bev.geometry.bev_grid", "argus_bev.ops.windows", "argus_bev.benchmark.workload",
]
THIRD_PARTY = ["torch", "torchvision", "numpy", "cv2", "open3d", "yaml", "matplotlib", "tqdm", "PIL", "imageio", "psutil"]


@pytest.mark.parametrize("name", MODULES + THIRD_PARTY)
def test_import(name: str) -> None:
    importlib.import_module(name)
