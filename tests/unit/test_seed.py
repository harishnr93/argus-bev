import random

import numpy as np
import torch

from argus_bev.utils.seed import seed_everything


def _draw() -> tuple[float, float, torch.Tensor]:
    return random.random(), float(np.random.rand()), torch.rand(4)


def test_seed_everything_is_reproducible() -> None:
    seed_everything(123)
    a = _draw()
    seed_everything(123)
    b = _draw()
    assert a[0] == b[0] and a[1] == b[1] and torch.equal(a[2], b[2])


def test_different_seeds_differ() -> None:
    seed_everything(1)
    a = torch.rand(8)
    seed_everything(2)
    assert not torch.equal(a, torch.rand(8))
