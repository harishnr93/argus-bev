"""Frozen ImageNet ResNet-18 image encoder returning multi-scale feature maps.

Weights: torchvision ``ResNet18_Weights.IMAGENET1K_V1`` (46.8 MB), downloaded once into
``checkpoints/pretrained/`` (git-ignored) and verified against the hash in the file name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STAGES = {"layer1": (64, 4), "layer2": (128, 8), "layer3": (256, 16), "layer4": (512, 32)}  # channels, stride
DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "checkpoints" / "pretrained"


class ResNet18Encoder(nn.Module):
    """ResNet-18 trunk (stem + layer1..layerK). Input: (B, 3, H, W) RGB, uint8 or float in [0, 1].

    Output: dict ``{layer_name: (B, C, ceil(H/stride), ceil(W/stride))}`` for each requested layer.
    With ``frozen=True`` (default) no parameter requires grad and BatchNorm stays in eval mode
    even if ``.train()`` is called, so running statistics never change.
    """

    def __init__(self, layers: Sequence[str] = ("layer2", "layer3"), pretrained: bool = True, frozen: bool = True,
                 weights_dir: str | Path = DEFAULT_WEIGHTS_DIR) -> None:
        super().__init__()
        unknown = [l for l in layers if l not in STAGES]
        if unknown or not layers:
            raise ValueError(f"layers must be a non-empty subset of {list(STAGES)}, got {list(layers)}")
        self.layers = tuple(sorted(layers, key=list(STAGES).index))
        net = resnet18(weights=None)
        self.weights_info: dict[str, str] | None = None
        if pretrained:
            w = ResNet18_Weights.IMAGENET1K_V1
            state = torch.hub.load_state_dict_from_url(w.url, model_dir=str(weights_dir), progress=False, check_hash=True)
            net.load_state_dict(state)
            self.weights_info = {"name": "ResNet18_Weights.IMAGENET1K_V1", "url": w.url}
        last = list(STAGES).index(self.layers[-1])
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleDict({name: getattr(net, name) for name in list(STAGES)[: last + 1]})
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.frozen = frozen
        if frozen:
            for p in self.parameters():
                p.requires_grad_(False)
            self.eval()

    def train(self, mode: bool = True) -> "ResNet18Encoder":
        return super().train(mode and not self.frozen)

    @property
    def out_channels(self) -> dict[str, int]:
        return {l: STAGES[l][0] for l in self.layers}

    @property
    def strides(self) -> dict[str, int]:
        return {l: STAGES[l][1] for l in self.layers}

    def normalize(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"images must be (B, 3, H, W), got {tuple(images.shape)}")
        x = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        return (x - self.mean) / self.std

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        x = self.stem(self.normalize(images))
        out = {}
        for name, stage in self.stages.items():
            x = stage(x)
            if name in self.layers:
                out[name] = x
        return out
