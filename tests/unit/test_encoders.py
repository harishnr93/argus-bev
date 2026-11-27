from pathlib import Path

import pytest
import torch

from argus_bev.models.encoders.depth import DepthEncoder, encode_depth_input
from argus_bev.models.encoders.rgb import DEFAULT_WEIGHTS_DIR, ResNet18Encoder


@pytest.fixture(scope="module")
def enc() -> ResNet18Encoder:
    torch.manual_seed(0)
    return ResNet18Encoder(pretrained=False)


def test_rgb_output_shapes(enc: ResNet18Encoder) -> None:
    out = enc(torch.zeros(1, 3, 192, 624, dtype=torch.uint8))
    assert out["layer2"].shape == (1, 128, 24, 78) and out["layer3"].shape == (1, 256, 12, 39)
    assert enc.out_channels == {"layer2": 128, "layer3": 256} and enc.strides == {"layer2": 8, "layer3": 16}
    odd = enc(torch.zeros(1, 3, 100, 150))
    assert odd["layer2"].shape[-2:] == (13, 19) and odd["layer3"].shape[-2:] == (7, 10)


def test_frozen_encoder_stays_frozen(enc: ResNet18Encoder) -> None:
    assert not any(p.requires_grad for p in enc.parameters())
    bn = enc.stem[1]
    before = bn.running_mean.clone()
    enc.train()                                          # must not switch BN to training mode
    assert not enc.training
    with torch.no_grad():
        enc(torch.rand(1, 3, 64, 64))
    assert torch.equal(bn.running_mean, before)


def test_uint8_and_float_inputs_agree(enc: ResNet18Encoder) -> None:
    img = torch.randint(0, 256, (1, 3, 64, 96), dtype=torch.uint8)
    with torch.inference_mode():
        a, b = enc(img), enc(img.float() / 255.0)
    assert torch.allclose(a["layer3"], b["layer3"], atol=1e-5)


def test_trainable_mode_and_layer_validation() -> None:
    e = ResNet18Encoder(layers=("layer1",), pretrained=False, frozen=False)
    assert all(p.requires_grad for p in e.parameters()) and "layer2" not in e.stages
    with pytest.raises(ValueError):
        ResNet18Encoder(layers=("layer9",), pretrained=False)
    with pytest.raises(ValueError):
        e.normalize(torch.zeros(1, 1, 8, 8))


@pytest.mark.skipif(not (DEFAULT_WEIGHTS_DIR / "resnet18-f37072fd.pth").is_file(), reason="ImageNet weights not downloaded")
def test_pretrained_weights_load() -> None:
    e = ResNet18Encoder(pretrained=True)
    state = torch.load(DEFAULT_WEIGHTS_DIR / "resnet18-f37072fd.pth", map_location="cpu", weights_only=True)
    assert torch.equal(e.stem[0].weight, state["conv1.weight"])
    assert e.weights_info["name"] == "ResNet18_Weights.IMAGENET1K_V1"


def test_depth_input_encoding() -> None:
    depth = torch.tensor([[[4.0, 0.0], [1.0, 40.0]]])
    valid = torch.tensor([[[True, False], [True, True]]])
    conf = torch.tensor([[[0.9, 0.7], [1.0, 0.5]]])
    x = encode_depth_input(depth, valid, conf, min_depth=2.0)
    assert x.shape == (1, 3, 2, 2)
    assert torch.allclose(x[0, 0], torch.tensor([[0.5, 0.0], [1.0, 0.05]]))   # min_depth / Z, clamped at Z >= min_depth
    assert x[0, 1].tolist() == [[1.0, 0.0], [1.0, 1.0]]
    assert x[0, 2, 0, 1].item() == 0.0                                      # invalid pixel carries no confidence
    with pytest.raises(ValueError):
        encode_depth_input(depth, valid[:, :1], conf)


def test_depth_encoder_shapes_and_grad() -> None:
    net = DepthEncoder()
    x = torch.rand(1, 3, 192, 624, requires_grad=True)
    y = net(x)
    assert y.shape == (1, 32, 24, 78) and net.stride == 8
    y.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert sum(p.numel() for p in net.parameters()) < 50_000
    with pytest.raises(ValueError):
        DepthEncoder(channels=(8, 16, 64))
