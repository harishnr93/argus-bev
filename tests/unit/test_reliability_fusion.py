"""Phase 7: masked modality softmax and reliability-guided attention fusion."""

import pytest
import torch

from argus_bev.fusion.reliability_fusion import CUE_CHANNELS, ReliabilityAttentionFusion, masked_softmax

E, H, W = 8, 8, 12
MODS = ("lidar", "rgb", "depth")


def test_masked_softmax_sums_to_one_over_valid_and_zero_elsewhere() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 3, H, W) * 5
    valid = torch.rand(2, 3, H, W) < 0.6
    w, logw = masked_softmax(logits, valid)
    anyv = valid.any(1)
    assert torch.allclose(w.sum(1)[anyv], torch.ones(int(anyv.sum())), atol=1e-6)
    assert (w[~valid] == 0).all() and (logw[~valid] == 0).all()
    assert (w.sum(1)[~anyv] == 0).all()                                # no valid modality: all zero, no NaN
    assert torch.isfinite(w).all() and torch.isfinite(logw).all()
    single = valid & (valid.sum(1, keepdim=True) == 1)
    assert torch.allclose(w[single], torch.ones(int(single.sum())))  # one valid modality -> weight 1
    # matches a plain softmax over the valid entries of one cell
    v = torch.tensor([True, False, True])
    ref = torch.softmax(logits[0, v, 0, 0], 0)
    w1, _ = masked_softmax(logits[0, :, 0, 0][None, :, None, None], v[None, :, None, None])
    assert torch.allclose(w1[0, v, 0, 0], ref, atol=1e-6)


def test_masked_softmax_gradients_finite_with_invalid_entries() -> None:
    logits = torch.randn(1, 3, H, W, requires_grad=True)
    valid = torch.zeros(1, 3, H, W, dtype=torch.bool)
    valid[:, 0, : H // 2] = True
    valid[:, 1, :, : W // 2] = True
    w, logw = masked_softmax(logits, valid)
    (w.square().sum() + (w * logw).sum()).backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[~valid] == 0).all()


def fusion(**kw) -> ReliabilityAttentionFusion:
    torch.manual_seed(3)
    return ReliabilityAttentionFusion({"lidar": 12, "rgb": 8, "depth": 8}, embed=E, out_channels=10, heads=2,
                                      layers=1, window=4, **kw)


def inputs(cam_frac=0.6, lidar_frac=0.7, seed=0, presence=(1.0, 1.0, 1.0)):
    g = torch.Generator().manual_seed(seed)
    feats = {"lidar": torch.randn(1, 12, H, W, generator=g), "rgb": torch.randn(1, 8, H, W, generator=g),
             "depth": torch.randn(1, 8, H, W, generator=g)}
    cam = (torch.rand(1, 1, H, W, generator=g) < cam_frac).float()
    masks = {"lidar": torch.full((1, 1, H, W), presence[0]), "rgb": cam * presence[1], "depth": cam * presence[2]}
    cues = {m: torch.rand(1, CUE_CHANNELS[m], H, W, generator=g) for m in MODS}
    cell_valid = {"lidar": (torch.rand(1, 1, H, W, generator=g) < lidar_frac).float() * presence[0], "rgb": masks["rgb"],
                  "depth": masks["depth"]}
    return feats, masks, cues, cell_valid


def randomise(f: ReliabilityAttentionFusion) -> None:
    """Trained-like (non-zero) reliability output layers, so weights are not uniform."""
    torch.manual_seed(5)
    for net in f.reliability.nets.values():
        torch.nn.init.normal_(net[-1].weight, std=1.0)


def test_weights_sum_to_one_and_missing_modalities_get_zero() -> None:
    f = fusion().eval()
    randomise(f)
    f.store_attention = True
    for pres in ((1, 1, 1), (1, 0, 1), (1, 1, 0), (1, 0, 0)):
        feats, masks, cues, cv = inputs(presence=pres)
        with torch.no_grad():
            y = f(feats, masks, cues, cv)
        w = f.last["weights"]
        valid = torch.cat([f.last["valid"][m] for m in MODS], 1)
        anyv = valid.any(1)
        assert torch.isfinite(y).all()
        assert torch.allclose(w.sum(1)[anyv], torch.ones(int(anyv.sum())), atol=1e-6)
        for k, p in enumerate(pres):
            if not p:
                assert (w[:, k] == 0).all()                             # missing modality: zero weight everywhere
        assert (w[~valid] == 0).all()


def test_fully_missing_cameras_use_lidar_pathway() -> None:
    """No valid camera cell anywhere: attention update and gate are 0 -> x + FFN(LN(x)) exactly."""
    f = fusion().eval()
    randomise(f)
    f.store_attention = True
    feats, masks, cues, cv = inputs(presence=(1, 0, 0))
    garbage = dict(feats, rgb=feats["rgb"] * 1e3, depth=-feats["depth"])
    with torch.no_grad():
        a, b = f(feats, masks, cues, cv), f(garbage, masks, cues, cv)
    assert torch.equal(a, b) and not f.last["covered"].any()
    assert (f.last["gate"] == 0).all()
    blk, x = f.blocks[0], f.last["before"]
    assert torch.allclose(f.last["after"], x + blk.ffn(blk.norm_ffn(x)), atol=1e-6)


def test_gate_bounded_and_key_bias_changes_attention() -> None:
    f = fusion().eval()
    randomise(f)
    f.store_attention = True
    feats, masks, cues, cv = inputs()
    with torch.no_grad():
        f(feats, masks, cues, cv)
        g, a1 = f.last["gate"], f.last["attention"][0].clone()
        assert ((g >= 0) & (g <= 1 + 1e-6)).all() and g.max() > 0
        f.key_bias = False
        f(feats, masks, cues, cv)
        assert not torch.allclose(a1, f.last["attention"][0])


def test_reliability_responds_to_cues() -> None:
    f = fusion().eval()
    randomise(f)
    f.store_attention = True
    feats, masks, cues, cv = inputs()
    with torch.no_grad():
        f(feats, masks, cues, cv)
        w1 = f.last["weights"].clone()
        f(feats, masks, dict(cues, rgb=cues["rgb"] * 0), cv)
        assert not torch.allclose(w1, f.last["weights"])


def test_gradients_stability_and_entropy_regulariser() -> None:
    f = fusion(entropy_weight=0.05).train()
    assert all((net[-1].weight == 0).all() for net in f.reliability.nets.values())   # zero init: uniform weights
    randomise(f)                       # zero output layer blocks gradients to earlier layers until it is updated
    feats, masks, cues, cv = inputs()
    feats = {k: v.requires_grad_() for k, v in feats.items()}
    y = f(feats, masks, cues, cv)
    assert f.aux_loss is not None and torch.isfinite(f.aux_loss) and f.aux_loss <= 0
    (y.square().mean() + f.aux_loss).backward()
    named = dict(f.named_parameters())
    for name in ("reliability.nets.rgb.2.weight", "reliability.nets.lidar.0.weight", "blocks.0.attn.q.weight"):
        assert named[name].grad is not None and torch.isfinite(named[name].grad).all() and named[name].grad.abs().sum() > 0, name
    assert all(torch.isfinite(p.grad).all() for p in f.parameters() if p.grad is not None)
    big = {k: v.detach() * 1e4 for k, v in feats.items()}
    with torch.no_grad():
        assert torch.isfinite(f.eval()(big, masks, {m: c * 1e3 for m, c in cues.items()}, cv)).all()


def test_no_cues_and_no_valid_anything_is_finite() -> None:
    f = fusion().eval()
    feats, masks, _, cv = inputs(cam_frac=0.0, lidar_frac=0.0, presence=(0, 0, 0))
    with torch.no_grad():
        assert torch.isfinite(f(feats, masks)).all()
    with pytest.raises(ValueError):
        ReliabilityAttentionFusion({"rgb": 8, "depth": 8})
