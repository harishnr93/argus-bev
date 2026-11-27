import math

import pytest
import torch

from argus_bev.fusion.attention_fusion import AttentionFusion, CrossModalWindowAttention, relative_position_index

torch.manual_seed(0)
E, H, W, w = 8, 8, 12, 4


def maps(B=1, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, E, H, W, generator=g) * scale


def attn_module(**kw) -> CrossModalWindowAttention:
    torch.manual_seed(1)
    return CrossModalWindowAttention(E, 2, w, 2, **kw).eval()


def test_relative_position_index() -> None:
    idx = relative_position_index(4)
    assert idx.shape == (16, 16) and idx.min() == 0 and idx.max() == 48
    assert (torch.diagonal(idx) == 24).all()                         # zero offset -> table centre
    assert idx[0, 5].item() == idx[5, 10].item()                     # same offset (1, 1) -> same bias entry


def test_output_shapes_and_weights() -> None:
    m = attn_module()
    ones = [torch.ones(1, 1, H, W, dtype=torch.bool)] * 2
    out, attn, cov = m(maps(), [maps(seed=1), maps(seed=2)], ones, return_attention=True)
    assert out.shape == (1, E, H, W) and cov.shape == (1, 1, H, W) and cov.all()
    assert attn.shape == ((H // w) * (W // w), 2, 16, 32)
    assert torch.allclose(attn.sum(-1), torch.ones(6, 2, 16), atol=1e-5)


def test_matches_naive_single_window() -> None:
    """One window, explicit loop over queries: softmax(q.k/sqrt(d) + bias) over valid keys of both modalities."""
    m = attn_module()
    q, k1, k2 = torch.randn(1, E, 4, 4), torch.randn(1, E, 4, 4), torch.randn(1, E, 4, 4)
    v1 = torch.rand(1, 1, 4, 4) > 0.3
    v2 = torch.rand(1, 1, 4, 4) > 0.3
    out, _, _ = m(q, [k1, k2], [v1, v2])
    toks = lambda x: x.flatten(2)[0].T                                 # noqa: E731  (16, E)
    kv = torch.cat([toks(k1) + m.modality_embedding[0], toks(k2) + m.modality_embedding[1]])
    valid = torch.cat([v1.flatten(), v2.flatten()])
    Q, K, V = m.q(toks(q)), m.k(kv), m.v(kv)
    d = E // 2
    ref = torch.zeros(16, E)
    for i in range(16):
        heads = []
        for hh in range(2):
            sl = slice(hh * d, (hh + 1) * d)
            s = Q[i, sl] @ K[:, sl].T / math.sqrt(d) + m.bias_table[hh, relative_position_index(4)[i]].repeat(2)
            s[~valid] = -float("inf")
            heads.append(torch.softmax(s, 0) @ V[:, sl])
        ref[i] = m.o(torch.cat(heads))
    assert torch.allclose(out[0].flatten(1).T, ref, atol=1e-5)


def test_invalid_keys_are_ignored() -> None:
    m = attn_module()
    valid = [torch.rand(1, 1, H, W) > 0.4, torch.rand(1, 1, H, W) > 0.4]
    a = m(maps(), [maps(seed=1), maps(seed=2)], valid)[0]
    k1 = maps(seed=1).clone()
    k1[~valid[0].expand_as(k1)] = 1e3                                # garbage only where invalid
    b = m(maps(), [k1, maps(seed=2)], valid)[0]
    assert torch.allclose(a, b, atol=1e-5)


def test_fully_masked_windows_are_zero_not_nan() -> None:
    m = attn_module()
    valid = [torch.ones(1, 1, H, W, dtype=torch.bool), torch.ones(1, 1, H, W, dtype=torch.bool)]
    for v in valid:
        v[..., :4, :4] = False                                        # first window: no valid key at all
    out, attn, cov = m(maps(), [maps(seed=1), maps(seed=2)], valid, return_attention=True)
    assert torch.isfinite(out).all() and out[..., :4, :4].abs().max() == 0
    assert not cov[..., :4, :4].any() and cov[..., 4:, :].all()
    assert attn[0].abs().max() == 0                                   # no attention weight in that window
    none = [torch.zeros(1, 1, H, W, dtype=torch.bool)] * 2
    out2, _, cov2 = m(maps(), [maps(seed=1), maps(seed=2)], none)
    assert out2.abs().max() == 0 and not cov2.any()


def test_locality_windows_do_not_interact() -> None:
    m = attn_module()
    ones = [torch.ones(1, 1, H, W, dtype=torch.bool)] * 2
    k1 = maps(seed=1)
    a = m(maps(), [k1, maps(seed=2)], ones)[0]
    k1b = k1.clone()
    k1b[..., :4, :4] += 5.0
    b = m(maps(), [k1b, maps(seed=2)], ones)[0]
    assert not torch.allclose(a[..., :4, :4], b[..., :4, :4])
    assert torch.allclose(a[..., :, 4:], b[..., :, 4:]) and torch.allclose(a[..., 4:, :], b[..., 4:, :])


def test_padding_for_non_divisible_maps() -> None:
    m = attn_module()
    q = torch.randn(1, E, 6, 7)
    ones = [torch.ones(1, 1, 6, 7, dtype=torch.bool)] * 2
    out, _, cov = m(q, [torch.randn(1, E, 6, 7), torch.randn(1, E, 6, 7)], ones)
    assert out.shape == (1, E, 6, 7) and torch.isfinite(out).all() and cov.all()


def fusion(layers=1):
    torch.manual_seed(2)
    return AttentionFusion({"lidar": 12, "rgb": 8, "depth": 8}, embed=E, out_channels=10, heads=2, layers=layers, window=w)


def fusion_inputs(valid_frac=0.6, seed=0):
    g = torch.Generator().manual_seed(seed)
    feats = {"lidar": torch.randn(1, 12, H, W, generator=g), "rgb": torch.randn(1, 8, H, W, generator=g),
             "depth": torch.randn(1, 8, H, W, generator=g)}
    cam = (torch.rand(1, 1, H, W, generator=g) < valid_frac).float()
    return feats, {"lidar": torch.ones(1, 1, H, W), "rgb": cam, "depth": cam}


def test_fusion_shapes_layers_and_extraction() -> None:
    for layers in (1, 2):
        f = fusion(layers).eval()
        f.store_attention = True
        feats, masks = fusion_inputs()
        y = f(feats, masks)
        assert y.shape == (1, 10, H, W) and torch.isfinite(y).all()
        assert len(f.last["attention"]) == layers and f.last["before"].shape == (1, E, H, W)
    with pytest.raises(ValueError):
        AttentionFusion({"rgb": 8, "depth": 8})
    with pytest.raises(ValueError):
        AttentionFusion({"lidar": 8})


def test_no_valid_camera_falls_back_to_lidar_pathway() -> None:
    """Without valid camera cells the attention adds exactly 0: only the LiDAR residual + FFN remain."""
    f = fusion().eval()
    f.store_attention = True
    feats, masks = fusion_inputs(valid_frac=0.0)
    garbage = dict(feats, rgb=feats["rgb"] * 100, depth=-feats["depth"])
    with torch.no_grad():
        a, b = f(feats, masks), f(garbage, masks)
    assert torch.allclose(a, b) and not f.last["covered"].any()
    blk = f.blocks[0]
    x = f.last["before"]
    expected = x + blk.ffn(blk.norm_ffn(x))
    assert torch.allclose(f.last["after"], expected, atol=1e-6)


def test_gradients_and_numerical_stability() -> None:
    f = fusion().train()
    feats, masks = fusion_inputs()
    feats = {k: v.requires_grad_() for k, v in feats.items()}
    f(feats, masks).square().mean().backward()
    for name in ("blocks.0.attn.q.weight", "blocks.0.attn.k.weight", "blocks.0.attn.bias_table", "blocks.0.attn.modality_embedding"):
        g = dict(f.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    assert feats["rgb"].grad.abs().sum() > 0 and feats["lidar"].grad.abs().sum() > 0
    big = {k: v.detach() * 1e4 for k, v in feats.items()}
    assert torch.isfinite(f.eval()(big, masks)).all()


def test_deterministic_inference() -> None:
    f = fusion().eval()
    feats, masks = fusion_inputs()
    with torch.no_grad():
        assert torch.equal(f(feats, masks), f(feats, masks))


@pytest.mark.cuda
def test_memory_usage_128x128() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(0)
    f = AttentionFusion({"lidar": 192, "rgb": 32, "depth": 32}, embed=32, out_channels=64, heads=2, layers=1, window=4).to(dev)
    feats = {"lidar": torch.randn(1, 192, 128, 128, device=dev), "rgb": torch.randn(1, 32, 128, 128, device=dev),
             "depth": torch.randn(1, 32, 128, 128, device=dev)}
    masks = {m: torch.ones(1, 1, 128, 128, device=dev) for m in feats}
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    f(feats, masks).mean().backward()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    assert peak < 150, f"attention fusion fwd+bwd used {peak:.1f} MB"
