import math

import pytest
import torch
import torch.nn.functional as F

from argus_bev.ops.windows import WindowCrossAttention, pad_to_multiple, window_partition, window_reverse


def test_partition_reverse_roundtrip() -> None:
    x = torch.randn(2, 5, 16, 24)
    tok = window_partition(x, 8)
    assert tok.shape == (2 * 2 * 3, 64, 5)
    assert torch.equal(window_reverse(tok, 8, 2, 16, 24), x)


def test_partition_groups_spatial_window() -> None:
    x = torch.arange(16.0).view(1, 1, 4, 4)
    tok = window_partition(x, 2)
    assert tok[0, :, 0].tolist() == [0.0, 1.0, 4.0, 5.0]     # top-left 2x2 window, row-major
    assert tok[1, :, 0].tolist() == [2.0, 3.0, 6.0, 7.0]     # top-right window


def test_partition_requires_divisible() -> None:
    with pytest.raises(ValueError, match="pad_to_multiple"):
        window_partition(torch.zeros(1, 1, 10, 8), 4)


def test_pad_to_multiple() -> None:
    x, (ph, pw) = pad_to_multiple(torch.ones(1, 2, 10, 13), 8)
    assert x.shape == (1, 2, 16, 16) and (ph, pw) == (6, 3)
    assert x[..., 10:, :].abs().sum() == 0 and x[..., :, 13:].abs().sum() == 0


def _attn(window: int, channels: int = 8, heads: int = 2) -> WindowCrossAttention:
    torch.manual_seed(0)
    return WindowCrossAttention(channels, heads, window).eval()


def test_single_window_equals_global_attention() -> None:
    """With one window covering the grid, the op must equal plain multi-head attention."""
    m = _attn(window=4)
    q_map, c_map = torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 4)
    out = m(q_map, c_map)
    q_tok = q_map.flatten(2).transpose(1, 2)
    c_tok = c_map.flatten(2).transpose(1, 2)
    q = m.q(q_tok).view(1, 16, 2, 4).transpose(1, 2)
    k, v = m.kv(c_tok).view(1, 16, 2, 2, 4).permute(2, 0, 3, 1, 4)
    w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(4), dim=-1)
    ref = m.proj((w @ v).transpose(1, 2).reshape(1, 16, 8)).transpose(1, 2).view(1, 8, 4, 4)
    assert torch.allclose(out, ref, atol=1e-5)


def test_windows_do_not_interact() -> None:
    m = _attn(window=4)
    q_map, c_map = torch.randn(1, 8, 8, 8), torch.randn(1, 8, 8, 8)
    base = m(q_map, c_map)
    c2 = c_map.clone()
    c2[..., :4, :4] += 10.0                      # perturb only the top-left window's context
    out = m(q_map, c2)
    assert not torch.allclose(out[..., :4, :4], base[..., :4, :4])
    assert torch.allclose(out[..., 4:, :], base[..., 4:, :]) and torch.allclose(out[..., :4, 4:], base[..., :4, 4:])


def test_invalid_keys_are_ignored() -> None:
    m = _attn(window=4)
    q_map, c_map = torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 4)
    valid = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    valid[..., 2:, :] = False
    base = m(q_map, c_map, valid)
    c2 = c_map.clone()
    c2[..., 2:, :] = 1e3                         # garbage in invalid cells must not matter
    assert torch.allclose(m(q_map, c2, valid), base, atol=1e-5)


def test_fully_invalid_window_gives_zero_not_nan() -> None:
    m = _attn(window=4)
    valid = torch.ones(1, 1, 8, 8, dtype=torch.bool)
    valid[..., :4, :4] = False
    out = m(torch.randn(1, 8, 8, 8), torch.randn(1, 8, 8, 8), valid)
    assert torch.isfinite(out).all()
    assert out[..., :4, :4].abs().max() == 0


def test_padding_is_not_attended() -> None:
    """A 6x6 map in 4x4 windows: padded cells must behave like invalid keys."""
    m = _attn(window=4)
    q_map, c_map = torch.randn(1, 8, 6, 6), torch.randn(1, 8, 6, 6)
    out = m(q_map, c_map)
    assert out.shape == (1, 8, 6, 6) and torch.isfinite(out).all()
    # bottom-right window has 2x2 real cells; equals attention over just those 4 keys
    sub = m(q_map[..., 4:, 4:], c_map[..., 4:, 4:])
    assert torch.allclose(out[..., 4:, 4:], sub, atol=1e-5)


def test_gradients_flow() -> None:
    m = _attn(window=4).train()
    q = torch.randn(1, 8, 8, 8, requires_grad=True)
    m(q, torch.randn(1, 8, 8, 8)).sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_input_validation() -> None:
    m = _attn(window=4)
    with pytest.raises(ValueError, match="spatial"):
        m(torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 8))
    with pytest.raises(ValueError, match="key_valid"):
        m(torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 4), torch.ones(1, 1, 4, 4))
    with pytest.raises(ValueError, match="divisible"):
        WindowCrossAttention(10, 3, 4)


def test_sdpa_bool_mask_semantics() -> None:
    """Guard the PyTorch convention the op relies on: True = attend."""
    q = k = v = torch.randn(1, 1, 2, 4)
    mask = torch.tensor([[[[True, False], [True, False]]]])
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(out, v[:, :, :1].expand_as(out), atol=1e-6)
