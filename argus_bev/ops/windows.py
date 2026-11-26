"""Non-overlapping window partitioning of BEV maps and windowed (cross-)attention.

Attention is restricted to ``w x w`` windows, so its cost is linear in the number of BEV cells:
for N cells and window size w, global attention needs O(N^2) scores, windowed attention
O(N * w^2). Cells outside the original grid (padding) or marked invalid by a validity mask are
excluded as keys; a query whose window has no valid key gets a zero output instead of NaN.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def pad_to_multiple(x: Tensor, window: int, value: float = 0.0) -> tuple[Tensor, tuple[int, int]]:
    """Pad a ``(B, C, H, W)`` map on the bottom/right so H and W are multiples of ``window``."""
    if x.ndim != 4:
        raise ValueError(f"expected (B, C, H, W), got {tuple(x.shape)}")
    pad_h = (-x.shape[2]) % window
    pad_w = (-x.shape[3]) % window
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), value=value)
    return x, (pad_h, pad_w)


def window_partition(x: Tensor, window: int) -> Tensor:
    """``(B, C, H, W)`` -> ``(B * nWh * nWw, window*window, C)``; H, W must be multiples of window."""
    B, C, H, W = x.shape
    if H % window or W % window:
        raise ValueError(f"H={H}, W={W} not divisible by window={window}; call pad_to_multiple first")
    x = x.view(B, C, H // window, window, W // window, window)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(-1, window * window, C)


def window_reverse(tokens: Tensor, window: int, batch: int, height: int, width: int) -> Tensor:
    """Inverse of :func:`window_partition`: ``(B*nW, window*window, C)`` -> ``(B, C, H, W)``."""
    C = tokens.shape[-1]
    x = tokens.view(batch, height // window, width // window, window, window, C)
    return x.permute(0, 5, 1, 3, 2, 4).reshape(batch, C, height, width)


class WindowCrossAttention(nn.Module):
    """Multi-head attention inside non-overlapping BEV windows.

    Queries come from ``query_map``; keys/values from ``context_map`` (pass the same tensor for
    self-attention). ``key_valid`` (B, 1, H, W) bool marks context cells that may be attended to
    (e.g. camera field of view, LiDAR occupancy). Uses ``F.scaled_dot_product_attention``.
    """

    def __init__(self, channels: int, num_heads: int, window: int, context_channels: int | None = None) -> None:
        super().__init__()
        if channels % num_heads:
            raise ValueError(f"channels={channels} not divisible by num_heads={num_heads}")
        self.channels, self.num_heads, self.window = channels, num_heads, window
        ctx = context_channels or channels
        self.q = nn.Linear(channels, channels)
        self.kv = nn.Linear(ctx, 2 * channels)
        self.proj = nn.Linear(channels, channels)

    def forward(self, query_map: Tensor, context_map: Tensor, key_valid: Tensor | None = None) -> Tensor:
        if query_map.shape[0] != context_map.shape[0] or query_map.shape[2:] != context_map.shape[2:]:
            raise ValueError(f"query {tuple(query_map.shape)} and context {tuple(context_map.shape)} "
                             "must share batch and spatial size (align to the BEV grid first)")
        B, _, H, W = query_map.shape
        w = self.window
        if key_valid is None:
            key_valid = torch.ones(B, 1, H, W, dtype=torch.bool, device=query_map.device)
        elif key_valid.shape != (B, 1, H, W) or key_valid.dtype != torch.bool:
            raise ValueError(f"key_valid must be bool (B, 1, H, W), got {key_valid.dtype} {tuple(key_valid.shape)}")

        qm, _ = pad_to_multiple(query_map, w)
        cm, _ = pad_to_multiple(context_map, w)
        vm, _ = pad_to_multiple(key_valid.to(torch.uint8), w)  # padded cells -> invalid
        Hp, Wp = qm.shape[2:]

        q_tok = window_partition(qm, w)                       # (Nw, T, C)
        c_tok = window_partition(cm, w)                       # (Nw, T, Cc)
        valid = window_partition(vm, w).squeeze(-1).bool()    # (Nw, T)

        Nw, T, C = q_tok.shape
        h, d = self.num_heads, C // self.num_heads
        q = self.q(q_tok).view(Nw, T, h, d).transpose(1, 2)
        k, v = self.kv(c_tok).view(Nw, T, 2, h, d).permute(2, 0, 3, 1, 4)

        has_key = valid.any(dim=1)                            # windows with >= 1 valid key
        # SDPA returns NaN for rows where every key is masked; unmask those rows, zero them after.
        mask = (valid | ~has_key[:, None])[:, None, None, :]  # (Nw, 1, 1, T) broadcast over heads/queries
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(Nw, T, C)
        out = self.proj(out) * has_key[:, None, None].to(out.dtype)
        return window_reverse(out, w, B, Hp, Wp)[:, :, :H, :W]
