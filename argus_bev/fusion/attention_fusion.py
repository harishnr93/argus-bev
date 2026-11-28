"""Geometry-aware local cross-modal attention fusion (Phase 6).

LiDAR BEV embeddings are the queries; RGB and depth BEV embeddings are the keys/values. Attention
is restricted to non-overlapping w x w BEV windows (no global attention), uses a learned
relative-position bias over the in-window offset, adds a learned modality embedding to every key,
and masks camera cells without a valid observation. A residual LiDAR pathway carries the queries
through unchanged wherever no camera key is valid.

Per layer l (pre-norm transformer block, tokens = BEV cells, dimension E, h heads, d = E / h):

    q_i = LN_q(x_i) W_Q,     k_j = (LN_kv(c_j) + m_{mod(j)}) W_K,     v_j = (LN_kv(c_j) + m_{mod(j)}) W_V
    s_ij = q_i . k_j / sqrt(d) + B_h[Delta(i, j)]                (i, j in the same window, j valid)
    a_ij = softmax_j(s_ij),   o_i = W_O sum_j a_ij v_j,   o_i = 0 if the window has no valid key
    x <- x + o,   x <- x + FFN(LN(x))                            (FFN: E -> 2E -> E, GELU)

Output: two 3x3 conv-BN-ReLU layers E -> F -> F (same output width as the concat / fixed-weight
baselines, so the same detection head is used).

Cost per layer for N cells, window w (T = w^2 queries per window) and M key modalities:
attention scores N * M * T * h (vs N^2 * M * h for global attention).
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from argus_bev.fusion.concat_fusion import conv3, projection
from argus_bev.ops.windows import pad_to_multiple, window_partition, window_reverse


def relative_position_index(window: int) -> Tensor:
    """(T, T) index into a (2w-1)^2 bias table for query cell i and key cell j of one window."""
    ys, xs = torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")
    coords = torch.stack([ys.reshape(-1), xs.reshape(-1)])                    # (2, T)
    rel = coords[:, :, None] - coords[:, None, :] + (window - 1)              # (2, T, T) in [0, 2w-2]
    return rel[0] * (2 * window - 1) + rel[1]


class CrossModalWindowAttention(nn.Module):
    """Multi-head attention of query windows over the key windows of several modalities."""

    def __init__(self, dim: int, heads: int, window: int, num_kv_modalities: int,
                 relative_position: bool = True, modality_embedding: bool = True) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim, self.heads, self.window, self.M = dim, heads, window, num_kv_modalities
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        T = window * window
        self.relative_position = relative_position
        if relative_position:
            self.bias_table = nn.Parameter(torch.zeros(heads, (2 * window - 1) ** 2))
            nn.init.trunc_normal_(self.bias_table, std=0.02)
            self.register_buffer("rel_index", relative_position_index(window), persistent=False)
        self.modality_embedding = nn.Parameter(torch.zeros(num_kv_modalities, dim)) if modality_embedding else None
        if modality_embedding:
            nn.init.trunc_normal_(self.modality_embedding, std=0.02)
        self.T = T

    def forward(self, q_map: Tensor, kv_maps: list[Tensor], kv_valid: list[Tensor],
                return_attention: bool = False, kv_log_weight: list[Tensor] | None = None,
                kv_gate: list[Tensor] | None = None) -> tuple[Tensor, Tensor | None, Tensor]:
        """q_map (B, E, H, W); kv_maps[m] (B, E, H, W); kv_valid[m] (B, 1, H, W) bool.

        Optional reliability guidance (Phase 7): ``kv_log_weight[m]`` (B, 1, H, W) is added to the
        score of every key of modality m (log reliability weight), and ``kv_gate[m]`` (B, 1, H, W) in
        [0, 1] scales the output of query i by g_i = sum_j a_ij gate_j (head average); the gate map is
        stored in ``self.last_gate`` (B, 1, H, W).

        Returns the attention output (B, E, H, W), optionally the weights (Nw, h, T, M*T), and a
        (B, 1, H, W) mask of cells whose window had at least one valid key.
        """
        if len(kv_maps) != self.M or len(kv_valid) != self.M:
            raise ValueError(f"expected {self.M} key modalities, got {len(kv_maps)} maps / {len(kv_valid)} masks")
        B, E, H, W = q_map.shape
        w = self.window
        qp, _ = pad_to_multiple(q_map, w)
        Hp, Wp = qp.shape[2:]
        q_tok = window_partition(qp, w)                                       # (Nw, T, E)
        k_tok, valid = [], []
        for m, (kv, ok) in enumerate(zip(kv_maps, kv_valid)):
            t = window_partition(pad_to_multiple(kv, w)[0], w)
            if self.modality_embedding is not None:
                t = t + self.modality_embedding[m]
            k_tok.append(t)
            valid.append(window_partition(pad_to_multiple(ok.to(q_map.dtype), w)[0], w).squeeze(-1) > 0.5)
        kv_tok = torch.cat(k_tok, dim=1)                                      # (Nw, M*T, E)
        valid_t = torch.cat(valid, dim=1)                                     # (Nw, M*T)
        Nw, T, _ = q_tok.shape
        h, d = self.heads, E // self.heads
        q = self.q(q_tok).view(Nw, T, h, d).transpose(1, 2)                   # (Nw, h, T, d)
        k = self.k(kv_tok).view(Nw, self.M * T, h, d).transpose(1, 2)        # (Nw, h, MT, d)
        v = self.v(kv_tok).view(Nw, self.M * T, h, d).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / d ** 0.5                         # (Nw, h, T, MT)
        if self.relative_position:
            bias = self.bias_table[:, self.rel_index]                         # (h, T, T)
            scores = scores + bias.repeat(1, 1, self.M)[None]
        if kv_log_weight is not None:                                         # reliability bias per key
            lw = torch.cat([window_partition(pad_to_multiple(t, w)[0], w).squeeze(-1) for t in kv_log_weight], dim=1)
            scores = scores + lw.masked_fill(~valid_t, 0.0)[:, None, None, :]
        has_key = valid_t.any(dim=1)                                        # (Nw,)
        mask = valid_t[:, None, None, :] | ~has_key[:, None, None, None]     # unmask fully masked rows
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1) * has_key[:, None, None, None].to(scores.dtype)
        out = (attn @ v).transpose(1, 2).reshape(Nw, T, E)
        out = self.o(out) * has_key[:, None, None].to(out.dtype)              # exact zero where no valid key
        if kv_gate is not None:                                               # g_i = sum_j a_ij gate_j
            gt = torch.cat([window_partition(pad_to_multiple(t, w)[0], w).squeeze(-1) for t in kv_gate], dim=1)
            g = (attn.mean(1) * gt.masked_fill(~valid_t, 0.0)[:, None, :]).sum(-1)   # (Nw, T)
            out = out * g[..., None]
            self.last_gate = window_reverse(g[..., None], w, B, Hp, Wp)[:, :, :H, :W]
        out_map = window_reverse(out, w, B, Hp, Wp)[:, :, :H, :W]
        covered = window_reverse(has_key[:, None, None].expand(Nw, T, 1).to(q_map.dtype), w, B, Hp, Wp)[:, :, :H, :W] > 0.5
        return out_map, (attn if return_attention else None), covered


class _TokenLN(nn.Module):
    """LayerNorm over the channel dimension of a (B, C, H, W) map."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, window: int, num_kv: int, ffn_ratio: int = 2,
                 relative_position: bool = True, modality_embedding: bool = True) -> None:
        super().__init__()
        self.norm_q, self.norm_kv, self.norm_ffn = _TokenLN(dim), _TokenLN(dim), _TokenLN(dim)
        self.attn = CrossModalWindowAttention(dim, heads, window, num_kv, relative_position, modality_embedding)
        self.ffn = nn.Sequential(nn.Conv2d(dim, ffn_ratio * dim, 1), nn.GELU(), nn.Conv2d(ffn_ratio * dim, dim, 1))

    def forward(self, x: Tensor, kv: list[Tensor], valid: list[Tensor], return_attention: bool = False,
                kv_log_weight: list[Tensor] | None = None, kv_gate: list[Tensor] | None = None):
        a, attn, covered = self.attn(self.norm_q(x), [self.norm_kv(c) for c in kv], valid, return_attention,
                                     kv_log_weight, kv_gate)
        x = x + a
        x = x + self.ffn(self.norm_ffn(x))
        return x, attn, covered


class AttentionFusion(nn.Module):
    """Drop-in replacement for ConcatFusion / FixedWeightFusion (same inputs and output width)."""

    def __init__(self, in_channels: Mapping[str, int], embed: int = 32, out_channels: int = 64, heads: int = 2,
                 layers: int = 1, window: int = 4, ffn_ratio: int = 2, relative_position: bool = True,
                 modality_embedding: bool = True) -> None:
        super().__init__()
        if "lidar" not in in_channels:
            raise ValueError("attention fusion uses LiDAR tokens as queries: 'lidar' must be a modality")
        self.modalities = list(in_channels)
        self.kv_modalities = [m for m in self.modalities if m != "lidar"]
        if not self.kv_modalities:
            raise ValueError("attention fusion needs at least one camera modality for keys/values")
        self.proj = nn.ModuleDict({m: projection(c, embed) for m, c in in_channels.items()})
        self.blocks = nn.ModuleList(AttentionBlock(embed, heads, window, len(self.kv_modalities), ffn_ratio,
                                                   relative_position, modality_embedding) for _ in range(layers))
        self.out = nn.Sequential(conv3(embed, out_channels), conv3(out_channels, out_channels))
        self.embed, self.out_channels, self.window = embed, out_channels, window
        self.store_attention = False
        self.last: dict[str, object] = {}

    def embeddings(self, feats: Mapping[str, Tensor], masks: Mapping[str, Tensor]) -> dict[str, Tensor]:
        return {m: self.proj[m](feats[m]) * masks[m] for m in self.modalities}

    def forward(self, feats: Mapping[str, Tensor], masks: Mapping[str, Tensor]) -> Tensor:
        e = self.embeddings(feats, masks)
        x = e["lidar"]
        kv = [e[m] for m in self.kv_modalities]
        valid = [masks[m] > 0.5 for m in self.kv_modalities]
        maps, before = [], x
        covered = None
        for blk in self.blocks:
            x, attn, covered = blk(x, kv, valid, self.store_attention)
            maps.append(attn)
        if self.store_attention:
            self.last = {"attention": maps, "before": before.detach(), "after": x.detach(), "covered": covered.detach(),
                         "kv_modalities": self.kv_modalities, "window": self.window, "hw": tuple(x.shape[-2:])}
        return self.out(x)
