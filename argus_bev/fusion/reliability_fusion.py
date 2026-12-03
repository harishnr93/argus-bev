"""Reliability-guided local cross-modal attention fusion (Phase 7).

A small reliability network estimates, for every BEV cell c and modality m in {LiDAR, RGB, depth},
a logit rho_m(c) from observation-quality cues and the modality's own embedding:

    LiDAR cues: log(1 + points in cell) / 5, occupied pillars / 4
    RGB cues:   mean luminance, mean local contrast (5x5 std) of the lifted pixels, log(1 + samples) / 5
    depth cues: log(1 + samples) / 5, mean stereo confidence, relative depth spread in the cell,
                mean local depth roughness |Z - mean_3x3(Z)| / Z of the lifted pixels

Weights are a softmax over the modalities that are valid in that cell (presence and observation):

    w_m(c) = mu_m(c) exp(rho_m(c)) / sum_m' mu_m'(c) exp(rho_m'(c)),   w = 0 for invalid modalities

They guide the Phase 6 window attention in two ways:
  * key bias: the score of a camera key j of modality m gets + log w_m(j), so keys from cells where
    that modality is judged more reliable receive more attention (relative to other keys);
  * gate: the attention output of query i is scaled by g_i = sum_j a_ij w_m(j) in [0, 1] - the
    expected camera share at the attended keys - so the camera update shrinks when the cameras are
    judged unreliable relative to LiDAR. The LiDAR residual path x is never scaled:
        x <- x + g * o,    x <- x + FFN(LN(x))
With no valid camera key, o = 0 and g = 0: exactly the LiDAR pathway.

Optional regulariser (``entropy_weight`` lambda > 0): L_aux = -lambda * mean_c H(w(c)) over cells
with >= 2 valid modalities, which discourages collapse onto a single modality.

The reliability weights are an internal estimate. They are evaluated against independent quality
measures (known corruptions, stereo-vs-LiDAR depth error), never assumed from attention weights.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn

from argus_bev.fusion.attention_fusion import AttentionFusion

CUE_CHANNELS = {"lidar": 2, "rgb": 3, "depth": 4, "thermal": 3}   # thermal: mean intensity, mean contrast, log(1+n)/5


def masked_softmax(logits: Tensor, valid: Tensor, dim: int = 1) -> tuple[Tensor, Tensor]:
    """Softmax of ``logits`` over the valid entries along ``dim``.

    Returns (weights, log_weights): weights sum to 1 over valid entries, are exactly 0 for invalid
    ones, and are all 0 (not NaN) where no entry is valid; log_weights are 0 at invalid entries.
    """
    valid = valid.bool()
    any_valid = valid.any(dim, keepdim=True)
    x = logits.masked_fill(~valid, float("-inf"))
    x = torch.where(any_valid, x, torch.zeros_like(x))
    logw = torch.log_softmax(x, dim=dim)
    w = logw.exp() * valid.to(logits.dtype)
    return w, logw.masked_fill(~valid, 0.0)


class ReliabilityNet(nn.Module):
    """Per-modality conv net: [embedding, cues, mask] -> one logit per cell. Output layer starts at 0
    (uniform weights over the valid modalities at initialisation)."""

    def __init__(self, embed: int, modalities: list[str], hidden: int = 16) -> None:
        super().__init__()
        self.modalities = modalities
        self.nets = nn.ModuleDict()
        for m in modalities:
            last = nn.Conv2d(hidden, 1, 1)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            self.nets[m] = nn.Sequential(nn.Conv2d(embed + CUE_CHANNELS[m] + 1, hidden, 3, padding=1), nn.GELU(), last)

    def forward(self, emb: Mapping[str, Tensor], cues: Mapping[str, Tensor], valid: Mapping[str, Tensor]) -> Tensor:
        return torch.cat([self.nets[m](torch.cat([emb[m], cues[m], valid[m].to(emb[m].dtype)], 1)) for m in self.modalities], 1)


class ReliabilityAttentionFusion(AttentionFusion):
    def __init__(self, in_channels: Mapping[str, int], embed: int = 32, out_channels: int = 64, heads: int = 2,
                 layers: int = 1, window: int = 4, ffn_ratio: int = 2, relative_position: bool = True,
                 modality_embedding: bool = True, hidden: int = 16, entropy_weight: float = 0.0,
                 key_bias: bool = True, gate: bool = True) -> None:
        super().__init__(in_channels, embed, out_channels, heads, layers, window, ffn_ratio, relative_position, modality_embedding)
        self.reliability = ReliabilityNet(embed, self.modalities, hidden)
        self.entropy_weight, self.key_bias, self.gate = float(entropy_weight), bool(key_bias), bool(gate)
        self.aux_loss: Tensor | None = None

    def weights(self, e: Mapping[str, Tensor], cues: Mapping[str, Tensor], valid: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        logits = self.reliability(e, cues, valid)
        vstack = torch.cat([valid[m] for m in self.modalities], 1)
        w, logw = masked_softmax(logits, vstack)
        return logits, w, logw

    def forward(self, feats: Mapping[str, Tensor], masks: Mapping[str, Tensor], cues: Mapping[str, Tensor] | None = None,
                cell_valid: Mapping[str, Tensor] | None = None) -> Tensor:
        e = self.embeddings(feats, masks)
        if cues is None:
            cues = {m: e[m].new_zeros(e[m].shape[0], CUE_CHANNELS[m], *e[m].shape[-2:]) for m in self.modalities}
        valid = {m: (cell_valid[m] if cell_valid is not None and m in cell_valid else masks[m]) > 0.5 for m in self.modalities}
        valid = {m: v & (masks[m] > 0.5) for m, v in valid.items()}        # presence always applies
        logits, w, logw = self.weights(e, cues, valid)
        idx = {m: k for k, m in enumerate(self.modalities)}
        kv = [e[m] for m in self.kv_modalities]
        kv_valid = [valid[m] for m in self.kv_modalities]
        lw = [logw[:, idx[m]:idx[m] + 1] for m in self.kv_modalities] if self.key_bias else None
        gt = [w[:, idx[m]:idx[m] + 1] for m in self.kv_modalities] if self.gate else None
        x, before, maps, covered = e["lidar"], e["lidar"], [], None
        for blk in self.blocks:
            x, attn, covered = blk(x, kv, kv_valid, self.store_attention, lw, gt)
            maps.append(attn)
        self.aux_loss = None
        if self.training and self.entropy_weight > 0:
            many = torch.stack([valid[m] for m in self.modalities], 0).sum(0) >= 2          # (B, 1, H, W)
            ent = -(w * logw).sum(1, keepdim=True)
            self.aux_loss = -self.entropy_weight * (ent[many].mean() if many.any() else ent.sum() * 0)
        if self.store_attention:
            gate_map = self.blocks[0].attn.last_gate if self.gate else None
            self.last = {"attention": maps, "before": before.detach(), "after": x.detach(), "covered": covered.detach(),
                         "kv_modalities": self.kv_modalities, "window": self.window, "hw": tuple(x.shape[-2:]),
                         "logits": logits.detach(), "weights": w.detach(), "valid": {m: v.detach() for m, v in valid.items()},
                         "gate": None if gate_map is None else gate_map.detach(), "modalities": self.modalities,
                         "cues": {m: c.detach() for m, c in cues.items()}}
        return self.out(x)
