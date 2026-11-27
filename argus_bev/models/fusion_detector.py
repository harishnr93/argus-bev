"""LiDAR + RGB + stereo-depth BEV fusion detector (Phase 5 baselines).

    LiDAR:  pillars -> PillarFeatureNet -> scatter -> BEVBackbone                      (192 ch, head grid)
    RGB:    cached frozen ResNet-18 layer2 (128 ch, stride 8) -> 1x1 proj (E) -> lift -> 3x3 conv (E)
    Depth:  stereo depth/valid/confidence -> DepthEncoder (32 ch, stride 8) -> 1x1 proj (E) -> lift,
            + 4 geometric channels [log(1+n), mean z, max z, mean conf] -> 3x3 conv (E)
    Fusion: ConcatFusion or FixedWeightFusion over the present modalities -> F ch -> CenterHead

All camera features are lifted with the same pixels (sub-grid of the network image with valid
stereo depth) into the same BEV grid as the LiDAR backbone output (bev.grid). LiDAR submodules use
the PillarDetector names (pfn, backbone), so a Phase 4 checkpoint initialises them directly.

Presence masks: ``batch["presence"]`` (B, 3) for (lidar, rgb, depth). A modality with presence 0
contributes zero embeddings and a zero mask; camera cells with no lifted sample are masked too.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor, nn

from argus_bev.bev.feature_aggregation import aggregate_points
from argus_bev.bev.grid import fusion_grids
from argus_bev.bev.image_to_bev import depth_statistics_bev, features_to_bev, lift_valid_pixels
from argus_bev.fusion.concat_fusion import ConcatFusion, conv3, projection
from argus_bev.fusion.attention_fusion import AttentionFusion
from argus_bev.fusion.fixed_weight_fusion import FixedWeightFusion
from argus_bev.models.encoders.depth import DepthEncoder, encode_depth_input
from argus_bev.models.heads.center_head import CenterHead
from argus_bev.models.lidar.bev_backbone import BEVBackbone
from argus_bev.models.lidar.pillar_encoder import PillarFeatureNet, scatter_to_bev

MODALITY_INDEX = {"lidar": 0, "rgb": 1, "depth": 2}
RGB_IN_CHANNELS = 128          # ResNet-18 layer2


class FusionDetector(nn.Module):
    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        det, m, fz = cfg["detection"], cfg["model"], cfg["fusion"]
        bb = m["backbone"]
        grids = fusion_grids(det, int(bb["strides"][0]))
        self.pillar_grid, self.head_grid = grids.pillar, grids.bev
        self.modalities = list(fz["modalities"])
        if not set(self.modalities) <= set(MODALITY_INDEX):
            raise ValueError(f"unknown modalities {self.modalities}")
        E, Fo = int(fz["embed_channels"]), int(fz["out_channels"])
        self.pixel_step, self.reduce = int(fz["pixel_step"]), str(fz["reduce"])
        self.min_depth = float(fz.get("min_depth", 2.0))
        self.num_classes = len(det["classes"])
        self.pfn = PillarFeatureNet(self.pillar_grid, int(m["pillar_channels"]))
        self.backbone = BEVBackbone(int(m["pillar_channels"]), bb["layers"], bb["strides"], bb["channels"], bb["up_channels"])
        in_ch: dict[str, int] = {}
        if "lidar" in self.modalities:
            in_ch["lidar"] = self.backbone.out_channels
        if "rgb" in self.modalities:
            self.rgb_reduce = projection(RGB_IN_CHANNELS, E)
            self.rgb_bev = conv3(E, E)
            in_ch["rgb"] = E
        if "depth" in self.modalities:
            self.depth_encoder = DepthEncoder(channels=fz.get("depth_channels", (16, 32, 32)))
            self.depth_reduce = projection(self.depth_encoder.out_channels, E)
            self.depth_bev = conv3(E + 4, E)
            in_ch["depth"] = E
        if fz["type"] == "concat":
            self.fusion = ConcatFusion(in_ch, E, Fo)
        elif fz["type"] == "fixed_weight":
            self.fusion = FixedWeightFusion(in_ch, {k: fz["weights"][k] for k in in_ch}, E, Fo)
        elif fz["type"] == "attention":
            a = fz.get("attention", {})
            self.fusion = AttentionFusion(in_ch, E, Fo, heads=int(a.get("heads", 2)), layers=int(a.get("layers", 1)),
                                          window=int(a.get("window", 4)), ffn_ratio=int(a.get("ffn_ratio", 2)),
                                          relative_position=bool(a.get("relative_position", True)),
                                          modality_embedding=bool(a.get("modality_embedding", True)))
        else:
            raise ValueError(f"fusion.type must be concat|fixed_weight|attention, got {fz['type']!r}")
        self.head = CenterHead(Fo, self.num_classes, int(m["head_channels"]))

    # ------------------------------------------------------------------ per-modality BEV maps
    def lidar_bev(self, batch: Mapping[str, Any]) -> Tensor:
        feats = self.pfn(batch["voxels"], batch["num_points"], batch["coords"])
        canvas = scatter_to_bev(feats, batch["coords"], batch["batch_index"], int(batch["batch_size"]), self.pillar_grid)
        return self.backbone(canvas)

    def camera_bev(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """Lifted RGB / depth BEV maps (B, E, H, W), observation counts and masks (B, 1, H, W)."""
        B = int(batch["batch_size"])
        H, W = self.head_grid.shape_hw
        dev = batch["presence"].device
        out: dict[str, list[Tensor]] = {k: [] for k in ("rgb", "depth", "count", "mask", "stats")}
        need_rgb, need_depth = "rgb" in self.modalities, "depth" in self.modalities
        rgb_maps = self.rgb_reduce(batch["rgb_feat"].float()) if need_rgb else None
        if need_depth:
            valid = batch["valid"]
            dmap = self.depth_reduce(self.depth_encoder(encode_depth_input(batch["depth"].float(), valid, batch["confidence"].float(), self.min_depth)))
        image_hw = tuple(batch["depth"].shape[-2:])
        for b in range(B):
            cam_present = bool(batch["presence"][b, MODALITY_INDEX["rgb"]] > 0) or bool(batch["presence"][b, MODALITY_INDEX["depth"]] > 0)
            pts = lift_valid_pixels(batch["depth"][b].float(), batch["valid"][b], batch["confidence"][b].float(),
                                    batch["P"][b], batch["T_lidar_from_rect"][b], self.pixel_step) if cam_present else None
            if need_rgb:
                agg = features_to_bev(pts, rgb_maps[b], image_hw, self.head_grid, self.reduce) if pts is not None else None
                out["rgb"].append(agg.features if agg else rgb_maps.new_zeros(rgb_maps.shape[1], H, W))
            if need_depth:
                agg = features_to_bev(pts, dmap[b], image_hw, self.head_grid, self.reduce) if pts is not None else None
                stats = depth_statistics_bev(pts, self.head_grid)[0] if pts is not None else dmap.new_zeros(4, H, W)
                out["depth"].append(agg.features if agg else dmap.new_zeros(dmap.shape[1], H, W))
                out["stats"].append(stats)
            if pts is not None:
                cnt = aggregate_points(pts.xyz, pts.xyz.new_zeros(pts.xyz.shape[0], 1), self.head_grid).count
            else:
                cnt = torch.zeros(H, W, device=dev)
            out["count"].append(cnt[None])
            out["mask"].append((cnt > 0).float()[None])
        res = {k: torch.stack(v) for k, v in out.items() if v}
        if need_rgb:
            res["rgb"] = self.rgb_bev(res["rgb"])
        if need_depth:
            res["depth"] = self.depth_bev(torch.cat([res["depth"], res["stats"]], dim=1))
        return res

    def bev_maps(self, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """All per-modality BEV inputs to the fusion module and their masks (used by forward and plots)."""
        B = int(batch["batch_size"])
        H, W = self.head_grid.shape_hw
        pres = batch["presence"].float()
        feats, masks = {}, {}
        if "lidar" in self.modalities:
            feats["lidar"] = self.lidar_bev(batch)
            masks["lidar"] = pres[:, 0].view(B, 1, 1, 1).expand(B, 1, H, W)
        if "rgb" in self.modalities or "depth" in self.modalities:
            cam = self.camera_bev(batch)
            for m in ("rgb", "depth"):
                if m in self.modalities:
                    feats[m] = cam[m]
                    masks[m] = cam["mask"] * pres[:, MODALITY_INDEX[m]].view(B, 1, 1, 1)
            feats["_count"] = cam["count"]
        return {"feats": feats, "masks": masks}

    def forward(self, batch: Mapping[str, Any], return_bev: bool = False) -> dict[str, Any]:
        maps = self.bev_maps(batch)
        feats = {k: v for k, v in maps["feats"].items() if not k.startswith("_")}
        fused = self.fusion(feats, maps["masks"])
        out: dict[str, Any] = self.head(fused)
        if return_bev:
            out["bev"] = {**maps, "fused": fused}
        return out
