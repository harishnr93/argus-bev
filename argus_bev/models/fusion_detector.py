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
from argus_bev.bev.image_to_bev import depth_statistics_bev, features_to_bev, lift_valid_pixels, sample_map_nearest
from argus_bev.fusion.concat_fusion import ConcatFusion, conv3, projection
from argus_bev.fusion.attention_fusion import AttentionFusion
from argus_bev.fusion.fixed_weight_fusion import FixedWeightFusion
from argus_bev.fusion.reliability_fusion import ReliabilityAttentionFusion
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
        elif fz["type"] == "reliability_attention":
            a, r = fz.get("attention", {}), fz.get("reliability", {})
            self.fusion = ReliabilityAttentionFusion(
                in_ch, E, Fo, heads=int(a.get("heads", 2)), layers=int(a.get("layers", 1)), window=int(a.get("window", 4)),
                ffn_ratio=int(a.get("ffn_ratio", 2)), relative_position=bool(a.get("relative_position", True)),
                modality_embedding=bool(a.get("modality_embedding", True)), hidden=int(r.get("hidden", 16)),
                entropy_weight=float(r.get("entropy_weight", 0.0)), key_bias=bool(r.get("key_bias", True)),
                gate=bool(r.get("gate", True)))
        else:
            raise ValueError(f"fusion.type must be concat|fixed_weight|attention|reliability_attention, got {fz['type']!r}")
        self.needs_cues = fz["type"] == "reliability_attention"
        self.online_rgb = bool(fz.get("online_rgb", False)) and "rgb" in self.modalities
        self._rgb_encoder: list[nn.Module] = []          # frozen ResNet-18, kept out of state_dict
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
        rgb_maps = self.rgb_reduce(self.rgb_features(batch)) if need_rgb else None
        cue_maps = self.image_cue_maps(batch) if self.needs_cues else None
        for k in ("rgb_cues", "depth_cues"):
            out[k] = []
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
            if cue_maps is not None:
                rc, dc = self.camera_cues(pts, cue_maps, b, cnt)
                out["rgb_cues"].append(rc)
                out["depth_cues"].append(dc)
            out["count"].append(cnt[None])
            out["mask"].append((cnt > 0).float()[None])
        res = {k: torch.stack(v) for k, v in out.items() if v}
        if need_rgb:
            res["rgb"] = self.rgb_bev(res["rgb"])
        if need_depth:
            res["depth"] = self.depth_bev(torch.cat([res["depth"], res["stats"]], dim=1))
        return res

    # ------------------------------------------------------------------ Phase 7: online RGB + reliability cues
    def rgb_features(self, batch: Mapping[str, Any]) -> Tensor:
        """ResNet-18 layer2 features: cached (Phase 5/6) or recomputed online from the (degraded) image."""
        if not self.online_rgb:
            return batch["rgb_feat"].float()
        if not self._rgb_encoder:
            from argus_bev.models.encoders.rgb import ResNet18Encoder
            self._rgb_encoder.append(ResNet18Encoder(layers=("layer2",), pretrained=True, frozen=True))
        enc = self._rgb_encoder[0]
        img = batch["image"]
        if next(enc.parameters()).device != img.device:
            enc.to(img.device)
        with torch.no_grad():
            return enc(img)["layer2"].float()

    @staticmethod
    def image_cue_maps(batch: Mapping[str, Any]) -> dict[str, Tensor]:
        """Pixel-level quality maps on the network image: luminance, local contrast, depth roughness."""
        with torch.no_grad():
            img = batch["image"].float() / 255.0
            y = (0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2])[:, None]
            pool = lambda t, k: torch.nn.functional.avg_pool2d(t, k, 1, k // 2, count_include_pad=False)  # noqa: E731
            mu = pool(y, 5)
            contrast = (pool(y * y, 5) - mu * mu).clamp(min=0).sqrt()
            v = batch["valid"].float()[:, None]
            z = batch["depth"].float()[:, None] * v
            zm = pool(z, 3) / pool(v, 3).clamp(min=1e-6)
            rough = ((z - zm).abs() / z.clamp(min=1e-3) * v).clamp(max=1.0)
        return {"luminance": y[:, 0], "contrast": contrast[:, 0], "roughness": rough[:, 0]}

    def camera_cues(self, pts, maps: Mapping[str, Tensor], b: int, cnt: Tensor) -> tuple[Tensor, Tensor]:
        """Per-cell RGB cues (3, H, W) and depth cues (4, H, W) from the lifted pixels of sample b."""
        H, W = self.head_grid.shape_hw
        logn = torch.log1p(cnt)[None] / 5.0
        if pts is None or pts.xyz.shape[0] == 0:
            z = cnt.new_zeros(1, H, W)
            return torch.cat([z, z, logn]), torch.cat([logn, z, z, z])
        with torch.no_grad():
            vals = torch.stack([sample_map_nearest(maps["luminance"][b], pts.uv), sample_map_nearest(maps["contrast"][b], pts.uv),
                                pts.confidence.float(), pts.depth.float(), pts.depth.float() ** 2,
                                sample_map_nearest(maps["roughness"][b], pts.uv)], 1)
            agg = aggregate_points(pts.xyz.float(), vals, self.head_grid, "mean").features
            mean_z = agg[3]
            spread = (agg[4] - mean_z ** 2).clamp(min=0).sqrt() / mean_z.clamp(min=1e-3)
            rgb = torch.stack([agg[0], agg[1]])
            depth = torch.stack([agg[2], spread.clamp(max=1.0), agg[5]])
        return torch.cat([rgb, logn]), torch.cat([logn, depth])

    def lidar_cues(self, batch: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
        """Per-cell LiDAR cues (B, 2, H, W): log(1 + points) / 5 and occupied pillars / s^2, and the
        observation mask (B, 1, H, W) of cells with at least one point."""
        B = int(batch["batch_size"])
        H, W = self.head_grid.shape_hw
        s = self.pillar_grid.nx // W
        c = batch["coords"]
        flat = (c[:, 0] // s) * W + c[:, 1] // s
        pts = torch.zeros(B, H * W, device=c.device)
        pil = torch.zeros(B, H * W, device=c.device)
        pts.index_put_((batch["batch_index"], flat), batch["num_points"].float(), accumulate=True)
        pil.index_put_((batch["batch_index"], flat), torch.ones_like(flat, dtype=torch.float), accumulate=True)
        cues = torch.stack([torch.log1p(pts) / 5.0, pil / (s * s)], 1).view(B, 2, H, W)
        return cues, (pts > 0).view(B, 1, H, W)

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
        res: dict[str, Any] = {"feats": feats, "masks": masks}
        if self.needs_cues:
            lc, lvalid = self.lidar_cues(batch)
            res["cues"] = {"lidar": lc}
            res["cell_valid"] = {"lidar": lvalid.float() * masks["lidar"]}
            for m in ("rgb", "depth"):
                if m in self.modalities:
                    res["cues"][m] = cam[f"{m}_cues"] * masks[m]
                    res["cell_valid"][m] = masks[m]
        return res

    def forward(self, batch: Mapping[str, Any], return_bev: bool = False) -> dict[str, Any]:
        maps = self.bev_maps(batch)
        feats = {k: v for k, v in maps["feats"].items() if not k.startswith("_")}
        if self.needs_cues:
            fused = self.fusion(feats, maps["masks"], maps["cues"], maps["cell_valid"])
        else:
            fused = self.fusion(feats, maps["masks"])
        out: dict[str, Any] = self.head(fused)
        aux = getattr(self.fusion, "aux_loss", None)
        if self.training and aux is not None:
            out["aux_loss"] = aux
        if return_bev:
            out["bev"] = {**maps, "fused": fused}
        return out
