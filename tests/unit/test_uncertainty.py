"""Phase 9: uncertainty head, likelihood losses, decoding, checkpoint compatibility, matched evaluation."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from argus_bev.evaluation.decode import decode_detections
from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.losses.detection import detection_loss
from argus_bev.models.heads.center_head import CenterHead, build_targets
from argus_bev.models.lidar.detector import PillarDetector
from argus_bev.training.train_detector import load_pretrained
from argus_bev.uncertainty import evaluation as ue
from argus_bev.uncertainty.losses import gaussian_nll, uncertainty_nll, von_mises_nll, wrap_angle
from argus_bev.uncertainty.parameterization import (DEFAULT_BOUNDS, UncertaintySpec, log_bessel_i0, soft_clamp,
                                                    von_mises_circular_std)
from argus_bev.utils.config import load_config

REPO = Path(__file__).resolve().parents[2]
GRID = BEVGrid((0.0, 20.48), (-10.24, 10.24), (-3.0, 1.0), 0.32)    # 64 x 64 head cells
ALL = ("x", "y", "z", "l", "w", "h", "yaw")


def spec(components=("x", "y", "z"), **kw) -> UncertaintySpec:
    return UncertaintySpec.from_config({"uncertainty": {"enabled": True, "components": list(components), **kw}})


def car(x, y, yaw=0.3):
    return [x, y, -0.8, 4.0, 1.7, 1.5, yaw]


def head_targets():
    t = build_targets(torch.tensor([car(10.1, 2.05), car(5.0, -3.0, -2.9)]), torch.tensor([0, 0]), GRID, 1)
    return {"heatmap": t.heatmap[None], "index": t.index[None], "mask": t.mask[None], "reg": t.reg[None]}


# ------------------------------------------------------------------ configuration and bounding
def test_spec_from_config_and_validation() -> None:
    assert not UncertaintySpec.from_config({}).enabled
    assert not UncertaintySpec.from_config({"uncertainty": {"enabled": False, "components": ["x"]}}).enabled
    s = spec(ALL)
    assert s.channels == 7 and s.nll_replaced_channels() == [0, 1, 2, 3, 4, 5]   # yaw mean keeps its L1
    assert spec(mean_from_nll=False).nll_replaced_channels() == []
    for bad in ({"components": ["x", "x"]}, {"components": ["roll"]}, {"beta": 1.5}, {"bounds": {"x": [1.0, -1.0]}}):
        with pytest.raises(ValueError):
            UncertaintySpec.from_config({"uncertainty": {"enabled": True, **bad}})


def test_soft_clamp_is_bounded_monotone_and_never_flat() -> None:
    x = torch.linspace(-1e4, 1e4, 20001, dtype=torch.float64, requires_grad=True)
    y = soft_clamp(x, -9.0, 3.0)
    eps = math.log1p(math.exp(-12.0))                                  # documented lower-bound slack
    assert torch.all(y >= -9.0 - eps - 1e-12) and torch.all(y <= 3.0) and torch.all(torch.diff(y) >= 0)
    mid = torch.tensor([-5.0, -3.0, 0.0], dtype=torch.float64)
    assert soft_clamp(mid, -9.0, 3.0).tolist() == pytest.approx(mid.tolist(), abs=0.06)   # ~identity inside
    y.sum().backward()
    assert torch.all(x.grad >= 0) and torch.all(x.grad <= 1)
    xs = torch.tensor([-12.0, 6.0], requires_grad=True)                # a few units past the bounds: still learns
    soft_clamp(xs, -9.0, 3.0).sum().backward()
    assert torch.all(xs.grad > 1e-3)


def test_head_log_var_stable_for_extreme_inputs() -> None:
    torch.manual_seed(0)
    s = spec(ALL)
    head = CenterHead(16, 1, 16, uncertainty=s)
    for scale in (1e-6, 1.0, 1e4, 1e8):
        out = head(torch.randn(1, 16, 8, 8) * scale)
        lv = out["log_var"]
        assert lv.shape == (1, 7, 8, 8) and torch.isfinite(lv).all()
        for j, c in enumerate(s.components):
            lo, hi = DEFAULT_BOUNDS[c]
            assert lv[:, j].min() >= lo - math.log1p(math.exp(lo - hi)) - 1e-5 and lv[:, j].max() <= hi + 1e-6
    # zero-initialised last layer: the initial prediction is the configured init, independent of the input
    out = head(torch.randn(1, 16, 8, 8))
    assert out["log_var"][0, 0].std() < 1e-6
    assert out["log_var"][0, 0, 0, 0].item() == pytest.approx(math.log(0.04), abs=0.02)


# ------------------------------------------------------------------ losses
def test_gaussian_nll_values_minimum_and_beta() -> None:
    e = torch.tensor([0.3])
    s = torch.linspace(-6, 2, 801)
    v = gaussian_nll(e.expand_as(s), s)
    assert s[v.argmin()].item() == pytest.approx(math.log(0.09), abs=0.02)        # minimum at sigma^2 = e^2
    ref = torch.distributions.Normal(0.0, 0.5).log_prob(torch.tensor(0.3))
    assert gaussian_nll(torch.tensor(0.3), torch.tensor(math.log(0.25))).item() == pytest.approx(-ref.item(), abs=1e-6)
    sv = torch.tensor(math.log(4.0), requires_grad=True)
    ev = torch.tensor(1.0, requires_grad=True)
    gaussian_nll(ev, sv, beta=0.5).backward()
    assert ev.grad.item() == pytest.approx(2.0 * 1.0 / 4.0, rel=1e-5)             # stopgrad(sigma) * e / sigma^2


def test_von_mises_nll_matches_density_is_periodic_and_stable() -> None:
    lk = torch.tensor([math.log(3.0)])
    for e in (0.0, 0.7, -2.5):
        ref = -torch.distributions.VonMises(torch.tensor(0.0), torch.tensor(3.0)).log_prob(torch.tensor(e))
        assert von_mises_nll(torch.tensor([e]), lk).item() == pytest.approx(ref.item(), abs=1e-5)
    e = torch.tensor([0.4])
    assert von_mises_nll(e + 2 * math.pi, lk).item() == pytest.approx(von_mises_nll(e, lk).item(), abs=1e-5)
    # +pi - eps and -pi + eps are neighbours on the circle (a Gaussian would call them 2 pi apart)
    a, b = von_mises_nll(torch.tensor([math.pi - 1e-3]), lk), von_mises_nll(torch.tensor([-math.pi + 1e-3]), lk)
    assert a.item() == pytest.approx(b.item(), abs=1e-5)
    big = torch.tensor([9.2, 30.0], requires_grad=True)                            # kappa up to 1e13
    v = von_mises_nll(torch.tensor([0.01, 0.0]), big)
    v.sum().backward()
    assert torch.isfinite(v).all() and torch.isfinite(big.grad).all()
    assert torch.isfinite(log_bessel_i0(torch.tensor([1e-6, 1e3, 1e6]))).all()
    assert von_mises_circular_std(torch.tensor([1e4], dtype=torch.float64)).item() == pytest.approx(0.01, rel=1e-3)
    assert wrap_angle(torch.tensor([3 * math.pi / 2])).item() == pytest.approx(-math.pi / 2)


def test_detection_loss_finite_and_replaces_l1_only_for_nll_channels() -> None:
    torch.manual_seed(0)
    t = head_targets()
    s = spec(ALL)
    head = CenterHead(8, 1, 16, uncertainty=s)
    out = head(torch.randn(1, 8, 64, 64))
    L = detection_loss(out, t, 1.0, 2.0, None, s, 0.32)
    assert torch.isfinite(L["loss"]) and L["nll_per_component"].shape == (7,) and torch.isfinite(L["nll"])
    # without the spec the same outputs give the plain Phase 4 loss
    L0 = detection_loss(out, t, 1.0, 2.0)
    assert "nll" not in L0 and L0["reg"].item() == pytest.approx(L["reg"].item())
    expect = L0["heatmap"] + 2.0 * L0["reg_per_channel"][6:].sum() + L["nll"]
    assert L["loss"].item() == pytest.approx(expect.item(), rel=1e-5)
    # extreme regression / log-variance outputs stay finite
    bad = {k: v.detach().clone() for k, v in out.items()}
    bad["reg"] = bad["reg"] * 1e4
    bad["log_var"] = s.bound(torch.full_like(bad["log_var"], -1e6))
    assert torch.isfinite(detection_loss(bad, t, 1.0, 2.0, None, s, 0.32)["loss"])
    bad["log_var"] = s.bound(torch.full_like(bad["log_var"], 1e6))
    assert torch.isfinite(detection_loss(bad, t, 1.0, 2.0, None, s, 0.32)["loss"])


def test_nll_uses_metric_residuals() -> None:
    """dx is regressed in cell units; the likelihood is on metres (x cell size)."""
    s = spec(("x",))
    pred = torch.zeros(1, 1, 8); tgt = torch.zeros(1, 1, 8)
    pred[..., 0] = 1.0                                                 # one cell = 0.32 m off
    lv = torch.full((1, 1, 1), math.log(0.32 ** 2))
    tot, per = uncertainty_nll(pred, lv, tgt, torch.ones(1, 1, dtype=torch.bool), s, 0.32)
    assert per.item() == pytest.approx(0.5 * (1.0 + math.log(0.32 ** 2) + math.log(2 * math.pi)), abs=1e-5)


def test_gradients_reach_mean_variance_and_backbone() -> None:
    torch.manual_seed(1)
    t = head_targets()
    s = spec(ALL)
    head = CenterHead(8, 1, 16, uncertainty=s)
    x = torch.randn(1, 8, 64, 64, requires_grad=True)
    out = head(x)
    out["log_var"].retain_grad(); out["reg"].retain_grad()
    detection_loss(out, t, 1.0, 2.0, None, s, 0.32)["loss"].backward()
    idx = t["index"][0, t["mask"][0]]
    g_lv = out["log_var"].grad.reshape(7, -1)[:, idx]
    g_reg = out["reg"].grad.reshape(8, -1)[:, idx]
    assert torch.all(g_lv.abs().sum(1) > 0)                            # every component's spread gets a gradient
    assert torch.all(g_reg.abs().sum(1) > 0)                           # every mean channel too (NLL or L1)
    assert head.log_var[-1].weight.grad.abs().sum() > 0 and head.shared[0].weight.grad.abs().sum() > 0
    assert torch.isfinite(x.grad).all()
    # the yaw kappa term must not move the yaw mean: with only yaw uncertainty and no L1, sin/cos get no gradient
    s2 = spec(("yaw",))
    h2 = CenterHead(8, 1, 16, uncertainty=s2)
    o2 = h2(torch.randn(1, 8, 64, 64))
    reg = o2["reg"].detach().requires_grad_(True)
    o2 = {**o2, "reg": reg}
    detection_loss(o2, t, 1.0, 0.0, None, s2, 0.32)["loss"].backward()
    assert reg.grad.abs().sum() == 0


# ------------------------------------------------------------------ decoding
def test_decode_sigma_matches_log_var_at_peaks() -> None:
    s = spec(("x", "y", "z", "yaw"))
    t = build_targets(torch.tensor([car(10.1, 2.05), car(5.0, -3.0, -2.9)]), torch.tensor([0, 0]), GRID, 1)
    heat = torch.full((1, 1, 64, 64), -10.0)
    reg = torch.zeros(1, 8, 64, 64)
    lv = torch.zeros(1, 4, 64, 64)
    for k in range(2):
        i = int(t.index[k])
        heat.view(1, 1, -1)[0, 0, i] = 5.0 - k
        reg.view(1, 8, -1)[0, :, i] = t.reg[k]
        lv.view(1, 4, -1)[0, :, i] = torch.tensor([math.log(0.1 ** 2 * (k + 1)), math.log(0.2 ** 2), math.log(0.3 ** 2), math.log(50.0)])
    det = decode_detections({"heatmap": heat, "reg": reg, "log_var": lv}, GRID, spec=s)[0]
    assert det["boxes"].shape == (2, 7) and det["sigma"].shape == (2, 4) and det["log_var"].shape == (2, 4)
    assert det["sigma"][0, :3].tolist() == pytest.approx([0.1, 0.2, 0.3], rel=1e-4)
    assert det["sigma"][1, 0].item() == pytest.approx(0.1 * math.sqrt(2), rel=1e-4)
    assert det["sigma"][0, 3].item() == pytest.approx(von_mises_circular_std(torch.tensor([50.0], dtype=torch.float64)).item(), rel=1e-4)
    assert det["sigma"][0, 3].item() == pytest.approx(1 / math.sqrt(50.0), rel=0.02)   # large-kappa limit
    assert torch.all(det["sigma"] > 0) and torch.isfinite(det["sigma"]).all()
    # without the spec (or without log_var) decoding is exactly the Phase 4 output
    plain = decode_detections({"heatmap": heat, "reg": reg}, GRID)[0]
    assert set(plain) == {"boxes", "scores", "labels"} and torch.equal(plain["boxes"], det["boxes"])
    empty = decode_detections({"heatmap": torch.full((1, 1, 64, 64), -10.0), "reg": reg, "log_var": lv}, GRID, spec=s)[0]
    assert empty["sigma"].shape == (0, 4)


# ------------------------------------------------------------------ checkpoint compatibility
def _cfg(unc=None):
    cfg = load_config(REPO / "configs/detection/pillars_car.yaml")
    if unc is not None:
        cfg["uncertainty"] = {"enabled": True, "components": list(unc)}
    return cfg


def test_checkpoint_compatibility_both_directions() -> None:
    torch.manual_seed(0)
    old = PillarDetector(_cfg())
    new = PillarDetector(_cfg(ALL))
    assert not any(k.startswith("head.log_var") for k in old.state_dict())
    extra = set(new.state_dict()) - set(old.state_dict())
    assert extra and all(k.startswith("head.log_var.") for k in extra)
    # old checkpoint -> uncertainty model: everything but the new branch loads; outputs other than log_var identical
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert set(missing) == {k for k in extra if not k.endswith("num_batches_tracked")} and not unexpected
    feats = torch.randn(1, old.backbone.out_channels, 16, 16)
    old.eval(); new.eval()
    with torch.no_grad():
        a, b = old.head(feats), new.head(feats)
    assert torch.equal(a["heatmap"], b["heatmap"]) and torch.equal(a["reg"], b["reg"]) and "log_var" in b
    # uncertainty checkpoint -> plain model (e.g. evaluating detections only): strict load after dropping the branch
    sd = {k: v for k, v in new.state_dict().items() if k not in extra}
    PillarDetector(_cfg()).load_state_dict(sd, strict=True)


@pytest.mark.skipif(not (REPO / "checkpoints/pillars_car_r46/latest.pt").is_file(), reason="Phase 4 checkpoint absent")
def test_phase4_checkpoint_initialises_uncertainty_model(tmp_path) -> None:
    model = PillarDetector(_cfg(("x", "y", "z")))
    rep = load_pretrained(model, REPO / "checkpoints/pillars_car_r46/latest.pt")
    assert rep["newly_initialised"] and all(k.startswith("head.log_var.") for k in rep["newly_initialised"])
    assert not rep["skipped_shape_or_name"]


# ------------------------------------------------------------------ matched-detection evaluation
def test_match_by_center_greedy_one_to_one() -> None:
    gt = np.array([car(10, 0), car(10, 3), car(30, 0)], dtype=float)
    det = np.array([car(10.2, 0.1), car(10.4, 0.0), car(10.1, 2.8), car(20, 0)], dtype=float)
    scores = np.array([0.5, 0.9, 0.7, 0.8])
    pairs = ue.match_by_center(det, scores, gt, 2.0)
    # highest score (det 1) takes GT 0; det 0 is then left with nothing within 2 m except GT 1 (dist ~2.9: no)
    assert pairs == [(1, 0), (2, 1)]
    assert ue.match_by_center(det, scores, gt[:0]) == [] and ue.match_by_center(det[:0], scores[:0], gt) == []


def test_residuals_metrics_and_calibration_on_synthetic_data() -> None:
    gt = np.array([car(10, 0, 3.1)], dtype=float)
    det = np.array([[10.3, -0.1, -0.7, 4.4, 1.7, 1.5, -3.1]])
    r = ue.box_residuals(det, gt)
    assert r["x"][0] == pytest.approx(0.3) and r["y"][0] == pytest.approx(-0.1) and r["z"][0] == pytest.approx(0.1)
    assert r["l"][0] == pytest.approx(math.log(1.1)) and r["yaw"][0] == pytest.approx(2 * math.pi - 6.2, abs=1e-9)
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.05, 0.5, 20000)
    e = rng.normal(0, sigma)
    good = ue.component_report("x", e, sigma)
    assert good.coverage_68 == pytest.approx(0.6827, abs=0.01) and good.coverage_95 == pytest.approx(0.9545, abs=0.005)
    assert good.calibration_error < 0.01 and good.ence < 0.05 and good.spearman > 0.3
    assert ue.variance_scale(e, sigma) == pytest.approx(1.0, abs=0.02)
    over = ue.component_report("x", e, sigma * 3)                      # over-confident <-> under-confident
    under = ue.component_report("x", e, sigma / 3)
    assert over.coverage_68 > 0.95 and under.coverage_68 < 0.3 and over.nll > good.nll and under.nll > good.nll
    assert ue.variance_scale(e, sigma / 3) == pytest.approx(3.0, rel=0.03)
    shuffled = ue.component_report("x", e, rng.permutation(sigma))
    assert abs(shuffled.spearman) < 0.03
    # yaw: von Mises with the predicted circular std, including errors near +-pi
    k = 4.0
    sd = float(von_mises_circular_std(torch.tensor([k], dtype=torch.float64)))
    assert ue.kappa_from_circular_std(np.array([sd]))[0] == pytest.approx(k, rel=1e-6)
    ey = rng.vonmises(0.0, k, 20000)
    rep = ue.component_report("yaw", ey, np.full_like(ey, sd))
    assert rep.calibration_error < 0.01 and rep.nll == pytest.approx(
        float(-np.mean(np.log(np.exp(k * np.cos(ey)) / (2 * np.pi * np.i0(k))))), rel=1e-6)
    assert ue.constant_sigma("yaw", ey) == pytest.approx(sd, rel=0.02)
    assert ue.constant_sigma("x", e) == pytest.approx(float(np.sqrt(np.mean(e ** 2))))


# ------------------------------------------------------------------ neighbourhood regression supervision
def test_neighbourhood_targets_decode_to_the_true_centre_from_every_cell() -> None:
    boxes = torch.tensor([car(10.1, 2.05), car(0.1, 0.0)])            # second: centre cell on the grid border
    t0 = build_targets(boxes, torch.tensor([0, 0]), GRID, 1, max_objects=4)
    t1 = build_targets(boxes, torch.tensor([0, 0]), GRID, 1, max_objects=4, reg_radius=1)
    assert torch.equal(t0.heatmap, t1.heatmap) and t1.index.shape == (36,)
    assert int(t1.mask[:9].sum()) == 9 and int(t1.mask[9:18].sum()) == 6   # 3 cells left of x = 0 are outside
    assert t1.index[0] == t0.index[0] and torch.equal(t1.reg[0], t0.reg[0])  # slot 0 = centre cell, as before
    W = GRID.shape_hw[1]
    for k in torch.nonzero(t1.mask).squeeze(1).tolist():
        iy, ix = divmod(int(t1.index[k]), W)
        x = (ix + t1.reg[k, 0].item()) * GRID.resolution + GRID.x_range[0]
        y = (iy + t1.reg[k, 1].item()) * GRID.resolution + GRID.y_range[0]
        cx, cy = (10.1, 2.05) if k < 9 else (0.1, 0.0)
        assert (x, y) == pytest.approx((cx, cy), abs=1e-5)
        assert torch.equal(t1.reg[k, 2:], t1.reg[(k // 9) * 9, 2:])
    s = spec()
    out = CenterHead(8, 1, 16, uncertainty=s)(torch.randn(1, 8, 64, 64))
    tg = {"heatmap": t1.heatmap[None], "index": t1.index[None], "mask": t1.mask[None], "reg": t1.reg[None]}
    assert torch.isfinite(detection_loss(out, tg, 1.0, 2.0, None, s, 0.32)["loss"])
