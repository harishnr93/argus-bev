import cv2
import numpy as np
import pytest
import torch

from argus_bev.calibration.kitti import KittiCalibration
from argus_bev.features.preprocess import check_network_hw, prepare_image, resize_nearest
from argus_bev.geometry.projection import image_resize_matrix, project_points, resize_projection, split_projection, stereo_baseline
from tests.kitti_fixtures import CALIB_000000

CAL = KittiCalibration.from_text(CALIB_000000)
D = torch.float64


def blob_centroid(img: np.ndarray) -> tuple[float, float]:
    ys, xs = np.mgrid[: img.shape[0], : img.shape[1]]
    w = img.astype(np.float64)
    return float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())


@pytest.mark.parametrize("src_hw, dst_hw", [((375, 1242), (192, 624)), ((400, 600), (200, 300)), ((120, 160), (240, 320))])
def test_resize_matrix_matches_opencv_pixels(src_hw, dst_hw) -> None:
    """A Gaussian blob at (u0, v0) must land at S (u0, v0) after cv2.resize (pixel-centre convention)."""
    u0, v0 = 0.37 * src_hw[1] + 0.25, 0.61 * src_hw[0] - 0.4
    ys, xs = np.mgrid[: src_hw[0], : src_hw[1]]
    img = np.exp(-((xs - u0) ** 2 + (ys - v0) ** 2) / (2 * 6.0 ** 2)).astype(np.float32)
    interp = cv2.INTER_AREA if dst_hw[0] < src_hw[0] else cv2.INTER_LINEAR
    out = cv2.resize(img, (dst_hw[1], dst_hw[0]), interpolation=interp)
    S = image_resize_matrix(src_hw, dst_hw)
    expect = S @ torch.tensor([u0, v0, 1.0], dtype=D)
    cu, cv = blob_centroid(out)
    assert cu == pytest.approx(expect[0].item(), abs=0.05) and cv == pytest.approx(expect[1].item(), abs=0.05)


def test_resized_projection_equals_resized_pixels() -> None:
    pts = torch.tensor([[1.0, -0.5, 10.0], [-3.0, 1.2, 25.0], [0.2, 0.1, 4.0]], dtype=D)
    src, dst = (375, 1242), (192, 624)
    P2s = resize_projection(CAL.P2, src, dst)
    uv, w, _ = project_points(CAL.P2, pts)
    uv_s, w_s, _ = project_points(P2s, pts)
    mapped = (image_resize_matrix(src, dst) @ torch.cat([uv, torch.ones(3, 1, dtype=D)], 1).T).T[:, :2]
    assert torch.allclose(uv_s, mapped, atol=1e-9) and torch.allclose(w_s, w)


def test_resize_keeps_pose_and_baseline() -> None:
    src, dst = (375, 1242), (188, 621)
    P2s, P3s = resize_projection(CAL.P2, src, dst), resize_projection(CAL.P3, src, dst)
    assert torch.allclose(split_projection(P2s)[1], split_projection(CAL.P2)[1], atol=1e-9)
    assert stereo_baseline(P2s, P3s) == pytest.approx(CAL.stereo_baseline_23, abs=1e-9)
    K = split_projection(P2s)[0]
    assert K[0, 0].item() == pytest.approx(CAL.K(2)[0, 0].item() * 621 / 1242)
    assert K[1, 1].item() == pytest.approx(CAL.K(2)[1, 1].item() * 188 / 375)


def test_prepare_image_and_nearest() -> None:
    img = np.zeros((375, 1242, 3), np.uint8)
    t, P = prepare_image(img, CAL.P2, (192, 624))
    assert t.shape == (3, 192, 624) and t.dtype == torch.uint8
    assert torch.allclose(P, resize_projection(CAL.P2, (375, 1242), (192, 624)))
    depth = np.zeros((4, 4), np.float32)
    depth[:, 2:] = 30.0                                 # sharp edge
    out = resize_nearest(depth, (2, 2))
    assert set(np.unique(out)) <= {0.0, 30.0}           # never blends depths across the edge
    assert resize_nearest(np.ones((4, 4), bool), (2, 2)).dtype == bool


def test_network_size_validation() -> None:
    assert check_network_hw((192, 624)) == (192, 624)
    with pytest.raises(ValueError):
        check_network_hw((190, 624))
    with pytest.raises(ValueError):
        image_resize_matrix((0, 10), (5, 5))
