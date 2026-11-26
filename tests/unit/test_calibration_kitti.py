import pytest
import torch

from argus_bev.calibration.kitti import CalibrationError, KittiCalibration
from argus_bev.geometry.transforms import to_homogeneous_4x4
from tests.kitti_fixtures import CALIB_000000

CAL = KittiCalibration.from_text(CALIB_000000)


def test_parse_real_file() -> None:
    assert CAL.P2[0, 0].item() == pytest.approx(707.0493)
    assert CAL.P2[0, 3].item() == pytest.approx(45.75831)
    assert CAL.Tr_velo_to_cam.shape == (3, 4) and CAL.Tr_imu_to_velo is not None
    assert torch.allclose(CAL.T_rect_from_lidar, to_homogeneous_4x4(CAL.R0_rect) @ to_homogeneous_4x4(CAL.Tr_velo_to_cam))
    assert torch.allclose(CAL.T_lidar_from_rect @ CAL.T_rect_from_lidar, torch.eye(4, dtype=torch.float64), atol=1e-6)


def test_real_calibration_passes_validation() -> None:
    rep = CAL.validate((375, 1242))
    assert rep.ok, rep.failures
    assert {c.name for c in rep.checks} >= {"stereo baseline 2->3", "LiDAR->camera axes match convention"}


def test_camera_positions_in_lidar_frame() -> None:
    c0, c2, c3 = (CAL.camera_center_lidar(i) for i in (0, 2, 3))
    assert 0.2 < c0[0].item() < 0.4                     # cameras ~0.27 m ahead of the LiDAR
    assert c2[1] > c0[1] > c3[1]                         # cam2 left of cam0, cam3 right (LiDAR +y = left)
    assert (c2 - c3).norm().item() == pytest.approx(0.5357, abs=1e-3)


@pytest.mark.parametrize("text, match", [
    ("P2: 1 2 3\n", "needs 12"),
    ("P2: a b c d e f g h i j k l\n", "non-numeric"),
    ("garbage line without colon\n", "expected 'key: values'"),
])
def test_malformed_files_raise(text: str, match: str) -> None:
    with pytest.raises(CalibrationError, match=match):
        KittiCalibration.from_text(text)


def test_missing_key_and_nan() -> None:
    lines = [ln for ln in CALIB_000000.splitlines() if not ln.startswith("R0_rect")]
    with pytest.raises(CalibrationError, match="missing"):
        KittiCalibration.from_text("\n".join(lines))
    with pytest.raises(CalibrationError, match="non-finite"):
        KittiCalibration.from_text(CALIB_000000.replace("7.070493000000e+02", "nan", 1))


def test_extra_keys_and_blank_lines_tolerated() -> None:
    cal = KittiCalibration.from_text("\n\nFOO: 1 2\n" + CALIB_000000)
    assert torch.equal(cal.P2, CAL.P2)


def _with(**over: torch.Tensor) -> KittiCalibration:
    fields = {k: getattr(CAL, k) for k in ("P0", "P1", "P2", "P3", "R0_rect", "Tr_velo_to_cam", "Tr_imu_to_velo")}
    fields.update(over)
    return KittiCalibration(**fields)


def failed(cal: KittiCalibration) -> set[str]:
    return {c.name for c in cal.validate().failures}


def test_validation_detects_corruption() -> None:
    tr = CAL.Tr_velo_to_cam.clone(); tr[:, :3] *= 1.1
    assert "Tr_velo_to_cam rotation block is a rotation" in failed(_with(Tr_velo_to_cam=tr))
    tr = CAL.Tr_velo_to_cam.clone(); tr[:, :3] = torch.eye(3, dtype=torch.float64)
    assert "LiDAR->camera axes match convention" in failed(_with(Tr_velo_to_cam=tr))
    p3 = CAL.P3.clone(); p3[1, 1] += 5
    assert "cameras 2 and 3 share intrinsics" in failed(_with(P3=p3))
    p3 = CAL.P3.clone(); p3[1, 3] += 20
    assert "stereo offset purely horizontal" in failed(_with(P3=p3))
    assert "stereo baseline 2->3" in failed(_with(P3=CAL.P2.clone()))
    tr = CAL.Tr_velo_to_cam.clone(); tr[:, 3] = torch.tensor([5.0, 0, 0], dtype=torch.float64)
    assert "LiDAR->camera translation magnitude" in failed(_with(Tr_velo_to_cam=tr))
