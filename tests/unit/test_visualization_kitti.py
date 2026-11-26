"""Smoke tests: every plotting function runs on a synthetic frame (Agg backend, no display)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from argus_bev.datasets.kitti import KittiFrame
from argus_bev.geometry.bev_grid import BEVGrid
from argus_bev.visualization.kitti import (
    draw_bev, draw_boxes_on_image, draw_lidar_on_image, draw_points_3d, draw_sensor_frames, frame_panel,
)
from tests.kitti_fixtures import write_frame

GRID = BEVGrid((0.0, 69.12), (-39.68, 39.68), (-3.0, 1.0), 0.32)


def test_plots_run(tmp_path: Path) -> None:
    pts = np.array([[8.7, -1.9, -0.6, 0.5], [20, 2, -1, 0.3], [-5, 0, 0, 0.1]], np.float32)
    write_frame(tmp_path, "000000", points=pts)
    f = KittiFrame("000000", tmp_path)
    boxes, names = f.boxes_lidar()
    fig, ax = plt.subplots()
    assert draw_lidar_on_image(ax, f.image_left, f.points, f.calib) == 2      # the point behind is dropped
    draw_boxes_on_image(ax, boxes, names, f.calib)
    draw_bev(ax, f.points, GRID, boxes, names, f.calib, 1224, mode="count")
    plt.close(fig)
    fig = plt.figure()
    draw_points_3d(fig.add_subplot(projection="3d"), f.points, boxes, names)
    plt.close(fig)
    fig = plt.figure()
    draw_sensor_frames(fig, f.calib, f.image_hw)
    plt.close(fig)
    panel = frame_panel(f, GRID)
    assert panel.ndim == 3 and panel.shape[2] == 3 and panel.dtype == np.uint8
