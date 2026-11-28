# Coordinate conventions (summary)

[README](../README.md) · full derivation: [coordinate_frames.md](coordinate_frames.md)


| Frame | Axes |
|---|---|
| LiDAR / BEV | x forward, y left, z up |
| Rectified camera | x right, y down, z forward |
| Image | u right, v down (pixels; integer coordinates are pixel centres) |

Transforms are named `T_a_from_b`, meaning they map points from frame `b` into frame `a`:

$$
\mathbf{p}_{a} = T_{a \leftarrow b} \mathbf{p}_{b}
$$

The KITTI chain is

$$
T_{rect \leftarrow lidar} = R0_{rect} \cdot Tr_{velo \to cam}, \qquad
\tilde{\mathbf{u}} = P_{2} T_{rect \leftarrow lidar} \tilde{\mathbf{p}}_{lidar}, \qquad
(u, v) = \left( \frac{\tilde{u}_{1}}{\tilde{u}_{3}}, \frac{\tilde{u}_{2}}{\tilde{u}_{3}} \right)
$$

and a point is projected only if its depth (the third coordinate of ũ) is greater than 0.1 m.

**Boxes.** Canonical boxes are `(x, y, z, l, w, h, yaw)` in the LiDAR frame, where (x, y, z) is
the geometric centre and yaw is measured counter-clockwise from +x. KITTI labels
`(x, y, z, h, w, l, r_y)` give the bottom centre in the rectified camera frame. Conversion:

$$
\mathbf{c}_{lidar} = T_{rect \leftarrow lidar}^{-1} \left( x, \enspace y - \frac{h}{2}, \enspace z \right)^{\top}, \qquad
\mathrm{yaw} = \mathrm{wrap}_{[-\pi, \pi)} \left( -r_{y} - \frac{\pi}{2} \right)
$$

**BEV grid.** The grid covers [0, 69.12) × [−39.68, 39.68) m at a resolution r = 0.32 m, giving
**216 (x) × 248 (y)** cells. A point maps to the cell

$$
i_{x} = \left\lfloor \frac{x - x_{min}}{r} \right\rfloor, \qquad
i_{y} = \left\lfloor \frac{y - y_{min}}{r} \right\rfloor
$$

and feature tensors are laid out as `[B, C, iy, ix]` (H = y, W = x). Valid resolutions must divide
both spans (69.12 m and 79.36 m), so they are 2.56/k m: 1.28, 0.64, 0.32, 0.16, 0.08. Full
specification: [docs/coordinate_frames.md](../docs/coordinate_frames.md).
