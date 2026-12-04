#!/usr/bin/env python
"""Phase 12: run py123d's own dataset conversion (raw dataset -> py123d Arrow logs) for a partial AV2 download.

    AV2_DATA_ROOT=~/argus_data/av2 PY123D_DATA_ROOT=~/argus_data/py123d \\
      .venv-py123d/bin/python -I scripts/py123d_convert.py dataset=av2-sensor \\
      'dataset.parser.splits=[av2-sensor_train,av2-sensor_val]' execution=sequential_executor

Identical to ``py123d-conversion`` except for one adapter: py123d 0.7.0 builds camera metadata for every camera in
the AV2 calibration file and then fails (KeyError 'ring_front_center') when a log was downloaded without the seven
ring cameras (scripts/download_av2_subset.py fetches only the stereo pair). The patch keeps the cameras whose image
folder exists (both where the metadata is built and where cameras are matched to LiDAR sweeps). Dataset files and py123d's source are not modified. Use ``execution=sequential_executor`` (the patch
lives in this process; Ray workers would import the unpatched module).
"""

from __future__ import annotations

import py123d.parser.av2.av2_sensor_parser as av2p

_orig = av2p._get_av2_pinhole_camera_metadatas


def _present_cameras_only(source_log_path):
    metas = _orig(source_log_path)
    cams = source_log_path / "sensors" / "cameras"
    return {cid: m for cid, m in metas.items() if (cams / m.camera_name).is_dir()}


_orig_extract = av2p._extract_av2_sensor_pinhole_cameras


def _extract_present(lidar_ts, egovehicle_se3_sensor_df, city_df, sync_df, source_log_path, metadatas):
    names = {m.camera_name for m in metadatas.values()}
    df = egovehicle_se3_sensor_df
    keep = ~df["sensor_name"].isin(list(av2p.AV2_CAMERA_ID_MAPPING)) | df["sensor_name"].isin(names)
    return _orig_extract(lidar_ts, df[keep], city_df, sync_df, source_log_path, metadatas)


av2p._get_av2_pinhole_camera_metadatas = _present_cameras_only
av2p._extract_av2_sensor_pinhole_cameras = _extract_present

if __name__ == "__main__":
    from py123d.script.run_conversion import main
    main()
