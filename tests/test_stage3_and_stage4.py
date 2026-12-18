"""Tests for Stage 3 (gsplat COLMAP data/PLY helpers) and Stage 4 (RANSAC + DBSCAN + Volume)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from app.pipeline_c.colmap_io import CameraPose
from app.pipeline_c.stage3_gsplat import (
    build_viewmat_4x4,
    compute_scene_radius,
    export_gaussians_ply,
    load_sparse_points_txt,
)
from app.pipeline_c.stage4_volume import estimate_volume_cm3, read_ascii_ply_points


def test_stage3_sparse_points_viewmat_and_ply_roundtrip(tmp_path: Path):
    pts_txt = tmp_path / "points3D.txt"
    pts_txt.write_text(
        "# 3D point list\n"
        "1 0.1 0.2 0.3 255 128 0 0.5 1 0\n"
        "2 0.4 0.5 0.6 0 255 128 0.5 1 1\n",
        encoding="utf-8",
    )
    xyz, rgb = load_sparse_points_txt(pts_txt)
    assert len(xyz) == 2
    assert math.isclose(rgb[0][0], 1.0, abs_tol=1e-4)
    assert compute_scene_radius(xyz) > 0.1

    pose = CameraPose(1, "frame_0001.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 3.0))
    viewmat = build_viewmat_4x4(pose)
    assert viewmat[2][3] == 3.0
    assert viewmat[3] == [0.0, 0.0, 0.0, 1.0]

    ply_path = tmp_path / "out.ply"
    export_gaussians_ply(ply_path, xyz, rgb)
    reloaded = read_ascii_ply_points(ply_path)
    assert len(reloaded) == 2
    assert math.isclose(reloaded[1][2], 0.6, abs_tol=1e-5)


def test_stage4_recovers_rectangular_block_volume_with_table_and_outliers(tmp_path: Path):
    """6 cm x 6 cm x 4 cm food block (true volume = 144 cm^3) on a table + floating outliers."""
    cm_per_unit = 10.0
    points_cm: list[tuple[float, float, float]] = []

    # Dense table plane at z = 0 (-14..14 cm -> 841 pts, unambiguously larger than food top)
    for ix in range(-14, 15):
        for iy in range(-14, 15):
            points_cm.append((float(ix), float(iy), 0.0))

    # Top surface of 6x6x4 cm food block (0..6 cm in x,y at height z=4 cm, 0.25 cm spacing)
    for ix in range(25):
        for iy in range(25):
            points_cm.append((ix * 0.25, iy * 0.25, 4.0))

    # Floating background outlier cluster far away (should be removed by DBSCAN)
    for k in range(5):
        points_cm.append((25.0 + k * 0.1, 25.0, 10.0))

    # Convert to arbitrary COLMAP units and export PLY + scale.json
    xyz_colmap = [[x / cm_per_unit, y / cm_per_unit, z / cm_per_unit] for x, y, z in points_cm]
    rgb = [[0.8, 0.2, 0.2] for _ in xyz_colmap]

    ply_path = tmp_path / "block.ply"
    export_gaussians_ply(ply_path, xyz_colmap, rgb)
    scale_json = tmp_path / "scale.json"
    scale_json.write_text(json.dumps({"cm_per_colmap_unit": cm_per_unit}), encoding="utf-8")
    out_json = tmp_path / "volume.json"

    result = estimate_volume_cm3(ply_path, scale_json, out_json, voxel_size_cm=0.25)
    # True volume is 144.0 cm^3; voxelization tolerance within 10%
    assert 130.0 <= result["volume_cm3"] <= 158.0
    assert result["food_point_count"] >= 600
    assert result["dimensions_cm"]["length_cm"] == 6.0
    assert result["dimensions_cm"]["width_cm"] == 6.0
    assert result["dimensions_cm"]["height_cm"] == 4.0
    assert len(result["preview_points"]) > 50
    # Solid true-color surface mesh verification (preserves red-dominant RGB [0.8, 0.2, 0.2])
    mesh = result["mesh"]
    assert len(mesh["vertices"]) > 50
    assert len(mesh["faces"]) > 80
    assert max(v[3] for v in mesh["vertices"]) >= 190  # true red channel preserved
    n_verts = len(mesh["vertices"])
    assert all(0 <= i < n_verts for tri in mesh["faces"] for i in tri)


def test_stage4_recovers_hemisphere_apple_volume(tmp_path: Path):
    """4.0 cm radius hemisphere (true volume = 2/3 * pi * 4^3 ~= 134.04 cm^3) on a plate."""
    radius = 4.0
    points_cm: list[tuple[float, float, float]] = []

    # Table plane
    for ix in range(-10, 11):
        for iy in range(-10, 11):
            points_cm.append((float(ix), float(iy), 0.0))

    # Hemisphere surface on top of table
    step = 0.25
    steps = int((2 * radius) / step) + 1
    for ix in range(steps):
        x = -radius + ix * step
        for iy in range(steps):
            y = -radius + iy * step
            r2 = x * x + y * y
            if r2 <= radius * radius:
                z = math.sqrt(max(0.0, radius * radius - r2))
                if z > 0.45:
                    points_cm.append((x, y, z))

    ply_path = tmp_path / "hemi.ply"
    export_gaussians_ply(ply_path, points_cm, [[0.9, 0.1, 0.1]] * len(points_cm))
    scale_json = tmp_path / "scale.json"
    scale_json.write_text(json.dumps({"cm_per_colmap_unit": 1.0}), encoding="utf-8")
    out_json = tmp_path / "volume.json"

    result = estimate_volume_cm3(ply_path, scale_json, out_json, voxel_size_cm=0.4)
    true_vol = (2.0 / 3.0) * math.pi * (radius**3)  # 134.04 cm^3
    assert abs(result["volume_cm3"] - true_vol) / true_vol < 0.12
