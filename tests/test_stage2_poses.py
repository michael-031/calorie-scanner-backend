"""Tests for Stage 2: COLMAP TXT parsing + multi-view ArUco DLT metric scale recovery."""

from __future__ import annotations

import math
from pathlib import Path

from app.pipeline_c.colmap_io import (
    CameraIntrinsics,
    CameraPose,
    parse_cameras_txt,
    parse_images_txt,
)
from app.pipeline_c.stage2_poses import (
    estimate_scale_from_aruco_observations,
    triangulate_point_dlt,
)


def _project(P: list[list[float]], pt: tuple[float, float, float]) -> tuple[float, float]:
    x, y, z = pt
    u_h = P[0][0] * x + P[0][1] * y + P[0][2] * z + P[0][3]
    v_h = P[1][0] * x + P[1][1] * y + P[1][2] * z + P[1][3]
    w_h = P[2][0] * x + P[2][1] * y + P[2][2] * z + P[2][3]
    return (u_h / w_h, v_h / w_h)


def test_parse_colmap_cameras_and_images_txt(tmp_path: Path):
    cameras_txt = tmp_path / "cameras.txt"
    cameras_txt.write_text(
        "# Camera list\n"
        "1 SIMPLE_RADIAL 1280 720 1000.0 640.0 360.0 0.01\n"
        "2 PINHOLE 1280 720 980.0 990.0 640.0 360.0\n",
        encoding="utf-8",
    )
    cams = parse_cameras_txt(cameras_txt)
    assert cams[1].fx == 1000.0 and cams[1].fy == 1000.0
    assert cams[2].fx == 980.0 and cams[2].fy == 990.0

    images_txt = tmp_path / "images.txt"
    images_txt.write_text(
        "# Image list\n"
        "1 1.0 0.0 0.0 0.0 0.0 0.0 3.0 1 frame_0001.jpg\n"
        "100.0 200.0 -1\n"
        "2 1.0 0.0 0.0 0.0 -1.0 0.0 3.0 1 frame_0002.jpg\n"
        "110.0 210.0 -1\n",
        encoding="utf-8",
    )
    poses = parse_images_txt(images_txt)
    assert set(poses.keys()) == {"frame_0001.jpg", "frame_0002.jpg"}
    assert poses["frame_0002.jpg"].t == (-1.0, 0.0, 3.0)


def test_dlt_triangulation_and_aruco_scale_recovery():
    # Known synthetic scale: 1 COLMAP unit = 12.5 cm -> 5.0 cm square has edge = 0.40 units
    edge = 0.40
    square_3d = [
        (0.0, 0.0, 0.0),
        (edge, 0.0, 0.0),
        (edge, edge, 0.0),
        (0.0, edge, 0.0),
    ]

    cam = CameraIntrinsics(1, "PINHOLE", 1280, 720, 1000.0, 1000.0, 640.0, 360.0)
    # 4 translated camera views looking down +Z at the marker at z=3.0 in camera coords
    poses = {
        "frame_0001.jpg": CameraPose(1, "frame_0001.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 3.0)),
        "frame_0002.jpg": CameraPose(2, "frame_0002.jpg", 1, (1.0, 0.0, 0.0, 0.0), (-0.8, 0.2, 3.0)),
        "frame_0003.jpg": CameraPose(3, "frame_0003.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.7, -0.4, 3.2)),
        "frame_0004.jpg": CameraPose(4, "frame_0004.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.2, 0.9, 2.8)),
    }

    marker_obs: dict[str, list[tuple[float, float]]] = {}
    for name, pose in poses.items():
        P = cam.projection_matrix(pose)
        marker_obs[name] = [_project(P, pt) for pt in square_3d]

    # Single-point check
    p0_obs = [(cam.projection_matrix(poses[n]), marker_obs[n][1]) for n in poses]
    recovered_p1 = triangulate_point_dlt(p0_obs)
    assert math.isclose(recovered_p1[0], edge, abs_tol=1e-4)
    assert math.isclose(recovered_p1[1], 0.0, abs_tol=1e-4)

    # Full metric scale check
    scale = estimate_scale_from_aruco_observations(
        {1: cam},
        poses,
        marker_obs,
        reference_cm=5.0,
        marker_id=0,
    )
    assert scale["method"] == "aruco_triangulation"
    assert scale["views_used"] == 4
    assert math.isclose(scale["colmap_edge_length"], 0.40, abs_tol=1e-4)
    assert math.isclose(scale["cm_per_colmap_unit"], 12.5, abs_tol=1e-3)


def test_aruco_scale_falls_back_cleanly_when_fewer_than_two_views():
    cam = CameraIntrinsics(1, "PINHOLE", 1280, 720, 1000.0, 1000.0, 640.0, 360.0)
    poses = {"frame_0001.jpg": CameraPose(1, "frame_0001.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 3.0))}
    scale = estimate_scale_from_aruco_observations({1: cam}, poses, {}, reference_cm=5.0)
    assert scale["method"] == "fallback_uncalibrated"
    assert scale["views_used"] == 0
