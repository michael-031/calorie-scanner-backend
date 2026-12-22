"""Tests for Full Hybrid Zero-Card 3DGS: Metric Depth alignment, 2D->3D food carving, & plate apron trim."""

from __future__ import annotations

import math

from app.pipeline_c.colmap_io import CameraIntrinsics, CameraPose
from app.pipeline_c.food_mask import carve_3d_points_with_2d_masks
from app.pipeline_c.metric_depth import (
    align_colmap_to_metric_depth_maps,
    collect_foreground_colmap_depths,
    estimate_scale_from_camera_distance_prior,
)
from app.pipeline_c.stage4_volume import compute_dimensions_and_preview, trim_plate_apron_points
from app.services.gemini_vision import _parse_gemini_json


def test_metric_depth_alignment_recovers_exact_cm_per_unit_with_outliers():
    # True scale: 1 COLMAP unit = 8.5 cm
    true_scale = 8.5
    cam = CameraIntrinsics(1, "PINHOLE", 640, 480, 550.0, 550.0, 320.0, 240.0)
    poses = {
        "frame_0001.jpg": CameraPose(1, "frame_0001.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 4.0)),
        "frame_0002.jpg": CameraPose(2, "frame_0002.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.1, -0.1, 4.2)),
    }
    points_xyz = [
        [dx * 0.1, dy * 0.1, 0.0]
        for dx in range(-4, 5)
        for dy in range(-4, 5)
    ]

    fg_obs = collect_foreground_colmap_depths({1: cam}, poses, points_xyz)
    assert len(fg_obs) == 2

    # Simulated metric depth map returning true depth (zc * 8.5 cm) with a couple wild outliers
    call_idx = {"n": 0}

    def fake_depth_cm(img_name: str, _u: float, _v: float, _cam: CameraIntrinsics) -> float:
        call_idx["n"] += 1
        zc = poses[img_name].t[2]
        if call_idx["n"] % 15 == 0:
            return 140.0  # outlier background spike ignored by trimmed median
        return zc * true_scale

    aligned = align_colmap_to_metric_depth_maps({1: cam}, poses, fg_obs, fake_depth_cm)
    assert aligned is not None
    assert aligned["method"] == "metric_depth_ai"
    assert math.isclose(aligned["cm_per_colmap_unit"], true_scale, rel_tol=0.02)


def test_camera_distance_prior_prevents_large_colmap_unit_blowup():
    # If COLMAP arbitrarily reconstructs subject at z_colmap = 16.0 units, scale should be ~2.0 (not 10.0!)
    fg_obs = {
        "frame_0001.jpg": [(300.0, 240.0, 16.0)] * 8,
        "frame_0002.jpg": [(320.0, 250.0, 16.0)] * 8,
    }
    prior = estimate_scale_from_camera_distance_prior(fg_obs, assumed_distance_cm=32.0)
    assert prior is not None
    assert prior["method"] == "camera_distance_prior"
    assert math.isclose(prior["cm_per_colmap_unit"], 2.0, rel_tol=0.01)


def test_multiview_2d_mask_carves_away_plate_rim_points():
    cam = CameraIntrinsics(1, "PINHOLE", 100, 100, 100.0, 100.0, 50.0, 50.0)
    poses = {
        "f1.jpg": CameraPose(1, "f1.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 2.0)),
        "f2.jpg": CameraPose(2, "f2.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.05, 0.0, 2.0)),
    }
    # 2D mask marks central [30..70, 30..70] as food, outer region as plate/background
    mask = [[30 <= x <= 70 and 30 <= y <= 70 for x in range(100)] for y in range(100)]
    masks = {"f1.jpg": mask, "f2.jpg": mask}

    food_pts = [(dx * 0.02, dy * 0.02, 0.0) for dx in range(-8, 9) for dy in range(-8, 9)]  # 289 central pts
    rim_pts = [(0.85, 0.0, 0.0), (-0.85, 0.0, 0.0), (0.0, 0.85, 0.0), (0.0, -0.85, 0.0)]  # outer plate rim
    all_pts = food_pts + rim_pts
    all_cols = [(245, 245, 240)] * len(food_pts) + [(120, 180, 120)] * len(rim_pts)

    carved_pts, _ = carve_3d_points_with_2d_masks(all_pts, all_cols, {1: cam}, poses, masks)
    assert len(carved_pts) == len(food_pts)
    for rp in rim_pts:
        assert rp not in carved_pts


def test_trim_plate_apron_strips_wide_low_mountain_skirt():
    # Central 12 cm wide x 3.5 cm tall rice mound + wide 26 cm x 0.3 cm plate apron
    pts: list[tuple[float, float, float]] = []
    for ix in range(-12, 13):
        for iy in range(-12, 13):
            x, y = ix * 0.5, iy * 0.5
            r = math.hypot(x, y)
            if r <= 6.0:
                # Rice dome up to 3.5 cm high
                h = 0.5 + 3.0 * math.cos((r / 6.0) * (math.pi / 2.0))
                pts.append((x, y, h))
            elif r <= 13.0:
                # Low plate apron (0.3 cm) that previously caused a wide "mountain"
                pts.append((x, y, 0.3))

    cols = [(245, 242, 235)] * len(pts)
    plane = (0.0, 0.0, 1.0, 0.0)
    trimmed_pts, trimmed_cols = trim_plate_apron_points(pts, cols, plane)
    dims, _, _ = compute_dimensions_and_preview(trimmed_pts, plane, food_colors=trimmed_cols)
    # Apron (26 cm) is stripped down to the ~12 cm rice mound
    assert dims["length_cm"] <= 14.5


def test_gemini_parser_extracts_food_box_2d_and_density():
    raw = """{
      "food_label": "Cooked White Rice",
      "estimated_weight_g": 250,
      "density_g_per_cm3": 0.85,
      "confidence": 0.91,
      "calories_kcal": 325,
      "protein_g": 6.8,
      "carbs_g": 70.5,
      "fat_g": 0.7,
      "fiber_g": 1.0,
      "food_box_2d": [210, 230, 790, 770],
      "reasoning": "Approx 1.5 cups of cooked white rice on a dinner plate."
    }"""
    pred = _parse_gemini_json(raw)
    assert pred.food_label == "Cooked White Rice"
    assert pred.density_g_per_cm3 == 0.85
    assert pred.food_box_2d == [210.0, 230.0, 790.0, 770.0]


def test_trim_plate_apron_strips_raised_green_plate_rim_around_white_rice():
    # 14 cm white rice mound (h up to 4.2 cm) inside a 25 cm raised green plate rim (h = 1.2 cm)
    rice_pts: list[tuple[float, float, float]] = []
    rice_cols: list[tuple[int, int, int]] = []
    for ix in range(-14, 15):
        for iy in range(-14, 15):
            x, y = ix * 0.5, iy * 0.5
            r = math.hypot(x, y)
            if r <= 7.0:
                h = 0.6 + 3.6 * math.cos((r / 7.0) * (math.pi / 2.0))
                rice_pts.append((x, y, h))
                rice_cols.append((240, 240, 235))

    rim_pts: list[tuple[float, float, float]] = []
    rim_cols: list[tuple[int, int, int]] = []
    for k in range(72):
        ang = (2.0 * math.pi * k) / 72.0
        for rr in (10.5, 11.5, 12.5):
            rim_pts.append((rr * math.cos(ang), rr * math.sin(ang), 1.2))
            rim_cols.append((85, 138, 105))  # distinct green plate rim

    # Inner-slope stray green plate fragment inside outer radius
    stray_rim = [(7.8 * math.cos(a), 7.8 * math.sin(a), 1.0) for a in (0.0, 1.5, 3.1, 4.7)]
    stray_cols = [(88, 135, 106)] * len(stray_rim)

    pts = rice_pts + rim_pts + stray_rim
    cols = rice_cols + rim_cols + stray_cols
    plane = (0.0, 0.0, 1.0, 0.0)

    trimmed_pts, trimmed_cols = trim_plate_apron_points(pts, cols, plane)
    dims, _, _ = compute_dimensions_and_preview(trimmed_pts, plane, food_colors=trimmed_cols)

    # Plate rim completely removed; rice dimensions stay <= 16.5 cm
    assert dims["length_cm"] <= 16.5
    green_remaining = sum(1 for c in trimmed_cols if c[1] - c[0] > 30)
    assert green_remaining == 0
    white_remaining = sum(1 for c in trimmed_cols if c[0] > 200 and c[1] > 200 and c[2] > 200)
    assert white_remaining >= int(0.90 * len(rice_pts))


def test_trim_plate_apron_preserves_one_sided_green_side_dish():
    # White rice mound centered at (0, 0) + green broccoli side dish strictly on ONE side (+X, <90 deg)
    pts: list[tuple[float, float, float]] = []
    cols: list[tuple[int, int, int]] = []
    for ix in range(-10, 11):
        for iy in range(-10, 11):
            x, y = ix * 0.5, iy * 0.5
            r = math.hypot(x, y)
            if r <= 5.0:
                h = 0.8 + 3.2 * math.cos((r / 5.0) * (math.pi / 2.0))
                pts.append((x, y, h))
                cols.append((242, 240, 236))

    side_pts: list[tuple[float, float, float]] = []
    for ix in range(16, 23):
        for iy in range(-3, 4):
            side_pts.append((ix * 0.5, iy * 0.5, 1.3))
    pts.extend(side_pts)
    cols.extend([(72, 138, 82)] * len(side_pts))

    plane = (0.0, 0.0, 1.0, 0.0)
    _, trimmed_cols = trim_plate_apron_points(pts, cols, plane)
    green_remaining = sum(1 for c in trimmed_cols if c[1] - c[0] > 30)
    assert green_remaining == len(side_pts)
