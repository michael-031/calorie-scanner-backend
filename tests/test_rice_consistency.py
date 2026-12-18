"""Tests for white-rice 3DGS consistency, hollow-interior gap filling, and X-Gemini-Key forwarding."""

from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.pipeline_c.orchestrator import _looks_like_white_rice_rgb
from app.pipeline_c.stage3_gsplat import export_gaussians_ply
from app.pipeline_c.stage4_volume import (
    compute_surface_column_volume_cm3,
    estimate_volume_cm3,
)
from app.services.density import calculate_macros_from_weight, get_food_reference
from app.services.gemini_vision import GeminiFoodPrediction


def test_cooked_white_rice_synonyms_match_exact_rice_macros():
    """Ensure Gemini labels like 'Cooked White Rice' match rice (130 kcal/100g), never mixed meal."""
    for label in ("Cooked White Rice", "Steamed White Rice", "White Rice", "Jasmine Rice", "cooked rice"):
        ref = get_food_reference(label)
        assert ref.label == "Cooked White Rice"
        assert ref.density_g_per_cm3 == 0.85
        macros, _ = calculate_macros_from_weight(label, 260.0)
        assert 335.0 <= macros.calories_kcal <= 340.0
        assert macros.carbs_g > 70.0
        assert macros.fat_g < 2.0


def test_hollow_white_rice_mound_fills_interior_to_realistic_volume():
    """A 15x13x4.2 cm rice dome with sparse/hollow center integrates to ~250-380 cm^3 (not ~85 cm^3)."""
    rx, ry, h_peak = 7.5, 6.5, 4.2
    points: list[tuple[float, float, float]] = []

    # Only populate the outer perimeter belt (0.68 <= r_norm <= 1.0), leaving the smooth white center empty
    for ix in range(-22, 23):
        for iy in range(-20, 21):
            x = ix * 0.35
            y = iy * 0.35
            r_norm = math.sqrt((x / rx) ** 2 + (y / ry) ** 2)
            if 0.68 <= r_norm <= 1.0:
                z = h_peak * max(0.08, 1.0 - r_norm * r_norm)
                points.append((x, y, z))

    # Add a few peak grains near the top ridge
    for dx in (-0.4, 0.0, 0.4):
        points.append((dx, 0.0, h_peak))

    plane = (0.0, 0.0, 1.0, 0.0)
    vol = compute_surface_column_volume_cm3(points, plane, voxel_size_cm=0.4)
    # True 1.5-2 cup mound volume is ~270-360 cm^3 (~230-305 g cooked rice)
    assert 240.0 <= vol <= 390.0, f"Expected filled rice volume in 240..390 cm^3, got {vol}"


def test_concave_crescent_banana_does_not_fill_open_bay():
    """Ensure 8-way opposing-pair gap fill does not fill the open concave bay of a C-shaped banana."""
    points: list[tuple[float, float, float]] = []
    # C-shaped arc spanning 150 degrees with radius 6 cm, tube width 1.6 cm, height 2.5 cm
    for deg in range(-75, 76, 3):
        ang = math.radians(deg)
        for dr in (-0.6, -0.2, 0.2, 0.6):
            r = 6.0 + dr
            points.append((r * math.cos(ang), r * math.sin(ang), 2.5))

    plane = (0.0, 0.0, 1.0, 0.0)
    vol = compute_surface_column_volume_cm3(points, plane, voxel_size_cm=0.4)
    # Arc length = 6 * (5*pi/6) = 15.7 cm, width ~1.6 cm, height 2.5 cm -> ~60-95 cm^3 (filled circle would be >250)
    assert 45.0 <= vol <= 115.0, f"Concave C-shape over-filled open bay: {vol} cm^3"


def test_stage4_volume_is_strictly_deterministic_across_repeated_runs(tmp_path: Path):
    """Running Stage 4 twice on the exact same scene with background outliers yields identical numbers."""
    pts_cm: list[tuple[float, float, float]] = []
    rgbs: list[list[float]] = []

    # Table surface (-14..14 cm)
    for ix in range(-14, 15):
        for iy in range(-14, 15):
            pts_cm.append((float(ix), float(iy), 0.0))
            rgbs.append([0.2, 0.3, 0.2])

    # Rice mound (radius 7 cm, height 4 cm)
    for ix in range(-18, 19):
        for iy in range(-16, 17):
            x, y = ix * 0.4, iy * 0.4
            rn = math.sqrt((x / 7.2) ** 2 + (y / 6.4) ** 2)
            if 0.55 <= rn <= 1.0:
                z = 4.0 * (1.0 - 0.65 * rn * rn)
                pts_cm.append((x, y, z))
                rgbs.append([0.93, 0.92, 0.88])

    # Distant background bowl corner outlier
    for k in range(15):
        pts_cm.append((24.0 + (k % 4) * 0.5, -22.0 + (k // 4) * 0.5, 5.5))
        rgbs.append([0.6, 0.5, 0.4])

    ply_path = tmp_path / "rice_scene.ply"
    scale_json = tmp_path / "scale.json"
    export_gaussians_ply(ply_path, [[x / 10.0, y / 10.0, z / 10.0] for x, y, z in pts_cm], rgbs)
    scale_json.write_text(json.dumps({"cm_per_colmap_unit": 10.0}), encoding="utf-8")

    res1 = estimate_volume_cm3(ply_path, scale_json, tmp_path / "vol1.json")
    res2 = estimate_volume_cm3(ply_path, scale_json, tmp_path / "vol2.json")

    assert res1["volume_cm3"] == res2["volume_cm3"]
    assert res1["dimensions_cm"] == res2["dimensions_cm"]
    assert len(res1["mesh"]["vertices"]) == len(res2["mesh"]["vertices"])


def test_white_rice_rgb_fallback_detector():
    white_pts = [[0.0, 1.0, 0.0, 228, 225, 214] for _ in range(20)]
    green_pts = [[0.0, 1.0, 0.0, 65, 175, 70] for _ in range(20)]
    assert _looks_like_white_rice_rgb(white_pts) is True
    assert _looks_like_white_rice_rgb(green_pts) is False


def test_x_gemini_key_header_forwards_key_when_server_env_is_blank(monkeypatch):
    """Phone forwarding X-Gemini-Key enables Gemini food ID on Colab without Colab Secrets edits."""
    captured_keys: list[str] = []

    async def fake_analyze(image_path, food_hint=None, *, api_key=None, model=None, timeout_s=20.0):
        captured_keys.append(api_key or "")
        return GeminiFoodPrediction(
            food_label="Cooked White Rice",
            estimated_weight_g=265.0,
            confidence=0.94,
            calories_kcal=344.5,
            protein_g=7.2,
            carbs_g=74.7,
            fat_g=0.8,
            fiber_g=1.1,
            reasoning="~1.7 cups cooked white rice mound on dinner plate.",
            density_g_per_cm3=0.85,
            food_box_2d=[220.0, 240.0, 780.0, 760.0],
        )

    monkeypatch.setattr(settings, "dry_run_mode", False)
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr("app.pipeline_c.fast_mode.analyze_food_with_gemini", fake_analyze)

    client = TestClient(app)
    resp = client.post(
        "/api/v1/scan/fast",
        files={"image": ("rice.jpg", b"\xff\xd8\xff\xe0fakejpeg", "image/jpeg")},
        headers={"X-Gemini-Key": "forwarded-mobile-key"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert captured_keys == ["forwarded-mobile-key"]
    assert body["result"]["food_label"] == "Cooked White Rice"
    assert body["result"]["estimated_weight_g"] == 265.0
