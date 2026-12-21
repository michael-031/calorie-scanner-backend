"""Regression & acceptance tests for OPTIMIZATION_PLAN.md v1.2 (OPT-01 .. OPT-11)."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import pytest

from app.config import settings
from app.pipeline_c import fast_mode as fast_mode_mod
from app.pipeline_c.colmap_io import CameraIntrinsics, CameraPose
from app.pipeline_c.food_mask import project_3d_box_to_view_box_norm1000
from app.pipeline_c.orchestrator import apply_gemini_sanity_guard
from app.pipeline_c.stage2_poses import (
    estimate_scale_from_id1_card_corners,
    estimate_scale_from_plate_rim,
    fuse_plate_and_depth_scale,
)
from app.pipeline_c.stage3_gsplat import export_gaussians_ply
from app.pipeline_c.stage4_volume import (
    cluster_points_dbscan_multi,
    compute_surface_column_volume_cm3,
    estimate_volume_cm3,
    remove_dominant_plane_ransac,
)
from app.schemas import TwinMesh
from app.services import barcode as barcode_mod
from app.services import db as db_mod
from app.services.density import FOOD_DATABASE, get_food_reference, get_food_reference_match
from app.services.gemini_vision import GeminiFoodPrediction, _parse_gemini_json
from app.services.label_parser import build_label_estimate, parse_nutrition_label_text
from app.services.mesh_codec import decode_twin_mesh_bin, encode_twin_mesh_bin
from app.services.nutrition_validation import validate_atwater
from app.services.storage import ephemeral_job_dir, sweep_stale_scratch


def test_ephemeral_scratch_cleans_up_even_on_exception(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "keep_debug_artifacts", False)
    created_path: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with ephemeral_job_dir("exc_job") as d:
            created_path = d
            (d / "temp.bin").write_bytes(b"12345")
            raise RuntimeError("boom")
    assert created_path is not None
    assert not created_path.exists()


def test_sweep_stale_scratch_removes_only_expired_tmp_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "scratch_dir", tmp_path)
    stale = tmp_path / ".tmp_old"
    fresh = tmp_path / ".tmp_new"
    keep = tmp_path / "regular_dir"
    for p in (stale, fresh, keep):
        p.mkdir()
    old_ts = time.time() - (60 * 60)
    os.utime(stale, (old_ts, old_ts))

    removed = sweep_stale_scratch(ttl_minutes=15)
    assert removed == 1
    assert not stale.exists()
    assert fresh.exists()
    assert keep.exists()


def test_streaming_upload_enforces_max_mb_413(client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    too_big = b"A" * (1024 * 1024 + 100)
    resp = client.post(
        "/api/v1/scan/fast",
        files={"image": ("huge.jpg", too_big, "image/jpeg")},
    )
    assert resp.status_code == 413


def test_sqlite_wal_mode_and_utc8_local_date(client):
    conn = db_mod.get_connection()
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    # Simulate early-morning UTC+8 meal logged with explicit local_date
    created = client.post(
        "/api/v1/meals",
        json={
            "food_label": "Pandesal",
            "estimated_weight_g": 80,
            "calories_kcal": 220,
            "local_date": "2026-12-20",
        },
    )
    assert created.status_code == 201
    summary = client.get("/api/v1/meals/today", params={"local_date": "2026-12-20"}).json()
    assert summary["date"] == "2026-12-20"
    assert summary["meal_count"] == 1
    assert summary["calories_consumed"] == 220.0


def test_exact_sha256_retry_cache_and_no_perceptual_collision(client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "dry_run_mode", False)
    monkeypatch.setattr(settings, "gemini_api_key", "key-abc")
    calls = {"n": 0}

    async def fake_gemini(image_path, food_hint=None, **kwargs):
        calls["n"] += 1
        weight = 150.0 if calls["n"] == 1 else 300.0
        return GeminiFoodPrediction(
            food_label="Cooked White Rice",
            estimated_weight_g=weight,
            confidence=0.92,
            calories_kcal=weight * 1.3,
            protein_g=weight * 0.027,
            carbs_g=weight * 0.282,
            fat_g=weight * 0.003,
            fiber_g=weight * 0.004,
            reasoning="Rice on plate",
        )

    monkeypatch.setattr(fast_mode_mod, "analyze_food_with_gemini", fake_gemini)

    # Identical bytes -> cache hit (calls stays 1)
    img_a = b"\xff\xd8\xff\xe0IDENTICAL_BYTES_PORTION_1"
    r1 = client.post("/api/v1/scan/fast", files={"image": ("a.jpg", img_a, "image/jpeg")})
    r2 = client.post("/api/v1/scan/fast", files={"image": ("a.jpg", img_a, "image/jpeg")})
    assert r1.status_code == 200 and r2.status_code == 200
    assert calls["n"] == 1
    assert r2.json()["result"]["estimated_weight_g"] == 150.0

    # Even 1-byte difference -> MUST NOT share cache (no perceptual hashing!)
    img_b = b"\xff\xd8\xff\xe0IDENTICAL_BYTES_PORTION_2"
    r3 = client.post("/api/v1/scan/fast", files={"image": ("b.jpg", img_b, "image/jpeg")})
    assert r3.status_code == 200
    assert calls["n"] == 2
    assert r3.json()["result"]["estimated_weight_g"] == 300.0


def test_fast_mode_does_not_silently_fabricate_apple_on_vlm_404(client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "dry_run_mode", False)
    monkeypatch.setattr(settings, "gemini_api_key", "bad-key")

    async def failing_gemini(*args, **kwargs):
        raise RuntimeError("Gemini API error (404): model deprecated")

    monkeypatch.setattr(fast_mode_mod, "analyze_food_with_gemini", failing_gemini)
    monkeypatch.setattr(fast_mode_mod, "_try_yolo_detect", lambda _p: None)

    resp = client.post(
        "/api/v1/scan/fast",
        files={"image": ("mystery.jpg", b"fake-jpeg", "image/jpeg")},
    )
    assert resp.status_code == 503
    assert "Apple" not in resp.text
    assert "degraded" in resp.json()["detail"].lower()


def test_barcode_cache_serving_regex_gtin_and_atwater_flag(client, monkeypatch: pytest.MonkeyPatch):
    # Serving-size string fallback + Atwater mismatch flag (never auto-repaired!)
    payload = {
        "status": 1,
        "product": {
            "product_name": "Suspicious Snack",
            "serving_size": "1 pack (45g)",
            "nutriments": {
                "energy-kcal_serving": 600,  # ~4.18x kJ-as-kcal typo!
                "proteins_serving": 4,
                "carbohydrates_serving": 20,
                "fat_serving": 5,
                "fiber_serving": 1,
            },
        },
    }
    est = barcode_mod.parse_open_food_facts_product("4800016644802", payload)
    assert est is not None
    assert est.estimated_weight_g == 45.0
    assert est.macros.calories_kcal == 600.0  # NOT silently auto-repaired
    assert est.atwater_warning is not None
    assert "kJ entered as kcal" in est.atwater_warning

    # Strict USDA gtinUpc verification rejects loose mismatch
    bad_usda = {
        "foods": [{"gtinUpc": "000000111111", "description": "Wrong Item", "servingSize": 50, "foodNutrients": []}]
    }
    assert barcode_mod.parse_usda_barcode_response("012345678905", bad_usda) is None

    # Cache hit skips second OFF HTTP call
    calls = {"off": 0}

    async def fake_off(code: str):
        calls["off"] += 1
        return est

    monkeypatch.setattr(barcode_mod, "fetch_open_food_facts", fake_off)
    r1 = client.get("/api/v1/barcode/4800016644802")
    r2 = client.get("/api/v1/barcode/4800016644802", params={"servings": 2})
    assert r1.status_code == 200 and r2.status_code == 200
    assert calls["off"] == 1
    assert r2.json()["estimated_weight_g"] == 90.0


def test_label_regex_kj_comma_dual_column_ocr_fix_and_atwater_exemptions():
    # kJ-only energy must divide by 4.184
    kj_label = "Serving Size: 1 sachet (30g)\nEnergy 502 kJ\nProtein 3g\nCarbohydrate 20g\nTotal Fat 3g"
    p_kj = parse_nutrition_label_text(kj_label)
    assert 118.0 <= p_kj.calories_per_serving <= 122.0

    # European comma decimal + OCR digit confusion (O -> 0, l -> 1)
    eu_ocr = "Serving Size: 1 cup (l5Og)\nCalories 18O kcal\nProtein 5,5 g\nCarbohydrate 25,0 g\nTotal Fat 6,5 g"
    p_eu = parse_nutrition_label_text(eu_ocr)
    assert p_eu.serving_weight_g == 150.0
    assert p_eu.calories_per_serving == 180.0
    assert p_eu.protein_g == 5.5
    assert p_eu.fat_g == 6.5

    # Dual column picks first (Per Serving) column
    dual = "Nutrition Facts\nPer Serving   Per 100g\nCalories 110  367\nProtein 4g  13g\nTotal Carbohydrate 18g  60g\nTotal Fat 2g  6.7g"
    p_dual = parse_nutrition_label_text(dual)
    assert p_dual.calories_per_serving == 110.0
    assert p_dual.protein_g == 4.0

    # Atwater exemptions: low-kcal (<40) and alcohol/polyol
    assert validate_atwater(20.0, 0.0, 0.0, 0.0).skipped is True
    assert validate_atwater(150.0, 0.0, 5.0, 0.0, raw_text="Contains ethanol alcohol").skipped is True
    assert validate_atwater(120.0, 2.0, 30.0, 0.0, raw_text="Sweetened with erythritol polyol").skipped is True
    # Mismatch flagged without auto-correction
    bad = build_label_estimate(p_dual.model_copy(update={"calories_per_serving": 450.0}), product_name="Bar", servings_consumed=1.0, source="regex")
    assert bad.macros.calories_kcal == 450.0
    assert bad.atwater_warning is not None


def test_expanded_density_table_and_negative_modifier_guards():
    assert len(FOOD_DATABASE) >= 130
    assert get_food_reference("chicken adobo").label == "Chicken Adobo"
    assert get_food_reference("pandesal").label == "Pandesal"
    assert get_food_reference("sinigang").label == "Sinigang na Baboy"

    # Negative modifier guards: "apple pie" MUST NOT match "apple"
    pie_ref, _, _ = get_food_reference_match("apple pie")
    assert pie_ref.label == "Apple Pie"
    # Unknown modifier dish must fall back to mixed meal, NOT plain apple
    tart_ref, _, is_single = get_food_reference_match("apple tart")
    assert tart_ref.label != "Apple"
    assert is_single is False
    # "orange juice" matches Orange Juice, NOT Orange fruit
    assert get_food_reference("orange juice").label == "Orange Juice"


def test_multi_item_gemini_parsing_and_fast_mode_grounding(client, monkeypatch: pytest.MonkeyPatch):
    raw = json.dumps({
        "food_label": "Chicken & Rice",
        "estimated_weight_g": 300,
        "confidence": 0.91,
        "calories_kcal": 999,  # bogus LLM total — grounded rice/chicken should fix it!
        "protein_g": 50,
        "carbs_g": 50,
        "fat_g": 10,
        "fiber_g": 1,
        "container_type": "bowl",
        "items": [
            {"food_label": "Cooked White Rice", "estimated_weight_g": 150, "calories_kcal": 300, "protein_g": 2, "carbs_g": 50, "fat_g": 1, "fiber_g": 0},
            {"food_label": "Grilled Chicken Breast", "estimated_weight_g": 150, "calories_kcal": 400, "protein_g": 40, "carbs_g": 0, "fat_g": 5, "fiber_g": 0},
        ],
    })
    pred = _parse_gemini_json(raw)
    assert len(pred.items) == 2
    assert pred.container_type == "bowl"

    monkeypatch.setattr(settings, "dry_run_mode", False)
    monkeypatch.setattr(settings, "gemini_api_key", "key-xyz")

    async def fake_multi(*args, **kwargs):
        return pred

    monkeypatch.setattr(fast_mode_mod, "analyze_food_with_gemini", fake_multi)
    resp = client.post("/api/v1/scan/fast", files={"image": ("meal.jpg", b"fake", "image/jpeg")})
    assert resp.status_code == 200
    res = resp.json()["result"]
    assert res["low_confidence_container"] is True
    assert len(res["items"]) == 2
    # 150g rice (195 kcal) + 150g chicken (247.5 kcal) = 442.5 kcal (grounded, NOT bogus 999!)
    assert 440.0 <= res["macros"]["calories_kcal"] <= 445.0


def test_stage4_multicluster_retention_and_bowl_flag(tmp_path: Path):
    # Table + 2 distinct food clusters separated by 7 cm + 1 far background cluster
    pts: list[tuple[float, float, float]] = []
    for ix in range(-14, 15):
        for iy in range(-14, 15):
            pts.append((float(ix), float(iy), 0.0))
    # Cluster 1: rice mound at (-4, 0)
    for ix in range(-5, 6):
        for iy in range(-5, 6):
            pts.append((-4.0 + ix * 0.4, iy * 0.4, 2.5))
    # Cluster 2: chicken at (+4, 0)
    for ix in range(-4, 5):
        for iy in range(-4, 5):
            pts.append((4.0 + ix * 0.4, iy * 0.4, 2.0))
    # Cluster 3: distant furniture at (+35, +35)
    for k in range(15):
        pts.append((35.0 + (k % 3) * 0.4, 35.0 + (k // 3) * 0.4, 5.0))

    above, _ = remove_dominant_plane_ransac(pts, distance_threshold_cm=0.25)
    clusters = cluster_points_dbscan_multi(above, eps_cm=1.2, min_points=8, max_plate_radius_cm=18.0)
    assert len(clusters) == 2  # Both food items kept; distant cluster rejected!

    # Verify bowl sets low_confidence_container and scales down
    ply_path = tmp_path / "meal.ply"
    scale_json = tmp_path / "scale.json"
    export_gaussians_ply(ply_path, pts, [[0.8, 0.7, 0.6]] * len(pts))
    scale_json.write_text(json.dumps({"cm_per_colmap_unit": 1.0}), encoding="utf-8")

    plate_res = estimate_volume_cm3(ply_path, scale_json, tmp_path / "plate.json", container_type="plate")
    bowl_res = estimate_volume_cm3(ply_path, scale_json, tmp_path / "bowl.json", container_type="bowl")
    assert plate_res["low_confidence_container"] is False
    assert bowl_res["low_confidence_container"] is True
    assert bowl_res["volume_cm3"] < plate_res["volume_cm3"]


def test_stage4_flat_slab_and_p92_floater_resistance():
    # 10 x 8 x 0.5 cm flat slab (true = 40 cm^3)
    pts: list[tuple[float, float, float]] = []
    for ix in range(-25, 26):
        for iy in range(-25, 26):
            pts.append((ix * 0.5, iy * 0.5, 0.0))
    for ix in range(-10, 10):
        for iy in range(-8, 8):
            pts.append((ix * 0.5 + 0.25, iy * 0.5 + 0.25, 0.5))
    above, plane = remove_dominant_plane_ransac(pts, distance_threshold_cm=0.25)
    vol = compute_surface_column_volume_cm3(above, plane, voxel_size_cm=0.5)
    assert abs(vol - 40.0) / 40.0 < 0.08

    # p92 rejects a single wild floater spike inside a multi-point cell
    noisy_cell_pts = [(0.1, 0.1, 2.0) for _ in range(14)] + [(0.1, 0.1, 15.0)]
    for ix in range(4):
        for iy in range(4):
            noisy_cell_pts.append((ix * 0.4, iy * 0.4, 2.0))
    noisy_vol = compute_surface_column_volume_cm3(noisy_cell_pts, (0.0, 0.0, 1.0, 0.0), voxel_size_cm=0.4)
    assert noisy_vol < 8.0


def test_twin_mesh_bin_roundtrip_and_opt_in_endpoint(client):
    mesh = TwinMesh(
        vertices=[[float(i) * 0.5, float(i % 3), 0.25, 200, 180, 150] for i in range(40)],
        faces=[[i, i + 1, i + 2] for i in range(38)],
    )
    encoded = encode_twin_mesh_bin(mesh)
    decoded = decode_twin_mesh_bin(encoded)
    assert len(decoded.vertices) == 40
    assert len(decoded.faces) == 38
    assert math.isclose(decoded.vertices[10][0], mesh.vertices[10][0], abs_tol=0.01)

    # Create dry-run 3DGS job and verify `?mesh_format=bin` is strictly opt-in
    create_resp = client.post(
        "/api/v1/scan/3dgs",
        files={"video": ("o.mp4", b"fake-mp4", "video/mp4")},
        data={"food_label": "apple"},
    )
    job_id = create_resp.json()["job_id"]
    json_job = client.get(f"/api/v1/scan/{job_id}").json()
    assert json_job["result"]["digital_twin"]["mesh"] is not None
    assert json_job["result"]["digital_twin"]["mesh_bin"] is None

    bin_job = client.get(f"/api/v1/scan/{job_id}", params={"mesh_format": "bin"}).json()
    assert bin_job["result"]["digital_twin"]["mesh_bin"] is not None
    assert bin_job["result"]["digital_twin"]["mesh"] is None
    assert bin_job["result"]["digital_twin"]["points"] == []


def test_3tier_scale_and_non_overwrite_sanity_guard():
    # Plate-rim anchor + fusion with DAv2-Small
    ring_pts = [[12.5 * math.cos(a), 12.5 * math.sin(a), 0.0] for a in [i * 0.2 for i in range(32)]]
    plate_meta = estimate_scale_from_plate_rim(ring_pts, plate_diameter_cm=25.0)
    assert plate_meta is not None
    assert math.isclose(plate_meta["cm_per_colmap_unit"], 1.0, abs_tol=0.05)

    fused = fuse_plate_and_depth_scale(plate_meta, {"method": "metric_depth_ai", "cm_per_colmap_unit": 1.15})
    assert fused is not None
    assert fused["method"] == "plate_depth_fusion"
    assert 1.0 < fused["cm_per_colmap_unit"] < 1.15

    # ID-1 card scale recovery
    cam = CameraIntrinsics(1, "PINHOLE", 640, 480, 500, 500, 320, 240)
    p1 = CameraPose(1, "f1.jpg", 1, (1, 0, 0, 0), (0, 0, 10))
    p2 = CameraPose(2, "f2.jpg", 1, (1, 0, 0, 0), (4, 0, 10))
    card_3d = [(0.0, 0.0, 0.0), (8.56, 0.0, 0.0), (8.56, 5.398, 0.0), (0.0, 5.398, 0.0)]

    def proj(pose):
        P = cam.projection_matrix(pose)
        return [((P[0][0] * x + P[0][1] * y + P[0][2] * z + P[0][3]) / (P[2][0] * x + P[2][1] * y + P[2][2] * z + P[2][3]),
                 (P[1][0] * x + P[1][1] * y + P[1][2] * z + P[1][3]) / (P[2][0] * x + P[2][1] * y + P[2][2] * z + P[2][3]))
                for x, y, z in card_3d]

    id1 = estimate_scale_from_id1_card_corners({1: cam}, {"f1.jpg": p1, "f2.jpg": p2}, {"f1.jpg": proj(p1), "f2.jpg": proj(p2)})
    assert id1 is not None
    assert id1["method"] == "id1_card"
    assert math.isclose(id1["cm_per_colmap_unit"], 1.0, abs_tol=0.05)

    # Non-overwrite guard: Gemini MUST NOT overwrite calibrated plate_depth_fusion volume!
    huge_gemini = GeminiFoodPrediction(
        food_label="Rice", estimated_weight_g=600.0, confidence=0.9,
        calories_kcal=780, protein_g=16, carbs_g=169, fat_g=2, fiber_g=2, reasoning="",
    )
    vol, cal, method, warn = apply_gemini_sanity_guard(200.0, "plate_depth_fusion", huge_gemini, 0.85)
    assert vol == 200.0
    assert cal is True
    assert method == "plate_depth_fusion"
    assert warn is not None and "sanity warning" in warn.lower()


def test_calibration_feedback_api_and_stats(client):
    r1 = client.post(
        "/api/v1/calibration",
        json={
            "food_label": "Cooked White Rice",
            "scale_method": "plate_depth_fusion",
            "estimated_weight_g": 220.0,
            "actual_weight_g": 200.0,
            "estimated_length_cm": 11.0,
            "actual_length_cm": 10.0,
        },
    )
    assert r1.status_code == 201
    assert r1.json()["weight_error_pct"] == 10.0

    stats = client.get("/api/v1/calibration/stats").json()
    assert stats["sample_count"] == 1
    assert stats["weight_mape_pct"] == 10.0
    assert stats["length_mape_pct"] == 10.0
    assert "plate_depth_fusion" in stats["by_scale_method"]


def test_project_3d_box_to_other_keyframe():
    cam = CameraIntrinsics(1, "PINHOLE", 640, 480, 500, 500, 320, 240)
    p_src = CameraPose(1, "mid.jpg", 1, (1, 0, 0, 0), (0, 0, 10))
    p_dst = CameraPose(2, "side.jpg", 1, (1, 0, 0, 0), (-2, 0, 10))
    pts = [(x * 0.4, y * 0.4, 0.0) for x in range(-5, 6) for y in range(-5, 6)]
    box_dst = project_3d_box_to_view_box_norm1000(
        pts, cam, p_src, [250, 250, 750, 750], cam, p_dst
    )
    assert box_dst is not None
    assert len(box_dst) == 4
    # Moving camera left shifts projected object left (smaller xmin/xmax)
    assert box_dst[1] < 250.0 or box_dst[3] < 750.0


def test_aruco_detector_uses_corner_refinement_method_and_valid_hf_depth_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys
    import types

    from app.pipeline_c.metric_depth import METRIC_DEPTH_MODEL_ID
    from app.pipeline_c.stage2_poses import detect_aruco_corners_in_folder

    assert METRIC_DEPTH_MODEL_ID == "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

    created_params: list[object] = []

    class SlottedDetectorParameters:
        __slots__ = ("cornerRefinementMethod",)

        def __init__(self):
            self.cornerRefinementMethod = 0

    class FakeArucoDetector:
        def __init__(self, _aruco_dict, params):
            created_params.append(params)

        def detectMarkers(self, _img):
            return [], None, []

    fake_aruco = types.SimpleNamespace(
        DICT_4X4_50=0,
        CORNER_REFINE_SUBPIX=1,
        getPredefinedDictionary=lambda _d: object(),
        DetectorParameters=SlottedDetectorParameters,
        ArucoDetector=FakeArucoDetector,
    )
    fake_cv2 = types.SimpleNamespace(aruco=fake_aruco, imread=lambda _p: object())
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    (tmp_path / "frame_001.jpg").write_bytes(b"fake")
    detected = detect_aruco_corners_in_folder(tmp_path, target_marker_id=0)
    assert detected == {}
    assert len(created_params) == 1
    assert getattr(created_params[0], "cornerRefinementMethod") == 1


def test_all_pipeline_c_modules_import_cleanly():
    import importlib

    modules = (
        "app.pipeline_c.colmap_io",
        "app.pipeline_c.fast_mode",
        "app.pipeline_c.food_mask",
        "app.pipeline_c.metric_depth",
        "app.pipeline_c.orchestrator",
        "app.pipeline_c.stage1_frames",
        "app.pipeline_c.stage2_poses",
        "app.pipeline_c.stage3_gsplat",
        "app.pipeline_c.stage4_volume",
        "app.pipeline_c.tsdf_engine",
        "app.pipeline_c.worker",
    )
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_plate_depth_fusion_rejects_background_inflated_plate():
    # Normal agreement fuses via inverse variance
    plate = {"method": "plate_rim_anchor", "plate_diameter_cm": 25.0, "cm_per_colmap_unit": 1.0}
    depth = {"method": "metric_depth_ai", "cm_per_colmap_unit": 1.2}
    fused = fuse_plate_and_depth_scale(plate, depth)
    assert fused is not None and fused["method"] == "plate_depth_fusion"

    # Background-inflated plate radius (s_depth / s_plate > 1.8) must fall back to metric_depth_ai
    depth_far = {"method": "metric_depth_ai", "cm_per_colmap_unit": 3.5}
    overridden = fuse_plate_and_depth_scale(plate, depth_far)
    assert overridden is not None
    assert overridden["method"] == "metric_depth_ai"
    assert overridden["plate_override_reason"] == "background_inflated_plate_radius"


def test_tsdf_backprojection_recovers_world_coords():
    np = pytest.importorskip("numpy")

    from app.pipeline_c.tsdf_engine import _backproject_rgbd_to_world

    # Synthetic back-projection check: R=I, t=(0, 0, 0.5m), depth=0.5m -> world point at (0, 0, 0)
    cam = CameraIntrinsics(1, "PINHOLE", 8, 8, 10.0, 10.0, 4.0, 4.0)
    pose = CameraPose(1, "f1.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 5.0))
    depth_map = np.full((8, 8), 0.5, dtype=np.float32)
    rgb = np.full((8, 8, 3), (200, 100, 50), dtype=np.uint8)
    pts, cols = _backproject_rgbd_to_world(depth_map, rgb, cam, pose, m_per_unit=0.1, stride=4)
    assert pts.shape == (4, 3)
    # Pixel (u=4, v=4) is at index where xc=0, yc=0, zc=0.5 -> world=(0, 0, 0)
    assert np.any(np.all(np.abs(pts - np.array([0.0, 0.0, 0.0])) < 1e-3, axis=1))
    assert np.all(cols == np.array([200, 100, 50], dtype=np.uint8))


def test_gemini_plate_box_2d_and_pinhole_plate_scale():
    from app.pipeline_c.stage2_poses import estimate_scale_from_2d_plate_box

    raw = json.dumps({
        "food_label": "Cooked White Rice",
        "estimated_weight_g": 200.0,
        "confidence": 0.94,
        "calories_kcal": 260.0,
        "protein_g": 5.4,
        "carbs_g": 56.4,
        "fat_g": 0.6,
        "fiber_g": 0.8,
        "food_box_2d": [300, 320, 700, 680],
        "plate_box_2d": [180, 200, 820, 800],
        "container_type": "plate",
        "reasoning": "White rice mound on 25 cm dinner plate.",
    })
    pred = _parse_gemini_json(raw)
    assert pred.plate_box_2d == [180.0, 200.0, 820.0, 800.0]

    # Synthetic 25 cm plate at z_colmap = 4.0 (true cm_per_unit = 10.0) + 100 distant background points
    # Camera: 640x480, fx=fy=640, cx=320, cy=240 -> 2.5 COLMAP units @ z=4.0 spans 400 px (625 norm units in X)
    cam = CameraIntrinsics(1, "PINHOLE", 640, 480, 640.0, 640.0, 320.0, 240.0)
    pose = CameraPose(1, "mid.jpg", 1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 4.0))
    plate_pts = [
        [1.25 * math.cos(a), 0.7 * math.sin(a), 0.0]
        for a in [i * (2.0 * math.pi / 32.0) for i in range(32)]
    ]
    # Distant background clutter spanning 200 cm (20 COLMAP units) must NOT bias pinhole plate scale
    bg_pts = [[(i - 50) * 0.2, 8.0, 12.0] for i in range(100)]
    all_pts = plate_pts + bg_pts

    # 400 px width centered at u=320 -> u in [120, 520] -> xmin=187.5, xmax=812.5
    plate_box = [200.0, 187.5, 800.0, 812.5]
    meta = estimate_scale_from_2d_plate_box(
        {1: cam},
        {"mid.jpg": pose},
        all_pts,
        "mid.jpg",
        plate_box,
        plate_diameter_cm=25.0,
    )
    assert meta is not None
    assert meta["method"] == "plate_box_anchor"
    assert meta["samples_in_plate"] == 32
    assert math.isclose(meta["cm_per_colmap_unit"], 10.0, rel_tol=0.02)


def test_multiword_milk_dish_not_overwritten_as_whole_milk_and_highres_mesh():
    from app.pipeline_c.stage4_volume import build_food_surface_mesh

    # "pork in coconut milk" MUST NOT match single-ingredient "Whole Milk"
    ref_coconut, _, confident_coconut = get_food_reference_match("pork in coconut milk")
    assert confident_coconut is False
    assert ref_coconut.label != "Whole Milk"

    # "fried milkfish" MUST match Milkfish (Bangus), NOT Whole Milk
    ref_fish = get_food_reference("fried milkfish")
    assert ref_fish.label == "Fried Milkfish (Bangus)"

    # Synthetic 10x10 cm dome mound produces >1500 triangles with chamfered edges
    projected = [
        (x * 0.25, y * 0.25, max(0.2, 4.0 - 0.1 * ((x * 0.25 - 5.0) ** 2 + (y * 0.25 - 5.0) ** 2)))
        for x in range(41)
        for y in range(41)
    ]
    colors = [(210, 150, 90)] * len(projected)
    mesh = build_food_surface_mesh(projected, colors, cu=5.0, cv=5.0, ch=2.0, height_cm=4.0)
    assert len(mesh["faces"]) > 1500
    assert len(mesh["vertices"]) > 800
    n_verts = len(mesh["vertices"])
    assert all(0 <= i < n_verts for tri in mesh["faces"] for i in tri)


def test_speed_v1_1_health_capabilities_hot_cache_partial_result_and_frames_endpoint(client):
    import base64

    from app.schemas import JobStatus, MacroBreakdown, NutritionEstimate, PipelineStage, ScanMode
    from app.services.job_store import (
        clear_hot_jobs_cache,
        create_job,
        get_job_with_mesh_format,
        update_job_stage,
    )

    # Phase 0 capability probes present on /health
    health = client.get("/health").json()
    for cap in ("open3d_cuda", "kornia", "av", "scipy", "pycolmap"):
        assert cap in health["capabilities"]
    assert "sfm=" in health["hardware_profile"]

    # Hot job cache + progressive partial_result lifecycle (cleared when final result lands)
    clear_hot_jobs_cache()
    create_job("prog01", mode=ScanMode.THREE_DGS, dry_run=True)
    preview = NutritionEstimate(
        food_label="Cooked White Rice",
        confidence=0.92,
        estimated_weight_g=210.0,
        macros=MacroBreakdown(calories_kcal=273.0, protein_g=5.7, carbs_g=59.2, fat_g=0.6, fiber_g=0.8),
        source="Gemini Vision Preview · Refining in 3D…",
    )
    update_job_stage(
        "prog01",
        status=JobStatus.RUNNING,
        stage=PipelineStage.COLMAP_POSES,
        progress_pct=45,
        partial_result=preview,
    )
    mid_job = get_job_with_mesh_format("prog01", mesh_format="bin")
    assert mid_job is not None
    assert mid_job.partial_result is not None
    assert mid_job.partial_result.food_label == "Cooked White Rice"
    assert mid_job.result is None

    final_est = preview.model_copy(update={"estimated_weight_g": 195.0, "source": "3D (tsdf)"})
    update_job_stage(
        "prog01",
        status=JobStatus.COMPLETED,
        stage=PipelineStage.DONE,
        progress_pct=100,
        result=final_est,
    )
    done_job = get_job_with_mesh_format("prog01", mesh_format="bin")
    assert done_job is not None
    assert done_job.partial_result is None
    assert done_job.result is not None and done_job.result.estimated_weight_g == 195.0

    # TwinMeshBin uses RFC 1950 zlib header (0x78) compatible with WebView DecompressionStream('deflate')
    mesh_b64 = encode_twin_mesh_bin(
        TwinMesh(vertices=[[0.0, 0.0, 0.0, 240, 235, 220], [1.0, 0.0, 0.0, 240, 235, 220], [0.0, 1.0, 0.0, 240, 235, 220]], faces=[[0, 1, 2]])
    )
    raw_zlib = base64.b64decode(mesh_b64)
    assert raw_zlib[0] == 0x78
    decoded = decode_twin_mesh_bin(mesh_b64)
    assert len(decoded.vertices) == 3 and len(decoded.faces) == 1

    # Multi-frame upload endpoint (SPD-03) accepts >= 4 frames and skips Stage 1 decode
    frame_files = [("frames", (f"f{i}.jpg", b"\xff\xd8\xff\xe0fake-jpeg", "image/jpeg")) for i in range(6)]
    resp = client.post("/api/v1/scan/3dgs/frames", files=frame_files, data={"food_label": "apple"})
    assert resp.status_code == 200
    f_job = client.get(f"/api/v1/scan/{resp.json()['job_id']}", params={"mesh_format": "bin"}).json()
    assert f_job["status"] == "completed"
    assert f_job["result"]["digital_twin"]["mesh_bin"] is not None


def test_gpu_opencv_sfm_rotation_quaternion_roundtrip(client):
    import math
    import numpy as np

    from app.pipeline_c.colmap_io import CameraPose
    from app.pipeline_c.stage2_poses import _rotation_matrix_to_quat_wxyz

    health = client.get("/health").json()
    assert "cuda" in health["capabilities"]
    assert "gpu_opencv_sfm" in health["capabilities"]

    # Identity, 90-deg axis rotations, 180-deg edge cases, and general 3D rotation
    def rx(a: float):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

    def ry(a: float):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    def rz(a: float):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)

    test_mats = [
        np.eye(3, dtype=np.float64),
        rx(math.pi / 2),
        ry(math.pi),
        rz(math.pi),
        rx(math.pi),
        rz(0.73) @ ry(-0.41) @ rx(1.19),
    ]
    for R in test_mats:
        qw, qx, qy, qz = _rotation_matrix_to_quat_wxyz(R)
        pose = CameraPose(image_id=1, name="f.jpg", camera_id=1, qvec=(qw, qx, qy, qz), t=(0.0, 0.0, 0.0))
        R_rt = np.array(pose.rotation_matrix(), dtype=np.float64)
        assert np.allclose(R, R_rt, atol=1e-6), f"Quaternion roundtrip mismatch:\n{R}\nvs\n{R_rt}"
