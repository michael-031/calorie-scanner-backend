r"""OPT-00 Benchmark Suite: Measure p50/p95 latencies, storage/scan, and synthetic 3D accuracy.

Run from backend/:
    .\.venv\Scripts\python.exe scripts\benchmark_suite.py
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.pipeline_c.stage4_volume import (
    compute_surface_column_volume_cm3,
    remove_dominant_plane_ransac,
)
from app.schemas import MealLogCreate
from app.services import meal_log
from app.services.barcode import parse_open_food_facts_product
from app.services.db import close_all_connections, get_connection
from app.services.label_parser import parse_nutrition_label_text


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _time_ms(fn: Callable[[], object], iterations: int = 30) -> dict[str, float]:
    # Warm-up 1 call
    fn()
    times: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": round(statistics.median(times), 3),
        "p95_ms": round(_percentile(times, 95), 3),
        "mean_ms": round(sum(times) / len(times), 3),
    }


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _benchmark_synthetic_3d() -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}

    # 1. Cylinder: radius=4.0 cm, height=3.0 cm -> V = pi * 16 * 3 = 150.80 cm^3
    cyl_r, cyl_h = 4.0, 3.0
    cyl_pts: list[tuple[float, float, float]] = []
    for ix in range(-12, 13):
        for iy in range(-12, 13):
            x, y = ix * 0.35, iy * 0.35
            if x * x + y * y <= cyl_r * cyl_r:
                cyl_pts.append((x, y, cyl_h))
    cyl_true = math.pi * cyl_r * cyl_r * cyl_h
    cyl_est = compute_surface_column_volume_cm3(cyl_pts, (0.0, 0.0, 1.0, 0.0), voxel_size_cm=0.35)
    results["cylinder_4x3cm"] = {
        "true_cm3": round(cyl_true, 2),
        "est_cm3": round(cyl_est, 2),
        "err_pct": round(((cyl_est - cyl_true) / cyl_true) * 100.0, 2),
    }

    # 2. Flat slab: 10 x 8 x 0.5 cm -> V = 40.0 cm^3 (tests 0.35 cm base-slice loss when using RANSAC)
    slab_pts: list[tuple[float, float, float]] = []
    for ix in range(-25, 26):
        for iy in range(-25, 26):
            slab_pts.append((ix * 0.5, iy * 0.5, 0.0))  # table
    for ix in range(-10, 10):
        for iy in range(-8, 8):
            x, y = ix * 0.5 + 0.25, iy * 0.5 + 0.25
            slab_pts.append((x, y, 0.5))
    slab_true = 10.0 * 8.0 * 0.5
    above, plane = remove_dominant_plane_ransac(slab_pts, distance_threshold_cm=0.25)
    slab_est = compute_surface_column_volume_cm3(above, plane, voxel_size_cm=0.5)
    results["flat_slab_0.5cm"] = {
        "true_cm3": round(slab_true, 2),
        "est_cm3": round(slab_est, 2),
        "err_pct": round(((slab_est - slab_true) / slab_true) * 100.0, 2),
    }

    # 3. Hemisphere (apple): R = 4.0 cm -> V = (2/3) * pi * R^3 = 134.04 cm^3
    sph_r = 4.0
    sph_pts: list[tuple[float, float, float]] = []
    for ix in range(-14, 15):
        for iy in range(-14, 15):
            x, y = ix * 0.3, iy * 0.3
            r2 = x * x + y * y
            if r2 <= sph_r * sph_r:
                sph_pts.append((x, y, math.sqrt(sph_r * sph_r - r2)))
    sph_true = (2.0 / 3.0) * math.pi * (sph_r ** 3)
    sph_est = compute_surface_column_volume_cm3(sph_pts, (0.0, 0.0, 1.0, 0.0), voxel_size_cm=0.3)
    results["hemisphere_r4cm"] = {
        "true_cm3": round(sph_true, 2),
        "est_cm3": round(sph_est, 2),
        "err_pct": round(((sph_est - sph_true) / sph_true) * 100.0, 2),
    }

    # 4. Rice dome with floaters: rx=7.0, ry=6.0, h=4.0 cm (elliptic paraboloid V = 0.5 * pi * rx * ry * h = 263.89)
    rx, ry, h_peak = 7.0, 6.0, 4.0
    rice_pts: list[tuple[float, float, float]] = []
    for ix in range(-22, 23):
        for iy in range(-20, 21):
            x, y = ix * 0.35, iy * 0.35
            rn2 = (x / rx) ** 2 + (y / ry) ** 2
            if 0.60 <= rn2 <= 1.0:
                rice_pts.append((x, y, h_peak * (1.0 - rn2)))
    for dx in (-0.35, 0.0, 0.35):
        rice_pts.append((dx, 0.0, h_peak))
    rice_true = 0.5 * math.pi * rx * ry * h_peak
    rice_est = compute_surface_column_volume_cm3(rice_pts, (0.0, 0.0, 1.0, 0.0), voxel_size_cm=0.4)
    results["hollow_rice_dome"] = {
        "true_cm3": round(rice_true, 2),
        "est_cm3": round(rice_est, 2),
        "err_pct": round(((rice_est - rice_true) / rice_true) * 100.0, 2),
    }

    return results


def _benchmark_storage_100_scans(tmp_dir: Path) -> dict[str, float]:
    orig_runs = settings.runs_dir
    orig_db = settings.db_path
    orig_dry = settings.dry_run_mode
    runs_dir = tmp_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_dir / "calscan_bench.db"

    settings.runs_dir = runs_dir
    settings.db_path = db_path
    settings.dry_run_mode = True
    try:
        client = TestClient(app)
        fake_img = b"\xff\xd8\xff\xe0" + (b"X" * 16_000)  # 16 KB synthetic upload
        fake_vid = b"\x00\x00\x00\x18ftypmp42" + (b"V" * 40_000)  # 40 KB synthetic video
        t0 = time.perf_counter()
        for i in range(50):
            r = client.post(
                "/api/v1/scan/fast",
                files={"image": (f"meal_{i}.jpg", fake_img, "image/jpeg")},
                data={"food_hint": "apple"},
            )
            assert r.status_code == 200
        for i in range(50):
            r = client.post(
                "/api/v1/scan/3dgs",
                files={"video": (f"orbit_{i}.mp4", fake_vid, "video/mp4")},
                data={"food_label": "banana"},
            )
            assert r.status_code == 200
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        get_connection().execute("PRAGMA wal_checkpoint(TRUNCATE);")
        runs_bytes = _dir_size_bytes(runs_dir)
        db_bytes = _dir_size_bytes(db_path) + _dir_size_bytes(db_path.with_name(db_path.name + "-wal"))
        total_bytes = runs_bytes + db_bytes
        return {
            "scans": 100,
            "runs_bytes": runs_bytes,
            "db_bytes": db_bytes,
            "total_bytes": total_bytes,
            "bytes_per_scan": round(total_bytes / 100.0, 1),
            "kb_per_scan": round((total_bytes / 100.0) / 1024.0, 2),
            "elapsed_ms_100_scans": round(elapsed_ms, 1),
        }
    finally:
        close_all_connections()
        settings.runs_dir = orig_runs
        settings.db_path = orig_db
        settings.dry_run_mode = orig_dry


def run_benchmarks() -> dict:
    with tempfile.TemporaryDirectory(prefix="calscan_bench_") as td:
        tmp_dir = Path(td)
        orig_db = settings.db_path
        settings.db_path = tmp_dir / "bench.db"
        try:
            meal_log.init_db()
            sqlite_add = _time_ms(
                lambda: meal_log.add_meal_log(
                    MealLogCreate(
                        food_label="Benchmark Rice",
                        estimated_weight_g=150.0,
                        calories_kcal=195.0,
                        protein_g=4.0,
                        carbs_g=42.3,
                        fat_g=0.5,
                        logged_date="2026-12-19",
                    )
                ),
                iterations=40,
            )
            sqlite_summary = _time_ms(
                lambda: meal_log.get_daily_summary(target_date="2026-12-19"),
                iterations=50,
            )
        finally:
            close_all_connections()
            settings.db_path = orig_db

        off_sample = {
            "status": 1,
            "product": {
                "product_name": "Greek Yogurt",
                "brands": "Chobani",
                "serving_size": "150 g",
                "serving_quantity": 150,
                "nutriments": {
                    "energy-kcal_serving": 90,
                    "proteins_serving": 15,
                    "carbohydrates_serving": 6,
                    "fat_serving": 0,
                    "fiber_serving": 0,
                },
            },
        }
        barcode_parse = _time_ms(
            lambda: parse_open_food_facts_product("0894700010045", off_sample),
            iterations=100,
        )

        label_text = (
            "Nutrition Facts\nServing size 1 bar (40g)\nCalories 180\n"
            "Total Fat 6g\nTotal Carbohydrate 20g\nDietary Fiber 3g\nProtein 12g\n"
        )
        label_parse = _time_ms(lambda: parse_nutrition_label_text(label_text), iterations=100)

        # Stage 4 synthetic point cloud timing (1,600 points)
        pts = [(ix * 0.4, iy * 0.4, 3.0 if ix * ix + iy * iy < 100 else 0.0) for ix in range(-20, 20) for iy in range(-20, 20)]
        stage4_col = _time_ms(
            lambda: compute_surface_column_volume_cm3(pts, (0.0, 0.0, 1.0, 0.0), voxel_size_cm=0.4),
            iterations=20,
        )

        synth_acc = _benchmark_synthetic_3d()
        storage_100 = _benchmark_storage_100_scans(tmp_dir / "storage")

        return {
            "sqlite_add_meal": sqlite_add,
            "sqlite_daily_summary": sqlite_summary,
            "barcode_parse": barcode_parse,
            "label_regex_parse": label_parse,
            "stage4_column_volume": stage4_col,
            "synthetic_3d_accuracy": synth_acc,
            "storage_100_scans": storage_100,
        }


if __name__ == "__main__":
    import logging
    logging.disable(logging.CRITICAL)
    report = run_benchmarks()
    print(json.dumps(report, indent=2))
