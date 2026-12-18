"""Tests for Pipeline A Barcode Scanning API (Open Food Facts + USDA fallback)."""

from __future__ import annotations

import pytest

from app.observability.metrics import metrics
from app.schemas import MacroBreakdown, NutritionEstimate
from app.services import barcode as barcode_mod


def test_parse_open_food_facts_per_serving():
    payload = {
        "status": 1,
        "product": {
            "product_name": "Greek Yogurt Plain",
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
    est = barcode_mod.parse_open_food_facts_product("0894700010045", payload)
    assert est is not None
    assert est.food_label == "Chobani — Greek Yogurt Plain"
    assert est.estimated_weight_g == 150.0
    assert est.macros.calories_kcal == 90.0
    assert est.macros.protein_g == 15.0
    assert est.source == "Open Food Facts"


def test_parse_open_food_facts_falls_back_to_per_100g_scaling():
    payload = {
        "status": 1,
        "product": {
            "product_name": "Rolled Oats",
            "brands": "Quaker",
            "serving_size": "40 g",
            "serving_quantity": 40,
            "nutriments": {
                "energy-kcal_100g": 375,
                "proteins_100g": 12.5,
                "carbohydrates_100g": 67.5,
                "fat_100g": 7.5,
                "fiber_100g": 10.0,
            },
        },
    }
    est = barcode_mod.parse_open_food_facts_product("0030000010204", payload)
    assert est is not None
    assert est.estimated_weight_g == 40.0
    assert est.macros.calories_kcal == 150.0
    assert est.macros.protein_g == 5.0


def test_parse_open_food_facts_prepared_serving_milo_24g():
    """Regression test for powdered drinks like Milo 24g using *_prepared_serving keys."""
    payload = {
        "status": 1,
        "product": {
            "product_name": "milo 24g",
            "serving_size": "1 portion (24 g)",
            "serving_quantity": 24,
            "nutriments": {
                "energy-kcal_prepared_serving": 94,
                "proteins_prepared_serving": 3.2,
                "carbohydrates_prepared_serving": 14.6,
                "fat_prepared_serving": 2.5,
                "fiber_prepared_serving": 0.8,
            },
        },
    }
    est = barcode_mod.parse_open_food_facts_product("4800361413480", payload)
    assert est is not None
    assert est.estimated_weight_g == 24.0
    assert est.macros.calories_kcal == 94.0
    assert est.macros.protein_g == 3.2
    assert est.macros.carbs_g == 14.6
    assert est.macros.fat_g == 2.5
    assert est.macros.fiber_g == 0.8
    assert "(as prepared)" in (est.notes or "")


def test_barcode_endpoint_returns_off_result(client, monkeypatch: pytest.MonkeyPatch):
    async def fake_off(code: str):
        return NutritionEstimate(
            food_label="Century Tuna Flakes in Water",
            confidence=0.98,
            estimated_weight_g=155.0,
            macros=MacroBreakdown(calories_kcal=140.0, protein_g=32.0, carbs_g=0.0, fat_g=1.5),
            source="Open Food Facts",
            notes=f"Barcode {code}",
        )

    monkeypatch.setattr(barcode_mod, "fetch_open_food_facts", fake_off)

    resp = client.get("/api/v1/barcode/4800016644801")
    assert resp.status_code == 200
    body = resp.json()
    assert body["food_label"] == "Century Tuna Flakes in Water"
    assert body["macros"]["protein_g"] == 32.0
    assert metrics.snapshot()["pipeline_stages"]["barcode_lookup_off"]["calls"] == 1


def test_barcode_endpoint_falls_back_to_usda_when_off_misses(client, monkeypatch: pytest.MonkeyPatch):
    async def fake_off(_code: str):
        return None

    async def fake_usda(code: str):
        return NutritionEstimate(
            food_label="USDA Branded Protein Bar",
            confidence=0.95,
            estimated_weight_g=60.0,
            macros=MacroBreakdown(calories_kcal=210.0, protein_g=20.0, carbs_g=22.0, fat_g=7.0),
            source="USDA FoodData Central (Branded)",
            notes=f"Barcode {code}",
        )

    monkeypatch.setattr(barcode_mod, "fetch_open_food_facts", fake_off)
    monkeypatch.setattr(barcode_mod, "fetch_usda_by_barcode", fake_usda)

    resp = client.get("/api/v1/barcode/012345678905")
    assert resp.status_code == 200
    assert resp.json()["source"] == "USDA FoodData Central (Branded)"
    assert metrics.snapshot()["pipeline_stages"]["barcode_lookup_usda"]["calls"] == 1


def test_barcode_endpoint_validates_format_and_404(client, monkeypatch: pytest.MonkeyPatch):
    bad = client.get("/api/v1/barcode/abc-not-valid")
    assert bad.status_code == 400

    async def fake_none(_code: str):
        return None

    monkeypatch.setattr(barcode_mod, "fetch_open_food_facts", fake_none)
    monkeypatch.setattr(barcode_mod, "fetch_usda_by_barcode", fake_none)
    missing = client.get("/api/v1/barcode/9999999999999")
    assert missing.status_code == 404


def test_barcode_endpoint_scales_by_servings_and_custom_ml(client, monkeypatch: pytest.MonkeyPatch):
    async def fake_off(code: str):
        return NutritionEstimate(
            food_label="Fresh Milk",
            confidence=0.98,
            estimated_weight_g=200.0,
            macros=MacroBreakdown(calories_kcal=120.0, protein_g=6.0, carbs_g=10.0, fat_g=6.0),
            source="Open Food Facts",
            notes=f"Barcode {code} · Per serving (200 ml).",
        )

    monkeypatch.setattr(barcode_mod, "fetch_open_food_facts", fake_off)

    # 2 servings -> 400 mL, 240 kcal
    r_servings = client.get("/api/v1/barcode/4800016644801", params={"servings": 2})
    assert r_servings.status_code == 200
    assert r_servings.json()["estimated_weight_g"] == 400.0
    assert r_servings.json()["macros"]["calories_kcal"] == 240.0
    assert r_servings.json()["macros"]["protein_g"] == 12.0

    # Custom 100 mL -> half of 200 mL serving = 60 kcal
    r_ml = client.get("/api/v1/barcode/4800016644801", params={"amount": 100})
    assert r_ml.status_code == 200
    assert r_ml.json()["estimated_weight_g"] == 100.0
    assert r_ml.json()["macros"]["calories_kcal"] == 60.0
    assert r_ml.json()["macros"]["protein_g"] == 3.0
