"""Tests for Pipeline B: Nutrition Facts Label OCR & Parsing API."""

from __future__ import annotations

import pytest

from app.api import routes_label
from app.config import settings
from app.observability.metrics import metrics
from app.schemas import NutritionLabelData
from app.services.label_parser import parse_nutrition_label_text


def test_regex_parser_extracts_us_nutrition_facts():
    ocr_text = """
    Nutrition Facts
    8 servings per container
    Serving size 2/3 cup (55g)
    Amount per serving
    Calories 230
    Total Fat 8g
    Total Carbohydrate 37g
    Dietary Fiber 4g
    Protein 3g
    """
    parsed = parse_nutrition_label_text(ocr_text)
    assert parsed.serving_weight_g == 55.0
    assert parsed.servings_per_container == 8.0
    assert parsed.calories_per_serving == 230.0
    assert parsed.fat_g == 8.0
    assert parsed.carbs_g == 37.0
    assert parsed.fiber_g == 4.0
    assert parsed.protein_g == 3.0


def test_regex_parser_extracts_philippine_energy_label():
    ocr_text = """
    NUTRITION INFORMATION
    Serving Size: 1 pack (30g)
    Servings Per Pack: 1
    Energy 140 kcal
    Protein 5g
    Carbohydrates 21g
    Fats 4g
    Dietary Fibre 2g
    """
    parsed = parse_nutrition_label_text(ocr_text)
    assert parsed.serving_weight_g == 30.0
    assert parsed.calories_per_serving == 140.0
    assert parsed.protein_g == 5.0
    assert parsed.carbs_g == 21.0
    assert parsed.fat_g == 4.0
    assert parsed.fiber_g == 2.0


def test_label_scan_endpoint_scales_by_servings_consumed(client):
    ocr_text = "Serving Size: 1 bar (40g)\nCalories 180\nProtein 12g\nTotal Carbohydrate 20g\nTotal Fat 6g"
    resp = client.post(
        "/api/v1/label/scan",
        data={
            "raw_ocr_text": ocr_text,
            "product_name": "Oat Protein Bar",
            "servings_consumed": "2",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["servings_consumed"] == 2.0
    assert body["estimate"]["food_label"] == "Oat Protein Bar"
    assert body["estimate"]["estimated_weight_g"] == 80.0
    assert body["estimate"]["macros"]["calories_kcal"] == 360.0
    assert body["estimate"]["macros"]["protein_g"] == 24.0
    assert metrics.snapshot()["pipeline_stages"]["label_regex_parse"]["calls"] == 1


def test_label_scan_uses_gemini_ocr_when_live(client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "dry_run_mode", False)

    async def fake_gemini_label(_path):
        return (
            "SkyFlakes Crackers",
            NutritionLabelData(
                serving_size="1 pack (25g)",
                serving_weight_g=25.0,
                servings_per_container=1.0,
                calories_per_serving=120.0,
                protein_g=3.0,
                carbs_g=17.0,
                fat_g=4.5,
                fiber_g=1.0,
            ),
        )

    monkeypatch.setattr(routes_label, "analyze_nutrition_label_with_gemini", fake_gemini_label)

    resp = client.post(
        "/api/v1/label/scan",
        files={"image": ("label.jpg", b"fake-jpeg", "image/jpeg")},
        data={"servings_consumed": "1.5"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["estimate"]["food_label"] == "SkyFlakes Crackers"
    assert body["estimate"]["macros"]["calories_kcal"] == 180.0
    assert body["estimate"]["estimated_weight_g"] == 37.5
    assert metrics.snapshot()["pipeline_stages"]["label_gemini_ocr"]["calls"] == 1


def test_label_scan_requires_image_or_text(client):
    resp = client.post("/api/v1/label/scan", data={"servings_consumed": "1"})
    assert resp.status_code == 400
