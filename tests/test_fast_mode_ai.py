"""Tests for Fast Mode AI food recognition (Gemini Vision primary + YOLOv8n fallback)."""

from __future__ import annotations

import pytest

from app.config import settings
from app.observability.metrics import metrics
from app.pipeline_c import fast_mode as fast_mode_mod
from app.services.gemini_vision import GeminiFoodPrediction, _parse_gemini_json


def test_parse_gemini_json_handles_fenced_response():
    raw = """```json
    {
      "food_label": "Grilled Chicken Breast with Rice",
      "estimated_weight_g": 280,
      "confidence": 0.92,
      "calories_kcal": 410,
      "protein_g": 45,
      "carbs_g": 44,
      "fat_g": 5.5,
      "fiber_g": 0.8,
      "reasoning": "One medium chicken breast with roughly 1 cup of white rice."
    }
    ```"""
    pred = _parse_gemini_json(raw)
    assert pred.food_label == "Grilled Chicken Breast with Rice"
    assert pred.estimated_weight_g == 280.0
    assert pred.calories_kcal == 410.0
    assert pred.protein_g == 45.0


def test_fast_scan_uses_gemini_vision_and_scales_with_kitchen_weight(client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "dry_run_mode", False)
    monkeypatch.setattr(settings, "gemini_api_key", "test-key-123")
    monkeypatch.setattr(settings, "fast_mode_provider", "auto")

    async def fake_gemini(image_path, food_hint=None, **kwargs):
        return GeminiFoodPrediction(
            food_label="Grilled Chicken Breast",
            estimated_weight_g=200.0,
            confidence=0.93,
            calories_kcal=330.0,
            protein_g=62.0,
            carbs_g=0.0,
            fat_g=7.2,
            fiber_g=0.0,
            reasoning="Approx 200g grilled chicken breast on plate.",
        )

    monkeypatch.setattr(fast_mode_mod, "analyze_food_with_gemini", fake_gemini)

    resp = client.post(
        "/api/v1/scan/fast",
        files={"image": ("chicken.jpg", b"fake-jpeg", "image/jpeg")},
        data={"weight_override_g": "100"},
    )
    assert resp.status_code == 200
    job = resp.json()
    assert job["result"]["food_label"] == "Grilled Chicken Breast"
    assert job["result"]["estimated_weight_g"] == 100.0
    assert job["result"]["macros"]["calories_kcal"] == 165.0
    assert job["result"]["macros"]["protein_g"] == 31.0
    assert "Gemini Vision" in job["result"]["source"]
    assert "Scaled to kitchen scale weight" in job["result"]["notes"]

    span_stages = [s["stage"] for s in job["spans"]]
    assert "gemini_vision_inference" in span_stages


def test_fast_scan_falls_back_to_yolo_when_gemini_fails(client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "dry_run_mode", False)
    monkeypatch.setattr(settings, "gemini_api_key", "test-key-123")
    monkeypatch.setattr(settings, "fast_mode_provider", "auto")

    async def failing_gemini(*args, **kwargs):
        raise RuntimeError("429 quota exceeded")

    async def fake_usda(_label: str):
        return None

    monkeypatch.setattr(fast_mode_mod, "analyze_food_with_gemini", failing_gemini)
    monkeypatch.setattr(fast_mode_mod, "_try_yolo_detect", lambda _p: ("banana", 0.87))
    monkeypatch.setattr(fast_mode_mod, "fetch_usda_per_100g", fake_usda)

    resp = client.post(
        "/api/v1/scan/fast",
        files={"image": ("banana.jpg", b"fake-jpeg", "image/jpeg")},
    )
    assert resp.status_code == 200
    job = resp.json()
    assert job["result"]["food_label"] == "Banana"
    assert job["result"]["confidence"] == 0.87
    assert "Identified via local YOLOv8n" in job["result"]["notes"]

    # Observability recorded both the Gemini error and YOLO fallback call
    stages = metrics.snapshot()["pipeline_stages"]
    assert stages["gemini_vision_inference"]["errors"] == 1
    assert stages["yolo_local_inference"]["calls"] == 1


def test_health_reports_gemini_vision_capability(client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "gemini_api_key", "")
    assert client.get("/health").json()["capabilities"]["gemini_vision"] is False

    monkeypatch.setattr(settings, "gemini_api_key", "AIza-fake-key")
    assert client.get("/health").json()["capabilities"]["gemini_vision"] is True
