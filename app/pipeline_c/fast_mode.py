"""Pipeline C — Fast Mode: Single-photo AI food recognition.

Provider priority (configurable via FAST_MODE_PROVIDER=auto|gemini|yolo):
1. Gemini Vision (`gemini-3.5-flash-lite` via REST): best accuracy for whole foods & plated meals.
2. Local YOLOv8n (`ultralytics`): offline fallback for common whole foods.
3. Food hint / default serving + USDA lookup: guarantees graceful degradation.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from app.config import settings
from app.observability.tracing import trace_stage
from app.schemas import MacroBreakdown, NutritionEstimate, TraceSpan
from app.services.density import (
    calculate_macros_from_weight,
    fetch_usda_per_100g,
    get_food_reference,
)
from app.services.gemini_vision import GeminiFoodPrediction, analyze_food_with_gemini

# Subset of COCO classes that correspond to whole foods / meals
COCO_FOOD_LABELS = {
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
}


def _estimate_from_gemini(
    pred: GeminiFoodPrediction,
    weight_override_g: Optional[float],
) -> NutritionEstimate:
    ref = get_food_reference(pred.food_label)
    if weight_override_g and weight_override_g > 0:
        scale = weight_override_g / max(pred.estimated_weight_g, 1.0)
        final_weight = round(weight_override_g, 1)
        scale_note = f" Scaled to kitchen scale weight ({final_weight}g)."
    else:
        scale = 1.0
        final_weight = pred.estimated_weight_g
        scale_note = ""

    macros = MacroBreakdown(
        calories_kcal=round(pred.calories_kcal * scale, 1),
        protein_g=round(pred.protein_g * scale, 1),
        carbs_g=round(pred.carbs_g * scale, 1),
        fat_g=round(pred.fat_g * scale, 1),
        fiber_g=round(pred.fiber_g * scale, 1),
    )
    notes = (pred.reasoning + scale_note).strip() or None

    return NutritionEstimate(
        food_label=pred.food_label,
        confidence=pred.confidence,
        volume_cm3=None,
        density_g_per_cm3=ref.density_g_per_cm3,
        estimated_weight_g=final_weight,
        macros=macros,
        source=f"Gemini Vision ({settings.gemini_model})",
        notes=notes,
    )


async def run_fast_mode(
    image_path: Path,
    food_hint: Optional[str] = None,
    weight_override_g: Optional[float] = None,
    dry_run: bool = False,
    *,
    gemini_api_key: Optional[str] = None,
    job_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    spans_out: Optional[list[TraceSpan]] = None,
) -> NutritionEstimate:
    if dry_run:
        ref = get_food_reference((food_hint or "").strip() or "apple")
        weight_g = weight_override_g if (weight_override_g and weight_override_g > 0) else ref.default_serving_g
        macros, source = calculate_macros_from_weight(ref.label, weight_g)
        return NutritionEstimate(
            food_label=ref.label,
            confidence=0.88 if food_hint else 0.72,
            volume_cm3=None,
            density_g_per_cm3=ref.density_g_per_cm3,
            estimated_weight_g=round(weight_g, 1),
            macros=macros,
            source=source,
            notes="Dry-run mode active — set DRY_RUN_MODE=false and GEMINI_API_KEY for live Vision AI.",
        )

    provider = settings.fast_mode_provider.strip().lower()
    fallback_reasons: list[str] = []

    # 1. Try Gemini Vision (primary)
    effective_key = settings.gemini_api_key.strip() or (gemini_api_key or "").strip()
    if provider in ("auto", "gemini") and effective_key:
        try:
            with trace_stage(
                "gemini_vision_inference",
                job_id=job_id,
                trace_id=trace_id,
                spans_out=spans_out,
            ):
                pred = await analyze_food_with_gemini(image_path, food_hint=food_hint, api_key=effective_key)
            return _estimate_from_gemini(pred, weight_override_g)
        except Exception as exc:
            fallback_reasons.append(f"Gemini Vision unavailable ({exc})")

    # 2. Try local YOLOv8n (offline fallback)
    detected_label = (food_hint or "").strip() or "apple"
    confidence = 0.85 if food_hint else 0.70

    if provider in ("auto", "yolo"):
        with trace_stage(
            "yolo_local_inference",
            job_id=job_id,
            trace_id=trace_id,
            spans_out=spans_out,
        ):
            yolo_result = await asyncio.to_thread(_try_yolo_detect, image_path)

        if yolo_result is not None:
            detected_label, confidence = yolo_result
            fallback_reasons.append("Identified via local YOLOv8n.")
        else:
            fallback_reasons.append("YOLOv8n unavailable or no COCO food detected; used food hint/default.")

    # 3. Lookup macros via USDA FoodData Central + local fallback
    ref = get_food_reference(detected_label)
    weight_g = weight_override_g if (weight_override_g and weight_override_g > 0) else ref.default_serving_g
    usda = await fetch_usda_per_100g(ref.label)
    macros, source = calculate_macros_from_weight(ref.label, weight_g, usda_override=usda)

    return NutritionEstimate(
        food_label=ref.label,
        confidence=round(confidence, 2),
        volume_cm3=None,
        density_g_per_cm3=ref.density_g_per_cm3,
        estimated_weight_g=round(weight_g, 1),
        macros=macros,
        source=source,
        notes=" ".join(fallback_reasons) or None,
    )


def _try_yolo_detect(image_path: Path) -> Optional[tuple[str, float]]:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        return None

    model = YOLO("yolov8n.pt")
    results = model.predict(source=str(image_path), verbose=False, imgsz=640)
    if not results:
        return None

    best_label: Optional[str] = None
    best_conf = 0.0
    names = results[0].names
    for box in results[0].boxes:
        cls_name = str(names[int(box.cls[0])]).lower()
        conf = float(box.conf[0])
        if cls_name in COCO_FOOD_LABELS and conf > best_conf:
            best_label = cls_name
            best_conf = conf

    return (best_label, best_conf) if best_label else None
