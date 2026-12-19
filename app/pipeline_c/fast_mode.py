"""Pipeline C — Fast Mode: Single-photo multi-item AI food recognition.

Optimizations (OPT-04 / OPT-07):
1. Gemini Vision (downscaled 640px WebP, pooled HTTP, multi-item schema).
2. USDA/local macro grounding ONLY on confident single-ingredient matches (or exact table dishes).
3. Offline detector cached as a module-level singleton (ONNX INT8 preferred, YOLO fallback cached once).
4. Fixes silent "Apple" fabrication bug: returns explicit error when live VLM fails and no hint/detection exists.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Optional

from app.config import settings
from app.observability.tracing import trace_stage
from app.schemas import FoodItemEstimate, MacroBreakdown, NutritionEstimate, TraceSpan
from app.services.density import (
    calculate_macros_from_weight,
    fetch_usda_per_100g,
    get_food_reference,
    get_food_reference_match,
)
from app.services.gemini_vision import GeminiFoodPrediction, analyze_food_with_gemini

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

_DETECTOR_LOCK = threading.Lock()
_OFFLINE_DETECTOR: Optional[object] = None
_OFFLINE_DETECTOR_KIND: str = "none"


def _estimate_from_gemini(
    pred: GeminiFoodPrediction,
    weight_override_g: Optional[float],
) -> NutritionEstimate:
    ref, match_score, is_confident_single = get_food_reference_match(pred.food_label)
    if weight_override_g and weight_override_g > 0:
        scale = weight_override_g / max(pred.estimated_weight_g, 1.0)
        final_weight = round(weight_override_g, 1)
        scale_note = f" Scaled to kitchen scale weight ({final_weight}g)."
    else:
        scale = 1.0
        final_weight = pred.estimated_weight_g
        scale_note = ""

    # Ground multi-item entries safely
    grounded_items: Optional[list[FoodItemEstimate]] = None
    if pred.items:
        grounded_items = []
        tot_cal = tot_p = tot_c = tot_f = tot_fib = 0.0
        for item in pred.items:
            iw = round(item.estimated_weight_g * scale, 1)
            iref, iscore, isingle = get_food_reference_match(item.food_label)
            if isingle or iscore >= 0.95:
                imacros, isrc = calculate_macros_from_weight(iref.label, iw)
                idens = iref.density_g_per_cm3
            else:
                imacros = MacroBreakdown(
                    calories_kcal=round(item.calories_kcal * scale, 1),
                    protein_g=round(item.protein_g * scale, 1),
                    carbs_g=round(item.carbs_g * scale, 1),
                    fat_g=round(item.fat_g * scale, 1),
                    fiber_g=round(item.fiber_g * scale, 1),
                )
                isrc = f"Gemini Vision ({settings.gemini_model})"
                idens = item.density_g_per_cm3 or iref.density_g_per_cm3

            tot_cal += imacros.calories_kcal
            tot_p += imacros.protein_g
            tot_c += imacros.carbs_g
            tot_f += imacros.fat_g
            tot_fib += imacros.fiber_g
            grounded_items.append(
                FoodItemEstimate(
                    food_label=item.food_label,
                    estimated_weight_g=iw,
                    density_g_per_cm3=idens,
                    macros=imacros,
                    state=item.state,
                    container_type=item.container_type,
                    source=isrc,
                    confidence=item.confidence,
                )
            )
        macros = MacroBreakdown(
            calories_kcal=round(tot_cal, 1),
            protein_g=round(tot_p, 1),
            carbs_g=round(tot_c, 1),
            fat_g=round(tot_f, 1),
            fiber_g=round(tot_fib, 1),
        )
        source = f"Gemini Vision ({settings.gemini_model}) · Multi-Item Grounded"
    elif is_confident_single or match_score >= 0.95:
        macros, _ = calculate_macros_from_weight(ref.label, final_weight)
        source = f"Gemini Vision ({settings.gemini_model}) · USDA Grounded"
    else:
        macros = MacroBreakdown(
            calories_kcal=round(pred.calories_kcal * scale, 1),
            protein_g=round(pred.protein_g * scale, 1),
            carbs_g=round(pred.carbs_g * scale, 1),
            fat_g=round(pred.fat_g * scale, 1),
            fiber_g=round(pred.fiber_g * scale, 1),
        )
        source = f"Gemini Vision ({settings.gemini_model})"

    is_bowl = pred.container_type == "bowl"
    notes = (pred.reasoning + scale_note).strip() or None
    if is_bowl:
        bowl_note = "Bowl detected: depth cannot be measured reliably from one photo."
        notes = f"{notes} {bowl_note}".strip() if notes else bowl_note

    return NutritionEstimate(
        food_label=pred.food_label,
        confidence=pred.confidence if (is_confident_single or match_score >= 0.95 or pred.items) else min(pred.confidence, 0.78),
        volume_cm3=None,
        density_g_per_cm3=pred.density_g_per_cm3 or ref.density_g_per_cm3,
        estimated_weight_g=final_weight,
        macros=macros,
        source=source,
        notes=notes,
        items=grounded_items,
        container_type=pred.container_type,
        low_confidence_container=is_bowl,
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

    # 2. Try cached offline detector singleton (ONNX INT8 preferred, YOLO fallback cached once)
    detected_label = (food_hint or "").strip()
    confidence = 0.85 if detected_label else 0.0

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
        elif detected_label:
            fallback_reasons.append("YOLOv8n unavailable or no COCO food detected; used explicit food hint.")
        else:
            detail = " ".join(fallback_reasons) or "No vision provider available."
            raise RuntimeError(
                f"Food recognition degraded: {detail} Provide a food hint or configure GEMINI_API_KEY."
            )

    if not detected_label:
        detail = " ".join(fallback_reasons) or "No vision provider configured."
        raise RuntimeError(
            f"Food recognition degraded: {detail} Provide a food hint or configure GEMINI_API_KEY."
        )

    # 3. Lookup macros via cached USDA FoodData Central + local fallback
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


def _get_offline_detector():
    """Load ONNX INT8 model or YOLOv8n weights ONCE per process (never per request)."""
    global _OFFLINE_DETECTOR, _OFFLINE_DETECTOR_KIND
    if _OFFLINE_DETECTOR is not None:
        return _OFFLINE_DETECTOR, _OFFLINE_DETECTOR_KIND

    with _DETECTOR_LOCK:
        if _OFFLINE_DETECTOR is not None:
            return _OFFLINE_DETECTOR, _OFFLINE_DETECTOR_KIND

        onnx_path = settings.base_dir / "data" / "models" / "yolov8n_int8.onnx"
        if onnx_path.exists():
            try:
                from ultralytics import YOLO  # type: ignore

                _OFFLINE_DETECTOR = YOLO(str(onnx_path), task="detect")
                _OFFLINE_DETECTOR_KIND = "onnx_int8"
                return _OFFLINE_DETECTOR, _OFFLINE_DETECTOR_KIND
            except Exception:
                pass

        try:
            from ultralytics import YOLO  # type: ignore

            _OFFLINE_DETECTOR = YOLO("yolov8n.pt")
            _OFFLINE_DETECTOR_KIND = "pt"
            return _OFFLINE_DETECTOR, _OFFLINE_DETECTOR_KIND
        except ImportError:
            return None, "none"


def _try_yolo_detect(image_path: Path) -> Optional[tuple[str, float]]:
    model, _kind = _get_offline_detector()
    if model is None:
        return None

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
