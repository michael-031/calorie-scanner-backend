"""Pipeline B REST endpoint: Tiered Nutrition Facts label OCR + streaming upload + cleanup."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile

from app.config import settings
from app.observability.tracing import trace_stage
from app.schemas import LabelScanResponse, NutritionLabelData
from app.services.db import cache_get_scan_hash, cache_set_scan_hash
from app.services.label_parser import (
    analyze_nutrition_label_with_gemini,
    build_label_estimate,
    parse_nutrition_label_text,
    try_local_ocr,
)
from app.services.nutrition_validation import validate_atwater
from app.services.storage import ephemeral_job_dir, stream_upload_to_file

router = APIRouter(prefix="/api/v1/label", tags=["Pipeline B — Nutrition Facts Label OCR"])


@router.post("/scan", response_model=LabelScanResponse)
async def scan_nutrition_label(
    image: Optional[UploadFile] = File(default=None),
    raw_ocr_text: Optional[str] = Form(default=None),
    product_name: Optional[str] = Form(default=None),
    servings_consumed: float = Form(default=1.0),
    x_gemini_key: Optional[str] = Header(default=None, alias="X-Gemini-Key"),
) -> LabelScanResponse:
    """Parse a Nutrition Facts label from on-device OCR text or photo (RapidOCR -> Atwater -> Gemini)."""
    if image is None and not (raw_ocr_text and raw_ocr_text.strip()):
        raise HTTPException(
            status_code=400,
            detail="Provide either a Nutrition Facts label photo ('image') or 'raw_ocr_text'.",
        )

    # 1. Direct regex parse when OCR text is supplied
    if raw_ocr_text and raw_ocr_text.strip():
        with trace_stage("label_regex_parse"):
            parsed = parse_nutrition_label_text(raw_ocr_text)
        name = (product_name or "").strip() or "Nutrition Label Item"
        estimate = build_label_estimate(
            parsed,
            product_name=name,
            servings_consumed=servings_consumed,
            source="Nutrition Label Regex Parser",
            raw_text=raw_ocr_text,
        )
        return LabelScanResponse(
            parsed_label=parsed,
            servings_consumed=servings_consumed,
            estimate=estimate,
        )

    assert image is not None
    job_id = f"label_{uuid.uuid4().hex[:10]}"
    ext = Path(image.filename or "label.jpg").suffix or ".jpg"

    with ephemeral_job_dir(job_id) as run_dir:
        image_path = run_dir / f"label{ext}"
        _size, digest = await stream_upload_to_file(image, image_path)

        # Exact SHA-256 retry cache (no perceptual hashing)
        if not settings.dry_run_mode:
            cached = cache_get_scan_hash(digest, "label")
            if cached is not None:
                parsed = NutritionLabelData.model_validate(cached["parsed_label"])
                name = (product_name or "").strip() or cached.get("detected_name", "Nutrition Label Item")
                estimate = build_label_estimate(
                    parsed,
                    product_name=name,
                    servings_consumed=servings_consumed,
                    source=f"{cached.get('source', 'Label Cache')} (Cached)",
                )
                return LabelScanResponse(
                    parsed_label=parsed,
                    servings_consumed=servings_consumed,
                    estimate=estimate,
                )

        # 2. Dry-run simulation when DRY_RUN_MODE=true
        if settings.dry_run_mode:
            parsed = NutritionLabelData(
                serving_size="1 sachet (30g)",
                serving_weight_g=30.0,
                servings_per_container=1.0,
                calories_per_serving=120.0,
                protein_g=4.0,
                carbs_g=20.0,
                fat_g=2.5,
                fiber_g=1.5,
            )
            name = (product_name or "").strip() or "Sample Nutrition Label"
            estimate = build_label_estimate(
                parsed,
                product_name=name,
                servings_consumed=servings_consumed,
                source="Nutrition Label (Dry Run)",
                note="Dry-run mode active — set DRY_RUN_MODE=false and GEMINI_API_KEY for live label OCR.",
            )
            return LabelScanResponse(
                parsed_label=parsed,
                servings_consumed=servings_consumed,
                estimate=estimate,
            )

        # 3. Tier 1 local RapidOCR + Tier 2 Atwater gate (skips cloud VLM when clean!)
        local_text = try_local_ocr(image_path)
        if local_text:
            with trace_stage("label_local_ocr_parse"):
                local_parsed = parse_nutrition_label_text(local_text)
                gate = validate_atwater(
                    local_parsed.calories_per_serving,
                    local_parsed.protein_g,
                    local_parsed.carbs_g,
                    local_parsed.fat_g,
                    local_parsed.fiber_g,
                    raw_text=local_text,
                )
            if local_parsed.calories_per_serving > 0 and local_parsed.serving_size and gate.valid:
                final_name = (product_name or "").strip() or "Nutrition Label Item"
                src = "Nutrition Label Local OCR (RapidOCR)"
                cache_set_scan_hash(
                    digest,
                    "label",
                    {"parsed_label": local_parsed.model_dump(), "detected_name": final_name, "source": src},
                )
                estimate = build_label_estimate(
                    local_parsed,
                    product_name=final_name,
                    servings_consumed=servings_consumed,
                    source=src,
                    raw_text=local_text,
                )
                return LabelScanResponse(
                    parsed_label=local_parsed,
                    servings_consumed=servings_consumed,
                    estimate=estimate,
                )

        # 4. Tier 3 Gemini Vision OCR + structured parsing
        try:
            with trace_stage("label_gemini_ocr"):
                if x_gemini_key and x_gemini_key.strip():
                    detected_name, parsed = await analyze_nutrition_label_with_gemini(
                        image_path, api_key=x_gemini_key
                    )
                else:
                    detected_name, parsed = await analyze_nutrition_label_with_gemini(image_path)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Label OCR failed: {exc}") from exc

        src = f"Nutrition Label OCR ({settings.gemini_model})"
        cache_set_scan_hash(
            digest,
            "label",
            {"parsed_label": parsed.model_dump(), "detected_name": detected_name, "source": src},
        )
        final_name = (product_name or "").strip() or detected_name
        estimate = build_label_estimate(
            parsed,
            product_name=final_name,
            servings_consumed=servings_consumed,
            source=src,
        )
        return LabelScanResponse(
            parsed_label=parsed,
            servings_consumed=servings_consumed,
            estimate=estimate,
        )
