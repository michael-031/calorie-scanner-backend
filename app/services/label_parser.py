"""Pipeline B: Nutrition Facts label OCR + structured regex/VLM parsing."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Optional

import httpx

from app.config import settings
from app.schemas import MacroBreakdown, NutritionEstimate, NutritionLabelData

LABEL_GEMINI_PROMPT = """You are a precise OCR & Nutrition Facts label parser.
Read the Nutrition Facts / Nutrition Information panel in this photo and return ONLY valid JSON:
{
  "product_name": "short product name if visible, else Nutrition Label Item",
  "serving_size": "e.g. 1 sachet (24g) or 2/3 cup (55g)",
  "serving_weight_g": 24.0,
  "servings_per_container": 1.0,
  "calories_per_serving": 100.0,
  "protein_g": 3.0,
  "carbs_g": 15.0,
  "fat_g": 2.5,
  "fiber_g": 1.0
}
Rules:
- Extract values PER SERVING (not per 100g unless the label only gives per 100g, in which case set serving_weight_g to 100.0).
- If a nutrient is not listed, set it to 0.0.
- All numeric fields must be non-negative numbers.
"""


def _first_float(pattern: str, text: str) -> Optional[float]:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return max(0.0, float(match.group(1)))
    except ValueError:
        return None


def parse_nutrition_label_text(raw_text: str) -> NutritionLabelData:
    """Parse US / Philippine / International Nutrition Facts text via regex rules."""
    normalized = re.sub(r"[ \t]+", " ", raw_text)

    # Serving size string + grams inside parentheses or direct g/ml
    serving_match = re.search(
        r"serving\s*size[:\s]*([^\n\r]{1,45})",
        normalized,
        flags=re.IGNORECASE,
    )
    serving_size = serving_match.group(1).strip() if serving_match else None

    weight_g = 100.0
    if serving_size:
        g_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:g|ml)\b", serving_size, flags=re.IGNORECASE)
        if g_match:
            weight_g = max(1.0, float(g_match.group(1)))

    servings_per_container = _first_float(
        r"(\d+(?:\.\d+)?)\s*servings?\s*per\s*(?:container|pack|package)",
        normalized,
    ) or _first_float(
        r"(?:servings?\s*per\s*(?:container|pack|package)|about)\s*[:\s]*(\d+(?:\.\d+)?)",
        normalized,
    )
    calories = (
        _first_float(r"(?:calories|energy)\s*[:\s]*(\d+(?:\.\d+)?)\s*(?:kcal)?", normalized)
        or 0.0
    )
    fat = _first_float(r"(?:total\s*)?fats?\s*[:\s]*(\d+(?:\.\d+)?)\s*g", normalized) or 0.0
    carbs = (
        _first_float(r"(?:total\s*)?carb(?:ohydrate)?s?\s*[:\s]*(\d+(?:\.\d+)?)\s*g", normalized)
        or 0.0
    )
    fiber = (
        _first_float(r"(?:dietary\s*)?fib(?:er|re)\s*[:\s]*(\d+(?:\.\d+)?)\s*g", normalized)
        or 0.0
    )
    protein = _first_float(r"proteins?\s*[:\s]*(\d+(?:\.\d+)?)\s*g", normalized) or 0.0

    return NutritionLabelData(
        serving_size=serving_size,
        serving_weight_g=round(weight_g, 1),
        servings_per_container=servings_per_container,
        calories_per_serving=round(calories, 1),
        protein_g=round(protein, 1),
        carbs_g=round(carbs, 1),
        fat_g=round(fat, 1),
        fiber_g=round(fiber, 1),
    )


async def analyze_nutrition_label_with_gemini(
    image_path: Path,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout_s: float = 20.0,
) -> tuple[str, NutritionLabelData]:
    """Use Gemini Vision as a curved/messy Nutrition Facts label OCR + parser."""
    key = (api_key if api_key is not None else settings.gemini_api_key).strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured for label photo OCR.")

    model_name = (model or settings.gemini_model).strip()
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime, _ = mimetypes.guess_type(str(image_path))
    mime_type = mime if (mime and mime.startswith("image/")) else "image/jpeg"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": LABEL_GEMINI_PROMPT},
                    {"inline_data": {"mime_type": mime_type, "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        resp = await client.post(url, params={"key": key}, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini Label OCR error ({resp.status_code}): {resp.text[:300]}")
        body = resp.json()

    candidates = body.get("candidates") or []
    parts = candidates[0].get("content", {}).get("parts") or [] if candidates else []
    raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.lower().startswith("json"):
            raw_text = raw_text[4:].strip()

    data = json.loads(raw_text)
    product_name = str(data.get("product_name") or "Nutrition Label Item").strip()
    parsed = NutritionLabelData(
        serving_size=str(data.get("serving_size") or "").strip() or None,
        serving_weight_g=max(1.0, round(float(data.get("serving_weight_g") or 100.0), 1)),
        servings_per_container=(
            float(data["servings_per_container"])
            if data.get("servings_per_container") is not None
            else None
        ),
        calories_per_serving=max(0.0, round(float(data.get("calories_per_serving") or 0.0), 1)),
        protein_g=max(0.0, round(float(data.get("protein_g") or 0.0), 1)),
        carbs_g=max(0.0, round(float(data.get("carbs_g") or 0.0), 1)),
        fat_g=max(0.0, round(float(data.get("fat_g") or 0.0), 1)),
        fiber_g=max(0.0, round(float(data.get("fiber_g") or 0.0), 1)),
    )
    return product_name, parsed


def build_label_estimate(
    label_data: NutritionLabelData,
    *,
    product_name: str,
    servings_consumed: float,
    source: str,
    note: Optional[str] = None,
) -> NutritionEstimate:
    mult = max(0.1, servings_consumed)
    total_weight = round(label_data.serving_weight_g * mult, 1)
    macros = MacroBreakdown(
        calories_kcal=round(label_data.calories_per_serving * mult, 1),
        protein_g=round(label_data.protein_g * mult, 1),
        carbs_g=round(label_data.carbs_g * mult, 1),
        fat_g=round(label_data.fat_g * mult, 1),
        fiber_g=round(label_data.fiber_g * mult, 1),
    )
    serving_desc = label_data.serving_size or f"{label_data.serving_weight_g}g"
    default_note = f"{mult:g} serving(s) × {serving_desc}."
    if label_data.servings_per_container:
        default_note += f" ({label_data.servings_per_container:g} servings/container)"

    return NutritionEstimate(
        food_label=product_name.strip() or "Nutrition Label Item",
        confidence=0.95,
        volume_cm3=None,
        density_g_per_cm3=None,
        estimated_weight_g=total_weight,
        macros=macros,
        source=source,
        notes=note or default_note,
    )
