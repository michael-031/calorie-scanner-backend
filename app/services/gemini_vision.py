"""Lightweight Gemini Vision REST client (via httpx) for Fast Mode food & portion recognition."""

from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx

from app.config import settings

GEMINI_FOOD_PROMPT = """You are a clinical nutritionist and computer-vision portion estimator.
Analyze the food in this photo and return ONLY valid JSON with this exact schema:
{
  "food_label": "short specific food name (e.g. Cooked White Rice, Grilled Chicken Breast)",
  "estimated_weight_g": 240.0,
  "density_g_per_cm3": 0.85,
  "confidence": 0.90,
  "calories_kcal": 312.0,
  "protein_g": 6.5,
  "carbs_g": 67.7,
  "fat_g": 0.7,
  "fiber_g": 1.0,
  "food_box_2d": [220, 240, 780, 760],
  "reasoning": "one concise sentence explaining the visual portion estimate (e.g. ~1.5 cups cooked rice on a dinner plate)"
}
Rules:
- Use realistic cooked/edible portion weights in grams based on visual cues (grain size, plate rim, bowl, utensils, hand).
- `food_box_2d` is [ymin, xmin, ymax, xmax] normalized 0..1000 tightly enclosing ONLY the edible food (exclude the outer plate rim and table background).
- `density_g_per_cm3` is typical bulk density of the food (e.g. cooked rice ~0.85, meat ~1.05, fruit ~0.85-0.95, bread ~0.35).
- If the user provided a food hint, use it to disambiguate ingredients, but rely on the image for portion size.
- All numeric fields must be non-negative numbers.
"""


@dataclass(frozen=True)
class GeminiFoodPrediction:
    food_label: str
    estimated_weight_g: float
    confidence: float
    calories_kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float
    reasoning: str
    density_g_per_cm3: Optional[float] = None
    food_box_2d: Optional[list[float]] = None


def _guess_mime_type(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    return mime if (mime and mime.startswith("image/")) else "image/jpeg"


def _parse_gemini_json(raw_text: str) -> GeminiFoodPrediction:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    data = json.loads(cleaned)
    weight_g = max(float(data.get("estimated_weight_g", 150.0)), 1.0)
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0.8))))

    raw_density = data.get("density_g_per_cm3")
    density: Optional[float] = None
    if raw_density is not None:
        try:
            d_val = float(raw_density)
            if 0.15 <= d_val <= 1.6:
                density = round(d_val, 3)
        except (TypeError, ValueError):
            density = None

    raw_box = data.get("food_box_2d")
    food_box: Optional[list[float]] = None
    if isinstance(raw_box, list) and len(raw_box) == 4:
        try:
            b_vals = [max(0.0, min(1000.0, float(v))) for v in raw_box]
            if b_vals[2] > b_vals[0] + 20 and b_vals[3] > b_vals[1] + 20:
                food_box = b_vals
        except (TypeError, ValueError):
            food_box = None

    return GeminiFoodPrediction(
        food_label=str(data.get("food_label") or "Plated Meal").strip(),
        estimated_weight_g=round(weight_g, 1),
        confidence=round(confidence, 2),
        calories_kcal=max(0.0, round(float(data.get("calories_kcal", 0.0)), 1)),
        protein_g=max(0.0, round(float(data.get("protein_g", 0.0)), 1)),
        carbs_g=max(0.0, round(float(data.get("carbs_g", 0.0)), 1)),
        fat_g=max(0.0, round(float(data.get("fat_g", 0.0)), 1)),
        fiber_g=max(0.0, round(float(data.get("fiber_g", 0.0)), 1)),
        reasoning=str(data.get("reasoning") or "").strip(),
        density_g_per_cm3=density,
        food_box_2d=food_box,
    )


async def analyze_food_with_gemini(
    image_path: Path,
    food_hint: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout_s: float = 20.0,
) -> GeminiFoodPrediction:
    """Send a single meal photo to Gemini Vision and return structured food + macro estimates."""
    key = (api_key if api_key is not None else settings.gemini_api_key).strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    model_name = (model or settings.gemini_model).strip()
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime_type = _guess_mime_type(image_path)

    prompt = GEMINI_FOOD_PROMPT
    if food_hint and food_hint.strip():
        prompt = f"{prompt}\nUser food hint: {food_hint.strip()}"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        resp = await client.post(url, params={"key": key}, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
        body = resp.json()

    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini API returned no candidates.")

    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise RuntimeError("Gemini API returned empty content.")

    return _parse_gemini_json(text)
