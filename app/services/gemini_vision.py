"""Lightweight Gemini Vision REST client with image downscaling & multi-item support."""

from __future__ import annotations

import base64
import io
import json
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.config import settings
from app.services.http_client import get_http_client

GEMINI_FOOD_PROMPT = """You are a clinical nutritionist and computer-vision portion estimator.
Analyze ALL edible food items in this photo and return ONLY valid JSON with this exact schema:
{
  "food_label": "short meal summary (e.g. Grilled Chicken Breast with Rice)",
  "estimated_weight_g": 240.0,
  "density_g_per_cm3": 0.85,
  "confidence": 0.90,
  "calories_kcal": 312.0,
  "protein_g": 6.5,
  "carbs_g": 67.7,
  "fat_g": 0.7,
  "fiber_g": 1.0,
  "food_box_2d": [220, 240, 780, 760],
  "plate_box_2d": [120, 140, 880, 860],
  "plate_diameter_cm": 25.0,
  "container_type": "plate",
  "reasoning": "one concise sentence explaining visible scale cues (plate rim, utensils, hand, grain size)",
  "items": [
    {
      "food_label": "specific food name",
      "estimated_weight_g": 240.0,
      "density_g_per_cm3": 0.85,
      "confidence": 0.90,
      "calories_kcal": 312.0,
      "protein_g": 6.5,
      "carbs_g": 67.7,
      "fat_g": 0.7,
      "fiber_g": 1.0,
      "food_box_2d": [220, 240, 780, 760],
      "state": "cooked",
      "container_type": "plate"
    }
  ]
}
Rules:
- Identify EVERY distinct food item visible on the plate (e.g. meat/protein, rice/starch, vegetables, fruit, side items) and list each one as its own entry in `items`. Do NOT collapse a multi-food plate into a single item or a side beverage.
- Use realistic cooked/edible portion weights in grams for each item based on visual cues (grain size, plate rim, bowl, utensils, hand, reference marker).
- Top-level `food_box_2d` is [ymin, xmin, ymax, xmax] normalized 0..1000 tightly enclosing ALL edible food items on the plate together (exclude empty plate rim, ArUco marker, and table background).
- Each item's `food_box_2d` tightly encloses that specific food item.
- `plate_box_2d` is [ymin, xmin, ymax, xmax] normalized 0..1000 enclosing the outer rim of the plate or bowl holding the food (or null if standalone food with no plate/bowl).
- `plate_diameter_cm` is the estimated outer diameter in cm of the plate or bowl holding the food based on visual cues (utensils, rice grains, hand; typically 14..32 cm), or null if standalone.
- `container_type` is one of: "plate", "bowl", "cup", "standalone".
- `density_g_per_cm3` is typical bulk density of the food (e.g. cooked rice ~0.85, meat ~1.05, vegetables ~0.55-0.70, fruit ~0.85-0.95, bread ~0.35, milk ~1.03).
- Top-level `estimated_weight_g`, `calories_kcal`, `protein_g`, `carbs_g`, `fat_g`, and `fiber_g` MUST equal the sum of `items`.
- If the user provided a food hint, use it to disambiguate ingredients, but rely on the image for all visible foods and portion sizes.
- All numeric fields must be non-negative numbers.
"""


@dataclass(frozen=True)
class GeminiFoodItem:
    food_label: str
    estimated_weight_g: float
    confidence: float
    calories_kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float
    density_g_per_cm3: Optional[float] = None
    food_box_2d: Optional[list[float]] = None
    state: Optional[str] = None
    container_type: Optional[str] = None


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
    plate_box_2d: Optional[list[float]] = None
    plate_diameter_cm: Optional[float] = None
    container_type: Optional[str] = None
    items: list[GeminiFoodItem] = field(default_factory=list)


def _guess_mime_type(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    return mime if (mime and mime.startswith("image/")) else "image/jpeg"


def preprocess_image_for_vlm(
    image_path: Path,
    *,
    max_dim: int = 640,
    quality: int = 78,
    clahe: bool = False,
) -> tuple[bytes, str]:
    """Downscale image to `max_dim` WebP/JPEG before base64 encoding (~30x smaller payloads).

    Falls back gracefully to raw bytes when Pillow/OpenCV are not installed.
    """
    try:
        from PIL import Image, ImageOps  # type: ignore

        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)

            if clahe:
                try:
                    import cv2  # type: ignore
                    import numpy as np  # type: ignore

                    arr = np.asarray(img)
                    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
                    l_ch, a_ch, b_ch = cv2.split(lab)
                    enh = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    l_ch = enh.apply(l_ch)
                    merged = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
                    img = Image.fromarray(merged)
                except Exception:
                    pass

            buf = io.BytesIO()
            try:
                img.save(buf, format="WEBP", quality=quality, method=4)
                return buf.getvalue(), "image/webp"
            except Exception:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality, optimize=True)
                return buf.getvalue(), "image/jpeg"
    except Exception:
        return image_path.read_bytes(), _guess_mime_type(image_path)


def _parse_density(raw_density) -> Optional[float]:
    if raw_density is None:
        return None
    try:
        d_val = float(raw_density)
        if 0.15 <= d_val <= 1.6:
            return round(d_val, 3)
    except (TypeError, ValueError):
        pass
    return None


def _parse_box_2d(raw_box) -> Optional[list[float]]:
    if isinstance(raw_box, list) and len(raw_box) == 4:
        try:
            b_vals = [max(0.0, min(1000.0, float(v))) for v in raw_box]
            if b_vals[2] > b_vals[0] + 20 and b_vals[3] > b_vals[1] + 20:
                return b_vals
        except (TypeError, ValueError):
            pass
    return None


def _parse_container(val) -> Optional[str]:
    if not val:
        return None
    cleaned = str(val).strip().lower()
    return cleaned if cleaned in ("plate", "bowl", "cup", "standalone") else None


def _parse_plate_diameter_cm(val) -> Optional[float]:
    if val is None:
        return None
    try:
        d = float(val)
        if 10.0 <= d <= 40.0:
            return round(d, 1)
    except (TypeError, ValueError):
        pass
    return None


def _parse_gemini_json(raw_text: str) -> GeminiFoodPrediction:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    data = json.loads(cleaned)
    weight_g = max(float(data.get("estimated_weight_g", 150.0)), 1.0)
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0.8))))

    parsed_items: list[GeminiFoodItem] = []
    raw_items = data.get("items")
    if isinstance(raw_items, list):
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            iw = max(float(entry.get("estimated_weight_g", 0.0) or 0.0), 1.0)
            ic = max(0.0, min(1.0, float(entry.get("confidence", confidence))))
            parsed_items.append(
                GeminiFoodItem(
                    food_label=str(entry.get("food_label") or "Food Item").strip(),
                    estimated_weight_g=round(iw, 1),
                    confidence=round(ic, 2),
                    calories_kcal=max(0.0, round(float(entry.get("calories_kcal", 0.0) or 0.0), 1)),
                    protein_g=max(0.0, round(float(entry.get("protein_g", 0.0) or 0.0), 1)),
                    carbs_g=max(0.0, round(float(entry.get("carbs_g", 0.0) or 0.0), 1)),
                    fat_g=max(0.0, round(float(entry.get("fat_g", 0.0) or 0.0), 1)),
                    fiber_g=max(0.0, round(float(entry.get("fiber_g", 0.0) or 0.0), 1)),
                    density_g_per_cm3=_parse_density(entry.get("density_g_per_cm3")),
                    food_box_2d=_parse_box_2d(entry.get("food_box_2d")),
                    state=str(entry.get("state")).strip().lower() if entry.get("state") else None,
                    container_type=_parse_container(entry.get("container_type")),
                )
            )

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
        density_g_per_cm3=_parse_density(data.get("density_g_per_cm3")),
        food_box_2d=_parse_box_2d(data.get("food_box_2d")),
        plate_box_2d=_parse_box_2d(data.get("plate_box_2d")),
        plate_diameter_cm=_parse_plate_diameter_cm(data.get("plate_diameter_cm")),
        container_type=_parse_container(data.get("container_type")),
        items=parsed_items,
    )


async def analyze_food_with_gemini(
    image_path: Path,
    food_hint: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout_s: float = 20.0,
) -> GeminiFoodPrediction:
    """Send a downscaled meal photo to Gemini Vision via pooled HTTP client."""
    key = (api_key or "").strip() or settings.gemini_api_key.strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    model_name = (model or settings.gemini_model).strip()
    image_bytes, mime_type = preprocess_image_for_vlm(image_path, max_dim=640, quality=78)
    image_b64 = base64.b64encode(image_bytes).decode("ascii")

    prompt = GEMINI_FOOD_PROMPT
    if food_hint and food_hint.strip():
        prompt = f"{prompt}\nUser food hint: {food_hint.strip()}"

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
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }

    import asyncio

    client = get_http_client()
    candidate_models = [model_name]
    for fb in ("gemini-3.5-flash-lite", "gemini-2.5-flash"):
        if fb not in candidate_models:
            candidate_models.append(fb)
    # Retry primary model once after brief backoff before falling back (avoids transient 503/429)
    attempts = [candidate_models[0], candidate_models[0], *candidate_models[1:]]

    per_attempt_timeout = min(timeout_s, 18.0)
    last_err = ""
    resp = None
    for idx_m, cand_model in enumerate(attempts):
        if idx_m == 1:
            await asyncio.sleep(1.0)
        cand_url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:generateContent"
        try:
            resp = await client.post(cand_url, params={"key": key}, json=payload, timeout=per_attempt_timeout)
        except Exception as exc:
            last_err = f"Gemini request error ({cand_model}): {type(exc).__name__}: {exc}"
            if idx_m == len(attempts) - 1:
                raise RuntimeError(last_err) from exc
            continue
        if resp.status_code == 200:
            break
        last_err = f"Gemini API error ({resp.status_code}): {resp.text[:300]}"
        if resp.status_code not in (404, 429, 500, 502, 503, 504) or idx_m == len(attempts) - 1:
            raise RuntimeError(last_err)
    if resp is None or resp.status_code != 200:
        raise RuntimeError(last_err or "Gemini API request failed.")
    body = resp.json()

    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini API returned no candidates.")

    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise RuntimeError("Gemini API returned empty content.")

    return _parse_gemini_json(text)
