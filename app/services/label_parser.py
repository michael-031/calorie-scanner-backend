"""Pipeline B: Tiered Nutrition Facts label OCR + upgraded regex + Atwater gate (OPT-07).

Cascade:
1. Tier 1 (Local CPU, $0): RapidOCR (if installed) -> upgraded regex parser.
2. Tier 2 (Gate): Completeness check + Atwater energy equation (with v1.2 exemptions).
3. Tier 3 (VLM fallback): Downscaled CLAHE 1024px WebP -> Gemini Vision via pooled client.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Optional

from app.config import settings
from app.schemas import MacroBreakdown, NutritionEstimate, NutritionLabelData
from app.services.gemini_vision import preprocess_image_for_vlm
from app.services.http_client import get_http_client
from app.services.nutrition_validation import validate_atwater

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
- Convert kJ-only energy values to kcal (divide by 4.184).
- If a nutrient is not listed, set it to 0.0.
- All numeric fields must be non-negative numbers.
"""

_RAPID_OCR_INSTANCE: Optional[object] = None


def _normalize_ocr_text(raw_text: str) -> str:
    """Normalize whitespace, European comma decimals, and common OCR digit confusions."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    # European decimal comma between digits: "2,5 g" -> "2.5 g"
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)
    # OCR digit confusions right after nutrient labels / before units: "O" -> "0", "l"/"I" -> "1"
    def _fix_token(match: re.Match[str]) -> str:
        num = match.group(1).replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
        return f"{num}{match.group(2)}"

    text = re.sub(r"(?<![A-Za-z])([0-9OoIl]+(?:\.[0-9OoIl]+)?)\s*(kcal|kj|g|mg|ml)\b", _fix_token, text, flags=re.IGNORECASE)
    return text


def _first_float(pattern: str, text: str) -> Optional[float]:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    try:
        return max(0.0, float(match.group(1)))
    except ValueError:
        return None


def _parse_energy_kcal(text: str) -> float:
    """Extract kcal accurately, converting kJ-only values (`÷ 4.184`) and never reading kJ as kcal."""
    # Dual unit: "500 kJ / 120 kcal" or "120 kcal / 500 kJ"
    dual_kcal = _first_float(r"(?:energy|calories)[^0-9\n]{0,30}(?:\d+(?:\.\d+)?\s*kj\s*[/()]\s*)(\d+(?:\.\d+)?)\s*kcal", text)
    if dual_kcal is not None:
        return dual_kcal

    explicit_kcal = _first_float(r"(?:energy|calories)[^0-9\n]{0,20}(\d+(?:\.\d+)?)\s*kcal\b", text)
    if explicit_kcal is not None:
        return explicit_kcal

    # Explicit kJ-only: "Energy 502 kJ" -> convert to kcal
    kj_only = _first_float(r"(?:energy|calories)[^0-9\n]{0,20}(\d+(?:\.\d+)?)\s*kj\b", text)
    if kj_only is not None:
        return kj_only / 4.184

    # US Nutrition Facts "Calories 230" (no unit, typically kcal)
    plain_cal = _first_float(r"calories\s*[:\s]*(\d+(?:\.\d+)?)", text)
    if plain_cal is not None:
        return plain_cal

    # Bare "Energy 140" fallback (only if not followed by kJ)
    bare_energy = re.search(r"energy\s*[:\s]*(\d+(?:\.\d+)?)(?!\s*kj\b)", text, flags=re.IGNORECASE)
    if bare_energy:
        try:
            return max(0.0, float(bare_energy.group(1)))
        except ValueError:
            pass
    return 0.0


def _pick_serving_column(text: str) -> str:
    """For dual-column labels (e.g. Per Serving | Per 100g), keep the first value per row."""
    if not re.search(r"per\s+serving", text, flags=re.IGNORECASE):
        return text
    if not re.search(r"per\s+(?:100\s*g|100\s*ml|container|pack)", text, flags=re.IGNORECASE):
        return text

    # Strip trailing second-column number on nutrient rows ("Protein 3g 10g" -> "Protein 3g")
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if re.search(r"\b(calories|energy|fat|carb|fiber|fibre|protein)\b", line, flags=re.IGNORECASE):
            # If the line has >=2 value+unit pairs (or >=2 kcal/kJ values), keep the first column
            m = re.match(
                r"^(.*?(?:\d+(?:\.\d+)?\s*(?:kcal|kj|g)\b|\bcalories\s+\d+(?:\.\d+)?))\s+\d+(?:\.\d+)?\s*(?:kcal|kj|g|%)?\b.*$",
                line,
                flags=re.IGNORECASE,
            )
            if m:
                cleaned_lines.append(m.group(1))
                continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def parse_nutrition_label_text(raw_text: str) -> NutritionLabelData:
    """Parse US / Philippine / EU / International Nutrition Facts text via upgraded regex rules."""
    normalized = _normalize_ocr_text(raw_text)
    scoped = _pick_serving_column(normalized)

    serving_match = re.search(
        r"serving\s*size[:\s]*([^\n\r]{1,45})",
        scoped,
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
        scoped,
    ) or _first_float(
        r"(?:servings?\s*per\s*(?:container|pack|package)|about)\s*[:\s]*(\d+(?:\.\d+)?)",
        scoped,
    )
    calories = _parse_energy_kcal(scoped)
    # Allow single newline wrap between nutrient name and value
    fat = _first_float(r"(?:total\s*)?fats?[:\s\n]{1,6}(\d+(?:\.\d+)?)\s*g\b", scoped) or 0.0
    carbs = _first_float(r"(?:total\s*)?carb(?:ohydrate)?s?[:\s\n]{1,6}(\d+(?:\.\d+)?)\s*g\b", scoped) or 0.0
    fiber = _first_float(r"(?:dietary\s*)?fib(?:er|re)[:\s\n]{1,6}(\d+(?:\.\d+)?)\s*g\b", scoped) or 0.0
    protein = _first_float(r"proteins?[:\s\n]{1,6}(\d+(?:\.\d+)?)\s*g\b", scoped) or 0.0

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


def try_local_ocr(image_path: Path) -> Optional[str]:
    """Tier 1 fast local CPU OCR via RapidOCR (if installed; GMS-free)."""
    global _RAPID_OCR_INSTANCE
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
    except ImportError:
        return None
    try:
        if _RAPID_OCR_INSTANCE is None:
            _RAPID_OCR_INSTANCE = RapidOCR()
        result, _ = _RAPID_OCR_INSTANCE(str(image_path))
        if not result:
            return None
        lines = [str(item[1]) for item in result if len(item) >= 2 and item[1]]
        return "\n".join(lines).strip() or None
    except Exception:
        return None


async def analyze_nutrition_label_with_gemini(
    image_path: Path,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout_s: float = 20.0,
) -> tuple[str, NutritionLabelData]:
    """Use Gemini Vision as Tier 3 OCR fallback on a cropped/CLAHE-enhanced 1024px WebP."""
    key = (api_key or "").strip() or settings.gemini_api_key.strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured for label photo OCR.")

    model_name = (model or settings.gemini_model).strip()
    image_bytes, mime_type = preprocess_image_for_vlm(image_path, max_dim=1024, quality=80, clahe=True)
    image_b64 = base64.b64encode(image_bytes).decode("ascii")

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

    client = get_http_client()
    resp = await client.post(url, params={"key": key}, json=payload, timeout=timeout_s)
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
    raw_text: str = "",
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

    atwater = validate_atwater(
        label_data.calories_per_serving,
        label_data.protein_g,
        label_data.carbs_g,
        label_data.fat_g,
        label_data.fiber_g,
        raw_text=raw_text or product_name,
    )
    atwater_warning: Optional[str] = None
    final_note = note or default_note
    if not atwater.valid and atwater.warning:
        atwater_warning = atwater.warning
        final_note = f"{final_note} {atwater.warning}".strip()

    return NutritionEstimate(
        food_label=product_name.strip() or "Nutrition Label Item",
        confidence=0.95 if atwater.valid else 0.68,
        volume_cm3=None,
        density_g_per_cm3=None,
        estimated_weight_g=total_weight,
        macros=macros,
        source=source,
        notes=final_note,
        atwater_warning=atwater_warning,
    )
