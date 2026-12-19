"""Pipeline A: Packaged food barcode lookup via Open Food Facts (primary) + USDA (fallback).

OPT-03 optimizations:
- OFF v2 `?fields=` projection (~100x smaller HTTP payload: ~1.5 KB vs 150-400 KB)
- Shared pooled `httpx.AsyncClient`
- 30-day SQLite `barcode_cache`
- Hedged USDA lookup ONLY when a real USDA API key is configured (protects DEMO_KEY quota)
- Serving-size regex fallback when `serving_quantity` is missing
- Strict `gtinUpc` match check on USDA branded results
- Atwater energy sanity validator (flag-only, never auto-repairs)
"""

from __future__ import annotations

import asyncio
import re
from typing import Optional

from app.config import settings
from app.observability.tracing import trace_stage
from app.schemas import MacroBreakdown, NutritionEstimate
from app.services.db import cache_get_barcode, cache_set_barcode
from app.services.http_client import get_http_client
from app.services.nutrition_validation import validate_atwater

BARCODE_RE = re.compile(r"^\d{6,14}$")
OFF_FIELDS = "product_name,generic_name,brands,serving_quantity,serving_size,nutriments"
_SERVING_QTY_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:g|ml)\b", flags=re.IGNORECASE)
_HEDGE_DELAY_S = 1.2


def validate_barcode(code: str) -> str:
    cleaned = re.sub(r"[\s\-]", "", code.strip())
    if not BARCODE_RE.match(cleaned):
        raise ValueError("Barcode must be 6 to 14 numeric digits (UPC/EAN).")
    return cleaned


def _normalize_gtin(code: str) -> str:
    digits = re.sub(r"\D", "", code or "")
    return digits.lstrip("0") or "0"


def _safe_float(value, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return max(0.0, float(str(value).replace(",", ".")))
    except (TypeError, ValueError):
        return default


def _parse_serving_weight_from_label(serving_label: str) -> float:
    if not serving_label:
        return 0.0
    match = _SERVING_QTY_RE.search(serving_label)
    if not match:
        return 0.0
    return _safe_float(match.group(1), 0.0)


def _extract_nutrient(
    nutriments: dict,
    base_key: str,
    weight_g: float,
) -> Optional[float]:
    """Extract a nutrient per serving, supporting both standard and *_prepared_* OFF keys."""
    for serving_key in (f"{base_key}_serving", f"{base_key}_prepared_serving"):
        if nutriments.get(serving_key) is not None and nutriments.get(serving_key) != "":
            return _safe_float(nutriments.get(serving_key))

    scale = weight_g / 100.0
    for per100_key in (f"{base_key}_100g", f"{base_key}_prepared_100g", base_key, f"{base_key}_prepared"):
        if nutriments.get(per100_key) is not None and nutriments.get(per100_key) != "":
            return _safe_float(nutriments.get(per100_key)) * scale

    return None


def _extract_calories_kcal(nutriments: dict, weight_g: float) -> float:
    kcal = _extract_nutrient(nutriments, "energy-kcal", weight_g)
    if kcal is not None and kcal > 0:
        return kcal

    # Fallback: convert kJ -> kcal (handles energy-kj_* and energy_* in kJ)
    for kj_key in ("energy-kj", "energy"):
        kj = _extract_nutrient(nutriments, kj_key, weight_g)
        if kj is not None and kj > 0:
            return kj / 4.184

    return kcal or 0.0


def parse_open_food_facts_product(barcode: str, payload: dict) -> Optional[NutritionEstimate]:
    """Parse Open Food Facts API v2 JSON into a NutritionEstimate with Atwater check."""
    if payload.get("status") != 1:
        return None
    product = payload.get("product") or {}
    nutriments = product.get("nutriments") or {}

    name = (product.get("product_name") or product.get("generic_name") or "").strip()
    brand = (product.get("brands") or "").split(",")[0].strip()
    if not name:
        name = f"Packaged Product ({barcode})"
    label = f"{brand} — {name}" if (brand and brand.lower() not in name.lower()) else name

    serving_qty = _safe_float(product.get("serving_quantity"), 0.0)
    serving_label = (product.get("serving_size") or "").strip()
    if serving_qty <= 0.0:
        serving_qty = _parse_serving_weight_from_label(serving_label)
    weight_g = serving_qty if serving_qty > 0 else 100.0

    calories = round(_extract_calories_kcal(nutriments, weight_g), 1)
    protein = round(_extract_nutrient(nutriments, "proteins", weight_g) or 0.0, 1)
    carbs = round(_extract_nutrient(nutriments, "carbohydrates", weight_g) or 0.0, 1)
    fat = round(_extract_nutrient(nutriments, "fat", weight_g) or 0.0, 1)
    fiber = round(_extract_nutrient(nutriments, "fiber", weight_g) or 0.0, 1)

    is_prepared = any(k.endswith("_prepared_serving") or k.endswith("_prepared_100g") for k in nutriments)
    prep_tag = " (as prepared)" if is_prepared else ""
    note = f"Barcode {barcode} · Per serving{prep_tag} ({serving_label or f'{weight_g}g'})."

    atwater = validate_atwater(calories, protein, carbs, fat, fiber, raw_text=name)
    atwater_warning: Optional[str] = None
    if not atwater.valid and atwater.warning:
        atwater_warning = atwater.warning
        note = f"{note} {atwater.warning}"

    return NutritionEstimate(
        food_label=label,
        confidence=0.98 if atwater.valid else 0.72,
        volume_cm3=None,
        density_g_per_cm3=None,
        estimated_weight_g=round(weight_g, 1),
        macros=MacroBreakdown(
            calories_kcal=calories,
            protein_g=protein,
            carbs_g=carbs,
            fat_g=fat,
            fiber_g=fiber,
        ),
        source="Open Food Facts",
        notes=note,
        atwater_warning=atwater_warning,
    )


async def fetch_open_food_facts(barcode: str, timeout_s: float = 8.0) -> Optional[NutritionEstimate]:
    url = f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
    params = {"fields": OFF_FIELDS}
    headers = {"User-Agent": "CalorieScannerApp/0.3 (personal calorie deficit tracker)"}
    try:
        client = get_http_client()
        resp = await client.get(url, params=params, headers=headers, timeout=timeout_s)
        if resp.status_code != 200:
            return None
        return parse_open_food_facts_product(barcode, resp.json())
    except Exception:
        return None


def parse_usda_barcode_response(barcode: str, body: dict) -> Optional[NutritionEstimate]:
    """Parse USDA branded search JSON and enforce strict `gtinUpc` match verification."""
    foods = body.get("foods") or []
    if not foods:
        return None

    target_gtin = _normalize_gtin(barcode)
    matched_food = None
    for candidate in foods:
        gtin = candidate.get("gtinUpc")
        if gtin and _normalize_gtin(str(gtin)) == target_gtin:
            matched_food = candidate
            break
    if matched_food is None:
        return None

    serving_g = _safe_float(matched_food.get("servingSize"), 100.0)
    scale = serving_g / 100.0
    nutrients = matched_food.get("foodNutrients") or []

    vals = {"calories": 0.0, "protein": 0.0, "carbs": 0.0, "fat": 0.0, "fiber": 0.0}
    for item in nutrients:
        name = (item.get("nutrientName") or "").lower()
        val = _safe_float(item.get("value"))
        unit = (item.get("unitName") or "").lower()
        if "energy" in name and unit == "kcal":
            vals["calories"] = val
        elif name == "protein":
            vals["protein"] = val
        elif "carbohydrate" in name:
            vals["carbs"] = val
        elif "total lipid" in name:
            vals["fat"] = val
        elif "fiber, total dietary" in name:
            vals["fiber"] = val

    brand = (matched_food.get("brandOwner") or matched_food.get("brandName") or "").strip()
    desc = (matched_food.get("description") or f"USDA Product ({barcode})").strip().title()
    label = f"{brand} — {desc}" if brand else desc

    cal = round(vals["calories"] * scale, 1)
    pro = round(vals["protein"] * scale, 1)
    carb = round(vals["carbs"] * scale, 1)
    fat = round(vals["fat"] * scale, 1)
    fib = round(vals["fiber"] * scale, 1)

    note = f"Barcode {barcode} · Serving size {serving_g}g."
    atwater = validate_atwater(cal, pro, carb, fat, fib, raw_text=desc)
    atwater_warning: Optional[str] = None
    if not atwater.valid and atwater.warning:
        atwater_warning = atwater.warning
        note = f"{note} {atwater.warning}"

    return NutritionEstimate(
        food_label=label,
        confidence=0.95 if atwater.valid else 0.72,
        volume_cm3=None,
        density_g_per_cm3=None,
        estimated_weight_g=round(serving_g, 1),
        macros=MacroBreakdown(
            calories_kcal=cal,
            protein_g=pro,
            carbs_g=carb,
            fat_g=fat,
            fiber_g=fib,
        ),
        source="USDA FoodData Central (Branded)",
        notes=note,
        atwater_warning=atwater_warning,
    )


async def fetch_usda_by_barcode(barcode: str, timeout_s: float = 8.0) -> Optional[NutritionEstimate]:
    if not settings.usda_api_key:
        return None
    url = "https://api.nal.usda.gov/fdc/v1/foods/search"
    params = {
        "api_key": settings.usda_api_key,
        "query": barcode,
        "pageSize": 5,
        "dataType": "Branded",
    }
    try:
        client = get_http_client()
        resp = await client.get(url, params=params, timeout=timeout_s)
        if resp.status_code != 200:
            return None
        return parse_usda_barcode_response(barcode, resp.json())
    except Exception:
        return None


def _detect_unit(serving_label: str) -> str:
    lower = serving_label.lower()
    if re.search(r"\b\d+(?:\.\d+)?\s*m?l\b", lower) or "ml" in lower:
        return "ml"
    return "g"


def scale_barcode_estimate(
    estimate: NutritionEstimate,
    *,
    servings: float = 1.0,
    amount: Optional[float] = None,
) -> NutritionEstimate:
    """Scale a per-serving barcode NutritionEstimate by servings count or custom g/mL amount."""
    base_weight = max(estimate.estimated_weight_g, 1.0)
    if amount is not None and amount > 0:
        factor = amount / base_weight
        final_weight = round(amount, 1)
        scale_desc = f"Scaled to {final_weight:g} g/mL ({factor:.2f}× serving)."
    elif servings != 1.0 and servings > 0:
        factor = servings
        final_weight = round(base_weight * factor, 1)
        scale_desc = f"Scaled to {servings:g} serving(s) ({final_weight:g} g/mL)."
    else:
        return estimate

    m = estimate.macros
    scaled_macros = MacroBreakdown(
        calories_kcal=round(m.calories_kcal * factor, 1),
        protein_g=round(m.protein_g * factor, 1),
        carbs_g=round(m.carbs_g * factor, 1),
        fat_g=round(m.fat_g * factor, 1),
        fiber_g=round(m.fiber_g * factor, 1),
    )
    notes = f"{estimate.notes} {scale_desc}".strip() if estimate.notes else scale_desc
    return estimate.model_copy(
        update={
            "estimated_weight_g": final_weight,
            "macros": scaled_macros,
            "notes": notes,
        }
    )


def _has_real_usda_key() -> bool:
    key = (settings.usda_api_key or "").strip()
    return bool(key) and key.upper() != "DEMO_KEY"


async def lookup_barcode(
    barcode: str,
    *,
    servings: float = 1.0,
    amount: Optional[float] = None,
) -> Optional[NutritionEstimate]:
    """Lookup a UPC/EAN barcode with 30-day SQLite cache + hedged USDA fallback (real key only)."""
    cleaned = validate_barcode(barcode)

    cached = cache_get_barcode(cleaned)
    if cached is not None:
        base_est = NutritionEstimate.model_validate(cached)
        return scale_barcode_estimate(base_est, servings=servings, amount=amount)

    with trace_stage("barcode_lookup_off"):
        if _has_real_usda_key():
            off_task = asyncio.create_task(fetch_open_food_facts(cleaned))
            try:
                estimate = await asyncio.wait_for(asyncio.shield(off_task), timeout=_HEDGE_DELAY_S)
            except asyncio.TimeoutError:
                with trace_stage("barcode_lookup_usda"):
                    usda_task = asyncio.create_task(fetch_usda_by_barcode(cleaned))
                    done, pending = await asyncio.wait(
                        {off_task, usda_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    estimate = None
                    for t in done:
                        res = t.result()
                        if res is not None:
                            estimate = res
                            break
                    if estimate is None and pending:
                        for t in pending:
                            res = await t
                            if res is not None:
                                estimate = res
                                break
                    else:
                        for t in pending:
                            t.cancel()
        else:
            estimate = await fetch_open_food_facts(cleaned)

    if estimate is not None:
        cache_set_barcode(cleaned, estimate.model_dump(), estimate.source)
        return scale_barcode_estimate(estimate, servings=servings, amount=amount)

    with trace_stage("barcode_lookup_usda"):
        usda_est = await fetch_usda_by_barcode(cleaned)
    if usda_est is not None:
        cache_set_barcode(cleaned, usda_est.model_dump(), usda_est.source)
        return scale_barcode_estimate(usda_est, servings=servings, amount=amount)
    return None
