"""Food density table (g/cm^3) and USDA FoodData Central calorie lookup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import httpx

from app.config import settings
from app.schemas import MacroBreakdown


@dataclass(frozen=True)
class FoodReference:
    label: str
    density_g_per_cm3: float
    default_serving_g: float
    kcal_per_100g: float
    protein_per_100g: float
    carbs_per_100g: float
    fat_per_100g: float
    fiber_per_100g: float


# Curated fallback table for common whole foods (values from USDA / FAO density tables)
FOOD_DATABASE: dict[str, FoodReference] = {
    "apple": FoodReference("Apple", 0.78, 182.0, 52.0, 0.3, 13.8, 0.2, 2.4),
    "banana": FoodReference("Banana", 0.94, 118.0, 89.0, 1.1, 22.8, 0.3, 2.6),
    "orange": FoodReference("Orange", 0.87, 131.0, 47.0, 0.9, 11.8, 0.1, 2.4),
    "cooked rice": FoodReference("Cooked White Rice", 0.85, 158.0, 130.0, 2.7, 28.2, 0.3, 0.4),
    "chicken breast": FoodReference("Grilled Chicken Breast", 1.05, 140.0, 165.0, 31.0, 0.0, 3.6, 0.0),
    "boiled egg": FoodReference("Boiled Egg", 1.03, 50.0, 155.0, 13.0, 1.1, 11.0, 0.0),
    "broccoli": FoodReference("Steamed Broccoli", 0.55, 91.0, 35.0, 2.4, 7.2, 0.4, 3.3),
    "avocado": FoodReference("Avocado", 0.96, 150.0, 160.0, 2.0, 8.5, 14.7, 6.7),
    "bread": FoodReference("Bread Roll", 0.35, 50.0, 265.0, 9.0, 49.0, 3.2, 2.7),
    "mixed meal": FoodReference("Plated Mixed Meal", 0.88, 300.0, 145.0, 11.0, 16.0, 4.2, 2.0),
}


def _is_known_whole_food(food_label: str) -> bool:
    """Return True if food_label matches a specific curated entry (excluding generic mixed meal)."""
    ref = get_food_reference(food_label)
    return ref.label != FOOD_DATABASE["mixed meal"].label


FOOD_SYNONYMS: dict[str, str] = {
    "white rice": "cooked rice",
    "steamed rice": "cooked rice",
    "steamed white rice": "cooked rice",
    "plain rice": "cooked rice",
    "jasmine rice": "cooked rice",
    "basmati rice": "cooked rice",
    "rice": "cooked rice",
}


def get_food_reference(food_label: str) -> FoodReference:
    key = food_label.strip().lower()
    if not key:
        return FOOD_DATABASE["mixed meal"]
    if key in FOOD_DATABASE:
        return FOOD_DATABASE[key]
    if key in FOOD_SYNONYMS:
        return FOOD_DATABASE[FOOD_SYNONYMS[key]]
    for ref in FOOD_DATABASE.values():
        if ref.label.lower() == key:
            return ref
    key_tokens = set(key.replace(",", " ").replace("-", " ").split())
    for db_key, ref in FOOD_DATABASE.items():
        if db_key == "mixed meal":
            continue
        db_tokens = set(db_key.split())
        if db_key in key or key in db_key or (db_tokens and db_tokens.issubset(key_tokens)):
            return ref
    if "rice" in key_tokens and "fried" not in key_tokens:
        return FOOD_DATABASE["cooked rice"]
    return FOOD_DATABASE["mixed meal"]


def calculate_macros_from_weight(
    food_label: str,
    weight_g: float,
    usda_override: Optional[dict[str, float]] = None,
) -> tuple[MacroBreakdown, str]:
    """Compute calories & macros for a given weight in grams."""
    scale = max(weight_g, 0.0) / 100.0
    if usda_override:
        macros = MacroBreakdown(
            calories_kcal=round(usda_override.get("calories", 0.0) * scale, 1),
            protein_g=round(usda_override.get("protein", 0.0) * scale, 1),
            carbs_g=round(usda_override.get("carbs", 0.0) * scale, 1),
            fat_g=round(usda_override.get("fat", 0.0) * scale, 1),
            fiber_g=round(usda_override.get("fiber", 0.0) * scale, 1),
        )
        return macros, "USDA FoodData Central"

    ref = get_food_reference(food_label)
    macros = MacroBreakdown(
        calories_kcal=round(ref.kcal_per_100g * scale, 1),
        protein_g=round(ref.protein_per_100g * scale, 1),
        carbs_g=round(ref.carbs_per_100g * scale, 1),
        fat_g=round(ref.fat_per_100g * scale, 1),
        fiber_g=round(ref.fiber_per_100g * scale, 1),
    )
    return macros, "Local USDA Reference Table"


EXCLUDED_USDA_TERMS = ("dehydrated", "powder", "dried", "chips", "candied", "freeze-dried")


async def fetch_usda_per_100g(food_label: str) -> Optional[dict[str, float]]:
    """Best-effort async lookup against USDA FoodData Central (avoids dehydrated/powder mismatches)."""
    # For curated whole foods & fallback meal in our verified USDA table, use exact local values
    key = food_label.strip().lower()
    if key in FOOD_DATABASE:
        return None
    for ref in FOOD_DATABASE.values():
        if ref.label.lower() == key:
            return None

    if not settings.usda_api_key:
        return None
    url = "https://api.nal.usda.gov/fdc/v1/foods/search"
    params = {
        "api_key": settings.usda_api_key,
        "query": food_label,
        "pageSize": 5,
        "dataType": "Foundation,SR Legacy",
    }
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(url, params=params)
            if resp.status_code != 200:
                return None
            foods = resp.json().get("foods") or []
            if not foods:
                return None

            query_lower = food_label.lower()
            chosen = None
            for candidate in foods:
                desc = (candidate.get("description") or "").lower()
                if any(term in desc and term not in query_lower for term in EXCLUDED_USDA_TERMS):
                    continue
                chosen = candidate
                break
            if chosen is None:
                chosen = foods[0]

            nutrients = chosen.get("foodNutrients", [])
            result = {"calories": 0.0, "protein": 0.0, "carbs": 0.0, "fat": 0.0, "fiber": 0.0}
            for item in nutrients:
                name = (item.get("nutrientName") or "").lower()
                val = float(item.get("value") or 0.0)
                unit = (item.get("unitName") or "").lower()
                if "energy" in name and unit == "kcal":
                    result["calories"] = val
                elif name == "protein":
                    result["protein"] = val
                elif "carbohydrate" in name:
                    result["carbs"] = val
                elif "total lipid" in name:
                    result["fat"] = val
                elif "fiber, total dietary" in name:
                    result["fiber"] = val
            return result if result["calories"] > 0 else None
    except Exception:
        return None
