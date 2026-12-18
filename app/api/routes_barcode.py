"""Pipeline A REST endpoint: Packaged food barcode lookup (UPC/EAN)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.schemas import NutritionEstimate
from app.services.barcode import lookup_barcode

router = APIRouter(prefix="/api/v1/barcode", tags=["Pipeline A — Barcode Scanning"])


@router.get("/{code}", response_model=NutritionEstimate)
async def get_barcode_nutrition(
    code: str,
    servings: float = Query(default=1.0, gt=0, le=50, description="Number of servings consumed"),
    amount: Optional[float] = Query(
        default=None,
        gt=0,
        le=10000,
        description="Optional custom amount in g or mL (overrides servings)",
    ),
) -> NutritionEstimate:
    """Look up a packaged food UPC/EAN barcode via Open Food Facts (primary) + USDA (fallback)."""
    try:
        estimate = await lookup_barcode(code, servings=servings, amount=amount)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if estimate is None:
        raise HTTPException(
            status_code=404,
            detail=f"Barcode '{code}' was not found in Open Food Facts or USDA FoodData Central.",
        )
    return estimate
