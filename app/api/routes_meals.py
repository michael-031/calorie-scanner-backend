"""Daily calorie deficit tracker API endpoints (SQLite WAL-backed)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.observability.tracing import trace_stage
from app.schemas import (
    CalorieGoal,
    CalorieGoalUpdate,
    DailySummary,
    MealLogCreate,
    MealLogEntry,
)
from app.services.meal_log import (
    add_meal_log,
    delete_meal_log,
    get_calorie_goal,
    get_daily_summary,
    update_calorie_goal,
)

router = APIRouter(prefix="/api/v1/meals", tags=["Calorie Deficit Log"])


@router.get("/today", response_model=DailySummary)
async def read_daily_summary(
    date: Optional[str] = Query(default=None, description="Optional YYYY-MM-DD override"),
    local_date: Optional[str] = Query(default=None, description="Client local YYYY-MM-DD (fixes UTC+8 rollover)"),
) -> DailySummary:
    with trace_stage("db_daily_summary"):
        return get_daily_summary(target_date=date, local_date=local_date)


@router.post("", response_model=MealLogEntry, status_code=201)
async def create_meal_entry(payload: MealLogCreate) -> MealLogEntry:
    with trace_stage("db_add_meal"):
        return add_meal_log(payload)


@router.delete("/{meal_id}")
async def remove_meal_entry(meal_id: int) -> dict:
    with trace_stage("db_delete_meal"):
        deleted = delete_meal_log(meal_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Meal log {meal_id} not found.")
    return {"deleted": True, "id": meal_id}


@router.get("/goal", response_model=CalorieGoal)
async def read_calorie_goal() -> CalorieGoal:
    with trace_stage("db_get_goal"):
        return get_calorie_goal()


@router.put("/goal", response_model=CalorieGoal)
async def set_calorie_goal(payload: CalorieGoalUpdate) -> CalorieGoal:
    with trace_stage("db_update_goal"):
        return update_calorie_goal(
            payload.daily_calorie_target,
            payload.protein_target_g,
            payload.carbs_target_g,
            payload.fat_target_g,
        )
