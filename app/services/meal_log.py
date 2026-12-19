"""Unified SQLite WAL persistence for daily calorie deficit tracking & calibration feedback."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from app.schemas import (
    CalibrationFeedbackCreate,
    CalibrationFeedbackEntry,
    CalibrationStats,
    CalorieGoal,
    DailySummary,
    MealLogCreate,
    MealLogEntry,
)
from app.services.db import get_connection, init_db as _db_init


def init_db() -> None:
    _db_init()


def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def get_calorie_goal() -> CalorieGoal:
    conn = get_connection()
    row = conn.execute(
        """
        SELECT daily_calorie_target, protein_target_g, carbs_target_g, fat_target_g
        FROM calorie_goal WHERE id = 1
        """
    ).fetchone()
    return CalorieGoal(
        daily_calorie_target=float(row["daily_calorie_target"]),
        protein_target_g=float(row["protein_target_g"]),
        carbs_target_g=float(row["carbs_target_g"]),
        fat_target_g=float(row["fat_target_g"]),
    )


def update_calorie_goal(
    daily_calorie_target: float,
    protein_target_g: float,
    carbs_target_g: float = 180.0,
    fat_target_g: float = 60.0,
) -> CalorieGoal:
    conn = get_connection()
    with conn:
        conn.execute(
            """
            UPDATE calorie_goal
            SET daily_calorie_target = ?, protein_target_g = ?, carbs_target_g = ?, fat_target_g = ?
            WHERE id = 1
            """,
            (daily_calorie_target, protein_target_g, carbs_target_g, fat_target_g),
        )
    return CalorieGoal(
        daily_calorie_target=daily_calorie_target,
        protein_target_g=protein_target_g,
        carbs_target_g=carbs_target_g,
        fat_target_g=fat_target_g,
    )


def add_meal_log(payload: MealLogCreate) -> MealLogEntry:
    conn = get_connection()
    logged_date = (payload.local_date or payload.logged_date or _today_str()).strip()
    created_at = datetime.now(timezone.utc).isoformat()
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO meal_logs (
                logged_date, food_label, estimated_weight_g, volume_cm3,
                calories_kcal, protein_g, carbs_g, fat_g, fiber_g,
                scan_mode, job_id, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                logged_date,
                payload.food_label.strip(),
                payload.estimated_weight_g,
                payload.volume_cm3,
                payload.calories_kcal,
                payload.protein_g,
                payload.carbs_g,
                payload.fat_g,
                payload.fiber_g,
                payload.scan_mode,
                payload.job_id,
                created_at,
            ),
        )
        meal_id = int(cursor.lastrowid)
        row = conn.execute("SELECT * FROM meal_logs WHERE id = ?", (meal_id,)).fetchone()
    return MealLogEntry(**dict(row))


def delete_meal_log(meal_id: int) -> bool:
    conn = get_connection()
    with conn:
        cursor = conn.execute("DELETE FROM meal_logs WHERE id = ?", (meal_id,))
        return cursor.rowcount > 0


def get_daily_summary(
    target_date: Optional[str] = None,
    *,
    local_date: Optional[str] = None,
) -> DailySummary:
    """Fetch goal + all meals for the requested date in a SINGLE WAL connection."""
    conn = get_connection()
    date_str = (target_date or local_date or _today_str()).strip()
    goal_row = conn.execute(
        """
        SELECT daily_calorie_target, protein_target_g, carbs_target_g, fat_target_g
        FROM calorie_goal WHERE id = 1
        """
    ).fetchone()
    rows = conn.execute(
        "SELECT * FROM meal_logs WHERE logged_date = ? ORDER BY id DESC",
        (date_str,),
    ).fetchall()

    daily_target = float(goal_row["daily_calorie_target"])
    meals = [MealLogEntry(**dict(r)) for r in rows]
    calories_consumed = round(sum(m.calories_kcal for m in meals), 1)
    protein_consumed = round(sum(m.protein_g for m in meals), 1)
    carbs_consumed = round(sum(m.carbs_g for m in meals), 1)
    fat_consumed = round(sum(m.fat_g for m in meals), 1)
    fiber_consumed = round(sum(m.fiber_g for m in meals), 1)
    calories_remaining = round(daily_target - calories_consumed, 1)

    return DailySummary(
        date=date_str,
        daily_calorie_target=daily_target,
        protein_target_g=float(goal_row["protein_target_g"]),
        carbs_target_g=float(goal_row["carbs_target_g"]),
        fat_target_g=float(goal_row["fat_target_g"]),
        calories_consumed=calories_consumed,
        calories_remaining=calories_remaining,
        is_in_deficit=calories_consumed <= daily_target,
        protein_consumed_g=protein_consumed,
        carbs_consumed_g=carbs_consumed,
        fat_consumed_g=fat_consumed,
        fiber_consumed_g=fiber_consumed,
        meal_count=len(meals),
        meals=meals,
    )


def add_calibration_feedback(payload: CalibrationFeedbackCreate) -> CalibrationFeedbackEntry:
    """Persist kitchen-scale actual weight/length feedback for closed-loop accuracy tracking."""
    conn = get_connection()
    weight_err: Optional[float] = None
    if payload.actual_weight_g and payload.actual_weight_g > 0:
        weight_err = round(
            ((payload.estimated_weight_g - payload.actual_weight_g) / payload.actual_weight_g) * 100.0,
            2,
        )
    length_err: Optional[float] = None
    if (
        payload.actual_length_cm
        and payload.actual_length_cm > 0
        and payload.estimated_length_cm is not None
    ):
        length_err = round(
            ((payload.estimated_length_cm - payload.actual_length_cm) / payload.actual_length_cm) * 100.0,
            2,
        )
    created_at = datetime.now(timezone.utc).isoformat()
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO calibration_feedback (
                job_id, food_label, scale_method, estimated_weight_g, actual_weight_g,
                estimated_length_cm, actual_length_cm, weight_error_pct, length_error_pct,
                container_type, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload.job_id,
                payload.food_label.strip(),
                payload.scale_method.strip() or "unknown",
                payload.estimated_weight_g,
                payload.actual_weight_g,
                payload.estimated_length_cm,
                payload.actual_length_cm,
                weight_err,
                length_err,
                payload.container_type,
                created_at,
            ),
        )
        row = conn.execute(
            "SELECT * FROM calibration_feedback WHERE id = ?",
            (int(cursor.lastrowid),),
        ).fetchone()
    return CalibrationFeedbackEntry(**dict(row))


def get_calibration_stats() -> CalibrationStats:
    """Aggregate MAPE and signed bias across all logged calibration samples."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT scale_method, weight_error_pct, length_error_pct FROM calibration_feedback"
    ).fetchall()
    if not rows:
        return CalibrationStats(sample_count=0)

    w_errs = [float(r["weight_error_pct"]) for r in rows if r["weight_error_pct"] is not None]
    l_errs = [float(r["length_error_pct"]) for r in rows if r["length_error_pct"] is not None]

    by_method: dict[str, list[float]] = {}
    for r in rows:
        if r["weight_error_pct"] is not None:
            by_method.setdefault(str(r["scale_method"]), []).append(float(r["weight_error_pct"]))

    method_summary = {
        method: {
            "count": float(len(vals)),
            "mape_pct": round(sum(abs(v) for v in vals) / len(vals), 2),
            "bias_pct": round(sum(vals) / len(vals), 2),
        }
        for method, vals in by_method.items()
    }

    return CalibrationStats(
        sample_count=len(rows),
        weight_mape_pct=round(sum(abs(v) for v in w_errs) / len(w_errs), 2) if w_errs else None,
        length_mape_pct=round(sum(abs(v) for v in l_errs) / len(l_errs), 2) if l_errs else None,
        mean_weight_bias_pct=round(sum(w_errs) / len(w_errs), 2) if w_errs else None,
        by_scale_method=method_summary,
    )
