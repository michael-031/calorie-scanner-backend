"""Lightweight SQLite persistence for daily calorie deficit tracking."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Optional

from app.config import settings
from app.schemas import CalorieGoal, DailySummary, MealLogCreate, MealLogEntry


def _connect() -> sqlite3.Connection:
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS calorie_goal (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                daily_calorie_target REAL NOT NULL DEFAULT 1800.0,
                protein_target_g REAL NOT NULL DEFAULT 140.0,
                carbs_target_g REAL NOT NULL DEFAULT 180.0,
                fat_target_g REAL NOT NULL DEFAULT 60.0
            );

            CREATE TABLE IF NOT EXISTS meal_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                logged_date TEXT NOT NULL,
                food_label TEXT NOT NULL,
                estimated_weight_g REAL NOT NULL,
                volume_cm3 REAL,
                calories_kcal REAL NOT NULL,
                protein_g REAL NOT NULL DEFAULT 0.0,
                carbs_g REAL NOT NULL DEFAULT 0.0,
                fat_g REAL NOT NULL DEFAULT 0.0,
                fiber_g REAL NOT NULL DEFAULT 0.0,
                scan_mode TEXT NOT NULL DEFAULT 'fast',
                job_id TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_meal_logs_date ON meal_logs (logged_date);
            """
        )
        # Safe lightweight migration for existing SQLite files BEFORE inserting defaults
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(calorie_goal)").fetchall()}
        if "carbs_target_g" not in cols:
            conn.execute("ALTER TABLE calorie_goal ADD COLUMN carbs_target_g REAL NOT NULL DEFAULT 180.0")
        if "fat_target_g" not in cols:
            conn.execute("ALTER TABLE calorie_goal ADD COLUMN fat_target_g REAL NOT NULL DEFAULT 60.0")

        conn.execute(
            """
            INSERT OR IGNORE INTO calorie_goal (
                id, daily_calorie_target, protein_target_g, carbs_target_g, fat_target_g
            )
            VALUES (1, 1800.0, 140.0, 180.0, 60.0)
            """
        )


def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def get_calorie_goal() -> CalorieGoal:
    init_db()
    with _connect() as conn:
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
    init_db()
    with _connect() as conn:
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
    init_db()
    logged_date = payload.logged_date or _today_str()
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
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
    init_db()
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM meal_logs WHERE id = ?", (meal_id,))
        return cursor.rowcount > 0


def get_daily_summary(target_date: Optional[str] = None) -> DailySummary:
    init_db()
    date_str = target_date or _today_str()
    goal = get_calorie_goal()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM meal_logs WHERE logged_date = ? ORDER BY id DESC",
            (date_str,),
        ).fetchall()

    meals = [MealLogEntry(**dict(r)) for r in rows]
    calories_consumed = round(sum(m.calories_kcal for m in meals), 1)
    protein_consumed = round(sum(m.protein_g for m in meals), 1)
    carbs_consumed = round(sum(m.carbs_g for m in meals), 1)
    fat_consumed = round(sum(m.fat_g for m in meals), 1)
    fiber_consumed = round(sum(m.fiber_g for m in meals), 1)
    calories_remaining = round(goal.daily_calorie_target - calories_consumed, 1)

    return DailySummary(
        date=date_str,
        daily_calorie_target=goal.daily_calorie_target,
        protein_target_g=goal.protein_target_g,
        carbs_target_g=goal.carbs_target_g,
        fat_target_g=goal.fat_target_g,
        calories_consumed=calories_consumed,
        calories_remaining=calories_remaining,
        is_in_deficit=calories_consumed <= goal.daily_calorie_target,
        protein_consumed_g=protein_consumed,
        carbs_consumed_g=carbs_consumed,
        fat_consumed_g=fat_consumed,
        fiber_consumed_g=fiber_consumed,
        meal_count=len(meals),
        meals=meals,
    )
