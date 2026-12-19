"""Unified SQLite WAL database manager with thread-local pooled connections.

Eliminates per-query `init_db()` DDL storms while remaining safe under pytest's
`monkeypatch.setattr(settings, "db_path", ...)` test isolation.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import settings

_local = threading.local()
_init_lock = threading.Lock()
_initialized_paths: set[str] = set()
_all_conns: list[sqlite3.Connection] = []


def _db_key(path: Optional[Path] = None) -> str:
    target = path or settings.db_path
    return str(Path(target).resolve())


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA mmap_size=67108864;")
    conn.execute("PRAGMA busy_timeout=5000;")


def _ensure_schema(conn: sqlite3.Connection, key: str) -> None:
    if key in _initialized_paths:
        return
    with _init_lock:
        if key in _initialized_paths:
            return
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

            CREATE TABLE IF NOT EXISTS scan_jobs (
                job_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                progress_pct INTEGER NOT NULL DEFAULT 0,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_scan_jobs_updated ON scan_jobs (updated_at);

            CREATE TABLE IF NOT EXISTS barcode_cache (
                barcode TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                source TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS usda_cache (
                query_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scan_hash_cache (
                sha256 TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS calibration_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT,
                food_label TEXT NOT NULL,
                scale_method TEXT NOT NULL,
                estimated_weight_g REAL NOT NULL,
                actual_weight_g REAL,
                estimated_length_cm REAL,
                actual_length_cm REAL,
                weight_error_pct REAL,
                length_error_pct REAL,
                container_type TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_calibration_created ON calibration_feedback (created_at);
            """
        )
        # Lightweight forward migration for pre-existing databases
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
        conn.commit()
        _initialized_paths.add(key)


def get_connection(path: Optional[Path] = None) -> sqlite3.Connection:
    """Return a thread-local WAL connection for the active settings.db_path."""
    target = Path(path or settings.db_path).resolve()
    key = str(target)

    conns: dict[str, sqlite3.Connection] = getattr(_local, "conns", None)  # type: ignore[assignment]
    if conns is None:
        conns = {}
        _local.conns = conns

    conn = conns.get(key)
    if conn is not None:
        if target.exists():
            _ensure_schema(conn, key)
            return conn
        try:
            conn.close()
        except Exception:
            pass
        conns.pop(key, None)
        with _init_lock:
            _initialized_paths.discard(key)

    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _apply_pragmas(conn)
    _ensure_schema(conn, key)
    conns[key] = conn
    with _init_lock:
        _all_conns.append(conn)
    return conn


def init_db(path: Optional[Path] = None) -> None:
    """Initialize schema once for the active database path."""
    key = _db_key(path)
    target = Path(path or settings.db_path).resolve()
    if not target.exists():
        with _init_lock:
            _initialized_paths.discard(key)
    get_connection(target)


def close_all_connections() -> None:
    """Close all tracked SQLite connections across threads (clean shutdown & temp cleanup)."""
    conns: Optional[dict[str, sqlite3.Connection]] = getattr(_local, "conns", None)
    if conns:
        conns.clear()
    with _init_lock:
        to_close = list(_all_conns)
        _all_conns.clear()
        _initialized_paths.clear()
    for conn in to_close:
        try:
            conn.close()
        except Exception:
            pass


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _expires_iso(ttl_days: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=ttl_days)).isoformat()


def _is_expired(expires_at: str) -> bool:
    try:
        dt = datetime.fromisoformat(expires_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= dt
    except ValueError:
        return True


def cache_get_barcode(barcode: str) -> Optional[dict[str, Any]]:
    conn = get_connection()
    row = conn.execute(
        "SELECT payload_json, expires_at FROM barcode_cache WHERE barcode = ?",
        (barcode,),
    ).fetchone()
    if row is None or _is_expired(row["expires_at"]):
        return None
    try:
        return json.loads(row["payload_json"])
    except json.JSONDecodeError:
        return None


def cache_set_barcode(barcode: str, payload: dict[str, Any], source: str, ttl_days: Optional[int] = None) -> None:
    ttl = ttl_days if ttl_days is not None else settings.barcode_cache_ttl_days
    conn = get_connection()
    with conn:
        conn.execute(
            """
            INSERT INTO barcode_cache (barcode, payload_json, source, expires_at, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(barcode) DO UPDATE SET
                payload_json = excluded.payload_json,
                source = excluded.source,
                expires_at = excluded.expires_at,
                created_at = excluded.created_at
            """,
            (barcode, json.dumps(payload), source, _expires_iso(ttl), _now_iso()),
        )


def cache_get_usda(query_key: str) -> Optional[dict[str, float]]:
    conn = get_connection()
    row = conn.execute(
        "SELECT payload_json, expires_at FROM usda_cache WHERE query_key = ?",
        (query_key.strip().lower(),),
    ).fetchone()
    if row is None or _is_expired(row["expires_at"]):
        return None
    try:
        return json.loads(row["payload_json"])
    except json.JSONDecodeError:
        return None


def cache_set_usda(query_key: str, payload: dict[str, float], ttl_days: Optional[int] = None) -> None:
    ttl = ttl_days if ttl_days is not None else settings.usda_cache_ttl_days
    conn = get_connection()
    with conn:
        conn.execute(
            """
            INSERT INTO usda_cache (query_key, payload_json, expires_at, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(query_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                expires_at = excluded.expires_at,
                created_at = excluded.created_at
            """,
            (query_key.strip().lower(), json.dumps(payload), _expires_iso(ttl), _now_iso()),
        )


def cache_get_scan_hash(sha256: str, mode: str) -> Optional[dict[str, Any]]:
    """Exact SHA-256 content-hash cache lookup (never perceptual hashing)."""
    conn = get_connection()
    row = conn.execute(
        "SELECT payload_json, expires_at FROM scan_hash_cache WHERE sha256 = ? AND mode = ?",
        (sha256, mode),
    ).fetchone()
    if row is None or _is_expired(row["expires_at"]):
        return None
    try:
        return json.loads(row["payload_json"])
    except json.JSONDecodeError:
        return None


def cache_set_scan_hash(sha256: str, mode: str, payload: dict[str, Any], ttl_days: float = 1.0) -> None:
    """Store exact SHA-256 retry cache entry."""
    conn = get_connection()
    with conn:
        conn.execute(
            """
            INSERT INTO scan_hash_cache (sha256, mode, payload_json, expires_at, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(sha256) DO UPDATE SET
                mode = excluded.mode,
                payload_json = excluded.payload_json,
                expires_at = excluded.expires_at,
                created_at = excluded.created_at
            """,
            (sha256, mode, json.dumps(payload), _expires_iso(ttl_days), _now_iso()),
        )
