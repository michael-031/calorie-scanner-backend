"""Ephemeral scratch storage, 64 KB chunked streaming uploads, TTL sweeper & eval sampling."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from fastapi import HTTPException, UploadFile

from app.config import settings

UPLOAD_CHUNK_BYTES = 64 * 1024  # 64 KB streaming chunks
MAX_EVAL_SAMPLE_BYTES = 600 * 1024  # 600 KB cap per saved eval sample


def _scratch_root() -> Path:
    root = settings.scratch_dir if settings.scratch_dir is not None else settings.runs_dir
    root.mkdir(parents=True, exist_ok=True)
    return root


async def stream_upload_to_file(
    upload: UploadFile,
    dest: Path,
    *,
    max_mb: Optional[int] = None,
) -> tuple[int, str]:
    """Stream an UploadFile to disk in 64 KB chunks while computing exact SHA-256.

    Prevents loading 22-28 MB videos into RAM on 8 GB hosts. Raises HTTP 413 if
    the uploaded stream exceeds `max_mb`.
    """
    limit_mb = max_mb if max_mb is not None else settings.max_upload_mb
    max_bytes = max(1, int(limit_mb)) * 1024 * 1024

    dest.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    total = 0

    try:
        with dest.open("wb") as out:
            while True:
                chunk = await upload.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds maximum allowed size of {limit_mb} MB.",
                    )
                hasher.update(chunk)
                out.write(chunk)
    except Exception:
        if dest.exists():
            try:
                dest.unlink()
            except OSError:
                pass
        raise
    return total, hasher.hexdigest()


@contextmanager
def ephemeral_job_dir(job_id: str) -> Iterator[Path]:
    """Provide a per-job scratch directory cleaned up unconditionally on exit.

    When `settings.keep_debug_artifacts` is True, the directory is preserved for debugging.
    """
    root = _scratch_root()
    prefix = "" if settings.keep_debug_artifacts else ".tmp_"
    job_dir = root / f"{prefix}{job_id}"
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield job_dir
    finally:
        if not settings.keep_debug_artifacts:
            shutil.rmtree(job_dir, ignore_errors=True)


def sweep_stale_scratch(ttl_minutes: Optional[int] = None) -> int:
    """Remove orphaned `.tmp_*` scratch directories older than `ttl_minutes`."""
    ttl = ttl_minutes if ttl_minutes is not None else settings.scratch_ttl_minutes
    cutoff = time.time() - (max(1, ttl) * 60.0)
    root = _scratch_root()
    removed = 0
    for entry in root.iterdir():
        if not entry.is_dir() or not entry.name.startswith(".tmp_"):
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def save_eval_sample(
    job_id: str,
    *,
    metadata: dict,
    media_paths: Optional[list[Path]] = None,
) -> Optional[Path]:
    """Opt-in corpus builder (`SAVE_EVAL_SAMPLES=true`) capped at <= 600 KB per sample."""
    if not settings.save_eval_samples:
        return None
    eval_dir = settings.base_dir / "data" / "eval_samples" / job_id
    eval_dir.mkdir(parents=True, exist_ok=True)
    budget = MAX_EVAL_SAMPLE_BYTES
    saved_files: list[str] = []

    for src in (media_paths or []):
        if not src.exists() or not src.is_file():
            continue
        sz = src.stat().st_size
        if sz <= budget:
            dst = eval_dir / src.name
            shutil.copy2(src, dst)
            budget -= sz
            saved_files.append(src.name)

    record = {
        "job_id": job_id,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "files": saved_files,
        **metadata,
    }
    (eval_dir / "sample.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return eval_dir
