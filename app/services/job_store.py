"""Lightweight disk-backed job store to keep system RAM usage near zero."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import settings
from app.schemas import JobStatus, NutritionEstimate, PipelineStage, ScanJob, ScanMode, TraceSpan


def _job_file(job_id: str) -> Path:
    job_dir = settings.runs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir / "job.json"


def create_job(job_id: str, mode: ScanMode, dry_run: bool, trace_id: str = "") -> ScanJob:
    now = datetime.now(timezone.utc)
    job = ScanJob(
        job_id=job_id,
        trace_id=trace_id,
        mode=mode,
        status=JobStatus.QUEUED,
        stage=PipelineStage.QUEUED,
        progress_pct=0,
        dry_run=dry_run,
        created_at=now,
        updated_at=now,
        spans=[],
    )
    save_job(job)
    return job


def save_job(job: ScanJob) -> None:
    job.updated_at = datetime.now(timezone.utc)
    _job_file(job.job_id).write_text(job.model_dump_json(indent=2), encoding="utf-8")


def get_job(job_id: str) -> Optional[ScanJob]:
    path = settings.runs_dir / job_id / "job.json"
    if not path.exists():
        return None
    return ScanJob.model_validate(json.loads(path.read_text(encoding="utf-8")))


def update_job_stage(
    job_id: str,
    *,
    status: JobStatus,
    stage: PipelineStage,
    progress_pct: int,
    result: Optional[NutritionEstimate] = None,
    error: Optional[str] = None,
    spans: Optional[list[TraceSpan]] = None,
) -> Optional[ScanJob]:
    job = get_job(job_id)
    if job is None:
        return None
    job.status = status
    job.stage = stage
    job.progress_pct = progress_pct
    if result is not None:
        job.result = result
    if error is not None:
        job.error = error
    if spans is not None:
        job.spans = spans
    save_job(job)
    return job
