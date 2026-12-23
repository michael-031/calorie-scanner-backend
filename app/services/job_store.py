"""Unified SQLite-backed job store (replaces scattered runs/<job_id>/job.json files)."""

from __future__ import annotations

from collections import OrderedDict
import json
import threading
from datetime import datetime, timezone
from typing import Optional

from app.config import settings
from app.schemas import JobStatus, NutritionEstimate, PipelineStage, ScanJob, ScanMode, TraceSpan
from app.services.db import get_connection
from app.services.mesh_codec import decode_twin_mesh_bin, encode_twin_mesh_bin

_HOT_LOCK = threading.Lock()
_HOT_JOBS: OrderedDict[tuple[str, str], ScanJob] = OrderedDict()
_HOT_MAX_SIZE = 8


def clear_hot_jobs_cache() -> None:
    """Clear in-memory hot job cache (useful for tests/reset)."""
    with _HOT_LOCK:
        _HOT_JOBS.clear()


def _hot_key(job_id: str) -> tuple[str, str]:
    return (str(settings.db_path), job_id)


def _hot_put(job: ScanJob) -> None:
    key = _hot_key(job.job_id)
    with _HOT_LOCK:
        _HOT_JOBS[key] = job
        _HOT_JOBS.move_to_end(key)
        while len(_HOT_JOBS) > _HOT_MAX_SIZE:
            _HOT_JOBS.popitem(last=False)


def _hot_get(job_id: str) -> Optional[ScanJob]:
    key = _hot_key(job_id)
    with _HOT_LOCK:
        cached = _HOT_JOBS.get(key)
        if cached is not None:
            _HOT_JOBS.move_to_end(key)
            return cached
    return None


def _compact_job_for_storage(job: ScanJob) -> ScanJob:
    """Store Digital Twin geometry as zlib-quantized `TwinMeshBin` at rest (~10x smaller DB rows)."""
    if job.result is None or job.result.digital_twin is None:
        return job
    twin = job.result.digital_twin
    if twin.mesh is not None and twin.mesh.vertices and twin.mesh.faces and not twin.mesh_bin:
        mesh_bin = encode_twin_mesh_bin(twin.mesh)
        new_twin = twin.model_copy(update={"mesh_bin": mesh_bin, "mesh": None, "points": []})
        return job.model_copy(update={"result": job.result.model_copy(update={"digital_twin": new_twin})})
    return job


def _inflate_job_for_format(job: ScanJob, mesh_format: str = "json") -> ScanJob:
    """Serve JSON `mesh` + `points` by default (backward compatible) or `mesh_bin` when requested."""
    if job.result is None or job.result.digital_twin is None:
        return job
    twin = job.result.digital_twin
    fmt = (mesh_format or "json").lower()
    if fmt == "bin":
        if twin.mesh_bin:
            return job
        if twin.mesh is not None and twin.mesh.vertices and twin.mesh.faces:
            mesh_bin = encode_twin_mesh_bin(twin.mesh)
            new_twin = twin.model_copy(update={"mesh_bin": mesh_bin, "mesh": None, "points": []})
            return job.model_copy(update={"result": job.result.model_copy(update={"digital_twin": new_twin})})
        return job

    # Default JSON response: inflate compressed `mesh_bin` back into `mesh` (+ `points`) on demand
    if twin.mesh is None and twin.mesh_bin:
        decoded_mesh = decode_twin_mesh_bin(twin.mesh_bin)
        pts = twin.points if twin.points else decoded_mesh.vertices
        new_twin = twin.model_copy(update={"mesh": decoded_mesh, "mesh_bin": None, "points": pts})
        return job.model_copy(update={"result": job.result.model_copy(update={"digital_twin": new_twin})})
    return job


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
    stored = _compact_job_for_storage(job)
    _hot_put(stored)
    payload_json = stored.model_dump_json(exclude_none=True)
    conn = get_connection()
    with conn:
        conn.execute(
            """
            INSERT INTO scan_jobs (job_id, mode, status, stage, progress_pct, payload_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                mode = excluded.mode,
                status = excluded.status,
                stage = excluded.stage,
                progress_pct = excluded.progress_pct,
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at
            """,
            (
                job.job_id,
                job.mode.value,
                job.status.value,
                job.stage.value,
                int(job.progress_pct),
                payload_json,
                job.updated_at.isoformat(),
            ),
        )


def get_job(job_id: str) -> Optional[ScanJob]:
    return get_job_with_mesh_format(job_id, mesh_format="json")


def get_job_with_mesh_format(job_id: str, mesh_format: str = "json") -> Optional[ScanJob]:
    """Return job, checking hot LRU cache first, serving JSON or compact `?mesh_format=bin`."""
    cached = _hot_get(job_id)
    if cached is not None:
        return _inflate_job_for_format(cached.model_copy(), mesh_format=mesh_format)
    conn = get_connection()
    row = conn.execute(
        "SELECT payload_json FROM scan_jobs WHERE job_id = ?",
        (job_id,),
    ).fetchone()
    if row is None:
        return None
    job = ScanJob.model_validate(json.loads(row["payload_json"]))
    _hot_put(job)
    return _inflate_job_for_format(job, mesh_format=mesh_format)


def update_job_stage(
    job_id: str,
    *,
    status: JobStatus,
    stage: PipelineStage,
    progress_pct: int,
    result: Optional[NutritionEstimate] = None,
    partial_result: Optional[NutritionEstimate] = None,
    error: Optional[str] = None,
    spans: Optional[list[TraceSpan]] = None,
) -> Optional[ScanJob]:
    job = get_job_with_mesh_format(job_id, mesh_format="bin")
    if job is None:
        return None
    job.status = status
    job.stage = stage
    job.progress_pct = progress_pct
    if partial_result is not None and result is None:
        job.partial_result = partial_result
    if result is not None:
        job.result = result
        job.partial_result = None
    if error is not None:
        job.error = error
    if spans is not None:
        job.spans = spans
    save_job(job)
    return job
