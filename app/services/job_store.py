"""Unified SQLite-backed job store (replaces scattered runs/<job_id>/job.json files)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from app.schemas import JobStatus, NutritionEstimate, PipelineStage, ScanJob, ScanMode, TraceSpan
from app.services.db import get_connection
from app.services.mesh_codec import decode_twin_mesh_bin, encode_twin_mesh_bin


def _compact_job_for_storage(job: ScanJob) -> ScanJob:
    """Store Digital Twin geometry as zlib-quantized `TwinMeshBin` at rest (~10x smaller DB rows)."""
    if job.result is None or job.result.digital_twin is None:
        return job
    twin = job.result.digital_twin
    if twin.mesh is not None and twin.mesh.vertices and not twin.mesh_bin:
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
        if twin.mesh is not None and twin.mesh.vertices:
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
    """Return job, keeping JSON default compatible while serving opt-in `?mesh_format=bin`."""
    conn = get_connection()
    row = conn.execute(
        "SELECT payload_json FROM scan_jobs WHERE job_id = ?",
        (job_id,),
    ).fetchone()
    if row is None:
        return None
    job = ScanJob.model_validate(json.loads(row["payload_json"]))
    return _inflate_job_for_format(job, mesh_format=mesh_format)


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
