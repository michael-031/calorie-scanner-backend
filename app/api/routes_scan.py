"""Pipeline C REST endpoints: streaming uploads, exact SHA-256 retry cache, bin mesh, SSE & calibration."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from app.config import settings
from app.observability.tracing import get_trace_id, trace_stage
from app.pipeline_c.fast_mode import run_fast_mode
from app.pipeline_c.orchestrator import run_3dgs_pipeline_job
from app.schemas import (
    CalibrationFeedbackCreate,
    CalibrationFeedbackEntry,
    CalibrationStats,
    FoodSearchResult,
    JobStatus,
    NutritionEstimate,
    PipelineStage,
    ScanJob,
    ScanMode,
    TraceSpan,
)
from app.services.db import cache_get_scan_hash, cache_set_scan_hash
from app.services.density import (
    FOOD_DATABASE,
    calculate_macros_from_weight,
    fetch_usda_per_100g,
    get_food_reference,
)
from app.services.job_store import create_job, get_job, get_job_with_mesh_format, update_job_stage
from app.services.meal_log import add_calibration_feedback, get_calibration_stats
from app.services.storage import ephemeral_job_dir, stream_upload_to_file

router = APIRouter(prefix="/api/v1/scan", tags=["Pipeline C — Whole Foods & 3DGS"])
calibration_router = APIRouter(prefix="/api/v1/calibration", tags=["Closed-Loop Calibration"])


@router.get("/foods")
async def list_supported_foods() -> list[dict]:
    """Return known whole foods with reference densities for quick selection on mobile."""
    return [
        {
            "key": key,
            "label": ref.label,
            "density_g_per_cm3": ref.density_g_per_cm3,
            "default_serving_g": ref.default_serving_g,
            "kcal_per_100g": ref.kcal_per_100g,
        }
        for key, ref in FOOD_DATABASE.items()
    ]


@router.get("/search", response_model=FoodSearchResult)
async def search_food_nutrition(
    q: str = Query(..., min_length=1, max_length=80, description="Food name to look up"),
    live: bool = Query(default=True, description="Query live USDA FoodData Central when available"),
) -> FoodSearchResult:
    """Look up per-100g macros + reference density using cached USDA FoodData Central + local fallback."""
    with trace_stage("usda_search"):
        ref = get_food_reference(q)
        usda = await fetch_usda_per_100g(q) if (live and not settings.dry_run_mode) else None
        per_100g, source = calculate_macros_from_weight(q, weight_g=100.0, usda_override=usda)
        return FoodSearchResult(
            query=q,
            label=ref.label,
            density_g_per_cm3=ref.density_g_per_cm3,
            default_serving_g=ref.default_serving_g,
            per_100g=per_100g,
            source=source,
        )


@router.post("/fast", response_model=ScanJob)
async def scan_fast_photo(
    image: UploadFile = File(...),
    food_hint: Optional[str] = Form(default=None),
    weight_override_g: Optional[float] = Form(default=None),
    x_gemini_key: Optional[str] = Header(default=None, alias="X-Gemini-Key"),
) -> ScanJob:
    """Fast Mode: Streaming upload -> exact SHA-256 retry cache -> Vision AI / cached ONNX."""
    job_id = uuid.uuid4().hex[:12]
    trace_id = get_trace_id()
    spans: list[TraceSpan] = []
    job = create_job(job_id, mode=ScanMode.FAST, dry_run=settings.dry_run_mode, trace_id=trace_id)

    ext = Path(image.filename or "photo.jpg").suffix or ".jpg"
    with ephemeral_job_dir(job_id) as run_dir:
        image_path = run_dir / f"input{ext}"
        _size, digest = await stream_upload_to_file(image, image_path)

        # Exact SHA-256 retry cache (no perceptual hashing — never reuses across different portions)
        if not settings.dry_run_mode and not food_hint and not weight_override_g:
            cached = cache_get_scan_hash(digest, "fast")
            if cached is not None:
                cached_est = NutritionEstimate.model_validate(cached)
                updated = update_job_stage(
                    job_id,
                    status=JobStatus.COMPLETED,
                    stage=PipelineStage.DONE,
                    progress_pct=100,
                    result=cached_est,
                    spans=spans,
                )
                return updated or job

        update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.NUTRITION_LOOKUP, progress_pct=50)
        try:
            with trace_stage("fast_mode_inference", job_id=job_id, trace_id=trace_id, spans_out=spans):
                estimate = await run_fast_mode(
                    image_path=image_path,
                    food_hint=food_hint,
                    weight_override_g=weight_override_g,
                    dry_run=settings.dry_run_mode,
                    gemini_api_key=x_gemini_key,
                    job_id=job_id,
                    trace_id=trace_id,
                    spans_out=spans,
                )
        except RuntimeError as exc:
            update_job_stage(
                job_id,
                status=JobStatus.FAILED,
                stage=PipelineStage.DONE,
                progress_pct=100,
                error=str(exc),
                spans=spans,
            )
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if not settings.dry_run_mode and not food_hint and not weight_override_g:
            cache_set_scan_hash(digest, "fast", estimate.model_dump())

    updated = update_job_stage(
        job_id,
        status=JobStatus.COMPLETED,
        stage=PipelineStage.DONE,
        progress_pct=100,
        result=estimate,
        spans=spans,
    )
    return updated or job


@router.post("/3dgs", response_model=ScanJob)
async def scan_3dgs_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    food_label: Optional[str] = Form(default=None),
    reference_cm: float = Form(default=5.0),
    plate_diameter_cm: Optional[float] = Form(default=None),
    container_type: str = Form(default="plate"),
    engine: Optional[str] = Form(default=None),
    x_gemini_key: Optional[str] = Header(default=None, alias="X-Gemini-Key"),
) -> ScanJob:
    """High-Accuracy Mode: streaming upload -> ephemeral Engine A TSDF (or visual gsplat) pipeline."""
    job_id = uuid.uuid4().hex[:12]
    trace_id = get_trace_id()
    job = create_job(job_id, mode=ScanMode.THREE_DGS, dry_run=settings.dry_run_mode, trace_id=trace_id)

    scratch_root = settings.scratch_dir if settings.scratch_dir is not None else settings.runs_dir
    run_dir = scratch_root / f".tmp_upload_{job_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(video.filename or "orbit.mp4").suffix or ".mp4"
    video_path = run_dir / f"orbit{ext}"
    await stream_upload_to_file(video, video_path)

    background_tasks.add_task(
        run_3dgs_pipeline_job,
        job_id=job_id,
        video_path=video_path,
        food_label=food_label,
        reference_cm=reference_cm,
        trace_id=trace_id,
        gemini_api_key=x_gemini_key,
        plate_diameter_cm=plate_diameter_cm,
        container_type=container_type,
        engine=engine,
    )
    return job


@router.post("/3dgs/frames", response_model=ScanJob)
async def scan_3dgs_frames(
    background_tasks: BackgroundTasks,
    frames: list[UploadFile] = File(...),
    food_label: Optional[str] = Form(default=None),
    reference_cm: float = Form(default=5.0),
    plate_diameter_cm: Optional[float] = Form(default=None),
    container_type: str = Form(default="plate"),
    engine: Optional[str] = Form(default=None),
    x_gemini_key: Optional[str] = Header(default=None, alias="X-Gemini-Key"),
) -> ScanJob:
    """Fast Keyframe Upload Mode (SPD-03): accepts pre-extracted keyframes and skips Stage 1 decode."""
    if len(frames) < 4:
        raise HTTPException(status_code=400, detail="At least 4 keyframes are required for 3D reconstruction.")
    job_id = uuid.uuid4().hex[:12]
    trace_id = get_trace_id()
    job = create_job(job_id, mode=ScanMode.THREE_DGS, dry_run=settings.dry_run_mode, trace_id=trace_id)

    scratch_root = settings.scratch_dir if settings.scratch_dir is not None else settings.runs_dir
    frames_dir = scratch_root / f".tmp_frames_{job_id}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for idx, up in enumerate(frames[: settings.max_frames], start=1):
        dst = frames_dir / f"frame_{idx:04d}.jpg"
        await stream_upload_to_file(up, dst)

    dummy_video = frames_dir / "orbit.mp4"
    background_tasks.add_task(
        run_3dgs_pipeline_job,
        job_id=job_id,
        video_path=dummy_video,
        food_label=food_label,
        reference_cm=reference_cm,
        trace_id=trace_id,
        gemini_api_key=x_gemini_key,
        plate_diameter_cm=plate_diameter_cm,
        container_type=container_type,
        engine=engine,
        pre_extracted_frames_dir=frames_dir,
    )
    return job


@router.get("/{job_id}", response_model=ScanJob)
async def get_scan_job(
    job_id: str,
    mesh_format: str = Query(default="json", pattern="^(json|bin)$", description="Opt-in binary mesh (`bin`)"),
) -> ScanJob:
    """Poll job progress and final nutrition/volume estimate (supports `?mesh_format=bin`)."""
    job = get_job_with_mesh_format(job_id, mesh_format=mesh_format)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Scan job '{job_id}' not found.")
    return job


@router.get("/{job_id}/events")
async def stream_scan_job_events(
    job_id: str,
    mesh_format: str = Query(default="json", pattern="^(json|bin)$"),
):
    """Optional SSE stream for real-time job progress updates."""
    if get_job(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Scan job '{job_id}' not found.")

    async def event_gen():
        last_key = ""
        for _ in range(120):
            job = get_job_with_mesh_format(job_id, mesh_format=mesh_format)
            if job is None:
                break
            key = f"{job.status.value}:{job.stage.value}:{job.progress_pct}"
            if key != last_key:
                last_key = key
                yield f"data: {job.model_dump_json()}\n\n"
            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@calibration_router.post("", response_model=CalibrationFeedbackEntry, status_code=201)
async def submit_calibration_feedback(payload: CalibrationFeedbackCreate) -> CalibrationFeedbackEntry:
    """Persist kitchen-scale actual weight/length feedback for closed-loop accuracy monitoring."""
    return add_calibration_feedback(payload)


@calibration_router.get("/stats", response_model=CalibrationStats)
async def read_calibration_stats() -> CalibrationStats:
    """Return aggregate MAPE and signed bias grouped by scale calibration method."""
    return get_calibration_stats()
