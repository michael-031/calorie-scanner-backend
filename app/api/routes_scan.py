"""Pipeline C REST endpoints (Fast Mode photo scan + 3DGS orbit video scan)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, Header, HTTPException, Query, UploadFile

from app.config import settings
from app.observability.tracing import get_trace_id, trace_stage
from app.pipeline_c.fast_mode import run_fast_mode
from app.pipeline_c.orchestrator import run_3dgs_pipeline_job
from app.schemas import (
    FoodSearchResult,
    JobStatus,
    PipelineStage,
    ScanJob,
    ScanMode,
    TraceSpan,
)
from app.services.density import (
    FOOD_DATABASE,
    calculate_macros_from_weight,
    fetch_usda_per_100g,
    get_food_reference,
)
from app.services.job_store import create_job, get_job, update_job_stage

router = APIRouter(prefix="/api/v1/scan", tags=["Pipeline C — Whole Foods & 3DGS"])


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
    """Look up per-100g macros + reference density using USDA FoodData Central with local fallback."""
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
    """Fast Mode: Single photo -> food detection + standard serving / weight override calories."""
    job_id = uuid.uuid4().hex[:12]
    trace_id = get_trace_id()
    spans: list[TraceSpan] = []
    job = create_job(job_id, mode=ScanMode.FAST, dry_run=settings.dry_run_mode, trace_id=trace_id)

    run_dir = settings.runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(image.filename or "photo.jpg").suffix or ".jpg"
    image_path = run_dir / f"input{ext}"
    image_path.write_bytes(await image.read())

    update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.NUTRITION_LOOKUP, progress_pct=50)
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
    x_gemini_key: Optional[str] = Header(default=None, alias="X-Gemini-Key"),
) -> ScanJob:
    """High-Accuracy Mode: 3-5s orbit video -> async subprocess-isolated 3DGS volume pipeline."""
    job_id = uuid.uuid4().hex[:12]
    trace_id = get_trace_id()
    job = create_job(job_id, mode=ScanMode.THREE_DGS, dry_run=settings.dry_run_mode, trace_id=trace_id)

    run_dir = settings.runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(video.filename or "orbit.mp4").suffix or ".mp4"
    video_path = run_dir / f"orbit{ext}"
    video_path.write_bytes(await video.read())

    background_tasks.add_task(
        run_3dgs_pipeline_job,
        job_id=job_id,
        video_path=video_path,
        food_label=food_label,
        reference_cm=reference_cm,
        trace_id=trace_id,
        gemini_api_key=x_gemini_key,
    )
    return job


@router.get("/{job_id}", response_model=ScanJob)
async def get_scan_job(job_id: str) -> ScanJob:
    """Poll job progress and final nutrition/volume estimate."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Scan job '{job_id}' not found.")
    return job
