"""Pipeline C REST endpoints: streaming uploads, exact SHA-256 retry cache, bin mesh, SSE & calibration."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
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


_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{12,32}$")


def _scratch_root() -> Path:
    root = settings.scratch_dir if settings.scratch_dir is not None else settings.runs_dir
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_staged_upload(upload_id: str) -> tuple[Path, Path, dict]:
    """Validate and locate a previously staged upload directory and media file."""
    cleaned = (upload_id or "").strip().lower()
    if not _UPLOAD_ID_RE.match(cleaned):
        raise HTTPException(status_code=400, detail="Invalid upload_id format.")
    stage_dir = _scratch_root() / f".tmp_stage_{cleaned}"
    meta_path = stage_dir / "meta.json"
    if not meta_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Staged upload expired or not found. Please re-select your file.",
        )
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        media_file = str(meta.get("media_file", ""))
    except Exception as exc:
        raise HTTPException(status_code=404, detail="Staged upload metadata unreadable.") from exc
    media_path = (stage_dir / media_file).resolve()
    if not media_file or media_path.parent != stage_dir.resolve() or not media_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Staged upload expired or not found. Please re-select your file.",
        )
    return stage_dir, media_path, meta


@router.post("/upload")
async def stage_media_upload(file: UploadFile = File(...)) -> dict:
    """Stage an uploaded photo/video immediately on drop so the UI confirms real server receipt."""
    upload_id = uuid.uuid4().hex[:16]
    stage_dir = _scratch_root() / f".tmp_stage_{upload_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    raw_name = Path(file.filename or "media.bin").name
    ext = Path(raw_name).suffix[:10] or ".bin"
    if not re.match(r"^\.[A-Za-z0-9]+$", ext):
        ext = ".bin"
    media_path = stage_dir / f"media{ext}"

    try:
        size, digest = await stream_upload_to_file(file, media_path)
        meta = {
            "filename": raw_name,
            "media_file": media_path.name,
            "size_bytes": size,
            "sha256": digest,
        }
        (stage_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return {
        "upload_id": upload_id,
        "filename": raw_name,
        "size_bytes": size,
        "sha256": digest,
    }


@router.delete("/upload/{upload_id}")
async def delete_staged_upload(upload_id: str) -> dict:
    """Remove an abandoned staged upload directory."""
    cleaned = (upload_id or "").strip().lower()
    if not _UPLOAD_ID_RE.match(cleaned):
        raise HTTPException(status_code=400, detail="Invalid upload_id format.")
    stage_dir = _scratch_root() / f".tmp_stage_{cleaned}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    return {"deleted": True}


@router.post("/fast", response_model=ScanJob)
async def scan_fast_photo(
    image: Optional[UploadFile] = File(default=None),
    upload_id: Optional[str] = Form(default=None),
    food_hint: Optional[str] = Form(default=None),
    weight_override_g: Optional[float] = Form(default=None),
    x_gemini_key: Optional[str] = Header(default=None, alias="X-Gemini-Key"),
) -> ScanJob:
    """Fast Mode: Streaming upload (or staged upload_id) -> exact SHA-256 retry cache -> Vision AI."""
    if image is None and not (upload_id or "").strip():
        raise HTTPException(status_code=400, detail="Provide either 'image' file or 'upload_id'.")

    job_id = uuid.uuid4().hex[:12]
    trace_id = get_trace_id()
    spans: list[TraceSpan] = []

    stage_dir: Optional[Path] = None
    staged_path: Optional[Path] = None
    staged_digest = ""
    if image is None and upload_id:
        stage_dir, staged_path, meta = _resolve_staged_upload(upload_id)
        staged_digest = str(meta.get("sha256", ""))

    job = create_job(job_id, mode=ScanMode.FAST, dry_run=settings.dry_run_mode, trace_id=trace_id)

    with ephemeral_job_dir(job_id) as run_dir:
        try:
            if image is not None:
                ext = Path(image.filename or "photo.jpg").suffix or ".jpg"
                image_path = run_dir / f"input{ext}"
                _size, digest = await stream_upload_to_file(image, image_path)
            else:
                assert staged_path is not None
                image_path = run_dir / f"input{staged_path.suffix or '.jpg'}"
                shutil.move(str(staged_path), str(image_path))
                digest = staged_digest
        finally:
            if stage_dir is not None:
                shutil.rmtree(stage_dir, ignore_errors=True)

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
    video: Optional[UploadFile] = File(default=None),
    upload_id: Optional[str] = Form(default=None),
    food_label: Optional[str] = Form(default=None),
    reference_cm: float = Form(default=5.0),
    plate_diameter_cm: Optional[float] = Form(default=None),
    container_type: str = Form(default="plate"),
    engine: Optional[str] = Form(default=None),
    x_gemini_key: Optional[str] = Header(default=None, alias="X-Gemini-Key"),
) -> ScanJob:
    """High-Accuracy Mode: streaming upload (or staged upload_id) -> ephemeral Engine A TSDF pipeline."""
    if video is None and not (upload_id or "").strip():
        raise HTTPException(status_code=400, detail="Provide either 'video' file or 'upload_id'.")

    stage_dir: Optional[Path] = None
    staged_path: Optional[Path] = None
    if video is None and upload_id:
        stage_dir, staged_path, _meta = _resolve_staged_upload(upload_id)

    job_id = uuid.uuid4().hex[:12]
    trace_id = get_trace_id()
    job = create_job(job_id, mode=ScanMode.THREE_DGS, dry_run=settings.dry_run_mode, trace_id=trace_id)

    scratch_root = settings.scratch_dir if settings.scratch_dir is not None else settings.runs_dir
    run_dir = scratch_root / f".tmp_upload_{job_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        if video is not None:
            ext = Path(video.filename or "orbit.mp4").suffix or ".mp4"
            video_path = run_dir / f"orbit{ext}"
            await stream_upload_to_file(video, video_path)
        else:
            assert staged_path is not None
            video_path = run_dir / f"orbit{staged_path.suffix or '.mp4'}"
            shutil.move(str(staged_path), str(video_path))
    finally:
        if stage_dir is not None:
            shutil.rmtree(stage_dir, ignore_errors=True)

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
