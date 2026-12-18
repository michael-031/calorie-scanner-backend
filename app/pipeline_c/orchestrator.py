"""Pipeline C Orchestrator — subprocess-isolated stages with traces, logs, and metrics."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Optional

from app.config import settings
from app.observability.tracing import get_trace_id, trace_stage
from app.schemas import (
    DigitalTwinPreview,
    DimensionsCm,
    JobStatus,
    NutritionEstimate,
    PipelineStage,
    TraceSpan,
)
from app.services.density import (
    calculate_macros_from_weight,
    fetch_usda_per_100g,
    get_food_reference,
)
from app.services.job_store import update_job_stage


def _generate_dry_run_twin_points(volume_cm3: float) -> tuple[DimensionsCm, list[list[float]]]:
    """Generate a realistic ellipsoid 3D preview point cloud for dry-run testing."""
    # Sphere-equivalent radius scaled to an elongated food shape (1.4 : 1.0 : 0.72)
    r = max((volume_cm3 * 3.0 / (4.0 * math.pi)) ** (1.0 / 3.0), 1.5)
    rx, ry, rz = r * 1.35, r * 0.75, r * 0.95
    dims = DimensionsCm(
        length_cm=round(rx * 2.0, 1),
        width_cm=round(rz * 2.0, 1),
        height_cm=round(ry * 2.0, 1),
    )
    pts: list[list[float]] = []
    for i in range(12):
        phi = math.pi * (i + 0.5) / 12.0
        for j in range(18):
            theta = 2.0 * math.pi * j / 18.0
            x = rx * math.sin(phi) * math.cos(theta)
            y = ry * math.cos(phi)
            z = rz * math.sin(phi) * math.sin(theta)
            t = (y + ry) / max(2.0 * ry, 0.1)
            pts.append([round(x, 2), round(y, 2), round(z, 2), int(34 + 210 * t), int(197 + 45 * t), int(94 - 50 * t)])
    return dims, pts


def _run_module_subprocess(module: str, args: list[str]) -> None:
    cmd = [sys.executable, "-m", module, *args]
    res = subprocess.run(
        cmd,
        cwd=str(settings.base_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "Unknown subprocess error").strip()
        raise RuntimeError(f"{module} failed (exit {res.returncode}): {err[-600:]}")


async def run_3dgs_pipeline_job(
    job_id: str,
    video_path: Path,
    food_label: str = "apple",
    reference_cm: float = 5.0,
    dry_run: Optional[bool] = None,
    trace_id: Optional[str] = None,
) -> NutritionEstimate:
    use_dry_run = settings.dry_run_mode if dry_run is None else dry_run
    tid = trace_id or get_trace_id()
    spans: list[TraceSpan] = []

    run_dir = settings.runs_dir / job_id
    frames_dir = run_dir / "frames"
    colmap_dir = run_dir / "colmap"
    ply_path = run_dir / "splat.ply"
    volume_json = run_dir / "volume.json"

    try:
        # Stage 1: Frame extraction (30 frames @ 720p max)
        update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.EXTRACT_FRAMES, progress_pct=15, spans=spans)
        with trace_stage("extract_frames", job_id=job_id, trace_id=tid, spans_out=spans):
            if use_dry_run:
                await asyncio.sleep(0.05)
            else:
                await asyncio.to_thread(
                    _run_module_subprocess,
                    "app.pipeline_c.stage1_frames",
                    [
                        "--video",
                        str(video_path),
                        "--out-dir",
                        str(frames_dir),
                        "--max-frames",
                        str(settings.max_frames),
                        "--max-height",
                        str(settings.max_frame_height),
                    ],
                )

        # Stage 2: COLMAP sparse pose + reference scale recovery
        update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.COLMAP_POSES, progress_pct=40, spans=spans)
        with trace_stage("colmap_poses", job_id=job_id, trace_id=tid, spans_out=spans):
            if use_dry_run:
                await asyncio.sleep(0.05)
            else:
                await asyncio.to_thread(
                    _run_module_subprocess,
                    "app.pipeline_c.stage2_poses",
                    [
                        "--images-dir",
                        str(frames_dir),
                        "--work-dir",
                        str(colmap_dir),
                        "--max-features",
                        str(settings.colmap_max_features),
                        "--reference-cm",
                        str(reference_cm),
                    ],
                )

        # Stage 3: Lightweight gsplat 3DGS reconstruction (6 GB VRAM cap)
        update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.TRAIN_GSPLAT, progress_pct=70, spans=spans)
        with trace_stage("train_gsplat", job_id=job_id, trace_id=tid, spans_out=spans):
            if use_dry_run:
                await asyncio.sleep(0.05)
            else:
                await asyncio.to_thread(
                    _run_module_subprocess,
                    "app.pipeline_c.stage3_gsplat",
                    [
                        "--images-dir",
                        str(frames_dir),
                        "--colmap-dir",
                        str(colmap_dir),
                        "--out-ply",
                        str(ply_path),
                        "--iterations",
                        str(settings.gsplat_iterations),
                        "--max-gaussians",
                        str(settings.max_gaussians),
                    ],
                )

        # Stage 4: 3D Segmentation & Volume estimation (cm^3)
        update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.SEGMENT_AND_VOLUME, progress_pct=88, spans=spans)
        ref = get_food_reference(food_label)
        scale_calibrated = False
        preview_points: list[list[float]] = []
        with trace_stage("segment_and_volume", job_id=job_id, trace_id=tid, spans_out=spans):
            if use_dry_run:
                await asyncio.sleep(0.05)
                volume_cm3 = round(ref.default_serving_g / ref.density_g_per_cm3, 1)
                dimensions_cm, preview_points = _generate_dry_run_twin_points(volume_cm3)
                note = (
                    "Dry-run mode active — simulated 3DGS digital twin using local reference density. "
                    "Set DRY_RUN_MODE=false on Colab Pro for live 3DGS."
                )
            else:
                await asyncio.to_thread(
                    _run_module_subprocess,
                    "app.pipeline_c.stage4_volume",
                    [
                        "--ply",
                        str(ply_path),
                        "--scale-json",
                        str(colmap_dir / "scale.json"),
                        "--out-json",
                        str(volume_json),
                    ],
                )
                vol_data = json.loads(volume_json.read_text(encoding="utf-8"))
                volume_cm3 = float(vol_data["volume_cm3"])
                raw_dims = vol_data.get("dimensions_cm") or {"length_cm": 0.0, "width_cm": 0.0, "height_cm": 0.0}
                dimensions_cm = DimensionsCm(**raw_dims)
                preview_points = vol_data.get("preview_points") or []
                scale_file = colmap_dir / "scale.json"
                scale_method = "unknown"
                if scale_file.exists():
                    scale_method = json.loads(scale_file.read_text(encoding="utf-8")).get("method", "unknown")
                scale_calibrated = scale_method == "aruco_triangulation"
                if scale_calibrated:
                    note = f"3DGS reconstructed ({settings.max_frames} frames @ {settings.max_frame_height}p, ArUco calibrated {reference_cm} cm)."
                else:
                    note = (
                        "Uncalibrated scale (ArUco marker not detected in video) — place the 5 cm ArUco card "
                        "flat next to your plate for accurate cm³ and gram measurements."
                    )

        # Stage 5: Density x Volume -> Weight (g) -> USDA Calories
        update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.NUTRITION_LOOKUP, progress_pct=95, spans=spans)
        with trace_stage("nutrition_lookup", job_id=job_id, trace_id=tid, spans_out=spans):
            estimated_weight_g = round(volume_cm3 * ref.density_g_per_cm3, 1)
            usda = None if use_dry_run else await fetch_usda_per_100g(ref.label)
            macros, source = calculate_macros_from_weight(ref.label, estimated_weight_g, usda_override=usda)

        digital_twin = DigitalTwinPreview(
            dimensions_cm=dimensions_cm,
            volume_cm3=round(volume_cm3, 1),
            estimated_weight_g=estimated_weight_g,
            scale_calibrated=scale_calibrated,
            point_count=len(preview_points),
            points=preview_points,
        )
        estimate = NutritionEstimate(
            food_label=ref.label,
            confidence=0.91 if not use_dry_run else 0.85,
            volume_cm3=round(volume_cm3, 1),
            dimensions_cm=dimensions_cm,
            density_g_per_cm3=ref.density_g_per_cm3,
            estimated_weight_g=estimated_weight_g,
            macros=macros,
            source=source,
            notes=note,
            digital_twin=digital_twin,
        )
        update_job_stage(
            job_id,
            status=JobStatus.COMPLETED,
            stage=PipelineStage.DONE,
            progress_pct=100,
            result=estimate,
            spans=spans,
        )
        return estimate

    except Exception as exc:
        update_job_stage(
            job_id,
            status=JobStatus.FAILED,
            stage=PipelineStage.DONE,
            progress_pct=100,
            error=str(exc),
            spans=spans,
        )
        raise
