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
    TwinMesh,
)
from app.services.density import (
    _is_known_whole_food,
    calculate_macros_from_weight,
    fetch_usda_per_100g,
    get_food_reference,
)
from app.services.gemini_vision import GeminiFoodPrediction, analyze_food_with_gemini
from app.services.job_store import update_job_stage


def _generate_dry_run_twin_points(
    volume_cm3: float,
) -> tuple[DimensionsCm, list[list[float]], TwinMesh]:
    """Generate a solid, realistic dome/mound 3D mesh + point cloud for dry-run testing."""
    r = max((volume_cm3 * 3.0 / (2.0 * math.pi)) ** (1.0 / 3.0), 1.8)
    rx, ry, rz = r * 1.15, r * 0.72, r * 1.0
    dims = DimensionsCm(
        length_cm=round(rx * 2.0, 1),
        width_cm=round(rz * 2.0, 1),
        height_cm=round(ry, 1),
    )
    rings = 12
    segs = 22
    ch = ry / 2.0
    verts: list[list[float]] = [[0.0, round(ry - ch, 3), 0.0, 245, 238, 222]]
    for i in range(1, rings + 1):
        phi = (math.pi / 2.0) * (i / rings)
        for j in range(segs):
            theta = 2.0 * math.pi * j / segs
            x = rx * math.sin(phi) * math.cos(theta)
            y = ry * math.cos(phi) - ch
            z = rz * math.sin(phi) * math.sin(theta)
            shade = 0.78 + 0.22 * math.cos(phi)
            verts.append([
                round(x, 3),
                round(y, 3),
                round(z, 3),
                int(round(242 * shade)),
                int(round(234 * shade)),
                int(round(216 * shade)),
            ])

    faces: list[list[int]] = []
    # Top cap fan around apex vertex 0
    for j in range(segs):
        jn = (j + 1) % segs
        faces.append([0, 1 + jn, 1 + j])
    # Quad strips between rings
    for i in range(rings - 1):
        base0 = 1 + i * segs
        base1 = 1 + (i + 1) * segs
        for j in range(segs):
            jn = (j + 1) % segs
            v00, v01 = base0 + j, base0 + jn
            v10, v11 = base1 + j, base1 + jn
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    return dims, verts, TwinMesh(vertices=verts, faces=faces)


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


def _looks_like_white_rice_rgb(points: list[list[float]]) -> bool:
    """Detect bright neutral white/off-white food mounds (cooked white rice) when VLM is offline."""
    rgb_pts = [p for p in points if len(p) >= 6]
    if len(rgb_pts) < 12:
        return False
    n = len(rgb_pts)
    mr = sum(float(p[3]) for p in rgb_pts) / n
    mg = sum(float(p[4]) for p in rgb_pts) / n
    mb = sum(float(p[5]) for p in rgb_pts) / n
    spread = max(mr, mg, mb) - min(mr, mg, mb)
    return mr >= 165.0 and mg >= 165.0 and mb >= 145.0 and spread <= 38.0


async def run_3dgs_pipeline_job(
    job_id: str,
    video_path: Path,
    food_label: Optional[str] = None,
    reference_cm: float = 5.0,
    dry_run: Optional[bool] = None,
    trace_id: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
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

        # Stage 1b: Auto-identify the food in the video using Gemini Vision on the middle frame
        gemini_pred: Optional[GeminiFoodPrediction] = None
        effective_gemini_key = settings.gemini_api_key.strip() or (gemini_api_key or "").strip()
        if not use_dry_run and effective_gemini_key:
            extracted = sorted(frames_dir.glob("frame_*.jpg"))
            if extracted:
                mid_frame = extracted[len(extracted) // 2]
                try:
                    with trace_stage("gemini_video_food_id", job_id=job_id, trace_id=tid, spans_out=spans):
                        gemini_pred = await analyze_food_with_gemini(
                            mid_frame,
                            food_hint=food_label,
                            api_key=effective_gemini_key,
                        )
                except Exception:
                    gemini_pred = None

        resolved_label = (
            gemini_pred.food_label
            if gemini_pred is not None
            else ((food_label or "").strip() or "mixed meal")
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
        ref = get_food_reference(resolved_label)
        known_whole_food = _is_known_whole_food(resolved_label)
        effective_density = (
            ref.density_g_per_cm3
            if known_whole_food
            else (
                gemini_pred.density_g_per_cm3
                if (gemini_pred is not None and gemini_pred.density_g_per_cm3)
                else ref.density_g_per_cm3
            )
        )
        scale_calibrated = False
        scale_method = "dry_run" if use_dry_run else "uncalibrated"
        preview_points: list[list[float]] = []
        twin_mesh: Optional[TwinMesh] = None
        with trace_stage("segment_and_volume", job_id=job_id, trace_id=tid, spans_out=spans):
            if use_dry_run:
                await asyncio.sleep(0.05)
                volume_cm3 = round(ref.default_serving_g / effective_density, 1)
                dimensions_cm, preview_points, twin_mesh = _generate_dry_run_twin_points(volume_cm3)
                note = (
                    "Dry-run mode active — simulated 3DGS digital twin using local reference density. "
                    "Set DRY_RUN_MODE=false on Colab Pro for live 3DGS."
                )
            else:
                stage4_args = [
                    "--ply",
                    str(ply_path),
                    "--scale-json",
                    str(colmap_dir / "scale.json"),
                    "--out-json",
                    str(volume_json),
                    "--images-dir",
                    str(frames_dir),
                    "--colmap-dir",
                    str(colmap_dir),
                ]
                if gemini_pred is not None and gemini_pred.food_box_2d:
                    food_box_path = run_dir / "food_box.json"
                    food_box_path.write_text(
                        json.dumps({"food_box_2d": gemini_pred.food_box_2d}),
                        encoding="utf-8",
                    )
                    stage4_args.extend(["--food-box-json", str(food_box_path)])

                await asyncio.to_thread(
                    _run_module_subprocess,
                    "app.pipeline_c.stage4_volume",
                    stage4_args,
                )
                vol_data = json.loads(volume_json.read_text(encoding="utf-8"))
                volume_cm3 = float(vol_data["volume_cm3"])
                raw_dims = vol_data.get("dimensions_cm") or {"length_cm": 0.0, "width_cm": 0.0, "height_cm": 0.0}
                dimensions_cm = DimensionsCm(**raw_dims)
                preview_points = vol_data.get("preview_points") or []
                raw_mesh = vol_data.get("mesh") or {"vertices": [], "faces": []}
                twin_mesh = TwinMesh(
                    vertices=raw_mesh.get("vertices") or [],
                    faces=raw_mesh.get("faces") or [],
                )
                scale_file = colmap_dir / "scale.json"
                if scale_file.exists():
                    scale_method = json.loads(scale_file.read_text(encoding="utf-8")).get("method", "uncalibrated")

                # Offline white-rice RGB fallback if no Gemini key and no explicit label was passed
                if gemini_pred is None and not (food_label or "").strip() and _looks_like_white_rice_rgb(preview_points):
                    resolved_label = "cooked rice"
                    ref = get_food_reference(resolved_label)
                    known_whole_food = True
                    effective_density = ref.density_g_per_cm3

                def _rescale_twin_geometry(lin_scale: float) -> None:
                    nonlocal dimensions_cm, preview_points, twin_mesh
                    dimensions_cm = DimensionsCm(
                        length_cm=round(dimensions_cm.length_cm * lin_scale, 1),
                        width_cm=round(dimensions_cm.width_cm * lin_scale, 1),
                        height_cm=round(dimensions_cm.height_cm * lin_scale, 1),
                    )
                    preview_points = [
                        [round(p[0] * lin_scale, 2), round(p[1] * lin_scale, 2), round(p[2] * lin_scale, 2), p[3], p[4], p[5]]
                        for p in preview_points
                    ]
                    if twin_mesh is not None:
                        twin_mesh = TwinMesh(
                            vertices=[
                                [round(v[0] * lin_scale, 3), round(v[1] * lin_scale, 3), round(v[2] * lin_scale, 3), v[3], v[4], v[5]]
                                for v in twin_mesh.vertices
                            ],
                            faces=twin_mesh.faces,
                        )

                if scale_method == "aruco_triangulation":
                    scale_calibrated = True
                    note = f"3DGS reconstructed ({settings.max_frames} frames @ {settings.max_frame_height}p, ArUco calibrated {reference_cm} cm)."
                elif gemini_pred is not None and volume_cm3 > 0:
                    target_vol = max(gemini_pred.estimated_weight_g / effective_density, 5.0)
                    if scale_method == "metric_depth_ai":
                        ratio = volume_cm3 / target_vol
                        if 0.45 <= ratio <= 2.2:
                            # Agreeing Metric Depth + Gemini Vision: geometric log-fusion favoring 3DGS
                            fused_vol = (volume_cm3 ** 0.65) * (target_vol ** 0.35)
                        else:
                            # Metric depth outlier: clamp smoothly around Gemini visual portion prior
                            fused_vol = max(
                                0.55 * target_vol,
                                min(1.55 * target_vol, (volume_cm3 ** 0.25) * (target_vol ** 0.75)),
                            )
                        scale_method = "hybrid_depth_gemini"
                    else:
                        fused_vol = target_vol
                        scale_method = "gemini_visual_scale"

                    lin_scale = (fused_vol / volume_cm3) ** (1.0 / 3.0)
                    volume_cm3 = round(fused_vol, 1)
                    _rescale_twin_geometry(lin_scale)
                    scale_calibrated = True
                    note = (
                        f"Auto-scaled 3DGS digital twin via Hybrid Metric Depth + Gemini Vision "
                        f"({gemini_pred.reasoning})"
                        if gemini_pred.reasoning
                        else f"Auto-scaled 3DGS digital twin for '{resolved_label}' (zero reference card needed)."
                    )
                else:
                    # Pure zero-key geometric path (Metric Depth AI or Camera Distance Prior):
                    # enforce physical single-plate portion sanity bounds (<= 25 cm length, <= 650 cm^3)
                    scale_calibrated = scale_method == "metric_depth_ai"
                    if volume_cm3 > 650.0 or dimensions_cm.length_cm > 25.0:
                        vol_cap_scale = (450.0 / volume_cm3) ** (1.0 / 3.0) if volume_cm3 > 650.0 else 1.0
                        len_cap_scale = (18.0 / dimensions_cm.length_cm) if dimensions_cm.length_cm > 25.0 else 1.0
                        lin_scale = min(vol_cap_scale, len_cap_scale)
                        volume_cm3 = round(volume_cm3 * (lin_scale ** 3), 1)
                        _rescale_twin_geometry(lin_scale)
                        scale_method = f"{scale_method}_clamped"
                    note = (
                        f"Zero-card 3DGS ({scale_method}). Add GEMINI_API_KEY in Colab Secrets for "
                        f"automatic food identification & Hybrid Depth+AI portion fusion."
                    )

        # Stage 5: Density x Volume -> Weight (g) -> Calories & Macros
        update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.NUTRITION_LOOKUP, progress_pct=95, spans=spans)
        with trace_stage("nutrition_lookup", job_id=job_id, trace_id=tid, spans_out=spans):
            estimated_weight_g = round(volume_cm3 * effective_density, 1)
            if gemini_pred is not None and known_whole_food:
                # Use verified USDA density & macros per 100g for known staples (e.g. Cooked White Rice)
                macros, _ = calculate_macros_from_weight(ref.label, estimated_weight_g)
                source = f"3DGS + Gemini Vision ({settings.gemini_model}) · USDA Verified"
                display_label = ref.label
                confidence = gemini_pred.confidence
            elif gemini_pred is not None:
                usda_override = {
                    "calories": (gemini_pred.calories_kcal / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                    "protein": (gemini_pred.protein_g / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                    "carbs": (gemini_pred.carbs_g / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                    "fat": (gemini_pred.fat_g / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                    "fiber": (gemini_pred.fiber_g / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                }
                macros, _ = calculate_macros_from_weight(resolved_label, estimated_weight_g, usda_override=usda_override)
                source = f"3DGS + Gemini Vision ({settings.gemini_model})"
                display_label = gemini_pred.food_label
                confidence = gemini_pred.confidence
            else:
                usda = None if use_dry_run else await fetch_usda_per_100g(ref.label)
                macros, source = calculate_macros_from_weight(ref.label, estimated_weight_g, usda_override=usda)
                display_label = ref.label
                confidence = 0.91 if not use_dry_run else 0.85

        digital_twin = DigitalTwinPreview(
            dimensions_cm=dimensions_cm,
            volume_cm3=round(volume_cm3, 1),
            estimated_weight_g=estimated_weight_g,
            scale_calibrated=scale_calibrated,
            scale_method=scale_method,
            point_count=len(preview_points),
            points=preview_points,
            mesh=twin_mesh,
        )
        estimate = NutritionEstimate(
            food_label=display_label,
            confidence=confidence,
            volume_cm3=round(volume_cm3, 1),
            dimensions_cm=dimensions_cm,
            density_g_per_cm3=effective_density,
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
