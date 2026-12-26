"""Pipeline C Orchestrator — Parallel DAG, Engine A TSDF, 3-Tier Scale & Ephemeral Cleanup."""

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
from app.pipeline_c.worker import maybe_evict_models
from app.schemas import (
    DigitalTwinPreview,
    DimensionsCm,
    FoodItemEstimate,
    JobStatus,
    MacroBreakdown,
    NutritionEstimate,
    PipelineStage,
    TraceSpan,
    TwinMesh,
)
from app.services.density import (
    calculate_macros_from_weight,
    fetch_usda_per_100g,
    get_food_reference,
    get_food_reference_match,
)
from app.services.gemini_vision import GeminiFoodPrediction, analyze_food_with_gemini
from app.services.job_store import update_job_stage
from app.services.nutrition_validation import validate_atwater
from app.services.storage import ephemeral_job_dir, save_eval_sample

_CALIBRATED_METHODS = frozenset({
    "aruco_triangulation",
    "id1_card",
    "plate_box_anchor",
    "plate_rim_anchor",
    "metric_depth_ai",
    "plate_depth_fusion",
})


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
    for j in range(segs):
        jn = (j + 1) % segs
        faces.append([0, 1 + jn, 1 + j])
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


def _compute_multi_item_density(gemini_pred: GeminiFoodPrediction) -> float:
    """Compute volume-weighted composite density (g/cm^3) across all detected food items."""
    total_w = 0.0
    total_v = 0.0
    for item in gemini_pred.items:
        iref, iscore, isingle = get_food_reference_match(item.food_label)
        idens = (
            iref.density_g_per_cm3
            if (isingle or iscore >= 0.95)
            else (item.density_g_per_cm3 or iref.density_g_per_cm3)
        )
        idens = max(0.15, min(1.6, float(idens)))
        iw = max(float(item.estimated_weight_g), 1.0)
        total_w += iw
        total_v += iw / idens
    if total_v > 0:
        return round(total_w / total_v, 3)
    return round(gemini_pred.density_g_per_cm3 or 0.85, 3)


def _ground_3d_multi_items(
    gemini_pred: GeminiFoodPrediction,
    total_volume_cm3: float,
    active_engine: str,
) -> tuple[list[FoodItemEstimate], float, MacroBreakdown, str]:
    """Allocate 3D-measured volume across all detected items and ground each item's macros."""
    item_specs: list[tuple] = []
    total_vlm_vol = 0.0
    for item in gemini_pred.items:
        iref, iscore, isingle = get_food_reference_match(item.food_label)
        use_usda = isingle or iscore >= 0.95
        idens = (
            iref.density_g_per_cm3
            if use_usda
            else (item.density_g_per_cm3 or iref.density_g_per_cm3)
        )
        idens = max(0.15, min(1.6, float(idens)))
        vlm_w = max(float(item.estimated_weight_g), 1.0)
        vlm_v = vlm_w / idens
        total_vlm_vol += vlm_v
        item_specs.append((item, iref, use_usda, idens, vlm_w, vlm_v))

    grounded_items: list[FoodItemEstimate] = []
    tot_w = tot_cal = tot_p = tot_c = tot_f = tot_fib = 0.0
    for item, iref, use_usda, idens, vlm_w, vlm_v in item_specs:
        vol_share = (vlm_v / total_vlm_vol) if total_vlm_vol > 0 else (1.0 / max(len(item_specs), 1))
        item_vol = round(max(total_volume_cm3 * vol_share, 1.0), 1)
        item_w = round(max(item_vol * idens, 1.0), 1)
        if use_usda:
            imacros, isrc = calculate_macros_from_weight(iref.label, item_w)
        else:
            item_scale = item_w / vlm_w
            imacros = MacroBreakdown(
                calories_kcal=round(item.calories_kcal * item_scale, 1),
                protein_g=round(item.protein_g * item_scale, 1),
                carbs_g=round(item.carbs_g * item_scale, 1),
                fat_g=round(item.fat_g * item_scale, 1),
                fiber_g=round(item.fiber_g * item_scale, 1),
            )
            isrc = f"Gemini Vision ({settings.gemini_model})"

        tot_w += item_w
        tot_cal += imacros.calories_kcal
        tot_p += imacros.protein_g
        tot_c += imacros.carbs_g
        tot_f += imacros.fat_g
        tot_fib += imacros.fiber_g

        grounded_items.append(
            FoodItemEstimate(
                food_label=item.food_label,
                estimated_weight_g=item_w,
                volume_cm3=item_vol,
                density_g_per_cm3=round(idens, 3),
                macros=imacros,
                state=item.state,
                container_type=item.container_type,
                source=isrc,
                confidence=item.confidence,
            )
        )

    total_macros = MacroBreakdown(
        calories_kcal=round(tot_cal, 1),
        protein_g=round(tot_p, 1),
        carbs_g=round(tot_c, 1),
        fat_g=round(tot_f, 1),
        fiber_g=round(tot_fib, 1),
    )
    source = f"3D ({active_engine}) + Gemini Vision ({settings.gemini_model}) · Multi-Item Grounded"
    return grounded_items, round(tot_w, 1), total_macros, source


def apply_gemini_sanity_guard(
    volume_cm3: float,
    scale_method: str,
    gemini_pred: Optional[GeminiFoodPrediction],
    effective_density: float,
) -> tuple[float, bool, str, Optional[str]]:
    """Enforce non-overwrite 3-tier metric scale hierarchy (fixes circular Gemini overwrite bug).

    Returns: `(final_volume_cm3, scale_calibrated, effective_scale_method, sanity_warning)`.
    Calibrated Tier 1 & Tier 2 3D geometry is NEVER silently overwritten by Gemini's 2D guess.
    """
    if scale_method in _CALIBRATED_METHODS:
        warning: Optional[str] = None
        if gemini_pred is not None and volume_cm3 > 0 and effective_density > 0:
            vlm_vol = max(gemini_pred.estimated_weight_g / effective_density, 5.0)
            ratio = volume_cm3 / vlm_vol
            if ratio > 2.2 or ratio < 0.45:
                warning = (
                    f"Scale sanity warning: 3D volume ({volume_cm3:.1f} cm³) differs from "
                    f"visual VLM estimate ({vlm_vol:.1f} cm³) by {ratio:.2f}×. Please verify portion."
                )
        return volume_cm3, True, scale_method, warning

    # Only when 3D scale is genuinely uncalibrated (no ArUco, card, plate, or depth AI):
    if gemini_pred is not None and effective_density > 0:
        target_vol = max(gemini_pred.estimated_weight_g / effective_density, 5.0)
        return round(target_vol, 1), False, "gemini_visual_fallback", (
            "No metric scale anchor available; volume anchored to visual VLM prior."
        )

    return volume_cm3, False, scale_method, None


_GPU_SEMAPHORE = asyncio.Semaphore(1)


def _build_gemini_preview_estimate(pred: GeminiFoodPrediction) -> NutritionEstimate:
    """Build an immediate (~1.2s TTFR) preview estimate while 3D geometry finishes (SPD-06)."""
    from app.schemas import FoodItemEstimate, MacroBreakdown

    items_out: Optional[list[FoodItemEstimate]] = None
    if pred.items:
        items_out = [
            FoodItemEstimate(
                food_label=it.food_label,
                estimated_weight_g=it.estimated_weight_g,
                density_g_per_cm3=it.density_g_per_cm3,
                macros=MacroBreakdown(
                    calories_kcal=it.calories_kcal,
                    protein_g=it.protein_g,
                    carbs_g=it.carbs_g,
                    fat_g=it.fat_g,
                    fiber_g=it.fiber_g,
                ),
                state=it.state,
                container_type=it.container_type,
                source=f"Gemini Vision Preview ({settings.gemini_model})",
                confidence=it.confidence,
            )
            for it in pred.items
        ]
    return NutritionEstimate(
        food_label=pred.food_label,
        confidence=pred.confidence,
        volume_cm3=None,
        density_g_per_cm3=pred.density_g_per_cm3,
        estimated_weight_g=pred.estimated_weight_g,
        macros=MacroBreakdown(
            calories_kcal=pred.calories_kcal,
            protein_g=pred.protein_g,
            carbs_g=pred.carbs_g,
            fat_g=pred.fat_g,
            fiber_g=pred.fiber_g,
        ),
        source=f"Gemini Vision Preview ({settings.gemini_model}) · Refining in 3D…",
        notes=pred.reasoning or "Initial visual estimate — refining exact weight and 3D model.",
        items=items_out,
        container_type=pred.container_type,
    )


def _select_3d_engine(requested: Optional[str]) -> str:
    choice = (requested or settings.default_3d_engine or "auto").strip().lower()
    if choice in ("tsdf", "gsplat", "hybrid"):
        return choice
    # Auto defaults to Engine A (Apache-2.0 DAv2-Small + Open3D TSDF) when Open3D+transformers available
    try:
        import open3d  # type: ignore  # noqa: F401
        import transformers  # type: ignore  # noqa: F401
        return "tsdf"
    except ImportError:
        return "gsplat"


def _has_tsdf_deps() -> bool:
    try:
        import open3d  # type: ignore  # noqa: F401
        import transformers  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def _has_gsplat_cuda() -> bool:
    try:
        import gsplat  # type: ignore  # noqa: F401
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


async def run_3dgs_pipeline_job(
    job_id: str,
    video_path: Path,
    food_label: Optional[str] = None,
    reference_cm: float = 5.0,
    dry_run: Optional[bool] = None,
    trace_id: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    plate_diameter_cm: Optional[float] = None,
    container_type: str = "plate",
    engine: Optional[str] = None,
    pre_extracted_frames_dir: Optional[Path] = None,
) -> NutritionEstimate:
    use_dry_run = settings.dry_run_mode if dry_run is None else dry_run
    use_inprocess = settings.pipeline_exec_mode.strip().lower() != "subprocess"
    tid = trace_id or get_trace_id()
    spans: list[TraceSpan] = []

    with ephemeral_job_dir(job_id) as run_dir:
        frames_dir = pre_extracted_frames_dir if pre_extracted_frames_dir is not None else (run_dir / "frames")
        colmap_dir = run_dir / "colmap"
        cloud_path = run_dir / "cloud.npz"
        ply_fallback = run_dir / "splat.ply"
        volume_json = run_dir / "volume.json"

        try:
            # Stage 1: Frame extraction (skipped when client uploaded pre-extracted keyframes)
            update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.EXTRACT_FRAMES, progress_pct=15, spans=spans)
            with trace_stage("extract_frames", job_id=job_id, trace_id=tid, spans_out=spans):
                if use_dry_run or pre_extracted_frames_dir is not None:
                    await asyncio.sleep(0.005)
                elif use_inprocess:
                    from app.pipeline_c.stage1_frames import extract_frames

                    await asyncio.to_thread(
                        extract_frames,
                        video_path,
                        frames_dir,
                        settings.max_frames,
                        settings.max_frame_height,
                    )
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

            # Stage 2 + Stage 1b in PARALLEL: SfM poses + 3-tier scale || Gemini Vision food ID
            update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.COLMAP_POSES, progress_pct=40, spans=spans)
            gemini_pred: Optional[GeminiFoodPrediction] = None
            effective_gemini_key = settings.gemini_api_key.strip() or (gemini_api_key or "").strip()

            async def _run_gemini_task() -> Optional[GeminiFoodPrediction]:
                if use_dry_run or not effective_gemini_key:
                    return None
                extracted = sorted(frames_dir.glob("frame_*.jpg"))
                if not extracted:
                    return None
                # Use the middle extracted sharp frame (full plate centered, avoids cropped aiming frame 0)
                ref_frame = extracted[len(extracted) // 2]
                try:
                    with trace_stage("gemini_video_food_id", job_id=job_id, trace_id=tid, spans_out=spans):
                        pred = await analyze_food_with_gemini(
                            ref_frame,
                            food_hint=food_label,
                            api_key=effective_gemini_key,
                        )
                    # Publish immediate progressive preview (~1.2s TTFR) while 3D stages continue
                    try:
                        preview = _build_gemini_preview_estimate(pred)
                        update_job_stage(
                            job_id,
                            status=JobStatus.RUNNING,
                            stage=PipelineStage.COLMAP_POSES,
                            progress_pct=45,
                            partial_result=preview,
                            spans=spans,
                        )
                    except Exception:
                        pass
                    return pred
                except Exception:
                    return None

            async def _run_stage2_task() -> None:
                with trace_stage("colmap_poses", job_id=job_id, trace_id=tid, spans_out=spans):
                    if use_dry_run:
                        await asyncio.sleep(0.01)
                    elif use_inprocess:
                        from app.pipeline_c.stage2_poses import run_colmap_sparse

                        async with _GPU_SEMAPHORE:
                            await asyncio.to_thread(
                                run_colmap_sparse,
                                frames_dir,
                                colmap_dir,
                                max_features=settings.colmap_max_features,
                                reference_cm=reference_cm,
                                plate_diameter_cm=plate_diameter_cm,
                                sfm_max_frames=settings.sfm_max_frames,
                            )
                    else:
                        s2_args = [
                            "--images-dir",
                            str(frames_dir),
                            "--work-dir",
                            str(colmap_dir),
                            "--max-features",
                            str(settings.colmap_max_features),
                            "--reference-cm",
                            str(reference_cm),
                        ]
                        if plate_diameter_cm and plate_diameter_cm > 5.0:
                            s2_args.extend(["--plate-diameter-cm", str(plate_diameter_cm)])
                        await asyncio.to_thread(
                            _run_module_subprocess,
                            "app.pipeline_c.stage2_poses",
                            s2_args,
                        )

            _, gemini_pred = await asyncio.gather(_run_stage2_task(), _run_gemini_task())

            # Refine scale with Gemini's 2D plate_box_2d via exact pinhole projection BEFORE Stage 3/4
            eff_plate_diameter_cm = (
                plate_diameter_cm
                if (plate_diameter_cm and plate_diameter_cm > 5.0)
                else (
                    gemini_pred.plate_diameter_cm
                    if (gemini_pred is not None and gemini_pred.plate_diameter_cm)
                    else (25.0 if (gemini_pred is not None and gemini_pred.plate_box_2d) else None)
                )
            )
            if (
                not use_dry_run
                and eff_plate_diameter_cm
                and eff_plate_diameter_cm > 5.0
                and gemini_pred is not None
                and gemini_pred.plate_box_2d
            ):
                scale_path = colmap_dir / "scale.json"
                txt_dir = colmap_dir / "sparse_txt"
                if scale_path.exists() and (txt_dir / "points3D.txt").exists():
                    try:
                        cur_scale = json.loads(scale_path.read_text(encoding="utf-8"))
                        if cur_scale.get("method") not in ("aruco_triangulation", "id1_card"):
                            from app.pipeline_c.colmap_io import parse_cameras_txt, parse_images_txt
                            from app.pipeline_c.stage2_poses import estimate_scale_from_2d_plate_box
                            from app.pipeline_c.stage3_gsplat import load_sparse_points_txt

                            cameras = parse_cameras_txt(txt_dir / "cameras.txt")
                            poses = parse_images_txt(txt_dir / "images.txt")
                            pts_xyz, _ = load_sparse_points_txt(txt_dir / "points3D.txt")
                            extracted = sorted(frames_dir.glob("frame_*.jpg"))
                            ideal_ref_name = (
                                extracted[len(extracted) // 2].name
                                if extracted
                                else (sorted(poses.keys())[len(poses) // 2] if poses else "")
                            )
                            pose_names_sorted = sorted(poses.keys())
                            if ideal_ref_name in poses:
                                ref_name = ideal_ref_name
                            elif ideal_ref_name and pose_names_sorted:
                                all_names = [p.name for p in extracted]
                                target_idx = all_names.index(ideal_ref_name) if ideal_ref_name in all_names else len(all_names) // 2
                                def _pose_dist(pn: str) -> int:
                                    return abs(all_names.index(pn) - target_idx) if pn in all_names else 9999
                                ref_name = min(pose_names_sorted, key=_pose_dist)
                            else:
                                ref_name = pose_names_sorted[0] if pose_names_sorted else ""
                            refined = (
                                estimate_scale_from_2d_plate_box(
                                    cameras,
                                    poses,
                                    pts_xyz,
                                    ref_name,
                                    gemini_pred.plate_box_2d,
                                    eff_plate_diameter_cm,
                                )
                                if ref_name
                                else None
                            )
                            if refined is not None:
                                refined["prev_method"] = cur_scale.get("method")
                                refined["prev_cm_per_colmap_unit"] = cur_scale.get("cm_per_colmap_unit")
                                scale_path.write_text(json.dumps(refined, indent=2), encoding="utf-8")
                    except Exception:
                        pass

            resolved_label = (
                gemini_pred.food_label
                if gemini_pred is not None
                else ((food_label or "").strip() or "mixed meal")
            )
            eff_container = (
                gemini_pred.container_type
                if (gemini_pred is not None and gemini_pred.container_type and container_type == "plate")
                else container_type
            )

            # Stage 3: Engine A (TSDF, default), Hybrid (TSDF warm-start -> 3DGS), or Engine B (gsplat)
            update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.TRAIN_GSPLAT, progress_pct=70, spans=spans)
            active_engine = _select_3d_engine(engine)
            stage3_out = cloud_path
            tsdf_seed_path = run_dir / "tsdf_seed.npz"
            extracted_s3 = sorted(frames_dir.glob("frame_*.jpg"))
            ref_s3_name = extracted_s3[len(extracted_s3) // 2].name if extracted_s3 else None
            s3_food_box = gemini_pred.food_box_2d if gemini_pred is not None else None
            s3_plate_box = gemini_pred.plate_box_2d if gemini_pred is not None else None
            with trace_stage("train_gsplat", job_id=job_id, trace_id=tid, spans_out=spans):
                if use_dry_run:
                    await asyncio.sleep(0.01)
                elif active_engine == "tsdf":
                    tsdf_kf = min(20, max(12, settings.sfm_max_frames))
                    if use_inprocess:
                        from app.pipeline_c.tsdf_engine import run_tsdf_reconstruction

                        async with _GPU_SEMAPHORE:
                            await asyncio.to_thread(
                                run_tsdf_reconstruction,
                                frames_dir,
                                colmap_dir,
                                cloud_path,
                                colmap_dir / "scale.json",
                                max_keyframes=tsdf_kf,
                                food_box_2d=s3_food_box,
                                plate_box_2d=s3_plate_box,
                                ref_image_name=ref_s3_name,
                            )
                    else:
                        await asyncio.to_thread(
                            _run_module_subprocess,
                            "app.pipeline_c.tsdf_engine",
                            [
                                "--images-dir",
                                str(frames_dir),
                                "--colmap-dir",
                                str(colmap_dir),
                                "--scale-json",
                                str(colmap_dir / "scale.json"),
                                "--out-npz",
                                str(cloud_path),
                                "--max-keyframes",
                                str(tsdf_kf),
                            ],
                        )
                elif active_engine == "hybrid":
                    tsdf_kf = min(20, max(12, settings.sfm_max_frames))
                    if use_inprocess:
                        from app.pipeline_c.food_mask import try_grounded_sam2_multiview_masks
                        from app.pipeline_c.tsdf_engine import run_tsdf_reconstruction

                        s3_food_masks = None
                        s3_plate_masks = None
                        async with _GPU_SEMAPHORE:
                            gsam_s3 = await asyncio.to_thread(
                                try_grounded_sam2_multiview_masks,
                                frames_dir,
                                colmap_dir,
                                food_box_2d=s3_food_box,
                                plate_box_2d=s3_plate_box,
                                food_hints=[resolved_label] if resolved_label else None,
                                ref_image_name=ref_s3_name,
                            )
                            if gsam_s3 is not None:
                                s3_food_masks, s3_plate_masks, _ = gsam_s3
                            await asyncio.to_thread(
                                run_tsdf_reconstruction,
                                frames_dir,
                                colmap_dir,
                                tsdf_seed_path,
                                colmap_dir / "scale.json",
                                max_keyframes=tsdf_kf,
                                food_box_2d=s3_food_box,
                                plate_box_2d=s3_plate_box,
                                ref_image_name=ref_s3_name,
                                food_masks_by_image=s3_food_masks,
                                plate_masks_by_image=s3_plate_masks,
                            )
                        if _has_gsplat_cuda():
                            from app.pipeline_c.stage3_gsplat import run_gsplat_reconstruction

                            async with _GPU_SEMAPHORE:
                                await asyncio.to_thread(
                                    run_gsplat_reconstruction,
                                    frames_dir,
                                    colmap_dir,
                                    cloud_path,
                                    iterations=settings.gsplat_iterations,
                                    max_gaussians=settings.max_gaussians,
                                    init_cloud_path=tsdf_seed_path,
                                    use_depth_supervision=True,
                                    food_masks_by_image=s3_food_masks,
                                )
                            # Use the dense TSDF surface cloud for Stage 4 volume & Digital Twin mesh
                            # so sparse MCMC Gaussian centers never under-count cm^3 or drop mesh faces
                            stage3_out = tsdf_seed_path
                        else:
                            stage3_out = tsdf_seed_path
                            active_engine = "tsdf"
                    else:
                        await asyncio.to_thread(
                            _run_module_subprocess,
                            "app.pipeline_c.tsdf_engine",
                            [
                                "--images-dir",
                                str(frames_dir),
                                "--colmap-dir",
                                str(colmap_dir),
                                "--scale-json",
                                str(colmap_dir / "scale.json"),
                                "--out-npz",
                                str(tsdf_seed_path),
                                "--max-keyframes",
                                str(tsdf_kf),
                            ],
                        )
                        if _has_gsplat_cuda():
                            await asyncio.to_thread(
                                _run_module_subprocess,
                                "app.pipeline_c.stage3_gsplat",
                                [
                                    "--images-dir",
                                    str(frames_dir),
                                    "--colmap-dir",
                                    str(colmap_dir),
                                    "--out-ply",
                                    str(cloud_path),
                                    "--init-cloud",
                                    str(tsdf_seed_path),
                                    "--iterations",
                                    str(settings.gsplat_iterations),
                                    "--max-gaussians",
                                    str(settings.max_gaussians),
                                ],
                            )
                            stage3_out = tsdf_seed_path
                        else:
                            stage3_out = tsdf_seed_path
                            active_engine = "tsdf"
                else:
                    init_cloud: Optional[Path] = None
                    if settings.gsplat_warm_start_tsdf and _has_tsdf_deps():
                        tsdf_kf = min(20, max(12, settings.sfm_max_frames))
                        try:
                            if use_inprocess:
                                from app.pipeline_c.tsdf_engine import run_tsdf_reconstruction

                                async with _GPU_SEMAPHORE:
                                    await asyncio.to_thread(
                                        run_tsdf_reconstruction,
                                        frames_dir,
                                        colmap_dir,
                                        tsdf_seed_path,
                                        colmap_dir / "scale.json",
                                        max_keyframes=tsdf_kf,
                                    )
                            else:
                                await asyncio.to_thread(
                                    _run_module_subprocess,
                                    "app.pipeline_c.tsdf_engine",
                                    [
                                        "--images-dir",
                                        str(frames_dir),
                                        "--colmap-dir",
                                        str(colmap_dir),
                                        "--scale-json",
                                        str(colmap_dir / "scale.json"),
                                        "--out-npz",
                                        str(tsdf_seed_path),
                                        "--max-keyframes",
                                        str(tsdf_kf),
                                    ],
                                )
                            if tsdf_seed_path.exists():
                                init_cloud = tsdf_seed_path
                        except Exception:
                            init_cloud = None

                    if use_inprocess:
                        from app.pipeline_c.stage3_gsplat import run_gsplat_reconstruction

                        async with _GPU_SEMAPHORE:
                            await asyncio.to_thread(
                                run_gsplat_reconstruction,
                                frames_dir,
                                colmap_dir,
                                cloud_path,
                                iterations=settings.gsplat_iterations,
                                max_gaussians=settings.max_gaussians,
                                init_cloud_path=init_cloud,
                                use_depth_supervision=True,
                            )
                    else:
                        s3_args = [
                            "--images-dir",
                            str(frames_dir),
                            "--colmap-dir",
                            str(colmap_dir),
                            "--out-ply",
                            str(cloud_path),
                            "--iterations",
                            str(settings.gsplat_iterations),
                            "--max-gaussians",
                            str(settings.max_gaussians),
                        ]
                        if init_cloud is not None:
                            s3_args.extend(["--init-cloud", str(init_cloud)])
                        await asyncio.to_thread(
                            _run_module_subprocess,
                            "app.pipeline_c.stage3_gsplat",
                            s3_args,
                        )
                    stage3_out = cloud_path
                maybe_evict_models()

            # Stage 4: Vectorized Multi-Cluster 3D Segmentation & Volume estimation (cm^3)
            update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.SEGMENT_AND_VOLUME, progress_pct=88, spans=spans)
            has_multi_items = bool(gemini_pred is not None and len(gemini_pred.items) > 1)
            ref, match_score, is_confident_single = get_food_reference_match(resolved_label)
            known_whole_food = (not has_multi_items) and (is_confident_single or match_score >= 0.95)
            if has_multi_items and gemini_pred is not None:
                effective_density = _compute_multi_item_density(gemini_pred)
            elif known_whole_food:
                effective_density = ref.density_g_per_cm3
            elif gemini_pred is not None and gemini_pred.density_g_per_cm3:
                effective_density = gemini_pred.density_g_per_cm3
            else:
                effective_density = ref.density_g_per_cm3
            scale_calibrated = False
            scale_method = "dry_run" if use_dry_run else "uncalibrated"
            preview_points: list[list[float]] = []
            twin_mesh: Optional[TwinMesh] = None
            splat_bin: Optional[str] = None
            splat_count = 0
            texture_b64: Optional[str] = None
            texture_bounds: Optional[list[float]] = None
            low_conf_container = eff_container == "bowl"

            with trace_stage("segment_and_volume", job_id=job_id, trace_id=tid, spans_out=spans):
                if use_dry_run:
                    await asyncio.sleep(0.01)
                    volume_cm3 = round(ref.default_serving_g / effective_density, 1)
                    if eff_container == "bowl":
                        volume_cm3 = round(volume_cm3 * 0.78, 1)
                    dimensions_cm, preview_points, twin_mesh = _generate_dry_run_twin_points(volume_cm3)
                    note = (
                        "Dry-run mode active — simulated 3D digital twin using local reference density. "
                        "Set DRY_RUN_MODE=false on Colab Pro / GPU host for live reconstruction."
                    )
                else:
                    extracted_s4 = sorted(frames_dir.glob("frame_*.jpg"))
                    ref_s4_name = extracted_s4[len(extracted_s4) // 2].name if extracted_s4 else None
                    gsplat_splat_src = (
                        cloud_path
                        if (active_engine in ("hybrid", "gsplat") and cloud_path.exists())
                        else None
                    )
                    s4_food_hints: list[str] = []
                    if gemini_pred is not None and gemini_pred.items:
                        s4_food_hints = [it.label for it in gemini_pred.items if getattr(it, "label", None)]
                    elif resolved_label:
                        s4_food_hints = [resolved_label]
                    if use_inprocess:
                        from app.pipeline_c.stage4_volume import estimate_volume_cm3

                        async with _GPU_SEMAPHORE:
                            vol_data = await asyncio.to_thread(
                                estimate_volume_cm3,
                                stage3_out,
                                colmap_dir / "scale.json",
                                volume_json,
                                images_dir=frames_dir,
                                colmap_dir=colmap_dir,
                                food_box_2d=gemini_pred.food_box_2d if gemini_pred is not None else None,
                                plate_box_2d=gemini_pred.plate_box_2d if gemini_pred is not None else None,
                                food_hints=s4_food_hints or None,
                                ref_image_name=ref_s4_name,
                                gsplat_npz_path=gsplat_splat_src,
                                container_type=eff_container,
                            )
                    else:
                        stage4_args = [
                            "--ply",
                            str(stage3_out),
                            "--scale-json",
                            str(colmap_dir / "scale.json"),
                            "--out-json",
                            str(volume_json),
                            "--images-dir",
                            str(frames_dir),
                            "--colmap-dir",
                            str(colmap_dir),
                            "--container-type",
                            eff_container,
                        ]
                        if gsplat_splat_src is not None:
                            stage4_args.extend(["--gsplat-npz", str(gsplat_splat_src)])
                        if ref_s4_name:
                            stage4_args.extend(["--ref-image-name", ref_s4_name])
                        if gemini_pred is not None and gemini_pred.plate_box_2d:
                            plate_box_path = run_dir / "plate_box.json"
                            plate_box_path.write_text(
                                json.dumps({"plate_box_2d": gemini_pred.plate_box_2d}),
                                encoding="utf-8",
                            )
                            stage4_args.extend(["--plate-box-json", str(plate_box_path)])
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
                    low_conf_container = bool(vol_data.get("low_confidence_container", eff_container == "bowl"))
                    raw_dims = vol_data.get("dimensions_cm") or {"length_cm": 0.0, "width_cm": 0.0, "height_cm": 0.0}
                    dimensions_cm = DimensionsCm(**raw_dims)
                    preview_points = vol_data.get("preview_points") or []
                    raw_mesh = vol_data.get("mesh") or {"vertices": [], "faces": []}
                    twin_mesh = TwinMesh(
                        vertices=raw_mesh.get("vertices") or [],
                        faces=raw_mesh.get("faces") or [],
                    )
                    splat_bin = vol_data.get("splat_bin")
                    splat_count = int(vol_data.get("splat_count") or 0)
                    texture_b64 = vol_data.get("texture_b64")
                    texture_bounds = vol_data.get("texture_bounds")
                    scale_file = colmap_dir / "scale.json"
                    if scale_file.exists():
                        scale_method = json.loads(scale_file.read_text(encoding="utf-8")).get("method", "uncalibrated")

                    if gemini_pred is None and not (food_label or "").strip() and _looks_like_white_rice_rgb(preview_points):
                        resolved_label = "cooked rice"
                        ref = get_food_reference(resolved_label)
                        known_whole_food = True
                        effective_density = ref.density_g_per_cm3

                    # Non-overwrite 3-tier scale guard (Gemini NEVER overwrites calibrated 3D volume!)
                    orig_vol = volume_cm3
                    volume_cm3, scale_calibrated, scale_method, sanity_warning = apply_gemini_sanity_guard(
                        volume_cm3, scale_method, gemini_pred, effective_density
                    )
                    if orig_vol > 0 and volume_cm3 != orig_vol:
                        lin_scale = (volume_cm3 / orig_vol) ** (1.0 / 3.0)
                        dimensions_cm = DimensionsCm(
                            length_cm=round(dimensions_cm.length_cm * lin_scale, 1),
                            width_cm=round(dimensions_cm.width_cm * lin_scale, 1),
                            height_cm=round(dimensions_cm.height_cm * lin_scale, 1),
                        )

                    note_parts = [f"3D engine: {active_engine} ({scale_method})."]
                    if scale_method == "metric_depth_ai":
                        note_parts.append(
                            "Fallback scale (Metric Depth AI): include a 5 cm ArUco card or full plate rim for calibrated gram accuracy."
                        )
                    if sanity_warning:
                        note_parts.append(sanity_warning)
                    if low_conf_container:
                        note_parts.append("Bowl detected: select bowl-size preset for best accuracy.")
                    if gemini_pred is not None and gemini_pred.reasoning:
                        note_parts.append(gemini_pred.reasoning)
                    note = " ".join(note_parts)

            # Stage 5: Density x Volume -> Weight (g) -> Calories & Macros
            update_job_stage(job_id, status=JobStatus.RUNNING, stage=PipelineStage.NUTRITION_LOOKUP, progress_pct=95, spans=spans)
            grounded_items: Optional[list[FoodItemEstimate]] = None
            with trace_stage("nutrition_lookup", job_id=job_id, trace_id=tid, spans_out=spans):
                if gemini_pred is not None and len(gemini_pred.items) > 1:
                    grounded_items, estimated_weight_g, macros, source = _ground_3d_multi_items(
                        gemini_pred, volume_cm3, active_engine
                    )
                    display_label = gemini_pred.food_label
                    confidence = gemini_pred.confidence
                elif gemini_pred is not None and known_whole_food:
                    estimated_weight_g = round(volume_cm3 * effective_density, 1)
                    macros, _ = calculate_macros_from_weight(ref.label, estimated_weight_g)
                    source = f"3D ({active_engine}) + Gemini Vision · USDA Grounded"
                    display_label = ref.label
                    confidence = gemini_pred.confidence
                    if gemini_pred.items:
                        grounded_items = [
                            FoodItemEstimate(
                                food_label=ref.label,
                                estimated_weight_g=estimated_weight_g,
                                volume_cm3=round(volume_cm3, 1),
                                density_g_per_cm3=effective_density,
                                macros=macros,
                                state=gemini_pred.items[0].state,
                                container_type=gemini_pred.items[0].container_type or eff_container,
                                source=source,
                                confidence=confidence,
                            )
                        ]
                elif gemini_pred is not None:
                    estimated_weight_g = round(volume_cm3 * effective_density, 1)
                    usda_override = {
                        "calories": (gemini_pred.calories_kcal / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                        "protein": (gemini_pred.protein_g / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                        "carbs": (gemini_pred.carbs_g / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                        "fat": (gemini_pred.fat_g / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                        "fiber": (gemini_pred.fiber_g / max(gemini_pred.estimated_weight_g, 1.0)) * 100.0,
                    }
                    macros, _ = calculate_macros_from_weight(resolved_label, estimated_weight_g, usda_override=usda_override)
                    source = f"3D ({active_engine}) + Gemini Vision ({settings.gemini_model})"
                    display_label = gemini_pred.food_label
                    confidence = gemini_pred.confidence
                    if gemini_pred.items:
                        grounded_items = [
                            FoodItemEstimate(
                                food_label=gemini_pred.items[0].food_label,
                                estimated_weight_g=estimated_weight_g,
                                volume_cm3=round(volume_cm3, 1),
                                density_g_per_cm3=effective_density,
                                macros=macros,
                                state=gemini_pred.items[0].state,
                                container_type=gemini_pred.items[0].container_type or eff_container,
                                source=source,
                                confidence=confidence,
                            )
                        ]
                else:
                    estimated_weight_g = round(volume_cm3 * effective_density, 1)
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
                splat_bin=splat_bin,
                splat_count=splat_count,
                texture_b64=texture_b64,
                texture_bounds=texture_bounds,
            )
            atwater = validate_atwater(
                macros.calories_kcal,
                macros.protein_g,
                macros.carbs_g,
                macros.fat_g,
                macros.fiber_g,
                raw_text=display_label,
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
                items=grounded_items,
                atwater_warning=atwater.warning if not atwater.valid else None,
                container_type=eff_container,
                low_confidence_container=low_conf_container,
            )

            # Opt-in eval corpus sample (never stored when SAVE_EVAL_SAMPLES=false)
            extracted_frames = sorted(frames_dir.glob("frame_*.jpg")) if frames_dir.exists() else []
            save_eval_sample(
                job_id,
                metadata={
                    "food_label": display_label,
                    "volume_cm3": round(volume_cm3, 1),
                    "estimated_weight_g": estimated_weight_g,
                    "scale_method": scale_method,
                    "container_type": eff_container,
                },
                media_paths=extracted_frames[:4],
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
        finally:
            # Always delete temporary uploaded video files once pipeline finishes unless debug flag is enabled;
            # never delete caller-owned CLI videos outside `.tmp_*` scratch dirs (e.g. `data/sample_apple.mp4`).
            if not settings.keep_debug_artifacts and video_path.exists() and video_path.parent.name.startswith(".tmp_"):
                try:
                    video_path.unlink()
                except OSError:
                    pass
                # Clean empty temp upload parent dir
                try:
                    if video_path.parent != settings.runs_dir and not any(video_path.parent.iterdir()):
                        video_path.parent.rmdir()
                except OSError:
                    pass
            if (
                not settings.keep_debug_artifacts
                and pre_extracted_frames_dir is not None
                and pre_extracted_frames_dir.exists()
                and pre_extracted_frames_dir.name.startswith(".tmp_")
            ):
                import shutil

                shutil.rmtree(pre_extracted_frames_dir, ignore_errors=True)
