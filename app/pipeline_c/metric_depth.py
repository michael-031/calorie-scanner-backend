"""Zero-card metric scale recovery for Pipeline C (Stage 2).

Recovers `cm_per_colmap_unit` directly from video frames + COLMAP sparse geometry without
requiring a printed ArUco marker:
1. Primary: Monocular Metric Depth AI (`depth-anything/Depth-Anything-V2-Metric-Hypersim-Small`
   via HuggingFace `transformers` on Colab GPU), focal-length adjusted to COLMAP `fx` and
   aligned via trimmed median against foreground COLMAP 3D point depths.
2. Fallback: Tabletop camera-distance prior (~32 cm typical phone-to-plate orbit distance)
   computed from foreground COLMAP camera-space Z depths so scale never blows up 10x.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Callable, Optional

from app.pipeline_c.colmap_io import CameraIntrinsics, CameraPose

# Hypersim indoor metric depth training canonical focal ratio (~60 deg horizontal FOV)
HYPERSIM_CANONICAL_FOCAL_RATIO = 0.866
DEFAULT_TABLETOP_CAMERA_DIST_CM = 32.0
METRIC_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Hypersim-Small-hf"


def collect_foreground_colmap_depths(
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    points_xyz: list[list[float]],
    *,
    max_keyframes: int = 4,
    roi_margin: float = 0.18,
) -> dict[str, list[tuple[float, float, float]]]:
    """Project sparse 3D points into up to `max_keyframes` and keep central foreground (u, v, z_colmap)."""
    if not poses or not points_xyz:
        return {}

    pose_items = sorted(poses.items())
    step = max(1, len(pose_items) // max_keyframes)
    selected = pose_items[::step][:max_keyframes]

    pt_step = max(1, len(points_xyz) // 2500)
    sampled_pts = points_xyz[::pt_step]

    per_frame: dict[str, list[tuple[float, float, float]]] = {}
    for img_name, pose in selected:
        cam = cameras.get(pose.camera_id)
        if cam is None:
            continue
        R = pose.rotation_matrix()
        tx, ty, tz = pose.t
        u_min, u_max = cam.width * roi_margin, cam.width * (1.0 - roi_margin)
        v_min, v_max = cam.height * roi_margin, cam.height * (1.0 - roi_margin)

        obs: list[tuple[float, float, float]] = []
        for x, y, z in sampled_pts:
            zc = R[2][0] * x + R[2][1] * y + R[2][2] * z + tz
            if zc <= 0.05:
                continue
            xc = R[0][0] * x + R[0][1] * y + R[0][2] * z + tx
            yc = R[1][0] * x + R[1][1] * y + R[1][2] * z + ty
            u = cam.fx * (xc / zc) + cam.cx
            v = cam.fy * (yc / zc) + cam.cy
            if u_min <= u <= u_max and v_min <= v <= v_max:
                obs.append((u, v, zc))

        if len(obs) >= 6:
            # Keep closest 70% in Z to reject background counters/walls sneaking into center ROI
            obs.sort(key=lambda item: item[2])
            keep_n = max(6, int(len(obs) * 0.70))
            per_frame[img_name] = obs[:keep_n]

    return per_frame


def trimmed_median(values: list[float], trim_fraction: float = 0.25) -> float:
    """Compute interquartile / trimmed median for robust outlier-resistant scale alignment."""
    valid = sorted(v for v in values if math.isfinite(v) and v > 1e-6)
    if not valid:
        raise ValueError("No valid positive ratios for trimmed median.")
    n = len(valid)
    lo = int(n * trim_fraction)
    hi = max(lo + 1, n - lo)
    core = valid[lo:hi]
    return float(statistics.median(core))


def align_colmap_to_metric_depth_maps(
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    foreground_obs: dict[str, list[tuple[float, float, float]]],
    depth_predictor_cm_fn: Callable[[str, float, float, CameraIntrinsics], Optional[float]],
) -> Optional[dict]:
    """Align COLMAP depths `zc` to predicted metric depths `depth_cm(u, v)` across keyframes."""
    ratios: list[float] = []
    frames_used = 0

    for img_name, obs_list in foreground_obs.items():
        pose = poses.get(img_name)
        cam = cameras.get(pose.camera_id) if pose else None
        if cam is None:
            continue
        frame_ratios = 0
        for u, v, zc in obs_list:
            pred_cm = depth_predictor_cm_fn(img_name, u, v, cam)
            if pred_cm is not None and 8.0 <= pred_cm <= 180.0 and zc > 1e-4:
                ratios.append(pred_cm / zc)
                frame_ratios += 1
        if frame_ratios > 0:
            frames_used += 1

    if len(ratios) < 8:
        return None

    cm_per_unit = trimmed_median(ratios, trim_fraction=0.25)
    return {
        "method": "metric_depth_ai",
        "model": METRIC_DEPTH_MODEL_ID,
        "views_used": frames_used,
        "samples_aligned": len(ratios),
        "cm_per_colmap_unit": round(cm_per_unit, 6),
    }


def estimate_scale_with_depth_anything(
    images_dir: Path,
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    foreground_obs: dict[str, list[tuple[float, float, float]]],
) -> Optional[dict]:
    """Run Depth Anything V2 Metric Indoor on selected keyframes and align COLMAP scale."""
    if not foreground_obs:
        return None

    try:
        import gc
        import numpy as np
        from PIL import Image
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # type: ignore
    except ImportError:
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        processor = AutoImageProcessor.from_pretrained(METRIC_DEPTH_MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(METRIC_DEPTH_MODEL_ID).to(device)
        model.eval()
    except Exception:
        return None

    depth_maps_m: dict[str, tuple[object, int, int]] = {}
    try:
        with torch.no_grad():
            for img_name in foreground_obs:
                img_path = images_dir / img_name
                if not img_path.exists():
                    continue
                pil_img = Image.open(img_path).convert("RGB")
                w, h = pil_img.size
                inputs = processor(images=pil_img, return_tensors="pt").to(device)
                outputs = model(**inputs)
                if hasattr(processor, "post_process_depth_estimation"):
                    post = processor.post_process_depth_estimation(
                        outputs, target_sizes=[(h, w)]
                    )
                    depth_tensor = post[0]["predicted_depth"]
                else:
                    depth_tensor = torch.nn.functional.interpolate(
                        outputs.predicted_depth.unsqueeze(1),
                        size=(h, w),
                        mode="bicubic",
                        align_corners=False,
                    ).squeeze(1)[0]
                depth_np = depth_tensor.detach().cpu().numpy().astype(np.float32)
                depth_maps_m[img_name] = (depth_np, w, h)
    finally:
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not depth_maps_m:
        return None

    def lookup_depth_cm(img_name: str, u: float, v: float, cam: CameraIntrinsics) -> Optional[float]:
        entry = depth_maps_m.get(img_name)
        if entry is None:
            return None
        depth_np, w, h = entry
        px = max(0, min(w - 1, int(round(u * (w / float(cam.width))))))
        py = max(0, min(h - 1, int(round(v * (h / float(cam.height))))))
        d_meters = float(depth_np[py, px])
        if not math.isfinite(d_meters) or d_meters <= 0.05:
            return None
        # Focal-length adjustment from Hypersim canonical FOV to COLMAP recovered camera fx
        f_canon = HYPERSIM_CANONICAL_FOCAL_RATIO * max(cam.width, cam.height)
        focal_scale = max(0.55, min(1.75, cam.fx / max(f_canon, 1.0)))
        return d_meters * 100.0 * focal_scale

    return align_colmap_to_metric_depth_maps(cameras, poses, foreground_obs, lookup_depth_cm)


def estimate_scale_from_camera_distance_prior(
    foreground_obs: dict[str, list[tuple[float, float, float]]],
    assumed_distance_cm: float = DEFAULT_TABLETOP_CAMERA_DIST_CM,
) -> Optional[dict]:
    """Normalize arbitrary COLMAP units using median foreground camera-to-food depth (~32 cm)."""
    all_zc = [zc for obs in foreground_obs.values() for (_, _, zc) in obs if zc > 0.05]
    if len(all_zc) < 6:
        return None
    median_zc = trimmed_median(all_zc, trim_fraction=0.2)
    cm_per_unit = assumed_distance_cm / median_zc
    return {
        "method": "camera_distance_prior",
        "views_used": len(foreground_obs),
        "median_colmap_depth": round(median_zc, 4),
        "assumed_distance_cm": assumed_distance_cm,
        "cm_per_colmap_unit": round(cm_per_unit, 6),
    }


def recover_zero_card_metric_scale(
    images_dir: Path,
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    points_xyz: list[list[float]],
) -> dict:
    """Recover metric scale without any ArUco card: Metric Depth AI -> Camera Distance Prior."""
    fg_obs = collect_foreground_colmap_depths(cameras, poses, points_xyz)

    depth_ai_scale = estimate_scale_with_depth_anything(images_dir, cameras, poses, fg_obs)
    if depth_ai_scale is not None:
        return depth_ai_scale

    prior_scale = estimate_scale_from_camera_distance_prior(fg_obs)
    if prior_scale is not None:
        return prior_scale

    return {
        "method": "fallback_uncalibrated",
        "views_used": 0,
        "cm_per_colmap_unit": 10.0,
        "warning": "Insufficient foreground points for automatic metric depth alignment.",
    }
