"""Zero-card metric scale recovery & cached Apache-2.0 depth model (OPT-09 / OPT-10).

Recovers `cm_per_colmap_unit` directly from video frames + COLMAP sparse geometry without
requiring a printed ArUco marker:
1. Primary: Monocular Metric Depth AI (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`,
   **Apache-2.0** commercial-safe license). Cached in the warm worker process and lazily evicted
   only when free RAM drops below `settings.min_free_ram_gb`.
2. Fallback: Tabletop camera-distance prior (~32 cm typical phone-to-plate orbit distance).
"""

from __future__ import annotations

import gc
import math
import statistics
import threading
from pathlib import Path
from typing import Callable, Optional

from app.config import settings
from app.pipeline_c.colmap_io import CameraIntrinsics, CameraPose

# Hypersim indoor metric depth training canonical focal ratio (~60 deg horizontal FOV)
HYPERSIM_CANONICAL_FOCAL_RATIO = 0.866
DEFAULT_TABLETOP_CAMERA_DIST_CM = 32.0
METRIC_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"  # Apache-2.0
DA3_BASE_MODEL_ID = "depth-anything/DA3-BASE"                                     # Apache-2.0 (multi-view)
DA3_METRIC_LARGE_MODEL_ID = "depth-anything/DA3METRIC-LARGE"                      # Apache-2.0 (metric)

_MODEL_LOCK = threading.Lock()
_DEPTH_MODEL_CACHE: Optional[tuple[object, object, str]] = None
_DA3_MODEL_CACHE: Optional[tuple[object, str, str]] = None


def evict_depth_model() -> None:
    """Release cached Depth-Anything-V2 / Depth-Anything-3 models from RAM/VRAM."""
    global _DEPTH_MODEL_CACHE, _DA3_MODEL_CACHE
    with _MODEL_LOCK:
        _DEPTH_MODEL_CACHE = None
        _DA3_MODEL_CACHE = None
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _get_or_load_da3_model(variant: str = "da3_base"):
    """Load Apache-2.0 Depth Anything 3 (`DA3-BASE` or `DA3METRIC-LARGE`) if installed on GPU."""
    global _DA3_MODEL_CACHE
    model_id = DA3_METRIC_LARGE_MODEL_ID if variant == "da3_metric_large" else DA3_BASE_MODEL_ID
    if _DA3_MODEL_CACHE is not None and _DA3_MODEL_CACHE[2] == model_id:
        return _DA3_MODEL_CACHE
    with _MODEL_LOCK:
        if _DA3_MODEL_CACHE is not None and _DA3_MODEL_CACHE[2] == model_id:
            return _DA3_MODEL_CACHE
        import torch  # type: ignore
        from depth_anything_3.api import DepthAnything3  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_src = settings.depth_checkpoint_path.strip() if settings.depth_checkpoint_path else model_id
        model = DepthAnything3.from_pretrained(ckpt_src).to(device=device)
        model.eval()
        _DA3_MODEL_CACHE = (model, device, model_id)
        return _DA3_MODEL_CACHE


def _get_or_load_depth_model():
    global _DEPTH_MODEL_CACHE
    if _DEPTH_MODEL_CACHE is not None:
        return _DEPTH_MODEL_CACHE
    with _MODEL_LOCK:
        if _DEPTH_MODEL_CACHE is not None:
            return _DEPTH_MODEL_CACHE
        import torch  # type: ignore
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_src = (
            settings.depth_checkpoint_path.strip()
            if (settings.depth_checkpoint_path and Path(settings.depth_checkpoint_path).exists())
            else METRIC_DEPTH_MODEL_ID
        )
        processor = AutoImageProcessor.from_pretrained(METRIC_DEPTH_MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(ckpt_src).to(device)
        model.eval()
        _DEPTH_MODEL_CACHE = (processor, model, device)
        return _DEPTH_MODEL_CACHE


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
        "license": "Apache-2.0",
        "views_used": frames_used,
        "samples_aligned": len(ratios),
        "cm_per_colmap_unit": round(cm_per_unit, 6),
    }


def _try_predict_depth_maps_da3(
    images_dir: Path,
    image_names: list[str],
    variant: str = "da3_base",
) -> Optional[dict[str, tuple[object, int, int]]]:
    """Run Apache-2.0 Depth Anything 3 jointly across all keyframes for cross-view consistent depth."""
    try:
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return None
        model, _device, _mid = _get_or_load_da3_model(variant)
        valid_paths: list[tuple[str, str, int, int]] = []
        for name in image_names:
            p = images_dir / name
            if not p.exists():
                continue
            with Image.open(p) as im:
                w, h = im.size
            valid_paths.append((name, str(p), w, h))
        if not valid_paths:
            return None

        with torch.inference_mode():
            pred = model.inference([item[1] for item in valid_paths])
        depths = pred.depth  # (N, H_d, W_d)
        if hasattr(depths, "detach"):
            depths = depths.detach().float().cpu().numpy()
        depths = np.asarray(depths, dtype=np.float32)

        out: dict[str, tuple[object, int, int]] = {}
        for idx, (name, _p, w, h) in enumerate(valid_paths):
            d_raw = depths[idx]
            if d_raw.shape != (h, w):
                d_t = torch.from_numpy(d_raw)[None, None, :, :]
                d_res = torch.nn.functional.interpolate(
                    d_t, size=(h, w), mode="bicubic", align_corners=False
                )[0, 0].numpy().astype(np.float32)
            else:
                d_res = d_raw
            out[name] = (d_res, w, h)
        return out
    except Exception:
        return None


def predict_depth_maps_meters(
    images_dir: Path,
    image_names: list[str],
    *,
    batch_size: int = 8,
) -> dict[str, tuple[object, int, int]]:
    """Run Apache-2.0 multi-view DA3 (when available on GPU) or cached DAv2-Metric-Indoor-Small."""
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore
    import torch  # type: ignore

    backend = (settings.depth_model_backend or "auto").strip().lower()
    if backend in ("auto", "da3_base", "da3_metric_large"):
        da3_variant = "da3_metric_large" if backend == "da3_metric_large" else "da3_base"
        da3_out = _try_predict_depth_maps_da3(images_dir, image_names, variant=da3_variant)
        if da3_out:
            return da3_out

    processor, model, device = _get_or_load_depth_model()
    loaded: list[tuple[str, object, int, int]] = []
    for img_name in image_names:
        img_path = images_dir / img_name
        if not img_path.exists():
            continue
        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size
        loaded.append((img_name, pil_img, w, h))

    if not loaded:
        return {}

    depth_maps_m: dict[str, tuple[object, int, int]] = {}
    use_amp = device == "cuda"
    eff_bs = max(1, batch_size) if use_amp else 1

    with torch.inference_mode():
        for start in range(0, len(loaded), eff_bs):
            chunk = loaded[start : start + eff_bs]
            pil_batch = [item[1] for item in chunk]
            target_sizes = [(item[3], item[2]) for item in chunk]
            inputs = processor(images=pil_batch, return_tensors="pt").to(device)
            if use_amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    outputs = model(**inputs)
            else:
                outputs = model(**inputs)

            if hasattr(processor, "post_process_depth_estimation"):
                post = processor.post_process_depth_estimation(
                    outputs, target_sizes=target_sizes
                )
                for idx, (img_name, _pil, w, h) in enumerate(chunk):
                    depth_tensor = post[idx]["predicted_depth"]
                    depth_np = depth_tensor.detach().float().cpu().numpy().astype(np.float32)
                    depth_maps_m[img_name] = (depth_np, w, h)
            else:
                preds = outputs.predicted_depth
                for idx, (img_name, _pil, w, h) in enumerate(chunk):
                    depth_tensor = torch.nn.functional.interpolate(
                        preds[idx : idx + 1].unsqueeze(1).float(),
                        size=(h, w),
                        mode="bicubic",
                        align_corners=False,
                    ).squeeze(1)[0]
                    depth_np = depth_tensor.detach().cpu().numpy().astype(np.float32)
                    depth_maps_m[img_name] = (depth_np, w, h)
    return depth_maps_m


def estimate_scale_with_depth_anything(
    images_dir: Path,
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    foreground_obs: dict[str, list[tuple[float, float, float]]],
    *,
    exif_focal_px: Optional[float] = None,
) -> Optional[dict]:
    """Run cached Depth Anything V2 Metric Indoor Small on selected keyframes and align scale."""
    if not foreground_obs:
        return None

    try:
        depth_maps_m = predict_depth_maps_meters(images_dir, list(foreground_obs.keys()))
    except Exception:
        return None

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
        eff_fx = exif_focal_px if (exif_focal_px and exif_focal_px > 10.0) else cam.fx
        f_canon = HYPERSIM_CANONICAL_FOCAL_RATIO * max(cam.width, cam.height)
        focal_scale = max(0.55, min(1.75, eff_fx / max(f_canon, 1.0)))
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
    *,
    exif_focal_px: Optional[float] = None,
) -> dict:
    """Recover metric scale without any ArUco card: Metric Depth AI (Apache-2.0) -> Camera Prior."""
    fg_obs = collect_foreground_colmap_depths(cameras, poses, points_xyz)

    depth_ai_scale = estimate_scale_with_depth_anything(
        images_dir, cameras, poses, fg_obs, exif_focal_px=exif_focal_px
    )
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
