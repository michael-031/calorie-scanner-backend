"""Stage 3: Hybrid / Accelerated 3D Gaussian Splatting training loop using Apache-2.0 `gsplat`.

Upgrades (Option A — Tier 1 + Tier 2):
- Uses `gsplat.strategy.MCMCStrategy` (default, fixed VRAM cap) or `DefaultStrategy` (AbsGS)
  for real 2D screen-space gradient accumulation, clone/split/relocation, and Adam state splicing.
- Supports TSDF warm-start initialization (`init_cloud_path=.npz`) so 3DGS converges in ~300-500 steps
  even on textureless foods (white rice, tofu, soup).
- Adds `RGB+ED` depth supervision against aligned `Depth-Anything-V2-Metric-Indoor-Small` depth maps
  plus minimum-scale surfel flattening regularization to suppress hollow/puffy shells.
- k-NN initial scaling (`scipy.spatial.cKDTree`), exponential `means` LR decay, shuffled views per
  epoch, SH degree 0/1 view-dependent colors, fused/11x11 separable Gaussian SSIM, zero per-step
  GPU->CPU `.item()` syncs, and compact binary `.npz` export.

Note: Keeps zero heavy GPU/ML imports at module top level so lightweight tests and `/health` stay fast.

Standalone invocation:
    python -m app.pipeline_c.stage3_gsplat --images-dir frames/ --colmap-dir colmap/ --out-ply cloud.npz
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Optional

from app.pipeline_c.colmap_io import CameraIntrinsics, CameraPose, parse_cameras_txt, parse_images_txt

SH_C0 = 0.28209479177387814
_GAUSS_KERNEL_CACHE: dict[tuple[object, object, int], tuple[object, object]] = {}


def rgb_to_sh0(rgb):
    """Convert RGB in [0, 1] to degree-0 spherical harmonics coefficient."""
    return (rgb - 0.5) / SH_C0


def sh0_to_rgb(sh0):
    """Convert degree-0 spherical harmonics coefficient back to RGB clamped in [0, 1]."""
    raw = sh0 * SH_C0 + 0.5
    if hasattr(raw, "clamp"):
        return raw.clamp(0.0, 1.0)
    import numpy as np  # type: ignore

    return np.clip(raw, 0.0, 1.0)


def compute_exp_lr(step: int, max_steps: int, lr_init: float, lr_final: float) -> float:
    """Log-linear exponential learning rate schedule matching Kerbl et al. (2023)."""
    if max_steps <= 1 or lr_init <= 0.0 or lr_final <= 0.0:
        return max(lr_init, 0.0)
    t = max(0.0, min(1.0, float(step) / float(max_steps - 1)))
    log_lerp = math.exp(math.log(lr_init) * (1.0 - t) + math.log(lr_final) * t)
    return float(log_lerp)


def load_sparse_points_txt(points3d_txt: Path) -> tuple[list[list[float]], list[list[float]]]:
    """Parse COLMAP sparse_txt/points3D.txt into (xyz_list, rgb_0_1_list)."""
    xyz_list: list[list[float]] = []
    rgb_list: list[list[float]] = []
    for line in points3d_txt.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        xyz_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
        rgb_list.append([int(parts[4]) / 255.0, int(parts[5]) / 255.0, int(parts[6]) / 255.0])
    if not xyz_list:
        raise RuntimeError(f"No 3D points found in {points3d_txt}")
    return xyz_list, rgb_list


def load_initial_points(
    colmap_dir: Path,
    init_cloud_path: Optional[Path] = None,
    max_points: int = 30_000,
):
    """Load initial 3D points from a TSDF `.npz` warm-start cloud or COLMAP `points3D.txt`.

    Returns `(xyz_np_float32, rgb_np_float32_0_1, source_tag)`.
    """
    import numpy as np  # type: ignore

    cap = max(1, int(max_points))
    if init_cloud_path is not None and init_cloud_path.exists() and init_cloud_path.suffix.lower() == ".npz":
        with np.load(str(init_cloud_path)) as data:
            if "xyz" in data and "rgb" in data:
                xyz = np.asarray(data["xyz"], dtype=np.float32)
                rgb = np.asarray(data["rgb"], dtype=np.float32)
                if xyz.ndim == 2 and xyz.shape[1] >= 3 and len(xyz) > 0:
                    xyz = xyz[:, :3]
                    finite = np.all(np.isfinite(xyz), axis=1)
                    xyz = xyz[finite]
                    rgb = rgb[finite, :3] if rgb.ndim == 2 and rgb.shape[1] >= 3 else np.full((len(xyz), 3), 0.75, dtype=np.float32)
                    if len(rgb) > 0 and (data["rgb"].dtype == np.uint8 or float(np.max(rgb)) > 1.0 + 1e-4):
                        rgb = rgb / 255.0
                    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)
                    if len(xyz) > cap:
                        idx = np.linspace(0, len(xyz) - 1, cap, dtype=np.int64)
                        xyz = xyz[idx]
                        rgb = rgb[idx]
                    if len(xyz) > 0:
                        return xyz, rgb, "tsdf_warm_start"

    xyz_list, rgb_list = load_sparse_points_txt(colmap_dir / "sparse_txt" / "points3D.txt")
    xyz = np.asarray(xyz_list, dtype=np.float32)
    rgb = np.clip(np.asarray(rgb_list, dtype=np.float32), 0.0, 1.0)
    if len(xyz) > cap:
        idx = np.linspace(0, len(xyz) - 1, cap, dtype=np.int64)
        xyz = xyz[idx]
        rgb = rgb[idx]
    return xyz, rgb, "colmap_sparse"


def build_viewmat_4x4(pose: CameraPose) -> list[list[float]]:
    """Build 4x4 world-to-camera matrix [[R, t], [0, 1]] expected by gsplat.rasterization."""
    R = pose.rotation_matrix()
    tx, ty, tz = pose.t
    return [
        [R[0][0], R[0][1], R[0][2], tx],
        [R[1][0], R[1][1], R[1][2], ty],
        [R[2][0], R[2][1], R[2][2], tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def build_intrinsics_3x3(cam: CameraIntrinsics) -> list[list[float]]:
    return [
        [cam.fx, 0.0, cam.cx],
        [0.0, cam.fy, cam.cy],
        [0.0, 0.0, 1.0],
    ]


def compute_scene_radius(xyz_list) -> float:
    """Estimate point-cloud radius for scale-invariant learning rates and initial Gaussian sizes."""
    n = len(xyz_list)
    if n == 0:
        return 1.0
    cx = sum(float(p[0]) for p in xyz_list) / n
    cy = sum(float(p[1]) for p in xyz_list) / n
    cz = sum(float(p[2]) for p in xyz_list) / n
    dists = [
        math.sqrt((float(p[0]) - cx) ** 2 + (float(p[1]) - cy) ** 2 + (float(p[2]) - cz) ** 2)
        for p in xyz_list
    ]
    dists.sort()
    # 90th percentile radius avoids outlier distortion
    return max(dists[int(0.9 * (n - 1))], 0.1)


def compute_knn_initial_scales(xyz_np, scene_radius: float, k: int = 3):
    """Compute log-space initial Gaussian scales (N, 3) from mean k-NN neighbor distance."""
    import numpy as np  # type: ignore

    pts = np.asarray(xyz_np, dtype=np.float32)
    n = len(pts)
    lo = max(scene_radius * 0.001, 1e-4)
    hi = max(scene_radius * 0.08, 1e-3)
    if n < max(k + 1, 4):
        base = max(min(scene_radius * 0.015, hi), lo)
        return np.full((n, 3), math.log(base), dtype=np.float32)

    mean_dists = None
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=k + 1)
        mean_dists = np.mean(dists[:, 1 : k + 1], axis=1)
    except Exception:
        if n <= 4000:
            diff = pts[:, None, :] - pts[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            np.fill_diagonal(d2, np.inf)
            part = np.partition(d2, k - 1, axis=1)[:, :k]
            mean_dists = np.mean(np.sqrt(np.maximum(part, 0.0)), axis=1)
        else:
            mean_dists = np.full((n,), scene_radius * 0.015, dtype=np.float32)

    mean_dists = np.clip(np.asarray(mean_dists, dtype=np.float32), lo, hi)
    log_s = np.log(mean_dists)[:, None]
    return np.repeat(log_s, 3, axis=1).astype(np.float32)


def export_gaussians_npz(
    out_npz: Path,
    xyz,
    rgb,
    *,
    scales=None,
    quats=None,
    opacities=None,
    use_float16: bool = True,
) -> None:
    """Write Gaussian centers + RGB [0,1] (and optional scales/quats/opacities) as binary `.npz`."""
    import numpy as np  # type: ignore

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    xyz_dtype = np.float16 if use_float16 else np.float32
    xyz_arr = np.asarray(xyz, dtype=xyz_dtype)
    rgb_arr = np.clip(np.round(np.asarray(rgb, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    payload: dict[str, object] = {"xyz": xyz_arr, "rgb": rgb_arr}
    if scales is not None:
        payload["scales"] = np.asarray(scales, dtype=np.float16)
    if quats is not None:
        payload["quats"] = np.asarray(quats, dtype=np.float16)
    if opacities is not None:
        payload["opacities"] = np.clip(
            np.round(np.asarray(opacities, dtype=np.float32) * 255.0), 0, 255
        ).astype(np.uint8)
    np.savez_compressed(str(out_npz), **payload)


def export_gaussians_ply(out_ply: Path, xyz, rgb) -> None:
    """Write Gaussian centers + RGB [0,1] as an ASCII PLY readable by Open3D / Trimesh."""
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    n = len(xyz)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with out_ply.open("w", encoding="utf-8") as f:
        f.write(header)
        for p, c in zip(xyz, rgb):
            r = int(max(0, min(255, round(float(c[0]) * 255))))
            g = int(max(0, min(255, round(float(c[1]) * 255))))
            b = int(max(0, min(255, round(float(c[2]) * 255))))
            f.write(f"{float(p[0]):.6f} {float(p[1]):.6f} {float(p[2]):.6f} {r} {g} {b}\n")


def _get_gaussian_kernels_1d(device, dtype, channels: int, window_size: int = 11, sigma: float = 1.5):
    import torch

    key = (device, dtype, channels)
    cached = _GAUSS_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(window_size, device=device, dtype=torch.float32) - (window_size // 2)
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = (g / g.sum()).to(dtype=dtype)
    k_h = g.view(1, 1, 1, window_size).expand(channels, 1, 1, window_size).contiguous()
    k_v = g.view(1, 1, window_size, 1).expand(channels, 1, window_size, 1).contiguous()
    _GAUSS_KERNEL_CACHE[key] = (k_h, k_v)
    return k_h, k_v


def _ssim_loss(pred, target):
    """Differentiable D-SSIM loss (1 - SSIM) using `fused_ssim` if installed, else cached 11x11 Gaussian SSIM."""
    try:
        from fused_ssim import fused_ssim  # type: ignore

        return 1.0 - fused_ssim(pred, target)
    except Exception:
        pass

    import torch.nn.functional as F

    # Input shape: [1, C, H, W]
    channels = int(pred.shape[1])
    pad = 5
    k_h, k_v = _get_gaussian_kernels_1d(pred.device, pred.dtype, channels, window_size=11, sigma=1.5)

    def _blur(x):
        y = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="replicate"), k_h, groups=channels)
        return F.conv2d(F.pad(y, (0, 0, pad, pad), mode="replicate"), k_v, groups=channels)

    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = _blur(pred)
    mu_y = _blur(target)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x = (_blur(pred * pred) - mu_x2).clamp(min=0.0)
    sigma_y = (_blur(target * target) - mu_y2).clamp(min=0.0)
    sigma_xy = _blur(pred * target) - mu_xy
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return 1.0 - ssim_map.mean()


def _prepare_aligned_colmap_depths(
    images_dir: Path,
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    sparse_xyz,
    view_names: list[str],
    view_sizes: dict[str, tuple[int, int]],
) -> dict[str, object]:
    """Align Apache-2.0 Depth-Anything-V2-Small metric depths into COLMAP camera units."""
    try:
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore

        from app.pipeline_c.metric_depth import (
            collect_foreground_colmap_depths,
            predict_depth_maps_meters,
        )
        from app.pipeline_c.tsdf_engine import _filter_depth_edges, _fit_robust_affine_depth

        depth_maps_m = predict_depth_maps_meters(images_dir, view_names)
        if not depth_maps_m:
            return {}

        selected_poses = {n: poses[n] for n in view_names if n in poses}
        pts_list = [[float(p[0]), float(p[1]), float(p[2])] for p in sparse_xyz]
        fg_obs = collect_foreground_colmap_depths(
            cameras,
            selected_poses,
            pts_list,
            max_keyframes=len(selected_poses),
            roi_margin=0.05,
        )

        all_d: list[float] = []
        all_z: list[float] = []
        frame_pairs: dict[str, tuple[list[float], list[float]]] = {}
        for name in view_names:
            if name not in depth_maps_m or name not in poses:
                continue
            pose = poses[name]
            cam = cameras.get(pose.camera_id)
            if cam is None:
                continue
            depth_np, dw, dh = depth_maps_m[name]
            xs: list[float] = []
            ys: list[float] = []
            for u, v, zc in fg_obs.get(name, []):
                px = max(0, min(dw - 1, int(round(u * (dw / float(cam.width))))))
                py = max(0, min(dh - 1, int(round(v * (dh / float(cam.height))))))
                d_pred = float(depth_np[py, px])
                if np.isfinite(d_pred) and d_pred > 0.05 and zc > 0.01:
                    xs.append(d_pred)
                    ys.append(zc)
                    all_d.append(d_pred)
                    all_z.append(zc)
            frame_pairs[name] = (xs, ys)

        if len(all_d) < 6:
            return {}

        ga, gb = _fit_robust_affine_depth(all_d, all_z)
        aligned: dict[str, object] = {}
        for name in view_names:
            if name not in depth_maps_m or name not in view_sizes:
                continue
            depth_np, _, _ = depth_maps_m[name]
            xs, ys = frame_pairs.get(name, ([], []))
            if len(xs) >= 15:
                raw_fa, raw_fb = _fit_robust_affine_depth(xs, ys)
                fa = max(0.5 * ga, min(1.8 * ga, raw_fa))
                fb = (
                    float(np.median(np.asarray(ys, dtype=np.float64) - fa * np.asarray(xs, dtype=np.float64)))
                    if fa != raw_fa
                    else raw_fb
                )
            else:
                fa, fb = ga, gb
            d_aligned = np.where(
                np.isfinite(depth_np) & (depth_np > 0.05),
                np.maximum(0.05, fa * depth_np + fb),
                0.0,
            ).astype(np.float32)
            d_clean = _filter_depth_edges(d_aligned, rel_grad_thresh=0.04)
            tw, th = view_sizes[name]
            if d_clean.shape[1] != tw or d_clean.shape[0] != th:
                d_pil = Image.fromarray(d_clean.astype(np.float32), mode="F").resize((tw, th), Image.NEAREST)
                d_clean = np.asarray(d_pil, dtype=np.float32)
            aligned[name] = d_clean
        return aligned
    except Exception:
        return {}


def _detect_ssim_backend() -> str:
    try:
        import fused_ssim  # type: ignore  # noqa: F401

        return "fused_ssim"
    except Exception:
        return "gaussian_11x11"


def _prepare_food_masks_for_views(
    images_dir: Path,
    view_names: list[str],
    view_sizes: dict[str, tuple[int, int]],
    *,
    food_box_2d: Optional[list[float]] = None,
    plate_box_2d: Optional[list[float]] = None,
    food_hints: Optional[list[str]] = None,
    ref_image_name: Optional[str] = None,
) -> dict[str, object]:
    """Compute per-view binary food masks (excluding plate & table) for masked 3DGS training."""
    if not view_names:
        return {}
    try:
        import numpy as np
        from PIL import Image
        from app.pipeline_c.food_mask import try_grounded_sam2_multiview_masks, try_sam2_multiview_masks

        ref_name = ref_image_name if (ref_image_name in view_names) else view_names[len(view_names) // 2]
        raw_masks: dict[str, object] = {}
        try:
            gm_res = try_grounded_sam2_multiview_masks(
                images_dir,
                view_names,
                ref_name,
                food_box_2d=food_box_2d,
                plate_box_2d=plate_box_2d,
                food_hints=food_hints,
            )
            if isinstance(gm_res, tuple) and len(gm_res) >= 1 and isinstance(gm_res[0], dict):
                raw_masks = gm_res[0]
        except Exception:
            raw_masks = {}

        if not raw_masks and food_box_2d and len(food_box_2d) == 4:
            try:
                raw_masks = try_sam2_multiview_masks(images_dir, view_names, ref_name, food_box_2d) or {}
            except Exception:
                raw_masks = {}

        out: dict[str, object] = {}
        for name in view_names:
            m = raw_masks.get(name)
            if m is None:
                continue
            m_arr = np.asarray(m, dtype=np.float32)
            if m_arr.ndim != 2 or float(m_arr.mean()) < 0.005:
                continue
            tw, th = view_sizes[name]
            if m_arr.shape != (th, tw):
                m_pil = Image.fromarray((m_arr > 0.5).astype(np.uint8) * 255, mode="L").resize((tw, th), Image.NEAREST)
                m_arr = (np.asarray(m_pil, dtype=np.float32) > 127.5).astype(np.float32)
            else:
                m_arr = (m_arr > 0.5).astype(np.float32)
            out[name] = m_arr
        return out
    except Exception:
        return {}


def run_gsplat_reconstruction(
    images_dir: Path,
    colmap_dir: Path,
    out_ply: Path,
    iterations: int = 1500,
    max_gaussians: int = 200_000,
    opacity_export_threshold: float = 0.22,
    max_train_res: int = 640,
    early_stop_delta: float = 5e-5,
    *,
    init_cloud_path: Optional[Path] = None,
    strategy_name: Optional[str] = None,
    sh_degree: Optional[int] = None,
    use_depth_supervision: bool = True,
    depth_weight: Optional[float] = None,
    scale_reg_weight: Optional[float] = None,
    opacity_reg_weight: Optional[float] = None,
    device_override: Optional[str] = None,
    food_box_2d: Optional[list[float]] = None,
    plate_box_2d: Optional[list[float]] = None,
    food_hints: Optional[list[str]] = None,
    ref_image_name: Optional[str] = None,
) -> Path:
    """Train hybrid/accelerated 3DGS via `gsplat` (MCMC/AbsGS, SH, depth supervision, `.npz` export)."""
    import random
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization

    from app.config import settings

    if device_override is not None:
        device = torch.device(device_override)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available. Run Stage 3 on Google Colab Pro GPU or local RTX 4050.")
        device = torch.device("cuda")

    eff_strategy = (strategy_name or settings.gsplat_strategy or "mcmc").strip().lower()
    if eff_strategy not in ("mcmc", "default"):
        eff_strategy = "mcmc"
    eff_sh_degree = max(0, min(3, settings.gsplat_sh_degree if sh_degree is None else int(sh_degree)))
    eff_depth_weight = settings.gsplat_depth_weight if depth_weight is None else float(depth_weight)
    eff_scale_reg = settings.gsplat_scale_reg_weight if scale_reg_weight is None else float(scale_reg_weight)
    eff_opacity_reg = settings.gsplat_opacity_reg_weight if opacity_reg_weight is None else float(opacity_reg_weight)
    eff_cap = min(int(max_gaussians), int(settings.gsplat_mcmc_cap)) if eff_strategy == "mcmc" else min(int(max_gaussians), 150_000)
    eff_cap = max(eff_cap, 100)

    # Fixed seeds so repeated scans of the exact same video produce consistent 3D geometry
    rng = random.Random(42)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    txt_dir = colmap_dir / "sparse_txt"
    cameras = parse_cameras_txt(txt_dir / "cameras.txt")
    poses = parse_images_txt(txt_dir / "images.txt")

    init_cap = min(eff_cap, 65_000) if init_cloud_path is not None else eff_cap
    xyz_np, rgb_np, init_source = load_initial_points(colmap_dir, init_cloud_path=init_cloud_path, max_points=init_cap)

    # Pre-load the <=30 small frames onto device once
    views: list[dict] = []
    view_names: list[str] = []
    view_sizes: dict[str, tuple[int, int]] = {}
    for img_name, pose in sorted(poses.items()):
        img_path = images_dir / img_name
        cam = cameras.get(pose.camera_id)
        if not img_path.exists() or cam is None:
            continue
        pil_img = Image.open(img_path).convert("RGB")
        if max_train_res > 0 and max(pil_img.size) > max_train_res:
            ratio = max_train_res / float(max(pil_img.size))
            pil_img = pil_img.resize(
                (max(32, int(round(pil_img.size[0] * ratio))), max(32, int(round(pil_img.size[1] * ratio)))),
                Image.LANCZOS,
            )
        w, h = pil_img.size
        sx = w / float(cam.width)
        sy = h / float(cam.height)
        K = torch.tensor(
            [[cam.fx * sx, 0.0, cam.cx * sx], [0.0, cam.fy * sy, cam.cy * sy], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)
        viewmat = torch.tensor(build_viewmat_4x4(pose), dtype=torch.float32, device=device).unsqueeze(0)
        gt = torch.from_numpy(np.asarray(pil_img, dtype=np.float32) / 255.0).to(device)
        gt_chw = gt.permute(2, 0, 1).unsqueeze(0)
        views.append({
            "name": img_name,
            "gt": gt,
            "gt_chw": gt_chw,
            "viewmat": viewmat,
            "K": K,
            "width": w,
            "height": h,
            "depth": None,
            "depth_mask": None,
            "depth_valid_count": 0,
            "food_mask": None,
            "food_mask_3": None,
            "food_mask_chw": None,
        })
        view_names.append(img_name)
        view_sizes[img_name] = (w, h)

    if len(views) < 2:
        raise RuntimeError(f"Need at least 2 calibrated views to train gsplat, found {len(views)}.")

    # Food-only 2D masks (Grounded-SAM 2 / SAM 2) so table & glossy plate colors never bleed into food splats
    food_masked = False
    if food_box_2d is not None or food_hints is not None:
        raw_food_masks = _prepare_food_masks_for_views(
            images_dir,
            view_names,
            view_sizes,
            food_box_2d=food_box_2d,
            plate_box_2d=plate_box_2d,
            food_hints=food_hints,
            ref_image_name=ref_image_name,
        )
        for v in views:
            m_np = raw_food_masks.get(v["name"])
            if m_np is None:
                continue
            m_t = torch.from_numpy(np.asarray(m_np, dtype=np.float32)).to(device)
            v["food_mask"] = m_t
            v["food_mask_3"] = m_t.unsqueeze(-1)
            v["food_mask_chw"] = m_t.unsqueeze(0).unsqueeze(0)
            food_masked = True

    # Optional aligned depth maps for RGB+ED supervision (Tier 2)
    depth_supervised = False
    if use_depth_supervision and eff_depth_weight > 0.0:
        sparse_for_align = xyz_np
        sparse_txt = txt_dir / "points3D.txt"
        if sparse_txt.exists():
            try:
                sp_xyz, _ = load_sparse_points_txt(sparse_txt)
                sparse_for_align = np.asarray(sp_xyz, dtype=np.float32)
            except Exception:
                sparse_for_align = xyz_np
        aligned_depths = _prepare_aligned_colmap_depths(
            images_dir, cameras, poses, sparse_for_align, view_names, view_sizes
        )
        for v in views:
            d_np = aligned_depths.get(v["name"])
            if d_np is None:
                continue
            d_t = torch.from_numpy(np.asarray(d_np, dtype=np.float32)).to(device)
            d_mask = torch.isfinite(d_t) & (d_t > 0.05)
            if v["food_mask"] is not None:
                d_mask = d_mask & (v["food_mask"] > 0.5)
            valid_cnt = int(d_mask.sum().item())
            if valid_cnt > 16:
                v["depth"] = d_t
                v["depth_mask"] = d_mask
                v["depth_valid_count"] = valid_cnt
                depth_supervised = True

    scene_radius = compute_scene_radius(xyz_np)
    initial_count = int(len(xyz_np))

    # Initialize learnable Gaussian parameters in float32 (required by gsplat.rasterization)
    init_scales = compute_knn_initial_scales(xyz_np, scene_radius, k=3)
    init_opacity_logit = 0.0 if eff_strategy == "mcmc" else -1.386
    params_dict: dict[str, torch.nn.Parameter] = {
        "means": torch.nn.Parameter(torch.from_numpy(xyz_np).to(device=device, dtype=torch.float32)),
        "scales": torch.nn.Parameter(torch.from_numpy(init_scales).to(device=device, dtype=torch.float32)),
        "quats": torch.nn.Parameter(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device).repeat(initial_count, 1)
        ),
        "opacities": torch.nn.Parameter(
            torch.full((initial_count,), init_opacity_logit, dtype=torch.float32, device=device)
        ),
    }
    rgb_t = torch.from_numpy(rgb_np).to(device=device, dtype=torch.float32)
    if eff_sh_degree > 0:
        n_shn = ((eff_sh_degree + 1) ** 2) - 1
        params_dict["sh0"] = torch.nn.Parameter(rgb_to_sh0(rgb_t).unsqueeze(1).contiguous())
        params_dict["shN"] = torch.nn.Parameter(
            torch.zeros((initial_count, n_shn, 3), dtype=torch.float32, device=device)
        )
    else:
        params_dict["colors"] = torch.nn.Parameter(torch.logit(rgb_t.clamp(0.02, 0.98)))

    params = torch.nn.ParameterDict(params_dict)

    # Per-parameter optimizers so gsplat strategies preserve Adam exp_avg / exp_avg_sq moments
    selective_adam_cls = None
    try:
        from gsplat.optimizers import SelectiveAdam  # type: ignore

        selective_adam_cls = SelectiveAdam
    except Exception:
        selective_adam_cls = None

    use_selective = selective_adam_cls is not None and device.type == "cuda"
    optimizer_name = "SelectiveAdam" if use_selective else "Adam"

    means_lr_init = 1.6e-4 * scene_radius
    means_lr_final = means_lr_init * 0.01
    lr_map: dict[str, float] = {
        "means": means_lr_init,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
    }
    if eff_sh_degree > 0:
        lr_map["sh0"] = 2.5e-3
        lr_map["shN"] = 2.5e-3 / 20.0
    else:
        lr_map["colors"] = 2.5e-3

    def _build_opt(name: str, param: torch.nn.Parameter, lr: float):
        if use_selective:
            return selective_adam_cls(
                params=[{"params": [param], "lr": lr, "name": name}],
                eps=1e-15,
                betas=(0.9, 0.999),
            )  # type: ignore[misc]
        return torch.optim.Adam([{"params": [param], "lr": lr, "name": name}], eps=1e-15, fused=(device.type == "cuda"))

    optimizers = {name: _build_opt(name, param, lr_map[name]) for name, param in params.items()}

    # Strategy setup: MCMCStrategy (fixed VRAM cap) or DefaultStrategy (AbsGS)
    refine_start = min(100, max(25, iterations // 8))
    refine_every = min(100, max(25, iterations // 8))
    refine_stop = max(refine_start, int(iterations * 0.75))
    reset_every = (iterations + 1000) if init_source == "tsdf_warm_start" else max(refine_every * 3, iterations // 2)

    strategy = None
    strategy_state = None
    try:
        from gsplat.strategy import DefaultStrategy, MCMCStrategy  # type: ignore

        if eff_strategy == "mcmc":
            strategy = MCMCStrategy(
                cap_max=eff_cap,
                refine_start_iter=refine_start,
                refine_stop_iter=refine_stop,
                refine_every=refine_every,
                min_opacity=0.005,
            )
            strategy.check_sanity(params, optimizers)
            strategy_state = strategy.initialize_state()
        else:
            try:
                strategy = DefaultStrategy(
                    refine_start_iter=refine_start,
                    refine_stop_iter=refine_stop,
                    refine_every=refine_every,
                    reset_every=reset_every,
                    prune_opa=0.02,
                    prune_scale3d=0.04,
                    absgrad=True,
                    verbose=False,
                )
            except TypeError:
                strategy = DefaultStrategy(
                    refine_start_iter=refine_start,
                    refine_stop_iter=refine_stop,
                    refine_every=refine_every,
                    reset_every=reset_every,
                    absgrad=True,
                    verbose=False,
                )
            strategy.check_sanity(params, optimizers)
            strategy_state = strategy.initialize_state(scene_scale=scene_radius)
    except Exception:
        strategy = None
        strategy_state = None

    order: list[int] = []
    window_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    window_steps = 0
    check_interval = min(50, max(10, iterations // 10))
    min_early_stop_step = max(800, int(iterations * 0.7))
    prev_window_loss = float("inf")
    final_loss = 0.0
    stopped_step = 0
    ssim_backend = _detect_ssim_backend()
    min_log_s = math.log(max(scene_radius * 0.0008, 1e-5))
    max_log_s = math.log(max(scene_radius * 0.035, 1e-3))
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    for step in range(iterations):
        if not order:
            order = list(range(len(views)))
            rng.shuffle(order)
        view = views[order.pop()]
        stopped_step = step + 1

        # Exponential decay on means learning rate (Kerbl et al. 2023)
        cur_means_lr = compute_exp_lr(step, iterations, means_lr_init, means_lr_final)
        optimizers["means"].param_groups[0]["lr"] = cur_means_lr

        # Progressive SH degree schedule
        if eff_sh_degree > 0:
            colors_in = torch.cat([params["sh0"], params["shN"]], dim=1)
            active_sh = min(eff_sh_degree, step // max(1, iterations // max(eff_sh_degree + 1, 2)))
        else:
            colors_in = torch.sigmoid(params["colors"])
            active_sh = None

        use_ed = view["depth"] is not None and view["depth_valid_count"] > 16 and eff_depth_weight > 0.0
        render_mode = "RGB+ED" if use_ed else "RGB"
        scales_act = torch.exp(params["scales"].clamp(min_log_s, max_log_s))
        opacities_act = torch.sigmoid(params["opacities"])

        # Keep rasterization in float32 (gsplat requirement)
        renders, _alphas, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=scales_act,
            opacities=opacities_act,
            colors=colors_in,
            viewmats=view["viewmat"],
            Ks=view["K"],
            width=view["width"],
            height=view["height"],
            sh_degree=active_sh,
            render_mode=render_mode,
            packed=True,
            absgrad=(eff_strategy == "default"),
        )

        if strategy is not None and eff_strategy == "default" and hasattr(strategy, "step_pre_backward"):
            strategy.step_pre_backward(
                params=params,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
            )

        # Compute loss & SSIM (AMP safe on CUDA; pure float32 on CPU)
        # When food_mask is available, mask out plate & table pixels so background colors cannot bleed into splats
        pred_rgb = renders[0, ..., :3].clamp(0.0, 1.0)
        fm2 = view["food_mask"]
        fm3 = view["food_mask_3"]
        fm_chw = view["food_mask_chw"]
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                if fm3 is not None:
                    pred_m = pred_rgb * fm3
                    gt_m = view["gt"] * fm3
                    fg_denom = fm3.sum().clamp(min=1.0) * 3.0
                    l1 = torch.abs(pred_m - gt_m).sum() / fg_denom
                    ssim = _ssim_loss(pred_m.permute(2, 0, 1).unsqueeze(0), view["gt_chw"] * fm_chw)
                else:
                    l1 = F.l1_loss(pred_rgb, view["gt"])
                    ssim = _ssim_loss(pred_rgb.permute(2, 0, 1).unsqueeze(0), view["gt_chw"])
                loss = 0.8 * l1 + 0.2 * ssim
        else:
            if fm3 is not None:
                pred_m = pred_rgb * fm3
                gt_m = view["gt"] * fm3
                fg_denom = fm3.sum().clamp(min=1.0) * 3.0
                l1 = torch.abs(pred_m - gt_m).sum() / fg_denom
                ssim = _ssim_loss(pred_m.permute(2, 0, 1).unsqueeze(0), view["gt_chw"] * fm_chw)
            else:
                l1 = F.l1_loss(pred_rgb, view["gt"])
                ssim = _ssim_loss(pred_rgb.permute(2, 0, 1).unsqueeze(0), view["gt_chw"])
            loss = 0.8 * l1 + 0.2 * ssim

        # Penalize Gaussian opacity outside the food silhouette to eliminate cloudy halos on the plate
        if fm2 is not None and _alphas is not None:
            alpha_2d = _alphas[0, ..., 0] if _alphas.ndim == 4 else _alphas[0]
            bg_alpha_pen = (alpha_2d * (1.0 - fm2)).mean()
            loss = loss + 0.15 * bg_alpha_pen

        # Tier 2: RGB+ED depth supervision (normalised by scene radius)
        inv_radius = 1.0 / max(scene_radius, 0.1)
        if use_ed and renders.shape[-1] >= 4:
            pred_depth = renders[0, ..., 3]
            d_mask = view["depth_mask"]
            depth_l1 = torch.abs(pred_depth[d_mask] - view["depth"][d_mask]).mean() * inv_radius
            loss = loss + eff_depth_weight * depth_l1

        # Tier 2: bounded anisotropy + max-scale + gentle min-scale regularization (stops razor spikes)
        if eff_scale_reg > 0.0:
            max_s = scales_act.max(dim=-1).values
            min_s = scales_act.min(dim=-1).values
            aniso_pen = F.relu((max_s / min_s.clamp(min=1e-5)) - 3.0).mean()
            max_s_pen = F.relu(max_s * inv_radius - 0.025).mean()
            min_s_pen = min_s.mean() * inv_radius
            loss = loss + eff_scale_reg * (0.4 * min_s_pen + 3.0 * max_s_pen + 0.6 * aniso_pen)

        # MCMC opacity sparsity regularization
        if eff_strategy == "mcmc" and eff_opacity_reg > 0.0:
            loss = loss + eff_opacity_reg * opacities_act.mean()

        loss.backward()

        # Step optimizers (SelectiveAdam requires a 1D bool visibility mask of shape [N])
        visibility = None
        if use_selective:
            n_g = int(params["means"].shape[0])
            if isinstance(info, dict) and info.get("gaussian_ids") is not None:
                visibility = torch.zeros(n_g, dtype=torch.bool, device=device)
                visibility[info["gaussian_ids"]] = True
            elif isinstance(info, dict) and "radii" in info:
                radii = info["radii"]
                if radii.ndim == 2 and radii.shape[0] == n_g:
                    visibility = (radii > 0).any(dim=-1)
                elif radii.ndim == 3 and radii.shape[1] == n_g:
                    visibility = (radii > 0).any(dim=(0, -1))
            if visibility is None or visibility.shape[0] != n_g:
                visibility = torch.ones(n_g, dtype=torch.bool, device=device)

        for opt in optimizers.values():
            if use_selective:
                opt.step(visibility=visibility)
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)

        if strategy is not None:
            if eff_strategy == "mcmc":
                strategy.step_post_backward(
                    params=params,
                    optimizers=optimizers,
                    state=strategy_state,
                    step=step,
                    info=info,
                    lr=cur_means_lr,
                )
            else:
                if not (int(params["means"].shape[0]) >= eff_cap and step >= refine_start and step % refine_every == 0):
                    strategy.step_post_backward(
                        params=params,
                        optimizers=optimizers,
                        state=strategy_state,
                        step=step,
                        info=info,
                        packed=True,
                    )

        # Accumulate loss on device — ZERO per-step GPU->CPU syncs
        window_loss_sum = window_loss_sum + loss.detach().float()
        window_steps += 1
        if (step + 1) % check_interval == 0:
            avg_win = float(window_loss_sum.item()) / max(window_steps, 1)
            final_loss = avg_win
            window_loss_sum.zero_()
            window_steps = 0
            if (step + 1) >= min_early_stop_step and (prev_window_loss - avg_win) < early_stop_delta:
                break
            prev_window_loss = avg_win

    if window_steps > 0:
        final_loss = float(window_loss_sum.item()) / max(window_steps, 1)

    with torch.no_grad():
        opac_all = torch.sigmoid(params["opacities"])
        scales_all = torch.exp(params["scales"].clamp(min_log_s, max_log_s))
        solid_mask = (opac_all >= opacity_export_threshold) & (scales_all.max(dim=-1).values <= scene_radius * 0.028)
        if int(solid_mask.sum().item()) < 100:
            solid_mask = opac_all >= opacity_export_threshold
        if int(solid_mask.sum().item()) < 50:
            solid_mask = torch.ones_like(solid_mask, dtype=torch.bool)
        out_xyz = params["means"][solid_mask].detach().cpu().numpy()
        out_scales = scales_all[solid_mask].detach().cpu().numpy()
        out_quats = F.normalize(params["quats"][solid_mask], dim=-1).detach().cpu().numpy()
        out_opacities = opac_all[solid_mask].detach().cpu().numpy()
        if eff_sh_degree > 0:
            out_rgb = sh0_to_rgb(params["sh0"][solid_mask, 0]).detach().cpu().numpy()
        else:
            out_rgb = torch.sigmoid(params["colors"][solid_mask]).detach().cpu().numpy()

    if out_ply.suffix.lower() == ".npz":
        export_gaussians_npz(
            out_ply,
            out_xyz,
            out_rgb,
            scales=out_scales,
            quats=out_quats,
            opacities=out_opacities,
        )
    else:
        export_gaussians_ply(out_ply, out_xyz, out_rgb)

    meta = {
        "iterations": iterations,
        "stopped_step": stopped_step,
        "views_used": len(views),
        "initial_points": initial_count,
        "init_source": init_source,
        "strategy": eff_strategy,
        "sh_degree": eff_sh_degree,
        "depth_supervised": depth_supervised,
        "food_masked": food_masked,
        "final_gaussians": int(len(out_xyz)),
        "final_loss": round(final_loss, 5),
        "scene_radius": round(scene_radius, 4),
        "optimizer": optimizer_name,
        "ssim_backend": ssim_backend,
    }
    (out_ply.parent / "gsplat_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del params, optimizers, views
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_ply


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Hybrid / accelerated gsplat 3DGS training.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--colmap-dir", type=Path, required=True)
    parser.add_argument("--out-ply", type=Path, required=True)
    parser.add_argument("--init-cloud", type=Path, default=None)
    parser.add_argument("--strategy", type=str, default=None, choices=["mcmc", "default"])
    parser.add_argument("--sh-degree", type=int, default=None)
    parser.add_argument("--no-depth-supervision", action="store_true")
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--max-gaussians", type=int, default=200_000)
    args = parser.parse_args()

    out_path = run_gsplat_reconstruction(
        args.images_dir,
        args.colmap_dir,
        args.out_ply,
        iterations=args.iterations,
        max_gaussians=args.max_gaussians,
        init_cloud_path=args.init_cloud,
        strategy_name=args.strategy,
        sh_degree=args.sh_degree,
        use_depth_supervision=not args.no_depth_supervision,
    )
    print(f"[Stage 3] Exported trained 3DGS point cloud to {out_path}")


if __name__ == "__main__":
    main()
