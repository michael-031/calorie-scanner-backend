"""Stage 3: Lightweight 3D Gaussian Splatting training loop using `gsplat`.

Designed for both Google Colab Pro GPUs (T4 / L4 / A100) and local 6 GB VRAM RTX 4050:
- Loads COLMAP sparse cameras, poses, and initial 3D points via `colmap_io.py`.
- Trains 3D Gaussians using `gsplat.rasterization()` with L1 + SSIM photometric loss.
- Applies periodic opacity pruning + gradient-based densification strictly capped at `max_gaussians`.
- Exports high-opacity Gaussian centers + RGB to ASCII `.ply` for Stage 4 volume calculation.

Standalone invocation:
    python -m app.pipeline_c.stage3_gsplat --images-dir frames/ --colmap-dir colmap/ --out-ply splat.ply
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

from app.pipeline_c.colmap_io import CameraIntrinsics, CameraPose, parse_cameras_txt, parse_images_txt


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


def compute_scene_radius(xyz_list: list[list[float]]) -> float:
    """Estimate point-cloud radius for scale-invariant learning rates and initial Gaussian sizes."""
    n = len(xyz_list)
    if n == 0:
        return 1.0
    cx = sum(p[0] for p in xyz_list) / n
    cy = sum(p[1] for p in xyz_list) / n
    cz = sum(p[2] for p in xyz_list) / n
    dists = [math.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2) for p in xyz_list]
    dists.sort()
    # 90th percentile radius avoids outlier distortion
    return max(dists[int(0.9 * (n - 1))], 0.1)


def export_gaussians_npz(out_npz: Path, xyz, rgb, *, use_float16: bool = True) -> None:
    """Write Gaussian centers + RGB [0,1] as compact binary `.npz` (~6x smaller, ~300x faster)."""
    import numpy as np  # type: ignore

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    xyz_dtype = np.float16 if use_float16 else np.float32
    xyz_arr = np.asarray(xyz, dtype=xyz_dtype)
    rgb_arr = np.clip(np.round(np.asarray(rgb, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    np.savez_compressed(str(out_npz), xyz=xyz_arr, rgb=rgb_arr)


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


def _ssim_loss(pred, target):
    """Lightweight differentiable SSIM loss (1 - SSIM) using avg_pool2d — zero extra deps."""
    import torch.nn.functional as F

    # Input shape: [1, 3, H, W]
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = F.avg_pool2d(pred, 5, 1, 2)
    mu_y = F.avg_pool2d(target, 5, 1, 2)
    sigma_x = F.avg_pool2d(pred * pred, 5, 1, 2) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, 5, 1, 2) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(pred * target, 5, 1, 2) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return 1.0 - ssim_map.mean()


def run_gsplat_reconstruction(
    images_dir: Path,
    colmap_dir: Path,
    out_ply: Path,
    iterations: int = 800,
    max_gaussians: int = 200_000,
    opacity_export_threshold: float = 0.25,
    max_train_res: int = 512,
    early_stop_delta: float = 1e-4,
) -> Path:
    """Train visualization-only 3DGS on CUDA via `gsplat` with AMP + early stopping + binary `.npz`."""
    import random
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. Run Stage 3 on Google Colab Pro GPU or local RTX 4050.")

    # Fixed seeds so repeated scans of the exact same video produce consistent 3D geometry
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    txt_dir = colmap_dir / "sparse_txt"
    cameras = parse_cameras_txt(txt_dir / "cameras.txt")
    poses = parse_images_txt(txt_dir / "images.txt")
    xyz_list, rgb_list = load_sparse_points_txt(txt_dir / "points3D.txt")

    if len(xyz_list) > max_gaussians:
        xyz_list = xyz_list[:max_gaussians]
        rgb_list = rgb_list[:max_gaussians]

    device = torch.device("cuda")

    # Pre-load the <=30 small 720p frames onto GPU once (~40 MB VRAM) to avoid 2500+ CPU->GPU copies
    views: list[dict] = []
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
        views.append({"gt": gt, "gt_chw": gt_chw, "viewmat": viewmat, "K": K, "width": w, "height": h})

    if len(views) < 2:
        raise RuntimeError(f"Need at least 2 calibrated views to train gsplat, found {len(views)}.")

    scene_radius = compute_scene_radius(xyz_list)
    initial_count = len(xyz_list)

    means = torch.nn.Parameter(torch.tensor(xyz_list, dtype=torch.float32, device=device))
    init_scale = math.log(max(scene_radius * 0.015, 1e-4))
    scales = torch.nn.Parameter(torch.full((initial_count, 3), init_scale, dtype=torch.float32, device=device))
    quats = torch.nn.Parameter(
        torch.tensor([[1.0, 0.0, 0.0, 0.0]] * initial_count, dtype=torch.float32, device=device)
    )
    opacities = torch.nn.Parameter(torch.full((initial_count,), -1.386, dtype=torch.float32, device=device))
    rgb_clamped = torch.tensor(rgb_list, dtype=torch.float32, device=device).clamp(0.02, 0.98)
    colors = torch.nn.Parameter(torch.logit(rgb_clamped))

    def _make_optimizer():
        return torch.optim.Adam(
            [
                {"params": [means], "lr": 1.6e-4 * scene_radius},
                {"params": [scales], "lr": 5e-3},
                {"params": [quats], "lr": 1e-3},
                {"params": [opacities], "lr": 5e-2},
                {"params": [colors], "lr": 2.5e-3},
            ]
        )

    optimizer = _make_optimizer()
    grad_accum = torch.zeros(len(means), device=device)
    grad_counts = torch.zeros(len(means), device=device)
    final_loss = 0.0
    prev_window_loss = float("inf")
    window_losses: list[float] = []
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for step in range(1, iterations + 1):
        view = views[(step - 1) % len(views)]
        gt = view["gt"]
        viewmat = view["viewmat"]
        K = view["K"]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            renders, _, _ = rasterization(
                means=means,
                quats=F.normalize(quats, dim=-1),
                scales=torch.exp(scales.clamp(-8.0, 2.0)),
                opacities=torch.sigmoid(opacities),
                colors=torch.sigmoid(colors),
                viewmats=viewmat,
                Ks=K,
                width=view["width"],
                height=view["height"],
                packed=True,
            )
            pred = renders[0].clamp(0.0, 1.0)
            l1 = F.l1_loss(pred, gt)
            ssim = _ssim_loss(pred.permute(2, 0, 1).unsqueeze(0), view["gt_chw"])
            loss = 0.8 * l1 + 0.2 * ssim
        loss.backward()

        if means.grad is not None:
            grad_accum += means.grad.detach().norm(dim=-1)
            grad_counts += 1.0

        optimizer.step()
        final_loss = float(loss.item())
        window_losses.append(final_loss)
        if step >= 400 and step % 100 == 0:
            avg_win = sum(window_losses) / len(window_losses)
            window_losses.clear()
            if (prev_window_loss - avg_win) < early_stop_delta:
                break
            prev_window_loss = avg_win

        # Periodic pruning + gradient-based cloning strictly capped at max_gaussians
        if step % 500 == 0 and step < int(iterations * 0.7):
            with torch.no_grad():
                avg_grad = grad_accum / grad_counts.clamp(min=1.0)
                keep = torch.sigmoid(opacities) >= 0.05
                if keep.sum() < 100:
                    keep = torch.ones_like(keep, dtype=torch.bool)

                m_new, s_new, q_new, o_new, c_new = (
                    means[keep],
                    scales[keep],
                    quats[keep],
                    opacities[keep],
                    colors[keep],
                )
                g_kept = avg_grad[keep]

                budget = max_gaussians - len(m_new)
                if budget > 0 and len(m_new) > 0:
                    high_grad = g_kept > 2e-4
                    clone_idx = torch.nonzero(high_grad, as_tuple=False).squeeze(-1)
                    if len(clone_idx) > budget:
                        _, topk = torch.topk(g_kept[clone_idx], budget)
                        clone_idx = clone_idx[topk]
                    if len(clone_idx) > 0:
                        jitter = torch.randn_like(m_new[clone_idx]) * torch.exp(s_new[clone_idx]).clamp(max=0.05)
                        m_new = torch.cat([m_new, m_new[clone_idx] + jitter], dim=0)
                        s_new = torch.cat([s_new, s_new[clone_idx] - 0.2], dim=0)
                        q_new = torch.cat([q_new, q_new[clone_idx]], dim=0)
                        o_new = torch.cat([o_new, o_new[clone_idx]], dim=0)
                        c_new = torch.cat([c_new, c_new[clone_idx]], dim=0)

                means = torch.nn.Parameter(m_new.detach().clone())
                scales = torch.nn.Parameter(s_new.detach().clone())
                quats = torch.nn.Parameter(q_new.detach().clone())
                opacities = torch.nn.Parameter(o_new.detach().clone())
                colors = torch.nn.Parameter(c_new.detach().clone())
                optimizer = _make_optimizer()
                grad_accum = torch.zeros(len(means), device=device)
                grad_counts = torch.zeros(len(means), device=device)

    with torch.no_grad():
        solid_mask = torch.sigmoid(opacities) >= opacity_export_threshold
        if solid_mask.sum() < 50:
            solid_mask = torch.ones_like(solid_mask, dtype=torch.bool)
        out_xyz = means[solid_mask].detach().cpu().numpy()
        out_rgb = torch.sigmoid(colors[solid_mask]).detach().cpu().numpy()

    if out_ply.suffix.lower() == ".npz":
        export_gaussians_npz(out_ply, out_xyz, out_rgb)
    else:
        export_gaussians_ply(out_ply, out_xyz, out_rgb)
    meta = {
        "iterations": iterations,
        "views_used": len(views),
        "initial_points": initial_count,
        "final_gaussians": int(len(out_xyz)),
        "final_loss": round(final_loss, 5),
        "scene_radius": round(scene_radius, 4),
    }
    (out_ply.parent / "gsplat_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del means, scales, quats, opacities, colors, optimizer, views
    gc.collect()
    torch.cuda.empty_cache()
    return out_ply


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Lightweight gsplat 3DGS training.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--colmap-dir", type=Path, required=True)
    parser.add_argument("--out-ply", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=7000)
    parser.add_argument("--max-gaussians", type=int, default=200_000)
    args = parser.parse_args()

    ply_path = run_gsplat_reconstruction(
        args.images_dir,
        args.colmap_dir,
        args.out_ply,
        iterations=args.iterations,
        max_gaussians=args.max_gaussians,
    )
    print(f"[Stage 3] Exported trained 3DGS point cloud to {ply_path}")


if __name__ == "__main__":
    main()
