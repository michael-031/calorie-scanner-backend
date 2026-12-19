"""Engine A (Default): Pose + Apache-2.0 Metric Depth + Open3D TSDF Fusion (OPT-09).

Reconstructs a dense, colored surface point cloud directly from calibrated camera poses
and `Depth-Anything-V2-Metric-Indoor-Small` depth maps, writing binary `.npz` (`float16`
or `float32` XYZ + `uint8` RGB) for Stage 4 — skipping 2,500-iteration 3DGS on the volume path.

Handles textureless foods (white rice, tofu, soup, yogurt) far better than SIFT-only geometry.
Note: metric scale MUST still be provided by Tier 1 (ArUco / ID-1 card) or Tier 2
(plate-rim anchor fused with DAv2-Small depth) in `scale.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.pipeline_c.colmap_io import parse_cameras_txt, parse_images_txt
from app.pipeline_c.stage3_gsplat import load_sparse_points_txt
from app.pipeline_c.metric_depth import (
    collect_foreground_colmap_depths,
    predict_depth_maps_meters,
    trimmed_median,
)


def run_tsdf_reconstruction(
    images_dir: Path,
    colmap_dir: Path,
    out_npz: Path,
    scale_json: Path,
    *,
    max_keyframes: int = 12,
    voxel_length_m: float = 0.004,
    sdf_trunc_m: float = 0.025,
    max_points: int = 150_000,
) -> Path:
    """Fuse Apache-2.0 metric depth maps across calibrated poses into a binary `.npz` cloud."""
    import numpy as np  # type: ignore
    import open3d as o3d  # type: ignore
    from PIL import Image  # type: ignore

    txt_dir = colmap_dir / "sparse_txt"
    cameras = parse_cameras_txt(txt_dir / "cameras.txt")
    poses = parse_images_txt(txt_dir / "images.txt")
    if len(poses) < 2:
        raise RuntimeError(f"Need at least 2 calibrated poses for TSDF fusion, found {len(poses)}.")

    scale_meta = json.loads(scale_json.read_text(encoding="utf-8"))
    cm_per_unit = float(scale_meta.get("cm_per_colmap_unit", 10.0))
    m_per_unit = cm_per_unit / 100.0

    pose_names = sorted(poses.keys())
    step = max(1, len(pose_names) // max_keyframes)
    selected_names = pose_names[::step][:max_keyframes]

    depth_maps_m = predict_depth_maps_meters(images_dir, selected_names)
    if not depth_maps_m:
        raise RuntimeError("No depth maps could be predicted for TSDF fusion.")

    fg_obs: dict[str, list[tuple[float, float, float]]] = {}
    points3d_path = txt_dir / "points3D.txt"
    if points3d_path.exists():
        pts_xyz, _ = load_sparse_points_txt(points3d_path)
        fg_obs = collect_foreground_colmap_depths(
            cameras,
            poses,
            pts_xyz,
            max_keyframes=len(selected_names),
            roi_margin=0.05,
        )

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length_m,
        sdf_trunc=sdf_trunc_m,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    for name in selected_names:
        if name not in depth_maps_m:
            continue
        pose = poses[name]
        cam = cameras.get(pose.camera_id)
        if cam is None:
            continue
        depth_np, w, h = depth_maps_m[name]
        depth_clean = np.where(np.isfinite(depth_np), depth_np, 0.0)
        obs_list = fg_obs.get(name, [])
        if len(obs_list) >= 6:
            ratios: list[float] = []
            for u, v, zc in obs_list:
                px = max(0, min(w - 1, int(round(u * (w / float(cam.width))))))
                py = max(0, min(h - 1, int(round(v * (h / float(cam.height))))))
                d_pred = float(depth_clean[py, px])
                if d_pred > 0.05:
                    ratios.append((zc * m_per_unit) / d_pred)
            if len(ratios) >= 6:
                scale_adj = max(0.4, min(2.5, trimmed_median(ratios, trim_fraction=0.25)))
                depth_clean = depth_clean * scale_adj

        rgb_np = np.ascontiguousarray(
            np.asarray(Image.open(images_dir / name).convert("RGB").resize((w, h)), dtype=np.uint8)
        )
        depth_mm = np.ascontiguousarray(
            np.clip(depth_clean * 1000.0, 0.0, 65535.0).astype(np.uint16)
        )

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb_np),
            o3d.geometry.Image(depth_mm),
            depth_scale=1000.0,
            depth_trunc=2.5,
            convert_rgb_to_intensity=False,
        )

        sx = w / float(cam.width)
        sy = h / float(cam.height)
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            w, h, cam.fx * sx, cam.fy * sy, cam.cx * sx, cam.cy * sy
        )

        R = np.asarray(pose.rotation_matrix(), dtype=np.float64)
        t = np.asarray(pose.t, dtype=np.float64) * m_per_unit
        extrinsic = np.eye(4, dtype=np.float64)
        extrinsic[:3, :3] = R
        extrinsic[:3, 3] = t
        volume.integrate(rgbd, intrinsic, extrinsic)

    pcd = volume.extract_point_cloud()
    pts_m = np.asarray(pcd.points, dtype=np.float64)
    cols = np.clip(np.round(np.asarray(pcd.colors, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)

    if len(pts_m) == 0:
        raise RuntimeError("TSDF volume produced zero surface points.")

    if len(pts_m) > max_points:
        stride = max(1, len(pts_m) // max_points)
        pts_m = pts_m[::stride][:max_points]
        cols = cols[::stride][:max_points]

    # Convert back to COLMAP-scaled coordinates so Stage 4's `scale_json` contract stays uniform
    pts_colmap = (pts_m / max(m_per_unit, 1e-6)).astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_npz), xyz=pts_colmap, rgb=cols)
    meta = {
        "engine": "tsdf_dav2_small",
        "license": "Apache-2.0",
        "views_fused": len(depth_maps_m),
        "points_exported": int(len(pts_colmap)),
    }
    (out_npz.parent / "tsdf_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_npz


def main() -> None:
    parser = argparse.ArgumentParser(description="Engine A: Pose + DAv2-Small + Open3D TSDF fusion.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--colmap-dir", type=Path, required=True)
    parser.add_argument("--scale-json", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--max-keyframes", type=int, default=12)
    args = parser.parse_args()

    out = run_tsdf_reconstruction(
        args.images_dir,
        args.colmap_dir,
        args.out_npz,
        args.scale_json,
        max_keyframes=args.max_keyframes,
    )
    print(f"[Engine A TSDF] Exported dense surface cloud to {out}")


if __name__ == "__main__":
    main()
