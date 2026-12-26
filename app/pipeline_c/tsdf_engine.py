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

from typing import Optional

from app.pipeline_c.colmap_io import parse_cameras_txt, parse_images_txt
from app.pipeline_c.stage3_gsplat import load_sparse_points_txt
from app.pipeline_c.metric_depth import (
    collect_foreground_colmap_depths,
    predict_depth_maps_meters,
    trimmed_median,
)


def _backproject_rgbd_to_world(
    depth_m,
    rgb_np,
    cam,
    pose,
    m_per_unit: float,
    *,
    stride: int = 4,
    min_depth_m: float = 0.05,
    max_depth_m: float = 3.0,
):
    """Lift valid aligned RGB-D pixels into world coordinates (meters) via camera pose."""
    import numpy as np  # type: ignore

    h, w = depth_m.shape[:2]
    sx = w / float(cam.width)
    sy = h / float(cam.height)
    fx = cam.fx * sx
    fy = cam.fy * sy
    cx = cam.cx * sx
    cy = cam.cy * sy

    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth_m[0:h:stride, 0:w:stride].astype(np.float64)
    valid = np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.uint8)

    zv = z[valid]
    uv = us[valid].astype(np.float64)
    vv = vs[valid].astype(np.float64)
    xc = (uv - cx) / max(fx, 1e-6) * zv
    yc = (vv - cy) / max(fy, 1e-6) * zv
    pts_cam = np.stack([xc, yc, zv], axis=1)

    R = np.asarray(pose.rotation_matrix(), dtype=np.float64)
    t = np.asarray(pose.t, dtype=np.float64) * m_per_unit
    pts_world = (pts_cam - t) @ R
    cols = rgb_np[0:h:stride, 0:w:stride][valid].astype(np.uint8)
    return pts_world, cols


def _filter_depth_edges(depth_m, rel_grad_thresh: float = 0.04):
    """Zero out flying depth-edge pixels and suppress monocular depth jitter that causes ghost canopies."""
    import numpy as np  # type: ignore

    d = np.asarray(depth_m, dtype=np.float32).copy()
    d[~np.isfinite(d)] = 0.0
    try:
        import cv2  # type: ignore

        d = cv2.medianBlur(d, 3)
        d = cv2.bilateralFilter(d, 5, 0.03, 4.0)
    except Exception:
        pass

    dx = np.zeros_like(d)
    dy = np.zeros_like(d)
    dx[:, 1:-1] = np.maximum(np.abs(d[:, 1:-1] - d[:, :-2]), np.abs(d[:, 1:-1] - d[:, 2:]))
    dy[1:-1, :] = np.maximum(np.abs(d[1:-1, :] - d[:-2, :]), np.abs(d[1:-1, :] - d[2:, :]))
    grad = np.maximum(dx, dy)
    edge_mask = (d > 0.0) & (grad > (rel_grad_thresh * np.maximum(d, 0.05)))
    d[edge_mask] = 0.0
    return d


def compute_food_centered_tsdf_roi(
    pts_m_sparse,
    cameras: dict,
    poses: dict,
    selected_names: list[str],
    z_med_m: float,
    m_per_unit: float,
    *,
    food_box_2d: Optional[list[float]] = None,
    plate_box_2d: Optional[list[float]] = None,
    ref_image_name: Optional[str] = None,
    resolution: int = 256,
) -> tuple[object, float, float, float]:
    """Compute a tight ~28-38 cm food-centered TSDF cube (~1.1-1.5 mm voxels, ~5 mm trunc)."""
    import numpy as np  # type: ignore

    if ref_image_name and ref_image_name in poses:
        ref_name = ref_image_name
    elif selected_names:
        ref_name = selected_names[len(selected_names) // 2]
    else:
        ref_name = sorted(poses.keys())[len(poses) // 2]

    roi_box = food_box_2d if (food_box_2d and len(food_box_2d) == 4) else plate_box_2d
    center_m = None
    box_len = None

    if roi_box is not None and ref_name in poses:
        ref_pose = poses[ref_name]
        ref_cam = cameras.get(ref_pose.camera_id)
        if ref_cam is not None:
            ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in roi_box]
            bw = max(xmax - xmin, 0.05)
            bh = max(ymax - ymin, 0.05)
            # Pad by +25% so the surrounding plate ring stays inside the high-res TSDF cube
            u0, u1 = max(0.0, xmin - 0.25 * bw), min(1.0, xmax + 0.25 * bw)
            v0, v1 = max(0.0, ymin - 0.25 * bh), min(1.0, ymax + 0.25 * bh)

            R_ref = np.asarray(ref_pose.rotation_matrix(), dtype=np.float64)
            t_ref = np.asarray(ref_pose.t, dtype=np.float64) * m_per_unit

            if pts_m_sparse is not None and len(pts_m_sparse) > 0:
                cam_pts = pts_m_sparse @ R_ref.T + t_ref
                zc = cam_pts[:, 2]
                front = zc > 0.05
                if np.any(front):
                    inv_z = np.zeros_like(zc)
                    inv_z[front] = 1.0 / zc[front]
                    un = (ref_cam.fx * (cam_pts[:, 0] * inv_z) + ref_cam.cx) / float(ref_cam.width)
                    vn = (ref_cam.fy * (cam_pts[:, 1] * inv_z) + ref_cam.cy) / float(ref_cam.height)
                    in_roi = front & (un >= u0) & (un <= u1) & (vn >= v0) & (vn <= v1)
                    if int(in_roi.sum()) >= 12:
                        roi_pts = pts_m_sparse[in_roi]
                        center_m = np.median(roi_pts, axis=0)
                        roi_dists = np.linalg.norm(roi_pts - center_m, axis=1)
                        box_len = float(np.clip(np.percentile(roi_dists, 90) * 2.6, 0.45, 0.70))

            if center_m is None:
                # Ray-cast through the center of `roi_box` at median foreground depth
                uc = 0.5 * (xmin + xmax) * float(ref_cam.width)
                vc = 0.5 * (ymin + ymax) * float(ref_cam.height)
                xc = (uc - ref_cam.cx) / max(ref_cam.fx, 1e-6) * z_med_m
                yc = (vc - ref_cam.cy) / max(ref_cam.fy, 1e-6) * z_med_m
                cam_pt = np.array([xc, yc, z_med_m], dtype=np.float64)
                center_m = (cam_pt - t_ref) @ R_ref
                box_len = 0.50

    if center_m is None:
        if pts_m_sparse is not None and len(pts_m_sparse) > 0:
            center_m = np.median(pts_m_sparse, axis=0)
            dists = np.linalg.norm(pts_m_sparse - center_m, axis=1)
            box_len = float(np.clip(np.percentile(dists, 85) * 2.2, 0.32, 0.90))
        else:
            mid_pose = poses[ref_name]
            R_mid = np.asarray(mid_pose.rotation_matrix(), dtype=np.float64)
            t_mid = np.asarray(mid_pose.t, dtype=np.float64) * m_per_unit
            cam_pt = np.array([0.0, 0.0, z_med_m], dtype=np.float64)
            center_m = (cam_pt - t_mid) @ R_mid
            box_len = float(np.clip(z_med_m * 1.1, 0.32, 0.90))

    assert box_len is not None
    eff_voxel_m = box_len / float(resolution)
    # 25 mm minimum truncation ensures monocular DAv2-Small depth jitter across orbit views
    # averages into ONE clean surface instead of tearing into multi-layer floating spikes
    eff_sdf_trunc_m = max(eff_voxel_m * 10.0, 0.025)
    return center_m, box_len, eff_voxel_m, eff_sdf_trunc_m


def _fit_robust_affine_depth(d_pred_list: list[float], z_true_list: list[float]) -> tuple[float, float]:
    """Robust 4-step trimmed least-squares fit `z_true = a * d_pred + b` with scale-only fallback."""
    import numpy as np  # type: ignore

    x = np.asarray(d_pred_list, dtype=np.float64)
    y = np.asarray(z_true_list, dtype=np.float64)
    if len(x) == 0:
        return 1.0, 0.0
    ratios = [float(yi / xi) for xi, yi in zip(x.tolist(), y.tolist()) if xi > 1e-4 and yi > 0.0]
    fallback_a = max(0.05, min(25.0, trimmed_median(ratios, trim_fraction=0.25))) if ratios else 1.0
    if len(x) < 12 or float(np.std(x)) < 1e-4:
        return fallback_a, 0.0

    mask = np.ones(len(x), dtype=bool)
    a, b = fallback_a, 0.0
    for _ in range(4):
        xm, ym = x[mask], y[mask]
        if len(xm) < 8 or float(np.std(xm)) < 1e-4:
            break
        A = np.stack([xm, np.ones_like(xm)], axis=1)
        sol, _, _, _ = np.linalg.lstsq(A, ym, rcond=None)
        if float(sol[0]) > 0.05:
            a, b = float(sol[0]), float(sol[1])
        res = np.abs(y - (a * x + b))
        thr = float(np.percentile(res, 75))
        mask = res <= max(thr, 0.005)
    return max(0.05, min(25.0, a)), float(b)


def run_tsdf_reconstruction(
    images_dir: Path,
    colmap_dir: Path,
    out_npz: Path,
    scale_json: Path,
    *,
    max_keyframes: int = 16,
    voxel_length_m: float = 0.004,
    sdf_trunc_m: float = 0.025,
    max_points: int = 150_000,
    food_box_2d: Optional[list[float]] = None,
    plate_box_2d: Optional[list[float]] = None,
    ref_image_name: Optional[str] = None,
    food_masks_by_image: Optional[dict[str, object]] = None,
    plate_masks_by_image: Optional[dict[str, object]] = None,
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

    selected_poses = {n: poses[n] for n in selected_names if n in poses}
    fg_obs: dict[str, list[tuple[float, float, float]]] = {}
    points3d_path = txt_dir / "points3D.txt"
    if points3d_path.exists():
        pts_xyz, _ = load_sparse_points_txt(points3d_path)
        fg_obs = collect_foreground_colmap_depths(
            cameras,
            selected_poses,
            pts_xyz,
            max_keyframes=len(selected_poses),
            roi_margin=0.05,
        )

    # First pass: compute scene-wide and per-frame affine depth-to-COLMAP alignment (z = a * d + b)
    all_d: list[float] = []
    all_z: list[float] = []
    frame_pairs_map: dict[str, tuple[list[float], list[float]]] = {}
    aligned_fg_depths_m: list[float] = []
    for name in selected_names:
        if name not in depth_maps_m:
            continue
        pose = poses[name]
        cam = cameras.get(pose.camera_id)
        if cam is None:
            continue
        depth_np, w, h = depth_maps_m[name]
        obs_list = fg_obs.get(name, [])
        xs: list[float] = []
        ys: list[float] = []
        for u, v, zc in obs_list:
            px = max(0, min(w - 1, int(round(u * (w / float(cam.width))))))
            py = max(0, min(h - 1, int(round(v * (h / float(cam.height))))))
            d_pred = float(depth_np[py, px])
            if np.isfinite(d_pred) and d_pred > 0.05 and zc > 0.01:
                z_m = zc * m_per_unit
                xs.append(d_pred)
                ys.append(z_m)
                all_d.append(d_pred)
                all_z.append(z_m)
                aligned_fg_depths_m.append(z_m)
        frame_pairs_map[name] = (xs, ys)

    global_depth_scale, global_depth_shift_m = (
        _fit_robust_affine_depth(all_d, all_z)
        if len(all_d) >= 6
        else (1.0, 0.0)
    )

    if aligned_fg_depths_m:
        z_med_m = max(0.15, trimmed_median(aligned_fg_depths_m, trim_fraction=0.2))
    else:
        sample_meds = [
            float(np.median(d[np.isfinite(d) & (d > 0.05)]) * global_depth_scale)
            for d, _, _ in depth_maps_m.values()
            if np.any(np.isfinite(d) & (d > 0.05))
        ]
        z_med_m = max(0.15, float(np.median(sample_meds))) if sample_meds else 0.45

    # Food-centered high-resolution UniformTSDFVolume(256) (~1.1-1.5 mm voxels, ~5 mm trunc)
    pts_xyz_sparse: list[list[float]] = []
    if points3d_path.exists():
        pts_xyz_sparse, _ = load_sparse_points_txt(points3d_path)
    pts_m_sparse = (
        np.asarray(pts_xyz_sparse, dtype=np.float64) * m_per_unit
        if pts_xyz_sparse
        else None
    )
    resolution = 256
    center_m, box_len, eff_voxel_m, eff_sdf_trunc_m = compute_food_centered_tsdf_roi(
        pts_m_sparse,
        cameras,
        poses,
        selected_names,
        z_med_m,
        m_per_unit,
        food_box_2d=food_box_2d,
        plate_box_2d=plate_box_2d,
        ref_image_name=ref_image_name,
        resolution=resolution,
    )
    eff_depth_trunc_m = max(2.5, z_med_m * 4.5)
    origin_m = (center_m - (box_len / 2.0)).tolist()

    volume = o3d.pipelines.integration.UniformTSDFVolume(
        length=box_len,
        resolution=resolution,
        sdf_trunc=eff_sdf_trunc_m,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=origin_m,
    )

    prepared_frames: list[tuple[str, object, object, object, object]] = []
    for name in selected_names:
        if name not in depth_maps_m:
            continue
        pose = poses[name]
        cam = cameras.get(pose.camera_id)
        if cam is None:
            continue
        depth_np, w, h = depth_maps_m[name]
        xs, ys = frame_pairs_map.get(name, ([], []))
        if len(xs) >= 15:
            raw_fa, raw_fb = _fit_robust_affine_depth(xs, ys)
            lo_s = 0.5 * global_depth_scale
            hi_s = 1.8 * global_depth_scale
            fa = max(lo_s, min(hi_s, raw_fa))
            if fa != raw_fa:
                fb = float(np.median(np.asarray(ys, dtype=np.float64) - fa * np.asarray(xs, dtype=np.float64)))
            else:
                fb = raw_fb
        else:
            fa, fb = global_depth_scale, global_depth_shift_m
        depth_aligned = np.where(
            np.isfinite(depth_np) & (depth_np > 0.05),
            np.maximum(0.05, fa * depth_np + fb),
            0.0,
        ).astype(np.float32)
        depth_clean = _filter_depth_edges(depth_aligned, rel_grad_thresh=0.04)

        # Zero out background depth outside dilated (plate_mask | food_mask) so glass tables
        # and background clutter below the table never inject depth spikes into the TSDF volume.
        if food_masks_by_image or plate_masks_by_image:
            fm = food_masks_by_image.get(name) if food_masks_by_image else None
            pm = plate_masks_by_image.get(name) if plate_masks_by_image else None
            if fm is not None or pm is not None:
                try:
                    import cv2  # type: ignore

                    keep_mask = np.zeros((h, w), dtype=np.uint8)
                    for m_obj in (fm, pm):
                        if m_obj is None:
                            continue
                        m_u8 = np.asarray(m_obj, dtype=np.uint8)
                        if m_u8.shape[:2] != (h, w):
                            m_u8 = cv2.resize(m_u8, (w, h), interpolation=cv2.INTER_NEAREST)
                        keep_mask |= (m_u8 > 0).astype(np.uint8)
                    if float(keep_mask.mean()) >= 0.01:
                        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
                        keep_dil = cv2.dilate(keep_mask, k_dil, iterations=1) > 0
                        depth_clean = np.where(keep_dil, depth_clean, 0.0).astype(np.float32)
                except Exception:
                    pass

        rgb_np = np.ascontiguousarray(
            np.asarray(Image.open(images_dir / name).convert("RGB").resize((w, h)), dtype=np.uint8)
        )
        depth_mm = np.ascontiguousarray(
            np.clip(depth_clean * 1000.0, 0.0, 65535.0).astype(np.uint16)
        )
        prepared_frames.append((name, depth_clean, rgb_np, cam, pose))

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb_np),
            o3d.geometry.Image(depth_mm),
            depth_scale=1000.0,
            depth_trunc=eff_depth_trunc_m,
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
    tsdf_points = int(len(pts_m))
    fallback_used: str | None = None

    # Extract true 3D Marching Cubes surface mesh directly from the TSDF volume (FT-02)
    mesh_verts_colmap = None
    mesh_cols = None
    mesh_faces = None
    if tsdf_points >= 500:
        try:
            tri_mesh = volume.extract_triangle_mesh()
            if len(tri_mesh.triangles) > 80_000:
                tri_mesh = tri_mesh.simplify_quadric_decimation(target_number_of_triangles=80_000)
            mv = np.asarray(tri_mesh.vertices, dtype=np.float64)
            mf = np.asarray(tri_mesh.triangles, dtype=np.int32)
            if len(mv) >= 4 and len(mf) >= 4:
                if tri_mesh.has_vertex_colors():
                    mc = np.clip(
                        np.round(np.asarray(tri_mesh.vertex_colors, dtype=np.float64) * 255.0),
                        0,
                        255,
                    ).astype(np.uint8)
                else:
                    mc = np.full((len(mv), 3), (230, 222, 205), dtype=np.uint8)
                mesh_verts_colmap = (mv / max(m_per_unit, 1e-6)).astype(np.float32)
                mesh_cols = mc
                mesh_faces = mf
        except Exception:
            mesh_verts_colmap = None
            mesh_cols = None
            mesh_faces = None

    if tsdf_points < 500:
        bp_pts_list = []
        bp_cols_list = []
        for _, depth_clean, rgb_np, cam, pose in prepared_frames:
            pw, cw = _backproject_rgbd_to_world(
                depth_clean,
                rgb_np,
                cam,
                pose,
                m_per_unit,
                stride=4,
                min_depth_m=0.05,
                max_depth_m=eff_depth_trunc_m,
            )
            if len(pw) > 0:
                bp_pts_list.append(pw)
                bp_cols_list.append(cw)
        if bp_pts_list:
            bp_pcd = o3d.geometry.PointCloud()
            bp_pcd.points = o3d.utility.Vector3dVector(np.concatenate(bp_pts_list, axis=0))
            bp_pcd.colors = o3d.utility.Vector3dVector(
                np.concatenate(bp_cols_list, axis=0).astype(np.float64) / 255.0
            )
            bp_pcd = bp_pcd.voxel_down_sample(eff_voxel_m)
            pts_m = np.asarray(bp_pcd.points, dtype=np.float64)
            cols = np.clip(np.round(np.asarray(bp_pcd.colors, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
            fallback_used = "multiview_rgbd_backprojection"

    if len(pts_m) == 0:
        raise RuntimeError("TSDF volume and RGB-D back-projection produced zero surface points.")

    if len(pts_m) > max_points:
        stride = max(1, len(pts_m) // max_points)
        pts_m = pts_m[::stride][:max_points]
        cols = cols[::stride][:max_points]

    # Convert back to COLMAP-scaled coordinates so Stage 4's `scale_json` contract stays uniform
    pts_colmap = (pts_m / max(m_per_unit, 1e-6)).astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, object] = {"xyz": pts_colmap, "rgb": cols}
    if mesh_verts_colmap is not None and mesh_cols is not None and mesh_faces is not None:
        save_kwargs["mesh_xyz"] = mesh_verts_colmap
        save_kwargs["mesh_rgb"] = mesh_cols
        save_kwargs["mesh_faces"] = mesh_faces
    np.savez_compressed(str(out_npz), **save_kwargs)
    meta = {
        "engine": "tsdf_dav2_small",
        "license": "Apache-2.0",
        "open3d_cuda": bool(hasattr(o3d, "core") and o3d.core.cuda.is_available()),
        "views_fused": len(prepared_frames),
        "z_med_m": round(z_med_m, 4),
        "global_depth_scale": round(global_depth_scale, 4),
        "global_depth_shift_m": round(global_depth_shift_m, 4),
        "box_len_m": round(box_len, 4),
        "eff_voxel_m": round(eff_voxel_m, 5),
        "eff_sdf_trunc_m": round(eff_sdf_trunc_m, 5),
        "tsdf_points": tsdf_points,
        "tsdf_mesh_faces": int(len(mesh_faces)) if mesh_faces is not None else 0,
        "points_exported": int(len(pts_colmap)),
        "fallback": fallback_used,
    }
    print(
        f"[Engine A TSDF] views={meta['views_fused']} z_med={meta['z_med_m']}m "
        f"scale={meta['global_depth_scale']} voxel={meta['eff_voxel_m']}m "
        f"tsdf_pts={tsdf_points} exported={meta['points_exported']} fallback={fallback_used}"
    )
    (out_npz.parent / "tsdf_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_npz


def main() -> None:
    parser = argparse.ArgumentParser(description="Engine A: Pose + DAv2-Small + Open3D TSDF fusion.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--colmap-dir", type=Path, required=True)
    parser.add_argument("--scale-json", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--max-keyframes", type=int, default=16)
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
