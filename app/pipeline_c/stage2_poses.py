"""Stage 2: COLMAP sparse Structure-from-Motion + multi-view ArUco metric scale recovery.

Uses sequential matching and capped SIFT features (2048) to stay lightweight on both
local GPUs and Google Colab Pro. Skips COLMAP dense MVS intentionally because `gsplat`
only needs sparse camera poses + sparse 3D points.

Standalone invocation:
    python -m app.pipeline_c.stage2_poses --images-dir frames/ --work-dir colmap/ --reference-cm 5.0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Optional

from app.pipeline_c.colmap_io import (
    CameraIntrinsics,
    CameraPose,
    parse_cameras_txt,
    parse_images_txt,
)
from app.pipeline_c.metric_depth import recover_zero_card_metric_scale
from app.pipeline_c.stage3_gsplat import load_sparse_points_txt


def _solve_smallest_eigenvector_4x4(ata: list[list[float]]) -> list[float]:
    """Compute the unit eigenvector for the smallest eigenvalue of a 4x4 symmetric matrix.

    Uses cyclic Jacobi rotations (pure Python, zero external dependencies) so Stage 2
    triangulation tests run identically on local Windows and Google Colab Pro.
    """
    a = [row[:] for row in ata]
    v = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]

    for _ in range(50):
        # Find largest off-diagonal entry
        p, q, max_val = 0, 1, abs(a[0][1])
        for i in range(4):
            for j in range(i + 1, 4):
                if abs(a[i][j]) > max_val:
                    p, q, max_val = i, j, abs(a[i][j])
        if max_val < 1e-12:
            break

        diff = a[q][q] - a[p][p]
        if abs(diff) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * a[p][q], diff)
        c = math.cos(theta)
        s = math.sin(theta)

        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0

        for k in range(4):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq

        for k in range(4):
            vkp, vkq = v[k][p], v[k][q]
            v[k][p] = c * vkp - s * vkq
            v[k][q] = s * vkp + c * vkq

    min_idx = min(range(4), key=lambda idx: a[idx][idx])
    return [v[row][min_idx] for row in range(4)]


def triangulate_point_dlt(
    observations: list[tuple[list[list[float]], tuple[float, float]]],
) -> tuple[float, float, float]:
    """Triangulate a 3D point from >=2 calibrated (P_3x4, (u, v)) pixel observations via DLT."""
    if len(observations) < 2:
        raise ValueError("At least 2 camera views are required to triangulate a 3D point.")

    rows: list[list[float]] = []
    for P, (u, v) in observations:
        rows.append([u * P[2][j] - P[0][j] for j in range(4)])
        rows.append([v * P[2][j] - P[1][j] for j in range(4)])

    # Build 4x4 normal matrix A^T A
    ata = [[0.0] * 4 for _ in range(4)]
    for r in rows:
        for i in range(4):
            for j in range(4):
                ata[i][j] += r[i] * r[j]

    X = _solve_smallest_eigenvector_4x4(ata)
    w = X[3]
    if abs(w) < 1e-12:
        raise RuntimeError("Degenerate triangulation (point at infinity).")
    return (X[0] / w, X[1] / w, X[2] / w)


def _dist3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def estimate_scale_from_aruco_observations(
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    marker_corners_by_image: dict[str, list[tuple[float, float]]],
    reference_cm: float = 5.0,
    marker_id: int = 0,
) -> dict:
    """Triangulate the 4 corners of an ArUco square across calibrated frames to recover cm/unit."""
    valid_views: list[tuple[list[list[float]], list[tuple[float, float]]]] = []
    for img_name, corners in marker_corners_by_image.items():
        pose = poses.get(img_name)
        if pose is None or len(corners) != 4:
            continue
        cam = cameras.get(pose.camera_id)
        if cam is None:
            continue
        valid_views.append((cam.projection_matrix(pose), corners))

    if len(valid_views) < 2:
        return {
            "method": "fallback_uncalibrated",
            "marker_id": marker_id,
            "views_used": len(valid_views),
            "reference_cm": reference_cm,
            "colmap_edge_length": None,
            "cm_per_colmap_unit": round(reference_cm / 0.5, 4),
            "warning": "Fewer than 2 COLMAP-calibrated frames detected the ArUco marker.",
        }

    corners_3d: list[tuple[float, float, float]] = []
    for corner_idx in range(4):
        obs = [(P, corners[corner_idx]) for P, corners in valid_views]
        corners_3d.append(triangulate_point_dlt(obs))

    edges = [
        _dist3d(corners_3d[0], corners_3d[1]),
        _dist3d(corners_3d[1], corners_3d[2]),
        _dist3d(corners_3d[2], corners_3d[3]),
        _dist3d(corners_3d[3], corners_3d[0]),
    ]
    median_edge = statistics.median(edges)
    if median_edge <= 1e-6:
        raise RuntimeError("Triangulated ArUco marker edge length is near zero.")

    cm_per_unit = reference_cm / median_edge
    return {
        "method": "aruco_triangulation",
        "marker_id": marker_id,
        "views_used": len(valid_views),
        "reference_cm": reference_cm,
        "colmap_edge_length": round(median_edge, 6),
        "cm_per_colmap_unit": round(cm_per_unit, 6),
        "edge_lengths_colmap": [round(e, 6) for e in edges],
    }


def estimate_scale_from_plate_rim(
    points_xyz: list[list[float]],
    plate_diameter_cm: float,
) -> Optional[dict]:
    """Tier 2 geometric anchor: estimate `cm_per_colmap_unit` from detected plate rim diameter.

    Fits the 95th-percentile radial footprint of points near the dominant horizontal plane
    against the user-selected plate diameter (`S=20`, `M=25`, `L=28` cm).
    """
    if len(points_xyz) < 20 or plate_diameter_cm <= 5.0:
        return None
    xs = sorted(p[0] for p in points_xyz)
    ys = sorted(p[1] for p in points_xyz)
    n = len(points_xyz)
    lo = int(0.05 * (n - 1))
    hi = int(0.95 * (n - 1))
    cx = 0.5 * (xs[lo] + xs[hi])
    cy = 0.5 * (ys[lo] + ys[hi])
    radii = sorted(math.hypot(p[0] - cx, p[1] - cy) for p in points_xyz)
    r95 = radii[min(n - 1, int(0.95 * (n - 1)))]
    if r95 <= 1e-4:
        return None
    est_diameter_colmap = 2.0 * r95
    cm_per_unit = plate_diameter_cm / est_diameter_colmap
    return {
        "method": "plate_rim_anchor",
        "plate_diameter_cm": round(plate_diameter_cm, 1),
        "colmap_diameter": round(est_diameter_colmap, 5),
        "cm_per_colmap_unit": round(cm_per_unit, 6),
    }


def estimate_scale_from_2d_plate_box(
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    points_xyz: list[list[float]],
    image_name: str,
    plate_box_2d: list[float],
    plate_diameter_cm: float,
) -> Optional[dict]:
    """Recover metric scale via pinhole projection of Gemini's 2D plate rim bounding box.

    Avoids background/table inflation of 3D `r95` by projecting only COLMAP points inside the
    detected plate rim box `[ymin, xmin, ymax, xmax]` (0..1000 normalized) to get `z_plate`.
    """
    if plate_diameter_cm <= 5.0 or not plate_box_2d or len(plate_box_2d) != 4:
        return None
    pose = poses.get(image_name)
    if pose is None:
        return None
    cam = cameras.get(pose.camera_id)
    if cam is None:
        return None

    ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in plate_box_2d]
    if ymax <= ymin or xmax <= xmin:
        return None

    w_px = (xmax - xmin) * float(cam.width)
    h_px = (ymax - ymin) * float(cam.height)
    plate_major_px = max(w_px, h_px)
    if plate_major_px < 20.0:
        return None

    pt_step = max(1, len(points_xyz) // 4000) if points_xyz else 1
    sampled_pts = points_xyz[::pt_step]
    R = pose.rotation_matrix()
    tx, ty, tz = pose.t
    u_min = xmin * float(cam.width)
    u_max = xmax * float(cam.width)
    v_min = ymin * float(cam.height)
    v_max = ymax * float(cam.height)

    zcs: list[float] = []
    for x, y, z in sampled_pts:
        zc = R[2][0] * x + R[2][1] * y + R[2][2] * z + tz
        if zc <= 0.05:
            continue
        xc = R[0][0] * x + R[0][1] * y + R[0][2] * z + tx
        yc = R[1][0] * x + R[1][1] * y + R[1][2] * z + ty
        u = cam.fx * (xc / zc) + cam.cx
        v = cam.fy * (yc / zc) + cam.cy
        if u_min <= u <= u_max and v_min <= v <= v_max:
            zcs.append(zc)

    if len(zcs) < 6:
        return None

    zcs.sort()
    n = len(zcs)
    lo = int(0.25 * n)
    hi = max(lo + 1, n - lo)
    z_plate = float(statistics.median(zcs[lo:hi]))
    f_eff = max(cam.fx, cam.fy, 1.0)
    plate_diam_colmap = (plate_major_px / f_eff) * z_plate
    if plate_diam_colmap <= 1e-5:
        return None

    cm_per_unit = plate_diameter_cm / plate_diam_colmap
    return {
        "method": "plate_box_anchor",
        "plate_diameter_cm": round(plate_diameter_cm, 1),
        "plate_major_px": round(plate_major_px, 1),
        "z_plate_colmap": round(z_plate, 4),
        "samples_in_plate": n,
        "cm_per_colmap_unit": round(cm_per_unit, 6),
    }


def fuse_plate_and_depth_scale(
    plate_meta: Optional[dict],
    depth_meta: Optional[dict],
) -> Optional[dict]:
    """Inverse-variance fusion of Tier 2 plate-rim anchor (σ≈10%) and DAv2-Small depth (σ≈14%)."""
    if plate_meta and depth_meta and depth_meta.get("method") == "metric_depth_ai":
        s_plate = float(plate_meta["cm_per_colmap_unit"])
        s_depth = float(depth_meta["cm_per_colmap_unit"])
        if s_plate > 0 and s_depth > 0:
            ratio = s_depth / s_plate
            if 0.55 <= ratio <= 1.8:
                # Inverse-variance weights: plate (1/0.10^2 = 100), depth (1/0.14^2 ≈ 51)
                w_p, w_d = 100.0, 51.0
                fused = math.exp((w_p * math.log(s_plate) + w_d * math.log(s_depth)) / (w_p + w_d))
                return {
                    "method": "plate_depth_fusion",
                    "plate_diameter_cm": plate_meta.get("plate_diameter_cm"),
                    "plate_cm_per_unit": round(s_plate, 6),
                    "depth_cm_per_unit": round(s_depth, 6),
                    "cm_per_colmap_unit": round(fused, 6),
                }
            if ratio > 1.8:
                # Background table/room points often inflate r95 far past the physical plate rim;
                # prefer monocular metric depth over a severely shrunken plate-rim scale.
                return {**depth_meta, "plate_override_reason": "background_inflated_plate_radius"}
            # Large disagreement in opposite direction: trust explicit plate anchor
            return plate_meta
    return plate_meta or depth_meta


def estimate_scale_from_id1_card_corners(
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    card_corners_by_image: dict[str, list[tuple[float, float]]],
) -> Optional[dict]:
    """Tier 1 scale recovery from an ISO/IEC 7810 ID-1 card (8.56 cm x 5.398 cm)."""
    ID1_LONG_CM = 8.56
    ID1_SHORT_CM = 5.398
    valid_views: list[tuple[list[list[float]], list[tuple[float, float]]]] = []
    for img_name, corners in card_corners_by_image.items():
        pose = poses.get(img_name)
        cam = cameras.get(pose.camera_id) if pose else None
        if pose is None or cam is None or len(corners) != 4:
            continue
        valid_views.append((cam.projection_matrix(pose), corners))
    if len(valid_views) < 2:
        return None
    corners_3d = [triangulate_point_dlt([(P, c[idx]) for P, c in valid_views]) for idx in range(4)]
    edges = sorted(_dist3d(corners_3d[i], corners_3d[(i + 1) % 4]) for i in range(4))
    short_edge = (edges[0] + edges[1]) / 2.0
    long_edge = (edges[2] + edges[3]) / 2.0
    if short_edge <= 1e-6 or long_edge <= 1e-6:
        return None
    aspect = long_edge / short_edge
    if not (1.35 <= aspect <= 1.85):  # ID-1 aspect ratio = 1.586
        return None
    cm_per_unit = 0.5 * (ID1_LONG_CM / long_edge + ID1_SHORT_CM / short_edge)
    return {
        "method": "id1_card",
        "views_used": len(valid_views),
        "aspect_ratio": round(aspect, 3),
        "cm_per_colmap_unit": round(cm_per_unit, 6),
    }


def detect_aruco_corners_in_folder(
    images_dir: Path,
    target_marker_id: int = 0,
) -> dict[str, list[tuple[float, float]]]:
    """Detect DICT_4X4_50 ArUco marker corners with sub-pixel refinement."""
    try:
        import cv2  # type: ignore
    except ImportError:
        return {}

    if not hasattr(cv2, "aruco"):
        return {}

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX") and hasattr(params, "cornerRefinementMethod"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, params) if hasattr(cv2.aruco, "ArucoDetector") else None

    detected: dict[str, list[tuple[float, float]]] = {}
    for img_path in sorted(images_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        if detector is not None:
            corners_list, ids, _ = detector.detectMarkers(img)
        else:
            corners_list, ids, _ = cv2.aruco.detectMarkers(img, aruco_dict, parameters=params)
        if ids is None:
            continue
        for corners, mid in zip(corners_list, ids.flatten()):
            if int(mid) == target_marker_id:
                pts = [(float(pt[0]), float(pt[1])) for pt in corners[0]]
                detected[img_path.name] = pts
                break
    return detected


def _prepare_sfm_image_subset(images_dir: Path, work_dir: Path, sfm_max_frames: int) -> Path:
    """Subsample evenly spaced sharp frames for SfM (always keeping frame 0 for Gemini alignment)."""
    all_imgs = sorted(images_dir.glob("*.jpg"))
    if sfm_max_frames <= 0 or len(all_imgs) <= sfm_max_frames:
        return images_dir
    subset_dir = work_dir / "sfm_subset"
    subset_dir.mkdir(parents=True, exist_ok=True)
    for old in subset_dir.glob("*.jpg"):
        old.unlink()
    n = len(all_imgs)
    # Evenly spaced indices always including index 0
    indices = sorted({int(round(i * (n - 1) / float(max(sfm_max_frames - 1, 1)))) for i in range(sfm_max_frames)})
    for idx in indices:
        src = all_imgs[idx]
        dst = subset_dir / src.name
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)
    return subset_dir


def _finalize_scale_json(
    images_dir: Path,
    work_dir: Path,
    txt_dir: Path,
    *,
    reference_cm: float,
    marker_id: int,
    plate_diameter_cm: Optional[float],
    sfm_backend_used: str = "colmap_cli",
) -> None:
    cameras = parse_cameras_txt(txt_dir / "cameras.txt")
    poses = parse_images_txt(txt_dir / "images.txt")
    marker_obs = detect_aruco_corners_in_folder(images_dir, target_marker_id=marker_id)
    scale_meta = estimate_scale_from_aruco_observations(
        cameras,
        poses,
        marker_obs,
        reference_cm=reference_cm,
        marker_id=marker_id,
    )
    if scale_meta.get("method") != "aruco_triangulation":
        points3d_path = txt_dir / "points3D.txt"
        if points3d_path.exists():
            try:
                pts_xyz, _ = load_sparse_points_txt(points3d_path)
                depth_meta = recover_zero_card_metric_scale(images_dir, cameras, poses, pts_xyz)
                plate_meta = (
                    estimate_scale_from_plate_rim(pts_xyz, plate_diameter_cm)
                    if (plate_diameter_cm and plate_diameter_cm > 5.0)
                    else None
                )
                fused = fuse_plate_and_depth_scale(plate_meta, depth_meta)
                if fused is not None:
                    scale_meta = fused
            except Exception as exc:
                scale_meta["zero_card_error"] = str(exc)
    scale_meta["sfm_backend"] = sfm_backend_used
    (work_dir / "scale.json").write_text(json.dumps(scale_meta, indent=2), encoding="utf-8")


_GPU_SFM_LOCK = None
_GPU_SFM_CACHE: Optional[tuple[object, object, str]] = None


def _get_gpu_sfm_models():
    """Load and cache commercial-safe GPU feature extractor + LightGlue matcher (SPD-02b)."""
    global _GPU_SFM_CACHE, _GPU_SFM_LOCK
    import threading

    if _GPU_SFM_LOCK is None:
        _GPU_SFM_LOCK = threading.Lock()
    if _GPU_SFM_CACHE is not None:
        return _GPU_SFM_CACHE
    with _GPU_SFM_LOCK:
        if _GPU_SFM_CACHE is not None:
            return _GPU_SFM_CACHE
        import kornia.feature as KF  # type: ignore
        import torch  # type: ignore

        device = "cuda"
        # Prefer ALIKED (BSD-3) + LightGlue(aliked, Apache-2.0); fallback to DISK (Apache-2.0) + LightGlue(disk)
        if hasattr(KF, "ALIKED"):
            extractor = KF.ALIKED(max_num_keypoints=1280).eval().to(device)
            matcher = KF.LightGlue("aliked").eval().to(device)
            name = "aliked_lightglue"
        else:
            extractor = KF.DISK.from_pretrained("depth").eval().to(device)
            matcher = KF.LightGlue("disk").eval().to(device)
            name = "disk_lightglue"
        _GPU_SFM_CACHE = (extractor, matcher, name)
        return _GPU_SFM_CACHE


def evict_gpu_sfm_models() -> None:
    """Release cached GPU SfM models under memory pressure."""
    global _GPU_SFM_CACHE
    _GPU_SFM_CACHE = None


def _choose_pycolmap_db_path(work_dir: Path) -> tuple[Path, bool]:
    """Use `/dev/shm` RAM disk when >= 256 MB is free; always clean up in `finally`."""
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.exists():
        try:
            if shutil.disk_usage(shm).free >= 256 * 1024 * 1024:
                return shm / f"calscan_sfm_{work_dir.name}_{os.getpid()}.db", True
        except OSError:
            pass
    return work_dir / "database.db", False


def run_gpu_pycolmap_sparse(
    sfm_images_dir: Path,
    work_dir: Path,
    *,
    reference_cm: float = 5.0,
    marker_id: int = 0,
    plate_diameter_cm: Optional[float] = None,
) -> Optional[Path]:
    """Fast GPU SfM: Kornia ALIKED/DISK + LightGlue (CUDA FP16) + in-process pycolmap (SPD-02b).

    Returns `model_dir` on success, or `None` to fall back cleanly to CLI COLMAP.
    """
    from app.config import settings

    if settings.sfm_backend.strip().lower() == "colmap":
        return None
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        import pycolmap  # type: ignore
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return None
        extractor, matcher, algo_name = _get_gpu_sfm_models()
    except Exception:
        return None

    img_paths = sorted(sfm_images_dir.glob("*.jpg"))
    if len(img_paths) < 4:
        return None

    db_path, is_shm = _choose_pycolmap_db_path(work_dir)
    if db_path.exists():
        try:
            db_path.unlink()
        except OSError:
            pass

    sparse_dir = work_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    txt_dir = work_dir / "sparse_txt"
    txt_dir.mkdir(parents=True, exist_ok=True)

    try:
        first = cv2.imread(str(img_paths[0]))
        if first is None:
            return None
        h, w = first.shape[:2]
        focal = 1.2 * float(max(w, h))

        feats: list[tuple[object, object, object]] = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for p in img_paths:
                bgr = cv2.imread(str(p))
                if bgr is None:
                    return None
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ten = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to("cuda")
                out = extractor(ten)
                if isinstance(out, list):
                    kp = out[0].keypoints.float()
                    desc = out[0].descriptors.float()
                elif isinstance(out, dict):
                    kp = out["keypoints"][0].float()
                    desc = out["descriptors"][0].float()
                else:
                    return None
                feats.append((kp, desc, torch.tensor([w, h], device="cuda", dtype=torch.float32)))

            # Build sequential + loop-closure match pairs
            n = len(img_paths)
            pairs: list[tuple[int, int]] = []
            for i in range(n):
                for off in (1, 2, 3):
                    j = i + off
                    if j < n:
                        pairs.append((i, j))
            if n >= 6:
                pairs.extend([(0, n - 1), (0, n - 2), (1, n - 1)])

            pair_matches: dict[tuple[int, int], object] = {}
            for i, j in pairs:
                kp0, desc0, sz0 = feats[i]
                kp1, desc1, sz1 = feats[j]
                if len(kp0) < 16 or len(kp1) < 16:
                    continue
                res = matcher(
                    {
                        "image0": {"keypoints": kp0.unsqueeze(0), "descriptors": desc0.unsqueeze(0), "image_size": sz0.unsqueeze(0)},
                        "image1": {"keypoints": kp1.unsqueeze(0), "descriptors": desc1.unsqueeze(0), "image_size": sz1.unsqueeze(0)},
                    }
                )
                m = res["matches"][0]
                if len(m) >= 15:
                    pair_matches[(i, j)] = m.detach().cpu().numpy().astype(np.uint32)

        if len(pair_matches) < max(3, n // 2):
            return None

        # Write features & two-view verified matches to pycolmap.Database
        db = pycolmap.Database(str(db_path))
        cam_id = db.add_camera(
            pycolmap.Camera(
                model="SIMPLE_RADIAL",
                width=w,
                height=h,
                params=[focal, w / 2.0, h / 2.0, 0.0],
            )
        )
        img_ids: list[int] = []
        for p, (kp, _desc, _sz) in zip(img_paths, feats):
            iid = db.add_image(pycolmap.Image(name=p.name, camera_id=cam_id))
            img_ids.append(iid)
            kp_np = kp.detach().cpu().numpy().astype(np.float32)
            db.add_keypoints(iid, kp_np)

        for (i, j), m_np in pair_matches.items():
            db.add_matches(img_ids[i], img_ids[j], m_np)
        db.commit()
        db.close()

        pycolmap.verify_matches(str(db_path), str(db_path)) if hasattr(pycolmap, "verify_matches") else None
        opts = pycolmap.IncrementalPipelineOptions()
        if hasattr(opts, "ba_global_max_num_iterations"):
            opts.ba_global_max_num_iterations = 20
        reconstructions = pycolmap.incremental_mapping(
            str(db_path),
            str(sfm_images_dir),
            str(sparse_dir),
            options=opts,
        )
        if not reconstructions:
            return None

        best_rec = max(reconstructions.values(), key=lambda r: r.num_reg_images())
        if best_rec.num_reg_images() < max(4, int(n * 0.55)):
            return None

        model_dir = sparse_dir / "0"
        model_dir.mkdir(parents=True, exist_ok=True)
        best_rec.write(str(model_dir))
        best_rec.write_text(str(txt_dir))
        _finalize_scale_json(
            sfm_images_dir,
            work_dir,
            txt_dir,
            reference_cm=reference_cm,
            marker_id=marker_id,
            plate_diameter_cm=plate_diameter_cm,
            sfm_backend_used=f"pycolmap_{algo_name}",
        )
        return model_dir
    except Exception:
        return None
    finally:
        if is_shm and db_path.exists():
            try:
                db_path.unlink()
            except OSError:
                pass


def run_colmap_sparse(
    images_dir: Path,
    work_dir: Path,
    max_features: int = 2048,
    reference_cm: float = 5.0,
    marker_id: int = 0,
    plate_diameter_cm: Optional[float] = None,
    sfm_max_frames: Optional[int] = None,
) -> Path:
    from app.config import settings

    work_dir.mkdir(parents=True, exist_ok=True)
    eff_sfm_frames = sfm_max_frames if sfm_max_frames is not None else settings.sfm_max_frames
    sfm_images_dir = _prepare_sfm_image_subset(images_dir, work_dir, eff_sfm_frames)

    # Phase 2 GPU fast path (Kornia ALIKED/DISK + LightGlue + pycolmap on /dev/shm)
    gpu_model = run_gpu_pycolmap_sparse(
        sfm_images_dir,
        work_dir,
        reference_cm=reference_cm,
        marker_id=marker_id,
        plate_diameter_cm=plate_diameter_cm,
    )
    if gpu_model is not None:
        return gpu_model

    colmap = shutil.which("colmap")
    if not colmap:
        raise RuntimeError("COLMAP not found on PATH. Run on Google Colab Pro or install COLMAP.")

    eff_features = min(max_features, settings.sfm_max_features) if settings.sfm_max_features > 0 else max_features
    db_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # Enable GPU SIFT when explicitly requested or CUDA is present with display
    env_gpu = os.environ.get("COLMAP_USE_GPU")
    if env_gpu is not None:
        use_gpu = "1" if env_gpu.strip() in ("1", "true", "yes") else "0"
    else:
        is_headless_linux = os.name != "nt" and not os.environ.get("DISPLAY")
        use_gpu = "0" if is_headless_linux else "1"
    num_threads = str(min(8, max(1, os.cpu_count() or 2)))

    colmap_env = os.environ.copy()
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        colmap_env.setdefault("QT_QPA_PLATFORM", "offscreen")

    subprocess.run(
        [
            colmap,
            "feature_extractor",
            "--random_seed",
            "42",
            "--database_path",
            str(db_path),
            "--image_path",
            str(sfm_images_dir),
            "--ImageReader.single_camera",
            "1",
            "--SiftExtraction.max_num_features",
            str(eff_features),
            "--SiftExtraction.use_gpu",
            use_gpu,
            "--SiftExtraction.num_threads",
            num_threads,
        ],
        check=True,
        env=colmap_env,
        timeout=180,
    )

    subprocess.run(
        [
            colmap,
            "sequential_matcher",
            "--random_seed",
            "42",
            "--database_path",
            str(db_path),
            "--SequentialMatching.overlap",
            "4",
            "--SequentialMatching.loop_detection",
            "0",
            "--SiftMatching.use_gpu",
            use_gpu,
            "--SiftMatching.num_threads",
            num_threads,
        ],
        check=True,
        env=colmap_env,
        timeout=180,
    )

    subprocess.run(
        [
            colmap,
            "mapper",
            "--random_seed",
            "42",
            "--Mapper.num_threads",
            num_threads,
            "--Mapper.ba_global_max_num_iterations",
            "25",
            "--database_path",
            str(db_path),
            "--image_path",
            str(sfm_images_dir),
            "--output_path",
            str(sparse_dir),
        ],
        check=True,
        env=colmap_env,
        timeout=240,
    )

    model_dir = sparse_dir / "0"
    if not model_dir.exists():
        raise RuntimeError("COLMAP mapper did not produce a valid sparse/0 model.")

    txt_dir = work_dir / "sparse_txt"
    txt_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            colmap,
            "model_converter",
            "--input_path",
            str(model_dir),
            "--output_path",
            str(txt_dir),
            "--output_type",
            "TXT",
        ],
        check=True,
        env=colmap_env,
        timeout=60,
    )

    _finalize_scale_json(
        sfm_images_dir,
        work_dir,
        txt_dir,
        reference_cm=reference_cm,
        marker_id=marker_id,
        plate_diameter_cm=plate_diameter_cm,
        sfm_backend_used="colmap_cli",
    )
    return model_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: COLMAP sparse pose + 3-tier metric scale.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--max-features", type=int, default=2048)
    parser.add_argument("--reference-cm", type=float, default=5.0)
    parser.add_argument("--marker-id", type=int, default=0)
    parser.add_argument("--plate-diameter-cm", type=float, default=None)
    args = parser.parse_args()

    model_dir = run_colmap_sparse(
        args.images_dir,
        args.work_dir,
        max_features=args.max_features,
        reference_cm=args.reference_cm,
        marker_id=args.marker_id,
        plate_diameter_cm=args.plate_diameter_cm,
    )
    print(f"[Stage 2] Sparse model + metric scale ready at {model_dir}")


if __name__ == "__main__":
    main()
