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
    # Compute 3D plane normal from the 4 triangulated ArUco corners (flat on table plane)
    u_vec = (
        corners_3d[1][0] - corners_3d[0][0],
        corners_3d[1][1] - corners_3d[0][1],
        corners_3d[1][2] - corners_3d[0][2],
    )
    v_vec = (
        corners_3d[3][0] - corners_3d[0][0],
        corners_3d[3][1] - corners_3d[0][1],
        corners_3d[3][2] - corners_3d[0][2],
    )
    nx = u_vec[1] * v_vec[2] - u_vec[2] * v_vec[1]
    ny = u_vec[2] * v_vec[0] - u_vec[0] * v_vec[2]
    nz = u_vec[0] * v_vec[1] - u_vec[1] * v_vec[0]
    n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
    aruco_plane_normal = (
        [round(nx / n_len, 6), round(ny / n_len, 6), round(nz / n_len, 6)]
        if n_len > 1e-6
        else None
    )
    res = {
        "method": "aruco_triangulation",
        "marker_id": marker_id,
        "views_used": len(valid_views),
        "reference_cm": reference_cm,
        "colmap_edge_length": round(median_edge, 6),
        "cm_per_colmap_unit": round(cm_per_unit, 6),
        "edge_lengths_colmap": [round(e, 6) for e in edges],
    }
    if aruco_plane_normal is not None:
        res["aruco_plane_normal"] = aruco_plane_normal
    return res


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
    *,
    home_plate_calibrated: bool = False,
) -> Optional[dict]:
    """Inverse-variance fusion of plate-rim anchor (σ≈4% home-plate / 10% preset) & metric depth AI."""
    if plate_meta and depth_meta and depth_meta.get("method") == "metric_depth_ai":
        s_plate = float(plate_meta["cm_per_colmap_unit"])
        s_depth = float(depth_meta["cm_per_colmap_unit"])
        if s_plate > 0 and s_depth > 0:
            ratio = s_depth / s_plate
            if 0.55 <= ratio <= 1.8:
                # Tighter plate weight when user provided an exact measured home-plate diameter
                w_p = 400.0 if home_plate_calibrated else 100.0
                w_d = 51.0
                fused = math.exp((w_p * math.log(s_plate) + w_d * math.log(s_depth)) / (w_p + w_d))
                return {
                    "method": "plate_depth_fusion",
                    "plate_diameter_cm": plate_meta.get("plate_diameter_cm"),
                    "plate_cm_per_unit": round(s_plate, 6),
                    "depth_cm_per_unit": round(s_depth, 6),
                    "home_plate_calibrated": home_plate_calibrated,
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

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)) if hasattr(cv2, "createCLAHE") else None
    rel_params = None
    rel_detector = None
    if clahe is not None and hasattr(cv2, "cvtColor"):
        rel_params = cv2.aruco.DetectorParameters()
        if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX") and hasattr(rel_params, "cornerRefinementMethod"):
            rel_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        if hasattr(rel_params, "minMarkerPerimeterRate"):
            rel_params.minMarkerPerimeterRate = 0.015
        if hasattr(rel_params, "errorCorrectionRate"):
            rel_params.errorCorrectionRate = 0.8
        rel_detector = cv2.aruco.ArucoDetector(aruco_dict, rel_params) if hasattr(cv2.aruco, "ArucoDetector") else None

    detected: dict[str, list[tuple[float, float]]] = {}
    for img_path in sorted(images_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        if detector is not None:
            corners_list, ids, _ = detector.detectMarkers(img)
        else:
            corners_list, ids, _ = cv2.aruco.detectMarkers(img, aruco_dict, parameters=params)
        if ids is None and clahe is not None and rel_params is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            enhanced = clahe.apply(gray)
            if rel_detector is not None:
                corners_list, ids, _ = rel_detector.detectMarkers(enhanced)
            else:
                corners_list, ids, _ = cv2.aruco.detectMarkers(enhanced, aruco_dict, parameters=rel_params)
            # Pass 3: 1.5x upscaled adaptive-threshold recovery for small/glared markers near frame edges
            if ids is None and hasattr(cv2, "resize"):
                up = cv2.resize(enhanced, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
                if rel_detector is not None:
                    c_up, ids_up, _ = rel_detector.detectMarkers(up)
                else:
                    c_up, ids_up, _ = cv2.aruco.detectMarkers(up, aruco_dict, parameters=rel_params)
                if ids_up is not None:
                    corners_list = [c / 1.5 for c in c_up]
                    ids = ids_up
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
            if hasattr(KF.ALIKED, "from_pretrained"):
                extractor = KF.ALIKED.from_pretrained("aliked-n16", max_num_keypoints=1280).eval().to(device)
            else:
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

        pairs_path = work_dir / "pairs.txt"
        pairs_path.write_text(
            "\n".join(f"{img_paths[i].name} {img_paths[j].name}" for (i, j) in pair_matches.keys()) + "\n",
            encoding="utf-8",
        )
        try:
            if hasattr(pycolmap, "verify_matches"):
                pycolmap.verify_matches(str(db_path), str(pairs_path))
        finally:
            try:
                pairs_path.unlink(missing_ok=True)
            except OSError:
                pass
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


def _rotation_matrix_to_quat_wxyz(R) -> tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to COLMAP unit quaternion (qw, qx, qy, qz)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = float(R[2, 1] - R[1, 2]) / s
        qy = float(R[0, 2] - R[2, 0]) / s
        qz = float(R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + float(R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        qw = float(R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = float(R[0, 1] + R[1, 0]) / s
        qz = float(R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + float(R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        qw = float(R[0, 2] - R[2, 0]) / s
        qx = float(R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = float(R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + float(R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        qw = float(R[1, 0] - R[0, 1]) / s
        qx = float(R[0, 2] + R[2, 0]) / s
        qy = float(R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    return (qw / norm, qx / norm, qy / norm, qz / norm)


def run_gpu_opencv_sfm(
    sfm_images_dir: Path,
    work_dir: Path,
    *,
    reference_cm: float = 5.0,
    marker_id: int = 0,
    plate_diameter_cm: Optional[float] = None,
) -> Optional[Path]:
    """Native CUDA GPU SfM using Kornia ALIKED/DISK + LightGlue + OpenCV PnP/Triangulation.

    Works on Windows & Linux with zero COLMAP CLI / pycolmap dependency (never blocked by Smart App Control).
    """
    from app.config import settings

    if settings.sfm_backend.strip().lower() == "colmap":
        return None
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return None
        extractor, matcher, algo_name = _get_gpu_sfm_models()
    except Exception:
        return None

    img_paths = sorted(sfm_images_dir.glob("*.jpg"))
    if len(img_paths) < 4:
        return None

    first = cv2.imread(str(img_paths[0]))
    if first is None:
        return None
    h, w = first.shape[:2]
    focal = 1.2 * float(max(w, h))
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    try:
        feats: list[tuple[object, object, object, object]] = []
        img_rgbs: list[object] = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for p in img_paths:
                bgr = cv2.imread(str(p))
                if bgr is None:
                    return None
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img_rgbs.append(rgb)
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
                kp_np = kp.detach().cpu().numpy().astype(np.float64)
                feats.append((kp, desc, torch.tensor([w, h], device="cuda", dtype=torch.float32), kp_np))

            n = len(img_paths)
            pair_matches: dict[tuple[int, int], object] = {}
            for i in range(n):
                for off in (1, 2, 3, 4):
                    j = i + off
                    if j >= n:
                        continue
                    kp0, desc0, sz0, _ = feats[i]
                    kp1, desc1, sz1, _ = feats[j]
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
                        pair_matches[(i, j)] = m.detach().cpu().numpy().astype(np.int32)

        def _triangulate_pair(idx_a: int, Ra, ta, idx_b: int, Rb, tb, matches_ab, pts3d_list, cols3d_list, obs_map):
            P_a = K @ np.hstack([Ra, ta.reshape(3, 1)])
            P_b = K @ np.hstack([Rb, tb.reshape(3, 1)])
            kp_a = feats[idx_a][3]
            kp_b = feats[idx_b][3]
            unmatched = [
                (int(ia), int(ib))
                for ia, ib in matches_ab
                if (idx_a, int(ia)) not in obs_map and (idx_b, int(ib)) not in obs_map
            ]
            if not unmatched:
                return 0
            pa = np.array([kp_a[ia] for ia, _ in unmatched], dtype=np.float64)
            pb = np.array([kp_b[ib] for _, ib in unmatched], dtype=np.float64)
            pts4 = cv2.triangulatePoints(P_a, P_b, pa.T, pb.T)
            w_val = pts4[3]
            valid_w = np.abs(w_val) > 1e-8
            added = 0
            rgb_a = img_rgbs[idx_a]
            for k_i, (ia, ib) in enumerate(unmatched):
                if not valid_w[k_i]:
                    continue
                X = (pts4[:3, k_i] / w_val[k_i]).astype(np.float64)
                if not np.all(np.isfinite(X)):
                    continue
                xc_a = Ra @ X + ta.reshape(3)
                xc_b = Rb @ X + tb.reshape(3)
                if xc_a[2] <= 0.1 or xc_b[2] <= 0.1 or xc_a[2] > 200.0 or xc_b[2] > 200.0:
                    continue
                uv_a = (K @ xc_a)
                uv_b = (K @ xc_b)
                err_a = math.hypot(uv_a[0] / uv_a[2] - kp_a[ia, 0], uv_a[1] / uv_a[2] - kp_a[ia, 1])
                err_b = math.hypot(uv_b[0] / uv_b[2] - kp_b[ib, 0], uv_b[1] / uv_b[2] - kp_b[ib, 1])
                if err_a > 4.5 or err_b > 4.5:
                    continue
                pid = len(pts3d_list)
                pts3d_list.append(X)
                px = max(0, min(w - 1, int(round(kp_a[ia, 0]))))
                py = max(0, min(h - 1, int(round(kp_a[ia, 1]))))
                c = rgb_a[py, px]
                cols3d_list.append((int(c[0]), int(c[1]), int(c[2])))
                obs_map[(idx_a, ia)] = pid
                obs_map[(idx_b, ib)] = pid
                added += 1
            return added

        # Pick the best parallax seed pair across the entire clip (never hardcoded to frame 0)
        seed_candidates = sorted(
            pair_matches.items(),
            key=lambda kv: (
                1 if 2 <= (kv[0][1] - kv[0][0]) <= 3 else 0,
                len(kv[1]),
            ),
            reverse=True,
        )
        poses_reg: dict[int, tuple[object, object]] = {}
        pts3d: list[object] = []
        cols3d: list[tuple[int, int, int]] = []
        obs_3d: dict[tuple[int, int], int] = {}
        seed_a, seed_b = -1, -1

        for (cand_a, cand_b), m0 in seed_candidates[:10]:
            if len(m0) < 16:
                continue
            pts0 = feats[cand_a][3][m0[:, 0]]
            pts1 = feats[cand_b][3][m0[:, 1]]
            # Skip near-zero-parallax pairs (stationary camera)
            disp = float(np.median(np.linalg.norm(pts0 - pts1, axis=1)))
            if disp < 4.0:
                continue
            E, emask = cv2.findEssentialMat(pts0, pts1, K, method=cv2.RANSAC, prob=0.999, threshold=2.0)
            if E is None or emask is None:
                continue
            _, R_init, t_init, pmask = cv2.recoverPose(E, pts0, pts1, K, mask=emask)
            if pmask is None:
                continue
            R0 = np.eye(3, dtype=np.float64)
            t0 = np.zeros(3, dtype=np.float64)
            t_pts: list[object] = []
            t_cols: list[tuple[int, int, int]] = []
            t_obs: dict[tuple[int, int], int] = {}
            inlier_m0 = m0[pmask.ravel() > 0]
            _triangulate_pair(
                cand_a,
                R0,
                t0,
                cand_b,
                R_init.astype(np.float64),
                t_init.reshape(3).astype(np.float64),
                inlier_m0,
                t_pts,
                t_cols,
                t_obs,
            )
            if len(t_pts) >= 12:
                seed_a, seed_b = cand_a, cand_b
                poses_reg = {
                    cand_a: (R0, t0),
                    cand_b: (R_init.astype(np.float64), t_init.reshape(3).astype(np.float64)),
                }
                pts3d, cols3d, obs_3d = t_pts, t_cols, t_obs
                break

        if not poses_reg:
            return None

        # Bidirectional incremental PnP registration (forward + backward from seed, with 2nd pass)
        mid_order: list[int] = []
        for idx in range(seed_a + 1, n):
            if idx not in poses_reg:
                mid_order.append(idx)
        for idx in range(seed_a - 1, -1, -1):
            if idx not in poses_reg:
                mid_order.append(idx)

        for _pass in range(2):
            progressed = False
            for idx in mid_order:
                if idx in poses_reg:
                    continue
                obj_pts: list[object] = []
                img_pts: list[object] = []
                matched_kps: list[tuple[int, int]] = []
                seen_kp: set[int] = set()
                kp_cur = feats[idx][3]

                for prev in range(max(0, idx - 4), min(n, idx + 5)):
                    if prev not in poses_reg:
                        continue
                    if (prev, idx) in pair_matches:
                        for ip, ic in pair_matches[(prev, idx)]:
                            pid = obs_3d.get((prev, int(ip)))
                            if pid is not None and int(ic) not in seen_kp:
                                seen_kp.add(int(ic))
                                obj_pts.append(pts3d[pid])
                                img_pts.append(kp_cur[int(ic)])
                                matched_kps.append((int(ic), pid))
                    elif (idx, prev) in pair_matches:
                        for ic, ip in pair_matches[(idx, prev)]:
                            pid = obs_3d.get((prev, int(ip)))
                            if pid is not None and int(ic) not in seen_kp:
                                seen_kp.add(int(ic))
                                obj_pts.append(pts3d[pid])
                                img_pts.append(kp_cur[int(ic)])
                                matched_kps.append((int(ic), pid))

                if len(obj_pts) < 6:
                    continue
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    np.asarray(obj_pts, dtype=np.float64),
                    np.asarray(img_pts, dtype=np.float64),
                    K,
                    None,
                    iterationsCount=300,
                    reprojectionError=4.5,
                    flags=cv2.SOLVEPNP_EPNP,
                )
                if not ok or inliers is None or len(inliers) < 6:
                    continue
                R_cur, _ = cv2.Rodrigues(rvec)
                t_cur = tvec.reshape(3).astype(np.float64)
                poses_reg[idx] = (R_cur.astype(np.float64), t_cur)
                progressed = True
                for inl in inliers.ravel():
                    ic, pid = matched_kps[int(inl)]
                    obs_3d[(idx, ic)] = pid

                # Triangulate fresh landmarks with nearby registered frames in both directions
                for nb in (idx - 1, idx - 2, idx + 1, idx + 2):
                    if nb not in poses_reg:
                        continue
                    Rn, tn = poses_reg[nb]
                    if (nb, idx) in pair_matches:
                        _triangulate_pair(nb, Rn, tn, idx, R_cur, t_cur, pair_matches[(nb, idx)], pts3d, cols3d, obs_3d)
                    elif (idx, nb) in pair_matches:
                        _triangulate_pair(idx, R_cur, t_cur, nb, Rn, tn, pair_matches[(idx, nb)], pts3d, cols3d, obs_3d)
            if not progressed:
                break

        if len(poses_reg) < max(3, min(4, n // 2)) or len(pts3d) < 20:
            return None

        # Export standard COLMAP TXT files so TSDF & Stage 4 consume them identically
        model_dir = work_dir / "sparse" / "0"
        model_dir.mkdir(parents=True, exist_ok=True)
        txt_dir = work_dir / "sparse_txt"
        txt_dir.mkdir(parents=True, exist_ok=True)

        (txt_dir / "cameras.txt").write_text(
            "# Camera list with one line of data per camera:\n"
            f"1 PINHOLE {w} {h} {focal:.6f} {focal:.6f} {cx:.6f} {cy:.6f}\n",
            encoding="utf-8",
        )
        img_lines = ["# Image list with two lines of data per image:"]
        for img_id, idx in enumerate(sorted(poses_reg.keys()), start=1):
            Rm, tm = poses_reg[idx]
            qw, qx, qy, qz = _rotation_matrix_to_quat_wxyz(Rm)
            img_lines.append(
                f"{img_id} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} {tm[0]:.8f} {tm[1]:.8f} {tm[2]:.8f} 1 {img_paths[idx].name}"
            )
            img_lines.append("")
        (txt_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

        pt_lines = ["# 3D point list with one line of data per point:"]
        for pid, (X, (r, g, b)) in enumerate(zip(pts3d, cols3d), start=1):
            pt_lines.append(f"{pid} {X[0]:.6f} {X[1]:.6f} {X[2]:.6f} {r} {g} {b} 0.5")
        (txt_dir / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")

        _finalize_scale_json(
            sfm_images_dir,
            work_dir,
            txt_dir,
            reference_cm=reference_cm,
            marker_id=marker_id,
            plate_diameter_cm=plate_diameter_cm,
            sfm_backend_used=f"gpu_opencv_{algo_name}",
        )
        return model_dir
    except Exception:
        return None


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

    # Phase 2 GPU fast path 1: Kornia ALIKED/DISK + LightGlue + pycolmap on /dev/shm
    gpu_model = run_gpu_pycolmap_sparse(
        sfm_images_dir,
        work_dir,
        reference_cm=reference_cm,
        marker_id=marker_id,
        plate_diameter_cm=plate_diameter_cm,
    )
    if gpu_model is not None:
        return gpu_model

    # Phase 2 GPU fast path 2: Kornia ALIKED/DISK + LightGlue + OpenCV PnP/Triangulation (Windows/no-COLMAP native!)
    gpu_cv_model = run_gpu_opencv_sfm(
        sfm_images_dir,
        work_dir,
        reference_cm=reference_cm,
        marker_id=marker_id,
        plate_diameter_cm=plate_diameter_cm,
    )
    if gpu_cv_model is not None:
        return gpu_cv_model

    colmap = shutil.which("colmap")
    if not colmap:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available() and settings.sfm_backend.strip().lower() != "colmap":
                raise RuntimeError(
                    "Could not reconstruct 3D camera poses from this video (low parallax or motion blur). "
                    "Orbit smoothly around the plate for 3-5 seconds with steady lighting."
                )
        except RuntimeError:
            raise
        except Exception:
            pass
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
