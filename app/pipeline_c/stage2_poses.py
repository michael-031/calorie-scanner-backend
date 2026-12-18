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


def detect_aruco_corners_in_folder(
    images_dir: Path,
    target_marker_id: int = 0,
) -> dict[str, list[tuple[float, float]]]:
    """Detect DICT_4X4_50 ArUco marker corners in all extracted frames using OpenCV."""
    try:
        import cv2  # type: ignore
    except ImportError:
        return {}

    if not hasattr(cv2, "aruco"):
        return {}

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    detected: dict[str, list[tuple[float, float]]] = {}
    for img_path in sorted(images_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        corners_list, ids, _ = detector.detectMarkers(img)
        if ids is None:
            continue
        for corners, mid in zip(corners_list, ids.flatten()):
            if int(mid) == target_marker_id:
                pts = [(float(pt[0]), float(pt[1])) for pt in corners[0]]
                detected[img_path.name] = pts
                break
    return detected


def run_colmap_sparse(
    images_dir: Path,
    work_dir: Path,
    max_features: int = 2048,
    reference_cm: float = 5.0,
    marker_id: int = 0,
) -> Path:
    colmap = shutil.which("colmap")
    if not colmap:
        raise RuntimeError("COLMAP not found on PATH. Run on Google Colab Pro or install COLMAP.")

    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # Headless Linux (Google Colab / Docker / Modal) has no X11 display for COLMAP Qt/OpenGL.
    # For 30 frames @ 720p, CPU SIFT takes ~3-5s and never aborts on missing DISPLAY.
    is_headless_linux = os.name != "nt" and not os.environ.get("DISPLAY")
    use_gpu = "0" if is_headless_linux else "1"
    colmap_env = os.environ.copy()
    if is_headless_linux:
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
            str(images_dir),
            "--ImageReader.single_camera",
            "1",
            "--SiftExtraction.max_num_features",
            str(max_features),
            "--SiftExtraction.use_gpu",
            use_gpu,
        ],
        check=True,
        env=colmap_env,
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
            "8",
            "--SequentialMatching.loop_detection",
            "0",
            "--SiftMatching.use_gpu",
            use_gpu,
            "--SiftMatching.num_threads",
            "1",
        ],
        check=True,
        env=colmap_env,
    )

    subprocess.run(
        [
            colmap,
            "mapper",
            "--random_seed",
            "42",
            "--Mapper.num_threads",
            "1",
            "--database_path",
            str(db_path),
            "--image_path",
            str(images_dir),
            "--output_path",
            str(sparse_dir),
        ],
        check=True,
        env=colmap_env,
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
    )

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
    # Zero-card automatic metric scale when no ArUco marker is placed in the scene
    if scale_meta.get("method") != "aruco_triangulation":
        points3d_path = txt_dir / "points3D.txt"
        if points3d_path.exists():
            try:
                pts_xyz, _ = load_sparse_points_txt(points3d_path)
                scale_meta = recover_zero_card_metric_scale(images_dir, cameras, poses, pts_xyz)
            except Exception as exc:
                scale_meta["zero_card_error"] = str(exc)

    (work_dir / "scale.json").write_text(json.dumps(scale_meta, indent=2), encoding="utf-8")
    return model_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: COLMAP sparse pose + ArUco scale recovery.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--max-features", type=int, default=2048)
    parser.add_argument("--reference-cm", type=float, default=5.0)
    parser.add_argument("--marker-id", type=int, default=0)
    args = parser.parse_args()

    model_dir = run_colmap_sparse(
        args.images_dir,
        args.work_dir,
        max_features=args.max_features,
        reference_cm=args.reference_cm,
        marker_id=args.marker_id,
    )
    print(f"[Stage 2] Sparse model + metric scale ready at {model_dir}")


if __name__ == "__main__":
    main()
