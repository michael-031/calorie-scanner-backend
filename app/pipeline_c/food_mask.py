"""2D -> 3D Food-Only Space Carving to strip plate rims and background clutter.

Segments foreground food pixels on 3-5 orbit keyframes using OpenCV GrabCut (guided by
Gemini's 2D food bounding box `[ymin, xmin, ymax, xmax]` when available, or a centered
tabletop food prior), then projects 3D Gaussians into those views and keeps only points
that consistently land on the food rather than the plate rim or surrounding table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from app.pipeline_c.colmap_io import CameraIntrinsics, CameraPose, parse_cameras_txt, parse_images_txt

Point3D = tuple[float, float, float]


def segment_food_mask_grabcut(
    image_bgr,
    box_norm_1000: Optional[list[float]] = None,
):
    """Return a boolean 2D food mask (H, W) using OpenCV GrabCut."""
    import cv2  # type: ignore
    import numpy as np

    h, w = image_bgr.shape[:2]
    # Downscale to <=360px long side so GrabCut runs in ~25 ms per keyframe
    max_side = 360
    scale = min(1.0, max_side / float(max(h, w)))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    if box_norm_1000 and len(box_norm_1000) == 4:
        ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in box_norm_1000]
        x1 = int(round(xmin * sw))
        y1 = int(round(ymin * sh))
        x2 = int(round(xmax * sw))
        y2 = int(round(ymax * sh))
    else:
        # Central food ROI inside the plate (excludes outer plate rim & room background)
        x1, x2 = int(round(0.22 * sw)), int(round(0.78 * sw))
        y1, y2 = int(round(0.20 * sh)), int(round(0.80 * sh))

    x1 = max(2, min(sw - 6, x1))
    y1 = max(2, min(sh - 6, y1))
    rw = max(6, min(sw - x1 - 2, x2 - x1))
    rh = max(6, min(sh - y1 - 2, y2 - y1))

    mask = np.zeros((sh, sw), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(small, mask, (x1, y1, rw, rh), bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_small = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    except Exception:
        fg_small = np.zeros((sh, sw), np.uint8)
        fg_small[y1 : y1 + rh, x1 : x1 + rw] = 1

    # Fallback to tight box if GrabCut collapsed to <3% of image area
    if int(fg_small.sum()) < int(0.03 * sw * sh):
        fg_small = np.zeros((sh, sw), np.uint8)
        fg_small[y1 : y1 + rh, x1 : x1 + rw] = 1

    full_mask = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    return full_mask.astype(bool)


def carve_3d_points_with_2d_masks(
    points_colmap: list[Point3D],
    colors_rgb: list[tuple[int, int, int]],
    cameras: dict[int, CameraIntrinsics],
    poses: dict[str, CameraPose],
    masks_by_image: dict[str, list[list[bool]]],
    *,
    min_vote_ratio: float = 0.55,
) -> tuple[list[Point3D], list[tuple[int, int, int]]]:
    """Keep 3D points (in COLMAP space) that project inside 2D food masks across views."""
    if not points_colmap or not masks_by_image:
        return points_colmap, colors_rgb

    active_views: list[tuple[CameraIntrinsics, list[list[float]], tuple[float, float, float], object, int, int]] = []
    for img_name, mask in masks_by_image.items():
        pose = poses.get(img_name)
        cam = cameras.get(pose.camera_id) if pose else None
        if pose is None or cam is None:
            continue
        mh = len(mask)
        mw = len(mask[0]) if mh > 0 else 0
        if mh == 0 or mw == 0:
            continue
        active_views.append((cam, pose.rotation_matrix(), pose.t, mask, mw, mh))

    if len(active_views) < 2:
        return points_colmap, colors_rgb

    kept_pts: list[Point3D] = []
    kept_cols: list[tuple[int, int, int]] = []

    for pt, col in zip(points_colmap, colors_rgb):
        x, y, z = pt
        visible = 0
        inside_food = 0
        for cam, R, (tx, ty, tz), mask, mw, mh in active_views:
            zc = R[2][0] * x + R[2][1] * y + R[2][2] * z + tz
            if zc <= 0.05:
                continue
            xc = R[0][0] * x + R[0][1] * y + R[0][2] * z + tx
            yc = R[1][0] * x + R[1][1] * y + R[1][2] * z + ty
            u = cam.fx * (xc / zc) + cam.cx
            v = cam.fy * (yc / zc) + cam.cy
            px = int(round(u * (mw / float(cam.width))))
            py = int(round(v * (mh / float(cam.height))))
            if 0 <= px < mw and 0 <= py < mh:
                visible += 1
                if mask[py][px]:
                    inside_food += 1

        if visible >= 2 and (inside_food / float(visible)) >= min_vote_ratio:
            kept_pts.append(pt)
            kept_cols.append(col)

    # Safety guard: only apply carving if enough food points survived
    if len(kept_pts) < 40:
        return points_colmap, colors_rgb
    return kept_pts, kept_cols


def run_multiview_food_carving(
    points_cm: list[Point3D],
    colors_rgb: list[tuple[int, int, int]],
    *,
    cm_per_unit: float,
    images_dir: Optional[Path],
    colmap_dir: Optional[Path],
    food_box_2d: Optional[list[float]] = None,
    max_keyframes: int = 5,
) -> tuple[list[Point3D], list[tuple[int, int, int]]]:
    """Segment food on 3-5 orbit frames and strip plate-rim / background 3D Gaussians."""
    if (
        images_dir is None
        or colmap_dir is None
        or not images_dir.exists()
        or not (colmap_dir / "sparse_txt" / "cameras.txt").exists()
        or cm_per_unit <= 1e-6
    ):
        return points_cm, colors_rgb

    try:
        import cv2  # type: ignore
    except ImportError:
        return points_cm, colors_rgb

    txt_dir = colmap_dir / "sparse_txt"
    cameras = parse_cameras_txt(txt_dir / "cameras.txt")
    poses = parse_images_txt(txt_dir / "images.txt")
    if len(poses) < 2:
        return points_cm, colors_rgb

    pose_names = sorted(poses.keys())
    mid_name = pose_names[len(pose_names) // 2]
    step = max(1, len(pose_names) // max_keyframes)
    selected_names = pose_names[::step][:max_keyframes]
    if mid_name not in selected_names:
        selected_names.append(mid_name)

    masks_by_image: dict[str, object] = {}
    for name in selected_names:
        img_path = images_dir / name
        if not img_path.exists():
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        # Apply Gemini's exact 2D food box to the middle frame; centered food ROI on other orbit angles
        box = food_box_2d if name == mid_name else None
        masks_by_image[name] = segment_food_mask_grabcut(bgr, box_norm_1000=box)

    if len(masks_by_image) < 2:
        return points_cm, colors_rgb

    inv = 1.0 / cm_per_unit
    pts_colmap: list[Point3D] = [(x * inv, y * inv, z * inv) for x, y, z in points_cm]
    carved_colmap, carved_cols = carve_3d_points_with_2d_masks(
        pts_colmap,
        colors_rgb,
        cameras,
        poses,
        masks_by_image,  # type: ignore[arg-type]
    )
    carved_cm: list[Point3D] = [
        (x * cm_per_unit, y * cm_per_unit, z * cm_per_unit) for x, y, z in carved_colmap
    ]
    return carved_cm, carved_cols
