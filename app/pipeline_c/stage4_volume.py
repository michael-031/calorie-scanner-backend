"""Stage 4: 3D Food Segmentation (RANSAC plane removal + DBSCAN) & Volume Calculation (cm^3).

Key insight for plated food 3DGS:
A camera orbiting above a plate observes the top and sides of the food, but NOT the underside
touching the plate. After removing the table/plate plane via RANSAC and isolating the food
cluster via DBSCAN, we project the food points onto the plate plane and integrate column height
per voxel cell (plus Open3D/Trimesh watertight mesh cross-check when available).

Standalone invocation:
    python -m app.pipeline_c.stage4_volume --ply splat.ply --scale-json colmap/scale.json --out-json volume.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Optional

from app.pipeline_c.food_mask import (
    run_multiview_food_carving,
    try_grounded_sam2_multiview_masks,
)


Point3D = tuple[float, float, float]


def read_ascii_ply_points_with_rgb(ply_path: Path) -> tuple[list[Point3D], list[tuple[int, int, int]]]:
    """Read vertex (x, y, z) and optional (r, g, b) from an ASCII PLY file."""
    lines = ply_path.read_text(encoding="utf-8").splitlines()
    header_end = 0
    for idx, line in enumerate(lines):
        if line.strip() == "end_header":
            header_end = idx + 1
            break

    points: list[Point3D] = []
    colors: list[tuple[int, int, int]] = []
    for line in lines[header_end:]:
        parts = line.split()
        if len(parts) >= 3:
            points.append((float(parts[0]), float(parts[1]), float(parts[2])))
            if len(parts) >= 6:
                colors.append((int(float(parts[3])), int(float(parts[4])), int(float(parts[5]))))
            else:
                colors.append((74, 222, 128))
    return points, colors


def read_ascii_ply_points(ply_path: Path) -> list[Point3D]:
    """Read vertex (x, y, z) coordinates from an ASCII PLY file (zero external deps)."""
    points, _ = read_ascii_ply_points_with_rgb(ply_path)
    return points


def _plane_from_3_points(
    p1: Point3D, p2: Point3D, p3: Point3D
) -> Optional[tuple[float, float, float, float]]:
    ux, uy, uz = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
    vx, vy, vz = p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm < 1e-9:
        return None
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    d = -(nx * p1[0] + ny * p1[1] + nz * p1[2])
    return (nx, ny, nz, d)


def remove_dominant_plane_ransac(
    points: list[Point3D],
    *,
    distance_threshold_cm: float = 0.4,
    iterations: int = 300,
    seed: int = 42,
) -> tuple[list[Point3D], tuple[float, float, float, float]]:
    """Remove the dominant flat surface (table / plate) via RANSAC and return (food_pts, plane)."""
    if len(points) < 10:
        return points, (0.0, 0.0, 1.0, 0.0)

    rng = random.Random(seed)
    best_plane: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.0)
    best_inlier_count = -1

    n = len(points)
    sample_pts = points if n <= 1500 else rng.sample(points, 1500)

    for _ in range(iterations):
        p1, p2, p3 = rng.sample(sample_pts, 3)
        plane = _plane_from_3_points(p1, p2, p3)
        if plane is None:
            continue
        nx, ny, nz, d = plane
        count = 0
        for x, y, z in sample_pts:
            if abs(nx * x + ny * y + nz * z + d) <= distance_threshold_cm:
                count += 1
        if count > best_inlier_count:
            best_inlier_count = count
            best_plane = plane

    nx, ny, nz, d = best_plane
    non_plane = [
        p for p in points if abs(nx * p[0] + ny * p[1] + nz * p[2] + d) > distance_threshold_cm
    ]
    if len(non_plane) < 8:
        return points, best_plane

    # Keep the side of the plane with the majority of non-plane points (above the plate)
    pos = [p for p in non_plane if (nx * p[0] + ny * p[1] + nz * p[2] + d) > 0]
    neg = [p for p in non_plane if (nx * p[0] + ny * p[1] + nz * p[2] + d) < 0]
    if len(neg) > len(pos):
        best_plane = (-nx, -ny, -nz, -d)
        return neg, best_plane
    return pos, best_plane


def load_point_cloud_with_rgb(path: Path) -> tuple[list[Point3D], list[tuple[int, int, int]]]:
    """Load point cloud from binary `.npz` (fast path) or legacy ASCII `.ply`."""
    if path.suffix.lower() == ".npz":
        import numpy as np  # type: ignore

        with np.load(str(path)) as data:
            xyz = np.asarray(data["xyz"], dtype=np.float64)
            if "rgb" in data:
                rgb_arr = np.asarray(data["rgb"])
                if rgb_arr.dtype != np.uint8 and rgb_arr.max(initial=0) <= 1.0:
                    rgb_arr = np.clip(np.round(rgb_arr * 255.0), 0, 255).astype(np.uint8)
                else:
                    rgb_arr = np.clip(rgb_arr, 0, 255).astype(np.uint8)
            else:
                rgb_arr = np.full((len(xyz), 3), (220, 210, 190), dtype=np.uint8)
        pts = [tuple(p) for p in xyz.tolist()]
        cols = [(int(c[0]), int(c[1]), int(c[2])) for c in rgb_arr.tolist()]
        return pts, cols
    return read_ascii_ply_points_with_rgb(path)


def load_tsdf_mesh_with_rgb(path: Path):
    """Load optional Marching Cubes triangle mesh (`mesh_xyz`, `mesh_rgb`, `mesh_faces`) from `.npz`."""
    if path.suffix.lower() != ".npz" or not path.exists():
        return None
    try:
        import numpy as np  # type: ignore

        with np.load(str(path)) as data:
            if not all(k in data for k in ("mesh_xyz", "mesh_faces")):
                return None
            xyz = np.asarray(data["mesh_xyz"], dtype=np.float64)
            faces = np.asarray(data["mesh_faces"], dtype=np.int32)
            if len(xyz) < 4 or len(faces) < 4:
                return None
            if "mesh_rgb" in data:
                rgb = np.asarray(data["mesh_rgb"])
                if rgb.dtype != np.uint8 and rgb.max(initial=0) <= 1.0:
                    rgb = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
                else:
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            else:
                rgb = np.full((len(xyz), 3), (232, 222, 200), dtype=np.uint8)
            return xyz, rgb, faces
    except Exception:
        return None


def cluster_points_dbscan_multi(
    points: list[Point3D],
    *,
    eps_cm: float = 1.2,
    min_points: int = 8,
    max_plate_radius_cm: float = 18.0,
) -> list[list[Point3D]]:
    """Spatial-hash DBSCAN returning ALL foreground food clusters within `max_plate_radius_cm`.

    Fixes the single-cluster bug where secondary food items on mixed plates were dropped.
    """
    if len(points) < min_points:
        return [points] if points else []

    cell_size = max(eps_cm, 0.1)
    eps2 = eps_cm * eps_cm
    grid: dict[tuple[int, int, int], list[int]] = {}
    for idx, (x, y, z) in enumerate(points):
        cell = (int(math.floor(x / cell_size)), int(math.floor(y / cell_size)), int(math.floor(z / cell_size)))
        grid.setdefault(cell, []).append(idx)

    def region_query(idx: int) -> list[int]:
        px, py, pz = points[idx]
        cx = int(math.floor(px / cell_size))
        cy = int(math.floor(py / cell_size))
        cz = int(math.floor(pz / cell_size))
        neighbors: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        qx, qy, qz = points[j]
                        if (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2 <= eps2:
                            neighbors.append(j)
        return neighbors

    labels = [-1] * len(points)
    visited = [False] * len(points)
    cluster_id = 0

    for i in range(len(points)):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = region_query(i)
        if len(neighbors) < min_points:
            continue
        labels[i] = cluster_id
        queue = list(neighbors)
        q_idx = 0
        while q_idx < len(queue):
            j = queue[q_idx]
            q_idx += 1
            if not visited[j]:
                visited[j] = True
                j_neighbors = region_query(j)
                if len(j_neighbors) >= min_points:
                    queue.extend(j_neighbors)
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1

    if cluster_id == 0:
        return [points]

    clusters: dict[int, list[Point3D]] = {}
    for i, lbl in enumerate(labels):
        if lbl >= 0:
            clusters.setdefault(lbl, []).append(points[i])

    # Compute foreground plate center via median across ALL clustered points
    all_clustered = [p for c in clusters.values() for p in c]
    xs = sorted(p[0] for p in all_clustered)
    ys = sorted(p[1] for p in all_clustered)
    zs = sorted(p[2] for p in all_clustered)
    mid = len(all_clustered) // 2
    cx_med, cy_med, cz_med = xs[mid], ys[mid], zs[mid]

    # Pick dominant foreground cluster as anchor, then keep other clusters within max_plate_radius_cm
    best_lbl = max(
        clusters.keys(),
        key=lambda lbl: len(clusters[lbl])
        / (
            1.0
            + 0.15
            * math.sqrt(
                (sum(p[0] for p in clusters[lbl]) / len(clusters[lbl]) - cx_med) ** 2
                + (sum(p[1] for p in clusters[lbl]) / len(clusters[lbl]) - cy_med) ** 2
                + (sum(p[2] for p in clusters[lbl]) / len(clusters[lbl]) - cz_med) ** 2
            )
        ),
    )
    anchor = clusters[best_lbl]
    ax = sum(p[0] for p in anchor) / len(anchor)
    ay = sum(p[1] for p in anchor) / len(anchor)
    az = sum(p[2] for p in anchor) / len(anchor)

    kept: list[list[Point3D]] = [anchor]
    for lbl, c_pts in clusters.items():
        if lbl == best_lbl:
            continue
        mx = sum(p[0] for p in c_pts) / len(c_pts)
        my = sum(p[1] for p in c_pts) / len(c_pts)
        mz = sum(p[2] for p in c_pts) / len(c_pts)
        if math.sqrt((mx - ax) ** 2 + (my - ay) ** 2 + (mz - az) ** 2) <= max_plate_radius_cm:
            kept.append(c_pts)
    return kept


def cluster_points_dbscan(
    points: list[Point3D],
    *,
    eps_cm: float = 1.2,
    min_points: int = 8,
) -> list[Point3D]:
    """Spatial-hash DBSCAN to isolate the dominant food cluster and strip floating noise."""
    clusters = cluster_points_dbscan_multi(points, eps_cm=eps_cm, min_points=min_points)
    if not clusters:
        return points
    return max(clusters, key=len)


def _fill_interior_4way_gaps(
    occ: list[list[bool]],
    grid_h: list[list[float]],
    grid_rgb: Optional[list[list[tuple[float, float, float]]]] = None,
    *,
    max_span: int = 16,
) -> None:
    """Fill hollow interior gaps (e.g. textureless white rice center) enclosed across >=3 of 4 axes.

    Uses linear interpolation between opposing boundary hits (averaged across matching axes)
    simultaneously from the occupancy snapshot so smooth rice domes recover accurate height
    without ring-inward bias, while never filling concave bays (e.g. curved banana).
    """
    nu = len(occ)
    nv = len(occ[0]) if nu else 0
    diag_span = max(2, int(round(max_span / 1.4142)))
    axis_specs = (
        (1, 0, max_span, 1.0),
        (0, 1, max_span, 1.0),
        (1, 1, diag_span, 1.4142),
        (1, -1, diag_span, 1.4142),
    )

    to_fill: list[tuple[int, int, float, Optional[tuple[float, float, float]]]] = []
    for iu in range(1, nu - 1):
        for iv in range(1, nv - 1):
            if occ[iu][iv]:
                continue

            axis_heights: list[float] = []
            axis_rgbs: list[tuple[float, float, float]] = []
            for du, dv, span_lim, step_len in axis_specs:
                pos_hit: Optional[tuple[float, int, int]] = None
                for step in range(1, span_lim + 1):
                    nx_i, ny_i = iu + step * du, iv + step * dv
                    if not (0 <= nx_i < nu and 0 <= ny_i < nv):
                        break
                    if occ[nx_i][ny_i]:
                        pos_hit = (step * step_len, nx_i, ny_i)
                        break
                if pos_hit is None:
                    continue

                neg_hit: Optional[tuple[float, int, int]] = None
                for step in range(1, span_lim + 1):
                    nx_i, ny_i = iu - step * du, iv - step * dv
                    if not (0 <= nx_i < nu and 0 <= ny_i < nv):
                        break
                    if occ[nx_i][ny_i]:
                        neg_hit = (step * step_len, nx_i, ny_i)
                        break
                if neg_hit is None:
                    continue

                dp, px, py = pos_hit
                dn, qx, qy = neg_hit
                denom = dp + dn
                wp = dn / denom
                wn = dp / denom
                axis_heights.append(wp * grid_h[px][py] + wn * grid_h[qx][qy])
                if grid_rgb is not None:
                    axis_rgbs.append((
                        wp * grid_rgb[px][py][0] + wn * grid_rgb[qx][qy][0],
                        wp * grid_rgb[px][py][1] + wn * grid_rgb[qx][qy][1],
                        wp * grid_rgb[px][py][2] + wn * grid_rgb[qx][qy][2],
                    ))

            if len(axis_heights) < 3:
                continue

            # Weighted blend slightly favoring the highest enclosed axis (captures central dome ridge)
            h_mean = sum(axis_heights) / len(axis_heights)
            h_max = max(axis_heights)
            h_interp = 0.65 * h_mean + 0.35 * h_max

            rgb_interp: Optional[tuple[float, float, float]] = None
            if grid_rgb is not None and axis_rgbs:
                n_r = len(axis_rgbs)
                rgb_interp = (
                    sum(c[0] for c in axis_rgbs) / n_r,
                    sum(c[1] for c in axis_rgbs) / n_r,
                    sum(c[2] for c in axis_rgbs) / n_r,
                )
            to_fill.append((iu, iv, h_interp, rgb_interp))

    for iu, iv, h_val, rgb_val in to_fill:
        occ[iu][iv] = True
        grid_h[iu][iv] = h_val
        if grid_rgb is not None and rgb_val is not None:
            grid_rgb[iu][iv] = rgb_val


def _robust_p92(values: list[float]) -> float:
    """Robust column height estimator: rejects floating ghost layers when vertical spread is large."""
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    n = len(ordered)
    p25 = ordered[int(0.25 * (n - 1))]
    p50 = ordered[int(0.50 * (n - 1))]
    p92 = ordered[min(n - 1, int(0.92 * (n - 1)))]
    # Large vertical spread in a single column (>1.2 cm) indicates a floating monocular ghost layer
    if n >= 4 and (p92 - p25) > 1.2:
        return p50
    return p92


def compute_surface_column_volume_cm3(
    food_points: list[Point3D],
    plane: tuple[float, float, float, float],
    *,
    voxel_size_cm: float = 0.4,
    height_percentile: float = 0.92,
) -> float:
    """Integrate solid volume (cm^3) between the gap-filled food surface and supporting plate plane."""
    if len(food_points) < 4:
        return 0.0

    nx, ny, nz, d = plane
    ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    ux = ny * ref[2] - nz * ref[1]
    uy = nz * ref[0] - nx * ref[2]
    uz = nx * ref[1] - ny * ref[0]
    u_norm = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
    ux, uy, uz = ux / u_norm, uy / u_norm, uz / u_norm

    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux

    cell_heights: dict[tuple[int, int], list[float]] = {}
    for x, y, z in food_points:
        h = nx * x + ny * y + nz * z + d
        if h <= 0.0:
            continue
        u = x * ux + y * uy + z * uz
        v = x * vx + y * vy + z * vz
        key = (int(math.floor(u / voxel_size_cm)), int(math.floor(v / voxel_size_cm)))
        cell_heights.setdefault(key, []).append(h)

    if not cell_heights:
        return 0.0

    cell_h: dict[tuple[int, int], float] = {}
    for key, hs in cell_heights.items():
        if len(hs) == 1:
            cell_h[key] = hs[0]
        else:
            ordered = sorted(hs)
            n_h = len(ordered)
            p25 = ordered[int(0.25 * (n_h - 1))]
            p50 = ordered[int(0.50 * (n_h - 1))]
            p_hi = ordered[min(n_h - 1, int(height_percentile * (n_h - 1)))]
            cell_h[key] = p50 if (n_h >= 4 and (p_hi - p25) > 1.2) else p_hi

    ks_u = [k[0] for k in cell_h]
    ks_v = [k[1] for k in cell_h]
    min_ku, max_ku = min(ks_u), max(ks_u)
    min_kv, max_kv = min(ks_v), max(ks_v)
    nu = (max_ku - min_ku) + 3
    nv = (max_kv - min_kv) + 3

    if nu <= 140 and nv <= 140:
        occ = [[False] * nv for _ in range(nu)]
        grid_h = [[0.0] * nv for _ in range(nu)]
        for (ku, kv), h_val in cell_h.items():
            iu = (ku - min_ku) + 1
            iv = (kv - min_kv) + 1
            occ[iu][iv] = True
            grid_h[iu][iv] = h_val

        max_span_cells = max(8, int(round(12.0 / max(voxel_size_cm, 0.1))))
        _fill_interior_4way_gaps(occ, grid_h, max_span=max_span_cells)
        total_h = sum(grid_h[iu][iv] for iu in range(nu) for iv in range(nv) if occ[iu][iv])
    else:
        total_h = sum(cell_h.values())

    cell_area = voxel_size_cm * voxel_size_cm
    return round(total_h * cell_area, 2)


def _build_mesh_numpy(
    projected: list[tuple[float, float, float]],
    colors: list[tuple[int, int, int]],
    *,
    cu: float,
    cv: float,
    ch: float,
    height_cm: float,
) -> Optional[dict[str, list]]:
    """Vectorized NumPy/SciPy fast path for `build_food_surface_mesh` (~30-50x faster on 120x120 grids)."""
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return None

    pts = np.asarray(projected, dtype=np.float64)
    cols = np.asarray(colors, dtype=np.float64)
    us, vs, hs = pts[:, 0], pts[:, 1], pts[:, 2]
    min_u, max_u = float(us.min()), float(us.max())
    min_v, max_v = float(vs.min()), float(vs.max())
    span_u = max(max_u - min_u, 0.5)
    span_v = max(max_v - min_v, 0.5)

    density_cell = math.sqrt((span_u * span_v) / max(len(projected), 1)) * 0.85
    cell = max(max(span_u, span_v) / 110.0, density_cell)
    inner_u = max(16, min(120, int(math.ceil(span_u / cell))))
    inner_v = max(16, min(120, int(math.ceil(span_v / cell))))
    nu, nv = inner_u + 3, inner_v + 3
    u0, v0 = min_u - cell, min_v - cell

    iu = np.clip(np.rint((us - u0) / cell).astype(np.int32), 1, nu - 2)
    iv = np.clip(np.rint((vs - v0) / cell).astype(np.int32), 1, nv - 2)
    flat_idx = iu * nv + iv

    # Vectorized per-cell robust height (switches to median p50 when vertical spread >1.2 cm)
    order = np.lexsort((hs, flat_idx))
    s_idx = flat_idx[order]
    s_h = hs[order]
    uniq_idx, starts, counts = np.unique(s_idx, return_index=True, return_counts=True)
    p25_vals = s_h[starts + (0.25 * (counts - 1)).astype(np.int64)]
    p50_vals = s_h[starts + (0.50 * (counts - 1)).astype(np.int64)]
    p92_vals = s_h[starts + np.minimum(counts - 1, (0.92 * (counts - 1)).astype(np.int64))]
    noisy_col = (counts >= 4) & ((p92_vals - p25_vals) > 1.2)
    cell_vals = np.where(noisy_col, p50_vals, p92_vals)

    occ = np.zeros((nu, nv), dtype=bool)
    grid_h = np.zeros((nu, nv), dtype=np.float64)
    mean_rgb = cols.mean(axis=0)
    grid_rgb = np.broadcast_to(mean_rgb, (nu, nv, 3)).copy()

    ui = uniq_idx // nv
    vi = uniq_idx % nv
    occ[ui, vi] = True
    grid_h[ui, vi] = cell_vals

    cnt_all = np.bincount(flat_idx, minlength=nu * nv).astype(np.float64)
    for ch_i in range(3):
        ch_sum = np.bincount(flat_idx, weights=cols[:, ch_i], minlength=nu * nv)
        valid_c = cnt_all > 0
        vals = np.full(nu * nv, mean_rgb[ch_i], dtype=np.float64)
        vals[valid_c] = ch_sum[valid_c] / cnt_all[valid_c]
        grid_rgb[:, :, ch_i] = vals.reshape(nu, nv)

    # Interior hole fill & 2-pass closing using scipy.ndimage if available, else fast neighbor passes
    try:
        from scipy import ndimage  # type: ignore

        closed = ndimage.binary_fill_holes(occ)
        closed = ndimage.binary_closing(closed, iterations=2)
        closed[0, :] = closed[-1, :] = closed[:, 0] = closed[:, -1] = False
        new_cells = closed & ~occ
        if np.any(new_cells):
            # Nearest occupied height & RGB via distance transform
            _, nearest = ndimage.distance_transform_edt(~occ, return_indices=True)
            grid_h[new_cells] = grid_h[nearest[0][new_cells], nearest[1][new_cells]]
            grid_rgb[new_cells] = grid_rgb[nearest[0][new_cells], nearest[1][new_cells]]
        occ = closed
    except Exception:
        # Lightweight pure-NumPy 2-pass morphological closing
        for _ in range(2):
            n4_h = occ[:-2, 1:-1] & occ[2:, 1:-1]
            n4_v = occ[1:-1, :-2] & occ[1:-1, 2:]
            nb_cnt = (
                occ[:-2, :-2].astype(np.int32) + occ[:-2, 1:-1] + occ[:-2, 2:]
                + occ[1:-1, :-2] + occ[1:-1, 2:]
                + occ[2:, :-2] + occ[2:, 1:-1] + occ[2:, 2:]
            )
            fill_mask = (~occ[1:-1, 1:-1]) & ((nb_cnt >= 4) | n4_h | n4_v)
            if not np.any(fill_mask):
                break
            h_acc = (
                grid_h[:-2, :-2] * occ[:-2, :-2] + grid_h[:-2, 1:-1] * occ[:-2, 1:-1] + grid_h[:-2, 2:] * occ[:-2, 2:]
                + grid_h[1:-1, :-2] * occ[1:-1, :-2] + grid_h[1:-1, 2:] * occ[1:-1, 2:]
                + grid_h[2:, :-2] * occ[2:, :-2] + grid_h[2:, 1:-1] * occ[2:, 1:-1] + grid_h[2:, 2:] * occ[2:, 2:]
            )
            denom = np.maximum(nb_cnt, 1).astype(np.float64)
            grid_h[1:-1, 1:-1] = np.where(fill_mask, h_acc / denom, grid_h[1:-1, 1:-1])
            for ch_i in range(3):
                c = grid_rgb[:, :, ch_i]
                c_acc = (
                    c[:-2, :-2] * occ[:-2, :-2] + c[:-2, 1:-1] * occ[:-2, 1:-1] + c[:-2, 2:] * occ[:-2, 2:]
                    + c[1:-1, :-2] * occ[1:-1, :-2] + c[1:-1, 2:] * occ[1:-1, 2:]
                    + c[2:, :-2] * occ[2:, :-2] + c[2:, 1:-1] * occ[2:, 1:-1] + c[2:, 2:] * occ[2:, 2:]
                )
                c[1:-1, 1:-1] = np.where(fill_mask, c_acc / denom, c[1:-1, 1:-1])
            occ[1:-1, 1:-1] |= fill_mask

    # Strip isolated 1-neighbor fringe spikes
    n4 = (
        occ[:-2, 1:-1].astype(np.int32)
        + occ[2:, 1:-1].astype(np.int32)
        + occ[1:-1, :-2].astype(np.int32)
        + occ[1:-1, 2:].astype(np.int32)
    )
    spikes = occ[1:-1, 1:-1] & (n4 < 2)
    occ[1:-1, 1:-1] &= ~spikes
    grid_h[1:-1, 1:-1] = np.where(spikes, 0.0, grid_h[1:-1, 1:-1])

    # Chamfered outer-rim taper (0.72x)
    n4_after = (
        occ[:-2, 1:-1].astype(np.int32)
        + occ[2:, 1:-1].astype(np.int32)
        + occ[1:-1, :-2].astype(np.int32)
        + occ[1:-1, 2:].astype(np.int32)
    )
    rim = occ[1:-1, 1:-1] & (n4_after < 4)
    grid_h[1:-1, 1:-1] = np.where(rim, grid_h[1:-1, 1:-1] * 0.72, grid_h[1:-1, 1:-1])

    # Clamp isolated height spikes before smoothing (prevents 7-8 cm stalagmite stretching)
    if np.any(occ):
        occ_hs = grid_h[occ]
        h_cap = float(np.percentile(occ_hs, 95)) + 0.6
        grid_h = np.where(occ, np.minimum(grid_h, h_cap), grid_h)

    # Edge-preserving height-only smooth pass (2 passes on noisy clouds keep food organic, not spiky)
    for _ in range(2):
        w_sum = occ[1:-1, 1:-1].astype(np.float64) * 4.0
        h_sum = grid_h[1:-1, 1:-1] * w_sum
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                if du == 0 and dv == 0:
                    continue
                sl_u = slice(1 + du, nu - 1 + du)
                sl_v = slice(1 + dv, nv - 1 + dv)
                m = occ[sl_u, sl_v].astype(np.float64)
                h_sum += grid_h[sl_u, sl_v] * m
                w_sum += m
        valid_s = occ[1:-1, 1:-1] & (w_sum > 0)
        grid_h[1:-1, 1:-1] = np.where(valid_s, h_sum / np.maximum(w_sum, 1.0), grid_h[1:-1, 1:-1])

    peak = float(grid_h.max())
    if peak > 1e-4 and height_cm > 0:
        # Never stretch a smooth dome upward by more than 1.15x toward a stray outlier spike
        target_peak = min(height_cm, peak * 1.15)
        grid_h *= target_peak / peak

    # Gentle contact shading (0.90x) for apron vertices
    apron = ~occ
    grid_rgb[apron] = grid_rgb[apron] * 0.90

    # Emit quads with >= 3 occupied corners
    q_occ = (
        occ[:-1, :-1].astype(np.int32)
        + occ[1:, :-1].astype(np.int32)
        + occ[:-1, 1:].astype(np.int32)
        + occ[1:, 1:].astype(np.int32)
    )
    qi, qj = np.nonzero(q_occ >= 3)
    if len(qi) == 0:
        return {"vertices": [], "faces": []}

    used = np.zeros((nu, nv), dtype=bool)
    used[qi, qj] = True
    used[qi + 1, qj] = True
    used[qi, qj + 1] = True
    used[qi + 1, qj + 1] = True

    vu, vv = np.nonzero(used)
    vid_map = np.full((nu, nv), -1, dtype=np.int32)
    vid_map[vu, vv] = np.arange(len(vu), dtype=np.int32)

    vx = np.round((u0 + vu * cell) - cu, 3)
    vy = np.round(grid_h[vu, vv] - ch, 3)
    vz = np.round((v0 + vv * cell) - cv, 3)
    vr = np.clip(np.rint(grid_rgb[vu, vv, 0]), 0, 255).astype(np.int32)
    vg = np.clip(np.rint(grid_rgb[vu, vv, 1]), 0, 255).astype(np.int32)
    vb = np.clip(np.rint(grid_rgb[vu, vv, 2]), 0, 255).astype(np.int32)

    vertices = [
        [float(x), float(y), float(z), int(r), int(g), int(b)]
        for x, y, z, r, g, b in zip(vx.tolist(), vy.tolist(), vz.tolist(), vr.tolist(), vg.tolist(), vb.tolist())
    ]

    v00 = vid_map[qi, qj].tolist()
    v10 = vid_map[qi + 1, qj].tolist()
    v01 = vid_map[qi, qj + 1].tolist()
    v11 = vid_map[qi + 1, qj + 1].tolist()
    faces: list[list[int]] = []
    for a, b, c, d in zip(v00, v10, v01, v11):
        faces.append([a, c, d])
        faces.append([a, d, b])

    return {"vertices": vertices, "faces": faces}


def build_food_surface_mesh(
    projected: list[tuple[float, float, float]],
    colors: list[tuple[int, int, int]],
    *,
    cu: float,
    cv: float,
    ch: float,
    height_cm: float,
) -> dict[str, list]:
    """Build a watertight, true-color 3D food surface mesh resting on the plate plane."""
    if len(projected) < 4:
        return {"vertices": [], "faces": []}

    fast_mesh = _build_mesh_numpy(projected, colors, cu=cu, cv=cv, ch=ch, height_cm=height_cm)
    if fast_mesh is not None:
        return fast_mesh

    us = [p[0] for p in projected]
    vs = [p[1] for p in projected]
    min_u, max_u = min(us), max(us)
    min_v, max_v = min(vs), max(vs)
    span_u = max(max_u - min_u, 0.5)
    span_v = max(max_v - min_v, 0.5)

    # Target high-res 110/120 grid on dense TSDF clouds while clamping to point spacing on sparser clouds
    density_cell = math.sqrt((span_u * span_v) / max(len(projected), 1)) * 0.85
    cell = max(max(span_u, span_v) / 110.0, density_cell)
    inner_u = max(16, min(120, int(math.ceil(span_u / cell))))
    inner_v = max(16, min(120, int(math.ceil(span_v / cell))))
    # +3 gives a 1-cell zero-height apron around all sides so the food closes onto the plate
    nu = inner_u + 3
    nv = inner_v + 3
    u0 = min_u - cell
    v0 = min_v - cell

    buckets_h: list[list[list[float]]] = [[[] for _ in range(nv)] for _ in range(nu)]
    buckets_rgb: list[list[list[tuple[int, int, int]]]] = [[[] for _ in range(nv)] for _ in range(nu)]

    for (u, v, h), rgb in zip(projected, colors):
        iu = max(1, min(nu - 2, int(round((u - u0) / cell))))
        iv = max(1, min(nv - 2, int(round((v - v0) / cell))))
        buckets_h[iu][iv].append(h)
        buckets_rgb[iu][iv].append(rgb)

    occ = [[False] * nv for _ in range(nu)]
    grid_h = [[0.0] * nv for _ in range(nu)]
    grid_rgb: list[list[tuple[float, float, float]]] = [[(220.0, 210.0, 190.0)] * nv for _ in range(nu)]

    # Global mean RGB fallback
    mean_r = sum(c[0] for c in colors) / len(colors)
    mean_g = sum(c[1] for c in colors) / len(colors)
    mean_b = sum(c[2] for c in colors) / len(colors)

    for iu in range(1, nu - 1):
        for iv in range(1, nv - 1):
            hs = buckets_h[iu][iv]
            if hs:
                p92 = _robust_p92(hs)
                occ[iu][iv] = True
                grid_h[iu][iv] = p92
                rgbs = buckets_rgb[iu][iv]
                n_c = len(rgbs)
                grid_rgb[iu][iv] = (
                    sum(c[0] for c in rgbs) / n_c,
                    sum(c[1] for c in rgbs) / n_c,
                    sum(c[2] for c in rgbs) / n_c,
                )

    # Fill hollow interior cavities (e.g. smooth white rice center) + 2-pass morphological closing
    _fill_interior_4way_gaps(occ, grid_h, grid_rgb, max_span=18)
    for _ in range(2):
        new_occ = [row[:] for row in occ]
        for iu in range(1, nu - 1):
            for iv in range(1, nv - 1):
                if occ[iu][iv]:
                    continue
                nbrs = [
                    (iu + du, iv + dv)
                    for du in (-1, 0, 1)
                    for dv in (-1, 0, 1)
                    if (du != 0 or dv != 0) and occ[iu + du][iv + dv]
                ]
                horiz = occ[iu - 1][iv] and occ[iu + 1][iv]
                vert = occ[iu][iv - 1] and occ[iu][iv + 1]
                if len(nbrs) >= 4 or horiz or vert:
                    new_occ[iu][iv] = True
                    grid_h[iu][iv] = sum(grid_h[x][y] for x, y in nbrs) / len(nbrs)
                    grid_rgb[iu][iv] = (
                        sum(grid_rgb[x][y][0] for x, y in nbrs) / len(nbrs),
                        sum(grid_rgb[x][y][1] for x, y in nbrs) / len(nbrs),
                        sum(grid_rgb[x][y][2] for x, y in nbrs) / len(nbrs),
                    )
        occ = new_occ

    # Strip isolated 1-neighbor fringe spikes so edges stay smooth instead of sawtooth cliffs
    pruned_occ = [row[:] for row in occ]
    for iu in range(1, nu - 1):
        for iv in range(1, nv - 1):
            if not occ[iu][iv]:
                continue
            n4 = int(occ[iu - 1][iv]) + int(occ[iu + 1][iv]) + int(occ[iu][iv - 1]) + int(occ[iu][iv + 1])
            if n4 < 2:
                pruned_occ[iu][iv] = False
                grid_h[iu][iv] = 0.0
    occ = pruned_occ

    # Chamfered outer-rim taper: gently slope perimeter cells down so food rests cleanly instead of vertical cliffs
    taper_updates: list[tuple[int, int, float]] = []
    for iu in range(1, nu - 1):
        for iv in range(1, nv - 1):
            if not occ[iu][iv]:
                continue
            if not (occ[iu - 1][iv] and occ[iu + 1][iv] and occ[iu][iv - 1] and occ[iu][iv + 1]):
                taper_updates.append((iu, iv, grid_h[iu][iv] * 0.72))
    for iu, iv, new_h in taper_updates:
        grid_h[iu][iv] = new_h

    # Single edge-preserving height-only smooth pass (keeps food RGB crisp and avoids mountain blur)
    next_h = [[0.0] * nv for _ in range(nu)]
    for iu in range(1, nu - 1):
        for iv in range(1, nv - 1):
            if not occ[iu][iv]:
                continue
            h_sum = 0.0
            h_cnt = 0
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    ni, nj = iu + du, iv + dv
                    if not occ[ni][nj]:
                        continue
                    w = 6 if (du == 0 and dv == 0) else 1
                    h_sum += grid_h[ni][nj] * w
                    h_cnt += w
            next_h[iu][iv] = h_sum / h_cnt if h_cnt > 0 else grid_h[iu][iv]
    grid_h = next_h

    # Preserve peak measured height after smoothing
    peak = max((grid_h[iu][iv] for iu in range(nu) for iv in range(nv)), default=0.0)
    if peak > 1e-4 and height_cm > 0:
        h_scale = height_cm / peak
        for iu in range(nu):
            for iv in range(nv):
                grid_h[iu][iv] *= h_scale

    # Colorize boundary apron vertices (h=0) with gentle contact shading
    for iu in range(nu):
        for iv in range(nv):
            if occ[iu][iv]:
                continue
            nbrs = [
                grid_rgb[iu + du][iv + dv]
                for du in (-1, 0, 1)
                for dv in (-1, 0, 1)
                if 0 <= iu + du < nu and 0 <= iv + dv < nv and occ[iu + du][iv + dv]
            ]
            if nbrs:
                r_avg = sum(c[0] for c in nbrs) / len(nbrs)
                g_avg = sum(c[1] for c in nbrs) / len(nbrs)
                b_avg = sum(c[2] for c in nbrs) / len(nbrs)
                grid_rgb[iu][iv] = (r_avg * 0.90, g_avg * 0.90, b_avg * 0.90)
            else:
                grid_rgb[iu][iv] = (mean_r * 0.90, mean_g * 0.90, mean_b * 0.90)

    vert_index: dict[tuple[int, int], int] = {}
    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    def get_vid(iu: int, iv: int) -> int:
        key = (iu, iv)
        if key in vert_index:
            return vert_index[key]
        x = round((u0 + iu * cell) - cu, 3)
        y = round(grid_h[iu][iv] - ch, 3)
        z = round((v0 + iv * cell) - cv, 3)
        rc, gc, bc = grid_rgb[iu][iv]
        vid = len(vertices)
        vertices.append([
            x,
            y,
            z,
            int(max(0, min(255, round(rc)))),
            int(max(0, min(255, round(gc)))),
            int(max(0, min(255, round(bc)))),
        ])
        vert_index[key] = vid
        return vid

    for iu in range(nu - 1):
        for iv in range(nv - 1):
            occ_count = int(occ[iu][iv]) + int(occ[iu + 1][iv]) + int(occ[iu][iv + 1]) + int(occ[iu + 1][iv + 1])
            if occ_count < 3:
                continue
            v00 = get_vid(iu, iv)
            v10 = get_vid(iu + 1, iv)
            v01 = get_vid(iu, iv + 1)
            v11 = get_vid(iu + 1, iv + 1)
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    return {"vertices": vertices, "faces": faces}


def _triangulate_2d_polygon_earclip(pts_2d: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple 2D polygon (handles concave shapes without extra deps)."""
    n = len(pts_2d)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    # Signed area to determine CCW orientation
    area2 = 0.0
    for i in range(n):
        x0, y0 = pts_2d[i]
        x1, y1 = pts_2d[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    ccw = area2 >= 0.0
    idx = list(range(n)) if ccw else list(range(n - 1, -1, -1))

    def _cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _pt_in_tri(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        c1 = _cross(a, b, p)
        c2 = _cross(b, c, p)
        c3 = _cross(c, a, p)
        return c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9

    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_guard = n * n + 8
    while len(idx) > 3 and guard < max_guard:
        guard += 1
        clipped = False
        m = len(idx)
        for i in range(m):
            i_prev = idx[(i - 1) % m]
            i_curr = idx[i]
            i_next = idx[(i + 1) % m]
            a, b, c = pts_2d[i_prev], pts_2d[i_curr], pts_2d[i_next]
            if _cross(a, b, c) <= 1e-10:
                continue
            has_inside = False
            for j in idx:
                if j in (i_prev, i_curr, i_next):
                    continue
                if _pt_in_tri(pts_2d[j], a, b, c):
                    has_inside = True
                    break
            if not has_inside:
                tris.append((i_prev, i_curr, i_next))
                idx.pop(i)
                clipped = True
                break
        if not clipped:
            # Degenerate/self-intersecting loop: safe fan fallback
            for k in range(1, len(idx) - 1):
                tris.append((idx[0], idx[k], idx[k + 1]))
            idx = []
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def _extract_boundary_loops(faces) -> list[list[int]]:
    """Extract ordered boundary vertex loops from an open triangle mesh."""
    edge_counts: dict[tuple[int, int], int] = {}
    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        for u, v in ((a, b), (b, c), (c, a)):
            edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1

    adj: dict[int, list[int]] = {}
    for (u, v), cnt in edge_counts.items():
        if cnt == 1 and edge_counts.get((v, u), 0) == 0:
            adj.setdefault(u, []).append(v)

    loops: list[list[int]] = []
    used_edges: set[tuple[int, int]] = set()
    for start_u, nbrs in adj.items():
        for first_v in nbrs:
            if (start_u, first_v) in used_edges:
                continue
            loop = [start_u]
            used_edges.add((start_u, first_v))
            curr = first_v
            steps = 0
            while curr != start_u and steps < 20000:
                steps += 1
                loop.append(curr)
                cands = [nxt for nxt in adj.get(curr, ()) if (curr, nxt) not in used_edges]
                if not cands:
                    break
                nxt = cands[0]
                used_edges.add((curr, nxt))
                curr = nxt
            if curr == start_u and len(loop) >= 3:
                loops.append(loop)
    return loops


def build_true_3d_food_mesh_and_volume(
    mesh_xyz_cm,
    mesh_rgb,
    mesh_faces,
    plane: tuple[float, float, float, float],
    food_pts: list[Point3D],
    *,
    max_triangles: int = 22_000,
    food_match_radius_cm: float = 0.75,
) -> Optional[tuple[dict[str, list], Optional[float], bool]]:
    """Slice true 3D TSDF Marching Cubes mesh at plate plane, cap flat underside, and compute exact volume.

    Preserves overhangs, vertical walls, and gaps between separated food clumps (no 2.5D heightfield
    flattening, `binary_closing(2)`, or `0.72x` rim tapering).
    """
    if not food_pts or len(mesh_xyz_cm) < 4 or len(mesh_faces) < 4:
        return None
    try:
        import numpy as np  # type: ignore
        import open3d as o3d  # type: ignore
        import trimesh  # type: ignore
        from scipy.spatial import cKDTree  # type: ignore

        nx, ny, nz, d = plane
        ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
        ux = ny * ref[2] - nz * ref[1]
        uy = nz * ref[0] - nx * ref[2]
        uz = nx * ref[1] - ny * ref[0]
        u_norm = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        ux, uy, uz = ux / u_norm, uy / u_norm, uz / u_norm
        vx = ny * uz - nz * uy
        vy = nz * ux - nx * uz
        vz = nx * uy - ny * ux

        U_vec = np.array([ux, uy, uz], dtype=np.float64)
        N_vec = np.array([nx, ny, nz], dtype=np.float64)
        V_vec = np.array([vx, vy, vz], dtype=np.float64)

        food_arr = np.asarray(food_pts, dtype=np.float64)
        fu = food_arr @ U_vec
        fv = food_arr @ V_vec
        fh = np.maximum(0.0, food_arr @ N_vec + d)
        cu = 0.5 * float(fu.max() + fu.min())
        cv = 0.5 * float(fv.max() + fv.min())
        ch = 0.5 * round(float(fh.max()), 1)

        m_xyz = np.asarray(mesh_xyz_cm, dtype=np.float64)
        m_rgb = np.asarray(mesh_rgb, dtype=np.uint8)
        m_faces = np.asarray(mesh_faces, dtype=np.int32)

        h_all = m_xyz @ N_vec + d
        valid_h = np.all(np.isfinite(m_xyz), axis=1) & (h_all >= -0.05)
        cand_v = np.nonzero(valid_h)[0]
        if len(cand_v) < 4:
            return None

        tree = cKDTree(food_arr)
        dists, _ = tree.query(m_xyz[cand_v], k=1)
        keep_v_mask = np.zeros(len(m_xyz), dtype=bool)
        keep_v_mask[cand_v[dists <= food_match_radius_cm]] = True

        face_keep = keep_v_mask[m_faces[:, 0]] & keep_v_mask[m_faces[:, 1]] & keep_v_mask[m_faces[:, 2]]
        kept_faces = m_faces[face_keep]
        if len(kept_faces) < 12:
            return None

        used_v = np.unique(kept_faces)
        remap = np.full(len(m_xyz), -1, dtype=np.int32)
        remap[used_v] = np.arange(len(used_v), dtype=np.int32)
        sub_xyz = m_xyz[used_v]
        sub_rgb = m_rgb[used_v]
        sub_faces = remap[kept_faces]

        # Transform to plate-aligned frame [u - cu, h, v - cv] (y=0 is plate floor before final -ch shift)
        u_pos = sub_xyz @ U_vec - cu
        h_pos = np.maximum(0.0, sub_xyz @ N_vec + d)
        v_pos = sub_xyz @ V_vec - cv
        plate_verts = np.stack([u_pos, h_pos, v_pos], axis=1)

        # Remove tiny floating mesh shards while preserving separated multi-clump food islands
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(plate_verts)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(sub_faces)
        o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(sub_rgb.astype(np.float64) / 255.0)
        o3d_mesh.remove_degenerate_triangles()
        o3d_mesh.remove_duplicated_triangles()
        o3d_mesh.remove_non_manifold_edges()

        tri_clusters, cluster_n_tris, _ = o3d_mesh.cluster_connected_triangles()
        tri_clusters_np = np.asarray(tri_clusters)
        cluster_n_np = np.asarray(cluster_n_tris)
        if len(cluster_n_np) > 1:
            max_tris = int(cluster_n_np.max())
            min_keep_tris = max(20, int(0.02 * max_tris))
            drop_mask = np.array([cluster_n_np[c] < min_keep_tris for c in tri_clusters_np], dtype=bool)
            if not np.all(drop_mask):
                o3d_mesh.remove_triangles_by_mask(drop_mask)
                o3d_mesh.remove_unreferenced_vertices()

        if len(o3d_mesh.triangles) < 12:
            return None

        if len(o3d_mesh.triangles) > max_triangles:
            o3d_mesh = o3d_mesh.simplify_quadric_decimation(target_number_of_triangles=max_triangles)
            o3d_mesh.remove_unreferenced_vertices()

        verts_np = np.asarray(o3d_mesh.vertices, dtype=np.float64)
        faces_np = np.asarray(o3d_mesh.triangles, dtype=np.int32)
        cols_np = np.clip(
            np.round(np.asarray(o3d_mesh.vertex_colors, dtype=np.float64) * 255.0),
            0,
            255,
        ).astype(np.int32)
        if len(verts_np) < 4 or len(faces_np) < 4:
            return None

        # Close open underside boundary loops with vertical plate-contact skirts + ear-clipped y=0 caps.
        # Guard against floating TSDF ghost canopies: if >25% of boundary vertices hover >1.5 cm above
        # the plate floor, extruding them to y=0 would fabricate hollow vertical curtain walls/pillars.
        loops = _extract_boundary_loops(faces_np)
        total_loop_verts = sum(len(lp) for lp in loops)
        high_loop_verts = sum(
            1 for lp in loops for vid in lp if float(verts_np[vid][1]) > 1.5
        )
        if total_loop_verts > 0 and (high_loop_verts / float(total_loop_verts)) > 0.25:
            return None

        all_verts = verts_np.tolist()
        all_cols = cols_np.tolist()
        all_faces = faces_np.tolist()

        for loop in loops:
            floor_ids: list[int] = []
            poly_2d: list[tuple[float, float]] = []
            for vid in loop:
                vx_i, vy_i, vz_i = verts_np[vid]
                if float(vy_i) <= 0.02:
                    all_verts[vid][1] = 0.0
                    floor_ids.append(vid)
                else:
                    rc, gc, bc = cols_np[vid]
                    fid = len(all_verts)
                    all_verts.append([float(vx_i), 0.0, float(vz_i)])
                    all_cols.append([int(round(rc * 0.90)), int(round(gc * 0.90)), int(round(bc * 0.90))])
                    floor_ids.append(fid)
                poly_2d.append((float(vx_i), float(vz_i)))

            k = len(loop)
            for i in range(k):
                j = (i + 1) % k
                v0, v1 = loop[i], loop[j]
                f0, f1 = floor_ids[i], floor_ids[j]
                if v0 != f0 and f0 != f1 and v0 != f1:
                    all_faces.append([v0, f0, f1])
                if v0 != f1 and f1 != v1 and v0 != v1:
                    all_faces.append([v0, f1, v1])

            cap_tris = _triangulate_2d_polygon_earclip(poly_2d)
            for a_i, b_i, c_i in cap_tris:
                fa, fb, fc = floor_ids[a_i], floor_ids[b_i], floor_ids[c_i]
                if fa != fb and fb != fc and fa != fc:
                    # Underside normal points -Y (downward)
                    all_faces.append([fa, fc, fb])

        if len(all_verts) > 65535:
            return None

        # Compute exact per-component watertight 3D mesh volume (cm^3) via Trimesh
        tm = trimesh.Trimesh(
            vertices=np.asarray(all_verts, dtype=np.float64),
            faces=np.asarray(all_faces, dtype=np.int32),
            process=True,
        )
        trimesh.repair.fix_normals(tm)
        components = tm.split(only_watertight=False)
        watertight_vol = 0.0
        any_watertight = False
        for comp in components:
            if len(comp.faces) < 4:
                continue
            vol_c = abs(float(comp.volume))
            if comp.is_watertight and vol_c > 0.05:
                watertight_vol += vol_c
                any_watertight = True
            elif vol_c > 0.05:
                watertight_vol += vol_c

        mesh_vol_out = round(watertight_vol, 2) if watertight_vol > 0.1 else None

        # Shift Y by -ch to match plate-centered DigitalTwinViewer frame
        out_vertices = [
            [
                round(float(v[0]), 3),
                round(float(v[1]) - ch, 3),
                round(float(v[2]), 3),
                int(c[0]),
                int(c[1]),
                int(c[2]),
            ]
            for v, c in zip(all_verts, all_cols)
        ]
        out_faces = [[int(f[0]), int(f[1]), int(f[2])] for f in all_faces]
        return {"vertices": out_vertices, "faces": out_faces}, mesh_vol_out, any_watertight
    except Exception:
        return None


def bake_multiview_uv_texture_atlas(
    mesh: dict[str, list],
    plane: tuple[float, float, float, float],
    food_pts: list[Point3D],
    *,
    cm_per_unit: float,
    images_dir: Optional[Path],
    colmap_dir: Optional[Path],
    tex_size: int = 512,
    max_views: int = 4,
) -> Optional[tuple[str, list[float]]]:
    """Bake a compact 512x512 multi-view WebP/JPEG texture atlas projected from top calibrated views.

    Projects each texel `(x, y_surf, z)` of the plate-aligned food mesh back into up to `max_views`
    calibrated orbit frames and blends bilinear RGB samples weighted by camera view angle, yielding
    photo-identical surface detail (~25-55 KB) with zero UV seam artifacts.
    """
    verts = mesh.get("vertices") or []
    faces = mesh.get("faces") or []
    if (
        len(verts) < 3
        or len(faces) < 1
        or not food_pts
        or images_dir is None
        or colmap_dir is None
        or not images_dir.exists()
        or cm_per_unit <= 1e-6
    ):
        return None

    txt_dir = colmap_dir / "sparse_txt"
    if not (txt_dir / "cameras.txt").exists() or not (txt_dir / "images.txt").exists():
        return None

    try:
        import base64
        import io
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore
        from scipy import ndimage  # type: ignore
        from app.pipeline_c.colmap_io import parse_cameras_txt, parse_images_txt

        cameras = parse_cameras_txt(txt_dir / "cameras.txt")
        poses = parse_images_txt(txt_dir / "images.txt")
        if not poses:
            return None

        nx, ny, nz, d = plane
        ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
        ux = ny * ref[2] - nz * ref[1]
        uy = nz * ref[0] - nx * ref[2]
        uz = nx * ref[1] - ny * ref[0]
        u_norm = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        ux, uy, uz = ux / u_norm, uy / u_norm, uz / u_norm
        vx = ny * uz - nz * uy
        vy = nz * ux - nx * uz
        vz = nx * uy - ny * ux

        U_vec = np.array([ux, uy, uz], dtype=np.float64)
        N_vec = np.array([nx, ny, nz], dtype=np.float64)
        V_vec = np.array([vx, vy, vz], dtype=np.float64)

        food_arr = np.asarray(food_pts, dtype=np.float64)
        fu = food_arr @ U_vec
        fv = food_arr @ V_vec
        fh = np.maximum(0.0, food_arr @ N_vec + d)
        cu = 0.5 * float(fu.max() + fu.min())
        cv = 0.5 * float(fv.max() + fv.min())
        ch = 0.5 * round(float(fh.max()), 1)

        v_arr = np.asarray([[float(v[0]), float(v[1]), float(v[2])] for v in verts], dtype=np.float64)
        min_x, max_x = float(v_arr[:, 0].min()), float(v_arr[:, 0].max())
        min_z, max_z = float(v_arr[:, 2].min()), float(v_arr[:, 2].max())
        span_x = max(max_x - min_x, 0.5)
        span_z = max(max_z - min_z, 0.5)

        # Pad bounds by 2% so border texels stay cleanly inside [0, 1]
        pad_x = 0.02 * span_x
        pad_z = 0.02 * span_z
        bx0 = min_x - pad_x
        bz0 = min_z - pad_z
        bsx = span_x + 2.0 * pad_x
        bsz = span_z + 2.0 * pad_z

        # Rasterize mesh upper surface height y_surf(tz, tx) onto tex_size x tex_size grid
        grid_y = np.full((tex_size, tex_size), -1e9, dtype=np.float64)
        grid_occ = np.zeros((tex_size, tex_size), dtype=bool)
        tx = np.clip(np.rint(((v_arr[:, 0] - bx0) / bsx) * (tex_size - 1)).astype(np.int32), 0, tex_size - 1)
        tz = np.clip(np.rint(((v_arr[:, 2] - bz0) / bsz) * (tex_size - 1)).astype(np.int32), 0, tex_size - 1)
        np.maximum.at(grid_y, (tz, tx), v_arr[:, 1])
        grid_occ[tz, tx] = True

        # Also sample triangle centroids & mid-edges so large triangles fill height smoothly
        f_arr = np.asarray(faces, dtype=np.int32)
        if len(f_arr) > 0:
            v0 = v_arr[f_arr[:, 0]]
            v1 = v_arr[f_arr[:, 1]]
            v2 = v_arr[f_arr[:, 2]]
            for sample_pts in (
                (v0 + v1 + v2) / 3.0,
                0.5 * (v0 + v1),
                0.5 * (v1 + v2),
                0.5 * (v2 + v0),
            ):
                sx_i = np.clip(np.rint(((sample_pts[:, 0] - bx0) / bsx) * (tex_size - 1)).astype(np.int32), 0, tex_size - 1)
                sz_i = np.clip(np.rint(((sample_pts[:, 2] - bz0) / bsz) * (tex_size - 1)).astype(np.int32), 0, tex_size - 1)
                np.maximum.at(grid_y, (sz_i, sx_i), sample_pts[:, 1])
                grid_occ[sz_i, sx_i] = True

        if not np.any(grid_occ):
            return None

        # Fill gaps via nearest-surface height so every texel lifts to a smooth 3D point
        _, nearest_idx = ndimage.distance_transform_edt(~grid_occ, return_indices=True)
        y_surf = np.where(grid_occ, grid_y, grid_y[nearest_idx[0], nearest_idx[1]])

        # Build 3D world-space (COLMAP units) coordinates for every (tex_size x tex_size) texel
        u_lin = bx0 + (np.arange(tex_size, dtype=np.float64) / float(tex_size - 1)) * bsx
        v_lin = bz0 + (np.arange(tex_size, dtype=np.float64) / float(tex_size - 1)) * bsz
        uu, vv = np.meshgrid(u_lin, v_lin)  # shape (H, W) -> (tz, tx)
        h_cm = y_surf + ch  # height above plate plane (cm)

        # World point in cm: (uu + cu)*U + (h_cm - d)*N + (vv + cv)*V
        world_cm = (
            (uu + cu)[..., None] * U_vec
            + (h_cm - d)[..., None] * N_vec
            + (vv + cv)[..., None] * V_vec
        )
        world_col = (world_cm / float(cm_per_unit)).reshape(-1, 3)

        # Pick up to `max_views` well-spaced orbit frames with valid image files
        pose_names = [n for n in sorted(poses.keys()) if (images_dir / n).exists()]
        if not pose_names:
            return None
        step = max(1, len(pose_names) // max_views)
        chosen = pose_names[::step][:max_views]

        rgb_accum = np.zeros((tex_size * tex_size, 3), dtype=np.float64)
        w_accum = np.zeros((tex_size * tex_size,), dtype=np.float64)

        for name in chosen:
            pose = poses[name]
            cam = cameras.get(pose.camera_id)
            if cam is None:
                continue
            img = np.asarray(Image.open(images_dir / name).convert("RGB"), dtype=np.float64)
            ih, iw = img.shape[:2]

            R = np.asarray(pose.rotation_matrix(), dtype=np.float64)
            t = np.asarray(pose.t, dtype=np.float64)
            # View-angle quality weight: cameras looking more perpendicular to the plate rank higher
            cam_axis_world = R[2, :]  # optical axis in world coords
            cos_view = max(0.08, abs(float(np.dot(cam_axis_world, N_vec))))
            view_w = cos_view * cos_view

            cam_pts = world_col @ R.T + t
            zc = cam_pts[:, 2]
            front = zc > 0.05
            if not np.any(front):
                continue

            inv_z = np.zeros_like(zc)
            inv_z[front] = 1.0 / zc[front]
            px = (cam.fx * (cam_pts[:, 0] * inv_z) + cam.cx) * (iw / float(cam.width))
            py = (cam.fy * (cam_pts[:, 1] * inv_z) + cam.cy) * (ih / float(cam.height))

            valid = front & (px >= 1.0) & (px < iw - 2.0) & (py >= 1.0) & (py < ih - 2.0)
            if not np.any(valid):
                continue

            # Bilinear interpolation for crisp grain-level photo fidelity
            pxv = px[valid]
            pyv = py[valid]
            x0 = np.floor(pxv).astype(np.int32)
            y0 = np.floor(pyv).astype(np.int32)
            fx = (pxv - x0)[:, None]
            fy = (pyv - y0)[:, None]
            c00 = img[y0, x0]
            c10 = img[y0, x0 + 1]
            c01 = img[y0 + 1, x0]
            c11 = img[y0 + 1, x0 + 1]
            sampled = (
                c00 * (1.0 - fx) * (1.0 - fy)
                + c10 * fx * (1.0 - fy)
                + c01 * (1.0 - fx) * fy
                + c11 * fx * fy
            )
            rgb_accum[valid] += sampled * view_w
            w_accum[valid] += view_w

        covered = w_accum > 1e-6
        if float(covered.mean()) < 0.25:
            return None

        tex_rgb = np.zeros((tex_size * tex_size, 3), dtype=np.float64)
        tex_rgb[covered] = rgb_accum[covered] / w_accum[covered, None]
        tex_img = tex_rgb.reshape(tex_size, tex_size, 3)
        cov_2d = covered.reshape(tex_size, tex_size)
        if not np.all(cov_2d):
            _, fill_idx = ndimage.distance_transform_edt(~cov_2d, return_indices=True)
            tex_img = np.where(cov_2d[..., None], tex_img, tex_img[fill_idx[0], fill_idx[1]])

        pil_tex = Image.fromarray(np.clip(np.rint(tex_img), 0, 255).astype(np.uint8), mode="RGB")
        buf = io.BytesIO()
        mime = "image/webp"
        try:
            pil_tex.save(buf, format="WEBP", quality=82, method=4)
        except Exception:
            buf = io.BytesIO()
            mime = "image/jpeg"
            pil_tex.save(buf, format="JPEG", quality=84, optimize=True)

        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        data_uri = f"data:{mime};base64,{b64}"
        bounds = [round(bx0, 4), round(bz0, 4), round(bsx, 4), round(bsz, 4)]
        return data_uri, bounds
    except Exception:
        return None


def compute_dimensions_and_preview(
    food_points: list[Point3D],
    plane: tuple[float, float, float, float],
    *,
    food_colors: Optional[list[tuple[int, int, int]]] = None,
    max_preview_points: int = 6000,
) -> tuple[dict[str, float], list[list[float]], dict[str, list]]:
    """Compute plate-aligned (length_cm, width_cm, height_cm), true-color points, and solid 3D mesh."""
    if not food_points:
        return {"length_cm": 0.0, "width_cm": 0.0, "height_cm": 0.0}, [], {"vertices": [], "faces": []}

    colors = (
        food_colors
        if (food_colors is not None and len(food_colors) == len(food_points))
        else [(232, 222, 200)] * len(food_points)
    )

    nx, ny, nz, d = plane
    ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    ux = ny * ref[2] - nz * ref[1]
    uy = nz * ref[0] - nx * ref[2]
    uz = nx * ref[1] - ny * ref[0]
    u_norm = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
    ux, uy, uz = ux / u_norm, uy / u_norm, uz / u_norm

    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux

    projected: list[tuple[float, float, float]] = []
    for x, y, z in food_points:
        u = x * ux + y * uy + z * uz
        v = x * vx + y * vy + z * vz
        h = max(0.0, nx * x + ny * y + nz * z + d)
        projected.append((u, v, h))

    us = [p[0] for p in projected]
    vs = [p[1] for p in projected]
    hs = [p[2] for p in projected]
    span_u = max(us) - min(us)
    span_v = max(vs) - min(vs)
    hs_sorted = sorted(hs)
    height_cm = hs_sorted[min(len(hs_sorted) - 1, int(0.98 * (len(hs_sorted) - 1)))]

    length_cm = round(max(span_u, span_v), 1)
    width_cm = round(min(span_u, span_v), 1)
    height_cm = round(height_cm, 1)

    cu = (max(us) + min(us)) / 2.0
    cv = (max(vs) + min(vs)) / 2.0
    ch = height_cm / 2.0

    step = max(1, len(projected) // max_preview_points)
    preview_pts: list[list[float]] = []
    for (u, v, h), (r, g, b) in zip(projected[::step][:max_preview_points], colors[::step][:max_preview_points]):
        preview_pts.append([round(u - cu, 2), round(h - ch, 2), round(v - cv, 2), int(r), int(g), int(b)])

    mesh = build_food_surface_mesh(
        projected,
        colors,
        cu=cu,
        cv=cv,
        ch=ch,
        height_cm=height_cm,
    )

    dims = {
        "length_cm": length_cm,
        "width_cm": width_cm,
        "height_cm": height_cm,
    }
    return dims, preview_pts, mesh


def trim_plate_apron_points(
    food_pts: list[Point3D],
    food_colors: list[tuple[int, int, int]],
    plane: tuple[float, float, float, float],
    *,
    max_food_radius_cm: float = 15.0,
) -> tuple[list[Point3D], list[tuple[int, int, int]]]:
    """Strip raised plate-rim aprons and distant background points around the central food mound."""
    if len(food_pts) < 24:
        return food_pts, food_colors

    nx, ny, nz, d = plane
    ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    ux = ny * ref[2] - nz * ref[1]
    uy = nz * ref[0] - nx * ref[2]
    uz = nx * ref[1] - ny * ref[0]
    u_norm = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
    ux, uy, uz = ux / u_norm, uy / u_norm, uz / u_norm
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux

    uvh: list[tuple[float, float, float]] = []
    for x, y, z in food_pts:
        u = x * ux + y * uy + z * uz
        v = x * vx + y * vy + z * vz
        h = max(0.0, nx * x + ny * y + nz * z + d)
        uvh.append((u, v, h))

    h_max = max(p[2] for p in uvh)
    if h_max <= 1e-4:
        return food_pts, food_colors

    # Height-squared weighted centroid locks onto the food mound rather than a flat plate apron
    w_sum = sum(p[2] * p[2] + 1e-4 for p in uvh)
    cu = sum(p[0] * (p[2] * p[2] + 1e-4) for p in uvh) / w_sum
    cv = sum(p[1] * (p[2] * p[2] + 1e-4) for p in uvh) / w_sum

    radii = sorted(math.hypot(u - cu, v - cv) for u, v, _ in uvh)
    r95 = radii[min(len(radii) - 1, int(0.95 * len(radii)))]
    apron_r_thresh = 0.65 * r95
    apron_h_thresh = 0.18 * h_max

    def _rgb_dist(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
        return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2)

    def _median_rgb(cols: list[tuple[int, int, int]]) -> tuple[float, float, float]:
        n = len(cols)
        mid = n // 2
        rs = sorted(c[0] for c in cols)
        gs = sorted(c[1] for c in cols)
        bs = sorted(c[2] for c in cols)
        return (float(rs[mid]), float(gs[mid]), float(bs[mid]))

    # 360° encircling raised plate-rim detection (safe for one-sided multi-item side dishes)
    rim_active = False
    rim_outer_r = 0.0
    rim_inner_r = 0.0
    rim_color_distinct = False
    core_rgb = (220.0, 220.0, 220.0)
    rim_rgb = (220.0, 220.0, 220.0)

    core_radii: list[float] = []
    core_cols: list[tuple[int, int, int]] = []
    for col, (u, v, h) in zip(food_colors, uvh):
        if h >= 0.45 * h_max:
            core_radii.append(math.hypot(u - cu, v - cv))
            core_cols.append(col)

    if len(core_radii) >= 10:
        core_radii.sort()
        r_core = core_radii[min(len(core_radii) - 1, int(0.90 * len(core_radii)))]
        core_rgb = _median_rgb(core_cols)
        rim_outer_r = max(0.72 * r95, r_core * 1.20, 6.0)
        rim_inner_r = max(r_core * 0.88, 4.0)
        sectors: set[int] = set()
        outer_low_cols: list[tuple[int, int, int]] = []
        for col, (u, v, h) in zip(food_colors, uvh):
            r = math.hypot(u - cu, v - cv)
            if r > rim_outer_r and h < 0.45 * h_max:
                ang = math.atan2(v - cv, u - cu)
                sec = int(((ang + math.pi) / (2.0 * math.pi)) * 12.0) % 12
                sectors.add(sec)
                outer_low_cols.append(col)
        if len(sectors) >= 6 and outer_low_cols:
            rim_active = True
            rim_rgb = _median_rgb(outer_low_cols)
            rim_color_distinct = _rgb_dist(rim_rgb, core_rgb) >= 35.0

    trimmed_pts: list[Point3D] = []
    trimmed_cols: list[tuple[int, int, int]] = []
    for pt, col, (u, v, h) in zip(food_pts, food_colors, uvh):
        r = math.hypot(u - cu, v - cv)
        if r > max_food_radius_cm:
            continue
        if r > apron_r_thresh and h < apron_h_thresh:
            continue
        if rim_active:
            col_f = (float(col[0]), float(col[1]), float(col[2]))
            if rim_color_distinct:
                # Color-distinct plate rim: strip rim-colored points without shaving off valid food skirt
                if r > rim_inner_r and h < 0.55 * h_max:
                    if _rgb_dist(col_f, rim_rgb) <= 55.0 and _rgb_dist(col_f, core_rgb) > 45.0:
                        continue
                if r > rim_outer_r and h < 0.45 * h_max and _rgb_dist(col_f, core_rgb) > 45.0:
                    continue
            elif r > rim_outer_r and h < 0.45 * h_max:
                continue
        trimmed_pts.append(pt)
        trimmed_cols.append(col)

    if len(trimmed_pts) < 20:
        return food_pts, food_colors
    return trimmed_pts, trimmed_cols


def strip_low_plate_floor_points(
    food_pts: list[Point3D],
    food_colors: list[tuple[int, int, int]],
    plane: tuple[float, float, float, float],
    *,
    plate_rgb_ref: Optional[tuple[float, float, float]] = None,
) -> tuple[list[Point3D], list[tuple[int, int, int]]]:
    """Remove flat glossy plate-floor bleed clinging to the bottom edge of the food mound.

    Handles both high-contrast foods (chicken/greens on white plate) and the hardest case
    (warm white rice on cool glossy white porcelain) using height + color/warmth separation
    against the exposed plate color. Never drops thin flat foods when height is uniformly low.
    """
    if len(food_pts) < 40 or len(food_colors) != len(food_pts):
        return food_pts, food_colors

    nx, ny, nz, d = plane
    hs = [max(0.0, nx * p[0] + ny * p[1] + nz * p[2] + d) for p in food_pts]
    h_sorted = sorted(hs)
    n = len(hs)
    h_p95 = h_sorted[min(n - 1, int(0.95 * (n - 1)))]
    # Preserve ultra-thin flat foods (e.g., thin omelet/tortilla/steak slice < 1.0 cm)
    if h_p95 < 1.0:
        return food_pts, food_colors

    low_h_thresh = min(0.45, max(0.28, 0.25 * h_p95))

    def _median_rgb(cols: list[tuple[int, int, int]]) -> tuple[float, float, float]:
        m = len(cols) // 2
        rs = sorted(c[0] for c in cols)
        gs = sorted(c[1] for c in cols)
        bs = sorted(c[2] for c in cols)
        return (float(rs[m]), float(gs[m]), float(bs[m]))

    def _rgb_dist(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
        return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2)

    core_cols = [c for c, h in zip(food_colors, hs) if h >= 0.55 * h_p95]
    if len(core_cols) < 12:
        return food_pts, food_colors
    core_rgb = _median_rgb(core_cols)
    core_warmth = core_rgb[0] - core_rgb[2]

    if plate_rgb_ref is not None:
        plate_rgb = plate_rgb_ref
    else:
        low_cols = [c for c, h in zip(food_colors, hs) if h <= low_h_thresh]
        if len(low_cols) < 12:
            return food_pts, food_colors
        plate_rgb = _median_rgb(low_cols)

    plate_warmth = plate_rgb[0] - plate_rgb[2]
    color_sep = _rgb_dist(core_rgb, plate_rgb)
    warmth_sep = core_warmth - plate_warmth
    if color_sep < 10.0 and warmth_sep < 5.0:
        return food_pts, food_colors

    kept_pts: list[Point3D] = []
    kept_cols: list[tuple[int, int, int]] = []
    for pt, col, h in zip(food_pts, food_colors, hs):
        if h <= low_h_thresh:
            cf = (float(col[0]), float(col[1]), float(col[2]))
            d_plate = _rgb_dist(cf, plate_rgb)
            d_core = _rgb_dist(cf, core_rgb)
            c_warmth = cf[0] - cf[2]
            is_plate_color = color_sep >= 14.0 and d_plate + 4.0 < d_core
            is_cooler_porcelain = warmth_sep >= 5.0 and (c_warmth <= core_warmth - 4.0)
            if is_plate_color or is_cooler_porcelain:
                continue
        kept_pts.append(pt)
        kept_cols.append(col)

    if len(kept_pts) < max(30, int(0.25 * n)):
        return food_pts, food_colors
    return kept_pts, kept_cols


def _orient_plane_toward_cameras(
    a: float,
    b: float,
    c: float,
    d_val: float,
    colmap_dir: Optional[Path],
    cm_per_unit: float,
) -> Optional[tuple[float, float, float, float]]:
    """Orient plane normal so cameras sit on the positive side (never flips upside down on dark tables)."""
    if colmap_dir is None or cm_per_unit <= 1e-6:
        return None
    images_txt = colmap_dir / "sparse_txt" / "images.txt"
    if not images_txt.exists():
        return None
    try:
        from app.pipeline_c.colmap_io import parse_images_txt

        poses = parse_images_txt(images_txt)
        if not poses:
            return None
        signed_cams: list[float] = []
        for pose in poses.values():
            R = pose.rotation_matrix()
            tx, ty, tz = pose.t
            # Camera center C = -R^T * t (in cm)
            cx = -(R[0][0] * tx + R[1][0] * ty + R[2][0] * tz) * cm_per_unit
            cy = -(R[0][1] * tx + R[1][1] * ty + R[2][1] * tz) * cm_per_unit
            cz = -(R[0][2] * tx + R[1][2] * ty + R[2][2] * tz) * cm_per_unit
            signed_cams.append(a * cx + b * cy + c * cz + d_val)
        signed_cams.sort()
        med = signed_cams[len(signed_cams) // 2]
        if med < 0.0:
            return (-a, -b, -c, -d_val)
        return (a, b, c, d_val)
    except Exception:
        return None


def _fit_local_plate_ring_plane(
    clean_pts,
    *,
    colmap_dir: Optional[Path],
    cm_per_unit: float,
    food_box_2d: Optional[list[float]],
    plate_box_2d: Optional[list[float]] = None,
    plate_mask_2d=None,
    ref_image_name: Optional[str] = None,
) -> Optional[tuple[float, float, float, float]]:
    """Fit a camera-oriented RANSAC plane to the exposed plate mask (or plate ring around `food_box_2d`)."""
    has_mask = plate_mask_2d is not None
    if colmap_dir is None or cm_per_unit <= 1e-6 or (not has_mask and (not food_box_2d or len(food_box_2d) != 4)):
        return None
    txt_dir = colmap_dir / "sparse_txt"
    if not (txt_dir / "cameras.txt").exists() or not (txt_dir / "images.txt").exists():
        return None
    try:
        import numpy as np
        import open3d as o3d
        from app.pipeline_c.colmap_io import parse_cameras_txt, parse_images_txt

        cameras = parse_cameras_txt(txt_dir / "cameras.txt")
        poses = parse_images_txt(txt_dir / "images.txt")
        if not poses:
            return None
        pose_names = sorted(poses.keys())
        if ref_image_name and ref_image_name in poses:
            ref_name = ref_image_name
        elif ref_image_name:
            all_names = sorted(set(pose_names) | {ref_image_name})
            t_idx = all_names.index(ref_image_name)
            ref_name = min(pose_names, key=lambda pn: abs(all_names.index(pn) - t_idx))
        else:
            ref_name = pose_names[len(pose_names) // 2]

        pose = poses[ref_name]
        cam = cameras.get(pose.camera_id)
        if cam is None:
            return None

        pts_col = np.asarray(clean_pts, dtype=np.float64) / cm_per_unit
        R = np.asarray(pose.rotation_matrix(), dtype=np.float64)
        t = np.asarray(pose.t, dtype=np.float64)
        cam_pts = pts_col @ R.T + t
        zc = cam_pts[:, 2]
        front = zc > 0.05
        if not np.any(front):
            return None
        inv_z = np.zeros_like(zc)
        inv_z[front] = 1.0 / zc[front]
        u_norm = (cam.fx * (cam_pts[:, 0] * inv_z) + cam.cx) / float(cam.width)
        v_norm = (cam.fy * (cam_pts[:, 1] * inv_z) + cam.cy) / float(cam.height)

        ring_mask = None
        if has_mask:
            pm = np.asarray(plate_mask_2d, dtype=bool)
            if pm.ndim == 2 and pm.shape[0] > 0 and pm.shape[1] > 0:
                mh, mw = pm.shape
                px = np.rint(u_norm * float(mw)).astype(np.int32)
                py = np.rint(v_norm * float(mh)).astype(np.int32)
                in_img = front & (px >= 0) & (px < mw) & (py >= 0) & (py < mh)
                cand = np.zeros(len(clean_pts), dtype=bool)
                cand[in_img] = pm[py[in_img], px[in_img]]
                if int(cand.sum()) >= 80:
                    z_med = float(np.median(zc[cand]))
                    cand &= np.abs(zc - z_med) <= (12.0 / cm_per_unit)
                    if int(cand.sum()) >= 80:
                        ring_mask = cand

        if ring_mask is None:
            if not food_box_2d or len(food_box_2d) != 4:
                return None
            fymin, fxmin, fymax, fxmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in food_box_2d]
            if plate_box_2d and len(plate_box_2d) == 4:
                pymin, pxmin, pymax, pxmax = [max(0.0, min(1000.0, float(v))) / 1000.0 for v in plate_box_2d]
                pcu = 0.5 * (pxmin + pxmax)
                pcv = 0.5 * (pymin + pymax)
                prx = max(0.5 * (pxmax - pxmin), 0.05)
                pry = max(0.5 * (pymax - pymin), 0.05)
                in_plate = front & ((((u_norm - pcu) / prx) ** 2 + ((v_norm - pcv) / pry) ** 2) <= 1.0)
            else:
                fw = max(fxmax - fxmin, 0.05)
                fh = max(fymax - fymin, 0.05)
                pxmin, pxmax = max(0.0, fxmin - 0.45 * fw), min(1.0, fxmax + 0.45 * fw)
                pymin, pymax = max(0.0, fymin - 0.45 * fh), min(1.0, fymax + 0.45 * fh)
                in_plate = front & (u_norm >= pxmin) & (u_norm <= pxmax) & (v_norm >= pymin) & (v_norm <= pymax)
            if int(in_plate.sum()) < 80:
                return None
            z_med = float(np.median(zc[in_plate]))
            in_plate &= np.abs(zc - z_med) <= (12.0 / cm_per_unit)
            in_food = (u_norm >= fxmin) & (u_norm <= fxmax) & (v_norm >= fymin) & (v_norm <= fymax)
            ring_mask = in_plate & (~in_food)
            if int(ring_mask.sum()) < 80:
                return None

        ring_pcd = o3d.geometry.PointCloud()
        ring_pcd.points = o3d.utility.Vector3dVector(np.asarray(clean_pts[ring_mask], dtype=np.float64))
        plane_model, inliers = ring_pcd.segment_plane(
            distance_threshold=0.25, ransac_n=3, num_iterations=1500
        )
        if len(inliers) < 30:
            return None
        a, b, c, d_val = [float(v) for v in plane_model]
        oriented = _orient_plane_toward_cameras(a, b, c, d_val, colmap_dir, cm_per_unit)
        result = oriented if oriented is not None else (a, b, c, d_val)
        # Reject implausibly tilted planes (>65 deg off the reference camera optical axis)
        cos_tilt = abs(float(result[0] * R[2, 0] + result[1] * R[2, 1] + result[2] * R[2, 2]))
        if cos_tilt < 0.4226:
            return None
        return result
    except Exception:
        return None


def _quat_wxyz_to_rotmat(q):
    import numpy as np  # type: ignore

    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[:, 0, 1] = 2.0 * (xy - wz)
    R[:, 0, 2] = 2.0 * (xz + wy)
    R[:, 1, 0] = 2.0 * (xy + wz)
    R[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[:, 1, 2] = 2.0 * (yz - wx)
    R[:, 2, 0] = 2.0 * (xz - wy)
    R[:, 2, 1] = 2.0 * (yz + wx)
    R[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def _rotmat_to_quat_wxyz(R):
    import numpy as np  # type: ignore

    n = len(R)
    q = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        m = R[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            q[i, 0] = 0.25 * s
            q[i, 1] = (m[2, 1] - m[1, 2]) / s
            q[i, 2] = (m[0, 2] - m[2, 0]) / s
            q[i, 3] = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12)) * 2.0
            q[i, 0] = (m[2, 1] - m[1, 2]) / s
            q[i, 1] = 0.25 * s
            q[i, 2] = (m[0, 1] + m[1, 0]) / s
            q[i, 3] = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12)) * 2.0
            q[i, 0] = (m[0, 2] - m[2, 0]) / s
            q[i, 1] = (m[0, 1] + m[1, 0]) / s
            q[i, 2] = 0.25 * s
            q[i, 3] = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12)) * 2.0
            q[i, 0] = (m[1, 0] - m[0, 1]) / s
            q[i, 1] = (m[0, 2] + m[2, 0]) / s
            q[i, 2] = (m[1, 2] + m[2, 1]) / s
            q[i, 3] = 0.25 * s
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(norms, 1e-8)
    neg = q[:, 0] < 0.0
    q[neg] = -q[neg]
    return q.astype(np.float32)


def extract_food_splats_in_plate_frame(
    gsplat_npz_path: Path,
    cm_per_unit: float,
    plane: tuple[float, float, float, float],
    food_pts: list[Point3D],
    *,
    max_splats: int = 16_000,
) -> Optional[dict]:
    """Crop trained 3DGS Gaussians to the food region and transform into plate-aligned cm frame.

    Preserves full anisotropic covariance: `Sigma_twin = M @ Sigma_world @ M.T`, handling
    the reflection in `M = [U; N; V]` cleanly via `R_twin = S_z @ (R_rh @ R_q) @ S_z` (det=+1).
    """
    if not food_pts or not gsplat_npz_path.exists() or gsplat_npz_path.suffix.lower() != ".npz":
        return None
    try:
        import numpy as np  # type: ignore
        from scipy.spatial import cKDTree  # type: ignore

        with np.load(str(gsplat_npz_path)) as data:
            if not all(k in data for k in ("xyz", "rgb", "scales", "quats", "opacities")):
                return None
            xyz_raw = np.asarray(data["xyz"], dtype=np.float64)
            rgb_is_u8 = data["rgb"].dtype == np.uint8
            rgb_raw = np.asarray(data["rgb"], dtype=np.float32)
            scales_raw = np.asarray(data["scales"], dtype=np.float64)
            quats_raw = np.asarray(data["quats"], dtype=np.float64)
            opa_is_u8 = data["opacities"].dtype == np.uint8
            opa_raw = np.asarray(data["opacities"], dtype=np.float32)

        if len(xyz_raw) == 0:
            return None
        if not rgb_is_u8 and float(rgb_raw.max()) <= 1.0 + 1e-3:
            rgb_raw = rgb_raw * 255.0
        if opa_is_u8 or float(opa_raw.max()) > 1.0 + 1e-3:
            opa_f = np.clip(opa_raw / 255.0, 0.0, 1.0)
        else:
            opa_f = np.clip(opa_raw, 0.0, 1.0)

        xyz_cm = xyz_raw * float(cm_per_unit)
        scales_cm = scales_raw * float(cm_per_unit)

        nx, ny, nz, d = plane
        ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
        ux = ny * ref[2] - nz * ref[1]
        uy = nz * ref[0] - nx * ref[2]
        uz = nx * ref[1] - ny * ref[0]
        u_norm = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        ux, uy, uz = ux / u_norm, uy / u_norm, uz / u_norm
        vx = ny * uz - nz * uy
        vy = nz * ux - nx * uz
        vz = nx * uy - ny * ux

        # Replicate exact plate center (cu, cv, ch) from compute_dimensions_and_preview
        food_arr = np.asarray(food_pts, dtype=np.float64)
        U_vec = np.array([ux, uy, uz], dtype=np.float64)
        N_vec = np.array([nx, ny, nz], dtype=np.float64)
        V_vec = np.array([vx, vy, vz], dtype=np.float64)
        fu = food_arr @ U_vec
        fv = food_arr @ V_vec
        fh = np.maximum(0.0, food_arr @ N_vec + d)
        food_h_max = float(fh.max())
        cu = 0.5 * float(fu.max() + fu.min())
        cv = 0.5 * float(fv.max() + fv.min())
        ch = 0.5 * round(food_h_max, 1)

        # Crop to food-only Gaussians near the segmented TSDF food points & above plate floor
        finite = np.all(np.isfinite(xyz_cm), axis=1) & np.all(np.isfinite(scales_cm), axis=1) & np.all(np.isfinite(quats_raw), axis=1)
        h_all = xyz_cm @ N_vec + d
        cand_mask = finite & (opa_f >= 0.10) & (h_all >= -0.05) & (h_all <= food_h_max + 0.5)
        if not np.any(cand_mask):
            return None
        cand_idx = np.nonzero(cand_mask)[0]
        tree = cKDTree(food_arr)
        dists, _ = tree.query(xyz_cm[cand_idx], k=1)
        keep_idx = cand_idx[dists <= 0.8]
        if len(keep_idx) < 16:
            return None

        k_scales = scales_cm[keep_idx]
        k_max = k_scales.max(axis=1)
        k_min = np.maximum(k_scales.min(axis=1), 1e-4)
        clean_shape = (k_max <= 1.2) & ((k_max / k_min) <= 5.0)
        if int(np.sum(clean_shape)) >= 16:
            keep_idx = keep_idx[clean_shape]

        sel_xyz = xyz_cm[keep_idx]
        sel_scales = np.clip(scales_cm[keep_idx], 0.03, 0.55).astype(np.float32)
        sel_scales = np.minimum(sel_scales, sel_scales.min(axis=1, keepdims=True) * 4.0)
        sel_quats = quats_raw[keep_idx]
        sel_rgb = np.clip(np.rint(rgb_raw[keep_idx]), 0, 255).astype(np.uint8)
        sel_opa = opa_f[keep_idx]

        # Prioritize prominent splats if count exceeds max_splats
        if len(keep_idx) > max_splats:
            score = sel_opa * np.cbrt(np.maximum(sel_scales[:, 0] * sel_scales[:, 1] * sel_scales[:, 2], 1e-9))
            top_order = np.argsort(score)[::-1][:max_splats]
            sel_xyz = sel_xyz[top_order]
            sel_scales = sel_scales[top_order]
            sel_quats = sel_quats[top_order]
            sel_rgb = sel_rgb[top_order]
            sel_opa = sel_opa[top_order]

        # Transform positions into plate-aligned Digital Twin frame [u - cu, h - ch, v - cv]
        u_pos = sel_xyz @ U_vec - cu
        h_pos = (sel_xyz @ N_vec + d) - ch
        v_pos = sel_xyz @ V_vec - cv
        twin_xyz = np.stack([u_pos, h_pos, v_pos], axis=1).astype(np.float32)

        # Transform rotations preserving covariance: Sigma_twin = M @ Sigma_world @ M.T
        q_norm = np.linalg.norm(sel_quats, axis=1, keepdims=True)
        sel_quats = sel_quats / np.maximum(q_norm, 1e-8)
        R_q = _quat_wxyz_to_rotmat(sel_quats)
        R_rh = np.stack([U_vec, N_vec, -V_vec], axis=0)  # det = +1
        R_g = np.einsum("ab,nbc->nac", R_rh, R_q)
        # Apply S_z @ R_g @ S_z (flips row 2 and col 2, keeping det=+1 and exact covariance)
        R_twin = R_g.copy()
        R_twin[:, 2, :] = -R_twin[:, 2, :]
        R_twin[:, :, 2] = -R_twin[:, :, 2]
        twin_quats = _rotmat_to_quat_wxyz(R_twin)

        alpha_u8 = np.clip(np.rint(sel_opa * 255.0), 0, 255).astype(np.uint8)[:, None]
        twin_rgba = np.concatenate([sel_rgb, alpha_u8], axis=1)
        return {
            "xyz": twin_xyz,
            "scales": sel_scales,
            "quats": twin_quats,
            "rgba": twin_rgba,
            "count": int(len(twin_xyz)),
        }
    except Exception:
        return None


def estimate_volume_cm3(
    ply_path: Path,
    scale_json: Path,
    out_json: Path,
    *,
    voxel_size_cm: float = 0.4,
    images_dir: Optional[Path] = None,
    colmap_dir: Optional[Path] = None,
    food_box_2d: Optional[list[float]] = None,
    plate_box_2d: Optional[list[float]] = None,
    food_hints: Optional[list[str]] = None,
    ref_image_name: Optional[str] = None,
    gsplat_npz_path: Optional[Path] = None,
    container_type: str = "plate",
) -> dict:
    """Segment food from table/plate via RANSAC + 2D->3D Food Masking + multi-cluster DBSCAN."""
    scale_meta = json.loads(scale_json.read_text(encoding="utf-8"))
    cm_per_unit = float(scale_meta.get("cm_per_colmap_unit", 10.0))

    raw_points, raw_colors = load_point_cloud_with_rgb(ply_path)
    if len(raw_points) < 20:
        raise RuntimeError(f"Point cloud too sparse for volume estimation ({len(raw_points)} pts).")

    # Scale into real-world centimeters while keeping true RGB colors mapped
    scaled_pts: list[Point3D] = [
        (x * cm_per_unit, y * cm_per_unit, z * cm_per_unit) for x, y, z in raw_points
    ]
    color_by_pt: dict[Point3D, tuple[int, int, int]] = dict(zip(scaled_pts, raw_colors))
    food_colors: list[tuple[int, int, int]] = []

    container = (container_type or "plate").strip().lower()
    low_confidence_container = container == "bowl"
    cluster_count = 1

    # Prefer Open3D for large point clouds when available; fall back to pure-Python RANSAC+DBSCAN
    method = "ransac_multicluster_p92_voxel"
    convex_hull_cm3: Optional[float] = None
    try:
        import numpy as np
        import open3d as o3d
        import trimesh

        np.random.seed(42)
        if hasattr(o3d.utility, "random") and hasattr(o3d.utility.random, "seed"):
            o3d.utility.random.seed(42)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(scaled_pts, dtype=np.float64))
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(raw_colors, dtype=np.float64) / 255.0)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=12, std_ratio=3.0)

        clean_pts = np.asarray(pcd.points)
        clean_cols = np.asarray(pcd.colors)
        med_center = np.median(clean_pts, axis=0)
        dists = np.linalg.norm(clean_pts - med_center, axis=1)
        r95 = float(np.percentile(dists, 95))
        central_idx = np.nonzero(dists <= max(r95, 30.0))[0].tolist()
        plane_fit_pcd = pcd.select_by_index(central_idx) if len(central_idx) >= 20 else pcd

        # Run Grounded-SAM 2 once on GPU to get both clean_plate_mask (for h=0 plane) and food_masks (for 3D carving)
        gsam2_food_masks: Optional[dict[str, object]] = None
        ref_clean_plate_mask = None
        gsam2_bundle = try_grounded_sam2_multiview_masks(
            images_dir,
            colmap_dir,
            food_box_2d=food_box_2d,
            plate_box_2d=plate_box_2d,
            food_hints=food_hints,
            ref_image_name=ref_image_name,
        )
        if gsam2_bundle is not None:
            gsam2_food_masks, gsam2_plate_masks, gsam2_ref_name = gsam2_bundle
            ref_clean_plate_mask = gsam2_plate_masks.get(gsam2_ref_name)

        local_plane = _fit_local_plate_ring_plane(
            clean_pts,
            colmap_dir=colmap_dir,
            cm_per_unit=cm_per_unit,
            food_box_2d=food_box_2d,
            plate_box_2d=plate_box_2d,
            plate_mask_2d=ref_clean_plate_mask,
            ref_image_name=ref_image_name,
        )
        if local_plane is not None:
            a, b, c, d_val = local_plane
            signed_all = clean_pts[:, 0] * a + clean_pts[:, 1] * b + clean_pts[:, 2] * c + d_val
        else:
            plane_model, _ = plane_fit_pcd.segment_plane(
                distance_threshold=0.25, ransac_n=3, num_iterations=1500
            )
            a, b, c, d_val = [float(v) for v in plane_model]
            cam_oriented = _orient_plane_toward_cameras(a, b, c, d_val, colmap_dir, cm_per_unit)
            if cam_oriented is not None:
                a, b, c, d_val = cam_oriented
                signed_all = clean_pts[:, 0] * a + clean_pts[:, 1] * b + clean_pts[:, 2] * c + d_val
            else:
                signed_all = clean_pts[:, 0] * a + clean_pts[:, 1] * b + clean_pts[:, 2] * c + d_val
                non_plane_mask = np.abs(signed_all) > 0.25
                if int(np.sum(non_plane_mask)) >= 10:
                    if float(np.mean(signed_all[non_plane_mask])) < 0:
                        a, b, c, d_val = -a, -b, -c, -d_val
                        signed_all = -signed_all

        # If ArUco 3D plane normal is available and the fitted plate plane tilted >15°
        # (e.g. pulled by a transparent glass tabletop), snap to the ArUco table normal.
        aruco_n = scale_meta.get("aruco_plane_normal") if isinstance(scale_meta, dict) else None
        if isinstance(aruco_n, (list, tuple)) and len(aruco_n) == 3:
            try:
                anx, any_, anz = [float(v) for v in aruco_n]
                an_norm = math.sqrt(anx * anx + any_ * any_ + anz * anz)
                if an_norm > 1e-6:
                    anx, any_, anz = anx / an_norm, any_ / an_norm, anz / an_norm
                    dot = a * anx + b * any_ + c * anz
                    if dot < 0:
                        anx, any_, anz = -anx, -any_, -anz
                        dot = -dot
                    if dot < math.cos(math.radians(15.0)):
                        # Anchor scalar offset d_val to the lower 15th-percentile surface along ArUco normal
                        proj = clean_pts[:, 0] * anx + clean_pts[:, 1] * any_ + clean_pts[:, 2] * anz
                        d_new = -float(np.percentile(proj, 15))
                        cam_check = _orient_plane_toward_cameras(anx, any_, anz, d_new, colmap_dir, cm_per_unit)
                        if cam_check is not None:
                            a, b, c, d_val = cam_check
                        else:
                            a, b, c, d_val = anx, any_, anz, d_new
                        signed_all = clean_pts[:, 0] * a + clean_pts[:, 1] * b + clean_pts[:, 2] * c + d_val
            except Exception:
                pass

        # Lower threshold (0.18 cm) preserves thin flat foods (steak, eggs, pancakes)
        above_mask = signed_all > 0.18
        if int(np.sum(above_mask)) >= 10:
            pts_np = clean_pts[above_mask]
            cols_np = clean_cols[above_mask]
        else:
            pts_np = clean_pts
            cols_np = clean_cols

        cand_pts = [tuple(p) for p in pts_np.tolist()]
        cand_cols = [
            (int(c[0]), int(c[1]), int(c[2]))
            for c in np.clip(np.round(cols_np * 255.0), 0, 255).astype(int).tolist()
        ]
        cand_pts, cand_cols = run_multiview_food_carving(
            cand_pts,
            cand_cols,
            cm_per_unit=cm_per_unit,
            images_dir=images_dir,
            colmap_dir=colmap_dir,
            food_box_2d=food_box_2d,
            plate_box_2d=plate_box_2d,
            food_hints=food_hints,
            precomputed_masks=gsam2_food_masks,
            ref_image_name=ref_image_name,
        )

        food_pcd = o3d.geometry.PointCloud()
        food_pcd.points = o3d.utility.Vector3dVector(np.asarray(cand_pts, dtype=np.float64))
        food_pcd.colors = o3d.utility.Vector3dVector(np.asarray(cand_cols, dtype=np.float64) / 255.0)

        # Multi-cluster foreground retention: keep all food items within 18 cm of anchor cluster
        labels = np.array(food_pcd.cluster_dbscan(eps=1.2, min_points=12, print_progress=False))
        valid_labels = np.unique(labels[labels >= 0])
        all_pts = np.asarray(food_pcd.points)
        all_cols = np.clip(np.round(np.asarray(food_pcd.colors) * 255.0), 0, 255).astype(int)
        if len(valid_labels) > 0:
            scene_center = np.median(all_pts, axis=0)
            best_lbl = int(valid_labels[0])
            best_score = -1.0
            centroids: dict[int, np.ndarray] = {}
            for lbl in valid_labels:
                c_pts = all_pts[labels == lbl]
                cent = np.mean(c_pts, axis=0)
                centroids[int(lbl)] = cent
                dist = float(np.linalg.norm(cent - scene_center))
                score = float(len(c_pts)) / (1.0 + 0.15 * dist)
                if score > best_score:
                    best_score = score
                    best_lbl = int(lbl)
            anchor_c = centroids[best_lbl]
            keep_labels = [
                lbl for lbl in valid_labels
                if float(np.linalg.norm(centroids[int(lbl)] - anchor_c)) <= 18.0
            ]
            cluster_count = len(keep_labels)
            sel = np.isin(labels, keep_labels)
            food_pts = [tuple(p) for p in all_pts[sel].tolist()]
            food_colors = [(int(c[0]), int(c[1]), int(c[2])) for c in all_cols[sel].tolist()]
        else:
            food_pts = [tuple(p) for p in all_pts.tolist()]
            food_colors = [(int(c[0]), int(c[1]), int(c[2])) for c in all_cols.tolist()]

        plane = (a, b, c, d_val)
        # Strip stray vertical edge spikes before rim trimming and meshing
        if len(food_pts) >= 40:
            tmp_pcd = o3d.geometry.PointCloud()
            tmp_pcd.points = o3d.utility.Vector3dVector(np.asarray(food_pts, dtype=np.float64))
            _, keep_idx = tmp_pcd.remove_radius_outlier(nb_points=8, radius=1.0)
            if len(keep_idx) >= 40:
                food_pts = [food_pts[i] for i in keep_idx]
                food_colors = [food_colors[i] for i in keep_idx]
        food_pts, food_colors = trim_plate_apron_points(food_pts, food_colors, plane)
        food_pts, food_colors = strip_low_plate_floor_points(food_pts, food_colors, plane)
        volume_cm3 = compute_surface_column_volume_cm3(
            food_pts, plane, voxel_size_cm=voxel_size_cm
        )
        if len(food_pts) >= 4:
            pts_arr = np.asarray(food_pts, dtype=np.float64)
            if int(np.linalg.matrix_rank(pts_arr - pts_arr[0])) >= 3:
                hull = trimesh.Trimesh(vertices=pts_arr).convex_hull
                convex_hull_cm3 = round(float(abs(hull.volume)), 2)
        method = "open3d_multicluster_p92_voxel"
    except ImportError:
        above_plane, plane = remove_dominant_plane_ransac(scaled_pts, distance_threshold_cm=0.25)
        above_cols = [color_by_pt.get(p, (232, 222, 200)) for p in above_plane]
        carved_pts, _ = run_multiview_food_carving(
            above_plane,
            above_cols,
            cm_per_unit=cm_per_unit,
            images_dir=images_dir,
            colmap_dir=colmap_dir,
            food_box_2d=food_box_2d,
            ref_image_name=ref_image_name,
        )
        clusters = cluster_points_dbscan_multi(carved_pts, eps_cm=1.2, min_points=8, max_plate_radius_cm=18.0)
        cluster_count = len(clusters)
        food_pts = [p for c in clusters for p in c]
        food_colors = [color_by_pt.get(p, (232, 222, 200)) for p in food_pts]
        food_pts, food_colors = trim_plate_apron_points(food_pts, food_colors, plane)
        food_pts, food_colors = strip_low_plate_floor_points(food_pts, food_colors, plane)
        volume_cm3 = compute_surface_column_volume_cm3(
            food_pts, plane, voxel_size_cm=voxel_size_cm
        )

    # Container awareness: subtract conservative hollow wall/base estimate for bowls
    if container == "bowl" and volume_cm3 > 0:
        volume_cm3 = round(volume_cm3 * 0.78, 2)

    dimensions_cm, preview_points, mesh = compute_dimensions_and_preview(
        food_pts, plane, food_colors=food_colors
    )

    # FT-02: Prefer true 3D Marching Cubes TSDF mesh (plate-sliced + flat-capped) over 2.5D heightfield
    tsdf_mesh_raw = load_tsdf_mesh_with_rgb(ply_path)
    if tsdf_mesh_raw is not None and food_pts:
        m_xyz_col, m_rgb_raw, m_faces_raw = tsdf_mesh_raw
        m_xyz_cm = m_xyz_col * float(cm_per_unit)
        true_3d = build_true_3d_food_mesh_and_volume(
            m_xyz_cm, m_rgb_raw, m_faces_raw, plane, food_pts
        )
        if true_3d is not None:
            true_mesh, mesh_vol_cm3, is_wt = true_3d
            if true_mesh.get("vertices") and true_mesh.get("faces"):
                mesh = true_mesh
                if mesh_vol_cm3 is not None and mesh_vol_cm3 > 0.5:
                    # Sanity band: reject TSDF mesh volume if it diverges >35% from robust column integral
                    if volume_cm3 <= 0.5 or (0.50 * volume_cm3 <= mesh_vol_cm3 <= 1.35 * volume_cm3):
                        eff_vol = round(mesh_vol_cm3 * 0.78, 2) if container == "bowl" else mesh_vol_cm3
                        volume_cm3 = eff_vol
                        method = (
                            "open3d_tsdf_watertight_mesh"
                            if is_wt
                            else "open3d_tsdf_3d_mesh"
                        )
    splat_bin: Optional[str] = None
    splat_count = 0
    if gsplat_npz_path is not None and gsplat_npz_path.exists():
        splat_data = extract_food_splats_in_plate_frame(
            gsplat_npz_path, cm_per_unit, plane, food_pts
        )
        if splat_data is not None and splat_data["count"] > 0:
            from app.services.mesh_codec import encode_twin_splat_bin

            splat_bin = encode_twin_splat_bin(
                splat_data["xyz"],
                splat_data["scales"],
                splat_data["quats"],
                splat_data["rgba"],
            )
            splat_count = int(splat_data["count"])

    texture_b64: Optional[str] = None
    texture_bounds: Optional[list[float]] = None
    if mesh.get("vertices") and mesh.get("faces") and images_dir is not None and colmap_dir is not None:
        baked = bake_multiview_uv_texture_atlas(
            mesh,
            plane,
            food_pts,
            cm_per_unit=cm_per_unit,
            images_dir=images_dir,
            colmap_dir=colmap_dir,
        )
        if baked is not None:
            texture_b64, texture_bounds = baked

    payload = {
        "volume_cm3": round(volume_cm3, 2),
        "dimensions_cm": dimensions_cm,
        "convex_hull_cm3": convex_hull_cm3,
        "method": method,
        "food_point_count": int(len(food_pts)),
        "total_point_count": int(len(raw_points)),
        "cluster_count": int(cluster_count),
        "container_type": container,
        "low_confidence_container": low_confidence_container,
        "cm_per_unit": cm_per_unit,
        "preview_points": preview_points,
        "mesh": mesh,
        "splat_bin": splat_bin,
        "splat_count": splat_count,
        "texture_b64": texture_b64,
        "texture_bounds": texture_bounds,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: 3D food segmentation & volume estimation.")
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--scale-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--voxel-size-cm", type=float, default=0.4)
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--colmap-dir", type=Path, default=None)
    parser.add_argument("--food-box-json", type=Path, default=None)
    parser.add_argument("--plate-box-json", type=Path, default=None)
    parser.add_argument("--ref-image-name", type=str, default=None)
    parser.add_argument("--gsplat-npz", type=Path, default=None)
    parser.add_argument("--container-type", type=str, default="plate")
    args = parser.parse_args()

    food_box_2d: Optional[list[float]] = None
    if args.food_box_json and args.food_box_json.exists():
        box_data = json.loads(args.food_box_json.read_text(encoding="utf-8"))
        if isinstance(box_data.get("food_box_2d"), list) and len(box_data["food_box_2d"]) == 4:
            food_box_2d = [float(v) for v in box_data["food_box_2d"]]

    plate_box_2d: Optional[list[float]] = None
    if args.plate_box_json and args.plate_box_json.exists():
        pbox_data = json.loads(args.plate_box_json.read_text(encoding="utf-8"))
        if isinstance(pbox_data.get("plate_box_2d"), list) and len(pbox_data["plate_box_2d"]) == 4:
            plate_box_2d = [float(v) for v in pbox_data["plate_box_2d"]]

    res = estimate_volume_cm3(
        args.ply,
        args.scale_json,
        args.out_json,
        voxel_size_cm=args.voxel_size_cm,
        images_dir=args.images_dir,
        colmap_dir=args.colmap_dir,
        food_box_2d=food_box_2d,
        plate_box_2d=plate_box_2d,
        ref_image_name=args.ref_image_name,
        gsplat_npz_path=args.gsplat_npz,
        container_type=args.container_type,
    )
    print(
        f"[Stage 4] Estimated volume: {res['volume_cm3']} cm^3 "
        f"({res['food_point_count']} food pts via {res['method']})"
    )


if __name__ == "__main__":
    main()
