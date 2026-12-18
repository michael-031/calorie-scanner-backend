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


def cluster_points_dbscan(
    points: list[Point3D],
    *,
    eps_cm: float = 1.2,
    min_points: int = 8,
) -> list[Point3D]:
    """Spatial-hash DBSCAN to isolate the dominant food cluster and strip floating noise."""
    if len(points) < min_points:
        return points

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
        return points

    counts: dict[int, int] = {}
    for lbl in labels:
        if lbl >= 0:
            counts[lbl] = counts.get(lbl, 0) + 1
    best_cluster = max(counts, key=lambda k: counts[k])
    return [points[i] for i, lbl in enumerate(labels) if lbl == best_cluster]


def compute_surface_column_volume_cm3(
    food_points: list[Point3D],
    plane: tuple[float, float, float, float],
    *,
    voxel_size_cm: float = 0.4,
) -> float:
    """Integrate solid volume (cm^3) between the food surface and the supporting plate plane.

    Projects each food point onto an orthonormal basis (u, v) on the plate plane and integrates
    the maximum height h(u, v) above the plane for each occupied (voxel_size_cm x voxel_size_cm) cell.
    """
    if len(food_points) < 4:
        return 0.0

    nx, ny, nz, d = plane
    # Build orthonormal basis (u, v) perpendicular to plane normal n
    ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    ux = ny * ref[2] - nz * ref[1]
    uy = nz * ref[0] - nx * ref[2]
    uz = nx * ref[1] - ny * ref[0]
    u_norm = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
    ux, uy, uz = ux / u_norm, uy / u_norm, uz / u_norm

    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux

    cell_max_height: dict[tuple[int, int], float] = {}
    for x, y, z in food_points:
        h = nx * x + ny * y + nz * z + d
        if h <= 0.0:
            continue
        u = x * ux + y * uy + z * uz
        v = x * vx + y * vy + z * vz
        key = (int(math.floor(u / voxel_size_cm)), int(math.floor(v / voxel_size_cm)))
        prev = cell_max_height.get(key, 0.0)
        if h > prev:
            cell_max_height[key] = h

    cell_area = voxel_size_cm * voxel_size_cm
    return round(sum(cell_max_height.values()) * cell_area, 2)


def compute_dimensions_and_preview(
    food_points: list[Point3D],
    plane: tuple[float, float, float, float],
    *,
    max_preview_points: int = 320,
) -> tuple[dict[str, float], list[list[float]]]:
    """Compute plate-aligned (length_cm, width_cm, height_cm) and a centered 3D point cloud preview."""
    if not food_points:
        return {"length_cm": 0.0, "width_cm": 0.0, "height_cm": 0.0}, []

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
    height_cm = max(hs)

    length_cm = round(max(span_u, span_v), 1)
    width_cm = round(min(span_u, span_v), 1)
    height_cm = round(height_cm, 1)

    # Center horizontally around (0, 0) and place bottom on y = 0 for mobile 3D viewer
    cu = (max(us) + min(us)) / 2.0
    cv = (max(vs) + min(vs)) / 2.0
    ch = height_cm / 2.0

    step = max(1, len(projected) // max_preview_points)
    preview_pts: list[list[float]] = []
    for u, v, h in projected[::step][:max_preview_points]:
        # Height-tinted color (warm green -> bright yellow at peak) so 3D depth reads clearly
        t = min(1.0, h / max(height_cm, 0.1))
        r = int(round(34 + 210 * t))
        g = int(round(197 + 45 * t))
        b = int(round(94 - 50 * t))
        preview_pts.append([round(u - cu, 2), round(h - ch, 2), round(v - cv, 2), r, g, b])

    dims = {
        "length_cm": length_cm,
        "width_cm": width_cm,
        "height_cm": height_cm,
    }
    return dims, preview_pts


def estimate_volume_cm3(
    ply_path: Path,
    scale_json: Path,
    out_json: Path,
    *,
    voxel_size_cm: float = 0.4,
) -> dict:
    """Segment food from table/plate via RANSAC + DBSCAN and compute volume in cm^3."""
    scale_meta = json.loads(scale_json.read_text(encoding="utf-8"))
    cm_per_unit = float(scale_meta.get("cm_per_colmap_unit", 10.0))

    raw_points = read_ascii_ply_points(ply_path)
    if len(raw_points) < 20:
        raise RuntimeError(f"Point cloud too sparse for volume estimation ({len(raw_points)} pts).")

    # Scale into real-world centimeters
    scaled_pts: list[Point3D] = [
        (x * cm_per_unit, y * cm_per_unit, z * cm_per_unit) for x, y, z in raw_points
    ]

    # Prefer Open3D for large point clouds when available; fall back to pure-Python RANSAC+DBSCAN
    method = "ransac_dbscan_column_voxel"
    convex_hull_cm3: Optional[float] = None
    try:
        import numpy as np
        import open3d as o3d
        import trimesh

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(scaled_pts, dtype=np.float64))
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        plane_model, inliers = pcd.segment_plane(
            distance_threshold=0.4, ransac_n=3, num_iterations=1000
        )
        food_pcd = pcd.select_by_index(inliers, invert=True)
        if len(food_pcd.points) < 10:
            food_pcd = pcd

        # Orient plane normal toward food points
        a, b, c, d_val = [float(v) for v in plane_model]
        pts_np = np.asarray(food_pcd.points)
        signed = pts_np[:, 0] * a + pts_np[:, 1] * b + pts_np[:, 2] * c + d_val
        if np.mean(signed) < 0:
            a, b, c, d_val = -a, -b, -c, -d_val
            signed = -signed
        pts_np = pts_np[signed > 0]
        if len(pts_np) >= 10:
            food_pcd.points = o3d.utility.Vector3dVector(pts_np)

        # DBSCAN clustering to keep dominant food cluster
        labels = np.array(food_pcd.cluster_dbscan(eps=1.2, min_points=12, print_progress=False))
        valid_labels = labels[labels >= 0]
        if len(valid_labels) > 0:
            best_lbl = int(np.bincount(valid_labels).argmax())
            food_pts = [tuple(p) for p in np.asarray(food_pcd.points)[labels == best_lbl].tolist()]
        else:
            food_pts = [tuple(p) for p in np.asarray(food_pcd.points).tolist()]

        plane = (a, b, c, d_val)
        volume_cm3 = compute_surface_column_volume_cm3(
            food_pts, plane, voxel_size_cm=voxel_size_cm
        )
        if len(food_pts) >= 4:
            hull = trimesh.Trimesh(vertices=np.asarray(food_pts)).convex_hull
            convex_hull_cm3 = round(float(abs(hull.volume)), 2)
        method = "open3d_ransac_dbscan_column_voxel"
    except ImportError:
        above_plane, plane = remove_dominant_plane_ransac(scaled_pts, distance_threshold_cm=0.4)
        food_pts = cluster_points_dbscan(above_plane, eps_cm=1.2, min_points=8)
        volume_cm3 = compute_surface_column_volume_cm3(
            food_pts, plane, voxel_size_cm=voxel_size_cm
        )

    dimensions_cm, preview_points = compute_dimensions_and_preview(food_pts, plane)
    payload = {
        "volume_cm3": round(volume_cm3, 2),
        "dimensions_cm": dimensions_cm,
        "convex_hull_cm3": convex_hull_cm3,
        "method": method,
        "food_point_count": int(len(food_pts)),
        "total_point_count": int(len(raw_points)),
        "cm_per_unit": cm_per_unit,
        "preview_points": preview_points,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: 3D food segmentation & volume estimation.")
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--scale-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--voxel-size-cm", type=float, default=0.4)
    args = parser.parse_args()

    res = estimate_volume_cm3(
        args.ply, args.scale_json, args.out_json, voxel_size_cm=args.voxel_size_cm
    )
    print(
        f"[Stage 4] Estimated volume: {res['volume_cm3']} cm^3 "
        f"({res['food_point_count']} food pts via {res['method']})"
    )


if __name__ == "__main__":
    main()
