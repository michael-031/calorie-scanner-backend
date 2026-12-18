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

from app.pipeline_c.food_mask import run_multiview_food_carving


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


def _fill_interior_4way_gaps(
    occ: list[list[bool]],
    grid_h: list[list[float]],
    grid_rgb: Optional[list[list[tuple[float, float, float]]]] = None,
    *,
    max_span: int = 16,
) -> None:
    """Fill hollow interior gaps (e.g. textureless white rice center) enclosed across >=3 of 4 axes.

    Checks the 4 opposing compass axes (E-W, N-S, NE-SW, NW-SE). Requiring >=3 of 4 opposing pairs
    to hit occupied food cells within `max_span` fills smooth white-rice cavities even when one edge
    is sparse, while never filling outside convex shapes or inside concave bays (e.g. curved banana).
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

    for _pass in range(2):
        to_fill: list[tuple[int, int, float, Optional[tuple[float, float, float]]]] = []
        for iu in range(1, nu - 1):
            for iv in range(1, nv - 1):
                if occ[iu][iv]:
                    continue

                anchors: list[tuple[float, int, int]] = []
                matched_axes = 0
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

                    matched_axes += 1
                    anchors.append(pos_hit)
                    anchors.append(neg_hit)

                if matched_axes < 3:
                    continue

                w_sum = sum(1.0 / dist for dist, _, _ in anchors)
                h_interp = sum((1.0 / dist) * grid_h[ax][ay] for dist, ax, ay in anchors) / w_sum

                rgb_interp: Optional[tuple[float, float, float]] = None
                if grid_rgb is not None:
                    rgb_interp = (
                        sum((1.0 / dist) * grid_rgb[ax][ay][0] for dist, ax, ay in anchors) / w_sum,
                        sum((1.0 / dist) * grid_rgb[ax][ay][1] for dist, ax, ay in anchors) / w_sum,
                        sum((1.0 / dist) * grid_rgb[ax][ay][2] for dist, ax, ay in anchors) / w_sum,
                    )
                to_fill.append((iu, iv, h_interp, rgb_interp))

        if not to_fill:
            break
        for iu, iv, h_val, rgb_val in to_fill:
            occ[iu][iv] = True
            grid_h[iu][iv] = h_val
            if grid_rgb is not None and rgb_val is not None:
                grid_rgb[iu][iv] = rgb_val


def compute_surface_column_volume_cm3(
    food_points: list[Point3D],
    plane: tuple[float, float, float, float],
    *,
    voxel_size_cm: float = 0.4,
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

    if not cell_max_height:
        return 0.0

    ks_u = [k[0] for k in cell_max_height]
    ks_v = [k[1] for k in cell_max_height]
    min_ku, max_ku = min(ks_u), max(ks_u)
    min_kv, max_kv = min(ks_v), max(ks_v)
    nu = (max_ku - min_ku) + 3
    nv = (max_kv - min_kv) + 3

    if nu <= 140 and nv <= 140:
        occ = [[False] * nv for _ in range(nu)]
        grid_h = [[0.0] * nv for _ in range(nu)]
        for (ku, kv), h_val in cell_max_height.items():
            iu = (ku - min_ku) + 1
            iv = (kv - min_kv) + 1
            occ[iu][iv] = True
            grid_h[iu][iv] = h_val

        max_span_cells = max(8, int(round(12.0 / max(voxel_size_cm, 0.1))))
        _fill_interior_4way_gaps(occ, grid_h, max_span=max_span_cells)
        total_h = sum(grid_h[iu][iv] for iu in range(nu) for iv in range(nv) if occ[iu][iv])
    else:
        total_h = sum(cell_max_height.values())

    cell_area = voxel_size_cm * voxel_size_cm
    return round(total_h * cell_area, 2)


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

    us = [p[0] for p in projected]
    vs = [p[1] for p in projected]
    min_u, max_u = min(us), max(us)
    min_v, max_v = min(vs), max(vs)
    span_u = max(max_u - min_u, 0.5)
    span_v = max(max_v - min_v, 0.5)

    cell = max(span_u, span_v) / 24.0
    inner_u = max(8, min(28, int(math.ceil(span_u / cell))))
    inner_v = max(8, min(28, int(math.ceil(span_v / cell))))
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
                hs_sorted = sorted(hs)
                p85 = hs_sorted[min(len(hs_sorted) - 1, int(0.85 * len(hs_sorted)))]
                occ[iu][iv] = True
                grid_h[iu][iv] = p85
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

    # Smooth height & RGB for natural organic food form while keeping exact silhouette boundary at h=0
    for _ in range(2):
        next_h = [[0.0] * nv for _ in range(nu)]
        next_rgb = [row[:] for row in grid_rgb]
        for iu in range(1, nu - 1):
            for iv in range(1, nv - 1):
                if not occ[iu][iv]:
                    continue
                h_sum = 0.0
                h_cnt = 0
                r_sum, g_sum, b_sum, c_cnt = 0.0, 0.0, 0.0, 0
                for du in (-1, 0, 1):
                    for dv in (-1, 0, 1):
                        ni, nj = iu + du, iv + dv
                        w = 4 if (du == 0 and dv == 0) else 1
                        h_sum += grid_h[ni][nj] * w
                        h_cnt += w
                        if occ[ni][nj]:
                            r_sum += grid_rgb[ni][nj][0] * w
                            g_sum += grid_rgb[ni][nj][1] * w
                            b_sum += grid_rgb[ni][nj][2] * w
                            c_cnt += w
                next_h[iu][iv] = h_sum / h_cnt
                if c_cnt > 0:
                    next_rgb[iu][iv] = (r_sum / c_cnt, g_sum / c_cnt, b_sum / c_cnt)
        grid_h = next_h
        grid_rgb = next_rgb

    # Preserve peak measured height after smoothing
    peak = max((grid_h[iu][iv] for iu in range(nu) for iv in range(nv)), default=0.0)
    if peak > 1e-4 and height_cm > 0:
        h_scale = height_cm / peak
        for iu in range(nu):
            for iv in range(nv):
                grid_h[iu][iv] *= h_scale

    # Colorize boundary apron vertices (h=0) with slightly shaded neighbor food RGB (ambient occlusion)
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
                grid_rgb[iu][iv] = (r_avg * 0.76, g_avg * 0.76, b_avg * 0.76)
            else:
                grid_rgb[iu][iv] = (mean_r * 0.76, mean_g * 0.76, mean_b * 0.76)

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
            if not (occ[iu][iv] or occ[iu + 1][iv] or occ[iu][iv + 1] or occ[iu + 1][iv + 1]):
                continue
            v00 = get_vid(iu, iv)
            v10 = get_vid(iu + 1, iv)
            v01 = get_vid(iu, iv + 1)
            v11 = get_vid(iu + 1, iv + 1)
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    return {"vertices": vertices, "faces": faces}


def compute_dimensions_and_preview(
    food_points: list[Point3D],
    plane: tuple[float, float, float, float],
    *,
    food_colors: Optional[list[tuple[int, int, int]]] = None,
    max_preview_points: int = 320,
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
    height_cm = max(hs)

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

    trimmed_pts: list[Point3D] = []
    trimmed_cols: list[tuple[int, int, int]] = []
    for pt, col, (u, v, h) in zip(food_pts, food_colors, uvh):
        r = math.hypot(u - cu, v - cv)
        if r > max_food_radius_cm:
            continue
        if r > apron_r_thresh and h < apron_h_thresh:
            continue
        trimmed_pts.append(pt)
        trimmed_cols.append(col)

    if len(trimmed_pts) < 20:
        return food_pts, food_colors
    return trimmed_pts, trimmed_cols


def estimate_volume_cm3(
    ply_path: Path,
    scale_json: Path,
    out_json: Path,
    *,
    voxel_size_cm: float = 0.4,
    images_dir: Optional[Path] = None,
    colmap_dir: Optional[Path] = None,
    food_box_2d: Optional[list[float]] = None,
) -> dict:
    """Segment food from table/plate via RANSAC + 2D->3D Food Masking + DBSCAN and compute volume."""
    scale_meta = json.loads(scale_json.read_text(encoding="utf-8"))
    cm_per_unit = float(scale_meta.get("cm_per_colmap_unit", 10.0))

    raw_points, raw_colors = read_ascii_ply_points_with_rgb(ply_path)
    if len(raw_points) < 20:
        raise RuntimeError(f"Point cloud too sparse for volume estimation ({len(raw_points)} pts).")

    # Scale into real-world centimeters while keeping true RGB colors mapped
    scaled_pts: list[Point3D] = [
        (x * cm_per_unit, y * cm_per_unit, z * cm_per_unit) for x, y, z in raw_points
    ]
    color_by_pt: dict[Point3D, tuple[int, int, int]] = dict(zip(scaled_pts, raw_colors))
    food_colors: list[tuple[int, int, int]] = []

    # Prefer Open3D for large point clouds when available; fall back to pure-Python RANSAC+DBSCAN
    method = "ransac_dbscan_column_voxel"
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
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        # Fit supporting plate/table plane on central foreground 80% points so distant background
        # bowls/dishes in frame corners cannot tilt the RANSAC plane through the food mound
        clean_pts = np.asarray(pcd.points)
        clean_cols = np.asarray(pcd.colors)
        med_center = np.median(clean_pts, axis=0)
        dists = np.linalg.norm(clean_pts - med_center, axis=1)
        r80 = float(np.percentile(dists, 80))
        central_idx = np.nonzero(dists <= max(r80, 5.0))[0].tolist()
        plane_fit_pcd = pcd.select_by_index(central_idx) if len(central_idx) >= 20 else pcd

        plane_model, _ = plane_fit_pcd.segment_plane(
            distance_threshold=0.4, ransac_n=3, num_iterations=1500
        )

        # Orient plane normal toward food points above the plate
        a, b, c, d_val = [float(v) for v in plane_model]
        signed_all = clean_pts[:, 0] * a + clean_pts[:, 1] * b + clean_pts[:, 2] * c + d_val
        non_plane_mask = np.abs(signed_all) > 0.4
        if int(np.sum(non_plane_mask)) >= 10:
            if float(np.mean(signed_all[non_plane_mask])) < 0:
                a, b, c, d_val = -a, -b, -c, -d_val
                signed_all = -signed_all

        above_mask = signed_all > 0.35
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
        # 2D -> 3D Multi-view food space carving strips plate rim & room background before clustering
        cand_pts, cand_cols = run_multiview_food_carving(
            cand_pts,
            cand_cols,
            cm_per_unit=cm_per_unit,
            images_dir=images_dir,
            colmap_dir=colmap_dir,
            food_box_2d=food_box_2d,
        )

        food_pcd = o3d.geometry.PointCloud()
        food_pcd.points = o3d.utility.Vector3dVector(np.asarray(cand_pts, dtype=np.float64))
        food_pcd.colors = o3d.utility.Vector3dVector(np.asarray(cand_cols, dtype=np.float64) / 255.0)

        # Center-weighted DBSCAN clustering prefers foreground food over distant kitchen furniture
        labels = np.array(food_pcd.cluster_dbscan(eps=1.2, min_points=12, print_progress=False))
        valid_labels = np.unique(labels[labels >= 0])
        all_pts = np.asarray(food_pcd.points)
        all_cols = np.clip(np.round(np.asarray(food_pcd.colors) * 255.0), 0, 255).astype(int)
        if len(valid_labels) > 0:
            scene_center = np.median(all_pts, axis=0)
            best_lbl = int(valid_labels[0])
            best_score = -1.0
            for lbl in valid_labels:
                c_pts = all_pts[labels == lbl]
                dist = float(np.linalg.norm(np.mean(c_pts, axis=0) - scene_center))
                score = float(len(c_pts)) / (1.0 + 0.15 * dist)
                if score > best_score:
                    best_score = score
                    best_lbl = int(lbl)
            sel = labels == best_lbl
            food_pts = [tuple(p) for p in all_pts[sel].tolist()]
            food_colors = [(int(c[0]), int(c[1]), int(c[2])) for c in all_cols[sel].tolist()]
        else:
            food_pts = [tuple(p) for p in all_pts.tolist()]
            food_colors = [(int(c[0]), int(c[1]), int(c[2])) for c in all_cols.tolist()]

        plane = (a, b, c, d_val)
        food_pts, food_colors = trim_plate_apron_points(food_pts, food_colors, plane)
        volume_cm3 = compute_surface_column_volume_cm3(
            food_pts, plane, voxel_size_cm=voxel_size_cm
        )
        if len(food_pts) >= 4:
            hull = trimesh.Trimesh(vertices=np.asarray(food_pts)).convex_hull
            convex_hull_cm3 = round(float(abs(hull.volume)), 2)
        method = "open3d_hybrid_carved_column_voxel"
    except ImportError:
        above_plane, plane = remove_dominant_plane_ransac(scaled_pts, distance_threshold_cm=0.4)
        above_cols = [color_by_pt.get(p, (232, 222, 200)) for p in above_plane]
        carved_pts, _ = run_multiview_food_carving(
            above_plane,
            above_cols,
            cm_per_unit=cm_per_unit,
            images_dir=images_dir,
            colmap_dir=colmap_dir,
            food_box_2d=food_box_2d,
        )
        food_pts = cluster_points_dbscan(carved_pts, eps_cm=1.2, min_points=8)
        food_colors = [color_by_pt.get(p, (232, 222, 200)) for p in food_pts]
        food_pts, food_colors = trim_plate_apron_points(food_pts, food_colors, plane)
        volume_cm3 = compute_surface_column_volume_cm3(
            food_pts, plane, voxel_size_cm=voxel_size_cm
        )

    dimensions_cm, preview_points, mesh = compute_dimensions_and_preview(
        food_pts, plane, food_colors=food_colors
    )
    payload = {
        "volume_cm3": round(volume_cm3, 2),
        "dimensions_cm": dimensions_cm,
        "convex_hull_cm3": convex_hull_cm3,
        "method": method,
        "food_point_count": int(len(food_pts)),
        "total_point_count": int(len(raw_points)),
        "cm_per_unit": cm_per_unit,
        "preview_points": preview_points,
        "mesh": mesh,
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
    args = parser.parse_args()

    food_box_2d: Optional[list[float]] = None
    if args.food_box_json and args.food_box_json.exists():
        box_data = json.loads(args.food_box_json.read_text(encoding="utf-8"))
        if isinstance(box_data.get("food_box_2d"), list) and len(box_data["food_box_2d"]) == 4:
            food_box_2d = [float(v) for v in box_data["food_box_2d"]]

    res = estimate_volume_cm3(
        args.ply,
        args.scale_json,
        args.out_json,
        voxel_size_cm=args.voxel_size_cm,
        images_dir=args.images_dir,
        colmap_dir=args.colmap_dir,
        food_box_2d=food_box_2d,
    )
    print(
        f"[Stage 4] Estimated volume: {res['volume_cm3']} cm^3 "
        f"({res['food_point_count']} food pts via {res['method']})"
    )


if __name__ == "__main__":
    main()
