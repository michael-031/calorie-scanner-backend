"""Pure-Python / NumPy parser for COLMAP TXT sparse models (cameras.txt & images.txt).

Shared by Stage 2 (ArUco 3D metric scale triangulation) and Stage 3 (gsplat training).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CameraIntrinsics:
    camera_id: int
    model: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def projection_matrix(self, pose: "CameraPose") -> list[list[float]]:
        """Compute 3x4 projection matrix P = K @ [R | t]."""
        R = pose.rotation_matrix()
        tx, ty, tz = pose.t
        # [R | t] rows
        rt = [
            [R[0][0], R[0][1], R[0][2], tx],
            [R[1][0], R[1][1], R[1][2], ty],
            [R[2][0], R[2][1], R[2][2], tz],
        ]
        # K @ [R | t]
        p0 = [self.fx * rt[0][j] + self.cx * rt[2][j] for j in range(4)]
        p1 = [self.fy * rt[1][j] + self.cy * rt[2][j] for j in range(4)]
        p2 = [rt[2][j] for j in range(4)]
        return [p0, p1, p2]


@dataclass(frozen=True)
class CameraPose:
    image_id: int
    name: str
    camera_id: int
    qvec: tuple[float, float, float, float]  # (qw, qx, qy, qz)
    t: tuple[float, float, float]  # (tx, ty, tz) world-to-camera

    def rotation_matrix(self) -> list[list[float]]:
        """Convert COLMAP unit quaternion (qw, qx, qy, qz) to 3x3 rotation matrix R."""
        qw, qx, qy, qz = self.qvec
        norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
        w, x, y, z = qw / norm, qx / norm, qy / norm, qz / norm
        return [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]


def parse_cameras_txt(path: Path) -> dict[int, CameraIntrinsics]:
    """Parse COLMAP sparse_txt/cameras.txt into a map of camera_id -> CameraIntrinsics."""
    cameras: dict[int, CameraIntrinsics] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model = parts[1].upper()
        width = int(parts[2])
        height = int(parts[3])
        params = [float(p) for p in parts[4:]]

        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        elif model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
            fx, fy = params[0], params[1]
            cx, cy = params[2], params[3]
        else:
            # Generic fallback: assume first param is focal length, principal point at center
            fx = fy = params[0]
            cx, cy = width / 2.0, height / 2.0

        cameras[cam_id] = CameraIntrinsics(
            camera_id=cam_id,
            model=model,
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
        )
    return cameras


def parse_images_txt(path: Path) -> dict[str, CameraPose]:
    """Parse COLMAP sparse_txt/images.txt into a map of image_filename -> CameraPose."""
    poses: dict[str, CameraPose] = {}
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    # COLMAP images.txt stores 2 lines per image: pose line, then 2D points line
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        if len(parts) < 10:
            continue
        image_id = int(parts[0])
        qvec = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        tvec = (float(parts[5]), float(parts[6]), float(parts[7]))
        camera_id = int(parts[8])
        name = " ".join(parts[9:])
        poses[name] = CameraPose(
            image_id=image_id,
            name=name,
            camera_id=camera_id,
            qvec=qvec,
            t=tvec,
        )
    return poses
