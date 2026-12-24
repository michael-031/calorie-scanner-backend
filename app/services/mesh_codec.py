"""Quantized binary Digital Twin mesh codec (`TwinMeshBin`).

Wire layout (before zlib + base64):
    Header (32 bytes, little-endian):
        bbox_min   : 3 x float32
        bbox_scale : 3 x float32 (max_val - min_val, clamped >= 1e-6)
        n_verts    : uint32
        n_faces    : uint32
    Vertices (n_verts x 9 bytes):
        xyz_q      : 3 x uint16  (0..65535 -> <0.005 mm precision over 30 cm plate)
        rgb        : 3 x uint8
    Faces (n_faces x 6 bytes):
        indices    : 3 x uint16
"""

from __future__ import annotations

import base64
import math
import struct
import zlib

from app.schemas import TwinMesh

_HEADER_FMT = "<6f2I"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_VERT_FMT = "<3H3B"
_VERT_SIZE = struct.calcsize(_VERT_FMT)
_FACE_FMT = "<3H"
_FACE_SIZE = struct.calcsize(_FACE_FMT)


def encode_twin_mesh_bin(mesh: TwinMesh) -> str:
    """Compress a TwinMesh into a base64-encoded zlib-quantized binary payload."""
    verts = mesh.vertices or []
    faces = mesh.faces or []
    if not verts:
        header = struct.pack(_HEADER_FMT, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0, 0)
        return base64.b64encode(zlib.compress(header, level=6)).decode("ascii")

    if len(verts) > 65535:
        raise ValueError(f"TwinMeshBin supports up to 65535 vertices (got {len(verts)}).")

    xs = [float(v[0]) for v in verts]
    ys = [float(v[1]) for v in verts]
    zs = [float(v[2]) for v in verts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    sx = max(max_x - min_x, 1e-6)
    sy = max(max_y - min_y, 1e-6)
    sz = max(max_z - min_z, 1e-6)

    buf = bytearray(_HEADER_SIZE + len(verts) * _VERT_SIZE + len(faces) * _FACE_SIZE)
    struct.pack_into(_HEADER_FMT, buf, 0, min_x, min_y, min_z, sx, sy, sz, len(verts), len(faces))

    off = _HEADER_SIZE
    for v in verts:
        qx = int(max(0, min(65535, round(((float(v[0]) - min_x) / sx) * 65535.0))))
        qy = int(max(0, min(65535, round(((float(v[1]) - min_y) / sy) * 65535.0))))
        qz = int(max(0, min(65535, round(((float(v[2]) - min_z) / sz) * 65535.0))))
        r = int(max(0, min(255, round(float(v[3]))))) if len(v) > 3 else 230
        g = int(max(0, min(255, round(float(v[4]))))) if len(v) > 4 else 220
        b = int(max(0, min(255, round(float(v[5]))))) if len(v) > 5 else 200
        struct.pack_into(_VERT_FMT, buf, off, qx, qy, qz, r, g, b)
        off += _VERT_SIZE

    for f in faces:
        i0 = int(max(0, min(len(verts) - 1, f[0])))
        i1 = int(max(0, min(len(verts) - 1, f[1])))
        i2 = int(max(0, min(len(verts) - 1, f[2])))
        struct.pack_into(_FACE_FMT, buf, off, i0, i1, i2)
        off += _FACE_SIZE

    return base64.b64encode(zlib.compress(bytes(buf), level=6)).decode("ascii")


def decode_twin_mesh_bin(encoded_b64: str) -> TwinMesh:
    """Decode a base64-encoded zlib-quantized TwinMeshBin back into a TwinMesh."""
    raw = zlib.decompress(base64.b64decode(encoded_b64))
    min_x, min_y, min_z, sx, sy, sz, n_verts, n_faces = struct.unpack_from(_HEADER_FMT, raw, 0)

    off = _HEADER_SIZE
    vertices: list[list[float]] = []
    for _ in range(n_verts):
        qx, qy, qz, r, g, b = struct.unpack_from(_VERT_FMT, raw, off)
        off += _VERT_SIZE
        vertices.append([
            round(min_x + (qx / 65535.0) * sx, 3),
            round(min_y + (qy / 65535.0) * sy, 3),
            round(min_z + (qz / 65535.0) * sz, 3),
            int(r),
            int(g),
            int(b),
        ])

    faces: list[list[int]] = []
    for _ in range(n_faces):
        i0, i1, i2 = struct.unpack_from(_FACE_FMT, raw, off)
        off += _FACE_SIZE
        faces.append([int(i0), int(i1), int(i2)])

    return TwinMesh(vertices=vertices, faces=faces)


_SPLAT_HEADER_FMT = "<8fI"
_SPLAT_HEADER_SIZE = struct.calcsize(_SPLAT_HEADER_FMT)
_SPLAT_FMT = "<3H3B4b4B"
_SPLAT_SIZE = struct.calcsize(_SPLAT_FMT)


def encode_twin_splat_bin(xyz, scales, quats, rgba) -> str:
    """Compress anisotropic 3DGS splats into a base64 zlib-quantized binary payload.

    Wire layout (before zlib + base64):
        Header (36 bytes, little-endian):
            min_x, min_y, min_z, sx, sy, sz, log_s_min, log_s_span : 8 x float32
            n_splats                                               : uint32
        Per splat (17 bytes):
            qx, qy, qz      : 3 x uint16 (position in bbox)
            ls0, ls1, ls2   : 3 x uint8  (log(scale_cm) quantized)
            rw, rx, ry, rz  : 4 x int8   (unit quaternion wxyz in -127..127)
            r, g, b, a      : 4 x uint8  (RGB + opacity 0..255)
    """
    import numpy as np  # type: ignore

    pts = np.asarray(xyz, dtype=np.float32)
    n = int(pts.shape[0]) if pts.ndim == 2 else 0
    if n == 0:
        header = struct.pack(_SPLAT_HEADER_FMT, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, -4.0, 4.0, 0)
        return base64.b64encode(zlib.compress(header, level=6)).decode("ascii")

    sc = np.clip(np.asarray(scales, dtype=np.float32), 1e-4, 50.0)
    qt = np.asarray(quats, dtype=np.float32)
    q_norm = np.linalg.norm(qt, axis=1, keepdims=True)
    qt = qt / np.maximum(q_norm, 1e-8)
    neg_w = qt[:, 0] < 0.0
    qt[neg_w] = -qt[neg_w]

    col = np.clip(np.rint(np.asarray(rgba, dtype=np.float32)), 0, 255).astype(np.uint8)

    min_x, max_x = float(pts[:, 0].min()), float(pts[:, 0].max())
    min_y, max_y = float(pts[:, 1].min()), float(pts[:, 1].max())
    min_z, max_z = float(pts[:, 2].min()), float(pts[:, 2].max())
    sx = max(max_x - min_x, 1e-6)
    sy = max(max_y - min_y, 1e-6)
    sz = max(max_z - min_z, 1e-6)

    log_s = np.log(sc)
    log_s_min = float(log_s.min())
    log_s_max = float(log_s.max())
    log_s_span = max(log_s_max - log_s_min, 1e-6)

    qx = np.clip(np.rint(((pts[:, 0] - min_x) / sx) * 65535.0), 0, 65535).astype(np.uint16)
    qy = np.clip(np.rint(((pts[:, 1] - min_y) / sy) * 65535.0), 0, 65535).astype(np.uint16)
    qz = np.clip(np.rint(((pts[:, 2] - min_z) / sz) * 65535.0), 0, 65535).astype(np.uint16)
    ls = np.clip(np.rint(((log_s - log_s_min) / log_s_span) * 255.0), 0, 255).astype(np.uint8)
    qi = np.clip(np.rint(qt * 127.0), -127, 127).astype(np.int8)

    buf = bytearray(_SPLAT_HEADER_SIZE + n * _SPLAT_SIZE)
    struct.pack_into(_SPLAT_HEADER_FMT, buf, 0, min_x, min_y, min_z, sx, sy, sz, log_s_min, log_s_span, n)

    off = _SPLAT_HEADER_SIZE
    for i in range(n):
        struct.pack_into(
            _SPLAT_FMT,
            buf,
            off,
            int(qx[i]), int(qy[i]), int(qz[i]),
            int(ls[i, 0]), int(ls[i, 1]), int(ls[i, 2]),
            int(qi[i, 0]), int(qi[i, 1]), int(qi[i, 2]), int(qi[i, 3]),
            int(col[i, 0]), int(col[i, 1]), int(col[i, 2]), int(col[i, 3]),
        )
        off += _SPLAT_SIZE

    return base64.b64encode(zlib.compress(bytes(buf), level=6)).decode("ascii")


def decode_twin_splat_bin(encoded_b64: str) -> dict:
    """Decode a base64 zlib-quantized `splat_bin` back into numpy arrays."""
    import numpy as np  # type: ignore

    raw = zlib.decompress(base64.b64decode(encoded_b64))
    min_x, min_y, min_z, sx, sy, sz, log_s_min, log_s_span, n = struct.unpack_from(_SPLAT_HEADER_FMT, raw, 0)
    xyz = np.empty((n, 3), dtype=np.float32)
    scales = np.empty((n, 3), dtype=np.float32)
    quats = np.empty((n, 4), dtype=np.float32)
    rgba = np.empty((n, 4), dtype=np.uint8)

    off = _SPLAT_HEADER_SIZE
    for i in range(n):
        qx, qy, qz, l0, l1, l2, rw, rx, ry, rz, r, g, b, a = struct.unpack_from(_SPLAT_FMT, raw, off)
        off += _SPLAT_SIZE
        xyz[i, 0] = min_x + (qx / 65535.0) * sx
        xyz[i, 1] = min_y + (qy / 65535.0) * sy
        xyz[i, 2] = min_z + (qz / 65535.0) * sz
        scales[i, 0] = math.exp(log_s_min + (l0 / 255.0) * log_s_span)
        scales[i, 1] = math.exp(log_s_min + (l1 / 255.0) * log_s_span)
        scales[i, 2] = math.exp(log_s_min + (l2 / 255.0) * log_s_span)
        q = np.array([rw, rx, ry, rz], dtype=np.float32) / 127.0
        qn = float(np.linalg.norm(q)) or 1.0
        quats[i] = q / qn
        rgba[i] = [r, g, b, a]

    return {"xyz": xyz, "scales": scales, "quats": quats, "rgba": rgba, "count": int(n)}
