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
