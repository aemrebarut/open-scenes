"""ACT2 mesh layout and quantization shared by performance bakes."""

import struct
import numpy as np


def topology(mesh):
    mesh.calc_loop_triangles()
    uv = mesh.uv_layers.active.data
    keys, ids, coords, tris = {}, [], [], []
    for tri in mesh.loop_triangles:
        face = []
        for li in tri.loops:
            vi = mesh.loops[li].vertex_index
            u, v = uv[li].uv
            key = (
                vi,
                round(np.clip(u, 0, 1) * 65535),
                round(np.clip(1 - v, 0, 1) * 65535),
            )
            if key not in keys:
                keys[key] = len(ids)
                ids.append(vi)
                coords.append(key[1] | key[2] << 16)
            face.append(keys[key])
        tris.append(face)
    return np.array(ids), np.array(coords, np.uint32), np.array(tris, "<u4")


def write(path, template, mesh, pos, normals, anchors, fps):
    ids, uv, tris = topology(mesh)
    with template.open("rb") as fp:
        magic, nv, nt, _, _, _, flags, res = struct.unpack("<4sIIIffII", fp.read(32))
        if (magic, nv, nt) != (b"ACT2", len(ids), len(tris)):
            raise ValueError("Guide and bake require identical UV-split mesh topology")
        oldtris = np.fromfile(fp, "<u4", nt * 3).reshape(-1, 3)
        stat = np.fromfile(fp, "<u4", nv * 3).reshape(-1, 3)
        if not np.array_equal(oldtris, tris) or not np.array_equal(stat[:, 0], uv):
            raise ValueError("Guide and bake disagree about triangle/UV ordering")
    nf = len(pos)
    bounds = np.array(
        [np.r_[p[ids].min(0), np.maximum(np.ptp(p[ids], axis=0), 1e-5)] for p in pos],
        "<f4",
    )
    with path.open("wb") as fp:
        fp.write(
            struct.pack(
                "<4sIIIffII", b"ACT2", nv, nt, nf, fps, (nf - 1) / fps, flags, res
            )
        )
        for array in [tris, stat, bounds, np.asarray(anchors, "<f4")]:
            array.tofile(fp)
        for p, n, b in zip(pos, normals, bounds):
            q = np.clip(np.rint((p[ids] - b[:3]) / b[3:] * 65535), 0, 65535).astype(
                np.uint32
            )
            octn = n[ids].copy()
            octn /= np.maximum(np.abs(octn).sum(1, keepdims=True), 1e-10)
            xy = octn[:, :2].copy()
            neg = octn[:, 2] < 0
            xy[neg] = (1 - np.abs(xy[neg, ::-1])) * np.where(xy[neg] >= 0, 1, -1)
            x, y = np.rint(xy * 127).astype("i1").view("u1").astype("u4").T
            np.column_stack(
                [q[:, 0] | q[:, 1] << 16, q[:, 2] | x << 16 | y << 24]
            ).astype("<u4").tofile(fp)
    return nv, nt
