"""Check the UV-split, quantized ACT2 that the viewer actually receives in Blender."""

import argparse
import json
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from act2 import topology
from wool import weights


def verify(obj, cfg, binary):
    ids, _, order = topology(obj.data)
    rest = np.array([v.co[:] for v in obj.data.vertices])
    tri = ids[order]
    garment = weights(obj, cfg["group"]) > 0.5
    if cfg.get("sleeve_bones"):
        garment &= sum(weights(obj, b) for b in cfg["sleeve_bones"]) < 0.35
    skirt = garment & (rest[:, 2] < cfg["top_m"])
    for _ in range(2):
        skirt[tri[skirt[tri].any(1) & garment[tri].all(1)]] = True
    masks = {"skirt": skirt}
    for k in ["trousers", "boots", "hands"]:
        if cfg.get(k):
            masks[k] = weights(obj, cfg[k]) > 0.5
    # Some unified rigs remove body polygons under clothing. Audit the actual
    # remaining skin, identified by exclusion of the declared wardrobe groups.
    if cfg.get("wardrobe_groups"):
        covered = np.any(
            [weights(obj, name) > 0.5 for name in cfg["wardrobe_groups"]], axis=0
        )
        masks["skin"] = ~covered
    groups = {}
    for name, mask in masks.items():
        vertices, faces = np.unique(tri[mask[tri].all(1)], return_inverse=True)
        groups[name] = (vertices, faces.reshape(-1, 3))
    source, select = np.unique(ids, return_index=True)
    lookup = np.full(len(rest), -1)
    lookup[source] = select
    with binary.open("rb") as fp:
        magic, nv, nt, nf, fps, *_ = struct.unpack("<4sIIIffII", fp.read(32))
        if magic != b"ACT2" or (nv, nt) != (len(ids), len(tri)):
            raise ValueError("Topology differs")
        packed_tri = np.fromfile(fp, "<u4", nt * 3).reshape(-1, 3)
        if not np.array_equal(packed_tri, order):
            raise ValueError("Triangle order differs")
        fp.seek(nv * 12, 1)
        bounds = np.fromfile(fp, "<f4", nf * 6).reshape(-1, 6)
        fp.seek(nf * 64, 1)
        counts = {name: [] for name in groups if name != "skirt"}
        for lo, s in zip(bounds[:, :3], bounds[:, 3:]):
            a, b = np.fromfile(fp, "<u4", nv * 2).reshape(nv, 2).T
            xyz = np.stack([a & 65535, a >> 16, b & 65535], axis=1) / 65535 * s + lo
            trees = {
                k: BVHTree.FromPolygons(xyz[lookup[v]], faces, all_triangles=True)
                for k, (v, faces) in groups.items()
            }
            for k in counts:
                counts[k].append(len(trees["skirt"].overlap(trees[k])))
        if fp.read(1):
            raise ValueError("Unexpected ACT2 trailing bytes")
    return dict(
        frames=nf,
        fps=fps,
        skirt_triangles=len(groups["skirt"][1]),
        pairs={
            k: dict(
                frames=int(np.count_nonzero(c)),
                peak=max(c),
                first=next((i for i, n in enumerate(c) if n), None),
            )
            for k, c in counts.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["recipe", "binary", "out"]:
        p.add_argument(name, type=Path)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    recipe = json.loads(a.recipe.read_text())
    result = verify(bpy.data.objects[recipe["mesh"]], recipe["garment"], a.binary)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
