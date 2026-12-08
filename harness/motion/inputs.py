"""Resolve portable scene inputs and archive just a GLB's skeleton and motion buffers."""

import argparse
import copy
import json
from pathlib import Path
import struct


def resolve(scene, assets, name):
    override = assets / name if assets else None
    if override and override.is_file():
        return override
    bundled = scene / "motion/inputs" / name
    if bundled.is_file():
        return bundled
    raise FileNotFoundError(f"Missing {name} in {assets} and {bundled.parent}")


def archive(source, destination):
    data = source.read_bytes()
    _, _, _, size, kind = struct.unpack_from("<4s4I", data)
    if kind != 0x4E4F534A:
        raise ValueError("Input must be GLB")
    g = json.loads(data[20 : 20 + size])
    blob = memoryview(data)[28 + size :]
    skin = g["skins"][0]
    joints = skin["joints"]
    remap = {i: j for j, i in enumerate(joints)}
    nodes = []
    for j in joints:
        n = {
            k: v
            for k, v in g["nodes"][j].items()
            if k in ["name", "translation", "rotation", "scale", "matrix"]
        }
        children = [remap[i] for i in g["nodes"][j].get("children", []) if i in remap]
        if children:
            n["children"] = children
        nodes.append(n)
    anim = copy.deepcopy(g["animations"][0])
    buf = bytearray()
    access = []
    views = []
    used = {}
    for channel in anim["channels"]:
        channel["target"]["node"] = remap[channel["target"]["node"]]
    for sampler in anim["samplers"]:
        for key in ["input", "output"]:
            idx = sampler[key]
            if idx not in used:
                a = g["accessors"][idx].copy()
                v = g["bufferViews"][a["bufferView"]].copy()
                offset = v.get("byteOffset", 0)
                if v.get("buffer", 0) or "sparse" in a:
                    raise ValueError("Expected embedded animation buffers")
                buf.extend(bytes((-len(buf)) % 4))
                start = len(buf)
                buf.extend(blob[offset : offset + v["byteLength"]])
                a["bufferView"] = len(views)
                v.update(buffer=0, byteOffset=start)
                used[idx] = len(access)
                access.append(a)
                views.append(v)
            sampler[key] = used[idx]
    buf.extend(bytes((-len(buf)) % 4))
    children = {i for n in nodes for i in n.get("children", [])}
    result = {
        "asset": {"version": "2.0", "generator": "open-scenes motion archive"},
        "nodes": nodes,
        "scenes": [{"nodes": [i for i in range(len(nodes)) if i not in children]}],
        "scene": 0,
        "skins": [{"joints": list(range(len(nodes)))}],
        "animations": [anim],
        "accessors": access,
        "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }
    header = json.dumps(result, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 4)
    destination.write_bytes(
        struct.pack(
            "<4s4I", b"glTF", 2, 28 + len(header) + len(buf), len(header), 0x4E4F534A
        )
        + header
        + struct.pack("<II", len(buf), 0x004E4942)
        + buf
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    archive(a.raw, a.out)
