"""Read a native Cartographer GLB into local pose deltas on its uploaded skeleton.

The glTF animation channels are absolute local rotations. Subtract the uploaded
bind orientations before applying them to Blender pose bones.
"""

from pathlib import Path
import json
import struct
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.ndimage import gaussian_filter1d


def read_take(path, fps, *, with_bind=False):
    raw = Path(path).read_bytes()
    magic, version, size, length, kind = struct.unpack_from("<4s4I", raw)
    if (magic, version, size, kind) != (b"glTF", 2, len(raw), 0x4E4F534A):
        raise ValueError(f"Expected a binary glTF 2 asset at {path}")
    gltf = json.loads(raw[20 : 20 + length])
    data = memoryview(raw)[28 + length :]

    def floats(index):
        a = gltf["accessors"][index]
        view = gltf["bufferViews"][a["bufferView"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        if a["componentType"] != 5126 or view.get("buffer", 0) or "sparse" in a:
            raise ValueError("Expected embedded float animation samples")
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.ndarray(
            (a["count"], width),
            "<f4",
            data,
            offset,
            (view.get("byteStride", 4 * width), 4),
        ).astype(float)

    if len(gltf["animations"]) != 1 or len(gltf["skins"]) != 1:
        raise ValueError("Export one performance and one rig per GLB")
    anim = gltf["animations"][0]
    joints = gltf["skins"][0]["joints"]
    nodes = [gltf["nodes"][i] for i in joints]
    names = [n["name"] for n in nodes]
    parent = [-1] * len(names)
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            if child in joints:
                parent[joints.index(child)] = i
    lengths = [floats(s["input"])[-1, 0] for s in anim["samplers"]]
    time = np.arange(round(max(lengths) * fps) + 1) / fps
    F, J = len(time), len(names)
    pos = np.broadcast_to(
        [n.get("translation", [0, 0, 0]) for n in nodes], (F, J, 3)
    ).copy()
    bind = np.array([n.get("rotation", [0, 0, 0, 1]) for n in nodes])
    quat = np.broadcast_to(bind, (F, J, 4)).copy()
    for c in anim["channels"]:
        node = c["target"]["node"]
        if node not in joints:
            raise ValueError(
                "Animated non-joint transform requires explicit conversion"
            )
        j = joints.index(node)
        s = anim["samplers"][c["sampler"]]
        if s.get("interpolation", "LINEAR") != "LINEAR":
            raise ValueError("Expected linear glTF channels")
        t, v = floats(s["input"]).ravel(), floats(s["output"])
        u = np.clip(time, t[0], t[-1])
        prop = c["target"]["path"]
        if prop == "rotation":
            quat[:, j] = (
                Slerp(t, Rotation.from_quat(v))(u).as_quat() if len(t) > 1 else v[0]
            )
        elif prop == "translation":
            pos[:, j] = np.array([np.interp(u, t, x) for x in v.T]).T
        elif prop != "scale" or not np.allclose(v, 1, atol=1e-5):
            raise ValueError(f"Unsupported native channel {prop}")

    local = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(F, J, 3, 3)
    rest = Rotation.from_quat(bind).as_matrix()
    delta = np.swapaxes(rest, 1, 2)[None] @ local
    world, centers = local.copy(), pos.copy()
    for j, p in enumerate(parent):
        if p >= j:
            raise ValueError("Expected parent-first native joints")
        if p >= 0:
            centers[:, j] = centers[:, p] + (world[:, p] @ pos[:, j, :, None])[:, :, 0]
            world[:, j] = world[:, p] @ local[:, j]
    result = names, centers, world, rest, delta
    if with_bind:
        return (
            *result,
            np.array(parent),
            np.array([n.get("translation", [0, 0, 0]) for n in nodes]),
            bind,
        )
    return result


def canonical(path, fps, bones, *, with_bind=False):
    names, centers, world, rest, delta, *bind = read_take(
        path, fps, with_bind=with_bind
    )

    def idx(key):
        return names.index(bones[key])

    hip = centers[:, idx("pelvis")]
    # Native uploaded MPFB2's bind space is Blender Z-up. Track the horizontal
    # course of the filmed crossing without rotating away pelvis counter-twist.
    smooth = gaussian_filter1d(hip[:, :2], 0.65 * fps, axis=0, mode="nearest")
    velocity = np.gradient(smooth, axis=0)
    angle = np.unwrap(np.arctan2(velocity[:, 0], -velocity[:, 1]))
    align = Rotation.from_euler("z", -angle[:, None]).as_matrix()
    relative = (align[:, None] @ (centers - hip[:, None])[:, :, :, None])[..., 0]
    p = idx("pelvis")
    # Root and other ancestors may have a constant oriented bind.
    pelvis_world = align @ world[:, p]
    return (names, relative, delta, pelvis_world, hip, angle, *bind)
