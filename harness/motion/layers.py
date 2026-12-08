"""Resolve residual triangle contacts between simulated outerwear and its lining."""

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


def separate(cloth, faces, inner, inner_faces, rest, yaw, exterior=False, epsilon=0.0):
    # Use a common direction for adjacent inner/outer folds of the same panel.
    radial = rest[:, :2].copy()
    radial[:, 1] -= np.median(radial[:, 1])
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
    directions = np.stack(
        [
            np.cos(yaw[:, None]) * radial[:, 0] - np.sin(yaw[:, None]) * radial[:, 1],
            np.zeros((len(yaw), len(rest))),
            -np.sin(yaw[:, None]) * radial[:, 0] - np.cos(yaw[:, None]) * radial[:, 1],
        ],
        axis=2,
    )
    # A rising shin meets the skirt from below during curb descent. Let the
    # free hem ride over it instead of driving the back panel horizontally.
    hem = np.clip((rest[:, 2].min() + 0.20 - rest[:, 2]) / 0.17, 0, 1)
    directions[:, :, 1] = hem * (0.75 + 1.8 * np.maximum(radial[:, 1], 0))
    if exterior:
        # Gloves are outside the garment. Their contact compresses the wool
        # toward the trunk while the trouser/boot constraints act outward.
        directions[:, :, 1] = 0
        directions *= -1
    directions /= np.maximum(np.linalg.norm(directions, axis=2, keepdims=True), 1e-6)
    tree = KDTree(len(rest))
    for j, v in enumerate(rest):
        tree.insert(v, j)
    tree.balance()
    pairs = np.array(
        [
            (j, k, 1 - dist / 0.048)
            for j, v in enumerate(rest)
            for _, k, dist in tree.find_range(v, 0.048)
        ]
    )
    src, dst = pairs[:, :2].astype(int).T
    strength = pairs[:, 2]
    inside = [
        BVHTree.FromPolygons(p, inner_faces, all_triangles=True, epsilon=epsilon)
        for p in inner
    ]
    original = cloth.copy()
    for _ in range(9):
        amount = np.zeros(cloth.shape[:2], np.float32)
        for i, p in enumerate(cloth):
            contacts = BVHTree.FromPolygons(
                p, faces, all_triangles=True, epsilon=epsilon
            ).overlap(inside[i])
            if not contacts:
                continue
            a, b = np.asarray(contacts).T
            ci = faces[a]
            pi = inner_faces[b]
            axis = directions[i, ci].mean(1)
            axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)
            depth = (inner[i, pi] * axis[:, None]).sum(2).max(1) - (
                p[ci] * axis[:, None]
            ).sum(2).min(1)
            pushes = np.zeros(len(rest))
            np.maximum.at(
                pushes, ci.ravel(), np.repeat(np.clip(depth + 0.003, 0.002, 0.012), 3)
            )
            active = pushes[src] > 0
            np.maximum.at(
                amount[i], dst[active], pushes[src[active]] * strength[active]
            )
        if not np.any(amount):
            break
        # A short rounded envelope anticipates and releases a local contact.
        padded = np.pad(amount, ((2, 2), (0, 0)), mode="edge")
        envelope = np.maximum.reduce(
            [
                padded[i : i + len(cloth)] * v
                for i, v in enumerate([0.24, 0.68, 1, 0.68, 0.24])
            ]
        )
        cloth += directions * envelope[:, :, None]
    count = [
        len(
            BVHTree.FromPolygons(p, faces, all_triangles=True, epsilon=epsilon).overlap(
                tree
            )
        )
        for p, tree in zip(cloth, inside)
    ]
    return count, float(np.linalg.norm(cloth - original, axis=2).max() * 1000)
