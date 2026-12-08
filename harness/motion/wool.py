"""Run the harness wool solver on welded garment vertices, then restore UV seams."""

import subprocess
import numpy as np
from layers import separate


def weights(obj, name):
    gi = obj.vertex_groups[name].index
    return np.array(
        [sum(g.weight for g in v.groups if g.group == gi) for v in obj.data.vertices]
    )


def drape(obj, cfg, position, normals, joints, root, fps, out, python, solver):
    mesh = obj.data
    mesh.calc_loop_triangles()
    tri = np.asarray([t.vertices[:] for t in mesh.loop_triangles], int)
    rest = np.asarray([v.co[:] for v in mesh.vertices], np.float32)
    rest_n = np.asarray([v.normal[:] for v in mesh.vertices], np.float32)
    coat = weights(obj, cfg["group"]) > 0.5
    pants = weights(obj, cfg["trousers"]) > 0.5
    if cfg.get("sleeve_bones"):
        sleeve_weight = sum(weights(obj, name) for name in cfg["sleeve_bones"])
        coat = coat & (sleeve_weight < 0.35)
    mask = coat & (rest[:, 2] < cfg["top_m"])
    for _ in range(2):
        mask[tri[mask[tri].any(1) & coat[tri].all(1)]] = True
    ids = np.flatnonzero(mask)
    remap = np.full(len(rest), -1)
    remap[ids] = np.arange(len(ids))
    faces = remap[tri[mask[tri].all(1)]]
    pin = np.clip(
        (rest[ids, 2] - cfg["pin_start_m"]) / (cfg["pin_end_m"] - cfg["pin_start_m"]),
        0,
        1,
    )
    pin = pin * pin * (3 - 2 * pin)
    starts = []
    ends = []
    ra = []
    rb = []
    for s in "lr":
        h, k, a = [joints[key + "_" + s] for key in ["thigh", "calf", "foot"]]
        hip = joints["pelvis"]
        starts.extend([hip + 0.45 * (h - hip) + [0, 0.04, 0], h, k])
        ends.extend([h - [0, 0.02, 0], k, a])
        ra.extend(cfg.get("capsule_top_m", [0.098, 0.10, 0.070]))
        rb.extend(cfg.get("capsule_bottom_m", [0.092, 0.072, 0.054]))
    inp, outp = out / "cloth_input.npz", out / "cloth_output.npz"
    np.savez(
        inp,
        coat_rest=rest[ids],
        coat_rest_nrm=rest_n[ids],
        coat_tris=faces,
        coat_skinned=position[:, ids],
        pin_w=pin,
        cap_a=np.stack(starts, axis=1),
        cap_b=np.stack(ends, axis=1),
        cap_ra=ra,
        cap_rb=rb,
        root_vel=np.gradient(root[:, :3], axis=0) * fps,
        fps=fps,
    )
    cmd = [str(python), str(solver), "--in", str(inp), "--out", str(outp)]
    if cfg.get("material"):
        cmd.extend(["--preset", str(cfg["material"])])
    subprocess.run(cmd, check=True)
    cloth = np.load(outp)["coat_sim"]
    if not np.isfinite(cloth).all():
        raise ValueError("Non-finite wool simulation")
    diff = np.linalg.norm(cloth - position[:, ids], axis=2)
    position[:, ids] = cloth
    # Trousers fitted under a heavy overcoat compress against the collision
    # envelope. Preserve the exposed lower legs and taper into the covered knee.
    pants_ids = np.flatnonzero(pants)
    fit = np.clip((rest[pants_ids, 2] - (rest[ids, 2].min() - 0.11)) / 0.11, 0, 1)
    fit = fit * fit * (3 - 2 * fit)
    starts = np.stack(starts, axis=1)
    ends = np.stack(ends, axis=1)
    left = rest[pants_ids, 0] > 0
    underlayer_max = 0.0

    trouser = tri[pants[tri].all(1)]
    bodies, body_ix = np.unique(trouser, return_inverse=True)
    body_faces = body_ix.reshape(-1, 3)
    intersections = []
    for i, p in enumerate(cloth):
        pts = position[i, pants_ids].copy()
        best = np.full(len(pts), np.inf)
        fitted = pts.copy()
        for ci, (a, b) in enumerate(zip(starts[i], ends[i])):
            axis = b - a
            t = np.clip((pts - a) @ axis / max(axis @ axis, 1e-10), 0, 1)
            center = a + t[:, None] * axis
            radial = pts - center
            radius = np.maximum(np.linalg.norm(radial, axis=1), 1e-8)
            limit = (ra[ci] * (1 - t) + rb[ci] * t) * 0.86
            score = radius - limit
            use = (score < best) & (left == (ci < 3))
            # At the waistband the two pelvis pieces share a central fabric panel.
            if ci in [0, 3]:
                use = score < best
            best[use] = score[use]
            fitted[use] = (
                center[use]
                + radial[use] * np.minimum(1, limit[use] / radius[use])[:, None]
            )
        world_z = pts[:, 1] - root[i, 1]
        covered = np.maximum(
            fit, np.clip((world_z - rest[ids, 2].min() + 0.06) / 0.10, 0, 1)
        )
        change = (fitted - pts) * covered[:, None]
        change *= np.minimum(
            1, 0.025 / np.maximum(np.linalg.norm(change, axis=1), 1e-8)
        )[:, None]
        underlayer_max = max(
            underlayer_max, float(np.max(np.linalg.norm(change, axis=1)))
        )
        position[i, pants_ids] = pts + change
        body = position[i, bodies]
        bn = np.zeros_like(body)
        fn = np.cross(
            body[body_faces[:, 1]] - body[body_faces[:, 0]],
            body[body_faces[:, 2]] - body[body_faces[:, 0]],
        )
        for j in range(3):
            np.add.at(bn, body_faces[:, j], fn)
        bl = np.linalg.norm(bn, axis=1)
        good = (bl > 1e-10) & (rest[bodies, 2] > rest[ids, 2].min() - 0.11)
        normals[i, bodies[good]] = bn[good] / bl[good, None]
    contact_groups = pants | (weights(obj, cfg["boots"]) > 0.5)
    obstacle_tri = tri[contact_groups[tri].all(1)]
    obstacles, obstacle_faces = np.unique(obstacle_tri, return_inverse=True)
    inner_faces = obstacle_faces.reshape(-1, 3)
    inner = position[:, obstacles]
    counts, correction = separate(
        cloth, faces, inner, inner_faces, rest[ids], root[:, 3]
    )
    hand_counts = [0] * len(position)
    glove_correction = 0.0
    if cfg.get("hands"):
        glove_mask = weights(obj, cfg["hands"]) > 0.5
        glove_ids, glove_faces = np.unique(
            tri[glove_mask[tri].all(1)], return_inverse=True
        )
        hand_counts, glove_correction = separate(
            cloth,
            faces,
            position[:, glove_ids],
            glove_faces.reshape(-1, 3),
            rest[ids],
            root[:, 3],
            exterior=True,
        )
    from mathutils.bvhtree import BVHTree

    intersections = [
        len(
            BVHTree.FromPolygons(p, faces, all_triangles=True).overlap(
                BVHTree.FromPolygons(body, inner_faces, all_triangles=True)
            )
        )
        for p, body in zip(cloth, inner)
    ]
    position[:, ids] = cloth
    # A point just outside the trouser can round into it at ACT2 precision.
    # Use a separation margin only if that actually occurs on the packed grid.
    packed_contacts = False
    for i, frame in enumerate(position):
        lo = frame.min(0)
        extent = np.maximum(np.ptp(frame, axis=0), 1e-5)

        def snapped(vertices):
            return (
                np.rint((frame[vertices] - lo) / extent * 65535).astype(float)
                / 65535
                * extent
                + lo
            )

        coat_tree = BVHTree.FromPolygons(snapped(ids), faces, all_triangles=True)
        if coat_tree.overlap(
            BVHTree.FromPolygons(snapped(obstacles), inner_faces, all_triangles=True)
        ):
            packed_contacts = True
            break
    if packed_contacts:
        intersections, extra = separate(
            cloth, faces, inner, inner_faces, rest[ids], root[:, 3], epsilon=0.00015
        )
        correction += extra
        position[:, ids] = cloth
    for i, p in enumerate(cloth):
        n = np.zeros_like(p)
        fn = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        for j in range(3):
            np.add.at(n, faces[:, j], fn)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        n = n * (1 - pin[:, None]) + normals[i, ids] * pin[:, None]
        normals[i, ids] = n / np.maximum(
            np.linalg.norm(n, axis=1, keepdims=True), 1e-12
        )
    return dict(
        vertices=len(ids),
        free=int((pin < 0.999).sum()),
        displacement_p95_mm=float(np.percentile(diff, 95) * 1000),
        skirt_glove_intersection_frames=int(np.count_nonzero(hand_counts)),
        glove_compression_max_mm=glove_correction,
        contact_correction_max_mm=correction,
        underlayer_fit_max_mm=underlayer_max * 1000,
        garment_obstacle_intersection_frames=int(np.count_nonzero(intersections)),
        max_triangle_pairs=max(intersections),
    )
