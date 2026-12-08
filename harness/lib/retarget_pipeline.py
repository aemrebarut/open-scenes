#!/usr/bin/env python3
"""Universal Retargeted-Character Blender 5.2 Finishing Pipeline (`harness/lib/retarget_pipeline.py`).

Takes ANY retargeted animated character (.glb / .gltf / .fbx / .blend) — from Cartwheel Cartographer,
Cartwheel Native Character Gen, MPFB2, or UniRig — and prepares it cleanly for ANY Blender scene:
  1. Ignores hidden glTF bone-display icospheres when measuring character bounds.
  2. Normalizes arbitrary source units (e.g. cm-scale Rodin exports H=170.3) to exact metric `--height-m`.
  3. Auto-detects and fixes Y-up / Z-up +-90 deg root pitch flips (e.g. MPFB2 Human.rig in Cartographer).
  4. Clears broken custom split normals + enforces smooth shading (fixes fractured generative GLB shading).
  5. Enables Dual-Quaternion `use_deform_preserve_volume = True` on non-MHR rigs (prevents shoulder collapse).
  6. Cleans dielectric PBR materials (eliminates generative metallic bias, clamps cloth roughness >= 0.74).
  7. Optional rigid boot-sole weighting (`lowest 15mm -> 50mm` blend to ankle) so planted soles stay crisp.
  8. Grounds character cleanly to `--floor-z` and places at `--pos x,y,z` + `--yaw-deg`.

Usage (standalone or imported):
  blender/run -b --factory-startup --python-exit-code 1 -P harness/lib/retarget_pipeline.py -- \
    --input scratch/bench/carto_rodin_autorig.glb --out-blend scratch/bench/finished_rodin.blend \
    --height-m 1.78 --floor-z 0.0 [--rigid-boots] [--night-albedo 0.55]
"""
import argparse, json, math, sys
from pathlib import Path
from statistics import median
import numpy as np
import bpy
from mathutils import Matrix, Quaternion, Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out-blend", required=True)
    p.add_argument("--height-m", type=float, default=1.75)
    p.add_argument("--floor-z", type=float, default=0.0)
    p.add_argument("--yaw-deg", type=float, default=0.0)
    p.add_argument("--pos", default="0,0,0")
    p.add_argument("--is-mhr", action="store_true", help="Keep linear skinning (required for MHR native body correctives)")
    p.add_argument("--rigid-boots", action="store_true", help="Anchor lowest 15mm boot soles rigidly to ankle bone")
    p.add_argument("--contact-ik", action="store_true", help="Bake 80ms Gaussian planted-foot 2-bone IK to kill stance slip")
    p.add_argument("--keep-custom-normals", action="store_true", help="Do not clear imported custom split normals")
    p.add_argument("--roughness-floor", type=float, default=0.74)
    p.add_argument("--specular-level", type=float, default=0.25)
    p.add_argument("--normal-strength", type=float, default=0.35)
    return p.parse_args(argv)


def eval_world_verts(objs, depsgraph):
    chunks = []
    for o in objs:
        eo = o.evaluated_get(depsgraph)
        me = eo.to_mesh()
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        M = np.array(eo.matrix_world, dtype=np.float32)
        chunks.append(co @ M[:3, :3].T + M[:3, 3])
        eo.to_mesh_clear()
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), np.float32)


def find_bone_group(obj, patterns):
    vgs = {vg.name.lower(): vg for vg in obj.vertex_groups}
    for pat in patterns:
        for lname, vg in vgs.items():
            if all(tok in lname for tok in pat):
                return vg
    return None


def finish_rigid_boot_soles(rig, meshes, scale_to_m):
    """Keep work-boot soles rigid (lowest 15mm -> smooth blend to 50mm), adapted from Lantern Port."""
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    changed = 0
    for obj in meshes:
        verts = eval_world_verts([obj], deps)
        for side in ("left", "right"):
            s_short = "l" if side == "left" else "r"
            ankle = find_bone_group(obj, [[side, "ankle"], [side, "foot"], ["foot", f"_{s_short}"], ["ankle", f"_{s_short}"]])
            foot = find_bone_group(obj, [[side, "toe"], [side, "ball"], ["ball", f"_{s_short}"], [side, "foot"]])
            if ankle is None:
                continue
            idxs = {ankle.index} | ({foot.index} if foot else set())
            sel = [v for v in obj.data.vertices if sum(g.weight for g in v.groups if g.group in idxs) > 0.4]
            if not sel:
                continue
            low = min(float(verts[v.index, 2]) for v in sel)
            lo_band = 0.015 / max(1e-4, scale_to_m)
            hi_band = 0.035 / max(1e-4, scale_to_m)
            for v in sel:
                dz = float(verts[v.index, 2]) - low
                t = max(0.0, min(1.0, (dz - lo_band) / max(1e-6, hi_band)))
                alpha = 1.0 - t * t * (3.0 - 2.0 * t)
                if alpha <= 0.0:
                    continue
                old = {g.group: g.weight for g in v.groups}
                for gi, w in old.items():
                    nv = w * (1.0 - alpha) + (alpha if gi == ankle.index else 0.0)
                    if nv > 1e-5:
                        obj.vertex_groups[gi].add([v.index], nv, "REPLACE")
                    else:
                        obj.vertex_groups[gi].remove([v.index])
                if ankle.index not in old:
                    ankle.add([v.index], alpha, "REPLACE")
                changed += 1
    rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    return changed


def _find_bone_name(rig, patterns):
    low = {b.name.lower(): b.name for b in rig.pose.bones}
    for pat in patterns:
        for ln, orig in low.items():
            if all(tok in ln for tok in pat):
                return orig
    return None


def _gaussian_1d(values, sigma):
    if sigma < 1e-4 or len(values) < 2:
        return list(values)
    radius = max(1, math.ceil(3.0 * sigma))
    w = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-radius, radius + 1)]
    tot = sum(w)
    n = len(values)
    return [
        sum((values[min(max(j + i, 0), n - 1)] * wi for i, wi in zip(range(-radius, radius + 1), w)), values[0] * 0) / tot
        for j in range(n)
    ]


def _contact_spans(points, fps, speed_limit=0.38):
    floor = sorted(p.z for p in points)[int(len(points) * 0.05)]
    spd = [
        (points[min(i + 1, len(points) - 1)] - points[max(0, i - 1)]).length * fps / (1 if i in (0, len(points) - 1) else 2)
        for i in range(len(points))
    ]
    planted = [p.z < floor + 0.065 and v < speed_limit for p, v in zip(points, spd)]
    for i in range(1, len(points) - 1):
        if planted[i - 1] and planted[i + 1]:
            planted[i] = True
    spans, start = [], None
    for i, val in enumerate(planted + [False]):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= 3:
                spans.append((start, i - 1))
            start = None
    return spans, floor


def _foot_headings(rotations):
    reliable = []
    for i, q in enumerate(rotations):
        if math.hypot(q.w, q.z) < 0.15:
            continue
        ang = 2.0 * math.atan2(q.z, q.w)
        if reliable:
            ang = reliable[-1][1] + (ang - reliable[-1][1] + math.pi) % (2.0 * math.pi) - math.pi
        reliable.append((i, ang))
    if not reliable:
        return [0.0] * len(rotations)
    angles = [reliable[0][1]] * len(rotations)
    for (s, a), (e, b) in zip(reliable, reliable[1:]):
        for i in range(s, e + 1):
            angles[i] = a + (b - a) * (i - s) / max(1, e - s)
    for i in range(reliable[-1][0], len(rotations)):
        angles[i] = reliable[-1][1]
    return angles


def _solve_knee(hip, knee, ankle, target, pole):
    upper, lower = (knee - hip).length, (ankle - knee).length
    delta = target - hip
    dist = max(1e-4, min(delta.length, (upper + lower) * 0.998))
    axis = delta.normalized()
    bend = pole - axis * pole.dot(axis)
    bend = bend.normalized() if bend.length > 1e-4 else Vector((0, -1, 0))
    along = (upper * upper - lower * lower + dist * dist) / (2.0 * dist)
    height = math.sqrt(max(0.0, upper * upper - along * along))
    return hip + axis * along + bend * height


def bake_gaussian_contact_ik(scene, rig, parent, meshes, floor_z=0.0):
    """Generalized 80ms Gaussian planted-foot 2-bone IK (Cartographer / MPFB2 / UniRig compatible)."""
    fps = float(scene.render.fps)
    bmap = {"pelvis": _find_bone_name(rig, [["pelvis"], ["hips"], ["root"]])}
    for side, s in (("left", "l"), ("right", "r")):
        bmap[f"{side}_hip"] = _find_bone_name(rig, [[side, "hip"], [side, "upleg"], [side, "thigh"], ["thigh", f"_{s}"], [f"{s}_upleg"]])
        bmap[f"{side}_knee"] = _find_bone_name(rig, [[side, "knee"], [side, "lowleg"], [side, "calf"], [side, "shin"], ["calf", f"_{s}"], [f"{s}_lowleg"]])
        bmap[f"{side}_ankle"] = _find_bone_name(rig, [[side, "ankle"], [side, "foot"], ["foot", f"_{s}"], [f"{s}_foot"]])
        bmap[f"{side}_foot"] = _find_bone_name(rig, [[side, "foot"], [side, "toe"], [side, "ball"], ["ball", f"_{s}"], [f"{s}_ball"]])
        if bmap[f"{side}_foot"] == bmap[f"{side}_ankle"]:
            bmap[f"{side}_foot"] = _find_bone_name(rig, [[side, "toe"], [side, "ball"], ["ball", f"_{s}"], [side, "end"]]) or bmap[f"{side}_ankle"]
    if any(v is None for v in bmap.values()):
        return {"skipped": True, "reason": f"missing leg bones: { {k: v for k, v in bmap.items() if v is None} }"}

    frames = list(range(scene.frame_start, scene.frame_end + 1))
    count = len(frames)
    if count < 6:
        return {"skipped": True, "reason": "too few frames"}
    sigma = fps * 0.08

    # Measure real sole geometry in REST pose
    rig.data.pose_position = "REST"
    scene.frame_set(frames[0])
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    geom = {}
    for side in ("left", "right"):
        an_n, ft_n = bmap[f"{side}_ankle"], bmap[f"{side}_foot"]
        ankle_m = rig.matrix_world @ rig.data.bones[an_n].matrix_local
        toe_p = rig.matrix_world @ (rig.data.bones[ft_n].tail_local if ft_n == an_n else rig.data.bones[ft_n].head_local)
        fwd = toe_p - ankle_m.translation
        fwd.z = 0.0
        fwd = fwd.normalized() if fwd.length > 1e-4 else Vector((0, -1, 0))
        right = Vector((-fwd.y, fwd.x, 0.0))
        ref_q = Matrix((right, -fwd, Vector((0, 0, 1)))).transposed().to_quaternion()
        parts, pts = [], []
        for o in meshes:
            gnames = {an_n, ft_n}
            gids = {g.index for g in o.vertex_groups if g.name in gnames}
            if not gids:
                continue
            verts = eval_world_verts([o], deps)
            idxs = [v.index for v in o.data.vertices if sum(g.weight for g in v.groups if g.group in gids) > 0.4 and verts[v.index, 2] < ankle_m.translation.z + 0.09]
            if idxs:
                parts.append((o, idxs))
                pts.extend(verts[idxs])
        if not pts:
            rig.data.pose_position = "POSE"
            return {"skipped": True, "reason": f"no weighted {side} sole geometry"}
        pts_a = np.array(pts)
        low = float(pts_a[:, 2].min())
        sole_c = pts_a[pts_a[:, 2] < low + 0.008].mean(axis=0)
        geom[side] = {"parts": parts, "center": ankle_m.inverted() @ Vector(sole_c), "calib": ankle_m.to_quaternion().inverted() @ ref_q}
    rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()

    # Sample original motion across all frames
    samples, world_m, basis_ls = [], [], []
    centers = {"left": [], "right": []}
    boot_loc = {"left": [], "right": []}
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        mats = {k: (rig.matrix_world @ rig.pose.bones[bn].matrix).copy() for k, bn in bmap.items()}
        samples.append({k: m.translation.copy() for k, m in mats.items()})
        world_m.append(mats)
        basis_ls.append({k: (rig.pose.bones[bn].location.copy(), rig.pose.bones[bn].scale.copy()) for k, bn in bmap.items()})
        deps = bpy.context.evaluated_depsgraph_get()
        vmap = {o.name: eval_world_verts([o], deps) for o in meshes}
        for side in ("left", "right"):
            an = mats[f"{side}_ankle"]
            inv = np.array(an.inverted())
            centers[side].append(an @ geom[side]["center"])
            pts = np.concatenate([vmap[o.name][idxs] for o, idxs in geom[side]["parts"]])
            boot_loc[side].append(pts @ inv[:3, :3].T + inv[:3, 3])

    pelv_spd = median(math.hypot(b["pelvis"].x - a["pelvis"].x, b["pelvis"].y - a["pelvis"].y) * fps for a, b in zip(samples, samples[1:]))
    spd_lim = max(0.38, 0.6 * pelv_spd)
    spans = {side: _contact_spans(centers[side], fps, spd_lim)[0] for side in ("left", "right")}
    if not spans["left"] and not spans["right"]:
        return {"skipped": True, "reason": "no stance spans detected"}

    targets, orients = {"left": [], "right": []}, {"left": [], "right": []}
    for side in ("left", "right"):
        cal = geom[side]["calib"]
        rots = [m[f"{side}_ankle"].to_quaternion() for m in world_m]
        for i in range(1, count):
            if rots[i].dot(rots[i - 1]) < 0:
                rots[i].negate()
        rots = [Quaternion(tuple(q)).normalized() for q in _gaussian_1d([np.array(tuple(q)) for q in rots], fps * 0.045)]
        hdgs = _foot_headings([r @ cal for r in rots])
        anchors = []
        for s_i, e_i in spans[side]:
            anc = Vector(tuple(median(centers[side][i][ax] for i in range(s_i, e_i + 1)) for ax in range(3)))
            yaw = median(hdgs[s_i:e_i + 1])
            q_anc = Quaternion((0, 0, 1), yaw) @ cal.inverted()
            conf = _gaussian_1d([float(s_i <= i <= e_i) for i in range(count)], sigma)
            anchors.append((anc, q_anc, conf))
        for i in range(count):
            src = world_m[i][f"{side}_ankle"]
            rot = rots[i].copy()
            ctr = centers[side][i].copy()
            tot = min(1.0, sum(c[i] for _, _, c in anchors))
            if tot > 0:
                acc = np.array(tuple(rot)) * max(0.0, 1.0 - tot)
                for anc, qa, c in anchors:
                    wi = c[i]
                    ctr += (anc - centers[side][i]) * wi
                    qq = qa.copy()
                    if qq.dot(rot) < 0:
                        qq.negate()
                    acc += np.array(tuple(qq)) * wi
                rot = Quaternion(tuple(acc)).normalized()
            sc_m = rot.to_matrix() @ Matrix.Diagonal(src.to_scale())
            tgt = ctr - sc_m @ geom[side]["center"]
            bot = float((boot_loc[side][i] @ np.array(sc_m).T)[:, 2].min())
            tgt.z = src.translation.z * (1.0 - tot) + (floor_z - bot) * tot
            min_an = floor_z - bot
            diff = tgt.z - min_an
            tgt.z = 0.5 * (tgt.z + min_an + math.sqrt(diff * diff + 0.0005 ** 2)) + 0.0005
            targets[side].append(tgt)
            orients[side].append(rot)

    # Knee bend planes & pelvis lowering reserve
    poles = {}
    for side in ("left", "right"):
        ps = []
        for s in samples:
            hip, kn, an = s[f"{side}_hip"], s[f"{side}_knee"], s[f"{side}_ankle"]
            ax = (an - hip).normalized()
            pl = kn - hip - ax * (kn - hip).dot(ax)
            if pl.length < 0.02:
                across = s["left_hip"] - s["right_hip"]
                pl = ps[-1].copy() if ps else Vector((across.y, -across.x, 0)).normalized()
            else:
                pl.normalize()
            ps.append(pl)
        poles[side] = [p.normalized() for p in _gaussian_1d(ps, fps * 0.06)]

    req_drop = []
    for i, s in enumerate(samples):
        drop = 0.0
        for side in ("left", "right"):
            hip, kn, an = s[f"{side}_hip"], s[f"{side}_knee"], s[f"{side}_ankle"]
            tgt = targets[side][i]
            reach = 0.985 * ((hip - kn).length + (kn - an).length)
            horiz = math.hypot(hip.x - tgt.x, hip.y - tgt.y)
            allowed = math.sqrt(max(0.01, reach * reach - horiz * horiz))
            drop = max(drop, hip.z - tgt.z - allowed)
        req_drop.append(drop)
    rad = max(1, math.ceil(3.0 * fps * 0.06))
    env = [max(req_drop[max(0, i - rad):min(count, i + rad + 1)]) for i in range(count)]
    drops = _gaussian_1d(env, fps * 0.06)

    # Bake solved two-bone IK keyframes
    scene.frame_set(frames[0])
    base_z = float(parent.location.z)
    prev_q = {}
    for i, f in enumerate(frames):
        scene.frame_set(f)
        parent.location.z = base_z - drops[i]
        parent.keyframe_insert("location", index=2, frame=f)
        bpy.context.view_layer.update()
        shift = Vector((0, 0, -drops[i]))
        for side in ("left", "right"):
            hip = samples[i][f"{side}_hip"] + shift
            kn = samples[i][f"{side}_knee"] + shift
            an = samples[i][f"{side}_ankle"] + shift
            tgt = targets[side][i]
            solved = _solve_knee(hip, kn, an, tgt, poles[side][i])
            for part, orig, q_des in (
                ("hip", hip, (kn - hip).rotation_difference(solved - hip) @ world_m[i][f"{side}_hip"].to_quaternion()),
                ("knee", solved, (an - kn).rotation_difference(tgt - solved) @ world_m[i][f"{side}_knee"].to_quaternion()),
                ("ankle", tgt, orients[side][i]),
            ):
                kname = f"{side}_{part}"
                bname = bmap[kname]
                pb = rig.pose.bones[bname]
                pb.rotation_mode = "QUATERNION"
                des = Matrix.LocRotScale(orig, q_des, world_m[i][kname].to_scale())
                pb.matrix = rig.matrix_world.inverted() @ des
                pb.location, pb.scale = basis_ls[i][kname]
                q = pb.rotation_quaternion
                if bname in prev_q and q.dot(prev_q[bname]) < 0:
                    q.negate()
                prev_q[bname] = q.copy()
                pb.keyframe_insert("rotation_quaternion", frame=f)
                bpy.context.view_layer.update()

    scene.frame_set(frames[0])
    return {
        "applied": True,
        "sigma_s": 0.08,
        "max_pelvis_drop_m": round(max(drops), 4),
        "spans": {s: len(v) for s, v in spans.items()},
    }


def finish_character_in_scene(
    input_path: Path,
    height_m: float = 1.75,
    floor_z: float = 0.0,
    pos=(0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
    is_mhr: bool = False,
    rigid_boots: bool = False,
    contact_ik: bool = False,
    keep_custom_normals: bool = False,
    roughness_floor: float = 0.74,
    specular_level: float = 0.25,
    normal_strength: float = 0.35,
):
    scene = bpy.context.scene
    ext = input_path.suffix.lower()
    before = set(scene.objects)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(input_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(input_path), automatic_bone_orientation=False)
    elif ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(input_path))
        before = set()
    else:
        raise ValueError(f"Unsupported format: {ext}")

    imported = list(set(scene.objects) - before)
    rigs = [o for o in imported if o.type == "ARMATURE"]
    if not rigs:
        raise RuntimeError(f"No armature found in {input_path}")
    rig = max(rigs, key=lambda r: len(r.data.bones))

    # Filter out hidden glTF bone-display icospheres
    skinned = [o for o in imported if o.type == "MESH" and not o.hide_render and any(m.type == "ARMATURE" for m in o.modifiers) and len(o.data.vertices) > 42]
    if not skinned:
        raise RuntimeError(f"No skinned meshes found in {input_path}")

    parent = bpy.data.objects.new(f"{input_path.stem}_Placement", None)
    scene.collection.objects.link(parent)
    for o in imported:
        if o.parent not in imported:
            o.parent = parent
        if o.type == "MESH" and o not in skinned:
            o.hide_render = True
            o.hide_viewport = True

    # 1. Measure REST pose height from real skinned meshes only & normalize scale to exact height_m
    rig.data.pose_position = "REST"
    scene.frame_set(1)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    V_rest = eval_world_verts(skinned, deps)
    z0 = float(np.percentile(V_rest[:, 2], 0.2))
    z1 = float(np.percentile(V_rest[:, 2], 99.8))
    rest_H = max(1e-4, z1 - z0)
    scale = height_m / rest_H
    parent.scale = (scale, scale, scale)
    bpy.context.view_layer.update()

    # Track head vs sole vertex indices in rest pose for upright orientation verification
    zn = (V_rest[:, 2] - z0) / rest_H
    head_idx = np.where(zn >= 0.88)[0]
    sole_idx = np.where(zn <= 0.025)[0]

    # 2. Switch to POSE mode & auto-detect +-90 deg X root pitch flip (e.g. MPFB2 Z-up root in Y-up glTF)
    rig.data.pose_position = "POSE"
    f_start = 1
    f_end = 1
    if rig.animation_data and rig.animation_data.action:
        fr = rig.animation_data.action.frame_range
        f_start, f_end = int(round(fr[0])), int(round(fr[1]))
    f_probe = min(f_end, f_start + max(1, (f_end - f_start) // 4))
    scene.frame_set(f_probe)
    bpy.context.view_layer.update()

    pitch_fix_deg = 0.0
    if len(head_idx) and len(sole_idx):
        Vp = eval_world_verts(skinned, bpy.context.evaluated_depsgraph_get())
        dh = Vp[head_idx].mean(axis=0) - Vp[sole_idx].mean(axis=0)
        if dh[2] < 0.35 * height_m and abs(dh[1]) > abs(dh[2]):
            # Test +90 deg vs -90 deg around X to pick true upright orientation
            best_deg, best_dz = 0.0, float(dh[2])
            for cand_deg in (90.0, -90.0):
                parent.rotation_euler.x = math.radians(cand_deg)
                bpy.context.view_layer.update()
                Vc = eval_world_verts(skinned, bpy.context.evaluated_depsgraph_get())
                dz_c = float(Vc[head_idx, 2].mean() - Vc[sole_idx, 2].mean())
                if dz_c > best_dz:
                    best_dz = dz_c
                    best_deg = cand_deg
            parent.rotation_euler.x = math.radians(best_deg)
            pitch_fix_deg = best_deg
            bpy.context.view_layer.update()

    # Apply requested yaw and ground cleanly to floor_z on frame f_start
    parent.rotation_euler.z += math.radians(yaw_deg)
    scene.frame_set(f_start)
    bpy.context.view_layer.update()
    V_f0 = eval_world_verts(skinned, bpy.context.evaluated_depsgraph_get())
    cx0 = float(np.median(V_f0[:, 0]))
    cy0 = float(np.median(V_f0[:, 1]))
    fz0 = float(np.percentile(V_f0[:, 2], 0.5))
    parent.location = Vector((pos[0] - cx0, pos[1] - cy0, floor_z + pos[2] - fz0))
    bpy.context.view_layer.update()

    # 3. Skinning & Mesh Shading Hygiene (Lantern-Port Best Practices)
    for o in skinned:
        bpy.context.view_layer.objects.active = o
        if not keep_custom_normals and o.data.has_custom_normals:
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        for poly in o.data.polygons:
            poly.use_smooth = True
        for mod in o.modifiers:
            if mod.type == "ARMATURE":
                mod.use_deform_preserve_volume = (not is_mhr)
        for mat in o.data.materials:
            if not mat or not mat.node_tree:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    if not node.inputs["Metallic"].is_linked and float(node.inputs["Metallic"].default_value) > 0.12:
                        node.inputs["Metallic"].default_value = 0.0
                    if not node.inputs["Roughness"].is_linked:
                        node.inputs["Roughness"].default_value = max(roughness_floor, float(node.inputs["Roughness"].default_value))
                    if "Specular IOR Level" in node.inputs and not node.inputs["Specular IOR Level"].is_linked:
                        node.inputs["Specular IOR Level"].default_value = min(specular_level, float(node.inputs["Specular IOR Level"].default_value))
                elif node.type == "NORMAL_MAP":
                    node.inputs["Strength"].default_value = min(normal_strength, float(node.inputs["Strength"].default_value))

    boot_verts = finish_rigid_boot_soles(rig, skinned, scale) if rigid_boots else 0

    scene.frame_start = f_start
    scene.frame_end = f_end
    ik_rep = bake_gaussian_contact_ik(scene, rig, parent, skinned, floor_z=floor_z) if contact_ik else {"applied": False}
    return {
        "input": str(input_path),
        "bones": len(rig.data.bones),
        "skinned_meshes": [o.name for o in skinned],
        "raw_rest_height": round(rest_H, 4),
        "normalized_height_m": height_m,
        "scale_applied": round(scale, 6),
        "auto_pitch_fix_deg": pitch_fix_deg,
        "preserve_volume_dq": not is_mhr,
        "cleared_custom_normals": not keep_custom_normals,
        "rigid_boot_verts": boot_verts,
        "contact_ik": ik_rep,
        "frame_range": [f_start, f_end],
    }


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pos = tuple(map(float, args.pos.split(",")))
    rep = finish_character_in_scene(
        Path(args.input).resolve(),
        height_m=args.height_m,
        floor_z=args.floor_z,
        pos=pos,
        yaw_deg=args.yaw_deg,
        is_mhr=args.is_mhr,
        rigid_boots=args.rigid_boots,
        contact_ik=args.contact_ik,
        keep_custom_normals=args.keep_custom_normals,
        roughness_floor=args.roughness_floor,
        specular_level=args.specular_level,
        normal_strength=args.normal_strength,
    )
    out = Path(args.out_blend).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    rep["out_blend"] = str(out)
    print("RESULT", json.dumps(rep))


if __name__ == "__main__":
    main()
