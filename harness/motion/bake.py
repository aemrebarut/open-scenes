"""Bake a registered rig or a native same-skeleton performance into a scene ACT2."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import act2  # noqa: E402
from contacts import place  # noqa: E402
from terrain import terrain  # noqa: E402
from wool import drape, weights  # noqa: E402
from inputs import resolve  # noqa: E402


def axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [0, 0, 1], [-s, -c, 0]])


def quat(q):
    return Quaternion((q[3], *q[:3]))


def main(args):
    scene = args.scene
    conf = json.loads(args.recipe.read_text())
    candidate = conf["candidates"][args.actor]
    mode = candidate["mode"]
    spec = json.loads((scene / "bundle/bundle.json").read_text())["events"][
        conf["guide"]
    ]
    kin = json.loads(
        (scene / "actors" / conf["guide"] / "kinematics.json").read_text()
    )["frames"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(resolve(scene, args.assets, conf["rig"])))
    obj = bpy.data.objects[conf["mesh"]]
    arm = obj.find_armature()
    if arm is None:
        raise ValueError("Expected a skinned garment mesh")
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks:
            if key.name.startswith("Knee clearance"):
                key.mute = True
    sc = bpy.context.scene
    pb = arm.pose.bones
    rename = conf.get("bones", {})

    def bone(name):
        return pb[rename.get(name, name)]

    frame = json.loads((scene / "proxy/model/model.json").read_text())["frame"]
    ground = terrain(frame, conf["pavements"])
    road = terrain(frame, [])
    fps = conf["fps"]
    native = None if mode == "optical" else np.load(out / "native.npz")
    if native is not None:
        names = native["names"].tolist()
        if set(names) != set(pb.keys()):
            raise ValueError("Native export does not match the target bone names")
        for j, name in enumerate(names):
            rest_bone = pb[name].bone
            parent = rest_bone.parent
            expected = (
                names[native["parents"][j]] if native["parents"][j] >= 0 else None
            )
            if (parent.name if parent else None) != expected:
                raise ValueError(f"Native hierarchy differs at {name}")
            local = (
                (parent.matrix_local.inverted() @ rest_bone.matrix_local)
                if parent
                else rest_bone.matrix_local
            )
            displacement = (local.translation - Vector(native["offsets"][j])).length
            angle = abs(local.to_quaternion().dot(quat(native["bind"][j])))
            if (
                parent and displacement > 0.0005 + 0.01 * local.translation.length
            ) or angle < math.cos(math.radians(0.5) / 2):
                raise ValueError(
                    f"Native rest transform differs at {name}: {displacement:.5f} m, |q dot|={angle:.8f}"
                )
        quats = native["delta"]
        pquats = native["pelvis"]
        src = native["source_time"]
    if mode == "native":
        arm.animation_data_clear()
        arm.matrix_world = Matrix.Identity(4)
        for b in pb:
            b.matrix_basis = Matrix.Identity(4)
        xz = native["root_xz"]
        yaw = native["yaw"]
        support = native["support"]
        n = len(yaw)
        root = np.column_stack([xz[:, 0], ground(*xz.T), xz[:, 1], yaw])
    else:
        n = len(kin)
        if sc.frame_end - sc.frame_start + 1 != n or spec["fps"] != fps:
            raise ValueError("Optical action and guide clock disagree")
        root = np.array([v["root"] for v in kin])
        yaw = root[:, 3]
        support = np.asarray([v["support"] for v in kin]) > 0.5
    boots = weights(obj, conf["garment"]["boots"]) > 0.5
    rest = np.asarray([v.co[:] for v in obj.data.vertices])
    boot_ids = [
        np.flatnonzero(boots & (rest[:, 0] * sign > 0) & (rest[:, 2] < 0.046))
        for sign in [1, -1]
    ]
    nv = len(rest)
    co = np.empty((nv, 3), "f")
    nr = np.empty_like(co)
    pos = np.empty((n, nv, 3), "f")
    normals = np.empty_like(pos)
    foot_name = ["foot_l", "foot_r"]
    upper = set()
    for b in bone("spine_01").children_recursive + [bone("spine_01")]:
        upper.add(b.name)
    # Detect monocular far-arm occlusion corruption in layered video takes:
    # if one upperarm exhibits severe axial roll (>25 deg) or >2.5x erratic jitter (>12 deg std)
    # compared to the visible arm, preserve optical.blend's footstep-locked natural arm chain
    # for that side so the elbow never kinks sideways outward.
    occluded_arm_bones = set()
    if mode == "layered" and native is not None:
        side_stats = {}
        for s in "lr":
            ua = rename.get("upperarm_" + s, "upperarm_" + s)
            if ua in names:
                j_ua = names.index(ua)
                twists = []
                ang_mags = []
                for k in range(len(quats)):
                    qk = quat(quats[k, j_ua]).normalized()
                    _, tw = qk.to_swing_twist("Y")
                    twists.append(math.degrees(tw))
                    ang_mags.append(math.degrees(qk.angle))
                side_stats[s] = (float(np.mean(np.abs(twists))), float(np.std(twists)), float(np.std(ang_mags)))
        if len(side_stats) == 2:
            for s, opp in (("l", "r"), ("r", "l")):
                mtw, stw, smag = side_stats[s]
                _, _, opp_mag = side_stats[opp]
                if mtw > 25.0 or (stw > 12.0 and smag > max(12.0, 2.5 * opp_mag)):
                    for part in ("upperarm_", "lowerarm_", "hand_"):
                        bn = rename.get(part + s, part + s)
                        if bn in pb:
                            occluded_arm_bones.add(bn)
                    print(
                        f"[bake] preserving optical natural arm_{s} (video upperarm_{s} occluded: "
                        f"|twist|={mtw:.1f}deg, std_twist={stw:.1f}deg, std_ang={smag:.1f}deg)",
                        flush=True,
                    )
    update = bpy.context.view_layer.update

    boot_rotations = {}

    def set_global(b, q):
        base = (
            b.parent.matrix
            @ b.parent.bone.matrix_local.inverted()
            @ b.bone.matrix_local
        )
        b.rotation_quaternion = base.to_quaternion().inverted() @ q

    def pose_native(f):
        t = src[f]
        a = int(t)
        b = min(a + 1, len(quats) - 1)
        for j, name in enumerate(names):
            if mode == "layered" and (name not in upper or name in occluded_arm_bones):
                continue
            q = quat(quats[a, j]).slerp(quat(quats[b, j]), t - a)
            # Transition between the last and first repeated same-foot strikes.
            if mode == "layered" and f:
                start = max(1, f - 5)
                resets = np.flatnonzero(np.diff(src[start - 1 : f + 1]) < 0)
                if len(resets):
                    cut = start + int(resets[-1])
                    weight = (f - cut + 1) / 7
                    tail = min(len(quats) - 1, round(src[cut - 1]) + 1 + (f - cut))
                    q = quat(quats[tail, j]).slerp(
                        q, weight * weight * (3 - 2 * weight)
                    )
            # Anatomical axial-twist guard on upper arms so video noise never bends an elbow sideways.
            if name in (rename.get("upperarm_l", "upperarm_l"), rename.get("upperarm_r", "upperarm_r")):
                sw, tw = q.normalized().to_swing_twist("Y")
                tw_lim = math.radians(22.0)
                if abs(tw) > tw_lim:
                    tw = max(-tw_lim, min(tw_lim, tw))
                    q = sw @ Quaternion((0.0, 1.0, 0.0), tw)
            pb[name].rotation_mode = "QUATERNION"
            pb[name].rotation_quaternion = q
        if mode == "native":
            pelvis = bone("pelvis")
            parent = pelvis.parent
            basis = (
                parent.matrix @ parent.bone.matrix_local.inverted()
                if parent
                else Matrix.Identity(4)
            )
            rest_q = (basis @ pelvis.bone.matrix_local).to_quaternion()
            pelvis.rotation_quaternion = rest_q.inverted() @ quat(pquats[f])
            pelvis.location = (0, 0, 0)
        update()
        if boot_rotations:
            for si, s in enumerate("lr"):
                b = bone("foot_" + s)
                set_global(
                    b, boot_rotations[s][f] @ b.bone.matrix_local.to_quaternion()
                )
            update()

    def surf(with_normals):
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = ev.to_mesh()
        mesh.vertices.foreach_get("co", co.ravel())
        if with_normals:
            mesh.vertices.foreach_get("normal", nr.ravel())
        ev.to_mesh_clear()

    if mode == "native":
        ankle = np.empty((n, 2, 3))
        shoes = [np.empty((n, len(ids), 3)) for ids in boot_ids]
        native_hip = native["hip"][:, 2]
        # The rigid boot cannot follow bare-foot flexion during flat support.
        # Retain heel strike and toe-off. Only the shoe's tilt is conditioned.
        rotations = {s: [] for s in "lr"}
        for f in range(n):
            pose_native(f)
            for s in "lr":
                b = bone("foot_" + s)
                rotations[s].append(
                    (b.matrix @ b.bone.matrix_local.inverted()).to_quaternion()
                )
        from contacts import runs

        for si, s in enumerate("lr"):
            phase = np.zeros(n)
            for a, b in runs(support[:, si]):
                phase[a : b + 1] = np.sin(np.linspace(0, np.pi, b - a + 1)) ** 0.7
            seq = []
            for f in range(n):
                q = rotations[s][f]
                neighbors = [
                    rotations[s][np.clip(f + j, 0, n - 1)] for j in (-2, -1, 0, 1, 2)
                ]
                aligned = np.array(
                    [list(v) if q.dot(v) >= 0 else list(-v) for v in neighbors]
                )
                q = Quaternion(
                    np.average(aligned, axis=0, weights=[1, 3, 5, 3, 1])
                ).normalized()
                front = q @ Vector((0, -1, 0))
                flat = Quaternion((0, 0, 1), math.atan2(front.x, -front.y))
                seq.append(q.slerp(flat, 0.12 + 0.85 * phase[f]))
            boot_rotations[s] = seq
        hips = np.zeros_like(ankle)
        lengths = np.array(
            [
                sum(
                    (
                        bone(a + "_" + s).bone.head_local
                        - bone(b + "_" + s).bone.head_local
                    ).length
                    for a, b in [("thigh", "calf"), ("calf", "foot")]
                )
                for s in "lr"
            ]
        )
        for f in range(n):
            pose_native(f)
            surf(False)
            R = axes(yaw[f])
            origin = root[f, :3].copy()
            origin[1] = -bone("pelvis").head.z
            ankle[f] = np.array([bone(k).head[:] for k in foot_name]) @ R.T + origin
            hips[f] = (
                np.array([bone("thigh_" + s).head[:] for s in "lr"]) @ R.T + origin
            )
            for i, ids in enumerate(boot_ids):
                shoes[i][f] = co[ids] @ R.T + origin
        target, grounded, marks = place(ankle, shoes, native_hip, support, ground)
        # Keep every sole vertex for terrain re-evaluation after foothold fitting.
        # Pad with an existing vertex so left/right buffers share a shape.
        count = max(map(len, boot_ids))
        relative_shoes = np.stack(
            [
                np.pad(
                    q - ankle[:, si, None],
                    ((0, 0), (0, count - q.shape[1]), (0, 0)),
                    mode="edge",
                )
                for si, q in enumerate(shoes)
            ]
        )
        np.savez(
            out / "track.npz",
            sole_x=relative_shoes[:, :, :, 0],
            sole_y=relative_shoes[:, :, :, 1],
            sole_z=relative_shoes[:, :, :, 2],
            ground_spec=json.dumps({"frame": frame, "pavements": conf["pavements"]}),
            target=target,
            ankle=ankle,
            grounded=grounded,
            support=support,
            source_height=native_hip,
            hips=hips,
            lengths=lengths,
            boot_low=np.stack([q[:, :, 1].min(1) for q in shoes], axis=1),
        )
        subprocess.run(
            [str(args.python), str(HERE / "track.py"), str(out / "track.npz")],
            check=True,
        )
        tracked = np.load(out / "tracked.npz")
        root[:, 0] += tracked["dxz"][:, 0]
        root[:, 2] += tracked["dxz"][:, 1]
        root[:, 1] = ground(root[:, 0], root[:, 2])
        target = tracked["target"]
        pelvis_y = tracked["height"]
    # Find the least lateral clearance for the dressed hands on each sampled
    # pose. Applying this at the upper arm carries the sleeve and cuff together.
    config = conf["garment"]
    corrections = np.zeros((n, 2))
    if config.get("hands"):
        gloves = weights(obj, config["hands"]) > 0.5
        body = weights(obj, config["group"]) > 0.5
        sleeve = sum(weights(obj, b) for b in config["sleeve_bones"]) > 0.35
        trunk = np.flatnonzero(
            body & ~sleeve & (rest[:, 2] > 0.58) & (rest[:, 2] < 1.18)
        )
        hands = [np.flatnonzero(gloves & (rest[:, 0] * sg > 0)) for sg in [1, -1]]
        for f in range(n):
            if mode != "native":
                sc.frame_set(sc.frame_start + f)
            if native is not None:
                pose_native(f)
            surf(False)
            for si, sg in enumerate([1, -1]):
                hand = co[hands[si]]
                panel = co[trunk]
                region = (
                    (panel[:, 2] > hand[:, 2].min() - 0.025)
                    & (panel[:, 2] < hand[:, 2].max() + 0.025)
                    & (panel[:, 1] > hand[:, 1].min() - 0.025)
                    & (panel[:, 1] < hand[:, 1].max() + 0.025)
                )
                if region.any():
                    gap = np.percentile(hand[:, 0] * sg, 1) - np.percentile(
                        panel[region, 0] * sg, 99
                    )
                    arm_length = max(
                        0.20, bone("upperarm_" + "lr"[si]).head.z - np.mean(hand[:, 2])
                    )
                    corrections[f, si] = np.clip(
                        math.atan2(0.032 - gap, arm_length), 0, 0.28
                    )
        for si in range(2):
            corrections[:, si] = np.convolve(
                np.pad(corrections[:, si], 3, mode="edge"),
                [0.04, 0.12, 0.21, 0.26, 0.21, 0.12, 0.04],
                mode="valid",
            )
    keys = {
        "pelvis": ("pelvis", False),
        "spine_03": ("spine_03", True),
        "neck_01": ("neck_01", False),
        "head_tail": ("head", True),
    }
    for s in "lr":
        for k, b, tail in [
            ("thigh", "thigh", 0),
            ("calf", "calf", 0),
            ("foot", "foot", 0),
            ("ball", "ball", 0),
            ("ball_tail", "ball", 1),
            ("shoulder", "upperarm", 0),
            ("elbow", "lowerarm", 0),
            ("wrist", "hand", 0),
        ]:
            keys[k + "_" + s] = (b + "_" + s, tail)
    joints = {k: np.zeros((n, 3)) for k in keys}
    anchors = []
    records = []
    sole_clear = []
    loaded_slip = []
    previous_shoes = {}
    foot_yaws = np.zeros((n, 2))
    for f in range(n):
        if mode != "native":
            sc.frame_set(sc.frame_start + f)
        if native is not None:
            pose_native(f)
        R = axes(yaw[f])
        if mode == "native":
            pelvis = bone("pelvis")
            goals = (target[f] - root[f, :3]) @ R
            hip_z = pelvis_y[f] - root[f, 1]
            # Project only as far as required for the two anatomical leg lengths.
            for si, s in enumerate("lr"):
                h = bone("thigh_" + s)
                k = bone("calf_" + s)
                a = bone("foot_" + s)
                length = (k.head - h.head).length + (a.head - k.head).length - 0.0005
                dxy = np.sum((goals[si, :2] - np.array(h.head)[:2]) ** 2)
                hip_z = min(
                    hip_z,
                    goals[si, 2]
                    + math.sqrt(max(0.001, length**2 - dxy))
                    - (h.head.z - pelvis.head.z),
                )
            pelvis.location = pelvis.bone.matrix_local.to_3x3().inverted() @ Vector(
                (0, 0, hip_z - pelvis.head.z)
            )
            update()
            for si, s in enumerate("lr"):
                h, k, a = [bone(v + "_" + s) for v in ["thigh", "calf", "foot"]]
                h0, k0, a0 = h.head.copy(), k.head.copy(), a.head.copy()
                ankle_rotation = a.matrix.to_quaternion()
                goal = Vector(goals[si])
                axis = (goal - h0).normalized()
                L1, L2 = (k0 - h0).length, (a0 - k0).length
                span = min((goal - h0).length, L1 + L2 - 0.0001)
                along = (L1 * L1 + span * span - L2 * L2) / (2 * span)
                pole = k0 - h0 - axis * (k0 - h0).dot(axis)
                if pole.length < 1e-5:
                    pole = Vector((0, -1, 0)) - axis * (-axis.y)
                knee = (
                    h0
                    + axis * along
                    + pole.normalized() * math.sqrt(max(0, L1 * L1 - along * along))
                )

                def rotate_world(b, q):
                    parent = b.parent.matrix @ b.parent.bone.matrix_local.inverted()
                    b.rotation_quaternion = (
                        parent @ b.bone.matrix_local
                    ).to_quaternion().inverted() @ q
                    update()

                rotate_world(
                    h,
                    (k0 - h0).rotation_difference(knee - h0) @ h.matrix.to_quaternion(),
                )
                rotate_world(
                    k,
                    (a.head - k.head).rotation_difference(goal - k.head)
                    @ k.matrix.to_quaternion(),
                )
                rotate_world(a, ankle_rotation)
        for si, sg in enumerate([1, -1]):
            if corrections[f, si] > 0:
                b = bone("upperarm_" + "lr"[si])
                q = (
                    Quaternion((0, 1, 0), -sg * corrections[f, si])
                    @ b.matrix.to_quaternion()
                )
                set_global(b, q)
        update()
        surf(True)
        pos[f] = co @ R.T + root[f, :3]
        normals[f] = nr @ R.T
        local = {
            k: np.array(bone(b).tail if tail else bone(b).head)
            for k, (b, tail) in keys.items()
        }
        for key, q in local.items():
            joints[key][f] = R @ q + root[f, :3]
        aw = np.array([joints[k][f] for k in foot_name])
        clear = []
        feet = []
        pitch = []
        flat_contact = []
        for si, s in enumerate("lr"):
            shoe = pos[f, boot_ids[si]]
            residual = shoe[:, 1] - ground(shoe[:, 0], shoe[:, 2])
            clear.append(float(np.percentile(residual, 1)))
            loaded = residual < residual.min() + 0.002
            flat_contact.append(
                float(support[f, si])
                * min(1.0, np.mean(residual < residual.min() + 0.004) / 0.32)
            )
            if f and support[f, si] and support[f - 1, si]:
                prev, mask = previous_shoes[si]
                common = loaded & mask
                if common.any():
                    loaded_slip.append(
                        float(
                            np.median(
                                np.linalg.norm((shoe - prev)[common][:, [0, 2]], axis=1)
                            )
                            * 1000
                        )
                    )
            previous_shoes[si] = (shoe.copy(), loaded)
            toe = joints["ball_" + s][f]
            v = toe - aw[si]
            foot_yaws[f, si] = math.atan2(v[0], v[2])
            pitch.append(math.degrees(math.atan2(-v[1], np.linalg.norm(v[[0, 2]]))))
            center = 0.45 * aw[si] + 0.55 * toe
            feet.extend([center[0], max(0, clear[-1]), center[2], 0])
        sole_clear.append(clear)
        neck = joints["neck_01"][f]
        head = joints["head_tail"][f]
        face = (
            bone("head").matrix @ bone("head").bone.matrix_local.inverted()
        ).to_quaternion() @ Vector((0, -1, 0))
        mouth = 0.45 * neck + 0.55 * head + 0.11 * R @ np.array(face)
        rec = (
            dict(kin[f])
            if mode != "native"
            else dict(
                f=f,
                t=f / fps,
                pw=0.0,
                glance=0.0,
                support=support[f].astype(int).tolist(),
                contact=flat_contact,
                target_world=target[f].tolist(),
                foot_pitch_deg=pitch,
            )
        )
        rec.update(
            root=root[f].tolist(),
            ankle_world=aw.tolist(),
            shoulder_world_y=joints["spine_03"][f, 1],
            head_yaw_deg=math.degrees(math.atan2(face.x, -face.y)),
            **{k: v.tolist() for k, v in local.items()},
        )
        if native is not None:
            rec["source_frame"] = float(src[f])
        records.append(rec)
        anchors.append([*neck, yaw[f], *mouth, road(root[f, 0], root[f, 2]), *feet])
    if mode == "native":
        # The pitch judge expects pitch relative to the shoe's flat support pose.
        for si in range(2):
            base = np.median(
                [
                    records[i]["foot_pitch_deg"][si]
                    for i in np.flatnonzero(support[:, si])
                ]
            )
            for rec in records:
                rec["foot_pitch_deg"][si] -= base
        speed = np.linalg.norm(np.gradient(root[:, [0, 2]], axis=0), axis=1) * fps
        for i, r in enumerate(records):
            r["speed_mps"] = float(speed[i])
        steps = []
        for a, m, si, _ in marks:
            pts = pos[m, boot_ids[si]][:, [0, 2]]
            y = foot_yaws[m, si]
            fw = np.array([np.sin(y), np.cos(y)])
            lat = fw[::-1] * [1, -1]
            center = (
                fw * np.mean(np.percentile(pts @ fw, [2, 98]))
                + lat * np.mean(np.percentile(pts @ lat, [2, 98]))
                - 0.045 * fw
            )
            steps.append(
                dict(
                    u=round(a / (n - 1), 5),
                    x=center[0],
                    z=center[1],
                    y=float(ground(*center)),
                    yaw=y,
                    side="LR"[si],
                    exact_sole=True,
                )
            )
        steps.sort(key=lambda v: v["u"])
    else:
        steps = spec["footsteps"]
    garment = drape(
        obj,
        conf["garment"],
        pos,
        normals,
        joints,
        root,
        fps,
        out,
        args.python,
        HERE.parent / "stages/aunt_comic4_v2/warp_wool_coat.py",
    )
    path = out / f"actor_{args.actor}.bin"
    nv, nt = act2.write(
        path, scene / "bundle" / spec["file"], obj.data, pos, normals, anchors, fps
    )
    meta = {
        **spec,
        "id": args.actor,
        "label": candidate["label"],
        "url_param": args.actor,
        "file": path.name,
        "frames": n,
        "verts": nv,
        "tris": nt,
        "fps": fps,
        "duration_s": (n - 1) / fps,
        "schedule": {"mode": "manual"},
        "footsteps": steps,
        "tags": ["human", "target", "alt", mode, "warp_wool", "mpfb2_pbr_act2"],
    }
    meta.pop("hotkey", None)
    for name, data in [
        ("event_meta", meta),
        ("kinematics", dict(actor_id=args.actor, mode=mode, fps=fps, frames=records)),
        (
            "textile",
            dict(
                **garment,
                shoulder_clearance_p95_deg=float(
                    np.degrees(np.percentile(corrections, 95))
                ),
                sole_floor_min_mm=float(np.min(sole_clear) * 1000),
                loaded_sole_slip_p95_mm=float(np.percentile(loaded_slip, 95))
                if loaded_slip
                else None,
            ),
        ),
    ]:
        (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False))
    print(args.actor, n, garment, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["scene", "recipe", "assets", "out", "python"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--actor", required=True)
    main(parser.parse_args(sys.argv[sys.argv.index("--") + 1 :]))
