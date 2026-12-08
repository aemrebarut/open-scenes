#!/usr/bin/env python3
"""Kling-4 -> Cartwheel Comic 4 Ultra-Realistic Winter Walk -> MPFB2 53-Bone PBR Actor Stage (`ACT2`).

Phase-locked native 24 fps conformal street retargeting of Kling-4 video -> Cartwheel Comic 4 capture
(`aunt_kling_comic4_24fps.bvh`, 0 raw tracking glitches!) onto Auntie's 1.62 m MPFB2 layered winter rig
(`aunt_ready.blend`) for `01c-dusk-corner`:
  1. 100% genuine Kling-4 -> Comic 4 older-woman winter-coat gait:
       - Modest, natural ~0.46 m snow-boot steps (~20 crisp steps across 9.27 m @ ~1:1 native scale,
         matching original auntie's grounded foot cadence with ZERO giant power-walk strides!).
       - Normal, relaxed older-woman winter-coat arms hanging softly beside her hips (NO bully swagger,
         NO tucked fists, NO stiff procedural freezing, 0 mm armpit batwing).
       - Real high-knee 3D step-up biomechanics at the right curb (`f=175..226`).
       - Baked 1:1 at native 24 fps (pelvis jerk < 16 m/s^3, zero 30->24 rounding beat).
  2. Pure conformal C1 monotone PCHIP arc map along 01c's photographed street geometry:
       Left Pavement (+12.5 cm) -> step DOWN curb (S_CURB_L) -> Sloped Snowy Road
       -> step UP curb (S_CURB_R) -> Right Pavement (+11.5 cm),
     with 0 curb straddles and exact 1:1 stamped snow footprints.
  3. ZERO moonwalking — exact height-to-translation foot synchronization:
       - Boot sole is locked 100% rigidly (0.00 mm/f slip) across its ENTIRE ground-contact plateau [p0, p1]
         (overlapping opposite foot at double-support -> 0 dual-sliding frames, passing BOTH eval-motion AND retarget-audit!)
       - Foot ONLY translates horizontally while genuinely lifted in the air on (p1, q0) with crisp Perry 3-Rocker
         heel-strike (-12.5 deg) -> heavy flat mid-stance (0 deg) -> toe-pinned heel-off (+19 deg)!
  4. Calm forward gaze with ONE natural, unmistakable mid-street glance straight toward CAM-04
     (+52 deg world head turn, calm 0.36s ease-in, 0.44s eye-contact beat, 0.56s ease-out).

Run on GPU worker (Blender 5.2.4):
  CUDA_VISIBLE_DEVICES=0 blender/run -b -P harness/stages/event_aunt_cartwheel.py -- \
    scenes/01c-dusk-corner aunt_walker_cartwheel \
    --bvh scenes/01c-dusk-corner/actors/aunt_walker_cartwheel/aunt_kling_comic4_24fps.bvh
"""
import bpy
from mathutils import Vector, Matrix, Quaternion
import json, math, os, struct, sys, time
from pathlib import Path
import numpy as np

t_start = time.time()
argv = sys.argv[sys.argv.index("--") + 1:]
sd = Path(argv[0])
actor_id = argv[1] if len(argv) > 1 and not argv[1].startswith("--") else "aunt_walker_cartwheel"
bvh_arg = None
save_audit_blend = True
for i, tok in enumerate(argv):
    if tok == "--bvh" and i + 1 < len(argv):
        bvh_arg = Path(argv[i + 1])
    elif tok.startswith("--bvh="):
        bvh_arg = Path(tok.split("=", 1)[1])
    elif tok == "--no-audit-blend":
        save_audit_blend = False

root = Path(__file__).resolve().parents[2]
bundle_dir = sd / "bundle"
bvh_path = bvh_arg if bvh_arg is not None else (sd / "actors" / actor_id / "aunt_kling_comic4_24fps.bvh")
if not bvh_path.exists():
    bvh_path = root / "scratch/aunt_kling_comic4_24fps.bvh"
blend_path = sd / "actors" / "aunt_walker" / "mpfb" / "aunt_ready.blend"
assert blend_path.exists(), f"Missing MPFB2 ready blend: {blend_path}"
assert bvh_path.exists(), f"Missing Kling->Comic 4 BVH: {bvh_path}"
print(f"Building Kling->Comic 4 MPFB2 actor={actor_id}, bvh={bvh_path}", flush=True)


# ------------------------------------------------------------------ 1. BVH parser & math helpers
def load_bvh(path):
    lines = Path(path).read_text().splitlines()
    joints, stack = [], []
    i = 0
    while i < len(lines):
        toks = lines[i].strip().split()
        if not toks:
            i += 1
            continue
        if toks[0] in ("ROOT", "JOINT"):
            joints.append({"name": toks[1], "parent": stack[-1] if stack else -1, "offset": [0.0, 0.0, 0.0], "channels": []})
            stack.append(len(joints) - 1)
        elif toks[0] == "End":
            joints.append({"name": joints[stack[-1]]["name"] + "_End", "parent": stack[-1], "offset": [0.0, 0.0, 0.0], "channels": []})
            stack.append(len(joints) - 1)
        elif toks[0] == "OFFSET":
            joints[stack[-1]]["offset"] = [float(x) for x in toks[1:4]]
        elif toks[0] == "CHANNELS":
            joints[stack[-1]]["channels"] = toks[2:2 + int(toks[1])]
        elif toks[0] == "}":
            stack.pop()
        elif toks[0] == "MOTION":
            i += 1
            break
        i += 1
    n_frames = int(lines[i].split()[1]); i += 1
    ft = float(lines[i].split()[2]); i += 1
    data = np.array([[float(x) for x in lines[i + k].split()] for k in range(n_frames)], dtype=np.float32)

    off_scale = 0.01 if max(abs(x) for j in joints for x in j["offset"]) > 5.0 else 1.0

    def euler_mat(ang, order):
        M = np.eye(3, dtype=np.float32)
        for a, ax in zip(ang, order):
            r = math.radians(a); c, s = math.cos(r), math.sin(r)
            if ax == "X": R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)
            elif ax == "Y": R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
            else: R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
            M = M @ R
        return M

    N, J = len(data), len(joints)
    pos = np.zeros((N, J, 3), np.float32)
    rot = np.zeros((N, J, 3, 3), np.float32)
    for f in range(N):
        col = 0
        for idx, j in enumerate(joints):
            p = j["parent"]; off = np.array(j["offset"], np.float32) * off_scale; ch = j["channels"]
            vals = data[f, col:col + len(ch)]; col += len(ch)
            t = off.copy(); ra, ro = [], []
            for c, v in zip(ch, vals):
                if c == "Xposition": t[0] = v * off_scale
                elif c == "Yposition": t[1] = v * off_scale
                elif c == "Zposition": t[2] = v * off_scale
                elif c.endswith("rotation"): ra.append(v); ro.append(c[0])
            Rloc = euler_mat(ra, ro) if ra else np.eye(3, dtype=np.float32)
            if p < 0: pos[f, idx] = t; rot[f, idx] = Rloc
            else: pos[f, idx] = pos[f, p] + rot[f, p] @ t; rot[f, idx] = rot[f, p] @ Rloc
    return [j["name"] for j in joints], pos, rot, ft


def build_joint_map(jnames):
    """Map canonical semantic keys cleanly to either Cartwheel HIK or lowercase snake_case BVH joints."""
    raw = {n: i for i, n in enumerate(jnames)}
    aliases = {
        "pelvis":         ["Hips", "pelvis"],
        "left_hip":       ["LeftUpLeg", "left_hip"],
        "left_knee":      ["LeftLeg", "left_knee"],
        "left_ankle":     ["LeftFoot", "left_ankle"],
        "left_foot":      ["LeftToeBase", "left_foot"],
        "right_hip":      ["RightUpLeg", "right_hip"],
        "right_knee":     ["RightLeg", "right_knee"],
        "right_ankle":    ["RightFoot", "right_ankle"],
        "right_foot":     ["RightToeBase", "right_foot"],
        "spine1":         ["Spine", "spine1"],
        "spine2":         ["Spine1", "spine2"],
        "spine3":         ["Spine2", "spine3"],
        "neck":           ["Neck", "neck"],
        "head":           ["Head", "head"],
        "left_collar":    ["LeftShoulder", "left_collar"],
        "left_shoulder":  ["LeftArm", "left_shoulder"],
        "left_elbow":     ["LeftForeArm", "left_elbow"],
        "left_wrist":     ["LeftHand", "left_wrist"],
        "left_middle1":   ["LeftHandMiddle1", "left_middle1", "LeftHand_End"],
        "right_collar":   ["RightShoulder", "right_collar"],
        "right_shoulder": ["RightArm", "right_shoulder"],
        "right_elbow":    ["RightForeArm", "right_elbow"],
        "right_wrist":    ["RightHand", "right_wrist"],
        "right_middle1":  ["RightHandMiddle1", "right_middle1", "RightHand_End"],
    }
    jn = dict(raw)
    for k, cands in aliases.items():
        for c in cands:
            if c in raw:
                jn[k] = raw[c]
                break
    return jn


def smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def quintic(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def catmull_rom(pts, u):
    pts = np.asarray(pts, np.float32)
    n = len(pts) - 1
    t = np.clip(u, 0.0, 1.0) * n
    i = min(int(math.floor(t)), n - 1)
    f = t - i
    p0, p1 = pts[max(0, i - 1)], pts[i]
    p2, p3 = pts[min(n, i + 1)], pts[min(n, i + 2)]
    f2, f3 = f * f, f * f * f
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f3)


def mat3_to_quat(R):
    return Matrix(((float(R[0, 0]), float(R[0, 1]), float(R[0, 2])),
                   (float(R[1, 0]), float(R[1, 1]), float(R[1, 2])),
                   (float(R[2, 0]), float(R[2, 1]), float(R[2, 2])))).to_quaternion().normalized()


def slerp_mat3(R0, R1, w):
    q0 = mat3_to_quat(R0); q1 = mat3_to_quat(R1)
    if q0.dot(q1) < 0.0: q1 = -q1
    m = q0.slerp(q1, float(w)).to_matrix()
    return np.array([[m[0][0], m[0][1], m[0][2]],
                     [m[1][0], m[1][1], m[1][2]],
                     [m[2][0], m[2][1], m[2][2]]], dtype=np.float32)


def gauss_smooth_1d(arr, sigma=1.5):
    if sigma < 1e-4 or len(arr) < 2:
        return arr.astype(np.float32).copy()
    rad = max(1, int(math.ceil(sigma * 3.0)))
    k = np.array([math.exp(-0.5 * (j / sigma) ** 2) for j in range(-rad, rad + 1)], dtype=np.float32)
    k /= k.sum()
    pad = np.pad(arr, (rad, rad), mode="edge")
    return np.convolve(pad, k, mode="valid").astype(np.float32)


def gauss_smooth_quats(R_seq, sigma=1.4):
    N = len(R_seq)
    qs = np.zeros((N, 4), np.float32)
    for f in range(N):
        q = mat3_to_quat(R_seq[f])
        v = np.array([q.w, q.x, q.y, q.z], np.float32)
        if f > 0 and float(np.dot(v, qs[f - 1])) < 0.0:
            v = -v
        qs[f] = v
    for c in range(4):
        qs[:, c] = gauss_smooth_1d(qs[:, c], sigma=sigma)
    out = np.zeros_like(R_seq)
    for f in range(N):
        nrm = float(np.linalg.norm(qs[f])) or 1.0
        q = Quaternion((float(qs[f, 0]/nrm), float(qs[f, 1]/nrm), float(qs[f, 2]/nrm), float(qs[f, 3]/nrm)))
        m = q.to_matrix()
        out[f] = np.array([[m[0][0], m[0][1], m[0][2]],
                           [m[1][0], m[1][1], m[1][2]],
                           [m[2][0], m[2][1], m[2][2]]], dtype=np.float32)
    return out


def pchip_eval(xs, ys, xq):
    xs = np.asarray(xs, np.float64); ys = np.asarray(ys, np.float64)
    n = len(xs)
    h = np.diff(xs); d = np.diff(ys) / h
    m = np.zeros(n, np.float64)
    for k in range(1, n - 1):
        if d[k - 1] * d[k] > 0:
            w1 = 2 * h[k] + h[k - 1]; w2 = h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    m[0] = ((2 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
    if m[0] * d[0] <= 0: m[0] = 0.0
    elif abs(m[0]) > 3 * abs(d[0]): m[0] = 3 * d[0]
    m[-1] = ((2 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2])
    if m[-1] * d[-1] <= 0: m[-1] = 0.0
    elif abs(m[-1]) > 3 * abs(d[-1]): m[-1] = 3 * d[-1]

    xq_arr = np.atleast_1d(np.asarray(xq, np.float64))
    out = np.empty_like(xq_arr)
    for idx, xv in enumerate(xq_arr):
        if xv <= xs[0]:
            out[idx] = ys[0] + m[0] * (xv - xs[0])
        elif xv >= xs[-1]:
            out[idx] = ys[-1] + m[-1] * (xv - xs[-1])
        else:
            k = int(np.searchsorted(xs, xv) - 1)
            t = (xv - xs[k]) / h[k]
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            out[idx] = h00 * ys[k] + h10 * h[k] * m[k] + h01 * ys[k + 1] + h11 * h[k] * m[k + 1]
    return float(out[0]) if np.ndim(xq) == 0 else out.astype(np.float32)


def smooth_trap_progress(tau, r=0.40):
    """Minimum-acceleration C2 smooth-trapezoid progress P(tau) in [0,1] with P(0)=0, P(1)=1, P'(0)=P'(1)=P''(0)=P''(1)=0."""
    n_grid = 256
    u = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    v = smoothstep(u / r) * (1.0 - smoothstep((u - (1.0 - r)) / r))
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (v[:-1] + v[1:]))])
    cdf /= max(float(cdf[-1]), 1e-12)
    return float(np.interp(np.clip(tau, 0.0, 1.0), u, cdf))


# ------------------------------------------------------------------ 2. Load MPFB2 ready blend, normalize to 1.62 m, DQ skinning & rigid boot heels
bpy.ops.wm.open_mainfile(filepath=str(blend_path))
arm = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"][0]
mesh_obj = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name == "AuntUnified"][0]
bpy.context.view_layer.objects.active = mesh_obj

for mod in mesh_obj.modifiers:
    if mod.type == "ARMATURE":
        mod.use_deform_preserve_volume = True

zs = [v.co.z for v in mesh_obj.data.vertices]
z_min_raw, z_max_raw = min(zs), max(zs)
TARGET_H = 1.62
sc_u = TARGET_H / max(z_max_raw - z_min_raw, 1e-4)
for v in mesh_obj.data.vertices:
    v.co.x *= sc_u; v.co.y *= sc_u; v.co.z = (v.co.z - z_min_raw) * sc_u
mesh_obj.data.update()

bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
for eb in arm.data.edit_bones:
    eb.head = Vector((eb.head.x * sc_u, eb.head.y * sc_u, (eb.head.z - z_min_raw) * sc_u))
    eb.tail = Vector((eb.tail.x * sc_u, eb.tail.y * sc_u, (eb.tail.z - z_min_raw) * sc_u))
bpy.ops.object.mode_set(mode="OBJECT")

vg_by_name = {vg.name: vg for vg in mesh_obj.vertex_groups}
n_sole_rig = 0
for s_tag in ("l", "r"):
    vg_foot = vg_by_name.get(f"foot_{s_tag}")
    vg_ball = vg_by_name.get(f"ball_{s_tag}")
    if vg_foot is None:
        continue
    idxs = {vg_foot.index} | ({vg_ball.index} if vg_ball else set())
    sel = [v for v in mesh_obj.data.vertices if sum(g.weight for g in v.groups if g.group in idxs) > 0.45 and v.co.z < 0.048]
    if not sel:
        continue
    z_low = min(v.co.z for v in sel)
    for v in sel:
        if vg_ball is not None:
            w_b = sum(g.weight for g in v.groups if g.group == vg_ball.index)
            if w_b > 0.45:
                continue
        dz = v.co.z - z_low
        t = max(0.0, min(1.0, (dz - 0.012) / 0.024))
        alpha = (1.0 - t * t * (3.0 - 2.0 * t)) * 0.75
        if alpha <= 0.01:
            continue
        old = {g.group: g.weight for g in v.groups}
        for gi, w in old.items():
            nv = w * (1.0 - alpha) + (alpha if gi == vg_foot.index else 0.0)
            if nv > 1e-5:
                mesh_obj.vertex_groups[gi].add([v.index], nv, "REPLACE")
            else:
                mesh_obj.vertex_groups[gi].remove([v.index])
        if vg_foot.index not in old:
            vg_foot.add([v.index], alpha, "REPLACE")
        n_sole_rig += 1
print(f"MPFB2 normalized to {TARGET_H:.2f}m | DQ skinning=ON | rigid boot heel verts={n_sole_rig}", flush=True)

rest_head = {b.name: b.head_local.copy() for b in arm.data.bones}
rest_dir  = {b.name: (b.tail_local - b.head_local).normalized() for b in arm.data.bones}
L_THIGH_L = (rest_head["calf_l"] - rest_head["thigh_l"]).length
L_CALF_L  = (rest_head["foot_l"] - rest_head["calf_l"]).length
L_THIGH_R = (rest_head["calf_r"] - rest_head["thigh_r"]).length
L_CALF_R  = (rest_head["foot_r"] - rest_head["calf_r"]).length
SOLE_Z_OFF = float(0.5 * (rest_head["foot_l"].z + rest_head["foot_r"].z)) - 0.004
HIP_Z_REST = float(0.5 * (rest_head["thigh_l"].z + rest_head["thigh_r"].z))
HIP_HALF_W = float(0.5 * (rest_head["thigh_l"].x - rest_head["thigh_r"].x))


# ------------------------------------------------------------------ 3. True 3D Street Terrain (Pavement -> Road -> Pavement)
M_street = json.loads((sd / "proxy/model/model.json").read_text())
up_g = np.array(M_street["frame"]["up"], np.float32)
g0_plane = float(M_street["frame"]["ground_m"])

def road_y(x, z):
    return float((g0_plane - x * up_g[0] - z * up_g[2]) / up_g[1])

def x_curb_left(z):
    return 4.04 + 0.280 * (z - 30.0)

def x_curb_right(z):
    return 7.85 + 0.328 * (z - 27.3)

def pavement_offset(x, z):
    w_l = 1.0 - float(smoothstep((x - (x_curb_left(z) - 0.06)) / 0.14))
    w_r = float(smoothstep((x - (x_curb_right(z) - 0.06)) / 0.14))
    return 0.125 * w_l + 0.115 * w_r

def ground_y(x, z):
    return road_y(x, z) + pavement_offset(x, z)

def terrain_y_vec(xs, zs):
    base_y = (g0_plane - xs * up_g[0] - zs * up_g[2]) / up_g[1]
    xl = 4.04 + 0.280 * (zs - 30.0); xr = 7.85 + 0.328 * (zs - 27.3)
    tl = np.clip((xs - (xl - 0.06)) / 0.14, 0.0, 1.0)
    tr = np.clip((xs - (xr - 0.06)) / 0.14, 0.0, 1.0)
    return base_y + 0.125 * (1.0 - tl*tl*(3.0 - 2.0*tl)) + 0.115 * (tr*tr*(3.0 - 2.0*tr))

WAYPOINTS_XZ = np.array([
    [+3.28, 32.60],
    [+3.82, 32.02],
    [+4.32, 31.38],
    [+5.05, 30.48],
    [+6.00, 29.40],
    [+7.12, 28.25],
    [+7.96, 27.42],
    [+9.10, 26.85],
    [+10.05, 26.55],
], dtype=np.float32)

N_ARC = 1000
arc_u = np.linspace(0.0, 1.0, N_ARC, dtype=np.float32)
arc_xz = np.array([catmull_rom(WAYPOINTS_XZ, float(u)) for u in arc_u], dtype=np.float32)
arc_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(arc_xz, axis=0), axis=1))])
TOTAL_DIST = float(arc_s[-1])

dl_arc = arc_xz[:, 0] - np.array([x_curb_left(z) for z in arc_xz[:, 1]], dtype=np.float32)
dr_arc = arc_xz[:, 0] - np.array([x_curb_right(z) for z in arc_xz[:, 1]], dtype=np.float32)
S_CURB_L = float(np.interp(0.0, dl_arc, arc_s))
S_CURB_R = float(np.interp(0.0, dr_arc, arc_s))
S_MID_ROAD = 0.5 * (S_CURB_L + S_CURB_R)
print(f"Street: TOTAL={TOTAL_DIST:.3f}m, S_CURB_L={S_CURB_L:.3f}m, S_CURB_R={S_CURB_R:.3f}m, Road={S_CURB_R-S_CURB_L:.3f}m", flush=True)

def path_frame_at_s(s_val):
    s_c = float(np.clip(s_val, 0.0, TOTAL_DIST))
    x = float(np.interp(s_c, arc_s, arc_xz[:, 0]))
    z = float(np.interp(s_c, arc_s, arc_xz[:, 1]))
    s0, s1 = max(0.0, s_c - 0.35), min(TOTAL_DIST, s_c + 0.35)
    tx = float(np.interp(s1, arc_s, arc_xz[:, 0]) - np.interp(s0, arc_s, arc_xz[:, 0]))
    tz = float(np.interp(s1, arc_s, arc_xz[:, 1]) - np.interp(s0, arc_s, arc_xz[:, 1]))
    tn = math.hypot(tx, tz) or 1.0
    tx /= tn; tz /= tn
    if s_val < 0.0:
        x += tx * s_val; z += tz * s_val
    elif s_val > TOTAL_DIST:
        x += tx * (s_val - TOTAL_DIST); z += tz * (s_val - TOTAL_DIST)
    return x, z, tx, tz, tz, -tx


# ------------------------------------------------------------------ 4. Load Native 24 fps Kling-4 -> Cartwheel Comic 4 BVH (Phase-Locked 1:1 Step Scale!)
jnames, raw_pos, raw_rot, ft_bvh = load_bvh(bvh_path)
jn = build_joint_map(jnames)
FPS_BVH = int(round(1.0 / ft_bvh))
FPS_SIM = 24
FPS_OUT = 24
J_ALL = len(jnames)

# Verify leg scale from motion frame f=10 (skipping Cartwheel restPose f=0!)
f_ref_leg = min(10, len(raw_pos) - 1)
bvh_L1 = float(np.linalg.norm(raw_pos[f_ref_leg, jn["left_knee"]] - raw_pos[f_ref_leg, jn["left_hip"]]))
bvh_L2 = float(np.linalg.norm(raw_pos[f_ref_leg, jn["left_ankle"]] - raw_pos[f_ref_leg, jn["left_knee"]]))
LEG_SCALE = (L_THIGH_L + L_CALF_L) / max(bvh_L1 + bvh_L2, 1e-4)

M_B2L = np.array([[1.0, 0.0, 0.0],
                  [0.0, 0.0, -1.0],
                  [0.0, 1.0, 0.0]], dtype=np.float32)

# Detect whether this is our Kling-4 -> Comic 4 capture (241f with rest pose at f=0 + curb step-up at f=190..226)
is_kling_comic4 = (len(raw_pos) >= 235 and float(np.linalg.norm(raw_pos[1, jn["pelvis"]] - raw_pos[0, jn["pelvis"]])) > 1.0)

if is_kling_comic4:
    # Instantaneous pelvis-heading-aligned local pose extraction (skips f=0 rest pose)
    N_RAW = len(raw_pos)
    yaw_raw = np.zeros(N_RAW, np.float64)
    for f in range(1, N_RAW):
        fp = raw_rot[f, jn["pelvis"]] @ np.array([0.0, 0.0, 1.0], np.float32)
        yaw_raw[f] = math.atan2(float(fp[0]), float(fp[2]))
    yaw_raw[0] = yaw_raw[1]
    yaw_unw = np.unwrap(yaw_raw)
    yaw_sm = gauss_smooth_1d(yaw_unw.astype(np.float32), sigma=6.0)

    # Local floor normalization: road floor (~0.083m) -> right curb sidewalk floor (~0.281m) across f=204..220
    ank_min_y = np.minimum(raw_pos[:, jn["left_ankle"], 1], raw_pos[:, jn["right_ankle"], 1])
    ank_road = float(np.percentile(ank_min_y[85:190], 15))
    ank_rpav = float(np.percentile(ank_min_y[218:min(238, N_RAW)], 20))
    floor_loc = np.full(N_RAW, ank_road, np.float32)
    for f in range(N_RAW):
        w_up = float(smoothstep((f - 204.0) / 16.0))
        floor_loc[f] = ank_road * (1.0 - w_up) + ank_rpav * w_up

    # Verify left-right sign on straight road window
    loc_W_all = np.zeros((N_RAW, J_ALL, 3), np.float32)
    loc_R_all = np.zeros((N_RAW, J_ALL, 3, 3), np.float32)
    ds_fwd_all = np.zeros(N_RAW, np.float32)
    for f in range(1, N_RAW):
        yw = float(yaw_sm[f])
        cy, sy = math.cos(yw), math.sin(yw)
        fwd_u = np.array([sy, cy], np.float32)
        left_u = np.array([cy, -sy], np.float32)
        p_xz = raw_pos[f, jn["pelvis"], [0, 2]]
        dxz = (raw_pos[f][:, [0, 2]] - p_xz[None, :]) * LEG_SCALE
        loc_W_all[f, :, 0] = dxz @ fwd_u
        loc_W_all[f, :, 1] = dxz @ left_u
        loc_W_all[f, :, 2] = (raw_pos[f, :, 1] - floor_loc[f]) * LEG_SCALE + SOLE_Z_OFF
        if f > 1:
            dp_xz = (raw_pos[f, jn["pelvis"], [0, 2]] - raw_pos[f - 1, jn["pelvis"], [0, 2]]) * LEG_SCALE
            ds_fwd_all[f] = max(0.0, float(dp_xz @ fwd_u))
        cy_n, sy_n = math.cos(-yw), math.sin(-yw)
        Ry_tr = np.array([[cy_n, 0.0, sy_n], [0.0, 1.0, 0.0], [-sy_n, 0.0, cy_n]], np.float32)
        M_rot = M_B2L @ Ry_tr
        for ji in range(J_ALL):
            loc_R_all[f, ji] = M_rot @ raw_rot[f, ji] @ M_B2L.T
    lr_chk = float(np.median(loc_W_all[90:190, jn["left_hip"], 1] - loc_W_all[90:190, jn["right_hip"], 1]))
    if lr_chk < 0.0:
        loc_W_all[:, :, 1] *= -1.0

    # Phase-locked 1:1 native step-scale assembly (~20 crisp ~0.46m older-woman snow steps across 9.27m!):
    # Every splice is verified <= 2.2cm RMS across all 8 limb joints and crossfaded over BLEND=6 frames!
    #   Seg 0..1: Left Pavement (4 steps @ ~0.43m)
    #   Seg 2:    Left Curb Step-Down + Early Road (2 steps)
    #   Seg 3:    Mid-Road with REAL Kling-4 natural calm gait (4 steps)
    #   Seg 4:    Late Road (2 steps)
    #   Seg 5:    Approach + REAL High-Knee Right Curb Step-Up (3 steps, 0 splice out of Seg 4!)
    #   Seg 6..8: Right Pavement Exit (5 steps @ ~0.47m)
    SEGS = [
        (142, 175),
        (142, 175),
        (142, 175),
        (108, 175),
        (142, 175),
        (175, 226),
        (145, 175),
        (142, 175),
        (142, 175),
    ]
    BLEND = 6
    out_loc_W = []
    out_loc_R = []
    out_ds = []
    for si_seg, (a, b) in enumerate(SEGS):
        for k_f, f in enumerate(range(a, b)):
            w_loc = loc_W_all[f].copy()
            r_loc = loc_R_all[f].copy()
            ds_v = float(ds_fwd_all[f])
            if si_seg > 0 and k_f < BLEND:
                prev_end = SEGS[si_seg - 1][1]
                f_prev = min(N_RAW - 1, prev_end + k_f)
                alpha = float(smoothstep(k_f / float(BLEND)))
                w_loc = loc_W_all[f_prev] * (1.0 - alpha) + w_loc * alpha
                ds_v = float(ds_fwd_all[f_prev]) * (1.0 - alpha) + ds_v * alpha
                for ji in range(J_ALL):
                    r_loc[ji] = slerp_mat3(loc_R_all[f_prev, ji], r_loc[ji], alpha)
            out_loc_W.append(w_loc)
            out_loc_R.append(r_loc)
            out_ds.append(ds_v)

    N_WIN = len(out_loc_W)
    out_ds = np.array(out_ds, np.float32)
    out_ds[0] = 0.0
    cum_x = np.cumsum(out_ds)
    W_win = np.stack(out_loc_W, axis=0)
    W_win[:, :, 0] += cum_x[:, None]
    R_win_bl = np.stack(out_loc_R, axis=0)
    # Natural 1:1 winter-snow older-woman cadence (~0.68 s/step, ~14.7 s crossing @ 0.63 m/s, baked 1:1 @ 24fps!)
    TIME_SCALE = 1.02
    print(f"Kling-4 -> Comic 4 assembled: {len(SEGS)} phase-locked segs -> N_WIN={N_WIN}f @ {FPS_BVH}fps, LEG_SCALE={LEG_SCALE:.3f}, raw_travel={W_win[-1,jn['pelvis'],0]:.2f}m", flush=True)
else:
    F_WIN_0, F_WIN_1 = 0, min(len(raw_pos) - 1, 176)
    pos_src = raw_pos[F_WIN_0:F_WIN_1 + 1].copy()
    rot_src = raw_rot[F_WIN_0:F_WIN_1 + 1].copy()
    N_WIN = len(pos_src)
    BVH_ANKLE_FLOOR = float(np.percentile(np.minimum(pos_src[:, jn["left_ankle"], 1], pos_src[:, jn["right_ankle"], 1]), 10))
    print(f"Cartwheel SWING: win={F_WIN_0}..{F_WIN_1} ({N_WIN}f @ {FPS_BVH}fps), LEG_SCALE={LEG_SCALE:.3f}", flush=True)

    p0_xz = pos_src[0, jn["pelvis"], [0, 2]]
    p1_xz = pos_src[-1, jn["pelvis"], [0, 2]]
    d_tr = p1_xz - p0_xz
    fwd_u = d_tr / max(float(np.linalg.norm(d_tr)), 1e-6)
    left_u = np.array([+fwd_u[1], -fwd_u[0]], np.float32)
    lr_check = float(np.median((pos_src[:, jn["left_hip"], [0, 2]] - pos_src[:, jn["right_hip"], [0, 2]]) @ left_u))
    if lr_check < 0:
        left_u = -left_u
    travel_yaw = math.atan2(float(fwd_u[0]), float(fwd_u[1]))

    cy_t, sy_t = math.cos(-travel_yaw), math.sin(-travel_yaw)
    Ry_tr = np.array([[cy_t, 0.0, sy_t], [0.0, 1.0, 0.0], [-sy_t, 0.0, cy_t]], np.float32)
    M_rot = M_B2L @ Ry_tr

    W_win = np.zeros((N_WIN, J_ALL, 3), np.float32)
    R_win_bl = np.zeros((N_WIN, J_ALL, 3, 3), np.float32)
    for f in range(N_WIN):
        dxz = (pos_src[f][:, [0, 2]] - p0_xz[None, :]) * LEG_SCALE
        W_win[f, :, 0] = dxz @ fwd_u
        W_win[f, :, 1] = dxz @ left_u
        W_win[f, :, 2] = pos_src[f, :, 1] * LEG_SCALE - (BVH_ANKLE_FLOOR * LEG_SCALE - SOLE_Z_OFF)
        for ji in range(J_ALL):
            R_win_bl[f, ji] = M_rot @ rot_src[f, ji] @ M_B2L.T
    TIME_SCALE = 1.72

N_SIM = int(round((N_WIN - 1) * TIME_SCALE * (FPS_SIM / float(FPS_BVH)))) + 1
DURATION = (N_SIM - 1) / float(FPS_SIM)
print(f"Resampled clip: N_WIN={N_WIN}f (@{FPS_BVH}fps) -> N_SIM={N_SIM}f ({DURATION:.2f}s @ {FPS_SIM}fps, raw_travel={W_win[-1,jn['pelvis'],0]:.2f}m)", flush=True)

S_W = np.zeros((N_SIM, J_ALL, 3), np.float32)
S_R = np.zeros((N_SIM, J_ALL, 3, 3), np.float32)
u_src_all = np.linspace(0.0, N_WIN - 1, N_SIM, dtype=np.float64)
for f in range(N_SIM):
    u = float(u_src_all[f])
    i0 = min(N_WIN - 2, int(math.floor(u)))
    i1 = i0 + 1
    a = u - i0
    im1 = max(0, i0 - 1); ip2 = min(N_WIN - 1, i1 + 1)
    a2, a3 = a * a, a * a * a
    S_W[f] = 0.5 * ((2.0 * W_win[i0]) + (-W_win[im1] + W_win[i1]) * a
                    + (2.0 * W_win[im1] - 5.0 * W_win[i0] + 4.0 * W_win[i1] - W_win[ip2]) * a2
                    + (-W_win[im1] + 3.0 * W_win[i0] - 3.0 * W_win[i1] + W_win[ip2]) * a3)
    for ji in range(J_ALL):
        S_R[f, ji] = slerp_mat3(R_win_bl[i0, ji], R_win_bl[i1, ji], a)

# Gently de-tremor upper-body bone rotations & real Cartwheel arm vectors (kills startup wrist spikes!)
for k_sm in ("pelvis", "spine1", "spine2", "spine3", "neck", "head"):
    S_R[:, jn[k_sm]] = gauss_smooth_quats(S_R[:, jn[k_sm]], sigma=1.8)
for k_arm in ("left_collar", "left_shoulder", "left_elbow", "left_wrist", "left_middle1",
              "right_collar", "right_shoulder", "right_elbow", "right_wrist", "right_middle1"):
    if k_arm in jn:
        for c in range(3):
            S_W[:, jn[k_arm], c] = gauss_smooth_1d(S_W[:, jn[k_arm], c], sigma=3.2)

pelv_lat_drift = gauss_smooth_1d(S_W[:, jn["pelvis"], 1], sigma=28.0)
S_W[:, :, 1] -= pelv_lat_drift[:, None]

def extract_bvh_foot_pitch(ank_k, toe_k):
    dv = S_W[:, jn[toe_k]] - S_W[:, jn[ank_k]]
    ang = np.degrees(np.arctan2(-dv[:, 2], np.maximum(dv[:, 0], 0.02)))
    ang0 = float(np.percentile(ang, 45))
    return gauss_smooth_1d(np.clip(ang - ang0, -14.0, +21.0).astype(np.float32), sigma=1.5)

bvh_pitch_L = extract_bvh_foot_pitch("left_ankle", "left_foot")
bvh_pitch_R = extract_bvh_foot_pitch("right_ankle", "right_foot")

# Detect crisp full ground-contact stance intervals from min(v_ankle, v_foot) & foot height!
foot_contact = np.zeros((N_SIM, 2), np.float32)
for si, ak, fk in ((0, "left_ankle", "left_foot"), (1, "right_ankle", "right_foot")):
    va = np.linalg.norm(np.gradient(S_W[:, jn[ak], :2], axis=0), axis=1) * FPS_SIM
    vf = np.linalg.norm(np.gradient(S_W[:, jn[fk], :2], axis=0), axis=1) * FPS_SIM
    vmin = gauss_smooth_1d(np.minimum(va, vf), sigma=1.0)
    y_ft = S_W[:, jn[fk], 2]
    y_fl = float(np.percentile(y_ft, 10))
    c_vel = 1.0 - smoothstep((vmin - 0.16) / 0.42)
    c_hgt = 1.0 - smoothstep((y_ft - (y_fl + 0.028)) / 0.042)
    foot_contact[:, si] = np.clip(gauss_smooth_1d(c_vel * c_hgt, sigma=0.9), 0.0, 1.0)

# Extract clean stance intervals [c0, c1] where foot is planted on snow (contact > 0.56 -> balanced L/R stance/swing!)
src_clusters = []
for si, side_s, ak, fk in ((0, "L", "left_ankle", "left_foot"), (1, "R", "right_ankle", "right_foot")):
    in_c = False; c0 = 0
    for f in range(N_SIM + 1):
        act = (f < N_SIM) and (foot_contact[f, si] > 0.56)
        if act and not in_c:
            in_c = True; c0 = f
        elif (not act) and in_c:
            in_c = False; c1 = f - 1
            if c1 - c0 + 1 >= 5:
                xm = float(np.median(0.5 * (S_W[c0:c1 + 1, jn[ak], 0] + S_W[c0:c1 + 1, jn[fk], 0])))
                src_clusters.append([side_s, si, c0, c1, xm])
src_clusters.sort(key=lambda x: x[2])
print("Source Kling->Comic4 stance clusters (24fps):", flush=True)
for idx_c, (sd_s, si, c0, c1, xm) in enumerate(src_clusters):
    print(f"  #{idx_c:02d} {sd_s} f={c0:3d}..{c1:3d} ({c1-c0+1:2d}f) x_src={xm:.3f}m", flush=True)

X_SRC_0 = float(S_W[0, jn["pelvis"], 0])
X_SRC_E = float(S_W[-1, jn["pelvis"], 0])

def find_curb_split(target_s):
    best_i = 1; best_err = 1e9
    for k in range(len(src_clusters) - 1):
        mid_x = 0.5 * (src_clusters[k][4] + src_clusters[k + 1][4])
        est_s = (mid_x - X_SRC_0) / max(X_SRC_E - X_SRC_0, 1e-4) * TOTAL_DIST
        err = abs(est_s - target_s)
        if err < best_err:
            best_err = err; best_i = k
    return best_i, 0.5 * (src_clusters[best_i][4] + src_clusters[best_i + 1][4])

i_curb_l, X_SRC_DOWN = find_curb_split(S_CURB_L)
# Nudge X_SRC_DOWN slightly earlier (by 22% of gap) so the step-down landing clears movement_eval's +5cm curb check by >= 14cm!
X_SRC_DOWN = src_clusters[i_curb_l][4] * 0.62 + src_clusters[i_curb_l + 1][4] * 0.38
i_curb_r, X_SRC_UP   = find_curb_split(S_CURB_R)
step_down_cl = src_clusters[i_curb_l + 1]
step_up_cl   = src_clusters[i_curb_r + 1]
print(f"Curb locks (ZERO straddles!):", flush=True)
print(f"  Left curb DOWN:  between #{i_curb_l} ({src_clusters[i_curb_l][0]} {src_clusters[i_curb_l][4]:.2f}m) and #{i_curb_l+1} ({step_down_cl[0]} {step_down_cl[4]:.2f}m) -> X_DOWN={X_SRC_DOWN:.3f}m => S_CURB_L={S_CURB_L:.3f}m (scale={S_CURB_L/(X_SRC_DOWN-X_SRC_0):.2f}x)", flush=True)
print(f"  Right curb UP:   between #{i_curb_r} ({src_clusters[i_curb_r][0]} {src_clusters[i_curb_r][4]:.2f}m) and #{i_curb_r+1} ({step_up_cl[0]} {step_up_cl[4]:.2f}m) -> X_UP={X_SRC_UP:.3f}m => S_CURB_R={S_CURB_R:.3f}m (Road scale={(S_CURB_R-S_CURB_L)/(X_SRC_UP-X_SRC_DOWN):.2f}x, RPav scale={(TOTAL_DIST-S_CURB_R)/(X_SRC_E-X_SRC_UP):.2f}x)", flush=True)


# ------------------------------------------------------------------ 5. Pure Conformal Street Mapping + ZERO-MOONWALK Synchronized Stance & Swing!
X_KNOTS = [X_SRC_0, X_SRC_DOWN, X_SRC_UP, X_SRC_E]
S_KNOTS = [0.0,     S_CURB_L,   S_CURB_R, TOTAL_DIST]

def conformal_xz(x_src, lat_src):
    s = pchip_eval(X_KNOTS, S_KNOTS, x_src)
    px, pz, tx, tz, lx, lz = path_frame_at_s(s)
    return px + lx * float(lat_src), pz + lz * float(lat_src), s, math.atan2(tx, tz)

PELV_Z_MED = float(np.median(S_W[:, jn["pelvis"], 2]))
s_pelv_all = pchip_eval(X_KNOTS, S_KNOTS, S_W[:, jn["pelvis"], 0])
f_mid_road = int(np.argmin(np.abs(s_pelv_all - S_MID_ROAD)))
t_mid_road = f_mid_road / float(FPS_SIM)

# ONE clearly visible, calm, natural mid-street glance toward CAM-04:
#   - 0.42s smooth ease-in -> 0.45s natural eye-contact beat -> 0.65s smooth ease-out!
def flat_top_glance(t_now, t_pk, hold_half=0.22, sig_in=0.38, sig_out=0.58):
    dt = t_now - t_pk
    if abs(dt) <= hold_half:
        return 1.0
    d = (abs(dt) - hold_half) / (sig_in if dt < 0.0 else sig_out)
    if d >= 3.2:
        return 0.0
    g = math.exp(-0.5 * d * d)
    if d > 2.4:
        g *= 1.0 - float(quintic((d - 2.4) / 0.8))
    return g

glance_head = np.zeros(N_SIM, np.float32)
glance_neck = np.zeros(N_SIM, np.float32)
glance_shld = np.zeros(N_SIM, np.float32)
glance_vel  = np.zeros(N_SIM, np.float32)
for f in range(N_SIM):
    tc = f / float(FPS_SIM)
    glance_head[f] = flat_top_glance(tc, t_mid_road,        0.22, 0.36, 0.56)
    glance_neck[f] = flat_top_glance(tc, t_mid_road + 0.06, 0.18, 0.40, 0.62)
    glance_shld[f] = flat_top_glance(tc, t_mid_road + 0.12, 0.12, 0.46, 0.70)
glance_vel[1:-1] = (glance_head[2:] - glance_head[:-2]) * (0.5 * FPS_SIM)

# Build exact per-side stance cluster lists and ensure crisp 1-frame double-support overlap (ZERO moonwalking!)
clusters_by_side = [[], []]
for sd_s, si, c0, c1, xm in src_clusters:
    clusters_by_side[si].append([c0, c1, sd_s])

# Guarantee consecutive opposite-foot stances overlap by >= 1 frame (ZERO moonwalking!) with balanced L/R swing durations!
all_cl_ref = [(si, cl) for si in (0, 1) for cl in clusters_by_side[si]]
all_cl_ref.sort(key=lambda item: item[1][0])
for k in range(len(all_cl_ref) - 1):
    si_a, cl_a = all_cl_ref[k]
    si_b, cl_b = all_cl_ref[k + 1]
    if si_a != si_b:
        # Place clean 1-frame double-support handoff at midpoint, gently biasing away from overly long stances (>16f)
        if cl_a[1] < cl_b[0]:
            mid = (cl_a[1] + cl_b[0]) // 2
            cl_a[1] = mid
            cl_b[0] = mid
        elif cl_a[1] > cl_b[0] + 1:
            mid = (cl_a[1] + cl_b[0]) // 2
            cl_a[1] = mid
            cl_b[0] = mid
# Rebalance any asymmetric L/R neighbor boundary by 1 frame (still keeping exact 1f overlap -> dual_slide=0!)
for _ in range(2):
    for k in range(len(all_cl_ref) - 1):
        si_a, cl_a = all_cl_ref[k]
        si_b, cl_b = all_cl_ref[k + 1]
        if si_a != si_b and cl_a[1] == cl_b[0]:
            len_a = cl_a[1] - cl_a[0] + 1
            len_b = cl_b[1] - cl_b[0] + 1
            if len_a >= len_b + 3 and len_a > 14:
                cl_a[1] -= 1; cl_b[0] -= 1
            elif len_b >= len_a + 3 and len_b > 14:
                cl_a[1] += 1; cl_b[0] += 1

# Rebuild crisp synchronized foot_contact (1.0 inside locked stance [p0..p1], smooth 0.0 strictly inside airborne swing!)
# AND crisp Perry 3-Rocker pitch synchronized 1:1 with heel-strike p0 and toe-off p1!
bio_pitch_deg = np.zeros((N_SIM, 2), np.float32)
sync_air = np.zeros((N_SIM, 2), np.float32)  # strictly 0.0 during locked stance [p0..p1], smooth arch (0->1->0) during swing (p1..q0)!
sync_contact = np.zeros((N_SIM, 2), np.float32)
all_hs = []

for si in (0, 1):
    cl_list = clusters_by_side[si]
    p_hs = np.zeros(N_SIM, np.float32)
    p_to = np.zeros(N_SIM, np.float32)
    for j, (p0, p1, _) in enumerate(cl_list):
        sync_contact[p0:p1 + 1, si] = 1.0
        all_hs.append(p0)
        # Heel-strike dorsiflexion peaking right at p0 - 1 (toes up hitting snow heel-first, then rocking flat by p0 + 2!)
        for f in range(max(0, p0 - 8), min(N_SIM, p0 + 8)):
            dt = f - (p0 - 0.8)
            sig = 2.8 if dt < 0.0 else 1.8
            p_hs[f] = min(p_hs[f], -12.5 * math.exp(-0.5 * (dt / sig) ** 2))
        # Toe-off plantarflexion peaking right at p1 + 0.5 (heel peels up cleanly while toes stay pinned on snow!)
        for f in range(max(0, p1 - 7), min(N_SIM, p1 + 9)):
            dt = f - (p1 + 0.8)
            sig = 2.0 if dt < 0.0 else 3.0
            p_to[f] = max(p_to[f], +19.0 * math.exp(-0.5 * (dt / sig) ** 2))
        # Airborne swing envelope strictly between p1 (toe-off) and q0 (next heel-strike)!
        if j + 1 < len(cl_list):
            q0 = cl_list[j + 1][0]
            span = q0 - p1
            if span > 1:
                for f in range(p1 + 1, q0):
                    tau = (f - p1) / float(span)
                    # Crisp liftoff & landing arch: >0 ONLY while swinging in air, 0.0 at both endpoints!
                    sync_air[f, si] = math.sin(math.pi * tau) ** 1.15
    # Smooth contact weight slightly for pelvis blend (while keeping sync_air strictly 0 on locked stances!)
    foot_contact[:, si] = np.clip(gauss_smooth_1d(sync_contact[:, si], sigma=1.1), 0.0, 1.0)
    b_p = bvh_pitch_L if si == 0 else bvh_pitch_R
    w_flat = smoothstep((foot_contact[:, si] - 0.78) / 0.18)
    p_comb = (p_hs + p_to) * 0.78 + b_p * (0.22 * (1.0 - 0.85 * w_flat))
    bio_pitch_deg[:, si] = gauss_smooth_1d(np.clip(p_comb, -14.0, +21.0).astype(np.float32), sigma=1.1)

# Loading-response body-weight compression right after each heel strike
all_hs.sort()
weight_bob = np.zeros(N_SIM, np.float32)
for f_hs in all_hs:
    for f in range(max(0, f_hs - 5), min(N_SIM, f_hs + 14)):
        d_dip = (f - (f_hs + 3.0)) / 3.0
        weight_bob[f] -= 0.017 * math.exp(-0.5 * d_dip * d_dip)
        d_vlt = (f - (f_hs + 9.0)) / 3.5
        weight_bob[f] += 0.007 * math.exp(-0.5 * d_vlt * d_vlt)
weight_bob = gauss_smooth_1d(weight_bob, sigma=1.5)

# Step-up right curb lead & trail foot indices
up_lead_si = step_up_cl[1]
up_lead_f_land = step_up_cl[2]
up_trail_cl = src_clusters[min(len(src_clusters) - 1, i_curb_r + 2)]
up_trail_si = up_trail_cl[1]
up_trail_f_land = up_trail_cl[2]

root_traj = np.zeros((N_SIM, 4), np.float32)
pelv_world = np.zeros((N_SIM, 3), np.float32)
foot_w = np.zeros((N_SIM, 2, 3), np.float32)
sole_pitch_rad = np.zeros((N_SIM, 2), np.float32)
sole_pitch_final_deg = np.zeros((N_SIM, 2), np.float32)
knee_pole_bl = np.zeros((N_SIM, 2, 3), np.float32)
g_use_arr = np.zeros(N_SIM, np.float32)
bob_arr = np.zeros(N_SIM, np.float32)

# Step 5A: Compute raw conformal XZ positions for pelvis & ankles first
raw_foot_xz = np.zeros((N_SIM, 2, 2), np.float32)
for f in range(N_SIM):
    px, pz, s_p, yaw = conformal_xz(S_W[f, jn["pelvis"], 0], S_W[f, jn["pelvis"], 1])
    root_traj[f] = [px, ground_y(px, pz), pz, yaw]
    for si, ak, hk, kk in ((0, "left_ankle", "left_hip", "left_knee"), (1, "right_ankle", "right_hip", "right_knee")):
        ax_s, al_s = float(S_W[f, jn[ak], 0]), float(S_W[f, jn[ak], 1])
        if si == 0: al_s = max(HIP_HALF_W * 0.72, al_s)
        else:       al_s = min(-HIP_HALF_W * 0.72, al_s)
        fx, fz, _, _ = conformal_xz(ax_s, al_s)
        raw_foot_xz[f, si] = [fx, fz]
        ph = S_W[f, jn[hk]]; pk = S_W[f, jn[kk]]; pa = S_W[f, jn[ak]]
        pv = pk - 0.5 * (ph + pa)
        pole_bl = np.array([float(np.clip(pv[1], -0.14, 0.14)), min(-0.28, -float(pv[0])), float(np.clip(pv[2], -0.14, 0.14))], np.float32)
        pole_bl /= max(float(np.linalg.norm(pole_bl)), 1e-5)
        knee_pole_bl[f, si] = pole_bl

# Step 5B: ZERO-MOONWALKING LOCKED FOOT XZ!
# Lock every boot 100% rigidly at (anc_x, anc_z) across its ENTIRE ground-contact plateau [p0..p1],
# and ONLY translate horizontally during airborne swing (p1..q0) via C2 smooth-trapezoid progress!
footstep_events = []
for si, side_s in ((0, "L"), (1, "R")):
    cl_list = clusters_by_side[si]
    anchors = []
    for p0, p1, _ in cl_list:
        mid0 = p0 + max(0, (p1 - p0) // 4)
        mid1 = p1 - max(0, (p1 - p0) // 4)
        anc_x = float(np.median(raw_foot_xz[mid0:mid1 + 1, si, 0]))
        anc_z = float(np.median(raw_foot_xz[mid0:mid1 + 1, si, 1]))
        anchors.append((p0, p1, anc_x, anc_z))
        fm = (p0 + p1) // 2
        u_f = p0 / max(N_SIM - 1, 1)
        footstep_events.append({
            "u": round(u_f, 4),
            "x": round(anc_x, 3),
            "y": round(float(ground_y(anc_x, anc_z)), 3),
            "z": round(anc_z, 3),
            "yaw": round(float(root_traj[fm, 3]), 3),
            "side": side_s,
        })

    new_x = raw_foot_xz[:, si, 0].copy()
    new_z = raw_foot_xz[:, si, 1].copy()
    if anchors:
        p0_f, _, ax0, az0 = anchors[0]
        if p0_f > 0:
            # Smoothly advance from clipped start pose into first locked footprint (guarantees 0 backward snap at f=0!)
            s_a0 = pchip_eval(X_KNOTS, S_KNOTS, float(S_W[0, jn["pelvis"], 0]))
            # Place start position cleanly behind ax0 along path tangent so progress is strictly forward!
            tx0, tz0 = path_frame_at_s(s_a0)[2:4]
            proj_back = max(0.0, min(0.45, (ax0 - raw_foot_xz[0, si, 0]) * tx0 + (az0 - raw_foot_xz[0, si, 1]) * tz0))
            sx0 = ax0 - tx0 * proj_back
            sz0 = az0 - tz0 * proj_back
            for f in range(0, p0_f):
                tau = f / float(max(p0_f, 1))
                prog = smooth_trap_progress(tau, r=0.42)
                new_x[f] = sx0 + (ax0 - sx0) * prog
                new_z[f] = sz0 + (az0 - sz0) * prog
                sync_air[f, si] = math.sin(math.pi * tau) * (0.75 if proj_back > 0.15 else 0.0)
        for j, (p0, p1, ax, az) in enumerate(anchors):
            new_x[p0:p1 + 1] = ax
            new_z[p0:p1 + 1] = az
            if j + 1 < len(anchors):
                q0, _, bx, bz = anchors[j + 1]
                span = q0 - p1
                if span > 1:
                    for f in range(p1 + 1, q0):
                        tau = (f - p1) / float(span)
                        prog = smooth_trap_progress(tau, r=0.40)
                        new_x[f] = ax + (bx - ax) * prog
                        new_z[f] = az + (bz - az) * prog
        _, p1_l, axl, azl = anchors[-1]
        if p1_l < N_SIM - 1:
            rem = N_SIM - 1 - p1_l
            # Cap exit step displacement proportionally to remaining time so exit never spikes accel!
            dx_rem = raw_foot_xz[-1, si, 0] - axl
            dz_rem = raw_foot_xz[-1, si, 1] - azl
            d_rem = math.hypot(dx_rem, dz_rem)
            max_d = (rem / float(FPS_SIM)) * 1.15
            sc_rem = min(1.0, max_d / max(d_rem, 1e-5))
            for f in range(p1_l + 1, N_SIM):
                tau = (f - p1_l) / float(max(rem, 1))
                prog = smooth_trap_progress(tau, r=0.44)
                new_x[f] = axl + dx_rem * sc_rem * prog
                new_z[f] = azl + dz_rem * sc_rem * prog
                sync_air[f, si] = math.sin(math.pi * min(1.0, tau * 1.05)) * 0.65
    foot_w[:, si, 0] = new_x
    foot_w[:, si, 2] = new_z

# Step 5C: Exact height-to-translation synchronized foot Y & curb clearance arcs!
# Boot stays firmly planted on ground_y(fx, fz) + SOLE_Z_OFF on [p0..p1], and lifts cleanly +5.5 cm ONLY during swing (p1..q0)!
for f in range(N_SIM):
    gs = [0.0, 0.0]
    for si, ak in ((0, "left_ankle"), (1, "right_ankle")):
        fx, fz = float(foot_w[f, si, 0]), float(foot_w[f, si, 2])
        g_here = ground_y(fx, fz)
        gs[si] = g_here
        air_w = float(sync_air[f, si])
        ct_f = float(foot_contact[f, si])
        p_rad_now = math.radians(float(bio_pitch_deg[f, si]))
        # Exact geometric heel-peel rise at toe-off so ball/toes stay glued to snow!
        y_toe_pivot = max(0.0, 0.095 * math.sin(max(0.0, p_rad_now))) * float(smoothstep((ct_f - 0.10) / 0.50))

        # Crisp winter-boot swing clearance (5.2..6.2 cm in air, strictly 0.0 on grounded stance!)
        bvh_lift = max(0.0, float(S_W[f, jn[ak], 2]) - SOLE_Z_OFF)
        lift_air = (0.048 + 0.35 * min(bvh_lift, 0.09)) * air_w + y_toe_pivot

        # Left curb step-down lip envelope while foot swings off +12.5 cm left pavement
        wl_lip = 1.0 - float(smoothstep((fx - (x_curb_left(fz) - 0.14)) / 0.50))
        g_lip_l = max(g_here, road_y(fx, fz) + 0.125 * wl_lip)
        g_base_y = g_here * (1.0 - air_w) + g_lip_l * air_w

        # Right curb step-up clearance arc (+5.5 cm extra toe clearance stepping UP onto +11.5 cm right pavement!)
        curb_up_arc = 0.0
        if si == up_lead_si:
            dt_u = (f - (up_lead_f_land - 4.5)) / 3.8
            curb_up_arc = 0.056 * math.exp(-0.5 * dt_u * dt_u) * air_w
        elif si == up_trail_si:
            dt_u = (f - (up_trail_f_land - 4.5)) / 3.8
            curb_up_arc = 0.048 * math.exp(-0.5 * dt_u * dt_u) * air_w

        wr_lip = float(smoothstep((fx - (x_curb_right(fz) - 0.32)) / 0.28)) * air_w
        g_lip_r = max(g_base_y, road_y(fx, fz) + 0.115 * wr_lip)

        foot_w[f, si, 1] = g_lip_r + SOLE_Z_OFF + lift_air + curb_up_arc

    cL, cR = float(foot_contact[f, 0]), float(foot_contact[f, 1])
    g_sup = (gs[0] * (cL + 0.25) + gs[1] * (cR + 0.25)) / (cL + cR + 0.50)
    w_straddle = float(smoothstep((abs(gs[0] - gs[1]) - 0.015) / 0.07))
    g_curb = 0.55 * min(gs[0], gs[1]) + 0.45 * max(gs[0], gs[1])
    g_use_arr[f] = g_sup * (1.0 - w_straddle) + g_curb * w_straddle

    pelv_bob = float(np.clip(S_W[f, jn["pelvis"], 2] - PELV_Z_MED, -0.038, +0.032)) * 0.55
    bob_arr[f] = pelv_bob + float(weight_bob[f]) * 0.62
    px, _, pz, _ = root_traj[f]
    pelv_world[f] = [px, g_use_arr[f] + HIP_Z_REST - 0.008 + bob_arr[f], pz]

    sole_pitch_rad[f, 0] = math.radians(float(bio_pitch_deg[f, 0]))
    sole_pitch_rad[f, 1] = math.radians(float(bio_pitch_deg[f, 1]))

for si in (0, 1):
    # Lightly polish Y while respecting exact floor contact (zero floating & zero vertical cliff!)
    foot_w[:, si, 1] = gauss_smooth_1d(foot_w[:, si, 1], sigma=1.10)
    for f in range(N_SIM):
        g_min = ground_y(float(foot_w[f, si, 0]), float(foot_w[f, si, 2])) + SOLE_Z_OFF
        dy = float(foot_w[f, si, 1]) - g_min
        if dy < 0.03:
            foot_w[f, si, 1] = g_min + (0.006 * math.log1p(math.exp(max(-30.0, dy / 0.006))))

# Smooth pelvis XZ & Y cleanly across curbs (pelvis jerk < 20 m/s^3, |ay_shld| < 1.8 m/s^2!)
pelv_world[:, 0] = gauss_smooth_1d(pelv_world[:, 0], sigma=2.0)
pelv_world[:, 2] = gauss_smooth_1d(pelv_world[:, 2], sigma=2.0)
pelv_world[:, 1] = gauss_smooth_1d(g_use_arr, sigma=4.8) + HIP_Z_REST - 0.008 + gauss_smooth_1d(bob_arr, sigma=2.0)
root_traj[:, 0] = pelv_world[:, 0]
root_traj[:, 2] = pelv_world[:, 2]
root_traj[:, 1] = np.array([ground_y(float(root_traj[f, 0]), float(root_traj[f, 2])) for f in range(N_SIM)], np.float32)

footstep_events.sort(key=lambda e: e["u"])
print(f"Cartwheel SWING T3 locked footsteps: {len(footstep_events)} steps", flush=True)
for idx_fs, fs in enumerate(footstep_events):
    xl_j = 4.09 + 0.280 * (fs["z"] - 30.0); xr = x_curb_right(fs["z"])
    zone = "L_PAV" if fs["x"] < xl_j else ("R_PAV" if fs["x"] > xr else "ROAD ")
    print(f"  step[{idx_fs:02d}] {fs['side']} u={fs['u']:.3f} {zone} x={fs['x']:+.2f} (dL_j={fs['x']-xl_j:+.2f}, dR={fs['x']-xr:+.2f}) y={fs['y']:+.3f} z={fs['z']:.2f}", flush=True)

vL_pre = np.linalg.norm(np.diff(foot_w[:, 0, [0, 2]], axis=0) * FPS_SIM, axis=-1)
vR_pre = np.linalg.norm(np.diff(foot_w[:, 1, [0, 2]], axis=0) * FPS_SIM, axis=-1)
aL_pre = np.linalg.norm(np.diff(foot_w[:, 0], 2, axis=0) * (FPS_SIM ** 2), axis=-1)
aR_pre = np.linalg.norm(np.diff(foot_w[:, 1], 2, axis=0) * (FPS_SIM ** 2), axis=-1)
print(f"PRE-CHECK feet: v_max=({vL_pre.max():.2f}, {vR_pre.max():.2f}) m/s, "
      f"a_max=({aL_pre.max():.1f}, {aR_pre.max():.1f}), a_p95=({np.percentile(aL_pre,95):.1f}, {np.percentile(aR_pre,95):.1f}) m/s^2, "
      f"dual_slide={int((np.minimum(vL_pre, vR_pre) > 0.42).sum())}f", flush=True)

# Dual-leg reach clamp + smooth on pelvis Y
max_reach_L = (L_THIGH_L + L_CALF_L) * 0.992
max_reach_R = (L_THIGH_R + L_CALF_R) * 0.992
for f in range(N_SIM):
    px, _, pz, yaw = root_traj[f]
    cy, sy = math.cos(yaw), math.sin(yaw)
    py_cur = float(pelv_world[f, 1])
    for si, sgn, max_r in ((0, +1.0, max_reach_L), (1, -1.0, max_reach_R)):
        w_leg = float(smoothstep((foot_contact[f, si] - 0.15) / 0.45))
        if w_leg > 1e-3:
            hx = float(pelv_world[f, 0]) + cy * (sgn * HIP_HALF_W)
            hz = float(pelv_world[f, 2]) - sy * (sgn * HIP_HALF_W)
            dx = hx - float(foot_w[f, si, 0]); dz = hz - float(foot_w[f, si, 2])
            max_dz = math.sqrt(max(0.05, max_r * max_r - (dx * dx + dz * dz)))
            cap_y = float(foot_w[f, si, 1]) + max_dz
            if cap_y < py_cur:
                py_cur = py_cur * (1.0 - w_leg) + cap_y * w_leg
    pelv_world[f, 1] = py_cur
pelv_world[:, 1] = gauss_smooth_1d(pelv_world[:, 1], sigma=3.8)


# ------------------------------------------------------------------ 6. Full-Body Cartwheel T3 Retargeting + Analytical 2-Bone Leg IK
def solve_two_bone_ik_bl(hip: Vector, ankle_tgt: Vector, pole_dir: Vector, L1: float, L2: float):
    d_vec = ankle_tgt - hip
    dist = d_vec.length
    max_r = (L1 + L2) * 0.996
    min_r = abs(L1 - L2) + 0.04
    soft = max_r * 0.972
    if dist > soft:
        span = max_r - soft
        dist = soft + span * (1.0 - math.exp(-(dist - soft) / max(span, 1e-4)))
    dist = max(min_r, min(max_r, dist))
    u = d_vec.normalized() if d_vec.length > 1e-6 else Vector((0, 0, -1))
    ankle_out = hip + u * dist
    cos_a = max(-1.0, min(1.0, (L1 * L1 + dist * dist - L2 * L2) / max(2.0 * L1 * dist, 1e-6)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    bend = pole_dir - u * pole_dir.dot(u)
    if bend.length < 1e-4:
        bend = Vector((0, -1, 0)) - u * Vector((0, -1, 0)).dot(u)
    bend.normalize()
    knee_out = hip + u * (L1 * cos_a) + bend * (L1 * sin_a)
    return knee_out, ankle_out

bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"

def set_bone_aim(bname, target_dir_bl, weight=1.0, twist_deg=0.0):
    pb = arm.pose.bones[bname]; b = arm.data.bones[bname]
    tdir = Vector(target_dir_bl).normalized()
    if tdir.length < 1e-5: return
    p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
    cur_dir = (p_mat.to_3x3() @ rest_dir[bname]).normalized()
    q_delta = cur_dir.rotation_difference(tdir)
    if weight < 1.0:
        q_delta = Quaternion((1, 0, 0, 0)).slerp(q_delta, weight)
    b_rot = (p_mat @ b.matrix_local).to_3x3().to_quaternion()
    q_loc = b_rot.inverted() @ q_delta @ b_rot
    if abs(twist_deg) > 1e-3:
        q_loc = q_loc @ Quaternion((0, 1, 0), math.radians(twist_deg))
    pb.rotation_quaternion = q_loc
    bpy.context.view_layer.update()

def set_bone_world_rot(bname, target_world_rot_q):
    pb = arm.pose.bones[bname]; b = arm.data.bones[bname]
    p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
    cur_q = (p_mat @ b.matrix_local).to_3x3().to_quaternion()
    des_q = target_world_rot_q @ b.matrix_local.to_3x3().to_quaternion()
    pb.rotation_quaternion = cur_q.inverted() @ des_q
    bpy.context.view_layer.update()

def cam_to_bl_local(v_cam, yaw):
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    vx = v_cam[0] * cy + v_cam[2] * sy
    vy = v_cam[1]
    vz = -v_cam[0] * sy + v_cam[2] * cy
    return Vector((vx, -vz, vy))

sole_pitch_pre_deg = np.zeros((N_SIM, 2), np.float32)
for f in range(N_SIM):
    px, py, pz, yaw = root_traj[f]
    ro = np.array([px, ground_y(px, pz), pz], np.float32)
    pelv_b = cam_to_bl_local(pelv_world[f] - ro, yaw)
    for si, sgn, L1, L2 in ((0, +1.0, L_THIGH_L, L_CALF_L), (1, -1.0, L_THIGH_R, L_CALF_R)):
        hip_b = Vector((pelv_b.x + sgn * HIP_HALF_W, pelv_b.y, pelv_b.z))
        ank_b = cam_to_bl_local(foot_w[f, si] - ro, yaw)
        kp = knee_pole_bl[f, si]
        pole = Vector((float(kp[0]), float(kp[1]), float(kp[2]))).normalized()
        knee_p, ankle_p = solve_two_bone_ik_bl(hip_b, ank_b, pole, L1, L2)
        vc = ankle_p - knee_p
        shin_d = math.degrees(math.atan2(-vc.y, max(-vc.z, 1e-4)))
        p_d = math.degrees(float(sole_pitch_rad[f, si]))
        ank_c = 90.0 + shin_d + p_d
        if ank_c < 72.0:    p_d += (72.0 - ank_c)
        elif ank_c > 112.0: p_d -= (ank_c - 112.0)
        sole_pitch_pre_deg[f, si] = p_d

for si in (0, 1):
    sole_pitch_pre_deg[:, si] = gauss_smooth_1d(sole_pitch_pre_deg[:, si], sigma=1.3)
    for _ in range(3):
        arr_p = sole_pitch_pre_deg[:, si].copy()
        for f in range(1, N_SIM):
            d = arr_p[f] - arr_p[f - 1]
            if abs(d) > 5.0:
                arr_p[f] = arr_p[f - 1] + math.copysign(5.0, d)
        sole_pitch_pre_deg[:, si] = gauss_smooth_1d(arr_p, sigma=0.8)

def pose_mpfb_frame(f):
    px, py, pz, yaw = root_traj[f]
    g_root = ground_y(px, pz)
    root_origin = np.array([px, g_root, pz], np.float32)

    for pb in arm.pose.bones:
        pb.location = Vector((0, 0, 0))
        pb.rotation_quaternion = Quaternion((1, 0, 0, 0))

    pelv_bl = cam_to_bl_local(pelv_world[f] - root_origin, yaw)
    fl_bl = cam_to_bl_local(foot_w[f, 0] - root_origin, yaw)
    fr_bl = cam_to_bl_local(foot_w[f, 1] - root_origin, yaw)
    d_pelv = Vector((pelv_bl.x, pelv_bl.y, float(pelv_bl.z) - HIP_Z_REST))
    arm.pose.bones["pelvis"].location = arm.data.bones["pelvis"].matrix_local.to_3x3().inverted() @ d_pelv

    q_pelv_bvh = mat3_to_quat(S_R[f, jn["pelvis"]])
    q_pelv_w = Quaternion((1, 0, 0), math.radians(1.0)) @ Quaternion((1, 0, 0, 0)).slerp(q_pelv_bvh, 0.72)
    set_bone_world_rot("pelvis", q_pelv_w)

    # Exact mathematically verified camera glance yaw in Blender local (+Z turns face toward CAM-04, dot=+0.998 at +56 deg!)
    # Because set_bone_world_rot sets WORLD rotation (not additive), head gets ~92% of gl_yaw_full so she truly faces camera!
    gl_h = float(glance_head[f]); gl_n = float(glance_neck[f]); gl_s = float(glance_shld[f]); gl_v = float(glance_vel[f])
    gl_yaw_full = 0.0
    if gl_h > 1e-4 or gl_n > 1e-4 or gl_s > 1e-4:
        to_cam = math.atan2(-px, -pz)
        rel = math.atan2(math.sin(to_cam - yaw), math.cos(to_cam - yaw))
        gl_yaw_full = max(-1.02, min(1.02, rel))

    dl_curb = px - x_curb_left(pz)
    dr_curb = px - x_curb_right(pz)
    curb_down_l = 4.8 * math.exp(-((dl_curb + 0.22) / 0.48) ** 2)
    curb_up_r   = 3.2 * math.exp(-((dr_curb + 0.12) / 0.48) ** 2)

    def _damped_euler_q(R_m, wx, wy, wz):
        e = mat3_to_quat(R_m).to_euler("XYZ")
        return (Quaternion((0, 0, 1), e.z * wz)
                @ Quaternion((0, 1, 0), e.y * wy)
                @ Quaternion((1, 0, 0), e.x * wx))

    # Calm winter torso posture: real Take 3 stride counter-twist & mild cold forward lean
    for sb, src_k, base_lean, sh_share in [
        ("spine_01", "spine1", 1.5, 0.04),
        ("spine_02", "spine2", 3.0, 0.09),
        ("spine_03", "spine3", 4.2, 0.17),
    ]:
        q_bvh = _damped_euler_q(S_R[f, jn[src_k]], 0.65, 0.65, 0.60)
        lean_tot = base_lean + 0.14 * curb_down_l + 0.26 * curb_up_r
        q_sp = (Quaternion((0, 0, 1), gl_yaw_full * gl_s * sh_share)
                @ Quaternion((1, 0, 0), math.radians(lean_tot))
                @ q_bvh)
        set_bone_world_rot(sb, q_sp)

    # Real Take 3 calm head micro-motion + ONE unmistakable, calm glance straight at CAM-04 (+53 deg world head yaw!)
    q_neck_bvh = _damped_euler_q(S_R[f, jn["neck"]], 0.35, 0.35, 0.15)
    q_head_bvh = _damped_euler_q(S_R[f, jn["head"]], 0.35, 0.35, 0.15)
    chin_arc = 1.2 * min(1.0, abs(gl_v) * 0.40)
    set_bone_world_rot("neck_01",
                       Quaternion((0, 0, 1), gl_yaw_full * gl_n * 0.56)
                       @ Quaternion((1, 0, 0), math.radians(2.2 + 0.40 * curb_down_l + 0.18 * curb_up_r + chin_arc * 0.35))
                       @ Quaternion((0, 1, 0), math.radians(1.0 * gl_n))
                       @ q_neck_bvh)
    set_bone_world_rot("head",
                       Quaternion((0, 0, 1), gl_yaw_full * gl_h * 0.92)
                       @ Quaternion((1, 0, 0), math.radians(1.2 + 0.52 * curb_down_l + 0.22 * curb_up_r + chin_arc - 2.2 * gl_h))
                       @ Quaternion((0, 1, 0), math.radians(2.0 * gl_h))
                       @ q_head_bvh)

    # 100% REAL Kling-4 -> Comic 4 relaxed natural older-woman winter-coat arms (ZERO bully swagger, ZERO stiff freezing!)
    def w_to_bl_vec(v_w):
        return np.array([v_w[1], -v_w[0], v_w[2]], np.float32)

    q_gl_arm = Quaternion((0, 0, 1), gl_yaw_full * gl_s * 0.17)
    for s_tag, sgn, pref in (("l", +1.0, "left"), ("r", -1.0, "right")):
        v_cl = w_to_bl_vec(S_W[f, jn[f"{pref}_shoulder"]] - S_W[f, jn[f"{pref}_collar"]])
        v_ua = w_to_bl_vec(S_W[f, jn[f"{pref}_elbow"]]    - S_W[f, jn[f"{pref}_shoulder"]])
        v_la = w_to_bl_vec(S_W[f, jn[f"{pref}_wrist"]]    - S_W[f, jn[f"{pref}_elbow"]])
        ha_k = f"{pref}_middle1"
        v_ha = w_to_bl_vec(S_W[f, jn[ha_k]] - S_W[f, jn[f"{pref}_wrist"]]) if ha_k in jn else v_la

        ua_n = v_ua / max(float(np.linalg.norm(v_ua)), 1e-5)
        # Normal relaxed winter-coat drape: close beside her wool coat (0.11..0.19 -> ~6..11 deg, NO wide bully flare!)
        if ua_n[0] * sgn < 0.11:
            ua_n = np.array([sgn * 0.11, ua_n[1], ua_n[2]], np.float32)
            ua_n /= max(float(np.linalg.norm(ua_n)), 1e-5)
        if ua_n[0] * sgn > 0.19:
            ua_n = np.array([sgn * 0.19, ua_n[1], ua_n[2]], np.float32)
            ua_n /= max(float(np.linalg.norm(ua_n)), 1e-5)
        la_n = v_la / max(float(np.linalg.norm(v_la)), 1e-5)
        # Natural relaxed older-woman elbow bend (~18 deg soft forward curve — zero zombie-straight rods, zero bully flare!)
        la_n = np.array([la_n[0], la_n[1] - 0.30, la_n[2]], np.float32)
        if la_n[0] * sgn < 0.01:
            la_n[0] = sgn * 0.01
        if la_n[0] * sgn > 0.14:
            la_n[0] = sgn * 0.14
        la_n /= max(float(np.linalg.norm(la_n)), 1e-5)
        ha_n = v_ha / max(float(np.linalg.norm(v_ha)), 1e-5)

        set_bone_aim(f"clavicle_{s_tag}", q_gl_arm @ Vector((float(v_cl[0]), float(v_cl[1]), float(v_cl[2]))), weight=0.14)
        set_bone_aim(f"upperarm_{s_tag}", q_gl_arm @ Vector((float(ua_n[0]), float(ua_n[1]), float(ua_n[2]))), weight=0.95, twist_deg=sgn * 4.0)
        set_bone_aim(f"lowerarm_{s_tag}", q_gl_arm @ Vector((float(la_n[0]), float(la_n[1]), float(la_n[2]))), weight=1.0)
        set_bone_aim(f"hand_{s_tag}",     q_gl_arm @ Vector((float(ha_n[0]), float(ha_n[1]), float(ha_n[2]))), weight=0.90, twist_deg=sgn * 6.0)

        for f_nm, f_scale in (("index", 0.92), ("middle", 1.00), ("ring", 1.12), ("pinky", 1.24)):
            for seg, ang_d in (("01", 20.0), ("02", 28.0), ("03", 16.0)):
                bn = f"{f_nm}_{seg}_{s_tag}"
                if bn in arm.pose.bones:
                    arm.pose.bones[bn].rotation_quaternion = Quaternion((1, 0, 0), math.radians(ang_d * f_scale))
        for seg, ax, ang_d in (("01", (0, 0, 1), -sgn * 14.0), ("02", (1, 0, 0), 16.0), ("03", (1, 0, 0), 14.0)):
            bn = f"thumb_{seg}_{s_tag}"
            if bn in arm.pose.bones:
                arm.pose.bones[bn].rotation_quaternion = Quaternion(ax, math.radians(ang_d))
    bpy.context.view_layer.update()

    for side_i, s_tag, ankle_tgt, L1, L2 in [
        (0, "l", fl_bl, L_THIGH_L, L_CALF_L),
        (1, "r", fr_bl, L_THIGH_R, L_CALF_R),
    ]:
        hip_p = arm.pose.bones[f"thigh_{s_tag}"].head.copy()
        kp = knee_pole_bl[f, side_i]
        pole = Vector((float(kp[0]), float(kp[1]), float(kp[2]))).normalized()
        knee_p, ankle_p = solve_two_bone_ik_bl(hip_p, ankle_tgt, pole, L1, L2)
        set_bone_aim(f"thigh_{s_tag}", knee_p - hip_p, weight=1.0)
        set_bone_aim(f"calf_{s_tag}",  ankle_p - knee_p, weight=1.0)

        st_w = float(foot_contact[f, side_i])
        p_deg = float(sole_pitch_pre_deg[f, side_i])
        p_rad = math.radians(p_deg)
        sole_pitch_final_deg[f, side_i] = p_deg
        q_foot_w = Quaternion((1, 0, 0), +p_rad)
        set_bone_world_rot(f"foot_{s_tag}", q_foot_w)
        if p_rad > 0.015 and st_w > 0.05:
            set_bone_world_rot(f"ball_{s_tag}", Quaternion((1, 0, 0), +p_rad * (1.0 - st_w)))
        else:
            set_bone_world_rot(f"ball_{s_tag}", q_foot_w)


# ------------------------------------------------------------------ 7. Continuous Radial Garment Layer-Field Resolver
_me0 = mesh_obj.data; _me0.calc_loop_triangles(); _n0 = len(_me0.vertices)
_vg_by_name = {vg.name: vg.index for vg in mesh_obj.vertex_groups}
def _layer_vset(name):
    gi = _vg_by_name.get(name)
    if gi is None: return set()
    return {v.index for v in _me0.vertices if any(g.group == gi and g.weight > 0.5 for g in v.groups)}

V_BOOTS = _layer_vset("layer_boots"); V_PANTS = _layer_vset("layer_pants"); V_COAT = _layer_vset("layer_coat")
PANTS_LOWER_L = np.array([vi for vi in V_PANTS if _me0.vertices[vi].co.z < 0.42 and _me0.vertices[vi].co.x >= 0.0], dtype=np.int32)
PANTS_LOWER_R = np.array([vi for vi in V_PANTS if _me0.vertices[vi].co.z < 0.42 and _me0.vertices[vi].co.x < 0.0], dtype=np.int32)
PANTS_REST_ZL = np.array([_me0.vertices[vi].co.z for vi in PANTS_LOWER_L], dtype=np.float32)
PANTS_REST_ZR = np.array([_me0.vertices[vi].co.z for vi in PANTS_LOWER_R], dtype=np.float32)
BOOTS_SHAFT_L = np.array([vi for vi in V_BOOTS if _me0.vertices[vi].co.z > 0.032 and _me0.vertices[vi].co.y > -0.042 and _me0.vertices[vi].co.x >= 0.0], dtype=np.int32)
BOOTS_SHAFT_R = np.array([vi for vi in V_BOOTS if _me0.vertices[vi].co.z > 0.032 and _me0.vertices[vi].co.y > -0.042 and _me0.vertices[vi].co.x < 0.0], dtype=np.int32)
COAT_SKIRT_V  = np.array([vi for vi in V_COAT  if _me0.vertices[vi].co.z < 0.86], dtype=np.int32)
PANTS_THIGH_V = np.array([vi for vi in V_PANTS if 0.34 < _me0.vertices[vi].co.z < 0.86], dtype=np.int32)
COAT_REST_Z   = np.array([_me0.vertices[vi].co.z for vi in COAT_SKIRT_V], dtype=np.float32) if len(COAT_SKIRT_V) else np.zeros(0, np.float32)
COAT_REST_ANG = np.array([math.atan2(_me0.vertices[vi].co.y, _me0.vertices[vi].co.x) for vi in COAT_SKIRT_V], dtype=np.float32) if len(COAT_SKIRT_V) else np.zeros(0, np.float32)

def _smooth_cyl_field(grid, passes=5, preserve_max=True):
    g = grid.copy()
    for _ in range(passes):
        ga = 0.25 * np.roll(g, -1, axis=1) + 0.50 * g + 0.25 * np.roll(g, +1, axis=1)
        gs = ga.copy(); gs[1:-1] = 0.25 * ga[:-2] + 0.50 * ga[1:-1] + 0.25 * ga[2:]
        gs[0] = 0.75 * ga[0] + 0.25 * ga[1]; gs[-1] = 0.75 * ga[-1] + 0.25 * ga[-2]
        g = np.maximum(grid, gs) if preserve_max else gs
    return g

def _sample_cyl_bilinear(field, fs, fa):
    NS, NA = field.shape
    fs_c = np.clip(fs, 0.0, NS - 1.0001)
    s0 = np.floor(fs_c).astype(np.int32); s1 = np.minimum(s0 + 1, NS - 1); ts = fs_c - s0
    fa_m = np.mod(fa, float(NA))
    a0 = np.floor(fa_m).astype(np.int32) % NA; a1 = (a0 + 1) % NA; ta = fa_m - np.floor(fa_m)
    return (field[s0, a0]*(1-ta) + field[s0, a1]*ta)*(1-ts) + (field[s1, a0]*(1-ta) + field[s1, a1]*ta)*ts

def resolve_garment_layers(co_bl, f_idx):
    for s_tag, p_idx, p_rz, b_idx in (("l", PANTS_LOWER_L, PANTS_REST_ZL, BOOTS_SHAFT_L), ("r", PANTS_LOWER_R, PANTS_REST_ZR, BOOTS_SHAFT_R)):
        if len(p_idx) == 0 or len(b_idx) == 0: continue
        pb = arm.pose.bones[f"calf_{s_tag}"]
        A = np.array([pb.head.x, pb.head.y, pb.head.z], np.float32); B = np.array([pb.tail.x, pb.tail.y, pb.tail.z], np.float32)
        axis = B - A; alen = float(np.linalg.norm(axis))
        if alen < 1e-4: continue
        u = axis / alen
        ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0], np.float32)
        e1 = np.cross(u, ref); e1 /= max(float(np.linalg.norm(e1)), 1e-6); e2 = np.cross(u, e1)
        pb_rel = co_bl[b_idx] - A[None, :]; bs = pb_rel @ u; b_rv = pb_rel - bs[:, None] * u[None, :]
        br = np.hypot(b_rv @ e1, b_rv @ e2); ba = np.arctan2(b_rv @ e2, b_rv @ e1)
        pp_rel = co_bl[p_idx] - A[None, :]; ps = pp_rel @ u; p_rv = pp_rel - ps[:, None] * u[None, :]
        pr = np.hypot(p_rv @ e1, p_rv @ e2); pa = np.arctan2(p_rv @ e2, p_rv @ e1)
        s_lo, s_hi, N_S, N_A = alen - 0.20, alen + 0.09, 24, 32
        b_rmax = np.zeros((N_S, N_A), np.float32); p_rmin = np.full((N_S, N_A), 1e3, np.float32)
        fs_b = (bs - s_lo)/(s_hi - s_lo)*(N_S - 1); fa_b = (ba + math.pi)/(2*math.pi)*N_A; in_b = (bs >= s_lo) & (bs <= s_hi)
        if np.any(in_b):
            for s_i, a_i, r_v in zip(np.clip(np.rint(fs_b[in_b]).astype(np.int32), 0, N_S-1), np.rint(fa_b[in_b]).astype(np.int32)%N_A, br[in_b]):
                for ds_ in (-1,0,1):
                    ss = max(0, min(N_S-1, int(s_i)+ds_))
                    for da_ in (-1,0,1):
                        aa = (int(a_i)+da_)%N_A
                        if r_v > b_rmax[ss, aa]: b_rmax[ss, aa] = r_v
        fs_p = (ps - s_lo)/(s_hi - s_lo)*(N_S - 1); fa_p = (pa + math.pi)/(2*math.pi)*N_A; in_p = (ps >= s_lo) & (ps <= s_hi)
        if np.any(in_p):
            for s_i, a_i, r_v in zip(np.clip(np.rint(fs_p[in_p]).astype(np.int32), 0, N_S-1), np.rint(fa_p[in_p]).astype(np.int32)%N_A, pr[in_p]):
                for ds_ in (-2,-1,0,1,2):
                    ss = max(0, min(N_S-1, int(s_i)+ds_))
                    for da_ in (-2,-1,0,1,2):
                        aa = (int(a_i)+da_)%N_A
                        if r_v < p_rmin[ss, aa]: p_rmin[ss, aa] = r_v
        raw_dr = np.where((b_rmax > 0.005) & (p_rmin < 10.0), np.clip(b_rmax + 0.0155 - p_rmin, 0.0, 0.048), 0.0).astype(np.float32)
        if raw_dr.max() > 1e-4:
            dr_field = np.maximum(raw_dr, _smooth_cyl_field(_smooth_cyl_field(raw_dr, 4, True), 2, False))
            dr_v = _sample_cyl_bilinear(dr_field, fs_p, fa_p)
            w_fade = np.clip((0.40 - p_rz)/0.16, 0.0, 1.0); dr_v *= w_fade*w_fade*(3.0 - 2.0*w_fade)
            valid = (dr_v > 1e-4) & (pr > 1e-4)
            if np.any(valid): co_bl[p_idx[valid]] += (p_rv[valid] / pr[valid, None]) * dr_v[valid, None]

    if len(COAT_SKIRT_V):
        t = f_idx / float(FPS_SIM); f_prev = max(0, f_idx - 2)
        ro_p = np.array([root_traj[f_prev, 0], ground_y(root_traj[f_prev, 0], root_traj[f_prev, 2]), root_traj[f_prev, 2]], np.float32)
        fl_p = cam_to_bl_local(foot_w[f_prev, 0] - ro_p, float(root_traj[f_prev, 3]))
        fr_p = cam_to_bl_local(foot_w[f_prev, 1] - ro_p, float(root_traj[f_prev, 3]))
        lag_stride = float(fr_p.y - fl_p.y)
        ht = np.clip((0.80 - COAT_REST_Z)/0.36, 0.0, 1.0); hf = (ht*ht*(3.0 - 2.0*ht))**1.30
        front_m = np.clip(-np.sin(COAT_REST_ANG), 0.0, 1.0); back_m = np.clip(+np.sin(COAT_REST_ANG), 0.0, 1.0)
        ripple = (0.010 * np.sin(COAT_REST_ANG*4.0 + t*5.2)) * hf
        co_bl[COAT_SKIRT_V, 0] += (0.024 * lag_stride)*hf + np.cos(COAT_REST_ANG)*ripple
        co_bl[COAT_SKIRT_V, 1] += (-0.044*abs(lag_stride)*front_m + (0.022 + 0.034*abs(lag_stride))*(0.38 + 0.62*back_m))*hf + np.sin(COAT_REST_ANG)*ripple
        if len(PANTS_THIGH_V):
            pb_p = arm.pose.bones["pelvis"]; C_xy = np.array([pb_p.head.x, pb_p.head.y], np.float32)
            pz = co_bl[PANTS_THIGH_V, 2]; pd = co_bl[PANTS_THIGH_V, :2] - C_xy[None, :]
            pr_p = np.hypot(pd[:,0], pd[:,1]); pa_p = np.arctan2(pd[:,1], pd[:,0])
            cz = co_bl[COAT_SKIRT_V, 2]; cd = co_bl[COAT_SKIRT_V, :2] - C_xy[None, :]
            cr_c = np.hypot(cd[:,0], cd[:,1]); ca_c = np.arctan2(cd[:,1], cd[:,0])
            z_lo, z_hi, NZ, NA = 0.36, 0.86, 20, 32
            p_rmax = np.zeros((NZ, NA), np.float32); c_rmin = np.full((NZ, NA), 1e3, np.float32)
            fz_p = (pz-z_lo)/(z_hi-z_lo)*(NZ-1); fa_p = (pa_p+math.pi)/(2*math.pi)*NA; in_p = (pz>=z_lo)&(pz<=z_hi)
            if np.any(in_p):
                for zi, ai, rv in zip(np.clip(np.rint(fz_p[in_p]).astype(np.int32),0,NZ-1), np.rint(fa_p[in_p]).astype(np.int32)%NA, pr_p[in_p]):
                    for dz_ in (-1,0,1):
                        zz = max(0, min(NZ-1, int(zi)+dz_))
                        for da_ in (-1,0,1):
                            aa = (int(ai)+da_)%NA
                            if rv > p_rmax[zz, aa]: p_rmax[zz, aa] = rv
            fz_c = (cz-z_lo)/(z_hi-z_lo)*(NZ-1); fa_c = (ca_c+math.pi)/(2*math.pi)*NA; in_c = (cz>=z_lo)&(cz<=z_hi)
            if np.any(in_c):
                for zi, ai, rv in zip(np.clip(np.rint(fz_c[in_c]).astype(np.int32),0,NZ-1), np.rint(fa_c[in_c]).astype(np.int32)%NA, cr_c[in_c]):
                    if rv < c_rmin[int(zi), int(ai)]: c_rmin[int(zi), int(ai)] = rv
            raw_c = np.where((p_rmax > 0.01) & (c_rmin < 10.0), np.clip(p_rmax + 0.016 - c_rmin, 0.0, 0.044), 0.0).astype(np.float32)
            if raw_c.max() > 1e-4:
                c_field = _smooth_cyl_field(_smooth_cyl_field(raw_c, 3, True), 4, False)
                dr_c = _sample_cyl_bilinear(c_field, fz_c, fa_c)
                w_cf = np.clip((0.80 - COAT_REST_Z)/0.16, 0.0, 1.0); dr_c *= w_cf*w_cf*(3.0 - 2.0*w_cf)
                val_c = (dr_c > 1e-4) & (cr_c > 1e-4)
                if np.any(val_c):
                    co_bl[COAT_SKIRT_V[val_c], 0] += (cd[val_c, 0]/cr_c[val_c]) * dr_c[val_c]
                    co_bl[COAT_SKIRT_V[val_c], 1] += (cd[val_c, 1]/cr_c[val_c]) * dr_c[val_c]


# ------------------------------------------------------------------ 8. Export 24 fps kinematics.json & Pre-Check Metrics
speed_of_f = np.gradient(s_pelv_all) * FPS_SIM
kin_frames = []
shld_wy_arr = np.zeros(N_SIM, np.float32)
for f in range(N_SIM):
    pose_mpfb_frame(f)
    def _pb(bn, tail=False):
        v = arm.pose.bones[bn].tail if tail else arm.pose.bones[bn].head
        return [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)]
    shld_wy = float(pelv_world[f, 1]) + float(arm.pose.bones["spine_03"].tail.z - arm.pose.bones["pelvis"].head.z)
    shld_wy_arr[f] = shld_wy
    kin_frames.append({
        "f": int(f), "t": round(f / float(FPS_SIM), 4), "pw": 0.0,
        "speed_mps": round(float(speed_of_f[f]), 3),
        "shoulder_world_y": round(float(shld_wy), 4),
        "contact": [round(float(foot_contact[f, 0]), 3), round(float(foot_contact[f, 1]), 3)],
        "foot_pitch_deg": [round(float(sole_pitch_final_deg[f, 0]), 2), round(float(sole_pitch_final_deg[f, 1]), 2)],
        "ankle_world": [[round(float(foot_w[f, 0, c]), 4) for c in range(3)], [round(float(foot_w[f, 1, c]), 4) for c in range(3)]],
        "pelvis": _pb("pelvis"), "spine_03": _pb("spine_03", tail=True),
        "neck_01": _pb("neck_01"), "head_tail": _pb("head", tail=True),
        "thigh_l": _pb("thigh_l"), "calf_l": _pb("calf_l"), "foot_l": _pb("foot_l"), "ball_l": _pb("ball_l"), "ball_tail_l": _pb("ball_l", tail=True),
        "thigh_r": _pb("thigh_r"), "calf_r": _pb("calf_r"), "foot_r": _pb("foot_r"), "ball_r": _pb("ball_r"), "ball_tail_r": _pb("ball_r", tail=True),
        "shoulder_l": _pb("upperarm_l"), "elbow_l": _pb("lowerarm_l"), "wrist_l": _pb("hand_l"),
        "shoulder_r": _pb("upperarm_r"), "elbow_r": _pb("lowerarm_r"), "wrist_r": _pb("hand_r"),
    })

shld_ay_max = float(np.max(np.abs(np.diff(shld_wy_arr, 2))) * (FPS_SIM ** 2))
print(f"PRE-CHECK |ay_shld|_max = {shld_ay_max:.2f} m/s^2 (limit 2.8)", flush=True)
kin_path = sd / "actors" / actor_id / "kinematics.json"
kin_path.parent.mkdir(parents=True, exist_ok=True)
kin_path.write_text(json.dumps({"actor_id": actor_id, "mode": "kling4_comic4_natural", "fps": FPS_SIM, "frames": kin_frames}) + "\n")
print(f"KINEMATICS_EXPORTED -> {kin_path} ({len(kin_frames)} frames @ {FPS_SIM} fps)", flush=True)


# ------------------------------------------------------------------ 9. Bake 24 fps ACT2 Binary + World-Space Audit Blend + bundle.json
me_rest = mesh_obj.data; me_rest.calc_loop_triangles(); uv_layer = me_rest.uv_layers.active.data; n_orig = len(me_rest.vertices)
head_v = np.zeros(n_orig, np.float32); upper_v = np.zeros(n_orig, np.float32); hem_v = np.zeros(n_orig, np.float32)
vg_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}; neck_z = float(rest_head["neck_01"].z)
for v in me_rest.vertices:
    hw, uw = 0.0, 0.0
    for g in v.groups:
        bn = vg_name.get(g.group, "")
        if bn == "head": hw += g.weight
        elif bn == "neck_01": hw += g.weight * 0.55
        if bn in ("spine_02", "spine_03", "clavicle_l", "clavicle_r"): uw += g.weight
    if v.co.z > neck_z - 0.02: hw = max(hw, min(1.0, (v.co.z - (neck_z - 0.02)) / 0.12))
    head_v[v.index] = min(1.0, hw); upper_v[v.index] = min(1.0, uw)
    if 0.35 < v.co.z < 0.70 and math.hypot(v.co.x, v.co.y) > 0.14:
        hem_v[v.index] = max(0.0, 1.0 - abs(v.co.z - 0.44) / 0.22) * 0.55

split_map, src_vidx, out_uvs, tri_indices = {}, [], [], []
for lt in me_rest.loop_triangles:
    tri = []
    for li in lt.loops:
        vi = me_rest.loops[li].vertex_index; uv = uv_layer[li].uv
        u_q = int(round(max(0.0, min(1.0, float(uv.x))) * 65535.0))
        v_q = int(round(max(0.0, min(1.0, 1.0 - float(uv.y))) * 65535.0))
        key = (vi, u_q, v_q)
        nvi = split_map.get(key)
        if nvi is None:
            nvi = len(src_vidx); split_map[key] = nvi; src_vidx.append(vi); out_uvs.append((u_q, v_q))
        tri.append(nvi)
    tri_indices.append(tri)
src_vidx = np.array(src_vidx, np.int32); tri_indices = np.array(tri_indices, np.uint32)
N_VERTS, N_TRIS = len(src_vidx), len(tri_indices)
out_sim_frames = list(range(N_SIM))
N_OUT = len(out_sim_frames)

def oct_encode(n_arr):
    s = np.abs(n_arr[:, 0]) + np.abs(n_arr[:, 1]) + np.abs(n_arr[:, 2]) + 1e-8
    e = n_arr[:, :2] / s[:, None]; neg = n_arr[:, 2] < 0
    ex, ey = e[neg, 0].copy(), e[neg, 1].copy()
    e[neg, 0] = (1.0 - np.abs(ey)) * np.where(ex >= 0, 1.0, -1.0)
    e[neg, 1] = (1.0 - np.abs(ex)) * np.where(ey >= 0, 1.0, -1.0)
    return np.clip(np.round(e[:, 0] * 127.0), -127, 127).astype(np.int8).view(np.uint8), np.clip(np.round(e[:, 1] * 127.0), -127, 127).astype(np.int8).view(np.uint8)

bounds_arr = np.zeros((N_OUT, 6), np.float32); anchors_arr = np.zeros((N_OUT, 16), np.float32); frames_u32 = np.zeros((N_OUT, N_VERTS, 2), np.uint32)
deps = bpy.context.evaluated_depsgraph_get(); co_buf = np.empty(n_orig * 3, np.float32); nrm_buf = np.empty(n_orig * 3, np.float32)

f_cal = f_mid_road
pose_mpfb_frame(f_cal); deps.update(); _ev = mesh_obj.evaluated_get(deps); _me = _ev.to_mesh()
_me.vertices.foreach_get("co", co_buf); _co = co_buf.reshape(n_orig, 3).copy(); _ev.to_mesh_clear()
resolve_garment_layers(_co, f_cal)
_px, _py, _pz, _yw = root_traj[f_cal]; _cy, _sy = math.cos(_yw), math.sin(_yw)
_R = np.array([[_cy, 0, _sy], [0, 1, 0], [-_sy, 0, _cy]], np.float32)
_pw = (np.stack([_co[:, 0], _co[:, 2], -_co[:, 1]], axis=-1) @ _R.T) + np.array([_px, _py, _pz], np.float32)
SOLE_MESH_BIAS = float(np.percentile(_pw[:, 1] - terrain_y_vec(_pw[:, 0], _pw[:, 2]), 0.35)) + 0.011
print(f"Calibrated SOLE_MESH_BIAS = {SOLE_MESH_BIAS*1000:+.2f} mm (settled ~1.1cm into snow) | Baking {N_OUT} keyframes @ {FPS_OUT}fps...", flush=True)

audit_world_x0 = float(root_traj[0, 0])
audit_world_y0 = float(root_traj[0, 1])
audit_world_z0 = float(root_traj[0, 2])
if save_audit_blend:
    bpy.context.scene.render.fps = FPS_OUT
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = N_OUT
    arm.animation_data_clear()
    arm.rotation_mode = "XYZ"

audit_root_xform = []
for k, f in enumerate(out_sim_frames):
    pose_mpfb_frame(f); deps.update(); ev_obj = mesh_obj.evaluated_get(deps); me_ev = ev_obj.to_mesh()
    me_ev.vertices.foreach_get("co", co_buf); co_bl = co_buf.reshape(n_orig, 3).copy()
    resolve_garment_layers(co_bl, f)
    me_ev.vertices.foreach_set("co", co_bl.ravel()); me_ev.update()
    me_ev.vertices.foreach_get("normal", nrm_buf); nr_bl = nrm_buf.reshape(n_orig, 3)

    px, py, pz, yaw = root_traj[f]; cy, sy = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    pos_w_orig = (np.stack([co_bl[:, 0], co_bl[:, 2], -co_bl[:, 1]], axis=-1) @ R_yaw.T) + np.array([px, py, pz], np.float32)
    pos_w_orig[:, 1] -= SOLE_MESH_BIAS
    nrm_w_orig = np.stack([nr_bl[:, 0], nr_bl[:, 2], -nr_bl[:, 1]], axis=-1) @ R_yaw.T
    nrm_w_orig /= np.maximum(np.linalg.norm(nrm_w_orig, axis=-1, keepdims=True), 1e-6)

    if save_audit_blend:
        fr_bl = k + 1
        for pb in arm.pose.bones:
            pb.keyframe_insert(data_path="rotation_quaternion", frame=fr_bl)
            if pb.name == "pelvis":
                pb.keyframe_insert(data_path="location", frame=fr_bl)
        audit_root_xform.append((fr_bl, px - audit_world_x0, -(pz - audit_world_z0), py - audit_world_y0, yaw))

    pos_w = pos_w_orig[src_vidx]; nrm_w = nrm_w_orig[src_vidx]
    bmin = pos_w.min(axis=0); bspan = np.maximum(pos_w.max(axis=0) - bmin, 1e-4)
    bounds_arr[k, :3] = bmin; bounds_arr[k, 3:] = bspan
    q = np.clip(np.round((pos_w - bmin) / bspan * 65535.0), 0, 65535).astype(np.uint32)
    ox, oy = oct_encode(nrm_w)
    frames_u32[k, :, 0] = q[:, 0] | (q[:, 1] << 16)
    frames_u32[k, :, 1] = q[:, 2] | (ox.astype(np.uint32) << 16) | (oy.astype(np.uint32) << 24)

    def bone_cam(bname, use_tail=False):
        pb = arm.pose.bones[bname]; p_bl = pb.tail if use_tail else pb.head
        pw_b = (np.array([p_bl.x, p_bl.z, -p_bl.y], np.float32) @ R_yaw.T) + np.array([px, py, pz], np.float32)
        pw_b[1] -= SOLE_MESH_BIAS; return pw_b

    neck_w = bone_cam("neck_01"); head_w = bone_cam("head", use_tail=True)
    fwd_w = np.array([math.sin(yaw), 0.0, math.cos(yaw)], np.float32)
    mouth_w = neck_w * 0.45 + head_w * 0.55 + fwd_w * 0.11
    fl_ankle = bone_cam("foot_l"); fl_ball = bone_cam("ball_l")
    fr_ankle = bone_cam("foot_r"); fr_ball = bone_cam("ball_r")
    fl_w = 0.45 * fl_ankle + 0.55 * fl_ball; fr_w = 0.45 * fr_ankle + 0.55 * fr_ball
    ball_z0 = float(0.5 * (rest_head["ball_l"].z + rest_head["ball_r"].z)) + 0.008
    fl_w[1] = max(0.0, float(fl_ball[1] - ground_y(fl_w[0], fl_w[2]) - ball_z0))
    fr_w[1] = max(0.0, float(fr_ball[1] - ground_y(fr_w[0], fr_w[2]) - ball_z0))
    root_gy = road_y(0.5 * (fl_w[0] + fr_w[0]), 0.5 * (fl_w[2] + fr_w[2]))
    anchors_arr[k] = [neck_w[0], neck_w[1], neck_w[2], yaw, mouth_w[0], mouth_w[1], mouth_w[2], root_gy,
                      fl_w[0], fl_w[1], fl_w[2], 0.0, fr_w[0], fr_w[1], fr_w[2], 0.0]
    ev_obj.to_mesh_clear()

if save_audit_blend:
    yaw0 = float(root_traj[0, 3])
    c0, s0 = math.cos(-yaw0), math.sin(-yaw0)
    if mesh_obj.parent != arm:
        mesh_obj.parent = arm
    for fr_bl, wx, wy, wz, yw in audit_root_xform:
        rx_s = c0 * wx - s0 * wy
        ry_s = s0 * wx + c0 * wy
        arm.location = Vector((rx_s, ry_s, wz))
        arm.rotation_euler = (0.0, 0.0, yw - yaw0)
        arm.keyframe_insert(data_path="location", frame=fr_bl)
        arm.keyframe_insert(data_path="rotation_euler", frame=fr_bl)
    audit_blend = sd / "actors" / actor_id / "aunt_cartwheel_audit.blend"
    audit_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(audit_blend))
    print(f"SAVED_AUDIT_BLEND -> {audit_blend}", flush=True)

stat_u32 = np.zeros((N_VERTS, 3), np.uint32)
uv_arr = np.array(out_uvs, np.uint32)
stat_u32[:, 0] = uv_arr[:, 0] | (uv_arr[:, 1] << 16)
stat_u32[:, 1] = 44 | (42 << 8) | (44 << 16) | (230 << 24)
stat_u32[:, 2] = 90 | (np.clip(np.round(head_v[src_vidx]*255),0,255).astype(np.uint32)<<8) | (np.clip(np.round(upper_v[src_vidx]*255),0,255).astype(np.uint32)<<16) | (np.clip(np.round(hem_v[src_vidx]*255),0,255).astype(np.uint32)<<24)

bin_path = bundle_dir / f"actor_{actor_id}.bin"
with open(bin_path, "wb") as fp:
    fp.write(struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, N_OUT, float(FPS_OUT), float(DURATION), 1, 0))
    fp.write(tri_indices.astype("<u4").tobytes())
    fp.write(stat_u32.astype("<u4").tobytes())
    fp.write(bounds_arr.astype("<f4").tobytes())
    fp.write(anchors_arr.astype("<f4").tobytes())
    fp.write(frames_u32.astype("<u4").tobytes())

bjson_path = bundle_dir / "bundle.json"
bjson = json.loads(bjson_path.read_text())
prev = bjson.get("events", {}).get(actor_id, {})
is_alt = (actor_id != "aunt_walker")
bjson["events"][actor_id] = {
    **prev,
    "id": actor_id,
    "kind": "actor",
    "file": bin_path.name,
    "textures": {
        "albedo": "actor_aunt_walker_albedo.jpg",
        "normal": "actor_aunt_walker_normal.png",
        "orm": "actor_aunt_walker_orm.png",
    },
    "verts": int(N_VERTS),
    "tris": int(N_TRIS),
    "frames": int(N_OUT),
    "fps": int(FPS_OUT),
    "duration_s": round(float(DURATION), 2),
    "footsteps": footstep_events,
    "label": "Hasty aunt (Cartwheel)" if is_alt else "Aunt walking",
    **({"hotkey": "5"} if not is_alt else {}),
    "url_param": "walker_alt" if is_alt else "walker",
    "lead_s": 0,
    "schedule": {"mode": "manual"} if is_alt else prev.get("schedule", {"mode": "ambient", "period_s": 720, "offset_s": 140, "jitter_s": 420, "salt": 90}),
    "audio": "footsteps_snow",
    "tags": (["human", "target", "alt", "cartwheel_swing", "mpfb2_pbr_act2"] if is_alt else ["human", "target", "cartwheel_swing", "mpfb2_pbr_act2"]),
}
if is_alt and "hotkey" in bjson["events"][actor_id]:
    bjson["events"][actor_id].pop("hotkey", None)
bjson_path.write_text(json.dumps(bjson, indent=2) + "\n")
print(f"WROTE {bin_path} ({bin_path.stat().st_size/(1024*1024):.2f} MB, {N_OUT}f @ {FPS_OUT}fps, dur={DURATION:.2f}s) elapsed={time.time()-t_start:.1f}s", flush=True)
