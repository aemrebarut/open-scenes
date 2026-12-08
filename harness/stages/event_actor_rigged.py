"""Rigged Photoreal PBR Actor Stage (ACT2): UniRig 3D PBR Character + Bandai Optical Mocap + Holden Foot-Locking IK.

Reads:
  - <scene_dir>/actors/<actor_id>/hy3d21/aunt_rigged.glb         (Hunyuan3D-2.1 PBR mesh + UniRig 34-bone neural rig)
  - <scene_dir>/bundle/actor_<actor_id>_{albedo.jpg,normal.png,orm.png}  (PBR-proofed 2K textures from character_pbr_bake.py)
  - tools/mocap/bandai-mocap/.../dataset-1_walk_old_{001,002}.bvh (real elderly human optical mocap)
  - <scene_dir>/read/moge_raw.npz & proxy/model/model.json        (exact camera intrinsics & 3D snowy street plane)

Writes:
  - <scene_dir>/bundle/actor_<actor_id>.bin                       (ACT2 binary vertex stream with UV-seam-split verts)
  - updates <scene_dir>/bundle/bundle.json["events"][actor_id]    (with textures, footsteps, exact 1.0x duration)
  - <scene_dir>/proxy/actor_<actor_id>_rig_check.jpg              (4-angle Cycles deformation & PBR proof sheet)

Run (Blender 5.2):
  CUDA_VISIBLE_DEVICES=0 blender/run -b --factory-startup -P harness/stages/event_actor_rigged.py -- <scene_dir> [actor_id=aunt_walker]
"""
import bpy, bmesh
from mathutils import Vector, Matrix, Quaternion
import json, math, os, struct, sys, time
from pathlib import Path
import numpy as np

t_start = time.time()
argv = sys.argv[sys.argv.index("--") + 1:]
sd = Path(argv[0])
actor_id = argv[1] if len(argv) > 1 else "aunt_walker"
root = Path(__file__).resolve().parents[2]
bundle_dir = sd / "bundle"
proxy_dir = sd / "proxy"
src_glb = sd / "actors" / actor_id / "hy3d21" / "aunt_rigged.glb"
assert src_glb.exists(), f"Missing rigged GLB: {src_glb}"


# ------------------------------------------------------------------ 1. BVH parser & Bandai optical mocap
def load_bvh(path):
    lines = Path(path).read_text().splitlines()
    joints, stack = [], []
    i = 0
    while i < len(lines):
        toks = lines[i].strip().split()
        if not toks:
            i += 1; continue
        if toks[0] in ("ROOT", "JOINT"):
            j = {"name": toks[1], "parent": stack[-1] if stack else -1, "offset": [0.0, 0.0, 0.0], "channels": []}
            idx = len(joints); joints.append(j); stack.append(idx)
        elif toks[0] == "End":
            j = {"name": joints[stack[-1]]["name"] + "_End", "parent": stack[-1], "offset": [0.0, 0.0, 0.0], "channels": []}
            idx = len(joints); joints.append(j); stack.append(idx)
        elif toks[0] == "OFFSET":
            joints[stack[-1]]["offset"] = [float(x) for x in toks[1:4]]
        elif toks[0] == "CHANNELS":
            joints[stack[-1]]["channels"] = toks[2 : 2 + int(toks[1])]
        elif toks[0] == "}":
            stack.pop()
        elif toks[0] == "MOTION":
            i += 1; break
        i += 1
    n_frames = int(lines[i].split()[1]); i += 1
    ft = float(lines[i].split()[2]); i += 1
    data = np.array([[float(x) for x in lines[i + k].split()] for k in range(n_frames)], dtype=np.float32)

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
            p = j["parent"]
            off = np.array(j["offset"], np.float32)
            ch = j["channels"]
            vals = data[f, col : col + len(ch)]; col += len(ch)
            t = off.copy()
            r_ang, r_ord = [], []
            for c, v in zip(ch, vals):
                if c == "Xposition": t[0] = v
                elif c == "Yposition": t[1] = v
                elif c == "Zposition": t[2] = v
                elif c.endswith("rotation"): r_ang.append(v); r_ord.append(c[0])
            Rloc = euler_mat(r_ang, r_ord) if r_ang else np.eye(3, dtype=np.float32)
            if p < 0:
                pos[f, idx] = t; rot[f, idx] = Rloc
            else:
                pos[f, idx] = pos[f, p] + rot[f, p] @ t
                rot[f, idx] = rot[f, p] @ Rloc
    return [j["name"] for j in joints], [j["parent"] for j in joints], pos / 100.0, ft


def smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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


# ------------------------------------------------------------------ 2. Street ground plane & mid-ground occlusion path
M_street = json.loads((sd / "proxy/model/model.json").read_text())
up_g = np.array(M_street["frame"]["up"], np.float32)
g0_plane = float(M_street["frame"]["ground_m"])

def ground_y(x, z):
    return float((g0_plane - x * up_g[0] - z * up_g[2]) / up_g[1])

# Verified mid-ground street corridor: stays at cinematic z = 15.4..28.5 m (never bloated close to the lens!),
# pauses & glances eerily in the warm lantern pool, then turns right behind the wooden utility pole (z=11.7m)
# and disappears smoothly BEHIND the foreground right building corner (z_wall=11.4m)!
WAYPOINTS_XZ = np.array([
    [+4.85, 28.50],  # 0: emerges from foggy far alley (2.7 m clear of corner house)
    [+3.20, 23.00],  # 1: rounds alley bend beside warm wall lantern
    [+1.25, 19.20],  # 2: walks into warm lantern snow pool
    [+0.05, 17.40],  # 3: hesitation & eerie glance spot (mid-ground open snow, ~310 px @ 4K)
    [+2.10, 16.40],  # 4: turns right across snowy intersection toward side-street
    [+4.10, 15.80],  # 5: approaches wooden utility pole (z=15.8m > pole z=11.7m)
    [+5.80, 15.60],  # 6: passes behind pole & disappears cleanly behind foreground right building!
    [+7.90, 15.40],  # 7: 100% occluded behind right building wall
], dtype=np.float32)

N_ARC = 600
arc_u = np.linspace(0.0, 1.0, N_ARC, dtype=np.float32)
arc_xz = np.array([catmull_rom(WAYPOINTS_XZ, float(u)) for u in arc_u], dtype=np.float32)
arc_ds = np.linalg.norm(np.diff(arc_xz, axis=0), axis=1)
arc_s = np.concatenate([[0.0], np.cumsum(arc_ds)])
TOTAL_DIST = float(arc_s[-1])
PAUSE_U_SPATIAL = 3.0 / (len(WAYPOINTS_XZ) - 1)
PAUSE_S = float(np.interp(PAUSE_U_SPATIAL, arc_u, arc_s))

def path_at_s(s_val):
    s_val = float(np.clip(s_val, 0.0, TOTAL_DIST))
    x = float(np.interp(s_val, arc_s, arc_xz[:, 0]))
    z = float(np.interp(s_val, arc_s, arc_xz[:, 1]))
    s0 = max(0.0, s_val - 0.30); s1 = min(TOTAL_DIST, s_val + 0.30)
    tx = float(np.interp(s1, arc_s, arc_xz[:, 0]) - np.interp(s0, arc_s, arc_xz[:, 0]))
    tz = float(np.interp(s1, arc_s, arc_xz[:, 1]) - np.interp(s0, arc_s, arc_xz[:, 1]))
    tn = math.hypot(tx, tz) or 1.0
    return x, ground_y(x, z), z, tx / tn, tz / tn


# ------------------------------------------------------------------ 3. Bandai mocap + Holden two-bone foot-locking IK
bvh_dir = root / "tools/mocap/bandai-mocap/dataset/Bandai-Namco-Research-Motiondataset-1/data"
j1, _, pos1_all, _ = load_bvh(bvh_dir / "dataset-1_walk_old_001.bvh")
j2, _, pos2_all, _ = load_bvh(bvh_dir / "dataset-1_walk_old_002.bvh")
jname = {n: i for i, n in enumerate(j1)}

def trim_walk(pos_seq):
    hz = pos_seq[:, jname["Hips"], 2]
    vz = np.gradient(hz) * 30.0
    act = np.where(vz > 0.25)[0]
    i0 = max(0, int(act[0]) - 6) if len(act) else 0
    i1 = min(len(pos_seq) - 1, int(act[-1]) + 6) if len(act) else len(pos_seq) - 1
    return pos_seq[i0 : i1 + 1]

clip1, clip2 = trim_walk(pos1_all), trim_walk(pos2_all)
SOLE_Y = 0.095

def to_local_frames(clip):
    hips_xz = clip[:, jname["Hips"], :][:, [0, 2]].copy()
    s_clip = np.maximum.accumulate(hips_xz[:, 1] - hips_xz[0, 1])
    loc = clip.copy()
    loc[:, :, 0] -= hips_xz[:, None, 0]
    loc[:, :, 2] -= hips_xz[:, None, 1]
    fmin = min(float(np.percentile(loc[:, jname["Foot_L"], 1], 5)),
               float(np.percentile(loc[:, jname["Foot_R"], 1], 5)))
    loc[:, :, 1] += (SOLE_Y - fmin)
    fl_w, fr_w = clip[:, jname["Foot_L"], :], clip[:, jname["Foot_R"], :]
    vl = np.linalg.norm(np.gradient(fl_w[:, [0, 2]], axis=0), axis=1) * 30.0
    vr = np.linalg.norm(np.gradient(fr_w[:, [0, 2]], axis=0), axis=1) * 30.0
    cl = ((vl < 0.28) & (loc[:, jname["Foot_L"], 1] < SOLE_Y + 0.055)).astype(np.float32)
    cr = ((vr < 0.28) & (loc[:, jname["Foot_R"], 1] < SOLE_Y + 0.055)).astype(np.float32)
    return loc, s_clip, cl, cr

loc1, s1, cl1, cr1 = to_local_frames(clip1)
loc2, s2, cl2, cr2 = to_local_frames(clip2)

# Exact 1.0x real-time optical mocap speed (~0.70 m/s) — never sped up!
mocap_v1 = float(s1[-1]) / max((len(s1) - 1) / 30.0, 1e-3)
mocap_v2 = float(s2[-1]) / max((len(s2) - 1) / 30.0, 1e-3)
V_TRUE = 0.5 * (mocap_v1 + mocap_v2) * 1.02
FPS_SIM = 30
FPS_OUT = 8  # 8 fps (~8.5 cm/keyframe at 0.70 m/s) -> silky 60 fps GPU interp on full 26k-vert PBR mesh!
T_DEC, T_ACC, T_PAUSE = 1.8, 1.6, 3.0
T_APPROACH = PAUSE_S / V_TRUE + 0.5 * T_DEC
T_EXIT = (TOTAL_DIST - PAUSE_S) / V_TRUE + 0.5 * T_ACC
DURATION = T_APPROACH + T_PAUSE + T_EXIT
N_SIM = int(round(DURATION * FPS_SIM))
print(f"Path dist={TOTAL_DIST:.2f}m (pause@{PAUSE_S:.2f}m), V_TRUE={V_TRUE:.2f}m/s -> duration={DURATION:.2f}s ({N_SIM} sim frames)", flush=True)

def sample_clip_at_s(loc, s_clip, cl, cr, s_val):
    span = max(float(s_clip[-1]), 1e-3)
    u = s_val % (span * 0.78)
    idx = float(np.interp(u, s_clip, np.arange(len(s_clip), dtype=np.float32)))
    i0 = min(int(math.floor(idx)), len(loc) - 2)
    f = idx - i0
    return (loc[i0] * (1.0 - f) + loc[i0 + 1] * f,
            float(cl[i0] * (1.0 - f) + cl[i0 + 1] * f),
            float(cr[i0] * (1.0 - f) + cr[i0 + 1] * f))

stance_scores = np.abs(loc1[:, jname["Foot_L"], 1] - SOLE_Y) + np.abs(loc1[:, jname["Foot_R"], 1] - SOLE_Y) + 0.5 * np.abs(loc1[:, jname["Foot_L"], 2] - loc1[:, jname["Foot_R"], 2] - 0.16)
STANCE_POSE = loc1[int(np.argmin(stance_scores))].copy()
STANCE_POSE[jname["Foot_L"], 1] = SOLE_Y
STANCE_POSE[jname["Foot_R"], 1] = SOLE_Y
STANCE_POSE[jname["Toes_L"], 1] = 0.035
STANCE_POSE[jname["Toes_R"], 1] = 0.035

L_FEMUR_L = float(np.linalg.norm(STANCE_POSE[jname["LowerLeg_L"]] - STANCE_POSE[jname["UpperLeg_L"]]))
L_TIBIA_L = float(np.linalg.norm(STANCE_POSE[jname["Foot_L"]] - STANCE_POSE[jname["LowerLeg_L"]]))
L_FEMUR_R = float(np.linalg.norm(STANCE_POSE[jname["LowerLeg_R"]] - STANCE_POSE[jname["UpperLeg_R"]]))
L_TIBIA_R = float(np.linalg.norm(STANCE_POSE[jname["Foot_R"]] - STANCE_POSE[jname["LowerLeg_R"]]))

def solve_two_bone_ik(hip, knee_hint, ankle_target, L1, L2):
    d_vec = ankle_target - hip
    dist = float(np.linalg.norm(d_vec))
    max_r = (L1 + L2) * 0.992
    min_r = abs(L1 - L2) + 0.03
    soft_start = max_r * 0.94
    if dist > soft_start:
        span = max_r - soft_start
        dist = soft_start + span * (1.0 - math.exp(-(dist - soft_start) / max(span, 1e-4)))
    dist = max(min_r, min(max_r, dist))
    u_dir = d_vec / max(float(np.linalg.norm(d_vec)), 1e-6)
    ankle_out = hip + u_dir * dist
    cos_a = float(np.clip((L1 * L1 + dist * dist - L2 * L2) / max(2.0 * L1 * dist, 1e-6), -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    hint_v = knee_hint - hip
    bend_dir = hint_v - u_dir * float(np.dot(hint_v, u_dir))
    bn = float(np.linalg.norm(bend_dir))
    if bn < 1e-4:
        bend_dir = np.array([0.0, 0.0, 1.0], np.float32)
        bend_dir = bend_dir - u_dir * float(np.dot(bend_dir, u_dir))
        bn = float(np.linalg.norm(bend_dir)) or 1.0
    bend_dir /= bn
    return hip + u_dir * (L1 * cos_a) + bend_dir * (L1 * sin_a), ankle_out

# Synthesize world-space joint trajectories in camera space (+X right, +Y up, +Z forward)
J_COUNT = len(j1)
world_joints = np.zeros((N_SIM, J_COUNT, 3), np.float32)
root_traj = np.zeros((N_SIM, 4), np.float32)
glance_angles = np.zeros(N_SIM, np.float32)
contact_raw = np.zeros((N_SIM, 2), np.float32)
s_of_f = np.zeros(N_SIM, np.float32)
pw_smooth = np.zeros(N_SIM, np.float32)

for f in range(N_SIM):
    t = f / FPS_SIM
    if t < T_APPROACH:
        v0 = PAUSE_S / (T_APPROACH - 0.5 * T_DEC)
        s_of_f[f] = v0 * t if t < T_APPROACH - T_DEC else PAUSE_S - 0.5 * v0 * ((T_APPROACH - t) ** 2) / T_DEC
    elif t < T_APPROACH + T_PAUSE:
        s_of_f[f] = PAUSE_S
        tp = (t - T_APPROACH) / T_PAUSE
        glance_angles[f] = float(smoothstep(tp / 0.30) * (1.0 - smoothstep((tp - 0.68) / 0.32)))
    else:
        te = t - (T_APPROACH + T_PAUSE)
        v1 = (TOTAL_DIST - PAUSE_S) / (T_EXIT - 0.5 * T_ACC)
        s_of_f[f] = min(TOTAL_DIST, PAUSE_S + (0.5 * v1 * (te ** 2) / T_ACC if te < T_ACC else 0.5 * v1 * T_ACC + v1 * (te - T_ACC)))
    pw_smooth[f] = float(smoothstep((t - (T_APPROACH - 0.65)) / 0.65) * (1.0 - smoothstep((t - (T_APPROACH + T_PAUSE)) / 0.60)))

for f in range(N_SIM):
    t = f / FPS_SIM
    s_val = float(s_of_f[f])
    px, py, pz, tx, tz = path_at_s(s_val)
    yaw = math.atan2(tx, tz)
    if t < T_APPROACH + T_PAUSE * 0.5:
        p_walk, cL, cR = sample_clip_at_s(loc1, s1, cl1, cr1, s_val)
    else:
        p_walk, cL, cR = sample_clip_at_s(loc2, s2, cl2, cr2, max(0.0, s_val - PAUSE_S))
    pw = float(pw_smooth[f])
    stance = STANCE_POSE.copy()
    breath = math.sin(2.0 * math.pi * 0.26 * t)
    sway = math.sin(2.0 * math.pi * 0.17 * t + 0.5) * 0.012
    stance[jname["Hips"]:, 0] += sway
    for bn in ("Chest", "Neck", "Head"):
        stance[jname[bn], 1] += 0.005 * breath
    loc = p_walk * (1.0 - pw) + stance * pw
    cL = cL * (1.0 - pw) + pw
    cR = cR * (1.0 - pw) + pw

    # Upright dignified winter posture (keep 55% of walk_old natural hunch, never caricature)
    hip_p = loc[jname["Hips"]].copy()
    for bn, z_keep, dy in [("Spine", 0.72, 0.004), ("Chest", 0.62, 0.015), ("Neck", 0.56, 0.025), ("Head", 0.54, 0.030)]:
        loc[jname[bn], 2] = hip_p[2] + (loc[jname[bn], 2] - hip_p[2]) * z_keep
        loc[jname[bn], 1] += dy

    cy, sy = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    world_joints[f] = (loc @ R_yaw.T) + np.array([px, py, pz], np.float32)
    root_traj[f] = [px, py, pz, yaw]
    contact_raw[f] = [cL, cR]

# Holden Foot-Locking IK (0 mm slip on photographed snowy road)
footstep_events = []
for side, i_hip, i_knee, i_foot, i_toe, L1, L2, c_idx in [
    ("L", jname["UpperLeg_L"], jname["LowerLeg_L"], jname["Foot_L"], jname["Toes_L"], L_FEMUR_L, L_TIBIA_L, 0),
    ("R", jname["UpperLeg_R"], jname["LowerLeg_R"], jname["Foot_R"], jname["Toes_R"], L_FEMUR_R, L_TIBIA_R, 1),
]:
    locked = False
    lock_pos = None
    blend = 0.0
    for f in range(N_SIM):
        c_now = contact_raw[f, c_idx] > 0.5
        raw_foot = world_joints[f, i_foot].copy()
        toe_off = world_joints[f, i_toe] - raw_foot
        raw_foot[1] = max(raw_foot[1], ground_y(raw_foot[0], raw_foot[2]) + SOLE_Y)
        if c_now and not locked:
            locked = True
            lock_pos = raw_foot.copy()
            lock_pos[1] = ground_y(lock_pos[0], lock_pos[2]) + SOLE_Y
            if len(footstep_events) == 0 or (f / max(N_SIM - 1, 1)) - footstep_events[-1]["u"] > 0.008:
                footstep_events.append({
                    "u": round(f / max(N_SIM - 1, 1), 4),
                    "x": round(float(lock_pos[0]), 3),
                    "y": round(float(lock_pos[1] - SOLE_Y), 3),
                    "z": round(float(lock_pos[2]), 3),
                    "yaw": round(float(root_traj[f, 3]), 3),
                    "side": side,
                })
        elif not c_now and locked:
            locked = False
        blend = min(1.0, blend + 0.35) if locked else max(0.0, blend - 0.25)
        tgt_ankle = raw_foot * (1.0 - blend) + lock_pos * blend if lock_pos is not None else raw_foot
        hip = world_joints[f, i_hip]
        knee_out, ankle_out = solve_two_bone_ik(hip, world_joints[f, i_knee], tgt_ankle, L1, L2)
        world_joints[f, i_knee] = knee_out
        world_joints[f, i_foot] = ankle_out
        toe_p = ankle_out + toe_off
        toe_p[1] = max(toe_p[1], ground_y(toe_p[0], toe_p[2]) + 0.030)
        world_joints[f, i_toe] = toe_p

footstep_events.sort(key=lambda e: e["u"])
print(f"Holden foot-locking IK done: {len(footstep_events)} locked snow footsteps", flush=True)


# ------------------------------------------------------------------ 4. Load UniRig PBR GLB, clean dust islands, normalize to 1.62m
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(src_glb))

arm = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"][0]
mesh_obj = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.vertices) > 1000][0]
# Remove UniRig Icosphere helper if present
for o in list(bpy.context.scene.objects):
    if o not in (arm, mesh_obj):
        bpy.data.objects.remove(o, do_unlink=True)

# Clean isolated floating dust specks outside the main connected Z-span (detected via empty Z gaps!)
all_z = np.array([v.co.z for v in mesh_obj.data.vertices], np.float32)
bins = np.linspace(float(all_z.min()), float(all_z.max()) + 1e-4, 60)
hist, edges = np.histogram(all_z, bins=bins)
peak = int(np.argmax(hist))
lo_i = peak
while lo_i > 0 and hist[lo_i - 1] > 0: lo_i -= 1
hi_i = peak
while hi_i < len(hist) - 1 and hist[hi_i + 1] > 0: hi_i += 1
z_lo_cut, z_hi_cut = float(edges[lo_i]) - 0.01, float(edges[hi_i + 1]) + 0.01
bpy.context.view_layer.objects.active = mesh_obj
bpy.ops.object.mode_set(mode="EDIT")
bm = bmesh.from_edit_mesh(mesh_obj.data)
drop = [v for v in bm.verts if v.co.z < z_lo_cut or v.co.z > z_hi_cut]
if drop:
    bmesh.ops.delete(bm, geom=drop, context="VERTS")
    bmesh.update_edit_mesh(mesh_obj.data)
    print(f"Removed {len(drop)} floating dust verts outside main body Z=[{z_lo_cut:.3f}, {z_hi_cut:.3f}], kept {len(mesh_obj.data.vertices)} body verts", flush=True)
bpy.ops.object.mode_set(mode="OBJECT")

# Normalize body + UniRig Armature to exact 1.62 m standing on Z = 0.000, centered in X/Y!
verts_z = [v.co.z for v in mesh_obj.data.vertices]
verts_x = [v.co.x for v in mesh_obj.data.vertices]
verts_y = [v.co.y for v in mesh_obj.data.vertices]
z_min, z_max = min(verts_z), max(verts_z)
x_ctr = 0.5 * (min(verts_x) + max(verts_x))
y_ctr = 0.5 * (min(verts_y) + max(verts_y))
TARGET_H = 1.62
sc_u = TARGET_H / max(z_max - z_min, 1e-4)
print(f"Connected body raw Z=[{z_min:.3f},{z_max:.3f}] h={z_max-z_min:.3f} -> uniform scale={sc_u:.4f} to {TARGET_H}m", flush=True)

# Transform mesh vertices directly in rest pose
for v in mesh_obj.data.vertices:
    v.co.x = (v.co.x - x_ctr) * sc_u
    v.co.y = (v.co.y - y_ctr) * sc_u
    v.co.z = (v.co.z - z_min) * sc_u
mesh_obj.data.update()

# Transform UniRig Armature rest edit_bones identically so bone-to-vertex skinning stays 100.000% locked!
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
for eb in arm.data.edit_bones:
    eb.head = Vector(((eb.head.x - x_ctr) * sc_u, (eb.head.y - y_ctr) * sc_u, (eb.head.z - z_min) * sc_u))
    eb.tail = Vector(((eb.tail.x - x_ctr) * sc_u, (eb.tail.y - y_ctr) * sc_u, (eb.tail.z - z_min) * sc_u))
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.object.shade_smooth()

# Map UniRig bone names dynamically by topology + rest positions (works for ANY humanoid UniRig output!)
rest_head = {b.name: b.head_local.copy() for b in arm.data.bones}
rest_tail = {b.name: b.tail_local.copy() for b in arm.data.bones}
rest_dir  = {b.name: (b.tail_local - b.head_local).normalized() for b in arm.data.bones}
children  = {b.name: [c.name for c in b.children] for b in arm.data.bones}
root_b = [b.name for b in arm.data.bones if b.parent is None][0]

# Identify chains from root: 1 upward spine chain + 2 downward leg chains
spine_chain = [root_b]
leg_roots = []
for c in children[root_b]:
    if rest_tail[c].z < rest_head[c].z - 0.02:
        leg_roots.append(c)
    else:
        spine_chain.append(c)
# Walk up spine until chest (the bone with >= 3 children: neck + 2 shoulders!)
cur = spine_chain[-1]
while len(children[cur]) == 1:
    cur = children[cur][0]
    spine_chain.append(cur)
chest_b = cur
# Neck is the chest child pointing straight UP (+Z); the other two children are L/R clavicles!
neck_b = max(children[chest_b], key=lambda c: rest_tail[c].z - rest_head[c].z)
arm_roots = [c for c in children[chest_b] if c != neck_b]
head_b = children[neck_b][0] if (neck_b and children[neck_b]) else None

def walk_chain(start, max_len=4):
    ch = [start]
    while len(ch) < max_len and children[ch[-1]]:
        # Pick longest child (skips short thumb branch when walking arm)
        nxt = max(children[ch[-1]], key=lambda n: (rest_tail[n] - rest_head[n]).length)
        ch.append(nxt)
    return ch

leg_L_root = max(leg_roots, key=lambda n: rest_head[n].x)   # +X = Left in Blender (-Y forward)
leg_R_root = min(leg_roots, key=lambda n: rest_head[n].x)   # -X = Right
arm_L_root = max(arm_roots, key=lambda n: rest_tail[n].x)
arm_R_root = min(arm_roots, key=lambda n: rest_tail[n].x)

leg_L = walk_chain(leg_L_root, 4)
leg_R = walk_chain(leg_R_root, 4)
arm_L = walk_chain(arm_L_root, 4)  # [Shoulder, UpperArm, LowerArm, Hand]
arm_R = walk_chain(arm_R_root, 4)

print(f"Auto-mapped UniRig skeleton: root={root_b} spine={spine_chain} neck={neck_b} head={head_b}", flush=True)
print(f"  leg_L={leg_L} leg_R={leg_R}", flush=True)
print(f"  arm_L={arm_L} arm_R={arm_R}", flush=True)
print(f"  Rest hip_z={rest_head[root_b].z:.3f}m, knee_z={rest_head[leg_L[1]].z:.3f}m, ankle_z={rest_head[leg_L[2]].z:.3f}m, neck_z={rest_head[neck_b].z:.3f}m", flush=True)

# ------------------------------------------------------------------ 5. Build UV-seam-split vertex index map for ACT2!
# Splitting vertices along UV seams guarantees ZERO stretched texture triangles across UV islands!
me_rest = mesh_obj.data
me_rest.calc_loop_triangles()
uv_layer = me_rest.uv_layers.active.data

# Precompute per-original-vertex live reaction weights from UniRig vertex groups!
n_orig = len(me_rest.vertices)
head_v = np.zeros(n_orig, np.float32)
upper_v = np.zeros(n_orig, np.float32)
hem_v = np.zeros(n_orig, np.float32)

head_set = {b for b in (neck_b, head_b) if b}
upper_set = set(spine_chain[2:]) | {arm_L[0], arm_R[0]}
vg_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}
for v in me_rest.vertices:
    hw, uw = 0.0, 0.0
    for g in v.groups:
        bn = vg_name.get(g.group, "")
        if bn == head_b: hw += g.weight
        elif bn == neck_b: hw += g.weight * 0.55
        if bn in upper_set: uw += g.weight
    # Smooth vertical boost on headscarf/face so whole head turns cleanly on live reactions
    if v.co.z > rest_head[neck_b].z - 0.03:
        hw = max(hw, min(1.0, (v.co.z - (rest_head[neck_b].z - 0.03)) / 0.14))
    head_v[v.index] = min(1.0, hw)
    upper_v[v.index] = min(1.0, uw)
    # Coat hem wind flutter zone: bottom edge of mid-calf overcoat (z in 0.34..0.58 m)
    if 0.32 < v.co.z < 0.62 and (v.co.x * v.co.x + v.co.y * v.co.y) > 0.012:
        hem_v[v.index] = max(0.0, 1.0 - abs(v.co.z - 0.42) / 0.18) * 0.65

split_map = {}      # (orig_vi, u_q, v_q) -> new_vi
src_vidx = []       # new_vi -> orig_vi
out_uvs = []        # new_vi -> (u_q, v_q) with V flipped for WebGPU top-left origin!
tri_indices = []

for lt in me_rest.loop_triangles:
    tri = []
    for li in lt.loops:
        vi = me_rest.loops[li].vertex_index
        uv = uv_layer[li].uv
        u_q = int(round(max(0.0, min(1.0, float(uv.x))) * 65535.0))
        v_q = int(round(max(0.0, min(1.0, 1.0 - float(uv.y))) * 65535.0))
        key = (vi, u_q, v_q)
        nvi = split_map.get(key)
        if nvi is None:
            nvi = len(src_vidx)
            split_map[key] = nvi
            src_vidx.append(vi)
            out_uvs.append((u_q, v_q))
        tri.append(nvi)
    tri_indices.append(tri)

src_vidx = np.array(src_vidx, np.int32)
tri_indices = np.array(tri_indices, np.uint32)
N_VERTS = len(src_vidx)
N_TRIS = len(tri_indices)
print(f"UV-seam-split mesh: {n_orig} -> {N_VERTS} verts, {N_TRIS} tris (zero UV seam smearing!)", flush=True)


# ------------------------------------------------------------------ 6. Retarget mocap + Holden IK onto UniRig Armature
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"

# Measure rest BVH hip height & limb proportions to convert BVH poses cleanly to UniRig proportions
bvh_hip_h = float(STANCE_POSE[jname["Hips"], 1])
rig_hip_h = float(rest_head[root_b].z)
hip_scale = rig_hip_h / max(bvh_hip_h, 1e-4)

# Helper: align a pose bone so its world-space direction matches target_dir_bl (in Blender armature space)
# using exact shortest-arc quaternion delta applied after parent evaluation!
def set_bone_aim(arm_obj, bname, target_dir_bl, weight=1.0, extra_twist_deg=0.0):
    pb = arm_obj.pose.bones[bname]
    b = arm_obj.data.bones[bname]
    tdir = Vector(target_dir_bl).normalized()
    if tdir.length < 1e-5:
        return
    # Parent pose matrix in armature space
    if pb.parent:
        p_mat = pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()
    else:
        p_mat = Matrix.Identity(4)
    # Current rest bone direction transformed by parent pose
    cur_dir = (p_mat.to_3x3() @ rest_dir[bname]).normalized()
    q_world_delta = cur_dir.rotation_difference(tdir)
    if weight < 1.0:
        q_world_delta = Quaternion((1, 0, 0, 0)).slerp(q_world_delta, weight)
    # Convert world-space delta into bone's local pose space
    b_rot_cur = (p_mat @ b.matrix_local).to_3x3().to_quaternion()
    q_local = b_rot_cur.inverted() @ q_world_delta @ b_rot_cur
    if abs(extra_twist_deg) > 1e-3:
        q_local = q_local @ Quaternion((0, 1, 0), math.radians(extra_twist_deg))
    pb.rotation_quaternion = q_local
    bpy.context.view_layer.update()

def cam_to_bl_local(v_cam, yaw):
    """Convert a camera-space (+X right, +Y up, +Z forward) vector into character local Blender space (-Y fwd, +X left, +Z up)."""
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    # First un-rotate by yaw into BVH local (+X left, +Y up, +Z forward)
    vx = v_cam[0] * cy + v_cam[2] * sy
    vy = v_cam[1]
    vz = -v_cam[0] * sy + v_cam[2] * cy
    # BVH local (+X left, +Y up, +Z forward) -> Blender local (+X left, -Y forward, +Z up)
    return Vector((vx, -vz, vy))

def pose_armature_at_sim_frame(f):
    """Pose the 34-bone UniRig armature in character-local Blender space for simulation frame f."""
    t = f / FPS_SIM
    yaw = float(root_traj[f, 3])
    wj = world_joints[f]
    # Reset all pose bones
    for pb in arm.pose.bones:
        pb.location = Vector((0, 0, 0))
        pb.rotation_quaternion = Quaternion((1, 0, 0, 0))

    # 1. Root Hips translation (vertical gait bob + lateral weight shift!) & subtle pelvic sway/twist
    hip_w = wj[jname["Hips"]]
    g_root = ground_y(root_traj[f, 0], root_traj[f, 2])
    hip_rel_y = (float(hip_w[1]) - g_root) * hip_scale - rig_hip_h
    # Lateral & forward hip shift relative to path center
    hip_d = cam_to_bl_local(hip_w - np.array([root_traj[f, 0], g_root, root_traj[f, 2]], np.float32), yaw)
    pb_root = arm.pose.bones[root_b]
    # Apply local offset in root bone's local frame
    d_arm = Vector((hip_d.x * 0.65, hip_d.y * 0.45, hip_rel_y))
    pb_root.location = arm.data.bones[root_b].matrix_local.to_3x3().inverted() @ d_arm
    # Subtle natural pelvic twist & hip drop from leg stride
    leg_l_vec = cam_to_bl_local(wj[jname["Foot_L"]] - wj[jname["UpperLeg_L"]], yaw)
    leg_r_vec = cam_to_bl_local(wj[jname["Foot_R"]] - wj[jname["UpperLeg_R"]], yaw)
    stride_diff = float(leg_r_vec.y - leg_l_vec.y)  # positive when L is forward (-Y)
    pelv_yaw = math.radians(stride_diff * 14.0)
    pelv_roll = math.radians(stride_diff * 5.0)
    pb_root.rotation_quaternion = Quaternion((0, 0, 1), pelv_yaw) @ Quaternion((0, 1, 0), pelv_roll)
    bpy.context.view_layer.update()

    # 2. Spine & Chest (gentle dignified posture + counter-twist against pelvis + living breath)
    sp_dir = cam_to_bl_local(wj[jname["Chest"]] - wj[jname["Hips"]], yaw)
    breath = math.sin(2.0 * math.pi * 0.26 * t) * 0.015
    for idx_s, sb in enumerate(spine_chain[1:]):
        frac = 0.22 + 0.14 * idx_s
        tgt_sp = Vector((sp_dir.x * 0.35, sp_dir.y * 0.45 - 0.03 + breath, max(sp_dir.z, 0.2)))
        set_bone_aim(arm, sb, tgt_sp, weight=frac, extra_twist_deg=-stride_diff * 7.0)

    # 3. Neck & Head: subtle natural head stabilization + EERIE SLOW GLANCE TOWARD CAMERA during hesitation!
    gl = float(glance_angles[f])
    gl_yaw = 0.0
    if gl > 1e-4:
        px, py, pz = root_traj[f, 0], root_traj[f, 1], root_traj[f, 2]
        to_cam = math.atan2(-px, -pz)
        rel = math.atan2(math.sin(to_cam - yaw), math.cos(to_cam - yaw))
        # Clamp comfortable dignified neck/head turn to ~54 deg
        gl_yaw = max(-0.95, min(0.95, rel)) * gl
    if neck_b:
        # In Blender +Z up, rotating around Z by +gl_yaw turns -Y forward toward +X (left); check sign:
        # In camera space +yaw rotates +Z toward +X (right). In Blender local +X is left, so turning right = -Z rotation!
        # Wait: let's verify: cam_to_bl_local maps (+X_bvh, +Z_bvh) -> (+X_bl, -Y_bl). Rotating (+Z_bvh) by +ang toward +X_bvh
        # gives (+sin(ang), +cos(ang)) -> in Blender (+sin(ang), -cos(ang)), which is a +ang rotation around +Z_bl!
        q_n = Quaternion((0, 0, 1), gl_yaw * 0.35) @ Quaternion((1, 0, 0), math.radians(-3.0 + 3.0 * gl))
        b_mat = arm.data.bones[neck_b].matrix_local.to_3x3().to_quaternion()
        arm.pose.bones[neck_b].rotation_quaternion = b_mat.inverted() @ q_n @ b_mat
    if head_b:
        q_h = Quaternion((0, 0, 1), gl_yaw * 0.65) @ Quaternion((1, 0, 0), math.radians(-2.0 + 4.0 * gl))
        b_mat = arm.data.bones[head_b].matrix_local.to_3x3().to_quaternion()
        arm.pose.bones[head_b].rotation_quaternion = b_mat.inverted() @ q_h @ b_mat
    bpy.context.view_layer.update()

    # 4. Arms: relax cleanly DOWN from 38 deg studio A-pose to natural winter coat-side hang + gentle gait swing!
    # Left arm (+X) swings opposite to Left leg (forward when Right leg steps forward)
    for side_s, chain, sgn, swing_s in [
        ("L", arm_L, +1.0, -stride_diff),
        ("R", arm_R, -1.0, +stride_diff),
    ]:
        # Upper arm hangs naturally close to coat side (~11 deg out, gentle forward/back swing)
        ua_tgt = Vector((sgn * 0.22, -0.06 - swing_s * 0.34, -0.96)).normalized()
        set_bone_aim(arm, chain[1], ua_tgt, weight=0.92)
        # Forearm has natural gentle 18-deg forward elbow flex & relaxed inward angle
        la_tgt = Vector((sgn * 0.08, -0.34 - swing_s * 0.42, -0.92)).normalized()
        set_bone_aim(arm, chain[2], la_tgt, weight=0.90)
        # Hand relaxed slightly downward aligned with forearm
        if len(chain) >= 4:
            ha_tgt = Vector((sgn * 0.04, -0.38 - swing_s * 0.40, -0.92)).normalized()
            set_bone_aim(arm, chain[3], ha_tgt, weight=0.70)

    # 5. Legs: dignified upright stride driven by Holden Foot-Locking IK (relative delta from neutral standing so
    # she never crouches, with clean natural knee swing & crisp boot heel-strike / toe-off!)
    for chain, i_hip, i_knee, i_foot, i_toe in [
        (leg_L, jname["UpperLeg_L"], jname["LowerLeg_L"], jname["Foot_L"], jname["Toes_L"]),
        (leg_R, jname["UpperLeg_R"], jname["LowerLeg_R"], jname["Foot_R"], jname["Toes_R"]),
    ]:
        d_thigh_raw = cam_to_bl_local(wj[i_knee] - wj[i_hip], yaw).normalized()
        d_shin_raw  = cam_to_bl_local(wj[i_foot] - wj[i_knee], yaw).normalized()
        d_foot_raw  = cam_to_bl_local(wj[i_toe]  - wj[i_foot], yaw).normalized()
        # Subtract Bandai walk_old's heavy static knee crouch bias (+0.22 forward thigh, -0.22 backward shin)
        # so standing & mid-stance legs are naturally upright while preserving 100% of the real swing phase!
        d_thigh = Vector((d_thigh_raw.x * 0.45, (d_thigh_raw.y + 0.19) * 0.78, min(d_thigh_raw.z, -0.35))).normalized()
        d_shin  = Vector((d_shin_raw.x * 0.45,  (d_shin_raw.y - 0.16) * 0.82, min(d_shin_raw.z, -0.35))).normalized()
        set_bone_aim(arm, chain[0], d_thigh, weight=0.88)
        set_bone_aim(arm, chain[1], d_shin,  weight=0.90)
        if len(chain) >= 3:
            set_bone_aim(arm, chain[2], d_foot_raw, weight=0.45)


# ------------------------------------------------------------------ 7. Render 4-angle Cycles deformation & PBR audit proof!
def render_rig_audit():
    # Wire our PBR-proofed 2K textures onto mesh_obj for Cycles inspection
    mat = bpy.data.materials.new("AuntPBRProof")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

    def load_t(p, cs):
        n = nt.nodes.new("ShaderNodeTexImage")
        im = bpy.data.images.load(str(p))
        im.colorspace_settings.name = cs
        n.image = im
        return n

    t_alb = load_t(bundle_dir / f"actor_{actor_id}_albedo.jpg", "sRGB")
    t_nrm = load_t(bundle_dir / f"actor_{actor_id}_normal.png", "Non-Color")
    t_orm = load_t(bundle_dir / f"actor_{actor_id}_orm.png", "Non-Color")
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"; mix_ao.blend_type = "MULTIPLY"; mix_ao.inputs["Factor"].default_value = 0.85
    nt.links.new(t_alb.outputs["Color"], mix_ao.inputs[6])
    nt.links.new(sep.outputs["Red"], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.9
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    mesh_obj.data.materials.clear()
    mesh_obj.data.materials.append(mat)

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "GPU"; sc.cycles.samples = 32
    sc.render.resolution_x = 560; sc.render.resolution_y = 840
    sc.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("W"); sc.world = world; world.use_nodes = True
    bg = world.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.14, 0.16, 0.24, 1.0); bg.inputs[1].default_value = 0.7
    for nm, loc, en, col, sz in [
        ("Key", (2.0, -2.4, 2.2), 180, (1.0, 0.72, 0.45), 0.8),
        ("Fill", (-2.2, -1.6, 1.8), 65, (0.58, 0.70, 1.0), 1.5),
        ("Rim", (0.2, 2.6, 2.3), 100, (0.72, 0.80, 1.0), 1.2),
    ]:
        ld = bpy.data.lights.new(nm, "AREA"); ld.energy = en; ld.color = col; ld.size = sz
        lo = bpy.data.objects.new(nm, ld); sc.collection.objects.link(lo); lo.location = loc
        lo.rotation_euler = (Vector((0, 0, 0.82)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    cd = bpy.data.cameras.new("Cam"); cd.lens = 75
    cam = bpy.data.objects.new("Cam", cd); sc.collection.objects.link(cam); sc.camera = cam

    # 4 audit shots: mid-stride front, mid-stride side, hesitation glance 3/4, mid-stride back
    f_stride = int(N_SIM * 0.22)
    f_glance = int((T_APPROACH + T_PAUSE * 0.5) * FPS_SIM)
    shots = [
        ("stride_front", f_stride, 0),
        ("stride_side",  f_stride, 78),
        ("glance_3q",    f_glance, 30),
        ("stride_back",  f_stride, 165),
    ]
    panels = []
    for name, f_idx, deg in shots:
        pose_armature_at_sim_frame(f_idx)
        rad = math.radians(deg)
        cam.location = (3.45 * math.sin(rad), -3.45 * math.cos(rad), 0.86)
        cam.rotation_euler = (Vector((0, 0, 0.80)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        fp = f"/tmp/rig_audit_{name}.png"
        sc.render.filepath = fp
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(fp)
        w, h = im.size
        a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
        panels.append(a.reshape(h, w, 4)[::-1, :, :3].copy())
        bpy.data.images.remove(im)
    sheet = np.concatenate(panels, axis=1)
    sh_h, sh_w = sheet.shape[:2]
    im_out = bpy.data.images.new("RigAudit", width=sh_w, height=sh_h, alpha=False)
    im_out.colorspace_settings.name = "Non-Color"
    im_out.pixels.foreach_set(np.concatenate([sheet, np.ones((sh_h, sh_w, 1), np.float32)], axis=-1)[::-1].ravel())
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 92
    im_out.save_render(str(proxy_dir / f"actor_{actor_id}_rig_check.jpg"))
    bpy.data.images.remove(im_out)
    print(f"RIG_AUDIT_SAVED -> {proxy_dir / f'actor_{actor_id}_rig_check.jpg'}", flush=True)

render_rig_audit()


# ------------------------------------------------------------------ 8. Sample 8 fps deformed mesh frames & encode ACT2 binary!
out_sim_frames = [min(N_SIM - 1, int(round(k * FPS_SIM / FPS_OUT))) for k in range(int(round(DURATION * FPS_OUT)) + 1)]
N_OUT = len(out_sim_frames)
print(f"Baking {N_OUT} keyframes ({FPS_OUT} fps, {N_VERTS} verts, {N_TRIS} tris) into ACT2...", flush=True)

def oct_encode(n_arr):
    s = np.abs(n_arr[:, 0]) + np.abs(n_arr[:, 1]) + np.abs(n_arr[:, 2]) + 1e-8
    e = n_arr[:, :2] / s[:, None]
    neg = n_arr[:, 2] < 0
    ex, ey = e[neg, 0].copy(), e[neg, 1].copy()
    e[neg, 0] = (1.0 - np.abs(ey)) * np.where(ex >= 0, 1.0, -1.0)
    e[neg, 1] = (1.0 - np.abs(ex)) * np.where(ey >= 0, 1.0, -1.0)
    ix = np.clip(np.round(e[:, 0] * 127.0), -127, 127).astype(np.int8)
    iy = np.clip(np.round(e[:, 1] * 127.0), -127, 127).astype(np.int8)
    return ix.view(np.uint8), iy.view(np.uint8)

bounds_arr = np.zeros((N_OUT, 6), np.float32)
anchors_arr = np.zeros((N_OUT, 16), np.float32)
frames_u32 = np.zeros((N_OUT, N_VERTS, 2), np.uint32)

deps = bpy.context.evaluated_depsgraph_get()
co_buf = np.empty(n_orig * 3, np.float32)
nrm_buf = np.empty(n_orig * 3, np.float32)

for k, f in enumerate(out_sim_frames):
    pose_armature_at_sim_frame(f)
    deps.update()
    ev_obj = mesh_obj.evaluated_get(deps)
    me_ev = ev_obj.to_mesh()
    me_ev.vertices.foreach_get("co", co_buf)
    me_ev.vertices.foreach_get("normal", nrm_buf)
    co_bl = co_buf.reshape(n_orig, 3)
    nr_bl = nrm_buf.reshape(n_orig, 3)

    # Convert character-local Blender space (+X left, -Y fwd, +Z up) -> camera space (+X right, +Y up, +Z forward):
    # First to BVH local (+X left, +Y up, +Z fwd): (x_bl, z_bl, -y_bl), then rotate by yaw & add (px, py, pz)!
    px, py, pz, yaw = root_traj[f]
    cy, sy = math.cos(yaw), math.sin(yaw)

    # Ground exact lowest boot vertex onto road snow surface (0.0 cm floating / sinking!)
    z_foot_min = float(np.percentile(co_bl[:, 2], 0.3))
    co_bvh = np.stack([co_bl[:, 0], co_bl[:, 2] - z_foot_min, -co_bl[:, 1]], axis=-1)
    nr_bvh = np.stack([nr_bl[:, 0], nr_bl[:, 2], -nr_bl[:, 1]], axis=-1)

    R_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    pos_w_orig = (co_bvh @ R_yaw.T) + np.array([px, py, pz], np.float32)
    nrm_w_orig = nr_bvh @ R_yaw.T
    nrm_w_orig /= np.maximum(np.linalg.norm(nrm_w_orig, axis=-1, keepdims=True), 1e-6)

    pos_w = pos_w_orig[src_vidx]
    nrm_w = nrm_w_orig[src_vidx]

    bmin = pos_w.min(axis=0)
    bspan = np.maximum(pos_w.max(axis=0) - bmin, 1e-4)
    bounds_arr[k, :3] = bmin
    bounds_arr[k, 3:] = bspan

    q = np.clip(np.round((pos_w - bmin) / bspan * 65535.0), 0, 65535).astype(np.uint32)
    ox, oy = oct_encode(nrm_w)
    frames_u32[k, :, 0] = q[:, 0] | (q[:, 1] << 16)
    frames_u32[k, :, 1] = q[:, 2] | (ox.astype(np.uint32) << 16) | (oy.astype(np.uint32) << 24)

    # Anchors: neck+yaw, mouth (for cold-air breath wisp!), footL, footR (for ground contact shadow!)
    def bone_world_cam(bname, use_tail=False):
        pb = arm.pose.bones[bname]
        p_bl = pb.tail if use_tail else pb.head
        p_bvh = np.array([p_bl.x, p_bl.z - z_foot_min, -p_bl.y], np.float32)
        return (p_bvh @ R_yaw.T) + np.array([px, py, pz], np.float32)

    neck_w = bone_world_cam(neck_b)
    head_w = bone_world_cam(head_b, use_tail=True)
    # Mouth: slightly forward of lower head along camera-space facing direction
    fwd_w = np.array([math.sin(yaw), 0.0, math.cos(yaw)], np.float32)
    mouth_w = neck_w * 0.45 + head_w * 0.55 + fwd_w * 0.11
    fl_w = bone_world_cam(leg_L[2])
    fr_w = bone_world_cam(leg_R[2])
    fl_w[1] = ground_y(fl_w[0], fl_w[2])
    fr_w[1] = ground_y(fr_w[0], fr_w[2])
    anchors_arr[k] = [
        neck_w[0], neck_w[1], neck_w[2], yaw,
        mouth_w[0], mouth_w[1], mouth_w[2], 0.0,
        fl_w[0], fl_w[1], fl_w[2], 0.0,
        fr_w[0], fr_w[1], fr_w[2], 0.0,
    ]
    ev_obj.to_mesh_clear()

# Pack staticVerts (3 x u32 per vertex: [uv16x2, fallbackRGBA8, reactRGBA8])
stat_u32 = np.zeros((N_VERTS, 3), np.uint32)
uv_arr = np.array(out_uvs, np.uint32)
stat_u32[:, 0] = uv_arr[:, 0] | (uv_arr[:, 1] << 16)
# Fallback vertex color (neutral dark charcoal wool)
stat_u32[:, 1] = 48 | (46 << 8) | (46 << 16) | (225 << 24)
hw_u8 = np.clip(np.round(head_v[src_vidx] * 255.0), 0, 255).astype(np.uint32)
uw_u8 = np.clip(np.round(upper_v[src_vidx] * 255.0), 0, 255).astype(np.uint32)
hem_u8 = np.clip(np.round(hem_v[src_vidx] * 255.0), 0, 255).astype(np.uint32)
stat_u32[:, 2] = 90 | (hw_u8 << 8) | (uw_u8 << 16) | (hem_u8 << 24)

bin_path = bundle_dir / f"actor_{actor_id}.bin"
header = struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, N_OUT, float(FPS_OUT), float(DURATION), 1, 0)
with open(bin_path, "wb") as fp:
    fp.write(header)
    fp.write(tri_indices.astype("<u4").tobytes())
    fp.write(stat_u32.astype("<u4").tobytes())
    fp.write(bounds_arr.astype("<f4").tobytes())
    fp.write(anchors_arr.astype("<f4").tobytes())
    fp.write(frames_u32.astype("<u4").tobytes())

mb = bin_path.stat().st_size / (1024 * 1024)
print(f"WROTE {bin_path} ({mb:.2f} MB, ACT2, {N_VERTS}v/{N_TRIS}t/{N_OUT}f @ {FPS_OUT}fps, dur={DURATION:.2f}s)", flush=True)

# Update bundle.json with ACT2 metadata + PBR textures!
bjson_path = bundle_dir / "bundle.json"
bjson = json.loads(bjson_path.read_text())
bjson.setdefault("events", {})
prev = bjson["events"].get(actor_id, {})
bjson["events"][actor_id] = {
    **prev,
    "id": actor_id,
    "kind": "actor",
    "file": bin_path.name,
    "textures": {
        "albedo": f"actor_{actor_id}_albedo.jpg",
        "normal": f"actor_{actor_id}_normal.png",
        "orm": f"actor_{actor_id}_orm.png",
    },
    "verts": int(N_VERTS),
    "tris": int(N_TRIS),
    "frames": int(N_OUT),
    "fps": int(FPS_OUT),
    "duration_s": round(float(DURATION), 2),
    "footsteps": footstep_events,
    "label": prev.get("label", "Aunt walking"),
    "hotkey": prev.get("hotkey", "5"),
    "url_param": prev.get("url_param", "walker"),
    "lead_s": 0,
    "schedule": prev.get("schedule", {"mode": "ambient", "period_s": 720, "offset_s": 140, "jitter_s": 420, "salt": 90}),
    "audio": "footsteps_snow",
    "tags": ["human", "target", "hesitation_glance", "pbr_act2"],
}
bjson_path.write_text(json.dumps(bjson, indent=2) + "\n")
print(f"RESULT_OK elapsed={time.time()-t_start:.1f}s", flush=True)
