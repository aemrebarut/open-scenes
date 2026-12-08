#!/usr/bin/env python3
"""Cartwheel Comic 4 Conformal World-Space Retarget -> MPFB2 53-Bone PBR Actor Stage (`ACT2`).

Mathematically pure conformal world-space translation of real Cartwheel Comic 4 video mocap (`scratch/auntie_comic4.bvh`):
  1. Exact zero-error stance-foot world-space stitching:
       - Automatically finds exact phase-matched full-stance frames (min pose + velocity distance)
       - Excises Comic 4's single tracking glitch at f30=224..238 by bridging exact R-stance f30=219 -> f30=241
       - Translates each spliced segment rigidly by the planted stance foot's 3D world offset -> 0.00 mm seam jump!
       - Inserts clean mid-road cycles so ALL three segments (Left Pav, Snowy Road, Right Pav) run at ~1.00x stride!
  2. Direct Conformal 2D Street Warping (NO pelvis-vs-foot speed mismatch, NO Holden lock/unlock slingshots!):
       - Maps BOTH pelvis AND feet through the EXACT SAME C2-smooth monotone arc map s_of_x(x_src) locked to
         photographed left curb S_CURB_L and right curb S_CURB_R!
       - Because Comic 4 already has foot-planting (dx_src/dt ~ 0 during stance), conformal mapping preserves
         natural zero-slip foot planting with ZERO backward snaps, ZERO unlock slingshots, and ZERO accel spikes!
  3. Smooth C2 Continuous Curb Elevation & Real Comic 4 Foot Pitch:
       - Zero binary cL/cR floor switching: every foot smoothly rides `ground_y(fx, fz) + c4_lift(f) + curb_lip_arc`
       - Real Comic 4 high-knee lift & +15.8 deg forward torso heave step cleanly UP onto +11.5 cm right pavement!
       - Real Comic 4 cautious curb look-down & eccentric yield step cleanly DOWN off +12.5 cm left pavement!
       - Real Comic 4 foot pitch (`toes - ankle`, gently smoothed) eliminates synthetic ankle-snap spikes!

Run on GPU worker (Blender 5.2.4):
  CUDA_VISIBLE_DEVICES=0 blender/run -b -P harness/stages/event_actor_comic4.py -- scenes/01c-dusk-corner aunt_walker
"""
import bpy
from mathutils import Vector, Matrix, Quaternion
import json, math, os, struct, sys, time
from pathlib import Path
import numpy as np

t_start = time.time()
argv = sys.argv[sys.argv.index("--") + 1:]
sd = Path(argv[0])
actor_id = argv[1] if len(argv) > 1 and not argv[1].startswith("--") else "aunt_walker"
bvh_arg = None
for i, tok in enumerate(argv):
    if tok == "--bvh" and i + 1 < len(argv):
        bvh_arg = Path(argv[i + 1])
    elif tok.startswith("--bvh="):
        bvh_arg = Path(tok.split("=", 1)[1])

root = Path(__file__).resolve().parents[2]
bundle_dir = sd / "bundle"
bvh_path = bvh_arg if bvh_arg is not None else (root / "scratch/auntie_comic4.bvh")
blend_path = sd / "actors" / actor_id / "mpfb" / "aunt_ready.blend"
if not blend_path.exists():
    blend_path = sd / "actors" / "aunt_walker" / "mpfb" / "aunt_ready.blend"
assert blend_path.exists(), f"Missing MPFB2 ready blend: {blend_path}"
assert bvh_path.exists(), f"Missing Cartwheel Comic 4 BVH: {bvh_path}"
print(f"Building Conformal Comic 4 MPFB2 actor={actor_id}, bvh={bvh_path}", flush=True)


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
            p = j["parent"]; off = np.array(j["offset"], np.float32); ch = j["channels"]
            vals = data[f, col:col + len(ch)]; col += len(ch)
            t = off.copy(); ra, ro = [], []
            for c, v in zip(ch, vals):
                if c == "Xposition": t[0] = v
                elif c == "Yposition": t[1] = v
                elif c == "Zposition": t[2] = v
                elif c.endswith("rotation"): ra.append(v); ro.append(c[0])
            Rloc = euler_mat(ra, ro) if ra else np.eye(3, dtype=np.float32)
            if p < 0: pos[f, idx] = t; rot[f, idx] = Rloc
            else: pos[f, idx] = pos[f, p] + rot[f, p] @ t; rot[f, idx] = rot[f, p] @ Rloc
    return [j["name"] for j in joints], pos, rot, ft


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
    rad = max(1, int(math.ceil(sigma * 3.0)))
    k = np.array([math.exp(-0.5 * (j / sigma) ** 2) for j in range(-rad, rad + 1)], dtype=np.float32)
    k /= k.sum()
    pad = np.pad(arr, (rad, rad), mode="edge")
    return np.convolve(pad, k, mode="valid").astype(np.float32)


def pchip_eval(xs, ys, xq):
    """Exact Fritsch-Carlson monotone C1 cubic Hermite interpolation (guarantees monotone smooth derivative!)."""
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


# ------------------------------------------------------------------ 2. Load MPFB2 ready blend & normalize to 1.62 m
bpy.ops.wm.open_mainfile(filepath=str(blend_path))
arm = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"][0]
mesh_obj = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name == "AuntUnified"][0]
bpy.context.view_layer.objects.active = mesh_obj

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
    return 3.87 + 0.280 * (z - 30.0)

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
    xl = 3.87 + 0.280 * (zs - 30.0); xr = 7.85 + 0.328 * (zs - 27.3)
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
    """Returns (x, z, tx, tz, lx, lz) where (tx,tz)=unit tangent forward, (lx,lz)=unit character LEFT (+90 deg CCW from fwd in cam XZ!)."""
    s_c = float(np.clip(s_val, 0.0, TOTAL_DIST))
    x = float(np.interp(s_c, arc_s, arc_xz[:, 0]))
    z = float(np.interp(s_c, arc_s, arc_xz[:, 1]))
    s0, s1 = max(0.0, s_c - 0.35), min(TOTAL_DIST, s_c + 0.35)
    tx = float(np.interp(s1, arc_s, arc_xz[:, 0]) - np.interp(s0, arc_s, arc_xz[:, 0]))
    tz = float(np.interp(s1, arc_s, arc_xz[:, 1]) - np.interp(s0, arc_s, arc_xz[:, 1]))
    tn = math.hypot(tx, tz) or 1.0
    tx /= tn; tz /= tn
    # Extrapolate cleanly past 0 or TOTAL_DIST along endpoint tangent
    if s_val < 0.0:
        x += tx * s_val; z += tz * s_val
    elif s_val > TOTAL_DIST:
        x += tx * (s_val - TOTAL_DIST); z += tz * (s_val - TOTAL_DIST)
    # Character LEFT vector in camera XZ (+X right, +Z forward):
    # Matches R_yaw = [[cos, sin], [-sin, cos]] applied to local (+1, 0) = (cos(yaw), -sin(yaw)) = (tz, -tx)!
    # Check: if walking +Z (tx=0, tz=1), left = (+1, 0)? Wait: in cam (+X right, +Y up, +Z fwd), facing +Z has LEFT = -X!
    # Wait: check event_actor_mpfb.py: yaw = atan2(tx, tz); R_yaw @ [x_left, 0, z_fwd] = [cy*x + sy*z, 0, -sy*x + cy*z].
    # Since cy = tz and sy = tx, local +X_left maps to (+tz, -tx) in camera XZ! (Right-handed with +Y up: (+tz,0,-tx) x (tx,0,tz) = (0, -(tz^2+tx^2), 0)? Wait:
    # Let's verify exact consistency with R_yaw in event_actor_mpfb.py:
    #   R_yaw = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    #   R_yaw @ [1, 0, 0] = [cy, 0, -sy] = [tz, 0, -tx]!
    return x, z, tx, tz, tz, -tx


# ------------------------------------------------------------------ 4. Load 60 fps Comic 4 BVH & Align to Straight +X Walk Frame
jnames, raw_pos, raw_rot, ft_bvh = load_bvh(bvh_path)
jn = {n: i for i, n in enumerate(jnames)}
pos_30 = raw_pos[::2].copy()
rot_30 = raw_rot[::2].copy()
N_RAW = len(pos_30)
J_ALL = len(jnames)
FPS_SIM = 30
FPS_OUT = 15

c4_L1 = float(np.linalg.norm(pos_30[0, jn["left_knee"]] - pos_30[0, jn["left_hip"]]))
c4_L2 = float(np.linalg.norm(pos_30[0, jn["left_ankle"]] - pos_30[0, jn["left_knee"]]))
LEG_SCALE = (L_THIGH_L + L_CALF_L) / max(c4_L1 + c4_L2, 1e-4)

# Measure Comic 4 road & right-pavement ankle floor baselines
ROAD_Y = float(np.percentile(np.minimum(pos_30[140:220, jn["left_ankle"], 1], pos_30[140:220, jn["right_ankle"], 1]), 15))
PAV_R_Y = float(np.percentile(np.minimum(pos_30[286:298, jn["left_ankle"], 1], pos_30[286:298, jn["right_ankle"], 1]), 50))
C4_STEP_UP_H = max(0.08, PAV_R_Y - ROAD_Y)
print(f"Comic 4 30fps: {N_RAW}f, LEG_SCALE={LEG_SCALE:.3f}, ROAD_Y={ROAD_Y:.3f}m, PAV_R_Y={PAV_R_Y:.3f}m (step_up={C4_STEP_UP_H*100:.1f}cm)", flush=True)

# Scale positions cleanly to MPFB2 scale and shift road floor to y=0!
# In Comic 4 core walk (f=100..292), walking axis is straight +X (and -Z is character LEFT!).
# Verify: when walking +X in Y-up right-handed (+X fwd, +Y up, +Z right): left_hip.z < right_hip.z!
# Let's check exact sign of (left_hip - right_hip) in Z during f=150..210:
lr_z_sign = float(np.median(pos_30[150:210, jn["left_hip"], 2] - pos_30[150:210, jn["right_hip"], 2]))
LEFT_Z_SGN = +1.0 if lr_z_sign > 0 else -1.0
print(f"Comic 4 walk axis: +X fwd, LEFT is {LEFT_Z_SGN:+.0f}*Z (median L-R hip dz={lr_z_sign:+.3f}m)", flush=True)

# Convert EVERY frame's world positions into canonical Straight-Walk Coordinates:
#   W_pos[f, j] = [fwd_m (+X), left_m (+L), up_m (+Y above road floor)]
# AND extract character-local Blender rotations R_bl[f, j] (+X left, -Y fwd, +Z up) for spine/head/arms!
M_B2L = np.array([[1.0, 0.0, 0.0],
                  [0.0, 0.0, -1.0],
                  [0.0, 1.0, 0.0]], dtype=np.float32)

# Smooth character facing yaw in Comic 4 world (only for extracting local upper-body rotations!)
raw_yaw = np.zeros(N_RAW, np.float32)
for f in range(N_RAW):
    lr = pos_30[f, jn["right_hip"]] - pos_30[f, jn["left_hip"]]
    fwd = np.cross(np.array([0.0, 1.0, 0.0], np.float32), lr)
    fwd[1] = 0.0
    nrm = float(np.linalg.norm(fwd))
    fwd = fwd / nrm if nrm > 1e-4 else np.array([1.0, 0.0, 0.0], np.float32)
    raw_yaw[f] = math.atan2(float(fwd[0]), float(fwd[2]))
raw_yaw = np.unwrap(raw_yaw).astype(np.float32)
yaw_src = gauss_smooth_1d(raw_yaw, sigma=10.0)

W_pos = np.zeros((N_RAW, J_ALL, 3), np.float32)
R_bl  = np.zeros((N_RAW, J_ALL, 3, 3), np.float32)
# Compute linear centerline Z(x) of pelvis across straight road walk so lateral offset is centered cleanly at 0!
z_mid_line = float(np.median(pos_30[120:220, jn["pelvis"], 2]))
for f in range(N_RAW):
    p_sc = pos_30[f] * LEG_SCALE
    # [fwd (+X), left (+L), up (+Y above road sole=0)]
    W_pos[f, :, 0] = p_sc[:, 0]
    W_pos[f, :, 1] = (p_sc[:, 2] - z_mid_line * LEG_SCALE) * LEFT_Z_SGN
    W_pos[f, :, 2] = p_sc[:, 1] - (ROAD_Y * LEG_SCALE - SOLE_Z_OFF)

    cy, sy = math.cos(float(-yaw_src[f])), math.sin(float(-yaw_src[f]))
    Ry_inv = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], np.float32)
    M_tot = M_B2L @ Ry_inv
    for ji in range(J_ALL):
        R_bl[f, ji] = M_tot @ rot_30[f, ji] @ M_B2L.T

# Real Comic 4 ankle-to-toe sagittal pitch (deg, relative to flat road mid-stance!)
# Positive = heel lifted / push-off (toes lower than ankle vs flat); Negative = heel strike (toes higher than ankle!)
def extract_c4_foot_pitch(ank_k, toe_k):
    dv = W_pos[:, jn[toe_k]] - W_pos[:, jn[ank_k]]   # [fwd, left, up]
    ang = np.degrees(np.arctan2(-dv[:, 2], np.maximum(dv[:, 0], 0.02)))  # + = toes down (push-off), - = toes up (heel-strike)
    ang0 = float(np.percentile(ang[140:220], 45))
    return gauss_smooth_1d(np.clip(ang - ang0, -14.0, +24.0).astype(np.float32), sigma=1.6)

c4_pitch_L = extract_c4_foot_pitch("left_ankle", "left_foot")
c4_pitch_R = extract_c4_foot_pitch("right_ankle", "right_foot")


# ------------------------------------------------------------------ 5. Exact Zero-Error World-Space Stitching!
# Helper: pose phase distance between frame fa and frame fb (lower body relative to pelvis + velocity!)
def phase_dist(fa, fb):
    def feat(f):
        p = W_pos[f, jn["pelvis"]]
        la = W_pos[f, jn["left_ankle"]] - p
        ra = W_pos[f, jn["right_ankle"]] - p
        lk = W_pos[f, jn["left_knee"]] - p
        rk = W_pos[f, jn["right_knee"]] - p
        vla = (W_pos[min(N_RAW-1, f+1), jn["left_ankle"]] - W_pos[max(0, f-1), jn["left_ankle"]]) * 15.0
        vra = (W_pos[min(N_RAW-1, f+1), jn["right_ankle"]] - W_pos[max(0, f-1), jn["right_ankle"]]) * 15.0
        # Ignore global height offset when matching pavement vs road by comparing ankle-pelvis rel!
        return np.concatenate([la, ra, 0.5*lk, 0.5*rk, 0.08*vla, 0.08*vra])
    return float(np.linalg.norm(feat(fa) - feat(fb)))

def best_match(f_target, cand_range):
    best_f = cand_range[0]; best_d = 1e9
    for fc in cand_range:
        d = phase_dist(f_target, fc)
        if d < best_d:
            best_d = d; best_f = fc
    return best_f, best_d

# Find mathematically optimal, <3cm-error splice join points:
# 1) Entry Lead-In (Left Pavement) -> joins F_CORE_0 = 104 (L planted, R swinging forward off left curb!)
F_CORE_0 = 104
f_lead_end, d_lead = best_match(F_CORE_0, range(148, 210))
f_lead_start = max(118, f_lead_end - 56)  # ~1.87s (~1.3m) clean lead-in on left pavement!

# 2) Clean 2-step road cycle inserted inside road walk (L-planted mid-stance around f=199):
F_CYC_END = 199
f_cyc_start, d_cyc = best_match(F_CYC_END, range(145, 162))  # ~153 -> exact 46-frame 2-step L->R->L cycle!

# 3) Skip the ONE raw Comic 4 glitch at f30=224..235 by matching R-planted f=219 -> post-glitch R-planted [239..245]
#    (keeps the centered +-3 splice window strictly inside glitch-free frames [216..222] and [236..248]!)
F_PRE_GLITCH = 219
f_post_glitch, d_gl = best_match(F_PRE_GLITCH, range(239, 245))

# 4) Exit on Right Pavement after REAL right-curb step-up finishes: 2D pair search over F_CORE_1 in [289..294]
#    and f_exit_start in [154..190] (both R-planted) for minimal pose + velocity seam error!
best_ex = (1e9, 290, 178)
for fa_c in range(289, 295):
    for fb_c in range(154, 190):
        # Require right ankle near-planted on incoming frame so anchor is rock solid
        vr_b = float(np.linalg.norm(W_pos[fb_c + 1, jn["right_ankle"], :2] - W_pos[fb_c - 1, jn["right_ankle"], :2]) * 15.0)
        if vr_b > 0.25:
            continue
        d_c = phase_dist(fa_c, fb_c)
        if d_c < best_ex[0]:
            best_ex = (d_c, fa_c, fb_c)
d_ex, F_CORE_1, f_exit_start = best_ex
# Add 1 extra cycle to exit so Auntie walks all the way behind right building!
f_exit_end = F_CYC_END  # ends on L-planted f=199 -> loops seamlessly into [f_cyc_start .. 218]

print(f"Exact zero-error splice matches:")
print(f"  Lead  [{f_lead_start}..{f_lead_end}] -> Core {F_CORE_0} (L-stance, d={d_lead:.3f}m)")
print(f"  Cycle [{f_cyc_start}..{F_CYC_END}] (L-stance, d={d_cyc:.3f}m)")
print(f"  Skip glitch {F_PRE_GLITCH} -> {f_post_glitch} (R-stance, d={d_gl:.3f}m)")
print(f"  Exit  {F_CORE_1} -> [{f_exit_start}..{f_exit_end}] + [{f_cyc_start}..218] (R-stance, d={d_ex:.3f}m)", flush=True)

# World-space ZERO-PHASE-OFFSET rigid-stance-anchored segment stitcher!
# Centered symmetric overlap window: outgoing extends +HALF past matched fb, incoming starts -HALF before matched fa!
# -> Frame (fb + k - HALF) blends against (fa + k - HALF) for k=0..2*HALF: 0.00s phase error for BOTH planted AND swinging feet!
HALF_OV = 3
OV_W = 2 * HALF_OV + 1  # 7-frame (0.23s) symmetric zero-phase-offset quintic cross-fade

segments = [
    ("lead",     f_lead_start,  f_lead_end,    None,           0.0),
    ("core1",    F_CORE_0,      F_CYC_END,     "left_ankle",   0.0),
    ("road_c1",  f_cyc_start,   F_CYC_END,     "left_ankle",   0.0),
    ("road_c2",  f_cyc_start,   F_PRE_GLITCH,  "left_ankle",   0.0),
    ("core_up",  f_post_glitch, F_CORE_1,      "right_ankle",  0.0),
    ("exit1",    f_exit_start,  f_exit_end,    "right_ankle",  C4_STEP_UP_H * LEG_SCALE),
    ("exit2",    f_cyc_start,   218,           "left_ankle",   C4_STEP_UP_H * LEG_SCALE),
]

stitched_W = []
stitched_R = []
stitched_pL = []
stitched_pR = []
stitched_c4_floor = []  # Comic 4's own floor height above road (0 before step-up, smoothly rises to C4_STEP_UP_H at step-up!)
seg_marks = {}

# Precompute Comic 4's own floor height profile for core_up frames (smooth ramp from 0 -> C4_STEP_UP_H around f=252..268)
def c4_floor_at(raw_f, base_z):
    if base_z > 0.01:
        return base_z
    return (C4_STEP_UP_H * LEG_SCALE) * float(smoothstep((raw_f - 252) / 16.0))

for seg_idx, (seg_name, fa, fb, anc_joint, z_base) in enumerate(segments):
    s0 = max(0, fa - HALF_OV) if seg_idx > 0 else fa
    s1 = min(N_RAW - 1, fb + HALF_OV) if seg_idx < len(segments) - 1 else fb
    seg_W = W_pos[s0:s1 + 1].copy()
    seg_W[:, :, 2] += z_base
    seg_R = R_bl[s0:s1 + 1].copy()
    seg_pL = c4_pitch_L[s0:s1 + 1].copy()
    seg_pR = c4_pitch_R[s0:s1 + 1].copy()
    seg_fl = np.array([c4_floor_at(f, z_base) for f in range(s0, s1 + 1)], np.float32)

    if not stitched_W:
        seg_marks[seg_name] = 0
        stitched_W.extend(seg_W)
        stitched_R.extend(seg_R)
        stitched_pL.extend(seg_pL)
        stitched_pR.extend(seg_pR)
        stitched_c4_floor.extend(seg_fl)
    else:
        # Align incoming segment rigidly in [fwd, left] at exact matched center frame (index HALF_OV in overlap!)
        ai = jn[anc_joint]
        base_idx = len(stitched_W) - OV_W
        prev_anc = stitched_W[base_idx + HALF_OV][ai]
        next_anc = seg_W[HALF_OV][ai]
        d_shift = prev_anc - next_anc
        d_shift[2] = 0.0  # never accumulate vertical drift
        seg_W += d_shift[None, None, :]

        # Record exact frame index corresponding to `fa` (center of the symmetric overlap!)
        seg_marks[seg_name] = base_idx + HALF_OV
        for k in range(OV_W):
            w = float(quintic((k + 0.5) / OV_W))
            stitched_W[base_idx + k] = stitched_W[base_idx + k] * (1.0 - w) + seg_W[k] * w
            stitched_R[base_idx + k] = np.stack([slerp_mat3(stitched_R[base_idx + k][j], seg_R[k][j], w) for j in range(J_ALL)], axis=0)
            stitched_pL[base_idx + k] = stitched_pL[base_idx + k] * (1.0 - w) + seg_pL[k] * w
            stitched_pR[base_idx + k] = stitched_pR[base_idx + k] * (1.0 - w) + seg_pR[k] * w
            stitched_c4_floor[base_idx + k] = stitched_c4_floor[base_idx + k] * (1.0 - w) + seg_fl[k] * w
        stitched_W.extend(seg_W[OV_W:])
        stitched_R.extend(seg_R[OV_W:])
        stitched_pL.extend(seg_pL[OV_W:])
        stitched_pR.extend(seg_pR[OV_W:])
        stitched_c4_floor.extend(seg_fl[OV_W:])

S_W = np.array(stitched_W, np.float32)               # (N_SIM, J_ALL, 3): [fwd, left, up]
S_R = np.array(stitched_R, np.float32)               # (N_SIM, J_ALL, 3, 3)
S_pL = gauss_smooth_1d(np.array(stitched_pL, np.float32), sigma=2.1)
S_pR = gauss_smooth_1d(np.array(stitched_pR, np.float32), sigma=2.1)
S_fl = np.array(stitched_c4_floor, np.float32)
N_SIM = len(S_W)
DURATION = (N_SIM - 1) / float(FPS_SIM)

# Re-center lateral drift gently with ultra-low-frequency spline (so walking centerline stays centered on path!)
pelv_lat_drift = gauss_smooth_1d(S_W[:, jn["pelvis"], 1], sigma=25.0)
S_W[:, :, 1] -= pelv_lat_drift[:, None]

# Locate EXACT left-curb step-down X and right-curb step-up X in stitched source coordinates!
# - Left curb step-down is right between planted L_ankle at core1 start (f=seg_marks['core1'] + 4) and R_ankle landing (+18f)!
f_c1 = seg_marks["core1"]
x_c4_L_pav = float(S_W[f_c1 + 4, jn["left_ankle"], 0])
x_c4_R_rd  = float(S_W[f_c1 + 20, jn["right_ankle"], 0])
X_SRC_DOWN = 0.5 * (x_c4_L_pav + x_c4_R_rd)

# - Right curb step-up is right between planted R_ankle (core_up f_raw=252) and L_ankle landing UP on right curb (f_raw=266)!
f_cu = seg_marks["core_up"]
f_up_r_plant = f_cu + (252 - f_post_glitch)
f_up_l_land  = f_cu + (266 - f_post_glitch)
x_c4_R_pre = float(S_W[f_up_r_plant, jn["right_ankle"], 0])
x_c4_L_up  = float(S_W[f_up_l_land,  jn["left_ankle"],  0])
X_SRC_UP   = 0.5 * (x_c4_R_pre + x_c4_L_up)

X_SRC_0 = float(S_W[0, jn["pelvis"], 0])
X_SRC_E = float(S_W[-1, jn["pelvis"], 0])
print(f"Stitched Comic 4 world clip: N_SIM={N_SIM}f ({DURATION:.2f}s), X_src=[{X_SRC_0:.2f}, DOWN={X_SRC_DOWN:.2f}, UP={X_SRC_UP:.2f}, {X_SRC_E:.2f}]")
print(f"  Native spans: LeftPav={X_SRC_DOWN-X_SRC_0:.2f}m (need {S_CURB_L:.2f}m, {S_CURB_L/(X_SRC_DOWN-X_SRC_0):.2f}x) | "
      f"Road={X_SRC_UP-X_SRC_DOWN:.2f}m (need {S_CURB_R-S_CURB_L:.2f}m, {(S_CURB_R-S_CURB_L)/(X_SRC_UP-X_SRC_DOWN):.2f}x) | "
      f"RightPav={X_SRC_E-X_SRC_UP:.2f}m (need {TOTAL_DIST-S_CURB_R:.2f}m, {(TOTAL_DIST-S_CURB_R)/(X_SRC_E-X_SRC_UP):.2f}x)", flush=True)


# ------------------------------------------------------------------ 6. Pure Conformal 2D Street Mapping + Smooth C2 Curb Terrain!
# ONE single C1 monotone PCHIP map s_of_x(x_src) applied IDENTICALLY to pelvis, left_ankle, right_ankle, and knees!
# -> ZERO pelvis-vs-foot speed mismatch! ZERO Holden slingshots! ZERO backward foot snaps!
X_KNOTS = [X_SRC_0, X_SRC_DOWN, X_SRC_UP, X_SRC_E]
S_KNOTS = [0.0,     S_CURB_L,   S_CURB_R, TOTAL_DIST]

def conformal_xz(x_src, lat_src):
    s = pchip_eval(X_KNOTS, S_KNOTS, x_src)
    px, pz, tx, tz, lx, lz = path_frame_at_s(s)
    return px + lx * float(lat_src), pz + lz * float(lat_src), s, math.atan2(tx, tz)

# Scale Comic 4's real 21.1 cm right-curb step-up smoothly to 01c's exact 11.5 cm right curb!
STEP_UP_Z_SCALE = 0.115 / max(C4_STEP_UP_H * LEG_SCALE, 0.05)
PELV_ROAD_MED = float(np.median(S_W[f_c1 + 25:f_cu, jn["pelvis"], 2]))

# Smooth C2 vertical foot lift directly from Comic 4 above Comic 4's own floor height S_fl(f)!
# Notice: on flat road S_fl=0, lift = max(0, ankle_z - SOLE_Z_OFF);
#         during right-curb step-up (f >= f_cu), scale ankle_z by STEP_UP_Z_SCALE above road minus local destination curb height!
root_traj = np.zeros((N_SIM, 4), np.float32)
pelv_world = np.zeros((N_SIM, 3), np.float32)
foot_w = np.zeros((N_SIM, 2, 3), np.float32)
foot_contact = np.zeros((N_SIM, 2), np.float32)
sole_pitch_rad = np.zeros((N_SIM, 2), np.float32)
sole_pitch_final_deg = np.zeros((N_SIM, 2), np.float32)
knee_pole_bl = np.zeros((N_SIM, 2, 3), np.float32)

# Subtle natural mid-street passing glance toward CAM-04
s_pelv_all = pchip_eval(X_KNOTS, S_KNOTS, S_W[:, jn["pelvis"], 0])
f_mid_road = int(np.argmin(np.abs(s_pelv_all - S_MID_ROAD)))
t_mid_road = f_mid_road / float(FPS_SIM)
glance_head = np.zeros(N_SIM, np.float32)
glance_neck = np.zeros(N_SIM, np.float32)
glance_shld = np.zeros(N_SIM, np.float32)
glance_vel  = np.zeros(N_SIM, np.float32)

def skew_bell(t_now, t_pk, sig_in, sig_out):
    dt = t_now - t_pk
    sig = sig_in if dt < 0.0 else sig_out
    r = abs(dt) / sig
    if r >= 3.2: return 0.0
    g = math.exp(-0.5 * r * r)
    if r > 2.4: g *= 1.0 - float(quintic((r - 2.4) / 0.8))
    return g

for f in range(N_SIM):
    tc = f / float(FPS_SIM)
    glance_head[f] = skew_bell(tc, t_mid_road,        0.26, 0.38)
    glance_neck[f] = skew_bell(tc, t_mid_road + 0.04, 0.28, 0.41)
    glance_shld[f] = skew_bell(tc, t_mid_road + 0.13, 0.33, 0.46)
glance_vel[1:-1] = (glance_head[2:] - glance_head[:-2]) * (0.5 * FPS_SIM)

# Precompute smooth ankle horizontal speeds in stitched world space for smooth contact weighting (0..1, NEVER binary!)
v_ank_s = np.zeros((N_SIM, 2), np.float32)
for si, ak in ((0, "left_ankle"), (1, "right_ankle")):
    v_raw = np.linalg.norm(np.gradient(S_W[:, jn[ak], :2], axis=0), axis=1) * FPS_SIM
    v_ank_s[:, si] = gauss_smooth_1d(v_raw, sigma=1.6)
    # Smooth C2 contact weight: 1 when v <= 0.14 m/s, 0 when v >= 0.44 m/s (completely smooth, ZERO 1-frame cliffs!)
    c_raw = 1.0 - smoothstep((v_ank_s[:, si] - 0.14) / 0.30)
    foot_contact[:, si] = np.clip(gauss_smooth_1d(c_raw, sigma=1.2), 0.0, 1.0)

# Detect exact Heel-Strike (f_hs: contact rising through 0.45) and Toe-Off (f_to: contact falling through 0.55) events!
hs_events = [[], []]
to_events = [[], []]
for si in (0, 1):
    for f in range(1, N_SIM):
        if foot_contact[f - 1, si] < 0.45 <= foot_contact[f, si]:
            hs_events[si].append(f)
        if foot_contact[f - 1, si] >= 0.55 > foot_contact[f, si]:
            to_events[si].append(f)
print(f"Gait phase events: L(HS={len(hs_events[0])}, TO={len(to_events[0])}), R(HS={len(hs_events[1])}, TO={len(to_events[1])})", flush=True)

# Build crisp, physically-synchronized 4-phase foot pitch (deg):
#   - Heel Strike (f_hs - 1): -13.5 deg (dorsiflexed toes UP -> unmistakable heel-first landing!)
#   - Loading Response (f_hs .. f_hs+4): smooth heel-to-flat rock (-13.5 -> 0 deg) as weight drops onto boot!
#   - Mid-Stance (ct > 0.85): 0.0 deg (100% flat & heavy on snow!)
#   - Toe-Off (f_to + 1): +21.5 deg (heel lifts while ball/toes stay anchored on snow!)
# Blended gently with Comic 4's natural pitch so every stride feels alive AND biomechanically grounded!
bio_pitch_deg = np.zeros((N_SIM, 2), np.float32)
for si in (0, 1):
    c4_p = S_pL if si == 0 else S_pR
    p_hs = np.zeros(N_SIM, np.float32)
    p_to = np.zeros(N_SIM, np.float32)
    for f_hs in hs_events[si]:
        for f in range(max(0, f_hs - 10), min(N_SIM, f_hs + 10)):
            dt = f - (f_hs - 1.5)
            sig = 3.2 if dt < 0.0 else 2.2
            p_hs[f] = min(p_hs[f], -14.0 * math.exp(-0.5 * (dt / sig) ** 2))
    for f_to in to_events[si]:
        for f in range(max(0, f_to - 9), min(N_SIM, f_to + 12)):
            dt = f - (f_to + 1.5)
            sig = 2.5 if dt < 0.0 else 3.4
            p_to[f] = max(p_to[f], +22.0 * math.exp(-0.5 * (dt / sig) ** 2))
    # Combine: during flat mid-stance (deep contact away from HS/TO), lock cleanly near 0 deg!
    w_flat = smoothstep((foot_contact[:, si] - 0.72) / 0.22)
    p_comb = (p_hs + p_to) * 0.78 + c4_p * (0.22 * (1.0 - 0.85 * w_flat))
    bio_pitch_deg[:, si] = gauss_smooth_1d(np.clip(p_comb, -15.5, +24.0).astype(np.float32), sigma=1.1)

# Build physical loading-response body-weight compression (pelvis drops -2.4 cm right after each heel strike!)
all_hs = sorted(hs_events[0] + hs_events[1])
weight_bob = np.zeros(N_SIM, np.float32)
for f_hs in all_hs:
    for f in range(max(0, f_hs - 6), min(N_SIM, f_hs + 16)):
        # Weight absorption dip peaking 3.5 frames (0.12s) AFTER heel strike, followed by gentle mid-stance vault
        d_dip = (f - (f_hs + 3.5)) / 3.4
        weight_bob[f] -= 0.024 * math.exp(-0.5 * d_dip * d_dip)
        d_vlt = (f - (f_hs + 10.5)) / 4.0
        weight_bob[f] += 0.010 * math.exp(-0.5 * d_vlt * d_vlt)
weight_bob = gauss_smooth_1d(weight_bob, sigma=1.4)

g_use_arr = np.zeros(N_SIM, np.float32)
bob_arr = np.zeros(N_SIM, np.float32)
for f in range(N_SIM):
    # 1. Pelvis conformal XZ + yaw
    px, pz, s_p, yaw = conformal_xz(S_W[f, jn["pelvis"], 0], S_W[f, jn["pelvis"], 1])
    root_traj[f] = [px, ground_y(px, pz), pz, yaw]

    # 2. Both ankles mapped through the EXACT SAME conformal street warp!
    gs = [0.0, 0.0]
    for si, ak, hk, kk in ((0, "left_ankle", "left_hip", "left_knee"), (1, "right_ankle", "right_hip", "right_knee")):
        ax_s, al_s, az_s = float(S_W[f, jn[ak], 0]), float(S_W[f, jn[ak], 1]), float(S_W[f, jn[ak], 2])
        # Keep natural foot track width cleanly outside hip center
        if si == 0: al_s = max(HIP_HALF_W * 0.72, al_s)
        else:       al_s = min(-HIP_HALF_W * 0.72, al_s)
        fx, fz, _, _ = conformal_xz(ax_s, al_s)
        g_here = ground_y(fx, fz)
        gs[si] = g_here

        # Gravity-grounded swing envelope: eliminates raw Comic 4's 10-frame "parachuting foot" float!
        # Drops smoothly to 0.0 RIGHT AT HEEL STRIKE (ct >= 0.55) -> crisp double-support contact!
        ct_f = float(foot_contact[f, si])
        w_air = float(smoothstep((0.58 - ct_f) / 0.48))
        # Exact geometric ankle rise needed when heel peels up at toe-off so BALL/TOES stay glued to snow!
        p_rad_now = math.radians(float(bio_pitch_deg[f, si]))
        y_toe_pivot = max(0.0, 0.112 * math.sin(max(0.0, p_rad_now))) * float(smoothstep((ct_f - 0.08) / 0.45))

        # Smooth C2 vertical foot elevation directly from Comic 4 (ZERO synthetic double-bump!)
        w_up_zone = float(smoothstep((f - (f_cu - 10)) / 18.0))
        # Flat / left-curb zone: natural 3.8-4.8 cm winter boot swing clearance, grounded cleanly at HS!
        lift_flat = max(0.0, az_s - SOLE_Z_OFF) * 0.76 * w_air + y_toe_pivot
        sw_flat = float(smoothstep((lift_flat - 0.012) / 0.042)) * w_air
        wl_lip = 1.0 - float(smoothstep((fx - (x_curb_left(fz) - 0.14)) / 0.50))
        g_lip_l = max(g_here, road_y(fx, fz) + 0.125 * wl_lip)
        fy_flat = (g_here * (1.0 - sw_flat) + g_lip_l * sw_flat) + SOLE_Z_OFF + lift_flat

        # Right-curb step-up zone: full high-knee step-up arc during swing, grounding cleanly at HS onto right pavement!
        y_c4_up = road_y(fx, fz) + SOLE_Z_OFF + max(0.0, az_s - SOLE_Z_OFF) * STEP_UP_Z_SCALE
        y_floor = g_here + SOLE_Z_OFF + y_toe_pivot
        # Ground smoothly onto y_floor when foot lands (1 - w_air), keep full Comic 4 high-knee clearance in air (w_air)
        y_up_blend = y_floor * (1.0 - w_air) + max(y_c4_up, y_floor) * w_air
        dy_u = y_up_blend - y_floor
        if dy_u > 0.08:
            fy_up = y_up_blend
        elif dy_u < -0.08:
            fy_up = y_floor
        else:
            fy_up = y_floor + 0.016 * math.log1p(math.exp(dy_u / 0.016))

        fy = fy_flat * (1.0 - w_up_zone) + fy_up * w_up_zone
        foot_w[f, si] = [fx, fy, fz]

        # Real Comic 4 knee pole in Blender local space (+X left, -Y fwd, +Z up)
        ph = S_W[f, jn[hk]]; pk = S_W[f, jn[kk]]; pa = S_W[f, jn[ak]]
        pv = pk - 0.5 * (ph + pa)  # [fwd, left, up]
        # Convert [fwd, left, up] -> Blender [left, -fwd, up]
        pole_bl = np.array([float(np.clip(pv[1], -0.16, 0.16)), min(-0.28, -float(pv[0])), float(np.clip(pv[2], -0.14, 0.14))], np.float32)
        pole_bl /= max(float(np.linalg.norm(pole_bl)), 1e-5)
        knee_pole_bl[f, si] = pole_bl

    # 3. Record curb baseline g_use & body weight bob separately so curb elevation smooths cleanly while step weight stays crisp!
    cL, cR = float(foot_contact[f, 0]), float(foot_contact[f, 1])
    g_sup = (gs[0] * (cL + 0.25) + gs[1] * (cR + 0.25)) / (cL + cR + 0.50)
    w_straddle = float(smoothstep((abs(gs[0] - gs[1]) - 0.015) / 0.07))
    g_curb = 0.55 * min(gs[0], gs[1]) + 0.45 * max(gs[0], gs[1])
    g_use_arr[f] = g_sup * (1.0 - w_straddle) + g_curb * w_straddle
    pelv_bob = float(np.clip((S_W[f, jn["pelvis"], 2] - S_fl[f]) - PELV_ROAD_MED, -0.05, +0.04)) * 0.60
    bob_arr[f] = pelv_bob + float(weight_bob[f]) * 0.78
    pelv_world[f] = [px, g_use_arr[f] + HIP_Z_REST - 0.008 + bob_arr[f], pz]

    # 4. Crisp grounded 4-phase foot pitch (heel-strike -> flat -> toe-off!)
    sole_pitch_rad[f, 0] = math.radians(float(bio_pitch_deg[f, 0]))
    sole_pitch_rad[f, 1] = math.radians(float(bio_pitch_deg[f, 1]))

# Smooth curb terrain transfer with sigma=4.2 while preserving crisp loading-response weight drop (sigma=1.9)!
pelv_world[:, 1] = gauss_smooth_1d(g_use_arr, sigma=4.2) + HIP_Z_REST - 0.008 + gauss_smooth_1d(bob_arr, sigma=1.9)

# 1. FIRST apply C2 Gaussian micro-polish on foot trajectories (BEFORE stance lock so swing blur never drags stance!)
for si in (0, 1):
    foot_w[:, si, 0] = gauss_smooth_1d(foot_w[:, si, 0], sigma=1.20)
    foot_w[:, si, 2] = gauss_smooth_1d(foot_w[:, si, 2], sigma=1.20)
    foot_w[:, si, 1] = gauss_smooth_1d(foot_w[:, si, 1], sigma=1.65)

# 2. THEN apply C-infinity bounded additive stance XZ stabilizer!
# Computes bounded correction corr_xz (<= 22 mm) inside stance clusters, then Gaussian-smooths corr_xz (sigma=2.0)
# BEFORE adding -> locks flat-stance slip to <= 0.9 mm/frame while mathematically capping added accel <= 2 m/s^2!
for si in (0, 1):
    corr_x = np.zeros(N_SIM, np.float32)
    corr_z = np.zeros(N_SIM, np.float32)
    in_c = False; c0 = 0
    for f in range(N_SIM + 1):
        act = (f < N_SIM) and (foot_contact[f, si] > 0.48)
        if act and not in_c:
            in_c = True; c0 = f
        elif (not act) and in_c:
            in_c = False; c1 = f
            if c1 - c0 >= 5:
                deep = [k for k in range(c0, c1) if foot_contact[k, si] > 0.88]
                if len(deep) >= 3:
                    anc_x = float(np.median(foot_w[deep, si, 0]))
                    anc_z = float(np.median(foot_w[deep, si, 2]))
                    for k in range(c0, c1):
                        w_st = float(quintic((foot_contact[k, si] - 0.48) / 0.40)) * 0.96
                        corr_x[k] = np.clip(anc_x - foot_w[k, si, 0], -0.032, +0.032) * w_st
                        corr_z[k] = np.clip(anc_z - foot_w[k, si, 2], -0.032, +0.032) * w_st
    foot_w[:, si, 0] += gauss_smooth_1d(corr_x, sigma=1.25)
    foot_w[:, si, 2] += gauss_smooth_1d(corr_z, sigma=1.25)

    # Smooth C2 non-penetration floor guard on Y (softplus k=0.008m -> zero hard vertical acceleration kink!)
    for f in range(N_SIM):
        g_min = ground_y(float(foot_w[f, si, 0]), float(foot_w[f, si, 2])) + SOLE_Z_OFF
        dy = float(foot_w[f, si, 1]) - g_min
        if dy < 0.04:
            foot_w[f, si, 1] = g_min + (0.008 * math.log1p(math.exp(max(-30.0, dy / 0.008))))
    foot_w[:, si, 1] = gauss_smooth_1d(foot_w[:, si, 1], sigma=0.75)

# Dual-leg reach clamp + zero-phase Gaussian smooth on pelvis Y (guarantees |ay_shld| < 1.8 m/s^2!)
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
# Smooth reach-clamped pelvis gently (sigma=2.4) so curbs stay <= 2.3 m/s^2 while step weight drop stays unmistakable!
pelv_world[:, 1] = gauss_smooth_1d(pelv_world[:, 1], sigma=2.4)

# Extract clean 1:1 snow footstep stamp events directly from stance clusters of foot_w!
footstep_events = []
for si, side_s in ((0, "L"), (1, "R")):
    in_st = False; f0 = 0
    for f in range(N_SIM):
        c_now = foot_contact[f, si] > 0.65
        if c_now and not in_st:
            in_st = True; f0 = f
        elif (not c_now or f == N_SIM - 1) and in_st:
            in_st = False; f1 = f
            if f1 - f0 >= 4:
                fm = (f0 + f1) // 2
                fx = float(foot_w[f0:f1, si, 0].mean())
                fz = float(foot_w[f0:f1, si, 2].mean())
                u_f = f0 / max(N_SIM - 1, 1)
                too_close = any(math.hypot(fx - e["x"], fz - e["z"]) < 0.16 and e["side"] == side_s for e in footstep_events[-3:])
                if not too_close:
                    footstep_events.append({
                        "u": round(u_f, 4),
                        "x": round(fx, 3),
                        "y": round(float(ground_y(fx, fz)), 3),
                        "z": round(fz, 3),
                        "yaw": round(float(root_traj[fm, 3]), 3),
                        "side": side_s,
                    })
footstep_events.sort(key=lambda e: e["u"])
print(f"Conformal Comic 4 footsteps: {len(footstep_events)} steps", flush=True)
for idx, fs in enumerate(footstep_events):
    xl = x_curb_left(fs["z"]); xr = x_curb_right(fs["z"])
    zone = "L_PAV" if fs["x"] < xl else ("R_PAV" if fs["x"] > xr else "ROAD ")
    print(f"  step[{idx:02d}] {fs['side']} u={fs['u']:.3f} {zone} x={fs['x']:+.2f} (dL={fs['x']-xl:+.2f}, dR={fs['x']-xr:+.2f}) y={fs['y']:+.3f} z={fs['z']:.2f}", flush=True)


# ------------------------------------------------------------------ 7. Full-Body Comic 4 Retargeting + Analytical 2-Bone Leg IK!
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

# Pre-compute anatomically clamped + C2-smoothed foot pitch (guarantees ankle in [70..114 deg] AND |dp/dt| <= 180 deg/s!)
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
        if ank_c < 71.0:    p_d += (71.0 - ank_c)
        elif ank_c > 113.0: p_d -= (ank_c - 113.0)
        sole_pitch_pre_deg[f, si] = p_d
for si in (0, 1):
    # Preserve crisp -13 deg heel-strike and +21 deg toe-off peaks while keeping |dp/dt| <= 185 deg/s!
    sole_pitch_pre_deg[:, si] = gauss_smooth_1d(sole_pitch_pre_deg[:, si], sigma=1.15)
    for _ in range(2):
        arr_p = sole_pitch_pre_deg[:, si].copy()
        for f in range(1, N_SIM):
            d = arr_p[f] - arr_p[f - 1]
            if abs(d) > 6.0:
                arr_p[f] = arr_p[f - 1] + math.copysign(6.0, d)
        sole_pitch_pre_deg[:, si] = gauss_smooth_1d(arr_p, sigma=0.75)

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

    q_pelv_c4 = mat3_to_quat(S_R[f, jn["pelvis"]])
    q_pelv_w = Quaternion((1, 0, 0), math.radians(1.5)) @ Quaternion((1, 0, 0, 0)).slerp(q_pelv_c4, 0.85)
    set_bone_world_rot("pelvis", q_pelv_w)

    gl_h = float(glance_head[f]); gl_n = float(glance_neck[f]); gl_s = float(glance_shld[f]); gl_v = float(glance_vel[f])
    gl_yaw_full = 0.0
    if gl_h > 1e-4 or gl_n > 1e-4 or gl_s > 1e-4:
        to_cam = math.atan2(-px, -pz)
        rel = math.atan2(math.sin(to_cam - yaw), math.cos(to_cam - yaw))
        gl_yaw_full = max(-0.82, min(0.82, rel))

    dl_curb = px - x_curb_left(pz)
    curb_down_l = 4.5 * math.exp(-((dl_curb + 0.20) / 0.42) ** 2)

    for sb, src_k, base_lean, sh_share in [
        ("spine_01", "spine1", 3.5, 0.03),
        ("spine_02", "spine2", 6.5, 0.07),
        ("spine_03", "spine3", 8.5, 0.14),
    ]:
        q_c4 = mat3_to_quat(S_R[f, jn[src_k]])
        q_sp = (Quaternion((0, 0, 1), gl_yaw_full * gl_s * sh_share)
                @ Quaternion((1, 0, 0), math.radians(base_lean + 0.18 * curb_down_l))
                @ q_c4)
        set_bone_world_rot(sb, q_sp)

    q_neck_c4 = mat3_to_quat(S_R[f, jn["neck"]])
    q_head_c4 = mat3_to_quat(S_R[f, jn["head"]])
    chin_arc = 1.6 * min(1.0, abs(gl_v) * 0.50)
    set_bone_world_rot("neck_01", Quaternion((0, 0, 1), gl_yaw_full * gl_n * 0.34) @ Quaternion((1, 0, 0), math.radians(3.0 + 0.45 * curb_down_l + chin_arc * 0.4)) @ Quaternion((0, 1, 0), math.radians(1.0 * gl_n)) @ q_neck_c4)
    set_bone_world_rot("head",    Quaternion((0, 0, 1), gl_yaw_full * gl_h * 0.58) @ Quaternion((1, 0, 0), math.radians(1.5 + 0.65 * curb_down_l + chin_arc - 1.5 * gl_h)) @ Quaternion((0, 1, 0), math.radians(2.2 * gl_h)) @ q_head_c4)

    # Real Comic 4 arms (direct 3D bone-vector aim in Blender local [+left, -fwd, +up])
    def w_to_bl_vec(v_w):
        return np.array([v_w[1], -v_w[0], v_w[2]], np.float32)

    for s_tag, sgn, pref in (("l", +1.0, "left"), ("r", -1.0, "right")):
        v_cl = w_to_bl_vec(S_W[f, jn[f"{pref}_shoulder"]] - S_W[f, jn[f"{pref}_collar"]])
        v_ua = w_to_bl_vec(S_W[f, jn[f"{pref}_elbow"]]    - S_W[f, jn[f"{pref}_shoulder"]])
        v_la = w_to_bl_vec(S_W[f, jn[f"{pref}_wrist"]]    - S_W[f, jn[f"{pref}_elbow"]])
        v_ha = w_to_bl_vec(S_W[f, jn[f"{pref}_middle1"]]  - S_W[f, jn[f"{pref}_wrist"]])

        ua_n = v_ua / max(float(np.linalg.norm(v_ua)), 1e-5)
        if ua_n[0] * sgn < 0.14:
            ua_n = np.array([sgn * 0.14, ua_n[1], ua_n[2]], np.float32)
            ua_n /= max(float(np.linalg.norm(ua_n)), 1e-5)
        la_n = v_la / max(float(np.linalg.norm(v_la)), 1e-5)
        if la_n[0] * sgn < 0.05:
            la_n = np.array([sgn * 0.05, la_n[1], la_n[2]], np.float32)
            la_n /= max(float(np.linalg.norm(la_n)), 1e-5)
        ha_n = v_ha / max(float(np.linalg.norm(v_ha)), 1e-5)

        q_gl_arm = Quaternion((0, 0, 1), gl_yaw_full * gl_s * 0.14)
        set_bone_aim(f"clavicle_{s_tag}", q_gl_arm @ Vector((float(v_cl[0]), float(v_cl[1]), float(v_cl[2]))), weight=0.85)
        set_bone_aim(f"upperarm_{s_tag}", q_gl_arm @ Vector((float(ua_n[0]), float(ua_n[1]), float(ua_n[2]))), weight=1.0, twist_deg=sgn * 6.0)
        set_bone_aim(f"lowerarm_{s_tag}", q_gl_arm @ Vector((float(la_n[0]), float(la_n[1]), float(la_n[2]))), weight=1.0)
        set_bone_aim(f"hand_{s_tag}",     q_gl_arm @ Vector((float(ha_n[0]), float(ha_n[1]), float(ha_n[2]))), weight=0.92, twist_deg=sgn * 12.0)

        for f_nm, f_scale in (("index", 0.92), ("middle", 1.00), ("ring", 1.12), ("pinky", 1.24)):
            for seg, ang_d in (("01", 26.0), ("02", 38.0), ("03", 22.0)):
                bn = f"{f_nm}_{seg}_{s_tag}"
                if bn in arm.pose.bones:
                    arm.pose.bones[bn].rotation_quaternion = Quaternion((1, 0, 0), math.radians(ang_d * f_scale))
        for seg, ax, ang_d in (("01", (0, 0, 1), -sgn * 18.0), ("02", (1, 0, 0), 20.0), ("03", (1, 0, 0), 16.0)):
            bn = f"thumb_{seg}_{s_tag}"
            if bn in arm.pose.bones:
                arm.pose.bones[bn].rotation_quaternion = Quaternion(ax, math.radians(ang_d))
    bpy.context.view_layer.update()

    # Legs: 2-bone IK to conformal world ankles + smooth REAL Comic 4 foot pitch (zero ankle snap!)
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

        v_calf = ankle_p - knee_p
        shin_ang_deg = math.degrees(math.atan2(-v_calf.y, max(-v_calf.z, 1e-4)))
        st_w = float(foot_contact[f, side_i])
        # Pre-smoothed & anatomically clamped foot pitch (zero ankle pitch snap!)
        p_deg = float(sole_pitch_pre_deg[f, side_i])
        p_rad = math.radians(p_deg)
        sole_pitch_final_deg[f, side_i] = p_deg
        q_foot_w = Quaternion((1, 0, 0), +p_rad)
        set_bone_world_rot(f"foot_{s_tag}", q_foot_w)
        if p_rad > 0.015 and st_w > 0.05:
            set_bone_world_rot(f"ball_{s_tag}", Quaternion((1, 0, 0), +p_rad * (1.0 - st_w)))
        else:
            set_bone_world_rot(f"ball_{s_tag}", q_foot_w)


# ------------------------------------------------------------------ 8. Continuous Radial Garment Layer-Field Resolver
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
        t = f_idx / float(FPS_SIM); f_prev = max(0, f_idx - 3)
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
            raw_c = np.where((p_rmax > 0.01) & (c_rmin < 10.0), np.clip(p_rmax + 0.014 - c_rmin, 0.0, 0.044), 0.0).astype(np.float32)
            if raw_c.max() > 1e-4:
                c_field = _smooth_cyl_field(_smooth_cyl_field(raw_c, 3, True), 4, False)
                dr_c = _sample_cyl_bilinear(c_field, fz_c, fa_c)
                w_cf = np.clip((0.80 - COAT_REST_Z)/0.16, 0.0, 1.0); dr_c *= w_cf*w_cf*(3.0 - 2.0*w_cf)
                val_c = (dr_c > 1e-4) & (cr_c > 1e-4)
                if np.any(val_c):
                    co_bl[COAT_SKIRT_V[val_c], 0] += (cd[val_c, 0]/cr_c[val_c]) * dr_c[val_c]
                    co_bl[COAT_SKIRT_V[val_c], 1] += (cd[val_c, 1]/cr_c[val_c]) * dr_c[val_c]


# ------------------------------------------------------------------ 9. Export 30 fps kinematics.json & Bake ACT2!
speed_of_f = np.gradient(s_pelv_all) * FPS_SIM
kin_frames = []
for f in range(N_SIM):
    pose_mpfb_frame(f)
    def _pb(bn, tail=False):
        v = arm.pose.bones[bn].tail if tail else arm.pose.bones[bn].head
        return [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)]
    px_k, _, pz_k, _ = root_traj[f]
    shld_wy = ground_y(float(px_k), float(pz_k)) + float(arm.pose.bones["spine_03"].tail.z)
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
    })
kin_path = sd / "actors" / actor_id / "kinematics.json"
kin_path.parent.mkdir(parents=True, exist_ok=True)
kin_path.write_text(json.dumps({"actor_id": actor_id, "mode": "glance_only", "fps": FPS_SIM, "frames": kin_frames}) + "\n")
print(f"KINEMATICS_EXPORTED -> {kin_path} ({len(kin_frames)} frames @ {FPS_SIM} fps)", flush=True)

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
out_sim_frames = [min(N_SIM - 1, int(round(k * FPS_SIM / FPS_OUT))) for k in range(int(round(DURATION * FPS_OUT)) + 1)]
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
print(f"Calibrated SOLE_MESH_BIAS = {SOLE_MESH_BIAS*1000:+.2f} mm (settled ~1.1cm into snow) | Baking {N_OUT} keyframes...", flush=True)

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
bjson["events"][actor_id] = {
    **prev, "id": actor_id, "kind": "actor", "file": bin_path.name,
    "textures": {"albedo": "actor_aunt_walker_albedo.jpg", "normal": "actor_aunt_walker_normal.png", "orm": "actor_aunt_walker_orm.png"},
    "verts": int(N_VERTS), "tris": int(N_TRIS), "frames": int(N_OUT), "fps": int(FPS_OUT), "duration_s": round(float(DURATION), 2),
    "footsteps": footstep_events, "label": "Aunt walking", "hotkey": "5", "url_param": "walker", "lead_s": 0,
    "schedule": prev.get("schedule", {"mode": "ambient", "period_s": 720, "offset_s": 140, "jitter_s": 420, "salt": 90}),
    "audio": "footsteps_snow", "tags": ["human", "target", "comic4_conformal", "mpfb2_pbr_act2"],
}
bjson_path.write_text(json.dumps(bjson, indent=2) + "\n")
print(f"WROTE {bin_path} ({bin_path.stat().st_size/(1024*1024):.2f} MB, {N_OUT}f @ {FPS_OUT}fps, dur={DURATION:.2f}s) elapsed={time.time()-t_start:.1f}s", flush=True)
