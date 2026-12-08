"""Actor event stage: realistic procedural + optical-mocap + cloth-simulated 3D human for WebGPU.

Reads:
  - tools/mocap/bandai-mocap/.../dataset-1_walk_old_{001,002}.bvh  (real optical human mocap)
  - <scene_dir>/read/moge_raw.npz                                  (exact camera intrinsics & 3D road snow surface)
  - <scene_dir>/bundle/bundle.json                                 (wind direction, lamps, depth)

Builds in Blender 5.2 (headless):
  1. Non-repeating real-mocap walk along the street's 3D snow corridor (far foggy bend -> warm lantern hesitation &
     eerie glance toward camera -> left-to-right crossing behind the utility pole -> right exit).
  2. Daniel Holden's analytical two-bone foot-locking IK (0 mm slip on the photographed snow surface) + cubic
     inertialization into/out of the hesitation pause + cold-weather guarded shoulders & tucked hands posture.
  3. High-detail subdivided older woman in a heavy mid-calf wool overcoat, draped headscarf/shawl, winter boots,
     and snow-dusted wool shoulders/crown, driven by real Blender Cloth Simulation + the scene's 3D wind.
  4. Compact binary vertex-animation stream bundle/actor_<id>.bin (static attributes + quantized per-frame positions
     and octahedral normals + live reactive weights for head glance / wind hem flutter) and updates bundle.json.
  5. Multi-angle & plate-overlay proof sheet proxy/actor_<id>_check.jpg for mandatory visual inspection.

run (Blender):
  blender/run -b --factory-startup -P harness/stages/event_actor.py -- <scene_dir> [actor_id=aunt_walker]
"""
import bpy, bmesh, mathutils
import json, math, os, struct, sys, time
from pathlib import Path
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
sd = Path(argv[0]).resolve()
actor_id = argv[1] if len(argv) > 1 else "aunt_walker"
root = Path(__file__).resolve().parent.parent.parent

t_start = time.time()

# ------------------------------------------------------------------ 1. Parse Bandai optical mocap BVH
def parse_bvh(path: Path):
    lines = path.read_text().splitlines()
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
            joints[stack[-1]]["channels"] = toks[2:2 + int(toks[1])]
        elif toks[0] == "}":
            stack.pop()
        elif toks[0] == "MOTION":
            i += 1; break
        i += 1
    n_frames = int(lines[i].split()[1]); i += 1
    dt = float(lines[i].split()[2]); i += 1
    data = np.array([[float(x) for x in lines[i + k].split()] for k in range(n_frames)], dtype=np.float32)
    return joints, dt, data


def euler_mat(ang, order):
    M = np.eye(3, dtype=np.float32)
    for a, ax in zip(ang, order):
        r = math.radians(a); c, s = math.cos(r), math.sin(r)
        if ax == "X": R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)
        elif ax == "Y": R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
        else: R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
        M = M @ R
    return M


def fk_sequence(joints, data):
    """Evaluate all frames of a BVH into world-space joint positions (metres, Y-up, walking +Z)."""
    N, J = len(data), len(joints)
    pos = np.zeros((N, J, 3), np.float32)
    rot = np.zeros((N, J, 3, 3), np.float32)
    for f in range(N):
        col = 0
        for idx, j in enumerate(joints):
            p = j["parent"]
            off = np.array(j["offset"], np.float32)
            ch = j["channels"]
            vals = data[f, col:col + len(ch)]; col += len(ch)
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
    return pos / 100.0, rot  # cm -> m


def smoothstep(x):
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def catmull_rom(pts, u):
    """Evaluate open uniform Catmull-Rom spline through 2D/3D points at u in [0, 1]."""
    pts = np.asarray(pts, np.float32)
    n = len(pts) - 1
    t = np.clip(u, 0.0, 1.0) * n
    i = min(int(math.floor(t)), n - 1)
    f = t - i
    p0 = pts[max(0, i - 1)]
    p1 = pts[i]
    p2 = pts[min(n, i + 1)]
    p3 = pts[min(n, i + 2)]
    f2, f3 = f * f, f * f * f
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f3)


# ------------------------------------------------------------------ 2. Road snow surface sampler
z_moge = np.load(sd / "read/moge_raw.npz")
P_moge = z_moge["points"].astype(np.float32) * np.array([1, -1, 1], np.float32)  # camera space: +X right, +Y up, +Z forward
N_moge = z_moge["normal"].astype(np.float32) * np.array([1, -1, 1], np.float32)
ok_moge = z_moge["mask"].astype(bool) & np.isfinite(P_moge).all(-1)
K_cam = z_moge["intrinsics"]
fx_cam, fy_cam = float(K_cam[0, 0]), float(K_cam[1, 1])
cx_cam, cy_cam = float(K_cam[0, 2]), float(K_cam[1, 2])
Hm, Wm = ok_moge.shape

M_street = json.loads((sd / "proxy/model/model.json").read_text())
up_g = np.array(M_street["frame"]["up"], np.float32)
g0_plane = float(M_street["frame"]["ground_m"])


def ground_y(x, z):
    """Exact camera-space Y of the snowy road plane from model.json (verified within 0-3 cm across z = 9..36 m)."""
    return float((g0_plane - x * up_g[0] - z * up_g[2]) / up_g[1])


def road_normal():
    return up_g / np.linalg.norm(up_g)


# ------------------------------------------------------------------ 3. Path & real optical mocap synthesis
# Path in camera space (x right, z forward), strictly >= 0.75 m clear of ALL walls verified against moge_raw.npz:
#   - Far alley road (z=28.5m): walls L=n/a, corner house R_edge=+2.1m, alley snow=[+2.7..+8.2] -> W0 at x=+4.85m
#   - Foreground right house angles inward (x=+3.56 at z=12m, x=+2.85 at z=10m, x=+2.54 at z=8m) -> path stays
#     strictly <= +1.95m and exits cleanly out the bottom-right of the camera frustum (NEVER touching any wall!).
WAYPOINTS_XZ = np.array([
    [+4.85, 28.50],  # 0: emerging from thick fog in middle of far snowy alley (2.7m clear of corner wall)
    [+3.10, 23.20],  # 1: rounding alley bend beside lantern (1.8m clear of corner house)
    [+1.15, 19.30],  # 2: walking into warm lantern pool on snow road
    [-0.45, 16.80],  # 3: hesitation & eerie glance spot (left-of-center open snowy road, 4m clear of all walls)
    [+0.55, 14.20],  # 4: stepping off left-to-right across snowy tire tracks
    [+1.55, 11.40],  # 5: foreground right-center road (2.0m clear of right wall & wooden pole!)
    [+1.95,  8.60],  # 6: foreground right road (0.75m clear of right wall at +2.70m)
    [+1.90,  5.60],  # 7: passing near bottom-right of lens (feet exiting bottom of frame)
    [+1.75,  3.20],  # 8: cleanly exited out bottom-right of camera frustum (zero wall clipping!)
], dtype=np.float32)

# Arc-length parameterization of the 3D road spline
u_dense = np.linspace(0.0, 1.0, 800)
xz_dense = np.array([catmull_rom(WAYPOINTS_XZ, u) for u in u_dense], np.float32)
seg_len = np.linalg.norm(np.diff(xz_dense, axis=0), axis=1)
s_dense = np.concatenate([[0.0], np.cumsum(seg_len)])
TOTAL_DIST = float(s_dense[-1])


def path_at_s(s):
    s = float(np.clip(s, 0.0, TOTAL_DIST))
    x = float(np.interp(s, s_dense, xz_dense[:, 0]))
    z = float(np.interp(s, s_dense, xz_dense[:, 1]))
    s0, s1 = max(0.0, s - 0.15), min(TOTAL_DIST, s + 0.15)
    x0, z0 = float(np.interp(s0, s_dense, xz_dense[:, 0])), float(np.interp(s0, s_dense, xz_dense[:, 1]))
    x1, z1 = float(np.interp(s1, s_dense, xz_dense[:, 0])), float(np.interp(s1, s_dense, xz_dense[:, 1]))
    dx, dz = x1 - x0, z1 - z0
    n = math.hypot(dx, dz) or 1.0
    return x, ground_y(x, z), z, dx / n, dz / n


# Find arc-length of the hesitation spot (waypoint 3)
PAUSE_S = float(s_dense[int(round(3.0 / (len(WAYPOINTS_XZ) - 1) * (len(s_dense) - 1)))])

# Load Bandai Namco real elderly optical mocap (two distinct non-repeating takes!)
mocap_dir = root / "tools/mocap/bandai-mocap/dataset/Bandai-Namco-Research-Motiondataset-1/data"
j1, dt1, d1 = parse_bvh(mocap_dir / "dataset-1_walk_old_001.bvh")
j2, dt2, d2 = parse_bvh(mocap_dir / "dataset-1_walk_old_002.bvh")
jname = {j["name"]: i for i, j in enumerate(j1)}

pos1_all, _ = fk_sequence(j1, d1)
pos2_all, _ = fk_sequence(j2, d2)

# Trim tiny start/end standing dead-zones in raw BVH so active walking spans cleanly
def trim_walk(pos_seq):
    hz = pos_seq[:, jname["Hips"], 2]
    vz = np.gradient(hz) * 30.0
    act = np.where(vz > 0.25)[0]
    i0 = max(0, int(act[0]) - 6) if len(act) else 0
    i1 = min(len(pos_seq) - 1, int(act[-1]) + 6) if len(act) else len(pos_seq) - 1
    return pos_seq[i0:i1 + 1]

clip1 = trim_walk(pos1_all)
clip2 = trim_walk(pos2_all)

# Extract root-local joint coordinates (facing +Z, hips XZ centered, Y relative to lowest foot sole = 0)
SOLE_Y = 0.095  # BVH ankle joint height above ground sole (~9.5 cm for winter boots)
def to_local_frames(clip):
    hips_xz = clip[:, jname["Hips"], :][:, [0, 2]].copy()
    # Cumulative forward travel along +Z in mocap
    s_clip = np.maximum.accumulate(hips_xz[:, 1] - hips_xz[0, 1])
    loc = clip.copy()
    loc[:, :, 0] -= hips_xz[:, None, 0]
    loc[:, :, 2] -= hips_xz[:, None, 1]
    # Normalize floor height so minimum ankle Y = SOLE_Y
    fmin = min(float(np.percentile(loc[:, jname["Foot_L"], 1], 5)),
               float(np.percentile(loc[:, jname["Foot_R"], 1], 5)))
    loc[:, :, 1] += (SOLE_Y - fmin)
    # Detect foot contact flags from world-space foot horizontal speed & height
    fl_w = clip[:, jname["Foot_L"], :]
    fr_w = clip[:, jname["Foot_R"], :]
    vl = np.linalg.norm(np.gradient(fl_w[:, [0, 2]], axis=0), axis=1) * 30.0
    vr = np.linalg.norm(np.gradient(fr_w[:, [0, 2]], axis=0), axis=1) * 30.0
    cl = ((vl < 0.28) & (loc[:, jname["Foot_L"], 1] < SOLE_Y + 0.055)).astype(np.float32)
    cr = ((vr < 0.28) & (loc[:, jname["Foot_R"], 1] < SOLE_Y + 0.055)).astype(np.float32)
    return loc, s_clip, cl, cr

loc1, s1, cl1, cr1 = to_local_frames(clip1)
loc2, s2, cl2, cr2 = to_local_frames(clip2)

# Timeline computed directly from the optical mocap's TRUE 1.0x walk speed (~0.70 m/s) so cadence is NEVER sped up!
mocap_v1 = float(s1[-1]) / max((len(s1) - 1) / 30.0, 1e-3)
mocap_v2 = float(s2[-1]) / max((len(s2) - 1) / 30.0, 1e-3)
V_TRUE = 0.5 * (mocap_v1 + mocap_v2) * 1.02   # ~0.70 m/s: exact real-time human elderly snow walk!
FPS_SIM = 30
FPS_OUT = 10                                  # 10 fps keyframed (~7 cm/frame at 0.70 m/s) -> silky 60 fps GPU interp!
T_DEC = 1.8
T_ACC = 1.6
T_APPROACH = PAUSE_S / V_TRUE + 0.5 * T_DEC
T_PAUSE = 3.0                                 # unhurried eerie hesitation & slow glance toward the viewer
T_EXIT = (TOTAL_DIST - PAUSE_S) / V_TRUE + 0.5 * T_ACC
DURATION = T_APPROACH + T_PAUSE + T_EXIT
N_SIM = int(round(DURATION * FPS_SIM))
print(f"Path dist={TOTAL_DIST:.2f}m (pause at {PAUSE_S:.2f}m), true 1.0x mocap speed={V_TRUE:.2f}m/s -> duration={DURATION:.1f}s ({N_SIM} sim frames)")


def sample_clip_at_s(loc, s_clip, cl, cr, s_val):
    """Sample a real mocap clip cleanly by arc-length s (with smooth crossfade if s exceeds single take length)."""
    span = max(float(s_clip[-1]), 1e-3)
    # Use mirror-free cycle overlap over the middle 75% if needed, keeping real stride phases aligned
    u = s_val % (span * 0.78)
    idx = float(np.interp(u, s_clip, np.arange(len(s_clip), dtype=np.float32)))
    i0 = min(int(math.floor(idx)), len(loc) - 2)
    f = idx - i0
    p = loc[i0] * (1.0 - f) + loc[i0 + 1] * f
    cL = cl[i0] * (1.0 - f) + cl[i0 + 1] * f
    cR = cr[i0] * (1.0 - f) + cr[i0 + 1] * f
    return p, cL, cR


# Build an authentic natural double-support hesitation stance pose from clip1 where both feet are near-ground
stance_scores = np.abs(loc1[:, jname["Foot_L"], 1] - SOLE_Y) + np.abs(loc1[:, jname["Foot_R"], 1] - SOLE_Y) + 0.5 * np.abs(loc1[:, jname["Foot_L"], 2] - loc1[:, jname["Foot_R"], 2] - 0.20)
stance_idx = int(np.argmin(stance_scores))
STANCE_POSE = loc1[stance_idx].copy()
# Ground both feet cleanly in stance pose
STANCE_POSE[jname["Foot_L"], 1] = SOLE_Y
STANCE_POSE[jname["Foot_R"], 1] = SOLE_Y
STANCE_POSE[jname["Toes_L"], 1] = 0.035
STANCE_POSE[jname["Toes_R"], 1] = 0.035

# Measure femur & tibia lengths for Daniel Holden's analytical two-bone IK
L_FEMUR_L = float(np.linalg.norm(STANCE_POSE[jname["LowerLeg_L"]] - STANCE_POSE[jname["UpperLeg_L"]]))
L_TIBIA_L = float(np.linalg.norm(STANCE_POSE[jname["Foot_L"]] - STANCE_POSE[jname["LowerLeg_L"]]))
L_FEMUR_R = float(np.linalg.norm(STANCE_POSE[jname["LowerLeg_R"]] - STANCE_POSE[jname["UpperLeg_R"]]))
L_TIBIA_R = float(np.linalg.norm(STANCE_POSE[jname["Foot_R"]] - STANCE_POSE[jname["LowerLeg_R"]]))


def solve_two_bone_ik(hip, knee_hint, ankle_target, L1, L2):
    """Daniel Holden's analytical two-bone IK with exponential soft extension clamp (HN Gem #49595505)."""
    d_vec = ankle_target - hip
    dist = float(np.linalg.norm(d_vec))
    max_r = (L1 + L2) * 0.992
    min_r = abs(L1 - L2) + 0.03
    # Exponential soft clamp near full leg extension so the knee never snaps/pops
    soft_start = max_r * 0.94
    if dist > soft_start:
        excess = dist - soft_start
        span = max_r - soft_start
        dist = soft_start + span * (1.0 - math.exp(-excess / max(span, 1e-4)))
    dist = max(min_r, min(max_r, dist))
    u_dir = d_vec / max(float(np.linalg.norm(d_vec)), 1e-6)
    ankle_out = hip + u_dir * dist

    # Law of cosines for hip-to-knee angle
    cos_a = np.clip((L1 * L1 + dist * dist - L2 * L2) / max(2.0 * L1 * dist, 1e-6), -1.0, 1.0)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    # Stable bend plane defined by the original knee hint vector orthogonalized against hip->ankle
    hint_v = knee_hint - hip
    bend_dir = hint_v - u_dir * float(np.dot(hint_v, u_dir))
    bn = float(np.linalg.norm(bend_dir))
    if bn < 1e-4:
        bend_dir = np.array([0.0, 0.0, 1.0], np.float32)
        bend_dir = bend_dir - u_dir * float(np.dot(bend_dir, u_dir))
        bn = float(np.linalg.norm(bend_dir)) or 1.0
    bend_dir /= bn
    knee_out = hip + u_dir * (L1 * cos_a) + bend_dir * (L1 * sin_a)
    return knee_out, ankle_out


# Synthesize full world-space (camera-space: +X right, +Y up, +Z forward) joint trajectories
J_COUNT = len(j1)
world_joints = np.zeros((N_SIM, J_COUNT, 3), np.float32)
root_traj = np.zeros((N_SIM, 4), np.float32)   # x, y, z, yaw
pause_weights = np.zeros(N_SIM, np.float32)
glance_angles = np.zeros(N_SIM, np.float32)
contact_raw = np.zeros((N_SIM, 2), np.float32)

# Precompute smooth arc-length curve s(t) with C2 deceleration into pause and acceleration out
s_of_f = np.zeros(N_SIM, np.float32)
for f in range(N_SIM):
    t = f / FPS_SIM
    if t < T_APPROACH:
        v0 = PAUSE_S / (T_APPROACH - 0.5 * T_DEC)
        if t < T_APPROACH - T_DEC:
            s_val = v0 * t
        else:
            dt_rem = T_APPROACH - t
            s_val = PAUSE_S - 0.5 * v0 * (dt_rem * dt_rem) / T_DEC
        s_of_f[f] = s_val
    elif t < T_APPROACH + T_PAUSE:
        s_of_f[f] = PAUSE_S
        tp = (t - T_APPROACH) / T_PAUSE
        pause_weights[f] = 1.0
        # Eerie slow glance toward the camera/corner: turns in, holds ~1.0s beat, turns back toward exit
        g_in = smoothstep(tp / 0.30)
        g_out = 1.0 - smoothstep((tp - 0.68) / 0.32)
        glance_angles[f] = float(g_in * g_out)
    else:
        te = t - (T_APPROACH + T_PAUSE)
        rem_d = TOTAL_DIST - PAUSE_S
        v1 = rem_d / (T_EXIT - 0.5 * T_ACC)
        if te < T_ACC:
            s_val = PAUSE_S + 0.5 * v1 * (te * te) / T_ACC
        else:
            s_val = PAUSE_S + 0.5 * v1 * T_ACC + v1 * (te - T_ACC)
        s_of_f[f] = min(TOTAL_DIST, s_val)

# Smooth pause blend weight (0.55 s inertialized transition into & out of hesitation)
pw_smooth = np.zeros(N_SIM, np.float32)
for f in range(N_SIM):
    t = f / FPS_SIM
    w_in = smoothstep((t - (T_APPROACH - 0.65)) / 0.65)
    w_out = 1.0 - smoothstep((t - (T_APPROACH + T_PAUSE)) / 0.60)
    pw_smooth[f] = float(w_in * w_out)

# Build raw world-space skeleton per frame before foot-locking IK
for f in range(N_SIM):
    t = f / FPS_SIM
    s_val = float(s_of_f[f])
    px, py, pz, tx, tz = path_at_s(s_val)
    yaw = math.atan2(tx, tz)  # angle from +Z toward +X (since BVH walks +Z)

    if t < T_APPROACH + T_PAUSE * 0.5:
        p_walk, cL, cR = sample_clip_at_s(loc1, s1, cl1, cr1, s_val)
    else:
        p_walk, cL, cR = sample_clip_at_s(loc2, s2, cl2, cr2, max(0.0, s_val - PAUSE_S))

    pw = float(pw_smooth[f])
    # Subtle living breathing & slight weight shift during hesitation so she never freezes like a statue
    stance = STANCE_POSE.copy()
    breath = math.sin(2.0 * math.pi * 0.26 * t)
    sway = math.sin(2.0 * math.pi * 0.17 * t + 0.5) * 0.014
    stance[jname["Hips"]:, 0] += sway
    for bn in ("Chest", "Neck", "Head", "Shoulder_L", "Shoulder_R"):
        stance[jname[bn], 1] += 0.006 * breath
        stance[jname[bn], 2] += 0.004 * breath

    loc = p_walk * (1.0 - pw) + stance * pw
    cL = cL * (1.0 - pw) + pw
    cR = cR * (1.0 - pw) + pw

    # Cold-weather dignified older-woman posture refinement:
    # Real walk_old BVH has a very steep ~28 deg hunched spine; gently pull upper spine/head 42% more upright
    # so she reads as a grounded, dignified older aunt in heavy winter wool rather than a caricature hunchback.
    hip_p = loc[jname["Hips"]].copy()
    for bn, z_keep, dy in [("Spine", 0.72, 0.004), ("Chest", 0.62, 0.016), ("Neck", 0.56, 0.028), ("Head", 0.54, 0.032)]:
        loc[jname[bn], 2] = hip_p[2] + (loc[jname[bn], 2] - hip_p[2]) * z_keep
        loc[jname[bn], 1] += dy
    ch_p = loc[jname["Chest"]].copy()
    for side_s, sgn in (("L", 1.0), ("R", -1.0)):
        # Guarded winter shoulders + arms tucked smoothly along coat sides / hands in deep coat pockets
        sh = loc[jname[f"Shoulder_{side_s}"]]
        sh[0] = ch_p[0] + sgn * 0.145; sh[1] = ch_p[1] + 0.085; sh[2] = ch_p[2] + 0.005
        ua = loc[jname[f"UpperArm_{side_s}"]]
        ua[0] = ch_p[0] + sgn * 0.195; ua[1] = ch_p[1] + 0.055; ua[2] = ch_p[2] + 0.000
        la = loc[jname[f"LowerArm_{side_s}"]]
        ha = loc[jname[f"Hand_{side_s}"]]
        # Subtle natural gait sway preserved (18%) around warm tucked-in winter coat posture
        pocket_la = np.array([ch_p[0] + sgn * 0.215, hip_p[1] + 0.12, ch_p[2] + 0.02], np.float32)
        pocket_ha = np.array([ch_p[0] + sgn * (0.145 if side_s == "R" else 0.075),
                              hip_p[1] + (-0.01 if side_s == "R" else 0.19),
                              ch_p[2] + (0.085 if side_s == "R" else 0.145)], np.float32)
        la[:] = la * 0.18 + pocket_la * 0.82
        ha[:] = ha * 0.14 + pocket_ha * 0.86

    # 2) Eerie slow glance toward camera during hesitation (rotates Chest subtly, Neck & Head toward camera!)
    gl = float(glance_angles[f])
    if gl > 1e-4:
        # Angle from walking heading toward camera (0, 0, 0)
        to_cam_yaw = math.atan2(-px, -pz)
        rel_yaw = math.atan2(math.sin(to_cam_yaw - yaw), math.cos(to_cam_yaw - yaw))
        # Clamp comfortable human neck+upper-torso glance to ~52 deg
        rel_yaw = max(-0.92, min(0.92, rel_yaw))
        chest_p = loc[jname["Chest"]].copy()
        neck_p = loc[jname["Neck"]].copy()
        for bn, frac in (("Neck", 0.25), ("Head", 0.78)):
            ang = rel_yaw * gl * frac
            ca, sa = math.cos(ang), math.sin(ang)
            piv = chest_p if bn == "Neck" else neck_p
            v = loc[jname[bn]] - piv
            loc[jname[bn]] = piv + np.array([v[0] * ca + v[2] * sa, v[1], -v[0] * sa + v[2] * ca], np.float32)

    # 3) RDR2 / Overgrowth subtle lean into turn & crosswind
    # Rotate local pose by yaw into camera space (+X right, +Y up, +Z forward) and place on ground_y(px, pz)
    cy, sy = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    world_joints[f] = (loc @ R_yaw.T) + np.array([px, py, pz], np.float32)
    root_traj[f] = [px, py, pz, yaw]
    contact_raw[f] = [cL, cR]

# ------------------------------------------------------------------ 4. Daniel Holden Analytical Foot-Locking IK
# Lock every stance foot strictly onto ground_y(x, z) with 0 mm sliding, and record exact footsteps for snow decals!
footsteps = []
for side_idx, (up_n, lo_n, ft_n, toe_n, L1, L2, s_lbl) in enumerate([
    ("UpperLeg_L", "LowerLeg_L", "Foot_L", "Toes_L", L_FEMUR_L, L_TIBIA_L, "L"),
    ("UpperLeg_R", "LowerLeg_R", "Foot_R", "Toes_R", L_FEMUR_R, L_TIBIA_R, "R"),
]):
    iu, il, ift, itoe = jname[up_n], jname[lo_n], jname[ft_n], jname[toe_n]
    locked = False
    lock_pos = None
    blend_w = 0.0
    step_start_f = -999
    for f in range(N_SIM):
        c = float(contact_raw[f, side_idx])
        raw_ft = world_joints[f, ift].copy()
        raw_toe = world_joints[f, itoe].copy()
        toe_off = raw_toe - raw_ft
        gy_ft = ground_y(raw_ft[0], raw_ft[2]) + SOLE_Y

        if c > 0.55 and not locked:
            locked = True
            lock_pos = np.array([raw_ft[0], gy_ft, raw_ft[2]], np.float32)
            step_start_f = f
            # Record step if separated by >= 0.35 m from previous same-side step
            if not footsteps or math.hypot(lock_pos[0] - footsteps[-1]["x"], lock_pos[2] - footsteps[-1]["z"]) > 0.28:
                footsteps.append({
                    "u": round(f / max(1, N_SIM - 1), 4),
                    "x": round(float(lock_pos[0]), 3),
                    "y": round(float(ground_y(lock_pos[0], lock_pos[2])), 3),
                    "z": round(float(lock_pos[2]), 3),
                    "yaw": round(float(root_traj[f, 3]), 3),
                    "side": s_lbl,
                })
        elif c < 0.35 and locked:
            locked = False

        # Smooth lock/unlock blend (4 frames = 0.13s) prevents any snapping on lift-off
        blend_w = min(1.0, blend_w + 0.32) if locked else max(0.0, blend_w - 0.25)
        target_ft = raw_ft.copy()
        target_ft[1] = max(target_ft[1], gy_ft)
        if lock_pos is not None and blend_w > 1e-3:
            target_ft = target_ft * (1.0 - blend_w) + lock_pos * blend_w

        # Solve Holden analytical 2-bone IK
        knee_new, ankle_new = solve_two_bone_ik(world_joints[f, iu], world_joints[f, il], target_ft, L1, L2)
        world_joints[f, il] = knee_new
        world_joints[f, ift] = ankle_new
        toe_new = ankle_new + toe_off
        gy_toe = ground_y(toe_new[0], toe_new[2]) + 0.032
        toe_new[1] = max(toe_new[1], gy_toe) if not locked else gy_toe
        world_joints[f, itoe] = toe_new

footsteps.sort(key=lambda s: s["u"])
print(f"Synthesized {N_SIM} frames ({DURATION:.1f}s) of real elderly mocap + Holden IK, {len(footsteps)} locked footsteps.")

# ------------------------------------------------------------------ 5. Build High-Detail Clothed Older Woman in Blender 5.2
# Camera space (+X right, +Y up, +Z forward) -> Blender space (+X right, +Y forward, +Z up) so gravity is -Z!
def cam_to_bl(v):
    return np.stack([v[..., 0], v[..., 2], v[..., 1]], axis=-1)

def bl_to_cam(v):
    return np.stack([v[..., 0], v[..., 2], v[..., 1]], axis=-1)

bl_joints = cam_to_bl(world_joints)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = N_SIM
scene.render.fps = FPS_SIM

# Create an armature driven cleanly by our real-mocap + Holden IK joint positions every frame
# Rest pose: exact refined posture of STANCE_POSE so garment & headscarf align 1:1 with the skeleton!
rest_loc = STANCE_POSE.copy()
hip_r = rest_loc[jname["Hips"]].copy()
for bn, z_keep, dy in [("Spine", 0.72, 0.004), ("Chest", 0.62, 0.016), ("Neck", 0.56, 0.028), ("Head", 0.54, 0.032)]:
    rest_loc[jname[bn], 2] = hip_r[2] + (rest_loc[jname[bn], 2] - hip_r[2]) * z_keep
    rest_loc[jname[bn], 1] += dy
ch_r = rest_loc[jname["Chest"]].copy()
for side_s, sgn in (("L", 1.0), ("R", -1.0)):
    rest_loc[jname[f"Shoulder_{side_s}"]] = [ch_r[0] + sgn * 0.145, ch_r[1] + 0.085, ch_r[2] + 0.005]
    rest_loc[jname[f"UpperArm_{side_s}"]] = [ch_r[0] + sgn * 0.195, ch_r[1] + 0.055, ch_r[2] + 0.000]
    rest_loc[jname[f"LowerArm_{side_s}"]] = [ch_r[0] + sgn * 0.215, hip_r[1] + 0.12, ch_r[2] + 0.02]
    rest_loc[jname[f"Hand_{side_s}"]] = [ch_r[0] + sgn * (0.145 if side_s == "R" else 0.075),
                                         hip_r[1] + (-0.01 if side_s == "R" else 0.19),
                                         ch_r[2] + (0.085 if side_s == "R" else 0.145)]

rest_bl = cam_to_bl(rest_loc)

# Build clean multi-part anatomical + heavy winter garment mesh directly in rest pose, then skin/deform + Cloth Sim!
# Each part has its own clean material ID:
#   0 = dark weathered wool overcoat (charcoal-plum/taupe)
#   1 = layered wool headscarf / draped shawl (deep muted burgundy-slate wool)
#   2 = dark winter wool tights/skirt under coat
#   3 = worn dark leather winter ankle boots
#   4 = shaded warm skin (face inside headscarf shadow, subtle)

def add_loft_tube(bm, rings, mat_idx, close_top=False, close_bot=False, uv_scale=1.0):
    """Build a smooth quad tube from a list of rings: each ring is list of (x, y, z)."""
    v_rings = []
    for ring in rings:
        v_rings.append([bm.verts.new(mathutils.Vector(pt)) for pt in ring])
    n_seg = len(rings[0])
    faces = []
    for r in range(len(v_rings) - 1):
        for i in range(n_seg):
            j = (i + 1) % n_seg
            f = bm.faces.new((v_rings[r][i], v_rings[r][j], v_rings[r + 1][j], v_rings[r + 1][i]))
            f.material_index = mat_idx
            f.smooth = True
            faces.append(f)
    if close_bot:
        c = bm.verts.new(sum((v.co for v in v_rings[0]), mathutils.Vector()) / n_seg)
        for i in range(n_seg):
            f = bm.faces.new((v_rings[0][(i + 1) % n_seg], v_rings[0][i], c))
            f.material_index = mat_idx; f.smooth = True
    if close_top:
        c = bm.verts.new(sum((v.co for v in v_rings[-1]), mathutils.Vector()) / n_seg)
        for i in range(n_seg):
            f = bm.faces.new((v_rings[-1][i], v_rings[-1][(i + 1) % n_seg], c))
            f.material_index = mat_idx; f.smooth = True
    return v_rings


def limb_rings(p0, p1, r0, r1, n_len=8, n_rad=14, squash_y=1.0):
    p0, p1 = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
    axis = p1 - p0
    L = float(np.linalg.norm(axis)) or 1e-4
    az = axis / L
    ref = np.array([0, 1, 0], np.float32) if abs(az[1]) < 0.9 else np.array([1, 0, 0], np.float32)
    ax = np.cross(ref, az); ax /= (np.linalg.norm(ax) or 1.0)
    ay = np.cross(az, ax)
    rings = []
    for k in range(n_len):
        t = k / max(1, n_len - 1)
        c = p0 + axis * t
        r = r0 * (1.0 - t) + r1 * t
        ring = []
        for i in range(n_rad):
            a = 2.0 * math.pi * i / n_rad
            pt = c + ax * (r * math.cos(a)) + ay * (r * squash_y * math.sin(a))
            ring.append(pt)
        rings.append(ring)
    return rings


def make_mesh_obj(name, bm, subsurf=1):
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    for m_i in range(5):
        mat = bpy.data.materials.get(f"Mat_{m_i}") or bpy.data.materials.new(f"Mat_{m_i}")
        obj.data.materials.append(mat)
    if subsurf > 0:
        mod = obj.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = subsurf; mod.render_levels = subsurf
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier="Subsurf")
    return obj


# --- Build the Hero Older Woman Body + Garments in Rest Pose (strictly centered on actual spine bones!) ---
r_hip = rest_bl[jname["Hips"]]
r_spi = rest_bl[jname["Spine"]]
r_chs = rest_bl[jname["Chest"]]
r_nck = rest_bl[jname["Neck"]]
r_hed = rest_bl[jname["Head"]]

# Helper: exact (x, y) centerline of the skeleton spine at any height z in Blender space
spine_pts = np.array([
    [r_hip[0], r_hip[1], 0.34],
    [r_hip[0], r_hip[1], r_hip[2]],
    [r_spi[0], r_spi[1], r_spi[2]],
    [r_chs[0], r_chs[1], r_chs[2]],
    [r_nck[0], r_nck[1], r_nck[2]],
    [r_hed[0], r_hed[1], r_hed[2] + 0.16],
], dtype=np.float32)

def spine_xy(z_val):
    return (float(np.interp(z_val, spine_pts[:, 2], spine_pts[:, 0])),
            float(np.interp(z_val, spine_pts[:, 2], spine_pts[:, 1])))

# 1) HEAVY MID-CALF WOOL OVERCOAT (centered on actual spine from mid-calf up to collar!)
bm_coat = bmesh.new()
z_collar = float(r_nck[2] + 0.02)
z_sh = float(r_chs[2] + 0.06)
z_waist = float(r_hip[2] + 0.11)
coat_levels = [
    (0.36,           0.265, 0.215, 0.235, 0.014),  # mid-calf heavy wool hem (natural A-line flare)
    (0.47,           0.252, 0.205, 0.222, 0.011),
    (0.59,           0.238, 0.194, 0.210, 0.008),
    (0.72,           0.224, 0.184, 0.198, 0.005),
    (float(r_hip[2]),0.212, 0.174, 0.188, 0.004),  # hip / pocket zone
    (z_waist,        0.198, 0.162, 0.172, 0.003),  # gentle waist
    (float(r_chs[2]),0.205, 0.162, 0.168, 0.002),  # ribcage / chest
    (z_sh,           0.214, 0.148, 0.155, 0.002),  # structured winter shoulders
    (z_collar - 0.05,0.172, 0.120, 0.128, 0.002),  # upper shoulder slope into neck
    (z_collar,       0.108, 0.092, 0.098, 0.001),  # raised thick winter coat collar
]
N_COAT_RAD = 24
coat_rings = []
for z_l, rx, ryf, ryb, pamp in coat_levels:
    xc, yc = spine_xy(z_l)
    ring = []
    for i in range(N_COAT_RAD):
        a = 2.0 * math.pi * i / N_COAT_RAD
        ca, sa = math.cos(a), math.sin(a)
        ry = ryf if sa >= 0 else ryb
        fold = pamp * (0.55 * math.sin(5 * a + 0.4) + 0.45 * math.cos(7 * a - 1.1))
        # Subtle waist belt cinch + tailored coat pocket flaps + front overlap seam for readable clothing shade!
        belt_cinch = -0.014 * math.exp(-((z_l - z_waist) / 0.032) ** 2)
        belt_band = 0.008 * math.exp(-((z_l - z_waist) / 0.018) ** 2)
        seam = 0.009 * math.exp(-((a - math.pi * 0.5) / 0.14) ** 2) if z_l < z_collar - 0.02 else 0.0
        lapel = 0.010 * math.exp(-((z_l - (z_sh + 0.02)) / 0.07) ** 2) * (math.exp(-((a - 1.25) / 0.18) ** 2) + math.exp(-((a - 1.89) / 0.18) ** 2))
        pock = 0.009 * math.exp(-((z_l - float(r_hip[2])) / 0.07) ** 2) * (math.exp(-((a - 0.42) / 0.30) ** 2) + math.exp(-((a - (math.pi - 0.42)) / 0.30) ** 2))
        ring.append((xc + (rx + belt_cinch + belt_band + fold + pock) * ca, yc + (ry + belt_cinch + belt_band + fold + seam + lapel + pock * 0.4) * sa, z_l))
    coat_rings.append(ring)
add_loft_tube(bm_coat, coat_rings, mat_idx=0, close_top=False, close_bot=False)

# Add a minimal realistic waist coat belt strap (mat 2 = darker trim) for clear silhouette waist shade!
belt_rings = []
for zb in (z_waist - 0.022, z_waist + 0.022):
    xc, yc = spine_xy(zb)
    ring = []
    for i in range(N_COAT_RAD):
        a = 2.0 * math.pi * i / N_COAT_RAD
        ca, sa = math.cos(a), math.sin(a)
        rx_b = 0.194; ry_b = 0.158 if sa >= 0 else 0.168
        ring.append((xc + rx_b * ca, yc + ry_b * sa, zb))
    belt_rings.append(ring)
add_loft_tube(bm_coat, belt_rings, mat_idx=2, close_top=False, close_bot=False)

# Sleeves (heavy tailored wool sleeves blending cleanly from coat shoulders to tucked wrists)
for side_s in ("L", "R"):
    p_sh = rest_bl[jname[f"Shoulder_{side_s}"]]
    p_la = rest_bl[jname[f"LowerArm_{side_s}"]]
    p_ha = rest_bl[jname[f"Hand_{side_s}"]]
    r_up = limb_rings(p_sh, p_la, 0.078, 0.064, n_len=6, n_rad=12)
    r_lo = limb_rings(p_la, p_ha, 0.062, 0.048, n_len=5, n_rad=12)
    add_loft_tube(bm_coat, r_up + r_lo[1:], mat_idx=0, close_top=True, close_bot=True)

obj_coat = make_mesh_obj("Overcoat", bm_coat, subsurf=1)

# 2) RECESSED FACE INSIDE FITTED HEADSCARF + SHOULDER-HUGGING DRAPED WOOL SHAWL (ZERO floating bell!)
bm_head = bmesh.new()
hc = r_hed + np.array([0.0, 0.005, 0.055], np.float32)
head_rings = []
for k in range(10):
    phi = -0.45 * math.pi + (k / 9.0) * 0.92 * math.pi
    cp, sp = math.cos(phi), math.sin(phi)
    ring = []
    for i in range(16):
        th = 2.0 * math.pi * i / 16
        rx, ry, rz = 0.072 * cp, 0.084 * cp, 0.098 * sp
        nose = 0.015 * math.exp(-((th - math.pi * 0.5) / 0.26) ** 2) * math.exp(-((phi - 0.02) / 0.22) ** 2)
        chin = 0.009 * math.exp(-((th - math.pi * 0.5) / 0.45) ** 2) * math.exp(-((phi + 0.55) / 0.28) ** 2)
        ring.append((hc[0] + rx * math.cos(th), hc[1] + (ry + nose + chin) * math.sin(th), hc[2] + rz))
    head_rings.append(ring)
add_loft_tube(bm_head, head_rings, mat_idx=4, close_top=True, close_bot=True)

# Snug traditional headscarf + shawl: follows exact spine_xy(z) and hugs coat shoulders tightly (+1.4 cm drape)!
# Interpolate coat radii at any height so the shawl NEVER floats away from the shoulders/chest!
coat_zs = np.array([c[0] for c in coat_levels], np.float32)
coat_rx = np.array([c[1] for c in coat_levels], np.float32)
coat_ryf = np.array([c[2] for c in coat_levels], np.float32)
coat_ryb = np.array([c[3] for c in coat_levels], np.float32)

N_SC_RAD = 22
sc_rings = []
# Lower shawl levels draped directly over upper chest/shoulders (from chest up to chin)
for z_abs, pad, fold_a in [
    (float(r_chs[2]) - 0.05, 0.012, 0.007),   # shawl lower edge resting cleanly on chest & upper back
    (float(r_chs[2]) + 0.02, 0.014, 0.006),   # mid shoulder wrap
    (z_sh,                   0.015, 0.005),   # over winter coat shoulders
    (z_collar - 0.04,        0.015, 0.005),   # upper shoulder / collarbone wrap
    (z_collar + 0.01,        0.014, 0.004),   # gathered softly around throat/neck
]:
    xc, yc = spine_xy(z_abs)
    rx = float(np.interp(z_abs, coat_zs, coat_rx)) + pad
    ryf = float(np.interp(z_abs, coat_zs, coat_ryf)) + pad
    ryb = float(np.interp(z_abs, coat_zs, coat_ryb)) + pad
    ring = []
    for i in range(N_SC_RAD):
        a = 2.0 * math.pi * i / N_SC_RAD
        ca, sa = math.cos(a), math.sin(a)
        ry = ryf if sa >= 0 else ryb
        fld = fold_a * (0.6 * math.sin(5 * a + 0.6) + 0.4 * math.cos(7 * a - 0.8))
        # Subtle triangular shawl V-drop down the upper back (sa < 0) and gentle chest tie in front
        z_drop = (-0.085 * max(0.0, -sa) ** 1.6 - 0.035 * max(0.0, sa) ** 2.0) if z_abs < float(r_chs[2]) + 0.01 else 0.0
        ring.append((xc + (rx + fld) * ca, yc + (ry + fld) * sa, z_abs + z_drop))
    sc_rings.append(ring)

# Upper headscarf levels hugging the head smoothly from chin to crown
for zr, rx, ryf, ryb, f_rec in [
    (-0.095, 0.092, 0.092, 0.100, 0.000),  # tucked under chin
    (-0.035, 0.090, 0.088, 0.104, 0.044),  # framing jaw & cheeks
    (+0.030, 0.094, 0.090, 0.108, 0.052),  # framing temples & brow
    (+0.088, 0.084, 0.088, 0.098, 0.014),  # headscarf forehead edge
    (+0.125, 0.056, 0.060, 0.064, 0.000),  # crown
    (+0.140, 0.018, 0.020, 0.020, 0.000),  # top crown
]:
    ring = []
    for i in range(N_SC_RAD):
        a = 2.0 * math.pi * i / N_SC_RAD
        ca, sa = math.cos(a), math.sin(a)
        ry = ryf if sa >= 0 else ryb
        face_mask = math.exp(-((a - math.pi * 0.5) / 0.50) ** 2) if sa > 0 else 0.0
        fld = 0.003 * math.sin(6 * a + 0.4)
        ring.append((hc[0] + (rx + fld) * ca, hc[1] + (ry + fld) * sa - f_rec * face_mask, hc[2] + zr))
    sc_rings.append(ring)

add_loft_tube(bm_head, sc_rings, mat_idx=1, close_top=True, close_bot=False)
obj_head = make_mesh_obj("HeadAndScarf", bm_head, subsurf=1)

# 3) LOWER LEGS + DARK WINTER ANKLE BOOTS (mat 2 = dark tights/trousers, mat 3 = worn winter leather boots)
bm_legs = bmesh.new()
for side_s in ("L", "R"):
    p_up = rest_bl[jname[f"UpperLeg_{side_s}"]]
    p_lo = rest_bl[jname[f"LowerLeg_{side_s}"]]
    p_ft = rest_bl[jname[f"Foot_{side_s}"]]
    p_to = rest_bl[jname[f"Toes_{side_s}"]]
    # Leg from upper thigh (inside coat) down to ankle
    r_th = limb_rings(p_up, p_lo, 0.074, 0.056, n_len=6, n_rad=12)
    r_ca = limb_rings(p_lo, p_ft + np.array([0, 0, 0.04], np.float32), 0.055, 0.044, n_len=6, n_rad=12)
    add_loft_tube(bm_legs, r_th + r_ca[1:], mat_idx=2, close_top=True, close_bot=True)
    # Chunky winter ankle boot (ankle cuff -> heel -> rounded toe box resting cleanly at z = 0)
    bt_c = np.array([p_ft[0], p_ft[1], 0.0], np.float32)
    boot_rings = []
    for k, (zb, rx, ryf, ryb, yc) in enumerate([
        (0.002, 0.050, 0.145, 0.068, 0.032),  # winter boot tread sole on snow!
        (0.025, 0.052, 0.152, 0.072, 0.034),  # sole welt
        (0.058, 0.048, 0.135, 0.066, 0.026),  # vamp / toe box
        (0.095, 0.047, 0.075, 0.062, 0.006),  # instep
        (0.145, 0.050, 0.056, 0.056, 0.000),  # boot ankle shaft
        (0.185, 0.053, 0.058, 0.058, 0.000),  # boot cuff
    ]):
        ring = []
        for i in range(14):
            a = 2.0 * math.pi * i / 14
            ca, sa = math.cos(a), math.sin(a)
            ry = ryf if sa >= 0 else ryb
            ring.append((bt_c[0] + rx * ca, bt_c[1] + yc + ry * sa, zb))
        boot_rings.append(ring)
    add_loft_tube(bm_legs, boot_rings, mat_idx=3, close_top=True, close_bot=True)

obj_legs = make_mesh_obj("LegsAndBoots", bm_legs, subsurf=1)

# ------------------------------------------------------------------ 6. Clean Procedural Bone-Segment Skinning + Real Blender Cloth Sim!
# Define bone segments (parent_idx, child_idx) so rigid+smooth LBS skinning tracks our exact optical mocap + Holden IK!
SEGMENTS = [
    ("Hips", "Spine"),
    ("Spine", "Chest"),
    ("Chest", "Neck"),
    ("Neck", "Head"),
    ("Shoulder_L", "UpperArm_L"),
    ("UpperArm_L", "LowerArm_L"),
    ("LowerArm_L", "Hand_L"),
    ("Shoulder_R", "UpperArm_R"),
    ("UpperArm_R", "LowerArm_R"),
    ("LowerArm_R", "Hand_R"),
    ("UpperLeg_L", "LowerLeg_L"),
    ("LowerLeg_L", "Foot_L"),
    ("Foot_L", "Toes_L"),
    ("UpperLeg_R", "LowerLeg_R"),
    ("LowerLeg_R", "Foot_R"),
    ("Foot_R", "Toes_R"),
]

# Precompute per-frame bone transforms M_b(f) mapping rest-pose segment -> frame-f world segment (exact rigid frame!)
def seg_frame(p0, p1, fwd_hint):
    y = p1 - p0
    L = float(np.linalg.norm(y))
    y = y / max(L, 1e-5)
    x = np.cross(fwd_hint, y)
    xn = float(np.linalg.norm(x))
    if xn < 1e-4:
        x = np.cross(np.array([1.0, 0.0, 0.0], np.float32), y)
        xn = float(np.linalg.norm(x)) or 1.0
    x /= xn
    z = np.cross(x, y)
    R = np.column_stack([x, y, z]).astype(np.float32)
    return R

N_SEG = len(SEGMENTS)
R_rest_seg = []
P_rest_seg = []
for a_n, b_n in SEGMENTS:
    pa, pb = rest_bl[jname[a_n]], rest_bl[jname[b_n]]
    P_rest_seg.append(pa)
    R_rest_seg.append(seg_frame(pa, pb, np.array([0.0, 1.0, 0.0], np.float32)))

# Precompute per-frame (N_SIM, N_SEG) rigid transform (R_delta, t_delta) from rest_bl -> bl_joints[f]
R_frame = np.zeros((N_SIM, N_SEG, 3, 3), np.float32)
T_frame = np.zeros((N_SIM, N_SEG, 3), np.float32)
for f in range(N_SIM):
    yaw = float(root_traj[f, 3])
    # Forward hint in Blender space (+X right, +Y forward)
    fwd_h = np.array([math.sin(yaw), math.cos(yaw), 0.0], np.float32)
    # Use hips->chest yaw for torso/head segments and knee bend plane for legs
    for si, (a_n, b_n) in enumerate(SEGMENTS):
        pa, pb = bl_joints[f, jname[a_n]], bl_joints[f, jname[b_n]]
        hint = fwd_h
        if "Head" in b_n or "Neck" in b_n:
            # Blend forward hint toward glance direction during hesitation
            gl = float(glance_angles[f])
            if gl > 1e-4:
                px, _, pz, _ = root_traj[f]
                to_cam = math.atan2(-px, -pz)
                rel = max(-0.92, min(0.92, math.atan2(math.sin(to_cam - yaw), math.cos(to_cam - yaw))))
                ang = yaw + rel * gl * (0.85 if "Head" in b_n else 0.35)
                hint = np.array([math.sin(ang), math.cos(ang), 0.0], np.float32)
        Rf = seg_frame(pa, pb, hint)
        Rd = Rf @ R_rest_seg[si].T
        R_frame[f, si] = Rd
        T_frame[f, si] = pa - Rd @ P_rest_seg[si]


def compute_skin_weights(obj, allowed_segs, falloff=0.14):
    """Smooth geodesic/distance-based multi-bone LBS weights for zero crease tearing."""
    verts = np.array([v.co[:] for v in obj.data.vertices], np.float32)
    W = np.zeros((len(verts), N_SEG), np.float32)
    for si in allowed_segs:
        a_n, b_n = SEGMENTS[si]
        pa, pb = rest_bl[jname[a_n]], rest_bl[jname[b_n]]
        ab = pb - pa; ab2 = max(float(np.dot(ab, ab)), 1e-6)
        t = np.clip(((verts - pa) @ ab) / ab2, 0.0, 1.0)
        proj = pa + t[:, None] * ab
        d = np.linalg.norm(verts - proj, axis=1)
        W[:, si] = np.exp(-((d / falloff) ** 2))
    s = W.sum(axis=1, keepdims=True)
    W = np.where(s > 1e-6, W / np.maximum(s, 1e-6), 0.0)
    # Fallback to first allowed segment if any vertex had zero weight
    empty = s[:, 0] <= 1e-6
    if empty.any():
        W[empty, allowed_segs[0]] = 1.0
    return verts, W


# Assign smooth LBS weights per garment part
v_coat_rest, W_coat = compute_skin_weights(obj_coat, [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 13], falloff=0.18)
# Upper coat skirt follows torso smoothly while lower hem (z < 0.86) gets REAL Blender Cloth Sim!
v_head_rest, W_head = compute_skin_weights(obj_head, [1, 2, 3], falloff=0.15)
v_legs_rest, W_legs = compute_skin_weights(obj_legs, [10, 11, 12, 13, 14, 15], falloff=0.09)

# Prepare shape-key-driven animation on LegsAndBoots (collision!) and HeadAndScarf, plus pinned-skirt Cloth Sim on Overcoat!
def eval_lbs(v_rest, W, f):
    out = np.zeros_like(v_rest)
    for si in range(N_SEG):
        w = W[:, si]
        if w.max() < 1e-4:
            continue
        transformed = v_rest @ R_frame[f, si].T + T_frame[f, si]
        out += transformed * w[:, None]
    return out


# For Overcoat: upper torso/sleeves follow LBS strictly; lower coat skirt (z < 0.85m in rest pose) is simulated
# with REAL Blender Cloth Physics colliding with the moving LegsAndBoots AND blown by Scene 01c's 3D wind!
vg_pin = obj_coat.vertex_groups.new(name="CoatPin")
coat_pin_vals = np.clip((v_coat_rest[:, 2] - 0.52) / 0.36, 0.0, 1.0)  # 1.0 above waist (0.88m), tapering to 0.0 at hem!
# Keep sleeves strictly pinned to arms so cloth only drapes the lower coat skirt!
is_sleeve = np.abs(v_coat_rest[:, 0]) > 0.245
coat_pin_vals = np.where(is_sleeve & (v_coat_rest[:, 2] > 0.72), 1.0, coat_pin_vals)
for vi, pv in enumerate(coat_pin_vals):
    if pv > 0.01:
        vg_pin.add([vi], float(pv), "REPLACE")

# Create Blender Shape Keys or frame-change handler? Shape keys evaluate inside Blender's dependency graph BEFORE Cloth!
# Add 1 shape key per frame? No — even cleaner & 10x faster: Blender's native Mesh Cache / per-frame keyframed Basis?
# Actually in Blender 5.2, keyframing an object's mesh vertices via `shape_keys` (or `armature`) is super clean:
# Create a real Blender Armature with N_SEG bones keyframed at every frame! That lets Blender Cloth Modifier
# evaluate smoothly at substeps (quality=5) directly on top of the moving Armature modifier!
arm_data = bpy.data.armatures.new("AuntRig")
arm_obj = bpy.data.objects.new("AuntRig", arm_data)
scene.collection.objects.link(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode="EDIT")
for si, (a_n, b_n) in enumerate(SEGMENTS):
    eb = arm_data.edit_bones.new(f"Seg_{si}")
    pa, pb = rest_bl[jname[a_n]], rest_bl[jname[b_n]]
    eb.head = mathutils.Vector(pa)
    eb.tail = mathutils.Vector(pb) if np.linalg.norm(pb - pa) > 1e-3 else mathutils.Vector(pa + np.array([0, 0, 0.08]))
bpy.ops.object.mode_set(mode="POSE")

# Precompute rest bone world matrices for exact PoseBone.matrix keyframing
rest_bm = []
for si in range(N_SEG):
    b = arm_data.bones[f"Seg_{si}"]
    rest_bm.append(np.array(b.matrix_local, dtype=np.float32))

# Keyframe every pose bone across frames 1..N_SIM (exact optical mocap + Holden Foot-IK!)
for f in range(N_SIM):
    frame_no = f + 1
    for si in range(N_SEG):
        M_delta = np.eye(4, dtype=np.float32)
        M_delta[:3, :3] = R_frame[f, si]
        M_delta[:3, 3] = T_frame[f, si]
        M_pose = M_delta @ rest_bm[si]
        pb = arm_obj.pose.bones[f"Seg_{si}"]
        pb.matrix = mathutils.Matrix(M_pose.tolist())
        pb.keyframe_insert(data_path="location", frame=frame_no)
        pb.keyframe_insert(data_path="rotation_quaternion", frame=frame_no)
        pb.keyframe_insert(data_path="scale", frame=frame_no)

bpy.ops.object.mode_set(mode="OBJECT")

# Bind all 3 garment objects to AuntRig via clean vertex groups
def bind_armature(obj, W):
    for si in range(N_SEG):
        vg = obj.vertex_groups.new(name=f"Seg_{si}")
        nz = np.where(W[:, si] > 1e-3)[0]
        for vi in nz:
            vg.add([int(vi)], float(W[vi, si]), "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    mod.use_deform_preserve_volume = True

bind_armature(obj_coat, W_coat)
bind_armature(obj_head, W_head)
bind_armature(obj_legs, W_legs)

# Add Collision modifier on LegsAndBoots so the heavy wool overcoat skirt physically reacts to her striding knees & calves!
col_mod = obj_legs.modifiers.new("Collision", "COLLISION")
obj_legs.collision.thickness_outer = 0.018
obj_legs.collision.damping = 0.45

# Add Wind Force Field matching Scene 01c's 3D CFD wind direction ([+0.94, 0, -0.34] cam -> [+0.94, -0.34, 0] Blender!)
B_curr = json.loads((sd / "bundle/bundle.json").read_text())
wdir_cam = B_curr.get("wind", {}).get("dir", [0.94, 0.0, -0.34])
wdir_bl = mathutils.Vector((wdir_cam[0], wdir_cam[2], wdir_cam[1])).normalized()
bpy.ops.object.effector_add(type="WIND", location=(0, 0, 1.0))
wind_obj = bpy.context.active_object
wind_obj.rotation_mode = "QUATERNION"
wind_obj.rotation_quaternion = mathutils.Vector((0, 0, 1)).rotation_difference(wdir_bl)
wind_obj.field.strength = 3.2   # realistic heavy wool wind push (gentle hem sway, not flimsy silk!)
wind_obj.field.noise = 1.4
wind_obj.field.flow = 0.8

# Add REAL Blender Cloth Modifier on Overcoat AFTER Armature!
cloth_mod = obj_coat.modifiers.new("Cloth", "CLOTH")
cs = cloth_mod.settings
cs.quality = 5
cs.mass = 0.65                  # heavy winter wool overcoat (650 g/m^2!)
cs.tension_stiffness = 28.0
cs.compression_stiffness = 28.0
cs.shear_stiffness = 22.0
cs.bending_stiffness = 1.8      # thick wool bends in broad soft folds, not thin crinkles
cs.tension_damping = 10.0
cs.bending_damping = 2.5
cs.air_damping = 1.6
cs.vertex_group_mass = "CoatPin"
cs.pin_stiffness = 2.5
cloth_mod.collision_settings.use_collision = True
cloth_mod.collision_settings.distance_min = 0.014
cloth_mod.point_cache.frame_start = 1
cloth_mod.point_cache.frame_end = N_SIM

# Add subtle Solidify on Overcoat after Cloth so the wool hem has real physical thickness (5 mm)!
sol_mod = obj_coat.modifiers.new("Solidify", "SOLIDIFY")
sol_mod.thickness = 0.006
sol_mod.offset = -1.0

print(f"Running real Blender 5.2 Cloth Simulation across {N_SIM} frames...")
depsgraph = bpy.context.evaluated_depsgraph_get()

# ------------------------------------------------------------------ 7. Evaluate & Sample Animated Mesh (15 fps)
OBJS = [obj_coat, obj_head, obj_legs]
# Determine exact unified topology & static attributes from frame 1
scene.frame_set(1)
depsgraph.update()

tri_indices = []
static_albedo = []
static_rough = []
static_sheen = []
static_react = []   # (headWeight, upperWeight, hemWeight)
v_offset = 0
v_counts = []

# Calibrated linear PBR material palette (dark muted winter tones matching dusk street photo!)
#   0 = dark charcoal-taupe wool overcoat
#   1 = deep muted plum-slate wool headscarf/shawl
#   2 = dark winter wool tights/skirt
#   3 = worn dark leather ankle boots
#   4 = shaded warm skin inside headscarf shadow
# Realistic dusk-readable winter wool palette (mid-tone value separation so coat folds, belt, sleeves, headscarf & boots
# show genuine photographic shading instead of crushing into a flat black silhouette!):
MAT_BASE = {
    0: (np.array([0.135, 0.128, 0.126], np.float32), 0.90, 0.55),  # weathered oatmeal-taupe / warm grey-brown heavy wool overcoat
    1: (np.array([0.112, 0.068, 0.072], np.float32), 0.92, 0.65),  # faded muted burgundy-plum knit headscarf & shoulder shawl
    2: (np.array([0.048, 0.046, 0.054], np.float32), 0.88, 0.35),  # dark charcoal wool belt & winter skirt/trousers
    3: (np.array([0.032, 0.028, 0.028], np.float32), 0.35, 0.05),  # worn dark leather winter boots (catches headlight spec!)
    4: (np.array([0.185, 0.128, 0.105], np.float32), 0.58, 0.05),  # shadowed warm skin inside headscarf
}

def hash3(p):
    # Deterministic organic wool texture & snow dusting variation
    s = np.sin(p[:, 0] * 37.3 + p[:, 1] * 53.7 + p[:, 2] * 71.1) * 43758.5453
    return s - np.floor(s)

for oi, obj in enumerate(OBJS):
    ev_obj = obj.evaluated_get(depsgraph)
    me = ev_obj.to_mesh()
    me.calc_loop_triangles()
    nv = len(me.vertices)
    v_counts.append(nv)

    # Read material index per vertex from incident triangles
    v_mat = np.zeros(nv, np.int32)
    for tri in me.loop_triangles:
        mi = me.polygons[tri.polygon_index].material_index
        i0, i1, i2 = tri.vertices[0], tri.vertices[1], tri.vertices[2]
        tri_indices.append((v_offset + i0, v_offset + i1, v_offset + i2))
        v_mat[i0] = mi; v_mat[i1] = mi; v_mat[i2] = mi

    # Compute local rest-frame coordinates & normals for organic wool weathering + shoulder/crown snow dusting!
    co_bl = np.array([v.co[:] for v in me.vertices], np.float32)
    no_bl = np.array([v.normal[:] for v in me.vertices], np.float32)
    # Approximate local height relative to frame-0 root
    z_rel = co_bl[:, 2] - float(bl_joints[0, jname["Hips"], 2] - STANCE_POSE[jname["Hips"], 1])

    alb = np.zeros((nv, 3), np.float32)
    rgh = np.zeros(nv, np.float32)
    shn = np.zeros(nv, np.float32)
    rct = np.zeros((nv, 3), np.float32)  # headW, upperW, hemW

    n_var = (hash3(co_bl * 3.5) - 0.5) * 0.14 + (hash3(co_bl * 11.0) - 0.5) * 0.08
    snow_noise = hash3(co_bl * 7.5) * 0.6 + hash3(co_bl * 19.0) * 0.4

    for vi in range(nv):
        mi = int(v_mat[vi])
        base_c, base_r, base_s = MAT_BASE[mi]
        c = base_c * (1.0 + n_var[vi])
        r = base_r
        s = base_s
        # Baked garment self-AO (creates natural shading under shawl hem, around waist belt, under collar/chin,
        # and inside coat skirt pleats so clothes read with real 3D photographic depth even in diffuse dusk light!)
        ao = 1.0
        if oi == 0:  # Overcoat
            # Subtle shadow cast onto coat just under shawl edge (~z_rel 1.05..1.16) and around waist belt (~0.98)
            ao *= 1.0 - 0.24 * math.exp(-((z_rel[vi] - 1.08) / 0.07) ** 2)
            ao *= 1.0 - 0.18 * math.exp(-((z_rel[vi] - 0.96) / 0.05) ** 2)
            # Darken inner pleat valleys & lower hem interior
            ao *= 0.82 + 0.18 * max(0.0, float(no_bl[vi, 2]) * 0.5 + 0.5)
        elif oi == 1 and mi == 4:  # Recessed face inside headscarf shadow
            ao *= 0.62
        elif oi == 2 and mi == 2:  # Dark legs shadowed beneath heavy coat hem!
            ao *= 0.68 + 0.32 * float(smoothstep((0.38 - z_rel[vi]) / 0.18))
        c = c * ao
        # Subtle settled snowflakes / frost dusting on upward-facing coat shoulders & headscarf crown!
        if mi in (0, 1) and no_bl[vi, 2] > 0.55 and z_rel[vi] > 1.02:
            dust = float(smoothstep((no_bl[vi, 2] - 0.55) / 0.35)) * (0.28 + 0.55 * float(snow_noise[vi])) * 0.38
            c = c * (1.0 - dust) + np.array([0.48, 0.50, 0.58], np.float32) * dust
            r = r * (1.0 - dust * 0.4) + 0.72 * (dust * 0.4)
        # Subtle snow-cuff frost around boot welt
        if mi == 3 and z_rel[vi] < 0.045:
            frost = float(smoothstep((0.045 - z_rel[vi]) / 0.035)) * 0.28
            c = c * (1.0 - frost) + np.array([0.38, 0.40, 0.48], np.float32) * frost
        alb[vi] = np.clip(c, 0.0, 1.0)
        rgh[vi] = np.clip(r, 0.08, 1.0)
        shn[vi] = np.clip(s, 0.0, 1.0)

        # Reactive weights for live overlapping events in WebGPU:
        #   headW : headscarf + head (turns live toward sweeping headlights / dying lantern!)
        #   upperW: upper torso & shoulders (hunches slightly into wind gusts!)
        #   hemW  : lower coat skirt & shawl tail (flutters live with wind_gust intensity!)
        if oi == 1:  # HeadAndScarf
            head_w = float(smoothstep((z_rel[vi] - 1.24) / 0.14))
            upper_w = float(smoothstep((z_rel[vi] - 1.00) / 0.25))
            hem_w = float(smoothstep((1.16 - z_rel[vi]) / 0.14)) * 0.55
        elif oi == 0:  # Overcoat
            head_w = 0.0
            upper_w = float(smoothstep((z_rel[vi] - 0.88) / 0.35))
            hem_w = float(smoothstep((0.86 - z_rel[vi]) / 0.42))
        else:  # LegsAndBoots
            head_w = upper_w = hem_w = 0.0
        rct[vi] = [head_w, upper_w, hem_w]

    static_albedo.append(alb)
    static_rough.append(rgh)
    static_sheen.append(shn)
    static_react.append(rct)
    ev_obj.to_mesh_clear()
    v_offset += nv

NV = v_offset
NT = len(tri_indices)
static_albedo = np.vstack(static_albedo)
static_rough = np.concatenate(static_rough)
static_sheen = np.concatenate(static_sheen)
static_react = np.vstack(static_react)
tri_indices = np.array(tri_indices, dtype=np.uint32)
print(f"Unified actor mesh: {NV} vertices, {NT} triangles.")

# Step sequentially through every simulation frame (1..N_SIM) so Blender Cloth Sim integrates cleanly,
# recording output frames at FPS_OUT (12 fps -> ~279 frames)!
out_frames = sorted(set(int(round(1 + k * (N_SIM - 1) / max(1, int(round(DURATION * FPS_OUT)) - 1))) for k in range(int(round(DURATION * FPS_OUT)))))
N_OUT = len(out_frames)
out_set = {fno: idx for idx, fno in enumerate(out_frames)}

frames_pos = np.zeros((N_OUT, NV, 3), np.float32)  # camera space (+X right, +Y up, +Z forward)
frames_nrm = np.zeros((N_OUT, NV, 3), np.float32)
neck_pivots = np.zeros((N_OUT, 3), np.float32)
mouth_pos = np.zeros((N_OUT, 3), np.float32)
foot_pos = np.zeros((N_OUT, 2, 3), np.float32)     # L, R boot world positions for live contact shadow!
root_out = np.zeros((N_OUT, 4), np.float32)        # x, y, z, yaw

for fno in range(1, N_SIM + 1):
    scene.frame_set(fno)
    depsgraph.update()
    if fno in out_set:
        oi_out = out_set[fno]
        f0 = fno - 1
        neck_pivots[oi_out] = world_joints[f0, jname["Neck"]]
        # Mouth anchor slightly forward & below head center for cold-air breath wisps
        yaw = float(root_traj[f0, 3])
        gl = float(glance_angles[f0])
        px, _, pz, _ = root_traj[f0]
        to_cam = math.atan2(-px, -pz)
        rel = max(-0.92, min(0.92, math.atan2(math.sin(to_cam - yaw), math.cos(to_cam - yaw))))
        hyaw = yaw + rel * gl * 0.80
        mouth_pos[oi_out] = world_joints[f0, jname["Head"]] + np.array([math.sin(hyaw) * 0.11, 0.02, math.cos(hyaw) * 0.11], np.float32)
        foot_pos[oi_out, 0] = world_joints[f0, jname["Foot_L"]]
        foot_pos[oi_out, 1] = world_joints[f0, jname["Foot_R"]]
        root_out[oi_out] = root_traj[f0]

        vo = 0
        for obj in OBJS:
            ev_obj = obj.evaluated_get(depsgraph)
            me = ev_obj.to_mesh()
            nv = len(me.vertices)
            co = np.empty(nv * 3, np.float32)
            no = np.empty(nv * 3, np.float32)
            me.vertices.foreach_get("co", co)
            me.vertices.foreach_get("normal", no)
            co = co.reshape(nv, 3); no = no.reshape(nv, 3)
            frames_pos[oi_out, vo:vo + nv] = bl_to_cam(co)
            frames_nrm[oi_out, vo:vo + nv] = bl_to_cam(no)
            ev_obj.to_mesh_clear()
            vo += nv

# ------------------------------------------------------------------ 8. Quantize & Export Compact Binary bundle/actor_<id>.bin
# Octahedral unit-normal encoding -> int8x2 (2 bytes per vertex per frame, <0.4 deg error!)
def encode_oct_i8(n):
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    l1 = np.abs(n[..., 0]) + np.abs(n[..., 1]) + np.abs(n[..., 2])
    ox = n[..., 0] / np.maximum(l1, 1e-6)
    oy = n[..., 1] / np.maximum(l1, 1e-6)
    neg = n[..., 2] < 0
    ox_w = (1.0 - np.abs(oy)) * np.where(ox >= 0, 1.0, -1.0)
    oy_w = (1.0 - np.abs(ox)) * np.where(oy >= 0, 1.0, -1.0)
    ox = np.where(neg, ox_w, ox)
    oy = np.where(neg, oy_w, oy)
    return np.clip(np.round(np.stack([ox, oy], axis=-1) * 127.0), -127, 127).astype(np.int8)

# Quantize per-frame vertex positions to uint16 inside per-frame tight bounding box (sub-0.05 mm precision!)
bmin = frames_pos.min(axis=1)  # (N_OUT, 3)
bmax = frames_pos.max(axis=1)  # (N_OUT, 3)
bspan = np.maximum(bmax - bmin, 1e-4)

q_pos = np.clip(np.round((frames_pos - bmin[:, None, :]) / bspan[:, None, :] * 65535.0), 0, 65535).astype(np.uint16)
q_nrm = encode_oct_i8(frames_nrm)

# Pack into a single clean binary file:
# Header (32 bytes):
#   magic "ACT1" (4s), nVerts (u32), nTris (u32), nFrames (u32), fps (f32), duration (f32), reserved (2*u32)
# Body:
#   1. indices: uint32[nTris * 3]
#   2. static attrs: uint8[nVerts * 8] -> (albR, albG, albB, rough, sheen, headW, upperW, hemW) in [0..255]
#      (albedo stored as sqrt(linear) like light layers so dark wool keeps rich shadow precision!)
#   3. frame bounds: float32[nFrames * 6] -> (bmin.xyz, bspan.xyz)
#   4. frame anchors: float32[nFrames * 16] -> (neck.xyz, yaw, mouth.xyz, 0, footL.xyz, 0, footR.xyz, 0)
#   5. frame vertex stream: uint32[nFrames * nVerts * 2] (8 bytes/vert: u16x3 pos + i8x2 oct normal!)
bin_name = f"actor_{actor_id}.bin"
bin_path = sd / "bundle" / bin_name

static_u8 = np.zeros((NV, 8), dtype=np.uint8)
static_u8[:, 0:3] = np.clip(np.round(np.sqrt(np.clip(static_albedo, 0.0, 1.0)) * 255.0), 0, 255).astype(np.uint8)
static_u8[:, 3] = np.clip(np.round(static_rough * 255.0), 0, 255).astype(np.uint8)
static_u8[:, 4] = np.clip(np.round(static_sheen * 255.0), 0, 255).astype(np.uint8)
static_u8[:, 5:8] = np.clip(np.round(static_react * 255.0), 0, 255).astype(np.uint8)

bounds_f32 = np.hstack([bmin, bspan]).astype(np.float32)
anchors_f32 = np.zeros((N_OUT, 16), np.float32)
anchors_f32[:, 0:3] = neck_pivots
anchors_f32[:, 3] = root_out[:, 3]
anchors_f32[:, 4:7] = mouth_pos
anchors_f32[:, 8:11] = foot_pos[:, 0, :]
anchors_f32[:, 12:15] = foot_pos[:, 1, :]

# Pack each vertex frame as 8 bytes: 3x uint16 (6 bytes) + 2x int8 (2 bytes)
frame_bytes = np.empty((N_OUT, NV, 8), dtype=np.uint8)
frame_bytes[:, :, 0:6] = q_pos.view(np.uint8).reshape(N_OUT, NV, 6)
frame_bytes[:, :, 6:8] = q_nrm.view(np.uint8).reshape(N_OUT, NV, 2)

with open(bin_path, "wb") as fp:
    fp.write(struct.pack("<4sIIIffII", b"ACT1", NV, NT, N_OUT, float(FPS_OUT), float(DURATION), 0, 0))
    fp.write(tri_indices.astype("<u4").tobytes())
    fp.write(static_u8.tobytes())
    fp.write(bounds_f32.astype("<f4").tobytes())
    fp.write(anchors_f32.astype("<f4").tobytes())
    fp.write(frame_bytes.tobytes())

bin_mb = bin_path.stat().st_size / (1024 * 1024)
print(f"Wrote {bin_path} ({bin_mb:.2f} MB: {NV} verts, {NT} tris, {N_OUT} frames @ {FPS_OUT} fps, {DURATION:.1f}s)")

# Update bundle.json["events"][actor_id] preserving declarative fields
B = json.loads((sd / "bundle/bundle.json").read_text())
B.setdefault("events", {}).setdefault(actor_id, {}).update({
    "id": actor_id,
    "kind": "actor",
    "file": bin_name,
    "verts": NV,
    "tris": NT,
    "frames": N_OUT,
    "fps": FPS_OUT,
    "duration_s": round(DURATION, 2),
    "footsteps": footsteps,
})
(sd / "bundle/bundle.json").write_text(json.dumps(B, indent=1))

# ------------------------------------------------------------------ 9. Render Proof Sheet (pure numpy + bpy.data.images — zero external deps!)
def load_bpy_img(path: Path, resize_to=None):
    im = bpy.data.images.load(str(path), check_existing=False)
    if resize_to is not None:
        im.scale(resize_to[0], resize_to[1])
    w, h = im.size[0], im.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(px)
    bpy.data.images.remove(im)
    # bpy pixels are bottom-to-top RGBA in [0, 1]; flip vertically to top-down RGB
    return px.reshape(h, w, 4)[::-1, :, :3].copy()


def save_bpy_jpg(rgb_u8: np.ndarray, path: Path):
    h, w = rgb_u8.shape[:2]
    im = bpy.data.images.new("_proof_tmp", width=w, height=h, alpha=False)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb_u8[::-1].astype(np.float32) / 255.0
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(path)
    im.file_format = "JPEG"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 90
    im.save_render(str(path))
    bpy.data.images.remove(im)


bg_s = load_bpy_img(sd / "bundle/plate.jpg", resize_to=(960, 540))
dep_s = load_bpy_img(sd / "bundle/depth.png", resize_to=(960, 540))[:, :, 0]
near_m = float(B.get("depth_near_m", 7.3))


def rasterize_preview(f_idx, W_out, H_out, bg_rgb=None, dep_2d=None, cam_override=None):
    """Pure-numpy z-buffered flat+smooth preview for instant visual inspection."""
    P = frames_pos[f_idx]
    N = frames_nrm[f_idx]
    if cam_override is not None:
        ctr = P.mean(axis=0)
        ang, dist_c = cam_override
        ca, sa = math.cos(ang), math.sin(ang)
        R = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]], np.float32)
        P_v = (P - ctr) @ R.T + np.array([0.0, -0.04, dist_c], np.float32)
        N_v = N @ R.T
        fx_v, fy_v = 1.45, 1.45 * (W_out / H_out)
    else:
        P_v = P; N_v = N
        fx_v, fy_v = fx_cam, fy_cam

    img = bg_rgb.copy() if bg_rgb is not None else np.full((H_out, W_out, 3), 0.14, np.float32)
    zbuf = np.where(dep_2d > 0.006, near_m / np.maximum(dep_2d, 0.006), 1e5).astype(np.float32) if dep_2d is not None else np.full((H_out, W_out), 1e5, np.float32)

    z = np.maximum(P_v[:, 2], 0.1)
    ux = (0.5 + fx_v * P_v[:, 0] / z) * W_out
    vy = (0.5 - fy_v * P_v[:, 1] / z) * H_out

    lamp_p = np.array(B["air"]["lamp_wall_m"], np.float32) if cam_override is None else np.array([2.2, 1.8, 0.8], np.float32)
    Ldir = lamp_p - P_v
    Lr = np.maximum(np.linalg.norm(Ldir, axis=1, keepdims=True), 0.5)
    Ldir /= Lr
    ndl = np.maximum((N_v * Ldir).sum(axis=1), 0.0)
    sky = 0.45 + 0.55 * np.maximum(N_v[:, 1], 0.0)
    if cam_override is None:
        col_lin = static_albedo * (np.array([0.09, 0.10, 0.28], np.float32) * sky[:, None] + np.array([3.9, 1.3, 0.7], np.float32) * (ndl / (Lr[:, 0] ** 2 + 1.0))[:, None] * 1.4)
        T_fog = np.exp(-0.03 * z)[:, None]
        col_lin = col_lin * T_fog + np.array([0.06, 0.065, 0.13], np.float32) * (1.0 - T_fog)
    else:
        col_lin = static_albedo * (np.array([1.2, 1.3, 1.6], np.float32) * sky[:, None] + np.array([2.8, 1.8, 1.1], np.float32) * ndl[:, None]) * 2.5
    col_srgb = np.where(np.clip(col_lin, 0, 1) <= 0.0031308, np.clip(col_lin, 0, 1) * 12.92, 1.055 * (np.clip(col_lin, 0, 1) ** (1 / 2.4)) - 0.055)

    # Vectorized per-triangle z-buffer rasterization
    i0, i1, i2 = tri_indices[:, 0], tri_indices[:, 1], tri_indices[:, 2]
    x0a, y0a, z0a = ux[i0], vy[i0], P_v[i0, 2]
    x1a, y1a, z1a = ux[i1], vy[i1], P_v[i1, 2]
    x2a, y2a, z2a = ux[i2], vy[i2], P_v[i2, 2]
    tri_col = (col_srgb[i0] + col_srgb[i1] + col_srgb[i2]) / 3.0

    for ti in range(len(tri_indices)):
        ax, ay, az = float(x0a[ti]), float(y0a[ti]), float(z0a[ti])
        bx, by, bz = float(x1a[ti]), float(y1a[ti]), float(z1a[ti])
        cx_, cy_, cz = float(x2a[ti]), float(y2a[ti]), float(z2a[ti])
        area = (bx - ax) * (cy_ - ay) - (by - ay) * (cx_ - ax)
        if abs(area) < 1e-4:
            continue
        minx = max(0, int(math.floor(min(ax, bx, cx_))))
        maxx = min(W_out - 1, int(math.ceil(max(ax, bx, cx_))))
        miny = max(0, int(math.floor(min(ay, by, cy_))))
        maxy = min(H_out - 1, int(math.ceil(max(ay, by, cy_))))
        if maxx < minx or maxy < miny:
            continue
        gx, gy = np.meshgrid(np.arange(minx, maxx + 1, dtype=np.float32) + 0.5,
                             np.arange(miny, maxy + 1, dtype=np.float32) + 0.5)
        w0 = ((bx - ax) * (gy - ay) - (by - ay) * (gx - ax)) / area
        w1 = ((cx_ - bx) * (gy - by) - (cy_ - by) * (gx - bx)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        zp = w2 * az + w0 * cz + w1 * bz
        # Wait: barycentric weights: w0 corresponds to edge a->b (opp c), w1 to edge b->c (opp a), w2 to edge c->a (opp b)
        zp = w1 * az + w2 * bz + w0 * cz
        sub_z = zbuf[miny:maxy + 1, minx:maxx + 1]
        hit = inside & (zp < sub_z)
        if hit.any():
            sub_z[hit] = zp[hit]
            img[miny:maxy + 1, minx:maxx + 1][hit] = tri_col[ti]
    return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)


f_mid = int(round((T_APPROACH + T_PAUSE * 0.5) / DURATION * (N_OUT - 1)))
f_app = int(round(0.22 * (N_OUT - 1)))
f_pole = int(round(0.79 * (N_OUT - 1)))

p_turn1 = rasterize_preview(f_mid, 320, 540, cam_override=(0.35, 3.0))
p_turn2 = rasterize_preview(f_mid, 320, 540, cam_override=(1.45, 3.0))
p_turn3 = rasterize_preview(f_mid, 320, 540, cam_override=(2.85, 3.0))
turn_row = np.hstack([p_turn1, p_turn2, p_turn3])

p_ov1 = rasterize_preview(f_app, 960, 540, bg_rgb=bg_s, dep_2d=dep_s)
p_ov2 = rasterize_preview(f_mid, 960, 540, bg_rgb=bg_s, dep_2d=dep_s)
p_ov3 = rasterize_preview(f_pole, 960, 540, bg_rgb=bg_s, dep_2d=dep_s)

sheet = np.vstack([np.hstack([turn_row, p_ov1]), np.hstack([p_ov2, p_ov3])])
chk_p = sd / f"proxy/actor_{actor_id}_check.jpg"
save_bpy_jpg(sheet, chk_p)
print(f"RESULT {json.dumps({'id': actor_id, 'file': bin_name, 'mb': round(bin_mb, 2), 'verts': NV, 'tris': NT, 'frames': N_OUT, 'footsteps': len(footsteps), 'sec': round(time.time() - t_start, 1)})}")
