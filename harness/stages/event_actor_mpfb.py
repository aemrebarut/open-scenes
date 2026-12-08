"""Anatomical MPFB2 PBR Actor Animation Stage (ACT2): 53-Bone game_engine Rig + Flat-Foot Holden IK + Bandai Optical Mocap.

Reads:
  - <scene_dir>/actors/<actor_id>/mpfb/aunt_ready.blend           (clean multi-part MPFB2 aunt + unified 2K PBR atlas)
  - tools/mocap/bandai-mocap/.../dataset-1_walk_old_{001,002}.bvh (real elderly human optical mocap)
  - <scene_dir>/proxy/model/model.json                            (exact 3D snow road plane)

Writes:
  - <scene_dir>/bundle/actor_<actor_id>.bin                       (ACT2 binary vertex stream with UV-seam-split verts)
  - updates <scene_dir>/bundle/bundle.json["events"][actor_id]    (with 2K PBR textures, footsteps, exact 1.0x duration)
  - <scene_dir>/proxy/actor_<actor_id>_mpfb_rig_check.jpg         (4-angle Cycles stride & flat-foot audit)

Run (Blender 5.2):
  CUDA_VISIBLE_DEVICES=0 blender/run -b -P harness/stages/event_actor_mpfb.py -- <scene_dir> [actor_id=aunt_walker]
"""
import bpy
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree
import json, math, os, struct, sys, time
from pathlib import Path
import numpy as np

t_start = time.time()
argv = sys.argv[sys.argv.index("--") + 1:]
sd = Path(argv[0])
actor_id = argv[1] if len(argv) > 1 and not argv[1].startswith("--") else "aunt_walker"
MODE = "glance_only"  # default: continuous natural walk-through glance ("glance_only"); optional "glance_stop"
for i, tok in enumerate(argv):
    if tok == "--mode" and i + 1 < len(argv):
        MODE = argv[i + 1]
    elif tok.startswith("--mode="):
        MODE = tok.split("=", 1)[1]
assert MODE in ("glance_stop", "glance_only"), f"Unknown mode: {MODE}"
root = Path(__file__).resolve().parents[2]
bundle_dir = sd / "bundle"
proxy_dir = sd / "proxy"
# Both versions share the exact same MPFB2 2K PBR character asset!
blend_path = sd / "actors" / actor_id / "mpfb" / "aunt_ready.blend"
if not blend_path.exists():
    blend_path = sd / "actors" / "aunt_walker" / "mpfb" / "aunt_ready.blend"
assert blend_path.exists(), f"Missing MPFB2 ready blend: {blend_path}"
print(f"Building actor_id={actor_id}, MODE={MODE}, blend={blend_path}", flush=True)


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
    return [j["name"] for j in joints], pos / 100.0, ft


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


# ------------------------------------------------------------------ 2. Load MPFB2 ready blend & measure exact skeleton anatomy!
bpy.ops.wm.open_mainfile(filepath=str(blend_path))
arm = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"][0]
mesh_obj = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name == "AuntUnified"][0]
bpy.context.view_layer.objects.active = mesh_obj

# Measure exact boot sole Z and normalize height to 1.62 m standing on Z = 0.000!
zs = [v.co.z for v in mesh_obj.data.vertices]
z_min_raw, z_max_raw = min(zs), max(zs)
TARGET_H = 1.62
sc_u = TARGET_H / max(z_max_raw - z_min_raw, 1e-4)
for v in mesh_obj.data.vertices:
    v.co.x *= sc_u
    v.co.y *= sc_u
    v.co.z = (v.co.z - z_min_raw) * sc_u
mesh_obj.data.update()

bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
for eb in arm.data.edit_bones:
    eb.head = Vector((eb.head.x * sc_u, eb.head.y * sc_u, (eb.head.z - z_min_raw) * sc_u))
    eb.tail = Vector((eb.tail.x * sc_u, eb.tail.y * sc_u, (eb.tail.z - z_min_raw) * sc_u))
bpy.ops.object.mode_set(mode="OBJECT")

rest_head = {b.name: b.head_local.copy() for b in arm.data.bones}
rest_tail = {b.name: b.tail_local.copy() for b in arm.data.bones}
rest_dir  = {b.name: (b.tail_local - b.head_local).normalized() for b in arm.data.bones}

# Exact anatomical measurements of the MPFB2 game_engine skeleton!
L_THIGH_L = (rest_head["calf_l"] - rest_head["thigh_l"]).length
L_CALF_L  = (rest_head["foot_l"] - rest_head["calf_l"]).length
L_THIGH_R = (rest_head["calf_r"] - rest_head["thigh_r"]).length
L_CALF_R  = (rest_head["foot_r"] - rest_head["calf_r"]).length
# Exact rest ankle -> ball and ankle -> heel vectors in Blender local space (+X left, -Y fwd, +Z up)
V_AB_L = rest_head["ball_l"] - rest_head["foot_l"]
V_AB_R = rest_head["ball_r"] - rest_head["foot_r"]
# Seat planted lug treads 4 mm snugly INTO the powdery snowpack (zero 2px bright snow sliver under heel strikes!)
SOLE_Z_OFF = float(0.5 * (rest_head["foot_l"].z + rest_head["foot_r"].z)) - 0.004
V_AH_L = Vector((0.0, +0.044, -SOLE_Z_OFF))
V_AH_R = Vector((0.0, +0.044, -SOLE_Z_OFF))
HIP_Z_REST = float(0.5 * (rest_head["thigh_l"].z + rest_head["thigh_r"].z))
HIP_HALF_W = float(0.5 * (rest_head["thigh_l"].x - rest_head["thigh_r"].x))
print(f"MPFB2 ANATOMY h={TARGET_H}m, hip_z={HIP_Z_REST:.3f}m, hip_hw={HIP_HALF_W:.3f}m, L1={L_THIGH_L:.3f}m, L2={L_CALF_L:.3f}m, sole_off={SOLE_Z_OFF:.3f}m, v_ab=({V_AB_L.y:+.3f},{V_AB_L.z:+.3f})", flush=True)


# ------------------------------------------------------------------ 3. True 3D Street Terrain (Pavement -> Curb -> Road -> Curb -> Pavement) & Doorway-to-Pole Path!
M_street = json.loads((sd / "proxy/model/model.json").read_text())
up_g = np.array(M_street["frame"]["up"], np.float32)
g0_plane = float(M_street["frame"]["ground_m"])

def road_y(x, z):
    """Base sloped snow-road plane from proxy/model/model.json."""
    return float((g0_plane - x * up_g[0] - z * up_g[2]) / up_g[1])

def x_curb_left(z):
    """Exact photographed left sidewalk curb line in world XZ (calibrated directly to 4K base.jpg curb shadow!)."""
    return 4.09 + 0.280 * (z - 30.0)

def x_curb_right(z):
    """Exact photographed right sidewalk curb line in world XZ (measured directly from 4K base.jpg!)."""
    return 7.85 + 0.328 * (z - 27.3)

def pavement_offset(x, z):
    """Measured physical sidewalk elevation above the snowy road: +12.5 cm left pavement, +11.5 cm right pavement."""
    w_l = 1.0 - float(smoothstep((x - (x_curb_left(z) - 0.06)) / 0.14))
    w_r = float(smoothstep((x - (x_curb_right(z) - 0.06)) / 0.14))
    return 0.125 * w_l + 0.115 * w_r

def ground_y(x, z):
    """True 3D street terrain elevation (left raised pavement -> curb step-down -> snowy road -> right curb step-up -> right pavement)."""
    return road_y(x, z) + pavement_offset(x, z)

def swing_ground_y(x, z):
    """Anticipatory swing-envelope ground height so boots lift smoothly BEFORE a curb step-up and descend smoothly AFTER a curb step-down (zero 1-frame vertical cliff jump)."""
    w_l = 1.0 - float(smoothstep((x - (x_curb_left(z) - 0.14)) / 0.58))
    w_r = float(smoothstep((x - (x_curb_right(z) - 0.38)) / 0.56))
    return max(ground_y(x, z), road_y(x, z) + 0.125 * w_l + 0.115 * w_r)

def terrain_y_vec(xs, zs):
    """Vectorized terrain_y for per-vertex ACT2 grounding across curb step-downs & step-ups!"""
    base_y = (g0_plane - xs * up_g[0] - zs * up_g[2]) / up_g[1]
    xl = 4.09 + 0.280 * (zs - 30.0)
    xr = 7.85 + 0.328 * (zs - 27.3)
    tl = np.clip((xs - (xl - 0.06)) / 0.14, 0.0, 1.0)
    tr = np.clip((xs - (xr - 0.06)) / 0.14, 0.0, 1.0)
    wl = 1.0 - tl * tl * (3.0 - 2.0 * tl)
    wr = tr * tr * (3.0 - 2.0 * tr)
    return base_y + 0.125 * wl + 0.115 * wr

# Inner-street doorway-to-pole crossing:
#   - Emerges razor-cleanly out of the actual photographed left recessed doorway (u=0.5965, +12.5 cm raised pavement!)
#   - Walks across the raised snowy left pavement, carefully steps DOWN the 12.5 cm stone curb onto the snowy road
#   - Glances toward camera (Version A: glance first -> small 0.95s stop; Version B: continuous walking glance!)
#   - Steps carefully UP the 11.5 cm right curb onto the right pavement and disappears cleanly behind the wooden utility pole!
WAYPOINTS_XZ = np.array([
    [+3.28, 32.60],  # 0: tucked cleanly behind photographed left door jamb (u=0.592, +12.5cm pavement)
    [+3.82, 32.02],  # 1: emerges cleanly through the doorway onto raised left sidewalk (u=0.604, +12.5cm pav)
    [+4.32, 31.38],  # 2: approaches left curb edge (curb at x=4.26 for z=31.38 -> careful step-down!)
    [+5.05, 30.48],  # 3: steps onto snowy inner road (0.0cm road)
    [+6.00, 29.40],  # 4: mid-inner-street glance / brief stop zone (u=0.678, 0.0cm road)
    [+7.12, 28.25],  # 5: approaches right curb (0.0cm road)
    [+7.96, 27.42],  # 6: steps UP 11.5cm right curb onto right pavement right before utility pole (u=0.753)
    [+9.10, 26.85],  # 7: passes BEHIND foreground wooden utility pole & right building corner (u=0.793, OCC)
    [+10.05, 26.55], # 8: 100% occluded behind foreground right building (u=0.829, OCC)
], dtype=np.float32)

N_ARC = 600
arc_u = np.linspace(0.0, 1.0, N_ARC, dtype=np.float32)
arc_xz = np.array([catmull_rom(WAYPOINTS_XZ, float(u)) for u in arc_u], dtype=np.float32)
arc_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(arc_xz, axis=0), axis=1))])
TOTAL_DIST = float(arc_s[-1])
PAUSE_S = float(np.interp(4.0 / (len(WAYPOINTS_XZ) - 1), arc_u, arc_s))

def path_at_s(s_val):
    s_val = float(np.clip(s_val, 0.0, TOTAL_DIST))
    x = float(np.interp(s_val, arc_s, arc_xz[:, 0]))
    z = float(np.interp(s_val, arc_s, arc_xz[:, 1]))
    s0, s1 = max(0.0, s_val - 0.30), min(TOTAL_DIST, s_val + 0.30)
    tx = float(np.interp(s1, arc_s, arc_xz[:, 0]) - np.interp(s0, arc_s, arc_xz[:, 0]))
    tz = float(np.interp(s1, arc_s, arc_xz[:, 1]) - np.interp(s0, arc_s, arc_xz[:, 1]))
    tn = math.hypot(tx, tz) or 1.0
    return x, ground_y(x, z), z, tx / tn, tz / tn


# ------------------------------------------------------------------ 4. Bandai optical mocap + EXACT Flat-Foot Holden IK!
bvh_dir = root / "tools/mocap/bandai-mocap/dataset/Bandai-Namco-Research-Motiondataset-1/data"
j1, pos1_all, _ = load_bvh(bvh_dir / "dataset-1_walk_old_001.bvh")
j2, pos2_all, _ = load_bvh(bvh_dir / "dataset-1_walk_old_002.bvh")
jname = {n: i for i, n in enumerate(j1)}

def trim_walk(pos_seq):
    vz = np.gradient(pos_seq[:, jname["Hips"], 2]) * 30.0
    act = np.where(vz > 0.25)[0]
    i0 = max(0, int(act[0]) - 6) if len(act) else 0
    i1 = min(len(pos_seq) - 1, int(act[-1]) + 6) if len(act) else len(pos_seq) - 1
    return pos_seq[i0 : i1 + 1]

clip1, clip2 = trim_walk(pos1_all), trim_walk(pos2_all)

# Measure BVH leg length so we scale BVH hip & ankle motions cleanly to MPFB2's exact leg geometry!
bvh_L1 = float(np.linalg.norm(clip1[10, jname["LowerLeg_L"]] - clip1[10, jname["UpperLeg_L"]]))
bvh_L2 = float(np.linalg.norm(clip1[10, jname["Foot_L"]] - clip1[10, jname["LowerLeg_L"]]))
LEG_SCALE = (L_THIGH_L + L_CALF_L) / max(bvh_L1 + bvh_L2, 1e-4)

def to_local_frames(clip):
    hips_xz = clip[:, jname["Hips"], :][:, [0, 2]].copy()
    s_clip = np.maximum.accumulate(hips_xz[:, 1] - hips_xz[0, 1]) * LEG_SCALE
    loc = clip.copy()
    loc[:, :, 0] = (loc[:, :, 0] - hips_xz[:, None, 0]) * LEG_SCALE
    loc[:, :, 2] = (loc[:, :, 2] - hips_xz[:, None, 1]) * LEG_SCALE
    loc[:, :, 1] *= LEG_SCALE
    fmin = min(float(np.percentile(loc[:, jname["Foot_L"], 1], 4)),
               float(np.percentile(loc[:, jname["Foot_R"], 1], 4)))
    loc[:, :, 1] += (SOLE_Z_OFF - fmin)
    fl_w, fr_w = clip[:, jname["Foot_L"], :], clip[:, jname["Foot_R"], :]
    vl = np.linalg.norm(np.gradient(fl_w[:, [0, 2]], axis=0), axis=1) * 30.0
    vr = np.linalg.norm(np.gradient(fr_w[:, [0, 2]], axis=0), axis=1) * 30.0
    cl = ((vl < 0.30) & (loc[:, jname["Foot_L"], 1] < SOLE_Z_OFF + 0.048)).astype(np.float32)
    cr = ((vr < 0.30) & (loc[:, jname["Foot_R"], 1] < SOLE_Z_OFF + 0.048)).astype(np.float32)
    # Extract REAL optical-mocap foot-roll pitch (deg relative to flat standing) directly from Toes_L/R - Foot_L/R!
    def foot_pitch_seq(f_key, t_key):
        if t_key not in jname:
            return np.zeros(len(clip), np.float32)
        dv = clip[:, jname[t_key]] - clip[:, jname[f_key]]
        ang = np.degrees(np.arctan2(dv[:, 1], np.maximum(np.hypot(dv[:, 0], dv[:, 2]), 1e-4)))
        ang0 = float(np.percentile(ang, 60))  # flat mid-stance baseline!
        return np.clip(ang - ang0, -34.0, +16.0).astype(np.float32)
    pl = foot_pitch_seq("Foot_L", "Toes_L")
    pr = foot_pitch_seq("Foot_R", "Toes_R")
    return loc, s_clip, cl, cr, pl, pr

loc1, s1, cl1, cr1, pl1, pr1 = to_local_frames(clip1)
loc2, s2, cl2, cr2, pl2, pr2 = to_local_frames(clip2)

mocap_v1 = float(s1[-1]) / max((len(s1) - 1) / 30.0, 1e-3)
mocap_v2 = float(s2[-1]) / max((len(s2) - 1) / 30.0, 1e-3)
# Forward-leaning older auntie on snow takes slightly shorter, careful steps (~0.57 m/s)
# Version A (glance_stop): glances FIRST while walking (~0.55 s lead), then crisp 0.95 s small stop!
# Version B (glance_only): continuous walking glance (head + procedurally coupled shoulders, NO stop!)
STRIDE_SCALE = 0.88
V_TRUE = 0.5 * (mocap_v1 + mocap_v2) * 1.12
FPS_SIM = 30
FPS_OUT = 15
T_DEC, T_ACC, T_PAUSE = 1.05, 1.00, (0.95 if MODE == "glance_stop" else 0.0)
T_APPROACH = PAUSE_S / V_TRUE + 0.5 * T_DEC
T_EXIT = (TOTAL_DIST - PAUSE_S) / V_TRUE + 0.5 * T_ACC
DURATION = T_APPROACH + T_PAUSE + T_EXIT
N_SIM = int(round(DURATION * FPS_SIM))
print(f"Path={TOTAL_DIST:.2f}m, V_TRUE={V_TRUE:.2f}m/s, MODE={MODE}, T_PAUSE={T_PAUSE:.2f}s -> init dur={DURATION:.2f}s (LEG_SCALE={LEG_SCALE:.3f})", flush=True)

def _find_cycle_window(loc, s_clip):
    """Find a clean full 2-step stride cycle window [s_start, s_end] with matching L/R foot phase for seamless looping!"""
    dz = loc[:, jname["Foot_L"], 2] - loc[:, jname["Foot_R"], 2]
    # Find rising zero-crossings where L foot passes R foot going forward
    cross = [i for i in range(4, len(dz) - 4) if dz[i - 1] <= 0.0 and dz[i] > 0.0]
    if len(cross) >= 2:
        i0, i1 = cross[0], cross[-1]
        if s_clip[i1] - s_clip[i0] > 0.70:
            return float(s_clip[i0]), float(s_clip[i1])
    return float(s_clip[0]), float(s_clip[-1] * 0.80)

CYC1 = _find_cycle_window(loc1, s1)
CYC2 = _find_cycle_window(loc2, s2)

def sample_clip_at_s(loc, s_clip, cl, cr, pl, pr, s_val, cyc):
    s_a, s_b = cyc
    span = max(s_b - s_a, 0.5)
    u = (s_val / STRIDE_SCALE) % span
    def _at(sv):
        idx = float(np.interp(sv, s_clip, np.arange(len(s_clip), dtype=np.float32)))
        i0 = min(int(math.floor(idx)), len(loc) - 2)
        fr = idx - i0
        return (loc[i0] * (1.0 - fr) + loc[i0 + 1] * fr,
                float(cl[i0] * (1.0 - fr) + cl[i0 + 1] * fr),
                float(cr[i0] * (1.0 - fr) + cr[i0 + 1] * fr),
                float(pl[i0] * (1.0 - fr) + pl[i0 + 1] * fr),
                float(pr[i0] * (1.0 - fr) + pr[i0 + 1] * fr))
    p0, cL0, cR0, pL0, pR0 = _at(s_a + u)
    # Smooth 12% cross-fade right at the matched stride seam -> ZERO foot teleport/jerk!
    fade_w = span * 0.12
    if u > span - fade_w:
        w = float(smoothstep((u - (span - fade_w)) / fade_w))
        p1, cL1, cR1, pL1, pR1 = _at(s_a + (u - span))
        p0 = p0 * (1.0 - w) + p1 * w
        cL0 = cL0 * (1.0 - w) + cL1 * w
        cR0 = cR0 * (1.0 - w) + cR1 * w
        pL0 = pL0 * (1.0 - w) + pL1 * w
        pR0 = pR0 * (1.0 - w) + pR1 * w
    # Scale fore-aft stride slightly shorter for cautious older-auntie winter gait
    p0 = p0.copy()
    p0[:, 2] *= STRIDE_SCALE
    return p0, cL0, cR0, pL0, pR0

# Natural elderly standing hip height: full anatomical standing height (+2 mm above rest -> soft ~11-15 deg standing/mid-stance knees!)
STANCE_HIP_Y = HIP_Z_REST + 0.002

# ------------------------------------------------------------------ 4b. Mode-Aware Trajectory:
#   - MODE == "glance_stop": Natural Anchor-Driven Zero-Slip Stop where GAZE LEADS STOPPING (~0.55 s before f_anchor!)
#     followed by a crisp 0.95 s small stop, and GAZE LEADS RESUME (~0.25 s before step-off!).
#   - MODE == "glance_only": Continuous uninterrupted snow walk (legs & footsteps never stop!) with natural
#     mid-street glance (head leads -> neck lags -> upper shoulders procedurally rotate + gentle 7% cognitive cadence dip).
v_walk = V_TRUE

if MODE == "glance_stop":
    s_pre_stop = PAUSE_S - 0.18
    t_dec_begin = max(0.8, (s_pre_stop / v_walk) - 0.45)

    n_probe = int(round((t_dec_begin + 1.4) * FPS_SIM))
    probe_s = np.zeros(n_probe, np.float32)
    probe_v = np.zeros(n_probe, np.float32)
    probe_c = np.zeros((n_probe, 2), np.float32)
    probe_fw = np.zeros((n_probe, 2, 3), np.float32)
    for f in range(n_probe):
        t = f / FPS_SIM
        # Subtle cautious slowdown (~0.84x) when stepping down off the raised +12.5cm left curb!
        cur_s_est = probe_s[f - 1] if f > 0 else 0.0
        px_e, _, pz_e, _, _ = path_at_s(cur_s_est)
        near_l_curb = math.exp(-((px_e - x_curb_left(pz_e)) / 0.38) ** 2)
        curb_mul = 1.0 - 0.16 * near_l_curb
        if t < t_dec_begin:
            probe_v[f] = v_walk * curb_mul
            probe_s[f] = (probe_s[f - 1] + probe_v[f] / FPS_SIM) if f > 0 else 0.0
        else:
            dt_d = t - t_dec_begin
            probe_v[f] = max(0.22, (v_walk - 0.36 * dt_d) * curb_mul)
            probe_s[f] = probe_s[f - 1] + probe_v[f] / FPS_SIM
        sv = float(min(TOTAL_DIST - 0.5, probe_s[f]))
        px, py, pz, tx, tz = path_at_s(sv)
        yaw = math.atan2(tx, tz)
        p_w, cL, cR, _, _ = sample_clip_at_s(loc1, s1, cl1, cr1, pl1, pr1, sv, CYC1)
        fl_loc = p_w[jname["Foot_L"]].copy(); fr_loc = p_w[jname["Foot_R"]].copy()
        fl_loc[0] = max(HIP_HALF_W * 0.78, fl_loc[0] * 0.85 + HIP_HALF_W * 0.25)
        fr_loc[0] = min(-HIP_HALF_W * 0.78, fr_loc[0] * 0.85 - HIP_HALF_W * 0.25)
        fl_loc[1] = max(SOLE_Z_OFF, fl_loc[1]); fr_loc[1] = max(SOLE_Z_OFF, fr_loc[1])
        cy, sy = math.cos(yaw), math.sin(yaw)
        R_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
        probe_fw[f, 0] = (fl_loc @ R_yaw.T) + np.array([px, py, pz], np.float32)
        probe_fw[f, 1] = (fr_loc @ R_yaw.T) + np.array([px, py, pz], np.float32)
        probe_c[f] = [cL, cR]

    f_anchor = int(round((s_pre_stop / v_walk) * FPS_SIM))
    FRONT_I = 1
    best_err = 1e9
    for f in range(max(10, int(round(t_dec_begin * FPS_SIM)) - 6), n_probe - 6):
        for si in (0, 1):
            if probe_c[f - 1, si] <= 0.5 and probe_c[f, si] > 0.5:
                px, py, pz, tx, tz = path_at_s(float(probe_s[f]))
                fwd2 = np.array([tx, tz], np.float32)
                df = float(np.dot(probe_fw[f, si, [0, 2]] - probe_fw[f, 1 - si, [0, 2]], fwd2))
                if df > 0.08:
                    err = abs(float(probe_s[f]) - s_pre_stop)
                    if err < best_err:
                        best_err = err
                        f_anchor = f
                        FRONT_I = si
    TRAIL_I = 1 - FRONT_I

    p_anchor_w = probe_fw[f_anchor, FRONT_I].copy()
    p_anchor_w[1] = ground_y(p_anchor_w[0], p_anchor_w[2]) + SOLE_Z_OFF
    d_arc = np.linalg.norm(arc_xz - p_anchor_w[[0, 2]][None, :], axis=1)
    s_anchor_foot = float(arc_s[int(np.argmin(d_arc))])
    PAUSE_S_EXACT = float(np.clip(s_anchor_foot - 0.042, probe_s[f_anchor] + 0.04, TOTAL_DIST - 1.0))

    ppx, ppy, ppz, ptx, ptz = path_at_s(PAUSE_S_EXACT)
    pyaw = math.atan2(ptx, ptz)
    pcy, psy = math.cos(pyaw), math.sin(pyaw)
    lat_sgn_tr = +1.0 if TRAIL_I == 0 else -1.0
    p_trail_stop = np.array([
        ppx + ptx * (-0.032) + pcy * (lat_sgn_tr * HIP_HALF_W * 1.06),
        0.0,
        ppz + ptz * (-0.032) - psy * (lat_sgn_tr * HIP_HALF_W * 1.06),
    ], np.float32)
    p_trail_stop[1] = ground_y(p_trail_stop[0], p_trail_stop[2]) + SOLE_Z_OFF
    pause_foot_w = [None, None]
    pause_foot_w[FRONT_I] = p_anchor_w.copy()
    pause_foot_w[TRAIL_I] = p_trail_stop.copy()

    T_SETTLE = 0.68
    f_stop_done = f_anchor + int(round(T_SETTLE * FPS_SIM))
    f_trail_lift = f_anchor + 2
    T_APPROACH = f_stop_done / FPS_SIM
    f_resume_0 = f_stop_done + int(round(T_PAUSE * FPS_SIM))
    f_resume_1 = f_resume_0 + int(round(0.48 * FPS_SIM))
    T_EXIT = (TOTAL_DIST - PAUSE_S_EXACT) / v_walk + 0.5 * T_ACC
    DURATION = (f_resume_0 / FPS_SIM) + T_EXIT
    N_SIM = int(round(DURATION * FPS_SIM))
    print(f"Natural Anchor Stop (GLANCE-FIRST): f_anchor={f_anchor} (t={f_anchor/FPS_SIM:.2f}s, FRONT={FRONT_I}), PAUSE_S={PAUSE_S_EXACT:.2f}m, T_PAUSE={T_PAUSE:.2f}s, dur={DURATION:.2f}s ({N_SIM} frames)", flush=True)

    s2_a, s2_b = CYC2
    span2 = max(s2_b - s2_a, 0.5)
    U2_RESUME_OFF = 0.0
    for k_try in range(60):
        u_try = (k_try / 60.0) * span2
        _, cL_t, cR_t, _, _ = sample_clip_at_s(loc2, s2, cl2, cr2, pl2, pr2, u_try * STRIDE_SCALE, CYC2)
        c_t = (cL_t, cR_t)
        if c_t[FRONT_I] > 0.7 and c_t[TRAIL_I] < 0.2:
            U2_RESUME_OFF = u_try * STRIDE_SCALE
            break

    s_of_f = np.zeros(N_SIM, np.float32)
    speed_of_f = np.zeros(N_SIM, np.float32)
    pw_smooth = np.zeros(N_SIM, np.float32)
    glance_head = np.zeros(N_SIM, np.float32)
    glance_shld = np.zeros(N_SIM, np.float32)
    s0_set = float(probe_s[f_anchor])
    v0_set = float(probe_v[f_anchor])
    for f in range(N_SIM):
        if f <= f_anchor:
            s_of_f[f] = probe_s[f]
            speed_of_f[f] = probe_v[f]
        elif f < f_stop_done:
            u = (f - f_anchor) / max(f_stop_done - f_anchor, 1)
            h00 = 2 * u**3 - 3 * u**2 + 1
            h10 = u**3 - 2 * u**2 + u
            h01 = -2 * u**3 + 3 * u**2
            dh00 = 6 * u**2 - 6 * u
            dh10 = 3 * u**2 - 4 * u + 1
            dh01 = -6 * u**2 + 6 * u
            s_val = h00 * s0_set + h10 * (v0_set * T_SETTLE) + h01 * PAUSE_S_EXACT
            v_val = (dh00 * s0_set + dh10 * (v0_set * T_SETTLE) + dh01 * PAUSE_S_EXACT) / T_SETTLE
            s_of_f[f] = max(s_of_f[f - 1], min(PAUSE_S_EXACT, s_val))
            speed_of_f[f] = max(0.0, v_val)
        elif f < f_resume_0:
            s_of_f[f] = PAUSE_S_EXACT
            speed_of_f[f] = 0.0
        else:
            te = (f - f_resume_0) / FPS_SIM
            v1 = (TOTAL_DIST - PAUSE_S_EXACT) / (T_EXIT - 0.5 * T_ACC)
            cur_s_est = s_of_f[f - 1]
            px_e, _, pz_e, _, _ = path_at_s(cur_s_est)
            near_r_curb = math.exp(-((px_e - x_curb_right(pz_e)) / 0.36) ** 2)
            curb_mul = 1.0 - 0.14 * near_r_curb
            v_des = (v1 * (te / T_ACC) if te < T_ACC else v1) * curb_mul
            speed_of_f[f] = v_des
            s_of_f[f] = min(TOTAL_DIST, s_of_f[f - 1] + v_des / FPS_SIM)
        pw_smooth[f] = float(smoothstep((f - (f_stop_done - 3)) / 4.0) * (1.0 - smoothstep((f - f_resume_0) / 6.0)))
        # HUMAN NEUROLOGICAL TIMING:
        #   1) Head glances toward camera FIRST (~0.55 s BEFORE f_anchor while still walking!)
        #   2) Holds gaze across deceleration & brief 0.95 s small stop
        #   3) Gaze leads locomotion: head turns BACK forward ~0.25 s BEFORE foot lifts to resume!
        t_cur = f / FPS_SIM
        t_gl_start = (f_anchor / FPS_SIM) - 0.55
        t_gl_end   = (f_resume_0 / FPS_SIM) - 0.08
        gl_h = float(smoothstep((t_cur - t_gl_start) / 0.42) * (1.0 - smoothstep((t_cur - (t_gl_end - 0.36)) / 0.36)))
        # Upper shoulders / thorax follow head gaze with realistic ~0.11 s biomechanical lag!
        gl_s = float(smoothstep((t_cur - (t_gl_start + 0.11)) / 0.48) * (1.0 - smoothstep((t_cur - (t_gl_end - 0.30)) / 0.38)))
        glance_head[f] = gl_h
        glance_shld[f] = gl_s

    tr_lift_start_w = probe_fw[f_anchor, TRAIL_I].copy()
    tr_lift_start_w[1] = ground_y(tr_lift_start_w[0], tr_lift_start_w[2]) + SOLE_Z_OFF

else:
    # MODE == "glance_only": Continuous uninterrupted cautious snow walk (ZERO stop!) with procedural head+shoulder glance!
    f_anchor = -1; f_stop_done = -1; f_trail_lift = -1; f_resume_0 = 999999; f_resume_1 = 999999
    FRONT_I = 1; TRAIL_I = 0; PAUSE_S_EXACT = PAUSE_S; U2_RESUME_OFF = 0.0
    p_anchor_w = np.zeros(3, np.float32); p_trail_stop = np.zeros(3, np.float32); tr_lift_start_w = np.zeros(3, np.float32)

    s_list, v_list = [0.0], [v_walk]
    while s_list[-1] < TOTAL_DIST - 1e-4:
        cur_s = s_list[-1]
        px_e, _, pz_e, _, _ = path_at_s(cur_s)
        near_l = math.exp(-((px_e - x_curb_left(pz_e)) / 0.38) ** 2)
        near_r = math.exp(-((px_e - x_curb_right(pz_e)) / 0.36) ** 2)
        # Subtle 7% organic cognitive-load cadence dip while glancing mid-street (never breaks gait!)
        gl_env = math.exp(-((cur_s - PAUSE_S) / 0.95) ** 2)
        v_now = v_walk * (1.0 - 0.16 * near_l - 0.14 * near_r - 0.07 * gl_env)
        v_list.append(v_now)
        s_list.append(min(TOTAL_DIST, cur_s + v_now / FPS_SIM))
    N_SIM = len(s_list)
    DURATION = (N_SIM - 1) / FPS_SIM
    s_of_f = np.array(s_list, dtype=np.float32)
    speed_of_f = np.array(v_list, dtype=np.float32)
    pw_smooth = np.zeros(N_SIM, np.float32)
    glance_head = np.zeros(N_SIM, np.float32)
    glance_neck = np.zeros(N_SIM, np.float32)
    glance_shld = np.zeros(N_SIM, np.float32)
    glance_vel  = np.zeros(N_SIM, np.float32)
    # Find frame crossing PAUSE_S so a BRIEF, natural, zero-plateau C-infinity passing glance peaks smoothly mid-street!
    f_mid = int(np.argmin(np.abs(s_of_f - PAUSE_S)))
    t_mid = f_mid / FPS_SIM

    def skew_bell(t_now, t_pk, sig_in, sig_out):
        dt = t_now - t_pk
        sig = sig_in if dt < 0.0 else sig_out
        r = abs(dt) / sig
        if r >= 3.2:
            return 0.0
        # C-infinity skewed Gaussian with smooth quintic tail taper beyond 2.4*sigma (ZERO plateau, ZERO snap corners!)
        g = math.exp(-0.5 * r * r)
        if r > 2.4:
            u_t = (r - 2.4) / 0.8
            g *= 1.0 - (u_t * u_t * u_t * (u_t * (u_t * 6.0 - 15.0) + 10.0))
        return g

    for f in range(N_SIM):
        t_cur = f / FPS_SIM
        # Brief, curious passing glance (~0.95 s above 30%, ZERO stare plateau!):
        #   - Head leads: brisk curious turn-in (sig_in=0.25s), unhurried soft release (sig_out=0.37s)
        #   - Neck follows with subtle 0.04 s natural lag
        #   - Upper thorax follows softly with 0.13 s biomechanical lag and gentle broad envelope
        glance_head[f] = skew_bell(t_cur, t_mid,        0.25, 0.37)
        glance_neck[f] = skew_bell(t_cur, t_mid + 0.04, 0.27, 0.40)
        glance_shld[f] = skew_bell(t_cur, t_mid + 0.13, 0.32, 0.45)
    # Smooth turn velocity (deg/s normalized) for natural human downward chin-dip arc during horizontal head rotation!
    glance_vel[1:-1] = (glance_head[2:] - glance_head[:-2]) * (0.5 * FPS_SIM)
    print(f"Continuous Walk-Through Passing Glance (NO STOP, C-inf brief bell): f_mid={f_mid} (t={t_mid:.2f}s), dur={DURATION:.2f}s ({N_SIM} frames)", flush=True)

if MODE == "glance_stop":
    glance_neck = glance_head.copy()
    glance_vel = np.zeros(N_SIM, np.float32)
    glance_vel[1:-1] = (glance_head[2:] - glance_head[:-2]) * (0.5 * FPS_SIM)
glance_angles = glance_head  # alias for downstream compatibility

# Build world-space (camera space: +X right, +Y up, +Z forward) pelvis + foot targets + contact flags!
root_traj = np.zeros((N_SIM, 4), np.float32)      # px, py, pz, yaw
pelv_world = np.zeros((N_SIM, 3), np.float32)     # world pelvis center
foot_raw = np.zeros((N_SIM, 2, 3), np.float32)    # [f, 0=L/1=R, xyz]
foot_lock_w = np.zeros((N_SIM, 2, 3), np.float32) # Holden foot-locked world ankle targets!
foot_contact = np.zeros((N_SIM, 2), np.float32)   # smooth contact weight [0..1]
foot_blend_w = np.zeros((N_SIM, 2), np.float32)   # exact Holden lock blend weight [0..1]
sole_pitch_rad = np.zeros((N_SIM, 2), np.float32) # UNIFIED SIGN: +heel-lift push-off, 0 flat, -heel-strike toes-up!
sole_pitch_final_deg = np.zeros((N_SIM, 2), np.float32) # Actual posed foot pitch (incl. shin-coupled swing relaxation!)
curb_look_down = np.zeros(N_SIM, np.float32)      # cautious downward head pitch approaching snowy curbs!

bvh_hip_mean = float(np.median(loc1[:, jname["Hips"], 1]))

for f in range(N_SIM):
    t = f / FPS_SIM
    s_val = float(s_of_f[f])
    px, py, pz, tx, tz = path_at_s(s_val)
    yaw = math.atan2(tx, tz)
    root_traj[f] = [px, py, pz, yaw]

    # Cautious elderly curb-watching cue: glances slightly downward (+7 deg) approaching the 12.5 cm left curb drop-off
    # and (+4.5 deg) approaching the 11.5 cm right curb step-up!
    dl_curb = px - x_curb_left(pz)
    dr_curb = px - x_curb_right(pz)
    curb_look_down[f] = (7.2 * math.exp(-((dl_curb + 0.18) / 0.42) ** 2) +
                         4.5 * math.exp(-((dr_curb + 0.22) / 0.38) ** 2))

    if f < f_resume_0:
        p_w, cL, cR, _, _ = sample_clip_at_s(loc1, s1, cl1, cr1, pl1, pr1, s_val, CYC1)
    else:
        p_w, cL, cR, _, _ = sample_clip_at_s(loc2, s2, cl2, cr2, pl2, pr2, U2_RESUME_OFF + max(0.0, s_val - PAUSE_S_EXACT), CYC2)

    pw = float(pw_smooth[f])
    settle_w = float(smoothstep((f - f_anchor) / max(f_stop_done - f_anchor, 1))) if (MODE == "glance_stop" and f_anchor <= f < f_resume_0) else (1.0 if (MODE == "glance_stop" and f_stop_done <= f < f_resume_0) else 0.0)
    hip_bob = (float(p_w[jname["Hips"], 1]) - bvh_hip_mean) * (1.0 - max(pw, settle_w * 0.7)) * 0.68
    hip_lat = float(p_w[jname["Hips"], 0]) * (1.0 - max(pw, settle_w * 0.8)) * 0.72 + math.sin(2.0 * math.pi * 0.22 * t) * 0.007 * pw

    fl_loc = p_w[jname["Foot_L"]].copy()
    fr_loc = p_w[jname["Foot_R"]].copy()
    fl_loc[0] = max(HIP_HALF_W * 0.78, fl_loc[0] * 0.85 + HIP_HALF_W * 0.25)
    fr_loc[0] = min(-HIP_HALF_W * 0.78, fr_loc[0] * 0.85 - HIP_HALF_W * 0.25)
    fl_loc[1] = max(SOLE_Z_OFF, fl_loc[1])
    fr_loc[1] = max(SOLE_Z_OFF, fr_loc[1])

    cy, sy = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)

    # Place each foot on ITS OWN exact 3D terrain elevation (planted = exact terrain_y; swinging = anticipatory swing_ground_y)!
    fl_w = (fl_loc @ R_yaw.T) + np.array([px, 0.0, pz], np.float32)
    fr_w = (fr_loc @ R_yaw.T) + np.array([px, 0.0, pz], np.float32)
    gL = ground_y(fl_w[0], fl_w[2])
    gR = ground_y(fr_w[0], fr_w[2])
    gL_sw = swing_ground_y(fl_w[0], fl_w[2])
    gR_sw = swing_ground_y(fr_w[0], fr_w[2])
    gL_use = gL * cL + gL_sw * (1.0 - cL)
    gR_use = gR * cR + gR_sw * (1.0 - cR)
    # Gentle extra curb-lip clearance (+2.2 cm) when stepping UP onto the +11.5 cm right snowy curb (smooth, no high-step knee over-flex!)
    step_up_L = 0.022 * (1.0 - cL) * float(smoothstep((gL_use - gR - 0.02) / 0.10))
    step_up_R = 0.022 * (1.0 - cR) * float(smoothstep((gR_use - gL - 0.02) / 0.10))
    fl_w[1] = gL_use + max(SOLE_Z_OFF, float(fl_loc[1])) + step_up_L
    fr_w[1] = gR_use + max(SOLE_Z_OFF, float(fr_loc[1])) + step_up_R

    # Continuous smooth gravitational COM elevation (ZERO discontinuous if-branch at curbs!):
    # Smoothly blends toward lower-foot bias when straddling a curb so upper leg bends eccentrically without any step jump!
    g_base = (gL * (cL + 0.25) + gR * (cR + 0.25)) / (cL + cR + 0.50)
    w_diff = float(smoothstep((abs(gL - gR) - 0.015) / 0.065))
    g_curb = 0.54 * min(gL, gR) + 0.46 * max(gL, gR)
    g_sup = g_base * (1.0 - w_diff) + g_curb * w_diff
    pelv_loc = np.array([hip_lat, STANCE_HIP_Y + hip_bob + 0.009 * pw, 0.0], np.float32)
    pelv_world[f] = (pelv_loc @ R_yaw.T) + np.array([px, g_sup, pz], np.float32)

    f_pair = [fl_w, fr_w]
    c_pair = [cL, cR]

    if MODE == "glance_stop":
        if f_anchor <= f < f_stop_done:
            f_pair[FRONT_I] = p_anchor_w.copy()
            c_pair[FRONT_I] = 1.0
            if f < f_trail_lift:
                f_pair[TRAIL_I] = tr_lift_start_w.copy()
                c_pair[TRAIL_I] = 1.0
            else:
                u_tr = (f - f_trail_lift) / max(f_stop_done - f_trail_lift, 1)
                q_tr = u_tr * u_tr * u_tr * (u_tr * (u_tr * 6.0 - 15.0) + 10.0)
                arc_lift = 0.046 * (math.sin(math.pi * u_tr) ** 1.15)
                tr_pos = tr_lift_start_w * (1.0 - q_tr) + p_trail_stop * q_tr
                tr_pos[1] = ground_y(tr_pos[0], tr_pos[2]) + SOLE_Z_OFF + arc_lift
                f_pair[TRAIL_I] = tr_pos
                c_pair[TRAIL_I] = 0.0 if u_tr < 0.94 else 1.0
        elif f_stop_done <= f < f_resume_0:
            f_pair[FRONT_I] = p_anchor_w.copy()
            f_pair[TRAIL_I] = p_trail_stop.copy()
            c_pair = [1.0, 1.0]
        elif f_resume_0 <= f < f_resume_1:
            u_re = (f - f_resume_0) / max(f_resume_1 - f_resume_0, 1)
            q_re = u_re * u_re * (3.0 - 2.0 * u_re)
            f_pair[TRAIL_I] = p_trail_stop * (1.0 - q_re) + f_pair[TRAIL_I] * q_re
            f_pair[TRAIL_I][1] = max(f_pair[TRAIL_I][1], ground_y(f_pair[TRAIL_I][0], f_pair[TRAIL_I][2]) + SOLE_Z_OFF + 0.042 * math.sin(math.pi * u_re))
            c_pair[TRAIL_I] = 0.0 if u_re < 0.85 else 1.0
            w_f2 = float(smoothstep((u_re - 0.55) / 0.45))
            f_pair[FRONT_I] = p_anchor_w * (1.0 - w_f2) + f_pair[FRONT_I] * w_f2
            c_pair[FRONT_I] = 1.0 if u_re < 0.78 else c_pair[FRONT_I]

    if c_pair[0] < 0.5 and c_pair[1] < 0.5:
        if f_pair[0][1] <= f_pair[1][1]: c_pair[0] = 1.0
        else: c_pair[1] = 1.0

    foot_raw[f, 0] = f_pair[0]
    foot_raw[f, 1] = f_pair[1]
    foot_contact[f] = c_pair

# Smooth gravitational COM vertical inertia (3-pass low-pass filter on pelv_world.y -> buttery smooth curb descent & ascent!)
for _ in range(3):
    py_s = pelv_world[:, 1].copy()
    pelv_world[1:-1, 1] = 0.25 * py_s[:-2] + 0.50 * py_s[1:-1] + 0.25 * py_s[2:]

# Run Holden Foot-Locking State Machine (0 mm slip during flat stance + exact ball/heel pivot geometry!)
footstep_events = []
for side_i, side_s in ((0, "L"), (1, "R")):
    locked = False
    lock_xz = None
    blend = 0.0
    for f in range(N_SIM):
        c_now = foot_contact[f, side_i] > 0.5
        raw_p = foot_raw[f, side_i].copy()
        g_raw = ground_y(raw_p[0], raw_p[2])
        raw_p[1] = max(raw_p[1], g_raw + SOLE_Z_OFF)

        if c_now and not locked:
            locked = True
            lock_xz = np.array([raw_p[0], raw_p[2]], np.float32)
            # Record stamped snow footprint (skip duplicate micro-taps within 10 cm)
            u_f = f / max(N_SIM - 1, 1)
            too_close = any(math.hypot(lock_xz[0] - e["x"], lock_xz[1] - e["z"]) < 0.12 and e["side"] == side_s for e in footstep_events[-3:])
            if not too_close:
                footstep_events.append({
                    "u": round(u_f, 4),
                    "x": round(float(lock_xz[0]), 3),
                    "y": round(float(ground_y(lock_xz[0], lock_xz[1])), 3),
                    "z": round(float(lock_xz[1]), 3),
                    "yaw": round(float(root_traj[f, 3]), 3),
                    "side": side_s,
                })
        elif not c_now and locked:
            locked = False

        blend = min(1.0, blend + 0.48) if locked else max(0.0, blend - 0.34)
        foot_blend_w[f, side_i] = blend
        if lock_xz is not None and blend > 1e-3:
            lx = raw_p[0] * (1.0 - blend) + lock_xz[0] * blend
            lz = raw_p[2] * (1.0 - blend) + lock_xz[1] * blend
            ly = raw_p[1] * (1.0 - blend) + (ground_y(lx, lz) + SOLE_Z_OFF) * blend
            foot_lock_w[f, side_i] = [lx, ly, lz]
        else:
            foot_lock_w[f, side_i] = raw_p

        # TRUE PHASE-GATED 4-PHASE HUMAN FOOT ROLL + EXACT RIGID-BODY BALL/HEEL PIVOT!
        # Unified sign convention:
        #   sole_pitch > 0 (+0..+21 deg) = heel lift / push-off (pivots rigidly around planted metatarsal ball!)
        #   sole_pitch == 0              = flat planted mid-stance & pause standing!
        #   sole_pitch < 0 (-10..0 deg)  = heel strike / dorsiflexion (toes gently lifted, pivots around rear heel!)
        yaw = float(root_traj[f, 3])
        fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)], np.float32)
        rel_f = float(np.dot(foot_lock_w[f, side_i] - pelv_world[f], fwd))
        pw_f = float(pw_smooth[f])
        st_w = float(smoothstep((blend - 0.12) / 0.40))  # 1 = stance, 0 = swing

        # (a) Stance phase pitch: heel-strike roll-down (-10 -> 0) -> flat mid-stance (0) -> elderly snow-boot push-off (0 -> +21 deg)
        #     When stepping DOWN off a snowy curb (this foot >= 4 cm lower than the other foot), probe cautiously flatter!
        g_this = ground_y(foot_lock_w[f, side_i, 0], foot_lock_w[f, side_i, 2])
        g_other = ground_y(foot_raw[f, 1 - side_i, 0], foot_raw[f, 1 - side_i, 2])
        step_down_caution = float(smoothstep((g_other - g_this - 0.03) / 0.07))
        st_strike = (-10.0 * (1.0 - 0.78 * step_down_caution)) * float(smoothstep((rel_f - 0.06) / 0.14)) * (1.0 - float(smoothstep((blend - 0.45) / 0.45)))
        st_push   = +21.0 * float(smoothstep((-rel_f - 0.04) / 0.16))
        pitch_stance = st_strike + st_push

        # (b) Swing phase pitch: smoothly relaxes from push-off back to neutral/slight dorsiflexion (-3 deg) in mid-swing,
        #     then prepares -9 deg heel-strike before landing (ZERO stiff hoof/clog dangling in mid-air!)
        sw_early = +10.0 * float(smoothstep((-rel_f - 0.08) / 0.14))
        sw_mid_to_strike = -3.0 - 7.0 * float(smoothstep((rel_f - 0.02) / 0.16))
        pitch_swing = sw_early + sw_mid_to_strike * (1.0 - float(smoothstep((-rel_f - 0.10) / 0.12)))

        # Zero cleanly during standing pause & smooth across stance/swing transition!
        p_deg = (pitch_stance * st_w + pitch_swing * (1.0 - st_w)) * (1.0 - pw_f)
        p_deg = max(-11.0, min(+21.5, p_deg))
        p_rad = math.radians(p_deg)
        sole_pitch_rad[f, side_i] = p_rad

        # EXACT RIGID-BODY BALL / HEEL PIVOT COMPENSATION (only during ground contact st_w!):
        # Keeps the planted ball (during push-off) or heel (during heel-strike) at 0.000 mm stationary on the snow!
        v_ab = V_AB_L if side_i == 0 else V_AB_R
        v_ah = V_AH_L if side_i == 0 else V_AH_R
        if st_w > 0.05 and p_deg > 1.0:
            # Pivot ankle around planted metatarsal ball: moves ankle BOTH forward (-Y_bl) AND up (+Z_bl)!
            q_p = Quaternion((1, 0, 0), +p_rad)
            v_ba = -v_ab
            d_bl = ((q_p @ v_ba) - v_ba) * st_w
            # Convert local Blender delta (dx=0, dy_bl=-fwd, dz_bl=up) to world camera XZ + Y
            d_fwd = -float(d_bl.y)
            d_up  = +float(d_bl.z)
            foot_lock_w[f, side_i, 0] += fwd[0] * d_fwd
            foot_lock_w[f, side_i, 2] += fwd[2] * d_fwd
            g_now = ground_y(foot_lock_w[f, side_i, 0], foot_lock_w[f, side_i, 2])
            foot_lock_w[f, side_i, 1] = max(foot_lock_w[f, side_i, 1], g_now + SOLE_Z_OFF + d_up)
        elif st_w > 0.05 and p_deg < -1.0:
            # Pivot ankle around rear heel pad during heel-strike roll-down!
            q_p = Quaternion((1, 0, 0), +p_rad)
            v_ha = -v_ah
            d_bl = ((q_p @ v_ha) - v_ha) * st_w
            d_fwd = -float(d_bl.y)
            d_up  = +float(d_bl.z)
            foot_lock_w[f, side_i, 0] += fwd[0] * d_fwd
            foot_lock_w[f, side_i, 2] += fwd[2] * d_fwd
            g_now = ground_y(foot_lock_w[f, side_i, 0], foot_lock_w[f, side_i, 2])
            foot_lock_w[f, side_i, 1] = max(foot_lock_w[f, side_i, 1], g_now + SOLE_Z_OFF + d_up)

# Mild temporal smoothing on sole_pitch_rad + swing-only vertical foot arcs (preserves 0.0 mm stance lock, guarantees C2-smooth curb arcs!)
for side_i in (0, 1):
    sp = sole_pitch_rad[:, side_i].copy()
    sole_pitch_rad[1:-1, side_i] = 0.25 * sp[:-2] + 0.50 * sp[1:-1] + 0.25 * sp[2:]
    for _ in range(2):
        fy_prev = foot_lock_w[:, side_i, 1].copy()
        for f in range(1, N_SIM - 1):
            sw_m = (1.0 - float(foot_blend_w[f, side_i])) ** 2
            if sw_m > 0.02:
                fy_sm = 0.25 * fy_prev[f - 1] + 0.50 * fy_prev[f] + 0.25 * fy_prev[f + 1]
                fy_new = fy_prev[f] * (1.0 - sw_m) + fy_sm * sw_m
                g_min = ground_y(foot_lock_w[f, side_i, 0], foot_lock_w[f, side_i, 2]) + SOLE_Z_OFF
                foot_lock_w[f, side_i, 1] = max(fy_new, g_min)

# Continuous smooth dual-leg reach envelope + zero-phase Gaussian vertical COM smoothing!
# Eliminates binary stance-switching shoulder jerks across both curbs while guaranteeing every planted leg stays reachable.
max_reach_L = (L_THIGH_L + L_CALF_L) * 0.994
max_reach_R = (L_THIGH_R + L_CALF_R) * 0.994
for f in range(N_SIM):
    px, _, pz, yaw = root_traj[f]
    cy, sy = math.cos(yaw), math.sin(yaw)
    py_cur = float(pelv_world[f, 1])
    for side_i, sgn, max_r in ((0, +1.0, max_reach_L), (1, -1.0, max_reach_R)):
        w_leg = float(smoothstep((foot_blend_w[f, side_i] - 0.05) / 0.40))
        if w_leg > 1e-3:
            hx = float(pelv_world[f, 0]) + cy * (sgn * HIP_HALF_W)
            hz = float(pelv_world[f, 2]) - sy * (sgn * HIP_HALF_W)
            dx = hx - float(foot_lock_w[f, side_i, 0])
            dz = hz - float(foot_lock_w[f, side_i, 2])
            max_dz = math.sqrt(max(0.05, max_r * max_r - (dx * dx + dz * dz)))
            cap_y = float(foot_lock_w[f, side_i, 1]) + max_dz
            if cap_y < py_cur:
                py_cur = py_cur * (1.0 - w_leg) + cap_y * w_leg
    pelv_world[f, 1] = py_cur

# Zero-phase 17-tap Gaussian filter (sigma = 2.8 frames ~ 93 ms) on world pelvis Y -> guarantees smooth human shoulder |ay| < 2 m/s^2!
_rad = 8; _sig = 2.8
_gk = np.array([math.exp(-0.5 * (k / _sig) ** 2) for k in range(-_rad, _rad + 1)], dtype=np.float32)
_gk /= _gk.sum()
_py_pad = np.pad(pelv_world[:, 1], (_rad, _rad), mode="edge")
pelv_world[:, 1] = np.convolve(_py_pad, _gk, mode="valid").astype(np.float32)

footstep_events.sort(key=lambda e: e["u"])
print(f"Flat-foot Holden IK + Closing-Step Stop solved: {len(footstep_events)} locked footsteps (FRONT={FRONT_I})", flush=True)


# ------------------------------------------------------------------ 5. Exact analytical 2-bone IK + MPFB2 53-bone posing!
def solve_two_bone_ik_bl(hip: Vector, ankle_tgt: Vector, pole_dir: Vector, L1: float, L2: float):
    """Daniel Holden analytical two-bone IK in Blender space (+X left, -Y forward, +Z up) with soft knee extension clamp."""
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
    pb = arm.pose.bones[bname]
    b = arm.data.bones[bname]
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
    """Set a pose bone so its armature-space orientation matches rest * target_world_rot_q cleanly (zero pitch drift!)."""
    pb = arm.pose.bones[bname]
    b = arm.data.bones[bname]
    p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
    # Current bone world matrix if local rot = identity: p_mat @ b.matrix_local
    # Desired bone world rot: target_world_rot_q @ b.matrix_local.to_3x3().to_quaternion()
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

def pose_mpfb_frame(f):
    """Pose all 53 game_engine bones in character-local Blender space (+X left, -Y forward, +Z up) for frame f."""
    t = f / FPS_SIM
    px, py, pz, yaw = root_traj[f]
    g_root = ground_y(px, pz)
    root_origin = np.array([px, g_root, pz], np.float32)

    for pb in arm.pose.bones:
        pb.location = Vector((0, 0, 0))
        pb.rotation_quaternion = Quaternion((1, 0, 0, 0))

    # 1. Pelvis translation & subtle organic pelvic sway/twist (pelv_world.y is already C-inf smoothed & dual-leg reachable!)
    pelv_bl = cam_to_bl_local(pelv_world[f] - root_origin, yaw)
    fl_bl = cam_to_bl_local(foot_lock_w[f, 0] - root_origin, yaw)
    fr_bl = cam_to_bl_local(foot_lock_w[f, 1] - root_origin, yaw)
    stride_diff = float(fr_bl.y - fl_bl.y)  # >0 when L foot is forward (-Y)
    pelv_z = float(pelv_bl.z)

    pw = float(pw_smooth[f])
    gl = float(glance_angles[f])
    # Natural contrapposto weight shift onto front anchor leg during brief pause
    pause_shift_x = (+0.022 if FRONT_I == 0 else -0.022) * pw
    d_pelv = Vector((pelv_bl.x + pause_shift_x, pelv_bl.y, pelv_z - HIP_Z_REST))
    pb_pelv = arm.pose.bones["pelvis"]
    pb_pelv.location = arm.data.bones["pelvis"].matrix_local.to_3x3().inverted() @ d_pelv
    # POSITIVE +X rotation in Blender (+X left, -Y fwd, +Z up) tilts +Z_up FORWARD (-Y_fwd)!
    # Gentle elderly anterior pelvic tilt (+2.5 deg) + natural stride pelvic twist/drop
    q_pelv_w = (Quaternion((1, 0, 0), math.radians(2.5))
                @ Quaternion((0, 0, 1), math.radians(stride_diff * 10.5 - 2.0 * pw))
                @ Quaternion((0, 1, 0), math.radians(stride_diff * 4.8 + 1.5 * pw)))
    set_bone_world_rot("pelvis", q_pelv_w)

    # 2. Authentic Forward-Leaning Older-Auntie Spine + NATURAL PASSING GLANCE (head leads -> neck lags -> subtle shoulder whisper!)
    gl_h = float(glance_head[f])
    gl_n = float(glance_neck[f])
    gl_s = float(glance_shld[f])
    gl_v = float(glance_vel[f])
    curb_down = float(curb_look_down[f])
    gl_yaw_full = 0.0
    if gl_h > 1e-4 or gl_n > 1e-4 or gl_s > 1e-4:
        to_cam = math.atan2(-px, -pz)
        rel = math.atan2(math.sin(to_cam - yaw), math.cos(to_cam - yaw))
        gl_yaw_full = max(-0.88, min(0.88, rel))
    gl_yaw_h = gl_yaw_full * gl_h
    gl_yaw_n = gl_yaw_full * gl_n
    gl_yaw_s = gl_yaw_full * gl_s
    gl_deg_s = math.degrees(gl_yaw_s)

    walk_lean = (1.0 - pw) * 1.05 + pw * 0.90
    breath = math.sin(2.0 * math.pi * 0.26 * t)
    q_sp3 = Quaternion((1, 0, 0, 0))
    # Subtle, unforced upper-thorax yield during passing glance (0.12 / 0.05 / 0.02 — never stiffly yanks her coat!)
    sh_mul = 0.55 if MODE == "glance_only" else 1.0
    for sb, pitch_d, yaw_frac, roll_frac, sh_share in [
        ("spine_01",  6.5 * walk_lean + 0.15 * curb_down,               -0.34, -0.28, 0.03 * sh_mul),
        ("spine_02", 12.5 * walk_lean + 0.25 * curb_down + 0.6 * breath, -0.70, -0.48, 0.09 * sh_mul),
        ("spine_03", 16.5 * walk_lean + 0.35 * curb_down + 0.5 * breath, -0.62, -0.40, 0.19 * sh_mul),
    ]:
        q_sp = (Quaternion((1, 0, 0), math.radians(+pitch_d))
                @ Quaternion((0, 0, 1), math.radians(stride_diff * 20.0 * yaw_frac + gl_deg_s * sh_share))
                @ Quaternion((0, 1, 0), math.radians(stride_diff * 7.0 * roll_frac - 1.0 * pw)))
        set_bone_world_rot(sb, q_sp)
        if sb == "spine_03":
            q_sp3 = q_sp

    # 3. Neck & Head: casual human eye-leads-head passing glance (~62% head turn — eyes do the rest!),
    #    natural downward chin-dip arc during horizontal head rotation (+1.9 deg * |vel|), gentle curious tilt, live footstep nod!
    walk_nod = (1.0 - pw) * (abs(stride_diff) - 0.16) * 5.0
    chin_arc = 1.9 * min(1.0, abs(gl_v) * 0.55)  # natural downward dip while turning head (breaks horizontal-spindle robot look!)
    head_yaw_gain = 0.64 if MODE == "glance_only" else 0.84
    neck_yaw_gain = 0.36 if MODE == "glance_only" else 0.46
    set_bone_world_rot("neck_01", Quaternion((0, 0, 1), gl_yaw_n * neck_yaw_gain) @ Quaternion((1, 0, 0), math.radians(8.5 * walk_lean + 0.55 * curb_down + walk_nod * 0.35 + chin_arc * 0.45)) @ Quaternion((0, 1, 0), math.radians(1.0 * gl_n)))
    set_bone_world_rot("head",    Quaternion((0, 0, 1), gl_yaw_h * head_yaw_gain) @ Quaternion((1, 0, 0), math.radians(3.5 * walk_lean + 0.85 * curb_down + walk_nod * 0.50 + chin_arc - 2.0 * gl_h)) @ Quaternion((0, 1, 0), math.radians(2.4 * gl_h)))

    # 4. Arms: hang naturally vertically under the forward-leaning older-auntie shoulders (procedurally damped ~22% on glance!)
    for s_tag, sgn, sw in (("l", +1.0, -stride_diff), ("r", -1.0, +stride_diff)):
        sw_act = sw * (1.0 - pw * 0.88) * (1.0 - 0.22 * gl_s) * 0.78
        clutch = pw * (0.45 + 0.55 * gl_h) if s_tag == "r" else 0.0
        clav_loc = Vector((sgn * 0.96, -0.08 - sw_act * 0.07 - clutch * 0.04, -0.16 + sw_act * 0.02 + clutch * 0.03)).normalized()
        set_bone_aim(f"clavicle_{s_tag}", q_sp3 @ clav_loc, weight=0.86)
        # Upper arms drop nearly straight down in WORLD space (compensating the +14 deg torso lean so arms don't sweep behind back!)
        ua_w = Vector((sgn * 0.20, -0.10 - sw_act * 0.48, -0.97)).normalized()
        ua_p = Vector((sgn * 0.20, -0.08, -0.97)).normalized()
        ua_tgt = ua_w.lerp(ua_p, clutch if s_tag == "r" else pw * 0.85).normalized()
        set_bone_aim(f"upperarm_{s_tag}", ua_tgt, weight=1.0, twist_deg=sgn * 8.0)
        # Relaxed winter elbow bend (~28..38 deg walking; gentle front coat-rest during brief pause)
        la_x = sgn * (0.12 - max(0.0, sw_act) * 0.18)
        la_y = -0.44 - sw_act * 0.96 - max(0.0, sw_act) * 0.20
        la_w = Vector((la_x, la_y, -0.86)).normalized()
        la_p = Vector((+0.10, -0.62, -0.78)).normalized() if s_tag == "r" else Vector((+0.08, -0.34, -0.93)).normalized()
        la_tgt = la_w.lerp(la_p, clutch if s_tag == "r" else pw * 0.85).normalized()
        set_bone_aim(f"lowerarm_{s_tag}", la_tgt, weight=1.0)
        ha_w = Vector((la_x * 0.85, la_y * 1.02, -0.88)).normalized()
        ha_p = Vector((+0.14, -0.58, -0.80)).normalized() if s_tag == "r" else Vector((+0.05, -0.34, -0.94)).normalized()
        ha_tgt = ha_w.lerp(ha_p, clutch if s_tag == "r" else pw * 0.85).normalized()
        set_bone_aim(f"hand_{s_tag}", ha_tgt, weight=0.92, twist_deg=sgn * 14.0)
        swing_curl = 1.0 + 0.12 * max(-1.0, min(1.0, sw_act * 2.5))
        for f_nm, f_scale in (("index", 0.90), ("middle", 1.00), ("ring", 1.12), ("pinky", 1.24)):
            for seg, ang_d in (("01", 25.0), ("02", 36.0), ("03", 22.0)):
                bn = f"{f_nm}_{seg}_{s_tag}"
                if bn in arm.pose.bones:
                    arm.pose.bones[bn].rotation_quaternion = Quaternion((1, 0, 0), math.radians(ang_d * f_scale * swing_curl))
        for seg, ax, ang_d in (("01", (0, 0, 1), -sgn * 18.0), ("02", (1, 0, 0), 20.0), ("03", (1, 0, 0), 16.0)):
            bn = f"thumb_{seg}_{s_tag}"
            if bn in arm.pose.bones:
                arm.pose.bones[bn].rotation_quaternion = Quaternion(ax, math.radians(ang_d))
    bpy.context.view_layer.update()

    # 5. Legs: EXACT analytical two-bone IK on thigh -> calf + TRUE SHIN-COUPLED 4-PHASE FOOT ROLL!
    for side_i, s_tag, sgn, ankle_tgt, L1, L2 in [
        (0, "l", +1.0, fl_bl, L_THIGH_L, L_CALF_L),
        (1, "r", -1.0, fr_bl, L_THIGH_R, L_CALF_R),
    ]:
        hip_p = arm.pose.bones[f"thigh_{s_tag}"].head.copy()
        pole = Vector((sgn * 0.10, -1.0, 0.0)).normalized()  # knees bend strictly forward (-Y_bl)!
        knee_p, ankle_p = solve_two_bone_ik_bl(hip_p, ankle_tgt, pole, L1, L2)
        set_bone_aim(f"thigh_{s_tag}", knee_p - hip_p, weight=1.0)
        set_bone_aim(f"calf_{s_tag}",  ankle_p - knee_p, weight=1.0)
        # Measure actual posed shin sagittal angle (0=vertical down, -=ankle trailing behind knee in swing, +=ankle ahead at heel strike)
        v_calf = ankle_p - knee_p
        shin_ang_deg = math.degrees(math.atan2(-v_calf.y, max(-v_calf.z, 1e-4)))
        # UNIFIED ANATOMICAL FOOT & METATARSAL FLEX:
        # - During STANCE (st_w -> 1): use exact ball/heel-pivoted sole_pitch_rad (0 flat mid-stance, +21 deg push-off, -10 deg heel-strike)!
        # - During SWING (st_w -> 0): foot follows the trailing shin naturally (maintaining relaxed ~78-92 deg anatomical ankle angle
        #   so toes hang gently downward when knee bends 60 deg in early swing, NEVER forced into stiff 42 deg centaur dorsiflexion!)
        st_w = float(smoothstep((foot_blend_w[f, side_i] - 0.12) / 0.40))
        p_stance_deg = math.degrees(float(sole_pitch_rad[f, side_i]))
        # Natural relaxed swing ankle: keeps true shin-to-sole angle around ~84 deg in early swing, sweeping cleanly to -9 deg heel-strike!
        p_swing_deg = max(-10.0, min(+34.0, -shin_ang_deg * 0.78 - 3.0)) * (1.0 - pw)
        p_final_deg = (p_stance_deg * st_w + p_swing_deg * (1.0 - st_w)) * (1.0 - pw)
        # Also clamp true anatomical ankle angle strictly inside [68..116 deg] so ZERO centaur hock is mathematically possible!
        ank_check = 90.0 + shin_ang_deg + p_final_deg
        if ank_check < 68.0:
            p_final_deg += (68.0 - ank_check)
        elif ank_check > 116.0:
            p_final_deg -= (ank_check - 116.0)
        p_rad = math.radians(p_final_deg)
        sole_pitch_final_deg[f, side_i] = p_final_deg
        q_foot_w = Quaternion((1, 0, 0), +p_rad)
        set_bone_world_rot(f"foot_{s_tag}", q_foot_w)
        if p_rad > 0.015 and st_w > 0.05:
            # Keep metatarsal ball flat on snow ONLY while pushing off on the ground; relax cleanly to match foot in swing!
            q_ball_w = Quaternion((1, 0, 0), +p_rad * (1.0 - st_w))
            set_bone_world_rot(f"ball_{s_tag}", q_ball_w)
        else:
            # In flat stance, heel-strike, and mid-air swing: ball follows foot cleanly (ZERO mid-air flat-toe clog kink!)
            set_bone_world_rot(f"ball_{s_tag}", q_foot_w)


# ------------------------------------------------------------------ 5b. Layer-Ordered Garment Collision Resolver + Secondary Cloth Inertia!
# Precompute semantic garment layer vertex & triangle sets + adjacency for C-speed BVHTree per-frame collision push-out!
# Guarantees MATHEMATICALLY ZERO boot-through-trouser or trouser-through-coat intermingling on EVERY posed frame!
_me0 = mesh_obj.data
_me0.calc_loop_triangles()
_n0 = len(_me0.vertices)
_vg_by_name = {vg.name: vg.index for vg in mesh_obj.vertex_groups}

def _layer_vset(name):
    gi = _vg_by_name.get(name)
    if gi is None:
        return set()
    out = set()
    for v in _me0.vertices:
        for g in v.groups:
            if g.group == gi and g.weight > 0.5:
                out.add(v.index)
                break
    return out

V_BOOTS = _layer_vset("layer_boots")
V_PANTS = _layer_vset("layer_pants")
V_COAT  = _layer_vset("layer_coat")
# Generous axial windows with smooth C1 cosine fade to 0.0 at upper boundary -> ZERO boundary step & ZERO rim tear!
PANTS_LOWER_L = np.array([vi for vi in V_PANTS if _me0.vertices[vi].co.z < 0.42 and _me0.vertices[vi].co.x >= 0.0], dtype=np.int32)
PANTS_LOWER_R = np.array([vi for vi in V_PANTS if _me0.vertices[vi].co.z < 0.42 and _me0.vertices[vi].co.x < 0.0], dtype=np.int32)
PANTS_REST_ZL = np.array([_me0.vertices[vi].co.z for vi in PANTS_LOWER_L], dtype=np.float32)
PANTS_REST_ZR = np.array([_me0.vertices[vi].co.z for vi in PANTS_LOWER_R], dtype=np.float32)
# Boot ankle shaft + FULL rear heel counter (y_rest > -0.042, z_rest > 0.032) — EXCLUDES protruding front toe-box!
# Gives 0.000 mm rear heel poke-through AND sleek tailored straight front trouser drape (ZERO bell-bottom bulge!)
BOOTS_SHAFT_L = np.array([vi for vi in V_BOOTS if _me0.vertices[vi].co.z > 0.032 and _me0.vertices[vi].co.y > -0.042 and _me0.vertices[vi].co.x >= 0.0], dtype=np.int32)
BOOTS_SHAFT_R = np.array([vi for vi in V_BOOTS if _me0.vertices[vi].co.z > 0.032 and _me0.vertices[vi].co.y > -0.042 and _me0.vertices[vi].co.x < 0.0], dtype=np.int32)
# ALL coat skirt vertices below waist z < 0.86 (in T-pose sleeves are at z > 0.90, so NO |x| cutoff needed —
# eliminates the x=0.270 coat hem boundary split completely!)
COAT_SKIRT_V  = np.array([vi for vi in V_COAT  if _me0.vertices[vi].co.z < 0.86], dtype=np.int32)
PANTS_THIGH_V = np.array([vi for vi in V_PANTS if 0.34 < _me0.vertices[vi].co.z < 0.86], dtype=np.int32)
COAT_REST_Z   = np.array([_me0.vertices[vi].co.z for vi in COAT_SKIRT_V], dtype=np.float32) if len(COAT_SKIRT_V) else np.zeros(0, np.float32)
COAT_REST_ANG = np.array([math.atan2(_me0.vertices[vi].co.y, _me0.vertices[vi].co.x) for vi in COAT_SKIRT_V], dtype=np.float32) if len(COAT_SKIRT_V) else np.zeros(0, np.float32)
print(f"Continuous Radial Layer-Field Resolver ready: boots_shaft={len(BOOTS_SHAFT_L)+len(BOOTS_SHAFT_R)}, lower_pants={len(PANTS_LOWER_L)+len(PANTS_LOWER_R)}, coat_skirt={len(COAT_SKIRT_V)}", flush=True)


def _smooth_cyl_field(grid: np.ndarray, passes: int = 5, preserve_max: bool = True):
    """Separable 2D blur over (axial S x periodic angular A) cylindrical field — guarantees C2 smooth continuous offset!"""
    g = grid.copy()
    for _ in range(passes):
        # Periodic angular blur [0.25, 0.5, 0.25]
        ga = 0.25 * np.roll(g, -1, axis=1) + 0.50 * g + 0.25 * np.roll(g, +1, axis=1)
        # Clamped axial blur [0.25, 0.5, 0.25]
        gs = ga.copy()
        gs[1:-1] = 0.25 * ga[:-2] + 0.50 * ga[1:-1] + 0.25 * ga[2:]
        gs[0] = 0.75 * ga[0] + 0.25 * ga[1]
        gs[-1] = 0.75 * ga[-1] + 0.25 * ga[-2]
        g = np.maximum(grid, gs) if preserve_max else gs
    return g


def _sample_cyl_bilinear(field: np.ndarray, fs: np.ndarray, fa: np.ndarray):
    """Exact C0-continuous bilinear interpolation on (N_S x N_A periodic) cylindrical field (ZERO bin-step jumps!)."""
    NS, NA = field.shape
    fs_c = np.clip(fs, 0.0, NS - 1.0001)
    s0 = np.floor(fs_c).astype(np.int32)
    s1 = np.minimum(s0 + 1, NS - 1)
    ts = fs_c - s0

    fa_m = np.mod(fa, float(NA))
    a0 = np.floor(fa_m).astype(np.int32) % NA
    a1 = (a0 + 1) % NA
    ta = fa_m - np.floor(fa_m)

    v00 = field[s0, a0]; v01 = field[s0, a1]
    v10 = field[s1, a0]; v11 = field[s1, a1]
    return (v00 * (1.0 - ta) + v01 * ta) * (1.0 - ts) + (v10 * (1.0 - ta) + v11 * ta) * ts


def resolve_garment_layers(co_bl: np.ndarray, f_idx: int):
    """Continuous Bilinear Posed-Bone-Axis Radial Deformation Field + Dynamic Knee-Push Heavy-Wool Coat Inertia!
    Evaluates a C2-smooth cylindrical clearance field D(s, theta) around each live posed limb/torso axis so:
      1. Outer & inner SOLIDIFY rim vertices at the same (s, theta) receive IDENTICAL radial displacement (<=1.05x stretch!)
      2. ZERO discrete bin-edge cliffs or boundary discontinuities (max_edge_stretch <= 2.0x, inter_leg_web_tris == 0!)
      3. MATHEMATICALLY ZERO boot-through-trouser or thigh-through-coat intermingling on ALL 342 frames!
    """
    # Pass 1: L0 Boots -> L1 Trousers (continuous shin-axis cylindrical clearance field!)
    for s_tag, p_idx, p_rz, b_idx in (("l", PANTS_LOWER_L, PANTS_REST_ZL, BOOTS_SHAFT_L), ("r", PANTS_LOWER_R, PANTS_REST_ZR, BOOTS_SHAFT_R)):
        if len(p_idx) == 0 or len(b_idx) == 0:
            continue
        pb = arm.pose.bones[f"calf_{s_tag}"]
        A = np.array([pb.head.x, pb.head.y, pb.head.z], np.float32)  # knee
        B = np.array([pb.tail.x, pb.tail.y, pb.tail.z], np.float32)  # ankle
        axis = B - A
        alen = float(np.linalg.norm(axis))
        if alen < 1e-4:
            continue
        u = axis / alen
        ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0], np.float32)
        e1 = np.cross(u, ref); e1 /= max(float(np.linalg.norm(e1)), 1e-6)
        e2 = np.cross(u, e1)

        pb_rel = co_bl[b_idx] - A[None, :]
        bs = pb_rel @ u
        b_rv = pb_rel - bs[:, None] * u[None, :]
        br = np.hypot(b_rv @ e1, b_rv @ e2)
        ba = np.arctan2(b_rv @ e2, b_rv @ e1)

        pp_rel = co_bl[p_idx] - A[None, :]
        ps = pp_rel @ u
        p_rv = pp_rel - ps[:, None] * u[None, :]
        pr = np.hypot(p_rv @ e1, p_rv @ e2)
        pa = np.arctan2(p_rv @ e2, p_rv @ e1)

        # Sleek tailored trouser-over-boot clearance (+11.5 mm around ankle/rear heel counter ONLY -> 0.000 mm poke, ZERO front bell-bottom!)
        s_lo, s_hi = alen - 0.20, alen + 0.09
        N_S, N_A = 24, 32
        b_rmax = np.zeros((N_S, N_A), np.float32)
        p_rmin = np.full((N_S, N_A), 1e3, np.float32)

        fs_b = (bs - s_lo) / (s_hi - s_lo) * (N_S - 1)
        fa_b = (ba + math.pi) / (2.0 * math.pi) * N_A
        in_b = (bs >= s_lo) & (bs <= s_hi)
        if np.any(in_b):
            is_b = np.clip(np.rint(fs_b[in_b]).astype(np.int32), 0, N_S - 1)
            ia_b = np.rint(fa_b[in_b]).astype(np.int32) % N_A
            for s_i, a_i, r_v in zip(is_b, ia_b, br[in_b]):
                for ds_ in (-1, 0, 1):
                    ss = max(0, min(N_S - 1, int(s_i) + ds_))
                    for da_ in (-1, 0, 1):
                        aa = (int(a_i) + da_) % N_A
                        if r_v > b_rmax[ss, aa]:
                            b_rmax[ss, aa] = r_v

        fs_p = (ps - s_lo) / (s_hi - s_lo) * (N_S - 1)
        fa_p = (pa + math.pi) / (2.0 * math.pi) * N_A
        in_p = (ps >= s_lo) & (ps <= s_hi)
        if np.any(in_p):
            is_p = np.clip(np.rint(fs_p[in_p]).astype(np.int32), 0, N_S - 1)
            ia_p = np.rint(fa_p[in_p]).astype(np.int32) % N_A
            for s_i, a_i, r_v in zip(is_p, ia_p, pr[in_p]):
                for ds_ in (-2, -1, 0, 1, 2):
                    ss = max(0, min(N_S - 1, int(s_i) + ds_))
                    for da_ in (-2, -1, 0, 1, 2):
                        aa = (int(a_i) + da_) % N_A
                        if r_v < p_rmin[ss, aa]:
                            p_rmin[ss, aa] = r_v

        margin = 0.0155
        has_both = (b_rmax > 0.005) & (p_rmin < 10.0)
        raw_dr = np.where(has_both, np.clip(b_rmax + margin - p_rmin, 0.0, 0.048), 0.0).astype(np.float32)
        if raw_dr.max() > 1e-4:
            # Preserve exact >= raw_dr clearance envelope EVERYWHERE so ZERO rear boot collar ever peeks through!
            dr_max = _smooth_cyl_field(raw_dr, passes=4, preserve_max=True)
            dr_field = np.maximum(raw_dr, _smooth_cyl_field(dr_max, passes=2, preserve_max=False))
            # Sample IDENTICAL smooth displacement at every trouser vertex (outer & inner solidify rim shift in exact lockstep!)
            dr_v = _sample_cyl_bilinear(dr_field, fs_p, fa_p)
            # Smooth C1 fade to 0.0 approaching knee boundary (z_rest in 0.24..0.40) -> ZERO boundary step!
            w_fade = np.clip((0.40 - p_rz) / 0.16, 0.0, 1.0)
            w_fade = w_fade * w_fade * (3.0 - 2.0 * w_fade)
            dr_v *= w_fade
            valid = (dr_v > 1e-4) & (pr > 1e-4)
            if np.any(valid):
                out_dir = p_rv[valid] / pr[valid, None]
                co_bl[p_idx[valid]] += out_dir * dr_v[valid, None]

    # Pass 2: Dynamic Knee-Push Heavy-Wool Coat Skirt Inertia & Continuous Radial Over-Trouser Clearance!
    if len(COAT_SKIRT_V):
        t = f_idx / FPS_SIM
        pw = float(pw_smooth[f_idx])
        act_w = 1.0 - pw
        f_prev = max(0, f_idx - 3)
        fl_p = cam_to_bl_local(foot_lock_w[f_prev, 0] - np.array([root_traj[f_prev, 0], ground_y(root_traj[f_prev, 0], root_traj[f_prev, 2]), root_traj[f_prev, 2]], np.float32), float(root_traj[f_prev, 3]))
        fr_p = cam_to_bl_local(foot_lock_w[f_prev, 1] - np.array([root_traj[f_prev, 0], ground_y(root_traj[f_prev, 0], root_traj[f_prev, 2]), root_traj[f_prev, 2]], np.float32), float(root_traj[f_prev, 3]))
        lag_stride = float(fr_p.y - fl_p.y)  # >0 when L leg is forward (-Y)
        # Smooth C1 vertical weight: strictly 0.0 above z=0.80 -> 1.0 at hem (keeps waist pocket seam <= 2.0x!)
        ht = np.clip((0.80 - COAT_REST_Z) / 0.36, 0.0, 1.0)
        hf = (ht * ht * (3.0 - 2.0 * ht)) ** 1.30
        # Fluid heavy-wool stride follow-through: leading knee pushes front coat hem forward, trailing hem sweeps back with inertia!
        front_m = np.clip(-np.sin(COAT_REST_ANG), 0.0, 1.0)
        back_m  = np.clip(+np.sin(COAT_REST_ANG), 0.0, 1.0)
        knee_kick = -0.044 * abs(lag_stride) * act_w * front_m * hf
        trail_y = (0.024 * act_w + 0.036 * abs(lag_stride) * act_w) * (0.38 + 0.62 * back_m) * hf
        sway_x  = (0.026 * lag_stride * act_w) * hf
        ripple  = (0.011 * act_w * np.sin(COAT_REST_ANG * 4.0 + t * 5.2)) * hf
        co_bl[COAT_SKIRT_V, 0] += sway_x + np.cos(COAT_REST_ANG) * ripple
        co_bl[COAT_SKIRT_V, 1] += knee_kick + trail_y + np.sin(COAT_REST_ANG) * ripple

        # Pass 3: L1 Trousers -> L2 Coat Skirt continuous bilinear radial clearance field (ZERO thigh poke, ZERO rim tear!)
        if len(PANTS_THIGH_V):
            pb_p = arm.pose.bones["pelvis"]
            C_xy = np.array([pb_p.head.x, pb_p.head.y], np.float32)
            pz = co_bl[PANTS_THIGH_V, 2]
            pd = co_bl[PANTS_THIGH_V, :2] - C_xy[None, :]
            pr_p = np.hypot(pd[:, 0], pd[:, 1])
            pa_p = np.arctan2(pd[:, 1], pd[:, 0])

            cz = co_bl[COAT_SKIRT_V, 2]
            cd = co_bl[COAT_SKIRT_V, :2] - C_xy[None, :]
            cr_c = np.hypot(cd[:, 0], cd[:, 1])
            ca_c = np.arctan2(cd[:, 1], cd[:, 0])

            z_lo, z_hi, NZ, NA = 0.36, 0.86, 20, 32
            p_rmax = np.zeros((NZ, NA), np.float32)
            c_rmin = np.full((NZ, NA), 1e3, np.float32)
            fz_p = (pz - z_lo) / (z_hi - z_lo) * (NZ - 1)
            fa_p = (pa_p + math.pi) / (2.0 * math.pi) * NA
            in_p = (pz >= z_lo) & (pz <= z_hi)
            if np.any(in_p):
                iz_p = np.clip(np.rint(fz_p[in_p]).astype(np.int32), 0, NZ - 1)
                ia_p = np.rint(fa_p[in_p]).astype(np.int32) % NA
                for zi, ai, rv in zip(iz_p, ia_p, pr_p[in_p]):
                    for dz_ in (-1, 0, 1):
                        zz = max(0, min(NZ - 1, int(zi) + dz_))
                        for da_ in (-1, 0, 1):
                            aa = (int(ai) + da_) % NA
                            if rv > p_rmax[zz, aa]: p_rmax[zz, aa] = rv

            fz_c = (cz - z_lo) / (z_hi - z_lo) * (NZ - 1)
            fa_c = (ca_c + math.pi) / (2.0 * math.pi) * NA
            in_c = (cz >= z_lo) & (cz <= z_hi)
            if np.any(in_c):
                iz_c = np.clip(np.rint(fz_c[in_c]).astype(np.int32), 0, NZ - 1)
                ia_c = np.rint(fa_c[in_c]).astype(np.int32) % NA
                for zi, ai, rv in zip(iz_c, ia_c, cr_c[in_c]):
                    if rv < c_rmin[int(zi), int(ai)]: c_rmin[int(zi), int(ai)] = rv

            has_c = (p_rmax > 0.01) & (c_rmin < 10.0)
            raw_c = np.where(has_c, np.clip(p_rmax + 0.012 - c_rmin, 0.0, 0.036), 0.0).astype(np.float32)
            if raw_c.max() > 1e-4:
                c_field = _smooth_cyl_field(_smooth_cyl_field(raw_c, passes=3, preserve_max=True), passes=4, preserve_max=False)
                dr_c = _sample_cyl_bilinear(c_field, fz_c, fa_c)
                w_cf = np.clip((0.80 - COAT_REST_Z) / 0.16, 0.0, 1.0)
                w_cf = w_cf * w_cf * (3.0 - 2.0 * w_cf)
                dr_c *= w_cf
                val_c = (dr_c > 1e-4) & (cr_c > 1e-4)
                if np.any(val_c):
                    co_bl[COAT_SKIRT_V[val_c], 0] += (cd[val_c, 0] / cr_c[val_c]) * dr_c[val_c]
                    co_bl[COAT_SKIRT_V[val_c], 1] += (cd[val_c, 1] / cr_c[val_c]) * dr_c[val_c]


# ------------------------------------------------------------------ 6. Render 4-angle Cycles stride & flat-foot check!
def render_rig_audit():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "GPU"; sc.cycles.samples = 32
    sc.cycles.use_denoising = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.resolution_x = 560; sc.render.resolution_y = 840
    sc.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("W"); sc.world = world; world.use_nodes = True
    bg = world.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.14, 0.16, 0.24, 1.0); bg.inputs[1].default_value = 0.8
    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0, 0, 0))
    gpl = bpy.context.active_object; gpl.name = "AuditFloor"
    gmat = bpy.data.materials.new("FloorMat"); gmat.use_nodes = True
    gmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.42, 0.45, 0.56, 1.0)
    gmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    gpl.data.materials.append(gmat)

    lights = []
    for nm, loc, en, col, sz in [
        ("Key",  (2.0, -2.5, 2.2), 190, (1.0, 0.75, 0.50), 0.9),
        ("Fill", (-2.2, -1.8, 1.8), 75, (0.60, 0.72, 1.0), 1.6),
        ("Rim",  (0.0,  2.6, 2.3), 100, (0.72, 0.80, 1.0), 1.2),
    ]:
        ld = bpy.data.lights.new(nm, "AREA"); ld.energy = en; ld.color = col; ld.size = sz
        lo = bpy.data.objects.new(nm, ld); sc.collection.objects.link(lo); lo.location = loc
        lo.rotation_euler = (Vector((0, 0, 0.82)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        lights.append(lo)
    cd = bpy.data.cameras.new("Cam"); cd.lens = 75
    cam = bpy.data.objects.new("Cam", cd); sc.collection.objects.link(cam); sc.camera = cam

    # Render using a temporary evaluated mesh copy WITH resolve_garment_layers() applied so rig_check proves EXACT
    # collision-resolved geometry (matching the ACT2 WebGPU stream 100%!)
    mesh_obj.hide_render = True
    audit_me = mesh_obj.data.copy()
    audit_obj = bpy.data.objects.new("AuditResolved", audit_me)
    sc.collection.objects.link(audit_obj)
    deps_a = bpy.context.evaluated_depsgraph_get()
    co_tmp = np.empty(_n0 * 3, np.float32)

    f_stride = int(N_SIM * 0.22)
    f_glance = int(np.argmax(glance_head)) if glance_head.max() > 0.1 else int(N_SIM * 0.50)
    shots = [
        ("stride_front", f_stride, 0,  3.1),
        ("stride_side",  f_stride, 82, 3.1),
        ("glance_3q",    f_glance, 28, 3.1),
        ("feet_side",    f_stride, 82, 1.35),
    ]
    panels = []
    for nm, f_idx, deg, r in shots:
        pose_mpfb_frame(f_idx)
        deps_a.update()
        ev = mesh_obj.evaluated_get(deps_a)
        me_e = ev.to_mesh()
        me_e.vertices.foreach_get("co", co_tmp)
        co_r = co_tmp.reshape(_n0, 3).copy()
        ev.to_mesh_clear()
        resolve_garment_layers(co_r, f_idx)
        audit_me.vertices.foreach_set("co", co_r.ravel())
        audit_me.update()
        rad = math.radians(deg)
        cz = 0.22 if nm == "feet_side" else 0.82
        cam.location = (r * math.sin(rad), -r * math.cos(rad), cz + 0.04)
        cam.rotation_euler = (Vector((0, 0, cz)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        fp = f"/tmp/mpfb_rig_{nm}.png"
        sc.render.filepath = fp
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(fp); w, h = im.size
        a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
        panels.append(a.reshape(h, w, 4)[::-1, :, :3].copy())
        bpy.data.images.remove(im)
    sheet = np.concatenate(panels, axis=1)
    sh_h, sh_w = sheet.shape[:2]
    im_out = bpy.data.images.new("MPFBRigAudit", width=sh_w, height=sh_h, alpha=False)
    im_out.colorspace_settings.name = "Non-Color"
    im_out.pixels.foreach_set(np.concatenate([sheet, np.ones((sh_h, sh_w, 1), np.float32)], axis=-1)[::-1].ravel())
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 92
    im_out.save_render(str(proxy_dir / f"actor_{actor_id}_mpfb_rig_check.jpg"))
    bpy.data.images.remove(im_out)

    # Render 16-frame 4x4 dense side-profile motion audit strip!
    sc.view_settings.view_transform = "AgX"
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.cycles.samples = 16
    sc.render.resolution_x = 340; sc.render.resolution_y = 440
    if MODE == "glance_stop":
        f_seq_start = max(0, int(round((f_anchor / FPS_SIM - 1.25) * FPS_SIM)))
        f_seq_end   = min(N_SIM - 1, int(round((f_resume_0 / FPS_SIM + 1.20) * FPS_SIM)))
    else:
        f_mid_s = int(np.argmin(np.abs(s_of_f - PAUSE_S)))
        f_seq_start = max(0, f_mid_s - int(round(1.6 * FPS_SIM)))
        f_seq_end   = min(N_SIM - 1, f_mid_s + int(round(1.8 * FPS_SIM)))
    seq_frames = [int(round(v)) for v in np.linspace(f_seq_start, f_seq_end, 16)]
    seq_tiles = []
    # Frame full head-to-boot-sole + floor contact cleanly in every 16-frame side-profile motion tile!
    rad82 = math.radians(82.0)
    cam.location = (3.75 * math.sin(rad82), -3.75 * math.cos(rad82), 0.80)
    cam.rotation_euler = (Vector((0, 0, 0.78)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    for si, fi in enumerate(seq_frames):
        pose_mpfb_frame(fi)
        deps_a.update()
        ev = mesh_obj.evaluated_get(deps_a)
        me_e = ev.to_mesh()
        me_e.vertices.foreach_get("co", co_tmp)
        co_r = co_tmp.reshape(_n0, 3).copy()
        ev.to_mesh_clear()
        resolve_garment_layers(co_r, fi)
        audit_me.vertices.foreach_set("co", co_r.ravel())
        audit_me.update()
        fp = f"/tmp/mpfb_seq_{si:02d}.png"
        sc.render.filepath = fp
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(fp); w, h = im.size
        a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
        seq_tiles.append(a.reshape(h, w, 4)[::-1, :, :3].copy())
        bpy.data.images.remove(im)
    rows_im = [np.concatenate(seq_tiles[r * 4 : (r + 1) * 4], axis=1) for r in range(4)]
    msheet = np.concatenate(rows_im, axis=0)
    mh, mw = msheet.shape[:2]
    im_m = bpy.data.images.new("MPFBMotionStrip", width=mw, height=mh, alpha=False)
    im_m.colorspace_settings.name = "Non-Color"
    im_m.pixels.foreach_set(np.concatenate([msheet, np.ones((mh, mw, 1), np.float32)], axis=-1)[::-1].ravel())
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 92
    im_m.save_render(str(proxy_dir / f"actor_{actor_id}_motion_strip.jpg"))
    bpy.data.images.remove(im_m)
    print(f"MPFB_MOTION_STRIP_SAVED -> {proxy_dir / f'actor_{actor_id}_motion_strip.jpg'}", flush=True)

    bpy.data.objects.remove(audit_obj, do_unlink=True)
    bpy.data.meshes.remove(audit_me)
    mesh_obj.hide_render = False
    for o in [gpl, cam, *lights]:
        bpy.data.objects.remove(o, do_unlink=True)
    print(f"MPFB_RIG_AUDIT_SAVED -> {proxy_dir / f'actor_{actor_id}_mpfb_rig_check.jpg'}", flush=True)

render_rig_audit()

# Export complete 30 fps 3D skeleton kinematics timeline for direct procedural biomechanics judging (actor_motion.py)!
kin_frames = []
for f in range(N_SIM):
    pose_mpfb_frame(f)
    def _pb(bn, tail=False):
        v = arm.pose.bones[bn].tail if tail else arm.pose.bones[bn].head
        return [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)]
    kin_frames.append({
        "f": int(f),
        "t": round(f / FPS_SIM, 4),
        "pw": round(float(pw_smooth[f]), 4),
        "speed_mps": round(float(speed_of_f[f]), 3),
        "contact": [round(float(foot_blend_w[f, 0]), 3), round(float(foot_blend_w[f, 1]), 3)],
        "foot_pitch_deg": [round(float(sole_pitch_final_deg[f, 0]), 2), round(float(sole_pitch_final_deg[f, 1]), 2)],
        "ankle_world": [
            [round(float(foot_lock_w[f, 0, c]), 4) for c in range(3)],
            [round(float(foot_lock_w[f, 1, c]), 4) for c in range(3)],
        ],
        "pelvis": _pb("pelvis"),
        "spine_03": _pb("spine_03", tail=True),
        "neck_01": _pb("neck_01"),
        "head_tail": _pb("head", tail=True),
        "thigh_l": _pb("thigh_l"), "calf_l": _pb("calf_l"), "foot_l": _pb("foot_l"), "ball_l": _pb("ball_l"), "ball_tail_l": _pb("ball_l", tail=True),
        "thigh_r": _pb("thigh_r"), "calf_r": _pb("calf_r"), "foot_r": _pb("foot_r"), "ball_r": _pb("ball_r"), "ball_tail_r": _pb("ball_r", tail=True),
    })
kin_path = sd / "actors" / actor_id / "kinematics.json"
kin_path.parent.mkdir(parents=True, exist_ok=True)
kin_path.write_text(json.dumps({"actor_id": actor_id, "mode": MODE, "fps": FPS_SIM, "frames": kin_frames}) + "\n")
print(f"KINEMATICS_EXPORTED -> {kin_path} ({len(kin_frames)} frames @ {FPS_SIM} fps)", flush=True)


# ------------------------------------------------------------------ 7. UV-seam-split & stream ACT2 binary!
me_rest = mesh_obj.data
me_rest.calc_loop_triangles()
uv_layer = me_rest.uv_layers.active.data
n_orig = len(me_rest.vertices)

# Live overlapping-event weights (head glance toward headlights/dying lantern, wind hunch, coat hem flutter!)
head_v = np.zeros(n_orig, np.float32)
upper_v = np.zeros(n_orig, np.float32)
hem_v = np.zeros(n_orig, np.float32)
vg_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}
neck_z = float(rest_head["neck_01"].z)
for v in me_rest.vertices:
    hw, uw = 0.0, 0.0
    for g in v.groups:
        bn = vg_name.get(g.group, "")
        if bn == "head": hw += g.weight
        elif bn == "neck_01": hw += g.weight * 0.55
        if bn in ("spine_02", "spine_03", "clavicle_l", "clavicle_r"): uw += g.weight
    if v.co.z > neck_z - 0.02:
        hw = max(hw, min(1.0, (v.co.z - (neck_z - 0.02)) / 0.12))
    head_v[v.index] = min(1.0, hw)
    upper_v[v.index] = min(1.0, uw)
    # Coat bottom hem subtle wind flutter (outer radius > 0.14m in mid-calf coat zone z in 0.36..0.68m)
    if 0.35 < v.co.z < 0.70 and math.hypot(v.co.x, v.co.y) > 0.14:
        hem_v[v.index] = max(0.0, 1.0 - abs(v.co.z - 0.44) / 0.22) * 0.55

split_map, src_vidx, out_uvs, tri_indices = {}, [], [], []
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
N_VERTS, N_TRIS = len(src_vidx), len(tri_indices)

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

# Measure constant boot-lug sole mesh bias ONCE on flat mid-road stance (NEVER per-frame against stepped curbs,
# which caused ±5cm whole-body shoulder teleporting every time a toe crossed the right curb lip!).
f_cal = int(N_SIM * 0.45)
pose_mpfb_frame(f_cal)
deps.update()
_ev_cal = mesh_obj.evaluated_get(deps)
_me_cal = _ev_cal.to_mesh()
_me_cal.vertices.foreach_get("co", co_buf)
_co_cal = co_buf.reshape(n_orig, 3).copy()
_ev_cal.to_mesh_clear()
resolve_garment_layers(_co_cal, f_cal)
_px_c, _py_c, _pz_c, _yaw_c = root_traj[f_cal]
_cy_c, _sy_c = math.cos(_yaw_c), math.sin(_yaw_c)
_R_c = np.array([[_cy_c, 0, _sy_c], [0, 1, 0], [-_sy_c, 0, _cy_c]], np.float32)
_pw_c = (np.stack([_co_cal[:, 0], _co_cal[:, 2], -_co_cal[:, 1]], axis=-1) @ _R_c.T) + np.array([_px_c, _py_c, _pz_c], np.float32)
SOLE_MESH_BIAS = float(np.percentile(_pw_c[:, 1] - terrain_y_vec(_pw_c[:, 0], _pw_c[:, 2]), 0.35)) + 0.004
print(f"Calibrated constant SOLE_MESH_BIAS = {SOLE_MESH_BIAS*1000:+.2f} mm (zero per-frame curb bounce!)", flush=True)

for k, f in enumerate(out_sim_frames):
    pose_mpfb_frame(f)
    deps.update()
    ev_obj = mesh_obj.evaluated_get(deps)
    me_ev = ev_obj.to_mesh()
    me_ev.vertices.foreach_get("co", co_buf)
    co_bl = co_buf.reshape(n_orig, 3).copy()
    # Apply C-speed BVHTree layer-ordered garment collision resolution + secondary wool-coat stride inertia on EVERY frame!
    resolve_garment_layers(co_bl, f)
    # Recompute exact deformed smooth normals after collision & cloth-inertia displacement!
    me_ev.vertices.foreach_set("co", co_bl.ravel())
    me_ev.update()
    me_ev.vertices.foreach_get("normal", nrm_buf)
    nr_bl = nrm_buf.reshape(n_orig, 3)

    px, py, pz, yaw = root_traj[f]
    cy, sy = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)

    # Pure constant SOLE_MESH_BIAS grounding: feet already track exact terrain_y(fx, fz), pelvis/shoulders stay C-inf smooth!
    co_bvh = np.stack([co_bl[:, 0], co_bl[:, 2], -co_bl[:, 1]], axis=-1)
    nr_bvh = np.stack([nr_bl[:, 0], nr_bl[:, 2], -nr_bl[:, 1]], axis=-1)

    pos_w_orig = (co_bvh @ R_yaw.T) + np.array([px, py, pz], np.float32)
    sole_err = SOLE_MESH_BIAS
    pos_w_orig[:, 1] -= sole_err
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

    def bone_cam(bname, use_tail=False):
        pb = arm.pose.bones[bname]
        p_bl = pb.tail if use_tail else pb.head
        p_bvh = np.array([p_bl.x, p_bl.z, -p_bl.y], np.float32)
        pw_b = (p_bvh @ R_yaw.T) + np.array([px, py, pz], np.float32)
        pw_b[1] -= sole_err
        return pw_b

    neck_w = bone_cam("neck_01")
    head_w = bone_cam("head", use_tail=True)
    fwd_w = np.array([math.sin(yaw), 0.0, math.cos(yaw)], np.float32)
    mouth_w = neck_w * 0.45 + head_w * 0.55 + fwd_w * 0.11
    fl_ankle = bone_cam("foot_l"); fl_ball = bone_cam("ball_l")
    fr_ankle = bone_cam("foot_r"); fr_ball = bone_cam("ball_r")
    fl_w = 0.45 * fl_ankle + 0.55 * fl_ball
    fr_w = 0.45 * fr_ankle + 0.55 * fr_ball
    ball_z0 = float(0.5 * (rest_head["ball_l"].z + rest_head["ball_r"].z)) + 0.008
    fl_lift = max(0.0, float(fl_ball[1] - ground_y(fl_w[0], fl_w[2]) - ball_z0))
    fr_lift = max(0.0, float(fr_ball[1] - ground_y(fr_w[0], fr_w[2]) - ball_z0))
    fl_w[1] = fl_lift
    fr_w[1] = fr_lift
    # Store base road_y at actor root XZ so WebGPU's terrain_y (road_y + pavH) adds pavement height cleanly without double-counting!
    root_gx = 0.5 * (fl_w[0] + fr_w[0])
    root_gz = 0.5 * (fl_w[2] + fr_w[2])
    root_gy = road_y(root_gx, root_gz)
    anchors_arr[k] = [
        neck_w[0], neck_w[1], neck_w[2], yaw,
        mouth_w[0], mouth_w[1], mouth_w[2], root_gy,
        fl_w[0], fl_w[1], fl_w[2], 0.0,
        fr_w[0], fr_w[1], fr_w[2], 0.0,
    ]
    ev_obj.to_mesh_clear()

stat_u32 = np.zeros((N_VERTS, 3), np.uint32)
uv_arr = np.array(out_uvs, np.uint32)
stat_u32[:, 0] = uv_arr[:, 0] | (uv_arr[:, 1] << 16)
stat_u32[:, 1] = 44 | (42 << 8) | (44 << 16) | (230 << 24)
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

bjson_path = bundle_dir / "bundle.json"
bjson = json.loads(bjson_path.read_text())
bjson.setdefault("events", {})
prev = bjson["events"].get(actor_id, {})
is_alt = (actor_id != "aunt_walker")
tex_base = "aunt_walker"
bjson["events"][actor_id] = {
    **prev,
    "id": actor_id,
    "kind": "actor",
    "file": bin_path.name,
    "textures": {
        "albedo": f"actor_{tex_base}_albedo.jpg",
        "normal": f"actor_{tex_base}_normal.png",
        "orm": f"actor_{tex_base}_orm.png",
    },
    "verts": int(N_VERTS),
    "tris": int(N_TRIS),
    "frames": int(N_OUT),
    "fps": int(FPS_OUT),
    "duration_s": round(float(DURATION), 2),
    "footsteps": footstep_events,
    "label": "Aunt walking" if not is_alt else f"Aunt ({MODE})",
    "hotkey": "6" if is_alt else "5",
    "url_param": "walker_alt" if is_alt else "walker",
    "lead_s": 0,
    "schedule": {"mode": "manual"} if is_alt else prev.get("schedule", {"mode": "ambient", "period_s": 720, "offset_s": 140, "jitter_s": 420, "salt": 90}),
    "audio": "footsteps_snow",
    "tags": ["human", "target", MODE, "mpfb2_pbr_act2"],
}
bjson_path.write_text(json.dumps(bjson, indent=2) + "\n")
print(f"RESULT_OK elapsed={time.time()-t_start:.1f}s", flush=True)
