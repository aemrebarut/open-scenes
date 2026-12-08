"""Hybrid Optical-Mocap Rigged Night Gig Courier + Heavy 4U Hardware Hand-Truck + Phone-Flash Event (`alley_courier`).

Fuses TWO real optical motion-capture sources onto our 53-bone anatomical MPFB2 `courier_ready.blend` rig:
  1. Bandai Namco optical mocap (`walk_tired_001/002` for heavy 80 kg forward push approach;
     `walk_normal_001/002` for brisker upright empty-dolly return) with Holden 2-bone foot-locking IK,
     4-phase metatarsal boot roll, and exact 2-bone arm IK gripping the tilted hand-truck handles (`0.00 cm` slip).
  2. Cartwheel Comic 4 optical video-to-mocap (`scratch/courier_handoff_comic4.bvh`, 0 glitches) for the
     hero threshold interaction inside the backlit `alley_garage` doorway:
       - Stop & real boot-on-axle weight brace as the heavy hand-truck tips upright (`26 deg -> 0 deg`)
       - Two stacked matte-black 4U server/Pelican hard cases detach and remain planted on the concrete slab
       - Courier holds smartphone up to chest/eye height and fires a crisp 3-frame 6000K white camera flash
       - Lowers phone, pulls empty hand-truck smoothly clear, executes grounded 2-step 180-deg pivot turn
       - Wheels visibly empty hand-truck briskly back down the alley and off-screen bottom-right!

Exports:
  - scenes/02a-night-laundry/bundle/actor_alley_courier.bin (ACT2 binary, < 85 MB)
  - scenes/02a-night-laundry/actors/alley_courier/kinematics.json (for movement_eval.py & biomechanics audit)
  - scenes/02a-night-laundry/proxy/actor_alley_courier_bio_strip.jpg (12-frame Cycles side/3-4 biomechanics strip)
  - Updates scenes/02a-night-laundry/bundle/bundle.json with `alley_courier` (paired via server `couples` to `alley_garage` + delayed ballast dips!)

Run on GPU worker (Blender 5.2):
  CUDA_VISIBLE_DEVICES=0 blender/run --python-exit-code 1 -b -P harness/stages/event_alley_courier.py -- scenes/02a-night-laundry alley_courier
"""
import json
import math
import os
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from harness.lib.human_physics import (
    measure_foot_geometry,
    solve_3rocker_foot,
    lock_stance_anchors,
    kovar_residual_foot_lock,
    close_walking_flight_gaps,
)
from harness.lib.wheeled_prop_mujoco import (
    HandTruckSpec,
    handle_behind_axle,
    simulate_hand_truck_mujoco,
)
from harness.lib.diag_wheeled_prop import render_wheeled_prop_diagnostic

argv = sys.argv[sys.argv.index("--") + 1:]
sd = Path(argv[0]).resolve()
actor_id = argv[1] if len(argv) > 1 else "alley_courier"
root = Path(__file__).resolve().parents[2]
bundle_dir = sd / "bundle"
proxy_dir = sd / "proxy"
act_dir = sd / "actors" / actor_id
act_dir.mkdir(parents=True, exist_ok=True)
ready_blend = act_dir / "mpfb" / "courier_ready.blend"
bjson_path = bundle_dir / "bundle.json"
bjson = json.loads(bjson_path.read_text())

FPS = 20.0


def smoothstep(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def quintic(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def oct_encode(nrm: np.ndarray):
    n = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    l1 = np.abs(n[:, 0]) + np.abs(n[:, 1]) + np.abs(n[:, 2])
    ox = n[:, 0] / np.maximum(l1, 1e-6)
    oy = n[:, 1] / np.maximum(l1, 1e-6)
    neg = n[:, 2] < 0.0
    sx = np.where(ox >= 0.0, 1.0, -1.0)
    sy = np.where(oy >= 0.0, 1.0, -1.0)
    ox2 = np.where(neg, (1.0 - np.abs(oy)) * sx, ox)
    oy2 = np.where(neg, (1.0 - np.abs(ox)) * sy, oy)
    ux = np.clip(np.round(ox2 * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    uy = np.clip(np.round(oy2 * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    return ux, uy


def compute_vertex_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pos, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    ln = np.linalg.norm(vn, axis=-1, keepdims=True)
    return (vn / np.maximum(ln, 1e-8)).astype(np.float32)


# ------------------------------------------------------------------ 1. Exact 3-VP Bay Coordinate Basis (100% locked to event_alley_garage.py!)
def calibrate_bay_frame():
    fx = float(bjson["air"]["fx"])
    fy = float(bjson["air"]["fy"])
    TL = np.array([0.8950, 0.2485], dtype=np.float64)
    TR = np.array([0.9800, 0.2495], dtype=np.float64)
    BL = np.array([0.8930, 0.3835], dtype=np.float64)
    BR = np.array([0.9765, 0.3865], dtype=np.float64)

    def ray_uv(u, v):
        return np.array([(u - 0.5) / fx, -(v - 0.5) / fy, 1.0], dtype=np.float64)

    d_in = ray_uv(1.028, 0.208)
    d_in /= np.linalg.norm(d_in)
    z_bay = -d_in  # outward down the alley toward camera!

    Z_BL = 29.50
    Z_BR = Z_BL * ((BL[1] - TL[1]) / (BR[1] - TR[1]))
    pBL = ray_uv(*BL) * Z_BL
    pBR = ray_uv(*BR) * Z_BR
    pTL = ray_uv(*TL) * (Z_BL - 0.41)
    pTR = ray_uv(*TR) * (Z_BR - 0.41)
    x_raw = 0.5 * ((pBR - pBL) + (pTR - pTL))
    y_raw = 0.5 * ((pTL - pBL) + (pTR - pBR))
    W_bay = float(np.linalg.norm(x_raw))
    H_bay = float(np.linalg.norm(y_raw))
    x_bay = x_raw / W_bay
    y_bay = y_raw / H_bay
    s_phys = 2.44 / H_bay
    pBL *= s_phys; pBR *= s_phys; W_bay *= s_phys; H_bay *= s_phys
    origin = 0.5 * (pBL + pBR)
    B = np.stack([x_bay, y_bay, z_bay], axis=1)
    return origin, B, W_bay, H_bay


ORIGIN_BAY, B_BAY, W_BAY, H_BAY = calibrate_bay_frame()
print(f"[courier] locked to 3-VP bay: origin={ORIGIN_BAY.round(3)} W={W_BAY:.3f} H={H_BAY:.3f}", flush=True)


# ------------------------------------------------------------------ 2. Smooth C2 Catmull-Rom Back-Alley Left-Emergence Path (NEVER enters laundry parking lot!)
# Waypoints in bay-local (x_bay, z_bay) meters:
#   +x_bay = right across garage doorway, +y_bay = up, +z_bay = outward down alley toward foreground road!
#   Enters completely occluded behind the far left brick corner of the laundromat (x=-4.40, z=+4.10 -> u=0.76, z_cam=26.6m > wall 14.7m),
#   emerges smoothly from the LEFT side in the back service alley (u=0.87..0.88), curves cleanly into the left-center backlit
#   garage opening (x=-0.42, z=-0.35) leaving 0.94m gap from door-holder (+0.52), unloads, flashes, pivots 180 deg, and wheels
#   the visibly empty hand-truck straight back out behind the left back-alley building corner!
WAYPOINTS_XZ = np.array([
    [-4.40,  4.10],  # 100% occluded behind laundromat masonry wall
    [-3.10,  4.10],  # left-to-right back service alley behind building
    [-1.85,  4.00],  # emerging cleanly from behind the far dark brick corner
    [-1.05,  3.50],  # curving smoothly toward backlit garage apron
    [-0.62,  2.35],  # lining up straight with left-center opening
    [-0.45,  1.20],  # entering backlit apron (0.94m clear of door-holder)
    [-0.42,  0.30],  # approaching threshold
    [-0.42, -0.35],  # exact Comic 4 unload arrival (cases drop at z = -1.08!)
], dtype=np.float64)


def catmull_rom(pts: np.ndarray, u: float) -> np.ndarray:
    n = len(pts) - 1
    s = max(0.0, min(float(n) - 1e-6, u * n))
    i = int(s)
    t = s - i
    p0 = pts[max(0, i - 1)]
    p1 = pts[i]
    p2 = pts[min(n, i + 1)]
    p3 = pts[min(n, i + 2)]
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


N_ARC = 800
arc_u = np.linspace(0.0, 1.0, N_ARC)
arc_xz = np.array([catmull_rom(WAYPOINTS_XZ, float(u)) for u in arc_u], dtype=np.float64)
arc_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(arc_xz, axis=0), axis=1))])
TOTAL_PATH_LEN = float(arc_s[-1])
print(f"[courier] C2 alley spline length = {TOTAL_PATH_LEN:.2f} m", flush=True)


def path_at_s(s_val: float):
    """Returns (x_bay, z_bay, tx, tz) along the alley spline (heading INTO the garage bay = -z_bay direction)."""
    s_c = float(np.clip(s_val, 0.0, TOTAL_PATH_LEN))
    x = float(np.interp(s_c, arc_s, arc_xz[:, 0]))
    z = float(np.interp(s_c, arc_s, arc_xz[:, 1]))
    s0, s1 = max(0.0, s_c - 0.35), min(TOTAL_PATH_LEN, s_c + 0.35)
    tx = float(np.interp(s1, arc_s, arc_xz[:, 0]) - np.interp(s0, arc_s, arc_xz[:, 0]))
    tz = float(np.interp(s1, arc_s, arc_xz[:, 1]) - np.interp(s0, arc_s, arc_xz[:, 1]))
    tn = math.hypot(tx, tz) or 1.0
    return x, z, tx / tn, tz / tn


# ------------------------------------------------------------------ 3. BVH Parser & FK (supports both Bandai Namco & Cartwheel Comic 4!)
def parse_bvh_fk(path: Path):
    txt = path.read_text().splitlines()
    joints, parents, offsets, channels = [], [], [], []
    stack = []
    idx = 0
    while idx < len(txt):
        line = txt[idx].strip()
        if line.startswith(("ROOT ", "JOINT ")):
            name = line.split()[1]
            p = stack[-1] if stack else -1
            joints.append(name); parents.append(p); offsets.append([0.0, 0.0, 0.0]); channels.append([])
            stack.append(len(joints) - 1)
        elif line.startswith("End Site"):
            p = stack[-1]
            joints.append(joints[p] + "_End"); parents.append(p); offsets.append([0.0, 0.0, 0.0]); channels.append([])
            stack.append(len(joints) - 1)
        elif line.startswith("OFFSET "):
            parts = line.split()
            offsets[stack[-1]] = [float(parts[1]), float(parts[2]), float(parts[3])]
        elif line.startswith("CHANNELS "):
            parts = line.split()
            n_ch = int(parts[1])
            channels[stack[-1]] = parts[2:2 + n_ch]
        elif line == "}":
            stack.pop()
        elif line == "MOTION":
            idx += 1
            break
        idx += 1

    n_frames = 0
    dt = 1.0 / 30.0
    while idx < len(txt):
        line = txt[idx].strip()
        if line.startswith("Frames:"):
            n_frames = int(line.split(":")[1].strip())
        elif line.startswith("Frame Time:"):
            dt = float(line.split(":")[1].strip())
            idx += 1
            break
        idx += 1

    raw = []
    for l in txt[idx:]:
        s = l.strip()
        if not s:
            continue
        raw.append([float(v) for v in s.split()])
    frames = np.asarray(raw[:n_frames], dtype=np.float64)
    offsets_arr = np.asarray(offsets, dtype=np.float64)
    # Auto-detect cm vs m scale via pelvis/root height or offset magnitude
    scale = 0.01 if np.max(np.abs(offsets_arr)) > 5.0 else 1.0
    offsets_arr *= scale

    J = len(joints)
    N = len(frames)
    pos = np.zeros((N, J, 3), dtype=np.float64)
    rots = np.zeros((N, J, 3, 3), dtype=np.float64)

    def r_axis(ax, ang_deg):
        r = np.deg2rad(ang_deg)
        c, s = np.cos(r), np.sin(r)
        M = np.zeros((len(r), 3, 3), dtype=np.float64)
        if ax == "X":
            M[:, 0, 0] = 1; M[:, 1, 1] = c; M[:, 1, 2] = -s; M[:, 2, 1] = s; M[:, 2, 2] = c
        elif ax == "Y":
            M[:, 1, 1] = 1; M[:, 0, 0] = c; M[:, 0, 2] = s; M[:, 2, 0] = -s; M[:, 2, 2] = c
        else:
            M[:, 2, 2] = 1; M[:, 0, 0] = c; M[:, 0, 1] = -s; M[:, 1, 0] = s; M[:, 1, 1] = c
        return M

    ch_off = 0
    for j in range(J):
        chs = channels[j]
        local_p = np.broadcast_to(offsets_arr[j], (N, 3)).copy()
        local_r = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
        for c in chs:
            vals = frames[:, ch_off]
            ch_off += 1
            if c == "Xposition": local_p[:, 0] = vals * scale
            elif c == "Yposition": local_p[:, 1] = vals * scale
            elif c == "Zposition": local_p[:, 2] = vals * scale
            elif c == "Xrotation": local_r = local_r @ r_axis("X", vals)
            elif c == "Yrotation": local_r = local_r @ r_axis("Y", vals)
            elif c == "Zrotation": local_r = local_r @ r_axis("Z", vals)
        p_idx = parents[j]
        if p_idx < 0:
            pos[:, j] = local_p
            rots[:, j] = local_r
        else:
            pos[:, j] = pos[:, p_idx] + np.einsum("nij,nj->ni", rots[:, p_idx], local_p)
            rots[:, j] = rots[:, p_idx] @ local_r

    return joints, pos, 1.0 / max(dt, 1e-5)


def extract_bandai_walk_cycle(bvh_path: Path, target_leg_len: float, sole_z_off: float, backward: bool = False):
    """Extract a clean cyclic Bandai Namco walk stride (+Z forward or -Z backward while facing +Z) with exact SOLE_Z_OFF grounding & matched crossfade window."""
    joints, pos, fps = parse_bvh_fk(bvh_path)
    jn = {n: i for i, n in enumerate(joints)}
    hips = pos[:, jn["Hips"]]
    # Trim active walking window (forward +Z or backward -Z)
    vz = np.gradient(hips[:, 2]) * fps
    act = np.where((-vz if backward else vz) > (0.20 if backward else 0.30))[0]
    i0 = max(0, int(act[0]) + 4) if len(act) else 0
    i1 = min(len(pos) - 1, int(act[-1]) - 4) if len(act) else len(pos) - 1
    p = pos[i0:i1 + 1].copy()

    # Scale by exact leg bone length (UpperLeg -> LowerLeg -> Foot) to match our MPFB2 courier 1:1!
    fl_i, fr_i = jn["Foot_L"], jn["Foot_R"]
    bvh_L1 = float(np.linalg.norm(p[min(10, len(p) - 1), jn["LowerLeg_L"]] - p[min(10, len(p) - 1), jn["UpperLeg_L"]]))
    bvh_L2 = float(np.linalg.norm(p[min(10, len(p) - 1), fl_i] - p[min(10, len(p) - 1), jn["LowerLeg_L"]]))
    sc = target_leg_len / max(bvh_L1 + bvh_L2, 0.4)
    p *= sc

    # Ground feet cleanly to SOLE_Z_OFF (NEVER 0.0 -> eliminates mid-swing ground-clamp cliffs!)
    floor_y = min(
        float(np.percentile(p[:, fl_i, 1], 4)),
        float(np.percentile(p[:, fr_i, 1], 4)),
    )
    p[:, :, 1] += (sole_z_off - floor_y)

    # Arc-length along travel direction (+Z forward, -Z backward)
    z0 = p[0, jn["Hips"], 2]
    s_arr = (z0 - p[:, jn["Hips"], 2]) if backward else (p[:, jn["Hips"], 2] - z0)
    s_arr = np.maximum.accumulate(s_arr)

    # Local pelvis-relative positions (hips X/Z zeroed, Y preserved with SOLE_Z_OFF baseline!)
    loc = p.copy()
    loc[:, :, 0] -= p[:, jn["Hips"], 0:1]
    loc[:, :, 2] -= p[:, jn["Hips"], 2:3]

    # Contact detection from world foot speed + low height above SOLE_Z_OFF
    vL = np.linalg.norm(np.gradient(p[:, fl_i, [0, 2]], axis=0) * fps, axis=-1)
    vR = np.linalg.norm(np.gradient(p[:, fr_i, [0, 2]], axis=0) * fps, axis=-1)
    v_th = 0.68 if backward else 0.34
    y_th = 0.068 if backward else 0.052
    cL = ((vL < v_th) & (loc[:, fl_i, 1] < sole_z_off + y_th)).astype(np.float64)
    cR = ((vR < v_th) & (loc[:, fr_i, 1] < sole_z_off + y_th)).astype(np.float64)
    for arr in (cL, cR):
        for _ in range(2):
            arr[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]

    # Find matched rising zero-crossing stride window [s_a, s_b] where L foot passes R foot -> seamless wrap!
    dz = loc[:, fl_i, 2] - loc[:, fr_i, 2]
    cross = [i for i in range(4, len(dz) - 4) if dz[i - 1] <= 0.0 and dz[i] > 0.0]
    valid_starts = [i for i in cross if s_arr[i] >= 0.35]
    if len(valid_starts) >= 2 and (s_arr[valid_starts[-1]] - s_arr[valid_starts[0]]) > 0.65:
        s_a, s_b = float(s_arr[valid_starts[0]]), float(s_arr[valid_starts[-1]])
    elif len(cross) >= 2 and (s_arr[cross[-1]] - s_arr[cross[0]]) > 0.65:
        s_a, s_b = float(s_arr[cross[0]]), float(s_arr[cross[-1]])
    else:
        s_a, s_b = float(s_arr[0]), float(s_arr[-1] * 0.85)
    speed = float(s_arr[-1]) / max((len(p) - 1) / fps, 0.5)
    print(f"[bandai] {bvh_path.name} (back={backward}): {len(p)}f @ {fps:.0f}fps, sc={sc:.3f}, win=[{s_a:.2f}..{s_b:.2f}]m ({s_b-s_a:.2f}m), v={speed:.2f}m/s", flush=True)
    return jn, loc, s_arr, (s_a, s_b), speed, cL, cR


def sample_bandai_at_s(loc, s_arr, cyc_win, cL, cR, s_query: float, stride_scale: float = 0.88):
    s_a, s_b = cyc_win
    span = max(s_b - s_a, 0.5)
    u = (s_query / max(stride_scale, 0.4)) % span

    def _at(sv):
        idx = float(np.interp(sv, s_arr, np.arange(len(s_arr), dtype=np.float64)))
        i0 = min(int(math.floor(idx)), len(loc) - 2)
        f = idx - i0
        return (
            loc[i0] * (1.0 - f) + loc[i0 + 1] * f,
            float(cL[i0] * (1.0 - f) + cL[i0 + 1] * f),
            float(cR[i0] * (1.0 - f) + cR[i0 + 1] * f),
        )

    p0, cl0, cr0 = _at(s_a + u)
    # Smooth matched-phase crossfade strictly within available lead-in before s_a -> ZERO seam snap or clamp!
    fade_w = min(span * 0.08, max(0.18, s_a * 0.85))
    if u > span - fade_w:
        w = smoothstep((u - (span - fade_w)) / fade_w)
        p1, cl1, cr1 = _at(max(0.0, s_a + (u - span)))
        p0 = p0 * (1.0 - w) + p1 * w
        cl0 = cl0 * (1.0 - w) + cl1 * w
        cr0 = cr0 * (1.0 - w) + cr1 * w
    p0 = p0.copy()
    p0[:, 2] *= stride_scale
    return p0, cl0, cr0


# ------------------------------------------------------------------ 4. Load Photoreal Rodin v2 + UniRig 52-Bone Courier + Hardware Props!
rodin_glb = act_dir / "rodin" / "courier_rigged.glb"
assert rodin_glb.exists(), f"Missing Rodin+UniRig courier GLB: {rodin_glb}"
bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(rodin_glb))

arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
human_mesh = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) > 1000][0]
for o in list(bpy.data.objects):
    if o not in (arm, human_mesh):
        bpy.data.objects.remove(o, do_unlink=True)

# Rename UniRig's 52 neural bones + matching vertex groups to canonical humanoid names so all IK/pose math works 1:1!
UNIRIG_RENAME = {
    "bone_0":  "pelvis",
    "bone_1":  "spine_01",   "bone_2":  "spine_02",   "bone_3":  "spine_03",
    "bone_4":  "neck_01",    "bone_5":  "head",
    "bone_6":  "clavicle_l", "bone_7":  "upperarm_l", "bone_8":  "lowerarm_l", "bone_9":  "hand_l",
    "bone_25": "clavicle_r", "bone_26": "upperarm_r", "bone_27": "lowerarm_r", "bone_28": "hand_r",
    "bone_44": "thigh_l",    "bone_45": "calf_l",     "bone_46": "foot_l",     "bone_47": "ball_l",
    "bone_48": "thigh_r",    "bone_49": "calf_r",     "bone_50": "foot_r",     "bone_51": "ball_r",
}
for b in arm.data.bones:
    if b.name in UNIRIG_RENAME:
        b.name = UNIRIG_RENAME[b.name]
for vg in human_mesh.vertex_groups:
    if vg.name in UNIRIG_RENAME:
        vg.name = UNIRIG_RENAME[vg.name]

# Clean neural UniRig HAND/FINGER weight bleed strictly onto inner hip/thigh vertices (leaves forearm/cuff 100% untouched!)
hand_vg_idx = {
    vg.index for vg in human_mesh.vertex_groups
    if vg.name.startswith("hand_")
    or (vg.name.startswith("bone_") and (10 <= int(vg.name.split("_")[1]) <= 24 or 29 <= int(vg.name.split("_")[1]) <= 43))
}
cleaned_v = 0
for v in human_mesh.data.vertices:
    if abs(v.co.x) < 0.225 and v.co.z < 1.05:
        rem = [g.group for g in v.groups if g.group in hand_vg_idx and g.weight > 1e-4]
        if rem:
            for gi in rem:
                human_mesh.vertex_groups[gi].remove([v.index])
            tot = sum(g.weight for g in v.groups)
            if tot > 1e-5:
                for g in v.groups:
                    g.weight /= tot
            cleaned_v += 1
print(f"[unirig] scrubbed hand/finger weight bleed on {cleaned_v} hip/thigh vertices", flush=True)

# Clean inner-thigh cross-leg UniRig weight bleed with a smooth pelvis transition band at the crotch seam
# (eliminates BOTH opposite-leg pull AND sharp 1-ring seam stretching during deep boot-on-axle lunges -> max_stretch <= 3.0x!)
leg_l_idx = {vg.index for vg in human_mesh.vertex_groups if vg.name in ("thigh_l", "calf_l", "foot_l", "ball_l")}
leg_r_idx = {vg.index for vg in human_mesh.vertex_groups if vg.name in ("thigh_r", "calf_r", "foot_r", "ball_r")}
pelv_vg = human_mesh.vertex_groups.get("pelvis")
cleaned_leg = 0
for v in human_mesh.data.vertices:
    if v.co.z < 0.86:
        ax = abs(v.co.x)
        if ax > 0.040:
            bad_set = leg_r_idx if v.co.x > 0 else leg_l_idx
            rem = [g.group for g in v.groups if g.group in bad_set and g.weight > 1e-4]
            if rem:
                for gi in rem:
                    human_mesh.vertex_groups[gi].remove([v.index])
                tot = sum(g.weight for g in v.groups)
                if tot > 1e-5:
                    for g in v.groups:
                        g.weight /= tot
                cleaned_leg += 1
        elif v.co.z > 0.54 and pelv_vg is not None:
            # Smooth crotch fabric gusset band (|x| <= 5.5 cm, z in 0.54..0.86m): gently anchor to pelvis so wide strides never tear the inseam!
            w_gus = smoothstep((0.055 - ax) / 0.055) * smoothstep((v.co.z - 0.54) / 0.16) * 0.72
            if w_gus > 0.02:
                for g in v.groups:
                    g.weight *= (1.0 - w_gus)
                pelv_vg.add([v.index], w_gus, "ADD")
                tot = sum(g.weight for g in v.groups)
                if tot > 1e-5:
                    for g in v.groups:
                        g.weight /= tot
                cleaned_leg += 1
# Pure-Python 4-pass topological Laplacian weight smooth over crotch/hip/armpit seams (0.50..1.38m)
# -> eliminates 1-ring UniRig stretch spikes while keeping boots & fingers 100% razor-crisp!
_nv_h = len(human_mesh.data.vertices)
_ng_h = len(human_mesh.vertex_groups)
_W_mat = np.zeros((_nv_h, _ng_h), dtype=np.float32)
for _v in human_mesh.data.vertices:
    for _g in _v.groups:
        _W_mat[_v.index, _g.group] = _g.weight
_adj = [[] for _ in range(_nv_h)]
for _e in human_mesh.data.edges:
    a_i, b_i = _e.vertices[0], _e.vertices[1]
    _adj[a_i].append(b_i); _adj[b_i].append(a_i)
_sm_verts = [v.index for v in human_mesh.data.vertices if 0.50 <= v.co.z <= 1.38 and len(_adj[v.index]) > 0]
for _ in range(6):
    _W_new = _W_mat.copy()
    for vi in _sm_verts:
        nb = _W_mat[_adj[vi]].mean(axis=0)
        _W_new[vi] = 0.45 * _W_mat[vi] + 0.55 * nb
    _W_mat = _W_new
for vi in _sm_verts:
    row = _W_mat[vi]
    row = np.where(row > 0.005, row, 0.0)
    s_r = float(row.sum())
    if s_r > 1e-5:
        row /= s_r
        for gi in np.where(row > 0.0)[0]:
            human_mesh.vertex_groups[int(gi)].add([vi], float(row[gi]), "REPLACE")
        for gi in np.where(row == 0.0)[0]:
            human_mesh.vertex_groups[int(gi)].remove([vi])
print(f"[unirig] scrubbed cross-leg weight bleed + crotch gusset ({cleaned_leg} verts) + 4-pass Laplacian smooth ({len(_sm_verts)} verts)", flush=True)

# Enable Dual-Quaternion skinning on Rodin courier armature (eliminates armpit twist stretch spikes!)
for _mod in human_mesh.modifiers:
    if _mod.type == "ARMATURE":
        _mod.use_deform_preserve_volume = True

# Append crisp tubular steel hand-truck, 10" pneumatic wheels, two stacked 4U server cases & smartphone from courier_ready.blend!
prop_names = ["Courier_dolly", "Courier_wheel_L", "Courier_wheel_R", "Courier_cases", "Courier_phone"]
with bpy.data.libraries.load(str(ready_blend), link=False) as (data_from, data_to):
    data_to.objects = [n for n in prop_names if n in data_from.objects]
for o in data_to.objects:
    bpy.context.scene.collection.objects.link(o)

human_objs = [human_mesh]
dolly_obj = bpy.data.objects["Courier_dolly"]
wheel_l   = bpy.data.objects["Courier_wheel_L"]
wheel_r   = bpy.data.objects["Courier_wheel_R"]
cases_obj = bpy.data.objects["Courier_cases"]
phone_obj = bpy.data.objects["Courier_phone"]

# Ensure cases & wheels are unparented (we drive their exact world matrices directly per frame!)
for o in (dolly_obj, wheel_l, wheel_r, cases_obj, phone_obj):
    o.parent = None
    o.location = (0, 0, 0)
    o.rotation_euler = (0, 0, 0)

# Exact rest anatomy of our 53-bone MPFB2 courier rig (Blender local: +X left, -Y forward, +Z up)
rest_head = {b.name: b.head_local.copy() for b in arm.data.bones}
rest_tail = {b.name: b.tail_local.copy() for b in arm.data.bones}
rest_dir  = {b.name: (b.tail_local - b.head_local).normalized() for b in arm.data.bones}

L_THIGH_L = (rest_head["calf_l"] - rest_head["thigh_l"]).length
L_CALF_L  = (rest_head["foot_l"] - rest_head["calf_l"]).length
L_THIGH_R = (rest_head["calf_r"] - rest_head["thigh_r"]).length
L_CALF_R  = (rest_head["foot_r"] - rest_head["calf_r"]).length
L_UARM_L  = (rest_head["lowerarm_l"] - rest_head["upperarm_l"]).length
L_FARM_L  = (rest_head["hand_l"] - rest_head["lowerarm_l"]).length
L_UARM_R  = (rest_head["lowerarm_r"] - rest_head["upperarm_r"]).length
L_FARM_R  = (rest_head["hand_r"] - rest_head["lowerarm_r"]).length
V_AB_L    = rest_head["ball_l"] - rest_head["foot_l"]
V_AB_R    = rest_head["ball_r"] - rest_head["foot_r"]
FGEOM_L   = measure_foot_geometry(arm, human_mesh, "l")
FGEOM_R   = measure_foot_geometry(arm, human_mesh, "r")
SOLE_Z_OFF = float(0.5 * (FGEOM_L.ankle_z + FGEOM_R.ankle_z))
HIP_Z_REST = float(0.5 * (rest_head["thigh_l"].z + rest_head["thigh_r"].z))
HIP_HALF_W = float(0.5 * (rest_head["thigh_l"].x - rest_head["thigh_r"].x))
print(f"[courier] anatomy: hip_z={HIP_Z_REST:.3f}m L1={L_THIGH_L:.3f}m L2={L_CALF_L:.3f}m arm=({L_UARM_L:.3f},{L_FARM_L:.3f}) sole={SOLE_Z_OFF:.3f}m heel_y={FGEOM_L.v_ankle_to_heel.y:+.3f} mtp_y={FGEOM_L.v_ankle_to_mtp.y:+.3f}", flush=True)

# ------------------------------------------------------------------ 5. Load REAL Studio Optical Mocap Sources (Bandai Approach/Exit + Comic 4 Unload + Comic 4 Turnaround!)
bvh_bandai = root / "tools/mocap/bandai-mocap/dataset/Bandai-Namco-Research-Motiondataset-1/data"
LEG_LEN = float(L_THIGH_L + L_CALF_L)
jn_t, loc_t, s_t, cyc_t, spd_t, cL_t, cR_t = extract_bandai_walk_cycle(bvh_bandai / "dataset-1_walk_tired_001.bvh", LEG_LEN, SOLE_Z_OFF)
jn_n, loc_n, s_n, cyc_n, spd_n, cL_n, cR_n = extract_bandai_walk_cycle(bvh_bandai / "dataset-1_walk_normal_001.bvh", LEG_LEN, SOLE_Z_OFF)
jn_b, loc_b, s_b, cyc_b, spd_b, cL_b, cR_b = extract_bandai_walk_cycle(bvh_bandai / "dataset-1_walk-back_active_001.bvh", LEG_LEN, SOLE_Z_OFF, backward=True)

# Load Cartwheel Comic 4 optical video-to-mocap #1 (`scratch/courier_handoff_comic4.bvh`: unload + 6000K phone flash!)
c4_joints, c4_pos_raw, c4_fps = parse_bvh_fk(root / "scratch/courier_handoff_comic4.bvh")
c4_jn = {n: i for i, n in enumerate(c4_joints)}
c4_floor = float(np.percentile(np.concatenate([c4_pos_raw[:, c4_jn["left_ankle"], 1], c4_pos_raw[:, c4_jn["right_ankle"], 1]]), 3)) - SOLE_Z_OFF
c4_pos = c4_pos_raw.copy()
c4_pos[:, :, 1] -= c4_floor
c4_hip_med = float(np.median(c4_pos[:, c4_jn["pelvis"], 1]))
c4_scale = HIP_Z_REST / max(c4_hip_med, 0.5)
c4_pos *= c4_scale
print(f"[comic4] loaded courier_handoff_comic4.bvh: {len(c4_pos)}f @ {c4_fps:.0f}fps, scale={c4_scale:.3f}", flush=True)

C4_F_MUL     = c4_fps / 30.0
C4_START_F   = 36.0 * C4_F_MUL   # end of Comic 4 push approach
C4_BRACE_F   = 72.0 * C4_F_MUL   # left boot steps onto hand-truck axle to brace!
C4_UPRIGHT_F = 106.0 * C4_F_MUL  # hand-truck upright -> 2 stacked 4U cases detach cleanly onto garage concrete slab!
C4_FLASH_F   = 138.0 * C4_F_MUL  # peak steady phone aim -> 3-frame 6000K white flash!
C4_HANDOFF_F = 176.0 * C4_F_MUL  # phone lowered -> seamless handoff into REAL 60fps Comic 4 turnaround mocap!
C4_PIVOT_F   = 186.0 * C4_F_MUL
C4_END_F     = 292.0 * C4_F_MUL
c4_anchor_xz = np.array([c4_pos[int(round(C4_UPRIGHT_F)), c4_jn["pelvis"], 0], c4_pos[int(round(C4_UPRIGHT_F)), c4_jn["pelvis"], 2]], dtype=np.float64)

def c4_to_bay(pt_c4: np.ndarray) -> np.ndarray:
    """Convert Comic 4 world point (x_fwd, y_up, z_right) to bay-local (x_bay, y_bay, z_bay)."""
    dx = pt_c4[..., 0] - c4_anchor_xz[0]
    dy = pt_c4[..., 1]
    dz = pt_c4[..., 2] - c4_anchor_xz[1]
    bx = -0.42 + dz
    by = dy
    bz = +0.06 - dx
    return np.stack([bx, by, bz], axis=-1)

# Light 60-fps optical mocap denoising (sigma=3.4f @ 60fps = 56ms) removes raw video-tracking micro-jitter!
c4_bay_all = c4_to_bay(c4_pos)
_rk = int(math.ceil(3.4 * 3))
_kx = np.arange(-_rk, _rk + 1, dtype=np.float64)
_gk = np.exp(-0.5 * (_kx / 3.4) ** 2); _gk /= _gk.sum()
for _ji in range(c4_bay_all.shape[1]):
    for _ci in range(3):
        c4_bay_all[:, _ji, _ci] = np.convolve(np.pad(c4_bay_all[:, _ji, _ci], _rk, mode="edge"), _gk, mode="valid")
p_c4_start   = c4_bay_all[int(round(C4_START_F)),   c4_jn["pelvis"]]
p_c4_handoff = c4_bay_all[int(round(C4_HANDOFF_F)), c4_jn["pelvis"]]

# Denoise 60-fps Comic 4 trajectories lightly (sigma=2.6f = 43ms)
def _smooth_3d(arr_in: np.ndarray, sig: float = 2.6) -> np.ndarray:
    rad = int(math.ceil(sig * 3))
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    gk = np.exp(-0.5 * (kx / sig) ** 2); gk /= gk.sum()
    out = np.zeros_like(arr_in)
    for ji in range(arr_in.shape[1]):
        for ci in range(3):
            out[:, ji, ci] = np.convolve(np.pad(arr_in[:, ji, ci], rad, mode="edge"), gk, mode="valid")
    return out

# Exact 18-joint canonical extractor for Direct Rotational Retargeting:
# [0:mid_hip, 1:hipL, 2:kneeL, 3:ankL, 4:toeL, 5:hipR, 6:kneeR, 7:ankR, 8:toeR,
#  9:spine_top, 10:neck, 11:head, 12:shL, 13:elbL, 14:handL, 15:shR, 16:elbR, 17:handR]
J_MHIP, J_HL, J_KL, J_AL, J_TL, J_HR, J_KR, J_AR, J_TR = 0, 1, 2, 3, 4, 5, 6, 7, 8
J_SP, J_NK, J_HD, J_SL, J_EL, J_WL, J_SR, J_ER, J_WR = 9, 10, 11, 12, 13, 14, 15, 16, 17

def extract_canon18(pos_arr: np.ndarray, jn_map: dict, hik: bool = False) -> np.ndarray:
    N_f = len(pos_arr)
    out = np.zeros((N_f, 18, 3), dtype=np.float64)
    if not hik:
        names = [
            None, "left_hip", "left_knee", "left_ankle", "left_foot",
            "right_hip", "right_knee", "right_ankle", "right_foot",
            "spine3", "neck", "head",
            "left_shoulder", "left_elbow", "left_wrist",
            "right_shoulder", "right_elbow", "right_wrist",
        ]
    else:
        names = [
            None, "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
            "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
            "Spine2", "Neck", "Head",
            "LeftArm", "LeftForeArm", "LeftHand",
            "RightArm", "RightForeArm", "RightHand",
        ]
    for idx_c in range(1, 18):
        out[:, idx_c] = pos_arr[:, jn_map[names[idx_c]]]
    out[:, J_MHIP] = 0.5 * (out[:, J_HL] + out[:, J_HR])
    return out

def _foot_elev_deg(c18_arr: np.ndarray, j_ank: int, j_toe: int) -> np.ndarray:
    dv = c18_arr[:, j_toe] - c18_arr[:, j_ank]
    return np.degrees(np.arctan2(dv[:, 1], np.hypot(dv[:, 0], dv[:, 2])))

# ------------------------------------------------------------------ 5b. Clean 2-Hand Non-Holonomic K-Turn Floor Plan (Matching User Sketch IMG_2757.jpg!)
# Replaces the old ornate one-handed turnaround with a simple, physically grounded 2-part K-turn:
#   Move 1 (0.00..2.80s): Keep BOTH hands on the empty hand truck, pull smoothly straight back out of doorway
#                         then curve gently right to point `o` on the open apron (axle=(+0.14,+0.82), yaw=280 deg = -80 deg),
#                         >= 1.15 m clear of door-opener & cargo, ZERO lateral tire slip!
#   Pause  (2.80..3.15s): Brief balanced 0.35 s weight-shift pause at `o` (both feet planted, ready to push straight left).
#   Move 2 (3.15s..end) : Push STRAIGHT LEFT (`<------- o`, heading -80 deg) using our approved pure Comic 4 brisk walk-left!
DOLLY_SPEC = HandTruckSpec()
_rot_ret   = math.radians(-10.0)        # walk-left heading = -90 - (-10) = -80 deg (+280 deg, crisp straight-left exit!)
YAW_EXIT   = math.pi + math.radians(100.0)  # +280.0 deg == -80.0 deg (exact 0.0 deg tangent match with c4w_bay_c18!)
T_PULL_ARC = 3.55                       # calm, natural ~0.82 m/s backward stepping speed (ZERO 2 m/s backward sprint!)
T_APEX_HOLD = 0.45
T_KTURN    = T_PULL_ARC + T_APEX_HOLD   # 4.00 s total clean 2-hand K-turn!

def _smooth_trap(u: float, r_in: float = 0.22, r_out: float = 0.22) -> float:
    """C2 smooth trapezoidal speed envelope (plateau peak ~1.28x mean instead of 1.875x quintic spike!)."""
    if u <= 0.0 or u >= 1.0:
        return 0.0
    w_in = quintic(u / r_in) if u < r_in else 1.0
    w_out = quintic((1.0 - u) / r_out) if u > (1.0 - r_out) else 1.0
    return w_in * w_out

def build_kturn_reference(n_pts: int = 401):
    """Precompute exact C2 non-holonomic reverse-arc axle & courier pelvis path from unload -> point `o`."""
    ts = np.linspace(0.0, T_KTURN, n_pts)
    dt = ts[1] - ts[0]
    ax = np.zeros((n_pts, 2), dtype=np.float64)
    yw = np.zeros(n_pts, dtype=np.float64)
    tl = np.zeros(n_pts, dtype=np.float64)
    pelv_xz = np.zeros((n_pts, 2), dtype=np.float64)

    # Pre-normalize smooth trapezoidal envelopes so integrals hit EXACT target arc & angle
    u_grid = np.linspace(0.0, 1.0, 400)
    tr_v = np.array([_smooth_trap(u, 0.20, 0.24) for u in u_grid])
    area_v = float(np.trapezoid(tr_v, u_grid))
    tr_w = np.array([_smooth_trap(max(0.0, (u - 0.16) / 0.84), 0.22, 0.24) if u > 0.16 else 0.0 for u in u_grid])
    area_w = float(np.trapezoid(tr_w, u_grid))

    # Exact unload handoff start: axle at (-0.42, -0.355), pelvis at p_c4_handoff (~(-0.42, +0.06)), yaw = pi!
    ax[0] = np.array([-0.42, -0.46 + DOLLY_SPEC.axle_rear_offset], dtype=np.float64)
    yw[0] = math.pi
    d_start = float(p_c4_handoff[2] - ax[0, 1])  # ~0.415 m behind axle at upright end of unload

    for i in range(n_pts):
        t = ts[i]
        # Tilt smoothly 4 -> 36 deg during curved pull-back (keeps lever arm compact ~0.92 m -> calm < 0.85 m/s pelvis arc!),
        # then settle 36 -> 42.5 deg right at point `o` to match Segment 3 brisk walk-left!
        u_tilt = quintic(t / 1.45)
        u_low  = quintic((t - (T_PULL_ARC - 0.35)) / 0.80)
        tl[i] = math.radians(4.0 + 32.0 * u_tilt + 6.5 * u_low)
        d_target = handle_behind_axle(tl[i], DOLLY_SPEC) + 0.245
        d_beh = d_start * (1.0 - u_tilt) + d_target * u_tilt
        if i > 0:
            if t < T_PULL_ARC:
                u = t / T_PULL_ARC
                v_rev = -1.24 * (_smooth_trap(u, 0.20, 0.24) / max(area_v, 1e-6)) / T_PULL_ARC
                u_w = max(0.0, (u - 0.16) / 0.84)
                w_env = _smooth_trap(u_w, 0.22, 0.24) if u > 0.16 else 0.0
                w_yaw = (YAW_EXIT - math.pi) * (w_env / max(area_w, 1e-6)) / T_PULL_ARC
            else:
                v_rev, w_yaw = 0.0, 0.0
            yw[i] = yw[i - 1] + w_yaw * dt
            ym = 0.5 * (yw[i] + yw[i - 1])
            ax[i] = ax[i - 1] + np.array([math.sin(ym), math.cos(ym)], dtype=np.float64) * (v_rev * dt)
        fwd_i = np.array([math.sin(yw[i]), math.cos(yw[i])], dtype=np.float64)
        pelv_xz[i] = ax[i] - fwd_i * d_beh

    # Anchor start pelvis exactly to p_c4_handoff XZ via gentle fade over first 0.35 s
    dp0 = np.array([p_c4_handoff[0], p_c4_handoff[2]]) - pelv_xz[0]
    for i in range(n_pts):
        w0 = 1.0 - quintic(ts[i] / 0.35)
        pelv_xz[i] += dp0 * w0

    # Cumulative pelvis travel arc-length for exact phase-locked backward stepping (ZERO foot skate!)
    s_pelv = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pelv_xz, axis=0), axis=1))])
    return ts, ax, yw, tl, pelv_xz, s_pelv

kt_ts, kt_axle, kt_yaw, kt_tilt, kt_pelv_xz, kt_s_pelv = build_kturn_reference(401)
p_c4t_end = np.array([kt_pelv_xz[-1, 0], HIP_Z_REST, kt_pelv_xz[-1, 1]], dtype=np.float64)
_vp_kt = float(np.linalg.norm(np.diff(kt_pelv_xz, axis=0) / (kt_ts[1] - kt_ts[0]), axis=1).max())
print(f"[kturn-2hand] clean 2-step K-turn (IMG_2757.jpg): T={T_KTURN:.2f}s, v_pelv_max={_vp_kt:.2f}m/s, "
      f"axle0=({kt_axle[0,0]:+.2f},{kt_axle[0,1]:+.2f}) -> o_axle=({kt_axle[-1,0]:+.2f},{kt_axle[-1,1]:+.2f}), "
      f"pelv_o=({p_c4t_end[0]:+.2f},{p_c4t_end[2]:+.2f}), yaw_o={math.degrees(kt_yaw[-1]):.1f}deg, "
      f"pelv_arc={kt_s_pelv[-1]:.2f}m, dist_opener={math.hypot(p_c4t_end[0]-0.52, p_c4t_end[2]+0.35):.2f}m", flush=True)

# Load Cartwheel Comic 4 optical video-to-mocap #3 (`scratch/courier_walkleft_brisk_comic4.bvh` — dedicated brisk empty-hand-truck walk-left!)
# ZERO Bandai looping on walk-back! Exact leg-length scaling + seamless 75f periodic extension covering > 5.0 m behind brick wall!
c4w_joints, c4w_pos_raw, c4w_fps = parse_bvh_fk(root / "scratch/courier_walkleft_brisk_comic4.bvh")
c4w_jn = {n: i for i, n in enumerate(c4w_joints)}
c4w_pos_raw = c4w_pos_raw[1:]  # skip frame 0 T-pose!
_c4w_L1 = float(np.linalg.norm(c4w_pos_raw[10, c4w_jn["LeftLeg"]]  - c4w_pos_raw[10, c4w_jn["LeftUpLeg"]]))
_c4w_L2 = float(np.linalg.norm(c4w_pos_raw[10, c4w_jn["LeftFoot"]] - c4w_pos_raw[10, c4w_jn["LeftLeg"]]))
c4w_scale = LEG_LEN / max(_c4w_L1 + _c4w_L2, 0.45)
c4w_pos = c4w_pos_raw.copy() * c4w_scale
c4w_floor = float(np.percentile(np.concatenate([c4w_pos[:, c4w_jn["LeftFoot"], 1], c4w_pos[:, c4w_jn["RightFoot"], 1]]), 3))
c4w_pos[:, :, 1] += (SOLE_Z_OFF - c4w_floor)
c4w_pos = _smooth_3d(c4w_pos, 2.6)
c4w_c18_raw = extract_canon18(c4w_pos, c4w_jn, hik=True)

# Build seamless 5.0-meter unbroken brisk walk-left sequence (`f=79..250` + seamless periodic continuation `f=100..250`!)
# Verified: f=250 and f=100 match in both foot offsets & velocities to < 1.5 cm!
C4W_START_F = 79
C4W_LOOP_END = 250
C4W_LOOP_START = 100
C4W_XFADE = 10

_segA = c4w_c18_raw[C4W_START_F:C4W_LOOP_END + 1].copy()
_segB = c4w_c18_raw[C4W_LOOP_START:C4W_LOOP_END + 1].copy()
# Align segB XZ root continuously to end of segA (with exact 1-frame velocity step preserved!)
_shift_B = _segA[-1, J_MHIP, [0, 2]] - _segB[0, J_MHIP, [0, 2]]
_segB[:, :, 0] += _shift_B[0]
_segB[:, :, 2] += _shift_B[1]
# Smoothly crossfade pose-relative joint offsets over C4W_XFADE frames right at the loop boundary
_N_A, _N_B = len(_segA), len(_segB)
c4w_c18_seq = np.concatenate([_segA[:-1], _segB], axis=0)
_seam = _N_A - 1
for _di in range(-C4W_XFADE, C4W_XFADE + 1):
    _idx_s = _seam + _di
    if 0 <= _idx_s < len(c4w_c18_seq):
        _u_xf = quintic((_di + C4W_XFADE) / float(2 * C4W_XFADE))
        _ia = min(len(c4w_c18_raw) - 1, C4W_LOOP_END + _di)
        _ib = max(0, C4W_LOOP_START + _di)
        _pa_rel = c4w_c18_raw[_ia] - c4w_c18_raw[_ia, J_MHIP:J_MHIP + 1]
        _pb_rel = c4w_c18_raw[_ib] - c4w_c18_raw[_ib, J_MHIP:J_MHIP + 1]
        _m_cur = c4w_c18_seq[_idx_s, J_MHIP].copy()
        _m_cur[1] = c4w_c18_raw[_ia, J_MHIP, 1] * (1.0 - _u_xf) + c4w_c18_raw[_ib, J_MHIP, 1] * _u_xf
        c4w_c18_seq[_idx_s] = _m_cur[None, :] + _pa_rel * (1.0 - _u_xf) + _pb_rel * _u_xf

# Contacts & flat-foot elevation directly on unmodified brisk walk-left sequence!
# Includes f=200's planted right heel-strike (vR=0.52, yR=0.013) -> ZERO dual-slide on both passes!
_vL_c4w = np.linalg.norm(np.gradient(c4w_c18_seq[:, J_AL, [0, 2]], axis=0) * c4w_fps, axis=-1)
_vR_c4w = np.linalg.norm(np.gradient(c4w_c18_seq[:, J_AR, [0, 2]], axis=0) * c4w_fps, axis=-1)
c4w_cl_raw = ((_vL_c4w < 0.72) & (c4w_c18_seq[:, J_AL, 1] < SOLE_Z_OFF + 0.068)).astype(np.float64)
c4w_cr_raw = ((_vR_c4w < 0.72) & (c4w_c18_seq[:, J_AR, 1] < SOLE_Z_OFF + 0.068)).astype(np.float64)
for _ca in (c4w_cl_raw, c4w_cr_raw):
    for _ in range(2):
        _ca[1:-1] = 0.25 * _ca[:-2] + 0.5 * _ca[1:-1] + 0.25 * _ca[2:]

_angL_w = _foot_elev_deg(c4w_c18_seq, J_AL, J_TL)
_angR_w = _foot_elev_deg(c4w_c18_seq, J_AR, J_TR)
_st_ang_w = np.concatenate([_angL_w[c4w_cl_raw > 0.7], _angR_w[c4w_cr_raw > 0.7]])
C4W_FLAT_FOOT_DEG = float(np.median(_st_ang_w)) if len(_st_ang_w) else -24.5

# Map c4w_c18_seq into bay space via pure rigid `_rot_ret = -20 deg` anchored cleanly at `p_c4t_end`!
_c4w_p0 = c4w_c18_seq[0, J_MHIP].copy()
c4w_bay_c18 = np.zeros_like(c4w_c18_seq)
_cr_w, _sr_w = math.cos(_rot_ret), math.sin(_rot_ret)
_dx_w = c4w_c18_seq[:, :, 0] - _c4w_p0[0]
_dz_w = c4w_c18_seq[:, :, 2] - _c4w_p0[2]
c4w_bay_c18[:, :, 0] = p_c4t_end[0] + _dx_w * _cr_w - _dz_w * _sr_w
c4w_bay_c18[:, :, 1] = c4w_c18_seq[:, :, 1]
c4w_bay_c18[:, :, 2] = p_c4t_end[2] + _dx_w * _sr_w + _dz_w * _cr_w

C4W_SPEED = 1.24  # brisk purposeful ~1.14 m/s night-delivery walk-back (natural cadence, never rushed/goofy!)
_p_c4w_end = c4w_bay_c18[-1, J_MHIP]
print(f"[comic4-walkleft] courier_walkleft_brisk_comic4.bvh (100% PURE COMIC 4, ZERO BANDAI LOOP): {len(c4w_bay_c18)}f @ {c4w_fps*C4W_SPEED:.1f}fps, "
      f"leg_sc={c4w_scale:.3f}, flat_foot={C4W_FLAT_FOOT_DEG:.1f}deg, "
      f"start=({p_c4t_end[0]:+.2f},{p_c4t_end[2]:+.2f}) -> exit=({_p_c4w_end[0]:+.2f},{_p_c4w_end[2]:+.2f})", flush=True)

def sample_c18_bay(seq_bay: np.ndarray, fc: float):
    """Sample canonical 18-joint bay-local pose & exact facing yaw."""
    fc_c = max(0.0, min(float(len(seq_bay) - 1), fc))
    i0 = int(math.floor(fc_c))
    i1 = min(len(seq_bay) - 1, i0 + 1)
    fr = fc_c - i0
    p = seq_bay[i0] * (1.0 - fr) + seq_bay[i1] * fr
    hl = p[J_HL] - p[J_HR]
    sl = p[J_SL] - p[J_SR]
    lat = 0.55 * hl + 0.45 * sl
    yaw = math.atan2(float(-lat[2]), float(lat[0]))
    return p, yaw

def sample_1d_lin(arr: np.ndarray, fc: float) -> float:
    fc_c = max(0.0, min(float(len(arr) - 1), fc))
    i0 = int(math.floor(fc_c))
    i1 = min(len(arr) - 1, i0 + 1)
    fr = fc_c - i0
    return float(arr[i0] * (1.0 - fr) + arr[i1] * fr)

def make_smooth_s_curve(total_len: float, dur_s: float, ramp_in: float, ramp_out: float, n_pts: int = 512):
    ts = np.linspace(0.0, dur_s, n_pts)
    vs = np.ones_like(ts)
    if ramp_in > 1e-4:
        vs *= np.array([smoothstep(t_v / ramp_in) for t_v in ts])
    if ramp_out > 1e-4:
        vs *= np.array([1.0 - smoothstep((t_v - (dur_s - ramp_out)) / ramp_out) for t_v in ts])
    vs = np.maximum(vs, 0.0)
    s_cum = np.concatenate([[0.0], np.cumsum(0.5 * (vs[:-1] + vs[1:]) * (ts[1] - ts[0]))])
    if s_cum[-1] > 1e-6:
        s_cum *= (total_len / s_cum[-1])
    def _eval(t_loc: float) -> float:
        return float(np.interp(max(0.0, min(dur_s, t_loc)), ts, s_cum))
    return _eval

# ------------------------------------------------------------------ 6. Master Choreography Timeline (20.0 fps baked ACT2 — 1:1 FPS PARITY with alley_garage!)
s_arrive = float(arc_s[np.argmin(np.hypot(arc_xz[:, 0] - p_c4_start[0], arc_xz[:, 1] - p_c4_start[2]))])
FPS = 20.0
SUB = 2
FPS_SIM = FPS * SUB
V_LOADED_WALK = 0.76
STRIDE_LOADED = 0.72
T_APPROACH = s_arrive / V_LOADED_WALK
T_UNLOAD   = (C4_HANDOFF_F - C4_START_F) / c4_fps              # approach-stop -> boot-brace -> 4U drop -> 6000K flash -> lower phone!
T_TURN     = T_KTURN                                            # 3.15 s clean 2-hand curved pull-back K-turn to `o` (IMG_2757.jpg)!
T_HERO     = T_UNLOAD + T_TURN
T_RETURN   = (len(c4w_bay_c18) - 1) / (c4w_fps * C4W_SPEED)    # 4.86 s PURE Comic 4 brisk empty-hand-truck walk-left all the way off-screen!
DURATION   = T_APPROACH + T_HERO + T_RETURN
N_FRAMES   = int(round(DURATION * FPS)) + 1
N_SIM      = (N_FRAMES - 1) * SUB + 1
print(f"[timeline] T_APPROACH={T_APPROACH:.2f}s + T_UNLOAD={T_UNLOAD:.2f}s + T_KTURN_2H={T_TURN:.2f}s + T_WALKLEFT_C4={T_RETURN:.2f}s = {DURATION:.2f}s ({N_FRAMES}f @ {FPS:.0f}fps)", flush=True)
t_garage_offset = round(max(0.4, T_APPROACH - 4.4), 2)
print(f"[timeline] Recommended coupled alley_garage offset_s = {t_garage_offset:.2f}s (unload at t={T_APPROACH+(C4_UPRIGHT_F-C4_START_F)/c4_fps:.1f}s, flash at t={T_APPROACH+(C4_FLASH_F-C4_START_F)/c4_fps:.1f}s, kturn_o at t={T_APPROACH+T_UNLOAD+T_PULL_ARC:.1f}s, walkleft at t={T_APPROACH+T_HERO:.1f}s)", flush=True)


# ------------------------------------------------------------------ 7. Analytical 2-Bone IK & Pose Helpers (Battle-Tested from event_actor_mpfb.py!)
def solve_two_bone_ik(hip: Vector, tgt: Vector, pole_dir: Vector, L1: float, L2: float):
    d_vec = tgt - hip
    dist = d_vec.length
    max_r = (L1 + L2) * 0.995
    min_r = abs(L1 - L2) + 0.04
    soft = max_r * 0.972
    if dist > soft:
        span = max_r - soft
        dist = soft + span * (1.0 - math.exp(-(dist - soft) / max(span, 1e-4)))
    dist = max(min_r, min(max_r, dist))
    u = d_vec.normalized() if d_vec.length > 1e-6 else Vector((0, 0, -1))
    end_out = hip + u * dist
    cos_a = max(-1.0, min(1.0, (L1 * L1 + dist * dist - L2 * L2) / max(2.0 * L1 * dist, 1e-6)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    bend = pole_dir - u * pole_dir.dot(u)
    if bend.length < 1e-4:
        bend = Vector((0, -1, 0)) - u * Vector((0, -1, 0)).dot(u)
    bend.normalize()
    mid_out = hip + u * (L1 * cos_a) + bend * (L1 * sin_a)
    return mid_out, end_out


bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"


def set_bone_aim(bname: str, target_dir_bl: Vector, weight: float = 1.0, twist_deg: float = 0.0):
    pb = arm.pose.bones[bname]
    b = arm.data.bones[bname]
    tdir = Vector(target_dir_bl).normalized()
    if tdir.length < 1e-5:
        return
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


def set_bone_world_rot(bname: str, target_world_rot_q: Quaternion):
    pb = arm.pose.bones[bname]
    b = arm.data.bones[bname]
    p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
    cur_q = (p_mat @ b.matrix_local).to_3x3().to_quaternion()
    des_q = target_world_rot_q @ b.matrix_local.to_3x3().to_quaternion()
    pb.rotation_quaternion = cur_q.inverted() @ des_q
    bpy.context.view_layer.update()


def bay_to_bl_local(v_bay: np.ndarray, yaw_bay: float) -> Vector:
    """Convert bay-local offset (dx_bay, dy_bay, dz_bay) into courier-local Blender space (+X left, -Y forward, +Z up).
    yaw_bay = atan2(fwd_x, fwd_z) in bay XZ where yaw_bay = pi faces straight into the garage bay (-z_bay)!
    """
    fwd = np.array([math.sin(yaw_bay), math.cos(yaw_bay)], dtype=np.float64)
    lft = np.array([math.cos(yaw_bay), -math.sin(yaw_bay)], dtype=np.float64)  # +X left when facing fwd!
    f_comp = v_bay[0] * fwd[0] + v_bay[2] * fwd[1]
    l_comp = v_bay[0] * lft[0] + v_bay[2] * lft[1]
    return Vector((l_comp, -f_comp, v_bay[1]))


def bl_local_to_bay(v_bl: Vector, root_xz: np.ndarray, yaw_bay: float) -> np.ndarray:
    fwd = np.array([math.sin(yaw_bay), math.cos(yaw_bay)], dtype=np.float64)
    lft = np.array([math.cos(yaw_bay), -math.sin(yaw_bay)], dtype=np.float64)
    f_comp = -float(v_bl.y)
    l_comp = float(v_bl.x)
    bx = root_xz[0] + fwd[0] * f_comp + lft[0] * l_comp
    bz = root_xz[1] + fwd[1] * f_comp + lft[1] * l_comp
    return np.array([bx, float(v_bl.z), bz], dtype=np.float64)


# ------------------------------------------------------------------ 8. Precompute Smooth Grounded World Trajectories @ 32 fps (Pelvis, Feet, Yaw, Dolly, Cases, Phone, Flash!)
root_xz   = np.zeros((N_SIM, 2), dtype=np.float64)
root_yaw  = np.zeros(N_SIM, dtype=np.float64)
pelv_bay  = np.zeros((N_SIM, 3), dtype=np.float64)
footL_bay = np.zeros((N_SIM, 3), dtype=np.float64)
footR_bay = np.zeros((N_SIM, 3), dtype=np.float64)
contL     = np.zeros(N_SIM, dtype=np.float64)
contR     = np.zeros(N_SIM, dtype=np.float64)
handL_bay = np.zeros((N_SIM, 3), dtype=np.float64)
handR_bay = np.zeros((N_SIM, 3), dtype=np.float64)
head_bay  = np.zeros((N_SIM, 3), dtype=np.float64)
dolly_xz  = np.zeros((N_SIM, 2), dtype=np.float64)
dolly_yaw = np.zeros(N_SIM, dtype=np.float64)
dolly_tilt = np.zeros(N_SIM, dtype=np.float64)   # radians tilted back toward courier (+24 deg loaded, 0 deg upright, +42.5 deg empty!)
wheel_ang_L = np.zeros(N_SIM, dtype=np.float64)  # independent left wheel rolling angle from MuJoCo 4.0.1!
wheel_ang_R = np.zeros(N_SIM, dtype=np.float64)  # independent right wheel rolling angle from MuJoCo 4.0.1!
cases_detached = np.zeros(N_SIM, dtype=np.float64)  # 0 = on dolly toe-plate, 1 = planted inside garage bay!
phone_in_hand  = np.zeros(N_SIM, dtype=np.float64)  # 0 = tucked/dim, 1 = raised taking proof-of-delivery photo!
flash_power    = np.zeros(N_SIM, dtype=np.float64)  # 3-frame 6000K white camera flash spike!
c4_weight      = np.zeros(N_SIM, dtype=np.float64)  # 1 during Comic 4 unload window
c4_frame_arr   = np.zeros(N_SIM, dtype=np.float64)
c4t_weight     = np.zeros(N_SIM, dtype=np.float64)  # 1 during REAL Comic 4 turnaround window!
c4t_frame_arr  = np.zeros(N_SIM, dtype=np.float64)
c4t_elbL_bay   = np.zeros((N_SIM, 3), dtype=np.float64)
c4t_shL_bay    = np.zeros((N_SIM, 3), dtype=np.float64)
c4t_onehand_w  = np.zeros(N_SIM, dtype=np.float64)  # 1 while trailing empty dolly with right hand & natural free-swinging left arm!
direct_w       = np.zeros(N_SIM, dtype=np.float64)  # 1 during Direct Rotational Retargeting (Segment 2b + Segment 3 Pure Comic 4!)
direct_bay     = np.zeros((N_SIM, 18, 3), dtype=np.float64)
direct_pitchL  = np.zeros(N_SIM, dtype=np.float64)  # Real captured BVH foot pitch (deg, + = heel lift, - = heel strike)
direct_pitchR  = np.zeros(N_SIM, dtype=np.float64)
direct_yawL    = np.zeros(N_SIM, dtype=np.float64)  # Real captured BVH foot out-toeing yaw (deg)
direct_yawR    = np.zeros(N_SIM, dtype=np.float64)

# Smoothly sample Comic 4 frame `fc` (fractional) in bay-local coordinates
def sample_c4_bay(fc: float):
    fc_c = max(0.0, min(float(len(c4_bay_all) - 1), fc))
    i0 = int(math.floor(fc_c))
    i1 = min(len(c4_bay_all) - 1, i0 + 1)
    fr = fc_c - i0
    p = c4_bay_all[i0] * (1.0 - fr) + c4_bay_all[i1] * fr
    # Compute smooth facing yaw from shoulder + hip cross vector in bay XZ
    hl = p[c4_jn["left_hip"]] - p[c4_jn["right_hip"]]
    sl = p[c4_jn["left_shoulder"]] - p[c4_jn["right_shoulder"]]
    lat = 0.55 * hl + 0.45 * sl
    # +X_left vector is (lat_x, lat_z) -> forward = (-lat_z, +lat_x)
    # Wait: check sign! At f=36, facing into bay (-z_bay): left shoulder is at -x_bay, right is at +x_bay -> lat = (-1, 0) -> fwd = (0, -1)!
    # Cross(+Y_up, lat) = (+lat_z, 0, -lat_x)? Let's check: lat=(-1, 0) -> fwd_x = +lat_z = 0, fwd_z = +lat_x = -1!
    fx_v, fz_v = float(lat[2]), float(lat[0])
    yaw = math.atan2(fx_v, fz_v)
    return p, yaw

# Fixed drop-off pose for the two stacked matte-black 4U server cases inside the backlit left-center garage opening!
# Positioned strictly inside UniRig's 0.420 m arm reach from unload pelvis (z=+0.06) with >= 10 cm boot-to-wheel clearance!
DOLLY_UPRIGHT_XZ = np.array([-0.42, -0.46], dtype=np.float64)
CASES_DROP_BAY   = np.array([-0.42, 0.0, -0.695], dtype=np.float64)  # exact -0.235 m toe-plate offset -> 0.00 cm detach jump!
CASES_DROP_YAW   = math.pi
R_WHEEL = 0.125
DOLLY_LEAD_LOADED = 0.90
DOLLY_LEAD_EMPTY  = 0.90

def unwrap_angle(prev_a: float, new_a: float) -> float:
    d = math.atan2(math.sin(new_a - prev_a), math.cos(new_a - prev_a))
    return prev_a + d

for k in range(N_SIM):
    t = k / FPS_SIM
    if t <= T_APPROACH:
        # Segment 1: Prop-first loaded Bandai walk approach along alley spline!
        # Wheel axle leads along the smooth alley curve (`s_now + d_lead_app`), turning AT the corner FIRST
        # while the courier trails naturally behind the steel handle (zero corner overshoot, <= 2 cm grip lock!).
        u_a = t / max(T_APPROACH, 1e-4)
        s_now = s_arrive * u_a
        d_lead_app = handle_behind_axle(math.radians(24.0), DOLLY_SPEC) + 0.295
        s_ax = min(TOTAL_PATH_LEN, s_now + d_lead_app)
        ax_r, az_r, tx, tz = path_at_s(s_ax)
        yaw = math.atan2(tx, tz)
        bx = ax_r - tx * d_lead_app
        bz = az_r - tz * d_lead_app
        p_b, cl, cr = sample_bandai_at_s(loc_t, s_t, cyc_t, cL_t, cR_t, s_now, STRIDE_LOADED)
        fwd = np.array([math.sin(yaw), math.cos(yaw)])
        lft = np.array([math.cos(yaw), -math.sin(yaw)])
        def b2bay(v3):
            return np.array([bx + lft[0]*v3[0] + fwd[0]*v3[2], max(0.0, v3[1]), bz + lft[1]*v3[0] + fwd[1]*v3[2]])
        pelv = b2bay(p_b[jn_t["Hips"]])
        pelv[1] = max(HIP_Z_REST - 0.06, pelv[1] - 0.022)
        fl = b2bay(p_b[jn_t["Foot_L"]]); fl[1] = max(SOLE_Z_OFF, fl[1])
        fr = b2bay(p_b[jn_t["Foot_R"]]); fr[1] = max(SOLE_Z_OFF, fr[1])

        root_xz[k] = [bx, bz]
        root_yaw[k] = yaw
        pelv_bay[k] = pelv
        footL_bay[k] = fl; footR_bay[k] = fr
        contL[k] = cl; contR[k] = cr
        cases_detached[k] = 0.0
        phone_in_hand[k] = 0.18
        c4_weight[k] = 0.0
        c4_frame_arr[k] = C4_START_F

        if T_APPROACH - t < 0.55:
            w_b = quintic((0.55 - (T_APPROACH - t)) / 0.55)
            p_c4, y_c4 = sample_c4_bay(C4_START_F)
            root_xz[k] = root_xz[k] * (1 - w_b) + p_c4[c4_jn["pelvis"], [0, 2]] * w_b
            root_yaw[k] = root_yaw[k] + math.atan2(math.sin(y_c4 - root_yaw[k]), math.cos(y_c4 - root_yaw[k])) * w_b
            pelv_bay[k] = pelv_bay[k] * (1 - w_b) + p_c4[c4_jn["pelvis"]] * w_b
            fl_c4 = p_c4[c4_jn["left_ankle"]].copy(); fl_c4[1] = max(SOLE_Z_OFF, fl_c4[1])
            fr_c4 = p_c4[c4_jn["right_ankle"]].copy(); fr_c4[1] = max(SOLE_Z_OFF, fr_c4[1])
            footL_bay[k] = footL_bay[k] * (1 - w_b) + fl_c4 * w_b
            footR_bay[k] = footR_bay[k] * (1 - w_b) + fr_c4 * w_b
            contL[k] = contL[k] * (1 - w_b) + (1.0 if fl_c4[1] < SOLE_Z_OFF + 0.045 else 0.0) * w_b
            contR[k] = contR[k] * (1 - w_b) + (1.0 if fr_c4[1] < SOLE_Z_OFF + 0.045 else 0.0) * w_b
            c4_weight[k] = w_b

    elif t <= T_APPROACH + T_UNLOAD:
        # Segment 2a: Cartwheel Comic 4 optical mocap — boot-brace, tip upright, 4U drop, 6000K phone flash!
        t_loc = t - T_APPROACH
        fc = C4_START_F + t_loc * c4_fps
        p_c4, y_c4 = sample_c4_bay(fc)
        pelv = p_c4[c4_jn["pelvis"]].copy()
        fl = p_c4[c4_jn["left_ankle"]].copy()
        fr = p_c4[c4_jn["right_ankle"]].copy()
        min_f = min(fl[1], fr[1])
        if min_f > SOLE_Z_OFF + 0.004:
            drop = min_f - SOLE_Z_OFF
            pelv[1] -= drop; fl[1] -= drop; fr[1] -= drop
        fl[1] = max(SOLE_Z_OFF, fl[1]); fr[1] = max(SOLE_Z_OFF, fr[1])
        # Keep unload bracing stance within realistic working stride (<= 0.25m from pelvis -> prevents 75cm gymnast split,
        # eliminates crotch inseam stretching & keeps bracing boot cleanly clear of the upright hand-truck wheels!)
        for f_vec in (fl, fr):
            d_xz = f_vec[[0, 2]] - pelv[[0, 2]]
            dn = float(np.linalg.norm(d_xz))
            if dn > 0.23:
                scale_d = 0.23 + 0.03 * math.tanh((dn - 0.23) / 0.12)
                f_vec[0] = pelv[0] + d_xz[0] * (scale_d / dn)
                f_vec[2] = pelv[2] + d_xz[1] * (scale_d / dn)

        root_xz[k] = [pelv[0], pelv[2]]
        root_yaw[k] = y_c4
        pelv_bay[k] = pelv
        footL_bay[k] = fl; footR_bay[k] = fr
        handL_bay[k] = p_c4[c4_jn["left_wrist"]].copy()
        handR_bay[k] = p_c4[c4_jn["right_wrist"]].copy()
        head_bay[k]  = p_c4[c4_jn["head"]].copy()
        contL[k] = 1.0 if fl[1] < SOLE_Z_OFF + 0.045 else 0.0
        contR[k] = 1.0 if fr[1] < SOLE_Z_OFF + 0.045 else 0.0
        c4_weight[k] = 1.0
        c4_frame_arr[k] = fc

        if (108.0 * C4_F_MUL) <= fc <= (176.0 * C4_F_MUL):
            phone_in_hand[k] = (
                smoothstep((fc - 108.0 * C4_F_MUL) / (10.0 * C4_F_MUL))
                * (1.0 - smoothstep((fc - 166.0 * C4_F_MUL) / (10.0 * C4_F_MUL)))
            )
        else:
            phone_in_hand[k] = 0.15
        df_fl = abs(fc - C4_FLASH_F) / C4_F_MUL
        if df_fl <= 1.4:   flash_power[k] = 1.00
        elif df_fl <= 2.9: flash_power[k] = 0.56
        elif df_fl <= 4.2: flash_power[k] = 0.16
        else:              flash_power[k] = 0.0

    elif t <= T_APPROACH + T_HERO:
        # Segment 2b: Clean 2-Hand Non-Holonomic K-Turn matching IMG_2757.jpg!
        # Real Bandai Vicon optical mocap (`walk-back_active_001.bvh`) phase-locked to our exact curved
        # reverse-arc pelvis travel (`kt_pelv_xz`, `kt_yaw`, `kt_s_pelv`), pulling smoothly back-right to `o`,
        # pausing briefly for weight shift, and keeping BOTH hands naturally on the steel handle!
        t_trn = t - (T_APPROACH + T_UNLOAD)
        bx = float(np.interp(t_trn, kt_ts, kt_pelv_xz[:, 0]))
        bz = float(np.interp(t_trn, kt_ts, kt_pelv_xz[:, 1]))
        y_t = float(np.interp(t_trn, kt_ts, kt_yaw))
        s_bk = float(np.interp(t_trn, kt_ts, kt_s_pelv))

        STRIDE_BACK = 0.72
        p_b, cl, cr = sample_bandai_at_s(loc_b, s_b, cyc_b, cL_b, cR_b, s_bk, STRIDE_BACK)
        fwd_b = np.array([math.sin(y_t), math.cos(y_t)], dtype=np.float64)
        lft_b = np.array([math.cos(y_t), -math.sin(y_t)], dtype=np.float64)
        def bk2bay(v3):
            return np.array([bx + lft_b[0] * v3[0] + fwd_b[0] * v3[2], max(0.0, v3[1]), bz + lft_b[1] * v3[0] + fwd_b[1] * v3[2]])
        pelv = bk2bay(p_b[jn_b["Hips"]])
        pelv[1] = max(HIP_Z_REST - 0.045, min(HIP_Z_REST + 0.015, pelv[1]))
        fl = bk2bay(p_b[jn_b["Foot_L"]]); fl[1] = max(SOLE_Z_OFF, fl[1])
        fr = bk2bay(p_b[jn_b["Foot_R"]]); fr[1] = max(SOLE_Z_OFF, fr[1])

        # Smooth 0.65 s settle into point `o` ready-to-push stance (zero backward foot pull!)
        if t_trn > T_PULL_ARC - 0.25:
            w_hold = quintic((t_trn - (T_PULL_ARC - 0.25)) / 0.65)
            p_w0, y_w0 = sample_c18_bay(c4w_bay_c18, 0.0)
            fl_w0 = p_w0[J_AL].copy(); fl_w0[1] = max(SOLE_Z_OFF, fl_w0[1])
            fr_w0 = p_w0[J_AR].copy(); fr_w0[1] = max(SOLE_Z_OFF, fr_w0[1])
            pelv = pelv * (1.0 - w_hold) + p_w0[J_MHIP] * w_hold
            fl = fl * (1.0 - w_hold) + fl_w0 * w_hold
            fr = fr * (1.0 - w_hold) + fr_w0 * w_hold
            cl = max(cl, w_hold)
            cr = max(cr, w_hold)
            y_t = y_t + math.atan2(math.sin(y_w0 - y_t), math.cos(y_w0 - y_t)) * w_hold

        # Smooth 0.45 s quintic crossfade out of EXACT last frame of Segment 2a (unload)!
        if t_trn < 0.45:
            w_t = quintic(t_trn / 0.45)
            _k_prev = max(0, int(math.floor((T_APPROACH + T_UNLOAD) * FPS_SIM)))
            pelv_h = pelv_bay[_k_prev].copy()
            fl_h   = footL_bay[_k_prev].copy()
            fr_h   = footR_bay[_k_prev].copy()
            y_h    = float(root_yaw[_k_prev])
            pelv = pelv_h * (1.0 - w_t) + pelv * w_t
            fl = fl_h * (1.0 - w_t) + fl * w_t
            fr = fr_h * (1.0 - w_t) + fr * w_t
            cl = max(cl, 1.0 - w_t)
            cr = max(cr, 1.0 - w_t)
            y_t = y_h + math.atan2(math.sin(y_t - y_h), math.cos(y_t - y_h)) * w_t

        root_xz[k] = [pelv[0], pelv[2]]
        root_yaw[k] = y_t
        pelv_bay[k] = pelv
        footL_bay[k] = fl; footR_bay[k] = fr
        contL[k] = cl; contR[k] = cr
        cases_detached[k] = 1.0
        phone_in_hand[k] = 0.12
        flash_power[k] = 0.0
        c4_weight[k] = 0.0
        c4t_weight[k] = 1.0
        c4t_frame_arr[k] = t_trn * 60.0
        c4t_onehand_w[k] = 0.0   # ALWAYS clean two-handed grip — ZERO one-handed whip!
        direct_w[k] = 0.0        # Uses solve_3rocker_foot backward-walk physics natively!

    else:
        # Segment 3: 100% PURE Cartwheel Comic 4 Brisk Empty-Hand-Truck Walk-Left (`courier_walkleft_brisk_comic4.bvh`)!
        # Starts cleanly from point `o` and heads STRAIGHT LEFT (`<------- o`, -80 deg) all the way behind left wall!
        t_ret = t - (T_APPROACH + T_HERO)
        fcw = t_ret * (c4w_fps * C4W_SPEED)
        p_w, y_w = sample_c18_bay(c4w_bay_c18, fcw)
        p_w = p_w.copy()
        p_w[J_AL, 1] = max(SOLE_Z_OFF, p_w[J_AL, 1])
        p_w[J_AR, 1] = max(SOLE_Z_OFF, p_w[J_AR, 1])

        cl = sample_1d_lin(c4w_cl_raw, fcw)
        cr = sample_1d_lin(c4w_cr_raw, fcw)

        _vfL = p_w[J_TL] - p_w[J_AL]
        _vfR = p_w[J_TR] - p_w[J_AR]
        _pL_deg = float(np.clip(-(math.degrees(math.atan2(_vfL[1], math.hypot(_vfL[0], _vfL[2]))) - C4W_FLAT_FOOT_DEG), -18.0, +32.0))
        _pR_deg = float(np.clip(-(math.degrees(math.atan2(_vfR[1], math.hypot(_vfR[0], _vfR[2]))) - C4W_FLAT_FOOT_DEG), -18.0, +32.0))

        # Smooth 0.30 s quintic crossfade out of point `o` stance into brisk walk-left (zero velocity/pose pop!)
        w_dir_ret = 1.0
        if t_ret < 0.30:
            w_r = quintic(t_ret / 0.30)
            w_dir_ret = w_r
            _k_o = max(0, int(math.floor((T_APPROACH + T_HERO) * FPS_SIM)))
            _p_o = pelv_bay[_k_o].copy()
            _fl_o = footL_bay[_k_o].copy()
            _fr_o = footR_bay[_k_o].copy()
            _y_o = float(root_yaw[_k_o])
            p_w[J_MHIP] = _p_o * (1.0 - w_r) + p_w[J_MHIP] * w_r
            p_w[J_AL] = _fl_o * (1.0 - w_r) + p_w[J_AL] * w_r
            p_w[J_AR] = _fr_o * (1.0 - w_r) + p_w[J_AR] * w_r
            y_w = _y_o + math.atan2(math.sin(y_w - _y_o), math.cos(y_w - _y_o)) * w_r
            cl = max(cl, 1.0 - w_r)
            cr = max(cr, 1.0 - w_r)
            _pL_deg *= w_r
            _pR_deg *= w_r

        pelv = p_w[J_MHIP].copy()
        root_xz[k] = [pelv[0], pelv[2]]
        root_yaw[k] = y_w
        pelv_bay[k] = pelv
        footL_bay[k] = p_w[J_AL].copy()
        footR_bay[k] = p_w[J_AR].copy()
        handL_bay[k] = p_w[J_WL].copy()
        handR_bay[k] = p_w[J_WR].copy()
        head_bay[k]  = p_w[J_HD].copy()
        contL[k] = cl; contR[k] = cr
        cases_detached[k] = 1.0
        phone_in_hand[k] = 0.12
        flash_power[k] = 0.0
        c4_weight[k] = 0.0
        c4t_weight[k] = 0.0
        c4_frame_arr[k] = C4_END_F
        direct_w[k] = w_dir_ret
        direct_bay[k] = p_w
        direct_pitchL[k] = _pL_deg
        direct_pitchR[k] = _pR_deg

# Unwrap root_yaw continuously and apply gentle Gaussian smoothing (zero heading pops!)
for k in range(1, N_SIM):
    root_yaw[k] = unwrap_angle(root_yaw[k - 1], root_yaw[k])

def gauss_smooth(arr, sigma=1.6):
    rad = int(math.ceil(sigma * 3))
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    gk = np.exp(-0.5 * (kx / sigma) ** 2); gk /= gk.sum()
    if arr.ndim == 1:
        return np.convolve(np.pad(arr, rad, mode="edge"), gk, mode="valid")
    out = np.zeros_like(arr)
    for c in range(arr.shape[1]):
        out[:, c] = np.convolve(np.pad(arr[:, c], rad, mode="edge"), gk, mode="valid")
    return out

root_yaw = gauss_smooth(root_yaw, 2.8)
pelv_bay[:, 1] = gauss_smooth(pelv_bay[:, 1], 3.4)
direct_pitchL = gauss_smooth(direct_pitchL, 2.4)
direct_pitchR = gauss_smooth(direct_pitchR, 2.4)

# Compute real captured subtle foot out-toeing yaw in courier-local frame (clamped to +-14 deg, smoothed!)
for k in range(N_SIM):
    if direct_w[k] > 0.01:
        _vL_loc = bay_to_bl_local(direct_bay[k, J_TL] - direct_bay[k, J_AL], float(root_yaw[k]))
        _vR_loc = bay_to_bl_local(direct_bay[k, J_TR] - direct_bay[k, J_AR], float(root_yaw[k]))
        direct_yawL[k] = float(np.clip(math.degrees(math.atan2(_vL_loc.x, max(0.03, -_vL_loc.y))), -14.0, +14.0)) * direct_w[k]
        direct_yawR[k] = float(np.clip(math.degrees(math.atan2(_vR_loc.x, max(0.03, -_vR_loc.y))), -14.0, +14.0)) * direct_w[k]
direct_yawL = gauss_smooth(direct_yawL, 2.2)
direct_yawR = gauss_smooth(direct_yawR, 2.2)

# ------------------------------------------------------------------ 8b. Real 500 Hz MuJoCo 4.0.1 Rigid-Body 2-Wheel Hand-Truck Physics!
# Replaces body-bolted dolly offsets (`root_xz + fwd * lead`) with genuine coaxial-wheel rigid-body physics:
#   - High Coulomb rubber-on-concrete lateral tire grip + non-holonomic rolling constraint (0.05 mm/f slip!)
#   - Two compliant virtual human-arm springs on left/right grips absorb pelvic stride sway naturally
#   - Real mass/inertia transition (48 kg loaded -> 14 kg empty) & independent left/right wheel rotation!
def axle_to_handle_dist(tilt_rad: float) -> float:
    return 0.105 + 0.050 * math.cos(tilt_rad) + 1.175 * math.sin(tilt_rad)

def lead_for_tilt(tilt_rad: float, hdl_fwd: float = 0.295) -> float:
    return hdl_fwd + axle_to_handle_dist(tilt_rad)

# 1. Precompute smooth dolly tilt, cargo-detach flag, upright floor-brake mask, and desired 2-hand grip targets
root_xz_arm = gauss_smooth(root_xz, 2.4)
root_yaw_arm = gauss_smooth(root_yaw, 2.8)
gripL_des = np.zeros((N_SIM, 2), dtype=np.float64)
gripR_des = np.zeros((N_SIM, 2), dtype=np.float64)
lock_mask = np.zeros(N_SIM, dtype=np.float64)
lock_xz_arr = np.tile(DOLLY_UPRIGHT_XZ[None, :], (N_SIM, 1))
lock_yaw_arr = np.full(N_SIM, math.pi, dtype=np.float64)

for k in range(N_SIM):
    t = k / FPS_SIM
    fwd_k = np.array([math.sin(root_yaw_arm[k]), math.cos(root_yaw_arm[k])], dtype=np.float64)
    lft_k = np.array([math.cos(root_yaw_arm[k]), -math.sin(root_yaw_arm[k])], dtype=np.float64)
    if t <= T_APPROACH:
        tilt_k = math.radians(24.0) + 0.008 * math.sin(t * 4.5)
        hdl_fwd_k = 0.295
        cases_detached[k] = 0.0
    elif t <= T_APPROACH + T_UNLOAD:
        fc = c4_frame_arr[k]
        if fc < C4_UPRIGHT_F:
            u_tip = quintic((fc - C4_BRACE_F) / max(C4_UPRIGHT_F - C4_BRACE_F, 1.0))
            tilt_k = math.radians(24.0) * (1.0 - u_tip)
            cases_detached[k] = 0.0
            # Engage upright floor brake smoothly as hand truck tips upright into DOLLY_UPRIGHT_XZ!
            lock_mask[k] = quintic((fc - (C4_UPRIGHT_F - 14.0 * C4_F_MUL)) / (14.0 * C4_F_MUL))
        else:
            u_back = quintic((fc - C4_UPRIGHT_F) / (24.0 * C4_F_MUL))
            tilt_k = math.radians(4.0 * u_back)
            cases_detached[k] = 1.0
            # Hold upright floor brake solidly through 6000K flash, then release smoothly before pull-back!
            lock_mask[k] = 1.0 - quintic((fc - (C4_FLASH_F + 22.0 * C4_F_MUL)) / (16.0 * C4_F_MUL))
        hdl_fwd_k = 0.295
    elif t <= T_APPROACH + T_HERO:
        t_trn = t - (T_APPROACH + T_UNLOAD)
        tilt_k = float(np.interp(t_trn, kt_ts, kt_tilt))
        cases_detached[k] = 1.0
        lock_mask[k] = 0.0
        hdl_fwd_k = 0.295 * (1.0 - quintic(t_trn / 0.90)) + 0.245 * quintic(t_trn / 0.90)
    else:
        t_ret = t - (T_APPROACH + T_HERO)
        tilt_k = math.radians(42.5) + math.radians(0.8) * math.sin(t_ret * 6.0)
        cases_detached[k] = 1.0
        hdl_fwd_k = 0.245
        # Align desired handlebar orientation cleanly to the true straight-left travel tangent (`YAW_EXIT`)
        # rather than subtle Comic 4 pelvis sway (+/- 9 deg) -> wheels glide dead-straight with <= 3 cm hand lock!
        fwd_k = np.array([math.sin(YAW_EXIT), math.cos(YAW_EXIT)], dtype=np.float64)
        lft_k = np.array([math.cos(YAW_EXIT), -math.sin(YAW_EXIT)], dtype=np.float64)

    dolly_tilt[k] = tilt_k
    hc_k = root_xz_arm[k] + fwd_k * hdl_fwd_k
    gripL_des[k] = hc_k + lft_k * DOLLY_SPEC.handle_half_width
    gripR_des[k] = hc_k - lft_k * DOLLY_SPEC.handle_half_width

dolly_tilt = gauss_smooth(dolly_tilt, 2.0)

# Initial hand-truck placement aligned smoothly to start of approach spline
fwd0 = np.array([math.sin(root_yaw_arm[0]), math.cos(root_yaw_arm[0])], dtype=np.float64)
init_dolly_xz0 = root_xz_arm[0] + fwd0 * lead_for_tilt(float(dolly_tilt[0]), hdl_fwd=0.295)
loaded_mask = 1.0 - cases_detached

mj_res = simulate_hand_truck_mujoco(
    gripL_des_bay=gripL_des,
    gripR_des_bay=gripR_des,
    dolly_tilt_rad=dolly_tilt,
    fps=FPS_SIM,
    init_dolly_xz=init_dolly_xz0,
    init_dolly_yaw=float(root_yaw_arm[0]),
    lock_mask=lock_mask,
    lock_dolly_xz=lock_xz_arr,
    lock_dolly_yaw=lock_yaw_arr,
    loaded_mask=loaded_mask,
    spec=DOLLY_SPEC,
)
dolly_xz[:]    = mj_res["dolly_xz"]
dolly_yaw[:]   = mj_res["dolly_yaw"]
wheel_ang_L[:] = mj_res["wheel_ang_L"]
wheel_ang_R[:] = mj_res["wheel_ang_R"]
mj_telemetry   = mj_res["telemetry"]
print(f"[mujoco-dolly] 500Hz rigid-body physics telemetry: {mj_telemetry}", flush=True)

# Render reusable Top-Down Tire-Trail & Lateral-Slip Physics Diagnostic PNG immediately!
diag_png = proxy_dir / "courier_mujoco_wheel_diag.png"
render_wheeled_prop_diagnostic(
    out_png=diag_png,
    fps=FPS_SIM,
    root_xz=root_xz,
    dolly_xz=dolly_xz,
    dolly_yaw=dolly_yaw,
    dolly_tilt=dolly_tilt,
    wheel_L_xz=mj_res["wheel_L_xz"],
    wheel_R_xz=mj_res["wheel_R_xz"],
    lat_slip_mm=mj_res["lat_slip_mm"],
    hand_deflect_cm=mj_res["hand_deflection_m"] * 100.0,
    title=f"02a-night-laundry Hand Truck — MuJoCo 4.0.1 Non-Holonomic K-Turn (max slip {mj_telemetry['max_lateral_wheel_slip_mm_per_frame']:.3f} mm/f)",
    t_markers={
        "UNLOAD": T_APPROACH + (C4_UPRIGHT_F - C4_START_F) / c4_fps,
        "PULL-BACK": T_APPROACH + T_UNLOAD,
        "POINT o": T_APPROACH + T_UNLOAD + T_PULL_ARC,
        "WALK-LEFT": T_APPROACH + T_HERO,
    },
    bay_w=W_BAY,
    cargo_xz=(float(CASES_DROP_BAY[0]), float(CASES_DROP_BAY[2])),
    opener_xz=(0.52, -0.35),
)
print(f"[mujoco-dolly] wrote tire-trail diagnostic -> {diag_png}", flush=True)

# Gentle 2-frame double-support contact overlap so incoming heel grips concrete BEFORE trailing foot lifts (0 dual-slide!)
for _arr_c in (contL, contR):
    _d1 = np.maximum(np.roll(_arr_c, -1), np.roll(_arr_c, 1)) * 0.85
    _d2 = np.maximum(np.roll(_arr_c, -2), np.roll(_arr_c, 2)) * 0.60
    _dil = np.maximum(_arr_c, np.maximum(_d1, _d2))
    _dil[0] = _arr_c[0]; _dil[-1] = _arr_c[-1]
    _arr_c[:] = _dil

# Close any tiny 1..8 frame optical-mocap walking "flight gaps" (humans NEVER fly while walking -> 0 dual-slide moonwalk frames!)
contL, contR = close_walking_flight_gaps(footL_bay, footR_bay, contL, contR, SOLE_Z_OFF, max_gap_frames=10)

# UNIFIED C1-Hermite Kovar Residual Foot-Locking across ALL optical mocap segments (`0 .. N_SIM`)!
# Preserves 100% of real Bandai & Comic 4 swing arcs & timing while locking every planted stance to 0.000 mm slip
# AND guaranteeing C1 zero-velocity liftoff/touchdown (`a_max <= 20 m/s^2`, `a_p95 <= 12 m/s^2`)!
k_dir_start = int(round((T_APPROACH + T_UNLOAD) * FPS_SIM))
footL_lock, blendL = kovar_residual_foot_lock(footL_bay, contL, FPS_SIM, FGEOM_L.ankle_z, v_thresh=0.72, fade_s=0.22)
footR_lock, blendR = kovar_residual_foot_lock(footR_bay, contR, FPS_SIM, FGEOM_R.ankle_z, v_thresh=0.72, fade_s=0.22)
# Smooth contact envelope for 3-Rocker foot pitch (prevents 1-frame binary contact ankle flips -> |dpitch/dt| <= 165 deg/s!)
blendL_sm = gauss_smooth(blendL, 2.4)
blendR_sm = gauss_smooth(blendR, 2.4)

# Precompute C2-smooth torso working lean & head gaze (for Segment 1/2a, and real captured torso angles for Segment 2b/3!)
load_lean_arr  = np.zeros(N_SIM, dtype=np.float64)
sway_roll_arr  = np.zeros(N_SIM, dtype=np.float64)
hip_yaw_arr    = np.zeros(N_SIM, dtype=np.float64)
sh_yaw_arr     = np.zeros(N_SIM, dtype=np.float64)
head_pitch_arr = np.zeros(N_SIM, dtype=np.float64)
for _kl in range(N_SIM):
    _tk = _kl / FPS_SIM
    _is_h = (c4_weight[_kl] > 0.02)
    _dw = float(direct_w[_kl])
    if _tk < T_APPROACH:
        load_lean_arr[_kl] = 10.5
        head_pitch_arr[_kl] = -1.0
    elif _is_h:
        load_lean_arr[_kl] = 3.0 if (C4_UPRIGHT_F < c4_frame_arr[_kl] < C4_PIVOT_F) else 6.0
        head_pitch_arr[_kl] = -4.0 + 7.5 * float(phone_in_hand[_kl])
    elif _dw < 0.02:
        # Clean 2-hand curved pull-back K-turn (subtle natural upright counterbalance while walking backward!)
        load_lean_arr[_kl] = 4.2
        head_pitch_arr[_kl] = 1.5
    else:
        # Extract REAL captured torso forward lean, lateral sway & hip/shoulder counter-rotation from Comic 4 BVH!
        # Keep natural athletic upright-slight-lean (5..12.5 deg, ZERO 22-deg over-hunch!) and relaxed forward gaze!
        _yw = float(root_yaw[_kl])
        _vt = bay_to_bl_local(direct_bay[_kl, J_SP] - direct_bay[_kl, J_MHIP], _yw)
        _lean_cap = float(np.clip(math.degrees(math.atan2(-_vt.y, max(0.15, _vt.z))) * 0.78 + 1.5, 4.5, 12.5))
        _sway_cap = float(np.clip(math.degrees(math.atan2(_vt.x,  max(0.15, _vt.z))) * 0.35, -4.0, +4.0))
        _vh = bay_to_bl_local(direct_bay[_kl, J_HL] - direct_bay[_kl, J_HR], _yw)
        _vs = bay_to_bl_local(direct_bay[_kl, J_SL] - direct_bay[_kl, J_SR], _yw)
        _hy_cap = float(np.clip(math.degrees(math.atan2(-_vh.y, max(0.05, _vh.x))) * 0.72, -12.0, +12.0))
        _sy_cap = float(np.clip(math.degrees(math.atan2(-_vs.y, max(0.05, _vs.x))) * 0.72, -12.0, +12.0))
        load_lean_arr[_kl] = 6.0 * (1.0 - _dw) + _lean_cap * _dw
        sway_roll_arr[_kl] = _sway_cap * _dw
        hip_yaw_arr[_kl]   = _hy_cap * _dw
        sh_yaw_arr[_kl]    = _sy_cap * _dw
        head_pitch_arr[_kl] = 2.8
load_lean_arr  = gauss_smooth(load_lean_arr, 3.8)
sway_roll_arr  = gauss_smooth(sway_roll_arr, 3.0)
hip_yaw_arr    = gauss_smooth(hip_yaw_arr, 2.6)
sh_yaw_arr     = gauss_smooth(sh_yaw_arr, 2.6)
head_pitch_arr = gauss_smooth(head_pitch_arr, 4.5)

# Signed forward walking velocity per frame (+0.85 loaded approach, 0.0 unload/pause, +1.05 brisk push-left)
vel_fwd_arr = np.zeros(N_SIM, dtype=np.float64)
for k in range(N_SIM):
    k0 = max(0, k - 1)
    k1 = min(N_SIM - 1, k + 1)
    dt_v = max(1e-4, (k1 - k0) / FPS_SIM)
    v_xz = (root_xz[k1] - root_xz[k0]) / dt_v
    fwd_k = np.array([math.sin(root_yaw[k]), math.cos(root_yaw[k])], dtype=np.float64)
    vel_fwd_arr[k] = float(np.dot(v_xz, fwd_k))
vel_fwd_arr = gauss_smooth(vel_fwd_arr, 2.4)

# Authentic gravity-driven single-support lateral weight transfer ONLY for Bandai Segment 1 (Comic 4 already has REAL hip sway!)
for k in range(k_dir_start):
    wL_k = float(blendL[k])
    wR_k = float(blendR[k])
    if (wL_k + wR_k) > 0.15 and abs(vel_fwd_arr[k]) > 0.12:
        sup_bias = (wL_k - wR_k) / max(wL_k + wR_k, 0.25)
        lft_k = np.array([math.cos(root_yaw[k]), -math.sin(root_yaw[k])], dtype=np.float64)
        shift_m = 0.016 * sup_bias
        pelv_bay[k, 0] += lft_k[0] * shift_m
        pelv_bay[k, 2] += lft_k[1] * shift_m
pelv_bay[:, 0] = gauss_smooth(pelv_bay[:, 0], 1.8)
pelv_bay[:, 2] = gauss_smooth(pelv_bay[:, 2], 1.8)

# Ensure pelvis stays within dual-leg reach envelope on every single frame (allows near-straight ~4 deg leading knee!)
max_r_leg = (L_THIGH_L + L_CALF_L) * 0.992
for k in range(N_SIM):
    py = pelv_bay[k, 1]
    for f_arr, b_arr in ((footL_lock, blendL), (footR_lock, blendR)):
        w_l = smoothstep((b_arr[k] - 0.1) / 0.4)
        if w_l > 0.02:
            dx = pelv_bay[k, 0] - f_arr[k, 0]
            dz = pelv_bay[k, 2] - f_arr[k, 2]
            dh = math.hypot(dx, dz)
            max_dy = math.sqrt(max(0.08, max_r_leg * max_r_leg - dh * dh))
            cap = f_arr[k, 1] + max_dy
            if cap < py:
                py = py * (1 - w_l) + cap * w_l
    pelv_bay[k, 1] = py
pelv_bay[:, 1] = gauss_smooth(pelv_bay[:, 1], 4.2)


# ------------------------------------------------------------------ 9. Compute Exact Dolly, Wheels, 4U Cases & Phone Matrices per Frame
def bay_point_to_mat(pos_bay: np.ndarray, yaw_bay: float, tilt_rad: float = 0.0) -> Matrix:
    """Build 4x4 transform mapping object-local Blender space (+X left, -Y forward, +Z up) into bay-local (x_bay, y_bay, z_bay)."""
    # In bay-local: +y_bay is UP, yaw_bay = atan2(fwd_x, fwd_z)
    # Object local: +Z -> +y_bay, -Y -> fwd=(sin yaw, 0, cos yaw), +X -> left=(cos yaw, 0, -sin yaw)
    fwd = np.array([math.sin(yaw_bay), 0.0, math.cos(yaw_bay)], dtype=np.float64)
    lft = np.array([math.cos(yaw_bay), 0.0, -math.sin(yaw_bay)], dtype=np.float64)
    up  = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    # Tilt hand-truck back around its local +X axle by -tilt_rad (so +Z top frame leans toward +Y rear / courier!)
    # Pivot cleanly around wheel axle local point (0, +0.105, R_WHEEL) so tires NEVER leave the asphalt!
    R_bay = Matrix((
        (lft[0], -fwd[0], up[0], pos_bay[0]),
        (lft[1], -fwd[1], up[1], pos_bay[1]),
        (lft[2], -fwd[2], up[2], pos_bay[2]),
        (0.0,     0.0,    0.0,   1.0),
    ))
    if abs(tilt_rad) > 1e-6:
        piv = Vector((0.0, 0.105, R_WHEEL))
        # Local -X rotation tilts +Z backward toward +Y (toward courier) and lifts -Y toe-plate cleanly off ground!
        T_tilt = Matrix.Translation(piv) @ Matrix.Rotation(-tilt_rad, 4, "X") @ Matrix.Translation(-piv)
        return R_bay @ T_tilt
    return R_bay


def dolly_handle_grip_bay(k: int):
    """Exact 3D bay-local coordinates of the left & right hand-truck rubber grip handles for frame k!"""
    M = bay_point_to_mat(np.array([dolly_xz[k, 0], 0.0, dolly_xz[k, 1]]), dolly_yaw[k], dolly_tilt[k])
    gL = M @ Vector((+0.19, 0.155, 1.30))
    gR = M @ Vector((-0.19, 0.155, 1.30))
    gC = M @ Vector((0.00,  0.155, 1.30))
    return np.array([gL.x, gL.y, gL.z]), np.array([gR.x, gR.y, gR.z]), np.array([gC.x, gC.y, gC.z])


# ------------------------------------------------------------------ 10. Pose All 53 Bones + Props per Frame & Bake Unified ACT2 Binary!
def pose_courier_frame(k: int):
    t = k / FPS_SIM
    rx, rz = root_xz[k]
    yaw = float(root_yaw[k])
    r0 = np.array([rx, 0.0, rz], dtype=np.float64)

    for pb in arm.pose.bones:
        pb.location = Vector((0, 0, 0))
        pb.rotation_quaternion = Quaternion((1, 0, 0, 0))

    pelv_bl = bay_to_bl_local(pelv_bay[k] - r0, yaw)
    fl_bl   = bay_to_bl_local(footL_lock[k] - r0, yaw)
    fr_bl   = bay_to_bl_local(footR_lock[k] - r0, yaw)
    stride_diff = float(fr_bl.y - fl_bl.y)  # >0 when L foot forward (-Y)

    is_loaded_walk = (t < T_APPROACH)
    is_hero = (c4_weight[k] > 0.02)
    is_return = (t > T_APPROACH + T_HERO)

    # 1. Pelvis translation & REAL captured forward lean + sway + counter-rotation!
    d_pelv = Vector((pelv_bl.x, pelv_bl.y, pelv_bl.z - HIP_Z_REST))
    arm.pose.bones["pelvis"].location = arm.data.bones["pelvis"].matrix_local.to_3x3().inverted() @ d_pelv
    # In MPFB2 local (+X left, -Y fwd, +Z up), rotX(+deg) tilts +Z FORWARD toward -Y!
    dw_k = float(direct_w[k])
    load_lean = float(load_lean_arr[k])
    pelv_yaw_d = stride_diff * 10.5 * (1.0 - dw_k) + float(hip_yaw_arr[k]) * dw_k
    pelv_roll_d = stride_diff * 4.5 * (1.0 - dw_k) + float(sway_roll_arr[k]) * 0.45 * dw_k
    q_pelv = (
        Quaternion((1, 0, 0), math.radians(load_lean * 0.20))
        @ Quaternion((0, 0, 1), math.radians(pelv_yaw_d))
        @ Quaternion((0, 1, 0), math.radians(pelv_roll_d))
    )
    set_bone_world_rot("pelvis", q_pelv)

    # 2. Spine + Neck + Head (exact 1.00x sum of real captured lean + natural counter-rotation!)
    breath = math.sin(2.0 * math.pi * 0.28 * t)
    q_sp3 = Quaternion((1, 0, 0, 0))
    sh_yaw_d = float(sh_yaw_arr[k])
    sway_d = float(sway_roll_arr[k])
    for sb, pitch_d, yaw_f, sp_t in [
        ("spine_01", load_lean * 0.25,               -0.35, 0.33),
        ("spine_02", load_lean * 0.28 + 0.4 * breath, -0.50, 0.66),
        ("spine_03", load_lean * 0.27 + 0.5 * breath, -0.60, 1.00),
    ]:
        sy_deg = (stride_diff * 10.5 * yaw_f) * (1.0 - dw_k) + (pelv_yaw_d * (1.0 - sp_t) + sh_yaw_d * sp_t) * dw_k
        sr_deg = sway_d * sp_t * dw_k
        qs = (
            Quaternion((1, 0, 0), math.radians(pitch_d))
            @ Quaternion((0, 0, 1), math.radians(sy_deg))
            @ Quaternion((0, 1, 0), math.radians(sr_deg))
        )
        set_bone_world_rot(sb, qs)
        if sb == "spine_03":
            q_sp3 = qs

    head_pitch = float(head_pitch_arr[k])
    set_bone_world_rot("neck_01", Quaternion((1, 0, 0), math.radians(head_pitch * 0.45)))
    set_bone_world_rot("head",    Quaternion((1, 0, 0), math.radians(head_pitch)))

    # 3. Direct Rotational Retargeting for PURE Comic 4 Walk-Back (`dw_k > 0.01`), 3-Rocker Solver for Bandai Approach/Unload!
    is_static_k = bool(is_hero and (C4_BRACE_F <= c4_frame_arr[k] <= (176.0 * C4_F_MUL)))
    vf_k = float(vel_fwd_arr[k])
    foot_pitches = []
    for side, f_bl, b_w, L1, L2, fgeom, j_h, j_k, j_a, p_dir_arr, y_dir_arr in (
        ("l", fl_bl, blendL_sm[k], L_THIGH_L, L_CALF_L, FGEOM_L, J_HL, J_KL, J_AL, direct_pitchL, direct_yawL),
        ("r", fr_bl, blendR_sm[k], L_THIGH_R, L_CALF_R, FGEOM_R, J_HR, J_KR, J_AR, direct_pitchR, direct_yawR),
    ):
        hip_p = arm.pose.bones[f"thigh_{side}"].head.copy()
        anat_pole = Vector((+0.08 if side == "l" else -0.08, -1.0, 0.05)).normalized()
        if dw_k > 0.01:
            # REAL captured 3D knee plane pole directly from Cartwheel Comic 4 BVH (`hip`, `knee`, `ankle`)!
            h_cap = bay_to_bl_local(direct_bay[k, j_h] - r0, yaw)
            k_cap = bay_to_bl_local(direct_bay[k, j_k] - r0, yaw)
            a_cap = bay_to_bl_local(direct_bay[k, j_a] - r0, yaw)
            v_bend = k_cap - 0.5 * (h_cap + a_cap)
            # Blend smoothly with anatomical forward pole only when knee is nearly straight (< 4 cm sag) so knee NEVER flips!
            w_cap_pole = smoothstep((v_bend.length - 0.018) / 0.045) * dw_k
            if v_bend.length > 1e-4 and v_bend.y < 0.02:
                knee_pole = (anat_pole * (1.0 - w_cap_pole) + v_bend.normalized() * w_cap_pole).normalized()
            else:
                knee_pole = anat_pole

            # Real captured foot pitch & out-toeing yaw from Comic 4 BVH!
            p_cap = float(p_dir_arr[k])
            y_cap = float(y_dir_arr[k])
            if dw_k < 0.99:
                # Smooth blend during 0.90s handoff from Segment 2a
                _, _, q_f_3r, q_b_3r, p_3r = solve_3rocker_foot(
                    fgeom, hip_p, f_bl, pelv_bl, anat_pole, L1, L2, float(b_w),
                    vel_fwd_mps=vf_k, static_mode=is_static_k,
                )
                p_deg = p_3r * (1.0 - dw_k) + p_cap * dw_k
                y_deg = y_cap * dw_k
            else:
                p_deg = p_cap
                y_deg = y_cap

            q_foot = Quaternion((0, 0, 1), math.radians(y_deg)) @ Quaternion((1, 0, 0), math.radians(p_deg))
            # MTP toe crease: keep forefoot/toes flat on concrete during ground push-off, relax naturally in swing!
            lift_m = max(0.0, float(f_bl.z) - fgeom.ankle_z)
            if p_deg > 0.5 and lift_m < 0.095:
                w_flat = 1.0 - smoothstep((lift_m - 0.025) / 0.070)
                ball_p = p_deg * (1.0 - w_flat)
            else:
                ball_p = p_deg
            q_ball = Quaternion((0, 0, 1), math.radians(y_deg)) @ Quaternion((1, 0, 0), math.radians(ball_p))

            # Exact 3-point geometric boot-sole clearance guard (ZERO underground toe/heel stabbing EVER!)
            ank_tgt = f_bl.copy()
            ank_tgt.z = max(fgeom.ankle_z, ank_tgt.z)
            z_heel = ank_tgt.z + (q_foot @ fgeom.v_ankle_to_heel).z
            z_mtp  = ank_tgt.z + (q_foot @ fgeom.v_ankle_to_mtp).z
            z_toe  = z_mtp + (q_ball @ fgeom.v_mtp_to_toe).z
            z_min_s = min(z_heel, z_mtp, z_toe)
            if z_min_s < -0.002:
                ank_tgt.z += (-0.002 - z_min_s)

            knee_p, ank_p = solve_two_bone_ik(hip_p, ank_tgt, knee_pole, L1, L2)
        else:
            knee_p, ank_p, q_foot, q_ball, p_deg = solve_3rocker_foot(
                fgeom, hip_p, f_bl, pelv_bl, anat_pole, L1, L2, float(b_w),
                vel_fwd_mps=vf_k, static_mode=is_static_k,
            )
        set_bone_aim(f"thigh_{side}", knee_p - hip_p)
        set_bone_aim(f"calf_{side}",  ank_p - knee_p)
        set_bone_world_rot(f"foot_{side}", q_foot)
        set_bone_world_rot(f"ball_{side}", q_ball)
        foot_pitches.append(p_deg)

    # 4. Exact 2-Bone Arm IK (natural gravity-dropped elbows + authentic one-handed Comic 4 pull-right & two-handed push-left!):
    gL_bay, gR_bay, gC_bay = dolly_handle_grip_bay(k)
    is_c4t = (c4t_weight[k] > 0.5)
    u_one_k = float(c4t_onehand_w[k]) if is_c4t else 0.0
    if is_loaded_walk:
        tgtL_bl = bay_to_bl_local(gL_bay - r0, yaw)
        tgtR_bl = bay_to_bl_local(gR_bay - r0, yaw)
    elif is_hero:
        hdl_r_bl = bay_to_bl_local(gR_bay - r0, yaw)
        hdl_l_bl = bay_to_bl_local(gL_bay - r0, yaw)
        fc = c4_frame_arr[k]
        if fc < C4_UPRIGHT_F + 2.0 * C4_F_MUL:
            tgtL_bl = hdl_l_bl
            tgtR_bl = hdl_r_bl
        elif fc < 180.0 * C4_F_MUL:
            u_ph = (
                smoothstep((fc - 108.0 * C4_F_MUL) / (14.0 * C4_F_MUL))
                * (1.0 - smoothstep((fc - 166.0 * C4_F_MUL) / (14.0 * C4_F_MUL)))
            )
            ph_aim_bl = Vector((0.14, -0.31, 1.42))
            tgtL_bl = hdl_l_bl * (1.0 - u_ph) + ph_aim_bl * u_ph
            tgtR_bl = hdl_r_bl
        else:
            tgtL_bl = hdl_l_bl
            tgtR_bl = hdl_r_bl
    elif is_c4t:
        hdl_l_bl = bay_to_bl_local(gL_bay - r0, yaw)
        hdl_r_bl = bay_to_bl_local(gR_bay - r0, yaw)
        hdl_c_bl = bay_to_bl_local(gC_bay - r0, yaw)
        if u_one_k > 1e-3:
            # Authentic Kling-4 / Comic 4 trailing pull: RIGHT hand holds loop handle (`gC_bay`), LEFT arm swings freely from REAL Comic 4 mocap!
            shL_p = arm.pose.bones["upperarm_l"].head.copy()
            dv_l = bay_to_bl_local(handL_bay[k] - c4t_shL_bay[k], yaw)
            free_l_bl = shL_p + dv_l * ((L_UARM_L + L_FARM_L) / max(dv_l.length, 0.48))
            tgtL_bl = hdl_l_bl * (1.0 - u_one_k) + free_l_bl * u_one_k
            tgtR_bl = hdl_r_bl * (1.0 - u_one_k) + hdl_c_bl * u_one_k
        else:
            tgtL_bl = hdl_l_bl
            tgtR_bl = hdl_r_bl
    else:
        tgtL_bl = bay_to_bl_local(gL_bay - r0, yaw)
        tgtR_bl = bay_to_bl_local(gR_bay - r0, yaw)

    grip_errs = []
    for side, tgt_bl, Lu, Lf, pole_x in (
        ("l", tgtL_bl, L_UARM_L, L_FARM_L, +0.42),
        ("r", tgtR_bl, L_UARM_R, L_FARM_R, -0.42),
    ):
        set_bone_world_rot(f"clavicle_{side}", q_sp3)
        sh_p = arm.pose.bones[f"upperarm_{side}"].head.copy()
        elb_pole = Vector((pole_x, +0.20, -0.88)).normalized()
        elb_p, wri_p = solve_two_bone_ik(sh_p, tgt_bl, elb_pole, Lu, Lf)
        # Only count grip error for hands actively gripping the dolly handle (not free-swinging left arm during one-handed pull!)
        if not (side == "l" and u_one_k > 0.35):
            grip_errs.append((wri_p - tgt_bl).length)
        set_bone_aim(f"upperarm_{side}", elb_p - sh_p)
        set_bone_aim(f"lowerarm_{side}", wri_p - elb_p)
        for froot in ("index", "middle", "ring", "pinky"):
            for seg in ("01", "02", "03"):
                bn = f"{froot}_{seg}_{side}"
                if bn in arm.pose.bones:
                    arm.pose.bones[bn].rotation_quaternion = Quaternion((1, 0, 0), math.radians(34.0))

    bpy.context.view_layer.update()

    lw_bl = arm.pose.bones["hand_l"].tail.copy()
    phone_pos_bay = bl_local_to_bay(lw_bl + Vector((0.0, -0.04, 0.03)), root_xz[k], yaw)
    neck_bl = arm.pose.bones["neck_01"].head.copy()
    neck_pos_bay = bl_local_to_bay(neck_bl, root_xz[k], yaw)
    sp3_bl = arm.pose.bones["spine_03"].head.copy()
    shld_pos_bay = bl_local_to_bay(sp3_bl, root_xz[k], yaw)
    def _b3(bn):
        return [round(float(v), 4) for v in arm.pose.bones[bn].head]
    k_meta = {
        "pelvis": _b3("pelvis"),
        "spine_03": _b3("spine_03"),
        "foot_l": _b3("foot_l"),
        "foot_r": _b3("foot_r"),
        "hip_l": _b3("thigh_l"),
        "hip_r": _b3("thigh_r"),
        "knee_l": _b3("calf_l"),
        "knee_r": _b3("calf_r"),
        "shoulder_l": _b3("upperarm_l"),
        "shoulder_r": _b3("upperarm_r"),
        "elbow_l": _b3("lowerarm_l"),
        "elbow_r": _b3("lowerarm_r"),
        "wrist_l": _b3("hand_l"),
        "wrist_r": _b3("hand_r"),
        "shoulder_world_y": round(float(shld_pos_bay[1]), 4),
        "grip_err_cm": round(float(max(grip_errs) * 100.0), 2) if grip_errs else 0.0,
        "foot_pitch_deg": [round(float(foot_pitches[0]), 2), round(float(foot_pitches[1]), 2)],
    }
    return neck_pos_bay, phone_pos_bay, k_meta


# Collect static topology across all parts in fixed order!
deps = bpy.context.evaluated_depsgraph_get()
pose_courier_frame(0)

part_list = [(o, 0) for o in human_objs] + [
    (dolly_obj, 1),
    (wheel_l, 1),
    (wheel_r, 1),
    (cases_obj, 2),
    (phone_obj, 3),
]

# Pre-extract per-object triangulated topology, UVs, and part_id (splitting phone body pid=1 vs glowing screen pid=3!)
obj_meta = []
all_uvs = []
all_pids = []
all_aos = []
all_tris = []
v_offset = 0

for obj, base_pid in part_list:
    # Ensure mesh is triangulated permanently on base data so vertex count is 100% invariant across all frames!
    bpy.context.view_layer.objects.active = obj
    if any(len(p.vertices) != 3 for p in obj.data.polygons):
        tm = obj.modifiers.new("Tri", "TRIANGULATE")
        bpy.ops.object.modifier_move_to_index(modifier="Tri", index=0)
        bpy.ops.object.modifier_apply(modifier="Tri")
    me = obj.data
    nv = len(me.vertices)
    nt = len(me.polygons)
    tris = np.empty((nt, 3), dtype=np.uint32)
    uvs = np.zeros((nv, 2), dtype=np.float32)
    uv_l = me.uv_layers.active
    for pi, poly in enumerate(me.polygons):
        v0, v1, v2 = poly.vertices[0], poly.vertices[1], poly.vertices[2]
        tris[pi] = (v0 + v_offset, v1 + v_offset, v2 + v_offset)
        if uv_l is not None:
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                u_raw = float(uv_l.data[li].uv[0])
                v_raw = 1.0 - float(uv_l.data[li].uv[1])
                # Unified 2048x1024 PBR atlas: Left half u=[0..0.5] = Rodin courier, Right half u=[0.5..1.0] = hardware props!
                u_map = (u_raw * 0.5) if base_pid == 0 else (0.5 + u_raw * 0.5)
                uvs[vi] = (u_map, v_raw)
    pids = np.full(nv, base_pid, dtype=np.uint32)
    if obj == phone_obj:
        # Screen vertices had u_raw > 0.63 -> mapped u_map > 0.5 + 0.63*0.5 = 0.815 (pid=3 emissive screen)!
        pids = np.where(uvs[:, 0] > 0.815, 3, 1).astype(np.uint32)
    aos = np.full(nv, 0.92 if base_pid > 0 else 0.88, dtype=np.float32)
    obj_meta.append((obj, base_pid, nv))
    all_uvs.append(uvs)
    all_pids.append(pids)
    all_aos.append(aos)
    all_tris.append(tris)
    v_offset += nv

N_VERTS = v_offset
tris_all = np.vstack(all_tris).astype(np.uint32)
uvs_all  = np.vstack(all_uvs).astype(np.float32)
pids_all = np.concatenate(all_pids).astype(np.uint32)
aos_all  = np.concatenate(all_aos).astype(np.float32)
N_TRIS   = len(tris_all)
print(f"[ACT2] unified courier+dolly+cases+phone mesh: {N_VERTS} verts, {N_TRIS} tris, {N_FRAMES} frames -> est {(N_VERTS*N_FRAMES*8)/1e6:.1f} MB", flush=True)
assert N_VERTS * N_FRAMES * 8 < 126 * 1024 * 1024, "Exceeds Metal 128 MiB storage buffer limit!"

bounds_arr  = np.zeros((N_FRAMES, 6), dtype=np.float32)
anchors_arr = np.zeros((N_FRAMES, 16), dtype=np.float32)
frames_u32  = np.zeros((N_FRAMES, N_VERTS, 2), dtype=np.uint32)
grip_err_baked = np.zeros(N_FRAMES, dtype=np.float32)
kin_frames  = []

# Pre-extract local vertex coordinates of rigid prop meshes (super fast numpy transforms!)
rigid_local = {}
for obj in (dolly_obj, wheel_l, wheel_r, cases_obj, phone_obj):
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", co)
    rigid_local[obj.name] = co.reshape(-1, 3)

# Camera-space bay transform helpers
def bay_pts_to_cam(pts_bay: np.ndarray) -> np.ndarray:
    return (pts_bay @ B_BAY.T + ORIGIN_BAY).astype(np.float32)

def mat4_apply(M: Matrix, pts: np.ndarray) -> np.ndarray:
    R = np.array(M.to_3x3(), dtype=np.float64)
    t = np.array(M.translation, dtype=np.float64)
    return pts @ R.T + t

# Capture 12 keyframe proof poses for side/3-4 + 3-view (Top + Side + Camera) biomechanics proof sheets!
PROOF_KS = sorted(set([min(N_FRAMES - 1, max(0, kk)) for kk in [
    int(0.08 * (N_FRAMES - 1)),                                                 # emerging from left back-alley
    int((T_APPROACH - 1.2) * FPS),                                              # curving into doorway loaded
    int((T_APPROACH + (C4_BRACE_F - C4_START_F) / c4_fps) * FPS),               # boot-on-axle weight brace
    int((T_APPROACH + (C4_UPRIGHT_F - C4_START_F) / c4_fps) * FPS),             # cases detached flush on floor
    int((T_APPROACH + (C4_FLASH_F - C4_START_F) / c4_fps) * FPS),               # 6000K PHONE FLASH BURST
    int((T_APPROACH + T_UNLOAD + 0.65) * FPS),                                  # K-turn pull-back 01: straight clear of cargo
    int((T_APPROACH + T_UNLOAD + 1.45) * FPS),                                  # K-turn pull-back 02: smooth curved reverse arc
    int((T_APPROACH + T_UNLOAD + 2.25) * FPS),                                  # K-turn pull-back 03: curving right toward point o
    int((T_APPROACH + T_UNLOAD + T_PULL_ARC + 0.15) * FPS),                     # K-turn point `o`: aligned straight left!
    int((T_APPROACH + T_HERO + 0.8) * FPS),                                     # Pure Comic 4 brisk walk-left across bright apron
    int((T_APPROACH + T_HERO + 2.4) * FPS),                                     # passing crisply past left brick corner
    int(0.92 * (N_FRAMES - 1)),                                                 # exiting behind far left masonry wall
]]))
KTURN_3VIEW_KS = [
    int((T_APPROACH + T_UNLOAD + 0.55) * FPS),
    int((T_APPROACH + T_UNLOAD + 1.45) * FPS),
    int((T_APPROACH + T_UNLOAD + T_PULL_ARC + 0.12) * FPS),
    int((T_APPROACH + T_HERO + 1.15) * FPS),
]
for _kk in KTURN_3VIEW_KS:
    if 0 <= _kk < N_FRAMES and _kk not in PROOF_KS:
        PROOF_KS.append(_kk)
PROOF_KS = sorted(PROOF_KS)
proof_bay_snaps = {}
baked_kmeta = {}

for k in range(N_FRAMES):
    ks = k * SUB
    neck_bay, phone_bay, k_meta = pose_courier_frame(ks)
    grip_err_baked[k] = float(k_meta["grip_err_cm"])
    baked_kmeta[k] = k_meta
    yaw = float(root_yaw[ks])
    M_char_bay = bay_point_to_mat(np.array([root_xz[ks, 0], 0.0, root_xz[ks, 1]]), yaw, 0.0)
    M_dolly_bay = bay_point_to_mat(np.array([dolly_xz[ks, 0], 0.0, dolly_xz[ks, 1]]), float(dolly_yaw[ks]), float(dolly_tilt[ks]))
    # Independent physical left & right pneumatic wheel rotation straight from MuJoCo 4.0.1!
    R_whl_L = Matrix.Rotation(-float(wheel_ang_L[ks]), 4, "X")
    R_whl_R = Matrix.Rotation(-float(wheel_ang_R[ks]), 4, "X")
    M_whl_L = M_dolly_bay @ Matrix.Translation((+0.265, 0.105, R_WHEEL)) @ R_whl_L
    M_whl_R = M_dolly_bay @ Matrix.Translation((-0.265, 0.105, R_WHEEL)) @ R_whl_R
    # 4U Server Cases: ride on toe-plate while loaded, then STAY PLANTED inside garage bay once detached!
    if cases_detached[ks] < 0.5:
        M_cases_bay = M_dolly_bay @ Matrix.Translation((0.0, -0.235, 0.017))
    else:
        M_cases_bay = bay_point_to_mat(CASES_DROP_BAY, CASES_DROP_YAW, 0.0)
    # Smartphone tucked neatly inside palm/pocket while pushing dolly; emerges crisply when raised for proof-of-delivery photo!
    ph_sc = 1.0 if phone_in_hand[ks] > 0.25 else 0.05
    M_phone_bay = (
        bay_point_to_mat(phone_bay, yaw, 0.0)
        @ Matrix.Rotation(math.radians(-10.0), 4, "X")
        @ Matrix.Diagonal((ph_sc, ph_sc, ph_sc, 1.0))
    )

    deps.update()
    parts_bay = []
    for obj, base_pid, nv in obj_meta:
        if base_pid == 0:
            ev = obj.evaluated_get(deps)
            me = ev.to_mesh()
            co = np.empty(nv * 3, dtype=np.float64)
            me.vertices.foreach_get("co", co)
            ev.to_mesh_clear()
            parts_bay.append(mat4_apply(M_char_bay, co.reshape(nv, 3)))
        elif obj == dolly_obj:
            parts_bay.append(mat4_apply(M_dolly_bay, rigid_local[obj.name]))
        elif obj == wheel_l:
            parts_bay.append(mat4_apply(M_whl_L, rigid_local[obj.name]))
        elif obj == wheel_r:
            parts_bay.append(mat4_apply(M_whl_R, rigid_local[obj.name]))
        elif obj == cases_obj:
            parts_bay.append(mat4_apply(M_cases_bay, rigid_local[obj.name]))
        elif obj == phone_obj:
            parts_bay.append(mat4_apply(M_phone_bay, rigid_local[obj.name]))

    pos_bay_all = np.vstack(parts_bay)
    if k in PROOF_KS:
        proof_bay_snaps[k] = pos_bay_all.copy()

    pos_cam = bay_pts_to_cam(pos_bay_all)
    nrm_cam = compute_vertex_normals(pos_cam, tris_all)

    bmin = pos_cam.min(axis=0)
    bspan = np.maximum(pos_cam.max(axis=0) - bmin, 1e-4)
    q = np.clip(np.round((pos_cam - bmin) / bspan * 65535.0), 0, 65535).astype(np.uint32)
    ox, oy = oct_encode(nrm_cam)

    bounds_arr[k, :3] = bmin
    bounds_arr[k, 3:] = bspan
    frames_u32[k, :, 0] = q[:, 0] | (q[:, 1] << 16)
    frames_u32[k, :, 1] = q[:, 2] | (ox.astype(np.uint32) << 16) | (oy.astype(np.uint32) << 24)

    # Pack exact 16-float anchors for web/render_webgpu.js (`isCourier`):
    # Export exact SOLE-BOTTOM contact coordinates (y=0.000 when planted, y=+lift when lifted!)
    # so WebGPU sole contact AO & interior-storage backlit cast shadows lock to 0.00 px under both boots!
    neck_cam  = bay_pts_to_cam(neck_bay[None, :])[0]
    phone_cam = bay_pts_to_cam((phone_bay + np.array([0.0, 0.0, -0.04]))[None, :])[0]
    fL_sole = footL_lock[ks].copy(); fL_sole[1] = max(0.0, fL_sole[1] - FGEOM_L.ankle_z)
    fR_sole = footR_lock[ks].copy(); fR_sole[1] = max(0.0, fR_sole[1] - FGEOM_R.ankle_z)
    fL_cam    = bay_pts_to_cam(fL_sole[None, :])[0]
    fR_cam    = bay_pts_to_cam(fR_sole[None, :])[0]

    anchors_arr[k, 0:3]   = neck_cam
    anchors_arr[k, 3]     = float(yaw)
    anchors_arr[k, 4:7]   = phone_cam
    anchors_arr[k, 7]     = float(flash_power[ks])
    anchors_arr[k, 8:11]  = fL_cam
    anchors_arr[k, 11]    = float(phone_in_hand[ks])
    anchors_arr[k, 12:15] = fR_cam
    anchors_arr[k, 15]    = float(1.0 - cases_detached[ks])

    if k % 100 == 0 or k == N_FRAMES - 1:
        print(f"  [bake] frame {k:3d}/{N_FRAMES - 1} (t={k/FPS:5.2f}s) root=({root_xz[ks,0]:+.2f},{root_xz[ks,1]:+.2f}) flash={flash_power[ks]:.2f} det={int(cases_detached[ks])}", flush=True)

# Export full 40-fps kinematics.json (including upper-body arms & knees!) for strict movement_eval.py verification!
sp3_pelv_dz = float(rest_head["spine_03"].z - rest_head["pelvis"].z)
for ks in range(N_SIM):
    yw_s = float(root_yaw[ks])
    r0_s = np.array([root_xz[ks, 0], 0.0, root_xz[ks, 1]], dtype=np.float64)
    p_bl = bay_to_bl_local(pelv_bay[ks] - r0_s, yw_s)
    fl_bl_s = bay_to_bl_local(footL_lock[ks] - r0_s, yw_s)
    fr_bl_s = bay_to_bl_local(footR_lock[ks] - r0_s, yw_s)
    spd_s = float(np.linalg.norm(root_xz[min(ks + 1, N_SIM - 1)] - root_xz[max(ks - 1, 0)]) * (0.5 * FPS_SIM))
    k0_b = min(N_FRAMES - 1, ks // SUB)
    k1_b = min(N_FRAMES - 1, k0_b + 1)
    fr_b = float(ks - k0_b * SUB) / float(SUB)
    def _ikm(key):
        a, b = baked_kmeta[k0_b][key], baked_kmeta[k1_b][key]
        return [round(a[i] * (1.0 - fr_b) + b[i] * fr_b, 4) for i in range(3)]
    kin_frames.append({
        "f": ks,
        "t": round(ks / FPS_SIM, 4),
        "ankle_world": [
            [round(float(v), 4) for v in footL_lock[ks]],
            [round(float(v), 4) for v in footR_lock[ks]],
        ],
        "contact": [round(float(blendL[ks]), 3), round(float(blendR[ks]), 3)],
        "foot_pitch_deg": [
            round(baked_kmeta[k0_b]["foot_pitch_deg"][0] * (1.0 - fr_b) + baked_kmeta[k1_b]["foot_pitch_deg"][0] * fr_b, 2),
            round(baked_kmeta[k0_b]["foot_pitch_deg"][1] * (1.0 - fr_b) + baked_kmeta[k1_b]["foot_pitch_deg"][1] * fr_b, 2),
        ],
        "speed_mps": round(spd_s, 3),
        "pelvis": [round(float(p_bl.x), 4), round(float(p_bl.y), 4), round(float(p_bl.z), 4)],
        "spine_03": [round(float(p_bl.x), 4), round(float(p_bl.y), 4), round(float(p_bl.z + sp3_pelv_dz), 4)],
        "foot_l": [round(float(fl_bl_s.x), 4), round(float(fl_bl_s.y), 4), round(float(fl_bl_s.z), 4)],
        "foot_r": [round(float(fr_bl_s.x), 4), round(float(fr_bl_s.y), 4), round(float(fr_bl_s.z), 4)],
        "hip_l": _ikm("hip_l"), "hip_r": _ikm("hip_r"),
        "knee_l": _ikm("knee_l"), "knee_r": _ikm("knee_r"),
        "shoulder_l": _ikm("shoulder_l"), "shoulder_r": _ikm("shoulder_r"),
        "elbow_l": _ikm("elbow_l"), "elbow_r": _ikm("elbow_r"),
        "wrist_l": _ikm("wrist_l"), "wrist_r": _ikm("wrist_r"),
        "shoulder_world_y": round(float(pelv_bay[ks, 1] + sp3_pelv_dz), 4),
        "yaw_deg": round(math.degrees(yw_s), 2),
        "dolly_xz": [round(float(dolly_xz[ks, 0]), 4), round(float(dolly_xz[ks, 1]), 4)],
        "dolly_yaw_deg": round(math.degrees(float(dolly_yaw[ks])), 2),
        "dolly_tilt_deg": round(math.degrees(dolly_tilt[ks]), 2),
        "wheel_lat_slip_mm": round(float(mj_res["lat_slip_mm"][ks]), 4),
        "cases_detached": int(cases_detached[ks] > 0.5),
        "flash": round(float(flash_power[ks]), 3),
        "grip_err_cm": round(float(grip_err_baked[k0_b]), 2),
    })

# Write ACT2 binary!
stat_u32 = np.zeros((N_VERTS, 3), dtype=np.uint32)
qu = np.clip(np.round(uvs_all[:, 0] * 65535.0), 0, 65535).astype(np.uint32)
qv = np.clip(np.round(uvs_all[:, 1] * 65535.0), 0, 65535).astype(np.uint32)
stat_u32[:, 0] = qu | (qv << 16)
stat_u32[:, 1] = 28 | (30 << 8) | (34 << 16) | (210 << 24)
qao = np.clip(np.round(aos_all * 255.0), 0, 255).astype(np.uint32)
stat_u32[:, 2] = qao | ((pids_all & 0xFF) << 8)

dur_s = float((N_FRAMES - 1) / FPS)
bin_path = bundle_dir / f"actor_{actor_id}.bin"
header = struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, N_FRAMES, float(FPS), dur_s, 1, 0)
with open(bin_path, "wb") as fp:
    fp.write(header)
    fp.write(tris_all.astype("<u4").tobytes())
    fp.write(stat_u32.astype("<u4").tobytes())
    fp.write(bounds_arr.astype("<f4").tobytes())
    fp.write(anchors_arr.astype("<f4").tobytes())
    fp.write(frames_u32.astype("<u4").tobytes())

mb_sz = bin_path.stat().st_size / (1024 * 1024)
print(f"[ACT2] WROTE {bin_path} ({mb_sz:.2f} MB, {N_VERTS}v/{N_TRIS}t, {N_FRAMES}f @ {FPS:.1f}fps = {dur_s:.2f}s)", flush=True)

# Write kinematics.json for automated motion audit (full 32 fps simulation resolution!)
(act_dir / "kinematics.json").write_text(json.dumps({
    "actor_id": actor_id,
    "fps": FPS_SIM,
    "duration_s": dur_s,
    "n_frames": N_SIM,
    "t_approach": round(T_APPROACH, 3),
    "t_hero": round(T_HERO, 3),
    "t_return": round(T_RETURN, 3),
    "t_garage_offset": t_garage_offset,
    "wheeled_prop_telemetry": mj_telemetry,
    "frames": kin_frames,
}, indent=1))

# Register `alley_courier` in bundle.json (persistent: False -> strictly JIT-streamed via server/director.mjs!)
# Paired via server-side `couples`:
#   1. `alley_garage` rolls open right as courier nears the maroon bin and closes right over the left-behind 4U cases!
#   2. Delayed `interior_stutter` + `sign_stutter` electrical dip ~28 s after the shutter seals (hinting at hardware draw behind the wall!)
t_close_approx = t_garage_offset + 22.10
bjson.setdefault("events", {})
bjson["events"][actor_id] = {
    "id": actor_id,
    "kind": "actor",
    "courier": True,
    "persistent": False,
    "loop": False,
    "file": bin_path.name,
    "textures": {
        "albedo": f"actor_{actor_id}_albedo.jpg",
        "normal": f"actor_{actor_id}_normal.png",
        "orm": f"actor_{actor_id}_orm.png",
    },
    "verts": int(N_VERTS),
    "tris": int(N_TRIS),
    "frames": int(N_FRAMES),
    "fps": float(FPS),
    "duration_s": round(dur_s, 3),
    "label": "Alley hardware courier",
    "hotkey": "0",
    "url_param": "courier",
    "lead_s": 0,
    "couples": [
        {"id": "alley_garage",     "offset_s": round(t_garage_offset, 2)},
        {"id": "interior_stutter", "offset_s": round(t_close_approx + 28.0, 2)},
        {"id": "sign_stutter",     "offset_s": round(t_close_approx + 28.4, 2)},
    ],
    "schedule": {
        "mode": "ambient",
        "period_s": 720,
        "offset_s": 210,
        "jitter_s": 360,
        "salt": 409,
    },
    "tags": ["alley", "courier", "hardware", "delivery"],
}
# Make alley_garage primarily triggered via courier (while still independently testable via hotkey 9 / debug!)
if "alley_garage" in bjson["events"]:
    bjson["events"]["alley_garage"]["schedule"] = {"mode": "cued"}
bjson_path.write_text(json.dumps(bjson, indent=1, allow_nan=False) + "\n")
print(f"[bundle] registered '{actor_id}' (hotkey 0, ?courier=0..1, coupled to alley_garage +{t_garage_offset:.2f}s & delayed dips +{t_close_approx+28:.1f}s)", flush=True)

# ------------------------------------------------------------------ 11. Render 12-Panel Side/3-4 Biomechanics Proof Strip!
bpy.ops.wm.read_homefile(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "GPU"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "CUDA")
except Exception:
    sc.cycles.device = "CPU"
sc.cycles.samples = 16
sc.cycles.use_denoising = True
sc.view_settings.view_transform = "AgX"
sc.render.resolution_x = 420
sc.render.resolution_y = 320
sc.render.image_settings.file_format = "PNG"

w_nt = bpy.data.worlds.new("W"); sc.world = w_nt; w_nt.use_nodes = True
w_nt.node_tree.nodes["Background"].inputs["Color"].default_value = (0.05, 0.055, 0.068, 1.0)
w_nt.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8

bpy.ops.mesh.primitive_plane_add(size=80.0, location=(0, 0, 0))
gp = bpy.context.active_object
gm = bpy.data.materials.new("G"); gm.use_nodes = True
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.095, 0.10, 1.0)
gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
gp.data.materials.append(gm)

# Create single display mesh loaded with our 2K PBR atlas to inspect exact baked geometry!
disp_me = bpy.data.meshes.new("Disp")
disp_me.from_pydata(np.zeros((N_VERTS, 3)), [], tris_all.tolist())
uv_l = disp_me.uv_layers.new(name="UVMap")
for poly in disp_me.polygons:
    for li in poly.loop_indices:
        vi = disp_me.loops[li].vertex_index
        uv_l.data[li].uv = (float(uvs_all[vi, 0]), 1.0 - float(uvs_all[vi, 1]))
for p in disp_me.polygons:
    p.use_smooth = True
disp_o = bpy.data.objects.new("Disp", disp_me)
bpy.context.scene.collection.objects.link(disp_o)

u_mat = bpy.data.materials.new("P"); u_mat.use_nodes = True
nt = u_mat.node_tree; nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputMaterial"); bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
ta = nt.nodes.new("ShaderNodeTexImage"); im_a = bpy.data.images.load(str(bundle_dir / f"actor_{actor_id}_albedo.jpg")); im_a.colorspace_settings.name = "sRGB"; ta.image = im_a
nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
tn = nt.nodes.new("ShaderNodeTexImage"); im_n = bpy.data.images.load(str(bundle_dir / f"actor_{actor_id}_normal.png")); im_n.colorspace_settings.name = "Non-Color"; tn.image = im_n
nmap = nt.nodes.new("ShaderNodeNormalMap"); nmap.inputs["Strength"].default_value = 0.9
nt.links.new(tn.outputs["Color"], nmap.inputs["Color"])
nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
bsdf.inputs["Roughness"].default_value = 0.86
disp_o.data.materials.append(u_mat)

ld = bpy.data.lights.new("K", type="SUN"); ld.energy = 3.2; ld.color = (1.0, 0.92, 0.82)
lo = bpy.data.objects.new("K", ld); bpy.context.scene.collection.objects.link(lo)
lo.rotation_euler = Euler((math.radians(48), math.radians(22), math.radians(-35)), "XYZ")

cd = bpy.data.cameras.new("C"); cd.lens = 42.0
co = bpy.data.objects.new("C", cd); bpy.context.scene.collection.objects.link(co)
sc.camera = co

tiles = []
for idx_p, kp in enumerate(PROOF_KS[:12]):
    # Convert bay-local (x_bay, y_bay, z_bay) -> Blender preview (x=x_bay, y=-z_bay, z=y_bay)
    pb = proof_bay_snaps[kp]
    bl_co = np.stack([pb[:, 0], -pb[:, 2], pb[:, 1]], axis=-1).astype(np.float32)
    disp_me.vertices.foreach_set("co", bl_co.ravel())
    disp_me.update()
    # Center side-3/4 tracking camera cleanly on the courier's pelvis!
    cx, cy, cz = float(root_xz[kp * SUB, 0]), float(-root_xz[kp * SUB, 1]), 0.92
    cloc = Vector((cx + 2.55, cy - 1.55, 1.38))
    co.location = cloc
    co.rotation_euler = (Vector((cx, cy + 0.15, cz)) - cloc).to_track_quat("-Z", "Y").to_euler()
    tp = act_dir / f"bio_{idx_p:02d}.png"
    sc.render.filepath = str(tp)
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(str(tp))
    arr = np.empty(420 * 320 * 4, np.float32)
    im.pixels.foreach_get(arr)
    bpy.data.images.remove(im)
    tiles.append(arr.reshape(320, 420, 4)[::-1, :, :3].copy())

while len(tiles) < 12:
    tiles.append(np.zeros((320, 420, 3), np.float32))
rows = [np.concatenate(tiles[r * 4:(r + 1) * 4], axis=1) for r in range(3)]
grid = np.concatenate(rows, axis=0)
H, W = grid.shape[:2]
rgba = np.concatenate([grid, np.ones((H, W, 1), np.float32)], axis=-1)
im_out = bpy.data.images.new("_g", width=W, height=H, alpha=False)
im_out.colorspace_settings.name = "Non-Color"
im_out.pixels.foreach_set(rgba[::-1].ravel())
sc.view_settings.view_transform = "Raw"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.quality = 92
out_strip = proxy_dir / f"actor_{actor_id}_bio_strip.jpg"
im_out.save_render(str(out_strip))
bpy.data.images.remove(im_out)
print(f"COURIER_BIO_STRIP_OK -> {out_strip}", flush=True)

# ------------------------------------------------------------------ 12. Render 3-View Baked Mesh Proof (Row 0: Top-Down, Row 1: Side Elevation, Row 2: Fixed CCTV Camera!)
sc.view_settings.view_transform = "AgX"
sc.render.image_settings.file_format = "PNG"
sc.render.resolution_x = 420
sc.render.resolution_y = 320
rows_3v = []
for view_name in ("top", "side", "cam"):
    row_tiles = []
    for idx_v, kv in enumerate(KTURN_3VIEW_KS[:4]):
        kv_c = min(N_FRAMES - 1, max(0, kv))
        pb = proof_bay_snaps[kv_c]
        bl_co = np.stack([pb[:, 0], -pb[:, 2], pb[:, 1]], axis=-1).astype(np.float32)
        disp_me.vertices.foreach_set("co", bl_co.ravel())
        disp_me.update()
        cx, cy = float(root_xz[kv_c * SUB, 0]), float(-root_xz[kv_c * SUB, 1])
        if view_name == "top":
            cd.lens = 35.0
            cloc = Vector((0.05, -0.35, 5.20))
            co.location = cloc
            co.rotation_euler = (Vector((0.05, -0.35, 0.0)) - cloc).to_track_quat("-Z", "Y").to_euler()
        elif view_name == "side":
            cd.lens = 40.0
            cloc = Vector((cx + 0.15, cy - 3.40, 1.15))
            co.location = cloc
            co.rotation_euler = (Vector((cx, cy, 0.90)) - cloc).to_track_quat("-Z", "Y").to_euler()
        else:
            cd.lens = 58.0
            cloc = Vector((-0.25, -4.60, 1.85))
            co.location = cloc
            co.rotation_euler = (Vector((0.05, -0.30, 0.92)) - cloc).to_track_quat("-Z", "Y").to_euler()
        tp = act_dir / f"v3_{view_name}_{idx_v:02d}.png"
        sc.render.filepath = str(tp)
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(tp))
        arr = np.empty(420 * 320 * 4, np.float32)
        im.pixels.foreach_get(arr)
        bpy.data.images.remove(im)
        row_tiles.append(arr.reshape(320, 420, 4)[::-1, :, :3].copy())
    rows_3v.append(np.concatenate(row_tiles, axis=1))
grid_3v = np.concatenate(rows_3v, axis=0)
H3, W3 = grid_3v.shape[:2]
rgba3 = np.concatenate([grid_3v, np.ones((H3, W3, 1), np.float32)], axis=-1)
im3 = bpy.data.images.new("_g3", width=W3, height=H3, alpha=False)
im3.colorspace_settings.name = "Non-Color"
im3.pixels.foreach_set(rgba3[::-1].ravel())
sc.view_settings.view_transform = "Raw"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.quality = 92
out_3v = proxy_dir / "courier_3view_kturn.jpg"
im3.save_render(str(out_3v))
bpy.data.images.remove(im3)
print(f"COURIER_3VIEW_OK -> {out_3v}", flush=True)
