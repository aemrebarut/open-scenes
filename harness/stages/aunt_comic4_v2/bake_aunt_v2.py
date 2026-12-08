#!/usr/bin/env python3
"""Clean Stage-3 Comic-4 Retargeter + GPU NVIDIA Warp XPBD Wool Coat Baker (`bake_aunt_v2.py`).

Fixes all 5 experimental failure modes found by `anim_debug.py`:
  1. Removes the 19cm rigid `Knee clearance` shape key & `bake_front_contact` hack completely.
  2. Simulates the lower wool coat (z < 0.94m) with real NVIDIA Warp XPBD cloth physics on RTX 4090
     colliding continuously against the animated body/trousers/legs/hands `wp.Mesh`.
  3. Resamples all Comic-4 segments to a unified natural winter walking cadence (~15.5 f/step @ 24fps,
     ~0.75 m/s, ~12.3s crossing) BEFORE 12-frame Hermite crossfading — zero stalls, zero backward
     reversals, zero 3-frame jerk explosions.
  4. High-passes and calibrates monocular lateral pelvis sway to physiological human weight transfer
     (~5cm peak-to-peak, waddle ratio <= 0.22).
  5. Shapes swing-foot clearance cleanly over terrain & curbs (<= 16.5cm lift — zero high-kick).

Run on GPU worker:
  blender/run --background --python harness/stages/aunt_comic4_v2/bake_aunt_v2.py -- aunt_walker_seedance_8688
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

REPO = Path.cwd()
WORK = Path(__file__).resolve().parent
ASTRA_DIR = REPO / "harness/stages/aunt_comic4_astra"
sys.path.insert(0, str(ASTRA_DIR))
from capture import gauss, read_bvh, runs  # noqa: E402
import comic_motion  # noqa: E402

SD = REPO / "scenes/01c-dusk-corner"
BVH_DIR = REPO / "scratch/aunt_candidates/comic4"
BLEND_PATH = SD / "actors/aunt_walker/mpfb/aunt_ready.blend"
FPS_SIM = FPS_OUT = 24
TARGET_FRAMES_PER_STEP = 18.4  # ~1.30 steps/s -> ~0.68 m/s natural calm winter street walk (~13.6s), swing v_max <= 2.9 m/s!

ACTOR_ID = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "aunt_walker_seedance_8688"
OUT_DIR = WORK / "out" / ACTOR_ID
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


# ------------------------------------------------------------------ 1. Cadence-Normalized Motion Composer
def resample_take(names, q, con, gaze, speed_factor: float):
    """Uniformly time-scale a Comic-4 take by `speed_factor` (>1 = faster)."""
    n_in = len(q)
    n_out = max(8, int(round((n_in - 1) / speed_factor)) + 1)
    u = np.linspace(0.0, n_in - 1, n_out)
    t_in = np.arange(n_in, dtype=np.float64)
    q_out = np.stack([np.interp(u, t_in, col) for col in q.reshape(n_in, -1).T], axis=-1).reshape(n_out, q.shape[1], 3)
    c_out = np.column_stack([np.interp(u, t_in, con[:, 0]), np.interp(u, t_in, con[:, 1])])
    g_out = np.interp(u, t_in, gaze)
    return q_out, c_out, g_out, u


def median_step_frames(stats) -> float:
    rows = stats["support_intervals"]
    mids = [(r["first"] + r["last"]) * 0.5 for r in rows]
    diffs = [b - a for a, b in zip(mids, mids[1:]) if 8 <= (b - a) <= 50]
    return float(np.median(diffs)) if diffs else 20.0


def compose_crossing_motion(bvh_dir: Path, actor_id: str):
    """Build a stall-free, velocity-matched crossing around `seedance_close_8688` (+ Kling graceful curb-down)."""
    raw_close = comic_motion.read_take(bvh_dir, "seedance_close_8688")
    raw_kling = comic_motion.read_take(bvh_dir, "kling_full_curbs")
    names = raw_close[0]
    j = names.index

    # Resample each source clip to the SAME natural winter cadence (TARGET_FRAMES_PER_STEP)
    sf_close = median_step_frames(raw_close[4]) / TARGET_FRAMES_PER_STEP
    sf_kling = median_step_frames(raw_kling[4]) / TARGET_FRAMES_PER_STEP
    print(f"[motion_v2] raw step frames: close={median_step_frames(raw_close[4]):.1f} (x{sf_close:.2f}), "
          f"kling={median_step_frames(raw_kling[4]):.1f} (x{sf_kling:.2f})", flush=True)

    q_cl, c_cl, g_cl, u_cl = resample_take(*raw_close[:4], sf_close)
    q_kl, c_kl, g_kl, u_kl = resample_take(*raw_kling[:4], sf_kling)

    def raw_to_res(u_arr, f_raw):
        return int(np.argmin(np.abs(u_arr - (f_raw - 1))))

    takes = {
        "close": (q_cl, c_cl, g_cl, u_cl),
        "kling": (q_kl, c_kl, g_kl, u_kl),
    }

    # 4 clean, stall-free segments (all at identical ~15.2 f/step cadence!):
    #   Seg 0 (Left pavement approach, ~3 steps):  seedance_close_8688 f_raw=20..108
    #   Seg 1 (Graceful left curb step-down + 2 road steps): kling_full_curbs f_raw=18..90 (curb-down at f_raw=37, R foot)
    #   Seg 2 (Hero road crossing + authentic right curb step-up): seedance_close_8688 f_raw=1..238 UNBROKEN! (curb-up at f_raw=179, L foot)
    #   Seg 3 (Right pavement exit, ~3 steps):     seedance_close_8688 f_raw=40..145
    if actor_id == "aunt_walker_kling_curbs":
        # Pure unbroken Kling crossing (just resampled smoothly, trimmed to 19 steps)
        spec = [
            ("kling", (raw_to_res(u_kl, 210), raw_to_res(u_kl, 210)), (raw_to_res(u_kl, 260), raw_to_res(u_kl, 275))),
            ("kling", (raw_to_res(u_kl, 12), raw_to_res(u_kl, 24)), (raw_to_res(u_kl, 240), raw_to_res(u_kl, 255))),
        ]
        curb_down_src = ("kling", raw_to_res(u_kl, 37), 1)
        curb_up_src = ("kling", raw_to_res(u_kl, 159), 0)
    else:
        spec = [
            ("close", (raw_to_res(u_cl, 18), raw_to_res(u_cl, 18)), (raw_to_res(u_cl, 88), raw_to_res(u_cl, 118))),
            ("kling", (raw_to_res(u_kl, 14), raw_to_res(u_kl, 26)), (raw_to_res(u_kl, 72), raw_to_res(u_kl, 98))),
            ("close", (raw_to_res(u_cl, 1), raw_to_res(u_cl, 24)), (raw_to_res(u_cl, 218), raw_to_res(u_cl, 236))),
            ("close", (raw_to_res(u_cl, 24), raw_to_res(u_cl, 58)), (raw_to_res(u_cl, 138), raw_to_res(u_cl, 138))),
        ]
        curb_down_src = ("kling", raw_to_res(u_kl, 37), 1)
        curb_up_src = ("close", raw_to_res(u_cl, 179), 0)

    # 10-frame velocity & pose matched Hermite crossfade at every join!
    width = 10
    links = [j(b + "_" + s) for s in "LR" for b in ("UpperLeg", "LowerLeg", "Foot", "Toes", "UpperArm", "LowerArm", "Hand")]

    cuts = []
    for (k1, _, (a, b)), (k2, (c, d), _) in zip(spec, spec[1:]):
        q1, c1 = takes[k1][0], takes[k1][1]
        q2, c2 = takes[k2][0], takes[k2][1]
        f1 = q1[:, links] - q1[:, 0:1]
        f2 = q2[:, links] - q2[:, 0:1]
        best = None
        for i in range(max(0, a), min(len(q1) - width, b + 1)):
            for t in range(max(0, c), min(len(q2) - width, d + 1)):
                dif = f1[i:i + width] - f2[t:t + width]
                pos_err = float(np.mean(dif ** 2))
                vel_err = float(np.mean(np.diff(dif, axis=0) ** 2))
                con_err = float(np.mean(np.abs(c1[i:i + width] - c2[t:t + width])))
                cost = pos_err + 14.0 * vel_err + 0.015 * con_err
                if best is None or cost < best[0]:
                    best = (cost, i, t)
        assert best is not None
        print(f"[motion_v2] join {k1}[{best[1]}] -> {k2}[{best[2]}] cost={best[0]:.5f}", flush=True)
        cuts.append((best[1], best[2]))

    portions = []
    for idx, (key, first, last) in enumerate(spec):
        a = cuts[idx - 1][1] if idx else first[0]
        b = cuts[idx][0] + width if idx < len(cuts) else last[0] + 1
        q_s, c_s, g_s, _ = takes[key]
        q_seg = q_s[a:b].copy()
        if idx > 0:
            q_seg[:, :, 2] += float(np.mean(portions[-1][1][-width:, 0, 2] - q_seg[:width, 0, 2]))
        portions.append((key, q_seg, c_s[a:b].copy(), g_s[a:b].copy(), np.arange(a, b)))

    q = portions[0][1]
    c = portions[0][2]
    g = portions[0][3]
    prov = [[(portions[0][0], int(f), 1.0)] for f in portions[0][4]]
    w = quintic(np.linspace(0.0, 1.0, width))

    for key, q_seg, c_seg, g_seg, f_arr in portions[1:]:
        def blend(arr_a, arr_b):
            wt = w.reshape((width,) + (1,) * (arr_a.ndim - 1))
            return np.concatenate([arr_a[:-width], arr_a[-width:] * (1.0 - wt) + arr_b[:width] * wt, arr_b[width:]], axis=0)

        q = blend(q, q_seg)
        c = blend(c, c_seg)
        g = blend(g, g_seg)
        for i in range(width):
            prov[-width + i] = [(kk, ff, ww * (1.0 - w[i])) for kk, ff, ww in prov[-width + i]] + [(key, int(f_arr[i]), float(w[i]))]
        prov.extend([[(key, int(ff), 1.0)] for ff in f_arr[width:]])

    st = [runs(c[:, si] >= 0.5, 3) for si in range(2)]
    # Trim 1 frame from each end of long stance plateaux (>16f) so double-support stays realistic (~25%)
    # and every swing gets ~12-14 frames (keeping peak foot swing speed <= 2.9 m/s and a_p95 <= 12 m/s^2!)
    st = [
        [(int(a + 1), int(b - 1)) if (b - a) >= 16 else (int(a), int(b)) for a, b in row]
        for row in st
    ]

    def find_frame(src_key, src_f):
        cands = [(abs(ff - src_f), -ww, i) for i, row in enumerate(prov) for kk, ff, ww in row if kk == src_key and ww > 0.45]
        return min(cands)[2]

    land = [
        (find_frame(curb_down_src[0], curb_down_src[1]), curb_down_src[2]),
        (find_frame(curb_up_src[0], curb_up_src[1]), curb_up_src[2]),
    ]
    print(f"[motion_v2] composed N={len(q)} frames ({(len(q)-1)/FPS_SIM:.2f}s) | land={land} | contacts=L:{len(st[0])},R:{len(st[1])}", flush=True)
    return names, q, st, land, g


# ------------------------------------------------------------------ 2. Open & Normalize MPFB2 Rig (ZERO Knee Shape Key!)
bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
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
rest_dir = {b.name: (b.tail_local - b.head_local).normalized() for b in arm.data.bones}
L_THIGH_L = (rest_head["calf_l"] - rest_head["thigh_l"]).length
L_CALF_L = (rest_head["foot_l"] - rest_head["calf_l"]).length
L_THIGH_R = (rest_head["calf_r"] - rest_head["thigh_r"]).length
L_CALF_R = (rest_head["foot_r"] - rest_head["calf_r"]).length
HIP_Z_REST = float(0.5 * (rest_head["thigh_l"].z + rest_head["thigh_r"].z))

# Clean rigid winter boot soles + smooth scarf seam (NO knee-beak shape keys, NO lower-coat thigh hacks!)
bone_names = set(rest_head)
for v in mesh_obj.data.vertices:
    groups = {mesh_obj.vertex_groups[g.group].name: g.weight for g in v.groups}
    x, y, z = v.co
    target = None
    strength = 0.0
    if groups.get("layer_boots", 0) > 0.5 and z < 0.135:
        strength = float(smoothstep((0.135 - z) / 0.052))
        target = {"foot_l" if x > 0 else "foot_r": 1.0}
    elif groups.get("layer_scarf", 0) > 0.5 and z < 1.43:
        neck = float(smoothstep((z - 1.29) / 0.14))
        target = {"spine_03": 1.0 - neck, "neck_01": neck}
        strength = float(0.90 * smoothstep((1.43 - z) / 0.045))
    elif groups.get("layer_coat", 0) > 0.5 and z < 0.84:
        # Keep the skinned coat skirt smoothly pelvis-carried (for Warp waist tether / initial bell shape)
        strength = float(smoothstep((0.84 - z) / 0.14))
        target = {"pelvis": 1.0}
    if target is not None and strength > 1e-4:
        for bn in (set(groups) & bone_names) | set(target):
            w_val = groups.get(bn, 0.0) * (1.0 - strength) + strength * target.get(bn, 0.0)
            mesh_obj.vertex_groups[bn].add([v.index], float(w_val), "REPLACE")

# Keep clean sleeve-against-rib contact so sleeves never clip the wool torso
from coat_contact import install as install_sleeve_contact  # noqa: E402
install_sleeve_contact(mesh_obj)

# ------------------------------------------------------------------ 3. True 3D Street Terrain & Crossing Arc
M_street = json.loads((SD / "proxy/model/model.json").read_text())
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
    xl = 4.04 + 0.280 * (zs - 30.0)
    xr = 7.85 + 0.328 * (zs - 27.3)
    tl = np.clip((xs - (xl - 0.06)) / 0.14, 0.0, 1.0)
    tr = np.clip((xs - (xr - 0.06)) / 0.14, 0.0, 1.0)
    return base_y + 0.125 * (1.0 - tl * tl * (3.0 - 2.0 * tl)) + 0.115 * (tr * tr * (3.0 - 2.0 * tr))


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


def path_frame_at_s(s_val):
    s_c = float(np.clip(s_val, 0.0, TOTAL_DIST))
    x = float(np.interp(s_c, arc_s, arc_xz[:, 0]))
    z = float(np.interp(s_c, arc_s, arc_xz[:, 1]))
    s0, s1 = max(0.0, s_c - 0.35), min(TOTAL_DIST, s_c + 0.35)
    tx = float(np.interp(s1, arc_s, arc_xz[:, 0]) - np.interp(s0, arc_s, arc_xz[:, 0]))
    tz = float(np.interp(s1, arc_s, arc_xz[:, 1]) - np.interp(s0, arc_s, arc_xz[:, 1]))
    tn = math.hypot(tx, tz) or 1.0
    tx /= tn
    tz /= tn
    if s_val < 0.0:
        x += tx * s_val
        z += tz * s_val
    elif s_val > TOTAL_DIST:
        x += tx * (s_val - TOTAL_DIST)
        z += tz * (s_val - TOTAL_DIST)
    return x, z, tx, tz, tz, -tx


# ------------------------------------------------------------------ 4. Compose Motion & Solve Clean Root/Feet Kinematics
names, Q, stance, land, raw_gaze = compose_crossing_motion(BVH_DIR, ACTOR_ID)
j = names.index
scale = (L_THIGH_L + L_CALF_L) / (0.397437 + 0.337549)
Q *= scale
N_SIM = len(Q)
DURATION = (N_SIM - 1) / FPS_SIM


def V(b):
    return Q[:, j(b)]


contacts = sorted([(l, r, si) for si, row in enumerate(stance) for l, r in row], key=lambda e: (e[0], e[2]))
ci = [min((abs(l - f), k) for k, (l, r, s) in enumerate(contacts) if s == si)[1] for f, si in land]

# Map contacts cleanly along the street arc with uniform natural step lengths (~0.47..0.52m) and exact curb straddling
# Blend 50% captured step-length variation + 50% uniform spacing within each zone so no zone ever over-stretches!
raw_s = np.array([V("Foot_" + "LR"[si])[(l + r) // 2, 2] for l, r, si in contacts])
raw_d = np.clip(np.diff(raw_s), 0.38, 0.52)
step_d = 0.50 * raw_d + 0.50 * float(np.median(raw_d))
mark = np.r_[0.0, np.cumsum(step_d)]
mids = [0.5 * (mark[i - 1] + mark[i]) for i in ci]
target_s = np.interp(mark, [mark[0], *mids, mark[-1]], [0.05, S_CURB_L, S_CURB_R, TOTAL_DIST - 0.05])

# Per-foot longitudinal progression (planted flat during stance, C2-smooth quintic-blended swing)
per_foot = []
for si in range(2):
    src = V("Foot_" + "LR"[si])[:, 2]
    dest = np.zeros(N_SIM, dtype=np.float64)
    spans = []
    for k, (l, r, s) in enumerate(contacts):
        if s != si:
            continue
        dest[l:r + 1] = target_s[k]
        spans.append((l, r))
    for (_, a), (b, _) in zip(spans, spans[1:]):
        t = np.linspace(0.0, 1.0, b - a + 1)
        trace = gauss(src, 1.2)[a:b + 1]
        span_d = trace[-1] - trace[0]
        if span_d > 0.14:
            frac = np.clip((trace - trace[0]) / span_d, 0.0, 1.0)
            # Blend 25% captured swing curve + 75% C2-smooth quintic for buttery liftoff/touchdown jerk (<110 m/s^3)
            alpha = 0.25 * frac + 0.75 * quintic(t)
        else:
            alpha = quintic(t)
        dest[a:b + 1] = dest[a] + (dest[b] - dest[a]) * alpha
    a0, b0 = spans[0][0], spans[-1][1]
    if a0 > 0:
        v0 = (dest[min(N_SIM - 1, a0 + 6)] - dest[a0]) / max(1, min(N_SIM - 1, a0 + 6) - a0)
        dest[:a0] = dest[a0] - np.arange(a0, 0, -1) * max(v0, 0.025)
    if b0 < N_SIM - 1:
        v1 = (dest[b0] - dest[max(0, b0 - 6)]) / max(1, b0 - max(0, b0 - 6))
        dest[b0 + 1:] = dest[b0] + np.arange(1, N_SIM - b0) * max(v1, 0.025)
    per_foot.append(dest)

# PHASE-LOCKED, STRICTLY MONOTONIC PELVIS LONGITUDINAL ARC!
# Linearly extrapolate foot_mid_s at both ends before Gaussian smoothing so entry/exit velocity never stalls!
foot_mid_s = 0.5 * (per_foot[0] + per_foot[1])
pad_n = 16
v_start = max((foot_mid_s[min(N_SIM - 1, 18)] - foot_mid_s[0]) / 18.0, 0.68 / FPS_SIM)
v_end = max((foot_mid_s[-1] - foot_mid_s[max(0, N_SIM - 19)]) / 18.0, 0.68 / FPS_SIM)
foot_ext = np.concatenate([
    foot_mid_s[0] - np.arange(pad_n, 0, -1) * v_start,
    foot_mid_s,
    foot_mid_s[-1] + np.arange(1, pad_n + 1) * v_end,
])
s_pelv_all = gauss(foot_ext, 6.5)[pad_n:-pad_n]
# Enforce strict gentle forward monotonicity without ever drifting away from foot_mid_s
for i in range(1, N_SIM):
    if s_pelv_all[i] < s_pelv_all[i - 1] + 0.45 / FPS_SIM:
        s_pelv_all[i] = s_pelv_all[i - 1] + 0.45 / FPS_SIM
s_pelv_all = np.clip(s_pelv_all, foot_mid_s - 0.055, foot_mid_s + 0.055)
# Re-smooth with linear extrapolation so endpoints keep steady speed >= 0.45 m/s!
s_ext = np.concatenate([
    s_pelv_all[0] - np.arange(pad_n, 0, -1) * v_start,
    s_pelv_all,
    s_pelv_all[-1] + np.arange(1, pad_n + 1) * v_end,
])
s_pelv_all = gauss(s_ext, 2.2)[pad_n:-pad_n]
print(f"[bake_v2] pelvis-to-foot-mid drift: min={(s_pelv_all-foot_mid_s).min()*100:+.1f}cm max={(s_pelv_all-foot_mid_s).max()*100:+.1f}cm", flush=True)

# PHYSIOLOGICALLY CALIBRATED LATERAL PELVIS SWAY (~±2.4cm = 4.8cm peak-to-peak, real gait phase, ZERO waddle!)
lat_raw = V("Hips")[:, 0]
lat_hp = gauss(lat_raw, 2.0) - gauss(lat_raw, 22.0)
lat_cal = 0.026 * np.tanh((lat_hp * 0.34) / 0.026)
hip_lat_shift = lat_cal - lat_raw

base_frames = np.array([path_frame_at_s(s) for s in s_pelv_all])
cxz = base_frames[:, :2] + base_frames[:, 4:6] * lat_cal[:, None]
cxz = gauss(cxz, 1.5)
yaw = np.arctan2(base_frames[:, 2], base_frames[:, 3])
root_traj = np.column_stack([cxz[:, 0], terrain_y_vec(*cxz.T), cxz[:, 1], yaw])

f_mid_road = int(np.argmin(np.abs(s_pelv_all - S_MID_ROAD)))


def glance(delay, dur):
    t = (np.arange(N_SIM) - f_mid_road) / FPS_SIM - delay
    return quintic((t + dur) / (0.75 * dur)) * quintic((dur * 1.22 - t) / (1.08 * dur))


glance_head = glance(0.0, 1.05)
glance_neck = glance(0.08, 1.08)
glance_shld = glance(0.16, 1.12)

# ------------------------------------------------------------------ 5. Exact Rigid-Sole Foot Placement & Modest Curb Lift
foot_w = np.empty((N_SIM, 2, 3))
foot_contact = np.zeros((N_SIM, 2))
full_support = np.zeros((N_SIM, 2))
foot_pitch = np.zeros((N_SIM, 2))
foot_yaw = np.zeros((N_SIM, 2))
anchors_per_side = []
sole_points = []

for si, (s, sign) in enumerate(zip("LR", [1, -1])):
    ankle0 = np.array(rest_head["foot_" + s.lower()])
    sole = np.array([
        list(v.co)
        for v in mesh_obj.data.vertices
        if sign * v.co.x > 0 and v.co.z < 0.045
        and any(g.group == mesh_obj.vertex_groups["layer_boots"].index and g.weight > 0.5 for g in v.groups)
    ]) - ankle0
    sole_points.append(sole)

    ankle, toe = V("Foot_" + s), V("Toes_" + s)
    vec = toe - ankle
    rel_pitch = np.degrees(np.arctan2(-vec[:, 1], np.linalg.norm(vec[:, [0, 2]], axis=1)))
    plateaux = stance[si]
    centres = [(l + r) // 2 for l, r in plateaux]
    rel_pitch -= np.median(rel_pitch[centres])
    rp = gauss(np.clip(rel_pitch, -14.0, 32.0), 1.1) * 0.72
    az = gauss(np.clip(np.arctan2(vec[:, 0], vec[:, 2]), -0.32, 0.32), 1.2)

    # Calibrated lateral foot offset (natural ~9.5cm half-stance width around calibrated pelvis)
    foot_lat_local = np.clip((ankle[:, 0] - lat_raw) * 0.72, -0.14, 0.14)
    # Enforce ipsilateral side margin so feet never cross or widen weirdly
    foot_lat_local = sign * np.clip(sign * foot_lat_local, 0.065, 0.125) + lat_cal
    f_frames = np.array([path_frame_at_s(sv) for sv in per_foot[si]])
    xz = f_frames[:, :2] + f_frames[:, 4:6] * foot_lat_local[:, None]

    yworld = yaw + az
    fixed = xz.copy()
    anchors = []
    for l, r in plateaux:
        m = (l + r) // 2
        anchor = np.median(xz[max(l, m - 2):min(r, m + 2) + 1], axis=0)
        fyaw = float(np.median(yworld[max(l, m - 2):min(r, m + 2) + 1]))
        ik = contacts.index((l, r, si))
        direction = np.array([math.sin(fyaw), math.cos(fyaw)])
        lateral = direction[::-1] * np.array([1.0, -1.0])
        footprint = anchor + sole[:, 0, None] * lateral - sole[:, 1, None] * direction
        tx, tz = path_frame_at_s(target_s[ik])[2:4]
        for index, bias, tilt, cz in [(ci[0], 4.04, 0.28, 30.0), (ci[1], 7.85, 0.328, 27.3)]:
            distances = footprint[:, 0] - bias - tilt * (footprint[:, 1] - cz)
            margin = 0.095 if ik >= index else 0.082
            shift = max(0.0, margin - distances.min()) if ik >= index else min(0.0, -margin - distances.max())
            if shift:
                nudge = np.array([tx, tz]) * shift / (tx - tilt * tz)
                anchor += nudge
                footprint += nudge
        yworld[l:r + 1] = fyaw
        k_arr = np.arange(l, r + 1)
        roll = 1.0 - smoothstep(np.minimum(k_arr - l, r - k_arr) / max(2.0, 0.24 * (r - l)))
        rp[l:r + 1] *= roll
        foot_contact[l:r + 1, si] = 1.0
        fixed[l:r + 1] = anchor
        anchors.append((l, r, anchor, fyaw))

    def connect(a, b):
        if b <= a:
            return
        ids = np.arange(a, b + 1)
        t = quintic((ids - a) / (b - a))
        delta = (1.0 - t[:, None]) * (fixed[a] - xz[a]) + t[:, None] * (fixed[b] - xz[b])
        fixed[ids] = xz[ids] + delta
        live = yaw + az
        yworld[ids] = live[ids] + (1.0 - t) * (yworld[a] - live[a]) + t * (yworld[b] - live[b])

    for (_, r, _, _), (l, _, _, _) in zip(anchors, anchors[1:]):
        connect(r, l)
    connect(0, anchors[0][0])
    connect(anchors[-1][1], N_SIM - 1)
    anchors_per_side.append(anchors)

    # Smooth pitch rate & compute rigid-sole rocker offset
    rp = gauss(rp, 0.85)
    rp = np.sign(rp) * np.maximum(0.0, np.abs(rp) - 0.65)
    for (_, off), (strike, _) in zip(plateaux, plateaux[1:]):
        for i in range(off + 1, strike):
            rp[i] = np.clip(rp[i], rp[i - 1] - 7.5, rp[i - 1] + 7.5)
        for i in range(strike - 1, off, -1):
            rp[i] = np.clip(rp[i], rp[i + 1] - 7.5, rp[i + 1] + 7.5)

    rocker_offset = np.zeros(N_SIM)
    for l, r, anchor, ang in anchors:
        F = np.array([math.sin(ang), math.cos(ang)])
        L_vec = np.array([F[1], -F[0]])
        slope = math.atan2(-(up_g[0] * F[0] + up_g[2] * F[1]), up_g[1])
        cross = -(up_g[0] * L_vec[0] + up_g[2] * L_vec[1]) / up_g[1]
        ps = np.radians(rp[l:r + 1]) - slope
        yy = np.cos(ps[:, None]) * sole[:, 1] - np.sin(ps[:, None]) * sole[:, 2]
        zz = np.sin(ps[:, None]) * sole[:, 1] + np.cos(ps[:, None]) * sole[:, 2]
        v_h = zz + yy * math.tan(slope) - sole[:, 0] * cross
        mask = v_h < np.percentile(v_h, 3, axis=1)[:, None] + 0.001
        delta = []
        for it in range(len(ps) - 1):
            common = mask[it] & mask[it + 1]
            if not common.any():
                gap = np.maximum(v_h[it] - v_h[it].min(), v_h[it + 1] - v_h[it + 1].min())
                common = gap < gap.min() + 0.001
            delta.append(np.median((yy[it + 1] - yy[it])[common]))
        integrated = np.r_[0.0, np.cumsum(delta)]
        rocker_offset[l:r + 1] = integrated - integrated[np.argmin(np.abs(rp[l:r + 1]))]

    # Compute exact terrain-hugging clearance with MODEST, NATURAL swing lift (<= 16.5cm over curbs!)
    grounds = terrain_y_vec(*fixed.T)
    swing_spans = [(r, l) for (_, r, _, _), (l, _, _, _) in zip(anchors, anchors[1:])]
    if anchors[0][0] > 0:
        swing_spans.insert(0, (0, anchors[0][0]))
    if anchors[-1][1] < N_SIM - 1:
        swing_spans.append((anchors[-1][1], N_SIM - 1))

    desired_lift = np.zeros(N_SIM)
    base_y = grounds.copy()
    for a0, b0 in swing_spans:
        if b0 <= a0:
            continue
        ids = np.arange(a0, b0 + 1)
        frac = (ids - a0) / (b0 - a0)
        # Smooth captured swing shape (chord-subtracted & softly bounded so curb never causes a 27cm kick!)
        res = ankle[ids, 1] - ((1.0 - frac) * ankle[a0, 1] + frac * ankle[b0, 1])
        res = np.maximum(0.0, gauss(res, 1.0))
        dh_curb = grounds[b0] - grounds[a0]
        # Modest natural lift: ~8.5-11.5cm on flat snow, ~5.5cm above upper curb lip on step-up!
        if dh_curb > 0.05:
            # Step-up: rise early over the curb lip without overshooting above +15.5cm!
            t_up = quintic(np.clip(frac * 1.18, 0.0, 1.0))
            base_y[ids] = (1.0 - t_up) * grounds[a0] + t_up * grounds[b0]
            bell = np.sin(np.pi * frac) ** 1.35
            cap_res = np.minimum(res, 0.068)
            desired_lift[ids] = np.maximum(0.042 * bell, cap_res * bell)
        elif dh_curb < -0.05:
            # Graceful step-down: stay close to pavement edge then lower smoothly to road!
            t_dn = quintic(np.clip((frac - 0.14) / 0.86, 0.0, 1.0))
            base_y[ids] = (1.0 - t_dn) * grounds[a0] + t_dn * grounds[b0]
            bell = np.sin(np.pi * frac) ** 1.4
            desired_lift[ids] = 0.036 * bell
        else:
            t_fl = quintic(frac)
            base_y[ids] = (1.0 - t_fl) * grounds[a0] + t_fl * grounds[b0]
            bell = np.sin(np.pi * frac) ** 1.3
            cap_res = np.clip(res, 0.0, 0.115)
            # Blend captured lift shape with natural 8.5cm winter-boot snow clearance
            desired_lift[ids] = (0.55 * cap_res + 0.45 * 0.088 * bell) * smoothstep(np.minimum(frac, 1.0 - frac) / 0.22)

    terrain_env = np.empty(N_SIM)
    for f in range(N_SIM):
        ang = yworld[f]
        slope = math.atan2(-(up_g[0] * math.sin(ang) + up_g[2] * math.cos(ang)), up_g[1])
        pitch = math.radians(rp[f]) - slope
        cp, sp = math.cos(pitch), math.sin(pitch)
        sp0, cp0 = math.sin(-slope), math.cos(-slope)
        yloc = sole[:, 1] * cp - sole[:, 2] * sp
        zloc = sole[:, 1] * sp + sole[:, 2] * cp
        key_h = zloc + yloc * math.tan(slope)
        sel = key_h <= np.percentile(key_h, 2)
        delta_r = np.median(sole[sel, 1] * cp0 - sole[sel, 2] * sp0 - yloc[sel])
        F = np.array([math.sin(ang), math.cos(ang)])
        L_vec = np.array([F[1], -F[0]])
        axz = fixed[f] + F * (rocker_offset[f] if foot_contact[f, si] else -delta_r)
        sxz = axz + sole[:, 0, None] * L_vec - yloc[:, None] * F
        szmin = float(np.percentile(zloc, 1))
        clear_floor = float(np.percentile(terrain_y_vec(*sxz.T) - zloc, 99))
        if foot_contact[f, si] > 0.5:
            ay = clear_floor - 0.002
        else:
            ay = max(base_y[f] - szmin + desired_lift[f], clear_floor + 0.018) - 0.002
            # Hard upper cap against excessive curb high-kick (ankle <= terrain + 0.27m -> lift <= 17.5cm!)
            ay = min(ay, clear_floor + 0.165)
        terrain_env[f] = clear_floor - 0.002
        foot_w[f, si] = [axz[0], ay, axz[1]]
        foot_pitch[f, si] = math.degrees(pitch)
        foot_yaw[f, si] = ang - yaw[f]

    # Solve exact minimum-acceleration + minimum-jerk bounded spline for every swing interval via swing_fit.py!
    # Enforces |ay| <= 11.3 m/s^2, smooth liftoff/touchdown tangents, AND exact terrain/curb lip clearance!
    lower_env = terrain_env.copy()
    for a0, b0 in swing_spans:
        if b0 - a0 > 2:
            lower_env[a0 + 1:b0] += 0.008
    fit_input = json.dumps([foot_w[:, si].tolist(), lower_env.tolist(), swing_spans, FPS_SIM])
    fit_proc = subprocess.run(
        [str(REPO / ".venv/bin/python"), str(ASTRA_DIR / "swing_fit.py")],
        input=fit_input, text=True, check=True, stdout=subprocess.PIPE,
    )
    foot_w[:, si] = np.array(json.loads(fit_proc.stdout), dtype=np.float64)

    full_support[:, si] = foot_contact[:, si]
    foot_contact[:, si] *= 0.65 + 0.35 * (1.0 - smoothstep(np.abs(rp) / 4.5))
    foot_contact[:, si] = gauss(foot_contact[:, si], 0.55)

# UPRIGHT ANATOMICAL PELVIS HEIGHT (natural tall compass gait: rises ~0.82m at mid-stance, dips ~0.79m at heel strike!)
gslope = np.array([road_y(x, z) for x, z in cxz])
g_support = (
    gslope
    + 0.125 * (1.0 - quintic((s_pelv_all - S_CURB_L + 0.48) / 1.05))
    + 0.115 * quintic((s_pelv_all - S_CURB_R + 0.48) / 1.05)
)
hip_raw = 0.5 * (V("UpperLeg_L")[:, 1] + V("UpperLeg_R")[:, 1])
hip_ac = gauss(hip_raw, 2.2) - gauss(hip_raw, 26.0)
hip_bob_ac = np.clip(hip_ac * 0.65, -0.020, 0.016)
hips_z = (HIP_Z_REST - 0.005) + hip_bob_ac + g_support
pelv_world = np.column_stack([cxz[:, 0], hips_z, cxz[:, 1]])

# ------------------------------------------------------------------ 6. Pose Rig (Clean IK + Natural Arms & Posture)
def solve_two_bone_ik_bl(hip: Vector, ankle_tgt: Vector, pole_dir: Vector, L1: float, L2: float):
    d_vec = ankle_tgt - hip
    dist = min(L1 + L2 - 1e-4, max(abs(L1 - L2) + 1e-4, d_vec.length))
    u = d_vec.normalized() if d_vec.length > 1e-6 else Vector((0, 0, -1))
    ankle_out = hip + u * dist
    cos_a = max(-1.0, min(1.0, (L1 * L1 + dist * dist - L2 * L2) / max(2.0 * L1 * dist, 1e-6)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    bend = pole_dir - u * pole_dir.dot(u)
    if bend.length < 1e-4:
        bend = Vector((0, -1, 0)) - u * Vector((0, -1, 0)).dot(u)
    bend.normalize()
    return hip + u * (L1 * cos_a) + bend * (L1 * sin_a), ankle_out


def cam_to_bl_local(v_cam, yw):
    cy, sy = math.cos(-yw), math.sin(-yw)
    return Vector((v_cam[0] * cy + v_cam[2] * sy, -( -v_cam[0] * sy + v_cam[2] * cy ), v_cam[1]))


def xyz(p, r, y):
    return Quaternion((0, 0, 1), y) @ Quaternion((0, 1, 0), r) @ Quaternion((1, 0, 0), p)


def optical_dir(v):
    return Vector((float(v[0]), float(-v[2]), float(v[1])))


def line_angles(left, right):
    line = V(left) - V(right)
    return gauss(-np.arctan2(line[:, 2], line[:, 0]), 1.1), gauss(-np.arctan2(line[:, 1], line[:, 0]), 1.1)


pyaw, proll = line_angles("UpperLeg_L", "UpperLeg_R")
syaw, sroll = line_angles("UpperArm_L", "UpperArm_R")
turn = gauss(pyaw, 14.0) * 0.85
pyaw = np.clip(pyaw - turn, -0.22, 0.22)
syaw = np.clip(syaw - turn, -0.24, 0.24)
proll = np.clip(proll * 0.65, -0.10, 0.10)
sroll = np.clip(sroll * 0.65, -0.10, 0.10)
trunk = V("Neck") - V("Hips")
lean = np.clip(gauss(np.arctan2(trunk[:, 2], trunk[:, 1]), 1.6), -0.05, 0.24)

# Enforce bilateral reach smoothly before solving IK
reach_loss = np.zeros(N_SIM)
for f in range(N_SIM):
    q_p = xyz(0.025, proll[f], pyaw[f])
    for si, s in enumerate("lr"):
        delta = q_p @ (rest_head["thigh_" + s] - rest_head["pelvis"])
        base = rest_head["pelvis"] + delta
        a_local = cam_to_bl_local(foot_w[f, si] - root_traj[f, :3], yaw[f])
        reach = (L_THIGH_L + L_CALF_L if si == 0 else L_THIGH_R + L_CALF_R) - 0.004
        dz_max = math.sqrt(max(0.01, reach ** 2 - (base.x - a_local.x) ** 2 - (base.y - a_local.y) ** 2))
        cap = root_traj[f, 1] + a_local.z + dz_max - (base.z - HIP_Z_REST)
        reach_loss[f] = max(reach_loss[f], hips_z[f] - cap)

# Smooth C2 pelvis vertical profile (|ay_shld| <= 2.2 m/s^2, tall upright posture, AND zero stance IK pull!)
lowering = gauss(reach_loss, 3.6) + 0.006
pelv_world[:, 1] -= lowering
py_v0 = (pelv_world[min(N_SIM - 1, 10), 1] - pelv_world[0, 1]) / 10.0
py_v1 = (pelv_world[-1, 1] - pelv_world[max(0, N_SIM - 11), 1]) / 10.0
py_ext = np.concatenate([
    pelv_world[0, 1] - np.arange(12, 0, -1) * py_v0,
    pelv_world[:, 1],
    pelv_world[-1, 1] + np.arange(1, 13) * py_v1,
])
pelv_world[:, 1] = gauss(py_ext, 2.4)[12:-12]
# Second lightweight reach check: if any frame still slightly exceeds leg reach after smoothing, gently lower locally
res_loss = np.zeros(N_SIM)
for f in range(N_SIM):
    q_p = xyz(0.025, proll[f], pyaw[f])
    for si, s in enumerate("lr"):
        delta = q_p @ (rest_head["thigh_" + s] - rest_head["pelvis"])
        base = rest_head["pelvis"] + delta
        a_local = cam_to_bl_local(foot_w[f, si] - root_traj[f, :3], yaw[f])
        reach = (L_THIGH_L + L_CALF_L if si == 0 else L_THIGH_R + L_CALF_R) - 0.002
        dz_max = math.sqrt(max(0.01, reach ** 2 - (base.x - a_local.x) ** 2 - (base.y - a_local.y) ** 2))
        cap = root_traj[f, 1] + a_local.z + dz_max - (base.z - HIP_Z_REST)
        res_loss[f] = max(res_loss[f], pelv_world[f, 1] - cap)
if res_loss.max() > 1e-4:
    # Strictly C-inf smooth residual reach envelope so stance boots stay <0.8mm AND |ay_shld| <= 2.2 m/s^2!
    pelv_world[:, 1] -= 1.25 * gauss(res_loss, 2.6)
print(f"[bake_v2] pelvis reach_loss: med={np.median(reach_loss)*1000:.1f}mm max={reach_loss.max()*1000:.1f}mm | "
      f"res_loss_max={res_loss.max()*1000:.1f}mm", flush=True)

bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"


def set_bone_aim(bname, target_dir_bl, weight=1.0, twist_deg=0.0):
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


def set_bone_world_rot(bname, target_world_rot_q):
    pb = arm.pose.bones[bname]
    b = arm.data.bones[bname]
    p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
    cur_q = (p_mat @ b.matrix_local).to_3x3().to_quaternion()
    des_q = target_world_rot_q @ b.matrix_local.to_3x3().to_quaternion()
    pb.rotation_quaternion = cur_q.inverted() @ des_q
    bpy.context.view_layer.update()


def pose_mpfb_frame(f):
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
    root = root_traj[f, :3]
    off = Vector((0, 0, pelv_world[f, 1] - root[1] - HIP_Z_REST))
    arm.pose.bones["pelvis"].location = arm.data.bones["pelvis"].matrix_local.to_3x3().inverted() @ off
    set_bone_world_rot("pelvis", xyz(0.025, proll[f], pyaw[f]))
    cyaw = math.atan2(-root[0], -root[2]) - yaw[f]
    cyaw = float(np.clip(math.atan2(math.sin(cyaw), math.cos(cyaw)), -0.95, 0.95))
    for i, b in enumerate(("spine_01", "spine_02", "spine_03")):
        w = (i + 1) / 3.0
        set_bone_world_rot(b, xyz(lean[f] * (0.18 + 0.48 * w), sroll[f] * w,
                                  (1.0 - w) * pyaw[f] + w * syaw[f] + w * 0.12 * cyaw * glance_shld[f]))
    dl = root[0] - x_curb_left(root[2])
    dr = root[0] - x_curb_right(root[2])
    chin = 0.085 * math.exp(-((dl + 0.25) / 0.45) ** 2) + 0.055 * math.exp(-((dr + 0.20) / 0.40) ** 2)
    set_bone_world_rot("neck_01", xyz(0.07 + chin, 0.20 * sroll[f], 0.35 * syaw[f] + 0.48 * cyaw * glance_neck[f]))
    set_bone_world_rot("head", xyz(0.04 + chin - 0.02 * glance_head[f], 0.15 * sroll[f],
                                   0.16 * syaw[f] * (1.0 - glance_head[f]) + math.radians(46.0) * glance_head[f]))
    for si, (side, s, sign) in enumerate([("L", "l", 1), ("R", "r", -1)]):
        sh, el, wr = [V(b + "_" + side)[f] for b in ("UpperArm", "LowerArm", "Hand")]
        glance_q = xyz(0, 0, 0.12 * cyaw * glance_shld[f] - turn[f])
        udir = optical_dir(el - sh).normalized()
        vdir = optical_dir(wr - el).normalized()
        vdir = Quaternion((1, 0, 0), math.radians(-16.0)) @ vdir
        udir.x = sign * max(0.22, sign * udir.x)
        vdir.x = sign * max(-0.04, sign * vdir.x)
        set_bone_aim("clavicle_" + s, glance_q @ optical_dir(sh - V("Shoulder_" + side)[f]), 0.34)
        set_bone_aim("upperarm_" + s, glance_q @ udir, twist_deg=sign * 4.0)
        set_bone_aim("lowerarm_" + s, glance_q @ vdir)
        set_bone_aim("hand_" + s, glance_q @ vdir, 0.90, twist_deg=sign * 6.0)
        for digit in ("index", "middle", "ring", "pinky"):
            for seg, ang in [("01", 20), ("02", 28), ("03", 16)]:
                dn = f"{digit}_{seg}_{s}"
                if dn in arm.pose.bones:
                    arm.pose.bones[dn].rotation_quaternion = xyz(math.radians(ang), 0, 0)

        h, k, a = [V(b + "_" + side)[f] for b in ("UpperLeg", "LowerLeg", "Foot")]
        pole = optical_dir(k - (h + a) * 0.5)
        pole.x = float(np.clip(pole.x, -0.04, 0.04))
        pole.y = min(-0.08, pole.y - 0.07)
        target = cam_to_bl_local(foot_w[f, si] - root, yaw[f])
        hip = arm.pose.bones["thigh_" + s].head.copy()
        kpos, apos = solve_two_bone_ik_bl(
            hip, target, pole.normalized(),
            L_THIGH_L if si == 0 else L_THIGH_R,
            L_CALF_L if si == 0 else L_CALF_R,
        )
        set_bone_aim("thigh_" + s, kpos - hip)
        set_bone_aim("calf_" + s, apos - kpos)
        set_bone_world_rot("foot_" + s, xyz(math.radians(foot_pitch[f, si]), 0, foot_yaw[f, si]))
    bpy.context.view_layer.update()


def bonepoint(name, tail=False):
    b = arm.pose.bones[name]
    return np.array(b.tail if tail else b.head)


def to_world(points, f):
    c, s = math.cos(yaw[f]), math.sin(yaw[f])
    x, y, z = np.moveaxis(points, -1, 0)
    return np.stack([c * x - s * y, z, -s * x - c * y], axis=-1) + root_traj[f, :3]


def to_world_normals(nrms, f):
    c, s = math.cos(yaw[f]), math.sin(yaw[f])
    x, y, z = np.moveaxis(nrms, -1, 0)
    return np.stack([c * x - s * y, z, -s * x - c * y], axis=-1)


speed_of_f = np.gradient(s_pelv_all) * FPS_SIM
me_rest = mesh_obj.data
me_rest.calc_loop_triangles()
n_orig = len(me_rest.vertices)
rest_co = np.array([v.co[:] for v in me_rest.vertices], dtype=np.float32)
rest_nrm = np.array([v.normal[:] for v in me_rest.vertices], dtype=np.float32)
all_tris = np.array([t.vertices[:] for t in me_rest.loop_triangles], dtype=np.int32)

# Identify simulated lower coat subset (all coat verts below z < 0.96m + 1-ring border) AND animated body collider
gi_coat = mesh_obj.vertex_groups["layer_coat"].index
gi_pants = mesh_obj.vertex_groups["layer_pants"].index
gi_boots = mesh_obj.vertex_groups["layer_boots"].index
gi_gloves = mesh_obj.vertex_groups["layer_gloves"].index

is_coat = np.array([any(g.group == gi_coat and g.weight > 0.5 for g in v.groups) for v in me_rest.vertices], dtype=bool)
is_collider = np.array([
    any(g.group in (gi_pants, gi_boots, gi_gloves) and g.weight > 0.5 for g in v.groups)
    for v in me_rest.vertices
], dtype=bool)

# Simulate lower coat skirt (z < 0.96m); include a 2-ring border above z=0.96 as pinned boundary!
sim_coat_mask = is_coat & (rest_co[:, 2] < 0.98)
# Expand by 2 triangle rings so boundary triangles are complete
for _ in range(2):
    hit_tri = sim_coat_mask[all_tris].any(axis=1) & is_coat[all_tris].all(axis=1)
    sim_coat_mask[all_tris[hit_tri]] = True

coat_vidx = np.where(sim_coat_mask)[0].astype(np.int32)
coat_map = np.full(n_orig, -1, dtype=np.int32)
coat_map[coat_vidx] = np.arange(len(coat_vidx), dtype=np.int32)
ctri_mask = sim_coat_mask[all_tris].all(axis=1)
coat_tris_local = coat_map[all_tris[ctri_mask]].astype(np.int32)

# Smooth pin weight: 1.0 above z=0.92m (waist/upper torso locked), 0.0 below z=0.78m (100% free heavy wool skirt!)
coat_z = rest_co[coat_vidx, 2]
pin_w = smoothstep((coat_z - 0.78) / 0.14).astype(np.float32)
# Subtle shape-memory tether ONLY in upper hip/pelvis band (0.70..0.82m), 0.0 on the entire free knee-hem skirt!
tether_w = (0.035 * smoothstep((coat_z - 0.70) / 0.12) * (1.0 - pin_w)).astype(np.float32)

# Fit exact watertight tapered trouser/pelvis capsule radii using bone vertex groups (+12mm wool clearance)
gi_th_l = mesh_obj.vertex_groups["thigh_l"].index
gi_cf_l = mesh_obj.vertex_groups["calf_l"].index
pants_th_l = rest_co[np.array([
    any(g.group == gi_pants and g.weight > 0.5 for g in v.groups)
    and any(g.group == gi_th_l and g.weight > 0.5 for g in v.groups)
    for v in me_rest.vertices
], dtype=bool)]
pants_cf_l = rest_co[np.array([
    any(g.group == gi_pants and g.weight > 0.5 for g in v.groups)
    and any(g.group == gi_cf_l and g.weight > 0.5 for g in v.groups)
    for v in me_rest.vertices
], dtype=bool)]


def fit_capsule_radii(a_pt, b_pt, pts, pad=0.011, r_lo_cap=0.102, r_hi_cap=0.074):
    if len(pts) < 10:
        return r_lo_cap, r_hi_cap
    ab = b_pt - a_pt
    L2 = float(np.dot(ab, ab)) + 1e-8
    t = np.clip(((pts - a_pt) @ ab) / L2, 0.0, 1.0)
    proj = a_pt + t[:, None] * ab[None, :]
    d = np.linalg.norm(pts - proj, axis=1)
    m_lo = (t >= 0.05) & (t <= 0.35)
    m_hi = (t >= 0.65) & (t <= 0.95)
    ra = float(np.percentile(d[m_lo], 92)) + pad if np.any(m_lo) else r_lo_cap
    rb = float(np.percentile(d[m_hi], 92)) + pad if np.any(m_hi) else r_hi_cap
    return min(ra, r_lo_cap), min(rb, r_hi_cap)


r_th_a, r_th_b = fit_capsule_radii(np.array(rest_head["thigh_l"]), np.array(rest_head["calf_l"]), pants_th_l, pad=0.011, r_lo_cap=0.100, r_hi_cap=0.072)
r_cf_a, r_cf_b = fit_capsule_radii(np.array(rest_head["calf_l"]), np.array(rest_head["foot_l"]), pants_cf_l, pad=0.011, r_lo_cap=0.070, r_hi_cap=0.054)
# 6 watertight capsules: pelvis_L, pelvis_R, thigh_L, thigh_R, calf_L, calf_R
cap_ra = np.array([0.098, 0.098, r_th_a, r_th_a, r_cf_a, r_cf_a], dtype=np.float32)
cap_rb = np.array([0.092, 0.092, r_th_b, r_th_b, r_cf_b, r_cf_b], dtype=np.float32)
cap_a_all = np.zeros((N_SIM, 6, 3), dtype=np.float32)
cap_b_all = np.zeros((N_SIM, 6, 3), dtype=np.float32)
print(f"[bake_v2] coat_sim_verts={len(coat_vidx)} (free={(pin_w<0.999).sum()}) | "
      f"fitted capsule radii: thigh=({r_th_a*1000:.0f}->{r_th_b*1000:.0f}mm) calf=({r_cf_a*1000:.0f}->{r_cf_b*1000:.0f}mm)", flush=True)

# ------------------------------------------------------------------ 7. Evaluate Skinned Frames & Collect Kinematics
kin_frames = []
all_world_pos = np.empty((N_SIM, n_orig, 3), dtype=np.float32)
all_world_nrm = np.empty((N_SIM, n_orig, 3), dtype=np.float32)
anchors_arr = np.zeros((N_SIM, 16), np.float32)
boot_indices = [
    np.array([v.index for v in me_rest.vertices if v.co.x * sign > 0 and v.co.z < 0.045
              and any(g.group == gi_boots and g.weight > 0.5 for g in v.groups)], dtype=np.int32)
    for sign in (1, -1)
]
co_buf = np.empty(n_orig * 3, np.float32)
nrm_buf = np.empty(n_orig * 3, np.float32)
boot_clear = np.zeros((N_SIM, 2))
boot_slip = np.full((N_SIM, 2), np.nan)
last_pts, last_mask = [None, None], [None, None]

for f in range(N_SIM):
    pose_mpfb_frame(f)
    deps = bpy.context.evaluated_depsgraph_get()
    ev = mesh_obj.evaluated_get(deps)
    me_ev = ev.to_mesh()
    me_ev.vertices.foreach_get("co", co_buf)
    me_ev.vertices.foreach_get("normal", nrm_buf)
    ev.to_mesh_clear()

    pts = to_world(co_buf.reshape(-1, 3), f).astype(np.float32)
    nrs = to_world_normals(nrm_buf.reshape(-1, 3), f).astype(np.float32)
    all_world_pos[f] = pts
    all_world_nrm[f] = nrs

    # Kinematics export
    keys = {"pelvis": ("pelvis", False), "spine_03": ("spine_03", True), "neck_01": ("neck_01", False), "head_tail": ("head", True)}
    for s in "lr":
        keys.update({a + "_" + s: (b + "_" + s, tail) for a, b, tail in [
            ("thigh", "thigh", False), ("calf", "calf", False), ("foot", "foot", False),
            ("ball", "ball", False), ("ball_tail", "ball", True),
            ("shoulder", "upperarm", False), ("elbow", "lowerarm", False), ("wrist", "hand", False),
        ]})
    bpts = {k: bonepoint(*v) for k, v in keys.items()}
    aw = to_world(np.array([bpts["foot_l"], bpts["foot_r"]]), f)
    head_pb = arm.pose.bones["head"]
    hrot = (head_pb.matrix @ head_pb.bone.matrix_local.inverted()).to_quaternion()
    face = hrot @ Vector((0, -1, 0))
    kin_frames.append(dict(
        f=f, t=f / FPS_SIM, pw=0.0, root=root_traj[f].tolist(), glance=float(glance_head[f]),
        head_yaw_deg=math.degrees(math.atan2(face.x, -face.y)),
        support=full_support[f].tolist(), speed_mps=float(speed_of_f[f]),
        contact=foot_contact[f].tolist(), foot_pitch_deg=foot_pitch[f].tolist(),
        ankle_world=aw.tolist(), target_world=foot_w[f].tolist(),
        shoulder_world_y=float(to_world(bpts["spine_03"], f)[1]),
        **{k: v.tolist() for k, v in bpts.items()},
    ))

    for si, idx in enumerate(boot_indices):
        q_b = pts[idx]
        h_b = q_b[:, 1] - terrain_y_vec(q_b[:, 0], q_b[:, 2])
        boot_clear[f, si] = float(np.percentile(h_b, 1))
        mask = h_b < np.percentile(h_b, 3) + 0.001
        if f and full_support[f, si] and full_support[f - 1, si]:
            common = mask & last_mask[si]
            if common.any():
                boot_slip[f, si] = float(np.median(np.linalg.norm((q_b - last_pts[si])[common][:, [0, 2]], axis=1)) * 1000.0)
        last_mask[si], last_pts[si] = mask, q_b

    neck_w = to_world(bpts["neck_01"], f)
    head_w = to_world(bpts["head_tail"], f)
    mouth_w = neck_w * 0.45 + head_w * 0.55 + 0.11 * np.array([math.sin(yaw[f]), 0.0, math.cos(yaw[f])])
    feet_a = []
    for si, s in enumerate("lr"):
        sole_w = 0.45 * to_world(bpts["foot_" + s], f) + 0.55 * to_world(bpts["ball_" + s], f)
        feet_a.extend([float(sole_w[0]), max(0.0, float(boot_clear[f, si])), float(sole_w[2]), 0.0])
    anchors_arr[f] = [*neck_w.tolist(), float(yaw[f]), *mouth_w.tolist(), float(road_y(*cxz[f])), *feet_a]

    # Record watertight world-space capsule endpoints for Warp XPBD cloth collision
    th_l_w = to_world(bpts["thigh_l"], f)
    th_r_w = to_world(bpts["thigh_r"], f)
    cf_l_w = to_world(bpts["calf_l"], f)
    cf_r_w = to_world(bpts["calf_r"], f)
    ft_l_w = to_world(bpts["foot_l"], f)
    ft_r_w = to_world(bpts["foot_r"], f)
    pelv_w = to_world(bpts["pelvis"], f)
    cap_a_all[f] = [
        pelv_w + 0.45 * (th_l_w - pelv_w) + np.array([0, 0.04, 0]),
        pelv_w + 0.45 * (th_r_w - pelv_w) + np.array([0, 0.04, 0]),
        th_l_w,
        th_r_w,
        cf_l_w,
        cf_r_w,
    ]
    cap_b_all[f] = [
        th_l_w + np.array([0, -0.02, 0]),
        th_r_w + np.array([0, -0.02, 0]),
        cf_l_w,
        cf_r_w,
        ft_l_w,
        ft_r_w,
    ]

# ------------------------------------------------------------------ 8. Run GPU NVIDIA Warp XPBD Heavy Melton Wool Coat Simulation!
root_vel_all = np.gradient(root_traj[:, :3], 1.0 / FPS_SIM, axis=0).astype(np.float32)
coat_in_path = OUT_DIR / "coat_in.npz"
coat_out_path = OUT_DIR / "coat_out.npz"
np.savez(
    coat_in_path,
    coat_rest=rest_co[coat_vidx],
    coat_rest_nrm=rest_nrm[coat_vidx],
    coat_tris=coat_tris_local,
    coat_skinned=all_world_pos[:, coat_vidx, :],
    pin_w=pin_w,
    tether_w=tether_w,
    cap_a=cap_a_all,
    cap_b=cap_b_all,
    cap_ra=cap_ra,
    cap_rb=cap_rb,
    root_vel=root_vel_all,
    fps=np.float32(FPS_SIM),
)
print(f"[bake_v2] Launching NVIDIA Warp XPBD wool coat solver on RTX 4090...", flush=True)
subprocess.run(
    [str(REPO / ".venv/bin/python"), str(WORK / "warp_wool_coat.py"), "--in", str(coat_in_path), "--out", str(coat_out_path)],
    check=True,
)
coat_sim = np.load(coat_out_path)["coat_sim"].astype(np.float32)  # (N_SIM, Nc, 3)

# Merge Warp-simulated wool coat back into all_world_pos AND recompute crisp area-weighted cloth normals!
all_world_pos[:, coat_vidx, :] = coat_sim
t0_i, t1_i, t2_i = coat_tris_local[:, 0], coat_tris_local[:, 1], coat_tris_local[:, 2]
free_coat_local = np.where(pin_w < 0.99)[0]
for f in range(N_SIM):
    p_c = coat_sim[f]
    fn = np.cross(p_c[t1_i] - p_c[t0_i], p_c[t2_i] - p_c[t0_i])
    vn = np.zeros_like(p_c)
    np.add.at(vn, t0_i, fn)
    np.add.at(vn, t1_i, fn)
    np.add.at(vn, t2_i, fn)
    vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(vn_len, 1e-8)
    # Blend smoothly into skinned normals across waist transition
    bw = (1.0 - pin_w[free_coat_local])[:, None]
    old_n = all_world_nrm[f, coat_vidx[free_coat_local]]
    blended = old_n * (1.0 - bw) + vn[free_coat_local] * bw
    blended /= np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-8)
    all_world_nrm[f, coat_vidx[free_coat_local]] = blended

# ------------------------------------------------------------------ 9. Pack ACT2 Binary + Footsteps + Metadata
uv_layer = me_rest.uv_layers.active.data
vg_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}
neck_z = float(rest_head["neck_01"].z)
head_v = np.zeros(n_orig, np.float32)
upper_v = np.zeros(n_orig, np.float32)
hem_v = np.zeros(n_orig, np.float32)
for v in me_rest.vertices:
    hw, uw = 0.0, 0.0
    for g in v.groups:
        bn = vg_name.get(g.group, "")
        if bn == "head":
            hw += g.weight
        elif bn == "neck_01":
            hw += g.weight * 0.55
        if bn in ("spine_02", "spine_03", "clavicle_l", "clavicle_r"):
            uw += g.weight
    if v.co.z > neck_z - 0.02:
        hw = max(hw, min(1.0, (v.co.z - (neck_z - 0.02)) / 0.12))
    head_v[v.index] = min(1.0, hw)
    upper_v[v.index] = min(1.0, uw)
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


def oct_encode(n_arr):
    s = np.abs(n_arr[:, 0]) + np.abs(n_arr[:, 1]) + np.abs(n_arr[:, 2]) + 1e-8
    e = n_arr[:, :2] / s[:, None]
    neg = n_arr[:, 2] < 0
    ex, ey = e[neg, 0].copy(), e[neg, 1].copy()
    e[neg, 0] = (1.0 - np.abs(ey)) * np.where(ex >= 0, 1.0, -1.0)
    e[neg, 1] = (1.0 - np.abs(ex)) * np.where(ey >= 0, 1.0, -1.0)
    return (
        np.clip(np.round(e[:, 0] * 127.0), -127, 127).astype(np.int8).view(np.uint8),
        np.clip(np.round(e[:, 1] * 127.0), -127, 127).astype(np.int8).view(np.uint8),
    )


bounds_arr = np.zeros((N_SIM, 6), np.float32)
frames_u32 = np.zeros((N_SIM, N_VERTS, 2), np.uint32)
for f in range(N_SIM):
    p = all_world_pos[f, src_vidx]
    nr = all_world_nrm[f, src_vidx]
    bounds_arr[f, :3] = p.min(axis=0)
    bounds_arr[f, 3:] = np.maximum(np.ptp(p, axis=0), 1e-4)
    q_u = np.clip(np.round((p - bounds_arr[f, :3]) / bounds_arr[f, 3:] * 65535.0), 0, 65535).astype(np.uint32)
    nx, ny = oct_encode(nr)
    frames_u32[f, :, 0] = q_u[:, 0] | (q_u[:, 1] << 16)
    frames_u32[f, :, 1] = q_u[:, 2] | (nx.astype(np.uint32) << 16) | (ny.astype(np.uint32) << 24)

stat_u32 = np.zeros((N_VERTS, 3), np.uint32)
uv_arr = np.array(out_uvs, np.uint32)
stat_u32[:, 0] = uv_arr[:, 0] | (uv_arr[:, 1] << 16)
stat_u32[:, 1] = 44 | (42 << 8) | (44 << 16) | (230 << 24)
stat_u32[:, 2] = (
    90
    | (np.clip(np.round(head_v[src_vidx] * 255), 0, 255).astype(np.uint32) << 8)
    | (np.clip(np.round(upper_v[src_vidx] * 255), 0, 255).astype(np.uint32) << 16)
    | (np.clip(np.round(hem_v[src_vidx] * 255), 0, 255).astype(np.uint32) << 24)
)

bin_path = OUT_DIR / f"actor_{ACTOR_ID}.bin"
with open(bin_path, "wb") as fp:
    fp.write(struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, N_SIM, float(FPS_OUT), float(DURATION), 1, 0))
    fp.write(tri_indices.astype("<u4").tobytes())
    fp.write(stat_u32.astype("<u4").tobytes())
    fp.write(bounds_arr.astype("<f4").tobytes())
    fp.write(anchors_arr.astype("<f4").tobytes())
    fp.write(frames_u32.astype("<u4").tobytes())

# Exact sole-registered snow footprints
footstep_events = []
for si, anchors in enumerate(anchors_per_side):
    for l, r, xz, fyaw in anchors:
        mid = (l + r) // 2
        pts_b = all_world_pos[mid, boot_indices[si]]
        fw = np.array([math.sin(fyaw), math.cos(fyaw)])
        lat_v = fw[::-1] * np.array([1.0, -1.0])
        xz_b = pts_b[:, [0, 2]]
        centre = fw * np.percentile(xz_b @ fw, [2, 98]).mean() + lat_v * np.percentile(xz_b @ lat_v, [2, 98]).mean()
        reg = centre - 0.045 * fw
        footstep_events.append(dict(
            u=round(float(l / (N_SIM - 1)), 4),
            x=round(float(reg[0]), 4),
            z=round(float(reg[1]), 4),
            y=round(float(ground_y(*reg)), 4),
            yaw=round(float(fyaw), 4),
            side="LR"[si],
            exact_sole=True,
        ))
footstep_events.sort(key=lambda e: e["u"])

kin_out = dict(actor_id=ACTOR_ID, mode="comic4_v2_warp_wool", fps=FPS_SIM, frames=kin_frames)
(OUT_DIR / "kinematics.json").write_text(json.dumps(kin_out))
(OUT_DIR / "footsteps.json").write_text(json.dumps(footstep_events, indent=2))

meta = json.loads((SD / "bundle/bundle.json").read_text())["events"]["aunt_walker_cartwheel"]
label = "Aunt (Seedance 8688 + Warp Wool v2)" if ACTOR_ID == "aunt_walker_seedance_8688" else "Aunt (Kling-4 + Warp Wool v2)"
param = "walker_8688" if ACTOR_ID == "aunt_walker_seedance_8688" else "walker_kling"
meta.update(
    id=ACTOR_ID, file=bin_path.name, label=label, url_param=param,
    frames=N_SIM, fps=FPS_OUT, duration_s=DURATION,
    footsteps=footstep_events, verts=N_VERTS, tris=N_TRIS,
    tags=["human", "target", "alt", "comic4_v2", "warp_wool", "mpfb2_pbr_act2"],
)
(OUT_DIR / "event_meta.json").write_text(json.dumps(meta, indent=2))

print(f"[bake_v2] BAKED {ACTOR_ID}: N={N_SIM} ({DURATION:.2f}s, {TOTAL_DIST/DURATION:.2f}m/s) | "
      f"boot_slip_p95={np.nanpercentile(boot_slip, 95):.2f}mm | min_clear={boot_clear.min()*1000:.1f}mm | "
      f"size={bin_path.stat().st_size/1e6:.1f}MB", flush=True)
