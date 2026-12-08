#!/usr/bin/env python3
"""
Production Scene 01c Integration for `louver_interceptor` (Pass 7):
  - Completely SEPARATE event/actor from `wall_hangar` (`id: "louver_interceptor"`, `hotkey: "8"`,
    `url_param: "interceptor"`, `persistent: false`, `couples: [{ id: "wall_hangar", offset_s: 0 }]`).
    Triggering `wall_hangar` alone (`hotkey: "7"` / `?hangar=...`) still opens/closes the EMPTY bay!
  - True 600 Hz 6-DOF Newtonian rigid-body + closed-loop SO(3) PD flight physics synchronized to
    `wall_hangar`'s 12.0 s `HangarCycle`:
      * t = 0.00..3.05 s: Docked nose-down inside `wall_hangar` (hidden while door closed 0..0.6 s,
        revealed as `wall_hangar`'s door swings open 0.6..3.0 s!).
      * t = 3.05..3.48 s: Electromagnetic kick-out clear of open doorway -> ballistic drop ->
        explosive 0.26 s mid-air snap-unfold w/ angular-momentum recoil!
      * t = 3.48..8.35 s: Silent 3.4 g Coanda thrust catch -> rock-solid self-balancing hover in
        the snowy dusk intersection -> crosswind gust rejection -> banked lateral recon glide &
        EO/IR seeker scan (while `wall_hangar` door begins closing behind it at t = 8.64 s).
      * t = 8.35..15.00 s: Smooth accelerating climb & departure OVER the snow-dusted terracotta
        roof ridge of the garage-door building facing the camera, vanishing naturally behind the
        far slope into the twilight mist!
  - Unified 2K Cycles PBR atlas (`actor_louver_interceptor_{albedo.jpg, normal.png, orm.png}` with
    opaque RGB ORM `rgba=False` so Chromium never premultiplies alpha=0!).
  - Exact shift-lens calibration matching `wall_hangar` to 0.00 mm (`VP_T=(0.4666, 0.6342)`,
    `scale=1.12`, `R_world`, `P_w_orig`, `M_shift`).
  - Packs live 3D camera-space `(pos, thrust01, vel, u_fold, jetDir, wakeActive)` into `ACT2`
    `anchors_arr[k, 0..11]` so `web/render_webgpu.js` drives real-time Coanda snow downwash &
    volumetric dusk fog wake disturbances!

Run dry-run physics/trajectory verification locally (no Blender needed):
  python3 harness/stages/event_interceptor_mount.py --scene scenes/01c-dusk-corner --dry-run

Run full 2K PBR bake + ACT2 export on GPU worker:
  blender -b --factory-startup \
    --python harness/stages/event_interceptor_mount.py -- \
    --scene scenes/01c-dusk-corner --size 2048 --fps 20 --duration 15.0
"""

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import bpy
    import bmesh
    from mathutils import Vector, Matrix, Quaternion, Euler
    HAS_BPY = True
except ImportError:
    HAS_BPY = False


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--machine", default="louver_interceptor")
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--duration", type=float, default=13.0)
    ap.add_argument("--dry-run", action="store_true", help="Run 6-DOF physics + trajectory check without Blender")
    return ap.parse_args(argv)


# =============================================================================
# EXACT CONSTANTS MATCHING Pass 7 louver_interceptor & wall_hangar
# =============================================================================
COM_LOCAL = np.array([0.0, 0.118, -0.012], dtype=np.float64)
HINGE_X = 0.0208
HINGE_Y = 0.1100
HINGE_Z = -0.0010
ANHEDRAL_DEG = 35.0
SWEEP_Y = -0.12


def solve_wing_fold_axis(side):
    anh = math.radians(ANHEDRAL_DEG)
    u1 = np.array([math.cos(anh), SWEEP_Y, -math.sin(anh)], dtype=float)
    u1 /= np.linalg.norm(u1)
    e1 = np.array([0.0, 0.0, -1.0], dtype=float)
    e1 = e1 - np.dot(e1, u1) * u1
    e1 /= np.linalg.norm(e1)
    z1 = np.cross(e1, u1)
    R = np.column_stack([e1, u1, z1])
    theta = math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) * 0.5)))
    ax_R = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float) / (2.0 * math.sin(theta))
    ax_R /= np.linalg.norm(ax_R)
    if side > 0:
        return np.array([ax_R[0], ax_R[1], ax_R[2]]), +theta
    else:
        return np.array([-ax_R[0], ax_R[1], ax_R[2]]), -theta


def rot_axis_np(axis, rad):
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-12 or abs(rad) < 1e-12:
        return np.eye(3)
    a = a / n
    c, s = math.cos(rad), math.sin(rad)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) * c + s * K + (1.0 - c) * np.outer(a, a)


def smooth5(x):
    x = max(0.0, min(1.0, x))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def dsmooth5(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return 30.0 * x * x * (1.0 - x) * (1.0 - x)


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=float)


def quat_to_mat3(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=float)


def mat3_to_quat_np(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def compute_hangar_mount_transform(scene_dir: Path):
    """Exact same projective-geometry shift-lens calibration as `event_machine_mount.py` (0.00 mm lock!)."""
    bjson = json.loads((scene_dir / "bundle" / "bundle.json").read_text())
    fx = float(bjson["air"]["fx"])
    fy = float(bjson["air"]["fy"])
    vp_u, vp_v = 0.4666, 0.6342
    shift_y = (vp_v - 0.5) / fy

    T_w = np.array([(vp_u - 0.5) / fx, 0.0, 1.0], dtype=np.float64)
    T_w /= np.linalg.norm(T_w)
    U_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    N_w = np.cross(U_w, T_w)
    N_w /= np.linalg.norm(N_w)
    if N_w[0] < 0:
        N_w = -N_w

    M_shift = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, -shift_y],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    info_path = scene_dir / "machines" / "wall_hangar" / "wall_hangar_info.json"
    skew_roll = skew_pitch = skew_yaw = 0.0
    if info_path.exists():
        inf = json.loads(info_path.read_text())
        sk = inf.get("imperfections", {}).get("mount_skew_deg", {})
        skew_roll = math.radians(sk.get("roll_deg", 0.0) * 0.55)
        skew_pitch = math.radians(sk.get("pitch_deg", 0.0) * 0.55)
        skew_yaw = math.radians(sk.get("yaw_deg", 0.0) * 0.55)
    # Exact Blender Euler XYZ = Rz @ Ry @ Rx
    cp, sp = math.cos(skew_pitch), math.sin(skew_pitch)
    cr, sr = math.cos(skew_roll), math.sin(skew_roll)
    cy, sy = math.cos(skew_yaw), math.sin(skew_yaw)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    Ry = np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    R_skew = Rz @ Ry @ Rx

    R_world = np.column_stack([T_w, N_w, U_w]) @ R_skew

    Z_box = 11.351
    u_ctr, v_ctr = 0.144, 0.442
    P_w_ctr = np.array([
        ((u_ctr - 0.5) / fx) * Z_box,
        ((vp_v - v_ctr) / fy) * Z_box,
        Z_box,
    ], dtype=np.float64)
    scale = 1.12
    H_box = 0.46 * scale
    P_w_orig = P_w_ctr - T_w * 0.08 - U_w * (0.52 * H_box) + N_w * 0.004
    return {
        "fx": fx, "fy": fy, "near_m": float(bjson["air"]["near_m"]),
        "shift_y": shift_y, "M_shift": M_shift,
        "R_world": R_world, "P_w_orig": P_w_orig, "scale": scale,
    }


def eval_departure_spline(t, t0=5.76, t1=13.0):
    """
    Smooth C2 sweeping 3/4 departure arc OVER the garage-door building's terracotta roof ridge:
      - Starts poised from hover at (0.35, 2.42, -0.42) AFTER pivoting cleanly in-place to face the climb heading!
      - Curves gracefully UP, RIGHT, and AWAY in a readable 3/4 profile across the garage-door building facade
        so the long tapered nose & black sapphire optic tip unmistakably LEAD the trajectory!
      - Clears cleanly OVER the snow-dusted terracotta roof ridge (t ≈ 9.7 s, Z ≈ 24 m, u ≈ 0.47, v ≈ 0.20)
        and cruises level past the ridge until depth.png naturally occludes it behind the roof (t ≈ 11.3 s)!
    """
    knots = [
        (5.76,   0.35,  2.42, -0.42),   # Poised hover after monotonic catch & clean in-place yaw pivot!
        (6.86,   1.70,  3.02,  0.42),   # Smooth sweeping nose-first launch & pitch-up
        (8.21,   5.25,  3.88,  2.45),   # Ascending 3/4 arc across upper facade
        (9.66,  11.20,  4.68,  5.25),   # Clearing cleanly OVER the terracotta roof ridge (sky silhouette!)
        (11.01, 18.40,  5.30,  5.55),   # Leveling out smoothly past the ridge (perspective glides behind tiles!)
        (13.00, 30.20,  6.05,  5.25),   # Far beyond back roof slope (100% occluded by roof in depth.png!)
    ]
    ts = np.array([k[0] for k in knots], dtype=float)
    ps = np.array([k[1:] for k in knots], dtype=float)

    m_tan = np.zeros_like(ps)
    n = len(knots)
    # Tiny forward initial tangent matching the exact post-pivot heading so start-of-climb is 100% nose-aligned!
    d0 = ps[1] - ps[0]
    m_tan[0] = (d0 / max(np.linalg.norm(d0), 1e-6)) * 0.15
    for i in range(1, n - 1):
        dt0 = ts[i] - ts[i - 1]
        dt1 = ts[i + 1] - ts[i]
        v0 = (ps[i] - ps[i - 1]) / dt0
        v1 = (ps[i + 1] - ps[i]) / dt1
        m_tan[i] = (v0 * dt1 + v1 * dt0) / (dt0 + dt1)
    m_tan[-1] = (ps[-1] - ps[-2]) / (ts[-1] - ts[-2])

    def sample_pos(tau):
        tau = max(ts[0], min(ts[-1], tau))
        i = int(np.searchsorted(ts, tau, side="right") - 1)
        i = max(0, min(n - 2, i))
        h = ts[i + 1] - ts[i]
        s = (tau - ts[i]) / h
        s2, s3 = s * s, s * s * s
        h00 = 2*s3 - 3*s2 + 1
        h10 = s3 - 2*s2 + s
        h01 = -2*s3 + 3*s2
        h11 = s3 - s2
        return h00 * ps[i] + h10 * h * m_tan[i] + h01 * ps[i + 1] + h11 * h * m_tan[i + 1]

    eps = 0.005
    p0 = sample_pos(t)
    pm = sample_pos(t - eps)
    pp = sample_pos(t + eps)
    v0 = (pp - pm) / (2.0 * eps)
    a0 = (pp - 2.0 * p0 + pm) / (eps * eps)

    # Exact yaw along horizontal flight velocity (nose +Y_b = [-sin(yaw), cos(yaw), 0])
    v_horiz = math.hypot(v0[0], v0[1])
    if v_horiz > 0.08:
        yaw_des = math.atan2(-v0[0], v0[1])
    else:
        yaw_des = math.atan2(-d0[0], d0[1])
    return p0, v0, a0, yaw_des


# =============================================================================
# TRUE 600 Hz 6-DOF RIGID-BODY + CLOSED-LOOP SELF-BALANCING FLIGHT SIMULATION
# =============================================================================
def simulate_scene_flight(fps=20, total_seconds=13.0):
    """
    Simulate in exact `wall_hangar`-local coordinates (origin at hangar bottom-center on wall Y=0!):
      +X: along left stucco wall deeper into the street (toward the garage-door building!)
      +Y: outward from left stucco wall into the snowy intersection (right across screen!)
      +Z: vertical UP (hangar bottom at Z=0.0, hangar bay center Z=0.25, snowy street ~ Z=-2.4 m)
    """
    n_frames = int(round(fps * total_seconds)) + 1  # inclusive 0..n_frames-1 -> u in [0, 1]
    dt_frame = 1.0 / fps
    substeps = 30
    dt = dt_frame / substeps  # 600 Hz!

    m = 0.92
    g_vec = np.array([0.0, 0.0, -9.81])
    I_folded = np.array([0.0072, 0.0011, 0.0074])
    I_open   = np.array([0.0086, 0.0052, 0.0112])

    ax_L, ang_L = solve_wing_fold_axis(-1)
    ax_R, ang_R = solve_wing_fold_axis(+1)
    p_hinge_L = np.array([-HINGE_X, HINGE_Y, HINGE_Z]) - COM_LOCAL
    p_hinge_R = np.array([+HINGE_X, HINGE_Y, HINGE_Z]) - COM_LOCAL
    r_noz_L0 = np.array([-0.056, 0.215 - HINGE_Y, +0.020 - HINGE_Z])
    r_noz_R0 = np.array([+0.056, 0.215 - HINGE_Y, +0.020 - HINGE_Z])
    f_dir_L0 = np.array([+0.984, 0.0, -0.180]); f_dir_L0 /= np.linalg.norm(f_dir_L0)
    f_dir_R0 = np.array([-0.984, 0.0, -0.180]); f_dir_R0 /= np.linalg.norm(f_dir_R0)

    def wing_mat(side, ax_f, ang_f, u_f, sw):
        Rf = rot_axis_np(ax_f, ang_f * u_f)
        u_t = smooth5((u_f - 0.50) / 0.50)
        R_trim = (
            rot_axis_np([0, 0, 1], side * sw[2] * u_t) @
            rot_axis_np([0, 1, 0], side * sw[1] * u_t) @
            rot_axis_np([1, 0, 0], sw[0] * u_t)
        )
        return R_trim @ Rf

    # Solve exact zero-torque hover spherical-shoulder trim
    best_eq = (0.0, 0.20)
    best_err = 1e9
    for sp_deg in np.linspace(-18.0, 18.0, 37):
        for sw_deg in np.linspace(5.0, 24.0, 20):
            sw_try = np.array([math.radians(sp_deg), 0.0, math.radians(sw_deg)])
            RwL = wing_mat(-1, ax_L, ang_L, 1.0, sw_try)
            RwR = wing_mat(+1, ax_R, ang_R, 1.0, sw_try)
            dL = RwL @ f_dir_L0; dR = RwR @ f_dir_R0
            pL = p_hinge_L + RwL @ r_noz_L0; pR = p_hinge_R + RwR @ r_noz_R0
            F_net = dL + dR
            tau_net = np.cross(pL, dL) + np.cross(pR, dR)
            err = abs(F_net[1]) * 3.0 + abs(tau_net[0]) * 40.0
            if F_net[2] > 1.2 and err < best_err:
                best_err = err
                best_eq = (math.radians(sp_deg), math.radians(sw_deg))
    PITCH_EQ, SWEEP_EQ = best_eq

    sw_eq = np.array([PITCH_EQ, 0.0, SWEEP_EQ])
    RwL0 = wing_mat(-1, ax_L, ang_L, 1.0, sw_eq)
    RwR0 = wing_mat(+1, ax_R, ang_R, 1.0, sw_eq)
    pL0 = p_hinge_L + RwL0 @ r_noz_L0; pR0 = p_hinge_R + RwR0 @ r_noz_R0
    dL0 = RwL0 @ f_dir_L0;             dR0 = RwR0 @ f_dir_R0
    F_eq = 0.5 * (dL0 + dR0)
    tau_roll_per_dT = 0.5 * (np.cross(pR0, dR0)[1] - np.cross(pL0, dL0)[1])
    eps = 0.02
    RwLp = wing_mat(-1, ax_L, ang_L, 1.0, sw_eq + [eps, 0, 0])
    RwRp = wing_mat(+1, ax_R, ang_R, 1.0, sw_eq + [eps, 0, 0])
    dLp = RwLp @ f_dir_L0; dRp = RwRp @ f_dir_R0
    pLp = p_hinge_L + RwLp @ r_noz_L0; pRp = p_hinge_R + RwRp @ r_noz_R0
    dTx_dpitch = ((np.cross(pLp, dLp)[0] + np.cross(pRp, dRp)[0]) - (np.cross(pL0, dL0)[0] + np.cross(pR0, dR0)[0])) / (2.0 * eps)
    RwRm = wing_mat(+1, ax_R, ang_R, 1.0, sw_eq + [-eps, 0, 0])
    dTz_dyaw = ((np.cross(pLp, dLp)[2] + np.cross(p_hinge_R + RwRm @ r_noz_R0, RwRm @ f_dir_R0)[2]) -
                (np.cross(pL0, dL0)[2] + np.cross(pR0, dR0)[2])) / (2.0 * eps)
    RwLs = wing_mat(-1, ax_L, ang_L, 1.0, sw_eq + [0, 0, eps])
    RwRs = wing_mat(+1, ax_R, ang_R, 1.0, sw_eq + [0, 0, eps])
    dTx_dsweep = ((np.cross(p_hinge_L + RwLs @ r_noz_L0, RwLs @ f_dir_L0)[0] +
                   np.cross(p_hinge_R + RwRs @ r_noz_R0, RwRs @ f_dir_R0)[0]) -
                  (np.cross(pL0, dL0)[0] + np.cross(pR0, dR0)[0])) / (2.0 * eps)

    # Docked NOSE-DOWN inside `wall_hangar` (exact match to approved launch sim, hangar bottom at Z = 0.0!)
    # Note: wall_hangar bay interior is X ∈ [-0.15, +0.15], Y ∈ [0.02, 0.19], Z ∈ [0.03, 0.43]
    R_dock = np.array([
        [1.0,  0.0,  0.0],
        [0.0,  0.0,  1.0],
        [0.0, -1.0,  0.0],
    ], dtype=float)
    pos_dock = np.array([0.0, 0.114, 0.298], dtype=float)

    pos = pos_dock.copy()
    vel = np.zeros(3)
    q = mat3_to_quat_np(R_dock)
    omega = np.zeros(3)

    T_L = 0.0
    T_R = 0.0
    sw_L = np.zeros(3)
    sw_R = np.zeros(3)
    u_fold = 0.0
    u_fold_vel = 0.0

    # Synchronized to `wall_hangar` 12.0 s single-swing `spring_inertial_once`:
    #   - 0.00..0.24 s: cam-lock unlatches (door closed -> interceptor hidden!)
    #   - 0.24..0.87 s: spring pops steel door briskly past 90° (reaching 104° at 0.99 s!)
    #   - 0.96 s: electromagnetic kick-out release JUST after door crosses 90° (door at ~103°!)
    #   - 1.10 s: explosive 0.26 s mid-air snap-unfold during free-fall drop!
    #   - 1.38 s: silent high-thrust Coanda catch after crisp elevation drop!
    #   - 3.26..3.76 s: winter crosswind gust rejection in foreground street hover!
    #   - 4.01..5.61 s: clean in-place yaw pivot toward the sweeping climb heading!
    #   - 5.76..13.00 s: accelerating nose-tangent climb & departure OVER the garage-door building's roof!
    #     (meanwhile wall_hangar does its single stay-arm rebound, rests calm, and closes cleanly behind!)
    T_RELEASE      = 0.96
    T_UNFOLD_START = 1.10
    T_THRUST_ON    = 1.38
    T_DEPART_START = 5.76

    history = []

    for k in range(n_frames):
        t_frame = k * dt_frame
        n_sub = 0 if k == 0 else substeps

        for sub in range(n_sub):
            t = (t_frame - dt_frame) + (sub + 1) * dt

            # 1. Wing Snap-Unfold Servo Dynamics
            if t < T_UNFOLD_START:
                u_target = 0.0
                kp_f, kd_f = 180.0, 26.0
            else:
                u_target = min(1.0, smooth5((t - T_UNFOLD_START) / 0.26))
                kp_f, kd_f = 560.0, 34.0
            u_acc = kp_f * (u_target - u_fold) - kd_f * u_fold_vel
            u_fold_vel += u_acc * dt
            u_fold = max(0.0, min(1.032, u_fold + u_fold_vel * dt))

            # 2. 6-DOF Rigid-Body Dynamics
            if t < T_RELEASE:
                pos = pos_dock.copy()
                if t > T_RELEASE - 0.12:
                    pos[1] += math.sin((t - (T_RELEASE - 0.12)) * 140.0) * 0.0004 * (t - (T_RELEASE - 0.12)) / 0.12
                vel[:] = 0.0
                q = mat3_to_quat_np(R_dock)
                omega[:] = 0.0
                T_L = T_R = 0.0
                sw_L[:] = 0.0
                sw_R[:] = 0.0
            else:
                R = quat_to_mat3(q)

                F_kick = np.zeros(3)
                tau_kick = np.zeros(3)
                if t < T_RELEASE + 0.10:
                    s_k = math.sin(math.pi * (t - T_RELEASE) / 0.10)
                    F_kick = np.array([0.0, 9.2 * s_k, 1.2 * s_k])
                    tau_kick = np.array([0.42 * s_k, 0.0055 * s_k, -0.0030 * s_k])

                tau_unfold_recoil = np.array([-0.014 * u_fold_vel, 0.0, 0.0])

                if t < T_THRUST_ON:
                    T_L_cmd = 0.0
                    T_R_cmd = 0.0
                    u_pre = smooth5((u_fold - 0.55) / 0.45)
                    sw_L_cmd = np.array([PITCH_EQ * u_pre, 0.0, SWEEP_EQ * u_pre])
                    sw_R_cmd = np.array([PITCH_EQ * u_pre, 0.0, SWEEP_EQ * u_pre])
                    tau_cmd = np.zeros(3)
                else:
                    t_fl = t - T_THRUST_ON
                    a_ff = np.zeros(3)
                    vectored_climb = False
                    if t < T_DEPART_START:
                        # Strictly monotonic C2 catch-and-glide reference (ZERO overshoot, ZERO tail-first pullback!) ->
                        # rock-steady hover with gentle attitude-only winter gust rejection ->
                        # poised IN-PLACE yaw pivot pointing the black optic nose straight along the upcoming climb!
                        T_GLIDE = 2.15  # 1.38..3.53 s smooth catch & glide to hover point
                        p_hov = np.array([0.35, 2.42, -0.42])
                        if t_fl < T_GLIDE:
                            s_g = t_fl / T_GLIDE
                            u_g = 1.0 - s_g
                            # Quartic Hermite matching (y0=0.34, vy0=0.57) -> (y1=2.42, vy1=0, ay1=0):
                            # strictly positive velocity everywhere, C2 zero-accel arrival at hover!
                            def q_hermite(p0_v, m0_v, p1_v):
                                dy = p1_v - p0_v
                                a_c = 4.0 * dy - m0_v
                                b_c = m0_v - 3.0 * dy
                                p_val = p1_v - (u_g ** 3) * (a_c + b_c * u_g)
                                v_val = (u_g ** 2) * (3.0 * a_c + 4.0 * b_c * u_g) / T_GLIDE
                                a_val = -u_g * (6.0 * a_c + 12.0 * b_c * u_g) / (T_GLIDE * T_GLIDE)
                                return p_val, v_val, a_val
                            xr, vxr, axr = q_hermite(0.00, 0.0, p_hov[0])
                            yr, vyr, ayr = q_hermite(0.34, 0.57 * T_GLIDE, p_hov[1])
                            sz = smooth5((t - 1.52) / 1.85)
                            dsz = dsmooth5((t - 1.52) / 1.85) / 1.85
                            zr = -0.96 + (p_hov[2] - (-0.96)) * sz
                            vzr = (p_hov[2] - (-0.96)) * dsz
                            p_des = np.array([xr, yr, zr])
                            v_des = np.array([vxr, vyr, vzr])
                            a_ff = np.array([axr, ayr, 0.0])
                        else:
                            p_des = p_hov.copy()
                            v_des = np.zeros(3)
                            a_ff = np.zeros(3)
                            if t > 3.55 and t < 5.71:
                                p_des[2] += 0.008 * math.sin((t - 3.55) * 2.1)
                        # Initial departure heading of the sweeping 3/4 arc: atan2(-(1.70-0.35), (3.02-2.42)) = -66.0°!
                        yaw_glide = math.atan2(-0.35, 2.42 - 0.34)  # -9.55°: nose strictly aligned with forward glide!
                        yaw_depart0 = math.atan2(-(1.70 - 0.35), (3.02 - 2.42))
                        if t < 3.95:
                            yaw_des = yaw_glide * smooth5((t - 1.45) / 1.15)
                        else:
                            # Pure in-place yaw turn (3.95..5.60 s): nose swings smoothly toward the climb arc BEFORE moving!
                            s_yaw = smooth5((t - 3.95) / 1.65)
                            yaw_des = yaw_glide * (1.0 - s_yaw) + yaw_depart0 * s_yaw
                        max_tilt = math.radians(16.0)
                        kp_p = np.array([8.5, 8.8, 14.5])
                        kd_v = np.array([7.6, 8.8, 9.2])
                    else:
                        # Exact nose-tangent vectored climb & roof-overflight departure!
                        vectored_climb = True
                        p_des, v_des, a_ff, yaw_des = eval_departure_spline(t, T_DEPART_START, total_seconds)
                        max_tilt = math.radians(36.0)
                        kp_p = np.array([9.0, 9.0, 15.0])
                        kd_v = np.array([6.0, 6.0, 8.5])

                    e_p = np.clip(p_des - pos, [-1.5, -1.5, -1.5], [1.5, 1.5, 1.5])
                    e_v = v_des - vel
                    u_eng = smooth5(t_fl / 0.08)
                    a_drag_ff = (0.14 * v_des + 0.06 * v_des * np.linalg.norm(v_des)) / m if vectored_climb else np.zeros(3)
                    a_des = kp_p * e_p + kd_v * e_v + a_ff + a_drag_ff - g_vec
                    F_des_w = m * a_des * u_eng
                    F_des_w[2] = max(0.0, F_des_w[2])
                    F_norm = np.linalg.norm(F_des_w)
                    F_max = 4.2 * m * 9.81
                    if F_norm > F_max:
                        F_des_w *= (F_max / F_norm)

                    if vectored_climb:
                        # EXACT 3D velocity-tangent nose alignment: the black sapphire optic tip (+Y_b) points
                        # DIRECTLY along the 3D flight velocity vector `v_des` throughout the entire climb & roof crest!
                        v_mag = float(np.linalg.norm(v_des))
                        h_fwd = np.array([-math.sin(yaw_des), math.cos(yaw_des), 0.0])
                        if v_mag > 0.25:
                            v_hat = v_des / v_mag
                            w_el = smooth5((t - T_DEPART_START) / 0.45)
                            y_des = (1.0 - w_el) * h_fwd + w_el * v_hat
                            y_des /= (np.linalg.norm(y_des) + 1e-9)
                        else:
                            y_des = h_fwd
                        # Slight natural aerodynamic bank into the sweeping curve while keeping dorsal side UP
                        up_ref = np.array([0.0, 0.0, 1.0]) + 0.05 * (F_des_w - np.dot(F_des_w, y_des) * y_des) / (m * 9.81)
                        x_des = np.cross(y_des, up_ref); x_des /= (np.linalg.norm(x_des) + 1e-9)
                        z_des = np.cross(x_des, y_des)
                        R_des = np.column_stack([x_des, y_des, z_des])
                    else:
                        z_des = F_des_w / (np.linalg.norm(F_des_w) + 1e-6)
                        if z_des[2] < math.cos(max_tilt):
                            xy = z_des[:2]
                            xy_n = np.linalg.norm(xy) + 1e-9
                            z_des = np.array([xy[0]/xy_n * math.sin(max_tilt), xy[1]/xy_n * math.sin(max_tilt), math.cos(max_tilt)])
                        h_fwd = np.array([-math.sin(yaw_des), math.cos(yaw_des), 0.0])
                        x_des = np.cross(h_fwd, z_des); x_des /= (np.linalg.norm(x_des) + 1e-9)
                        y_des = np.cross(z_des, x_des)
                        R_des = np.column_stack([x_des, y_des, z_des])

                    E_mat = 0.5 * (R_des.T @ R - R.T @ R_des)
                    e_rot = np.array([E_mat[2, 1], E_mat[0, 2], E_mat[1, 0]])
                    tau_cmd = -np.array([1.25, 0.78, 0.62]) * e_rot - np.array([0.23, 0.15, 0.14]) * omega

                    F_des_b = R.T @ F_des_w
                    T_coll = max(0.0, float(np.linalg.norm(F_des_b) if vectored_climb else F_des_b[2]) / max(0.55, float(F_eq[2])))
                    dT_roll = np.clip(tau_cmd[1] / tau_roll_per_dT, -0.45 * T_coll, +0.45 * T_coll)
                    T_L_cmd = max(0.0, 0.5 * T_coll - 0.5 * dT_roll)
                    T_R_cmd = max(0.0, 0.5 * T_coll + 0.5 * dT_roll)

                    T_eff = max(4.5, T_coll)
                    sgn_p = 1.0 if dTx_dpitch >= 0.0 else -1.0
                    sgn_y = 1.0 if dTz_dyaw >= 0.0 else -1.0
                    sgn_sw = 1.0 if dTx_dsweep >= 0.0 else -1.0

                    # Spherical-shoulder forward thrust vectoring: deflects both wing Coanda nozzles aft during
                    # nose-leading climb so the wings visibly angle to push the dart forward & up!
                    vec_pitch_ff = 0.0
                    if vectored_climb:
                        vec_ang = math.atan2(float(F_des_b[1]), max(2.0, float(F_des_b[2])))
                        vec_pitch_ff = np.clip(-vec_ang * 0.75, -0.42, +0.42)

                    dp_coll = np.clip(sgn_p * tau_cmd[0] / (max(0.03, abs(dTx_dpitch)) * T_eff), -0.26, +0.26)
                    dp_yaw  = np.clip(sgn_y * tau_cmd[2] / (max(0.03, abs(dTz_dyaw)) * T_eff), -0.22, +0.22)
                    dsw_coll = np.clip(sgn_sw * tau_cmd[0] / (max(0.03, abs(dTx_dsweep)) * T_eff) * 0.55, -0.14, +0.16)
                    dr_diff = np.clip(tau_cmd[1] * 1.4 - 0.12 * F_des_b[0] / T_eff, -0.18, +0.18)

                    sh_p = 0.012 * math.sin(t * 16.4) + 0.008 * math.sin(t * 27.9 + 1.1)
                    sh_r = 0.010 * math.sin(t * 18.7 + 0.7) + 0.007 * math.sin(t * 29.3 + 2.1)

                    sw_L_cmd = np.array([
                        np.clip(PITCH_EQ + vec_pitch_ff + dp_coll + dp_yaw + sh_p,  PITCH_EQ - 0.50, PITCH_EQ + 0.50),
                        np.clip(dr_diff + sh_r,                                     -0.20, +0.20),
                        np.clip(SWEEP_EQ + dsw_coll - 0.20 * dp_yaw,                 SWEEP_EQ - 0.16, SWEEP_EQ + 0.20),
                    ])
                    sw_R_cmd = np.array([
                        np.clip(PITCH_EQ + vec_pitch_ff + dp_coll - dp_yaw - sh_p * 0.85, PITCH_EQ - 0.50, PITCH_EQ + 0.50),
                        np.clip(-dr_diff + sh_r * 0.85,                                   -0.20, +0.20),
                        np.clip(SWEEP_EQ + dsw_coll + 0.20 * dp_yaw,                       SWEEP_EQ - 0.16, SWEEP_EQ + 0.20),
                    ])

                T_L += (T_L_cmd - T_L) * (dt / 0.032)
                T_R += (T_R_cmd - T_R) * (dt / 0.032)
                sw_L += (sw_L_cmd - sw_L) * (dt / 0.026)
                sw_R += (sw_R_cmd - sw_R) * (dt / 0.026)

                Rw_L = wing_mat(-1, ax_L, ang_L, u_fold, sw_L)
                Rw_R = wing_mat(+1, ax_R, ang_R, u_fold, sw_R)

                p_L_b = p_hinge_L + Rw_L @ r_noz_L0
                p_R_b = p_hinge_R + Rw_R @ r_noz_R0
                d_L_b = Rw_L @ f_dir_L0
                d_R_b = Rw_R @ f_dir_R0

                F_L_b = T_L * d_L_b
                F_R_b = T_R * d_R_b
                F_thrust_b = F_L_b + F_R_b
                tau_thrust_b = np.cross(p_L_b, F_L_b) + np.cross(p_R_b, F_R_b)

                # Closed-loop internal Coanda louver vectoring:
                # - In hover/glide: gentle micro-trim keeps horizontal position strictly monotonic without overshoot.
                # - In vectored climb: full forward/lateral vectoring drives clean nose-first climb over the roof!
                F_louver_vec_b = np.zeros(3)
                if t >= T_THRUST_ON:
                    tau_louver_assist = np.clip(tau_cmd - tau_thrust_b, [-0.55, -0.35, -0.30], [0.55, 0.35, 0.30]) * 0.85
                    F_err_b = F_des_b - F_thrust_b
                    if vectored_climb:
                        F_louver_vec_b = np.clip(F_err_b, [-4.5, -14.0, -4.0], [4.5, 16.0, 6.0]) * 0.85
                    else:
                        F_louver_vec_b = np.clip(F_err_b, [-4.5, -5.5, -2.5], [4.5, 5.5, 3.0]) * 0.88
                else:
                    tau_louver_assist = np.zeros(3)

                # Low sleek fuselage drag (carbon dart cuts winter air cleanly during roof climb!)
                F_drag_w = -0.14 * vel - 0.06 * vel * np.linalg.norm(vel)
                tau_damp_b = -np.array([0.015, 0.010, 0.015]) * omega

                # Winter crosswind micro-gust at t = 3.35..3.85 s (visibly rejected by active spherical shoulders
                # in roll/attitude WITHOUT pushing the craft backward tail-first!)
                F_gust_w = np.zeros(3)
                tau_gust_b = np.zeros(3)
                if 3.35 <= t <= 3.85:
                    sg = math.sin(math.pi * (t - 3.35) / 0.50) ** 1.5
                    F_gust_w = np.array([-0.14 * sg, +0.04 * sg, +0.12 * sg])
                    tau_gust_b = np.array([0.012 * sg, 0.042 * sg, -0.008 * sg])

                F_world = m * g_vec + (R @ (F_thrust_b + F_louver_vec_b)) + F_kick + F_drag_w + F_gust_w
                tau_body = tau_thrust_b + tau_louver_assist + tau_kick + tau_unfold_recoil + tau_damp_b + tau_gust_b

                I_diag = I_folded * (1.0 - min(1.0, u_fold)) + I_open * min(1.0, u_fold)
                alpha = (tau_body - np.cross(omega, I_diag * omega)) / I_diag

                vel = vel + (F_world / m) * dt
                pos = pos + vel * dt
                # Never collide with snowy street floor (~Z=-2.2 m relative to hangar bottom!)
                if pos[2] < -1.95:
                    pos[2] = -1.95
                    vel[2] = max(0.0, vel[2])

                omega = omega + alpha * dt
                dq = 0.5 * quat_mul(q, np.array([0.0, omega[0], omega[1], omega[2]]))
                q = q + dq * dt
                q /= np.linalg.norm(q)

        R_now = quat_to_mat3(q)
        Rw_L_now = wing_mat(-1, ax_L, ang_L, u_fold, sw_L)
        Rw_R_now = wing_mat(+1, ax_R, ang_R, u_fold, sw_R)

        # Net Coanda exhaust jet direction in hangar-local frame (OPPOSITE of net thrust vector!)
        f_net_b = T_L * (Rw_L_now @ f_dir_L0) + T_R * (Rw_R_now @ f_dir_R0)
        if np.linalg.norm(f_net_b) > 0.25:
            jet_loc = -(R_now @ f_net_b)
            jet_loc /= np.linalg.norm(jet_loc)
        else:
            jet_loc = np.array([0.0, 0.0, -1.0])

        o_yaw = 0.0
        if t_frame > 4.6 and t_frame < 9.5:
            o_yaw = math.radians(16.0) * math.sin((t_frame - 4.6) * 1.5) * smooth5((t_frame - 4.6) / 0.5) * (1.0 - smooth5((t_frame - 8.5) / 0.8))

        thrust01 = float(min(1.40, (T_L + T_R) / (2.0 * m * 9.81)))
        wake_active = float(smooth5((t_frame - T_RELEASE) / 0.14))

        history.append({
            "frame": k,
            "t": t_frame,
            "pos": pos.copy(),
            "vel": vel.copy(),
            "q": q.copy(),
            "R": R_now.copy(),
            "u_fold": float(u_fold),
            "Rw_L": Rw_L_now,
            "Rw_R": Rw_R_now,
            "T_L": float(T_L),
            "T_R": float(T_R),
            "thrust01": thrust01,
            "jet_loc": jet_loc,
            "wake_active": wake_active,
            "o_yaw": float(o_yaw),
        })

    return history


def verify_trajectory_in_scene(history, scene_dir: Path):
    cal = compute_hangar_mount_transform(scene_dir)
    d_norm = None
    try:
        from PIL import Image
        d_img = np.array(Image.open(scene_dir / "bundle" / "depth.png"), dtype=np.float32)
        if d_img.ndim == 3:
            d_img = d_img[..., 0]
        H, W = d_img.shape[:2]
        d_norm = d_img / (65535.0 if d_img.max() > 255.0 else 255.0)
    except Exception:
        H, W = 0, 0

    def loc_to_cam(p_loc):
        pw = cal["P_w_orig"] + cal["R_world"] @ (p_loc * cal["scale"])
        return cal["M_shift"] @ pw

    print(f"[sim] {len(history)} frames ({history[-1]['t']:.1f}s)", flush=True)
    z_min = min(h["pos"][2] for h in history)
    v_min = min(h["vel"][2] for h in history)
    T_max = max(h["T_L"] + h["T_R"] for h in history)
    print(f"[sim] drop={history[0]['pos'][2]-z_min:.2f}m, peak_vz={v_min:.2f} m/s, peak_T={T_max:.1f}N ({T_max/(0.92*9.81):.2f}g)", flush=True)

    for chk_t in (0.0, 0.90, 0.96, 1.20, 1.45, 2.2, 3.5, 5.0, 5.76, 7.0, 8.2, 9.6, 10.5, 11.4, 12.2, 13.0):
        h = min(history, key=lambda s: abs(s["t"] - chk_t))
        pc = loc_to_cam(h["pos"])
        u = 0.5 + cal["fx"] * pc[0] / pc[2]
        v = 0.5 - cal["fy"] * pc[1] / pc[2]
        vis = ""
        if d_norm is not None:
            px = int(np.clip(round(u * (W - 1)), 0, W - 1))
            py = int(np.clip(round(v * (H - 1)), 0, H - 1))
            inv = float(d_norm[py, px])
            zs = cal["near_m"] / inv if inv > 0.006 else 999.0
            vis = " | VISIBLE" if pc[2] < zs + 0.06 else f" | BEHIND(zs={zs:.1f})"
        fwd = h["R"] @ np.array([0, 1, 0])
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, fwd[2]))))
        print(f"  t={h['t']:5.2f}s loc=({h['pos'][0]:5.2f},{h['pos'][1]:4.2f},{h['pos'][2]:+5.2f}) "
              f"uv=({u:.3f},{v:.3f}) Z={pc[2]:4.1f}m pitch={pitch:+5.1f}° fold={h['u_fold']:.2f} "
              f"thr={h['thrust01']:.2f}{vis}", flush=True)


# =============================================================================
# BLENDER 2K CYCLES PBR BAKE + ACT2 EXPORT (runs on GPU worker)
# =============================================================================
def setup_cycles(scene, spp=32):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        cp = prefs.preferences
        for dev_type in ("OPTIX", "CUDA", "METAL"):
            try:
                cp.compute_device_type = dev_type
                cp.get_devices()
                devs = [d for d in cp.devices if d.type == dev_type]
                if devs:
                    for d in cp.devices:
                        d.use = (d.type == dev_type)
                    scene.cycles.device = "GPU"
                    print(f"[cycles] using {dev_type} ({len(devs)} GPUs)", flush=True)
                    return
            except Exception:
                pass
    scene.cycles.device = "CPU"


def save_np_image(arr_01, out_path, fmt="PNG", rgba=False):
    H, W = arr_01.shape[:2]
    buf = np.ones((H, W, 4), dtype=np.float32)
    if rgba and arr_01.shape[2] == 4:
        buf[:, :, :4] = np.clip(arr_01, 0.0, 1.0)
    else:
        buf[:, :, :3] = np.clip(arr_01[:, :, :3], 0.0, 1.0)
    buf = np.flipud(buf)
    im = bpy.data.images.new("_save_tmp", width=W, height=H, alpha=rgba)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(buf.ravel())
    im.filepath_raw = str(out_path)
    im.file_format = fmt
    if fmt == "JPEG":
        bpy.context.scene.render.image_settings.quality = 93
    im.save()
    bpy.data.images.remove(im)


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


def main():
    args = parse_args()
    scene_dir = Path(args.scene).resolve()

    # 1. Run true 600 Hz 6-DOF closed-loop physics simulation!
    history = simulate_scene_flight(fps=args.fps, total_seconds=args.duration)
    verify_trajectory_in_scene(history, scene_dir)
    if args.dry_run:
        return
    if not HAS_BPY:
        raise RuntimeError("Run inside Blender (without --dry-run) to bake PBR & export ACT2!")

    bundle_dir = scene_dir / "bundle"
    mach_dir = scene_dir / "machines" / args.machine
    blend_path = mach_dir / f"{args.machine}.blend"

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    setup_cycles(scene, spp=32)

    col = bpy.data.collections.get("LouverInterceptor") or bpy.context.scene.collection
    drone_rig = next(o for o in col.all_objects if o.type == "ARMATURE")
    export_objs = [o for o in col.all_objects if o.type == "MESH" and not o.get("bake_only", False)]
    print(f"[interceptor-mount] exporting {len(export_objs)} parts from {blend_path.name}", flush=True)

    # Clear existing animation & rig parent under CoM empty for exact 6-DOF rigid-body pivoting
    drone_rig.animation_data_clear()
    drone_rig.animation_data_create()
    drone_rig.animation_data.action = bpy.data.actions.new("InterceptorSceneFlight")

    com_empty = bpy.data.objects.new("InterceptorCoM", None)
    scene.collection.objects.link(com_empty)
    com_empty.rotation_mode = "QUATERNION"
    drone_rig.parent = com_empty
    drone_rig.location = Vector((-COM_LOCAL[0], -COM_LOCAL[1], -COM_LOCAL[2]))
    drone_rig.rotation_euler = (0.0, 0.0, 0.0)

    pb_wl = drone_rig.pose.bones["B_Wing_L"]
    pb_wr = drone_rig.pose.bones["B_Wing_R"]
    pb_op = drone_rig.pose.bones["B_Optic"]
    pb_fan = drone_rig.pose.bones.get("B_FrontFan")
    pb_wl.rotation_mode = "QUATERNION"
    pb_wr.rotation_mode = "QUATERNION"
    pb_op.rotation_mode = "XYZ"
    if pb_fan:
        pb_fan.rotation_mode = "XYZ"

    M_wl_rest = drone_rig.data.bones["B_Wing_L"].matrix_local.to_3x3()
    M_wr_rest = drone_rig.data.bones["B_Wing_R"].matrix_local.to_3x3()
    M_wl_inv  = M_wl_rest.inverted()
    M_wr_inv  = M_wr_rest.inverted()

    n_out = len(history)
    scene.render.fps = args.fps
    scene.frame_start = 0
    scene.frame_end = n_out - 1

    fan_ang = 0.0
    for h in history:
        f = h["frame"]
        com_empty.location = Vector((float(h["pos"][0]), float(h["pos"][1]), float(h["pos"][2])))
        com_empty.rotation_quaternion = Quaternion((float(h["q"][0]), float(h["q"][1]), float(h["q"][2]), float(h["q"][3])))
        com_empty.keyframe_insert("location", frame=f)
        com_empty.keyframe_insert("rotation_quaternion", frame=f)

        Rw_L_m = Matrix(((h["Rw_L"][0,0], h["Rw_L"][0,1], h["Rw_L"][0,2]),
                         (h["Rw_L"][1,0], h["Rw_L"][1,1], h["Rw_L"][1,2]),
                         (h["Rw_L"][2,0], h["Rw_L"][2,1], h["Rw_L"][2,2])))
        Rw_R_m = Matrix(((h["Rw_R"][0,0], h["Rw_R"][0,1], h["Rw_R"][0,2]),
                         (h["Rw_R"][1,0], h["Rw_R"][1,1], h["Rw_R"][1,2]),
                         (h["Rw_R"][2,0], h["Rw_R"][2,1], h["Rw_R"][2,2])))
        pb_wl.rotation_quaternion = (M_wl_inv @ Rw_L_m @ M_wl_rest).to_quaternion()
        pb_wr.rotation_quaternion = (M_wr_inv @ Rw_R_m @ M_wr_rest).to_quaternion()
        pb_wl.keyframe_insert("rotation_quaternion", frame=f)
        pb_wr.keyframe_insert("rotation_quaternion", frame=f)

        pb_op.rotation_euler = (0.0, 0.0, h["o_yaw"])
        pb_op.keyframe_insert("rotation_euler", frame=f)

        if pb_fan:
            # High-RPM ducted lift fan spin (non-harmonic angle increment per 20fps frame so blades strobe realistically!)
            if h["thrust01"] > 0.04 or h["wake_active"] > 0.05:
                fan_ang += (1.85 + 2.40 * min(1.3, h["thrust01"]))
            pb_fan.rotation_euler = (0.0, fan_ang, 0.0)
            pb_fan.keyframe_insert("rotation_euler", frame=f)

    # Smart UV pack unified 2K atlas across all 17 Pass-7 parts at neutral open hover frame!
    open_frame = min(n_out - 1, int(round(5.0 * args.fps)))
    scene.frame_set(open_frame)
    bpy.ops.object.select_all(action="DESELECT")
    for o in export_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = export_objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Build joined open-hover mesh for clean 2K Cycles PBR bake (zero folded-bay AO blackout!)
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    tmp = []
    for o in export_objs:
        eo = o.evaluated_get(deps)
        me = bpy.data.meshes.new_from_object(eo)
        me.transform(o.matrix_world)
        to = bpy.data.objects.new(f"_ibake_{o.name}", me)
        scene.collection.objects.link(to)
        tmp.append(to)
    bpy.ops.object.select_all(action="DESELECT")
    for to in tmp:
        to.select_set(True)
    bpy.context.view_layer.objects.active = tmp[0]
    bpy.ops.object.join()
    bake_obj = bpy.context.view_layer.objects.active

    orig_hide = [(o, o.hide_render) for o in export_objs]
    for o in export_objs:
        o.hide_render = True

    tex_size = args.size
    def mk_img(name):
        im = bpy.data.images.new(name, width=tex_size, height=tex_size, alpha=False)
        im.colorspace_settings.name = "Non-Color"
        return im

    img_col, img_nrm, img_rgh, img_ao, img_met = [mk_img(n) for n in ("b_alb", "b_nrm", "b_rgh", "b_ao", "b_met")]
    mats_used = list({m for m in bake_obj.data.materials if m is not None})
    bake_nodes = []
    for m in mats_used:
        nt = m.node_tree
        bn = nt.nodes.new("ShaderNodeTexImage")
        bn.name = "_IBAKE_TGT"
        bake_nodes.append((nt, bn))

    def set_tgt(im):
        for nt, bn in bake_nodes:
            bn.image = im
            nt.nodes.active = bn

    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    scene.render.bake.margin = 16
    bpy.ops.object.select_all(action="DESELECT")
    bake_obj.select_set(True)
    bpy.context.view_layer.objects.active = bake_obj

    for ptype, im in [("DIFFUSE", img_col), ("NORMAL", img_nrm), ("ROUGHNESS", img_rgh)]:
        set_tgt(im)
        bpy.ops.object.bake(type=ptype)
        print(f"[interceptor-bake] {ptype} done", flush=True)

    # Metallic pass via Emission
    saved_links = []
    for m in mats_used:
        nt = m.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        saved_links.append((nt, out, bsdf))
        em = nt.nodes.new("ShaderNodeEmission")
        em.name = "_ITMP_MET"
        met_in = bsdf.inputs["Metallic"]
        if met_in.is_linked:
            nt.links.new(met_in.links[0].from_socket, em.inputs["Color"])
        else:
            mv = met_in.default_value
            em.inputs["Color"].default_value = (mv, mv, mv, 1.0)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    set_tgt(img_met)
    bpy.ops.object.bake(type="EMIT")
    for nt, out, bsdf in saved_links:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        nt.nodes.remove(nt.nodes["_ITMP_MET"])
    print("[interceptor-bake] METALLIC done", flush=True)

    # Also bake Base Color for metallic materials (Cycles DIFFUSE bake returns black where Metallic=1.0!!):
    # Bake Base Color via Emission so titanium sockets, collar, and copper leads keep their exact metal albedo F0!
    img_base = mk_img("b_base")
    saved_links2 = []
    for m in mats_used:
        nt = m.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        saved_links2.append((nt, out, bsdf))
        em = nt.nodes.new("ShaderNodeEmission")
        em.name = "_ITMP_BC"
        bc_in = bsdf.inputs["Base Color"]
        if bc_in.is_linked:
            nt.links.new(bc_in.links[0].from_socket, em.inputs["Color"])
        else:
            em.inputs["Color"].default_value = tuple(bc_in.default_value)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    set_tgt(img_base)
    bpy.ops.object.bake(type="EMIT")
    for nt, out, bsdf in saved_links2:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        nt.nodes.remove(nt.nodes["_ITMP_BC"])
    print("[interceptor-bake] BASECOLOR (metal-safe) done", flush=True)

    # Crevice AO pass on open hover pose
    if scene.world is None:
        scene.world = bpy.data.worlds.new("_AO_World")
    try:
        scene.world.light_settings.distance = 0.14
    except Exception:
        pass
    set_tgt(img_ao)
    bpy.ops.object.bake(type="AO")
    print("[interceptor-bake] AO done", flush=True)

    for nt, bn in bake_nodes:
        nt.nodes.remove(bn)

    def to_np(im):
        return np.flipud(np.array(im.pixels[:], dtype=np.float32).reshape(tex_size, tex_size, 4))

    # Use metal-safe Base Color directly so brushed titanium & copper keep true F0 while obsidian carbon stays dark!
    col_lin = np.clip(to_np(img_base)[:, :, :3], 0.0, 1.0)
    col_srgb = np.where(col_lin <= 0.0031308, col_lin * 12.92, 1.055 * np.power(np.maximum(col_lin, 1e-6), 1.0 / 2.4) - 0.055)
    save_np_image(col_srgb, bundle_dir / f"actor_{args.machine}_albedo.jpg", fmt="JPEG", rgba=False)
    save_np_image(np.clip(to_np(img_nrm)[:, :, :3], 0.0, 1.0), bundle_dir / f"actor_{args.machine}_normal.png", fmt="PNG", rgba=False)
    # CRITICAL: Save ORM as opaque RGB (rgba=False -> alpha=255) so Chromium createImageBitmap never wipes RGB!
    ao_clean = np.clip(0.30 + 0.70 * to_np(img_ao)[:, :, 0], 0.30, 1.0)
    rgh_clean = np.clip(to_np(img_rgh)[:, :, 0], 0.08, 0.94)
    met_clean = np.clip(to_np(img_met)[:, :, 0], 0.0, 1.0)
    orm_rgb = np.stack([ao_clean, rgh_clean, met_clean], axis=-1)
    save_np_image(orm_rgb, bundle_dir / f"actor_{args.machine}_orm.png", fmt="PNG", rgba=False)

    bpy.data.objects.remove(bake_obj, do_unlink=True)
    for o, h in orig_hide:
        o.hide_render = h

    # 2. Exact wall_hangar shift-lens world transform!
    cal = compute_hangar_mount_transform(scene_dir)
    R_world = cal["R_world"]
    P_w_orig = cal["P_w_orig"]
    M_shift = cal["M_shift"]
    scale = cal["scale"]

    # 3. Deterministic UV-split topology table from frame 0
    scene.frame_set(0)
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    part_specs = []
    out_uvs = []
    tri_indices = []
    vert_base = 0

    for o in export_objs:
        eo = o.evaluated_get(deps)
        me = eo.to_mesh()
        me.calc_loop_triangles()
        uv_layer = me.uv_layers.active.data

        vmap = {}
        local_src_vidx = []
        for lt in me.loop_triangles:
            tri_v = []
            for li in lt.loops:
                vi = me.loops[li].vertex_index
                uv = uv_layer[li].uv
                qu = int(round(max(0.0, min(1.0, float(uv.x))) * 65535.0))
                qv = int(round(max(0.0, min(1.0, 1.0 - float(uv.y))) * 65535.0))
                key = (vi, qu, qv)
                nv = vmap.get(key)
                if nv is None:
                    nv = vert_base + len(local_src_vidx)
                    vmap[key] = nv
                    local_src_vidx.append(vi)
                    out_uvs.append((qu, qv))
                tri_v.append(nv)
            tri_indices.append(tri_v)
        part_specs.append((o, np.array(local_src_vidx, dtype=np.int32), len(me.vertices)))
        vert_base += len(local_src_vidx)
        eo.to_mesh_clear()

    N_VERTS = vert_base
    tri_indices = np.array(tri_indices, dtype=np.uint32)
    N_TRIS = len(tri_indices)
    print(f"[ACT2] topology: {N_VERTS} UV-split verts, {N_TRIS} tris, {n_out} frames @ {args.fps} fps", flush=True)

    bounds_arr = np.zeros((n_out, 6), dtype=np.float32)
    anchors_arr = np.zeros((n_out, 16), dtype=np.float32)
    frames_u32 = np.zeros((n_out, N_VERTS, 2), dtype=np.uint32)

    for k in range(n_out):
        scene.frame_set(k)
        deps.update()
        pos_parts = []
        nrm_parts = []
        for o, src_idx, _ in part_specs:
            eo = o.evaluated_get(deps)
            me = eo.to_mesh()
            n_v = len(me.vertices)
            cb = np.empty(n_v * 3, dtype=np.float32)
            nb = np.empty(n_v * 3, dtype=np.float32)
            me.vertices.foreach_get("co", cb)
            me.vertices.foreach_get("normal", nb)
            co_l = cb.reshape(n_v, 3)
            nr_l = nb.reshape(n_v, 3)

            mw = np.array(eo.matrix_world, dtype=np.float64)
            co_m = (co_l @ mw[:3, :3].T) + mw[:3, 3]
            nr_m = nr_l @ mw[:3, :3].T
            co_world = (co_m * scale) @ R_world.T + P_w_orig
            co_cam = co_world @ M_shift.T
            nr_cam = nr_m @ R_world.T
            nr_cam /= np.maximum(np.linalg.norm(nr_cam, axis=-1, keepdims=True), 1e-6)

            pos_parts.append(co_cam[src_idx].astype(np.float32))
            nrm_parts.append(nr_cam[src_idx].astype(np.float32))
            eo.to_mesh_clear()

        pos_w = np.concatenate(pos_parts, axis=0)
        nrm_w = np.concatenate(nrm_parts, axis=0)

        bmin = pos_w.min(axis=0)
        bspan = np.maximum(pos_w.max(axis=0) - bmin, 1e-4)
        bounds_arr[k, :3] = bmin
        bounds_arr[k, 3:] = bspan

        q = np.clip(np.round((pos_w - bmin) / bspan * 65535.0), 0, 65535).astype(np.uint32)
        ox, oy = oct_encode(nrm_w)
        frames_u32[k, :, 0] = q[:, 0] | (q[:, 1] << 16)
        frames_u32[k, :, 1] = q[:, 2] | (ox.astype(np.uint32) << 16) | (oy.astype(np.uint32) << 24)

        # Pack live 3D aerodynamic telemetry into anchors_arr[k, 0..11] for real-time WebGPU snow & fog dynamics!
        h = history[k]
        p_cam = (P_w_orig + R_world @ (h["pos"] * scale)) @ M_shift.T
        v_cam = (R_world @ (h["vel"] * scale)) @ M_shift.T
        j_cam = (R_world @ h["jet_loc"]) @ M_shift.T
        j_cam /= max(1e-6, float(np.linalg.norm(j_cam)))

        anchors_arr[k, 0:3] = p_cam.astype(np.float32)       # CoM position in WebGPU camera space (m)
        anchors_arr[k, 3]   = float(h["thrust01"])           # Normalized Coanda thrust power (0..1.4)
        anchors_arr[k, 4:7] = v_cam.astype(np.float32)       # 3D velocity in WebGPU camera space (m/s)
        anchors_arr[k, 7]   = float(h["u_fold"])             # Wing deployment fraction [0..1]
        anchors_arr[k, 8:11] = j_cam.astype(np.float32)      # Unit Coanda exhaust jet direction in camera space
        anchors_arr[k, 11]  = float(h["wake_active"])        # 0 while docked inside cabinet, 1 once airborne!

    stat_u32 = np.zeros((N_VERTS, 3), dtype=np.uint32)
    uv_arr = np.array(out_uvs, dtype=np.uint32)
    stat_u32[:, 0] = uv_arr[:, 0] | (uv_arr[:, 1] << 16)
    stat_u32[:, 1] = 36 | (37 << 8) | (40 << 16) | (120 << 24)
    stat_u32[:, 2] = 0

    bin_path = bundle_dir / f"actor_{args.machine}.bin"
    header = struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, n_out, float(args.fps), float(args.duration), 1, 0)
    with open(bin_path, "wb") as fp:
        fp.write(header)
        fp.write(tri_indices.astype("<u4").tobytes())
        fp.write(stat_u32.astype("<u4").tobytes())
        fp.write(bounds_arr.astype("<f4").tobytes())
        fp.write(anchors_arr.astype("<f4").tobytes())
        fp.write(frames_u32.astype("<u4").tobytes())

    mb = bin_path.stat().st_size / (1024 * 1024)
    print(f"[ACT2] WROTE {bin_path} ({mb:.2f} MB, {N_VERTS}v/{N_TRIS}t/{n_out}f @ {args.fps}fps)", flush=True)

    # Register as a SEPARATE event in bundle.json["events"]["louver_interceptor"], coupled to `wall_hangar`!
    bjson_path = bundle_dir / "bundle.json"
    bjson = json.loads(bjson_path.read_text())
    bjson.setdefault("events", {})
    bjson["events"][args.machine] = {
        "id": args.machine,
        "kind": "actor",
        "machine": True,
        "flying": True,
        "persistent": False,
        "file": bin_path.name,
        "textures": {
            "albedo": f"actor_{args.machine}_albedo.jpg",
            "normal": f"actor_{args.machine}_normal.png",
            "orm": f"actor_{args.machine}_orm.png",
        },
        "couples": [
            {"id": "wall_hangar", "offset_s": 0.0}
        ],
        "verts": int(N_VERTS),
        "tris": int(N_TRIS),
        "frames": int(n_out),
        "fps": int(args.fps),
        "duration_s": round(float(args.duration), 2),
        "label": "Interceptor launch",
        "hotkey": "8",
        "url_param": "interceptor",
        "lead_s": 0,
        "schedule": {"mode": "ambient", "period_s": 1320, "offset_s": 180, "jitter_s": 420, "salt": 211},
        "tags": ["machine", "drone", "interceptor"],
    }
    bjson_path.write_text(json.dumps(bjson, indent=2) + "\n")
    print(f"[bundle] registered SEPARATE event '{args.machine}' (hotkey 8, url_param 'interceptor', coupled -> wall_hangar)", flush=True)


if __name__ == "__main__":
    main()
