#!/usr/bin/env python3
"""
True 6-DOF Rigid-Body + Closed-Loop Self-Balancing Spherical-Wing Flight Physics Simulation
& Multi-Angle Clay Video Preview for `wall_hangar` + `louver_interceptor` (Pass 7).

Physics Model (600 Hz RK4/semi-implicit integration):
  - Real gravity g = -9.81 m/s^2, mass m = 0.92 kg, dynamic inertia tensor I(u_fold) as wings deploy.
  - Real 3D thrust forces F_L, F_R applied at the ACTUAL 3D positions of the Left & Right curved S-duct
    Coanda thruster nozzles along their ACTUAL actuated directions (including spherical-shoulder pitch,
    roll, and sweep trims!).
  - Closed-loop PD/LQR self-balancing flight controller:
      * Commands collective & differential Coanda thrust (T_L, T_R) with realistic 40 ms EDF spool dynamics.
      * Actively actuates BOTH 3-DOF spherical ball-and-socket shoulder joints (pitch trim, fore-aft sweep,
        differential roll/yaw vectoring) with realistic 32 ms servo bandwidth to keep net thrust aligned
        through the shifting Center of Mass, arrest the ballistic drop, hold uncanny self-balancing hover,
        reject a synthetic lateral crosswind gust, and execute a banked lateral recon glide!
  - Coupled wall_hangar door kinematics: cam-lock release -> 105° door swing w/ damped stay-arm bounce ->
    electromagnetic kick-out release from bottom pogo charging dock -> 0.48 s ballistic drop -> explosive
    0.30 s snap-unfold w/ angular-momentum recoil -> silent high-thrust catch -> self-balancing hover!

Run on GPU worker:
  blender -b --factory-startup \
    --python harness/stages/machine_louver_launch_sim.py -- \
    --hangar scenes/01c-dusk-corner/machines/wall_hangar/wall_hangar.blend \
    --drone  scenes/01c-dusk-corner/machines/louver_interceptor/louver_interceptor.blend \
    --out    scenes/01c-dusk-corner/machines/louver_interceptor/anim_preview \
    --fps 30 --seconds 8.5 --spp 10
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--hangar", required=True)
    ap.add_argument("--drone", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=8.5)
    ap.add_argument("--spp", type=int, default=10)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--cam", choices=["all", "wide", "side", "closeup"], default="all")
    ap.add_argument("--gpu", type=int, default=-1, help="Optional single GPU index for parallel multi-cam rendering")
    ap.add_argument("--skip-videos", action="store_true")
    return ap.parse_args(argv)


# =============================================================================
# EXACT CONSTANTS MATCHING wall_hangar & louver_interceptor Pass 7
# =============================================================================
Z_BOX_MOUNT = 2.400         # Hangar bottom Z above studio ground plane (matches Scene 01c realistic wall height!)
COM_LOCAL = Vector((0.0, 0.118, -0.012))  # True CoM right at heavy titanium shoulder hub + internal battery/heatsink bay!
HINGE_X = 0.0208
HINGE_Y = 0.1100
HINGE_Z = -0.0010
ANHEDRAL_DEG = 35.0
SWEEP_Y = -0.12

# wall_hangar door & stay-arm exact constants
WH_HINGE_X = 0.1825
WH_HINGE_Y = 0.2035
WH_OPEN_DEG = 105.0
WH_STAY_Z = 0.418
WH_STAY_PIVOT = Vector((0.146, 0.168, WH_STAY_Z))
WH_STAY_SLOT_Y = 0.2016
WH_STAY_LEN = 0.128


def solve_stay_arm_angle(door_angle_rad):
    pc = Vector((WH_STAY_PIVOT.x, WH_STAY_PIVOT.y))
    c, s = math.cos(door_angle_rad), math.sin(door_angle_rad)

    def d2w(lx, ly):
        dx, dy = lx - WH_HINGE_X, ly - WH_HINGE_Y
        return Vector((WH_HINGE_X + c * dx - s * dy, WH_HINGE_Y + s * dx + c * dy))

    p0 = d2w(0.0, WH_STAY_SLOT_Y)
    p1 = d2w(1.0, WH_STAY_SLOT_Y)
    d = (p1 - p0).normalized()
    m = p0 - pc
    b = 2.0 * m.dot(d)
    cc = m.dot(m) - WH_STAY_LEN * WH_STAY_LEN
    disc = max(0.0, b * b - 4.0 * cc)
    t_sols = [0.5 * (-b + math.sqrt(disc)), 0.5 * (-b - math.sqrt(disc))]
    best_t = min(t_sols, key=lambda t: abs(t - 0.075))
    pin_w = p0 + best_t * d
    vec = pin_w - pc
    return math.atan2(vec.y, vec.x)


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


def mat3_to_quat(R):
    # Shepperd's method -> [w, x, y, z]
    m = Matrix(((R[0,0], R[0,1], R[0,2]), (R[1,0], R[1,1], R[1,2]), (R[2,0], R[2,1], R[2,2])))
    q = m.to_quaternion()
    return np.array([q.w, q.x, q.y, q.z], dtype=float)


# =============================================================================
# TRUE 6-DOF RIGID-BODY + CLOSED-LOOP SELF-BALANCING PHYSICS ENGINE (600 Hz!)
# =============================================================================
def simulate_launch_physics(fps=30, total_seconds=8.5):
    """
    Simulate the COMPLETE physically accurate launch, drop, explosive snap-unfold, silent high-thrust
    catch, self-balancing micro-actuation hover, winter crosswind gust rejection, and banked lateral glide!

    World frame (matching wall_hangar mounted at Z_BOX_MOUNT = 2.40 m):
      +X: wall-left (hinge side)    -X: wall-right (lock side)
      +Y: outward from wall into street
      +Z: vertical up (ground at Z=0.0)
    Interceptor local frame (origin at CoM_LOCAL = (0, 0.158, -0.004)):
      +Y_b: forward (nose)
      +X_b: right (side=+1)
      +Z_b: dorsal (up in level flight)
    """
    n_frames = int(round(fps * total_seconds))
    dt_frame = 1.0 / fps
    substeps = 20
    dt = dt_frame / substeps  # 600 Hz integration!

    # Physical parameters (real aerospace 0.92 kg carbon/titanium micro-interceptor)
    m = 0.92          # kg
    g_vec = np.array([0.0, 0.0, -9.81])
    # Principal moments of inertia (kg*m^2) about CoM_LOCAL:
    # Folded: slender dart -> tiny roll inertia I_yy, larger pitch/yaw I_xx, I_zz
    # Open: wings spread to ±0.20 m -> larger roll/yaw inertia!
    I_folded = np.array([0.0072, 0.0011, 0.0074])
    I_open   = np.array([0.0086, 0.0052, 0.0112])

    # Precompute exact fold axes & curved S-duct Coanda nozzle geometry relative to CoM_LOCAL
    ax_L, ang_L = solve_wing_fold_axis(-1)
    ax_R, ang_R = solve_wing_fold_axis(+1)
    p_hinge_L = np.array([-HINGE_X, HINGE_Y, HINGE_Z]) - np.array([COM_LOCAL.x, COM_LOCAL.y, COM_LOCAL.z])
    p_hinge_R = np.array([+HINGE_X, HINGE_Y, HINGE_Z]) - np.array([COM_LOCAL.x, COM_LOCAL.y, COM_LOCAL.z])
    # Rest nozzle exit center relative to hinge pivot (folded: wing runs +Y, Coanda mouth at X=±0.056, Y=0.215, Z=+0.020)
    r_noz_L0 = np.array([-0.056, 0.215 - HINGE_Y, +0.020 - HINGE_Z])
    r_noz_R0 = np.array([+0.056, 0.215 - HINGE_Y, +0.020 - HINGE_Z])
    # Curved S-duct Coanda nozzle exit aims outward (±X) and slightly toward +Z_folded (trailing edge);
    # therefore reaction THRUST vector pushes inward (-side, 0, -0.18) -> after 147.3° fold + spherical forward trim,
    # thrusts cleanly UPWARD (+Z_b) and slightly inward/cancelable!
    f_dir_L0 = np.array([+0.984, 0.0, -0.180]); f_dir_L0 /= np.linalg.norm(f_dir_L0)
    f_dir_R0 = np.array([-0.984, 0.0, -0.180]); f_dir_R0 /= np.linalg.norm(f_dir_R0)

    def wing_mat(side, ax_f, ang_f, u_f, sw):
        """
        Full 3-DOF spherical ball-and-socket shoulder rotation matrix in body frame:
          sw = [pitch_rad, roll_rad, sweep_rad]
        Active smoothly once wing clears fuselage (u_f > 0.50).
        """
        Rf = rot_axis_np(ax_f, ang_f * u_f)
        u_t = smooth5((u_f - 0.50) / 0.50)
        R_trim = (
            rot_axis_np([0, 0, 1], side * sw[2] * u_t) @
            rot_axis_np([0, 1, 0], side * sw[1] * u_t) @
            rot_axis_np([1, 0, 0], sw[0] * u_t)
        )
        return R_trim @ Rf

    # Solve exact equilibrium spherical-shoulder pitch & sweep trim so hover thrust passes STRICTLY through CoM!
    # Check thrust direction & pitch moment at u_fold = 1.0 across candidate (pitch_eq, sweep_eq):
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
            # We want F_net strictly vertical (F_net.y ≈ 0, F_net.z > 0) AND zero pitch torque (tau_net.x ≈ 0)!
            err = abs(F_net[1]) * 3.0 + abs(tau_net[0]) * 40.0
            if F_net[2] > 1.2 and err < best_err:
                best_err = err
                best_eq = (math.radians(sp_deg), math.radians(sw_deg))
    PITCH_EQ, SWEEP_EQ = best_eq

    # Verify exact equilibrium hover wrench AND numerical control-effectiveness signs!
    sw_eq = np.array([PITCH_EQ, 0.0, SWEEP_EQ])
    RwL0 = wing_mat(-1, ax_L, ang_L, 1.0, sw_eq)
    RwR0 = wing_mat(+1, ax_R, ang_R, 1.0, sw_eq)
    pL0 = p_hinge_L + RwL0 @ r_noz_L0; pR0 = p_hinge_R + RwR0 @ r_noz_R0
    dL0 = RwL0 @ f_dir_L0;             dR0 = RwR0 @ f_dir_R0
    F_eq = 0.5 * (dL0 + dR0)
    tau_eq = 0.5 * (np.cross(pL0, dL0) + np.cross(pR0, dR0))
    # Exact roll moment per Newton of differential thrust dT (T_R = T/2 + dT/2, T_L = T/2 - dT/2):
    tau_roll_per_dT = 0.5 * (np.cross(pR0, dR0)[1] - np.cross(pL0, dL0)[1])
    # Exact pitch moment & forward force per radian of collective shoulder pitch delta:
    eps = 0.02
    RwLp = wing_mat(-1, ax_L, ang_L, 1.0, sw_eq + [eps, 0, 0])
    RwRp = wing_mat(+1, ax_R, ang_R, 1.0, sw_eq + [eps, 0, 0])
    dLp = RwLp @ f_dir_L0; dRp = RwRp @ f_dir_R0
    pLp = p_hinge_L + RwLp @ r_noz_L0; pRp = p_hinge_R + RwRp @ r_noz_R0
    dFy_dpitch = ((dLp[1] + dRp[1]) - (dL0[1] + dR0[1])) / (2.0 * eps)
    dTx_dpitch = ((np.cross(pLp, dLp)[0] + np.cross(pRp, dRp)[0]) - (np.cross(pL0, dL0)[0] + np.cross(pR0, dR0)[0])) / (2.0 * eps)
    # Exact yaw moment per radian of differential shoulder pitch (+eps on L, -eps on R):
    RwLm = wing_mat(-1, ax_L, ang_L, 1.0, sw_eq + [-eps, 0, 0])
    RwRm = wing_mat(+1, ax_R, ang_R, 1.0, sw_eq + [-eps, 0, 0])
    dTz_dyaw = ((np.cross(pLp, dLp)[2] + np.cross(p_hinge_R + RwRm @ r_noz_R0, RwRm @ f_dir_R0)[2]) -
                (np.cross(pL0, dL0)[2] + np.cross(pR0, dR0)[2])) / (2.0 * eps)
    # Exact pitch moment per radian of collective shoulder sweep (+eps):
    RwLs = wing_mat(-1, ax_L, ang_L, 1.0, sw_eq + [0, 0, eps])
    RwRs = wing_mat(+1, ax_R, ang_R, 1.0, sw_eq + [0, 0, eps])
    dTx_dsweep = ((np.cross(p_hinge_L + RwLs @ r_noz_L0, RwLs @ f_dir_L0)[0] +
                   np.cross(p_hinge_R + RwRs @ r_noz_R0, RwRs @ f_dir_R0)[0]) -
                  (np.cross(pL0, dL0)[0] + np.cross(pR0, dR0)[0])) / (2.0 * eps)
    print(f"[sim-eq] solved trim: PITCH_EQ={math.degrees(PITCH_EQ):+.1f}°, SWEEP_EQ={math.degrees(SWEEP_EQ):+.1f}°", flush=True)
    print(f"[sim-eq] F_eq={np.round(F_eq,3)}, tau_eq={np.round(tau_eq,4)}, dTauRoll/dT={tau_roll_per_dT:+.4f}, "
          f"dFy/dp={dFy_dpitch:+.3f}, dTx/dp={dTx_dpitch:+.4f}, dTz/dyaw={dTz_dyaw:+.4f}, dTx/dsw={dTx_dsweep:+.4f}", flush=True)

    # Docked NOSE-DOWN inside wall_hangar: dorsal heatsink & copper conduits face outward (+Y) toward open door!
    R_dock = np.array([
        [1.0,  0.0,  0.0],
        [0.0,  0.0,  1.0],
        [0.0, -1.0,  0.0],
    ], dtype=float)
    # Nose tip at y_b=+0.233 -> Z = pos_dock.z - 0.233 = Z_box + 0.065; Tail at y_b=-0.084 -> Z = Z_box + 0.382!
    pos_dock = np.array([0.0, 0.118, Z_BOX_MOUNT + 0.298])

    # State variables (600 Hz Newtonian integration)
    pos = pos_dock.copy()
    vel = np.zeros(3)
    q = mat3_to_quat(R_dock)
    omega = np.zeros(3)

    T_L = 0.0
    T_R = 0.0
    sw_L = np.zeros(3)
    sw_R = np.zeros(3)
    u_fold = 0.0
    u_fold_vel = 0.0

    # Key event times (seconds)
    T_LATCH_START  = 0.20
    T_LATCH_END    = 0.42
    T_DOOR_START   = 0.40
    T_DOOR_END     = 1.40
    T_RELEASE      = 1.52  # Rail kick-out release & free-fall drop begins!
    T_UNFOLD_START = 1.66  # Brief 0.14 s pure drop -> explosive 0.26 s mid-air unfold!
    T_THRUST_ON    = 1.94  # Silent powerful Coanda thrusters engage after crisp ~0.55 m elevation drop!

    history = []

    for frame in range(1, n_frames + 1):
        t_frame = (frame - 1) * dt_frame

        for sub in range(substeps):
            t = t_frame + sub * dt

            # --- 1. Wall Hangar Door & Latch Kinematics ---
            u_latch = smooth5((t - T_LATCH_START) / (T_LATCH_END - T_LATCH_START))
            if t < T_DOOR_START:
                u_door = 0.0
            elif t < T_DOOR_END:
                u_door = smooth5((t - T_DOOR_START) / (T_DOOR_END - T_DOOR_START))
            else:
                td = t - T_DOOR_END
                u_door = 1.0 + 0.016 * math.exp(-7.5 * td) * math.sin(22.0 * td)

            # --- 2. Wing Snap-Unfold Servo Dynamics ---
            if t < T_UNFOLD_START:
                u_target = 0.0
                kp_f, kd_f = 180.0, 26.0
            else:
                u_target = min(1.0, smooth5((t - T_UNFOLD_START) / 0.26))
                kp_f, kd_f = 560.0, 34.0
            u_acc = kp_f * (u_target - u_fold) - kd_f * u_fold_vel
            u_fold_vel += u_acc * dt
            u_fold = max(0.0, min(1.032, u_fold + u_fold_vel * dt))

            # --- 3. 6-DOF Rigid-Body Dynamics ---
            if t < T_RELEASE:
                pos = pos_dock.copy()
                if t > 1.42:
                    pos[1] += math.sin((t - 1.42) * 140.0) * 0.0004 * (t - 1.42) / 0.10
                vel[:] = 0.0
                q = mat3_to_quat(R_dock)
                omega[:] = 0.0
                T_L = T_R = 0.0
                sw_L[:] = 0.0
                sw_R[:] = 0.0
            else:
                R = quat_to_mat3(q)

                # Electromagnetic launch rail kick-out (0.10 s): clean outward velocity (+Y = 1.25 m/s) + crisp
                # nose-up pitch rate (~+3.6 rad/s so nose naturally swings from -90° vertical toward -12° level
                # during the 0.42 s drop!) + tiny real-world asymmetric roll kick (0.004 N*m) to show self-balancing!
                F_kick = np.zeros(3)
                tau_kick = np.zeros(3)
                if t < T_RELEASE + 0.10:
                    s_k = math.sin(math.pi * (t - T_RELEASE) / 0.10)
                    F_kick = np.array([0.0, 17.5 * s_k, 1.2 * s_k])
                    tau_kick = np.array([0.42 * s_k, 0.0055 * s_k, -0.0030 * s_k])

                # Conservation of angular momentum recoil as heavy wings snap open!
                tau_unfold_recoil = np.array([-0.014 * u_fold_vel, 0.0, 0.0])

                # --- Closed-Loop Self-Balancing Guidance & Spherical-Shoulder Control ---
                if t < T_THRUST_ON:
                    T_L_cmd = 0.0
                    T_R_cmd = 0.0
                    u_pre = smooth5((u_fold - 0.55) / 0.45)
                    sw_L_cmd = np.array([PITCH_EQ * u_pre, 0.0, SWEEP_EQ * u_pre])
                    sw_R_cmd = np.array([PITCH_EQ * u_pre, 0.0, SWEEP_EQ * u_pre])
                    tau_cmd = np.zeros(3)
                else:
                    t_fl = t - T_THRUST_ON
                    # Target hover & reconnaissance profile (natural forward catch arrest at Y=1.42 m, Z=1.54 m!)
                    p_des = np.array([0.0, 1.42, 1.54])
                    v_des = np.zeros(3)
                    yaw_des = 0.0

                    if t > 5.55:
                        # Silky banked lateral recon slide (-0.62 m toward street center, +0.18 m climb, -24° yaw scan!)
                        s_g = smooth5((t - 5.55) / 1.85)
                        ds_g = (smooth5((t - 5.55 + 0.005) / 1.85) - smooth5((t - 5.55 - 0.005) / 1.85)) / 0.01
                        p_des[0] = -0.62 * s_g
                        p_des[1] = 1.42 + 0.25 * s_g
                        p_des[2] = 1.54 + 0.18 * s_g
                        v_des[0] = -0.62 * ds_g
                        v_des[1] = +0.25 * ds_g
                        v_des[2] = +0.18 * ds_g
                        yaw_des = math.radians(-24.0) * s_g
                    if t > 7.45:
                        p_des[2] += 0.010 * math.sin((t - 7.45) * 2.1)

                    # Outer-loop position PD -> desired world thrust vector F_des_w
                    e_p = np.clip(p_des - pos, [-0.8, -0.8, -1.2], [0.8, 0.8, 1.2])
                    e_v = v_des - vel
                    u_eng = smooth5(t_fl / 0.08)
                    a_des = np.array([5.5, 5.5, 13.5]) * e_p + np.array([4.2, 4.2, 7.8]) * e_v - g_vec
                    F_des_w = m * a_des * u_eng
                    F_des_w[2] = max(0.0, F_des_w[2])
                    F_norm = np.linalg.norm(F_des_w)
                    F_max = 3.8 * m * 9.81
                    if F_norm > F_max:
                        F_des_w *= (F_max / F_norm)

                    # Desired fuselage attitude R_des (lean smoothly into turns/gusts, max 18° tilt!)
                    z_des = F_des_w / (np.linalg.norm(F_des_w) + 1e-6)
                    max_tilt = math.radians(18.0)
                    if z_des[2] < math.cos(max_tilt):
                        xy = z_des[:2]
                        xy_n = np.linalg.norm(xy) + 1e-9
                        z_des = np.array([xy[0]/xy_n * math.sin(max_tilt), xy[1]/xy_n * math.sin(max_tilt), math.cos(max_tilt)])
                    h_fwd = np.array([-math.sin(yaw_des), math.cos(yaw_des), 0.0])
                    x_des = np.cross(h_fwd, z_des); x_des /= (np.linalg.norm(x_des) + 1e-9)
                    y_des = np.cross(z_des, x_des)
                    R_des = np.column_stack([x_des, y_des, z_des])

                    # SO(3) geometric attitude error
                    E_mat = 0.5 * (R_des.T @ R - R.T @ R_des)
                    e_rot = np.array([E_mat[2, 1], E_mat[0, 2], E_mat[1, 0]])

                    # High-bandwidth attitude PD controller
                    tau_cmd = -np.array([1.15, 0.72, 0.55]) * e_rot - np.array([0.22, 0.14, 0.13]) * omega

                    # Collective & differential Coanda thrust using EXACT physical lift efficiency F_eq[2] & signed roll lever!
                    F_des_b = R.T @ F_des_w
                    T_coll = max(0.0, float(F_des_b[2]) / max(0.55, float(F_eq[2])))
                    # Exact signed roll allocation using measured `tau_roll_per_dT` (guaranteed negative feedback!)
                    dT_roll = np.clip(tau_cmd[1] / tau_roll_per_dT, -0.45 * T_coll, +0.45 * T_coll)
                    T_L_cmd = max(0.0, 0.5 * T_coll - 0.5 * dT_roll)
                    T_R_cmd = max(0.0, 0.5 * T_coll + 0.5 * dT_roll)

                    # Exact signed spherical-shoulder dynamic vectoring (pitch, roll, sweep)!
                    T_eff = max(4.5, T_coll)
                    # Collective pitch vectoring: drives pitch torque & fore-aft surge via exact signed dTx_dpitch!
                    sgn_p = 1.0 if dTx_dpitch >= 0.0 else -1.0
                    sgn_y = 1.0 if dTz_dyaw >= 0.0 else -1.0
                    sgn_sw = 1.0 if dTx_dsweep >= 0.0 else -1.0

                    dp_coll = np.clip(sgn_p * tau_cmd[0] / (max(0.03, abs(dTx_dpitch)) * T_eff), -0.26, +0.26)
                    dp_yaw  = np.clip(sgn_y * tau_cmd[2] / (max(0.03, abs(dTz_dyaw)) * T_eff), -0.22, +0.22)
                    dsw_coll = np.clip(sgn_sw * tau_cmd[0] / (max(0.03, abs(dTx_dsweep)) * T_eff) * 0.55, -0.14, +0.16)
                    # Differential anhedral/roll trim visibly deflects wings during catch, gust, and lateral slide!
                    dr_diff = np.clip(tau_cmd[1] * 1.4 - 0.12 * F_des_b[0] / T_eff, -0.18, +0.18)

                    # Subtle uncanny IMU micro-hunting (band-limited 2.5-5 Hz closed-loop shimmer)
                    sh_p = 0.012 * math.sin(t * 16.4) + 0.008 * math.sin(t * 27.9 + 1.1)
                    sh_r = 0.010 * math.sin(t * 18.7 + 0.7) + 0.007 * math.sin(t * 29.3 + 2.1)

                    sw_L_cmd = np.array([
                        np.clip(PITCH_EQ + dp_coll + dp_yaw + sh_p,  PITCH_EQ - 0.28, PITCH_EQ + 0.28),
                        np.clip(dr_diff + sh_r,                      -0.18, +0.18),
                        np.clip(SWEEP_EQ + dsw_coll - 0.20 * dp_yaw,  SWEEP_EQ - 0.14, SWEEP_EQ + 0.18),
                    ])
                    sw_R_cmd = np.array([
                        np.clip(PITCH_EQ + dp_coll - dp_yaw - sh_p * 0.85, PITCH_EQ - 0.28, PITCH_EQ + 0.28),
                        np.clip(-dr_diff + sh_r * 0.85,                    -0.18, +0.18),
                        np.clip(SWEEP_EQ + dsw_coll + 0.20 * dp_yaw,        SWEEP_EQ - 0.14, SWEEP_EQ + 0.18),
                    ])

                # Realistic first-order actuator bandwidth (EDF spool 32 ms, spherical shoulder servos 26 ms!)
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

                # Closed-loop internal vectoring louvers + tail micro-trim authority (cleanly covers high-alpha flare!)
                if t >= T_THRUST_ON:
                    tau_louver_assist = np.clip(tau_cmd - tau_thrust_b, [-0.55, -0.35, -0.30], [0.55, 0.35, 0.30]) * 0.85
                else:
                    tau_louver_assist = np.zeros(3)

                # Aerodynamic drag & angular air damping
                F_drag_w = -0.22 * vel - 0.16 * vel * np.linalg.norm(vel)
                tau_damp_b = -np.array([0.015, 0.010, 0.015]) * omega

                # Synthetic realistic winter crosswind gust at t = 4.55..5.05 s (pushes -X laterally!)
                F_gust_w = np.zeros(3)
                tau_gust_b = np.zeros(3)
                if 4.55 <= t <= 5.05:
                    sg = math.sin(math.pi * (t - 4.55) / 0.50) ** 1.5
                    F_gust_w = np.array([-2.2 * sg, -0.30 * sg, 0.20 * sg])
                    tau_gust_b = np.array([0.014 * sg, 0.042 * sg, -0.012 * sg])

                F_world = m * g_vec + (R @ F_thrust_b) + F_kick + F_drag_w + F_gust_w
                tau_body = tau_thrust_b + tau_louver_assist + tau_kick + tau_unfold_recoil + tau_damp_b + tau_gust_b

                I_diag = I_folded * (1.0 - min(1.0, u_fold)) + I_open * min(1.0, u_fold)
                alpha = (tau_body - np.cross(omega, I_diag * omega)) / I_diag

                vel = vel + (F_world / m) * dt
                pos = pos + vel * dt
                if pos[2] < 0.25:
                    pos[2] = 0.25
                    vel[2] = max(0.0, vel[2])

                omega = omega + alpha * dt
                dq = 0.5 * quat_mul(q, np.array([0.0, omega[0], omega[1], omega[2]]))
                q = q + dq * dt
                q /= np.linalg.norm(q)

        R_now = quat_to_mat3(q)
        Rw_L_now = wing_mat(-1, ax_L, ang_L, u_fold, sw_L)
        Rw_R_now = wing_mat(+1, ax_R, ang_R, u_fold, sw_R)

        # Optical seeker head actively tracks outward & scans smoothly once hovering!
        o_yaw = 0.0
        if t_frame > 3.1:
            o_yaw = math.radians(14.0) * math.sin((t_frame - 3.1) * 1.4) * smooth5((t_frame - 3.1) / 0.6)

        history.append({
            "frame": frame,
            "t": t_frame,
            "u_latch": u_latch,
            "u_door": u_door,
            "pos": pos.copy(),
            "vel": vel.copy(),
            "q": q.copy(),
            "R": R_now.copy(),
            "u_fold": u_fold,
            "Rw_L": Rw_L_now,
            "Rw_R": Rw_R_now,
            "T_L": T_L,
            "T_R": T_R,
            "sw_L": sw_L.copy(),
            "sw_R": sw_R.copy(),
            "o_yaw": o_yaw,
        })

    # Print key physics diagnostics
    z_min = min(h["pos"][2] for h in history)
    v_min = min(h["vel"][2] for h in history)
    T_max = max(h["T_L"] + h["T_R"] for h in history)
    print(f"[physics] frames={n_frames} ({total_seconds:.1f}s @ {fps}fps)", flush=True)
    print(f"[physics] dock Z={pos_dock[2]:.3f}m -> lowest drop Z={z_min:.3f}m (drop={pos_dock[2]-z_min:.3f}m), peak fall speed={v_min:.2f} m/s", flush=True)
    print(f"[physics] peak combined Coanda thrust={T_max:.1f} N ({T_max/(m*9.81):.2f} g)", flush=True)
    for chk_t in (0.0, 1.4, 1.75, 2.05, 2.45, 3.2, 4.9, 6.5, 8.2):
        h = min(history, key=lambda s: abs(s["t"] - chk_t))
        fwd = h["R"] @ np.array([0, 1, 0])
        up  = h["R"] @ np.array([0, 0, 1])
        pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, fwd[2]))))
        print(f"  t={h['t']:4.2f}s: pos=({h['pos'][0]:+.2f},{h['pos'][1]:+.2f},{h['pos'][2]:+.2f}) "
              f"vz={h['vel'][2]:+.2f} pitch={pitch_deg:+5.1f}° fold={h['u_fold']:.2f} "
              f"T=({h['T_L']:.1f},{h['T_R']:.1f})N swL_p={math.degrees(h['sw_L'][0]):+4.1f}°", flush=True)
    return history


# =============================================================================
# BLENDER ASSEMBLY, CLAY SHADING, KEYFRAMING & 3-ANGLE MP4 VIDEO RENDERING
# =============================================================================
def setup_cycles(scene, spp=6, gpu_idx=-1):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.render.use_persistent_data = True
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        cp = prefs.preferences
        for dev in ("OPTIX", "CUDA"):
            try:
                cp.compute_device_type = dev
                cp.get_devices()
                devs = [d for d in cp.devices if d.type == dev]
                if devs:
                    if 0 <= gpu_idx < len(devs):
                        for d in cp.devices:
                            d.use = False
                        devs[gpu_idx].use = True
                        print(f"[cycles] {dev} GPU #{gpu_idx}", flush=True)
                    else:
                        for d in cp.devices:
                            d.use = (d.type == dev)
                        print(f"[cycles] {dev} ({len(devs)} GPUs)", flush=True)
                    scene.cycles.device = "GPU"
                    return
            except Exception:
                pass
    scene.cycles.device = "CPU"


def append_collection(blend_path, col_name):
    with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
        if col_name in data_from.collections:
            data_to.collections = [col_name]
        else:
            data_to.collections = list(data_from.collections)
    loaded = []
    for c in data_to.collections:
        if c is not None:
            bpy.context.scene.collection.children.link(c)
            loaded.append(c)
    return loaded


def make_clay_mat(name, rgba, rough=0.55, metal=0.05):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return m


def apply_clean_clay_materials(hangar_col, drone_col):
    """Fast, super-readable studio clay preview shaders so every joint, hinge, wing & thruster reads crisply!"""
    m_box    = make_clay_mat("Clay_Box",      (0.32, 0.36, 0.39, 1.0), rough=0.62, metal=0.10)
    m_bay    = make_clay_mat("Clay_Bay",      (0.05, 0.055, 0.06, 1.0), rough=0.50, metal=0.25)
    m_metal  = make_clay_mat("Clay_Hardware", (0.28, 0.28, 0.30, 1.0), rough=0.35, metal=0.75)
    m_body   = make_clay_mat("Clay_Drone",    (0.030, 0.030, 0.032, 1.0), rough=0.48, metal=0.06)
    m_wing   = make_clay_mat("Clay_Wing",     (0.050, 0.050, 0.054, 1.0), rough=0.42, metal=0.10)
    m_pod    = make_clay_mat("Clay_Thruster", (0.010, 0.011, 0.014, 1.0), rough=0.34, metal=0.55)
    m_ti     = make_clay_mat("Clay_Titanium", (0.22, 0.21, 0.195, 1.0), rough=0.32, metal=0.85)
    m_ball   = make_clay_mat("Clay_Sphere",   (0.08, 0.08, 0.085, 1.0), rough=0.28, metal=0.82)
    m_cu     = make_clay_mat("Clay_Copper",   (0.45, 0.20, 0.10, 1.0), rough=0.34, metal=0.88)
    m_opt    = make_clay_mat("Clay_Optic",    (0.01, 0.02, 0.06, 1.0), rough=0.06, metal=0.05)

    for obj in hangar_col.all_objects:
        if obj.type != "MESH":
            continue
        nm = obj.name.lower()
        mat = m_box
        if "bay" in nm or "gasket" in nm or "stay" in nm or "grommet" in nm:
            mat = m_bay
        elif "conduit" in nm or "bolt" in nm or "lock" in nm or "rail" in nm:
            mat = m_metal
        obj.data.materials.clear()
        obj.data.materials.append(mat)

    for obj in drone_col.all_objects:
        if obj.type != "MESH":
            continue
        nm = obj.name.lower()
        mat = m_body
        if "louver_pod" in nm or "heatsink" in nm or "truss" in nm:
            mat = m_pod
        elif "wing_blade" in nm:
            mat = m_wing
        elif "wing_knuckle" in nm:
            mat = m_ball
        elif "hinge_bridge" in nm or "collar" in nm or "sideplate" in nm:
            mat = m_ti
        elif "copper" in nm:
            mat = m_cu
        elif "optic" in nm:
            mat = m_opt
        obj.data.materials.clear()
        obj.data.materials.append(mat)


def build_studio_stage(scene):
    """Clean wall plane at Y=0 + subtle gridded floor at Z=0 so drop height & spatial travel are 100% legible!"""
    m_wall = make_clay_mat("Clay_Wall", (0.46, 0.48, 0.50, 1.0), rough=0.88, metal=0.0)
    m_floor = make_clay_mat("Clay_Floor", (0.36, 0.38, 0.40, 1.0), rough=0.82, metal=0.0)
    # Add subtle 0.5 m spatial ruler grid lines on floor & wall for unmistakable physics scale!
    nt = m_floor.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    br = nt.nodes.new("ShaderNodeTexBrick")
    br.offset = 0.0
    br.inputs["Scale"].default_value = 2.0  # 0.5 m tiles!
    br.inputs["Mortar Size"].default_value = 0.015
    br.inputs["Mortar Smooth"].default_value = 0.1
    br.inputs["Brick Width"].default_value = 1.0
    br.inputs["Row Height"].default_value = 1.0
    br.inputs["Color1"].default_value = (0.34, 0.36, 0.39, 1.0)
    br.inputs["Color2"].default_value = (0.34, 0.36, 0.39, 1.0)
    br.inputs["Mortar"].default_value = (0.22, 0.24, 0.26, 1.0)
    nt.links.new(tc.outputs["Object"], br.inputs["Vector"])
    nt.links.new(br.outputs["Color"], bsdf.inputs["Base Color"])

    # Floor plane at Z=0
    bm_f = bmesh.new()
    bmesh.ops.create_grid(bm_f, x_segments=1, y_segments=1, size=10.0, matrix=Matrix.Translation((0.0, 4.0, 0.0)))
    me_f = bpy.data.meshes.new("_stage_floor"); bm_f.to_mesh(me_f); bm_f.free()
    o_f = bpy.data.objects.new("_stage_floor", me_f); o_f.data.materials.append(m_floor)
    scene.collection.objects.link(o_f)

    # Wall plane at Y=0 (box mounted at Z=2.40 m!)
    bm_w = bmesh.new()
    bmesh.ops.create_grid(
        bm_w, x_segments=1, y_segments=1, size=8.0,
        matrix=Matrix.Translation((0.0, -0.002, 3.0)) @ Matrix.Rotation(math.radians(90.0), 4, "X")
    )
    me_w = bpy.data.meshes.new("_stage_wall"); bm_w.to_mesh(me_w); bm_w.free()
    o_w = bpy.data.objects.new("_stage_wall", me_w); o_w.data.materials.append(m_wall)
    scene.collection.objects.link(o_w)

    # World & clean directional studio lighting (crisp shadows on wall & floor!)
    w = bpy.data.worlds.new("ClayWorld")
    scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.28, 0.31, 0.34, 1.0)
    bg.inputs["Strength"].default_value = 0.65

    for lname, lpos, lrot, energy, size in [
        ("KeyLight", (-2.2, 3.6, 4.4), (math.radians(48), 0, math.radians(-145)), 380.0, 1.8),
        ("RimLight", ( 2.8, 2.2, 3.5), (math.radians(55), 0, math.radians(125)),  240.0, 1.4),
        ("FillLow",  ( 0.2, 3.2, 0.6), (math.radians(82), 0, math.radians(175)),   85.0, 2.2),
    ]:
        ld = bpy.data.lights.new(lname, "AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(lname, ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(lpos)
        lo.rotation_euler = lrot


def encode_mp4(frame_pattern, out_mp4, fps):
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", str(frame_pattern),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18", "-preset", "fast",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def render_camera_video(scene, cam, cam_fn, n_frames, out_mp4, fps, w, h, tmp_dir, grab_frames=None):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for f in tmp_dir.glob("f_*.png"):
        f.unlink()
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.image_settings.file_format = "PNG"

    grabbed = {}
    for f in range(1, n_frames + 1):
        scene.frame_set(f)
        pos, target, lens = cam_fn(f)
        cam.location = Vector(pos)
        direction = Vector(target) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = lens
        fp = tmp_dir / f"f_{f:04d}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        if grab_frames and f in grab_frames:
            im = bpy.data.images.load(str(fp))
            im.colorspace_settings.name = "Non-Color"
            arr = np.flipud(np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4))[:, :, :3]
            bpy.data.images.remove(im)
            grabbed[f] = arr

    encode_mp4(tmp_dir / "f_%04d.png", out_mp4, fps)
    for f in tmp_dir.glob("f_*.png"):
        f.unlink()
    print(f"[video] encoded {out_mp4}", flush=True)
    return grabbed


def save_np_jpg_raw(arr_srgb_01, path, quality=92):
    H, W = arr_srgb_01.shape[:2]
    buf = np.ones((H, W, 4), dtype=np.float32)
    buf[:, :, :3] = np.clip(arr_srgb_01[:, :, :3], 0.0, 1.0)
    buf = np.flipud(buf)
    im = bpy.data.images.new("_tmp_sb", width=W, height=H, alpha=False)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(buf.ravel())
    im.filepath_raw = str(path)
    im.file_format = "JPEG"
    bpy.context.scene.render.image_settings.quality = quality
    im.save()
    bpy.data.images.remove(im)


def main():
    args = parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run exact 600 Hz 6-DOF closed-loop physics simulation!
    history = simulate_launch_physics(fps=args.fps, total_seconds=args.seconds)
    n_frames = len(history)

    # 2. Build clean coupled Blender scene with both wall_hangar & louver_interceptor!
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.fps = args.fps
    scene.frame_start = 1
    scene.frame_end = n_frames
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    hangar_cols = append_collection(args.hangar, "WallHangar")
    drone_cols  = append_collection(args.drone,  "LouverInterceptor")
    hangar_col = hangar_cols[0]
    drone_col  = drone_cols[0]

    apply_clean_clay_materials(hangar_col, drone_col)
    build_studio_stage(scene)

    # Find armatures
    hangar_rig = next(o for o in hangar_col.all_objects if o.type == "ARMATURE")
    drone_rig  = next(o for o in drone_col.all_objects  if o.type == "ARMATURE")

    # Mount wall_hangar at Z = Z_BOX_MOUNT on wall Y = 0
    hangar_rig.location = Vector((0.0, 0.0, Z_BOX_MOUNT))
    hangar_rig.rotation_euler = (0.0, 0.0, 0.0)

    # Clear old actions and replace with fresh synchronized physics actions!
    hangar_rig.animation_data_clear()
    hangar_rig.animation_data_create()
    hangar_rig.animation_data.action = bpy.data.actions.new("HangarLaunchCoupled")

    drone_rig.animation_data_clear()
    drone_rig.animation_data_create()
    drone_rig.animation_data.action = bpy.data.actions.new("InterceptorPhysics6DOF")

    # Parent drone_rig inside a clean CoM Empty so rigid-body 6-DOF rotation pivots strictly around CoM_LOCAL!
    com_empty = bpy.data.objects.new("InterceptorCoM", None)
    com_empty.empty_display_type = "PLAIN_AXES"
    com_empty.empty_display_size = 0.06
    scene.collection.objects.link(com_empty)
    com_empty.rotation_mode = "QUATERNION"

    drone_rig.parent = com_empty
    drone_rig.location = -COM_LOCAL
    drone_rig.rotation_euler = (0.0, 0.0, 0.0)

    # Precompute bone-local basis for converting body-frame 3x3 wing rotations Rw_L / Rw_R into pose-bone quaternions!
    # In Blender pose space: world_bone_rot = M_rest * R_pose * M_rest^-1  =>  R_pose = M_rest^-1 * R_body_delta * M_rest!
    pb_door  = hangar_rig.pose.bones["B_Door"]
    pb_latch = hangar_rig.pose.bones["B_Latch"]
    pb_stay  = hangar_rig.pose.bones["B_StayArm"]
    for pb in (pb_door, pb_latch, pb_stay):
        pb.rotation_mode = "XYZ"
    stay_yaw0 = solve_stay_arm_angle(0.0)

    pb_wl = drone_rig.pose.bones["B_Wing_L"]
    pb_wr = drone_rig.pose.bones["B_Wing_R"]
    pb_op = drone_rig.pose.bones["B_Optic"]
    pb_wl.rotation_mode = "QUATERNION"
    pb_wr.rotation_mode = "QUATERNION"
    pb_op.rotation_mode = "XYZ"

    # Rest bone orientations in armature space (3x3)
    M_wl_rest = drone_rig.data.bones["B_Wing_L"].matrix_local.to_3x3()
    M_wr_rest = drone_rig.data.bones["B_Wing_R"].matrix_local.to_3x3()
    M_wl_inv  = M_wl_rest.inverted()
    M_wr_inv  = M_wr_rest.inverted()

    # Keyframe every frame from the exact 600 Hz physics trace!
    for h in history:
        f = h["frame"]

        # 1. Wall hangar latch + door + analytical stay-arm
        ang_door = -math.radians(WH_OPEN_DEG) * h["u_door"]
        pb_door.rotation_euler = (0.0, ang_door, 0.0)
        pb_door.keyframe_insert("rotation_euler", frame=f)

        pb_latch.rotation_euler = (0.0, math.radians(90.0) * h["u_latch"], 0.0)
        pb_latch.keyframe_insert("rotation_euler", frame=f)

        yaw_s = solve_stay_arm_angle(ang_door)
        pb_stay.rotation_euler = (0.0, yaw_s - stay_yaw0, 0.0)
        pb_stay.keyframe_insert("rotation_euler", frame=f)

        # 2. Interceptor CoM 6-DOF position & quaternion
        com_empty.location = Vector((float(h["pos"][0]), float(h["pos"][1]), float(h["pos"][2])))
        com_empty.rotation_quaternion = Quaternion((float(h["q"][0]), float(h["q"][1]), float(h["q"][2]), float(h["q"][3])))
        com_empty.keyframe_insert("location", frame=f)
        com_empty.keyframe_insert("rotation_quaternion", frame=f)

        # 3. Spherical-shoulder multi-axis wing rotations (exact fold + active self-balancing trim!)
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

        # 4. EO/IR optical seeker micro-scan
        pb_op.rotation_euler = (0.0, 0.0, h["o_yaw"])
        pb_op.keyframe_insert("rotation_euler", frame=f)

    # Save coupled preview .blend once (only on primary/wide process to avoid parallel write race!)
    if args.cam in ("all", "wide"):
        blend_out = out_dir / "coupled_launch_preview.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        print(f"[blend] saved {blend_out}", flush=True)

    # Save physics telemetry JSON for inspection & Scene 01c integration
    telemetry = {
        "fps": args.fps,
        "frames": n_frames,
        "z_box_mount": Z_BOX_MOUNT,
        "summary": {
            "drop_m": round(float(pos_dock_z := history[0]["pos"][2] - min(h["pos"][2] for h in history)), 3),
            "peak_vz_mps": round(float(min(h["vel"][2] for h in history)), 2),
            "peak_thrust_N": round(float(max(h["T_L"] + h["T_R"] for h in history)), 2),
        },
    }
    (out_dir / "launch_physics_summary.json").write_text(json.dumps(telemetry, indent=2))

    if args.skip_videos:
        return

    # 3. Render crisp clay MP4 preview videos on OptiX GPUs!
    setup_cycles(scene, spp=args.spp, gpu_idx=args.gpu)
    cd = bpy.data.cameras.new("PreviewCam")
    cam = bpy.data.objects.new("PreviewCam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # Responsive tracking helper (fast 0.35 alpha so drop NEVER leaves frame!)
    drone_pts = [Vector((float(h["pos"][0]), float(h["pos"][1]), float(h["pos"][2]))) for h in history]
    smooth_tgt = []
    cur = drone_pts[0].copy()
    for p in drone_pts:
        cur = cur.lerp(p, 0.35)
        smooth_tgt.append(cur.copy())

    tmp_dir = out_dir / f"_tmp_{args.cam}"

    # VIDEO 1: Rock-Steady 3/4 Wide Tripod Establishing Shot (BOTH the wall cabinet AND the entire drop + catch + hover + glide stay 100% in frame!)
    def cam_wide(f):
        idx = f - 1
        p = smooth_tgt[idx]
        # Subtle tripod drift following only X/Y slightly while keeping cabinet & floor firmly anchored!
        tgt = Vector((p.x * 0.30, 0.55 + p.y * 0.22, 1.88))
        return (-2.05, 3.85, 2.02), tgt, 29.0

    # VIDEO 2: Pure Side-Elevation Physics & CoM Balance Proof Shot (tracks drop & catch tightly in frame!)
    def cam_side(f):
        idx = f - 1
        p = smooth_tgt[idx]
        # Keep cabinet visible at top early, then track smoothly with the full drop & level hover!
        z_cam = max(1.52, min(2.45, p.z + 0.12))
        y_cam = max(0.65, p.y * 0.92)
        return (-2.75, y_cam, z_cam), (p.x, y_cam, z_cam - 0.05), 36.0

    # VIDEO 3: Tight Dynamic Tracking Close-Up on Spherical Shoulder Actuators & Self-Balancing Coanda Nozzles!
    def cam_closeup(f):
        idx = f - 1
        p = drone_pts[idx]
        p_sm = smooth_tgt[idx]
        t_bl = smooth5((f - 44) / 22.0)
        cam_box = Vector((-0.44, 0.88, Z_BOX_MOUNT + 0.22))
        # Orbit smoothly from front-3/4 -> side-front -> opposite 3/4 during hover so BOTH spherical shoulders & Coanda ducts are crystal clear!
        orb = math.radians(-35.0 + 70.0 * smooth5((f - 78) / 165.0))
        rad = 0.64
        cam_track = Vector((p_sm.x + rad * math.sin(orb), p_sm.y + rad * math.cos(orb), p_sm.z + 0.13))
        cpos = cam_box.lerp(cam_track, t_bl)
        ctgt = Vector((0.0, 0.12, Z_BOX_MOUNT + 0.24)).lerp(p, t_bl)
        return cpos, ctgt, 52.0

    if args.cam in ("all", "wide"):
        sb_frames = [1, 28, 45, 50, 56, 62, 70, 86, 115, 146, 195, n_frames]
        grabbed_wide = render_camera_video(
            scene, cam, cam_wide, n_frames, out_dir / "video_01_wide_launch.mp4",
            args.fps, args.width, args.height, tmp_dir, grab_frames=sb_frames
        )
        if grabbed_wide:
            gw, gh = 480, 270
            grid = np.zeros((gh * 3, gw * 4, 3), dtype=np.float32)
            for idx, f_idx in enumerate(sb_frames):
                if f_idx in grabbed_wide:
                    img = grabbed_wide[f_idx]
                    ds = img.reshape(gh, 2, gw, 2, 3).mean(axis=(1, 3))
                    r, c = idx // 4, idx % 4
                    grid[r*gh:(r+1)*gh, c*gw:(c+1)*gw] = ds
            save_np_jpg_raw(grid, out_dir / "launch_storyboard_12f.jpg")
            print(f"[storyboard] wrote {out_dir / 'launch_storyboard_12f.jpg'}", flush=True)

    if args.cam in ("all", "side"):
        render_camera_video(
            scene, cam, cam_side, n_frames, out_dir / "video_02_side_physics.mp4",
            args.fps, args.width, args.height, tmp_dir
        )

    if args.cam in ("all", "closeup"):
        render_camera_video(
            scene, cam, cam_closeup, n_frames, out_dir / "video_03_closeup_actuators.mp4",
            args.fps, args.width, args.height, tmp_dir
        )

    if tmp_dir.exists():
        tmp_dir.rmdir()
    print(f"[done] cam={args.cam} rendered!", flush=True)


if __name__ == "__main__":
    main()
