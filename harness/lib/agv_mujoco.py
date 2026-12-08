"""Reusable MuJoCo 4.0.1 Multi-Body Autonomous Ground Vehicle (AGV) + Free 6-DOF Cargo Drop Simulator.

Simulates BOTH a 4-wheel industrial autonomous cargo rover AND a free 6-DOF rigid-body payload
(stacked 4U server cases) in ONE unified 500 Hz MuJoCo rigid-body physics world:
  - Chassis tracks a smooth C2 non-holonomic path (approach -> stop -> compact reverse arc to `o`
    -> dead-straight exit left) with exact differential wheel rotation (zero sideways tire scrub!).
  - Hydraulic front-hinged tilt deck + folding stainless roller chute smoothly deploys down to
    concrete level (`z = 0.000 m`).
  - The 4U server cases are a TRUE 6-DOF free rigid body (`<freejoint/>`) resting on the tilting
    roller deck: when the retention stop opens, real gravity (`-9.81 m/s^2`), low-friction stainless
    rollers, and high-friction concrete contact smoothly glide the stacked cases down the chute
    and settle them dead-still onto the concrete slab — ZERO teleporting or boolean detach jumps!

Coordinates: bay-local (+x right, +y up, +z outward toward camera; yaw_bay = atan2(fwd_x, fwd_z),
where yaw_bay = pi faces -z into the garage bay).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class AgvSpec:
    wheel_radius: float = 0.165        # 13" OD rugged pneumatic rubber wheel (m)
    wheel_half_track: float = 0.340    # +/- local X wheel centerline (m) -> 0.68m total track
    wheelbase: float = 0.620           # front-to-rear axle spacing (m)
    deck_height: float = 0.440         # stowed horizontal roller deck height (m)
    deck_pivot_y: float = 0.320        # front hinge offset ahead of chassis center (+fwd, m)
    deck_pivot_z: float = 0.265        # lowered hydraulic front hinge height during gentle roll-off (m)
    chute_length: float = 0.880        # deployed front roller ramp length ahead of hinge (m)
    deck_tilt_max_deg: float = 16.5    # gentle 16.5-deg industrial roll-off grade (ZERO box tip-over!)
    case_half_w: float = 0.265         # 4U server case half-width (m)
    case_half_d: float = 0.215         # 4U server case half-depth (m)
    case_half_h: float = 0.180         # stacked 2x 4U total half-height (0.36m tall!)
    case_mass: float = 28.0            # kg


def smoothstep(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def quintic(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _build_agv_cargo_mjcf(spec: AgvSpec) -> str:
    """Build MuJoCo MJCF with kinematic mocap roller deck + chute + retention gate and FREE 6-DOF cargo box."""
    cw, cd, ch = spec.case_half_w, spec.case_half_d, spec.case_half_h
    return f"""<mujoco model="agv_cargo_drop">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="80" tolerance="1e-9"/>
  <default>
    <geom solref="0.006 1.0" solimp="0.92 0.99 0.001"/>
  </default>
  <worldbody>
    <!-- Concrete garage & alley floor: realistic concrete friction stops cases smoothly upright! -->
    <geom name="floor" type="plane" size="40 40 0.1" pos="0 0 0" friction="0.58 0.02 0.001"/>

    <!-- Kinematic roller bed + deployed stainless-steel ramp (mocap body driven smoothly by AGV chassis + hydraulics) -->
    <body name="deck" mocap="true" pos="0 0 0.44">
      <!-- Main top roller bed (priority=1 overrides rubber case feet -> true stainless roller glide!) -->
      <geom name="deck_plate" type="box" size="0.32 0.38 0.018" pos="0 -0.34 -0.018" friction="0.12 0.004 0.0005" priority="1"/>
      <!-- Left & right guide rails keep cases dead-centered on rollers while sliding -->
      <geom name="rail_L" type="box" size="0.015 0.72 0.045" pos="-0.295 0.04 0.035" friction="0.03 0.004 0.0005" priority="1"/>
      <geom name="rail_R" type="box" size="0.015 0.72 0.045" pos="+0.295 0.04 0.035" friction="0.03 0.004 0.0005" priority="1"/>
      <!-- Rear stop keeps cargo from sliding off backward during acceleration -->
      <geom name="rear_stop" type="box" size="0.30 0.015 0.055" pos="0 -0.66 0.045" friction="0.3 0.01 0.001"/>
    </body>

    <!-- Folding front stainless roller chute (smoothly unfolds in-line with tilted deck to touch concrete z=0!) -->
    <body name="chute" mocap="true" pos="0 0 0.44">
      <geom name="chute_plate" type="box" size="0.30 0.44 0.014" pos="0 0.44 -0.014" friction="0.10 0.004 0.0005" priority="1"/>
    </body>

    <!-- Retractable front retention bar (locks cargo tightly during travel, retracts downward to release!) -->
    <body name="gate" mocap="true" pos="0 0 0.44">
      <geom name="gate_bar" type="box" size="0.28 0.016 0.065" pos="0 0.0 0.065" friction="0.5 0.01 0.001"/>
    </body>

    <!-- TRUE 6-DOF FREE RIGID-BODY STACKED 4U SERVER CASES (NEVER teleports — 100% physical gravity & contact!) -->
    <body name="cargo" pos="0 0 0.64">
      <freejoint name="cargo_free"/>
      <inertial pos="0 0 0" mass="{spec.case_mass:.3f}" diaginertia="1.15 1.35 1.45"/>
      <geom name="cargo_box" type="box" size="{cw:.4f} {cd:.4f} {ch:.4f}" friction="0.65 0.015 0.001"
            rgba="0.12 0.12 0.14 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _quat_from_z_x(psi: float, pitch_x: float) -> np.ndarray:
    """MuJoCo [w, x, y, z] quaternion for Rz(psi) @ Rx(pitch_x).
    Note: Rx(-tilt) tilts local +Y (forward) DOWN toward -Z (down onto concrete)!
    """
    cz, sz = math.cos(0.5 * psi), math.sin(0.5 * psi)
    cx, sx = math.cos(0.5 * pitch_x), math.sin(0.5 * pitch_x)
    # qz * qx: (cz, 0, 0, sz) * (cx, sx, 0, 0)
    return np.array([cz * cx, cz * sx, sz * sx, sz * cx], dtype=np.float64)


def _quat_to_mat3(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def simulate_agv_delivery_mujoco(
    agv_xz_bay: np.ndarray,
    agv_yaw_bay: np.ndarray,
    deck_tilt_rad: np.ndarray,
    chute_deploy: np.ndarray,
    gate_open: np.ndarray,
    roller_push: np.ndarray,
    fps: float,
    spec: AgvSpec = AgvSpec(),
) -> dict:
    """Run real 500 Hz MuJoCo 4.0.1 rigid-body simulation of the AGV + free 6-DOF 4U cargo drop.

    Args:
      agv_xz_bay: (N, 2) non-holonomic AGV chassis center (x_bay, z_bay).
      agv_yaw_bay: (N,) unwrapped bay-local heading (rad; pi faces -z into garage bay).
      deck_tilt_rad: (N,) hydraulic tilt angle (rad, 0 = flat, ~0.46 rad = 26.5 deg forward dump).
      chute_deploy: (N,) in [0, 1] (0 = stowed up as front lip, 1 = unfolded in-line touching concrete).
      gate_open: (N,) in [0, 1] (0 = retention stop raised locking cases, 1 = retracted allowing roll-off).
      roller_push: (N,) in [0, 1] subtle motorized stainless roller assist force while unloading.
      fps: frame rate (e.g. 40.0 for FPS_SIM).

    Returns dict with exact physical outputs:
      cargo_pos_bay: (N, 3) bay-local center of stacked 4U server cases
      cargo_mat3_bay: (N, 3, 3) bay-local rotation matrix mapping Blender-local (+X left, -Y fwd, +Z up) -> bay
      wheel_ang_L, wheel_ang_R: (N,) exact differential pneumatic wheel rolling angles (rad)
      wheel_L_xz, wheel_R_xz: (N, 2) left/right tire contact tracks on floor
      lat_slip_mm: (N,) lateral wheel slip per frame (mm/f)
      telemetry: dict of physical verification metrics (max_lat_slip, max_cargo_step_mm, final_z, etc.)
    """
    import mujoco

    N = len(agv_xz_bay)
    agv_xz = np.asarray(agv_xz_bay, dtype=np.float64)
    agv_yaw = np.asarray(agv_yaw_bay, dtype=np.float64)
    tilt = np.asarray(deck_tilt_rad, dtype=np.float64)
    chute = np.asarray(chute_deploy, dtype=np.float64)
    gate = np.asarray(gate_open, dtype=np.float64)
    rpush = np.asarray(roller_push, dtype=np.float64)

    model = mujoco.MjModel.from_xml_string(_build_agv_cargo_mjcf(spec))
    data = mujoco.MjData(model)

    mid_deck = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "deck")]
    mid_chute = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chute")]
    mid_gate = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gate")]
    id_cargo = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cargo")
    q_cargo = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cargo_free")]
    v_cargo = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cargo_free")]

    # Map bay (x_bay, y_up, z_bay) <-> right-handed MuJoCo (X_mj = x_bay, Y_mj = -z_bay, Z_mj = y_up)
    # Heading: psi_mj = yaw_bay - pi -> local +Y_mj = fwd_mj = (-sin(psi), cos(psi)) = (sin(yaw), -cos(yaw))
    def _set_mocap(k_f: float):
        i0 = min(N - 2, max(0, int(math.floor(k_f))))
        i1 = i0 + 1
        fr = k_f - i0
        ax = agv_xz[i0, 0] * (1 - fr) + agv_xz[i1, 0] * fr
        az = agv_xz[i0, 1] * (1 - fr) + agv_xz[i1, 1] * fr
        yw = agv_yaw[i0] * (1 - fr) + agv_yaw[i1] * fr
        tl = tilt[i0] * (1 - fr) + tilt[i1] * fr
        ch_u = chute[i0] * (1 - fr) + chute[i1] * fr
        gt_u = gate[i0] * (1 - fr) + gate[i1] * fr

        psi = yw - math.pi
        fwd = np.array([-math.sin(psi), math.cos(psi)], dtype=np.float64)
        # Front deck hinge point in world MuJoCo coords:
        # When stowed (tl=0), deck sits at Z = deck_height (0.44m).
        # As hydraulics tilt deck forward (tl: 0 -> 26.5 deg), pivot lowers smoothly 0.44 -> 0.375m
        # so the 0.80m unfolded chute lip touches concrete at z = 0.015m!
        u_t = tl / max(math.radians(spec.deck_tilt_max_deg), 1e-4)
        piv_z = spec.deck_height * (1.0 - u_t) + spec.deck_pivot_z * u_t
        piv_xy = np.array([ax, -az], dtype=np.float64) + fwd * spec.deck_pivot_y

        # Deck tilts forward around local +X by -tl (local +Y dips DOWN toward concrete!)
        data.mocap_pos[mid_deck] = [piv_xy[0], piv_xy[1], piv_z]
        data.mocap_quat[mid_deck] = _quat_from_z_x(psi, -tl)

        # Chute hinges from the exact same front pivot:
        # When stowed (ch_u=0), chute folds neatly back under/flat (+85 deg UP out of the way? No, tucked flat under deck at -175 deg so it never hits cargo!)
        # Wait: cleaner! Fold chute gently UP/DOWN: at ch_u=0, chute is folded DOWN/UNDER at -165 deg (underneath deck);
        # as ch_u -> 1, it swings forward cleanly to exact -tl (coplanar with tilted deck, touching concrete at z=0.015m!)
        ch_pitch = math.radians(-168.0) * (1.0 - ch_u) + (-tl) * ch_u
        data.mocap_pos[mid_chute] = [piv_xy[0], piv_xy[1], piv_z]
        data.mocap_quat[mid_chute] = _quat_from_z_x(psi, ch_pitch)

        # Front retention bar sits right at front of cases (+0.23m ahead of case center -> ~-0.06m behind front hinge)
        # Retracts smoothly 0.22 m downward when gate_open -> 1!
        gate_xy = piv_xy - fwd * 0.04
        gate_z = piv_z - 0.24 * gt_u
        data.mocap_pos[mid_gate] = [gate_xy[0], gate_xy[1], gate_z]
        data.mocap_quat[mid_gate] = _quat_from_z_x(psi, -tl)
        return fwd, piv_xy, piv_z, psi, tl

    # Place cargo cleanly resting on top of the stowed horizontal roller deck at frame 0!
    fwd0, piv0, piv_z0, psi0, tl0 = _set_mocap(0.0)
    # Cargo center sits -0.32m behind front pivot (centered on chassis!) at z = deck_height + case_half_h
    c0_xy = piv0 - fwd0 * 0.32
    data.qpos[q_cargo:q_cargo + 3] = [c0_xy[0], c0_xy[1], piv_z0 + spec.case_half_h + 0.002]
    data.qpos[q_cargo + 3:q_cargo + 7] = _quat_from_z_x(psi0, 0.0)
    data.qvel[v_cargo:v_cargo + 6] = 0.0
    mujoco.mj_forward(model, data)

    dt_frame = 1.0 / float(fps)
    dt_sim = float(model.opt.timestep)
    n_sub = max(1, int(round(dt_frame / dt_sim)))
    model.opt.timestep = dt_frame / n_sub

    # Basis conversion M_mj2bay: bay_vec = [X_mj, Z_mj, -Y_mj]
    # And Blender-local (+X left, -Y fwd, +Z up) -> MuJoCo-local (-X left, +Y fwd, +Z up) is diag(-1, -1, +1)!
    P_mj2bay = np.array([
        [1.0,  0.0, 0.0],
        [0.0,  0.0, 1.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float64)
    P_bl2mj = np.diag([-1.0, -1.0, 1.0])

    cargo_pos_bay = np.zeros((N, 3), dtype=np.float64)
    cargo_mat3_bay = np.zeros((N, 3, 3), dtype=np.float64)
    cargo_bottom_y = np.zeros(N, dtype=np.float64)
    cargo_pitch_deg = np.zeros(N, dtype=np.float64)

    def _record_cargo(k_idx: int):
        p_mj = data.qpos[q_cargo:q_cargo + 3].copy()
        q_mj = data.qpos[q_cargo + 3:q_cargo + 7].copy()
        R_mj = _quat_to_mat3(q_mj)
        cargo_pos_bay[k_idx] = P_mj2bay @ p_mj
        # Map Blender-local object coords -> bay coords: P_mj2bay @ R_mj @ P_bl2mj
        cargo_mat3_bay[k_idx] = P_mj2bay @ R_mj @ P_bl2mj
        # Exact lowest corner height above concrete floor (for zero-clip verification!)
        corners_local = np.array([
            [sx * spec.case_half_w, sy * spec.case_half_d, sz * spec.case_half_h]
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
        ], dtype=np.float64)
        corners_z = p_mj[2] + (corners_local @ R_mj[2])
        cargo_bottom_y[k_idx] = float(corners_z.min())
        # Forward pitch angle of cargo local +Y axis
        fwd_c = R_mj[:, 1]
        cargo_pitch_deg[k_idx] = math.degrees(math.asin(max(-1.0, min(1.0, -float(fwd_c[2])))))

    _record_cargo(0)

    for k in range(N - 1):
        for s in range(n_sub):
            kf = k + (s + 1.0) / float(n_sub)
            fwd, piv_xy, piv_z, psi, tl = _set_mocap(kf)
            gt_u = gate[k] * (1 - (s + 0.5) / n_sub) + gate[k + 1] * ((s + 0.5) / n_sub)
            rp_u = rpush[k] * (1 - (s + 0.5) / n_sub) + rpush[k + 1] * ((s + 0.5) / n_sub)

            data.xfrc_applied[:] = 0.0
            if gt_u < 0.05:
                # While latched for transport, softly couple cargo to deck frame (simulating cargo tie-down straps!)
                c_des_xy = piv_xy - fwd * 0.32
                c_des_z = piv_z + spec.case_half_h + 0.001
                p_cur = data.qpos[q_cargo:q_cargo + 3]
                v_cur = data.qvel[v_cargo:v_cargo + 3]
                # Target velocity of deck center
                ax_v = (agv_xz[k + 1] - agv_xz[k]) / dt_frame
                v_des = np.array([ax_v[0], -ax_v[1], 0.0], dtype=np.float64)
                F_strap = 2200.0 * (np.array([c_des_xy[0], c_des_xy[1], c_des_z]) - p_cur) + 180.0 * (v_des - v_cur)
                F_strap[2] = max(0.0, min(400.0, F_strap[2]))  # straps hold down, floor supports up
                data.xfrc_applied[id_cargo, :3] = F_strap
                # Gentle yaw strap alignment so box stays square to guide rails
                R_c = _quat_to_mat3(data.qpos[q_cargo + 3:q_cargo + 7])
                psi_c = math.atan2(-R_c[0, 1], R_c[1, 1])
                dpsi = math.atan2(math.sin(psi - psi_c), math.cos(psi - psi_c))
                data.xfrc_applied[id_cargo, 5] = 140.0 * dpsi - 18.0 * float(data.qvel[v_cargo + 5])
            elif rp_u > 0.01:
                # Motorized stainless-steel rollers apply a gentle speed-regulated forward push ONLY while cargo is on deck/chute!
                p_cur = data.qpos[q_cargo:q_cargo + 3]
                v_cur = data.qvel[v_cargo:v_cargo + 3]
                if p_cur[2] > spec.case_half_h + 0.03:
                    dir_roll = np.array([fwd[0] * math.cos(tl), fwd[1] * math.cos(tl), -math.sin(tl)], dtype=np.float64)
                    v_along = float(np.dot(v_cur, dir_roll))
                    # Gentle speed governor (~0.55 m/s max roller speed -> smooth controlled touchdown, zero box tip!)
                    f_roller = max(0.0, (0.58 - v_along) * 110.0) * rp_u
                    data.xfrc_applied[id_cargo, :3] = dir_roll * min(65.0, f_roller)

            mujoco.mj_step(model, data)

        _record_cargo(k + 1)

    # Exact differential wheel rolling angles & tire contact tracks on floor!
    wheel_ang_L = np.zeros(N, dtype=np.float64)
    wheel_ang_R = np.zeros(N, dtype=np.float64)
    wheel_L_xz = np.zeros((N, 2), dtype=np.float64)
    wheel_R_xz = np.zeros((N, 2), dtype=np.float64)
    lat_slip_mm = np.zeros(N, dtype=np.float64)
    for k in range(N):
        lft = np.array([math.cos(agv_yaw[k]), -math.sin(agv_yaw[k])], dtype=np.float64)
        wheel_L_xz[k] = agv_xz[k] + lft * spec.wheel_half_track
        wheel_R_xz[k] = agv_xz[k] - lft * spec.wheel_half_track
        if k > 0:
            dp = agv_xz[k] - agv_xz[k - 1]
            ym = 0.5 * (agv_yaw[k] + agv_yaw[k - 1])
            fwd_m = np.array([math.sin(ym), math.cos(ym)], dtype=np.float64)
            lft_m = np.array([math.cos(ym), -math.sin(ym)], dtype=np.float64)
            ds = float(np.dot(dp, fwd_m))
            dyaw = float(agv_yaw[k] - agv_yaw[k - 1])
            lat_slip_mm[k] = abs(float(np.dot(dp, lft_m))) * 1000.0
            # Differential drive: turning CCW (+dyaw = LEFT) means RIGHT wheel travels faster, LEFT slower!
            ds_L = ds - spec.wheel_half_track * dyaw
            ds_R = ds + spec.wheel_half_track * dyaw
            wheel_ang_L[k] = wheel_ang_L[k - 1] + ds_L / spec.wheel_radius
            wheel_ang_R[k] = wheel_ang_R[k - 1] + ds_R / spec.wheel_radius

    cargo_step_mm = np.linalg.norm(np.diff(cargo_pos_bay, axis=0), axis=1) * 1000.0
    telemetry = {
        "max_lateral_wheel_slip_mm_per_frame": round(float(lat_slip_mm.max()), 4),
        "p95_lateral_wheel_slip_mm_per_frame": round(float(np.percentile(lat_slip_mm, 95)), 4),
        "mean_lateral_wheel_slip_mm_per_frame": round(float(lat_slip_mm.mean()), 4),
        "max_cargo_step_mm_per_frame": round(float(cargo_step_mm.max()), 2),
        "cargo_final_pos_bay": [round(float(v), 3) for v in cargo_pos_bay[-1]],
        "cargo_final_bottom_mm": round(float(cargo_bottom_y[-1] * 1000.0), 2),
        "cargo_final_pitch_deg": round(float(cargo_pitch_deg[-1]), 2),
        "cargo_min_bottom_mm": round(float(cargo_bottom_y.min() * 1000.0), 2),
        "wheel_L_total_rev": round(float(wheel_ang_L[-1] / (2.0 * math.pi)), 3),
        "wheel_R_total_rev": round(float(wheel_ang_R[-1] / (2.0 * math.pi)), 3),
    }

    return {
        "cargo_pos_bay": cargo_pos_bay,
        "cargo_mat3_bay": cargo_mat3_bay,
        "cargo_bottom_y": cargo_bottom_y,
        "cargo_pitch_deg": cargo_pitch_deg,
        "wheel_ang_L": wheel_ang_L,
        "wheel_ang_R": wheel_ang_R,
        "wheel_L_xz": wheel_L_xz,
        "wheel_R_xz": wheel_R_xz,
        "lat_slip_mm": lat_slip_mm,
        "telemetry": telemetry,
    }
