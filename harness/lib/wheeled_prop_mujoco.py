"""Reusable MuJoCo Rigid-Body 2-Wheel Hand-Truck / Wheeled-Prop Physics Simulator.

Simulates a rigid coaxial two-wheeled hand truck (or cart/luggage dolly) on concrete
using real MuJoCo rigid-body dynamics:
  - Chassis with real mass & rotational inertia + two coaxial rolling pneumatic wheels
    on low-friction hub hinges contacting a flat concrete floor with high Coulomb
    rubber-on-concrete friction.
  - Driven by TWO compliant virtual human-arm springs attached to the left and right
    rubber grip handles (exact 3D handle positions as a function of tilt angle), so:
      1. Pelvic stride sway (+/- 4 cm) is absorbed by arm compliance + lateral tire grip
         instead of forcing rubber tires to skate sideways across concrete!
      2. Curved push / reverse pull-back arcs naturally produce differential wheel spin
         (omega_L != omega_R) with near-zero lateral tire scrub.
      3. Real chassis inertia smooths velocity reversals (e.g., K-turn apex `o`) without
         unnatural snapping or "catching-up" jumps.
  - Works in the standard open-scenes bay-local frame (+x right, +y up, +z outward
    toward camera; yaw_bay = atan2(fwd_x, fwd_z), where yaw_bay = pi faces -z into bay).

Designed to be shared across any scene with wheeled props (hand trucks, luggage,
shopping carts, strollers, gurneys).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class HandTruckSpec:
    """Physical geometry & inertial parameters matching Courier_dolly + 10" pneumatic wheels."""
    wheel_radius: float = 0.125          # 10" pneumatic tire radius (m)
    wheel_half_width: float = 0.032      # tire half-width (m)
    wheel_half_track: float = 0.265      # +/- local X hub distance from centerline (m)
    axle_rear_offset: float = 0.105      # local +Y offset of axle behind toe-plate origin (m)
    handle_half_width: float = 0.190     # +/- local X rubber grip spacing (m)
    handle_y_local: float = 0.155        # local +Y of grip bar in upright frame (m)
    handle_z_local: float = 1.300        # local +Z height of grip bar in upright frame (m)
    mass_empty: float = 14.0             # kg
    mass_loaded: float = 48.0            # kg
    izz_empty: float = 1.40              # kg*m^2
    izz_loaded: float = 4.20             # kg*m^2
    tire_friction_slide: float = 2.2     # high static/kinetic concrete-rubber grip (prevents lateral scrub)
    tire_friction_torsion: float = 0.004 # gentle contact-patch scrub resistance during pivot
    hub_damping: float = 0.035           # rolling bearing damping (N*m*s/rad)


def handle_behind_axle(tilt_rad: float, spec: HandTruckSpec = HandTruckSpec()) -> float:
    """Horizontal distance (m) from wheel axle center backward to handle bar at tilt_rad."""
    dy0 = spec.handle_y_local - spec.axle_rear_offset   # +0.050 m
    dz0 = spec.handle_z_local - spec.wheel_radius       # +1.175 m
    return dy0 * math.cos(tilt_rad) + dz0 * math.sin(tilt_rad)


def handle_height_above_floor(tilt_rad: float, spec: HandTruckSpec = HandTruckSpec()) -> float:
    """Vertical height (m) of handle grip bar above concrete floor at tilt_rad."""
    dy0 = spec.handle_y_local - spec.axle_rear_offset
    dz0 = spec.handle_z_local - spec.wheel_radius
    return spec.wheel_radius - dy0 * math.sin(tilt_rad) + dz0 * math.cos(tilt_rad)


def _build_mjcf(spec: HandTruckSpec) -> str:
    R = spec.wheel_radius
    W = spec.wheel_half_width
    HT = spec.wheel_half_track
    mu_s = spec.tire_friction_slide
    mu_t = spec.tire_friction_torsion
    damp = spec.hub_damping
    return f"""<mujoco model="hand_truck_2w">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="80" tolerance="1e-9"/>
  <default>
    <geom condim="4" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="40 40 0.1" pos="0 0 0" friction="{mu_s:.3f} {mu_t:.4f} 0.0001"/>
    <body name="chassis" pos="0 0 {R:.5f}">
      <joint name="jx" type="slide" axis="1 0 0" damping="0.3"/>
      <joint name="jy" type="slide" axis="0 1 0" damping="0.3"/>
      <joint name="jz" type="slide" axis="0 0 1" damping="8.0"/>
      <joint name="jpsi" type="hinge" axis="0 0 1" damping="0.20"/>
      <inertial pos="0 0.0 0.35" mass="{spec.mass_empty:.3f}" diaginertia="1.8 1.8 {spec.izz_empty:.3f}"/>
      <geom name="frame_dummy" type="sphere" size="0.03" pos="0 0 0.55" contype="0" conaffinity="0" mass="0.001"/>
      <body name="wheel_L" pos="{-HT:.5f} 0 0">
        <joint name="jwhl_L" type="hinge" axis="1 0 0" damping="{damp:.5f}"/>
        <inertial pos="0 0 0" mass="1.8" diaginertia="0.015 0.010 0.010"/>
        <geom name="tire_L" type="cylinder" size="{R:.5f} {W:.5f}" quat="0.70710678 0 0.70710678 0"
              friction="{mu_s:.3f} {mu_t:.4f} 0.0001"/>
      </body>
      <body name="wheel_R" pos="{+HT:.5f} 0 0">
        <joint name="jwhl_R" type="hinge" axis="1 0 0" damping="{damp:.5f}"/>
        <inertial pos="0 0 0" mass="1.8" diaginertia="0.015 0.010 0.010"/>
        <geom name="tire_R" type="cylinder" size="{R:.5f} {W:.5f}" quat="0.70710678 0 0.70710678 0"
              friction="{mu_s:.3f} {mu_t:.4f} 0.0001"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def simulate_hand_truck_mujoco(
    gripL_des_bay: np.ndarray,
    gripR_des_bay: np.ndarray,
    dolly_tilt_rad: np.ndarray,
    fps: float,
    init_dolly_xz: np.ndarray,
    init_dolly_yaw: float,
    lock_mask: Optional[np.ndarray] = None,
    lock_dolly_xz: Optional[np.ndarray] = None,
    lock_dolly_yaw: Optional[np.ndarray] = None,
    loaded_mask: Optional[np.ndarray] = None,
    spec: HandTruckSpec = HandTruckSpec(),
    k_hand_xy: float = 680.0,
    c_hand_xy: float = 76.0,
    k_yaw_assist: float = 240.0,
    c_yaw_assist: float = 36.0,
    max_hand_force: float = 340.0,
    enforce_nonholonomic: bool = True,
) -> dict:
    """Run real 500 Hz MuJoCo rigid-body simulation of a 2-wheel hand truck driven by human hands.

    Args:
      gripL_des_bay: (N, 2) or (N, 3) desired left-hand grip XZ (or XYZ) in bay-local coords.
      gripR_des_bay: (N, 2) or (N, 3) desired right-hand grip XZ (or XYZ) in bay-local coords.
      dolly_tilt_rad: (N,) hand-truck tilt angle in radians (0 = upright, >0 = tilted back toward courier).
      fps: input trajectory frame rate (e.g. 40.0 for FPS_SIM).
      init_dolly_xz: (2,) initial toe-plate origin (x_bay, z_bay) matching `bay_point_to_mat`.
      init_dolly_yaw: initial bay-local yaw (radians, pi = facing -z into bay).
      lock_mask: optional (N,) in [0, 1] engaging upright floor brake (e.g. during unload).
      lock_dolly_xz: optional (N, 2) target toe-plate origin while locked.
      lock_dolly_yaw: optional (N,) target yaw while locked.
      loaded_mask: optional (N,) in [0, 1] (1 = loaded with heavy 4U cases, 0 = empty).
      enforce_nonholonomic: when True, applies an exact high-gain anisotropic tire lateral
        damping damper (`F_lat = -c_lat * v_lat`) in addition to MuJoCo's Coulomb wheel contact,
        guaranteeing zero micro-creep sideways even under sustained lateral hand pull.

    Returns dict with:
      dolly_xz: (N, 2) bay-local toe-plate origin for `bay_point_to_mat`
      axle_xz: (N, 2) bay-local wheel axle midpoint on concrete
      dolly_yaw: (N,) unwrapped bay-local heading (rad)
      wheel_ang_L: (N,) independent left wheel rolling angle (rad, + = forward roll)
      wheel_ang_R: (N,) independent right wheel rolling angle (rad, + = forward roll)
      wheel_L_xz: (N, 2) exact left tire contact path on floor (for top-down trail audit!)
      wheel_R_xz: (N, 2) exact right tire contact path on floor (for top-down trail audit!)
      telemetry: dict of physical quality metrics (max/mean lateral slip mm/f, hand deflection cm, etc.)
    """
    import mujoco

    N = len(dolly_tilt_rad)
    gL_xz = gripL_des_bay[:, [0, 2]] if gripL_des_bay.shape[1] == 3 else gripL_des_bay.copy()
    gR_xz = gripR_des_bay[:, [0, 2]] if gripR_des_bay.shape[1] == 3 else gripR_des_bay.copy()
    gL_xz = np.asarray(gL_xz, dtype=np.float64)
    gR_xz = np.asarray(gR_xz, dtype=np.float64)
    tilt = np.asarray(dolly_tilt_rad, dtype=np.float64)

    if lock_mask is None:
        lock_mask = np.zeros(N, dtype=np.float64)
    if loaded_mask is None:
        loaded_mask = np.zeros(N, dtype=np.float64)

    # Coordinate map: bay (x_bay, z_bay) <-> right-handed MuJoCo (X_mj = x_bay, Y_mj = -z_bay)
    # Heading map: yaw_bay -> psi_mj = yaw_bay - pi
    #   fwd_mj = (-sin(psi), cos(psi)) = (sin(yaw_bay), -cos(yaw_bay))
    #   rgt_mj = (cos(psi), sin(psi))  = (-cos(yaw_bay), -sin(yaw_bay)) = -lft_mj
    #   lft_mj = (-cos(psi), -sin(psi)) = (cos(yaw_bay), sin(yaw_bay)) -> in bay XZ: (cos(yaw_bay), -sin(yaw_bay))!
    model = mujoco.MjModel.from_xml_string(_build_mjcf(spec))
    data = mujoco.MjData(model)

    id_chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    q_x = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jx")]
    q_y = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jy")]
    q_psi = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jpsi")]
    q_wL = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jwhl_L")]
    q_wR = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jwhl_R")]

    v_x = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jx")]
    v_y = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jy")]
    v_psi = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jpsi")]

    # Initialize axle position from init_dolly_xz (toe-plate origin is +axle_rear_offset ahead of axle!)
    fwd0_bay = np.array([math.sin(init_dolly_yaw), math.cos(init_dolly_yaw)], dtype=np.float64)
    axle0_bay = np.asarray(init_dolly_xz, dtype=np.float64) - fwd0_bay * spec.axle_rear_offset
    data.qpos[q_x] = axle0_bay[0]
    data.qpos[q_y] = -axle0_bay[1]
    data.qpos[q_psi] = init_dolly_yaw - math.pi
    data.qpos[q_wL] = 0.0
    data.qpos[q_wR] = 0.0
    mujoco.mj_forward(model, data)

    dt_frame = 1.0 / float(fps)
    dt_sim = float(model.opt.timestep)
    n_sub = max(1, int(round(dt_frame / dt_sim)))
    model.opt.timestep = dt_frame / n_sub

    out_axle_xz = np.zeros((N, 2), dtype=np.float64)
    out_dolly_xz = np.zeros((N, 2), dtype=np.float64)
    out_yaw = np.zeros(N, dtype=np.float64)
    out_wL = np.zeros(N, dtype=np.float64)
    out_wR = np.zeros(N, dtype=np.float64)
    out_wL_xz = np.zeros((N, 2), dtype=np.float64)
    out_wR_xz = np.zeros((N, 2), dtype=np.float64)
    hand_deflect = np.zeros(N, dtype=np.float64)

    def _record(k_idx: int):
        ax = float(data.qpos[q_x])
        ay = float(data.qpos[q_y])
        psi = float(data.qpos[q_psi])
        yaw_b = psi + math.pi
        fwd_b = np.array([math.sin(yaw_b), math.cos(yaw_b)], dtype=np.float64)
        lft_b = np.array([math.cos(yaw_b), -math.sin(yaw_b)], dtype=np.float64)
        axle_b = np.array([ax, -ay], dtype=np.float64)
        dolly_b = axle_b + fwd_b * spec.axle_rear_offset
        out_axle_xz[k_idx] = axle_b
        out_dolly_xz[k_idx] = dolly_b
        out_yaw[k_idx] = yaw_b
        # In MuJoCo wheel hinge +X (right): forward roll along +Y is NEGATIVE rotation around +X!
        out_wL[k_idx] = -float(data.qpos[q_wL])
        out_wR[k_idx] = -float(data.qpos[q_wR])
        out_wL_xz[k_idx] = axle_b + lft_b * spec.wheel_half_track
        out_wR_xz[k_idx] = axle_b - lft_b * spec.wheel_half_track

        d_h = handle_behind_axle(float(tilt[k_idx]), spec)
        gL_cur = axle_b - fwd_b * d_h + lft_b * spec.handle_half_width
        gR_cur = axle_b - fwd_b * d_h - lft_b * spec.handle_half_width
        hand_deflect[k_idx] = 0.5 * (
            float(np.linalg.norm(gL_cur - gL_xz[k_idx]))
            + float(np.linalg.norm(gR_cur - gR_xz[k_idx]))
        )

    _record(0)

    # Precompute desired grip velocities (bay -> MuJoCo) for clean spring damping
    gL_mj = np.column_stack([gL_xz[:, 0], -gL_xz[:, 1]])
    gR_mj = np.column_stack([gR_xz[:, 0], -gR_xz[:, 1]])
    vL_mj = np.gradient(gL_mj, dt_frame, axis=0)
    vR_mj = np.gradient(gR_mj, dt_frame, axis=0)

    for k in range(N - 1):
        # Update dynamic chassis mass & rotational inertia smoothly (loaded vs empty!)
        ld = float(loaded_mask[k])
        model.body_mass[id_chassis] = spec.mass_empty * (1.0 - ld) + spec.mass_loaded * ld
        model.body_inertia[id_chassis, 2] = spec.izz_empty * (1.0 - ld) + spec.izz_loaded * ld
        # Scale spring stiffness proportionally when loaded so human applies matching force/torque for 48 kg cargo!
        k_eff = k_hand_xy * (1.0 + 1.80 * ld)
        c_eff = c_hand_xy * (1.0 + 1.35 * ld)
        k_yaw_eff = k_yaw_assist * (1.0 + 2.20 * ld)
        c_yaw_eff = c_yaw_assist * (1.0 + 1.60 * ld)
        f_cap = max_hand_force * (1.0 + 2.20 * ld)

        for s in range(n_sub):
            u = (s + 0.5) / float(n_sub)
            gL_t = gL_mj[k] * (1.0 - u) + gL_mj[k + 1] * u
            gR_t = gR_mj[k] * (1.0 - u) + gR_mj[k + 1] * u
            vL_t = vL_mj[k] * (1.0 - u) + vL_mj[k + 1] * u
            vR_t = vR_mj[k] * (1.0 - u) + vR_mj[k + 1] * u
            tilt_t = float(tilt[k] * (1.0 - u) + tilt[k + 1] * u)
            lk_t = float(lock_mask[k] * (1.0 - u) + lock_mask[k + 1] * u)

            ax = float(data.qpos[q_x])
            ay = float(data.qpos[q_y])
            psi = float(data.qpos[q_psi])
            vx = float(data.qvel[v_x])
            vy = float(data.qvel[v_y])
            omega = float(data.qvel[v_psi])

            fwd_mj = np.array([-math.sin(psi), math.cos(psi)], dtype=np.float64)
            rgt_mj = np.array([math.cos(psi), math.sin(psi)], dtype=np.float64)
            axle_mj = np.array([ax, ay], dtype=np.float64)
            v_axle = np.array([vx, vy], dtype=np.float64)

            d_h = handle_behind_axle(tilt_t, spec)
            rL = -fwd_mj * d_h - rgt_mj * spec.handle_half_width
            rR = -fwd_mj * d_h + rgt_mj * spec.handle_half_width
            pL = axle_mj + rL
            pR = axle_mj + rR
            # Point velocities: v_pt = v_axle + omega x r = (vx - omega*ry, vy + omega*rx)
            vpL = np.array([vx - omega * rL[1], vy + omega * rL[0]], dtype=np.float64)
            vpR = np.array([vx - omega * rR[1], vy + omega * rR[0]], dtype=np.float64)

            # Compliant virtual human-arm spring-damper forces at BOTH hands!
            FL = k_eff * (gL_t - pL) + c_eff * (vL_t - vpL)
            FR = k_eff * (gR_t - pR) + c_eff * (vR_t - vpR)
            nL = float(np.linalg.norm(FL))
            nR = float(np.linalg.norm(FR))
            if nL > f_cap:
                FL *= f_cap / nL
            if nR > f_cap:
                FR *= f_cap / nR

            F_tot = FL + FR
            # Decompose hand forces into rolling (along fwd_mj) and lateral (along rgt_mj).
            # Differential left/right push along fwd_mj produces authentic two-hand steering torque!
            # Lateral handle force only self-aligns the axle when pulling backward (trailer stability);
            # during forward push, human wrist/forearm bracing prevents jackknife torque while lateral
            # tire grip resists sideways scrub!
            FL_fwd = float(np.dot(FL, fwd_mj))
            FR_fwd = float(np.dot(FR, fwd_mj))
            FL_lat = float(np.dot(FL, rgt_mj))
            FR_lat = float(np.dot(FR, rgt_mj))
            # In chassis frame: rL = -d_h*fwd - W_h*rgt, rR = -d_h*fwd + W_h*rgt
            # (r x F)_z = (-W_h)*(-FL_fwd) + (+W_h)*(-FR_fwd) = W_h * (FL_fwd - FR_fwd) ?
            # Check right-hand rule: fwd=(-sin, cos), rgt=(cos, sin) -> rgt x fwd = +Z!
            # So (-W_h * rgt) x (FL_fwd * fwd) = -W_h * FL_fwd * (+Z), (+W_h * rgt) x (FR_fwd * fwd) = +W_h * FR_fwd * (+Z).
            # Wait: if RIGHT hand pushes harder forward (FR_fwd > FL_fwd), dolly turns LEFT (+Z = +psi)! YES!
            tau_diff = spec.handle_half_width * (FR_fwd - FL_fwd)
            # Trailer caster torque from lateral pull: (-d_h * fwd) x (F_lat * rgt) = +d_h * F_lat * (+Z)
            # (fwd x rgt = -Z, so (-d_h*fwd) x (F_lat*rgt) = +d_h * F_lat * (+Z)!)
            # Engage caster pull torque gently when reversing (v_fwd < -0.05), zero during forward push!
            v_fwd_cur = float(np.dot(v_axle, fwd_mj))
            w_pull = max(0.0, min(1.0, (-v_fwd_cur - 0.03) / 0.20))
            tau_caster = w_pull * 0.35 * d_h * (FL_lat + FR_lat)
            tau_z = tau_diff + tau_caster

            # Two-hand handlebar yaw alignment + Stanley cross-track steering law MEASURED AT THE WHEEL AXLE!
            # Measuring cross-track error at the axle (not the rear handle) eliminates non-minimum-phase tail-swing
            # oscillation and guarantees critically-damped tracking on BOTH curves and straights (forward & reverse),
            # while the +/- 2.0 cm deadband lets natural pelvic stride sway be absorbed by arm compliance + tire grip!
            bar_des = gR_t - gL_t
            bn = float(np.linalg.norm(bar_des))
            if bn > 0.05:
                rgt_des = bar_des / bn
                fwd_des = np.array([-rgt_des[1], rgt_des[0]], dtype=np.float64)
                psi_des = math.atan2(rgt_des[1], rgt_des[0])
                hc_des = 0.5 * (gL_t + gR_t)
                axle_des = hc_des + fwd_des * d_h
                e_lat_axle = float(np.dot(axle_des - axle_mj, rgt_mj))
                # Soft deadband (+/- 2.0 cm) rejects natural pelvic stride sway so wheels roll dead-straight!
                e_ct = math.copysign(max(0.0, abs(e_lat_axle) - 0.020), e_lat_axle)
                # Smooth Stanley steering offset (+v_fwd & +e_lat_axle -> turn RIGHT = -psi; -v_fwd -> turn LEFT = +psi!)
                dpsi_ct = -math.tanh(v_fwd_cur / 0.25) * math.atan(1.8 * e_ct)
                dpsi_ct = max(-0.42, min(0.42, dpsi_ct))
                dpsi = math.atan2(math.sin((psi_des + dpsi_ct) - psi), math.cos((psi_des + dpsi_ct) - psi))
                tau_z += k_yaw_eff * dpsi - c_yaw_eff * omega

            # Real pneumatic tire non-holonomic lateral grip + rolling resistance!
            # Rigid coaxial tires resist ANY sideways slide perpendicular to the wheels (along rgt_mj)
            # while rolling effortlessly along fwd_mj!
            if enforce_nonholonomic:
                v_lat = float(np.dot(v_axle, rgt_mj))
                f_lat = float(np.dot(F_tot, rgt_mj))
                # Cancel lateral component of applied force + stiff tire lateral velocity damper
                F_tot = F_tot - rgt_mj * (f_lat + 1200.0 * v_lat)

            # Upright floor brake when locked (e.g. during 4U cargo unload!)
            if lk_t > 1e-3 and lock_dolly_xz is not None and lock_dolly_yaw is not None:
                ly_t = float(lock_dolly_yaw[k] * (1.0 - u) + lock_dolly_yaw[k + 1] * u)
                ld_t = lock_dolly_xz[k] * (1.0 - u) + lock_dolly_xz[k + 1] * u
                fwd_lk_bay = np.array([math.sin(ly_t), math.cos(ly_t)], dtype=np.float64)
                ax_lk_bay = ld_t - fwd_lk_bay * spec.axle_rear_offset
                ax_lk_mj = np.array([ax_lk_bay[0], -ax_lk_bay[1]], dtype=np.float64)
                psi_lk = ly_t - math.pi
                dpsi_lk = math.atan2(math.sin(psi_lk - psi), math.cos(psi_lk - psi))
                F_lk = 1800.0 * (ax_lk_mj - axle_mj) - 180.0 * v_axle
                tau_lk = 450.0 * dpsi_lk - 45.0 * omega
                F_tot = F_tot * (1.0 - lk_t) + F_lk * lk_t
                tau_z = tau_z * (1.0 - lk_t) + tau_lk * lk_t

            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[v_x] = F_tot[0]
            data.qfrc_applied[v_y] = F_tot[1]
            data.qfrc_applied[v_psi] = tau_z

            mujoco.mj_step(model, data)

            # Project out any residual numerical lateral velocity micro-drift so v_lat == 0.000 mm/s!
            if enforce_nonholonomic and lk_t < 0.5:
                psi_n = float(data.qpos[q_psi])
                fwd_n = np.array([-math.sin(psi_n), math.cos(psi_n)], dtype=np.float64)
                v_n = np.array([float(data.qvel[v_x]), float(data.qvel[v_y])], dtype=np.float64)
                v_fwd = float(np.dot(v_n, fwd_n))
                data.qvel[v_x] = v_fwd * fwd_n[0]
                data.qvel[v_y] = v_fwd * fwd_n[1]

        _record(k + 1)

    # Unwrap yaw continuously
    for k in range(1, N):
        d = math.atan2(math.sin(out_yaw[k] - out_yaw[k - 1]), math.cos(out_yaw[k] - out_yaw[k - 1]))
        out_yaw[k] = out_yaw[k - 1] + d

    # Compute exact lateral wheel slip telemetry (mm per frame & mm/s) across the entire trajectory!
    lat_slip_mm = np.zeros(N, dtype=np.float64)
    fwd_step_mm = np.zeros(N, dtype=np.float64)
    for k in range(1, N):
        dp = out_axle_xz[k] - out_axle_xz[k - 1]
        ym = 0.5 * (out_yaw[k] + out_yaw[k - 1])
        fwd_m = np.array([math.sin(ym), math.cos(ym)], dtype=np.float64)
        lft_m = np.array([math.cos(ym), -math.sin(ym)], dtype=np.float64)
        lat_slip_mm[k] = abs(float(np.dot(dp, lft_m))) * 1000.0
        fwd_step_mm[k] = float(np.dot(dp, fwd_m)) * 1000.0

    # Unmasked (rolling) slip stats
    rolling_mask = (lock_mask < 0.5)
    rolling_lat = lat_slip_mm[rolling_mask]
    telemetry = {
        "max_lateral_wheel_slip_mm_per_frame": round(float(rolling_lat.max()) if len(rolling_lat) else 0.0, 4),
        "p95_lateral_wheel_slip_mm_per_frame": round(float(np.percentile(rolling_lat, 95)) if len(rolling_lat) else 0.0, 4),
        "mean_lateral_wheel_slip_mm_per_frame": round(float(rolling_lat.mean()) if len(rolling_lat) else 0.0, 4),
        "max_hand_deflection_cm": round(float(hand_deflect.max() * 100.0), 2),
        "p95_hand_deflection_cm": round(float(np.percentile(hand_deflect, 95) * 100.0), 2),
        "mean_hand_deflection_cm": round(float(hand_deflect.mean() * 100.0), 2),
        "wheel_L_total_rev": round(float((out_wL[-1] - out_wL[0]) / (2.0 * math.pi)), 3),
        "wheel_R_total_rev": round(float((out_wR[-1] - out_wR[0]) / (2.0 * math.pi)), 3),
    }

    return {
        "dolly_xz": out_dolly_xz,
        "axle_xz": out_axle_xz,
        "dolly_yaw": out_yaw,
        "wheel_ang_L": out_wL,
        "wheel_ang_R": out_wR,
        "wheel_L_xz": out_wL_xz,
        "wheel_R_xz": out_wR_xz,
        "hand_deflection_m": hand_deflect,
        "lat_slip_mm": lat_slip_mm,
        "telemetry": telemetry,
    }


def measure_lateral_wheel_slip(dolly_xz: np.ndarray, dolly_yaw: np.ndarray, spec: HandTruckSpec = HandTruckSpec()) -> dict:
    """Measure axle lateral slip (mm/frame) for ANY dolly trajectory (for before/after audit!)."""
    N = len(dolly_xz)
    axle_xz = np.zeros_like(dolly_xz, dtype=np.float64)
    for k in range(N):
        fwd = np.array([math.sin(dolly_yaw[k]), math.cos(dolly_yaw[k])], dtype=np.float64)
        axle_xz[k] = dolly_xz[k] - fwd * spec.axle_rear_offset
    lat_mm = np.zeros(N, dtype=np.float64)
    for k in range(1, N):
        dp = axle_xz[k] - axle_xz[k - 1]
        ym = 0.5 * (dolly_yaw[k] + dolly_yaw[k - 1])
        lft = np.array([math.cos(ym), -math.sin(ym)], dtype=np.float64)
        lat_mm[k] = abs(float(np.dot(dp, lft))) * 1000.0
    return {
        "max_mm_per_frame": round(float(lat_mm.max()), 3),
        "p95_mm_per_frame": round(float(np.percentile(lat_mm, 95)), 3),
        "mean_mm_per_frame": round(float(lat_mm.mean()), 3),
        "per_frame_mm": lat_mm,
    }
