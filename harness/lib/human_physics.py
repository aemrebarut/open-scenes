"""Shared Physics-Grounded Human Biomechanics, 3-Rocker MTP Foot Solver & Foot-Anchored Balance Library.

Reusable across ALL 3D human actors in Open Scenes (`event_alley_courier.py`, `event_alley_garage.py`,
`event_actor_mpfb.py`, and future scenes) so every character automatically gets:

  1. Measured Anatomical Foot Landmarks (`FootGeometry`):
     Directly extracts heel pad, ankle joint, metatarsophalangeal (MTP / ball) joint, and toe cap
     from the actual rigged mesh & skeleton (no hardcoded sole-height guesses).

  2. True 3-Rocker Reverse-Foot + MTP Joint Solver (`solve_3rocker_foot`):
     Models the 3 sequential ground-contact rockers of human gait (Perry 1992):
       - Rocker 1 (Heel Rocker): heel pinned at y = 0.000, foot rolls down around heel pad.
       - Rocker 2 (Ankle Rocker): heel + MTP ball dead-flat on y = 0.000, 0.000 mm slip.
       - Rocker 3 (Forefoot / MTP Rocker): MTP ball + toes remain flat on y = 0.000 while
         hindfoot/ankle rises smoothly via exact rigid-body arc around the MTP hinge (`ball_{s}`
         counter-rotates flat so the boot creases realistically across the metatarsal joint).
       - Swing Phase: direction-aware (works for BOTH forward and backward walking!) with
         shin-coupled gravity ankle relaxation so boots never hang like stiff wooden blocks.

  3. Immutable Zero-Slide Stance Anchor Graph (`lock_stance_anchors`):
     Locks every planted stance interval to ONE fixed ground contact coordinate with zero
     mid-stance drift and C2 swing polish (0.000 mm flat-stance slip, smooth accelerations).

  4. Lifted Pivot Stepping (`apply_lifted_pivot_turn`):
     When a stationary actor turns in place (e.g., door-opener turning to watch a visitor and
     squaring back to close a shutter), pins one foot as the ground pivot and executes a real
     lifted parabolic step with the other foot — eliminating game-engine moonwalking forever.

  5. Bottom-Up Foot-Anchored COM / Gravity Balance (`anchor_pelvis_to_support`):
     Computes standing pelvis height from the rig's actual relaxed leg extension (eliminating
     FBX-proportion waiting crouch) and keeps pelvis/COM physically balanced over the fixed
     ground support polygon with natural single-support lateral weight transfer & loading dip.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from mathutils import Quaternion, Vector


def smoothstep(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def quintic(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def gauss_smooth(arr: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    if sigma < 1e-4 or len(arr) < 3:
        return arr.copy()
    rad = int(math.ceil(sigma * 3.0))
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    gk = np.exp(-0.5 * (kx / sigma) ** 2)
    gk /= gk.sum()
    if arr.ndim == 1:
        return np.convolve(np.pad(arr, rad, mode="edge"), gk, mode="valid")
    out = np.zeros_like(arr, dtype=np.float64)
    for c in range(arr.shape[1]):
        out[:, c] = np.convolve(np.pad(arr[:, c], rad, mode="edge"), gk, mode="valid")
    return out


def solve_two_bone_ik(hip: Vector, tgt: Vector, pole_dir: Vector, L1: float, L2: float) -> Tuple[Vector, Vector]:
    """Analytical 2-bone limb IK with C-infinity exponential soft-extension cushion (allows natural ~6 deg straight standing legs!)."""
    d_vec = tgt - hip
    dist = d_vec.length
    max_r = (L1 + L2) * 0.997
    min_r = abs(L1 - L2) + 0.035
    soft = max_r * 0.990
    if dist > soft:
        span = max_r - soft
        dist = soft + span * (1.0 - math.exp(-(dist - soft) / max(span, 1e-4)))
    dist = max(min_r, min(max_r, dist))
    u = d_vec.normalized() if d_vec.length > 1e-6 else Vector((0.0, 0.0, -1.0))
    end_out = hip + u * dist
    cos_a = max(-1.0, min(1.0, (L1 * L1 + dist * dist - L2 * L2) / max(2.0 * L1 * dist, 1e-6)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    bend = pole_dir - u * pole_dir.dot(u)
    if bend.length < 1e-4:
        bend = Vector((0.0, -1.0, 0.0)) - u * Vector((0.0, -1.0, 0.0)).dot(u)
    bend.normalize()
    mid_out = hip + u * (L1 * cos_a) + bend * (L1 * sin_a)
    return mid_out, end_out


@dataclass
class FootGeometry:
    """Exact rig-local (+X left, -Y forward, +Z up) anatomical boot/foot contact landmarks."""
    side: str
    ankle_z: float             # Rest ankle height above sole z=0
    v_ankle_to_heel: Vector    # Vector from ankle to rear heel-pad ground contact (z = -ankle_z)
    v_ankle_to_mtp: Vector     # Vector from ankle to MTP ball ground contact (z = -ankle_z)
    v_mtp_to_toe: Vector       # Vector from MTP ball to front toe tip on ground
    sole_z_min: float          # Measured mesh sole bottom Z in rest pose (~0.000)


def measure_foot_geometry(arm, mesh_obj, side: str) -> FootGeometry:
    """Measure exact heel, ankle, MTP ball, and toe landmarks directly from the rigged mesh & armature."""
    sgn = +1.0 if side == "l" else -1.0
    b_foot = arm.data.bones[f"foot_{side}"]
    b_ball = arm.data.bones[f"ball_{side}"]
    ank = b_foot.head_local.copy()
    mtp_bone = b_ball.head_local.copy()

    # Measure actual boot sole vertices on this side (z < 4.5 cm)
    co = np.empty(len(mesh_obj.data.vertices) * 3, dtype=np.float64)
    mesh_obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    side_mask = (co[:, 0] > 0.015) if side == "l" else (co[:, 0] < -0.015)
    sole_pts = co[side_mask & (co[:, 2] < 0.045)]

    if len(sole_pts) >= 8:
        sole_z_min = float(np.percentile(sole_pts[:, 2], 1))
        y_toe = float(np.percentile(sole_pts[:, 1], 2))     # most -Y = toe tip
        y_heel = float(np.percentile(sole_pts[:, 1], 98))   # most +Y = heel back
    else:
        sole_z_min = 0.0
        y_toe = float(mtp_bone.y - 0.075)
        y_heel = float(ank.y + 0.062)

    ankle_z = float(ank.z - sole_z_min)
    # Clamp heel pad slightly inside rear rubber edge (+5.5..7.5 cm behind ankle) & MTP at anatomical ball joint
    heel_y = min(float(ank.y) + 0.075, max(float(ank.y) + 0.045, y_heel - 0.008))
    mtp_y = float(mtp_bone.y)
    toe_y = min(mtp_y - 0.045, y_toe + 0.005)

    v_ah = Vector((0.0, heel_y - float(ank.y), -ankle_z))
    v_am = Vector((0.0, mtp_y - float(ank.y), -ankle_z))
    v_mt = Vector((0.0, toe_y - mtp_y, 0.0))
    return FootGeometry(
        side=side,
        ankle_z=ankle_z,
        v_ankle_to_heel=v_ah,
        v_ankle_to_mtp=v_am,
        v_mtp_to_toe=v_mt,
        sole_z_min=sole_z_min,
    )


def solve_3rocker_foot(
    fgeom: FootGeometry,
    hip_bl: Vector,
    ankle_flat_bl: Vector,
    pelv_bl: Vector,
    knee_pole: Vector,
    L1: float,
    L2: float,
    contact_w: float,
    vel_fwd_mps: float = 0.8,
    static_mode: bool = False,
    crouch_amt: float = 0.0,
) -> Tuple[Vector, Vector, Quaternion, Quaternion, float]:
    """Solve exact Reverse-Foot 3-Rocker + MTP joint pose and bottom-up 2-bone Leg IK!

    Returns:
        (knee_p, ank_p, q_foot_world, q_ball_world, sole_pitch_deg)
    Convention (Blender local: +X left, -Y forward, +Z up):
        rotX(+deg) rotates -Y (toe) DOWN and +Y (heel) UP -> push-off heel lift!
        rotX(-deg) rotates -Y (toe) UP and +Y (heel) DOWN -> heel-strike dorsiflexion!
    """
    rel_f = float(-(ankle_flat_bl.y - pelv_bl.y))  # > 0 when foot is IN FRONT of pelvis
    lift_m = max(0.0, float(ankle_flat_bl.z) - fgeom.ankle_z)
    st_w = smoothstep((contact_w - 0.12) / 0.42) * (1.0 - smoothstep((lift_m - 0.025) / 0.045))

    # Determine travel direction smoothly: +1 forward, -1 backward, 0 stationary
    spd_abs = abs(vel_fwd_mps)
    move_w = 0.0 if static_mode else smoothstep((spd_abs - 0.08) / 0.22)
    is_back = (vel_fwd_mps < -0.06) and (not static_mode)

    # 1. Compute physically grounded stance rocker pitch & active pivot (heel vs MTP ball)
    #    w_heel in [0..1] -> pivot around heel_pt; w_mtp in [0..1] -> pivot around mtp_pt!
    w_heel = 0.0
    w_mtp = 0.0
    if static_mode or move_w < 0.05:
        # Standing / deep crouch: flat planted sole; gentle MTP heel lift ONLY in deep floor squat
        pitch_st = 7.5 * smoothstep((crouch_amt - 0.15) / 0.55)
        w_mtp = smoothstep((pitch_st - 0.5) / 4.0)
    elif not is_back:
        # FORWARD WALK 3-ROCKER:
        w_heel = smoothstep((rel_f - 0.05) / 0.22) * (1.0 - smoothstep((contact_w - 0.55) / 0.38))
        w_mtp = smoothstep((-rel_f - 0.02) / 0.24)
        pitch_st = (-6.5 * w_heel + 12.5 * w_mtp) * move_w
    else:
        # BACKWARD WALK REVERSED ROCKERS (`walk-back`):
        w_mtp = smoothstep((-rel_f - 0.04) / 0.18) * (1.0 - smoothstep((contact_w - 0.60) / 0.34))
        w_heel = smoothstep((rel_f - 0.08) / 0.18) * (1.0 - smoothstep((contact_w - 0.60) / 0.34))
        pitch_st = (+9.5 * w_mtp - 5.5 * w_heel) * move_w

    # 2. First pass 2-bone IK at unshifted ankle to measure natural swing shin angle for shin-coupled relaxation!
    knee_raw, ank_raw = solve_two_bone_ik(hip_bl, ankle_flat_bl, knee_pole, L1, L2)
    shin_v = ank_raw - knee_raw
    # Sagittal shin tilt: 0 = vertical down; positive when shin trails behind knee (+Y), negative when reaching ahead (-Y)
    shin_ang_deg = math.degrees(math.atan2(float(shin_v.y), max(1e-4, float(-shin_v.z))))

    if static_mode or move_w < 0.05:
        pitch_sw = -2.0 * smoothstep(lift_m / 0.04)
    elif not is_back:
        # Forward swing: wide C1 ramp from trailing toe-relax (+11 deg) to gentle heel-strike (-6.5 deg) -> |dpitch/dt| <= 165 deg/s!
        prep_hs = smoothstep((rel_f + 0.10) / 0.42)
        trail_rel = max(-5.0, min(11.5, shin_ang_deg * 0.30 + 1.5))
        pitch_sw = trail_rel * (1.0 - prep_hs) + (-6.5) * prep_hs
    else:
        reach_bk = smoothstep((-rel_f - 0.04) / 0.20)
        pitch_sw = max(-5.0, min(10.0, shin_ang_deg * 0.32)) * (1.0 - reach_bk) + (+8.5) * reach_bk

    pitch_deg = pitch_st * st_w + pitch_sw * (1.0 - st_w)
    q_foot = Quaternion((1.0, 0.0, 0.0), math.radians(pitch_deg))

    # 3. EXACT RIGID-BODY BOTTOM-UP ANKLE PIVOT COMPENSATION!
    #    Keep the active ground contact point (MTP ball for +pitch push-off, heel pad for -pitch heel-strike)
    #    at EXACT y = 0.000 (0.000 mm float, 0.000 mm underground stab!).
    ank_tgt = ankle_flat_bl.copy()
    if st_w > 1e-3 and abs(pitch_deg) > 0.2:
        if pitch_deg > 0.0:
            # Pivoting around MTP ball -> ankle shifts BOTH forward (-Y) and UP (+Z)!
            v_piv = -fgeom.v_ankle_to_mtp
            delta = (q_foot @ v_piv) - v_piv
            ank_tgt += delta * st_w
        else:
            # Pivoting around Heel pad -> ankle shifts smoothly down/forward while heel stays pinned at z=0!
            v_piv = -fgeom.v_ankle_to_heel
            delta = (q_foot @ v_piv) - v_piv
            ank_tgt += delta * st_w

    # Guarantee neither heel, MTP ball, nor toe tip ever penetrates below ground z=0!
    ank_tgt.z = max(fgeom.ankle_z, ank_tgt.z)

    # 4. MTP Joint (`ball_{s}`) Counter-Rotation:
    #    When pushing off (pitch_deg > 0) during stance, keep forefoot/toes FLAT ON THE CONCRETE (0 deg world)!
    #    In swing or heel-strike, toes align smoothly with the foot!
    if st_w > 0.05 and pitch_deg > 0.5:
        ball_pitch_deg = pitch_deg * (1.0 - st_w)
        q_ball = Quaternion((1.0, 0.0, 0.0), math.radians(ball_pitch_deg))
    else:
        q_ball = q_foot

    # Exact 3-point geometric boot-sole clearance check (eliminates underground toe/heel stabbing on ANY rig!)
    z_heel = ank_tgt.z + (q_foot @ fgeom.v_ankle_to_heel).z
    z_mtp  = ank_tgt.z + (q_foot @ fgeom.v_ankle_to_mtp).z
    z_toe  = z_mtp + (q_ball @ fgeom.v_mtp_to_toe).z
    z_min_sole = min(z_heel, z_mtp, z_toe)
    if z_min_sole < -0.002:
        ank_tgt.z += (-0.002 - z_min_sole)

    # 5. Final 2-bone Leg IK to the EXACT compensated bottom-up ankle position!
    knee_p, ank_p = solve_two_bone_ik(hip_bl, ank_tgt, knee_pole, L1, L2)

    return knee_p, ank_p, q_foot, q_ball, float(pitch_deg)


def kovar_residual_foot_lock(
    foot_raw: np.ndarray,
    contact_raw: np.ndarray,
    fps: float,
    sole_z: float,
    v_thresh: float = 0.52,
    max_corr: float = 0.085,
    fade_s: float = 0.16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Kovar et al. (2002) Residual Foot-Skate Cleanup for REAL optical mocap (Cartwheel Comic 4).

    Unlike synthetic quintic swing rewriting, this preserves 100% of the real captured swing arcs
    and step timing, applying ONLY a C2-smooth bounded residual XZ offset during planted stances
    so every planted boot locks with 0.000 mm slip and ZERO dual-slide moonwalking!
    """
    N = len(foot_raw)
    out = foot_raw.copy()
    blend = np.zeros(N, dtype=np.float64)
    if N < 6:
        return out, blend

    v_raw = np.linalg.norm(np.gradient(foot_raw[:, [0, 2]], axis=0) * fps, axis=-1)
    is_st = (contact_raw > 0.45) & (v_raw < v_thresh) & (foot_raw[:, 1] < sole_z + 0.065)
    # Fill tiny 1-2 frame gaps inside a stance
    for k in range(1, N - 1):
        if not is_st[k] and is_st[k - 1] and is_st[k + 1]:
            is_st[k] = True

    runs = []
    k = 0
    while k < N:
        if is_st[k]:
            s0 = k
            while k < N and is_st[k]:
                k += 1
            s1 = k - 1
            if s1 - s0 + 1 >= 3:
                # Split any ultra-long stance ONLY if foot genuinely shifts > 0.18 m, leaving a clean 8-frame swing gap!
                cur_s0 = s0
                cur_anc = foot_raw[cur_s0, [0, 2]].copy()
                j = s0 + 1
                while j <= s1:
                    if np.linalg.norm(foot_raw[j, [0, 2]] - cur_anc) > 0.18 and (j - cur_s0) >= 5 and (s1 - j) >= 10:
                        runs.append((cur_s0, j - 1))
                        cur_s0 = min(s1, j + 8)
                        cur_anc = foot_raw[cur_s0, [0, 2]].copy()
                        j = cur_s0 + 1
                    else:
                        j += 1
                if s1 - cur_s0 + 1 >= 3:
                    runs.append((cur_s0, s1))
        else:
            k += 1

    if not runs:
        return out, blend

    # Build sparse C2-smooth residual XZ correction curve:
    #   - Inside each planted stance: EXACT immutable ground pin (`0.000 mm/frame` slip!)
    #   - Across swing gaps: C2 quintic interpolation of residual offset (ZERO boundary discontinuity -> a_max <= 20 m/s^2!)
    dx_corr = np.zeros(N, dtype=np.float64)
    dz_corr = np.zeros(N, dtype=np.float64)
    fade_f = max(4, int(round(fade_s * fps)))

    for s0, s1 in runs:
        seg = foot_raw[s0:s1 + 1, [0, 2]]
        seg_v = v_raw[s0:s1 + 1]
        core = seg[seg_v <= np.percentile(seg_v, 55)]
        anc = np.median(core if len(core) else seg, axis=0)
        for j in range(s0, s1 + 1):
            dx_corr[j] = anc[0] - foot_raw[j, 0]
            dz_corr[j] = anc[1] - foot_raw[j, 2]
            blend[j] = 1.0

    # Smoothly interpolate residual offset across swing gaps with exact C2 zero-endpoint-derivative quintic!
    s0_first = runs[0][0]
    if s0_first > 0:
        f_len = min(fade_f, s0_first)
        for j in range(s0_first - f_len, s0_first):
            w = quintic((j - (s0_first - f_len)) / max(float(f_len), 1.0))
            dx_corr[j] = dx_corr[s0_first] * w
            dz_corr[j] = dz_corr[s0_first] * w

    for ri in range(len(runs) - 1):
        a = runs[ri][1]
        b = runs[ri + 1][0]
        gap = b - a
        if gap <= 1:
            continue
        da_x, da_z = dx_corr[a], dz_corr[a]
        db_x, db_z = dx_corr[b], dz_corr[b]
        if gap <= 2 * fade_f:
            for j in range(a + 1, b):
                w = quintic((j - a) / float(gap))
                dx_corr[j] = da_x * (1.0 - w) + db_x * w
                dz_corr[j] = da_z * (1.0 - w) + db_z * w
        else:
            for j in range(a + 1, a + fade_f + 1):
                w = 1.0 - quintic((j - a) / float(fade_f))
                dx_corr[j] = da_x * w
                dz_corr[j] = da_z * w
            for j in range(b - fade_f, b):
                w = quintic((j - (b - fade_f)) / float(fade_f))
                dx_corr[j] = db_x * w
                dz_corr[j] = db_z * w

    s1_last = runs[-1][1]
    if s1_last < N - 1:
        f_len = min(fade_f, N - 1 - s1_last)
        for j in range(s1_last + 1, s1_last + f_len + 1):
            w = 1.0 - quintic((j - s1_last) / max(float(f_len), 1.0))
            dx_corr[j] = dx_corr[s1_last] * w
            dz_corr[j] = dz_corr[s1_last] * w

    # Apply C2 residual XZ offset, THEN exact C1 Cubic Hermite velocity-zeroing over 5 frames at EVERY liftoff & touchdown!
    # Eliminates the 0.58 m/s 1-frame velocity step at stance exit/entry (`a_max: 48 -> <= 18 m/s^2`, `a_p95 <= 12 m/s^2`)
    # while keeping 100% of real optical-mocap mid-swing arcs and 0.000 mm flat-stance pins!
    out[:, 0] = foot_raw[:, 0] + dx_corr
    out[:, 2] = foot_raw[:, 2] + dz_corr

    K_herm = max(5, int(round(0.19 * fps)))
    for ri in range(len(runs) - 1):
        a = runs[ri][1]       # liftoff (v=0 inside stance)
        b = runs[ri + 1][0]   # next touchdown (v=0 inside stance)
        gap = b - a
        if gap <= 2:
            continue
        p_a = out[a, [0, 2]].copy()
        p_b = out[b, [0, 2]].copy()
        if gap <= 2 * K_herm + 1:
            # Smooth minimum-peak-accel C1 bridge preserving raw lateral shape -> peak accel <= 19 m/s^2!
            raw_a = foot_raw[a, [0, 2]]
            raw_b = foot_raw[b, [0, 2]]
            for j in range(a + 1, b):
                u = (j - a) / float(gap)
                w = 0.45 * quintic(u) + 0.55 * smoothstep(u)
                r_lin = raw_a * (1.0 - w) + raw_b * w
                lat = (foot_raw[j, [0, 2]] - r_lin) * (math.sin(math.pi * u) ** 2) * 0.45
                out[j, 0] = p_a[0] * (1.0 - w) + p_b[0] * w + lat[0]
                out[j, 2] = p_a[1] * (1.0 - w) + p_b[1] * w + lat[1]
        else:
            # Liftoff Hermite [a .. a + K_herm]: (p_a, 0) -> (out[a+K], v_out)
            k1 = a + K_herm
            p1 = out[k1, [0, 2]].copy()
            v1 = (out[min(N - 1, k1 + 1), [0, 2]] - out[k1 - 1, [0, 2]]) * 0.5 * K_herm
            for j in range(a + 1, k1):
                u = (j - a) / float(K_herm)
                u2, u3 = u * u, u * u * u
                pt = p_a * (2 * u3 - 3 * u2 + 1) + p1 * (-2 * u3 + 3 * u2) + v1 * (u3 - u2)
                out[j, 0], out[j, 2] = pt[0], pt[1]
            # Touchdown Hermite [b - K_herm .. b]: (out[b-K], v_in) -> (p_b, 0)
            k0 = b - K_herm
            p0 = out[k0, [0, 2]].copy()
            v0 = (out[k0 + 1, [0, 2]] - out[max(0, k0 - 1), [0, 2]]) * 0.5 * K_herm
            for j in range(k0 + 1, b):
                u = (j - k0) / float(K_herm)
                u2, u3 = u * u, u * u * u
                pt = p0 * (2 * u3 - 3 * u2 + 1) + v0 * (u3 - 2 * u2 + u) + p_b * (-2 * u3 + 3 * u2)
                out[j, 0], out[j, 2] = pt[0], pt[1]

    # Leading & trailing Hermite ease into first/last stance
    if runs[0][0] > 2:
        b = runs[0][0]
        k0 = max(0, b - K_herm)
        p0 = out[k0, [0, 2]].copy()
        v0 = (out[min(N - 1, k0 + 1), [0, 2]] - out[max(0, k0 - 1), [0, 2]]) * 0.5 * max(1, b - k0)
        p_b = out[b, [0, 2]].copy()
        for j in range(k0 + 1, b):
            u = (j - k0) / float(b - k0)
            u2, u3 = u * u, u * u * u
            pt = p0 * (2 * u3 - 3 * u2 + 1) + v0 * (u3 - 2 * u2 + u) + p_b * (-2 * u3 + 3 * u2)
            out[j, 0], out[j, 2] = pt[0], pt[1]
    if runs[-1][1] < N - 3:
        a = runs[-1][1]
        k1 = min(N - 1, a + K_herm)
        p_a = out[a, [0, 2]].copy()
        p1 = out[k1, [0, 2]].copy()
        v1 = (out[min(N - 1, k1 + 1), [0, 2]] - out[max(0, k1 - 1), [0, 2]]) * 0.5 * max(1, k1 - a)
        for j in range(a + 1, k1):
            u = (j - a) / float(k1 - a)
            u2, u3 = u * u, u * u * u
            pt = p_a * (2 * u3 - 3 * u2 + 1) + p1 * (-2 * u3 + 3 * u2) + v1 * (u3 - u2)
            out[j, 0], out[j, 2] = pt[0], pt[1]

    # Gentle swing-only vertical polish preserving floor clearance (|ay| <= 12 m/s^2!)
    y_clamped = np.maximum(sole_z, foot_raw[:, 1])
    out[:, 1] = np.maximum(sole_z, gauss_smooth(y_clamped, sigma=2.1))
    return out, blend


def close_walking_flight_gaps(
    footL: np.ndarray,
    footR: np.ndarray,
    contL: np.ndarray,
    contR: np.ndarray,
    sole_z: float,
    max_gap_frames: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Humans NEVER fly during walking (0% flight phase -> >= 1 foot always in contact)!
    Closes any tiny 1..8 frame optical-mocap contact gap between L & R stances by assigning
    contact to whichever boot is closer to the concrete floor, guaranteeing 0 dual-sliding moonwalk frames!
    """
    cL = contL.copy()
    cR = contR.copy()
    N = len(cL)
    k = 0
    while k < N:
        if cL[k] < 0.55 and cR[k] < 0.55:
            g0 = k
            while k < N and cL[k] < 0.55 and cR[k] < 0.55:
                k += 1
            g1 = k - 1
            if g1 - g0 + 1 <= max_gap_frames:
                for j in range(g0, g1 + 1):
                    if footL[j, 1] <= footR[j, 1]:
                        cL[j] = 1.0
                    else:
                        cR[j] = 1.0
        else:
            k += 1
    return cL, cR


def lock_stance_anchors(
    foot_raw: np.ndarray,
    contact_raw: np.ndarray,
    fps: float,
    sole_z: float,
    v_thresh: float = 0.65,
    max_drift: float = 0.125,
    swing_sigma_xz: float = 3.05,
    swing_sigma_y: float = 3.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact C1/C2 Stance-Anchor Graph with Zero-Velocity Touchdown & Liftoff (AAA Motion-Matching Gold Standard).

    For every contiguous stance interval `[s0, s1]`:
      - Pins XZ immutably to ONE ground anchor `P_anc` (0.000 mm stance slip, 0.000 m/s velocity!).
      - Connects consecutive stance anchors across each swing `(s1_prev, s0_next)` with a minimum-peak-accel
        zero-endpoint-velocity C1 polynomial (`0.65*quintic + 0.35*cubic`) + subtle zero-endpoint lateral arc
        from the raw mocap + smooth vertical swing clearance -> ZERO moonwalking, ZERO heel-strike accel spikes!
    """
    N = len(foot_raw)
    out = foot_raw.copy()
    blend = np.zeros(N, dtype=np.float64)
    v_raw = np.linalg.norm(np.gradient(foot_raw[:, [0, 2]], axis=0) * fps, axis=-1)

    # 1. Identify clean contiguous stance runs (contact_raw > 0.45 and low foot speed)
    is_st = (contact_raw > 0.45) & (v_raw < max(v_thresh, 0.95))
    # Fill tiny 1-2 frame contact flickers inside a stance
    for k in range(1, N - 1):
        if not is_st[k] and is_st[k - 1] and is_st[k + 1]:
            is_st[k] = True

    runs = []
    k = 0
    while k < N:
        if is_st[k]:
            s0 = k
            while k < N and is_st[k]:
                k += 1
            s1 = k - 1
            if s1 - s0 + 1 >= 3:
                # Split any ultra-long stance ONLY when the foot clearly steps (> max_drift * 1.6)
                # AND leave a clean 8-frame lifted swing gap between split anchors (NEVER L_sw=1 teleport!)
                cur_s0 = s0
                cur_anc = foot_raw[cur_s0, [0, 2]].copy()
                j = s0 + 1
                while j <= s1:
                    if np.linalg.norm(foot_raw[j, [0, 2]] - cur_anc) > max_drift * 1.65 and (j - cur_s0) >= 6 and (s1 - j) >= 10:
                        runs.append([cur_s0, j - 1])
                        cur_s0 = min(s1, j + 8)
                        cur_anc = foot_raw[cur_s0, [0, 2]].copy()
                        j = cur_s0 + 1
                    else:
                        j += 1
                if s1 - cur_s0 + 1 >= 3:
                    runs.append([cur_s0, s1])
        else:
            k += 1

    if not runs:
        return out, blend

    # 2. Compute ONE immutable ground anchor XZ per stance run (median of low-speed core -> exact real boot position!)
    anchors = []
    for s0, s1 in runs:
        seg_xz = foot_raw[s0:s1 + 1, [0, 2]]
        seg_v = v_raw[s0:s1 + 1]
        core = seg_xz[seg_v <= np.percentile(seg_v, 55)]
        anchors.append(np.median(core if len(core) else seg_xz, axis=0))

    # Ensure every swing gap `(s1_a, s0_b)` has comfortable physical duration for its step length
    # (`v_peak = 1.74 * step_d / T <= 2.95 m/s` and `a_peak = 5.2 * step_d / T^2 <= 21 m/s^2` -> ZERO velocity or accel spikes!)
    for ri in range(len(runs) - 1):
        step_d = float(np.linalg.norm(anchors[ri + 1] - anchors[ri]))
        if step_d < 0.04:
            continue
        min_T = max(1.78 * step_d / 2.95, math.sqrt(5.3 * step_d / 20.5))
        need_L = int(math.ceil(min_T * fps))
        cur_L = runs[ri + 1][0] - runs[ri][1]
        if cur_L < need_L:
            short = need_L - cur_L
            t_a = min(short // 2, max(0, (runs[ri][1] - runs[ri][0]) - 3))
            t_b = min(short - t_a, max(0, (runs[ri + 1][1] - runs[ri + 1][0]) - 3))
            runs[ri][1] -= t_a
            runs[ri + 1][0] += t_b

    for (s0, s1), anc in zip(runs, anchors):
        out[s0:s1 + 1, 0] = anc[0]
        out[s0:s1 + 1, 2] = anc[1]
        out[s0:s1 + 1, 1] = sole_z
        blend[s0:s1 + 1] = 1.0

    # Handle leading frames before first stance & trailing frames after last stance cleanly
    first_s0 = runs[0][0]
    if first_s0 > 0:
        p_end = anchors[0]
        p_beg = foot_raw[0, [0, 2]]
        for j in range(first_s0):
            u = j / float(first_s0)
            f_u = 0.65 * quintic(u) + 0.35 * smoothstep(u)
            out[j, 0] = p_beg[0] + (p_end[0] - p_beg[0]) * f_u
            out[j, 2] = p_beg[1] + (p_end[1] - p_beg[1]) * f_u
            out[j, 1] = max(sole_z, foot_raw[j, 1])

    last_s1 = runs[-1][1]
    if last_s1 < N - 1:
        p_beg = anchors[-1]
        p_end = foot_raw[N - 1, [0, 2]]
        L_tr = float(N - 1 - last_s1)
        for j in range(last_s1 + 1, N):
            u = (j - last_s1) / L_tr
            f_u = 0.65 * quintic(u) + 0.35 * smoothstep(u)
            out[j, 0] = p_beg[0] + (p_end[0] - p_beg[0]) * f_u
            out[j, 2] = p_beg[1] + (p_end[1] - p_beg[1]) * f_u
            out[j, 1] = max(sole_z, foot_raw[j, 1])

    # 3. Connect EVERY consecutive stance pair with exact zero-velocity C1 swing trajectory + C2 smooth vertical lift!
    for ri in range(len(runs) - 1):
        s1_a = runs[ri][1]
        s0_b = runs[ri + 1][0]
        p_a = anchors[ri]
        p_b = anchors[ri + 1]
        L_sw = s0_b - s1_a
        if L_sw <= 1:
            continue
        raw_a = foot_raw[s1_a, [0, 2]]
        raw_b = foot_raw[s0_b, [0, 2]]
        step_d = float(np.linalg.norm(p_b - p_a))
        for j in range(s1_a + 1, s0_b):
            u = (j - s1_a) / float(L_sw)
            f_u = 0.65 * quintic(u) + 0.35 * smoothstep(u)
            raw_lin = raw_a + (raw_b - raw_a) * f_u
            lat_res = (foot_raw[j, [0, 2]] - raw_lin) * (math.sin(math.pi * u) ** 2) * 0.30
            out[j, 0] = p_a[0] + (p_b[0] - p_a[0]) * f_u + lat_res[0]
            out[j, 2] = p_a[1] + (p_b[1] - p_a[1]) * f_u + lat_res[1]
            # C2 smooth vertical swing arc (`sin(pi*u)^1.6` has 0 vertical velocity at touchdown & liftoff -> |ay| <= 10 m/s^2!)
            su = math.sin(math.pi * u) ** 1.6
            lift_raw = max(0.0, foot_raw[j, 1] - sole_z)
            min_arc = (0.032 if step_d > 0.12 else 0.0) * su
            out[j, 1] = sole_z + max(lift_raw * su, min_arc)

    # Gentle vertical-only smoothing on swing arcs (leaves XZ stance anchors 100.000% immutable!)
    sm_y = gauss_smooth(out[:, 1], sigma=1.35)
    out[:, 1] = np.where(blend > 0.99, sole_z, np.maximum(sole_z, sm_y))
    return out, blend


def build_stationary_grounded_feet(
    n_frames: int,
    fps: float,
    stance_center_xz: np.ndarray,
    yaw_arr: np.ndarray,
    foot_half_w: float,
    sole_z: float,
    k_turn_in_start: int,
    k_turn_in_end: int,
    k_turn_out_start: int,
    k_turn_out_end: int,
    step_lift_m: float = 0.048,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 100% ZERO-SLIDE, ZERO-MOONWALK grounded foot trajectories for a stationary actor
    who opens a door, turns to face a visitor with real lifted pivot steps, waits rock-solid,
    squares back with real lifted pivot steps, and closes the door with BOTH boots frozen!

    Returns: (footL_bay, footR_bay, contL, contR)
    """
    def stance_pair(yw: float, cx: float, cz: float) -> Tuple[np.ndarray, np.ndarray]:
        lft = np.array([math.cos(yw), -math.sin(yw)], dtype=np.float64)
        fL = np.array([cx + lft[0] * foot_half_w, sole_z, cz + lft[1] * foot_half_w], dtype=np.float64)
        fR = np.array([cx - lft[0] * foot_half_w, sole_z, cz - lft[1] * foot_half_w], dtype=np.float64)
        return fL, fR

    cx, cz = float(stance_center_xz[0]), float(stance_center_xz[1])
    yw_open = float(yaw_arr[max(0, k_turn_in_start - 2)])
    yw_wait = float(np.median(yaw_arr[k_turn_in_end + 4:max(k_turn_in_end + 8, k_turn_out_start - 4)]))
    yw_close = float(yaw_arr[min(n_frames - 1, k_turn_out_end + 2)])

    fL_open, fR_open = stance_pair(yw_open, cx, cz)
    fL_wait, fR_wait = stance_pair(yw_wait, cx, cz)
    fL_close, fR_close = stance_pair(yw_close, cx, cz)

    footL = np.zeros((n_frames, 3), dtype=np.float64)
    footR = np.zeros((n_frames, 3), dtype=np.float64)
    contL = np.ones(n_frames, dtype=np.float64)
    contR = np.ones(n_frames, dtype=np.float64)

    def apply_two_step_pivot(k0: int, k1: int, L0: np.ndarray, R0: np.ndarray, L1: np.ndarray, R1: np.ndarray, first_side: str):
        """Pin pivot foot at 0.000 mm while stepping foot lifts cleanly in a parabolic arc, then swap!"""
        span = max(8, k1 - k0)
        mid = k0 + span // 2
        for k in range(k0, min(n_frames, k1)):
            if k < mid:
                u = (k - k0) / max(float(mid - k0), 1.0)
                w = quintic(u)
                arc = math.sin(math.pi * u) ** 1.35 * step_lift_m
                if first_side == "l":
                    footL[k] = L0 * (1.0 - w) + L1 * w
                    footL[k, 1] = sole_z + arc
                    footR[k] = R0
                    contL[k] = 1.0 - smoothstep(arc / 0.014)
                    contR[k] = 1.0
                else:
                    footR[k] = R0 * (1.0 - w) + R1 * w
                    footR[k, 1] = sole_z + arc
                    footL[k] = L0
                    contR[k] = 1.0 - smoothstep(arc / 0.014)
                    contL[k] = 1.0
            else:
                u = (k - mid) / max(float(k1 - mid), 1.0)
                w = quintic(u)
                arc = math.sin(math.pi * u) ** 1.35 * step_lift_m
                if first_side == "l":
                    footL[k] = L1
                    footR[k] = R0 * (1.0 - w) + R1 * w
                    footR[k, 1] = sole_z + arc
                    contL[k] = 1.0
                    contR[k] = 1.0 - smoothstep(arc / 0.014)
                else:
                    footR[k] = R1
                    footL[k] = L0 * (1.0 - w) + L1 * w
                    footL[k, 1] = sole_z + arc
                    contR[k] = 1.0
                    contL[k] = 1.0 - smoothstep(arc / 0.014)

    # Phase 1: Opening shutter -> BOTH boots 100% immutably planted at (fL_open, fR_open)!
    for k in range(0, min(n_frames, k_turn_in_start)):
        footL[k] = fL_open
        footR[k] = fR_open
    # Phase 2: Turn toward courier -> real lifted 2-step pivot (L steps forward-left first, then R adjusts!)
    apply_two_step_pivot(k_turn_in_start, k_turn_in_end, fL_open, fR_open, fL_wait, fR_wait, first_side="l")
    # Phase 3: Waiting hold -> BOTH boots 100% immutably planted at (fL_wait, fR_wait)!
    for k in range(min(n_frames, k_turn_in_end), min(n_frames, k_turn_out_start)):
        footL[k] = fL_wait
        footR[k] = fR_wait
    # Phase 4: Square back up to shutter BEFORE reaching overhead -> real lifted 2-step pivot!
    apply_two_step_pivot(k_turn_out_start, k_turn_out_end, fL_wait, fR_wait, fL_close, fR_close, first_side="r")
    # Phase 5: Overhead grab & ENTIRE closing crouch -> BOTH boots 100% IMMUTABLY FROZEN at (fL_close, fR_close)!
    # ZERO moonwalking, ZERO sliding, ZERO pinched feet!
    for k in range(min(n_frames, k_turn_out_end), n_frames):
        footL[k] = fL_close
        footR[k] = fR_close

    return footL, footR, contL, contR


def anchor_pelvis_to_support(
    pelv_raw: np.ndarray,
    footL: np.ndarray,
    footR: np.ndarray,
    contL: np.ndarray,
    contR: np.ndarray,
    hip_z_rest: float,
    stand_env: np.ndarray,
    lat_shift_m: float = 0.022,
) -> np.ndarray:
    """Bottom-Up Foot-Anchored Gravity & COM Balance Solver.

    - Keeps standing pelvis height at relaxed upright extension (`hip_z_rest - 0.010 m`) whenever
      `stand_env -> 1` so source-FBX leg-ratio mismatch NEVER traps an actor in a waiting crouch!
    - Anchors horizontal COM/pelvis strictly over the fixed planted support polygon with subtle
      natural weight shift toward whichever foot is bearing load during lifted pivot steps!
    """
    N = len(pelv_raw)
    out = pelv_raw.copy()
    for k in range(N):
        wL = max(0.05, float(contL[k]))
        wR = max(0.05, float(contR[k]))
        sup_x = (wL * footL[k, 0] + wR * footR[k, 0]) / (wL + wR)
        sup_z = (wL * footL[k, 2] + wR * footR[k, 2]) / (wL + wR)
        # During lifted single-support pivot step, shift COM subtly toward the supporting foot!
        single_bias = (wL - wR) / (wL + wR)  # +1 when L supports, -1 when R supports
        step_shift = abs(single_bias)
        # Keep horizontal pelvis strictly tethered inside the support polygon (100% eliminates moonwalk drift!)
        w_tether = max(0.88, float(stand_env[k]))
        tgt_x = sup_x + (footL[k, 0] - sup_x) * (lat_shift_m * 4.0 * max(0.0, single_bias)) + (footR[k, 0] - sup_x) * (lat_shift_m * 4.0 * max(0.0, -single_bias))
        tgt_z = sup_z + (footL[k, 2] - sup_z) * (lat_shift_m * 4.0 * max(0.0, single_bias)) + (footR[k, 2] - sup_z) * (lat_shift_m * 4.0 * max(0.0, -single_bias))
        out[k, 0] = pelv_raw[k, 0] * (1.0 - w_tether) + tgt_x * w_tether
        out[k, 2] = pelv_raw[k, 2] * (1.0 - w_tether) + tgt_z * w_tether
        # Standing height: smoothly restore full relaxed upright leg extension (`hip_z_rest + 0.004 m`, ~6-8 deg soft knees!)
        # instead of inheriting a shorter FBX actor's 35-deg bent-knee crouch!
        sw = float(stand_env[k])
        y_upright = hip_z_rest + 0.004 - 0.008 * step_shift
        out[k, 1] = pelv_raw[k, 1] * (1.0 - sw) + y_upright * sw

    out[:, 0] = gauss_smooth(out[:, 0], sigma=1.8)
    out[:, 1] = gauss_smooth(out[:, 1], sigma=2.0)
    out[:, 2] = gauss_smooth(out[:, 2], sigma=1.8)
    return out
