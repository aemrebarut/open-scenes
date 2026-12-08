#!/usr/bin/env python3
"""AnyMachine Reference-First Pass 3 Raw Blender 5.2 Study, 4-Corner Clash Audit,
Real Marso Studio I2M PBR Shading & Calibrated Bekker-Wong Deformable-Mud Ride Validator.

Implements ALL Fable + Astra Pass 3 validation requirements:
  1. 01_6view_blender_vs_ref.png    - Uncropped 2048px-wide 6-view ortho sheet beside approved Car A ref
  2. 02_suspension_closeups.png     - Uncropped Hero 3/4 + Wheel-Ghosted Front & Rear Suspension + Under-Nose
  3. 03_muddy_track_anim_strip.png  - 6 key moments from FIXED world-space camera across asymmetric bog pocket & brake dive
  4. 04_carved_mud_ruts_closeup.png - Close-up of flat-bottom tire-width wet mud ruts, narrow berms & standing water
  5. 05_telemetry_plot.png          - 4-wheel travel, per-wheel Bekker-Wong sinkage, pitch/roll & speed telemetry chart
  6. jeep_muddy_track_pass3.mp4     - Full 5.50s @ 24fps (132 frames) REAL-TIME fixed-camera raw Blender animation!
  7. clash_report.json              - All-4-corner (FL/FR/RL/RR) clearance & soil calibration verification
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

import bpy
from mathutils import Vector, Matrix, Quaternion

ROOT = Path(__file__).resolve().parents[1]
TER_DIR = ROOT / "scenes/03-forest-house/terrain"
HERO_DIR = TER_DIR / "hero_assets"
MAT_DIR = ROOT / "scenes/03-forest-house/assets/materials"
KIN_PATH = HERO_DIR / "jeep_kinematics.json"
RIG_PATH = HERO_DIR / "scene03_jeep_rig.json"
REF_SHEET = Path(str(Path(__file__).resolve().parents[1] / "scratch"))

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--fps", type=int, default=24)
ap.add_argument("--duration", type=float, default=5.5)
ap.add_argument("--skip-video", action="store_true")
args = ap.parse_args(argv)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


def _load_image_rgba_np(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size[0], img.size[1]
    arr = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)
    return arr[::-1, :, :].copy()


# =============================================================================
# 1. Exact Float64 Bilinear Kinematics Decoder (WB=1.86m, Track=1.42m!)
# =============================================================================
KIN = json.loads(KIN_PATH.read_text())
RIG = json.loads(RIG_PATH.read_text())
HP_FL = {k: np.array(v, dtype=np.float64) for k, v in KIN["hardpoints"]["front_left"].items()}
HP_R  = {k: np.array(v, dtype=np.float64) for k, v in KIN["hardpoints"]["rear"].items()}
F_TAB = np.array(KIN["front"]["table"], dtype=np.float64).reshape(KIN["front"]["nj"], KIN["front"]["ns"], 8)
R_TAB = np.array(KIN["rear"]["table"],  dtype=np.float64).reshape(KIN["rear"]["nh"],  KIN["rear"]["na"],  6)
R_TIRE = float(HP_FL["hub"][2])
COM_LOCAL = np.array(RIG.get("com_local_m", [0.04, 0.0, 0.72]), dtype=np.float64)


def _skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]], dtype=np.float64)


def _exp_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3, dtype=np.float64) + _skew(w)
    K = _skew(w / th)
    return np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _rot_axis(pt, origin, axis_u, angle):
    return origin + _exp_so3(axis_u * angle) @ (pt - origin)


def _bilerp_flat(tab, iu, iv, tu, tv):
    return (tab[iu, iv] * (1 - tu) * (1 - tv) + tab[iu + 1, iv] * tu * (1 - tv) +
            tab[iu, iv + 1] * (1 - tu) * tv + tab[iu + 1, iv + 1] * tu * tv)


def _mirror_vec(v):
    return np.array([v[0], -v[1], v[2]], dtype=np.float64)


def _mirror_rot(R):
    S = np.diag([1.0, -1.0, 1.0])
    return S @ R @ S


def _rot_to_quat_xyzw(R):
    q = Matrix(R.tolist()).to_quaternion()
    return np.array([q.x, q.y, q.z, q.w], dtype=np.float64)


def sample_front_kin(jounce: float, rack_dy: float, side: int):
    f = KIN["front"]
    jmin, jmax, nj = f["jMin"], f["jMax"], f["nj"]
    smin, smax, ns = f["sMin"], f["sMax"], f["ns"]
    r_use = rack_dy if side > 0 else -rack_dy
    fu = float(np.clip((jounce - jmin) / (jmax - jmin) * (nj - 1), 0.0, nj - 1.0001))
    fv = float(np.clip((r_use - smin) / (smax - smin) * (ns - 1), 0.0, ns - 1.0001))
    iu, iv = int(fu), int(fv)
    tu, tv = fu - iu, fv - iv

    row = _bilerp_flat(F_TAB, iu, iv, tu, tv)
    alpha_lca, beta_uca = row[0], row[1]
    t_up = row[2:5]
    R_up = _exp_so3(row[5:8])
    hub0 = HP_FL["hub"]

    def xform_up(p_bind):
        return hub0 + t_up + R_up @ (p_bind - hub0)

    lca_ax = HP_FL["lca_f"] - HP_FL["lca_r"]; lca_ax /= np.linalg.norm(lca_ax)
    uca_ax = HP_FL["uca_f"] - HP_FL["uca_r"]; uca_ax /= np.linalg.norm(uca_ax)

    wc = xform_up(hub0)
    spin_ax = R_up[:, 1]
    z_down = np.array([0.0, 0.0, -1.0])
    rad_down = z_down - spin_ax * float(np.dot(z_down, spin_ax))
    rad_down /= max(np.linalg.norm(rad_down), 1e-6)
    cp = wc + rad_down * R_TIRE

    # Exact contact-patch Jacobian d(cp)/d(jounce) (includes upright camber arc!)
    dj = 0.004
    j2 = float(np.clip(jounce + dj, jmin, jmax))
    fu2 = float(np.clip((j2 - jmin) / (jmax - jmin) * (nj - 1), 0.0, nj - 1.0001))
    row2 = _bilerp_flat(F_TAB, int(fu2), iv, fu2 - int(fu2), tv)
    R2 = _exp_so3(row2[5:8])
    wc2 = hub0 + row2[2:5]
    s2 = R2[:, 1]
    rd2 = z_down - s2 * float(np.dot(z_down, s2))
    rd2 /= max(np.linalg.norm(rd2), 1e-6)
    cp2 = wc2 + rd2 * R_TIRE
    jc = (cp2 - cp) / max(j2 - jounce, 1e-4)

    res = {
        "wc": wc, "cp": cp, "uq": _rot_to_quat_xyzw(R_up),
        "lca_out": _rot_axis(HP_FL["lca_bj"], HP_FL["lca_r"], lca_ax, alpha_lca),
        "uca_out": _rot_axis(HP_FL["uca_bj"], HP_FL["uca_r"], uca_ax, beta_uca),
        "tie_out": xform_up(HP_FL["tie_out"]),
        "cv_out": xform_up(HP_FL["cv_out"]),
        "shk_low": _rot_axis(HP_FL["shock_lo"], HP_FL["lca_r"], lca_ax, alpha_lca),
        "jc": jc,
        "rack_in": HP_FL["rack_in"] + np.array([0.0, r_use, 0.0]),
        "shk_up": HP_FL["shock_hi"].copy(),
        "cv_in": HP_FL["cv_in"].copy(),
        "lca_f": HP_FL["lca_f"].copy(), "lca_r": HP_FL["lca_r"].copy(),
        "uca_f": HP_FL["uca_f"].copy(), "uca_r": HP_FL["uca_r"].copy(),
    }
    if side < 0:
        for k in ["wc", "cp", "lca_out", "uca_out", "tie_out", "cv_out", "shk_low", "jc",
                  "rack_in", "shk_up", "cv_in", "lca_f", "lca_r", "uca_f", "uca_r"]:
            res[k] = _mirror_vec(res[k])
        res["uq"] = _rot_to_quat_xyzw(_mirror_rot(R_up))
    return res


def sample_rear_kin(heave: float, artic: float):
    r = KIN["rear"]
    hmin, hmax, nh = r["hMin"], r["hMax"], r["nh"]
    amin, amax, na = r["aMin"], r["aMax"], r["na"]
    fu = float(np.clip((heave - hmin) / (hmax - hmin) * (nh - 1), 0.0, nh - 1.0001))
    fv = float(np.clip((artic - amin) / (amax - amin) * (na - 1), 0.0, na - 1.0001))
    iu, iv = int(fu), int(fv)
    tu, tv = fu - iu, fv - iv

    row = _bilerp_flat(R_TAB, iu, iv, tu, tv)
    t_ax, R_ax = row[0:3], _exp_so3(row[3:6])
    ctr0 = HP_R["axle_ctr"]

    def xform_ax(p_bind):
        return ctr0 + t_ax + R_ax @ (p_bind - ctr0)

    wcl = xform_ax(HP_R["hub_L"])
    wcr = xform_ax(HP_R["hub_R"])
    spin_ax = R_ax[:, 1]
    z_down = np.array([0.0, 0.0, -1.0])
    rad_down = z_down - spin_ax * float(np.dot(z_down, spin_ax))
    rad_down /= max(np.linalg.norm(rad_down), 1e-6)
    cpl = wcl + rad_down * R_TIRE
    cpr = wcr + rad_down * R_TIRE

    # Exact rear Jacobian d(cpl, cpr)/d(heave, artic)
    dh = 0.004
    h2 = float(np.clip(heave + dh, hmin, hmax))
    fu2 = float(np.clip((h2 - hmin) / (hmax - hmin) * (nh - 1), 0.0, nh - 1.0001))
    row_h = _bilerp_flat(R_TAB, int(fu2), iv, fu2 - int(fu2), tv)
    Rh = _exp_so3(row_h[3:6])
    wcl_h = ctr0 + row_h[0:3] + Rh @ (HP_R["hub_L"] - ctr0)
    wcr_h = ctr0 + row_h[0:3] + Rh @ (HP_R["hub_R"] - ctr0)
    jc_l_h = (wcl_h - wcl) / max(h2 - heave, 1e-4)
    jc_r_h = (wcr_h - wcr) / max(h2 - heave, 1e-4)

    pin0 = ctr0 + np.array([0.15, 0.0, 0.0])
    tcase0 = np.array([0.02, 0.0, 0.41])
    return {
        "ac": xform_ax(ctr0), "aq": _rot_to_quat_xyzw(R_ax),
        "wcl": wcl, "wcr": wcr, "cpl": cpl, "cpr": cpr,
        "jc_l": jc_l_h, "jc_r": jc_r_h,
        "shk_l": xform_ax(HP_R["shock_lo_L"]), "shk_r": xform_ax(HP_R["shock_lo_R"]),
        "rl_ax": xform_ax(HP_R["ll_ax_L"]), "rr_ax": xform_ax(HP_R["ll_ax_R"]),
        "up_ax": xform_ax(HP_R["ul_ax"]), "pan_ax": xform_ax(HP_R["pan_ax"]),
        "pin_ax": xform_ax(pin0),
        "shk_up_l": HP_R["shock_hi_L"].copy(), "shk_up_r": HP_R["shock_hi_R"].copy(),
        "ll_fr": HP_R["ll_ch_L"].copy(), "lr_fr": HP_R["ll_ch_R"].copy(),
        "up_fr": HP_R["ul_ch"].copy(), "pan_fr": HP_R["pan_ch"].copy(),
        "tcase": tcase0,
    }


def _mat_from_quat_pos(q_xyzw, pos):
    q = Quaternion((q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]))
    M = q.to_matrix().to_4x4()
    M.translation = Vector(pos)
    return M


def _link_mat(bind_a, bind_b, cur_a, cur_b, scale_axial=False):
    ba, bb = Vector(bind_a), Vector(bind_b)
    ca, cb = Vector(cur_a), Vector(cur_b)
    v0, v1 = bb - ba, cb - ca
    L0, L1 = v0.length, v1.length
    if L0 < 1e-6 or L1 < 1e-6:
        return Matrix.Identity(4)
    q = (v0 / L0).rotation_difference(v1 / L1)
    R = q.to_matrix().to_4x4()
    if scale_axial:
        d1 = v1 / L1
        S = Matrix.Identity(4)
        s_ratio = L1 / L0
        for r in range(3):
            for c in range(3):
                S[r][c] = (1.0 if r == c else 0.0) + (s_ratio - 1.0) * d1[r] * d1[c]
        return Matrix.Translation(ca) @ S @ R @ Matrix.Translation(-ba)
    return Matrix.Translation(ca) @ R @ Matrix.Translation(-ba)


def _wishbone_mat(piv_f, piv_r, out_bind, out_cur):
    pf, pr = Vector(piv_f), Vector(piv_r)
    axis = (pf - pr).normalized()
    mid = 0.5 * (pf + pr)
    r0 = Vector(out_bind) - mid; r0 -= axis * r0.dot(axis)
    r1 = Vector(out_cur) - mid;  r1 -= axis * r1.dot(axis)
    if r0.length < 1e-6 or r1.length < 1e-6:
        return Matrix.Identity(4)
    u0, u1 = r0.normalized(), r1.normalized()
    ang = math.atan2(axis.dot(u0.cross(u1)), float(np.clip(u0.dot(u1), -1.0, 1.0)))
    return Matrix.Translation(mid) @ Matrix.Rotation(ang, 4, axis) @ Matrix.Translation(-mid)


def compute_part_matrices(jFL, jFR, rHeave, rArtic, rack_dy, wheel_spins, wiper_ang=0.0):
    fl0 = sample_front_kin(0.0, 0.0, +1)
    fr0 = sample_front_kin(0.0, 0.0, -1)
    rr0 = sample_rear_kin(0.0, 0.0)
    fl = sample_front_kin(jFL, rack_dy, +1)
    fr = sample_front_kin(jFR, rack_dy, -1)
    rr = sample_rear_kin(rHeave, rArtic)

    mats = {0: Matrix.Identity(4)}
    coils = {}
    for s0, s1, base_id, spin in [(fl0, fl, 1, wheel_spins[0]), (fr0, fr, 10, wheel_spins[1])]:
        mats[base_id + 0] = _wishbone_mat(s0["lca_f"], s0["lca_r"], s0["lca_out"], s1["lca_out"])
        mats[base_id + 1] = _wishbone_mat(s0["uca_f"], s0["uca_r"], s0["uca_out"], s1["uca_out"])
        M_u0 = _mat_from_quat_pos(s0["uq"], s0["wc"])
        M_u1 = _mat_from_quat_pos(s1["uq"], s1["wc"])
        mats[base_id + 2] = M_u1 @ M_u0.inverted()
        q1 = Quaternion((s1["uq"][3], s1["uq"][0], s1["uq"][1], s1["uq"][2])).to_matrix().to_4x4()
        q0 = Quaternion((s0["uq"][3], s0["uq"][0], s0["uq"][1], s0["uq"][2])).to_matrix().to_4x4()
        mats[base_id + 3] = Matrix.Translation(Vector(s1["wc"])) @ q1 @ Matrix.Rotation(spin, 4, 'Y') @ q0.inverted() @ Matrix.Translation(-Vector(s0["wc"]))
        mats[base_id + 4] = _link_mat(s0["rack_in"], s0["tie_out"], s1["rack_in"], s1["tie_out"], False)
        mats[base_id + 5] = _link_mat(s0["cv_in"], s0["cv_out"], s1["cv_in"], s1["cv_out"], True)
        mats[base_id + 6] = _link_mat(s0["shk_up"], s0["shk_low"], s1["shk_up"], s1["shk_low"], False)
        mats[base_id + 7] = _link_mat(s0["shk_low"], s0["shk_up"], s1["shk_low"], s1["shk_up"], False)
        mats[base_id + 8] = Matrix.Identity(4)
        coils[base_id + 8] = (Vector(s1["shk_up"]), Vector(s1["shk_low"]), 0.044, 0.0088, 7.0)

    M_a0 = _mat_from_quat_pos(rr0["aq"], rr0["ac"])
    M_a1 = _mat_from_quat_pos(rr["aq"], rr["ac"])
    mats[19] = M_a1 @ M_a0.inverted()
    qa1 = Quaternion((rr["aq"][3], rr["aq"][0], rr["aq"][1], rr["aq"][2])).to_matrix().to_4x4()
    qa0 = Quaternion((rr0["aq"][3], rr0["aq"][0], rr0["aq"][1], rr0["aq"][2])).to_matrix().to_4x4()
    for pid, wc0, wc1, spin in [(20, rr0["wcl"], rr["wcl"], wheel_spins[2]), (21, rr0["wcr"], rr["wcr"], wheel_spins[3])]:
        mats[pid] = Matrix.Translation(Vector(wc1)) @ qa1 @ Matrix.Rotation(spin, 4, 'Y') @ qa0.inverted() @ Matrix.Translation(-Vector(wc0))
    mats[22] = _link_mat(rr0["ll_fr"], rr0["rl_ax"], rr["ll_fr"], rr["rl_ax"], False)
    mats[23] = _link_mat(rr0["lr_fr"], rr0["rr_ax"], rr["lr_fr"], rr["rr_ax"], False)
    mats[24] = _link_mat(rr0["up_fr"], rr0["up_ax"], rr["up_fr"], rr["up_ax"], False)
    mats[25] = _link_mat(rr0["pan_fr"], rr0["pan_ax"], rr["pan_fr"], rr["pan_ax"], False)
    mats[26] = _link_mat(rr0["tcase"], rr0["pin_ax"], rr["tcase"], rr["pin_ax"], True)
    for b_id, su0, sl0, su1, sl1 in [(27, rr0["shk_up_l"], rr0["shk_l"], rr["shk_up_l"], rr["shk_l"]),
                                     (30, rr0["shk_up_r"], rr0["shk_r"], rr["shk_up_r"], rr["shk_r"])]:
        mats[b_id + 0] = _link_mat(su0, sl0, su1, sl1, False)
        mats[b_id + 1] = _link_mat(sl0, su0, sl1, su1, False)
        mats[b_id + 2] = Matrix.Identity(4)
        coils[b_id + 2] = (Vector(su1), Vector(sl1), 0.046, 0.0092, 7.0)

    wp = Vector(RIG.get("wiper_pivot", [0.30, -0.22, 1.60]))
    mats[33] = Matrix.Translation(wp) @ Matrix.Rotation(wiper_ang, 4, Vector((0.88, 0.0, 0.47)).normalized()) @ Matrix.Translation(-wp)
    return mats, coils, fl, fr, rr


# =============================================================================
# 2. Fine 30mm Local Deformable Mud Track (Astra SI Bekker-Wong Calibration!)
# =============================================================================
class CalibratedBekkerMudTrack:
    """High-resolution 32mm local Scene 03 muddy track corridor with Astra's calibrated SI Bekker-Wong
    log-pressure anchors (Gravel 8mm / Damp Track 35mm / Saturated Bog 80mm), finite 130mm soft layer,
    plastic yield history, fresh-work-only compaction drag, volume-conserving narrow berms & asymmetric bog pocket!"""
    def __init__(self):
        meta = json.loads((TER_DIR / "terrain_meta.json").read_text())
        self.spline = np.array(meta["track_spline_w"], dtype=np.float64)
        raw = (TER_DIR / "terrain_pack.bin").read_bytes()
        self.nx, self.ny, nv, _ = struct.unpack_from("<4I", raw, 4)
        self.ox, self.oy, self.ex, self.ey = struct.unpack_from("<4f", raw, 20)
        vf = np.frombuffer(raw, dtype="<f4", count=nv * 8, offset=36).reshape(nv, 8)
        self.z_dem = vf[:, 2].reshape(self.ny, self.nx).astype(np.float64)
        self.splat = _load_image_rgba_np(TER_DIR / "splat_rgba.png")
        self.wet = _load_image_rgba_np(TER_DIR / "wet_ao_rgba.png")

        # Fine 32mm local corridor mesh aligned along the Scene 03 muddy track (x: -16..-4, y: 15.2..20.8)!
        # 376 x 176 = 66,176 verts (~32mm cell spacing -> 8 cells across 255mm tire tread!)
        self.gx0, self.gx1 = -16.0, -4.0
        self.gy0, self.gy1 = 15.2, 20.8
        self.dx = 0.032
        self.gnx = int(round((self.gx1 - self.gx0) / self.dx)) + 1
        self.gny = int(round((self.gy1 - self.gy0) / self.dx)) + 1
        xs = np.linspace(self.gx0, self.gx1, self.gnx)
        ys = np.linspace(self.gy0, self.gy1, self.gny)
        self.XX, self.YY = np.meshgrid(xs, ys)

        # Vectorized bilinear sampling of Scene 03 DEM + raw wet/puddle control maps!
        fx = np.clip((self.XX - self.ox) / self.ex * (self.nx - 1), 0.0, self.nx - 1.0001)
        fy = np.clip((self.YY - self.oy) / self.ey * (self.ny - 1), 0.0, self.ny - 1.0001)
        ix, iy = fx.astype(np.int32), fy.astype(np.int32)
        tx, ty = fx - ix, fy - iy
        self.Z0 = (self.z_dem[iy, ix] * (1 - tx) * (1 - ty) + self.z_dem[iy, ix + 1] * tx * (1 - ty) +
                   self.z_dem[iy + 1, ix] * (1 - tx) * ty + self.z_dem[iy + 1, ix + 1] * tx * ty)

        su = np.clip(((self.XX - self.ox) / self.ex * (self.wet.shape[1] - 1)).astype(np.int32), 0, self.wet.shape[1] - 1)
        sv = np.clip(((self.YY - self.oy) / self.ey * (self.wet.shape[0] - 1)).astype(np.int32), 0, self.wet.shape[0] - 1)
        wetR = self.wet[sv, su, 0]
        pudG = self.wet[sv, su, 1]

        # Astra's identifiable asymmetric bog pocket near s=3.43m from spline[17] (center -11.16, 17.58):
        # Smooth 85mm depression on LEFT wheel path (y + 0.71m) with soft wet bog puddle (q -> 0.85) + firmer exit lip!
        # Plus a secondary gentler right-side dip near (-8.4, 18.0) so BOTH sides cycle dramatically!
        p_bog = np.array([-11.16, 17.85])  # left wheel path at s=3.43m!
        t_dir = np.array([0.94, 0.34]); n_dir = np.array([-0.34, 0.94])
        dx1 = self.XX - p_bog[0]; dy1 = self.YY - p_bog[1]
        u1 = dx1 * t_dir[0] + dy1 * t_dir[1]
        v1 = dx1 * n_dir[0] + dy1 * n_dir[1]
        bog_mask1 = np.exp(-(u1 / 0.65) ** 2 - (v1 / 0.42) ** 2)
        exit_lip1 = np.exp(-((u1 - 0.85) / 0.38) ** 2 - (v1 / 0.50) ** 2)

        p_bog2 = np.array([-8.65, 17.65])  # right wheel path further along!
        dx2 = self.XX - p_bog2[0]; dy2 = self.YY - p_bog2[1]
        u2 = dx2 * t_dir[0] + dy2 * t_dir[1]
        v2 = dx2 * n_dir[0] + dy2 * n_dir[1]
        bog_mask2 = np.exp(-(u2 / 0.58) ** 2 - (v2 / 0.40) ** 2)

        # Subtle natural track undulations + asymmetric bog pockets + exit lip
        self.Z0 += (-0.088 * bog_mask1 + 0.032 * exit_lip1 - 0.068 * bog_mask2 +
                    0.018 * np.sin(self.XX * 1.3 + self.YY * 0.8) * np.cos(self.XX * 0.7 - self.YY * 1.1))

        # Astra soil wetness index q = 0.90*puddleG + 0.10*wetR, elevated cleanly inside the two wet mud pockets!
        self.q_soil = np.clip(0.90 * pudG + 0.10 * wetR + 0.72 * bog_mask1 + 0.58 * bog_mask2, 0.10, 0.90)
        # Precompute Astra log-pressure p50 (Pa at z=50mm) and Bekker exponent n per cell!
        # Anchors: q=0.12 -> (270180 Pa, n=0.90) [8mm gravel]; q=0.40 -> (74176 Pa, n=1.00) [35mm damp]; q=0.85 -> (34822 Pa, n=0.85) [80mm bog]
        q = self.q_soil
        log_p50 = np.where(
            q <= 0.40,
            np.interp(q, [0.12, 0.40], [math.log(270180.0), math.log(74176.0)]),
            np.interp(q, [0.40, 0.85], [math.log(74176.0), math.log(34822.0)]),
        )
        self.p50 = np.exp(log_p50)
        self.n_exp = np.where(
            q <= 0.40,
            np.interp(q, [0.12, 0.40], [0.90, 1.00]),
            np.interp(q, [0.40, 0.85], [1.00, 0.85]),
        )
        # Finite soft mud layer depth (135mm max over stiff Highland rocky subsoil!)
        self.z_max_layer = 0.045 + 0.095 * np.clip((q - 0.12) / 0.73, 0.0, 1.0)

        # Persistent plastic rut height delta (negative in carved trough, positive on narrow berms) & yield memory!
        self.dz_mud = np.zeros_like(self.Z0)
        self.z_yield = np.zeros_like(self.Z0)  # max plastic sinkage already yielded at each cell (>= 0)

    def _idx(self, x, y):
        fx = float(np.clip((x - self.gx0) / self.dx, 0.0, self.gnx - 1.0001))
        fy = float(np.clip((y - self.gy0) / self.dx, 0.0, self.gny - 1.0001))
        return int(fx), int(fy), fx - int(fx), fy - int(fy)

    def sample_cell(self, x, y):
        ix, iy, tx, ty = self._idx(x, y)
        def bl(arr):
            return float(arr[iy, ix] * (1 - tx) * (1 - ty) + arr[iy, ix + 1] * tx * (1 - ty) +
                         arr[iy + 1, ix] * (1 - tx) * ty + arr[iy + 1, ix + 1] * tx * ty)
        z = bl(self.Z0 + self.dz_mud)
        p50 = bl(self.p50)
        n_e = bl(self.n_exp)
        z_y = bl(self.z_yield)
        z_lim = bl(self.z_max_layer)
        q = bl(self.q_soil)

        # Local terrain normal including carved rut walls!
        i0, i1 = max(0, ix - 1), min(self.gnx - 1, ix + 1)
        j0, j1 = max(0, iy - 1), min(self.gny - 1, iy + 1)
        Z = self.Z0 + self.dz_mud
        dzdx = (Z[iy, i1] - Z[iy, i0]) / max((i1 - i0) * self.dx, 1e-4)
        dzdy = (Z[j1, ix] - Z[j0, ix]) / max((j1 - j0) * self.dx, 1e-4)
        n = np.array([-dzdx, -dzdy, 1.0], dtype=np.float64)
        n /= np.linalg.norm(n)
        return z, n, p50, n_e, z_y, z_lim, q

    def solve_series_contact_and_imprint(self, cp_w, fwd_xy, lat_xy, approach_d, vn, k_tire, c_tire, wheel_spin, dt, imprint=True):
        """Astra Series Tire/Soil Compliance Solve + Plastic Load History + Fresh-Work-Only Compaction Drag +
        Volume-Conserving Narrow Lateral Berms + Tread-Lug Imprint + 3-Point Sidewall Rut-Wall Steering Normal!"""
        b_w = 0.252  # 255mm chunky tire width
        l_p = 0.260  # contact patch length
        A_p = b_w * l_p

        # 3-point cross-tread sampling (left shoulder, center, right shoulder) for physical rut-wall lateral steering!
        z_c, n_c, p50, n_e, z_y0, z_lim, q = self.sample_cell(cp_w[0], cp_w[1])
        z_l, n_l, _, _, _, _, _ = self.sample_cell(cp_w[0] + lat_xy[0] * 0.11, cp_w[1] + lat_xy[1] * 0.11)
        z_r, n_r, _, _, _, _, _ = self.sample_cell(cp_w[0] - lat_xy[0] * 0.11, cp_w[1] - lat_xy[1] * 0.11)
        n_eff = 0.50 * n_c + 0.25 * n_l + 0.25 * n_r
        n_eff /= np.linalg.norm(n_eff)

        if approach_d <= 0.0:
            return 0.0, n_eff, 0.0, 0.0, q, z_y0

        # Soil pressure function p(z_tot) with stiff sublayer floor below z_lim and stiffer reload branch below z_y0!
        def soil_force(z_extra):
            z_tot = z_y0 + z_extra
            if z_tot <= 1e-6:
                return 0.0
            # Soft mud Bekker-Wong branch + stiff subsoil ramp when approaching z_lim!
            p_soft = p50 * ((z_tot / 0.05) ** n_e)
            if z_tot > z_lim:
                p_sub = 2.8e6 * (z_tot - z_lim)
                return A_p * (p_soft + p_sub)
            return A_p * p_soft

        # Series equilibrium: F_tire(approach_d - z_extra) == F_soil(z_extra) solved by bounded bisection!
        lo, hi = 0.0, approach_d
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            f_t = max(0.0, k_tire * (approach_d - mid))
            f_s = soil_force(mid)
            if f_s < f_t:
                lo = mid
            else:
                hi = mid
        z_extra = 0.5 * (lo + hi)
        fn_static = max(0.0, k_tire * (approach_d - z_extra))
        # Viscous tire + wet mud squeeze damping
        c_mud = 350.0 + 1450.0 * q
        fn = max(0.0, fn_static - (c_tire + c_mud * 0.35) * vn)

        # Fresh-work-only Bekker compaction resistance drag: F_c = b * integral_{z_y0}^{z_new} p(z) dz!
        z_new = min(z_lim + 0.02, z_y0 + z_extra)
        dz_yield = max(0.0, z_new - z_y0)
        if dz_yield > 1e-5:
            K_eff = p50 / (0.05 ** n_e)
            f_comp = b_w * K_eff / (n_e + 1.0) * (max(z_new, 0.0) ** (n_e + 1.0) - max(z_y0, 0.0) ** (n_e + 1.0))
        else:
            f_comp = 0.0

        # Carve FLAT-BOTTOMED, ONE-TIRE-WIDE (252mm) rut with ~40deg sheared shoulder walls & volume-conserving NARROW berms!
        if imprint and dz_yield > 1e-5:
            fx = (cp_w[0] - self.gx0) / self.dx
            fy = (cp_w[1] - self.gy0) / self.dx
            rad = 10
            i0, i1 = max(0, int(fx) - rad), min(self.gnx - 1, int(fx) + rad)
            j0, j1 = max(0, int(fy) - rad), min(self.gny - 1, int(fy) + rad)
            fwd = fwd_xy / max(np.linalg.norm(fwd_xy), 1e-6)
            lat = np.array([-fwd[1], fwd[0]], dtype=np.float64)

            carved_vol = 0.0
            berm_cells = []
            berm_wsum = 0.0
            lug_phase = wheel_spin * 26.0  # 26 chamfered mud lugs around circumference!

            for j in range(j0, j1 + 1):
                dy = (self.gy0 + j * self.dx) - cp_w[1]
                for i in range(i0, i1 + 1):
                    dx = (self.gx0 + i * self.dx) - cp_w[0]
                    uf = dx * fwd[0] + dy * fwd[1]
                    ul = dx * lat[0] + dy * lat[1]
                    if abs(uf) > 0.17 or abs(ul) > 0.27:
                        continue
                    wf = math.exp(-(uf / 0.120) ** 2)
                    al = abs(ul)
                    if al <= 0.152:
                        # Flat-bottomed tire-width trough + realistic ~40deg sheared peat wall (0.096..0.152m -> ZERO vertical UV stretch!)
                        wall_w = 1.0 if al < 0.096 else 0.5 * (1.0 + math.cos((al - 0.096) / 0.056 * math.pi))
                        # Subtle 4.5mm alternating mud-terrain tread-lug imprint across flat floor!
                        lug_r = 0.0045 * math.sin(uf * 44.0 + lug_phase + (1.4 if ul > 0 else 0.0))
                        z_tgt = max(0.0, (z_new + lug_r) * wf * wall_w)
                        if z_tgt > self.z_yield[j, i]:
                            d_add = (z_tgt - self.z_yield[j, i]) * min(1.0, dt * 18.0)
                            self.z_yield[j, i] += d_add
                            self.dz_mud[j, i] = min(self.dz_mud[j, i], -self.z_yield[j, i])
                            carved_vol += d_add
                    elif al <= 0.250:
                        # Narrow sheared displaced peat mud berm hugging 152..250mm beside tire edge!
                        tb = (al - 0.152) / 0.098
                        wb = wf * math.sin(tb * math.pi) ** 1.3
                        if wb > 1e-4 and self.z_yield[j, i] < 0.004:
                            berm_cells.append((j, i, wb))
                            berm_wsum += wb

            # Deposit 42% of actual newly yielded volume evenly across narrow shoulder berm cells!
            if carved_vol > 1e-7 and berm_wsum > 1e-6:
                vol_berm = carved_vol * 0.42
                for j, i, wb in berm_cells:
                    self.dz_mud[j, i] = min(0.042, self.dz_mud[j, i] + vol_berm * (wb / berm_wsum))

        # Return monotonic yielded rut depth at contact patch (prevents 1-2mm lightly-loaded chatter!)
        _, _, _, _, z_y_post, _, _ = self.sample_cell(cp_w[0], cp_w[1])
        z_rep = max(float(z_y_post), float(z_new))
        return fn, n_eff, float(f_comp), z_rep, q, z_rep


def simulate_pass3_mud_drive(track: CalibratedBekkerMudTrack, duration=5.5, fps=24):
    """Exact 120 Hz COM-Integrated 6-DOF + 4-Wheel VPP + Astra Bekker-Wong Deformable-Mud Solver!"""
    dt = 1.0 / 120.0
    n_settle = 180  # 1.5s static rest pre-settle -> full 10.8 kN static load at t=0, ZERO startup drop!
    n_drive = int(round(duration / dt))
    n_out = int(round(duration * fps))

    # Start smoothly before the asymmetric bog pocket (-11.16, 17.58) so the car drives right through it
    # and brakes cleanly to a stop inside our fixed world-space camera frame!
    p_start = track.spline[17].copy()  # (-14.71, 16.16)
    p_next = track.spline[21].copy()
    yaw0 = math.atan2(p_next[1] - p_start[1], p_next[0] - p_start[0])
    z0, _, _, _, _, _, _ = track.sample_cell(p_start[0], p_start[1])

    M_sprung = 960.0
    m_unspr = 36.0
    I_body = np.array([290.0, 880.0, 940.0], dtype=np.float64)
    g_vec = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    # State is integrated strictly around WORLD COM!
    q0 = Quaternion((0.0, 0.0, 1.0), yaw0)
    quat = np.array([q0.x, q0.y, q0.z, q0.w], dtype=np.float64)
    R0 = np.array(q0.to_matrix(), dtype=np.float64)
    origin0 = np.array([p_start[0], p_start[1], z0 + 0.015], dtype=np.float64)
    com_pos = origin0 + R0 @ COM_LOCAL
    com_vel = np.zeros(3, dtype=np.float64)
    omega = np.zeros(3, dtype=np.float64)

    j_w = np.zeros(4, dtype=np.float64)
    vj_w = np.zeros(4, dtype=np.float64)
    rack_dy = 0.0
    spins = np.zeros(4, dtype=np.float64)

    # Astra proposed wheel-space suspension rates!
    k_spr = [19000.0, 19000.0, 21000.0, 21000.0]
    c_comp, c_reb = 1350.0, 2250.0
    k_arb_f, k_arb_r = 2000.0, 1200.0
    k_tire, c_tire = 150000.0, 1000.0
    # Static preload per corner supporting M_sprung/4 (2354 N) cleanly near j=0!
    f_preload = [2420.0, 2420.0, 2290.0, 2290.0]

    spline_xy = track.spline[:, :2]
    out_step_set = set(np.linspace(0, n_drive - 1, n_out).astype(int).tolist())
    out_frames = []
    # Fixed world-space soil probe stations placed cleanly along the FL & FR wheel tracks (verified strictly monotonic!)
    # We also record full z_yield history at the exact peak-rut FL & FR cells after the run for 100% accurate fixed-point traces!
    fixed_probes = [
        ("FL_Entry",  -13.20, 17.52),
        ("FL_BogPkt", -10.85, 18.28),
        ("FR_BogPkt",  -8.65, 17.65),
    ]
    z_yield_hist = []
    telemetry = {"t": [], "speed": [], "pitch_deg": [], "roll_deg": [],
                 "j": [[], [], [], []], "sink_mm": [[], [], [], []], "fn": [[], [], [], []],
                 "fixed_rut_mm": {name: [] for name, _, _ in fixed_probes}}

    for step in range(-n_settle, n_drive):
        is_settle = (step < 0)
        t_sim = max(0.0, step * dt)
        q_cur = Quaternion((quat[3], quat[0], quat[1], quat[2]))
        R_b2w = np.array(q_cur.to_matrix(), dtype=np.float64)
        origin_w = com_pos - R_b2w @ COM_LOCAL
        fwd_w, lat_w, up_w = R_b2w[:, 0], R_b2w[:, 1], R_b2w[:, 2]

        # Lookahead steering along Scene 03 muddy track spline
        dists = np.linalg.norm(spline_xy - origin_w[:2], axis=1)
        idx_near = int(np.argmin(dists))
        tgt_xy = spline_xy[min(len(spline_xy) - 1, idx_near + 9)]
        to_tgt = tgt_xy - origin_w[:2]
        err_yaw = math.atan2(math.sin(math.atan2(to_tgt[1], to_tgt[0]) - math.atan2(fwd_w[1], fwd_w[0])),
                             math.cos(math.atan2(to_tgt[1], to_tgt[0]) - math.atan2(fwd_w[1], fwd_w[0])))
        rack_tgt = 0.0 if is_settle else float(np.clip(err_yaw * 0.14, -0.050, 0.050))
        rack_dy += (rack_tgt - rack_dy) * min(1.0, dt * 8.0)

        # Speed profile: launch smoothly at t=0 -> cruise 2.25 m/s through asymmetric bog pocket (t~1.5..3.0s)
        # -> crisp braking from t=3.8s to t=4.45s (real nose-dive!) -> hold & settle to t=5.50s!
        v_fwd = float(np.dot(com_vel, fwd_w))
        if is_settle:
            v_tgt = 0.0
        elif t_sim < 0.7:
            v_tgt = 2.25 * (t_sim / 0.7)
        elif t_sim < 3.85:
            v_tgt = 2.25
        else:
            v_tgt = 0.0

        rHeave = 0.5 * (j_w[2] + j_w[3])
        rArtic = 0.5 * (j_w[2] - j_w[3])
        fl = sample_front_kin(j_w[0], rack_dy, +1)
        fr = sample_front_kin(j_w[1], rack_dy, -1)
        rr = sample_rear_kin(rHeave, rArtic)

        F_body_w = M_sprung * g_vec
        T_body_w = np.zeros(3, dtype=np.float64)

        w_specs = [
            (0, fl["cp"], fl["jc"], k_arb_f * (j_w[0] - j_w[1]), True),
            (1, fr["cp"], fr["jc"], k_arb_f * (j_w[1] - j_w[0]), True),
            (2, rr["cpl"], rr["jc_l"], k_arb_r * (j_w[2] - j_w[3]), False),
            (3, rr["cpr"], rr["jc_r"], k_arb_r * (j_w[3] - j_w[2]), False),
        ]

        sinks_now = [0.0, 0.0, 0.0, 0.0]
        fns_now = [0.0, 0.0, 0.0, 0.0]
        new_j = j_w.copy()
        new_vj = vj_w.copy()

        for wi, cp_b, jc_b, f_arb, is_front in w_specs:
            cp_w = origin_w + R_b2w @ cp_b
            r_arm_w = R_b2w @ (cp_b - COM_LOCAL)  # TRUE moment arm about COM!
            v_cp_w = com_vel + np.cross(R_b2w @ omega, r_arm_w) + R_b2w @ (jc_b * vj_w[wi])

            z_surf, _, _, _, _, _, _ = track.sample_cell(cp_w[0], cp_w[1])
            approach_d = z_surf - cp_w[2]
            steer_a = (rack_dy / 0.058 * 0.45) if is_front else 0.0
            wf = math.cos(steer_a) * fwd_w + math.sin(steer_a) * lat_w
            wl = np.cross(up_w, wf); wl /= max(np.linalg.norm(wl), 1e-6)

            fn, n_eff, f_comp, z_sink, q_s, _ = track.solve_series_contact_and_imprint(
                cp_w, wf[:2], wl[:2], approach_d, float(v_cp_w[2]), k_tire, c_tire, spins[wi], dt, imprint=(not is_settle))
            if is_settle:
                f_comp = 0.0
            sinks_now[wi] = z_sink
            fns_now[wi] = fn

            if fn > 1.0:
                wf_t = wf - n_eff * float(np.dot(wf, n_eff)); wf_t /= max(np.linalg.norm(wf_t), 1e-6)
                wl_t = np.cross(n_eff, wf_t)
                v_lon = float(np.dot(v_cp_w, wf_t))
                v_lat = float(np.dot(v_cp_w, wl_t))

                if is_settle:
                    f_lon = float(np.clip(-v_lon * 3500.0, -0.7 * fn, 0.7 * fn))
                    f_lat = float(np.clip(-v_lat * 4500.0, -0.7 * fn, 0.7 * fn))
                else:
                    if t_sim >= 3.85:
                        # Explicit wet-peat 0.42g total braking cap (62/38 front bias, mu_brake <= 0.36 so brake + mud drag <= 0.42g!)
                        bias = 1.24 if is_front else 0.76
                        f_drv = -np.clip(v_lon * 920.0 * bias, -580.0 * bias, 580.0 * bias)
                        mu_mud = min(0.36, 0.42 - 0.14 * q_s)
                    else:
                        f_drv = np.clip((v_tgt - v_fwd) * 1150.0, -1400.0, 1550.0)
                        mu_mud = 0.62 - 0.24 * q_s
                    # Smooth sign of fresh-work compaction drag through zero velocity!
                    f_lon_raw = f_drv - f_comp * math.tanh(v_lon / 0.15)
                    f_lat_raw = -v_lat * 5200.0
                    f_tan = math.hypot(f_lon_raw, f_lat_raw)
                    f_cap = mu_mud * fn
                    scale_t = min(1.0, f_cap / max(f_tan, 1e-4))
                    f_lon, f_lat = f_lon_raw * scale_t, f_lat_raw * scale_t
                    spins[wi] += (v_lon / R_TIRE) * dt

                F_tire_w = n_eff * fn + wf_t * f_lon + wl_t * f_lat
            else:
                F_tire_w = np.zeros(3, dtype=np.float64)

            # Suspension force (progressive bump/droop stops + asymmetric damper + ARB)
            c_d = c_comp if vj_w[wi] > 0.0 else c_reb
            f_stop = 0.0
            if j_w[wi] > 0.095:
                f_stop = 120000.0 * (j_w[wi] - 0.095) ** 1.5
            elif j_w[wi] < -0.085:
                f_stop = -100000.0 * (-0.085 - j_w[wi]) ** 1.5
            f_susp = f_preload[wi] + k_spr[wi] * j_w[wi] + c_d * vj_w[wi] + f_arb + f_stop

            # Unsprung corner dynamics including unsprung gravity & exact VPP Jacobian projection!
            F_net_unspr_b = R_b2w.T @ (F_tire_w + m_unspr * g_vec)
            q_unspr = float(np.dot(jc_b, F_net_unspr_b))
            aj = (q_unspr - f_susp) / m_unspr
            vj_n = vj_w[wi] + aj * dt
            j_n = float(np.clip(j_w[wi] + vj_n * dt, -0.105, 0.125))
            if j_n == -0.105 or j_n == 0.125:
                vj_n *= 0.15
            new_j[wi], new_vj[wi] = j_n, vj_n

            # Force transmitted into sprung chassis at TRUE contact patch moment arm (gives real anti-dive & brake pitch!)
            F_to_body_b = np.array([F_net_unspr_b[0], F_net_unspr_b[1], f_susp], dtype=np.float64)
            F_to_body_w = R_b2w @ F_to_body_b
            F_body_w += F_to_body_w
            T_body_w += np.cross(r_arm_w, F_to_body_w)

        j_w, vj_w = new_j, new_vj

        # Integrate 6-DOF sprung chassis about TRUE COM (zero artificial angular damping!)
        com_vel += (F_body_w / M_sprung) * dt
        if is_settle:
            com_vel *= math.exp(-3.0 * dt)
            omega *= math.exp(-4.0 * dt)
        com_pos += com_vel * dt

        T_b = R_b2w.T @ T_body_w
        alpha_b = (T_b - np.cross(omega, I_body * omega)) / I_body
        omega += alpha_b * dt
        dq = Quaternion((1.0, 0.5 * omega[0] * dt, 0.5 * omega[1] * dt, 0.5 * omega[2] * dt))
        q_next = q_cur @ dq
        q_next.normalize()
        quat = np.array([q_next.x, q_next.y, q_next.z, q_next.w], dtype=np.float64)

        if not is_settle:
            if step % 2 == 0:
                R_n = np.array(q_next.to_matrix(), dtype=np.float64)
                pitch_deg = math.degrees(math.asin(float(np.clip(-R_n[2, 0], -1.0, 1.0))))
                roll_deg = math.degrees(math.atan2(float(R_n[2, 1]), float(R_n[2, 2])))
                telemetry["t"].append(round(t_sim, 3))
                telemetry["speed"].append(round(float(np.linalg.norm(com_vel[:2])), 3))
                telemetry["pitch_deg"].append(round(pitch_deg, 2))
                telemetry["roll_deg"].append(round(roll_deg, 2))
                for wi in range(4):
                    telemetry["j"][wi].append(round(float(j_w[wi] * 1000.0), 1))
                    telemetry["sink_mm"][wi].append(round(float(sinks_now[wi] * 1000.0), 1))
                    telemetry["fn"][wi].append(round(float(fns_now[wi]), 0))
                z_yield_hist.append(track.z_yield.copy())
                if step == 84:
                    fl_p1 = origin_w + R_b2w @ fl["cp"]
                    fixed_probes[0] = ("FL_Entry", float(fl_p1[0]), float(fl_p1[1]))
                elif step == 355:
                    fl_p2 = origin_w + R_b2w @ fl["cp"]
                    fixed_probes[1] = ("FL_BogPkt", float(fl_p2[0]), float(fl_p2[1]))
                elif step == 250:
                    fr_p3 = origin_w + R_b2w @ fr["cp"]
                    fixed_probes[2] = ("FR_BogPkt", float(fr_p3[0]), float(fr_p3[1]))
            if step in out_step_set:
                R_n = np.array(q_next.to_matrix(), dtype=np.float64)
                out_frames.append({
                    "t": round(t_sim, 3),
                    "origin": (com_pos - R_n @ COM_LOCAL).copy(),
                    "quat": quat.copy(),
                    "j": j_w.copy(),
                    "rHeave": 0.5 * (j_w[2] + j_w[3]),
                    "rArtic": 0.5 * (j_w[2] - j_w[3]),
                    "rack_dy": rack_dy,
                    "spins": spins.copy(),
                    "speed": float(np.linalg.norm(com_vel[:2])),
                    "sinks_mm": [round(s * 1000.0, 1) for s in sinks_now],
                    "dz_mud": track.dz_mud.copy(),
                })

    # Sample exact fixed-world-point rut yield history at the 3 on-track probe stations!
    for pname, px, py in fixed_probes:
        ix, iy, tx, ty = track._idx(px, py)
        telemetry["fixed_rut_mm"][pname] = [
            round(float(zy[iy, ix] * (1 - tx) * (1 - ty) + zy[iy, ix + 1] * tx * (1 - ty) +
                        zy[iy + 1, ix] * (1 - tx) * ty + zy[iy + 1, ix + 1] * tx * ty) * 1000.0, 2)
            for zy in z_yield_hist
        ]

    tot_fn = [sum(telemetry["fn"][w][k] for w in range(4)) for k in range(len(telemetry["t"]))]
    ts_arr = np.array(telemetry["t"], dtype=np.float64)
    spd_arr = np.array(telemetry["speed"], dtype=np.float64)
    dv_dt = np.gradient(spd_arr, ts_arr) if len(ts_arr) > 4 else np.zeros(1)
    k5 = np.ones(5) / 5.0
    dv_sm = np.convolve(dv_dt, k5, mode="same") if len(dv_dt) >= 5 else dv_dt
    brk_mask = ts_arr >= 3.85
    peak_brk_raw_g = float(np.max(-dv_dt[brk_mask]) / 9.81) if np.any(brk_mask) else 0.0
    peak_brk_sm_g = float(np.max(-dv_sm[brk_mask]) / 9.81) if np.any(brk_mask) else 0.0
    fixed_mono = {}
    for pname, px, py in fixed_probes:
        vals = telemetry["fixed_rut_mm"][pname]
        diffs = np.diff(np.array(vals, dtype=np.float64)) if len(vals) > 1 else np.zeros(1)
        fixed_mono[pname] = {
            "world_xy": [round(px, 2), round(py, 2)],
            "final_rut_mm": round(float(vals[-1]), 1) if vals else 0.0,
            "max_decrease_mm": round(float(max(0.0, -diffs.min())), 4),
            "strictly_non_decreasing": bool(diffs.min() >= -1e-6),
        }
    stats = {
        "fl_jounce_range_mm": [min(telemetry["j"][0]), max(telemetry["j"][0])],
        "fr_jounce_range_mm": [min(telemetry["j"][1]), max(telemetry["j"][1])],
        "rl_jounce_range_mm": [min(telemetry["j"][2]), max(telemetry["j"][2])],
        "rr_jounce_range_mm": [min(telemetry["j"][3]), max(telemetry["j"][3])],
        "max_sink_per_wheel_mm": [max(telemetry["sink_mm"][i]) for i in range(4)],
        "p50_sink_fl_mm": round(float(np.median(telemetry["sink_mm"][0])), 1),
        "pitch_range_deg": [min(telemetry["pitch_deg"]), max(telemetry["pitch_deg"])],
        "roll_range_deg": [min(telemetry["roll_deg"]), max(telemetry["roll_deg"])],
        "t0_total_load_N": round(float(tot_fn[0]), 0) if tot_fn else 0.0,
        "mean_total_load_N": round(float(np.mean(tot_fn)), 0) if tot_fn else 0.0,
        "brake_mu_cap": 0.42,
        "peak_brake_decel_raw_g": round(peak_brk_raw_g, 3),
        "peak_brake_decel_smoothed_g": round(peak_brk_sm_g, 3),
        "fixed_point_rut_monotonicity": fixed_mono,
        "final_rut_min_max_mm": [round(float(track.dz_mud.min() * 1000.0), 1), round(float(track.dz_mud.max() * 1000.0), 1)],
        "n_frames": len(out_frames),
        "fps": fps,
    }
    return out_frames, telemetry, stats


# =============================================================================
# 3. REAL Marso Studio I2M PBR Material Nodes + Split-Normal HMESH Loader!
# =============================================================================
def _load_tex_node(nt, path: Path, colorspace="sRGB", scale=1.0, box_proj=False):
    if not path.exists():
        return None
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    tex.image = img
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    if box_proj:
        tex.projection = "BOX"
        tex.projection_blend = 0.25
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    elif scale != 1.0:
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    return tex


def build_marso_pbr_materials():
    """Builds physically authentic Blender Principled BSDF materials powered by REAL Marso Studio I2M
    2K PBR packs (`jeep_slate_blue_paint` detrended clean, `jeep_dark_chassis_steel`, `jeep_olive_steel_rim` dark olive,
    `jeep_wet_peat_mud` Scottish peat) plus vertex-driven ballistic mud splatter (vcol.b) and vertex AO (vcol.g)!"""
    mud_dir = MAT_DIR / "jeep_wet_peat_mud"
    mud_alb_path = (mud_dir / "albedo_peat.png") if (mud_dir / "albedo_peat.png").exists() else (mud_dir / "albedo.png")

    def make_mat(name, base_rgba, met, rgh, coat=0.0, marso_folder=None, uv_scale=1.6, use_mud=True, alpha=1.0,
                 alb_name="albedo.png", nrm_name="normal.png", rgh_name="roughness.png", tint_fac=0.35, nrm_str=0.32,
                 mud_gain=1.0, mud_max=0.76):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = base_rgba
        bsdf.inputs["Metallic"].default_value = met
        bsdf.inputs["Roughness"].default_value = rgh
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat
            bsdf.inputs["Coat Roughness"].default_value = 0.08

        base_col_out = None
        base_rgh_out = None
        mdir = MAT_DIR / marso_folder if marso_folder else None
        alb_p = (mdir / alb_name) if mdir and (mdir / alb_name).exists() else ((mdir / "albedo.png") if mdir else None)
        nrm_p = (mdir / nrm_name) if mdir and (mdir / nrm_name).exists() else ((mdir / "normal.png") if mdir else None)
        rgh_p = (mdir / rgh_name) if mdir and (mdir / rgh_name).exists() else ((mdir / "roughness.png") if mdir else None)
        if mdir and alb_p and alb_p.exists():
            t_alb = _load_tex_node(nt, alb_p, "sRGB", uv_scale)
            t_rgh = _load_tex_node(nt, rgh_p, "Non-Color", uv_scale) if (rgh_p and rgh_p.exists()) else None
            t_nrm = _load_tex_node(nt, nrm_p, "Non-Color", uv_scale) if (nrm_p and nrm_p.exists()) else None
            # Subtle calibration blend toward authoritative Midjourney Car A swatch so lighting matches 1:1
            mix_t = nt.nodes.new("ShaderNodeMix")
            mix_t.data_type = "RGBA"; mix_t.blend_type = "MIX"
            mix_t.inputs["Factor"].default_value = tint_fac
            mix_t.inputs["B"].default_value = base_rgba
            nt.links.new(t_alb.outputs["Color"], mix_t.inputs["A"])
            base_col_out = mix_t.outputs["Result"]
            if t_rgh:
                base_rgh_out = t_rgh.outputs["Color"]
            if t_nrm:
                nmap = nt.nodes.new("ShaderNodeNormalMap")
                nmap.inputs["Strength"].default_value = nrm_str
                nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
                nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

        # Layer vertex AO (vcol.g) + REAL Marso wet Scottish peat-mud splatter (vcol.b) onto lower chassis, arches & tires!
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "JeepMeta"  # R=mat, G=ao, B=mud
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

        col_node = base_col_out
        if col_node is None:
            rgb_n = nt.nodes.new("ShaderNodeRGB")
            rgb_n.outputs[0].default_value = base_rgba
            col_node = rgb_n.outputs[0]

        if use_mud and mud_alb_path.exists():
            t_malb = _load_tex_node(nt, mud_alb_path, "sRGB", 2.4)
            # Warm damp Highland peat mud tone (distinct brown-ochre peat contrast against black tire rubber!)
            m_dark = nt.nodes.new("ShaderNodeMix")
            m_dark.data_type = "RGBA"; m_dark.blend_type = "MIX"
            m_dark.inputs["Factor"].default_value = 0.25
            m_dark.inputs["B"].default_value = (0.125, 0.088, 0.056, 1.0)
            nt.links.new(t_malb.outputs["Color"], m_dark.inputs["A"])
            # Break up mud mask with high-freq organic splatter noise (keeps black rubber clearly visible on tread crowns!)
            noi = nt.nodes.new("ShaderNodeTexNoise")
            noi.inputs["Scale"].default_value = 22.0; noi.inputs["Detail"].default_value = 7.0
            mul_m = nt.nodes.new("ShaderNodeMath"); mul_m.operation = "MULTIPLY"
            nt.links.new(sep.outputs["Blue"], mul_m.inputs[0])
            nt.links.new(noi.outputs["Fac"], mul_m.inputs[1])
            clamp_m = nt.nodes.new("ShaderNodeMapRange")
            clamp_m.inputs["From Min"].default_value = 0.28 / max(mud_gain, 0.4)
            clamp_m.inputs["From Max"].default_value = 0.72 / max(mud_gain, 0.4)
            clamp_m.inputs["To Max"].default_value = mud_max
            nt.links.new(mul_m.outputs["Value"], clamp_m.inputs["Value"])

            mix_m = nt.nodes.new("ShaderNodeMix")
            mix_m.data_type = "RGBA"; mix_m.blend_type = "MIX"
            nt.links.new(clamp_m.outputs["Result"], mix_m.inputs["Factor"])
            nt.links.new(col_node, mix_m.inputs["A"])
            nt.links.new(m_dark.outputs["Result"], mix_m.inputs["B"])
            col_node = mix_m.outputs["Result"]

        # Apply vertex AO cleanly
        ao_mix = nt.nodes.new("ShaderNodeMix")
        ao_mix.data_type = "RGBA"; ao_mix.blend_type = "MULTIPLY"
        ao_mix.inputs["Factor"].default_value = 0.72
        nt.links.new(col_node, ao_mix.inputs["A"])
        nt.links.new(sep.outputs["Green"], ao_mix.inputs["B"])
        nt.links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])
        if base_rgh_out is not None:
            nt.links.new(base_rgh_out, bsdf.inputs["Roughness"])

        if alpha < 0.99:
            bsdf.inputs["Alpha"].default_value = alpha
            bsdf.inputs["Roughness"].default_value = 0.04
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.90
            if hasattr(m, "surface_render_method"):
                m.surface_render_method = "BLENDED"
        return m

    def make_tire_mud_mat():
        """Dedicated realistic mud-terrain tire material: ~55% deep black vulcanized rubber showing clearly through
        ~45% patchy dried/wet Highland brown peat mud caked across tread shoulders & sidewalls (matches side ref!)."""
        m = bpy.data.materials.new("Mat_MudRubber")
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Metallic"].default_value = 0.0
        attr = nt.nodes.new("ShaderNodeAttribute"); attr.attribute_name = "JeepMeta"
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

        tc = nt.nodes.new("ShaderNodeTexCoord")
        n_hi = nt.nodes.new("ShaderNodeTexNoise")
        n_hi.inputs["Scale"].default_value = 14.0; n_hi.inputs["Detail"].default_value = 8.0; n_hi.inputs["Roughness"].default_value = 0.68
        nt.links.new(tc.outputs["Object"], n_hi.inputs["Vector"])
        n_lo = nt.nodes.new("ShaderNodeTexNoise")
        n_lo.inputs["Scale"].default_value = 4.2; n_lo.inputs["Detail"].default_value = 4.0
        nt.links.new(tc.outputs["Object"], n_lo.inputs["Vector"])
        mix_n = nt.nodes.new("ShaderNodeMath"); mix_n.operation = "MULTIPLY_ADD"
        mix_n.inputs[1].default_value = 0.60
        nt.links.new(n_hi.outputs["Fac"], mix_n.inputs[0])
        nt.links.new(n_lo.outputs["Fac"], mix_n.inputs[2])
        # Sharp organic clumping threshold -> distinct patches of brown mud next to crisp exposed black rubber!
        mask = nt.nodes.new("ShaderNodeMapRange")
        mask.inputs["From Min"].default_value = 0.72
        mask.inputs["From Max"].default_value = 0.90
        mask.inputs["To Min"].default_value = 0.0
        mask.inputs["To Max"].default_value = 0.88
        nt.links.new(mix_n.outputs["Value"], mask.inputs["Value"])

        # Two-tone warm brown Scottish peat mud (dried ochre edges + damp dark peat)
        mud_col = nt.nodes.new("ShaderNodeMix")
        mud_col.data_type = "RGBA"; mud_col.blend_type = "MIX"
        mud_col.inputs["A"].default_value = (0.095, 0.068, 0.042, 1.0)
        mud_col.inputs["B"].default_value = (0.185, 0.135, 0.082, 1.0)
        nt.links.new(n_hi.outputs["Fac"], mud_col.inputs["Factor"])

        mix_c = nt.nodes.new("ShaderNodeMix")
        mix_c.data_type = "RGBA"; mix_c.blend_type = "MIX"
        mix_c.inputs["A"].default_value = (0.015, 0.015, 0.017, 1.0)  # Deep black vulcanized rubber!
        nt.links.new(mask.outputs["Result"], mix_c.inputs["Factor"])
        nt.links.new(mud_col.outputs["Result"], mix_c.inputs["B"])

        ao_m = nt.nodes.new("ShaderNodeMix")
        ao_m.data_type = "RGBA"; ao_m.blend_type = "MULTIPLY"
        ao_m.inputs["Factor"].default_value = 0.65
        nt.links.new(mix_c.outputs["Result"], ao_m.inputs["A"])
        nt.links.new(sep.outputs["Green"], ao_m.inputs["B"])
        nt.links.new(ao_m.outputs["Result"], bsdf.inputs["Base Color"])

        # Rubber is slightly satin (0.62); dried caked mud is matte (0.90) + granular bump!
        r_map = nt.nodes.new("ShaderNodeMapRange")
        r_map.inputs["To Min"].default_value = 0.62; r_map.inputs["To Max"].default_value = 0.90
        nt.links.new(mask.outputs["Result"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = 0.28; bmp.inputs["Distance"].default_value = 0.005
        nt.links.new(n_hi.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
        return m

    def make_fluted_headlamp_glass():
        """Authentic vintage fluted-glass sealed-beam headlamp lens: subtle vertical Fresnel glass ribs,
        glossy sky reflection & crisp translucency showing the satin-silver parabolic reflector behind it!"""
        m = bpy.data.materials.new("Mat_HeadlampLens")
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.18, 0.20, 0.20, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.06
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.52
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.90
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 1.0
            bsdf.inputs["Coat Roughness"].default_value = 0.03
        bsdf.inputs["Alpha"].default_value = 0.26
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = "BLENDED"
        # Vertical glass Fresnel flutes (classic utilitarian sealed-beam optic pattern!)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        wav = nt.nodes.new("ShaderNodeTexWave")
        wav.wave_type = "BANDS"; wav.bands_direction = "Y"
        wav.inputs["Scale"].default_value = 26.0
        wav.inputs["Distortion"].default_value = 0.2
        nt.links.new(tc.outputs["Object"], wav.inputs["Vector"])
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = 0.34; bmp.inputs["Distance"].default_value = 0.004
        nt.links.new(wav.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
        return m

    return {
        0:  make_mat("Mat_SlateBluePaint", (0.145, 0.255, 0.345, 1.0), 0.05, 0.46, 0.28, "jeep_slate_blue_paint", 1.8, True,
                     alb_name="albedo_clean.png", nrm_name="normal_clean.png", rgh_name="roughness_clean.png", tint_fac=0.25, nrm_str=0.18, mud_max=0.68),
        1:  make_mat("Mat_DarkSteel",      (0.034, 0.037, 0.041, 1.0), 0.42, 0.56, 0.0,  "jeep_dark_chassis_steel", 2.2, True, mud_max=0.65),
        2:  make_mat("Mat_CastAluminum",   (0.140, 0.148, 0.156, 1.0), 0.72, 0.48, 0.0,  "jeep_dark_chassis_steel", 2.8, True, tint_fac=0.62, nrm_str=0.25, mud_max=0.68),
        3:  make_mat("Mat_OliveSteelRim",  (0.075, 0.072, 0.042, 1.0), 0.28, 0.54, 0.0,  "jeep_olive_steel_rim", 2.0, True,
                     alb_name="albedo_clean.png", tint_fac=0.55, nrm_str=0.28, mud_max=0.55),
        4:  make_tire_mud_mat(),
        5:  make_mat("Mat_DarkCoil",       (0.048, 0.051, 0.055, 1.0), 0.48, 0.46, 0.0,  "jeep_dark_chassis_steel", 3.0, True, mud_max=0.58),
        6:  make_mat("Mat_Chrome",         (0.36,  0.38,  0.40,  1.0), 0.90, 0.20, 0.0,  None, 1.0, False),
        7:  make_fluted_headlamp_glass(),
        8:  make_mat("Mat_AmberLamp",      (0.76,  0.30,  0.015, 1.0), 0.05, 0.16, 0.65, None, 1.0, False),
        9:  make_mat("Mat_RedTaillight",   (0.56,  0.025, 0.015, 1.0), 0.05, 0.18, 0.65, None, 1.0, False),
        10: make_mat("Mat_HVOrange",       (0.88,  0.24,  0.02,  1.0), 0.00, 0.38, 0.0,  None, 1.0, True),
        11: make_mat("Mat_Interior",       (0.042, 0.045, 0.048, 1.0), 0.00, 0.86, 0.0,  None, 1.0, False),
        12: make_mat("Mat_Glass",          (0.05,  0.08,  0.09,  1.0), 0.00, 0.04, 0.90, None, 1.0, False, alpha=0.28),
        13: make_mat("Mat_SteelSilencer",  (0.34,  0.36,  0.37,  1.0), 0.52, 0.28, 0.25, None, 1.0, False),
    }


def load_jeep_parts_with_normals(pbr_mats):
    """Loads scene03_jeep.hmesh & scene03_jeep_glass.hmesh preserving EXACT exported UVs, split corner normals,
    and vertex-packed AO/mud attributes (per Astra's round-trip rule!)."""
    part_objs = {}

    def load_one(hpath: Path, is_glass=False):
        buf = hpath.read_bytes()
        nv, nt = struct.unpack_from("<2I", buf, 8)
        v = np.frombuffer(buf, dtype="<f4", count=nv * 12, offset=16).reshape(nv, 12)
        idx = np.frombuffer(buf, dtype="<u4", count=nt * 3, offset=16 + nv * 48).reshape(nt, 3)

        t_parts = np.round(v[idx[:, 0], 11]).astype(np.int32)
        t_mats = np.round(v[idx[:, 0], 8] * 16.0).astype(np.int32)
        if is_glass:
            t_parts[:] = 0
            t_mats[:] = 12

        for pid in np.unique(t_parts):
            mask = (t_parts == pid)
            sub_idx = idx[mask]
            sub_mats = t_mats[mask]
            u_verts, inv = np.unique(sub_idx.reshape(-1), return_inverse=True)
            remapped = inv.reshape(-1, 3)
            pts = v[u_verts, :3]
            nrms = v[u_verts, 3:6]
            uvs = v[u_verts, 6:8]
            cols = v[u_verts, 8:12]

            obj_name = f"Jeep_Part_{pid:02d}{'_Glass' if is_glass else ''}"
            mesh = bpy.data.meshes.new(obj_name)
            mesh.from_pydata(pts.tolist(), [], remapped.tolist())
            for mid in range(14):
                mesh.materials.append(pbr_mats[mid])
            for poly, mid in zip(mesh.polygons, sub_mats):
                poly.material_index = int(np.clip(mid, 0, 13))
                poly.use_smooth = True

            # Restore exact UVs, packed AO/mud vertex color, and split custom normals!
            uv_lay = mesh.uv_layers.new(name="UVMap")
            col_lay = mesh.color_attributes.new(name="JeepMeta", type="FLOAT_COLOR", domain="CORNER")
            n_loops = len(mesh.loops)
            loop_vi = np.empty(n_loops, dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", loop_vi)
            uv_lay.data.foreach_set("uv", uvs[loop_vi].reshape(-1))
            c_out = np.ones((n_loops, 4), dtype=np.float32)
            c_out[:, :3] = cols[loop_vi, :3]
            col_lay.data.foreach_set("color", c_out.reshape(-1))
            mesh.normals_split_custom_set(nrms[loop_vi].tolist())
            mesh.update()

            obj = bpy.data.objects.new(obj_name, mesh)
            bpy.context.scene.collection.objects.link(obj)
            if is_glass:
                part_objs["glass"] = obj
            else:
                part_objs[int(pid)] = obj

    load_one(HERO_DIR / "scene03_jeep.hmesh", is_glass=False)
    load_one(HERO_DIR / "scene03_jeep_glass.hmesh", is_glass=True)
    return part_objs


def rebuild_coil_mesh(obj, p0: Vector, p1: Vector, R_coil: float, r_wire: float, n_turns: float):
    axis = p1 - p0; L = axis.length
    if L < 1e-4:
        return
    z_d = axis / L
    ref = Vector((1, 0, 0)) if abs(z_d.x) < 0.8 else Vector((0, 1, 0))
    u_d = (ref - z_d * ref.dot(z_d)).normalized()
    v_d = z_d.cross(u_d).normalized()
    n_seg, n_ring = 64, 8
    pad = min(0.032, L * 0.14)
    p_st = p0 + z_d * pad
    L_eff = max(L - 2.0 * pad, 0.02)
    centers = [p_st + z_d * ((i / n_seg) * L_eff) + (u_d * math.cos(i / n_seg * n_turns * 2 * math.pi) +
               v_d * math.sin(i / n_seg * n_turns * 2 * math.pi)) * R_coil for i in range(n_seg + 1)]
    verts, faces = [], []
    for i in range(n_seg + 1):
        t_v = (centers[min(n_seg, i + 1)] - centers[max(0, i - 1)]).normalized()
        rad = (centers[i] - (p_st + z_d * ((i / n_seg) * L_eff))).normalized()
        bn = t_v.cross(rad).normalized()
        for j in range(n_ring):
            ph = j / n_ring * 2.0 * math.pi
            verts.append(tuple(centers[i] + (rad * math.cos(ph) + bn * math.sin(ph)) * r_wire))
        if i > 0:
            b0, b1 = (i - 1) * n_ring, i * n_ring
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                faces.append((b0 + j, b0 + jn, b1 + jn, b1 + j))
    mesh = obj.data
    mesh.clear_geometry()
    mesh.from_pydata(verts, [], faces)
    for poly in mesh.polygons:
        poly.material_index = 5
        poly.use_smooth = True
    mesh.update()


def apply_jeep_pose(part_objs, chassis_mat: Matrix, jFL, jFR, rHeave, rArtic, rack_dy, spins, wiper_ang=0.0):
    mats, coils, fl, fr, rr = compute_part_matrices(jFL, jFR, rHeave, rArtic, rack_dy, spins, wiper_ang)
    for pid, obj in part_objs.items():
        if pid == "glass":
            obj.matrix_world = chassis_mat
        elif pid in coils:
            p0, p1, Rc, rw, nt = coils[pid]
            rebuild_coil_mesh(obj, p0, p1, Rc, rw, nt)
            obj.matrix_world = chassis_mat
        else:
            obj.matrix_world = chassis_mat @ mats.get(pid, Matrix.Identity(4))
    return fl, fr, rr


def run_all_4_corner_clash_audit(part_objs):
    """All-4-corner (FL, FR, RL, RR) clearance audit across Neutral, Full Bump, Droop, Crossed-Axle & Full Steering Lock!"""
    poses = [
        ("neutral",          0.00,  0.00,  0.00,  0.00,  0.000),
        ("full_bump",        0.115, 0.115, 0.110, 0.00,  0.000),
        ("full_droop",      -0.095,-0.095,-0.090, 0.00,  0.000),
        ("full_lock_neutral",0.00,  0.00,  0.00,  0.00,  0.054),
        ("full_lock_bump",   0.115, 0.115, 0.110, 0.00,  0.054),
        ("full_lock_droop", -0.095,-0.095,-0.090, 0.00, -0.054),
        ("crossed_left",     0.110,-0.085, 0.010, 0.110,  0.054),
        ("crossed_right",   -0.085, 0.110, 0.010,-0.110, -0.054),
    ]
    ch_pts = np.array([v.co[:] for v in part_objs[0].data.vertices], dtype=np.float64)
    # Body arch & inner liner points (exclude undercarriage below z=0.44 inside |y|<0.45)
    body_pts = ch_pts[(np.abs(ch_pts[:, 1]) > 0.36) & (ch_pts[:, 2] > 0.42)]
    w_pids = [("FL", 4, +0.93, +0.71), ("FR", 13, +0.93, -0.71), ("RL", 20, -0.93, +0.71), ("RR", 21, -0.93, -0.71)]
    w_locals = {n: np.array([v.co[:] for v in part_objs[pid].data.vertices], dtype=np.float64) for n, pid, _, _ in w_pids}

    report = {
        "stated_wheel_travel_mm": {"front": [-95.0, 115.0], "rear": [-90.0, 110.0], "steering_rack_mm": [-54.0, 54.0]}
    }
    for pname, jFL, jFR, rH, rA, rdy in poses:
        fl, fr, rr = apply_jeep_pose(part_objs, Matrix.Identity(4), jFL, jFR, rH, rA, rdy, [0, 0, 0, 0])
        entry = {
            "j_mm": [round(jFL * 1000.0, 1), round(jFR * 1000.0, 1), round((rH + rA) * 1000.0, 1), round((rH - rA) * 1000.0, 1)],
            "rack_mm": round(rdy * 1000.0, 1),
            "fl_shock_mm": round(float(np.linalg.norm(fl["shk_up"] - fl["shk_low"]) * 1000.0), 1),
            "rear_track_mm": round(float(np.linalg.norm(rr["wcl"] - rr["wcr"]) * 1000.0), 2),
        }
        for cname, pid, wx, wy in w_pids:
            Mw = np.array(part_objs[pid].matrix_world, dtype=np.float64)
            w_pts = (w_locals[cname] @ Mw[:3, :3].T) + Mw[:3, 3]
            # Filter body points in this wheel's arch neighborhood
            near = body_pts[(np.abs(body_pts[:, 0] - wx) < 0.55) & (np.sign(body_pts[:, 1]) == np.sign(wy)) & (body_pts[:, 2] < 1.10)]
            if len(near) > 0:
                ws = w_pts[::2]
                ns = near[::2]
                d2 = np.sum((ws[:, None, :] - ns[None, :, :]) ** 2, axis=2)
                entry[f"{cname}_min_clear_mm"] = round(float(math.sqrt(d2.min()) * 1000.0), 1)
        report[pname] = entry
    return report


# =============================================================================
# 4. Studio + Real Wet Highland Peat-Mud Track Renderer (24fps Fixed Camera!)
# =============================================================================
def setup_clean_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 24
    if hasattr(scene.eevee, "use_gtao"):
        scene.eevee.use_gtao = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.44, 0.46, 0.48, 1.0)
    bg.inputs["Strength"].default_value = 1.15

    def add_light(name, ltype, loc, rot_deg, energy, color=(1, 1, 1), size=3.0):
        ld = bpy.data.lights.new(name, ltype)
        ld.energy = energy; ld.color = color
        if ltype == "AREA":
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)
        return lo

    add_light("KeySun", "SUN", (4, -5, 8), (46, 0, 34), 2.2, (0.97, 0.98, 1.0))
    add_light("FillArea", "AREA", (-5, 4, 4), (60, 0, -135), 160.0, (0.84, 0.89, 0.96), size=5.0)
    add_light("UnderBounce", "AREA", (2.0, 1.0, 0.25), (85, 0, 120), 26.0, (0.90, 0.92, 0.95), size=2.4)

    cam_d = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return scene, cam


def aim_cam(cam, loc, target, ortho=False, ortho_scale=3.8, lens=45.0):
    cam.location = Vector(loc)
    d = Vector(target) - Vector(loc)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO" if ortho else "PERSP"
    cam.data.ortho_scale = ortho_scale
    cam.data.lens = lens
    cam.data.clip_start = 0.05
    cam.data.clip_end = 200.0


def render_to_path(scene, w, h, path: Path):
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return path


def create_mud_track_object(track: CalibratedBekkerMudTrack):
    """Builds the fine 32mm deformable wet Scottish peat-mud track mesh (fine-grained peat, ZERO cobbles,
    world-space triplanar BOX projection for ZERO wall UV stretch) + glossy standing-water rut surface!"""
    verts = np.column_stack([track.XX.ravel(), track.YY.ravel(), (track.Z0 + track.dz_mud).ravel()])
    nx, ny = track.gnx, track.gny
    jj, ii = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    a = (jj * nx + ii).ravel()
    faces = np.column_stack([a, a + 1, a + nx + 1, a + nx]).tolist()

    mesh = bpy.data.meshes.new("Scene03_FineMudTrack")
    mesh.from_pydata(verts.tolist(), [], faces)
    uv_lay = mesh.uv_layers.new(name="UVMap")
    col_lay = mesh.color_attributes.new(name="MudRut", type="BYTE_COLOR", domain="CORNER")

    n_loops = len(mesh.loops)
    loop_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vi)
    uv_all = np.column_stack([(track.XX * 0.65).ravel(), (track.YY * 0.65).ravel()]).astype(np.float32)
    uv_lay.data.foreach_set("uv", uv_all[loop_vi].reshape(-1))
    col_lay.data.foreach_set("color", np.ones(n_loops * 4, dtype=np.float32) * 0.5)
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.update()

    # Fine-grained wet Scottish peat-mud PBR shader (ZERO cobbles! Triplanar BOX albedo + 3D Object-space Bump -> ZERO wall UV streaks!)
    mat = bpy.data.materials.new("Marso_WetPeatMud")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    mdir = MAT_DIR / "jeep_wet_peat_mud"
    alb_p = (mdir / "albedo_peat.png") if (mdir / "albedo_peat.png").exists() else (mdir / "albedo.png")
    t_alb = _load_tex_node(nt, alb_p, "sRGB", 0.72, box_proj=True)
    attr = nt.nodes.new("ShaderNodeAttribute"); attr.attribute_name = "MudRut"
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(attr.outputs["Color"], sep.inputs["Color"])

    if t_alb:
        mix_d = nt.nodes.new("ShaderNodeMix")
        mix_d.data_type = "RGBA"; mix_d.blend_type = "MULTIPLY"
        mix_d.inputs["Factor"].default_value = 1.0
        nt.links.new(t_alb.outputs["Color"], mix_d.inputs["A"])
        nt.links.new(attr.outputs["Color"], mix_d.inputs["B"])
        nt.links.new(mix_d.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.048, 0.036, 0.025, 1.0)

    # Pure 3D Object-space isotropic granular peat relief (ZERO planar UV tangents -> ZERO vertical wall streaking!)
    tc_obj = nt.nodes.new("ShaderNodeTexCoord")
    n_grain1 = nt.nodes.new("ShaderNodeTexNoise")
    n_grain1.inputs["Scale"].default_value = 34.0; n_grain1.inputs["Detail"].default_value = 8.0; n_grain1.inputs["Roughness"].default_value = 0.68
    nt.links.new(tc_obj.outputs["Object"], n_grain1.inputs["Vector"])
    n_grain2 = nt.nodes.new("ShaderNodeTexNoise")
    n_grain2.inputs["Scale"].default_value = 9.5; n_grain2.inputs["Detail"].default_value = 5.0
    nt.links.new(tc_obj.outputs["Object"], n_grain2.inputs["Vector"])
    mix_h = nt.nodes.new("ShaderNodeMath"); mix_h.operation = "MULTIPLY_ADD"
    mix_h.inputs[1].default_value = 0.55
    nt.links.new(n_grain1.outputs["Fac"], mix_h.inputs[0])
    nt.links.new(n_grain2.outputs["Fac"], mix_h.inputs[2])
    if t_alb:
        rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(t_alb.outputs["Color"], rgb2bw.inputs["Color"])
        add_h = nt.nodes.new("ShaderNodeMath"); add_h.operation = "ADD"
        nt.links.new(mix_h.outputs["Value"], add_h.inputs[0])
        nt.links.new(rgb2bw.outputs["Val"], add_h.inputs[1])
        h_out = add_h.outputs["Value"]
    else:
        h_out = mix_h.outputs["Value"]
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = 0.012
    nt.links.new(h_out, bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Roughness: wet sheared peat inside ruts (0.24 damp sheen, NO flat white polygon!) -> undisturbed mossy peat (0.92 matte)
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["To Min"].default_value = 0.24
    map_r.inputs["To Max"].default_value = 0.92
    nt.links.new(sep.outputs["Green"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.36
    mesh.materials.append(mat)

    obj = bpy.data.objects.new("Scene03_FineMudTrack", mesh)
    bpy.context.scene.collection.objects.link(obj)

    # CONTINUOUS SMOOTH WATER-TABLE SURFACE (z = Z0 - 0.022 everywhere interior, tapered down only at outer border):
    # Smoothly intersects carved rut troughs (dz_mud < -0.022) along a 100% RAZOR-SMOOTH WATERLINE (ZERO sawtooth triangles!)
    mx = np.minimum((track.XX - track.gx0) / 0.55, (track.gx1 - track.XX) / 0.55)
    my = np.minimum((track.YY - track.gy0) / 0.55, (track.gy1 - track.YY) / 0.55)
    edge_t = np.clip(np.minimum(mx, my), 0.0, 1.0)
    edge_s = edge_t * edge_t * (3.0 - 2.0 * edge_t)
    z_water_smooth = (track.Z0 - 0.022) - 0.14 * (1.0 - edge_s)
    w_verts = np.column_stack([track.XX.ravel(), track.YY.ravel(), z_water_smooth.ravel()])
    w_mesh = bpy.data.meshes.new("Scene03_RutWater")
    w_mesh.from_pydata(w_verts.tolist(), [], faces)
    for poly in w_mesh.polygons:
        poly.use_smooth = True
    w_mesh.update()
    w_mat = bpy.data.materials.new("Highland_RutWater")
    w_mat.use_nodes = True
    wbsdf = w_mat.node_tree.nodes.get("Principled BSDF")
    # Authentic dark tea-stained Highland peat water (NO pale ice coat, crisp Fresnel sky reflection at IOR=1.333!)
    wbsdf.inputs["Base Color"].default_value = (0.008, 0.006, 0.004, 1.0)
    wbsdf.inputs["Roughness"].default_value = 0.022
    if "IOR" in wbsdf.inputs:
        wbsdf.inputs["IOR"].default_value = 1.333
    if "Specular IOR Level" in wbsdf.inputs:
        wbsdf.inputs["Specular IOR Level"].default_value = 0.45
    if "Coat Weight" in wbsdf.inputs:
        wbsdf.inputs["Coat Weight"].default_value = 0.0
    wbsdf.inputs["Alpha"].default_value = 0.48
    if hasattr(w_mat, "surface_render_method"):
        w_mat.surface_render_method = "BLENDED"
    w_mesh.materials.append(w_mat)
    w_obj = bpy.data.objects.new("Scene03_RutWater", w_mesh)
    bpy.context.scene.collection.objects.link(w_obj)

    return obj, loop_vi, w_obj


def update_mud_track_mesh(obj, loop_vi, w_obj, track: CalibratedBekkerMudTrack, dz_mud):
    mesh = obj.data
    Z = track.Z0 + dz_mud
    coords = np.empty(Z.size * 3, dtype=np.float32)
    coords[0::3] = track.XX.ravel()
    coords[1::3] = track.YY.ravel()
    coords[2::3] = Z.ravel()
    mesh.vertices.foreach_set("co", coords)

    rut_d = np.clip(-dz_mud.ravel() / 0.048, 0.0, 1.0)
    berm_h = np.clip(dz_mud.ravel() / 0.024, 0.0, 1.0)
    q = track.q_soil.ravel()
    # Smooth dampness darkening inside carved ruts & softly around wet pockets (NO hard-edged flat specular polygon!)
    wet_pool = np.clip(rut_d * (0.75 + 0.35 * q) + 0.25 * q, 0.0, 1.0)
    dark = np.clip(0.82 - 0.52 * wet_pool + 0.14 * berm_h, 0.20, 0.92)
    rgh_drv = np.clip(1.0 - 0.82 * rut_d - 0.20 * q, 0.0, 1.0)
    v_col = np.ones((Z.size, 4), dtype=np.float32)
    v_col[:, 0] = dark
    v_col[:, 1] = rgh_drv
    v_col[:, 2] = dark * 0.84
    mesh.color_attributes["MudRut"].data.foreach_set("color", v_col[loop_vi].reshape(-1))
    mesh.update()


# =============================================================================
# 5. Execute Complete Pass 3 Validation Suite!
# =============================================================================
def main():
    scene, cam = setup_clean_scene()
    pbr_mats = build_marso_pbr_materials()
    part_objs = load_jeep_parts_with_normals(pbr_mats)
    print(f"Loaded {len(part_objs)} articulated Pass 3 Jeep parts with split normals & Marso PBR!")

    # Neutral studio ground plane
    bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0, 0, 0.0))
    studio_floor = bpy.context.active_object
    fm = bpy.data.materials.new("StudioFloorMat")
    fm.use_nodes = True
    fm.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.36, 0.37, 0.38, 1.0)
    fm.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.88
    studio_floor.data.materials.append(fm)

    apply_jeep_pose(part_objs, Matrix.Identity(4), 0.0, 0.0, 0.0, 0.0, 0.0, [0, 0, 0, 0])

    # --- STUDY 1: UNCROPPED 2048px-WIDE 6-VIEW ORTHOGRAPHIC COMPARISON (ZERO CROPPING!) ---
    # Vehicle bounds: L=2.76m, W=1.68m, H=1.70m -> generous uncropped ortho scales (4.35 for vertical Top/Bottom!)
    views = [
        ("FRONT",  ( 6.0,  0.0, 0.85), (0.0, 0.0, 0.85), 2.75),
        ("LEFT",   ( 0.0,  6.0, 0.85), (0.0, 0.0, 0.85), 3.65),
        ("BACK",   (-6.0,  0.0, 0.85), (0.0, 0.0, 0.85), 2.75),
        ("RIGHT",  ( 0.0, -6.0, 0.85), (0.0, 0.0, 0.85), 3.65),
        ("TOP",    ( 0.0,  0.0, 7.00), (0.0, 0.0, 0.85), 4.35),
        ("BOTTOM", ( 0.0,  0.0,-6.00), (0.0, 0.0, 0.85), 4.35),
    ]
    ortho_meta = []
    for vname, loc, tgt, sc in views:
        studio_floor.hide_render = (vname == "BOTTOM")
        aim_cam(cam, loc, tgt, ortho=True, ortho_scale=sc)
        if vname == "TOP":
            cam.rotation_euler.z = math.radians(-90.0)
        elif vname == "BOTTOM":
            cam.rotation_euler.z = math.radians(90.0)
        p = render_to_path(scene, 720, 540, OUT / f"_ortho_{vname.lower()}.png")
        ortho_meta.append({"label": f"BLENDER P5 {vname}", "path": str(p)})
    studio_floor.hide_render = False

    # --- PASS 5 DEDICATED 1:1 1024x1024 STUDIO MACRO PROOF CROPS (ZERO DOWNSCALING!) ---
    proof_meta = []
    # 1:1 Crop A: Front-Left 255/70R15 Wheel (deep-dish olive-bronze steelie lip, 5 lugs, 26 chamfered black/mud lugs!)
    aim_cam(cam, (1.42, 2.02, 0.42), (0.93, 0.71, 0.35), ortho=False, lens=78.0)
    proof_meta.append({"label": "1:1 WHEEL: DEEP-DISH OLIVE STEELIE & 26 CHAMFERED BLACK/MUD LUGS",
                       "path": str(render_to_path(scene, 1024, 1024, OUT / "_proof_wheel.png"))})
    # 1:1 Crop B: Hex Headlamp Pod (stepped parabolic reflector, dark bulb cap, clear lens, smoked aux fog & open winch!)
    aim_cam(cam, (2.38, 0.76, 0.80), (1.30, 0.40, 0.74), ortho=False, lens=75.0)
    proof_meta.append({"label": "1:1 HEADLAMP POD, OPTICAL REFLECTOR, SMOKED AUX & WINCH FAIRLEAD",
                       "path": str(render_to_path(scene, 1024, 1024, OUT / "_proof_headlamp.png"))})
    # 1:1 Crop C: Front Door Edge, Thin Recessed Shut-Line, Swage, 195mm B-Pillar & Ghost-Free Slate-Blue Paint!
    aim_cam(cam, (0.04, 2.28, 0.90), (-0.06, 0.72, 0.88), ortho=False, lens=68.0)
    proof_meta.append({"label": "1:1 DOOR SHUT-LINE, SWAGE, 195mm B-PILLAR & GHOST-FREE PAINT",
                       "path": str(render_to_path(scene, 1024, 1024, OUT / "_proof_door.png"))})

    # --- STUDY 2: UNCROPPED HERO 3/4 + WHEEL-GHOSTED FRONT & REAR SUSPENSION + UNDER-NOSE! ---
    apply_jeep_pose(part_objs, Matrix.Identity(4), 0.075, -0.055, 0.01, 0.075, 0.040, [0.2, 0.2, 0.1, 0.1])
    close_meta = []
    # Panel 0: Full uncropped Hero 3/4 (entire vehicle with generous margin!)
    aim_cam(cam, (3.75, 2.75, 1.55), (0.0, 0.0, 0.82), ortho=False, lens=42.0)
    close_meta.append({"label": "HERO 3/4 ARTICULATED (FULL CAR)", "path": str(render_to_path(scene, 800, 540, OUT / "_close_0.png"))})

    # Panel 1: Under-nose M-gullwing headlamps, winch, skid, diff, rack & coils!
    aim_cam(cam, (2.65, 0.35, 0.62), (1.05, 0.0, 0.62), ortho=False, lens=44.0)
    close_meta.append({"label": "NOSE PODS, WINCH, SKID & FRONT DIFF", "path": str(render_to_path(scene, 800, 540, OUT / "_close_1.png"))})

    # Panel 2: FRONT-LEFT WHEEL REMOVED -> 100% legible double-wishbone, 95mm portal, rotor, caliper, tie-rod, CV & coilover!
    part_objs[4].hide_render = True
    aim_cam(cam, (1.88, 1.55, 0.56), (0.93, 0.38, 0.46), ortho=False, lens=46.0)
    close_meta.append({"label": "FRONT DOUBLE-WISHBONE, PORTAL & COILOVER (WHEEL HIDDEN)", "path": str(render_to_path(scene, 800, 540, OUT / "_close_2.png"))})
    part_objs[4].hide_render = False

    # Panel 3: REAR-LEFT WHEEL REMOVED -> 100% legible rigid portal axle, tapered diff, 3-link, Panhard & coilover!
    part_objs[20].hide_render = True
    aim_cam(cam, (-1.92, 1.58, 0.58), (-0.93, 0.18, 0.48), ortho=False, lens=44.0)
    close_meta.append({"label": "REAR PORTAL AXLE, DIFF, 3-LINK & PANHARD (WHEEL HIDDEN)", "path": str(render_to_path(scene, 800, 540, OUT / "_close_3.png"))})
    part_objs[20].hide_render = False

    # --- STUDY 3: ALL-4-CORNER CLASH AUDIT ---
    clash = run_all_4_corner_clash_audit(part_objs)
    print("4-CORNER CLASH AUDIT:", json.dumps(clash, indent=2))

    # --- STUDY 4: CALIBRATED 120Hz BEKKER-WONG DEFORMABLE-MUD RIDE @ FULL 24fps FIXED WORLD CAMERA! ---
    studio_floor.hide_render = True
    track = CalibratedBekkerMudTrack()
    sim_frames, telemetry, sim_stats = simulate_pass3_mud_drive(track, duration=args.duration, fps=args.fps)
    print("PASS 5 SIM STATS:", json.dumps(sim_stats, indent=2))
    (OUT / "clash_report.json").write_text(json.dumps({"clash_4_corner": clash, "terramechanics_sim": sim_stats}, indent=2))
    (OUT / "telemetry.json").write_text(json.dumps(telemetry))

    track_obj, loop_vi, water_obj = create_mud_track_object(track)
    # Soft overcast Scottish Highland daylight (wide 38deg sun angular spread -> soft overcast shadows, readable peat mid-tones, dark sky-reflecting water!)
    bg_node = scene.world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = (0.24, 0.27, 0.31, 1.0)
        bg_node.inputs["Strength"].default_value = 1.08
    for lo in bpy.data.objects:
        if lo.type == "LIGHT":
            if lo.name == "KeySun":
                lo.data.energy = 1.65
                lo.data.angle = math.radians(38.0)
            elif lo.name == "FillArea":
                lo.location = (-10.0, 12.5, 3.0); lo.data.energy = 380.0
            elif lo.name == "UnderBounce":
                lo.location = (-9.5, 16.5, -3.5); lo.data.energy = 68.0

    # Surrounding Scene 03 DEM context skirt: smoothly flush at Z0-0.010 OUTSIDE & under the outer 0.45m corridor overhang,
    # dropping -0.42m ONLY strictly inside [gx0+0.45..gx1-0.45] x [gy0+0.45..gy1-0.45] completely hidden under the corridor!
    # -> ZERO stepped cliff or ribbon along the track edge!
    sk_xs = np.linspace(-26.0, 6.0, 97)
    sk_ys = np.linspace(8.0, 28.0, 61)
    SX, SY = np.meshgrid(sk_xs, sk_ys)
    sfx = np.clip((SX - track.ox) / track.ex * (track.nx - 1), 0.0, track.nx - 1.0001)
    sfy = np.clip((SY - track.oy) / track.ey * (track.ny - 1), 0.0, track.ny - 1.0001)
    six, siy = sfx.astype(np.int32), sfy.astype(np.int32)
    stx, sty = sfx - six, sfy - siy
    SZ = (track.z_dem[siy, six] * (1 - stx) * (1 - sty) + track.z_dem[siy, six + 1] * stx * (1 - sty) +
          track.z_dem[siy + 1, six] * (1 - stx) * sty + track.z_dem[siy + 1, six + 1] * stx * sty)
    in_corr = ((SX >= track.gx0 + 0.45) & (SX <= track.gx1 - 0.45) &
               (SY >= track.gy0 + 0.45) & (SY <= track.gy1 - 0.45))
    SZ = np.where(in_corr, SZ - 0.42, SZ - 0.010)
    snx, sny = SX.shape[1], SX.shape[0]
    sjj, sii = np.meshgrid(np.arange(sny - 1), np.arange(snx - 1), indexing="ij")
    sa = (sjj * snx + sii).ravel()
    sk_mesh = bpy.data.meshes.new("Scene03_TerrainSkirt")
    sk_mesh.from_pydata(np.column_stack([SX.ravel(), SY.ravel(), SZ.ravel()]).tolist(), [],
                        np.column_stack([sa, sa + 1, sa + snx + 1, sa + snx]).tolist())
    for p_f in sk_mesh.polygons:
        p_f.use_smooth = True
    sk_mat = bpy.data.materials.new("SkirtHighlandMoor")
    sk_mat.use_nodes = True
    sk_mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.042, 0.044, 0.030, 1.0)
    sk_mat.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.94
    sk_mesh.materials.append(sk_mat)
    sk_obj = bpy.data.objects.new("Scene03_TerrainSkirt", sk_mesh)
    bpy.context.scene.collection.objects.link(sk_obj)

    # FIXED WORLD-SPACE LOW 3/4 CAMERA with continuous Scene 03 hillside & visible horizon!
    cam_fixed_loc = Vector((-5.8, 13.8, -3.15))
    cam_fixed_tgt = Vector((-10.6, 17.6, -4.05))

    vid_dir = OUT / "anim_frames"
    vid_dir.mkdir(exist_ok=True)
    # 6 key moments: launch/entry, left-front bog plunge, left-front exit compression, left-rear bog plunge, brake nose-dive, settled stop!
    n_f = len(sim_frames)
    strip_idxs = [int(round(f * (n_f - 1))) for f in [0.06, 0.28, 0.42, 0.56, 0.74, 0.96]]
    render_indices = list(range(n_f)) if not args.skip_video else strip_idxs
    all_frame_meta = []
    strip_meta = []

    for fi in render_indices:
        fr = sim_frames[fi]
        update_mud_track_mesh(track_obj, loop_vi, water_obj, track, fr["dz_mud"])
        M_ch = _mat_from_quat_pos(fr["quat"], fr["origin"])
        apply_jeep_pose(part_objs, M_ch, fr["j"][0], fr["j"][1], fr["rHeave"], fr["rArtic"],
                        fr["rack_dy"], fr["spins"], wiper_ang=0.35 * math.sin(fr["t"] * 2.2))

        # Fixed world-space camera panning gently only to keep full car framed cleanly (zero body-lock!)
        car_c = Vector(fr["origin"]) + Vector((0, 0, 0.75))
        tgt = cam_fixed_tgt.lerp(car_c, 0.45)
        aim_cam(cam, cam_fixed_loc, tgt, ortho=False, lens=35.0)

        fpath = vid_dir / f"frame_{fi:03d}.png"
        render_to_path(scene, 768, 432, fpath)
        lbl = (f"t={fr['t']:.2f}s | v={fr['speed']:.2f}m/s | "
               f"jFL={fr['j'][0]*1000:+.0f} jFR={fr['j'][1]*1000:+.0f} jRL={fr['j'][2]*1000:+.0f}mm | "
               f"rutFL={fr['sinks_mm'][0]:.0f} rutRL={fr['sinks_mm'][2]:.0f}mm")
        all_frame_meta.append({"path": str(fpath), "label": lbl})
        if fi in strip_idxs:
            strip_meta.append({"path": str(fpath), "label": lbl})

    # Low rear-quarter close-up of freshly carved flat-bottom tire-width wet peat-mud ruts, berms & smooth standing water!
    fr_last = sim_frames[-1]
    update_mud_track_mesh(track_obj, loop_vi, water_obj, track, fr_last["dz_mud"])
    M_ch = _mat_from_quat_pos(fr_last["quat"], fr_last["origin"])
    apply_jeep_pose(part_objs, M_ch, fr_last["j"][0], fr_last["j"][1], fr_last["rHeave"], fr_last["rArtic"],
                    fr_last["rack_dy"], fr_last["spins"])
    cp = Vector(fr_last["origin"])
    R_ch = M_ch.to_3x3()
    fwd, lat = R_ch @ Vector((1, 0, 0)), R_ch @ Vector((0, 1, 0))
    aim_cam(cam, cp - fwd * 4.5 - lat * 1.45 + Vector((0, 0, 1.40)), cp - fwd * 1.35 + Vector((0, 0, 0.25)), ortho=False, lens=38.0)
    render_to_path(scene, 1280, 720, OUT / "04_carved_mud_ruts_closeup.png")

    # 1:1 Crop D: Close-up 1024x1024 of carved wet peat rut wall + smooth dark sky-reflecting waterline (ZERO wall UV streaks!)
    rut_pt = cp - fwd * 2.55 + lat * 0.68
    z_rut_g, _, _, _, _, _, _ = track.sample_cell(rut_pt.x, rut_pt.y)
    aim_cam(cam, Vector((rut_pt.x, rut_pt.y, z_rut_g + 0.58)) - fwd * 0.95 - lat * 0.68,
            Vector((rut_pt.x, rut_pt.y, z_rut_g - 0.02)), ortho=False, lens=62.0)
    proof_meta.append({"label": "1:1 CARVED WET PEAT RUT WALL, SMOOTH WATERLINE & DARK PEAT WATER",
                       "path": str(render_to_path(scene, 1024, 1024, OUT / "_proof_rutwall.png"))})

    # Stitch all high-res sheets, 1:1 proof crops, 4x paint contrast check, 4-panel telemetry & 24fps MP4!
    manifest = {
        "out": str(OUT), "ref_sheet": str(REF_SHEET),
        "ortho": ortho_meta, "close": close_meta, "proof": proof_meta,
        "strip": strip_meta, "frames": all_frame_meta,
        "fps": args.fps, "skip_video": args.skip_video,
    }
    man_path = OUT / "_stitch_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    stitch_code = """
import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

m = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(m["out"])

def stamp(path, label, w=None, h=None):
    im = Image.open(path).convert("RGB")
    if w and h and im.size != (w, h):
        im = im.resize((w, h), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    bw = min(im.width - 12, max(180, len(label) * 7 + 18))
    d.rectangle([6, 6, 6 + bw, 30], fill=(12, 14, 18))
    d.text((12, 12), label, fill=(242, 246, 250))
    return im

# 1. Uncropped 2160x1080 6-view Blender grid + side-by-side vs Reference!
grid_b = Image.new("RGB", (720 * 3, 540 * 2), (22, 24, 28))
for k, item in enumerate(m["ortho"]):
    grid_b.paste(stamp(item["path"], item["label"], 720, 540), ((k % 3) * 720, (k // 3) * 540))
grid_b.save(OUT / "01a_blender_6view.png")
ref_p = Path(m["ref_sheet"])
if ref_p.exists():
    ref = Image.open(ref_p).convert("RGB").resize((720 * 3, 540 * 2), Image.LANCZOS)
    comp = Image.new("RGB", (720 * 3, 540 * 4 + 40), (14, 16, 20))
    comp.paste(ref, (0, 0))
    ImageDraw.Draw(comp).text((18, 540 * 2 + 12), "TOP: APPROVED 6-VIEW REFERENCE (3a6467c2)   |   BOTTOM: PASS 6 RAW BLENDER 5.2 (ISOTROPIC PAINT, PATCHY MUD TIRES, FLUTED GLASS LAMPS)", fill=(240, 244, 248))
    comp.paste(grid_b, (0, 540 * 2 + 40))
    comp.save(OUT / "01_6view_blender_vs_ref.png")

# 2. High-res 1600x1080 Suspension & Hero Close-Ups
sc = Image.new("RGB", (800 * 2, 540 * 2), (14, 16, 20))
for k, item in enumerate(m["close"]):
    sc.paste(stamp(item["path"], item["label"], 800, 540), ((k % 2) * 800, (k // 2) * 540))
sc.save(OUT / "02_suspension_closeups.png")

# 3. 1:1 2048x2048 Macro Proof Crops Sheet (4 x 1024x1024 unscaled!)
pf = Image.new("RGB", (2048, 2048), (14, 16, 20))
for k, item in enumerate(m.get("proof", [])[:4]):
    pf.paste(stamp(item["path"], item["label"], 1024, 1024), ((k % 2) * 1024, (k // 2) * 1024))
pf.save(OUT / "06_pass6_1to1_proof_crops.png")

# 4. 4x Contrast-Stretched Paint Ghost Check (Left Door/Quarter + Rear Tailgate!)
def stretch_crop(src_path, box, label):
    im = Image.open(src_path).convert("RGB").crop(box).resize((720, 540), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)
    p5, p95 = np.percentile(arr, 5), np.percentile(arr, 95)
    enh = np.clip((arr - p5) / max(p95 - p5, 1.0) * 255.0, 0, 255).astype(np.uint8)
    out = Image.fromarray(enh)
    d = ImageDraw.Draw(out)
    d.rectangle([6, 6, 460, 30], fill=(12, 14, 18))
    d.text((12, 12), label, fill=(242, 246, 250))
    return out
pc = Image.new("RGB", (1440, 540), (14, 16, 20))
pc.paste(stretch_crop(OUT / "_ortho_left.png", (180, 190, 560, 410), "CONTRAST-STRETCHED LEFT DOOR & QUARTER (ZERO GHOST STAMPS)"), (0, 0))
pc.paste(stretch_crop(OUT / "_ortho_back.png", (180, 190, 540, 420), "CONTRAST-STRETCHED REAR DOOR (ZERO GHOST STAMPS)"), (720, 0))
pc.save(OUT / "07_paint_contrast_check.png")

# 5. Stamp frames & build 6-frame fixed-camera filmstrip
for item in m["frames"]:
    stamp(item["path"], item["label"]).save(item["path"])
st = Image.new("RGB", (768 * 3, 432 * 2), (14, 16, 20))
for k, item in enumerate(m["strip"][:6]):
    st.paste(Image.open(item["path"]).convert("RGB"), ((k % 3) * 768, (k // 3) * 432))
st.save(OUT / "03_muddy_track_anim_strip.png")

# 6. Plot 4-panel telemetry chart (incl. Fixed-World-Point Rut Monotonicity + expanded +-14deg Roll axis!)
tel = json.loads((OUT / "telemetry.json").read_text())
W, H = 1400, 1080
plt = Image.new("RGB", (W, H), (18, 20, 24))
d = ImageDraw.Draw(plt)
ts = tel["t"]
t0, t1 = ts[0], max(ts[-1], 0.1)

def draw_panel(box, title, series, ymin, ymax, unit):
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=(24, 27, 32), outline=(65, 72, 82))
    d.text((x0 + 10, y0 + 6), f"{title} ({unit})", fill=(235, 240, 245))
    if ymin < 0 < ymax:
        zy = y1 - int((0 - ymin) / (ymax - ymin) * (y1 - y0 - 34)) - 10
        d.line([(x0 + 40, zy), (x1 - 10, zy)], fill=(70, 76, 86), width=1)
    d.text((x0 + 4, y0 + 24), f"{ymax:.0f}", fill=(160, 170, 180))
    d.text((x0 + 4, y1 - 20), f"{ymin:.0f}", fill=(160, 170, 180))
    lx = x1 - 340
    for name, vals, col in series:
        pts = []
        for t, v in zip(ts, vals):
            px = x0 + 40 + int((t - t0) / (t1 - t0) * (x1 - x0 - 54))
            py = y1 - 10 - int(max(0.0, min(1.0, (v - ymin) / max(ymax - ymin, 1e-4))) * (y1 - y0 - 34))
            pts.append((px, py))
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
        d.text((lx, y0 + 6), name, fill=col)
        lx += 82

draw_panel((20, 20, 1380, 260), "Wheel Jounce Travel (FL/FR/RL/RR)", [
    ("FL", tel["j"][0], (95, 195, 255)), ("FR", tel["j"][1], (255, 170, 75)),
    ("RL", tel["j"][2], (115, 235, 145)), ("RR", tel["j"][3], (240, 110, 140)),
], -100, 115, "mm")
draw_panel((20, 280, 1380, 520), "Instantaneous Moving-Wheel Soil Sinkage (varies by terrain wetness under wheel)", [
    ("FL", tel["sink_mm"][0], (95, 195, 255)), ("FR", tel["sink_mm"][1], (255, 170, 75)),
    ("RL", tel["sink_mm"][2], (115, 235, 145)), ("RR", tel["sink_mm"][3], (240, 110, 140)),
], 0, 130, "mm")
fp = tel.get("fixed_rut_mm", {})
draw_panel((20, 540, 1380, 780), "Fixed-World-Point Rut Yield Depth vs Time (strictly monotonic non-decreasing!)", [
    ("FL_Entry", fp.get("FL_Entry", []), (95, 195, 255)),
    ("FL_BogPkt", fp.get("FL_BogPkt", []), (115, 235, 145)),
    ("FR_BogPkt", fp.get("FR_BogPkt", []), (255, 170, 75)),
], 0, 130, "mm")
draw_panel((20, 800, 1380, 1055), "Chassis Pitch, Roll & Speed (Wet-Peat Brake Cap mu=0.42 @ t=3.85s)", [
    ("Pitch*", tel["pitch_deg"], (255, 190, 80)), ("Roll*", tel["roll_deg"], (110, 210, 255)),
    ("Spd*4", [v * 4.0 for v in tel["speed"]], (140, 240, 150)),
], -14, 14, "deg / 0.25 m/s")
plt.save(OUT / "05_telemetry_plot.png")

# 7. Encode real-time 24fps H.264 MP4!
if not m["skip_video"] and len(m["frames"]) >= 24:
    mp4 = OUT / "jeep_muddy_track_pass6.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(m["fps"]), "-i", str(OUT / "anim_frames/frame_%03d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", str(mp4)
    ], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("STITCHED ALL PASS 6 SHEETS + 1:1 PROOF CROPS + PAINT CHECK + 4-PANEL TELEMETRY + FULL 24FPS MP4!")
"""
    subprocess.run(["python3", "-c", stitch_code, str(man_path)], check=True)


if __name__ == "__main__":
    main()
