#!/usr/bin/env python3
"""GPU-Accelerated NVIDIA Warp Wet-Cloth Simulation for Commercial Front-Load Washers (`sim_washers_warp.py`).

Simulates realistic, high-resolution 3D stitched garments (jeans with tubular legs, shirts & hoodies with dangling
sleeves, plush multi-hundred-vertex bath towels & flowing cotton bedsheets — ~3,500-4,000 verts / ~7,000 tris per
machine) inside a rotating perforated stainless-steel wash drum with 3 triangular lifter baffles on NVIDIA RTX 4090
using Warp 1.19 CUDA kernels + `wp.HashGrid` spatial-hash self-collision & inter-garment collision!

Outputs `scenes/<scene>/proxy/washers_warp_cache.npz` containing:
  - Per-machine stitched garment topologies (`verts`, `faces`, `garment_ids`, `materials`)
  - Track 0 (`W2` heavy darks, 144 frames @ 12 fps): start -> heavy CW baffle tumble -> brake -> settle
  - Track 1 (`W3` bright whites/towels, 144 frames @ 12 fps): start -> CCW baffle tumble -> brake -> settle
  - Track 2 (`W3` spin-extract -> FULL STOP -> delayed top-ceiling peel & gravity drop, 144 frames @ 12 fps):
      - f  0..23: spin ramp-up into hollow 360-deg centrifugal ring
      - f 24..55: peak extraction (exact integer 9 turns -> seamless loop!)
      - f 56..86: regenerative brake to FULL STOP (0 RPM) with garments plastered across the VISIBLE upper ceiling!
      - f 86..91: tiny damped settle rock -> drum completely motionless!
      - f 92..143: DRUM STOPPED (0 RPM) -> soaked sky-blue shirt & cream bath towel sag at top ceiling, peel loose
        one-by-one from the wet stainless roof, fold in mid-air, and drop heavily onto the bottom pile!

Run on GPU worker:
  .venv/bin/python harness/stages/sim_washers_warp.py --scene scenes/02a-night-laundry
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import warp as wp

wp.init()


# =============================================================================
# PROCEDURAL 3D STITCHED GARMENT MESH GENERATORS (REAL SHIRTS, JEANS & TOWELS!)
# =============================================================================
def _build_sheet_mesh(nu, nv, w_m, h_m, rng, crumple=0.015):
    """High-res flexible towel / bedsheet mesh."""
    u = np.linspace(-0.5, 0.5, nu)
    v = np.linspace(-0.5, 0.5, nv)
    verts = []
    ph = rng.uniform(0, 6.28, 4)
    for j, vv in enumerate(v):
        for i, uu in enumerate(u):
            z = crumple * (math.sin(uu * 9.0 + ph[0]) * math.cos(vv * 7.0 + ph[1]) +
                           0.5 * math.sin((uu - vv) * 14.0 + ph[2]))
            verts.append([uu * w_m, vv * h_m, z])
    faces = []
    for j in range(nv - 1):
        for i in range(nu - 1):
            a = j * nu + i
            b, c, d = a + 1, a + nu + 1, a + nu
            faces.append((a, b, c))
            faces.append((a, c, d))
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


def _build_tube_mesh(n_circ, n_len, rad_fn, length, axis="y", offset=(0, 0, 0), cap_top=False, cap_bot=False):
    """Hollow stitched fabric tube (torso, sleeve, or trouser leg)."""
    verts = []
    for j in range(n_len):
        t = j / max(1, n_len - 1)
        r_x, r_z = rad_fn(t)
        y = (t - 0.5) * length
        for i in range(n_circ):
            ang = 2.0 * math.pi * (i / n_circ)
            if axis == "y":
                p = [offset[0] + r_x * math.cos(ang), offset[1] + y, offset[2] + r_z * math.sin(ang)]
            else:
                p = [offset[0] + y, offset[1] + r_x * math.cos(ang), offset[2] + r_z * math.sin(ang)]
            verts.append(p)
    faces = []
    for j in range(n_len - 1):
        for i in range(n_circ):
            inext = (i + 1) % n_circ
            a = j * n_circ + i
            b = j * n_circ + inext
            c = (j + 1) * n_circ + inext
            d = (j + 1) * n_circ + i
            faces.append((a, b, c))
            faces.append((a, c, d))
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


def build_shirt_garment(scale=1.0, long_sleeve=True, rng=None):
    """Real 3D stitched shirt/hoodie: flattened tubular torso + two stitched sleeves!"""
    # Torso tube: 16 around x 11 tall = 176 verts
    v_body, f_body = _build_tube_mesh(
        16, 11,
        lambda t: (0.095 * scale * (1.0 - 0.12 * t), 0.036 * scale * (1.0 - 0.15 * t)),
        0.24 * scale, axis="y", offset=(0, 0, 0),
    )
    # Left & right sleeves attached near shoulder (y = +0.075 * scale)
    s_len = (0.19 if long_sleeve else 0.085) * scale
    s_seg = 9 if long_sleeve else 5
    v_sl, f_sl = _build_tube_mesh(
        10, s_seg,
        lambda t: (0.032 * scale * (1.0 - 0.25 * t), 0.024 * scale * (1.0 - 0.25 * t)),
        s_len, axis="x", offset=(-0.095 * scale - s_len * 0.45, 0.068 * scale, 0.0),
    )
    v_sr, f_sr = _build_tube_mesh(
        10, s_seg,
        lambda t: (0.032 * scale * (1.0 - 0.25 * (1.0 - t)), 0.024 * scale * (1.0 - 0.25 * (1.0 - t))),
        s_len, axis="x", offset=(+0.095 * scale + s_len * 0.45, 0.068 * scale, 0.0),
    )
    n0 = len(v_body)
    n1 = n0 + len(v_sl)
    verts = np.vstack([v_body, v_sl, v_sr])
    faces = np.vstack([f_body, f_sl + n0, f_sr + n1])

    # Stitch shoulder seams (extra structural edges connecting sleeve root ring to nearest torso shoulder verts!)
    stitch_edges = []
    # Left sleeve inner ring = last ring of v_sl (j = s_seg - 1)
    for i in range(10):
        vi = n0 + (s_seg - 1) * 10 + i
        d = np.linalg.norm(v_body - verts[vi], axis=1)
        stitch_edges.append((vi, int(np.argmin(d))))
    # Right sleeve inner ring = first ring of v_sr (j = 0)
    for i in range(10):
        vi = n1 + i
        d = np.linalg.norm(v_body - verts[vi], axis=1)
        stitch_edges.append((vi, int(np.argmin(d))))
    return verts, faces, stitch_edges


def build_jeans_garment(scale=1.0, rng=None):
    """Real 3D stitched pair of denim jeans / trousers: waist band + two long hollow trouser legs!"""
    v_waist, f_waist = _build_tube_mesh(
        16, 6,
        lambda t: (0.092 * scale, 0.038 * scale),
        0.10 * scale, axis="y", offset=(0, 0.11 * scale, 0),
    )
    v_l1, f_l1 = _build_tube_mesh(
        10, 11,
        lambda t: (0.042 * scale * (0.82 + 0.18 * t), 0.032 * scale * (0.82 + 0.18 * t)),
        0.24 * scale, axis="y", offset=(-0.048 * scale, -0.055 * scale, 0),
    )
    v_l2, f_l2 = _build_tube_mesh(
        10, 11,
        lambda t: (0.042 * scale * (0.82 + 0.18 * t), 0.032 * scale * (0.82 + 0.18 * t)),
        0.24 * scale, axis="y", offset=(+0.048 * scale, -0.055 * scale, 0),
    )
    n0 = len(v_waist)
    n1 = n0 + len(v_l1)
    verts = np.vstack([v_waist, v_l1, v_l2])
    faces = np.vstack([f_waist, f_l1 + n0, f_l2 + n1])

    stitch_edges = []
    # Stitch top ring of both legs (j = 10) onto bottom ring of waist
    for leg_off in (n0, n1):
        for i in range(10):
            vi = leg_off + 10 * 10 + i
            d = np.linalg.norm(v_waist - verts[vi], axis=1)
            stitch_edges.append((vi, int(np.argmin(d))))
    return verts, faces, stitch_edges


def extract_cloth_constraints(verts, faces, extra_edges, k_stretch, k_bend):
    """Extract unique structural edges (tri edges + stitch seams) AND hinge bending edges (opposite verts across shared edge)."""
    edge_to_opp = {}
    struct_set = set()
    for a, b, c in faces:
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            struct_set.add(key)
            edge_to_opp.setdefault(key, []).append(opp)
    for u, v in extra_edges:
        if u != v:
            struct_set.add((u, v) if u < v else (v, u))

    bend_set = set()
    for key, opps in edge_to_opp.items():
        if len(opps) == 2 and opps[0] != opps[1]:
            o0, o1 = opps[0], opps[1]
            bkey = (o0, o1) if o0 < o1 else (o1, o0)
            if bkey not in struct_set:
                bend_set.add(bkey)

    ea, eb, eL, eK = [], [], [], []
    for u, v in sorted(struct_set):
        d = float(np.linalg.norm(verts[v] - verts[u]))
        if d > 1e-5:
            ea.append(u); eb.append(v); eL.append(d); eK.append(k_stretch)
    for u, v in sorted(bend_set):
        d = float(np.linalg.norm(verts[v] - verts[u]))
        if d > 1e-5:
            ea.append(u); eb.append(v); eL.append(d); eK.append(k_bend)
    return (
        np.array(ea, dtype=np.int32),
        np.array(eb, dtype=np.int32),
        np.array(eL, dtype=np.float32),
        np.array(eK, dtype=np.float32),
    )


# =============================================================================
# NVIDIA WARP CUDA KERNELS (HIGH-RES WET CLOTH + HASHGRID SELF-COLLISION + DRUM)
# =============================================================================
@wp.kernel
def k_predict(
    pos: wp.array(dtype=wp.vec3),
    prev: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    gid: wp.array(dtype=int),
    u_peel: wp.array(dtype=float),
    adh_g: wp.array(dtype=float),
    peel_g: wp.array(dtype=float),
    dt: float,
    R_wall: float,
    water_y: float,
    v_cap: float,
):
    i = wp.tid()
    p = pos[i]
    v = vel[i]
    prev[i] = p

    g = gid[i]
    adh = adh_g[g]
    pl = peel_g[g]
    if pl > -0.5:
        att = wp.clamp((u_peel[i] - pl) / 0.24, 0.0, 1.0)
        adh = adh * att

    acc = wp.vec3(0.0, -9.81, 0.0)
    r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    w_band = wp.where(adh > 10.0, 0.068, 0.014)
    if r >= (R_wall - w_band) and r > 1e-5:
        rx = p[0] / r
        ry = p[1] / r
        acc = acc + wp.vec3(rx * adh, ry * adh, 0.0)
        # Static wet capillary shear friction cancels tangential gravity sliding while wet suction > 10 m/s^2
        st = wp.clamp((adh - 10.0) / 4.5, 0.0, 1.0)
        if st > 0.0:
            tx = ry
            ty = -rx
            g_tan = -9.81 * ty
            acc = acc - wp.vec3(tx * g_tan * st, ty * g_tan * st, 0.0)

    damp = 0.993
    if water_y > -0.22 and p[1] < water_y:
        damp = 0.968
        acc = acc + wp.vec3(0.0, 2.0, 0.0)

    v = v * damp + acc * dt
    vm = wp.length(v)
    if vm > v_cap:
        v = v * (v_cap / vm)
    vel[i] = v
    pos[i] = p + v * dt


@wp.kernel
def k_solve_edges(
    pos: wp.array(dtype=wp.vec3),
    corr: wp.array(dtype=wp.vec3),
    cnt: wp.array(dtype=int),
    ea: wp.array(dtype=int),
    eb: wp.array(dtype=int),
    eL: wp.array(dtype=float),
    eK: wp.array(dtype=float),
):
    e = wp.tid()
    a = ea[e]
    b = eb[e]
    pa = pos[a]
    pb = pos[b]
    diff = pb - pa
    dist = wp.length(diff)
    if dist < 1e-6:
        return
    c = ((dist - eL[e]) / dist) * (0.5 * eK[e])
    dv = diff * c
    wp.atomic_add(corr, a, dv)
    wp.atomic_add(corr, b, -dv)
    wp.atomic_add(cnt, a, 1)
    wp.atomic_add(cnt, b, 1)


@wp.kernel
def k_apply_corr(
    pos: wp.array(dtype=wp.vec3),
    corr: wp.array(dtype=wp.vec3),
    cnt: wp.array(dtype=int),
    relax: float,
):
    i = wp.tid()
    c = cnt[i]
    if c > 0:
        pos[i] = pos[i] + corr[i] * (relax / float(c))
    corr[i] = wp.vec3(0.0, 0.0, 0.0)
    cnt[i] = 0


@wp.kernel
def k_self_collision(
    grid: wp.uint64,
    pos: wp.array(dtype=wp.vec3),
    corr: wp.array(dtype=wp.vec3),
    cnt: wp.array(dtype=int),
    gid: wp.array(dtype=int),
    d_diff: float,
    d_same: float,
):
    i = wp.tid()
    pi = pos[i]
    gi = gid[i]
    q = wp.hash_grid_query(grid, pi, d_diff)
    idx = int(0)
    d_acc = wp.vec3(0.0, 0.0, 0.0)
    n_hit = int(0)
    while wp.hash_grid_query_next(q, idx):
        if idx == i:
            continue
        pj = pos[idx]
        diff = pi - pj
        d2 = wp.dot(diff, diff)
        dmin = wp.where(gid[idx] != gi, d_diff, d_same)
        if d2 < dmin * dmin and d2 > 1e-10:
            d = wp.sqrt(d2)
            d_acc = d_acc + diff * ((dmin - d) / d * 0.42)
            n_hit = n_hit + 1
    if n_hit > 0:
        corr[i] = d_acc / float(n_hit)
        cnt[i] = 1


@wp.kernel
def k_drum_baffles(
    pos: wp.array(dtype=wp.vec3),
    R_wall: float,
    z_min: float,
    z_max: float,
    theta_drum: float,
    omega: float,
    b_height: float,
):
    i = wp.tid()
    p = pos[i]
    x = p[0]
    y = p[1]
    z = p[2]

    # Axial rear steel wall + slightly convex front porthole glass dome
    r = wp.sqrt(x * x + y * y)
    r_frac = wp.clamp(r / R_wall, 0.0, 1.0)
    z_front = z_max - 0.018 * r_frac * r_frac
    z = wp.clamp(z, z_min, z_front)

    # Outer cylindrical stainless drum wall
    if r > R_wall and r > 1e-6:
        sc = R_wall / r
        x = x * sc
        y = y * sc
        r = R_wall

    # 3 Rotating stainless steel triangular lifter baffles (spaced 120 deg, offset 0.55 rad so spin-stop leaves 12 o'clock clear!)
    if b_height > 0.004 and r > 1e-5:
        ang = wp.atan2(y, x)
        drum_math = -theta_drum
        sgn_rot = wp.where(omega >= 0.0, -1.0, 1.0)
        b_half = 0.148
        for bi in range(3):
            ba = float(bi) * 2.0943951 + 0.55 + drum_math
            # Wrap angular diff to [-pi, pi]
            da = ang - ba
            da = da - 6.2831853 * wp.floor((da + 3.14159265) / 6.2831853)
            ada = wp.abs(da)
            if ada < b_half:
                prof = 1.0 - ada / b_half
                r_lim = R_wall - b_height * prof
                if r > r_lim:
                    # Push tangentially ahead of the sweeping baffle face + inward over the ridge
                    push_a = wp.where(da * sgn_rot >= -0.035, sgn_rot * 0.072, -sgn_rot * 0.025)
                    ang = ang + push_a * (0.45 + 0.55 * prof)
                    r = wp.min(r, r_lim + 0.005)
                    x = r * wp.cos(ang)
                    y = r * wp.sin(ang)

    pos[i] = wp.vec3(x, y, z)


@wp.kernel
def k_update_vel(
    pos: wp.array(dtype=wp.vec3),
    prev: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    gid: wp.array(dtype=int),
    u_peel: wp.array(dtype=float),
    adh_g: wp.array(dtype=float),
    peel_g: wp.array(dtype=float),
    dt: float,
    R_wall: float,
    omega: float,
):
    i = wp.tid()
    p = pos[i]
    v = (p - prev[i]) / dt

    g = gid[i]
    adh = adh_g[g]
    pl = peel_g[g]
    if pl > -0.5:
        att = wp.clamp((u_peel[i] - pl) / 0.24, 0.0, 1.0)
        adh = adh * att

    r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    w_band = wp.where(adh > 10.0, 0.068, 0.012)
    if r >= (R_wall - w_band) and r > 1e-5:
        rx = p[0] / r
        ry = p[1] / r
        tx = ry
        ty = -rx
        v_wall = omega * r
        vt = v[0] * tx + v[1] * ty
        vn = v[0] * rx + v[1] * ry
        cent = (vt * vt) / wp.max(r, 0.05)
        grip = wp.where(adh > 10.0, 0.996, wp.clamp(0.32 + 0.045 * cent + 0.055 * adh, 0.32, 0.97))
        vt_new = vt + (v_wall - vt) * grip
        vn_new = wp.min(vn, 0.0) * 0.12
        v = wp.vec3(tx * vt_new + rx * vn_new, ty * vt_new + ry * vn_new, v[2] * 0.72)

    # Heavy soggy wet landing slump in bottom sump (zero rubbery bounce!)
    if p[1] < -0.145 and v[1] < -0.25:
        v = wp.vec3(v[0] * 0.86, v[1] * 0.82, v[2] * 0.86)

    vel[i] = v


# =============================================================================
# GPU DRUM SIMULATOR WRAPPER
# =============================================================================
class WarpDrumSim:
    def __init__(self, garment_defs, seed=7419, device="cuda:0"):
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.R_wall = 0.228
        self.z_min = -0.375
        self.z_max = -0.068
        self.theta_drum = 0.0

        pos_list, face_list, gid_list = [], [], []
        ea_list, eb_list, eL_list, eK_list = [], [], [], []
        self.garments = []
        v_off = 0

        for gi, gd in enumerate(garment_defs):
            kind = gd["kind"]
            if kind == "jeans":
                gv, gf, gest = build_jeans_garment(scale=gd.get("scale", 1.0), rng=self.rng)
            elif kind == "shirt":
                gv, gf, gest = build_shirt_garment(scale=gd.get("scale", 1.0), long_sleeve=gd.get("long_sleeve", True), rng=self.rng)
            else:
                gv, gf = _build_sheet_mesh(*gd["grid"], *gd["size"], self.rng, crumple=gd.get("crumple", 0.016))
                gest = []

            # Random 3D tumble orientation & placement inside lower half of drum
            ang = self.rng.uniform(0, 6.28)
            ca, sa = math.cos(ang), math.sin(ang)
            R_mat = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float32)
            til = self.rng.uniform(-0.6, 0.6)
            ct, st = math.cos(til), math.sin(til)
            R2 = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]], dtype=np.float32)
            gv_w = (gv @ (R_mat @ R2).T).astype(np.float32)

            # Spawn staggered in drum volume so HashGrid settles them into a dense natural pile
            a0 = -math.pi * 0.5 + self.rng.uniform(-1.1, 1.1)
            r0 = self.rng.uniform(0.04, 0.12)
            z0 = gd.get("init_z", self.rng.uniform(-0.27, -0.14))
            gv_w[:, 0] += r0 * math.cos(a0)
            gv_w[:, 1] += r0 * math.sin(a0)
            gv_w[:, 2] += z0
            # Keep strictly inside cylinder at spawn
            rr = np.hypot(gv_w[:, 0], gv_w[:, 1])
            over = rr > (self.R_wall - 0.012)
            if over.any():
                sc = (self.R_wall - 0.012) / rr[over]
                gv_w[over, 0] *= sc
                gv_w[over, 1] *= sc
            gv_w[:, 2] = np.clip(gv_w[:, 2], self.z_min + 0.015, self.z_max - 0.015)

            ea, eb, eL, eK = extract_cloth_constraints(gv, gf, gest, gd.get("k_stretch", 0.88), gd.get("k_bend", 0.24))
            ea_list.append(ea + v_off)
            eb_list.append(eb + v_off)
            eL_list.append(eL)
            eK_list.append(eK)

            pos_list.append(gv_w)
            face_list.append(gf + v_off)
            gid_list.append(np.full(len(gv_w), gi, dtype=np.int32))
            self.garments.append({
                "idx": gi,
                "name": gd["name"],
                "rgb": gd["rgb"],
                "wet": gd.get("wet", 0.55),
                "terry": gd.get("terry", False),
                "thick": gd.get("thick", 0.005),
                "v0": v_off,
                "nv": len(gv_w),
                "faces_local": gf,
            })
            v_off += len(gv_w)

        pos_np = np.vstack(pos_list).astype(np.float32)
        self.N = len(pos_np)
        self.faces_np = np.vstack(face_list).astype(np.int32)
        self.gid_np = np.concatenate(gid_list).astype(np.int32)
        self.ea_np = np.concatenate(ea_list).astype(np.int32)
        self.eb_np = np.concatenate(eb_list).astype(np.int32)
        self.eL_np = np.concatenate(eL_list).astype(np.float32)
        self.eK_np = np.concatenate(eK_list).astype(np.float32)
        self.n_edges = len(self.ea_np)
        self.n_g = len(self.garments)

        # Normalized per-vertex peel coordinate (0..1 across each garment's local span for progressive ceiling unzip!)
        u_peel_np = np.zeros(self.N, dtype=np.float32)
        for g in self.garments:
            sl = slice(g["v0"], g["v0"] + g["nv"])
            p_g = pos_np[sl]
            u_loc = p_g[:, 0] + 0.4 * p_g[:, 2]
            u_peel_np[sl] = (u_loc - u_loc.min()) / max(float(u_loc.max() - u_loc.min()), 1e-5)

        # Allocate persistent Warp GPU buffers on RTX 4090!
        self.pos = wp.array(pos_np, dtype=wp.vec3, device=device)
        self.prev = wp.array(pos_np.copy(), dtype=wp.vec3, device=device)
        self.vel = wp.zeros(self.N, dtype=wp.vec3, device=device)
        self.corr = wp.zeros(self.N, dtype=wp.vec3, device=device)
        self.cnt = wp.zeros(self.N, dtype=int, device=device)
        self.gid = wp.array(self.gid_np, dtype=int, device=device)
        self.u_peel = wp.array(u_peel_np, dtype=float, device=device)
        self.ea = wp.array(self.ea_np, dtype=int, device=device)
        self.eb = wp.array(self.eb_np, dtype=int, device=device)
        self.eL = wp.array(self.eL_np, dtype=float, device=device)
        self.eK = wp.array(self.eK_np, dtype=float, device=device)
        self.adh_g = wp.zeros(self.n_g, dtype=float, device=device)
        self.peel_g = wp.full(self.n_g, -1.0, dtype=float, device=device)
        self.grid = wp.HashGrid(dim_x=32, dim_y=32, dim_z=32, device=device)

    def arrange_spin_ring(self, phase_offset=0.0):
        """Distribute stitched garments evenly around the full 360-deg drum wall for high-speed spin extraction,
        wrapping each garment conformally onto the curved inner stainless wall!"""
        pos_np = self.pos.numpy()
        for gi, g in enumerate(self.garments):
            sl = slice(g["v0"], g["v0"] + g["nv"])
            pts = pos_np[sl]
            pts = pts - pts.mean(axis=0, keepdims=True)
            # Map local (x, y) onto circular arc around ang_c, spanning the visible mid-back & front drum depth (z in [-0.34, -0.10])
            ang_c = phase_offset + (gi / self.n_g) * 2.0 * math.pi
            z_c = -0.155 - (gi % 2) * 0.105
            r_pin = self.R_wall - 0.011 - (gi % 2) * 0.012
            sx = max(float(np.ptp(pts[:, 0])), 0.08)
            sy = max(float(np.ptp(pts[:, 1])), 0.08)
            a = ang_c + (pts[:, 0] / sx) * 1.25
            z = np.clip(z_c + (pts[:, 1] / sy) * 0.18, self.z_min + 0.015, self.z_max - 0.015)
            rp = np.clip(r_pin - pts[:, 2] * 0.35, 0.14, self.R_wall - 0.006)
            out = np.stack([rp * np.cos(a), rp * np.sin(a), z], axis=-1).astype(np.float32)
            pos_np[sl] = out
        self.pos.assign(pos_np)
        self.prev.assign(pos_np)
        self.vel.zero_()

    def step(self, dt_frame, omega, substeps=30, water_y=-0.105, adh=None, peel=None, b_height=0.044):
        dt = dt_frame / substeps
        v_cap = max(8.5, abs(omega) * self.R_wall * 1.45)
        if adh is None:
            adh = [2.2] * self.n_g
        if peel is None:
            peel = [-1.0] * self.n_g
        self.adh_g.assign(np.array(adh, dtype=np.float32))
        self.peel_g.assign(np.array(peel, dtype=np.float32))

        for sub in range(substeps):
            self.theta_drum += omega * dt
            wp.launch(
                k_predict, dim=self.N, device=self.device,
                inputs=[self.pos, self.prev, self.vel, self.gid, self.u_peel, self.adh_g, self.peel_g,
                        dt, self.R_wall, water_y, v_cap],
            )
            # Rebuild HashGrid every 3rd substep for super-fast GPU self-collision & inter-garment volume
            if sub % 3 == 0:
                self.grid.build(self.pos, radius=0.022)
                wp.launch(k_self_collision, dim=self.N, device=self.device,
                          inputs=[self.grid.id, self.pos, self.corr, self.cnt, self.gid, 0.020, 0.010])
                wp.launch(k_apply_corr, dim=self.N, device=self.device,
                          inputs=[self.pos, self.corr, self.cnt, 0.75])

            # 4 Jacobi-relaxed XPBD cloth stretch + bending iterations per substep!
            for _ in range(4):
                wp.launch(k_solve_edges, dim=self.n_edges, device=self.device,
                          inputs=[self.pos, self.corr, self.cnt, self.ea, self.eb, self.eL, self.eK])
                wp.launch(k_apply_corr, dim=self.N, device=self.device,
                          inputs=[self.pos, self.corr, self.cnt, 1.15])
                wp.launch(k_drum_baffles, dim=self.N, device=self.device,
                          inputs=[self.pos, self.R_wall, self.z_min, self.z_max, self.theta_drum, omega, b_height])

            wp.launch(
                k_update_vel, dim=self.N, device=self.device,
                inputs=[self.pos, self.prev, self.vel, self.gid, self.u_peel, self.adh_g, self.peel_g,
                        dt, self.R_wall, omega],
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--frames", type=int, default=360)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    sd = Path(args.scene).resolve()
    n_frames = args.frames
    fps = args.fps
    dt_f = 1.0 / fps
    # Maintain ~420 Hz internal physics regardless of output fps (14 substeps @ 30 fps, 30 @ 12 fps)
    sub_tumb = max(12, int(round(390.0 / fps)))
    sub_spin = max(14, int(round(420.0 / fps)))

    # =========================================================================
    # 2 DISTINCT REALISTIC 3D STITCHED GARMENT LOADS (W2 DARKS vs W3 WHITES)
    # =========================================================================
    w2_defs = [
        {"name": "denim_jeans",  "kind": "jeans", "scale": 1.16, "rgb": (0.095, 0.16, 0.31), "wet": 0.56, "terry": False, "thick": 0.007, "k_stretch": 0.92, "k_bend": 0.30, "init_z": -0.18},
        {"name": "charcoal_hd",  "kind": "shirt", "scale": 1.14, "long_sleeve": True, "rgb": (0.17, 0.17, 0.18), "wet": 0.55, "terry": True,  "thick": 0.008, "k_stretch": 0.88, "k_bend": 0.25, "init_z": -0.22},
        {"name": "burgundy_fl",  "kind": "shirt", "scale": 1.10, "long_sleeve": True, "rgb": (0.40, 0.11, 0.12), "wet": 0.52, "terry": False, "thick": 0.005, "k_stretch": 0.88, "k_bend": 0.17, "init_z": -0.15},
        {"name": "heather_sw",   "kind": "shirt", "scale": 1.08, "long_sleeve": True, "rgb": (0.46, 0.45, 0.43), "wet": 0.50, "terry": True,  "thick": 0.006, "k_stretch": 0.86, "k_bend": 0.18, "init_z": -0.19},
        {"name": "olive_pants",  "kind": "jeans", "scale": 1.10, "rgb": (0.24, 0.27, 0.16), "wet": 0.54, "terry": False, "thick": 0.006, "k_stretch": 0.90, "k_bend": 0.24, "init_z": -0.26},
        {"name": "rust_towel",   "kind": "sheet", "grid": (24, 15), "size": (0.33, 0.22), "rgb": (0.44, 0.22, 0.13), "wet": 0.52, "terry": True, "thick": 0.008, "k_stretch": 0.88, "k_bend": 0.22, "init_z": -0.21},
        {"name": "chambray_sh",  "kind": "shirt", "scale": 1.06, "long_sleeve": True, "rgb": (0.22, 0.30, 0.42), "wet": 0.52, "terry": False, "thick": 0.005, "k_stretch": 0.88, "k_bend": 0.17, "init_z": -0.24},
        {"name": "dark_towel",   "kind": "sheet", "grid": (22, 14), "size": (0.30, 0.20), "rgb": (0.20, 0.21, 0.23), "wet": 0.55, "terry": True, "thick": 0.008, "k_stretch": 0.88, "k_bend": 0.24, "init_z": -0.16},
    ]
    w3_defs = [
        {"name": "cream_towel1", "kind": "sheet", "grid": (26, 16), "size": (0.34, 0.23), "rgb": (0.82, 0.78, 0.70), "wet": 0.48, "terry": True,  "thick": 0.008, "k_stretch": 0.88, "k_bend": 0.26, "init_z": -0.18},
        {"name": "sky_shirt",    "kind": "shirt", "scale": 1.08, "long_sleeve": True, "rgb": (0.36, 0.56, 0.76), "wet": 0.50, "terry": False, "thick": 0.005, "k_stretch": 0.88, "k_bend": 0.16, "init_z": -0.20},
        {"name": "white_sheet",  "kind": "sheet", "grid": (28, 18), "size": (0.36, 0.24), "rgb": (0.88, 0.86, 0.82), "wet": 0.46, "terry": False, "thick": 0.005, "k_stretch": 0.86, "k_bend": 0.14, "init_z": -0.24},
        {"name": "oatmeal_twl",  "kind": "sheet", "grid": (24, 15), "size": (0.32, 0.21), "rgb": (0.66, 0.58, 0.46), "wet": 0.50, "terry": True,  "thick": 0.008, "k_stretch": 0.88, "k_bend": 0.24, "init_z": -0.16},
        {"name": "white_towel2", "kind": "sheet", "grid": (24, 15), "size": (0.32, 0.22), "rgb": (0.80, 0.77, 0.72), "wet": 0.48, "terry": True,  "thick": 0.008, "k_stretch": 0.88, "k_bend": 0.25, "init_z": -0.26},
        {"name": "lt_grey_tee",  "kind": "shirt", "scale": 1.04, "long_sleeve": True, "rgb": (0.48, 0.52, 0.58), "wet": 0.50, "terry": False, "thick": 0.005, "k_stretch": 0.86, "k_bend": 0.15, "init_z": -0.19},
    ]

    sim2 = WarpDrumSim(w2_defs, seed=7419, device=args.device)
    sim3 = WarpDrumSim(w3_defs, seed=8213, device=args.device)
    print(f"[warp] W2: {sim2.N} verts, {len(sim2.faces_np)} tris, {sim2.n_edges} constraints", flush=True)
    print(f"[warp] W3: {sim3.N} verts, {len(sim3.faces_np)} tris, {sim3.n_edges} constraints", flush=True)

    # Pre-settle both machines under gravity into natural heavy wet piles at bottom (~3.5 s real time)!
    for _ in range(int(round(3.5 * fps))):
        sim2.step(dt_f, 0.0, substeps=max(8, sub_tumb // 2), water_y=-0.105, adh=[0.4] * sim2.n_g)
        sim3.step(dt_f, 0.0, substeps=max(8, sub_tumb // 2), water_y=-0.105, adh=[0.4] * sim3.n_g)

    def tumble_omega(t_s, dir_sign, peak):
        if t_s < 1.0:
            return dir_sign * peak * (0.5 - 0.5 * math.cos(math.pi * t_s / 1.0))
        if t_s < 8.333:
            return dir_sign * peak * (1.0 + 0.05 * math.sin(t_s * 4.2))
        if t_s < 9.333:
            return dir_sign * peak * (0.5 + 0.5 * math.cos(math.pi * (t_s - 8.333) / 1.0))
        if t_s < 9.833:
            u = (t_s - 9.333) / 0.5
            return -dir_sign * 0.30 * math.sin(math.pi * u) * (1.0 - 0.5 * u)
        return 0.0

    # --- Track 0 (W2 tumble) & Track 1 (W3 tumble) ---
    w2_pos = np.zeros((n_frames, sim2.N, 3), dtype=np.float32)
    w2_th = np.zeros(n_frames, dtype=np.float32)
    w3_tumb_pos = np.zeros((n_frames, sim3.N, 3), dtype=np.float32)
    w3_tumb_th = np.zeros(n_frames, dtype=np.float32)

    for f in range(n_frames):
        t_s = f * dt_f
        om2 = tumble_omega(t_s, +1.0, 4.30)
        om3 = tumble_omega(t_s, -1.0, 4.55)
        adh2 = [2.8 if t_s < 9.5 else (1.5 if t_s < 10.0 else 0.15)] * sim2.n_g
        adh3 = [2.8 if t_s < 9.5 else (1.5 if t_s < 10.1 else 0.15)] * sim3.n_g
        if f > 0:
            sim2.step(dt_f, om2, substeps=sub_tumb, water_y=-0.105, adh=adh2, b_height=0.052)
            sim3.step(dt_f, om3, substeps=sub_tumb, water_y=-0.105, adh=adh3, b_height=0.046)
        w2_pos[f] = sim2.pos.numpy()
        w2_th[f] = sim2.theta_drum
        w3_tumb_pos[f] = sim3.pos.numpy()
        w3_tumb_th[f] = sim3.theta_drum
    wp.synchronize()
    print(f"[warp] Track 0 & 1 ({n_frames}f @ {fps:.0f}fps) simulated in {time.time() - t0:.2f}s!", flush=True)

    # --- Track 2 (W3 spin extraction -> FULL STOP -> VISIBLE TOP-CEILING PEEL & GRAVITY DROP!) ---
    # Exact timing in seconds (12.0 s total):
    #   0.000..2.000 s (f   0.. 59 @ 30fps): spin ramp-up (7.5 -> OMEGA_PEAK)
    #   2.000..4.667 s (f  60..139 @ 30fps): peak spin loop (EXACT 9.0 turns over 2.6667 s -> seamless loop!)
    #   4.667..7.167 s (f 140..214 @ 30fps): smooth regenerative brake to 0.00 RPM at t=7.167 s (f=215)!
    #   7.167..7.583 s (f 215..227 @ 30fps): tiny damped settle rock -> 100% MOTIONLESS from t=7.583 s onward!
    #   7.583..12.00 s (f 228..359 @ 30fps): delayed ceiling suction peel & 9.81 m/s^2 gravity drops!
    t_ramp = 2.0
    t_loop_dur = 8.0 / 3.0  # 2.66667 s (exact 80 frames @ 30 fps, exact 64 frames @ 24 fps, exact 32 frames @ 12 fps)
    t_loop_end = t_ramp + t_loop_dur  # 4.66667 s
    t_brake_end = t_loop_end + 2.5    # 7.16667 s -> FULL STOP!
    t_rock_end = t_brake_end + 0.4167 # 7.58333 s -> DEAD STILL!
    f_stop = int(round(t_brake_end * fps))
    OMEGA_PEAK = (9.0 * 2.0 * math.pi) / t_loop_dur  # 21.20575 rad/s

    def run_spin_sim(phase_off, record=True):
        sim3.theta_drum = 0.0
        sim3.arrange_spin_ring(phase_offset=phase_off)
        for _ in range(int(round(1.5 * fps))):
            sim3.step(dt_f, 7.5, substeps=sub_spin, water_y=-0.30, adh=[26.0] * sim3.n_g, b_height=0.018)
        pos_rec = np.zeros((n_frames, sim3.N, 3), dtype=np.float32) if record else None
        th_rec = np.zeros(n_frames, dtype=np.float32) if record else None
        peel_start_t = None
        stop_info = None
        for f in range(n_frames):
            t_s = f * dt_f
            if t_s < t_ramp:
                om = 7.5 + (OMEGA_PEAK - 7.5) * (0.5 - 0.5 * math.cos(math.pi * t_s / t_ramp))
            elif t_s < t_loop_end:
                om = OMEGA_PEAK
            elif t_s < t_brake_end:
                u = (t_s - t_loop_end) / (t_brake_end - t_loop_end)
                om = OMEGA_PEAK * ((1.0 - u) ** 1.65)
            elif t_s < t_rock_end:
                u = (t_s - t_brake_end) / (t_rock_end - t_brake_end)
                om = -0.35 * math.sin(math.pi * u) * (1.0 - 0.5 * u)
            else:
                om = 0.0

            if f == f_stop:
                p_now = sim3.pos.numpy()
                stats = []
                for g in sim3.garments:
                    pg = p_now[g["v0"]:g["v0"] + g["nv"]]
                    stats.append((float(pg[:, 1].mean()), float(pg[:, 0].mean()), float(pg[:, 2].mean()), g["idx"], g["name"]))
                stats.sort(reverse=True)
                stop_info = stats
                peel_start_t = [8.2] * sim3.n_g
                stagger_s = [7.83, 8.66, 9.50, 10.16, 10.58, 10.92]
                for rk, (_, _, _, gi, _) in enumerate(stats):
                    peel_start_t[gi] = stagger_s[rk]
                if not record:
                    return stop_info

            if t_s < t_brake_end:
                adh, peel = [26.0] * sim3.n_g, [-1.0] * sim3.n_g
            elif t_s < t_rock_end:
                adh, peel = [24.0] * sim3.n_g, [-1.0] * sim3.n_g
            else:
                adh, peel = [], []
                for gi in range(sim3.n_g):
                    pt = peel_start_t[gi]
                    if t_s < pt - 0.33:
                        adh.append(22.0); peel.append(-0.25)
                    elif t_s < pt:
                        u_s = (t_s - (pt - 0.33)) / 0.33
                        adh.append(22.0 - 10.5 * u_s); peel.append(-0.25 + 0.25 * u_s)
                    else:
                        u_p = min(1.0, (t_s - pt) / 0.42)
                        adh.append(max(0.0, 9.0 * (1.0 - u_p))); peel.append(u_p * 1.35)

            sim3.step(dt_f, om, substeps=sub_spin, water_y=-0.30, adh=adh, peel=peel, b_height=0.018 if t_s < t_brake_end else 0.002)
            if record:
                pos_rec[f] = sim3.pos.numpy()
                th_rec[f] = sim3.theta_drum
        return pos_rec, th_rec, stop_info, peel_start_t

    best_ph, best_score = 0.0, -1e9
    for k in range(6):
        ph = k * (2.0 * math.pi / 6.0)
        st = run_spin_sim(ph, record=False)
        sc_v = 0.0
        for y_m, x_m, z_m, gi, nm in st[:2]:
            if y_m > 0.08:
                sc_v += y_m * 4.0 - max(0.0, x_m - 0.03) * 6.0 + (z_m + 0.25) * 3.0
                if nm in ("sky_shirt", "cream_towel1", "white_sheet"):
                    sc_v += 0.35
        print(f"  [phase search] ph={ph:.2f} score={sc_v:.3f} top2={[(nm, round(y,3), round(x,3)) for y,x,z,gi,nm in st[:2]]}", flush=True)
        if sc_v > best_score:
            best_score, best_ph = sc_v, ph

    print(f"[warp] Recording final Track 2 ({n_frames}f @ {fps:.0f}fps) with optimal phase_offset={best_ph:.3f}...", flush=True)
    w3_spin_pos, w3_spin_th, stop_info, peel_start_t = run_spin_sim(best_ph, record=True)
    wp.synchronize()
    print(f"[warp] AT STOP f={f_stop}:", [(nm, f"y={y:+.3f}", f"x={x:+.3f}", f"peel@{peel_start_t[gi]:.2f}s") for y, x, z, gi, nm in stop_info], flush=True)
    for t_chk in (2.67, 5.67, 7.17, 7.67, 8.17, 8.83, 9.50, 10.17, 11.33):
        fc = min(n_frames - 1, int(round(t_chk * fps)))
        ys = [round(float(w3_spin_pos[fc, g["v0"]:g["v0"]+g["nv"], 1].mean()), 3) for g in sim3.garments]
        print(f"  [Track 2] t={t_chk:5.2f}s (f={fc:3d}) y_max={w3_spin_pos[fc,:,1].max():+.3f} ys={ys}", flush=True)

    out_npz = sd / "proxy/washers_warp_cache.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        fps=np.float32(fps),
        frames=np.int32(n_frames),
        w2_pos=w2_pos.astype(np.float16),
        w2_th=w2_th,
        w2_faces=sim2.faces_np,
        w2_gid=sim2.gid_np,
        w3_tumb_pos=w3_tumb_pos.astype(np.float16),
        w3_tumb_th=w3_tumb_th,
        w3_spin_pos=w3_spin_pos.astype(np.float16),
        w3_spin_th=w3_spin_th,
        w3_faces=sim3.faces_np,
        w3_gid=sim3.gid_np,
    )
    meta = {
        "frames": n_frames,
        "fps": fps,
        "w2_garments": [{k: v for k, v in g.items() if k != "faces_local"} for g in sim2.garments],
        "w3_garments": [{k: v for k, v in g.items() if k != "faces_local"} for g in sim3.garments],
        "peel_start_t": peel_start_t,
    }
    (sd / "proxy/washers_warp_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[warp] DONE in {time.time() - t0:.2f}s! Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
