#!/usr/bin/env python3
"""Botany V2 Whole-Frond Cohesive 3D Sculpted Builder (Mechanism A v7 & Mechanism B v8).

Renders in Blender 5.2 headless on GPU worker:
  blender/run -b --factory-startup -P scenes/03-forest-house/botany_v2/frond_v7_builder.py -- <out_dir> [config.json]

Key Breakthroughs (zero mushy salad overlap, zero wire-like impaling stems, zero flat paper cards!):
  - Uses 12 COMPLETELY UNIQUE COHESIVE WHOLE-FROND 4K 9-map PBR sheets (zero repeated fronds across the crown!)
  - Dense contoured 44x76 sculpted 3D frond mesh per frond with:
      * True 3D Wang (2008) RMF grooved stipe & lower rachis clad in 3D bicolored lanceolate ramenta scales
      * Gentle upward V-dihedral, independent pinna-wave 3D undulation, lateral wing droop, tip curl,
        and direct 3D vertex displacement sampled from height_adaxial.png (survives 2cm edge-on macro!)
      * Continuous 3D world-space biological patina (chlorophyll/olive/autumn flecks + dampness variation)
  - Real UK Epping Forest HDRI (`epping_forest_01_2k.exr`) + real displaced 2K CC0 Scottish woodland
    floor (`leaves_forest_ground` + `forest_leaves_03` + `mossy_rock`) + gnarled mossy weathered boulders
    (ZERO straight cylinder logs, ZERO smooth rhizome spheres, ZERO synthetic almond polygons!)
  - Exports 5 crisp unobstructed diagnostic renders + WebGPU BOT4 mesh WITH REAL UVs!
"""
import json
import math
import struct
import sys
import time
from pathlib import Path

import bpy
import mathutils
import numpy as np
from PIL import Image as PILImage

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = Path(argv[0]).resolve() if len(argv) >= 1 else Path("scenes/03-forest-house/botany_v2/runs/gen10_whole_frond").resolve()
CFG_PATH = Path(argv[1]).resolve() if len(argv) >= 2 else None

ROOT = Path(__file__).resolve().parents[3]
BOT_V2 = ROOT / "scenes/03-forest-house/botany_v2"

CFG = {
    "seed": 42,
    "atlas_dir": "scenes/03-forest-house/botany_v2/atlas_v7_whole_frond_proc",
    "n_live_fronds": 10,
    "n_dead_fronds": 2,
    "n_croziers": 1,
    "companion_crowns": 1,
    "frond_len_mean": 0.68,
    "frond_width_ratio": 0.56,
    "grid_u": 41,
    "grid_v": 72,
    "wing_dihedral": 0.08,
    "wing_droop": 0.12,
    "pinna_wave_amp": 0.012,
    "vertex_quilt_disp": 0.0022,
    "normal_strength_top": 0.85,
    "normal_strength_bot": 0.90,
    "adaxial_roughness_add": 0.14,
    "albedo_lift": 1.18,
    "world_patina_strength": 0.34,
    "wetness": 0.18,
    "translucency_strength": 0.54,
    "ramenta_count_per_frond": 120,
    "floor_value_mult": 0.62,
    "hdri_path": "scenes/03-forest-house/botany_v2/habitat_cc0/epping_forest_01_2k.exr",
    "hdri_strength": 1.40,
    "hdri_rot_z": 1.15,
    "sun_energy": 1.55,
    "samples": 64,
    "res_x": 1024,
    "res_y": 1024,
}
if CFG_PATH and CFG_PATH.exists():
    CFG.update(json.loads(CFG_PATH.read_text()))

OUT_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(int(CFG["seed"]))
ATLAS_DIR = Path(CFG["atlas_dir"])
if not ATLAS_DIR.is_absolute():
    ATLAS_DIR = ROOT / ATLAS_DIR
ATLAS_META = json.loads((ATLAS_DIR / "atlas_meta.json").read_text())

HEIGHT_ATLAS = None
_hp = ATLAS_DIR / "height_adaxial.png"
if _hp.exists() and float(CFG.get("vertex_quilt_disp", 0.0)) > 0.0:
    HEIGHT_ATLAS = np.asarray(PILImage.open(_hp).convert("L"), dtype=np.float32) / 255.0


def compute_rmf(pts: np.ndarray, init_up: np.ndarray | None = None):
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    T = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        t = (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == n - 1 else (pts[i + 1] - pts[i - 1]))
        T[i] = t / max(np.linalg.norm(t), 1e-12)
    R = np.zeros((n, 3), dtype=np.float64)
    S = np.zeros((n, 3), dtype=np.float64)
    ref = np.array([0.0, 0.0, 1.0]) if init_up is None else np.asarray(init_up, dtype=np.float64)
    if abs(np.dot(ref, T[0])) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    r0 = ref - np.dot(ref, T[0]) * T[0]
    R[0] = r0 / max(np.linalg.norm(r0), 1e-12)
    S[0] = np.cross(T[0], R[0])
    for i in range(n - 1):
        v1 = pts[i + 1] - pts[i]
        c1 = float(np.dot(v1, v1))
        if c1 < 1e-14:
            R[i + 1], S[i + 1] = R[i], S[i]
            continue
        rL = R[i] - (2.0 / c1) * np.dot(v1, R[i]) * v1
        tL = T[i] - (2.0 / c1) * np.dot(v1, T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = float(np.dot(v2, v2))
        r_next = rL if c2 < 1e-14 else (rL - (2.0 / c2) * np.dot(v2, rL) * v2)
        r_next = r_next - np.dot(r_next, T[i + 1]) * T[i + 1]
        R[i + 1] = r_next / max(np.linalg.norm(r_next), 1e-12)
        S[i + 1] = np.cross(T[i + 1], R[i + 1])
    return T, R, S


class MeshBuilder:
    def __init__(self, name: str):
        self.name = name
        self.verts, self.faces, self.uvs, self.cols = [], [], [], []

    def add_chunk(self, verts, faces, uvs, cols):
        base = len(self.verts)
        self.verts.extend((float(v[0]), float(v[1]), float(v[2])) for v in verts)
        self.uvs.extend((float(u[0]), float(u[1])) for u in uvs)
        self.cols.extend((float(c[0]), float(c[1]), float(c[2]), float(c[3])) for c in cols)
        for f in faces:
            self.faces.append(tuple(base + int(i) for i in f))

    def to_blender_obj(self, material):
        mesh = bpy.data.meshes.new(self.name)
        mesh.from_pydata(self.verts, [], self.faces)
        mesh.update()
        uv_layer = mesh.uv_layers.new(name="UVMap")
        uv_data = uv_layer.data
        uvs_arr = self.uvs
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                uv_data[li].uv = uvs_arr[mesh.loops[li].vertex_index]
        col_attr = mesh.color_attributes.new(name="TintAge", type="FLOAT_COLOR", domain="POINT")
        col_attr.data.foreach_set("color", np.asarray(self.cols, dtype=np.float32).reshape(-1))
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        obj = bpy.data.objects.new(self.name, mesh)
        bpy.context.collection.objects.link(obj)
        if material is not None:
            obj.data.materials.append(material)
        return obj


def add_grooved_rmf_tube(mb: MeshBuilder, pts: np.ndarray, radii: np.ndarray, col_base, col_tip, sides: int = 8, groove_depth: float = 0.24):
    pts = np.asarray(pts, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    n = len(pts)
    T, R, S = compute_rmf(pts)
    verts, uvs, cols, faces = [], [], [], []
    angs = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    for i in range(n):
        v_coord = i / max(n - 1, 1)
        r = float(radii[i])
        c = tuple(col_base[k] * (1.0 - v_coord) + col_tip[k] * v_coord for k in range(3)) + (v_coord,)
        for k, a in enumerate(angs):
            groove = 1.0 - groove_depth * math.exp(-((math.sin(a * 0.5) / 0.28) ** 2))
            pos = pts[i] + R[i] * (r * 0.92 * groove * math.cos(a)) + S[i] * (r * 1.08 * math.sin(a))
            verts.append(pos)
            uvs.append((k / sides, v_coord * 6.0))
            cols.append(c)
    for i in range(n - 1):
        for k in range(sides):
            a0, a1 = i * sides + k, i * sides + (k + 1) % sides
            b0, b1 = (i + 1) * sides + k, (i + 1) * sides + (k + 1) % sides
            faces.append((a0, a1, b1, b0))
    b_idx = len(verts)
    verts.append(pts[0] - T[0] * radii[0] * 0.4)
    uvs.append((0.5, 0.0)); cols.append(col_base + (0.0,))
    for k in range(sides):
        faces.append((b_idx, (k + 1) % sides, k))
    t_idx = len(verts)
    verts.append(pts[-1] + T[-1] * max(radii[-1] * 1.2, 0.0004))
    uvs.append((0.5, 6.0)); cols.append(col_tip + (1.0,))
    lr = (n - 1) * sides
    for k in range(sides):
        faces.append((t_idx, lr + k, lr + (k + 1) % sides))
    mb.add_chunk(verts, faces, uvs, cols)


def add_ramenta_scale(mb: MeshBuilder, origin, tangent, normal, length, width, curl, rng_local):
    t = tangent / max(np.linalg.norm(tangent), 1e-9)
    n = normal - np.dot(normal, t) * t
    n /= max(np.linalg.norm(n), 1e-9)
    b = np.cross(t, n)
    lift = math.radians(rng_local.uniform(8.0, 34.0))
    yaw = rng_local.uniform(-0.75, 0.75)
    axis = math.cos(lift) * t + math.sin(lift) * (math.cos(yaw) * n + math.sin(yaw) * b)
    axis /= max(np.linalg.norm(axis), 1e-9)
    side = np.cross(axis, n)
    side = b if np.linalg.norm(side) < 1e-6 else side / np.linalg.norm(side)
    up = np.cross(side, axis)
    K = 6
    verts, uvs, cols, faces = [], [], [], []
    c_center = (0.042, 0.022, 0.013, 1.0)
    c_rim = (0.46, 0.36, 0.23, 1.0)
    twist = rng_local.uniform(-0.8, 0.8)
    ph = rng_local.uniform(0.0, 6.28)
    for i in range(K):
        s = i / (K - 1)
        w = width * math.sin(math.pi * min(0.99, 0.22 + 0.78 * s)) * ((1.0 - s) ** 0.65 + 0.02)
        bend = curl * length * (s ** 1.75) + 0.06 * length * math.sin(4.5 * s + ph) * s
        pos_c = origin + axis * (s * length) + up * bend
        tw = twist * s
        sd = side * math.cos(tw) + up * math.sin(tw)
        up_l = -side * math.sin(tw) + up * math.cos(tw)
        verts.extend([pos_c - sd * w * 0.5, pos_c, pos_c + sd * w * 0.5])
        uvs.extend([(0.0, s), (0.5, s), (1.0, s)])
        c_mid = tuple(c_center[k] * (1.0 - 0.32 * s) + c_rim[k] * (0.32 * s) for k in range(3)) + (s,)
        cols.extend([c_rim, c_mid, c_rim])
    for i in range(K - 1):
        r0, r1 = 3 * i, 3 * (i + 1)
        faces.extend([(r0, r0 + 1, r1 + 1, r1), (r0 + 1, r0 + 2, r1 + 2, r1 + 1)])
    mb.add_chunk(verts, faces, uvs, cols)


def build_sculpted_whole_frond(
    leaf_mb: MeshBuilder,
    stem_mb: MeshBuilder,
    ram_mb: MeshBuilder,
    base: np.ndarray,
    az: float,
    L: float,
    elev0: float,
    arch: float,
    tier: float,
    is_dead: bool,
    arch_meta: dict,
    photo_lean: np.ndarray,
    rng_local: np.random.Generator,
    is_hero_crown: bool = True,
):
    """Build ONE sculpted 3D articulated whole frond: true 3D RMF stipe + dense 41x72 sculpted 3D blade."""
    nu = int(CFG["grid_u"])
    nv = int(CFG["grid_v"])
    u0, v0, u1, v1 = arch_meta["uv_rect"]
    wl_arr = np.asarray(arch_meta["width_left"], dtype=np.float64)
    wr_arr = np.asarray(arch_meta["width_right"], dtype=np.float64)
    st_grid = np.linspace(0.0, 1.0, len(wl_arr))

    # Build smooth 3D curved spine (stipe + rachis) with organic lateral S-bend & phototropic lean!
    n_sp = nv
    seg = L / (n_sp - 1)
    rach = [base.copy()]
    lat_wig = rng_local.uniform(-0.22, 0.22)
    wig_freq = rng_local.uniform(0.85, 1.35)
    for i in range(1, n_sp):
        s = i / (n_sp - 1)
        el = elev0 - arch * (s ** 1.36)
        az_s = az + lat_wig * math.sin(math.pi * wig_freq * s) * 0.42
        d = np.array([math.cos(el) * math.cos(az_s), math.cos(el) * math.sin(az_s), math.sin(el)]) + photo_lean * (s * 0.30)
        d /= max(np.linalg.norm(d), 1e-9)
        nxt = rach[-1] + d * seg
        if nxt[2] < 0.018:
            nxt[2] = 0.018 + 0.008 * math.sin(s * 6.0)
        rach.append(nxt)
    rach = np.asarray(rach)
    s_rach = np.linspace(0.0, 1.0, n_sp)
    T_r, R_r, S_r = compute_rmf(rach)
    if np.dot(R_r[n_sp // 2], np.array([0.0, 0.0, 1.0])) < 0:
        R_r = -R_r
        S_r = -S_r

    # 1. TRUE 3D RMF Stipe ONLY along the bare lower stipe (s=0..0.21 where the blade begins!)
    # Above s=0.21, the sculpted 3D frond mesh carries the seamless integrated rachis -> ZERO cylinder z-clipping!
    stipe_n = max(4, int(n_sp * 0.21))
    st_c0 = (0.095, 0.048, 0.020) if is_dead else (0.088, 0.130, 0.038)
    st_c1 = (0.145, 0.075, 0.030) if is_dead else (0.115, 0.185, 0.048)
    s_st = np.linspace(0.0, 1.0, stipe_n)
    rach_r = (0.0022 * (L / 0.68)) * (1.0 - 0.55 * s_st)
    rach_under = rach[:stipe_n].copy()
    for i in range(stipe_n):
        tuck = float(np.clip((s_st[i] - 0.55) / 0.45, 0.0, 1.0))
        rach_under[i] = rach[i] - R_r[i] * (rach_r[i] * 1.45 * tuck)
    add_grooved_rmf_tube(stem_mb, rach_under, rach_r, st_c0, st_c1, sides=8, groove_depth=0.25)

    # Dense 3D bicolored ramenta scales along the bare stipe & crown base!
    n_ram = int(CFG["ramenta_count_per_frond"] * (0.45 if is_dead else (1.0 if is_hero_crown else 0.35)))
    for _ in range(n_ram):
        u_s = float(rng_local.beta(1.05, 2.2)) * 0.92
        idx = min(stipe_n - 2, max(1, int(u_s * (stipe_n - 1))))
        ang = rng_local.uniform(0.0, 2.0 * math.pi)
        nrm = R_r[idx] * math.cos(ang) + S_r[idx] * math.sin(ang)
        sc_len = rng_local.uniform(0.008, 0.017) * (1.0 - 0.45 * u_s)
        add_ramenta_scale(
            ram_mb, rach_under[idx] + nrm * rach_r[idx] * 0.85, T_r[idx], nrm,
            length=sc_len, width=sc_len * rng_local.uniform(0.24, 0.38),
            curl=rng_local.uniform(-0.35, 0.45), rng_local=rng_local,
        )

    # 2. SCULPTED 3D PINNA-ARTICULATED BLADE MESH (starts smoothly at s=0.14 -> s=1.00!)
    # Tile v=0 corresponds to y_base (stipe), blade starts at v=0.12 -> v=0.98!
    blade_start_s = 0.14
    blade_len = L * (1.0 - blade_start_s)
    blade_w = blade_len * float(CFG["frond_width_ratio"]) * rng_local.uniform(0.92, 1.08)

    # Per-frond unique 3D biological articulation parameters
    twist_tot = rng_local.uniform(-0.22, 0.22)
    dihed = float(CFG["wing_dihedral"]) * rng_local.uniform(0.75, 1.35)
    wdroop = float(CFG["wing_droop"]) * rng_local.uniform(0.75, 1.35) * (1.0 + 0.5 * tier)
    p_wave_amp = float(CFG["pinna_wave_amp"]) * rng_local.uniform(0.7, 1.4)
    p_wave_freq = float(arch_meta.get("pinna_pairs", 13))
    p_ph_l = rng_local.uniform(0.0, 2.0 * math.pi)
    p_ph_r = rng_local.uniform(0.0, 2.0 * math.pi)
    asym_l = rng_local.uniform(0.92, 1.08)
    asym_r = rng_local.uniform(0.92, 1.08)

    if is_dead:
        frond_tint = (rng_local.uniform(0.88, 1.10), rng_local.uniform(0.84, 1.05), rng_local.uniform(0.78, 1.00))
    else:
        hs = rng_local.uniform(-0.08, 0.08) + 0.05 * tier
        frond_tint = (
            float(np.clip(1.0 + hs, 0.84, 1.18)),
            float(np.clip(1.02 - 0.04 * tier + rng_local.uniform(-0.05, 0.06), 0.86, 1.16)),
            float(np.clip(0.96 - 0.03 * tier + rng_local.uniform(-0.05, 0.05), 0.82, 1.12)),
        )

    vs_tile = np.linspace(0.08, 0.985, nv)
    us_norm = np.linspace(-1.0, 1.0, nu)
    verts, uvs, cols, faces = [], [], [], []
    age_v = 0.95 if is_dead else float(np.clip(0.15 + 0.55 * tier, 0.08, 0.82))

    for iv, v_loc in enumerate(vs_tile):
        s_frac = (v_loc - 0.08) / 0.905  # 0 at blade base -> 1 at blade apex
        s_sp = blade_start_s + s_frac * (1.0 - blade_start_s)
        fidx = s_sp * (n_sp - 1)
        i0 = min(n_sp - 2, int(fidx))
        fr = fidx - i0
        sp_pos = rach[i0] * (1.0 - fr) + rach[i0 + 1] * fr
        r_v = R_r[i0] * (1.0 - fr) + R_r[i0 + 1] * fr
        s_v = S_r[i0] * (1.0 - fr) + S_r[i0 + 1] * fr
        t_v = T_r[i0] * (1.0 - fr) + T_r[i0 + 1] * fr
        r_v /= max(np.linalg.norm(r_v), 1e-9)
        s_v /= max(np.linalg.norm(s_v), 1e-9)
        t_v /= max(np.linalg.norm(t_v), 1e-9)

        tw = twist_tot * (s_frac ** 1.15)
        sd_loc = s_v * math.cos(tw) + r_v * math.sin(tw)
        up_loc = -s_v * math.sin(tw) + r_v * math.cos(tw)

        xl = float(np.interp(v_loc, st_grid, wl_arr))
        xr = float(np.interp(v_loc, st_grid, wr_arr))
        if xr - xl < 0.04:
            mid = 0.5 * (xl + xr)
            xl, xr = max(0.0, mid - 0.02), min(1.0, mid + 0.02)

        for iu, u_n in enumerate(us_norm):
            u_tile = 0.5 * (xl + xr) + 0.5 * u_n * (xr - xl)
            asym = asym_l if u_tile < 0.5 else asym_r
            x_phys = (u_tile - 0.5) * blade_w * asym
            r_lat = abs(u_tile - 0.5) * 2.0  # 0 on rachis -> 1 at pinna tip

            # Gentle upward V-dihedral near rachis + natural wing gravity arch + independent pinna 3D wave!
            z_dihed = dihed * blade_w * 0.25 * r_lat
            z_droop = -wdroop * blade_w * 0.45 * (r_lat ** 2.0)
            ph = p_ph_l if u_tile < 0.5 else p_ph_r
            z_wave = p_wave_amp * (r_lat ** 1.25) * math.sin(2.0 * math.pi * p_wave_freq * s_frac + ph)
            # Subtle forward falcate sweep of pinna tips in 3D!
            fwd_sweep = 0.028 * blade_w * (r_lat ** 1.7)

            u_atlas = u0 + u_tile * (u1 - u0)
            v_atlas = v0 + v_loc * (v1 - v0)

            z_quilt = 0.0
            if HEIGHT_ATLAS is not None:
                H_img, W_img = HEIGHT_ATLAS.shape
                px_u = int(np.clip(u_atlas * (W_img - 1), 0, W_img - 1))
                px_v = int(np.clip((1.0 - v_atlas) * (H_img - 1), 0, H_img - 1))
                z_quilt = (float(HEIGHT_ATLAS[px_v, px_u]) - 0.45) * float(CFG.get("vertex_quilt_disp", 0.0022))

            pos = sp_pos + sd_loc * x_phys + t_v * fwd_sweep + up_loc * (z_dihed + z_droop + z_wave + z_quilt)
            ao = 0.88 + 0.12 * min(1.0, s_frac * 2.0 + r_lat * 0.5)
            verts.append(pos)
            uvs.append((u_atlas, v_atlas))
            cols.append((frond_tint[0] * ao, frond_tint[1] * ao, frond_tint[2] * ao, age_v))

    # Explicit front-facing adaxial normal verification!
    flip_w = False
    p00, p10, p01 = np.asarray(verts[0]), np.asarray(verts[1]), np.asarray(verts[nu])
    if float(np.dot(np.cross(p10 - p00, p01 - p00), R_r[n_sp // 3])) < 0.0:
        flip_w = True
    for iv in range(nv - 1):
        for iu in range(nu - 1):
            a = iv * nu + iu
            b = a + 1
            c = (iv + 1) * nu + iu + 1
            d = (iv + 1) * nu + iu
            faces.append((a, d, c, b) if flip_w else (a, b, c, d))

    leaf_mb.add_chunk(verts, faces, uvs, cols)
    # Return prime unobstructed mid-blade point for macro cameras!
    mid_idx = int(n_sp * 0.54)
    return {
        "center": rach[mid_idx] + S_r[mid_idx] * (blade_w * 0.14),
        "up": R_r[mid_idx].copy(),
        "tangent": S_r[mid_idx].copy(),
        "frond_dir": T_r[mid_idx].copy(),
        "height": float(rach[mid_idx][2]),
    }


def build_crozier(stem_mb, ram_mb, base, azim, height, rng_local):
    n = 36
    pts, radii = [], []
    dx, dy = math.cos(azim), math.sin(azim)
    for i in range(n):
        s = i / (n - 1)
        if s < 0.55:
            t = s / 0.55
            p = base + np.array([dx * 0.015 * t, dy * 0.015 * t, height * t])
        else:
            t = (s - 0.55) / 0.45
            theta = t * 2.75 * math.pi
            r_sp = 0.022 * math.exp(-0.55 * t)
            cx, cy, cz = base[0] + dx * 0.037, base[1] + dy * 0.037, base[2] + height
            p = np.array([cx - dx * r_sp * math.cos(theta), cy - dy * r_sp * math.cos(theta), cz + r_sp * math.sin(theta)])
        pts.append(p)
        radii.append(0.0028 * (1.0 - 0.55 * s))
    pts, radii = np.asarray(pts), np.asarray(radii)
    add_grooved_rmf_tube(stem_mb, pts, radii, (0.18, 0.22, 0.07), (0.24, 0.30, 0.08), sides=7, groove_depth=0.15)
    T, R, S = compute_rmf(pts)
    for _ in range(42):
        idx = int(rng_local.integers(2, n - 2))
        ang = rng_local.uniform(0.0, 2.0 * math.pi)
        nrm = R[idx] * math.cos(ang) + S[idx] * math.sin(ang)
        add_ramenta_scale(ram_mb, pts[idx] + nrm * radii[idx] * 0.85, T[idx], nrm,
                          rng_local.uniform(0.006, 0.013), rng_local.uniform(0.0018, 0.0035),
                          rng_local.uniform(0.15, 0.45), rng_local)


def build_plant():
    leaf_mb = MeshBuilder("Dryopteris_Fronds")
    stem_mb = MeshBuilder("Dryopteris_Stems")
    ram_mb = MeshBuilder("Dryopteris_Ramenta")

    live_archs = [a for a in ATLAS_META["archetypes"] if a["role"] != "dead"]
    dead_archs = [a for a in ATLAS_META["archetypes"] if a["role"] == "dead"]
    if not dead_archs:
        dead_archs = live_archs[-2:]

    # Carpet buried crown center in overlapping dark brown ramenta scales (ZERO smooth sphere!)
    for _ in range(140):
        az_rh = rng.uniform(0.0, 2.0 * math.pi)
        rad_rh = rng.uniform(0.004, 0.048)
        orig_rh = np.array([rad_rh * math.cos(az_rh), rad_rh * math.sin(az_rh), -0.004 + 0.008 * math.cos(rad_rh * 30.0)])
        nrm_rh = np.array([math.cos(az_rh), math.sin(az_rh), 0.75]); nrm_rh /= np.linalg.norm(nrm_rh)
        add_ramenta_scale(ram_mb, orig_rh, np.array([0.0, 0.0, 1.0]), nrm_rh,
                          rng.uniform(0.010, 0.020), rng.uniform(0.003, 0.006), rng.uniform(-0.3, 0.5), rng)

    crown_defs = [
        {"offset": np.array([0.0, 0.0, 0.0]), "n_live": int(CFG["n_live_fronds"]), "n_dead": int(CFG["n_dead_fronds"]), "scale": 1.0, "is_hero": True},
    ]
    comp_offsets = [
        (np.array([-0.58, 0.42, 0.0]), 5, 1, 0.72),
        (np.array([0.62, 0.36, -0.005]), 4, 1, 0.65),
    ]
    for ci in range(min(int(CFG.get("companion_crowns", 1)), len(comp_offsets))):
        off, nl, nd, sc = comp_offsets[ci]
        crown_defs.append({"offset": off, "n_live": nl, "n_dead": nd, "scale": sc, "is_hero": False})

    photo_lean = np.array([rng.uniform(-0.10, 0.14), rng.uniform(-0.14, 0.06), 0.0])
    golden_angle = 2.399963229728653
    hero_macro_target = None

    for cdef in crown_defs:
        off, n_live, n_dead, c_sc, is_hero = cdef["offset"], cdef["n_live"], cdef["n_dead"], cdef["scale"], cdef["is_hero"]
        tot = n_live + n_dead
        # Shuffle live archetype order so EVERY live frond on the hero crown uses a DISTINCT archetype!
        live_perm = list(rng.permutation(len(live_archs)))
        az_off = 0.0 if is_hero else rng.uniform(0.0, 2.0 * math.pi)
        specs = []
        for fi in range(tot):
            is_dead = fi >= n_live
            az = (az_off + fi * golden_angle + rng.uniform(-0.24, 0.24)) % (2.0 * math.pi)
            tier = (fi / max(n_live - 1, 1)) if not is_dead else 1.0
            L = CFG["frond_len_mean"] * c_sc * (0.68 + 0.44 * tier) * rng.uniform(0.88, 1.12)
            if is_dead:
                elev0, arch = rng.uniform(0.24, 0.42), rng.uniform(0.88, 1.15)
            else:
                # Graceful splayed Scottish fern vase arch (clearly reveals differentiated fronds over dark oak duff!)
                elev0 = 1.12 - 0.56 * tier + rng.uniform(-0.08, 0.08)
                arch = 0.78 + 0.36 * tier + rng.uniform(-0.08, 0.08)
            specs.append(dict(fi=fi, is_dead=is_dead, az=az, tier=tier, L=L, elev0=elev0, arch=arch))

        for _ in range(10):
            for i in range(n_live):
                for j in range(i + 1, n_live):
                    if abs(specs[i]["tier"] - specs[j]["tier"]) < 0.45:
                        daz = (specs[j]["az"] - specs[i]["az"] + math.pi) % (2.0 * math.pi) - math.pi
                        if abs(daz) < 0.48:
                            push = (0.48 - abs(daz)) * 0.24 * (1.0 if daz >= 0 else -1.0)
                            specs[i]["az"] -= push; specs[j]["az"] += push

        for sp in specs:
            arch_meta = dead_archs[sp["fi"] % len(dead_archs)] if sp["is_dead"] else live_archs[live_perm[sp["fi"] % len(live_perm)]]
            base = off + np.array([0.020 * math.cos(sp["az"]), 0.020 * math.sin(sp["az"]), 0.008 + 0.015 * (1.0 - sp["tier"])])
            cand = build_sculpted_whole_frond(
                leaf_mb, stem_mb, ram_mb,
                base=base, az=sp["az"], L=sp["L"], elev0=sp["elev0"], arch=sp["arch"],
                tier=sp["tier"], is_dead=sp["is_dead"], arch_meta=arch_meta,
                photo_lean=photo_lean, rng_local=rng, is_hero_crown=is_hero,
            )
            # Pick the HIGHEST unobstructed mature frond on hero crown for razor-sharp macro lenses!
            if is_hero and (not sp["is_dead"]) and (hero_macro_target is None or cand["height"] > hero_macro_target["height"]):
                hero_macro_target = cand

    for _ in range(int(CFG["n_croziers"])):
        az_c = rng.uniform(0.0, 2.0 * math.pi)
        build_crozier(stem_mb, ram_mb, np.array([0.012 * math.cos(az_c), 0.012 * math.sin(az_c), 0.005]), az_c, rng.uniform(0.08, 0.13), rng)

    return leaf_mb, stem_mb, ram_mb, hero_macro_target


def load_img(name: str, cs: str = "sRGB"):
    im = bpy.data.images.load(str(ATLAS_DIR / name), check_existing=True)
    im.colorspace_settings.name = cs
    return im


def make_frond_material():
    mat = bpy.data.materials.new("Dryopteris_WholeFrond_OpenPBR")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    uv = nt.nodes.new("ShaderNodeTexCoord")
    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.attribute_name = "TintAge"

    def tex(fname, cs):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = load_img(fname, cs)
        n.extension = "CLIP"
        nt.links.new(uv.outputs["UV"], n.inputs["Vector"])
        return n

    t_alb_t = tex("albedo_adaxial.png", "sRGB")
    t_alb_b = tex("albedo_abaxial.png", "sRGB")
    t_nrm_t = tex("normal_adaxial.png", "Non-Color")
    t_nrm_b = tex("normal_abaxial.png", "Non-Color")
    t_rgh_t = tex("roughness_adaxial.png", "Non-Color")
    t_rgh_b = tex("roughness_abaxial.png", "Non-Color")
    t_thick = tex("thickness.png", "Non-Color")
    t_alpha = tex("alpha.png", "Non-Color")

    mix_alb = nt.nodes.new("ShaderNodeMix"); mix_alb.data_type = "RGBA"
    nt.links.new(geom.outputs["Backfacing"], mix_alb.inputs["Factor"])
    nt.links.new(t_alb_t.outputs["Color"], mix_alb.inputs["A"])
    nt.links.new(t_alb_b.outputs["Color"], mix_alb.inputs["B"])

    mul_t = nt.nodes.new("ShaderNodeMix"); mul_t.data_type = "RGBA"; mul_t.blend_type = "MULTIPLY"; mul_t.inputs["Factor"].default_value = 1.0
    nt.links.new(mix_alb.outputs["Result"], mul_t.inputs["A"])
    nt.links.new(vcol.outputs["Color"], mul_t.inputs["B"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Value"].default_value = float(CFG["albedo_lift"])
    hsv.inputs["Saturation"].default_value = float(CFG.get("albedo_sat", 1.14))
    nt.links.new(mul_t.outputs["Result"], hsv.inputs["Color"])

    # Continuous 3D world-space biological patina (subtle chlorophyll/sunlight/dampness variation across fronds!)
    p_str = float(CFG["world_patina_strength"])
    nw_m = nt.nodes.new("ShaderNodeTexNoise"); nw_m.inputs["Scale"].default_value = 2.6; nw_m.inputs["Detail"].default_value = 7.0
    nt.links.new(uv.outputs["Object"], nw_m.inputs["Vector"])
    nw_f = nt.nodes.new("ShaderNodeTexNoise"); nw_f.inputs["Scale"].default_value = 14.0; nw_f.inputs["Detail"].default_value = 8.0
    nt.links.new(uv.outputs["Object"], nw_f.inputs["Vector"])

    pramp = nt.nodes.new("ShaderNodeValToRGB")
    pramp.color_ramp.elements[0].position = 0.22; pramp.color_ramp.elements[0].color = (0.80, 0.90, 0.76, 1.0)
    em = pramp.color_ramp.elements.new(0.55); em.color = (1.02, 1.03, 0.96, 1.0)
    pramp.color_ramp.elements[1].position = 0.85; pramp.color_ramp.elements[1].color = (1.18, 1.08, 0.68, 1.0)
    nt.links.new(nw_m.outputs["Fac"], pramp.inputs["Fac"])

    alb_pat = nt.nodes.new("ShaderNodeMix"); alb_pat.data_type = "RGBA"; alb_pat.blend_type = "MULTIPLY"
    alb_pat.inputs["Factor"].default_value = p_str
    nt.links.new(hsv.outputs["Color"], alb_pat.inputs["A"])
    nt.links.new(pramp.outputs["Color"], alb_pat.inputs["B"])

    rgh_var = nt.nodes.new("ShaderNodeMapRange")
    rgh_var.inputs["From Min"].default_value = 0.25; rgh_var.inputs["From Max"].default_value = 0.78
    rgh_var.inputs["To Min"].default_value = float(CFG["adaxial_roughness_add"]) - 0.08
    rgh_var.inputs["To Max"].default_value = float(CFG["adaxial_roughness_add"]) + 0.12
    nt.links.new(nw_f.outputs["Fac"], rgh_var.inputs["Value"])

    rgh_add = nt.nodes.new("ShaderNodeMath"); rgh_add.operation = "ADD"; rgh_add.use_clamp = True
    nt.links.new(t_rgh_t.outputs["Color"], rgh_add.inputs[0])
    nt.links.new(rgh_var.outputs["Result"], rgh_add.inputs[1])

    mix_rgh = nt.nodes.new("ShaderNodeMix"); mix_rgh.data_type = "FLOAT"
    nt.links.new(geom.outputs["Backfacing"], mix_rgh.inputs["Factor"])
    nt.links.new(rgh_add.outputs["Value"], mix_rgh.inputs["A"])
    nt.links.new(t_rgh_b.outputs["Color"], mix_rgh.inputs["B"])

    nm_t = nt.nodes.new("ShaderNodeNormalMap"); nm_t.inputs["Strength"].default_value = float(CFG["normal_strength_top"])
    nt.links.new(t_nrm_t.outputs["Color"], nm_t.inputs["Color"])
    nm_b = nt.nodes.new("ShaderNodeNormalMap"); nm_b.inputs["Strength"].default_value = float(CFG["normal_strength_bot"])
    nt.links.new(t_nrm_b.outputs["Color"], nm_b.inputs["Color"])
    mix_nrm = nt.nodes.new("ShaderNodeMix"); mix_nrm.data_type = "VECTOR"
    nt.links.new(geom.outputs["Backfacing"], mix_nrm.inputs["Factor"])
    nt.links.new(nm_t.outputs["Normal"], mix_nrm.inputs["A"])
    nt.links.new(nm_b.outputs["Normal"], mix_nrm.inputs["B"])

    inv_b = nt.nodes.new("ShaderNodeMath"); inv_b.operation = "SUBTRACT"; inv_b.inputs[0].default_value = 1.0
    nt.links.new(geom.outputs["Backfacing"], inv_b.inputs[1])
    coat_w = nt.nodes.new("ShaderNodeMath"); coat_w.operation = "MULTIPLY"; coat_w.inputs[1].default_value = float(CFG["wetness"]) * 0.65
    nt.links.new(inv_b.outputs["Value"], coat_w.inputs[0])

    sheen = nt.nodes.new("ShaderNodeMix"); sheen.data_type = "FLOAT"; sheen.inputs["A"].default_value = 0.14; sheen.inputs["B"].default_value = 0.42
    nt.links.new(geom.outputs["Backfacing"], sheen.inputs["Factor"])

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["IOR"].default_value = 1.40
    bsdf.inputs["Specular IOR Level"].default_value = 0.24
    bsdf.inputs["Coat Roughness"].default_value = 0.34
    bsdf.inputs["Coat IOR"].default_value = 1.333
    bsdf.inputs["Sheen Roughness"].default_value = 0.70
    nt.links.new(alb_pat.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(mix_rgh.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(mix_nrm.outputs["Result"], bsdf.inputs["Normal"])
    nt.links.new(coat_w.outputs["Value"], bsdf.inputs["Coat Weight"])
    nt.links.new(sheen.outputs["Result"], bsdf.inputs["Sheen Weight"])

    inv_th = nt.nodes.new("ShaderNodeMath"); inv_th.operation = "SUBTRACT"; inv_th.inputs[0].default_value = 1.0
    nt.links.new(t_thick.outputs["Color"], inv_th.inputs[1])
    pow_th = nt.nodes.new("ShaderNodeMath"); pow_th.operation = "POWER"; pow_th.inputs[1].default_value = 1.35
    nt.links.new(inv_th.outputs["Value"], pow_th.inputs[0])
    tr_f = nt.nodes.new("ShaderNodeMath"); tr_f.operation = "MULTIPLY"; tr_f.inputs[1].default_value = float(CFG["translucency_strength"])
    nt.links.new(pow_th.outputs["Value"], tr_f.inputs[0])

    tr_col = nt.nodes.new("ShaderNodeMix"); tr_col.data_type = "RGBA"; tr_col.blend_type = "MULTIPLY"
    tr_col.inputs["Factor"].default_value = 1.0; tr_col.inputs["B"].default_value = (1.35, 1.48, 0.45, 1.0)
    nt.links.new(alb_pat.outputs["Result"], tr_col.inputs["A"])
    transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(tr_col.outputs["Result"], transl.inputs["Color"])
    nt.links.new(mix_nrm.outputs["Result"], transl.inputs["Normal"])

    mix_tr = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tr_f.outputs["Value"], mix_tr.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_tr.inputs[1])
    nt.links.new(transl.outputs["BSDF"], mix_tr.inputs[2])

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_a = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(t_alpha.outputs["Color"], mix_a.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_a.inputs[1])
    nt.links.new(mix_tr.outputs["Shader"], mix_a.inputs[2])
    nt.links.new(mix_a.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_stem_material():
    mat = bpy.data.materials.new("Dryopteris_Stem_Mat")
    mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vcol = nt.nodes.new("ShaderNodeAttribute"); vcol.attribute_name = "TintAge"
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Subsurface Weight"].default_value = 0.16
    bsdf.inputs["Subsurface Scale"].default_value = 0.004
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_ramenta_material():
    mat = bpy.data.materials.new("Dryopteris_Ramenta_Mat")
    mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vcol = nt.nodes.new("ShaderNodeAttribute"); vcol.attribute_name = "TintAge"
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.inputs["Roughness"].default_value = 0.60; bsdf.inputs["Sheen Weight"].default_value = 0.30
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    transl = nt.nodes.new("ShaderNodeBsdfTranslucent"); nt.links.new(vcol.outputs["Color"], transl.inputs["Color"])
    mix = nt.nodes.new("ShaderNodeMixShader"); mix.inputs["Fac"].default_value = 0.30
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1]); nt.links.new(transl.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_woodland_floor():
    """Real 2K CC0 displaced Scottish woodland floor (leaves_forest_ground + forest_leaves_03 + mossy_rock)
    + weathered mossy boulders + sparse woodland sedge (ZERO synthetic almond leaves, ZERO straight grey cylinder!)."""
    hab = BOT_V2 / "habitat_cc0"
    p_lfg, p_fl3, p_mrk = hab / "leaves_forest_ground", hab / "forest_leaves_03", hab / "mossy_rock"

    def load_pbr(path: Path, cs: str = "sRGB"):
        im = bpy.data.images.load(str(path), check_existing=True)
        im.colorspace_settings.name = cs
        return im

    def gh(x, y):
        r = math.hypot(x, y)
        return (0.042 * math.sin(x * 1.9 + 0.5) * math.cos(y * 1.7)
                + 0.018 * math.sin(x * 6.2 - y * 5.8)
                + 0.008 * math.sin(x * 18.0 + y * 15.0)
                - 0.020 * math.exp(-(r * r) / 0.16) - 0.016)

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=220, y_subdivisions=220, size=4.6, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object; ground.name = "Scottish_Woodland_Floor"
    disp_arr = np.asarray(PILImage.open(p_lfg / "disp.jpg").convert("L"), dtype=np.float32) / 255.0 if (p_lfg / "disp.jpg").exists() else None
    uv_sc = 3.2
    for v in ground.data.vertices:
        h = gh(v.co.x, v.co.y)
        if disp_arr is not None:
            u = ((v.co.x / 4.6 + 0.5) * uv_sc) % 1.0
            w = ((v.co.y / 4.6 + 0.5) * uv_sc) % 1.0
            h += (float(disp_arr[int(w * (disp_arr.shape[0] - 1)), int(u * (disp_arr.shape[1] - 1))]) - 0.5) * 0.040
        v.co.z = h
    ground.data.polygons.foreach_set("use_smooth", [True] * len(ground.data.polygons))
    ground.data.update()

    mat = bpy.data.materials.new("Scottish_CC0_Woodland_Floor")
    mat.use_nodes = True; nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); tc = nt.nodes.new("ShaderNodeTexCoord")

    def mapped(pdir, sc, rz):
        mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (sc, sc, sc); mp.inputs["Rotation"].default_value = (0, 0, rz)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        ta = nt.nodes.new("ShaderNodeTexImage"); ta.image = load_pbr(pdir / "albedo.jpg", "sRGB"); nt.links.new(mp.outputs["Vector"], ta.inputs["Vector"])
        tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = load_pbr(pdir / "normal.jpg", "Non-Color"); nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
        tr = nt.nodes.new("ShaderNodeTexImage"); tr.image = load_pbr(pdir / "roughness.jpg", "Non-Color"); nt.links.new(mp.outputs["Vector"], tr.inputs["Vector"])
        return ta, tn, tr

    a1, n1, r1 = mapped(p_lfg, uv_sc, 0.0)
    a2, n2, r2 = mapped(p_fl3, uv_sc * 1.18, 1.37)
    a3, n3, r3 = mapped(p_mrk, uv_sc * 0.92, 0.72)

    ml = nt.nodes.new("ShaderNodeTexNoise"); ml.inputs["Scale"].default_value = 1.65; ml.inputs["Detail"].default_value = 6.0; nt.links.new(tc.outputs["Object"], ml.inputs["Vector"])
    mm = nt.nodes.new("ShaderNodeTexNoise"); mm.inputs["Scale"].default_value = 2.3; mm.inputs["Detail"].default_value = 7.0; nt.links.new(tc.outputs["Object"], mm.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeValToRGB"); mr.color_ramp.elements[0].position = 0.50; mr.color_ramp.elements[0].color = (0, 0, 0, 1); mr.color_ramp.elements[1].position = 0.74; mr.color_ramp.elements[1].color = (0.82, 0.82, 0.82, 1)
    nt.links.new(mm.outputs["Fac"], mr.inputs["Fac"])

    def b2(dt, fac, x, y):
        m = nt.nodes.new("ShaderNodeMix"); m.data_type = dt; nt.links.new(fac, m.inputs["Factor"]); nt.links.new(x, m.inputs["A"]); nt.links.new(y, m.inputs["B"]); return m

    alb_all = b2("RGBA", mr.outputs["Color"], b2("RGBA", ml.outputs["Fac"], a1.outputs["Color"], a2.outputs["Color"]).outputs["Result"], a3.outputs["Color"])
    hsv = nt.nodes.new("ShaderNodeHueSaturation"); hsv.inputs["Value"].default_value = float(CFG["floor_value_mult"]); hsv.inputs["Saturation"].default_value = 1.08
    nt.links.new(alb_all.outputs["Result"], hsv.inputs["Color"])
    rgh_all = b2("FLOAT", mr.outputs["Color"], b2("FLOAT", ml.outputs["Fac"], r1.outputs["Color"], r2.outputs["Color"]).outputs["Result"], r3.outputs["Color"])
    nrm_all = b2("RGBA", mr.outputs["Color"], b2("RGBA", ml.outputs["Fac"], n1.outputs["Color"], n2.outputs["Color"]).outputs["Result"], n3.outputs["Color"])
    nmap = nt.nodes.new("ShaderNodeNormalMap"); nmap.inputs["Strength"].default_value = 1.15; nt.links.new(nrm_all.outputs["Result"], nmap.inputs["Color"])
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.inputs["Specular IOR Level"].default_value = 0.25
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"]); nt.links.new(rgh_all.outputs["Result"], bsdf.inputs["Roughness"]); nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    ground.data.materials.append(mat)

    # Mossy half-buried weathered Scottish boulders (ZERO straight grey tube logs!)
    rmat = bpy.data.materials.new("Scottish_Mossy_Boulder"); rmat.use_nodes = True; rnt = rmat.node_tree; rnt.nodes.clear()
    ro = rnt.nodes.new("ShaderNodeOutputMaterial"); rtc = rnt.nodes.new("ShaderNodeTexCoord"); rmp = rnt.nodes.new("ShaderNodeMapping"); rmp.inputs["Scale"].default_value = (1.6, 1.6, 1.6); rnt.links.new(rtc.outputs["Object"], rmp.inputs["Vector"])
    def btex(fn, cs):
        t = rnt.nodes.new("ShaderNodeTexImage"); t.image = load_pbr(p_mrk / fn, cs); t.projection = "BOX"; t.projection_blend = 0.28; rnt.links.new(rmp.outputs["Vector"], t.inputs["Vector"]); return t
    ra, rr, rd = btex("albedo.jpg", "sRGB"), btex("roughness.jpg", "Non-Color"), btex("disp.jpg", "Non-Color")
    rhsv = rnt.nodes.new("ShaderNodeHueSaturation"); rhsv.inputs["Value"].default_value = 0.65; rnt.links.new(ra.outputs["Color"], rhsv.inputs["Color"])
    rb = rnt.nodes.new("ShaderNodeBump"); rb.inputs["Strength"].default_value = 0.90; rb.inputs["Distance"].default_value = 0.025; rnt.links.new(rd.outputs["Color"], rb.inputs["Height"])
    rbs = rnt.nodes.new("ShaderNodeBsdfPrincipled"); rnt.links.new(rhsv.outputs["Color"], rbs.inputs["Base Color"]); rnt.links.new(rr.outputs["Color"], rbs.inputs["Roughness"]); rnt.links.new(rb.outputs["Normal"], rbs.inputs["Normal"]); rnt.links.new(rbs.outputs["BSDF"], ro.inputs["Surface"])

    for ri in range(6):
        ang = ri * (2.0 * math.pi / 6.0) + rng.uniform(-0.35, 0.35)
        rad = rng.uniform(0.62, 1.30)
        rx, ry = rad * math.cos(ang), rad * math.sin(ang)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=rng.uniform(0.11, 0.24), location=(rx, ry, gh(rx, ry) - 0.03))
        rk = bpy.context.active_object
        rk.scale = (rng.uniform(1.1, 1.9), rng.uniform(0.8, 1.5), rng.uniform(0.28, 0.48))
        for v in rk.data.vertices:
            v.co *= (1.0 + 0.26 * math.sin(v.co.x * 18.0 + ri) * math.cos(v.co.y * 15.0) + 0.14 * math.sin(v.co.z * 24.0))
        rk.data.polygons.foreach_set("use_smooth", [True] * len(rk.data.polygons))
        rk.data.materials.append(rmat)

    # Sparse wild woodland wood-sedge blades
    gmb = MeshBuilder("Woodland_Sedge")
    for _ in range(180):
        rad = rng.uniform(0.20, 1.45); ang = rng.uniform(0.0, 2.0 * math.pi)
        cx, cy = rad * math.cos(ang), rad * math.sin(ang)
        gl, gw = rng.uniform(0.08, 0.26), rng.uniform(0.0020, 0.0044)
        gaz, gel, garch = rng.uniform(0, 6.28), rng.uniform(0.55, 1.25), rng.uniform(0.7, 1.5)
        dx, dy = math.cos(gaz), math.sin(gaz); sd = np.array([-dy, dx, 0.0])
        is_dry = rng.random() < 0.50
        cg = (rng.uniform(0.14, 0.24), rng.uniform(0.10, 0.16), rng.uniform(0.04, 0.07), 1.0) if is_dry else (rng.uniform(0.08, 0.15), rng.uniform(0.16, 0.27), rng.uniform(0.04, 0.07), 1.0)
        verts, uvs, cols, faces = [], [], [], []
        p = np.array([cx, cy, gh(cx, cy) - 0.005])
        for i in range(7):
            s = i / 6.0; el = gel - garch * (s ** 1.4)
            if i > 0: p = p + np.array([math.cos(el) * dx, math.cos(el) * dy, math.sin(el)]) * (gl / 6.0)
            w = gw * (1.0 - 0.92 * (s ** 1.3))
            verts.extend([p - sd * w * 0.5, p + sd * w * 0.5]); uvs.extend([(0, s), (1, s)]); cols.extend([cg, cg])
        for i in range(6):
            r0, r1 = 2 * i, 2 * (i + 1); faces.append((r0, r0 + 1, r1 + 1, r1))
        gmb.add_chunk(verts, faces, uvs, cols)
    gmb.to_blender_obj(make_stem_material())


def setup_cycles_and_lighting():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"; scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"; prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "CUDA")
    scene.cycles.samples = int(CFG["samples"])
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 10; scene.cycles.diffuse_bounces = 4; scene.cycles.glossy_bounces = 4; scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 32
    scene.render.resolution_x = int(CFG["res_x"]); scene.render.resolution_y = int(CFG["res_y"]); scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try: scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception: pass
    scene.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("Scottish_Woodland_World"); scene.world = world; world.use_nodes = True
    nt = world.node_tree; nt.nodes.clear()
    w_out = nt.nodes.new("ShaderNodeOutputWorld"); bg = nt.nodes.new("ShaderNodeBackground")
    hp = Path(CFG["hdri_path"])
    if not hp.is_absolute(): hp = ROOT / hp
    bg.inputs["Strength"].default_value = float(CFG["hdri_strength"])
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Rotation"].default_value = (0, 0, float(CFG["hdri_rot_z"]))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(str(hp), check_existing=True)
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"]); nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    sun_data = bpy.data.lights.new("Canopy_Sun", type="SUN")
    sun_data.energy = float(CFG["sun_energy"]); sun_data.angle = math.radians(24.0); sun_data.color = (1.0, 0.98, 0.93)
    sun = bpy.data.objects.new("Canopy_Sun", sun_data); bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(46.0), math.radians(12.0), math.radians(145.0))
    return sun


def aim_camera(cam, loc, target, lens=55.0, fstop=6.3, use_dof=True):
    cam.location = mathutils.Vector(loc)
    d = mathutils.Vector(target) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens; cam.data.clip_start = 0.005; cam.data.clip_end = 100.0
    cam.data.dof.use_dof = use_dof
    if use_dof:
        cam.data.dof.focus_distance = max(0.05, d.length)
        cam.data.dof.aperture_fstop = fstop


def export_bot4(leaf_mb, stem_mb, out_bin: Path, out_meta: Path):
    all_v, all_uv, all_c, all_t = [], [], [], []
    for mb, mid in [(leaf_mb, 0.0), (stem_mb, 1.0)]:
        base = len(all_v)
        all_v.extend(mb.verts); all_uv.extend(mb.uvs)
        all_c.extend([(c[0], c[1], c[2], mid) for c in mb.cols])
        for f in mb.faces:
            for k in range(1, len(f) - 1):
                all_t.append((base + f[0], base + f[k], base + f[k + 1]))
    V = np.asarray(all_v, np.float32); T = np.asarray(all_t, np.uint32)
    N = np.zeros_like(V)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    np.add.at(N, T[:, 0], fn); np.add.at(N, T[:, 1], fn); np.add.at(N, T[:, 2], fn)
    nl = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.where(nl > 1e-8, N / np.maximum(nl, 1e-8), np.array([0, 0, 1], np.float32))
    UV = np.asarray(all_uv, np.float32); C = np.asarray(all_c, np.float32)
    inter = np.concatenate([V, N, UV, C], axis=1).astype(np.float32)
    with open(out_bin, "wb") as fp:
        fp.write(b"BOT4"); fp.write(struct.pack("<II", len(V), len(T))); fp.write(inter.tobytes()); fp.write(T.tobytes())
    out_meta.write_text(json.dumps({"format": "BOT4_UV", "vertex_count": int(len(V)), "triangle_count": int(len(T)),
                                    "stride_bytes": 48, "uv_verified_nonzero": bool(np.abs(UV).max() > 0.01), "atlas_dir": str(ATLAS_DIR)}, indent=2))


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    leaf_mb, stem_mb, ram_mb, macro_tgt = build_plant()
    leaf_mb.to_blender_obj(make_frond_material())
    stem_mb.to_blender_obj(make_stem_material())
    ram_mb.to_blender_obj(make_ramenta_material())
    build_woodland_floor()
    sun = setup_cycles_and_lighting()

    cam = bpy.data.objects.new("BotanyCam", bpy.data.cameras.new("BotanyCam"))
    bpy.context.collection.objects.link(cam); bpy.context.scene.camera = cam

    n_tl = sum(len(f) - 2 for f in leaf_mb.faces)
    n_ts = sum(len(f) - 2 for f in stem_mb.faces)
    n_tr = sum(len(f) - 2 for f in ram_mb.faces)
    print(f"Built Whole-Frond Dryopteris dilatata: leaf={n_tl:,} tris, stem={n_ts:,} tris, ramenta={n_tr:,} tris")
    export_bot4(leaf_mb, stem_mb, OUT_DIR / "fern_v7.bot4", OUT_DIR / "fern_v7_meta.json")

    # 1. Hero Scottish woodland view (natural field-botanist angle showing crisp differentiated fronds over dark oak duff!)
    aim_camera(cam, loc=(0.46, -0.54, 0.88), target=(0.0, 0.02, 0.16), lens=42.0, fstop=5.6)
    bpy.context.scene.render.filepath = str(OUT_DIR / "hero_woodland.png"); bpy.ops.render.render(write_still=True)

    # 2. Macro top-down unobstructed close-up
    c, u, fd, t = macro_tgt["center"], macro_tgt["up"], macro_tgt["frond_dir"], macro_tgt["tangent"]
    aim_camera(cam, loc=c + u * 0.26 + fd * 0.03, target=c, lens=80.0, fstop=8.0)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_top.png"); bpy.ops.render.render(write_still=True)

    # 3. Macro Backlit view
    sun.rotation_euler = (math.radians(28.0), math.radians(10.0), math.radians(165.0)); sun.data.energy = 6.2
    bl = bpy.data.lights.new("Backlight", type="AREA"); bl.energy = 50.0; bl.size = 0.75; bl.color = (1.0, 0.97, 0.84)
    bl_o = bpy.data.objects.new("Backlight", bl); bpy.context.collection.objects.link(bl_o)
    bl_o.location = mathutils.Vector(c - u * 0.35 + fd * 0.25)
    bl_o.rotation_euler = (mathutils.Vector(c) - bl_o.location).to_track_quat("-Z", "Y").to_euler()
    aim_camera(cam, loc=c + u * 0.22 - fd * 0.07, target=c, lens=85.0, fstop=8.0)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_backlight.png"); bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(bl_o, do_unlink=True)

    # 4. Macro Edge-On Grazing view (razor-sharp f/11 cross-lit 3D articulated pinna wings & quilted heightfield — ZERO sky glare!)
    sun.rotation_euler = (math.radians(52.0), math.radians(15.0), math.radians(-35.0)); sun.data.energy = 3.2
    aim_camera(cam, loc=c + t * 0.22 + u * 0.135 + fd * 0.04, target=c - t * 0.02, lens=85.0, fstop=11.0)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_edge_on.png"); bpy.ops.render.render(write_still=True)

    # 5. Stipe Base & Ramenta Scales close-up
    sun.rotation_euler = (math.radians(48.0), math.radians(10.0), math.radians(135.0)); sun.data.energy = 3.8
    aim_camera(cam, loc=(0.20, -0.24, 0.15), target=(0.0, 0.0, 0.075), lens=85.0, fstop=6.3)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_stipe_ramenta.png"); bpy.ops.render.render(write_still=True)

    stats = {"cfg": CFG, "tris_leaf": n_tl, "tris_stem": n_ts, "tris_ramenta": n_tr, "tris_total": n_tl + n_ts + n_tr, "elapsed_s": round(time.time() - t0, 1)}
    (OUT_DIR / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Done in {stats['elapsed_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
