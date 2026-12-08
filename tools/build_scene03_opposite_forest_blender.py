#!/usr/bin/env python3
"""Hero-grade Blender 5.2 LTS generator for Scene 03 Opposite-Ridge Scottish Highland Forest:
  - Differentiates CLOSE/HERO right-side trees (true 3D woody primary limbs + hanging 3D
    cascading curtains of 1:1 true-needle-scale conifer branchlets!) from DISTANT MISTY VALLEY
    trees (compact multi-spray 3D conifer clusters along 3D woody limbs — NEVER 10x-scaled flat paper!).
  - Grounded strictly onto the LOWERED left-center glen topography (terrain_pack.bin), with
    deep -0.45*h root-extension underground so ZERO floating trunk bases can ever occur!
  - ~2x fewer, carefully curated, plate-faithful trees (~46 Sitka spruces + 7 hero Scottish
    silver birches + 3 delicate valley saplings), keeping the workshop zone 100% clear!

Run:
  /Applications/Blender.app/Contents/MacOS/blender --background --python tools/build_scene03_opposite_forest_blender.py
"""
import json
import math
import struct
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector, Matrix
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TER_DIR = ROOT / "scenes/03-forest-house/terrain"
OUT_DIR = TER_DIR / "forest_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BLEND_DIR = ROOT / "scenes/03-forest-house/assets/blender"
BLEND_DIR.mkdir(parents=True, exist_ok=True)


def load_terrain_and_camera():
    meta = json.loads((TER_DIR / "terrain_meta.json").read_text())
    cam = meta["camera"]
    R = np.array(cam["R_c2w"], dtype=np.float64)
    fx, fy = float(cam["fx"]), float(cam["fy"])

    buf = (TER_DIR / "terrain_pack.bin").read_bytes()
    _, nx, ny, nv, nt, ox, oy, ex, ey = struct.unpack_from("<5I4f", buf, 0)
    verts = np.frombuffer(buf, dtype=np.float32, count=nv * 8, offset=36).reshape(ny, nx, 8)
    Z = verts[:, :, 2].copy()

    def sample_z(x: float, y: float) -> float:
        u = np.clip((x - ox) / ex * (nx - 1), 0.0, nx - 1.001)
        v = np.clip((y - oy) / ey * (ny - 1), 0.0, ny - 1.001)
        x0, y0 = int(u), int(v)
        tx, ty = u - x0, v - y0
        return float(
            Z[y0, x0] * (1 - tx) * (1 - ty)
            + Z[y0, x0 + 1] * tx * (1 - ty)
            + Z[y0 + 1, x0] * (1 - tx) * ty
            + Z[y0 + 1, x0 + 1] * tx * ty
        )

    def point_at_y(u: float, v: float, y_target: float) -> np.ndarray:
        ndc_x = 2.0 * u - 1.0
        ndc_y = 1.0 - 2.0 * v
        d_cam = np.array([ndc_x / (2.0 * fx), ndc_y / (2.0 * fy), 1.0], dtype=np.float64)
        d_w = R @ d_cam
        return d_w * (y_target / d_w[1])

    return meta, sample_z, point_at_y


def bake_3d_sky_visibility(pos_arr: np.ndarray, nrm_arr: np.ndarray, tri_arr: np.ndarray, is_bark: np.ndarray, vox_size: float = 0.018):
    """Real 3D Volumetric Hemisphere Sky-Visibility Baker (24 Fibonacci Beer-Lambert rays through foliage voxels!).
    Computes exact physical overhead canopy occlusion & inner-crown AO for every bark & foliage vertex at build time!"""
    p_min = pos_arr.min(axis=0) - vox_size * 2.0
    p_max = pos_arr.max(axis=0) + vox_size * 2.0
    dims = np.maximum(np.ceil((p_max - p_min) / vox_size).astype(int), 4)
    grid = np.zeros(tuple(dims), dtype=np.float32)

    p0, p1, p2 = pos_arr[tri_arr[:, 0]], pos_arr[tri_arr[:, 1]], pos_arr[tri_arr[:, 2]]
    tri_c = (p0 + p1 + p2) / 3.0
    tri_a = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    tri_op = np.where(is_bark[tri_arr[:, 0]], 1.0, 0.42)
    vi = np.clip(((tri_c - p_min) / vox_size).astype(int), 0, dims - 1)
    np.add.at(grid, (vi[:, 0], vi[:, 1], vi[:, 2]), (tri_a * tri_op).astype(np.float32))

    vox_vol = vox_size ** 3
    kappa = np.clip((grid / max(vox_vol, 1e-8)) * 0.42, 0.0, 22.0)
    for ax in range(3):
        kp = np.pad(kappa, [(1, 1) if i == ax else (0, 0) for i in range(3)], mode="edge")
        sl0 = [slice(0, -2) if i == ax else slice(None) for i in range(3)]
        sl1 = [slice(1, -1) if i == ax else slice(None) for i in range(3)]
        sl2 = [slice(2, None) if i == ax else slice(None) for i in range(3)]
        kappa = 0.25 * kp[tuple(sl0)] + 0.50 * kp[tuple(sl1)] + 0.25 * kp[tuple(sl2)]

    n_rays = 24
    golden = math.pi * (3.0 - math.sqrt(5.0))
    rays, weights = [], []
    for r in range(n_rays):
        z = 0.08 + 0.90 * ((r + 0.5) / n_rays)
        rad = math.sqrt(max(0.0, 1.0 - z * z))
        ang = r * golden
        rays.append([rad * math.cos(ang), rad * math.sin(ang), z])
        weights.append(0.35 + 0.65 * z)
    rays = np.array(rays, dtype=np.float32)
    weights = np.array(weights, dtype=np.float32)
    weights /= weights.sum()

    n_verts = len(pos_arr)
    sky_vis = np.zeros(n_verts, dtype=np.float32)
    step_ds = np.array([1.2, 2.3, 3.6, 5.1, 6.8, 8.8, 11.2, 14.0, 17.5, 22.0], dtype=np.float32) * vox_size
    step_lens = np.diff(np.concatenate([[0.0], step_ds]))
    v_pos32 = pos_arr.astype(np.float32)
    v_nrm32 = nrm_arr.astype(np.float32)
    p_start = v_pos32 + v_nrm32 * (vox_size * 0.65)
    p_min32 = p_min.astype(np.float32)
    inv_v = np.float32(1.0 / vox_size)
    dx, dy, dz = int(dims[0]), int(dims[1]), int(dims[2])

    for r_idx in range(n_rays):
        rd = rays[r_idx]
        tau = np.zeros(n_verts, dtype=np.float32)
        for s_idx in range(len(step_ds)):
            pts = p_start + rd[None, :] * step_ds[s_idx]
            ix = np.floor((pts[:, 0] - p_min32[0]) * inv_v).astype(np.int32)
            iy = np.floor((pts[:, 1] - p_min32[1]) * inv_v).astype(np.int32)
            iz = np.floor((pts[:, 2] - p_min32[2]) * inv_v).astype(np.int32)
            inside = (ix >= 0) & (ix < dx) & (iy >= 0) & (iy < dy) & (iz >= 0) & (iz < dz)
            if not inside.any():
                break
            tau[inside] += kappa[ix[inside], iy[inside], iz[inside]] * step_lens[s_idx]
        sky_vis += weights[r_idx] * np.exp(-tau)

    return np.clip(sky_vis, 0.16, 1.0)


def export_bmesh_hmesh(bm: bmesh.types.BMesh, dst: Path, bake_voxel_ao: bool = False):
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    uv_lay = bm.loops.layers.uv.active
    col_lay = bm.loops.layers.float_color.active

    verts_out = []
    idx_out = []
    vmap = {}
    for f in bm.faces:
        tri = []
        for lp in f.loops:
            v = lp.vert
            n = v.normal if f.smooth else f.normal
            uv = lp[uv_lay].uv if uv_lay else (0.0, 0.0)
            c = lp[col_lay] if col_lay else (0.0, 1.0, 1.0, 1.0)
            key = (
                v.index,
                round(uv[0], 4), round(uv[1], 4),
                round(n.x, 3), round(n.y, 3), round(n.z, 3),
                round(c[0], 3), round(c[1], 3), round(c[2], 3), round(c[3], 3),
            )
            vi = vmap.get(key)
            if vi is None:
                vi = len(verts_out)
                vmap[key] = vi
                verts_out.append([
                    v.co.x, v.co.y, v.co.z,
                    n.x, n.y, n.z,
                    uv[0], uv[1],
                    c[0], c[1], c[2], c[3],
                ])
            tri.append(vi)
        idx_out.extend(tri)

    nv = len(verts_out)
    nt = len(idx_out) // 3
    v_arr = np.array(verts_out, dtype=np.float32)
    i_arr = np.array(idx_out, dtype=np.uint32)

    if bake_voxel_ao and nv > 0 and nt > 0:
        sky_v = bake_3d_sky_visibility(v_arr[:, 0:3], v_arr[:, 3:6], i_arr.reshape(-1, 3), v_arr[:, 11] < 0.0)
        # Blend exact 3D voxel-raymarched hemisphere sky visibility into AO (col.g) & SkyVis (col.b)!
        v_arr[:, 9]  = np.clip(v_arr[:, 9] * 0.35 + sky_v * 0.72, 0.16, 1.0)
        v_arr[:, 10] = np.clip(sky_v * 0.85 + 0.15 * np.clip(v_arr[:, 2], 0.0, 1.0), 0.16, 1.0)

    header = struct.pack("<4s3I", b"HMSH", 1, nv, nt)
    dst.write_bytes(header + v_arr.tobytes() + i_arr.tobytes())
    print(f"  Exported {dst.name:28s}: {nv:6d} verts, {nt:6d} tris ({(len(header)+v_arr.nbytes+i_arr.nbytes)/1024:.1f} KB)")
    return nv, nt


def bmesh_to_blender_obj(bm: bmesh.types.BMesh, name: str, col, offset=(0.0, 0.0, 0.0)):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    obj = bpy.data.objects.new(name, me)
    obj.location = offset
    col.objects.link(obj)
    return obj


def add_tapered_tube(bm, uv_lay, col_lay, pts: list[Vector], r_list: list[float], n_rad: int, cols_per_pt: list[tuple], v_scale: float = 1.0, smooth: bool = True):
    rings = []
    prev_tx = None
    cum_l = 0.0
    for k, (p, rk) in enumerate(zip(pts, r_list)):
        if k > 0:
            cum_l += (p - pts[k - 1]).length
        td = (pts[min(len(pts) - 1, k + 1)] - pts[max(0, k - 1)]).normalized()
        if prev_tx is None:
            ref = Vector((1, 0, 0)) if abs(td.x) < 0.85 else Vector((0, 1, 0))
            tx = ref.cross(td).normalized()
        else:
            tx = (prev_tx - td * prev_tx.dot(td))
            if tx.length < 1e-5:
                ref = Vector((1, 0, 0)) if abs(td.x) < 0.85 else Vector((0, 1, 0))
                tx = ref.cross(td)
            tx.normalize()
        prev_tx = tx
        ty = td.cross(tx).normalized()
        ring = [bm.verts.new(p + (tx * math.cos(2 * math.pi * j / n_rad) + ty * math.sin(2 * math.pi * j / n_rad)) * rk) for j in range(n_rad)]
        rings.append((ring, cum_l * v_scale, cols_per_pt[k]))
    for k in range(len(rings) - 1):
        rA, vA, cA = rings[k]
        rB, vB, cB = rings[k + 1]
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            f = bm.faces.new((rA[j], rA[jn], rB[jn], rB[j]))
            f.smooth = smooth
            u0 = j / n_rad
            u1 = 1.0 if jn == 0 else jn / n_rad
            for lp, uvp, colp in zip(f.loops, ((u0, vA), (u1, vA), (u1, vB), (u0, vB)), (cA, cA, cB, cB)):
                lp[uv_lay].uv = uvp
                lp[col_lay] = colp


# ---------------------------------------------------------------------------
# 1. TRUE 3D VOLUMETRIC MULTI-BRANCH SITKA SPRUCE ARCHETYPE (6 Diverse Variants: Lush, Slender, Broad, Worn, Young, Dead Snag!)
# ---------------------------------------------------------------------------
def build_volumetric_sitka_spruce(seed: int, crown_width: float, crown_start: float, n_tiers: int, is_hero_close: bool,
                                  dst: Path, variant: str = "normal"):
    """Build a TRUE 3D volumetric Scottish Highland Sitka spruce (normalized height = 1.0):
       Variants:
         - 'normal':  lush mature forestry conifer with natural asymmetry & sharp apical spire
         - 'slender': narrow wind-whipped Scottish spire with occasional bare gap whorls
         - 'broad':   heavier drooping mature conifer with full irregular boughs
         - 'worn':    weathered, wind-flagged, asymmetric old spruce (missing whorls, blunted broken top, ~48% dry olive-brown needles, exposed dead limbs!)
         - 'young':   compact, bushy short understory Sitka foliated nearly to base
         - 'dead':    standing dead skeletal weather-beaten Sitka snag (twisted tapering trunk, jagged broken dead limbs, only tiny wisps of dried needles!)
    """
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    col_lay = bm.loops.layers.float_color.new("Col")
    is_dead = (variant == "dead")
    is_worn = (variant == "worn")
    is_young = (variant == "young")
    is_broad = (variant == "broad")

    # 1. Deeply grounded tapering 3D bark trunk (z = -0.38 .. 0.99 — never floats above steep hillside!)
    n_tseg = 16 if is_dead else 14
    lean_scale = 0.032 if (is_dead or is_worn) else 0.016
    lean_x = float(rng.uniform(-lean_scale, lean_scale))
    lean_y = float(rng.uniform(-lean_scale, lean_scale))
    bow_ph = float(rng.uniform(0.0, 6.28))
    bow_amp = 0.012 if (is_dead or is_worn) else 0.0055
    top_z = 0.92 if is_dead else (0.94 if is_worn else 0.99)
    t_pts, t_rads, t_cols = [], [], []
    for k in range(n_tseg + 1):
        s = k / n_tseg
        z = -0.38 + s * (top_z + 0.38)
        zh = max(0.0, z)
        bx = lean_x * zh + bow_amp * math.sin(zh * math.pi * 1.4 + bow_ph) * zh
        by = lean_y * zh + bow_amp * math.cos(zh * math.pi * 1.2 + bow_ph) * zh
        t_pts.append(Vector((bx, by, z)))
        r_base = 0.015 if is_broad else (0.012 if is_dead else 0.0135)
        r_here = r_base * ((1.0 - min(zh / top_z, 0.99) * 0.92) ** 1.28) * (1.22 if z < 0.04 else 1.0)
        t_rads.append(max(0.0010, r_here))
        # Dead snags get slightly lighter weathered silver-grey bark tint encoded via AO/skyVis
        t_cols.append((zh ** 1.65, (0.48 if is_dead else 0.30) + 0.38 * zh, (0.42 if is_dead else 0.26) + 0.65 * zh, -1.0))
    add_tapered_tube(bm, uv_lay, col_lay, t_pts, t_rads, 7 if is_hero_close else 6, t_cols, v_scale=10.0)

    def trunk_center(zh: float) -> Vector:
        bx = lean_x * zh + bow_amp * math.sin(zh * math.pi * 1.4 + bow_ph) * zh
        by = lean_y * zh + bow_amp * math.cos(zh * math.pi * 1.2 + bow_ph) * zh
        return Vector((bx, by, zh))

    # Distinct UV sub-crops of our 160-shoot 1:1 Sitka branchlet cluster so adjacent sprays never repeat!
    SPRAY_CROPS = [
        (0.04, 0.96, 0.98, 0.04),  # full lush Sitka branchlet
        (0.18, 0.82, 0.95, 0.04),  # slender bottle-brush shoot
        (0.05, 0.84, 0.96, 0.08),  # asymmetric left-weighted shoot
        (0.16, 0.95, 0.96, 0.08),  # asymmetric right-weighted shoot
    ]

    # Helper: TRUE 3D CROSSED-PLANE V-CUPPED CONIFER CLUSTER (rolls=(0, +52deg, -50deg)!)
    def add_branchlet_cluster(origin: Vector, dir_v: Vector, length_u: float, width_u: float, base_roll: float,
                              z_norm: float, rad_frac: float, tint: float, rolls_deg: tuple[float, ...]):
        fd = dir_v.normalized()
        up_r = Vector((0.0, 0.0, 1.0)) if abs(fd.z) < 0.90 else Vector((1.0, 0.0, 0.0))
        side0 = up_r.cross(fd).normalized()
        up0 = fd.cross(side0).normalized()

        for r_idx, r_deg in enumerate(rolls_deg):
            crop = SPRAY_CROPS[int(rng.integers(0, len(SPRAY_CROPS)))]
            u_l, u_r, v_bot, v_top = crop
            u_m = 0.5 * (u_l + u_r)
            w_mul = (1.0 if r_idx == 0 else 0.84) * ((u_r - u_l) / 0.92)
            roll_rad = base_roll + math.radians(r_deg)
            cr, sr = math.cos(roll_rad), math.sin(roll_rad)
            side = side0 * cr + up0 * sr
            up   = -side0 * sr + up0 * cr
            cup_sgn = 1.0 if (r_idx % 2 == 0) else -0.75

            grid = []
            for iu in range(3):
                su = iu / 2.0
                c = origin + fd * (su * length_u) - Vector((0.0, 0.0, length_u * 0.14 * (su * su)))
                w_h = width_u * w_mul * (0.64 + 0.44 * math.sin(su * math.pi * 0.85))
                v_uv = v_bot + su * (v_top - v_bot)
                row = []
                for iv, u_uv in enumerate((u_l, u_m, u_r)):
                    sv = iv - 1.0
                    pt = c + side * (sv * w_h * 0.5) + up * (abs(sv) * w_h * 0.22 * cup_sgn)
                    wind_w = min(1.0, (z_norm ** 1.55) * 0.85 + (rad_frac * 0.20 + su * 0.08) * (0.35 + 0.65 * z_norm))
                    ao_v = float(np.clip(0.32 + 0.42 * rad_frac + 0.18 * su + 0.12 * z_norm, 0.22, 1.0))
                    sky_v = float(np.clip(0.28 + 0.46 * z_norm + 0.22 * rad_frac, 0.22, 1.0))
                    row.append((bm.verts.new(pt), (u_uv, v_uv), (wind_w, ao_v, sky_v, tint)))
                grid.append(row)

            for iu in range(2):
                for iv in range(2):
                    v00, uv00, c00 = grid[iu][iv]
                    v10, uv10, c10 = grid[iu + 1][iv]
                    v11, uv11, c11 = grid[iu + 1][iv + 1]
                    v01, uv01, c01 = grid[iu][iv + 1]
                    f = bm.faces.new((v00, v10, v11, v01))
                    f.smooth = True
                    for lp, uvp, colp in zip(f.loops, (uv00, uv10, uv11, uv01), (c00, c10, c11, c01)):
                        lp[uv_lay].uv = uvp
                        lp[col_lay] = colp

    # --- STANDING DEAD WEATHER-BEATEN SITKA SNAG ('dead') ---
    if is_dead:
        az_c = float(rng.uniform(0.0, 6.283))
        for ti in range(14):
            tf = ti / 13.0
            zh = 0.18 + tf * 0.72
            n_b = int(rng.integers(2, 5))
            az_c += 2.39996
            for bi in range(n_b):
                if rng.random() < 0.30:
                    continue  # missing storm-snapped limbs!
                az = az_c + (bi / max(n_b, 1)) * 2.0 * math.pi + float(rng.uniform(-0.38, 0.38))
                zb = float(np.clip(zh + float(rng.uniform(-0.025, 0.025)), 0.14, 0.90))
                c_o = trunk_center(zb)
                # Irregular snapped lengths (short broken stubs mixed with longer drooping skeletal arms!)
                snapped = rng.random() < 0.42
                b_len = crown_width * (1.0 - tf * 0.78) * (float(rng.uniform(0.22, 0.48)) if snapped else float(rng.uniform(0.65, 1.15)))
                fwd_xy = Vector((math.cos(az), math.sin(az), 0.0))
                side_xy = Vector((-fwd_xy.y, fwd_xy.x, 0.0))
                droop = b_len * float(rng.uniform(0.18, 0.52)) * (1.0 - 0.6 * tf)
                kink = b_len * float(rng.uniform(-0.18, 0.18))
                p_limb = [
                    c_o,
                    c_o + fwd_xy * (b_len * 0.36) + side_xy * (kink * 0.4) - Vector((0, 0, droop * 0.42)),
                    c_o + fwd_xy * (b_len * 0.72) + side_xy * kink - Vector((0, 0, droop * 0.85)),
                    c_o + fwd_xy * b_len + side_xy * (kink * 0.7) - Vector((0, 0, droop * (0.72 if not snapped else 0.95))),
                ]
                r0 = max(0.0014, 0.0044 * (1.0 - 0.62 * tf))
                add_tapered_tube(bm, uv_lay, col_lay, p_limb, [r0, r0 * 0.68, r0 * 0.40, 0.0009], 4,
                                 [(zb**1.6, 0.48, 0.52 + 0.40 * zb, -1.0)] * 4)
                # Occasional crooked bare sub-twig forks
                if not snapped and b_len > 0.08:
                    for sgn in (-1.0, 1.0):
                        if rng.random() < 0.55:
                            continue
                        sub_d = (Matrix.Rotation(sgn * float(rng.uniform(0.45, 0.95)), 3, 'Z') @ (p_limb[2] - p_limb[1]).normalized() + Vector((0, 0, float(rng.uniform(-0.35, 0.20))))).normalized()
                        sub_l = b_len * float(rng.uniform(0.28, 0.48))
                        add_tapered_tube(bm, uv_lay, col_lay, [p_limb[1], p_limb[1] + sub_d * (sub_l * 0.5), p_limb[1] + sub_d * sub_l],
                                         [r0 * 0.45, r0 * 0.28, 0.0007], 4, [(zb**1.6, 0.50, 0.55, -1.0)] * 3)
                # Tiny dying dried-russet needle wisp on ~12% of upper-mid branches (hyper-authentic dying spruce!)
                if (0.45 < tf < 0.85) and (not snapped) and (rng.random() < 0.14):
                    t_dir = (p_limb[-1] - p_limb[-2]).normalized()
                    add_branchlet_cluster(p_limb[-2], t_dir, 0.055, 0.036, float(rng.uniform(-0.5, 0.5)), zb, 0.8, 0.44, (0.0, 52.0))
        export_bmesh_hmesh(bm, dst, bake_voxel_ao=True)
        return bm

    # 2. Bare dead lower understory snags strictly below crown_start (more exposed snags on worn trees!)
    n_dead_low = 7 if is_worn else 3
    for _ in range(n_dead_low):
        zh = float(rng.uniform(max(0.06, crown_start - 0.12), crown_start + (0.08 if is_worn else 0.0)))
        az = float(rng.uniform(0.0, 6.283))
        c0 = trunk_center(zh)
        d0 = Vector((math.cos(az), math.sin(az), float(rng.uniform(-0.28, 0.04)))).normalized()
        L_d = crown_width * float(rng.uniform(0.28, 0.58 if is_worn else 0.45))
        add_tapered_tube(bm, uv_lay, col_lay, [c0, c0 + d0 * (L_d * 0.55) - Vector((0, 0, L_d * 0.09)), c0 + d0 * L_d],
                         [0.0034, 0.0019, 0.0008], 4, [(zh**1.6, 0.36, 0.34, -1.0)] * 3)

    # 3. Dense, Plush, Volumetric 3D Multi-Order Branching Whorls with Strong Organic Asymmetric Variability!
    az_cursor = float(rng.uniform(0.0, 6.283))
    wind_flag_az = float(rng.uniform(0.0, 6.283))  # prevailing Highland wind direction for subtle crown flagging
    for ti in range(n_tiers):
        tf = ti / max(n_tiers - 1, 1)
        zh = crown_start + tf * ((0.90 if is_worn else 0.955) - crown_start)
        # Worn trees occasionally skip entire wind-scoured mid-crown whorls for authentic ragged gaps!
        if is_worn and (0.20 < tf < 0.80) and (rng.random() < 0.22):
            continue
        env_pow = 0.72 if is_broad else (0.94 if variant == "slender" else (0.76 if is_young else 0.80))
        env = ((1.0 - tf * 0.89) ** env_pow) * (0.82 + 0.34 * math.sin(tf * math.pi * 0.88 + 0.25))
        tier_jit = float(rng.uniform(0.68, 1.24)) if is_worn else float(rng.uniform(0.80, 1.18))
        n_b = int(round((6.6 if is_hero_close else (4.6 if is_worn else 5.8)) - 2.0 * tf))
        n_b = max(3, min(7, n_b))
        az_cursor += 2.39996

        for bi in range(n_b):
            if is_worn and rng.random() < 0.26:
                continue  # asymmetric wind-damaged branch loss!
            az = az_cursor + (bi / n_b) * 2.0 * math.pi + float(rng.uniform(-0.34, 0.34))
            zb = float(np.clip(zh + float(rng.uniform(-0.018, 0.018)), crown_start * 0.88, 0.96))
            c_o = trunk_center(zb)
            # Subtle prevailing wind-flagging asymmetry (windward side slightly shorter, leeward longer!)
            flag_mul = 1.0 + (0.26 if is_worn else 0.14) * math.cos(az - wind_flag_az)
            b_len = max(0.048, crown_width * env * tier_jit * flag_mul * float(rng.uniform(0.76, 1.18)))

            fwd_xy = Vector((math.cos(az), math.sin(az), 0.0))
            side_xy = Vector((-fwd_xy.y, fwd_xy.x, 0.0))
            droop_m = b_len * ((0.44 if is_broad else 0.36) * (1.0 - tf) - 0.24 * (tf ** 1.25)) * float(rng.uniform(0.80, 1.20))
            tip_up  = b_len * (0.20 * (1.0 - tf) + 0.18 * tf)
            lat_bend = b_len * float(rng.uniform(-0.12, 0.12))
            p_limb = []
            for k in range(4):
                su = k / 3.0
                dz = -droop_m * (su ** 1.35) + tip_up * (su ** 2.6)
                p_limb.append(c_o + fwd_xy * (su * b_len) + side_xy * (lat_bend * math.sin(su * math.pi)) + Vector((0, 0, dz)))

            # Occasional completely bare dead branch mixed into lower/mid crown of worn/normal trees!
            branch_is_dead = (is_worn and rng.random() < 0.24) or (tf < 0.28 and rng.random() < 0.10)
            if is_hero_close or is_worn or branch_is_dead or (tf < 0.65 and b_len > 0.095):
                r_limb = max(0.0014, 0.0040 * (1.0 - 0.65 * tf))
                add_tapered_tube(
                    bm, uv_lay, col_lay, p_limb,
                    [r_limb, r_limb * 0.65, r_limb * 0.36, 0.0008],
                    4, [(zb**1.6, 0.26 + 0.24 * (k / 3.0), 0.28 + 0.45 * zb, -1.0) for k in range(4)],
                )
            if branch_is_dead:
                continue

            n_nodes = max(2, int(round(b_len / (0.044 if is_hero_close else (0.064 if is_worn else 0.056)))))
            n_nodes = min(5 if is_hero_close else 4, n_nodes)
            is_worn_limb = (is_worn and rng.random() < 0.48) or (tf < 0.28 and rng.random() < 0.18)
            base_tint = float(rng.uniform(0.46, 0.60)) if is_worn_limb else float(rng.uniform(0.74, 1.14))
            rolls_3d = (0.0, 54.0, -52.0) if is_hero_close else (0.0, 48.0, -46.0)
            rolls_2d = (0.0, 56.0)

            for ni in range(n_nodes):
                sf = 0.18 + (ni / max(n_nodes - 1, 1)) * 0.72
                idx_f = sf * 3.0
                i0 = min(2, int(idx_f))
                fr = idx_f - i0
                p_n = p_limb[i0] * (1.0 - fr) + p_limb[i0 + 1] * fr
                t_dir = (p_limb[i0 + 1] - p_limb[i0]).normalized()

                for sgn in (-1.0, 1.0):
                    if is_worn and rng.random() < 0.22:
                        continue
                    fork_yaw = sgn * float(rng.uniform(0.42, 0.85))
                    drape_z = float(rng.uniform(-0.42, -0.05)) if tf < 0.72 else float(rng.uniform(-0.05, 0.28))
                    sh_dir = (Matrix.Rotation(fork_yaw, 3, 'Z') @ t_dir + Vector((0, 0, drape_z))).normalized()
                    sh_len = float(rng.uniform(0.072, 0.110)) * (0.98 - 0.30 * tf) * (1.04 - 0.20 * sf)
                    sh_wid = sh_len * float(rng.uniform(0.68, 0.86))
                    r_use = rolls_3d if (is_hero_close or ni % 2 == 0) else rolls_2d
                    add_branchlet_cluster(
                        p_n - t_dir * 0.008, sh_dir, sh_len, sh_wid,
                        sgn * float(rng.uniform(0.18, 0.52)), zb, sf,
                        base_tint * float(rng.uniform(0.86, 1.10)), r_use,
                    )

                if is_hero_close or (not is_worn and (ni == 0 or ni == n_nodes - 1)):
                    top_dir = (t_dir + Vector((0, 0, float(rng.uniform(-0.14, 0.14))))).normalized()
                    sh_len = float(rng.uniform(0.068, 0.100)) * (0.96 - 0.26 * tf)
                    add_branchlet_cluster(
                        p_n + Vector((0, 0, 0.003)), top_dir, sh_len, sh_len * 0.76,
                        float(rng.uniform(-0.22, 0.22)), zb, sf, base_tint * 1.04, rolls_2d,
                    )

            tip_t = (p_limb[-1] - p_limb[-2]).normalized()
            tip_len = float(rng.uniform(0.066, 0.102)) * (0.98 - 0.32 * tf)
            add_branchlet_cluster(
                p_limb[-2] * 0.35 + p_limb[-1] * 0.65, (tip_t + Vector((0, 0, 0.10))).normalized(),
                tip_len, tip_len * 0.76, float(rng.uniform(-0.25, 0.25)), zb, 1.0, base_tint * 1.08, rolls_3d,
            )

    # 4. Varied Apical Leader Spire:
    #    - 'worn': storm-blunted crooked top with a bare dead spike poking slightly out!
    #    - 'broad': slightly fuller irregular ragged peak
    #    - 'normal'/'slender'/'young': crisp razor-pointed Scottish Sitka spire!
    if is_worn:
        c_top = trunk_center(0.88)
        # Bare weathered snapped leader spike at crown top!
        add_tapered_tube(bm, uv_lay, col_lay, [c_top, c_top + Vector((0.012, -0.008, 0.075))], [0.0024, 0.0009], 4, [(0.95, 0.50, 0.85, -1.0)] * 2)
        for k_sp in range(3):
            az_s = k_sp * 2.1 + float(rng.uniform(-0.4, 0.4))
            d_sp = Vector((math.cos(az_s) * 0.55, math.sin(az_s) * 0.55, 0.65)).normalized()
            add_branchlet_cluster(trunk_center(0.85), d_sp, 0.072, 0.044, az_s, 0.88, 1.0, 0.62, (0.0, 52.0))
    else:
        for z_sp, len_sp, wid_mul, elev_sp, n_sp in (
            (0.87, 0.086, 0.64, 0.42, 4),
            (0.915, 0.072, 0.54, 0.62, 4),
            (0.955, 0.058, 0.44, 0.82, 3),
        ):
            c_sp = trunk_center(z_sp)
            for k_sp in range(n_sp):
                az_s = k_sp * (2.0 * math.pi / n_sp) + z_sp * 11.0 + float(rng.uniform(-0.24, 0.24))
                d_sp = Vector((math.cos(az_s) * (1.0 - elev_sp), math.sin(az_s) * (1.0 - elev_sp), elev_sp)).normalized()
                add_branchlet_cluster(c_sp, d_sp, len_sp, len_sp * wid_mul, az_s, z_sp, 1.0, 1.04, (0.0, 56.0))
        tilt_sp = Vector((float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.08, 0.08)), 1.0)).normalized()
        add_branchlet_cluster(trunk_center(0.97), tilt_sp, 0.068, 0.034, float(rng.uniform(0, 3.14)), 0.99, 1.0, 1.08, (0.0, 60.0, -60.0))

    export_bmesh_hmesh(bm, dst, bake_voxel_ao=True)
    return bm


# ---------------------------------------------------------------------------
# 2. HERO WINTER-BARE SCOTTISH SILVER BIRCH (Deeply Grounded, Razor-Slender!)
# ---------------------------------------------------------------------------
def build_silver_birch_archetype(seed: int, slimness: float, dst: Path):
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    col_lay = bm.loops.layers.float_color.new("Col")

    # Deeply rooted sinuous white birch trunk (extends to z = -0.35 below base -> ZERO floating bases!)
    n_seg = 24
    sw_x = float(rng.uniform(-0.026, 0.026))
    sw_y = float(rng.uniform(-0.020, 0.020))
    ph1 = float(rng.uniform(0.0, 6.28))
    ph2 = float(rng.uniform(0.0, 6.28))
    pts, rads, cols = [], [], []
    for k in range(n_seg + 1):
        s = k / n_seg
        z = -0.35 + s * 1.34
        zh = max(0.0, z)
        px = sw_x * zh + 0.013 * math.sin(zh * math.pi * 1.45 + ph1) * zh
        py = sw_y * zh + 0.010 * math.cos(zh * math.pi * 1.20 + ph2) * zh
        pts.append(Vector((px, py, z)))
        r_here = slimness * 0.0062 * ((1.0 - min(zh, 0.99) * 0.86) ** 1.05) * (1.28 if z < 0.05 else 1.0)
        rads.append(max(0.0009, r_here))
        dark_base = float(np.clip(1.0 - zh / 0.28, 0.0, 1.0) ** 1.25)
        cols.append((dark_base, 0.55 + 0.42 * zh, float(zh ** 1.65), 0.0))
    add_tapered_tube(bm, uv_lay, col_lay, pts, rads, 8, cols, v_scale=18.0)

    def birch_branch(p0: Vector, d0: Vector, length_m: float, r0: float, r1: float, depth: int, b_seed: int):
        br = np.random.default_rng(b_seed)
        segs = 7 if depth == 0 else (5 if depth == 1 else 3)
        n_rad = 5 if depth == 0 else 4
        cur_p, cur_d = p0.copy(), d0.normalized()
        up_r = Vector((0, 0, 1))
        b_pts, b_rads, b_cols = [cur_p.copy()], [r0], []
        is_dark = 0.0 if depth == 0 else (0.78 if depth == 1 else 1.0)
        b_cols.append((0.0, 0.68, min(1.0, max(0.0, cur_p.z) ** 1.5), is_dark))
        for k in range(1, segs + 1):
            t = k / segs
            side_r = up_r.cross(cur_d)
            if side_r.length < 1e-4:
                side_r = Vector((1, 0, 0))
            side_r.normalize()
            cur_d += side_r * float(br.uniform(-0.15, 0.15))
            cur_d.z += (0.14 if depth == 0 else (-0.12 if depth == 2 else 0.03)) * t
            cur_d.normalize()
            cur_p = cur_p + cur_d * (length_m / segs)
            b_pts.append(cur_p.copy())
            b_rads.append(max(0.00045, r0 * (1.0 - t) + r1 * t))
            b_cols.append((0.0, 0.72 + 0.25 * t, min(1.0, (max(0.0, cur_p.z) ** 1.55) + 0.10 * t), is_dark))
        add_tapered_tube(bm, uv_lay, col_lay, b_pts, b_rads, n_rad, b_cols, v_scale=14.0)
        if depth < 2 and length_m > 0.040:
            n_sub = 3 if depth == 0 else 2
            for si in range(n_sub):
                fk = max(1, min(segs - 1, int(segs * (0.35 + si * 0.28 + float(br.uniform(-0.06, 0.06))))))
                sp = b_pts[fk]
                sd = (b_pts[min(segs, fk + 1)] - b_pts[max(0, fk - 1)]).normalized()
                yaw_o = float(br.choice([-1.0, 1.0]) * br.uniform(0.30, 0.72))
                sub_d = (Matrix.Rotation(yaw_o, 3, 'Z') @ sd + Vector((0, 0, float(br.uniform(-0.08, 0.36))))).normalized()
                birch_branch(sp, sub_d, length_m * float(br.uniform(0.42, 0.64)), b_rads[fk] * 0.68, max(0.00045, b_rads[fk] * 0.20), depth + 1, b_seed * 19 + si * 7 + fk)

    n_limbs = 12
    az_c = float(rng.uniform(0.0, 6.283))
    for li in range(n_limbs):
        tf = li / (n_limbs - 1)
        zh = 0.42 + tf * 0.54
        fk = min(n_seg - 1, max(1, int((zh + 0.35) / 1.34 * n_seg)))
        p_o, r_tr = pts[fk], rads[fk]
        az_c += 2.39996
        az = az_c + float(rng.uniform(-0.32, 0.32))
        elev = math.radians(float(rng.uniform(28.0, 62.0)))
        d0 = Vector((math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev))).normalized()
        L_b = (0.12 + 0.09 * math.sin(tf * math.pi * 0.90)) * float(rng.uniform(0.68, 1.24))
        birch_branch(p_o, d0, L_b, max(0.0010, r_tr * 0.46), 0.0006, 0, seed * 31 + li * 13)

    for ka in range(3):
        az = ka * 2.1 + float(rng.uniform(-0.3, 0.3))
        d_top = Vector((math.cos(az) * 0.30, math.sin(az) * 0.30, 0.95)).normalized()
        birch_branch(pts[-2], d_top, float(rng.uniform(0.08, 0.14)), 0.0010, 0.00045, 1, seed * 73 + ka * 11)

    export_bmesh_hmesh(bm, dst)
    return bm


def build_winter_sapling_archetype(seed: int, dst: Path):
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    col_lay = bm.loops.layers.float_color.new("Col")

    def grow_twig(p0: Vector, d0: Vector, L: float, r0: float, r1: float, depth: int, s_id: int):
        br = np.random.default_rng(s_id)
        segs = 6 if depth == 0 else (4 if depth == 1 else 2)
        n_rad = 5 if depth == 0 else 4
        cur_p, cur_d = p0.copy(), d0.normalized()
        up_r = Vector((0, 0, 1))
        pts_t, rads_t, cols_t = [cur_p.copy()], [r0], [(0.5, 0.65, max(0.0, cur_p.z)**1.5, 1.0)]
        for k in range(1, segs + 1):
            t = k / segs
            sr = up_r.cross(cur_d)
            if sr.length < 1e-4:
                sr = Vector((1, 0, 0))
            sr.normalize()
            cur_d += sr * float(br.uniform(-0.18, 0.18))
            cur_d.z += 0.14 * t
            cur_d.normalize()
            cur_p = cur_p + cur_d * (L / segs)
            pts_t.append(cur_p.copy())
            rads_t.append(max(0.0008, r0 * (1 - t) + r1 * t))
            cols_t.append((0.35, 0.72 + 0.25 * t, min(1.0, max(0.0, cur_p.z)**1.5 + 0.1 * t), 1.0))
        add_tapered_tube(bm, uv_lay, col_lay, pts_t, rads_t, n_rad, cols_t, v_scale=8.0)
        if depth < 2 and L > 0.08:
            n_f = 4 if depth == 0 else 2
            for fi in range(n_f):
                fk = max(1, min(segs - 1, int(segs * (0.28 + fi * (0.64 / max(n_f - 1, 1))))))
                sd = (pts_t[min(segs, fk + 1)] - pts_t[max(0, fk - 1)]).normalized()
                yo = float(br.choice([-1.0, 1.0]) * br.uniform(0.38, 0.88))
                nd = (Matrix.Rotation(yo, 3, 'Z') @ sd + Vector((0, 0, float(br.uniform(0.08, 0.42))))).normalized()
                grow_twig(pts_t[fk], nd, L * float(br.uniform(0.36, 0.56)), rads_t[fk] * 0.72, 0.0008, depth + 1, s_id * 23 + fi * 11 + fk)

    for si in range(3):
        az = si * 2.1 + float(rng.uniform(-0.3, 0.3))
        lean = float(rng.uniform(0.06, 0.22)) if si > 0 else 0.04
        d0 = Vector((math.cos(az) * lean, math.sin(az) * lean, 1.0)).normalized()
        grow_twig(Vector((math.cos(az) * 0.015, math.sin(az) * 0.015, -0.25)), d0, float(rng.uniform(0.78, 1.04)), 0.009, 0.0014, 0, seed * 41 + si * 17)

    export_bmesh_hmesh(bm, dst)
    return bm


# ---------------------------------------------------------------------------
# 3. CURATED, 2X-SPARSER, TOPOGRAPHY-GROUNDED PLATE-FAITHFUL FOREST (~46 SITKAS!)
# ---------------------------------------------------------------------------
def build_plate_forest_instances(sample_z, point_at_y):
    rng = np.random.default_rng(907)
    sitka_insts = []
    birch_insts = []
    sapling_insts = []

    def in_cottage_clearance(wx: float, wy: float) -> bool:
        """Keep a generous tidy clearance buffer around the stone cottage & mossy tin workshop!"""
        return (-2.2 <= wx <= 11.6) and (11.5 <= wy <= 25.2)

    def place_on_terrain(lst, arch_idx: int, u: float, y_depth: float, height_m: float,
                         w_scale_mul: float = 1.0, tilt_deg: float = 0.0, tilt_az: float = 0.0,
                         tint_rgb=(1.0, 1.0, 1.0), mist_bias: float = 0.0, z_sink: float = 0.6):
        """Place tree strictly grounded ON the real 3D topography (sample_z), NEVER floating in mid-air!"""
        p_xy = point_at_y(u, 0.50, y_depth)
        wx, wy = float(p_xy[0]), float(p_xy[1])
        if in_cottage_clearance(wx, wy):
            return
        gz = sample_z(wx, wy) - z_sink
        lst.append({
            "arch": arch_idx,
            "pos": [round(wx, 3), round(wy, 3), round(gz, 3)],
            "height": round(height_m * float(rng.uniform(0.94, 1.06)), 3),
            "wScale": round(w_scale_mul * float(rng.uniform(0.90, 1.12)), 3),
            "yaw": round(float(rng.uniform(0.0, 6.283)), 3),
            "tilt": round(math.radians(tilt_deg), 4),
            "tiltAz": round(tilt_az, 3),
            "phase": round(float(rng.uniform(0.0, 6.283)), 3),
            "tint": [round(tint_rgb[0] * float(rng.uniform(0.88, 1.12)), 3),
                     round(tint_rgb[1] * float(rng.uniform(0.88, 1.12)), 3),
                     round(tint_rgb[2] * float(rng.uniform(0.88, 1.12)), 3)],
            "mistBias": round(mist_bias, 3),
        })

    # Archetype indices:
    #   0 = Hero Close Emerald | 1 = Slender Spire | 2 = Broad Mature
    #   3 = Worn / Wind-Flagged / Broken-Top | 4 = Short Young Bushy | 5 = Standing Dead Skeletal Snag!

    # --- 1. HERO CLOSE FAR-RIGHT SITKA WING (5 lush close trees strictly outside workshop, ZERO slope clipping!) ---
    hero_right_wing = [
        (0, 0.985, 14.5, 13.5, 1.00,  1.2, 0.50),  # close emerald Sitka framing far-right edge!
        (0, 1.030, 17.5, 15.0, 1.05, -0.8, 0.50),
        (0, 0.950, 21.5, 14.8, 0.98,  1.5, 0.45),
        (4, 0.848, 25.8, 11.8, 1.15, -1.0, 0.35),  # dense young emerald Sitka cleanly behind right workshop!
        (4, 0.778, 26.8, 11.2, 1.18,  1.8, 0.30),  # lush low-boughed Sitka filling gap right behind workshop eave!
    ]
    for arch, u, yd, hm, ws, tdeg, zs in hero_right_wing:
        place_on_terrain(sitka_insts, arch, u, yd, hm, w_scale_mul=ws, tilt_deg=tdeg, tilt_az=float(rng.uniform(0, 6.28)), tint_rgb=(0.90, 1.04, 0.92), mist_bias=-0.10, z_sink=zs)

    # --- 2. HERO RIGHT-SIDE TOWERING SITKA BACKDROP (diverse mix of spires, broad crowns, worn & 2 dead snags!) ---
    right_hill_sitkas = [
        # (arch, u, y_depth, height_m, wScale, tilt_deg)
        (1, 0.725, 31.0, 18.8, 0.98, -1.2),  # ICONIC HERO TALL LONE SITKA SPIRE at u=0.725!
        (3, 0.670, 33.5, 13.2, 0.92,  2.8),  # weathered shorter worn spruce on left flank of right hill
        (5, 0.752, 30.0, 14.8, 0.90, -3.5),  # STANDING DEAD SNAG peeking gracefully near birches!
        (2, 0.785, 31.5, 16.8, 1.12,  1.0),  # broad full-crowned mature Sitka
        (1, 0.822, 30.5, 18.8, 0.94, -0.8),
        (4, 0.855, 29.0, 10.6, 1.15,  2.2),  # shorter young understory spruce breaking up right skirt!
        (2, 0.885, 30.0, 19.2, 1.08, -1.4),
        (3, 0.925, 29.5, 15.6, 0.88,  3.2),  # wind-flagged worn Sitka
        (1, 0.968, 29.0, 18.6, 1.02, -0.5),
        # Second deeper row on right ridge for solid atmospheric depth behind the silver birches
        (2, 0.700, 38.5, 17.4, 1.08,  1.6),
        (1, 0.768, 38.5, 18.0, 0.96, -1.8),
        (5, 0.828, 36.5, 16.5, 0.95,  4.0),  # distant skeletal dead snag silhouette in mist!
        (2, 0.875, 37.0, 18.6, 1.12, -1.2),
        (1, 0.945, 36.5, 18.2, 1.00,  0.8),
        (3, 0.625, 35.5, 13.4, 0.94, -2.5),  # worn transitional Sitka stepping down toward center valley
    ]
    for arch, u, yd, hm, ws, tdeg in right_hill_sitkas:
        tint = (0.98, 0.95, 0.90) if arch in (3, 5) else (0.94, 1.02, 1.00)
        place_on_terrain(sitka_insts, arch, u, yd, hm, w_scale_mul=ws, tilt_deg=tdeg, tilt_az=float(rng.uniform(0, 6.28)), tint_rgb=tint, mist_bias=0.04 if yd < 34 else 0.14)

    # --- 3. LOWERED LEFT-CENTER MISTY VALLEY FOREST (cohesive, lush, richly varied treeline filling the red band!) ---
    # Mix of slender spires (1), broad mature (2), worn/broken-top (3), compact young (4) & standing dead snags (5)!
    left_center_spruces = [
        # (arch, u, y_depth, height_m, wScale, tilt_deg)
        # Front misty valley row (y = 31..36m -> cohesive, overlapping dark woodland base with organic variety!)
        (2, 0.05, 32.0, 13.8, 1.14,  1.6),
        (1, 0.10, 32.5, 13.4, 0.98, -1.8),
        (4, 0.14, 31.5, 10.2, 1.18,  2.0),  # shorter young understory spruce
        (2, 0.18, 33.0, 14.0, 1.12, -1.0),
        (3, 0.22, 33.5, 12.6, 0.94, -3.0),  # weathered worn spruce
        (5, 0.25, 32.5, 12.8, 0.92,  3.8),  # STANDING DEAD SNAG nestled among live crowns!
        (1, 0.28, 33.5, 14.2, 0.96,  1.2),
        (2, 0.32, 34.0, 14.0, 1.14, -1.4),
        (4, 0.35, 33.0, 10.6, 1.16,  2.2),  # compact young conifer filling lower skirt
        (2, 0.38, 34.0, 13.8, 1.12, -1.6),  # fuller spruce right before utility pole (kills barren gap!)
        (3, 0.405, 34.5, 12.8, 0.94,  2.6),  # worn spruce bridging cleanly to pole!
        # Behind utility pole & stone chimney (u=0.43..0.59 -> full varied treeline rising smoothly to right ridge!)
        (1, 0.435, 35.0, 14.0, 0.98,  1.2),  # slender spire rising cleanly behind pole top!
        (2, 0.465, 35.5, 13.8, 1.12, -1.5),  # broad mature conifer right of pole!
        (3, 0.495, 35.0, 13.0, 0.96,  2.8),  # worn asymmetric spruce behind chimney
        (1, 0.525, 35.5, 14.2, 0.98, -1.2),  # crisp pointed Sitka behind chimney/slate roof!
        (5, 0.550, 34.0, 13.2, 0.92, -3.5),  # STANDING DEAD SNAG behind slate roof!
        (2, 0.580, 35.0, 14.6, 1.12,  1.4),
        # Back deeper misty valley row (y = 41..47m -> soft layered distant conifer skyline!)
        (1, 0.08, 42.0, 14.6, 1.02, -1.5),
        (2, 0.14, 42.5, 14.8, 1.12,  1.8),
        (3, 0.20, 43.0, 13.4, 0.92, -2.4),  # shorter worn distant spruce
        (2, 0.26, 43.5, 14.8, 1.14, -0.8),
        (1, 0.32, 43.0, 14.6, 0.96,  1.6),
        (2, 0.37, 43.5, 14.8, 1.12, -1.2),  # lush distant backing right left of pole!
        (5, 0.41, 42.5, 13.8, 0.94,  3.2),  # misty distant dead snag!
        (2, 0.45, 44.5, 14.8, 1.12,  1.0),
        (1, 0.50, 45.0, 14.6, 0.98, -1.8),  # lush distant backing right behind chimney!
        (3, 0.54, 45.5, 13.6, 0.92,  2.4),  # worn distant conifer
        (1, 0.58, 44.5, 15.0, 0.98,  1.5),
        (2, 0.64, 42.5, 15.8, 1.12, -1.0),
        # Staggered organic mid-valley fillers (eliminates every barren hole while keeping rich depth & texture!)
        (3, 0.12, 37.5, 13.2, 0.96,  2.2),
        (2, 0.19, 38.0, 13.8, 1.10, -1.8),
        (1, 0.24, 38.5, 14.0, 0.96,  2.4),
        (2, 0.30, 38.0, 14.2, 1.12, -1.6),
        (3, 0.35, 38.5, 13.2, 0.94,  2.6),
        (1, 0.395, 38.5, 13.8, 0.98, -1.2),
        (2, 0.48, 39.5, 14.4, 1.10,  1.2),
        (3, 0.525, 39.0, 13.4, 0.94, -2.2),
        (2, 0.56, 39.5, 14.4, 1.10,  1.6),
        (4, 0.61, 39.0, 11.2, 1.14, -1.4),
    ]
    for arch, u, yd, hm, ws, tdeg in left_center_spruces:
        m_b = 0.06 if yd < 37 else (0.14 if yd < 42 else 0.24)
        tint = (1.02, 0.94, 0.86) if arch == 3 else ((0.95, 0.95, 0.98) if arch == 5 else (0.92, 1.00, 1.02))
        place_on_terrain(sitka_insts, arch, u + float(rng.uniform(-0.010, 0.010)), yd, hm, w_scale_mul=ws, tilt_deg=tdeg, tilt_az=float(rng.uniform(0, 6.28)), tint_rgb=tint, mist_bias=m_b)

    # --- 4. HERO WHITE-BARKED SCOTTISH SILVER BIRCHES (EXACT 7 iconic birches!) ---
    hero_birches = [
        (0, 0.668, 28.0, 15.5,  1.2, 0.4, 0.96),
        (1, 0.722, 26.2, 16.2, -1.2, 0.0, 1.00),
        (0, 0.798, 26.8, 16.0,  0.8, 0.2, 0.96),
        (1, 0.858, 25.5, 17.5, -1.0, 0.0, 1.04),
        (0, 0.878, 25.8, 17.2,  2.2, 0.0, 1.02),
        (1, 0.916, 25.2, 16.4,  5.2, 0.0, 0.96),
        (0, 0.942, 26.0, 15.8,  3.8, 0.0, 0.92),
    ]
    for arch, u, yd, hm, tdeg, taz, ws in hero_birches:
        place_on_terrain(birch_insts, arch, u, yd, hm, w_scale_mul=ws, tilt_deg=tdeg, tilt_az=taz, tint_rgb=(1.0, 1.0, 1.0), mist_bias=-0.04, z_sink=1.4)

    # --- 5. 3 DELICATE BARE WINTER VALLEY SAPLINGS (pulled cleanly behind workshop roof eave!) ---
    for u, yd, hm in [(0.372, 24.0, 5.8), (0.260, 26.0, 6.4), (0.815, 29.0, 6.2)]:
        place_on_terrain(sapling_insts, 0, u, yd, hm, w_scale_mul=1.10, tint_rgb=(0.95, 0.96, 1.0), mist_bias=0.02, z_sink=0.8)

    return sitka_insts, birch_insts, sapling_insts


def main():
    print("=== Blender 5.2 Volumetric True-Scale Diverse Opposite-Ridge Forest Builder ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection

    meta, sample_z, point_at_y = load_terrain_and_camera()

    # Build 6 truly distinct Scottish Highland Sitka & Dead-Snag archetypes (ZERO repetitive twin trees!)
    specs = [
        ("sitka_tall_A", 501, 0.29, 0.07, 19, True,  "normal",  (-9.0, 0.0, 0.0)),  # 0: Close hero emerald Sitka
        ("sitka_tall_B", 607, 0.23, 0.16, 16, False, "slender", (-6.0, 0.0, 0.0)),  # 1: Slender Scottish forestry spire
        ("sitka_tall_C", 719, 0.31, 0.12, 17, False, "broad",   (-3.0, 0.0, 0.0)),  # 2: Broad mature heavy-boughed Sitka
        ("sitka_tall_D", 823, 0.26, 0.22, 14, False, "worn",    ( 0.0, 0.0, 0.0)),  # 3: Worn / wind-flagged / broken-top Sitka!
        ("sitka_tall_E", 937, 0.32, 0.08, 13, False, "young",   ( 3.0, 0.0, 0.0)),  # 4: Short compact young bushy Sitka!
        ("sitka_tall_F", 1049, 0.22, 0.18, 14, False, "dead",   ( 6.0, 0.0, 0.0)),  # 5: Standing dead skeletal Sitka snag!
    ]
    for name, sd, cw, cs, nt, hero, var, off in specs:
        bm = build_volumetric_sitka_spruce(sd, crown_width=cw, crown_start=cs, n_tiers=nt, is_hero_close=hero, dst=OUT_DIR / f"{name}.hmesh", variant=var)
        bmesh_to_blender_obj(bm, name, col, offset=off)

    # Hero Scottish Silver Birches (A & B)
    for name, sd, slim, off in [
        ("silver_birch_A", 811, 1.00, (9.0, 0.0, 0.0)),
        ("silver_birch_B", 919, 0.88, (11.5, 0.0, 0.0)),
    ]:
        bm = build_silver_birch_archetype(sd, slim, OUT_DIR / f"{name}.hmesh")
        bmesh_to_blender_obj(bm, name, col, offset=off)

    bm_sap = build_winter_sapling_archetype(1013, OUT_DIR / "winter_sapling.hmesh")
    bmesh_to_blender_obj(bm_sap, "winter_sapling", col, offset=(14.0, 0.0, 0.0))

    sitka_insts, birch_insts, sapling_insts = build_plate_forest_instances(sample_z, point_at_y)
    manifest = {
        "sitka_meshes": [s[0] + ".hmesh" for s in specs],
        "birch_meshes": ["silver_birch_A.hmesh", "silver_birch_B.hmesh"],
        "sapling_meshes": ["winter_sapling.hmesh"],
        "sitka": sitka_insts,
        "birch": birch_insts,
        "sapling": sapling_insts,
    }
    out_json = OUT_DIR / "opposite_forest_instances.json"
    out_json.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  Exported {out_json.name:28s}: {len(sitka_insts)} diverse Sitkas (6 archetypes incl. worn, young & dead snags!) + {len(birch_insts)} birches + {len(sapling_insts)} saplings!")

    blend_path = BLEND_DIR / "scene03_opposite_forest.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved Blender 5.2 project: {blend_path}")


if __name__ == "__main__":
    main()
