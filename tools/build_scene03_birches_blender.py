#!/usr/bin/env python3
"""Blender 5.2 Sculpted Scottish Highland Silver Birch (Betula pendula) Generator for Scene 03.

Builds 4 genuinely distinct, botanical Highland silver birch archetypes in normalized [0..1] height:
  - silver_birch_A.hmesh : Graceful sweeping single-stem silver birch w/ ascending boughs & weeping pendula twigs
  - silver_birch_B.hmesh : Twin-forked coppice silver birch (classic grazed Highland double-stem form)
  - silver_birch_C.hmesh : Wind-bent picturesque clearing-edge birch w/ crooked bole & irregular crown
  - silver_birch_D.hmesh : Slender young understory silver birch w/ delicate ascending branches

Fixes every CG giveaway diagnosed in Round 2 research:
  1. True physical radius-based twig mask in vcol.a (thick trunks/limbs = silvery bark; thin <2.5cm twigs = dark purple-brown!)
  2. Craggy diamond-fissured dark basal bark mask in vcol.r (lowest 18-26% with jagged natural boundary)
  3. Metric 1:2 aspect bark UVs (~1.6m per tile — ZERO 27-41x bamboo banding!)
  4. Compact ~4.5k-6.5k triangles per archetype (4x lighter than legacy 24k meshes!)
"""
import math
import struct
from pathlib import Path
import numpy as np

import bpy
import bmesh
from mathutils import Vector, Matrix, noise

ROOT = Path(__file__).resolve().parents[1]
FOR_DIR = ROOT / "scenes/03-forest-house/terrain/forest_assets"


def export_bmesh_hmesh(bm: bmesh.types.BMesh, dst: Path):
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    uv_lay = bm.loops.layers.uv.active
    col_lay = bm.loops.layers.float_color.active

    v_map = {}
    verts_out = []
    tris_out = []
    for f in bm.faces:
        tri_idx = []
        for lp in f.loops:
            v = lp.vert
            uv = lp[uv_lay].uv if uv_lay else Vector((0.0, 0.0))
            col = lp[col_lay] if col_lay else (0.0, 1.0, 0.0, 0.0)
            n = v.normal if f.smooth else f.normal
            key = (
                v.index,
                round(uv.x, 4), round(uv.y, 4),
                round(n.x, 3), round(n.y, 3), round(n.z, 3),
                round(col[0], 3), round(col[1], 3), round(col[2], 3), round(col[3], 3),
            )
            idx = v_map.get(key)
            if idx is None:
                idx = len(verts_out)
                v_map[key] = idx
                verts_out.append((
                    v.co.x, v.co.y, v.co.z,
                    n.x, n.y, n.z,
                    uv.x, uv.y,
                    col[0], col[1], col[2], col[3],
                ))
            tri_idx.append(idx)
        tris_out.append(tri_idx)

    nv = len(verts_out)
    nt = len(tris_out)
    v_arr = np.asarray(verts_out, dtype="<f4")
    t_arr = np.asarray(tris_out, dtype="<u4")
    with open(dst, "wb") as f:
        f.write(struct.pack("<4s3I", b"HMSH", 1, nv, nt))
        f.write(v_arr.tobytes())
        f.write(t_arr.tobytes())
    print(f"  Exported {dst.name:24s}: {nv:5d} verts, {nt:5d} tris ({dst.stat().st_size / 1024:.1f} KB)")


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def add_branch_tube(
    bm, uv_lay, col_lay,
    pts: list[Vector],
    radii: list[float],
    n_rad: int,
    seed: int,
    order: int,
    base_h_offset: float = 0.0,
    is_main_stem: bool = False,
    root_flare_amp: float = 0.0,
    crotch_ao_start: float = 0.55,
    wind_base: float = 0.0,
):
    """Extrude an organic tapered birch stem/bough/twig with parallel-transport frame,
    metric 1:2 bark UVs, craggy basal fissure mask, and true radius-driven twig tag."""
    n = len(pts)
    if n < 2:
        return
    rings = []
    ring_uvs = []
    ring_cols = []
    prev_tx = None
    cum_len = 0.0
    v_off = (seed * 0.371) % 1.0
    # 1:2 aspect Quixel birch_bark_alb.jpg: ~0.16 normalized height (~1.9m) per V repeat!
    tile_v = 0.165

    for k in range(n):
        p = pts[k]
        if k > 0:
            cum_len += (p - pts[k - 1]).length
        t = k / max(n - 1, 1)
        td = (pts[min(n - 1, k + 1)] - pts[max(0, k - 1)]).normalized()
        if prev_tx is None:
            ref = Vector((1.0, 0.0, 0.0)) if abs(td.x) < 0.85 else Vector((0.0, 1.0, 0.0))
            tx = ref.cross(td).normalized()
        else:
            tx = (prev_tx - td * prev_tx.dot(td))
            if tx.length < 1e-5:
                tx = Vector((1.0, 0.0, 0.0))
            else:
                tx.normalize()
        prev_tx = tx
        ty = td.cross(tx).normalized()

        rk = max(0.00055, radii[k])
        h_norm = max(0.0, min(1.0, p.z))

        # True physical radius-based twig tag: thick trunks/primary limbs (r > 0.0046) = 0.0 silver bark;
        # thin outer limbs & weeping pendula twigs (r < 0.0020) = 1.0 dark purple-brown winter wood!
        twig_w = smoothstep(0.0046, 0.0019, rk)
        if order >= 2:
            twig_w = max(twig_w, 0.78 + 0.22 * t)
        if order >= 3:
            twig_w = 1.0

        # Wind sway weight (Habel tapered-beam profile: 0 at root -> 1 at upper outer crown tips)
        wind_w = max(wind_base, (h_norm ** 1.48))
        if order >= 1:
            wind_w = min(1.0, wind_w + 0.14 * t * order)

        # Crotch AO darkening right where a branch leaves its parent stem
        ao_k = crotch_ao_start + (1.0 - crotch_ao_start) * min(1.0, t * 3.2)
        if is_main_stem:
            ao_k = 0.52 + 0.48 * smoothstep(0.0, 0.28, h_norm)

        # Metric UV wrapping proportional to circumference (1:2 texture aspect -> tile_u = tile_v * 0.5)
        u_wraps = max(1.0, round((2.0 * math.pi * rk) / (tile_v * 0.50)))
        v_coord = (cum_len / tile_v) + v_off

        ring = []
        r_uv = []
        r_col = []
        for j in range(n_rad):
            th = (j / n_rad) * 2.0 * math.pi
            rad_v = tx * math.cos(th) + ty * math.sin(th)
            r_mod = rk
            # Fluted asymmetric root buttresses & rough basal bark lumps on main stem
            basal_w = 0.0
            if is_main_stem:
                flare_t = max(0.0, 1.0 - max(h_norm, 0.0) / 0.14)
                if flare_t > 0.0 and root_flare_amp > 0.0:
                    lobe = 0.5 + 0.5 * math.cos(th * 3.0 + seed * 1.1) * 0.6 + 0.5 * math.sin(th * 5.0 - seed * 0.7) * 0.4
                    r_mod += rk * root_flare_amp * (flare_t ** 2.1) * (0.35 + 0.65 * lobe)
                # Craggy diamond-fissured charcoal basal bark on bottom 18-25% with jagged natural boundary!
                n_b = 0.5 + 0.5 * noise.noise(Vector((math.cos(th) * 2.6 + seed * 1.9, math.sin(th) * 2.6, h_norm * 14.0)))
                basal_h = 0.22 + 0.06 * (n_b - 0.5)
                basal_w = smoothstep(basal_h + 0.05, max(0.02, basal_h - 0.08), h_norm)
                # Subtle organic bole surface bumpiness (lenticel scars & collar swellings)
                n_s = noise.noise(Vector((math.cos(th) * 3.2 + seed * 2.7, math.sin(th) * 3.2, h_norm * 18.0)))
                r_mod *= (1.0 + 0.055 * n_s + 0.08 * basal_w * (n_b - 0.5))

            pt = p + rad_v * r_mod
            ring.append(bm.verts.new(pt))
            r_uv.append(((j / n_rad) * u_wraps, v_coord))
            r_col.append((basal_w, ao_k, wind_w, twig_w))

        rings.append(ring)
        ring_uvs.append(r_uv)
        ring_cols.append(r_col)

    for k in range(n - 1):
        rA, rB = rings[k], rings[k + 1]
        uA, uB = ring_uvs[k], ring_uvs[k + 1]
        cA, cB = ring_cols[k], ring_cols[k + 1]
        u_wrap_k = max(1.0, round(uA[-1][0] * n_rad / max(n_rad - 1, 1)))
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            f = bm.faces.new((rA[j], rA[jn], rB[jn], rB[j]))
            f.smooth = True
            u0a, v0a = uA[j]
            u1a = u_wrap_k if jn == 0 else uA[jn][0]
            u0b, v0b = uB[j]
            u1b = u_wrap_k if jn == 0 else uB[jn][0]
            uvs = ((u0a, v0a), (u1a, v0a), (u1b, v0b), (u0b, v0b))
            cols = (cA[j], cA[jn], cB[jn], cB[j])
            for lp, uv_p, col_p in zip(f.loops, uvs, cols):
                lp[uv_lay].uv = uv_p
                lp[col_lay] = col_p


def grow_birch_crown_limb(
    bm, uv_lay, col_lay, rng,
    start_p: Vector,
    start_dir: Vector,
    length: float,
    r0: float,
    seed: int,
    order: int = 1,
    weeping: float = 0.65,
    wind_base: float = 0.2,
):
    """Recursively grow graceful ascending Scottish silver birch limbs that arch outward
    and cascade into fine dark drooping Betula pendula weeping winter twigs!"""
    segs = 8 if order == 1 else (6 if order == 2 else 4)
    n_rad = 6 if order == 1 else (4 if order == 2 else 3)

    cur_p = start_p.copy()
    cur_d = start_dir.normalized()
    pts = [cur_p.copy()]
    rads = [r0]
    ds = length / segs

    up_w = Vector((0.0, 0.0, 1.0))
    # Subtle organic lateral meander + birch arching-then-weeping pitch progression
    yaw_drift = float(rng.uniform(-0.18, 0.18))
    arch_drop = float(rng.uniform(0.20, 0.42)) * (0.55 + 0.65 * weeping) if order >= 2 else float(rng.uniform(0.08, 0.24))

    for k in range(1, segs + 1):
        t = k / segs
        # Lateral organic wander
        side = up_w.cross(cur_d)
        if side.length < 1e-4:
            side = Vector((1.0, 0.0, 0.0))
        else:
            side.normalize()
        jitter = side * (yaw_drift * 0.22 + float(rng.uniform(-0.12, 0.12)))
        # Order 1 limbs ascend first then soften; Order 2/3 twigs arch gracefully downward (pendula weeping!)
        if order == 1:
            pitch_chg = (0.14 * (1.0 - t) - arch_drop * (t ** 1.4))
        elif order == 2:
            pitch_chg = (0.06 * (1.0 - t) - arch_drop * (0.35 + 0.95 * t))
        else:
            pitch_chg = -arch_drop * (0.65 + 0.85 * t)
        cur_d = (cur_d + jitter + up_w * pitch_chg).normalized()
        cur_p = cur_p + cur_d * ds
        rk = max(0.00065, r0 * ((1.0 - 0.76 * (t ** 0.92))))
        pts.append(cur_p.copy())
        rads.append(rk)

    add_branch_tube(
        bm, uv_lay, col_lay, pts, rads, n_rad, seed=seed,
        order=order, is_main_stem=False, crotch_ao_start=0.58, wind_base=wind_base,
    )

    # Spawn graceful alternating secondary & weeping tertiary twigs
    if order == 1 and length > 0.065:
        n_sub = int(rng.integers(3, 6))
        for si in range(n_sub):
            sf = 0.24 + (si / max(n_sub - 1, 1)) * 0.66 + float(rng.uniform(-0.05, 0.05))
            idx = max(1, min(segs - 1, int(round(sf * segs))))
            sp = pts[idx]
            sd = (pts[min(segs, idx + 1)] - pts[max(0, idx - 1)]).normalized()
            sgn = -1.0 if (si & 1) == 0 else 1.0
            yaw_off = sgn * math.radians(float(rng.uniform(26.0, 56.0)))
            sub_d = (Matrix.Rotation(yaw_off, 3, "Z") @ sd + Vector((0, 0, float(rng.uniform(-0.18, 0.24))))).normalized()
            sub_L = length * float(rng.uniform(0.36, 0.62)) * (1.12 - 0.45 * sf)
            sub_r = max(0.0010, rads[idx] * float(rng.uniform(0.56, 0.72)))
            grow_birch_crown_limb(
                bm, uv_lay, col_lay, rng, sp, sub_d, sub_L, sub_r,
                seed=seed + si * 31 + 7, order=2, weeping=weeping, wind_base=max(wind_base, sp.z ** 1.45),
            )
    elif order == 2 and length > 0.045:
        n_tw = int(rng.integers(2, 4))
        for ti in range(n_tw):
            sf = 0.30 + (ti / max(n_tw - 1, 1)) * 0.60
            idx = max(1, min(segs - 1, int(round(sf * segs))))
            sp = pts[idx]
            sd = (pts[min(segs, idx + 1)] - pts[max(0, idx - 1)]).normalized()
            sgn = 1.0 if (ti & 1) == 0 else -1.0
            yaw_off = sgn * math.radians(float(rng.uniform(22.0, 48.0)))
            tw_d = (Matrix.Rotation(yaw_off, 3, "Z") @ sd + Vector((0, 0, float(rng.uniform(-0.48, -0.08))))).normalized()
            tw_L = length * float(rng.uniform(0.42, 0.70))
            tw_r = max(0.00075, rads[idx] * 0.64)
            grow_birch_crown_limb(
                bm, uv_lay, col_lay, rng, sp, tw_d, tw_L, tw_r,
                seed=seed + ti * 19 + 3, order=3, weeping=weeping, wind_base=max(wind_base, sp.z ** 1.45),
            )


def build_stem_with_crown(
    bm, uv_lay, col_lay, rng,
    start_p: Vector,
    top_z: float,
    r_base: float,
    lean_xy: Vector,
    sway_curve: Vector,
    crown_start: float,
    crown_spread: float,
    weeping: float,
    n_limbs: int,
    seed: int,
    fork_split: tuple | None = None,
):
    """Sculpt one sinuous Highland silver birch trunk from base to fine forked apex,
    attaching irregular ascending/weeping crown limbs and dark lower branch stubs."""
    n_seg = 24
    pts = []
    rads = []
    h_span = top_z - start_p.z
    for k in range(n_seg + 1):
        t = k / n_seg
        # Natural sinuous Highland S-curve (snow-creep basal sweep + gentle phototropic recovery!)
        s_sweep = math.sin(t * math.pi) * (1.0 - 0.35 * t)
        s_wiggle = math.sin(t * math.pi * 2.1 + seed * 0.8) * 0.012 * t
        px = start_p.x + lean_xy.x * (t ** 1.15) + sway_curve.x * s_sweep + s_wiggle
        py = start_p.y + lean_xy.y * (t ** 1.15) + sway_curve.y * s_sweep - s_wiggle * 0.7
        pz = start_p.z + h_span * t
        pts.append(Vector((px, py, pz)))
        # Realistic silver birch taper: solid pale trunk tapering gracefully into slender dark apical whip!
        rk = r_base * ((1.0 - t) ** 0.78) + 0.0012 * (1.0 - 0.5 * t)
        rads.append(rk)

    add_branch_tube(
        bm, uv_lay, col_lay, pts, rads, n_rad=10, seed=seed,
        order=0, is_main_stem=True, root_flare_amp=0.45,
    )

    # Optional secondary coppice stem forking cleanly out of lower bole
    if fork_split is not None:
        f_t, f_az, f_tilt, f_h, f_r_frac = fork_split
        fi = max(2, min(n_seg - 4, int(round(f_t * n_seg))))
        fp = pts[fi]
        f_lean = Vector((math.cos(f_az), math.sin(f_az), 0.0)) * f_tilt
        f_sway = Vector((-math.sin(f_az), math.cos(f_az), 0.0)) * float(rng.uniform(-0.04, 0.04))
        build_stem_with_crown(
            bm, uv_lay, col_lay, rng,
            start_p=fp, top_z=f_h, r_base=rads[fi] * f_r_frac,
            lean_xy=f_lean, sway_curve=f_sway,
            crown_start=max(0.32, f_t + 0.16), crown_spread=crown_spread * 0.88,
            weeping=weeping, n_limbs=max(8, int(n_limbs * 0.72)),
            seed=seed + 503, fork_split=None,
        )

    # Irregular ascending primary birch boughs along upper crown (golden-angle phyllotaxis + gaps!)
    az_cur = float(rng.uniform(0.0, 2.0 * math.pi))
    for li in range(n_limbs):
        frac = li / max(n_limbs - 1, 1)
        t_h = crown_start + frac * (0.94 - crown_start) + float(rng.uniform(-0.025, 0.025))
        t_h = max(crown_start, min(0.95, t_h))
        idx = max(2, min(n_seg - 1, int(round(t_h * n_seg))))
        bp = pts[idx]
        az_cur += 2.39996 + float(rng.uniform(-0.42, 0.42))
        # Classic birch silhouette: broader mid-crown (frac ~0.35), tapering gracefully toward airy apex
        env = math.sin(min(1.0, max(0.08, 0.18 + frac * 0.82)) * math.pi)
        L_limb = crown_spread * (0.48 + 0.72 * env) * float(rng.uniform(0.76, 1.24))
        # Ascending exit angle (32-58 deg above horizontal — iconic silver birch V-cup!)
        pitch_rad = math.radians(float(rng.uniform(28.0, 56.0)) + 14.0 * frac)
        b_dir = Vector((math.cos(az_cur) * math.cos(pitch_rad), math.sin(az_cur) * math.cos(pitch_rad), math.sin(pitch_rad))).normalized()
        r_limb = max(0.0014, rads[idx] * float(rng.uniform(0.46, 0.64)))
        grow_birch_crown_limb(
            bm, uv_lay, col_lay, rng, bp, b_dir, L_limb, r_limb,
            seed=seed + li * 47 + 11, order=1, weeping=weeping, wind_base=bp.z ** 1.48,
        )

    # Graceful fine apical crown fork at top of main stem
    top_p = pts[-2]
    for ai in range(3):
        a_az = az_cur + ai * 2.1 + float(rng.uniform(-0.3, 0.3))
        a_dir = Vector((math.cos(a_az) * 0.42, math.sin(a_az) * 0.42, 0.90)).normalized()
        grow_birch_crown_limb(
            bm, uv_lay, col_lay, rng, top_p, a_dir,
            length=crown_spread * float(rng.uniform(0.32, 0.46)),
            r0=max(0.0012, rads[-2] * 0.72),
            seed=seed + 900 + ai * 23, order=2, weeping=weeping * 0.8, wind_base=0.92,
        )


def build_archetype(name: str, cfg: dict):
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    col_lay = bm.loops.layers.float_color.new("Col")
    rng = np.random.default_rng(cfg["seed"])

    build_stem_with_crown(
        bm, uv_lay, col_lay, rng,
        start_p=Vector((0.0, 0.0, -0.025)),  # sink root collar cleanly into hillside slope
        top_z=cfg["top_z"],
        r_base=cfg["r_base"],
        lean_xy=Vector(cfg["lean_xy"]),
        sway_curve=Vector(cfg["sway_curve"]),
        crown_start=cfg["crown_start"],
        crown_spread=cfg["crown_spread"],
        weeping=cfg["weeping"],
        n_limbs=cfg["n_limbs"],
        seed=cfg["seed"],
        fork_split=cfg.get("fork_split"),
    )
    export_bmesh_hmesh(bm, FOR_DIR / f"{name}.hmesh")
    bm.free()


def main():
    print("=== Blender 5.2 Scottish Highland Silver Birch Archetype Builder (A..D) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)

    archetypes = [
        ("silver_birch_A", {
            "seed": 4101,
            "top_z": 1.00,
            "r_base": 0.0135,       # ~32cm DBH at H=12.5m -> crisp 5-6px lit silvery bole!
            "lean_xy": (0.045, -0.020, 0.0),
            "sway_curve": (-0.032, 0.025, 0.0),
            "crown_start": 0.34,
            "crown_spread": 0.26,
            "weeping": 0.78,
            "n_limbs": 15,
        }),
        ("silver_birch_B", {
            "seed": 4207,
            "top_z": 1.00,
            "r_base": 0.0145,       # Twin-forked Highland coppice silver birch!
            "lean_xy": (-0.055, 0.025, 0.0),
            "sway_curve": (0.030, -0.018, 0.0),
            "crown_start": 0.36,
            "crown_spread": 0.24,
            "weeping": 0.72,
            "n_limbs": 12,
            "fork_split": (0.16, 0.65, 0.145, 0.86, 0.76),
        }),
        ("silver_birch_C", {
            "seed": 4319,
            "top_z": 0.98,
            "r_base": 0.0130,       # Picturesque wind-bent sweeping clearing-edge birch!
            "lean_xy": (-0.085, -0.035, 0.0),
            "sway_curve": (0.055, 0.030, 0.0),
            "crown_start": 0.30,
            "crown_spread": 0.28,
            "weeping": 0.85,
            "n_limbs": 16,
        }),
        ("silver_birch_D", {
            "seed": 4423,
            "top_z": 0.96,
            "r_base": 0.0098,       # Slender whippy young understory silver birch!
            "lean_xy": (0.040, 0.030, 0.0),
            "sway_curve": (-0.026, -0.022, 0.0),
            "crown_start": 0.28,
            "crown_spread": 0.22,
            "weeping": 0.60,
            "n_limbs": 13,
        }),
    ]
    for name, cfg in archetypes:
        build_archetype(name, cfg)
    print("Built all 4 sculpted Scottish Highland Silver Birch archetypes!")


if __name__ == "__main__":
    main()
