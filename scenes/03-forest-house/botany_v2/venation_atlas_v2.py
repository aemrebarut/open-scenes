#!/usr/bin/env python3
"""Botany V2 Atlas v2: High-Contrast Quilted Broad-Oblong Dryopteris dilatata 4K PBR + 3D Heightfield Synthesizer.

Direct root-cause upgrades driven by visual audit of Gen 01 (`macro_top.png`, `macro_edge_on.png`)
against real audited Scottish Dryopteris dilatata macros (`dd_val_07_p0`, `dd_tra_13_p1`, `dd_tra_15_p0`):

  1. BROAD OBLONG-OVATE PINNULE SILHOUETTE (not skinny pine-tree triangles!):
     - Parallel-sided / gently full for basal 55% of pinnule length, then rounding organically to a
       blunt-acuminate tip, matching real Broad Buckler Fern pinnules!
  2. LUSH SUB-LOBED CRENATE-SPINULOSE LOBES:
     - Fuller, closely nestled rounded-oblong lobes with deep narrow U-sinuses AND crisp scalloped
       secondary crenations + fine spinulose marginal teeth!
  3. STRONG 3D QUILTED MESOPHYLL PILLOWING + REAL 3D VERTEX HEIGHTFIELD (`height_adaxial.png`):
     - Deeply recessed dark vein valleys framing glossy convexly-domed sub-lobe cushions (matching dd_val_07_p0!)
     - Exported as `height_adaxial.png` so `fern_v2_builder.py` displaces actual 3D subdivided vertices
       in real space — giving true 3D silhouette & grazing parallax across every quilted cushion!
  4. ANISOTROPIC EPIDERMAL CELL STRIATION + NATURAL WOODLAND PATINA:
     - Fine elongated cellular grain oriented along local vein flow + micro-chlorophyll stipple +
       subtle realistic rust/fungal micro-specks (0.3-0.8 mm) + natural irregular aged margin bronzing!
  5. HIGH-CONTRAST TEXELATLAS ROUGHNESS GATE:
     - Glossy wet cuticle crowns (`0.08-0.22`) vs deeper semi-matte recessed vein grooves (`0.38-0.52`)
       vs velvety matte abaxial underside (`0.72-0.90`), coupled with Toksvig normal-variance roughness!
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

OUT_DIR = Path(__file__).resolve().parent / "atlas_v2"
TILE = 1024
GRID = 4
ATLAS_SIZE = TILE * GRID  # 4096x4096


def fbm_2d(h: int, w: int, octaves: int = 5, base_res: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp = 1.0
    norm = 0.0
    for o in range(octaves):
        res = max(2, base_res * (2 ** o))
        grid = rng.random((res, res), dtype=np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += up * amp
        norm += amp
        amp *= 0.52
    return np.clip(acc / norm, 0.0, 1.0)


def smin_poly(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / max(k, 1e-6), 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def seg_dist_and_t(px, py, ax, ay, bx, by):
    vx = bx - ax
    vy = by - ay
    l2 = vx * vx + vy * vy + 1e-12
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
    return np.hypot(px - (ax + t * vx), py - (ay + t * vy)), t


def dilate_from_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask > 0.35
    if valid.all() or not valid.any():
        return img
    _, inds = distance_transform_edt(~valid, return_indices=True)
    out = img.copy()
    if img.ndim == 3:
        for c in range(img.shape[2]):
            out[..., c] = img[inds[0], inds[1], c]
    else:
        out = img[inds[0], inds[1]]
    return out


ARCHETYPES = [
    # 0-3: Basal broad asymmetric deeply-lobed pinnules
    dict(id=0, role="basal", lobes=9, width=0.45, asym=0.14, curve=0.04, age=0.22, fertile=False, damage="none", seed=501),
    dict(id=1, role="basal", lobes=10, width=0.46, asym=-0.12, curve=-0.05, age=0.40, fertile=True, damage="wind_split", seed=502),
    dict(id=2, role="basal", lobes=8, width=0.44, asym=0.11, curve=0.06, age=0.56, fertile=True, damage="chew", seed=503),
    dict(id=3, role="basal", lobes=9, width=0.43, asym=-0.09, curve=-0.03, age=0.68, fertile=True, damage="bronze_tip", seed=504),
    # 4-9: Medial lush oblong-ovate quilted woodland pinnules
    dict(id=4, role="medial", lobes=7, width=0.41, asym=0.07, curve=0.03, age=0.14, fertile=False, damage="none", seed=601),
    dict(id=5, role="medial", lobes=8, width=0.42, asym=-0.08, curve=-0.04, age=0.28, fertile=True, damage="none", seed=602),
    dict(id=6, role="medial", lobes=7, width=0.40, asym=0.08, curve=0.05, age=0.44, fertile=True, damage="chew_small", seed=603),
    dict(id=7, role="medial", lobes=6, width=0.39, asym=-0.06, curve=-0.02, age=0.52, fertile=True, damage="none", seed=604),
    dict(id=8, role="medial", lobes=7, width=0.41, asym=0.05, curve=0.06, age=0.64, fertile=True, damage="bronze_tip", seed=605),
    dict(id=9, role="medial", lobes=8, width=0.40, asym=-0.07, curve=-0.05, age=0.36, fertile=False, damage="wind_split", seed=606),
    # 10-13: Apical tapering webbed pinnules
    dict(id=10, role="apical", lobes=5, width=0.34, asym=0.04, curve=0.04, age=0.12, fertile=False, damage="none", seed=701),
    dict(id=11, role="apical", lobes=5, width=0.32, asym=-0.05, curve=-0.03, age=0.24, fertile=False, damage="none", seed=702),
    dict(id=12, role="apical", lobes=6, width=0.33, asym=0.06, curve=0.05, age=0.38, fertile=False, damage="chew_small", seed=703),
    dict(id=13, role="apical", lobes=4, width=0.30, asym=-0.04, curve=-0.04, age=0.50, fertile=False, damage="bronze_tip", seed=704),
    # 14-15: Senescent coppery-russet dead fronds
    dict(id=14, role="dead", lobes=8, width=0.39, asym=0.08, curve=0.08, age=0.96, fertile=False, damage="tattered", seed=801),
    dict(id=15, role="dead", lobes=6, width=0.35, asym=-0.09, curve=-0.07, age=0.99, fertile=False, damage="tattered", seed=802),
]


def synth_tile(cfg: dict, size: int = TILE) -> tuple[dict, dict]:
    rng = np.random.default_rng(cfg["seed"])
    ys_1d = np.linspace(0.0, 1.0, size, dtype=np.float32)
    xs_1d = np.linspace(-0.5, 0.5, size, dtype=np.float32)
    X, Y = np.meshgrid(xs_1d, ys_1d)

    w_x = (fbm_2d(size, size, octaves=3, base_res=4, seed=cfg["seed"] + 1) - 0.5) * 0.024
    w_y = (fbm_2d(size, size, octaves=3, base_res=4, seed=cfg["seed"] + 2) - 0.5) * 0.018
    Xw = X + w_x
    Yw = Y + w_y

    c1 = cfg["curve"]
    c2 = rng.uniform(-0.025, 0.025)
    y_base = 0.040
    y_tip = 0.945

    def spine_x(y):
        s = np.clip((y - y_base) / (y_tip - y_base), 0.0, 1.0)
        return c1 * (s ** 1.65) + c2 * np.sin(math.pi * s)

    sdf = np.full((size, size), 1.0, dtype=np.float32)
    vein_strength = np.zeros((size, size), dtype=np.float32)
    vein_groove_adax = np.zeros((size, size), dtype=np.float32)  # positive = deep recessed channel on top!
    vein_rib_abax = np.zeros((size, size), dtype=np.float32)
    lobe_pillow = np.zeros((size, size), dtype=np.float32)       # individual convex pillow dome per lobe!
    sori_mask = np.zeros((size, size), dtype=np.float32)
    flow_x = np.zeros((size, size), dtype=np.float32)
    flow_y = np.ones((size, size), dtype=np.float32)

    xc_grid = spine_x(Yw)
    s_grid = np.clip((Yw - y_base) / (y_tip - y_base), 0.0, 1.0)

    # Decurrent central lamina web (slender at base, fuller fused web in upper 35% like real D. dilatata!)
    wing_w = (0.022 + 0.020 * (s_grid ** 1.2)) * (1.0 - 0.85 * (s_grid ** 3.8))
    wing_w = np.maximum(wing_w, 0.004)
    in_span = (Yw >= y_base - 0.01) & (Yw <= y_tip + 0.01)
    dy_end = np.maximum(0.0, np.maximum(y_base - Yw, Yw - y_tip))
    d_wing = np.hypot(np.maximum(0.0, np.abs(Xw - xc_grid) - wing_w), dy_end)
    d_wing = np.where((np.abs(Xw - xc_grid) < wing_w) & in_span, -(wing_w - np.abs(Xw - xc_grid)), d_wing)
    sdf = np.minimum(sdf, d_wing)

    # Slender primary costule vein (recessed dorsal groove on top, raised rib underneath!)
    d_costule = np.hypot(Xw - xc_grid, dy_end)
    r_costule = 0.0095 * (1.0 - 0.78 * (s_grid ** 0.80))
    v_cost = np.clip(1.0 - d_costule / np.maximum(r_costule, 0.0015), 0.0, 1.0) ** 0.75
    vein_strength = np.maximum(vein_strength, v_cost)
    vein_groove_adax = np.maximum(vein_groove_adax, np.exp(-((d_costule / np.maximum(r_costule * 0.9, 0.002)) ** 2)) * 0.85)
    vein_rib_abax = np.maximum(vein_rib_abax, v_cost * 0.95)

    n_pairs = cfg["lobes"]
    base_w = cfg["width"]
    asym = cfg["asym"]

    for side in (-1.0, 1.0):
        alt_shift = 0.0 if side < 0 else rng.uniform(0.024, 0.040)
        for i in range(n_pairs):
            u = i / max(n_pairs - 0.25, 1.0)
            s0 = 0.055 + 0.82 * (u ** 0.88) + alt_shift * (1.0 - 0.55 * u) + rng.uniform(-0.009, 0.009)
            s0 = float(np.clip(s0, 0.045, 0.90))
            y0 = y_base + s0 * (y_tip - y_base)
            x0 = float(spine_x(y0))

            # BROAD OBLONG-OVATE DRYOPTERIS DILATATA PINNULE ENVELOPE!
            # Stays FULL and broad through basal 55% (s0 <= 0.55), then rounds smoothly to a lush blunt-pointed apex!
            env = (1.0 - 0.78 * (s0 ** 1.55)) * (0.92 + 0.14 * math.sin(math.pi * min(1.0, s0 * 1.2 + 0.15)))
            side_boost = 1.0 + side * asym * ((1.0 - s0) ** 1.25)
            lobe_len = base_w * env * side_boost * rng.uniform(0.90, 1.11)
            if lobe_len < 0.024:
                continue

            # Natural forward sweep (26° near base -> 54° near apex)
            fwd_ang = math.radians(24.0 + 30.0 * s0 + rng.uniform(-4.5, 4.5))
            ax_x = side * math.cos(fwd_ang)
            ax_y = math.sin(fwd_ang)
            nx_x = -side * math.sin(fwd_ang)
            nx_y = math.cos(fwd_ang)

            dx = Xw - x0
            dy = Yw - y0
            u_l = dx * ax_x + dy * ax_y
            v_l = dx * nx_x + dy * nx_y
            falc = rng.uniform(0.04, 0.11) * (np.clip(u_l / max(lobe_len, 1e-4), 0.0, 1.2) ** 2) * lobe_len
            v_lc = v_l - falc

            # FULL, LUSH OBLONG-ROUNDED LOBES (closely nestled with crisp narrow U-sinuses!)
            t_l = np.clip(u_l / max(lobe_len, 1e-4), 0.0, 1.0)
            local_pitch = (0.82 / max(n_pairs, 4)) * (0.98 - 0.25 * s0)
            # 0.50*pitch gives lush closely-nestled lobes with crisp narrow dark sinuses between them (like dd_val_07_p0!)
            lobe_half_w = min(0.052, local_pitch * 0.50) * (1.0 - 0.22 * s0) * rng.uniform(0.92, 1.08)

            # Full rounded shoulders + scalloped secondary crenations + spinulose tips!
            w_prof = lobe_half_w * (0.80 + 0.24 * np.sin(math.pi * np.clip(t_l * 0.92 + 0.05, 0.0, 1.0)) ** 0.5)
            crown_cap = np.sqrt(np.clip(1.0 - np.maximum(0.0, (t_l - 0.64) / 0.36) ** 2, 0.0, 1.0))
            w_prof = np.where(t_l > 0.64, w_prof * (0.12 + 0.88 * crown_cap), w_prof)

            # Crisp scalloped crenate-spinulose marginal teeth (5-6 per lobe!)
            n_teeth = 6 if lobe_len > 0.22 else (5 if lobe_len > 0.12 else 3)
            tooth_phase = rng.uniform(0.0, 0.35)
            tooth_env = np.clip((t_l - 0.16) / 0.16, 0.0, 1.0) * np.clip((1.01 - t_l) / 0.06, 0.0, 1.0)
            saw = np.mod(t_l * n_teeth + tooth_phase, 1.0)
            # Rounded sub-lobe swell + fine forward-curving spinulose tip!
            cren = 0.5 * (1.0 - np.cos(2.0 * math.pi * saw))
            spin = (saw ** 3.2) * (1.0 - saw) * 6.0
            tooth_bump = (0.14 * cren + 0.26 * spin) * tooth_env * lobe_half_w
            w_eff = w_prof + tooth_bump

            du_out = np.maximum(0.0, np.maximum(-u_l, u_l - lobe_len))
            dv_out = np.maximum(0.0, np.abs(v_lc) - w_eff)
            d_lobe = np.where(
                (u_l >= 0.0) & (u_l <= lobe_len) & (np.abs(v_lc) <= w_eff),
                -np.minimum(w_eff - np.abs(v_lc), np.minimum(u_l + 0.02, lobe_len - u_l)),
                np.hypot(du_out, dv_out),
            )
            smooth_k = 0.006 + 0.009 * (s0 ** 1.3)
            sdf = smin_poly(sdf, d_lobe, smooth_k)

            # Individual convex quilted cushion dome for THIS lobe (deeply convex in center, rolling down to margins!)
            in_lobe = np.clip(-d_lobe / max(lobe_half_w * 0.72, 0.006), 0.0, 1.0)
            dome = np.sin(0.5 * math.pi * in_lobe) ** 0.75
            # Sub-lobe scalloped cushion modulation along tooth frequency!
            sub_pill = 1.0 + 0.18 * cren * tooth_env * (1.0 - 0.5 * np.clip(np.abs(v_lc) / max(lobe_half_w, 1e-4), 0.0, 1.0))
            lobe_pillow = np.maximum(lobe_pillow, dome * sub_pill)

            # Store local vascular flow vector for anisotropic epidermal cellular texture!
            inside_mask = d_lobe < 0.015
            flow_x = np.where(inside_mask, ax_x, flow_x)
            flow_y = np.where(inside_mask, ax_y, flow_y)

            # --- FREE-FORKING DICHOTOMOUS FERN VENATION (deeply recessed top channels -> quilted look!) ---
            n_vsegs = 6
            pts_sec = []
            for k in range(n_vsegs + 1):
                tk = (k / n_vsegs) * 0.90
                fk = 0.08 * (tk ** 2) * lobe_len
                pts_sec.append((x0 + ax_x * (tk * lobe_len) + nx_x * fk, y0 + ax_y * (tk * lobe_len) + nx_y * fk, tk))

            r_sec0 = 0.0046 * (1.0 - 0.42 * s0)
            for k in range(n_vsegs):
                ax_, ay_, tk0 = pts_sec[k]
                bx_, by_, tk1 = pts_sec[k + 1]
                ds, ts = seg_dist_and_t(Xw, Yw, ax_, ay_, bx_, by_)
                r_k = r_sec0 * (1.0 - 0.60 * (tk0 + ts * (tk1 - tk0)))
                v_s = np.clip(1.0 - ds / np.maximum(r_k, 0.0010), 0.0, 1.0) ** 0.75
                vein_strength = np.maximum(vein_strength, v_s * 0.82)
                # Wider soft V-groove on adaxial top face creates authentic quilted puffing between veins!
                vein_groove_adax = np.maximum(vein_groove_adax, np.exp(-((ds / np.maximum(r_k * 1.9, 0.0022)) ** 2)) * 0.78)
                vein_rib_abax = np.maximum(vein_rib_abax, v_s * 0.70)

                if k >= 1 and lobe_len > 0.045:
                    for bside in (-1.0, 1.0):
                        t_ang = fwd_ang + side * bside * math.radians(34.0 + rng.uniform(-5.0, 5.0))
                        b_len1 = lobe_half_w * rng.uniform(0.50, 0.70)
                        fx = ax_ + (side * math.cos(t_ang)) * b_len1
                        fy = ay_ + math.sin(t_ang) * b_len1
                        d1, t1 = seg_dist_and_t(Xw, Yw, ax_, ay_, fx, fy)
                        r_t1 = r_sec0 * 0.52 * (1.0 - 0.30 * t1)
                        v_t1 = np.clip(1.0 - d1 / np.maximum(r_t1, 0.0008), 0.0, 1.0)
                        vein_strength = np.maximum(vein_strength, v_t1 * 0.58)
                        vein_groove_adax = np.maximum(vein_groove_adax, np.exp(-((d1 / np.maximum(r_t1 * 2.1, 0.0018)) ** 2)) * 0.56)
                        vein_rib_abax = np.maximum(vein_rib_abax, v_t1 * 0.44)

                        for fork_sgn in (-1.0, 1.0):
                            f_ang = t_ang + fork_sgn * math.radians(17.0 + rng.uniform(-4.0, 4.0))
                            b_len2 = lobe_half_w * rng.uniform(0.36, 0.52)
                            ex = fx + (side * math.cos(f_ang)) * b_len2
                            ey = fy + math.sin(f_ang) * b_len2
                            d2, t2 = seg_dist_and_t(Xw, Yw, fx, fy, ex, ey)
                            r_t2 = r_sec0 * 0.36 * (1.0 - 0.48 * t2)
                            v_t2 = np.clip(1.0 - d2 / np.maximum(r_t2, 0.0006), 0.0, 1.0)
                            vein_strength = np.maximum(vein_strength, v_t2 * 0.42)
                            vein_groove_adax = np.maximum(vein_groove_adax, np.exp(-((d2 / np.maximum(r_t2 * 2.0, 0.0014)) ** 2)) * 0.36)
                            vein_rib_abax = np.maximum(vein_rib_abax, v_t2 * 0.28)

                        if cfg["fertile"] and k in (1, 2, 3) and s0 < 0.72 and lobe_len > 0.09 and rng.random() < 0.72:
                            d_sor = np.hypot(Xw - fx, Yw - fy)
                            r_sor = lobe_half_w * rng.uniform(0.22, 0.29)
                            sor = np.clip(1.0 - d_sor / max(r_sor, 0.003), 0.0, 1.0) ** 0.65
                            sori_mask = np.maximum(sori_mask, sor)

    # Rounded-acuminate fused pinnule tip (blunt-pointed, NOT a needle spike!)
    d_apex = np.hypot((Xw - spine_x(y_tip - 0.03)) * 2.2, (Yw - (y_tip - 0.045)) * 1.0) - 0.036
    sdf = smin_poly(sdf, d_apex, 0.012)
    sdf += (fbm_2d(size, size, octaves=4, base_res=16, seed=cfg["seed"] + 9) - 0.5) * 0.005

    # Marginal biological wear (irregular outer chew notches & wind-frayed lobe tips)
    wound_dist = np.full((size, size), 1.0, dtype=np.float32)
    dmg = cfg["damage"]
    if dmg in ("chew", "chew_small"):
        n_bites = 2 if dmg == "chew" else 1
        for bi in range(n_bites):
            by = rng.uniform(0.24, 0.70)
            bsign = rng.choice([-1.0, 1.0])
            env_b = (1.0 - 0.78 * (by ** 1.55))
            bx = float(spine_x(by)) + bsign * (cfg["width"] * env_b * 0.86)
            br = rng.uniform(0.028, 0.050) if dmg == "chew" else rng.uniform(0.016, 0.028)
            bn = (fbm_2d(size, size, octaves=4, base_res=14, seed=cfg["seed"] + 30 + bi) - 0.5) * 0.022
            d_bite = np.hypot(Xw - bx, Yw - by) - br + bn
            sdf = np.maximum(sdf, -d_bite)
            wound_dist = np.minimum(wound_dist, np.maximum(0.0, d_bite))
    elif dmg == "wind_split":
        sy = rng.uniform(0.32, 0.64)
        bsign = rng.choice([-1.0, 1.0])
        sx0 = float(spine_x(sy)) + bsign * (cfg["width"] * 0.45)
        sx1 = float(spine_x(sy)) + bsign * 0.49
        d_tear, _ = seg_dist_and_t(Xw, Yw, sx0, sy, sx1, sy + 0.08)
        d_tear = d_tear - 0.007 + (fbm_2d(size, size, octaves=3, base_res=18, seed=cfg["seed"] + 41) - 0.5) * 0.012
        sdf = np.maximum(sdf, -d_tear)
        wound_dist = np.minimum(wound_dist, np.maximum(0.0, d_tear))
    elif dmg == "tattered":
        for bi in range(4):
            by = rng.uniform(0.16, 0.84)
            bsign = rng.choice([-1.0, 1.0])
            bx = float(spine_x(by)) + bsign * (cfg["width"] * (1.0 - 0.78 * by ** 1.5) * rng.uniform(0.65, 1.0))
            br = rng.uniform(0.028, 0.062)
            bn = (fbm_2d(size, size, octaves=4, base_res=12, seed=cfg["seed"] + 50 + bi) - 0.5) * 0.026
            d_bite = np.hypot(Xw - bx, Yw - by) - br + bn
            sdf = np.maximum(sdf, -d_bite)
            wound_dist = np.minimum(wound_dist, np.maximum(0.0, d_bite))

    px_scale = 1.0 / size
    alpha = np.clip(0.5 - sdf / (1.8 * px_scale), 0.0, 1.0).astype(np.float32)
    in_dist = np.maximum(0.0, -sdf)

    # Anisotropic epidermal cellular grain elongated along vascular flow (sub-mm waxy striation!)
    u_flow = Xw * flow_x + Yw * flow_y
    v_flow = -Xw * flow_y + Yw * flow_x
    epi_striation = 0.5 + 0.5 * np.sin(v_flow * 260.0 + fbm_2d(size, size, octaves=3, base_res=24, seed=cfg["seed"] + 61) * 6.0)
    cell_grain = fbm_2d(size, size, octaves=4, base_res=72, seed=cfg["seed"] + 71)
    meso_mottle = fbm_2d(size, size, octaves=5, base_res=10, seed=cfg["seed"] + 72)
    fine_mottle = fbm_2d(size, size, octaves=4, base_res=32, seed=cfg["seed"] + 73)

    # Tiny realistic wild woodland fungal/rust micro-specks (0.3-0.7 mm!)
    speck_field = fbm_2d(size, size, octaves=3, base_res=48, seed=cfg["seed"] + 91)
    rust_specks = np.clip((speck_field - 0.80) / 0.14, 0.0, 1.0) * (0.25 + 0.75 * cfg["age"])

    # DRAMATIC QUILTED 3D ADAXIAL HEIGHTFIELD (saved for BOTH normals AND real 3D mesh displacement!)
    margin_roll = np.clip(in_dist / 0.015, 0.0, 1.0) ** 0.50
    h_adax = (
        0.55 * lobe_pillow
        + 0.25 * margin_roll
        - 0.58 * vein_groove_adax
        + 0.045 * (cell_grain - 0.5)
        + 0.025 * (epi_striation - 0.5)
    )
    h_adax = gaussian_filter(h_adax, sigma=1.15).astype(np.float32)
    # Normalize height to [0, 1] for 3D displacement texture!
    h_adax_norm = np.clip((h_adax - h_adax.min()) / max(h_adax.max() - h_adax.min(), 1e-5), 0.0, 1.0)

    h_abax = (
        0.18 * margin_roll
        + 0.72 * vein_rib_abax
        + 0.50 * sori_mask
        + 0.06 * (cell_grain - 0.5)
    )
    h_abax = gaussian_filter(h_abax, sigma=1.0).astype(np.float32)

    def height_to_normal_and_toksvig(h_field: np.ndarray, strength: float):
        h_field = np.ascontiguousarray(h_field, dtype=np.float32)
        gx = cv2.Sobel(h_field, cv2.CV_32F, 1, 0, ksize=3) * strength
        gy = cv2.Sobel(h_field, cv2.CV_32F, 0, 1, ksize=3) * strength
        nx, ny, nz = -gx, -gy, np.ones_like(gx)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        nrm = np.stack([nx * inv, ny * inv, nz * inv], axis=-1)
        ax = cv2.GaussianBlur(nrm[..., 0], (5, 5), 1.2)
        ay = cv2.GaussianBlur(nrm[..., 1], (5, 5), 1.2)
        az = cv2.GaussianBlur(nrm[..., 2], (5, 5), 1.2)
        nlen = np.clip(np.sqrt(ax * ax + ay * ay + az * az), 0.1, 1.0)
        toksvig_var = np.clip((1.0 - nlen) / np.maximum(nlen, 0.2), 0.0, 0.35)
        return nrm, toksvig_var

    nrm_adax, toks_adax = height_to_normal_and_toksvig(h_adax, strength=4.2)
    nrm_abax, toks_abax = height_to_normal_and_toksvig(h_abax, strength=3.2)

    # Rich wild UK Dryopteris dilatata chlorophyll palette (calibrated to real audited Scotland/UK photos!)
    age = cfg["age"]
    if cfg["role"] == "dead":
        base_top = np.array([0.33, 0.16, 0.060], np.float32)
        dark_top = np.array([0.14, 0.068, 0.028], np.float32)
        albedo_top = dark_top + (base_top - dark_top) * meso_mottle[..., None]
        albedo_bot = albedo_top * 0.88
    else:
        young_g = np.array([0.27, 0.45, 0.105], np.float32)
        mature_g = np.array([0.11, 0.26, 0.065], np.float32)
        autumn_g = np.array([0.38, 0.36, 0.092], np.float32)
        pale_vein = np.array([0.33, 0.46, 0.14], np.float32)

        t_mat = np.clip(age * 1.15, 0.0, 1.0)
        base_c = young_g * (1.0 - t_mat) + mature_g * t_mat
        if age > 0.48:
            sen_w = np.clip((age - 0.48) * 1.65, 0.0, 0.65)
            base_c = base_c * (1.0 - sen_w) + autumn_g * sen_w

        tip_grad = np.clip(s_grid ** 1.35, 0.0, 1.0)[..., None]
        albedo_top = (
            base_c[None, None, :] * (0.74 + 0.48 * meso_mottle[..., None] + 0.07 * (epi_striation[..., None] - 0.5))
            + (young_g - base_c)[None, None, :] * (0.28 * tip_grad + 0.16 * (fine_mottle[..., None] - 0.5))
        )
        # Deep dark shadowed recessed vein valleys + brighter sunlit convex lobe cushions (key to dd_val_07_p0!)
        groove_ao = 1.0 - 0.36 * vein_groove_adax[..., None]
        cushion_lift = 1.0 + 0.14 * lobe_pillow[..., None]
        costule_pale = np.clip((v_cost - 0.45) / 0.55, 0.0, 1.0)[..., None]
        albedo_top = albedo_top * groove_ao * cushion_lift * (1.0 - 0.48 * costule_pale) + pale_vein[None, None, :] * (0.48 * costule_pale)

        # Tiny realistic dark rust/fungal micro-specks
        rust_col = np.array([0.24, 0.13, 0.045], np.float32)
        albedo_top = albedo_top * (1.0 - 0.68 * rust_specks[..., None]) + rust_col * (0.68 * rust_specks[..., None])

        if dmg == "bronze_tip" or age > 0.50:
            scorch_noise = fbm_2d(size, size, octaves=4, base_res=10, seed=cfg["seed"] + 88)
            edge_band = np.exp(-in_dist / 0.016) * np.clip((s_grid + scorch_noise - 0.62) * 2.1, 0.0, 1.0)
            scorch_col = np.array([0.36, 0.19, 0.055], np.float32)
            albedo_top = albedo_top * (1.0 - 0.78 * edge_band[..., None]) + scorch_col * (0.78 * edge_band[..., None])

        # Paler matte underside + soft chestnut-brown reniform sori
        albedo_bot = albedo_top * np.array([1.15, 1.18, 1.10], np.float32) + np.array([0.035, 0.045, 0.018], np.float32)
        if cfg["fertile"]:
            sori_col = np.array([0.34, 0.21, 0.10], np.float32)
            indusium_col = np.array([0.44, 0.36, 0.22], np.float32)
            s_core = np.clip((sori_mask - 0.25) / 0.75, 0.0, 1.0)[..., None]
            s_rim = np.clip(sori_mask * (1.0 - s_core[..., 0]) * 1.4, 0.0, 1.0)[..., None]
            albedo_bot = albedo_bot * (1.0 - 0.85 * sori_mask[..., None]) + sori_col * (0.85 * s_core) + indusium_col * (0.75 * s_rim)

    wound_rim = np.exp(-wound_dist / 0.0085) * (wound_dist < 0.03)
    callus_col = np.array([0.19, 0.10, 0.038], np.float32)
    albedo_top = np.clip(albedo_top * (1.0 - 0.85 * wound_rim[..., None]) + callus_col * (0.85 * wound_rim[..., None]), 0.01, 0.95)
    albedo_bot = np.clip(albedo_bot * (1.0 - 0.85 * wound_rim[..., None]) + callus_col * (0.85 * wound_rim[..., None]), 0.01, 0.95)

    # Thickness / Translucency map
    if cfg["role"] == "dead":
        thickness = np.clip(0.58 + 0.32 * vein_strength + 0.10 * meso_mottle, 0.35, 0.98)
    else:
        thickness = np.clip(
            0.14 + 0.10 * age + 0.07 * meso_mottle + 0.70 * (vein_strength ** 0.7) + 0.55 * sori_mask + 0.50 * wound_rim,
            0.10,
            0.98,
        )

    # TexelAtlas High-Contrast Roughness Gate:
    # Glossy wet waxy cuticle crowns (0.09-0.22) vs deeper semi-matte recessed veins (0.36-0.48) vs matte wounds (0.75)!
    r_adax = np.clip(
        0.26 - 0.14 * lobe_pillow + 0.16 * vein_groove_adax + 0.10 * meso_mottle + 0.06 * age + 0.42 * wound_rim + 0.30 * rust_specks,
        0.07,
        0.90,
    )
    if cfg["role"] == "dead":
        r_adax = np.clip(0.55 + 0.25 * meso_mottle, 0.40, 0.92)
    r_adax = np.sqrt(np.clip(r_adax * r_adax + 0.28 * toks_adax, 0.004, 0.95))

    r_abax = np.clip(0.74 + 0.12 * meso_mottle - 0.10 * sori_mask, 0.58, 0.94)
    r_abax = np.sqrt(np.clip(r_abax * r_abax + 0.22 * toks_abax, 0.04, 0.96))

    # Voronoi color dilation outside silhouette (zero black alpha halo!)
    nrm_adax_f = np.clip(nrm_adax * 0.5 + 0.5, 0.0, 1.0)
    nrm_abax_f = np.clip(nrm_abax * 0.5 + 0.5, 0.0, 1.0)

    maps = {
        "albedo_adaxial": dilate_from_mask(albedo_top, alpha),
        "albedo_abaxial": dilate_from_mask(albedo_bot, alpha),
        "normal_adaxial": dilate_from_mask(nrm_adax_f, alpha),
        "normal_abaxial": dilate_from_mask(nrm_abax_f, alpha),
        "roughness_adaxial": dilate_from_mask(r_adax, alpha),
        "roughness_abaxial": dilate_from_mask(r_abax, alpha),
        "thickness": dilate_from_mask(thickness, alpha),
        "height_adaxial": dilate_from_mask(h_adax_norm, alpha),
        "alpha": alpha,
    }

    # Tight contour width profile + sampled 24x9 height grid for direct 3D vertex quilting!
    mask_bin = alpha > 0.20
    stations = 24
    width_left, width_right = [], []
    for st in range(stations):
        y_lo = int(st * size / stations)
        y_hi = max(y_lo + 1, int((st + 1) * size / stations))
        xs_hit = np.nonzero(mask_bin[y_lo:y_hi].any(axis=0))[0]
        if len(xs_hit) >= 2:
            width_left.append(round(float(max(0.0, (xs_hit[0] - 4) / (size - 1))), 4))
            width_right.append(round(float(min(1.0, (xs_hit[-1] + 4) / (size - 1))), 4))
        else:
            width_left.append(0.48)
            width_right.append(0.52)

    meta = {
        **cfg,
        "width_left": width_left,
        "width_right": width_right,
        "coverage": round(float(alpha.mean()), 4),
    }
    return maps, meta


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    atlases_rgb = {k: np.zeros((ATLAS_SIZE, ATLAS_SIZE, 3), dtype=np.uint8) for k in ("albedo_adaxial", "albedo_abaxial", "normal_adaxial", "normal_abaxial")}
    atlases_gray = {k: np.zeros((ATLAS_SIZE, ATLAS_SIZE), dtype=np.uint8) for k in ("roughness_adaxial", "roughness_abaxial", "thickness", "height_adaxial", "alpha")}
    metas = []

    for idx, cfg in enumerate(ARCHETYPES):
        row, col = divmod(idx, GRID)
        maps, meta = synth_tile(cfg, size=TILE)
        y0, y1 = row * TILE, (row + 1) * TILE
        x0, x1 = col * TILE, (col + 1) * TILE
        for k in atlases_rgb:
            atlases_rgb[k][y0:y1, x0:x1] = np.clip(np.flipud(maps[k]) * 255.0, 0, 255).astype(np.uint8)
        for k in atlases_gray:
            atlases_gray[k][y0:y1, x0:x1] = np.clip(np.flipud(maps[k]) * 255.0, 0, 255).astype(np.uint8)
        u0, u1 = col / GRID, (col + 1) / GRID
        v1, v0 = 1.0 - (row / GRID), 1.0 - ((row + 1) / GRID)
        meta["uv_rect"] = [round(u0, 5), round(v0, 5), round(u1, 5), round(v1, 5)]
        metas.append(meta)
        print(f"  v2 Archetype {idx:02d} ({cfg['role']:6s}, lobes={cfg['lobes']:2d}, dmg={cfg['damage']:10s}) cov={meta['coverage']:.3f}")

    for k, arr in atlases_rgb.items():
        Image.fromarray(arr, mode="RGB").save(OUT_DIR / f"{k}.png", compress_level=4)
    for k, arr in atlases_gray.items():
        Image.fromarray(arr, mode="L").save(OUT_DIR / f"{k}.png", compress_level=4)

    # Preview hero archetype 05
    r5, c5 = divmod(5, GRID)
    y0, y1, x0, x1 = r5 * TILE, (r5 + 1) * TILE, c5 * TILE, (c5 + 1) * TILE
    a5 = atlases_gray["alpha"][y0:y1, x0:x1].astype(np.float32)[..., None] / 255.0
    t5 = (atlases_rgb["albedo_adaxial"][y0:y1, x0:x1] * a5 + 22.0 * (1.0 - a5)).astype(np.uint8)
    n5 = (atlases_rgb["normal_adaxial"][y0:y1, x0:x1] * a5 + 128.0 * (1.0 - a5)).astype(np.uint8)
    h5 = np.repeat(atlases_gray["height_adaxial"][y0:y1, x0:x1][..., None], 3, axis=-1)
    h5 = (h5 * a5 + 18.0 * (1.0 - a5)).astype(np.uint8)
    r5_img = np.repeat(atlases_gray["roughness_adaxial"][y0:y1, x0:x1][..., None], 3, axis=-1)
    r5_img = (r5_img * a5 + 18.0 * (1.0 - a5)).astype(np.uint8)
    hero = np.concatenate([np.concatenate([t5, n5], axis=1), np.concatenate([h5, r5_img], axis=1)], axis=0)
    Image.fromarray(hero, mode="RGB").save(OUT_DIR / "archetype_05_v2_macro.jpg", quality=93)

    (OUT_DIR / "atlas_meta.json").write_text(json.dumps({
        "species": "Dryopteris dilatata",
        "version": "atlas_v2_quilted",
        "atlas_size": ATLAS_SIZE,
        "tile_size": TILE,
        "grid": GRID,
        "archetypes": metas,
    }, indent=2))
    print(f"Synthesized atlas_v2 (9 maps incl. 3D height_adaxial!) in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
