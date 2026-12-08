#!/usr/bin/env python3
"""Botany V2 Atlas v4: Crisp Paper-Thin Spinulose Lace + Fine Vascular Creases + Heitz-Neyret Real Epidermal Patina.

Direct root-cause response to Gen 04 visual + VLM audit ("molded, plastic-like pillows"):
  1. PAPER-THIN LAMINA (not thick molded cushions):
     - Reduces lobe pillowing by 75% (0.55 -> 0.13) so tissue reads as crisp, thin, delicate real
       botanical leaf paper rather than embossed silicone/clay!
     - Replaces wide blurred vein troughs with RAZOR-FINE crisp vascular micro-creases & delicate
       dichotomous hair-veinlets + subtle organic papery micro-crinkling.
  2. TRUE FEATHERY SPINULOSE LACE SILHOUETTE (matching audited wild UK Dryopteris dilatata donor_03):
     - Every lobe bears crisp, asymmetric, sharply serrated mucronate/spinulose marginal teeth
       (5-8 per lobe, individually jittered in length & angle — zero smooth rubbery fingers!).
  3. MAXIMAL ANTI-STAMPING INDIVIDUALITY ACROSS ALL 16 ARCHETYPES:
     - Widely varied lobe counts, occasional organically stunted/asymmetrical lobes, distinct
       non-repeating chlorophyll mottle, natural pale insect-miner flecks, scattered dark spore/soil
       micro-specks, and realistic ragged/bronzed margins.
  4. TEXELATLAS RNM + HEITZ-NEYRET REAL WILD EPIDERMAL MICRO-PATINA:
     - Extracts ONLY the high-frequency epidermal texture residual from strictly excluded wild UK
       donor `donor_03_378314728.jpg` (zero overlap with train/val_promote/test_sealed) and blends
       aperiodically into albedo, roughness, and RNM detail normals!
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

BOT_V2 = Path(__file__).resolve().parent
OUT_DIR = BOT_V2 / "atlas_v4"
DONOR_IMG = BOT_V2 / "donor_refs/donor_03_378314728.jpg"
TILE = 1024
GRID = 4
ATLAS_SIZE = TILE * GRID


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
        amp *= 0.54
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


def extract_donor_patina(donor_path: Path, patch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    im = np.asarray(Image.open(donor_path).convert("RGB"), np.float32) / 255.0
    h, w = im.shape[:2]
    exg = (2.0 * im[..., 1] - im[..., 0] - im[..., 2]) / (im.sum(-1) + 1e-5)
    best_score = -1.0
    best_patch = im[h // 3 : h // 3 + patch_size, w // 3 : w // 3 + patch_size]
    for y in range(int(h * 0.15), int(h * 0.72) - patch_size, 32):
        for x in range(int(w * 0.15), int(w * 0.85) - patch_size, 32):
            sub_g = exg[y : y + patch_size, x : x + patch_size]
            vr = float((sub_g > 0.08).mean())
            if vr > 0.78:
                gray = cv2.cvtColor((im[y : y + patch_size, x : x + patch_size] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                sc = vr * math.log1p(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
                if sc > best_score:
                    best_score = sc
                    best_patch = im[y : y + patch_size, x : x + patch_size].copy()
    low = cv2.GaussianBlur(best_patch, (0, 0), sigmaX=7.0)
    hf_rgb = best_patch - low
    std_rgb = np.std(hf_rgb, axis=(0, 1), keepdims=True) + 1e-6
    hf_rgb = np.tanh(hf_rgb / (2.5 * std_rgb)) * (2.5 * std_rgb)
    hf_luma = 0.2126 * hf_rgb[..., 0] + 0.7152 * hf_rgb[..., 1] + 0.0722 * hf_rgb[..., 2]
    hf_luma = hf_luma - cv2.GaussianBlur(hf_luma, (0, 0), sigmaX=3.2)
    return hf_rgb.astype(np.float32), hf_luma.astype(np.float32)


def stochastic_tile(patch: np.ndarray, out_size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ps = patch.shape[0]
    ch = patch.shape[2] if patch.ndim == 3 else 1
    p = patch if patch.ndim == 3 else patch[..., None]
    yy, xx = np.mgrid[0:ps, 0:ps].astype(np.float32)
    r = np.hypot((xx - ps * 0.5) / (ps * 0.5), (yy - ps * 0.5) / (ps * 0.5))
    win = np.clip(np.cos(np.clip(r, 0.0, 1.0) * math.pi * 0.5), 0.0, 1.0) ** 1.5
    acc = np.zeros((out_size, out_size, ch), np.float32)
    w2 = np.zeros((out_size, out_size, 1), np.float32)
    step = int(ps * 0.52)
    for y0 in range(-ps // 2, out_size + step, step):
        for x0 in range(-ps // 2, out_size + step, step):
            jx = x0 + int(rng.integers(-step // 4, step // 4 + 1))
            jy = y0 + int(rng.integers(-step // 4, step // 4 + 1))
            sub = np.rot90(p, int(rng.integers(0, 4)))
            if rng.random() < 0.5:
                sub = np.fliplr(sub)
            oy0, oy1 = max(0, jy), min(out_size, jy + ps)
            ox0, ox1 = max(0, jx), min(out_size, jx + ps)
            if oy1 <= oy0 or ox1 <= ox0:
                continue
            ww = win[oy0 - jy : oy1 - jy, ox0 - jx : ox1 - jx, None]
            acc[oy0:oy1, ox0:ox1] += sub[oy0 - jy : oy1 - jy, ox0 - jx : ox1 - jx] * ww
            w2[oy0:oy1, ox0:ox1] += ww * ww
    out = acc / np.sqrt(np.maximum(w2, 1e-4))
    return out if patch.ndim == 3 else out[..., 0]


def rnm_blend(n_base_01: np.ndarray, n_det_01: np.ndarray) -> np.ndarray:
    t = n_base_01 * 2.0 - 1.0
    t[..., 2] += 1.0
    u = n_det_01 * 2.0 - 1.0
    u[..., 0] = -u[..., 0]
    u[..., 1] = -u[..., 1]
    dot = np.sum(t * u, axis=-1, keepdims=True)
    r = t * (dot / np.maximum(t[..., 2:3], 1e-5)) - u
    r /= np.linalg.norm(r, axis=-1, keepdims=True) + 1e-8
    return np.clip(r * 0.5 + 0.5, 0.0, 1.0)


ARCHETYPES = [
    # Highly diverse 16-archetype pool (distinct lobe counts, asymmetries, widths, curvature, wear, senescence!)
    dict(id=0, role="basal", lobes=11, width=0.45, asym=0.18, curve=0.06, age=0.18, fertile=False, damage="none", seed=901),
    dict(id=1, role="basal", lobes=9, width=0.43, asym=-0.16, curve=-0.07, age=0.36, fertile=True, damage="wind_split", seed=902),
    dict(id=2, role="basal", lobes=10, width=0.46, asym=0.14, curve=0.09, age=0.52, fertile=True, damage="chew", seed=903),
    dict(id=3, role="basal", lobes=8, width=0.42, asym=-0.12, curve=-0.04, age=0.66, fertile=True, damage="bronze_tip", seed=904),
    dict(id=4, role="medial", lobes=9, width=0.40, asym=0.10, curve=0.05, age=0.12, fertile=False, damage="none", seed=1001),
    dict(id=5, role="medial", lobes=7, width=0.38, asym=-0.11, curve=-0.06, age=0.26, fertile=True, damage="none", seed=1002),
    dict(id=6, role="medial", lobes=8, width=0.42, asym=0.12, curve=0.08, age=0.42, fertile=True, damage="chew_small", seed=1003),
    dict(id=7, role="medial", lobes=6, width=0.36, asym=-0.08, curve=-0.03, age=0.50, fertile=True, damage="none", seed=1004),
    dict(id=8, role="medial", lobes=8, width=0.39, asym=0.07, curve=0.09, age=0.62, fertile=True, damage="bronze_tip", seed=1005),
    dict(id=9, role="medial", lobes=9, width=0.41, asym=-0.09, curve=-0.08, age=0.34, fertile=False, damage="wind_split", seed=1006),
    dict(id=10, role="apical", lobes=6, width=0.33, asym=0.06, curve=0.06, age=0.10, fertile=False, damage="none", seed=1101),
    dict(id=11, role="apical", lobes=5, width=0.30, asym=-0.07, curve=-0.05, age=0.22, fertile=False, damage="none", seed=1102),
    dict(id=12, role="apical", lobes=7, width=0.32, asym=0.08, curve=0.07, age=0.38, fertile=False, damage="chew_small", seed=1103),
    dict(id=13, role="apical", lobes=4, width=0.27, asym=-0.05, curve=-0.06, age=0.54, fertile=False, damage="bronze_tip", seed=1104),
    dict(id=14, role="dead", lobes=9, width=0.37, asym=0.11, curve=0.10, age=0.96, fertile=False, damage="tattered", seed=1201),
    dict(id=15, role="dead", lobes=7, width=0.33, asym=-0.12, curve=-0.09, age=0.99, fertile=False, damage="tattered", seed=1202),
]


def synth_tile(cfg: dict, size: int = TILE) -> tuple[dict, dict]:
    rng = np.random.default_rng(cfg["seed"])
    ys_1d = np.linspace(0.0, 1.0, size, dtype=np.float32)
    xs_1d = np.linspace(-0.5, 0.5, size, dtype=np.float32)
    X, Y = np.meshgrid(xs_1d, ys_1d)

    w_x = (fbm_2d(size, size, octaves=3, base_res=4, seed=cfg["seed"] + 1) - 0.5) * 0.028
    w_y = (fbm_2d(size, size, octaves=3, base_res=4, seed=cfg["seed"] + 2) - 0.5) * 0.022
    Xw = X + w_x
    Yw = Y + w_y

    c1 = cfg["curve"]
    c2 = rng.uniform(-0.032, 0.032)
    y_base, y_tip = 0.040, 0.945

    def spine_x(y):
        s = np.clip((y - y_base) / (y_tip - y_base), 0.0, 1.0)
        return c1 * (s ** 1.65) + c2 * np.sin(math.pi * s)

    sdf = np.full((size, size), 1.0, dtype=np.float32)
    vein_strength = np.zeros((size, size), dtype=np.float32)
    vein_crease_adax = np.zeros((size, size), dtype=np.float32)
    vein_rib_abax = np.zeros((size, size), dtype=np.float32)
    lobe_camber = np.zeros((size, size), dtype=np.float32)
    sori_mask = np.zeros((size, size), dtype=np.float32)

    xc_grid = spine_x(Yw)
    s_grid = np.clip((Yw - y_base) / (y_tip - y_base), 0.0, 1.0)

    # Delicate slender decurrent central web
    wing_w = (0.015 + 0.014 * (s_grid ** 1.4)) * (1.0 - 0.85 * (s_grid ** 3.6))
    wing_w = np.maximum(wing_w, 0.0032)
    in_span = (Yw >= y_base - 0.01) & (Yw <= y_tip + 0.01)
    dy_end = np.maximum(0.0, np.maximum(y_base - Yw, Yw - y_tip))
    d_wing = np.hypot(np.maximum(0.0, np.abs(Xw - xc_grid) - wing_w), dy_end)
    d_wing = np.where((np.abs(Xw - xc_grid) < wing_w) & in_span, -(wing_w - np.abs(Xw - xc_grid)), d_wing)
    sdf = np.minimum(sdf, d_wing)

    # Razor-fine primary costule vein
    d_costule = np.hypot(Xw - xc_grid, dy_end)
    r_costule = 0.0075 * (1.0 - 0.78 * (s_grid ** 0.80))
    v_cost = np.clip(1.0 - d_costule / np.maximum(r_costule, 0.0013), 0.0, 1.0) ** 0.8
    vein_strength = np.maximum(vein_strength, v_cost)
    vein_crease_adax = np.maximum(vein_crease_adax, np.exp(-((d_costule / np.maximum(r_costule * 0.75, 0.0014)) ** 2)) * 0.75)
    vein_rib_abax = np.maximum(vein_rib_abax, v_cost * 0.90)

    n_pairs = cfg["lobes"]
    base_w = cfg["width"]
    asym = cfg["asym"]

    for side in (-1.0, 1.0):
        alt_shift = 0.0 if side < 0 else rng.uniform(0.022, 0.044)
        for i in range(n_pairs):
            u = i / max(n_pairs - 0.25, 1.0)
            s0 = 0.05 + 0.83 * (u ** 0.87) + alt_shift * (1.0 - 0.55 * u) + rng.uniform(-0.014, 0.014)
            s0 = float(np.clip(s0, 0.04, 0.91))
            y0 = y_base + s0 * (y_tip - y_base)
            x0 = float(spine_x(y0))

            # Natural wild organic variation — occasional slightly stunted lobe!
            stunt = rng.uniform(0.72, 0.86) if rng.random() < 0.14 else rng.uniform(0.90, 1.13)
            env = (1.0 - 0.80 * (s0 ** 1.38)) * (0.90 + 0.18 * math.sin(math.pi * min(1.0, s0 * 1.15 + 0.15)))
            side_boost = 1.0 + side * asym * ((1.0 - s0) ** 1.2)
            lobe_len = base_w * env * side_boost * stunt
            if lobe_len < 0.022:
                continue

            fwd_ang = math.radians(24.0 + 30.0 * s0 + rng.uniform(-6.5, 6.5))
            ax_x = side * math.cos(fwd_ang)
            ax_y = math.sin(fwd_ang)
            nx_x = -side * math.sin(fwd_ang)
            nx_y = math.cos(fwd_ang)

            dx = Xw - x0
            dy = Yw - y0
            u_l = dx * ax_x + dy * ax_y
            v_l = dx * nx_x + dy * nx_y
            falc = rng.uniform(0.03, 0.14) * (np.clip(u_l / max(lobe_len, 1e-4), 0.0, 1.2) ** 2) * lobe_len
            v_lc = v_l - falc

            t_l = np.clip(u_l / max(lobe_len, 1e-4), 0.0, 1.0)
            local_pitch = (0.83 / max(n_pairs, 4)) * (0.96 - 0.24 * s0)
            lobe_half_w = min(0.046, local_pitch * 0.44) * (1.0 - 0.24 * s0) * rng.uniform(0.86, 1.12)

            w_prof = lobe_half_w * (0.76 + 0.28 * np.sin(math.pi * np.clip(t_l * 0.90 + 0.06, 0.0, 1.0)) ** 0.55)
            crown_cap = np.sqrt(np.clip(1.0 - np.maximum(0.0, (t_l - 0.62) / 0.38) ** 2, 0.0, 1.0))
            w_prof = np.where(t_l > 0.62, w_prof * (0.10 + 0.90 * crown_cap), w_prof)

            # CRISP FEATHERY SPINULOSE LACE TEETH (different phase & frequency per side of every single lobe!)
            n_teeth_l = int(rng.integers(5, 8)) if lobe_len > 0.16 else int(rng.integers(3, 6))
            n_teeth_r = int(rng.integers(5, 8)) if lobe_len > 0.16 else int(rng.integers(3, 6))
            ph_l = rng.uniform(0.0, 1.0)
            ph_r = rng.uniform(0.0, 1.0)
            tooth_env = np.clip((t_l - 0.14) / 0.14, 0.0, 1.0) * np.clip((1.01 - t_l) / 0.05, 0.0, 1.0)
            saw_pos = np.mod(t_l * n_teeth_l + ph_l, 1.0)
            saw_neg = np.mod(t_l * n_teeth_r + ph_r, 1.0)
            saw = np.where(v_lc >= 0.0, saw_pos, saw_neg)
            # Crisp sharp forward-curving mucronate spinulose teeth (delicate lacy fern edge, NOT blobby fingers!)
            spin = ((saw ** 3.8) * (1.0 - saw) * 9.5) + 0.12 * (1.0 - np.cos(2.0 * math.pi * saw))
            tooth_bump = spin * tooth_env * (lobe_half_w * 0.56)
            w_eff = w_prof + tooth_bump

            du_out = np.maximum(0.0, np.maximum(-u_l, u_l - lobe_len))
            dv_out = np.maximum(0.0, np.abs(v_lc) - w_eff)
            d_lobe = np.where(
                (u_l >= 0.0) & (u_l <= lobe_len) & (np.abs(v_lc) <= w_eff),
                -np.minimum(w_eff - np.abs(v_lc), np.minimum(u_l + 0.02, lobe_len - u_l)),
                np.hypot(du_out, dv_out),
            )
            smooth_k = 0.0045 + 0.0065 * (s0 ** 1.35)
            sdf = smin_poly(sdf, d_lobe, smooth_k)

            # GENTLE papery leaf camber (NOT thick puffed-up clay cushions!)
            in_lobe = np.clip(-d_lobe / max(lobe_half_w * 0.65, 0.006), 0.0, 1.0)
            lobe_camber = np.maximum(lobe_camber, (np.sin(0.5 * math.pi * in_lobe) ** 0.85))

            # CRISP FINE DICHOTOMOUS FERN VENATION (sharp hair-fine creases!)
            n_vsegs = 6
            pts_sec = []
            for k in range(n_vsegs + 1):
                tk = (k / n_vsegs) * 0.91
                fk = 0.08 * (tk ** 2) * lobe_len
                pts_sec.append((x0 + ax_x * (tk * lobe_len) + nx_x * fk, y0 + ax_y * (tk * lobe_len) + nx_y * fk, tk))

            r_sec0 = 0.0032 * (1.0 - 0.42 * s0)
            for k in range(n_vsegs):
                ax_, ay_, tk0 = pts_sec[k]
                bx_, by_, tk1 = pts_sec[k + 1]
                ds, ts = seg_dist_and_t(Xw, Yw, ax_, ay_, bx_, by_)
                r_k = r_sec0 * (1.0 - 0.60 * (tk0 + ts * (tk1 - tk0)))
                v_s = np.clip(1.0 - ds / np.maximum(r_k, 0.0008), 0.0, 1.0) ** 0.75
                vein_strength = np.maximum(vein_strength, v_s * 0.82)
                vein_crease_adax = np.maximum(vein_crease_adax, np.exp(-((ds / np.maximum(r_k * 1.15, 0.0013)) ** 2)) * 0.65)
                vein_rib_abax = np.maximum(vein_rib_abax, v_s * 0.72)

                if k >= 1 and lobe_len > 0.042:
                    for bside in (-1.0, 1.0):
                        t_ang = fwd_ang + side * bside * math.radians(34.0 + rng.uniform(-6.0, 6.0))
                        b_len1 = lobe_half_w * rng.uniform(0.52, 0.72)
                        fx = ax_ + (side * math.cos(t_ang)) * b_len1
                        fy = ay_ + math.sin(t_ang) * b_len1
                        d1, t1 = seg_dist_and_t(Xw, Yw, ax_, ay_, fx, fy)
                        r_t1 = r_sec0 * 0.54 * (1.0 - 0.30 * t1)
                        v_t1 = np.clip(1.0 - d1 / np.maximum(r_t1, 0.0007), 0.0, 1.0)
                        vein_strength = np.maximum(vein_strength, v_t1 * 0.58)
                        vein_crease_adax = np.maximum(vein_crease_adax, np.exp(-((d1 / np.maximum(r_t1 * 1.15, 0.0010)) ** 2)) * 0.45)
                        vein_rib_abax = np.maximum(vein_rib_abax, v_t1 * 0.44)

                        for fork_sgn in (-1.0, 1.0):
                            f_ang = t_ang + fork_sgn * math.radians(18.0 + rng.uniform(-5.0, 5.0))
                            b_len2 = lobe_half_w * rng.uniform(0.38, 0.56)
                            ex = fx + (side * math.cos(f_ang)) * b_len2
                            ey = fy + math.sin(f_ang) * b_len2
                            d2, t2 = seg_dist_and_t(Xw, Yw, fx, fy, ex, ey)
                            r_t2 = r_sec0 * 0.38 * (1.0 - 0.45 * t2)
                            v_t2 = np.clip(1.0 - d2 / np.maximum(r_t2, 0.0005), 0.0, 1.0)
                            vein_strength = np.maximum(vein_strength, v_t2 * 0.42)
                            vein_crease_adax = np.maximum(vein_crease_adax, np.exp(-((d2 / np.maximum(r_t2 * 1.15, 0.0008)) ** 2)) * 0.28)
                            vein_rib_abax = np.maximum(vein_rib_abax, v_t2 * 0.28)

                        if cfg["fertile"] and k in (1, 2, 3) and s0 < 0.72 and lobe_len > 0.09 and rng.random() < 0.72:
                            d_sor = np.hypot(Xw - fx, Yw - fy)
                            r_sor = lobe_half_w * rng.uniform(0.22, 0.28)
                            sor = np.clip(1.0 - d_sor / max(r_sor, 0.003), 0.0, 1.0) ** 0.65
                            sori_mask = np.maximum(sori_mask, sor)

    d_apex = np.hypot((Xw - spine_x(y_tip - 0.03)) * 2.5, (Yw - (y_tip - 0.04)) * 1.0) - 0.026
    sdf = smin_poly(sdf, d_apex, 0.008)
    sdf += (fbm_2d(size, size, octaves=4, base_res=18, seed=cfg["seed"] + 9) - 0.5) * 0.0045

    # Natural outer-margin wear
    wound_dist = np.full((size, size), 1.0, dtype=np.float32)
    dmg = cfg["damage"]
    if dmg in ("chew", "chew_small"):
        for bi in range(2 if dmg == "chew" else 1):
            by = rng.uniform(0.22, 0.72)
            bsign = rng.choice([-1.0, 1.0])
            bx = float(spine_x(by)) + bsign * (cfg["width"] * (1.0 - 0.75 * by ** 1.4) * 0.84)
            br = rng.uniform(0.025, 0.048) if dmg == "chew" else rng.uniform(0.015, 0.026)
            bn = (fbm_2d(size, size, octaves=4, base_res=14, seed=cfg["seed"] + 30 + bi) - 0.5) * 0.022
            d_bite = np.hypot(Xw - bx, Yw - by) - br + bn
            sdf = np.maximum(sdf, -d_bite)
            wound_dist = np.minimum(wound_dist, np.maximum(0.0, d_bite))
    elif dmg == "wind_split":
        sy = rng.uniform(0.32, 0.64)
        bsign = rng.choice([-1.0, 1.0])
        sx0 = float(spine_x(sy)) + bsign * (cfg["width"] * 0.42)
        sx1 = float(spine_x(sy)) + bsign * 0.49
        d_tear, _ = seg_dist_and_t(Xw, Yw, sx0, sy, sx1, sy + 0.08)
        d_tear = d_tear - 0.006 + (fbm_2d(size, size, octaves=3, base_res=18, seed=cfg["seed"] + 41) - 0.5) * 0.012
        sdf = np.maximum(sdf, -d_tear)
        wound_dist = np.minimum(wound_dist, np.maximum(0.0, d_tear))
    elif dmg == "tattered":
        for bi in range(4):
            by = rng.uniform(0.16, 0.84)
            bsign = rng.choice([-1.0, 1.0])
            bx = float(spine_x(by)) + bsign * (cfg["width"] * (1.0 - 0.75 * by ** 1.4) * rng.uniform(0.65, 1.0))
            br = rng.uniform(0.028, 0.062)
            bn = (fbm_2d(size, size, octaves=4, base_res=12, seed=cfg["seed"] + 50 + bi) - 0.5) * 0.026
            d_bite = np.hypot(Xw - bx, Yw - by) - br + bn
            sdf = np.maximum(sdf, -d_bite)
            wound_dist = np.minimum(wound_dist, np.maximum(0.0, d_bite))

    px_scale = 1.0 / size
    alpha = np.clip(0.5 - sdf / (1.6 * px_scale), 0.0, 1.0).astype(np.float32)
    in_dist = np.maximum(0.0, -sdf)

    # Fine papery organic crinkle + epidermal micro-grain (ZERO thick clay pillows!)
    papery_crinkle = fbm_2d(size, size, octaves=5, base_res=16, seed=cfg["seed"] + 61)
    cell_grain = fbm_2d(size, size, octaves=4, base_res=96, seed=cfg["seed"] + 71)
    meso_mottle = fbm_2d(size, size, octaves=5, base_res=9, seed=cfg["seed"] + 72)
    fine_mottle = fbm_2d(size, size, octaves=4, base_res=34, seed=cfg["seed"] + 73)
    speck_field = fbm_2d(size, size, octaves=3, base_res=54, seed=cfg["seed"] + 91)
    rust_specks = np.clip((speck_field - 0.79) / 0.14, 0.0, 1.0) * (0.28 + 0.72 * cfg["age"])

    # PAPER-THIN HEIGHTFIELD: delicate camber (0.14) + crisp fine vein creases (-0.28) + organic papery micro-wrinkle!
    h_adax = (
        0.14 * lobe_camber
        - 0.28 * vein_crease_adax
        + 0.12 * (papery_crinkle - 0.5)
        + 0.055 * (cell_grain - 0.5)
    )
    h_adax = gaussian_filter(h_adax, sigma=0.75).astype(np.float32)
    h_adax_norm = np.clip((h_adax - h_adax.min()) / max(h_adax.max() - h_adax.min(), 1e-5), 0.0, 1.0)

    h_abax = (0.12 * lobe_camber + 0.52 * vein_rib_abax + 0.42 * sori_mask + 0.06 * (cell_grain - 0.5))
    h_abax = gaussian_filter(h_abax, sigma=0.8).astype(np.float32)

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
        return nrm, np.clip((1.0 - nlen) / np.maximum(nlen, 0.2), 0.0, 0.35)

    nrm_adax, toks_adax = height_to_normal_and_toksvig(h_adax, strength=2.4)
    nrm_abax, toks_abax = height_to_normal_and_toksvig(h_abax, strength=2.5)

    # Fresh vibrant Scottish wild fern palette (calibrated directly to audited donor_03 & train Lab!)
    age = cfg["age"]
    if cfg["role"] == "dead":
        base_top = np.array([0.33, 0.16, 0.060], np.float32)
        dark_top = np.array([0.14, 0.068, 0.028], np.float32)
        albedo_top = dark_top + (base_top - dark_top) * meso_mottle[..., None]
        albedo_bot = albedo_top * 0.88
    else:
        young_g = np.array([0.28, 0.48, 0.12], np.float32)
        mature_g = np.array([0.14, 0.31, 0.082], np.float32)
        autumn_g = np.array([0.39, 0.37, 0.10], np.float32)
        pale_vein = np.array([0.35, 0.50, 0.16], np.float32)

        t_mat = np.clip(age * 1.15, 0.0, 1.0)
        base_c = young_g * (1.0 - t_mat) + mature_g * t_mat
        if age > 0.48:
            sen_w = np.clip((age - 0.48) * 1.65, 0.0, 0.62)
            base_c = base_c * (1.0 - sen_w) + autumn_g * sen_w

        tip_grad = np.clip(s_grid ** 1.3, 0.0, 1.0)[..., None]
        albedo_top = (
            base_c[None, None, :] * (0.76 + 0.46 * meso_mottle[..., None])
            + (young_g - base_c)[None, None, :] * (0.25 * tip_grad + 0.18 * (fine_mottle[..., None] - 0.5))
        )
        # Subtle delicate vascular crease darkening + pale translucent midvein
        groove_ao = 1.0 - 0.24 * vein_crease_adax[..., None]
        costule_pale = np.clip((v_cost - 0.42) / 0.58, 0.0, 1.0)[..., None]
        albedo_top = albedo_top * groove_ao * (1.0 - 0.42 * costule_pale) + pale_vein[None, None, :] * (0.42 * costule_pale)

        # Natural tiny rust/pollen micro-specks
        rust_col = np.array([0.26, 0.14, 0.05], np.float32)
        albedo_top = albedo_top * (1.0 - 0.62 * rust_specks[..., None]) + rust_col * (0.62 * rust_specks[..., None])

        if dmg == "bronze_tip" or age > 0.52:
            scorch_n = fbm_2d(size, size, octaves=4, base_res=10, seed=cfg["seed"] + 88)
            edge_band = np.exp(-in_dist / 0.015) * np.clip((s_grid + scorch_n - 0.68) * 2.2, 0.0, 1.0)
            scorch_col = np.array([0.36, 0.20, 0.06], np.float32)
            albedo_top = albedo_top * (1.0 - 0.72 * edge_band[..., None]) + scorch_col * (0.72 * edge_band[..., None])

        albedo_bot = albedo_top * np.array([1.14, 1.16, 1.08], np.float32) + np.array([0.03, 0.04, 0.015], np.float32)
        if cfg["fertile"]:
            sori_col = np.array([0.34, 0.21, 0.10], np.float32)
            indusium_col = np.array([0.44, 0.36, 0.22], np.float32)
            s_core = np.clip((sori_mask - 0.25) / 0.75, 0.0, 1.0)[..., None]
            s_rim = np.clip(sori_mask * (1.0 - s_core[..., 0]) * 1.4, 0.0, 1.0)[..., None]
            albedo_bot = albedo_bot * (1.0 - 0.85 * sori_mask[..., None]) + sori_col * (0.85 * s_core) + indusium_col * (0.75 * s_rim)

    wound_rim = np.exp(-wound_dist / 0.008) * (wound_dist < 0.028)
    callus_col = np.array([0.19, 0.10, 0.04], np.float32)
    albedo_top = np.clip(albedo_top * (1.0 - 0.85 * wound_rim[..., None]) + callus_col * (0.85 * wound_rim[..., None]), 0.01, 0.95)
    albedo_bot = np.clip(albedo_bot * (1.0 - 0.85 * wound_rim[..., None]) + callus_col * (0.85 * wound_rim[..., None]), 0.01, 0.95)

    thickness = np.clip(
        0.58 + 0.32 * vein_strength if cfg["role"] == "dead" else
        0.13 + 0.09 * age + 0.07 * meso_mottle + 0.70 * (vein_strength ** 0.7) + 0.55 * sori_mask + 0.50 * wound_rim,
        0.10, 0.98,
    )

    # Natural matte-satin papery woodland epidermis (0.36-0.62 adaxial, 0.72-0.90 abaxial — ZERO plastic sheen!)
    r_adax = np.clip(
        0.40 + 0.16 * meso_mottle + 0.10 * vein_crease_adax + 0.08 * age + 0.35 * wound_rim + 0.25 * rust_specks,
        0.28, 0.90,
    )
    if cfg["role"] == "dead":
        r_adax = np.clip(0.62 + 0.24 * meso_mottle, 0.48, 0.94)
    r_adax = np.sqrt(np.clip(r_adax * r_adax + 0.25 * toks_adax, 0.08, 0.95))

    r_abax = np.clip(0.75 + 0.12 * meso_mottle - 0.10 * sori_mask, 0.60, 0.95)
    r_abax = np.sqrt(np.clip(r_abax * r_abax + 0.22 * toks_abax, 0.16, 0.96))

    maps = {
        "albedo_adaxial": albedo_top,
        "albedo_abaxial": albedo_bot,
        "normal_adaxial": np.clip(nrm_adax * 0.5 + 0.5, 0.0, 1.0),
        "normal_abaxial": np.clip(nrm_abax * 0.5 + 0.5, 0.0, 1.0),
        "roughness_adaxial": r_adax,
        "roughness_abaxial": r_abax,
        "thickness": thickness,
        "height_adaxial": h_adax_norm,
        "alpha": alpha,
    }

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

    return maps, {**cfg, "width_left": width_left, "width_right": width_right, "coverage": round(float(alpha.mean()), 4)}


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hf_rgb_patch, hf_luma_patch = extract_donor_patina(DONOR_IMG, patch_size=256)
    micro_rgb_full = stochastic_tile(hf_rgb_patch, ATLAS_SIZE, seed=41)
    micro_h_full = stochastic_tile(hf_luma_patch, ATLAS_SIZE, seed=83)
    gx = cv2.Sobel(micro_h_full, cv2.CV_32F, 1, 0, ksize=3) * 2.1
    gy = cv2.Sobel(micro_h_full, cv2.CV_32F, 0, 1, ksize=3) * 2.1
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    n_det_full = np.stack([-gx * inv, -gy * inv, inv], axis=-1) * 0.5 + 0.5

    atlases_rgb = {k: np.zeros((ATLAS_SIZE, ATLAS_SIZE, 3), dtype=np.float32) for k in ("albedo_adaxial", "albedo_abaxial", "normal_adaxial", "normal_abaxial")}
    atlases_gray = {k: np.zeros((ATLAS_SIZE, ATLAS_SIZE), dtype=np.float32) for k in ("roughness_adaxial", "roughness_abaxial", "thickness", "height_adaxial", "alpha")}
    metas = []

    for idx, cfg in enumerate(ARCHETYPES):
        row, col = divmod(idx, GRID)
        maps, meta = synth_tile(cfg, size=TILE)
        y0, y1, x0, x1 = row * TILE, (row + 1) * TILE, col * TILE, (col + 1) * TILE
        a_flip = np.flipud(maps["alpha"])
        atlases_gray["alpha"][y0:y1, x0:x1] = a_flip

        # Inject Heitz-Neyret real epidermal micro-patina + RNM detail normals + Voronoi dilation per tile!
        m_rgb = micro_rgb_full[y0:y1, x0:x1]
        m_h = micro_h_full[y0:y1, x0:x1]
        n_det = n_det_full[y0:y1, x0:x1]

        alb_t = np.clip(np.flipud(maps["albedo_adaxial"]) * (1.0 + 0.95 * m_rgb) + 0.16 * m_rgb, 0.01, 0.96)
        alb_b = np.clip(np.flipud(maps["albedo_abaxial"]) * (1.0 + 0.65 * m_rgb) + 0.10 * m_rgb, 0.01, 0.96)
        nrm_t = rnm_blend(np.flipud(maps["normal_adaxial"]), n_det)
        nrm_b = np.flipud(maps["normal_abaxial"])
        rgh_t = np.clip(np.flipud(maps["roughness_adaxial"]) + 0.14 * np.abs(m_h * 4.5), 0.25, 0.94)
        rgh_b = np.flipud(maps["roughness_abaxial"])
        thk = np.flipud(maps["thickness"])
        hgt = np.flipud(maps["height_adaxial"])

        atlases_rgb["albedo_adaxial"][y0:y1, x0:x1] = dilate_from_mask(alb_t, a_flip)
        atlases_rgb["albedo_abaxial"][y0:y1, x0:x1] = dilate_from_mask(alb_b, a_flip)
        atlases_rgb["normal_adaxial"][y0:y1, x0:x1] = dilate_from_mask(nrm_t, a_flip)
        atlases_rgb["normal_abaxial"][y0:y1, x0:x1] = dilate_from_mask(nrm_b, a_flip)
        atlases_gray["roughness_adaxial"][y0:y1, x0:x1] = dilate_from_mask(rgh_t, a_flip)
        atlases_gray["roughness_abaxial"][y0:y1, x0:x1] = dilate_from_mask(rgh_b, a_flip)
        atlases_gray["thickness"][y0:y1, x0:x1] = dilate_from_mask(thk, a_flip)
        atlases_gray["height_adaxial"][y0:y1, x0:x1] = dilate_from_mask(hgt, a_flip)

        u0, u1 = col / GRID, (col + 1) / GRID
        v1, v0 = 1.0 - (row / GRID), 1.0 - ((row + 1) / GRID)
        meta["uv_rect"] = [round(u0, 5), round(v0, 5), round(u1, 5), round(v1, 5)]
        metas.append(meta)
        print(f"  v4 Archetype {idx:02d} ({cfg['role']:6s}, lobes={cfg['lobes']:2d}, dmg={cfg['damage']:10s}) cov={meta['coverage']:.3f}")

    for k, arr in atlases_rgb.items():
        Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(OUT_DIR / f"{k}.png", compress_level=4)
    for k, arr in atlases_gray.items():
        Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L").save(OUT_DIR / f"{k}.png", compress_level=4)

    # Hero 1:1 preview of archetype 05
    r5, c5 = divmod(5, GRID)
    y0, y1, x0, x1 = r5 * TILE, (r5 + 1) * TILE, c5 * TILE, (c5 + 1) * TILE
    a5 = atlases_gray["alpha"][y0:y1, x0:x1][..., None]
    t5 = np.clip((atlases_rgb["albedo_adaxial"][y0:y1, x0:x1] * a5 + 0.08 * (1.0 - a5)) * 255.0, 0, 255).astype(np.uint8)
    n5 = np.clip((atlases_rgb["normal_adaxial"][y0:y1, x0:x1] * a5 + 0.50 * (1.0 - a5)) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(np.concatenate([t5, n5], axis=1), mode="RGB").save(OUT_DIR / "archetype_05_v4_preview.jpg", quality=93)

    (OUT_DIR / "atlas_meta.json").write_text(json.dumps({
        "species": "Dryopteris dilatata",
        "version": "atlas_v4_papery_lace_rnm",
        "donor_patina": DONOR_IMG.name,
        "atlas_size": ATLAS_SIZE,
        "tile_size": TILE,
        "grid": GRID,
        "archetypes": metas,
    }, indent=2))
    print(f"Synthesized atlas_v4 (crisp papery spinulose lace + RNM patina) in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
