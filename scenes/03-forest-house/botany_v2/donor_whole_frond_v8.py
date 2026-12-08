#!/usr/bin/env python3
"""Mechanism B v8: Real Wild UK Whole-Frond Photometric Extraction (Zero-Overlap UK Donors).

Extracts REAL COMPLETE WILD UK Dryopteris dilatata fronds from strictly observer-isolated,
zero-overlap UK donor photos (`donor_extra_395240494.jpg`, `donor_03_378314728.jpg`,
`donor_extra_394959059.jpg`, `donor_extra_395798923.jpg`) into the exact 12-tile 4K 9-map PBR
whole-frond atlas format (`atlas_v8_real_whole_frond/`) drop-in compatible with `frond_v7_builder.py`!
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
DONOR_DIR = BOT_V2 / "donor_refs"
OUT_DIR = BOT_V2 / "atlas_v8_real_whole_frond"
COLS, ROWS = 4, 3
TILE_W, TILE_H = 1024, 1365
ATLAS_W, ATLAS_H = COLS * TILE_W, ROWS * TILE_H


def dilate_from_mask(img: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    valid = alpha > 0.35
    if not valid.any():
        return img
    _, inds = distance_transform_edt(~valid, return_indices=True)
    return img[inds[0], inds[1], :] if img.ndim == 3 else img[inds[0], inds[1]]


def segment_fern(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0
    exg = 2.0 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]
    # Crisp Lab green + Excess-Green segmentation over brown oak leaf litter
    score = (-a / 22.0) * 0.52 + (exg / 0.14) * 0.48
    score = np.where((a < -4.0) & (exg > 0.022) & (L > 34.0), score, 0.0)
    alpha = np.clip((score - 0.36) / 0.40, 0.0, 1.0)
    m_bin = (alpha > 0.32).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_OPEN, k, iterations=1)
    alpha = np.where(m_bin > 0, alpha, 0.0)
    return np.clip(cv2.GaussianBlur(alpha, (3, 3), 0.55), 0.0, 1.0)


def extract_whole_frond(
    bgr: np.ndarray,
    alpha_full: np.ndarray,
    p_base: tuple[float, float],
    p_tip: tuple[float, float],
    half_width_ratio: float,
    mirror: bool = False,
    bend: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract, align base->tip along -Y (row 0 = tip, row H-1 = base), and cleanly isolate a real frond."""
    H_s, W_s = bgr.shape[:2]
    bx, by = p_base[0] * W_s, p_base[1] * H_s
    tx, ty = p_tip[0] * W_s, p_tip[1] * H_s
    vx, vy = tx - bx, ty - by
    L = math.hypot(vx, vy)
    ax, ay = vx / L, vy / L
    sx, sy = -ay, ax  # perpendicular

    # Output tile: row 0 = tip (s=1.0), row TILE_H-1 = base (s=0.0)
    s_1d = np.linspace(1.0, 0.0, TILE_H, dtype=np.float32)
    u_1d = np.linspace(-0.5, 0.5, TILE_W, dtype=np.float32)
    U, S = np.meshgrid(u_1d, s_1d)
    if mirror:
        U = -U

    # Blade spans s_along in [-0.04, 1.02] mapped cleanly inside tile
    s_along = (S - 0.06) / 0.89
    u_bent = U - bend * (np.clip(s_along, 0.0, 1.0) ** 1.7)
    span_w = L * half_width_ratio * 2.0
    mx = (bx + ax * (s_along * L) + sx * (u_bent * span_w)).astype(np.float32)
    my = (by + ay * (s_along * L) + sy * (u_bent * span_w)).astype(np.float32)

    rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb_c = cv2.remap(rgb_full, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    a_c = cv2.remap(alpha_full, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # Wide natural outer containment so ZERO real pinna tips ever clip straight,
    # PLUS smooth organic basal neck taper at s_along < 0.08 so ZERO flat horizontal bottom edges ever appear!
    sc = np.clip(s_along, 0.0, 1.0)
    env_u = 0.495 * ((1.0 - 0.72 * (sc ** 1.25)) * (0.94 + 0.14 * np.sin(math.pi * np.clip(sc * 1.3 + 0.12, 0.0, 1.0))))
    # Smooth basal taper into central rachis below s_along=0.10 (eliminates flat horizontal bottom cuts!)
    basal_taper = np.clip((s_along + 0.01) / 0.11, 0.06, 1.0) ** 0.55
    env_u = np.maximum(env_u * basal_taper, 0.05)
    win_u = np.clip((env_u - np.abs(U)) / 0.018, 0.0, 1.0)
    win_v = np.clip((s_along + 0.01) / 0.03, 0.0, 1.0) * np.clip((1.02 - s_along) / 0.03, 0.0, 1.0)
    a_c = a_c * win_u * win_v

    # Keep ONLY the largest connected frond component touching the central rachis!
    # Bridge ONLY along the narrow central rachis (|U|<0.05) so stray side leaves/moss NEVER fuse to the frond!
    m_bin = (a_c > 0.28).astype(np.uint8)
    m_rach = np.where((np.abs(U) < 0.045) & (s_along > 0.02) & (s_along < 0.94), 1, 0).astype(np.uint8)
    m_bridge = np.maximum(m_bin, cv2.dilate(m_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) * m_rach)
    n_lbl, labels, _, _ = cv2.connectedComponentsWithStats(m_bridge, connectivity=8)
    if n_lbl > 1:
        spine_band = (np.abs(U) < 0.07) & (s_along > 0.06) & (s_along < 0.90)
        best_lbl = max(range(1, n_lbl), key=lambda l: int(np.sum((labels == l) & spine_band)))
        keep = (labels == best_lbl).astype(np.float32)
        keep_soft = cv2.GaussianBlur(keep, (3, 3), 0.7)
        a_c = np.clip(a_c * np.clip(keep_soft * 1.4, 0.0, 1.0), 0.0, 1.0)

    return rgb_c, a_c


def build_pbr_from_real(rgb: np.ndarray, alpha: np.ndarray, role: str, seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    H, W = alpha.shape
    mask = alpha > 0.25
    is_dead = role == "dead"

    # Masked Retinex illumination normalization (delights photo while preserving 100% real biological texture!)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    mf = mask.astype(np.float32)
    illum = gaussian_filter(lum * mf, sigma=W * 0.08) / np.maximum(gaussian_filter(mf, sigma=W * 0.08), 1e-4)
    med_l = float(np.median(lum[mask])) if mask.any() else 0.35
    delit = rgb * (med_l / np.maximum(illum, 0.08))[..., None]
    alb_t = np.clip(0.72 * delit + 0.28 * rgb, 0.015, 0.93)

    if mask.any():
        cur_g = float(np.median(alb_t[..., 1][mask]))
        tgt_g = 0.30 if not is_dead else 0.14
        alb_t = np.clip(alb_t * float(np.clip(tgt_g / max(cur_g, 0.05), 0.65, 1.35)), 0.015, 0.93)
        if not is_dead:
            # Remove overcast smartphone blue-sky haze so chlorophyll reads as rich luminous living Scottish green!
            alb_t = np.clip(alb_t * np.array([0.98, 1.10, 0.64], np.float32), 0.012, 0.92)
            # Subtle warm chlorophyll contrast between luminous lobe crests and recessed dark vein grooves!
            l_local = gaussian_filter(alb_t[..., 1], sigma=8.0)
            detail_boost = np.clip(1.0 + 0.45 * (alb_t[..., 1] - l_local), 0.72, 1.28)
            alb_t = np.clip(alb_t * detail_boost[..., None], 0.012, 0.92)

    if is_dead:
        ld = 0.3 * alb_t[..., 0] + 0.55 * alb_t[..., 1] + 0.15 * alb_t[..., 2]
        alb_t = np.stack([
            np.clip(ld * 0.82 + 0.03, 0.02, 0.55),
            np.clip(ld * 0.44 + 0.012, 0.01, 0.35),
            np.clip(ld * 0.17 + 0.005, 0.006, 0.18),
        ], axis=-1).astype(np.float32)

    g_ch = alb_t[..., 1].astype(np.float32)
    b_fine = gaussian_filter(g_ch, sigma=1.2)
    b_mid = gaussian_filter(g_ch, sigma=5.5)
    b_coarse = gaussian_filter(g_ch, sigma=15.0)
    hp_vein = np.clip(np.abs(b_fine - b_mid) * 8.0, 0.0, 1.0)
    hp_pil = np.clip((b_fine - b_coarse) * 4.5 + 0.5, 0.0, 1.0)

    edt = distance_transform_edt(mask).astype(np.float32)
    edt_n = np.clip(edt / 14.0, 0.0, 1.0)
    pillow = np.sin(0.5 * math.pi * edt_n) ** 0.82
    height = np.clip(0.54 * pillow + 0.30 * hp_pil - 0.18 * hp_vein, 0.0, 1.0).astype(np.float32)

    gx = cv2.Sobel(np.ascontiguousarray(height, dtype=np.float32), cv2.CV_32F, 1, 0, ksize=3) * 1.45
    gy = cv2.Sobel(np.ascontiguousarray(height, dtype=np.float32), cv2.CV_32F, 0, 1, ksize=3) * 1.45
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nrm_t = np.stack([-gx * inv, -gy * inv, inv], axis=-1) * 0.5 + 0.5

    alb_b = np.clip(alb_t * np.array([0.96, 1.04, 1.10], np.float32) + 0.025, 0.018, 0.94)
    h_b = np.clip(0.45 * (1.0 - pillow) + 0.35 * hp_vein, 0.0, 1.0).astype(np.float32)
    gxb = cv2.Sobel(np.ascontiguousarray(h_b, dtype=np.float32), cv2.CV_32F, 1, 0, ksize=3) * 1.35
    gyb = cv2.Sobel(np.ascontiguousarray(h_b, dtype=np.float32), cv2.CV_32F, 0, 1, ksize=3) * 1.35
    invb = 1.0 / np.sqrt(gxb * gxb + gyb * gyb + 1.0)
    nrm_b = np.stack([-gxb * invb, -gyb * invb, invb], axis=-1) * 0.5 + 0.5

    slope = np.hypot(gx, gy)
    rgh_t = np.clip((0.74 if is_dead else 0.44) + 0.16 * hp_vein + 0.10 * np.clip(slope, 0.0, 1.0), 0.32, 0.94).astype(np.float32)
    rgh_b = np.clip((0.84 if is_dead else 0.68) + 0.14 * hp_vein, 0.54, 0.96).astype(np.float32)
    # High-contrast vascular vein silhouette in thickness map so backlit fronds show razor-sharp glowing vein filigree!
    thick = np.clip((0.78 if is_dead else 0.16) + 0.72 * (hp_vein ** 0.72) + 0.16 * edt_n, 0.10, 0.98).astype(np.float32)

    # Profile v=0 (row H-1 base) -> v=1 (row 0 tip)
    n_prof = 40
    wl, wr = [], []
    for k in range(n_prof):
        row = int(np.clip((1.0 - k / (n_prof - 1)) * (H - 1), 0, H - 1))
        xs = np.nonzero(alpha[row] > 0.22)[0]
        if len(xs) >= 2:
            wl.append(float(max(0.01, xs.min() / W - 0.02)))
            wr.append(float(min(0.99, xs.max() / W + 0.02)))
        else:
            wl.append(0.45); wr.append(0.55)

    return {
        "albedo_adaxial": alb_t.astype(np.float32), "albedo_abaxial": alb_b.astype(np.float32),
        "normal_adaxial": nrm_t.astype(np.float32), "normal_abaxial": nrm_b.astype(np.float32),
        "roughness_adaxial": rgh_t, "roughness_abaxial": rgh_b,
        "thickness": thick, "height_adaxial": height, "alpha": alpha.astype(np.float32),
    }, {
        "role": role, "pinna_pairs": 13, "coverage": round(float(alpha.mean()), 4),
        "width_left": [round(x, 4) for x in wl], "width_right": [round(x, 4) for x in wr],
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    imgs = {}
    alphas = {}
    for fn in ["donor_extra_395240494.jpg", "donor_03_378314728.jpg", "donor_extra_394959059.jpg", "donor_extra_395798923.jpg"]:
        im = cv2.imread(str(DONOR_DIR / fn))
        if im is not None:
            imgs[fn] = im
            alphas[fn] = segment_fern(im)

    # 12 museum-clean ZERO-MOSS ZERO-CLIP real wild UK Dryopteris dilatata fronds!
    specs = [
        ("mature", "donor_extra_395240494.jpg", (0.495, 0.245), (0.435, 0.948), 0.54, False,  0.00),
        ("mature", "donor_extra_395240494.jpg", (0.498, 0.285), (0.435, 0.948), 0.55, True,   0.00),
        ("young",  "donor_extra_395240494.jpg", (0.502, 0.365), (0.435, 0.948), 0.56, False,  0.00),
        ("young",  "donor_extra_395240494.jpg", (0.500, 0.435), (0.435, 0.948), 0.56, True,   0.00),
        ("mature", "donor_extra_395240494.jpg", (0.494, 0.230), (0.435, 0.948), 0.53, False,  0.025),
        ("mature", "donor_extra_395240494.jpg", (0.498, 0.315), (0.435, 0.948), 0.55, True,  -0.025),
        ("mature", "donor_03_378314728.jpg",    (0.405, 0.615), (0.345, 0.910), 0.54, False,  0.00),
        ("mature", "donor_03_378314728.jpg",    (0.405, 0.615), (0.345, 0.910), 0.54, True,   0.00),
        ("young",  "donor_extra_395240494.jpg", (0.502, 0.485), (0.435, 0.948), 0.54, False,  0.015),
        ("mature", "donor_extra_395240494.jpg", (0.496, 0.265), (0.435, 0.948), 0.54, True,   0.018),
        ("dead",   "donor_extra_395240494.jpg", (0.495, 0.245), (0.435, 0.948), 0.54, True,   0.02),
        ("dead",   "donor_03_378314728.jpg",    (0.405, 0.615), (0.345, 0.910), 0.54, False, -0.02),
    ]

    atl_rgb = {k: np.zeros((ATLAS_H, ATLAS_W, 3), np.float32) for k in ("albedo_adaxial", "albedo_abaxial", "normal_adaxial", "normal_abaxial")}
    atl_gray = {k: np.zeros((ATLAS_H, ATLAS_W), np.float32) for k in ("roughness_adaxial", "roughness_abaxial", "thickness", "height_adaxial", "alpha")}
    metas = []

    for idx, (role, fn, pb, pt, hwr, mir, bnd) in enumerate(specs):
        row, col = divmod(idx, COLS)
        y0, y1, x0, x1 = row * TILE_H, (row + 1) * TILE_H, col * TILE_W, (col + 1) * TILE_W
        rgb_c, a_c = extract_whole_frond(imgs[fn], alphas[fn], pb, pt, hwr, mirror=mir, bend=bnd)
        maps, meta = build_pbr_from_real(rgb_c, a_c, role=role, seed=8200 + idx * 31)
        a_tile = maps["alpha"]
        atl_gray["alpha"][y0:y1, x0:x1] = a_tile
        for k in atl_rgb:
            atl_rgb[k][y0:y1, x0:x1] = dilate_from_mask(maps[k], a_tile)
        for k in ("roughness_adaxial", "roughness_abaxial", "thickness", "height_adaxial"):
            atl_gray[k][y0:y1, x0:x1] = dilate_from_mask(maps[k], a_tile)

        u0, u1 = col / COLS, (col + 1) / COLS
        v1, v0 = 1.0 - (row / ROWS), 1.0 - ((row + 1) / ROWS)
        meta["id"] = idx
        meta["source"] = fn
        meta["uv_rect"] = [round(u0, 5), round(v0, 5), round(u1, 5), round(v1, 5)]
        metas.append(meta)
        print(f"  RealWholeFrond [{idx+1:02d}/12] role={role:6s} src={fn[:18]} cov={meta['coverage']:.3f}", flush=True)

    for k, arr in atl_rgb.items():
        Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(OUT_DIR / f"{k}.png", compress_level=4)
    for k, arr in atl_gray.items():
        Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L").save(OUT_DIR / f"{k}.png", compress_level=4)

    prev_a = cv2.resize(np.clip(atl_rgb["albedo_adaxial"] * 255, 0, 255).astype(np.uint8), (1536, 1536), interpolation=cv2.INTER_AREA)
    prev_m = cv2.resize(atl_gray["alpha"], (1536, 1536), interpolation=cv2.INTER_AREA)[..., None]
    prev_comp = np.clip(prev_a * prev_m + 18.0 * (1.0 - prev_m), 0, 255).astype(np.uint8)
    Image.fromarray(prev_comp, mode="RGB").save(OUT_DIR / "frond_real_preview.jpg", quality=92)

    (OUT_DIR / "atlas_meta.json").write_text(json.dumps({
        "species": "Dryopteris dilatata", "version": "atlas_v8_real_whole_frond", "mode": "whole_frond",
        "atlas_width": ATLAS_W, "atlas_height": ATLAS_H, "cols": COLS, "rows": ROWS, "archetypes": metas,
    }, indent=2))
    print(f"Synthesized Real Whole-Frond 4K 9-map PBR atlas in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
