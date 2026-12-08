#!/usr/bin/env python3
"""Calibrate 2048x2048 rain-soaked Scottish Highland PBR textures for Scene 03 Step 3B hero assets:
  1. sitka_bark_hl_*   — dark rain-soaked Scottish Sitka spruce bark (matched to plate.jpg's
                         rich charcoal-umber bark scales, subtle damp pale lichen flecks,
                         deep fissure AO & glossy wet rain-runoff roughness!)
  2. pole_timber_hl_*  — weathered creosoted Scots pine utility pole timber (silvery-brown
                         vertical wood grain, dark damp creosote streaks, checking relief)
  3. sitka_bough_hl_*  — wet deep Highland Sitka spruce overhanging needles (alpha-cutout RGBA)
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "scenes/03-forest-house/terrain/hero_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SZ = (2048, 2048)


def load_rgb(p: Path, sz=SZ) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB").resize(sz, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def load_gray(p: Path, sz=SZ) -> np.ndarray:
    """Safely decode both 8-bit AND 16-bit (uint16) grayscale PNGs into linear [0..1] float32 BEFORE resizing!"""
    im = Image.open(p)
    arr = np.asarray(im, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    scale = 65535.0 if (im.mode in ("I;16", "I;16B", "I;16L", "I") or arr.max() > 255.5) else 255.0
    arr = np.clip(arr / scale, 0.0, 1.0)
    if (arr.shape[1], arr.shape[0]) != sz:
        arr = np.asarray(Image.fromarray(arr, mode="F").resize(sz, Image.Resampling.LANCZOS), dtype=np.float32)
    return np.clip(arr, 0.0, 1.0)


def dilate_rgb_by_alpha(rgb: np.ndarray, alpha: np.ndarray, iters: int = 8) -> np.ndarray:
    """Push valid needle RGB into transparent background pixels so GPU mipmaps never bleed dark halos!"""
    out = rgb.copy()
    mask = alpha > 0.05
    for _ in range(iters):
        if mask.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(alpha.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sm = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            sr = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            acc += sr * sm[:, :, None]
            cnt += sm.astype(np.float32)
        fill = (~mask) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = acc[fill] / cnt[fill, None]
        mask = mask | fill
    return out


def build_feathery_conifer_spray_atlas(out_rgba: Path, out_nrm: Path):
    """Bake a 2048x2048 4x4 (16 distinct 512x512 cells, 2x supersampled 1024->512) feathery conifer/hemlock
    terminal needle-spray atlas (Astra + Fable Round 2 contract):
      - True single-rachis feathery terminal sprays (8-22cm physical scale, fine 10-22mm tapered needles!)
      - Cells 0-3 : lush pendulous curtain branchlets (2-3 forked shootlets, serrated fringe)
      - Cells 4-7 : slender outer leaders & wispy airy tips (45-60% fringe porosity)
      - Cells 8-11: dense mid-bough overlapping glaucous blue-green sprays
      - Cells 12-15: weathered sparse lower-canopy twigs with bare reddish-brown wood & patchy needles
      - True area-averaged coverage alpha + dilated edge RGB + UV-aligned tangent normal map!
    """
    from PIL import ImageDraw
    CELL_OUT = 512
    SS = 2
    CELL_HI = CELL_OUT * SS  # 1024x1024 supersampled per cell
    ATLAS_SZ = CELL_OUT * 4  # 2048x2048

    atlas_rgb = np.zeros((ATLAS_SZ, ATLAS_SZ, 3), dtype=np.float32)
    atlas_a = np.zeros((ATLAS_SZ, ATLAS_SZ), dtype=np.float32)
    atlas_nx = np.full((ATLAS_SZ, ATLAS_SZ), 0.5, dtype=np.float32)
    atlas_ny = np.full((ATLAS_SZ, ATLAS_SZ), 0.5, dtype=np.float32)
    atlas_nz = np.full((ATLAS_SZ, ATLAS_SZ), 1.0, dtype=np.float32)

    # Cell archetype definitions: (n_subshoots, needle_density, needle_len_px, health, spread)
    cell_specs = [
        # Row 0: Lush pendulous curtain sprays (hemlock / Sitka feathery flat-fanned curtains)
        (10, 2.35, 92, 1.00, 1.00), (12, 2.25, 86, 0.96, 1.04),
        (10, 2.40, 96, 0.94, 0.96), (11, 2.20, 88, 0.98, 1.05),
        # Row 1: Slender wispy outer leaders & airy silhouette tips
        (7,  1.85, 78, 1.00, 0.80), (8,  1.80, 82, 0.95, 0.85),
        (6,  1.70, 74, 0.92, 0.76), (8,  1.90, 84, 0.96, 0.88),
        # Row 2: Rich mid-bough feathery blue-green Sitka/hemlock fans
        (12, 2.65, 94, 0.92, 1.02), (13, 2.60, 88, 0.88, 1.08),
        (11, 2.55, 98, 0.90, 0.98), (12, 2.45, 90, 0.85, 1.00),
        # Row 3: Weathered / sparse / semi-bare lower twigs
        (8,  1.15, 72, 0.55, 0.92), (9,  1.05, 68, 0.48, 0.94),
        (7,  0.90, 64, 0.42, 0.84), (8,  1.25, 76, 0.60, 0.90),
    ]

    for ci, (n_sub, ndens, nlen_base, health, spread) in enumerate(cell_specs):
        rng = np.random.default_rng(7100 + ci * 97)
        im_col = Image.new("RGBA", (CELL_HI, CELL_HI), (0, 0, 0, 0))
        im_nrm = Image.new("RGB", (CELL_HI, CELL_HI), (128, 128, 255))
        dc = ImageDraw.Draw(im_col, "RGBA")
        dn = ImageDraw.Draw(im_nrm, "RGB")

        # Main woody rachis runs bottom-center (512, 980) -> top (512 + curve, 70..130)
        pad = 44
        base_x, base_y = CELL_HI * 0.50, CELL_HI - pad
        tip_y = pad + float(rng.uniform(18, 85))
        curve_x = float(rng.uniform(-95, 95))
        curve_s = float(rng.uniform(-55, 55))

        def eval_rachis(t):
            x = base_x + curve_x * (t ** 1.45) + curve_s * np.sin(t * np.pi)
            y = base_y + (tip_y - base_y) * t
            return x, y

        def draw_needle_spray(p_list, n_scale, w_twig0, w_twig1, lush):
            # 1. Draw subtle dark underside needles first (depth layering!)
            # 2. Draw woody reddish-brown twig rachis
            # 3. Draw crisp upper-side fine tapered conifer needles in glaucous cool Highland green-blue!
            pts_arr = np.array(p_list, dtype=np.float32)
            seg_d = np.diff(pts_arr, axis=0)
            seg_l = np.hypot(seg_d[:, 0], seg_d[:, 1])
            tot_l = float(seg_l.sum())
            if tot_l < 15.0:
                return
            cum_l = np.concatenate([[0.0], np.cumsum(seg_l)])

            def sample_poly(s_frac):
                target = np.clip(s_frac, 0.0, 1.0) * tot_l
                k = int(np.searchsorted(cum_l, target, side="right")) - 1
                k = max(0, min(len(p_list) - 2, k))
                u = (target - cum_l[k]) / max(seg_l[k], 1e-4)
                px = pts_arr[k, 0] * (1 - u) + pts_arr[k + 1, 0] * u
                py = pts_arr[k, 1] * (1 - u) + pts_arr[k + 1, 1] * u
                tx = seg_d[k, 0] / max(seg_l[k], 1e-4)
                ty = seg_d[k, 1] / max(seg_l[k], 1e-4)
                return px, py, tx, ty

            n_needles = int((tot_l / 2.2) * ndens * lush)
            # Layer 0 (underside darker needles) & Layer 2 (top bright cool-glaucous needles)
            for layer in (0, 1):
                if layer == 1:
                    # Draw thin curved reddish-brown woody rachis between bottom & top needle ranks!
                    for k in range(len(p_list) - 1):
                        f0 = k / max(len(p_list) - 1, 1)
                        wt = max(2, int(round(w_twig0 * (1 - f0) + w_twig1 * f0)))
                        dc.line([tuple(pts_arr[k]), tuple(pts_arr[k + 1])], fill=(46, 36, 29, 255), width=wt)
                        dn.line([tuple(pts_arr[k]), tuple(pts_arr[k + 1])], fill=(128, 134, 245), width=wt)

                cnt = int(n_needles * (0.50 if layer == 0 else 0.78))
                for ni in range(cnt):
                    sf = float(rng.uniform(0.03, 0.995))
                    # Sparse weathered branches drop patches of needles
                    if health < 0.7 and rng.random() > (0.35 + 0.65 * health):
                        continue
                    px, py, tx, ty = sample_poly(sf)
                    sgn = -1.0 if (ni & 1) == 0 else 1.0
                    # Feathery forward-swept conifer needle angle (28..64 deg, tighter near shoot tip!)
                    ang_deg = float(rng.uniform(28.0, 64.0)) * (1.0 - 0.36 * (sf ** 1.5))
                    ang = np.radians(ang_deg) * sgn
                    ca, sa = np.cos(ang), np.sin(ang)
                    dx = tx * ca - ty * sa
                    dy = tx * sa + ty * ca
                    # Tapered needle length envelope: shorter at base & very tip, feathery irregular lengths (hemlock/Sitka!)
                    env = (0.62 + 0.42 * np.sin(sf * np.pi * 0.88)) * (1.0 - 0.38 * (sf ** 3.2))
                    nl = nlen_base * n_scale * env * float(rng.uniform(0.65, 1.20))
                    if nl < 8.0:
                        continue
                    # Gentle natural curve on each needle
                    bend = float(rng.uniform(-0.14, 0.14)) * nl
                    mx = px + dx * (nl * 0.55) - dy * bend
                    my = py + dy * (nl * 0.55) + dx * bend
                    ex = px + dx * nl - dy * (bend * 1.4)
                    ey = py + dy * nl + dx * (bend * 1.4)
                    # Crisp tapered conifer needle width (~6-9 px at 1024px -> 3-4.5 px at 512px -> clean feathery fronds!)
                    nw = max(4.2, float(rng.uniform(6.2, 9.4)) * (0.78 + 0.22 * n_scale))
                    # Perpendicular for tapered polygon needle (sharp tapered tip!)
                    nx_p, ny_p = -dy, dx
                    p0 = (px + nx_p * nw * 0.52, py + ny_p * nw * 0.52)
                    p1 = (px - nx_p * nw * 0.52, py - ny_p * nw * 0.52)
                    p2 = (mx - nx_p * nw * 0.38, my - ny_p * nw * 0.38)
                    p3 = (ex, ey)
                    p4 = (mx + nx_p * nw * 0.38, my + ny_p * nw * 0.38)

                    # Authentic cool damp Highland Sitka/hemlock needle palette (de-lit sRGB, slightly blue-grey glaucous!)
                    # Outer new shoots slightly cooler/brighter; inner/underside needles deeper dark pine; weathered cells get russet-olive touches!
                    tip_fresh = 0.72 + 0.34 * sf
                    if layer == 0:
                        tip_fresh *= 0.68
                    is_old = (health < 0.7 and rng.random() < 0.35) or (sf < 0.28 and rng.random() < 0.18)
                    if is_old:
                        r_c = int(np.clip(rng.uniform(58, 82) * tip_fresh, 18, 125))
                        g_c = int(np.clip(rng.uniform(54, 72) * tip_fresh, 18, 118))
                        b_c = int(np.clip(rng.uniform(38, 52) * tip_fresh, 14, 95))
                    else:
                        # Subtle cool blue-grey glaucous needle surface matching the reference photo's cool conifer foliage!
                        v = float(rng.uniform(0.84, 1.16)) * tip_fresh
                        r_c = int(np.clip(48 * v, 16, 115))
                        g_c = int(np.clip(70 * v, 24, 145))
                        b_c = int(np.clip(62 * v, 22, 132))
                    dc.polygon([p0, p1, p2, p3, p4], fill=(r_c, g_c, b_c, 255))

                    # UV-aligned tangent normal tilted gently outward along needle side + skyward Z!
                    gnx = float(np.clip(0.5 + 0.32 * sgn * nx_p + 0.12 * dx, 0.12, 0.88))
                    gny = float(np.clip(0.5 + 0.32 * sgn * ny_p + 0.12 * dy, 0.12, 0.88))
                    gnz = float(np.clip(0.76 if layer == 1 else 0.56, 0.45, 0.96))
                    dn.polygon([p0, p1, p2, p3, p4], fill=(int(gnx * 255), int(gny * 255), int(gnz * 255)))

        # Build main curved rachis polyline
        main_pts = [eval_rachis(k / 10.0) for k in range(11)]
        # Build asymmetric alternating lateral shootlets + order-2 feathery sub-shootlets (realistic conifer spray fan!)
        sub_list = []
        for si in range(n_sub):
            sf = 0.10 + (si / max(n_sub, 1)) * 0.78 + float(rng.uniform(-0.03, 0.03))
            sf = float(np.clip(sf, 0.08, 0.88))
            sx0, sy0 = eval_rachis(sf)
            sx1, sy1 = eval_rachis(min(1.0, sf + 0.05))
            tl = max(np.hypot(sx1 - sx0, sy1 - sy0), 1e-4)
            tx, ty = (sx1 - sx0) / tl, (sy1 - sy0) / tl
            sgn = -1.0 if (si & 1) == 0 else 1.0
            fang = np.radians(float(rng.uniform(36.0, 62.0)) * spread) * sgn
            ca, sa = np.cos(fang), np.sin(fang)
            dx, dy = tx * ca - ty * sa, tx * sa + ty * ca
            sub_len = float(rng.uniform(260.0, 440.0)) * (1.12 - 0.68 * sf) * spread
            c_bend = float(rng.uniform(-0.16, 0.16)) * sub_len
            spts = []
            for sk in range(7):
                u = sk / 6.0
                x = sx0 + dx * (sub_len * u) - dy * (c_bend * u * u)
                y = sy0 + dy * (sub_len * u) + dx * (c_bend * u * u)
                x = float(np.clip(x, pad * 0.5, CELL_HI - pad * 0.5))
                y = float(np.clip(y, pad * 0.5, CELL_HI - pad * 0.5))
                spts.append((x, y))
            sub_list.append((spts, 0.84 + 0.16 * (1.0 - sf)))
            # Add 2 fine order-2 feathery twiglets on longer lower lateral shoots for authentic hemlock/Sitka lace!
            if sub_len > 230.0 and sf < 0.65:
                for tj in (2, 4):
                    ox, oy = spts[tj]
                    tdir_x = spts[min(6, tj + 1)][0] - spts[max(0, tj - 1)][0]
                    tdir_y = spts[min(6, tj + 1)][1] - spts[max(0, tj - 1)][1]
                    tdl = max(np.hypot(tdir_x, tdir_y), 1e-4)
                    tdir_x /= tdl; tdir_y /= tdl
                    tsgn = 1.0 if tj == 2 else -1.0
                    tang = np.radians(float(rng.uniform(32.0, 50.0))) * tsgn
                    tca, tsa = np.cos(tang), np.sin(tang)
                    tdx, tdy = tdir_x * tca - tdir_y * tsa, tdir_x * tsa + tdir_y * tca
                    tlen = sub_len * float(rng.uniform(0.32, 0.48))
                    tpts = [
                        (float(np.clip(ox + tdx * tlen * u, pad * 0.4, CELL_HI - pad * 0.4)),
                         float(np.clip(oy + tdy * tlen * u, pad * 0.4, CELL_HI - pad * 0.4)))
                        for u in (0.0, 0.35, 0.70, 1.0)
                    ]
                    sub_list.append((tpts, 0.68))

        # Draw lateral shootlets first, then main rachis on top for natural layering
        for spts, sc in sub_list:
            draw_needle_spray(spts, sc, 7, 3, 0.92)
        draw_needle_spray(main_pts, 1.0, 11, 4, 1.0)

        # Area-averaged 2x downsample (1024 -> 512) in LINEAR light for alpha-weighted RGB + exact coverage alpha!
        hi_rgba = np.asarray(im_col, dtype=np.float32) / 255.0
        hi_a = hi_rgba[:, :, 3]
        hi_lin = np.power(np.clip(hi_rgba[:, :, :3], 1e-4, 1.0), 2.2) * hi_a[:, :, None]
        # Exact 2x2 box area-average
        a_lo = hi_a.reshape(CELL_OUT, SS, CELL_OUT, SS).mean(axis=(1, 3))
        lin_lo = hi_lin.reshape(CELL_OUT, SS, CELL_OUT, SS, 3).mean(axis=(1, 3))
        rgb_lin = np.where(a_lo[:, :, None] > 1e-4, lin_lo / np.maximum(a_lo[:, :, None], 1e-4), 0.0)
        rgb_srgb = np.power(np.clip(rgb_lin, 0.0, 1.0), 1.0 / 2.2)
        rgb_srgb = dilate_rgb_by_alpha(rgb_srgb, a_lo, iters=10)

        hi_n = np.asarray(im_nrm, dtype=np.float32) / 255.0
        n_lo = hi_n.reshape(CELL_OUT, SS, CELL_OUT, SS, 3).mean(axis=(1, 3))
        n_lo = dilate_rgb_by_alpha(n_lo, a_lo, iters=6)

        row, col = ci // 4, ci % 4
        y0, y1 = row * CELL_OUT, (row + 1) * CELL_OUT
        x0, x1 = col * CELL_OUT, (col + 1) * CELL_OUT
        atlas_rgb[y0:y1, x0:x1] = rgb_srgb
        atlas_a[y0:y1, x0:x1] = a_lo
        atlas_nx[y0:y1, x0:x1] = n_lo[:, :, 0]
        atlas_ny[y0:y1, x0:x1] = n_lo[:, :, 1]
        atlas_nz[y0:y1, x0:x1] = n_lo[:, :, 2]

    rgba_u8 = np.round(np.clip(np.concatenate([atlas_rgb, atlas_a[:, :, None]], axis=-1), 0, 1) * 255).astype(np.uint8)
    nrm_u8 = np.round(np.clip(np.stack([atlas_nx, atlas_ny, atlas_nz], axis=-1), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(rgba_u8, mode="RGBA").save(out_rgba, optimize=True)
    Image.fromarray(nrm_u8, mode="RGB").save(out_nrm, optimize=True)
    print(f"  sitka_bough_hl : baked 2048x2048 4x4 feathery conifer spray atlas! mean alpha={atlas_a.mean():.3f}, cov(>0.3)={(atlas_a>0.3).mean():.3f}")


def save_pbr(prefix: str, alb: np.ndarray, nrm: np.ndarray, orm: np.ndarray):
    Image.fromarray(np.round(np.clip(alb, 0, 1) * 255).astype(np.uint8)).save(OUT_DIR / f"{prefix}_alb.jpg", quality=93)
    Image.fromarray(np.round(np.clip(nrm, 0, 1) * 255).astype(np.uint8)).save(OUT_DIR / f"{prefix}_nrm.png", optimize=True)
    Image.fromarray(np.round(np.clip(orm, 0, 1) * 255).astype(np.uint8)).save(OUT_DIR / f"{prefix}_orm.png", optimize=True)


def main():
    print("=== Calibrating 2K Hero PBR Maps (Sitka Bark, Utility Pole Timber, Sitka Boughs) ===")

    # 1. TRUE-COLOR Wet Scottish Sitka Spruce Bark (16-bit uint16 displacement decode + zero fake darkening/desaturation!)
    bdir = ROOT / "scenes/03-forest-house/assets/materials_v2/sitka_bark_seamless"
    b_alb = load_rgb(bdir / "albedo.png")
    b_nrm = load_rgb(bdir / "normal.png")
    b_rgh = load_gray(bdir / "roughness.png")
    b_dsp = load_gray(bdir / "displacement.png")
    # Normalize 16-bit displacement gently using robust [P2..P98] span so bark plates & deep fissures span true [0..1]!
    d_lo, d_hi = float(np.percentile(b_dsp, 2.0)), float(np.percentile(b_dsp, 98.0))
    b_dsp_n = np.clip((b_dsp - d_lo) / max(d_hi - d_lo, 1e-4), 0.0, 1.0)

    # Preserve 100% TRUE chromaticity of the scanned Sitka bark (reddish-brown scales, pale Highland lichen, moss flecks)!
    # De-light baked camera shadow from the raw photo scan (raw sRGB ~50 -> true physical unshaded bark albedo sRGB ~98-106,
    # linear ~0.11-0.14) so honest ORM.r AO + shade_highland_pbr reveal real bark color & scaly relief without any post hacks!
    lin = np.power(np.clip(b_alb, 1e-4, 1.0), 2.2)
    de_ao = 1.0 + 0.45 * (1.0 - b_dsp_n)  # gently un-bake dark fissure shadows before runtime ORM AO
    bark_lin = np.clip(lin * 2.85 * de_ao[:, :, None], 0.0, 0.88)
    bark_srgb = np.power(bark_lin, 1.0 / 2.2)

    # Derive crisp crevice AO purely in ORM.r from true 16-bit height (never multiplied into albedo!)
    ao = np.clip(0.32 + 0.68 * (b_dsp_n ** 0.85), 0.28, 1.0)
    # Preserve honest scanned normal relief without over-exaggerating vertical streaks
    nx = np.clip((b_nrm[:, :, 0] * 2 - 1) * 1.25, -0.86, 0.86)
    ny = np.clip((b_nrm[:, :, 1] * 2 - 1) * 1.25, -0.86, 0.86)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.16, 1.0))
    bark_nrm = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    # Real wet-vs-fissure roughness spread: wet raised bark plates (0.28..0.42) vs matte deep fissures (0.68..0.88)!
    r_lo, r_hi = float(np.percentile(b_rgh, 5.0)), float(np.percentile(b_rgh, 95.0))
    r_n = np.clip((b_rgh - r_lo) / max(r_hi - r_lo, 1e-4), 0.0, 1.0)
    bark_rgh = np.clip(0.28 + 0.24 * r_n + 0.36 * (1.0 - b_dsp_n), 0.24, 0.90)
    bark_orm = np.stack([ao, bark_rgh, np.zeros_like(ao), b_dsp_n], axis=-1)
    save_pbr("sitka_bark_hl", bark_srgb, bark_nrm, bark_orm)
    print(f"  sitka_bark_hl  : TRUE-COLOR 16-bit! sRGB={ (bark_srgb*255).mean((0,1)).round(1).tolist() } "
          f"AO[p5/50/95]={np.percentile(ao,[5,50,95]).round(2).tolist()} "
          f"RGH[p5/50/95]={np.percentile(bark_rgh,[5,50,95]).round(2).tolist()} "
          f"H[p5/50/95]={np.percentile(b_dsp_n,[5,50,95]).round(2).tolist()}")

    # 1B. TRUE-COLOR 8K Quixel Megascans Scottish Silver Birch Bark (1:2 aspect ratio 1024x2048!)
    qbirch = ROOT / "scenes/03-forest-house/quixel_refs/silver_birch_bark"
    for_dir = ROOT / "scenes/03-forest-house/terrain/forest_assets"
    if (qbirch / "Silver_Birch_Bark_tdnifdqt_8K_BaseColor.jpg").exists():
        bsz = (1024, 2048)
        qb_alb = load_rgb(qbirch / "Silver_Birch_Bark_tdnifdqt_8K_BaseColor.jpg", sz=bsz)
        qb_nrm = load_rgb(qbirch / "Silver_Birch_Bark_tdnifdqt_8K_Normal.jpg", sz=bsz)
        qb_ao  = load_gray(qbirch / "Silver_Birch_Bark_tdnifdqt_8K_AO.jpg", sz=bsz)
        qb_rgh = load_gray(qbirch / "Silver_Birch_Bark_tdnifdqt_8K_Roughness.jpg", sz=bsz)
        qb_dsp = load_gray(qbirch / "Silver_Birch_Bark_tdnifdqt_8K_Displacement.jpg", sz=bsz)
        # Preserve authentic Quixel papery silver-birch bark: gently lift clean papery zones toward cool wet silver-ivory
        # while keeping every dark horizontal lenticel, peeling bark shadow & amber-brown knot 100% crisp!
        qb_lin = np.power(np.clip(qb_alb, 1e-4, 1.0), 2.2)
        qb_lum = 0.2126 * qb_lin[:, :, 0] + 0.7152 * qb_lin[:, :, 1] + 0.0722 * qb_lin[:, :, 2]
        papery = np.clip((qb_lum - 0.14) / 0.20, 0.0, 1.0)
        # Subtle cool-silvery shift ONLY on pale papery plates (linear ~0.26..0.34, never chalky flat 0.60!)
        silver_col = np.stack([qb_lum * 1.18, qb_lum * 1.22, qb_lum * 1.26], axis=-1)
        qb_out_lin = np.clip(qb_lin * (1.0 - 0.58 * papery[:, :, None]) + silver_col * (0.58 * papery[:, :, None]), 0.0, 0.42)
        qb_out_srgb = np.power(qb_out_lin, 1.0 / 2.2)
        qb_orm = np.stack([np.clip(qb_ao, 0.25, 1.0), np.clip(qb_rgh, 0.35, 0.95), np.zeros_like(qb_ao)], axis=-1)
        Image.fromarray(np.round(np.clip(qb_out_srgb, 0, 1) * 255).astype(np.uint8)).save(for_dir / "birch_bark_alb.jpg", quality=93)
        Image.fromarray(np.round(np.clip(qb_nrm, 0, 1) * 255).astype(np.uint8)).save(for_dir / "birch_bark_nrm.jpg", quality=92)
        Image.fromarray(np.round(np.clip(qb_orm, 0, 1) * 255).astype(np.uint8)).save(for_dir / "birch_bark_orm.jpg", quality=92)
        print(f"  birch_bark     : 1024x2048 1:2 Quixel 8K Silver Birch! sRGB={ (qb_out_srgb*255).mean((0,1)).round(1).tolist() } "
              f"p90={ (np.percentile(qb_out_srgb,90,(0,1))*255).round(1).tolist() }")

    # 2. Weathered Creosoted Scots Pine UK Utility Pole Timber
    #    Built DIRECTLY from genuine 2K Poly Haven CC0 photogrammetry scan (rough_wood_polyhaven):
    #    real weathered splits, wood knots, splinter scars, fiber grain, normal, AO, roughness & 16-bit displacement!
    pdir = ROOT / "scenes/03-forest-house/assets/materials_v2/rough_wood_polyhaven"
    p_alb = load_rgb(pdir / "diffuse_2k.png")
    p_nrm = load_rgb(pdir / "nor_gl_2k.png")
    p_arm = load_rgb(pdir / "arm_2k.png")
    p_dsp_raw = np.asarray(Image.open(pdir / "displacement_2k.png").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32)
    p_dsp = np.clip(p_dsp_raw / (65535.0 if p_dsp_raw.max() > 256.0 else 255.0), 0.0, 1.0)

    plin = np.power(np.clip(p_alb, 1e-4, 1.0), 2.2)
    plum = 0.2126 * plin[:, :, 0] + 0.7152 * plin[:, :, 1] + 0.0722 * plin[:, :, 2]
    # Calibrate to rain-soaked Scottish Highland creosoted Scots pine (rich dark silvery-brown wood!)
    pole_lin = np.empty_like(plin)
    pole_lin[:, :, 0] = (plin[:, :, 0] * 0.62 + plum * 0.38) * 0.44
    pole_lin[:, :, 1] = (plin[:, :, 1] * 0.60 + plum * 0.40) * 0.41
    pole_lin[:, :, 2] = (plin[:, :, 2] * 0.54 + plum * 0.46) * 0.35
    p_ao = np.clip(p_arm[:, :, 0] * (0.68 + 0.42 * p_dsp), 0.16, 1.0)
    pole_lin *= (0.72 + 0.42 * p_dsp)[:, :, None]
    pole_srgb = np.power(np.clip(pole_lin, 0.0, 1.0), 1.0 / 2.2)

    # Preserve authentic scanned normal map with subtle Highland grazing relief boost
    pnx = np.clip((p_nrm[:, :, 0] * 2.0 - 1.0) * 1.45, -0.88, 0.88)
    pny = np.clip((p_nrm[:, :, 1] * 2.0 - 1.0) * 1.45, -0.88, 0.88)
    pnz = np.sqrt(np.clip(1.0 - pnx * pnx - pny * pny, 0.14, 1.0))
    pole_nrm = np.stack([pnx * 0.5 + 0.5, pny * 0.5 + 0.5, pnz * 0.5 + 0.5], axis=-1)
    # Wet rain-darkened pole roughness: damp weathered wood sheen (0.36..0.78), rougher deep drying splits
    pole_rgh = np.clip(0.32 + 0.46 * p_arm[:, :, 1] + 0.12 * (1.0 - p_dsp), 0.30, 0.88)
    pole_orm = np.stack([p_ao, pole_rgh, np.zeros_like(p_ao), p_dsp], axis=-1)
    save_pbr("pole_timber_hl", pole_srgb, pole_nrm, pole_orm)
    print(f"  pole_timber_hl : REAL 2K PHOTOGRAMMETRY rough_wood! mean sRGB={(pole_srgb*255).mean((0,1)).round(1).tolist()} rough={pole_rgh.mean():.2f}")

    # 3. Brand-New 2048x2048 4x4 Botanical Feathery Conifer/Hemlock Terminal Spray Atlas!
    build_feathery_conifer_spray_atlas(OUT_DIR / "sitka_bough_hl_rgba.png", OUT_DIR / "sitka_bough_hl_nrm.png")


if __name__ == "__main__":
    main()
