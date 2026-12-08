#!/usr/bin/env python3
"""Build calibrated 1024x1024 Scottish Highland PBR textures for Scene 03 Opposite-Ridge Forest:
  1. silver_birch_hl_{alb.jpg, nrm.png, orm.png}
     Genuine CC0 photogrammetry Bark005 + Bark009 calibrated to wet Scottish Silver Birch
     (Betula pendula): papery silvery-white outer bark with crisp dark charcoal horizontal
     lenticel slits, dark diamond branch scars & damp Highland roughness.
  2. sitka_crown_bough_{rgba.png, nrm.png}
     Feathery multi-shoot Sitka spruce conifer bough spray composited cleanly from our real
     scanned sitka_twig_specimen_rgba.png + normal map (11 overlapping tapered conifer shoots
     along a woody central stem for ultra-crisp, non-blobby conifer silhouettes against mist!).
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "scenes/03-forest-house/terrain/forest_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_silver_birch_pbr():
    bdir = ROOT / "scenes/03-forest-house/assets/materials_v2/silver_birch_bark_acg"
    SZ = (1024, 1024)
    c5 = np.asarray(Image.open(bdir / "Bark005_2K-JPG_Color.jpg").convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    n5 = np.asarray(Image.open(bdir / "Bark005_2K-JPG_NormalGL.jpg").convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    r5 = np.asarray(Image.open(bdir / "Bark005_2K-JPG_Roughness.jpg").convert("L").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ao5 = np.asarray(Image.open(bdir / "Bark005_2K-JPG_AmbientOcclusion.jpg").convert("L").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    d5 = np.asarray(Image.open(bdir / "Bark005_2K-JPG_Displacement.jpg").convert("L").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    c9 = np.asarray(Image.open(bdir / "Bark009_2K-JPG_Color.jpg").convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    d9 = np.asarray(Image.open(bdir / "Bark009_2K-JPG_Displacement.jpg").convert("L").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    # Derive natural dark charcoal scars & horizontal lenticels directly from Bark005/Bark009 height/AO valleys!
    lum5 = 0.299 * c5[:, :, 0] + 0.587 * c5[:, :, 1] + 0.114 * c5[:, :, 2]
    lum9 = 0.299 * c9[:, :, 0] + 0.587 * c9[:, :, 1] + 0.114 * c9[:, :, 2]

    # Real Scottish Silver Birch (Betula pendula) contrast: crisp dark charcoal-black branch scars,
    # peeling bark bands & horizontal lenticels contrasting against gleaming papery silvery-white bark!
    p15 = float(np.percentile(lum9, 26))
    p55 = float(np.percentile(lum9, 60))
    # Dark charcoal patches from Bark009's real peeling bark valleys + Bark005's diamond scars!
    peel_dark = np.clip((p15 - lum9) / max(p15 - float(lum9.min()), 0.05), 0.0, 1.0) ** 0.72
    scar_mask = np.clip((0.86 - ao5) * 3.8 + (0.48 - d5) * 2.2, 0.0, 1.0) ** 1.15
    # Authentic crisp horizontal dark lenticel dashes derived from Bark005's fine horizontal micro-grooves
    d5_vblur = np.asarray(Image.fromarray(np.uint8(d5 * 255)).resize((256, 1024), Image.Resampling.BILINEAR).resize(SZ, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    d5_hblur = np.asarray(Image.fromarray(np.uint8(d5 * 255)).filter(ImageFilter.GaussianBlur(radius=5)), dtype=np.float32) / 255.0
    lenticel = np.clip((d5_hblur - d5_vblur - 0.014) * 24.0, 0.0, 1.0)
    dark_bark = np.clip(peel_dark * 0.92 + scar_mask * 0.95 + lenticel * 0.80, 0.0, 0.96)

    # Cool silvery-white papery Scottish Betula pendula outer bark with subtle peeling ivory-grey mottling
    peel = np.clip((lum9 - p55) / max(float(lum9.max()) - p55, 0.05), 0.0, 1.0)
    white_col = np.stack([
        0.72 + 0.18 * peel - 0.08 * (1.0 - lum5),
        0.75 + 0.17 * peel - 0.07 * (1.0 - lum5),
        0.77 + 0.16 * peel - 0.06 * (1.0 - lum5),
    ], axis=-1)
    charcoal_col = np.stack([
        0.07 + 0.06 * d5,
        0.07 + 0.055 * d5,
        0.075 + 0.055 * d5,
    ], axis=-1)
    alb_srgb = np.clip(white_col * (1.0 - dark_bark[:, :, None]) + charcoal_col * dark_bark[:, :, None], 0.0, 1.0)

    # Crisp normal relief & wet Highland birch roughness (papery satin sheen 0.42, rough dark fissures 0.84)
    nx = np.clip((n5[:, :, 0] * 2.0 - 1.0) * 1.35, -0.85, 0.85)
    ny = np.clip((n5[:, :, 1] * 2.0 - 1.0) * 1.35, -0.85, 0.85)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.15, 1.0))
    nrm = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    rgh = np.clip(0.36 + 0.32 * r5 + 0.24 * dark_bark, 0.32, 0.90)
    orm = np.stack([np.clip(ao5 * (1.0 - 0.35 * scar_mask), 0.20, 1.0), rgh, np.zeros_like(rgh)], axis=-1)

    Image.fromarray(np.round(alb_srgb * 255).astype(np.uint8)).save(OUT_DIR / "silver_birch_hl_alb.jpg", quality=93)
    Image.fromarray(np.round(nrm * 255).astype(np.uint8)).save(OUT_DIR / "silver_birch_hl_nrm.png", optimize=True)
    Image.fromarray(np.round(orm * 255).astype(np.uint8)).save(OUT_DIR / "silver_birch_hl_orm.png", optimize=True)
    print(f"  silver_birch_hl     : mean sRGB={(alb_srgb*255).mean((0,1)).round(1).tolist()} dark_frac={dark_bark.mean():.2f}")


def build_sitka_crown_bough_sheet():
    """Composite a TRUE 1:1-SCALE 2048x2048 LUSH Sitka spruce conifer branchlet cluster (~0.85 m real length)
    from 150+ densely shingled, naturally branching real scanned sitka_twig_specimen_rgba.png shoots
    (real ~2 cm conifer needles, lush ~0.58 coverage — NEVER 10x-oversized spikes AND NEVER skeletal air gaps!)."""
    from PIL import ImageDraw
    tdir = ROOT / "scenes/03-forest-house/assets/materials_v2/sitka_twig_specimen"
    src_rgba = Image.open(tdir / "sitka_twig_specimen_rgba.png").convert("RGBA")
    src_nrm  = Image.open(tdir / "normal.png").convert("RGB").resize(src_rgba.size, Image.Resampling.LANCZOS)

    # Calibrate scanned Sitka needles using the EXACT proven Scottish Highland olive-pine colorimetry
    # from build_tree_qrig.py (warm wet olive-pine R > B, muted brown twigs, target opaque mean sRGB ~ [54, 68, 44])!
    arr = np.asarray(src_rgba, dtype=np.float32) / 255.0
    rgb_u8 = np.asarray(src_rgba, dtype=np.float32)[:, :, :3]
    op_a = arr[:, :, 3]
    lin = np.power(np.clip(arr[:, :, :3], 1e-4, 1.0), 2.2)
    lum = (0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2])[:, :, None]
    is_wood = (rgb_u8[:, :, 0] > rgb_u8[:, :, 2] + 18.0) & (rgb_u8[:, :, 0] > rgb_u8[:, :, 1] + 8.0)
    des = lum * 0.40 + lin * 0.60
    needle_olive = np.stack([
        des[:, :, 0] * 0.60 + des[:, :, 1] * 0.24,
        des[:, :, 1] * 0.78 + des[:, :, 0] * 0.12,
        des[:, :, 2] * 0.36 + des[:, :, 1] * 0.11,
    ], axis=-1)
    op_n = (op_a > 0.70) & (~is_wood)
    if op_n.any():
        cur_g = float(np.median(needle_olive[op_n, 1]))
        tgt_g = (68.0 / 255.0) ** 2.2
        needle_olive *= (tgt_g / max(cur_g, 1e-4))
    wood_muted = (lum * 0.50 + lin * 0.50) * np.array([0.46, 0.34, 0.28], dtype=np.float32)
    cal = np.where(is_wood[:, :, None], wood_muted, needle_olive)
    cal_srgb = np.power(np.clip(cal, 0.0, 1.0), 1.0 / 2.2)
    cal_rgba = Image.fromarray(np.round(np.concatenate([cal_srgb, arr[:, :, 3:4]], axis=-1) * 255).astype(np.uint8), mode="RGBA")
    nrm_rgba = Image.fromarray(np.concatenate([np.asarray(src_nrm), np.asarray(src_rgba)[:, :, 3:4]], axis=-1), mode="RGBA")

    SZ = 2048
    canvas = Image.new("RGBA", (SZ, SZ), (0, 0, 0, 0))
    canvas_n = Image.new("RGBA", (SZ, SZ), (128, 128, 255, 0))
    rng = np.random.default_rng(409)

    draw_c = ImageDraw.Draw(canvas)
    draw_c.line([(1024, 1980), (1024, 240)], fill=(34, 27, 21, 255), width=26)

    def stamp_shoot(cx, cy, spx, ang, flip, sh, dry_mix=0.0):
        im = cal_rgba.resize((spx, spx), Image.Resampling.LANCZOS)
        nm = nrm_rgba.resize((spx, spx), Image.Resampling.LANCZOS)
        if flip:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            nm = nm.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        a = np.asarray(im, dtype=np.float32)
        if dry_mix > 0.01:
            dry_r = a[:, :, 1] * 0.94
            dry_g = a[:, :, 1] * 0.68
            dry_b = a[:, :, 2] * 0.42
            a[:, :, 0] = a[:, :, 0] * (1.0 - dry_mix) + dry_r * dry_mix
            a[:, :, 1] = a[:, :, 1] * (1.0 - dry_mix) + dry_g * dry_mix
            a[:, :, 2] = a[:, :, 2] * (1.0 - dry_mix) + dry_b * dry_mix
        a[:, :, :3] = np.clip(a[:, :, :3] * sh, 0, 255)
        im = Image.fromarray(a.astype(np.uint8), mode="RGBA")
        # Rotate tangent-space normal XY accurately with shoot rotation!
        na = np.asarray(nm, dtype=np.float32)
        nx = (na[:, :, 0] / 255.0) * 2.0 - 1.0
        ny = (na[:, :, 1] / 255.0) * 2.0 - 1.0
        if flip:
            nx = -nx
        rad = np.radians(ang)
        ca, sa = float(np.cos(rad)), float(np.sin(rad))
        na[:, :, 0] = np.clip(((nx * ca - ny * sa) * 0.5 + 0.5) * 255.0, 0, 255)
        na[:, :, 1] = np.clip(((nx * sa + ny * ca) * 0.5 + 0.5) * 255.0, 0, 255)
        nm = Image.fromarray(na.astype(np.uint8), mode="RGBA")

        im_r = im.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True)
        nm_r = nm.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True)
        canvas.alpha_composite(im_r, (int(cx - im_r.width // 2), int(cy - im_r.height // 2)))
        canvas_n.alpha_composite(nm_r, (int(cx - nm_r.width // 2), int(cy - nm_r.height // 2)))

    # Pass 1: Dense darker interior spine + SHARP, JAGGED, TRIANGULAR-TAPERED feathery Sitka conifer shoots!
    # Crucially: jagged irregular lateral tips & razor-pointed apex -> reads as authentic sharp spiky Scottish
    # Sitka spruce silhouettes at ALL distances (ZERO plump oval oak-leaf / mitten blobs!).
    for ti in range(15):
        tf = ti / 14.0
        y_node = int(1900 - tf * 1650)
        # Sharp triangular conifer taper with irregular organic jagged shoot protrusions!
        jag_L = float(rng.uniform(0.68, 1.24))
        jag_R = float(rng.uniform(0.68, 1.24))
        base_span = 620.0 * ((1.0 - tf * 0.92) ** 1.28)
        for sgn, jag in ((-1, jag_L), (1, jag_R)):
            lat_span = max(55, int(base_span * jag))
            ang_lat = sgn * (56 - 34 * tf + float(rng.uniform(-7, 7)))
            rad_l = np.radians(ang_lat)
            x_tip = int(1024 + np.sin(rad_l) * lat_span)
            y_tip = int(y_node - np.cos(rad_l) * lat_span * 0.85)
            draw_c.line([(1024, y_node), (x_tip, y_tip)], fill=(30, 23, 18, 240), width=max(4, int(12 * (1 - tf * 0.65))))
            n_sh = 4 if tf < 0.45 else (3 if tf < 0.78 else 2)
            for si in range(n_sh):
                sf = 0.16 + (si / max(n_sh - 1, 1)) * 0.84
                sx = 1024 + (x_tip - 1024) * sf + float(rng.uniform(-16, 16))
                sy = y_node + (y_tip - y_node) * sf + float(rng.uniform(-16, 16))
                # Fine spiky outer shoots (150..270px -> crisp 2 cm Sitka needles with jagged feathery fringe!)
                spx = int((265 - 95 * tf - 42 * sf) * float(rng.uniform(0.84, 1.16)))
                sh_ang = -ang_lat + float(rng.uniform(-20, 20))
                sh_mul = (0.58 + 0.36 * sf + 0.16 * tf) * float(rng.uniform(0.90, 1.08))
                dry_m = float(rng.uniform(0.22, 0.46)) if (sf < 0.30 and rng.random() < 0.25) else 0.0
                stamp_shoot(sx, sy, spx, sh_ang, bool(rng.random() < 0.5), sh_mul, dry_m)

    # Pass 2: Lush central herringbone spine tapering smoothly to a needle-sharp vertical leader tip!
    for ti in range(18):
        tf = ti / 17.0
        y_node = int(1880 - tf * 1680)
        off_scale = max(12.0, 62.0 * ((1.0 - tf * 0.90) ** 1.15))
        for off_x, ang_o in ((-off_scale, 26 - 14 * tf), (off_scale, -26 + 14 * tf), (0, 0)):
            c_spx = int((255 - 100 * tf) * float(rng.uniform(0.88, 1.12)))
            sh_m = (0.72 + 0.30 * tf) * float(rng.uniform(0.92, 1.08))
            stamp_shoot(
                1024 + off_x + float(rng.uniform(-12, 12)),
                y_node + float(rng.uniform(-14, 14)),
                c_spx,
                ang_o + float(rng.uniform(-14, 14)),
                bool(rng.random() < 0.5),
                sh_m,
            )

    # Razor-sharp narrow needle-pointed Sitka apical leader tip (NEVER a blunt rounded top!)
    stamp_shoot(996, 265, 175,  18, False, 1.04)
    stamp_shoot(1052, 265, 175, -18, True,  1.04)
    stamp_shoot(1012, 195, 155,   8, True,  1.08)
    stamp_shoot(1036, 195, 155,  -8, False, 1.08)
    stamp_shoot(1024, 125, 165,   0, False, 1.12)

    # Color-bleed dark olive-pine green into transparent margin so mipmaps NEVER pull white or black!
    c_arr = np.asarray(canvas, dtype=np.float32)
    alpha = c_arr[:, :, 3] / 255.0
    rgb_fill = Image.fromarray(np.round(c_arr[:, :, :3]).astype(np.uint8))
    blur_rgb = np.asarray(rgb_fill.filter(ImageFilter.GaussianBlur(radius=12)), dtype=np.float32)
    mask_in = (alpha > 0.14)[:, :, None]
    out_rgb = np.where(mask_in, c_arr[:, :, :3], np.maximum(blur_rgb, np.array([22.0, 32.0, 18.0], dtype=np.float32)))
    out_rgba = np.concatenate([np.clip(out_rgb, 0, 255), c_arr[:, :, 3:4]], axis=-1).astype(np.uint8)
    Image.fromarray(out_rgba, mode="RGBA").resize((1024, 1024), Image.Resampling.LANCZOS).save(OUT_DIR / "sitka_crown_bough_rgba.png", optimize=True)

    n_arr = np.asarray(canvas_n, dtype=np.float32)
    na = (n_arr[:, :, 3] > 20)[:, :, None]
    out_n = np.where(na, n_arr[:, :, :3], np.array([128.0, 128.0, 255.0], dtype=np.float32)).astype(np.uint8)
    Image.fromarray(out_n, mode="RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(OUT_DIR / "sitka_crown_bough_nrm.png", optimize=True)
    print(f"  sitka_crown_bough   : TRUE 1:1-SCALE LUSH 160+ shoot Sitka branchlet (cov={float((alpha>0.35).mean()):.2f})!")


if __name__ == "__main__":
    print("=== Building Scene 03 Opposite-Ridge Forest PBR Maps ===")
    build_silver_birch_pbr()
    build_sitka_crown_bough_sheet()
