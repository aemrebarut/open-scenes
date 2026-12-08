#!/usr/bin/env python3
"""Bakes the 4096x2048 (8 x 1024x1024 square tiles) REAL Quixel Megascans PBR Texture Atlas
for the Scene 02A Guided Carrier (A3 Open-Arch):
  - scenes/02a-night-laundry/bundle/carrier_agv_guided_albedo.jpg  (sRGB -> sliced into 8-layer rgba8unorm-srgb texture_2d_array)
  - scenes/02a-night-laundry/bundle/carrier_agv_guided_normal.png  (linear OpenGL +Y up tangent-space normal, zero-mean de-tilted)
  - scenes/02a-night-laundry/bundle/carrier_agv_guided_orm.png     (R=AO, G=Roughness, B=Metallic)

Atlas layout: 4 columns x 2 rows = 8 square 1024x1024 physical material layers (zero 1:2 distortion, zero mip bleed in GPU array):
  Layer 0 (0,0): Quixel Ceramic Coating - Black (46d4a5b1) + Dirty Metal (17d58a5d) + Scratched Painted Metal (2593f8e8)
                 True dielectric tactical dark slate-graphite Cerakote/powder-coat (M≈0.03, sRGB ~0.16-0.21, R=0.28-0.46)
  Layer 1 (1,0): Quixel Brushed Aluminum (58111be6, vertical anisotropic grain) — extruded 6061-T6 portal arch rails & buckles
  Layer 2 (2,0): Quixel Scratched Phosphate (9bf77458) + Metal Sheet micro-normal — CNC gunmetal suspension arms, turrets & rotors
  Layer 3 (3,0): Quixel Rubber (56db1ec7) + Dust (5c5166a6) + 3-channel urban rain tread — strictly dielectric (M=0.00, R=0.54-0.80)
  Layer 4 (0,1): Quixel Scratched Polypropylene Plastic (e6dd084f, chroma-neutralized dark slate PP) + shipping manifest label
  Layer 5 (1,1): Bi-LED Optical Projector Headlamp Glass Lens, Dark Reflector & Machined Cooling Fins
  Layer 6 (2,1): Anodized Crimson Red Coil-Over Preload Collar / Mirror Chrome Piston Rod / Warm-Amber Optical Prism
  Layer 7 (3,1): Quixel Scratched Rubber (b72f07a4) + Dust (5c5166a6) — mudguards, arch flares, tire sidewalls & lugs (strictly M=0.00!)
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
QUIXEL_DIR = ROOT / "scenes" / "02a-night-laundry" / "quixel_refs"
OUT_DIR = ROOT / "scenes" / "02a-night-laundry" / "bundle"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ATLAS_W, ATLAS_H = 4096, 2048
TW, TH = 1024, 1024


def find_map(pack: str, suffix: str) -> Path:
    d = QUIXEL_DIR / pack
    matches = sorted(d.glob(f"*_2K_{suffix}.*"))
    if not matches:
        matches = sorted(d.glob(f"*_{suffix}.*"))
    if not matches:
        raise FileNotFoundError(f"Missing Quixel map {suffix} in {d}")
    return matches[0]


def load_img(path: Path, size=(TW, TH), is_gray=False, rot90=False, crop_box=None) -> np.ndarray:
    im = Image.open(path)
    if crop_box is not None:
        w, h = im.size
        im = im.crop((int(crop_box[0] * w), int(crop_box[1] * h), int(crop_box[2] * w), int(crop_box[3] * h)))
    if rot90:
        im = im.transpose(Image.Transpose.ROTATE_90)
    im = im.convert("L" if is_gray else "RGB")
    if im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def norm_vec(nx, ny, nz):
    l = np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-8))
    return np.stack([nx / l, ny / l, nz / l], axis=-1)


def zero_mean_normal(n: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Removes low-frequency scan tilt while preserving true OpenGL (+Y up) micro-relief."""
    nx = (n[:, :, 0] - float(n[:, :, 0].mean())) * strength
    ny = (n[:, :, 1] - float(n[:, :, 1].mean())) * strength
    nz = np.sqrt(np.maximum(0.25, 1.0 - np.clip(nx * nx + ny * ny, 0.0, 0.75)))
    return norm_vec(nx, ny, nz)


def height_to_normal_gl(h: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """OpenGL (+X right, +Y up = -v, +Z out) tangent-space normal from heightfield h(v, u)."""
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength  # dh/dv (downward)
    # In OpenGL +Y up: ny = +dh/dv so ridges facing up (+Y) have positive green!
    return norm_vec(-gx, +gy, np.ones_like(h))


def blend_normals(n1: np.ndarray, n2: np.ndarray, w2: float = 1.0) -> np.ndarray:
    return norm_vec(
        n1[:, :, 0] + n2[:, :, 0] * w2,
        n1[:, :, 1] + n2[:, :, 1] * w2,
        np.maximum(0.25, n1[:, :, 2]),
    )


def zscore_norm(arr: np.ndarray, clip_sd: float = 3.0) -> np.ndarray:
    m = float(arr.mean())
    s = max(float(arr.std()), 1e-4)
    return np.clip((arr - m) / s, -clip_sd, clip_sd) / clip_sd


def load_quixel_full(pack: str, crop_box=None):
    alb = load_img(find_map(pack, "BaseColor"), is_gray=False, crop_box=crop_box)
    nrm = load_img(find_map(pack, "Normal"), is_gray=False, crop_box=crop_box) * 2.0 - 1.0
    rgh = load_img(find_map(pack, "Roughness"), is_gray=True, crop_box=crop_box)
    cav = load_img(find_map(pack, "Cavity"), is_gray=True, crop_box=crop_box)
    return alb, nrm, rgh, cav


def build_atlas():
    alb_atlas = np.zeros((ATLAS_H, ATLAS_W, 3), dtype=np.float32)
    nrm_atlas = np.zeros((ATLAS_H, ATLAS_W, 3), dtype=np.float32)
    orm_atlas = np.zeros((ATLAS_H, ATLAS_W, 3), dtype=np.float32)

    yy, xx = np.mgrid[0:TH, 0:TW].astype(np.float32)
    u = xx / TW
    v = yy / TH

    def put_tile(col_idx: int, row_idx: int, alb, nrm, ao, rgh, met):
        x0, y0 = col_idx * TW, row_idx * TH
        alb_atlas[y0:y0 + TH, x0:x0 + TW] = np.clip(alb, 0.0, 1.0)
        nrm_atlas[y0:y0 + TH, x0:x0 + TW] = np.clip(nrm * 0.5 + 0.5, 0.0, 1.0)
        orm_atlas[y0:y0 + TH, x0:x0 + TW, 0] = np.clip(ao, 0.10, 1.0)
        orm_atlas[y0:y0 + TH, x0:x0 + TW, 1] = np.clip(rgh, 0.04, 0.98)
        orm_atlas[y0:y0 + TH, x0:x0 + TW, 2] = np.clip(met, 0.0, 1.0)

    # Load shared Quixel surface imperfection packs (100% photogrammetry, zero synthetic sticks/dots!)
    dirty_rgh = load_img(find_map("dirty_metal_imp", "Roughness"), is_gray=True)
    dirty_msk = load_img(find_map("dirty_metal_imp", "Mask"), is_gray=True)
    scuff_rgh = load_img(find_map("scratched_painted_metal_imp", "Roughness"), is_gray=True)
    scuff_msk = load_img(find_map("scratched_painted_metal_imp", "Mask"), is_gray=True)
    dust_rgh  = load_img(find_map("dust_imp", "Roughness"), is_gray=True)
    dust_msk  = load_img(find_map("dust_imp", "Mask"), is_gray=True)

    # =========================================================================
    # LAYER 0 (0,0): Main Body Shell — Tactical Dark Slate-Graphite Cerakote / Powder-Coat
    #   Base: Quixel Ceramic Coating - Black (46d4a5b1, 0.5x0.5m, seamless micro-grain)
    #   Sheen Film: Quixel Dirty Metal (17d58a5d, 1x1m = 1:1 with 1.11m hull, cloudy damp sheen breakup)
    #   Fine Scuffs: Quixel Scratched Painted Metal (2593f8e8, 1x1m, roughness + subtle micro-groove ONLY)
    #   Physics: TRUE DIELECTRIC coating (M≈0.03) so diffuse form models cleanly under storefront & alley walls!
    # =========================================================================
    cc_alb, cc_nrm, cc_rgh, cc_cav = load_quixel_full("ceramic_coating_black")

    # Subtle cool slate-graphite tonal calibration (sRGB ~0.165-0.215, linear ~0.023-0.038)
    # Bridges naturally between black storefront frame and mid-grey alley electrical meter boxes!
    cc_luma = cc_alb.mean(axis=2, keepdims=True)
    dirty_z = zscore_norm(dirty_rgh, 2.5)
    scuff_z = zscore_norm(scuff_rgh, 2.8)
    # Ultra-subtle tonal modulation from real scanned film (zero white scratches, zero blotches!)
    film_tone = 1.0 - np.clip(dirty_msk * 0.45, 0.0, 0.08) + dirty_z * 0.035
    # Only the top ~1.5% deepest real micro-scuffs nudge metallic/albedo slightly for crisp grazing glints
    deep_scuff = np.clip((scuff_msk - 0.12) / 0.55, 0.0, 1.0)
    t0_base = np.clip(cc_luma * np.array([0.94, 0.99, 1.05], dtype=np.float32) * film_tone[:, :, None], 0.145, 0.225)
    bare_alu = np.array([0.52, 0.55, 0.59], dtype=np.float32)
    t0_alb = t0_base * (1.0 - deep_scuff[:, :, None] * 0.42) + bare_alu * (deep_scuff[:, :, None] * 0.42)

    # Real Quixel Cerakote micro-grain normal (0.78x) + subtle indented micro-groove from real scuff mask (0.20x)
    t0_nrm = blend_normals(
        zero_mean_normal(cc_nrm, strength=0.78),
        height_to_normal_gl(-scuff_msk * 0.65 - dirty_msk * 0.12, strength=1.4),
        w2=0.22,
    )
    # Calibrated satin-matte Cerakote roughness [0.28..0.46]:
    #   base 0.355 + subtle Cerakote grain + 18% Dirty Metal damp film (±0.055) + 10% real Scratched Painted Metal (±0.050)
    t0_rgh = np.clip(
        0.355
        + zscore_norm(cc_rgh, 2.5) * 0.018
        + dirty_z * 0.055
        + scuff_z * 0.048
        - deep_scuff * 0.09,
        0.26, 0.48,
    )
    # TRUE DIELECTRIC COATING (M=0.03), jumping toward conductor only inside rarest deep micro-scuffs!
    t0_met = np.clip(0.03 + deep_scuff * 0.72, 0.02, 0.85)
    t0_ao  = np.clip(0.92 + (cc_cav - float(cc_cav.mean())) * 0.55 - dirty_msk * 0.14, 0.80, 1.0)
    put_tile(0, 0, t0_alb, t0_nrm, t0_ao, t0_rgh, t0_met)

    # =========================================================================
    # LAYER 1 (1,0): Quixel Brushed Aluminum (58111be6, Vertical Anisotropic Grain)
    #   Extruded 6061-T6 aluminum portal arch columns, cargo guide rails & cam buckles
    # =========================================================================
    ba_rgh = load_img(find_map("brushed_aluminum_vert_imp", "Roughness"), is_gray=True)
    ba_z = zscore_norm(ba_rgh, 2.5)
    # Muted satin anodized-raw 6061 aluminum conductor so columns catch realistic night glints without glowing white
    t1_luma = np.clip(0.64 - ba_z * 0.065, 0.52, 0.75)
    t1_alb = np.stack([t1_luma * 0.96, t1_luma * 0.99, t1_luma * 1.03], axis=-1)
    t1_nrm = height_to_normal_gl(-ba_rgh * 0.55, strength=1.2)
    t1_rgh = np.clip(0.26 + ba_z * 0.085, 0.17, 0.38)
    t1_met = np.full((TH, TW), 0.94, dtype=np.float32)
    t1_ao  = np.clip(0.94 - ba_z * 0.05, 0.84, 1.0)
    put_tile(1, 0, t1_alb, t1_nrm, t1_ao, t1_rgh, t1_met)

    # =========================================================================
    # LAYER 2 (2,0): Quixel Scratched Phosphate (9bf77458) + Metal Sheet Micro-Normal
    #   CNC forged gunmetal-titanium wishbone A-arms, steering turrets, knuckles & brake rotors
    # =========================================================================
    ph_rgh = load_img(find_map("scratched_phosphate_imp", "Roughness"), is_gray=True)
    ms_nrm = load_img(find_map("metal_sheet_slate", "Normal"), is_gray=False, crop_box=(0.15, 0.15, 0.65, 0.65)) * 2.0 - 1.0
    ph_z = zscore_norm(ph_rgh, 2.5)
    t2_luma = np.clip(0.46 - ph_z * 0.055, 0.36, 0.56)
    t2_alb = np.stack([t2_luma * 0.95, t2_luma * 0.98, t2_luma * 1.04], axis=-1)
    t2_nrm = blend_normals(
        zero_mean_normal(ms_nrm, strength=0.35),
        height_to_normal_gl(-ph_rgh * 0.60, strength=1.1),
        w2=0.45,
    )
    t2_rgh = np.clip(0.30 + ph_z * 0.075, 0.21, 0.42)
    t2_met = np.full((TH, TW), 0.91, dtype=np.float32)
    t2_ao  = np.clip(0.92 - ph_z * 0.06, 0.80, 1.0)
    put_tile(2, 0, t2_alb, t2_nrm, t2_ao, t2_rgh, t2_met)

    # =========================================================================
    # LAYER 3 (3,0): Quixel Vulcanized Rubber (56db1ec7) + Dust (5c5166a6) + Urban Rain Tire Tread
    #   CRITICAL: Strictly dielectric (M=0.00), roughness remapped UP to [0.54..0.80] dry!
    #   (Dynamic wet darkening/gloss is applied live in CARRIER_WGSL from wheelWet!)
    # =========================================================================
    rb_alb, rb_nrm, rb_rgh, rb_cav = load_quixel_full("rubber_vulcanized")
    ch1 = np.exp(-((u - 0.28) / 0.032) ** 4)
    ch2 = np.exp(-((u - 0.50) / 0.036) ** 4)
    ch3 = np.exp(-((u - 0.72) / 0.032) ** 4)
    ang_sipe = np.exp(-((np.sin((v * 22.0 + np.abs(u - 0.5) * 3.8) * np.pi)) ** 2) / 0.045)
    tread_groove = np.clip(ch1 + ch2 + ch3 + ang_sipe * 0.75 * (np.abs(u - 0.5) > 0.14), 0.0, 1.0)

    rb_luma = rb_alb.mean(axis=2)
    dust_grit = np.clip(dust_msk * 0.75, 0.0, 1.0) * (0.25 + 0.75 * tread_groove)
    # Carbon-black vulcanized rubber (sRGB ~0.095-0.145) with subtle warm street-dust lift in grooves
    t3_base = np.clip(0.105 + (rb_luma - float(rb_luma.mean())) * 0.55 + (1.0 - tread_groove) * 0.018, 0.075, 0.155)
    t3_alb = np.stack([
        t3_base * 0.97 + dust_grit * 0.030,
        t3_base * 0.98 + dust_grit * 0.027,
        t3_base * 1.01 + dust_grit * 0.023,
    ], axis=-1)
    t3_nrm = blend_normals(
        height_to_normal_gl(1.0 - tread_groove, strength=4.2),
        zero_mean_normal(rb_nrm, strength=0.75),
        w2=0.70,
    )
    # Remap Quixel's glossy raw rubber (0.24) UP to authentic micro-rough dry tire rubber [0.54..0.82]!
    t3_rgh = np.clip(
        0.59 + zscore_norm(rb_rgh, 2.5) * 0.065 + tread_groove * 0.14 + zscore_norm(dust_rgh, 2.5) * 0.045 + dust_grit * 0.08,
        0.54, 0.84,
    )
    t3_met = np.zeros((TH, TW), dtype=np.float32)
    t3_ao  = np.clip(0.94 * (0.85 + 0.15 * rb_cav) - tread_groove * 0.44, 0.38, 1.0)
    put_tile(3, 0, t3_alb, t3_nrm, t3_ao, t3_rgh, t3_met)

    # =========================================================================
    # LAYER 4 (0,1): Quixel Scratched Polypropylene Plastic (e6dd084f) — Pelican Cargo Crate + Label
    #   Strips bright blue chroma -> realistic industrial dark slate-grey Euro-crate PP (sRGB ~0.20-0.25)
    # =========================================================================
    pp_alb, pp_nrm, pp_rgh, pp_cav = load_quixel_full("scratched_polypropylene")
    # Use neutral luminance variation from the green/red channels (unbiased by blue dye)
    pp_luma = (0.5 * pp_alb[:, :, 0] + 0.5 * pp_alb[:, :, 1])
    pp_z = zscore_norm(pp_luma, 2.5)
    t4_base = np.clip(0.225 + pp_z * 0.018, 0.18, 0.27)
    t4_alb = np.stack([t4_base * 0.96, t4_base * 0.99, t4_base * 1.04], axis=-1)

    # Crisp shipping manifest barcode label in [0.56..0.92, 0.56..0.88] (kept isolated from crate box UVs [0.04..0.48])
    lbl_im = Image.fromarray((np.clip(t4_alb, 0, 1) * 255).astype(np.uint8))
    dr = ImageDraw.Draw(lbl_im)
    lx0, ly0, lx1, ly1 = int(TW * 0.56), int(TH * 0.56), int(TW * 0.92), int(TH * 0.88)
    dr.rectangle([lx0, ly0, lx1, ly1], fill=(224, 222, 214), outline=(42, 44, 48), width=6)
    dr.rectangle([lx0 + 18, ly0 + 20, lx1 - 18, ly0 + 72], fill=(198, 74, 26))
    for bx in range(lx0 + 28, lx1 - 28, 12):
        bw = 7 if ((bx * 13) % 5) < 2 else 3
        dr.rectangle([bx, ly1 - 120, bx + bw, ly1 - 30], fill=(24, 24, 26))
    for ly in range(ly0 + 96, ly1 - 140, 28):
        dr.rectangle([lx0 + 26, ly, lx1 - 54 - ((ly * 7) % 64), ly + 12], fill=(44, 46, 50))
    t4_alb = np.asarray(lbl_im, dtype=np.float32) / 255.0
    in_lbl = ((u >= 0.56) & (u <= 0.92) & (v >= 0.56) & (v <= 0.88)).astype(np.float32)

    t4_nrm = zero_mean_normal(pp_nrm, strength=0.65)
    t4_nrm = norm_vec(
        t4_nrm[:, :, 0] * (1.0 - in_lbl * 0.92),
        t4_nrm[:, :, 1] * (1.0 - in_lbl * 0.92),
        np.maximum(0.5, t4_nrm[:, :, 2]),
    )
    # Remap Quixel's shiny PP (0.24) UP to authentic injection-molded matte-satin PP [0.38..0.56], matte paper label 0.60
    t4_rgh = np.clip(0.46 + zscore_norm(pp_rgh, 2.5) * 0.065, 0.38, 0.56) * (1.0 - in_lbl) + 0.60 * in_lbl
    t4_met = np.zeros((TH, TW), dtype=np.float32)
    t4_ao  = np.clip(0.94 * (0.88 + 0.12 * pp_cav), 0.82, 1.0)
    put_tile(0, 1, t4_alb, t4_nrm, t4_ao, t4_rgh, t4_met)

    # =========================================================================
    # LAYER 5 (1,1): Bi-LED Optical Projector Lens & Machined Cooling Fins
    # =========================================================================
    du = (u - 0.5) * 2.0
    dv = (v - 0.32) * 3.0
    rr = np.sqrt(du * du + dv * dv)
    lens_mask = np.clip(1.0 - (rr - 0.72) * 8.0, 0.0, 1.0)
    fins = 0.5 + 0.5 * np.sin(v * np.pi * 64.0)
    t5_alb = np.stack([
        0.16 * (1.0 - lens_mask) * (0.65 + 0.35 * fins) + lens_mask * (0.78 + 0.18 * np.exp(-rr * rr * 5.0)),
        0.17 * (1.0 - lens_mask) * (0.65 + 0.35 * fins) + lens_mask * (0.82 + 0.15 * np.exp(-rr * rr * 5.0)),
        0.19 * (1.0 - lens_mask) * (0.65 + 0.35 * fins) + lens_mask * (0.86 + 0.12 * np.exp(-rr * rr * 5.0)),
    ], axis=-1)
    lens_h = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(rr / 0.85, 1.0) ** 2)) * lens_mask + fins * (1.0 - lens_mask) * 0.25
    t5_nrm = height_to_normal_gl(lens_h, 3.6)
    t5_rgh = np.clip(0.28 * (1.0 - lens_mask) + 0.05 * lens_mask, 0.04, 0.40)
    t5_met = np.clip(0.86 * (1.0 - lens_mask) + 0.05 * lens_mask, 0.04, 0.92)
    t5_ao  = np.clip(0.82 + 0.18 * fins + 0.18 * lens_mask, 0.68, 1.0)
    put_tile(1, 1, t5_alb, t5_nrm, t5_ao, t5_rgh, t5_met)

    # =========================================================================
    # LAYER 6 (2,1): Anodized Crimson Preload Collar / Mirror Chrome Rod / Warm-Amber Prism
    # =========================================================================
    m_red = (u < 0.333).astype(np.float32)
    m_chr = ((u >= 0.333) & (u < 0.666)).astype(np.float32)
    m_amb = (u >= 0.666).astype(np.float32)
    knurl = np.sin(v * np.pi * 80.0) * 0.08
    prism = 0.5 + 0.5 * np.sin(u * np.pi * 90.0) * np.sin(v * np.pi * 90.0)
    t6_alb = (
        m_red[:, :, None] * np.array([0.78, 0.13, 0.11]) +
        m_chr[:, :, None] * np.array([0.90, 0.92, 0.95]) +
        m_amb[:, :, None] * np.array([0.94, 0.46, 0.08])
    )
    t6_nrm = height_to_normal_gl(m_red * knurl + m_amb * prism * 0.15, 2.6)
    t6_rgh = np.clip(m_red * (0.22 + ba_z * 0.03) + m_chr * 0.06 + m_amb * 0.14, 0.05, 0.36)
    t6_met = np.clip(m_red * 0.88 + m_chr * 0.98 + m_amb * 0.04, 0.04, 0.98)
    t6_ao  = np.full((TH, TW), 0.96, dtype=np.float32)
    put_tile(2, 1, t6_alb, t6_nrm, t6_ao, t6_rgh, t6_met)

    # =========================================================================
    # LAYER 7 (3,1): Quixel Scratched Rubber (b72f07a4) + Dust (5c5166a6)
    #   Molded mudguards, arch flares, braided hoses, roof slats, AND tire sidewalls / shoulder lugs!
    #   CRITICAL FIX: Strictly dielectric M=0.00 (eliminates 36% metallic tire sidewalls!),
    #   darker matte-satin charcoal (sRGB ~0.09-0.13, R=0.46-0.66) so trim separates cleanly from Tile 0 shell!
    # =========================================================================
    sr_alb, sr_nrm, sr_rgh, sr_cav = load_quixel_full("scratched_rubber")
    sr_luma = sr_alb.mean(axis=2, keepdims=True)
    dust_s = np.clip(dust_msk * 0.55, 0.0, 0.25)
    t7_base = np.clip(0.105 + (sr_luma - float(sr_luma.mean())) * 0.45, 0.082, 0.138)
    t7_alb = np.concatenate([
        t7_base * 0.97 + dust_s[:, :, None] * 0.018,
        t7_base * 0.98 + dust_s[:, :, None] * 0.016,
        t7_base * 1.02 + dust_s[:, :, None] * 0.014,
    ], axis=-1)
    t7_nrm = zero_mean_normal(sr_nrm, strength=0.72)
    t7_rgh = np.clip(0.54 + zscore_norm(sr_rgh, 2.5) * 0.065 + zscore_norm(dust_rgh, 2.5) * 0.045, 0.44, 0.68)
    t7_met = np.zeros((TH, TW), dtype=np.float32)
    t7_ao  = np.clip(0.93 * (0.86 + 0.14 * sr_cav) - dust_s * 0.06, 0.78, 1.0)
    put_tile(3, 1, t7_alb, t7_nrm, t7_ao, t7_rgh, t7_met)

    # Save 4096x2048 square-tile PBR atlas
    alb_p = OUT_DIR / "carrier_agv_guided_albedo.jpg"
    nrm_p = OUT_DIR / "carrier_agv_guided_normal.png"
    orm_p = OUT_DIR / "carrier_agv_guided_orm.png"

    Image.fromarray((np.clip(alb_atlas, 0, 1) * 255).astype(np.uint8)).save(alb_p, quality=95)
    Image.fromarray((np.clip(nrm_atlas, 0, 1) * 255).astype(np.uint8)).save(nrm_p, compress_level=6)
    Image.fromarray((np.clip(orm_atlas, 0, 1) * 255).astype(np.uint8)).save(orm_p, compress_level=6)

    print(f"Wrote REAL Quixel Megascans 4096x2048 (8 x 1024^2) PBR atlas:")
    for p in (alb_p, nrm_p, orm_p):
        print(f"  {p} ({p.stat().st_size / 1e6:.2f} MB)")
    print(f"  Layer 0 Shell : alb_srgb={alb_atlas[:TH,:TW].mean((0,1)).round(3).tolist()} rgh=[{orm_atlas[:TH,:TW,1].min():.2f},{orm_atlas[:TH,:TW,1].max():.2f}] met_mean={orm_atlas[:TH,:TW,2].mean():.3f}")
    print(f"  Layer 3 Tire  : alb_srgb={alb_atlas[:TH,3*TW:].mean((0,1)).round(3).tolist()} rgh=[{orm_atlas[:TH,3*TW:,1].min():.2f},{orm_atlas[:TH,3*TW:,1].max():.2f}] met_max={orm_atlas[:TH,3*TW:,2].max():.3f}")
    print(f"  Layer 7 Trim  : alb_srgb={alb_atlas[TH:,3*TW:].mean((0,1)).round(3).tolist()} rgh=[{orm_atlas[TH:,3*TW:,1].min():.2f},{orm_atlas[TH:,3*TW:,1].max():.2f}] met_max={orm_atlas[TH:,3*TW:,2].max():.3f}")


if __name__ == "__main__":
    build_atlas()
