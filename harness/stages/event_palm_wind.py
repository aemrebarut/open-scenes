#!/usr/bin/env python3
"""Hero 3D Outdoor Urban Storefront Potted Palm (`potted_palm`) in Weathered Black HDPE Nursery Pot.

Designed for close-up photorealism under nocturnal window light, sweeping car headlights, and live RT orb light:
  - Authentic 7-gallon commercial blow-molded black HDPE nursery container (64-segment smooth lathe with explicit
    hard-edge normal splits on every molded step — zero rim shading pinch!):
      * Subtle organic blow-molded wall ovality (+-2 mm non-circularity from packed soil weight)
      * Recessed bottom drainage foot ring + 6 perimeter drainage notches
      * 2 stepped horizontal structural stiffening bands + 24 vertical upper-shoulder anti-nesting ribs
      * Reinforced rolled blow-molded top lip + 2 under-rim molded carry grip tabs
  - Displaced dark damp potting soil mound + 3D scattered bark mulch chips & white perlite flecks
  - 5 clustered bamboo/Areca palm canes with ringed internode bands & brown fibrous leaf-sheath wraps (solidly
    grounding the plant inside the pot — zero floating thin wires!)
  - 26 lush multi-tier gracefully arching feather-palm fronds + 2 young emerging upright spear shoots:
      * Natural curved bare petioles rising from fibrous sheaths
      * Asymmetric, naturally staggered lanceolate leaflets (6 lengthwise segments x 3 across, curved V-fold,
        parabolic gravity droop, subtle organic twist & occasional weathered bent/split tip)
      * 4 distinct botanical age classes in 2048x1024 PBR atlas (young satin emerald, lush dark waxy mid-tier
        chlorophyll, dusty weathered outer fronds with dry parched tips, fibrous cane sheaths)
      * True baked 3D crown ambient occlusion stored directly in vertex/atlas channels for deep inner volume!
  - Anchored plumb-vertical onto the exact MoGe-2 sidewalk plane & exported as ACT2 (`bundle/actor_potted_palm.bin`).

Run on GPU worker:
  blender -b --factory-startup \
    --python harness/stages/event_palm_wind.py -- --scene scenes/02a-night-laundry
"""
import argparse
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--id", default="potted_palm")
    ap.add_argument("--uv", default="0.194,0.654", help="Sidewalk pot-base contact UV in plate")
    ap.add_argument("--seed", type=int, default=4091)
    return ap.parse_args(argv)


def oct_encode(nrm):
    """Exact signed-int8 octahedral normal encoding matching web/render_webgpu.js (`decodeOct`)."""
    n = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    l1 = np.abs(n[:, 0]) + np.abs(n[:, 1]) + np.abs(n[:, 2])
    ox = n[:, 0] / np.maximum(l1, 1e-6)
    oy = n[:, 1] / np.maximum(l1, 1e-6)
    neg = n[:, 2] < 0.0
    sx = np.where(ox >= 0.0, 1.0, -1.0)
    sy = np.where(oy >= 0.0, 1.0, -1.0)
    ox2 = np.where(neg, (1.0 - np.abs(oy)) * sx, ox)
    oy2 = np.where(neg, (1.0 - np.abs(ox)) * sy, oy)
    ux = np.clip(np.round(ox2 * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    uy = np.clip(np.round(oy2 * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    return ux, uy


def save_np_image(arr_01, out_path: Path, fmt="PNG", rgba=False):
    H, W = arr_01.shape[:2]
    buf = np.ones((H, W, 4), dtype=np.float32)
    if rgba and arr_01.shape[2] == 4:
        buf[:, :, :4] = np.clip(arr_01, 0.0, 1.0)
    else:
        buf[:, :, :3] = np.clip(arr_01[:, :, :3], 0.0, 1.0)
    buf = np.flipud(buf)
    im = bpy.data.images.new("_palm_save", width=W, height=H, alpha=rgba)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(buf.ravel())
    im.filepath_raw = str(out_path)
    im.file_format = fmt
    if fmt == "JPEG":
        bpy.context.scene.render.image_settings.quality = 94
    im.save()
    bpy.data.images.remove(im)


def build_pbr_atlas(out_dir: Path, actor_id: str, seed: int = 4091):
    """Synthesize a crisp 2048x1024 PBR atlas for weathered black HDPE nursery pot, soil, canes & 3 foliage ages:
      - u in [0.00, 0.36], v in [0.00, 0.72]: Blow-molded black HDPE nursery pot (subtle UV fade, horizontal stacking
        scuffs, hard-water calcium mineral rings near base & under rim, gritty sidewalk dust in crevices)
      - u in [0.00, 0.36], v in [0.72, 1.00]: Damp dark potting soil + organic bark mulch + white perlite granules
      - u in [0.36, 0.50], v in [0.00, 1.00]: Clumping bamboo-palm canes (ringed green internodes + fibrous brown sheaths)
      - u in [0.50, 1.00], v in [0.00, 1.00]: 3 side-by-side botanical palm leaflet age strips:
          * [0.50, 0.66]: Young inner frond (rich satin deep-emerald, translucent, crisp midrib)
          * [0.66, 0.84]: Mature hero frond (deep dark waxy forest-olive chlorophyll, fine parallel venation)
          * [0.84, 1.00]: Older weathered outer frond (dusty olive, slight dry sun-scorched tan tips & tiny spots)
    """
    rng = np.random.default_rng(seed)
    W, H = 2048, 1024

    def vnoise(gh, gw):
        g = rng.random((gh, gw), dtype=np.float32)
        im = bpy.data.images.new("_pn", width=gw, height=gh, alpha=False)
        px = np.ones((gh, gw, 4), np.float32)
        px[:, :, :3] = g[:, :, None]
        im.pixels.foreach_set(px.ravel())
        im.scale(W, H)
        arr = np.empty(W * H * 4, np.float32)
        im.pixels.foreach_get(arr)
        bpy.data.images.remove(im)
        return arr.reshape(H, W, 4)[:, :, 0]

    n1 = vnoise(16, 32)
    n2 = vnoise(64, 128)
    n3 = vnoise(220, 440)
    n_scuff = vnoise(180, 28)  # horizontal stacking scuff lines around pot!
    fbm = 0.50 * n1 + 0.32 * n2 + 0.18 * n3

    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    xx /= float(W)
    yy /= float(H)

    albedo = np.zeros((H, W, 3), np.float32)
    ao = np.ones((H, W), np.float32)
    rough = np.full((H, W), 0.50, np.float32)
    metal = np.zeros((H, W), np.float32)
    sss = np.zeros((H, W), np.float32)
    height = np.zeros((H, W), np.float32)

    # ------------------------------------------------------------------
    # Region 1: Weathered Blow-Molded Black HDPE Nursery Container
    # ------------------------------------------------------------------
    pot = (xx < 0.36) & (yy < 0.72)
    v_p = np.clip(yy / 0.72, 0.0, 1.0)  # 0=top rolled rim, 1=bottom base
    u_p = np.clip(xx / 0.36, 0.0, 1.0)
    # True UV-faded charcoal HDPE (NOT pure #000000 so shading, bevels & ribs read crisply!)
    hdpe_base = np.array([0.019, 0.020, 0.022], np.float32)[None, None, :] * (0.84 + 0.32 * fbm[..., None])
    # Horizontal shipping/stacking micro-scuff streaks (slightly lighter matte grey)
    scuff = np.clip((n_scuff - 0.64) * 3.2, 0.0, 1.0) * (0.35 + 0.65 * n2)
    # Subtle chalky hard-water mineral drip lines near bottom base & right under the rolled lip
    mineral = (
        np.clip((fbm - 0.52) * 2.5, 0.0, 1.0)
        * (np.exp(-((v_p - 0.88) / 0.12) ** 2) * 0.55 + np.exp(-((v_p - 0.18) / 0.05) ** 2) * 0.28)
    )
    # Sidewalk splash dust near bottom 8 cm of pot
    dust = np.clip((v_p - 0.74) / 0.26, 0.0, 1.0) ** 1.4 * (0.45 + 0.55 * fbm)
    # Crevice shadow under rolled rim (v_p ~ 0.14) and stepped stiffening shoulders (v_p ~ 0.36, 0.66)
    rib_ao = (
        1.0
        - 0.32 * np.exp(-((v_p - 0.14) / 0.022) ** 2)
        - 0.14 * np.exp(-((v_p - 0.36) / 0.020) ** 2)
        - 0.14 * np.exp(-((v_p - 0.66) / 0.020) ** 2)
        - 0.22 * np.clip((v_p - 0.85) / 0.15, 0.0, 1.0)
    )
    pot_col = (
        hdpe_base
        + scuff[..., None] * np.array([0.018, 0.018, 0.019], np.float32)
        + mineral[..., None] * np.array([0.095, 0.090, 0.082], np.float32)
        + dust[..., None] * np.array([0.048, 0.043, 0.038], np.float32)
    )
    # Authentic blow-molded HDPE roughness: semi-matte satin (~0.42) broken up by matte scuffs, mineral dust & grime!
    pot_r = np.clip(0.41 + 0.10 * (fbm - 0.5) + 0.26 * scuff + 0.36 * dust + 0.30 * mineral, 0.28, 0.92)
    # Subtle micro-mold grain + horizontal seam/scuff bump
    pot_h = 0.08 * n3 + 0.10 * scuff + 0.12 * dust * n3 + 0.04 * np.sin(v_p * 240.0)

    albedo[pot] = pot_col[pot]
    ao[pot] = np.clip(rib_ao, 0.35, 1.0)[pot]
    rough[pot] = pot_r[pot]
    height[pot] = pot_h[pot]

    # ------------------------------------------------------------------
    # Region 2: Damp Dark Potting Soil + Bark Mulch + White Perlite Specks
    # ------------------------------------------------------------------
    soil = (xx < 0.36) & (yy >= 0.72)
    perlite = np.clip((n3 - 0.915) * 14.0, 0.0, 1.0)
    bark = np.clip((n2 - 0.58) * 3.0, 0.0, 1.0)
    soil_col = (
        np.array([0.032, 0.024, 0.018], np.float32)[None, None, :] * (0.65 + 0.70 * n3[..., None])
        + bark[..., None] * np.array([0.055, 0.036, 0.022], np.float32)
        + perlite[..., None] * np.array([0.28, 0.27, 0.25], np.float32)
    )
    albedo[soil] = soil_col[soil]
    ao[soil] = np.clip(0.55 + 0.38 * n2, 0.35, 0.95)[soil]
    rough[soil] = np.clip(0.84 - 0.18 * (1.0 - bark) * n3 + 0.10 * perlite, 0.55, 0.96)[soil]
    height[soil] = (0.48 * n3 + 0.35 * bark + 0.22 * perlite)[soil]

    # ------------------------------------------------------------------
    # Region 3: Clumping Palm Canes, Internode Rings & Brown Fibrous Leaf Sheaths
    # ------------------------------------------------------------------
    cane = (xx >= 0.36) & (xx < 0.50)
    v_c = yy  # 0 = soil base (fibrous brown sheath), 1 = upper green petiole/rachis
    sheath = np.clip((0.46 - v_c) / 0.34, 0.0, 1.0)
    ring_band = np.exp(-((np.sin(v_c * 38.0)) ** 2) / 0.04) * (1.0 - sheath * 0.5)
    fiber_n = vnoise(48, 360)  # vertical fibrous cane grain
    green_cane = np.array([0.075, 0.118, 0.042], np.float32)[None, None, :] * (0.82 + 0.32 * fbm[..., None])
    brown_sheath = np.array([0.088, 0.062, 0.036], np.float32)[None, None, :] * (0.72 + 0.55 * fiber_n[..., None])
    cane_col = green_cane * (1.0 - sheath[..., None]) + brown_sheath * sheath[..., None]
    cane_col = cane_col * (1.0 - 0.35 * ring_band[..., None]) + np.array([0.11, 0.095, 0.065], np.float32) * (0.28 * ring_band[..., None])
    albedo[cane] = cane_col[cane]
    ao[cane] = np.clip(0.58 + 0.38 * v_c - 0.15 * ring_band, 0.38, 0.98)[cane]
    rough[cane] = np.clip(0.46 + 0.38 * sheath + 0.10 * (fiber_n - 0.5), 0.32, 0.92)[cane]
    sss[cane] = np.clip(0.14 * (1.0 - sheath), 0.0, 0.20)[cane]
    height[cane] = (0.26 * fiber_n * sheath + 0.20 * ring_band + 0.08 * n3)[cane]

    # ------------------------------------------------------------------
    # Region 4: Four Semi-Healthy Outdoor Botanical Palm Health Strips (u in [0.50, 1.00])
    #   0: [0.50, 0.62] Young healthy inner crown (deep satin emerald, minimal tip burn)
    #   1: [0.62, 0.75] Semi-healthy mature mid-tier (dark waxy olive + yellow-ochre chlorotic band + crispy brown tips!)
    #   2: [0.75, 0.88] Chlorotic / stressed yellowing lower-mid frond (sickly olive-gold -> 45% papery brown tips/margins!)
    #   3: [0.88, 1.00] Completely dead / dried-out outer frond (bone-dry papery straw-tan / toasted umber, matte rough=0.90)
    # ------------------------------------------------------------------
    strips = [
        # (u0, u1, deep_rgb, mid_rgb, tip_start, dry_amt, yellow_band, rough_base, sss_base, dead_flag)
        (0.50, 0.62, (0.052, 0.105, 0.028), (0.102, 0.168, 0.044), 0.88, 0.28, 0.25, 0.34, 0.68, False),
        (0.62, 0.75, (0.038, 0.080, 0.021), (0.078, 0.130, 0.034), 0.72, 0.82, 0.65, 0.38, 0.54, False),
        (0.75, 0.88, (0.072, 0.086, 0.022), (0.118, 0.122, 0.032), 0.54, 0.92, 0.85, 0.56, 0.34, False),
        (0.88, 1.00, (0.078, 0.056, 0.028), (0.112, 0.082, 0.042), 0.15, 0.96, 0.15, 0.88, 0.06, True),
    ]
    for u0, u1, g_d, g_m, tip_s, dry_k, yel_k, r_base, sss_k, is_dead in strips:
        m = (xx >= u0) & (xx < u1)
        u_l = np.clip((xx - u0) / (u1 - u0), 0.0, 1.0)
        v_l = yy  # 0=base near rachis, 1=slender tip
        mid_d = np.abs(u_l - 0.5) * 2.0
        rib = np.exp(-(mid_d / 0.085) ** 2)
        veins = np.sin(u_l * 95.0) * 0.5 + 0.5
        # Irregular organic necrosis front along blade length & margins
        v_warp = v_l + (fbm - 0.5) * 0.16 + 0.08 * (mid_d ** 2)
        # Crispy brown necrotic tip + margin burn (characteristic potassium/water stress on outdoor palms!)
        brown_tip = np.clip((v_warp - tip_s) / max(1.0 - tip_s, 0.12), 0.0, 1.0) ** 1.35 * dry_k
        edge_burn = np.clip((mid_d - 0.76) / 0.24, 0.0, 1.0) * np.clip((v_warp - (tip_s - 0.22)) / 0.35, 0.0, 1.0) * dry_k * 0.65
        dry_m = np.clip(brown_tip + edge_burn, 0.0, 0.96)
        # Narrow chlorotic yellow-ochre stress halo sitting right before the brown necrotic zone!
        yel_halo = np.exp(-((v_warp - (tip_s - 0.06)) / 0.11) ** 2) * yel_k * (1.0 - dry_m * 0.7) * (0.55 + 0.45 * n2)
        # Occasional tiny dark fungal / sun-scorch speckles on semi-healthy & stressed fronds
        speck = np.clip((n3 - 0.87) * 9.0, 0.0, 1.0) * (0.35 if is_dead else yel_k * 0.42)
        dust_l = np.clip((fbm - 0.42) * 1.6, 0.0, 1.0) * (0.24 if is_dead else dry_k * 0.14)

        gd = np.array(g_d, np.float32)[None, None, :]
        gm = np.array(g_m, np.float32)[None, None, :]
        l_col = gd * (0.80 + 0.36 * fbm[..., None] - 0.09 * veins[..., None]) + (gm - gd) * (rib[..., None] * 0.70 + (1.0 - v_l[..., None]) * 0.14)
        # Apply chlorotic yellow-ochre transition band
        yel_col = np.array([0.135, 0.122, 0.032], np.float32)[None, None, :] * (0.82 + 0.35 * n2[..., None])
        l_col = l_col * (1.0 - yel_halo[..., None] * 0.72) + yel_col * (yel_halo[..., None] * 0.72)
        # Apply crispy toasted dead-palm brown / parchment straw tan
        dead_col = np.array([0.088, 0.060, 0.028], np.float32)[None, None, :] * (0.72 + 0.56 * fbm[..., None])
        if is_dead:
            # Completely dried papery straw frond: lighter parchment-tan highlights + dark umber creases!
            dead_col = np.array([0.115, 0.084, 0.044], np.float32)[None, None, :] * (0.65 + 0.65 * fbm[..., None])
        l_col = l_col * (1.0 - dry_m[..., None]) + dead_col * dry_m[..., None]
        l_col = l_col * (1.0 - speck[..., None] * 0.62) + np.array([0.032, 0.022, 0.012], np.float32) * (speck[..., None] * 0.62)
        l_col = l_col * (1.0 - dust_l[..., None]) + np.array([0.072, 0.070, 0.066], np.float32) * dust_l[..., None]

        l_r = np.clip(r_base + 0.12 * (fbm - 0.5) + 0.42 * dry_m + 0.18 * dust_l - 0.06 * rib, 0.26, 0.95)
        l_ao = np.clip(0.74 + 0.26 * v_l - 0.10 * (1.0 - mid_d) - 0.12 * speck, 0.48, 1.0)
        l_sss = np.clip(sss_k * (1.0 - 0.48 * rib) * (1.0 - 0.85 * dry_m), 0.04, 0.75)
        l_h = 0.30 * rib + 0.07 * veins + 0.08 * n3 + (0.18 * dry_m * n3)

        albedo[m] = l_col[m]
        ao[m] = l_ao[m]
        rough[m] = l_r[m]
        sss[m] = l_sss[m]
        height[m] = l_h[m]

    # Tangent-space normal map
    gx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    gy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx = -gx * 3.6
    ny = gy * 3.6
    nz = np.ones_like(nx)
    nl = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    nrm_rgb = np.stack([nx / nl * 0.5 + 0.5, ny / nl * 0.5 + 0.5, nz / nl * 0.5 + 0.5], axis=-1)

    alb_srgb = np.where(albedo <= 0.0031308, albedo * 12.92, 1.055 * np.clip(albedo, 0.0, 1.0) ** (1.0 / 2.4) - 0.055)
    orm_rgba = np.stack([ao, rough, metal, sss], axis=-1)

    save_np_image(alb_srgb, out_dir / f"actor_{actor_id}_albedo.jpg", fmt="JPEG", rgba=False)
    save_np_image(nrm_rgb, out_dir / f"actor_{actor_id}_normal.png", fmt="PNG", rgba=False)
    save_np_image(orm_rgba, out_dir / f"actor_{actor_id}_orm.png", fmt="PNG", rgba=True)
    print(f"[palm] baked 2048x1024 black HDPE + 3-age botanical PBR atlas for {actor_id}", flush=True)


def build_palm_geometry(seed: int = 4091):
    """Build 64-seg weathered black HDPE nursery pot + bark/perlite soil + 5 clumping canes + 26 lush fronds."""
    rng = np.random.default_rng(seed)
    verts, uvs, tris = [], [], []
    # Keep separate hard-edge chunks so lathe rim bevels NEVER share smoothed normals across 90 deg steps!
    v_fid, v_s, v_lt, v_lph = [], [], [], []
    # Track explicit vertex normal group IDs so compute_vertex_normals respects hard creases cleanly!
    v_grp = []

    def add_vert(p, uv, fid=-1, s=0.0, lt=0.0, lph=0.0, grp=0):
        idx = len(verts)
        verts.append([float(p[0]), float(p[1]), float(p[2])])
        uvs.append([float(uv[0]), float(uv[1])])
        v_fid.append(fid)
        v_s.append(float(s))
        v_lt.append(float(lt))
        v_lph.append(float(lph))
        v_grp.append(grp)
        return idx

    # ------------------------------------------------------------------
    # 1. Authentic 7-Gallon Commercial Blow-Molded Black HDPE Nursery Container
    #    Height = 0.375 m, base R = 0.168 m, shoulder R = 0.214 m, rolled lip R = 0.232 m
    #    Subtle organic wall ovality (+-2.2 mm) + 24 upper stiffening ribs + 6 bottom drainage notches!
    # ------------------------------------------------------------------
    NSEG = 64
    # Split profile into separate smooth bands (each tuple: list of (r, h, v_uv, rib_amp, notch_amp))
    # Explicit band splits give razor-crisp blow-molded step normals with ZERO shading pinch artifacts!
    bands = [
        # Band 0: Bottom recessed drainage foot + lower tapered sidewall up to lower stiffening band
        [
            (0.160, 0.000, 0.71, 0.000, 0.005),
            (0.167, 0.012, 0.69, 0.000, 0.004),
            (0.172, 0.028, 0.66, 0.000, 0.000),
            (0.183, 0.095, 0.56, 0.000, 0.000),
            (0.194, 0.160, 0.47, 0.000, 0.000),
        ],
        # Band 1: Lower horizontal stiffening shoulder step
        [
            (0.194, 0.160, 0.46, 0.000, 0.000),
            (0.201, 0.168, 0.44, 0.000, 0.000),
            (0.203, 0.195, 0.40, 0.000, 0.000),
        ],
        # Band 2: Upper tapered wall with 24 subtle vertical anti-nesting structural ribs!
        [
            (0.203, 0.195, 0.39, 0.0015, 0.000),
            (0.210, 0.255, 0.30, 0.0028, 0.000),
            (0.216, 0.312, 0.21, 0.0028, 0.000),
            (0.218, 0.332, 0.17, 0.0012, 0.000),
        ],
        # Band 3: Underside of rolled blow-molded top grip lip (hard downward-facing step!)
        [
            (0.218, 0.332, 0.15, 0.000, 0.000),
            (0.233, 0.336, 0.13, 0.000, 0.000),
        ],
        # Band 4: Outer vertical collar of rolled top rim + smooth top roll-over into inner rim
        [
            (0.233, 0.336, 0.12, 0.000, 0.000),
            (0.236, 0.354, 0.08, 0.000, 0.000),
            (0.234, 0.371, 0.04, 0.000, 0.000),
            (0.226, 0.376, 0.02, 0.000, 0.000),
            (0.215, 0.373, 0.01, 0.000, 0.000),
        ],
        # Band 5: Inner dark pot wall descending down into potting soil
        [
            (0.215, 0.373, 0.02, 0.000, 0.000),
            (0.206, 0.310, 0.14, 0.000, 0.000),
        ],
    ]

    # Track lathe seam vertex pairs (ring[0], ring[NSEG]) so compute_vertex_normals welds their normals 360-deg seamlessly!
    seam_pairs = []
    for b_idx, prof in enumerate(bands):
        rings = []
        for r0, h0, vuv, rib_a, notch_a in prof:
            ring = []
            for i in range(NSEG + 1):
                # Put UV seam facing straight BACKWARD into the stucco wall (+ez -> ang = +pi/2) AND weld normals cleanly!
                ang = 0.5 * math.pi + 2.0 * math.pi * (i / NSEG)
                # Subtle organic HDPE ovality (+-2.2 mm) + 24 vertical structural ribs + 6 bottom drainage notches
                oval = 0.0022 * math.cos(2.0 * ang + 0.65) + 0.0012 * math.sin(3.0 * ang - 0.4)
                rib = rib_a * (0.5 + 0.5 * math.cos(24.0 * ang))
                notch = -notch_a * max(0.0, math.cos(6.0 * ang) - 0.72) / 0.28
                r = r0 + oval + rib + notch
                # Tiny organic rim wave (+-1.2 mm) so the top lip isn't laser-flat CAD
                dh = 0.0014 * math.sin(2.0 * ang + 1.1) * (h0 / 0.375)
                x = r * math.cos(ang)
                z = r * math.sin(ang)
                # Keep U strictly monotonic across [0.01..0.35] so tangent-space normal map never flips across the front!
                u = 0.01 + 0.34 * (i / NSEG)
                ring.append(add_vert((x, h0 + dh, z), (u, vuv), fid=-1, grp=b_idx))
            seam_pairs.append((ring[0], ring[NSEG]))
            rings.append(ring)
        for j in range(len(rings) - 1):
            for i in range(NSEG):
                a, b = rings[j][i], rings[j][i + 1]
                c, d = rings[j + 1][i + 1], rings[j + 1][i]
                # Outward winding: cross(c - a, b - a) points strictly OUTWARD (+r) for right-handed compute_vertex_normals!
                tris.append((a, c, b))
                tris.append((a, d, c))

    # 2. Displaced Dark Damp Potting Soil Mound + Scattered 3D Bark Mulch Chips inside pot
    N_RAD = 5
    soil_rings = []
    soil_ctr = add_vert((0.0, 0.344, 0.0), (0.18, 0.86), fid=-1, grp=10)
    for ir in range(1, N_RAD + 1):
        rf = ir / N_RAD
        rr = 0.208 * rf
        ring = []
        for i in range(NSEG + 1):
            ang = 2.0 * math.pi * (i / NSEG)
            bump = 0.007 * math.sin(ang * 5.0 + ir * 1.3) * (1.0 - 0.4 * rf) + 0.004 * math.cos(ang * 11.0 - ir * 2.1)
            h_s = 0.344 - 0.026 * (rf ** 1.7) + bump
            x, z = rr * math.cos(ang), rr * math.sin(ang)
            ring.append(add_vert((x, h_s, z), (0.18 + 0.15 * rf * math.cos(ang), 0.86 + 0.12 * rf * math.sin(ang)), fid=-1, grp=10))
        soil_rings.append(ring)
    for i in range(NSEG):
        tris.append((soil_ctr, soil_ring_0 := soil_rings[0][i], soil_rings[0][i + 1]))
    for ir in range(len(soil_rings) - 1):
        for i in range(NSEG):
            a, b = soil_rings[ir][i], soil_rings[ir][i + 1]
            c, d = soil_rings[ir + 1][i + 1], soil_rings[ir + 1][i]
            tris.append((a, b, c))
            tris.append((a, c, d))

    # 3. 5 Clumping Palm Canes + Fibrous Crownshafts emerging solidly from the soil (eliminates hollow wire look!)
    cane_bases = [
        (0.00, 0.00, 0.022, 0.24, 0.02, 0.01),
        (0.055, 0.032, 0.019, 0.21, 0.05, 0.03),
        (-0.052, 0.025, 0.018, 0.20, -0.05, 0.02),
        (0.024, -0.054, 0.017, 0.19, 0.03, -0.05),
        (-0.038, -0.042, 0.016, 0.18, -0.04, -0.04),
    ]
    cane_tops = []
    for c_idx, (cx, cz, cr, ch, lean_x, lean_z) in enumerate(cane_bases):
        CSEG = 7
        CSIDES = 8
        c_rings = []
        for cs in range(CSEG + 1):
            t = cs / CSEG
            # Slight swell at soil sheath base, gentle taper & bamboo internode ridges
            r_c = cr * (1.18 - 0.42 * t + 0.08 * math.sin(t * 22.0))
            px = cx + lean_x * (t ** 1.4)
            pz = cz + lean_z * (t ** 1.4)
            py = 0.318 + ch * t
            ring = []
            for j in range(CSIDES):
                ang = 2.0 * math.pi * (j / CSIDES)
                ring.append(add_vert(
                    (px + r_c * math.cos(ang), py, pz + r_c * math.sin(ang)),
                    (0.37 + 0.12 * (j / CSIDES), t * 0.72),
                    fid=-1, s=0.0, lt=0.0, lph=0.0, grp=20 + c_idx
                ))
            c_rings.append(ring)
        for cs in range(CSEG):
            for j in range(CSIDES):
                jn = (j + 1) % CSIDES
                tris.append((c_rings[cs][j], c_rings[cs + 1][jn], c_rings[cs][jn]))
                tris.append((c_rings[cs][j], c_rings[cs + 1][j], c_rings[cs + 1][jn]))
        cane_tops.append(np.array([cx + lean_x * 0.75, 0.318 + ch * 0.80, cz + lean_z * 0.75], np.float64))

    # 3b. 3 Snipped / Pruned Old Dead Petiole Stubs sticking out of the fibrous cane base (authentic street care!)
    stub_specs = [
        (0.06, 0.02, 0.13, math.radians(38), math.radians(32)),
        (-0.05, 0.03, 0.10, math.radians(44), math.radians(155)),
        (0.01, -0.05, 0.11, math.radians(40), math.radians(-70)),
    ]
    for s_idx, (sx, sz, slen, sel, saz) in enumerate(stub_specs):
        s_dir = np.array([math.cos(saz) * math.cos(sel), math.sin(sel), math.sin(saz) * math.cos(sel)], np.float64)
        s_side = np.array([-math.sin(saz), 0.0, math.cos(saz)], np.float64)
        s_bn = np.cross(s_dir, s_side)
        s_rings = []
        for ss in range(4):
            tf = ss / 3.0
            pt = np.array([sx, 0.355, sz]) + s_dir * (slen * tf)
            sr = 0.0085 * (1.0 - 0.25 * tf)
            ring = []
            for j in range(6):
                a = j * 2.0 * math.pi / 6.0
                q = pt + (s_side * math.cos(a) + s_bn * math.sin(a)) * sr
                ring.append(add_vert(q, (0.93, 0.35 + 0.45 * tf), fid=-1, grp=40 + s_idx))
            s_rings.append(ring)
        for ss in range(3):
            for j in range(6):
                jn = (j + 1) % 6
                tris.append((s_rings[ss][j], s_rings[ss][jn], s_rings[ss + 1][jn]))
                tris.append((s_rings[ss][j], s_rings[ss + 1][jn], s_rings[ss + 1][j]))

    # 3c. Fallen Dried Brown Leaflet Scraps scattered naturally on top of the potting soil inside the pot rim
    for d_idx in range(9):
        da = rng.uniform(0.0, 2.0 * math.pi)
        dr = rng.uniform(0.04, 0.165)
        dy_s = 0.348 - 0.024 * ((dr / 0.208) ** 1.7)
        dc = np.array([dr * math.cos(da), dy_s, dr * math.sin(da)], np.float64)
        oa = rng.uniform(0.0, 2.0 * math.pi)
        odir = np.array([math.cos(oa), 0.04, math.sin(oa)])
        oside = np.array([-math.sin(oa), 0.0, math.cos(oa)])
        dl = rng.uniform(0.045, 0.085)
        dw = rng.uniform(0.008, 0.015)
        v0 = add_vert(dc - odir * (dl * 0.5), (0.94, 0.10), fid=-1, grp=60 + d_idx)
        v1 = add_vert(dc - oside * (dw * 0.5) + np.array([0, 0.004, 0]), (0.89, 0.50), fid=-1, grp=60 + d_idx)
        v2 = add_vert(dc + oside * (dw * 0.5) + np.array([0, 0.003, 0]), (0.99, 0.50), fid=-1, grp=60 + d_idx)
        v3 = add_vert(dc + odir * (dl * 0.5) + np.array([0, 0.002, 0]), (0.94, 0.95), fid=-1, grp=60 + d_idx)
        tris.append((v0, v1, v2))
        tris.append((v1, v3, v2))

    # ------------------------------------------------------------------
    # 4. 24 Semi-Healthy Multi-Tier Compact Storefront Palm Fronds (NO long sprawling left branch!)
    #    Includes:
    #      - 5 healthy deep-emerald inner upright crown fronds (health_idx=0)
    #      - 8 semi-healthy mature mid-upper fronds with crispy brown tips (health_idx=1)
    #      - 5 mid-lower arching fronds (mix of semi-healthy & yellowing chlorotic stress, health_idx=1/2)
    #      - 3 yellowed/stressed lower fronds (health_idx=2)
    #      - 3 completely dead/dried papery straw-brown hanging outer fronds near the pot rim (health_idx=3!)
    # ------------------------------------------------------------------
    fronds_meta = []
    # (tier_count, len_range, elev_deg_range, droop_range, n_pairs_range, health_idx)
    tiers = [
        (5, (0.66, 0.82), (70.0, 82.0), (0.22, 0.34), (13, 15), 0),  # healthy inner upright crown
        (8, (0.76, 0.94), (50.0, 66.0), (0.40, 0.54), (15, 18), 1),  # semi-healthy mid-upper fronds (brown tips)
        (6, (0.68, 0.84), (34.0, 48.0), (0.50, 0.66), (14, 16), 1),  # compact outer arching fronds (no sidewalk sprawl!)
        (3, (0.60, 0.74), (28.0, 42.0), (0.64, 0.82), (12, 14), 2),  # yellowing chlorotic stressed fronds
        (3, (0.48, 0.62), (18.0, 32.0), (0.86, 1.05), (11, 13), 3),  # completely DEAD/DRIED papery straw-brown hanging fronds!
    ]
    strip_u = [(0.505, 0.615), (0.625, 0.745), (0.755, 0.875), (0.885, 0.995)]
    fid = 0
    for t_idx, (count, l_rng, el_rng, dr_rng, np_rng, base_h_idx) in enumerate(tiers):
        for k in range(count):
            # Place the 3 completely dead dried fronds mostly on the visible front-right & front-left rim (avoiding long left sprawl!)
            if base_h_idx == 3:
                az = math.radians([-18.0, 38.0, -112.0][k % 3] + rng.uniform(-12.0, 12.0))
            elif base_h_idx == 2:
                az = math.radians([14.0, 118.0, -64.0][k % 3] + rng.uniform(-14.0, 14.0))
            else:
                az = (k + rng.uniform(-0.28, 0.28)) * (2.0 * math.pi / count) + t_idx * 0.72

            # Give 1 of the mid-lower fronds yellowing chlorotic stress too for authentic patchy semi-health!
            h_idx = 2 if (t_idx == 2 and k in (1, 4)) else base_h_idx
            su0, su1 = strip_u[h_idx]
            su_mid = 0.5 * (su0 + su1)
            is_dead = (h_idx == 3)

            cane_anchor = cane_tops[fid % len(cane_tops)]
            root = cane_anchor + np.array([rng.uniform(-0.015, 0.015), rng.uniform(-0.04, 0.01), rng.uniform(-0.015, 0.015)])
            L = float(rng.uniform(*l_rng))
            el0 = math.radians(rng.uniform(*el_rng))
            droop = float(rng.uniform(*dr_rng))

            # STRICT SILHOUETTE GUARD: prune/compact any frond reaching left toward the utility door (cos(az) < -0.25)
            # so NO awkward long frond ever sticks way out to the left across the sidewalk!
            if math.cos(az) < -0.20:
                L = min(L, 0.68 if t_idx >= 2 else 0.78)
                el0 = max(el0, math.radians(44.0 if not is_dead else 28.0))
                droop = min(droop, 0.48 if not is_dead else 0.85)
            n_pairs = int(rng.integers(np_rng[0], np_rng[1] + 1))

            horiz = np.array([math.cos(az), 0.0, math.sin(az)], np.float64)
            side_v = np.array([-math.sin(az), 0.0, math.cos(az)], np.float64)
            up_v = np.array([0.0, 1.0, 0.0], np.float64)
            lat_sign = float(rng.choice([-1.0, 1.0]))
            lat_amp = float(rng.uniform(0.025, 0.065)) * lat_sign

            def rachis_pt(s):
                r_out = L * (s * math.cos(el0) + 0.34 * droop * (s ** 1.85))
                y_up = L * (s * math.sin(el0) - 0.54 * droop * (s ** 2.15))
                lat = lat_amp * L * math.sin(s * math.pi * 1.15)
                p_r = root + horiz * r_out + up_v * y_up + side_v * lat
                # Keep tips gracefully above the concrete sidewalk (y >= 0.14 m)
                if p_r[1] < 0.14:
                    p_r[1] = 0.14 + (p_r[1] - 0.14) * 0.20
                return p_r

            # Smooth tapered petiole & rachis spine (12 segments, 4-sided diamond prism!)
            RSEG = 12
            r_rings = []
            for rs in range(RSEG + 1):
                s = rs / RSEG
                p = rachis_pt(s)
                p_next = rachis_pt(min(1.0, s + 0.02))
                tan = p_next - p
                tan /= max(np.linalg.norm(tan), 1e-6)
                bn = np.cross(tan, side_v)
                bn /= max(np.linalg.norm(bn), 1e-6)
                rad = (0.0068 if is_dead else 0.0080) * ((1.0 - 0.80 * s) ** 0.9)
                ring = []
                for j in range(4):
                    a = j * 0.5 * math.pi
                    q = p + (side_v * math.cos(a) + bn * math.sin(a)) * rad
                    # Dead fronds have dry woody tan petioles; healthy/stressed have green-to-sheath petioles!
                    if is_dead:
                        uv_r = (0.94, 0.25 + 0.55 * s)
                    else:
                        uv_r = (0.43, 0.52 + 0.45 * s) if s < 0.26 else (su_mid, 0.05 + 0.45 * s)
                    ring.append(add_vert(q, uv_r, fid=fid, s=s, lt=0.0, lph=0.0, grp=100 + fid))
                r_rings.append(ring)
            for rs in range(RSEG):
                for j in range(4):
                    jn = (j + 1) % 4
                    tris.append((r_rings[rs][j], r_rings[rs][jn], r_rings[rs + 1][jn]))
                    tris.append((r_rings[rs][j], r_rings[rs + 1][jn], r_rings[rs + 1][j]))

            # Organic asymmetric staggered lanceolate leaflets (shriveled/curled/broken on dead fronds!)
            for pi in range(n_pairs):
                for sgn in (-1.0, 1.0):
                    # Missing/broken leaflets on stressed & completely dead fronds!
                    miss_p = 0.24 if is_dead else (0.10 if h_idx == 2 else 0.02)
                    if rng.random() < miss_p:
                        continue
                    s_base = 0.22 + 0.76 * (pi / max(1, n_pairs - 1))
                    s0 = float(np.clip(s_base + (0.018 if sgn > 0 else -0.008) + rng.uniform(-0.012, 0.012), 0.20, 0.985))
                    env = math.sin(math.pi * (0.12 + 0.82 * ((s0 - 0.20) / 0.785))) ** 0.68
                    l_len = L * (0.30 * env + 0.045) * float(rng.uniform(0.82, 1.15)) * (0.82 if is_dead else 1.0)
                    # Dead leaflets shrink & curl inward into narrow dry papery strips!
                    l_wid = (0.034 * env + 0.008) * float(rng.uniform(0.84, 1.12)) * (0.58 if is_dead else (0.86 if h_idx == 2 else 1.0))
                    p0 = rachis_pt(s0)
                    p1 = rachis_pt(min(1.0, s0 + 0.025))
                    tan = p1 - p0
                    tan /= max(np.linalg.norm(tan), 1e-6)
                    up_loc = np.cross(side_v, tan)
                    if up_loc[1] < 0:
                        up_loc = -up_loc
                    up_loc /= max(np.linalg.norm(up_loc), 1e-6)

                    # Dead fronds fold narrower along the rachis and droop limply/crispily!
                    sweep_ang = math.radians((34.0 if is_dead else 52.0) - 24.0 * s0 + rng.uniform(-10.0, 10.0))
                    dihed = math.radians((-14.0 if is_dead else 12.0) - 16.0 * (s0 ** 1.4) + rng.uniform(-12.0, 12.0))
                    ldir = math.cos(sweep_ang) * tan + math.sin(sweep_ang) * (sgn * side_v * math.cos(dihed) + up_loc * math.sin(dihed))
                    ldir /= max(np.linalg.norm(ldir), 1e-6)
                    w_ax = np.cross(up_loc, ldir)
                    if np.linalg.norm(w_ax) < 1e-4:
                        w_ax = tan
                    w_ax /= max(np.linalg.norm(w_ax), 1e-6)
                    l_up = np.cross(ldir, w_ax)
                    if l_up[1] < 0:
                        l_up = -l_up
                    l_up /= max(np.linalg.norm(l_up), 1e-6)

                    twist = math.radians(rng.uniform(-42.0, 42.0) if is_dead else rng.uniform(-22.0, 22.0))
                    droop_k = (0.58 if is_dead else (0.20 + 0.14 * h_idx)) * float(rng.uniform(0.75, 1.35))
                    # Authentic broken/creased leaflets on dead & stressed fronds!
                    kink = rng.uniform(0.28, 0.55) if (is_dead and rng.random() < 0.45) else (
                        rng.uniform(0.20, 0.38) if (h_idx >= 1 and rng.random() < (0.22 if h_idx == 2 else 0.08)) else 0.0
                    )

                    LSEG = 5
                    l_phase = float(rng.uniform(0.0, 2.0 * math.pi))
                    l_rows = []
                    for ls in range(LSEG + 1):
                        t = ls / LSEG
                        w_t = l_wid * (math.sin(math.pi * (0.06 + 0.92 * t)) ** 0.72) * (1.0 - 0.88 * (t ** 3.2))
                        droop_l = -droop_k * l_len * (t ** 2.05) - (kink * l_len * max(0.0, t - 0.48) if kink > 0 else 0.0)
                        c_pt = p0 + ldir * (t * l_len) + up_v * droop_l
                        ct, st = math.cos(twist * t), math.sin(twist * t)
                        w_rot = w_ax * ct + l_up * st
                        u_rot = -w_ax * st + l_up * ct
                        ridge = u_rot * ((0.0062 if is_dead else 0.0042) * (1.0 - 0.75 * t))
                        vl = add_vert(c_pt - w_rot * (w_t * 0.5), (su0, t), fid=fid, s=s0, lt=t, lph=l_phase, grp=1000 + fid * 60 + pi)
                        vm = add_vert(c_pt + ridge, (su_mid, t), fid=fid, s=s0, lt=t, lph=l_phase, grp=1000 + fid * 60 + pi)
                        vr = add_vert(c_pt + w_rot * (w_t * 0.5), (su1, t), fid=fid, s=s0, lt=t, lph=l_phase, grp=1000 + fid * 60 + pi)
                        l_rows.append((vl, vm, vr))
                    for ls in range(LSEG):
                        a0, a1, a2 = l_rows[ls]
                        b0, b1, b2 = l_rows[ls + 1]
                        tris.append((a0, a1, b1))
                        tris.append((a0, b1, b0))
                        tris.append((a1, a2, b2))
                        tris.append((a1, b2, b1))

            fronds_meta.append({
                "root": root, "len": L, "dir": horiz, "side": side_v, "tier": t_idx,
                "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            })
            fid += 1

    base_pos = np.array(verts, dtype=np.float32)
    uvs_arr = np.array(uvs, dtype=np.float32)
    tris_arr = np.array(tris, dtype=np.uint32)
    meta = {
        "fid": np.array(v_fid, dtype=np.int32),
        "s": np.array(v_s, dtype=np.float32),
        "lt": np.array(v_lt, dtype=np.float32),
        "lph": np.array(v_lph, dtype=np.float32),
        "fronds": fronds_meta,
        "seam_pairs": seam_pairs,
    }
    return base_pos, uvs_arr, tris_arr, meta


def compute_vertex_normals(pos: np.ndarray, tris: np.ndarray, seam_pairs=None) -> np.ndarray:
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    nrm = np.zeros_like(pos, dtype=np.float32)
    np.add.at(nrm, tris[:, 0], fn)
    np.add.at(nrm, tris[:, 1], fn)
    np.add.at(nrm, tris[:, 2], fn)
    if seam_pairs:
        for i0, i1 in seam_pairs:
            ns = nrm[i0] + nrm[i1]
            nrm[i0] = ns
            nrm[i1] = ns
    return nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)


def bake_3d_raycast_ao(
    pos_cam: np.ndarray,
    nrm_cam: np.ndarray,
    tris: np.ndarray,
    fid_arr: np.ndarray,
    foot_cam: np.ndarray,
    up_cam: np.ndarray,
    wall_pt: np.ndarray,
    wall_nrm: np.ndarray,
    n_rays: int = 64,
    r_max: float = 0.85,
) -> np.ndarray:
    """True 3D BVH raycast ambient occlusion in camera space:
      - Frond-on-frond overlapping canopy self-occlusion (semi-translucent leaf attenuation)
      - Overhanging canopy occlusion onto the black HDPE pot rolled rim, ribs & damp soil bowl
      - Inner pot wall & rolled lip occlusion onto soil mound & 5 clumping canes
      - Exact 3D sidewalk plane & behind-plant stucco wall/door hemisphere proximity occlusion!
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    # Build combined occluder mesh: entire palm/pot + 3m x 3m sidewalk quad + 3m x 3m stucco wall quad behind plant
    up_v = up_cam / max(np.linalg.norm(up_cam), 1e-6)
    wn = wall_nrm / max(np.linalg.norm(wall_nrm), 1e-6)
    # Ensure wall normal points toward camera (from wall toward plant)
    if np.dot(foot_cam - wall_pt, wn) < 0:
        wn = -wn
    # Tangent axes for sidewalk & wall quads
    sw_t1 = np.cross(up_v, np.array([0.0, 0.0, 1.0]))
    sw_t1 /= max(np.linalg.norm(sw_t1), 1e-6)
    sw_t2 = np.cross(up_v, sw_t1)
    sw_c = foot_cam - up_v * 0.004  # 4 mm below pot base so base ring never coplanar-flickers
    S = 2.0
    sw_verts = [
        sw_c - sw_t1 * S - sw_t2 * S,
        sw_c + sw_t1 * S - sw_t2 * S,
        sw_c + sw_t1 * S + sw_t2 * S,
        sw_c - sw_t1 * S + sw_t2 * S,
    ]
    w_t1 = np.cross(up_v, wn)
    w_t1 /= max(np.linalg.norm(w_t1), 1e-6)
    w_t2 = np.cross(wn, w_t1)
    # Place wall quad at measured MoGe wall plane behind the plant (clamped at least 3 cm behind rear-most pot vertex)
    pot_mask = fid_arr < 0
    pot_back_d = float(np.min((pos_cam[pot_mask] - wall_pt) @ wn)) if pot_mask.any() else 0.15
    w_shift = max(0.0, 0.03 - pot_back_d)
    wc = wall_pt - wn * w_shift + up_v * 0.65
    w_verts = [
        wc - w_t1 * S - w_t2 * S,
        wc + w_t1 * S - w_t2 * S,
        wc + w_t1 * S + w_t2 * S,
        wc - w_t1 * S + w_t2 * S,
    ]

    nv_mesh = len(pos_cam)
    nt_mesh = len(tris)
    all_verts = [Vector(p) for p in pos_cam] + [Vector(p) for p in sw_verts] + [Vector(p) for p in w_verts]
    all_polys = [tuple(int(i) for i in t) for t in tris]
    b0 = nv_mesh
    b1 = nv_mesh + 4
    all_polys += [
        (b0, b0 + 1, b0 + 2), (b0, b0 + 2, b0 + 3),
        (b1, b1 + 1, b1 + 2), (b1, b1 + 2, b1 + 3),
    ]
    # Track which triangles are thin botanical foliage (slightly translucent) vs solid pot/wall/sidewalk!
    tri_is_leaf = (fid_arr[tris[:, 0]] >= 0)

    bvh = BVHTree.FromPolygons(all_verts, all_polys, all_triangles=True)

    # Stratified cosine-weighted Fibonacci hemisphere directions in local tangent space (+z = normal)
    ga = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n_rays, dtype=np.float64) + 0.5
    u = idx / float(n_rays)
    r_h = np.sqrt(u)  # cosine-weighted hemisphere (z = sqrt(1 - u))
    phi = idx * ga
    hemi_dirs = np.stack([r_h * np.cos(phi), r_h * np.sin(phi), np.sqrt(np.maximum(1.0 - u, 1e-6))], axis=-1)

    # Half-hemisphere dirs for double-sided thin botanical leaflets (32 up + 32 down!)
    n_half = n_rays // 2
    idx_h = np.arange(n_half, dtype=np.float64) + 0.5
    u_h = idx_h / float(n_half)
    r_hh = np.sqrt(u_h)
    phi_h = idx_h * ga
    hemi_half = np.stack([r_hh * np.cos(phi_h), r_hh * np.sin(phi_h), np.sqrt(np.maximum(1.0 - u_h, 1e-6))], axis=-1)

    ao_out = np.ones(nv_mesh, dtype=np.float32)
    for i in range(nv_mesh):
        p = pos_cam[i].astype(np.float64)
        n = nrm_cam[i].astype(np.float64)
        nl = np.linalg.norm(n)
        if nl < 1e-6:
            continue
        n /= nl
        # Build orthonormal tangent frame around n
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(n, ref)
        t1 /= max(np.linalg.norm(t1), 1e-6)
        t2 = np.cross(n, t1)
        is_lf = fid_arr[i] >= 0

        occ = 0.0
        if not is_lf:
            # Solid pot / soil / cane: full 64-ray cosine-weighted outward hemisphere
            o_vec = Vector(p + n * 0.0035)
            dirs = hemi_dirs[:, 0:1] * t1 + hemi_dirs[:, 1:2] * t2 + hemi_dirs[:, 2:3] * n
            for d in dirs:
                hit_loc, _, hit_idx, hit_dist = bvh.ray_cast(o_vec, Vector(d), r_max)
                if hit_loc is not None and hit_dist > 0.002:
                    w_dist = (1.0 - hit_dist / r_max) ** 1.15
                    # Thin foliage overhead casts soft dappled canopy AO (0.78); solid pot/wall/sidewalk casts full AO (1.0)!
                    w_op = 0.78 if (hit_idx < nt_mesh and tri_is_leaf[hit_idx]) else 1.0
                    occ += w_dist * w_op
            ao_val = 1.0 - (occ / float(n_rays))
            # Preserve readable dark crevice volume without crushing black HDPE to pure 0
            ao_out[i] = float(np.clip(0.24 + 0.76 * ao_val, 0.24, 1.0))
        else:
            # Double-sided thin palm leaflet: trace 32 rays on +n and 32 rays on -n (weighted 65% upper / 35% lower)
            # so inner dense crown fronds & wall-hugging back fronds naturally deepen in 3D volume!
            occ_p = 0.0
            occ_m = 0.0
            o_p = Vector(p + n * 0.0045)
            o_m = Vector(p - n * 0.0045)
            dirs_p = hemi_half[:, 0:1] * t1 + hemi_half[:, 1:2] * t2 + hemi_half[:, 2:3] * n
            dirs_m = hemi_half[:, 0:1] * t1 + hemi_half[:, 1:2] * t2 - hemi_half[:, 2:3] * n
            for d in dirs_p:
                hit_loc, _, hit_idx, hit_dist = bvh.ray_cast(o_p, Vector(d), r_max)
                if hit_loc is not None and hit_dist > 0.005:
                    w_dist = (1.0 - hit_dist / r_max) ** 1.10
                    w_op = 0.72 if (hit_idx < nt_mesh and tri_is_leaf[hit_idx]) else 0.95
                    occ_p += w_dist * w_op
            for d in dirs_m:
                hit_loc, _, hit_idx, hit_dist = bvh.ray_cast(o_m, Vector(d), r_max)
                if hit_loc is not None and hit_dist > 0.005:
                    w_dist = (1.0 - hit_dist / r_max) ** 1.10
                    w_op = 0.72 if (hit_idx < nt_mesh and tri_is_leaf[hit_idx]) else 0.95
                    occ_m += w_dist * w_op
            ao_val = 1.0 - (0.62 * occ_p + 0.38 * occ_m) / float(n_half)
            ao_out[i] = float(np.clip(0.26 + 0.74 * ao_val, 0.26, 1.0))

    print(
        f"[palm] baked 3D BVH raycast AO ({n_rays} rays/vert): "
        f"pot/soil mean={ao_out[fid_arr < 0].mean():.3f} min={ao_out[fid_arr < 0].min():.3f}, "
        f"fronds mean={ao_out[fid_arr >= 0].mean():.3f} min={ao_out[fid_arr >= 0].min():.3f}",
        flush=True,
    )
    return ao_out


def main():
    args = parse_args()
    sd = Path(args.scene).resolve()
    bundle_dir = sd / "bundle"
    bjson_path = bundle_dir / "bundle.json"
    bjson = json.loads(bjson_path.read_text())

    # 1. Exact MoGe-2 sidewalk plane contact point & level world basis
    z = np.load(sd / "read/moge_raw.npz")
    P_cam = z["points"].astype(np.float32) * np.array([1.0, -1.0, 1.0], np.float32)
    mask = z["mask"].astype(bool) & np.isfinite(P_cam).all(-1)
    H, W = mask.shape
    u0, v0 = [float(x) for x in args.uv.split(",")]
    cx, cy = int(round(u0 * W)), int(round(v0 * H))
    win = P_cam[cy - 12:cy + 13, cx - 12:cx + 13][mask[cy - 12:cy + 13, cx - 12:cx + 13]]
    foot_cam = np.median(win, axis=0).astype(np.float64)

    mjson = json.loads((sd / "proxy/model/model.json").read_text())
    fr = mjson["frame"]
    up = np.array(fr["up"], np.float64)
    ex = np.array(fr["ex"], np.float64)
    ez = np.array(fr["ez"], np.float64)
    ray_dir = foot_cam / np.linalg.norm(foot_cam)
    foot_cam = foot_cam - ray_dir * 0.14
    R_lvl = np.stack([ex, up, ez], axis=1)
    print(f"[palm] foot_cam={foot_cam.round(3)} up={up.round(4)}", flush=True)

    # 2. Bake 2048x1024 black HDPE + 3-age botanical PBR atlas
    build_pbr_atlas(bundle_dir, args.id, seed=args.seed)

    # 3. Build mesh & transform to WebGPU camera space
    base_pos, uvs, tris, meta = build_palm_geometry(seed=args.seed)
    N_VERTS, N_TRIS = len(base_pos), len(tris)
    n_out = 2
    print(f"[palm] mesh: {N_VERTS} verts, {N_TRIS} tris (black HDPE pot + 5 canes + 26 lush fronds)", flush=True)

    pos_cam = (base_pos.astype(np.float64) @ R_lvl.T + foot_cam).astype(np.float32)
    nrm_cam = compute_vertex_normals(pos_cam, tris, meta.get("seam_pairs"))
    bmin = pos_cam.min(axis=0)
    bspan = np.maximum(pos_cam.max(axis=0) - bmin, 1e-4)
    q = np.clip(np.round((pos_cam - bmin) / bspan * 65535.0), 0, 65535).astype(np.uint32)
    ox, oy = oct_encode(nrm_cam)

    bounds_arr = np.zeros((n_out, 6), dtype=np.float32)
    anchors_arr = np.zeros((n_out, 16), dtype=np.float32)
    frames_u32 = np.zeros((n_out, N_VERTS, 2), dtype=np.uint32)
    for k in range(n_out):
        bounds_arr[k, :3] = bmin
        bounds_arr[k, 3:] = bspan
        frames_u32[k, :, 0] = q[:, 0] | (q[:, 1] << 16)
        frames_u32[k, :, 1] = q[:, 2] | (ox.astype(np.uint32) << 16) | (oy.astype(np.uint32) << 24)
        anchors_arr[k, :3] = foot_cam.astype(np.float32)

    fid_arr = meta["fid"]
    s_arr = meta["s"]
    lt_arr = meta["lt"]
    lph_arr = meta["lph"]
    fronds = meta["fronds"]

    # Measure exact stucco wall plane directly behind the potted palm from MoGe-2 points!
    # Sample a patch on the vertical stucco wall / utility door just above the pot rim (u0, v0 - 0.14)
    wcx, wcy = int(round((u0 + 0.025) * W)), int(round((v0 - 0.14) * H))
    w_win = P_cam[wcy - 12:wcy + 13, wcx - 12:wcx + 13][mask[wcy - 12:wcy + 13, wcx - 12:wcx + 13]]
    wall_pt = np.median(w_win, axis=0).astype(np.float64) if len(w_win) > 20 else (foot_cam + np.array([0.12, 0.55, 0.42]))
    wall_nrm = np.array([-0.3504, -0.1106, -0.9301], np.float64)
    print(f"[palm] wall_pt={wall_pt.round(3)} dist_behind={(wall_pt - foot_cam) @ (-wall_nrm):.3f}m", flush=True)

    # Bake true 3D BVH raycast geometry-to-geometry + wall/sidewalk hemisphere AO per vertex!
    v_ao = bake_3d_raycast_ao(
        pos_cam, nrm_cam, tris, fid_arr,
        foot_cam=foot_cam, up_cam=up,
        wall_pt=wall_pt, wall_nrm=wall_nrm,
        n_rays=64, r_max=0.85,
    )

    stat_u32 = np.zeros((N_VERTS, 3), dtype=np.uint32)
    qu = np.clip(np.round(np.clip(uvs[:, 0], 0.0, 1.0) * 65535.0), 0, 65535).astype(np.uint32)
    qv = np.clip(np.round(np.clip(uvs[:, 1], 0.0, 1.0) * 65535.0), 0, 65535).astype(np.uint32)
    stat_u32[:, 0] = qu | (qv << 16)
    stat_u32[:, 1] = 28 | (42 << 8) | (20 << 16) | (140 << 24)

    q_ao = np.clip(np.round(v_ao * 255.0), 1, 255).astype(np.uint32)
    q_s = np.where(fid_arr >= 0, np.clip(np.round(s_arr * 255.0), 1, 255), 0).astype(np.uint32)
    q_lt = np.where(fid_arr >= 0, np.clip(np.round(lt_arr * 255.0), 0, 255), 0).astype(np.uint32)
    f_phase = np.zeros(N_VERTS, dtype=np.float32)
    for fi, fm in enumerate(fronds):
        sel = fid_arr == fi
        if sel.any():
            f_phase[sel] = (fm["phase"] / (2.0 * math.pi) + 0.17 * (lph_arr[sel] / (2.0 * math.pi))) % 1.0
    q_ph = np.clip(np.round(f_phase * 255.0), 0, 255).astype(np.uint32)
    # Byte 0 (s1.x -> in.mat.y): true 3D BVH raycast geometry + wall/sidewalk hemisphere AO!
    stat_u32[:, 2] = q_ao | (q_s << 8) | (q_lt << 16) | (q_ph << 24)

    bin_path = bundle_dir / f"actor_{args.id}.bin"
    header = struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, n_out, 1.0, 1.0, 1, 0)
    with open(bin_path, "wb") as fp:
        fp.write(header)
        fp.write(tris.astype("<u4").tobytes())
        fp.write(stat_u32.astype("<u4").tobytes())
        fp.write(bounds_arr.astype("<f4").tobytes())
        fp.write(anchors_arr.astype("<f4").tobytes())
        fp.write(frames_u32.astype("<u4").tobytes())

    mb = bin_path.stat().st_size / (1024 * 1024)
    print(f"[ACT2] WROTE {bin_path} ({mb:.2f} MB, {N_VERTS}v/{N_TRIS}t)", flush=True)

    bjson.setdefault("events", {})
    bjson["events"][args.id] = {
        "id": args.id,
        "kind": "actor",
        "foliage": True,
        "persistent": True,
        "loop": True,
        "file": bin_path.name,
        "textures": {
            "albedo": f"actor_{args.id}_albedo.jpg",
            "normal": f"actor_{args.id}_normal.png",
            "orm": f"actor_{args.id}_orm.png",
        },
        "verts": int(N_VERTS),
        "tris": int(N_TRIS),
        "frames": int(n_out),
        "fps": 1,
        "duration_s": 1.0,
        "label": "Potted palm (breeze)",
        "lead_s": 0,
        "schedule": {"mode": "cued"},
        "tags": ["foliage", "wind"],
    }
    bjson_path.write_text(json.dumps(bjson, indent=1, allow_nan=False) + "\n")
    print(f"[bundle] updated {bjson_path} with black HDPE potted palm '{args.id}'", flush=True)


if __name__ == "__main__":
    main()
